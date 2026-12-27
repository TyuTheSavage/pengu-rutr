use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::hash::BuildHasherDefault;
use std::sync::{Arc, OnceLock, RwLock};
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};
use pengvin_probe::Mutex;

use pengvin_formats::texture;

use crate::d3d12x::backend::{
    self, NativeImageHandle, VkCommandBuffer, VkComponentMapping, VkFormat, VkImage, VkImageSubresourceRange,
    VkImageView,
};
use crate::d3d12x::sync;
use crate::fast_hash::FastHasher;
use crate::resource::{self, Made, ResourceDesc};
use crate::vk::NativeImage;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ImageViewKey {
    pub dxgi_format: u32,
    pub view_type: u32,
    pub base_mip: u32,
    pub mip_count: u32,
    pub base_layer: u32,
    pub layer_count: u32,
    pub swizzle_mapping: u32,
    pub usage: u32,
    pub min_lod: u32,
    pub plane_slice: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Claim {
    pub call: &'static str,
    pub mip: u32,
}

pub(crate) fn mip_of(desc: &ResourceDesc, subresource: u32) -> u32 {
    subresource % mip_count(desc).max(1)
}

type ByView<T> = HashMap<ImageViewKey, T, BuildHasherDefault<FastHasher<32>>>;

impl ImageViewKey {
    pub(crate) fn first_read(&self) -> u32 {
        self.base_mip.max(f32::from_bits(self.min_lod) as u32)
    }

    pub(crate) fn is_stencil(&self) -> bool {
        self.plane_slice == 1 || crate::vk::image::is_stencil_view(self.dxgi_format)
    }
}

struct ResidencyPins(u64, Vec<u64>);

impl Drop for ResidencyPins {
    fn drop(&mut self) {
        if self.0 != 0 {
            crate::um::unkeep(self.0);
        }
        for &id in &self.1 {
            crate::um::unkeep(id);
        }
    }
}

pub(super) struct View {
    pub raw: VkImageView,
    pub format: VkFormat,
    pub native: OnceLock<super::views::PreparedView>,
}

impl View {
    fn new(raw: VkImageView, format: VkFormat) -> Self {
        Self { raw, format, native: OnceLock::new() }
    }
}

impl Drop for View {
    fn drop(&mut self) {
        if let Some(vk) = backend::get() {
            vk.destroy_image_view(self.raw);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Shape {
    dimension: u32,
    width: u64,
    height: u32,
    depth_or_array: u16,
    mips: u32,
    samples: u32,
    layout: u32,
    texel: u64,
    family: u8,
}

fn compression_family(format: u32) -> u8 {
    match format {
        70..=72 => 1,
        73..=75 => 2,
        76..=78 => 3,
        79..=81 => 4,
        82..=84 => 5,
        94..=96 => 6,
        97..=99 => 7,
        _ => 0,
    }
}

fn mip_count(desc: &ResourceDesc) -> u32 {
    if desc.mip_levels != 0 {
        return u32::from(desc.mip_levels);
    }
    let deep = if desc.dimension == 4 { u64::from(desc.depth_or_array_size) } else { 1 };
    let largest = desc.width.max(u64::from(desc.height)).max(deep).max(1);
    64 - largest.leading_zeros()
}

fn shape(desc: &ResourceDesc) -> Shape {
    Shape {
        dimension: desc.dimension,
        width: desc.width,
        height: desc.height,
        depth_or_array: desc.depth_or_array_size,
        mips: mip_count(desc),
        samples: desc.sample_count.max(1),
        layout: desc.layout,
        texel: resource::element(desc.format).map_or(1 << 40 | u64::from(desc.format), |(bytes, block)| bytes << 8 | block),
        family: compression_family(desc.format),
    }
}

fn wants_depth(desc: &ResourceDesc) -> bool {
    desc.flags & 0x2 != 0 || crate::vk::dxgi_format_info(desc.format).is_some_and(|f| f.is_depth_stencil())
}

fn refusal(held: &ResourceDesc, want: &ResourceDesc) -> Option<crate::vk::image::AliasIncompatibility> {
    if held.flags == want.flags && held.format == want.format {
        return None;
    }
    let held = backend::VkBackend::native_image_desc(held)?;
    let want = backend::VkBackend::native_image_desc(want)?;
    crate::vk::image::entry_alias_incompatibility(&held, &want)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SourceReach {
    Whole,
    Partial,
    Unshown,
}

fn source_reach(at: u64, len: u64) -> SourceReach {
    let (shown, total) = crate::um::shown_page_counts(at as usize, len as usize);
    if shown == 0 && cpu_alone(at, len) {
        return SourceReach::Whole;
    }
    classify_reach(shown, total)
}

fn cpu_alone(at: u64, len: u64) -> bool {
    len != 0
        && pengvin_linux::mem::readable(at as usize, len as usize)
        && !pengvin_linux::mem::shown_any(at as usize, len as usize)
}

fn classify_reach(shown: usize, total: usize) -> SourceReach {
    if total == 0 || shown >= total {
        SourceReach::Whole
    } else if shown == 0 {
        SourceReach::Unshown
    } else {
        SourceReach::Partial
    }
}

fn layout_mip_span(va: u64, three_d: bool, plane: &texture::Plane, mip: u32, layer: u32) -> Option<(u64, u64)> {
    let l = &plane.layout;
    let range = l.mip_range(mip)?;
    let base = va.saturating_add(plane.offset);
    let (at, len) = if three_d {
        (base, l.slice_size.saturating_mul(u64::from(l.slices.max(1))))
    } else {
        (
            base.saturating_add(u64::from(layer) * l.slice_size.max(1)).saturating_add(range.start),
            range.end.saturating_sub(range.start),
        )
    };
    Some((at, len.max(1)))
}

mod retile_reach_stats {
    use std::sync::atomic::{AtomicU64, Ordering};

    static WHOLE: AtomicU64 = AtomicU64::new(0);
    static PARTIAL: AtomicU64 = AtomicU64::new(0);
    static PARTIAL_FIRST_BYTE_SHOWN: AtomicU64 = AtomicU64::new(0);
    static UNSHOWN: AtomicU64 = AtomicU64::new(0);
    static KEPT_WHOLE_UNSHOWN: AtomicU64 = AtomicU64::new(0);
    static GAP_RETILED: AtomicU64 = AtomicU64::new(0);
    static GAP_UNSHOWN: AtomicU64 = AtomicU64::new(0);
    static PARKED: AtomicU64 = AtomicU64::new(0);
    static PARKED_CLEARED: AtomicU64 = AtomicU64::new(0);

    pub(super) struct Snapshot {
        pub whole: u64,
        pub partial: u64,
        pub partial_first_byte_shown: u64,
        pub unshown: u64,
        pub kept_whole_unshown: u64,
        pub gap_retiled: u64,
        pub gap_unshown: u64,
        pub parked: u64,
        pub parked_cleared: u64,
    }

    const ON: bool = cfg!(feature = "diagnostics");

    pub(super) fn note_whole() {
        if ON {
            WHOLE.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(super) fn note_not_whole(at: u64, len: u64) {
        if !ON {
            return;
        }
        let (shown, total) = crate::um::shown_page_counts(at as usize, len.max(1) as usize);
        if shown == 0 {
            UNSHOWN.fetch_add(1, Ordering::Relaxed);
        } else if shown < total {
            PARTIAL.fetch_add(1, Ordering::Relaxed);
            if crate::um::holds(at as usize, 1) {
                PARTIAL_FIRST_BYTE_SHOWN.fetch_add(1, Ordering::Relaxed);
            }
        } else {
            WHOLE.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(super) fn note_parked() {
        if ON {
            PARKED.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(super) fn note_parked_cleared() {
        if ON {
            PARKED_CLEARED.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(super) fn note_kept_whole_unshown() {
        if ON {
            KEPT_WHOLE_UNSHOWN.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(super) fn note_gap_retiled(levels: u64) {
        if ON {
            GAP_RETILED.fetch_add(levels, Ordering::Relaxed);
        }
    }

    pub(super) fn note_gap_unshown(levels: u64) {
        if ON {
            GAP_UNSHOWN.fetch_add(levels, Ordering::Relaxed);
        }
    }

    pub(super) fn snapshot() -> Snapshot {
        Snapshot {
            whole: WHOLE.load(Ordering::Relaxed),
            partial: PARTIAL.load(Ordering::Relaxed),
            partial_first_byte_shown: PARTIAL_FIRST_BYTE_SHOWN.load(Ordering::Relaxed),
            unshown: UNSHOWN.load(Ordering::Relaxed),
            kept_whole_unshown: KEPT_WHOLE_UNSHOWN.load(Ordering::Relaxed),
            gap_retiled: GAP_RETILED.load(Ordering::Relaxed),
            gap_unshown: GAP_UNSHOWN.load(Ordering::Relaxed),
            parked: PARKED.load(Ordering::Relaxed),
            parked_cleared: PARKED_CLEARED.load(Ordering::Relaxed),
        }
    }
}

// A readback page goes to RAM whole, with whatever card target shares its 2 MiB. After a settings
// rebuild the small grids land beside pieces of full-size targets, and the passes that read those
// slow down. So readback placement is opt-in: linear R32 float targets that allow unordered access,
// and the two small simulation grids the title's workers read on the CPU, when they allow both
// render-target and unordered access.
fn linear_2d_keep(format: crate::vk::ffi::VkFormat, width: u64, height: u32, flags: u32, readback: bool) -> crate::um::Keep {
    use crate::um::Keep;
    use crate::vk::ffi::{VK_FORMAT_R16G16_UINT, VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32G32_SFLOAT};

    const UAV: u32 = 0x4;
    const TARGET_AND_UAV: u32 = 0x1 | UAV;
    if !readback {
        return Keep::Card;
    }
    if format == VK_FORMAT_R32_SFLOAT && flags & UAV != 0 {
        return Keep::LinearReadback;
    }
    if flags & TARGET_AND_UAV != TARGET_AND_UAV {
        return Keep::Card;
    }
    match (format, width, height) {
        (VK_FORMAT_R16G16_UINT, 128, 128) | (VK_FORMAT_R32G32_SFLOAT, 64, 64) => Keep::LinearReadback,
        _ => Keep::Card,
    }
}

struct Level(AtomicU8);

impl Level {
    const MARKED: u8 = 1;
    const DEFERRED: u8 = 2;
    const OWED: u8 = 4;
    const WHOLE: u8 = 8;
    const PENDING: u8 = Self::MARKED | Self::DEFERRED | Self::OWED;

    fn pending(&self) -> bool {
        self.0.load(Relaxed) & Self::PENDING != 0
    }

    fn invalidate(&mut self) {
        let state = self.0.get_mut();
        *state = (*state & !Self::WHOLE) | Self::MARKED;
    }
}

impl Shape {
    fn layers(&self) -> u32 {
        if self.dimension == 4 { 1 } else { u32::from(self.depth_or_array.max(1)) }
    }
}

pengvin_core::switch!(
    pub(crate) DIRECT_DEPTH = "dev.gpu.direct_depth", NvidiaAndNvk, Launch,
    "Reads depth where it was drawn. Off copies it after every pass."
);
pengvin_core::switch!(
    DIRECT_STENCIL_DEPTH = "dev.gpu.direct_stencil_depth", NvidiaAndNvk, Launch,
    "Does the same for depth that has stencil between its texels, as cards before the RTX 50 store it."
);
pengvin_core::switch!(
    SHARED_SHADOWS = "dev.gpu.shared_shadows", NvidiaAndNvk, Launch,
    "Keeps the depth that compute writes too in one texture on NVK. Off copies it each time compute takes it or gives it back."
);

pub(crate) struct TrackedTexture {
    pub va: u64,
    pub size: u64,
    pub desc: ResourceDesc,
    shape: Shape,
    depth: bool,
    pub console_layout: Option<Arc<texture::Texture>>,
    pub native: Option<NativeImageHandle>,
    pub vk_image: Option<Arc<NativeImage>>,
    twin: Option<(NativeImageHandle, Arc<NativeImage>)>,
    stencil_twin: Option<(NativeImageHandle, Arc<NativeImage>)>,
    shared_shadow: bool,
    packed4: Option<Packed4>,
    read_depth: Option<Box<ReadDepth>>,
    paired_depth: Option<Box<ReadDepth>>,
    views: ByView<View>,
    unmade_aliases: HashSet<ImageViewKey, BuildHasherDefault<FastHasher<32>>>,
    levels: Box<[Level]>,
    defer_floor: std::sync::atomic::AtomicU32,
    direct: std::sync::atomic::AtomicBool,
    floor_wanted: std::sync::atomic::AtomicBool,
    queued: std::sync::atomic::AtomicBool,
    owners: u32,
    residency: u64,
    pinned: Vec<u64>,
    born: u64,
    credit_through: u64,
    retiles: u64,
    first: u32,
    reach: u64,
    whole: bool,
    stored: std::sync::atomic::AtomicBool,
    covered: std::sync::atomic::AtomicBool,
    evicted: std::sync::atomic::AtomicBool,
    seq: std::sync::atomic::AtomicU64,
    rewritten_seq: std::sync::atomic::AtomicU64,
    died_rel: u8,
    named_first: std::sync::atomic::AtomicU32,
    named_reach: std::sync::atomic::AtomicU64,
    evicted_in: u64,
    evicted_newest: bool,
    evicted_bytes: u64,
    told_since_evicted: std::sync::atomic::AtomicBool,
    husk: bool,
    released: bool,
    told_since_covered: std::sync::atomic::AtomicBool,
    cover_named: std::sync::atomic::AtomicU8,
    gpu_writes: std::sync::atomic::AtomicU64,
    gpu_write_pending: Arc<std::sync::atomic::AtomicUsize>,
    unsynced: std::sync::atomic::AtomicU64,
    dormant: std::sync::atomic::AtomicBool,
    dormant_dirty: std::sync::atomic::AtomicBool,
    twin_uav_mask: std::sync::atomic::AtomicU8,
    touched_frame: std::sync::atomic::AtomicU64,
    bound_reason: &'static str,
}

impl TrackedTexture {
    /// The title let go of the texture (`on`) or took it up again: its card-only memory is on its way back.
    fn set_returning(&self, on: bool) {
        let twins = self.twin.iter().chain(&self.stencil_twin).map(|(_, image)| image);
        for image in self.vk_image.iter().chain(twins) {
            image.set_returning(on);
        }
    }

    fn new(va: u64, desc: &ResourceDesc) -> TrackedTexture {
        let console_layout = resource::texture_layout(desc);
        let size = compute_size(desc, console_layout.as_deref());
        let shape = shape(desc);
        let mut t = TrackedTexture {
            va,
            size,
            desc: *desc,
            shape,
            depth: wants_depth(desc),
            console_layout,
            native: None,
            vk_image: None,
            twin: None,
            stencil_twin: None,
            shared_shadow: false,
            packed4: None,
            read_depth: None,
            paired_depth: None,
            views: ByView::default(),
            unmade_aliases: HashSet::default(),
            levels: (0..shape.mips as usize * shape.layers() as usize)
                .map(|_| Level(AtomicU8::new(Level::MARKED)))
                .collect(),
            defer_floor: std::sync::atomic::AtomicU32::new(0),
            direct: std::sync::atomic::AtomicBool::new(false),
            floor_wanted: std::sync::atomic::AtomicBool::new(false),
            queued: std::sync::atomic::AtomicBool::new(false),
            owners: 0,
            residency: 0,
            pinned: Vec::new(),
            born: 0,
            credit_through: 0,
            retiles: 0,
            first: 0,
            reach: size,
            whole: false,
            stored: std::sync::atomic::AtomicBool::new(false),
            covered: std::sync::atomic::AtomicBool::new(false),
            evicted: std::sync::atomic::AtomicBool::new(false),
            seq: std::sync::atomic::AtomicU64::new(liveness::next_seq()),
            rewritten_seq: std::sync::atomic::AtomicU64::new(0),
            died_rel: NO_RELATION,
            named_first: std::sync::atomic::AtomicU32::new(0),
            named_reach: std::sync::atomic::AtomicU64::new(0),
            evicted_in: 0,
            evicted_newest: false,
            evicted_bytes: 0,
            told_since_evicted: std::sync::atomic::AtomicBool::new(false),
            husk: false,
            released: false,
            told_since_covered: std::sync::atomic::AtomicBool::new(false),
            cover_named: std::sync::atomic::AtomicU8::new(0),
            gpu_writes: std::sync::atomic::AtomicU64::new(0),
            gpu_write_pending: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            unsynced: std::sync::atomic::AtomicU64::new(liveness::next_seq()),
            dormant: std::sync::atomic::AtomicBool::new(false),
            dormant_dirty: std::sync::atomic::AtomicBool::new(false),
            twin_uav_mask: std::sync::atomic::AtomicU8::new(0),
            touched_frame: std::sync::atomic::AtomicU64::new(crate::frame::current()),
            bound_reason: "",
        };
        t.reach = t.reach_from(0);
        t.named_from(0);
        t
    }

    fn named_from(&self, first: u32) {
        let first = first.min(self.shape.mips.saturating_sub(1));
        self.named_first
            .store(first, std::sync::atomic::Ordering::Relaxed);
        self.named_reach
            .store(self.reach_from(first), std::sync::atomic::Ordering::Relaxed);
    }

    fn live_reach(&self) -> u64 {
        self.named_reach.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn live_reaches(&self, at: u64, end: u64) -> bool {
        self.va < end && self.va.saturating_add(self.live_reach()) > at
    }

    fn reach_from(&self, first: u32) -> u64 {
        match &self.console_layout {
            Some(t) if t.planes.len() == 1 => {
                let plane = &t.planes[0];
                plane.offset.saturating_add(plane.layout.bytes_from(first)).clamp(1, self.size)
            }
            Some(t) => t.size.clamp(1, self.size),
            None => self.size,
        }
    }

    fn set_first(&mut self, first: u32) {
        self.first = first;
        self.reach = self.reach_from(first);
        if self.residency != 0 {
            crate::um::unkeep(self.residency);
            self.residency = crate::um::keep(self.va as usize, self.reach as usize, self.keep());
        }
    }

    fn keep(&self) -> crate::um::Keep {
        use crate::um::Keep;

        let Some(image) = &self.vk_image else { return Keep::Card };
        if image.owns_memory() {
            return Keep::Host;
        }
        if !image.linear || self.desc.dimension != resource::TEXTURE_2D {
            return Keep::Card;
        }
        let format = image.format_info.vk_format;
        let readback = crate::settings::settings().linear_readback;
        linear_2d_keep(format, self.desc.width, self.desc.height, self.desc.flags, readback)
    }

    fn touch_audit(&self, frame: u64) {
        if backend::texture_sweep_policy().is_some() {
            self.touched_frame
                .store(frame, std::sync::atomic::Ordering::Relaxed);
        }
    }

    fn name(&self, id: u64) -> bool {
        let frame = crate::frame::current();
        self.touch_audit(frame);
        self.seq
            .store(liveness::next_seq(), std::sync::atomic::Ordering::SeqCst);
        let woke = self.wake();
        if self.covered.load(std::sync::atomic::Ordering::Relaxed) {
            liveness::renamed_after_cover(self);
            self.covered
                .store(false, std::sync::atomic::Ordering::Relaxed);
        }
        let back = self.evicted.load(std::sync::atomic::Ordering::Acquire)
            && self.evicted.swap(false, std::sync::atomic::Ordering::AcqRel);
        if back {
            liveness::came_back(self, frame);
        }
        if (woke || back) && self.queue() {
            extend_dirty([id]);
        }
        back
    }

    fn wake(&self) -> bool {
        self.dormant
            .store(false, std::sync::atomic::Ordering::SeqCst);
        self.dormant_dirty
            .swap(false, std::sync::atomic::Ordering::AcqRel)
            && !self.evicted.load(std::sync::atomic::Ordering::Acquire)
    }

    fn evict(&mut self, frame: u64, held: u64) {
        self.invalidate_before(self.shape.mips);
        self.evicted
            .store(true, std::sync::atomic::Ordering::Release);
        self.mark_unsynced();
        liveness::evicted(self, frame, false, held);
    }

    fn held(&self) -> u64 {
        let twins = self.twin.iter().chain(&self.stencil_twin).map(|(_, image)| image);
        self.vk_image.iter().chain(twins).filter(|i| i.owns_memory()).map(|i| i.held()).sum()
    }

    fn set_released(&mut self, id: u64, released: bool) -> bool {
        if std::mem::replace(&mut self.released, released) == released {
            return false;
        }
        const REBUILD_FRAMES: u64 = 60;
        self.credit_through = if released { crate::frame::current() + REBUILD_FRAMES } else { 0 };
        self.set_returning(released);
        for image in images_of(&self.vk_image, &self.twin, &self.stencil_twin) {
            super::readback::set_retired(image, released);
        }
        crate::um::released_images(&self.pinned, released);
        spans::set(id, self.va, (!released).then_some(self.size));
        let mut held = RELEASED.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if released {
            held.insert(id);
        } else {
            held.remove(&id);
        }
        true
    }

    /// Adopts a kept released entry for a newly created resource at the same VA and layout.
    /// Plain CPU writes into always-mapped title memory emit no rewrite notice; a fresh entry
    /// uploads only because its levels start `MARKED`. Re-mark all levels when adopting a
    /// memory-backed entry, and hold the retile dormant until first view/use (`name()`) so an
    /// intervening submission cannot consume dirty bits before the title finishes writing pixels.
    ///
    /// Note: UAV-only textures (`from_memory() && !by_level()`) follow the same path as fresh
    /// UAV textures and re-upload from title memory on first use. Non-released reuse (e.g. a
    /// second `CreatePlacedResource` before the prior resource's final `Release`, or a plain
    /// texture aliasing a kept released render target) is tracked separately.
    fn adopt_released(&mut self, id: u64) {
        if !self.set_released(id, false) {
            return;
        }
        crate::d3d12x::slot_map::res_note(|r| r.adopted += 1);
        self.told_rewritten(self.va, self.reach, liveness::next_seq());
        if !self.from_memory() {
            return;
        }
        self.invalidate_before(self.shape.mips);
        self.mark_unsynced();
        self.dormant_dirty
            .store(true, std::sync::atomic::Ordering::Release);
        self.dormant
            .store(true, std::sync::atomic::Ordering::SeqCst);
    }

    fn credit_expired(&self, frame: u64) -> bool {
        self.credit_through != 0 && frame > self.credit_through
    }

    fn mortal(&self) -> bool {
        self.owners == 0
            && self.from_memory()
            && self.desc.flags & 0x4 == 0
            && !self.whole
            && !self.evicted.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn told_rewritten(&self, at: u64, len: u64, seq: u64) {
        if !self.live_reaches(at, at.saturating_add(len.max(1))) {
            return;
        }
        self.rewritten_seq
            .fetch_max(seq, std::sync::atomic::Ordering::Relaxed);
        if self.evicted.load(std::sync::atomic::Ordering::Relaxed) {
            self.told_since_evicted
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        if self.covered.load(std::sync::atomic::Ordering::Relaxed) {
            self.told_since_covered
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    fn layers(&self) -> u32 {
        self.shape.layers()
    }

    fn written_by_gpu(&self) -> bool {
        self.desc.flags & 0x3 != 0 || self.depth
    }

    fn bound_in_place(&self) -> bool {
        self.vk_image.as_ref().is_some_and(|i| !i.owns_memory())
    }

    fn place_target(&self) -> Option<(u64, u64)> {
        let eligible = self.written_by_gpu() || (self.owners != 0 && self.desc.flags & 0x4 != 0);
        eligible.then_some((self.va, self.size))
    }

    #[expect(clippy::wrong_self_convention, reason = "says where its texels come from, not a conversion")]
    fn from_memory(&self) -> bool {
        self.desc.flags & 0x3 == 0
            && !self.depth
            && self.shape.samples <= 1
            && !self.bound_in_place()
    }

    fn storage_view_asked(&self) {
        self.mark_unsynced();
    }

    fn by_level(&self) -> bool {
        self.from_memory() && self.desc.flags & 0x4 == 0
    }

    fn source_span(&self, mip: u32, layer: u32) -> Option<(u64, u64)> {
        let plane = self.console_layout.as_ref()?.planes.first()?;
        layout_mip_span(self.va, self.desc.dimension == 4, plane, mip, layer)
    }

    fn source_shown(&self, mip: u32, layer: u32) -> bool {
        let Some((at, len)) = self.source_span(mip, layer) else {
            return true;
        };
        crate::um::shown_page_counts(at as usize, len as usize).0 != 0
    }

    fn index(&self, mip: u32, layer: u32) -> usize {
        mip as usize * self.layers() as usize + layer as usize
    }

    fn invalidate_before(&mut self, first: u32) {
        let end = self.index(first.min(self.shape.mips), 0);
        self.levels[..end].iter_mut().for_each(Level::invalidate);
    }

    fn resident(&self) -> u32 {
        (self.first..self.shape.mips).find(|&mip| self.source_shown(mip, 0)).unwrap_or(self.shape.mips)
    }

    fn clear_pending(&self) {
        for level in &self.levels {
            level.0.fetch_and(Level::WHOLE, Relaxed);
        }
    }

    fn dirty_from(&self, first: u32) -> bool {
        self.levels.iter().skip(self.index(first, 0)).any(Level::pending)
    }

    fn first_taken(&self) -> u32 {
        self.first.max(self.defer_floor.load(std::sync::atomic::Ordering::Acquire))
    }

    fn lower_defer(&self, first: u32) -> bool {
        let was = self.defer_floor.fetch_min(first, std::sync::atomic::Ordering::AcqRel);
        was > first && self.dirty_from(first.max(self.first))
    }

    fn named_for_use(&self, first: u32, direct: bool) -> bool {
        if direct {
            self.direct.store(true, std::sync::atomic::Ordering::Release);
        }
        self.lower_defer(if direct { 0 } else { first })
    }

    fn deferrable(&self) -> Result<(), defer_finer::NotDeferred> {
        let plain = self.from_memory()
            && !self.written_by_gpu()
            && self.desc.flags & 0x4 == 0
            && self.twin.is_none()
            && self.stencil_twin.is_none()
            && self.packed4.is_none()
            && !self.whole;
        if !plain {
            Err(defer_finer::NotDeferred::TargetOrUav)
        } else if self.direct.load(std::sync::atomic::Ordering::Acquire) {
            Err(defer_finer::NotDeferred::DirectUse)
        } else {
            Ok(())
        }
    }

    fn defer_verdict(
        &self,
        named: u32,
        ask: bool,
        floor: &mut dyn FnMut() -> Result<u32, defer_finer::NotDeferred>,
    ) -> (u32, defer_finer::NotDeferred) {
        use std::sync::atomic::Ordering;
        if let Err(why) = self.deferrable() {
            self.defer_floor.store(0, Ordering::Release);
            return (0, why);
        }
        let kept = self.defer_floor.load(Ordering::Acquire);
        if !ask {
            return (kept, defer_finer::NotDeferred::SlotNames);
        }
        match floor() {
            Ok(f) => {
                let below = f.min(named).min(self.shape.mips);
                self.defer_floor.store(below, Ordering::Release);
                (below, defer_finer::NotDeferred::SlotNames)
            }
            Err(why) => (kept, why),
        }
    }

    fn queued(&self) -> bool {
        self.queued.load(std::sync::atomic::Ordering::Acquire)
    }

    fn set_queued(&self, queued: bool) {
        self.queued.store(queued, std::sync::atomic::Ordering::Release);
    }

    fn try_queue(&self) -> bool {
        self.queued
            .compare_exchange(false, true, std::sync::atomic::Ordering::AcqRel, std::sync::atomic::Ordering::Acquire)
            .is_ok()
    }

    fn queue(&self) -> bool {
        self.native.is_some() && self.from_memory() && self.try_queue()
    }

    fn retile_job(&mut self, id: u64, image: Arc<NativeImage>, layout: Arc<texture::Texture>) -> Option<RetileJob> {
        let runs = self.take_dirty(id, image.paged());
        if runs.is_empty() {
            return None;
        }
        self.retiles += 1;
        Some(RetileJob { id, va: self.va, desc: self.desc, image, layout, runs, gpu_write: None })
    }

    fn mark(&self, mip: u32, layer: u32) {
        if let Some(level) = self.levels.get(self.index(mip, layer)) {
            level.0.fetch_or(Level::MARKED, Relaxed);
        }
    }

    fn mark_bytes(&self, at: u64, len: u64) {
        let Some(hits) = self.byte_hits(at, len) else {
            for level in &self.levels {
                level.0.fetch_or(Level::MARKED, Relaxed);
            }
            return;
        };
        for (mip, layer) in hits {
            self.mark(mip, layer);
        }
    }

    fn byte_hits(&self, at: u64, len: u64) -> Option<Vec<(u32, u32)>> {
        let plane = self.console_layout.as_ref()?.planes.first()?;
        let layout = &plane.layout;
        let base = self.va.saturating_add(plane.offset);
        let from = at.saturating_sub(base);
        let to = at.saturating_add(len).saturating_sub(base);
        let mut hits = Vec::new();
        if from < to {
            let stride = layout.slice_size.max(1);
            let last = ((to - 1) / stride).min(u64::from(layout.slices.saturating_sub(1)));
            for slice in from / stride..=last {
                let layer = if self.desc.dimension == 4 { 0 } else { slice as u32 };
                if layer >= self.layers() {
                    break;
                }
                let start = slice * stride;
                for mip in 0..self.shape.mips {
                    let Some(range) = layout.mip_range(mip) else { break };
                    if start + range.start < to && start + range.end > from {
                        hits.push((mip, layer));
                    }
                }
            }
        }
        Some(hits)
    }

    fn first_reachable_dirty_mip(&self) -> Option<u32> {
        let layers = self.layers();
        for mip in self.first_taken()..self.shape.mips {
            for layer in 0..layers {
                if !self.levels[self.index(mip, layer)].pending() {
                    continue;
                }
                let reach = self.source_span(mip, layer).map_or(SourceReach::Whole, |(at, len)| source_reach(at, len));
                if reach != SourceReach::Unshown {
                    return Some(mip);
                }
            }
        }
        None
    }

    fn take_dirty(&mut self, id: u64, paged: bool) -> Vec<(u32, u32, u32)> {
        let (image, va) = (self.native.map(|n| n.image), self.va);
        let mut unknown = false;
        let runs = self.take_dirty_with_defer(
            paged,
            source_reach,
            || {
                let floor = slot_floor(image, va);
                unknown |= floor == Err(defer_finer::NotDeferred::FloorUnknown);
                floor
            },
        );
        if unknown {
            want_floor(id, self);
        }
        runs
    }

    #[cfg(test)]
    fn take_dirty_with(
        &mut self,
        paged: bool,
        probe: impl FnMut(u64, u64) -> SourceReach,
    ) -> Vec<(u32, u32, u32)> {
        self.take_dirty_with_defer(paged, probe, || Err(defer_finer::NotDeferred::SlotRulesOff))
    }

    fn take_dirty_with_defer(
        &mut self,
        paged: bool,
        mut probe: impl FnMut(u64, u64) -> SourceReach,
        mut floor: impl FnMut() -> Result<u32, defer_finer::NotDeferred>,
    ) -> Vec<(u32, u32, u32)> {
        let layers = self.layers();
        let named = self.named_first.load(std::sync::atomic::Ordering::Relaxed);
        let (mut below, mut why) = (0, defer_finer::NotDeferred::SlotNames);
        let kept = self.defer_floor.load(std::sync::atomic::Ordering::Acquire);
        let ask = (self.first.max(kept)..named.min(self.shape.mips))
            .any(|mip| (0..layers).any(|layer| self.levels[self.index(mip, layer)].pending()));
        if kept != 0 || ask {
            (below, why) = self.defer_verdict(named, ask, &mut floor);
        }
        let mut runs: Vec<(u32, u32, u32)> = Vec::new();
        for mip in self.first..self.shape.mips {
            for layer in 0..layers {
                let i = self.index(mip, layer);
                let prior = *self.levels[i].0.get_mut();
                if prior & Level::PENDING == 0 {
                    continue;
                }
                let span = self.source_span(mip, layer);
                let len = span.map_or(0, |(_, len)| len);
                let state = self.levels[i].0.get_mut();
                if mip < below {
                    if prior & Level::MARKED != 0 {
                        if span.is_none_or(|(at, len)| probe(at, len) != SourceReach::Unshown) {
                            defer_finer::note_deferred(len);
                        }
                        *state = (prior & !Level::MARKED) | Level::DEFERRED;
                    }
                    continue;
                }
                let reach = span.map_or(SourceReach::Whole, |(at, len)| probe(at, len));
                if reach == SourceReach::Unshown {
                    if prior & (Level::DEFERRED | Level::OWED) == 0 {
                        if prior & Level::WHOLE != 0 {
                            *state = Level::WHOLE;
                            retile_reach_stats::note_kept_whole_unshown();
                        } else if !paged {
                            *state = Level::OWED;
                            retile_reach_stats::note_parked();
                        }
                    }
                    continue;
                }
                *state = if reach == SourceReach::Whole { Level::WHOLE } else { 0 };
                append_retile_run(&mut runs, mip, layer);
                if prior & Level::OWED != 0 {
                    retile_reach_stats::note_parked_cleared();
                }
                if prior & Level::DEFERRED != 0 {
                    defer_finer::note_promoted(len);
                }
                if mip < named {
                    defer_finer::note_not_deferred(why, len);
                }
            }
        }
        runs
    }

    fn reachable_dirty(&self) -> bool {
        self.dirty_from(self.first_taken())
    }

    fn mark_unsynced(&self) {
        self.unsynced.fetch_max(liveness::next_seq(), std::sync::atomic::Ordering::Release);
    }

    fn in_sync_since(&self, at: u64, len: u64, since: u64, image: bool) -> bool {
        use std::sync::atomic::Ordering;
        if !image
            || !self.from_memory()
            || self.written_by_gpu()
            || self.desc.flags & 0x4 != 0
            || self.twin.is_some()
            || self.stencil_twin.is_some()
            || self.evicted.load(Ordering::Acquire)
            || self.dormant.load(Ordering::Acquire)
            || self.gpu_write_pending.load(Ordering::Acquire) != 0
            || self.unsynced.load(Ordering::Acquire) >= since
        {
            return false;
        }
        let Some(hits) = self.byte_hits(at, len) else {
            return false;
        };
        hits.into_iter().all(|(mip, layer)| {
            mip >= self.first && self.levels[self.index(mip, layer)].0.load(Relaxed) == Level::WHOLE
        })
    }
}

fn append_retile_run(runs: &mut Vec<(u32, u32, u32)>, mip: u32, layer: u32) {
    match runs.last_mut() {
        Some((m, first, n)) if *m == mip && *first + *n == layer => *n += 1,
        _ => runs.push((mip, layer, 1)),
    }
}

fn with_uncovered_levels(
    runs: &[(u32, u32, u32)],
    uncovered: std::ops::Range<u32>,
    mut shown: impl FnMut(u32) -> bool,
) -> Vec<(u32, u32, u32)> {
    let mut out = runs.to_vec();
    let mut added = 0;
    for mip in uncovered {
        if runs.iter().any(|&(m, first, _)| m == mip && first == 0) || !shown(mip) {
            continue;
        }
        out.push((mip, 0, 1));
        added += 1;
    }
    if added != 0 {
        out.sort_unstable();
        retile_reach_stats::note_gap_retiled(added);
    }
    out
}

#[derive(Clone)]
struct GpuWriteGuard {
    _inner: Arc<GpuWriteGuardInner>,
}

struct GpuWriteGuardInner(Arc<std::sync::atomic::AtomicUsize>);

impl Drop for GpuWriteGuardInner {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::Release);
    }
}

impl GpuWriteGuard {
    fn begin(entry: &TrackedTexture) -> Self {
        use std::sync::atomic::Ordering;
        entry.gpu_write_pending.fetch_add(1, Ordering::AcqRel);
        entry.gpu_writes.fetch_add(1, Ordering::Release);
        Self {
            _inner: Arc::new(GpuWriteGuardInner(Arc::clone(&entry.gpu_write_pending))),
        }
    }
}

/// Title memory asked for without GPU access is left out of the card's page table (`cpu_only`), and committed title
/// memory no store backs has no page on the card, yet the title makes textures in both (the phone's photos, the HUD's
/// tint ramps): the CPU copies such a source into a buffer the card reads.
fn source_from_cpu(
    ctx: &'static crate::vk::VkContext,
    src_va: u64,
    len: u64,
    what: &'static str,
) -> Option<crate::vk::VkBufferAlloc> {
    use crate::vk::ffi::{
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
    };
    static TIMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if len > isize::MAX as u64 || !pengvin_linux::mem::readable(src_va as usize, len as usize) {
        return None;
    }
    let buffer = ctx
        .create_buffer(
            len,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            true,
        )
        .ok()?;
    if buffer.mapped.is_null() || buffer.device_address == 0 {
        return None;
    }
    let dst = unsafe {
        buffer.mapped.write_bytes(0, len as usize);
        std::slice::from_raw_parts_mut(buffer.mapped, len as usize)
    };
    if !read(src_va, dst) {
        return None;
    }
    let times = TIMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if times <= 8 || times.is_power_of_two() {
        tracing::info!(
            at = format_args!("{src_va:#x}"),
            len = format_args!("{len:#x}"),
            times,
            what,
            "a retile's source is in title memory the card does not read: retiled from a CPU copy"
        );
    }
    Some(buffer)
}

#[derive(Clone)]
pub(crate) struct RetileJob {
    /// The tracked texture it converts: what it gives back goes to that one, whatever else is at its address by then.
    id: u64,
    va: u64,
    desc: ResourceDesc,
    pub(super) image: Arc<NativeImage>,
    layout: Arc<texture::Texture>,
    runs: Vec<(u32, u32, u32)>,
    gpu_write: Option<GpuWriteGuard>,
}

#[derive(Default)]
struct Store {
    mapping_generation: u64,
    sweep: OnceLock<BTreeMap<u64, u64>>,
    next: u64,
    entries: crate::d3d12x::slot_map::FastMap<u64, TrackedTexture>,
    at: BTreeMap<u64, Vec<u64>>,
    buckets: crate::d3d12x::slot_map::FastMap<u64, Vec<u64>>,
    gone_dead: HashMap<(u64, Shape), (u64, u8)>,
    unmapped_whole: std::collections::VecDeque<(std::time::Instant, u64, u64)>,
}

const GONE_DEAD_KEPT: usize = 1 << 17;
const UNMAPPED_FOR: std::time::Duration = std::time::Duration::from_secs(1);

fn is_unmapped_sweep_candidate(
    e: &TrackedTexture,
    now: u64,
    idle_frames: u64,
    has_shown_pages: impl Fn(u64, u64) -> bool,
) -> bool {
    e.native.is_some()
        && e.from_memory()
        && now.saturating_sub(e.touched_frame.load(std::sync::atomic::Ordering::Relaxed))
            >= idle_frames
        && !has_shown_pages(e.va, e.reach.min(64 << 20))
}

fn whole_unmapped(e: &TrackedTexture) -> bool {
    e.mortal()
        && !e.released
        && e.vk_image
            .as_ref()
            .is_some_and(|i| !i.paged() && i.owns_memory())
        && crate::um::shown_page_counts(e.va as usize, e.live_reach().max(1) as usize).0 == 0
}

fn same_texture(a: &TrackedTexture, b: &TrackedTexture) -> bool {
    a.va == b.va && a.shape == b.shape
}

fn layout_key(e: &TrackedTexture) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    e.shape.hash(&mut h);
    h.finish()
}

const REL_SAME_VA_SAME_LAYOUT: u8 = 0;
const REL_SAME_VA_OTHER_LAYOUT: u8 = 1;
const REL_INSIDE: u8 = 2;
const REL_CONTAINS: u8 = 3;
const REL_PARTIAL: u8 = 4;
const RELATIONS: usize = 5;
const NO_RELATION: u8 = u8::MAX;

fn relation(dead: &TrackedTexture, witness: &TrackedTexture) -> u8 {
    let (d0, d1) = (dead.va, dead.va.saturating_add(dead.live_reach()));
    let (w0, w1) = (witness.va, witness.va.saturating_add(witness.live_reach()));
    if d0 == w0 {
        if dead.shape == witness.shape {
            REL_SAME_VA_SAME_LAYOUT
        } else {
            REL_SAME_VA_OTHER_LAYOUT
        }
    } else if w0 >= d0 && w1 <= d1 {
        REL_INSIDE
    } else if d0 >= w0 && d1 <= w1 {
        REL_CONTAINS
    } else {
        REL_PARTIAL
    }
}

const BUCKET: u32 = 21;
const SWEEP_PARTITION_BITS: u32 = 6;

fn sweep_key(id: u64) -> u64 {
    id.rotate_right(SWEEP_PARTITION_BITS)
}

fn buckets(at: u64, size: u64) -> std::ops::RangeInclusive<u64> {
    (at >> BUCKET)..=(at.saturating_add(size.max(1) - 1) >> BUCKET)
}

impl Store {
    fn find(&self, va: u64, desc: &ResourceDesc) -> Option<u64> {
        let ids = self.at.get(&va)?;
        let want = shape(desc);
        let want_depth = wants_depth(desc);
        let mut depth_match = None;
        let mut any_match = None;
        for &id in ids {
            let Some(e) = self.entries.get(&id) else {
                continue;
            };
            if e.shape != want {
                continue;
            }
            if e.desc.flags == desc.flags && e.desc.format == desc.format {
                return Some(id);
            }
            if refusal(&e.desc, desc).is_none() {
                if depth_match.is_none() && e.depth == want_depth {
                    depth_match = Some(id);
                }
                if any_match.is_none() {
                    any_match = Some(id);
                }
            }
        }
        depth_match.or(any_match)
    }

    fn mapping_added(&mut self) {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(1);
        self.mapping_generation = NEXT.fetch_add(1, Ordering::Relaxed);
    }

    fn visit_overlapping(&self, at: u64, len: u64, mut visit: impl FnMut(u64, &TrackedTexture)) {
        use std::cell::Cell;
        thread_local! {
            static MISSES: [Cell<(u64, u64, u64)>; 64] = const { [const { Cell::new((0, 0, 0)) }; 64] };
        }
        if len == 0 || self.buckets.is_empty() {
            return;
        }
        let end = at.saturating_add(len);
        let slot = ((at >> 12) ^ (at >> BUCKET)) as usize & 63;
        let generation = self.mapping_generation;
        let (seen, start, stop) = MISSES.with(|slots| slots[slot].get());
        if generation == seen && start <= at && end <= stop {
            return;
        }
        let mut found = false;
        for b in buckets(at, len) {
            let Some(list) = self.buckets.get(&b) else { continue };
            for &id in list {
                let Some(e) = self.entries.get(&id) else { continue };
                if e.va < end && e.va.saturating_add(e.size) > at && b == e.va.max(at) >> BUCKET {
                    found = true;
                    visit(id, e);
                }
            }
        }
        if !found {
            MISSES.with(|slots| slots[slot].set((generation, at, end)));
        }
    }

    fn overlapping(&self, at: u64, len: u64) -> Vec<u64> {
        let mut ids = Vec::new();
        self.visit_overlapping(at, len, |id, _| ids.push(id));
        ids.sort_unstable();
        ids
    }

    fn has_other_overlapping(&self, id: u64, at: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        let end = at.saturating_add(len);
        for b in buckets(at, len) {
            let Some(list) = self.buckets.get(&b) else {
                continue;
            };
            for &other in list {
                if other != id
                    && self
                        .entries
                        .get(&other)
                        .is_some_and(|e| e.va < end && e.va.saturating_add(e.size) > at)
                {
                    return true;
                }
            }
        }
        false
    }

    fn gpu_write_runs(
        &self,
        spans: impl IntoIterator<Item = (u64, u64)>,
    ) -> Vec<(u64, Vec<(u32, u32, u32)>)> {
        let mut by_texture = BTreeMap::<u64, BTreeSet<(u32, u32)>>::new();
        let seq = liveness::next_seq();
        for (at, len) in spans {
            for id in self.overlapping(at, len) {
                let entry = &self.entries[&id];
                entry.told_rewritten(at, len, seq);
                if entry.from_memory()
                    && !entry.evicted.load(std::sync::atomic::Ordering::Relaxed)
                    && let Some(hits) = entry.byte_hits(at, len)
                {
                    by_texture.entry(id).or_default().extend(
                        hits.into_iter().filter(|&(mip, _)| mip >= entry.first),
                    );
                }
            }
        }
        by_texture.into_iter()
            .filter_map(|(id, hits)| {
                let mut runs = Vec::new();
                for (mip, layer) in hits {
                    append_retile_run(&mut runs, mip, layer);
                }
                if runs.is_empty() {
                    return None;
                }
                Some((id, runs))
            })
            .collect()
    }

    fn dead_by(&self, id: u64, witness: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        if id == witness {
            return false;
        }
        let (Some(o), Some(n)) = (self.entries.get(&id), self.entries.get(&witness)) else {
            return false;
        };
        let rewritten = o.rewritten_seq.load(Relaxed);
        rewritten > o.seq.load(Relaxed)
            && n.seq.load(Relaxed) > rewritten
            && !same_texture(o, n)
            && n.live_reaches(o.va, o.va.saturating_add(o.live_reach()))
    }

    fn witness_of(&self, id: u64) -> Option<u64> {
        use std::sync::atomic::Ordering::Relaxed;
        let o = self.entries.get(&id)?;
        let rewritten = o.rewritten_seq.load(Relaxed);
        if rewritten <= o.seq.load(Relaxed) {
            return None;
        }
        let reach = o.live_reach();
        if reach == 0 {
            return None;
        }
        let end = o.va.saturating_add(reach);
        for b in buckets(o.va, reach) {
            let Some(list) = self.buckets.get(&b) else {
                continue;
            };
            for &n in list {
                if n != id
                    && self.entries.get(&n).is_some_and(|x| {
                        x.va < end
                            && x.va.saturating_add(x.size) > o.va
                            && !same_texture(o, x)
                            && x.live_reaches(o.va, end)
                            && x.seq.load(Relaxed) > rewritten
                    })
                {
                    return Some(n);
                }
            }
        }
        None
    }

    fn release_dead(
        &mut self,
        candidates: &[(u64, u64)],
        frame: u64,
    ) -> Vec<(Release, u64)> {
        use std::sync::atomic::Ordering;
        let mut releases = Vec::new();
        for &(id, witness) in candidates {
            if !self
                .entries
                .get(&id)
                .is_some_and(|e| e.mortal() && !e.covered.load(Ordering::Relaxed))
                || !self.dead_by(id, witness)
            {
                liveness::found_live();
                continue;
            }
            let rel = match (self.entries.get(&id), self.entries.get(&witness)) {
                (Some(o), Some(n)) => relation(o, n),
                _ => continue,
            };
            let Some(e) = self.entries.get_mut(&id) else {
                continue;
            };
            e.covered.store(true, Ordering::Relaxed);
            e.told_since_covered.store(false, Ordering::Relaxed);
            e.died_rel = rel;
            ANY_COVERED.store(true, Ordering::Relaxed);
            liveness::died(rel);
            let Some(image) = e.vk_image.clone() else {
                continue;
            };
            if !image.paged() {
                if image.owns_memory() {
                    let bytes = self.retire_dead(id, frame, "dead: its bytes were rewritten after the title last named it, and another shape was named over them since");
                    liveness::released_whole(bytes, false);
                }
                continue;
            }
            let level = e.shape.mips;
            let held = image.held();
            if held == 0 {
                continue;
            }
            if let Some(ticket) = image.plan_release(level) {
                e.evict(frame, held);
                releases.push((
                    Release(ReleaseJob {
                        image,
                        level,
                        ticket,
                        va: e.va,
                        guarded_id: None,
                    }),
                    e.born,
                ));
            }
        }
        releases
    }

    fn retire_dead(&mut self, id: u64, frame: u64, why: &'static str) -> u64 {
        let Some(e) = self.entries.get(&id) else {
            return 0;
        };
        let bytes = e.held();
        if self.gone_dead.len() >= GONE_DEAD_KEPT {
            self.gone_dead.clear();
        }
        self.gone_dead.insert((e.va, e.shape), (frame, e.died_rel));
        self.retire_after(id, None, &|| why.into());
        bytes
    }

    fn retire_given_back(&mut self, id: u64, frame: u64) -> u64 {
        let bytes = self.retire_dead(id, frame, "the title released the resource and its last slot went");
        super::slot_map::res_pass(|r| r.retired_on_last_slot += 1);
        bytes
    }

    fn note_unmapped(&mut self, ids: &[u64], now: std::time::Instant) {
        for &id in ids {
            if let Some(e) = self.entries.get(&id).filter(|e| whole_unmapped(e)) {
                self.unmapped_whole.push_back((
                    now,
                    id,
                    e.seq.load(std::sync::atomic::Ordering::Relaxed),
                ));
            }
        }
    }

    fn collect_unmapped_sweep_candidates(
        &self,
        cursor: &std::sync::atomic::AtomicU64,
        budget: usize,
        now: u64,
        idle_frames: u64,
        has_shown_pages: impl Fn(u64, u64) -> bool,
    ) -> Vec<u64> {
        use std::sync::atomic::Ordering;
        if budget == 0 {
            return Vec::new();
        }
        let index = self.sweep.get_or_init(|| {
            self.entries.iter().map(|(&id, e)| (sweep_key(id), e.va)).collect()
        });
        let start = cursor.load(Ordering::Relaxed);
        let mut range = index.range(start..);
        let mut evict = Vec::new();
        for (&key, &va) in range.by_ref().take(budget) {
            if has_shown_pages(va, 1) {
                continue;
            }
            let id = key.rotate_left(SWEEP_PARTITION_BITS);
            let e = &self.entries[&id];
            if is_unmapped_sweep_candidate(e, now, idle_frames, &has_shown_pages) {
                evict.push(id);
            }
        }
        cursor.store(range.next().map_or(0, |(&key, _)| key), Ordering::Relaxed);
        evict
    }

    fn retire_unmapped_sweep_candidates(
        &mut self,
        candidates: &[u64],
        now: u64,
        idle_frames: u64,
        has_shown_pages: impl Fn(u64, u64) -> bool,
    ) -> usize {
        use std::sync::atomic::Ordering;
        let mut evicted = 0usize;
        for &id in candidates {
            let still_unmapped = self.entries.get(&id).is_some_and(|e| {
                is_unmapped_sweep_candidate(e, now, idle_frames, &has_shown_pages)
                    && (!super::slot_map::rules()
                        || claim_entry(e, e.seq.load(Ordering::Relaxed))
                            == super::slot_map::Verdict::Go)
            });
            if still_unmapped {
                if self.entries[&id].owners == 0 {
                    self.retire(id, &|| "unmapped texture sweep".into());
                } else {
                    self.husk(id, now);
                }
                evicted += 1;
            }
        }
        evicted
    }

    fn retire_unmapped(&mut self, now: std::time::Instant, budget: usize, frame: u64) {
        let mut looked = 0;
        while looked < budget
            && let Some(&(at, id, seq)) = self.unmapped_whole.front()
            && now.duration_since(at) >= UNMAPPED_FOR
        {
            self.unmapped_whole.pop_front();
            looked += 1;
            let dead = self.entries.get(&id).is_some_and(|e| {
                e.seq.load(std::sync::atomic::Ordering::Relaxed) == seq && whole_unmapped(e)
            });
            if dead {
                if super::slot_map::rules()
                    && claim_entry(&self.entries[&id], seq) != super::slot_map::Verdict::Go
                {
                    self.unmapped_whole.push_back((now, id, seq));
                    continue;
                }
                if let Some(e) = self.entries.get_mut(&id) {
                    e.died_rel = NO_RELATION;
                }
                let bytes = self.retire_dead(
                    id,
                    frame,
                    "dead: the title unmapped every page of its range",
                );
                liveness::released_whole(bytes, true);
            }
        }
    }

    fn widen(&mut self, id: u64, first: u32, claim: Claim) -> bool {
        let Some(e) = self.entries.get_mut(&id) else {
            return false;
        };
        if first >= e.first {
            return false;
        }
        e.set_first(first);
        tracing::trace!(id, first, call = claim.call, mip = claim.mip, "texture claim widened");
        e.reachable_dirty() && e.queue()
    }

    fn bucket_insert(&mut self, id: u64, va: u64, size: u64) {
        self.mapping_added();
        for b in buckets(va, size) {
            let list = self.buckets.entry(b).or_default();
            if !list.contains(&id) {
                list.push(id);
            }
        }
    }

    fn bucket_remove(&mut self, id: u64, va: u64, size: u64) {
        for b in buckets(va, size) {
            if let Some(ids) = self.buckets.get_mut(&b) {
                ids.retain(|&k| k != id);
                if ids.is_empty() {
                    self.buckets.remove(&b);
                }
            }
        }
    }

    fn un_husk(&mut self, id: u64) -> bool {
        let Some((va, size)) = self.entries.get_mut(&id).and_then(|e| {
            std::mem::take(&mut e.husk).then_some((e.va, e.size))
        }) else {
            return false;
        };
        self.bucket_insert(id, va, size);
        true
    }

    fn visit_chunk(
        &self,
        cursor: Option<u64>,
        step: usize,
        mut visit: impl FnMut(u64, &TrackedTexture),
    ) -> Option<u64> {
        let step = step.max(1);
        let range = match cursor {
            Some(va) => (std::ops::Bound::Excluded(va), std::ops::Bound::Unbounded),
            None => (std::ops::Bound::Unbounded, std::ops::Bound::Unbounded),
        };
        let mut visited = 0usize;
        for (&va, ids) in self.at.range(range) {
            for &id in ids {
                if let Some(e) = self.entries.get(&id) {
                    visited += 1;
                    visit(id, e);
                }
            }
            if visited >= step {
                return Some(va);
            }
        }
        None
    }

    fn insert(&mut self, entry: TrackedTexture) -> u64 {
        self.next += 1;
        let id = self.next;
        if !self.gone_dead.is_empty()
            && let Some((gone, rel)) = self.gone_dead.remove(&(entry.va, entry.shape))
        {
            liveness::whole_back(crate::frame::current().saturating_sub(gone), rel);
        }
        self.at.entry(entry.va).or_default().push(id);
        spans::set(id, entry.va, Some(entry.size));
        if !entry.husk {
            self.mapping_added();
            for b in buckets(entry.va, entry.size) {
                self.buckets.entry(b).or_default().push(id);
            }
        }
        if let Some(index) = self.sweep.get_mut() {
            index.insert(sweep_key(id), entry.va);
        }
        self.entries.insert(id, entry);
        id
    }

    fn retire(&mut self, id: u64, why: &dyn Fn() -> String) {
        self.retire_after(id, None, why);
    }

    fn husk(&mut self, id: u64, frame: u64) -> u64 {
        use std::sync::atomic::Ordering;
        let (va, size, was_husk, held, gone, pins, born) = {
            let Some(e) = self.entries.get_mut(&id) else {
                return 0;
            };
            let held = e.vk_image.as_ref().map_or(0, |i| i.held());
            e.evict(frame, held);
            let was_husk = std::mem::replace(&mut e.husk, true);
            let pins = ResidencyPins(
                std::mem::take(&mut e.residency),
                std::mem::take(&mut e.pinned),
            );
            e.native = None;
            e.defer_floor.store(0, Ordering::Release);
            e.twin_uav_mask.store(0, Ordering::Relaxed);
            e.unmade_aliases.clear();
            let gone = (
                std::mem::take(&mut e.views),
                e.vk_image.take(),
                e.twin.take(),
                e.stencil_twin.take(),
                e.packed4.take(),
                [e.read_depth.take(), e.paired_depth.take()],
            );
            (e.va, e.size, was_husk, held, gone, pins, e.born)
        };
        if !was_husk {
            self.bucket_remove(id, va, size);
        }
        let images = images_of(&gone.1, &gone.2, &gone.3);
        images.iter().copied().for_each(super::readback::retired);
        crate::d3d12x::slot_map::gone(&images);
        sync::retire_since((gone, pins), born);
        if held == 0 {
            crate::d3d12x::slot_map::res_note(|r| r.husks_empty += 1);
        }
        held
    }

    fn retire_after(&mut self, id: u64, since: Option<u64>, why: &dyn Fn() -> String) {
        if let Some((parts, born)) = self.take_out(id, why) {
            sync::retire_since(parts, since.unwrap_or(born));
        }
    }

    fn take_out(&mut self, id: u64, why: &dyn Fn() -> String) -> Option<(impl Send + use<>, u64)> {
        let e = self.entries.remove(&id)?;
        if let Some(index) = self.sweep.get_mut() {
            index.remove(&sweep_key(id));
        }
        e.set_returning(true);
        if e.released {
            RELEASED
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&id);
        }
        if cfg!(feature = "diagnostics")
            && let Some(native) = e.native
        {
            crate::d3d12x::slot_map::destroyed_any(native.image, &why());
        }
        let images = images_of(&e.vk_image, &e.twin, &e.stencil_twin);
        images.iter().copied().for_each(super::readback::retired);
        crate::d3d12x::slot_map::gone(&images);
        if let Some(ids) = self.at.get_mut(&e.va) {
            ids.retain(|&k| k != id);
            if ids.is_empty() {
                self.at.remove(&e.va);
            }
        }
        spans::set(id, e.va, None);
        if !e.husk {
            self.bucket_remove(id, e.va, e.size);
        }
        let pins = ResidencyPins(e.residency, e.pinned);
        Some(((e.views, e.vk_image, e.twin, e.stencil_twin, e.packed4, [e.read_depth, e.paired_depth], pins), e.born))
    }

    fn get_or_insert(&mut self, va: u64, desc: &ResourceDesc, first: u32, claim: Claim) -> (u64, bool) {
        match self.find(va, desc) {
            Some(id) => (id, self.widen(id, first, claim)),
            None => {
                self.note_parted(va, desc);
                let mut entry = TrackedTexture::new(va, desc);
                entry.first = first.min(entry.shape.mips.saturating_sub(1));
                entry.reach = entry.reach_from(entry.first);
                entry.named_from(entry.first);
                tracing::trace!(va, first = entry.first, call = claim.call, mip = claim.mip, "texture claim registered");
                (self.insert(entry), false)
            }
        }
    }

    fn note_parted(&self, va: u64, desc: &ResourceDesc) {
        let want = shape(desc);
        let Some((held, reason)) = self.at.get(&va).into_iter().flatten().find_map(|id| {
            let e = self.entries.get(id).filter(|e| e.shape == want)?;
            Some((e.desc, refusal(&e.desc, desc)?))
        }) else {
            return;
        };
        note_alias_parted(va, &held, desc, reason);
    }
}

static TEXTURES: OnceLock<RwLock<Store>> = OnceLock::new();
static STORE_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
static PENDING_RETILES: Mutex<Vec<(u64, u64, u64)>> = Mutex::new(Vec::new());
static PENDING_RETILES_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static DIRTY: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static DIRTY_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static UNMAPPED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
static UNMAPPED_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[inline]
fn extend_dirty(ids: impl IntoIterator<Item = u64>) {
    let mut dirty = DIRTY.lock().unwrap_or_else(|e| e.into_inner());
    let before = dirty.len();
    dirty.extend(ids);
    if dirty.len() > before {
        DIRTY_ANY.store(true, std::sync::atomic::Ordering::Release);
    }
}

#[inline]
fn extend_pending_retiles(notices: impl IntoIterator<Item = (u64, u64, u64)>) {
    let mut pending = PENDING_RETILES.lock().unwrap_or_else(|e| e.into_inner());
    let before = pending.len();
    pending.extend(notices);
    if pending.len() > before {
        PENDING_RETILES_ANY.store(true, std::sync::atomic::Ordering::Release);
    }
}
static ALIAS_FIND_WOULD_REFUSE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ALIAS_FIND_MISSING_STORAGE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ALIAS_FIND_MISSING_COLOR_RT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ALIAS_FIND_INCOMPATIBLE_FORMAT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static VIEW_USAGE_REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AliasCompatStats {
    pub find_would_refuse: u64,
    pub find_missing_storage: u64,
    pub find_missing_color_rt: u64,
    pub find_incompatible_format: u64,
    pub view_usage_refused: u64,
}

#[cfg(test)]
pub(crate) fn alias_compat_stats() -> AliasCompatStats {
    use std::sync::atomic::Ordering;
    AliasCompatStats {
        find_would_refuse: ALIAS_FIND_WOULD_REFUSE.load(Ordering::Relaxed),
        find_missing_storage: ALIAS_FIND_MISSING_STORAGE.load(Ordering::Relaxed),
        find_missing_color_rt: ALIAS_FIND_MISSING_COLOR_RT.load(Ordering::Relaxed),
        find_incompatible_format: ALIAS_FIND_INCOMPATIBLE_FORMAT.load(Ordering::Relaxed),
        view_usage_refused: VIEW_USAGE_REFUSED.load(Ordering::Relaxed),
    }
}

fn note_alias_parted(va: u64, entry_desc: &ResourceDesc, want_desc: &ResourceDesc, reason: crate::vk::image::AliasIncompatibility) {
    use crate::vk::image::AliasIncompatibility;
    use std::sync::atomic::Ordering;
    let total = ALIAS_FIND_WOULD_REFUSE.fetch_add(1, Ordering::Relaxed) + 1;
    match reason {
        AliasIncompatibility::MissingStorageUsage => {
            ALIAS_FIND_MISSING_STORAGE.fetch_add(1, Ordering::Relaxed);
        }
        AliasIncompatibility::MissingColorAttachmentUsage => {
            ALIAS_FIND_MISSING_COLOR_RT.fetch_add(1, Ordering::Relaxed);
        }
        AliasIncompatibility::IncompatibleViewFormat { .. } => {
            ALIAS_FIND_INCOMPATIBLE_FORMAT.fetch_add(1, Ordering::Relaxed);
        }
    }
    let key = (
        entry_desc.dimension,
        entry_desc.format,
        entry_desc.flags,
        entry_desc.sample_count,
        want_desc.dimension,
        want_desc.format,
        want_desc.flags,
        want_desc.sample_count,
    );
    /// The two descriptions' dimension, format, flags and sample count.
    type AliasShape = (u32, u32, u32, u32, u32, u32, u32, u32);
    static SEEN: std::sync::LazyLock<Mutex<std::collections::HashSet<AliasShape>>> =
        std::sync::LazyLock::new(Mutex::default);
    let newly_seen = {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        seen.len() < 128 && seen.insert(key)
    };
    if newly_seen || total.is_power_of_two() {
        tracing::info!(
            va = format_args!("{va:#x}"),
            total,
            ?reason,
            entry = ?entry_desc,
            want = ?want_desc,
            "an alias of a texture's shape gets an image of its own: the texture's image cannot take its views"
        );
    }
}

fn disallowed_view_usage(resolved_view_usage: u32, image_effective_usage: u32) -> u32 {
    resolved_view_usage & !image_effective_usage
}

fn refuses_view_usage(resolved_view_usage: u32, image_effective_usage: u32, note: impl FnOnce(u64, u32)) -> bool {
    let missing = disallowed_view_usage(resolved_view_usage, image_effective_usage);
    if missing == 0 {
        return false;
    }
    note(VIEW_USAGE_REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1, missing);
    true
}

fn shape_text(d: &ResourceDesc) -> String {
    format!("dimension {} {}x{}x{} mips {} format {}", d.dimension, d.width, d.height, d.depth_or_array_size, d.mip_levels, d.format)
}

const PAGE: u64 = 64 << 10;

fn textures() -> &'static RwLock<Store> {
    TEXTURES.get_or_init(|| RwLock::new(Store::default()))
}

fn read_store() -> std::sync::RwLockReadGuard<'static, Store> {
    textures().read().unwrap_or_else(|e| e.into_inner())
}

struct WriteStoreGuard(std::sync::RwLockWriteGuard<'static, Store>);

impl std::ops::Deref for WriteStoreGuard {
    type Target = Store;
    #[inline]
    fn deref(&self) -> &Store {
        &self.0
    }
}

impl std::ops::DerefMut for WriteStoreGuard {
    #[inline]
    fn deref_mut(&mut self) -> &mut Store {
        &mut self.0
    }
}

impl Drop for WriteStoreGuard {
    fn drop(&mut self) {
        STORE_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
}

fn write_store() -> WriteStoreGuard {
    WriteStoreGuard(textures().write().unwrap_or_else(|e| e.into_inner()))
}

#[inline]
pub(crate) fn store_gen() -> u64 {
    STORE_GEN.load(std::sync::atomic::Ordering::Acquire)
}

fn visit_entries_chunked(step: usize, mut visit: impl FnMut(u64, &TrackedTexture)) {
    let mut cursor = None;
    loop {
        let next = {
            let store = read_store();
            store.visit_chunk(cursor, step, &mut visit)
        };
        match next {
            Some(va) => cursor = Some(va),
            None => break,
        }
    }
}

fn compute_size(desc: &ResourceDesc, layout: Option<&texture::Texture>) -> u64 {
    let base = if let Some(t) = layout {
        t.size.max(4096)
    } else {
        let (elem, block) = resource::element(desc.format).unwrap_or((4, 1));
        let w = desc.width.max(1).div_ceil(block);
        let h = u64::from(desc.height.max(1)).div_ceil(block);
        let d = u64::from(desc.depth_or_array_size.max(1));
        w.saturating_mul(h).saturating_mul(d).saturating_mul(elem).max(4096)
    };
    if resource::needs_host_footprint(desc, base)
        && let Some((vk_size, _)) = backend::get().and_then(|vk| vk.render_target_memory_requirements(desc))
    {
        return base.max(vk_size);
    }
    base
}

struct ReadDepth {
    view: View,
    handle: NativeImageHandle,
    image: Arc<NativeImage>,
}

impl ReadDepth {
    fn new((handle, image): (NativeImageHandle, Arc<NativeImage>)) -> Option<Self> {
        use crate::vk::ffi::{VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_VIEW_TYPE_2D};
        let view = backend::get()?.create_image_view(
            handle.image, VK_IMAGE_VIEW_TYPE_2D, handle.format, VkComponentMapping::default(),
            VkImageSubresourceRange::whole(VK_IMAGE_ASPECT_DEPTH_BIT, 1, 1),
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, 0., false,
        )?;
        Some(Self { view: View::new(view, handle.format), handle, image })
    }
}

static PAIRED: pengvin_core::cuts::Cut = pengvin_core::cuts::Cut::new(32);

fn screen_depth(desc: &ResourceDesc) -> bool {
    crate::vk::image::depth_family(desc.format) == Some(118)
        && desc.dimension == 3
        && desc.depth_or_array_size == 1
        && desc.sample_count <= 1
        && mip_count(desc) == 1
        && desc.layout != texture::LAYOUT_ROW_MAJOR
        && desc.layout != (texture::LAYOUT_SWIZZLE | texture::Swizzle::LINEAR.0)
}

type Held = (NativeImageHandle, Arc<NativeImage>);

fn depth_planes(desc: &ResourceDesc) -> Option<[Held; 3]> {
    let vk = backend::get()?;
    if !SHARED_SHADOWS.on() || !vk.ctx.host().shares_depth() || !screen_depth(desc) {
        return None;
    }
    let descs = [*desc, twin_desc(desc)?, stencil_twin_desc(desc)?].map(|desc| ResourceDesc { mip_levels: 1, ..desc });
    let [depth, storage, stencil] = vk.depth_planes(&descs)?;
    Some([
        finish_native_image(&descs[0], Arc::new(depth), false),
        finish_native_image(&descs[1], Arc::new(storage), true),
        finish_native_image(&descs[2], Arc::new(stencil), true),
    ])
}

fn paired_twin(desc: &ResourceDesc) -> Option<(ReadDepth, Held)> {
    let storage = twin_desc(desc)?;
    let vk = backend::get()?;
    let format = match storage.format {
        56 if vk.host_gfx == pengvin_shader::HostGfx::Gfx12 && desc.width * u64::from(desc.height) >= 1 << 20 => 55,
        41 if SHARED_SHADOWS.on() && vk.ctx.host().shares_depth() => 40,
        _ => return None,
    };
    if !screen_depth(desc) {
        return None;
    }
    if format == 55 {
        PAIRED.register("clears-shared-depth");
    }
    let desc = ResourceDesc { format, flags: 2, mip_levels: 1, ..*desc };
    let storage = ResourceDesc { mip_levels: 1, ..storage };
    let [depth, twin] = vk.held_shadow_pair(&desc, &storage)?;
    let depth = ReadDepth::new(finish_native_image(&desc, Arc::new(depth), false))?;
    Some((depth, finish_native_image(&storage, Arc::new(twin), true)))
}

pub(super) fn reads_the_twin(va: u64, depth: VkImage) -> bool {
    let store = read_store();
    let paired = |id: &u64| store.entries.get(id)?.paired_depth.as_ref().map(|paired| paired.handle.image);
    store.at.get(&va).is_some_and(|ids| ids.iter().filter_map(paired).any(|image| image == depth))
}

pub(super) fn read_depth(va: u64, image: VkImage) -> Option<(NativeImageHandle, VkImageView)> {
    let (id, desc) = {
        let store = read_store();
        let id = store.at.get(&va)?.iter().copied().find(|id| {
            store.entries.get(id).is_some_and(|e| e.native.is_some_and(|n| n.image == image))
        })?;
        let entry = store.entries.get(&id)?;
        if !entry.tested_in_the_twin() && entry.twin_uav_mask.load(std::sync::atomic::Ordering::Acquire) & 1 == 0 {
            return None;
        }
        if let Some(depth) = entry.paired_depth.as_ref().filter(|_| entry.tested_in_the_twin() || PAIRED.on()).or(entry.read_depth.as_ref()) {
            return Some((depth.handle, depth.view.raw));
        }
        let read_dxgi = if entry.native?.format == crate::vk::ffi::VK_FORMAT_D16_UNORM_S8_UINT { 55 } else { 40 };
        (id, ResourceDesc { format: read_dxgi, flags: 2, mip_levels: 1, depth_or_array_size: 1, ..entry.desc })
    };
    let fresh = ReadDepth::new(allocate_native_image(&desc, None, false, false)?)?;
    let mut store = write_store();
    let entry = store.entries.get_mut(&id)?;
    if entry.native?.image != image {
        return None;
    }
    let depth = entry.read_depth.get_or_insert_with(|| {
        sync::init_image(fresh.image.clone());
        Box::new(fresh)
    });
    Some((depth.handle, depth.view.raw))
}

struct Packed4 {
    views: ByView<View>,
    handle: NativeImageHandle,
    image: Arc<NativeImage>,
    scratch: crate::vk::VkBufferAlloc,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Packed4Target {
    pub proxy: NativeImageHandle,
    pub view: VkImageView,
    pub format: VkFormat,
    pub scratch: crate::d3d12x::backend::VkBuffer,
    pub scratch_va: u64,
    pub packed_at: u64,
}

pub(crate) const PACKED4_DXGI: u32 = 115;
const PACKED4_PROXY_DXGI: u32 = 28;

fn packed4_desc(desc: &ResourceDesc) -> Option<ResourceDesc> {
    let plain = desc.sample_count <= 1 && desc.dimension != 4;
    (plain && desc.format == PACKED4_DXGI && desc.flags & 0x1 != 0).then_some(ResourceDesc {
        format: PACKED4_PROXY_DXGI,
        flags: 0x1,
        ..*desc
    })
}

fn packed4_layout(desc: &ResourceDesc) -> (u64, u64) {
    let layers = u64::from(desc.depth_or_array_size.max(1));
    let texels = (desc.width.max(1) * u64::from(desc.height.max(1)) * layers).next_multiple_of(2);
    let packed_at = (texels * 4).next_multiple_of(256);
    (packed_at, packed_at + texels * 2)
}

pub(crate) fn packed4_target(va: u64, image: VkImage, key: ImageViewKey) -> Option<Packed4Target> {
    let find = |store: &Store| {
        store.at.get(&va)?.iter().copied().find(|id| {
            store
                .entries
                .get(id)
                .is_some_and(|e| e.native.is_some_and(|n| n.image == image))
        })
    };
    let (desc, format, linear) = {
        let store = read_store();
        let entry = store.entries.get(&find(&store)?)?;
        if let Some(p) = &entry.packed4
            && let Some(view) = p.views.get(&key)
        {
            let (packed_at, _) = packed4_layout(&entry.desc);
            let alloc = &p.scratch;
            return Some(Packed4Target {
                proxy: p.handle,
                view: view.raw,
                format: view.format,
                scratch: alloc.buffer,
                scratch_va: alloc.device_address,
                packed_at,
            });
        }
        let image = entry.vk_image.as_ref()?;
        (entry.desc, image.format_info.vk_format, image.linear)
    };
    let proxy_desc = packed4_desc(&desc)?;
    let ctx = crate::vk::VkContext::global().ok()?;
    if crate::vk::image::blends_into(ctx, format, linear) {
        return None;
    }
    let made = {
        let store = read_store();
        store.entries.get(&find(&store)?)?.packed4.is_none()
    };
    let fresh = if made {
        use super::kernels::{self, Kernel};
        if [Kernel::Pack4, Kernel::Unpack4]
            .into_iter()
            .any(|kernel| kernels::bound(kernel).is_none())
        {
            return None;
        }
        let (_, bytes) = packed4_layout(&desc);
        let usage = crate::vk::ffi::VK_BUFFER_USAGE_TRANSFER_SRC_BIT
            | crate::vk::ffi::VK_BUFFER_USAGE_TRANSFER_DST_BIT
            | crate::vk::ffi::VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        let scratch = match ctx.create_buffer(
            bytes,
            usage,
            crate::vk::ffi::VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            true,
        ) {
            Ok(alloc) => alloc,
            Err(why) => {
                tracing::warn!(%why, bytes, "the scratch of a 4-bit target's stand-in could not be made (#573)");
                return None;
            }
        };
        let (handle, image) = allocate_native_image(&proxy_desc, None, false, false)?;
        Some((
            Packed4 {
                views: ByView::default(),
                handle,
                image,
                scratch,
            },
            bytes,
        ))
    } else {
        None
    };
    let mut store = write_store();
    let entry = find(&store).and_then(|id| store.entries.get_mut(&id))?;
    if let Some((packed4, bytes)) = fresh
        && entry.packed4.is_none()
    {
        sync::init_image(packed4.image.clone());
        entry.packed4 = Some(packed4);
        static MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let count = MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        if count == 1 {
            tracing::info!(
                va = format!("{va:#x}"),
                width = desc.width,
                height = desc.height,
                layers = desc.depth_or_array_size,
                mips = desc.mip_levels,
                scratch_bytes = bytes,
                "a 4-bit render target is drawn through an 8-bit stand-in (#573); later ones are counted at debug level"
            );
        } else {
            tracing::debug!(va = format!("{va:#x}"), count, "another 4-bit render target gets a stand-in (#573)");
        }
    }
    let dimension = entry.desc.dimension;
    let (packed_at, _) = packed4_layout(&entry.desc);
    let p = entry.packed4.as_mut()?;
    if !p.views.contains_key(&key) {
        let proxy_key = ImageViewKey {
            dxgi_format: PACKED4_PROXY_DXGI,
            ..key
        };
        let (view, format) = make_view(p.handle, &p.image, dimension, proxy_key, true, false)?;
        p.views.insert(key, View::new(view, format));
    }
    let view = p.views.get(&key)?;
    let alloc = &p.scratch;
    Some(Packed4Target {
        proxy: p.handle,
        view: view.raw,
        format: view.format,
        scratch: alloc.buffer,
        scratch_va: alloc.device_address,
        packed_at,
    })
}

fn twin_desc(desc: &ResourceDesc) -> Option<ResourceDesc> {
    twin_desc_for(desc, crate::vk::image::format_support())
}

fn twin_desc_for(desc: &ResourceDesc, support: crate::vk::image::FormatSupport) -> Option<ResourceDesc> {
    if desc.flags & 0x6 != 0x6 {
        return None;
    }
    let format = match crate::vk::image::depth_family(desc.format)? {
        118 if !support.d16_unorm_s8_uint => 41,
        55 | 118 => 56,
        _ => 41,
    };
    Some(ResourceDesc { format, flags: 0x4, ..*desc })
}

fn stencil_twin_desc(desc: &ResourceDesc) -> Option<ResourceDesc> {
    if desc.flags & 0x6 != 0x6 {
        return None;
    }
    match crate::vk::image::depth_family(desc.format)? {
        20 | 45 | 118 => Some(ResourceDesc { format: 62, flags: 0x4, ..*desc }),
        _ => None,
    }
}

fn shadow_storage(desc: &ResourceDesc, siblings: &[ResourceDesc], screens: bool) -> Option<ResourceDesc> {
    // The pair has no allocation a later owned sibling can inherit. Keep the
    // whole group on the alias path if any of its shapes needs a separate twin.
    let eligible = |d: &ResourceDesc| {
        d.flags & 0x6 == 0x6
            && match crate::vk::image::depth_family(d.format) {
                Some(55) => true,
                Some(40) => screens && d.depth_or_array_size <= 1 && d.width != u64::from(d.height),
                _ => false,
            }
            && d.dimension == 3
            && mip_count(d) == 1
            && d.sample_count <= 1
            && d.layout != texture::LAYOUT_ROW_MAJOR
            && d.layout != (texture::LAYOUT_SWIZZLE | texture::Swizzle::LINEAR.0)
    };
    if !eligible(desc) || !siblings.iter().all(eligible) {
        return None;
    }
    twin_desc(desc)
}

fn finish_native_image(
    desc: &ResourceDesc,
    img: Arc<NativeImage>,
    twin: bool,
) -> (NativeImageHandle, Arc<NativeImage>) {
    if twin {
        img.mark_twin();
    }
    let handle = NativeImageHandle {
        image: img.image,
        format: img.format_info.vk_format,
        width: img.desc.width,
        height: img.desc.height,
        depth: img.desc.depth,
        mip_levels: img.desc.mip_levels,
        array_layers: img.desc.array_layers,
        samples: img.desc.samples,
        dimension: desc.dimension,
    };
    (handle, img)
}

fn allocate_native_image_with_reason(
    desc: &ResourceDesc,
    place: Option<(u64, u64)>,
    by_level: bool,
    twin: bool,
) -> Option<(NativeImageHandle, Arc<NativeImage>, &'static str)> {
    let vk = backend::get()?;
    let (img, reason) = vk.create_native_image_with_reason(desc, place, by_level)?;
    let (handle, img) = finish_native_image(desc, img, twin);
    Some((handle, img, reason))
}

fn shares(e: &TrackedTexture) -> bool {
    use crate::vk::shared_targets;
    let desc = &e.desc;
    let written = e.written_by_gpu() || desc.flags & 0x4 != 0 && shared_targets::storage_too();
    let scene_depth = e.depth && desc.dimension == 3 && desc.depth_or_array_size <= 1 && desc.width != u64::from(desc.height);
    e.owners != 0
        && written
        && !scene_depth
        && desc.flags & 0x6 != 0x6
        && !shared_targets::kept_apart(desc.format)
        && resource::console_linear_row_pitch(desc).is_none()
}

type Sharing = (u64, u64, ResourceDesc);

fn shares_alone(store: &Store, e: &TrackedTexture) -> Option<Sharing> {
    (shares(e) && store.at.get(&e.va).is_none_or(|ids| ids.len() < 2)).then_some((e.va, e.size, e.desc))
}

fn shared_member(&(va, size, desc): &Sharing) -> Option<crate::vk::shared_targets::Member> {
    let under = crate::um::section_pages(usize::try_from(va).ok()?, usize::try_from(size).ok()?)?;
    Some(crate::vk::shared_targets::Member::new(under, size, desc.format))
}

fn allocate_native_image_shared(one: &Sharing, others: Vec<Sharing>) -> Option<(NativeImageHandle, Arc<NativeImage>)> {
    let vk = backend::get()?;
    if !others.is_empty() {
        vk.plan_sharing(others.iter().filter_map(|other| Some((other.0, other.2, shared_member(other)?))).collect());
    }
    let image = vk.create_native_image_sharing(&one.2, one.0, shared_member(one)?)?;
    Some(finish_native_image(&one.2, image, false))
}

pub(crate) fn taken_up(resource: &Made) -> Option<NativeImageHandle> {
    let made = lookup_kept(resource);
    if made.is_none() {
        let id = resource.texture?.0.get();
        if !read_store().entries.get(&id).is_some_and(shares) {
            return None;
        }
        ensure_reaching(resource, 0, Claim { call: "a transient target taken into use", mip: 0 }, false)?;
    }
    made.or_else(|| lookup_kept(resource)).filter(|(_, image)| image.shares_memory()).map(|(handle, _)| handle)
}

fn consider_alias_candidate(
    current: &mut Option<crate::vk::memory::ImageMemory>,
    candidate: Option<crate::vk::memory::ImageMemory>,
) {
    if let Some(alloc) = candidate
        && current.as_ref().is_none_or(|cur| alloc.size > cur.size)
    {
        *current = Some(alloc);
    }
}

fn allocate_native_image_aliased_from(
    desc: &ResourceDesc,
    place: Option<(u64, u64)>,
    allocation: crate::vk::memory::ImageMemory,
    twin: bool,
) -> Option<(NativeImageHandle, Arc<NativeImage>)> {
    let vk = backend::get()?;
    let img = vk.create_native_image_aliased_from(desc, allocation, place)?;
    backend::note_target_place(desc, &img, "aliased");
    Some(finish_native_image(desc, img, twin))
}

fn allocate_native_image_aliased_min(
    desc: &ResourceDesc,
    place: Option<(u64, u64)>,
    sibling_descs: &[ResourceDesc],
    twin: bool,
) -> Option<(NativeImageHandle, Arc<NativeImage>, &'static str)> {
    let vk = backend::get()?;
    let (img, reason) = vk.create_native_image_aliased_min(desc, place, sibling_descs)?;
    backend::note_target_place(desc, &img, if reason == "bound" { reason } else { "aliased" });
    let (handle, img) = finish_native_image(desc, img, twin);
    Some((handle, img, reason))
}

fn allocate_native_image(
    desc: &ResourceDesc,
    place: Option<(u64, u64)>,
    by_level: bool,
    twin: bool,
) -> Option<(NativeImageHandle, Arc<NativeImage>)> {
    let (handle, img, _) = allocate_native_image_with_reason(desc, place, by_level, twin)?;
    Some((handle, img))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct TextureId(std::num::NonZeroU64);

pub(crate) fn created_with_size(va: u64, desc: &ResourceDesc, allocated_size: Option<u64>) -> Option<TextureId> {
    if va == 0 || desc.dimension < 2 {
        return None;
    }
    let mut store = write_store();
    let (id, queue) = store.get_or_insert(va, desc, 0, Claim { call: "the creation of its resource", mip: 0 });
    if store.entries.get(&id).is_some_and(|e| e.owners == 0 && e.vk_image.as_ref().is_some_and(|image| image.shares_memory())) {
        store.husk(id, crate::frame::current());
    }
    if desc.flags & 0x7 != 0 {
        crate::vk::shared_targets::target_made();
    }
    if let Some(e) = store.entries.get_mut(&id) {
        e.named_from(0);
        e.owners += 1;
        if let Some(room) = allocated_size
            && e.native.is_none()
            && room < e.size
        {
            e.size = room;
            spans::set(id, va, Some(room));
            e.reach = e.reach.min(room);
        }
        e.adopt_released(id);
        if e.native.is_none() && wants_depth(desc) && !e.depth {
            e.depth = true;
            e.desc.flags |= 0x2;
        }
    }
    drop(store);
    if queue {
        extend_dirty([id]);
    }
    std::num::NonZeroU64::new(id).map(TextureId)
}

fn images_of(
    image: &Option<Arc<NativeImage>>,
    twin: &Option<(NativeImageHandle, Arc<NativeImage>)>,
    stencil_twin: &Option<(NativeImageHandle, Arc<NativeImage>)>,
) -> Vec<u64> {
    image
        .iter()
        .map(|i| i.image)
        .chain(twin.iter().chain(stencil_twin).map(|(n, _)| n.image))
        .collect()
}

pub(crate) fn texture_in(at: u64, len: u64) -> bool {
    if len == 0 {
        return false;
    }
    let spans = spans::SPANS.read().unwrap_or_else(|e| e.into_inner());
    let covers = spans.range(..=at).rev().take(64).flat_map(|(_, ends)| ends.iter()).any(|&(_, end)| end > at);
    covers || spans.range(at + 1..at.saturating_add(len)).next().is_some()
}

mod spans {
    use std::collections::BTreeMap;
    use std::sync::RwLock;

    pub(super) static SPANS: RwLock<BTreeMap<u64, Vec<(u64, u64)>>> = RwLock::new(BTreeMap::new());

    pub(super) fn set(id: u64, va: u64, size: Option<u64>) {
        let mut spans = SPANS.write().unwrap_or_else(|e| e.into_inner());
        let ends = spans.entry(va).or_default();
        ends.retain(|&(k, _)| k != id);
        if let Some(size) = size {
            ends.push((id, va.saturating_add(size)));
        }
        if ends.is_empty() {
            spans.remove(&va);
        }
        drop(spans);
        if let Some(size) = size {
            crate::um::hide_card_kept(va as usize, size as usize);
        }
    }
}

fn claim_entry(e: &TrackedTexture, since: u64) -> super::slot_map::Verdict {
    let handles = images_of(&e.vk_image, &e.twin, &e.stencil_twin);
    super::slot_map::claim_all(
        &handles,
        since,
        e.seq.load(std::sync::atomic::Ordering::Relaxed),
    )
}

pub(crate) fn destroyed(texture: TextureId) {
    let id = texture.0.get();
    let mut store = write_store();
    let gone = store.entries.get_mut(&id).is_some_and(|e| {
        e.owners = e.owners.saturating_sub(1);
        e.owners == 0
    });
    if gone {
        let e = &store.entries[&id];
        let seen = super::slot_map::rules();
        let held = seen
            && e.native.is_some()
            && claim_entry(e, e.seq.load(std::sync::atomic::Ordering::Relaxed))
                != super::slot_map::Verdict::Go;
        if held {
            if cfg!(feature = "diagnostics") {
                if e.vk_image.as_ref().is_some_and(|i| !i.owns_memory()) {
                    let images = images_of(&e.vk_image, &e.twin, &e.stencil_twin);
                    let n = super::slot_map::counts_of(&images).into_iter().max().unwrap_or(0);
                    super::slot_map::res_pass(|r| {
                        r.released_borrowed_kept += 1;
                        r.borrowed_named_max = r.borrowed_named_max.max(n);
                    });
                }
                if !title_mapped(e) {
                    super::slot_map::res_pass(|r| r.released_unmapped_at_release += 1);
                }
            }
            store.entries.get_mut(&id).unwrap().set_released(id, true);
            super::slot_map::res_note(|r| r.released_kept += 1);
            return;
        }
        store.retire(id, &|| "its last resource was released".into());
    }
}

pub(crate) struct Overlapping {
    pub owner: pengvin_core::diagnostics::gpu::Owner,
    pub state: pengvin_core::diagnostics::gpu::State,
    text: String,
}

impl std::fmt::Display for Overlapping {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text)
    }
}

pub(crate) fn owners_of(at: u64, len: u64) -> Option<Vec<Overlapping>> {
    use pengvin_core::diagnostics::gpu::{Owner, State};
    let end = at.saturating_add(len.max(1));
    let store = match textures().try_read() {
        Ok(store) => store,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return None,
    };
    let mut out = Vec::new();
    for e in store.entries.values() {
        let images = [
            ("image", Owner::Texture, e.vk_image.as_ref()),
            ("depth twin", Owner::TextureDepthTwin, e.twin.as_ref().map(|(_, i)| i)),
            ("stencil twin", Owner::TextureStencilTwin, e.stencil_twin.as_ref().map(|(_, i)| i)),
        ];
        for (which, owner, image) in images {
            let Some(image) = image else { continue };
            let Some((from, size)) = image.span() else { continue };
            if from >= end || from.saturating_add(size) <= at {
                continue;
            }
            let offset = at.saturating_sub(from);
            let (state, held) = match image.try_held() {
                Some(held) => {
                    let let_go = image.paged() && offset >= held;
                    (
                        if let_go { State::LiveLetGo } else { State::Live },
                        format!("it holds {held:#x} bytes{}", if let_go { ", so that part is not held now (let go)" } else { "" }),
                    )
                }
                None => (
                    State::LiveUnknown,
                    "the bytes it holds are unavailable (another thread holds its pages' lock, not waited for)".to_owned(),
                ),
            };
            out.push(Overlapping {
                owner,
                state,
                text: format!(
                    "the {which} of the texture at {:#x}, {}, spans {from:#x}+{size:#x}: the overlap begins at offset {offset:#x}, {held}; {} owners, retiled {} times",
                    e.va,
                    shape_text(&e.desc),
                    e.owners,
                    e.retiles
                ),
            });
            if out.len() >= 4 {
                return Some(out);
            }
        }
    }
    Some(out)
}

fn retire_released(frame: u64) {
    use super::slot_map;
    let ids: Vec<_> = RELEASED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .copied()
        .collect();
    let mut unmapped = Vec::new();
    let mut bytes = 0;
    for chunk in ids.chunks(256) {
        let entries: Vec<_> = {
            let store = read_store();
            chunk
                .iter()
                .filter_map(|&id| {
                    let e = store.entries.get(&id).filter(|e| e.released)?;
                    if !title_mapped(e) {
                        unmapped.push(id);
                        return None;
                    }
                    Some((id, e.native?.image, e.credit_expired(frame)))
                })
                .collect()
        };
        let counts = slot_map::counts_of(&entries.iter().map(|&(_, image, _)| image).collect::<Vec<_>>());
        for ((id, _, expired), count) in entries.into_iter().zip(counts) {
            if count != 0 && !expired {
                continue;
            }
            let mut store = write_store();
            let Some(e) = store.entries.get_mut(&id).filter(|e| e.released) else {
                continue;
            };
            if e.credit_expired(frame) {
                e.set_returning(false);
                e.credit_through = 0;
            }
            let seq = e.seq.load(std::sync::atomic::Ordering::Relaxed);
            if count == 0 && claim_entry(e, seq) == slot_map::Verdict::Go {
                bytes += store.retire_given_back(id, frame);
            }
        }
    }
    bytes += retire_unmapped_released(&unmapped);
    if bytes >= SEND_AT_BYTES && let Err(res) = sync::send_prologue_now() {
        tracing::warn!(res, "the descriptors of released images were not cleared on the card ahead of the title's next submission");
    }
}

/// The card's descriptors name released images until the next submission. When the title changes its resolution, that can take
/// over a second, and its new images have no room on a full card before then.
const SEND_AT_BYTES: u64 = 256 << 20;

fn retire_unmapped_released(ids: &[u64]) -> u64 {
    static NAMED: Mutex<Vec<(Vec<u64>, u64, Box<dyn std::any::Any + Send>)>> = Mutex::new(Vec::new());
    let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
    for chunk in ids.chunks(64) {
        let mut store = write_store();
        for &id in chunk {
            let Some(e) = store.entries.get(&id).filter(|e| e.released && !title_mapped(e)) else { continue };
            let bytes = e.held();
            let images = images_of(&e.vk_image, &e.twin, &e.stencil_twin);
            let images = images.into_iter().map(super::slot_map::image_id).collect();
            if let Some((parts, _)) = store.take_out(id, &|| "the title released it and unmapped its memory".into()) {
                named.push((images, bytes, Box::new(parts)));
            }
        }
    }
    if named.is_empty() {
        return 0;
    }
    let left = super::slot_map::zero_slots(named.iter().flat_map(|(images, ..)| images).copied().collect());
    let settled = sync::settled();
    let mut gone = 0;
    for (_, bytes, parts) in named.extract_if(.., |(images, ..)| !images.iter().any(|id| left.contains(id))) {
        gone += bytes;
        sync::retire_since(parts, settled);
    }
    UNMAPPED_NAMED.store(!named.is_empty(), std::sync::atomic::Ordering::Relaxed);
    gone
}

pub(crate) static UNMAPPED_NAMED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

static RELEASED: Mutex<std::collections::BTreeSet<u64>> =
    Mutex::new(std::collections::BTreeSet::new());

fn title_mapped(e: &TrackedTexture) -> bool {
    crate::um::shown_page_counts(e.va as usize, e.live_reach().max(1) as usize).0 > 0
}

pub(crate) fn ensure_registered(resource: &Made, claim: Claim) -> Option<u64> {
    ensure_reaching(resource, 0, claim, true)
}

pub(crate) fn acquire(resource: &Made, claim: Claim) -> Option<(NativeImageHandle, Arc<NativeImage>)> {
    kept(ensure_registered(resource, claim)?)
}

pub(crate) fn whole(resource: &Made) -> bool {
    resource.texture.is_some_and(|key| whole_entry(key.0.get()))
}

fn whole_entry(id: u64) -> bool {
    let (va, image, already) = {
        let store = read_store();
        let Some(e) = store.entries.get(&id) else { return false };
        match e.vk_image.as_ref().filter(|i| i.paged()) {
            Some(image) => (e.va, image.clone(), e.whole),
            None => return true,
        }
    };
    if !already {
        let mut store = write_store();
        let Some(e) = store.entries.get_mut(&id) else { return false };
        if !e.vk_image.as_ref().is_some_and(|i| Arc::ptr_eq(i, &image)) {
            return false;
        }
        if !std::mem::replace(&mut e.whole, true) {
            WHOLE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    if image.reach(0) {
        return true;
    }
    static TIMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let times = TIMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if times.is_power_of_two() {
        tracing::warn!(
            va = format_args!("{va:#x}"),
            times,
            "no memory for every level of an image the card writes: the copy or resolve into it is not recorded, or its storage view not made, and the image is asked for again at the next"
        );
    }
    false
}

static WHOLE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(crate) fn made_whole() -> u64 {
    WHOLE.load(std::sync::atomic::Ordering::Relaxed)
}

fn ensure_reaching(resource: &Made, first: u32, claim: Claim, direct: bool) -> Option<u64> {
    ensure_reaching_urgent(resource, first, claim, false, direct).map(|(id, _)| id)
}

fn ensure_reaching_urgent(
    resource: &Made,
    first: u32,
    claim: Claim,
    want_urgent: bool,
    direct: bool,
) -> Option<(u64, Option<RetileJob>)> {
    let (va, desc) = (resource.address, &resource.desc);
    let registered = resource.texture.map(|t| t.0.get());
    if va == 0 || desc.dimension < 2 {
        return None;
    }
    {
        let store = read_store();
        if let Some(id) = registered.or_else(|| store.find(va, desc))
            && let Some(e) = store.entries.get(&id)
            && e.native.is_some()
            && e.first <= first
        {
            e.named_from(first);
            let queue = e.named_for_use(first, direct) && promote(id, e);
            e.name(id);
            drop(store);
            if queue {
                extend_dirty([id]);
            }
            return Some((id, None));
        }
    }
    let (id, image_desc, place, by_level, alias_primary, alias_twin, paired, sib_descs, sib_twin_descs, sharing) = {
        let mut store = write_store();
        let (id, queue) = match registered {
            Some(id) => (id, store.widen(id, first, claim)),
            None => store.get_or_insert(va, desc, first, claim),
        };
        let e = store.entries.get(&id)?;
        e.named_from(first);
        let queue = (e.named_for_use(first, direct) && promote(id, e)) || queue;
        e.name(id);
        if e.native.is_some() {
            drop(store);
            if queue {
                extend_dirty([id]);
            }
            return Some((id, None));
        }
        let image_desc = e.desc;
        let place = e.place_target();
        let by_level = e.by_level();
        let is_owned_dsv = e.owners != 0 && (e.depth || e.desc.flags & 0x2 != 0);
        let mut alias_primary = None;
        let mut alias_twin = None;
        let mut paired = None;
        let mut sib_descs = Vec::new();
        let mut sib_twin_descs = Vec::new();
        if is_owned_dsv
            && let Some(ids) = store.at.get(&va)
            && ids.len() > 1
        {
            for &sib_id in ids {
                if sib_id == id {
                    continue;
                }
                let Some(sib) = store.entries.get(&sib_id) else {
                    continue;
                };
                if sib.owners == 0 || !(sib.depth || sib.desc.flags & 0x2 != 0) {
                    continue;
                }
                sib_descs.push(sib.desc);
                if let Some(td) = twin_desc(&sib.desc) {
                    sib_twin_descs.push(td);
                }
                if sib.shared_shadow {
                    consider_alias_candidate(&mut paired, sib.vk_image.as_ref().and_then(|i| i.shared_allocation()));
                    continue;
                }
                consider_alias_candidate(
                    &mut alias_primary,
                    sib.vk_image.as_ref().and_then(|i| i.shared_allocation()),
                );
                consider_alias_candidate(
                    &mut alias_twin,
                    sib.twin.as_ref().and_then(|(_, i)| i.shared_allocation()),
                );
            }
        }
        let sharing = shares_alone(&store, e)
            .filter(|_| backend::get().is_some_and(|vk| crate::vk::shared_targets::on(vk.ctx)))
            .map(|one| {
                let plans = crate::vk::shared_targets::plan_due();
                let others = store.entries.values().filter(|e| plans && e.native.is_none());
                (one, others.filter_map(|e| shares_alone(&store, e)).collect::<Vec<_>>())
            });
        (id, image_desc, place, by_level, alias_primary, alias_twin, paired, sib_descs, sib_twin_descs, sharing)
    };
    let apart = backend::get()?.ctx.host().pairs_shadows_apart();
    let storage = shadow_storage(&image_desc, if apart { &[] } else { &sib_descs }, apart);
    let (paired, alias_primary) = match (apart, &storage) {
        (true, Some(_)) => (paired.or_else(|| alias_primary.clone()), alias_primary),
        (true, None) => (None, alias_primary.or(paired)),
        (false, _) => (paired, alias_primary),
    };
    let (planes, stencil_plane) = match sib_descs.is_empty().then(|| depth_planes(&image_desc)).flatten() {
        Some([depth, twin, stencil]) => (Some((depth, twin, "paired")), Some(stencil)),
        None => (None, None),
    };
    // Several array shapes can name this address. An existing allocation wins:
    // neither member of a pair may silently leave an owned alias group.
    let pair = if planes.is_some() {
        planes
    } else if (!DIRECT_DEPTH.on() || SHARED_SHADOWS.on())
        && (apart || alias_primary.is_none())
        && alias_twin.is_none()
        && let Some(storage) = storage
        && let Some(([depth, twin], reason)) = backend::get()?.shadow_pair(&image_desc, &storage, &sib_descs, place, paired)
    {
        Some((finish_native_image(&image_desc, Arc::new(depth), false),
            finish_native_image(&storage, Arc::new(twin), true), reason))
    } else {
        None
    };
    let shared_shadow = pair.is_some();
    let mut paired_depth = None;
    let (made, twin, bound_reason) = if let Some((depth, twin, reason)) = pair {
        (Some(depth), Some(twin), reason)
    } else {
        let made_with_reason = if let Some(alloc) = alias_primary
            && let Some((h, i)) = allocate_native_image_aliased_from(&image_desc, place, alloc, false)
        {
            Some((h, i, "aliased_dsv"))
        } else if !sib_descs.is_empty() {
            allocate_native_image_aliased_min(&image_desc, place, &sib_descs, false)
        } else if let Some((h, i)) = sharing.and_then(|(one, others)| allocate_native_image_shared(&one, others)) {
            Some((h, i, "shared"))
        } else {
            allocate_native_image_with_reason(&image_desc, place, by_level, false)
        };
        let bound_reason = made_with_reason.as_ref().map_or("", |(_, _, r)| *r);
        let made = made_with_reason.map(|(h, i, _)| (h, i));
        let twin = made.as_ref().and_then(|_| twin_desc(&image_desc)).and_then(|d| {
            if let Some(alloc) = alias_twin
                && let Some(aliased) = allocate_native_image_aliased_from(&d, None, alloc, true)
            {
                return Some(aliased);
            }
            if !sib_twin_descs.is_empty() {
                allocate_native_image_aliased_min(&d, None, &sib_twin_descs, true).map(|(h, i, _)| (h, i))
            } else if let Some((depth, twin)) = paired_twin(&image_desc) {
                paired_depth = Some(Box::new(depth));
                Some(twin)
            } else {
                allocate_native_image(&d, None, false, true)
            }
        });
        (made, twin, bound_reason)
    };
    let stencil_twin = stencil_plane.or_else(|| {
        made.as_ref().and_then(|_| stencil_twin_desc(&image_desc)).and_then(|d| allocate_native_image(&d, None, false, true))
    });
    let mut store = write_store();
    let placed = store.entries.get(&id).map(|e| e.native);
    if !matches!(placed, Some(None)) {
        made.iter()
            .chain(&twin)
            .chain(&stencil_twin)
            .for_each(|(h, _)| super::readback::retired(h.image));
        sync::retire_since((made, twin, stencil_twin, paired_depth), sync::now());
        return placed?.map(|_| (id, None));
    }
    let (native, image) = made?;
    if store.un_husk(id) {
        crate::d3d12x::slot_map::res_note(|r| r.husks_remade += 1);
    }
    let e = store.entries.get_mut(&id)?;
    e.born = sync::now();
    e.touched_frame.store(crate::frame::current(), std::sync::atomic::Ordering::Relaxed);
    e.bound_reason = bound_reason;
    e.native = Some(native);
    e.defer_floor.store(0, std::sync::atomic::Ordering::Release);
    for h in std::iter::once(native.image)
        .chain(twin.iter().chain(stencil_twin.iter()).map(|(h, _)| h.image))
    {
        crate::d3d12x::slot_map::image_born(h);
    }
    e.vk_image = Some(image);
    e.mark_unsynced();
    e.twin = twin;
    e.stencil_twin = stencil_twin;
    e.shared_shadow = shared_shadow;
    if let Some(depth) = &paired_depth {
        sync::init_image(depth.image.clone());
    }
    e.paired_depth = paired_depth;
    e.residency = crate::um::keep(e.va as usize, e.reach as usize, e.keep());
    if e.written_by_gpu() || e.desc.flags & 0x4 != 0 {
        let mirrors = e
            .vk_image
            .iter()
            .chain(e.twin.iter().map(|(_, t)| t))
            .chain(e.stencil_twin.iter().map(|(_, t)| t))
            .filter_map(|i| i.address());
        e.pinned = mirrors.map(|(at, len)| crate::um::keep(at as usize, len as usize, crate::um::Keep::Card)).collect();
    }
    for (_, twin) in e.twin.iter().chain(e.stencil_twin.iter()) {
        sync::init_image(twin.clone());
    }
    let urgent = want_urgent.then(|| take_urgent(id, e)).flatten();
    if urgent.is_none() {
        sync::init_image(e.vk_image.as_ref().unwrap().clone());
    }
    let queue = urgent.is_none() && e.reachable_dirty() && e.queue();
    drop(store);
    if queue {
        extend_dirty([id]);
    }
    Some((id, urgent))
}

fn take_urgent(id: u64, e: &mut TrackedTexture) -> Option<RetileJob> {
    if notices_held_now()
        || !e.from_memory()
        || e.queued()
        || e.twin.is_some()
        || e.stencil_twin.is_some()
        || e.evicted.load(std::sync::atomic::Ordering::Relaxed)
        || e.dormant.load(std::sync::atomic::Ordering::Acquire)
        || !e.reachable_dirty()
    {
        return None;
    }
    let job = e.retile_job(id, e.vk_image.clone()?, e.console_layout.clone()?)?;
    job.image.set_urgent_init_pending(true);
    Some(job)
}

pub(crate) fn image_memory() -> Vec<(u64, u64)> {
    let store = read_store();
    let mut out = Vec::new();
    for e in store.entries.values() {
        if let Some(image) = &e.vk_image {
            match (image.address(), image.owns_memory()) {
                (Some(own), _) => out.push(own),
                (None, false) => out.push((e.va, image.memory_size)),
                (None, true) => {}
            }
        }
        if let Some(own) = e.twin.as_ref().and_then(|(_, twin)| twin.address()) {
            out.push(own);
        }
        if let Some(own) = e.stencil_twin.as_ref().and_then(|(_, twin)| twin.address()) {
            out.push(own);
        }
    }
    drop(store);
    out.sort_unstable();
    out.dedup();
    out
}

#[cfg(feature = "frame-work")]
pub(super) const ROWS: &str = "va\tsize\tdimension\twidth\theight\tdepth\tmips\tformat\tflags\tsamples\trole\timage\tat\tbytes\tvk_format\tusage\tcreate\tlinear\tpaged\tcard_only\tshape";

#[cfg(feature = "frame-work")]
pub(super) fn rows() -> Vec<(String, Vec<(u64, u64)>)> {
    let store = read_store();
    let mut out = Vec::new();
    for e in store.entries.values() {
        let d = &e.desc;
        let whole = e.vk_image.as_ref().map(|image| ("own", image));
        let twins = [("depth twin", &e.twin), ("stencil twin", &e.stencil_twin)].into_iter().filter_map(|(role, twin)| twin.as_ref().map(|(_, image)| (role, image)));
        for (role, image) in whole.into_iter().chain(twins) {
            let (at, bytes) = image.address().unwrap_or((if image.owns_memory() { 0 } else { e.va }, image.memory_size));
            let shape = crate::vk::recorded::image_shape(image.image).map_or_else(String::new, |shape| shape.map(|word| format!("{word:x}")).join(","));
            let row = format!(
                "{:x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:x}\t{}\t{role}\t{:x}\t{at:x}\t{bytes}\t{}\t{:x}\t{:x}\t{}\t{}\t{}\t{shape}",
                e.va, e.size, d.dimension, d.width, d.height, d.depth_or_array_size, e.shape.mips, d.format, d.flags, image.desc.samples,
                image.image, image.format_info.vk_format, image.effective_usage, image.effective_flags,
                u8::from(image.linear), u8::from(image.paged()), u8::from(image.card_only())
            );
            let span = if at == 0 || bytes == 0 { Vec::new() } else { vec![(at, bytes)] };
            out.push((row, span));
        }
    }
    out
}

pub(crate) fn source_memory() -> Vec<(u64, u64)> {
    read_store()
        .entries
        .values()
        .filter(|e| e.from_memory())
        .map(|e| (e.va, e.va.saturating_add(e.size)))
        .collect()
}

pub(crate) fn target_memory(va: u64, image: VkImage) -> Option<(u64, u64)> {
    let (native, _) = native_at(va, image)?;
    match (native.address(), native.owns_memory()) {
        (Some(own), _) => Some(own),
        (None, false) => Some((va, native.memory_size)),
        (None, true) => None,
    }
}

pub(crate) fn sweep_unmapped(budget: usize, idle_frames: u64) -> usize {
    use std::sync::atomic::AtomicU64;
    static CURSOR: AtomicU64 = AtomicU64::new(0);

    if budget == 0 {
        return 0;
    }
    let now = crate::frame::current();
    let has_shown = |va: u64, len: u64| {
        crate::um::has_shown_pages(va as usize, len as usize)
    };
    let candidates = {
        let store = read_store();
        store.collect_unmapped_sweep_candidates(&CURSOR, budget, now, idle_frames, has_shown)
    };
    if candidates.is_empty() {
        return 0;
    }
    let mut store = write_store();
    store.retire_unmapped_sweep_candidates(&candidates, now, idle_frames, has_shown)
}

pub(crate) use crate::console_side::Unowned;

pub(crate) fn unowned() -> Unowned {
    let store = read_store();
    let mut u = Unowned::default();
    for e in store.entries.values().filter(|e| e.owners == 0) {
        let Some(image) = e.vk_image.as_ref().filter(|i| i.owns_memory()) else {
            continue;
        };
        u.images += 1;
        u.bytes += image.held();
        if !crate::um::holds(e.va as usize, e.reach.max(1) as usize) {
            u.unmapped += 1;
            u.unmapped_bytes += image.held();
        }
    }
    u
}

pub(crate) fn ensure_view(
    resource: &Made,
    key: ImageViewKey,
) -> Option<(NativeImageHandle, VkImageView, VkFormat)> {
    let id = ensure_reaching(resource, key.first_read(), view_claim(key), true)?;
    view_of(id, &resource.desc, key, None, |native, view, _| (native, view.raw, view.format))
}

pub(super) fn with_view<R>(
    resource: &Made,
    key: ImageViewKey,
    alias: Option<ImageViewKey>,
    want_urgent: bool,
    use_view: impl FnOnce(NativeImageHandle, &View, Option<VkImageView>) -> R,
) -> Option<(R, Option<RetileJob>)> {
    let (id, urgent) = ensure_reaching_urgent(resource, key.first_read(), view_claim(key), want_urgent, false)?;
    if let Some(value) = view_of(id, &resource.desc, key, alias, use_view) {
        return Some((value, urgent));
    }
    if let Some(job) = urgent {
        sync::enqueue_urgent(job, None);
    }
    None
}

fn view_claim(key: ImageViewKey) -> Claim {
    let call = if key.usage & crate::vk::ffi::VK_IMAGE_USAGE_STORAGE_BIT != 0 {
        "an unordered-access view"
    } else if key.usage & crate::vk::ffi::VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT != 0 {
        "a render target bound"
    } else if key.usage & crate::vk::ffi::VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT != 0 {
        "a depth target bound"
    } else {
        "a shader resource view"
    };
    Claim { call, mip: key.first_read() }
}

fn view_of<R>(
    id: u64,
    desc: &ResourceDesc,
    key: ImageViewKey,
    alias: Option<ImageViewKey>,
    use_view: impl FnOnce(NativeImageHandle, &View, Option<VkImageView>) -> R,
) -> Option<R> {
    {
        let store = read_store();
        let entry = store.entries.get(&id)?;
        if key.usage & crate::vk::ffi::VK_IMAGE_USAGE_STORAGE_BIT != 0 {
            entry.storage_view_asked();
        }
        let alias_view = match alias {
            Some(alias) => entry.alias_held(alias),
            None => Some(None),
        };
        if let Some(view) = entry.views.get(&key)
            && let Some(alias_view) = alias_view
        {
            let (owner, image, attachment, stencil) = entry.view_owner(key)?;
            if !attachment && key.usage & crate::vk::ffi::VK_IMAGE_USAGE_STORAGE_BIT != 0 {
                entry.twin_uav_mask.fetch_or(1u8 << u8::from(stencil), std::sync::atomic::Ordering::Release);
            }
            if super::slot_map::rules() {
                image.keep_levels(key.base_mip);
            }
            return Some(use_view(owner, view, alias_view));
        }
    }
    if key.usage & crate::vk::ffi::VK_IMAGE_USAGE_STORAGE_BIT != 0 && !whole_entry(id) {
        return None;
    }
    let mut store = write_store();
    let entry = store.entries.get_mut(&id)?;
    let (native, image, attachment, stencil) = entry.view_owner(key)?;
    if !attachment && key.usage & crate::vk::ffi::VK_IMAGE_USAGE_STORAGE_BIT != 0 {
        entry.twin_uav_mask.fetch_or(1u8 << u8::from(stencil), std::sync::atomic::Ordering::Release);
    }
    if super::slot_map::rules() {
        image.keep_levels(key.base_mip);
    }
    entry.view(desc, native, &image, key, attachment, stencil)?;
    let alias = alias.and_then(|alias| {
        entry.alias(alias, |entry| {
            entry.view(desc, native, &image, alias, attachment, stencil)
        })
    });
    Some(use_view(native, entry.views.get(&key)?, alias))
}

impl TrackedTexture {
    fn alias_held(&self, key: ImageViewKey) -> Option<Option<VkImageView>> {
        if let Some(view) = self.views.get(&key) {
            return Some(Some(view.raw));
        }
        self.unmade_aliases.contains(&key).then_some(None)
    }

    fn alias(
        &mut self,
        key: ImageViewKey,
        make: impl FnOnce(&mut Self) -> Option<(VkImageView, VkFormat)>,
    ) -> Option<VkImageView> {
        if let Some(view) = self.views.get(&key) {
            return Some(view.raw);
        }
        if self.unmade_aliases.contains(&key) {
            return None;
        }
        let made = make(self).map(|(view, _)| view);
        if made.is_none() {
            self.unmade_aliases.insert(key);
        }
        made
    }

    fn view(
        &mut self,
        desc: &ResourceDesc,
        native: NativeImageHandle,
        image: &NativeImage,
        key: ImageViewKey,
        attachment: bool,
        stencil: bool,
    ) -> Option<(VkImageView, VkFormat)> {
        if let Some(view) = self.views.get(&key) {
            return Some((view.raw, view.format));
        }
        if !attachment && !stencil && self.twin.is_some() && !self.tested_in_the_twin() {
            if !self.read_as_drawn() {
                twin_view_resized(desc, image, key.dxgi_format);
            } else if !self.shared_shadow && key.usage & crate::vk::ffi::VK_IMAGE_USAGE_STORAGE_BIT == 0 && !reads_fractions(key.dxgi_format) {
                static SEEN: std::sync::Once = std::sync::Once::new();
                SEEN.call_once(|| tracing::warn!(resource_format = desc.format, view_format = key.dxgi_format,
                    "the title reads depth as whole numbers, and the drawn texture gives fractions: dev.gpu.direct_depth=false copies it instead"));
            }
        }
        let made = make_view(native, image, desc.dimension, key, attachment, stencil);
        let (view, format) = made?;
        self.made(key, view, format);
        Some((view, format))
    }

    fn made(&mut self, key: ImageViewKey, view: VkImageView, format: VkFormat) {
        self.views.insert(key, View::new(view, format));
        self.unmade_aliases.remove(&key);
    }

    fn view_owner(
        &self,
        key: ImageViewKey,
    ) -> Option<(NativeImageHandle, Arc<NativeImage>, bool, bool)> {
        let native = self.native?;
        let attachment = key.usage
            & (crate::vk::ffi::VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                | crate::vk::ffi::VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)
            != 0;
        let has_stencil = self.stencil_twin.is_some()
            || self
                .vk_image
                .as_ref()
                .is_some_and(|i| i.format_info.has_stencil);
        let stencil = key.is_stencil() || (has_stencil && matches!(key.dxgi_format, 60..=62));
        let in_twin = key.usage & crate::vk::ffi::VK_IMAGE_USAGE_STORAGE_BIT != 0
            || !self.read_as_drawn()
            || self.shared_shadow && !reads_fractions(key.dxgi_format);
        let (native, image) = if !attachment && stencil {
            match self.stencil_twin.as_ref().filter(|_| in_twin) {
                Some((handle, twin)) => (*handle, twin.clone()),
                None => (native, self.vk_image.clone()?),
            }
        } else if !attachment {
            match self.twin.as_ref().filter(|_| in_twin) {
                Some((handle, twin)) => (*handle, twin.clone()),
                None => (native, self.vk_image.clone()?),
            }
        } else {
            (native, self.vk_image.clone()?)
        };
        Some((native, image, attachment, stencil))
    }
}

fn reads_fractions(dxgi_format: u32) -> bool {
    use pengvin_shader::spirv::indexed_abi::{NUM_F32, dxgi_numeric_class};
    dxgi_numeric_class(dxgi_format) == NUM_F32
}

fn stencil_in_green(dxgi_format: u32, mapping: u32) -> u32 {
    if !crate::vk::image::is_stencil_view(dxgi_format) {
        return mapping;
    }
    (0..4).fold(mapping, |m, c| match (mapping >> (3 * c)) & 7 {
        1 => m & !(7 << (3 * c)),
        0 => m & !(7 << (3 * c)) | 4 << (3 * c),
        _ => m,
    })
}

fn twin_view_resized(desc: &ResourceDesc, twin: &NativeImage, view_dxgi: u32) {
    let Some(view) = crate::vk::image::dxgi_format_info(view_dxgi) else {
        return;
    };
    if view.element_bytes == twin.format_info.element_bytes {
        return;
    }
    static SEEN: Mutex<Option<BTreeSet<(u32, u32)>>> = Mutex::new(None);
    if SEEN
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(BTreeSet::new)
        .insert((desc.format, view_dxgi))
    {
        tracing::warn!(
            resource_format = desc.format,
            view_format = view_dxgi,
            twin_format = twin.format_info.dxgi_format,
            "a view of a depth twin with another texel size is made in the twin's format"
        );
    }
}

fn make_view(
    native: NativeImageHandle,
    image: &NativeImage,
    dimension: u32,
    key: ImageViewKey,
    attachment: bool,
    stencil: bool,
) -> Option<(VkImageView, VkFormat)> {
    let vk = backend::get()?;
    let (vk_format, aspect_mask) = crate::vk::image::view_format(&image.format_info, key.dxgi_format, attachment, stencil);
    // A1R5G5B5 can be sampled even when the driver lacks storage support for it. Keep the
    // same texel bytes and let the indexed shader pack and unpack the storage view.
    let vk_format = if vk_format == crate::vk::ffi::VK_FORMAT_A1R5G5B5_UNORM_PACK16
        && key.usage == crate::vk::ffi::VK_IMAGE_USAGE_STORAGE_BIT
        && matches!(vk.descriptors, super::descriptors::DescriptorBackend::Indexed(_))
        && crate::vk::image::view_usage(vk.ctx, vk_format, key.usage, image.linear) != key.usage
    {
        crate::vk::ffi::VK_FORMAT_R16_UINT
    } else {
        vk_format
    };
    if !image.allows_view_format(vk_format) {
        tracing::warn!(
            res_dxgi = image.desc.dxgi_format,
            res_vk = image.format_info.vk_format,
            view_dxgi = key.dxgi_format,
            view_vk = vk_format,
            usage = format_args!("{:#x}", key.usage),
            img_flags = format_args!("{:#x}", image.effective_flags),
            view_formats = ?&image.view_formats[..image.view_format_count as usize],
            "view format excluded by narrowed color RT flags"
        );
        return None;
    }
    let resolved_usage = crate::vk::image::view_usage(vk.ctx, vk_format, key.usage, image.linear);
    if refuses_view_usage(resolved_usage, image.effective_usage, |times, missing_usage| {
        if times <= 32 || times.is_power_of_two() {
            tracing::warn!(
                times,
                res_dxgi = image.desc.dxgi_format,
                res_vk = image.format_info.vk_format,
                view_dxgi = key.dxgi_format,
                view_vk = vk_format,
                raw_usage = format_args!("{:#x}", key.usage),
                view_usage = format_args!("{:#x}", resolved_usage),
                img_usage = format_args!("{:#x}", image.effective_usage),
                missing_usage = format_args!("{:#x}", missing_usage),
                img_flags = format_args!("{:#x}", image.effective_flags),
                "view usage excluded by image effective_usage"
            );
        }
    }) {
        return None;
    }
    let format = vk_format as VkFormat;
    let mips = native.mip_levels.max(1);
    let layers = if dimension == 4 { 1 } else { native.array_layers.max(1) };
    let base_mip = key.base_mip.min(mips - 1);
    let base_layer = key.base_layer.min(layers - 1);
    let mut layer_count = key.layer_count.max(1).min(layers - base_layer);
    match key.view_type {
        3 => layer_count = 6,
        6 => layer_count = layer_count / 6 * 6,
        _ => {}
    }
    if layer_count == 0 || base_layer + layer_count > layers {
        return None;
    }
    let range = VkImageSubresourceRange {
        aspectMask: aspect_mask,
        baseMipLevel: base_mip,
        levelCount: key.mip_count.max(1).min(mips - base_mip),
        baseArrayLayer: base_layer,
        layerCount: layer_count,
    };
    let components: VkComponentMapping = backend::d3d12_swizzle_to_vk(view_mapping(&image.format_info, &key, attachment, stencil));
    let view =
        vk.create_image_view(native.image, key.view_type, format, components, range, key.usage, f32::from_bits(key.min_lod), image.linear);
    if view.is_none() {
        tracing::warn!(
            res_dxgi = image.desc.dxgi_format,
            res_vk = image.format_info.vk_format,
            view_dxgi = key.dxgi_format,
            view_vk = format,
            usage = format_args!("{:#x}", key.usage),
            img_usage = format_args!("{:#x}", image.effective_usage),
            img_flags = format_args!("{:#x}", image.effective_flags),
            width = image.desc.width,
            height = image.desc.height,
            "vkCreateImageView failed"
        );
    }
    Some((view?, format))
}

pub(crate) fn view_mapping(format_info: &crate::vk::image::FormatInfo, key: &ImageViewKey, attachment: bool, stencil: bool) -> u32 {
    if crate::vk::image::alpha_in_red(format_info, key.dxgi_format) {
        (0..4).fold(key.swizzle_mapping & !0xfff, |m, c| {
            let source = match (key.swizzle_mapping >> (3 * c)) & 7 {
                0..=2 => 4,
                3 => 0,
                s => s,
            };
            m | (source << (3 * c))
        })
    } else if stencil && !attachment && key.usage & crate::vk::ffi::VK_IMAGE_USAGE_STORAGE_BIT == 0 {
        stencil_in_green(key.dxgi_format, key.swizzle_mapping)
    } else {
        key.swizzle_mapping
    }
}

struct Zero {
    native: NativeImageHandle,
    image: Arc<NativeImage>,
    views: ByView<View>,
}

/// By format, dimension and whether it is depth.
type Zeros = HashMap<(u32, u32, bool), Option<Zero>>;

static ZEROS: std::sync::LazyLock<Mutex<Zeros>> = std::sync::LazyLock::new(Mutex::default);

fn make_zero(desc: &ResourceDesc, depth: bool) -> Option<Zero> {
    let side = resource::element(desc.format).map_or(1, |(_, block)| block.max(1));
    let tiny = ResourceDesc {
        width: side,
        height: if desc.dimension == 2 { 1 } else { side as u32 },
        depth_or_array_size: if desc.dimension == 3 { 6 } else { 1 },
        mip_levels: 1,
        sample_count: 1,
        sample_quality: 0,
        flags: if depth { 0x2 } else { 0 },
        ..*desc
    };
    let (image, _) = backend::get()?.create_native_image(&tiny, None, false)?;
    let (native, image) = finish_native_image(&tiny, image, false);
    sync::zero_image(image.clone());
    Some(Zero { native, image, views: ByView::default() })
}

pub(crate) fn zero_view(desc: &ResourceDesc, key: ImageViewKey) -> Option<VkImageView> {
    if desc.sample_count > 1 || key.usage & crate::vk::ffi::VK_IMAGE_USAGE_STORAGE_BIT != 0 {
        return None;
    }
    let depth = wants_depth(desc);
    let mut zeros = ZEROS.lock().unwrap_or_else(|e| e.into_inner());
    let zero = zeros.entry((desc.format, desc.dimension, depth)).or_insert_with(|| make_zero(desc, depth)).as_mut()?;
    let key = ImageViewKey {
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: if matches!(key.view_type, 3 | 6) { 6 } else { 1 },
        min_lod: 0,
        plane_slice: 0,
        ..key
    };
    if let Some(view) = zero.views.get(&key) {
        return Some(view.raw);
    }
    let (view, format) = make_view(zero.native, &zero.image, desc.dimension, key, false, key.is_stencil())?;
    zero.views.insert(key, View::new(view, format));
    Some(view)
}

fn twin_source(store: &Store, va: u64, image: VkImage) -> Option<&TrackedTexture> {
    let entry = store.at.get(&va)?.iter().filter_map(|id| store.entries.get(id)).find(|e| e.native.is_some_and(|n| n.image == image))?;
    entry.touch_audit(crate::frame::current());
    Some(entry)
}

pub(crate) fn depth_twin(va: u64, image: VkImage) -> Option<(NativeImageHandle, Arc<NativeImage>)> {
    twin_source(&read_store(), va, image)?.twin.clone()
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Twins {
    pub depth: Option<NativeImageHandle>,
    pub stencil: Option<NativeImageHandle>,
    pub shared: bool,
    pub tested: bool,
}

pub(crate) fn twins(va: u64, image: VkImage) -> Twins {
    let store = read_store();
    let Some(entry) = twin_source(&store, va, image).filter(|entry| !entry.read_as_drawn()) else {
        return Twins::default();
    };
    Twins {
        depth: entry.twin.as_ref().map(|(h, _)| *h),
        stencil: entry.stencil_twin.as_ref().map(|(h, _)| *h),
        shared: entry.shared_shadow,
        tested: entry.tested_in_the_twin(),
    }
}

pub(crate) struct DrawnApart {
    pub drawn: NativeImageHandle,
    pub read_as_drawn: bool,
    pub planes: [Option<NativeImageHandle>; 2],
    pub target: Option<VkImageView>,
    pub views: [Option<VkImageView>; 2],
    pub written: u8,
}

pub(crate) fn drawn_apart(resource: &Made) -> Option<DrawnApart> {
    let store = read_store();
    store.entries.get(&resource.texture?.0.get()).filter(|entry| !entry.shared_shadow && !entry.tested_in_the_twin())?.drawn_apart()
}

/// The depth image over the memory compute writes, where both are the same bytes.
pub(crate) fn drawn_over_storage(resource: &Made) -> Option<VkImage> {
    let store = read_store();
    let entry = store.entries.get(&resource.texture?.0.get()).filter(|entry| entry.shared_shadow)?;
    Some(entry.native?.image)
}

pub(crate) fn tested_apart(resource: &Made) -> Option<DrawnApart> {
    let id = resource.texture.filter(|_| resource.desc.flags & 0x6 == 0x6)?.0.get();
    read_store().entries.get(&id).filter(|entry| entry.tested_in_the_twin())?.drawn_apart()
}

pub(crate) fn drawn_at(va: u64, image: VkImage) -> Option<DrawnApart> {
    twin_source(&read_store(), va, image)?.drawn_apart()
}

pub(crate) fn twin_uav_mask(va: u64, image: VkImage) -> u8 {
    let store = read_store();
    let Some(entry) = store
        .at
        .get(&va)
        .and_then(|ids| ids.iter().filter_map(|id| store.entries.get(id)).find(|e| e.native.is_some_and(|n| n.image == image)))
    else {
        return 0b11;
    };
    entry.twin_uav_mask.load(std::sync::atomic::Ordering::Acquire)
}

impl TrackedTexture {
    fn drawn_apart(&self) -> Option<DrawnApart> {
        Some(DrawnApart {
            drawn: self.native?,
            read_as_drawn: self.read_as_drawn(),
            planes: [&self.twin, &self.stencil_twin].map(|twin| twin.as_ref().map(|(handle, _)| *handle)),
            target: self.vk_image.as_ref().and_then(|image| image.dsv_view),
            views: [&self.twin, &self.stencil_twin].map(|twin| twin.as_ref().map(|(_, image)| image.default_view)),
            written: self.twin_uav_mask.load(std::sync::atomic::Ordering::Acquire),
        })
    }

    fn tested_in_the_twin(&self) -> bool {
        DIRECT_DEPTH.on() && self.paired_depth.is_some()
    }

    fn read_as_drawn(&self) -> bool {
        DIRECT_DEPTH.on() && self.paired_depth.is_none() && (DIRECT_STENCIL_DEPTH.on() || !self.stencil_between_depths())
    }

    fn stencil_between_depths(&self) -> bool {
        let (Some(image), Some((_, depth))) = (&self.vk_image, &self.twin) else { return false };
        self.stencil_twin.is_some() && image.memory_size > depth.memory_size + depth.memory_size / 2
    }

    fn note_twin_uav(&self, stencil: bool) {
        self.twin_uav_mask
            .fetch_or(1u8 << u8::from(stencil), std::sync::atomic::Ordering::Release);
    }

    fn select_twin_for_descriptor(
        &self,
        descriptor_va: u64,
        depth_handle: Option<NativeImageHandle>,
        stencil: Option<(NativeImageHandle, Option<u64>)>,
    ) -> Option<NativeImageHandle> {
        if descriptor_va != 0
            && let Some((handle, Some(at))) = stencil
            && at == descriptor_va
        {
            self.note_twin_uav(true);
            return Some(handle);
        }
        depth_handle.inspect(|_| self.note_twin_uav(false))
    }
}

pub(crate) fn twin_for_descriptor(va: u64, image: VkImage, descriptor_va: u64) -> Option<NativeImageHandle> {
    let store = read_store();
    let entry = store
        .at
        .get(&va)?
        .iter()
        .filter_map(|id| store.entries.get(id))
        .find(|e| e.native.is_some_and(|n| n.image == image))?;
    entry.touch_audit(crate::frame::current());
    let depth_handle = entry.twin.as_ref().map(|(handle, _)| *handle);
    let stencil = entry
        .stencil_twin
        .as_ref()
        .map(|(handle, stwin)| (*handle, stwin.address().map(|(at, _)| at)));
    entry.select_twin_for_descriptor(descriptor_va, depth_handle, stencil)
}

pub(crate) fn twin_for_plane(va: u64, image: VkImage, stencil: bool) -> Option<NativeImageHandle> {
    let store = read_store();
    let entry = store
        .at
        .get(&va)?
        .iter()
        .filter_map(|id| store.entries.get(id))
        .find(|e| e.native.is_some_and(|n| n.image == image))?;
    entry.touch_audit(crate::frame::current());
    if stencil && let Some((handle, _)) = &entry.stencil_twin {
        entry.note_twin_uav(true);
        return Some(*handle);
    }
    entry.twin.as_ref().map(|(handle, _)| *handle).inspect(|_| entry.note_twin_uav(false))
}

pub(crate) fn from_slot(va: u64, id: u64) -> Option<Arc<NativeImage>> {
    if id == 0 {
        return None;
    }
    let store = read_store();
    store.at.get(&va)?.iter().filter_map(|key| store.entries.get(key))
        .flat_map(|e| e.vk_image.iter().chain(e.stencil_twin.iter().map(|(_, image)| image)))
        .find(|native| super::slot_map::image_id(native.image) == id).cloned()
}

pub(super) fn memory_of(va: u64, id: u64) -> Option<(u64, u64)> {
    const KEPT: usize = 256;
    thread_local! {
        static SEEN: std::cell::Cell<[(u64, u64, u64, u64); KEPT]> = const { std::cell::Cell::new([(0, 0, 0, 0); KEPT]) };
    }
    if super::streamed_textures::handles::is_handle(va) {
        return Some((va, 1));
    }
    let slot = id as usize % KEPT;
    SEEN.with(|seen| {
        let seen = seen.as_array_of_cells();
        let (kept, address, revision, bytes) = seen[slot].get();
        let generation = store_gen();
        if id != 0 && kept == id && va == address && revision == generation {
            return Some((va, bytes));
        }
        let store = textures().try_read().ok()?;
        let bytes = store
            .at
            .get(&va)?
            .iter()
            .filter_map(|key| store.entries.get(key))
            .map(|e| e.vk_image.as_ref().filter(|image| !image.owns_memory()).map_or(e.size, |image| e.size.max(image.memory_size)))
            .max()?;
        seen[slot].set((id, va, generation, bytes));
        Some((va, bytes))
    })
}

pub(super) fn memory_of_resource(made: &Made) -> Option<(u64, u64)> {
    let bytes = if made.desc.dimension < 2 {
        made.desc.width
    } else {
        let tracked = made.texture.and_then(|id| memory_of(made.address, id.0.get()));
        match tracked {
            Some((_, bytes)) => bytes,
            None => crate::resource::texture_layout(&made.desc)?.size,
        }
    };
    (made.address != 0 && bytes != 0).then(|| (made.address, made.address.saturating_add(bytes)))
}

pub(super) fn memory_of_target(va: u64, image: VkImage) -> Option<(u64, u64)> {
    match memory_of(va, image >> 4) {
        Some((_, bytes)) => (va != 0 && bytes != 0).then(|| (va, va.saturating_add(bytes))),
        None => own_memory_of_target(va, image),
    }
}

pub(super) fn own_memory_of_target(va: u64, image: VkImage) -> Option<(u64, u64)> {
    let (native, size) = native_at(va, image)?;
    let bytes = if native.owns_memory() { size } else { size.max(native.memory_size) };
    (va != 0 && bytes != 0).then(|| (va, va.saturating_add(bytes)))
}

pub(crate) fn native_at(va: u64, image: VkImage) -> Option<(Arc<NativeImage>, u64)> {
    native_at_with_flags(va, image).map(|(native, size, _)| (native, size))
}

pub(super) fn native_at_with_flags(va: u64, image: VkImage) -> Option<(Arc<NativeImage>, u64, u32)> {
    let store = read_store();
    let e = store.at.get(&va)?.iter().filter_map(|id| store.entries.get(id)).find(|e| e.native.is_some_and(|n| n.image == image))?;
    Some((e.vk_image.clone()?, e.size, e.desc.flags))
}

pub(crate) fn lookup(resource: &Made) -> Option<(NativeImageHandle, ResourceDesc)> {
    lookup_with_shadow_gen(resource).0.map(|(image, desc, _)| (image, desc))
}

pub(crate) fn lookup_with_shadow_gen(resource: &Made) -> (Option<(NativeImageHandle, ResourceDesc, bool)>, u64) {
    let store = read_store();
    let generation = STORE_GEN.load(std::sync::atomic::Ordering::Acquire);
    let found = resource.texture.and_then(|id| {
        let entry = store.entries.get(&id.0.get())?;
        entry.touch_audit(crate::frame::current());
        Some((entry.native?, entry.desc, entry.shared_shadow))
    });
    (found, generation)
}

pub(crate) fn lookup_kept(resource: &Made) -> Option<(NativeImageHandle, Arc<NativeImage>)> {
    kept(resource.texture?.0.get())
}

fn kept(id: u64) -> Option<(NativeImageHandle, Arc<NativeImage>)> {
    let store = read_store();
    let entry = store.entries.get(&id)?;
    entry.touch_audit(crate::frame::current());
    Some((entry.native?, entry.vk_image.clone()?))
}

pub(crate) fn clear_dirty(va: u64, image: VkImage) {
    if va == 0 {
        return;
    }
    let store = read_store();
    let Some(ids) = store.at.get(&va) else {
        return;
    };
    let frame = crate::frame::current();
    for id in ids {
        if let Some(e) = store.entries.get(id)
            && e.native.is_some_and(|n| n.image == image)
        {
            e.clear_pending();
            e.mark_unsynced();
            e.touch_audit(frame);
        }
    }
}

pub(crate) fn sort_retile_jobs(jobs: &mut [RetileJob]) {
    if jobs.len() > 1 {
        jobs.sort_unstable_by_key(|j| {
            let is_multi_2d = j.image.desc.image_type == crate::vk::ffi::VK_IMAGE_TYPE_2D
                && j.image.desc.array_layers <= 1
                && j.runs.len() >= 2;
            (
                is_multi_2d,
                j.image.desc.image_type,
                j.image.desc.array_layers > 1,
                j.image.format_info.element_bytes,
            )
        });
    }
}

pub(crate) fn prepare_retile_job(job: &RetileJob) {
    let Some(plane) = job.layout.planes.first() else {
        return;
    };
    let src_va = job.va.wrapping_add(plane.offset);
    let source_len = plane.layout.slice_size.saturating_mul(u64::from(plane.layout.slices.max(1))).max(1);
    if job.desc.dimension == 4 {
        if !job.runs.is_empty() && src_va != 0 {
            crate::um::flush_pending_reveals_overlapping(src_va as usize, source_len.max(1) as usize);
        }
    } else if src_va != 0 {
        let mut lo = u64::MAX;
        let mut hi = 0u64;
        for &(mip, base_layer, count) in &job.runs {
            if let Some((at, len)) = layout_mip_span(job.va, false, plane, mip, base_layer) {
                let slice_stride = plane.layout.slice_size.max(1);
                let end = at
                    .saturating_add(u64::from(count.saturating_sub(1)) * slice_stride)
                    .saturating_add(len);
                lo = lo.min(at);
                hi = hi.max(end);
            } else {
                lo = lo.min(src_va);
                hi = hi.max(src_va.saturating_add(source_len));
            }
        }
        if lo < hi {
            crate::um::flush_pending_reveals_overlapping(lo as usize, (hi - lo).max(1) as usize);
        }
    }
    if job.image.paged()
        && let Some(min_mip) = job.runs.iter().map(|r| r.0).min()
    {
        let _ = job.image.prepare_reach(min_mip);
    }
}

pub(crate) fn prepare_pending_unlocked() {
    if PENDING_RETILES_ANY.load(std::sync::atomic::Ordering::Acquire)
        || UNMAPPED_ANY.load(std::sync::atomic::Ordering::Acquire)
    {
        settle_pending();
    }
    if !DIRTY_ANY.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let ids = DIRTY.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if ids.is_empty() {
        return;
    }
    let mut reveal_spans: Vec<(u64, u64)> = Vec::new();
    let mut to_reach: Vec<(Arc<NativeImage>, u32)> = Vec::new();
    {
        let store = read_store();
        for id in ids {
            let Some(entry) = store.entries.get(&id) else {
                continue;
            };
            if !entry.from_memory()
                || entry.evicted.load(std::sync::atomic::Ordering::Relaxed)
                || entry.dormant.load(std::sync::atomic::Ordering::Acquire)
            {
                continue;
            }
            let Some(image) = entry.vk_image.as_ref().filter(|i| !i.urgent_init_pending()) else {
                continue;
            };
            if entry.va != 0 && entry.size != 0 && entry.dirty_from(0) {
                reveal_spans.push((entry.va, entry.size));
            }
            if image.paged()
                && let Some(min_mip) = entry.first_reachable_dirty_mip()
            {
                to_reach.push((Arc::clone(image), min_mip));
            }
        }
    }
    for (va, size) in reveal_spans {
        crate::um::flush_pending_reveals_overlapping(va as usize, size.max(1) as usize);
    }
    for (image, min_mip) in to_reach {
        let _ = image.prepare_reach(min_mip);
    }
}

fn slot_floor(image: Option<VkImage>, va: u64) -> Result<u32, defer_finer::NotDeferred> {
    use crate::d3d12x::slot_map;
    if !slot_map::rules() || !crate::d3d12x::bindless_split::mirrored() {
        return Err(defer_finer::NotDeferred::SlotRulesOff);
    }
    image.and_then(|image| slot_map::watch_floor(image, va)).ok_or(defer_finer::NotDeferred::FloorUnknown)
}

static PROMOTED: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static PROMOTED_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn promote(id: u64, e: &TrackedTexture) -> bool {
    if e.native.is_none() || !e.from_memory() {
        return false;
    }
    let mut g = PROMOTED.lock().unwrap_or_else(|e| e.into_inner());
    g.push(id);
    PROMOTED_ANY.store(true, std::sync::atomic::Ordering::Release);
    drop(g);
    e.try_queue()
}

pub(crate) fn read_through_unmirrored_slot(va: u64) {
    if !crate::d3d12x::bindless_split::mirrored() {
        return;
    }
    let mut queued = Vec::new();
    {
        let store = read_store();
        for id in store.at.get(&va).into_iter().flatten() {
            if let Some(e) = store.entries.get(id)
                && e.named_for_use(0, true)
                && promote(*id, e)
            {
                queued.push(*id);
            }
        }
    }
    if !queued.is_empty() {
        extend_dirty(queued);
    }
}

pub(super) fn promotions_pending() -> bool {
    PROMOTED_ANY.load(std::sync::atomic::Ordering::Acquire)
}

pub(crate) fn take_promoted() -> Vec<RetileJob> {
    use std::sync::atomic::Ordering;
    promote_lowered();
    if !promotions_pending() {
        return Vec::new();
    }
    let mut ids = {
        let mut g = PROMOTED.lock().unwrap_or_else(|e| e.into_inner());
        PROMOTED_ANY.store(false, Ordering::Release);
        std::mem::take(&mut *g)
    };
    if ids.is_empty() {
        return Vec::new();
    }
    ids.sort_unstable();
    ids.dedup();
    take_jobs(retile_take::PROMOTED, ids).0
}

fn take_jobs(queue: usize, ids: Vec<u64>) -> (Vec<RetileJob>, Vec<u64>) {
    use std::sync::atomic::Ordering;
    let pending = queue == retile_take::PENDING;
    let mut jobs = Vec::new();
    let mut urgent = Vec::new();
    let mut took = retile_take::Took::default();
    took.drew(ids.len());
    let mut store = write_store();
    for id in ids {
        let Some(entry) = store.entries.get_mut(&id) else {
            took.add(retile_take::GONE);
            continue;
        };
        if entry.vk_image.as_ref().is_some_and(|i| i.urgent_init_pending()) {
            took.add(retile_take::URGENT);
            if pending {
                urgent.push(id);
            }
            continue;
        }
        if pending {
            entry.set_queued(false);
        }
        let outcome = if !entry.from_memory() {
            retile_take::NOT_MEMORY
        } else if entry.evicted.load(Ordering::Relaxed) {
            retile_take::EVICTED
        } else if entry.dormant.load(Ordering::Acquire) {
            if entry.reachable_dirty() {
                entry.dormant_dirty.store(true, Ordering::Release);
            }
            retile_take::DORMANT
        } else if let (Some(image), Some(layout)) = (entry.vk_image.clone(), entry.console_layout.clone()) {
            match entry.retile_job(id, image, layout) {
                Some(job) => {
                    jobs.push(job);
                    retile_take::JOB
                }
                None => retile_take::NO_RUNS,
            }
        } else {
            retile_take::IMAGELESS
        };
        took.add(outcome);
    }
    drop(store);
    took.tally(queue);
    sort_retile_jobs(&mut jobs);
    (jobs, urgent)
}

static FLOOR_WANTED: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static FLOOR_WANTED_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn want_floor(id: u64, e: &TrackedTexture) {
    use std::sync::atomic::Ordering;
    if e.floor_wanted.swap(true, Ordering::AcqRel) {
        return;
    }
    {
        let mut g = FLOOR_WANTED.lock().unwrap_or_else(|e| e.into_inner());
        g.push(id);
        FLOOR_WANTED_ANY.store(true, Ordering::Release);
    }
    crate::d3d12x::slot_map::wake();
}

pub(crate) fn service_floors() {
    use crate::d3d12x::slot_map;
    use std::sync::atomic::Ordering;
    if !FLOOR_WANTED_ANY.load(Ordering::Acquire) {
        return;
    }
    let ids = {
        let mut g = FLOOR_WANTED.lock().unwrap_or_else(|e| e.into_inner());
        FLOOR_WANTED_ANY.store(false, Ordering::Release);
        std::mem::take(&mut *g)
    };
    if ids.is_empty() {
        return;
    }
    slot_map::drain_tables();
    for chunk in ids.chunks(64) {
        let store = write_store();
        for id in chunk {
            let Some(e) = store.entries.get(id) else {
                continue;
            };
            e.floor_wanted.store(false, Ordering::Release);
            let Some(native) = e.native.filter(|_| e.deferrable().is_ok()) else {
                continue;
            };
            if let Some(floor) = slot_map::watch_floor(native.image, e.va) {
                let below = floor.min(e.named_first.load(Ordering::Relaxed)).min(e.shape.mips);
                e.defer_floor.fetch_max(below, Ordering::AcqRel);
            }
        }
    }
}

fn promote_lowered() {
    static PROMOTING: Mutex<()> = Mutex::new(());
    let _one = PROMOTING.lock().unwrap_or_else(|e| e.into_inner());
    let lowered = crate::d3d12x::slot_map::take_lowered();
    if lowered.is_empty() {
        return;
    }
    let mut queued = Vec::new();
    {
        let store = read_store();
        for (va, image, first) in lowered {
            for id in store.at.get(&va).into_iter().flatten() {
                if let Some(e) = store.entries.get(id)
                    && e.native.is_some_and(|n| n.image == image)
                    && e.lower_defer(first)
                    && promote(*id, e)
                {
                    queued.push(*id);
                }
            }
        }
    }
    if !queued.is_empty() {
        extend_dirty(queued);
    }
}

pub(crate) fn take_pending() -> (Vec<RetileJob>, bool) {
    promote_lowered();
    note_flush_before_reveal();
    settle_pending();
    if !DIRTY_ANY.load(std::sync::atomic::Ordering::Acquire) {
        return (Vec::new(), false);
    }
    let ids = {
        let mut dirty = DIRTY.lock().unwrap_or_else(|e| e.into_inner());
        DIRTY_ANY.store(false, std::sync::atomic::Ordering::Release);
        std::mem::take(&mut *dirty)
    };
    if ids.is_empty() {
        return (Vec::new(), false);
    }
    let (jobs, deferred_urgent) = take_jobs(retile_take::PENDING, ids);
    let has_deferred_urgent = !deferred_urgent.is_empty();
    if has_deferred_urgent {
        extend_dirty(deferred_urgent);
    }
    (jobs, has_deferred_urgent)
}

pub(crate) fn gpu_write_jobs(spans: impl IntoIterator<Item = (u64, u64)>) -> Vec<RetileJob> {
    let store = read_store();
    store.gpu_write_runs(spans).into_iter()
        .filter_map(|(id, runs)| {
            let entry = &store.entries[&id];
            let image = entry.vk_image.as_ref()?.clone();
            let layout = entry.console_layout.as_ref()?.clone();
            let gpu_write = GpuWriteGuard::begin(entry);
            entry.mark_unsynced();
            let job = RetileJob {
                id,
                va: entry.va,
                desc: entry.desc,
                image,
                layout,
                runs,
                gpu_write: Some(gpu_write),
            };
            Some(job)
        })
        .collect()
}

struct Retiled {
    id: u64,
    image: Arc<NativeImage>,
    runs: Vec<(u32, u32, u32)>,
}

pub(crate) struct RetileHold {
    retiled: Vec<Retiled>,
    images: Vec<Arc<NativeImage>>,
    _gpu_writes: Vec<GpuWriteGuard>,
    _sources: Vec<crate::vk::VkBufferAlloc>,
}

impl RetileHold {
    pub(crate) fn with_capacity(cap: usize) -> Self {
        Self { retiled: Vec::with_capacity(cap), images: Vec::new(), _gpu_writes: Vec::new(), _sources: Vec::new() }
    }

    pub(super) fn give_back(self) {
        for done in &self.retiled {
            requeue_runs(done.id, &done.image, &done.runs);
        }
    }

    pub(super) fn record(&mut self, cmd: VkCommandBuffer, jobs: Vec<RetileJob>) {
        let Some(vk) = backend::get() else { return };
        let retiler = match vk.ctx.retiler() {
            Ok(retiler) => retiler,
            Err(why) => {
                for job in jobs {
                    job.refused(&job.runs, &why);
                }
                return;
            }
        };
        let mut last_pipeline = crate::vk::ffi::VK_NULL_HANDLE;
        for job in jobs {
            record_retile_job(vk.ctx, retiler, cmd, job, &mut last_pipeline, self);
        }
    }
}

impl RetileJob {
    pub(super) fn memory(&self) -> Option<(u64, u64)> {
        memory_of(self.va, self.id).map(|(start, bytes)| (start, start.saturating_add(bytes)))
    }

    fn refused(&self, runs: &[(u32, u32, u32)], why: &crate::vk::VkError) {
        use crate::vk::ffi::{VK_ERROR_MEMORY_MAP_FAILED, VK_ERROR_OUT_OF_DEVICE_MEMORY, VK_ERROR_OUT_OF_HOST_MEMORY};
        let retry = matches!(why, crate::vk::VkError::Vulkan(_, VK_ERROR_OUT_OF_HOST_MEMORY | VK_ERROR_OUT_OF_DEVICE_MEMORY | VK_ERROR_MEMORY_MAP_FAILED));
        if retry {
            requeue_runs(self.id, &self.image, runs);
        }
        tracing::warn!(%why, va = format_args!("{:#x}", self.va), mip = runs[0].0, retry, "retile not recorded");
    }
}

pub(super) fn time_retiles(cmd: VkCommandBuffer, jobs: &[RetileJob]) {
    super::pass_time::about(|| {
        let largest = jobs.iter().max_by_key(|job| job.image.memory_size);
        largest.map_or_else(String::new, |job| format!("{} textures, the largest format {} {}x{}x{} at {:#x}, written by the {}",
            jobs.len(), job.desc.format, job.desc.width, job.desc.height, job.desc.depth_or_array_size, job.va,
            if job.gpu_write.is_some() { "card" } else { "processor" }))
    });
    super::pass_time::inner(cmd, super::pass_time::Inner::Retiles);
}

fn record_retile_job(
    ctx: &'static crate::vk::VkContext,
    retiler: &crate::vk::GpuRetiler,
    cmd: VkCommandBuffer,
    mut job: RetileJob,
    last_pipeline: &mut crate::vk::ffi::VkPipeline,
    hold: &mut RetileHold,
) {
    let Some(plane) = job.layout.planes.first() else {
        return;
    };
    let src_va = job.va.wrapping_add(plane.offset);
    let source_len = plane.layout.slice_size.saturating_mul(u64::from(plane.layout.slices.max(1))).max(1);
    let three_d = job.desc.dimension == 4;
    let reach_source = |at: u64, len: u64| crate::um::reach("a retile's source", at, len);
    let mut unshown_span: Option<(u64, u64)> = None;
    let copy_source = if job.gpu_write.is_some() || src_va == 0 {
        None
    } else if crate::um::cpu_only_holds(src_va as usize, source_len as usize) {
        Some("asked for without GPU access")
    } else if cpu_alone(src_va, source_len) {
        Some("committed with no store behind it")
    } else {
        None
    };
    let mut copied = None;
    if let Some(what) = copy_source {
        let Some(copy) = source_from_cpu(ctx, src_va, source_len, what) else {
            requeue_runs(job.id, &job.image, &job.runs);
            return;
        };
        copied = Some(copy.device_address);
        hold._sources.push(copy);
    } else if three_d {
        let total_checks = job.runs.len() as u64;
        if total_checks > 0 {
            if reach_source(src_va, source_len) {
                for _ in 0..total_checks {
                    retile_reach_stats::note_whole();
                }
            } else {
                for _ in 0..total_checks {
                    retile_reach_stats::note_not_whole(src_va, source_len);
                }
                unshown_span = Some((src_va, source_len));
            }
        }
    } else {
        let l = &plane.layout;
        let slice_stride = l.slice_size.max(1);
        let mut merged: Option<(u64, u64, u64)> = None;
        let flush = |span: (u64, u64, u64), unshown: &mut Option<(u64, u64)>| {
            let (at, end, count) = span;
            let len = end.saturating_sub(at).max(1);
            if reach_source(at, len) {
                for _ in 0..count {
                    retile_reach_stats::note_whole();
                }
            } else {
                for _ in 0..count {
                    retile_reach_stats::note_not_whole(at, len);
                }
                if unshown.is_none() {
                    *unshown = Some((at, len));
                }
            }
        };
        for &(mip, base_layer, count) in &job.runs {
            let range = l.mip_range(mip).unwrap_or(0..source_len);
            let len = range.end.saturating_sub(range.start).max(1);
            for offset in 0..count {
                let layer = base_layer + offset;
                let at = src_va.saturating_add(u64::from(layer) * slice_stride).saturating_add(range.start);
                let end = at.saturating_add(len);
                match merged {
                    Some((m_at, m_end, m_cnt))
                        if at >= m_at
                            && (at <= m_end || ((m_end.saturating_sub(1)) >> 16) == (at >> 16)) =>
                    {
                        merged = Some((m_at, m_end.max(end), m_cnt + 1));
                    }
                    Some(prev) => {
                        flush(prev, &mut unshown_span);
                        merged = Some((at, end, 1));
                    }
                    None => {
                        merged = Some((at, end, 1));
                    }
                }
            }
        }
        if let Some(last) = merged {
            flush(last, &mut unshown_span);
        }
    }
    if let Some((at, len)) = unshown_span
        && crate::um::outside_window(at, len)
    {
        tracing::error!(
            va = format_args!("{:#x}", job.va),
            plane_offset = format_args!("{:#x}", plane.offset),
            at = format_args!("{at:#x}"),
            len = format_args!("{len:#x}"),
            format = job.desc.format,
            dimension = job.desc.dimension,
            width = job.desc.width,
            height = job.desc.height,
            depth_or_layers = job.desc.depth_or_array_size,
            mips = job.desc.mip_levels,
            "a retile reads its source past the title's window, and is recorded anyway"
        );
    }
    if let Some((at, len)) = job.image.address() {
        crate::um::used("an image a retile or copy job writes", at, len);
    }
    let card_src = copied.unwrap_or_else(|| crate::um::to_gpu_va(src_va));
    let mut upload = retiler.upload(cmd, card_src, &job.image, &plane.layout, last_pipeline);
    let min_mip = job.runs.iter().map(|r| r.0).min();
    let uncovered = min_mip.and_then(|m| job.image.reach_uncovering(m));
    let Some(levels) = uncovered else {
        retile_again(&job, &job.runs);
        return;
    };
    if levels.len() > 1 {
        let mut unshown = 0;
        job.runs = with_uncovered_levels(&job.runs, levels, |mip| {
            let shown = layout_mip_span(job.va, false, plane, mip, 0)
                .is_none_or(|(at, len)| crate::um::shown_page_counts(at as usize, len as usize).0 != 0);
            unshown += u64::from(!shown);
            shown
        });
        retile_reach_stats::note_gap_unshown(unshown);
    }
    #[cfg(feature = "frame-work")]
    let converted = |mip, count| {
        if let Some(range) = plane.layout.mip_range(mip) {
            crate::vk::recorded::converted(cmd, (range.end - range.start) * u64::from(count));
        }
    };
    let mut pending = job.runs.as_slice();
    while let Some(&(mip, layer, count)) = pending.first() {
        if pending.len() > 1 {
            let mut batch = upload.batch(pending.iter().map(|&(m, l, n)| {
                (l == 0 && n == 1).then_some((m, m))
            }));
            if batch.levels().len() >= 2 {
                if let Err(why) = batch.record() {
                    job.refused(pending, &why);
                    break;
                }
                #[cfg(feature = "frame-work")]
                for &(mip, _, count) in &pending[..batch.levels().len()] { converted(mip, count); }
                pending = &pending[batch.levels().len()..];
                continue;
            }
        }
        if let Err(why) = upload.level(mip, mip, layer, count, &mut hold.images) {
            job.refused(pending, &why);
            break;
        }
        #[cfg(feature = "frame-work")]
        converted(mip, count);
        pending = &pending[1..];
    }
    hold.retiled.push(Retiled { id: job.id, image: job.image, runs: job.runs });
    if let Some(g) = job.gpu_write {
        hold._gpu_writes.push(g);
    }
}

fn retile_again(job: &RetileJob, runs: &[(u32, u32, u32)]) {
    static TIMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let times = TIMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if times.is_power_of_two() {
        tracing::warn!(
            va = format_args!("{:#x}", job.va),
            mip = runs.first().map_or(0, |r| r.0),
            times,
            "retile not recorded: no memory for the level; it is asked for again at the next prologue"
        );
    }
    requeue_runs(job.id, &job.image, runs);
}

fn requeue_runs(id: u64, image: &Arc<NativeImage>, runs: &[(u32, u32, u32)]) {
    let queued = {
        let mut store = write_store();
        let Some(e) = store.entries.get_mut(&id).filter(|e| e.vk_image.as_ref().is_some_and(|i| Arc::ptr_eq(i, image))) else {
            return;
        };
        for &(mip, layer, count) in runs {
            let start = e.index(mip, layer);
            e.levels[start..start + count as usize].iter_mut().for_each(Level::invalidate);
        }
        let queue = if image.urgent_init_pending() { promote(id, e) } else { e.queue() };
        queue.then_some(id)
    };
    if let Some(id) = queued {
        extend_dirty([id]);
    }
}

pub(crate) fn notify_mapped(at: u64, len: u64) -> [u64; 2] {
    notify_mapped_at(at, len, liveness::next_seq())
}

fn notify_mapped_at(at: u64, len: u64, seq: u64) -> [u64; 2] {
    if len == 0 {
        return [0, 0];
    }
    notify_mapped_batch(&[(at, len, seq)])
}

impl Store {
    #[cfg(test)]
    fn notify_mapped_spans(&self, spans: &[(u64, u64, u64)]) -> Vec<u64> {
        self.notify_mapped_spans_counted(spans, &mut 0)
    }

    fn notify_mapped_spans_counted(&self, spans: &[(u64, u64, u64)], marked: &mut u64) -> Vec<u64> {
        let mut queued = Vec::new();
        for &(at, len, seq) in spans {
            self.visit_overlapping(at, len, |id, e| {
                e.told_rewritten(at, len, seq);
                if e.from_memory() {
                    e.mark_bytes(at, len);
                    *marked += u64::from(e.vk_image.is_some());
                    if !e.evicted.load(std::sync::atomic::Ordering::Relaxed) && e.queue() {
                        queued.push(id);
                    }
                }
            });
        }
        queued
    }

    fn unmapped_hits(
        &self,
        gone: &[(u64, u64)],
        rules: bool,
    ) -> (BTreeSet<u64>, BTreeSet<u64>) {
        let mut seen = BTreeSet::new();
        let mut whole_gone = BTreeSet::new();
        for &(at, len) in gone {
            self.visit_overlapping(at, len, |id, e| {
                if !e.whole && e.vk_image.as_ref().is_some_and(|i| i.paged()) {
                    seen.insert(id);
                } else if !rules && whole_unmapped(e) {
                    whole_gone.insert(id);
                }
            });
        }
        (seen, whole_gone)
    }
}

fn notify_mapped_batch(spans: &[(u64, u64, u64)]) -> [u64; 2] {
    if spans.is_empty() {
        return [0, 0];
    }
    let mut marked = 0;
    let queued = read_store().notify_mapped_spans_counted(spans, &mut marked);
    let counts = [marked, queued.len() as u64];
    if !queued.is_empty() {
        extend_dirty(queued);
    }
    counts
}

pub(crate) fn subresource_written(texture: TextureId, sub: u32) {
    let id = texture.0.get();
    let queued = {
        let mut store = write_store();
        let Some(e) = store.entries.get_mut(&id) else {
            return;
        };
        e.told_rewritten(e.va, e.reach, liveness::next_seq());
        if !e.from_memory() {
            return;
        }
        let mips = e.shape.mips.max(1);
        e.mark(sub % mips, (sub / mips) % e.layers());
        e.queue().then_some(id)
    };
    if let Some(id) = queued {
        extend_dirty([id]);
    }
}


static ANY_COVERED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) fn covering() -> bool {
    ANY_COVERED.load(std::sync::atomic::Ordering::Relaxed)
}


const DEATHS_PER_PASS: usize = 2048;

const SPACE_BUDGET: u64 = 40 << 30;

fn release_dead() {
    liveness::tick();
    let candidates = liveness::take_candidates(DEATHS_PER_PASS);
    let now = std::time::Instant::now();
    let ripe = {
        let store = read_store();
        store
            .unmapped_whole
            .front()
            .is_some_and(|&(at, _, _)| now.duration_since(at) >= UNMAPPED_FOR)
    };
    if candidates.is_empty() && !ripe {
        return;
    }
    let frame = crate::frame::current();
    let mut store = write_store();
    let releases = store.release_dead(&candidates, frame);
    if ripe {
        store.retire_unmapped(now, DEATHS_PER_PASS, frame);
    }
    drop(store);
    liveness::classify_took(now.elapsed());
    for (release, born) in releases {
        sync::retire_since(release, born);
    }
}

fn residency_judged(e: &TrackedTexture) -> Option<(u64, bool, u64)> {
    let image = e.vk_image.as_ref().filter(|i| i.owns_memory())?;
    let native = e.native?;
    let ok = e.owners == 0
        && e.from_memory()
        && e.desc.flags & 0x4 == 0
        && !e.whole
        && !e.evicted.load(std::sync::atomic::Ordering::Relaxed);
    let bytes = image.held();
    (ok && (bytes != 0 || image.paged())).then_some((native.image, image.paged(), bytes))
}

#[derive(Clone, Copy, Default)]
pub(crate) struct ReleasedKept {
    pub images: u64,
    pub bytes: u64,
    pub judged: u64,
    pub judged_bytes: u64,
    pub unmapped: u64,
    pub unmapped_bytes: u64,
    pub reused: u64,
    pub reused_bytes: u64,
    pub card_only: u64,
    pub card_only_bytes: u64,
}

fn released_kept() -> ReleasedKept {
    let ids: Vec<_> = RELEASED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .copied()
        .collect();
    let mut kept = ReleasedKept::default();
    let mut spans = Vec::with_capacity(256);
    for chunk in ids.chunks(256) {
        {
            let store = read_store();
            for &id in chunk {
                let Some(e) = store.entries.get(&id).filter(|e| e.released) else { continue };
                let held = e.vk_image.as_ref().map_or(0, |i| i.held());
                kept.images += 1;
                kept.bytes += held;
                if let Some((_, _, bytes)) = residency_judged(e) {
                    kept.judged += 1;
                    kept.judged_bytes += bytes;
                }
                if e.vk_image.as_ref().is_some_and(|i| i.card_only()) {
                    kept.card_only += 1;
                    kept.card_only_bytes += held;
                }
                let reach = e.live_reach().max(1);
                let mut reused = false;
                store.visit_overlapping(e.va, reach, |other, x| {
                    reused |= other != id && !x.released && x.owners != 0;
                });
                spans.push((e.va, reach, held, reused));
            }
        }
        for (va, reach, held, reused) in spans.drain(..) {
            if crate::um::shown_page_counts(va as usize, reach as usize).0 == 0 {
                kept.unmapped += 1;
                kept.unmapped_bytes += held;
            } else if reused {
                kept.reused += 1;
                kept.reused_bytes += held;
            }
        }
    }
    kept
}

pub(crate) fn residency_census() {
    use crate::d3d12x::slot_map;
    const STORE_SCAN_CHUNK: usize = 512;
    const CENSUS_CHUNK: usize = 256;
    let started = std::time::Instant::now();
    let mut cands: Vec<(u64, u64, u64, u32, u64)> = Vec::new();
    visit_entries_chunked(STORE_SCAN_CHUNK, |id, e| {
        if let Some((image, _, bytes)) = residency_judged(e) {
            cands.push((id, image, bytes, e.first, e.va));
        }
    });
    let images: Vec<u64> = cands.iter().map(|c| c.1).collect();
    let named = slot_map::named_of(&images);
    let mut g = [0u64; 8];
    let mut zero = Vec::new();
    let mut zero_ids = Vec::new();
    let mut finer = Vec::new();
    for (&(id, image, bytes, first, va), &(count, only_outside, finest)) in cands.iter().zip(&named) {
        if count > 0 {
            g[0] += 1;
            g[1] += bytes;
            if only_outside {
                g[4] += 1;
                g[5] += bytes;
            }
            if let Some(f) = finest
                && f > first
            {
                finer.push((id, first, f));
            }
        } else {
            g[2] += 1;
            g[3] += bytes;
            zero.push((va, image));
            zero_ids.push((id, bytes));
        }
    }
    let mut finer_paged_held = 0u64;
    let mut finer_paged_unmapped = 0u64;
    let mut finer_trim_ids = Vec::new();
    let mut unnamed_shown_no_witness = 0u64;
    let mut unnamed_shown_no_witness_bytes = 0u64;
    let mut unnamed_overlaps_other = 0u64;
    let mut unnamed_overlaps_other_bytes = 0u64;
    let mut unnamed_unmapped_bytes = 0u64;
    let mut unnamed_witness_bytes = 0u64;
    let mut finer_checks = Vec::new();
    for chunk in finer.chunks(CENSUS_CHUNK) {
        finer_checks.clear();
        {
            let store = read_store();
            for &(id, first, f) in chunk {
                if let Some(e) = store.entries.get(&id) {
                    g[6] += 1;
                    g[7] += e.reach_from(first).saturating_sub(e.reach_from(f));
                    if let Some(img) = e.vk_image.as_ref()
                        && let Some(want) = img.level_bytes(f)
                    {
                        let held = img.held();
                        let save = held.saturating_sub(want);
                        if save > 0 {
                            finer_paged_held += save;
                            if f < e.shape.mips {
                                finer_trim_ids.push(id);
                            }
                            if f > 0 {
                                finer_checks.push((
                                    e.va,
                                    e.desc.dimension == 4,
                                    e.layers(),
                                    e.shape.mips,
                                    f,
                                    held,
                                    Arc::clone(img),
                                    e.console_layout.clone(),
                                ));
                            }
                        }
                    }
                }
            }
        }
        for &(va, three_d, layers, mips, f, held, ref img, ref layout) in &finer_checks {
            let limit = f.min(mips);
            let unmapped_level = (0..limit)
                .find(|&m| {
                    (0..layers).any(|l| {
                        layout
                            .as_ref()
                            .and_then(|s| s.planes.first())
                            .and_then(|p| layout_mip_span(va, three_d, p, m, l))
                            .is_none_or(|(at, len)| {
                                crate::um::shown_page_counts(at as usize, len as usize).0 != 0
                            })
                    })
                })
                .unwrap_or(limit);
            if unmapped_level > 0
                && let Some(want_u) = img.level_bytes(unmapped_level)
            {
                finer_paged_unmapped += held.saturating_sub(want_u);
            }
        }
    }
    let mut zero_spans = Vec::with_capacity(CENSUS_CHUNK);
    let mut zero_shown = Vec::with_capacity(CENSUS_CHUNK);
    for chunk in zero_ids.chunks(CENSUS_CHUNK) {
        zero_spans.clear();
        {
            let store = read_store();
            for &(id, bytes) in chunk {
                if let Some(e) = store.entries.get(&id)
                    && !e.released
                {
                    zero_spans.push((id, e.va, e.size.max(1), bytes));
                }
            }
        }
        zero_shown.clear();
        for &(id, va, len, bytes) in &zero_spans {
            if crate::um::shown_page_counts(va as usize, len as usize).0 == 0 {
                unnamed_unmapped_bytes += bytes;
            } else {
                zero_shown.push((id, va, len, bytes));
            }
        }
        if !zero_shown.is_empty() {
            let store = read_store();
            for &(id, va, len, bytes) in &zero_shown {
                let Some(e) = store.entries.get(&id) else {
                    continue;
                };
                if e.released {
                    continue;
                }
                if store.witness_of(id).is_some() {
                    unnamed_witness_bytes += bytes;
                } else {
                    unnamed_shown_no_witness += 1;
                    unnamed_shown_no_witness_bytes += bytes;
                    if store.has_other_overlapping(id, va, len) {
                        unnamed_overlaps_other += 1;
                        unnamed_overlaps_other_bytes += bytes;
                    }
                }
            }
        }
    }
    let kept = released_kept();
    slot_map::res_pass(|r| {
        r.kept = kept;
        r.held_named = g[0];
        r.held_named_bytes = g[1];
        r.held_unnamed = g[2];
        r.held_unnamed_bytes = g[3];
        r.outside_only = g[4];
        r.outside_only_bytes = g[5];
        r.finer_than_named = g[6];
        r.finer_than_named_bytes = g[7];
        r.finer_paged_held_bytes = finer_paged_held;
        r.finer_paged_unmapped_bytes = finer_paged_unmapped;
        r.unnamed_shown_no_witness = unnamed_shown_no_witness;
        r.unnamed_shown_no_witness_bytes = unnamed_shown_no_witness_bytes;
        r.unnamed_overlaps_other = unnamed_overlaps_other;
        r.unnamed_overlaps_other_bytes = unnamed_overlaps_other_bytes;
        r.unnamed_unmapped_bytes = unnamed_unmapped_bytes;
        r.unnamed_witness_bytes = unnamed_witness_bytes;
    });
    slot_map::queue_zeroed(zero);
    if !finer_trim_ids.is_empty() && slot_map::rules() {
        defer_trims(finer_trim_ids);
    }
    slot_map::res_pass(|r| r.full_ns_max = r.full_ns_max.max(started.elapsed().as_nanos() as u64));
}

#[derive(Clone, Copy)]
struct IdleImage {
    since: std::time::Instant,
    seq: u64,
    image: u64,
}

#[derive(Default)]
pub(super) struct Residency {
    pub(super) pools: pengvin_vk::residency::ImageBudget,
    zero: HashMap<u64, IdleImage>,
    refused: u64,
}

pub(super) fn residency_pass(p: &mut Residency) {
    use crate::d3d12x::slot_map;
    use std::sync::atomic::Ordering;
    let _passing = pengvin_probe::span!("textures: a residency pass");
    service_trims();
    let budget = super::accounts::budget_snapshot();
    compact_pages_pass();
    let now = std::time::Instant::now();
    let zeroed = slot_map::take_zeroed();
    {
        let store = read_store();
        for (va, image) in zeroed {
            let Some(ids) = store.at.get(&va) else {
                continue;
            };
            for &id in ids {
                if let Some(e) = store.entries.get(&id)
                    && let Some((i, ..)) = residency_judged(e)
                    && i == image
                {
                    p.zero.entry(id).or_insert_with(|| IdleImage {
                        since: now, seq: e.seq.load(Ordering::Relaxed), image,
                    });
                }
            }
        }
    }
    const ZERO_CHECK_CHUNK: usize = 512;
    let ids: Vec<u64> = p.zero.keys().copied().collect();
    let mut waiting = Vec::with_capacity(ids.len());
    for chunk in ids.chunks(ZERO_CHECK_CHUNK) {
        let store = read_store();
        for &id in chunk {
            let Some(w) = p.zero.get_mut(&id) else {
                continue;
            };
            match store.entries.get(&id).and_then(|e| residency_judged(e).map(|j| (e, j))) {
                Some((e, (image, _, bytes))) if image == w.image => {
                    let seq = e.seq.load(Ordering::Relaxed);
                    if seq != w.seq {
                        *w = IdleImage { since: now, seq, image };
                    }
                    waiting.push((id, *w, bytes, e.released));
                }
                _ => {
                    p.zero.remove(&id);
                }
            }
        }
    }
    waiting.sort_unstable_by_key(|&(id, w, _, released)| (!released, w.since, id));
    let counts = slot_map::counts_of(&waiting.iter().map(|w| w.1.image).collect::<Vec<_>>());
    let mut over = p.pools.update(budget, crate::vk::memory::images_used_and_resident());
    let refused = crate::vk::memory::space_refused();
    let pressure = std::mem::replace(&mut p.refused, refused) != refused
        || crate::vk::memory::space_gauge().is_some_and(|(used, _, _)| used > SPACE_BUDGET);
    if pressure {
        over = u64::MAX;
    }
    let mut ripe = Vec::new();
    let mut ages = Vec::new();
    let mut make_dormant = Vec::new();
    let mut wake_dormant = Vec::new();
    for ((id, IdleImage { since, seq, image }, bytes, released), count) in waiting.into_iter().zip(counts) {
        if count > 0 {
            p.zero.remove(&id);
            wake_dormant.push(id);
        } else if (over > 0 || bytes == 0 || released)
            && now.duration_since(since) >= slot_map::GRACE
            && ripe.len() < DEATHS_PER_PASS
        {
            p.zero.remove(&id);
            ripe.push((id, image, seq, since));
            ages.push(now.duration_since(since).as_millis() as u64);
            over = over.saturating_sub(bytes.max(1));
        } else if now.duration_since(since) >= slot_map::GRACE {
            make_dormant.push((id, seq));
        }
    }
    if !wake_dormant.is_empty() || !make_dormant.is_empty() {
        let mut requeue = Vec::new();
        for chunk in wake_dormant.chunks(ZERO_CHECK_CHUNK) {
            let store = read_store();
            for &id in chunk {
                if let Some(e) = store.entries.get(&id)
                    && e.wake()
                    && e.queue()
                {
                    requeue.push(id);
                }
            }
        }
        for chunk in make_dormant.chunks(ZERO_CHECK_CHUNK) {
            let store = read_store();
            for &(id, seq) in chunk {
                if let Some(e) = store.entries.get(&id)
                    && !e.dormant.load(Ordering::Relaxed)
                    && e.seq.load(Ordering::Acquire) == seq
                {
                    e.dormant.store(true, Ordering::SeqCst);
                    if e.seq.load(Ordering::SeqCst) != seq && e.wake() && e.queue() {
                        requeue.push(id);
                    }
                }
            }
        }
        if !requeue.is_empty() {
            extend_dirty(requeue);
        }
    }
    let frame = crate::frame::current();
    retire_released(frame);
    let mut counted = [0u64; 6];
    if !ripe.is_empty() {
        slot_map::drain_tables();
        for (id, image, seq, since) in ripe {
            let mut store = write_store();
            let Some(e) = store.entries.get(&id) else {
                continue;
            };
            let Some((i, paged, _)) = residency_judged(e) else {
                continue;
            };
            if i != image {
                counted[4] += 1;
                continue;
            }
            let Some(vk) = e.vk_image.clone() else {
                continue;
            };
            let mut verdict = claim_entry(e, seq);
            if verdict == slot_map::Verdict::Behind {
                drop(store);
                slot_map::drain_tables();
                store = write_store();
                let Some(e) = store.entries.get(&id) else {
                    continue;
                };
                if residency_judged(e).is_none_or(|(i2, ..)| i2 != image) {
                    counted[4] += 1;
                    continue;
                }
                verdict = claim_entry(e, seq);
            }
            let Some(e) = store.entries.get(&id) else {
                continue;
            };
            match verdict {
                slot_map::Verdict::Go => {}
                slot_map::Verdict::Named => continue,
                slot_map::Verdict::Recent => {
                    counted[4] += 1;
                    p.zero.insert(id, IdleImage { since, seq, image });
                    continue;
                }
                slot_map::Verdict::Unsure | slot_map::Verdict::Behind => {
                    p.zero.insert(id, IdleImage { since, seq, image });
                    continue;
                }
            }
            if e.released {
                store.retire_given_back(id, frame);
                continue;
            }
            if !paged {
                let bytes = store.retire_dead(id, frame, "slot residency: no slot names it");
                liveness::released_whole(bytes, false);
                counted[2] += 1;
                counted[3] += bytes;
                continue;
            }
            drop(vk);
            let held = store.husk(id, frame);
            counted[0] += 1;
            counted[1] += held;
        }
    }
    let ns = now.elapsed().as_nanos() as u64;
    slot_map::res_pass(|r| {
        r.releases_paged += counted[0];
        r.releases_paged_bytes += counted[1];
        r.releases_whole += counted[2];
        r.releases_whole_bytes += counted[3];
        r.skipped_named_since += counted[4];
        r.pass_skipped_shown += counted[5];
        r.release_age_ms_sum += ages.iter().sum::<u64>();
        r.release_age_ms_max = r
            .release_age_ms_max
            .max(ages.iter().copied().max().unwrap_or(0));
        r.husks_pass += counted[0];
        r.pressure_passes += u64::from(pressure);
        r.passes += 1;
        r.pass_ns_max = r.pass_ns_max.max(ns);
    });
}

pub(crate) fn drawn(images: &[u64]) {
    if images.is_empty() {
        return;
    }
    let starts: std::collections::HashSet<u64> = images.iter().copied().collect();
    let store = read_store();
    for (&id, e) in &store.entries {
        if e.covered.load(std::sync::atomic::Ordering::Relaxed)
            && e.vk_image
                .as_ref()
                .and_then(|i| i.address())
                .is_some_and(|(at, _)| starts.contains(&at))
        {
            e.name(id);
        }
    }
}

pub(crate) fn settle_pending() {
    let list = if PENDING_RETILES_ANY.load(std::sync::atomic::Ordering::Acquire) {
        let mut pending = PENDING_RETILES.lock().unwrap_or_else(|e| e.into_inner());
        PENDING_RETILES_ANY.store(false, std::sync::atomic::Ordering::Release);
        std::mem::take(&mut *pending)
    } else {
        Vec::new()
    };
    if !list.is_empty() {
        notify_mapped_batch(&list);
    }
    if !crate::d3d12x::slot_map::rules() {
        release_dead();
    }
    if UNMAPPED_ANY.load(std::sync::atomic::Ordering::Acquire) {
        settle_unmapped();
    }
}

fn settle_unmapped() {
    let gone = {
        let mut unmapped = UNMAPPED.lock().unwrap_or_else(|e| e.into_inner());
        UNMAPPED_ANY.store(false, std::sync::atomic::Ordering::Release);
        std::mem::take(&mut *unmapped)
    };
    if gone.is_empty() {
        return;
    }
    let rules = super::slot_map::rules();
    let mut releases: Vec<(Release, u64)> = Vec::new();
    let (seen, whole_gone) = read_store().unmapped_hits(&gone, rules);
    if !whole_gone.is_empty() {
        let ids: Vec<u64> = whole_gone.into_iter().collect();
        write_store().note_unmapped(&ids, std::time::Instant::now());
    }
    if seen.is_empty() {
        return;
    }
    if rules {
        defer_trims(seen);
        return;
    }
    HIDDEN[0].fetch_add(seen.len() as u64, std::sync::atomic::Ordering::Relaxed);
    let mut store = write_store();
    for id in seen {
        let Some(e) = store.entries.get_mut(&id).filter(|e| !e.whole) else {
            continue;
        };
        let (level, Some(image)) = (e.resident(), e.vk_image.clone()) else {
            continue;
        };
        if let Some(ticket) = image.plan_release(level) {
            e.invalidate_before(level);
            releases.push((
                Release(ReleaseJob {
                    image,
                    level,
                    ticket,
                    va: e.va,
                    guarded_id: None,
                }),
                e.born,
            ));
        }
    }
    drop(store);
    HIDDEN[1].fetch_add(releases.len() as u64, std::sync::atomic::Ordering::Relaxed);
    for (release, born) in releases {
        sync::retire_since(release, born);
    }
}

#[derive(Default)]
struct Trims {
    waiting: std::collections::VecDeque<u64>,
    pending: BTreeSet<u64>,
}

fn trims() -> &'static Mutex<Trims> {
    static TRIMS: OnceLock<Mutex<Trims>> = OnceLock::new();
    TRIMS.get_or_init(Default::default)
}

fn defer_trims(ids: impl IntoIterator<Item = u64>) {
    let mut q = trims().lock().unwrap_or_else(|e| e.into_inner());
    for id in ids {
        if q.pending.insert(id) {
            q.waiting.push_back(id);
        }
    }
}

fn service_trims() {
    let batch = {
        let mut q = trims().lock().unwrap_or_else(|e| e.into_inner());
        let n = q.waiting.len().min(512);
        let batch: Vec<_> = q.waiting.drain(..n).collect();
        for id in &batch {
            q.pending.remove(id);
        }
        batch
    };
    if batch.is_empty() {
        return;
    }
    super::slot_map::drain_tables();
    let mut later = Vec::new();
    let candidates = batch.len() as u64;
    let mut scheduled = 0;
    let mut skip_unmapped_zero = 0u64;
    let mut skip_floor_none = 0u64;
    let mut skip_floor_zero = 0u64;
    let mut skip_no_plan = 0u64;
    for id in batch {
        let mut store = write_store();
        let Some(e) = store.entries.get_mut(&id).filter(|e| !e.whole) else {
            continue;
        };
        let Some(image) = e.vk_image.clone().filter(|i| i.paged()) else {
            continue;
        };
        let judged = residency_judged(e).is_some();
        let unmapped = (0..e.shape.mips)
            .find(|&m| (0..e.layers()).any(|l| e.source_shown(m, l)))
            .unwrap_or(e.shape.mips);
        let mut floor_opt = super::slot_map::trim_floor(image.image);
        if floor_opt.is_none() {
            drop(store);
            super::slot_map::drain_tables();
            store = write_store();
            let Some(e) = store.entries.get_mut(&id).filter(|e| !e.whole) else {
                continue;
            };
            if e.vk_image.as_ref().is_none_or(|i| i.image != image.image) {
                continue;
            }
            floor_opt = super::slot_map::trim_floor(image.image);
        }
        let Some(e) = store.entries.get_mut(&id).filter(|e| !e.whole) else {
            continue;
        };
        let floor = match floor_opt {
            Some(f) => f,
            None => {
                skip_floor_none += 1;
                later.push(id);
                continue;
            }
        };
        let level = if judged && floor < e.shape.mips {
            floor
        } else {
            unmapped.min(floor)
        };
        if level < unmapped {
            later.push(id);
        }
        if level == 0 {
            if unmapped == 0 {
                skip_unmapped_zero += 1;
            } else {
                skip_floor_zero += 1;
            }
            continue;
        }
        let Some(ticket) = image.plan_release(level) else {
            skip_no_plan += 1;
            continue;
        };
        scheduled += 1;
        e.invalidate_before(level);
        if judged && level < e.shape.mips && e.first < level {
            e.set_first(level);
        }
        let job = ReleaseJob {
            image,
            level,
            ticket,
            va: e.va,
            guarded_id: Some(id),
        };
        let born = e.born;
        drop(store);
        sync::retire_since(Release(job), born);
    }
    super::slot_map::res_pass(|r| {
        r.trim_candidates += candidates;
        r.trim_scheduled += scheduled;
        r.trim_skip_unmapped_zero += skip_unmapped_zero;
        r.trim_skip_floor_none += skip_floor_none;
        r.trim_skip_floor_zero += skip_floor_zero;
        r.trim_skip_no_plan += skip_no_plan;
    });
    defer_trims(later);
}

const COMPACT_WAVE_BYTES: u64 = 64 << 20;
const COMPACT_PIECE_WAVE_BYTES: u64 = 32 << 20;
const COMPACT_SUBMIT_BYTES: u64 = 16 << 20;
const COMPACT_EVERY: std::time::Duration = std::time::Duration::from_millis(500);

struct CompactJob {
    id: u64,
    image: Arc<NativeImage>,
    retiles: u64,
    gpu_writes: u64,
    plan: crate::vk::image::RelocatePlan,
}

pub(crate) struct CompactDone {
    job: Option<CompactJob>,
    recorded: bool,
    submitted: bool,
}

impl CompactDone {
    pub(crate) fn mark_submitted(&mut self) {
        if self.recorded {
            self.submitted = true;
        }
    }
}

struct RetiredCompactRuns(Vec<crate::vk::memory::Allocation>);

impl Drop for RetiredCompactRuns {
    fn drop(&mut self) {
        let runs = std::mem::take(&mut self.0);
        crate::vk::memory::retire_zero(runs);
        let left = COMPACT_IN_FLIGHT.fetch_sub(1, std::sync::atomic::Ordering::Release) - 1;
        crate::vk::memory::set_compact_in_flight(left as u64);
    }
}

impl Drop for CompactDone {
    fn drop(&mut self) {
        if let Some(job) = self.job.take() {
            if self.submitted {
                let (lock, bell) = compact_worker();
                lock.lock().unwrap_or_else(|e| e.into_inner()).push(job);
                bell.notify_one();
            } else {
                COMPACT_WAVE_ABORTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                crate::vk::memory::note_compact_abort(crate::vk::memory::CompactAbort::NotSubmitted);
                let left = COMPACT_IN_FLIGHT.fetch_sub(1, std::sync::atomic::Ordering::Release) - 1;
                crate::vk::memory::set_compact_in_flight(left as u64);
            }
        }
    }
}

static COMPACT_IN_FLIGHT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static COMPACT_WAVE_ABORTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static COMPACT_WAVE_INVALID_ABORTS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);
static COMPACT_READY_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static COMPACT_READY: Mutex<std::collections::VecDeque<CompactJob>> =
    Mutex::new(std::collections::VecDeque::new());

type CompactWorkerQueue = (Mutex<Vec<CompactJob>>, pengvin_probe::Condvar);

fn compact_snapshot(e: &TrackedTexture) -> Option<(u64, u64)> {
    use std::sync::atomic::Ordering;
    if e.whole
        || e.queued()
        || e.desc.flags & 0x7 != 0
        || e.stored.load(Ordering::Relaxed)
        || e.evicted.load(Ordering::Relaxed)
    {
        return None;
    }
    let gpu_writes = e.gpu_writes.load(Ordering::Acquire);
    if e.gpu_write_pending.load(Ordering::Acquire) != 0 {
        return None;
    }
    Some((e.retiles, gpu_writes))
}

fn compact_still_valid(e: &TrackedTexture, retiles: u64, gpu_writes: u64) -> bool {
    compact_snapshot(e) == Some((retiles, gpu_writes))
}

fn compact_worker() -> &'static CompactWorkerQueue {
    static QUEUE: OnceLock<CompactWorkerQueue> = OnceLock::new();
    static THREAD: OnceLock<()> = OnceLock::new();
    let queue = QUEUE.get_or_init(|| (Mutex::new(Vec::new()), pengvin_probe::Condvar::new()));
    THREAD.get_or_init(|| {
        let spawned = pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Io, "image compact", 0, move || {
            crate::topology::pin_background_worker();
            let (lock, bell) = queue;
            loop {
                let batch = {
                    let mut waiting = lock.lock().unwrap_or_else(|e| e.into_inner());
                    while waiting.is_empty() {
                        waiting = bell.wait(waiting).unwrap_or_else(|e| e.into_inner());
                    }
                    std::mem::take(&mut *waiting)
                };
                for mut job in batch {
                    let total = job.plan.total_bytes();
                    if !job.plan.unmap_scratch() {
                        COMPACT_WAVE_ABORTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        crate::vk::memory::note_compact_abort(crate::vk::memory::CompactAbort::Unmap);
                        let left = COMPACT_IN_FLIGHT.fetch_sub(1, std::sync::atomic::Ordering::Release) - 1;
                        crate::vk::memory::set_compact_in_flight(left as u64);
                        continue;
                    }
                    // Strict lock order: `STORE` (write) -> `paged.held()` -> `um.state()`.
                    let (valid, committed) = {
                        let store = write_store();
                        let valid = store.entries.get(&job.id).is_some_and(|e| {
                            e.vk_image
                                .as_ref()
                                .is_some_and(|i| Arc::ptr_eq(i, &job.image))
                                && compact_still_valid(e, job.retiles, job.gpu_writes)
                        });
                        let committed = if valid {
                            job.image.commit_relocate(&mut job.plan)
                        } else {
                            None
                        };
                        (valid, committed)
                    };
                    drop(job);
                    match committed {
                        Some(old_runs) => {
                            crate::vk::memory::note_compact_moved(total);
                            sync::retire_submitted(RetiredCompactRuns(old_runs));
                        }
                        None => {
                            COMPACT_WAVE_ABORTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            COMPACT_WAVE_INVALID_ABORTS
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            crate::vk::memory::note_compact_abort(if valid {
                                crate::vk::memory::CompactAbort::Commit
                            } else {
                                crate::vk::memory::CompactAbort::Invalidated
                            });
                            let left = COMPACT_IN_FLIGHT
                                .fetch_sub(1, std::sync::atomic::Ordering::Release)
                                - 1;
                            crate::vk::memory::set_compact_in_flight(left as u64);
                        }
                    }
                }
            }
        });
        if let Err(why) = spawned {
            tracing::warn!(%why, "no image compact thread; paged block compaction disabled");
        }
    });
    queue
}

fn compact_pages_pass() {
    use std::sync::atomic::Ordering;
    let _passing = pengvin_probe::span!("textures: a page compaction pass");
    struct State {
        active: Option<crate::vk::memory::DrainTarget>,
        last: Option<std::time::Instant>,
    }
    static STATE: Mutex<State> = Mutex::new(State {
        active: None,
        last: None,
    });
    if COMPACT_IN_FLIGHT.load(Ordering::Acquire) != 0 {
        crate::vk::memory::note_compact_skip_in_flight();
        return;
    }
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(done) = st.active.take() {
        let had_aborts = COMPACT_WAVE_ABORTS.swap(0, Ordering::AcqRel) > 0;
        let had_invalid_aborts = COMPACT_WAVE_INVALID_ABORTS.swap(0, Ordering::AcqRel) > 0;
        crate::vk::memory::finish_drain_target(&done, had_aborts, had_invalid_aborts);
    }
    let now = std::time::Instant::now();
    if st.last.is_some_and(|t| now.duration_since(t) < COMPACT_EVERY) {
        return;
    }
    let Some(target) =
        crate::vk::memory::pick_drain_target(COMPACT_WAVE_BYTES, COMPACT_PIECE_WAVE_BYTES)
    else {
        return;
    };
    st.last = Some(now);
    COMPACT_WAVE_ABORTS.store(0, Ordering::Release);
    COMPACT_WAVE_INVALID_ABORTS.store(0, Ordering::Release);
    const COMPACT_SCAN_CHUNK: usize = 256;
    let mut candidates: Vec<(u64, Arc<NativeImage>, u64, u64)> = Vec::new();
    visit_entries_chunked(COMPACT_SCAN_CHUNK, |id, e| {
        let Some(image) = e.vk_image.as_ref().filter(|i| i.paged()) else {
            return;
        };
        if !image.has_runs_in(&target) {
            return;
        }
        let Some((retiles, gpu_writes)) = compact_snapshot(e) else {
            crate::vk::memory::note_compact_unmovable(image.held());
            return;
        };
        candidates.push((id, Arc::clone(image), retiles, gpu_writes));
    });
    let mut prepared = Vec::new();
    let mut prep_failed = false;
    for (id, image, retiles, gpu_writes) in candidates {
        if let Some(plan) = image.prepare_relocate(&target) {
            prepared.push(CompactJob {
                id,
                image,
                retiles,
                gpu_writes,
                plan,
            });
        } else {
            prep_failed = true;
            crate::vk::memory::note_compact_prep_fail();
        }
    }
    if prepared.is_empty() {
        crate::vk::memory::note_compact_skip_no_prepared();
        crate::vk::memory::finish_drain_target(&target, prep_failed, false);
        return;
    }
    let count = prepared.len();
    let in_flight = COMPACT_IN_FLIGHT.fetch_add(count, Ordering::AcqRel) + count;
    crate::vk::memory::set_compact_in_flight(in_flight as u64);
    {
        let mut q = COMPACT_READY.lock().unwrap_or_else(|e| e.into_inner());
        q.extend(prepared);
        COMPACT_READY_COUNT.store(q.len(), Ordering::Release);
    }
    st.active = Some(target);
}

pub(crate) fn take_compactions() -> Vec<CompactDone> {
    use std::sync::atomic::Ordering;
    if COMPACT_READY_COUNT.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let mut q = COMPACT_READY.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::new();
    let mut bytes = 0u64;
    while let Some(front) = q.front() {
        let sz = front.plan.total_bytes();
        if !out.is_empty() && bytes + sz > COMPACT_SUBMIT_BYTES {
            break;
        }
        let job = q.pop_front().unwrap();
        bytes += sz;
        out.push(CompactDone {
            job: Some(job),
            recorded: false,
            submitted: false,
        });
    }
    COMPACT_READY_COUNT.store(q.len(), Ordering::Release);
    out
}

pub(crate) fn record_compactions(cmd: VkCommandBuffer, jobs: &mut [CompactDone]) {
    let Some(vk) = backend::get() else {
        return;
    };
    let mut any = false;
    for done in jobs.iter_mut() {
        let Some(job) = done.job.as_ref() else {
            continue;
        };
        let resolved: Option<Vec<(u64, u64, backend::VkBufferCopy)>> = job
            .plan
            .copies()
            .iter()
            .map(|&(src_va, dst_va, size)| {
                let (src_buf, src_offset) = crate::um::transfer_buffer_at(src_va, size)?;
                let (dst_buf, dst_offset) = crate::um::transfer_buffer_at(dst_va, size)?;
                Some((
                    src_buf,
                    dst_buf,
                    backend::VkBufferCopy {
                        srcOffset: src_offset,
                        dstOffset: dst_offset,
                        size,
                    },
                ))
            })
            .collect();
        let Some(copies) = resolved else {
            continue;
        };
        for (src_buf, dst_buf, region) in copies {
            unsafe { (vk.ctx.dev.cmd_copy_buffer)(cmd, src_buf, dst_buf, 1, &region) };
        }
        done.recorded = true;
        any = true;
    }
    if any {
        use crate::vk::ffi::*;
        unsafe {
            vk.ctx.order(
                cmd,
                (
                    VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT,
                ),
                (
                    VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                    VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                ),
            )
        }
    }
}

struct Release(ReleaseJob);

fn husk_emptied(va: u64, image: &Arc<NativeImage>) {
    use crate::d3d12x::slot_map;
    if !slot_map::rules() {
        return;
    }
    let mut store = write_store();
    let found = store.at.get(&va).and_then(|ids| {
        ids.iter().copied().find(|id| {
            store
                .entries
                .get(id)
                .and_then(|e| e.vk_image.as_ref())
                .is_some_and(|i| Arc::ptr_eq(i, image))
        })
    });
    let Some(id) = found else {
        return;
    };
    let e = &store.entries[&id];
    if e.owners != 0 || !e.from_memory() || e.desc.flags & 0x4 != 0 || e.whole || image.held() != 0
    {
        return;
    }
    let seq = e.seq.load(std::sync::atomic::Ordering::Relaxed);
    if claim_entry(e, seq) != slot_map::Verdict::Go {
        return;
    }
    if e.released {
        store.retire_given_back(id, crate::frame::current());
        return;
    }
    store.husk(id, crate::frame::current());
    slot_map::res_note(|r| r.husks_other += 1);
}

#[derive(Clone)]
struct ReleaseJob {
    image: Arc<NativeImage>,
    level: u32,
    ticket: u64,
    va: u64,
    guarded_id: Option<u64>,
}

impl ReleaseJob {
    fn finish(self) {
        let result = if let Some(id) = self.guarded_id {
            if super::slot_map::trim_floor(self.image.image).is_none() {
                super::slot_map::drain_tables();
            }
            let result = self.image.release_if(self.level, self.ticket, || {
                super::slot_map::trim_floor(self.image.image).is_some_and(|f| f >= self.level)
            });
            if result.is_none() {
                defer_trims([id]);
            }
            result
        } else {
            self.image.release(self.level, self.ticket)
        };
        if result.is_some() && self.image.paged() && self.image.held() == 0 {
            husk_emptied(self.va, &self.image);
        }
    }
}

impl Drop for Release {
    fn drop(&mut self) {
        let (lock, bell) = let_go();
        lock.lock().unwrap_or_else(|e| e.into_inner()).push(self.0.clone());
        bell.notify_one();
    }
}

type LetGo = (Mutex<Vec<ReleaseJob>>, pengvin_probe::Condvar);

fn let_go() -> &'static LetGo {
    static QUEUE: OnceLock<LetGo> = OnceLock::new();
    static THREAD: OnceLock<()> = OnceLock::new();
    let queue = QUEUE.get_or_init(|| (Mutex::new(Vec::new()), pengvin_probe::Condvar::new()));
    THREAD.get_or_init(|| {
        let spawned = pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Io, "image levels", 0, move || {
            crate::topology::pin_background_worker();
            let (lock, bell) = queue;
            loop {
                let mut waiting = lock.lock().unwrap_or_else(|e| e.into_inner());
                while waiting.is_empty() {
                    waiting = bell.wait(waiting).unwrap_or_else(|e| e.into_inner());
                }
                let batch = std::mem::take(&mut *waiting);
                drop(waiting);
                for job in batch {
                    job.finish();
                }
            }
        });
        if let Err(why) = spawned {
            tracing::warn!(%why, "no thread to let image levels go: images keep the levels the title hides");
        }
    });
    queue
}

/// Tells our images that `[at, at + len)` of title memory stopped being shown or handed out: a
/// paged image there gives its levels back, and one whole in memory of its own whose range shows no
/// page is judged by the death rule (applied at the next settle).
pub fn notify_unmapped(at: u64, len: u64) {
    if len != 0 {
        let mut unmapped = UNMAPPED.lock().unwrap_or_else(|e| e.into_inner());
        unmapped.push((at, len));
        UNMAPPED_ANY.store(true, std::sync::atomic::Ordering::Release);
    }
}

static HIDDEN: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

pub(crate) fn hidden_under_images() -> [u64; 2] {
    std::array::from_fn(|k| HIDDEN[k].load(std::sync::atomic::Ordering::Relaxed))
}

pub fn held(at: u64, len: u64) -> bool {
    !read_store().overlapping(at, len).is_empty()
}

/// Whether a texture other than `image` takes its texels from memory in `[at, at + len)`.
pub(crate) fn fills_another(at: u64, len: u64, image: &NativeImage) -> bool {
    let store = read_store();
    store.overlapping(at, len).iter().filter_map(|id| store.entries.get(id)).any(|entry| {
        entry.from_memory() && entry.vk_image.as_ref().is_none_or(|held| held.image != image.image)
    })
}

pub fn held_bytes(at: u64, len: u64) -> u64 {
    let store = read_store();
    let images: Vec<(u64, u64)> = store
        .overlapping(at, len)
        .iter()
        .filter_map(|id| store.entries.get(id))
        .map(|e| (e.va, e.size))
        .collect();
    drop(store);
    clipped_union(&images, at, len)
}

fn clipped_union(spans: &[(u64, u64)], at: u64, len: u64) -> u64 {
    let end = at.saturating_add(len);
    let mut clipped: Vec<(u64, u64)> = spans
        .iter()
        .map(|&(va, size)| (va.max(at), va.saturating_add(size).min(end)))
        .collect();
    clipped.sort_unstable();
    let (mut total, mut reached) = (0, 0);
    for &(lo, hi) in &clipped {
        let lo = lo.max(reached);
        if hi > lo {
            total += hi - lo;
            reached = hi;
        }
    }
    total
}

static REFUSED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn refused(k: usize, at: usize, len: usize, why: &dyn std::fmt::Display) {
    let times = REFUSED[k].fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if !times.is_power_of_two() {
        return;
    }
    let at = format_args!("{at:#x}");
    match k {
        0 => tracing::warn!(%at, len, %why, times, "a read of title memory that is not readable: refused"),
        1 => tracing::warn!(%at, len, %why, times, "a write into title memory that is not mapped writable: refused"),
        _ => tracing::warn!(%at, len, times, "a write into memory the table does not hold, outside the title's space: written unpinned"),
    }
}

pub fn read(at: u64, dst: &mut [u8]) -> bool {
    if dst.is_empty() || at == 0 {
        return true;
    }
    match pengvin_linux::mem::read(at as usize, dst) {
        Ok(()) => true,
        Err(why) => {
            refused(0, at as usize, dst.len(), &why);
            false
        }
    }
}

pub fn write(at: u64, src: &[u8]) -> bool {
    if at == 0 {
        return true;
    }
    fill(at, src.len(), |to| {
        to.copy_from_slice(src);
        Ok::<(), std::convert::Infallible>(())
    })
    .is_some()
}

/// Has `produce` write `len` bytes of title memory in place, a system call's writes included. `None` where the memory
/// is not the title's to write, with nothing run. The memory stays mapped until `produce` returns, and what watches it
/// is told whether or not it failed, as a failed one may have written some.
pub fn fill<E>(at: u64, len: usize, produce: impl FnOnce(&mut [u8]) -> Result<(), E>) -> Option<Result<(), E>> {
    use pengvin_linux::mem::{Access, Refused, SPACE, dirty, pin};
    if len == 0 || at == 0 {
        return Some(produce(&mut []));
    }
    let to = at as usize;
    let pinned = match pin(to, len, Access::ReadWrite) {
        Ok(pinned) => Some(pinned),
        Err(Refused::NotReserved) if to.saturating_add(len) <= SPACE.start || to >= SPACE.end => {
            refused(2, to, len, &Refused::NotReserved);
            None
        }
        Err(why) => {
            refused(1, to, len, &why);
            return None;
        }
    };
    let opened = dirty::open(to, len);
    // SAFETY: pinned above, or memory outside the title's space that the caller owns; the title hands the range over
    // for the write.
    let done = produce(unsafe { std::slice::from_raw_parts_mut(to as *mut u8, len) });
    drop(opened);
    drop(pinned);
    notify_mapped(at, len as u64);
    Some(done)
}

pub fn rewritten(at: u64, len: u64) -> [u64; 2] {
    notify_mapped(at, len)
}

pub fn stamp() -> u64 {
    liveness::next_seq()
}

pub fn in_sync(at: u64, len: u64, since: u64) -> bool {
    if len == 0 {
        return true;
    }
    if PENDING_RETILES_ANY.load(std::sync::atomic::Ordering::Acquire) || notices_held_now() {
        return false;
    }
    let store = read_store();
    store.overlapping(at, len).into_iter().all(|id| {
        store.entries.get(&id).is_some_and(|e| e.in_sync_since(at, len, since, e.vk_image.is_some()))
    })
}

pub fn page_landed(_number: u64, shown: &[(usize, usize)]) -> [u64; 2] {
    let mut counts = [0, 0];
    for &(at, len) in shown {
        let va = at as u64;
        let [marked, queued] = notify_mapped(va, len.max(PAGE as usize) as u64);
        counts[0] += marked;
        counts[1] += queued;
    }
    counts
}

pub fn pages_mapped(pages: &[(u64, u64)]) {
    for &(va, _page_num) in pages {
        notify_mapped(va, PAGE);
    }
}

pub fn pages_mapped_later(pages: &[(u64, u64)]) {
    let seq = liveness::next_seq();
    let notices: Vec<(u64, u64, u64)> = pages
        .iter()
        .map(|&(va, _page_num)| {
            (va, PAGE, seq)
        })
        .collect();
    let held = HELD_NOTICES.with(|h| match h.borrow_mut().as_mut() {
        Some(held) => {
            held.extend_from_slice(&notices);
            NOTICES_HELD_NOW.fetch_add(notices.len() as u64, std::sync::atomic::Ordering::Relaxed);
            true
        }
        None => false,
    });
    if !held {
        extend_pending_retiles(notices);
    }
}

thread_local! {
    static HELD_NOTICES: std::cell::RefCell<Option<Vec<(u64, u64, u64)>>> = const { std::cell::RefCell::new(None) };
}

pub(crate) struct HeldNotices(Vec<(u64, u64, u64)>);

#[cfg(test)]
impl HeldNotices {
    pub(crate) fn publish(self) {}
}

impl Drop for HeldNotices {
    fn drop(&mut self) {
        if !self.0.is_empty() {
            NOTICES_HELD_NOW.fetch_sub(self.0.len() as u64, std::sync::atomic::Ordering::Relaxed);
            extend_pending_retiles(self.0.drain(..));
        }
    }
}

pub(crate) fn notices_held_now() -> bool {
    NOTICES_HELD_NOW.load(std::sync::atomic::Ordering::Relaxed) != 0
}

static NOTICES_HELD_NOW: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FLUSHES_BEFORE_REVEAL: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

fn note_flush_before_reveal() {
    use std::sync::atomic::Ordering;
    let held = NOTICES_HELD_NOW.load(Ordering::Relaxed);
    if held == 0 {
        return;
    }
    let flushes = FLUSHES_BEFORE_REVEAL[0].fetch_add(1, Ordering::Relaxed) + 1;
    let notices = FLUSHES_BEFORE_REVEAL[1].fetch_add(held, Ordering::Relaxed) + held;
    if flushes.is_power_of_two() {
        tracing::info!(
            flushes,
            notices,
            held_now = held,
            frame = crate::frame::current(),
            "page-mapping copies: flushes that ran while a copy's page notices waited for its reveal, and the notices waiting then (before #755 P39b these flushes took them and retiled from sources the card read as zero)"
        );
    }
}

pub(crate) fn hold_notices<T>(f: impl FnOnce() -> T) -> (T, HeldNotices) {
    struct Restore(Option<Vec<(u64, u64, u64)>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let left = HELD_NOTICES.with(|h| std::mem::replace(&mut *h.borrow_mut(), self.0.take()));
            drop(left.map(HeldNotices));
        }
    }
    let restore = Restore(HELD_NOTICES.with(|h| h.borrow_mut().replace(Vec::new())));
    let out = f();
    let held = HELD_NOTICES.with(|h| h.borrow_mut().take()).unwrap_or_default();
    drop(restore);
    (out, HeldNotices(held))
}

pub(crate) mod liveness {
    use pengvin_probe::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::{TrackedTexture, read_store};

    static SEQ: AtomicU64 = AtomicU64::new(1);

    pub(super) fn next_seq() -> u64 {
        SEQ.fetch_add(1, Ordering::Relaxed)
    }

    const EVICTIONS_NEWEST: usize = 0;
    const EVICTIONS_NEWEST_BYTES: usize = 1;
    const EVICTIONS_OLDER: usize = 2;
    const EVICTIONS_OLDER_BYTES: usize = 3;
    const COMEBACKS_SAME: usize = 4;
    const COMEBACKS_SAME_NEWEST: usize = 5;
    const COMEBACKS_REWRITTEN: usize = 6;
    const BLACK_SUM: usize = 7;
    const BLACK_MAX: usize = 8;
    const RENAMED_REWRITTEN: usize = 9;
    const RENAMED_SAME: usize = 10;
    const RENAMED_REWRITTEN_ENTRIES: usize = 11;
    const RENAMED_SAME_ENTRIES: usize = 12;
    const CLASSIFY_NS: usize = 13;
    pub(super) const DEATHS: usize = 14;
    pub(super) const FOUND_LIVE: usize = 15;
    pub(super) const WHOLE_DEAD: usize = 16;
    pub(super) const WHOLE_DEAD_BYTES: usize = 17;
    pub(super) const UNMAPPED_DEAD: usize = 18;
    pub(super) const UNMAPPED_DEAD_BYTES: usize = 19;
    pub(super) const WHOLE_BACK: usize = 20;
    pub(super) const WHOLE_BACK_FRAMES: usize = 21;
    pub(super) const REL_DEATHS: usize = 22;
    pub(super) const REL_BACK_SAME: usize = REL_DEATHS + super::RELATIONS;
    pub(super) const REL_WHOLE_BACK: usize = REL_BACK_SAME + super::RELATIONS;
    const COUNTS: usize = REL_WHOLE_BACK + super::RELATIONS;

    static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

    pub(crate) fn counts() -> [u64; COUNTS] {
        std::array::from_fn(|k| COUNT[k].load(Ordering::Relaxed))
    }

    pub(super) fn classify_took(took: std::time::Duration) {
        COUNT[CLASSIFY_NS].fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
    }

    fn by_relation(base: usize, rel: u8) {
        if usize::from(rel) < super::RELATIONS {
            COUNT[base + usize::from(rel)].fetch_add(1, Ordering::Relaxed);
        }
    }

    pub(super) fn died(rel: u8) {
        COUNT[DEATHS].fetch_add(1, Ordering::Relaxed);
        by_relation(REL_DEATHS, rel);
    }

    pub(super) fn found_live() {
        COUNT[FOUND_LIVE].fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn released_whole(bytes: u64, unmapped: bool) {
        let (n, b) = if unmapped {
            (UNMAPPED_DEAD, UNMAPPED_DEAD_BYTES)
        } else {
            (WHOLE_DEAD, WHOLE_DEAD_BYTES)
        };
        COUNT[n].fetch_add(1, Ordering::Relaxed);
        COUNT[b].fetch_add(bytes, Ordering::Relaxed);
    }

    pub(super) fn whole_back(frames: u64, rel: u8) {
        COUNT[WHOLE_BACK].fetch_add(1, Ordering::Relaxed);
        COUNT[WHOLE_BACK_FRAMES].fetch_add(frames, Ordering::Relaxed);
        by_relation(REL_WHOLE_BACK, rel);
    }

    pub(super) fn evicted(e: &mut TrackedTexture, frame: u64, newest: bool, bytes: u64) {
        e.evicted_in = frame;
        e.evicted_newest = newest;
        e.evicted_bytes = bytes;
        *e.told_since_evicted.get_mut() = false;
        let (n, b) = if newest {
            (EVICTIONS_NEWEST, EVICTIONS_NEWEST_BYTES)
        } else {
            (EVICTIONS_OLDER, EVICTIONS_OLDER_BYTES)
        };
        COUNT[n].fetch_add(1, Ordering::Relaxed);
        COUNT[b].fetch_add(bytes, Ordering::Relaxed);
    }

    pub(super) fn came_back(e: &TrackedTexture, frame: u64) {
        if e.told_since_evicted.load(Ordering::Relaxed) {
            COUNT[COMEBACKS_REWRITTEN].fetch_add(1, Ordering::Relaxed);
            return;
        }
        let black = frame.saturating_sub(e.evicted_in);
        COUNT[COMEBACKS_SAME].fetch_add(1, Ordering::Relaxed);
        COUNT[BLACK_SUM].fetch_add(black, Ordering::Relaxed);
        COUNT[BLACK_MAX].fetch_max(black, Ordering::Relaxed);
        if e.evicted_newest {
            COUNT[COMEBACKS_SAME_NEWEST].fetch_add(1, Ordering::Relaxed);
        }
        by_relation(REL_BACK_SAME, e.died_rel);
    }

    pub(super) fn renamed_after_cover(e: &TrackedTexture) {
        let rewritten = e.told_since_covered.load(Ordering::Relaxed);
        let (all, entries, bit) = if rewritten {
            (RENAMED_REWRITTEN, RENAMED_REWRITTEN_ENTRIES, 2u8)
        } else {
            (RENAMED_SAME, RENAMED_SAME_ENTRIES, 1u8)
        };
        COUNT[all].fetch_add(1, Ordering::Relaxed);
        if e.cover_named.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
            COUNT[entries].fetch_add(1, Ordering::Relaxed);
        }
    }

    const CHUNK: usize = 4096;

    pub(super) fn latest_over(spans: &[(u64, u64, u64)]) -> Vec<(u64, usize)> {
        let n = spans.len();
        let mut by_start: Vec<usize> = (0..n).collect();
        by_start.sort_unstable_by_key(|&i| spans[i].0);
        let starts: Vec<u64> = by_start.iter().map(|&i| spans[i].0).collect();
        let mut ends: Vec<u64> = spans.iter().map(|s| s.1).collect();
        ends.sort_unstable();
        ends.dedup();
        let m = ends.len();
        let mut tree = vec![(0u64, 0usize); m + 1];
        let mut asks: Vec<(usize, usize)> = (0..n)
            .map(|i| (starts.partition_point(|&s| s < spans[i].1), i))
            .collect();
        asks.sort_unstable();
        let mut out = vec![(0u64, 0usize); n];
        let mut put = 0;
        for (before, i) in asks {
            while put < before {
                let j = by_start[put];
                let (_, end, seq) = spans[j];
                let mut k = m - ends.partition_point(|&e| e < end);
                while k <= m {
                    tree[k] = tree[k].max((seq, j));
                    k += k.isolate_lowest_one();
                }
                put += 1;
            }
            let mut k = m - ends.partition_point(|&e| e <= spans[i].0);
            let mut latest = (0, i);
            while k > 0 {
                latest = latest.max(tree[k]);
                k -= k.isolate_lowest_one();
            }
            out[i] = latest;
        }
        out
    }

    #[allow(clippy::type_complexity)]
    fn snapshot<T>(
        keyed: bool,
        pick: impl Fn(u64, &TrackedTexture) -> Option<T>,
    ) -> (
        Vec<(u64, u64, u64)>,
        Vec<u64>,
        Vec<u64>,
        Vec<(usize, T)>,
        f64,
    ) {
        let ids: Vec<u64> = read_store().entries.keys().copied().collect();
        let mut spans = Vec::with_capacity(ids.len());
        let mut kept = Vec::with_capacity(ids.len());
        let mut keys = Vec::with_capacity(if keyed { ids.len() } else { 0 });
        let mut picked = Vec::new();
        let mut hold_ms: f64 = 0.0;
        for chunk in ids.chunks(CHUNK) {
            let held = std::time::Instant::now();
            let store = read_store();
            for id in chunk {
                let Some(e) = store.entries.get(id) else {
                    continue;
                };
                if let Some(v) = pick(*id, e) {
                    picked.push((spans.len(), v));
                }
                spans.push((
                    e.va,
                    e.va.saturating_add(e.live_reach().max(1)),
                    e.seq.load(Ordering::Relaxed),
                ));
                kept.push(*id);
                if keyed {
                    keys.push(super::layout_key(e));
                }
            }
            drop(store);
            hold_ms = hold_ms.max(held.elapsed().as_secs_f64() * 1e3);
        }
        (spans, kept, keys, picked, hold_ms)
    }

    #[derive(Clone, Copy, Default)]
    pub(crate) struct Sweep {
        pub sweeps: u64,
        pub entries: u64,
        pub live: u64,
        pub live_bytes: u64,
        pub waiting: u64,
        pub waiting_bytes: u64,
        pub kept: u64,
        pub kept_bytes: u64,
        pub kept_newest: u64,
        pub narrowed: u64,
        pub narrowed_bytes: u64,
        pub ms: f64,
        pub hold_ms: f64,
    }

    static SWEEP: Mutex<Sweep> = Mutex::new(Sweep {
        sweeps: 0,
        entries: 0,
        live: 0,
        live_bytes: 0,
        waiting: 0,
        waiting_bytes: 0,
        kept: 0,
        kept_bytes: 0,
        kept_newest: 0,
        narrowed: 0,
        narrowed_bytes: 0,
        ms: 0.0,
        hold_ms: 0.0,
    });
    static CANDIDATES: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

    pub(crate) fn sweep_last() -> Sweep {
        *SWEEP.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn take_candidates(n: usize) -> Vec<(u64, u64)> {
        let mut c = CANDIDATES.lock().unwrap_or_else(|e| e.into_inner());
        let from = c.len().saturating_sub(n);
        c.split_off(from)
    }

    const SWEEP_EVERY_MS: u64 = 1000;

    pub(super) fn tick() {
        static START: std::sync::LazyLock<std::time::Instant> =
            std::sync::LazyLock::new(std::time::Instant::now);
        static LAST: AtomicU64 = AtomicU64::new(0);
        static SWEEPER: std::sync::OnceLock<Option<crate::d3d12x::accounts::Aside<()>>> =
            std::sync::OnceLock::new();
        static ENDED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let now = START.elapsed().as_millis() as u64 + SWEEP_EVERY_MS;
        let last = LAST.load(Ordering::Relaxed);
        if now < last + SWEEP_EVERY_MS
            || LAST
                .compare_exchange(last, now, Ordering::AcqRel, Ordering::Relaxed)
                .is_err()
        {
            return;
        }
        let Some(sweeper) = SWEEPER
            .get_or_init(|| crate::d3d12x::accounts::Aside::new("texture deaths", |()| sweep()))
        else {
            return;
        };
        if let crate::d3d12x::accounts::Given::Gone(()) = sweeper.give(())
            && !ENDED.swap(true, Ordering::Relaxed)
        {
            tracing::warn!(
                "texture deaths: the sweep's thread ended (its work panicked), so no texture is found dead any more"
            );
        }
    }

    struct Look {
        narrowed: u64,
        rewritten: u64,
        mortal: bool,
        marked: bool,
        evicted: bool,
        bytes: u64,
    }

    pub(super) fn sweep() {
        let _sweeping = pengvin_probe::span!("textures: a sweep");
        let started = std::time::Instant::now();
        let (spans, ids, keys, picked, hold_ms) = snapshot(true, |_, e| {
            (e.owners == 0 && e.from_memory()).then(|| Look {
                narrowed: e.reach.saturating_sub(e.live_reach()),
                rewritten: e.rewritten_seq.load(Ordering::Relaxed),
                mortal: e.mortal(),
                marked: e.covered.load(Ordering::Relaxed),
                evicted: e.evicted.load(Ordering::Relaxed),
                bytes: e
                    .vk_image
                    .as_ref()
                    .filter(|i| i.owns_memory())
                    .map_or(0, |i| i.held()),
            })
        });
        let (mut s, mut candidates, exact) = judge(&spans, &ids, &keys, picked);
        for chunk in exact.chunks(256) {
            let store = read_store();
            for &(id, bytes) in chunk {
                if let Some(witness) = store.witness_of(id) {
                    candidates.push((id, witness));
                    s.waiting += 1;
                    s.waiting_bytes += bytes;
                } else if bytes != 0 {
                    s.live += 1;
                    s.live_bytes += bytes;
                }
            }
        }
        s.hold_ms = hold_ms;
        s.ms = started.elapsed().as_secs_f64() * 1e3;
        *CANDIDATES.lock().unwrap_or_else(|e| e.into_inner()) = candidates;
        let mut last = SWEEP.lock().unwrap_or_else(|e| e.into_inner());
        s.sweeps = last.sweeps + 1;
        *last = s;
    }

    #[allow(clippy::type_complexity)]
    fn judge(
        spans: &[(u64, u64, u64)],
        ids: &[u64],
        keys: &[u64],
        picked: Vec<(usize, Look)>,
    ) -> (Sweep, Vec<(u64, u64)>, Vec<(u64, u64)>) {
        let latest = latest_over(spans);
        let mut s = Sweep {
            entries: spans.len() as u64,
            ..Sweep::default()
        };
        let mut candidates = Vec::new();
        let mut exact = Vec::new();
        for (k, l) in picked {
            let named = spans[k].2;
            let (top, witness) = latest[k];
            if l.narrowed != 0 {
                s.narrowed += 1;
                s.narrowed_bytes += l.narrowed;
            }
            if l.marked {
                if !l.evicted && l.bytes != 0 {
                    s.kept += 1;
                    s.kept_bytes += l.bytes;
                    s.kept_newest += u64::from(top <= named);
                }
                continue;
            }
            if l.evicted {
                continue;
            }
            if l.mortal && l.rewritten > named && top > l.rewritten {
                if spans[witness].0 == spans[k].0 && keys[witness] == keys[k] {
                    exact.push((ids[k], l.bytes));
                    continue;
                }
                candidates.push((ids[k], ids[witness]));
                s.waiting += 1;
                s.waiting_bytes += l.bytes;
            } else if l.bytes != 0 {
                s.live += 1;
                s.live_bytes += l.bytes;
            }
        }
        (s, candidates, exact)
    }

    #[cfg(test)]
    pub(super) fn candidates_in(store: &super::Store) -> Vec<(u64, u64)> {
        let mut spans = Vec::new();
        let mut ids = Vec::new();
        let mut keys = Vec::new();
        let mut picked = Vec::new();
        for (&id, e) in &store.entries {
            if e.owners == 0 && e.from_memory() {
                picked.push((
                    spans.len(),
                    Look {
                        narrowed: e.reach.saturating_sub(e.live_reach()),
                        rewritten: e.rewritten_seq.load(Ordering::Relaxed),
                        mortal: e.mortal(),
                        marked: e.covered.load(Ordering::Relaxed),
                        evicted: e.evicted.load(Ordering::Relaxed),
                        bytes: 0,
                    },
                ));
            }
            spans.push((
                e.va,
                e.va.saturating_add(e.live_reach().max(1)),
                e.seq.load(Ordering::Relaxed),
            ));
            ids.push(id);
            keys.push(super::layout_key(e));
        }
        let (_, mut candidates, exact) = judge(&spans, &ids, &keys, picked);
        candidates.extend(
            exact
                .into_iter()
                .filter_map(|(id, _)| store.witness_of(id).map(|w| (id, w))),
        );
        candidates
    }

    pub(crate) fn tell(when: &str) {
        let c = sweep_last();
        let k = counts();
        let mb = |b: u64| b >> 20;
        let same = k[COMEBACKS_SAME];
        tracing::info!(
            when,
            sweeps = c.sweeps,
            sweep_entries = c.entries,
            live_unowned = c.live,
            live_unowned_mb = mb(c.live_bytes),
            dead_waiting = c.waiting,
            dead_waiting_mb = mb(c.waiting_bytes),
            dead_kept = c.kept,
            dead_kept_mb = mb(c.kept_bytes),
            dead_kept_newest = c.kept_newest,
            census_ms = format_args!("{:.1}", c.ms),
            census_hold_ms = format_args!("{:.1}", c.hold_ms),
            deaths = k[DEATHS],
            found_live = k[FOUND_LIVE],
            released_dead_whole = k[WHOLE_DEAD],
            released_dead_whole_mb = mb(k[WHOLE_DEAD_BYTES]),
            dead_unmapped = k[UNMAPPED_DEAD],
            dead_unmapped_mb = mb(k[UNMAPPED_DEAD_BYTES]),
            whole_back = k[WHOLE_BACK],
            retiring = crate::d3d12x::sync::retiring(),
            reach_narrowed = c.narrowed,
            reach_narrowed_mb = mb(c.narrowed_bytes),
            grown_inline = crate::vk::memory::grown_inline(),
            rel_same_va_same_layout = k[REL_DEATHS],
            rel_same_va_other_layout = k[REL_DEATHS + 1],
            rel_inside = k[REL_DEATHS + 2],
            rel_contains = k[REL_DEATHS + 3],
            rel_partial = k[REL_DEATHS + 4],
            back_same_rel_same_va_same_layout = k[REL_BACK_SAME],
            back_same_rel_same_va_other_layout = k[REL_BACK_SAME + 1],
            back_same_rel_inside = k[REL_BACK_SAME + 2],
            back_same_rel_contains = k[REL_BACK_SAME + 3],
            back_same_rel_partial = k[REL_BACK_SAME + 4],
            whole_back_rel_same_va_same_layout = k[REL_WHOLE_BACK],
            whole_back_rel_same_va_other_layout = k[REL_WHOLE_BACK + 1],
            whole_back_rel_inside = k[REL_WHOLE_BACK + 2],
            whole_back_rel_contains = k[REL_WHOLE_BACK + 3],
            whole_back_rel_partial = k[REL_WHOLE_BACK + 4],
            whole_back_frames_mean = format_args!(
                "{:.1}",
                if k[WHOLE_BACK] == 0 {
                    0.0
                } else {
                    k[WHOLE_BACK_FRAMES] as f64 / k[WHOLE_BACK] as f64
                }
            ),
            evictions_newest = k[EVICTIONS_NEWEST],
            evictions_newest_mb = mb(k[EVICTIONS_NEWEST_BYTES]),
            evictions_older = k[EVICTIONS_OLDER],
            evictions_older_mb = mb(k[EVICTIONS_OLDER_BYTES]),
            evict_classify_ms_total = format_args!("{:.1}", k[CLASSIFY_NS] as f64 / 1e6),
            comebacks_same_bytes = same,
            comebacks_same_bytes_newest = k[COMEBACKS_SAME_NEWEST],
            comebacks_rewritten = k[COMEBACKS_REWRITTEN],
            black_frames_sum = k[BLACK_SUM],
            black_frames_max = k[BLACK_MAX],
            black_frames_mean = format_args!(
                "{:.1}",
                if same == 0 {
                    0.0
                } else {
                    k[BLACK_SUM] as f64 / same as f64
                }
            ),
            renamed_after_cover_rewritten = k[RENAMED_REWRITTEN],
            renamed_after_cover_same = k[RENAMED_SAME],
            renamed_after_cover_rewritten_entries = k[RENAMED_REWRITTEN_ENTRIES],
            renamed_after_cover_same_entries = k[RENAMED_SAME_ENTRIES],
            slot_heaps = super::super::slot_map::heaps_now().0,
            slot_heaps_mb = mb(super::super::slot_map::heaps_now().1),
            slot_views_known = super::super::release_slots::views_known(),
            "texture liveness: the last death sweep's gauges (live unowned images, dead ones not let go yet, dead ones holding memory still), entries found dead and the memory they gave back (levels: evictions_*, whole: released_dead_whole, unmapped ranges: dead_unmapped), comebacks over the same bytes (black between) or rewritten ones, namings of dead entries, and the CBV/SRV/UAV heaps and views known"
        );
        let rr = super::retile_reach_stats::snapshot();
        if rr.whole + rr.partial + rr.unshown + rr.kept_whole_unshown + rr.gap_retiled + rr.gap_unshown != 0
            || rr.parked != rr.parked_cleared
        {
            tracing::info!(
                when,
                whole = rr.whole,
                partial = rr.partial,
                partial_first_byte_shown = rr.partial_first_byte_shown,
                unshown = rr.unshown,
                kept_whole_unshown = rr.kept_whole_unshown,
                gap_retiled = rr.gap_retiled,
                gap_unshown = rr.gap_unshown,
                parked = rr.parked,
                parked_cleared = rr.parked_cleared,
                "retile source reach: page-by-page level reads, preserved already-whole-retiled levels on unmap, and coarser levels a reach mapped outside the job's runs (gap_retiled: retiled with it, gap_unshown: left reading 0; parked: levels left owed for an unshown source, #755 P168b)"
            );
        }
        super::defer_finer::tell(when);
        super::retile_take::tell(when);
    }
}

mod retile_take {
    use std::sync::atomic::{AtomicU64, Ordering};

    pub(super) const PENDING: usize = 0;
    pub(super) const PROMOTED: usize = 1;
    pub(super) const GONE: usize = 0;
    pub(super) const URGENT: usize = 1;
    pub(super) const NOT_MEMORY: usize = 2;
    pub(super) const EVICTED: usize = 3;
    pub(super) const DORMANT: usize = 4;
    pub(super) const IMAGELESS: usize = 5;
    pub(super) const NO_RUNS: usize = 6;
    pub(super) const JOB: usize = 7;
    const NAMES: [&str; 8] = ["gone", "urgent", "not_memory", "evicted", "dormant", "imageless", "no_runs", "jobs"];

    static COUNTS: [[AtomicU64; NAMES.len() + 1]; 2] = [const { [const { AtomicU64::new(0) }; NAMES.len() + 1] }; 2];

    #[derive(Default)]
    pub(super) struct Took([u64; NAMES.len()], u64);

    impl Took {
        pub(super) fn drew(&mut self, ids: usize) {
            self.1 = ids as u64;
        }

        pub(super) fn add(&mut self, outcome: usize) {
            self.0[outcome] += 1;
        }

        pub(super) fn tally(self, queue: usize) {
            if !cfg!(feature = "diagnostics") {
                return;
            }
            for (count, n) in COUNTS[queue].iter().zip(self.0.into_iter().chain([self.1])) {
                if n != 0 {
                    count.fetch_add(n, Ordering::Relaxed);
                }
            }
        }
    }

    fn line(queue: usize) -> String {
        let load = |k: usize| COUNTS[queue][k].load(Ordering::Relaxed);
        text(std::array::from_fn(load), load(NAMES.len()))
    }

    fn text(counts: [u64; NAMES.len()], drawn: u64) -> String {
        let mut text = format!("ids={drawn}");
        for (name, n) in NAMES.iter().zip(counts) {
            if n != 0 {
                text += &format!(" {name}={n}");
            }
        }
        text
    }

    pub(super) fn tell(when: &str) {
        if COUNTS.iter().flatten().all(|c| c.load(Ordering::Relaxed) == 0) {
            return;
        }
        tracing::info!(
            when,
            pending = %line(PENDING),
            promoted = %line(PROMOTED),
            "retile take: what the ids the prologue's takes drew from the dirty queue (pending) and the promoted queue came to since the start: ids drawn, then a retile job or why none, which sum to ids (#755 P168)"
        );
    }
}

mod defer_finer {
    use std::sync::atomic::{AtomicU64, Ordering};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) enum NotDeferred {
        SlotNames,
        FloorUnknown,
        SlotRulesOff,
        DirectUse,
        TargetOrUav,
    }

    const NOT_DEFERRED: [&str; 5] = [
        "slot_names",
        "floor_unknown",
        "slot_rules_off",
        "direct_use",
        "target_or_uav",
    ];

    static COUNTS: [AtomicU64; (2 + NOT_DEFERRED.len()) * 2] =
        [const { AtomicU64::new(0) }; (2 + NOT_DEFERRED.len()) * 2];

    fn add(pair: usize, bytes: u64) {
        if cfg!(feature = "diagnostics") {
            COUNTS[pair * 2].fetch_add(1, Ordering::Relaxed);
            COUNTS[pair * 2 + 1].fetch_add(bytes, Ordering::Relaxed);
        }
    }

    pub(super) fn note_deferred(bytes: u64) {
        add(0, bytes);
    }

    pub(super) fn note_promoted(bytes: u64) {
        add(1, bytes);
    }

    pub(super) fn note_not_deferred(why: NotDeferred, bytes: u64) {
        add(2 + why as usize, bytes);
    }

    pub(super) fn tell(when: &str) {
        let pair = |k: usize| {
            (
                COUNTS[k * 2].load(Ordering::Relaxed),
                COUNTS[k * 2 + 1].load(Ordering::Relaxed),
            )
        };
        let deferred = pair(0);
        let promoted = pair(1);
        let not_deferred: [(u64, u64); 5] = std::array::from_fn(|k| pair(2 + k));
        let any_not = not_deferred.iter().any(|(c, _)| *c != 0);
        if deferred.0 == 0 && promoted.0 == 0 && !any_not {
            return;
        }
        let why: Vec<String> = not_deferred
            .iter()
            .zip(NOT_DEFERRED)
            .filter(|(k, _)| k.0 != 0)
            .map(|(k, name)| format!("{name}={}/{}", k.0, k.1 >> 20))
            .collect();
        let not_deferred_why = if why.is_empty() { "none".to_string() } else { why.join(" ") };
        tracing::info!(
            when,
            deferred_finer = deferred.0,
            deferred_finer_mb = deferred.1 >> 20,
            promoted_finer = promoted.0,
            promoted_finer_mb = promoted.1 >> 20,
            not_deferred_why = %not_deferred_why,
            "retile defer: dirty levels finer than every live descriptor slot deferred until named, promoted once named, and finer-than-latest-view levels retiled by reason (count/MiB)"
        );
    }
}

#[cfg(test)]
mod retile_ownership_tests {
    use super::*;

    static ISOLATION: pengvin_probe::Mutex<()> = pengvin_probe::Mutex::new(());

    fn isolate() -> pengvin_probe::MutexGuard<'static, ()> {
        ISOLATION.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn with_image(e: &mut TrackedTexture) {
        e.native = Some(NativeImageHandle {
            image: Default::default(),
            format: Default::default(),
            width: 4,
            height: 4,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            samples: 1,
            dimension: 3,
        });
    }

    fn tracked_texture(store: &mut Store, va: u64) -> u64 {
        tracked_texture_as(store, va, 28)
    }

    fn tracked_texture_as(store: &mut Store, va: u64, format: u32) -> u64 {
        let desc = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 4,
            height: 4,
            depth_or_array_size: 2,
            mip_levels: 2,
            format,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        };
        let entry = TrackedTexture::new(va, &desc);
        entry.clear_pending();
        store.insert(entry)
    }

    #[test]
    fn an_image_is_in_sync_with_a_landing_only_if_retiled_after_it_and_untouched_since() {
        use std::sync::atomic::Ordering;
        let mut store = Store::default();
        let id = tracked_texture(&mut store, 0x10000);
        let e = store.entries.get_mut(&id).unwrap();
        e.invalidate_before(2);
        e.take_dirty_with(false, |_, _| SourceReach::Whole);
        let since = stamp();
        assert!(e.in_sync_since(0x10200, 64, since, true));
        assert!(!e.in_sync_since(0x10200, 64, since, false), "no image");
        assert!(!e.in_sync_since(0x10200, 64, e.unsynced.load(Ordering::Relaxed), true), "made at or after the landing");
        e.mark(1, 1);
        assert!(e.in_sync_since(0x10200, 64, since, true), "a level the bytes don't reach");
        assert!(!e.in_sync_since(0x10600, 16, since, true), "a level they reach is dirty");
        e.mark(0, 0);
        assert!(!e.in_sync_since(0x10200, 64, since, true), "dirty");
        e.take_dirty_with(false, |_, _| SourceReach::Whole);
        assert!(e.in_sync_since(0x10200, 64, since, true));
        e.mark_unsynced();
        assert!(!e.in_sync_since(0x10200, 64, since, true), "a write by the card, a view or a remake since");
        let later = stamp();
        assert!(e.in_sync_since(0x10200, 64, later, true));
        e.evicted.store(true, Ordering::Relaxed);
        assert!(!e.in_sync_since(0x10200, 64, later, true), "evicted");
        e.evicted.store(false, Ordering::Relaxed);
        e.mark(0, 0);
        e.take_dirty_with(false, |_, _| SourceReach::Partial);
        assert!(!e.in_sync_since(0x10200, 64, later, true), "last retiled from a source partly shown");
        e.mark(0, 0);
        e.take_dirty_with(false, |_, _| SourceReach::Whole);
        assert!(e.in_sync_since(0x10200, 64, later, true));
        e.desc.flags = 0x4;
        assert!(!e.in_sync_since(0x10200, 64, later, true), "the card may store into it");
        e.desc.flags = 0;
        e.console_layout = None;
        assert!(!e.in_sync_since(0x10200, 64, later, true), "which subresources the bytes reach is not known");
    }

    #[test]
    fn compressed_aliases_find_only_their_own_family() {
        let _guard = isolate();
        let va = 0x10000;
        for (first, second) in [([70, 71, 72], [79, 80, 81]), ([73, 74, 75], [76, 77, 78])] {
            let mut store = Store::default();
            let first_id = tracked_texture_as(&mut store, va, first[0]);
            let second_id = tracked_texture_as(&mut store, va, second[0]);
            assert_ne!(first_id, second_id);
            let desc = |format| ResourceDesc { format, ..store.entries[&first_id].desc };
            for format in first {
                assert_eq!(store.find(va, &desc(format)), Some(first_id), "format {format}");
            }
            for format in second {
                assert_eq!(store.find(va, &desc(format)), Some(second_id), "format {format}");
            }
        }
    }

    #[test]
    fn narrowed_pure_rt_keeps_uav_and_incompatible_format_aliases_separate() {
        let _guard = isolate();
        let va = 0x2_0000;
        let claim = Claim { call: "test", mip: 0 };
        let base_rt = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 1280,
            height: 720,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 10,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags: 0x1,
        };
        let mut store = Store::default();
        let (rt_id, _) = store.get_or_insert(va, &base_rt, 0, claim);

        let before = alias_compat_stats();
        let srv_same = ResourceDesc { flags: 0, ..base_rt };
        assert_eq!(store.find(va, &srv_same), Some(rt_id));
        assert_eq!(store.get_or_insert(va, &srv_same, 0, claim).0, rt_id);
        assert_eq!(alias_compat_stats(), before);

        let uav_same = ResourceDesc { flags: 0x4, ..base_rt };
        assert_eq!(store.find(va, &uav_same), None);
        let (uav_id, _) = store.get_or_insert(va, &uav_same, 0, claim);
        assert_ne!(uav_id, rt_id);
        let s1 = alias_compat_stats();
        assert_eq!(s1.find_would_refuse - before.find_would_refuse, 1);
        assert_eq!(s1.find_missing_storage - before.find_missing_storage, 1);
        assert_eq!(store.find(va, &base_rt), Some(rt_id));
        assert_eq!(store.find(va, &uav_same), Some(uav_id));
        assert_eq!(store.get_or_insert(va, &uav_same, 0, claim).0, uav_id);
        assert_eq!(alias_compat_stats(), s1);

        let cross_rt = ResourceDesc { format: 12, flags: 0x1, ..base_rt };
        assert_eq!(store.find(va, &cross_rt), None);
        let (cross_id, _) = store.get_or_insert(va, &cross_rt, 0, claim);
        assert_ne!(cross_id, rt_id);
        assert_ne!(cross_id, uav_id);
        assert_eq!(store.find(va, &cross_rt), Some(cross_id));
        let s2 = alias_compat_stats();
        assert_eq!(s2.find_incompatible_format - s1.find_incompatible_format, 1);

        let va2 = 0x3_0000;
        let rgba_rt = ResourceDesc { format: 28, flags: 0x1, ..base_rt };
        let (rgba_id, _) = store.get_or_insert(va2, &rgba_rt, 0, claim);
        assert_eq!(store.find(va2, &ResourceDesc { format: 29, flags: 0, ..base_rt }), Some(rgba_id));
        assert_eq!(store.find(va2, &ResourceDesc { format: 29, flags: 0x1, ..base_rt }), Some(rgba_id));
        assert_eq!(store.find(va2, &ResourceDesc { format: 30, flags: 0, ..base_rt }), None);
        assert_eq!(store.find(va2, &ResourceDesc { format: 28, flags: 0x4, ..base_rt }), None);

        let va3 = 0x4_0000;
        let bc3_3d = ResourceDesc {
            dimension: 4,
            width: 16,
            height: 16,
            depth_or_array_size: 4,
            format: 77,
            flags: 0,
            ..base_rt
        };
        let (bc3_id, _) = store.get_or_insert(va3, &bc3_3d, 0, claim);
        assert_eq!(store.find(va3, &ResourceDesc { flags: 0x4, ..bc3_3d }), Some(bc3_id));

        let va4 = 0x5_0000;
        let non_rt = ResourceDesc { flags: 0, ..base_rt };
        let (non_rt_id, _) = store.get_or_insert(va4, &non_rt, 0, claim);
        let s3 = alias_compat_stats();
        let (rt_alias_id, _) = store.get_or_insert(va4, &ResourceDesc { flags: 0x1, ..base_rt }, 0, claim);
        assert_ne!(rt_alias_id, non_rt_id);
        assert_eq!(alias_compat_stats().find_missing_color_rt - s3.find_missing_color_rt, 1);
    }

    fn counts_since(before: &[u64], k: usize) -> u64 {
        liveness::counts()[k] - before[k]
    }

    fn rewrite(store: &mut Store, va: u64) {
        let seq = liveness::next_seq();
        for id in store.overlapping(va, 8) {
            store.entries[&id].told_rewritten(va, 8, seq);
        }
    }

    fn dead(store: &Store) -> Vec<u64> {
        let mut ids: Vec<u64> = liveness::candidates_in(store)
            .into_iter()
            .filter(|&(id, witness)| store.dead_by(id, witness))
            .map(|(id, _)| id)
            .collect();
        ids.sort_unstable();
        ids
    }

    fn marked(store: &Store, id: u64) -> bool {
        store.entries[&id]
            .covered
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    #[test]
    fn created_with_size_adopts_released_memory_texture_and_defers_retile_until_first_use() {
        use std::sync::atomic::Ordering;
        let _isolation = isolate();
        let va = 0x50_0000_0000;
        let desc = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 4,
            height: 4,
            depth_or_array_size: 2,
            mip_levels: 2,
            format: 28,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        };
        let id = {
            let mut store = write_store();
            let entry = TrackedTexture::new(va, &desc);
            entry.clear_pending();
            let id = store.insert(entry);
            let e = store.entries.get_mut(&id).unwrap();
            with_image(e);
            for level in &e.levels {
                level.0.store(Level::WHOLE, Relaxed);
            }
            assert!(e.set_released(id, true));
            id
        };
        DIRTY.lock().unwrap().retain(|&x| x != id);
        assert!(!texture_in(va, 0x1000), "span unwatched while released");

        let adopted = created_with_size(va, &desc, None).expect("reuses released entry");
        assert_eq!(adopted.0.get(), id);
        assert!(texture_in(va, 0x1000), "span re-registered on adoption");
        {
            let store = read_store();
            let e = &store.entries[&id];
            assert!(!e.released);
            assert_eq!(e.owners, 1);
            assert!(e.reachable_dirty(), "all mips marked dirty on adoption");
            assert!(
                e.levels.iter().all(|l| l.0.load(Relaxed) == Level::MARKED),
                "WHOLE cleared and MARKED set on every level"
            );
            assert!(e.dormant.load(Ordering::Acquire), "retile held dormant until first use");
            assert!(e.dormant_dirty.load(Ordering::Acquire));
            assert!(!e.queued(), "not queued at creation before pixels are written");
        }
        assert!(!DIRTY.lock().unwrap().contains(&id), "not in DIRTY before first use");

        // An intervening retile pass before the first view/use must not consume dirty bits.
        let (jobs, urgent) = take_jobs(retile_take::PENDING, vec![id]);
        assert!(jobs.is_empty() && urgent.is_empty());
        {
            let store = read_store();
            let e = &store.entries[&id];
            assert!(e.reachable_dirty(), "dirty bits preserved across intervening submit");
            assert!(e.dormant_dirty.load(Ordering::Acquire));
            // First view/use names the texture, waking and queuing it onto DIRTY.
            assert!(!e.name(id));
            assert!(!e.dormant.load(Ordering::Acquire));
            assert!(!e.dormant_dirty.load(Ordering::Acquire));
            assert!(e.queued(), "queued once named");
        }
        assert!(DIRTY.lock().unwrap().contains(&id));

        DIRTY.lock().unwrap().retain(|&x| x != id);
        write_store().retire(id, &|| "test cleanup".into());
    }

    #[test]
    fn aliases_and_shapes_not_named_for_long_stay_live() {
        let _isolation = isolate();
        let mut store = Store::default();
        let va = 0x300_0000;
        let a = tracked_texture(&mut store, va);
        let b = tracked_texture(&mut store, va);
        for _ in 0..100 {
            store.entries[&a].name(a);
            store.entries[&b].name(b);
        }
        assert!(
            dead(&store).is_empty(),
            "two shapes named over the same bytes with no rewrite: both live"
        );
        let lone = tracked_texture(&mut store, va + 0x100_0000);
        rewrite(&mut store, va + 0x100_0000);
        for _ in 0..10_000 {
            liveness::next_seq();
        }
        assert!(dead(&store).is_empty());
        let c = liveness::candidates_in(&store);
        store.release_dead(&c, 1 << 20);
        assert!(!marked(&store, lone) && !marked(&store, a) && !marked(&store, b));
    }

    #[test]
    fn a_dead_entry_named_again_is_live_and_queued_for_its_retile() {
        let _isolation = isolate();
        use std::sync::atomic::Ordering;
        let mut store = Store::default();
        let va = 0x400_0000;
        let old = tracked_texture(&mut store, va);
        rewrite(&mut store, va);
        let new = tracked_texture_as(&mut store, va, 10);
        let c = liveness::candidates_in(&store);
        assert_eq!(
            c,
            vec![(old, new)],
            "the witness is the shape named over its bytes"
        );
        let before = liveness::counts();
        assert!(
            store.release_dead(&c, 0).is_empty(),
            "no image here: nothing to give back"
        );
        assert!(marked(&store, old) && !marked(&store, new));
        assert_eq!(counts_since(&before, liveness::DEATHS), 1);
        store.release_dead(&c, 0);
        assert_eq!(counts_since(&before, liveness::DEATHS), 1);
        assert_eq!(counts_since(&before, liveness::FOUND_LIVE), 1);
        assert!(liveness::candidates_in(&store).is_empty());
        with_image(store.entries.get_mut(&old).unwrap());
        store.entries[&old].evicted.store(true, Ordering::Relaxed);
        DIRTY
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|&id| id != old);
        assert!(
            store.entries[&old].name(old),
            "naming undoes the release"
        );
        assert!(!marked(&store, old), "live again");
        assert!(
            DIRTY
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .contains(&old),
            "queued for its retile"
        );
        assert!(
            dead(&store).is_empty(),
            "named last, and the other shape's bytes not rewritten since it was named"
        );
    }

    fn laid_out_texture(store: &mut Store, va: u64, format: u32, size: u32, mips: u16) -> u64 {
        let desc = ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: u64::from(size),
            height: size,
            depth_or_array_size: 1,
            mip_levels: mips,
            format,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags: 0,
        };
        let entry = TrackedTexture::new(va, &desc);
        entry.clear_pending();
        store.insert(entry)
    }

    #[test]
    fn gpu_retile_planning_preserves_the_cpu_prologue_work() {
        let _isolation = isolate();
        let mut store = Store::default();
        let va = 0x10000;
        let id = tracked_texture(&mut store, va);
        let entry = store.entries.get_mut(&id).unwrap();
        entry.mark_bytes(va + 512, 8);
        entry.set_queued(true);

        let writes = [(va, 8), (va + 4, 8), (va + 1536, 16)];
        let producer = store.gpu_write_runs(writes);
        let abandoned = store.gpu_write_runs(writes);
        drop(abandoned);

        let entry = store.entries.get_mut(&id).unwrap();
        assert!(entry.queued());
        assert!(entry.take_dirty(0, false).is_empty());
        assert!(entry.reachable_dirty());
        assert_eq!(producer, [(id, vec![(1, 0, 2)])]);
    }

    #[test]
    fn stencil_twin_desc_and_view_formats_match_depth_stencil_uav_planes() {
        let _isolation = isolate();
        use crate::vk::ffi::{
            VK_FORMAT_D16_UNORM_S8_UINT, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_FORMAT_R8_UINT, VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_STENCIL_BIT,
        };
        use crate::vk::image::{dxgi_format_info, dxgi_format_info_for, view_format, FormatSupport};

        let make_desc = |format, flags| ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 2560,
            height: 1440,
            depth_or_array_size: 1,
            mip_levels: 1,
            format,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags,
        };

        for fmt in [20, 45, 118] {
            let stwin = stencil_twin_desc(&make_desc(fmt, 0x6)).expect("depth+stencil+UAV needs stencil twin");
            assert_eq!(stwin.format, 62);
            assert_eq!(stwin.flags, 0x4);
            assert!(stencil_twin_desc(&make_desc(fmt, 0x2)).is_none());
        }
        assert!(stencil_twin_desc(&make_desc(40, 0x6)).is_none());
        assert!(stencil_twin_desc(&make_desc(55, 0x6)).is_none());

        let native = FormatSupport::default();
        let fallback = FormatSupport { d16_unorm_s8_uint: false, ..native };
        for (support, ds_format) in
            [(native, VK_FORMAT_D16_UNORM_S8_UINT), (fallback, VK_FORMAT_D32_SFLOAT_S8_UINT)]
        {
            let ds_info = dxgi_format_info_for(118, support).unwrap();
            assert_eq!(view_format(&ds_info, 56, false, false), (ds_format, VK_IMAGE_ASPECT_DEPTH_BIT));
            assert_eq!(view_format(&ds_info, 62, false, true), (ds_format, VK_IMAGE_ASPECT_STENCIL_BIT));
            assert_eq!(view_format(&ds_info, 118, false, true), (ds_format, VK_IMAGE_ASPECT_STENCIL_BIT));
        }

        let r8_info = dxgi_format_info(62).unwrap();
        for view_fmt in [62, 118, 120] {
            assert_eq!(view_format(&r8_info, view_fmt, false, true), (VK_FORMAT_R8_UINT, VK_IMAGE_ASPECT_COLOR_BIT));
        }

        assert_eq!(twin_desc_for(&make_desc(118, 0x6), native).unwrap().format, 56);
        assert_eq!(twin_desc_for(&make_desc(118, 0x6), fallback).unwrap().format, 41);
        assert_eq!(twin_desc_for(&make_desc(55, 0x6), native).unwrap().format, 56);
        assert_eq!(twin_desc_for(&make_desc(55, 0x6), fallback).unwrap().format, 56);
        assert_eq!(twin_desc_for(&make_desc(45, 0x6), native).unwrap().format, 41);
        assert_eq!(twin_desc_for(&make_desc(45, 0x6), fallback).unwrap().format, 41);
        assert!(twin_desc_for(&make_desc(118, 0x2), native).is_none());
        assert!(twin_desc_for(&make_desc(118, 0x2), fallback).is_none());

        let twin_f32 = dxgi_format_info(41).unwrap();
        assert_eq!(
            view_format(&twin_f32, 56, false, false),
            (crate::vk::ffi::VK_FORMAT_R32_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT),
        );
    }

    #[test]
    fn a_sampled_stencil_view_gives_the_stencil_where_the_title_reads_green() {
        let _isolation = isolate();
        use crate::d3d12x::backend::d3d12_swizzle_to_vk;
        let view = |dxgi, mapping| {
            let c = d3d12_swizzle_to_vk(stencil_in_green(dxgi, mapping));
            [c.r, c.g, c.b, c.a]
        };
        for dxgi in [22, 47, 120] {
            assert_eq!(view(dxgi, 0x1688), [1, 3, 5, 6], "format {dxgi}");
        }
        for dxgi in [60, 61, 62] {
            assert_eq!(view(dxgi, 0x1688), [3, 4, 5, 6], "format {dxgi}");
        }
        let parts = |mapping| view(120, mapping);
        assert_eq!(parts(0x1688), [1, 3, 5, 6]);
        assert_eq!(parts(0x1000 | 1 | (1 << 3) | (1 << 6) | (5 << 9)), [3, 3, 3, 2]);
        assert_eq!(parts(0x1000 | (4 << 3) | (4 << 6) | (5 << 9)), [1, 1, 1, 2]);
    }

    #[test]
    fn already_whole_retiled_level_is_preserved_when_source_pages_unmap() {
        let _isolation = isolate();
        let mut store = Store::default();
        let va = 0x9000_0000;
        let id = laid_out_texture(&mut store, va, 71, 1024, 4);
        let e = store.entries.get_mut(&id).unwrap();
        let (m0_at, m0_len) = e.source_span(0, 0).unwrap();

        e.mark(0, 0);
        let runs = e.take_dirty_with(false, |at, len| {
            assert_eq!((at, len), (m0_at, m0_len));
            SourceReach::Whole
        });
        assert_eq!(runs, vec![(0, 0, 1)]);

        e.mark(0, 0);
        let runs = e.take_dirty_with(false, |_, _| SourceReach::Unshown);
        assert!(runs.is_empty(), "whole-retiled level must not be overwritten with zeros on unmap");
        assert!(!e.reachable_dirty(), "skipped whole-retiled unshown level should clear dirty");

        e.mark(0, 0);
        let runs = e.take_dirty_with(false, |_, _| SourceReach::Partial);
        assert_eq!(runs, vec![(0, 0, 1)]);

        e.mark(0, 0);
        let runs = e.take_dirty_with(false, |_, _| SourceReach::Unshown);
        assert!(runs.is_empty());
        assert!(e.reachable_dirty(), "the parked level stays owed");
        let runs = e.take_dirty_with(false, |_, _| SourceReach::Partial);
        assert_eq!(runs, vec![(0, 0, 1)]);
    }

    #[test]
    fn husk_prunes_spatial_buckets_and_remake_restores_exact_semantics() {
        let _isolation = isolate();
        use std::sync::atomic::Ordering;
        let mut store = Store::default();
        let va = 0xc000_0000;
        let a = laid_out_texture(&mut store, va, 71, 1024, 6);
        let b = laid_out_texture(&mut store, va + 0x1000, 98, 512, 4);
        let desc_a = store.entries[&a].desc;
        let size_a = store.entries[&a].size;

        assert_eq!(store.overlapping(va, 0x2000), vec![a, b]);
        assert!(store.has_other_overlapping(b, va + 0x1000, 0x1000));

        assert_eq!(store.husk(a, 10), 0);
        assert!(store.entries[&a].husk);
        assert!(store.entries[&a].evicted.load(Ordering::Acquire));
        assert!(store.entries[&a].reachable_dirty());
        assert_eq!(store.find(va, &desc_a), Some(a));
        assert_eq!(store.overlapping(va, size_a), vec![b]);
        assert!(!store.has_other_overlapping(b, va + 0x1000, 0x1000));
        for bucket in buckets(va, size_a) {
            assert!(
                store.buckets.get(&bucket).is_none_or(|ids| !ids.contains(&a)),
                "evicted husk must be pruned from bucket {bucket}"
            );
        }

        let lone_va = 0xd000_0000;
        let lone = laid_out_texture(&mut store, lone_va, 71, 512, 4);
        let lone_bucket = lone_va >> BUCKET;
        assert!(store.buckets.contains_key(&lone_bucket));
        store.husk(lone, 11);
        assert!(
            !store.buckets.contains_key(&lone_bucket),
            "empty bucket Vec must be removed when its last entry becomes a husk"
        );

        store.entries.get_mut(&b).unwrap().clear_pending();
        let seq = liveness::next_seq();
        assert!(store.notify_mapped_spans(&[(va, 0x2000, seq), (lone_va, 0x1000, seq)]).is_empty());
        assert!(store.entries[&b].reachable_dirty());
        assert_eq!(store.entries[&a].rewritten_seq.load(Ordering::Relaxed), 0);
        assert_eq!(
            store.unmapped_hits(&[(va, 0x2000), (lone_va, 0x1000)], true),
            (BTreeSet::new(), BTreeSet::new())
        );

        let claim = Claim { call: "test remake", mip: 2 };
        store.entries.get_mut(&a).unwrap().set_first(4);
        let (found, _) = store.get_or_insert(va, &desc_a, 2, claim);
        assert_eq!(found, a);
        assert_eq!(store.entries[&a].first, 2);
        assert!(store.entries[&a].name(a));
        assert!(store.un_husk(a));
        assert!(!store.un_husk(a), "un_husk must be idempotent");
        assert!(!store.entries[&a].husk);
        assert_eq!(store.overlapping(va, 0x2000), vec![a, b]);
        assert!(store.has_other_overlapping(b, va + 0x1000, 0x1000));

        store.entries.get_mut(&a).unwrap().clear_pending();
        let seq2 = liveness::next_seq();
        store.notify_mapped_spans(&[(va, 64, seq2)]);
        assert!(store.entries[&a].reachable_dirty());
        assert_eq!(store.entries[&a].rewritten_seq.load(Ordering::Relaxed), seq2);

        let span_va = 0xe000_0000;
        let big = laid_out_texture(&mut store, span_va, 98, 2048, 4);
        store.entries.get_mut(&big).unwrap().size = 4 << 20;
        store.bucket_insert(big, span_va, 4 << 20);
        store.husk(big, 12);
        assert!(!store.buckets.contains_key(&(span_va >> BUCKET)));
        assert!(!store.buckets.contains_key(&((span_va >> BUCKET) + 1)));
        store.entries.get_mut(&big).unwrap().size = 64 << 10;
        assert!(store.un_husk(big));
        assert!(store.buckets.contains_key(&(span_va >> BUCKET)));
        assert!(!store.buckets.contains_key(&((span_va >> BUCKET) + 1)));

        store.retire(lone, &|| "test retire husk".into());
        store.retire(big, &|| "test retire remade".into());
        assert!(!store.entries.contains_key(&lone) && !store.at.contains_key(&lone_va));
        assert!(!store.entries.contains_key(&big) && !store.at.contains_key(&span_va));
        assert!(!store.buckets.contains_key(&(span_va >> BUCKET)));
        DIRTY.lock().unwrap().clear();
    }

    fn take_page_notices() -> Vec<u64> {
        std::mem::take(&mut *PENDING_RETILES.lock().unwrap_or_else(|e| e.into_inner()))
            .into_iter()
            .map(|(va, _, _)| va)
            .collect()
    }

    #[test]
    fn a_flush_during_a_copy_takes_none_of_its_page_notices_until_its_reveal() {
        let _g = isolate();
        take_page_notices();
        let ((), notices) = hold_notices(|| {
            pages_mapped_later(&[(0x7_0000_0000, 1), (0x7_0001_0000, 2)]);
            let before = FLUSHES_BEFORE_REVEAL[1].load(std::sync::atomic::Ordering::Relaxed);
            let taken = std::thread::spawn(|| {
                note_flush_before_reveal();
                take_page_notices()
            })
            .join()
            .unwrap();
            assert!(taken.is_empty(), "a flush before the reveal took {taken:#x?}");
            assert_eq!(FLUSHES_BEFORE_REVEAL[1].load(std::sync::atomic::Ordering::Relaxed) - before, 2);
        });
        assert!(take_page_notices().is_empty());
        notices.publish();
        assert_eq!(NOTICES_HELD_NOW.load(std::sync::atomic::Ordering::Relaxed), 0);
        assert_eq!(take_page_notices(), vec![0x7_0000_0000, 0x7_0001_0000]);
    }

    #[test]
    fn an_urgent_retile_waits_for_a_copys_reveal_and_for_an_image() {
        use pengvin_linux::mem::{self, Access, Owner, PAGE, Place};

        let _g = isolate();
        take_page_notices();
        let mut store = Store::default();
        let place = Place::Within { lowest: 0x8_0001_0000, highest: 1 << 36 };
        let base = mem::reserve(place, 2 * PAGE, PAGE, Owner::Title).unwrap();
        mem::commit(base, 2 * PAGE, Access::ReadWrite).unwrap();
        let id = laid_out_texture(&mut store, base as u64, 71, 64, 4);
        let e = store.entries.get_mut(&id).unwrap();
        e.mark(0, 0);
        assert!(take_urgent(id, e).is_none());
        let ctx = crate::vk::VkContext::global().unwrap();
        let desc = backend::VkBackend::native_image_desc(&e.desc).unwrap();
        let image = NativeImage::create(ctx, desc).unwrap();
        let (handle, image) = finish_native_image(&e.desc, Arc::new(image), false);
        e.native = Some(handle);
        e.vk_image = Some(image);
        let ((), notices) = hold_notices(|| {
            pages_mapped_later(&[(base as u64, 1)]);
            assert!(take_urgent(id, e).is_none());
        });
        drop(notices);
        let job = take_urgent(id, e).expect("the copy is visible");
        assert_eq!(job.runs, [(0, 0, 1)]);
        assert_eq!(take_page_notices(), [base as u64]);
        mem::release(base).unwrap();
    }

    #[test]
    fn a_reach_past_unheld_coarser_levels_retiles_them_in_the_same_job() {
        let _isolation = isolate();
        assert_eq!(with_uncovered_levels(&[(0, 0, 1)], 0..2, |_| true), vec![(0, 0, 1), (1, 0, 1)]);
        assert_eq!(
            with_uncovered_levels(&[(0, 0, 1), (3, 0, 1)], 0..5, |_| true),
            vec![(0, 0, 1), (1, 0, 1), (2, 0, 1), (3, 0, 1), (4, 0, 1)]
        );
        assert_eq!(with_uncovered_levels(&[(0, 0, 1), (1, 0, 1)], 0..2, |_| true), vec![(0, 0, 1), (1, 0, 1)]);
        assert_eq!(with_uncovered_levels(&[(2, 0, 1)], 2..2, |_| true), vec![(2, 0, 1)]);
    }
}

#[cfg(test)]
mod defer_finer_tests {
    use super::defer_finer::NotDeferred;
    use super::*;
    use std::sync::atomic::Ordering;

    fn desc(flags: u32) -> ResourceDesc {
        ResourceDesc {
            dimension: 3,
            alignment: 0,
            width: 1024,
            height: 1024,
            depth_or_array_size: 1,
            mip_levels: 4,
            format: 71,
            sample_count: 1,
            sample_quality: 0,
            layout: 1,
            flags,
        }
    }

    fn texture(va: u64, flags: u32, named: u32) -> TrackedTexture {
        let e = TrackedTexture::new(va, &desc(flags));
        e.clear_pending();
        e.named_from(named);
        e
    }

    fn take(
        e: &mut TrackedTexture,
        reach: SourceReach,
        floor: Result<u32, NotDeferred>,
    ) -> (Vec<(u32, u32, u32)>, bool) {
        let mut asked = false;
        let runs = e.take_dirty_with_defer(false, |_, _| reach, || {
            asked = true;
            floor
        });
        (runs, asked)
    }

    fn floor(e: &TrackedTexture) -> u32 {
        e.defer_floor.load(Ordering::Relaxed)
    }

    #[test]
    fn marks_of_a_level_no_slot_names_are_left_and_become_one_retile_once_it_is_named() {
        let mut e = texture(0x31_0000_0000, 0, 3);
        for _ in 0..3 {
            e.mark(0, 0);
            assert_eq!(take(&mut e, SourceReach::Whole, Ok(3)).0, []);
        }
        assert_eq!(floor(&e), 3);
        assert!(!e.reachable_dirty(), "nothing a take would retile");
        e.mark(0, 0);
        e.mark(1, 0);
        let (runs, asked) = take(&mut e, SourceReach::Whole, Err(NotDeferred::FloorUnknown));
        assert_eq!((runs, asked), (vec![], false));
        e.named_from(0);
        assert!(e.named_for_use(0, false), "levels left wait there: the caller queues it");
        assert_eq!(floor(&e), 0);
        assert!(e.reachable_dirty());
        assert_eq!(take(&mut e, SourceReach::Whole, Ok(0)).0, [(0, 0, 1), (1, 0, 1)]);
        assert!(!e.dirty_from(0));
    }

    #[test]
    fn a_level_an_older_slot_still_names_is_retiled_whatever_the_latest_view_starts_at() {
        let mut e = texture(0x32_0000_0000, 0, 3);
        for mip in 0..3 {
            e.mark(mip, 0);
        }
        let (runs, asked) = take(&mut e, SourceReach::Whole, Ok(1));
        assert_eq!((runs, asked), (vec![(1, 0, 1), (2, 0, 1)], true));
        assert_eq!(floor(&e), 1);
        assert!(e.lower_defer(0));
        assert_eq!(take(&mut e, SourceReach::Whole, Ok(0)).0, [(0, 0, 1)]);
        let mut e = texture(0x32_1000_0000, 0, 1);
        e.mark(0, 0);
        e.mark(2, 0);
        assert_eq!(take(&mut e, SourceReach::Whole, Ok(u32::MAX)).0, [(2, 0, 1)]);
        assert_eq!(floor(&e), 1);
    }

    #[test]
    fn a_view_from_a_level_left_queues_the_texture_before_its_slot_is_written() {
        let va = 0x37_0000_0000;
        let native = NativeImageHandle {
            image: Default::default(),
            format: Default::default(),
            width: 1024,
            height: 1024,
            depth: 1,
            mip_levels: 4,
            array_layers: 1,
            samples: 1,
            dimension: 3,
        };
        let id = {
            let mut e = texture(va, 0, 3);
            e.native = Some(native);
            e.owners = 1;
            e.mark(0, 0);
            assert_eq!(take(&mut e, SourceReach::Whole, Ok(3)).0, []);
            write_store().insert(e)
        };
        let claim = |mip| Claim { call: "a test's view", mip };
        let resource = Made { texture: None, address: va, desc: desc(0) };
        assert!(ensure_reaching(&resource, 3, claim(3), false).is_some());
        {
            let store = read_store();
            assert!(!store.entries[&id].queued() && floor(&store.entries[&id]) == 3);
        }
        assert!(ensure_reaching(&resource, 0, claim(0), false).is_some());
        let mut store = write_store();
        let e = store.entries.get_mut(&id).expect("the entry");
        assert!(e.queued(), "in the queue the next prologue takes");
        assert_eq!(floor(e), 0);
        assert_eq!(take(e, SourceReach::Whole, Ok(0)).0, [(0, 0, 1)]);
        store.entries.remove(&id);
    }
}
