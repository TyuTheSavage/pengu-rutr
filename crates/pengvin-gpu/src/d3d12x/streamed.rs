//! Lock order: `g_tex_mip_lock -> gate -> model handles -> model queue`; `gate -> views registry -> set 0 slots -> release_slots view shard -> slot map shard -> split-heap dirty blocks -> host registry`.
//! A blocking `level` read must hold no `Recorded`, lane submit lock or `clocks.prologue`.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};
use pengvin_probe::{Mutex, MutexGuard};

use pengvin_formats::texture::{Layout, Texture};

pub use crate::d3d12x::host_textures::Counts as HostCounts;
pub use crate::d3d12x::host_textures::readback::{Plain, PlainLayout, ReadError};
pub use crate::d3d12x::streamed_textures::handles::{HANDLE, is_handle};
pub use crate::d3d12x::streamed_textures::kept::{Content, Room, Stats as KeptStats};
pub use crate::d3d12x::streamed_textures::{
    Destination, Hold, Kind, Premise, Range, Unshown, UnshownWhy,
    STAGE_COUNT, STAGE_GATE_BUDGET, STAGE_GATE_DRAWING, STAGE_GATE_SPAN, STAGE_GATE_STAGING,
    STAGE_LANDED_DETILE, STAGE_OPQ_REC, STAGE_QUEUE, STAGE_REC_SUB, STAGE_RUN,
};

use crate::d3d12x::descriptors::DescriptorBackend;
use crate::d3d12x::descriptors::handle_views::HandleView;
use crate::d3d12x::descriptors::handle_views::card::Card;
use crate::d3d12x::descriptors::handle_views::native::NativeViews;
use crate::d3d12x::descriptors::handle_views::seam::HandleViews;
use crate::d3d12x::descriptors::slot;
use crate::d3d12x::host_textures::send::{Recorded, Sent, Shows};
use crate::d3d12x::host_textures::{HostTexture, HostTextures, Model, Shown, pieces, readback};
use crate::vk::ffi::VkCommandBuffer;
use crate::vk::image::{NativeImageDesc, dxgi_format_info};
use crate::vk::retile::GpuRetiler;

pub use pengvin_core::gpu::streamed::{Desc, Loaded, MipStream, Note, Reader};

mod homes;

static FRONT: OnceLock<Box<Front>> = OnceLock::new();

fn front() -> Option<&'static Front> {
    FRONT.get().map(Box::as_ref)
}

pub fn start() -> Result<&'static dyn MipStream, String> {
    if let Some(front) = front() {
        return Ok(front);
    }
    let backend = crate::d3d12x::backend::get().ok_or("no Vulkan backend")?;
    let ctx = backend.ctx;
    ctx.retiler().map_err(|why| why.to_string())?;
    let started = FRONT.get().is_some();
    let service = FRONT.get_or_init(|| {
        let hosts = HostTextures::after_submissions(ctx);
        let (card, share_shown) = match (&backend.descriptors, backend.descriptors.native()) {
            (_, Some(native)) => (Card::Native(Box::new(NativeViews::new(ctx, native))), false),
            (DescriptorBackend::Indexed(indexed), None) if indexed.numbered() => {
                (Card::Native(Box::new(NativeViews::numbered(ctx, indexed.clone()))), true)
            }
            (DescriptorBackend::Indexed(indexed), None) => (Card::Indexed(ctx, indexed.clone()), true),
            (DescriptorBackend::Native(_), None) => unreachable!("native descriptors make their own words"),
        };
        let front = Front::new(hosts, HandleViews::after_lists(card), maker());
        front.keep(kept_cap(), share_shown, card_room);
        Box::new(front)
    });
    if !started {
        homes::start(service);
    }
    let hosts = service.hosts.clone();
    let ahead = pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Io, "texture staging", 0, move || {
        crate::topology::pin_background_worker();
        hosts.stage_ahead();
    });
    if let Err(why) = ahead {
        tracing::warn!(%why, "streamed: no thread makes staging blocks ahead; each is made when it is first needed");
    }
    Ok(service.as_ref())
}

pub fn started() -> bool {
    FRONT.get().is_some()
}

pub(crate) fn retry_pins() {
    if let Some(front) = front() {
        front.retry_pins();
    }
}

pub(crate) fn footprint() -> Option<(crate::vk::texture_heap::Stats, u64)> {
    let front = front()?;
    Some((front.heap_stats(), front.model.read_bytes()))
}

pub(crate) fn trim_heap(heap: u32, urgent: bool) -> bool {
    front().is_some_and(|front| front.trim_heap(heap, urgent))
}

/// The texture override's pass over its tracked masks; whether any is left for later.
pub(crate) fn restage_overrides() -> bool {
    front().is_some_and(|front| front.restage_overrides())
}

type Unmade = (u64, u64, Arc<HostTexture>);

enum Task {
    Make(Unmade),
    Release(Box<[u64]>),
}

enum Maker {
    Here,
    Worker(std::sync::mpsc::Sender<Task>),
}

fn maker() -> Maker {
    let (send, taken) = std::sync::mpsc::channel::<Task>();
    let spawned = pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Io, "streamed textures", 0, move || {
        crate::topology::pin_background_worker();
        let mut unmade = std::collections::VecDeque::new();
        loop {
            let task = if unmade.is_empty() { taken.recv().ok() } else { taken.try_recv().ok() };
            match task {
                Some(Task::Make(one)) => unmade.push_back(one),
                Some(Task::Release(handles)) => {
                    if let Some(front) = front() {
                        front.let_go(&handles);
                    }
                }
                None => {
                    let Some((handle, change, texture)) = unmade.pop_front() else { break };
                    if let Some(front) = front() {
                        front.made(handle, change, &texture);
                    }
                }
            }
        }
    });
    match spawned {
        Ok(_) => Maker::Worker(send),
        Err(why) => {
            tracing::warn!(%why, "streamed: no textures' worker; a change that waits for no read has its image made by the thread that issues it");
            Maker::Here
        }
    }
}

fn kept_cap() -> u64 {
    crate::settings::settings()
        .kept_mb
        .map_or(u64::MAX, |mb| crate::d3d12x::streamed_textures::kept::cap_of(mb.get()))
}

static SHORT: AtomicU64 = AtomicU64::new(0);

pub fn short_of_card() -> u64 {
    SHORT.load(Relaxed)
}

struct Ram {
    spare: u64,
    short: u64,
}

fn ram() -> Ram {
    const EVERY: std::time::Duration = std::time::Duration::from_millis(500);
    const SLACK: usize = 1 << 30;
    static SAMPLE: Mutex<Option<(std::time::Instant, usize)>> = Mutex::new(None);
    let mut sample = locked(&SAMPLE);
    let free = match *sample {
        Some((at, free)) if at.elapsed() < EVERY => free,
        _ => {
            let free = pengvin_linux::mem::available();
            *sample = Some((std::time::Instant::now(), free));
            free
        }
    };
    let keep = pengvin_linux::mem::kept_free();
    Ram { spare: free.saturating_sub(keep) as u64, short: (keep - SLACK).saturating_sub(free) as u64 }
}

fn kept_bytes_of(
    bytes: u64,
    unwritten: bool,
    spilled: bool,
) -> Option<crate::d3d12x::streamed_textures::kept::Keep> {
    use crate::d3d12x::streamed_textures::kept::Keep;
    // A texture a submitted recording left something out of is never shown: not kept or given,
    // so its content is read again. A spilled texture sits in host RAM, not card blocks, so it
    // stays shareable while live and reusable while kept in its own byte-bounded host LRU
    // without charging card VRAM or counting toward card eviction.
    if bytes == 0 || unwritten {
        return None;
    }
    Some(if spilled {
        Keep::Spilled(bytes)
    } else {
        Keep::Card(bytes)
    })
}

fn kept_bytes(texture: &HostTexture) -> Option<crate::d3d12x::streamed_textures::kept::Keep> {
    kept_bytes_of(texture.bytes(), texture.unwritten(), texture.spilled())
}

fn kept_given(texture: &HostTexture) -> bool {
    matches!(texture.shown(), Shown::Submitted | Shown::Made) && !texture.unwritten()
}

fn card_room(hosts: &HostTextures) -> Option<Room> {
    let ctx = hosts.ctx();
    let room = ctx.measured_heap(homes::card_heap(ctx)?)?;
    let physical = crate::d3d12x::accounts::cached_budget_sample();
    let blocks = hosts.heap().stats();
    let unused = blocks.block_bytes.saturating_sub(blocks.used_bytes);
    let spilled = blocks.spilled_block_bytes.saturating_sub(blocks.spilled_used_bytes);
    let growth = room.lendable(physical);
    let roomy = growth >= crate::vk::texture_heap::BLOCK;
    let ram = ram();
    Some(Room {
        growth,
        card: room.reclaim(physical).max(crate::um::waiting()).saturating_sub(unused),
        spilled: if roomy { u64::MAX } else { physical.gtt_deficit().max(ram.short).saturating_sub(spilled) },
        spill_growth: if roomy { 0 } else { (ram.spare / 2).min(physical.gtt_ease()) },
        ease: room.reserve / 2,
    })
}

#[derive(Debug, PartialEq, Eq)]
enum ShapeError {
    Dimension(u32),
    Format(u32),
    Layout(String),
}

fn resource_desc(desc: &Desc) -> crate::resource::ResourceDesc {
    // SAFETY: 56 bytes of a description of integers into one.
    unsafe {
        desc.as_ptr()
            .cast::<crate::resource::ResourceDesc>()
            .read_unaligned()
    }
}

fn describe(desc: &Desc, shift: u32) -> Result<Shaped, ShapeError> {
    use crate::vk::ffi::VK_SAMPLE_COUNT_1_BIT;
    let mut d = resource_desc(desc);
    let (line, volume) = match d.dimension {
        2 => (true, false),
        3 => (false, false),
        4 => (false, true),
        other => return Err(ShapeError::Dimension(other)),
    };
    if d.sample_count > VK_SAMPLE_COUNT_1_BIT {
        return Err(ShapeError::Layout(format!(
            "{} samples: a streamed texture has one",
            d.sample_count
        )));
    }
    let dxgi = crate::vk::image::resource_format(d.format, d.flags);
    if dxgi_format_info(dxgi).is_none() {
        return Err(ShapeError::Format(d.format));
    }
    let width = u32::try_from(d.width)
        .ok()
        .filter(|&w| w > 0)
        .ok_or_else(|| ShapeError::Layout(format!("width {}", d.width)))?;
    let height = if line { 1 } else { d.height.max(1) };
    let pieces = u32::from(d.depth_or_array_size.max(1));
    let levels = u32::from(d.mip_levels);
    if levels == 0 {
        return Err(ShapeError::Layout("no level count".into()));
    }
    let mut full = if volume {
        NativeImageDesc::tex3d(dxgi, width, height, pieces, levels)
    } else if line {
        NativeImageDesc {
            image_type: crate::vk::ffi::VK_IMAGE_TYPE_1D,
            ..NativeImageDesc::tex2d_array(dxgi, width, 1, pieces, levels)
        }
    } else {
        NativeImageDesc::tex2d_array(dxgi, width, height, pieces, levels)
    };
    full.is_cube = !volume && !line && pieces >= 6 && width == height;
    let console = crate::resource::texture_layout(&d)
        .ok_or_else(|| ShapeError::Layout("the layout library gives none".into()))?;
    let layout = one_plane(&console)?;
    if layout.desc.mips != levels {
        return Err(ShapeError::Layout(format!(
            "{} levels in the console layout, {levels} in the description",
            layout.desc.mips
        )));
    }
    let layout = if shift == 0 {
        layout.clone()
    } else {
        if shift >= levels {
            return Err(ShapeError::Layout(format!("shifted by {shift}: past its {levels} levels")));
        }
        d.width = (d.width >> shift).max(1);
        d.height = (d.height >> shift).max(1);
        d.mip_levels -= shift as u16;
        let shifted = crate::resource::texture_layout(&d).ok_or_else(|| {
            ShapeError::Layout(format!("the layout library gives none shifted by {shift}"))
        })?;
        one_plane(&shifted)?.clone()
    };
    Ok(Shaped { full, layout, shift, kept: Retained::default() })
}

fn one_plane(console: &Texture) -> Result<&Arc<Layout>, ShapeError> {
    let [plane] = console.planes.as_slice() else {
        return Err(ShapeError::Layout(format!(
            "{} planes: a host texture has one",
            console.planes.len()
        )));
    };
    Ok(&plane.layout)
}

fn range_shape(range: &Range) -> Result<Shaped, ShapeError> {
    // A whole range's levels from `first` are a prefix of the full layout (smallest levels first per slice),
    // but where the title views the range shifted, its bytes are the shifted description's image.
    let shift = if range.kind == Kind::Whole && range.shifted { range.first } else { 0 };
    describe(&range.desc, shift)
}

pub fn destination(at: usize, len: usize) -> Destination {
    front().map_or(Destination::Title, |f| f.model.destination(at, len))
}

/// Fold one measured latency segment (nanoseconds) into the stage counters printed
/// in the streamed stats line. No-op before the front exists.
pub fn stage_fold(stage: u8, ns: u64) {
    if let Some(f) = front() {
        f.model.stage_fold(stage, ns);
    }
}

pub fn landed(into: Destination, ok: bool) {
    match front() {
        Some(f) => f.landed(into, ok),
        None => debug_assert!(!matches!(into, Destination::Buffer(_))),
    }
}

pub(crate) fn publish_view(view: &HandleView, at: u64) -> Option<[u32; 8]> {
    front()?.publish_view(view, at)
}

/// What a resource object asked at a handle is (device method 0x428, `resource::create_at_address`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AtHandle {
    Mip,
    /// A live loaded handle: the title promotes a loaded texture it placed with no object (`tex_ensure_d3d_resource_at_address` 0x56F7FC0); the object is the Store path's at `memory`.
    Loaded { memory: u64 },
    Refused,
    Dead,
}

pub(crate) fn at_handle(handle: u64) -> AtHandle {
    front().map_or(AtHandle::Dead, |f| f.at_handle(handle))
}

pub(crate) fn queued() -> bool {
    front().is_some_and(|f| f.queued())
}

pub(crate) fn record(retiler: &GpuRetiler, cmd: VkCommandBuffer) -> Recorded<'static> {
    front()
        .expect("streamed::record before streamed::start")
        .record(retiler, cmd)
}

pub(crate) fn submitted(recorded: Recorded<'_>) -> (Sent, Shows) {
    front()
        .expect("streamed::submitted before streamed::start")
        .submitted(recorded)
}

pub(crate) fn make_first_shows(recorded: &mut Recorded<'_>, pending: bool) {
    front()
        .expect("streamed::make_first_shows before streamed::start")
        .make_first_shows(recorded, pending)
}

pub(crate) fn make_shows(shows: Shows, pending: bool) {
    front()
        .expect("streamed::make_shows before streamed::start")
        .make_shows(shows, pending)
}

pub const REFUSALS: [&str; 6] = [
    "not_shown",
    "unsent",
    "not_held",
    "no_slice",
    "format",
    "card",
];

fn refusal(e: &ReadError) -> usize {
    match e {
        ReadError::NotShown { .. } => 0,
        ReadError::Unsent { .. } => 1,
        ReadError::NotHeld { .. } => 2,
        ReadError::NoSlice { .. } => 3,
        ReadError::Format { .. } => 4,
        ReadError::Card(_) => 5,
    }
}

pub const NO_TEXTURE: [&str; 2] = ["shape", "card"];

pub const VIEWS_REFUSED: [&str; 5] = ["shape", "buffer", "storage", "samples", "levels"];

pub const STUCK: [&str; 10] = [
    "dead",
    "no_texture",
    "not_issued",
    "reads",
    "no_change",
    "queued",
    "recorded",
    "submitted",
    "made",
    "left_out",
];

pub const STUCK_AFTER: std::time::Duration = std::time::Duration::from_secs(5);

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub handed_out: [u64; 3],
    pub no_texture: [u64; 2],
    pub no_shape: Vec<(String, u64)>,
    pub released: u64,
    pub reads_asked: u64,
    pub issued: u64,
    pub set_levels: u64,
    pub mip_at_reader: [u64; 7],
    pub stale_at_reader: [u64; 7],
    pub level_measures: [u64; 7],
    pub not_for_reader: [u64; 7],
    pub reads: u64,
    pub reads_flushed: u64,
    pub not_yet: u64,
    pub refused: [u64; 6],
    pub tracked_loaded_on_store: u64,
    pub loaded_no_shape_on_store: u64,
    pub mip_no_shape: u64,
    pub formats_121_124: u64,
    pub objects_at_mip: u64,
    pub objects_at_loaded: u64,
    pub exhausted: u64,
    pub clamped: u64,
    pub shows: u64,
    pub repointed: u64,
    pub repointed_pending: Option<u64>,
    pub stale_shows: u64,
    pub late_shows: u64,
    pub stale_views: u64,
    pub placeholders: u64,
    pub keys_max: usize,
    pub keys_sum: usize,
    pub unshown_handles: usize,
    pub unshown_views: usize,
    pub released_unshown: u64,
    pub released_unshown_why: [u64; 7],
    pub released_unshown_life: [u64; 3],
    pub arm: Vec<(&'static str, u64)>,
    pub premises: [u64; 7],
    pub buffered: u64,
    pub freed_refused: u64,
    pub past_graves: u64,
    pub kept: Option<KeptStats>,
    pub hosts: HostCounts,
    pub heap_blocks: u64,
    pub heap_bytes: u64,
    pub heap_used_bytes: u64,
    pub heap_empty_bytes: u64,
    pub heap_reclaimable_bytes: u64,
    pub heap_trimmed_bytes: u64,
    pub heap_own_bytes: u64,
    pub heap_spilled_blocks: u64,
    pub heap_spilled_bytes: u64,
    pub heap_spilled_used_bytes: u64,
    pub heap_spilled_empty_bytes: u64,
    pub heap_spilled_trimmed_bytes: u64,
    pub heap_spilled_own_bytes: u64,
    pub staging: crate::d3d12x::host_textures::StagingStats,
    pub read_bytes: u64,
    pub grave_bytes: u64,
    pub read_blocks: crate::d3d12x::streamed_textures::spare::Counts,
    pub prefix_bytes: u64,
    pub level0_bytes: u64,
    pub loaded_title_bytes: u64,
    pub partial_shows: u64,
    pub views_unmade: u64,
    pub views_null: u64,
    pub views_refused: [u64; 5],
    pub waiting: u64,
    pub stages: [(u64, u64); crate::d3d12x::streamed_textures::STAGE_COUNT],
    pub ops_len: usize,
    pub view_wait_ns: u64,
    pub view_wait_n: u64,
    pub view_wait_max_ns: u64,
    pub stuck: [u64; 10],
}

impl Stats {
    pub fn line(&self) -> String {
        let mut s = String::from("stats: streamed");
        let mut put = |name: &str, value: &dyn std::fmt::Display| {
            let _ = write!(s, " {name}={value}");
        };
        for (i, name) in ["whole", "in_place", "loaded"].iter().enumerate() {
            put(name, &self.handed_out[i]);
        }
        for (i, why) in NO_TEXTURE.iter().enumerate() {
            put(&format!("no_texture_{why}"), &self.no_texture[i]);
        }
        let no_shape: Vec<String> = self.no_shape.iter().map(|(k, n)| format!("{k}:{n}")).collect();
        put("no_shape", &if no_shape.is_empty() { "none".to_string() } else { no_shape.join(",") });
        put("released", &self.released);
        put("reads_asked", &self.reads_asked);
        put("issued", &self.issued);
        put("set_levels", &self.set_levels);
        for (i, r) in Reader::ALL.iter().enumerate() {
            put(&format!("mip_at_{}", r.name()), &self.mip_at_reader[i]);
        }
        for (i, r) in Reader::ALL.iter().enumerate() {
            put(&format!("stale_at_{}", r.name()), &self.stale_at_reader[i]);
        }
        for (i, r) in Reader::ALL.iter().enumerate() {
            put(
                &format!("level_measures_{}", r.name()),
                &self.level_measures[i],
            );
        }
        for (i, r) in Reader::ALL.iter().enumerate() {
            put(&format!("not_for_{}", r.name()), &self.not_for_reader[i]);
        }
        put("reads", &self.reads);
        put("flushed", &self.reads_flushed);
        put("not_yet", &self.not_yet);
        for (i, why) in REFUSALS.iter().enumerate() {
            put(&format!("refused_{why}"), &self.refused[i]);
        }
        put("tracked_loaded_on_store", &self.tracked_loaded_on_store);
        put("loaded_no_shape_on_store", &self.loaded_no_shape_on_store);
        put("mip_no_shape", &self.mip_no_shape);
        put("objects_at_mip", &self.objects_at_mip);
        put("objects_at_loaded", &self.objects_at_loaded);
        put("exhausted", &self.exhausted);
        put("formats_121_124", &self.formats_121_124);
        put("clamped", &self.clamped);
        put("shows", &self.shows);
        put("repointed", &self.repointed);
        match self.repointed_pending {
            Some(n) => put("repointed_pending", &n),
            None => put("repointed_pending", &"unmeasured"),
        }
        put("stale_shows", &self.stale_shows);
        put("late_shows", &self.late_shows);
        put("stale_views", &self.stale_views);
        put("placeholders", &self.placeholders);
        put("keys_max", &self.keys_max);
        put("keys_sum", &self.keys_sum);
        put("unshown_handles", &self.unshown_handles);
        put("unshown_views", &self.unshown_views);
        put("released_unshown", &self.released_unshown);
        for (i, u) in UnshownWhy::ALL.iter().enumerate() {
            put(&format!("released_unshown_{}", u.name()), &self.released_unshown_why[i]);
        }
        for (i, life) in ["under_1s", "under_10s", "longer"].iter().enumerate() {
            put(&format!("released_unshown_{life}"), &self.released_unshown_life[i]);
        }
        for (name, n) in &self.arm {
            put(name, n);
        }
        for (i, p) in Premise::ALL.iter().enumerate() {
            put(
                &format!("premise_{}", p.name().replace(' ', "_")),
                &self.premises[i],
            );
        }
        put("buffered", &self.buffered);
        put("freed_refused", &self.freed_refused);
        put("past_graves", &self.past_graves);
        match &self.kept {
            None => put("kept", &"off"),
            Some(k) => {
                put("kept", &k.kept);
                put("kept_mb", &(k.kept_bytes >> 20));
                put("kept_spilled", &k.kept_spilled);
                put("kept_spilled_mb", &(k.kept_spilled_bytes >> 20));
                put("kept_limit_mb", &(k.limit >> 20));
                match k.worth {
                    u64::MAX => put("kept_worth_mb", &"learning"),
                    worth => put("kept_worth_mb", &(worth >> 20)),
                }
                put("kept_from_kept", &k.from_kept);
                put("kept_from_kept_spilled", &k.from_kept_spilled);
                put("kept_from_shown", &k.from_shown);
                put("kept_not_found", &k.not_found);
                put("kept_shown_not_shared", &k.shown_not_shared);
                put("kept_other_desc", &k.other_desc);
                put("kept_unwritten", &k.unwritten);
                put("kept_unsubmitted", &k.unsubmitted);
                put("kept_entered", &k.entered);
                put("kept_superseded", &k.superseded);
                put("kept_not_indexed", &k.not_indexed);
                put("kept_kept", &k.kept_entered);
                put("kept_dropped", &k.dropped);
                put("kept_dropped_mb", &(k.dropped_bytes >> 20));
                put("kept_no_budget", &k.no_budget);
            }
        }
        let h = &self.hosts;
        put("textures", &(h.made - h.destroyed));
        let mb = |bytes: u64| bytes >> 20;
        put("textures_mb", &mb(h.texture_bytes));
        put("retiring_mb", &mb(h.retiring_bytes));
        put("heap_blocks", &self.heap_blocks);
        put("heap_mb", &mb(self.heap_bytes));
        put("heap_used_mb", &mb(self.heap_used_bytes));
        put("heap_empty_mb", &mb(self.heap_empty_bytes));
        put("heap_reclaimable_mb", &mb(self.heap_reclaimable_bytes));
        put("heap_trimmed_mb", &mb(self.heap_trimmed_bytes));
        put("heap_own_mb", &mb(self.heap_own_bytes));
        put("heap_spilled_blocks", &self.heap_spilled_blocks);
        put("heap_spilled_mb", &mb(self.heap_spilled_bytes));
        put("heap_spilled_used_mb", &mb(self.heap_spilled_used_bytes));
        put("heap_spilled_empty_mb", &mb(self.heap_spilled_empty_bytes));
        put("heap_spilled_trimmed_mb", &mb(self.heap_spilled_trimmed_bytes));
        put("heap_spilled_own_mb", &mb(self.heap_spilled_own_bytes));
        put("staged_mb", &mb(h.staged_live_bytes));
        put("staging_blocks", &self.staging.blocks);
        put("staging_mb", &mb(self.staging.block_bytes));
        put("staging_used_mb", &mb(self.staging.used_bytes));
        put("staging_own", &self.staging.own);
        put("staging_own_mb", &mb(self.staging.own_bytes));
        put("staging_allocs", &self.staging.allocs);
        put("staging_frees", &self.staging.frees);
        put("read_mb", &mb(self.read_bytes));
        put("graves_mb", &mb(self.grave_bytes));
        put("read_blocks_made", &self.read_blocks.made);
        put("read_blocks_taken", &self.read_blocks.taken);
        put("read_blocks_freed", &self.read_blocks.freed);
        put("read_blocks_kept_mb", &mb(self.read_blocks.kept_bytes));
        put("prefix_mb", &mb(self.prefix_bytes));
        put("level0_mb", &mb(self.level0_bytes));
        put("loaded_title_mb", &mb(self.loaded_title_bytes));
        put("staged_live", &h.staged_live);
        put("unstaged", &h.unstaged);
        put("uploads", &h.uploads);
        put("copies", &h.copies);
        put("not_recorded", &h.not_recorded);
        put("unshown", &h.unshown);
        put("read_waits", &h.read_waits);
        put("partial_shows", &self.partial_shows);
        put("views_unmade", &self.views_unmade);
        put("views_null", &self.views_null);
        for (i, why) in VIEWS_REFUSED.iter().enumerate() {
            put(&format!("view_refused_{why}"), &self.views_refused[i]);
        }
        put("waiting", &self.waiting);
        put("view_wait_ms", &(self.view_wait_ns / 1_000_000));
        put("view_wait_n", &self.view_wait_n);
        put("view_wait_max_ms", &(self.view_wait_max_ns / 1_000_000));
        put("ops_len", &self.ops_len);
        put("stages", &self.stages.iter().enumerate().map(|(i, (n, s))| format!("{i}:{}ms/{n}", s / 1_000_000)).collect::<Vec<_>>().join(","));
        put("stuck", &self.stuck.iter().sum::<u64>());
        for (i, why) in STUCK.iter().enumerate() {
            put(&format!("stuck_{why}"), &self.stuck[i]);
        }
        s
    }
}

pub fn stats() -> Stats {
    front().map_or_else(Stats::default, |f| f.stats())
}

pub(crate) fn window_line() -> Option<String> {
    started().then(|| stats().line())
}

fn locked<X>(lock: &Mutex<X>) -> MutexGuard<'_, X> {
    lock.lock().unwrap_or_else(|e| e.into_inner())
}

struct LoadedMemory {
    at: u64,
    len: u64,
    ramp: Option<Arc<[u8]>>,
}

impl LoadedMemory {
    fn uncount(&self, counts: &Counts) {
        counts.loaded_title_bytes.fetch_sub(self.len, Relaxed);
        if let Some(bytes) = &self.ramp {
            counts.level0_bytes.fetch_sub(bytes.len() as u64, Relaxed);
        }
    }
}

#[derive(Default)]
struct Retained {
    prefix: Option<Arc<[u8]>>,
    memory: Option<LoadedMemory>,
    level0: Option<Arc<Plain>>,
    tracked: bool,
}

pub(crate) struct Shaped {
    kept: Retained,
    full: NativeImageDesc,
    layout: Arc<Layout>,
    shift: u32,
}

#[derive(Default)]
struct Counts {
    handed_out: [AtomicU64; 3],
    no_texture: [AtomicU64; 2],
    released_unshown_why: [AtomicU64; 7],
    released_unshown_life: [AtomicU64; 3],
    no_shape: Mutex<std::collections::HashMap<(char, u32), u64>>,
    released: AtomicU64,
    reads_asked: AtomicU64,
    issued: AtomicU64,
    set_levels: AtomicU64,
    mip_at_reader: [AtomicU64; 7],
    stale_at_reader: [AtomicU64; 7],
    level_measures: [AtomicU64; 7],
    not_for_reader: [AtomicU64; 7],
    reads: AtomicU64,
    reads_flushed: AtomicU64,
    not_yet: AtomicU64,
    refused: [AtomicU64; 6],
    tracked_loaded_on_store: AtomicU64,
    loaded_no_shape_on_store: AtomicU64,
    mip_no_shape: AtomicU64,
    formats_121_124: AtomicU64,
    objects_at_mip: AtomicU64,
    objects_at_loaded: AtomicU64,
    exhausted: AtomicU64,
    views_null: AtomicU64,
    prefix_bytes: AtomicU64,
    level0_bytes: AtomicU64,
    loaded_title_bytes: AtomicU64,
}

impl Counts {
    fn note(&self, what: Note) {
        let of = |r: Reader| Reader::ALL.iter().position(|&x| x == r).unwrap_or(0);
        let at = match what {
            Note::MipAtReader(r) => &self.mip_at_reader[of(r)],
            Note::StaleAtReader(r) => &self.stale_at_reader[of(r)],
            Note::LevelMeasures { reader } => &self.level_measures[of(reader)],
            Note::NotForReader(r) => &self.not_for_reader[of(r)],
            Note::TrackedLoadedOnStore => &self.tracked_loaded_on_store,
            Note::LoadedNoShapeOnStore => &self.loaded_no_shape_on_store,
            Note::Format121To124 { .. } => &self.formats_121_124,
            Note::ObjectAtMip => &self.objects_at_mip,
        };
        at.fetch_add(1, Relaxed);
    }
}

fn add(at: &AtomicU64) {
    at.fetch_add(1, Relaxed);
}

fn load<const N: usize>(at: &[AtomicU64; N]) -> [u64; N] {
    std::array::from_fn(|i| at[i].load(Relaxed))
}

pub(crate) struct Front {
    model: Model,
    hosts: Arc<HostTextures>,
    views: HandleViews,
    gate: Mutex<()>,
    counts: Counts,
    #[cfg(test)]
    submit: Option<fn(&Self)>,
    maker: Maker,
    crowding: AtomicU32,
    kept: OnceLock<fn(&HostTextures) -> Option<Room>>,
    overrides: crate::d3d12x::texture_override::Tracker,
}

impl Front {
    fn new(hosts: Arc<HostTextures>, views: HandleViews, maker: Maker) -> Self {
        Self {
            model: Model::default(),
            hosts,
            views,
            gate: Mutex::new(()),
            counts: Counts::default(),
            #[cfg(test)]
            submit: None,
            maker,
            crowding: AtomicU32::new(1f32.to_bits()),
            kept: OnceLock::new(),
            overrides: Default::default(),
        }
    }

    pub(crate) fn keep(
        &self,
        cap: u64,
        share_shown: bool,
        room: fn(&HostTextures) -> Option<Room>,
    ) {
        if cap == 0 || self.kept.set(room).is_err() {
            return;
        }
        self.model.keep_textures(cap, kept_bytes, kept_given, share_shown);
        let most_mb = (cap != u64::MAX).then_some(cap >> 20);
        tracing::info!(?most_mb, share_shown, "streamed: kept textures on");
    }

    fn texture(&self, range: &Range, first: u32) -> (Option<Arc<HostTexture>>, Option<Shaped>) {
        let rs = match range_shape(range) {
            Ok(rs) => rs,
            Err(why) => {
                add(&self.counts.no_texture[0]);
                let key = match &why {
                    ShapeError::Dimension(d) => ('D', *d),
                    ShapeError::Format(f) => ('F', *f),
                    ShapeError::Layout(_) => ('L', 0),
                };
                let first = {
                    let mut by = locked(&self.counts.no_shape);
                    let n = by.entry(key).or_default();
                    *n += 1;
                    *n == 1
                };
                if first || key.0 == 'L' && locked(&self.counts.no_shape)[&key] <= 8 {
                    tracing::info!(
                        ?why,
                        kind = ?range.kind,
                        texinfo = range.texinfo,
                        desc = ?range.desc,
                        "streamed: a description with no shape (first of its kind)"
                    );
                }
                if let ShapeError::Format(dxgi @ 121..=124) = why {
                    self.counts.note(Note::Format121To124 { dxgi });
                }
                let texinfo = range.texinfo;
                tracing::debug!(?why, texinfo, "streamed: a description with no shape");
                return (None, None);
            }
        };
        (self.create_texture(&rs, first), Some(rs))
    }

    fn create_texture(&self, shaped: &Shaped, first: u32) -> Option<Arc<HostTexture>> {
        match self.hosts.create(&shaped.full, first) {
            Ok(t) => Some(t),
            Err(why) => {
                add(&self.counts.no_texture[1]);
                tracing::debug!(%why, "streamed: the card refused a texture");
                None
            }
        }
    }

    fn handed(&self, kind: Kind) {
        let i = match kind {
            Kind::Whole => 0,
            Kind::InPlace => 1,
            Kind::Loaded => 2,
        };
        add(&self.counts.handed_out[i]);
    }

    fn exhausted(&self) {
        add(&self.counts.exhausted);
    }

    fn mip_no_shape(&self) {
        add(&self.counts.mip_no_shape);
    }

    fn attach(&self, handle: u64, shaped: Shaped) {
        let data = Box::new(shaped);
        self.model.data(handle, |_, slot| *slot = Some(data));
    }

    fn details<R>(&self, handle: u64, read: impl FnOnce(&Shaped) -> R) -> Option<R> {
        self.model.data(handle, |_, slot| slot.as_deref().map(read)).flatten()
    }

    fn mip(&self, range: &Range, name: Option<u64>) -> u64 {
        if range.kind == Kind::Loaded {
            return self.model.hand_out(range, None);
        }
        let (texture, shaped) = self.texture(range, range.first);
        if shaped.is_none() {
            self.mip_no_shape();
        }
        let handle = self.model.hand_out(range, texture);
        if handle == HANDLE {
            self.exhausted();
        } else {
            self.views.open(handle);
            if let Some(mut shaped) = shaped {
                if let Some(name) = name {
                    shaped.kept.tracked = self.overrides.track(handle, name, &shaped.layout, shaped.shift, shaped.full.dxgi_format).is_ok();
                }
                self.attach(handle, shaped);
            }
            self.handed(range.kind);
        }
        handle
    }

    /// A new texture for what `handle` shows, from the cached original bytes recoloured: staged,
    /// then shown by the model's Upload and Shows. No read back, no wait; the texture shown is
    /// never written.
    fn restage_override(&self, handle: u64, now: std::time::Instant) -> bool {
        let Some((first, _)) = self.model.shown(handle) else {
            return false;
        };
        let Some(full) = self.details(handle, |s| s.full) else {
            return false;
        };
        let Some(restage) = self.overrides.build(handle, first) else {
            return false;
        };
        let Some(pieces) = restage.pieces(first) else {
            return false;
        };
        if restage.shift.checked_add(restage.layout.desc.mips) != Some(full.mip_levels.max(1)) {
            return false;
        }
        let texture = match self.hosts.create(&full, first) {
            Ok(texture) => texture,
            Err(why) => {
                tracing::debug!(%why, "texture override: the card refused a texture");
                return false;
            }
        };
        if texture.image().is_none() {
            return false;
        }
        let Some(staged) =
            self.hosts.stage_bytes(&restage.bytes, &restage.layout, restage.shift, &pieces)
        else {
            return false;
        };
        texture.make_retile_views(&staged);
        self.views.make_ready(handle, first, &texture);
        let done = {
            let _gate = locked(&self.gate);
            self.model.restage(handle, first, texture, staged)
        };
        if done {
            self.overrides.applied(handle, restage.generation, now);
        }
        done
    }

    fn read(&self, read: Result<Plain, ReadError>) -> Result<Plain, ReadError> {
        match &read {
            Ok(_) => add(&self.counts.reads),
            Err(e) => add(&self.counts.refused[refusal(e)]),
        }
        read
    }

    fn send_now(&self) {
        #[cfg(test)]
        if let Some(submit) = self.submit {
            return submit(self);
        }
        debug_assert!(front().is_some_and(|f| std::ptr::addr_eq(f, self)));
        if let Err(res) = crate::d3d12x::sync::send_streamed_now() {
            tracing::warn!(res, "streamed: the ops' own prologue was not sent");
        }
    }

    fn loaded_ramp(&self, handle: u64) -> Option<Plain> {
        let (source, tiled) = self.details(handle, |s| {
            Some((s.kept.memory.as_ref()?.ramp.clone()?, s.layout.clone()))
        })??;
        let (_, texture) = self.model.shown(handle)?;
        if texture.left_out() || !matches!(texture.shown(), Shown::Submitted | Shown::Made) {
            return None;
        }
        let image = texture.image()?;
        let layout = readback::plain(
            &image.desc,
            &image.format_info,
            image.effective_usage,
            texture.first(),
            0,
            0,
        )
        .ok()?;
        let mut bytes = vec![0; layout.size as usize];
        tiled
            .detile(
                &source,
                0,
                0,
                &mut bytes,
                layout.row_pitch as usize,
                layout.slice_pitch as usize,
            )
            .ok()?;
        Some(Plain { layout, bytes })
    }

    /// Takes the views' registry, lets it go, then the model: never both locks at once.
    fn stuck(&self, longer: std::time::Duration) -> (u64, [u64; 10]) {
        let (waiting, stuck) = self.views.waiting(crate::clock::Instant::now(), longer);
        let mut by = [0u64; 10];
        for why in self.model.unshown(&stuck) {
            let i = match why {
                Unshown::Dead => 0,
                Unshown::NoTexture => 1,
                Unshown::NotIssued => 2,
                Unshown::Reads => 3,
                Unshown::NoChange => 4,
                Unshown::Shown(t) if t.left_out() => 9,
                Unshown::Shown(t) => match t.shown() {
                    Shown::No => 5,
                    Shown::Recorded => 6,
                    Shown::Submitted => 7,
                    Shown::Made => 8,
                },
            };
            by[i] += 1;
        }
        (waiting, by)
    }

    pub(crate) fn stats_stuck_after(&self, longer: std::time::Duration) -> Stats {
        let c = &self.counts;
        let v = self.views.counts();
        let (keys_max, keys_sum) = self.views.keys();
        let heap = self.hosts.heap().stats();
        let (waiting, stuck) = self.stuck(longer);
        let (unshown_handles, unshown_views) = self.views.unshown();
        Stats {
            handed_out: load(&c.handed_out),
            no_texture: {
                let [shape, card] = load(&c.no_texture);
                [shape, card + self.hosts.counts().refused]
            },
            no_shape: {
                let mut by: Vec<(String, u64)> = locked(&c.no_shape)
                    .iter()
                    .map(|(&(k, v), &n)| (if k == 'L' { "L".into() } else { format!("{k}{v}") }, n))
                    .collect();
                by.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
                by.truncate(12);
                by
            },
            released: c.released.load(Relaxed),
            reads_asked: c.reads_asked.load(Relaxed),
            issued: c.issued.load(Relaxed),
            set_levels: c.set_levels.load(Relaxed),
            mip_at_reader: load(&c.mip_at_reader),
            stale_at_reader: load(&c.stale_at_reader),
            level_measures: load(&c.level_measures),
            not_for_reader: load(&c.not_for_reader),
            reads: c.reads.load(Relaxed),
            reads_flushed: c.reads_flushed.load(Relaxed),
            not_yet: c.not_yet.load(Relaxed),
            refused: load(&c.refused),
            tracked_loaded_on_store: c.tracked_loaded_on_store.load(Relaxed),
            loaded_no_shape_on_store: c.loaded_no_shape_on_store.load(Relaxed),
            mip_no_shape: c.mip_no_shape.load(Relaxed),
            objects_at_mip: c.objects_at_mip.load(Relaxed),
            objects_at_loaded: c.objects_at_loaded.load(Relaxed),
            exhausted: c.exhausted.load(Relaxed),
            formats_121_124: c.formats_121_124.load(Relaxed),
            clamped: v.clamped,
            shows: v.shows,
            repointed: v.repointed,
            repointed_pending: Some(v.repointed_pending),
            stale_shows: v.stale_shows,
            late_shows: v.late_shows,
            stale_views: v.stale_views,
            placeholders: v.placeholders,
            keys_max,
            keys_sum,
            unshown_handles,
            unshown_views,
            released_unshown: v.released_unshown,
            released_unshown_why: load(&c.released_unshown_why),
            released_unshown_life: load(&c.released_unshown_life),
            arm: self.views.arm_counts(),
            premises: self.model.premises(),
            buffered: self.model.buffered(),
            freed_refused: self.model.freed_refused(),
            past_graves: self.model.past_graves(),
            kept: self.model.kept_stats(),
            hosts: self.hosts.counts(),
            heap_blocks: heap.blocks,
            heap_bytes: heap.block_bytes,
            heap_used_bytes: heap.used_bytes,
            heap_empty_bytes: heap.empty_bytes,
            heap_reclaimable_bytes: heap.reclaimable_bytes,
            heap_trimmed_bytes: heap.trimmed_bytes,
            heap_own_bytes: heap.own_bytes,
            heap_spilled_blocks: heap.spilled_blocks,
            heap_spilled_bytes: heap.spilled_block_bytes,
            heap_spilled_used_bytes: heap.spilled_used_bytes,
            heap_spilled_empty_bytes: heap.spilled_empty_bytes,
            heap_spilled_trimmed_bytes: heap.spilled_trimmed_bytes,
            heap_spilled_own_bytes: heap.spilled_own_bytes,
            staging: self.hosts.staging(),
            read_bytes: self.model.read_bytes(),
            grave_bytes: self.model.grave_bytes(),
            read_blocks: crate::d3d12x::streamed_textures::spare::counts(),
            prefix_bytes: c.prefix_bytes.load(Relaxed),
            level0_bytes: c.level0_bytes.load(Relaxed),
            loaded_title_bytes: c.loaded_title_bytes.load(Relaxed),
            partial_shows: self.model.partial_shows(),
            views_unmade: v.unmade,
            views_null: c.views_null.load(Relaxed),
            views_refused: crate::d3d12x::views::placed_refused(),
            waiting,
            stages: self.model.stage_stats(),
            ops_len: self.model.ops_len(),
            view_wait_ns: v.view_wait_ns,
            view_wait_n: v.view_wait_n,
            view_wait_max_ns: v.view_wait_max_ns,
            stuck,
        }
    }
}

impl MipStream for Front {
    fn hand_out(&self, range: &Range, content: Content) -> u64 {
        // A texture the override recolours (a fur mask, an eye in scope) is never shared through
        // the kept store: its bytes are read, cached and recoloured per handle.
        if range.kind != Kind::Loaded
            && content.name_hash != 0
            && crate::d3d12x::texture_override::enabled()
            && crate::d3d12x::texture_override::tracks_name(content.name_hash)
        {
            return self.mip(range, Some(content.name_hash));
        }
        // A name hash of 0 names nothing: treated as unnamed so nameless textures never share an entry.
        if range.kind == Kind::Loaded || self.kept.get().is_none() || content.name_hash == 0 {
            return self.mip(range, None);
        }
        if let Some(handle) = self.model.hand_out_kept(range, content) {
            self.views.open(handle);
            if let Ok(rs) = range_shape(range) {
                self.attach(handle, rs);
            }
            self.handed(range.kind);
            return handle;
        }
        let handle = self.mip(range, None);
        if handle != HANDLE {
            self.model.named(handle, content);
        }
        handle
    }

    fn hand_out_loaded(&self, loaded: Loaded<'_>) -> Option<u64> {
        let mut shaped = describe(&loaded.desc, 0).ok()?;
        let Some(texture) = self.create_texture(&shaped, 0).filter(|t| t.image().is_some()) else {
            return Some(HANDLE);
        };
        let bytes = (loaded.bytes)();
        let len = bytes.len() as u64;
        let range = Range {
            kind: Kind::Loaded,
            texinfo: loaded.texture,
            class: 0,
            desc: loaded.desc,
            first: 0,
            size: len,
            levels: shaped.full.mip_levels,
            slices: shaped.full.array_layers,
            shifted: false,
        };
        let mut staged = None;
        let mut ramp = None;
        let held = pieces::held(&shaped.layout, 0, (0, range.levels), 0, len);
        if held.misplaced {
            let at = loaded.texture;
            self.model.premise(Premise::Place, || {
                format!(
                    "loaded texture {at:#x}: {len:#x} bytes hold some of its levels in part \
                     or none whole: those are not uploaded"
                )
            });
        }
        if !held.pieces.is_empty() {
            if shaped.full.dxgi_format == 28
                && shaped.layout.desc.depth == 1
                && !held.misplaced
                && len >= shaped.layout.size
                && len <= 64 * 1024
            {
                ramp = Some(Arc::<[u8]>::from(bytes));
            }
            staged = self.hosts.stage_bytes(
                ramp.as_deref().unwrap_or(bytes),
                &shaped.layout,
                0,
                &held.pieces,
            );
            let Some(source) = &staged else {
                return Some(HANDLE);
            };
            texture.make_retile_views(source);
        } else {
            let at = loaded.texture;
            self.model.premise(Premise::Unlanded, || {
                format!("loaded texture {at:#x}: its bytes were not staged")
            });
        }
        let handle = {
            let _gate = locked(&self.gate);
            let handle = self.model.hand_out_loaded(&range, Some(texture), staged);
            if handle != HANDLE {
                self.views.open(handle);
            }
            handle
        };
        if handle == HANDLE {
            self.exhausted();
        } else {
            let c = &self.counts;
            if loaded.row_prefix > 0 {
                let prefix: Arc<[u8]> = bytes[..loaded.row_prefix.min(bytes.len())].into();
                c.prefix_bytes.fetch_add(prefix.len() as u64, Relaxed);
                shaped.kept.prefix = Some(prefix);
            }
            if !bytes.is_empty() {
                let ramp = ramp.filter(|source| {
                    c.level0_bytes
                        .try_update(Relaxed, Relaxed, |used| {
                            let next = used + source.len() as u64;
                            (next <= 16 * 1024 * 1024).then_some(next)
                        })
                        .is_ok()
                });
                let memory = LoadedMemory {
                    at: bytes.as_ptr() as u64,
                    len: bytes.len() as u64,
                    ramp,
                };
                c.loaded_title_bytes.fetch_add(memory.len, Relaxed);
                shaped.kept.memory = Some(memory);
            }
            self.attach(handle, shaped);
            self.handed(Kind::Loaded);
        }
        Some(handle)
    }

    fn wants_reads(&self, handle: u64) -> bool {
        self.kept.get().is_none() || self.model.wants_reads(handle)
    }

    fn set_levels(&self, handle: u64, first: u32) {
        add(&self.counts.set_levels);
        if self.kept.get().is_some() && self.model.set_levels_kept(handle, first) {
            return;
        }
        let full = self.model.data(handle, |kind, slot| {
            (kind == Kind::InPlace).then(|| slot.as_ref().map(|s| s.full)).flatten()
        }).flatten();
        let texture = full.and_then(|full| match self.hosts.create(&full, first) {
            Ok(t) => Some(t),
            Err(why) => {
                add(&self.counts.no_texture[1]);
                tracing::debug!(%why, "streamed: the card refused a texture");
                None
            }
        });
        self.model.set_levels(handle, first, texture);
    }

    fn read_into(&self, handle: u64, offset: u64, len: u64) -> *mut u8 {
        add(&self.counts.reads_asked);
        self.model.read_into(handle, offset, len)
    }

    fn issued(&self, handle: u64) {
        add(&self.counts.issued);
        let Some((change, texture)) = self.model.issued_unless(handle, |t| !t.placed()) else {
            return;
        };
        if let Some(Task::Make((handle, change, texture))) = self.unsent(Task::Make((handle, change, texture))) {
            self.made(handle, change, &texture);
        }
    }

    fn make_now(&self, handle: u64) {
        if let Some((change, texture)) = self.model.making(handle) {
            self.made(handle, change, &texture);
        }
    }

    fn reads_pending(&self, handle: u64) -> bool {
        self.model.reads_pending(handle)
    }

    fn shown(&self, handle: u64) -> Option<u32> {
        self.model.shown(handle).map(|(first, _)| first)
    }

    fn kind(&self, handle: u64) -> Option<Kind> {
        self.model.kind(handle)
    }

    fn release(&self, handles: &[u64]) {
        if !handles.is_empty() && self.unsent(Task::Release(handles.into())).is_some() {
            self.let_go(handles);
        }
    }

    fn crowding(&self) -> f32 {
        f32::from_bits(self.crowding.load(Relaxed))
    }

    fn reads_in_flight(&self) -> u64 {
        self.model.read_bytes()
    }

    fn level(&self, handle: u64, level: u32, slice: u32) -> Result<Plain, ReadError> {
        debug_assert!(
            !crate::d3d12x::host_textures::send::recorded_held(),
            "streamed::level with a Recorded held by this thread: its submission would wait for \
             the read"
        );
        debug_assert!(
            !crate::d3d12x::sync::holds_submit_locks(),
            "streamed::level with a lane's submit lock or clocks.prologue held by this thread"
        );
        match self.hosts.read_shown(&self.model, handle, level, slice) {
            Err(ReadError::Unsent { .. }) => {
                self.send_now();
                add(&self.counts.reads_flushed);
                let again = self.hosts.read_shown(&self.model, handle, level, slice);
                self.read(again)
            }
            read => self.read(read),
        }
    }

    fn try_level(
        &self,
        handle: u64,
        level: u32,
        slice: u32,
    ) -> Result<Option<Plain>, ReadError> {
        if self.model.kind(handle).is_none() {
            return self.read(Err(ReadError::NotShown { handle })).map(Some);
        }
        let Some((_, texture)) = self.model.shown(handle) else {
            add(&self.counts.not_yet);
            return Ok(None);
        };
        if !matches!(texture.shown(), Shown::Submitted | Shown::Made) {
            add(&self.counts.not_yet);
            return Ok(None);
        }
        self.read(self.hosts.read_level(&texture, level, slice))
            .map(Some)
    }

    fn cached_level0(&self, handle: u64) -> Result<Arc<Plain>, ReadError> {
        if let Some(plain) = self.details(handle, |s| s.kept.level0.clone()).flatten() {
            return Ok(plain);
        }
        let plain = Arc::new(match self.loaded_ramp(handle) {
            Some(ramp) => self.read(Ok(ramp))?,
            None => self.level(handle, 0, 0)?,
        });
        let kept = self.model.data(handle, |_, slot| {
            let level = &mut slot.as_mut()?.kept.level0;
            if let Some(cached) = level {
                return Some(cached.clone());
            }
            self.counts.level0_bytes.fetch_add(plain.bytes.len() as u64, Relaxed);
            *level = Some(plain.clone());
            None
        });
        Ok(kept.flatten().unwrap_or(plain))
    }

    fn row_prefix(&self, handle: u64, len: usize) -> Option<Arc<[u8]>> {
        self.details(handle, |s| {
            let prefix = s.kept.prefix.as_ref()?;
            (prefix.len() >= len.min(s.layout.size as usize)).then(|| prefix.clone())
        })?
    }

    fn note(&self, what: Note) {
        self.counts.note(what)
    }

    fn log_stats(&self) {
        tracing::info!("{}", self.stats().line());
    }
}

impl Front {
    fn unsent(&self, task: Task) -> Option<Task> {
        match &self.maker {
            Maker::Worker(send) => send.send(task).err().map(|unsent| unsent.0),
            Maker::Here => Some(task),
        }
    }

    fn let_go(&self, handles: &[u64]) {
        let c = &self.counts;
        let mut released = 0;
        for &handle in handles {
            if cfg!(feature = "diagnostics")
                && self.views.unshown_with_views(handle)
                && let Some((why, life)) = self.model.unshown_why(handle)
            {
                let i = UnshownWhy::ALL.iter().position(|u| *u == why).unwrap_or(0);
                add(&c.released_unshown_why[i]);
                let secs = life.map_or(0, |life| life.as_secs());
                add(&c.released_unshown_life[usize::from(secs >= 1) + usize::from(secs >= 10)]);
            }
            let Some(data) = self.model.release(handle) else { continue };
            released += 1;
            let Some(shaped) = data else { continue };
            let kept = &shaped.kept;
            if kept.tracked {
                self.overrides.forget(handle);
            }
            if let Some(memory) = &kept.memory {
                memory.uncount(c);
            }
            if let Some(prefix) = &kept.prefix {
                c.prefix_bytes.fetch_sub(prefix.len() as u64, Relaxed);
            }
            if let Some(plain) = &kept.level0 {
                c.level0_bytes.fetch_sub(plain.bytes.len() as u64, Relaxed);
            }
        }
        self.views.release_batch(handles);
        if released != 0 {
            c.released.fetch_add(released, Relaxed);
        }
    }

    fn made(&self, handle: u64, change: u64, texture: &HostTexture) {
        let ok = texture.image().is_some();
        if ok {
            self.views.make_ready(handle, texture.first(), texture);
        }
        self.model.made(handle, change, ok);
    }

    fn landed(&self, into: Destination, ok: bool) {
        let Some(landed) = self.model.landed(into, ok) else {
            return;
        };
        let layout = self.details(landed.handle, |s| (s.layout.clone(), s.shift, s.kept.tracked));
        let run_end = landed.run_end;
        match layout {
            Some((layout, shift, tracked)) => {
                self.views
                    .make_ready(landed.handle, landed.texture.first(), &landed.texture);
                let handle = landed.handle;
                if tracked && crate::d3d12x::texture_override::enabled() {
                    let overrides = &self.overrides;
                    self.hosts.stage_with(&self.model, landed, &layout, shift, |bytes, at, pieces| {
                        overrides.landing(handle, bytes, at, pieces)
                    })
                } else {
                    self.hosts.stage(&self.model, landed, &layout, shift)
                }
            }
            None => self.model.detiled(landed, std::iter::empty(), None),
        }
        if let Some(t) = run_end {
            self.model.stage_fold(
                crate::d3d12x::streamed_textures::STAGE_LANDED_DETILE,
                t.elapsed().as_nanos() as u64,
            );
        }
    }

    fn publish_view(&self, view: &HandleView, at: u64) -> Option<[u32; 8]> {
        let words = self.views.publish(view, at, |words, store| {
            slot::publish_handle_slot(at, words, store)
        });
        if words.is_none() {
            add(&self.counts.views_null);
        }
        words
    }

    fn at_handle(&self, handle: u64) -> AtHandle {
        match self.model.kind(handle) {
            Some(Kind::Whole | Kind::InPlace) => {
                self.counts.note(Note::ObjectAtMip);
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::info!(
                        "streamed: a resource object asked at mip handle {handle:#x}: none made \
                         (said once; counted as objects_at_mip)"
                    )
                });
                AtHandle::Mip
            }
            Some(Kind::Loaded) => {
                let Some(memory) = self.details(handle, |s| s.kept.memory.as_ref().map(|m| m.at)).flatten() else {
                    self.model.premise(Premise::OtherKind, || {
                        format!(
                            "a resource object asked at loaded handle {handle:#x}, which keeps no \
                             title memory: refused"
                        )
                    });
                    return AtHandle::Refused;
                };
                add(&self.counts.objects_at_loaded);
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::info!(
                        "streamed: a resource object asked at loaded handle {handle:#x} (the \
                         title's promotion of a placed texture): made at its title memory \
                         {memory:#x} on the Store path, the handle kept (said once; counted as \
                         objects_at_loaded)"
                    )
                });
                AtHandle::Loaded { memory }
            }
            None => AtHandle::Dead,
        }
    }

    fn queued(&self) -> bool {
        self.model.queued()
    }

    fn record(&self, retiler: &GpuRetiler, cmd: VkCommandBuffer) -> Recorded<'_> {
        if let Some(room) = self.kept.get() {
            let room = room(&self.hosts);
            let (kept, short) = self.model.kept_look(room);
            pengvin_vk::residency::lend(room.map_or(0, |room| kept.min(room.ease)));
            SHORT.store(short, Relaxed);
            let crowding = room.map_or(1.0, |room| {
                1.0 - (kept.saturating_add(room.growth) as f32 / room.ease.max(1) as f32).min(1.0)
            });
            self.crowding.store(crowding.to_bits(), Relaxed);
        }
        self.hosts.heap().trim_spilled();
        let ops = {
            let _gate = locked(&self.gate);
            self.model.take()
        };
        self.hosts.record(&self.model, retiler, cmd, ops)
    }

    fn submitted(&self, recorded: Recorded<'_>) -> (Sent, Shows) {
        recorded.submitted()
    }

    fn make_shows(&self, shows: Shows, pending: bool) {
        shows.made(&mut &self.views, pending)
    }

    fn make_first_shows(&self, recorded: &mut Recorded<'_>, pending: bool) {
        recorded.make_now(&mut &self.views, |handle| !self.views.showing(handle), pending);
    }

    fn stats(&self) -> Stats {
        self.stats_stuck_after(STUCK_AFTER)
    }

    fn retry_pins(&self) {
        self.views.retry_pins();
    }

    fn heap_stats(&self) -> crate::vk::texture_heap::Stats {
        self.hosts.heap().stats()
    }

    fn trim_heap(&self, heap: u32, urgent: bool) -> bool {
        let mut freed = 0;
        while freed < 64 << 20 && self.hosts.heap().trim_one(heap, urgent) {
            freed += crate::vk::texture_heap::BLOCK;
        }
        freed != 0
    }

    /// Re-stages the tracked mask textures whose colours changed (the texture override's worker
    /// thread). Gives whether any is left for a later pass.
    fn restage_overrides(&self) -> bool {
        let now = std::time::Instant::now();
        let (due, mut later) = self.overrides.due(now);
        for handle in due {
            if !self.restage_override(handle, now) {
                self.overrides.deferred(handle, now);
                later = true;
            }
        }
        later
    }
}

#[cfg(test)]
mod tests;
