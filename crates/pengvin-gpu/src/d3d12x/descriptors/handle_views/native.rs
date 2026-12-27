//! A table write with no known source identifies a handle only by its words.
//! Placeholders therefore get distinct `MIN_LOD` clamps ([`Placeholders`]).
//! Within one handle, several views can clamp to the same words. Follow the
//! view at each slot we publish or copy so they can separate on the next show.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Acquire, Ordering::Relaxed, Ordering::Release};
use std::sync::Arc;
use pengvin_probe::{Mutex, MutexGuard};
use smallvec::SmallVec;

use pengvin_linux::title::{self, Bits};

use super::seam::{Entry, Gone};
use crate::d3d12x::descriptors::{create_view, null_words};
use crate::d3d12x::descriptors::indexed::IndexedDescriptors;
use crate::d3d12x::descriptors::native::NativeDescriptors;
use crate::d3d12x::host_textures::{HostTexture, PreparedView};
use crate::d3d12x::slot_map::{self, FastMap, HandleSlot, HeldSlot};
use crate::d3d12x::textures::ImageViewKey;
use crate::resource::ResourceDesc;
use crate::vk::NativeImage;
use crate::vk::context::VkContext;
use crate::vk::ffi::*;
use crate::vk::image::{NativeImageDesc, dxgi_format_info, view_format};

const COUNTS: [&str; 8] = [
    "native_rewritten",
    "native_refused",
    "native_cleared",
    "native_unmirrored",
    "native_swept",
    "native_pinned",
    "native_unpinned",
    "native_not_unique",
];

const REWRITTEN: usize = 0;
const REFUSED: usize = 1;
const CLEARED: usize = 2;
const UNMIRRORED: usize = 3;
const SWEPT: usize = 4;
const PINNED: usize = 5;
const UNPINNED: usize = 6;
const NOT_UNIQUE: usize = 7;

const SWEEPS: usize = 2;

#[derive(Clone, Copy)]
pub(super) struct Source {
    pub generation: u64,
    pub key: ImageViewKey,
    pub view: VkImageView,
    pub words: [u32; 8],
}

struct Pin {
    source: Source,
    texture: Option<Arc<HostTexture>>,
    since: u64,
}

enum Words {
    Driver(&'static NativeDescriptors),
    Slots(Arc<IndexedDescriptors>),
}

pub(crate) struct NativeViews {
    pub(super) ctx: &'static VkContext,
    from: Words,
    placeholders: Mutex<Placeholders>,
    pins: Mutex<FastMap<u64, Vec<Pin>>>,
    pins_len: AtomicUsize,
    counts: [AtomicU64; COUNTS.len()],
}

fn bytes_of(words: &[u32; 8]) -> &[u8; 32] {
    words.as_bytes().try_into().expect("32 bytes")
}

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl NativeViews {
    pub(crate) fn new(ctx: &'static VkContext, native: &'static NativeDescriptors) -> Self {
        Self::of(ctx, Words::Driver(native))
    }

    pub(crate) fn numbered(ctx: &'static VkContext, slots: Arc<IndexedDescriptors>) -> Self {
        Self::of(ctx, Words::Slots(slots))
    }

    fn of(ctx: &'static VkContext, from: Words) -> Self {
        Self {
            ctx,
            from,
            placeholders: Mutex::new(Placeholders::default()),
            pins: Mutex::new(FastMap::default()),
            pins_len: AtomicUsize::new(0),
            counts: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }

    fn count(&self, what: usize, n: u64) {
        self.counts[what].fetch_add(n, Relaxed);
    }

    pub(super) fn words(&self, view: VkImageView) -> Option<[u32; 8]> {
        match &self.from {
            Words::Driver(native) => native.sampled_image_tsharp(view),
            Words::Slots(_) => None,
        }
    }

    pub(super) fn slotted(&self, made: PreparedView, key: &ImageViewKey, extent: [u32; 3]) -> Option<PreparedView> {
        let Words::Slots(slots) = &self.from else {
            return Some(made);
        };
        let format = dxgi_format_info(key.dxgi_format).map_or(0, |f| f.vk_format);
        let words = slots.sampled_image_slot(made.view, *key, format, 1, extent)?.slot;
        Some(PreparedView { words: Some(words), ..made })
    }

    pub(super) fn apply(&self, handle: u64, sources: &[Source], live: Option<&Entry>) -> usize {
        let mut holders = slot_map::read_holders(handle).0;
        let mut changed = 0;
        for source in sources {
            let matched = slot_map::take_view(&mut holders, &source.words, source.view);
            let now = live.and_then(|entry| entry.destination(source));
            let done = self.rewrite(handle, &matched, now);
            if now.is_some() {
                changed += done;
            } else {
                self.count(CLEARED, done as u64);
            }
        }
        self.count(REWRITTEN, changed as u64);
        changed
    }

    fn rewrite(
        &self,
        handle: u64,
        holders: &[HeldSlot],
        now: Option<HandleSlot>,
    ) -> usize {
        let mut done = 0;
        for old in holders {
            let at = old.at;
            let slot = now.map_or_else(null_words, |s| s.words);
            let wrote = slot_map::rewrite_handle_slot(
                old,
                now,
                handle,
                || unsafe { title::swap_unchecked(at as usize, bytes_of(&old.words), bytes_of(&slot)) } == Ok(true),
            );
            if !wrote {
                self.count(REFUSED, 1);
                continue;
            }
            done += 1;
            if crate::d3d12x::bindless_split::followed() {
                crate::d3d12x::bindless_split::mark_dirty_slot(at);
            } else {
                self.count(UNMIRRORED, 1);
            }
        }
        done
    }

    fn sweep(&self, handle: u64, targets: &[Source], live: Option<&Entry>, already_drained: bool) -> HashSet<[u32; 8]> {
        for sweep in 0..=SWEEPS {
            if !(already_drained && sweep == 0) {
                slot_map::drain_tables();
            }
            let (holders, complete) = slot_map::read_holders(handle);
            if !complete {
                return targets.iter().map(|m| m.words).collect();
            }
            let found: SmallVec<[(HeldSlot, &Source); 2]> = holders
                .into_iter()
                .filter_map(|held| {
                    // A late table copy can replace a direct store with different words.
                    // Prefer its recorded view when both still agree.
                    if live.is_some_and(|entry| entry.holds(&held)) { return None; }
                    let target = targets
                        .iter()
                        .find(|m| m.words == held.words && m.view == held.view)
                        .or_else(|| targets.iter().find(|m| m.words == held.words))?;
                    Some((held, target))
                })
                .collect();
            if found.is_empty() {
                break;
            }
            if sweep == SWEEPS {
                return found.iter().map(|(_, m)| m.words).collect();
            }
            for (slot, m) in found {
                let done = self.rewrite(handle, &[slot], live.and_then(|entry| entry.destination(m)));
                self.count(SWEPT, done as u64);
            }
        }
        HashSet::new()
    }

    fn take_pins(&self, handle: u64) -> Vec<Pin> {
        if self.pins_len.load(Acquire) != 0 {
            let mut map = locked(&self.pins);
            let removed = map.remove(&handle).unwrap_or_default();
            self.pins_len.store(map.len(), Release);
            removed
        } else {
            Vec::new()
        }
    }

    pub(super) fn finish(
        &self,
        handle: u64,
        mut targets: SmallVec<[Source; 1]>,
        live: Option<&Entry>,
        gone: &mut Gone,
        already_drained: bool,
    ) {
        let mut pins = self.take_pins(handle);
        let moved = targets.len();
        targets.extend(pins.iter().map(|p| p.source));
        if targets.is_empty() && live.is_some() { return; }
        let left = if targets.is_empty() {
            HashSet::new()
        } else {
            self.sweep(handle, &targets, live, already_drained)
        };
        if !left.is_empty() {
            gone.views.retain(|view| {
                let Some(&target) = targets[..moved].iter().find(|m| m.view == view.view) else {
                    return true;
                };
                if !left.contains(&target.words) {
                    return true;
                }
                self.count(PINNED, 1);
                pins.push(Pin {
                    source: target,
                    texture: gone.textures.first().cloned(),
                    since: gone.since,
                });
                false
            });
        }
        for pin in pins.extract_if(.., |pin| !left.contains(&pin.source.words)) {
            self.count(UNPINNED, 1);
            gone.since = gone.since.min(pin.since);
            gone.views.push(PreparedView {
                view: pin.source.view,
                words: Some(pin.source.words),
            });
            if let Some(texture) = pin.texture {
                gone.textures.push(texture);
            }
        }
        if !pins.is_empty() {
            let mut map = locked(&self.pins);
            map.entry(handle).or_default().extend(pins);
            self.pins_len.store(map.len(), Release);
        } else if live.is_none() {
            crate::d3d12x::release_slots::forget(&[slot_map::handle_image(handle)]);
        }
    }

    pub(super) fn has_pins(&self) -> bool {
        self.pins_len.load(Acquire) != 0
    }

    pub(super) fn placeholder(&self, key: &ImageViewKey) -> Option<PreparedView> {
        if let Words::Slots(slots) = &self.from {
            let format = dxgi_format_info(key.dxgi_format).map_or(0, |f| f.vk_format);
            return Some(PreparedView { view: slots.placeholder(*key, format, 1)?, words: None });
        }
        let reuse_key = PlaceholderKey::from_view_key(key);
        let view = {
            let mut placeholders = locked(&self.placeholders);
            if let Some(prepared) = placeholders.take_reused(reuse_key) {
                return Some(prepared);
            }
            placeholders.make(self.ctx, key, reuse_key, &self.counts[NOT_UNIQUE])?
        };
        Some(PreparedView { view, words: self.words(view) })
    }

    pub(super) fn pinned_handles(&self) -> Vec<u64> {
        if self.pins_len.load(Acquire) == 0 {
            return Vec::new();
        }
        locked(&self.pins).keys().copied().collect()
    }

    pub(super) fn arm_counts(&self) -> Vec<(&'static str, u64)> {
        COUNTS
            .iter()
            .zip(&self.counts)
            .map(|(&name, n)| (name, n.load(Relaxed)))
            .collect()
    }

    pub(super) fn recycle(&self, prepared: PreparedView) -> bool {
        if let Words::Slots(slots) = &self.from {
            slots.unregister_image_view(prepared.view);
            return false;
        }
        let mut placeholders = locked(&self.placeholders);
        placeholders.shared.contains(&prepared.view) || placeholders.recycle(prepared)
    }
}

impl Drop for NativeViews {
    fn drop(&mut self) {
        let reusable = std::mem::take(&mut locked(&self.placeholders).reusable);
        for views in reusable.into_values() {
            for prepared in views {
                // SAFETY: recycled placeholder view no longer held by any slot or list.
                unsafe {
                    (self.ctx.dev.destroy_image_view)(self.ctx.device, prepared.view, std::ptr::null())
                };
            }
        }
    }
}

const SIDE_2D: u32 = 64;
const SIDE_1D: u32 = 4096;
const SIDE_3D: u32 = 32;

/// The clamp of a placeholder, in 1/256 of a level: the `T#`'s `MIN_LOD` is 8 fractional bits.
const STEPS: u32 = 256;

struct Clamps {
    most: u32,
    free: Vec<u32>,
    next: u32,
}

impl Clamps {
    fn new(levels: u32) -> Self {
        Self {
            most: levels.saturating_sub(1) * STEPS,
            free: Vec::new(),
            next: 0,
        }
    }

    fn take(&mut self) -> Option<u32> {
        self.free.pop().or_else(|| {
            (self.next <= self.most).then(|| {
                self.next += 1;
                self.next - 1
            })
        })
    }

    fn give_back(&mut self, step: u32) {
        self.free.push(step);
    }
}

struct Pool {
    image: Arc<NativeImage>,
    clamps: Clamps,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct PlaceholderKey {
    dxgi_format: u32,
    view_type: u32,
    is_stencil: bool,
    layer_count: u32,
}

impl PlaceholderKey {
    fn from_view_key(key: &ImageViewKey) -> Self {
        let layer_count = match key.view_type {
            VK_IMAGE_VIEW_TYPE_CUBE | VK_IMAGE_VIEW_TYPE_CUBE_ARRAY => 6,
            VK_IMAGE_VIEW_TYPE_1D_ARRAY | VK_IMAGE_VIEW_TYPE_2D_ARRAY => key.layer_count.clamp(1, 6),
            _ => 1,
        };
        Self {
            dxgi_format: key.dxgi_format,
            view_type: key.view_type,
            is_stencil: key.is_stencil(),
            layer_count,
        }
    }
}

#[derive(Default)]
struct Placeholders {
    pools: HashMap<(u32, u32), Vec<Pool>>,
    given: FastMap<VkImageView, PlaceholderKey>,
    reusable: FastMap<PlaceholderKey, Vec<PreparedView>>,
    shared: HashSet<VkImageView>,
}

/// The kind of image a view kind is of: its D3D12 dimension (2: 1D, 3: 2D, 4: 3D).
fn pool_shape(view_type: u32) -> u32 {
    match view_type {
        VK_IMAGE_VIEW_TYPE_1D | VK_IMAGE_VIEW_TYPE_1D_ARRAY => 2,
        VK_IMAGE_VIEW_TYPE_3D => 4,
        _ => 3,
    }
}

fn pool_desc(key: &ImageViewKey) -> NativeImageDesc {
    let levels = |side: u32| 32 - side.leading_zeros();
    match pool_shape(key.view_type) {
        2 => NativeImageDesc {
            image_type: VK_IMAGE_TYPE_1D,
            ..NativeImageDesc::tex2d_array(key.dxgi_format, SIDE_1D, 1, 6, levels(SIDE_1D))
        },
        4 => NativeImageDesc::tex3d(key.dxgi_format, SIDE_3D, SIDE_3D, SIDE_3D, levels(SIDE_3D)),
        _ => NativeImageDesc {
            flags: VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
            is_cube: true,
            ..NativeImageDesc::tex2d_array(key.dxgi_format, SIDE_2D, SIDE_2D, 6, levels(SIDE_2D))
        },
    }
}

impl Placeholders {
    fn take_reused(&mut self, reuse_key: PlaceholderKey) -> Option<PreparedView> {
        let prepared = self.reusable.get_mut(&reuse_key)?.pop()?;
        self.given.insert(prepared.view, reuse_key);
        Some(prepared)
    }

    fn make(
        &mut self,
        ctx: &'static VkContext,
        key: &ImageViewKey,
        reuse_key: PlaceholderKey,
        not_unique: &AtomicU64,
    ) -> Option<VkImageView> {
        let pool_key = (key.dxgi_format, key.view_type);
        let pools = self.pools.entry(pool_key).or_default();
        let mut found = pools
            .iter_mut()
            .enumerate()
            .find_map(|(i, p)| p.clamps.take().map(|step| (i, step)));
        if found.is_none() {
            let Some(pool) = new_pool(ctx, key) else {
                not_unique.fetch_add(1, Relaxed);
                let view = crate::d3d12x::textures::zero_view(&zero_desc(key), *key)?;
                self.shared.insert(view);
                return Some(view);
            };
            pools.push(pool);
            let i = pools.len() - 1;
            found = pools[i].clamps.take().map(|step| (i, step));
        }
        let (i, step) = found?;
        if !ctx.extensions.image_view_min_lod && step != 0 {
            not_unique.fetch_add(1, Relaxed);
        }
        let Some(view) = placeholder_view(ctx, &pools[i].image, key, reuse_key.layer_count, step)
        else {
            pools[i].clamps.give_back(step);
            return None;
        };
        self.given.insert(view, reuse_key);
        Some(view)
    }

    fn recycle(&mut self, prepared: PreparedView) -> bool {
        let Some(reuse_key) = self.given.remove(&prepared.view) else {
            return false;
        };
        self.reusable.entry(reuse_key).or_default().push(prepared);
        true
    }
}

fn zero_desc(key: &ImageViewKey) -> ResourceDesc {
    ResourceDesc {
        dimension: pool_shape(key.view_type),
        alignment: 0,
        width: 1,
        height: 1,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: key.dxgi_format,
        sample_count: 1,
        sample_quality: 0,
        layout: 0,
        flags: 0,
    }
}

fn new_pool(ctx: &'static VkContext, key: &ImageViewKey) -> Option<Pool> {
    let image = Arc::new(NativeImage::create(ctx, pool_desc(key)).ok()?);
    let levels = image.desc.mip_levels.max(1);
    crate::d3d12x::sync::zero_image(image.clone());
    Some(Pool {
        image,
        clamps: Clamps::new(levels),
    })
}

fn placeholder_view(
    ctx: &'static VkContext,
    image: &NativeImage,
    key: &ImageViewKey,
    layer_count: u32,
    step: u32,
) -> Option<VkImageView> {
    let (format, aspect) =
        view_format(&image.format_info, key.dxgi_format, false, key.is_stencil());
    if !image.allows_view_format(format) || dxgi_format_info(key.dxgi_format).is_none() {
        return None;
    }
    let zero = VK_COMPONENT_SWIZZLE_ZERO;
    let info = VkImageViewCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        image: image.image,
        viewType: key.view_type,
        format,
        components: VkComponentMapping {
            r: zero,
            g: zero,
            b: zero,
            a: zero,
        },
        subresourceRange: VkImageSubresourceRange::whole(aspect, image.desc.mip_levels.max(1), layer_count),
    };
    let min_lod = step as f32 / STEPS as f32;
    create_view(ctx, info, Some(VK_IMAGE_USAGE_SAMPLED_BIT), min_lod).ok()
}
