
use super::card::Card;
use super::native::Source;
use crate::d3d12x::host_textures::{HostTexture, PreparedView};
use crate::d3d12x::slot_map::{self, HandleSlot};
use crate::d3d12x::sync;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use pengvin_probe::Mutex;
use smallvec::SmallVec;

use super::HandleView;
use crate::clock::Instant;
use crate::d3d12x::descriptors::ImageSlotWords;
use crate::d3d12x::slot_map::FastMap;
use crate::d3d12x::textures::ImageViewKey;

pub(crate) fn host_key(key: &ImageViewKey, first: u32, levels: u32) -> (ImageViewKey, bool) {
    let levels = levels.max(1);
    let base = key
        .base_mip
        .max(first)
        .saturating_sub(first)
        .min(levels - 1);
    let end = key.base_mip.saturating_add(key.mip_count);
    let count = end
        .saturating_sub(first)
        .saturating_sub(base)
        .clamp(1, levels - base);
    let clamp = f32::from_bits(key.min_lod) - first as f32;
    let min_lod = if clamp > base as f32 {
        clamp.to_bits()
    } else {
        0
    };
    let host = ImageViewKey {
        base_mip: base,
        mip_count: count,
        min_lod,
        ..*key
    };
    (host, key.base_mip < first)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    pub made: u64,
    pub clamped: u64,
    pub unmade: u64,
    pub shows: u64,
    pub repointed: u64,
    pub repointed_pending: u64,
    pub stale_shows: u64,
    pub late_shows: u64,
    pub stale_views: u64,
    pub placeholders: u64,
    pub released_unshown: u64,
    pub view_wait_ns: u64,
    pub view_wait_n: u64,
    pub view_wait_max_ns: u64,
}

const COUNTS: usize = 13;
const MADE: usize = 0;
const CLAMPED: usize = 1;
const UNMADE: usize = 2;
const SHOWS: usize = 3;
const REPOINTED: usize = 4;
const STALE_SHOWS: usize = 5;
const STALE_VIEWS: usize = 6;
const PLACEHOLDERS: usize = 7;
const LATE_SHOWS: usize = 8;
const REPOINTED_PENDING: usize = 9;
const RELEASED_UNSHOWN: usize = 10;
const VIEW_WAIT_NS: usize = 11;
const VIEW_WAIT_N: usize = 12;

pub(super) struct Entry {
    generation: u64,
    shown: Option<(u32, Arc<HostTexture>)>,
    order: u64,
    extent: [u32; 3],
    views: Vec<(ImageViewKey, PreparedView)>,
    waiting: Option<Instant>,
    since: u64,
}

pub(crate) struct Gone {
    card: Arc<Card>,
    pub(super) views: SmallVec<[PreparedView; 1]>,
    pub(super) textures: SmallVec<[Arc<HostTexture>; 1]>,
    pub(super) since: u64,
}

impl Drop for Gone {
    fn drop(&mut self) {
        for view in self.views.drain(..) {
            self.card.destroy(view);
        }
        self.textures.clear();
    }
}

struct Change {
    handle: u64,
    old: SmallVec<[Source; 1]>,
    gone: Gone,
}

type Show<'a> = (u32, &'a Arc<HostTexture>, u64);

const SHARDS: usize = 64;

#[repr(align(64))]
struct Shard(Mutex<FastMap<u64, Entry>>);

#[inline]
fn shard_index(handle: u64) -> usize {
    (handle.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize
}

pub(crate) struct HandleViews {
    card: Arc<Card>,
    retire: fn(Gone),
    handles: [Shard; SHARDS],
    next_gen: AtomicU64,
    counts: [AtomicU64; COUNTS],
    view_wait_max: AtomicU64,
}

impl HandleViews {
    pub(crate) fn new(card: Card, retire: fn(Gone)) -> Self {
        Self {
            card: Arc::new(card),
            retire,
            handles: std::array::from_fn(|_| Shard(Mutex::new(FastMap::default()))),
            next_gen: AtomicU64::new(0),
            counts: std::array::from_fn(|_| AtomicU64::new(0)),
            view_wait_max: AtomicU64::new(0),
        }
    }

    pub(crate) fn after_lists(card: Card) -> Self {
        Self::new(card, |gone| {
            let since = if gone.card.native().is_some() { gone.since } else { sync::now() };
            sync::retire_since(gone, since);
        })
    }

    #[cfg(test)]
    pub(super) fn collect(&self, lists: &[crate::vk::ffi::VkCommandBuffer]) {
        sync::retire_passed::<Gone>(lists, |gone| Arc::ptr_eq(&self.card, &gone.card));
    }

    pub(crate) fn arm_counts(&self) -> Vec<(&'static str, u64)> {
        self.card.native().map_or_else(Vec::new, |n| n.arm_counts())
    }

    pub(crate) fn counts(&self) -> Counts {
        let c = |i: usize| self.counts[i].load(Relaxed);
        Counts {
            made: c(MADE),
            clamped: c(CLAMPED),
            unmade: c(UNMADE),
            shows: c(SHOWS),
            repointed: c(REPOINTED),
            repointed_pending: c(REPOINTED_PENDING),
            stale_shows: c(STALE_SHOWS),
            late_shows: c(LATE_SHOWS),
            stale_views: c(STALE_VIEWS),
            placeholders: c(PLACEHOLDERS),
            released_unshown: c(RELEASED_UNSHOWN),
            view_wait_ns: c(VIEW_WAIT_NS),
            view_wait_n: c(VIEW_WAIT_N),
            view_wait_max_ns: self.view_wait_max.load(Relaxed),
        }
    }

    fn count(&self, what: usize, n: u64) {
        self.counts[what].fetch_add(n, Relaxed);
    }

    fn change(&self, handle: u64, since: u64) -> Change {
        Change {
            handle,
            old: SmallVec::new(),
            gone: Gone {
                card: self.card.clone(),
                views: SmallVec::new(),
                textures: SmallVec::new(),
                since,
            },
        }
    }

    fn let_go(&self, gone: Gone) {
        if !gone.views.is_empty() || !gone.textures.is_empty() {
            (self.retire)(gone);
        }
    }

    fn locked(&self, handle: u64) -> pengvin_probe::MutexGuard<'_, FastMap<u64, Entry>> {
        self.handles[shard_index(handle)]
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn open(&self, handle: u64) {
        let since = sync::now();
        self.locked(handle).entry(handle).or_insert_with(|| Entry {
            generation: self.next_gen.fetch_add(1, Relaxed) + 1,
            shown: None,
            order: 0,
            extent: [0; 3],
            views: Vec::new(),
            waiting: None,
            since,
        });
    }

    pub(crate) fn release_batch(&self, handles: &[u64]) {
        self.changes(handles.iter().map(|&h| (h, None)), false);
    }

    pub(super) fn changes<'a>(
        &self,
        mut updates: impl ExactSizeIterator<Item = (u64, Option<Show<'a>>)>,
        pending: bool,
    ) {
        if self.card.native().is_some() {
            slot_map::with_rewrite_batch(|| self.apply_changes(&mut updates, pending));
        } else {
            self.apply_changes(updates, pending);
        }
    }

    fn apply_changes<'a>(
        &self,
        updates: impl ExactSizeIterator<Item = (u64, Option<Show<'a>>)>,
        pending: bool,
    ) {
        let native = self.card.native();
        let batch = native.is_some() && updates.len() > 1;
        let mut drained = false;
        let mut ends = Vec::new();
        for (handle, next) in updates {
            let mut handles = self.locked(handle);
            let Some(entry) = handles.get_mut(&handle) else {
                if next.is_some() {
                    self.count(STALE_SHOWS, 1);
                }
                continue;
            };
            if let Some((first, texture, order)) = next {
                if order < entry.order {
                    self.count(LATE_SHOWS, 1);
                    continue;
                }
                entry.order = order;
                self.count(SHOWS, 1);
                if entry.shown.as_ref().is_some_and(|(f, t)| *f == first && Arc::ptr_eq(t, texture)) {
                    continue;
                }
            } else if entry.shown.is_none() && !entry.views.is_empty() {
                self.count(RELEASED_UNSHOWN, 1);
            }
            let mut change = self.change(handle, entry.since);
            let (generation, extent) = (entry.generation, entry.extent);
            let mut repointed = 0;
            entry.since = sync::now();
            entry.views.retain_mut(|(key, view)| {
                let old = *view;
                let made = next.and_then(|(first, texture, _)| self.make(texture, first, key, extent));
                match &*self.card {
                    Card::Indexed(_, slots) => match made {
                        Some(new) => repointed += slots.repoint(old.view, new.view),
                        None => slots.unregister_image_view(old.view),
                    },
                    Card::Native(_) => {
                        if let Some(words) = old.words {
                            change.old.push(Source { generation, key: *key, view: old.view, words });
                        }
                    }
                }
                change.gone.views.push(old);
                if let Some(new) = made { *view = new; }
                made.is_some()
            });
            if let Some((_, old)) = entry.shown.take() {
                change.gone.textures.push(old);
            }
            if let Some((first, texture, _)) = next {
                change.gone.views.extend(texture.unused_ready());
                entry.shown = Some((first, texture.clone()));
                if let Some(since) = entry.waiting {
                    let ns = since.elapsed().as_nanos() as u64;
                    self.count(VIEW_WAIT_NS, ns);
                    self.count(VIEW_WAIT_N, 1);
                    self.view_wait_max.fetch_max(ns, Relaxed);
                }
                entry.waiting = None;
            } else {
                handles.remove(&handle);
            }
            if let Some(native) = native {
                let live = handles.get(&handle);
                if !change.old.is_empty() {
                    if !batch || !drained {
                        slot_map::drain_tables();
                        drained = true;
                    }
                    repointed = native.apply(handle, &change.old, live);
                }
                if batch && (!change.old.is_empty() || native.has_pins()) {
                    self.repointed(repointed, pending);
                    ends.push(change);
                    continue;
                }
                native.finish(handle, change.old, live, &mut change.gone, batch);
            }
            drop(handles);
            self.repointed(repointed, pending);
            self.let_go(change.gone);
        }
        if !ends.is_empty() {
            slot_map::drain_tables();
            for change in ends {
                self.finish(change, true);
            }
        }
    }

    fn repointed(&self, n: usize, pending: bool) {
        if n > 0 {
            self.count(REPOINTED, n as u64);
            if pending { self.count(REPOINTED_PENDING, n as u64); }
        }
    }

    fn finish(&self, mut change: Change, drained: bool) {
        let handles = self.locked(change.handle);
        self.card.native().unwrap().finish(
            change.handle, change.old, handles.get(&change.handle), &mut change.gone, drained,
        );
        drop(handles);
        self.let_go(change.gone);
    }

    pub(crate) fn retry_pins(&self) {
        if let Some(native) = self.card.native() {
            for handle in native.pinned_handles() {
                self.finish(self.change(handle, sync::now()), false);
            }
        }
    }

    pub(crate) fn publish(
        &self,
        view: &HandleView,
        at: u64,
        write: impl FnOnce(ImageSlotWords, &mut dyn FnMut(&mut dyn FnMut())) -> [u32; 8],
    ) -> Option<[u32; 8]> {
        let mut handles = self.locked(view.handle);
        let entry = self.entry(&mut handles, view)?;
        let host = self.resolve(entry, view)?;
        let first = entry.shown.as_ref().map_or(0, |(_, t)| t.first());
        self.card.publish(host, first, view, at, write)
    }

    fn each(&self, mut f: impl FnMut(u64, &Entry)) {
        for shard in &self.handles {
            for (&handle, entry) in shard.0.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                f(handle, entry);
            }
        }
    }

    pub(crate) fn unshown(&self) -> (usize, usize) {
        let mut out = (0, 0);
        self.each(|_, entry| {
            if entry.shown.is_none() && !entry.views.is_empty() {
                out.0 += 1;
                out.1 += entry.views.len();
            }
        });
        out
    }

    pub(crate) fn showing(&self, handle: u64) -> bool {
        self.locked(handle).get(&handle).is_some_and(|e| e.shown.is_some())
    }

    pub(crate) fn unshown_with_views(&self, handle: u64) -> bool {
        self.locked(handle)
            .get(&handle)
            .is_some_and(|e| e.shown.is_none() && !e.views.is_empty())
    }

    pub(crate) fn keys(&self) -> (usize, usize) {
        let (mut most, mut sum) = (0, 0);
        self.each(|_, entry| {
            most = most.max(entry.views.len());
            sum += entry.views.len();
        });
        (most, sum)
    }

    pub(crate) fn waiting(&self, now: Instant, longer: std::time::Duration) -> (u64, Vec<u64>) {
        let mut count = 0;
        let mut stuck = Vec::new();
        self.each(|handle, entry| {
            if let Some(since) = entry.waiting {
                count += 1;
                if now - since >= longer {
                    stuck.push(handle);
                }
            }
        });
        (count, stuck)
    }

    fn entry<'a>(
        &self,
        handles: &'a mut FastMap<u64, Entry>,
        view: &HandleView,
    ) -> Option<&'a mut Entry> {
        let entry = handles.get_mut(&view.handle);
        if entry.is_none() {
            self.count(STALE_VIEWS, 1);
        }
        entry
    }

    fn resolve(&self, entry: &mut Entry, view: &HandleView) -> Option<PreparedView> {
        if let Some(&(_, made)) = entry.views.iter().find(|(key, _)| *key == view.key) {
            return Some(made);
        }
        entry.extent = view.extent();
        let made = match &entry.shown {
            Some((first, texture)) => self.make(texture, *first, &view.key, entry.extent)?,
            None => {
                let made = self.card.placeholder(&view.key);
                let Some(made) = made.and_then(|made| self.card.slotted(made, &view.key, entry.extent)) else {
                    self.count(UNMADE, 1);
                    return None;
                };
                self.count(PLACEHOLDERS, 1);
                entry.waiting.get_or_insert_with(Instant::now);
                made
            }
        };
        if entry.views.is_empty() {
            entry.views.reserve_exact(1);
        }
        entry.views.push((view.key, made));
        Some(made)
    }

    pub(crate) fn make_ready(&self, handle: u64, first: u32, texture: &HostTexture) {
        let levels = texture.desc().mip_levels;
        let keys: SmallVec<[ImageViewKey; 1]> = match self.locked(handle).get(&handle) {
            Some(entry) => entry
                .views
                .iter()
                .map(|(key, _)| host_key(key, first, levels).0)
                .collect(),
            None => return,
        };
        texture.make_ready(&keys, |image, key| self.card.prepare(image, key));
    }

    fn make(&self, texture: &HostTexture, first: u32, key: &ImageViewKey, extent: [u32; 3]) -> Option<PreparedView> {
        let (host, clamped) = host_key(key, first, texture.desc().mip_levels);
        if clamped {
            self.count(CLAMPED, 1);
        }
        let made = texture
            .take_ready(&host)
            .or_else(|| self.card.prepare(texture.image()?, &host))
            .and_then(|made| self.card.slotted(made, key, extent));
        self.count(if made.is_some() { MADE } else { UNMADE }, 1);
        made
    }

}

impl Entry {
    pub(super) fn destination(&self, source: &Source) -> Option<HandleSlot> {
        if self.generation != source.generation { return None; }
        let first = self.shown.as_ref()?.1.first();
        let (_, target) = self.views.iter().find(|(key, _)| *key == source.key)?;
        Some(HandleSlot { words: target.words?, view: target.view, first })
    }

    pub(super) fn holds(&self, slot: &slot_map::HeldSlot) -> bool {
        self.views.iter().any(|(_, v)| v.view == slot.view && v.words == Some(slot.words))
    }
}
