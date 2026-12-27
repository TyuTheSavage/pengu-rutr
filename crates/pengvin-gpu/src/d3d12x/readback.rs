use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Weak};
use pengvin_probe::Mutex;

use crate::d3d12x::backend::{
    self, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
    VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_COPY_BIT,
    VkBackend,
    VkBufferImageCopy2, VkCommandBuffer, VkCopyDeviceMemoryInfo,
    VkDeviceAddressRange, VkDeviceMemoryCopy, VkImage, VkImageSubresourceLayers,
    VkSemaphore, TITLE_ADDRESS,
    VK_STRUCTURE_TYPE_DEVICE_MEMORY_IMAGE_COPY_KHR, VkDeviceMemoryImageCopy, VkExtent3D, VkOffset3D,
    VK_ACCESS_2_MEMORY_READ_BIT, VK_ACCESS_2_SHADER_READ_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_STRUCTURE_TYPE_COPY_DEVICE_MEMORY_INFO_KHR, VK_STRUCTURE_TYPE_DEVICE_MEMORY_COPY_KHR,
};
use crate::resource::{ConsoleLinearLayout, ResourceDesc};
use crate::vk::dlssg::capture::capture_images;
use crate::vk::ffi::{
    VK_IMAGE_USAGE_TRANSFER_SRC_BIT, VK_ACCESS_2_HOST_READ_BIT, VK_PIPELINE_STAGE_2_HOST_BIT,
};
use crate::vk::NativeImage;
use super::buffer_pool::{Pool, Pooled, Usage};

mod kept;
use kept::{COPY_CHANGED_ROWS, Kept};

#[derive(Clone)]
struct RegisteredTarget {
    seq: u64,
    va: u64,
    format: u32,
    flags: u32,
    layout: ConsoleLinearLayout,
    image: Weak<NativeImage>,
    direct: bool,
    audited: u64,
    missed: bool,
    kept: Option<Arc<Kept>>,
    /// See [`set_retired`].
    retired: bool,
}

/// The title memory a readback lands in.
trait Lands {
    /// Each range `[start, end)` it writes.
    fn lands(&self, each: &mut dyn FnMut(u64, u64));
}

/// A console-linear target's rows, copied out of its image.
struct TargetCopy {
    va: u64,
    layout: ConsoleLinearLayout,
    image: Weak<NativeImage>,
    audit: bool,
}

impl Lands for TargetCopy {
    /// One target has one address: two copies of it land in the order they were sent.
    fn lands(&self, each: &mut dyn FnMut(u64, u64)) {
        each(self.va, self.va + 1);
    }
}

impl Lands for Vec<ValueSpan> {
    fn lands(&self, each: &mut dyn FnMut(u64, u64)) {
        for span in self {
            each(span.va, span.va.saturating_add(span.len));
        }
    }
}

/// One readback a list recorded: copied into its staging each time the list runs, and landed from it in title RAM.
// SAFETY: `VkBufferAlloc` contains a raw mapped pointer that is immutable while shared via `Arc`,
// read on the CPU only after a submission's timeline semaphore reaches its point (serialized by
// its kind's `drain` lock), and recycled/destroyed only in `Drop` when the last `Arc` is gone.
struct Staged<T: 'static> {
    what: T,
    staging: Option<Pooled>,
    submitted: AtomicBool,
    in_flight: AtomicUsize,
}

struct InFlight<T: 'static> {
    sem: VkSemaphore,
    point: u64,
    staged: Arc<Staged<T>>,
    _image: Option<Arc<NativeImage>>,
}

impl<T> InFlight<T> {
    fn bytes(&self, offset: u64, len: u64) -> Option<&[u8]> {
        let staging = self.staged.staging.as_ref()?;
        if staging.mapped.is_null() || offset.checked_add(len)? > staging.size {
            return None;
        }
        // SAFETY: the GPU timeline semaphore reached `point` with a COPY->HOST barrier and
        // `staging` is host-coherent and mapped for `staging.size` bytes.
        Some(unsafe { std::slice::from_raw_parts(staging.mapped.add(offset as usize), len as usize) })
    }
}

impl<T: Lands + 'static> Lands for InFlight<T> {
    fn lands(&self, each: &mut dyn FnMut(u64, u64)) {
        self.staged.what.lands(each);
    }
}

/// Takes from `queue` what `reached` says the card has passed, in submission order: what lands where an earlier one still
/// queued does stays behind it, so an older write never lands over a newer one.
fn take_ready<I: Lands>(queue: &mut VecDeque<I>, mut reached: impl FnMut(&I) -> bool) -> Vec<I> {
    let mut blocked: Vec<(u64, u64)> = Vec::new();
    let mut ready = Vec::new();
    let mut remaining = VecDeque::with_capacity(queue.len());
    while let Some(item) = queue.pop_front() {
        let mut behind = false;
        item.lands(&mut |start, end| behind |= blocked.iter().any(|&(b0, b1)| start < b1 && b0 < end));
        if !behind && reached(&item) {
            ready.push(item);
        } else {
            item.lands(&mut |start, end| blocked.push((start, end)));
            remaining.push_back(item);
        }
    }
    *queue = remaining;
    ready
}

/// One kind of readback from the list that records it to title RAM: what lists recorded, what their submissions left in flight,
/// and the staging both draw from. Discarding a list drops its recordings; a staging goes back to the pool with its last holder.
struct Readbacks<T: 'static> {
    name: &'static str,
    recorded: LazyLock<Mutex<HashMap<VkCommandBuffer, Vec<Arc<Staged<T>>>>>>,
    recorded_count: AtomicUsize,
    in_flight: Mutex<VecDeque<InFlight<T>>>,
    in_flight_count: AtomicUsize,
    /// One drain at a time: a second one waits until the first has landed what it took.
    drain: Mutex<()>,
    pool: Pool,
    reexecs: AtomicU64,
}

impl<T: Lands + 'static> Readbacks<T> {
    const fn new(name: &'static str, usage: Usage) -> Self {
        Self {
            name,
            recorded: LazyLock::new(Mutex::default),
            recorded_count: AtomicUsize::new(0),
            in_flight: Mutex::new(VecDeque::new()),
            in_flight_count: AtomicUsize::new(0),
            drain: Mutex::new(()),
            pool: Pool::new(usage),
            reexecs: AtomicU64::new(0),
        }
    }

    fn stage(&self, what: T, staging: Pooled) -> Arc<Staged<T>> {
        Arc::new(Staged {
            what,
            staging: Some(staging),
            submitted: AtomicBool::new(false),
            in_flight: AtomicUsize::new(0),
        })
    }

    fn stage_direct(&self, what: T) -> Arc<Staged<T>> {
        Arc::new(Staged {
            what,
            staging: None,
            submitted: AtomicBool::new(false),
            in_flight: AtomicUsize::new(0),
        })
    }

    fn record(&self, cmd: VkCommandBuffer, staged: impl IntoIterator<Item = Arc<Staged<T>>>) {
        let mut recorded = self.recorded.lock().unwrap_or_else(|e| e.into_inner());
        recorded.entry(cmd).or_default().extend(staged);
        self.recorded_count.store(recorded.len(), Ordering::Release);
    }

    fn take(&self, cmds: &[VkCommandBuffer]) -> Vec<Arc<Staged<T>>> {
        if cmds.is_empty() || self.recorded_count.load(Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let mut recorded = self.recorded.lock().unwrap_or_else(|e| e.into_inner());
        let taken = cmds.iter().filter_map(|c| recorded.remove(c)).flatten().collect();
        self.recorded_count.store(recorded.len(), Ordering::Release);
        taken
    }

    fn recorded_on(&self, cmds: &[VkCommandBuffer]) -> bool {
        if cmds.is_empty() || self.recorded_count.load(Ordering::Acquire) == 0 {
            return false;
        }
        let recorded = self.recorded.lock().unwrap_or_else(|e| e.into_inner());
        cmds.iter().any(|c| recorded.contains_key(c))
    }

    /// Queues what `cmds` recorded to land once the card passes `point`; `image` is what a readback reads from, kept until then.
    fn submitted(
        &self,
        cmds: &[VkCommandBuffer],
        point: (VkSemaphore, u64),
        image: impl Fn(&T) -> Option<Arc<NativeImage>>,
    ) {
        if cmds.is_empty() || self.recorded_count.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut queued: Vec<Arc<Staged<T>>> = Vec::new();
        let mut overlapped_cmds: Vec<VkCommandBuffer> = Vec::new();
        {
            let recorded = self.recorded.lock().unwrap_or_else(|e| e.into_inner());
            for &c in cmds {
                if let Some(staged) = recorded.get(&c) {
                    let mut overlap = false;
                    for one in staged {
                        one.submitted.store(true, Ordering::Relaxed);
                        if one.in_flight.fetch_add(1, Ordering::AcqRel) > 0 && one.staging.is_some() {
                            overlap = true;
                        }
                        queued.push(Arc::clone(one));
                    }
                    if overlap {
                        overlapped_cmds.push(c);
                    }
                }
            }
        }
        if !overlapped_cmds.is_empty() {
            let prev = self.reexecs.fetch_add(overlapped_cmds.len() as u64, Ordering::Relaxed);
            if prev == 0 {
                tracing::warn!(
                    cmd = format_args!("{:#x}", overlapped_cmds[0]),
                    point = point.1,
                    readbacks = self.name,
                    "command list re-executed while the readbacks of an earlier execution have not drained, sharing one staging buffer (#1833)"
                );
            }
        }
        if queued.is_empty() {
            return;
        }
        let added = queued.len();
        let mut in_flight = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        in_flight.extend(queued.into_iter().map(|staged| InFlight {
            sem: point.0,
            point: point.1,
            _image: image(&staged.what),
            staged,
        }));
        self.in_flight_count.fetch_add(added, Ordering::SeqCst);
    }

    fn any_in_flight(&self) -> bool {
        self.in_flight_count.load(Ordering::SeqCst) != 0
    }

    /// Lands through `land`, which says how many it stored, every in-flight readback whose point `reached` says the card
    /// has passed. `in_flight_count` stays up until `land` returns, so no caller of `drain_completed` takes the
    /// nothing-in-flight path while this thread is still writing (#1260 NV08a).
    fn drain(
        &self,
        mut reached: impl FnMut(VkSemaphore, u64) -> bool,
        land: impl FnOnce(&[InFlight<T>]) -> usize,
    ) -> usize {
        if !self.any_in_flight() {
            return 0;
        }
        let serial = self.drain.lock().unwrap_or_else(|e| e.into_inner());
        let ready = take_ready(&mut self.in_flight.lock().unwrap_or_else(|e| e.into_inner()), |item| {
            reached(item.sem, item.point)
        });
        let landed = land(&ready);
        for item in &ready {
            item.staged.in_flight.fetch_sub(1, Ordering::AcqRel);
        }
        if !ready.is_empty() {
            self.in_flight_count.fetch_sub(ready.len(), Ordering::Release);
        }
        drop(serial);
        drop(ready);
        landed
    }

    /// Removes every in-flight entry naming `sem` unconditionally, bypassing `take_ready`'s
    /// per-VA FIFO blocking so dropping a test semaphore cannot leave its handle queued behind
    /// another semaphore's entry on the same VA.
    #[cfg(test)]
    fn purge_semaphore(&self, sem: VkSemaphore) {
        let serial = self.drain.lock().unwrap_or_else(|e| e.into_inner());
        let mut removed = Vec::new();
        {
            let mut in_flight = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
            let mut i = 0;
            while i < in_flight.len() {
                if in_flight[i].sem == sem {
                    removed.push(in_flight.remove(i).unwrap());
                } else {
                    i += 1;
                }
            }
        }
        for item in &removed {
            item.staged.in_flight.fetch_sub(1, Ordering::AcqRel);
        }
        if !removed.is_empty() {
            self.in_flight_count.fetch_sub(removed.len(), Ordering::Release);
        }
        drop(serial);
        drop(removed);
    }
}

type Land = Box<dyn FnOnce(&[u8]) + Send>;

struct Capture {
    pending: Mutex<Option<Land>>,
    bytes: u64,
}

impl Lands for Capture {
    fn lands(&self, each: &mut dyn FnMut(u64, u64)) {
        each(0, 1);
    }
}

static FRAMES: Readbacks<Capture> = Readbacks::new("captured images", Usage::Readback);
static COPIES: Readbacks<TargetCopy> = Readbacks::new("target copies", Usage::Readback);
static VALUES: Readbacks<Vec<ValueSpan>> = Readbacks::new("value writes", Usage::Values);

pub(super) fn count_reuse(hit: bool) {
    tally(if hit { &POOL_HITS } else { &POOL_MISSES }, 1);
}

static TARGET_COUNT: AtomicUsize = AtomicUsize::new(0);
static NEXT_TARGET_SEQ: AtomicU64 = AtomicU64::new(1);
static TARGETS: LazyLock<Mutex<HashMap<VkImage, RegisteredTarget>>> = LazyLock::new(Mutex::default);
static LOGGED_TARGETS: LazyLock<Mutex<HashSet<LoggedTarget>>> = LazyLock::new(Mutex::default);

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct LoggedTarget {
    va: u64,
    width: u32,
    height: u32,
    format: u32,
    flags: u32,
}
static LAST_REPORT_AT: LazyLock<Mutex<Option<std::time::Instant>>> = LazyLock::new(Mutex::default);


static COPIES_RECORDED: AtomicU64 = AtomicU64::new(0);
static COPIES_STRAIGHT: AtomicU64 = AtomicU64::new(0);
static COPIES_DRAINED: AtomicU64 = AtomicU64::new(0);
static COPIES_SKIPPED_UNMAPPED: AtomicU64 = AtomicU64::new(0);
static COPIES_DISPATCH_NO_BARRIER: AtomicU64 = AtomicU64::new(0);
static UAV_RANGES_CUT: AtomicU64 = AtomicU64::new(0);
static POOL_HITS: AtomicU64 = AtomicU64::new(0);
static POOL_MISSES: AtomicU64 = AtomicU64::new(0);

fn tally(counter: &AtomicU64, n: u64) {
    if cfg!(feature = "diagnostics") {
        counter.fetch_add(n, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn has_targets() -> bool {
    TARGET_COUNT.load(Ordering::Acquire) != 0
}

pub(crate) fn note_uav_range_cut(param: usize, declared: u32, cap: u32) {
    let prev = UAV_RANGES_CUT.fetch_add(1, Ordering::Relaxed);
    if prev == 0 {
        tracing::info!(
            param,
            declared,
            cap,
            "compute UAV descriptor range exceeded readback walk cap; uav ranges cut (#1260 NV08a)"
        );
    }
}

pub(crate) fn report() {
    if !cfg!(feature = "diagnostics") {
        return;
    }
    report_values();
    if NEXT_TARGET_SEQ.load(Ordering::Relaxed) == 1 {
        return;
    }
    let now = std::time::Instant::now();
    {
        let mut last = LAST_REPORT_AT.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(prev) = *last
            && now.duration_since(prev) < std::time::Duration::from_secs(10)
        {
            return;
        }
        *last = Some(now);
    }
    let targets = TARGET_COUNT.load(Ordering::Relaxed);
    let recorded = COPIES_RECORDED.load(Ordering::Relaxed);
    let drained = COPIES_DRAINED.load(Ordering::Relaxed);
    let skipped = COPIES_SKIPPED_UNMAPPED.load(Ordering::Relaxed);
    let dispatch_only = COPIES_DISPATCH_NO_BARRIER.load(Ordering::Relaxed);
    let concurrent_reexecs = COPIES.reexecs.load(Ordering::Relaxed);
    let cut = UAV_RANGES_CUT.load(Ordering::Relaxed);
    let hits = POOL_HITS.load(Ordering::Relaxed);
    let misses = POOL_MISSES.load(Ordering::Relaxed);
    tracing::info!(
        targets,
        copies_recorded = recorded,
        copies_straight = COPIES_STRAIGHT.load(Ordering::Relaxed),
        copies_drained = drained,
        copies_skipped_unmapped = skipped,
        copies_only_from_dispatch_marking = dispatch_only,
        concurrent_reexecs,
        uav_ranges_cut = cut,
        pool_hits = hits,
        pool_misses = misses,
        "readback stats: targets={targets} copies_recorded={recorded} copies_drained={drained} copies_skipped_unmapped={skipped} copies only from dispatch marking={dispatch_only} concurrent_reexecs={concurrent_reexecs} uav ranges cut={cut} pool_hits={hits} pool_misses={misses} (#1260 NV08a)"
    );
}

pub(crate) fn register(
    image: &Arc<NativeImage>,
    va: u64,
    room: u64,
    desc: &ResourceDesc,
    layout: ConsoleLinearLayout,
) -> Result<(), &'static str> {
    register_target(image, va, room, desc, layout, false)
}

/// Registers the phone's photo target, whose packed rows the card copies straight into title memory
/// through the identity buffer (`um::identity_buffer_at`), with no staging.
pub(crate) fn register_phone_photo(
    image: &Arc<NativeImage>,
    va: u64,
    room: u64,
    desc: &ResourceDesc,
    layout: ConsoleLinearLayout,
) -> Result<(), &'static str> {
    register_target(image, va, room, desc, layout, true)
}

fn register_target(
    image: &Arc<NativeImage>,
    va: u64,
    room: u64,
    desc: &ResourceDesc,
    layout: ConsoleLinearLayout,
    direct: bool,
) -> Result<(), &'static str> {
    if va == 0 {
        return Err("target virtual address is null");
    }
    if layout.copy_bytes > room {
        return Err("console-linear footprint exceeds target room");
    }
    if image.effective_usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT == 0 {
        return Err("target image lacks VK_IMAGE_USAGE_TRANSFER_SRC_BIT");
    }
    let handle = image.image;
    let entry = RegisteredTarget {
        seq: NEXT_TARGET_SEQ.fetch_add(1, Ordering::Relaxed),
        va,
        format: desc.format,
        flags: desc.flags,
        layout,
        image: Arc::downgrade(image),
        direct,
        audited: 0,
        missed: false,
        kept: None,
        retired: false,
    };
    {
        let mut targets = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
        targets.insert(handle, entry);
        TARGET_COUNT.store(targets.len(), Ordering::Release);
    }
    if !direct {
        let mut logged = LOGGED_TARGETS.lock().unwrap_or_else(|e| e.into_inner());
        if logged.insert(LoggedTarget { va, width: layout.width, height: layout.height, format: desc.format, flags: desc.flags }) {
            tracing::info!(
                va = format_args!("{va:#x}"),
                width = layout.width,
                height = layout.height,
                format = desc.format,
                flags = format_args!("{:#x}", desc.flags),
                pitch_bytes = layout.pitch_bytes,
                copy_bytes = layout.copy_bytes,
                "registered console-linear readback for a target with a separate allocation"
            );
        }
    }
    Ok(())
}

#[inline]
pub(crate) fn unregister(image: VkImage) {
    if image == 0 || TARGET_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut targets = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    if targets.remove(&image).is_some() {
        TARGET_COUNT.store(targets.len(), Ordering::Release);
    }
}

/// Marks whether a target's texture has given up its image (released or retired), though the image
/// may still live on while earlier lists use it. A retired target is no longer returned by VA or
/// global UAV scans, so its rows cannot overwrite a new surface at the same address; lists that
/// already marked it still copy it.
pub(crate) fn set_retired(image: VkImage, retired: bool) {
    if image == 0 || TARGET_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    if let Some(target) = TARGETS.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&image) {
        target.retired = retired;
    }
}

pub(crate) fn retired(image: VkImage) {
    set_retired(image, true);
}

pub(crate) fn image_for_uav_descriptor(words: &[u32; 8]) -> Option<VkImage> {
    if words.iter().all(|&w| w == 0) || TARGET_COUNT.load(Ordering::Acquire) == 0 {
        return None;
    }
    match super::release_slots::exact_view(words) {
        Some((va, _, 0)) => image_at_va(va),
        Some((_, _, id)) => super::slot_map::live_image(id).filter(|&image| is_target(image)),
        None => image_at_va(super::descriptors::native::decode_tsharp_base_va([words[0], words[1]])),
    }
}

#[inline]
pub(crate) fn is_target(image: VkImage) -> bool {
    if image == 0 || TARGET_COUNT.load(Ordering::Acquire) == 0 {
        return false;
    }
    TARGETS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(&image)
}

pub(crate) fn image_at_va(va: u64) -> Option<VkImage> {
    if va == 0 || TARGET_COUNT.load(Ordering::Acquire) == 0 {
        return None;
    }
    let targets = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    targets
        .iter()
        .filter(|(_, t)| t.va == va && !t.retired && t.image.strong_count() > 0)
        .max_by_key(|(_, t)| t.seq)
        .map(|(&img, _)| img)
}

pub(crate) fn uav_targets() -> Vec<VkImage> {
    if TARGET_COUNT.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let targets = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    targets
        .iter()
        .filter(|(_, t)| (t.flags & 0x4) != 0 && !t.retired && t.image.strong_count() > 0)
        .map(|(&img, _)| img)
        .collect()
}

/// Whether the card may write a target's rows to the title's memory itself. Not where something else has to hear of the
/// write: another texture there, or a copy in RAM that the title reads.
fn written_straight(va: u64, len: u64, image: &NativeImage) -> bool {
    crate::um::shared()
        && crate::um::holds(va as usize, len as usize)
        && !super::textures::fills_another(va, len, image)
        && !pengvin_linux::mem::far::covers(va as usize, len as usize)
}

const AUDITS: usize = 2;

fn audited(targets: &mut HashMap<VkImage, RegisteredTarget>, seen: &[VkImage]) -> Vec<(RegisteredTarget, Arc<NativeImage>, bool)> {
    static TURN: AtomicU64 = AtomicU64::new(1);
    for target in targets.values_mut() {
        if !target.retired && !target.missed && target.kept.as_ref().is_some_and(|kept| kept.told()) {
            unrecognized(target);
        }
    }
    let mut due: Vec<_> = targets
        .iter()
        .filter(|(image, t)| t.flags & 0x4 != 0 && !t.retired && !seen.contains(image) && t.image.strong_count() > 0)
        .map(|(&image, t)| (!t.missed, t.audited, image))
        .collect();
    due.sort_unstable();
    let missed = due.iter().take_while(|d| !d.0).count();
    due.truncate(missed + AUDITS);
    due.into_iter()
        .filter_map(|(audit, _, image)| {
            let target = targets.get_mut(&image)?;
            let known = std::mem::replace(&mut target.audited, TURN.fetch_add(1, Ordering::Relaxed)) != 0;
            Some((target.clone(), target.image.upgrade()?, audit && known))
        })
        .collect()
}

fn check_audit(copy: &TargetCopy, src: &[u8]) {
    let total = copy.layout.copy_bytes as usize;
    let Ok(pinned) = pengvin_linux::mem::pin(copy.va as usize, total, pengvin_linux::mem::Access::Read) else {
        return;
    };
    let held = unsafe { std::slice::from_raw_parts(copy.va as *const u8, total) };
    let row = copy.layout.width as usize * copy.layout.element_bytes as usize;
    let pitch = copy.layout.pitch_bytes as usize;
    let same = (0..copy.layout.height as usize).map(|y| y * pitch).all(|at| held[at..at + row] == src[at..at + row]);
    drop(pinned);
    if same {
        return;
    }
    let Some(image) = copy.image.upgrade() else { return };
    let mut targets = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(target) = targets.get_mut(&image.image)
        && !target.missed
    {
        unrecognized(target);
    }
}

fn unrecognized(target: &mut RegisteredTarget) {
    target.missed = true;
    tracing::warn!(
        va = format_args!("{:#x}", target.va),
        width = target.layout.width,
        height = target.layout.height,
        format = target.format,
        "a linear target changed without a write its lists showed: it is copied back at every barrier from now on"
    );
}

fn uncompared(image: VkImage) {
    if let Some(target) = TARGETS.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&image) {
        target.missed = true;
    }
}

fn kept_of(image: VkImage, wanted: bool, make: impl FnOnce() -> Option<Arc<Kept>>) -> Option<Arc<Kept>> {
    let held = |keep: Option<Option<Arc<Kept>>>| {
        let mut targets = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
        let target = targets.get_mut(&image)?;
        if let Some(keep) = keep {
            target.kept = keep;
        }
        target.kept.clone()
    };
    if !wanted {
        return held(Some(None));
    }
    held(None).or_else(|| held(Some(make())))
}

pub(super) fn memory_of(image: VkImage) -> Option<(u64, u64)> {
    let targets = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    targets.get(&image).map(|target| (target.va, target.va.saturating_add(target.layout.copy_bytes)))
}

pub(crate) fn record_copies_marked_for_cmd(
    vk: &'static VkBackend,
    cmd: VkCommandBuffer,
    images: &[(VkImage, bool)],
    audit: bool,
    compute: bool,
    known: &[VkImage],
) -> usize {
    if cmd == 0 || (images.is_empty() && !audit) || TARGET_COUNT.load(Ordering::Acquire) == 0 {
        return 0;
    }

    let audited_here = audit;
    let mut resolved: Vec<(RegisteredTarget, Arc<NativeImage>, bool)> = Vec::new();
    let mut audits = Vec::new();
    let mut seen: Vec<VkImage> = Vec::with_capacity(images.len());
    {
        let mut targets = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
        for &(img, dispatch_only) in images {
            if img == 0 || seen.contains(&img) {
                continue;
            }
            seen.push(img);
            match targets.get(&img).map(|t| (t.clone(), t.image.upgrade())) {
                Some((t, Some(arc))) => resolved.push((t, arc, dispatch_only)),
                Some((_, None)) => {
                    targets.remove(&img);
                }
                None => {}
            }
        }
        if audit {
            audits = audited(&mut targets, &seen);
        }
        TARGET_COUNT.store(targets.len(), Ordering::Release);
    }
    if resolved.is_empty() && audits.is_empty() {
        return 0;
    }
    let resolved = resolved
        .into_iter()
        .map(|(target, image, dispatch_only)| (target, image, dispatch_only, false))
        .chain(audits.into_iter().map(|(target, image, audit)| (target, image, false, audit)));

    enum CopyDest {
        Staged,
        Direct { buffer: u64, offset: u64 },
    }

    let mut pending = Vec::new();
    let mut targets_to_copy = Vec::new();
    let mut recorded_dispatch_only = 0u64;
    let mut straight = Vec::new();
    for (target, arc, dispatch_only, audit) in resolved {
        if written_straight(target.va, target.layout.copy_bytes, &arc) {
            if compute || !audit {
                straight.push((target, arc, audit));
            }
            continue;
        }
        if target.kept.is_some() {
            kept_of(arc.image, false, || None);
        }
        let (staged, dest) = if target.direct {
            let Some((buffer, offset)) = crate::um::identity_buffer_at(target.va, target.layout.copy_bytes) else {
                tracing::warn!(
                    va = format_args!("{:#x}", target.va),
                    "phone photo: no card buffer over its title memory; the photo stays as drawn"
                );
                continue;
            };
            (
                COPIES.stage_direct(TargetCopy {
                    va: target.va,
                    layout: target.layout,
                    image: Arc::downgrade(&arc),
                    audit: false,
                }),
                CopyDest::Direct { buffer, offset },
            )
        } else {
            let Some(staging) = COPIES.pool.take(vk.ctx, target.layout.buffer_bytes) else {
                tracing::warn!(
                    va = format_args!("{:#x}", target.va),
                    bytes = target.layout.buffer_bytes,
                    format = target.format,
                    "failed to allocate staging buffer for console-linear readback"
                );
                continue;
            };
            (
                COPIES.stage(
                    TargetCopy {
                        va: target.va,
                        layout: target.layout,
                        image: Arc::downgrade(&arc),
                        audit,
                    },
                    staging,
                ),
                CopyDest::Staged,
            )
        };
        if dispatch_only {
            recorded_dispatch_only += 1;
        }
        pending.push(staged);
        targets_to_copy.push((arc, dest));
    }
    if pending.is_empty() && straight.is_empty() {
        return 0;
    }

    let only_changed = COPY_CHANGED_ROWS.on();
    let compared = compute && (only_changed || audited_here || super::list::EXACT_READBACKS.on());
    let straight: Vec<_> = straight
        .into_iter()
        .map(|(target, image, audit)| {
            let kept = if compared || target.kept.is_some() {
                kept_of(image.image, compared, || Kept::of(vk, &image, &target.layout))
            } else {
                None
            };
            (target, image, kept, audit)
        })
        .collect();
    if straight.iter().any(|(_, _, kept, _)| kept.is_some()) {
        around_compare(vk, cmd, true);
    } else {
        before_copy(vk, cmd);
    }

    let mut given = Vec::new();
    for (target, image, kept, audit) in straight {
        let layout = target.layout;
        if let Some(kept) = kept {
            let all = !audit && (!only_changed || known.contains(&image.image));
            if kept.record(vk, cmd, &image, &layout, crate::um::to_gpu_va(target.va), all, audit) {
                given.push(Arc::clone(&kept));
                super::sync::hold(cmd, (image, kept));
                tally(&COPIES_STRAIGHT, 1);
                continue;
            }
            kept_of(image.image, false, || None);
        }
        if compute && audited_here && !seen.contains(&image.image) {
            uncompared(image.image);
        }
        let region = VkDeviceMemoryImageCopy {
            sType: VK_STRUCTURE_TYPE_DEVICE_MEMORY_IMAGE_COPY_KHR,
            pNext: std::ptr::null(),
            range: VkDeviceAddressRange { address: crate::um::to_gpu_va(target.va), size: layout.copy_bytes },
            flags: TITLE_ADDRESS,
            rowLength: layout.pitch_texels,
            imageHeight: layout.height,
            subresource: VkImageSubresourceLayers::single(VK_IMAGE_ASPECT_COLOR_BIT, 0, 0),
            layout: VK_IMAGE_LAYOUT_GENERAL,
            offset: VkOffset3D { x: 0, y: 0, z: 0 },
            extent: VkExtent3D { width: layout.width, height: layout.height, depth: 1 },
        };
        super::list::copy_memory_image(vk, cmd, image.image, &[region], false);
        super::sync::hold(cmd, image);
        tally(&COPIES_STRAIGHT, 1);
    }

    for (item, (img, dest)) in pending.iter().zip(&targets_to_copy) {
        let layout = item.what.layout;
        let layers = VkImageSubresourceLayers::single(VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
        let (buffer, offset) = match *dest {
            CopyDest::Staged => (item.staging.as_ref().unwrap().buffer, 0),
            CopyDest::Direct { buffer, offset } => {
                static SAID: AtomicBool = AtomicBool::new(false);
                if !SAID.swap(true, Ordering::Relaxed) {
                    tracing::info!(
                        va = format_args!("{:#x}", item.what.va),
                        offset,
                        "phone photo: copied by the card into its title memory, rows packed"
                    );
                }
                (buffer, offset)
            }
        };
        let region = VkBufferImageCopy2 {
            bufferRowLength: layout.pitch_texels,
            bufferImageHeight: layout.height,
            ..VkBufferImageCopy2::packed(offset, layers, [layout.width, layout.height, 1])
        };
        // SAFETY: `cmd` is recording outside a render pass; `img` is alive in
        // `VK_IMAGE_LAYOUT_GENERAL` with `TRANSFER_SRC_BIT`, and `buffer` holds at least
        // `layout.copy_bytes` (or `layout.buffer_bytes` for staging) from `offset` with
        // `TRANSFER_DST_BIT`.
        unsafe { vk.ctx.image_to_buffer(cmd, (img.image, VK_IMAGE_LAYOUT_GENERAL), buffer, &[region]) };
    }
    drop(targets_to_copy);

    if given.is_empty() {
        after_copy(vk, cmd);
    } else {
        around_compare(vk, cmd, false);
        GIVEN.record(cmd, given);
    }

    let count = pending.len();
    tally(&COPIES_RECORDED, count as u64);
    if recorded_dispatch_only > 0 {
        tally(&COPIES_DISPATCH_NO_BARRIER, recorded_dispatch_only);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::info!(
                copies_only_from_dispatch_marking = recorded_dispatch_only,
                "console-linear UAV target readback recorded only from dispatch marking (#1260 NV08a)"
            );
        });
    }
    COPIES.record(cmd, pending);
    count
}

pub(crate) fn capture(
    vk: &VkBackend, cmd: VkCommandBuffer, bytes: usize, land: Land,
    images: &[(VkImage, usize, u32, [u32; 2])],
) -> bool {
    let Some(staging) = FRAMES.pool.take(vk.ctx, bytes as u64) else { return false };
    before_copy(vk, cmd);
    capture_images(vk.ctx, cmd, staging.buffer, images);
    after_copy(vk, cmd);
    let capture = Capture { pending: Mutex::new(Some(land)), bytes: bytes as u64 };
    FRAMES.record(cmd, [FRAMES.stage(capture, staging)]);
    true
}

fn around_compare(vk: &VkBackend, cmd: VkCommandBuffer, before: bool) {
    if before {
        super::pass_time::inner(cmd, super::pass_time::Inner::Readbacks);
    }
    let all = (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    let copies = (
        VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_TRANSFER_READ_BIT
            | VK_ACCESS_2_TRANSFER_WRITE_BIT
            | VK_ACCESS_2_SHADER_READ_BIT
            | VK_ACCESS_2_SHADER_WRITE_BIT,
    );
    let host = (all.0 | VK_PIPELINE_STAGE_2_HOST_BIT, all.1 | VK_ACCESS_2_HOST_READ_BIT);
    unsafe { if before { vk.ctx.order(cmd, all, copies) } else { vk.ctx.order(cmd, copies, host) } }
}

pub(crate) fn submitting(cmds: &[VkCommandBuffer]) {
    if FRAMES.recorded_count.load(Ordering::Acquire) == 0 {
        return;
    }
    let recorded = FRAMES.recorded.lock().unwrap_or_else(|e| e.into_inner());
    for frame in cmds.iter().filter_map(|cmd| recorded.get(cmd)).flatten() {
        if frame.submitted.swap(true, Ordering::AcqRel) {
            frame.what.pending.lock().unwrap_or_else(|e| e.into_inner()).take();
        }
    }
}

fn before_copy(vk: &VkBackend, cmd: VkCommandBuffer) {
    super::pass_time::inner(cmd, super::pass_time::Inner::Readbacks);
    unsafe {
        vk.ctx.order(
            cmd,
            (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT),
            (VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT),
        )
    }
}

fn after_copy(vk: &VkBackend, cmd: VkCommandBuffer) {
    unsafe {
        vk.ctx.order(
            cmd,
            (VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT),
            (
                VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                VK_ACCESS_2_HOST_READ_BIT | if crate::um::shared() { VK_ACCESS_2_MEMORY_READ_BIT } else { 0 },
            ),
        )
    }
}

pub(crate) struct DiscardedReadbacks {
    _copies: Vec<Arc<Staged<TargetCopy>>>,
    _frames: Vec<Arc<Staged<Capture>>>,
    _given: Vec<Arc<Kept>>,
    values: Vec<Arc<Staged<Vec<ValueSpan>>>>,
}

impl DiscardedReadbacks {
    pub(crate) fn is_empty(&self) -> bool {
        self.values.is_empty() && self._copies.is_empty() && self._frames.is_empty() && self._given.is_empty()
    }
}

impl Drop for DiscardedReadbacks {
    fn drop(&mut self) {
        for values in self.values.drain(..) {
            if !values.submitted.load(Ordering::Relaxed) {
                tally(&VALUE_SPANS_DISCARDED, values.what.len() as u64);
            }
        }
    }
}

pub(crate) fn take_discarded_cmds(cmds: &[VkCommandBuffer]) -> DiscardedReadbacks {
    DiscardedReadbacks { values: VALUES.take(cmds), _copies: COPIES.take(cmds), _frames: FRAMES.take(cmds), _given: GIVEN.take(cmds) }
}

pub(crate) fn recorded_on(cmds: &[VkCommandBuffer]) -> bool {
    VALUES.recorded_on(cmds) || COPIES.recorded_on(cmds) || FRAMES.recorded_on(cmds)
}

#[derive(Default)]
struct Given {
    lists: Mutex<HashMap<VkCommandBuffer, Vec<Arc<Kept>>>>,
    count: AtomicUsize,
}

static GIVEN: LazyLock<Given> = LazyLock::new(Given::default);

impl Given {
    fn record(&self, cmd: VkCommandBuffer, kept: Vec<Arc<Kept>>) {
        let mut lists = self.lists.lock().unwrap_or_else(|e| e.into_inner());
        lists.insert(cmd, kept);
        self.count.store(lists.len(), Ordering::Release);
    }

    fn take(&self, cmds: &[VkCommandBuffer]) -> Vec<Arc<Kept>> {
        if self.count.load(Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let mut lists = self.lists.lock().unwrap_or_else(|e| e.into_inner());
        let taken = cmds.iter().filter_map(|cmd| lists.remove(cmd)).flatten().collect();
        self.count.store(lists.len(), Ordering::Release);
        taken
    }

    fn sent(&self, cmds: &[VkCommandBuffer]) {
        if self.count.load(Ordering::Acquire) == 0 {
            return;
        }
        let lists = self.lists.lock().unwrap_or_else(|e| e.into_inner());
        cmds.iter().filter_map(|cmd| lists.get(cmd)).flatten().for_each(|kept| kept.sent());
    }
}

pub(crate) fn on_submitted(cmds: &[VkCommandBuffer], point: (VkSemaphore, u64)) {
    GIVEN.sent(cmds);
    FRAMES.submitted(cmds, point, |_| None);
    VALUES.submitted(cmds, point, |_| None);
    COPIES.submitted(cmds, point, |copy| copy.image.upgrade());
}

fn copy_linear_rows(src: &[u8], dst: &mut [u8], layout: ConsoleLinearLayout) {
    let row_bytes = layout.width as usize * layout.element_bytes as usize;
    let pitch = layout.pitch_bytes as usize;
    let height = layout.height as usize;
    if row_bytes == pitch {
        let total = height * pitch;
        dst[..total].copy_from_slice(&src[..total]);
        return;
    }
    for y in 0..height {
        let off = y * pitch;
        dst[off..off + row_bytes].copy_from_slice(&src[off..off + row_bytes]);
    }
}

fn write_to_title_ram(va: u64, layout: ConsoleLinearLayout, src: &[u8]) -> bool {
    let total = layout.copy_bytes as usize;
    let Ok(pinned) = pengvin_linux::mem::pin(va as usize, total, pengvin_linux::mem::Access::ReadWrite) else {
        return false;
    };
    let tight = layout.copy_bytes == layout.buffer_bytes;
    // Compare before opening so an identical readback does not dirty watched pages for the feed.
    // Shared memory has no feed, and may be the card's, which the CPU reads far too slowly.
    // The title's own write watch must still observe same-value stores.
    if tight
        && !crate::um::shared()
        && pengvin_linux::mem::reservation(va as usize).is_some_and(|held| {
            (va as usize)
                .checked_add(total)
                .is_some_and(|end| end <= held.range.end)
                && !pengvin_win32::watch::title_watches_shell(held.shell)
        })
    {
        // SAFETY: the pin covers the readable destination until the comparison is complete.
        let current = unsafe { std::slice::from_raw_parts(va as *const u8, total) };
        if current == &src[..total] {
            return true;
        }
    }
    // Opening padded rows could mark pages that contain only padding as dirty.
    let opened = tight.then(|| pengvin_linux::mem::dirty::open(va as usize, total));
    // SAFETY: the pin holds `[va, va + total)` mapped read-write until it drops, and
    // `copy_linear_rows` writes only the exact console-linear pixel rows within `total` bytes.
    let dst = unsafe { std::slice::from_raw_parts_mut(va as *mut u8, total) };
    copy_linear_rows(src, dst, layout);
    drop(opened);
    drop(pinned);
    true
}

#[inline]
pub(crate) fn drain_completed() {
    if !COPIES.any_in_flight() && !needs_reaper() {
        return;
    }
    let Some(vk) = backend::get() else {
        return;
    };
    let reached = |sem, target| vk.semaphore_value(sem) >= target;
    drain_values_with(reached, store_batch_in_title_ram);
    drain_with(reached, write_to_title_ram);
    drain_frames(reached);
}

fn drain_frames(reached: impl FnMut(VkSemaphore, u64) -> bool) {
    FRAMES.drain(reached, |ready| {
        for item in ready {
            let mut pending = item.staged.what.pending.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(land) = pending.take()
                && let Some(pixels) = item.bytes(0, item.staged.what.bytes)
            {
                land(pixels);
            }
        }
        ready.len()
    });
}

fn drain_with(
    reached: impl FnMut(VkSemaphore, u64) -> bool,
    mut write_rows: impl FnMut(u64, ConsoleLinearLayout, &[u8]) -> bool,
) -> usize {
    COPIES.drain(reached, |ready| {
        let mut drained = 0;
        for item in ready {
            let copy = &item.staged.what;
            if let Some(src) = item.bytes(0, copy.layout.copy_bytes) {
                if super::readback_probe::active() && let Some(image) = copy.image.upgrade() {
                    super::readback_probe::record(copy.va, image.image, copy.layout, src);
                }
                if copy.audit {
                    check_audit(copy, src);
                }
                if write_rows(copy.va, copy.layout, src) {
                    tally(&COPIES_DRAINED, 1);
                    drained += 1;
                } else {
                    tally(&COPIES_SKIPPED_UNMAPPED, 1);
                }
            }
        }
        drained
    })
}

// What the title has the card write as a value into its memory (markers, the card's clock, query answers) on hosts whose card writes never reach title RAM: one copy per merged range at Close, stored at the title addresses once the submission's point is reached, before any fence of it is published.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ValueSpan {
    va: u64,
    offset: u64,
    len: u64,
}

static VALUE_SPANS_RECORDED: AtomicU64 = AtomicU64::new(0);
static VALUE_SPANS_STORED: AtomicU64 = AtomicU64::new(0);
static VALUE_SPANS_UNSTORED: AtomicU64 = AtomicU64::new(0);
static VALUE_SPANS_DISCARDED: AtomicU64 = AtomicU64::new(0);
static VALUE_STAGING_FAILED: AtomicU64 = AtomicU64::new(0);
static VALUES_LAST_REPORT_AT: LazyLock<Mutex<Option<std::time::Instant>>> = LazyLock::new(Mutex::default);

#[inline]
pub(crate) fn values_copied() -> bool {
    static COPIED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if let Some(&copied) = COPIED.get() {
        return copied;
    }
    let Some(vk) = backend::get() else {
        return false;
    };
    *COPIED.get_or_init(|| {
        let copied = !vk.ctx.host().provider.shows_device_memory && !crate::um::shared();
        if copied {
            tracing::info!("value writes (markers, the card's clock, query answers) are copied back and stored in title RAM when their submission has run: this host does not show the card's memory at the title's addresses (#1592 D16)");
        }
        copied
    })
}

fn merge_value_ranges(ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut sorted: Vec<(u64, u64)> = ranges.iter().copied().filter(|&(va, len)| va != 0 && len != 0).collect();
    sorted.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(sorted.len());
    for (va, len) in sorted {
        let end = va.saturating_add(len);
        if let Some(last) = merged.last_mut()
            && va <= last.0 + last.1
        {
            last.1 = last.1.max(end - last.0);
            continue;
        }
        merged.push((va, end - va));
    }
    merged
}

fn value_spans(merged: &[(u64, u64)]) -> (Vec<ValueSpan>, u64) {
    let mut offset = 0u64;
    let spans = merged
        .iter()
        .map(|&(va, len)| {
            let span = ValueSpan { va, offset, len };
            offset += len.next_multiple_of(8);
            span
        })
        .collect();
    (spans, offset)
}

pub(crate) fn record_values_for_cmd(vk: &VkBackend, cmd: VkCommandBuffer, ranges: &[(u64, u64)]) -> usize {
    if cmd == 0 || ranges.is_empty() {
        return 0;
    }
    let merged = merge_value_ranges(ranges);
    if merged.is_empty() {
        return 0;
    }
    let (spans, bytes) = value_spans(&merged);
    let Some(staging) = VALUES.pool.take(vk.ctx, bytes) else {
        if VALUE_STAGING_FAILED.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::warn!(bytes, spans = spans.len(), "no staging for value writes: this list's markers, clock and query answers do not reach title RAM (#1592 D16)");
        }
        return 0;
    };
    before_copy(vk, cmd);
    let regions: Vec<VkDeviceMemoryCopy> = spans
        .iter()
        .map(|span| VkDeviceMemoryCopy {
            sType: VK_STRUCTURE_TYPE_DEVICE_MEMORY_COPY_KHR,
            pNext: std::ptr::null(),
            src: VkDeviceAddressRange { address: crate::um::to_gpu_va(span.va), size: span.len },
            srcFlags: TITLE_ADDRESS,
            dst: VkDeviceAddressRange { address: staging.device_address + span.offset, size: span.len },
            dstFlags: 0,
        })
        .collect();
    let info = VkCopyDeviceMemoryInfo {
        sType: VK_STRUCTURE_TYPE_COPY_DEVICE_MEMORY_INFO_KHR,
        pNext: std::ptr::null(),
        regionCount: regions.len() as u32,
        regions: regions.as_ptr(),
    };
    // SAFETY: `cmd` is recording outside rendering; every source is a title range the list wrote,
    // and every destination lies inside `staging` (`value_spans` sized it).
    unsafe { (vk.fns.cmd_copy_memory)(cmd, &info) };
    after_copy(vk, cmd);
    let count = spans.len();
    tally(&VALUE_SPANS_RECORDED, count as u64);
    VALUES.record(cmd, [VALUES.stage(spans, staging)]);
    count
}

pub(crate) fn needs_reaper() -> bool {
    VALUES.any_in_flight() || FRAMES.any_in_flight()
}

fn store_batch_in_title_ram(batch: &[(u64, &[u8])]) -> Vec<bool> {
    let Some(provider) = backend::get().and_then(|vk| vk.ctx.title_provider().ok()) else {
        return vec![false; batch.len()];
    };
    provider
        .card_wrote_batch(batch)
        .into_iter()
        .zip(batch)
        .map(|(res, &(va, src))| match res {
            Ok(wrote) => wrote == src.len() as u64,
            Err(result) => {
                static SEEN: std::sync::Once = std::sync::Once::new();
                SEEN.call_once(|| {
                    tracing::warn!(
                        result,
                        va = format_args!("{va:#x}"),
                        "a value the card wrote could not be stored in title RAM (#1592 D16)"
                    );
                });
                false
            }
        })
        .collect()
}

/// Stores every in-flight value batch whose point is reached, in one call of `store_batch`.
fn drain_values_with(
    reached: impl FnMut(VkSemaphore, u64) -> bool,
    store_batch: impl FnOnce(&[(u64, &[u8])]) -> Vec<bool>,
) -> usize {
    VALUES.drain(reached, |ready| {
        let mut batch: Vec<(u64, &[u8])> = Vec::new();
        for item in ready {
            for span in &item.staged.what {
                if let Some(src) = item.bytes(span.offset, span.len) {
                    batch.push((span.va, src));
                }
            }
        }
        if batch.is_empty() {
            return 0;
        }
        let outcomes = store_batch(&batch);
        debug_assert_eq!(outcomes.len(), batch.len());
        let stored = outcomes.iter().filter(|&&ok| ok).count();
        tally(&VALUE_SPANS_STORED, stored as u64);
        tally(&VALUE_SPANS_UNSTORED, (outcomes.len() - stored) as u64);
        stored
    })
}

fn report_values() {
    let recorded = VALUE_SPANS_RECORDED.load(Ordering::Relaxed);
    if recorded == 0 {
        return;
    }
    let now = std::time::Instant::now();
    {
        let mut last = VALUES_LAST_REPORT_AT.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(prev) = *last
            && now.duration_since(prev) < std::time::Duration::from_secs(10)
        {
            return;
        }
        *last = Some(now);
    }
    let stored = VALUE_SPANS_STORED.load(Ordering::Relaxed);
    let unstored = VALUE_SPANS_UNSTORED.load(Ordering::Relaxed);
    let discarded = VALUE_SPANS_DISCARDED.load(Ordering::Relaxed);
    let staging_failed = VALUE_STAGING_FAILED.load(Ordering::Relaxed);
    let concurrent_reexecs = VALUES.reexecs.load(Ordering::Relaxed);
    tracing::info!(
        recorded,
        stored,
        unstored,
        discarded,
        staging_failed,
        concurrent_reexecs,
        "value writes stored in title RAM: recorded={recorded} stored={stored} unstored={unstored} discarded={discarded} staging_failed={staging_failed} concurrent_reexecs={concurrent_reexecs}; the rest are in flight (#1592 D16)"
    );
}

#[cfg(test)]
pub(crate) struct TestSemaphore(VkSemaphore);

#[cfg(test)]
impl TestSemaphore {
    /// A real Vulkan timeline semaphore at value 0.
    ///
    /// Tests that insert into the global `COPIES` / `VALUES` / `FRAMES` in-flight queues must not
    /// use made-up integers: once the Vulkan backend is initialized, the retirement reaper polls
    /// `drain_completed()` -> `vkGetSemaphoreCounterValue` on every queued handle.
    pub(crate) fn new() -> Self {
        let sem = crate::vk::VkContext::global()
            .unwrap()
            .create_timeline_semaphore(0)
            .unwrap();
        Self(sem)
    }

    pub(crate) fn handle(&self) -> VkSemaphore {
        self.0
    }
}

#[cfg(test)]
impl Drop for TestSemaphore {
    fn drop(&mut self) {
        // `purge_semaphore` holds `self.drain` and removes every entry naming `self.0`
        // regardless of per-VA FIFO order, so no reaper call can inspect `self.0` after
        // it is destroyed.
        COPIES.purge_semaphore(self.0);
        VALUES.purge_semaphore(self.0);
        FRAMES.purge_semaphore(self.0);
        if let Ok(ctx) = crate::vk::VkContext::global() {
            ctx.destroy_semaphore(self.0);
        }
    }
}

#[cfg(test)]
fn filled(pool: &'static Pool, bytes: &[u8]) -> Pooled {
    let buffer = pool.take(crate::vk::VkContext::global().unwrap(), bytes.len() as u64).unwrap();
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buffer.mapped, bytes.len()) };
    buffer
}

#[cfg(test)]
pub(crate) fn record_pair(cmd: VkCommandBuffer, copy_va: u64, val_va: u64) {
    let layout = ConsoleLinearLayout {
        width: 1, height: 1, element_bytes: 4, pitch_texels: 1, pitch_bytes: 4, copy_bytes: 4, buffer_bytes: 16,
    };
    let copy = TargetCopy { va: copy_va, layout, image: Weak::new(), audit: false };
    let values = vec![ValueSpan { va: val_va, offset: 0, len: 4 }];
    COPIES.record(cmd, [COPIES.stage(copy, filled(&COPIES.pool, &[0x55; 16]))]);
    VALUES.record(cmd, [VALUES.stage(values, filled(&VALUES.pool, &[0x77; 16]))]);
}

#[cfg(test)]
type Written = (u64, Vec<u8>);

#[cfg(test)]
pub(crate) fn drain_for_test(
    sem: VkSemaphore,
    point: u64,
) -> (Vec<Written>, Vec<Written>) {
    let mut copies = Vec::new();
    let mut vals = Vec::new();
    let drained = drain_with(
        |s, p| s == sem && p <= point,
        |va, _, src| {
            copies.push((va, src.to_vec()));
            true
        },
    );
    let stored = drain_values_with(
        |s, p| s == sem && p <= point,
        |spans| {
            for &(va, src) in spans {
                vals.push((va, src.to_vec()));
            }
            vec![true; spans.len()]
        },
    );
    assert_eq!(drained, copies.len());
    assert_eq!(stored, vals.len());
    (copies, vals)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One readback in flight at `(sem, point)`, as a submission of the list that recorded it leaves it.
    fn fly<T: Lands + 'static>(of: &'static Readbacks<T>, sem: VkSemaphore, point: u64, what: T, staging: Pooled) {
        let staged = of.stage(what, staging);
        staged.submitted.store(true, Ordering::Relaxed);
        staged.in_flight.store(1, Ordering::Relaxed);
        of.in_flight.lock().unwrap_or_else(|e| e.into_inner()).push_back(InFlight { sem, point, staged, _image: None });
        of.in_flight_count.fetch_add(1, Ordering::SeqCst);
    }

    #[test]
    fn partition_ready_preserves_per_va_fifo_when_older_write_is_pending() {
        struct At(u64, u64, u64, &'static str);
        impl Lands for At {
            fn lands(&self, each: &mut dyn FnMut(u64, u64)) {
                each(self.0, self.0 + 1);
            }
        }
        let names = |ready: Vec<At>| ready.into_iter().map(|r| r.3).collect::<Vec<_>>();
        let mut q = VecDeque::from([At(0x1000, 1, 10, "va1_old"), At(0x1000, 2, 1, "va1_new"), At(0x2000, 2, 1, "va2_ready")]);
        let ready1 = take_ready(&mut q, |at| at.1 == 2 && at.2 <= 1);
        assert_eq!(names(ready1), vec!["va2_ready"]);
        assert_eq!(q.len(), 2);

        let ready2 = take_ready(&mut q, |_| true);
        assert_eq!(names(ready2), vec!["va1_old", "va1_new"]);
        assert!(q.is_empty());
    }

    #[test]
    fn drain_keeps_in_flight_count_nonzero_until_rows_are_written() {
        use std::sync::mpsc;
        use std::time::Duration;

        let layout = ConsoleLinearLayout {
            width: 4,
            height: 2,
            element_bytes: 4,
            pitch_texels: 64,
            pitch_bytes: 256,
            copy_bytes: 256 + 16,
            buffer_bytes: 512,
        };
        let staging = filled(&COPIES.pool, &[0x5a; 512]);
        let sem = TestSemaphore::new();
        let handle = sem.handle();
        let test_va = 0x7777_0000u64;
        fly(&COPIES, handle, 1, TargetCopy { va: test_va, layout, image: Weak::new(), audit: false }, staging);

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let (written_tx, written_rx) = mpsc::channel();
        let rows_written = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let wrote = Arc::clone(&rows_written);
        let t1 = std::thread::spawn(move || {
            drain_with(
                |sem, pt| sem == handle && pt == 1,
                |va, l, src| {
                    assert_eq!(va, test_va);
                    entered_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    let mut dst = vec![0xCCu8; l.copy_bytes as usize];
                    copy_linear_rows(src, &mut dst, l);
                    wrote.store(true, Ordering::SeqCst);
                    written_tx.send(dst).unwrap();
                    true
                },
            )
        });

        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(
            COPIES.any_in_flight(),
            "the in-flight count dropped to 0 before rows finished writing"
        );

        assert!(
            matches!(COPIES.drain.try_lock(), Err(std::sync::TryLockError::WouldBlock)),
            "a second drain could pass while the first is still writing rows"
        );
        let (t2_done_tx, t2_done_rx) = mpsc::channel();
        let t2 = std::thread::spawn(move || {
            drain_with(|_, _| false, |_, _, _| false);
            t2_done_tx.send(rows_written.load(Ordering::SeqCst)).unwrap();
        });

        release_tx.send(()).unwrap();
        let dst = written_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(t1.join().unwrap(), 1);
        assert!(
            t2_done_rx.recv_timeout(Duration::from_secs(2)).unwrap(),
            "second thread returned before first thread finished writing rows"
        );
        t2.join().unwrap();

        assert!(dst[..16].iter().all(|&b| b == 0x5A));
        assert!(dst[16..256].iter().all(|&b| b == 0xCC));
        assert!(dst[256..272].iter().all(|&b| b == 0x5A));
    }

    #[test]
    fn values_are_stored_once_their_point_is_reached_and_never_an_older_over_a_newer() {
        let (x, y) = (0x5151_0000u64, 0x5151_1000u64);
        let (sem_a, sem_b) = (TestSemaphore::new(), TestSemaphore::new());
        let (a, b) = (sem_a.handle(), sem_b.handle());
        for (sem, point, va, byte) in [(a, 1, x, 1), (a, 2, x, 2), (b, 1, y, 3)] {
            let span = vec![ValueSpan { va, offset: 0, len: 4 }];
            fly(&VALUES, sem, point, span, filled(&VALUES.pool, &[byte; 8]));
        }
        let mut stores = Vec::new();
        let stored = drain_values_with(
            |sem, point| (sem, point) == (a, 2) || sem == b,
            |spans| {
                for &(va, src) in spans {
                    stores.push((va, src.to_vec()));
                }
                vec![true; spans.len()]
            },
        );
        assert_eq!(stored, 1);
        assert_eq!(stores, [(y, vec![3; 4])]);
        stores.clear();
        let stored = drain_values_with(
            |sem, _| sem == a,
            |spans| {
                for &(va, src) in spans {
                    stores.push((va, src.to_vec()));
                }
                vec![true; spans.len()]
            },
        );
        assert_eq!(stored, 2);
        assert_eq!(stores, [(x, vec![1; 4]), (x, vec![2; 4])], "submission order at one address");
    }
}
