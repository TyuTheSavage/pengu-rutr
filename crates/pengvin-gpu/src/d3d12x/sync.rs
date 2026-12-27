use std::any::Any;
use std::collections::{HashMap, VecDeque};
use std::hash::BuildHasherDefault;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use pengvin_probe::{Condvar, Mutex};
use smallvec::SmallVec;

use crate::d3d12x::textures::RetileJob;
use crate::fast_hash::FastHasher;
use crate::vk::{NativeImage, in_order};

use crate::d3d12x::backend::{
    self, QueueKind, VK_ACCESS_2_MEMORY_READ_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
    VK_IMAGE_LAYOUT_GENERAL, VK_NULL_HANDLE,
    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
    VkCommandBuffer, VkCommandPool,
    VkImageMemoryBarrier2, VkImageSubresourceRange, VkMemoryBarrier2, VkResult,
    VkSemaphore,
};
use crate::d3d12x::backend::VkBuffer;
use crate::d3d12x::frame::link;
use crate::d3d12x::frame::play::{self, Score};

pub(crate) const GRAPHICS: usize = 0;
pub(crate) const LANES: usize =
    1 + crate::vk::context::MAX_FAMILY_QUEUES as usize + crate::vk::context::MAX_TRANSFER_QUEUES as usize;

static LAST: [AtomicU64; LANES] = [const { AtomicU64::new(0) }; LANES];
type ByBuffer<T> = HashMap<VkCommandBuffer, T, BuildHasherDefault<FastHasher<32>>>;
type Lists = ByBuffer<Recording>;

const LIST_SHARDS: usize = 64;

#[repr(align(64))]
struct ListShard(Mutex<Lists>);

#[inline]
fn list_shard_index(cmd: VkCommandBuffer) -> usize {
    let h = (cmd as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    ((h >> 56) as usize) & (LIST_SHARDS - 1)
}

#[inline]
fn list_shard(cmd: VkCommandBuffer) -> pengvin_probe::MutexGuard<'static, Lists> {
    LISTS[list_shard_index(cmd)].0.lock().unwrap_or_else(|e| e.into_inner())
}

#[derive(Default)]
struct RecentCloses {
    recent: [VecDeque<RecentClose>; LANES],
}

#[derive(Clone, Copy)]
struct RecentClose {
    closed: u64,
    value: u64,
    cmd: VkCommandBuffer,
}

impl RecentCloses {
    fn submitted(&mut self, cmd: VkCommandBuffer, closed: u64, lane: usize, value: u64) {
        if closed == 0 || closed == RECORDING {
            return;
        }
        let recent = &mut self.recent[lane];
        if recent.len() == 256 {
            recent.pop_front();
        }
        recent.push_back(RecentClose { closed, value, cmd: crate::vk::tape::handle(cmd) });
    }

    fn sent(&self, completed: Points, told: [bool; LANES]) -> HashMap<u64, Sent> {
        const { assert!(LANES < u16::BITS as usize) }
        let mut found = HashMap::<u64, Sent>::new();
        for (lane, sent) in self.recent.iter().enumerate() {
            for &RecentClose { closed, value, .. } in sent {
                let lanes = found.entry(closed).or_default();
                lanes.on |= 1 << lane;
                lanes.told |= told[lane];
                if value > completed[lane] {
                    lanes.unconfirmed |= 1 << lane;
                }
            }
        }
        found
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Sent {
    pub(super) on: u16,
    pub(super) unconfirmed: u16,
    pub(super) told: bool,
}

static LISTS: std::sync::LazyLock<[ListShard; LIST_SHARDS]> =
    std::sync::LazyLock::new(|| std::array::from_fn(|_| ListShard(Mutex::default())));
static RECENT: std::sync::LazyLock<Mutex<RecentCloses>> = std::sync::LazyLock::new(Mutex::default);
static OPENED: AtomicU64 = AtomicU64::new(0);
static CONTINUATIONS: AtomicU64 = AtomicU64::new(0);
static SEQ: AtomicU64 = AtomicU64::new(0);
const RECORDING: u64 = u64::MAX;
static RETIRED: Mutex<Vec<Retired>> = Mutex::new(Vec::new());
static RETIRED_COUNT: AtomicUsize = AtomicUsize::new(0);
static PENDING_SINCE: Mutex<Vec<PendingSince>> = Mutex::new(Vec::new());
static PENDING_SINCE_COUNT: AtomicUsize = AtomicUsize::new(0);
static IMAGES: Mutex<ImageWork> = Mutex::new(ImageWork { inits: Vec::new(), retiles: Vec::new() });
static IMAGES_PENDING: AtomicBool = AtomicBool::new(false);
static CLOCK_IN_FLIGHT: std::sync::LazyLock<ClockOrderTracker> =
    std::sync::LazyLock::new(ClockOrderTracker::new);
static RETIRING: AtomicU64 = AtomicU64::new(0);
pub(crate) type Points = [u64; LANES];

#[derive(Clone, Copy, Debug)]
pub(crate) struct Marked {
    pub at: u64,
    pub value: u64,
    pub released_in: Option<VkCommandBuffer>,
    pub wide: bool,
}

#[derive(Default)]
pub(super) struct Dependencies {
    pub(super) marks: Vec<Marked>,
    pub(super) gpu_wait: bool,
}

/// One recording of a command buffer, from its first use until its list lets it go (`abandon_list`) or its allocator takes the
/// buffer back (`discarded`): what must outlive it on the card and where its submissions stand. It ends in one step under the
/// lists' lock with everything else kept by its handle, so a handle recorded again never loses its state to the one before.
#[derive(Default)]
struct Recording {
    /// Tells it from any other recording its handle had or will have.
    id: u64,
    /// When it was last `opened`; 0 while things were only attached to a handle never opened.
    turn: u64,
    list_start: u64,
    /// `RECORDING` until `closed`.
    closed: u64,
    scratch: Option<crate::host_rt::ListScratch>,
    dependencies: Dependencies,
    score: Option<Arc<Score>>,
    after: Vec<RetileJob>,
    things: Vec<Box<dyn Any + Send>>,
    pending: usize,
    sent: Points,
    /// Let go while submissions of it were queued, by its list (`Some(false)`) or by its allocator (`Some(true)`): the last of
    /// them ends it.
    gone: Option<bool>,
}

impl Recording {
    fn queued(&self) -> bool {
        self.pending != 0
    }
}

/// The recording `cmd` names; a handle this module was not told of gets one that was never opened.
fn attached(lists: &mut Lists, cmd: VkCommandBuffer) -> &mut Recording {
    let list = lists.entry(cmd).or_default();
    if list.id == 0 { list.id = OPENED.fetch_add(1, Ordering::AcqRel) + 1; }
    list
}

struct Retired {
    points: [u64; LANES],
    _thing: Box<dyn Any + Send>,
}

struct PendingSince {
    born: u64,
    max_turn: u64,
    table: u64,
    thing: Box<dyn Any + Send>,
}

struct RetireGuard<T>(T);

impl<T> Drop for RetireGuard<T> {
    fn drop(&mut self) {
        RETIRING.fetch_sub(1, Ordering::Relaxed);
    }
}

struct OpenSnapshot {
    watermark: u64,
    entries: Vec<(u64, u64)>,
}

impl OpenSnapshot {
    fn build(entries: &mut [(u64, u64)]) {
        entries.sort_unstable_by_key(|&(turn, _)| turn);
        let mut max_closed = 0u64;
        for &mut (_, ref mut closed) in entries.iter_mut() {
            max_closed = max_closed.max(*closed);
            *closed = max_closed;
        }
    }

    fn is_clear(&self, born: u64, max_turn: u64) -> bool {
        if max_turn > self.watermark {
            return false;
        }
        let idx = self.entries.partition_point(|&(turn, _)| turn <= max_turn);
        idx == 0 || self.entries[idx - 1].1 <= born
    }
}

struct ImageInit {
    image: Arc<NativeImage>,
    zero: bool,
}

impl ImageInit {
    fn layers(&self) -> u32 {
        let d = &self.image.desc;
        if d.image_type == crate::vk::ffi::VK_IMAGE_TYPE_3D { 1 } else { d.array_layers.max(1) }
    }
}

#[derive(Default)]
struct ImageWork {
    inits: Vec<ImageInit>,
    retiles: Vec<RetileJob>,
}

impl ImageWork {
    fn is_empty(&self) -> bool {
        self.inits.is_empty() && self.retiles.is_empty()
    }

    fn needs_graphics(&self) -> bool {
        self.inits.iter().any(|i| i.zero && i.image.format_info.is_depth_stencil())
    }

    fn put_back(self) {
        if self.is_empty() {
            return;
        }
        let mut pending = IMAGES.lock().unwrap_or_else(|e| e.into_inner());
        IMAGES_PENDING.store(true, Ordering::Release);
        clear_urgent_init_pending(&self.inits);
        pending.inits.extend(self.inits);
        pending.retiles.extend(self.retiles);
    }

    fn urgent(&mut self, job: RetileJob) {
        self.inits.push(ImageInit { image: job.image.clone(), zero: false });
        self.retiles.push(job);
    }
}

pengvin_core::switch!(UPLOADS_BESIDE = "dev.gpu.uploads_beside", Nvk, Live, "Copies large streamed blocks on the copy queue while the card draws, not between two lists.");

struct LaneState {
    sem: VkSemaphore,
    lock: Mutex<u64>,
    /// Highest timeline value claimed by a submission currently inside or finished with `vkQueueSubmit2`.
    /// Written under `lock` before `vkQueueSubmit2` so `active_lane_points` can observe in-flight submits
    /// without blocking on `lock` while `vkQueueSubmit2` sleeps in the kernel.
    claimed: AtomicU64,
    completed: AtomicU64,
    waited_prologue: AtomicU64,
    prologue: AtomicU64,
    prologue_job: AtomicU64,
    jobs: [AtomicU64; DEEP],
}

const DEEP: usize = 3;

#[cfg(debug_assertions)]
thread_local! {
    static LANES_HELD: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

struct LaneHold<'a>(pengvin_probe::MutexGuard<'a, u64>);

impl LaneState {
    fn new(sem: VkSemaphore, last: u64) -> Self {
        Self {
            sem,
            lock: Mutex::new(last),
            claimed: AtomicU64::new(last),
            completed: AtomicU64::new(0),
            waited_prologue: AtomicU64::new(0),
            prologue: AtomicU64::new(0),
            prologue_job: AtomicU64::new(0),
            jobs: [const { AtomicU64::new(0) }; DEEP],
        }
    }

    fn follows(&self, prologue_sem: VkSemaphore, last: u64, (sem, point): (VkSemaphore, u64)) -> bool {
        (sem == self.sem && point <= last) || (sem == prologue_sem && point <= self.prologue.load(Ordering::Acquire))
    }

    fn took_prologue(&self, point: u64, value: u64) {
        self.prologue_job.store(value, Ordering::Release);
        self.prologue.store(point, Ordering::Release);
    }

    fn ends_in_prologue(&self, point: u64) -> bool {
        self.prologue.load(Ordering::Acquire) == point
            && self.prologue_job.load(Ordering::Acquire) == self.claimed.load(Ordering::Acquire)
    }

    fn well_past_prologue(&self, point: u64) -> bool {
        self.prologue.load(Ordering::Acquire) == point
            && self.jobs[DEEP - 2].load(Ordering::Acquire) > self.prologue_job.load(Ordering::Acquire)
    }

    fn took_job(&self, value: u64) {
        for at in 1..DEEP {
            self.jobs[at - 1].store(self.jobs[at].load(Ordering::Relaxed), Ordering::Relaxed);
        }
        self.jobs[DEEP - 1].store(value, Ordering::Release);
    }

    fn confirm(&self, value: u64) {
        if value > self.completed.load(Ordering::Relaxed) {
            self.completed.fetch_max(value, Ordering::Release);
        }
    }

    fn ended(&self) -> (u64, bool) {
        match crate::vk::reach::ended(self.sem) {
            Some(value) => (value, true),
            None => (self.completed.load(Ordering::Acquire), false),
        }
    }

    fn read(&self, vk: &backend::VkBackend) -> Result<u64, VkResult> {
        let value = vk.semaphore_read(self.sem)?;
        self.confirm(value);
        Ok(value)
    }

    fn through(&self, vk: &backend::VkBackend, point: u64) -> u64 {
        let done = self.completed.load(Ordering::Acquire);
        if done >= point { done } else { self.read(vk).unwrap_or(done) }
    }

    fn follows_prologue(&self, barred: bool, point: u64) -> bool {
        barred && self.prologue.load(Ordering::Acquire) >= point
    }

    fn hold(&self) -> LaneHold<'_> {
        let held = LaneHold(self.lock.lock().unwrap_or_else(|e| e.into_inner()));
        #[cfg(debug_assertions)]
        LANES_HELD.with(|n| n.set(n.get() + 1));
        held
    }
}

impl std::ops::Deref for LaneHold<'_> {
    type Target = u64;

    fn deref(&self) -> &u64 {
        &self.0
    }
}

impl std::ops::DerefMut for LaneHold<'_> {
    fn deref_mut(&mut self) -> &mut u64 {
        &mut self.0
    }
}

impl Drop for LaneHold<'_> {
    fn drop(&mut self) {
        #[cfg(debug_assertions)]
        LANES_HELD.with(|n| n.set(n.get() - 1));
    }
}

#[cfg(debug_assertions)]
thread_local! {
    static PROLOGUE_HELD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn holds_submit_locks() -> bool {
    #[cfg(debug_assertions)]
    {
        LANES_HELD.with(|n| n.get() > 0) || PROLOGUE_HELD.with(|h| h.get())
    }
    #[cfg(not(debug_assertions))]
    {
        false
    }
}

struct PrologueState {
    last: u64,
    alone: bool,
    lanes: [Commands; LANES],
}

/// Lock order (strictly acyclic):
///   `PROLOGUE` (`clocks.prologue`) -> single `clocks.lanes[l].lock` -> `VkQueueHandle::lock` -> leaf locks.
#[derive(Default)]
struct Commands {
    pool: VkCommandPool,
    spare: Vec<(VkCommandBuffer, u64)>,
}

pub(super) struct Clocks {
    lanes: Vec<LaneState>,
    prologue_sem: VkSemaphore,
    readable: Option<VkSemaphore>,
    readable_at: AtomicU64,
    graphics_read: AtomicU64,
    prologue: Mutex<PrologueState>,
    urgent_pool: Mutex<Commands>,
    prologue_failure: OnceLock<VkResult>,
    queues: Mutex<[u32; LANES]>,
}

struct PrologueGuard {
    guard: pengvin_probe::MutexGuard<'static, PrologueState>,
}

impl Drop for PrologueGuard {
    fn drop(&mut self) {
        #[cfg(debug_assertions)]
        PROLOGUE_HELD.with(|h| h.set(false));
    }
}

impl std::ops::Deref for PrologueGuard {
    type Target = PrologueState;
    fn deref(&self) -> &Self::Target {
        &self.guard
    }
}

impl std::ops::DerefMut for PrologueGuard {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.guard
    }
}

impl Clocks {
    pub(super) fn new(ctx: &crate::vk::VkContext) -> Result<Self, crate::vk::VkError> {
        let count = ctx.lanes().len().clamp(1, LANES);
        let mut lanes = Vec::with_capacity(count);
        let prologue_sem = loop {
            match ctx.create_timeline_semaphore(0) {
                Ok(sem) if lanes.len() == count => break sem,
                Ok(sem) => lanes.push(LaneState::new(sem, 0)),
                Err(e) => {
                    for lane in lanes {
                        ctx.destroy_semaphore(lane.sem);
                    }
                    return Err(e);
                }
            }
        };
        Ok(Self {
            lanes,
            prologue_sem,
            readable: ctx.host().gfx11_0().then(|| ctx.create_timeline_semaphore(0).ok()).flatten(),
            readable_at: AtomicU64::new(0),
            graphics_read: AtomicU64::new(0),
            prologue: Mutex::new(PrologueState { last: 0, alone: true, lanes: std::array::from_fn(|_| Commands::default()) }),
            urgent_pool: Mutex::new(Commands::default()),
            prologue_failure: OnceLock::new(),
            queues: Mutex::new([0; LANES]),
        })
    }

    fn lock_prologue(&'static self) -> PrologueGuard {
        let guard = self.prologue.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(debug_assertions)]
        PROLOGUE_HELD.with(|h| h.set(true));
        PrologueGuard { guard }
    }
}

unsafe impl Send for Clocks {}
unsafe impl Sync for Clocks {}

static PROLOGUE_LAST: AtomicU64 = AtomicU64::new(0);
static PROLOGUE_DONE: AtomicU64 = AtomicU64::new(0);
static MOVER_LOCK: Mutex<()> = Mutex::new(());

fn clocks() -> Option<&'static Clocks> {
    Some(&backend::get()?.clocks)
}

fn active_lanes() -> &'static [LaneState] {
    backend::initialized().map_or(&[], |vk| &vk.clocks.lanes)
}

fn prologue_wait_needed(point: u64, cached_done: &AtomicU64, read: impl FnOnce() -> u64) -> bool {
    if point == 0 || cached_done.load(Ordering::Acquire) >= point {
        return false;
    }
    let done = read();
    if done != 0 {
        cached_done.fetch_max(done, Ordering::Release);
    }
    done < point
}

fn prologue_pending(vk: &backend::VkBackend, sem: VkSemaphore, point: u64) -> bool {
    prologue_wait_needed(point, &PROLOGUE_DONE, || vk.semaphore_read(sem).unwrap_or(0))
}

fn enqueue_image(image: Arc<NativeImage>, zero: bool) {
    let mut work = IMAGES.lock().unwrap_or_else(|e| e.into_inner());
    work.inits.push(ImageInit { image, zero });
    IMAGES_PENDING.store(true, Ordering::Release);
}

pub(crate) fn init_image(image: Arc<NativeImage>) {
    enqueue_image(image, false);
}

pub(crate) fn zero_image(image: Arc<NativeImage>) {
    enqueue_image(image, true);
}

fn take_images() -> ImageWork {
    if !IMAGES_PENDING.load(Ordering::Acquire) {
        return ImageWork::default();
    }
    let mut work = IMAGES.lock().unwrap_or_else(|e| e.into_inner());
    IMAGES_PENDING.store(false, Ordering::Release);
    std::mem::take(&mut *work)
}

// Image init must precede any retile: urgent worker clears this right after publishing `URGENT_LAST` (before GPU completion) because later prologues wait on that point; stolen inits order in their own prologue and failure paths also clear it.
fn clear_urgent_init_pending(inits: &[ImageInit]) {
    for init in inits {
        if init.image.urgent_init_pending() {
            init.image.set_urgent_init_pending(false);
        }
    }
}

fn zero_buffer() -> Option<backend::VkBuffer> {
    static BUFFER: OnceLock<Option<crate::vk::VkBufferAlloc>> = OnceLock::new();
    BUFFER
        .get_or_init(|| {
            let alloc = backend::get()?
                .ctx
                .create_shared_buffer(
                    ZERO_BYTES,
                    crate::vk::ffi::VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    crate::vk::ffi::VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | crate::vk::ffi::VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                    false,
                )
                .ok()?;
            if alloc.mapped.is_null() {
                return None;
            }
            unsafe { std::ptr::write_bytes(alloc.mapped, 0, ZERO_BYTES as usize) };
            Some(alloc)
        })
        .as_ref()
        .map(|a| a.buffer)
}

const ZERO_BYTES: u64 = 4096;

fn record_zeros(vk: &backend::VkBackend, cmd: VkCommandBuffer, inits: &[ImageInit]) {
    let mut zeros = inits.iter().filter(|i| i.zero).peekable();
    if zeros.peek().is_none() {
        return;
    }
    let Some(buffer) = zero_buffer() else { return };
    for init in zeros {
        let image = &init.image;
        let info = &image.format_info;
        let d = &image.desc;
        let layers = init.layers();
        let block = info.block_dim.max(1);
        let texels = u64::from(d.width.div_ceil(block)) * u64::from(d.height.div_ceil(block)) * u64::from(d.depth.max(1));
        if texels * u64::from(layers) * u64::from(info.element_bytes.max(4)) > ZERO_BYTES {
            continue;
        }
        let aspects = info.aspect_mask();
        let regions: SmallVec<[_; 2]> = [backend::VK_IMAGE_ASPECT_COLOR_BIT, backend::VK_IMAGE_ASPECT_DEPTH_BIT, backend::VK_IMAGE_ASPECT_STENCIL_BIT]
            .into_iter()
            .filter(|&aspect| aspects & aspect != 0)
            .map(|aspect| {
                let sub = backend::VkImageSubresourceLayers {
                    layerCount: layers,
                    ..backend::VkImageSubresourceLayers::single(aspect, 0, 0)
                };
                crate::vk::ffi::VkBufferImageCopy2::packed(0, sub, [d.width, d.height, d.depth.max(1)])
            })
            .collect();
        unsafe { vk.ctx.buffer_to_image(cmd, buffer, (image.image, VK_IMAGE_LAYOUT_GENERAL), &regions) };
    }
}

pub(crate) fn opened(cmd: VkCommandBuffer) -> u64 {
    opened_in(cmd, None)
}

pub(super) fn opened_in(cmd: VkCommandBuffer, list_start: Option<u64>) -> u64 {
    if cmd == 0 {
        return 0;
    }
    let mut shard = list_shard(cmd);
    let turn = OPENED.fetch_add(1, Ordering::AcqRel) + 1;
    if list_start.is_some() {
        CONTINUATIONS.fetch_add(1, Ordering::AcqRel);
    }
    let list = shard.entry(cmd).or_default();
    if list.id == 0 { list.id = turn; }
    list.turn = turn;
    list.list_start = list_start.unwrap_or(turn);
    list.closed = RECORDING;
    let before = (list.scratch.take(), list.score.take());
    drop(shard);
    drop(before);
    turn
}

pub(super) fn planned(cmd: VkCommandBuffer, score: Arc<Score>) {
    if cmd != 0 {
        let before = attached(&mut list_shard(cmd), cmd).score.replace(score);
        drop(before);
    }
}

pub(super) fn score(cmd: VkCommandBuffer) -> Option<Arc<Score>> {
    list_shard(cmd).get(&cmd)?.score.clone()
}

pub(super) fn ran(cmd: VkCommandBuffer) -> bool {
    list_shard(cmd).get(&cmd).is_some_and(|list| list.sent != [0; LANES] && confirmed(&list.sent))
}

pub(crate) fn closed(cmd: VkCommandBuffer) -> u64 {
    if cmd == 0 {
        return 0;
    }
    let (closed, scratch) = {
        let mut shard = list_shard(cmd);
        let Some(list) = shard.get_mut(&cmd).filter(|l| l.turn != 0) else {
            return 0;
        };
        list.closed = SEQ.fetch_add(1, Ordering::AcqRel) + 1;
        (list.closed, list.scratch.take())
    };
    drop(scratch);
    closed
}

pub(crate) fn take_scratch(cmd: VkCommandBuffer) -> (u64, Option<crate::host_rt::ListScratch>) {
    if cmd == 0 {
        return (0, None);
    }
    list_shard(cmd).get_mut(&cmd).filter(|l| l.closed == RECORDING).map_or((0, None), |l| (l.turn, l.scratch.take()))
}

pub(crate) fn keep_scratch(cmd: VkCommandBuffer, turn: u64, scratch: crate::host_rt::ListScratch) {
    let refused = match list_shard(cmd).get_mut(&cmd) {
        Some(l) if l.turn == turn && l.closed == RECORDING => l.scratch.replace(scratch),
        _ => Some(scratch),
    };
    drop(refused);
}

pub(crate) fn turn(cmd: VkCommandBuffer) -> u64 {
    list_shard(cmd).get(&cmd).map_or(0, |l| l.turn)
}

pub(crate) fn now() -> u64 {
    SEQ.load(Ordering::Acquire)
}

pub(crate) fn settled() -> u64 {
    let now = now();
    let queued = |shard: &ListShard| {
        let lists = shard.0.lock().unwrap_or_else(|e| e.into_inner());
        lists.values().filter(|l| l.queued()).map(|l| l.closed).min()
    };
    LISTS.iter().filter_map(queued).min().map_or(now, |closed| now.min(closed.saturating_sub(1)))
}

#[cfg(test)]
pub(crate) fn abandoned(cmd: VkCommandBuffer, turn: u64) {
    abandon_list(&mut vec![(cmd, turn)]);
}

pub(super) fn abandon_list(recordings: &mut Vec<(VkCommandBuffer, u64)>) {
    if recordings.is_empty() {
        return;
    }
    #[cfg(test)]
    before_end();
    let mut readbacks = Vec::new();
    let mut ended = Vec::new();
    for (cmd, turn) in recordings.drain(..) {
        {
            let mut shard = list_shard(cmd);
            match shard.get_mut(&cmd).filter(|l| l.turn == turn) {
                Some(list) if list.queued() => {
                    list.gone.get_or_insert(false);
                }
                Some(_) => {
                    let (rb, list) = remove_cmd(&mut shard, cmd, false);
                    if !rb.is_empty() {
                        readbacks.push(rb);
                    }
                    if let Some(list) = list {
                        ended.push(list);
                    }
                }
                None => {}
            }
        }
    }
    if !readbacks.is_empty() || !ended.is_empty() {
        let_go_many(readbacks, ended);
    }
}

#[derive(Default)]
pub(super) struct Batch {
    pub(super) structures: bool,
    cmds: Vec<VkCommandBuffer>,
    recordings: SmallVec<[(u64, u64); 2]>,
    sent: Option<(usize, u64)>,
    through: Points,
}

impl From<Vec<VkCommandBuffer>> for Batch {
    fn from(cmds: Vec<VkCommandBuffer>) -> Self {
        Self { structures: false, cmds, recordings: SmallVec::new(), sent: None, through: [0; LANES] }
    }
}

impl Batch {
    pub(super) fn push_barrier(&mut self, cmd: VkCommandBuffer) {
        if !self.recordings.is_empty() {
            self.recordings.push((0, 0));
        }
        self.cmds.push(cmd);
    }

    pub(super) fn extend(&mut self, mut other: Batch) {
        if !self.recordings.is_empty() && other.recordings.is_empty() && !other.cmds.is_empty() {
            self.recordings.resize(self.cmds.len() + other.cmds.len(), (0, 0));
        } else if self.recordings.is_empty() && !other.recordings.is_empty() {
            self.recordings.resize(self.cmds.len(), (0, 0));
            self.recordings.extend(other.recordings.drain(..));
        } else {
            self.recordings.extend(other.recordings.drain(..));
        }
        self.structures |= other.structures;
        self.cmds.append(&mut other.cmds);
    }
}

impl std::ops::Deref for Batch {
    type Target = [VkCommandBuffer];

    fn deref(&self) -> &Self::Target {
        &self.cmds
    }
}

#[cfg(test)]
pub(super) fn deferred(cmds: &[VkCommandBuffer]) -> Batch {
    let mut batch = Batch::from(cmds.to_vec());
    defer_batches([(&mut batch, &mut Dependencies::default())]);
    batch
}

pub(super) fn defer_batches<'a>(batches: impl IntoIterator<Item = (&'a mut Batch, &'a mut Dependencies)>) {
    for (batch, dependencies) in batches {
        for &cmd in &batch.cmds {
            let mut shard = list_shard(cmd);
            let list = attached(&mut shard, cmd);
            list.pending += 1;
            batch.recordings.push((list.id, list.closed));
            dependencies.gpu_wait |= list.dependencies.gpu_wait;
            dependencies.marks.extend_from_slice(&list.dependencies.marks);
        }
    }
}

pub(crate) fn hold<T: Send + 'static>(cmd: VkCommandBuffer, thing: T) {
    if cmd == 0 {
        retire_since(thing, now());
        return;
    }
    let thing = Box::new(thing);
    attached(&mut list_shard(cmd), cmd).things.push(thing);
}

pub(super) fn sent_closes() -> HashMap<u64, Sent> {
    let lanes = active_lanes();
    let Ok(recent) = RECENT.try_lock() else { return Default::default() };
    let ended: [(u64, bool); LANES] = std::array::from_fn(|i| lanes.get(i).map_or((u64::MAX, false), LaneState::ended));
    recent.sent(ended.map(|(value, _)| value), ended.map(|(_, told)| told))
}

pub(super) fn close_of(cmd: VkCommandBuffer) -> Option<u64> {
    let recent = RECENT.try_lock().ok()?;
    recent.recent.iter().flatten().filter(|close| close.cmd == cmd).map(|close| close.closed).max()
}

pub(super) fn unconfirmed_closes() -> HashMap<u64, u16> {
    sent_closes()
        .into_iter()
        .filter(|(_, sent)| sent.unconfirmed != 0)
        .map(|(closed, sent)| (closed, sent.unconfirmed))
        .collect()
}

const STOPPED_BYTES: usize = 240;

pub(super) fn generator_lane() -> usize {
    backend::initialized().map_or(0, |vk| vk.lanes().clamp(1, LANES))
}

pub(crate) fn progress(execution: &mut pengvin_core::diagnostics::gpu::Execution) {
    use pengvin_core::diagnostics::gpu::{LANES as TOLD, Lane, Queue};
    execution.recordings = OPENED.load(Ordering::Relaxed);
    let retiring = RETIRED_COUNT.load(Ordering::Relaxed) + PENDING_SINCE_COUNT.load(Ordering::Relaxed);
    execution.retiring = retiring.min(u32::MAX as usize) as u32;
    let Some(vk) = backend::initialized() else {
        return;
    };
    for lane in 0..vk.lanes().clamp(1, LANES).min(TOLD) {
        let family = vk.lane_family(lane);
        let queue = if family == vk.graphics_family {
            Queue::Graphics
        } else if family == vk.transfer_family {
            Queue::Transfer
        } else if family == vk.compute_family {
            Queue::Compute
        } else {
            Queue::Other
        };
        let clock = vk.clocks.lanes.get(lane);
        execution.lanes.push(Lane {
            queue,
            submitted: clock.map_or_else(|| LAST[lane].load(Ordering::Acquire), |clock| clock.claimed.load(Ordering::Acquire)),
            completed: clock.map(|clock| match clock.ended() {
                (value, true) => value,
                (value, false) => clock.read(vk).unwrap_or(value),
            }),
        });
    }
    if let Some((submitted, completed)) = crate::vk::trail::generated()
        && execution.lanes.len() < TOLD
    {
        execution.lanes.push(Lane { queue: Queue::Other, submitted, completed: Some(completed) });
    }
}

pub(super) fn stopped_at() -> String {
    let vk = backend::initialized();
    let queues = active_lanes().iter().enumerate().filter_map(|(k, lane)| {
        let [sent, passed] = [&lane.claimed, &lane.completed].map(|n| n.load(Ordering::Acquire));
        let ended = match lane.ended() {
            (ended, true) => ended,
            _ => passed,
        };
        let family = vk.map_or(0, |vk| vk.lane_family(k));
        (ended < sent).then(|| format!("family {family} ended {ended} of {sent}"))
    });
    let mut stuck = crate::vk::stalls::nvk_stuck_passes();
    stuck.retain(crate::vk::stalls::NvkStuckPass::waits);
    let name = |pass| {
        let (program, call) = play::named(pass).map_or((0, 0), |(program, place)| (program, place.call));
        format!("{pass} [{program:08x} call {call}]")
    };
    let passes = stuck.iter().map(|stuck| format!("{} waits for {}, {} of {} ended", name(stuck.pass), name(stuck.awaited), stuck.ended, stuck.jobs));
    let left = super::frame::stood::left(0, 4);
    let left = left.iter().map(|left| format!("{:?} {:08x} call {} started", left.passed.kind, left.passed.program, left.passed.place.call));
    let programs = super::last_binds::waiting().into_iter().map(|id| format!("{id:08x}"));
    let mut told = String::from("card stopped");
    for part in queues.chain(passes).chain(left).chain(programs) {
        if told.len() + 2 + part.len() > STOPPED_BYTES {
            break;
        }
        told.push_str(", ");
        told.push_str(&part);
    }
    told
}

pub(super) fn told_at_loss() -> String {
    use std::fmt::Write as _;
    let mut out = String::from("queues: where they stood when the card stopped");
    let vk = backend::initialized();
    for (k, lane) in active_lanes().iter().enumerate() {
        let family = vk.map_or(0, |vk| vk.lane_family(k));
        let [sent, passed, ours] = [&lane.claimed, &lane.completed, &lane.prologue].map(|n| n.load(Ordering::Acquire));
        let _ = write!(out, "\nqueue {k}, family {family}: {sent} sent, {passed} seen to end, last upload of its own {ours}");
        if let (ended, true) = lane.ended() {
            let _ = write!(out, ", {ended} ended by the card's own count");
        }
    }
    let [last, done] = [&PROLOGUE_LAST, &PROLOGUE_DONE].map(|n| n.load(Ordering::Acquire));
    let _ = write!(out, "\nuploads: {last} sent, {done} seen to end");
    if super::queue::card_waits_running() {
        out.push_str("\na list waits on the card for memory the title writes");
    }
    let _ = write!(out, "\n{}", crate::um::swaps::told());
    for left in super::frame::stood::left(3, 24) {
        let super::frame::stood::Left { family, list, at, of, started, passed } = left;
        let said = if started { "started, not seen to end" } else { "not started" };
        let _ = write!(
            out,
            "\nplanned list {list}, family {family:?}, pass {} of {of}: {:?}, program {:08x}, call {}: {said}",
            at + 1, passed.kind, passed.program, passed.place.call
        );
    }
    for stuck in crate::vk::stalls::nvk_stuck_passes() {
        let _ = write!(out, "\n{}", stuck.told());
        for pass in [stuck.pass, stuck.awaited] {
            if let Some((program, place)) = play::named(pass) {
                let _ = write!(out, "\n  pass {pass}: list {}, call {}, program {program:08x}", place.list, place.call);
            }
        }
    }
    out
}

pub(crate) fn lane_reached(lane: usize) -> Option<Result<u64, VkResult>> {
    let vk = backend::initialized()?;
    Some(vk.clocks.lanes.get(lane)?.read(vk))
}

pub(crate) fn retile_after(cmd: VkCommandBuffer, jobs: Vec<RetileJob>) {
    if cmd != 0 && !jobs.is_empty() {
        attached(&mut list_shard(cmd), cmd).after.extend(jobs);
    }
}

pub(crate) fn marked(cmd: VkCommandBuffer, mark: Marked) {
    if cmd != 0 {
        attached(&mut list_shard(cmd), cmd).dependencies.marks.push(mark);
    }
}

pub(crate) fn gpu_wait(cmd: VkCommandBuffer) {
    if cmd != 0 {
        attached(&mut list_shard(cmd), cmd).dependencies.gpu_wait = true;
    }
}

struct ClockOrderEntry {
    generation: u64,
    points: [u64; LANES],
    submitting: usize,
}

struct ClockOrderState {
    next_gen: u64,
    map: ByBuffer<ClockOrderEntry>,
}

struct ClockOrderTracker {
    state: std::sync::Mutex<ClockOrderState>,
    len: AtomicUsize,
    cv: std::sync::Condvar,
}

impl ClockOrderTracker {
    fn new() -> Self {
        Self {
            state: std::sync::Mutex::new(ClockOrderState {
                next_gen: 1,
                map: ByBuffer::default(),
            }),
            len: AtomicUsize::new(0),
            cv: std::sync::Condvar::new(),
        }
    }

    fn is_empty(&self) -> bool {
        self.len.load(Ordering::Acquire) == 0
    }

    fn record(&self, cmd: VkCommandBuffer) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.map.contains_key(&cmd) {
            let generation = state.next_gen;
            state.next_gen = generation.wrapping_add(1).max(1);
            state.map.insert(
                cmd,
                ClockOrderEntry {
                    generation,
                    points: [0; LANES],
                    submitting: 0,
                },
            );
            self.len.store(state.map.len(), Ordering::Release);
        }
    }

    fn remove(&self, cmds: &[VkCommandBuffer]) {
        if self.is_empty() {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut wake = false;
        let before = state.map.len();
        for c in cmds {
            if let Some(entry) = state.map.remove(c) {
                wake |= entry.submitting != 0;
            }
        }
        if state.map.len() != before {
            self.len.store(state.map.len(), Ordering::Release);
        }
        drop(state);
        if wake {
            self.cv.notify_all();
        }
    }

    fn begin(
        &self,
        cmds: &[VkCommandBuffer],
        lane: usize,
    ) -> ([u64; LANES], Vec<(VkCommandBuffer, u64)>) {
        self.begin_with_on_wait(cmds, lane, || {})
    }

    fn begin_with_on_wait(
        &self,
        cmds: &[VkCommandBuffer],
        lane: usize,
        mut on_wait: impl FnMut(),
    ) -> ([u64; LANES], Vec<(VkCommandBuffer, u64)>) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let busy = cmds
                .iter()
                .any(|c| state.map.get(c).is_some_and(|e| e.submitting > 0));
            if !busy {
                break;
            }
            on_wait();
            state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        let mut waits = [0u64; LANES];
        let mut held = Vec::new();
        for &cmd in cmds {
            let Some(entry) = state.map.get_mut(&cmd) else {
                continue;
            };
            if entry.submitting != 0 {
                continue;
            }
            for (other, &pt) in entry.points.iter().enumerate() {
                if other != lane && pt > waits[other] {
                    waits[other] = pt;
                }
            }
            entry.submitting += 1;
            held.push((cmd, entry.generation));
        }
        (waits, held)
    }

    fn finish(&self, held: &[(VkCommandBuffer, u64)], lane: usize, value: u64, ok: bool) {
        let mut points = [0; LANES];
        if ok {
            points[lane] = value;
        }
        self.finish_through(held, &points);
    }

    fn finish_through(&self, held: &[(VkCommandBuffer, u64)], points: &Points) {
        if held.is_empty() {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        for &(cmd, generation) in held {
            if let Some(entry) = state.map.get_mut(&cmd)
                && entry.generation == generation
            {
                entry.submitting = entry.submitting.saturating_sub(1);
                extend_points(&mut entry.points, points);
            }
        }
        drop(state);
        self.cv.notify_all();
    }
}

pub(crate) fn clock_query_recorded(cmd: VkCommandBuffer) {
    if cmd != 0 {
        CLOCK_IN_FLIGHT.record(cmd);
    }
}

fn retiles_after(cmds: &[VkCommandBuffer]) -> Vec<RetileJob> {
    let mut out = Vec::new();
    for &c in cmds {
        if let Some(l) = list_shard(c).get(&c) {
            out.extend(l.after.iter().cloned());
        }
    }
    out
}

#[cfg(test)]
pub(crate) fn discarded(cmds: &[VkCommandBuffer]) {
    let (readbacks, ended) = end_sharded(cmds, true);
    let_go_many(readbacks, ended);
}

pub(super) fn recycle<T: Send + Sync + 'static>(cmds: &[VkCommandBuffer], take: impl FnOnce() -> T) -> bool {
    if cmds.is_empty() {
        return true;
    }
    let mut mask = 0u64;
    let mut by_shard: [SmallVec<[VkCommandBuffer; 4]>; LIST_SHARDS] =
        std::array::from_fn(|_| SmallVec::new());
    for &cmd in cmds {
        let s = list_shard_index(cmd);
        mask |= 1u64 << s;
        by_shard[s].push(cmd);
    }
    let mut take = Some(take);
    let mut batch: Option<Arc<T>> = None;
    let mut readbacks = Vec::new();
    let mut ended_lists = Vec::new();
    let mut shard_ended: SmallVec<[VkCommandBuffer; 8]> = SmallVec::new();
    while mask != 0 {
        let s = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        shard_ended.clear();
        let mut shard = LISTS[s].0.lock().unwrap_or_else(|e| e.into_inner());
        for &cmd in &by_shard[s] {
            if let Some(list) = shard.get_mut(&cmd)
                && (list.queued() || !confirmed(&list.sent))
            {
                let held = batch.get_or_insert_with(|| Arc::new(take.take().unwrap()()));
                list.things.push(Box::new(Arc::clone(held)));
                if list.queued() {
                    list.gone = Some(true);
                    continue;
                }
            }
            if let Some(removed) = remove_one(&mut shard, cmd, true) {
                ended_lists.push(removed);
            }
            shard_ended.push(cmd);
        }
        if !shard_ended.is_empty() {
            let rb = super::readback::take_discarded_cmds(&shard_ended);
            if !rb.is_empty() {
                readbacks.push(rb);
            }
            CLOCK_IN_FLIGHT.remove(&shard_ended);
        }
    }
    let ready = batch.is_none();
    drop(batch);
    if !readbacks.is_empty() || !ended_lists.is_empty() {
        let_go_many(readbacks, ended_lists);
    }
    ready
}

#[cfg(test)]
thread_local! {
    static BEFORE_END: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = const { std::cell::RefCell::new(None) };
    static BEFORE_SNAPSHOT_SHARD: std::cell::RefCell<Option<Box<dyn FnMut(usize)>>> = const { std::cell::RefCell::new(None) };
}

/// Where a test has the handles of recordings about to end handed out again.
#[cfg(test)]
fn before_end() {
    if let Some(before) = BEFORE_END.with(|hook| hook.borrow_mut().take()) {
        before();
    }
}

/// Where a test observes or interleaves work right before `snapshot_open` locks shard `i`.
#[cfg(test)]
fn before_snapshot_shard(shard: usize) {
    BEFORE_SNAPSHOT_SHARD.with(|hook| {
        if let Some(f) = hook.borrow_mut().as_mut() {
            f(shard);
        }
    });
}

fn remove_one(lists: &mut Lists, cmd: VkCommandBuffer, discard: bool) -> Option<Recording> {
    let list = lists.remove(&cmd)?;
    crate::vk::tape::cancel(cmd);
    if !discard && list.sent != [0; LANES] {
        lists.insert(cmd, Recording { sent: list.sent, ..Recording::default() });
    }
    Some(list)
}

/// Removes a recording and its handle-keyed readback and clock state while its shard lock is held
/// so another thread cannot reopen `cmd` before cleanup removes the old handle-keyed entries.
fn remove_cmd(
    lists: &mut Lists,
    cmd: VkCommandBuffer,
    discard: bool,
) -> (super::readback::DiscardedReadbacks, Option<Recording>) {
    let list = remove_one(lists, cmd, discard);
    let readbacks = super::readback::take_discarded_cmds(&[cmd]);
    CLOCK_IN_FLIGHT.remove(&[cmd]);
    (readbacks, list)
}

#[cfg(test)]
fn end_sharded(cmds: &[VkCommandBuffer], discard: bool) -> (Vec<super::readback::DiscardedReadbacks>, Vec<Recording>) {
    let mut readbacks = Vec::with_capacity(cmds.len());
    let mut ended = Vec::with_capacity(cmds.len());
    for &cmd in cmds {
        let mut shard = list_shard(cmd);
        let (rb, list) = remove_cmd(&mut shard, cmd, discard);
        readbacks.push(rb);
        if let Some(list) = list {
            ended.push(list);
        }
    }
    (readbacks, ended)
}

fn confirmed(points: &Points) -> bool {
    let lanes = active_lanes();
    points.iter().enumerate().all(|(k, &v)| {
        v == 0 || lanes.get(k).is_some_and(|l| l.completed.load(Ordering::Acquire) >= v)
    })
}

fn extend_points(dst: &mut Points, src: &Points) {
    for (p, &v) in dst.iter_mut().zip(src) {
        *p = (*p).max(v);
    }
}

fn let_go_many(readbacks: Vec<super::readback::DiscardedReadbacks>, ended: Vec<Recording>) {
    drop(readbacks);
    let_go_lists(ended);
}

fn let_go_lists(ended: Vec<Recording>) {
    let mut points = [0; LANES];
    let mut held = Vec::new();
    for list in ended {
        if !list.things.is_empty() {
            extend_points(&mut points, &list.sent);
            held.push(list.things);
        }
    }
    if !held.is_empty() && !confirmed(&points) {
        push_retired(Retired { points, _thing: Box::new(held) });
    }
}

impl Recording {
    fn submitted(&mut self, lane: usize, value: u64) -> Option<Points> {
        let before = (self.sent[lane] == 0 && self.sent != [0; LANES]).then_some(self.sent);
        self.sent[lane] = self.sent[lane].max(value);
        before
    }
}

fn unfinished_elsewhere(
    before: &[u64; LANES],
    lane: usize,
    reached: impl Fn(usize) -> u64,
) -> Vec<(usize, u64, u64)> {
    before
        .iter()
        .enumerate()
        .filter(|&(l, &point)| l != lane && point != 0)
        .filter_map(|(l, &point)| {
            let at = reached(l);
            (at < point).then_some((l, point, at))
        })
        .collect()
}

static TWO_LANES: [std::sync::Once; 2] = [const { std::sync::Once::new() }; 2];

fn two_lanes_told() -> bool {
    TWO_LANES.iter().all(std::sync::Once::is_completed)
}

fn two_lanes(
    cmd: VkCommandBuffer,
    (lane, value): (usize, u64),
    before: &[u64; LANES],
    unfinished: impl FnOnce() -> Vec<(usize, u64, u64)>,
) {
    TWO_LANES[0].call_once(|| {
        let others: Vec<(usize, u64)> = before
            .iter()
            .enumerate()
            .filter(|&(l, &point)| l != lane && point != 0)
            .map(|(l, &point)| (l, point))
            .collect();
        tracing::warn!(
            cmd = format_args!("{cmd:#x}"),
            lane,
            value,
            ?others,
            "a command buffer was sent on a second lane while it held a point on another (lane, point): its completion waits for every lane it was sent on (cmds_on_two_lanes)"
        );
    });
    if TWO_LANES[1].is_completed() {
        return;
    }
    let unfinished = unfinished();
    if !unfinished.is_empty() {
        TWO_LANES[1].call_once(|| {
            tracing::warn!(
                cmd = format_args!("{cmd:#x}"),
                lane,
                value,
                ?unfinished,
                "a command buffer was sent on a second lane before the card reached its point on another (lane, point, reached): one point per buffer would have lost that one (cmds_on_two_lanes_unfinished)"
            );
        });
    }
}

#[cfg(test)]
fn passed_points(cmds: &[VkCommandBuffer]) -> Result<Points, ()> {
    let mut last = [0; LANES];
    for &c in cmds {
        if let Some(list) = list_shard(c).get(&c) {
            if list.pending > 0 {
                return Err(());
            }
            extend_points(&mut last, &list.sent);
        }
    }
    Ok(last)
}

/// Keeps `thing` until the card has passed every submission sent so far, those inside `vkQueueSubmit2` now included; for what no
/// list still recording can name (`retire_since` waits for those too).
pub(crate) fn retire_submitted<T: Send + 'static>(thing: T) {
    let points = match clocks() {
        Some(clocks) => active_lane_points(&clocks.lanes),
        None => std::array::from_fn(|k| LAST[k].load(Ordering::Acquire)),
    };
    push_retired(Retired {
        points,
        _thing: Box::new(thing),
    });
}

fn push_retired(item: Retired) {
    let was_empty = {
        let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        let was_empty = retired.is_empty();
        retired.push(item);
        RETIRED_COUNT.store(retired.len(), Ordering::SeqCst);
        was_empty
    };
    if was_empty {
        wake_reaper();
    }
}

/// Reads `lane.claimed` lock-free so simulation and `pengvin-retire` never stall behind a blocked
/// `vkQueueSubmit2`.
fn active_lane_points(lanes: &[LaneState]) -> [u64; LANES] {
    std::array::from_fn(|k| match lanes.get(k) {
        Some(lane) => lane.claimed.load(Ordering::Acquire),
        None => LAST[k].load(Ordering::Acquire),
    })
}

pub(crate) fn lanes_stopped(then: &mut dyn FnMut(&[(VkSemaphore, u64)])) -> Result<(), VkResult> {
    #[cfg(debug_assertions)]
    assert!(LANES_HELD.get() == 0, "lanes_stopped takes every lane's submit lock, and this thread holds one");
    stopped(active_lanes(), then);
    Ok(())
}

fn stopped(lanes: &[LaneState], then: &mut dyn FnMut(&[(VkSemaphore, u64)])) {
    let held: Vec<_> = lanes.iter().map(LaneState::hold).collect();
    let points: Vec<(VkSemaphore, u64)> =
        lanes.iter().zip(&held).filter(|&(_, last)| **last != 0).map(|(lane, last)| (lane.sem, **last)).collect();
    then(&points);
}

#[derive(Clone, Copy)]
pub(crate) struct QueuedFeed {
    pub given: Option<u64>,
    pub covered: u64,
}

impl QueuedFeed {
    fn for_submission(mut self, inline_prologue: bool) -> Self {
        // Retiles picked up after enqueue may read RAM written after the covering scan.
        if inline_prologue {
            self.given = None;
        }
        self
    }
}

/// A covered read keeps the standing waits. Release the lane before waiting for ring space.
fn hold_lane_for_feed<'a>(
    lane: &'a LaneState,
    needs_feed: bool,
    queued: Option<(QueuedFeed, &Mutex<crate::vk::arena::FeedState>)>,
    card_waits: &dyn Fn() -> Result<crate::vk::provider::CardWaits, VkResult>,
    standing_waits: &dyn Fn() -> Vec<(VkSemaphore, u64)>,
    wait_card: &dyn Fn(VkSemaphore, u64) -> Result<(), VkResult>,
) -> Result<(LaneHold<'a>, Vec<(VkSemaphore, u64)>), VkResult> {
    if !needs_feed {
        let guard = lane.hold();
        return Ok((guard, standing_waits()));
    }
    loop {
        let guard = lane.hold();
        let scan = if let Some((batch, coverage)) = queued {
            let state = coverage.lock().unwrap_or_else(|e| e.into_inner());
            let Some(generation) = state.begin(batch.given) else {
                return Ok((guard, standing_waits()));
            };
            Some((batch.covered, coverage, generation))
        } else {
            None
        };
        match card_waits()? {
            crate::vk::provider::CardWaits::Ready(waits) => {
                if let Some((covered, coverage, generation)) = scan {
                    coverage.lock().unwrap_or_else(|e| e.into_inner()).ready(generation, covered);
                }
                return Ok((guard, waits));
            }
            crate::vk::provider::CardWaits::Wait(sem, val) => {
                drop(guard);
                wait_card(sem, val)?;
            }
        }
    }
}

/// A submission reads title memory when it records commands (including an inserted A8 copy) or presents an image composed from it.
fn submission_reads_title(cmds: &[VkCommandBuffer], present: bool) -> bool {
    !cmds.is_empty() || present
}

fn hold_lane_and_feed<'a>(
    vk: &backend::VkBackend,
    lane: &'a LaneState,
) -> Result<(LaneHold<'a>, Vec<(VkSemaphore, u64)>), VkResult> {
    if let Some(&res) = vk.clocks.prologue_failure.get() {
        return Err(res);
    }
    hold_lane_for_feed(
        lane,
        true,
        None,
        &|| vk.ctx.card_waits(),
        &Vec::new,
        &|sem, val| vk.ctx.wait_card(sem, val),
    )
}

/// Flush only for uncovered title reads. Every submission waits for standing binds and copies.
fn hold_title_lane<'a>(
    vk: &backend::VkBackend,
    lane: &'a LaneState,
    reads_title: bool,
    feed: Option<QueuedFeed>,
) -> Result<(LaneHold<'a>, Vec<(VkSemaphore, u64)>), VkResult> {
    if let Some(&res) = vk.clocks.prologue_failure.get() {
        return Err(res);
    }
    hold_lane_for_feed(
        lane,
        reads_title,
        feed.and_then(|batch| Some((batch, &vk.ctx.title_provider().ok()?.arena()?.feed))),
        &|| vk.ctx.card_waits(),
        &|| vk.ctx.standing_waits(),
        &|sem, val| vk.ctx.wait_card(sem, val),
    )
}

pub(crate) fn lane_points() -> Result<Vec<(VkSemaphore, u64)>, VkResult> {
    Ok(last_points(active_lanes(), |lane| LAST[lane].load(Ordering::Acquire)))
}

/// Each lane's last point, a submit under way included: one that has claimed its point and not
/// yet returned from `vkQueueSubmit2` signals it too.
pub(crate) fn active_points() -> Result<Vec<(VkSemaphore, u64)>, VkResult> {
    let lanes = active_lanes();
    let claimed = active_lane_points(lanes);
    Ok(last_points(lanes, |lane| claimed[lane]))
}

fn last_points(lanes: &[LaneState], last: impl Fn(usize) -> u64) -> Vec<(VkSemaphore, u64)> {
    let points = lanes.iter().enumerate();
    let points = points.map(|(k, lane)| (lane.sem, last(k)));
    points.filter(|&(_, last)| last != 0).collect()
}

pub(crate) fn retire_since<T: Send + 'static>(thing: T, born: u64) {
    RETIRING.fetch_add(1, Ordering::Relaxed);
    let max_turn = OPENED.load(Ordering::Acquire);
    let table = crate::d3d12x::bindless_split::next_commit();
    let was_empty = {
        let mut pending = PENDING_SINCE.lock().unwrap_or_else(|e| e.into_inner());
        let was_empty = pending.is_empty();
        pending.push(PendingSince {
            born,
            max_turn,
            table,
            thing: Box::new(RetireGuard(thing)),
        });
        PENDING_SINCE_COUNT.store(pending.len(), Ordering::SeqCst);
        was_empty
    };
    if was_empty {
        wake_reaper();
    }
}

pub(crate) fn retiring() -> u64 {
    RETIRING.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn retire_passed<T: 'static>(cmds: &[VkCommandBuffer], ours: impl Fn(&T) -> bool) {
    let watermark = OPENED.load(Ordering::Acquire);
    let mut entries: Vec<(u64, u64)> = cmds
        .iter()
        .filter_map(|&c| {
            list_shard(c)
                .get(&c)
                .filter(|l| l.turn != 0)
                .map(|l| (l.list_start, l.closed))
        })
        .collect();
    OpenSnapshot::build(&mut entries);
    let snapshot = OpenSnapshot { watermark, entries };
    let picked = |thing: &(dyn Any + Send)| thing.downcast_ref::<RetireGuard<T>>().is_some_and(|g| ours(&g.0));
    let mut gone: Vec<Box<dyn Any + Send>> = Vec::new();
    {
        let mut pending = PENDING_SINCE.lock().unwrap_or_else(|e| e.into_inner());
        let mut i = 0;
        while i < pending.len() {
            if picked(&*pending[i].thing) && snapshot.is_clear(pending[i].born, pending[i].max_turn) {
                gone.push(pending.swap_remove(i).thing);
            } else {
                i += 1;
            }
        }
        PENDING_SINCE_COUNT.store(pending.len(), Ordering::SeqCst);
    }
    {
        let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        let mut i = 0;
        while i < retired.len() {
            if picked(&*retired[i]._thing) {
                gone.push(retired.swap_remove(i)._thing);
            } else {
                i += 1;
            }
        }
        RETIRED_COUNT.store(retired.len(), Ordering::SeqCst);
    }
    drop(gone);
}

impl Drop for Batch {
    fn drop(&mut self) {
        if self.recordings.is_empty() {
            return;
        }
        #[cfg(test)]
        before_end();
        let mut second = Vec::new();
        let mut readbacks = Vec::new();
        let mut ended_lists = Vec::new();
        let mut recent_updates: SmallVec<[(VkCommandBuffer, u64, usize, u64); 4]> = SmallVec::new();
        for (&cmd, &(id, closed)) in self.cmds.iter().zip(&self.recordings) {
            {
                let mut shard = list_shard(cmd);
                let Some(list) = shard.get_mut(&cmd).filter(|l| l.id == id) else {
                    continue;
                };
                list.pending -= 1;
                if let Some((lane, value)) = self.sent {
                    if let Some(before) = list.submitted(lane, value) {
                        second.push((cmd, before));
                    }
                    recent_updates.push((cmd, closed, lane, value));
                }
                for (lane, &value) in self.through.iter().enumerate().filter(|&(_, &value)| value != 0) {
                    list.submitted(lane, value);
                    recent_updates.push((cmd, closed, lane, value));
                }
                if !list.queued() && let Some(discarded) = list.gone {
                    let (rb, removed) = remove_cmd(&mut shard, cmd, discarded);
                    if !rb.is_empty() {
                        readbacks.push(rb);
                    }
                    if let Some(removed) = removed {
                        ended_lists.push(removed);
                    }
                }
            }
        }
        if !recent_updates.is_empty() {
            let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
            for (cmd, closed, lane, value) in recent_updates {
                recent.submitted(cmd, closed, lane, value);
            }
        }
        if !readbacks.is_empty() || !ended_lists.is_empty() {
            let_go_many(readbacks, ended_lists);
        }
        if second.is_empty() || two_lanes_told() {
            return;
        }
        let (Some(point), Some(vk)) = (self.sent, backend::initialized()) else {
            return;
        };
        for (cmd, before) in second.into_iter().take_while(|_| !two_lanes_told()) {
            let reached = |l: usize| vk.clocks.lanes.get(l).map_or(u64::MAX, |c| vk.semaphore_value(c.sem));
            two_lanes(cmd, point, &before, || unfinished_elsewhere(&before, point.0, reached));
        }
    }
}

#[cfg(test)]
impl Batch {
    pub(super) fn submitted(mut self, lane: usize, point: (VkSemaphore, u64)) {
        self.sent = Some((lane, point.1));
        super::readback::on_submitted(&self.cmds, point);
    }
}

fn completed_lanes(clocks: &Clocks) -> [u64; LANES] {
    let Some(vk) = backend::get() else {
        return [u64::MAX; LANES];
    };
    std::array::from_fn(|k| {
        clocks.lanes.get(k).map_or(u64::MAX, |lane| {
            lane.through(vk, LAST[k].load(Ordering::Acquire))
        })
    })
}

fn unfinished_lanes(clocks: &Clocks) -> Option<Points> {
    let done = completed_lanes(clocks);
    (0..clocks.lanes.len()).any(|k| done[k] < LAST[k].load(Ordering::Acquire)).then_some(done)
}

fn extract_completed(retired: &mut Vec<Retired>, done: &[u64; LANES], dead: &mut Vec<Retired>) {
    let mut i = 0;
    while i < retired.len() {
        if retired[i].points.iter().zip(done).all(|(&p, &d)| p <= d) {
            dead.push(retired.swap_remove(i));
        } else {
            i += 1;
        }
    }
}

fn promote_pending_since_with(
    pending: &mut Vec<PendingSince>,
    snapshot: &OpenSnapshot,
    table: u64,
    now_points: [u64; LANES],
    promoted: &mut Vec<Retired>,
) {
    let mut i = 0;
    while i < pending.len() {
        if pending[i].table <= table && snapshot.is_clear(pending[i].born, pending[i].max_turn) {
            let item = pending.swap_remove(i);
            promoted.push(Retired {
                points: now_points,
                _thing: item.thing,
            });
        } else {
            i += 1;
        }
    }
}

fn snapshot_open(scratch: &mut Vec<(u64, u64)>) -> OpenSnapshot {
    // Fast path: lock one shard at a time so `pengvin-retire` never stalls recording threads
    // across all 64 shards at once. `opened_in` increments `CONTINUATIONS` while holding the
    // destination shard whenever a continuation inherits an older `list_start`; if that counter
    // is unchanged across the scan, no inherited `list_start` could have migrated behind our
    // cursor while its predecessor was removed ahead of it.
    let c0 = CONTINUATIONS.load(Ordering::Acquire);
    let watermark = OPENED.load(Ordering::Acquire);
    scratch.clear();
    for i in 0..LIST_SHARDS {
        #[cfg(test)]
        before_snapshot_shard(i);
        let lists = LISTS[i].0.lock().unwrap_or_else(|e| e.into_inner());
        scratch.extend(lists.values().filter(|l| l.turn != 0).map(|l| (l.list_start, l.closed)));
    }
    if CONTINUATIONS.load(Ordering::Acquire) == c0 {
        OpenSnapshot::build(scratch);
        return OpenSnapshot {
            watermark,
            entries: std::mem::take(scratch),
        };
    }
    // Rare fallback: a cross-shard continuation moved an inherited `list_start` mid-scan.
    // Lock all shards in ascending index order (matching `recycle`) for an atomic snapshot.
    scratch.clear();
    let guards: [pengvin_probe::MutexGuard<'static, Lists>; LIST_SHARDS] =
        std::array::from_fn(|i| {
            #[cfg(test)]
            before_snapshot_shard(i);
            LISTS[i].0.lock().unwrap_or_else(|e| e.into_inner())
        });
    let watermark = OPENED.load(Ordering::Acquire);
    for lists in &guards {
        scratch.extend(lists.values().filter(|l| l.turn != 0).map(|l| (l.list_start, l.closed)));
    }
    drop(guards);
    OpenSnapshot::build(scratch);
    OpenSnapshot {
        watermark,
        entries: std::mem::take(scratch),
    }
}

fn sweep_pending_since(clocks: &Clocks, open_scratch: &mut Vec<(u64, u64)>, promoted: &mut Vec<Retired>) {
    if PENDING_SINCE_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let snapshot = snapshot_open(open_scratch);
    promote_clear(&PENDING_SINCE, &PENDING_SINCE_COUNT, &snapshot, &clocks.lanes, promoted);
    *open_scratch = snapshot.entries;
    if !promoted.is_empty() {
        let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        retired.append(promoted);
        RETIRED_COUNT.store(retired.len(), Ordering::Release);
    }
}

fn promote_clear(
    pending: &Mutex<Vec<PendingSince>>,
    count: &AtomicUsize,
    snapshot: &OpenSnapshot,
    lanes: &[LaneState],
    promoted: &mut Vec<Retired>,
) {
    promoted.clear();
    {
        let mut pending = pending.lock().unwrap_or_else(|e| e.into_inner());
        let table = crate::d3d12x::bindless_split::committed();
        promote_pending_since_with(&mut pending, snapshot, table, [0; LANES], promoted);
        count.store(pending.len(), Ordering::Release);
    }
    if promoted.is_empty() {
        return;
    }
    let points = active_lane_points(lanes);
    for item in promoted.iter_mut() {
        item.points = points;
    }
}

fn collect_into(clocks: &Clocks, dead: &mut Vec<Retired>) {
    if RETIRED_COUNT.load(Ordering::Acquire) == 0 {
        return;
    }
    let done = completed_lanes(clocks);
    dead.clear();
    {
        let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        if retired.is_empty() {
            RETIRED_COUNT.store(0, Ordering::Release);
            return;
        }
        extract_completed(&mut retired, &done, dead);
        RETIRED_COUNT.store(retired.len(), Ordering::Release);
    }
    if !dead.is_empty() {
        crate::vk::tape::drain();
    }
    dead.clear();
}

struct Reaper {
    parked: AtomicBool,
    lock: Mutex<bool>,
    wake: Condvar,
}

static REAPER: OnceLock<Option<Reaper>> = OnceLock::new();

fn reaper() -> Option<&'static Reaper> {
    clocks()?;
    REAPER
        .get_or_init(|| {
            match crate::host_thread::spawn(pengvin_linux::thread::Class::Io, "pengvin-retire", reaper_loop) {
                Ok(_) => Some(Reaper {
                    parked: AtomicBool::new(false),
                    lock: Mutex::new(true),
                    wake: Condvar::new(),
                }),
                Err(error) => {
                    tracing::error!(%error, "could not start the retirement reaper");
                    None
                }
            }
        })
        .as_ref()
}

fn wake_reaper() {
    let Some(r) = reaper() else {
        return;
    };
    if r.parked.load(Ordering::SeqCst) {
        let mut active = r.lock.lock().unwrap_or_else(|e| e.into_inner());
        *active = true;
        r.wake.notify_one();
    }
}

const REAPER_POLL: std::time::Duration = std::time::Duration::from_millis(2);
const REAPER_POLL_FEWER: std::time::Duration = std::time::Duration::from_millis(4);
const PENDING_SWEEP_INTERVAL: std::time::Duration = std::time::Duration::from_millis(24);

fn reaper_loop() {
    crate::topology::pin_background_worker();
    let (Some(clocks), Some(r)) = (clocks(), reaper()) else {
        return;
    };
    let mut open_scratch = Vec::new();
    let mut promoted = Vec::new();
    let mut dead = Vec::new();
    let mut last_pending_sweep: Option<std::time::Instant> = None;
    let mut standstill = super::standstill::Standstill::default();
    loop {
        if last_pending_sweep.is_none_or(|t| t.elapsed() >= PENDING_SWEEP_INTERVAL) {
            sweep_pending_since(clocks, &mut open_scratch, &mut promoted);
            last_pending_sweep = Some(std::time::Instant::now());
        }
        collect_into(clocks, &mut dead);
        standstill.look(|| unfinished_lanes(clocks));
        super::readback::drain_completed();
        if PENDING_SINCE_COUNT.load(Ordering::Acquire) == 0
            && RETIRED_COUNT.load(Ordering::Acquire) == 0
            && !super::readback::needs_reaper()
        {
            last_pending_sweep = None;
            let mut active = r.lock.lock().unwrap_or_else(|e| e.into_inner());
            r.parked.store(true, Ordering::SeqCst);
            while PENDING_SINCE_COUNT.load(Ordering::SeqCst) == 0
                && RETIRED_COUNT.load(Ordering::SeqCst) == 0
                && !super::readback::needs_reaper()
            {
                *active = false;
                active = r.wake.wait(active).unwrap_or_else(|e| e.into_inner());
            }
            r.parked.store(false, Ordering::Release);
        } else {
            std::thread::sleep(if super::readback::needs_reaper() { REAPER_POLL } else { REAPER_POLL_FEWER });
        }
    }
}

fn image_barriers(inits: &[ImageInit]) -> Vec<VkImageMemoryBarrier2> {
    inits
        .iter()
        .map(|i| VkImageMemoryBarrier2::transition(
            i.image.image,
            VkImageSubresourceRange::whole(i.image.format_info.aspect_mask(), i.image.desc.mip_levels.max(1), i.layers()),
            (i.image.desc.initial_layout(i.image.linear) as u32, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0),
            (VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT),
        ))
        .collect()
}

pub(crate) fn last_point(lane: usize) -> Option<(VkSemaphore, u64)> {
    let clocks = clocks()?;
    let l = clocks.lanes.get(lane)?;
    let last = LAST[lane].load(Ordering::Acquire);
    (last != 0).then_some((l.sem, last))
}

pub(super) fn lane_passed(sem: VkSemaphore, point: u64) -> bool {
    let Some(vk) = backend::get() else {
        return false;
    };
    let mut lanes = vk.clocks.lanes.iter().enumerate();
    lanes.any(|(k, lane)| lane.sem == sem && !vk.lane_is_dma(k) && lane.through(vk, point) >= point)
}

pub(super) fn lane_joins(lane: usize) -> bool {
    backend::get().is_some_and(|vk| !vk.lane_is_dma(lane))
}

pub(super) fn lane_is_deep(lane: usize) -> bool {
    let Some((vk, clock)) = backend::get().and_then(|vk| Some((vk, vk.clocks.lanes.get(lane)?))) else {
        return false;
    };
    let oldest = clock.jobs[0].load(Ordering::Acquire);
    oldest != 0 && clock.through(vk, oldest) < oldest
}

pub(super) fn lane_backlog(lane: usize) -> u64 {
    let Some((vk, clock)) = backend::get().and_then(|vk| Some((vk, vk.clocks.lanes.get(lane)?))) else {
        return 0;
    };
    let last = LAST[lane].load(Ordering::Acquire);
    last.saturating_sub(clock.through(vk, last))
}

pub(crate) fn assign(kind: QueueKind) -> usize {
    let Some(vk) = backend::get() else { return GRAPHICS };
    let mut queues = vk.clocks.queues.lock().unwrap_or_else(|e| e.into_inner());
    let open = match kind {
        QueueKind::Compute => vk.ctx.host().title_compute_lanes().saturating_add(1).min(vk.clocks.lanes.len()),
        _ => vk.clocks.lanes.len(),
    };
    let lane = pick_lane(kind, &queues[..open], |l| vk.lane_is_dma(l), vk.kept_lane());
    queues[lane] += 1;
    lane
}

fn pick_lane(kind: QueueKind, assigned: &[u32], is_dma: impl Fn(usize) -> bool, urgent: Option<usize>) -> usize {
    let least = |dma: bool| {
        (1..assigned.len())
            .filter(|&l| Some(l) != urgent && is_dma(l) == dma)
            .min_by_key(|&l| assigned[l])
    };
    match kind {
        QueueKind::Graphics => GRAPHICS,
        QueueKind::Compute => least(false).unwrap_or(GRAPHICS),
        QueueKind::Transfer => least(true).or_else(|| least(false)).unwrap_or(GRAPHICS),
    }
}

pub(crate) fn unassign(lane: usize) {
    if let Some(clocks) = clocks() {
        let mut queues = clocks.queues.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(n) = queues.get_mut(lane) {
            *n = n.saturating_sub(1);
        }
    }
}

pub(crate) use crate::console_side::Shift;

struct Mover {
    lane: usize,
    cmd: VkCommandBuffer,
    sem: VkSemaphore,
}

static MOVER: OnceLock<Option<Mover>> = OnceLock::new();
static MOVES: AtomicU64 = AtomicU64::new(0);

fn mover() -> Option<&'static Mover> {
    MOVER
        .get_or_init(|| {
            let vk = backend::get()?;
            let lane = mover_lane(vk.lanes().clamp(1, LANES), vk.kept_lane());
            let pool = vk.create_family_pool(vk.lane_family(lane))?;
            let cmd = vk.allocate_command_buffer(pool, false)?;
            let sem = vk.ctx.create_timeline_semaphore(0).ok()?;
            (vk.begin_command_buffer(cmd) && vk.end_command_buffer(cmd)).then_some(Mover { lane, cmd, sem })
        })
        .as_ref()
}

fn mover_lane(lanes: usize, urgent: Option<usize>) -> usize {
    (1..lanes).rev().find(|&l| Some(l) != urgent).unwrap_or(GRAPHICS)
}

pub(super) fn nanos(d: std::time::Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

pub(crate) fn quiet(timeout: std::time::Duration) -> bool {
    let (Some(vk), Some(clocks)) = (backend::get(), clocks()) else {
        return true;
    };
    let points: Vec<(VkSemaphore, u64)> = clocks
        .lanes
        .iter()
        .enumerate()
        .filter_map(|(k, l)| {
            let v = LAST[k].load(Ordering::Acquire);
            (v != 0).then_some((l.sem, v))
        })
        .collect();
    vk.wait_semaphores(&points, false, nanos(timeout))
}

pub(crate) fn shift(force: bool, place: impl FnOnce() -> bool, timeout: std::time::Duration) -> Shift {
    let (Some(vk), Some(mover)) = (backend::get(), mover()) else {
        return Shift::Unmoved;
    };
    let value = {
        let _mover_guard = MOVER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let last = MOVES.load(Ordering::Acquire);
        if last != 0 && vk.semaphore_value(mover.sem) < last {
            return Shift::Pending;
        }
        let clocks = &vk.clocks;
        if !force {
            if unfinished_lanes(clocks).is_some() {
                return Shift::Busy;
            }
        }
        if !place() {
            return Shift::Unmoved;
        }
        let value = last + 1;
        let ready = if vk.ctx.title_provider().ok().and_then(crate::vk::provider::Provider::arena).is_some() {
            hold_lane_and_feed(vk, &clocks.lanes[mover.lane]).map(|(guard, waits)| (Some(guard), waits))
        } else {
            Ok((None, Vec::new()))
        };
        let sent = match ready {
            Ok((_lane, card_waits)) => {
                let _named = super::sends::naming(super::sends::Kind::Mover);
                vk.queue_submit2_with_card(mover.lane, &[mover.cmd], &[], &[(mover.sem, value)], &card_waits)
            }
            Err(res) => Err(res),
        };
        if let Err(res) = sent {
            tracing::warn!(res, "title memory moves not started off the title's submissions");
            return Shift::Moved;
        }
        MOVES.store(value, Ordering::Release);
        value
    };
    vk.wait_semaphores(&[(mover.sem, value)], false, nanos(timeout));
    Shift::Moved
}

pub(crate) fn memory_barrier(cmd: VkCommandBuffer) {
    let Some(vk) = backend::get() else {
        return;
    };
    vk.ctx.memory_barrier(cmd);
}

fn work_lane(clocks: &Clocks, done: &[u64; LANES], from: usize) -> usize {
    if crate::vk::tape::one_queue() && !super::queue::card_waits_running() {
        return GRAPHICS;
    }
    let vk = backend::get();
    choose_work_lane(
        clocks.lanes.len(),
        done,
        |l| LAST[l].load(Ordering::Acquire),
        |l| vk.is_some_and(|vk| vk.lane_is_dma(l)),
        vk.and_then(|vk| vk.kept_lane()),
        from,
        !super::queue::card_waits_running(),
    )
}

fn choose_work_lane(
    lanes: usize,
    done: &[u64; LANES],
    last_of: impl Fn(usize) -> u64,
    dma: impl Fn(usize) -> bool,
    urgent: Option<usize>,
    from: usize,
    prefer_compute: bool,
) -> usize {
    let usable = |l: usize| !dma(l) && Some(l) != urgent;
    let least_busy_compute = || {
        (1..lanes)
            .filter(|&l| usable(l))
            .min_by_key(|&l| last_of(l).saturating_sub(done[l]))
    };
    // A graphics prologue behind a long draw also holds up the other lanes waiting for it.
    // Let it overlap the draw. A title memory wait can need later work to release
    // it, so work_lane disables this choice while such a wait is outstanding.
    if prefer_compute && from == GRAPHICS {
        return least_busy_compute().unwrap_or(GRAPHICS);
    }
    (1..lanes)
        .chain([GRAPHICS])
        .filter(|&l| usable(l))
        .find(|&l| done[l] >= last_of(l))
        .or_else(|| usable(from).then_some(from))
        .or_else(least_busy_compute)
        .unwrap_or(GRAPHICS)
}

fn collect_images(mut earlier: Vec<RetileJob>) -> (ImageWork, u64) {
    let (stolen, batch) = URGENT_QUEUE.steal();
    for item in &stolen {
        item.job.image.set_urgent_init_pending(false);
    }
    let (mut pending, mut work) = URGENT_QUEUE.collect(batch, crate::d3d12x::textures::take_pending, take_images);
    let sort = !earlier.is_empty() || !stolen.is_empty() || !work.retiles.is_empty();
    pending.append(&mut work.retiles);
    if earlier.is_empty() {
        std::mem::swap(&mut earlier, &mut pending);
    }
    work.retiles = earlier;
    for item in stolen {
        work.urgent(item.job);
    }
    work.retiles.append(&mut pending);
    if sort {
        crate::d3d12x::textures::sort_retile_jobs(&mut work.retiles);
    }
    (work, batch)
}

fn pending_commits(batch: u64) -> bool {
    let waiting = URGENT_QUEUE.has_in_flight(batch);
    if crate::d3d12x::bindless_split::any_dirty() {
        return true;
    }
    if waiting {
        URGENT_QUEUE.wait_batch_submitted(batch);
    }
    crate::d3d12x::textures::promotions_pending() || (waiting && crate::d3d12x::bindless_split::any_dirty())
}

static COMPUTE_SENT_AT: AtomicU64 = AtomicU64::new(0);
const COMPUTE_RECENT: u64 = 2;

fn title_computes() -> bool {
    let at = COMPUTE_SENT_AT.load(Ordering::Relaxed);
    at != 0 && backend::presents_completed().saturating_sub(at) <= COMPUTE_RECENT
}

fn lane_beside(
    vk: &backend::VkBackend,
    clocks: &Clocks,
    lane: usize,
    prev: u64,
    work: &ImageWork,
    done: &[u64; LANES],
) -> Option<usize> {
    let mut images = work.inits.iter().map(|i| &i.image).chain(work.retiles.iter().map(|job| &job.image));
    if images.any(|image| image.format_info.is_depth_stencil()) {
        return None;
    }
    let spare = || {
        (1..clocks.lanes.len()).rev().filter(|&l| l != lane && !vk.lane_is_dma(l) && Some(l) != vk.kept_lane())
    };
    let idle = |l: usize| done[l] >= clocks.lanes[l].claimed.load(Ordering::Acquire);
    let pending = prologue_pending(vk, clocks.prologue_sem, prev);
    let after_last = || pending.then(|| spare().find(|&l| clocks.lanes[l].ends_in_prologue(prev))).flatten();
    if lane != GRAPHICS {
        return if idle(lane) { None } else { after_last().or_else(|| spare().find(|&l| idle(l))) }.or(Some(lane));
    }
    let apart = title_computes().then_some(lane);
    if !lane_is_deep(lane) {
        return apart;
    }
    after_last()
        .or_else(|| {
            let clear = !pending || clocks.lanes[lane].well_past_prologue(prev);
            clear.then(|| spare().find(|&l| idle(l))).flatten()
        })
        .or(apart)
}

struct RecordedPrologue {
    barred: bool,
    descriptors_only: bool,
    required: bool,
    cmd: VkCommandBuffer,
    inits: Vec<ImageInit>,
    used: crate::d3d12x::textures::RetileHold,
    compacts: Vec<crate::d3d12x::textures::CompactDone>,
    commits: Option<crate::d3d12x::bindless_split::Commits>,
    /// The NV05 pager's staged title writes copied into its card memory (`pager_vram`).
    vram: Option<crate::pager_vram::Upload>,
    streamed: Option<crate::d3d12x::host_textures::send::Recorded<'static>>,
}

fn record_prologue_body(
    vk: &backend::VkBackend,
    cmd: VkCommandBuffer,
    ImageWork { mut inits, retiles }: ImageWork,
    mut compacts: Vec<crate::d3d12x::textures::CompactDone>,
    tail: Tail,
) -> Result<RecordedPrologue, (VkResult, Vec<ImageInit>)> {
    let streamed = !matches!(tail, Tail::Urgent(_) | Tail::Uploads);
    let copied = tail.copied();
    let barred = streamed && in_order::own();
    if barred {
        memory_barrier(cmd);
    }
    // Placed chunks' copies first: the retiles below may read a chunk placed since the last
    // prologue, from card memory. The upload ends with a barrier.
    let mut vram = match tail {
        Tail::Uploads | Tail::Prologue(_) | Tail::AfterDma(..) => crate::pager_vram::record(vk, cmd),
        Tail::Streamed | Tail::Urgent(_) => None,
    };
    if !inits.is_empty() {
        crate::vk::retile::cmd_image_barriers(vk.ctx, cmd, &image_barriers(&inits));
        record_zeros(vk, cmd, &inits);
    }
    let streamed = if streamed && crate::d3d12x::streamed::queued() {
        super::pass_time::inner(cmd, super::pass_time::Inner::Retiles);
        vk.ctx.retiler().ok().map(|retiler| {
            let mut recorded = crate::d3d12x::streamed::record(retiler, cmd);
            crate::d3d12x::streamed::make_first_shows(&mut recorded, pending_before(&sent_lanes(), &completed_lanes(&vk.clocks)));
            recorded
        })
    } else {
        None
    };
    let mut required = !inits.is_empty() || !retiles.is_empty() || !compacts.is_empty() || vram.is_some();
    let mut used = crate::d3d12x::textures::RetileHold::with_capacity(retiles.len());
    if !retiles.is_empty() {
        memory_barrier(cmd);
        crate::d3d12x::textures::time_retiles(cmd, &retiles);
        used.record(cmd, retiles);
    }
    if !compacts.is_empty() {
        memory_barrier(cmd);
        super::pass_time::inner(cmd, super::pass_time::Inner::Retiles);
        crate::d3d12x::textures::record_compactions(cmd, &mut compacts);
    }
    memory_barrier(cmd);
    let mut commits = None;
    match tail {
        Tail::Prologue(batch) | Tail::AfterDma(batch, _) => {
            commits = crate::d3d12x::bindless_split::record_prologue_commits_synced(vk, cmd);
            let mut late = ImageWork::default();
            for job in URGENT_QUEUE.sync_before_submit(batch, commits.is_some()) {
                late.urgent(job);
            }
            if !late.inits.is_empty() {
                crate::vk::retile::cmd_image_barriers(vk.ctx, cmd, &image_barriers(&late.inits));
                clear_urgent_init_pending(&late.inits);
                inits.append(&mut late.inits);
                crate::d3d12x::textures::sort_retile_jobs(&mut late.retiles);
                required = true;
                memory_barrier(cmd);
                crate::d3d12x::textures::time_retiles(cmd, &late.retiles);
                used.record(cmd, late.retiles);
                memory_barrier(cmd);
            }
            let promoted = crate::d3d12x::textures::take_promoted();
            if !promoted.is_empty() {
                required = true;
                memory_barrier(cmd);
                crate::d3d12x::textures::time_retiles(cmd, &promoted);
                used.record(cmd, promoted);
                memory_barrier(cmd);
            }
        }
        Tail::Streamed | Tail::Uploads => {}
        Tail::Urgent(copies) => {
            if !copies.is_empty() {
                record_slot_copies(cmd, &copies);
                URGENT_COPIES.fetch_add(copies.len() as u64, Ordering::Relaxed);
            }
        }
    }
    if let Err(res) = vk.try_end_command_buffer(cmd) {
        if res != crate::vk::ffi::VK_ERROR_DEVICE_LOST {
            wait_for_copies(vk, copied);
            clear_urgent_init_pending(&inits);
            used.give_back();
            commits.into_iter().for_each(crate::d3d12x::bindless_split::Commits::give_back);
            vram.into_iter().for_each(crate::pager_vram::Upload::give_back);
        }
        return Err((res, inits));
    }
    vram.iter_mut().for_each(crate::pager_vram::Upload::recorded);
    Ok(RecordedPrologue {
        barred,
        descriptors_only: !required && streamed.is_none() && commits.is_some(),
        required: required || commits.is_some(),
        cmd,
        inits,
        used,
        compacts,
        commits,
        vram,
        streamed,
    })
}

fn wait_for_copies(vk: &backend::VkBackend, copied: Option<(VkSemaphore, u64)>) {
    if let Some((sem, value)) = copied
        && let Err(res) = vk.ctx.wait_card(sem, value)
    {
        tracing::warn!(res, "the copies a refused prologue follows were not waited for");
    }
}

fn recorded_again(clocks: &Clocks, res: VkResult, pauses: &mut impl Iterator<Item = std::time::Duration>) -> bool {
    if res == crate::vk::ffi::VK_ERROR_DEVICE_LOST || clocks.prologue_failure.get().is_some() {
        return false;
    }
    let Some(pause) = pauses.next() else { return false };
    tracing::warn!(res, "the driver refused the commands required before a submission, which are recorded again");
    std::thread::sleep(pause);
    true
}

fn publish_failure(
    failure: &OnceLock<VkResult>,
    res: VkResult,
    clear_inits: impl FnOnce(),
    release: impl FnOnce(),
) {
    // A submitter that stole before this batch was popped can drain dirty
    // retiles as soon as the pending flags clear, without waiting for the batch.
    let _ = failure.set(res);
    clear_inits();
    release();
}

#[cold]
fn prologue_failure(
    clocks: &Clocks,
    step: &str,
    res: VkResult,
    inits: &[ImageInit],
    release: impl FnOnce(),
) -> VkResult {
    publish_failure(&clocks.prologue_failure, res, || clear_urgent_init_pending(inits), release);
    tracing::error!(res, step, "could not send the commands required before submission");
    let why = format!("Failed to send a command prologue with {res} while {step} it").leak();
    super::report_failure(why, res == crate::vk::ffi::VK_ERROR_DEVICE_LOST);
    res
}

fn record_prologue_cmd(
    vk: &backend::VkBackend,
    mut p: PrologueGuard,
    lane: usize,
    done_lane: u64,
    work: ImageWork,
    compacts: Vec<crate::d3d12x::textures::CompactDone>,
    tail: Tail,
    #[cfg(feature = "frame-work")] mark: Option<crate::frame::PresentMark>,
) -> Result<Inline<RecordedPrologue, PrologueGuard>, VkResult> {
    debug_assert!(!vk.lane_is_dma(lane) || matches!(tail, Tail::Uploads), "a prologue on DMA lane {lane}");
    let mut opened = p.lanes[lane].begin(vk, done_lane, vk.lane_family(lane));
    for pause in crate::vk::tape::AGAIN_AFTER {
        if !matches!(opened, Err(res) if res != crate::vk::ffi::VK_ERROR_DEVICE_LOST) {
            break;
        }
        std::thread::sleep(pause);
        opened = p.lanes[lane].begin(vk, done_lane, vk.lane_family(lane));
    }
    let cmd = match opened {
        Ok(cmd) => cmd,
        Err(res) => {
            if res != crate::vk::ffi::VK_ERROR_DEVICE_LOST {
                wait_for_copies(vk, tail.copied());
                work.put_back();
                return Err(res);
            }
            return Err(prologue_failure(&vk.clocks, "opening", res, &work.inits, || drop(p)));
        }
    };
    let record = || record_prologue_body(vk, cmd, work, compacts, tail);
    #[cfg(feature = "frame-work")]
    let record = || super::work::prologue(mark, lane, cmd, record);
    match record() {
        Ok(rec) => Ok(Inline { rec, p }),
        Err((res, inits)) => {
            p.lanes[lane].spare.push((cmd, 0));
            if res != crate::vk::ffi::VK_ERROR_DEVICE_LOST {
                ImageWork { inits, retiles: Vec::new() }.put_back();
                return Err(res);
            }
            Err(prologue_failure(&vk.clocks, "recording", res, &inits, || drop(p)))
        }
    }
}

fn submit_standalone_prologue(
    clocks: &Clocks,
    vk: &backend::VkBackend,
    lane: usize,
    work: Inline<RecordedPrologue, PrologueGuard>,
    after: Option<(VkSemaphore, u64)>,
    mark: Option<crate::frame::PresentMark>,
) -> Result<Streamed, VkResult> {
    let prev = work.p.last;
    let point = prev + 1;
    let mut waits: Vec<(VkSemaphore, u64)> = Vec::new();
    if !clocks.lanes[lane].follows_prologue(work.rec.barred, prev) && prologue_pending(vk, clocks.prologue_sem, prev) {
        waits.push((clocks.prologue_sem, prev));
    }
    if let Some(after) = after {
        waits.push(after);
    }
    waits.extend(urgent_pending(clocks, vk));
    let (mut lane_last, card_waits) = match hold_lane_and_feed(vk, &clocks.lanes[lane]) {
        Ok(ready) => ready,
        Err(res) => return Err(work.unsent(clocks, lane, res)),
    };
    let value = *lane_last + 1;
    clocks.lanes[lane].claimed.store(value, Ordering::Release);
    let signals = [(clocks.lanes[lane].sem, value), (clocks.prologue_sem, point)];
    let sent = {
        let _named = super::sends::naming(super::sends::Kind::Prologue);
        vk.queue_submit_batches(lane, &[work.rec.cmd], &waits, &signals, &card_waits, false, false, mark)
    };
    if let Err(res) = sent {
        clocks.lanes[lane].claimed.store(*lane_last, Ordering::Release);
        drop(lane_last);
        return Err(work.unsent(clocks, lane, res));
    }
    let Inline { mut p, mut rec } = work;
    *lane_last = value;
    LAST[lane].store(value, Ordering::Release);
    (p.last, p.alone) = (point, true);
    clocks.lanes[lane].took_prologue(point, value);
    PROLOGUE_LAST.store(point, Ordering::Release);
    p.lanes[lane].spare.push((rec.cmd, value));
    drop(lane_last);
    clear_urgent_init_pending(&rec.inits);
    for c in &mut rec.compacts {
        c.mark_submitted();
    }
    let recorded = rec.streamed.take();
    retire_submitted((rec.inits, rec.used, rec.compacts, rec.commits, rec.vram));
    Ok(Streamed { recorded, lane, value })
}

/// An inline prologue: the fields drop in order, so `rec` goes first while `clocks.prologue` is still held and its streamed ops requeue under the lock.
struct Inline<R, G> {
    rec: R,
    p: G,
}

impl Inline<RecordedPrologue, PrologueGuard> {
    #[cold]
    fn unsent(self, clocks: &Clocks, lane: usize, res: VkResult) -> VkResult {
        let Self { mut p, mut rec } = self;
        p.lanes[lane].spare.push((rec.cmd, 0));
        drop(rec.streamed.take());
        let release = || {
            clear_urgent_init_pending(&rec.inits);
            drop(p);
            retire_submitted((rec.inits, rec.used, rec.compacts, rec.commits, rec.vram));
        };
        if rec.required || res == crate::vk::ffi::VK_ERROR_DEVICE_LOST {
            prologue_failure(clocks, "sending", res, &[], release)
        } else {
            release();
            res
        }
    }
}

#[must_use = "a prologue's streamed ops are given to streamed_submitted once clocks.prologue is let go"]
struct Streamed {
    recorded: Option<crate::d3d12x::host_textures::send::Recorded<'static>>,
    lane: usize,
    value: u64,
}

fn streamed_submitted(streamed: Streamed) {
    if let Some(recorded) = streamed.recorded {
        let (sent, shows) = crate::d3d12x::streamed::submitted(recorded);
        retire_submitted(sent);
        if shows.is_empty() {
            return;
        }
        let mut before = sent_lanes();
        before[streamed.lane] = 0;
        retire_at(streamed.lane, streamed.value, ShowsAtPoint { shows: Some(shows), before });
    }
}

fn sent_lanes() -> [u64; LANES] {
    std::array::from_fn(|k| LAST[k].load(Ordering::Acquire))
}

struct ShowsAtPoint {
    shows: Option<crate::d3d12x::host_textures::send::Shows>,
    before: [u64; LANES],
}

impl Drop for ShowsAtPoint {
    fn drop(&mut self) {
        if let Some(shows) = self.shows.take() {
            let done = clocks().map_or([u64::MAX; LANES], completed_lanes);
            crate::d3d12x::streamed::make_shows(shows, pending_before(&self.before, &done));
        }
    }
}

pub(super) fn retire_at<T: Send + 'static>(lane: usize, value: u64, thing: T) {
    let mut points = [0; LANES];
    points[lane] = value;
    retire_points(points, thing);
}

pub(super) fn retire_points<T: Send + 'static>(points: Points, thing: T) {
    push_retired(Retired {
        points,
        _thing: Box::new(thing),
    });
}

fn pending_before(before: &[u64; LANES], done: &[u64; LANES]) -> bool {
    before.iter().zip(done).any(|(&b, &d)| b > d)
}

pub(crate) fn send_streamed_now() -> Result<(), VkResult> {
    let (Some(vk), Some(clocks)) = (backend::get(), clocks()) else {
        return Ok(());
    };
    let p = clocks.lock_prologue();
    if !crate::d3d12x::streamed::queued() {
        return Ok(());
    }
    let done = completed_lanes(clocks);
    let lane = work_lane(clocks, &done, GRAPHICS);
    let work = record_prologue_cmd(vk, p, lane, done[lane], ImageWork::default(), Vec::new(), Tail::Streamed, #[cfg(feature = "frame-work")] None)?;
    let streamed = submit_standalone_prologue(clocks, vk, lane, work, None, None)?;
    streamed_submitted(streamed);
    Ok(())
}

/// Sends what the title's next submission would bring along: its images, its uploads and the descriptors written since the last one.
pub(super) fn send_prologue_now() -> Result<(), VkResult> {
    let Some(vk) = backend::get() else { return Ok(()) };
    let clocks = &vk.clocks;
    let mut pauses = crate::vk::tape::AGAIN_AFTER.into_iter();
    while let Some(Uploads { p, work, compacts, urgent }) = uploads(clocks, vk, GRAPHICS)? {
        let done = completed_lanes(clocks);
        let lane = if work.needs_graphics() { GRAPHICS } else { work_lane(clocks, &done, GRAPHICS) };
        let work = match record_prologue_cmd(vk, p, lane, done[lane], work, compacts, Tail::Prologue(urgent), #[cfg(feature = "frame-work")] None) {
            Ok(work) => work,
            Err(res) if recorded_again(clocks, res, &mut pauses) => continue,
            Err(res) => return Err(res),
        };
        let streamed = submit_standalone_prologue(clocks, vk, lane, work, None, None)?;
        streamed_submitted(streamed);
        break;
    }
    Ok(())
}

const BESIDE_BYTES: u64 = 512 << 10;

fn send_uploads_beside(clocks: &'static Clocks, vk: &backend::VkBackend, lane: usize) -> Result<(), VkResult> {
    if lane != GRAPHICS || !UPLOADS_BESIDE.on() || !vk.copies_on_dma() || super::queue::card_waits_running()
        || crate::pager_vram::waiting_bytes() < BESIDE_BYTES
    {
        return Ok(());
    }
    let done = completed_lanes(clocks);
    let behind = |l: usize| LAST[l].load(Ordering::Acquire).saturating_sub(done[l]);
    let Some(beside) = (1..clocks.lanes.len()).filter(|&l| vk.lane_is_dma(l)).min_by_key(|&l| behind(l)) else {
        return Ok(());
    };
    if behind(lane) == 0 {
        return Ok(());
    }
    let p = clocks.lock_prologue();
    if !p.alone && prologue_pending(vk, clocks.prologue_sem, p.last) {
        return Ok(());
    }
    let work = match record_prologue_cmd(vk, p, beside, done[beside], ImageWork::default(), Vec::new(), Tail::Uploads, #[cfg(feature = "frame-work")] None) {
        Ok(work) => work,
        Err(res) => return clocks.prologue_failure.get().map_or(Ok(()), |_| Err(res)),
    };
    let streamed = submit_standalone_prologue(clocks, vk, beside, work, None, None)?;
    streamed_submitted(streamed);
    Ok(())
}

fn flush_after_dma(clocks: &'static Clocks, vk: &backend::VkBackend, from: usize, retiles: Vec<RetileJob>, after: (VkSemaphore, u64)) -> Result<(), VkResult> {
    for r in &retiles {
        crate::d3d12x::textures::prepare_retile_job(r);
    }
    let mut retiles = retiles;
    let mut pauses = crate::vk::tape::AGAIN_AFTER.into_iter();
    loop {
        crate::d3d12x::textures::prepare_pending_unlocked();
        crate::d3d12x::bindless_split::sync_table_writes();
        let p = clocks.lock_prologue();
        crate::d3d12x::bindless_split::sync_table_writes();
        let (work, popped_batch) = collect_images(std::mem::take(&mut retiles));
        if work.is_empty() && !pending_commits(popped_batch) {
            return clocks.prologue_failure.get().copied().map_or(Ok(()), Err);
        }
        let done = completed_lanes(clocks);
        let lane = if work.needs_graphics() {
            GRAPHICS
        } else {
            work_lane(clocks, &done, from)
        };
        let work = match record_prologue_cmd(vk, p, lane, done[lane], work, Vec::new(), Tail::AfterDma(popped_batch, after), #[cfg(feature = "frame-work")] None) {
            Ok(work) => work,
            Err(res) if recorded_again(clocks, res, &mut pauses) => continue,
            Err(res) => return Err(res),
        };
        let streamed = submit_standalone_prologue(clocks, vk, lane, work, Some(after), None)?;
        streamed_submitted(streamed);
        return Ok(());
    }
}

// Lock order, prologue path: `clocks.prologue` -> `URGENT_QUEUE.state` (leaf) / texture store / `ENGINE` (leaf) -> `clocks.lanes[lane].lock` -> `VkQueueHandle::lock`.
// Urgent worker: `URGENT_QUEUE.state`, then `ENGINE` (dropped before recording), then `clocks.urgent_pool` -> `clocks.lanes[urgent].lock` -> `VkQueueHandle::lock`.

#[derive(Clone, Copy, Debug)]
pub(crate) struct UrgentSlotCopy {
    pub src_buf: VkBuffer,
    pub src_off: u64,
    pub dst_buf: VkBuffer,
    pub dst_off: u64,
    pub bytes: u64,
}

enum Tail {
    Uploads,
    Prologue(u64),
    AfterDma(u64, (VkSemaphore, u64)),
    Streamed,
    Urgent(Vec<UrgentSlotCopy>),
}

impl Tail {
    fn copied(&self) -> Option<(VkSemaphore, u64)> {
        match self {
            Self::AfterDma(_, after) => Some(*after),
            _ => None,
        }
    }
}

const MAX_URGENT_BATCH: usize = 64;
const URGENT_BATCH_IMMEDIATE: usize = 16;
const URGENT_COALESCE_WINDOW: std::time::Duration = std::time::Duration::from_millis(1);

struct UrgentItem<J> {
    job: J,
    slot: Option<(u64, [u32; 8])>,
}

struct UrgentQueueState<J> {
    pending: std::collections::VecDeque<UrgentItem<J>>,
    popped_batch: u64,
    submitted_batch: u64,
    #[cfg(test)]
    parked: usize,
}

struct UrgentQueue<J> {
    state: Mutex<UrgentQueueState<J>>,
    work_cv: Condvar,
    done_cv: Condvar,
    submitted_fast: AtomicU64,
    #[cfg(test)]
    parked_cv: Condvar,
}

impl<J> UrgentQueue<J> {
    const fn new() -> Self {
        Self {
            state: Mutex::new(UrgentQueueState {
                pending: std::collections::VecDeque::new(),
                popped_batch: 0,
                submitted_batch: 0,
                #[cfg(test)]
                parked: 0,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
            submitted_fast: AtomicU64::new(0),
            #[cfg(test)]
            parked_cv: Condvar::new(),
        }
    }

    #[cfg(test)]
    fn parking(&self, s: &mut UrgentQueueState<J>) {
        s.parked += 1;
        self.parked_cv.notify_all();
    }

    #[cfg(test)]
    fn unparked(&self, s: &mut UrgentQueueState<J>) {
        s.parked -= 1;
    }

    #[cfg(test)]
    fn await_parked(&self, at_least: usize) {
        let s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let (_s, waited) = self
            .parked_cv
            .wait_timeout_while(s, std::time::Duration::from_secs(10), |s| s.parked < at_least)
            .unwrap_or_else(|e| e.into_inner());
        assert!(!waited.timed_out(), "{at_least} threads never parked on the urgent queue");
    }

    fn push(&self, item: UrgentItem<J>) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.pending.push_back(item);
        let len = s.pending.len();
        drop(s);
        if len == 1 || len == URGENT_BATCH_IMMEDIATE {
            self.work_cv.notify_one();
        }
    }

    fn steal(&self) -> (Vec<UrgentItem<J>>, u64) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let stolen = if s.pending.is_empty() {
            Vec::new()
        } else {
            s.pending.drain(..).collect()
        };
        (stolen, s.popped_batch)
    }

    fn collect<I>(
        &self,
        batch: u64,
        mut notices: impl FnMut() -> (Vec<J>, bool),
        images: impl FnOnce() -> I,
    ) -> (Vec<J>, I) {
        let in_flight = self.has_in_flight(batch);
        let (mut jobs, deferred) = notices();
        if deferred && in_flight {
            self.wait_batch_submitted(batch);
            jobs.extend(notices().0);
        }
        (jobs, images())
    }

    fn has_in_flight(&self, target_batch: u64) -> bool {
        target_batch != 0 && self.submitted_fast.load(Ordering::Acquire) < target_batch
    }

    fn wait_batch_submitted(&self, target_batch: u64) {
        if target_batch == 0 || self.submitted_fast.load(Ordering::Acquire) >= target_batch {
            return;
        }
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while s.submitted_batch < target_batch {
            #[cfg(test)]
            self.parking(&mut s);
            s = self.done_cv.wait(s).unwrap_or_else(|e| e.into_inner());
            #[cfg(test)]
            self.unparked(&mut s);
        }
        drop(s);
    }

    fn sync_before_submit(&self, batch: u64, had_commits: bool) -> Vec<J> {
        if !had_commits {
            self.wait_batch_submitted(batch);
            return Vec::new();
        }
        let (pending, popped) = self.steal();
        self.wait_batch_submitted(popped.max(batch));
        pending.into_iter().map(|item| item.job).collect()
    }

    #[cfg(test)]
    fn pop_batch(
        &self,
        max_batch: usize,
        min_immediate: usize,
        coalesce_window: std::time::Duration,
    ) -> (Vec<UrgentItem<J>>, u64) {
        let (batch, id, ()) = self.claim_batch(max_batch, min_immediate, coalesce_window, || Some(()));
        (batch, id)
    }

    fn claim_batch<T>(
        &self,
        max_batch: usize,
        min_immediate: usize,
        coalesce_window: std::time::Duration,
        mut claim: impl FnMut() -> Option<T>,
    ) -> (Vec<UrgentItem<J>>, u64, T) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            while s.pending.is_empty() {
                s = self.work_cv.wait(s).unwrap_or_else(|e| e.into_inner());
            }
            if !coalesce_window.is_zero() && s.pending.len() < min_immediate {
                let deadline = std::time::Instant::now() + coalesce_window;
                while !s.pending.is_empty() && s.pending.len() < min_immediate {
                    let Some(rem) = deadline.checked_duration_since(std::time::Instant::now()) else {
                        break;
                    };
                    #[cfg(test)]
                    self.parking(&mut s);
                    let (guard, res) = self.work_cv.wait_timeout(s, rem).unwrap_or_else(|e| e.into_inner());
                    s = guard;
                    #[cfg(test)]
                    self.unparked(&mut s);
                    if res.timed_out() {
                        break;
                    }
                }
                if s.pending.is_empty() {
                    continue;
                }
            }
            // Acquire the frame-generation lending guard outside this leaf lock.
            // A prologue may have stolen everything while we were acquiring it.
            drop(s);
            let target = claim();
            s = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if s.pending.is_empty() {
                continue;
            }
            let Some(target) = target else {
                // Leave each upload and its descriptor together for steal().
                // Once stolen, the next push wakes this worker again.
                #[cfg(test)]
                self.parking(&mut s);
                s = self.work_cv.wait(s).unwrap_or_else(|e| e.into_inner());
                #[cfg(test)]
                self.unparked(&mut s);
                continue;
            };
            let take = s.pending.len().min(max_batch.max(1));
            let batch: Vec<_> = s.pending.drain(..take).collect();
            s.popped_batch += 1;
            let batch_id = s.popped_batch;
            return (batch, batch_id, target);
        }
    }

    fn finish_batch(&self, batch_id: u64) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if batch_id > s.submitted_batch {
            s.submitted_batch = batch_id;
            self.submitted_fast.store(batch_id, Ordering::Release);
        }
        self.done_cv.notify_all();
    }
}

static URGENT_QUEUE: UrgentQueue<RetileJob> = UrgentQueue::new();
static URGENT_WORKER: OnceLock<()> = OnceLock::new();

static URGENT_LAST: AtomicU64 = AtomicU64::new(0);
static URGENT_SENT: AtomicU64 = AtomicU64::new(0);
static URGENT_COPIES: AtomicU64 = AtomicU64::new(0);
static URGENT_FALLBACKS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn urgent_stats() -> (u64, u64, u64) {
    (
        URGENT_SENT.load(Ordering::Relaxed),
        URGENT_COPIES.load(Ordering::Relaxed),
        URGENT_FALLBACKS.load(Ordering::Relaxed),
    )
}

fn note_urgent(counter: &AtomicU64, what: &'static str) {
    let n = counter.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        let (sent, copies, fallbacks) = urgent_stats();
        tracing::info!(what, sent, copies, fallbacks, "urgent lane: retiles sent on the kept compute queue");
    }
}

fn urgent_pending(clocks: &Clocks, vk: &backend::VkBackend) -> Option<(VkSemaphore, u64)> {
    let point = URGENT_LAST.load(Ordering::Acquire);
    if point == 0 {
        return None;
    }
    let lane = clocks.lanes.get(vk.kept_lane()?)?;
    (lane.through(vk, point) < point).then_some((lane.sem, point))
}

fn urgent_target() -> Option<(&'static Clocks, &'static backend::VkBackend, usize)> {
    let vk = backend::get()?;
    let clocks = clocks()?;
    let lane = vk.urgent_lane()?;
    (lane < clocks.lanes.len()).then_some((clocks, vk, lane))
}

pub(crate) fn has_urgent_lane() -> bool {
    urgent_target().is_some()
}

pub(crate) fn record_slot_copies(cmd: VkCommandBuffer, copies: &[UrgentSlotCopy]) {
    let Some(vk) = backend::get() else {
        return;
    };
    if copies.is_empty() {
        return;
    }
    for c in copies {
        let region = backend::VkBufferCopy { srcOffset: c.src_off, dstOffset: c.dst_off, size: c.bytes };
        unsafe { (vk.ctx.dev.cmd_copy_buffer)(cmd, c.src_buf, c.dst_buf, 1, &region) };
    }
    let mem = VkMemoryBarrier2::between(
        (backend::VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, backend::VK_ACCESS_2_TRANSFER_WRITE_BIT),
        (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, crate::d3d12x::bindless_split::slot_reads()),
    );
    unsafe { vk.ctx.barriers(cmd, &[mem], &[], &[]) };
}

impl Commands {
    fn begin(&mut self, vk: &backend::VkBackend, done: u64, family: u32) -> Result<VkCommandBuffer, VkResult> {
        let cmd = self.take_command(
            done,
            || vk.try_create_family_pool(family),
            |pool| vk.try_allocate_command_buffer(pool, false),
            |cmd| vk.reset_command_buffer(cmd),
        )?;
        if let Err(res) = vk.try_begin_command_buffer_for(cmd, 0, || None) {
            vk.free_command_buffers(self.pool, &[cmd]);
            return Err(res);
        }
        Ok(cmd)
    }

    fn take_command(
        &mut self,
        done: u64,
        create: impl FnOnce() -> Result<VkCommandPool, VkResult>,
        allocate: impl FnOnce(VkCommandPool) -> Result<VkCommandBuffer, VkResult>,
        reset: impl FnOnce(VkCommandBuffer) -> Result<(), VkResult>,
    ) -> Result<VkCommandBuffer, VkResult> {
        if let Some(i) = self.spare.iter().position(|&(_, at)| at <= done) {
            reset(self.spare[i].0)?;
            return Ok(self.spare.swap_remove(i).0);
        }
        if self.pool == VK_NULL_HANDLE {
            self.pool = create()?;
        }
        allocate(self.pool)
    }
}

struct FinishBatchGuard(Option<u64>);

impl FinishBatchGuard {
    fn fail(&mut self, clocks: &Clocks, step: &str, res: VkResult, inits: &[ImageInit]) {
        prologue_failure(clocks, step, res, inits, || self.finish());
    }

    fn finish(&mut self) {
        if let Some(batch_id) = self.0.take() {
            URGENT_QUEUE.finish_batch(batch_id);
        }
    }
}

impl Drop for FinishBatchGuard {
    fn drop(&mut self) {
        self.finish();
    }
}

fn submit_urgent_batch(
    clocks: &Clocks,
    vk: &backend::VkBackend,
    lane: usize,
    batch: Vec<UrgentItem<RetileJob>>,
    batch_id: u64,
) {
    let mut finish = FinishBatchGuard(Some(batch_id));
    let mut work = ImageWork { inits: Vec::with_capacity(batch.len()), retiles: Vec::with_capacity(batch.len()) };
    let mut slots = Vec::new();
    for item in batch {
        work.urgent(item.job);
        if let Some(slot) = item.slot {
            slots.push(slot);
        }
    }
    crate::d3d12x::textures::sort_retile_jobs(&mut work.retiles);

    let mut up = clocks.urgent_pool.lock().unwrap_or_else(|e| e.into_inner());
    let sem = clocks.lanes[lane].sem;
    let done = clocks.lanes[lane].through(vk, LAST[lane].load(Ordering::Acquire));
    debug_assert!(!vk.lane_is_dma(lane), "an urgent batch on DMA lane {lane}");
    let cmd = match up.begin(vk, done, vk.lane_family(lane)) {
        Ok(cmd) => cmd,
        Err(res) => {
            drop(up);
            if !slots.is_empty() {
                let mut order = crate::d3d12x::bindless_split::lock_commit_order();
                for &(handle, _) in &slots {
                    order.urgent_failed(handle);
                }
            }
            if res == crate::vk::ffi::VK_ERROR_DEVICE_LOST {
                finish.fail(clocks, "opening", res, &work.inits);
            } else {
                tracing::warn!(res, "the driver refused an urgent retile batch: it waits for the next prologue");
                work.put_back();
                finish.finish();
            }
            return;
        }
    };

    let mut copies = Vec::with_capacity(slots.len());
    let mut leases = Vec::with_capacity(slots.len());
    let mut staged_handles = Vec::with_capacity(slots.len());
    if !slots.is_empty() {
        let mut order = crate::d3d12x::bindless_split::lock_commit_order();
        for (handle, words) in slots {
            match order.stage_single_slot(handle, words) {
                Some(staged) => {
                    copies.push(staged.copy);
                    leases.push(staged.lease);
                    staged_handles.push(handle);
                }
                None => order.urgent_failed(handle),
            }
        }
        drop(order);
    }

    let rec = match record_prologue_body(vk, cmd, work, Vec::new(), Tail::Urgent(copies)) {
        Ok(rec) => rec,
        Err((res, inits)) => {
            up.spare.push((cmd, 0));
            drop(up);
            if !staged_handles.is_empty() {
                let mut order = crate::d3d12x::bindless_split::lock_commit_order();
                for handle in staged_handles {
                    order.urgent_failed(handle);
                }
            }
            if res == crate::vk::ffi::VK_ERROR_DEVICE_LOST {
                finish.fail(clocks, "recording", res, &inits);
            } else {
                tracing::warn!(res, "the driver refused an urgent retile batch: it waits for the next prologue");
                ImageWork { inits, retiles: Vec::new() }.put_back();
                finish.finish();
            }
            return;
        }
    };

    let sent = match hold_lane_and_feed(vk, &clocks.lanes[lane]) {
        Ok((mut lane_last, card_waits)) => {
            let value = *lane_last + 1;
            clocks.lanes[lane].claimed.store(value, Ordering::Release);
            let _named = super::sends::naming(super::sends::Kind::Urgent);
            let sent = vk.queue_submit2_with_card(lane, &[rec.cmd], &[], &[(sem, value)], &card_waits);
            if sent.is_ok() {
                *lane_last = value;
                LAST[lane].store(value, Ordering::Release);
                URGENT_LAST.store(value, Ordering::Release);
                clear_urgent_init_pending(&rec.inits);
                up.spare.push((rec.cmd, value));
            } else {
                clocks.lanes[lane].claimed.store(*lane_last, Ordering::Release);
                up.spare.push((rec.cmd, 0));
            }
            drop(lane_last);
            sent
        }
        Err(res) => {
            up.spare.push((rec.cmd, 0));
            Err(res)
        }
    };
    drop(up);

    match sent {
        Ok(()) => {
            finish.finish();
            note_urgent(&URGENT_SENT, "sent");
            if !leases.is_empty() {
                retire_submitted(leases);
            }
        }
        Err(res) => {
            tracing::error!(res, lane, "vkQueueSubmit2 failed for an urgent retile batch");
            if !staged_handles.is_empty() {
                let mut order = crate::d3d12x::bindless_split::lock_commit_order();
                for handle in staged_handles {
                    order.urgent_failed(handle);
                }
            }
            note_urgent(&URGENT_FALLBACKS, "fallback");
            finish.fail(clocks, "sending", res, &rec.inits);
        }
    }
    retire_submitted((rec.inits, rec.used, rec.compacts, rec.commits, rec.vram));
}

fn urgent_worker_loop() {
    loop {
        let (batch, batch_id, (_lent, (clocks, vk, lane))) = URGENT_QUEUE.claim_batch(
            MAX_URGENT_BATCH,
            URGENT_BATCH_IMMEDIATE,
            URGENT_COALESCE_WINDOW,
            || {
                let lent = crate::vk::framegen::lending();
                Some((lent, urgent_target()?))
            },
        );
        submit_urgent_batch(clocks, vk, lane, batch, batch_id);
    }
}

fn ensure_urgent_worker() {
    URGENT_WORKER.get_or_init(|| {
        let _ = pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Present, "urgent-retile", 0, urgent_worker_loop);
    });
}

pub(super) fn enqueue_urgent(job: RetileJob, slot: Option<(u64, [u32; 8])>) {
    crate::d3d12x::textures::prepare_retile_job(&job);
    ensure_urgent_worker();
    URGENT_QUEUE.push(UrgentItem { job, slot });
}

pub(super) struct SignalSegment<'a> {
    pub(super) cmd_end: usize,
    pub(super) signals: &'a [(VkSemaphore, u64)],
}

pub(crate) fn submit_tracked_signal(
    lane: usize,
    waits: &[(VkSemaphore, u64)],
    signal: (VkSemaphore, u64),
) -> Result<Option<(VkSemaphore, u64)>, VkResult> {
    let seg = [SignalSegment { cmd_end: 0, signals: std::slice::from_ref(&signal) }];
    submit_inner(lane, Batch::default(), waits, &seg, true, Vec::new(), false, None, false, None, None, None)
}

pub(super) fn submit_empty() -> Result<Option<(VkSemaphore, u64)>, VkResult> {
    submit_empty_on(GRAPHICS)
}

pub(super) fn submit_empty_on(lane: usize) -> Result<Option<(VkSemaphore, u64)>, VkResult> {
    let seg = [SignalSegment { cmd_end: 0, signals: &[] }];
    submit_inner(lane, Batch::default(), &[], &seg, false, Vec::new(), false, None, false, None, None, None)
}

pub(super) fn lane_semaphore(lane: usize) -> Option<VkSemaphore> {
    let clocks = clocks()?;
    Some(clocks.lanes[lane.min(clocks.lanes.len() - 1)].sem)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn submit_retaining_fences(
    lane: usize,
    cmds: Batch,
    waits: &[(VkSemaphore, u64)],
    fences: Vec<super::fence::FenceRef>,
    staged: Option<Arc<super::list::a8_copy::Copy>>,
    segments: &[SignalSegment<'_>],
    mark: Option<crate::frame::PresentMark>,
    feed: QueuedFeed,
    tail: Option<Tailing<'_>>,
) -> Result<Option<(VkSemaphore, u64)>, VkResult> {
    let ordered = !fences.is_empty() || segments.iter().any(|s| !s.signals.is_empty());
    submit_inner(lane, cmds, waits, segments, ordered, fences, false, staged, true, mark, Some(feed), tail)
}

#[derive(Clone, Copy)]
pub(super) struct Tailing<'a> {
    pub(super) batch: &'a crate::vk::SubmitBatch,
    pub(super) fence: backend::VkFence,
}

pub(super) fn submit_present(
    lane: usize,
    waits: &[(VkSemaphore, u64)],
    fences: Vec<super::fence::FenceRef>,
    feed: QueuedFeed,
    tail: Option<Tailing<'_>>,
) -> Result<Option<(VkSemaphore, u64)>, VkResult> {
    let seg = [SignalSegment { cmd_end: 0, signals: &[] }];
    submit_inner(lane, Batch::default(), waits, &seg, !fences.is_empty(), fences, true, None, false, None, Some(feed), tail)
}

fn can_inline_prologue(
    lane_is_dma: bool,
    lane: usize,
    must_graphics: bool,
    lane_idle: bool,
    inline_always: bool,
) -> bool {
    !lane_is_dma
        && ((must_graphics && lane == GRAPHICS)
            || (!must_graphics && (lane_idle || inline_always)))
}

struct Uploads {
    p: PrologueGuard,
    work: ImageWork,
    compacts: Vec<crate::d3d12x::textures::CompactDone>,
    urgent: u64,
}

fn uploads(clocks: &'static Clocks, vk: &backend::VkBackend, lane: usize) -> Result<Option<Uploads>, VkResult> {
    crate::d3d12x::textures::prepare_pending_unlocked();
    crate::d3d12x::bindless_split::sync_table_writes();
    send_uploads_beside(clocks, vk, lane)?;

    let p = clocks.lock_prologue();
    crate::d3d12x::bindless_split::sync_table_writes();
    let (work, urgent) = collect_images(Vec::new());
    let compacts = crate::d3d12x::textures::take_compactions();
    let has_work = !work.is_empty()
        || !compacts.is_empty()
        || crate::d3d12x::streamed::queued()
        || crate::pager_vram::staged()
        || pending_commits(urgent);
    Ok(if has_work { Some(Uploads { p, work, compacts, urgent }) } else { None })
}

fn told(cmds: &[VkCommandBuffer], point: (VkSemaphore, u64)) {
    crate::vk::dlssg::submitted(cmds, point);
    super::readback::on_submitted(cmds, point);
    if super::readback::needs_reaper() {
        wake_reaper();
    }
}

#[allow(clippy::too_many_arguments)]
fn submit_inner(
    lane: usize,
    mut batch: Batch,
    waits: &[(VkSemaphore, u64)],
    segments: &[SignalSegment<'_>],
    ordered_completion: bool,
    wait_fences: Vec<super::fence::FenceRef>,
    present: bool,
    staged: Option<Arc<super::list::a8_copy::Copy>>,
    title: bool,
    mark: Option<crate::frame::PresentMark>,
    feed: Option<QueuedFeed>,
    tail: Option<Tailing<'_>>,
) -> Result<Option<(VkSemaphore, u64)>, VkResult> {
    let Some(vk) = backend::get() else {
        return Ok(None);
    };
    let cmds = batch.cmds.as_slice();
    let has_signals = segments.iter().any(|s| !s.signals.is_empty());
    let clocks = &vk.clocks;
    let lane = lane.min(clocks.lanes.len() - 1);
    if let Err(res) = play::settle(cmds) {
        tracing::error!(res, lane, "the driver refused a list recorded on tape");
        if res == crate::vk::ffi::VK_ERROR_DEVICE_LOST {
            super::report_failure("VK_ERROR_DEVICE_LOST recording a command list", true);
        }
        return Err(res);
    }
    super::command_stats::order_replays(vk.ctx, cmds);
    super::readback::submitting(cmds);
    let _named = super::sends::naming(if present {
        super::sends::Kind::Present
    } else if cmds.is_empty() && staged.is_none() && has_signals {
        super::sends::Kind::Signal
    } else {
        super::sends::Kind::Title
    });
    let prefixed;
    let fenced;
    let transient = staged.as_ref().map(|copy| copy.record(lane)).transpose()?;
    let lane_sem = clocks.lanes[lane].sem;
    let prefix = usize::from(transient.is_some());
    let mut submission_cmds = if prefix != 0 {
        prefixed = transient.iter().map(|work| work.cmd).chain(cmds.iter().copied()).collect::<Vec<_>>();
        &prefixed[..]
    } else {
        cmds
    };
    let needs_prologue = submission_reads_title(submission_cmds, present);
    if title && lane != GRAPHICS && needs_prologue && !vk.lane_is_dma(lane) {
        COMPUTE_SENT_AT.store(backend::presents_completed().max(1), Ordering::Relaxed);
    }

    let mut inline_prologue: Option<Inline<RecordedPrologue, PrologueGuard>> = None;
    let mut standalone_streamed = None;

    let mut pauses = crate::vk::tape::AGAIN_AFTER.into_iter();
    while needs_prologue
        && let Some(Uploads { p, work, compacts, urgent }) = uploads(clocks, vk, lane)?
    {
        let done = completed_lanes(clocks);
        let must_graphics = work.needs_graphics();
        let lane_idle = done[lane] >= LAST[lane].load(Ordering::Acquire);
        let can_inline = can_inline_prologue(
            vk.lane_is_dma(lane),
            lane,
            must_graphics,
            lane_idle,
            !super::queue::card_waits_running(),
        ) && !(lane == GRAPHICS + 1 && vk.ctx.host().title_compute_lanes() == 1 && crate::vk::labels::prologue_apart());
        let standalone = if !can_inline {
            Some(if must_graphics { GRAPHICS } else { work_lane(clocks, &done, lane) })
        } else if title
            && lane == GRAPHICS
            && !lane_idle
            && !must_graphics
            && waits.is_empty()
            && vk.ctx.host().gfx11_0()
        {
            let compute = work_lane(clocks, &done, lane);
            (compute != GRAPHICS && done[compute] >= clocks.lanes[compute].claimed.load(Ordering::Acquire))
                .then_some(compute)
        } else if title && !must_graphics && waits.is_empty() && in_order::beside() && !super::queue::card_waits_running() {
            lane_beside(vk, clocks, lane, p.last, &work, &done)
        } else {
            None
        };
        let target = standalone.unwrap_or(lane);
        let work = match record_prologue_cmd(vk, p, target, done[target], work, compacts, Tail::Prologue(urgent), #[cfg(feature = "frame-work")] mark) {
            Ok(work) => work,
            Err(res) if recorded_again(clocks, res, &mut pauses) => continue,
            Err(res) => return Err(res),
        };
        if standalone.is_some() {
            standalone_streamed = Some(submit_standalone_prologue(clocks, vk, target, work, None, mark)?);
        } else {
            inline_prologue = Some(work);
        }
        break;
    }
    if let Some(streamed) = standalone_streamed {
        streamed_submitted(streamed);
    }

    let feed = feed.map(|batch| batch.for_submission(inline_prologue.is_some()));
    let (mut lane_last, card_waits) = match hold_title_lane(vk, &clocks.lanes[lane], needs_prologue, feed) {
        Ok(ready) => ready,
        Err(res) => {
            return Err(inline_prologue.map_or(res, |work| work.unsent(clocks, lane, res)));
        }
    };

    let mut all_waits = SmallVec::<[(VkSemaphore, u64); 4]>::from_slice(waits);
    let mirrored = crate::d3d12x::bindless_split::mirrored();
    let mut prologue_wait = 0;
    let mut reading = 0;
    if (needs_prologue || mirrored) && inline_prologue.is_none() {
        let point = PROLOGUE_LAST.load(Ordering::Acquire);
        if point > clocks.lanes[lane].waited_prologue.load(Ordering::Relaxed)
            && !clocks.lanes[lane].follows_prologue(false, point)
            && prologue_pending(vk, clocks.prologue_sem, point)
        {
            if lane == GRAPHICS && mirrored && !present && staged.is_none()
                && (title || submission_cmds.is_empty())
                && clocks.readable_at.load(Ordering::Acquire) == point
                && !super::queue::card_waits_running()
                && let Some(sem) = clocks.readable
            {
                if clocks.graphics_read.load(Ordering::Relaxed) < point {
                    reading = point;
                    all_waits.push((sem, point));
                }
            } else {
                all_waits.push((clocks.prologue_sem, point));
                prologue_wait = point;
            }
        }
    }
    if needs_prologue || mirrored {
        all_waits.extend(urgent_pending(clocks, vk));
    }
    let clock = &clocks.lanes[lane];
    let mut barrier = None;
    if inline_prologue.as_ref().map_or_else(in_order::own, |work| work.rec.barred)
        && !vk.lane_is_dma(lane)
        && let Some(cmd) = vk.lane_barrier_cmd(lane)
    {
        let mut waited_itself = false;
        all_waits.retain(|wait| {
            let follows = clock.follows(clocks.prologue_sem, *lane_last, *wait);
            waited_itself |= follows && wait.0 == clock.sem;
            !follows
        });
        let runs = !submission_cmds.is_empty() || tail.is_some();
        barrier = (runs && waited_itself && inline_prologue.is_none()).then_some(cmd);
    }
    let ahead = usize::from(barrier.is_some()) + prefix;
    if barrier.is_some() || tail.is_some() {
        fenced = barrier
            .into_iter()
            .chain(submission_cmds.iter().copied())
            .chain(tail.iter().flat_map(|t| t.batch.cmds.iter().map(|c| c.commandBuffer)))
            .collect::<Vec<_>>();
        submission_cmds = &fenced[..];
    }
    let mut ends: SmallVec<[usize; 4]> = segments.iter().map(|seg| (seg.cmd_end + ahead).min(submission_cmds.len())).collect();
    let mut linking = super::sends::Clock::start();
    let linked = if vk.lane_is_dma(lane) { None } else { vk.lane_barrier_cmd(lane) }
        .and_then(|wait| {
            link::through(lane, wait, submission_cmds, &mut ends, |cmd, room| {
                let cmd = crate::vk::tape::driver(cmd);
                let count = room.passes.len() as u32;
                let told = vk.fns.await_passes.map(|tell| unsafe { tell(cmd, room.pass, count, room.passes.as_ptr(), room.stale) });
                told == Some(backend::VK_SUCCESS)
            })
        });
    linking.lap(super::sends::Note::LinkNs);
    let led = usize::from(barrier.is_some() || linked.as_ref().is_some_and(|cmds| cmds.first() != submission_cmds.first()));
    submission_cmds = linked.as_deref().unwrap_or(submission_cmds);
    let fence = tail.map_or(VK_NULL_HANDLE, |t| t.fence);
    all_waits.extend(tail.iter().flat_map(|t| t.batch.waits.iter().map(|w| (w.semaphore, w.value))));
    let value = *lane_last + 1;
    let last_signals_raw = segments.last().map_or(&[][..], |s| s.signals);
    let mut last_signals = SmallVec::<[(VkSemaphore, u64); 4]>::from_slice(last_signals_raw);
    last_signals.extend(tail.iter().flat_map(|t| t.batch.signals.iter().map(|s| (s.semaphore, s.value))));
    last_signals.push((lane_sem, value));
    let mut submit_segments = SmallVec::<[backend::SubmitSegment<'_>; 4]>::with_capacity(segments.len().max(1));
    if segments.len() <= 1 {
        submit_segments.push(backend::SubmitSegment {
            cmds: submission_cmds,
            signals: &last_signals,
        });
    } else {
        let mut start = 0usize;
        let last_idx = segments.len() - 1;
        for (i, seg) in segments.iter().enumerate() {
            let end = if i == last_idx { submission_cmds.len() } else { ends[i] };
            let seg_cmds = &submission_cmds[start..end];
            let seg_signals = if i == last_idx { &last_signals[..] } else { seg.signals };
            submit_segments.push(backend::SubmitSegment { cmds: seg_cmds, signals: seg_signals });
            start = end;
        }
    }

    let clock_held = if !cmds.is_empty() && !CLOCK_IN_FLIGHT.is_empty() {
        let (clock_waits, held) = CLOCK_IN_FLIGHT.begin(cmds, lane);
        for (other, &pt) in clock_waits.iter().enumerate() {
            if pt != 0
                && let Some(clock) = clocks.lanes.get(other)
            {
                if let Some((_, value)) = all_waits.iter_mut().find(|(sem, _)| *sem == clock.sem) {
                    crate::vk::labels::whole((clock.sem, pt));
                    *value = (*value).max(pt);
                } else {
                    all_waits.push((clock.sem, pt));
                }
            }
        }
        held
    } else {
        Vec::new()
    };

    let sent_res;
    let mut inline_retire = None;
    let mut inline_streamed = None;
    clocks.lanes[lane].claimed.store(value, Ordering::Release);

    if let Some(Inline { mut p, mut rec }) = inline_prologue {
        let prev = p.last;
        let point = prev + 1;
        let mut p_waits = SmallVec::<[(VkSemaphore, u64); 2]>::new();
        if !clock.follows_prologue(rec.barred, prev) && prologue_pending(vk, clocks.prologue_sem, prev) {
            p_waits.push((clocks.prologue_sem, prev));
        }
        p_waits.extend(urgent_pending(clocks, vk));
        let p_signals = [(clocks.prologue_sem, point)];
        let ready = clocks.readable.filter(|_| {
            title && mirrored && rec.descriptors_only && lane != GRAPHICS && !vk.lane_is_dma(lane)
                && !cmds.is_empty() && staged.is_none() && !super::queue::card_waits_running()
                && all_waits.iter().any(|&(sem, at)| sem == clocks.lanes[GRAPHICS].sem && at != 0)
        });
        crate::host_rt::submitting(lane, cmds, value);
        let scheduled = vk.queue_submit2_with_prologue(
            lane,
            std::slice::from_ref(&rec.cmd),
            &p_waits,
            &p_signals,
            ready.map(|sem| (sem, point)),
            &submit_segments,
            &all_waits,
            ordered_completion,
            &card_waits,
            title,
            mark,
            backend::Around { ahead: led, behind: usize::from(tail.is_some()), fence },
        );
        let released = matches!(scheduled, Ok(true));
        sent_res = scheduled.map(|_| ());
        if let Err(res) = sent_res {
            clocks.lanes[lane].claimed.store(*lane_last, Ordering::Release);
            drop(lane_last);
            CLOCK_IN_FLIGHT.finish(&clock_held, lane, value, false);
            return Err(Inline { rec, p }.unsent(clocks, lane, res));
        }
        *lane_last = value;
        LAST[lane].store(value, Ordering::Release);
        clock.took_job(value);
        (p.last, p.alone) = (point, false);
        clock.took_prologue(point, value);
        if released {
            clocks.readable_at.store(point, Ordering::Release);
        }
        PROLOGUE_LAST.store(point, Ordering::Release);
        p.lanes[lane].spare.push((rec.cmd, value));
        for c in &mut rec.compacts {
            c.mark_submitted();
        }
        inline_streamed = Some(Streamed { recorded: rec.streamed.take(), lane, value });
        drop(lane_last);
        drop(p);
        clear_urgent_init_pending(&rec.inits);
        inline_retire = Some((rec.inits, rec.used, rec.compacts, rec.commits, rec.vram));
    } else {
        crate::host_rt::submitting(lane, cmds, value);
        sent_res = vk.queue_submit_title_batch(
            lane, &submit_segments, &all_waits, &card_waits, ordered_completion, title, mark,
            backend::Around { ahead: led, behind: usize::from(tail.is_some()), fence },
        );
        if sent_res.is_ok() {
            *lane_last = value;
            LAST[lane].store(value, Ordering::Release);
            if !submission_cmds.is_empty() {
                clock.took_job(value);
            }
            if reading != 0 && !submission_cmds.is_empty() {
                clocks.graphics_read.store(reading, Ordering::Relaxed);
            }
            if prologue_wait != 0 && !submission_cmds.is_empty() {
                clocks.lanes[lane].waited_prologue.store(prologue_wait, Ordering::Relaxed);
            }
        } else {
            clocks.lanes[lane].claimed.store(*lane_last, Ordering::Release);
        }
        drop(lane_last);
    }
    drop(submit_segments);

    if sent_res.is_ok() {
        batch.sent = Some((lane, value));
    }
    CLOCK_IN_FLIGHT.finish(&clock_held, lane, value, sent_res.is_ok());
    if let Some(retire) = inline_retire {
        retire_submitted(retire);
    }
    if let Some(streamed) = inline_streamed {
        streamed_submitted(streamed);
    }
    sent_res?;
    if let Some(work) = transient {
        let mut points = [0; LANES];
        points[lane] = value;
        push_retired(Retired {
            points,
            _thing: Box::new(work),
        });
    }
    let sent = (lane_sem, value);
    told(cmds, sent);
    let retiles = if vk.lane_is_dma(lane) { retiles_after(cmds) } else { Vec::new() };
    drop(batch);
    let result = if !retiles.is_empty() {
        flush_after_dma(clocks, vk, lane, retiles, sent).map(|()| Some(sent))
    } else {
        Ok(Some(sent))
    };
    super::fence::track_submitted_fences(wait_fences, Some(sent));
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failed_prologue_reset_never_hands_out_the_buffer_or_touches_in_flight_work() {
        use crate::vk::ffi::VK_ERROR_DEVICE_LOST;

        let mut p = Commands { pool: 42, spare: vec![(22, 8), (23, 7)] };
        let failed = p.take_command(7, || unreachable!(), |_| unreachable!(), |cmd| {
            assert_eq!(cmd, 23);
            Err(VK_ERROR_DEVICE_LOST)
        });
        assert_eq!(failed, Err(VK_ERROR_DEVICE_LOST));
        assert_eq!(p.take_command(7, || unreachable!(), |_| unreachable!(), |_| Ok(())), Ok(23));
        assert_eq!(p.spare, [(22, 8)]);
    }

    #[test]
    fn prologue_wait_needed_skips_completed_points_and_caches_progress() {
        let cached = AtomicU64::new(0);
        let reads = std::cell::Cell::new(0u32);
        let read = |val: u64| {
            reads.set(reads.get() + 1);
            val
        };
        assert!(!prologue_wait_needed(0, &cached, || panic!("zero never reads")));
        assert!(prologue_wait_needed(5, &cached, || read(3)));
        assert_eq!((cached.load(Ordering::Acquire), reads.get()), (3, 1));
        assert!(!prologue_wait_needed(3, &cached, || panic!("cached point must not read")));
        assert!(!prologue_wait_needed(5, &cached, || read(5)));
        assert_eq!((cached.load(Ordering::Acquire), reads.get()), (5, 2));
        assert!(!prologue_wait_needed(5, &cached, || panic!("cached 5 must not read")));
    }

    #[test]
    fn take_work_a_notice_comes_with_its_images_init_or_after_it() {
        let q = UrgentQueue::new();
        q.push(UrgentItem { job: 3, slot: None });
        let (_, batch) = q.pop_batch(1, 1, std::time::Duration::ZERO);
        let created = std::cell::Cell::new(vec![3, 5]);
        let mut published = false;
        let (jobs, inits) = q.collect(batch, || {
            if published {
                created.set(vec![3, 5, 7]);
                return (vec![7], false);
            }
            published = true;
            q.finish_batch(batch);
            (vec![3], true)
        }, || created.take());
        assert_eq!(jobs, [3, 7]);
        assert_eq!(inits, [3, 5, 7]);
    }

    #[test]
    fn open_snapshot_blocks_recording_and_closed_after_born_only() {
        let mut entries = vec![(30, RECORDING), (10, 50), (40, 200), (20, 100)];
        OpenSnapshot::build(&mut entries);
        let snap = OpenSnapshot { watermark: 40, entries };

        assert!(snap.is_clear(1, 9));
        assert!(!snap.is_clear(49, 10));
        assert!(snap.is_clear(50, 10));
        assert!(snap.is_clear(60, 19));
        assert!(!snap.is_clear(99, 20));
        assert!(snap.is_clear(100, 20));
        assert!(!snap.is_clear(100, 30));
        assert!(!snap.is_clear(1_000_000, 35));
        assert!(!snap.is_clear(u64::MAX, 41));
    }

    #[test]
    fn snapshot_open_keeps_cross_shard_continuation() {
        let cmd_low: VkCommandBuffer = (1..=LIST_SHARDS * 4)
            .map(|i| 0x2195_1000 + (i << 6))
            .find(|&c| list_shard_index(c) == 0)
            .expect("shard 0 handle");
        let cmd_high: VkCommandBuffer = (1..=LIST_SHARDS * 4)
            .map(|i| 0x2195_2000 + (i << 6))
            .find(|&c| list_shard_index(c) == LIST_SHARDS - 1)
            .expect("last shard handle");

        // 1. Deterministic proof: while the fast single-shard scan advances to the last shard,
        // shard 0 is not held locked; injecting a cross-shard continuation on shard 0 + removing
        // its predecessor on the last shard bumps `CONTINUATIONS`, forcing an atomic fallback
        // snapshot that still sees the live continuation and blocks retirement.
        let start_a = opened(cmd_high);
        let born = now();
        let max_turn = OPENED.load(Ordering::Acquire);
        let migrated = std::rc::Rc::new(std::cell::Cell::new(false));
        let migrated_in_hook = migrated.clone();
        BEFORE_SNAPSHOT_SHARD.with(|hook| {
            hook.replace(Some(Box::new(move |shard| {
                if shard == LIST_SHARDS - 1 && !migrated_in_hook.replace(true) {
                    assert!(
                        LISTS[0].0.try_lock().is_ok(),
                        "fast-path snapshot_open must not hold shard 0 while advancing"
                    );
                    let _ = closed(cmd_high);
                    let _ = opened_in(cmd_low, Some(start_a));
                    discarded(&[cmd_high]);
                }
            })));
        });
        let mut scratch = Vec::new();
        let snap = snapshot_open(&mut scratch);
        BEFORE_SNAPSHOT_SHARD.with(|hook| {
            hook.replace(None);
        });
        assert!(migrated.get(), "snapshot_open must visit the last shard");
        assert!(
            !snap.is_clear(born, max_turn),
            "mid-scan cross-shard continuation must trigger fallback and block retirement"
        );
        // Restore cmd_high as the live recording before the concurrent stress phase.
        let _ = closed(cmd_low);
        let _ = opened_in(cmd_high, Some(start_a));
        discarded(&[cmd_low]);

        // 2. Concurrent continuation handoff: A on shard 15 closes and continues as B on shard 0
        // inheriting A's list_start, then A is discarded while B remains open.
        let done = Arc::new(AtomicBool::new(false));
        let snapshots = Arc::new(AtomicUsize::new(0));
        let done_reader = Arc::clone(&done);
        let snaps_reader = Arc::clone(&snapshots);
        let reader = std::thread::spawn(move || {
            let mut scratch = Vec::new();
            while !done_reader.load(Ordering::Acquire) || snaps_reader.load(Ordering::Acquire) < 10 {
                let snap = snapshot_open(&mut scratch);
                assert!(
                    !snap.is_clear(born, max_turn),
                    "retirement allowed while cross-shard continuation is still live"
                );
                snaps_reader.fetch_add(1, Ordering::Release);
                scratch = snap.entries;
            }
        });
        let mut rounds = 0usize;
        while rounds < 200 || snapshots.load(Ordering::Acquire) < 10 {
            let _ = closed(cmd_high);
            let _ = opened_in(cmd_low, Some(start_a));
            discarded(&[cmd_high]);
            let _ = closed(cmd_low);
            let _ = opened_in(cmd_high, Some(start_a));
            discarded(&[cmd_low]);
            rounds += 1;
        }
        done.store(true, Ordering::Release);
        reader.join().unwrap();
        assert!(snapshots.load(Ordering::Acquire) >= 10);
        discarded(&[cmd_low, cmd_high]);
    }

    #[test]
    fn a_sweep_promotes_behind_a_submit_in_flight_when_the_thing_was_let_go() {
        let lanes = vec![
            LaneState::new(0, 4),
            LaneState::new(0, 9),
        ];
        let pending = Mutex::new(Vec::new());
        let count = AtomicUsize::new(0);
        let _in_flight = lanes[0].lock.lock().unwrap();
        lanes[0].claimed.store(5, Ordering::Release);
        let freed = Arc::new(AtomicBool::new(false));
        pending.lock().unwrap().push(PendingSince { born: 0, max_turn: 0, table: 0, thing: Box::new(Held(freed.clone())) });
        count.store(1, Ordering::SeqCst);
        let snapshot = OpenSnapshot { watermark: 0, entries: Vec::new() };
        let mut promoted = Vec::new();
        promote_clear(&pending, &count, &snapshot, &lanes, &mut promoted);
        assert_eq!(promoted.len(), 1);
        assert_eq!(promoted[0].points[0], 5, "promoted behind the point the submission in flight signals");
        assert_eq!(promoted[0].points[1], 9);
        assert_eq!(count.load(Ordering::SeqCst), 0);
        let mut at = [u64::MAX; LANES];
        at[0] = 4;
        let mut dead = Vec::new();
        extract_completed(&mut promoted, &at, &mut dead);
        assert!(dead.is_empty(), "freed before the card passed the submission in flight");
        at[0] = 5;
        extract_completed(&mut promoted, &at, &mut dead);
        dead.clear();
        assert!(freed.load(Ordering::SeqCst) && promoted.is_empty());
    }

    #[test]
    fn extract_completed_splits_ready_items_and_keeps_pending_alive() {
        let mut p1 = [0u64; LANES];
        p1[0] = 5;
        let mut p2 = [0u64; LANES];
        p2[0] = 10;
        let mut p3 = [0u64; LANES];
        p3[0] = 5;
        p3[1] = 3;

        let mut retired = vec![
            Retired { points: p1, _thing: Box::new(1u32) },
            Retired { points: p2, _thing: Box::new(2u32) },
            Retired { points: p3, _thing: Box::new(3u32) },
        ];
        let mut done = [0u64; LANES];
        done[0] = 5;
        done[1] = 2;
        let mut dead = Vec::new();
        extract_completed(&mut retired, &done, &mut dead);
        assert_eq!(dead.len(), 1);
        assert_eq!(retired.len(), 2);

        done[1] = 3;
        dead.clear();
        extract_completed(&mut retired, &done, &mut dead);
        assert_eq!(dead.len(), 1);
        assert_eq!(retired.len(), 1);
        assert_eq!(retired[0].points[0], 10);
    }

    struct Held(Arc<AtomicBool>);

    impl Drop for Held {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    fn take_retired(flag: &Arc<AtomicBool>) -> Vec<Retired> {
        let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        let mut ours = Vec::new();
        let mut i = 0;
        while i < retired.len() {
            let carries = retired[i]
                ._thing
                .downcast_ref::<Vec<Vec<Box<dyn Any + Send>>>>()
                .is_some_and(|held| {
                    held.iter().flatten().any(|t| {
                        t.downcast_ref::<Held>()
                            .is_some_and(|h| Arc::ptr_eq(&h.0, flag))
                    })
                });
            if carries {
                ours.push(retired.swap_remove(i));
            } else {
                i += 1;
            }
        }
        RETIRED_COUNT.store(retired.len(), Ordering::SeqCst);
        ours
    }

    fn all_done(ours: &mut Vec<Retired>, done: u64) -> bool {
        let mut at = [u64::MAX; LANES];
        at[0] = done;
        let mut dead = Vec::new();
        extract_completed(ours, &at, &mut dead);
        ours.is_empty()
    }

    #[test]
    fn what_a_list_holds_outlives_its_reset_and_its_queue_and_goes_once_the_card_passes_it() {

        let cmd: VkCommandBuffer = 0xD174_8001;
        let dropped = Arc::new(AtomicBool::new(false));
        let turn = opened(cmd);
        hold(cmd, Held(dropped.clone()));
        closed(cmd);
        let batch = deferred(&[cmd]);
        abandoned(cmd, turn);
        assert!(
            !dropped.load(Ordering::SeqCst),
            "a reset while queued dropped what the list holds"
        );
        assert!(
            take_retired(&dropped).is_empty(),
            "a reset while queued retired what the list holds"
        );
        batch.submitted(0, (0, 7));
        assert!(
            !dropped.load(Ordering::SeqCst),
            "the submit dropped what the list holds"
        );
        let mut ours = take_retired(&dropped);
        assert_eq!(
            ours.len(),
            1,
            "the submit of a reset list retires what it holds, once"
        );
        let point = ours[0].points[0];
        assert!(
            point >= 7,
            "retired before the lane point it was sent to: {point}"
        );
        assert!(!all_done(&mut ours, point - 1));
        assert!(
            !dropped.load(Ordering::SeqCst),
            "dropped before the card passed its point"
        );
        assert!(all_done(&mut ours, point));
        assert!(
            dropped.load(Ordering::SeqCst),
            "kept after the card passed its point"
        );
        discarded(&[cmd]);

        let cmd: VkCommandBuffer = 0xD174_8002;
        let dropped = Arc::new(AtomicBool::new(false));
        opened(cmd);
        hold(cmd, Held(dropped.clone()));
        closed(cmd);
        let batch = deferred(&[cmd]);
        batch.submitted(0, (0, 7));
        assert!(
            take_retired(&dropped).is_empty(),
            "the submit retired what a live list holds"
        );
        discarded(&[cmd]);
        assert!(
            !dropped.load(Ordering::SeqCst),
            "the allocator's reset dropped what the list holds"
        );
        let mut ours = take_retired(&dropped);
        assert_eq!(ours.len(), 1);
        let point = ours[0].points[0];
        assert!(point >= 7);
        assert!(!all_done(&mut ours, point - 1));
        assert!(all_done(&mut ours, point));
        assert!(dropped.load(Ordering::SeqCst));
    }
}

#[cfg(test)]
mod lanes_stopped_tests {
    use super::*;

    fn lanes() -> Vec<LaneState> {
        vec![
            LaneState::new(0x1a0e, 7),
            LaneState::new(0x1a0f, 0),
            LaneState::new(0x1a10, 3),
        ]
    }

    #[test]
    fn every_lane_is_held_and_those_that_submitted_give_their_last_point() {
        let lanes = lanes();
        let mut given = None;
        stopped(&lanes, &mut |points| {
            assert!(lanes.iter().all(|lane| lane.lock.try_lock().is_err()), "a lane could submit");
            given = Some(points.to_vec());
        });
        assert_eq!(given, Some(vec![(0x1a0e, 7), (0x1a10, 3)]));
        assert!(lanes.iter().all(|lane| lane.lock.try_lock().is_ok()), "the lanes submit again");
    }

    #[test]
    fn the_last_points_are_read_with_no_lane_held_even_by_a_thread_that_holds_its_own() {
        let lanes = lanes();
        let _own = lanes[1].hold();
        let published = [7, 0, 3];
        let read = last_points(&lanes, |lane| {
            let free = |k: usize| lanes[k].lock.try_lock().is_ok();
            assert!(free(0) && free(2), "a lane was held");
            published[lane]
        });
        assert_eq!(read, vec![(0x1a0e, 7), (0x1a10, 3)]);
    }

    #[test]
    fn ring_full_wait_releases_both_feed_mutex_and_lane_submit_lock_without_duplicating_batches() {
        use crate::vk::feed::{Change, Copies, Feed, Flushed, PAGE, Region, SendResult, Title, View, Watch, Written};
        use crate::vk::provider::CardWaits;
        use std::cell::RefCell;
        use std::rc::Rc;

        const FEED_CLOCK: VkSemaphore = 0xfeed;
        const BASE: u64 = 0x10_0000;

        /// Each send's signal value and regions.
        type Sent = Vec<(u64, Vec<(u64, u64)>)>;

        struct RingLimited {
            in_flight: Rc<RefCell<Option<u64>>>,
            sent: Rc<RefCell<Sent>>,
        }
        impl Copies for RingLimited {
            fn budget(&self) -> usize {
                PAGE as usize
            }
            fn send(
                &mut self,
                _: &[u8],
                regions: &[Region],
                zeros: &[(u64, u64)],
                _: &[(VkSemaphore, u64)],
                signal: u64,
            ) -> Result<SendResult, VkResult> {
                if let Some(oldest) = *self.in_flight.borrow() {
                    return Ok(SendResult::Wait(FEED_CLOCK, oldest));
                }
                *self.in_flight.borrow_mut() = Some(signal);
                let mut sent: Vec<(u64, u64)> =
                    regions.iter().map(|r| (r.at, r.len)).collect();
                sent.extend_from_slice(zeros);
                self.sent.borrow_mut().push((signal, sent));
                Ok(SendResult::Ok)
            }
        }
        struct QuietWatch;
        impl Watch for QuietWatch {
            fn written(&mut self, _: &mut crate::vk::feed::WatchRun) -> Written {
                Written::Pages(Vec::new())
            }
        }
        struct StaticTitle;
        impl Title for StaticTitle {
            fn cpu(&self) -> Vec<View> {
                Vec::new()
            }
            fn card(&self, at: u64, end: u64) -> Vec<View> {
                let lo = at.max(BASE);
                let hi = end.min(BASE + 3 * PAGE);
                if lo >= hi {
                    return Vec::new();
                }
                vec![View {
                    at: lo,
                    end: hi,
                    pool: 1,
                    delta: 0u64.wrapping_sub(BASE),
                }]
            }
            fn read(&self, _: u64, offset: u64, out: &mut [u8]) -> Result<bool, VkResult> {
                out.fill((offset / PAGE) as u8 + 1);
                Ok(true)
            }
        }

        let lanes = lanes();
        let in_flight = Rc::new(RefCell::new(None));
        let sent = Rc::new(RefCell::new(Vec::new()));
        let feed = Feed::new(
            RingLimited {
                in_flight: in_flight.clone(),
                sent: sent.clone(),
            },
            QuietWatch,
            FEED_CLOCK,
        );
        let pending = RefCell::new(vec![Change::Given(BASE, 3 * PAGE)]);
        let waited = RefCell::new(Vec::new());

        let coverage = Mutex::new(crate::vk::arena::FeedState::default());
        let batch = QueuedFeed { given: Some(2), covered: 3 };
        let (guard, card_waits) = hold_lane_for_feed(
            &lanes[0],
            true,
            Some((batch, &coverage)),
            &|| {
                let changes = || (std::mem::take(&mut *pending.borrow_mut()), None);
                let held = |then: &mut dyn FnMut(&dyn Title)| then(&StaticTitle);
                match feed.flush(&changes, &|| Ok(Vec::new()), &held)? {
                    Flushed::Ready(point) => Ok(CardWaits::Ready(point.into_iter().collect())),
                    Flushed::Wait(sem, val) => Ok(CardWaits::Wait(sem, val)),
                }
            },
            &|| unreachable!("a fed submission takes its waits from the flush"),
            &|sem, val| {
                assert!(
                    lanes[0].lock.try_lock().is_ok(),
                    "lane submit lock must be unlocked during ring-full wait"
                );
                assert!(
                    !feed.is_locked(),
                    "Feed::inner must be unlocked during ring-full wait"
                );
                assert!(coverage.lock().unwrap().begin(Some(1)).is_some(), "a partial copy covered another lane");
                waited.borrow_mut().push((sem, val));
                assert_eq!(*in_flight.borrow(), Some(val));
                *in_flight.borrow_mut() = None;
                Ok(())
            },
        )
        .unwrap();

        assert!(lanes[0].lock.try_lock().is_err(), "lane lock stays held after Ready");
        drop(guard);
        assert!(lanes[0].lock.try_lock().is_ok());
        assert_eq!(card_waits, [(FEED_CLOCK, 3)]);
        assert_eq!(*waited.borrow(), [(FEED_CLOCK, 1), (FEED_CLOCK, 2)]);
        assert_eq!(
            *sent.borrow(),
            [
                (1, vec![(BASE, PAGE)]),
                (2, vec![(BASE + PAGE, PAGE)]),
                (3, vec![(BASE + 2 * PAGE, PAGE)]),
            ]
        );
        assert_eq!(feed.counts().2.copies, 3);

        for (given, inline, expected) in [(1, false, 3), (3, false, 3), (4, false, 4), (2, true, 4)] {
            let next = QueuedFeed { given: Some(given), covered: if inline { 5 } else { 4 } };
            let (_guard, waits) = hold_lane_for_feed(
                &lanes[1],
                true,
                Some((next.for_submission(inline), &coverage)),
                &|| Ok(CardWaits::Ready(vec![(FEED_CLOCK, 4)])),
                &|| feed.wait().into_iter().collect(),
                &|_, _| unreachable!(),
            ).unwrap();
            assert_eq!(waits, [(FEED_CLOCK, expected)], "submission {given}");
        }
        assert!(coverage.lock().unwrap().begin(Some(5)).is_none());
    }

    #[test]
    fn a_submission_flushes_the_feed_only_when_it_can_read_title_memory_and_always_waits_on_standing_binds() {
        use crate::vk::provider::CardWaits;
        use std::cell::Cell;

        let lanes = lanes();
        let cmd: VkCommandBuffer = 0xC0DE;
        let standing = [(0xB1AD, 3), (0xFEED, 6)];
        let fed = [(0xB1AD, 3), (0xFEED, 7)];
        let cases = [
            ("no commands, no present", &[][..], false, 0, &standing[..]),
            ("present", &[][..], true, 1, &fed[..]),
            ("one command", std::slice::from_ref(&cmd), false, 1, &fed[..]),
        ];
        for (name, cmds, present, want_flushes, want_waits) in cases {
            let flushes = Cell::new(0);
            let waited = Cell::new(0);
            let (guard, card_waits) = hold_lane_for_feed(
                &lanes[0],
                submission_reads_title(cmds, present),
                None,
                &|| {
                    flushes.set(flushes.get() + 1);
                    Ok(CardWaits::Ready(fed.to_vec()))
                },
                &|| {
                    assert!(
                        lanes[0].lock.try_lock().is_err(),
                        "standing waits are read outside the lane lock, case {name}"
                    );
                    standing.to_vec()
                },
                &|_, _| {
                    waited.set(waited.get() + 1);
                    Ok(())
                },
            )
            .unwrap();
            assert!(
                lanes[0].lock.try_lock().is_err(),
                "the lane lock is not held, case {name}"
            );
            drop(guard);
            assert!(lanes[0].lock.try_lock().is_ok(), "the lane lock stays held, case {name}");
            assert_eq!(flushes.get(), want_flushes, "feed flushes, case {name}");
            assert_eq!(waited.get(), 0, "unexpected ring-full wait, case {name}");
            assert_eq!(card_waits, want_waits, "the submission's card waits, case {name}");
        }
    }
}

#[cfg(test)]
mod urgent_lane_tests {
    use super::*;

    #[test]
    fn urgent_queue_sync_before_submit_waits_for_popped_batch() {
        let q = Arc::new(UrgentQueue::<u32>::new());
        q.push(UrgentItem { job: 1, slot: None });
        let (_batch, batch_id) = q.pop_batch(64, 1, std::time::Duration::ZERO);
        let (stolen, popped) = q.steal();
        assert!(stolen.is_empty());
        assert_eq!(popped, batch_id);

        let q_wait = Arc::clone(&q);
        let waiter = std::thread::spawn(move || {
            q_wait.sync_before_submit(popped, false);
        });
        q.await_parked(1);
        assert!(!waiter.is_finished(), "must wait until popped urgent batch publishes URGENT_LAST");
        q.finish_batch(batch_id);
        waiter.join().unwrap();
    }

    #[test]
    fn urgent_queue_sync_with_commits_takes_pending_uploads_and_waits_for_newer_batch() {
        let q = Arc::new(UrgentQueue::<u32>::new());
        let (stolen, popped_at_steal) = q.steal();
        assert!(stolen.is_empty());
        assert_eq!(popped_at_steal, 0);

        q.push(UrgentItem { job: 1, slot: Some((0x2000, [1; 8])) });
        let (b1, id1) = q.pop_batch(64, 1, std::time::Duration::ZERO);
        assert_eq!(b1.len(), 1);
        assert_eq!(id1, 1);
        q.push(UrgentItem { job: 2, slot: Some((0x2020, [2; 8])) });

        let q_wait = Arc::clone(&q);
        let waiter = std::thread::spawn(move || q_wait.sync_before_submit(popped_at_steal, true));
        q.await_parked(1);
        assert!(!waiter.is_finished(), "must wait for batch 1 popped after steal() when prologue has commits");
        q.finish_batch(id1);
        assert_eq!(waiter.join().unwrap(), [2]);
        let (remaining, popped) = q.steal();
        assert!(remaining.is_empty());
        assert_eq!(popped, id1);
    }

    #[test]
    fn clock_order_blocks_cross_lane_until_submit_outcome_and_ignores_failed_submit() {
        use std::sync::mpsc;

        let tracker = Arc::new(ClockOrderTracker::new());
        let clock_cmd: VkCommandBuffer = 0x9001;
        let other_cmd: VkCommandBuffer = 0x9002;
        tracker.record(clock_cmd);
        assert!(!tracker.is_empty());

        // Lane 0 begins submitting `clock_cmd`, holding its outcome undecided.
        let (waits_a0, held_a0) = tracker.begin(&[clock_cmd, other_cmd], 0);
        assert_eq!(waits_a0, [0; LANES]);
        assert_eq!(held_a0.len(), 1);
        assert_eq!(held_a0[0].0, clock_cmd);

        let (wait_tx, wait_rx) = mpsc::channel();
        let lane1_entered = Arc::new(AtomicBool::new(false));
        let t_tracker = Arc::clone(&tracker);
        let t_entered = Arc::clone(&lane1_entered);
        let handle = std::thread::spawn(move || {
            let mut signaled = false;
            let (waits_b, held_b) = t_tracker.begin_with_on_wait(&[clock_cmd], 1, || {
                if !signaled {
                    signaled = true;
                    let _ = wait_tx.send(());
                }
            });
            assert!(signaled, "lane 1 must observe lane 0's busy state and wait");
            t_entered.store(true, Ordering::Release);
            // Lane 0's submit failed, so lane 1 must observe zero wait on lane 0.
            assert_eq!(waits_b, [0; LANES]);
            // Lane 1 succeeds at value 4.
            t_tracker.finish(&held_b, 1, 4, true);
        });

        // Deterministic handshake: worker is proven to have hit the busy-wait branch.
        wait_rx.recv().expect("lane 1 must enter busy wait");
        assert!(!lane1_entered.load(Ordering::Acquire));

        // Lane 0's submit fails: it must not publish value 5 to lane 1.
        tracker.finish(&held_a0, 0, 5, false);
        handle.join().expect("lane 1 thread");
        assert!(lane1_entered.load(Ordering::Acquire));

        // Retrying on lane 0 now waits on lane 1's succeeded point 4 (no cycle).
        let (waits_a1, held_a1) = tracker.begin(&[clock_cmd], 0);
        let mut want = [0; LANES];
        want[1] = 4;
        assert_eq!(waits_a1, want);
        tracker.finish(&held_a1, 0, 6, true);

        // Same-lane replay adds no cross-lane wait beyond lane 1's point 4.
        let (waits_a2, held_a2) = tracker.begin(&[clock_cmd], 0);
        assert_eq!(waits_a2, want);
        tracker.finish(&held_a2, 0, 7, true);

        // Next lane 1 replay waits on lane 0's latest succeeded point 7.
        let (waits_b2, held_b2) = tracker.begin(&[clock_cmd], 1);
        let mut want_b = [0; LANES];
        want_b[0] = 7;
        assert_eq!(waits_b2, want_b);
        tracker.finish(&held_b2, 1, 8, true);

        tracker.remove(&[clock_cmd]);
        assert!(tracker.is_empty());
    }
}

#[cfg(test)]
mod recording_generation_tests {
    use super::*;

    #[test]
    fn old_submit_cleanup_preserves_a_reused_buffer() {
        use super::super::readback::{TestSemaphore, drain_for_test};
        let sem = TestSemaphore::new();
        for (cmd, allocator_discarded) in [(0x2195_0001, false), (0x2195_0002, true)] {
            let old = opened(cmd);
            let batch = deferred(&[cmd]);
            if allocator_discarded {
                assert!(!recycle(&[cmd], || ()));
            } else {
                abandoned(cmd, old);
            }
            let next = std::rc::Rc::new(std::cell::Cell::new(0));
            let next_in_hook = next.clone();
            let pending = std::rc::Rc::new(std::cell::Cell::new(None));
            let kept = pending.clone();
            BEFORE_END.with(|hook| {
                hook.replace(Some(Box::new(move || {
                    assert!(passed_points(&[cmd]).is_err());
                    discarded(&[cmd]);
                    next_in_hook.set(opened(cmd));
                    super::super::readback::record_pair(cmd, cmd as u64 + 0x100, cmd as u64 + 0x200);
                    kept.set(Some(deferred(&[cmd])));
                })));
            });

            batch.submitted(0, (sem.handle(), 42));

            let preserved = (
                next.get() > old && turn(cmd) == next.get(),
                super::super::readback::recorded_on(&[cmd]),
                passed_points(&[cmd]).is_err(),
            );
            pending.take().unwrap().submitted(0, (sem.handle(), 43));
            assert_eq!(passed_points(&[cmd]).unwrap()[0], 43);
            discarded(&[cmd]);
            let (copies, vals) = drain_for_test(sem.handle(), 43);
            assert_eq!(copies, [(cmd as u64 + 0x100, vec![0x55; 4])]);
            assert_eq!(vals, [(cmd as u64 + 0x200, vec![0x77; 4])]);

            assert_eq!(
                preserved,
                (true, true, true),
                "allocator discarded: {allocator_discarded}"
            );
        }
    }

    #[test]
    fn recycle_mixed_confirmed_queued_and_unconfirmed_across_shards() {
        let pick_shard = |base: usize, target: usize| -> VkCommandBuffer {
            (0..LIST_SHARDS * 8)
                .map(|i| base + (i << 6))
                .find(|&c| list_shard_index(c) == target)
                .expect("handle on target shard")
        };
        let cmd_confirmed_a = pick_shard(0x2195_3000, 0);
        let cmd_confirmed_b = pick_shard(0x2195_4000, 0);
        let cmd_unconfirmed = pick_shard(0x2195_5000, 5);
        let cmd_queued = pick_shard(0x2195_6000, 11);

        // Two confirmed recordings on shard 0 (never submitted => sent == [0; LANES]).
        opened(cmd_confirmed_a);
        opened(cmd_confirmed_b);

        // One unconfirmed recording on shard 5 (submitted at a high point not yet reached).
        opened(cmd_unconfirmed);
        let batch_unconfirmed = deferred(&[cmd_unconfirmed]);
        batch_unconfirmed.submitted(0, (0, u64::MAX - 1));

        // One still-queued recording on shard 11.
        opened(cmd_queued);
        let batch_queued = deferred(&[cmd_queued]);

        struct DropFlag(Arc<AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let dropped = Arc::new(AtomicBool::new(false));
        let mut takes = 0usize;
        let ready = recycle(
            &[cmd_confirmed_a, cmd_unconfirmed, cmd_queued, cmd_confirmed_b],
            || {
                takes += 1;
                DropFlag(Arc::clone(&dropped))
            },
        );
        assert!(!ready);
        assert_eq!(takes, 1, "take() must run exactly once across mixed shards");
        assert_eq!(turn(cmd_confirmed_a), 0);
        assert_eq!(turn(cmd_confirmed_b), 0);
        assert_eq!(turn(cmd_unconfirmed), 0);
        assert_ne!(turn(cmd_queued), 0, "queued recording stays until its batch finishes");
        assert!(!dropped.load(Ordering::Acquire), "allocator must survive while work is outstanding");

        // Completing the queued batch at point 0 releases its ref, but the unconfirmed recording
        // in RETIRED must still keep the allocator alive.
        batch_queued.submitted(0, (0, 0));
        assert_eq!(turn(cmd_queued), 0);
        assert!(!dropped.load(Ordering::Acquire), "allocator must survive until unconfirmed work finishes");

        // Once only this test's retired entry completes and is removed (without touching other
        // tests' entries in RETIRED), the allocator drops.
        let mut ours = Vec::new();
        {
            let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
            let mut i = 0;
            while i < retired.len() {
                let carries = retired[i]
                    ._thing
                    .downcast_ref::<Vec<Vec<Box<dyn Any + Send>>>>()
                    .is_some_and(|held| {
                        held.iter().flatten().any(|t| {
                            t.downcast_ref::<Arc<DropFlag>>()
                                .is_some_and(|f| Arc::ptr_eq(&f.0, &dropped))
                        })
                    });
                if carries {
                    ours.push(retired.swap_remove(i));
                } else {
                    i += 1;
                }
            }
            RETIRED_COUNT.store(retired.len(), Ordering::Release);
        }
        assert_eq!(ours.len(), 1, "unconfirmed recording must retire exactly one batch entry");
        assert_eq!(ours[0].points[0], u64::MAX - 1);
        drop(ours);
        assert!(dropped.load(Ordering::Acquire), "allocator must drop once all recordings complete");
    }

    #[test]
    fn batch_push_barrier_and_extend_keep_recordings_aligned_for_drop() {
        let cmd_a = 0x2196_0001;
        let cmd_b = 0x2196_0002;
        let cmd_c = 0x2196_0003;
        let barrier = 0x2196_beef;
        opened(cmd_a);
        opened(cmd_b);
        opened(cmd_c);
        closed(cmd_a);
        closed(cmd_b);
        closed(cmd_c);

        // Case 1: both batches carry recordings with a barrier inserted between them.
        let mut a = deferred(&[cmd_a]);
        let b = deferred(&[cmd_b]);
        a.push_barrier(barrier);
        a.extend(b);
        assert_eq!(&*a, &[cmd_a, barrier, cmd_b]);
        assert_eq!(a.recordings.len(), a.cmds.len());
        assert_eq!(a.recordings[1], (0, 0), "barrier carries sentinel (0, 0) recording");
        assert_ne!(a.recordings[0], (0, 0));
        assert_ne!(a.recordings[2], (0, 0));
        a.submitted(0, (0, 77));
        assert_eq!(passed_points(&[cmd_a]).map(|p| p[0]), Ok(77));
        assert_eq!(passed_points(&[cmd_b]).map(|p| p[0]), Ok(77));

        // Case 2: empty-recordings lhs extended with recorded rhs, then cancelled (unsubmitted drop).
        let mut plain: Batch = vec![0x2196_f00d].into();
        plain.push_barrier(barrier);
        assert!(plain.recordings.is_empty());
        let recorded = deferred(&[cmd_c]);
        plain.extend(recorded);
        assert_eq!(plain.cmds, vec![0x2196_f00d, barrier, cmd_c]);
        assert_eq!(plain.recordings.len(), 3);
        assert_eq!(plain.recordings[0], (0, 0));
        assert_eq!(plain.recordings[1], (0, 0));
        assert_ne!(plain.recordings[2], (0, 0));
        drop(plain);
        assert_eq!(passed_points(&[cmd_c]).map(|p| p[0]), Ok(0), "cancelled drop releases pending on cmd_c only");

        // Case 3: recorded lhs extended with plain rhs.
        let mut rec_lhs = deferred(&[cmd_a]);
        let plain_rhs: Batch = vec![0x2196_cafe].into();
        rec_lhs.extend(plain_rhs);
        assert_eq!(rec_lhs.recordings.len(), 2);
        assert_ne!(rec_lhs.recordings[0], (0, 0));
        assert_eq!(rec_lhs.recordings[1], (0, 0));
        drop(rec_lhs);

        discarded(&[cmd_a, cmd_b, cmd_c]);
    }
}
