//! The realtime callback never blocks and never calls out: every shared lock is `try_lock`ed and gives silence on contention.
//! `SPA_PARAM_EnumFormat` = 3: a fixed `SPA_PARAM_Format` pod stalls the stream in PAUSED.

use std::cell::UnsafeCell;
use std::ffi::{CStr, CString, c_char, c_int, c_uint, c_void};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, TryLockError, Weak};
use pengvin_probe::{Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::Duration;

use pengvin_linux::{clock, futex};

use super::super::lock;
use super::{AudioSpec, SharedState, SpatialPass, apply_volume_and_mute, mix_add_f32};

const PW_DIRECTION_OUTPUT: c_int = 1;
const PW_ID_ANY: u32 = 0xffff_ffff;
const PW_STREAM_FLAGS: c_uint = (1 << 0) | (1 << 2) | (1 << 4);
const PW_STREAM_STATE_ERROR: c_int = -1;
const PW_STREAM_STATE_UNCONNECTED: c_int = 0;
const PW_STREAM_STATE_STREAMING: c_int = 3;
const SPA_TYPE_OBJECT: u32 = 15;
const SPA_TYPE_OBJECT_FORMAT: u32 = 0x40003;
const SPA_PARAM_ENUM_FORMAT: u32 = 3;
pub(super) const SCRATCH_FRAMES: usize = 8192;
const MIN_CYCLE_FRAMES: u32 = 512;
const STREAMING_TIMEOUT: Duration = Duration::from_secs(2);

static ACTIVE: AtomicBool = AtomicBool::new(false);
static FAILED: AtomicBool = AtomicBool::new(false);
static QUANTUM: AtomicU32 = AtomicU32::new(0);
/// What [`notify_loop`] sleeps on: a quantum went by, or the title finished a pass late.
static NOTIFY: AtomicU32 = AtomicU32::new(0);
static LATE_PASSES: AtomicU64 = AtomicU64::new(0);
static RT_SKIPS: AtomicU64 = AtomicU64::new(0);
const RT_LOCK_SPINS: u32 = 256;

struct StreamStatus {
    generation: u64,
    state: c_int,
}

impl StreamStatus {
    fn fail(&self, generation: u64, failed: &AtomicBool) {
        failed.store(true, Ordering::Release);
        if self.generation == generation {
            ACTIVE.store(false, Ordering::Release);
            FAILED.store(true, Ordering::Release);
        }
        tick_quantum();
    }
}

static STREAM_STATE: (Mutex<StreamStatus>, Condvar) = (
    Mutex::new(StreamStatus {
        generation: 0,
        state: 0,
    }),
    Condvar::new(),
);

static HUB: Mutex<Option<Weak<StreamGuard>>> = Mutex::new(None);

pub(crate) fn native_active() -> bool {
    ACTIVE.load(Ordering::Acquire)
}

pub(crate) fn native_failed() -> bool {
    FAILED.load(Ordering::Acquire)
}

fn wait_for_quantum(ms: u32) -> bool {
    if !ACTIVE.load(Ordering::Acquire) {
        return false;
    }
    let start = QUANTUM.load(Ordering::Acquire);
    let until = clock::monotonic().saturating_add(Duration::from_millis(u64::from(ms.clamp(1, 20))));
    futex::wait(&QUANTUM, start, clock::Deadline::Monotonic(until));
    true
}

fn tick_quantum() {
    QUANTUM.fetch_add(1, Ordering::Release);
    // The title's pump waits on `QUANTUM`; wake every waiter.
    futex::wake(&QUANTUM, u32::MAX);
    wake_notifier();
}

fn wake_notifier() {
    NOTIFY.fetch_add(1, Ordering::Release);
    futex::wake(&NOTIFY, u32::MAX);
}

/// The title wrote a pass. If the next one is already due, asks for it now: waiting for the next
/// quantum would lose the rest of this one, up to seven passes of 256 samples in 2048.
pub(super) fn pass_written(shared: &SharedState) {
    if lock(&shared.pw_pacer).next <= clock::monotonic() {
        LATE_PASSES.fetch_add(1, Ordering::Relaxed);
        wake_notifier();
    }
}

pub(super) struct Pacer {
    period_frames: u64,
    period: Duration,
    next: Duration,
    retry_deadline: Duration,
    notified: u64,
    last_request: (u64, u64, SpatialPass),
}

impl Pacer {
    pub(super) fn new(spec: AudioSpec) -> Self {
        Self {
            period_frames: u64::from(spec.period_frames),
            period: spec.period_duration(),
            next: Duration::ZERO,
            retry_deadline: Duration::ZERO,
            notified: 0,
            last_request: (0, 0, SpatialPass::Quiet),
        }
    }

    fn request(&mut self, shared: &SharedState, now: Duration) -> bool {
        if !shared.wakes() || now < self.next {
            return false;
        }
        let ring = lock(&shared.ring);
        let drained = shared.pw_drained_frames.load(Ordering::Acquire);
        let cycle = u64::from(shared.pw_last_cycle_frames.load(Ordering::Acquire));
        let pass = ring.spatial_pass;
        let progress = (drained, ring.frames_written(), pass);
        let padding = ring.available_read_frames() as u64;
        let capacity = ring.queue_limit() as u64;
        let reserve = ring.reserve_frames as u64;
        let refill = reserve > 0 && padding < reserve + cycle.saturating_sub(self.period_frames);
        // A dry reserve is a gap: the title then mixes as fast as it can.
        let behind = ring.primed && padding < reserve / 2;
        drop(ring);
        if progress == self.last_request {
            return false;
        }
        if capacity.saturating_sub(padding) < self.period_frames {
            self.notified = drained;
            return false;
        }
        if pass == SpatialPass::PendingSilence && now < self.retry_deadline && cycle > 0 {
            let available = padding + drained.saturating_sub(self.last_request.0);
            let through_retry = (self.period_frames * 3 / 2).div_ceil(cycle) * cycle;
            let through_next = (self.period_frames * 5 / 2).div_ceil(cycle) * cycle;
            if available >= through_retry && available + self.period_frames >= through_next {
                self.next = self.retry_deadline;
                return false;
            }
        }
        if drained.saturating_sub(self.notified) >= self.period_frames {
            self.notified =
                (self.notified + self.period_frames).max(drained.saturating_sub(capacity));
        } else if refill || (cycle > self.period_frames && padding < cycle) {
            self.notified = drained;
        } else {
            return false;
        }
        self.last_request = progress;
        self.retry_deadline = now + self.period * 3 / 2;
        let earliest = if behind { now } else { now + self.period * 9 / 10 };
        self.next = if refill { earliest } else { (self.next + self.period).max(earliest) };
        true
    }
}

fn sync_sinks(
    sinks: &Mutex<Vec<Arc<SharedState>>>,
    sinks_gen: &AtomicU64,
    seen_gen: &mut u64,
    snapshot: &mut Vec<Arc<SharedState>>,
) {
    if sinks_gen.load(Ordering::Acquire) == *seen_gen {
        return;
    }
    let list = lock(sinks);
    snapshot.clone_from(&list);
    *seen_gen = sinks_gen.load(Ordering::Relaxed);
}

fn notify_loop(
    generation: u64,
    sinks: Arc<Mutex<Vec<Arc<SharedState>>>>,
    sinks_gen: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    failed: Arc<AtomicBool>,
) {
    pengvin_linux::thread::prefer_latency();
    let mut seen_notify = NOTIFY.load(Ordering::Acquire);
    let mut seen_quantum = QUANTUM.load(Ordering::Acquire);
    let mut ticks: u32 = 0;
    let mut reported_skips = RT_SKIPS.load(Ordering::Relaxed);
    let mut reported_late = LATE_PASSES.load(Ordering::Relaxed);
    let mut playing = false;
    let mut check = clock::monotonic() + STREAMING_TIMEOUT;
    let mut deadline = check;
    let mut snapshot: Vec<Arc<SharedState>> = Vec::with_capacity(4);
    let mut seen_sinks_gen: u64 = 0;
    while !stop.load(Ordering::Acquire) && !failed.load(Ordering::Acquire) {
        futex::wait(&NOTIFY, seen_notify, clock::Deadline::Monotonic(deadline));
        seen_notify = NOTIFY.load(Ordering::Acquire);
        let now_quantum = QUANTUM.load(Ordering::Acquire);
        if stop.load(Ordering::Acquire) || failed.load(Ordering::Acquire) {
            break;
        }
        sync_sinks(&sinks, &sinks_gen, &mut seen_sinks_gen, &mut snapshot);
        let active = snapshot.iter().any(|sink| sink.wakes());
        let now = clock::monotonic();
        if now_quantum != seen_quantum || !active || !playing {
            check = now + STREAMING_TIMEOUT;
        } else if now >= check {
            let status = lock(&STREAM_STATE.0);
            if QUANTUM.load(Ordering::Acquire) != seen_quantum {
                continue;
            }
            if !stop.load(Ordering::Acquire) {
                status.fail(generation, &failed);
                tracing::warn!(state = status.state, "audio pw-native: no playback for two seconds; switching output");
            }
            break;
        }
        playing = active;
        if now_quantum != seen_quantum {
            seen_quantum = now_quantum;
            ticks = ticks.wrapping_add(1);
            if ticks.is_multiple_of(500) {
                let skips = RT_SKIPS.load(Ordering::Relaxed);
                if skips != reported_skips {
                    tracing::info!(
                        contended = skips - reported_skips,
                        total = skips,
                        "audio pw-native: quanta mixed with a contended lock"
                    );
                    reported_skips = skips;
                }
                let late = LATE_PASSES.load(Ordering::Relaxed);
                if late != reported_late {
                    tracing::info!(
                        late = late - reported_late,
                        total = late,
                        "audio pw-native: passes asked for at once, the title was behind"
                    );
                    reported_late = late;
                }
            }
        }
        deadline = check;
        for shared in &snapshot {
            let mut pacer = lock(&shared.pw_pacer);
            let now = clock::monotonic();
            let wake = pacer.request(shared, now);
            if pacer.next > now {
                deadline = deadline.min(pacer.next);
            }
            drop(pacer);
            if wake {
                shared.call_back();
            }
        }
    }
    if failed.load(Ordering::Acquire) {
        let detached = {
            let mut list = lock(&sinks);
            let detached = std::mem::take(&mut *list);
            sinks_gen.fetch_add(1, Ordering::Release);
            detached
        };
        for shared in detached {
            let _ctrl = lock(&shared.ctrl_lock);
            shared.ctrl_cv.notify_all();
        }
    }
}

/// Claims a new stream generation under `STREAM_STATE`, atomically clearing `ACTIVE` and
/// `FAILED` so failed startup cannot leave `ACTIVE` stuck true and paused stale callbacks cannot
/// overwrite the new generation.
fn claim_generation() -> u64 {
    let (slot, cv) = &STREAM_STATE;
    let mut status = lock(slot);
    status.generation += 1;
    status.state = 0;
    ACTIVE.store(false, Ordering::Release);
    FAILED.store(false, Ordering::Release);
    cv.notify_all();
    status.generation
}

fn wait_streaming(generation: u64, timeout: Duration) -> bool {
    let (slot, cv) = &STREAM_STATE;
    let guard = lock(slot);
    let (status, _) = match cv.wait_timeout_while(guard, timeout, |s| {
        s.generation == generation
            && s.state != PW_STREAM_STATE_STREAMING
            && s.state != PW_STREAM_STATE_ERROR
    }) {
        Ok(pair) => pair,
        Err(e) => e.into_inner(),
    };
    status.generation == generation && status.state == PW_STREAM_STATE_STREAMING
}

fn try_lock<T>(m: &Mutex<T>) -> Option<MutexGuard<'_, T>> {
    match m.try_lock() {
        Ok(guard) => Some(guard),
        Err(TryLockError::Poisoned(e)) => Some(e.into_inner()),
        Err(TryLockError::WouldBlock) => None,
    }
}

/// Realtime-side `try_lock` with a short bounded spin: the other holders keep these locks for
/// microseconds, so a brief retry avoids dropping a whole quantum to silence.
fn try_lock_rt<T>(m: &Mutex<T>) -> Option<MutexGuard<'_, T>> {
    for _ in 0..RT_LOCK_SPINS {
        if let Some(guard) = try_lock(m) {
            return Some(guard);
        }
        std::hint::spin_loop();
    }
    RT_SKIPS.fetch_add(1, Ordering::Relaxed);
    None
}

type PwInit = unsafe extern "C" fn(*mut c_int, *mut *mut *mut c_char);
type PwThreadLoopNew = unsafe extern "C" fn(*const c_char, *const c_void) -> *mut c_void;
type PtrToPtr = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type PtrToInt = unsafe extern "C" fn(*mut c_void) -> c_int;
type PtrToVoid = unsafe extern "C" fn(*mut c_void);
type PropsNewString = unsafe extern "C" fn(*const c_char) -> *mut c_void;
type GetVersion = unsafe extern "C" fn() -> *const c_char;
type StreamNewSimple = unsafe extern "C" fn(
    *mut c_void,
    *const c_char,
    *mut c_void,
    *const StreamEvents,
    *mut c_void,
) -> *mut c_void;
type StreamConnect =
    unsafe extern "C" fn(*mut c_void, c_int, u32, c_uint, *mut *const c_void, u32) -> c_int;
type StreamDequeue = unsafe extern "C" fn(*mut c_void) -> *mut PwBuffer;
type StreamQueue = unsafe extern "C" fn(*mut c_void, *mut PwBuffer) -> c_int;
type StreamSetActive = unsafe extern "C" fn(*mut c_void, bool) -> c_int;

#[repr(C)]
struct StreamEvents {
    version: u32,
    destroy: *const c_void,
    state_changed: Option<unsafe extern "C" fn(*mut c_void, c_int, c_int, *const c_char)>,
    control_info: *const c_void,
    io_changed: *const c_void,
    param_changed: *const c_void,
    add_buffer: *const c_void,
    remove_buffer: *const c_void,
    process: Option<unsafe extern "C" fn(*mut c_void)>,
    drained: *const c_void,
    command: *const c_void,
    trigger_done: *const c_void,
}

struct EventsTable(StreamEvents);
// SAFETY: the table holds only function pointers and null pointers, never mutated.
unsafe impl Sync for EventsTable {}

static EVENTS: EventsTable = EventsTable(StreamEvents {
    version: 2,
    destroy: std::ptr::null(),
    state_changed: Some(on_state),
    control_info: std::ptr::null(),
    io_changed: std::ptr::null(),
    param_changed: std::ptr::null(),
    add_buffer: std::ptr::null(),
    remove_buffer: std::ptr::null(),
    process: Some(on_process),
    drained: std::ptr::null(),
    command: std::ptr::null(),
    trigger_done: std::ptr::null(),
});

/// `struct pw_buffer` (stream.h); `requested` exists from PipeWire 0.3.49 and is read only on newer libraries.
#[repr(C)]
struct PwBuffer {
    buffer: *mut SpaBuffer,
    user_data: *mut c_void,
    size: u64,
    requested: u64,
}

#[repr(C)]
struct SpaBuffer {
    n_metas: u32,
    n_datas: u32,
    metas: *mut c_void,
    datas: *mut SpaData,
}

#[repr(C)]
struct SpaData {
    type_: u32,
    flags: u32,
    fd: i64,
    mapoffset: u32,
    maxsize: u32,
    data: *mut c_void,
    chunk: *mut SpaChunk,
}

#[repr(C)]
struct SpaChunk {
    offset: u32,
    size: u32,
    stride: i32,
    flags: i32,
}

#[derive(Clone, Copy)]
struct Funcs {
    dequeue: StreamDequeue,
    queue: StreamQueue,
}

static FUNCS: OnceLock<Funcs> = OnceLock::new();

/// Realtime state the process callback mutates. Owned by `CallbackData`, freed after the stream is destroyed.
struct RtState {
    sinks: Arc<Mutex<Vec<Arc<SharedState>>>>,
    stream: *mut c_void,
    channels: usize,
    quantum: usize,
    use_requested: bool,
    scratch: Vec<f32>,
    mix: Vec<f32>,
    callbacks: u64,
    latency_asked: bool,
}

/// Callback userdata shared across PipeWire's thread-loop (`on_state`) and realtime (`on_process`)
/// threads. Keeping `generation` immutable outside `UnsafeCell<RtState>` ensures `on_process`
/// creates `&mut RtState` without aliasing `on_state`'s shared read of `generation`.
struct CallbackData {
    generation: u64,
    failed: Arc<AtomicBool>,
    rt: UnsafeCell<RtState>,
}

struct StreamGuard {
    sinks: Arc<Mutex<Vec<Arc<SharedState>>>>,
    sinks_gen: Arc<AtomicU64>,
    rate: u32,
    channel_mask: u32,
    generation: u64,
    failed: Arc<AtomicBool>,
    registered: bool,
    loop_: *mut c_void,
    stream: *mut c_void,
    state: *mut CallbackData,
    disconnect: PtrToInt,
    destroy_stream: PtrToVoid,
    stop_loop: PtrToVoid,
    destroy_loop: PtrToVoid,
    lock: PtrToVoid,
    unlock: PtrToVoid,
    notifier: Option<(Arc<AtomicBool>, JoinHandle<()>)>,
}

// SAFETY: `StreamGuard` is only mutated on its `Drop` after the last sink handle releases it,
// and PipeWire's own calls are serialised by the thread loop lock taken in `Drop`.
unsafe impl Send for StreamGuard {}
// SAFETY: `StreamGuard` offers no shared `&self` mutation; only `Drop` cleans up after refcount 0.
unsafe impl Sync for StreamGuard {}

pub(super) struct Handle {
    sink_id: u64,
    stream: Arc<StreamGuard>,
}

impl Handle {
    pub(super) fn is_live(&self) -> bool {
        !self.stream.failed.load(Ordering::Acquire)
    }

    /// Per-stream failure latch so fallback workers still observe an error on their stream
    /// generation even if a newer stream opens and clears the global `FAILED` flag first.
    pub(super) fn failed_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.stream.failed)
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        let mut list = lock(&self.stream.sinks);
        list.retain(|s| s.id != self.sink_id);
        self.stream.sinks_gen.fetch_add(1, Ordering::Release);
        let remaining = list.len();
        drop(list);
        tracing::debug!(id = self.sink_id, remaining, "audio pw-native: detached sink");
    }
}

unsafe extern "C" fn on_state(data: *mut c_void, old: c_int, state: c_int, error: *const c_char) {
    if data.is_null() {
        return;
    }
    // SAFETY: `data` is the `CallbackData` boxed in `open_stream`, alive until `destroy_stream`
    // + `stop_loop`. `generation` and `failed` are immutable and outside `rt`'s `UnsafeCell`.
    let cb = unsafe { &*(data as *const CallbackData) };
    let failed = {
        let (slot, cv) = &STREAM_STATE;
        let mut status = lock(slot);
        let current = status.generation == cb.generation;
        let lost = state == PW_STREAM_STATE_ERROR
            || (current && state == PW_STREAM_STATE_UNCONNECTED && ACTIVE.load(Ordering::Acquire));
        if lost {
            status.fail(cb.generation, &cb.failed);
        }
        if !current {
            return;
        }
        status.state = state;
        cv.notify_all();
        lost
    };
    let msg = if error.is_null() {
        String::new()
    } else {
        // SAFETY: PipeWire passes a NUL-terminated string or null.
        unsafe { CStr::from_ptr(error) }.to_string_lossy().into_owned()
    };
    tracing::debug!(old, state, error = %msg, "audio pw-native: stream state");
    if failed {
        tracing::warn!(state, error = %msg, "audio pw-native: lost stream; the worker backend takes over");
    }
}

unsafe extern "C" fn on_process(data: *mut c_void) {
    if data.is_null() {
        return;
    }
    // SAFETY: `data` is the `CallbackData` boxed in `open_stream`, alive until the stream is
    // destroyed. PipeWire serialises `on_process`, so `&mut RtState` covers only `rt`.
    let cb = unsafe { &*(data as *const CallbackData) };
    if cb.failed.load(Ordering::Acquire) {
        return;
    }
    let st = unsafe { &mut *cb.rt.get() };
    if !st.latency_asked {
        st.latency_asked = true;
        pengvin_linux::thread::prefer_latency();
    }
    let Some(f) = FUNCS.get().copied() else {
        return;
    };
    // SAFETY: the stream pointer is valid while the stream exists.
    let buf = unsafe { (f.dequeue)(st.stream) };
    if buf.is_null() {
        return;
    }
    // SAFETY: PipeWire hands a valid buffer between dequeue and queue.
    let filled = unsafe { fill(st, buf) };
    // SAFETY: the buffer is still ours; queue it back to PipeWire.
    if unsafe { (f.queue)(st.stream, buf) } >= 0 && filled {
        tick_quantum();
    }
}

/// # Safety
/// `sb` must be a valid spa buffer for the current callback.
unsafe fn empty_chunks(sb: *mut SpaBuffer) {
    // SAFETY: caller contract; `datas` holds `n_datas` entries.
    let (n, datas) = unsafe { ((*sb).n_datas as usize, (*sb).datas) };
    if datas.is_null() {
        return;
    }
    for i in 0..n {
        // SAFETY: `i < n_datas`, so the entry exists.
        let d = unsafe { &*datas.add(i) };
        if !d.chunk.is_null() {
            // SAFETY: the chunk belongs to the buffer for this callback.
            unsafe { (*d.chunk).size = 0 };
        }
    }
}

fn mix_sinks(sinks: &[Arc<SharedState>], frames: usize, ch: usize, scratch: &mut [f32], mix: &mut [f32]) {
    let samples = frames * ch;
    mix[..samples].fill(0.0);
    for sink in sinks {
        if !sink.running.load(Ordering::Acquire) {
            continue;
        }
        let Some(mut ring) = try_lock_rt(&sink.ring) else {
            continue;
        };
        let priming = sink.source == "spatial"
            && !ring.primed
            && frames < ring.period_frames
            && ring.available_read_frames() < ring.reserve_frames + ring.period_frames;
        let read = if priming { 0 } else { ring.read_cycle(&mut scratch[..samples]) };
        sink.pw_last_cycle_frames
            .store(frames as u32, Ordering::Release);
        sink.pw_drained_frames.fetch_add(frames as u64, Ordering::Release);
        drop(ring);
        scratch[read * ch..samples].fill(0.0);
        sink.frames_played.fetch_add(frames as u64, Ordering::Relaxed);
        let volume = f32::from_bits(sink.volume_bits.load(Ordering::Relaxed));
        let muted = sink.muted.load(Ordering::Relaxed) || super::muted();
        apply_volume_and_mute(&mut scratch[..samples], volume, muted);
        mix_add_f32(&mut mix[..samples], &scratch[..samples], 1.0);
    }
    for s in &mut mix[..samples] {
        *s = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
    }
}

/// Fills one dequeued buffer by mixing all active sinks. Never blocks and never calls out:
/// contended locks give silence for this quantum.
/// # Safety
/// `buf` must be a buffer dequeued from `st.stream` and not yet queued.
unsafe fn fill(st: &mut RtState, buf: *mut PwBuffer) -> bool {
    // SAFETY: caller contract; the spa buffer is valid for the quantum.
    let sb = unsafe { (*buf).buffer };
    if sb.is_null() {
        return false;
    }
    // SAFETY: caller contract; `n_datas` and `datas` describe the buffer.
    let n_datas = unsafe { (*sb).n_datas } as usize;
    if n_datas != st.channels || unsafe { (*sb).datas.is_null() } {
        // SAFETY: as above.
        unsafe { empty_chunks(sb) };
        return false;
    }
    let ch = st.channels;
    // SAFETY: `n_datas == ch` entries were checked above.
    let datas = unsafe { std::slice::from_raw_parts_mut((*sb).datas, ch) };

    // SAFETY: `requested` is only read when the library is new enough to define it.
    let want = if st.use_requested && unsafe { (*buf).requested } > 0 {
        unsafe { (*buf).requested as usize }
    } else {
        st.quantum
    };
    let max_frames = datas
        .iter()
        .map(|d| d.maxsize as usize / 4)
        .min()
        .unwrap_or(0);
    let frames = max_frames.min(want).min(SCRATCH_FRAMES);
    if frames == 0 || datas.iter().any(|d| d.data.is_null() || d.chunk.is_null()) {
        unsafe { empty_chunks(sb) };
        return false;
    }
    let samples = frames * ch;
    st.callbacks += 1;

    if let Some(sinks) = try_lock_rt(&st.sinks) {
        mix_sinks(&sinks, frames, ch, &mut st.scratch, &mut st.mix);
    } else {
        st.mix[..samples].fill(0.0);
    }

    for (c, d) in datas.iter_mut().enumerate() {
        let out = unsafe { std::slice::from_raw_parts_mut(d.data as *mut f32, frames) };
        for (i, sample) in out.iter_mut().enumerate() {
            *sample = st.mix[i * ch + c];
        }
        let chunk = unsafe { &mut *d.chunk };
        chunk.offset = 0;
        chunk.stride = 4;
        chunk.size = (frames * 4) as u32;
    }
    true
}

/// Built as little-endian words: pod header, object header, then five properties of 6 words each,
/// and for more than two channels the speaker of each (`SPA_FORMAT_AUDIO_position`, an array of
/// ids), in the Windows order the title mixes in ([`super::super::speakers::spa_positions`]).
fn format_pod(rate: u32, channel_mask: u32) -> Vec<u32> {
    let mut body: Vec<u32> = vec![
        SPA_TYPE_OBJECT_FORMAT,
        SPA_PARAM_ENUM_FORMAT,
        1, 0, 4, 3, 1, 0,
        2, 0, 4, 3, 1, 0,
        0x10001, 0, 4, 3, 0x206, 0,
        0x10003, 0, 4, 4, rate, 0,
        0x10004, 0, 4, 4, channel_mask.count_ones(), 0,
    ];
    if let Some(positions) = super::super::speakers::spa_positions(channel_mask) {
        // Key, flags, then an Array pod (type 13) of Id children (size 4, type 3), padded to 8 bytes.
        body.extend([0x10005, 0, (8 + 4 * positions.len()) as u32, 13, 4, 3]);
        body.extend(&positions);
        if positions.len() % 2 == 1 {
            body.push(0);
        }
    }
    let mut pod = vec![(body.len() * 4) as u32, SPA_TYPE_OBJECT];
    pod.extend(body);
    pod
}

fn parse_version(s: &str) -> Option<(u32, u32, u32)> {
    let mut parts = s.split('.').map(|p| {
        p.chars()
            .take_while(|c| c.is_ascii_digit())
            .collect::<String>()
            .parse::<u32>()
            .ok()
    });
    Some((parts.next()??, parts.next()??, parts.next().unwrap_or(Some(0))?))
}

fn version_has_requested(v: (u32, u32, u32)) -> bool {
    v >= (0, 3, 49)
}

fn dl_sym<F: Copy>(lib: *mut c_void, name: &str) -> Option<F> {
    let cname = CString::new(name).ok()?;
    // SAFETY: live dlopen handle and NUL-terminated name; caller names the exact C type.
    let ptr = unsafe { libc::dlsym(lib, cname.as_ptr()) };
    if ptr.is_null() {
        return None;
    }
    // SAFETY: the pointer is a function of type F per the PipeWire ABI listed above.
    Some(unsafe { std::mem::transmute_copy(&ptr) })
}

fn sym<F: Copy>(lib: *mut c_void, name: &str) -> Result<F, String> {
    dl_sym(lib, name).ok_or_else(|| format!("symbol {name} missing from libpipewire"))
}

fn format_matches(stream_rate: u32, stream_mask: u32, spec: AudioSpec) -> Result<(), String> {
    if stream_rate == spec.sample_rate && stream_mask == spec.channel_mask {
        Ok(())
    } else {
        Err(format!(
            "shared native stream is {stream_rate} Hz mask {stream_mask:#x}; sink wants {} Hz mask {:#x}",
            spec.sample_rate, spec.channel_mask
        ))
    }
}

pub(super) fn open(spec: AudioSpec, shared: Arc<SharedState>) -> Result<Handle, String> {
    open_with(spec, shared, open_stream)
}

fn open_with(
    spec: AudioSpec,
    shared: Arc<SharedState>,
    make_stream: impl FnOnce(
        AudioSpec,
        Arc<Mutex<Vec<Arc<SharedState>>>>,
    ) -> Result<StreamGuard, String>,
) -> Result<Handle, String> {
    connect(spec, lock(&HUB), make_stream)?.attach(shared)
}

pub(super) struct Connection(Arc<StreamGuard>);

impl Connection {
    pub(super) fn attach(self, shared: Arc<SharedState>) -> Result<Handle, String> {
        let stream = self.0;
        let sink_id = shared.id;
        let mut list = lock(&stream.sinks);
        if stream.failed.load(Ordering::Acquire) {
            return Err("stream stopped before attaching the sink".into());
        }
        list.push(shared);
        stream.sinks_gen.fetch_add(1, Ordering::Release);
        let sinks = list.len();
        drop(list);
        tracing::info!(id = sink_id, sinks, "audio pw-native: attached sink");
        Ok(Handle { sink_id, stream })
    }
}

pub(super) fn retry(spec: AudioSpec) -> Option<JoinHandle<Option<Connection>>> {
    std::thread::Builder::new()
        .name("pengvin audio reopen".into())
        .spawn(move || connect(spec, try_lock(&HUB)?, open_stream).ok())
        .ok()
}

fn connect(
    spec: AudioSpec,
    mut hub: MutexGuard<'_, Option<Weak<StreamGuard>>>,
    make_stream: impl FnOnce(
        AudioSpec,
        Arc<Mutex<Vec<Arc<SharedState>>>>,
    ) -> Result<StreamGuard, String>,
) -> Result<Connection, String> {
    if !(1..=8).contains(&spec.channels) {
        return Err(format!("{} channels: up to 8 are native", spec.channels));
    }
    if !native_failed()
        && let Some(stream) = hub.as_ref().and_then(Weak::upgrade)
    {
        drop(hub);
        format_matches(stream.rate, stream.channel_mask, spec)?;
        return Ok(Connection(stream));
    }
    *hub = None;
    let stream = Arc::new(make_stream(spec, Arc::new(Mutex::new(Vec::new())))?);
    *hub = Some(Arc::downgrade(&stream));
    Ok(Connection(stream))
}

fn open_stream(spec: AudioSpec, sinks: Arc<Mutex<Vec<Arc<SharedState>>>>) -> Result<StreamGuard, String> {
    static LIB: OnceLock<usize> = OnceLock::new();
    let lib = *LIB.get_or_init(|| unsafe {
        libc::dlopen(c"libpipewire-0.3.so.0".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) as usize
    }) as *mut c_void;
    if lib.is_null() {
        return Err("libpipewire-0.3.so.0 not found".into());
    }
    let init: PwInit = sym(lib, "pw_init")?;
    let loop_new: PwThreadLoopNew = sym(lib, "pw_thread_loop_new")?;
    let loop_get: PtrToPtr = sym(lib, "pw_thread_loop_get_loop")?;
    let loop_start: PtrToInt = sym(lib, "pw_thread_loop_start")?;
    let loop_stop: PtrToVoid = sym(lib, "pw_thread_loop_stop")?;
    let loop_destroy: PtrToVoid = sym(lib, "pw_thread_loop_destroy")?;
    let lock_loop: PtrToVoid = sym(lib, "pw_thread_loop_lock")?;
    let unlock_loop: PtrToVoid = sym(lib, "pw_thread_loop_unlock")?;
    let props_new: PropsNewString = sym(lib, "pw_properties_new_string")?;
    let stream_new: StreamNewSimple = sym(lib, "pw_stream_new_simple")?;
    let connect: StreamConnect = sym(lib, "pw_stream_connect")?;
    let disconnect: PtrToInt = sym(lib, "pw_stream_disconnect")?;
    let destroy_stream: PtrToVoid = sym(lib, "pw_stream_destroy")?;
    let dequeue: StreamDequeue = sym(lib, "pw_stream_dequeue_buffer")?;
    let queue: StreamQueue = sym(lib, "pw_stream_queue_buffer")?;
    let set_active: StreamSetActive = sym(lib, "pw_stream_set_active")?;
    let use_requested = dl_sym::<GetVersion>(lib, "pw_get_library_version")
        .and_then(|version| {
            // SAFETY: the library returns a static NUL-terminated version string.
            let text = unsafe { CStr::from_ptr(version()) }.to_str().ok()?;
            parse_version(text)
        })
        .is_some_and(version_has_requested);
    FUNCS.get_or_init(|| Funcs { dequeue, queue });

    static INIT: std::sync::Once = std::sync::Once::new();
    // SAFETY: pw_init accepts null argc/argv.
    INIT.call_once(|| unsafe { init(std::ptr::null_mut(), std::ptr::null_mut()) });

    let channels = spec.channels as usize;
    let cycle_frames = spec.period_frames.next_power_of_two().max(MIN_CYCLE_FRAMES);
    let loop_name = CString::new("pengvin-audio").map_err(|e| e.to_string())?;
    let props_str = CString::new(format!(
        "media.type=Audio media.category=Playback media.role=Game node.name=pengvin-audio node.latency={}/{}",
        cycle_frames, spec.sample_rate
    ))
    .map_err(|e| e.to_string())?;
    let stream_name = CString::new("pengvin audio").map_err(|e| e.to_string())?;

    // SAFETY: valid NUL-terminated name and null props.
    let thread_loop = unsafe { loop_new(loop_name.as_ptr(), std::ptr::null()) };
    if thread_loop.is_null() {
        return Err("pw_thread_loop_new returned null".into());
    }
    let generation = claim_generation();
    let failed = Arc::new(AtomicBool::new(false));
    let state = Box::into_raw(Box::new(CallbackData {
        generation,
        failed: Arc::clone(&failed),
        rt: UnsafeCell::new(RtState {
            sinks: Arc::clone(&sinks),
            stream: std::ptr::null_mut(),
            channels,
            quantum: cycle_frames as usize,
            use_requested,
            scratch: vec![0.0; SCRATCH_FRAMES * channels],
            mix: vec![0.0; SCRATCH_FRAMES * channels],
            callbacks: 0,
            latency_asked: false,
        }),
    }));

    // SAFETY: the thread loop was created above and is not running yet; on any failure below what
    // was made is destroyed and the state reclaimed.
    let ready = unsafe {
        let inner = loop_get(thread_loop);
        let props = props_new(props_str.as_ptr());
        let stream = stream_new(inner, stream_name.as_ptr(), props, &EVENTS.0, state.cast());
        (*(*state).rt.get()).stream = stream;
        if stream.is_null() {
            Err("pw_stream_new_simple returned null".to_string())
        } else {
            let pod = format_pod(spec.sample_rate, spec.channel_mask);
            let mut params: [*const c_void; 1] = [pod.as_ptr().cast()];
            let rc = connect(stream, PW_DIRECTION_OUTPUT, PW_ID_ANY, PW_STREAM_FLAGS, params.as_mut_ptr(), 1);
            if rc < 0 {
                destroy_stream(stream);
                Err(format!("pw_stream_connect returned {rc}"))
            } else {
                set_active(stream, true);
                let started = loop_start(thread_loop);
                if started < 0 {
                    disconnect(stream);
                    destroy_stream(stream);
                    Err(format!("pw_thread_loop_start returned {started}"))
                } else {
                    Ok(stream)
                }
            }
        }
    };
    let stream = match ready {
        Ok(stream) => stream,
        Err(reason) => {
            // SAFETY: the loop is not running and nothing references the state any more.
            unsafe {
                loop_destroy(thread_loop);
                drop(Box::from_raw(state));
            }
            return Err(reason);
        }
    };

    let sinks_gen = Arc::new(AtomicU64::new(1));
    let mut guard = StreamGuard {
        sinks: Arc::clone(&sinks),
        sinks_gen: Arc::clone(&sinks_gen),
        rate: spec.sample_rate,
        channel_mask: spec.channel_mask,
        generation,
        failed: Arc::clone(&failed),
        registered: false,
        loop_: thread_loop,
        stream,
        state,
        disconnect,
        destroy_stream,
        stop_loop: loop_stop,
        destroy_loop: loop_destroy,
        lock: lock_loop,
        unlock: unlock_loop,
        notifier: None,
    };
    if !wait_streaming(generation, STREAMING_TIMEOUT) {
        return Err(format!(
            "stream did not reach STREAMING within {} ms",
            STREAMING_TIMEOUT.as_millis()
        ));
    }

    let stop = Arc::new(AtomicBool::new(false));
    let notifier = {
        let stop = Arc::clone(&stop);
        let notify_sinks = Arc::clone(&sinks);
        let notify_sinks_gen = Arc::clone(&sinks_gen);
        let notify_failed = Arc::clone(&failed);
        std::thread::Builder::new()
            .name("pengvin audio notify".into())
            .spawn(move || {
                notify_loop(generation, notify_sinks, notify_sinks_gen, stop, notify_failed)
            })
            .map_err(|e| format!("notifier thread: {e}"))?
    };
    guard.notifier = Some((stop, notifier));

    let started_ok = {
        let (slot, _) = &STREAM_STATE;
        let status = lock(slot);
        if status.generation == generation
            && status.state == PW_STREAM_STATE_STREAMING
            && !failed.load(Ordering::Acquire)
        {
            ACTIVE.store(true, Ordering::Release);
            true
        } else {
            false
        }
    };
    if !started_ok {
        return Err("stream left STREAMING during startup".into());
    }
    guard.registered = true;

    pengvin_win32::time::set_pump_wait(wait_for_quantum);
    tracing::info!(channels, rate = spec.sample_rate, "audio pw-native: stream opened");
    Ok(guard)
}

impl Drop for StreamGuard {
    fn drop(&mut self) {
        // Serialize teardown against `pw_native::open` under `HUB` once the guard has been
        // handed out (`registered == true`); early failures inside `open_stream` already hold `HUB`.
        let mut hub = self.registered.then(|| lock(&HUB));
        {
            let (slot, _) = &STREAM_STATE;
            let status = lock(slot);
            if status.generation == self.generation {
                ACTIVE.store(false, Ordering::Release);
            }
        }
        if let Some((stop, notifier)) = self.notifier.take() {
            stop.store(true, Ordering::Release);
            tick_quantum();
            let _ = notifier.join();
        }
        // SAFETY: the loop and stream are live until this drop; PipeWire requires the lock for
        // disconnect/destroy and the stop to run without it.
        unsafe {
            (self.lock)(self.loop_);
            (self.disconnect)(self.stream);
            (self.destroy_stream)(self.stream);
            (self.unlock)(self.loop_);
            (self.stop_loop)(self.loop_);
            (self.destroy_loop)(self.loop_);
            let state = Box::from_raw(self.state);
            let callbacks = state.rt.into_inner().callbacks;
            tracing::info!(callbacks, "audio pw-native: stream closed");
        }
        if let Some(hub) = hub.as_mut()
            && hub
                .as_ref()
                .is_some_and(|entry| std::ptr::eq(entry.as_ptr(), self))
        {
            **hub = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    unsafe extern "C" fn noop_void(_: *mut c_void) {}
    unsafe extern "C" fn disconnect_triggers_state(stream: *mut c_void) -> c_int {
        // Simulate PipeWire firing `on_state(UNCONNECTED)` during `pw_stream_disconnect`.
        unsafe { on_state(stream, PW_STREAM_STATE_STREAMING, 0, std::ptr::null()) };
        0
    }

    fn make_test_shared(id: u64) -> Arc<SharedState> {
        use super::super::{CtrlState, PcmRing, SinkBackend};
        use std::time::Instant;

        Arc::new(SharedState {
            id,
            source: "test",
            opened_at: Instant::now(),
            ring: Mutex::new(PcmRing::new(1920, 2)),
            ctrl_lock: Mutex::new(CtrlState {
                running: true,
                shutdown: false,
            }),
            ctrl_cv: Condvar::new(),
            running: AtomicBool::new(true),
            paused: AtomicBool::new(false),
            volume_bits: AtomicU32::new(1.0_f32.to_bits()),
            muted: AtomicBool::new(false),
            frames_played: AtomicU64::new(0),
            backend_kind: Mutex::new(SinkBackend::Null),
            period_callback: Mutex::new(None),
            pw_pacer: Mutex::new(Pacer::new(AudioSpec::default())),
            pw_drained_frames: AtomicU64::new(0),
            pw_last_cycle_frames: AtomicU32::new(0),
        })
    }

    fn make_test_state(
        generation: u64,
        failed: Arc<AtomicBool>,
        sinks: Arc<Mutex<Vec<Arc<SharedState>>>>,
    ) -> *mut CallbackData {
        Box::into_raw(Box::new(CallbackData {
            generation,
            failed,
            rt: UnsafeCell::new(RtState {
                sinks,
                stream: std::ptr::null_mut(),
                channels: 2,
                quantum: 480,
                use_requested: false,
                scratch: Vec::new(),
                mix: Vec::new(),
                callbacks: 0,
                latency_asked: false,
            }),
        }))
    }

    fn make_test_guard(
        generation: u64,
        sinks: Arc<Mutex<Vec<Arc<SharedState>>>>,
    ) -> StreamGuard {
        let failed = Arc::new(AtomicBool::new(false));
        let state = make_test_state(generation, Arc::clone(&failed), Arc::clone(&sinks));
        StreamGuard {
            sinks,
            sinks_gen: Arc::new(AtomicU64::new(1)),
            rate: AudioSpec::default().sample_rate,
            channel_mask: AudioSpec::default().channel_mask,
            generation,
            failed,
            registered: true,
            loop_: std::ptr::null_mut(),
            stream: state.cast(),
            state,
            disconnect: disconnect_triggers_state,
            destroy_stream: noop_void,
            stop_loop: noop_void,
            destroy_loop: noop_void,
            lock: noop_void,
            unlock: noop_void,
            notifier: None,
        }
    }

    #[test]
    fn populated_hub_error_and_drop_paths_never_self_deadlock() {
        use std::sync::Barrier;

        let _serial = lock(&TEST_LOCK);
        *lock(&HUB) = None;

        let spec48 = AudioSpec::default();
        let spec44 = AudioSpec {
            sample_rate: 44_100,
            ..spec48
        };

        let start_fake = |_: AudioSpec, sinks: Arc<Mutex<Vec<Arc<SharedState>>>>| {
            let generation = claim_generation();
            {
                let mut status = lock(&STREAM_STATE.0);
                status.state = PW_STREAM_STATE_STREAMING;
                ACTIVE.store(true, Ordering::Release);
            }
            Ok(make_test_guard(generation, sinks))
        };

        // 1) Format mismatch on a populated HUB returns Err without deadlocking or dropping stream.
        let h1 = open_with(spec48, make_test_shared(1), start_fake).expect("open 1");
        let mismatch = open_with(spec44, make_test_shared(2), start_fake);
        assert!(mismatch.is_err());
        assert!(native_active());
        assert!(lock(&HUB).is_some());

        // A spatial sink sharing the first stream has one queued period left when it fails.
        let frames = spec48.period_frames as usize;
        let spatial = super::super::AudioSink::from_backend(
            AudioSpec { reserve_frames: spec48.period_frames, ..spec48 },
            || panic!("expected the existing native stream"),
            None,
            true,
            "spatial",
        )
        .unwrap();
        let samples = frames * usize::from(spec48.channels);
        assert_eq!(spatial.write_f32(&vec![0.5; samples]), frames);
        assert_eq!(spatial.write_f32(&vec![0.5; samples]), frames);
        {
            let mut ring = lock(&spatial.shared.ring);
            assert_eq!(ring.read_frames(&mut vec![0.0; samples]), frames);
        }

        // 2) Failed-stream recovery replaces HUB cleanly; dropping old handle while newer entry is
        // in HUB must not self-deadlock and must keep the newer HUB entry intact.
        // Also verify generation A's per-stream failure latch survives generation B clearing FAILED.
        unsafe {
            on_state(
                h1.stream.state.cast(),
                PW_STREAM_STATE_STREAMING,
                PW_STREAM_STATE_ERROR,
                c"stream A failed".as_ptr(),
            );
        }
        let h1_failed = h1.failed_flag();
        assert!(h1_failed.load(Ordering::Acquire));
        let h2 = open_with(spec48, make_test_shared(3), start_fake).expect("replacement open");
        assert!(!native_failed(), "generation B cleared global FAILED");
        assert!(
            h1_failed.load(Ordering::Acquire),
            "generation A's per-stream failure flag must stay set after generation B opens"
        );
        assert!(!h2.failed_flag().load(Ordering::Acquire));
        // The fallback worker needs the next silent period immediately. A native stream
        // would defer it for the next mixer cycle, but this sink lost that stream.
        assert_eq!(spatial.write_f32(&vec![0.0; samples]), frames);
        drop(spatial);
        let current = Arc::as_ptr(&h2.stream);
        drop(h1);
        assert!(native_active());
        assert_eq!(lock(&HUB).as_ref().map(Weak::as_ptr), Some(current));

        // 3) Failed replacement clears ACTIVE and HUB cleanly even when old handle drops after.
        FAILED.store(true, Ordering::Release);
        let failed = open_with(spec48, make_test_shared(4), |_, _| {
            let _gen = claim_generation();
            Err("simulated startup failure".into())
        });
        assert!(failed.is_err());
        assert!(!native_active());
        drop(h2);
        assert!(!native_active());
        assert!(lock(&HUB).is_none());

        // 4) Concurrent drop + open_with on format mismatch and FAILED recovery (previously
        // triggered self-deadlock when the temporary upgraded Arc dropped last under HUB).
        for iter in 0..64u64 {
            let handle = open_with(spec48, make_test_shared(100 + iter), start_fake).expect("open");
            let test_failed = iter % 2 == 1;
            if test_failed {
                FAILED.store(true, Ordering::Release);
            }
            let barrier = Arc::new(Barrier::new(2));
            let b_drop = Arc::clone(&barrier);
            let dropper = std::thread::spawn(move || {
                b_drop.wait();
                drop(handle);
            });
            barrier.wait();
            let res = if test_failed {
                open_with(spec48, make_test_shared(200 + iter), |_, _| {
                    let _ = claim_generation();
                    Err("recovery failed".into())
                })
            } else {
                open_with(spec44, make_test_shared(200 + iter), |_, _| {
                    Err("unexpected new stream".into())
                })
            };
            assert!(res.is_err());
            dropper.join().expect("dropper must not deadlock");
            assert!(lock(&HUB).is_none());
            assert!(!native_active());
        }
    }
}
