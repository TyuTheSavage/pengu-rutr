//! Completion stays in order: a status entry is written once every earlier request on its queue has finished, with the first failure since the previous entry.
#![allow(non_snake_case)]

use std::borrow::Cow;
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::ffi::{CStr, c_char, c_void};
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};
use super::xmem::{self, PageError, PhysicalWrite};
use pengvin_probe::{Condvar, Mutex, MutexGuard};

use pengvin_core::callback::Callbacks;
use pengvin_core::diagnostics::FileFault;
use pengvin_formats::bcpack::{self, Tables};
use pengvin_win32::file_hooks::{self, Plan};

use super::xasync::{E_INVALIDARG, E_NOTIMPL, E_PENDING};
use super::xgameruntime::{Guid, HRESULT, Methods, Object, S_OK, add_ref, missing, put};
use crate::{HleModule, hle_export};
#[cfg(not(test))]
use pengvin_gpu::vk::feed::written_unseen;
#[cfg(test)]
use tests::written_unseen;

const FACTORY: Guid = Guid::new(
    0x6295_9d11,
    0xd45f,
    0x4884,
    [0xa0, 0xa3, 0xf7, 0x86, 0x2e, 0xa2, 0x43, 0xae],
);
const WORKERS: usize = 8;
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
const END_OF_FILE: HRESULT = 0x8007_0026_u32 as i32;
const INVALID_DATA: HRESULT = 0x8007_000D_u32 as i32;
/// `E_FAIL`: a worker panicked while reading, decoding or landing a request.
const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;

mod archives;
mod blocks;
mod disk;
mod landings;
mod store;
mod title_reads;

pub use archives::ARCHIVES;
pub use landings::explain_refused;
pub use store::open as open_decoded_store;
pub use title_reads::read_failed;
pub(crate) mod destinations;
pub(crate) mod pager_allocations;
mod rereads;

use pengvin_gpu::streamed::{self, Destination};

type Out = *mut *mut c_void;

static FACTORY_OBJECT: Object = Object::new("dstorage factory", &FACTORY_VTABLE);

pub(crate) extern "win64" fn DStorageGetFactory(iid: *const Guid, out: Out) -> HRESULT {
    // SAFETY: the title passes a GUID (null tolerated).
    match unsafe { iid.as_ref() } {
        Some(&iid) if iid == FACTORY => {
            put(out, std::ptr::from_ref(&FACTORY_OBJECT).cast_mut().cast())
        }
        iid => {
            tracing::warn!(iid = ?iid.map(Guid::to_string), "DStorageGetFactory: unknown interface");
            E_NOINTERFACE
        }
    }
}

#[repr(C)]
struct Instance<T> {
    base: Object,
    refs: AtomicU32,
    state: T,
}

impl<T> Instance<T> {
    fn create(base: Object, state: T) -> *mut c_void {
        Box::into_raw(Box::new(Instance {
            base,
            refs: AtomicU32::new(1),
            state,
        }))
        .cast()
    }
}

extern "win64" fn add_ref_instance<T>(this: *const Instance<T>) -> u32 {
    // SAFETY: an instance we created and the title still holds.
    unsafe { &*this }.refs.fetch_add(1, Ordering::Relaxed) + 1
}

extern "win64" fn release<T>(this: *mut Instance<T>) -> u32 {
    // SAFETY: as above.
    let left = unsafe { &*this }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference; created by `Instance::create`.
        drop(unsafe { Box::from_raw(this) });
    }
    left
}

fn iid_text(iid: *const Guid) -> String {
    // SAFETY: the title passes a GUID (null tolerated).
    unsafe { iid.as_ref() }.map_or_else(|| "null".into(), Guid::to_string)
}

fn win32_hresult(code: u32) -> HRESULT {
    (0x8007_0000 | (code & 0xffff)) as i32
}

fn from_win32(error: &std::io::Error) -> HRESULT {
    win32_hresult(pengvin_win32::fs::io_error_to_win32(error))
}


type Factory = *const Object;

extern "win64" fn open_file(_: Factory, path: *const u16, iid: *const Guid, out: Out) -> HRESULT {
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 1;
    const OPEN_EXISTING: u32 = 3;
    if path.is_null() {
        return E_INVALIDARG;
    }
    let handle = super::files::CreateFileW(
        path,
        GENERIC_READ,
        FILE_SHARE_READ,
        std::ptr::null(),
        OPEN_EXISTING,
        0,
        std::ptr::null_mut(),
    );
    // SAFETY: the title passes a NUL-terminated path.
    let name = unsafe {
        let len = (0..).take_while(|&i| *path.add(i) != 0).count();
        String::from_utf16_lossy(std::slice::from_raw_parts(path, len))
    };
    if handle as isize == -1 {
        let code = pengvin_win32::fs::last_error();
        tracing::warn!(path = name, code, "dstorage: opening a file failed");
        return win32_hresult(code);
    }
    let kept = name.clone();
    tracing::info!(path = %name, iid = iid_text(iid), "dstorage: file opened");
    let Some((file, claims, shown)) = pengvin_win32::fs::take_std_file_claimed(handle) else {
        return E_INVALIDARG;
    };
    let files = Files::new(file);
    let told = claims.clone();
    let file = Instance::create(
        Object::new("dstorage file", &FILE_VTABLE),
        File {
            files,
            raw_path: name,
            normalized_path: std::sync::OnceLock::new(),
            id: std::sync::OnceLock::new(),
            claims,
            fault_told: AtomicBool::new(false),
            shown,
        },
    );
    OPENED_FILES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((file as usize, kept));
    if let Some(claims) = told {
        claims.object(file as usize);
    }
    put(out, file)
}

extern "win64" fn create_status_array(
    _: Factory,
    capacity: u32,
    name: *const c_char,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    tracing::info!(
        capacity,
        name = text(name),
        iid = iid_text(iid),
        "dstorage: status array"
    );
    let entries = (0..capacity).map(|_| AtomicI32::new(S_OK)).collect();
    let array = Instance::create(
        Object::new("dstorage status array", &STATUS_VTABLE),
        StatusArray { entries },
    );
    put(out, array)
}

/// The queue's description: as in 2020, plus a field the title sets to 1.
#[repr(C)]
struct QueueDesc {
    source_type: u64,
    capacity: u16,
    priority: i8,
    name: *const c_char,
    unknown: u64,
}

extern "win64" fn create_queue(
    _: Factory,
    desc: *const QueueDesc,
    iid: *const Guid,
    out: Out,
) -> HRESULT {
    // SAFETY: the title passes its description (null tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let name = text(desc.name);
    tracing::info!(
        source = desc.source_type,
        capacity = desc.capacity,
        priority = desc.priority,
        name,
        unknown = desc.unknown,
        iid = iid_text(iid),
        "dstorage: queue"
    );
    let Some(scheduler) = scheduler() else {
        return E_OUTOFMEMORY;
    };
    let mut lanes = scheduler.lock();
    let id = lanes.next_id;
    lanes.next_id += 1;
    let lane = Lane::new(desc.priority, desc.capacity);
    lanes.lanes.insert(id, lane);
    drop(lanes);
    put(
        out,
        Instance::create(Object::new("dstorage queue", &QUEUE_VTABLE), Queue { id }),
    )
}

/// The title asks for 32 MiB and stops if this fails.
extern "win64" fn set_staging_buffer_size(_: Factory, size: u32) -> HRESULT {
    let floor = 0 << 20;
    tracing::info!(size, floor, "dstorage: staging buffer size");
    if let Some(scheduler) = scheduler() {
        scheduler.lock().staging = u64::from(size).max(floor);
    }
    S_OK
}

fn text(name: *const c_char) -> String {
    if name.is_null() {
        return String::new();
    }
    // SAFETY: a NUL-terminated name from the title.
    unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .into_owned()
}

static FACTORY_VTABLE: Methods<16> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),            // 0x18 (2020: queue creation)
    open_file as *const (),               // 0x20
    create_status_array as *const (),     // 0x28
    missing::<6> as *const (),            // 0x30 (2020: CPU affinity)
    missing::<7> as *const (),            // 0x38 (2020: debug flags)
    set_staging_buffer_size as *const (), // 0x40
    missing::<9> as *const (),
    create_queue as *const (), // 0x50
    missing::<11> as *const (),
    missing::<12> as *const (),
    missing::<13> as *const (),
    missing::<14> as *const (),
    missing::<15> as *const (),
]);

static ON_FILE_FAULT: OnceLock<fn(&str, FileFault)> = OnceLock::new();
static ON_FILE_NOTE: OnceLock<fn(String)> = OnceLock::new();
const NOTES: u32 = 16;

pub fn on_file_fault(tell: fn(&str, FileFault)) {
    let _ = ON_FILE_FAULT.set(tell);
}

pub fn on_file_note(tell: fn(String)) {
    let _ = ON_FILE_NOTE.set(tell);
}

fn noted(note: String) -> String {
    if let Some(tell) = ON_FILE_NOTE.get() {
        tell(note.clone());
    }
    note
}

struct File {
    files: Files,
    raw_path: String,
    normalized_path: std::sync::OnceLock<String>,
    id: std::sync::OnceLock<Option<store::FileId>>,
    /// The watchers that claimed the file when it was opened; their `close` comes with the
    /// file's last reference, which a request holds until it has run.
    claims: Option<Arc<file_hooks::Claims>>,
    fault_told: AtomicBool,
    /// True when this file came from a mod's `file_overlay` layer rather than the title's own disk.
    shown: bool,
}

impl File {
    fn name(&self) -> &str {
        self.raw_path.rsplit(['\\', '/']).next().unwrap_or(&self.raw_path)
    }

    fn edited(&self) -> bool {
        self.claims.is_some() || HAS_MOD_OVERRIDES.load(Ordering::Acquire)
    }

    fn described(&self, what: &str) -> String {
        format!("{} {what} ({})", self.name(), disk::filesystem(&self.files))
    }

    fn note(&self, what: &str) {
        static NOTED: AtomicU32 = AtomicU32::new(0);
        let note = self.described(what);
        tracing::warn!("dstorage: {note}");
        if !self.shown && NOTED.fetch_add(1, Ordering::Relaxed) < NOTES {
            noted(note);
        }
    }

    fn tell(&self, fault: FileFault) {
        if let Some(tell) = ON_FILE_FAULT.get() {
            self.tell_with(fault, HAS_MOD_OVERRIDES.load(Ordering::Acquire), |name, fault| {
                tell(name, fault);
            });
        }
    }

    fn tell_with(&self, fault: FileFault, mod_overrides: bool, report: impl FnOnce(&str, FileFault)) {
        if self.shown || self.claims.is_some() || mod_overrides {
            return;
        }
        if !self.fault_told.swap(true, Ordering::Relaxed) {
            report(self.name(), fault);
        }
    }
}

static HAS_MOD_OVERRIDES: AtomicBool = AtomicBool::new(false);
static MOD_OVERRIDES: Mutex<Overrides> = Mutex::new(Overrides { last: 0, by_id: BTreeMap::new() });

struct Overrides {
    last: u64,
    by_id: BTreeMap<u64, Arc<ReadOverride>>,
}

struct ReadOverride {
    owner: Arc<Callbacks>,
    path_suffix: String,
    file_offset: u64,
    data: Box<[u8]>,
}

impl ReadOverride {
    fn end(&self) -> u64 {
        self.file_offset.saturating_add(self.data.len() as u64)
    }

    fn splice(&self, offset: u64, out: &mut [u8]) {
        let lo = offset.max(self.file_offset);
        let hi = self.end().min(offset + out.len() as u64);
        if lo < hi {
            let start = (lo - self.file_offset) as usize;
            out[(lo - offset) as usize..(hi - offset) as usize]
                .copy_from_slice(&self.data[start..start + (hi - lo) as usize]);
        }
    }
}

fn normalize_override_path(path: &str) -> String {
    path.replace('\\', "/").to_lowercase()
}

fn path_matches_suffix(normalized_path: &str, normalized_suffix: &str) -> bool {
    if normalized_suffix.is_empty() || !normalized_path.ends_with(normalized_suffix) {
        return false;
    }
    if normalized_suffix.starts_with('/') || normalized_path.len() == normalized_suffix.len() {
        return true;
    }
    matches!(
        normalized_path.as_bytes()[normalized_path.len() - normalized_suffix.len() - 1],
        b'/' | b':'
    )
}

pub fn register_mod_override(owner: Arc<Callbacks>, path_suffix: &str, file_offset: u64, data: &[u8]) -> u64 {
    if path_suffix.is_empty() || data.is_empty() {
        return 0;
    }
    let entry = Arc::new(ReadOverride {
        owner,
        path_suffix: normalize_override_path(path_suffix),
        file_offset,
        data: Box::from(data),
    });
    let mut reg = MOD_OVERRIDES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(handle) = reg.last.checked_add(1) else { return 0 };
    reg.last = handle;
    reg.by_id.insert(handle, entry);
    HAS_MOD_OVERRIDES.store(true, Ordering::Release);
    handle
}

pub fn unregister_mod_override(handle: u64) -> bool {
    let mut reg = MOD_OVERRIDES.lock().unwrap_or_else(|e| e.into_inner());
    let removed = reg.by_id.remove(&handle).is_some();
    HAS_MOD_OVERRIDES.store(!reg.by_id.is_empty(), Ordering::Release);
    removed
}

pub fn clear_mod_overrides() {
    let mut reg = MOD_OVERRIDES.lock().unwrap_or_else(|e| e.into_inner());
    reg.by_id.clear();
    HAS_MOD_OVERRIDES.store(false, Ordering::Release);
}

/// `FileExt::read_at` is `pread(2)`, which every worker runs at once on the one descriptor.
struct Files {
    first: Arc<std::fs::File>,
}

impl Files {
    fn new(first: std::fs::File) -> Files {
        Files {
            first: Arc::new(first),
        }
    }

    fn read_at(&self, out: &mut [u8], offset: u64) -> std::io::Result<usize> {
        let _reading = pengvin_probe::waiting(pengvin_probe::Wait::Io, 0, 0);
        self.first.read_at(out, offset)
    }

    fn drop_cached(&self, offset: u64, len: usize) {
        let (Ok(offset), Ok(len)) = (i64::try_from(offset), i64::try_from(len)) else {
            return;
        };
        let _dropping = pengvin_probe::tally!("streaming: a read's file cache is dropped");
        unsafe {
            libc::posix_fadvise(self.first.as_raw_fd(), offset, len, libc::POSIX_FADV_DONTNEED);
        }
    }
}

static FILE_VTABLE: Methods<8> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<File> as *const (),
    release::<File> as *const (),
    missing::<3> as *const (),
    missing::<4> as *const (),
    missing::<5> as *const (),
    missing::<6> as *const (),
    missing::<7> as *const (),
]);


struct StatusArray {
    entries: Box<[AtomicI32]>,
}

type Array = *mut Instance<StatusArray>;

extern "win64" fn status_result(this: Array, index: u32) -> HRESULT {
    // SAFETY: an array we created and the title still holds.
    let entries = &unsafe { &*this }.state.entries;
    entries
        .get(index as usize)
        .map_or(E_INVALIDARG, |e| e.load(Ordering::Acquire))
}

/// The title polls this (entry 0, a `Sleep(1)` loop) and never reads the result itself.
extern "win64" fn is_complete(this: Array, index: u32) -> bool {
    status_result(this, index) != E_PENDING
}

static STATUS_VTABLE: Methods<5> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<StatusArray> as *const (),
    release::<StatusArray> as *const (),
    is_complete as *const (),   // 0x18
    status_result as *const (), // 0x20
]);


struct Queue {
    id: u64,
}

impl Drop for Queue {
    fn drop(&mut self) {
        close_lane(self.id);
    }
}

type QueueRef = *const Instance<Queue>;

struct Scheduler {
    lanes: Mutex<Lanes>,
    work: Condvar,
    finished: Condvar,
}

/// Priority weights per class (low, normal, high, real-time): about 10x per level, counted against request sizes.
const COST: [u64; 3] = [100, 10, 1];
const STAGING: u64 = 32 << 20;

const WHILE_DRAWING: usize = 2;
const SIX_CORES: usize = 4;
const ON_FOOT: Patience = Patience { first: Duration::from_millis(300), step: Duration::from_millis(500) };
const DRIVING: Patience = Patience { first: Duration::from_millis(80), step: Duration::from_millis(40) };
const HELD_RECHECK: Duration = Duration::from_millis(4);

struct Patience {
    first: Duration,
    step: Duration,
}

impl Patience {
    fn at(moving: f32) -> Self {
        let between = |foot: Duration, driving: Duration| foot - (foot - driving).mul_f32(moving);
        Self { first: between(ON_FOOT.first, DRIVING.first), step: between(ON_FOOT.step, DRIVING.step) }
    }

    fn late(&self, waited: Duration) -> usize {
        waited.checked_sub(self.first).map_or(0, |over| 1 + (over.as_millis() / self.step.as_millis()) as usize)
    }
}

fn drawing() -> bool {
    pengvin_gpu::pacing::drawing() && !pengvin_game::mips::travelling()
}

fn simulating() -> Option<u64> {
    pengvin_gpu::pacing::simulation_frame().filter(|_| !pengvin_game::mips::travelling())
}

static HELD: AtomicBool = AtomicBool::new(false);

pub fn drawing_ended() {
    if HELD.load(Ordering::SeqCst)
        && HELD.swap(false, Ordering::SeqCst)
        && let Some(Some(scheduler)) = SCHEDULER.get()
    {
        scheduler.work.notify_all();
    }
}

struct Lanes {
    writes: Vec<(u64, std::ops::Range<usize>)>,
    parked: VecDeque<Job>,
    lanes: HashMap<u64, Lane>,
    next_id: u64,
    next_seq: u64,
    staged: u64,
    staging: u64,
    starved: bool,
    limit: DecodeLimit,
    deferred: Option<u64>,
    drawing: fn() -> bool,
    held: bool,
    /// Compressed requests running now, every lane together.
    inflating: usize,
    /// Weighted round robin: each class's virtual time (bytes × cost) and the lane clock of the last start.
    clock: [u64; 3],
    now: u64,
    lane_now: [u64; 3],
}

struct Lane {
    class: usize,
    capacity: usize,
    clock: u64,
    unsubmitted: Vec<Command>,
    reads: VecDeque<(u64, Read)>,
    statuses: VecDeque<(u64, Status)>,
    running: BTreeSet<u64>,
    parked: usize,
    limited_frame: Option<u64>,
    failures: BTreeMap<u64, HRESULT>,
    closed: bool,
    waiting: bool,
    /// Active gate blocking the front read, when it started, and completed blocked
    /// nanoseconds per gate (span, drawing, budget, staging) (instrumentation).
    gate: u8,
    gate_since: Instant,
    gate_total: [u64; 4],
}

// SAFETY: requests point into title memory and our own objects, which stay
// valid until the title has seen them complete; status arrays count their
// references atomically.
unsafe impl Send for Lane {}

struct ReadAhead {
    file: Arc<std::fs::File>,
    offset: i64,
    len: i64,
}

impl ReadAhead {
    fn for_read(read: &Read) -> Option<Self> {
        let file = read.file.as_ref()?;
        let request = &read.request;
        if request.source_size < PAGE as u32
            || request.options & (ZLIB | BCPACK) == 0
            || request.destination.is_null()
            || matches!(read.into, Destination::Refused)
        {
            return None;
        }
        let offset = i64::try_from(request.offset).ok()?;
        let len = i64::from(request.source_size).min((STAGING / WORKERS as u64) as i64);
        offset.checked_add(len)?;
        let files = &unsafe { &*file.file }.state.files;
        Some(Self {
            file: Arc::clone(&files.first),
            offset,
            len,
        })
    }

    fn issue(self) {
        unsafe {
            libc::posix_fadvise(
                self.file.as_raw_fd(),
                self.offset,
                self.len,
                libc::POSIX_FADV_WILLNEED,
            );
        }
    }
}

struct Job {
    pending: Option<Box<Pending>>,
    lane: u64,
    ahead: Option<ReadAhead>,
    seq: u64,
    read: Read,
    staging: u64,
}

// SAFETY: as for `Lane`.
unsafe impl Send for Job {}

#[derive(Clone, Copy)]
enum DecodeLimit {
    PerLane(usize),
    Shared(usize),
    Ramping,
    Moving,
}

impl DecodeLimit {
    fn current() -> Self {
        let manual = BUDGET.load(std::sync::atomic::Ordering::Relaxed);
        if manual != 0 {
            return Self::Shared(manual);
        }
        let (topology, placement) = pengvin_linux::cpu::host();
        match topology.cores_in(&placement.all()) {
            cores @ ..6 => Self::PerLane(cores.div_ceil(2).clamp(2, WORKERS)),
            6 => Self::Ramping,
            _ => Self::Moving,
        }
    }

    fn shared(self) -> bool {
        !matches!(self, Self::PerLane(_))
    }

    fn full(self, lane: &mut Lane, inflating: usize, frame: u64, late: usize, moving: f32) -> bool {
        match self {
            Self::PerLane(n) => {
                lane.running.len() - lane.parked >= n && *lane.limited_frame.get_or_insert(frame) == frame
            }
            Self::Shared(n) => inflating >= n,
            Self::Moving => {
                inflating >= WHILE_DRAWING + late + ((WORKERS - WHILE_DRAWING) as f32 * moving) as usize
            }
            Self::Ramping => {
                if blocks::decoded_active() {
                    return inflating >= WHILE_DRAWING + late + ((SIX_CORES - WHILE_DRAWING) as f32 * moving).round() as usize;
                }
                let Some(extra) = inflating.checked_sub(SIX_CORES) else {
                    return false;
                };
                frame.wrapping_sub(*lane.limited_frame.get_or_insert(frame)) <= extra as u64
            }
        }
    }
}

static SCHEDULER: OnceLock<Option<Scheduler>> = OnceLock::new();

pub(super) fn pages_changed() {
    if let Some(Some(scheduler)) = SCHEDULER.get()
        && !scheduler.lock().parked.is_empty()
    {
        scheduler.work.notify_all();
    }
}

fn scheduler() -> Option<&'static Scheduler> {
    static STARTED: std::sync::Once = std::sync::Once::new();
    let scheduler = SCHEDULER
        .get_or_init(|| {
            Some(Scheduler {
                lanes: Mutex::new(Lanes::new(STAGING, DecodeLimit::current(), drawing)),
                work: Condvar::new(),
                finished: Condvar::new(),
            })
        })
        .as_ref()?;
    STARTED.call_once(|| {
        let logical = std::thread::available_parallelism().map_or(4, |n| n.get());
        let workers = logical.min(WORKERS);
        let started = (0..workers)
            .filter(|&i| {
                pengvin_linux::thread::spawn(
                    pengvin_linux::thread::Class::Io,
                    &format!("dstorage {i}"),
                    0,
                    move || work(scheduler, i),
                )
                .is_ok()
            })
            .count();
        tracing::info!(workers = started, "dstorage: workers");
    });
    Some(scheduler)
}

impl Scheduler {
    fn lock(&self) -> MutexGuard<'_, Lanes> {
        self.lanes.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn wait_for_lane<'a>(
        &self,
        mut lanes: MutexGuard<'a, Lanes>,
        id: u64,
    ) -> MutexGuard<'a, Lanes> {
        if let Some(lane) = lanes.lanes.get_mut(&id) {
            lane.waiting = true;
            if lanes.limit.shared() || lanes.held {
                // Workers held back by the budget take the waited-on requests first.
                self.work.notify_all();
            }
        }
        self.finished.wait(lanes).unwrap_or_else(|e| e.into_inner())
    }

    fn submit(&self, lanes: &mut Lanes, id: u64) {
        match lanes.submit(id) {
            0 => {}
            1 => self.work.notify_one(),
            _ if lanes.inflating >= WHILE_DRAWING && lanes.hold_until_drawn() => self.work.notify_one(),
            _ => self.work.notify_all(),
        }
    }
}

static OPENED_FILES: Mutex<Vec<(usize, String)>> = Mutex::new(Vec::new());

static BUDGET: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// #2484's limit on the reads a burst unpacks while the title simulates, made `workers` and
/// counted across lanes for the whole burst (`dev.streaming_budget`): on a host with few cores an
/// aim's burst spreads over many queues and frames, and takes the cores the title's job workers
/// need in the frames after it (#1985). A queue the title waits on lifts it and goes first.
/// Set before the title's first queue.
pub fn set_budget(workers: usize) {
    BUDGET.store(workers, std::sync::atomic::Ordering::Relaxed);
}

/// Unpacks BCPack with fast-bcpack where it decodes (`dev.fast_bcpack`).
pub fn use_fast_bcpack(on: bool) {
    bcpack::use_fast(on);
}

// Keep worker 0 at default nice so real-time/high-priority requests and `wait_for_lane`
// always make forward progress under full CPU saturation, while burst workers yield to title threads.
const WORKER_NICE: i32 = 10;

fn trim_after(available: usize) -> Duration {
    if available <= blocks::RESERVE { blocks::REFRESH } else { Duration::from_secs(30) }
}

fn work(scheduler: &'static Scheduler, index: usize) {
    pengvin_gpu::topology::pin_background_worker();
    if index > 0 {
        pengvin_linux::thread::lower_current(WORKER_NICE);
    }
    let mut idle = None;
    let mut lanes = scheduler.lock();
    loop {
        let Some(mut job) = lanes.start(simulating()) else {
            let held = lanes.held;
            if held && !lanes.hold_until_drawn() {
                continue;
            }
            let now = Instant::now();
            let idle = idle.get_or_insert_with(|| buffers::Idle::new(now, &buffers::LARGE));
            if idle.check.is_some_and(|at| now >= at) {
                drop(lanes);
                let (_, available) = blocks::available();
                idle.trim(now, available, &buffers::LARGE);
                if available <= blocks::RESERVE {
                    blocks::trim_decoded(available);
                }
                lanes = scheduler.lock();
                continue;
            }
            let parked = lanes.parked.front().map(|job| job.pending.as_ref().unwrap().check);
            lanes = match parked.into_iter().chain(idle.check).chain(held.then(|| now + HELD_RECHECK)).min() {
                Some(at) => {
                    let wait = at.saturating_duration_since(now);
                    scheduler.work.wait_timeout(lanes, wait).unwrap_or_else(|e| e.into_inner()).0
                }
                None => scheduler.work.wait(lanes).unwrap_or_else(|e| e.into_inner()),
            };
            continue;
        };
        drop(lanes);
        idle = None;
        let asked = pengvin_probe::now();
        let reading = pengvin_probe::span!("streaming: a request");
        if let Some(ahead) = job.ahead.take() {
            ahead.issue();
        }
        let read = &mut job.read;
        let timed = read.file.as_ref().and_then(|file| file.reading).map(|reading| (reading, Instant::now()));
        let (lane, seq) = (job.lane, job.seq);
        let delivery = guarded_delivery(lane, seq, || match &mut job.pending {
            Some(pending) => pending.resume(&read.request),
            None => run(&read.request, &mut read.into),
        });
        reading.end();
        if job.pending.is_none() {
            if let Some(taken) = read.taken {
                streamed::stage_fold(streamed::STAGE_RUN, taken.elapsed().as_nanos() as u64);
            }
            if let Some((sample, ran)) = timed {
                rereads::done(&read.request, sample, ran.elapsed(), delivery.is_ok());
            }
            if pengvin_probe::attached() && delivery.is_ok() {
                record_read(&read.request, asked);
            }
        }
        let result = match delivery {
            Ok(Some(pending)) => {
                lanes = scheduler.lock();
                if job.pending.is_none() {
                    lanes.release_decoder(&job);
                    job.staging = pending.data.len().max(1) as u64;
                    lanes.staged += job.staging;
                    lanes.lanes.get_mut(&job.lane).unwrap().parked += 1;
                }
                job.pending = Some(pending);
                lanes.parked.push_back(job);
                if lanes.resume(simulating()) {
                    scheduler.work.notify_all();
                }
                continue;
            }
            other => other.map(drop),
        };
        landings::keep(read, result);
        drop(read.file.take());
        pengvin_gpu::splash::loaded(u64::from(read.request.destination_size));
        if let Destination::Buffer(hold) = &mut read.into {
            hold.stamp_run_end();
        }
        // Before the status entry is written: a title that sees the status finds the buffer's consumer told.
        if matches!(read.into, Destination::Buffer(_)) {
            streamed::landed(std::mem::replace(&mut read.into, Destination::Title), result.is_ok());
        }
        lanes = scheduler.lock();
        if lanes.finish(&job, result) {
            scheduler.finished.notify_all();
        }
        if lanes.resume(simulating()) {
            scheduler.work.notify_all();
        }
        if job.read.destination.is_some() || job.pending.is_some() {
            drop(lanes);
            drop(job);
            lanes = scheduler.lock();
        }
    }
}

/// Runs one request's read/decode/landing step, turning a Rust panic into `E_FAIL` so the worker
/// still reaches `Lanes::finish` (publishing the status, releasing staging and waking
/// `wait_for_lane`) instead of unwinding out of `work` and leaving the title's queue wait hung.
fn guarded_delivery(lane: u64, seq: u64, execute: impl FnOnce() -> Delivery) -> Delivery {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(execute)).unwrap_or_else(|panic| {
        let message = panic
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("<non-string panic>");
        tracing::error!(lane, seq, message, "dstorage: a worker panicked while reading or landing a request");
        Err(E_FAIL)
    })
}

fn record_read(request: &Request, asked: u64) {
    use pengvin_probe::facts::{Cause, Place};
    let what = request.source as u64;
    let (packed, whole) = (u64::from(request.source_size), u64::from(request.destination_size));
    let done = pengvin_probe::now();
    pengvin_probe::emit!(Move { cause: Cause::Read, what, bytes: packed, from: Place::Disk, to: Place::Ram, asked, done });
    if request.options & (ZLIB | BCPACK) != 0 {
        pengvin_probe::emit!(Move { cause: Cause::Decompress, what, bytes: whole, from: Place::Ram, to: Place::Ram, asked, done });
    }
}

impl Lanes {
    fn new(staging: u64, limit: DecodeLimit, drawing: fn() -> bool) -> Self {
        Self {
            parked: VecDeque::new(),
            writes: Vec::with_capacity(WORKERS),
            lanes: HashMap::new(),
            next_id: 0,
            next_seq: 0,
            staged: 0,
            staging,
            starved: false,
            limit,
            deferred: None,
            drawing,
            held: false,
            inflating: 0,
            clock: [0; 3],
            now: 0,
            lane_now: [0; 3],
        }
    }

    fn hold_until_drawn(&mut self) -> bool {
        self.held = (self.drawing)() && {
            HELD.store(true, Ordering::SeqCst);
            (self.drawing)()
        };
        self.held
    }

    // A worker finishing a request can normally take the next one itself.
    // When the simulation ends, let its sleeping peers join it again.
    fn resume(&mut self, frame: Option<u64>) -> bool {
        if std::mem::take(&mut self.starved) || (self.deferred.is_some() && self.deferred != frame) {
            self.deferred = None;
            return true;
        }
        false
    }

    fn start(&mut self, frame: Option<u64>) -> Option<Job> {
        if let Some(waiting) = self.parked.front()
            && let Some(pending) = waiting.pending.as_ref()
            && (pending.generation != xmem::page_generation() || Instant::now() >= pending.check)
        {
            return self.parked.pop_front();
        }
        let limit = self.limit;
        let across = limit.shared();
        let waited_on = across && self.lanes.values().any(|l| l.waiting);
        let inflating = self.inflating;
        let drawing = (self.drawing)();
        let moving = pengvin_game::mips::moving();
        let patience = Patience::at(moving);
        let now = Instant::now();
        self.held = false;
        let ((_, _, class, _, _, id), span) = self
            .lanes
            .iter_mut()
            .filter_map(|(&id, l)| {
                let (seq, read) = l.reads.front_mut()?;
                let seq = *seq;
                let span = read.write_span();
                let packed = read.request.options & (ZLIB | BCPACK) != 0;
                let late = patience.late(now.saturating_duration_since(read.asked));
                let blocked = if span.as_ref().is_some_and(|span| {
                    self.writes.iter().any(|(_, r)| r.start < span.end && span.start < r.end)
                }) {
                    self.starved = true;
                    Some(streamed::STAGE_GATE_SPAN)
                } else if drawing
                    && packed
                    && !l.waiting
                    && inflating >= WHILE_DRAWING + late
                {
                    pengvin_probe::tally!("streaming: a request waits while the title draws", 1);
                    self.held = true;
                    Some(streamed::STAGE_GATE_DRAWING)
                } else if let Some(frame) = frame
                    && !l.waiting
                    && !waited_on
                    && packed
                    && limit.full(l, inflating, frame, late, moving)
                {
                    self.deferred = Some(frame);
                    Some(streamed::STAGE_GATE_BUDGET)
                } else {
                    None
                };
                if let Some(gate) = blocked {
                    l.note_gate(gate, now);
                    return None;
                }
                l.note_gate(0, now);
                // Across lanes, a queue the title waits on goes first.
                Some(((across && !l.waiting, self.clock[l.class], l.class, l.clock, seq, id), span))
            })
            .min_by_key(|(order, _)| *order)?;
        let staging = staging_bytes(&self.lanes.get(&id)?.reads.front()?.1.request);
        if self.staged > 0 && self.staged + staging > self.staging {
            for lane in self.lanes.values_mut().filter(|l| !l.reads.is_empty()) {
                lane.note_gate(streamed::STAGE_GATE_STAGING, now);
            }
            self.starved = true;
            pengvin_probe::tally!("streaming: a request waits for staging room", staging);
            return None;
        }
        let lane = self.lanes.get_mut(&id)?;
        let (seq, mut read) = lane.reads.pop_front()?;
        let taken_at = Instant::now();
        read.taken = Some(taken_at);
        streamed::stage_fold(streamed::STAGE_QUEUE, taken_at.duration_since(read.submitted).as_nanos() as u64);
        let gate_totals = lane.gate_totals_at(taken_at);
        for (i, gate) in GATE_STAGES.iter().enumerate() {
            let ns = gate_totals[i].saturating_sub(read.gate_at_submit[i]);
            if ns > 0 {
                streamed::stage_fold(*gate, ns);
            }
        }
        let request = &read.request;
        if let Some(span) = span {
            self.writes.push((seq, span));
        }
        lane.running.insert(seq);
        if request.options & (ZLIB | BCPACK) != 0 {
            self.inflating += 1;
        }
        if lane.reads.is_empty() {
            lane.limited_frame = None;
        }
        self.staged += staging;
        let size = u64::from(request.destination_size.max(request.source_size)).max(1);
        self.now = self.clock[class];
        self.clock[class] += size * COST[class];
        self.lane_now[class] = lane.clock;
        lane.clock += size;
        let ahead = lane
            .reads
            .get(WORKERS - 1)
            .and_then(|(_, read)| ReadAhead::for_read(read));
        Some(Job {
            pending: None,
            lane: id,
            ahead,
            seq,
            read,
            staging,
        })
    }

    fn release_decoder(&mut self, job: &Job) {
        self.staged -= job.staging;
        if job.pending.is_none() && job.read.request.options & (ZLIB | BCPACK) != 0 {
            self.inflating -= 1;
        }
    }

    fn finish(&mut self, job: &Job, result: Result<(), HRESULT>) -> bool {
        self.release_decoder(job);
        if let Some(i) = self.writes.iter().position(|(seq, _)| *seq == job.seq) {
            self.writes.swap_remove(i);
        }
        let Some(lane) = self.lanes.get_mut(&job.lane) else {
            return false;
        };
        if job.pending.is_some() {
            lane.parked -= 1;
        }
        lane.running.remove(&job.seq);
        if let Err(hr) = result {
            lane.failures.insert(job.seq, hr);
        }
        lane.flush();
        std::mem::take(&mut lane.waiting)
    }

    fn submit(&mut self, id: u64) -> usize {
        let Some(class) = self.lanes.get(&id).map(|l| l.class) else {
            return 0;
        };
        // A class that had nothing waiting starts from now, not from the
        // credit it left behind.
        if !self
            .lanes
            .values()
            .any(|l| l.class == class && !l.reads.is_empty())
        {
            self.clock[class] = self.clock[class].max(self.now);
        }
        let Some(lane) = self.lanes.get_mut(&id) else {
            return 0;
        };
        let before = lane.reads.len();
        if before == 0 {
            lane.clock = lane.clock.max(self.lane_now[class]);
        }
        let now = Instant::now();
        let gate_at_submit = lane.gate_totals_at(now);
        for command in lane.unsubmitted.drain(..) {
            let seq = self.next_seq;
            self.next_seq += 1;
            match command {
                Command::Read(mut read) => {
                    read.submitted = now;
                    read.gate_at_submit = gate_at_submit;
                    lane.reads.push_back((seq, read))
                }
                Command::Status(status) => lane.statuses.push_back((seq, status)),
            }
        }
        lane.flush();
        lane.reads.len() - before
    }
}

impl Lane {
    fn new(priority: i8, capacity: u16) -> Lane {
        Lane {
            class: priority.clamp(-1, 1).wrapping_add(1) as usize,
            capacity: usize::from(capacity),
            clock: 0,
            unsubmitted: Vec::new(),
            reads: VecDeque::new(),
            statuses: VecDeque::new(),
            running: BTreeSet::new(),
            parked: 0,
            limited_frame: None,
            failures: BTreeMap::new(),
            closed: false,
            waiting: false,
            gate: 0,
            gate_since: Instant::now(),
            gate_total: [0; 4],
        }
    }

    fn gate_totals_at(&self, now: Instant) -> [u64; 4] {
        let mut totals = self.gate_total;
        if self.gate != 0 {
            let elapsed = now.saturating_duration_since(self.gate_since).as_nanos() as u64;
            totals[usize::from(self.gate - 1)] += elapsed;
        }
        totals
    }

    fn note_gate(&mut self, gate: u8, now: Instant) {
        if self.gate == gate {
            return;
        }
        if self.gate != 0 {
            let elapsed = now.saturating_duration_since(self.gate_since).as_nanos() as u64;
            self.gate_total[usize::from(self.gate - 1)] += elapsed;
        }
        self.gate = gate;
        self.gate_since = now;
    }

    fn entries(&self) -> usize {
        self.unsubmitted.len() + self.reads.len() + self.statuses.len() + self.running.len()
    }

    fn flush(&mut self) {
        while let Some(&(seq, _)) = self.statuses.front() {
            let waiting = self.reads.front().map(|r| r.0);
            if waiting
                .into_iter()
                .chain(self.running.first().copied())
                .any(|s| s < seq)
            {
                return;
            }
            let Some((_, status)) = self.statuses.pop_front() else {
                return;
            };
            let later = self.failures.split_off(&seq);
            let first = std::mem::replace(&mut self.failures, later)
                .into_values()
                .next();
            status
                .entry()
                .store(first.unwrap_or(S_OK), Ordering::Release);
        }
    }
}

const GATE_STAGES: [u8; 4] = [
    streamed::STAGE_GATE_SPAN,
    streamed::STAGE_GATE_DRAWING,
    streamed::STAGE_GATE_BUDGET,
    streamed::STAGE_GATE_STAGING,
];

/// Staging bytes a request holds while it runs: raw reads go straight to their destination and memory sources need none.
fn staging_bytes(request: &Request) -> u64 {
    let buffered = request.options & (ZLIB | BCPACK | PAGE_DESTINATION) != 0;
    if buffered && request.options & MEMORY_SOURCE == 0 {
        u64::from(request.source_size)
    } else {
        0
    }
}

/// Ends a queue: unstarted work is dropped and this waits for running reads (they write title memory).
fn close_lane(id: u64) {
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    let Some(lane) = lanes.lanes.get_mut(&id) else {
        return;
    };
    lane.closed = true;
    // Released after the lock: a file's or an array's last reference may go
    // with them.
    let dropped = (
        std::mem::take(&mut lane.unsubmitted),
        std::mem::take(&mut lane.reads),
        std::mem::take(&mut lane.statuses),
    );
    while lanes.lanes.get(&id).is_some_and(|l| !l.running.is_empty()) {
        lanes = scheduler.wait_for_lane(lanes, id);
    }
    lanes.lanes.remove(&id);
    let last = lanes.lanes.is_empty();
    scheduler.finished.notify_all();
    drop(lanes);
    if last {
        buffers::clear();
        blocks::clear();
        landings::clear();
    }
    drop(dropped);
}

/// A read request as the title builds it, 0x48 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
struct Request {
    options: u64,
    /// An address, or with `PAGE_DESTINATION` an array of 64 KiB page
    /// numbers.
    destination: *mut c_void,
    /// With `PAGE_DESTINATION`, the low 16 bits are where in the first page
    /// the destination starts.
    page_offset: u64,
    destination_size: u32,
    /// Our file object, or with `MEMORY_SOURCE` an address.
    source: *const c_void,
    offset: u64,
    source_size: u32,
    /// Compressed size between two decompression stages; unused here.
    intermediate_size: u32,
    /// Matched by cancellation; the title leaves it 0.
    tag: u64,
    name: *const c_char,
}

const ZLIB: u64 = 1;
/// Bits 1-4: decode BCPack data of this BC format number (0: none).
const BCPACK: u64 = 0xf << 1;
const PAGE_DESTINATION: u64 = 1 << 21;
const MEMORY_SOURCE: u64 = 1 << 22;
// Bits 5-20 select a further transform, bit 23 a source in physical pages;
// The title's packages need neither, so requests with them fail.

const PAGE: usize = 64 * 1024;

enum Command {
    Read(Read),
    Status(Status),
}

struct Read {
    request: Request,
    file: Option<FileRef>,
    into: Destination,
    /// A title-memory address lease; read buffers use `into` and page lists need a separate contract.
    destination: Option<destinations::Lease>,
    asked: Instant,
    /// When the read entered its lane's queue, its lane's gate totals then, and
    /// when a worker took it (instrumentation stamps).
    submitted: Instant,
    gate_at_submit: [u64; 4],
    taken: Option<Instant>,
}

impl Read {
    fn write_span(&self) -> Option<std::ops::Range<usize>> {
        let (start, len) = match &self.into {
            Destination::Buffer(hold) if !hold.is_empty() => (hold.at().addr(), hold.len()),
            Destination::Title if self.destination.is_some() => {
                (self.request.destination.addr(), self.request.destination_size as usize)
            }
            _ => return None,
        };
        Some(start..start + len)
    }
}

/// A reference on a request's file held until the request ends: the console's last release waits for outstanding I/O, so a title may release a file it just enqueued reads of.
struct FileRef {
    file: *mut Instance<File>,
    destination: usize,
    reading: Option<rereads::Reading>,
}

impl FileRef {
    /// None unless `execute` reads the source as our file object: other
    /// options name a source that is not one, and `execute` refuses them.
    fn of(request: &Request) -> Option<FileRef> {
        let reading = rereads::asked(request);
        if request.options & !(ZLIB | BCPACK | PAGE_DESTINATION) != 0 || request.source.is_null() {
            return None;
        }
        let file = request.source.cast::<Instance<File>>().cast_mut();
        add_ref_instance(file);
        Some(FileRef {
            reading,
            file,
            destination: request.destination as usize,
        })
    }
}

impl Drop for FileRef {
    fn drop(&mut self) {
        if release(self.file) != 0 {
            return;
        }
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            let files = OPENED_FILES.lock().unwrap_or_else(|e| e.into_inner());
            let path = files
                .iter()
                .rev()
                .find(|f| f.0 == self.file as usize)
                .map_or("?", |f| f.1.as_str());
            tracing::warn!(
                path,
                destination = format_args!("{:#x}", self.destination),
                "dstorage: the title released a file with a read of it outstanding; the console's last release waits for it, ours does not (first time only)"
            );
        });
    }
}

struct Status {
    array: Array,
    index: u32,
}

impl Drop for Status {
    fn drop(&mut self) {
        release(self.array);
    }
}

impl Status {
    fn entry(&self) -> &AtomicI32 {
        // SAFETY: we hold a reference; the index was checked when enqueued.
        &unsafe { &*self.array }.state.entries[self.index as usize]
    }

}

extern "win64" fn enqueue_request(this: QueueRef, request: *const Request) {
    // SAFETY: the title passes its request (null tolerated).
    let Some(&(mut request)) = (unsafe { request.as_ref() }) else {
        return;
    };
    // NV05: a destination in the pager's window B is written at its window-A twin (the CPU view of
    // the same pages), where its lease holds the hand-out.
    if request.options & PAGE_DESTINATION == 0
        && !request.destination.is_null()
        && let Some(at) = destinations::pager_cpu_view(
            request.destination as usize,
            request.destination_size as usize,
        )
    {
        request.destination = at as *mut c_void;
    }
    let file = FileRef::of(&request);
    let mut into = destination_of(&request);
    let destination = match destination_lease(&request, &into) {
        Ok(lease) => lease,
        Err(()) => {
            into = Destination::Refused;
            None
        }
    };
    let asked = Instant::now();
    queue(
        this,
        Command::Read(Read {
            request,
            file,
            into,
            destination,
            asked,
            submitted: asked,
            gate_at_submit: [0; 4],
            taken: None,
        }),
    );
}

fn destination_lease(
    request: &Request,
    into: &Destination,
) -> Result<Option<destinations::Lease>, ()> {
    if request.options & PAGE_DESTINATION != 0
        || request.destination.is_null()
        || !matches!(into, Destination::Title)
    {
        return Ok(None);
    }
    destinations::Lease::address(
        request.destination as usize,
        request.destination_size as usize,
    )
}

/// Where a request's destination lies: page destinations are title memory, without asking.
fn destination_of(request: &Request) -> Destination {
    if request.options & PAGE_DESTINATION != 0 || request.destination.is_null() {
        return Destination::Title;
    }
    streamed::destination(
        request.destination as usize,
        request.destination_size as usize,
    )
}

extern "win64" fn enqueue_status(this: QueueRef, array: Array, index: u32) {
    // SAFETY: the title passes an array we created (null tolerated).
    let Some(entries) = (unsafe { array.as_ref() }).map(|a| &a.state.entries) else {
        return;
    };
    let Some(entry) = entries.get(index as usize) else {
        tracing::warn!(index, "dstorage: status entry out of range");
        return;
    };
    entry.store(E_PENDING, Ordering::Release);
    add_ref_instance(array);
    queue(
        this,
        Command::Status(Status {
            array,
            index,
        }),
    );
}

fn queue(this: QueueRef, command: Command) {
    // SAFETY: a queue we created and the title still holds.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    loop {
        let Some(lane) = lanes.lanes.get(&id).filter(|l| !l.closed) else {
            return;
        };
        // One slot stays free, as the console's count of empty slots says.
        if lane.entries() + 1 < lane.capacity.max(2) {
            break;
        }
        if !lane.unsubmitted.is_empty() && lane.reads.is_empty() && lane.running.is_empty() {
            tracing::warn!(
                queue = id,
                commands = lane.unsubmitted.len(),
                "dstorage: a queue full of commands that are not submitted submits itself"
            );
            scheduler.submit(&mut lanes, id);
            continue;
        }
        lanes = scheduler.wait_for_lane(lanes, id);
    }
    let Some(lane) = lanes.lanes.get_mut(&id) else {
        return;
    };
    lane.unsubmitted.push(command);
}

/// The title's submit, where its page lists become valid: the pages are mapped just before, also those under addresses without a list.
extern "win64" fn submit(this: QueueRef) {
    let _called = pengvin_probe::span!("the title's DirectStorage Submit");
    // SAFETY: as above.
    let id = unsafe { &*this }.state.id;
    let Some(scheduler) = scheduler() else {
        return;
    };
    let mut lanes = scheduler.lock();
    tracing::debug!(
        commands = lanes.lanes.get(&id).map_or(0, |l| l.unsubmitted.len()),
        "dstorage: submit"
    );
    scheduler.submit(&mut lanes, id);
}

/// Ends the queue whatever its reference count: unstarted work never completes. The title calls this, not `Release`.
extern "win64" fn close(this: QueueRef) {
    // SAFETY: as above.
    close_lane(unsafe { &*this }.state.id);
}

fn run(request: &Request, into: &mut Destination) -> Delivery {
    match into {
        Destination::Title => execute_into(request, Target::Title),
        Destination::Buffer(held) => {
            let (at, room) = (held.at(), held.len());
            // SAFETY: the request's hold keeps `room` bytes at `at` writable, and written by nothing
            // else, until it has landed or is dropped.
            let out = unsafe { std::slice::from_raw_parts_mut(at, room) };
            execute_into(request, Target::Buffer(out))
        }
        Destination::Refused => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    at = format_args!("{:#x}", request.destination as usize),
                    len = request.destination_size,
                    "dstorage: a request's destination is ours but no memory to write; it fails (said once)"
                );
            });
            Err(E_INVALIDARG)
        }
    }
}

enum Target<'a> {
    Title,
    Buffer(&'a mut [u8]),
}

impl Target<'_> {
    fn again(&mut self) -> Target<'_> {
        match self {
            Target::Title => Target::Title,
            Target::Buffer(out) => Target::Buffer(out),
        }
    }
}

#[derive(Default)]
struct Attempt<'a> {
    disk: Option<&'a [u8]>,
    fault: Cell<Option<FileFault>>,
}

fn execute_into(request: &Request, mut target: Target<'_>) -> Delivery {
    let first = Attempt::default();
    let delivery = attempt(request, target.again(), &first);
    let Some(fault) = first.fault.get() else {
        return delivery;
    };
    let file = &unsafe { &*request.source.cast::<Instance<File>>() }.state;
    if file.edited() {
        return delivery;
    }
    let again = match disk::Again::read(&file.files, request.offset, request.source_size as usize) {
        Ok(again) => again,
        Err(error) => {
            file.note(&format!("{:#x}+{:#x}: {error}", request.offset, request.source_size));
            let ended = error.kind() == std::io::ErrorKind::UnexpectedEof;
            file.tell(if ended { fault } else { FileFault::Unreadable });
            return delivery;
        }
    };
    let second = Attempt { disk: Some(&again.bytes), ..Attempt::default() };
    let delivery = attempt(request, target, &second);
    file.note(&again.note(request.offset, fault, second.fault.get()));
    if let Some(fault) = second.fault.get() {
        file.tell(fault);
    }
    delivery
}

fn attempt(request: &Request, mut target: Target<'_>, attempt: &Attempt<'_>) -> Delivery {
    let options = request.options;
    let fail = |hr: HRESULT, why: &str| {
        tracing::warn!(
            options = format_args!("{options:#x}"),
            offset = request.offset,
            source_size = request.source_size,
            destination_size = request.destination_size,
            intermediate_size = request.intermediate_size,
            tag = request.tag,
            name = text(request.name),
            hr = format_args!("{:#010x}", hr as u32),
            "dstorage: request failed: {why}"
        );
        let damaged = hr == END_OF_FILE || hr == INVALID_DATA && options & (ZLIB | BCPACK) != 0;
        if damaged && options & MEMORY_SOURCE == 0 && !request.source.is_null() {
            attempt.fault.set(Some(FileFault::Damaged));
        }
        hr
    };
    if options & !(ZLIB | BCPACK | PAGE_DESTINATION | MEMORY_SOURCE) != 0 {
        return Err(fail(E_NOTIMPL, "unsupported options"));
    }
    if request.source.is_null() || request.destination.is_null() {
        return Err(fail(E_INVALIDARG, "no source or destination"));
    }
    let bc = ((options & BCPACK) >> 1) as u8;
    let size = request.destination_size as usize;
    if options & (ZLIB | BCPACK) == 0 {
        if request.source_size > request.destination_size {
            return Err(fail(E_INVALIDARG, "source larger than destination"));
        }
        let size = request.source_size as usize;
        let Some(claimed) = Claimed::of(request, &target) else {
            let read = match target {
                // A list of pages may change during the read, so its bytes are kept apart until they land.
                Target::Title if options & (PAGE_DESTINATION | MEMORY_SOURCE) == 0 => read_in_place(request, size, attempt).map(|()| None),
                target => into_target(request, target, size, None, |out| read_into(request, out, attempt).map(|()| size)),
            };
            return read.map_err(|hr| fail(hr, "copying"));
        };
        // The watchers get the whole destination: they may fill what lies past the file's bytes.
        let whole = request.destination_size as usize;
        let mut refused = false;
        return into_target(request, target, whole, None, |out| {
            let filled = claimed.produce(out, size, |part| read_short(request, part, attempt))?;
            // A file that ends early fails as it does unclaimed, unless the watchers serve the rest:
            // under any plan that asked the file for all of the source.
            let all_asked = match claimed.plan {
                Plan::AsUsual => true,
                Plan::Prefix(n) => n >= size,
                Plan::Skip => false,
            };
            let short = if all_asked && filled < size {
                END_OF_FILE
            } else {
                INVALID_DATA
            };
            let served = claimed.after(out, filled, size, short);
            refused = served.is_err();
            served
        })
        .map_err(|hr| {
            let why = match (refused, hr) {
                (true, END_OF_FILE) => "the file ended before the source size",
                (true, _) => WATCHERS_FAILED,
                (false, _) => "copying",
            };
            fail(hr, why)
        });
    }
    let tables = if bc != 0 {
        Some(bcpack_tables()?)
    } else {
        None
    };
    let claimed = Claimed::of(request, &target);
    // What the watchers fill alone is not read, nor decoded.
    let skip = claimed.as_ref().is_some_and(|c| c.plan == Plan::Skip);
    let memory = options & MEMORY_SOURCE != 0;
    let decode = |source: &[u8], out: &mut [u8]| -> Result<usize, HRESULT> {
        // The bytes the decoder wrote: a zlib stream may end short of `out`.
        let decode = |out: &mut [u8]| -> Result<usize, HRESULT> {
            let Some(tables) = tables else {
                return inflate(source, out).map_err(|hr| fail(hr, "zlib"));
            };
            let decode = |out: &mut [u8]| {
                let _decoding = pengvin_probe::tally!("streaming: BCPack decodes");
                bcpack::decode(bc, source, out, tables)
                    .map_err(|e| fail(INVALID_DATA, &e.to_string()))
            };
            blocks::decode(bc, !memory, source, out, decode)?;
            Ok(out.len())
        };
        let Some(claimed) = &claimed else {
            if decode(out)? < out.len() {
                return Err(fail(
                    INVALID_DATA,
                    "zlib: the stream ended before the destination was full",
                ));
            }
            return Ok(out.len());
        };
        // After the decoder (and the block cache) are done: what the cache keeps is
        // unedited.
        let filled = claimed.produce(out, out.len(), decode)?;
        claimed
            .after(out, filled, out.len(), INVALID_DATA)
            .map_err(|hr| fail(hr, WATCHERS_FAILED))
    };
    let file_identity = if claimed.is_none() {
        file_id(request)
    } else {
        None
    };
    let ram_key = file_identity
        .filter(|_| blocks::decoded_eligible(size))
        .map(|id| {
            let decoding = options & (ZLIB | BCPACK);
            let intermediate = if decoding & ZLIB != 0 {
                request.intermediate_size
            } else {
                0
            };
            blocks::DecodedKey::new(
                id.identity(),
                request.offset,
                request.source_size,
                intermediate,
                request.destination_size,
                decoding as u32,
            )
        });
    if let Some(key) = ram_key.filter(|&key| blocks::holds_decoded(key)) {
        let hit = match &mut target {
            Target::Title => buffers::landing(size, |staged| {
                if blocks::get_decoded_into(key, staged) {
                    Some(land_slice(request, staged))
                } else {
                    None
                }
            }),
            Target::Buffer(out) => {
                let dst = out.get_mut(..size).ok_or(E_INVALIDARG)?;
                if blocks::get_decoded_into(key, dst) {
                    out[size..].fill(0);
                    Some(Ok(None))
                } else {
                    None
                }
            }
        };
        if let Some(delivery) = hit {
            pengvin_probe::tally!("streaming: decoded RAM cache hit", size as u64);
            let pending = delivery?;
            tracing::trace!(
                options = format_args!("{options:#x}"),
                offset = request.offset,
                size,
                "dstorage: request done (ram cache)"
            );
            return Ok(pending);
        }
    }
    let wanted = if claimed.is_none() {
        store::wanted(request, || file_identity)
    } else {
        None
    };
    let pending = if let Some(wanted) = wanted {
        into_target(request, target, size, None, |out| {
            if !wanted.get_into(out) {
                with_payload(request, bc, skip, attempt, &fail, |source| decode(source, out))?;
                wanted.keep(out);
            }
            if let Some(key) = ram_key {
                blocks::put_decoded(key, out);
            }
            Ok(out.len())
        })?
    } else {
        with_payload(request, bc, skip, attempt, &fail, |source| {
            let zlib = (options == ZLIB && claimed.is_none()).then_some(source);
            into_target(request, target, size, zlib, |out| {
                let n = decode(source, out)?;
                if let Some(key) = ram_key
                    && n == size
                {
                    blocks::put_decoded(key, &out[..n]);
                }
                Ok(n)
            })
        })?
    };
    tracing::trace!(
        options = format_args!("{options:#x}"),
        offset = request.offset,
        size,
        "dstorage: request done"
    );
    Ok(pending)
}

fn file_id(request: &Request) -> Option<&store::FileId> {
    if request.options & MEMORY_SOURCE != 0 || request.source.is_null() || HAS_MOD_OVERRIDES.load(Ordering::Acquire) {
        return None;
    }
    // SAFETY: a file object we created; the request holds a reference, and the object lives
    // until the title releases it, after its requests complete.
    let file: &File = unsafe { &(*request.source.cast::<Instance<File>>()).state };
    file.id.get_or_init(|| store::FileId::of(&file.raw_path, &file.files.first, file.shown)).as_ref()
}

fn with_payload<T>(
    request: &Request,
    bc: u8,
    skip: bool,
    attempt: &Attempt<'_>,
    fail: &impl Fn(HRESULT, &str) -> HRESULT,
    apply: impl FnOnce(&[u8]) -> Result<T, HRESULT>,
) -> Result<T, HRESULT> {
    let options = request.options;
    let memory = options & MEMORY_SOURCE != 0;
    let read_len = if memory || skip {
        0
    } else {
        request.source_size as usize
    };
    buffers::with(&buffers::SOURCE, read_len, |read| {
        let source = if skip {
            &[][..]
        } else {
            read_source(request, read, attempt).map_err(|hr| fail(hr, "reading the source"))?
        };
        // The console's order: zlib first, then BCPack.
        let packed_len = if bc != 0 && options & ZLIB != 0 && !skip {
            request.intermediate_size as usize
        } else {
            0
        };
        buffers::with(&buffers::PACKED, packed_len, |packed| {
            let source = if packed_len != 0 {
                let n = inflate(source, packed).map_err(|hr| fail(hr, "zlib"))?;
                &packed[..n]
            } else {
                source
            };
            apply(source)
        })
    })
}

const WATCHERS_FAILED: &str = "a watcher of the file failed the read";

/// A request of a file mods claimed, with its watchers' plan, asked before any byte is read.
/// Requests of other files, and of memory, have none and run as if watchers did not exist.
struct Claimed<'a> {
    claims: &'a file_hooks::Claims,
    request: &'a Request,
    destination: u64,
    name: String,
    plan: Plan,
    cookies: Vec<u64>,
}

impl<'a> Claimed<'a> {
    /// None unless `request`'s file is claimed; else asks its watchers for their plan.
    fn of(request: &'a Request, target: &Target<'_>) -> Option<Self> {
        if request.options & MEMORY_SOURCE != 0 {
            return None;
        }
        // SAFETY: not a memory source, so a file object we created; the request holds a reference.
        let file = &unsafe { &*request.source.cast::<Instance<File>>() }.state;
        let claims = file.claims.as_deref()?;
        let destination = match target {
            Target::Title if request.options & PAGE_DESTINATION == 0 => request.destination as u64,
            _ => 0,
        };
        let mut claimed = Claimed {
            claims,
            request,
            destination,
            name: text(request.name),
            plan: Plan::AsUsual,
            cookies: Vec::new(),
        };
        (claimed.plan, claimed.cookies) = claims.before(&claimed.read());
        Some(claimed)
    }

    fn read(&self) -> file_hooks::Read<'_> {
        let options = self.request.options;
        let bc = ((options & BCPACK) >> 1) as u32;
        let bcpack = if bc != 0 { 2 | bc << 8 } else { 0 };
        file_hooks::Read {
            kind: file_hooks::ReadKind::DirectStorage,
            compression: (options & ZLIB) as u32 | bcpack,
            offset: self.request.offset,
            source_size: u64::from(self.request.source_size),
            destination_size: u64::from(self.request.destination_size),
            destination: self.destination,
            name: &self.name,
        }
    }

    /// Has `produce` write what the plan leaves to the file or the decoder at the front of
    /// `out` (at most `usual` bytes, what it writes with no watcher), and zeroes the rest
    /// (staging buffers hold an earlier request's bytes). Returns how many bytes it wrote.
    fn produce(
        &self,
        out: &mut [u8],
        usual: usize,
        produce: impl FnOnce(&mut [u8]) -> Result<usize, HRESULT>,
    ) -> Result<usize, HRESULT> {
        let filled = match self.plan {
            Plan::AsUsual => produce(&mut out[..usual])?,
            Plan::Prefix(n) => produce(&mut out[..n.min(usual)])?,
            Plan::Skip => 0,
        };
        out[filled..].fill(0);
        Ok(filled)
    }

    /// Hands the destination to the watchers to edit. The request succeeds only if they serve
    /// at least `least` bytes of it (all of a decoded one, the file's bytes of a plain one);
    /// what they serve lands. Fewer than `least` fails with `short`; a watcher's refusal, with
    /// `INVALID_DATA`.
    fn after(
        &self,
        out: &mut [u8],
        filled: usize,
        least: usize,
        short: HRESULT,
    ) -> Result<usize, HRESULT> {
        match self.claims.after(&self.read(), out, filled, &self.cookies) {
            Some(n) if (least..=out.len()).contains(&n) => Ok(n),
            Some(n) if n < least => Err(short),
            _ => Err(INVALID_DATA),
        }
    }
}

/// Inflates a zlib stream into `out`, returning the bytes written. A stream ending short of `out` returns what it wrote, and an unclaimed request fails it.
fn inflate(source: &[u8], out: &mut [u8]) -> Result<usize, HRESULT> {
    thread_local! {
        static DECOMPRESSOR: std::cell::RefCell<libdeflater::Decompressor> =
            std::cell::RefCell::new(libdeflater::Decompressor::new());
    }
    let _inflating = pengvin_probe::tally!("streaming: zlib inflates");
    DECOMPRESSOR.with_borrow_mut(|d| {
        d.zlib_decompress(source, out).map_err(|e| {
            tracing::debug!(?e, "dstorage: zlib stream");
            INVALID_DATA
        })
    })
}

/// The BCPack constant tables, parsed once. If they do not parse every BCPack request fails (one warning, then debug).
fn bcpack_tables() -> Result<&'static Tables, HRESULT> {
    static TABLES: OnceLock<Result<Tables, String>> = OnceLock::new();
    static WARNED: AtomicBool = AtomicBool::new(false);
    match TABLES.get_or_init(load_bcpack_tables) {
        Ok(tables) => Ok(tables),
        Err(why) if !WARNED.swap(true, Ordering::Relaxed) => {
            tracing::warn!("dstorage: BCPack requests fail: {why} (more at debug)");
            Err(E_NOTIMPL)
        }
        Err(_) => {
            tracing::debug!("dstorage: BCPack request failed: no tables");
            Err(E_NOTIMPL)
        }
    }
}

fn load_bcpack_tables() -> Result<Tables, String> {
    Tables::builtin().map_err(|e| format!("the built-in BCPack tables: {e}"))
}

fn read_source<'a>(request: &Request, read: &'a mut [u8], attempt: &Attempt<'_>) -> Result<&'a [u8], HRESULT> {
    let size = request.source_size as usize;
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `size` bytes until completion.
        return Ok(unsafe { std::slice::from_raw_parts(request.source.cast(), size) });
    }
    read_into(request, read, attempt)?;
    Ok(read)
}

/// Each worker's buffers are kept from one request to the next and not zeroed again: bytes past what a request writes are an earlier request's, and nothing lands them.
mod buffers {
    use std::cell::RefCell;
    use std::thread::LocalKey;
    use std::time::Instant;

    use super::{blocks, trim_after};

    pub(super) const CAP: usize = 4 << 20;
    pub(super) const MAX_REUSED: usize = 3 * CAP;

    struct Large {
        bytes: Vec<u8>,
        zlib: Option<(usize, usize)>,
    }

    const SLOTS: usize = 3;

    pub(super) struct Pool {
        idle: Vec<Large>,
        active: usize,
        last_return: Option<Instant>,
    }

    pub(super) static LARGE: std::sync::Mutex<Pool> = std::sync::Mutex::new(Pool {
        idle: Vec::new(),
        active: 0,
        last_return: None,
    });

    pub(super) struct Idle {
        since: Instant,
        pub(super) check: Option<Instant>,
    }

    impl Idle {
        pub(super) fn new(now: Instant, large: &std::sync::Mutex<Pool>) -> Self {
            // The scheduler is locked here. Recheck a busy pool on the next idle tick.
            let kept = SCRATCH.iter().any(|buffer| buffer.with_borrow(|buf| buf.capacity() != 0))
                || !large.try_lock().is_ok_and(|pool| pool.idle.is_empty());
            Self { since: now, check: kept.then_some(now + blocks::REFRESH) }
        }

        pub(super) fn trim(&mut self, now: Instant, available: usize, large: &std::sync::Mutex<Pool>) {
            let age = trim_after(available);
            if now.duration_since(self.since) < age {
                self.check = Some(now + blocks::REFRESH);
                return;
            }
            for buffer in SCRATCH {
                buffer.take();
            }
            // A different worker may still be streaming through the shared pool.
            let mut pool = large.lock().unwrap_or_else(|e| e.into_inner());
            let expired = pool.active == 0 && pool.last_return.is_some_and(|at| now.duration_since(at) >= age);
            let retired = expired.then(|| std::mem::take(&mut pool.idle));
            self.check = (!pool.idle.is_empty()).then_some(now + blocks::REFRESH);
            drop(pool);
            drop(retired);
        }
    }

    pub(super) fn clear() {
        let retired = std::mem::take(&mut LARGE.lock().unwrap_or_else(|e| e.into_inner()).idle);
        drop(retired);
    }

    pub(super) fn shared<T, E>(
        len: usize,
        zlib: Option<&[u8]>,
        land: impl FnOnce(&mut [u8], bool) -> Result<T, E>,
    ) -> Result<T, E> {
        let zlib = zlib.filter(|src| src.len() <= MAX_REUSED - len);
        let key = zlib.map(|src| (len, src.len()));
        let spare = {
            let mut pool = LARGE.lock().unwrap_or_else(|e| e.into_inner());
            let full = pool.active + pool.idle.len() >= SLOTS;
            let index = pool
                .idle
                .iter()
                .position(|b| b.zlib == key)
                .or_else(|| pool.idle.iter().position(|b| b.zlib.is_none()))
                .or_else(|| ((full || key.is_none()) && !pool.idle.is_empty()).then_some(0));
            pool.active += 1;
            index.map(|i| pool.idle.remove(i))
        };
        let mut buf = spare.unwrap_or_else(|| Large {
            bytes: super::zeroed_staging(MAX_REUSED),
            zlib: None,
        });
        let (data, packed) = buf.bytes.split_at_mut(len);
        let hit = zlib.is_some_and(|src| buf.zlib == key && packed.starts_with(src));
        let result = land(data, hit);
        buf.zlib = None;
        if let Some(src) = zlib
            && result.is_ok()
        {
            if !hit {
                packed[..src.len()].copy_from_slice(src);
            }
            buf.zlib = key;
        }
        let mut pool = LARGE.lock().unwrap_or_else(|e| e.into_inner());
        pool.active -= 1;
        if pool.idle.len() < SLOTS {
            pool.idle.push(buf);
            pool.last_return = Some(Instant::now());
        }
        result
    }

    pub(super) fn landing<R>(len: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
        if len > CAP && len <= MAX_REUSED {
            let landed: Result<R, std::convert::Infallible> = shared(len, None, |data, _| Ok(f(data)));
            let Ok(landed) = landed;
            return landed;
        }
        with(&STAGING, len, f)
    }

    thread_local! {
        pub(super) static SOURCE: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
        pub(super) static PACKED: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
        pub(super) static STAGING: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }
    const SCRATCH: [&LocalKey<RefCell<Vec<u8>>>; 3] = [&SOURCE, &PACKED, &STAGING];

    pub(super) fn with<R>(
        kept: &'static LocalKey<RefCell<Vec<u8>>>,
        len: usize,
        f: impl FnOnce(&mut [u8]) -> R,
    ) -> R {
        if len > CAP {
            return f(&mut super::zeroed_staging(len));
        }
        kept.with_borrow_mut(|buf| {
            if buf.len() < len {
                *buf = super::zeroed_staging(len);
            }
            f(&mut buf[..len])
        })
    }
}

fn zeroed_staging(len: usize) -> Vec<u8> {
    let _zeroing = pengvin_probe::tally!("streaming: a staging buffer is zeroed");
    vec![0; len]
}

fn read_into(request: &Request, out: &mut [u8], attempt: &Attempt<'_>) -> Result<(), HRESULT> {
    read_from(request, out, false, attempt).map(drop)
}

/// [`read_into`] for a claimed file: a file ending first is not an error; returns how many
/// bytes were read (overrides spliced into them).
fn read_short(request: &Request, out: &mut [u8], attempt: &Attempt<'_>) -> Result<usize, HRESULT> {
    read_from(request, out, true, attempt)
}

fn read_from(request: &Request, out: &mut [u8], short: bool, attempt: &Attempt<'_>) -> Result<usize, HRESULT> {
    if request.source.is_null() {
        return Err(E_INVALIDARG);
    }
    if request.options & MEMORY_SOURCE != 0 {
        // SAFETY: the title's source holds `out.len()` bytes until completion.
        out.copy_from_slice(unsafe {
            std::slice::from_raw_parts(request.source.cast(), out.len())
        });
        return Ok(out.len());
    }
    if let Some(disk) = attempt.disk {
        out.copy_from_slice(disk.get(..out.len()).ok_or(END_OF_FILE)?);
        return Ok(out.len());
    }
    let Some(req_end) = request.offset.checked_add(out.len() as u64) else {
        return Err(END_OF_FILE);
    };
    // SAFETY: a file object we created; the request holds a reference.
    let file = &unsafe { &*request.source.cast::<Instance<File>>() }.state;
    let overrides = if HAS_MOD_OVERRIDES.load(Ordering::Acquire) {
        let normalized = file
            .normalized_path
            .get_or_init(|| normalize_override_path(&file.raw_path));
        MOD_OVERRIDES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .by_id
            .values()
            .filter(|ov| {
                ov.file_offset < req_end && request.offset < ov.end()
                    && path_matches_suffix(normalized, &ov.path_suffix) && ov.owner.active()
            })
            .cloned()
            .collect()
    } else {
        Vec::new()
    };
    if let Some(last) = overrides.last()
        && last.file_offset <= request.offset
        && last.end() >= req_end
    {
        last.splice(request.offset, out);
        return Ok(out.len());
    }
    let files = &file.files;
    let _reading = pengvin_probe::tally!("streaming: a file is read");
    let mut done = 0;
    loop {
        if done == out.len() {
            break;
        }
        match files.read_at(&mut out[done..], request.offset + done as u64) {
            Ok(0) if short => break,
            Ok(0) => return Err(END_OF_FILE),
            Ok(n) => done += n,
            Err(error) => {
                tracing::warn!(
                    %error,
                    offset = request.offset,
                    size = out.len(),
                    done,
                    "dstorage: a read of the file failed"
                );
                attempt.fault.set(Some(FileFault::Unreadable));
                return Err(from_win32(&error));
            }
        }
    }
    if done >= PAGE && !blocks::room_for_file_cache() {
        files.drop_cached(request.offset, done);
    }
    for ov in &overrides {
        ov.splice(request.offset, &mut out[..done]);
    }
    Ok(done)
}

fn land_slice(request: &Request, data: &[u8]) -> Delivery {
    if request.options & PAGE_DESTINATION != 0 {
        return Pending::deliver(request, Cow::Borrowed(data), Vec::new(), None);
    }
    let at = request.destination as usize;
    let landed = {
        let _landing = pengvin_probe::tally!("streaming: a request lands");
        pengvin_gpu::texture_write(at as u64, data)
    };
    if !landed {
        return Err(unmapped(at, data.len()));
    }
    destinations::landed(at, data.len());
    Ok(None)
}

fn into_target(
    request: &Request,
    target: Target<'_>,
    len: usize,
    zlib: Option<&[u8]>,
    mut fill: impl FnMut(&mut [u8]) -> Result<usize, HRESULT>,
) -> Delivery {
    match target {
        Target::Title => into_destination(request, len, zlib, fill),
        Target::Buffer(out) => {
            let n = fill(out.get_mut(..len).ok_or(E_INVALIDARG)?)?;
            if n > len {
                return Err(E_INVALIDARG);
            }
            out[n..].fill(0);
            Ok(None)
        }
    }
}

/// Reads a file's bytes straight into their destination: there is nothing to decode, so nothing to keep them in.
fn read_in_place(request: &Request, size: usize, attempt: &Attempt<'_>) -> Result<(), HRESULT> {
    let at = request.destination as usize;
    let _landing = pengvin_probe::tally!("streaming: a request lands");
    match pengvin_gpu::title_fill(at as u64, size, |out| read_into(request, out, attempt)) {
        Some(read) => read?,
        None => return Err(unmapped(at, size)),
    }
    destinations::landed(at, size);
    Ok(())
}

fn unmapped(at: usize, len: usize) -> HRESULT {
    tracing::warn!(at = format_args!("{at:#x}"), len, "dstorage: a destination's pages were unmapped during the write; its request fails");
    E_INVALIDARG
}

fn into_destination(
    request: &Request,
    len: usize,
    zlib: Option<&[u8]>,
    mut fill: impl FnMut(&mut [u8]) -> Result<usize, HRESULT>,
) -> Delivery {
    if len > buffers::CAP && len <= buffers::MAX_REUSED {
        return buffers::shared(len, zlib, |data, hit| {
            land(request, data, |out| if hit { Ok(len) } else { fill(out) })
        });
    }
    buffers::with(&buffers::STAGING, len, |data| land(request, data, fill))
}

fn land(
    request: &Request,
    data: &mut [u8],
    mut fill: impl FnMut(&mut [u8]) -> Result<usize, HRESULT>,
) -> Delivery {
    let n = fill(data)?;
    let data = data.get(..n).ok_or(E_INVALIDARG)?;
    if request.options & PAGE_DESTINATION != 0 {
        return Pending::deliver(request, Cow::Borrowed(data), Vec::new(), None);
    }
    let at = request.destination as usize;
    let landed = {
        let _landing = pengvin_probe::tally!("streaming: a request lands");
        pengvin_gpu::texture_write(at as u64, data)
    };
    if !landed {
        return Err(unmapped(at, n));
    }
    destinations::landed(at, n);
    Ok(None)
}

type Delivery = Result<Option<Box<Pending>>, HRESULT>;

struct Pending {
    data: Vec<u8>,
    backing: Vec<PhysicalWrite>,
    generation: u64,
    check: Instant,
    until: Instant,
}

impl Pending {
    fn resume(&mut self, request: &Request) -> Delivery {
        let backing = std::mem::take(&mut self.backing);
        let data = Cow::Owned(std::mem::take(&mut self.data));
        Self::deliver(request, data, backing, Some(self.until))
    }

    fn deliver(
        request: &Request,
        data: Cow<'_, [u8]>,
        mut backing: Vec<PhysicalWrite>,
        until: Option<Instant>,
    ) -> Delivery {
        let offset = (request.page_offset & 0xffff) as usize;
        let list = request.destination.cast();
        let read = || read_list(list, offset, data.len());
        let generation = xmem::page_generation();
        let result = land_on_pages(read(), backing.len(), |pages| {
            let held = into_pages(pages, offset, &data, &mut backing)?;
            let now = read();
            if now == pages && !held.current(pages) {
                return Err(E_PENDING);
            }
            Ok(now)
        });
        match result {
            Err(E_PENDING) => {
                let now = Instant::now();
                let until = until.unwrap_or_else(|| now + Duration::from_millis(1500));
                if now >= until {
                    return Err(if backing.is_empty() { E_INVALIDARG } else { INVALID_DATA });
                }
                Ok(Some(Box::new(Self {
                    data: data.into_owned(),
                    backing,
                    generation,
                    check: (now + Duration::from_millis(2)).min(until),
                    until,
                })))
            }
            other => other.map(|()| None),
        }
    }
}

fn land_on_pages(
    mut pages: Vec<usize>,
    previous: usize,
    mut write_and_reread: impl FnMut(&[usize]) -> Result<Vec<usize>, HRESULT>,
) -> Result<(), HRESULT> {
    for _ in previous..3 {
        let now = write_and_reread(&pages)?;
        if now == pages {
            return Ok(());
        }
        pages = now;
    }
    Err(INVALID_DATA)
}

fn into_pages<'a>(
    pages: &[usize],
    offset: usize,
    data: &[u8],
    backing: &'a mut Vec<PhysicalWrite>,
) -> Result<&'a PhysicalWrite, HRESULT> {
    let hold = PhysicalWrite::resolve(pages, offset, data.len()).map_err(|error| match error {
        PageError::Pending => E_PENDING,
        PageError::Invalid => E_INVALIDARG,
    })?;
    {
        let _landing = pengvin_probe::tally!("streaming: a request lands");
        if !hold.copy(data) {
            return Err(E_INVALIDARG);
        }
    }
    for (store, at, bytes) in hold.stored() {
        written_unseen(store, at, bytes);
    }
    hold.shown(|id, shown| {
        for &(at, bytes) in shown {
            if pengvin_gpu::texture_held(at as u64, bytes as u64) {
                pengvin_gpu::texture_rewritten(at as u64, bytes as u64);
            }
        }
        pengvin_gpu::texture_page_landed(id, shown);
    });
    backing.push(hold);
    Ok(backing.last().unwrap())
}

fn read_list(list: *const usize, offset: usize, len: usize) -> Vec<usize> {
    (0..(offset + len).div_ceil(PAGE))
        // SAFETY: the title passes a page number per 64 KiB of
        // destination, which holds at least `len` bytes from `offset`;
        // it may be writing them.
        .map(|i| unsafe { list.add(i).read_volatile() })
        .collect()
}

/// Slots by the 2020 order, which the title's call sites match (0x18, 0x20, 0x30 and 0x40 are called).
static QUEUE_VTABLE: Methods<12> = Methods([
    missing::<0> as *const (),
    add_ref_instance::<Queue> as *const (),
    release::<Queue> as *const (),
    enqueue_request as *const (), // 0x18
    enqueue_status as *const (),  // 0x20
    missing::<5> as *const (),    // 0x28 (2020: fence signal)
    submit as *const (),          // 0x30
    missing::<7> as *const (),    // 0x38 (2020: cancel by tag)
    close as *const (),           // 0x40
    missing::<9> as *const (),    // 0x48 (2020: error event)
    missing::<10> as *const (),   // 0x50 (2020: error record)
    missing::<11> as *const (),   // 0x58 (2020: queue info)
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "dstorage",
        dlls: &["xcrdapi.dll"],
        exports: vec![hle_export!(DStorageGetFactory)],
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;
    use crate::modules::xgameruntime::method;

    fn call<F: Copy>(object: *mut c_void, slot: usize) -> F {
        // SAFETY: every object here starts with the runtime header.
        method(unsafe { &*object.cast::<Object>() }, slot)
    }

    fn factory() -> *mut c_void {
        let mut factory = std::ptr::null_mut();
        assert_eq!(DStorageGetFactory(&FACTORY, &mut factory), S_OK);
        factory
    }

    fn open(path: &std::path::Path) -> *mut c_void {
        let wide: Vec<u16> = path.to_string_lossy().encode_utf16().chain([0]).collect();
        let open: extern "win64" fn(*mut c_void, *const u16, *const Guid, Out) -> HRESULT =
            call(factory(), 0x20);
        let mut file = std::ptr::null_mut();
        assert_eq!(
            open(factory(), wide.as_ptr(), std::ptr::null(), &mut file),
            S_OK
        );
        file
    }

    fn status_array(capacity: u32) -> *mut c_void {
        let create: extern "win64" fn(
            *mut c_void,
            u32,
            *const c_char,
            *const Guid,
            Out,
        ) -> HRESULT = call(factory(), 0x28);
        let mut array = std::ptr::null_mut();
        let name = c"test".as_ptr();
        assert_eq!(
            create(factory(), capacity, name, std::ptr::null(), &mut array),
            S_OK
        );
        array
    }

    fn new_queue(source_type: u64) -> *mut c_void {
        queue_with(source_type, 0x80)
    }

    fn queue_with(source_type: u64, capacity: u16) -> *mut c_void {
        let create: extern "win64" fn(*mut c_void, *const QueueDesc, *const Guid, Out) -> HRESULT =
            call(factory(), 0x50);
        let desc = QueueDesc {
            source_type,
            capacity,
            priority: 0,
            name: c"test".as_ptr(),
            unknown: 1,
        };
        let mut queue = std::ptr::null_mut();
        assert_eq!(create(factory(), &desc, std::ptr::null(), &mut queue), S_OK);
        queue
    }

    fn request(
        options: u64,
        destination: *mut c_void,
        destination_size: usize,
        source: *const c_void,
        offset: u64,
        source_size: usize,
    ) -> Request {
        Request {
            options,
            destination,
            page_offset: 0,
            destination_size: destination_size as u32,
            source,
            offset,
            source_size: source_size as u32,
            intermediate_size: 0,
            tag: 0,
            name: std::ptr::null(),
        }
    }

    fn enqueue(queue: *mut c_void, request: &Request) {
        let f: extern "win64" fn(*mut c_void, *const Request) = call(queue, 0x18);
        f(queue, request);
    }

    fn enqueue_status(queue: *mut c_void, array: *mut c_void, index: u32) {
        let f: extern "win64" fn(*mut c_void, *mut c_void, u32) = call(queue, 0x20);
        f(queue, array, index);
    }

    fn void(object: *mut c_void, slot: usize) {
        let f: extern "win64" fn(*mut c_void) = call(object, slot);
        f(object);
    }

    fn result(array: *mut c_void, index: u32) -> HRESULT {
        let f: extern "win64" fn(*mut c_void, u32) -> HRESULT = call(array, 0x20);
        f(array, index)
    }

    fn wait(array: *mut c_void, index: u32) -> HRESULT {
        let done: extern "win64" fn(*mut c_void, u32) -> bool = call(array, 0x18);
        let start = Instant::now();
        while !done(array, index) {
            assert!(start.elapsed() < Duration::from_secs(10), "never completed");
            std::thread::yield_now();
        }
        result(array, index)
    }

    fn file_with(bytes: &[u8]) -> (tempfile::TempDir, *mut c_void) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.bin");
        std::fs::write(&path, bytes).unwrap();
        let file = open(&path);
        (dir, file)
    }

    fn pattern(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i * 7 + i / 251) as u8).collect()
    }

    #[test]
    fn request_layout_is_the_titles() {
        assert_eq!(size_of::<Request>(), 0x48);
        assert_eq!(std::mem::offset_of!(Request, destination_size), 0x18);
        assert_eq!(std::mem::offset_of!(Request, source), 0x20);
        assert_eq!(std::mem::offset_of!(Request, source_size), 0x30);
        assert_eq!(std::mem::offset_of!(Request, name), 0x40);
        assert_eq!(std::mem::offset_of!(QueueDesc, unknown), 0x18);
    }

    fn compress_zlib(plain: &[u8]) -> Vec<u8> {
        let mut buf = vec![0u8; zlib_rs::compress_bound(plain.len())];
        let (packed, rc) = zlib_rs::compress_slice(&mut buf, plain, zlib_rs::DeflateConfig::new(6));
        assert_eq!(rc, zlib_rs::ReturnCode::Ok);
        packed.to_vec()
    }

    #[test]
    fn raw_and_zlib_reads_from_a_file() {
        let plain = pattern(300_000);
        let packed = compress_zlib(&plain);
        let mut contents = plain.clone();
        contents.extend_from_slice(&packed);
        let (_dir, file) = file_with(&contents);
        let (queue, array) = (new_queue(0), status_array(1));

        let mut raw = vec![0u8; 1000];
        let mut inflated = vec![0u8; plain.len()];
        let at = |b: &mut Vec<u8>| b.as_mut_ptr().cast();
        enqueue(queue, &request(0, at(&mut raw), 1000, file, 5000, 1000));
        let offset = plain.len() as u64;
        let zlib = request(
            ZLIB,
            at(&mut inflated),
            plain.len(),
            file,
            offset,
            packed.len(),
        );
        enqueue(queue, &zlib);
        enqueue_status(queue, array, 0);
        assert_eq!(result(array, 0), E_PENDING, "pending until done");
        void(queue, 0x30);
        assert_eq!(wait(array, 0), S_OK);
        assert_eq!(raw, plain[5000..6000]);
        assert_eq!(inflated, plain);
        void(queue, 0x40);
    }

    fn lanes(staging: u64) -> Lanes {
        Lanes::new(staging, DecodeLimit::PerLane(WORKERS), || false)
    }

    fn read(lanes: &mut Lanes, id: u64, options: u64, size: u32) {
        let mut r = request(options, std::ptr::null_mut(), 0, std::ptr::null(), 0, 0);
        (r.destination_size, r.source_size) = (size, size);
        let lane = lanes.lanes.get_mut(&id).unwrap();
        let asked = Instant::now();
        lane.unsubmitted
            .push(Command::Read(Read {
                request: r,
                file: None,
                into: Destination::Title,
                destination: None,
                asked,
                submitted: asked,
                gate_at_submit: [0; 4],
                taken: None,
            }));
    }

    #[test]
    fn a_registered_pager_destination_holds_its_incarnation() {
        let at = 0x7ffc_0000_0000usize;
        let arena = std::sync::Arc::new(
            super::pager_allocations::PagerAllocations::new(at..at + 65536).unwrap(),
        );
        let allocation = arena.publish(at..at + 4096).unwrap();
        assert!(destinations::register_pager_allocations(arena.clone()));

        let request = request(0, at as *mut c_void, 4096, std::ptr::null(), 0, 0);
        let writer = destination_lease(&request, &Destination::Title)
            .unwrap()
            .unwrap();
        assert!(!arena.retire(allocation, || panic!("an accepted request can still write")));
        assert!(destination_lease(&request, &Destination::Title).is_err());

        drop(writer);
        assert!(arena.retire(allocation, || true));
        assert!(destination_lease(&request, &Destination::Title).is_err());
        let next = arena.publish(at..at + 4096).unwrap();
        assert_ne!(allocation, next);
        assert!(destination_lease(&request, &Destination::Title).unwrap().is_some());
    }

    #[test]
    fn a_status_waits_for_every_earlier_read() {
        let mut l = lanes(STAGING);
        l.lanes.insert(0, Lane::new(0, 64));
        let array = status_array(2).cast::<Instance<StatusArray>>();
        let status = |index| {
            add_ref_instance(array);
            Command::Status(Status {
                array,
                index,
            })
        };
        read(&mut l, 0, 0, 16);
        read(&mut l, 0, 0, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(0));
        read(&mut l, 0, 0, 16);
        l.lanes.get_mut(&0).unwrap().unsubmitted.push(status(1));
        // SAFETY: an array we created.
        for entry in unsafe { &(*array).state.entries }.iter() {
            entry.store(E_PENDING, Ordering::Release);
        }
        l.submit(0);
        let jobs: Vec<Job> = (0..3).map(|_| l.start(None).unwrap()).collect();
        l.finish(&jobs[2], Ok(()));
        l.finish(&jobs[0], Ok(()));
        let results = || (result(array.cast(), 0), result(array.cast(), 1));
        assert_eq!(results(), (E_PENDING, E_PENDING));
        l.finish(&jobs[1], Err(INVALID_DATA));
        assert_eq!(results(), (INVALID_DATA, S_OK));
    }

    use std::cell::RefCell;

    use pengvin_linux::mem::Store;

    thread_local! {
        /// Each store a test writes through, by the address of its window.
        static WINDOWS: RefCell<Vec<(Store, usize)>> = const { RefCell::new(Vec::new()) };
        /// What the feed was told, with the store's bytes there when it was told.
        static MARKS: RefCell<Vec<(Store, u64, Vec<u8>)>> = const { RefCell::new(Vec::new()) };
    }

    pub(super) fn written_unseen(store: Store, at: u64, len: u64) {
        let window = WINDOWS.with(|windows| {
            windows.borrow().iter().find(|&&(of, _)| of == store).map(|&(_, window)| window)
        });
        let window = window.expect("a store the test writes through");
        let from = (window + at as usize) as *const u8;
        // SAFETY: the test keeps the window alive while it lands, and `at + len` is inside it.
        let bytes = unsafe { std::slice::from_raw_parts(from, len as usize) };
        MARKS.with(|marks| marks.borrow_mut().push((store, at, bytes.to_vec())));
    }

    #[test]
    fn a_landing_by_page_list_tells_the_feed_exactly_the_store_bytes_it_wrote_once_written() {
        let mut first = vec![0u8; 2 * PAGE];
        let mut second = vec![0u8; PAGE];
        let stores = [2 * PAGE, PAGE].map(|bytes| pengvin_linux::mem::ram(bytes, false).unwrap());
        let windows = [first.as_ptr() as usize, second.as_ptr() as usize];
        WINDOWS.with(|w| w.borrow_mut().extend(stores.into_iter().zip(windows)));
        let mut pages = crate::modules::xmem::pages_over(&mut first, stores[0]);
        pages.extend(crate::modules::xmem::pages_over(&mut second, stores[1]));
        type Landing = (usize, usize, Vec<(Store, u64, u64)>);
        let cases: [Landing; 3] = [
            (2 * PAGE - 3, 8, vec![(stores[0], 2 * PAGE as u64 - 3, 3), (stores[1], 0, 5)]),
            (PAGE + 100, 50, vec![(stores[0], PAGE as u64 + 100, 50)]),
            (10, 0, vec![(stores[0], 10, 0)]),
        ];
        let mut backing = Vec::new();
        for (k, &(offset, len, ref told)) in cases.iter().enumerate() {
            let data: Vec<u8> = (0..len).map(|i| (1 + k * 50 + i) as u8).collect();
            into_pages(&pages, offset, &data, &mut backing).unwrap();
            let mut from = 0;
            let expected: Vec<(Store, u64, Vec<u8>)> = told
                .iter()
                .map(|&(store, at, n)| {
                    from += n as usize;
                    (store, at, data[from - n as usize..from].to_vec())
                })
                .collect();
            let marks = MARKS.with(|marks| std::mem::take(&mut *marks.borrow_mut()));
            assert_eq!(marks, expected, "landing {len} bytes at {offset}");
        }
        assert_eq!(crate::modules::xmem::XMemFreePhysicalPages(pages.len(), pages.as_ptr()), 1);
        assert_eq!(backing[0].stored().collect::<Vec<_>>(), cases[0].2);
        drop(backing);
        WINDOWS.with(|w| w.borrow_mut().clear());
        for store in stores {
            pengvin_linux::mem::close(store).unwrap();
        }
    }

    #[test]
    #[ignore = "hardware: native Vulkan texture backend"]
    fn pieces_of_a_read_buffer_land_as_each_runs() {
        use pengvin_formats::texture::{Desc, Dimension, LAYOUT_SWIZZLE, Layout, Pipes, Swizzle};
        use streamed::{Content, HANDLE, Kind, Range};
        let reader = streamed::start().unwrap();
        let layout = Layout::for_gpu(
            &Desc {
                dimension: Dimension::Tex2d,
                width: 64,
                height: 64,
                depth: 1,
                mips: 7,
                element_bytes: 4,
                block: 1,
                samples: 1,
                swizzle: Swizzle::SW_4KB_S,
            },
            Pipes::SERIES_X,
            0,
        )
        .unwrap();
        let range = Range {
            kind: Kind::InPlace,
            texinfo: 0x1000,
            class: 1,
            desc: [
                3,
                0,
                0x10000,
                0,
                64,
                0,
                64,
                1 | 7 << 16,
                28,
                1,
                0,
                LAYOUT_SWIZZLE | Swizzle::SW_4KB_S.0,
                0,
                0,
            ],
            first: 0,
            size: layout.size,
            levels: 7,
            slices: 1,
            shifted: false,
        };
        let mut tiled = vec![0; layout.size as usize];
        let levels: Vec<_> = (0..7)
            .map(|i| {
                let side = 64 >> i;
                let bytes: Vec<_> = pattern(side * side * 4)
                    .into_iter()
                    .map(|x| x.wrapping_add(i as u8 + 11))
                    .collect();
                layout
                    .tile(&mut tiled, i, 0, &bytes, side * 4, bytes.len())
                    .unwrap();
                bytes
            })
            .collect();
        let half = tiled.len() / 2;
        let (_temp, file) = file_with(&tiled);
        let packed = compress_zlib(&tiled[..half]);
        use End::*;
        #[derive(Clone, Copy, PartialEq)]
        enum End {
            Complete,
            Release,
            Overrun,
            Cancel,
        }
        for end in [Complete, Release, Overrun, Cancel] {
            let h = reader.hand_out(&range, Content { name_hash: 0 });
            assert_ne!(h, HANDLE);
            let ptr = reader.read_into(h, 0, range.size);
            assert!(!ptr.is_null());
            let (front, back, array) = (new_queue(1), new_queue(0), status_array(2));
            let tail = ptr.wrapping_add(half).cast();
            let room = half + usize::from(end == Overrun);
            enqueue(back, &request(0, tail, room, file, half as u64, half));
            enqueue_status(back, array, 1);
            enqueue(
                front,
                &request(
                    ZLIB | MEMORY_SOURCE,
                    ptr.cast(),
                    half,
                    packed.as_ptr().cast(),
                    0,
                    packed.len(),
                ),
            );
            enqueue_status(front, array, 0);
            reader.issued(h);
            void(front, 0x30);
            assert_eq!(wait(array, 0), S_OK);
            assert!(reader.reads_pending(h));
            if end == Release {
                reader.release(&[h]);
                assert!(matches!(
                    streamed::destination(ptr as usize, 32),
                    Destination::Refused
                ));
            }
            if end != Cancel {
                void(back, 0x30);
                assert_eq!(
                    wait(array, 1),
                    if end == Overrun { E_INVALIDARG } else { S_OK }
                );
            }
            void(back, 0x40);
            void(front, 0x40);
            if end == Cancel {
                assert_eq!(result(array, 1), E_PENDING);
            }
            if end == Complete {
                assert!(!reader.reads_pending(h));
                for (i, bytes) in levels.iter().enumerate() {
                    assert_eq!(
                        &reader.level(h, i as u32, 0).unwrap().bytes,
                        bytes,
                        "level {i}"
                    );
                }
            }
            if end != Release {
                reader.release(&[h]);
            }
            assert!(matches!(
                streamed::destination(ptr as usize, 32),
                Destination::Refused
            ));
        }
    }
}
