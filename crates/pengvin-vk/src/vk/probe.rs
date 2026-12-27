use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{OnceLock, RwLock};
use std::time::{Duration, Instant};

use pengvin_probe::Mutex;
use pengvin_probe::facts::{BANKS, CARD, CardSlot, Counted, DEEP_COUNTS, DEEP_START, DEEP_WORDS, DeepWhy, QueueKind, card_at};

use super::context::{VkBufferAlloc, VkContext};
use super::ffi::{
    VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VkCommandBuffer, VkDevice, VkQueue,
};

mod queries;

pub(crate) use queries::stamping;
pub use queries::{QueryGroup, QueryRun, query_copies};

const CHUNK: u32 = DEEP_WORDS;
const PER_BUFFER: u32 = 8192;
const MAX_BUFFERS: usize = 6;
const POLL: Duration = Duration::from_millis(2);
const NEVER_RAN: Duration = Duration::from_secs(20);
const CALIBRATE: Duration = Duration::from_millis(250);
const DEVICE: u32 = 0;
const MONOTONIC_RAW: u32 = 2;
const CALIBRATED_TIMESTAMP_INFO: u32 = 1_000_184_000;

#[repr(C)]
struct Hooks {
    schema: u64,
    user: *mut c_void,
    fact: extern "C" fn(*mut c_void, u32, *const u64, u32),
    state: extern "C" fn(*mut c_void, u64, *const u64, u32) -> u64,
    room: extern "C" fn(*mut c_void, u64, *mut u32) -> u64,
    deep: extern "C" fn(*mut c_void, u64) -> u32,
    origin: extern "C" fn(*mut c_void) -> u64,
}

unsafe impl Send for Hooks {}
unsafe impl Sync for Hooks {}

type SetHooks = unsafe extern "system" fn(VkDevice, *const Hooks) -> i32;
type BeginStamps = unsafe extern "system" fn(VkCommandBuffer, u64);
type Tag = unsafe extern "system" fn(VkCommandBuffer, u32);
type EndStamps = unsafe extern "system" fn(VkCommandBuffer, *mut u32, *mut u32);

#[repr(C)]
struct CalibratedTimestampInfo {
    s_type: u32,
    p_next: *const c_void,
    time_domain: u32,
}

type GetCalibratedTimestamps =
    unsafe extern "system" fn(VkDevice, u32, *const CalibratedTimestampInfo, *mut u64, *mut u64) -> i32;

struct Open {
    bank: u32,
    builds: u32,
    chunks: Vec<u32>,
}

struct Closed {
    cmd: u64,
    list: u64,
    deep: bool,
    bank: u32,
    chunks: Vec<u32>,
    total: u32,
    at: Instant,
}

const SHARDS: usize = 64;

struct Stamps {
    buffers: [OnceLock<VkBufferAlloc>; MAX_BUFFERS],
    free: Mutex<Chunks>,
}

struct Chunks {
    available: Vec<u32>,
    total: u32,
    full: bool,
}

impl Stamps {
    fn allocate(ctx: &'static VkContext) -> Option<VkBufferAlloc> {
        let bytes = u64::from(CHUNK) * u64::from(PER_BUFFER) * 8;
        let visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let make = |props| ctx.create_shared_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, props, true);
        let buffer = make(visible | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
            .or_else(|_| make(visible))
            .inspect_err(|why| tracing::warn!(%why, "profiling: no memory for the card's stamps"))
            .ok()?;
        if buffer.mapped.is_null() || buffer.device_address == 0 {
            tracing::warn!("profiling: the card's stamps have no address");
            return None;
        }
        Some(buffer)
    }

    fn new(first: VkBufferAlloc) -> Self {
        let buffers = std::array::from_fn(|_| OnceLock::new());
        let _ = buffers[0].set(first);
        let available = (0..PER_BUFFER).rev().collect();
        Self { buffers, free: Mutex::new(Chunks { available, total: PER_BUFFER, full: false }) }
    }

    fn reserve_deep(&self) {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        let next = (free.total / PER_BUFFER) as usize;
        if free.full || next >= MAX_BUFFERS || free.available.len() >= PER_BUFFER as usize / 2 {
            return;
        }
        let Some(buffer) = VkContext::global().ok().and_then(Self::allocate) else {
            free.full = true;
            return;
        };
        let _ = self.buffers[next].set(buffer);
        let start = free.total;
        free.total += PER_BUFFER;
        free.available.extend((start..start + PER_BUFFER).rev());
    }

    fn chunk(&self, id: u32) -> (&VkBufferAlloc, usize) {
        let buffer = self.buffers[(id / PER_BUFFER) as usize].get().unwrap();
        (buffer, ((id % PER_BUFFER) * CHUNK) as usize)
    }
}

fn shards<T>() -> [Mutex<HashMap<u64, T>>; SHARDS] {
    std::array::from_fn(|_| Mutex::new(HashMap::new()))
}

fn shard(key: u64) -> usize {
    (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as usize % SHARDS
}

enum Stamper {
    Driver { begin: BeginStamps, tag: Tag, end: EndStamps, stamps: Box<Stamps> },
    Queries(Box<queries::Queries>),
}

pub struct Probe {
    device: VkDevice,
    stamper: Stamper,
    running: Mutex<bool>,
    calibrated: GetCalibratedTimestamps,
    period_fs: u64,
    cmds: [Mutex<HashMap<u64, u64>>; SHARDS],
    open: [Mutex<HashMap<u64, Open>>; SHARDS],
    closed: Sender<Closed>,
    queues: Mutex<HashMap<VkQueue, u64>>,
    states: RwLock<HashMap<Box<[u64]>, u64>>,
    families: Vec<QueueKind>,
    deep: Mutex<Deep>,
    lock: OnceLock<Option<Release>>,
}

#[derive(Default)]
struct Deep {
    frame: u64,
    chosen: bool,
    bank: u32,
    began: Option<Instant>,
    slow: bool,
    last: u64,
}

const DEEP_APART: u64 = 60;

#[repr(C)]
struct AcquireInfo {
    kind: u32,
    next: *const c_void,
    flags: u32,
    timeout: u64,
}

type Acquire = unsafe extern "system" fn(VkDevice, *const AcquireInfo) -> i32;
type Release = unsafe extern "system" fn(VkDevice);

fn acquire() -> Option<Release> {
    let ctx = VkContext::global().ok()?;
    let (Some(acquire), Some(release)) = (
        found::<Acquire>(ctx, c"vkAcquireProfilingLockKHR"),
        found::<Release>(ctx, c"vkReleaseProfilingLockKHR"),
    ) else {
        pengvin_probe::emit!(ProfilingLock { supported: false, acquired: false });
        return None;
    };
    let info = AcquireInfo { kind: 1_000_116_004, next: std::ptr::null(), flags: 0, timeout: 100_000_000 };
    let result = unsafe { acquire(ctx.device, &info) };
    pengvin_probe::emit!(ProfilingLock { supported: true, acquired: result == 0 });
    if result != 0 {
        tracing::warn!(result, "profiling: no GPU profiling lock; hardware counter data unavailable");
        return None;
    }
    Some(release)
}

pub(super) fn release(device: VkDevice) {
    let Some(probe) = made().filter(|probe| probe.device == device) else { return };
    let mut running = probe.running.lock().unwrap_or_else(|e| e.into_inner());
    if !std::mem::take(&mut *running) {
        return;
    }
    if let Stamper::Queries(queries) = &probe.stamper {
        queries.destroy();
    }
    if let Some(Some(release)) = probe.lock.get() {
        unsafe { release(device) };
    }
}

fn deep_now(probe: &Probe, frame: u64) -> u32 {
    let mut deep = probe.deep.lock().unwrap_or_else(|e| e.into_inner());
    if deep.frame == frame && deep.began.is_some() {
        return if deep.chosen { deep.bank } else { 0 };
    }
    let asked = crate::settings::settings().deep;
    let now = Instant::now();
    if let Some(began) = deep.began
        && asked.slow_ms > 0
        && now.duration_since(began) > Duration::from_millis(u64::from(asked.slow_ms))
        && frame == deep.frame + 1
    {
        deep.slow = true;
    }
    deep.frame = frame;
    deep.began = Some(now);
    let apart = deep.last == 0 || frame >= deep.last + DEEP_APART;
    let period = u64::from(asked.every);
    let phase = u64::from(asked.bare_every).min(period) / 2;
    let periodic = period != 0 && frame > 0 && frame % period == phase;
    let why = if pengvin_probe::DEEP_ASKED.swap(false, Ordering::Relaxed) {
        Some(DeepWhy::Key)
    } else if deep.slow && apart {
        Some(DeepWhy::Slow)
    } else if periodic {
        Some(DeepWhy::Every)
    } else {
        None
    };
    deep.chosen = why.is_some();
    if let Some(why) = why {
        if matches!(probe.stamper, Stamper::Driver { .. }) {
            probe.lock.get_or_init(acquire);
        }
        deep.slow = false;
        deep.last = frame;
        deep.bank = 1 + deep.bank % BANKS;
        pengvin_probe::emit!(Deep { frame, why });
    }
    let chosen = deep.chosen;
    let bank = if chosen { deep.bank } else { 0 };
    drop(deep);
    crate::console_side::deep_frame(frame, chosen);
    bank
}

unsafe impl Send for Probe {}
unsafe impl Sync for Probe {}

static PROBE: OnceLock<Option<Probe>> = OnceLock::new();
static HOOKS: OnceLock<Hooks> = OnceLock::new();
static HOOK_RESULT: OnceLock<i32> = OnceLock::new();

fn try_set_driver_hooks(device: VkDevice, set: SetHooks) -> i32 {
    *HOOK_RESULT.get_or_init(|| {
        let hooks = HOOKS.get_or_init(|| Hooks {
            schema: pengvin_probe::facts::digest(),
            user: std::ptr::null_mut(),
            fact,
            state,
            room,
            deep,
            origin,
        });
        unsafe { set(device, hooks) }
    })
}

pub(crate) fn use_query_stamping(device: VkDevice, real: super::ffi::PFN_vkGetDeviceProcAddr) -> bool {
    if device == 0 {
        return true;
    }
    let has_begin = unsafe { real(device, c"vkCmdBeginStampsPENGVIN".as_ptr()) }.is_some();
    let set = unsafe { real(device, c"vkSetProbeHooksPENGVIN".as_ptr()) }
        .map(|f| unsafe { std::mem::transmute_copy::<super::ffi::PFN_vkVoidFunction, SetHooks>(&f) });
    match (has_begin, set) {
        (true, Some(set)) => try_set_driver_hooks(device, set) != 0,
        _ => true,
    }
}

fn probe() -> Option<&'static Probe> {
    if !pengvin_probe::wired() {
        return None;
    }
    PROBE.get_or_init(start).as_ref()
}

fn made() -> Option<&'static Probe> {
    if !pengvin_probe::ON {
        return None;
    }
    PROBE.get().and_then(Option::as_ref)
}

pub fn on() -> bool {
    probe().is_some()
}

pub(super) fn needs_driver_cmd() -> bool {
    probe().is_some_and(|probe| matches!(&probe.stamper, Stamper::Queries(_)))
}

fn found<T: Copy>(ctx: &VkContext, name: &std::ffi::CStr) -> Option<T> {
    let address = unsafe { (ctx.inst.get_device_proc_addr)(ctx.device, name.as_ptr()) }?;
    Some(unsafe { std::mem::transmute_copy::<unsafe extern "system" fn(), T>(&address) })
}

fn start() -> Option<Probe> {
    let ctx = VkContext::global().ok()?;
    let Some(calibrated) = ctx.probe_clock.and_then(|name| found::<GetCalibratedTimestamps>(ctx, name)) else {
        tracing::warn!("profiling: device and monotonic raw clocks cannot be calibrated together; GPU times unavailable");
        return None;
    };
    let period_fs = (f64::from(ctx.properties.limits.timestamp_period) * 1_000_000.0) as u64;
    let families = ctx.queue_families
        .iter()
        .map(|family| match family.queueFlags {
            flags if flags & super::ffi::VK_QUEUE_GRAPHICS_BIT != 0 => QueueKind::Graphics,
            flags if flags & super::ffi::VK_QUEUE_COMPUTE_BIT != 0 => QueueKind::Compute,
            flags if flags & super::ffi::VK_QUEUE_TRANSFER_BIT != 0 => QueueKind::Copy,
            _ => QueueKind::Video,
        })
        .collect();
    let set = found::<SetHooks>(ctx, c"vkSetProbeHooksPENGVIN");
    let stamper = match (
        set,
        found::<BeginStamps>(ctx, c"vkCmdBeginStampsPENGVIN"),
        found::<Tag>(ctx, c"vkCmdTagPENGVIN"),
        found::<EndStamps>(ctx, c"vkCmdEndStampsPENGVIN"),
    ) {
        (Some(set), Some(begin), Some(tag), Some(end)) => {
            let result = try_set_driver_hooks(ctx.device, set);
            if result != 0 {
                tracing::warn!(
                    result,
                    schema = pengvin_probe::facts::digest(),
                    "profiling: RADV rejected the GPU timestamp schema; falling back to Vulkan timestamp queries"
                );
                Stamper::Queries(Box::new(queries::start(ctx)?))
            } else {
                let Some(stamps) = Stamps::allocate(ctx) else {
                    unsafe { set(ctx.device, std::ptr::null()) };
                    return None;
                };
                Stamper::Driver { begin, tag, end, stamps: Box::new(Stamps::new(stamps)) }
            }
        }
        (None, None, None, None) => Stamper::Queries(Box::new(queries::start(ctx)?)),
        _ => {
            tracing::warn!("profiling: incomplete driver stamp interface; GPU times unavailable");
            return None;
        }
    };
    let (closed, receiver) = channel();
    let spawned = pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Background, "pengvin-card-stamps", 0, move || read(receiver));
    if let Err(why) = spawned {
        match stamper {
            Stamper::Driver { .. } => {
                if let Some(set) = set {
                    unsafe { set(ctx.device, std::ptr::null()) };
                }
            }
            Stamper::Queries(queries) => queries.destroy(),
        }
        tracing::warn!(%why, "profiling: the thread that reads the card's stamps could not start");
        return None;
    }
    let lock = OnceLock::new();
    let requested = crate::settings::settings().deep;
    if matches!(stamper, Stamper::Driver { .. }) && (requested.every != 0 || requested.slow_ms != 0) {
        lock.get_or_init(acquire);
    }
    Some(Probe {
        device: ctx.device,
        stamper,
        running: Mutex::new(true),
        calibrated,
        period_fs,
        cmds: shards(),
        open: shards(),
        closed,
        queues: Mutex::new(HashMap::new()),
        states: RwLock::new(HashMap::new()),
        families,
        deep: Mutex::new(Deep::default()),
        lock,
    })
}

extern "C" fn origin(_: *mut c_void) -> u64 {
    pengvin_probe::origin()
}

extern "C" fn fact(_: *mut c_void, code: u32, fields: *const u64, count: u32) {
    if fields.is_null() {
        return;
    }
    pengvin_probe::driver_fact(code, unsafe { std::slice::from_raw_parts(fields, count as usize) });
}

thread_local! {
    static SEEN: std::cell::RefCell<crate::fast_hash::FastMap<u64, (Box<[u64]>, u64)>> = std::cell::RefCell::default();
}

extern "C" fn state(_: *mut c_void, pipeline: u64, programs: *const u64, count: u32) -> u64 {
    let Some(probe) = made() else {
        return 0;
    };
    let programs = if programs.is_null() { &[][..] } else { unsafe { std::slice::from_raw_parts(programs, count as usize) } };
    let programs = &programs[..programs.iter().rposition(|&program| program != 0).map_or(0, |last| last + 1)];
    let folded = programs.iter().fold(pipeline, |folded, &program| (folded.rotate_left(5) ^ program).wrapping_mul(0x517c_c1b7_2722_0a95));
    let is = |key: &[u64]| key[0] == pipeline && key[1..] == *programs;
    if let Some(id) = SEEN.with_borrow(|seen| seen.get(&folded).filter(|(key, _)| is(key)).map(|&(_, id)| id)) {
        return id;
    }
    let mut key = Vec::with_capacity(programs.len() + 1);
    key.push(pipeline);
    key.extend_from_slice(programs);
    let known = probe.states.read().unwrap_or_else(|e| e.into_inner()).get(&key[..]).copied();
    let mut fresh = false;
    let id = known.unwrap_or_else(|| {
        let mut states = probe.states.write().unwrap_or_else(|e| e.into_inner());
        if let Some(&id) = states.get(&key[..]) {
            return id;
        }
        fresh = true;
        let id = states.len() as u64 + 1;
        states.insert(key.clone().into_boxed_slice(), id);
        pengvin_probe::emit!(State { id, pipeline }, &key[1..]);
        id
    });
    SEEN.with_borrow_mut(|seen| seen.insert(folded, (key.into_boxed_slice(), id)));
    id | (u64::from(fresh) << 63)
}

extern "C" fn room(_: *mut c_void, list: u64, capacity: *mut u32) -> u64 {
    let Some(probe) = made() else {
        return 0;
    };
    let Stamper::Driver { stamps, .. } = &probe.stamper else { return 0 };
    let Some(chunk) = stamps.free.lock().unwrap_or_else(|e| e.into_inner()).available.pop() else {
        return 0;
    };
    let words = match probe.open[shard(list)].lock().unwrap_or_else(|e| e.into_inner()).get_mut(&list) {
        Some(open) => {
            open.chunks.push(chunk);
            if open.bank != 0 { DEEP_WORDS } else { 1 }
        }
        None => {
            stamps.free.lock().unwrap_or_else(|e| e.into_inner()).available.push(chunk);
            return 0;
        }
    };
    let (buffer, first) = stamps.chunk(chunk);
    unsafe { std::ptr::write_bytes(buffer.mapped.cast::<u64>().add(first), 0, CHUNK as usize) };
    if !capacity.is_null() {
        unsafe { *capacity = CHUNK / words };
    }
    buffer.device_address + first as u64 * 8
}

extern "C" fn deep(_: *mut c_void, list: u64) -> u32 {
    let Some(probe) = made() else {
        return 0;
    };
    let bank = probe.open[shard(list)].lock().unwrap_or_else(|e| e.into_inner()).get(&list).map_or(0, |open| open.bank);
    if bank != 0 && !matches!(probe.lock.get(), Some(Some(_))) { u32::MAX } else { bank }
}

fn forget(probe: &Probe, list: u64) {
    let gone = probe.open[shard(list)].lock().unwrap_or_else(|e| e.into_inner()).remove(&list);
    if let Some(gone) = gone.filter(|gone| !gone.chunks.is_empty())
        && let Stamper::Driver { stamps, .. } = &probe.stamper
    {
        stamps.free.lock().unwrap_or_else(|e| e.into_inner()).available.extend(gone.chunks);
    }
}

pub fn began(cmd: VkCommandBuffer, owner: u64, flags: u32) {
    began_ordered(cmd, owner, flags, || None);
}

pub fn began_ordered(cmd: VkCommandBuffer, owner: u64, flags: u32, order_queries: impl FnOnce() -> Option<u32>) {
    let Some(probe) = probe() else {
        return;
    };
    if cmd == 0 {
        return;
    }
    let cmds = &probe.cmds[shard(cmd as u64)];
    if pengvin_probe::bare() {
        if let Stamper::Queries(queries) = &probe.stamper {
            queries.forget(probe, cmd);
            return;
        }
        let old = cmds.lock().unwrap_or_else(|e| e.into_inner()).remove(&(cmd as u64));
        if let Some(old) = old {
            forget(probe, old);
        }
        return;
    }
    let id = pengvin_probe::id();
    let frame = crate::frame::current();
    let bank = deep_now(probe, frame);
    if bank != 0 && let Stamper::Driver { stamps, .. } = &probe.stamper {
        stamps.reserve_deep();
    }
    let old = cmds.lock().unwrap_or_else(|e| e.into_inner()).insert(cmd as u64, id);
    if let Some(old) = old {
        forget(probe, old);
    }
    probe.open[shard(id)].lock().unwrap_or_else(|e| e.into_inner()).insert(id, Open { bank, builds: 0, chunks: Vec::new() });
    pengvin_probe::emit!(List { id, frame, driver: super::tape::handle(cmd) as u64, owner });
    match &probe.stamper {
        Stamper::Driver { begin, .. } => {
            let begin = *begin;
            super::tape::run(cmd, move |cmd| unsafe { begin(cmd, id) });
        }
        Stamper::Queries(queries) => {
            let usage = if flags & super::ffi::VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT != 0 {
                queries::Usage::Single
            } else if let Some(family) = order_queries() {
                queries::Usage::Title { owner, frame, family }
            } else {
                queries::Usage::Unordered
            };
            queries.began(cmd, id, usage);
            if bank != 0 {
                queries.deepen(cmd);
            }
        }
    }
}

pub fn ours(what: &str, graphics: bool, driver: u64, pipeline: bool) {
    use pengvin_probe::facts::{PipelineKind, Shader, Stage};
    static NEXT: AtomicU64 = AtomicU64::new(1 << 32);
    if !pengvin_probe::wired() || driver == 0 {
        return;
    }
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let (stage, kind) = if graphics { (Stage::Pixel, PipelineKind::Graphics) } else { (Stage::Compute, PipelineKind::Compute) };
    pengvin_probe::emit!(Shader { id, hash: 0, stage, bytes: 0 });
    pengvin_probe::name(u32::from(Shader::CODE), id, &format!("ours: {what}"));
    if pipeline {
        pengvin_probe::emit!(Pipeline { id, kind, driver }, &[id]);
    } else {
        pengvin_probe::emit!(Variant { shader: id, driver, bytes: 0 });
    }
}

pub fn list_of(cmd: VkCommandBuffer) -> u64 {
    let Some(probe) = made() else {
        return 0;
    };
    probe.cmds[shard(cmd as u64)].lock().unwrap_or_else(|e| e.into_inner()).get(&(cmd as u64)).copied().unwrap_or(0)
}

pub fn ray_build(cmd: VkCommandBuffer, top: bool, structures: u32, updates: u32, rehydrated: u32, primitives: u64, scratch: u64) {
    let Some(probe) = made() else { return };
    let list = list_of(cmd);
    if list == 0 {
        return;
    }
    let ordinal = {
        let mut open = probe.open[shard(list)].lock().unwrap_or_else(|e| e.into_inner());
        let Some(open) = open.get_mut(&list) else { return };
        let ordinal = open.builds;
        open.builds += 1;
        ordinal
    };
    let build = pengvin_probe::facts::RayBuild { list, ordinal, top, structures, updates, rehydrated, primitives, scratch };
    if let Stamper::Queries(queries) = &probe.stamper {
        queries.ray_build(cmd, build);
    }
    pengvin_probe::emit!(RayBuild { ..build });
}

#[inline]
pub fn tag(cmd: VkCommandBuffer, call: u32) {
    if let Some(probe) = made()
        && cmd != 0
    {
        match &probe.stamper {
            Stamper::Driver { tag, .. } => super::tape::tag(cmd, *tag, call),
            Stamper::Queries(queries) => queries.tag(cmd, call),
        }
    }
}

pub fn ending(cmd: VkCommandBuffer) {
    let Some(probe) = probe() else {
        return;
    };
    let list = list_of(cmd);
    if list == 0 {
        return;
    }
    super::tape::run(cmd, move |driver| ended(probe, cmd, driver, list));
}

fn ended(probe: &Probe, cmd: VkCommandBuffer, driver: VkCommandBuffer, list: u64) {
    let Some(open) = probe.open[shard(list)].lock().unwrap_or_else(|e| e.into_inner()).remove(&list) else {
        return;
    };
    let (mut stamped, mut unstamped) = (0u32, 0u32);
    match &probe.stamper {
        Stamper::Driver { end, .. } => unsafe { end(driver, &mut stamped, &mut unstamped) },
        Stamper::Queries(queries) => (stamped, unstamped) = queries.ending(cmd, list),
    }
    pengvin_probe::emit!(Recorded { list, commands: stamped + unstamped, stamped, unstamped });
    if !open.chunks.is_empty() {
        let _ = probe.closed.send(Closed { list, cmd: cmd as u64, deep: open.bank != 0, bank: open.bank, chunks: open.chunks, total: stamped + 1, at: Instant::now() });
    }
}

pub fn submitted_batches(queue: VkQueue, family: u32, index: u32, batches: &[super::Submission<'_>]) {
    submitted_with_copies(queue, family, index, batches, |_, _, _| {});
}

pub fn submitted_with_copies(
    queue: VkQueue,
    family: u32,
    index: u32,
    batches: &[super::Submission<'_>],
    mut copied: impl FnMut(u64, u64, u32),
) {
    if made().is_none() {
        return;
    }
    for batch in batches {
        let cmds = batch.cmds.iter().map(|cmd| cmd.commandBuffer);
        let waits = batch.waits.iter().map(|s| (s.semaphore, s.value, s.stageMask, false));
        let signals = batch.signals.iter().map(|s| (s.semaphore, s.value, s.stageMask, true));
        submitted(queue, family, index, cmds, waits.chain(signals), &mut copied);
    }
}

pub fn submitted(
    queue: VkQueue,
    family: u32,
    index: u32,
    cmds: impl Iterator<Item = VkCommandBuffer>,
    semaphores: impl Iterator<Item = (u64, u64, u64, bool)>,
    mut copied: impl FnMut(u64, u64, u32),
) {
    let Some(probe) = probe() else {
        return;
    };
    let ids: Vec<u64> = cmds.filter_map(|cmd| {
        let list = list_of(cmd);
        if list == 0 {
            return None;
        }
        if let Stamper::Queries(queries) = &probe.stamper {
            match queries.submitted(cmd, list) {
                Some(queries::Read::Host) => {
                    let _ = probe.closed.send(Closed { list, cmd: cmd as u64, deep: false, bank: 0, chunks: Vec::new(), total: 0, at: Instant::now() });
                }
                Some(queries::Read::Copy(id, count)) => {
                    copied(list, id, count);
                    return Some(id);
                }
                None => {}
            }
        }
        Some(list)
    }).collect();
    let kind = probe.families.get(family as usize).copied().unwrap_or(QueueKind::Graphics);
    let (queue_id, fresh) = {
        let mut queues = probe.queues.lock().unwrap_or_else(|e| e.into_inner());
        let known = queues.len() as u64 + 1;
        match queues.get(&queue) {
            Some(&id) => (id, false),
            None => {
                queues.insert(queue, known);
                (known, true)
            }
        }
    };
    if fresh {
        pengvin_probe::emit!(Queue { id: queue_id, kind, family, index });
    }
    let id = pengvin_probe::id();
    pengvin_probe::emit!(Submit { id, queue: queue_id, frame: crate::frame::current() }, &ids);
    for (semaphore, value, stages, signal) in semaphores {
        pengvin_probe::emit!(Semaphore { submit: id, semaphore, value, stages, signal });
    }
}

const MAX_CALIBRATION_DEVIATION_NS: u64 = 100_000;

fn sample_calibrated(device: VkDevice, calibrated: GetCalibratedTimestamps) -> Option<(u64, u64)> {
    let infos = [DEVICE, MONOTONIC_RAW].map(|time_domain| CalibratedTimestampInfo {
        s_type: CALIBRATED_TIMESTAMP_INFO,
        p_next: std::ptr::null(),
        time_domain,
    });
    let (mut stamps, mut deviation) = ([0u64; 2], 0u64);
    let result = unsafe { calibrated(device, 2, infos.as_ptr(), stamps.as_mut_ptr(), &mut deviation) };
    (result == 0 && deviation <= MAX_CALIBRATION_DEVIATION_NS).then_some((stamps[0], stamps[1]))
}

fn calibrate(probe: &Probe) {
    if let Some((ticks, at)) = sample_calibrated(probe.device, probe.calibrated) {
        pengvin_probe::emit!(Clock { ticks, at, period_fs: probe.period_fs });
    }
}

fn slot(probe: &Probe, chunks: &[u32], index: u32, words: u32) -> Option<*mut u64> {
    let Stamper::Driver { stamps, .. } = &probe.stamper else { return None };
    let each = CHUNK / words;
    let chunk = *chunks.get((index / each) as usize)?;
    let (buffer, first) = stamps.chunk(chunk);
    Some(unsafe { buffer.mapped.cast::<u64>().add(first + ((index % each) * words) as usize) })
}

const SLOT_READ: usize = card_at(CARD.len()) as usize;

fn counted(list: u64, index: u32, bank: u32, before: &[u64; SLOT_READ], after: &[u64; SLOT_READ]) {
    let delta = |word: usize| after[word].checked_sub(before[word]).filter(|&count| count <= 1 << 40);
    for at in 0..DEEP_COUNTS as usize {
        if let (Some(count), Some(counted)) = (delta(1 + at), Counted::from_value(at as u64))
            && count > 0
        {
            pengvin_probe::emit!(CardCounts { list, index, counted, count });
        }
    }
    let mut totals = [0u64; Counted::NAMES.len()];
    let sampled = |slot: &CardSlot| slot.banks & (1 << bank) != 0;
    for (at, slot) in CARD.iter().enumerate().filter(|(_, slot)| sampled(slot)) {
        let first = card_at(at) as usize;
        let end = first + slot.room as usize;
        let deltas = (first..end).filter_map(delta);
        let total = &mut totals[slot.counted as usize];
        if slot.counted.summed() {
            *total += deltas.sum::<u64>();
        } else {
            *total = (*total).max(deltas.max().unwrap_or(0));
        }
    }
    for slot in CARD {
        let counted = slot.counted;
        let count = std::mem::take(&mut totals[counted as usize]);
        if count > 0 {
            pengvin_probe::emit!(CardCounts { list, index, counted, count });
        }
    }
}

fn read_deep(probe: &Probe, list: &Closed, starts: &mut Vec<u64>) {
    let mut pair = [[0u64; SLOT_READ]; 2];
    starts.clear();
    for index in 0..list.total {
        let Some(at) = slot(probe, &list.chunks, index, DEEP_WORDS) else { return };
        let current = index as usize & 1;
        for (i, word) in pair[current].iter_mut().enumerate() {
            *word = unsafe { at.add(i).read_volatile() };
        }
        if index != 0 {
            let before = &pair[1 - current];
            starts.push(before[DEEP_START as usize]);
            counted(list.list, index - 1, list.bank, before, &pair[current]);
        }
    }
    pengvin_probe::emit!(Starts { list: list.list, first: 0 }, starts);
}

fn read(closed: Receiver<Closed>) {
    crate::topology::pin_background_worker();
    pengvin_probe::enter("pengvin-card-stamps");
    let Some(probe) = PROBE.wait() else { return };
    let mut calibrated: Option<Instant> = None;
    let mut waiting: Vec<Closed> = Vec::new();
    let mut ticks = Vec::new();
    let mut starts = Vec::new();
    let mut kept: VecDeque<Vec<u32>> = VecDeque::new();
    loop {
        std::thread::sleep(POLL);
        let running = probe.running.lock().unwrap_or_else(|e| e.into_inner());
        if !*running {
            return;
        }
        if calibrated.is_none_or(|at| at.elapsed() >= CALIBRATE) {
            calibrate(probe);
            calibrated = Some(Instant::now());
        }
        waiting.extend(closed.try_iter());
        let mut unrun = 0u64;
        waiting.retain_mut(|list| {
            if let Stamper::Queries(queries) = &probe.stamper {
                return queries.pending(list.cmd, list.list, list.at.elapsed() >= NEVER_RAN);
            }
            let words = if list.deep { DEEP_WORDS } else { 1 };
            let read = |index: u32| slot(probe, &list.chunks, index, words).map_or(0, |at| unsafe { at.read_volatile() });
            if read(list.total - 1) == 0 {
                if list.at.elapsed() < NEVER_RAN {
                    return true;
                }
                unrun += 1;
                kept.push_back(std::mem::take(&mut list.chunks));
                return false;
            }
            ticks.clear();
            ticks.extend((0..list.total).map(|index| {
                if list.deep && let Some(at) = slot(probe, &list.chunks, index, words) {
                    let end = unsafe { at.add(pengvin_probe::facts::DEEP_END as usize).read_volatile() };
                    if end != 0 { return end; }
                }
                read(index)
            }));
            pengvin_probe::emit!(Stamps { list: list.list, first: 0 }, &ticks);
            if list.deep && list.total > 1 {
                read_deep(probe, list, &mut starts);
            }
            kept.push_back(std::mem::take(&mut list.chunks));
            false
        });
        if !kept.is_empty() && let Stamper::Driver { stamps, .. } = &probe.stamper {
            let mut free = stamps.free.lock().unwrap_or_else(|e| e.into_inner());
            if free.available.len() < (free.total - PER_BUFFER / 2) as usize {
                while free.available.len() < (free.total - PER_BUFFER / 4) as usize
                    && let Some(chunks) = kept.pop_front()
                {
                    free.available.extend(chunks);
                }
            }
        }
        if unrun > 0 {
            pengvin_probe::count!("card: lists closed and never run", unrun);
        }
    }
}
