use std::sync::LazyLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use super::context::VkContext;
use super::ffi::{VK_DRIVER_ID_MESA_NVK, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT, VK_SUCCESS, VkDevice, VkMemoryHeap, VkResult, load_device_fn};

pengvin_core::switch!(DRIVER_STALLS = "dev.gpu.driver_stalls", Nvidia, Live,
    "Says every ten seconds how long the driver kept the threads that begin, end and send command buffers, the least the card had free in a long one, and how much of the card's memory the CPU read or came to write.", tool);

const LONG: Duration = Duration::from_millis(5);
const SAY: Duration = Duration::from_secs(10);

#[derive(Clone, Copy)]
pub enum Call {
    Begin,
    End,
    Submit,
}

struct Kept {
    calls: AtomicU64,
    all: AtomicU64,
    long: AtomicU64,
    most: AtomicU64,
}

impl Kept {
    const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            all: AtomicU64::new(0),
            long: AtomicU64::new(0),
            most: AtomicU64::new(0),
        }
    }

    fn note(&self, took: u64) {
        self.calls.fetch_add(1, Relaxed);
        self.all.fetch_add(took, Relaxed);
        self.most.fetch_max(took, Relaxed);
        if took >= LONG.as_nanos() as u64 {
            self.long.fetch_add(took, Relaxed);
        }
    }

    fn take(&self) -> [f64; 4] {
        let [calls, all, long, most] = [&self.calls, &self.all, &self.long, &self.most].map(|n| n.swap(0, Relaxed));
        [calls as f64, all as f64 / 1e6, long as f64 / 1e6, most as f64 / 1e6]
    }
}

static KEPT: [Kept; 3] = [const { Kept::new() }; 3];
static ALL: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static FREE: AtomicU64 = AtomicU64::new(u64::MAX);
static PAGES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static SAID: AtomicU64 = AtomicU64::new(0);
static START: LazyLock<Instant> = LazyLock::new(Instant::now);

#[inline]
pub fn timed<R>(call: Call, run: impl FnOnce() -> R) -> R {
    if !DRIVER_STALLS.on() {
        return run();
    }
    let from = Instant::now();
    let out = run();
    note(call, from);
    out
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct NvkScratch {
    pub pools: [u64; 2],
    pub in_ram: [u64; 2],
    pub retired: [u64; 2],
    pub retired_in_ram: [u64; 2],
    pub moves: [u64; 2],
    pub beside: bool,
}

pub fn nvk_scratch() -> Option<NvkScratch> {
    nvk_scratch_of(crate::console_side::context()?)
}

pub fn nvk_scratch_of(ctx: &VkContext) -> Option<NvkScratch> {
    type Get = unsafe extern "system" fn(VkDevice, u32, *mut NvkScratch) -> VkResult;
    if ctx.driver_id != VK_DRIVER_ID_MESA_NVK {
        return None;
    }
    let get = unsafe { load_device_fn::<Get>(ctx.inst.get_device_proc_addr, ctx.device, c"vkGetNvkShaderScratchPENGVIN") }?;
    let mut scratch = NvkScratch::default();
    let result = unsafe { get(ctx.device, size_of::<NvkScratch>() as u32, &mut scratch) };
    (result == VK_SUCCESS).then_some(scratch)
}

pub fn nvk_activity() -> Option<[u64; 8]> {
    type Get = unsafe extern "system" fn(VkDevice, u32, *mut u64) -> VkResult;
    let ctx = crate::console_side::context()?;
    if ctx.driver_id != VK_DRIVER_ID_MESA_NVK {
        return None;
    }
    let get = unsafe { load_device_fn::<Get>(ctx.inst.get_device_proc_addr, ctx.device, c"vkGetNvkActivityPENGVIN") }?;
    let mut events = [0; 8];
    let result = unsafe { get(ctx.device, size_of_val(&events) as u32, events.as_mut_ptr()) };
    (result == VK_SUCCESS).then_some(events)
}

#[derive(Default, Clone, Copy, Debug)]
#[repr(C)]
pub struct NvkResting {
    pub spans: u64,
    pub bytes: u64,
    pub peak_bytes: u64,
    pub rested: u64,
    pub returned: u64,
    pub early: u64,
}

pub fn nvk_resting() -> Option<NvkResting> {
    type Get = unsafe extern "system" fn(VkDevice, u32, *mut NvkResting) -> VkResult;
    let ctx = crate::console_side::context()?;
    if ctx.driver_id != VK_DRIVER_ID_MESA_NVK {
        return None;
    }
    let get = unsafe { load_device_fn::<Get>(ctx.inst.get_device_proc_addr, ctx.device, c"vkGetNvkRestingPENGVIN") }?;
    let mut resting = NvkResting::default();
    let result = unsafe { get(ctx.device, size_of::<NvkResting>() as u32, &mut resting) };
    (result == VK_SUCCESS).then_some(resting)
}

#[derive(Default, Clone, Copy, Debug)]
#[repr(C)]
pub struct NvkBindWaits {
    pub waited: u64,
    pub waited_ns: u64,
    pub longest_ns: u64,
    pub late: u64,
}

pub fn nvk_bind_waits() -> Option<NvkBindWaits> {
    type Get = unsafe extern "system" fn(VkDevice, u32, *mut NvkBindWaits) -> VkResult;
    let ctx = crate::console_side::context()?;
    if ctx.driver_id != VK_DRIVER_ID_MESA_NVK {
        return None;
    }
    let get = unsafe { load_device_fn::<Get>(ctx.inst.get_device_proc_addr, ctx.device, c"vkGetNvkBindWaitsPENGVIN") }?;
    let mut waits = NvkBindWaits::default();
    let result = unsafe { get(ctx.device, size_of::<NvkBindWaits>() as u32, &mut waits) };
    (result == VK_SUCCESS).then_some(waits)
}

#[derive(Default, Clone, Copy, Debug)]
#[repr(C)]
pub struct NvkStuckPass {
    pub pass: u32,
    pub awaited: u32,
    pub family: u32,
    pub awaited_family: u32,
    pub ended: u32,
    pub jobs: u32,
    state: u32,
}

impl NvkStuckPass {
    const CHAINED: u32 = 1;
    const NEVER_SENT: u32 = 2;
    const UNREAD: u32 = 3;

    pub fn waits(&self) -> bool {
        self.state != Self::NEVER_SENT
    }

    pub fn told(&self) -> String {
        let Self { pass, awaited, family, awaited_family, ended, jobs, state } = *self;
        match state {
            Self::NEVER_SENT => format!("pass {pass} on family {family} asked for pass {awaited}, which was never sent, and went ahead"),
            Self::UNREAD => format!("pass {pass} on family {family} waits for pass {awaited} on family {awaited_family}, whose end could not be read"),
            Self::CHAINED => format!("pass {pass} on family {family} is chained to pass {awaited}, {ended} of {jobs} parts ended"),
            _ => format!("pass {pass} on family {family} waits for pass {awaited} on family {awaited_family}, {ended} of {jobs} parts ended"),
        }
    }
}

pub fn nvk_stuck_passes() -> Vec<NvkStuckPass> {
    type Get = unsafe extern "system" fn(VkDevice, u32, *mut u32, *mut NvkStuckPass) -> VkResult;
    let Some(ctx) = crate::console_side::context().filter(|ctx| ctx.driver_id == VK_DRIVER_ID_MESA_NVK) else {
        return Vec::new();
    };
    let Some(get) = (unsafe { load_device_fn::<Get>(ctx.inst.get_device_proc_addr, ctx.device, c"vkGetNvkPassesPENGVIN") }) else {
        return Vec::new();
    };
    let mut passes = [NvkStuckPass::default(); 32];
    let mut count = passes.len() as u32;
    let result = unsafe { get(ctx.device, size_of::<NvkStuckPass>() as u32, &mut count, passes.as_mut_ptr()) };
    if result == VK_SUCCESS { passes[..count as usize].to_vec() } else { Vec::new() }
}

pub struct Timing(bool);

pub fn time_window() -> Timing {
    let temporary = !DRIVER_STALLS.on();
    if temporary {
        DRIVER_STALLS.flip(true);
    }
    Timing(temporary)
}

impl Drop for Timing {
    fn drop(&mut self) {
        if self.0 {
            DRIVER_STALLS.flip(false);
        }
    }
}

pub fn kept_ns() -> Option<[u64; 3]> {
    DRIVER_STALLS.on().then(|| ALL.each_ref().map(|all| all.load(Relaxed)))
}

fn note(call: Call, from: Instant) {
    let took = from.elapsed();
    KEPT[call as usize].note(took.as_nanos() as u64);
    ALL[call as usize].fetch_add(took.as_nanos() as u64, Relaxed);
    if took >= LONG
        && let Some(free) = free()
    {
        FREE.fetch_min(free, Relaxed);
    }
    let now = START.elapsed().as_nanos() as u64;
    let said = SAID.load(Relaxed);
    if now.saturating_sub(said) < SAY.as_nanos() as u64 || SAID.compare_exchange(said, now, Relaxed, Relaxed).is_err() {
        return;
    }
    let [begin, end, submit] = [&KEPT[0], &KEPT[1], &KEPT[2]].map(Kept::take);
    let free = FREE.swap(u64::MAX, Relaxed);
    let pages = pengvin_linux::mem::far::counts().map(|n| n as u64);
    let [pages_read, units_written] = [0, 1].map(|k| pages[k].saturating_sub(PAGES[k].swap(pages[k], Relaxed)));
    let told = |[calls, all, long, most]: [f64; 4]| format!("{calls} calls {all:.1} ms, {long:.1} in long ones, longest {most:.1}");
    tracing::info!(
        begin = told(begin),
        end = told(end),
        submit = told(submit),
        least_free_mib = ?(free != u64::MAX).then_some(free >> 20),
        pages_read,
        units_written,
        "time the driver kept our threads, in 10 s"
    );
}

fn free() -> Option<u64> {
    let ctx = crate::console_side::context()?;
    let properties = &ctx.memory_properties;
    let heaps: &[VkMemoryHeap] = &properties.memoryHeaps[..properties.memoryHeapCount as usize];
    let local = heaps.iter().enumerate().filter(|(_, heap)| heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT != 0);
    let (largest, _) = local.max_by_key(|(_, heap)| heap.size)?;
    ctx.measured_heap(largest as u32).map(|room| room.free)
}
