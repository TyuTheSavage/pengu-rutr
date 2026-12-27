use std::sync::{Mutex, OnceLock};

use crate::vk::ffi::{VK_DRIVER_ID_MESA_NVK, VK_SUCCESS, VkCommandBuffer, VkResult, load_device_fn};
use crate::vk::{Submission, VkContext};

#[derive(Clone, Copy, Debug, Default)]
pub struct Counters {
    pub lists: u64,
    pub launches: u64,
    pub compiled: u64,
    pub indirect: u64,
    pub chained: u64,
    pub barriers: u64,
    pub deferred: u64,
    pub idle_waits: u64,
    pub shader_flushes: u64,
    pub constant_invalidates: u64,
    pub sked_invalidates: u64,
    pub mme_fences: u64,
    pub host_fences: u64,
    pub skipped_draws: u64,
}

impl Counters {
    const NONE: Self = Self {
        lists: 0,
        launches: 0,
        compiled: 0,
        indirect: 0,
        chained: 0,
        barriers: 0,
        deferred: 0,
        idle_waits: 0,
        shader_flushes: 0,
        constant_invalidates: 0,
        sked_invalidates: 0,
        mme_fences: 0,
        host_fences: 0,
        skipped_draws: 0,
    };
}

const FIELDS: usize = 13;
type Get = unsafe extern "system" fn(VkCommandBuffer, u32, *mut u32) -> VkResult;

#[derive(Default)]
pub(super) struct Batch {
    lists: u64,
    values: [u64; FIELDS],
}

static TOTAL: OnceLock<Mutex<Batch>> = OnceLock::new();

pub fn snapshot() -> Counters {
    let total = TOTAL.get_or_init(Mutex::default).lock().unwrap_or_else(|e| e.into_inner());
    let [launches, compiled, indirect, chained, barriers, deferred, idle_waits, shader_flushes,
        constant_invalidates, sked_invalidates, mme_fences, host_fences, skipped_draws] = total.values;
    Counters {
        lists: total.lists,
        launches,
        compiled,
        indirect,
        chained,
        barriers,
        deferred,
        idle_waits,
        shader_flushes,
        constant_invalidates,
        sked_invalidates,
        mme_fences,
        host_fences,
        skipped_draws,
    }
}

pub(super) fn measure() {
    use pengvin_core::measurement::metric;
    if metric("nvk.idle_waits").is_none() {
        return;
    }
    static LAST: Mutex<Counters> = Mutex::new(Counters::NONE);
    let now = snapshot();
    let was = std::mem::replace(&mut *LAST.lock().unwrap_or_else(|e| e.into_inner()), now);
    for (name, now, was) in [
        ("nvk.lists", now.lists, was.lists),
        ("nvk.launches", now.launches, was.launches),
        ("nvk.indirect", now.indirect, was.indirect),
        ("nvk.chained", now.chained, was.chained),
        ("nvk.barriers", now.barriers, was.barriers),
        ("nvk.deferred", now.deferred, was.deferred),
        ("nvk.idle_waits", now.idle_waits, was.idle_waits),
        ("nvk.shader_flushes", now.shader_flushes, was.shader_flushes),
        ("nvk.constant_invalidates", now.constant_invalidates, was.constant_invalidates),
        ("nvk.sked_invalidates", now.sked_invalidates, was.sked_invalidates),
        ("nvk.mme_fences", now.mme_fences, was.mme_fences),
        ("nvk.host_fences", now.host_fences, was.host_fences),
    ] {
        if let Some(metric) = metric(name) {
            metric.record(now.saturating_sub(was) as f64);
        }
    }
}

fn getter(ctx: &'static VkContext) -> Option<Get> {
    static GET: OnceLock<Option<Get>> = OnceLock::new();
    if ctx.driver_id != VK_DRIVER_ID_MESA_NVK {
        return None;
    }
    *GET.get_or_init(|| unsafe {
        load_device_fn(ctx.inst.get_device_proc_addr, ctx.device, c"vkGetNvkCommandStatsPENGVIN")
    })
}

fn list(get: Get, cmd: VkCommandBuffer) -> Option<[u32; FIELDS]> {
    let mut values = [0u32; FIELDS];
    let cmd = crate::vk::tape::driver(cmd);
    let size = std::mem::size_of_val(&values) as u32;
    (unsafe { get(cmd, size, values.as_mut_ptr()) } == VK_SUCCESS).then_some(values)
}

pub(super) fn order_replays(ctx: &'static VkContext, cmds: &[VkCommandBuffer]) {
    let Some(get) = getter(ctx) else { return };
    for &cmd in cmds {
        if let Some([_, _, indirect, chained, ..]) = list(get, cmd)
            && (indirect != 0 || chained != 0)
        {
            super::sync::clock_query_recorded(cmd);
        }
    }
}

pub(super) fn read(ctx: &'static VkContext, batches: &[Submission<'_>]) -> Option<Batch> {
    TOTAL.get()?;
    let get = getter(ctx)?;
    let mut batch = Batch::default();
    for cmd in batches.iter().flat_map(|b| b.cmds) {
        if let Some(values) = list(get, cmd.commandBuffer) {
            batch.lists += 1;
            for (sum, value) in batch.values.iter_mut().zip(values) {
                *sum += u64::from(value);
            }
        }
    }
    (batch.lists != 0).then_some(batch)
}

impl Batch {
    pub(super) fn sent(self) {
        let mut total = TOTAL.get().unwrap().lock().unwrap_or_else(|e| e.into_inner());
        total.lists += self.lists;
        for (sum, value) in total.values.iter_mut().zip(self.values) {
            *sum += value;
        }
    }
}
