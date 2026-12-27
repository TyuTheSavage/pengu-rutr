use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use pengvin_core::gpu;

use super::{Asked, GRAIN, Migration, Page, Pick, RECENT_TICKS, RESIDENCY_STEP, UNHURRIED_BATCH};
use crate::d3d12x::accounts::{BudgetSample, device_pci_pdev};
use crate::vk::ffi::{VK_DRIVER_ID_MESA_NVK, VK_SUCCESS, VkDevice, VkResult, load_device_fn};
use crate::vk::sent::idle;

pengvin_core::switch!(VM_REFS = "dev.gpu.vm_refs", Nvk, Launch,
    "Keeps page tables when a replacement covers the same addresses with the same page sizes.");
pengvin_core::switch!(RAM_IN_L2 = "dev.gpu.ram_in_l2", Nvk, Launch,
    "Keeps the title's memory that is in RAM in the card's own cache during a job. Off, each read of it crosses the PCIe bus.");
pengvin_core::switch!(VM_HEAT = "dev.gpu.vm_heat", Nvk, Live,
    "Protects frequently read pages and replaces cold ones before the card runs out of room.");
pengvin_core::switch!(VM_PREFETCH = "dev.gpu.vm_prefetch", Nvk, Live,
    "Brings the next pages of a stream to the card while there is spare room.");
pengvin_core::switch!(VM_PRESSURE = "dev.gpu.vm_pressure", Nvk, Live,
    "Leaves room for the next wave of uploads and limits moves when RAM is low.");
pengvin_core::switch!(VM_PACING = "dev.gpu.vm_pacing", Nvk, Live,
    "Sizes transfers on a busy card to the speed of its PCIe link.");

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
const COPY_US: u64 = 400;

pub(super) fn keep_refs(ctx: &crate::vk::VkContext, door: &crate::vk::provider::Provider) -> bool {
    VM_REFS.on() && ctx.driver_id == VK_DRIVER_ID_MESA_NVK
        && door.drm_fd().is_some_and(pengvin_linux::drm::nouveau_keep_page_tables)
}

pub(super) fn keep_ram_in_l2(ctx: &crate::vk::VkContext, door: &crate::vk::provider::Provider) -> bool {
    RAM_IN_L2.on() && ctx.driver_id == VK_DRIVER_ID_MESA_NVK
        && door.drm_fd().is_some_and(pengvin_linux::drm::nouveau_keep_ram_in_l2)
}

pub fn reused_bytes() -> Option<u64> {
    let um = super::initialized()?;
    if !um.refs {
        return None;
    }
    pengvin_linux::drm::nouveau_reused_bytes(um.door.drm_fd()?)
}

pub fn stray_bytes() -> Option<u64> {
    let um = super::initialized().filter(|_| super::arena::on_nvk())?;
    pengvin_linux::drm::nouveau_stray_bytes(um.door.drm_fd()?)
}

fn link_bytes() -> Option<u64> {
    let slot = device_pci_pdev()?;
    let device = std::fs::canonicalize(format!("/sys/bus/pci/devices/{slot}")).ok()?;
    let speed = |end: &std::path::Path| {
        let text = std::fs::read_to_string(end.join("max_link_speed")).ok()?;
        let gt = text.split_whitespace().next()?.parse::<f64>().ok()?;
        (gt.is_finite() && gt > 0.0).then_some(gt)
    };
    gpu::pcie_ends(&device)
        .into_iter()
        .filter_map(|(end, lanes, _)| {
            let gt = speed(&end)?;
            let gt = end.parent().and_then(speed).map_or(gt, |parent| parent.min(gt));
            Some((gt * f64::from(lanes) * 100_000_000.0) as u64)
        })
        .min()
}

#[derive(Clone, Copy, Default)]
pub(super) struct Policy {
    pub heat: bool,
    pub pacing: bool,
    pressure: bool,
    ahead: usize,
    min_hits: u32,
    cold: u32,
    batch: usize,
    reserve: u64,
}

impl Policy {
    pub(super) fn current() -> Self {
        static LINK: OnceLock<u64> = OnceLock::new();
        let (heat, prefetch, pressure, pacing) = (VM_HEAT.on(), VM_PREFETCH.on(), VM_PRESSURE.on(), VM_PACING.on());
        if !(heat || prefetch || pressure || pacing) {
            return Self::default();
        }
        let Some(plan) = gpu::nvidia::plan().filter(|p| p.sm >= 75 && super::arena::on_nvk()) else {
            return Self::default();
        };
        let link = *LINK.get_or_init(|| link_bytes().unwrap_or(12_500_000_000));
        let transfer = (link.saturating_mul(COPY_US) / 1_000_000).max(GRAIN);
        let batch = (transfer / GRAIN).clamp(1, UNHURRIED_BATCH as u64) as usize;
        let ahead = if prefetch {
            let share = (plan.vram_bytes / 1024).clamp(GRAIN, 16 * MIB);
            (transfer.min(share).min(plan.l2_bytes.max(GRAIN)) / GRAIN) as usize
        } else {
            0
        };
        let slow_link = plan.bandwidth_bps > link.saturating_mul(32);
        let small = plan.vram_bytes < 11 * GIB;
        let min_hits = 3 + u32::from(small) + u32::from(slow_link);
        let cold = if small { 6 } else { 10 } + 2 * u32::from(slow_link);
        let reserve = (plan.vram_bytes / 128).clamp(32 * MIB, 2 * RESIDENCY_STEP);
        Self { heat, pacing, pressure, ahead, min_hits, cold, batch, reserve }
    }

    pub(super) fn ordered(self) -> bool {
        self.heat || self.ahead != 0
    }

    pub(super) fn prefetch_limit(self) -> u64 {
        self.ahead as u64 * GRAIN
    }

    pub(super) fn busy_batch(self) -> usize {
        if self.pacing { self.batch } else { UNHURRIED_BATCH }
    }

    pub(super) fn priority(self, page: &Page, tick: u32) -> i8 {
        let plain = page.activity.priority(tick, page.last);
        if !self.heat || plain <= 0 {
            return plain;
        }
        let history = page.activity.at(tick);
        let recent = history.gpu & 0xff;
        let mut score = history.gpu.count_ones() + 3 * recent.count_ones();
        if recent != 0 {
            let age = recent.trailing_zeros();
            let hits = history.gpu >> age;
            let period = age + 1;
            if period > 1 && hits & (1 << period) != 0 && hits & (1 << (2 * period)) != 0 {
                score += self.min_hits;
            }
        }
        if history.gpu.count_ones() < self.min_hits && history.writes & 0xff != 0 {
            score = score.min(1);
        }
        score as i8
    }

    pub(super) fn follows(self, pages: &[Page], index: usize, tick: u32) -> bool {
        if self.ahead == 0 || index < 2 {
            return false;
        }
        let here = &pages[index];
        let activity = here.activity.at(tick);
        if activity.gpu != 0 || activity.writes != 0 || tick.wrapping_sub(here.last) <= RECENT_TICKS
            || (here.how != Asked::Never && tick.wrapping_sub(here.asked) <= RECENT_TICKS)
        {
            return false;
        }
        for i in (index.saturating_sub(self.ahead).max(1)..index).rev() {
            let next = &pages[i];
            if next.gone || next.moving {
                break;
            }
            let recent = next.activity.at(tick);
            if recent.writes & 3 != 0 {
                break;
            }
            if recent.gpu & 1 != 0 {
                let previous = &pages[i - 1];
                let prior = previous.activity.at(tick);
                return !previous.gone && !previous.moving && recent.gpu & 0b110 == 0
                    && prior.writes & 0b111 == 0 && prior.gpu & 0b110 != 0;
            }
        }
        false
    }

    pub(super) fn replace(self, tick: u32, candidate: &Pick, victim: &Pick, page: &Page, old: &Page) -> bool {
        if candidate.class != 1 || victim.class != 1 || candidate.forecast || page.moving || old.moving {
            return false;
        }
        let age = tick.wrapping_sub(victim.last);
        let recent = page.activity.at(tick);
        age >= self.cold && recent.gpu & 3 != 0 && (recent.gpu & 0xff).count_ones() >= self.min_hits
            && candidate.priority >= victim.priority.saturating_add(8)
            && (page.how == Asked::Never || tick.wrapping_sub(page.asked) > RECENT_TICKS)
            && (old.forecast || old.how == Asked::Never || tick.wrapping_sub(old.asked) > RECENT_TICKS)
    }
}

#[derive(Default)]
pub(super) struct Pressure {
    open: Option<u64>,
    fall: u64,
}

impl Pressure {
    pub(super) fn adjust(
        &mut self, policy: Policy, migration: &mut Migration, sample: BudgetSample, free: u64, ours: u64,
    ) -> i64 {
        let room = sample.ram_side_last_room();
        if !policy.pressure {
            *self = Self::default();
            return room;
        }
        let open = free.saturating_add(ours);
        let fall = self.open.replace(open).unwrap_or(open).saturating_sub(open);
        let ahead = fall.min(self.fall).max(sample.evicted_vram).min(policy.reserve);
        self.fall = fall;
        if ahead != 0 {
            let target = migration.reserve.saturating_add(ahead);
            let least = migration.settled.saturating_sub(migration.held);
            migration.settled = migration.settled.min(free);
            migration.held = migration.settled.saturating_sub(least);
            migration.reserve = target;
            migration.keep_free = migration.keep_free.saturating_add(ahead);
            migration.trim |= free < target + RESIDENCY_STEP;
            pengvin_probe::tally!("nvk residency: bytes held ahead of pressure", ahead);
        }
        let host = pengvin_linux::mem::available().min(i64::MAX as usize) as i64;
        let floor = if migration.urgent { GIB / 4 } else { GIB };
        room.min((host - floor as i64).max(0))
    }
}

#[derive(Default, Clone, Copy, Debug)]
#[repr(C)]
pub struct PageWork {
    pub batches: u64,
    pub retained_bytes: u64,
    pub joined: u64,
    pub restored: u64,
    pub maps: u64,
    pub eligible_2m: u64,
    pub eligible_64k: u64,
    pub eligible_4k: u64,
}

pub fn page_work() -> Option<PageWork> {
    type Get = unsafe extern "system" fn(VkDevice, u32, *mut PageWork) -> VkResult;
    let ctx = crate::console_side::context()?;
    if ctx.driver_id != VK_DRIVER_ID_MESA_NVK {
        return None;
    }
    static GET: OnceLock<Option<Get>> = OnceLock::new();
    let get = (*GET.get_or_init(|| unsafe {
        load_device_fn::<Get>(ctx.inst.get_device_proc_addr, ctx.device, c"vkGetNvkPageWorkPENGVIN")
    }))?;
    let mut work = PageWork::default();
    let result = unsafe { get(ctx.device, size_of::<PageWork>() as u32, &mut work) };
    (result == VK_SUCCESS).then_some(work)
}

#[derive(Default, Clone, Copy, Debug)]
pub struct Traffic {
    pub to_card: u64,
    pub to_ram: u64,
    pub prefetched: u64,
    pub hit: u64,
    pub wait_us: u64,
    pub held_us: u64,
    pub refused: u64,
}

static TO_CARD: AtomicU64 = AtomicU64::new(0);
static TO_RAM: AtomicU64 = AtomicU64::new(0);
static PREFETCHED: AtomicU64 = AtomicU64::new(0);
static HIT: AtomicU64 = AtomicU64::new(0);
static WAIT_US: AtomicU64 = AtomicU64::new(0);
static HELD_US: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);

pub fn traffic() -> Traffic {
    Traffic {
        to_card: TO_CARD.load(Relaxed),
        to_ram: TO_RAM.load(Relaxed),
        prefetched: PREFETCHED.load(Relaxed),
        hit: HIT.load(Relaxed),
        wait_us: WAIT_US.load(Relaxed),
        held_us: HELD_US.load(Relaxed),
        refused: REFUSED.load(Relaxed),
    }
}

pub(super) fn moved(card: bool, bytes: u64, predicted: bool) {
    if card {
        TO_CARD.fetch_add(bytes, Relaxed);
        if predicted {
            PREFETCHED.fetch_add(bytes, Relaxed);
        }
    } else {
        TO_RAM.fetch_add(bytes, Relaxed);
    }
}

pub(super) fn read(bytes: u64) {
    HIT.fetch_add(bytes, Relaxed);
}

pub(super) fn waited(us: u64) {
    WAIT_US.fetch_add(us, Relaxed);
    let now = crate::frame::monotonic_ns();
    idle::did(idle::What::Moves, now.saturating_sub(1_000 * us), now);
}

pub(super) fn held(us: u64) {
    HELD_US.fetch_add(us, Relaxed);
}

pub(super) fn refused(bytes: u64) {
    REFUSED.fetch_add(bytes, Relaxed);
}
