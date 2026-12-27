use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use ash::vk::{
    self, Handle, LatencyMarkerNV as Marker, LatencySleepInfoNV, LatencySleepModeInfoNV, LatencySubmissionPresentIdNV,
    LatencySurfaceCapabilitiesNV, PresentModeKHR, SetLatencyMarkerInfoNV, SwapchainLatencyCreateInfoNV,
};
use pengvin_probe::{Mutex, MutexGuard};

use super::context::VkContext;
use super::ffi::*;

pengvin_core::switch!(
    pub(super) LOW_LATENCY = "dev.gpu.reflex", Nvidia, Launch,
    "Offers NVIDIA Reflex and makes the swapchain for it, as Proton does."
);

const MOST_SLEEP_NS: u64 = 100_000_000;
const LATE_MOST: u32 = 8;
const IDS_A_FRAME: u64 = 16;

type SetMode = unsafe extern "system" fn(VkDevice, VkSwapchainKHR, *const LatencySleepModeInfoNV<'_>) -> VkResult;
type Sleep = unsafe extern "system" fn(VkDevice, VkSwapchainKHR, *const LatencySleepInfoNV<'_>) -> VkResult;
type SetMarker = unsafe extern "system" fn(VkDevice, VkSwapchainKHR, *const SetLatencyMarkerInfoNV<'_>);

struct Driver {
    device: VkDevice,
    set_mode: SetMode,
    sleep: Sleep,
    set_marker: SetMarker,
    woken: VkSemaphore,
}

struct Chain {
    swapchain: VkSwapchainKHR,
    interval_us: Option<u32>,
    asked: u64,
    late: u32,
}

static DRIVER: OnceLock<Option<Driver>> = OnceLock::new();
static CHAIN: Mutex<Chain> = Mutex::new(Chain { swapchain: VK_NULL_HANDLE, interval_us: None, asked: 0, late: 0 });
static ACTIVE: AtomicBool = AtomicBool::new(false);
static BEGUN: AtomicU64 = AtomicU64::new(0);
static SENDING: AtomicU64 = AtomicU64::new(0);
static SENT: AtomicU64 = AtomicU64::new(0);

fn chain() -> MutexGuard<'static, Chain> {
    CHAIN.lock().unwrap_or_else(|e| e.into_inner())
}

fn driver(ctx: &'static VkContext) -> Option<&'static Driver> {
    if !ctx.extensions.low_latency {
        return None;
    }
    DRIVER
        .get_or_init(|| {
            let get = ctx.inst.get_device_proc_addr;
            unsafe {
                Some(Driver {
                    device: ctx.device,
                    set_mode: load_device_fn(get, ctx.device, c"vkSetLatencySleepModeNV")?,
                    sleep: load_device_fn(get, ctx.device, c"vkLatencySleepNV")?,
                    set_marker: load_device_fn(get, ctx.device, c"vkSetLatencyMarkerNV")?,
                    woken: ctx.create_timeline_semaphore(0).ok()?,
                })
            }
        })
        .as_ref()
}

pub fn offered() -> bool {
    crate::console_side::context().and_then(driver).is_some()
}

pub(super) fn create_info(ctx: &'static VkContext, surface: VkSurfaceKHR, mode: u32) -> Option<SwapchainLatencyCreateInfoNV<'static>> {
    driver(ctx)?;
    let get = ctx.inst.get_physical_device_surface_capabilities2_khr?;
    let mut modes = [PresentModeKHR::default(); 16];
    let mut latency = LatencySurfaceCapabilitiesNV::default().present_modes(&mut modes);
    let info = VkPhysicalDeviceSurfaceInfo2KHR {
        sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR,
        pNext: std::ptr::null(),
        surface,
    };
    let mut caps = VkSurfaceCapabilities2KHR {
        sType: VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR,
        pNext: (&raw mut latency).cast(),
        surfaceCapabilities: unsafe { std::mem::zeroed() },
    };
    let queried = unsafe { get(ctx.physical_device, &info, &mut caps) };
    let count = (latency.present_mode_count as usize).min(modes.len());
    let modes: Vec<i32> = modes[..count].iter().map(|served| served.as_raw()).collect();
    let serves = queried == VK_SUCCESS && modes.contains(&(mode as i32));
    if !serves {
        tracing::info!(queried, mode, ?modes, "NVIDIA Reflex does not serve this present mode");
    }
    serves.then(|| SwapchainLatencyCreateInfoNV::default().latency_mode_enable(true))
}

pub(super) fn swapchain(made: VkSwapchainKHR) {
    let mut chain = chain();
    (chain.swapchain, chain.interval_us, chain.late) = (made, None, 0);
}

fn set_mode(driver: &Driver, swapchain: VkSwapchainKHR, interval_us: Option<u32>) -> bool {
    let info = LatencySleepModeInfoNV::default()
        .low_latency_mode(interval_us.is_some())
        .low_latency_boost(false)
        .minimum_interval_us(interval_us.unwrap_or(0));
    unsafe { (driver.set_mode)(driver.device, swapchain, &info) == VK_SUCCESS }
}

fn mark(marker: Marker, frame: u64) {
    let Some(Some(driver)) = DRIVER.get() else { return };
    let info = SetLatencyMarkerInfoNV::default().present_id(frame * IDS_A_FRAME).marker(marker);
    let chain = chain();
    if chain.swapchain != VK_NULL_HANDLE {
        unsafe { (driver.set_marker)(driver.device, chain.swapchain, &info) };
    }
}

fn active() -> bool {
    ACTIVE.load(Ordering::Acquire)
}

pub(super) fn input(ctx: &'static VkContext, frame: u64, interval_ns: u64) -> bool {
    let Some(driver) = driver(ctx) else { return false };
    let interval_us = u32::try_from(interval_ns / 1000).unwrap_or(u32::MAX);
    let asked = {
        let mut chain = chain();
        if chain.swapchain == VK_NULL_HANDLE || chain.late >= LATE_MOST {
            return false;
        }
        if chain.interval_us != Some(interval_us) {
            if !set_mode(driver, chain.swapchain, Some(interval_us)) {
                return false;
            }
            chain.interval_us = Some(interval_us);
        }
        chain.asked += 1;
        let info = LatencySleepInfoNV::default().signal_semaphore(vk::Semaphore::from_raw(driver.woken)).value(chain.asked);
        if unsafe { (driver.sleep)(driver.device, chain.swapchain, &info) } != VK_SUCCESS {
            return false;
        }
        chain.asked
    };
    let woken = matches!(ctx.wait_timeline(driver.woken, asked, MOST_SLEEP_NS), Ok(true));
    {
        let mut chain = chain();
        chain.late = if woken { 0 } else { chain.late + 1 };
        if chain.late == LATE_MOST {
            tracing::warn!("NVIDIA Reflex stopped answering: frames begin present-timed until the swapchain is made again");
        }
    }
    BEGUN.store(frame, Ordering::Relaxed);
    if !ACTIVE.swap(true, Ordering::AcqRel) {
        tracing::info!(interval_us, "NVIDIA Reflex on (display.frame_start)");
    }
    mark(Marker::SIMULATION_START, frame);
    mark(Marker::INPUT_SAMPLE, frame);
    true
}

pub(crate) fn simulated() {
    if active() {
        mark(Marker::SIMULATION_END, BEGUN.load(Ordering::Relaxed));
    }
}

pub(super) fn leave() {
    if !active() || !ACTIVE.swap(false, Ordering::AcqRel) {
        return;
    }
    let mut chain = chain();
    if let Some(Some(driver)) = DRIVER.get()
        && chain.swapchain != VK_NULL_HANDLE
    {
        set_mode(driver, chain.swapchain, None);
    }
    chain.interval_us = None;
    tracing::info!("NVIDIA Reflex off (display.frame_start)");
}

pub(super) fn submission() -> Option<LatencySubmissionPresentIdNV<'static>> {
    let frame = SENDING.load(Ordering::Relaxed);
    if !active() || frame == 0 {
        return None;
    }
    if SENT.swap(frame, Ordering::Relaxed) != frame {
        mark(Marker::RENDERSUBMIT_START, frame);
    }
    Some(LatencySubmissionPresentIdNV::default().present_id(frame * IDS_A_FRAME))
}

pub(super) fn present_id(frame: u64) -> u64 {
    if active() { super::shown::next_id_from(frame * IDS_A_FRAME) } else { super::shown::next_id() }
}

pub(super) fn present(frame: u64) {
    if active() {
        mark(Marker::RENDERSUBMIT_END, frame);
        mark(Marker::PRESENT_START, frame);
    }
}

pub(super) fn present_done(frame: u64) {
    if active() {
        mark(Marker::PRESENT_END, frame);
    }
    SENDING.store(frame + 1, Ordering::Relaxed);
}
