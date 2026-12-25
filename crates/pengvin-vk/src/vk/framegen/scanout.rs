use super::super::{
    context::VkContext,
    ffi::*,
    shown,
    swapchain::{SwapchainPresenter, present_timing},
};
use super::CTX;
use pengvin_probe::Mutex;
use pengvin_win32::vk_thunk::{SWAPCHAIN_HOOKS, SwapchainHooks};
use std::cell::Cell;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::ptr::null;

thread_local! {
    static CREATING: Cell<Option<(VkSurfaceKHR, bool)>> = const { Cell::new(None) };
}

struct Feedback {
    swapchain: VkSwapchainKHR,
    domains: Vec<(i32, u64)>,
    id: u64,
    anchor: PresentAnchor,
}

static FEEDBACK: Mutex<Option<Feedback>> = Mutex::new(None);

pub(super) fn creating<T>(
    ctx: &VkContext,
    surface: VkSurfaceKHR,
    shows_over: bool,
    pace: bool,
    make: impl FnOnce() -> T,
) -> T {
    SWAPCHAIN_HOOKS.get_or_init(|| SwapchainHooks {
        create,
        destroy,
        present,
        wait_idle,
        wait_device,
    });
    if !super::super::host::driver_lists_swapchain_images_by_use(ctx.driver_id) || !shows_over {
        return make();
    }
    let previous = CREATING.replace(Some((surface, pace)));
    let result = make();
    CREATING.set(previous);
    result
}

impl Feedback {
    fn new(ctx: &VkContext, swapchain: VkSwapchainKHR) -> Option<Self> {
        let domains = SwapchainPresenter::time_domains(ctx, swapchain).ok()?;
        let (_, id) = shown::asked_domain(shown::device_domains(ctx), &domains)?;
        SwapchainPresenter::timing_queue(ctx, swapchain).ok()?;
        Some(Self {
            swapchain,
            domains,
            id,
            anchor: PresentAnchor::new(),
        })
    }
}

unsafe fn create(device: usize, info: *const c_void, out: *mut u64) -> Option<i32> {
    let (surface, pace) = CREATING.get()?;
    let ctx = *CTX.get()?;
    let original = unsafe { info.cast::<VkSwapchainCreateInfoKHR>().as_ref() }?;
    if device != ctx.device || surface != original.surface || out.is_null() {
        return None;
    }
    let mut ci = VkSwapchainCreateInfoKHR { ..*original };
    let listed = VkSwapchainImagesListedByUsePENGVIN {
        sType: VK_STRUCTURE_TYPE_SWAPCHAIN_IMAGES_LISTED_BY_USE_PENGVIN,
        pNext: ci.pNext,
    };
    ci.pNext = (&raw const listed).cast();
    let mut timed = pace
        && ci.presentMode == VK_PRESENT_MODE_MAILBOX_KHR
        && ctx.dev.get_swapchain_time_domain_properties_ext.is_some();
    if timed {
        ci.flags |= VK_SWAPCHAIN_CREATE_PRESENT_TIMING_BIT_EXT;
    }
    let make = ctx.dev.create_swapchain_khr?;
    let mut res = unsafe { make(device, &ci, null(), out) };
    if matches!(
        res,
        VK_ERROR_INITIALIZATION_FAILED
            | VK_ERROR_FEATURE_NOT_PRESENT
            | VK_ERROR_FORMAT_NOT_SUPPORTED
    ) && timed
        && ci.oldSwapchain == VK_NULL_HANDLE
        && ci.flags != original.flags
    {
        ci.flags = original.flags;
        timed = false;
        res = unsafe { make(device, &ci, null(), out) };
    }
    if res == VK_SUCCESS {
        let feedback = if timed {
            Feedback::new(ctx, unsafe { *out })
        } else {
            None
        };
        tracing::info!(
            timing = feedback.is_some(),
            "RADV tracks AMD frame generation images by use"
        );
        *FEEDBACK.lock().unwrap_or_else(|e| e.into_inner()) = feedback;
    }
    Some(res)
}

fn destroy(device: usize, swapchain: u64) {
    if CTX.get().is_some_and(|ctx| ctx.device == device) {
        FEEDBACK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take_if(|f| f.swapchain == swapchain);
    }
}

fn wait_idle(queue: VkQueue) -> Option<VkResult> {
    let ctx = *CTX.get()?;
    let handle = ctx.queue_by_handle(queue)?;
    let q = handle.lock();
    Some(unsafe { (ctx.dev.queue_wait_idle)(*q) })
}

fn wait_device(device: VkDevice) -> Option<VkResult> {
    let ctx = *CTX.get()?;
    (ctx.device == device).then(|| ctx.wait_device())
}

fn schedule(ctx: &VkContext, sc: VkSwapchainKHR) -> Option<(u64, u64)> {
    let get = ctx.dev.get_past_presentation_timing_ext?;
    let mut guard = FEEDBACK.lock().unwrap_or_else(|e| e.into_inner());
    let f = guard.as_mut().filter(|f| f.swapchain == sc)?;
    shown::reports(ctx, get, sc, |kind, id, time| {
        let out = time.and_then(|t| shown::scanout_ns(ctx, sc, &f.domains, kind, id, t));
        f.anchor.record_scanout(out.unwrap_or_default());
    });
    if f.anchor.call_times.len() >= shown::TIMING_QUEUE as usize {
        return None;
    }
    let now = crate::frame::monotonic_ns();
    Some((f.id, now + f.anchor.compute_nudge_ns(now)))
}

unsafe fn present(queue: usize, info: *const c_void) -> Option<i32> {
    let ctx = *CTX.get()?;
    let pi = unsafe { info.cast::<VkPresentInfoKHR>().as_ref() }?;
    let send = ctx.dev.queue_present_khr?;
    let present = ctx.queue_by_handle(queue)?;
    let send = |pi: &VkPresentInfoKHR| {
        // MangoHud can submit on graphics inside the native present. Lock graphics
        // first, matching wait_device, and never lock an aliased queue twice.
        let _graphics = (super::order::active(ctx)
            && !ctx.is_graphics_queue(present.family(), present.index()))
            .then(|| ctx.graphics_queue().lock());
        let q = present.lock();
        unsafe { send(*q, pi) }
    };
    if pi.swapchainCount != 1 || pi.pSwapchains.is_null() {
        return Some(send(pi));
    }
    let sc = unsafe { *pi.pSwapchains };
    let Some((domain, deadline)) = schedule(ctx, sc) else {
        return Some(send(pi));
    };
    let timing = present_timing(None, domain, Some);
    let times = VkPresentTimingsInfoEXT {
        sType: VK_STRUCTURE_TYPE_PRESENT_TIMINGS_INFO_EXT,
        pNext: pi.pNext,
        swapchainCount: 1,
        pTimingInfos: &raw const timing,
    };
    let pi = VkPresentInfoKHR {
        pNext: (&raw const times).cast(),
        ..*pi
    };
    crate::pacing::sleep_until(deadline);
    let now = crate::frame::monotonic_ns();
    let res = send(&pi);
    if matches!(res, VK_SUCCESS | VK_SUBOPTIMAL_KHR) {
        let mut guard = FEEDBACK.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(f) = guard.as_mut().filter(|f| f.swapchain == sc) {
            f.anchor.record_call(now);
        }
    }
    Some(res)
}

struct PresentAnchor {
    last_out_ns: u64,
    step_ema_ns: f64,
    p2s_floor_ns: f64,
    call_times: VecDeque<u64>,
}

impl PresentAnchor {
    const DEFAULT_P2S_FLOOR_NS: f64 = 1_200_000.0;
    const MIN_STEP_FOR_NUDGE_NS: f64 = 8_500_000.0;
    const MAX_NUDGE_NS: u64 = 6_000_000;
    const MIN_NUDGE_NS: u64 = 200_000;
    const MAX_FRESH_GAP_NS: u64 = 50_000_000;

    const fn new() -> Self {
        Self {
            last_out_ns: 0,
            step_ema_ns: 0.0,
            p2s_floor_ns: Self::DEFAULT_P2S_FLOOR_NS,
            call_times: VecDeque::new(),
        }
    }

    fn record_call(&mut self, call_ns: u64) {
        self.call_times.push_back(call_ns);
    }

    fn record_scanout(&mut self, out_ns: u64) {
        let call_ns = self.call_times.pop_front();
        if out_ns == 0 || out_ns <= self.last_out_ns {
            return;
        }
        if let Some(cns) = call_ns
            && out_ns >= cns
            && out_ns - cns < 100_000_000
        {
            let p2s = (out_ns - cns) as f64;
            if p2s < self.p2s_floor_ns {
                self.p2s_floor_ns = self.p2s_floor_ns * 0.7 + p2s * 0.3;
            } else {
                self.p2s_floor_ns = self.p2s_floor_ns * 0.995 + p2s * 0.005;
            }
            self.p2s_floor_ns = self.p2s_floor_ns.clamp(600_000.0, 3_000_000.0);
        }
        if self.last_out_ns != 0 {
            let dt = out_ns - self.last_out_ns;
            if (4_000_000..=60_000_000).contains(&dt) {
                if self.step_ema_ns == 0.0 {
                    self.step_ema_ns = dt as f64;
                } else {
                    self.step_ema_ns = self.step_ema_ns * 0.875 + (dt as f64) * 0.125;
                }
            } else if dt > 120_000_000 {
                self.step_ema_ns = 0.0;
            }
        }
        self.last_out_ns = out_ns;
    }

    fn compute_nudge_ns(&self, now_ns: u64) -> u64 {
        if self.last_out_ns == 0
            || self.step_ema_ns < Self::MIN_STEP_FOR_NUDGE_NS
            || now_ns < self.last_out_ns
            || now_ns - self.last_out_ns >= Self::MAX_FRESH_GAP_NS
        {
            return 0;
        }
        let elapsed = (now_ns - self.last_out_ns) as f64;
        let target_elapsed = (self.step_ema_ns * 0.98 - self.p2s_floor_ns).max(0.0);
        if elapsed >= target_elapsed {
            return 0;
        }
        let nudge = ((target_elapsed - elapsed) as u64).min(Self::MAX_NUDGE_NS);
        if nudge >= Self::MIN_NUDGE_NS {
            nudge
        } else {
            0
        }
    }
}
