//! AMD Anti-Lag 2 (`VK_AMD_anti_lag`), chosen by `display.frame_start = "anti_lag"`. The extension is enabled whenever
//! the card offers it, so the menu switches Anti-Lag 2 on and off while the title runs.

use std::sync::atomic::{AtomicBool, Ordering};

use super::context::VkContext;
use super::ffi::{
    VK_ANTI_LAG_MODE_OFF_AMD, VK_ANTI_LAG_MODE_ON_AMD, VK_ANTI_LAG_STAGE_INPUT_AMD,
    VK_ANTI_LAG_STAGE_PRESENT_AMD, VK_STRUCTURE_TYPE_ANTI_LAG_DATA_AMD,
    VK_STRUCTURE_TYPE_ANTI_LAG_PRESENTATION_INFO_AMD, VkAntiLagDataAMD,
    VkAntiLagPresentationInfoAMD,
};
use crate::settings::FrameStart;

/// Whether the card offers Anti-Lag 2 (`VK_AMD_anti_lag`): enabled then, chosen or not.
pub fn offered() -> bool {
    device().is_some()
}

fn device() -> Option<&'static VkContext> {
    let ctx = crate::console_side::context()?;
    (ctx.extensions.anti_lag && ctx.dev.anti_lag_update_amd.is_some()).then_some(ctx)
}

/// Whether PengVIn's title-frame GPU pacer is currently active (fast atomic check for submit paths).
#[inline]
pub fn pacer_active() -> bool {
    super::frame_pacer::is_active()
}

/// Whether RADV's native pacer was last turned on by an update of ours.
static RADV_PACING: AtomicBool = AtomicBool::new(false);

fn turn_off_radv(ctx: &VkContext, reason: &'static str) {
    if !RADV_PACING.swap(false, Ordering::AcqRel) {
        return;
    }
    let Some(update) = ctx.dev.anti_lag_update_amd else {
        return;
    };
    let data = VkAntiLagDataAMD {
        sType: VK_STRUCTURE_TYPE_ANTI_LAG_DATA_AMD,
        pNext: std::ptr::null(),
        mode: VK_ANTI_LAG_MODE_OFF_AMD,
        maxFPS: 0,
        pPresentationInfo: std::ptr::null(),
    };
    // SAFETY: the device is live for the process, `data` outlives the call, and RADV locks its own state.
    unsafe { update(ctx.device, &data) };
    tracing::info!("{reason}");
}

/// The title's frames no longer begin by Anti-Lag 2: both RADV's pacer and the title-frame GPU pacer are turned off.
pub(crate) fn leave() {
    super::frame_pacer::disable();
    super::reflex::leave();
    if let Some(ctx) = device() {
        turn_off_radv(ctx, "AMD Anti-Lag 2 off (display.frame_start)");
    }
}

fn generating() -> bool {
    super::framegen::holds_queue() || super::dlssg::generating()
}

pub(crate) fn input(frame: u64, start: FrameStart) -> bool {
    let Some(ctx) = crate::console_side::context() else {
        return false;
    };
    if start == FrameStart::AntiLag && !generating() {
        super::frame_pacer::disable();
        update_radv(ctx, VK_ANTI_LAG_STAGE_INPUT_AMD, frame);
        return true;
    }
    let interval = crate::pacing::policy().interval();
    if start == FrameStart::Reflex && !generating() {
        super::frame_pacer::disable();
        return super::reflex::input(ctx, frame, interval);
    }
    super::reflex::leave();
    turn_off_radv(ctx, "AMD Anti-Lag 2 off: using the title-frame GPU pacer");
    if start == FrameStart::GpuWait {
        super::frame_pacer::wait_for_gpu(ctx, interval)
    } else {
        super::frame_pacer::input(ctx, interval)
    }
}

pub(crate) fn present(frame: u64) {
    super::reflex::present(frame);
    if !RADV_PACING.load(Ordering::Acquire) {
        return;
    }
    if let Some(ctx) = device() {
        if generating() || crate::pacing::frame_start_running() != FrameStart::AntiLag {
            turn_off_radv(ctx, "AMD Anti-Lag 2 off: pacing mode changed");
        } else {
            update_radv(ctx, VK_ANTI_LAG_STAGE_PRESENT_AMD, frame);
        }
    }
}

pub(crate) fn present_done(frame: u64) {
    super::reflex::present_done(frame);
    if super::frame_pacer::is_active()
        && let Some(ctx) = crate::console_side::context()
    {
        super::frame_pacer::end_frame(ctx);
    }
}

fn update_radv(ctx: &VkContext, stage: u32, frame: u64) {
    let Some(update) = ctx.dev.anti_lag_update_amd else {
        return;
    };
    let info = VkAntiLagPresentationInfoAMD {
        sType: VK_STRUCTURE_TYPE_ANTI_LAG_PRESENTATION_INFO_AMD,
        pNext: std::ptr::null_mut(),
        stage,
        frameIndex: frame,
    };
    let data = VkAntiLagDataAMD {
        sType: VK_STRUCTURE_TYPE_ANTI_LAG_DATA_AMD,
        pNext: std::ptr::null(),
        mode: VK_ANTI_LAG_MODE_ON_AMD,
        maxFPS: max_fps(crate::pacing::policy().interval()),
        pPresentationInfo: &info,
    };
    // SAFETY: the device is live for the process, `data` and `info` outlive the call, and RADV locks its own state.
    unsafe { update(ctx.device, &data) };
    if !RADV_PACING.swap(true, Ordering::AcqRel) {
        tracing::info!("AMD Anti-Lag 2 on (display.frame_start)");
    }
}

/// Anti-Lag 2's cap for a frame interval of `interval` nanoseconds: its rate to the nearest whole frame a second, 0
/// (no cap) for none.
fn max_fps(interval: u64) -> u32 {
    if interval == 0 {
        return 0;
    }
    ((2_000_000_000 + interval) / (2 * interval)).clamp(1, u64::from(u32::MAX)) as u32
}
