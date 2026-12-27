use std::sync::atomic::{AtomicBool, Ordering};

use pengvin_core::cuts::Cut;

use super::ffi::{VK_DRIVER_ID_MESA_NVK, VK_DRIVER_ID_MESA_RADV, VkFence};
use super::{SubmitBatch, VkContext, VkError};

static OWN: Cut = Cut::new(0);
static JOIN: Cut = Cut::new(1);
static TAIL: Cut = Cut::new(2);
static BESIDE: Cut = Cut::new(3);
static KERNEL_FED: AtomicBool = AtomicBool::new(false);
static RADV: AtomicBool = AtomicBool::new(false);

pub fn install(ctx: &VkContext) {
    if !matches!(ctx.driver_id, VK_DRIVER_ID_MESA_RADV | VK_DRIVER_ID_MESA_NVK) {
        return;
    }
    KERNEL_FED.store(true, Ordering::Release);
    OWN.register("submit-own-waits");
    JOIN.register("submit-joined");
    if ctx.driver_id == VK_DRIVER_ID_MESA_RADV {
        RADV.store(true, Ordering::Release);
        TAIL.register("submit-picture");
        BESIDE.register("submit-prologue");
    }
}

fn fed() -> bool {
    KERNEL_FED.load(Ordering::Relaxed)
}

pub fn own() -> bool {
    fed() && OWN.on()
}

pub fn joins() -> bool {
    fed() && JOIN.on()
}

pub fn beside() -> bool {
    RADV.load(Ordering::Relaxed) && BESIDE.on()
}

pub fn carries() -> bool {
    RADV.load(Ordering::Relaxed) && TAIL.on() && !super::anti_lag::pacer_active()
}

pub trait Lead {
    fn waiting(&self) -> bool;
    fn go(&mut self);
    fn alone(&mut self);
    fn with(&mut self, tail: &SubmitBatch, fence: VkFence) -> Option<Result<(), VkError>>;
}
