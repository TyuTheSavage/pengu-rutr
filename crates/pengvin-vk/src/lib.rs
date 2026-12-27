#![recursion_limit = "256"]

pub mod console;
pub mod console_side;
pub mod cpu_only;
pub mod fast_hash;
pub mod footprint;
pub mod frame;
pub mod frame_cost;
pub mod gpu_only;
pub mod hud;
pub mod light;
pub mod menu_overlay;
pub mod layers;
pub mod object;
pub mod pacing;
pub mod residency;
pub mod root_signature;
pub mod settings;
pub mod title_memory;
pub mod topology;
pub mod um;
pub mod upscaler;
pub mod vk;
pub mod d3d12x {
    pub mod accounts;
    pub mod discard_zero;
    pub mod usage;
}

pub const AT_DEVICE_LOSS: &str = "at the device's loss";

/// Only a served hook whose effect exists generates frames: `Wanted` is a request the swapchain may
/// refuse (`give_up`), and a served hook whose `make_effect` was refused generates nothing either.
fn frame_generation_serves(state: vk::framegen::FrameGen, effect: bool) -> bool {
    effect && matches!(state, vk::framegen::FrameGen::Served)
}

/// Whether the title's frame generation is served now, after the swapchain had its chance to give
/// it up. The boot estimate in the display report can be stale; this is the runtime truth.
pub fn frame_generation_running() -> bool {
    vk::dlssg::serving() || frame_generation_serves(vk::framegen::state().0, vk::framegen::effect_ready())
}

/// The frames any provider generated since the title started.
pub fn generated_frames() -> u64 {
    vk::framegen::generated() + vk::dlssg::generated_frames()
}
