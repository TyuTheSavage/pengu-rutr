mod areas;
mod cells;
mod closure;
mod cost;
pub(in crate::d3d12x) mod fuse;
mod graph;
pub(in crate::d3d12x) mod hits;
mod kept;
pub(in crate::d3d12x) mod link;
pub(in crate::d3d12x) mod memory;
pub(in crate::d3d12x) mod order;
pub(in crate::d3d12x) mod pass;
pub(in crate::d3d12x) mod play;
mod ready;
pub(in crate::d3d12x) mod sample;
mod schedule;
pub(in crate::d3d12x) use schedule::in_waves;
pub(in crate::d3d12x) mod stood;

pengvin_core::switch!(pub(in crate::d3d12x) FRAME_COMPILER = "dev.gpu.frame_compiler", Never, Live, "Plans each list before the card gets it: what runs together, what is joined and what waits for what.");

pub(in crate::d3d12x) fn card() -> Option<&'static pengvin_core::gpu::nvidia::Plan> {
    pengvin_core::gpu::nvidia::plan()
}

pub(in crate::d3d12x) fn on() -> bool {
    FRAME_COMPILER.on() && card().is_some()
}
