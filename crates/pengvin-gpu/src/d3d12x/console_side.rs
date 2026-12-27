use std::time::Duration;

use crate::console_side::{ConsoleSide, Freed, Pager, Shift, Unowned};
use crate::vk::VkContext;
use crate::vk::ffi::{VkCommandBuffer, VkImage, VkResult, VkSemaphore};
use crate::vk::texture_heap;

use super::{backend, bound, queue, readback, streamed, sync, textures};

struct D3d12x;

pengvin_vk::attach_console_side!(D3d12x);

impl ConsoleSide for D3d12x {
    fn context(&self) -> Option<&'static VkContext> {
        backend::initialized().map(|vk| vk.ctx)
    }

    fn made_context(&self) -> Option<&'static VkContext> {
        backend::get().map(|vk| vk.ctx)
    }

    fn wait(&self, points: &[(VkSemaphore, u64)], timeout_ns: u64) -> Option<bool> {
        backend::get().map(|vk| vk.wait_semaphores(points, false, timeout_ns))
    }

    fn ready(&self) -> Result<(), String> {
        super::ready()
    }

    fn report_failure(&self, why: &'static str, device_lost: bool) {
        super::report_failure(why, device_lost);
    }

    fn command_buffers(&self) -> (u64, u64, u64) {
        backend::command_buffers()
    }

    fn lanes_stopped(&self, then: &mut dyn FnMut(&[(VkSemaphore, u64)])) -> Result<(), VkResult> {
        sync::lanes_stopped(then)
    }

    fn lane_points(&self) -> Result<Vec<(VkSemaphore, u64)>, VkResult> {
        sync::lane_points()
    }

    fn active_points(&self) -> Result<Vec<(VkSemaphore, u64)>, VkResult> {
        sync::active_points()
    }

    fn turn(&self, cmd: VkCommandBuffer) -> u64 {
        sync::turn(cmd)
    }

    fn now(&self) -> u64 {
        sync::now()
    }

    fn hold(&self, cmd: VkCommandBuffer, thing: Box<dyn Send>) {
        sync::hold(cmd, thing);
    }

    fn retire_since(&self, thing: Box<dyn Send>, born: u64) {
        sync::retire_since(thing, born);
    }

    fn quiet(&self, timeout: Duration) -> bool {
        sync::quiet(timeout)
    }

    fn past_card_waits(&self, timeout: Duration, work: &mut dyn FnMut()) {
        queue::past_card_waits(timeout, work);
    }

    fn with_lists_held(&self, work: &mut dyn FnMut()) -> bool {
        queue::with_lists_held(work)
    }

    fn shift(&self, force: bool, place: &mut dyn FnMut() -> bool, timeout: Duration) -> Shift {
        sync::shift(force, place, timeout)
    }

    fn notify_mapped(&self, at: u64, len: u64) {
        textures::notify_mapped(at, len);
    }

    fn notify_unmapped(&self, at: u64, len: u64) {
        textures::notify_unmapped(at, len);
    }

    fn texture_in(&self, at: u64, len: u64) -> bool {
        textures::texture_in(at, len)
    }

    fn source_memory(&self) -> Vec<(u64, u64)> {
        textures::source_memory()
    }

    fn unowned(&self) -> Unowned {
        textures::unowned()
    }

    fn hidden_under_images(&self) -> [u64; 2] {
        textures::hidden_under_images()
    }

    fn made_whole(&self) -> u64 {
        textures::made_whole()
    }

    fn tell_texture_liveness(&self, when: &str) {
        textures::liveness::tell(when);
    }

    fn pages_shown(&self, at: u64, len: u64, pool: u32, offset: u64) {
        crate::host_rt::pages_shown(at, len, pool, offset);
    }

    fn release_range(&self, at: u64, len: u64, by: Freed) {
        crate::host_rt::release_range(at, len, by);
    }

    fn trim_heap(&self, heap: u32, urgent: bool) -> bool {
        streamed::trim_heap(heap, urgent)
    }

    fn texture_heap(&self) -> Option<(texture_heap::Stats, u64)> {
        streamed::footprint()
    }

    fn unregister_readback(&self, image: VkImage) {
        readback::unregister(image);
    }

    fn deep_frame(&self, frame: u64, chosen: bool) {
        bound::deep_frame(frame, chosen);
    }

    fn pager(&self) -> Pager {
        let counts = crate::pager_vram::counts();
        Pager {
            slab_bytes: counts.slab_bytes,
            uploaded_bytes: counts.uploaded_bytes,
            placed_cpu_bytes: counts.placed_cpu_bytes,
            budget_skips: counts.budget_skips,
        }
    }
}
