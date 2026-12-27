use std::time::Duration;

use crate::vk::VkContext;
use crate::vk::ffi::{VkCommandBuffer, VkImage, VkResult, VkSemaphore};
use crate::vk::texture_heap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Freed {
    Buffer,
    Pages(Hider),
    Alias,
    Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hider {
    Call,
    Copy,
    Release,
}

pub enum Shift {
    Moved,
    Unmoved,
    Busy,
    Pending,
}

#[derive(Default, Clone, Copy)]
pub struct Unowned {
    pub images: u64,
    pub bytes: u64,
    pub unmapped: u64,
    pub unmapped_bytes: u64,
}

#[derive(Default, Clone, Copy)]
pub struct Pager {
    pub slab_bytes: u64,
    pub uploaded_bytes: u64,
    pub placed_cpu_bytes: u64,
    pub budget_skips: u64,
}

pub trait ConsoleSide {
    fn context(&self) -> Option<&'static VkContext>;
    fn made_context(&self) -> Option<&'static VkContext>;
    fn wait(&self, points: &[(VkSemaphore, u64)], timeout_ns: u64) -> Option<bool>;
    fn ready(&self) -> Result<(), String>;
    fn report_failure(&self, why: &'static str, device_lost: bool);
    fn command_buffers(&self) -> (u64, u64, u64);
    fn lanes_stopped(&self, then: &mut dyn FnMut(&[(VkSemaphore, u64)])) -> Result<(), VkResult>;
    fn lane_points(&self) -> Result<Vec<(VkSemaphore, u64)>, VkResult>;
    fn active_points(&self) -> Result<Vec<(VkSemaphore, u64)>, VkResult>;
    fn turn(&self, cmd: VkCommandBuffer) -> u64;
    fn now(&self) -> u64;
    fn hold(&self, cmd: VkCommandBuffer, thing: Box<dyn Send>);
    fn retire_since(&self, thing: Box<dyn Send>, born: u64);
    fn quiet(&self, timeout: Duration) -> bool;
    fn past_card_waits(&self, timeout: Duration, work: &mut dyn FnMut());
    fn with_lists_held(&self, work: &mut dyn FnMut()) -> bool;
    fn shift(&self, force: bool, place: &mut dyn FnMut() -> bool, timeout: Duration) -> Shift;
    fn notify_mapped(&self, at: u64, len: u64);
    fn notify_unmapped(&self, at: u64, len: u64);
    fn texture_in(&self, at: u64, len: u64) -> bool;
    fn source_memory(&self) -> Vec<(u64, u64)>;
    fn unowned(&self) -> Unowned;
    fn hidden_under_images(&self) -> [u64; 2];
    fn made_whole(&self) -> u64;
    fn tell_texture_liveness(&self, when: &str);
    fn pages_shown(&self, at: u64, len: u64, pool: u32, offset: u64);
    fn release_range(&self, at: u64, len: u64, by: Freed);
    fn trim_heap(&self, heap: u32, urgent: bool) -> bool;
    fn texture_heap(&self) -> Option<(texture_heap::Stats, u64)>;
    fn unregister_readback(&self, image: VkImage);
    fn deep_frame(&self, frame: u64, chosen: bool);
    fn pager(&self) -> Pager;
}

#[macro_export]
macro_rules! attach_console_side {
    ($side:expr) => {
        #[unsafe(no_mangle)]
        fn pengvin_console_side() -> &'static dyn $crate::console_side::ConsoleSide {
            &$side
        }
    };
}

unsafe extern "Rust" {
    safe fn pengvin_console_side() -> &'static dyn ConsoleSide;
}

pub(crate) fn context() -> Option<&'static VkContext> {
    pengvin_console_side().context()
}

pub(crate) fn made_context() -> Option<&'static VkContext> {
    pengvin_console_side().made_context()
}

pub(crate) fn wait(points: &[(VkSemaphore, u64)], timeout_ns: u64) -> Option<bool> {
    pengvin_console_side().wait(points, timeout_ns)
}

pub(crate) fn ready() -> Result<(), String> {
    pengvin_console_side().ready()
}

#[cold]
pub(crate) fn report_failure(why: &'static str, device_lost: bool) {
    pengvin_console_side().report_failure(why, device_lost);
}

pub(crate) fn command_buffers() -> (u64, u64, u64) {
    pengvin_console_side().command_buffers()
}

pub(crate) fn lanes_stopped(then: &mut dyn FnMut(&[(VkSemaphore, u64)])) -> Result<(), VkResult> {
    pengvin_console_side().lanes_stopped(then)
}

pub(crate) fn lane_points() -> Result<Vec<(VkSemaphore, u64)>, VkResult> {
    pengvin_console_side().lane_points()
}

/// [`lane_points`], with the points of submits under way.
pub(crate) fn active_points() -> Result<Vec<(VkSemaphore, u64)>, VkResult> {
    pengvin_console_side().active_points()
}

pub(crate) fn turn(cmd: VkCommandBuffer) -> u64 {
    pengvin_console_side().turn(cmd)
}

pub(crate) fn now() -> u64 {
    pengvin_console_side().now()
}

pub(crate) fn hold<T: Send + 'static>(cmd: VkCommandBuffer, thing: T) {
    pengvin_console_side().hold(cmd, Box::new(thing));
}

pub(crate) fn retire_since<T: Send + 'static>(thing: T, born: u64) {
    pengvin_console_side().retire_since(Box::new(thing), born);
}

pub(crate) fn quiet(timeout: Duration) -> bool {
    pengvin_console_side().quiet(timeout)
}

pub(crate) fn past_card_waits<T>(timeout: Duration, work: impl FnOnce() -> T) -> Option<T> {
    let (mut work, mut done) = (Some(work), None);
    pengvin_console_side().past_card_waits(timeout, &mut || done = work.take().map(|work| work()));
    done
}

pub(crate) fn with_lists_held(mut work: impl FnMut()) -> bool {
    pengvin_console_side().with_lists_held(&mut work)
}

pub(crate) fn shift(force: bool, mut place: impl FnMut() -> bool, timeout: Duration) -> Shift {
    pengvin_console_side().shift(force, &mut place, timeout)
}

pub(crate) fn notify_mapped(at: u64, len: u64) {
    pengvin_console_side().notify_mapped(at, len);
}

pub(crate) fn notify_unmapped(at: u64, len: u64) {
    pengvin_console_side().notify_unmapped(at, len);
}

pub(crate) fn texture_in(at: u64, len: u64) -> bool {
    pengvin_console_side().texture_in(at, len)
}

pub(crate) fn source_memory() -> Vec<(u64, u64)> {
    pengvin_console_side().source_memory()
}

pub(crate) fn unowned() -> Unowned {
    pengvin_console_side().unowned()
}

pub(crate) fn hidden_under_images() -> [u64; 2] {
    pengvin_console_side().hidden_under_images()
}

pub(crate) fn made_whole() -> u64 {
    pengvin_console_side().made_whole()
}

pub(crate) fn tell_texture_liveness(when: &str) {
    pengvin_console_side().tell_texture_liveness(when);
}

pub(crate) fn pages_shown(at: u64, len: u64, pool: u32, offset: u64) {
    pengvin_console_side().pages_shown(at, len, pool, offset);
}

pub(crate) fn release_range(at: u64, len: u64, by: Freed) {
    pengvin_console_side().release_range(at, len, by);
}

pub(crate) fn trim_heap(heap: u32, urgent: bool) -> bool {
    pengvin_console_side().trim_heap(heap, urgent)
}

pub(crate) fn texture_heap() -> Option<(texture_heap::Stats, u64)> {
    pengvin_console_side().texture_heap()
}

pub(crate) fn unregister_readback(image: VkImage) {
    pengvin_console_side().unregister_readback(image);
}

pub(crate) fn deep_frame(frame: u64, chosen: bool) {
    pengvin_console_side().deep_frame(frame, chosen);
}

pub(crate) fn pager() -> Pager {
    pengvin_console_side().pager()
}

#[cfg(test)]
mod no_console {
    use super::*;

    struct NoConsole;

    crate::attach_console_side!(NoConsole);

    impl ConsoleSide for NoConsole {
        fn context(&self) -> Option<&'static VkContext> {
            None
        }

        fn made_context(&self) -> Option<&'static VkContext> {
            None
        }

        fn wait(&self, _: &[(VkSemaphore, u64)], _: u64) -> Option<bool> {
            None
        }

        fn ready(&self) -> Result<(), String> {
            Err("no D3D12.X device in this process".into())
        }

        fn report_failure(&self, _: &'static str, _: bool) {}

        fn command_buffers(&self) -> (u64, u64, u64) {
            (0, 0, 0)
        }

        fn lanes_stopped(&self, then: &mut dyn FnMut(&[(VkSemaphore, u64)])) -> Result<(), VkResult> {
            then(&[]);
            Ok(())
        }

        fn lane_points(&self) -> Result<Vec<(VkSemaphore, u64)>, VkResult> {
            Ok(Vec::new())
        }

        fn active_points(&self) -> Result<Vec<(VkSemaphore, u64)>, VkResult> {
            Ok(Vec::new())
        }

        fn turn(&self, _: VkCommandBuffer) -> u64 {
            0
        }

        fn now(&self) -> u64 {
            0
        }

        fn hold(&self, _: VkCommandBuffer, _: Box<dyn Send>) {}

        fn retire_since(&self, _: Box<dyn Send>, _: u64) {}

        fn quiet(&self, _: Duration) -> bool {
            true
        }

        fn past_card_waits(&self, _: Duration, work: &mut dyn FnMut()) {
            work();
        }

        fn with_lists_held(&self, work: &mut dyn FnMut()) -> bool {
            work();
            true
        }

        fn shift(&self, _: bool, _: &mut dyn FnMut() -> bool, _: Duration) -> Shift {
            Shift::Unmoved
        }

        fn notify_mapped(&self, _: u64, _: u64) {}

        fn notify_unmapped(&self, _: u64, _: u64) {}

        fn texture_in(&self, _: u64, _: u64) -> bool {
            false
        }

        fn source_memory(&self) -> Vec<(u64, u64)> {
            Vec::new()
        }

        fn unowned(&self) -> Unowned {
            Unowned::default()
        }

        fn hidden_under_images(&self) -> [u64; 2] {
            [0; 2]
        }

        fn made_whole(&self) -> u64 {
            0
        }

        fn tell_texture_liveness(&self, _: &str) {}

        fn pages_shown(&self, _: u64, _: u64, _: u32, _: u64) {}

        fn release_range(&self, _: u64, _: u64, _: Freed) {}

        fn trim_heap(&self, _: u32, _: bool) -> bool {
            false
        }

        fn texture_heap(&self) -> Option<(texture_heap::Stats, u64)> {
            None
        }

        fn unregister_readback(&self, _: VkImage) {}

        fn deep_frame(&self, _: u64, _: bool) {}

        fn pager(&self) -> Pager {
            Pager::default()
        }
    }
}
