//! On RADV, AMD presents on compute. An overlay inside vkQueuePresentKHR
//! may submit to graphics and wait for that work before returning. A graphics
//! wait for a *later* present then forms a cycle, even with a queue mutex.
//! Publish successful timeline signals on tracked semaphores and defer just
//! those forward waits outside the queue locks. The GPU still performs the
//! original waits.
use super::*;
use pengvin_probe::{Condvar, Mutex};
use std::collections::BTreeMap;
use std::time::Duration;

static ORDER: Order = Order::new();

struct Order {
    submitted: Mutex<BTreeMap<VkSemaphore, u64>>,
    changed: Condvar,
}

impl Order {
    const fn new() -> Self {
        Self {
            submitted: Mutex::new(BTreeMap::new()),
            changed: Condvar::new(),
        }
    }

    fn publish(&self, semaphore: VkSemaphore, value: u64, register: bool) {
        let mut map = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let updated = if register {
            let entry = map.entry(semaphore).or_insert(0);
            if value > *entry {
                *entry = value;
                true
            } else {
                false
            }
        } else if let Some(entry) = map.get_mut(&semaphore) {
            // Non-interpolated frames can signal a presenter-tracked timeline on the
            // game queue instead of the present queue; advance it so later waits do not stall.
            if value > *entry {
                *entry = value;
                true
            } else {
                false
            }
        } else {
            false
        };
        if updated {
            self.changed.notify_all();
        }
    }

    fn ready(&self, semaphore: VkSemaphore, value: u64, timeout: Duration) -> Result<(), u64> {
        let map = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        // Only gate waits on timelines we have seen the presenter signal. Waiting for
        // unknown semaphores here could block a signal in this very submission.
        let pending =
            |m: &mut BTreeMap<VkSemaphore, u64>| m.get(&semaphore).is_some_and(|&v| v < value);
        let (mut map, _) = self
            .changed
            .wait_timeout_while(map, timeout, pending)
            .unwrap_or_else(|e| e.into_inner());
        if pending(&mut map) {
            Err(map[&semaphore])
        } else {
            Ok(())
        }
    }

    fn reset(&self) {
        self.submitted
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        self.changed.notify_all();
    }
}

pub(super) fn active(ctx: &VkContext) -> bool {
    ctx.driver_id == VK_DRIVER_ID_MESA_RADV
        && ctx.present_overlay()
        && ctx
            .framegen_present_queue()
            .is_some_and(|q| composes_on_game_queue(ctx, q.family()))
}

pub(super) fn reset() {
    ORDER.reset();
}

#[repr(C)]
struct HeaderIn {
    kind: VkStructureType,
    next: *const c_void,
}

// SAFETY: the DLL supplies the same valid submits and chains as for vkQueueSubmit.
unsafe fn timelines(
    count: u32,
    submits: *const c_void,
    signals: bool,
    mut visit: impl FnMut(VkSemaphore, u64) -> bool,
) -> bool {
    if count == 0 || submits.is_null() {
        return true;
    }
    for i in 0..count as usize {
        let s = unsafe { &*submits.cast::<VkSubmitInfo>().add(i) };
        let mut next = s.pNext;
        while let Some(h) = unsafe { next.cast::<HeaderIn>().as_ref() } {
            if h.kind != VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO {
                next = h.next;
                continue;
            }
            let t = unsafe { &*next.cast::<VkTimelineSemaphoreSubmitInfo>() };
            let (sems, values, n) = if signals {
                (
                    s.pSignalSemaphores,
                    t.pSignalSemaphoreValues,
                    s.signalSemaphoreCount.min(t.signalSemaphoreValueCount),
                )
            } else {
                (
                    s.pWaitSemaphores,
                    t.pWaitSemaphoreValues,
                    s.waitSemaphoreCount.min(t.waitSemaphoreValueCount),
                )
            };
            if n == 0 || sems.is_null() || values.is_null() {
                break;
            }
            for j in 0..n as usize {
                let value = unsafe { *values.add(j) };
                if value != 0 && !visit(unsafe { *sems.add(j) }, value) {
                    return false;
                }
            }
            break;
        }
    }
    true
}

pub(super) unsafe fn before_submit(count: u32, submits: *const c_void) -> bool {
    let mut ok = true;
    unsafe {
        timelines(count, submits, false, |sem, value| {
            if let Err(have) = ORDER.ready(sem, value, Duration::from_secs(5)) {
                tracing::error!(
                    sem = format_args!("{sem:#x}"),
                    want = value,
                    have,
                    "frame generation: timed out waiting for a present queue submission"
                );
                ok = false;
                return false;
            }
            true
        })
    };
    ok
}

pub(super) unsafe fn submitted(register: bool, count: u32, submits: *const c_void) {
    unsafe {
        timelines(count, submits, true, |sem, value| {
            ORDER.publish(sem, value, register);
            true
        })
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn present_can_progress_before_graphics_waits_for_the_next_frame() {
        let order = Order::new();
        order.publish(1, 11523, true);
        order.publish(1, 11520, true);
        assert!(order.ready(1, 11523, Duration::ZERO).is_ok());
        assert!(order.ready(2, 11524, Duration::ZERO).is_ok());
        assert_eq!(order.ready(1, 11524, Duration::ZERO), Err(11523));
        std::thread::scope(|scope| {
            scope.spawn(|| order.publish(1, 11524, true));
            assert!(order.ready(1, 11524, Duration::from_secs(1)).is_ok());
        });
        // Non-present queues advance already-tracked timelines without registering new ones.
        order.publish(1, 11525, false);
        order.publish(3, 10, false);
        assert!(order.ready(1, 11525, Duration::ZERO).is_ok());
        assert!(order.ready(3, 11, Duration::ZERO).is_ok());
        assert_eq!(order.ready(1, 11526, Duration::ZERO), Err(11525));
        std::thread::scope(|scope| {
            scope.spawn(|| order.reset());
            assert!(order.ready(1, 11526, Duration::from_secs(1)).is_ok());
        });
    }
}
