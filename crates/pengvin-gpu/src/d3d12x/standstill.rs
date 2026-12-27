use std::time::{Duration, Instant};

use super::backend;
use super::sync::{self, Points};
use crate::vk::ffi::VK_DRIVER_ID_NVIDIA_PROPRIETARY;

const LOOK_EVERY: Duration = Duration::from_millis(250);
const TELL_AFTER: Duration = Duration::from_secs(5);
const GIVE_UP_AFTER: Duration = Duration::from_secs(30);

#[derive(Default)]
pub(super) struct Standstill {
    looked: Option<Instant>,
    since: Option<(Points, Instant)>,
    told: bool,
}

impl Standstill {
    pub(super) fn look(&mut self, unfinished: impl FnOnce() -> Option<Points>) {
        let now = Instant::now();
        if self.looked.is_some_and(|at| now - at < LOOK_EVERY) || super::lost().is_some() {
            return;
        }
        self.looked = Some(now);
        let points = unfinished();
        let stood = match (points, self.since) {
            (Some(done), Some((before, since))) if done == before => now - since,
            _ => {
                self.since = points.map(|done| (done, now));
                if std::mem::take(&mut self.told) {
                    super::card_moves();
                }
                return;
            }
        };
        if stood < TELL_AFTER {
            return;
        }
        sync::quiet(Duration::from_millis(1));
        if !std::mem::replace(&mut self.told, true) {
            super::title_froze();
        }
        let silent = backend::initialized().is_some_and(|vk| vk.ctx.driver_id == VK_DRIVER_ID_NVIDIA_PROPRIETARY);
        if silent && stood >= GIVE_UP_AFTER && !super::queue::card_waits_running() {
            super::report_failure("VK_ERROR_DEVICE_LOST: the card finished nothing for 30 seconds", true);
        }
    }
}
