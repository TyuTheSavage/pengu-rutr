pub mod idle;
mod queues;

pub use queues::{observed, report};
pub(super) use queues::{forget, submit, submit_sparse};

use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering};

use pengvin_probe::Mutex;

use super::Submission;
use super::ffi::{VkCommandBuffer, VkQueue};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sent {
    pub queue: VkQueue,
    pub turn: u64,
}

struct Lists {
    turn: u64,
    last: Option<HashMap<VkCommandBuffer, Sent>>,
}

const MARKS: u8 = 1;
const TIMING: u8 = 2;
const CAP: usize = 1 << 17;
static WATCHED: AtomicU8 = AtomicU8::new(0);
static SAMPLE: Mutex<Option<HashMap<VkCommandBuffer, VkQueue>>> = Mutex::new(None);
static LISTS: Mutex<Lists> = Mutex::new(Lists { turn: 0, last: None });

pub fn watch() {
    WATCHED.fetch_or(MARKS, Ordering::Release);
}

pub fn stop_watching() {
    WATCHED.fetch_and(!MARKS, Ordering::Release);
    queues::reset();
}

pub fn start_sample() {
    *SAMPLE.lock().unwrap_or_else(|e| e.into_inner()) = Some(HashMap::new());
    WATCHED.fetch_or(TIMING, Ordering::Release);
}

pub fn take_sample() -> HashMap<VkCommandBuffer, VkQueue> {
    WATCHED.fetch_and(!TIMING, Ordering::Release);
    SAMPLE.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default()
}

pub fn last(cmd: VkCommandBuffer) -> Option<Sent> {
    LISTS.lock().unwrap_or_else(|e| e.into_inner()).last.as_ref()?.get(&cmd).copied()
}

pub(super) fn note(queue: VkQueue, submits: &[Submission<'_>]) {
    let flags = WATCHED.load(Ordering::Acquire);
    if flags & TIMING != 0
        && let Some(sample) = SAMPLE.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
    {
        for list in submits.iter().flat_map(|submit| submit.cmds) {
            if let Some(old) = sample.get_mut(&list.commandBuffer) {
                if *old != queue {
                    *old = 0;
                }
            } else if sample.len() < CAP {
                sample.insert(list.commandBuffer, queue);
            }
        }
    }
    if flags & MARKS == 0 {
        return;
    }
    let mut lists = LISTS.lock().unwrap_or_else(|e| e.into_inner());
    let Lists { turn, last } = &mut *lists;
    let last = last.get_or_insert_default();
    for list in submits.iter().flat_map(|submit| submit.cmds) {
        *turn += 1;
        last.insert(list.commandBuffer, Sent { queue, turn: *turn });
    }
}
