use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt::Write;
use std::sync::atomic::Ordering;
use std::time::Instant;

use pengvin_probe::Mutex;
use smallvec::SmallVec;

use super::{MARKS, WATCHED};
use crate::vk::ffi::{VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_SUCCESS, VkResult, VkSemaphore, VkSemaphoreSubmitInfo};
use crate::vk::{Submission, VkQueueHandle};

const HISTORY: usize = 192;
const CLOCKS: usize = 8192;
static TRACE: Mutex<Option<Trace>> = Mutex::new(None);

type Queue = (u32, u32);

#[derive(Clone, Copy)]
struct Point {
    id: usize,
    value: u64,
    stage: u64,
}

struct Batch {
    id: u64,
    at: Instant,
    kind: &'static str,
    lists: usize,
    waits: SmallVec<[Point; 4]>,
    signals: SmallVec<[Point; 2]>,
    result: Option<VkResult>,
}

#[derive(Default)]
struct Trace {
    next: u64,
    ids: HashMap<VkSemaphore, usize>,
    known: Vec<Option<u64>>,
    queues: BTreeMap<Queue, VecDeque<Batch>>,
}

impl Trace {
    fn point(&mut self, info: &VkSemaphoreSubmitInfo) -> Point {
        let id = *self.ids.entry(info.semaphore).or_insert_with(|| {
            self.known.push(None);
            self.known.len() - 1
        });
        Point { id, value: info.value, stage: info.stageMask }
    }

    fn record(&mut self, queue: Queue, submits: &[Submission<'_>], extra: Option<(VkSemaphore, u64)>, kind: &'static str) -> u64 {
        if self.known.len() >= CLOCKS {
            self.ids.clear();
            self.known.clear();
            self.queues.clear();
        }
        self.next += 1;
        let id = self.next;
        let at = Instant::now();
        let last = extra.and_then(|signal| {
            Some((submits.iter().rposition(|s| !s.cmds.is_empty())?, VkSemaphoreSubmitInfo::point(signal.0, signal.1)))
        });
        for (i, s) in submits.iter().enumerate() {
            let waits = s.waits.iter().map(|p| self.point(p)).collect();
            let signals = s.signals.iter().chain(last.as_ref().filter(|(index, _)| *index == i).map(|(_, p)| p)).map(|p| self.point(p)).collect();
            let batches = self.queues.entry(queue).or_default();
            if batches.len() == HISTORY {
                batches.pop_front();
            }
            batches.push_back(Batch { id, at, kind, lists: s.cmds.len(), waits, signals, result: None });
        }
        id
    }

    fn reached(&self, p: &Point) -> bool {
        p.value != 0 && self.known[p.id].is_some_and(|v| v >= p.value)
    }

    fn write_point(&self, text: &mut String, p: &Point, wait: bool) {
        let _ = write!(text, " s{}", p.id);
        if p.value == 0 {
            text.push_str(":0");
        } else {
            let _ = write!(text, ":{}", p.value);
            if let Some(value) = self.known[p.id] {
                let _ = write!(text, "(seen {value})");
            }
            if wait && !self.reached(p) {
                for ((family, index), batches) in &self.queues {
                    if let Some(b) = batches.iter().find(|b| {
                        b.result.is_none_or(|r| r == VK_SUCCESS) && b.signals.iter().any(|s| s.id == p.id && s.value >= p.value)
                    }) {
                        let _ = write!(text, "<-q{family}.{index}#{}", b.id);
                    }
                }
            }
        }
        if p.stage != VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT {
            let _ = write!(text, "@{:#x}", p.stage);
        }
    }

    fn describe(&self, reason: &str) -> String {
        let mut text = format!("queues at {reason}: last observed timeline values, not a live query");
        let now = Instant::now();
        for ((family, index), batches) in &self.queues {
            let first = batches.iter().rposition(|b| {
                b.result == Some(VK_SUCCESS) && b.signals.iter().any(|s| s.stage == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT && self.reached(s))
            }).map_or(0, |i| i + 1);
            let _ = write!(text, "\nq{family}.{index}: {} batches without observed completion", batches.len() - first);
            for (i, b) in batches.iter().enumerate() {
                if i + 1 < first || i >= first + 3 && i + 1 < batches.len() {
                    continue;
                }
                let _ = write!(text, "\n #{} {} {} lists, {} ms ago", b.id, b.kind, b.lists, now.saturating_duration_since(b.at).as_millis());
                match b.result {
                    None => text.push_str(" in driver"),
                    Some(VK_SUCCESS) => {}
                    Some(code) => { let _ = write!(text, " returned {code}"); }
                }
                for (wait, label, points) in [(true, " wait", b.waits.as_slice()), (false, " signal", b.signals.as_slice())] {
                    if !points.is_empty() {
                        text.push_str(label);
                    }
                    for point in points.iter().take(12) {
                        self.write_point(&mut text, point, wait);
                    }
                    if points.len() > 12 {
                        let _ = write!(text, " +{}", points.len() - 12);
                    }
                }
            }
        }
        text
    }
}

#[inline]
fn watching() -> bool {
    WATCHED.load(Ordering::Relaxed) & MARKS != 0
}

#[inline]
pub(in crate::vk) fn submit<'a>(queue: impl FnOnce() -> Option<&'a VkQueueHandle>, submits: &[Submission<'_>], extra: Option<(VkSemaphore, u64)>, kind: &'static str, send: impl FnOnce() -> VkResult) -> VkResult {
    if !watching() {
        return send();
    }
    let Some(queue) = queue() else { return send() };
    let key = (queue.family(), queue.index());
    let id = TRACE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_default().record(key, submits, extra, kind);
    let result = send();
    if let Some(batches) = TRACE.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|t| t.queues.get_mut(&key)) {
        for b in batches.iter_mut().rev().take_while(|b| b.id == id) {
            b.result = Some(result);
        }
    }
    result
}

pub(in crate::vk) fn submit_sparse(queue: &VkQueueHandle, waits: &[(VkSemaphore, u64)], done: (VkSemaphore, u64), send: impl FnOnce() -> VkResult) -> VkResult {
    if !watching() {
        return send();
    }
    let waits: SmallVec<[_; 8]> = waits.iter().map(|&(s, v)| VkSemaphoreSubmitInfo::point(s, v)).collect();
    let batch = Submission { waits: &waits, cmds: &[], signals: &[VkSemaphoreSubmitInfo::point(done.0, done.1)] };
    submit(|| Some(queue), &[batch], None, "map", send)
}

#[inline]
pub fn observed(sem: VkSemaphore, value: u64) {
    if watching() {
        let mut lock = TRACE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(t) = lock.as_mut() && let Some(&id) = t.ids.get(&sem) {
            t.known[id] = Some(t.known[id].unwrap_or(0).max(value));
        }
    }
}

pub(in crate::vk) fn forget(sem: VkSemaphore) {
    if watching() && let Some(t) = TRACE.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        t.ids.remove(&sem);
    }
}

pub(super) fn reset() {
    *TRACE.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

pub fn report(reason: &str) {
    if !watching() {
        return;
    }
    let text = TRACE.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|t| t.describe(reason));
    if let Some(text) = text {
        crate::vk::warps::queue_report(&text);
    }
}
