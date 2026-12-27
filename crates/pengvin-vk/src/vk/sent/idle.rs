use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering::{Relaxed, Release}};

use pengvin_probe::Mutex;
use smallvec::SmallVec;

use crate::frame::monotonic_ns;
use crate::vk::context::{VkContext, VkQueueHandle};
use crate::vk::ffi::VkSemaphore;
use crate::vk::{Submission, card_clock, frame_pacer};

pengvin_core::switch!(IDLE_CAUSES = "dev.gpu.idle_causes", NvidiaAndNvk, Live, "Says in a round what the card waited for each time it had nothing to do.", tool);

const MOST: usize = 1 << 16;
const WORST: usize = 12;
const OTHER: &str = "other";
pub const WHATS: usize = 7;

pub const CAUSES: [&str; 5] = [
    "the title had not handed over what came next",
    "handed over, waiting in our queue",
    "being prepared to send",
    "inside the driver's submit",
    "sent, not started by the card",
];

pub const HELD: [&str; 5] = ["the sending thread", "a busy queue", "a fence", "a page mapping", "a memory wait"];

pub const DOING: [&str; WHATS] = [
    "waiting for more lists to send together",
    "showing a frame",
    "waiting for an image of the screen",
    "copying targets back to RAM",
    "moving pages on a busy card",
    "the title waiting for the last frame to leave the card",
    "changing which pages the card sees",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum What {
    Linger = 0,
    Present = 1,
    Acquire = 2,
    Readback = 3,
    Moves = 4,
    Flip = 5,
    Binds = 6,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Held {
    #[default]
    Sender = 0,
    Line = 1,
    Fence = 2,
    Copy = 3,
    Memory = 4,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Story {
    given_ns: u64,
    ready_ns: u64,
    held: Held,
}

pub(in crate::vk) struct Sent {
    queue: (u32, u32),
    kind: &'static str,
    frame: u64,
    waits: bool,
    signals: SmallVec<[(VkSemaphore, u64); 2]>,
    story: Story,
    called_ns: u64,
    returned_ns: u64,
}

struct Trace {
    ctx: &'static VkContext,
    from: (u64, u64),
    until: Option<(u64, u64)>,
    from_ns: u64,
    ran: Vec<(Sent, [u64; 2])>,
    doing: Vec<(What, u64, u64)>,
    told: Vec<(VkSemaphore, u64, u64)>,
    missed: u32,
}

#[derive(Clone, Debug, Default)]
pub struct Gap {
    pub frame: u64,
    pub ns: u64,
    pub causes: [u64; 5],
    pub during: [u64; WHATS],
    pub held: Held,
    pub next: &'static str,
    pub queue: (u32, u32),
    pub waited: bool,
    pub gated: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Taken {
    pub sends: u32,
    pub missed: u32,
    pub span_ns: u64,
    pub busy_ns: u64,
    pub compute_ns: u64,
    pub both_ns: u64,
    pub switches: u32,
    pub gaps: u32,
    pub causes: [u64; 5],
    pub held: [u64; 5],
    pub during: [u64; WHATS],
    pub after_wait_ns: u64,
    pub gated_ns: u64,
    pub kinds: Vec<(&'static str, u32, u64)>,
    pub fences: u32,
    pub fence_ns: u64,
    pub slowest_fence_ns: u64,
    pub worst: Vec<Gap>,
}

static ON: AtomicBool = AtomicBool::new(false);
static TRACE: Mutex<Option<Trace>> = Mutex::new(None);

thread_local! {
    static KIND: Cell<&'static str> = const { Cell::new(OTHER) };
    static STORY: Cell<Story> = const { Cell::new(Story { given_ns: 0, ready_ns: 0, held: Held::Sender }) };
}

#[inline(always)]
pub fn on() -> bool {
    ON.load(Relaxed)
}

pub fn wanted() -> bool {
    IDLE_CAUSES.on()
}

pub fn start() -> bool {
    stop();
    if !IDLE_CAUSES.on() {
        return false;
    }
    let Some(ctx) = crate::console_side::context() else { return false };
    if !card_clock::open(ctx) {
        return false;
    }
    let Some(from) = frame_pacer::read_calibrated_pair(ctx) else { return false };
    card_clock::gather();
    *TRACE.lock().unwrap_or_else(|e| e.into_inner()) = Some(Trace {
        ctx,
        from,
        until: None,
        from_ns: monotonic_ns(),
        ran: Vec::with_capacity(4096),
        doing: Vec::with_capacity(1024),
        told: Vec::with_capacity(1024),
        missed: 0,
    });
    ON.store(true, Release);
    true
}

pub fn stop() {
    if !ON.swap(false, Release) {
        return;
    }
    if let Some(trace) = TRACE.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        trace.until = frame_pacer::read_calibrated_pair(trace.ctx);
    }
}

pub fn take() -> Option<Taken> {
    stop();
    card_clock::gather();
    let trace = TRACE.lock().unwrap_or_else(|e| e.into_inner()).take()?;
    Some(trace.told())
}

#[inline]
pub fn asked_ns() -> u64 {
    if on() { monotonic_ns() } else { 0 }
}

pub fn story(given_ns: u64, held: Held) -> Story {
    Story { given_ns, ready_ns: asked_ns(), held }
}

pub struct Telling(Option<Story>);

pub fn telling(story: Story) -> Telling {
    Telling(on().then(|| STORY.replace(story)))
}

impl Drop for Telling {
    fn drop(&mut self) {
        if let Some(before) = self.0 {
            STORY.set(before);
        }
    }
}

pub struct Naming(Option<&'static str>);

pub fn naming(kind: &'static str) -> Naming {
    Naming(on().then(|| KIND.replace(kind)))
}

pub fn named(kind: &str) -> bool {
    on() && KIND.get() == kind
}

impl Drop for Naming {
    fn drop(&mut self) {
        if let Some(before) = self.0 {
            KIND.set(before);
        }
    }
}

pub struct Doing(What, u64);

#[inline]
pub fn doing(what: What) -> Option<Doing> {
    on().then(|| Doing(what, monotonic_ns()))
}

impl Drop for Doing {
    fn drop(&mut self) {
        did(self.0, self.1, monotonic_ns());
    }
}

pub fn did(what: What, from_ns: u64, to_ns: u64) {
    if to_ns > from_ns && on()
        && let Some(trace) = TRACE.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
        && trace.doing.len() < MOST
    {
        trace.doing.push((what, from_ns, to_ns));
    }
}

pub fn told(semaphore: VkSemaphore, value: u64) {
    if on()
        && let Some(trace) = TRACE.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
        && trace.told.len() < MOST
    {
        trace.told.push((semaphore, value, monotonic_ns()));
    }
}

pub(in crate::vk) fn sending(queue: &VkQueueHandle, batches: &[Submission<'_>]) -> Option<Sent> {
    on().then(|| Sent {
        queue: (queue.family(), queue.index()),
        kind: KIND.get(),
        frame: crate::frame::current(),
        waits: batches.iter().any(|batch| !batch.waits.is_empty()),
        signals: batches.iter().flat_map(|batch| batch.signals).filter(|point| point.value != 0).map(|point| (point.semaphore, point.value)).collect(),
        story: STORY.get(),
        called_ns: monotonic_ns(),
        returned_ns: 0,
    })
}

impl Sent {
    pub(in crate::vk) fn returned(self) -> Self {
        Self { returned_ns: monotonic_ns(), ..self }
    }
}

pub(in crate::vk) fn ran(sent: Sent, ticks: [u64; 2]) {
    if let Some(trace) = TRACE.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
        && sent.called_ns >= trace.from_ns
    {
        if trace.ran.len() < MOST { trace.ran.push((sent, ticks)) } else { trace.missed += 1 }
    }
}

pub(in crate::vk) fn missed() {
    if on() && let Some(trace) = TRACE.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        trace.missed += 1;
    }
}

struct Run {
    from: u64,
    to: u64,
    sent: Sent,
}

fn busy<'a>(runs: impl Iterator<Item = &'a Run>) -> u64 {
    let mut reached = 0;
    runs.map(|run| {
        let ns = run.to.saturating_sub(run.from.max(reached));
        reached = reached.max(run.to);
        ns
    })
    .sum()
}

fn split(from: u64, to: u64, sent: &Sent) -> [u64; 5] {
    let Story { given_ns, ready_ns, .. } = sent.story;
    let called = sent.called_ns.clamp(from, to);
    let ready = if ready_ns == 0 { called } else { ready_ns.clamp(from, called) };
    let given = if given_ns == 0 { ready } else { given_ns.clamp(from, ready) };
    let returned = sent.returned_ns.clamp(called, to);
    [given - from, ready - given, called - ready, returned - called, to - returned]
}

impl Trace {
    fn told(self) -> Taken {
        let Self { ctx, from: (tick, ns), until, ran, mut doing, told, missed, .. } = self;
        let shift = 64 - card_clock::bits().unwrap_or(64);
        let apart = |now: u64| (now.wrapping_sub(tick) << shift) as i64 >> shift;
        let period = until
            .map(|(now, at)| (apart(now), at.saturating_sub(ns)))
            .filter(|&(ticks, passed)| ticks > 0 && passed > 50_000_000)
            .map_or(f64::from(ctx.properties.limits.timestamp_period), |(ticks, passed)| passed as f64 / ticks as f64);
        let at = |now: u64| ns.saturating_add_signed((apart(now) as f64 * period).round() as i64);
        let mut runs: Vec<Run> = ran.into_iter().map(|(sent, [from, to])| Run { from: at(from), to: at(to), sent }).filter(|run| run.to >= run.from).collect();
        runs.sort_unstable_by_key(|run| (run.from, run.to));
        doing.sort_unstable_by_key(|&(_, from, _)| from);
        let mut out = Taken { sends: runs.len() as u32, missed, ..Taken::default() };
        let mut kinds = BTreeMap::<&'static str, (u32, u64)>::new();
        let mut reached = None;
        let mut first = 0;
        for run in &runs {
            let kind = kinds.entry(run.sent.kind).or_default();
            kind.0 += 1;
            kind.1 += run.to - run.from;
            let Some(over) = reached else {
                out.busy_ns += run.to - run.from;
                reached = Some(run.to);
                continue;
            };
            if run.from > over {
                while doing.get(first).is_some_and(|&(_, _, to)| to < over) {
                    first += 1;
                }
                out.gap(over, run, &doing[first..]);
            }
            out.busy_ns += run.to.saturating_sub(run.from.max(over));
            reached = Some(run.to.max(over));
        }
        if let (Some(opening), Some(over)) = (runs.first(), reached) {
            out.span_ns = over - opening.from;
        }
        let [graphics, compute] = [ctx.graphics_queue(), ctx.compute_queue()].map(|queue| (queue.family(), queue.index()));
        if compute != graphics {
            let on = |queue| runs.iter().filter(move |run| run.sent.queue == queue);
            let either = || runs.iter().filter(move |run| run.sent.queue == graphics || run.sent.queue == compute);
            out.compute_ns = busy(on(compute));
            out.both_ns = (busy(on(graphics)) + out.compute_ns).saturating_sub(busy(either()));
            out.switches = either().zip(either().skip(1)).filter(|(a, b)| a.sent.queue != b.sent.queue).count() as u32;
        }
        out.kinds = kinds.into_iter().map(|(kind, (count, ns))| (kind, count, ns)).collect();
        out.kinds.sort_unstable_by_key(|&(_, _, ns)| std::cmp::Reverse(ns));
        let mut signals = HashMap::<VkSemaphore, Vec<(u64, u64)>>::new();
        for run in &runs {
            for &(semaphore, value) in &run.sent.signals {
                signals.entry(semaphore).or_default().push((value, run.to));
            }
        }
        for (semaphore, value, told_ns) in told {
            let done = signals.get(&semaphore).and_then(|points| points.iter().filter(|(point, _)| *point == value).map(|(_, to)| *to).max());
            if let Some(late) = done.and_then(|done| told_ns.checked_sub(done)) {
                out.fences += 1;
                out.fence_ns += late;
                out.slowest_fence_ns = out.slowest_fence_ns.max(late);
            }
        }
        out.worst.sort_unstable_by_key(|gap| std::cmp::Reverse(gap.ns));
        out.worst.truncate(WORST);
        out
    }
}

impl Taken {
    fn gap(&mut self, from: u64, run: &Run, doing: &[(What, u64, u64)]) {
        let Run { from: to, sent, .. } = run;
        let causes = split(from, *to, sent);
        let mut during = [0; WHATS];
        let mut covered = [from; WHATS];
        let mut gated = false;
        for &(what, began, ended) in doing.iter().take_while(|&&(_, began, _)| began < *to) {
            let at = what as usize;
            gated |= what == What::Flip && ended >= from;
            let began = began.max(covered[at]);
            let ended = ended.min(*to);
            if ended > began {
                during[at] += ended - began;
                covered[at] = ended;
            }
        }
        self.gaps += 1;
        for (all, ns) in self.causes.iter_mut().zip(causes) {
            *all += ns;
        }
        for (all, ns) in self.during.iter_mut().zip(during) {
            *all += ns;
        }
        self.held[sent.story.held as usize] += causes[1];
        if gated {
            self.gated_ns += causes[0];
        }
        if sent.waits {
            self.after_wait_ns += causes[4];
        }
        self.worst.push(Gap {
            frame: sent.frame,
            ns: to - from,
            causes,
            during,
            held: sent.story.held,
            next: sent.kind,
            queue: sent.queue,
            waited: sent.waits,
            gated,
        });
        if self.worst.len() == 64 * WORST {
            self.worst.sort_unstable_by_key(|gap| std::cmp::Reverse(gap.ns));
            self.worst.truncate(WORST);
        }
    }
}
