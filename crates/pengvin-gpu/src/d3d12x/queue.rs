
use std::collections::{BTreeSet, HashMap, VecDeque};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Once, OnceLock};
use pengvin_probe::{Condvar, Mutex, MutexGuard};
use smallvec::SmallVec;
use std::time::{Duration, Instant};

use crate::d3d12x::backend::{self, QueueKind, VkCommandBuffer, VkResult, VkSemaphore};
use crate::d3d12x::{crumbs, fence, list, sync, textures};
use crate::host_rt::Holds;
use crate::object::{
    self, E_INVALIDARG, HRESULT, Iid, Object, QUEUE, S_OK, Table, This, guid,
};
use crate::resource::{self, PAGEABLE_IIDS};
use crate::vk::compose::Space;
use crate::vk::in_order;
use crate::vk::sent::idle;

mod by_label;
mod lead;
mod sender;

pub(super) use lead::{Leading, Sent};

const QUEUE_IIDS: [Iid; 4] = [
    guid(
        0x0ec870a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const TELL_UNSENT_AFTER: Duration = Duration::from_secs(1);
const TIMESTAMP_FREQUENCY: u64 = 100_000_000;
const PAGE: u64 = 64 << 10;
const SIGNALS_SLIDE_OVER: usize = 12;
const FEW_LISTS: usize = 8;

#[repr(C)]
struct CommandQueue {
    object: Object,
    kind: u32,
    desc: [u32; 4],
    lane: usize,
    pending_waits: Mutex<Vec<FenceWait>>,
}

impl Drop for CommandQueue {
    fn drop(&mut self) {
        let key = self as *const Self as usize;
        if sender::on() {
            sender::hand_and_wait(key, self.lane, SmallVec::new());
        }
        let mut order = order();
        let line = order.lines.remove(&key);
        if let Some(line) = &line {
            for n in line.ops.iter().filter_map(|p| p.barrier) {
                order.mappings.unapplied.remove(&n);
            }
        }
        if let Some(line) = &line
            && !line.ops.is_empty()
        {
            for p in &line.ops {
                if let Op::Present(_, _, _, token, plan) = p.op {
                    crate::pacing::presented(token, false, None);
                    if plan.is_some() {
                        crate::pacing::policy().settled();
                    }
                }
            }
            tracing::warn!(
                held = line.ops.len(),
                "a command queue released with work still waiting on fences no queue has signaled"
            );
        }
        drop(order);
        cpu_signaled();
        drop(line);
        sync::unassign(self.lane);
    }
}

enum Op {
    Execute(sync::Batch),
    Signal { fence: fence::FenceRef, sem: VkSemaphore, value: u64 },
    /// The planes, the title's frame current at PresentX (Anti-Lag's PRESENT index), and the token of the frame
    /// presented (its flip wait waits for it).
    Present(Vec<backend::PresentPlane>, u64, Option<crate::frame::QueuedPresent>, u64, Option<crate::pacing::Plan>),
    Mappings(Box<dyn FnOnce() + Send>),
}

struct FenceWait {
    fence: fence::FenceRef,
    sem: VkSemaphore,
    value: u64,
}

struct Showing {
    planes: Vec<backend::PresentPlane>,
    title_frame: u64,
    timing: Option<crate::frame::QueuedPresent>,
    token: u64,
    plan: Option<crate::pacing::Plan>,
    points: SmallVec<[TimelinePoint; 4]>,
    wait_fences: Vec<fence::FenceRef>,
    feed: sync::QueuedFeed,
}

impl Showing {
    fn show(self, lane: usize, lists: Option<lead::Send<'_>>) -> Option<Sent> {
        pengvin_core::diagnostics::perf::title::step(pengvin_core::diagnostics::perf::Subsystem::Queue);
        sender::presenting();
        let Self { planes, title_frame, timing, token, plan, points, wait_fences, feed } = self;
        let timing = timing.map(|call| {
            let hold_ns = crate::frame::monotonic_ns() - call.queued_at_ns;
            crate::light::Counter::Queue.add(hold_ns);
            (call, hold_ns)
        });
        let mut lead = Leading::new(lists, lead::shown(lane, points, wait_fences, feed));
        let _submitting = crate::um::bind_stats::submitting();
        crate::um::flush_at_queue_point();
        let shown = backend::present_planes(&planes, title_frame, timing, token, plan, &mut lead);
        in_order::Lead::alone(&mut lead);
        crate::pacing::presented(token, shown, sync::last_point(sync::GRAPHICS));
        crate::d3d12x::bound::presented();
        lead.lists_sent.take()
    }
}

struct Pending {
    waits: Vec<FenceWait>,
    dependencies: sync::Dependencies,
    hold: Option<Hold>,
    op: Op,
    after: u64,
    barrier: Option<u64>,
    given: u64,
    /// The sampled run and present boundary this batch was enqueued under, so a deferred send is
    /// timed against them rather than against whatever run and boundary are current when it goes.
    mark: Option<crate::frame::PresentMark>,
    structures: Option<Holds>,
    stood: Option<Instant>,
    stalled: bool,
    counted_long: bool,
    counted_hang: bool,
    saw_unsent: bool,
    given_ns: u64,
    blocked: idle::Held,
}

fn invalidate_feed() {
    if let Some(vk) = backend::initialized()
        && let Ok(provider) = vk.ctx.title_provider()
        && let Some(arena) = provider.arena()
    {
        arena.invalidate_feed();
    }
}

impl Pending {
    fn feed(&self, covered: u64) -> sync::QueuedFeed {
        let barrier = !self.waits.is_empty() || matches!(self.hold, Some(Hold::Memory(_)));
        sync::QueuedFeed { given: (!barrier).then_some(self.given), covered }
    }

    fn new(waits: Vec<FenceWait>, hold: Option<Hold>, op: Op) -> Self {
        Pending {
            waits,
            dependencies: sync::Dependencies::default(),
            hold,
            op,
            after: 0,
            barrier: None,
            given: 0,
            mark: None,
            structures: None,
            stood: None,
            stalled: false,
            counted_long: false,
            counted_hang: false,
            saw_unsent: false,
            given_ns: idle::asked_ns(),
            blocked: idle::Held::Sender,
        }
    }
}

#[derive(Clone)]
pub(crate) enum Hold {
    Memory(Gate),
    A8Copy(Arc<list::a8_copy::Copy>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Gate {
    pub at: u64,
    pub func: u32,
    pub reference: u64,
    pub mask: u64,
    pub wide: bool,
}

impl Gate {
    pub(crate) fn new(at: u64, func: u32, reference: u64, mask: u64, wide: bool) -> Option<Gate> {
        let aligned = at.is_multiple_of(if wide { 8 } else { 4 });
        ((2..=7).contains(&func) && at != 0 && aligned).then_some(Gate { at, func, reference, mask, wide })
    }

    pub(crate) fn met(&self, value: u64) -> bool {
        let value = value & self.mask;
        let reference = self.reference;
        match self.func {
            2 => value < reference,
            3 => value == reference,
            4 => value <= reference,
            5 => value > reference,
            6 => value != reference,
            _ => value >= reference,
        }
    }
}

struct Mark {
    released_in: Option<VkCommandBuffer>,
    value: u64,
    wide: bool,
    sem: VkSemaphore,
    point: u64,
    seq: u64,
}

impl Mark {
    fn shows(&self, at: u64, gate: &Gate) -> Option<u64> {
        match (self.wide, gate.wide) {
            (true, true) | (false, false) if at == gate.at => Some(self.value),
            (true, false) if at == gate.at => Some(self.value & 0xffff_ffff),
            (true, false) if at + 4 == gate.at => Some(self.value >> 32),
            _ => None,
        }
    }
}

static MARKED: Mutex<BTreeSet<u64>> = Mutex::new(BTreeSet::new());
pub(crate) fn marked(cmd: VkCommandBuffer, at: u64, value: u64, wide: bool, released: bool) {
    {
        let mut cells = MARKED.lock().unwrap_or_else(|e| e.into_inner());
        cells.insert(at);
        if wide {
            cells.insert(at + 4);
        }
    }
    sync::marked(cmd, sync::Marked { released_in: released.then_some(cmd), at, value, wide });
}

fn marker_written(gate: &Gate) -> bool {
    let cells = MARKED.lock().unwrap_or_else(|e| e.into_inner());
    cells.contains(&gate.at) || (gate.wide && cells.contains(&(gate.at + 4)))
}

type TimelinePoint = (VkSemaphore, u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Writer {
    Pending(VkSemaphore, u64, Option<TimelinePoint>),
    Finished(VkSemaphore, u64, Option<TimelinePoint>),
}

impl Writer {
    fn point(self) -> TimelinePoint {
        match self {
            Writer::Pending(sem, point, _) | Writer::Finished(sem, point, _) => (sem, point),
        }
    }

    fn also(self) -> Option<TimelinePoint> {
        match self {
            Writer::Pending(_, _, also) | Writer::Finished(_, _, also) => also,
        }
    }
}

struct Line {
    lane: usize,
    ops: VecDeque<Pending>,
    busy: bool,
    in_flight_given: Option<u64>,
}

#[derive(Default)]
struct Order {
    lines: HashMap<usize, Line>,
    marks: HashMap<u64, Vec<Mark>>,
    mappings: Barriers,
    given: u64,
    gpu_waits: Vec<(VkSemaphore, u64)>,
    applying: u32,
    lists_held: bool,
    lane_busy: [bool; sync::LANES],
    in_flight_gpu_waits: usize,
    /// Where the count of card memory waits is told, and what it was last told.
    card_waits_at: CardWaitsAt,
    card_waits_told: usize,
    mark_seq: u64,
}

/// The atomic an [`Order`] tells its count of card memory waits: [`CARD_WAITS`], or a test's own.
#[derive(Clone, Copy)]
struct CardWaitsAt(&'static AtomicUsize);

impl Default for CardWaitsAt {
    fn default() -> Self {
        Self(&CARD_WAITS)
    }
}

/// Page-mapping copies are applied as soon as handed: the kernel orders its page-table job against submissions, so earlier work reads the old mapping and later work the new one.
#[derive(Default)]
struct Barriers {
    asked: u64,
    unapplied: std::collections::BTreeSet<u64>,
}

impl Barriers {
    fn passed(&self, after: u64) -> bool {
        self.unapplied.first().is_none_or(|&first| first > after)
    }
}

impl Order {
    fn pop(&mut self, key: usize, invalidate: impl FnOnce()) -> Option<(Pending, sync::QueuedFeed)> {
        let pending = self.lines.get_mut(&key)?.ops.pop_front()?;
        // take_in numbers every line under ORDER before the ensuing dirty-page scan.
        let feed = pending.feed(self.given);
        // Even a Signal or empty Execute can consume a CPU wait without flushing.
        if feed.given.is_none() {
            invalidate();
        }
        Some((pending, feed))
    }

    fn sent(&mut self, (sem, point): (VkSemaphore, u64), marks: &[sync::Marked]) {
        let Some(vk) = backend::get() else {
            return;
        };
        self.sent_with((sem, point), marks, |sem| vk.semaphore_value(sem));
    }

    fn sent_with(
        &mut self,
        (sem, point): (VkSemaphore, u64),
        marks: &[sync::Marked],
        reached_value: impl Fn(VkSemaphore) -> u64,
    ) {
        let mut reached = SmallVec::<[TimelinePoint; 4]>::new();
        for m in marks {
            let cell = self.marks.entry(m.at).or_default();
            cell.retain(|w| {
                // A mark that still supplies a half the new mark does not cover stays, finished or
                // not: a wide mark keeps its high half under a later narrow mark at its address.
                if w.wide && !m.wide {
                    return true;
                }
                let at = match reached.iter().find(|r| r.0 == w.sem) {
                    Some(r) => r.1,
                    None => {
                        let at = reached_value(w.sem);
                        reached.push((w.sem, at));
                        at
                    }
                };
                at < w.point
            });
            self.mark_seq += 1;
            cell.push(Mark { released_in: m.released_in, value: m.value, wide: m.wide, sem, point, seq: self.mark_seq });
        }
        MARK_SEQ.store(self.mark_seq, Ordering::Release);
    }

    fn holding(&self, line: &Line) -> Option<Holds> {
        let front = line.ops.front()?;
        if line.busy || self.lane_busy.get(line.lane).copied().unwrap_or(false) {
            return Some(Holds::LINE);
        }
        if !ready(&front.waits) {
            return Some(Holds::FENCE);
        }
        if !self.mappings.passed(front.after) || self.held_for_apply(front) {
            return Some(Holds::COPY);
        }
        match &front.hold {
            Some(Hold::Memory(gate)) if !self.has_writer(gate) && !published_meets(gate) => Some(Holds::MEMORY),
            _ => None,
        }
    }

    fn graphics_starves(&self) -> bool {
        let fronts = || self.lines.values().filter_map(|line| Some((line.lane == sync::GRAPHICS, line.ops.front()?)));
        fronts().any(|(graphics, front)| graphics && front.structures.is_none())
            && fronts().any(|(graphics, _)| !graphics)
            && sync::lane_backlog(sync::GRAPHICS) < 2
    }

    fn goes_whole(&self, line: &Line) -> bool {
        let mut lists = 0;
        line.ops.iter().enumerate().all(|(at, op)| {
            let free = op.hold.is_none() && op.waits.is_empty() && self.mappings.passed(op.after);
            match &op.op {
                Op::Signal { .. } => free,
                Op::Execute(cmds) => {
                    let before = lists;
                    lists += cmds.len();
                    !op.dependencies.gpu_wait && (at == 0 || (free && (before.min(cmds.len()) <= FEW_LISTS)))
                }
                Op::Present(..) | Op::Mappings(..) => false,
            }
        })
    }

    fn worth_waiting(&self) -> Option<sender::Linger> {
        let mut lines = self.lines.values().filter(|line| !line.ops.is_empty());
        let line = lines.next()?;
        let only = lines.next().is_none();
        let alone = line.ops.len() == 1 && only;
        let joins = matches!(line.ops.front()?.op, Op::Execute(_)) && sync::lane_joins(line.lane);
        if only
            && joins
            && line.lane == sync::GRAPHICS
            && in_order::joins()
            && !sender::asked()
            && self.holding(line).is_none()
            && self.goes_whole(line)
            && sync::lane_is_deep(line.lane)
        {
            return Some(sender::Linger::Deep);
        }
        if !alone || !joins || self.holding(line).is_some() {
            return None;
        }
        Some(if sync::lane_backlog(line.lane) > 2 { sender::Linger::Whole } else { sender::Linger::Next })
    }

    fn earlier_in_flight(&self, key: usize, given: u64) -> bool {
        self.lines
            .iter()
            .any(|(&k, line)| k != key && line.in_flight_given.is_some_and(|g| g < given))
    }

    fn earlier_sendable(&self, key: usize, given: u64) -> bool {
        self.lines.iter().any(|(&k, line)| {
            k != key && line.ops.front().is_some_and(|f| f.given < given) && self.holding(line).is_none()
        })
    }

    fn earlier_unsent(&self, key: usize, given: u64) -> [u64; 4] {
        let mut by = [0; 4];
        for (&k, line) in &self.lines {
            if k == key {
                continue;
            }
            if line.in_flight_given.is_some_and(|g| g < given) {
                by[2] += 1;
            }
            let n = line.ops.iter().take_while(|o| o.given < given).count() as u64;
            if n == 0 {
                continue;
            }
            let at = match self.holding(line) {
                Some(Holds::FENCE) => 0,
                Some(Holds::MEMORY) => 1,
                Some(Holds::LINE) => 2,
                _ => 3,
            };
            by[at] += n;
        }
        by
    }

    fn gpu_waits_running(&mut self) -> &[(VkSemaphore, u64)] {
        let vk = backend::get();
        self.gpu_waits_running_with(|sem| vk.map_or(0, |vk| vk.semaphore_value(sem)))
    }

    fn gpu_waits_running_with(
        &mut self,
        reached_value: impl Fn(VkSemaphore) -> u64,
    ) -> &[(VkSemaphore, u64)] {
        self.gpu_waits.retain(|&(sem, point)| reached_value(sem) < point);
        self.publish_card_waits();
        &self.gpu_waits
    }

    /// A list with a memory wait the card runs is about to be sent: counted before its submission
    /// reads `pager_vram::staged`.
    fn card_wait_sending(&mut self) {
        self.in_flight_gpu_waits += 1;
        self.publish_card_waits();
    }

    /// The list [`Self::card_wait_sending`] counted was handed to the card at `point`, or its
    /// sending failed, perhaps once the list was sent (a retile flush after it can fail): then it
    /// is taken as sent at its lane's `last` point. It stays counted until the card reaches that
    /// point, whatever the title does with the list meanwhile.
    fn card_wait_sent(
        &mut self,
        point: Option<(VkSemaphore, u64)>,
        last: impl FnOnce() -> Option<(VkSemaphore, u64)>,
    ) {
        if let Some(point) = point.or_else(last) {
            self.gpu_waits.push(point);
            self.unnumber_copies();
        }
        self.in_flight_gpu_waits -= 1;
        self.publish_card_waits();
    }

    /// Tells `card_waits_at` ([`card_waits_running`]'s) how many lists with a memory wait the card
    /// runs are being sent or were sent and not seen passed, after every change of either, under
    /// the order's lock. Stored only when it changed, so most queue calls store nothing.
    fn publish_card_waits(&mut self) {
        let running = self.in_flight_gpu_waits + self.gpu_waits.len();
        if running != self.card_waits_told {
            self.card_waits_told = running;
            self.card_waits_at.0.store(running, Ordering::SeqCst);
        }
    }

    fn unnumber_copies(&mut self) {
        let dropped = self.mappings.unapplied.len() as u64;
        if dropped == 0 {
            return;
        }
        self.mappings.unapplied.clear();
        for op in self.lines.values_mut().flat_map(|l| l.ops.iter_mut()) {
            op.barrier = None;
        }
        static SEEN: Once = Once::new();
        SEEN.call_once(|| tracing::error!(dropped, "a memory wait the card runs is sent while page-mapping copies hold later work: they stop holding it until the wait finishes, since that work may write the value the card waits for"));
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct GateWriters {
    in_batch: bool,
    external: SmallVec<[TimelinePoint; 2]>,
}

struct SubmitSegment {
    cmd_end: usize,
    signals: SmallVec<[(fence::FenceRef, VkSemaphore, u64); 2]>,
}

struct CoalescedExecute {
    cmds: sync::Batch,
    segments: SmallVec<[SubmitSegment; 4]>,
    wait_fences: Vec<fence::FenceRef>,
    marks: Vec<sync::Marked>,
    feed: sync::QueuedFeed,
    readback: bool,
    joins: bool,
    counted_marks: u64,
    merged_ops: usize,
    rode_signals: usize,
}

impl CoalescedExecute {
    fn new(
        cmds: sync::Batch,
        wait_fences: Vec<fence::FenceRef>,
        marks: Vec<sync::Marked>,
        mark: Option<crate::frame::PresentMark>,
        feed: sync::QueuedFeed,
        readback: bool,
    ) -> Self {
        let cmd_end = cmds.len();
        let counted_marks = u64::from(mark.is_some() && !cmds.is_empty());
        let mut segments = SmallVec::new();
        segments.push(SubmitSegment { cmd_end, signals: SmallVec::new() });
        Self {
            cmds,
            segments,
            wait_fences,
            marks,
            feed,
            readback,
            joins: false,
            counted_marks,
            merged_ops: 1,
            rode_signals: 0,
        }
    }

    fn has_signals(&self) -> bool {
        self.segments.iter().any(|s| !s.signals.is_empty())
    }
}

impl Order {
    fn take_rider(
        &mut self,
        key: usize,
        waits: &[TimelinePoint],
        segments: &[SubmitSegment],
    ) -> Option<(fence::FenceRef, VkSemaphore, u64)> {
        let line = self.lines.get(&key)?;
        let next = line.ops.front()?;
        let Op::Signal { sem, value, .. } = next.op else {
            return None;
        };
        if !next.waits.is_empty()
            || next.hold.is_some()
            || !self.mappings.passed(next.after)
            || waits.iter().any(|&(ws, wv)| ws == sem && value <= wv)
            || segments
                .iter()
                .flat_map(|seg| seg.signals.iter())
                .any(|&(_, s, v)| s == sem && value <= v)
        {
            return None;
        }
        let rider = self.lines.get_mut(&key)?.ops.pop_front()?;
        match rider.op {
            Op::Signal { fence, sem, value } => Some((fence, sem, value)),
            _ => None,
        }
    }

    fn take_present(&mut self, key: usize, invalidate: impl FnOnce()) -> Option<Showing> {
        let next = self.lines.get(&key)?.ops.front()?;
        if !matches!(next.op, Op::Present(..))
            || !next.waits.is_empty()
            || next.hold.is_some()
            || !self.mappings.passed(next.after)
        {
            return None;
        }
        let (popped, feed) = self.pop(key, invalidate)?;
        let Op::Present(planes, title_frame, timing, token, plan) = popped.op else {
            unreachable!("checked Op::Present above");
        };
        Some(Showing { planes, title_frame, timing, token, plan, points: SmallVec::new(), wait_fences: Vec::new(), feed })
    }

    fn other_line_waits_on(&self, key: usize, sem: VkSemaphore) -> bool {
        self.lines.iter().any(|(&k, line)| {
            k != key && line.ops.front().is_some_and(|f| f.waits.iter().any(|w| w.sem == sem))
        })
    }

    fn structures_before(&self, key: usize, given: u64) -> bool {
        self.lines.iter().any(|(&k, line)| {
            k != key && line.ops.iter().take_while(|op| op.given < given).any(|op| op.structures.is_some())
        })
    }

    fn awaited_elsewhere(&self, key: usize, marks: &[sync::Marked]) -> bool {
        !marks.is_empty()
            && self.lines.iter().any(|(&k, line)| {
                k != key
                    && matches!(
                        line.ops.front().and_then(|f| f.hold.as_ref()),
                        Some(Hold::Memory(gate)) if !by_label::in_batch(gate, marks) && self.gate_in_batch(gate, marks).is_some_and(|w| w.in_batch)
                    )
            })
    }

    /// Resolves `gate` against both already-sent `self.marks` and `pending_marks` from earlier
    /// command buffers accumulated into the same unsubmitted batch.
    fn gate_in_batch(&self, gate: &Gate, pending_marks: &[sync::Marked]) -> Option<GateWriters> {
        #[derive(Clone, Copy)]
        enum Half {
            InBatch,
            External(TimelinePoint),
        }
        let mut value = 0_u64;
        let mut halves: [Option<Half>; 2] = [None, None];
        for (n, half) in [Some(gate.at), gate.wide.then(|| gate.at.wrapping_add(4))].into_iter().enumerate() {
            let Some(half) = half else { continue };
            let (low, below) = (half, half.wrapping_sub(4));
            let sent = [(low, self.marks.get(&low)), (below, self.marks.get(&below))]
                .into_iter()
                .flat_map(|(at, cell)| cell.into_iter().flatten().map(move |m| (at, m)))
                .filter(|&(at, m)| at == low || m.wide)
                .max_by_key(|(_, m)| m.seq)
                .map(|(at, m)| {
                    (
                        if at == low { m.value & 0xffff_ffff } else { m.value >> 32 },
                        Half::External((m.sem, m.point)),
                    )
                });
            let in_batch = pending_marks
                .iter()
                .rfind(|m| m.at == low || (m.at == below && m.wide))
                .map(|m| (if m.at == low { m.value & 0xffff_ffff } else { m.value >> 32 }, Half::InBatch));
            let (part, writer) = match (sent, in_batch) {
                (_, Some(batch_mark)) => batch_mark,
                (Some(sent_mark), None) => sent_mark,
                (None, None) => return None,
            };
            value |= part << (32 * n);
            halves[n] = Some(writer);
        }
        if !gate.met(value) {
            return None;
        }
        let mut writers = GateWriters::default();
        for writer in halves.into_iter().flatten() {
            match writer {
                Half::InBatch => writers.in_batch = true,
                Half::External((sem, pt)) => {
                    if let Some((_, existing)) = writers.external.iter_mut().find(|(s, _)| *s == sem) {
                        *existing = (*existing).max(pt);
                    } else {
                        writers.external.push((sem, pt));
                    }
                }
            }
        }
        Some(writers)
    }

    #[allow(clippy::too_many_arguments)]
    fn coalesce_execute(
        &mut self,
        key: usize,
        waits: &[TimelinePoint],
        mark: Option<crate::frame::PresentMark>,
        lane_sem: Option<VkSemaphore>,
        barrier_cmd: Option<VkCommandBuffer>,
        acc: &mut CoalescedExecute,
        mut invalidate: impl FnMut(),
        mut recorded_readback: impl FnMut(&[VkCommandBuffer]) -> bool,
    ) {
        let covered = |sem: VkSemaphore, point: u64| waits.iter().any(|&(ws, wv)| ws == sem && wv >= point);
        while let Some((lane, front)) = self.lines.get(&key).and_then(|l| Some((l.lane, l.ops.front()?))) {
            if !self.mappings.passed(front.after) || self.held_for_apply(front) {
                break;
            }
            if self.awaited_elsewhere(key, &acc.marks)
                || (front.structures.is_some() && self.structures_before(key, front.given))
            {
                break;
            }
            match &front.op {
                Op::Signal { .. } => {
                    if !may_ride(false, false, acc.readback) {
                        break;
                    }
                    let Some((fence, sem, value)) = self.take_rider(key, waits, &acc.segments) else {
                        break;
                    };
                    let current = acc.segments.last_mut().expect("at least one segment");
                    if current.signals.is_empty() {
                        current.signals.push((fence, sem, value));
                    } else if let Some(existing) = current.signals.iter_mut().find(|(_, s, _)| *s == sem) {
                        // Consecutive signals on the same fence with no intervening work or other fence.
                        *existing = (fence, sem, value);
                    } else {
                        // Vulkan leaves multiple signals in one VkSubmitInfo2 unordered relative to
                        // each other; emit a signal-only segment to preserve D3D12 queue signal
                        // order across distinct fences (e.g., F=1, G=1, F=2).
                        let mut signals = SmallVec::new();
                        signals.push((fence, sem, value));
                        acc.segments.push(SubmitSegment { cmd_end: acc.cmds.len(), signals });
                    }
                    acc.rode_signals += 1;
                    acc.merged_ops += 1;
                    if self.other_line_waits_on(key, sem) {
                        break;
                    }
                }
                Op::Execute(next_cmds) => {
                    if front.dependencies.gpu_wait || front.mark != mark {
                        break;
                    }
                    let joined = lane == sync::GRAPHICS && acc.joins;
                    if joined && acc.cmds.len().min(next_cmds.len()) > FEW_LISTS && sync::lane_is_deep(lane) {
                        break;
                    }
                    let after_signal = !acc.segments.last().expect("at least one segment").signals.is_empty();
                    let slides = after_signal
                        && (lane != sync::GRAPHICS || (joined && next_cmds.len() <= FEW_LISTS))
                        && acc.merged_ops < SIGNALS_SLIDE_OVER;
                    let starting_new_segment = after_signal && !slides;
                    if !front.waits.iter().all(|w| covered(w.sem, w.value)) {
                        break;
                    }
                    for wait in &front.waits {
                        crate::vk::labels::whole((wait.sem, wait.value));
                    }
                    let next_readback = recorded_readback(next_cmds);
                    if next_readback && acc.has_signals() {
                        break;
                    }
                    let need_barrier = match &front.hold {
                        None => false,
                        Some(Hold::A8Copy(_)) => break,
                        Some(Hold::Memory(gate)) => match self.gate_in_batch(gate, &acc.marks) {
                            Some(writers) => {
                                let mut flush = writers.in_batch;
                                let all_covered = writers.external.iter().all(|&(sem, pt)| {
                                    if Some(sem) != lane_sem && covered(sem, pt) && by_label::covers(self, (sem, pt), gate, lane) {
                                        return true;
                                    }
                                    flush = true;
                                    Some(sem) == lane_sem || sync::lane_passed(sem, pt)
                                });
                                if !all_covered || (flush && barrier_cmd.is_none()) {
                                    break;
                                }
                                flush
                            }
                            None if published_meets(gate) => false,
                            None => break,
                        },
                    };
                    let Some((popped, next_feed)) = self.pop(key, &mut invalidate) else {
                        break;
                    };
                    released_stand(&popped);
                    let Pending { waits: popped_waits, dependencies, op, mark: popped_mark, .. } = popped;
                    let Op::Execute(next_cmds) = op else {
                        unreachable!("checked Op::Execute above");
                    };
                    if starting_new_segment {
                        acc.segments.push(SubmitSegment {
                            cmd_end: acc.cmds.len(),
                            signals: SmallVec::new(),
                        });
                    }
                    if need_barrier && let Some(barrier) = barrier_cmd {
                        acc.cmds.push_barrier(barrier);
                    }
                    if popped_mark.is_some() && !next_cmds.is_empty() {
                        acc.counted_marks += 1;
                    }
                    acc.cmds.extend(next_cmds);
                    let end = acc.cmds.len();
                    let slid = if slides && !joined { 0 } else { acc.segments.len() - 1 };
                    for segment in &mut acc.segments[slid..] {
                        segment.cmd_end = end;
                    }
                    acc.merged_ops += 1;
                    acc.wait_fences.extend(popped_waits.into_iter().map(|w| w.fence));
                    acc.marks.extend(dependencies.marks);
                    acc.readback |= next_readback;
                    acc.feed.covered = next_feed.covered;
                    acc.feed.given = if acc.readback {
                        None
                    } else {
                        match (acc.feed.given, next_feed.given) {
                            (Some(_), Some(g)) => Some(g),
                            _ => None,
                        }
                    };
                }
                Op::Present(..) | Op::Mappings(..) => break,
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_execute<G: std::ops::DerefMut<Target = Order>>(
    mut order: G,
    key: usize,
    cmds: sync::Batch,
    waits: &[TimelinePoint],
    wait_fences: Vec<fence::FenceRef>,
    dependencies: sync::Dependencies,
    mark: Option<crate::frame::PresentMark>,
    mut feed: sync::QueuedFeed,
    dma: bool,
    has_staged: bool,
    lane_sem: Option<VkSemaphore>,
    barrier_cmd: Option<VkCommandBuffer>,
    invalidate: impl FnMut(),
    mut recorded_readback: impl FnMut(&[VkCommandBuffer]) -> bool,
    send: impl FnOnce(G, CoalescedExecute) -> G,
) -> G {
    let sync::Dependencies { marks, gpu_wait: has_gpu_wait } = dependencies;
    let readback = recorded_readback(&cmds);
    if readback || has_gpu_wait || has_staged {
        feed.given = None;
    }
    let mut acc = CoalescedExecute::new(cmds, wait_fences, marks, mark, feed, readback);
    acc.joins = in_order::joins();
    if !dma && !has_staged && !has_gpu_wait {
        order.coalesce_execute(
            key,
            waits,
            mark,
            lane_sem,
            barrier_cmd,
            &mut acc,
            invalidate,
            recorded_readback,
        );
    } else if may_ride(has_staged, dma, acc.readback)
        && let Some(rider) = order.take_rider(key, waits, &acc.segments)
    {
        acc.segments[0].signals.push(rider);
        acc.rode_signals += 1;
        acc.merged_ops += 1;
    }
    if let Some(mark) = mark
        && acc.counted_marks > 1
    {
        let merged = acc.counted_marks - 1;
        crate::frame::coalesce_title_submissions(mark, merged);
        #[cfg(feature = "frame-work")]
        super::work::coalesced(mark, merged);
    }
    send(order, acc)
}

impl Order {

    fn held_for_apply(&self, pending: &Pending) -> bool {
        self.applying > 0 && pending.dependencies.gpu_wait
            || self.lists_held && matches!(pending.op, Op::Execute(_))
    }

    fn has_writer(&self, gate: &Gate) -> bool {
        backend::get().is_some() && self.writer_points(gate).is_some()
    }

    #[cfg(test)]
    fn writer_with(
        &self,
        gate: &Gate,
        reached_value: impl Fn(VkSemaphore) -> u64,
    ) -> Option<(VkSemaphore, u64)> {
        self.found_writer(gate, reached_value).map(Writer::point)
    }

    fn sending_writer(&self, gate: &Gate) -> Option<Writer> {
        let vk = backend::get()?;
        self.found_writer(gate, |sem| vk.semaphore_value(sem))
    }

    fn found_writer(
        &self,
        gate: &Gate,
        reached_value: impl Fn(VkSemaphore) -> u64,
    ) -> Option<Writer> {
        let (first, second) = self.writer_points(gate)?;
        if reached_value(first.0) < first.1 {
            return Some(Writer::Pending(first.0, first.1, second));
        }
        if let Some((sem, point)) = second
            && reached_value(sem) < point
        {
            return Some(Writer::Pending(sem, point, Some(first)));
        }
        Some(Writer::Finished(first.0, first.1, second))
    }

    fn writer_points(&self, gate: &Gate) -> Option<(TimelinePoint, Option<TimelinePoint>)> {
        let mut value = 0_u64;
        let mut points: [Option<TimelinePoint>; 2] = [None, None];
        for (n, half) in [Some(gate.at), gate.wide.then(|| gate.at.wrapping_add(4))].into_iter().enumerate() {
            let Some(half) = half else { continue };
            let (low, below) = (half, half.wrapping_sub(4));
            let mark = [(low, self.marks.get(&low)), (below, self.marks.get(&below))]
                .into_iter()
                .flat_map(|(at, cell)| cell.into_iter().flatten().map(move |m| (at, m)))
                .filter(|&(at, m)| at == low || m.wide)
                .max_by_key(|(_, m)| m.seq)?;
            let part = if mark.0 == low { mark.1.value & 0xffff_ffff } else { mark.1.value >> 32 };
            value |= part << (32 * n);
            points[n] = Some((mark.1.sem, mark.1.point));
        }
        if !gate.met(value) {
            return None;
        }
        let first = points[0]?;
        // Two markers on one timeline semaphore (two submissions on one lane) are one wait, on the
        // later point: waiting on it covers the earlier one.
        Some(match points[1] {
            Some(other) if other.0 == first.0 => ((first.0, first.1.max(other.1)), None),
            other => (first, other),
        })
    }

    fn gate_writer_with(&self, gate: &Gate, recorded: bool, reached_value: impl Fn(VkSemaphore) -> u64) -> GateWriter {
        let previous = gate.at.wrapping_sub(4);
        let next = gate.at.wrapping_add(4);
        let mut seen = false;
        for (at, mark) in [previous, gate.at, next]
            .into_iter()
            .filter_map(|at| Some((at, self.marks.get(&at)?)))
            .flat_map(|(at, cell)| cell.iter().map(move |m| (at, m)))
        {
            if !(at == gate.at || (at == previous && mark.wide) || (at == next && gate.wide)) {
                continue;
            }
            if reached_value(mark.sem) < mark.point {
                return GateWriter::Sent;
            }
            seen = true;
        }
        if published_covers(gate) {
            return GateWriter::Hooked;
        }
        match (seen, recorded) {
            (true, _) => GateWriter::Done,
            (false, true) => GateWriter::Unsent,
            (false, false) => GateWriter::None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GateWriter {
    None,
    Unsent,
    Sent,
    Done,
    Hooked,
}

static ORDER: Mutex<Option<Order>> = Mutex::new(None);

struct OrderGuard(MutexGuard<'static, Option<Order>>);

impl std::ops::Deref for OrderGuard {
    type Target = Order;
    fn deref(&self) -> &Order {
        self.0.as_ref().expect("initialized when locked")
    }
}

impl std::ops::DerefMut for OrderGuard {
    fn deref_mut(&mut self) -> &mut Order {
        self.0.as_mut().expect("initialized when locked")
    }
}

fn order() -> OrderGuard {
    let mut g = ORDER.lock().unwrap_or_else(|e| e.into_inner());
    sender::take(g.get_or_insert_with(Order::default));
    OrderGuard(g)
}

fn ready(waits: &[FenceWait]) -> bool {
    let vk = backend::get();
    waits.iter().all(|wait| {
        wait.fence.submitted_value() >= wait.value
            || vk.as_ref().is_none_or(|vk| vk.semaphore_value(wait.sem) >= wait.value)
    })
}

fn enqueue(q: &CommandQueue, waits: Vec<FenceWait>, op: Op) {
    enqueue_all(q, SmallVec::from_buf([Pending::new(waits, None, op)]));
}

/// Preserve the boundary at enqueue, even if a worker delays submission.
fn note_boundaries(key: usize, pending: &[Pending]) {
    for item in pending {
        match &item.op {
            Op::Execute(cmds) => crate::vk::dlssg::enqueued(key, cmds),
            Op::Present(_, frame, ..) => crate::vk::dlssg::present_enqueued(key, *frame),
            _ => {}
        }
    }
}

fn enqueue_all(q: &CommandQueue, mut pending: SmallVec<[Pending; 1]>) {
    for item in &mut pending {
        if let Op::Execute(cmds) = &mut item.op
            && crate::host_rt::lists_given(cmds)
        {
            cmds.structures = true;
            item.structures = Some(Holds::default());
        }
    }
    let key = q as *const CommandQueue as usize;
    note_boundaries(key, &pending);
    if sender::on() {
        sender::hand(key, q.lane, pending);
        return;
    }
    let mut order = order();
    take_in(&mut order, key, q.lane, pending);
    drain(order, false);
}

fn enqueue_now(q: &CommandQueue, waits: Vec<FenceWait>, op: Op) -> u64 {
    if sender::on() {
        let key = q as *const CommandQueue as usize;
        let pending = SmallVec::from_buf([Pending::new(waits, None, op)]);
        note_boundaries(key, &pending);
        return sender::hand_and_present(key, q.lane, pending);
    }
    enqueue(q, waits, op);
    0
}

fn take_in(order: &mut Order, key: usize, lane: usize, pending: impl IntoIterator<Item = Pending>) {
    let card_waits = !order.gpu_waits_running().is_empty() || order.in_flight_gpu_waits > 0;
    let line = order.lines.entry(key).or_insert_with(|| Line {
        lane,
        ops: VecDeque::new(),
        busy: false,
        in_flight_given: None,
    });
    let mappings = &mut order.mappings;
    for mut p in pending {
        if matches!(p.op, Op::Mappings(..)) {
            invalidate_feed();
            // A copy that waits on a fence or behind other work can wait on work the title gives
            // later, so holding that work behind it could stand both still: it keeps the old order.
            let ordered = ready(&p.waits) && line.ops.iter().all(|o| o.barrier.is_some());
            if ordered && !card_waits {
                mappings.asked += 1;
                p.barrier = Some(mappings.asked);
                mappings.unapplied.insert(mappings.asked);
            }
        }
        p.after = p.barrier.map_or(mappings.asked, |n| n - 1);
        if let Op::Present(_, _, Some(timing), _, _) = &mut p.op {
            timing.queued_at_ns = crate::frame::monotonic_ns();
        }
        order.given += 1;
        p.given = order.given;
        line.ops.push_back(p);
    }
}

pub(crate) fn cpu_signaled() {
    if sender::on() {
        sender::call();
        return;
    }
    drain(order(), false);
}

/// Lists with a memory wait the card runs, being sent or sent and not seen passed: such a list
/// starts its work when the title writes that memory, with no queue point and so no prologue in
/// between. Counted from before its submission reads `pager_vram::staged` until the card reaches
/// its point.
static CARD_WAITS: AtomicUsize = AtomicUsize::new(0);

/// Whether a list with a memory wait the card runs may run ([`CARD_WAITS`]). No lock: one atomic
/// load, SeqCst for `pager_vram::place`'s handshake with the submission.
pub(crate) fn card_waits_running() -> bool {
    CARD_WAITS.load(Ordering::SeqCst) != 0
}

fn held(order: &mut Order, key: usize, by: Holds) {
    let Some(front) = order.lines.get_mut(&key).and_then(|l| l.ops.front_mut()) else { return };
    front.blocked = match by {
        Holds::LINE => idle::Held::Line,
        Holds::FENCE => idle::Held::Fence,
        Holds::COPY => idle::Held::Copy,
        _ => idle::Held::Memory,
    };
    if let Pending { op: Op::Execute(cmds), structures: Some(told), .. } = front
        && !told.has(by)
    {
        *told = told.with(by);
        crate::host_rt::held(cmds, by);
    }
}

fn drain(mut order: OrderGuard, sender: bool) {
    let _work = crate::frame::FrameWork::enter();
    #[cfg(test)]
    let _purge_guard = PURGE_TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    order.purge_freed();
    #[cfg(test)]
    drop(_purge_guard);
    let mut keys = SmallVec::<[usize; 8]>::new();
    let mut lingered = !sender;
    loop {
        if !std::mem::replace(&mut lingered, true) {
            if let Some(until) = order.worth_waiting() {
                drop(order);
                sender::linger(until);
                order = self::order();
                if until == sender::Linger::Deep {
                    lingered = false;
                    continue;
                }
            }
        }
        let mut progressed = false;
        keys.clear();
        keys.extend(order.lines.keys().copied());
        // Check queues with a ready page-mapping copy at the front first so `pengvin-remaps`
        // receives the next legal copy (once earlier-given work is sent) before this drain
        // blocks in prologue recording or `vkQueueSubmit2` for later work.
        let graphics_first = order.graphics_starves();
        keys.sort_by_key(|key| {
            let line = order.lines.get(key);
            let front = line.and_then(|l| l.ops.front());
            let first = line.is_some_and(|l| l.lane == sync::GRAPHICS) && front.is_some_and(|f| f.structures.is_none());
            let later = graphics_first && !first;
            let given = front.map_or(0, |f| f.given);
            (!matches!(front.map(|f| &f.op), Some(Op::Mappings(..))), later, given)
        });
        'lines: for &key in &keys {
            while order.lines.contains_key(&key) {
                let Some(line) = order.lines.get(&key) else {
                    break;
                };
                let Some(front) = line.ops.front() else {
                    break;
                };
                let lane_is_busy = order.lane_busy.get(line.lane).copied().unwrap_or(false);
                if line.busy || lane_is_busy || !ready(&front.waits) {
                    let by = if line.busy || lane_is_busy { Holds::LINE } else { Holds::FENCE };
                    held(&mut order, key, by);
                    break;
                }
                if !order.mappings.passed(front.after) || order.held_for_apply(front) {
                    held(&mut order, key, Holds::COPY);
                    break;
                }
                let mut also = None;
                let mut label = None;
                let writer = match &front.hold {
                    Some(Hold::Memory(gate)) => match order.sending_writer(gate) {
                        Some(writer) => {
                            also = writer.also();
                            label = order.label(gate, writer.point());
                            Some(writer.point())
                        }
                        None if published_meets(gate) => None,
                        None => {
                            stand(&mut order, key);
                            held(&mut order, key, Holds::MEMORY);
                            break;
                        }
                    },
                    _ => None,
                };
                // The card changes the mapping after what was sent before the copy is applied: what
                // the title gave before it and is in flight or can go now is sent first.
                if front.barrier.is_some() && order.earlier_in_flight(key, front.given) {
                    held(&mut order, key, Holds::COPY);
                    break;
                }
                if front.barrier.is_some() && order.earlier_sendable(key, front.given) {
                    held(&mut order, key, Holds::COPY);
                    progressed = true;
                    break;
                }
                let lane = line.lane;
                let Some((popped, feed)) = order.pop(key, invalidate_feed) else {
                    break;
                };
                released_stand(&popped);
                let Pending { waits, dependencies, op, hold, barrier, given, mark, given_ns, blocked, .. } = popped;
                let story = idle::story(given_ns, blocked);
                let _story = idle::telling(story);
                let (mut points, wait_fences): (SmallVec<[TimelinePoint; 4]>, Vec<_>) =
                    waits.into_iter().map(|wait| ((wait.sem, wait.value), wait.fence)).unzip();
                let noted = writer.zip(label).filter(|(point, _)| !points.contains(point));
                points.extend(writer);
                points.extend(also);
                let _label = crate::vk::labels::hold(noted);
                progressed = true;
                let mut staged = None;
                let op = match (hold, op) {
                    (Some(Hold::A8Copy(copy)), Op::Execute(cmds)) => {
                        staged = Some(copy);
                        Op::Execute(cmds)
                    }
                    (_, op) => op,
                };
                match op {
                    Op::Execute(cmds) if cmds.is_empty() && points.is_empty() && staged.is_none() => {}
                    Op::Execute(cmds) => {
                        let has_gpu_wait = dependencies.gpu_wait;
                        // A DMA lane may send a retile flush after the lists (`flush_after_dma`),
                        // which a `Signal` of its own waits for and one in the lists' batch would not;
                        // an A8 copy's record can fail before the send.
                        let vk = backend::get();
                        let dma = vk.is_some_and(|vk| vk.lane_is_dma(lane));
                        let lane_sem = (!dma && staged.is_none() && !has_gpu_wait).then(|| sync::lane_semaphore(lane)).flatten();
                        let barrier_cmd = (!dma && staged.is_none() && !has_gpu_wait)
                            .then(|| vk.and_then(|vk| vk.lane_barrier_cmd(lane)))
                            .flatten();
                        order = dispatch_execute(
                            order,
                            key,
                            cmds,
                            &points,
                            wait_fences,
                            dependencies,
                            mark,
                            feed,
                            dma,
                            staged.is_some(),
                            lane_sem,
                            barrier_cmd,
                            invalidate_feed,
                            super::readback::recorded_on,
                            |order, acc| {
                                for _ in 0..acc.rode_signals {
                                    super::sends::behind(true, true);
                                }
                                if order.lines.get(&key).and_then(|l| l.ops.front()).is_some_and(|p| matches!(p.op, Op::Signal { .. })) {
                                    super::sends::behind(true, false);
                                }
                                let CoalescedExecute { cmds, segments, wait_fences, mut marks, feed, merged_ops, readback, .. } = acc;
                                let carries = lane == sync::GRAPHICS
                                    && !readback
                                    && !has_gpu_wait
                                    && staged.is_none()
                                    && in_order::carries()
                                    && sync::lane_is_deep(lane);
                                let mut order = order;
                                let showing = carries.then(|| order.take_present(key, invalidate_feed)).flatten();
                                let send = |order| {
                                    let mut point = None;
                                    let mut order = unlocked_submit(order, key, lane, Some(given), || {
                                        let lists = |tail: Option<sync::Tailing<'_>>| {
                                            execute_now(lane, cmds, &points, wait_fences, staged, &segments, merged_ops, mark, feed, tail)
                                        };
                                        let sent = match showing {
                                            Some(showing) => showing.show(lane, Some(Box::new(lists))),
                                            None => Some(lists(None)),
                                        };
                                        point = match sent {
                                            Some(Err(res)) => {
                                                marks.iter_mut().for_each(|mark| mark.released_in = None);
                                                refused(lane, res, &points, &marks)
                                            }
                                            sent => sent.and_then(Result::ok).flatten(),
                                        };
                                    });
                                    if let Some(point) = point {
                                        order.sent(point, &marks);
                                    }
                                    (order, point)
                                };
                                let reached = |sem| vk.map_or(0, |vk| vk.semaphore_value(sem));
                                send_counted(order, has_gpu_wait, send, || sync::last_point(lane), reached)
                            },
                        );
                    }
                    Op::Signal { fence, sem, value } => {
                        order = unlocked_submit(order, key, lane, Some(given), || {
                            if let Ok(point) = signal_now(lane, &points, sem, value) {
                                fence.mark_submitted(value);
                                let mut fences = wait_fences;
                                // One reference covers a fence used as both a wait and a signal.
                                fences.retain(|wait| wait.this() != fence.this());
                                fences.push(fence);
                                fence::track_submitted_fences(fences, point);
                            }
                        });
                    }
                    Op::Present(planes, title_frame, timing, token, plan) => {
                        let showing = Showing { planes, title_frame, timing, token, plan, points, wait_fences, feed };
                        order = unlocked(order, key, || {
                            showing.show(lane, None);
                        });
                    }
                    Op::Mappings(apply) => {
                        if let Some(l) = order.lines.get_mut(&key) {
                            l.busy = true;
                        }
                        let earlier = order.earlier_unsent(key, given);
                        if earlier.iter().any(|&n| n > 0) {
                            static SEEN: Once = Once::new();
                            SEEN.call_once(|| tracing::warn!(fence = earlier[0], memory = earlier[1], busy = earlier[2], other = earlier[3], "a page-mapping copy is handed while work the title gave before it is not sent: that work runs under the copy's mapping"));
                        }
                        let apply = Box::new(move || {
                            apply();
                            invalidate_feed();
                            drop(wait_fences);
                        });
                        if let Some((_, _, apply)) = remap((key, barrier, apply)) {
                            order = unlocked(order, key, || {
                                card_waits_finished();
                                apply();
                            });
                            order.applying -= 1;
                            if let Some(n) = barrier {
                                order.mappings.unapplied.remove(&n);
                            }
                        }
                    }
                }
                if sender {
                    lingered = false;
                    break 'lines;
                }
            }
        }
        if !progressed {
            break;
        }
    }
}

type Remap = (usize, Option<u64>, Box<dyn FnOnce() + Send>);

static POST_REMAP_DRAIN: (Mutex<bool>, Condvar) = (Mutex::new(false), Condvar::new());

pub(crate) fn start_drain() {
    static DRAINER: Once = Once::new();
    DRAINER.call_once(|| {
        reserve_published();
        sender::start();
        let spawned = crate::host_thread::spawn(pengvin_linux::thread::Class::Present, "pengvin-drain", || {
            crate::topology::pin_background_worker();
            let (pending, wake) = &POST_REMAP_DRAIN;
            let mut stuck = None;
            loop {
                {
                    let mut p = pending.lock().unwrap_or_else(|e| e.into_inner());
                    while !*p {
                        let (guard, timeout) = wake.wait_timeout(p, TICK).unwrap_or_else(|e| e.into_inner());
                        p = guard;
                        if timeout.timed_out() {
                            break;
                        }
                    }
                    *p = false;
                }
                tell_unsent(&mut stuck);
                cpu_signaled();
            }
        });
        if let Err(error) = spawned {
            tracing::warn!(%error, "the drain thread did not start: waits on the title's stores depend on other drains");
        }
    });
}

fn tell_unsent(stuck: &mut Option<((u64, u64), Instant)>) {
    let Some(wanted) = pengvin_linux::crash::external::ahead_of_sent() else {
        *stuck = None;
        return;
    };
    match stuck {
        Some((same, since)) if *same == wanted => {
            if since.elapsed() >= TELL_UNSENT_AFTER {
                pengvin_linux::crash::external::unsent(wanted.0, wanted.1, &unsent(wanted));
            }
        }
        _ => *stuck = Some((wanted, Instant::now())),
    }
}

fn unsent((address, target): (u64, u64)) -> String {
    let reaches = |pending: &Pending| {
        matches!(&pending.op, Op::Signal { fence, value, .. } if fence.polled_at() == address && *value >= target)
    };
    let mut told = String::new();
    let (lost, by) = *REFUSED.lock().unwrap_or_else(|e| e.into_inner());
    if lost > 0 {
        let _ = write!(told, ", {lost} lists refused with {by}");
    }
    let (unread, mut here) = sender::unread(reaches).unwrap_or_default();
    if unread > 0 {
        let _ = write!(told, ", {unread} not taken by the send thread");
    }
    let Ok(order) = ORDER.try_lock() else {
        return format!("the queues are being sent{told}");
    };
    let mut lines: Vec<&Line> = order.iter().flat_map(|order| order.lines.values()).filter(|line| line.busy || !line.ops.is_empty()).collect();
    lines.sort_by_key(|line| line.lane);
    for (at, line) in lines.iter().enumerate() {
        here |= line.ops.iter().any(reaches);
        let _ = write!(told, ", queue {} holds {}", queue_name(&lines, at), line.ops.len());
        let Some((order, front)) = order.as_ref().zip(line.ops.front()) else {
            continue;
        };
        told.push_str(match order.holding(line) {
            Some(Holds::LINE) => " behind one being sent",
            Some(Holds::COPY) => " behind a page move",
            Some(Holds::MEMORY) => " behind a wait on memory",
            Some(_) => " behind a fence",
            None => " free to go",
        });
        if let Some(wait) = front.waits.iter().find(|wait| !ready(std::slice::from_ref(wait))) {
            let _ = write!(told, " at {} that waits for {}", wait.fence.submitted_value(), wait.value);
        } else if let Some(Hold::Memory(gate)) = &front.hold {
            tell_gate(&mut told, gate, &lines, order);
        }
    }
    let whose = if here { "PengVIn holds the work that reaches it" } else { "PengVIn does not hold the work that reaches it" };
    format!("{whose}{told}")
}

static REFUSED: Mutex<(u32, VkResult)> = Mutex::new((0, 0));

pub(super) fn count_refused(res: VkResult) {
    let mut refused = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
    *refused = (refused.0 + 1, res);
}

fn refused(lane: usize, res: VkResult, waits: &[TimelinePoint], marks: &[sync::Marked]) -> Option<TimelinePoint> {
    if res == backend::VK_ERROR_DEVICE_LOST {
        return None;
    }
    count_refused(res);
    let vk = backend::get()?;
    let point = sync::last_point(lane).or_else(|| sync::submit_empty_on(lane).ok().flatten());
    if !card_waits_running() {
        for &(sem, value) in waits.iter().chain(&point) {
            vk.ctx.wait_card(sem, value).ok()?;
        }
    }
    marks.iter().for_each(write_mark);
    point
}

fn write_mark(mark: &sync::Marked) {
    let word = |at: u64, value: u32| {
        if at.is_multiple_of(4) && crumbs::peek(at, &mut [0; 4]) {
            unsafe { AtomicU32::from_ptr(at as *mut u32) }.store(value, Ordering::Release);
        }
    };
    if mark.wide && mark.at.is_multiple_of(8) && crumbs::peek(mark.at, &mut [0; 8]) {
        unsafe { AtomicU64::from_ptr(mark.at as *mut u64) }.store(mark.value, Ordering::Release);
        return;
    }
    if mark.wide {
        word(mark.at + 4, (mark.value >> 32) as u32);
    }
    word(mark.at, mark.value as u32);
}

fn queue_name(lines: &[&Line], at: usize) -> String {
    let lane = lines[at].lane;
    if lines.iter().filter(|line| line.lane == lane).count() < 2 {
        return lane.to_string();
    }
    let before = lines[..at].iter().filter(|line| line.lane == lane).count();
    format!("{lane}{}", char::from(b'a' + before.min(25) as u8))
}

fn tell_gate(told: &mut String, gate: &Gate, lines: &[&Line], order: &Order) {
    let _ = write!(told, " in {:#x}", gate.at);
    let mut bytes = [0; 8];
    if crumbs::peek(gate.at, &mut bytes[..if gate.wide { 8 } else { 4 }]) {
        let value = u64::from_le_bytes(bytes);
        let _ = write!(told, " at {}", value & gate.mask);
        if gate.met(value) {
            told.push_str(" that is there already");
            return;
        }
    }
    let _ = write!(told, " that waits for {}{}", if gate.func == 3 { "exactly " } else { "" }, gate.reference);
    let written = |pending: &Pending| {
        pending.dependencies.marks.iter().find_map(|mark| {
            Mark { released_in: None, value: mark.value, wide: mark.wide, sem: 0, point: 0, seq: 0 }
                .shows(mark.at, gate)
                .filter(|&value| gate.met(value))
        })
    };
    let writer = lines
        .iter()
        .enumerate()
        .find_map(|(at, line)| line.ops.iter().enumerate().find_map(|(before, op)| Some((at, before, written(op)?))));
    match writer {
        Some((at, before, value)) => {
            let _ = write!(told, " from queue {} after {before}", queue_name(lines, at));
            if value & gate.mask != gate.reference {
                let _ = write!(told, " as {}", value & gate.mask);
            }
        }
        None if published_covers(gate) => told.push_str(" from the title"),
        None if marker_written(gate) => told.push_str(" from a list not handed in"),
        None => told.push_str(" from nowhere"),
    }
    let sent = order.marks.get(&gate.at).into_iter().flatten().filter_map(|mark| Some((mark.seq, mark.shows(gate.at, gate)?))).max();
    if let Some((_, value)) = sent {
        let _ = write!(told, " last sent {}", value & gate.mask);
    }
}

fn wake_drain() {
    if sender::on() {
        sender::call();
        return;
    }
    let (pending, wake) = &POST_REMAP_DRAIN;
    let mut p = pending.lock().unwrap_or_else(|e| e.into_inner());
    if !*p {
        *p = true;
        wake.notify_one();
    }
}

const PUBLISHED_ROOM: usize = 4096;

fn reserve_published() {
    static RESERVED: Once = Once::new();
    RESERVED.call_once(|| {
        PUBLISHED.lock().unwrap_or_else(|e| e.into_inner()).reserve(PUBLISHED_ROOM);
    });
}

/// The words the title stored itself and its store hook published: the address and the value last
/// seen there ([`title_stored`]). A leaf lock: nothing is taken while it is held, and the hook
/// never takes `ORDER`.
static PUBLISHED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());

pub(crate) fn title_stored(at: u64, value: u64, init: bool) {
    reserve_published();
    {
        let mut published = PUBLISHED.lock().unwrap_or_else(|e| e.into_inner());
        match published.iter_mut().find(|(a, _)| *a == at) {
            Some((_, seen)) => *seen = if init { value } else { (*seen).max(value) },
            None => published.push((at, value)),
        }
    }
    wake_drain();
}

fn published_meets(gate: &Gate) -> bool {
    PUBLISHED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|&(at, value)| Mark { released_in: None, value, wide: true, sem: 0, point: 0, seq: 0 }.shows(at, gate).is_some_and(|v| gate.met(v)))
}

fn published_covers(gate: &Gate) -> bool {
    let end = gate.at + if gate.wide { 8 } else { 4 };
    PUBLISHED.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(at, _)| at < end && at + 8 > gate.at)
}

fn published_could_meet(gate: &Gate) -> bool {
    PUBLISHED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .any(|&(at, value)| Mark { released_in: None, value, wide: true, sem: 0, point: 0, seq: 0 }.shows(at, gate).is_some())
}

/// How long a memory wait stands on a published word alone (no marker sent) before it is said
/// to stand long. Measured: the title's store comes every 72.5 ms at the median, and the
/// longest gap was 2.5 s.
const STORE_LONG_AFTER: Duration = Duration::from_secs(5);

const STALL_AFTER: Duration = Duration::from_millis(100);

const TICK: Duration = Duration::from_millis(100);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stand {
    Unsent,
    Nothing,
}

impl Stand {
    fn name(self) -> &'static str {
        match self {
            Stand::Unsent => "unsent",
            Stand::Nothing => "none",
        }
    }
}

fn stand_cause(front: &Pending) -> Stand {
    if front.saw_unsent { Stand::Unsent } else { Stand::Nothing }
}

fn released_stand(front: &Pending) {
    let Some(Hold::Memory(gate)) = &front.hold else {
        return;
    };
    if !front.stalled {
        return;
    }
    match stand_cause(front) {
        Stand::Unsent => {}
        Stand::Nothing => {
            static SEEN: Mutex<Vec<u64>> = Mutex::new(Vec::new());
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            if seen.len() < 64 && !seen.contains(&gate.at) {
                seen.push(gate.at);
                let stood_ms = front.stood.map_or(0, |since| since.elapsed().as_millis() as u64);
                tracing::warn!(at = format_args!("{:#x}", gate.at), func = gate.func, reference = gate.reference, stood_ms, "a wait on memory stood with no writer known");
            }
        }
    }
}

fn stand(order: &mut Order, key: usize) {
    let Some(front) = order.lines.get(&key).and_then(|l| l.ops.front()) else {
        return;
    };
    let Some(Hold::Memory(gate)) = &front.hold else {
        return;
    };
    let gate = *gate;
    let (stood, done) = (front.stood, front.counted_long || front.counted_hang);
    let now = Instant::now();
    let Some(since) = stood else {
        if let Some(front) = order.lines.get_mut(&key).and_then(|l| l.ops.front_mut()) {
            front.stood = Some(now);
        }
        return;
    };
    let unsent = !front.saw_unsent
        && order.gate_writer_with(&gate, marker_written(&gate), |sem| backend::initialized().map_or(0, |vk| vk.semaphore_value(sem)))
            == GateWriter::Unsent;
    if let Some(front) = order.lines.get_mut(&key).and_then(|l| l.ops.front_mut()) {
        front.saw_unsent |= unsent;
    }
    if done || now.duration_since(since) < STALL_AFTER {
        return;
    }
    // A marker sent and not finished is a writer known: the part is not marked for the release
    // count, but a hang is a hang, so at 5 s it is counted with the cause "sent".
    if order.gate_writer_with(&gate, false, |sem| backend::initialized().map_or(0, |vk| vk.semaphore_value(sem))) == GateWriter::Sent {
        if now.duration_since(since) >= STORE_LONG_AFTER {
            count_hang(order, key, &gate, "sent");
        }
        return;
    }
    if published_could_meet(&gate) {
        if now.duration_since(since) >= STORE_LONG_AFTER {
            if let Some(front) = order.lines.get_mut(&key).and_then(|l| l.ops.front_mut()) {
                front.counted_long = true;
            }
            static SEEN_LONG: Mutex<Vec<u64>> = Mutex::new(Vec::new());
            let mut seen = SEEN_LONG.lock().unwrap_or_else(|e| e.into_inner());
            if seen.len() < 64 && !seen.contains(&gate.at) {
                seen.push(gate.at);
                let published = PUBLISHED.lock().unwrap_or_else(|e| e.into_inner()).iter()
                    .find(|&&(at, value)| Mark { released_in: None, value, wide: true, sem: 0, point: 0, seq: 0 }.shows(at, &gate).is_some())
                    .map(|&(_, v)| v);
                tracing::warn!(
                    at = format_args!("{:#x}", gate.at),
                    func = gate.func,
                    reference = gate.reference,
                    published = format_args!("{:#x}", published.unwrap_or(0)),
                    "a wait on memory stands on a title store that does not come"
                );
            }
        }
        return;
    }
    let Some(front) = order.lines.get_mut(&key).and_then(|l| l.ops.front_mut()) else {
        return;
    };
    front.stalled = true;
    if now.duration_since(since) < STORE_LONG_AFTER {
        return;
    }
    let cause = stand_cause(front).name();
    count_hang(order, key, &gate, cause);
}

fn count_hang(order: &mut Order, key: usize, gate: &Gate, cause: &str) {
    let Some(front) = order.lines.get_mut(&key).and_then(|l| l.ops.front_mut()) else {
        return;
    };
    if front.counted_hang {
        return;
    }
    front.counted_hang = true;
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    if LOGGED.fetch_add(1, Ordering::Relaxed) < 64 {
        tracing::warn!(at = format_args!("{:#x}", gate.at), func = gate.func, reference = gate.reference, cause, "a wait on memory stands 5 s with no writer sent");
    }
}

pub(crate) fn released(start: u64, len: u64) {
    #[cfg(test)]
    let _purge_guard = PURGE_TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    released_inner(start, len);
}

fn released_inner(start: u64, len: u64) {
    if len == 0 {
        return;
    }
    let end = start.saturating_add(len);
    MARKED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .extract_if(start.saturating_sub(3)..end, |_| true)
        .for_each(drop);
    PUBLISHED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .retain(|&(at, _)| !(at < end && at.saturating_add(8) > start));
    let upto = MARK_SEQ.load(Ordering::Acquire);
    PURGES.lock().unwrap_or_else(|e| e.into_inner()).push((start, end, upto));
    PURGES_ANY.store(true, Ordering::Release);
}

static PURGES: Mutex<Vec<(u64, u64, u64)>> = Mutex::new(Vec::new());
static PURGES_ANY: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
static PURGE_TEST_LOCK: std::sync::RwLock<()> = std::sync::RwLock::new(());

static MARK_SEQ: AtomicU64 = AtomicU64::new(0);

impl Order {
    fn purge_freed(&mut self) {
        if !PURGES_ANY.swap(false, Ordering::AcqRel) {
            return;
        }
        let purges = std::mem::take(&mut *PURGES.lock().unwrap_or_else(|e| e.into_inner()));
        for (start, end, upto) in purges {
            let words = end.saturating_sub(start) / 4 + 2;
            let covers = |at: u64, m: &Mark| m.seq <= upto && at < end && at.saturating_add(if m.wide { 8 } else { 4 }) > start;
            if words <= self.marks.len() as u64 {
                for at in ((start.saturating_sub(4) & !3)..end).step_by(4) {
                    if let Some(cell) = self.marks.get_mut(&at) {
                        cell.retain(|m| !covers(at, m));
                    }
                }
            } else {
                for (&at, cell) in &mut self.marks {
                    cell.retain(|m| !covers(at, m));
                }
            }
        }
        self.marks.retain(|_, cell| !cell.is_empty());
    }
}

/// Applies a handed copy on the mapping thread, in the order handed, without waiting for the card's
/// work (see [`Barriers`]) except a memory wait the card runs: that could wait on work held behind
/// the copy while the kernel holds the page-table change behind it.
fn remap(job: Remap) -> Option<Remap> {
    static REMAPS: LazyLock<Mutex<std::sync::mpsc::Sender<Remap>>> = LazyLock::new(|| {
        let (send, taken) = std::sync::mpsc::channel::<Remap>();
        start_drain();
        let _ = pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Present, "pengvin-remaps", 0, move || {
            crate::topology::pin_background_worker();
            for (key, barrier, apply) in taken {
                card_waits_finished();
                apply();
                let mut order = order();
                order.applying -= 1;
                if let Some(l) = order.lines.get_mut(&key) {
                    l.busy = false;
                }
                if let Some(n) = barrier {
                    order.mappings.unapplied.remove(&n);
                }
                drop(order);
                wake_drain();
            }
        });
        Mutex::new(send)
    });
    REMAPS.lock().unwrap_or_else(|e| e.into_inner()).send(job).err().map(|e| e.0)
}

fn card_waits_finished() {
    loop {
        let running = {
            let mut order = order();
            let running = order.gpu_waits_running().to_vec();
            if running.is_empty() {
                order.applying += 1;
                return;
            }
            running
        };
        if !backend::get().is_some_and(|vk| vk.wait_semaphores(&running, false, u64::MAX)) {
            order().applying += 1;
            return;
        }
    }
}

const ONE_SEND: Duration = Duration::from_micros(100);

pub(crate) fn past_card_waits(timeout: Duration, work: &mut dyn FnMut()) {
    let until = Instant::now() + timeout;
    loop {
        let running = {
            let mut order = order();
            let running = order.gpu_waits_running().to_vec();
            if running.is_empty() && order.in_flight_gpu_waits == 0 {
                order.applying += 1;
                break;
            }
            running
        };
        let left = until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return;
        }
        let passed = !running.is_empty()
            && backend::get().is_some_and(|vk| vk.wait_semaphores(&running, false, sync::nanos(left)));
        if !passed {
            std::thread::sleep(ONE_SEND.min(left));
        }
    }
    work();
    order().applying -= 1;
    wake_drain();
}

pub(crate) fn with_lists_held(work: &mut dyn FnMut()) -> bool {
    struct Release;
    impl Drop for Release {
        fn drop(&mut self) {
            order().lists_held = false;
            wake_drain();
        }
    }
    {
        let mut order = order();
        if order.lists_held || order.in_flight_gpu_waits != 0 || !order.gpu_waits_running().is_empty() {
            return false;
        }
        order.lists_held = true;
    }
    let _release = Release;
    work();
    true
}

fn unlocked(mut order: OrderGuard, key: usize, work: impl FnOnce()) -> OrderGuard {
    if let Some(l) = order.lines.get_mut(&key) {
        l.busy = true;
    }
    drop(order);
    work();
    let mut order = self::order();
    if let Some(l) = order.lines.get_mut(&key) {
        l.busy = false;
    }
    order
}

/// Sends lists through `send`, which hands the order back with the point they were sent at, if
/// any. A list with a memory wait the card runs (`card_wait`) is counted from before `send`, so
/// before its submission reads `pager_vram::staged`, until the card reaches that point
/// (`reached`), or the lane's `last` point if `send` gave none: the send may have failed once the
/// lists went out (a retile flush after them).
fn send_counted<G: std::ops::DerefMut<Target = Order>>(
    mut order: G,
    card_wait: bool,
    send: impl FnOnce(G) -> (G, Option<(VkSemaphore, u64)>),
    last: impl FnOnce() -> Option<(VkSemaphore, u64)>,
    reached: impl Fn(VkSemaphore) -> u64,
) -> G {
    if card_wait {
        order.card_wait_sending();
    }
    let (mut order, point) = send(order);
    if card_wait {
        order.gpu_waits_running_with(reached);
        order.card_wait_sent(point, last);
    }
    order
}

fn unlocked_submit(
    mut order: OrderGuard,
    key: usize,
    lane: usize,
    given: Option<u64>,
    work: impl FnOnce(),
) -> OrderGuard {
    claim_submit(&mut order, key, lane, given);
    drop(order);
    work();
    finish_submit(key, lane)
}

fn claim_submit(order: &mut Order, key: usize, lane: usize, given: Option<u64>) {
    if let Some(l) = order.lines.get_mut(&key) {
        l.busy = true;
        l.in_flight_given = given;
    }
    if let Some(b) = order.lane_busy.get_mut(lane) {
        *b = true;
    }
}

fn relocked() -> OrderGuard {
    let mut order = self::order();
    #[cfg(test)]
    let _purge_guard = PURGE_TEST_LOCK.read().unwrap_or_else(|e| e.into_inner());
    order.purge_freed();
    order
}

fn finish_submit(key: usize, lane: usize) -> OrderGuard {
    let mut order = relocked();
    if let Some(l) = order.lines.get_mut(&key) {
        l.busy = false;
        l.in_flight_given = None;
    }
    if let Some(b) = order.lane_busy.get_mut(lane) {
        *b = false;
    }
    order
}

/// Whether a `Signal` queued behind lists may go in their send: not on a DMA lane (its retile flush
/// comes after the lists), not with an A8 copy (its record can fail before the send), and not when
/// a list has a recorded readback, which is registered only once the send has returned, so a title
/// fence the card reaches in it would be published before the rows are in title RAM.
fn may_ride(a8_copy: bool, dma_lane: bool, readback: bool) -> bool {
    !a8_copy && !dma_lane && !readback
}

#[allow(clippy::too_many_arguments)]
fn execute_now(
    lane: usize,
    cmds: sync::Batch,
    waits: &[(VkSemaphore, u64)],
    fences: Vec<fence::FenceRef>,
    staged: Option<Arc<list::a8_copy::Copy>>,
    segments: &[SubmitSegment],
    merged_ops: usize,
    mark: Option<crate::frame::PresentMark>,
    feed: sync::QueuedFeed,
    tail: Option<sync::Tailing<'_>>,
) -> Sent {
    let _submitting = crate::um::bind_stats::submitting();
    crate::um::flush_at_queue_point();
    let a8_copy = staged.is_some();
    let cmd_count = cmds.len();
    let mut fences = fences;
    for (fence, _, _) in segments.iter().flat_map(|s| s.signals.iter()) {
        if !fences.iter().any(|existing| existing.this() == fence.this()) {
            fences.push(fence::FenceRef::new(fence.this()));
        }
    }
    let sem_bufs: SmallVec<[SmallVec<[(VkSemaphore, u64); 2]>; 4]> = segments
        .iter()
        .map(|s| s.signals.iter().map(|&(_, sem, value)| (sem, value)).collect())
        .collect();
    let sync_segments: SmallVec<[sync::SignalSegment<'_>; 4]> = segments
        .iter()
        .zip(&sem_bufs)
        .map(|(s, sems)| sync::SignalSegment { cmd_end: s.cmd_end, signals: sems })
        .collect();
    let sent = sync::submit_retaining_fences(lane, cmds, waits, fences, staged, &sync_segments, mark, feed, tail);
    finish_execute_signals(
        sent.is_ok(),
        segments,
        |sem, value| signal_now(lane, &[], sem, value),
        |fence, value| fence.mark_submitted(value),
        |fence, point| fence::track_submitted_fences(vec![fence::FenceRef::new(fence.this())], point),
    );
    if let Err(res) = sent {
        tracing::error!(
            res,
            lane,
            merged_ops,
            segments = segments.len(),
            cmds = cmd_count,
            "vkQueueSubmit2 failed in ExecuteCommandLists"
        );
        if res == -4 {
            crate::d3d12x::report_failure("VK_ERROR_DEVICE_LOST in ExecuteCommandLists", true);
        } else if a8_copy {
            crate::d3d12x::report_failure("ExecuteCommandLists failed with a scheduled A8 texture copy", false);
        }
    }
    sent
}

fn finish_execute_signals(
    sent_ok: bool,
    segments: &[SubmitSegment],
    mut fallback_signal: impl FnMut(VkSemaphore, u64) -> Result<Option<(VkSemaphore, u64)>, VkResult>,
    mut mark_submitted: impl FnMut(&fence::FenceRef, u64),
    mut track_fence: impl FnMut(&fence::FenceRef, Option<(VkSemaphore, u64)>),
) {
    if sent_ok {
        for (fence, _, value) in segments.iter().flat_map(|s| s.signals.iter()) {
            mark_submitted(fence, *value);
        }
    } else {
        // Iterate ordered segment signals directly: `take_rider` ensures strictly increasing values
        // per semaphore and `coalesce_execute` already collapsed consecutive same-fence signals, so
        // submitting in segment order preserves cross-fence ordering (e.g., F=1, G=1, F=2).
        for (fence, sem, value) in segments.iter().flat_map(|s| s.signals.iter()) {
            if let Ok(point) = fallback_signal(*sem, *value) {
                mark_submitted(fence, *value);
                track_fence(fence, point);
            }
        }
    }
}

fn signal_now(
    lane: usize,
    waits: &[(VkSemaphore, u64)],
    sem: VkSemaphore,
    value: u64,
) -> Result<Option<(VkSemaphore, u64)>, VkResult> {
    let _submitting = crate::um::bind_stats::submitting();
    crate::um::flush_at_queue_point();
    let sent = sync::submit_tracked_signal(lane, waits, (sem, value));
    if let Err(res) = sent {
        tracing::error!(res, value, "vkQueueSubmit2 failed in CommandQueue::Signal");
        if res == -4 {
            crate::d3d12x::report_failure("VK_ERROR_DEVICE_LOST in CommandQueue::Signal", true);
        }
    }
    sent
}
const _: () = assert!(std::mem::offset_of!(CommandQueue, kind) == 0x10);

fn queue<'a>(this: This) -> &'a CommandQueue {
    unsafe { &*this.cast::<CommandQueue>() }
}

impl CommandQueue {
    fn drain_waits(&self) -> Vec<FenceWait> {
        std::mem::take(&mut *self.pending_waits.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

pub(crate) extern "win64" fn create(
    _: This,
    desc_ptr: *const [u32; 4],
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let family = match desc[0] {
        0 | 2 | 3 => QueueKind::from_d3d12(desc[0]),
        _ => None,
    };
    let Some(family) = family else {
        tracing::warn!(kind = desc[0], "a command queue of a type there is no queue for is refused");
        return E_INVALIDARG;
    };
    if !object::is(iid, &QUEUE_IIDS) {
        return object::answer(QUEUE, iid, None, out);
    }
    if out.is_null() {
        return object::S_FALSE;
    }
    let lane = sync::assign(family);
    super::rq_null_tlas::start();
    super::card_formats::start();
    super::loop_cap::start();
    tracing::info!(
        kind = desc[0],
        priority = desc[1] as i32,
        flags = desc[2],
        lane,
        "command queue"
    );
    let table = if crate::device::newer() {
        &NEWER_FUNCTIONS
    } else {
        &FUNCTIONS
    };
    let q = Box::new(CommandQueue {
        object: Object::new(table),
        kind: desc[0],
        desc,
        lane,
        pending_waits: Mutex::new(Vec::new()),
    });
    object::hand_out(QUEUE, q, iid, &QUEUE_IIDS, out)
}

pub(crate) extern "win64" fn create_x(
    this: This,
    desc_ptr: *const [u32; 4],
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create(this, desc_ptr, iid, out)
}

extern "win64" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        QUEUE,
        iid,
        object::is(iid, &QUEUE_IIDS).then_some(this),
        out,
    )
}

extern "win64" fn release(this: This) -> u32 {
    object::release_boxed::<CommandQueue>(this)
}

extern "win64" fn execute(this: This, count: u32, lists_ptr: *const This) {
    if count == 0 || lists_ptr.is_null() {
        return;
    }
    let _executing = pengvin_probe::span!("d3d12x: command lists are handed to the queue", count);
    sender::rouse();
    let q = queue(this);
    let lists = unsafe { std::slice::from_raw_parts(lists_ptr, count as usize) };
    let mut pending = SmallVec::<[Pending; 1]>::new();
    let mut batch = Vec::with_capacity(lists.len());
    let mut hold = None;
    let mut draws = 0;
    for &l in lists {
        draws += list::append_recording(l, &mut batch, |cmds, next| {
            pending.push(Pending::new(Vec::new(), hold.replace(next), Op::Execute(cmds.into())));
        });
    }
    pending.push(Pending::new(Vec::new(), hold, Op::Execute(batch.into())));
    // Kept from here, not from the send: a batch can wait behind a fence past the present it
    // belongs to, and both the run and the boundary must be the ones current at this call.
    let reported = pending
        .iter()
        .filter(|item| matches!(&item.op, Op::Execute(batch) if !batch.is_empty()))
        .count() as u64;
    let mark = || crate::frame::present_boundary(reported, draws);
    #[cfg(feature = "frame-work")]
    super::witness::executed(this, q.lane, lists);
    #[cfg(feature = "frame-work")]
    let mark = super::work::execute(this, q.lane, lists, reported, draws, mark);
    #[cfg(not(feature = "frame-work"))]
    let mark = mark();
    for item in &mut pending {
        item.mark = mark;
    }
    let waits = q.drain_waits();
    if reported == 0 && waits.is_empty() {
        return;
    }
    pending[0].waits = waits;
    if q.lane == sync::GRAPHICS && reported != 0 {
        crate::pacing::early::began(|(sem, point)| sync::lane_passed(sem, point));
    }
    if reported != 0 {
        sync::defer_batches(pending.iter_mut().filter_map(|item| match &mut item.op {
            Op::Execute(cmds) => Some((cmds, &mut item.dependencies)),
            _ => None,
        }));
    }
    enqueue_all(q, pending);
}

extern "win64" fn execute_x(
    this: This,
    count: u32,
    lists_ptr: *const This,
    _token: u64,
    _flags: u32,
) {
    execute(this, count, lists_ptr);
}

extern "win64" fn signal(this: This, fence_ptr: This, value: u64) -> HRESULT {
    if fence_ptr.is_null() {
        return E_INVALIDARG;
    }
    let q = queue(this);
    #[cfg(feature = "frame-work")]
    super::work::fence(this, q.lane, fence_ptr, value, true);
    #[cfg(feature = "frame-work")]
    super::witness::fence(this, q.lane, fence_ptr, value, true);
    let waits = q.drain_waits();
    match fence::semaphore(fence_ptr) {
        Some(sem) => {
            enqueue(
                q,
                waits,
                Op::Signal {
                    fence: fence::FenceRef::new(fence_ptr),
                    sem,
                    value,
                },
            )
        }
        None => fence::notify_gpu_signal(fence_ptr, value),
    }
    S_OK
}

extern "win64" fn signal2_x(
    this: This,
    fence_ptr: This,
    value: u64,
    _flags: *const u8,
    _top: *const u8,
) -> HRESULT {
    signal(this, fence_ptr, value)
}

extern "win64" fn wait(this: This, fence_ptr: This, value: u64) -> HRESULT {
    if fence_ptr.is_null() {
        return E_INVALIDARG;
    }
    let q = queue(this);
    #[cfg(feature = "frame-work")]
    super::work::fence(this, q.lane, fence_ptr, value, false);
    #[cfg(feature = "frame-work")]
    super::witness::fence(this, q.lane, fence_ptr, value, false);
    if let Some(sem) = fence::semaphore(fence_ptr) {
        let mut waits = q.pending_waits.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(wait) = waits.iter_mut().find(|w| w.sem == sem && w.fence.this() == fence_ptr) {
            wait.value = wait.value.max(value);
        } else {
            waits.push(FenceWait { fence: fence::FenceRef::new(fence_ptr), sem, value });
        }
    }
    S_OK
}

extern "win64" fn timestamp_frequency(_: This, out: *mut u64) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    unsafe { out.write(clock_frequency()) };
    S_OK
}

fn clock_frequency() -> u64 {
    static HZ: OnceLock<u64> = OnceLock::new();
    let Some(vk) = backend::get() else {
        return TIMESTAMP_FREQUENCY;
    };
    *HZ.get_or_init(|| match vk.timestamps(0).0 {
        ns if ns > 0.0 => (1e9 / ns).round() as u64,
        _ => TIMESTAMP_FREQUENCY,
    })
}

#[repr(C)]
struct Plane {
    token: u64,
    count: u32,
    resources: *const This,
    source: *const [i32; 4],
    placement: *const [f32; 4],
    color_space: u32,
    scale_filter: u32,
    extended_count: u32,
    extended: *const u32,
    flags: u32,
}

#[repr(C)]
struct PresentParameters {
    immediate_threshold_percent: f32,
    views: u32,
    extended_count: u32,
    extended: *const u32,
    flags: u32,
}

const _: () = assert!(size_of::<Plane>() == 72 && size_of::<PresentParameters>() == 32);

#[derive(Clone, Copy, Debug, PartialEq)]
struct PlaneSetup {
    resources: u32,
    format: Option<u32>,
    size: Option<(u64, u32)>,
    color_space: u32,
    scale_filter: u32,
    extended: u32,
    flags: u32,
}

#[derive(Clone, Debug, PartialEq)]
struct PresentSetup {
    planes: Vec<PlaneSetup>,
    immediate_threshold_percent: Option<f32>,
    views: Option<u32>,
    extended: Option<(u32, Option<u32>)>,
    flags: Option<u32>,
}

fn note_setup(planes: &[Plane], parameters: Option<&PresentParameters>) {
    static LAST: Mutex<Option<PresentSetup>> = Mutex::new(None);
    let setup = PresentSetup {
        planes: planes
            .iter()
            .map(|p| {
                let made = (p.count > 0 && !p.resources.is_null())
                    .then(|| resource::made(unsafe { *p.resources }))
                    .flatten();
                PlaneSetup {
                    resources: p.count,
                    format: made.as_ref().map(|m| m.desc.format),
                    size: made.as_ref().map(|m| (m.desc.width, m.desc.height)),
                    color_space: p.color_space,
                    scale_filter: p.scale_filter,
                    extended: p.extended_count,
                    flags: p.flags,
                }
            })
            .collect(),
        immediate_threshold_percent: parameters.map(|p| p.immediate_threshold_percent),
        views: parameters.map(|p| p.views),
        extended: parameters.map(|p| {
            let first =
                (p.extended_count > 0 && !p.extended.is_null()).then(|| unsafe { *p.extended });
            (p.extended_count, first)
        }),
        flags: parameters.map(|p| p.flags),
    };
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.as_ref() == Some(&setup) {
        return;
    }
    let unshown = setup.planes.len() > 2
        || setup.views.is_some_and(|v| v > 1)
        || setup
            .planes
            .iter()
            .any(|p| p.resources > 1 || Space::from_dxgi(p.color_space).is_none());
    if unshown {
        tracing::warn!(
            ?setup,
            "PresentX asks for an unsupported plane count, view count, separate alpha resource, or color space"
        );
    } else {
        tracing::info!(?setup, "PresentX parameters");
    }
    *last = Some(setup);
}

extern "win64" fn present(
    this: This,
    planes: u32,
    parameters: *const Plane,
    present_parameters: *const PresentParameters,
) -> HRESULT {
    if planes != 0 && !parameters.is_null() {
        pengvin_win32::psm::drawn();
        super::objects::warm::present();
        pengvin_core::cuts::present(crate::frame::monotonic_ns(), crate::frame::current());
    }
    let mut timing = if planes != 0 && !parameters.is_null() {
        crate::frame_cost::presented();
        #[cfg(feature = "frame-work")]
        super::witness::present();
        #[cfg(feature = "frame-work")]
        let timing = super::work::present();
        #[cfg(not(feature = "frame-work"))]
        let timing = crate::frame::PresentCall::enter();
        timing
    } else {
        None
    };
    let mut resolved = Vec::new();
    let given = if parameters.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(parameters, planes as usize) }
    };
    note_setup(given, unsafe { present_parameters.as_ref() });
    for plane in given {
        // A plane of a color space that is not shown is left out here, once.
        let Some(space) = Space::from_dxgi(plane.color_space) else {
            continue;
        };
        if plane.count > 0 && !plane.resources.is_null() {
            let res = unsafe { *plane.resources };
            if let Some(made) = resource::made(res) {
                let image = textures::acquire(&made, textures::Claim { call: "a present", mip: 0 });
                let image = image.map(|(_, kept)| kept);
                resolved.push(backend::PresentPlane {
                    image,
                    space,
                    source: unsafe { plane.source.as_ref() }.copied(),
                    placement: unsafe { plane.placement.as_ref() }.copied(),
                });
            }
        }
    }
    crate::frame::scripted_present();
    let title_frame = crate::frame::current();
    if crate::frame_generation_running() {
        super::floating_ui::present(&resolved, title_frame);
    }
    pengvin_probe::emit!(Present { id: 0, frame: title_frame, step: pengvin_probe::facts::PresentStep::Asked, at: 0 });
    let token = given.first().map_or(0, |p| p.token);
    if !resolved.is_empty() {
        let q = queue(this);
        let waits = q.drain_waits();
        // Authorised on the title's thread: held here, it runs no frame ahead.
        let plan = crate::pacing::policy().authorize(token);
        let call = timing.as_mut().and_then(crate::frame::PresentCall::queued).or_else(crate::frame::QueuedPresent::light);
        let sending_ns = enqueue_now(q, waits, Op::Present(resolved, title_frame, call, token, Some(plan)));
        if let Some(timing) = &mut timing {
            timing.count_as_busy(sending_ns);
        }
        return S_OK;
    }
    // Nothing made to hand over: its present is done all the same, so that its flip wait ends.
    crate::pacing::policy().present_done(token, false, None);
    if !given.is_empty()
        && let Some(call) = timing.as_mut().and_then(crate::frame::PresentCall::queued)
    {
        if let Some(vk) = backend::get() {
            let _ = vk.present_native(&crate::frame::FrameContext::default(), &[], crate::vk::compose::Output::Sdr, title_frame, Some((call, 0)), &mut Vec::new(), None);
        } else {
            drop(call.begin(0));
        }
    }
    S_OK
}

#[repr(C)]
struct PageRange {
    kind: u32,
    start: u32,
    count: u32,
}

#[repr(C)]
struct PageBatch {
    destination: u64,
    count: u32,
    ranges: *const PageRange,
}

extern "win64" fn copy_page_mappings(
    this: This,
    count: u32,
    batches: *const PageBatch,
    pool: u64,
    pool_pages: u32,
    flags: u32,
) -> HRESULT {
    if flags & 2 != 0 {
        static SEEN: Once = Once::new();
        SEEN.call_once(|| tracing::error!(flags, "a page-mapping copy asks for 2 MiB pages: it is applied as 64 KiB pages, 1/32 of each range"));
    }
    let Some(plan) = resource::page_planner() else {
        return E_INVALIDARG;
    };
    if batches.is_null() && count > 0 {
        return E_INVALIDARG;
    }
    let batches = if count > 0 {
        unsafe { std::slice::from_raw_parts(batches, count as usize) }
    } else {
        &[]
    };
    let mut ranges: Vec<(u64, u64, u64)> = Vec::new();
    for b in batches.iter().filter(|b| !b.ranges.is_null()) {
        let mut at = b.destination;
        for r in unsafe { std::slice::from_raw_parts(b.ranges, b.count as usize) } {
            let len = u64::from(r.count) * PAGE;
            let inside = |pages: u32| r.start.checked_add(pages).is_some_and(|e| e <= pool_pages);
            let source = pool.wrapping_add(u64::from(r.start) * PAGE);
            match r.kind {
                0 if inside(r.count) => ranges.push((at, source, len)),
                1 if inside(1) => {
                    ranges.extend((0..u64::from(r.count)).map(|k| (at + k * PAGE, source, PAGE)));
                }
                2 => ranges.push((at, 0, len)),
                _ => {}
            }
            at = at.wrapping_add(len);
        }
    }
    let q = queue(this);
    crate::mapping_record::asked(
        crate::mapping_record::Kind::Copy,
        ranges.iter().map(|&(to, from, len)| crate::mapping_record::Range {
            to,
            len,
            source: if from == 0 { crate::mapping_record::Source::Hidden } else { crate::mapping_record::Source::At(from) },
        }),
    );
    let mappings = move || {
        let apply = plan(&ranges).apply;
        // The card is shown the copy's pages at the next queue point, in the queue's order, and its
        // page notices reach the retiles only then (`textures::hold_notices`, `um::keep_until_shown`).
        // A bind that fails there waits for the next one rather than being dropped, so none is unshown.
        crate::um::defer_in_order(|| {
            let (_, notices) = textures::hold_notices(apply);
            crate::um::keep_until_shown(notices);
        });
        textures::settle_pending();
    };
    let waits = q.drain_waits();
    enqueue(q, waits, Op::Mappings(Box::new(mappings)));
    S_OK
}

extern "win64" fn desc(this: This, out: *mut [u32; 4]) {
    if !out.is_null() {
        unsafe { out.write(queue(this).desc) };
    }
}

extern "win64" fn marker(_: This, _: u32, _: *const std::ffi::c_void, _: u32) {}

extern "win64" fn end_event(_: This) {}

const METHODS: [(usize, *const ()); 15] = [
    (0, query as *const ()),
    (2, release as *const ()),
    (7, crate::device::parent_device as *const ()),
    (10, execute as *const ()),
    (11, marker as *const ()),
    (12, marker as *const ()),
    (13, end_event as *const ()),
    (14, signal as *const ()),
    (15, wait as *const ()),
    (16, timestamp_frequency as *const ()),
    (26, desc as *const ()),
    (29, copy_page_mappings as *const ()),
    (30, present as *const ()),
    (32, signal2_x as *const ()),
    (33, execute_x as *const ()),
];

const fn newer_slot(slot: usize) -> usize {
    if slot >= 14 { slot + 2 } else { slot }
}

const fn queue_table(newer: bool) -> [*const (); 36] {
    let mut f = object::d3d12_object(object::missing_table::<QUEUE, 36>());
    let mut i = 0;
    while i < METHODS.len() {
        let (slot, method) = METHODS[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    f
}

pub(crate) static FUNCTIONS: Table<36> = Table(queue_table(false));
pub(crate) static NEWER_FUNCTIONS: Table<36> = Table(queue_table(true));

#[cfg(test)]
pub(crate) fn is_newer(this: This) -> bool {
    let vtbl = unsafe { *(this as *const *const *const ()) };
    std::ptr::eq(vtbl, NEWER_FUNCTIONS.0.as_ptr())
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::cell::Cell;

    fn observed_value(sem: VkSemaphore) -> u64 {
        sem
    }

    fn record(order: &mut Order, at: u64, value: u64, wide: bool, sem: u64, point: u64) {
        order.sent_with((sem, point), &[sync::Marked { released_in: None, at, value, wide }], observed_value);
    }

    static RIDER_TABLE: crate::object::Table<3> =
        crate::object::Table([std::ptr::null(), crate::object::add_ref as *const (), crate::object::release as *const ()]);

    fn signal_op(object: &crate::object::Object, value: u64) -> Op {
        let this = std::ptr::from_ref(object);
        Op::Signal { fence: fence::FenceRef::new(this), sem: 9, value }
    }

    #[test]
    fn queued_submissions_flush_again_after_fence_and_memory_waits() {
        let object = crate::object::Object::new(&RIDER_TABLE);
        let wait = FenceWait { fence: fence::FenceRef::new(&raw const object), sem: 3, value: 1 };
        let gate = Gate::new(8, 3, 1, u64::MAX, true).unwrap();
        let queued = [
            Pending::new(vec![wait], None, Op::Present(vec![], 0, None, 0, None)),
            Pending::new(vec![], Some(Hold::Memory(gate)), Op::Execute(vec![1].into())),
            Pending::new(vec![], None, Op::Present(vec![], 0, None, 0, None)),
        ];
        let mut coverage = crate::vk::arena::FeedState::default();
        coverage.ready(coverage.begin(Some(1)).unwrap(), 3);

        for (mut pending, flush) in queued.into_iter().zip([true, true, false]) {
            pending.given = 2;
            let batch = pending.feed(3);
            assert_eq!(coverage.begin(batch.given).is_some(), flush);
        }
    }

    #[test]
    fn popping_a_wait_without_a_scan_invalidates_the_following_submission() {
        let object = crate::object::Object::new(&RIDER_TABLE);
        for op in [signal_op(&object, 2), Op::Execute(vec![].into())] {
            let wait = FenceWait { fence: fence::FenceRef::new(&raw const object), sem: 3, value: 1 };
            let mut order = Order::default();
            take_in(&mut order, 1, 0, vec![
                Pending::new(vec![wait], None, op),
                Pending::new(vec![], None, Op::Execute(vec![1].into())),
            ]);
            let mut coverage = crate::vk::arena::FeedState::default();
            coverage.ready(coverage.begin(None).unwrap(), order.given);
            order.pop(1, || coverage.invalidate()).unwrap();
            let (_, next) = order.pop(1, || coverage.invalidate()).unwrap();
            assert!(coverage.begin(next.given).is_some());
        }
    }

    #[test]
    fn completed_marker_keeps_the_gpu_wait() {
        let cell = Cell::new(17_u64);
        let at = cell.as_ptr() as u64;
        let gate = Gate::new(at, 7, 17, u64::MAX, true).unwrap();
        let mut order = Order::default();
        record(&mut order, at, 17, true, 21, 21);
        assert_eq!(order.writer_with(&gate, observed_value), Some((21, 21)));

        cell.set(30);
        assert_eq!(order.writer_with(&gate, observed_value), Some((21, 21)));
        cell.set(0);
        assert_eq!(order.writer_with(&gate, observed_value), Some((21, 21)));
    }

    #[test]
    fn superseded_marker_is_not_reused() {
        let cell = Cell::new(17_u64);
        let at = cell.as_ptr() as u64;
        let gate = Gate::new(at, 3, 17, u64::MAX, true).unwrap();
        let mut order = Order::default();
        record(&mut order, at, 17, true, 21, 21);
        record(&mut order, at, 99, true, 22, 22);
        assert_eq!(order.writer_with(&gate, observed_value), None);
    }

    #[test]
    fn the_newest_mark_of_each_half_decides_and_a_half_with_no_mark_has_no_writer() {
        let cell = Cell::new((41_u64 << 32) | 17);
        let at = cell.as_ptr() as u64;
        let wide = Gate::new(at, 3, cell.get(), u64::MAX, true).unwrap();
        let high = Gate::new(at + 4, 3, 41, u32::MAX.into(), false).unwrap();
        let low = Gate::new(at, 3, 17, u32::MAX.into(), false).unwrap();
        let mut order = Order::default();
        record(&mut order, at, 17, false, 20, 20);
        assert_eq!(order.writer_with(&wide, observed_value), None, "a narrow mark writes half the word, and the other half is not read");
        assert_eq!(order.writer_with(&low, observed_value), Some((20, 20)));
        record(&mut order, at, cell.get(), true, 21, 21);
        assert_eq!(order.writer_with(&high, observed_value), Some((21, 21)));
        assert_eq!(order.writer_with(&wide, observed_value), Some((21, 21)), "the wide mark is newer than the narrow one for both halves");
        record(&mut order, at + 4, 41, false, 22, 22);
        assert_eq!(order.writer_with(&high, observed_value), Some((22, 22)), "the narrow mark is newest for the high half");
        assert_eq!(order.writer_with(&low, observed_value), Some((21, 21)));
        let both = order.found_writer(&wide, observed_value);
        assert_eq!(both, Some(Writer::Finished(21, 21, Some((22, 22)))), "two marks, one for each half of the word");
        record(&mut order, at + 4, 7, false, 23, 23);
        assert_eq!(order.writer_with(&wide, observed_value), None, "the newest mark for the high half no longer meets");
        assert_eq!(order.writer_with(&high, observed_value), None);
        assert_eq!(order.writer_with(&low, observed_value), Some((21, 21)));
    }

    #[test]
    fn a_wide_gate_met_by_two_narrow_marks_waits_on_both_with_the_pending_one_first() {
        let at = 0x2000_u64;
        let wide = Gate::new(at, 3, (41 << 32) | 17, u64::MAX, true).unwrap();
        let mut order = Order::default();
        record(&mut order, at, 17, false, 20, 21);
        record(&mut order, at + 4, 41, false, 30, 31);
        assert_eq!(order.found_writer(&wide, observed_value), Some(Writer::Pending(20, 21, Some((30, 31)))));
        let low_done = |sem| if sem == 20 { 21 } else { 0 };
        assert_eq!(order.found_writer(&wide, low_done), Some(Writer::Pending(30, 31, Some((20, 21)))));
        let points = |w: Writer| [Some(w.point()), w.also()].into_iter().flatten().collect::<Vec<_>>();
        assert_eq!(points(order.found_writer(&wide, low_done).unwrap()), [(30, 31), (20, 21)], "what drain sends the work waiting on");
        let high_done = |sem| if sem == 30 { 31 } else { 0 };
        assert_eq!(order.found_writer(&wide, high_done), Some(Writer::Pending(20, 21, Some((30, 31)))));
        assert_eq!(order.found_writer(&wide, |_| 100), Some(Writer::Finished(20, 21, Some((30, 31)))));
    }

    #[test]
    fn in_flight_submit_holds_later_mapping_barrier_and_same_lane_work() {
        let mut order = Order::default();
        let mut q2_op = Pending::new(Vec::new(), None, Op::Execute(vec![1].into()));
        q2_op.given = 12;
        order.lines.insert(1, Line { lane: 0, ops: VecDeque::new(), busy: true, in_flight_given: Some(10) });
        order.lines.insert(2, Line { lane: 0, ops: VecDeque::from([q2_op]), busy: false, in_flight_given: None });
        order.lines.insert(3, Line { lane: 1, ops: VecDeque::from([Pending::new(Vec::new(), None, Op::Execute(vec![2].into()))]), busy: false, in_flight_given: None });
        order.lane_busy[0] = true;

        assert!(order.earlier_in_flight(3, 11));
        assert!(!order.earlier_in_flight(3, 10));
        assert_eq!(order.earlier_unsent(3, 11)[2], 1);

        assert!(matches!(order.holding(&order.lines[&2]), Some(Holds::LINE)));
        assert!(order.holding(&order.lines[&3]).is_none());
    }

    #[test]
    fn a_memory_gate_met_in_memory_with_no_writer_known_stands() {
        let cell = Cell::new(17_u64);
        let gate = Gate::new(cell.as_ptr() as u64, 3, 17, u64::MAX, true).unwrap();
        let mut order = Order::default();
        order.lines.insert(
            2,
            Line {
                lane: 1,
                ops: VecDeque::from([Pending::new(Vec::new(), Some(Hold::Memory(gate)), Op::Execute(vec![2].into()))]),
                busy: false,
                in_flight_given: None,
            },
        );
        assert!(matches!(order.holding(&order.lines[&2]), Some(Holds::MEMORY)));
    }

    fn memory_line(gate: Gate) -> Order {
        let mut order = Order::default();
        order.lines.insert(
            2,
            Line {
                lane: 1,
                ops: VecDeque::from([Pending::new(Vec::new(), Some(Hold::Memory(gate)), Op::Execute(vec![2].into()))]),
                busy: false,
                in_flight_given: None,
            },
        );
        order
    }

    #[test]
    fn a_published_word_that_meets_the_gate_lets_the_part_go_as_hooked() {
        let cell = Cell::new(0_u64);
        let at = cell.as_ptr() as u64;
        let gate = Gate::new(at, 7, 1, u64::MAX, true).unwrap();
        let order = memory_line(gate);
        assert!(matches!(order.holding(&order.lines[&2]), Some(Holds::MEMORY)));
        assert!(!published_meets(&gate));
        title_stored(at, 1, true);
        assert!(published_meets(&gate));
        assert!(order.holding(&order.lines[&2]).is_none(), "met at first look, no read of the word: it holds 0");
        assert_eq!(order.gate_writer_with(&gate, false, observed_value), GateWriter::Hooked);
    }

    #[test]
    fn a_published_word_below_the_reference_stands_until_a_later_store() {
        let cell = Cell::new(0_u64);
        let at = cell.as_ptr() as u64;
        let gate = Gate::new(at, 7, 2, u64::MAX, true).unwrap();
        let order = memory_line(gate);
        title_stored(at, 1, true);
        assert!(!published_meets(&gate));
        assert!(matches!(order.holding(&order.lines[&2]), Some(Holds::MEMORY)));
        title_stored(at, 2, false);
        assert!(published_meets(&gate));
        assert!(order.holding(&order.lines[&2]).is_none());
        let high = Gate::new(at + 4, 7, 3, u32::MAX.into(), false).unwrap();
        assert!(!published_meets(&high));
        title_stored(at, 3 << 32 | 2, false);
        assert!(published_meets(&high));
    }

    #[test]
    fn the_store_hook_does_not_take_the_order() {
        let _order = order();
        let at = 0x7000_0000_u64 + 0x20;
        let (stored_tx, stored_rx) = std::sync::mpsc::channel();
        let hook = std::thread::spawn(move || {
            title_stored(at, 1, true);
            let _ = stored_tx.send(());
        });
        // It finishes while this thread holds ORDER: a hook that took it would wait here for good.
        stored_rx.recv_timeout(Duration::from_secs(10)).expect("title_stored waited for the order lock");
        hook.join().unwrap();
    }

    #[test]
    fn freed_memory_drops_its_marks_and_published_words_but_not_marks_sent_after() {
        let _purge_guard = PURGE_TEST_LOCK.write().unwrap_or_else(|e| e.into_inner());
        PURGES.lock().unwrap_or_else(|e| e.into_inner()).clear();
        PURGES_ANY.store(false, Ordering::Release);
        let at = 0x6000_u64;
        let gate = Gate::new(at, 3, 17, u64::MAX, true).unwrap();
        let mut order = Order::default();
        record(&mut order, at, 17, true, 20, 20);
        record(&mut order, at + 0x100, 17, true, 21, 21);
        title_stored(at + 8, 3, true);
        assert!(order.found_writer(&gate, observed_value).is_some());
        released_inner(at, 0x40);
        assert!(!published_covers(&Gate::new(at + 8, 3, 1, u64::MAX, true).unwrap()));
        record(&mut order, at + 0x20, 5, true, 22, 22);
        order.purge_freed();
        assert_eq!(order.found_writer(&gate, observed_value), None, "the old mark is gone");
        assert!(order.marks.contains_key(&(at + 0x20)), "sent after the free: kept");
        assert!(order.marks.contains_key(&(at + 0x100)), "outside the range: kept");
        assert!(!order.marks.contains_key(&at));
        assert!(PURGES.lock().unwrap_or_else(|e| e.into_inner()).is_empty());
        assert!(!PURGES_ANY.load(Ordering::Acquire));
    }

    #[test]
    fn a_present_with_no_plane_made_is_done_at_once_so_that_its_flip_wait_ends() {
        let policy = crate::pacing::policy();
        let unmade: This = std::ptr::null();
        // (case, the plane's resources)
        let cases = [("its resource not one made", 1), ("no resources", 0)];
        for (n, (case, count)) in (1..).zip(cases) {
            // Timeouts of 0: an origin wait that hands out a token at once, and a flip wait that does not wait.
            let token = policy.origin(0, 0, || u64::MAX - n);
            let plane = Plane {
                token,
                count,
                resources: &unmade,
                source: std::ptr::null(),
                placement: std::ptr::null(),
                color_space: 0,
                scale_filter: 0,
                extended_count: 0,
                extended: std::ptr::null(),
                flags: 0,
            };
            assert_eq!(present(std::ptr::null(), 1, &plane, std::ptr::null()), S_OK, "{case}");
            assert_eq!(policy.flip(token, 0, 0, |_, _| true), S_OK, "{case}: its flip wait ends");
        }
    }

    #[test]
    fn coalesce_execute_merges_same_lane_and_in_batch_memory_gates_with_barriers() {
        let mut order = Order::default();
        let lane_sem = 20;
        let other_sem = 30;
        let barrier = 999;
        let at_lane = 0x9000_u64;
        let at_batch = 0x9010_u64;
        let at_other = 0x9020_u64;
        record(&mut order, at_lane, 1, true, lane_sem, 10);
        record(&mut order, at_other, 5, true, other_sem, 7);

        let mut p_in_batch = Pending::new(
            Vec::new(),
            Some(Hold::Memory(Gate::new(at_batch, 3, 2, u64::MAX, true).unwrap())),
            Op::Execute(vec![2].into()),
        );
        p_in_batch.given = 2;
        p_in_batch.dependencies.marks.push(sync::Marked { released_in: None, at: at_batch, value: 3, wide: true });

        let mut p_same_lane = Pending::new(
            Vec::new(),
            Some(Hold::Memory(Gate::new(at_lane, 3, 1, u64::MAX, true).unwrap())),
            Op::Execute(vec![3].into()),
        );
        p_same_lane.given = 3;

        let mut p_cross_lane = Pending::new(
            Vec::new(),
            Some(Hold::Memory(Gate::new(at_other, 3, 5, u64::MAX, true).unwrap())),
            Op::Execute(vec![4].into()),
        );
        p_cross_lane.given = 4;

        order.given = 4;
        order.lines.insert(
            1,
            Line {
                lane: 0,
                ops: VecDeque::from([p_in_batch, p_same_lane, p_cross_lane]),
                busy: false,
                in_flight_given: None,
            },
        );

        let mut acc = CoalescedExecute::new(
            vec![1].into(),
            Vec::new(),
            vec![sync::Marked { released_in: None, at: at_batch, value: 2, wide: true }],
            None,
            sync::QueuedFeed { given: Some(1), covered: 4 },
            false,
        );
        let mut invalidated = 0usize;
        order.coalesce_execute(1, &[], None, Some(lane_sem), Some(barrier), &mut acc, || invalidated += 1, |_| false);

        assert_eq!(&*acc.cmds, &[1, barrier, 2, barrier, 3], "in-batch and same-lane gates coalesce with barriers");
        assert_eq!(acc.segments.len(), 1);
        assert_eq!(acc.segments[0].cmd_end, 5);
        assert_eq!(acc.marks.len(), 2, "marks from coalesced batches stay ordered");
        assert!(acc.feed.given.is_none(), "coalescing across a memory gate invalidates feed coverage");
        assert_eq!(invalidated, 2);
        assert_eq!(order.lines[&1].ops.len(), 1, "uncovered cross-lane gate stops coalescing");

        // When the cross-lane writer is already in `waits`, it coalesces without a same-lane barrier.
        order.coalesce_execute(1, &[(other_sem, 7)], None, Some(lane_sem), Some(barrier), &mut acc, || invalidated += 1, |_| false);
        assert_eq!(&*acc.cmds, &[1, barrier, 2, barrier, 3, 4]);
        assert_eq!(acc.segments[0].cmd_end, 6);
        assert!(order.lines[&1].ops.is_empty());

        // Without a barrier command buffer, a same-lane memory gate must not coalesce.
        order.lines.get_mut(&1).unwrap().ops.push_back(Pending::new(
            Vec::new(),
            Some(Hold::Memory(Gate::new(at_lane, 3, 1, u64::MAX, true).unwrap())),
            Op::Execute(vec![5].into()),
        ));
        order.coalesce_execute(1, &[], None, Some(lane_sem), None, &mut acc, || {}, |_| false);
        assert_eq!(order.lines[&1].ops.len(), 1);
    }

    #[test]
    fn coalesce_execute_splits_segments_at_signals_preserving_exact_fence_timing() {
        let f1 = crate::object::Object::new(&RIDER_TABLE);
        let f2 = crate::object::Object::new(&RIDER_TABLE);
        let mut order = Order::default();
        let other_sem = 30;
        let at_other = 0x9100_u64;
        record(&mut order, at_other, 5, true, other_sem, 7);

        let exec = |cmd: VkCommandBuffer, given: u64| {
            let mut p = Pending::new(Vec::new(), None, Op::Execute(vec![cmd].into()));
            p.given = given;
            p
        };
        let sig = |obj: &crate::object::Object, sem: VkSemaphore, value: u64| {
            Pending::new(Vec::new(), None, Op::Signal { fence: fence::FenceRef::new(&raw const *obj), sem, value })
        };

        order.given = 10;
        order.lines.insert(
            1,
            Line {
                lane: 0,
                ops: VecDeque::from([
                    // Segment 0 ends with F1=1 right after cmd 1.
                    sig(&f1, 100, 1),
                    // Segment 1 runs cmd 2, then two back-to-back signals on F1 deduplicate to F1=3.
                    exec(2, 2),
                    sig(&f1, 100, 2),
                    sig(&f1, 100, 3),
                    // Segment 2 runs cmd 3 and signals F2=5.
                    exec(3, 3),
                    sig(&f2, 200, 5),
                    // A readback Execute behind an already-riding Signal must not merge.
                    exec(4, 4),
                ]),
                busy: false,
                in_flight_given: None,
            },
        );
        let mut acc = CoalescedExecute::new(
            vec![1].into(),
            Vec::new(),
            Vec::new(),
            None,
            sync::QueuedFeed { given: Some(1), covered: 10 },
            false,
        );
        order.coalesce_execute(1, &[], None, Some(20), Some(999), &mut acc, || {}, |cmds| cmds.contains(&4));

        assert_eq!(&*acc.cmds, &[1, 2, 3]);
        assert_eq!(acc.segments.len(), 3, "each Execute..Signal range gets its own VkSubmitInfo2 segment");
        let segs: Vec<(usize, Vec<(VkSemaphore, u64)>)> = acc
            .segments
            .iter()
            .map(|s| (s.cmd_end, s.signals.iter().map(|&(_, sem, v)| (sem, v)).collect()))
            .collect();
        assert_eq!(
            segs,
            vec![
                (1, vec![(100, 1)]),
                (2, vec![(100, 3)]),
                (3, vec![(200, 5)]),
            ],
            "intermediate F1=1 stays on segment 0; consecutive F1=2,3 on segment 1 deduplicate to F1=3"
        );
        assert_eq!(acc.rode_signals, 4);
        assert_eq!(acc.merged_ops, 7);
        assert_eq!(acc.feed.given, Some(3));
        assert_eq!(order.lines[&1].ops.len(), 1, "stopped before readback Execute");

        // Interleaved signals on distinct fences (F=1, G=1, F=2) must stay in separate ordered
        // segments so G cannot complete before F=1 and F is never collapsed across G.
        order.lines.get_mut(&1).unwrap().ops.clear();
        order.lines.get_mut(&1).unwrap().ops.extend([
            sig(&f1, 100, 1),
            sig(&f2, 200, 1),
            sig(&f1, 100, 2),
            exec(6, 6),
            sig(&f2, 200, 2),
        ]);
        let mut acc_interleaved = CoalescedExecute::new(
            vec![5].into(),
            Vec::new(),
            Vec::new(),
            None,
            sync::QueuedFeed { given: Some(5), covered: 10 },
            false,
        );
        order.coalesce_execute(1, &[], None, Some(20), Some(999), &mut acc_interleaved, || {}, |_| false);
        assert_eq!(&*acc_interleaved.cmds, &[5, 6]);
        let interleaved_segs: Vec<(usize, Vec<(VkSemaphore, u64)>)> = acc_interleaved
            .segments
            .iter()
            .map(|s| (s.cmd_end, s.signals.iter().map(|&(_, sem, v)| (sem, v)).collect()))
            .collect();
        assert_eq!(
            interleaved_segs,
            vec![
                (1, vec![(100, 1)]),
                (1, vec![(200, 1)]),
                (1, vec![(100, 2)]),
                (2, vec![(200, 2)]),
            ],
            "distinct-fence signals emit separate ordered segments and F=1..F=2 does not collapse across G=1"
        );
        assert_eq!(acc_interleaved.rode_signals, 4);
        assert!(order.lines[&1].ops.is_empty());

        // On an injected failed combined submit, recovery must replay segment signals in exact
        // order (F=1, G=1, F=2, G=2) rather than folding F=2 ahead of G=1.
        let mut fallback_sent = Vec::new();
        let mut marked_on_err = Vec::new();
        let mut tracked_on_err = Vec::new();
        let mut next_point = 10_u64;
        finish_execute_signals(
            false,
            &acc_interleaved.segments,
            |sem, value| {
                fallback_sent.push((sem, value));
                let pt = next_point;
                next_point += 1;
                Ok(Some((99, pt)))
            },
            |fence, value| marked_on_err.push((fence.this() == &raw const f1, value)),
            |fence, point| tracked_on_err.push((fence.this() == &raw const f1, point)),
        );
        assert_eq!(
            fallback_sent,
            vec![(100, 1), (200, 1), (100, 2), (200, 2)],
            "failed submit fallback must preserve cross-fence signal order F=1, G=1, F=2, G=2"
        );
        assert_eq!(marked_on_err, vec![(true, 1), (false, 1), (true, 2), (false, 2)]);
        assert_eq!(
            tracked_on_err,
            vec![
                (true, Some((99, 10))),
                (false, Some((99, 11))),
                (true, Some((99, 12))),
                (false, Some((99, 13))),
            ]
        );

        // If a single fallback signal fails, it is neither marked submitted nor tracked, while
        // other signals still run in order.
        let mut partial_marked = Vec::new();
        let mut partial_tracked = Vec::new();
        finish_execute_signals(
            false,
            &acc_interleaved.segments,
            |sem, value| if (sem, value) == (200, 1) { Err(-4) } else { Ok(Some((99, value))) },
            |fence, value| partial_marked.push((fence.this() == &raw const f1, value)),
            |fence, point| partial_tracked.push((fence.this() == &raw const f1, point)),
        );
        assert_eq!(partial_marked, vec![(true, 1), (true, 2), (false, 2)]);
        assert_eq!(
            partial_tracked,
            vec![(true, Some((99, 1))), (true, Some((99, 2))), (false, Some((99, 2)))]
        );

        // On a successful combined submit, fallback_signal is never called and all signals are marked.
        let mut ok_marked = Vec::new();
        finish_execute_signals(
            true,
            &acc_interleaved.segments,
            |_, _| panic!("fallback must not run on Ok submit"),
            |fence, value| ok_marked.push((fence.this() == &raw const f1, value)),
            |_, _| panic!("fallback track_fence must not run on Ok submit"),
        );
        assert_eq!(ok_marked, vec![(true, 1), (false, 1), (true, 2), (false, 2)]);

        order.lines.get_mut(&1).unwrap().ops.clear();
        order.lines.get_mut(&1).unwrap().ops.extend([
            sig(&f1, 100, 1),
            Pending::new(
                vec![FenceWait { fence: fence::FenceRef::new(&raw const f2), sem: other_sem, value: 7 }],
                None,
                Op::Execute(vec![20].into()),
            ),
        ]);
        let mut acc_wait = CoalescedExecute::new(
            vec![10].into(),
            Vec::new(),
            Vec::new(),
            None,
            sync::QueuedFeed { given: Some(1), covered: 10 },
            false,
        );
        order.coalesce_execute(1, &[(other_sem, 7)], None, Some(20), Some(999), &mut acc_wait, || {}, |_| false);
        assert_eq!(&*acc_wait.cmds, &[10, 20]);
        assert_eq!(acc_wait.segments.len(), 2);
        assert!(order.lines[&1].ops.is_empty(), "covered explicit waits join the batch in a new segment");

        order.lines.get_mut(&1).unwrap().ops.clear();
        order.lines.get_mut(&1).unwrap().ops.extend([
            sig(&f1, 100, 1),
            Pending::new(
                Vec::new(),
                Some(Hold::Memory(Gate::new(at_other, 3, 5, u64::MAX, true).unwrap())),
                Op::Execute(vec![21].into()),
            ),
        ]);
        let mut acc_x = CoalescedExecute::new(
            vec![11].into(),
            Vec::new(),
            Vec::new(),
            None,
            sync::QueuedFeed { given: Some(1), covered: 10 },
            false,
        );
        order.coalesce_execute(1, &[(other_sem, 7)], None, Some(20), Some(999), &mut acc_x, || {}, |_| false);
        assert_eq!(&*acc_x.cmds, &[11, 21]);
        assert!(order.lines[&1].ops.is_empty(), "a covered cross-lane gate joins the batch without a barrier");

        // When another queue waits on a signaled fence, stop right after taking that Signal so it wakes early.
        order.lines.get_mut(&1).unwrap().ops.clear();
        order.lines.get_mut(&1).unwrap().ops.extend([
            sig(&f1, 100, 3),
            exec(5, 5),
        ]);
        order.lines.insert(
            2,
            Line {
                lane: 1,
                ops: VecDeque::from([Pending::new(
                    vec![FenceWait { fence: fence::FenceRef::new(&raw const f1), sem: 100, value: 3 }],
                    None,
                    Op::Execute(vec![9].into()),
                )]),
                busy: false,
                in_flight_given: None,
            },
        );
        let mut acc2 = CoalescedExecute::new(
            vec![4].into(),
            Vec::new(),
            Vec::new(),
            None,
            sync::QueuedFeed { given: Some(4), covered: 10 },
            false,
        );
        order.coalesce_execute(1, &[], None, Some(20), Some(999), &mut acc2, || {}, |_| false);
        assert_eq!(&*acc2.cmds, &[4]);
        assert_eq!(acc2.segments[0].signals.iter().map(|&(_, s, v)| (s, v)).collect::<Vec<_>>(), [(100, 3)]);
        assert_eq!(order.lines[&1].ops.len(), 1, "stopped after Signal waited on by another queue");

        // Non-increasing signal or signal <= wait on the same semaphore stops coalescing.
        order.lines.get_mut(&2).unwrap().ops.clear();
        order.lines.get_mut(&1).unwrap().ops.clear();
        order.lines.get_mut(&1).unwrap().ops.push_back(sig(&f1, 100, 3));
        let mut acc3 = CoalescedExecute::new(
            vec![6].into(),
            Vec::new(),
            Vec::new(),
            None,
            sync::QueuedFeed { given: Some(6), covered: 10 },
            false,
        );
        order.coalesce_execute(1, &[(100, 3)], None, Some(20), Some(999), &mut acc3, || {}, |_| false);
        assert!(!acc3.has_signals(), "VUID-VkSubmitInfo2-semaphore-03881: signal <= wait must not ride");
        assert_eq!(order.lines[&1].ops.len(), 1);
    }
}
