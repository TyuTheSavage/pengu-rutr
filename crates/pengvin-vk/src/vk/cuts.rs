//! Cuts the title's long graphics submissions, so the compositor gets its turn on the card between the pieces.
//!
//! An AMD card's one graphics ring runs a submission to its end before another program's. The compositor draws a frame
//! presented during the title's long one (about 5 ms, some 35 command buffers) only after it, so a frame presented
//! while the card renders the next reached the screen milliseconds later than one presented on an idle card. With
//! frame generation that delay falls on the real frame and not on the generated one.
//!
//! Only the submissions the card is at when a frame is presented are in the way, and they are much the same ones from
//! one title frame to the next, so the ones found in the last few are cut.

use std::collections::VecDeque;
use std::ptr::null;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use smallvec::SmallVec;

use super::VkContext;
use super::ffi::{VkSemaphore, VkSemaphoreSubmitInfo, VkSubmitInfo2};

/// Command buffers a title sends in one submission before it is cut.
const WHOLE: usize = 8;
/// The most submissions one is cut into: each costs a submit call, a flush on the card and a place in the kernel's queue
/// ([`limit`]). The title sends some seven long ones a frame, most of 32 to 47 command buffers, and about five are in
/// the way. In three pieces each they filled that queue; eight pieces of all of them cost 8% of the frame rate.
const MOST_PIECES: usize = 2;

/// The submissions of one queue the kernel takes before it holds the next submit call back until one is finished:
/// amdgpu's `sched_jobs`, the same for every card unless the user sets it at boot.
fn limit() -> u64 {
    static LIMIT: OnceLock<u64> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        let set = std::fs::read_to_string("/sys/module/amdgpu/parameters/sched_jobs").ok();
        set.and_then(|jobs| jobs.trim().parse().ok()).filter(|&jobs| jobs > 0).unwrap_or(32)
    })
}

/// Cuts stop here: presents are not counted.
fn most_unfinished() -> u64 {
    limit() * 7 / 8
}

/// Submissions of a title frame told apart, by their turn in it.
const TURNS: usize = 64;

/// Which of a title frame's submissions the compositor waits for.
struct InTheWay {
    /// Title frames each turn is still cut for.
    cut_for: [u8; TURNS],
    turn: usize,
    /// Title frames since the last hitch.
    steady: u32,
    interval: Duration,
    last: Option<Instant>,
}

impl InTheWay {
    const KEPT: u8 = 8;
    /// Loads hitch every few frames, and a cut there gains nothing.
    const STEADY: u32 = 120;

    const fn new() -> Self {
        Self { cut_for: [0; TURNS], turn: 0, steady: 0, interval: Duration::ZERO, last: None }
    }

    fn next_frame(&mut self, now: Instant) {
        self.turn = 0;
        self.cut_for.iter_mut().for_each(|left| *left = left.saturating_sub(1));
        if let Some(last) = self.last.replace(now) {
            let took = now.saturating_duration_since(last);
            self.steady = if !self.interval.is_zero() && took > self.interval * 2 { 0 } else { self.steady + 1 };
            self.interval = if self.interval.is_zero() { took } else { (self.interval * 15 + took.min(self.interval * 2)) / 16 };
        }
    }

    /// The card is at `turn` as a frame is presented. It was handed the one after it too, so the compositor comes after both.
    fn found(&mut self, turn: usize) {
        for turn in [turn, turn + 1] {
            if let Some(left) = self.cut_for.get_mut(turn) {
                *left = Self::KEPT;
            }
        }
    }

    fn take_turn(&mut self) -> (usize, bool) {
        let turn = self.turn;
        self.turn += 1;
        (turn, self.steady >= Self::STEADY && self.cut_for.get(turn).is_some_and(|&left| left > 0))
    }
}

/// What the graphics queue was sent and has not finished: a timeline signalled with the count of submissions so far.
pub(super) struct Backlog {
    done: VkSemaphore,
    sent: u64,
    /// The timeline's value after each unfinished submission, and its turn in its title frame.
    open: VecDeque<(u64, usize)>,
    in_the_way: InTheWay,
    stats: Cut,
}

impl Backlog {
    pub(super) fn new(ctx: &VkContext) -> Option<Mutex<Self>> {
        Some(Mutex::new(Self {
            done: ctx.create_timeline_semaphore(0).ok()?,
            sent: 0,
            open: VecDeque::new(),
            in_the_way: InTheWay::new(),
            stats: Cut::default(),
        }))
    }

    pub(super) fn semaphore(&self) -> VkSemaphore {
        self.done
    }

    /// Drops what the card has finished, and tells how many submissions it has not.
    fn settle(&mut self, ctx: &VkContext) -> u64 {
        let done = ctx.get_timeline_value(self.done).unwrap_or(0);
        while self.open.front().is_some_and(|&(value, _)| value <= done) {
            self.open.pop_front();
        }
        self.sent.saturating_sub(done)
    }

    /// Counts `batch` as sent, in the pieces told, with what its last submission signals.
    pub(super) fn plan(&mut self, ctx: &VkContext, batch: &[VkSubmitInfo2]) -> (Plan, VkSemaphoreSubmitInfo) {
        let unfinished = self.settle(ctx);
        let turns: SmallVec<[_; 4]> = batch.iter().map(|_| self.in_the_way.take_turn()).collect();
        let lists = batch.iter().zip(&turns).map(|(s, &(_, cut))| (s.commandBufferInfoCount as usize, cut));
        let plan = Plan::new(lists, unfinished, most_unfinished());
        for (&(turn, _), &pieces) in turns.iter().zip(&plan.pieces) {
            self.sent += pieces as u64;
            self.open.push_back((self.sent, turn));
        }
        let stats = &mut self.stats;
        stats.submissions += plan.cut;
        stats.whole += plan.whole;
        stats.pieces += plan.pieces.iter().filter(|&&n| n > 1).map(|&n| n as u64).sum::<u64>();
        stats.most_unfinished = stats.most_unfinished.max(unfinished + plan.total() as u64);
        (plan, VkSemaphoreSubmitInfo::point(self.done, self.sent))
    }

    pub(super) fn sent(&mut self, plan: &Plan, took: Duration) {
        if took > self.stats.longest {
            self.stats.longest = took;
            self.stats.unfinished_at_longest = plan.unfinished;
        }
    }

    /// A frame is on its way to the compositor.
    pub(super) fn presented(&mut self, ctx: &VkContext) {
        self.settle(ctx);
        if let Some(&(_, turn)) = self.open.front() {
            self.in_the_way.found(turn);
        }
    }

    /// The title's frame is complete: what is sent from here belongs to the next.
    pub(super) fn next_frame(&mut self) {
        self.in_the_way.next_frame(Instant::now());
    }

    /// What was cut since last asked.
    pub(super) fn take(&mut self) -> Cut {
        std::mem::take(&mut self.stats)
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Cut {
    pub(super) submissions: u64,
    /// What the cut ones became.
    pub(super) pieces: u64,
    /// Long submissions cut less than they were to be, for want of room in the kernel's queue.
    pub(super) whole: u64,
    pub(super) most_unfinished: u64,
    /// The longest the calls for one batch took, and what was unfinished before it.
    pub(super) longest: Duration,
    pub(super) unfinished_at_longest: u64,
}

/// Into how many pieces each submission of a batch goes.
#[derive(Debug, PartialEq)]
pub(super) struct Plan {
    pieces: SmallVec<[usize; 4]>,
    cut: u64,
    whole: u64,
    unfinished: u64,
}

impl Plan {
    /// For submissions of so many command buffers each, in the way or not, on a queue with `unfinished` ones that is to
    /// hold `most`.
    fn new(lists: impl ExactSizeIterator<Item = (usize, bool)>, unfinished: u64, most: u64) -> Self {
        let mut spare = most.saturating_sub(unfinished + lists.len() as u64) as usize;
        let mut plan = Self { pieces: SmallVec::new(), cut: 0, whole: 0, unfinished };
        for (lists, in_the_way) in lists {
            let wanted = if in_the_way && lists > WHOLE { MOST_PIECES } else { 1 };
            let pieces = wanted.min(1 + spare);
            spare -= pieces - 1;
            plan.cut += u64::from(pieces > 1);
            plan.whole += u64::from(pieces < wanted);
            plan.pieces.push(pieces);
        }
        plan
    }

    pub(super) fn total(&self) -> usize {
        self.pieces.iter().sum()
    }

    pub(super) fn cuts(&self) -> bool {
        self.cut > 0
    }

    pub(super) fn apply(&self, batch: &[VkSubmitInfo2]) -> SmallVec<[VkSubmitInfo2; 8]> {
        batch.iter().zip(&self.pieces).flat_map(|(submit, &count)| pieces(submit, count)).collect()
    }
}

/// `submit` as `most` submissions of its command buffers, in order: the first waits for what it waited for, the last
/// signals what it signalled. On one queue that is the same work in the same order: a wait also holds back what is
/// submitted after it, a signal also covers what was submitted before it, and barriers reach across submissions.
fn pieces(submit: &VkSubmitInfo2, most: usize) -> impl Iterator<Item = VkSubmitInfo2> + use<> {
    let submit = *submit;
    let count = submit.commandBufferInfoCount as usize;
    (0..most).map(move |k| {
        let (from, to) = (count * k / most, count * (k + 1) / most);
        let mut piece = submit;
        if most > 1 {
            piece.commandBufferInfoCount = (to - from) as u32;
            // Within the `count` infos `submit` points to.
            piece.pCommandBufferInfos = submit.pCommandBufferInfos.wrapping_add(from);
        }
        if k != 0 {
            piece.waitSemaphoreInfoCount = 0;
            piece.pWaitSemaphoreInfos = null();
        }
        if k + 1 != most {
            piece.signalSemaphoreInfoCount = 0;
            piece.pSignalSemaphoreInfos = null();
        }
        piece
    })
}
