//! Frame pacing for the device's frame-interval methods (slots 78 to 81) and PresentX.
//!
//! The rate is kept where a present is authorised: PresentX's present is not handed to the screen before the one
//! before plus a cadence, so presents never come closer than that, after a stall as much as in steady state (no burst
//! to catch up). A frame that comes early is authorised at its deadline on a fixed grid, so the rate is exact however
//! late a sleep wakes; one that comes late is authorised when it came, and the next counts from there. With a screen
//! whose presentation engine tells when frames go out and a fixed refresh, each frame also gets a target refresh
//! ([`schedule`]), and the cadence locks to a whole number of refreshes within a sixteenth of one.
//!
//! The title begins a frame at its pace wait (`gfxFrameTrace_PaceWait`), on another thread than the one that presents:
//! [`Policy::pace_sim_origin`] sleeps there so that the frame begins as late as it can and still be authorised on time
//! (the work from there to PresentX learned). PresentX is authorised on the title's thread and held to its deadline
//! all the same, whether a pace wait began its frame or not: on a variable refresh a frame shows when it comes, and
//! without the hold uneven work in a frame reaches the screen (in spin at 30 fps, 37% of steps within 0.5 ms of the
//! cadence, against 96% held). Origin waits are polls that hand out a token at once; a flip wait waits for its token's
//! present to be handed over, for every present authorised before it to be settled on the screen (no frame is queued
//! behind one not shown: without it the title ran two frames further ahead, 76 ms from its frame's beginning to the
//! first pixel in the start menu against 35), and for the card to be done with its present.
//!
//! `display.frame_latency = 2` moves the last of those back one frame: the flip wait of a frame waits for the card to
//! be done with the present before, so the CPU records the next frame while the card draws the one before. The
//! presents, their cadence and the holds are unchanged, so the rate and the cap are; what is given up is the one
//! frame of latency the card was never allowed to hold.
//!
//! Times are CLOCK_MONOTONIC nanoseconds; frame statistics carry the title's QueryPerformanceCounter.

pub mod early;
pub(crate) mod schedule;

use std::collections::VecDeque;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use pengvin_linux::clock::{self, Deadline};
use pengvin_probe::{Condvar, Mutex};

pub(crate) use schedule::{Display, Target};
use schedule::Schedule;

use crate::object::{E_INVALIDARG, E_POINTER, HRESULT, S_FALSE, S_OK};
use crate::settings::FrameStart;

const ORIGIN: u32 = 0;
const DISPLAY_FLIP: u32 = 2;
const INFINITE: u32 = u32::MAX;
/// A wait with this flag is a poll: the title's origin wait (timeout 0, flags 2).
const POLL: u32 = 2;
const STAT_ORIGIN: u32 = 0x1000;
const STAT_PRESENT: u32 = 0x10000;
/// What a wait that timed out, or a poll of an event not yet come, returns.
pub(crate) const TIMEOUT: HRESULT = S_FALSE;

const HISTORY: usize = 64;
const SIM_PENDING_MOST: usize = 4;
const SIM_WORK_HISTORY: usize = 8;
/// How long before a deadline a sleep stops sleeping and spins: a sleep wakes up to tens of microseconds late.
const SPIN_TAIL_NS: u64 = 150_000;
/// The most a flip wait waits for the presents before it to be settled on the screen.
const UNSHOWN_MOST_NS: u64 = 1_000_000_000;
/// The most frames `display.frame_latency` may keep on the card: the swapchain's three images present the image of the
/// frame three before, whose fence has been waited for by then only while at most two frames are on the card (see
/// `vk::swapchain`'s `FRAMES_IN_FLIGHT`).
pub(crate) const MAX_FRAMES_ON_CARD: u32 = 2;

/// The clock the policy keeps time with; tests use one they move by hand.
pub(crate) trait Clock: Send + Sync {
    fn now(&self) -> u64;
    /// Returns at `t` or after.
    fn sleep_until(&self, t: u64);
    /// What the title's QueryPerformanceCounter reads now.
    fn qpc(&self) -> u64;
}

struct System;

pub(crate) fn sleep_until(deadline: u64) {
    System.sleep_until(deadline);
}

impl Clock for System {
    fn now(&self) -> u64 {
        crate::frame::monotonic_ns()
    }

    /// Sleeps through the bulk of the span and spins its last [`SPIN_TAIL_NS`].
    fn sleep_until(&self, t: u64) {
        let now = self.now();
        if t <= now {
            return;
        }
        if t - now > SPIN_TAIL_NS {
            let _waiting = pengvin_probe::waiting(pengvin_probe::Wait::Limiter, 0, 0);
            // A preemption here or a signal during the sleep must not move the frame deadline.
            let wake = std::time::Duration::from_nanos(t - SPIN_TAIL_NS);
            clock::sleep_until(Deadline::Monotonic(wake));
        }
        while self.now() < t {
            std::hint::spin_loop();
        }
    }

    fn qpc(&self) -> u64 {
        let mut count = 0i64;
        // SAFETY: a valid i64 to write to.
        unsafe { pengvin_win32::time::QueryPerformanceCounter(&mut count) };
        count as u64
    }
}

/// A frame the title's origin wait handed a token to.
#[derive(Clone, Copy, Debug, Default)]
struct Token {
    token: u64,
    origin_qpc: u64,
    present_qpc: u64,
    /// The card's point its present was submitted at: a flip wait waits for it.
    point: Option<(u64, u64)>,
    /// When the pace wait that began this frame woke, if one did.
    sim_wake: u64,
    sim_paced: bool,
    presented: bool,
}

/// D3D12XBOX_FRAME_STATISTICS entry, 0x38 bytes: the title reads `kind` and `qpc`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StatisticsEntry {
    pub(crate) kind: u32,
    reserved_04: u32,
    status: u8,
    reserved_09: [u8; 7],
    pub(crate) token: u64,
    pub(crate) qpc: u64,
    reserved_20: [u64; 3],
}

/// How a present was authorised ([`Policy::authorize`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub(crate) target: Target,
    pub(crate) sim_to_present_ns: Option<u64>,
}

struct State {
    /// The title's frame interval request (slot 78), in microseconds.
    period_us: u32,
    /// The interval PengVIn's settings ask for in its place.
    asked: Option<u64>,
    menu_open: bool,
    /// One refresh, including on VRR and when frame generation owns presentation. Zero until known.
    menu_refresh_ns: u64,
    /// The most frames a second `display.menu_frame_rate` allows on a menu page, 0 for no limit of its own.
    menu_limit: u32,
    benchmark_uncapped: bool,
    origin_phase: u64,
    sim_phase: u64,
    /// When the present before was authorised.
    last_present: u64,
    last_sim_frame: Option<u64>,
    /// Wake times of pace waits not yet bound to a token.
    pending_wakes: VecDeque<u64>,
    /// Tokens holding a pace wait their present has not yet taken.
    bound: u32,
    work: [u64; SIM_WORK_HISTORY],
    work_count: u64,
    history: [Token; HISTORY],
    schedule: Schedule,
    /// Recent presents by id, and the refresh each was aimed at (0: not aimed).
    targets: VecDeque<(u64, u64)>,
    /// Presents authorised and not yet settled on the screen (shown, or known not to be).
    unshown: u64,
    silent: bool,
}

impl State {
    fn new() -> State {
        State {
            period_us: 0,
            asked: None,
            menu_open: false,
            menu_refresh_ns: 0,
            menu_limit: 0,
            benchmark_uncapped: false,
            origin_phase: 0,
            sim_phase: 0,
            last_present: 0,
            last_sim_frame: None,
            pending_wakes: VecDeque::new(),
            bound: 0,
            work: [0; SIM_WORK_HISTORY],
            work_count: 0,
            history: [Token::default(); HISTORY],
            schedule: Schedule::default(),
            targets: VecDeque::new(),
            unshown: 0,
            silent: false,
        }
    }

    fn waits_on_screen(&self) -> bool {
        self.schedule.aim_enabled() && !self.silent
    }

    fn interval(&self) -> u64 {
        if self.benchmark_uncapped {
            return 0;
        }
        let limit = 1_000_000_000u64.checked_div(self.menu_limit.into()).unwrap_or(0);
        let menu = self.menu_refresh_ns.max(limit);
        if self.menu_open && menu != 0 {
            return menu;
        }
        self.asked.unwrap_or_else(|| interval_for(self.period_us))
    }

    fn update_menu(&mut self, open: bool, refresh_ns: u64, limit: u32) {
        let previous = self.interval();
        self.menu_open = open;
        self.menu_refresh_ns = refresh_ns;
        self.menu_limit = limit;
        if self.interval() != previous {
            // Rebase the next deadline on the last actual present. A queued gameplay slot
            // can be several refreshes away, and is stale by the time the menu closes.
            self.origin_phase = 0;
            self.sim_phase = 0;
            self.schedule.clear_target();
        }
    }

    fn set_menu_refresh(&mut self, refresh_ns: u64) {
        self.update_menu(self.menu_open, refresh_ns, self.menu_limit);
    }

    /// When the next present is to be authorised: the screen's slot, else a cadence after the present before; 0 for
    /// at once.
    fn due(&self) -> u64 {
        let requested = self.interval();
        let step = self.schedule.cadence(requested);
        match self.schedule.next_deadline(requested) {
            0 if step != 0 && self.last_present != 0 => self.last_present + step,
            slot => slot,
        }
    }

    fn find(&mut self, token: u64) -> Option<&mut Token> {
        let r = &mut self.history[(token % HISTORY as u64) as usize];
        (token != 0 && r.token == token).then_some(r)
    }

    /// The token whose card point a flip wait for `token` waits for, when `frames` frames may be on the card at once:
    /// the newest present handed over at least `frames - 1` frames before `token`. With `frames` 1 that is `token`
    /// itself, handed over or not (a wait for one not yet handed over waits for it, and an unknown one ends at once, as
    /// it always did). With more, only a present already handed over is named: waiting for an older frame is the point.
    /// A frame that never presented is passed over for the one before it, and one with no present behind it names none
    /// — nothing of an older frame is on the card — which ends the wait at once rather than on a present that cannot
    /// come.
    fn waited_token(&self, token: u64, frames: u32) -> Option<u64> {
        if token == 0 {
            return None;
        }
        let behind = u64::from(frames.max(1) - 1);
        if behind == 0 {
            return Some(token);
        }
        let top = token.checked_sub(behind)?;
        // Walk back over the history's last [`HISTORY`] tokens: an entry older than those is not known any more.
        let floor = top.saturating_sub(HISTORY as u64 - 1);
        (floor..=top).rev().find(|&at| {
            let r = &self.history[(at % HISTORY as u64) as usize];
            r.token == at && r.presented
        })
    }

    fn clear_sim_pace(&mut self, index: usize) {
        let r = &mut self.history[index];
        if r.token != 0 && r.sim_paced {
            r.sim_paced = false;
            r.sim_wake = 0;
            self.bound = self.bound.saturating_sub(1);
        }
    }

    fn note_sim_paced(&mut self, frame: Option<u64>, wake: u64) {
        if frame.is_some() && frame == self.last_sim_frame {
            return;
        }
        self.last_sim_frame = frame;
        if self.pending_wakes.len() == SIM_PENDING_MOST {
            // A frame that never reached PresentX: the oldest goes, so the rest stay matched to their frames.
            self.pending_wakes.pop_front();
        }
        self.pending_wakes.push_back(wake);
    }

    fn record_work(&mut self, work: u64) {
        self.work[(self.work_count % SIM_WORK_HISTORY as u64) as usize] = work;
        self.work_count += 1;
    }

    /// The work a frame takes from its pace wait to PresentX, for a cadence `step`: the most of the first frames, then
    /// the second most of the last eight, so that slow frames every other one stay covered and one hitch does not
    /// move it.
    fn work_estimate(&self, step: u64) -> u64 {
        let n = self.work_count.min(SIM_WORK_HISTORY as u64) as usize;
        let (mut first, mut second) = (0, 0);
        for &w in &self.work[..n] {
            let w = w.min(step);
            if w >= first {
                (first, second) = (w, first);
            } else if w > second {
                second = w;
            }
        }
        if n < 4 { first } else { second }
    }
}

/// The interval for the title's request `period_us`: its rate table holds 1e6 / hz to the nearest microsecond (33,333
/// for 30 Hz), so the rate is recovered and its exact interval rounded up taken, never shorter than the title's frame
/// and the cadence the rate itself.
pub(crate) fn interval_for(period_us: u32) -> u64 {
    if period_us == 0 {
        return 0;
    }
    let period = u64::from(period_us);
    let hz = (1_000_000 + period / 2) / period;
    if hz != 0 && (1_000_000 + hz / 2) / hz == period { 1_000_000_000u64.div_ceil(hz) } else { period * 1000 }
}

pub struct Policy {
    state: Mutex<State>,
    /// Frame generation checks this while recording draws, without taking the pacing lock.
    menu_open: std::sync::atomic::AtomicBool,
    live_start: std::sync::atomic::AtomicU8,
    fixed_refresh_hz: std::sync::atomic::AtomicU32,
    /// `display.frame_latency` as a test sets it; 0 follows the settings.
    live_latency: std::sync::atomic::AtomicU32,
    presented: Condvar,
    clock: Box<dyn Clock>,
}

impl Policy {
    fn with(clock: Box<dyn Clock>) -> Policy {
        Policy {
            state: Mutex::new(State::new()),
            menu_open: false.into(),
            live_start: 0.into(),
            fixed_refresh_hz: 0.into(),
            live_latency: 0.into(),
            presented: Condvar::new(),
            clock,
        }
    }

    fn state(&self) -> pengvin_probe::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(crate) fn set_frame_interval(&self, period_us: u32) {
        self.state().period_us = period_us;
    }

    pub(crate) fn set_benchmark_uncapped(&self, active: bool) {
        self.state().benchmark_uncapped = active;
    }

    pub(crate) fn set_asked(&self, asked: Option<u64>) {
        self.state().asked = asked;
    }

    /// The title's pause, map and settings pages share a temporary cap. Keep live edits
    /// to the gameplay interval underneath it, including a request for no cap.
    pub fn set_menu_open(&self, open: bool) {
        let mut st = self.state();
        let (refresh, limit) = (st.menu_refresh_ns, st.menu_limit);
        st.update_menu(open, refresh, limit);
        self.menu_open.store(open, Ordering::Release);
        let interval_ns = st.interval();
        drop(st);
        let generated = crate::generated_frames();
        tracing::info!(open, interval_ns, frame = crate::frame::current(), generated, "menu frame pacing");
    }

    pub fn menu_open(&self) -> bool {
        self.menu_open.load(Ordering::Acquire)
    }

    pub(crate) fn set_menu_refresh(&self, refresh_ns: u64) {
        self.state().set_menu_refresh(refresh_ns);
    }

    /// The most frames a second a menu page may draw, below the screen's own rate; 0 for no limit of its own.
    pub fn set_menu_limit(&self, fps: u32) {
        let mut st = self.state();
        let (open, refresh) = (st.menu_open, st.menu_refresh_ns);
        st.update_menu(open, refresh, fps);
    }

    pub fn menu_limit(&self) -> u32 {
        self.state().menu_limit
    }

    pub(crate) fn interval(&self) -> u64 {
        self.state().interval()
    }

    /// Whether presents are synced to the screen (vsync): without, the timer alone paces them, never snapped to
    /// whole refreshes.
    pub(crate) fn set_aim(&self, aim: bool) {
        self.state().schedule.set_aim_enabled(aim);
    }

    /// ScheduleFrameEventX: an origin's offset sets the phase of blocking origin waits once; they step by whole
    /// cadences from it.
    pub(crate) fn schedule_frame_event(&self, kind: u32, offset_us: u32) -> HRESULT {
        match kind {
            ORIGIN => {
                self.state().origin_phase = self.clock.now() + u64::from(offset_us) * 1000;
                S_OK
            }
            DISPLAY_FLIP => S_OK,
            _ => E_INVALIDARG,
        }
    }

    /// WaitFrameEventX's origin: a poll hands out a token at once; a blocking wait sleeps to the next origin on its
    /// grid, within the timeout, and the frame counts as paced at its beginning. `next` hands out the token.
    pub fn origin(&self, timeout_ms: u32, flags: u32, next: impl FnOnce() -> u64) -> u64 {
        let poll = timeout_ms == 0 || flags & POLL != 0;
        let mut wake = 0;
        if !poll {
            let mut st = self.state();
            let now = self.clock.now();
            let step = st.schedule.cadence(st.interval());
            if st.origin_phase == 0 {
                st.origin_phase = now;
            }
            if st.origin_phase > now {
                wake = st.origin_phase;
            }
            if timeout_ms != INFINITE {
                wake = wake.min(now + u64::from(timeout_ms) * 1_000_000);
            }
            st.origin_phase = st.origin_phase.max(now) + step;
        }
        if wake != 0 {
            self.clock.sleep_until(wake);
        }
        let woke = if !poll && wake != 0 { self.clock.now() } else { 0 };
        let token = next();
        let mut st = self.state();
        let index = (token % HISTORY as u64) as usize;
        st.clear_sim_pace(index);
        let evicted_unpresented = st.history[index].token != 0 && !st.history[index].presented;
        let mut r = Token { token, origin_qpc: self.clock.qpc(), ..Token::default() };
        if !poll {
            st.last_sim_frame = None;
            (r.sim_paced, r.sim_wake) = (true, woke);
            st.bound += 1;
        } else if let Some(wake) = st.pending_wakes.pop_front() {
            // The oldest pace wait not yet taken belongs to this token.
            (r.sim_paced, r.sim_wake) = (true, wake);
            st.bound += 1;
        }
        st.history[index] = r;
        drop(st);
        if evicted_unpresented {
            self.presented.notify_all();
        }
        token
    }

    /// WaitFrameEventX's display flip: until the present of `token` was handed over, then, with presents synced to the
    /// screen, until every present authorised before is settled on it (at most [`UNSHOWN_MOST_NS`]), then to the next present's deadline
    /// (within the title's timeout), then until the card is done with it (`reached`, given the time left). An unknown
    /// or zero token ends at once; a poll times out at once.
    ///
    /// With `display.frame_latency` over 1, the card may keep a frame while the next is recorded: the present waited
    /// for is that many frames before ([`State::waited_token`]), and one present may still be on the screen when the
    /// wait ends. Nothing else moves: the present itself, the cadence and the deadline hold are the same, so the rate
    /// and its cap are the same.
    pub fn flip(&self, token: u64, timeout_ms: u32, flags: u32, reached: impl FnOnce((u64, u64), Option<u64>) -> bool) -> HRESULT {
        let poll = timeout_ms == 0 || flags & POLL != 0;
        let deadline = (!poll && timeout_ms != INFINITE).then(|| self.clock.now() + u64::from(timeout_ms) * 1_000_000);
        let frames = self.frames_on_card();
        let mut st = self.state();
        let Some(waited) = st.waited_token(token, frames) else { return S_OK };
        let point = loop {
            let Some(r) = st.find(waited) else { return S_OK };
            if r.presented {
                break r.point;
            }
            if poll || pengvin_win32::psm::ending() {
                return TIMEOUT;
            }
            let left = deadline.map_or(u64::MAX, |d| d.saturating_sub(self.clock.now()));
            if left == 0 {
                return TIMEOUT;
            }
            let slice = std::time::Duration::from_nanos(left.min(100_000_000));
            st = self.presented.wait_timeout(st, slice).unwrap_or_else(|e| e.into_inner()).0;
        };
        // Then until every present authorised before is settled on the screen: no frame is queued behind one not shown.
        // With this many frames allowed on the card, that many presents may be outstanding: one less than it holds.
        let allowed = u64::from(frames - 1);
        let budget = if poll { 0 } else { deadline.map_or(u64::MAX, |d| d.saturating_sub(self.clock.now())) };
        let until = std::time::Instant::now() + std::time::Duration::from_nanos(budget.min(UNSHOWN_MOST_NS));
        let display = if st.unshown > allowed && st.waits_on_screen() { crate::light::start() } else { None };
        while st.unshown > allowed && st.waits_on_screen() {
            let left = until.saturating_duration_since(std::time::Instant::now());
            if left.is_zero() {
                if budget <= UNSHOWN_MOST_NS {
                    crate::light::Counter::DisplayWait.since(display);
                    return TIMEOUT;
                }
                break;
            }
            st = self.presented.wait_timeout(st, left).unwrap_or_else(|e| e.into_inner()).0;
        }
        // Then, held to the next present's deadline: the title prepares that frame meanwhile, so the hold costs it
        // nothing it would not wait out at PresentX after its frame is ready (in spin at 30 fps, held at PresentX
        // alone, 101 ms from its frame's beginning to the first pixel against 68).
        let due = st.due();
        drop(st);
        crate::light::Counter::DisplayWait.since(display);
        let until = deadline.map_or(due, |d| due.min(d));
        if !poll && until > self.clock.now() {
            self.clock.sleep_until(until);
        }
        let Some(point) = point else { return S_OK };
        let left = if poll { Some(0) } else { deadline.map(|d| d.saturating_sub(self.clock.now())) };
        let wait = if poll { None } else { crate::light::start() };
        let ready = reached(point, left);
        crate::light::Counter::FlipWait.since(wait);
        if ready { S_OK } else { TIMEOUT }
    }

    /// PresentX's present of `token`: sleeps to its deadline, the cadence after the present before or the screen's
    /// slot; authorised at the deadline if it came early, when it came if late (no catch-up). The work from the pace
    /// wait that began its frame to here is learned.
    pub fn authorize(&self, token: u64) -> Plan {
        let (mut deadline, mut requested, sim_wake) = {
            let mut st = self.state();
            let mut paced = None;
            if token != 0 {
                let index = (token % HISTORY as u64) as usize;
                if st.history[index].token == token && st.history[index].sim_paced {
                    paced = Some(st.history[index].sim_wake);
                    st.clear_sim_pace(index);
                }
                // Older tokens' paces were never taken by a present: they go.
                if st.bound > 0 {
                    for i in 0..HISTORY {
                        if st.history[i].token != 0 && st.history[i].token < token && st.history[i].sim_paced {
                            st.clear_sim_pace(i);
                        }
                    }
                }
            } else if let Some(wake) = st.pending_wakes.pop_front() {
                paced = Some(wake);
            }
            let requested = st.interval();
            let due = st.due();
            (due, requested, paced.unwrap_or(0))
        };
        let arrived = self.clock.now();
        let mut at = arrived;
        let mut st = loop {
            if at < deadline {
                let start = crate::light::start();
                let waiting = crate::frame_cost::wait();
                self.clock.sleep_until(deadline);
                drop(waiting);
                crate::light::Counter::Limiter.since(start);
                pengvin_core::diagnostics::perf::title::held(deadline - at);
                at = deadline;
            }
            let st = self.state();
            if st.interval() == requested {
                break st;
            }
            // The menu can close on another thread during the wait. Apply the gameplay
            // cap to this present and avoid publishing a target from the old cadence.
            requested = st.interval();
            deadline = st.due();
        };
        if sim_wake != 0 && arrived >= sim_wake {
            crate::light::Counter::Work.add(arrived - sim_wake);
            pengvin_core::diagnostics::perf::title::latency(arrived - sim_wake);
            st.record_work(arrived - sim_wake);
        }
        st.last_present = at;
        st.unshown += 1;
        Plan {
            target: st.schedule.plan(at, requested),
            sim_to_present_ns: (sim_wake != 0)
                .then(|| arrived.checked_sub(sim_wake))
                .flatten(),
        }
    }

    /// The present authorised as `plan` went to the swapchain as `id`: its feedback is matched to its target.
    pub(crate) fn aimed(&self, id: u64, plan: &Plan) {
        let mut st = self.state();
        if st.targets.len() == HISTORY {
            st.targets.pop_front();
        }
        st.targets.push_back((id, plan.target.scanout));
    }

    /// The present of `token` is done: handed over (`ok`) at the card's `point`, or not (dropped, failed, or nothing to
    /// hand over; its flip wait ends all the same).
    pub fn present_done(&self, token: u64, ok: bool, point: Option<(u64, u64)>) {
        let qpc = self.clock.qpc();
        let mut st = self.state();
        if let Some(index) = (token != 0).then(|| (token % HISTORY as u64) as usize).filter(|&i| st.history[i].token == token) {
            st.clear_sim_pace(index);
            let r = &mut st.history[index];
            r.presented = true;
            (r.present_qpc, r.point) = if ok { (qpc, point) } else { (0, None) };
        }
        drop(st);
        self.presented.notify_all();
    }

    /// The present `id` started going out at `shown`: the schedule follows the screen from it.
    pub(crate) fn scanned_out(&self, id: u64, shown: u64) {
        let mut st = self.state();
        let Some(&(_, scanout)) = st.targets.iter().find(|&&(at, _)| at == id) else { return };
        st.schedule.scanned_out(scanout, shown);
        self.fixed_refresh_hz.store(
            st.schedule.fixed_refresh_hz().unwrap_or(0),
            std::sync::atomic::Ordering::Release,
        );
    }

    /// A present authorised was settled on the screen: shown, or known not to be.
    pub fn settled(&self) {
        self.settled_on_screen(None);
    }

    pub(crate) fn settled_on_screen(&self, tells: Option<bool>) {
        let mut st = self.state();
        if let Some(tells) = tells {
            st.silent = !tells;
        }
        st.unshown = st.unshown.saturating_sub(1);
        drop(st);
        self.presented.notify_all();
    }

    pub(crate) fn set_display(&self, display: Display) {
        let mut st = self.state();
        st.set_menu_refresh(display.refresh);
        st.schedule.set_display(display);
        self.fixed_refresh_hz.store(
            st.schedule.fixed_refresh_hz().unwrap_or(0),
            std::sync::atomic::Ordering::Release,
        );
    }

    pub(crate) fn fixed_refresh_hz(&self) -> Option<u32> {
        let hz = self.fixed_refresh_hz.load(std::sync::atomic::Ordering::Acquire);
        (hz != 0).then_some(hz)
    }

    /// The title's pace wait for `frame`: on a locked cadence, sleeps so that the frame begins the learned work before
    /// its present's slot, as many cadences on as frames are begun and not yet presented; else on its own grid, a
    /// cadence after the one before. (Anchored a cadence after the present before on a variable refresh, it woke frames
    /// late: in spin at 30 fps, 33% of steps within 0.5 ms of the cadence, against 74%.)
    pub(crate) fn pace_sim_origin(&self, frame: u64) {
        let mut wake = 0;
        {
            let mut st = self.state();
            if st.last_sim_frame == Some(frame) {
                return;
            }
            let requested = st.interval();
            let step = st.schedule.cadence(requested);
            if step != 0 {
                let now = self.clock.now();
                match st.schedule.next_deadline(requested) {
                    0 => {
                        if st.sim_phase > now {
                            wake = st.sim_phase;
                        }
                        st.sim_phase = st.sim_phase.max(now) + step;
                    }
                    deadline => {
                        let pending = (st.pending_wakes.len() as u64 + u64::from(st.bound)).min(SIM_PENDING_MOST as u64);
                        let anchored = (deadline + pending * step).saturating_sub(st.work_estimate(step));
                        if anchored > now {
                            wake = anchored;
                        }
                        st.sim_phase = anchored.max(now) + step;
                    }
                }
            } else {
                st.sim_phase = 0;
            }
        }
        if wake != 0 {
            self.clock.sleep_until(wake);
        }
        let woke = self.clock.now();
        self.state().note_sim_paced(Some(frame), woke);
    }

    fn gpu_input(&self, frame: u64, start: FrameStart) {
        let index = {
            let st = self.state();
            if st.last_sim_frame == Some(frame) {
                return;
            }
            crate::frame::current() + 1 + st.pending_wakes.len() as u64
        };
        if !crate::vk::anti_lag::input(index, start) {
            self.pace_sim_origin(frame);
            return;
        }
        let woke = self.clock.now();
        self.state().note_sim_paced(Some(frame), woke);
    }

    /// GetFrameStatistics: the origin of `token`, and its present once it happened, as the title's mask asks.
    pub(crate) fn statistics(&self, token: u64, mask: u32, out: &mut [StatisticsEntry]) -> usize {
        let mut st = self.state();
        let Some(r) = st.find(token).copied() else { return 0 };
        let mut n = 0;
        let mut push = |kind, qpc| {
            if n < out.len() {
                out[n] = StatisticsEntry { kind, token, qpc, ..StatisticsEntry::default() };
                n += 1;
            }
        };
        if mask & STAT_ORIGIN != 0 {
            push(STAT_ORIGIN, r.origin_qpc);
        }
        if r.presented && r.present_qpc != 0 && mask & STAT_PRESENT != 0 {
            push(STAT_PRESENT, r.present_qpc);
        }
        n
    }
}

static POLICY: OnceLock<Policy> = OnceLock::new();

pub fn policy() -> &'static Policy {
    POLICY.get_or_init(|| Policy::with(Box::new(System)))
}

pub fn set_live_frame_start(start: FrameStart) {
    policy().set_live_start(start);
}

impl Policy {
    fn set_live_start(&self, start: FrameStart) {
        let row = match start {
            FrameStart::Off => 1,
            FrameStart::PresentTimed => 2,
            FrameStart::AntiLag => 3,
            FrameStart::GpuTimed => 4,
            FrameStart::GpuWait => 5,
            FrameStart::Reflex => 6,
        };
        self.live_start.store(row, std::sync::atomic::Ordering::Relaxed);
    }

    fn frame_start(&self) -> FrameStart {
        match self.live_start.load(std::sync::atomic::Ordering::Relaxed) {
            1 => FrameStart::Off,
            2 => FrameStart::PresentTimed,
            3 => FrameStart::AntiLag,
            4 => FrameStart::GpuTimed,
            5 => FrameStart::GpuWait,
            6 => FrameStart::Reflex,
            _ => crate::settings::settings().frame_start,
        }
    }

    /// How many frames may be on the card at once: `display.frame_latency`, from 1 to [`MAX_FRAMES_ON_CARD`].
    pub(crate) fn frames_on_card(&self) -> u32 {
        let asked = match self.live_latency.load(std::sync::atomic::Ordering::Relaxed) {
            0 => crate::settings::settings().frame_latency.get(),
            live => live,
        };
        asked.clamp(1, MAX_FRAMES_ON_CARD)
    }
}

/// What holds the title's frame beginnings for the choice `start`: Anti-Lag 2 and Reflex only on a card that offers
/// them (`offered`), present-timed in its place otherwise. Anti-Lag 2 also steps aside while more than one frame may be on
/// the card (`display.frame_latency`): its delay holds a frame so that one is on the card, the very bubble the deeper
/// flip wait removes, and present-timed pacing counts the frames begun and not yet presented itself
/// ([`Policy::pace_sim_origin`]).
fn runs(start: FrameStart, offered: bool, frames_on_card: u32) -> FrameStart {
    match start {
        FrameStart::AntiLag | FrameStart::Reflex if !offered => FrameStart::PresentTimed,
        FrameStart::AntiLag | FrameStart::Reflex | FrameStart::GpuTimed | FrameStart::GpuWait if frames_on_card > 1 => FrameStart::PresentTimed,
        start => start,
    }
}

/// What holds the title's frame beginnings now.
pub(crate) fn frame_start_running() -> FrameStart {
    let start = policy().frame_start();
    let offered = match start {
        FrameStart::Reflex => crate::vk::reflex::offered(),
        _ => crate::vk::anti_lag::offered(),
    };
    runs(start, offered, policy().frames_on_card())
}

// The title marks simulation on the thread that starts the frame, between
// the return from its pace wait and the handoff to the render workers.
// This is a scheduling hint. No data or order depends on it.
static SIMULATION: AtomicU64 = AtomicU64::new(u64::MAX);

/// The frame currently using the CPU for simulation, if the title marked one.
pub fn simulation_frame() -> Option<u64> {
    let frame = SIMULATION.load(Ordering::Relaxed);
    (frame != u64::MAX).then_some(frame)
}


static DRAWING_SINCE: AtomicU64 = AtomicU64::new(0);
static DREW_FROM: AtomicU64 = AtomicU64::new(0);
static DREW_UNTIL: AtomicU64 = AtomicU64::new(0);
static RESTED_NS: AtomicU64 = AtomicU64::new(0);
static FRAME_NS: AtomicU64 = AtomicU64::new(0);
const STALLED_NS: u64 = 100_000_000;
const SPARE_NS: u64 = 1_000_000;

fn drawing_began(now: u64) {
    RESTED_NS.store(now.saturating_sub(DREW_UNTIL.load(Ordering::Relaxed)), Ordering::Relaxed);
    let took = now.saturating_sub(DREW_FROM.swap(now, Ordering::Relaxed));
    if took < STALLED_NS {
        let usual = FRAME_NS.load(Ordering::Relaxed);
        FRAME_NS.store(if usual == 0 { took } else { (usual * 7 + took) / 8 }, Ordering::Relaxed);
    }
    DRAWING_SINCE.store(now, Ordering::SeqCst);
}

fn drawing_ended(now: u64) {
    DREW_UNTIL.store(now, Ordering::Relaxed);
    DRAWING_SINCE.store(0, Ordering::SeqCst);
}

pub fn drawing() -> bool {
    let since = DRAWING_SINCE.load(Ordering::SeqCst);
    since != 0 && crate::frame::monotonic_ns().saturating_sub(since) < STALLED_NS
}

pub fn render_room(spent: std::time::Duration) -> Option<std::time::Duration> {
    let since = DRAWING_SINCE.load(Ordering::Relaxed);
    let last = if since != 0 { since } else { DREW_UNTIL.load(Ordering::Relaxed) };
    let (rested, frame) = (RESTED_NS.load(Ordering::Relaxed), FRAME_NS.load(Ordering::Relaxed));
    if last == 0
        || frame == 0
        || rested >= STALLED_NS
        || crate::frame::monotonic_ns().saturating_sub(last) >= STALLED_NS
    {
        return None;
    }
    let idle = (spent.as_nanos() as u64 + rested).saturating_sub(SPARE_NS);
    Some(std::time::Duration::from_nanos(idle.clamp(frame / 8, frame / 4)))
}

/// The title's `gfxFrameTrace_Mark(frame, phase, value)`, which its frame-start hook calls before the title's own: at
/// its pace wait (phase 0xb), the frame's beginning is held as `display.frame_start` says.
pub fn frame_trace_mark(frame: u64, phase: u8) -> bool {
    const SIMULATION_START: u8 = 1;
    const SIMULATION_END: u8 = 2;
    const RECORDING_START: u8 = 3;
    const RECORDING_END: u8 = 4;
    const PACE_WAIT: u8 = 0x0b;
    match phase {
        SIMULATION_START => SIMULATION.store(frame, Ordering::Relaxed),
        SIMULATION_END => {
            SIMULATION.store(u64::MAX, Ordering::Relaxed);
            crate::vk::reflex::simulated();
            crate::frame_cost::simulation_ended();
        }
        PACE_WAIT => SIMULATION.store(u64::MAX, Ordering::Relaxed),
        RECORDING_START => {
            drawing_began(crate::frame::monotonic_ns());
            crate::frame_cost::recording_began();
        }
        RECORDING_END => {
            drawing_ended(crate::frame::monotonic_ns());
            crate::frame_cost::recording_ended();
        }
        _ => return false,
    }
    if phase != PACE_WAIT || frame == u64::MAX {
        return false;
    }
    pengvin_core::diagnostics::perf::title::step(pengvin_core::diagnostics::perf::Subsystem::Simulation);
    let start = crate::light::start();
    if start.is_some() { crate::light::simulation(); }
    let _held = crate::frame_cost::wait();
    match frame_start_running() {
        mode @ (FrameStart::AntiLag | FrameStart::Reflex | FrameStart::GpuTimed | FrameStart::GpuWait) => {
            policy().gpu_input(frame, mode);
            crate::light::Counter::AntiLag.since(start);
        }
        FrameStart::PresentTimed => {
            crate::vk::anti_lag::leave();
            policy().pace_sim_origin(frame);
            crate::light::Counter::Limiter.since(start);
        }
        FrameStart::Off => crate::vk::anti_lag::leave(),
    }
    true
}

/// GetFrameStatistics's arguments checked: an entry array of `count` entries.
pub(crate) fn statistics(token: u64, mask: u32, count: *mut u32, entries: *mut StatisticsEntry) -> HRESULT {
    if count.is_null() || entries.is_null() {
        return E_POINTER;
    }
    // SAFETY: checked non-null; the title passes how many entries its array holds.
    let capacity = unsafe { count.read() } as usize;
    // SAFETY: as above, `capacity` entries.
    let out = unsafe { std::slice::from_raw_parts_mut(entries, capacity) };
    let n = policy().statistics(token, mask, out);
    // SAFETY: as above.
    unsafe { count.write(n as u32) };
    S_OK
}

#[cfg(test)]
mod tests;

/// The present PresentX handed over that is being made: its token and its plan once authorised, and whether it was
/// queued to be waited on until it settles on the screen.
struct Making {
    present: Mutex<Option<(u64, Option<Plan>)>>,
    queued: std::sync::atomic::AtomicBool,
}

impl Making {
    const fn new() -> Making {
        Making { present: Mutex::new(None), queued: std::sync::atomic::AtomicBool::new(false) }
    }

    fn start(&self, token: u64, plan: Option<Plan>) {
        *self.present.lock().unwrap_or_else(|e| e.into_inner()) = Some((token, plan));
    }

    fn plan(&self) -> Option<Plan> {
        self.present.lock().unwrap_or_else(|e| e.into_inner()).and_then(|(_, plan)| plan)
    }

    fn queue(&self) {
        self.queued.store(true, std::sync::atomic::Ordering::Relaxed);
    }

    /// The present of `token` is done. Only the present being made gives up its plan and its place in the queue for
    /// the screen: a queue released while it is being made is done with presents of its own. Authorised and not
    /// queued for the screen, it settles here.
    fn done(&self, policy: &Policy, token: u64, shown: bool, point: Option<(u64, u64)>) {
        let made = self.present.lock().unwrap_or_else(|e| e.into_inner()).take_if(|(at, _)| *at == token);
        let queued = made.is_some() && self.queued.swap(false, std::sync::atomic::Ordering::Relaxed);
        policy.present_done(token, shown, point);
        if made.is_some_and(|(_, plan)| plan.is_some()) && !queued {
            policy.settled();
        }
    }
}

static MAKING: Making = Making::new();

/// The present being made is waited on until it settles: [`Policy::settled`] then says so.
pub(crate) fn queued_for_screen() {
    MAKING.queue();
}

/// PresentX's present of `token`, authorised as `plan`, is about to be made.
pub fn presenting(token: u64, plan: Option<Plan>) {
    MAKING.start(token, plan);
}

/// How the present being made was authorised ([`Policy::authorize`]); `None` for a present PresentX did not make.
pub(crate) fn accept() -> Option<Plan> {
    MAKING.plan()
}

/// PresentX's present of `token` is done: `shown` when the swapchain took it, after the card's `point`.
pub fn presented(token: u64, shown: bool, point: Option<(u64, u64)>) {
    MAKING.done(policy(), token, shown, point);
}
