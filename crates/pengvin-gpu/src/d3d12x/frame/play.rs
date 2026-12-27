use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Mutex, MutexGuard, Once, OnceLock};

use smallvec::SmallVec;

use super::super::backend::{self, VkBackend};
use super::super::list;
use super::super::sends::{self, Note};
use super::super::{pass_time, sync};
use super::fuse::{self, Seat};
use super::graph::{Frame, Look, Recorded, Shape};
use super::kept;
use super::link::{self, Reached};
use super::memory::Told;
use super::pass::{Body, Kind, Pass, Place, Step};
use super::ready::{self, Lease, Parts};
use super::sample;
use super::schedule::{self, Planned, Turn};
use super::stood::{self, Marks, Passed};
use crate::um;
use crate::vk::ffi::pass::{
    LATE_MARKS, OUTER, PFN_vkCmdBeginPassPENGVIN, PFN_vkCmdEndPassPENGVIN, STARTS_LIST, Stale, Units, VkPassBeginPENGVIN, VkPassEndPENGVIN, VkPassWaitPENGVIN,
};
use crate::vk::ffi::*;
use crate::vk::tape;

pengvin_core::switch!(PASS_CHAINS = "dev.gpu.pass_chains", Nvk, Launch, "Starts a planned pass's dispatches from the one before instead of waiting for the card.");

const PRE_RASTERIZATION: VkFlags64 = 1 << 38;
const NAMES: usize = 1 << 14;

type Passes = (PFN_vkCmdBeginPassPENGVIN, PFN_vkCmdEndPassPENGVIN);

static NUMBERS: AtomicU32 = AtomicU32::new(1);
static TWICE: AtomicU32 = AtomicU32::new(0);
static KEEP: AtomicBool = AtomicBool::new(false);
static FRAMES: Mutex<Vec<Box<Frame>>> = Mutex::new(Vec::new());
static NAMED: [[AtomicU64; 2]; NAMES] = [const { [const { AtomicU64::new(0) }; 2] }; NAMES];

#[derive(Default)]
struct Seen {
    look: Option<Look>,
    mapped: u64,
}

#[derive(Default)]
struct Played {
    seen: Seen,
    shape: Option<Shape>,
    reached: Option<Arc<Reached>>,
    lease: Option<Lease>,
    _joined: Vec<Pass>,
}

pub(in crate::d3d12x) struct Score {
    family: Option<u32>,
    given: Mutex<Option<(Vec<Step>, Told)>>,
    read: OnceLock<Recorded>,
    played: Mutex<Played>,
    sent: AtomicBool,
    again: AtomicBool,
    kept: AtomicBool,
}

fn held<T>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(|e| e.into_inner())
}

impl Score {
    pub(in crate::d3d12x) fn new(steps: Vec<Step>, told: Told, family: Option<u32>) -> Self {
        Self { family, given: Mutex::new(Some((steps, told))), read: OnceLock::new(), played: Mutex::default(), sent: AtomicBool::new(false), again: AtomicBool::new(false), kept: AtomicBool::new(false) }
    }

    fn read(&self) -> &Recorded {
        self.read.get_or_init(|| {
            let (steps, told) = held(&self.given).take().unwrap_or_default();
            Recorded::new(steps, told)
        })
    }

    pub(in crate::d3d12x) fn play(&self, list: VkCommandBuffer, cmd: VkCommandBuffer) -> VkResult {
        let (Some(vk), Some(card)) = (backend::get(), super::card()) else { return VK_ERROR_INITIALIZATION_FAILED };
        let mut clock = sends::Clock::start();
        let again = self.read.get().is_some();
        let given = self.read();
        if again {
            given.forget_sizes();
        }
        clock.lap(Note::ReadNs);
        let look = again.then(|| given.look());
        clock.lap(Note::LookNs);
        let mut frame = held(&FRAMES).pop().unwrap_or_default();
        frame.gather_memory(given, look.as_ref());
        clock.lap(Note::GatherNs);
        let passes = vk.fns.cmd_begin_pass.zip(vk.fns.cmd_end_pass);
        let now = crate::frame::current();
        let mut shape = frame.shape(given);
        let plan = shape.as_ref().and_then(|shape| kept::find(shape, now)).inspect(|_| sends::note(Note::Kept));
        let known = plan.is_some();
        clock.lap(Note::FindNs);
        let plan = plan.unwrap_or_else(|| {
            let landed = fuse::landed();
            frame.build(card, given);
            let plan = Arc::new(schedule::plan(&frame, card, passes.is_some()));
            shape = shape.take().filter(|_| frame.steady() && plan.lasts());
            if let Some(shape) = &shape {
                kept::keep(shape, Arc::clone(&plan), now, frame.waits_for_a_shader().then_some(landed));
            }
            plan
        });
        clock.lap(Note::BuildNs);
        let reached = frame.reached(given, &plan);
        clock.lap(Note::ReachNs);
        let family = self.family.filter(|_| passes.is_some() && ready::wanted(vk));
        let kept = family.and_then(|family| Some((family, Parts::of(&frame, given, &plan, known)?)));
        let (result, reached, lease) = perform(vk, (&frame, given), &plan, (passes, self.family), reached, kept, (list, cmd));
        *held(&self.played) = Played {
            seen: Seen { look, mapped: frame.mapped() },
            shape,
            reached: Some(reached),
            lease,
            _joined: std::mem::take(&mut frame.joined),
        };
        held(&FRAMES).push(frame);
        clock.lap(Note::RecordNs);
        result.err().unwrap_or(VK_SUCCESS)
    }

    fn stands(&self) -> bool {
        let Some(given) = self.read.get() else { return true };
        let mut played = held(&self.played);
        if um::moved(played.seen.mapped, given.ranges()) {
            sends::note(Note::Moved);
            return false;
        }
        if given.still(played.seen.look.as_ref()) {
            return true;
        }
        let look = given.look();
        let (Some(shape), Some(before)) = (&played.shape, &played.reached) else { return false };
        let mut frame = held(&FRAMES).pop().unwrap_or_default();
        frame.gather_memory(given, Some(&look));
        let same = frame.shape(given).is_some_and(|now| now.words == shape.words);
        let reached = same.then(|| before.again(frame.reached(given, before.plan()))).flatten();
        let mapped = frame.mapped();
        held(&FRAMES).push(frame);
        let Some(reached) = reached.filter(|_| !um::moved(played.seen.mapped, given.ranges())) else { return false };
        played.seen = Seen { look: Some(look), mapped };
        played.reached = Some(Arc::new(reached));
        sends::note(Note::Stood);
        true
    }

    fn lease(&self) -> Option<Lease> {
        held(&self.played).lease.take()
    }

    pub(in crate::d3d12x) fn reached(&self) -> Option<Arc<Reached>> {
        held(&self.played).reached.clone().filter(|_| !self.again.load(Relaxed))
    }
}

fn number(count: u32) -> u32 {
    const HALF: u32 = 1 << 16;
    let count = count.min(HALF - 1);
    loop {
        let first = NUMBERS.fetch_add(count, Relaxed);
        let within = first % HALF;
        if within != 0 && within + count <= HALF {
            return first / HALF * 2 * HALF | within;
        }
    }
}

type Lists = (VkCommandBuffer, VkCommandBuffer);

fn perform(
    vk: &'static VkBackend,
    (frame, given): (&Frame, &Recorded),
    plan: &Arc<Planned>,
    (passes, family): (Option<Passes>, Option<u32>),
    mut reached: Reached,
    kept: Option<(u32, Parts<'_>)>,
    (list, own): Lists,
) -> (Result<(), VkResult>, Arc<Reached>, Option<Lease>) {
    tape::stand_in(list, 0);
    let found = kept.as_ref().and_then(|(family, parts)| ready::find(vk, *family, plan, parts, &reached));
    if let Some(found) = found {
        match found.reached(reached) {
            Some(mut now) => {
                now.number(found.first());
                for (turn, at) in plan.turns.iter().zip(0..) {
                    if now.told(turn, at)
                        && let Some(steps) = &turn.steps
                    {
                        let (program, place) = given.lead(steps);
                        name(now.first + turn.node, program, place);
                    }
                }
                let now = Arc::new(now);
                tape::stand_in(list, found.cmd());
                stood::again(found.cmd());
                sends::note(Note::Planned);
                sends::note(Note::Ready);
                return (Ok(()), Arc::clone(&now), Some(found.lend(&now)));
            }
            None => {
                found.leave();
                reached = frame.reached(given, plan);
            }
        }
    }
    let fresh = kept.and_then(|(family, parts)| Some((ready::fresh(vk, family, plan)?, parts)));
    reached.number(fresh.as_ref().map_or_else(|| number(plan.nodes), |(fresh, _)| fresh.first()));
    let cmd = fresh.as_ref().map_or(own, |(fresh, _)| fresh.cmd());
    let recorded = record(vk, (frame, given, family), plan, passes, &reached, (cmd, fresh.is_some()));
    let (result, whole) = recorded.map_or_else(|refused| (Err(refused), false), |whole| (Ok(()), whole));
    let reached = Arc::new(reached);
    let lease = fresh.filter(|_| result.is_ok()).map(|(fresh, parts)| {
        tape::stand_in(list, cmd);
        fresh.lend(parts, &reached, whole)
    });
    (result, reached, lease)
}

fn name(pass: u32, program: Option<u64>, place: Place) {
    let named = &NAMED[pass as usize % NAMES];
    named[0].store(0, Release);
    named[1].store(u64::from(place.list) << 32 | u64::from(place.call), Release);
    named[0].store(u64::from(pass) << 32 | program.unwrap_or(0) & 0xffff_ffff, Release);
}

pub(in crate::d3d12x) fn given_twice() -> u32 {
    TWICE.load(Relaxed)
}

pub(in crate::d3d12x) fn named(pass: u32) -> Option<(u32, Place)> {
    let named = &NAMED[pass as usize % NAMES];
    let (told, place) = (named[0].load(Acquire), named[1].load(Acquire));
    let own = pass != 0 && (told >> 32) as u32 == pass && named[0].load(Acquire) == told;
    own.then_some((told as u32, Place { list: (place >> 32) as u32, call: place as u32 }))
}

fn stages(units: Units) -> VkFlags64 {
    const HELD: [(Units, VkFlags64); 7] = [
        (
            Units::FRONT,
            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT | VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT,
        ),
        (Units::GEOMETRY, PRE_RASTERIZATION),
        (Units::DEPTH, VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT),
        (Units::PIXEL, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT),
        (Units::COLOR, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT),
        (Units::COMPUTE, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT),
        (Units::COPY, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT),
    ];
    if units.meets(Units::BUILD) || units.meets(Units::HOST) {
        return VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    }
    HELD.into_iter().filter(|(unit, _)| units.meets(*unit)).fold(VK_PIPELINE_STAGE_2_NONE, |all, (_, stage)| all | stage)
}

fn read(stale: Stale) -> VkFlags64 {
    const HELD: [(Stale, VkFlags64); 4] = [
        (Stale::TEXTURE, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
        (Stale::DATA, VK_ACCESS_2_SHADER_STORAGE_READ_BIT),
        (Stale::CONSTANT, VK_ACCESS_2_UNIFORM_READ_BIT),
        (Stale::INDIRECT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT),
    ];
    if stale.0 & Stale::HEADERS.0 != 0 {
        return VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    }
    HELD.into_iter().filter(|(kind, _)| stale.0 & kind.0 != 0).fold(VK_ACCESS_2_NONE, |all, (_, access)| all | access)
}

fn guard(vk: &VkBackend, cmd: VkCommandBuffer, from: Units, stale: Stale, shows: bool) {
    let before = match from.is_empty() {
        true => (VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE),
        false => (stages(from), VK_ACCESS_2_MEMORY_WRITE_BIT),
    };
    let host = if shows { (VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT) } else { (VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE) };
    let after = (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | host.0, read(stale) | host.1);
    unsafe { vk.ctx.order(cmd, before, after) };
}

fn awaits(room: usize) -> VkPassWaitPENGVIN {
    VkPassWaitPENGVIN { pass: OUTER, from: Units(link::fits(room) as u16), ..VkPassWaitPENGVIN::default() }
}

struct Hand<'a> {
    vk: &'static VkBackend,
    frame: &'a Frame,
    given: &'a Recorded,
    passes: Option<Passes>,
    reached: &'a Reached,
    marks_late: bool,
    rooms: bool,
    cmd: VkCommandBuffer,
    seat: Seat,
    marks: Option<Marks>,
    keeps: bool,
    whole: bool,
}

impl Hand<'_> {
    fn turn(&mut self, at: u32, turn: &Turn) {
        let &mut Self { vk, frame, given, passes, reached, cmd, .. } = self;
        let first = reached.first;
        let pass = first + turn.node;
        let late = self.marks_late && turn.marks;
        let outer = reached.rooms.binary_search_by_key(&at, |room| room.turn).ok().filter(|_| self.rooms);
        let awaited = self.rooms && reached.awaited(at);
        if let Some(from) = turn.guard {
            guard(vk, cmd, from, if passes.is_some() { turn.shows } else { Stale::HEADERS }, false);
        }
        if turn.kind == Kind::Wall && turn.made.meets(Units::HOST) && !late {
            list::host_barrier(cmd);
        }
        let fetches = turn.guard.is_some() && turn.shows.0 & Stale::INDIRECT.0 != 0;
        let blank = VkPassWaitPENGVIN::default();
        let own = late || awaited || !turn.waits.is_empty() || !turn.later.is_empty();
        let told = passes.filter(|_| own);
        if let Some((begin, end)) = passes {
            let empty = |pass: u32, units: u32, wait: Option<VkPassWaitPENGVIN>| {
                let begins = VkPassBeginPENGVIN { pass, units, waitCount: u32::from(wait.is_some()), chained: 0, pWaits: wait.as_ref().map_or(std::ptr::null(), |wait| wait) };
                unsafe {
                    begin(cmd, &begins);
                    end(cmd, &VkPassEndPENGVIN { pass, ..VkPassEndPENGVIN::default() });
                }
            };
            if let Some(room) = outer.filter(|_| !own) {
                empty(pass, u32::from(turn.units.0), Some(awaits(room)));
            }
            if at == 0 || fetches || turn.fresh {
                empty(0, if turn.fresh { STARTS_LIST } else { 0 }, fetches.then_some(VkPassWaitPENGVIN { from: Units::FRONT, stale: Stale::INDIRECT, ..blank }));
            }
        }
        if let Some((begin, _)) = told {
            let number = |pass: u32| if pass == 0 { 0 } else { first + pass };
            let around = outer.map(awaits);
            let own = turn.waits.iter().map(|wait| VkPassWaitPENGVIN { pass: number(wait.pass), from: wait.from, to: wait.to, stale: wait.stale });
            let waits: SmallVec<[VkPassWaitPENGVIN; 8]> = around.into_iter().chain(own).collect();
            let filled = turn.chained != 0
                && frame.played(given, turn).any(|pass| matches!(&pass.body, Body::Launch(launch) if launch.filled()));
            let begins = VkPassBeginPENGVIN {
                pass,
                units: u32::from(turn.units.0) | if late { LATE_MARKS } else { 0 },
                waitCount: waits.len() as u32,
                chained: if filled || !PASS_CHAINS.on() { 0 } else { turn.chained },
                pWaits: waits.as_ptr(),
            };
            unsafe { begin(cmd, &begins) };
            let (program, place) = match &turn.steps {
                Some(steps) => given.lead(steps),
                None => (frame.node(turn.node).program, frame.node(turn.node).place),
            };
            name(pass, program, place);
        }
        if let Some(marks) = &mut self.marks {
            let mut played = frame.played(given, turn).peekable();
            let place = played.peek().map_or(Place::default(), |first| first.place);
            let program = played.find_map(|pass| pass.program).unwrap_or(0) as u32;
            marks.start(Passed { pass, kind: turn.kind, program, place });
        }
        for pass in frame.played(given, turn) {
            pass_time::planned(cmd, pass.kind, pass.program);
            if !matches!(pass.body, Body::Launch(_)) {
                self.seat.rise(vk, cmd);
            }
            let kept = self.keeps && ready::is_piece(turn, self.marks_late, &pass.body);
            let begun = kept && ready::begin(vk, cmd, 0, 0, 0) == VK_SUCCESS;
            self.whole &= begun == kept;
            match &pass.body {
                Body::Launch(launch) => {
                    launch.record(vk, cmd, &mut self.seat);
                    continue;
                }
                Body::Crowded(crowded) => {
                    crowded.record(vk, cmd, &mut self.seat);
                    continue;
                }
                Body::Cut(cut) => tape::replay(*cut, cmd),
                Body::Hits(step) => step.record(vk, cmd),
                Body::Ordered(step) => step.record(vk, cmd),
                Body::Nothing => {}
            }
            if begun {
                self.whole &= ready::end(vk, cmd) == VK_SUCCESS;
            }
            self.seat = Seat::default();
        }
        self.seat.rise(vk, cmd);
        if let Some((_, end)) = told {
            let ends = VkPassEndPENGVIN { pass, made: turn.made, later: if awaited { turn.later.with(Units::PIXEL) } else { turn.later }, queues: 0 };
            unsafe { end(cmd, &ends) };
        }
        if let Some(marks) = &self.marks {
            marks.end();
        }
    }
}

fn record(
    vk: &'static VkBackend,
    (frame, given, family): (&Frame, &Recorded, Option<u32>),
    &Planned { ref turns, marks_late, .. }: &Planned,
    passes: Option<Passes>,
    reached: &Reached,
    (cmd, keeps): (VkCommandBuffer, bool),
) -> Result<bool, VkResult> {
    vk.try_begin_command_buffer_for(cmd, 0, || None)?;
    if let Some(keep) = vk.fns.keep_commands.filter(|_| keeps) {
        match unsafe { keep(cmd) } {
            VK_SUCCESS => {}
            refused => return Err(refused),
        }
    }
    let rooms = vk.fns.await_passes.is_some();
    let mut hand = Hand { vk, frame, given, passes, reached, marks_late: marks_late && rooms, rooms, cmd, seat: Seat::default(), marks: Marks::of(cmd, turns.len(), family), keeps, whole: true };
    turns.iter().zip(0..).for_each(|(turn, at)| hand.turn(at, turn));
    if let Some(marks) = hand.marks.take() {
        marks.close(keeps);
    }
    if sample::taking() {
        sample::list(frame, given, reached.plan(), reached.first);
    }
    let shows = um::shared() && turns.iter().any(|turn| !turn.made.is_empty());
    if shows {
        guard(vk, cmd, Units::ALL, Stale::HEADERS, true);
    }
    sends::note(Note::Planned);
    sends::count(Note::Passes, turns.len() as u64);
    sends::count(Note::Waits, turns.iter().map(|turn| turn.waits.len() as u64).sum());
    for (why, crowded) in [(Note::GuardedCall, false), (Note::GuardedMany, true)] {
        sends::count(why, turns.iter().filter(|turn| turn.guard.is_some() && turn.crowded == crowded).count() as u64);
    }
    let whole = hand.whole;
    vk.try_end_command_buffer(cmd).map(|()| whole)
}

pub(in crate::d3d12x) fn settle(cmds: &[VkCommandBuffer]) -> Result<(), VkResult> {
    let mut clock = sends::Clock::start();
    tape::settle(cmds.iter().copied())?;
    clock.lap(Note::AwaitNs);
    let scores: SmallVec<[(VkCommandBuffer, Arc<Score>); 16]> = cmds.iter().filter_map(|&cmd| Some((cmd, sync::score(cmd)?))).collect();
    let stale: SmallVec<[AtomicBool; 16]> = scores.iter().map(|_| AtomicBool::new(false)).collect();
    let check = |at: usize| {
        let score = &scores[at].1;
        if !score.sent.load(Relaxed) && !score.stands() {
            stale[at].store(true, Relaxed);
        }
    };
    tape::together(scores.len(), &check, |_| {});
    for ((cmd, score), stale) in scores.iter().zip(&stale) {
        let cmd = *cmd;
        let twice = score.sent.swap(true, Relaxed);
        if twice {
            let ran = sync::ran(cmd);
            if ran {
                TWICE.fetch_add(1, Relaxed);
                KEEP.store(true, Relaxed);
            }
            if !ran || !score.kept.load(Relaxed) {
                score.again.store(true, Relaxed);
                static TOLD: Once = Once::new();
                TOLD.call_once(|| tracing::warn!(ran, "a planned list was given twice: what its passes wait for is only right the first time"));
                continue;
            }
        }
        if twice || stale.load(Relaxed) {
            sends::note(Note::Again);
            tape::again(cmd)?;
        }
        if sample::taking()
            && let Some(reached) = score.reached()
        {
            sample::sent(reached.first, reached.plan().turns.len() as u32);
        }
        if let Some(lease) = score.lease() {
            sync::hold(cmd, lease);
        }
        if KEEP.load(Relaxed) {
            score.kept.store(true, Relaxed);
        } else {
            tape::spend(cmd);
        }
    }
    clock.lap(Note::CheckNs);
    Ok(())
}

pub(in crate::d3d12x) fn hand(cmd: VkCommandBuffer, steps: Vec<Step>, told: Told, family: Option<u32>) {
    let score = Arc::new(Score::new(steps, told, family));
    sync::planned(cmd, Arc::clone(&score));
    tape::seal(cmd, move |real| score.play(cmd, real));
}
