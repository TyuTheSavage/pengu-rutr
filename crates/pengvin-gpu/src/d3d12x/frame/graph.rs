use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::hash::{BuildHasherDefault, Hash, Hasher};
use std::sync::Mutex;

use pengvin_core::gpu::nvidia::Plan;
use smallvec::{SmallVec, smallvec};

use super::super::sends::{self, Note};
use super::super::slot_map::FastHasher;
use super::super::{bound, crumbs};
use super::areas::{Anywhere, Area, Areas, Late, Log, Of, View};
use super::cells::Cells;
use super::closure::Closure;
use super::cost::{Cost, Load};
use super::link::{Reached, Span, Touched};
use super::memory::{Rows, STRUCTURES, Slot, Told, Use};
use super::pass::{Ask, EVERYTHING, Kind, Pass, Place, SHADING, Step};
use super::schedule::{Planned, Steps, Turn};
use super::{fuse, hits, order};
use crate::um::{self, Backing};
use crate::vk::ffi::pass::{Stale, Units};

#[derive(Default)]
pub(super) struct Recorded {
    steps: Vec<Step>,
    acts: Vec<Act>,
    asks: Vec<Asked>,
    named: Vec<Touch>,
    ranges: Vec<(u64, u64)>,
    wrote: Vec<u32>,
    rows: Vec<u32>,
    words: Vec<(u64, u32)>,
    placed: Vec<(u64, u32)>,
    by: Vec<(u32, u32)>,
}

pub(super) struct Shape {
    pub words: Vec<u64>,
    pub soft: bool,
}

#[derive(Default)]
pub(super) struct Look {
    rows: Vec<[u8; 32]>,
    words: Vec<Option<u32>>,
}

#[derive(Default)]
struct Reading {
    at: Vec<u64>,
    rows: Vec<[u8; 32]>,
    lost: Vec<bool>,
    seen: HashSet<(usize, u64), BuildHasherDefault<FastHasher>>,
}

impl Reading {
    fn read(&mut self) {
        crumbs::peek_rows(&self.at, &mut self.rows, &mut self.lost);
    }
}

thread_local! {
    static READING: RefCell<Reading> = RefCell::default();
}

struct Taken<'a>(Option<&'a [[u8; 32]]>);

impl<'a> Taken<'a> {
    fn next(&mut self, given: &'a [[u8; 32]]) -> &'a [[u8; 32]] {
        let Some(left) = &mut self.0 else { return given };
        let (now, rest) = left.split_at(given.len());
        *left = rest;
        now
    }
}

enum Act {
    Asks(std::ops::Range<usize>),
    Run(Run),
}

struct Asked {
    ask: Ask,
    range: u32,
    again: bool,
}

struct Run {
    steps: std::ops::Range<usize>,
    named: std::ops::Range<usize>,
    kind: Kind,
    cost: Cost,
    units: Units,
    made: Units,
    unknown: Units,
    reads: Units,
    constants: Units,
    bytes: u64,
    kept: bool,
    program: Option<u64>,
    place: Place,
}

#[derive(Clone, Copy)]
struct Touch {
    range: u32,
    units: Units,
    write: bool,
    whole: bool,
}

#[derive(Default)]
struct Ranges {
    known: Names,
    told: Vec<[(usize, Units); 2]>,
}

impl Ranges {
    fn clear(&mut self) {
        self.known.clear();
        self.told.clear();
    }

    fn name(&mut self, ranges: &mut Vec<(u64, u64)>, range: (u64, u64)) -> u32 {
        *self.known.entry(range).or_insert_with(|| {
            ranges.push(range);
            self.told.push([(0, Units::NONE); 2]);
            ranges.len() as u32 - 1
        })
    }
}

impl Recorded {
    pub(super) fn new(steps: Vec<Step>, told: Told) -> Self {
        thread_local! {
            static RANGES: RefCell<Ranges> = RefCell::default();
        }
        RANGES.with_borrow_mut(|ranges| {
            ranges.clear();
            Self::of(steps, told, ranges)
        })
    }

    fn of(steps: Vec<Step>, told: Told, ranges: &mut Ranges) -> Self {
        let card = super::card();
        let cost = |pass: &Pass| card.map_or(Cost::NONE, |card| Cost::of(card, pass));
        let mut out = Self { acts: Vec::with_capacity(steps.len()), ..Self::default() };
        let mut next = 0;
        while let Some(step) = steps.get(next) {
            let first = next;
            next += 1;
            let pass = match step {
                Step::Barrier(asks) => {
                    let from = out.asks.len();
                    for (at, ask) in asks.iter().enumerate() {
                        let same = |held: &Ask| (held.from, held.to, held.stale) == (ask.from, ask.to, ask.stale);
                        let range = named_by(ask).map_or(NONE, |range| ranges.name(&mut out.ranges, range));
                        out.asks.push(Asked { ask: *ask, range, again: asks[..at].iter().rev().take(8).any(same) });
                    }
                    if out.asks.len() > from {
                        out.acts.push(Act::Asks(from..out.asks.len()));
                    }
                    continue;
                }
                Step::Pass(pass) => pass,
            };
            let mut all = cost(pass);
            let mut program = pass.program;
            if light(pass, all.ns) {
                while let Some(Step::Pass(other)) = steps.get(next).filter(|_| next - first < MOST_TOGETHER) {
                    let more = cost(other);
                    if other.kind != pass.kind || !light(other, more.ns) || all.ns + more.ns > TOGETHER {
                        break;
                    }
                    all = all.with(more);
                    program = program.filter(|_| other.program == program);
                    next += 1;
                }
            }
            let run = out.run(&steps, first..next, ranges);
            out.acts.push(Act::Run(Run { cost: all, program, ..run }));
        }
        out.steps = steps;
        out.follow(told);
        out
    }

    fn follow(&mut self, told: Told) {
        if told.words.is_empty() {
            return;
        }
        let mut at = HashMap::new();
        for (step, held) in self.steps.iter().enumerate() {
            if let Step::Pass(pass) = held
                && pass.uses.ticket != 0
            {
                at.insert(pass.uses.ticket, step as u32);
            }
        }
        self.by = told.by.iter().filter_map(|(word, ticket)| Some((*word, *at.get(ticket)?))).collect();
        self.words = told.words;
        self.placed = self.words.iter().zip(0..).map(|(&(at, _), word)| (at, word)).collect();
        self.placed.sort_unstable();
    }

    pub(super) fn forget_sizes(&self) {
        for step in &self.steps {
            if let Step::Pass(Pass { body: super::pass::Body::Launch(launch), .. }) = step {
                launch.forget_size();
            }
        }
    }

    pub(super) fn ranges(&self) -> &[(u64, u64)] {
        &self.ranges
    }

    pub(super) fn lead(&self, steps: &Steps) -> (Option<u64>, Place) {
        let mut passes = steps.iter().cloned().flatten().filter_map(|step| self.step(step));
        let Some(first) = passes.next() else { return (None, Place::default()) };
        (first.program.filter(|_| passes.all(|pass| pass.program == first.program)), first.place)
    }

    fn uses(&self) -> impl Iterator<Item = (u32, &Pass)> {
        self.rows.iter().filter_map(|&step| Some((step, self.step(step)?)))
    }

    fn slots_at(&self) -> impl Iterator<Item = u64> + '_ {
        self.uses().flat_map(|(_, pass)| pass.uses.tables.iter().flat_map(Rows::at).chain(pass.uses.slots.iter().map(|slot| slot.at)))
    }

    pub(super) fn look(&self) -> Look {
        READING.with_borrow_mut(|reading| {
            reading.at.clear();
            reading.at.extend(self.slots_at());
            reading.read();
            let row = |(row, &lost): (&[u8; 32], &bool)| if lost { [0xff; 32] } else { *row };
            let rows = reading.rows.iter().zip(&reading.lost).map(row).collect();
            let mut words = vec![None; self.words.len()];
            self.reread(reading, |word, now| {
                words[word as usize] = now;
                true
            });
            Look { rows, words }
        })
    }

    pub(super) fn still(&self, look: Option<&Look>) -> bool {
        READING.with_borrow_mut(|reading| {
            let rows = match look {
                Some(look) => {
                    reading.at.clear();
                    reading.at.extend(self.slots_at());
                    reading.read();
                    reading.rows.iter().zip(&reading.lost).zip(&look.rows).all(|((now, lost), was)| !lost && now == was)
                }
                None => self.unmoved(reading),
            };
            rows && self.reread(reading, |word, now| now == look.map_or(Some(self.words[word as usize].1), |look| look.words[word as usize]))
        })
    }

    fn unmoved(&self, reading: &mut Reading) -> bool {
        reading.at.clear();
        reading.seen.clear();
        let mut was: SmallVec<[&[[u8; 32]]; 64]> = SmallVec::new();
        for (_, pass) in self.uses() {
            for table in &pass.uses.tables {
                if reading.seen.insert((std::sync::Arc::as_ptr(&table.words).addr(), table.base)) {
                    reading.at.extend(table.at());
                    was.push(&table.words);
                }
            }
            for slot in &pass.uses.slots {
                reading.at.push(slot.at);
                was.push(std::slice::from_ref(&slot.words));
            }
        }
        reading.read();
        !reading.lost.contains(&true) && was.into_iter().flatten().eq(&reading.rows)
    }

    fn reread(&self, reading: &mut Reading, mut with: impl FnMut(u32, Option<u32>) -> bool) -> bool {
        reading.at.clear();
        for &(at, _) in &self.placed {
            if reading.at.last() != Some(&(at & !31)) {
                reading.at.push(at & !31);
            }
        }
        reading.read();
        let mut row = 0;
        self.placed.iter().all(|&(at, word)| {
            while reading.at[row] != at & !31 {
                row += 1;
            }
            let from = (at & 31) as usize;
            let now = reading.rows[row].get(from..from + 4).filter(|_| !reading.lost[row]);
            with(word, now.and_then(|now| Some(u32::from_le_bytes(now.try_into().ok()?))))
        })
    }

    fn step(&self, step: u32) -> Option<&Pass> {
        match self.steps.get(step as usize) {
            Some(Step::Pass(pass)) => Some(pass),
            _ => None,
        }
    }

    fn run(&mut self, steps: &[Step], held: std::ops::Range<usize>, ranges: &mut Ranges) -> Run {
        let from = self.named.len();
        let mut run = Run {
            steps: held.clone(),
            named: from..from,
            kind: Kind::Wall,
            cost: Cost::NONE,
            units: Units::NONE,
            made: Units::NONE,
            unknown: Units::NONE,
            reads: Units::NONE,
            constants: Units::NONE,
            bytes: 0,
            kept: false,
            program: None,
            place: Place::default(),
        };
        for at in held.clone() {
            let Step::Pass(pass) = &steps[at] else { continue };
            if at == held.start {
                (run.kind, run.place) = (pass.kind, pass.place);
            }
            let uses = &pass.uses;
            run.kept |= uses.kept;
            run.units = run.units.with(pass.units);
            run.unknown = run.unknown.with(uses.unnamed_writes);
            run.reads = run.reads.with(uses.unnamed_reads);
            run.constants = run.constants.with(uses.unnamed_constants);
            if !uses.tables.is_empty() || !uses.slots.is_empty() {
                self.rows.push(at as u32);
            }
            for span in &uses.spans {
                let range = ranges.name(&mut self.ranges, (span.start, span.end));
                let told = &mut ranges.told[range as usize];
                if span.write && told[1].0 == 0 {
                    self.wrote.push(range);
                }
                let told = &mut told[usize::from(span.write)];
                let own = held.start + 1;
                if told.0 == own && within(span.units, told.1) {
                    continue;
                }
                *told = (own, if told.0 == own { told.1.with(span.units) } else { span.units });
                run.units = run.units.with(span.units);
                run.bytes = run.bytes.saturating_add(span.end - span.start);
                if span.write {
                    run.made = run.made.with(span.units);
                }
                self.named.push(Touch { range, units: span.units, write: span.write, whole: span.whole });
            }
        }
        run.named.end = self.named.len();
        run
    }
}

const UNITS: usize = 9;
const KINDS: usize = 5;
const SHADERS: [Units; 3] = [Units::GEOMETRY, Units::PIXEL, Units::COMPUTE];
const READS: usize = 0;
const CONSTANTS: usize = 1;
const RASTER: Units = Units(Units::DEPTH.0 | Units::COLOR.0);
const PARTS: usize = 1 << 16;
pub(super) const FIRST: u32 = 1;
const NONE: u32 = u32::MAX;
const SPACE: u32 = 48;
const FAR: u64 = 1 << SPACE;
const MOST_SPACES: usize = 60_000;
const MOST_TOGETHER: usize = 48;
const TOGETHER: u64 = 150_000;
const LIGHT: u64 = 20_000;
const MOST_KIN: usize = 4;
const MOST_BLENDED: usize = 12;
const NEAREST: usize = 8;
const LEAST_KIN: u64 = 64 << 10;
const EVERY: Stale = Stale(0x1f);
const SEEN: Stale = Stale(Stale::TEXTURE.0 | Stale::DATA.0);

pub(super) fn each(units: Units) -> impl Iterator<Item = usize> {
    let mut left = units.0;
    std::iter::from_fn(move || {
        if left == 0 {
            return None;
        }
        let at = left.trailing_zeros() as usize;
        left &= left - 1;
        Some(at)
    })
}

pub(super) const fn both(a: Units, b: Units) -> Units {
    Units(a.0 & b.0)
}

pub(super) const fn within(part: Units, whole: Units) -> bool {
    part.0 & !whole.0 == 0
}

pub(super) const fn before(units: Units) -> Units {
    let drawn = units.0 & Units::DRAWS.0;
    let mut all = units.0;
    if drawn != 0 {
        all |= (2 << drawn.ilog2()) - 1;
    }
    if units.0 & Units::COMPUTE.0 != 0 {
        all |= Units::FRONT.0;
    }
    Units(all)
}

pub(super) const fn after(units: Units) -> Units {
    let drawn = units.0 & Units::DRAWS.0;
    let mut all = units.0;
    if drawn != 0 {
        all |= Units::DRAWS.0 & !((1 << drawn.trailing_zeros()) - 1);
    }
    if units.0 & Units::FRONT.0 != 0 {
        all |= Units::COMPUTE.0;
    }
    Units(all)
}

fn shading(units: Units) -> impl Iterator<Item = (usize, Units)> {
    let other = Units::GEOMETRY.0 | Units::PIXEL.0 | Units::COMPUTE.0;
    let loose = units.0 & !other != 0;
    SHADERS.into_iter().enumerate().filter(move |(_, unit)| loose || units.meets(*unit)).map(move |(slot, unit)| {
        (slot, if units.meets(unit) { unit } else { units })
    })
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Edge {
    pub node: u32,
    pub from: Units,
    pub to: Units,
    pub stale: Stale,
    pub wait: bool,
    pub bytes: u64,
}

pub(super) enum What {
    Past,
    Pass(u32),
    Batch(u32),
    Joined(u32),
    Meet,
    Merged(u32),
}

pub(super) struct Node {
    pub what: What,
    pub kind: Kind,
    pub units: Units,
    pub made: Units,
    pub before: SmallVec<[Edge; 4]>,
    pub kin: SmallVec<[(u32, u64); 4]>,
    pub ns: u64,
    pub load: Load,
    pub bytes: u64,
    pub turn: u32,
    pub program: Option<u64>,
    pub place: Place,
    pub marks: bool,
    pub mark_read: bool,
    at: u64,
    fleeting: bool,
    rough: bool,
}

impl Node {
    fn new(what: What, at: u64) -> Self {
        Self {
            what,
            kind: Kind::Wall,
            units: Units::ALL,
            made: Units::ALL,
            before: SmallVec::new(),
            kin: SmallVec::new(),
            ns: 0,
            load: Load::Unknown,
            bytes: 0,
            turn: u32::MAX,
            program: None,
            place: Place::default(),
            marks: false,
            mark_read: false,
            at,
            fleeting: false,
            rough: true,
        }
    }

    pub(super) fn unreal(&self) -> bool {
        matches!(self.what, What::Meet | What::Merged(_))
    }
}

struct Fact {
    at: u64,
    tied: (u32, Units, Units, Stale),
    current: u32,
    units: Units,
    made: Units,
    seen: bool,
    merged: bool,
}

impl Fact {
    fn of(node: &Node) -> Self {
        Self {
            at: node.at,
            tied: (0, Units::NONE, Units::NONE, Stale::NONE),
            current: 0,
            units: node.units,
            made: node.made,
            seen: false,
            merged: false,
        }
    }
}

enum Member {
    Step(u32),
    Joined(u32),
}

struct Batch {
    rough: bool,
    parts: Vec<Member>,
}

#[derive(Default)]
pub(super) struct Dense {
    words: usize,
    sets: Vec<u64>,
    pub place: Vec<u32>,
    pub chosen: Vec<u32>,
    pub near: Vec<SmallVec<[u32; 6]>>,
}

#[derive(Clone, Copy)]
pub(super) struct Access {
    pub node: u32,
    pub units: Units,
    pub seen: bool,
    pub at: u64,
    over: u32,
    under: Units,
}

#[derive(Clone, Default)]
struct Piece {
    start: u32,
    end: u32,
    made: bool,
    writes: SmallVec<[Access; 2]>,
    reads: SmallVec<[Access; 2]>,
}

type Part = (u32, u32);

struct Range {
    first: u32,
    end: u32,
    quiet: bool,
    lost: bool,
}

type Sorted = (Vec<Access>, Vec<Access>);
type Names = HashMap<(u64, u64), u32, BuildHasherDefault<FastHasher<16>>>;

#[derive(Default)]
struct Pool {
    join: Option<u32>,
    fresh: Vec<u32>,
}

impl Pool {
    fn only(node: u32) -> Self {
        Self { join: Some(node), fresh: Vec::new() }
    }

    fn reset(&mut self, join: Option<u32>) {
        self.join = join;
        self.fresh.clear();
    }

    fn push(&mut self, node: u32) {
        if self.join != Some(node) && !self.fresh.iter().rev().take(4).any(|&held| held == node) {
            self.fresh.push(node);
        }
    }
}


struct Line {
    at: u64,
    turns: u64,
    own: [[u64; UNITS]; UNITS],
    clean: [[u64; KINDS]; UNITS],
    all: Pool,
    writers: Pool,
    released: [[Pool; 2]; 3],
    loose: [[Vec<u32>; 2]; 3],
    readers: [Pool; 3],
    fenced: Pool,
    wall: Option<u32>,
}

impl Default for Line {
    fn default() -> Self {
        Self {
            at: 1,
            turns: 1,
            own: [[0; UNITS]; UNITS],
            clean: [[0; KINDS]; UNITS],
            all: Pool::default(),
            writers: Pool::default(),
            released: Default::default(),
            loose: Default::default(),
            readers: Default::default(),
            fenced: Pool::default(),
            wall: None,
        }
    }
}

impl Line {
    fn reset(&mut self) {
        (self.at, self.turns, self.wall) = (1, 1, None);
        (self.own, self.clean) = ([[0; UNITS]; UNITS], [[0; KINDS]; UNITS]);
        self.loose.iter_mut().flatten().for_each(Vec::clear);
        let shaders = self.released.iter_mut().flatten().chain(&mut self.readers);
        shaders.chain([&mut self.all, &mut self.writers, &mut self.fenced]).for_each(|pool| pool.reset(None));
    }

    fn until(&self, to: Units, from: Units) -> u64 {
        each(to).flat_map(|to| each(from).map(move |from| self.own[to][from])).max().unwrap_or(0)
    }
}

fn light(pass: &Pass, ns: u64) -> bool {
    let traces = |span: &Use| !span.write && (span.start, span.end) == STRUCTURES;
    matches!(pass.kind, Kind::Compute | Kind::Draws | Kind::Copy | Kind::Clear) && ns <= LIGHT && !fuse::chosen(&pass.body) && !pass.uses.spans.iter().any(traces)
}

fn marks(kind: Kind, unknown: Units, made: Units) -> bool {
    kind == Kind::Wall && unknown.is_empty() && made.meets(Units::HOST)
}

fn late(program: Option<u64>) {
    const TOLD: usize = 16;
    static SEEN: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    let Some(program) = program else { return };
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < TOLD && !seen.contains(&program) {
        seen.push(program);
        tracing::info!(program = format_args!("{program:08x}"), "the title set a constant after the call that reads it: what the call touches follows the title's barriers");
    }
}

fn named_by(ask: &Ask) -> Option<(u64, u64)> {
    ask.memory.filter(|&(start, end)| start < end && (start, end) != EVERYTHING)
}

#[derive(Default)]
struct Spaces(HashMap<Backing, u64, BuildHasherDefault<FastHasher<16>>>);

impl Spaces {
    fn full(&self) -> bool {
        self.0.len() >= MOST_SPACES
    }

    fn flat(&mut self, backing: Backing, offset: u64, bytes: u64) -> (u64, u64) {
        let next = self.0.len() as u64 + 2;
        let base = match backing {
            Backing::Place => 1,
            backing => *self.0.entry(backing).or_insert(next),
        } << SPACE;
        (base + offset.min(FAR), base + offset.saturating_add(bytes).min(FAR))
    }
}

fn whose(backing: Backing) -> u64 {
    match backing {
        Backing::Place => 1,
        Backing::Pool(pool) => 2 + 2 * u64::from(pool),
        Backing::Redirect(memory) => memory.wrapping_mul(2).wrapping_add(3),
    }
}

fn spread(
    spaces: &mut Spaces,
    parts: &mut &[(usize, Backing, u64, u64)],
    range: usize,
    (start, end): (u64, u64),
    out: &mut Vec<(u64, u64)>,
    held: &mut Vec<Span>,
) {
    let mut pooled = 0;
    while let Some((&(_, backing, offset, bytes), rest)) = parts.split_first().filter(|(part, _)| part.0 == range) {
        if matches!(backing, Backing::Pool(_) | Backing::Place) {
            pooled += bytes;
        }
        out.push(spaces.flat(backing, offset, bytes));
        held.push((whose(backing), offset, offset.saturating_add(bytes)));
        *parts = rest;
    }
    if pooled < end - start {
        out.push((start.min(FAR), end.min(FAR)));
        held.push((0, start, end));
    }
}

fn blend(into: &mut SmallVec<[Access; 2]>, from: &[Access]) {
    for held in from {
        match into.iter_mut().find(|own| own.node == held.node) {
            Some(own) => (own.units, own.under) = (own.units.with(held.units), own.under.with(held.under)),
            None => into.push(*held),
        }
    }
}

fn furthest(into: &mut [u64], from: &[u64]) {
    into.iter_mut().zip(from).for_each(|(into, from)| *into = (*into).max(*from));
}

#[derive(Clone, Copy)]
struct Reaching {
    id: u32,
    units: Units,
    write: bool,
    whole: bool,
}

#[derive(Clone, Copy, Default)]
struct Aim {
    id: u32,
    units: Units,
    until: u64,
}

#[derive(Default)]
struct Extra {
    spans: SmallVec<[Use; 2]>,
    ranges: SmallVec<[u32; 2]>,
    reads: Units,
    writes: Units,
    constants: Units,
}

impl Extra {
    fn touches(&self) -> impl Iterator<Item = Touch> {
        self.spans.iter().zip(&self.ranges).map(|(span, &range)| Touch { range, units: span.units, write: span.write, whole: span.whole })
    }
}

#[derive(Default)]
struct Met {
    members: Vec<(u32, Units)>,
    known: HashMap<u64, (std::ops::Range<usize>, u32), BuildHasherDefault<FastHasher<16>>>,
}

#[derive(Default)]
struct Written(Vec<(u64, u64)>);

impl Written {
    fn take(&mut self, spans: impl Iterator<Item = (u64, u64)>) {
        self.0.clear();
        self.0.extend(spans);
        self.0.sort_unstable();
        self.0.dedup_by(|next, held| {
            let joins = next.0 <= held.1;
            if joins {
                held.1 = held.1.max(next.1);
            }
            joins
        });
    }

    fn meets(&self, (start, end): (u64, u64)) -> bool {
        self.0.get(self.0.partition_point(|span| span.1 <= start)).is_some_and(|span| span.0 < end)
    }
}

#[derive(Default)]
pub(super) struct Frame {
    pub(super) nodes: Vec<Node>,
    facts: Vec<Fact>,
    pub(super) joined: Vec<Pass>,
    waiting: fuse::Waiting,
    batches: Vec<Batch>,
    pub(super) runs: Vec<u32>,
    opens: Vec<(u32, u32)>,
    line: Line,
    cells: Cells,
    pieces: Vec<Piece>,
    free: Vec<u32>,
    areas: Areas,
    everywhere: Anywhere,
    met: Met,
    pub(super) dense: Dense,
    closure: Closure,
    aim: Aim,
    extra: HashMap<u32, Extra>,
    ranges: Vec<(u64, u64)>,
    known: Vec<Range>,
    laid: Vec<(u64, u64)>,
    held: Vec<Span>,
    spots: Vec<Part>,
    parts: Vec<(usize, Backing, u64, u64)>,
    lost: Vec<usize>,
    written: Written,
    strays: bool,
    sorted: Sorted,
    blind: bool,
    titles: um::Names,
    spaces: Spaces,
}

impl Frame {
    pub(super) fn node(&self, id: u32) -> &Node {
        &self.nodes[id as usize]
    }

    pub(super) fn mapped(&self) -> u64 {
        self.titles.seq()
    }

    fn real(&self, mut id: u32) -> u32 {
        while self.facts[id as usize].merged
            && let What::Merged(to) = self.nodes[id as usize].what
        {
            id = to;
        }
        id
    }

    fn pass<'a>(&'a self, given: &'a Recorded, node: &Node) -> Option<&'a Pass> {
        match node.what {
            What::Pass(step) => given.step(step),
            What::Joined(at) => self.joined.get(at as usize),
            _ => None,
        }
    }

    pub(super) fn guessed(&self, turn: &Turn) -> bool {
        !self.extra.is_empty() && turn.steps.iter().flatten().any(|steps| steps.clone().any(|step| self.extra.contains_key(&step)))
    }

    pub(super) fn played<'a>(&'a self, given: &'a Recorded, turn: &Turn) -> impl Iterator<Item = &'a Pass> {
        let steps = turn.steps.iter().flatten().cloned().flatten().filter_map(|step| given.step(step));
        let made = turn.steps.is_none().then(|| self.passes(given, self.node(turn.node)));
        steps.chain(made.into_iter().flatten())
    }

    fn passes<'a>(&'a self, given: &'a Recorded, node: &Node) -> impl Iterator<Item = &'a Pass> {
        let batch = match node.what {
            What::Batch(at) => self.batches.get(at as usize),
            _ => None,
        };
        let held = batch.into_iter().flat_map(|batch| {
            batch.parts.iter().filter_map(|part| match *part {
                Member::Step(step) => given.step(step),
                Member::Joined(at) => self.joined.get(at as usize),
            })
        });
        self.pass(given, node).into_iter().chain(held)
    }

    fn push(&mut self, mut node: Node) -> u32 {
        let id = self.nodes.len() as u32;
        node.turn = node.turn.min(id);
        self.facts.push(Fact::of(&node));
        self.nodes.push(node);
        self.closure.open(id);
        id
    }

    fn begin(&mut self) {
        self.nodes.clear();
        self.facts.clear();
        self.joined.clear();
        self.waiting = fuse::Waiting::Nothing;
        self.batches.clear();
        self.runs.clear();
        self.opens.clear();
        self.extra.clear();
        self.pieces.clear();
        self.free.clear();
        self.areas.reset();
        self.everywhere.reset();
        self.met.members.clear();
        self.met.known.clear();
        self.line.reset();
        self.aim = Aim { id: NONE, ..Aim::default() };
        let past = self.push(Node::new(What::Past, self.line.at));
        self.line.at += 1;
        self.line.all.push(past);
        self.line.writers.push(past);
        self.line.loose.iter_mut().flatten().for_each(|loose| loose.push(past));
        let own = self.access(past, Units::ALL);
        self.everywhere.wrote.push(own);
        self.everywhere.ran.push(own);
    }

    pub(super) fn gather_memory(&mut self, given: &Recorded, look: Option<&Look>) {
        self.begin();
        self.collect(given, look);
    }

    pub(super) fn build(&mut self, card: &Plan, given: &Recorded) {
        self.list(given);
        self.kill();
        self.join(card, given);
    }

    pub(super) fn steady(&self) -> bool {
        self.joined.is_empty() && self.waiting != fuse::Waiting::Frames
    }

    pub(super) fn waits_for_a_shader(&self) -> bool {
        self.waiting == fuse::Waiting::Shader
    }

    pub(super) fn steps(&self, node: &Node) -> Option<Steps> {
        let mut out = Steps::new();
        match node.what {
            What::Pass(step) => out.push(step..step + 1),
            What::Batch(at) => {
                for part in &self.batches.get(at as usize)?.parts {
                    let Member::Step(step) = *part else { return None };
                    match out.last_mut() {
                        Some(run) if run.end == step => run.end += 1,
                        _ => out.push(step..step + 1),
                    }
                }
            }
            What::Joined(_) => return None,
            What::Past | What::Meet | What::Merged(_) => {}
        }
        Some(out)
    }

    fn soft(&self, extra: &Extra) -> bool {
        let named = extra.reads.with(extra.writes).with(extra.constants).is_empty();
        named && extra.touches().all(|held| {
            let Range { quiet, lost, .. } = self.known[held.range as usize];
            quiet && !lost && !held.write
        })
    }

    pub(super) fn shape(&self, given: &Recorded) -> Option<Shape> {
        if self.blind {
            return None;
        }
        let mut out = Vec::with_capacity(given.named.len() * 4 + given.asks.len() * 3 + given.acts.len() * 3);
        let units = |a: Units, b: Units, c: Units| u64::from(a.0) | u64::from(b.0) << 16 | u64::from(c.0) << 32;
        let place = |out: &mut Vec<u64>, range: u32| {
            if range == NONE {
                return out.push(u64::MAX);
            }
            let held = &self.known[range as usize];
            let spots = &self.spots[held.first as usize..held.end as usize];
            out.push(u64::from(held.quiet) | u64::from(held.lost) << 1 | (spots.len() as u64) << 2);
            if !held.quiet && !held.lost {
                out.extend(spots.iter().map(|&(start, end)| u64::from(start) << 32 | u64::from(end)));
            }
        };
        for act in &given.acts {
            match act {
                Act::Asks(asks) => {
                    out.push(asks.len() as u64);
                    for Asked { ask, range, again } in &given.asks[asks.clone()] {
                        let memory = match ask.memory {
                            None => 0,
                            Some(EVERYTHING) => 1,
                            Some(STRUCTURES) => 2,
                            Some(_) => 3,
                        };
                        out.push(units(ask.from, ask.to, Units::NONE) | u64::from(ask.stale.0) << 32 | memory << 60 | u64::from(*again) << 63);
                        place(&mut out, *range);
                    }
                }
                Act::Run(run) => {
                    out.push(1 << 63 | (run.kind as u64) << 56 | u64::from(run.kept) << 55 | (run.steps.len() as u64) << 32 | run.steps.start as u64);
                    out.push(units(run.units, run.made, run.unknown));
                    out.push(run.program.unwrap_or(0));
                    out.push(units(run.reads, run.constants, Units::NONE) | (run.named.len() as u64) << 32);
                    for held in &given.named[run.named.clone()] {
                        out.push(units(held.units, Units::NONE, Units::NONE) | u64::from(held.write) << 16 | u64::from(held.whole) << 17);
                        place(&mut out, held.range);
                    }
                }
            }
        }
        let mut extras: SmallVec<[(&u32, &Extra); 16]> = self.extra.iter().filter(|(_, extra)| !self.soft(extra)).collect();
        let soft = extras.len() < self.extra.len();
        extras.sort_unstable_by_key(|(step, _)| **step);
        for (&step, extra) in extras {
            out.push(1 << 62 | u64::from(step) << 32 | extra.spans.len() as u64);
            out.push(units(extra.reads, extra.writes, extra.constants));
            for held in extra.touches() {
                out.push(units(held.units, Units::NONE, Units::NONE) | u64::from(held.write) << 16 | u64::from(held.whole) << 17);
                place(&mut out, held.range);
            }
        }
        Some(Shape { words: out, soft })
    }

    pub(super) fn ends(&self, run: u32) -> (u32, u32) {
        let (mut first, mut last) = (run, run);
        let into = |id: u32| match self.nodes[id as usize].what {
            What::Merged(to) if self.facts[id as usize].merged => Some(to),
            _ => None,
        };
        while let Some(to) = into(first) {
            first = self.opens.iter().find(|held| held.0 == to).map_or(to, |held| held.1);
        }
        while let Some(to) = into(last) {
            last = to;
        }
        (first, last)
    }

    pub(super) fn reached(&self, given: &Recorded, plan: &std::sync::Arc<Planned>) -> Reached {
        let mut out = Reached::new(plan, self.titles.renamed(), self.known.len());
        if self.blind {
            out.anything();
            return out;
        }
        let runs: SmallVec<[&Run; 64]> = given.acts.iter().filter_map(|act| if let Act::Run(run) = act { Some(run) } else { None }).collect();
        for &at in &plan.order {
            let run = runs[at as usize];
            let turns = plan.runs[at as usize];
            let mut by = Touched { turns, reads: run.reads.with(run.constants), writes: run.unknown, wall: run.kind == Kind::Wall };
            let mut added = SmallVec::<[Touch; 4]>::new();
            if !self.extra.is_empty() {
                for extra in run.steps.clone().filter_map(|step| self.extra.get(&(step as u32))) {
                    by.reads = by.reads.with(extra.reads).with(extra.constants);
                    by.writes = by.writes.with(extra.writes);
                    added.extend(extra.touches());
                }
            }
            let named = given.named[run.named.clone()].iter().chain(&added);
            if self.strays {
                for held in named.clone().filter(|held| self.known[held.range as usize].lost) {
                    let blurred = if held.write { &mut by.writes } else { &mut by.reads };
                    *blurred = blurred.with(held.units);
                }
            }
            if marks(run.kind, by.writes, run.made) {
                named.for_each(|held| out.marked(self.spans(held.range)));
                continue;
            }
            out.pass(&by, !run.made.with(by.writes).is_empty() || added.iter().any(|held| held.write));
            for held in named.filter(|held| !self.known[held.range as usize].lost) {
                out.touch(&by, held.range, self.ranges[held.range as usize], held.units, held.write);
            }
        }
        out.settle(|range| self.spans(range));
        out
    }

    fn spans(&self, range: u32) -> &[Span] {
        let held = &self.known[range as usize];
        &self.held[held.first as usize..held.end as usize]
    }

    fn collect(&mut self, given: &Recorded, look: Option<&Look>) {
        if !given.rows.is_empty() || !given.words.is_empty() {
            self.written.take(given.wrote.iter().map(|&at| given.ranges[at as usize]));
            self.retable(given, look);
            self.recheck(given, look);
        }
        self.ranges.clear();
        self.ranges.extend_from_slice(&given.ranges);
        for extra in self.extra.values_mut() {
            let from = self.ranges.len() as u32;
            self.ranges.extend(extra.spans.iter().map(|span| (span.start, span.end)));
            extra.ranges = (from..self.ranges.len() as u32).collect();
        }
        self.parts.clear();
        self.known.clear();
        self.laid.clear();
        self.held.clear();
        let full = self.spaces.full();
        if full {
            self.spaces = Spaces::default();
        }
        self.blind = um::keeps_views() && !self.titles.of(&self.ranges, &mut self.parts, &mut self.lost, PARTS) || full;
        if self.blind {
            self.parts.clear();
            sends::note(Note::Original);
        }
        let mut parts = &self.parts[..];
        for (at, &range) in self.ranges.iter().enumerate() {
            let first = self.laid.len() as u32;
            spread(&mut self.spaces, &mut parts, at, range, &mut self.laid, &mut self.held);
            self.known.push(Range { first, end: self.laid.len() as u32, quiet: true, lost: false });
        }
        let changed = self.extra.values().flat_map(|extra| extra.spans.iter().zip(&extra.ranges)).filter(|(span, _)| span.write).map(|(_, &range)| range);
        let wrote = given.wrote.iter().copied().chain(changed).flat_map(|range| {
            let Range { first, end, .. } = self.known[range as usize];
            self.laid[first as usize..end as usize].iter().copied()
        });
        self.written.take(wrote);
        for held in &mut self.known {
            held.quiet = !self.laid[held.first as usize..held.end as usize].iter().any(|&span| self.written.meets(span));
        }
        self.spots.clear();
        self.spots.resize(self.laid.len(), (0, 0));
        let loud = self.known.iter().filter(|held| !held.quiet).flat_map(|held| held.first as usize..held.end as usize);
        self.cells.lay(loud.map(|at| (at, self.laid[at])), &mut self.spots);
        self.strays = !self.lost.is_empty();
        for at in self.lost.drain(..) {
            self.known[at].lost = true;
            sends::note(Note::Original);
        }
    }

    fn retable(&mut self, given: &Recorded, look: Option<&Look>) {
        let mut taken = Taken(look.map(|look| &look.rows[..]));
        for (step, pass) in given.uses() {
            for table in &pass.uses.tables {
                let now = taken.next(&table.words);
                let aliased = self.written.meets(table.span());
                if !aliased && *now == *table.words {
                    continue;
                }
                for (slot, now) in table.slots().zip(now) {
                    self.reslot(step, pass.units, &slot, now);
                }
            }
            for slot in &pass.uses.slots {
                let [now] = taken.next(std::slice::from_ref(&slot.words)) else { continue };
                self.reslot(step, pass.units, slot, now);
            }
        }
    }

    fn reslot(&mut self, step: u32, units: Units, held: &Slot, now: &[u8; 32]) {
        let same = *now == held.words;
        let aliased = self.written.meets((held.at, held.at + 32));
        if same && !aliased {
            return;
        }
        let words = Some(*now).filter(|words| *words != [0xff; 32]);
        let access = words.filter(|_| !same).and_then(|words| bound::memory_of(&words));
        let extra = self.extra.entry(step).or_default();
        if aliased || access.is_none() {
            let blurred = if held.write { &mut extra.writes } else { &mut extra.reads };
            *blurred = blurred.with(units);
            sends::note(if aliased { Note::Aliased } else { Note::Changed });
        }
        if let Some(access) = access {
            sends::note(Note::Changed);
            extra.spans.extend(access.span.filter(|&(_, bytes)| bytes != 0).map(|(start, bytes)| Use {
                start,
                end: start.saturating_add(bytes),
                units,
                write: held.write,
                whole: false,
            }));
        }
    }

    fn recheck(&mut self, given: &Recorded, look: Option<&Look>) {
        let told = given.words.iter().zip(0u32..);
        let now = |word: u32| look.map(|look| look.words[word as usize]);
        let mut changed: Vec<u32> = told.clone().filter(|((_, was), word)| now(*word).is_some_and(|now| now != Some(*was))).map(|(_, word)| word).collect();
        if !self.written.0.is_empty() {
            changed.extend(told.filter(|((at, _), _)| self.written.meets((*at, at + 4))).map(|(_, word)| word));
        }
        if changed.is_empty() {
            return;
        }
        changed.sort_unstable();
        changed.dedup();
        for &(_, step) in given.by.iter().filter(|(word, _)| changed.binary_search(word).is_ok()) {
            let Some(pass) = given.step(step) else { continue };
            let extra = self.extra.entry(step).or_default();
            let units = Units(pass.units.0 & SHADING.0);
            (extra.reads, extra.constants) = (extra.reads.with(units), extra.constants.with(units));
            if pass.uses.spans.iter().any(|span| span.write) {
                extra.writes = extra.writes.with(units);
            }
            sends::note(Note::Changed);
            late(pass.program);
        }
    }

    fn visit(&mut self, range: usize, mut with: impl FnMut(&mut Self, Part)) {
        for at in self.known[range].first as usize..self.known[range].end as usize {
            with(self, self.spots[at]);
        }
    }

    fn find(&self, (start, end): Part) -> Option<u32> {
        self.cells.get(start).filter(|&at| self.pieces[at as usize].end == end)
    }

    fn keep(&mut self, piece: Piece) -> u32 {
        let start = piece.start;
        let at = match self.free.pop() {
            Some(at) => {
                self.pieces[at as usize] = piece;
                at
            }
            None => {
                self.pieces.push(piece);
                self.pieces.len() as u32 - 1
            }
        };
        self.cells.put(start, at);
        at
    }

    fn drop_piece(&mut self, start: u32) {
        if let Some(at) = self.cells.take(start) {
            self.pieces[at as usize] = Piece::default();
            self.free.push(at);
        }
    }

    fn tie(&mut self, id: u32, edge: Edge) {
        if edge.node == id {
            return;
        }
        let source = self.facts[edge.node as usize].units;
        if edge.wait {
            if edge.stale == Stale::NONE && self.closure.has(id, edge.node) {
                return;
            }
            if within(self.facts[id as usize].units, after(edge.to)) {
                self.closure.follow(id, edge.node, within(source, before(edge.from)));
            }
        }
        let node = &mut self.nodes[id as usize];
        let Some(held) = node.before.iter_mut().rev().take(16).find(|held| held.node == edge.node) else {
            node.before.push(edge);
            return;
        };
        let bytes = held.bytes.saturating_add(edge.bytes);
        *held = match (held.wait, edge.wait) {
            (true, true) => Edge { from: held.from.with(edge.from), to: held.to.with(edge.to), stale: held.stale.with(edge.stale), bytes, ..edge },
            (true, false) => Edge { bytes, ..*held },
            _ => Edge { bytes, ..edge },
        };
    }

    fn thin(&mut self, id: u32) {
        let mut before = std::mem::take(&mut self.nodes[id as usize].before);
        if before.len() >= 2 {
            before.sort_unstable_by_key(|edge| Reverse(edge.node));
            let mut kept = 0;
            for at in 0..before.len() {
                let edge = before[at];
                let cover = before[..kept].iter_mut().find(|held| {
                    held.wait && self.closure.has(held.node, edge.node) && (!edge.wait || within(edge.to, held.to))
                });
                match cover {
                    Some(held) => (held.stale, held.bytes) = (held.stale.with(edge.stale), held.bytes.saturating_add(edge.bytes)),
                    None => {
                        before[kept] = edge;
                        kept += 1;
                    }
                }
            }
            before.truncate(kept);
        }
        self.nodes[id as usize].before = before;
    }

    fn meeting(&mut self, wait: bool, nodes: impl IntoIterator<Item = (u32, Units)>) -> u32 {
        let from = self.met.members.len();
        self.met.members.extend(nodes);
        let members = from..self.met.members.len();
        let mut hash = FastHasher::<16>::default();
        wait.hash(&mut hash);
        self.met.members[members.clone()].iter().for_each(|&(node, from)| hash.write_u64(u64::from(node) << 16 | u64::from(from.0)));
        let hash = hash.finish();
        if let Some((known, id)) = self.met.known.get(&hash)
            && self.met.members[known.clone()] == self.met.members[members.clone()]
        {
            self.met.members.truncate(from);
            return *id;
        }
        let id = self.push(Node::new(What::Meet, self.line.at - 1));
        for member in members.clone() {
            let (node, from) = self.met.members[member];
            self.tie(id, Edge { node, from, to: Units::ALL, stale: Stale::NONE, wait, bytes: 0 });
        }
        self.met.known.insert(hash, (members, id));
        id
    }

    fn outermost<T: Copy>(&self, left: &mut Vec<T>, node: impl Fn(&T) -> u32, join: impl Fn(&mut T, &T)) {
        left.sort_unstable_by_key(|held| Reverse(node(held)));
        let mut kept = 0;
        for at in 0..left.len() {
            let held = left[at];
            if let Some(last) = left[..kept].last_mut().filter(|last| node(last) == node(&held)) {
                join(last, &held);
                continue;
            }
            if !left[..kept].iter().take(NEAREST).any(|other| self.closure.has(node(other), node(&held))) {
                left[kept] = held;
                kept += 1;
            }
        }
        left.truncate(kept);
    }

    fn gather(&mut self, read: bool, part: fn(&Fact) -> Units, pick: impl Fn(&mut Line) -> &mut Pool) -> Option<u32> {
        let mut pool = std::mem::take(pick(&mut self.line));
        if read {
            pool.fresh.iter().for_each(|&id| self.facts[id as usize].seen = true);
        }
        if !pool.fresh.is_empty() {
            pool.fresh.extend(pool.join);
            self.outermost(&mut pool.fresh, |&node| node, |_, _| {});
            pool.join = match pool.fresh.as_slice() {
                &[one] => Some(one),
                left => {
                    let members = left.iter().map(|&id| (id, if pool.join == Some(id) { Units::ALL } else { part(&self.facts[id as usize]) })).collect::<SmallVec<[_; 16]>>();
                    Some(self.meeting(true, members))
                }
            };
        }
        pool.fresh.clear();
        let join = pool.join;
        *pick(&mut self.line) = pool;
        join
    }

    fn ordered(&self, to: Units, node: &Fact, from: Units) -> bool {
        node.at < self.line.until(to, from)
    }

    fn staled(&self, to: Units, node: &Fact) -> Stale {
        each(to).flat_map(|to| (0..KINDS).filter(move |&kind| node.at < self.line.clean[to][kind])).fold(Stale::NONE, |all, kind| all.with(Stale(1 << kind)))
    }

    fn link(&mut self, held: Access, by: Reaching, wrote: bool, bytes: u64) -> bool {
        let node = &self.facts[held.node as usize];
        let ordered = self.ordered(by.units, node, held.units);
        let stale = if ordered && wrote { self.staled(by.units, node) } else { Stale::NONE };
        let (id, from, to, known) = node.tied;
        if ordered && id == by.id && within(held.units, from) && within(by.units, to) && stale.0 & !known.0 == 0 {
            return true;
        }
        if !ordered && !(held.units.meets(RASTER) && by.units.meets(RASTER)) {
            return false;
        }
        self.tie(by.id, Edge { node: held.node, from: held.units, to: by.units, stale, wait: ordered, bytes });
        self.read_mark(held.node, by.id);
        if ordered {
            self.facts[held.node as usize].tied =
                if id == by.id { (id, from.with(held.units), to.with(by.units), known.with(stale)) } else { (by.id, held.units, by.units, stale) };
        }
        ordered
    }

    fn read_mark(&mut self, mark: u32, by: u32) {
        if self.nodes[mark as usize].marks && !self.nodes[by as usize].marks {
            self.nodes[mark as usize].mark_read = true;
        }
    }

    fn access(&self, node: u32, units: Units) -> Access {
        Access { node, units, seen: false, at: self.facts[node as usize].at, over: NONE, under: Units::NONE }
    }

    fn aim(&mut self, by: Reaching) {
        if self.aim.id == by.id && self.aim.units == by.units {
            return;
        }
        self.aim = Aim { id: by.id, units: by.units, until: self.line.until(by.units, Units::ALL) };
    }

    fn beyond(&self, held: &Access, by: Reaching) -> bool {
        held.at >= self.aim.until && !(held.units.meets(RASTER) && by.units.meets(RASTER))
    }

    fn split(&mut self, at: u32) {
        let Some(index) = self.cells.before(at) else { return };
        let held = &mut self.pieces[index as usize];
        if held.end <= at {
            return;
        }
        let right = Piece { start: at, ..held.clone() };
        held.end = at;
        for write in right.writes.iter().filter(|write| write.over == NONE) {
            self.facts[write.node as usize].current += 1;
        }
        self.keep(right);
    }

    fn passed(&self, held: &Access, by: Reaching) -> bool {
        held.over != NONE && held.over != by.id && self.facts[held.over as usize].at < self.line.until(by.units, held.under)
    }

    fn overtake(&mut self, held: &mut Access, by: Reaching, wrote: bool, bytes: u64) -> bool {
        if self.passed(held, by) {
            return false;
        }
        if self.beyond(held, by) || !self.link(*held, by, wrote, bytes) {
            return true;
        }
        if held.over == by.id {
            held.under = held.under.with(by.units);
        } else if held.over == NONE {
            (held.over, held.under) = (by.id, by.units);
            if wrote {
                let fact = &mut self.facts[held.node as usize];
                fact.current = fact.current.saturating_sub(1);
                fact.seen |= !by.whole;
            }
        }
        true
    }

    fn meet(&mut self, by: Reaching, piece: u32) -> bool {
        let at = piece as usize;
        let Piece { start, end, ref mut writes, .. } = self.pieces[at];
        let mut writes = std::mem::take(writes);
        let bytes = self.cells.bytes(start, end);
        let mut mine = false;
        if by.write {
            let mut reads = std::mem::take(&mut self.pieces[at].reads);
            let mut units = by.units;
            reads.retain(|held| {
                if held.node == by.id {
                    units = units.with(held.units);
                    return false;
                }
                self.overtake(held, by, false, bytes)
            });
            writes.retain(|held| {
                if held.node == by.id {
                    held.units = held.units.with(units);
                    mine = true;
                    return true;
                }
                self.overtake(held, by, true, bytes)
            });
            if !mine {
                writes.push(self.access(by.id, units));
                self.facts[by.id as usize].current += 1;
            }
            let alone = writes.iter().all(|held| held.node == by.id || held.over == by.id) && reads.iter().all(|held| held.over == by.id);
            let piece = &mut self.pieces[at];
            (piece.made, piece.writes, piece.reads) = (true, writes, reads);
            return alone;
        }
        for held in &mut writes {
            if held.node == by.id {
                mine = true;
                continue;
            }
            if self.passed(held, by) {
                continue;
            }
            if !std::mem::replace(&mut held.seen, true) {
                self.facts[held.node as usize].seen = true;
            }
            if !self.beyond(held, by) {
                self.link(*held, by, true, bytes);
            }
        }
        self.pieces[at].writes = writes;
        if !mine {
            self.read(at, by.id, by.units, bytes);
        }
        false
    }

    fn read(&mut self, piece: usize, id: u32, units: Units, bytes: u64) {
        let reads = &mut self.pieces[piece].reads;
        if let Some(last) = reads.last_mut() {
            if last.node == id {
                last.units = last.units.with(units);
                return;
            }
            let kin = (last.node, bytes);
            let node = &mut self.nodes[id as usize];
            if bytes >= LEAST_KIN && node.kin.len() < MOST_KIN {
                node.kin.push(kin);
            }
        }
        let own = self.access(id, units);
        self.pieces[piece].reads.push(own);
    }

    fn pieces(&mut self, start: u32, end: u32) -> (SmallVec<[u32; 16]>, SmallVec<[Part; 4]>) {
        self.split(start);
        self.split(end);
        let mut held = SmallVec::new();
        let mut gaps = SmallVec::new();
        let mut at = start;
        while let Some((from, piece)) = self.cells.next(at, end) {
            if at < from {
                gaps.push((at, from));
            }
            held.push(piece);
            at = self.pieces[piece as usize].end;
        }
        if at < end {
            gaps.push((at, end));
        }
        (held, gaps)
    }

    fn behind(&mut self, area: usize, of: Of, by: Reaching) {
        let log = std::mem::take(self.areas.all[area].log(of));
        *self.areas.all[area].log(of) = self.through(log, by, matches!(of, Of::Writes | Of::Wrote));
    }

    fn through(&mut self, mut log: Log, by: Reaching, wrote: bool) -> Log {
        if log.held().is_empty() {
            return log;
        }
        let at = log.view(by.units, 0);
        let (mut found, mut slack) = self.sort(&mut log, at, by.id, wrote);
        if !(wrote && by.write && by.units.meets(RASTER)) {
            slack.clear();
        }
        slack.retain(|held| held.units.meets(RASTER));
        found.iter().for_each(|held| self.read_mark(held.node, by.id));
        let view = &mut log.views[at];
        if !found.is_empty() {
            found.extend(view.join);
            self.outermost(&mut found, |held| held.node, |held, other| held.units = held.units.with(other.units));
            let join = match found.as_slice() {
                &[one] => (one.node, one.units),
                left => (self.meeting(true, left.iter().map(|held| (held.node, held.units))), Units::ALL),
            };
            view.join = Some(self.access(join.0, join.1));
        }
        view.loose = match (view.loose, slack.as_slice()) {
            (loose, []) => loose,
            (None, &[one]) => Some(one.node),
            (loose, _) => Some(self.meeting(false, loose.into_iter().chain(slack.iter().map(|held| held.node)).map(|node| (node, Units::ALL)))),
        };
        self.sorted = (found, slack);
        let view = &log.views[at];
        if let Some(Access { node, units, .. }) = view.join {
            let mut stale = Stale::NONE;
            if wrote {
                let (held, oldest) = (&self.line, view.oldest);
                let kinds = each(by.units).flat_map(|to| (0..KINDS).filter(move |&kind| oldest < held.clean[to][kind]));
                stale = kinds.fold(stale, |all, kind| all.with(Stale(1 << kind)));
            }
            self.tie(by.id, Edge { node, from: units, to: by.units, stale, wait: true, bytes: 0 });
        }
        if let Some(node) = view.loose {
            self.tie(by.id, Edge { node, from: Units::ALL, to: by.units, stale: Stale::NONE, wait: false, bytes: 0 });
        }
        log
    }

    fn anywhere(&mut self, by: Reaching, unknown: Units, marks: bool) {
        let own = self.access(by.id, by.units);
        let mut held = std::mem::take(&mut self.everywhere);
        held.wrote = self.through(held.wrote, by, true);
        if !unknown.is_empty() {
            let by = Reaching { units: unknown, write: true, ..by };
            held.ran = self.through(held.ran, by, true);
            held.wrote.push(Access { units: unknown, ..own });
        }
        if !marks {
            held.ran.push(own);
        }
        self.everywhere = held;
    }

    fn sort(&mut self, log: &mut Log, at: usize, own: u32, wrote: bool) -> Sorted {
        let (mut found, mut slack) = std::mem::take(&mut self.sorted);
        found.clear();
        slack.clear();
        let end = log.end();
        let next = std::mem::replace(&mut log.views[at].next, end);
        let mut view = std::mem::replace(&mut log.views[at], View::blank());
        for held in log.since(next) {
            if wrote && held.node != own {
                let fact = &mut self.facts[held.node as usize];
                fact.seen |= fact.current > 0;
            }
            let known = view.late.iter().position(|late| late.units == held.units);
            let late = known.unwrap_or_else(|| {
                view.late.push(Late { units: held.units, held: VecDeque::new(), known: 0 });
                view.late.len() - 1
            });
            view.late[late].held.push_back((held.node, held.at));
        }
        let turned = std::mem::replace(&mut view.turns, self.line.turns) != self.line.turns;
        for late in &mut view.late {
            if late.held.is_empty() || !turned && late.known == late.held.len() {
                continue;
            }
            let until = self.line.until(view.units, late.units);
            while let Some(&(node, place)) = late.held.front().filter(|&&(node, place)| node != own && place < until) {
                late.held.pop_front();
                late.known = late.known.saturating_sub(1);
                view.oldest = view.oldest.min(place);
                found.push(self.access(node, late.units));
            }
            while let Some(&(node, _)) = late.held.get(late.known).filter(|&&(node, _)| node != own) {
                late.known += 1;
                slack.push(self.access(node, late.units));
            }
        }
        log.views[at] = view;
        (found, slack)
    }

    fn area(&mut self, start: u32, end: u32) -> Option<usize> {
        if let Some(area) = self.areas.exact(start, end) {
            return Some(area);
        }
        if !self.cells.crowded(start, end) {
            return None;
        }
        let area = self.areas.add(start, end);
        self.recall(area, Of::Writes, Of::Wrote, |held| &held.writes);
        Some(area)
    }

    fn over(&self, start: u32, end: u32) -> impl Iterator<Item = &Piece> {
        let mut next = self.cells.before(start).filter(|&at| self.pieces[at as usize].end > start).or_else(|| self.cells.next(start, end).map(|(_, at)| at));
        std::iter::from_fn(move || {
            let held = &self.pieces[next? as usize];
            next = self.cells.next(held.end, end).map(|(_, at)| at);
            Some(held)
        })
    }

    fn recall(&mut self, area: usize, into: Of, wide: Of, part: for<'a> fn(&'a Piece) -> &'a [Access]) {
        let &Area { start, end, .. } = &self.areas.all[area];
        let mut all: Vec<Access> = self.over(start, end).flat_map(part).copied().collect();
        for at in self.areas.meeting(start, end).into_iter().filter(|&at| at != area) {
            all.extend_from_slice(self.areas.all[at].held(wide));
        }
        all.sort_unstable_by_key(|held| (held.node, held.units.0));
        all.dedup_by(|next, held| {
            let same = next.node == held.node;
            if same {
                held.units = held.units.with(next.units);
            }
            same
        });
        let area = &mut self.areas.all[area];
        area.made |= into == Of::Writes && !all.is_empty();
        all.into_iter().for_each(|held| area.log(into).push(held));
    }

    fn touch(&mut self, by: Reaching, part: Part) {
        let (start, end) = part;
        self.aim(by);
        let own = self.access(by.id, by.units);
        let area = match self.find(part) {
            Some(piece) => {
                self.meet(by, piece);
                None
            }
            None => {
                let area = self.area(start, end);
                if area.is_none() {
                    self.cut(by, start, end);
                }
                area
            }
        };
        match area {
            Some(area) if by.write => {
                if !self.areas.all[area].tracks {
                    self.areas.all[area].tracks = true;
                    self.recall(area, Of::Near, Of::Reads, |held| &held.reads);
                }
                [Of::Writes, Of::Reads, Of::Near].into_iter().for_each(|of| self.behind(area, of, by));
                self.areas.all[area].log(Of::Wrote).push(own);
                self.facts[by.id as usize].current += 1;
            }
            Some(area) => {
                self.behind(area, Of::Writes, by);
                self.areas.all[area].log(Of::Reads).push(own);
            }
            None => {}
        }
        if self.areas.all.is_empty() {
            return;
        }
        for other in self.areas.meeting(start, end) {
            let tracks = self.areas.all[other].tracks;
            if !by.write && !tracks {
                continue;
            }
            if area.is_none() && tracks {
                self.behind(other, Of::Wrote, by);
            }
            if by.write {
                if area.is_none() {
                    self.behind(other, Of::Reads, by);
                }
                self.areas.all[other].made = true;
                self.areas.all[other].log(Of::Writes).push(own);
            } else if area != Some(other) {
                self.areas.all[other].log(Of::Near).push(own);
            }
        }
    }

    fn cut(&mut self, by: Reaching, start: u32, end: u32) {
        let (held, gaps) = self.pieces(start, end);
        let mut alone = by.write;
        for &piece in &held {
            alone &= self.meet(by, piece);
        }
        let own = self.access(by.id, by.units);
        let at = by.id as usize;
        if alone && held.len() + gaps.len() > 1 {
            let mut whole = Piece { start, end, made: true, writes: smallvec![own], reads: SmallVec::new() };
            for &piece in &held {
                let Piece { writes, reads, .. } = &self.pieces[piece as usize];
                blend(&mut whole.writes, writes);
                blend(&mut whole.reads, reads);
            }
            if whole.writes.len() + whole.reads.len() <= MOST_BLENDED {
                for &piece in &held {
                    self.drop_piece(self.pieces[piece as usize].start);
                }
                self.facts[at].current = self.facts[at].current.saturating_sub(held.len() as u32) + 1;
                self.keep(whole);
                return;
            }
        }
        for (start, end) in gaps {
            let (writes, reads) = if by.write { (smallvec![own], SmallVec::new()) } else { (SmallVec::new(), smallvec![own]) };
            self.facts[at].current += u32::from(by.write);
            self.keep(Piece { start, end, made: by.write, writes, reads });
        }
    }

    fn read_by(&mut self, reader: Access, part: Part) {
        let (start, end) = part;
        let whole = self.find(part);
        let area = if whole.is_some() { None } else { self.area(start, end) };
        if !self.areas.all.is_empty() {
            for at in self.areas.meeting(start, end) {
                let other = &mut self.areas.all[at];
                if area == Some(at) {
                    other.log(Of::Reads).push(reader);
                } else if other.tracks {
                    other.log(Of::Near).push(reader);
                }
            }
        }
        if area.is_some() {
            return;
        }
        let (held, gaps) = match whole {
            Some(piece) => (smallvec![piece], SmallVec::new()),
            None => self.pieces(start, end),
        };
        for piece in held {
            let reads = &mut self.pieces[piece as usize].reads;
            match reads.iter_mut().rev().take(4).find(|held| held.node == reader.node) {
                Some(held) => held.units = held.units.with(reader.units),
                None => reads.push(reader),
            }
        }
        for (start, end) in gaps {
            self.keep(Piece { start, end, made: false, writes: SmallVec::new(), reads: smallvec![reader] });
        }
    }

    fn free(&mut self, area: usize, of: Of, freed: [[bool; 2]; 3]) {
        let log = std::mem::take(self.areas.all[area].log(of));
        *self.areas.all[area].log(of) = self.freed(log, freed);
    }

    fn freed(&mut self, mut log: Log, freed: [[bool; 2]; 3]) -> Log {
        if log.held().is_empty() {
            return log;
        }
        for (slot, unit) in SHADERS.into_iter().enumerate() {
            for class in [READS, CONSTANTS].into_iter().filter(|&class| freed[slot][class]) {
                let at = log.view(unit, 1 + class as u8);
                self.sorted = self.sort(&mut log, at, NONE, false);
                let pool = &mut self.line.released[slot][class];
                self.sorted.0.iter().for_each(|held| pool.push(held.node));
            }
        }
        log
    }

    fn release(&mut self, freed: [[bool; 2]; 3], part: Part) {
        let (start, end) = part;
        let mut writes = SmallVec::<[Access; 8]>::new();
        if let Some(piece) = self.find(part) {
            writes.extend_from_slice(&self.pieces[piece as usize].writes);
        } else if let Some(area) = self.area(start, end) {
            self.free(area, Of::Writes, freed);
            return;
        } else {
            for write in self.over(start, end).flat_map(|held| &held.writes) {
                if !writes.iter().rev().take(4).any(|held| held.node == write.node) {
                    writes.push(*write);
                }
            }
        }
        if !self.areas.all.is_empty() {
            for area in self.areas.meeting(start, end) {
                if self.areas.all[area].tracks {
                    self.free(area, Of::Wrote, freed);
                }
            }
        }
        for write in writes {
            for (slot, unit) in SHADERS.into_iter().enumerate().filter(|(slot, _)| freed[*slot].contains(&true)) {
                if !self.ordered(unit, &self.facts[write.node as usize], write.units) {
                    continue;
                }
                for class in [READS, CONSTANTS].into_iter().filter(|&class| freed[slot][class]) {
                    self.line.released[slot][class].push(write.node);
                }
            }
        }
    }

    fn order(&mut self, ask: &Ask) {
        let (from, to) = (before(ask.from), after(ask.to));
        let held = &mut self.line;
        held.turns += 1;
        let at = held.at;
        let mut joined = [0; UNITS];
        for from in each(from) {
            furthest(&mut joined, &held.own[from]);
        }
        for from in each(from) {
            joined[from] = at;
        }
        for to in each(to) {
            furthest(&mut held.own[to], &joined);
            for kind in (0..KINDS).filter(|kind| ask.stale.0 >> kind & 1 != 0) {
                held.clean[to][kind] = at;
            }
        }
    }

    fn asks(&mut self, asked: &[Asked]) {
        let (mut wide, mut named, mut fenced, mut read) = ([[false; 2]; 3], [[false; 2]; 3], [false; 3], [false; 3]);
        let mut ranges = SmallVec::<[(usize, [[bool; 2]; 3], Units); 8]>::new();
        for Asked { ask, range, again } in asked {
            if !again {
                self.order(ask);
            }
            let to = after(ask.to);
            let whole = ask.stale == Stale::NONE || ask.stale.0 & Stale::TEXTURE.0 != 0;
            let freed = SHADERS.map(|unit| {
                let reads = whole || unit == Units::COMPUTE && ask.stale.0 & Stale::DATA.0 != 0;
                [to.meets(unit) && reads, to.meets(unit) && ask.stale.0 & Stale::CONSTANT.0 != 0]
            });
            let range = (*range != NONE).then_some(*range as usize);
            let into = match range {
                Some(range) if !self.known[range].lost => {
                    if !self.known[range].quiet {
                        let freed = if ask.memory == Some(STRUCTURES) { [[false; 2]; 3] } else { freed };
                        ranges.push((range, freed, ask.from));
                        read.iter_mut().zip(SHADERS).for_each(|(read, unit)| *read |= ask.from.meets(unit));
                    }
                    &mut named
                }
                None if ask.memory.is_some_and(|memory| memory != EVERYTHING) => continue,
                _ => {
                    fenced.iter_mut().zip(SHADERS).for_each(|(fenced, unit)| *fenced |= ask.memory.is_some() && ask.from.meets(unit));
                    &mut wide
                }
            };
            into.as_flattened_mut().iter_mut().zip(freed.as_flattened()).for_each(|(into, freed)| *into |= freed);
        }
        if named.as_flattened().contains(&true) && !self.everywhere.wrote.held().is_empty() {
            let wrote = std::mem::take(&mut self.everywhere.wrote);
            self.everywhere.wrote = self.freed(wrote, named);
        }
        let mut readers = [None; 3];
        for (slot, unit) in SHADERS.into_iter().enumerate().filter(|&(slot, _)| read[slot]) {
            let node = self.gather(false, |node| node.units, |line| &mut line.readers[slot]);
            readers[slot] = node.map(|node| self.access(node, unit));
        }
        for (range, freed, from) in ranges {
            if freed.as_flattened().contains(&true) {
                self.visit(range, |frame, part| frame.release(freed, part));
            }
            for (reader, _) in readers.iter().zip(SHADERS).filter(|(_, unit)| from.meets(*unit)) {
                if let Some(reader) = *reader {
                    self.visit(range, |frame, part| frame.read_by(reader, part));
                }
            }
        }
        for (slot, unit) in SHADERS.into_iter().enumerate() {
            for class in [READS, CONSTANTS].into_iter().filter(|&class| wide[slot][class]) {
                let mut loose = std::mem::take(&mut self.line.loose[slot][class]);
                let mut found = SmallVec::<[u32; 16]>::new();
                loose.retain(|&id| {
                    let node = &self.facts[id as usize];
                    let ordered = self.ordered(unit, node, node.made);
                    if ordered {
                        found.push(id);
                    }
                    !ordered
                });
                self.line.loose[slot][class] = loose;
                found.into_iter().for_each(|id| self.line.released[slot][class].push(id));
            }
            if fenced[slot] {
                let held = &mut self.line;
                for node in held.readers[slot].join.into_iter().chain(held.readers[slot].fresh.iter().copied()) {
                    held.fenced.push(node);
                }
                held.readers[slot].reset(None);
            }
        }
    }

    fn wall(&mut self, id: u32) {
        for &id in &self.line.writers.fresh {
            let fact = &mut self.facts[id as usize];
            fact.seen |= fact.current > 0;
        }
        let held = &mut self.line;
        held.turns += 1;
        (held.own, held.clean) = ([[held.at; UNITS]; UNITS], [[held.at; KINDS]; UNITS]);
        held.wall = Some(id);
        held.released.iter_mut().flatten().chain(&mut held.readers).for_each(|pool| pool.reset(None));
        held.loose.iter_mut().flatten().for_each(Vec::clear);
        held.fenced.reset(None);
        held.writers.reset(Some(id));
    }

    fn list(&mut self, given: &Recorded) {
        let strict = self.blind;
        for act in &given.acts {
            let run = match act {
                Act::Asks(asks) => {
                    self.asks(&given.asks[asks.clone()]);
                    continue;
                }
                Act::Run(run) => run,
            };
            let named = &given.named[run.named.clone()];
            let alone = run.steps.len() == 1;
            let mut changed = false;
            let Run { kind, mut unknown, mut reads, mut constants, mut units, mut made, mut bytes, .. } = *run;
            let mut added = SmallVec::<[Touch; 4]>::new();
            if !self.extra.is_empty() {
                for step in run.steps.clone() {
                    let Some(extra) = self.extra.get(&(step as u32)) else { continue };
                    changed = true;
                    unknown = unknown.with(extra.writes);
                    reads = reads.with(extra.reads);
                    constants = constants.with(extra.constants);
                    bytes = extra.spans.iter().fold(bytes, |all, span| all.saturating_add(span.end - span.start));
                    for held in extra.touches() {
                        units = units.with(held.units);
                        if held.write {
                            made = made.with(held.units);
                        }
                        added.push(held);
                    }
                }
            }
            if self.strays {
                for held in named.iter().chain(&added).filter(|held| self.known[held.range as usize].lost) {
                    let blurred = if held.write { &mut unknown } else { &mut reads };
                    *blurred = blurred.with(held.units);
                }
            }
            let wall = strict || kind == Kind::Wall && !unknown.is_empty();
            made = made.with(unknown);
            reads = reads.with(unknown);
            units = units.with(reads).with(constants);
            let mut links = SmallVec::<[Edge; 8]>::new();
            let last = wall || kind == Kind::Wall;
            let link = |node, to, stale| Edge { node, from: Units::ALL, to, stale, wait: true, bytes: 0 };
            if last && let Some(node) = self.gather(false, |node| node.units, |line| &mut line.all) {
                links.push(link(node, units, if wall { EVERY } else { Stale::NONE }));
            }
            links.extend(self.line.wall.map(|node| link(node, units, EVERY)));
            if !made.is_empty()
                && let Some(node) = self.gather(false, |node| node.units, |line| &mut line.fenced)
            {
                links.push(link(node, made, Stale::NONE));
            }
            for (class, units, stale) in [(READS, reads, SEEN), (CONSTANTS, constants, Stale::CONSTANT)] {
                for (slot, to) in shading(units) {
                    if let Some(node) = self.gather(true, |node| node.made, |line| &mut line.released[slot][class]) {
                        links.push(link(node, to, stale));
                    }
                }
            }
            let Cost { ns, load } = run.cost;
            let what = match alone {
                true => What::Pass(run.steps.start as u32),
                false => {
                    let parts = run.steps.clone().map(|at| Member::Step(at as u32)).collect();
                    self.batches.push(Batch { rough: changed || strict, parts });
                    What::Batch(self.batches.len() as u32 - 1)
                }
            };
            let id = self.push(Node {
                kind,
                units,
                made,
                ns,
                load,
                bytes,
                fleeting: alone && !run.kept && !wall && unknown.is_empty() && !made.is_empty() && matches!(kind, Kind::Draws | Kind::Compute | Kind::Copy | Kind::Clear),
                rough: changed || strict || !alone,
                program: run.program,
                place: run.place,
                marks: marks(kind, unknown, made) && !units.meets(Units::COPY),
                ..Node::new(what, self.line.at)
            });
            self.runs.push(id);
            links.into_iter().for_each(|edge| self.tie(id, edge));
            self.anywhere(Reaching { id, units, write: false, whole: false }, unknown, marks(kind, unknown, made));
            for write in [false, true] {
                for held in named.iter().chain(&added).filter(|held| held.write == write) {
                    let Range { quiet, lost, .. } = self.known[held.range as usize];
                    if !quiet && !lost {
                        let by = Reaching { id, units: held.units, write, whole: held.whole };
                        self.visit(held.range as usize, |frame, part| frame.touch(by, part));
                    }
                }
            }
            self.thin(id);
            let held = &mut self.line;
            held.at += 1;
            if last {
                held.all = Pool::only(id);
            } else {
                held.all.push(id);
            }
            for (slot, _) in shading(reads.with(constants)) {
                held.readers[slot].push(id);
            }
            if !made.is_empty() && !marks(kind, unknown, made) {
                held.writers.push(id);
                held.loose.iter_mut().flatten().for_each(|loose| loose.push(id));
            }
            if wall {
                self.wall(id);
            }
        }
    }

    fn kill(&mut self) {
        for (node, fact) in self.nodes.iter_mut().zip(&self.facts) {
            if node.fleeting && !fact.seen && fact.current == 0 {
                node.what = What::Meet;
                sends::note(Note::Removed);
            }
        }
    }

    fn window(&self) -> &[Node] {
        &self.nodes[FIRST as usize..]
    }

    fn near(&self, node: u32) -> Option<usize> {
        node.checked_sub(FIRST).map(|at| at as usize)
    }

    fn deep(&self) -> Vec<u32> {
        let nodes = self.window();
        let mut turns = Vec::with_capacity(nodes.len());
        let mut seen = vec![false; nodes.len()];
        let mut stack: Vec<(u32, u32)> = Vec::new();
        for at in 0..nodes.len() as u32 {
            if !std::mem::replace(&mut seen[at as usize], true) {
                stack.push((at, 0));
            }
            while let Some((at, next)) = stack.last_mut() {
                let Some(edge) = nodes[*at as usize].before.get(*next as usize) else {
                    turns.push(*at);
                    stack.pop();
                    continue;
                };
                *next += 1;
                if let Some(near) = self.near(edge.node)
                    && !std::mem::replace(&mut seen[near], true)
                {
                    stack.push((near as u32, 0));
                }
            }
        }
        turns
    }

    fn turns(&self) -> Vec<u32> {
        let nodes = self.window();
        let count = nodes.len();
        if !self.facts.iter().any(|fact| fact.merged) {
            return self.deep();
        }
        let mut left = vec![0u32; count];
        let mut next: Vec<SmallVec<[u32; 4]>> = vec![SmallVec::new(); count];
        for at in 0..count {
            for near in nodes[at].before.iter().filter_map(|edge| self.near(edge.node)) {
                next[near].push(at as u32);
                left[at] += 1;
            }
        }
        let turn = |at: usize| Reverse((nodes[at].turn, at as u32));
        let mut ready: BinaryHeap<_> = (0..count).filter(|&at| left[at] == 0).map(turn).collect();
        let mut placed = vec![false; count];
        let mut turns = Vec::with_capacity(count);
        while turns.len() < count {
            let Some(at) = ready.pop().map(|Reverse((_, at))| at as usize).or_else(|| {
                tracing::error!(turns = turns.len(), count, "a list's passes wait for each other in a circle, which is cut");
                (0..count).find(|&at| !placed[at])
            }) else {
                break;
            };
            if std::mem::replace(&mut placed[at], true) {
                continue;
            }
            turns.push(at as u32);
            for &later in &next[at] {
                left[later as usize] = left[later as usize].saturating_sub(1);
                if left[later as usize] == 0 {
                    ready.push(turn(later as usize));
                }
            }
        }
        turns
    }

    fn dense(&self) -> Dense {
        let nodes = self.window();
        let count = nodes.len();
        let words = nodes.iter().filter(|node| !node.unreal()).count().div_ceil(64);
        let mut sets = vec![0u64; count * words];
        let mut flat: Vec<SmallVec<[u32; 6]>> = vec![SmallVec::new(); count];
        let mut place = vec![u32::MAX; count];
        let mut chosen = Vec::<u32>::with_capacity(count);
        let mut near = Vec::with_capacity(count);
        let mut mine = vec![0u64; words];
        let mut found = Vec::<u32>::new();
        for at in self.turns() {
            let at = at as usize;
            let node = &nodes[at];
            found.clear();
            for near in node.before.iter().filter_map(|edge| self.near(edge.node)) {
                if place[near] == u32::MAX { found.extend(&flat[near]) } else { found.push(place[near]) }
            }
            found.sort_unstable_by_key(|&near| Reverse(near));
            found.dedup();
            mine.fill(0);
            let mut kept = SmallVec::<[u32; 6]>::new();
            for &near in &found {
                let (word, bit) = (near as usize / 64, near % 64);
                if mine[word] >> bit & 1 != 0 {
                    continue;
                }
                let row = chosen[near as usize] as usize * words;
                mine.iter_mut().zip(&sets[row..]).for_each(|(mine, other)| *mine |= other);
                mine[word] |= 1 << bit;
                kept.push(near);
            }
            sets[at * words..][..words].copy_from_slice(&mine);
            if node.unreal() {
                flat[at] = kept;
                continue;
            }
            place[at] = chosen.len() as u32;
            chosen.push(at as u32);
            kept.reverse();
            near.push(kept);
        }
        Dense { words, sets, place, chosen, near }
    }

    fn candidate<'a>(&'a self, given: &'a Recorded, dense: &Dense, blank: &'a Pass, at: usize) -> &'a Pass {
        let node = &self.window()[dense.chosen[at] as usize];
        if node.kind == Kind::Wall || node.rough { blank } else { self.pass(given, node).unwrap_or(blank) }
    }

    fn fate(&self, given: &Recorded, dense: &Dense, at: usize, memory: (u64, u64)) -> fuse::Fate {
        let node = &self.window()[dense.chosen[at] as usize];
        let known = match node.what {
            What::Pass(_) | What::Joined(_) => !node.rough,
            What::Batch(at) => !self.batches[at as usize].rough,
            _ => false,
        };
        if !known || node.kind == Kind::Wall {
            return fuse::Fate::Needed;
        }
        fuse::Fate::after(self.passes(given, node).map(|pass| &pass.uses), memory)
    }

    fn join_batches(&mut self, given: &Recorded) {
        let blank = Pass::blank();
        for at in 0..self.batches.len() {
            let Batch { rough, parts } = &self.batches[at];
            if *rough {
                continue;
            }
            let steps: Vec<u32> = parts.iter().filter_map(|part| if let Member::Step(step) = part { Some(*step) } else { None }).collect();
            let (joins, waiting) = fuse::joins(steps.len(), |at| given.step(steps[at]).unwrap_or(&blank), |_| &[], |_, _| fuse::Fate::Needed);
            self.waiting = self.waiting.max(waiting);
            for fuse::Join { members, pass } in joins {
                sends::note(Note::Fused);
                self.joined.push(pass);
                let parts = &mut self.batches[at].parts;
                let mut lead = Some(Member::Joined(self.joined.len() as u32 - 1));
                parts.retain_mut(|part| match part {
                    Member::Step(step) if members.iter().any(|&member| steps[member as usize] == *step) => match lead.take() {
                        Some(joined) => {
                            *part = joined;
                            true
                        }
                        None => false,
                    },
                    _ => true,
                });
            }
        }
    }

    fn join(&mut self, card: &Plan, given: &Recorded) {
        self.join_batches(given);
        let blank = Pass::blank();
        let mut dense = self.dense();
        let count = dense.chosen.len();
        let mut stretches = hits::stretches(count, |at| self.candidate(given, &dense, &blank, at), |at| &dense.near[at][..]);
        stretches.extend(order::stretches(count, |at| self.candidate(given, &dense, &blank, at)));
        if !stretches.is_empty() {
            for stretch in stretches {
                self.contract(card, &dense, &stretch.members, stretch.chain);
            }
            self.rename();
            dense = self.dense();
        }
        let (joins, waiting) = fuse::joins(
            dense.chosen.len(),
            |at| self.candidate(given, &dense, &blank, at),
            |at| &dense.near[at][..],
            |at, memory| self.fate(given, &dense, at, memory),
        );
        self.waiting = self.waiting.max(waiting);
        if !joins.is_empty() {
            for join in joins {
                self.contract(card, &dense, &join.members, vec![join.pass]);
            }
            self.rename();
            dense = self.dense();
        }
        self.dense = dense;
    }

    fn contract(&mut self, card: &Plan, dense: &Dense, members: &[u32], chain: Vec<Pass>) {
        if members.is_empty() || chain.is_empty() {
            return;
        }
        sends::note(Note::Fused);
        let first = FIRST as usize;
        let words = dense.words;
        let known = dense.place.len();
        let mut inside = vec![0u64; words];
        for &at in members {
            inside[at as usize / 64] |= 1 << (at % 64);
        }
        let members: SmallVec<[usize; 8]> = members.iter().map(|&at| dense.chosen[at as usize] as usize).collect();
        let mut before = SmallVec::<[Edge; 4]>::new();
        let mut kin = SmallVec::<[(u32, u64); 4]>::new();
        for &at in &members {
            let node = &self.nodes[first + at];
            kin.extend(node.kin.iter().copied());
            let mut left: SmallVec<[Edge; 16]> = node.before.iter().copied().collect();
            while let Some(edge) = left.pop() {
                if let Some(near) = self.near(edge.node).filter(|&near| near < known) {
                    let place = dense.place[near] as usize;
                    if inside.get(place / 64).is_some_and(|word| word >> (place % 64) & 1 != 0) {
                        continue;
                    }
                    let set = &dense.sets[near * words..][..words];
                    if matches!(self.nodes[first + near].what, What::Meet) && set.iter().zip(&inside).any(|(a, b)| a & b != 0) {
                        left.extend(self.nodes[first + near].before.iter().map(|held| Edge { node: held.node, from: held.from, ..edge }));
                        continue;
                    }
                }
                before.push(edge);
            }
        }
        let bytes = members.iter().map(|&at| self.nodes[first + at].bytes).max().unwrap_or(0);
        let last = members.iter().map(|&at| &self.nodes[first + at]).max_by_key(|node| node.turn).unwrap();
        let (place, turn) = (last.at, last.turn);
        let mut id = None;
        let opens = self.nodes.len() as u32;
        if chain.len() > 1 {
            for edge in before.iter_mut().filter(|edge| edge.to.meets(Units::FRONT)) {
                (edge.to, edge.stale) = (edge.to.with(Units::COMPUTE), edge.stale.with(Stale::DATA));
            }
        }
        for pass in chain {
            let units = pass.units.with(pass.uses.units());
            if let Some(node) = id {
                before.push(Edge {
                    node,
                    from: Units::COMPUTE,
                    to: both(units, Units::FRONT.with(Units::COMPUTE)),
                    stale: Stale::DATA.with(Stale::INDIRECT).with(Stale::CONSTANT),
                    wait: true,
                    bytes: 0,
                });
            }
            let made = pass.uses.spans.iter().filter(|span| span.write).fold(pass.uses.unnamed_writes, |all, span| all.with(span.units));
            let Cost { ns, load } = Cost::of(card, &pass);
            let node = Node {
                kind: pass.kind,
                units,
                made,
                before: std::mem::take(&mut before),
                kin: std::mem::take(&mut kin),
                ns,
                load,
                bytes,
                turn,
                program: pass.program,
                place: pass.place,
                ..Node::new(What::Joined(self.joined.len() as u32), place)
            };
            self.joined.push(pass);
            id = Some(self.push(node));
        }
        if id != Some(opens) {
            self.opens.extend(id.map(|last| (last, opens)));
        }
        for &at in &members {
            self.facts[first + at].merged = true;
            let node = &mut self.nodes[first + at];
            (node.what, node.before) = (What::Merged(id.unwrap()), SmallVec::new());
        }
    }

    fn rename(&mut self) {
        for id in FIRST..self.nodes.len() as u32 {
            let node = &mut self.nodes[id as usize];
            let (mut before, mut kin) = (std::mem::take(&mut node.before), std::mem::take(&mut node.kin));
            before.iter_mut().for_each(|edge| edge.node = self.real(edge.node));
            before.retain(|edge| edge.node != id);
            kin.iter_mut().for_each(|kin| kin.0 = self.real(kin.0));
            let node = &mut self.nodes[id as usize];
            (node.before, node.kin) = (before, kin);
        }
    }
}
