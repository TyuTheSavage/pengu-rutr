use std::sync::{Arc, Mutex};

use smallvec::SmallVec;

use super::super::sends::{self, Note};
use super::super::sync::{self, LANES};
use super::memory;
use super::pass::{Kind, SHADING};
use super::schedule::{self, Planned, Turn};
use crate::vk::ffi::VkCommandBuffer;
use crate::vk::ffi::pass::{Stale, Units};

const MOST: usize = 64;
const MOST_ROOMS: usize = 48;
const FITS_FIRST: usize = 12;
const FITS_LATER: usize = 3;
const MOST_ENDS: usize = 6;
const MOST_PAGES: u64 = 32;
const PAGE: u64 = 1 << 16;
const NEVER: u32 = u32::MAX;
const RASTER: Units = Units(Units::DEPTH.0 | Units::COLOR.0);
const CACHED: Units = Units(SHADING.0 | Units::BUILD.0);
const SHADED: Stale = Stale(Stale::TEXTURE.0 | Stale::DATA.0 | Stale::CONSTANT.0);

pub(super) type Span = (u64, u64, u64);

type Bits = SmallVec<[u64; 4]>;

#[derive(Clone, Copy)]
struct End {
    turn: u32,
    raster: bool,
}

#[derive(Clone, Default)]
struct Ends {
    held: SmallVec<[End; 2]>,
    crowded: bool,
}

impl Ends {
    fn push(&mut self, plan: &Planned, turn: u32, raster: bool) {
        if self.crowded {
            return;
        }
        if let Some(last) = self.held.last_mut().filter(|last| last.turn == turn) {
            last.raster &= raster;
            return;
        }
        self.held.retain(|held| !plan.follows(turn, held.turn));
        self.held.push(End { turn, raster });
        if self.held.len() > MOST_ENDS {
            self.held.clear();
            self.crowded = true;
        }
    }
}

#[derive(Clone)]
struct Way {
    first: [[u32; 2]; 2],
    fetched: [u32; 2],
    shaded: bool,
    lately: bool,
    makers: Ends,
    users: Ends,
}

impl Default for Way {
    fn default() -> Self {
        Self { first: [[NEVER; 2]; 2], fetched: [NEVER; 2], shaded: false, lately: false, makers: Ends::default(), users: Ends::default() }
    }
}

impl Way {
    fn used(&self) -> bool {
        self.first[0][0] != NEVER || self.first[1][0] != NEVER
    }
}

#[derive(Clone, Copy)]
struct Held {
    memory: u64,
    start: u64,
    end: u64,
    reach: u64,
    way: u32,
}

pub(super) struct Touched {
    pub turns: (u32, u32),
    pub reads: Units,
    pub writes: Units,
    pub wall: bool,
}

#[derive(Clone)]
pub(super) struct Room {
    pub turn: u32,
    pub pass: u32,
}

pub(in crate::d3d12x) struct Reached {
    plan: Arc<Planned>,
    names: u64,
    whole: bool,
    pub(super) first: u32,
    any: Way,
    all: Way,
    ways: Vec<Way>,
    touched: Vec<Held>,
    wrote: Vec<Held>,
    marks: Vec<Span>,
    known: Vec<u64>,
    pub(super) rooms: Vec<Room>,
}

pub(super) fn fits(room: usize) -> usize {
    if room == 0 { FITS_FIRST } else { FITS_LATER }
}

fn lately(start: u64, end: u64) -> bool {
    let pages = start / PAGE..end.div_ceil(PAGE);
    pages.end - pages.start > MOST_PAGES || pages.into_iter().any(|page| memory::made_lately(page * PAGE))
}

fn line(held: &mut [Held]) {
    let mut last = (0, 0);
    for held in held {
        last = if held.memory == last.0 { (held.memory, held.end.max(last.1)) } else { (held.memory, held.end) };
        held.reach = last.1;
    }
}

fn meet(few: &[Held], many: &[Held], mut both: impl FnMut(&Held, &Held)) {
    for one in few {
        let end = many.partition_point(|held| (held.memory, held.start) < (one.memory, one.end));
        for held in many[..end].iter().rev().take_while(|held| held.memory == one.memory && held.reach > one.start) {
            if held.end > one.start {
                both(one, held);
            }
        }
    }
}

fn joined(made: &[Held], used: &[Held], mut with: impl FnMut(u32, u32)) {
    match made.len() <= used.len() {
        true => meet(made, used, |made, used| with(made.way, used.way)),
        false => meet(used, made, |used, made| with(made.way, used.way)),
    }
}

impl Reached {
    pub(super) fn new(plan: &Arc<Planned>, names: u64, ranges: usize) -> Self {
        Self {
            plan: Arc::clone(plan),
            names,
            whole: false,
            first: 0,
            any: Way { lately: true, ..Way::default() },
            all: Way { lately: true, ..Way::default() },
            ways: vec![Way::default(); ranges],
            touched: Vec::new(),
            wrote: Vec::new(),
            marks: Vec::new(),
            known: vec![0; plan.words()],
            rooms: Vec::new(),
        }
    }

    pub(super) fn anything(&mut self) {
        self.whole = true;
    }

    pub(super) fn marked(&mut self, spans: &[Span]) {
        self.marks.extend_from_slice(spans);
    }

    fn note(way: &mut Way, plan: &Planned, turns: (u32, u32), units: Units, (fronts, write): (bool, bool)) {
        let raster = units.0 & !RASTER.0 == 0;
        let first = &mut way.first[usize::from(write)];
        first[0] = first[0].min(turns.0);
        if !raster {
            first[1] = first[1].min(turns.0);
        }
        way.shaded |= units.meets(CACHED);
        if fronts {
            let fetched = &mut way.fetched[schedule::fetcher(plan.turns[turns.0 as usize].units)];
            *fetched = turns.0.min(*fetched);
        }
        if write {
            way.makers.push(plan, turns.1, raster);
        }
        match way.lately {
            true => way.users.push(plan, turns.1, raster),
            false => way.users.crowded = true,
        }
    }

    pub(super) fn pass(&mut self, by: &Touched, makes: bool) {
        self.whole |= by.wall;
        let turn = &self.plan.turns[by.turns.0 as usize];
        let fronts = turn.kind != Kind::Wall && turn.units.meets(Units::FRONT);
        let mut also = |way: &mut Way, fronts: bool, write: bool| Self::note(way, &self.plan, by.turns, Units::ALL, (fronts, write));
        also(&mut self.all, fronts, makes);
        let reads = by.reads.with(by.writes);
        if !reads.is_empty() {
            also(&mut self.any, reads.meets(Units::FRONT), false);
        }
        if !by.writes.is_empty() {
            also(&mut self.any, false, true);
        }
    }

    pub(super) fn touch(&mut self, by: &Touched, range: u32, (start, end): (u64, u64), units: Units, write: bool) {
        let way = &mut self.ways[range as usize];
        if !way.lately && (write || !way.used()) {
            way.lately = write || lately(start, end);
        }
        Self::note(way, &self.plan, by.turns, units, (!write && units.meets(Units::FRONT), write));
    }

    pub(super) fn settle<'a>(&mut self, spans: impl Fn(u32) -> &'a [Span]) {
        let mut rooms = SmallVec::<[u32; 64]>::new();
        for (at, way) in self.ways.iter_mut().enumerate().filter(|(_, way)| way.used()) {
            let at = at as u32;
            self.touched.extend(spans(at).iter().map(|&(memory, start, end)| Held { memory, start, end, reach: 0, way: at }));
            if way.lately {
                rooms.extend(way.first.as_flattened().iter().chain(&way.fetched).copied());
            }
        }
        rooms.extend([&self.any, &self.all].into_iter().flat_map(|way| way.first.as_flattened().iter().chain(&way.fetched).copied()));
        rooms.retain(|turn| *turn != NEVER);
        rooms.iter_mut().for_each(|turn| *turn = self.plan.place(*turn));
        rooms.sort_unstable();
        rooms.dedup();
        rooms.truncate(MOST_ROOMS);
        self.rooms = rooms.into_iter().map(|turn| Room { turn, pass: 0 }).collect();
        self.touched.sort_unstable_by_key(|held| (held.memory, held.start));
        self.wrote = self.touched.iter().filter(|held| self.ways[held.way as usize].first[1][0] != NEVER).copied().collect();
        line(&mut self.touched);
        line(&mut self.wrote);
        let ends = self.ways.iter().filter(|way| way.lately).chain([&self.any, &self.all]).flat_map(|way| way.makers.held.iter().chain(&way.users.held));
        let known = ends.map(|end| end.turn).chain(self.plan.last.iter().copied());
        let mut told = std::mem::take(&mut self.known);
        known.filter(|&turn| !self.plan.ends_inside(turn)).for_each(|turn| self.plan.mark(&mut told, turn));
        self.known = told;
    }

    pub(super) fn number(&mut self, first: u32) {
        self.first = first;
        for room in &mut self.rooms {
            room.pass = first + self.plan.turns[room.turn as usize].node;
        }
    }

    fn number_of(&self, turn: u32) -> u32 {
        self.first + self.plan.turns[turn as usize].node
    }

    pub(super) fn plan(&self) -> &Arc<Planned> {
        &self.plan
    }

    pub(super) fn again(&self, mut now: Self) -> Option<Self> {
        now.first = self.first;
        now.rooms.clone_from(&self.rooms);
        now.known.clone_from(&self.known);
        Some(now)
    }

    pub(super) fn covers(&self, now: &Self) -> bool {
        self.rooms.len() == now.rooms.len()
            && self.rooms.iter().zip(&now.rooms).all(|(held, now)| held.turn == now.turn)
            && now.known.iter().zip(&self.known).all(|(now, held)| now & !held == 0)
    }

    pub(super) fn awaited(&self, turn: u32) -> bool {
        self.plan.has(&self.known, turn)
    }

    pub(super) fn told(&self, turn: &Turn, at: u32) -> bool {
        turn.marks && self.plan.marks_late
            || !turn.waits.is_empty()
            || !turn.later.is_empty()
            || turn.kind != Kind::Wall && turn.units.meets(Units::FRONT)
            || self.rooms.binary_search_by_key(&at, |room| room.turn).is_ok()
            || self.awaited(at)
    }

    fn fetches(&self, fetcher: usize) -> Option<u32> {
        let lately = self.ways.iter().filter(|way| way.lately).chain([&self.any, &self.all]);
        lately.map(|way| way.fetched[fetcher]).min().filter(|&turn| turn != NEVER)
    }

    fn nothing(&self) -> bool {
        !self.whole && !self.all.used()
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
pub(in crate::d3d12x) struct Await {
    pub pass: u32,
    pub passes: SmallVec<[u32; 4]>,
    pub stale: Stale,
}

struct Open {
    list: Arc<Reached>,
    over: Bits,
    clean: Bits,
    fetched: [Bits; 2],
}

impl Open {
    fn new(list: Arc<Reached>) -> Self {
        let bits = |held: &[u64]| Bits::from_slice(held);
        let plan = Arc::clone(&list.plan);
        Self { over: bits(&plan.settled), clean: bits(&plan.clean), fetched: [bits(&plan.fetched[0]), bits(&plan.fetched[1])], list }
    }

    fn lacks(&self, held: &Bits) -> bool {
        self.list.plan.every.iter().zip(held).any(|(every, held)| every & !held != 0)
    }
}

#[derive(Clone, Copy)]
struct Need {
    room: u32,
    list: u32,
    turn: u32,
    stale: Stale,
    fetcher: usize,
}

#[derive(Default)]
struct Needs {
    held: Vec<Need>,
    lost: Option<Note>,
}

fn told(why: Note, from: u32, to: u32) {
    const MOST_TOLD: usize = 48;
    static TOLD: Mutex<Vec<(u32, u32)>> = Mutex::new(Vec::new());
    let program = |pass: u32| super::play::named(pass).map_or(0, |(program, _)| program);
    let pair = (program(from), program(to));
    let mut told = TOLD.lock().unwrap_or_else(|e| e.into_inner());
    if told.len() < MOST_TOLD && !told.contains(&pair) {
        told.push(pair);
        let (from, to) = pair;
        tracing::info!(from = format_args!("{from:08x}"), to = format_args!("{to:08x}"), ?why, "a wait between two planned lists had no place, so the card stops there");
    }
}

impl Needs {
    fn add(&mut self, next: &Reached, (at, open): (u32, &Open), ends: &Ends, reach: [u32; 2], (stale, fetcher): (Stale, usize)) {
        if reach[0] == NEVER {
            return;
        }
        let Open { list, over, .. } = open;
        let shown = match stale {
            Stale::NONE => over,
            Stale::INDIRECT => &open.fetched[fetcher],
            _ => &open.clean,
        };
        let last: SmallVec<[End; 4]>;
        let ends = match ends.crowded {
            true => {
                last = list.plan.last.iter().map(|&turn| End { turn, raster: false }).collect();
                &last[..]
            }
            false => &ends.held[..],
        };
        for end in ends {
            let place = reach[usize::from(end.raster)];
            let over = list.plan.has(over, end.turn);
            if place == NEVER || over && list.plan.has(shown, end.turn) {
                continue;
            }
            let room = next.rooms.partition_point(|room| room.turn <= place);
            let lost = match room == 0 {
                true => Some(Note::LinkedRoomless),
                false => (!over && !list.awaited(end.turn)).then_some(Note::LinkedLate),
            };
            if let Some(why) = lost {
                self.lost = lost;
                told(why, list.number_of(end.turn), next.number_of(place));
            }
            self.held.push(Need { room: room.saturating_sub(1) as u32, list: at, turn: end.turn, stale, fetcher });
        }
    }

    fn between(&mut self, next: &Reached, at: (u32, &Open)) {
        let list = &at.1.list;
        let mut pair = |made: &Way, used: &Way| {
            let [reads, writes] = used.first;
            let shaded = if used.shaded { SHADED } else { Stale::NONE };
            self.add(next, at, &made.makers, [reads[0].min(writes[0]), reads[1].min(writes[1])], (shaded, 0));
            self.add(next, at, &made.users, writes, (Stale::NONE, 0));
            for (fetcher, turn) in used.fetched.into_iter().enumerate() {
                self.add(next, at, &made.makers, [turn; 2], (Stale::INDIRECT, fetcher));
            }
        };
        pair(&list.any, &next.all);
        pair(&list.all, &next.any);
        joined(&list.wrote, &next.touched, |made, used| pair(&list.ways[made as usize], &next.ways[used as usize]));
        joined(&next.wrote, &list.touched, |makes, used| {
            let used = &list.ways[used as usize];
            if used.first[1][0] == NEVER {
                pair(used, &next.ways[makes as usize]);
            }
        });
    }
}

struct Chain {
    open: Vec<Open>,
    marks: Vec<Span>,
    needs: Vec<Need>,
    owes: [bool; 2],
    unplanned: bool,
    why: Note,
}

static CHAINS: [Mutex<Chain>; LANES] = [const { Mutex::new(Chain::NEW) }; LANES];

enum Link {
    Free,
    Stop(Note),
    Rooms(SmallVec<[Await; 4]>),
}

impl Chain {
    const NEW: Self = Self { open: Vec::new(), marks: Vec::new(), needs: Vec::new(), owes: [false; 2], unplanned: true, why: Note::LinkedBegins };

    fn clear(&mut self, unplanned: Option<Note>) {
        self.open.clear();
        self.marks.clear();
        self.owes = [false; 2];
        self.unplanned = unplanned.is_some();
        self.why = unplanned.unwrap_or(self.why);
    }

    fn marked(&self, next: &Reached) -> bool {
        self.marks.iter().any(|&(memory, start, end)| {
            let first = next.touched.partition_point(|held| (held.memory, held.reach) <= (memory, start));
            next.touched[first..].iter().take_while(|held| (held.memory, held.start) < (memory, end)).any(|held| held.end > start)
        })
    }

    fn stops(&self, next: &Reached) -> Option<Note> {
        let held = [
            (self.unplanned, self.why),
            (next.whole, Note::LinkedAnything),
            (self.open.len() >= MOST, Note::LinkedMany),
            (self.open.iter().any(|open| open.list.names != next.names), Note::LinkedRenamed),
            (self.marked(next), Note::LinkedMark),
        ];
        held.into_iter().find(|(stops, _)| *stops).map(|(_, why)| why)
    }

    fn rooms(&mut self, next: &Reached) -> Result<SmallVec<[Await; 4]>, Note> {
        if let Some(why) = self.stops(next) {
            return Err(why);
        }
        let mut needs = Needs { held: std::mem::take(&mut self.needs), lost: None };
        needs.held.clear();
        for (at, open) in self.open.iter().enumerate() {
            needs.between(next, (at as u32, open));
        }
        if let Some(why) = needs.lost {
            return Err(why);
        }
        for (fetcher, owes) in self.owes.iter_mut().enumerate().filter(|(_, owes)| **owes) {
            let Some(turn) = next.fetches(fetcher) else { continue };
            let Some(room) = next.rooms.partition_point(|room| room.turn <= turn).checked_sub(1) else { return Err(Note::LinkedRoomless) };
            needs.held.push(Need { room: room as u32, list: NEVER, turn: 0, stale: Stale::INDIRECT, fetcher });
            *owes = false;
        }
        needs.held.sort_unstable_by_key(|need| (need.room, std::cmp::Reverse((need.list, need.turn))));
        let mut out = SmallVec::<[Await; 4]>::new();
        for room in needs.held.chunk_by(|a, b| a.room == b.room) {
            let mut awaits = Await { pass: next.rooms[room[0].room as usize].pass, ..Await::default() };
            let mut fetches = [false; 2];
            for need in room {
                let Some(Open { list, over, clean, fetched }) = self.open.get_mut(need.list as usize) else {
                    fetches[need.fetcher] = true;
                    continue;
                };
                if !list.plan.has(over, need.turn) {
                    list.plan.end(over, need.turn);
                    awaits.passes.push(list.first + list.plan.turns[need.turn as usize].node);
                }
                match need.stale {
                    Stale::NONE => {}
                    Stale::INDIRECT => fetches[need.fetcher] |= !list.plan.has(&fetched[need.fetcher], need.turn),
                    stale if !list.plan.has(clean, need.turn) => awaits.stale = awaits.stale.with(stale),
                    _ => {}
                }
            }
            if awaits.passes.len() > fits(room[0].room as usize) {
                return Err(Note::LinkedMany);
            }
            if awaits.stale != Stale::NONE {
                self.open.iter_mut().for_each(|open| open.clean.clone_from(&open.over));
            }
            for fetcher in (0..2).filter(|&fetcher| fetches[fetcher]) {
                awaits.stale = awaits.stale.with(Stale::INDIRECT);
                self.open.iter_mut().for_each(|open| open.fetched[fetcher].clone_from(&open.over));
            }
            if !awaits.passes.is_empty() || awaits.stale != Stale::NONE {
                out.push(awaits);
            }
        }
        self.needs = needs.held;
        self.shed();
        Ok(out)
    }

    fn shed(&mut self) {
        let owes = &mut self.owes;
        self.open.retain(|open| {
            let left = open.lacks(&open.clean);
            if !left {
                owes.iter_mut().zip(&open.fetched).for_each(|(owes, fetched)| *owes |= open.lacks(fetched));
            }
            left
        });
    }

    fn next(&mut self, next: Option<Arc<Reached>>) -> Link {
        let Some(next) = next else {
            let waits = !self.open.is_empty() || !self.marks.is_empty();
            self.clear(Some(Note::LinkedUnplanned));
            return if waits { Link::Stop(Note::LinkedUnplanned) } else { Link::Free };
        };
        let link = match next.nothing() {
            true => Link::Free,
            false => self.rooms(&next).map_or_else(Link::Stop, Link::Rooms),
        };
        if matches!(link, Link::Stop(_)) {
            self.clear(next.whole.then_some(Note::LinkedAnything));
        }
        self.marks.extend_from_slice(&next.marks);
        if !next.nothing() && !next.whole {
            self.open.push(Open::new(next));
            self.shed();
        }
        link
    }
}

pub(in crate::d3d12x) fn through(
    lane: usize,
    wait: VkCommandBuffer,
    cmds: &[VkCommandBuffer],
    ends: &mut [usize],
    mut tell: impl FnMut(VkCommandBuffer, &Await) -> bool,
) -> Option<Vec<VkCommandBuffer>> {
    let mut chain = CHAINS.get(lane)?.lock().unwrap_or_else(|e| e.into_inner());
    if !chain.open.is_empty() {
        (chain.unplanned, chain.why) = (true, Note::LinkedBegins);
    }
    chain.marks.clear();
    let mut out: Option<Vec<VkCommandBuffer>> = None;
    let mut added = 0;
    for (at, &cmd) in cmds.iter().enumerate() {
        let stops = match cmd == wait {
            true => {
                chain.clear(None);
                None
            }
            false => match chain.next(sync::score(cmd).and_then(|score| score.reached())) {
                Link::Free => None,
                Link::Stop(why) => Some(why),
                Link::Rooms(rooms) => {
                    let told = rooms.iter().all(|room| tell(cmd, room));
                    sends::count(Note::Awaited, rooms.len() as u64);
                    (!told).then_some(Note::LinkedRefused)
                }
            },
        };
        if let Some(why) = stops {
            out.get_or_insert_with(|| cmds[..at].to_vec()).push(wait);
            ends.iter_mut().filter(|end| **end > at + added).for_each(|end| *end += 1);
            added += 1;
            sends::note(why);
        }
        if let Some(out) = &mut out {
            out.push(cmd);
        }
    }
    out
}
