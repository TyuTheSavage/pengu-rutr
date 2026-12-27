use std::sync::atomic::AtomicU64;

use pengvin_core::gpu::nvidia::Plan;
use smallvec::SmallVec;

use super::cost::{self, Load};
use super::graph::{Edge, FIRST, Frame, Node, What, after, before, both, each, within};
use super::pass::Kind;
use crate::vk::ffi::pass::{Stale, Units};

const UNITS: usize = 9;
const NOWHERE: u32 = u32::MAX;
const PAST: usize = 0;
const RASTER: Units = Units(Units::COLOR.0 | Units::DEPTH.0);
const LOOKED: usize = 64;
const SLIP: u64 = 600_000;
const EARLY: u64 = 20_000;
const SHADED: Stale = Stale(Stale::TEXTURE.0 | Stale::DATA.0 | Stale::CONSTANT.0);
const EVERY: Stale = Stale(SHADED.0 | Stale::INDIRECT.0 | Stale::HEADERS.0);
const FETCHERS: usize = 2;
const READERS: Units = Units(Units::ALL.0 & !(Units::FRONT.0 | RASTER.0));
const SHADES: Units = Units(Units::GEOMETRY.0 | Units::PIXEL.0 | Units::COLOR.0 | Units::DEPTH.0);

fn most_waits() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| pengvin_core::measurement::parameter("plan.most_waits").and_then(|most| usize::try_from(most).ok()).unwrap_or(8))
}

pub(in crate::d3d12x) fn in_waves() -> bool {
    most_waits() == 0
}

#[derive(Clone, Copy)]
pub(super) struct Wait {
    pub pass: u32,
    pub from: Units,
    pub to: Units,
    pub stale: Stale,
}

pub(super) struct Turn {
    pub node: u32,
    pub guard: Option<Units>,
    pub shows: Stale,
    pub fresh: bool,
    pub crowded: bool,
    pub waits: SmallVec<[Wait; 4]>,
    pub later: Units,
    pub chained: u32,
    pub kind: Kind,
    pub units: Units,
    pub made: Units,
    pub marks: bool,
    pub steps: Option<Steps>,
}

pub(super) type Steps = SmallVec<[std::ops::Range<u32>; 1]>;

pub(super) struct Planned {
    pub turns: Vec<Turn>,
    pub nodes: u32,
    pub runs: Vec<(u32, u32)>,
    pub order: Vec<u32>,
    pub last: Vec<u32>,
    pub settled: Vec<u64>,
    pub clean: Vec<u64>,
    pub fetched: [Vec<u64>; FETCHERS],
    pub every: Vec<u64>,
    pub marks_late: bool,
    pub places: Option<Vec<u32>>,
    pub rests: AtomicU64,
    bits: Vec<u32>,
    over: Vec<u64>,
}

impl Planned {
    pub(super) fn words(&self) -> usize {
        self.settled.len()
    }

    pub(super) fn has(&self, held: &[u64], turn: u32) -> bool {
        has(held, self.bits[turn as usize])
    }

    pub(super) fn ends_inside(&self, turn: u32) -> bool {
        self.has(&self.settled, turn)
    }

    pub(super) fn place(&self, turn: u32) -> u32 {
        let Some(places) = &self.places else { return turn };
        places[..places.partition_point(|&place| place <= turn)].last().copied().unwrap_or(0)
    }

    pub(super) fn mark(&self, held: &mut [u64], turn: u32) {
        put(held, self.bits[turn as usize]);
    }

    pub(super) fn end(&self, held: &mut [u64], turn: u32) {
        or(held, self.over(turn));
        self.mark(held, turn);
    }

    pub(super) fn follows(&self, turn: u32, earlier: u32) -> bool {
        has(self.over(turn), self.bits[earlier as usize])
    }

    fn over(&self, turn: u32) -> &[u64] {
        &self.over[self.bits[turn as usize] as usize * self.words()..][..self.words()]
    }

    pub(super) fn lasts(&self) -> bool {
        self.turns.iter().all(|turn| turn.steps.is_some())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Engine {
    Draws,
    Compute,
    Copies,
}

impl Engine {
    fn of(node: &Node) -> Option<Self> {
        match node.kind {
            Kind::Wall => None,
            _ if node.units.meets(SHADES) => Some(Self::Draws),
            _ if node.units.meets(Units::COMPUTE.with(Units::BUILD)) => Some(Self::Compute),
            _ => Some(Self::Copies),
        }
    }
}

fn spares_shading(node: &Node) -> bool {
    node.kind == Kind::Draws && node.made.meets(Units::DEPTH) && !node.made.meets(Units::COLOR)
}

struct Desk<'a> {
    frame: &'a Frame,
    card: &'a Plan,
    rank: Vec<u64>,
    due: Vec<u64>,
    seq: Vec<u32>,
    marks: Vec<u64>,
    place: Vec<u32>,
    moved: u64,
    placed: u32,
    spent: u64,
    engine: Option<Engine>,
    load: Load,
    waves: Option<Waves>,
}

struct Waves {
    now: u32,
    of: Vec<u32>,
}

impl Desk<'_> {
    fn node(&self, at: u32) -> &Node {
        self.frame.node(FIRST + self.frame.dense.chosen[at as usize])
    }

    fn near(&self, id: u32) -> Option<usize> {
        let place = self.frame.dense.place[id.checked_sub(FIRST)? as usize];
        (place != NOWHERE).then_some(place as usize)
    }

    fn switches(&self, node: &Node) -> bool {
        Engine::of(node).zip(self.engine).is_some_and(|(next, last)| next != last)
    }

    fn score(&self, at: u32) -> i64 {
        let node = self.node(at);
        let cache = self.card.l2_bytes / 2;
        let hot = |near: usize| self.place[near] != NOWHERE && self.moved - self.marks[near] <= cache;
        let stalls = self.frame.dense.near[at as usize].iter().any(|&near| self.placed - self.place[near as usize] < 2);
        let kept = node.before.iter().map(|edge| (edge.node, edge.bytes)).chain(node.kin.iter().copied());
        let shared = kept.filter(|&(near, _)| self.near(near).is_some_and(hot)).fold(0u64, |all, (_, bytes)| all.saturating_add(bytes));
        let mut score = cost::moved_ns(self.card, shared.min(cache)) as i64;
        if stalls || self.switches(node) {
            score -= cost::BUBBLE as i64;
        }
        if spares_shading(node) {
            score += EARLY as i64;
        }
        if node.load != Load::Unknown && node.load != self.load {
            score += 1;
        }
        score
    }

    fn waits(&self, waves: &Waves, at: u32) -> bool {
        self.frame.dense.near[at as usize].iter().any(|&near| waves.of[near as usize] == waves.now)
    }

    fn next(&mut self, ready: &[u32]) -> usize {
        let Some(mut waves) = self.waves.take() else { return self.best(ready) };
        let worth = |&k: &usize| {
            let at = ready[k];
            (!self.switches(self.node(at)), self.rank[at as usize], std::cmp::Reverse(self.seq[at as usize]))
        };
        let free = (0..ready.len()).filter(|&k| !self.waits(&waves, ready[k])).max_by_key(worth);
        let found = free.unwrap_or_else(|| {
            waves.now += 1;
            (0..ready.len()).max_by_key(worth).unwrap()
        });
        waves.of[ready[found] as usize] = waves.now;
        self.waves = Some(waves);
        found
    }

    fn best(&self, ready: &[u32]) -> usize {
        let oldest = (0..ready.len()).min_by_key(|&k| self.seq[ready[k] as usize]).unwrap();
        if ready.len() == 1 || self.spent > self.due[ready[oldest] as usize] + SLIP {
            return oldest;
        }
        let top = ready.iter().map(|&at| self.rank[at as usize]).max().unwrap_or(0);
        let least = top.saturating_sub(top / 8 + 50_000);
        let mut near: SmallVec<[u32; LOOKED]> = (0..ready.len() as u32).filter(|&k| self.rank[ready[k as usize] as usize] >= least).collect();
        if near.len() > LOOKED {
            near.sort_unstable_by_key(|&k| self.seq[ready[k as usize] as usize]);
            near.truncate(LOOKED);
        }
        let worth = |&k: &u32| {
            let at = ready[k as usize];
            (self.score(at), std::cmp::Reverse(self.seq[at as usize]))
        };
        near.into_iter().max_by_key(worth).unwrap() as usize
    }

    fn put(&mut self, at: u32) {
        let (ns, bytes, engine, load) = {
            let node = self.node(at);
            (node.ns, node.bytes, Engine::of(node), node.load)
        };
        self.moved = self.moved.saturating_add(bytes);
        self.marks[at as usize] = self.moved;
        self.place[at as usize] = self.placed;
        self.placed += 1;
        self.spent += ns;
        self.load = load;
        self.engine = engine.or(self.engine);
    }
}

fn arrange(frame: &Frame, card: &Plan) -> Vec<u32> {
    let (chosen, near) = (&frame.dense.chosen, &frame.dense.near);
    let count = chosen.len();
    if count < 2 {
        return chosen.clone();
    }
    let node = |at: usize| frame.node(FIRST + chosen[at]);
    let mut starts = vec![0u32; count + 1];
    near.iter().flatten().for_each(|&near| starts[near as usize + 1] += 1);
    for at in 0..count {
        starts[at + 1] += starts[at];
    }
    let mut next = vec![0u32; starts[count] as usize];
    let mut ends = starts.clone();
    for (at, near) in near.iter().enumerate() {
        for &near in near {
            next[ends[near as usize] as usize] = at as u32;
            ends[near as usize] += 1;
        }
    }
    let next = |at: usize| &next[starts[at] as usize..starts[at + 1] as usize];
    let mut left: Vec<u32> = near.iter().map(|near| near.len() as u32).collect();
    let mut due = vec![0u64; count];
    let mut seq = vec![0u32; count];
    let mut spent = 0u64;
    let mut given: Vec<(u32, u32)> = (0..count).map(|at| (node(at).turn, at as u32)).collect();
    given.sort_unstable_by_key(|&(turn, at)| (turn, chosen[at as usize]));
    for (turn, &(_, at)) in given.iter().enumerate() {
        (due[at as usize], seq[at as usize]) = (spent, turn as u32);
        spent += node(at as usize).ns;
    }
    let mut rank = vec![0u64; count];
    for at in (0..count).rev() {
        rank[at] = next(at).iter().map(|&next| rank[next as usize]).max().unwrap_or(0) + node(at).ns;
    }
    let mut ready: Vec<u32> = (0..count as u32).filter(|&at| left[at as usize] == 0).collect();
    let mut desk = Desk {
        frame,
        card,
        rank,
        due,
        seq,
        marks: vec![0; count],
        place: vec![NOWHERE; count],
        moved: 0,
        placed: 2,
        spent: 0,
        engine: None,
        load: Load::Unknown,
        waves: in_waves().then(|| Waves { now: 1, of: vec![0; count] }),
    };
    let mut turns = Vec::with_capacity(count);
    while !ready.is_empty() {
        let at = ready.swap_remove(desk.next(&ready));
        desk.put(at);
        turns.push(chosen[at as usize]);
        for &later in next(at as usize) {
            left[later as usize] -= 1;
            if left[later as usize] == 0 {
                ready.push(later);
            }
        }
    }
    turns
}

#[derive(Clone, Copy)]
struct Need {
    at: usize,
    from: Units,
    to: Units,
    stale: Stale,
    wait: bool,
}

fn or(into: &mut [u64], from: &[u64]) {
    into.iter_mut().zip(from).for_each(|(into, from)| *into |= from);
}

fn has(bits: &[u64], at: u32) -> bool {
    bits[at as usize / 64] >> (at % 64) & 1 != 0
}

fn put(bits: &mut [u64], at: u32) {
    bits[at as usize / 64] |= 1 << (at % 64);
}

pub(super) fn fetcher(units: Units) -> usize {
    usize::from(units.meets(Units::COMPUTE.with(Units::BUILD)))
}

fn whole(stale: Stale) -> Stale {
    if stale.0 & (SHADED.0 | Stale::INDIRECT.0) != 0 { stale.with(SHADED) } else { stale }
}

fn chains(source: &Node, node: &Node, to: Units) -> bool {
    node.units == Units::COMPUTE && source.units == Units::COMPUTE && !to.meets(Units::FRONT)
}

struct Writer<'a> {
    frame: &'a Frame,
    passes: bool,
    bits: Vec<u32>,
    words: usize,
    pos: Vec<u32>,
    early: Vec<u64>,
    late: Vec<u64>,
    front: Vec<Option<SmallVec<[Edge; 4]>>>,
    later: Vec<Units>,
    chains: Vec<u32>,
    swept: Vec<Vec<u64>>,
    clean: Vec<u64>,
    seen: Vec<u64>,
    fetched: [Vec<u64>; FETCHERS],
    held: Vec<u64>,
    last: Option<usize>,
    worked: Vec<u64>,
    quiet: bool,
    fresh: Vec<u64>,
    ran: Vec<(Units, Vec<u64>)>,
    turns: Vec<Turn>,
    spare: Vec<u64>,
    partly: Vec<u64>,
    behind: Vec<u64>,
    guarded: Vec<u64>,
    open_meets: Vec<usize>,
}

impl Writer<'_> {
    fn needs(&self, node: &Node) -> SmallVec<[Need; 16]> {
        let mut out = SmallVec::<[Need; 16]>::new();
        for edge in &node.before {
            let at = edge.node as usize;
            if !matches!(self.frame.nodes[at].what, What::Meet) {
                out.push(Need { at, from: edge.from, to: edge.to, stale: edge.stale, wait: edge.wait });
                continue;
            }
            for held in self.front[at].iter().flatten() {
                out.push(Need { at: held.node as usize, from: held.from, to: edge.to, stale: edge.stale, wait: edge.wait && held.wait });
            }
        }
        out.retain(|need| need.at != PAST);
        out.sort_unstable_by_key(|need| (std::cmp::Reverse(self.pos[need.at]), std::cmp::Reverse(need.at)));
        out.dedup_by(|b, a| {
            let same = a.at == b.at;
            if same {
                (a.from, a.to, a.stale) = (a.from.with(b.from), a.to.with(b.to), a.stale.with(b.stale));
                a.wait |= b.wait;
            }
            same
        });
        for need in &mut out {
            let units = self.frame.nodes[need.at].units;
            let from = both(need.from, units);
            need.from = if from.is_empty() { units } else { from };
        }
        out
    }

    fn after(&self, at: usize, from: Units, into: &mut [u64]) {
        let whole = within(self.frame.nodes[at].units, before(from));
        let bit = self.bits[at];
        if whole {
            put(into, bit);
        }
        let known = if whole { &self.late } else { &self.early };
        or(into, &known[bit as usize * self.words..][..self.words]);
    }

    fn shown(&self, at: usize, into: &mut [u64]) {
        or(into, &self.seen[self.bits[at] as usize * self.words..][..self.words]);
    }

    fn left(&self, need: &Need, fresh: &[u64], fetcher: usize) -> Stale {
        let bit = self.bits[need.at];
        let mut left = Stale(need.stale.0 & !Stale::HEADERS.0);
        if !need.to.meets(Units::FRONT) {
            left.0 &= !Stale::INDIRECT.0;
        }
        if !need.to.meets(READERS) {
            left.0 &= !SHADED.0;
        }
        if has(fresh, bit) {
            left.0 &= !SHADED.0;
        }
        if has(&self.fetched[fetcher], bit) {
            left.0 &= !Stale::INDIRECT.0;
        }
        left
    }

    fn show(&mut self, stale: Stale, fresh: &mut [u64]) {
        if stale.0 & SHADED.0 != 0 {
            or(&mut self.clean, &self.held);
            or(fresh, &self.held);
        }
        if stale.0 & Stale::INDIRECT.0 != 0 {
            self.fetched.iter_mut().for_each(|fetched| or(fetched, &self.held));
        }
    }

    fn meet(&mut self, at: usize) {
        let mut done = std::mem::take(&mut self.spare);
        done.fill(0);
        let mut front = SmallVec::<[Edge; 4]>::new();
        for need in self.needs(&self.frame.nodes[at]) {
            if has(&done, self.bits[need.at]) {
                continue;
            }
            self.after(need.at, need.from, &mut done);
            front.push(Edge { node: need.at as u32, from: need.from, to: need.to, stale: need.stale, wait: need.wait, bytes: 0 });
        }
        self.front[at] = Some(front);
        self.spare = done;
    }

    fn fronts(&mut self, node: &Node) {
        let frame = self.frame;
        let open = |held: &Self, node: &Node, left: &mut Vec<usize>| {
            let from = left.len();
            let meets = node.before.iter().map(|edge| edge.node as usize).filter(|&at| matches!(frame.nodes[at].what, What::Meet));
            left.extend(meets.filter(|&at| held.front[at].is_none()));
            left.len() > from
        };
        let mut left = std::mem::take(&mut self.open_meets);
        open(self, node, &mut left);
        while let Some(&at) = left.last() {
            if self.front[at].is_none() {
                if open(self, &frame.nodes[at], &mut left) {
                    continue;
                }
                self.meet(at);
            }
            left.pop();
        }
        self.open_meets = left;
    }

    fn turn(&mut self, at: usize) {
        let node = &self.frame.nodes[at];
        self.pos[at] = self.turns.len() as u32 + 1;
        self.fronts(node);
        let units = node.units;
        let mark = node.kind == Kind::Wall;
        let mut done = std::mem::take(&mut self.spare);
        done.fill(if units.is_empty() { 0 } else { u64::MAX });
        for unit in each(units) {
            done.iter_mut().zip(&self.swept[unit]).for_each(|(done, swept)| *done &= swept);
        }
        let mut partly = std::mem::take(&mut self.partly);
        partly.copy_from_slice(&done);
        let mut behind = std::mem::take(&mut self.behind);
        behind.copy_from_slice(&done);
        let mut fresh = std::mem::take(&mut self.fresh);
        fresh.copy_from_slice(&self.clean);
        let fetcher = fetcher(units);
        let mut picked = SmallVec::<[Need; 8]>::new();
        let mut guard: Option<Units> = None;
        let mut shows = if mark { EVERY } else { Stale::NONE };
        let mut join = |from: Units, stale: Stale| {
            guard = Some(guard.unwrap_or(Units::NONE).with(from));
            shows = shows.with(stale);
        };
        let mut unseen = (Units::NONE, Stale::NONE);
        for need in self.needs(node) {
            if !need.wait || node.marks || mark && need.stale == Stale::NONE {
                continue;
            }
            let bit = self.bits[need.at];
            if has(&done, bit) {
                let left = self.left(&need, &fresh, fetcher);
                match self.last.filter(|_| has(&self.held, bit)) {
                    _ if left == Stale::NONE => {}
                    Some(last) => {
                        let left = whole(left);
                        self.turns[last].shows = self.turns[last].shows.with(left);
                        self.show(left, &mut fresh);
                    }
                    None => unseen = (unseen.0.with(need.to), unseen.1.with(left)),
                }
                continue;
            }
            let passed = self.frame.nodes[need.at].kind == Kind::Wall;
            if passed || !self.passes {
                let until = if passed { Units::ALL } else { need.from };
                join(until, if passed { EVERY } else { self.left(&need, &fresh, fetcher) });
                self.after(need.at, until, &mut done);
                self.after(need.at, until, &mut behind);
                continue;
            }
            picked.push(Need { stale: self.left(&need, &fresh, fetcher), ..need });
            if within(need.from.with(need.to), RASTER) {
                continue;
            }
            let full = within(units, after(need.to));
            self.after(need.at, need.from, if full { &mut done } else { &mut partly });
            if full {
                self.shown(need.at, &mut fresh);
            }
        }
        let crowded = picked.len() > most_waits();
        if crowded {
            picked.drain(..).for_each(|need| join(need.from, need.stale));
        }
        if !self.passes && guard.is_none() && unseen.1 != Stale::NONE {
            guard = Some(Units::NONE);
        }
        shows = if guard.is_some() { whole(shows.with(unseen.1)) } else { Stale::NONE };
        if let Some(from) = guard {
            unseen = (Units::NONE, Stale::NONE);
            let all = before(from);
            let mut bits = std::mem::take(&mut self.guarded);
            bits.copy_from_slice(&behind);
            for (_, ran) in self.ran.iter().filter(|(units, _)| within(*units, all)) {
                or(&mut bits, ran);
            }
            self.swept.iter_mut().for_each(|swept| or(swept, &bits));
            or(&mut done, &bits);
            self.held.copy_from_slice(&bits);
            self.last = Some(self.turns.len());
            self.show(shows, &mut fresh);
            self.guarded = bits;
        }
        let computes = matches!(node.kind, Kind::Compute | Kind::Build);
        let mut waits = SmallVec::<[Wait; 4]>::new();
        let mut chained = false;
        let mut stale = Stale::NONE;
        for need in &picked {
            let source = &self.frame.nodes[need.at];
            let chain = chains(source, node, need.to);
            chained |= chain;
            self.chains[need.at] += u32::from(chain);
            self.later[need.at] = self.later[need.at].with(need.to);
            let shows = if computes { whole(need.stale) } else { need.stale };
            stale = stale.with(shows);
            waits.push(Wait { pass: need.at as u32, from: need.from, to: need.to, stale: shows });
        }
        if unseen.1 != Stale::NONE {
            unseen.1 = if computes { whole(unseen.1) } else { unseen.1 };
            stale = stale.with(unseen.1);
            match waits.iter_mut().find(|wait| within(unseen.0, after(wait.to))) {
                Some(wait) => wait.stale = wait.stale.with(unseen.1),
                None => waits.push(Wait { pass: 0, from: Units::NONE, to: unseen.0, stale: unseen.1 }),
            }
        }
        if computes && guard.is_none() {
            let shown = stale.0 & SHADED.0 != 0;
            if shown {
                or(&mut fresh, &done);
            }
            if !chained || stale.0 & Stale::INDIRECT.0 != 0 {
                self.swept.iter_mut().for_each(|swept| or(swept, &done));
                if shown {
                    or(&mut self.clean, &done);
                }
                if stale.0 & Stale::INDIRECT.0 != 0 {
                    or(&mut self.fetched[fetcher], &done);
                }
            }
        }
        let quiet = self.quiet || guard.is_some();
        let fresh_start = quiet && node.kind == Kind::Compute && self.worked.iter().zip(&done).all(|(worked, done)| worked & !done == 0);
        self.quiet = quiet && node.kind == Kind::Wall;
        if node.kind != Kind::Wall {
            put(&mut self.worked, self.bits[at]);
        }
        self.known(at, &done, &partly);
        self.seen[self.bits[at] as usize * self.words..][..self.words].copy_from_slice(&fresh);
        (self.spare, self.partly, self.behind, self.fresh) = (done, partly, behind, fresh);
        self.turns.push(Turn {
            node: at as u32,
            guard,
            shows,
            fresh: fresh_start,
            crowded,
            waits,
            later: Units::NONE,
            chained: 0,
            kind: node.kind,
            units,
            made: node.made,
            marks: node.marks,
            steps: self.frame.steps(node),
        });
    }

    fn known(&mut self, at: usize, done: &[u64], partly: &[u64]) {
        let bit = self.bits[at];
        let own = bit as usize * self.words;
        self.early[own..][..self.words].copy_from_slice(done);
        let late = &mut self.late[own..][..self.words];
        late.copy_from_slice(done);
        or(late, partly);
        let units = self.frame.nodes[at].units;
        let ran = match self.ran.iter().position(|(held, _)| *held == units) {
            Some(ran) => ran,
            None => {
                self.ran.push((units, vec![0; self.words]));
                self.ran.len() - 1
            }
        };
        let ran = &mut self.ran[ran].1;
        or(ran, &self.late[own..][..self.words]);
        put(ran, bit);
    }
}

pub(super) fn plan(frame: &Frame, card: &Plan, passes: bool) -> Planned {
    let turns = arrange(frame, card);
    let (nodes, real) = (frame.nodes.len(), turns.len() + FIRST as usize);
    let words = real.div_ceil(64);
    let place = frame.dense.place.iter().map(|&at| if at == NOWHERE { NOWHERE } else { FIRST + at });
    let mut writer = Writer {
        frame,
        passes,
        bits: (0..FIRST).chain(place).collect(),
        words,
        pos: vec![0; nodes],
        early: vec![0; real * words],
        late: vec![0; real * words],
        front: vec![None; nodes],
        later: vec![Units::NONE; nodes],
        chains: vec![0; nodes],
        swept: vec![vec![0; words]; UNITS],
        clean: vec![0; words],
        seen: vec![0; real * words],
        fetched: [vec![0; words], vec![0; words]],
        held: vec![0; words],
        last: None,
        worked: vec![0; words],
        quiet: true,
        fresh: vec![0; words],
        ran: Vec::new(),
        turns: Vec::with_capacity(turns.len()),
        spare: vec![0; words],
        partly: vec![0; words],
        behind: vec![0; words],
        guarded: vec![0; words],
        open_meets: Vec::new(),
    };
    for at in turns {
        writer.turn((FIRST + at) as usize);
    }
    let Writer { mut turns, later, chains, late, swept, mut clean, mut fetched, bits, pos, .. } = writer;
    for turn in &mut turns {
        (turn.later, turn.chained) = (later[turn.node as usize], chains[turn.node as usize]);
    }
    let mut settled = vec![u64::MAX; words];
    swept.iter().for_each(|held| settled.iter_mut().zip(held).for_each(|(all, held)| *all &= held));
    fetched.iter_mut().chain([&mut clean]).for_each(|held| held.iter_mut().zip(&settled).for_each(|(held, all)| *held &= all));
    let mut every = vec![0; words];
    let mut covered = vec![0; words];
    let at = |turn: &Turn| bits[turn.node as usize];
    for turn in turns.iter().filter(|turn| turn.kind != Kind::Wall) {
        put(&mut every, at(turn));
        or(&mut covered, &late[at(turn) as usize * words..][..words]);
    }
    let last = |(_, turn): &(usize, &Turn)| has(&every, at(turn)) && !has(&covered, at(turn));
    let last = turns.iter().enumerate().filter(last).map(|(place, _)| place as u32).collect();
    let place = |node: u32| pos[node as usize].wrapping_sub(1);
    let runs: Vec<(u32, u32)> = frame.runs.iter().map(|&run| frame.ends(run)).map(|(first, last)| (place(first), place(last))).collect();
    let mut order: Vec<u32> = (0..runs.len() as u32).filter(|&run| runs[run as usize].1 != NOWHERE).collect();
    order.sort_by_key(|&run| runs[run as usize].1);
    let stops = |at: usize| {
        let turn = &turns[at];
        let joins = |turn: &Turn| turn.kind == Kind::Compute && within(turn.units, Units::COMPUTE.with(Units::FRONT));
        let chains = |from| within(from, Units::COMPUTE.with(Units::FRONT)) && turn.shows.0 & Stale::INDIRECT.0 == 0 && joins(turn) && joins(&turns[at - 1]);
        at == 0 || turn.guard.is_some_and(|from| !chains(from))
    };
    let places: Vec<u32> = (0..turns.len()).filter(|&at| stops(at)).map(|at| at as u32).collect();
    let mut next = places.iter().copied().peekable();
    let mut stopped = true;
    for (at, turn) in turns.iter_mut().enumerate() {
        let stops = next.next_if_eq(&(at as u32)).is_some();
        stopped = stops || stopped && turn.guard.is_none();
        turn.fresh &= stopped;
    }
    let places = in_waves().then_some(places);
    Planned {
        rests: AtomicU64::new(0),
        nodes: nodes as u32,
        places,
        runs,
        order,
        last,
        settled,
        clean,
        fetched,
        every,
        marks_late: passes && !frame.nodes.iter().any(|node| node.mark_read),
        bits: turns.iter().map(at).collect(),
        over: late,
        turns,
    }
}
