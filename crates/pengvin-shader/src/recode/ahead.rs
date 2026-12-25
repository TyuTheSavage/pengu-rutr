use std::collections::{BTreeMap, HashMap, HashSet};

use super::live::{self, Set};
use super::scalars::is_move;
use super::*;

pub(crate) const BROUGHT: &str = "loads brought ahead";

const MISS: i64 = 300;
const HIT: i64 = 50;
const TEXEL: i64 = 350;
const SAMPLE: i64 = 450;
const SHARED: i64 = 100;
const LINE: u32 = 64;
const DEEPEST: u16 = 6;
const MOST_BLOCKS: usize = 512;
const REGISTERS: usize = 256;
const LOAD: u16 = 0;
const BUFFER_LOAD: u16 = 8;
const TITLE_HIGH: u32 = 1 << 14 | crate::spirv::TITLE_HIGH_WORD;
const GET_MODE: u16 = 0x12;
const SET_MODE: u16 = 0x13;
const SET_MODE_VALUE: u16 = 0x15;

type Id = u32;
type Words = SmallVec<[Id; 8]>;

#[derive(Clone, PartialEq, Eq, Hash)]
enum Value {
    Word(u32),
    Given(u16),
    Unknown(u32, u32),
    Part(u32, u8),
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum Shape {
    Words(Words),
    Fixed(u64, u8),
}

#[derive(PartialEq, Eq, Hash)]
struct Form {
    format: u8,
    code: (u16, &'static str),
    extra: [u32; 3],
    defs: SmallVec<[(bool, u8); 3]>,
    args: SmallVec<[(bool, Shape); 4]>,
}

struct Step {
    inst: Inst,
    args: SmallVec<[Shape; 4]>,
    level: u16,
    load: bool,
}

impl Step {
    fn words(&self) -> impl Iterator<Item = Id> + '_ {
        self.args.iter().flat_map(|a| if let Shape::Words(w) = a { &w[..] } else { &[] }).copied()
    }

    fn base(&self) -> &[Id] {
        if let Shape::Words(w) = &self.args[0] { w } else { &[] }
    }

    fn offset(&self) -> u32 {
        self.inst.args[1..].iter().find_map(Arg::constant).unwrap_or(0)
    }

    fn slide(&self) -> Option<Id> {
        self.args[1..].iter().find_map(|a| if let Shape::Words(w) = a { Some(w[0]) } else { None })
    }

    fn bytes(&self) -> u32 {
        4 * u32::from(self.inst.defs[0].dwords())
    }
}

#[derive(Default)]
struct Values {
    list: Vec<Value>,
    places: HashMap<Value, Id>,
    level: Vec<Option<u16>>,
    steps: Vec<Step>,
    forms: HashMap<Form, u32>,
}

impl Values {
    fn read_once(&self) -> HashSet<Id> {
        let mut once = HashSet::new();
        let mut seen = HashSet::new();
        for id in self.steps.iter().flat_map(Step::words) {
            if seen.insert(id) {
                once.insert(id);
            } else {
                once.remove(&id);
            }
        }
        once
    }

    fn id(&mut self, value: Value) -> Id {
        if let Some(&id) = self.places.get(&value) {
            return id;
        }
        let level = match value {
            Value::Word(_) | Value::Given(_) => Some(0),
            Value::Unknown(..) => None,
            Value::Part(step, _) => Some(self.steps[step as usize].level),
        };
        let id = self.list.len() as Id;
        self.list.push(value.clone());
        self.level.push(level);
        self.places.insert(value, id);
        id
    }

    fn arg(&mut self, state: &[Id], a: &Arg) -> Option<Shape> {
        Some(match *a {
            Arg::Reg(r, n) if r < V0 => Shape::Words((r..r + u16::from(n)).map(|r| state[usize::from(r)]).collect()),
            Arg::Value(x, bytes) => Shape::Fixed(x, bytes),
            _ => return None,
        })
    }

    fn step(&mut self, state: &[Id], x: &Inst, reads: bool) -> Option<u32> {
        let scalar = x.format.scalar() && !matches!((x.format, x.code), (Format::Sopk, Code::Console(GET_MODE | SET_MODE | SET_MODE_VALUE)));
        let load = x.format == Format::Smem && reads && x.extra.0[1] == 0;
        if !scalar && !load {
            return None;
        }
        let args: SmallVec<[Shape; 4]> = x.args.iter().map(|a| self.arg(state, a)).collect::<Option<_>>()?;
        let mut level = 0;
        for a in &args {
            if let Shape::Words(w) = a {
                for &id in w {
                    level = level.max(self.level[id as usize]?);
                }
            }
        }
        let flag = |a: &Arg| a.sgpr() == Some(SCC);
        let form = Form {
            format: x.format as u8,
            code: match x.code {
                Code::Console(c) => (c, ""),
                Code::Card(name) => (u16::MAX, name),
            },
            extra: x.extra.0,
            defs: x.defs.iter().map(|d| (flag(d), d.dwords())).collect(),
            args: x.args.iter().map(flag).zip(args.iter().cloned()).collect(),
        };
        let next = self.steps.len() as u32;
        let step = *self.forms.entry(form).or_insert(next);
        if step == next {
            self.steps.push(Step { inst: x.clone(), args, level: level + u16::from(load), load });
        }
        Some(step)
    }

    fn follow(&mut self, state: &mut [Id], x: &Inst, place: u32, reads: bool) -> Option<u32> {
        if is_move(x) {
            let from: Words = match x.args[0] {
                Arg::Reg(r, n) if r < V0 => (r..r + u16::from(n)).map(|r| state[usize::from(r)]).collect(),
                Arg::Value(v, _) => (0..2).map(|w| self.id(Value::Word((v >> (32 * w)) as u32))).collect(),
                _ => (0..2).map(|w| self.id(Value::Unknown(place, w))).collect(),
            };
            let to = x.defs[0].sgprs();
            if to.contains(&EXEC) || to.contains(&(EXEC + 1)) {
                to.enumerate().for_each(|(q, r)| state[usize::from(r)] = self.id(Value::Unknown(place, q as u32)));
            } else {
                to.zip(from).for_each(|(r, id)| state[usize::from(r)] = id);
            }
            return None;
        }
        let step = self.step(state, x, reads);
        let mut word = 0u8;
        for d in &x.defs {
            for r in d.sgprs() {
                let own = !matches!(r, EXEC | 127);
                let value = match step.filter(|_| own) {
                    Some(step) => Value::Part(step, word),
                    None => Value::Unknown(place, word.into()),
                };
                state[usize::from(r)] = self.id(value);
                word += 1;
            }
        }
        step
    }
}

fn walk(blocks: &[Block], from: usize, without: Option<usize>, next: impl Fn(usize) -> SmallVec<[usize; 2]>) -> Vec<bool> {
    let mut seen = vec![false; blocks.len()];
    let mut list = vec![from];
    while let Some(b) = list.pop() {
        if Some(b) == without || std::mem::replace(&mut seen[b], true) {
            continue;
        }
        list.extend(next(b));
    }
    seen
}

fn forward(blocks: &[Block], b: usize) -> SmallVec<[usize; 2]> {
    SmallVec::from_slice(&blocks[b].next)
}

fn unskipped(blocks: &[Block], b: usize) -> SmallVec<[usize; 2]> {
    let mut next = forward(blocks, b);
    if let Some(x) = blocks[b].insts.last()
        && x.named("s_cbranch_execz")
        && let Some(to) = x.target
        && to > b
        && next.len() == 2
    {
        next.retain(|n| *n != to);
    }
    next
}

fn writes_memory(x: &Inst) -> bool {
    matches!(x.format, Format::Mubuf | Format::Mtbuf | Format::Mimg | Format::Global)
        && x.extra.0[1] & (STORE | ATOMIC) != 0
        && x.extra.0[1] & RING == 0
}

fn title_block(program: &Program<'_>) -> usize {
    match program.options.stage {
        ShaderStage::Vertex => 3,
        ShaderStage::Mesh if program.options.mesh_rows => 5,
        ShaderStage::Compute if program.options.dispatch_threads => 2,
        _ => 0,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Place {
    block: usize,
    index: usize,
}

struct Site {
    place: Place,
    step: u32,
    to: Arg,
}

struct Shaped {
    start: usize,
    inside: Vec<bool>,
    spine: Vec<usize>,
    sure: Vec<bool>,
    after: Vec<Vec<Set>>,
    late: Vec<Option<usize>>,
    reach: Vec<Vec<bool>>,
}

impl Shaped {
    fn of(program: &Program<'_>) -> Option<Self> {
        let blocks = &program.blocks;
        let start = title_block(program);
        if blocks.len() > MOST_BLOCKS || start >= blocks.len() {
            return None;
        }
        let next = |b: usize| forward(blocks, b);
        let around = walk(blocks, 0, Some(start), next);
        let inside: Vec<bool> = walk(blocks, start, None, next).iter().zip(&around).map(|(a, b)| *a && !*b).collect();
        if blocks.iter().enumerate().any(|(b, block)| inside[b] && block.next.contains(&start)) {
            return None;
        }
        let ends: Vec<usize> = (0..blocks.len()).filter(|&b| blocks[b].next.is_empty()).collect();
        let short = |b: usize| unskipped(blocks, b);
        let spine: Vec<usize> = (start..blocks.len())
            .filter(|&b| inside[b] && blocks[b].depth == 0)
            .filter(|&b| {
                let rest = walk(blocks, start, Some(b), short);
                !ends.iter().any(|&e| rest[e])
            })
            .collect();
        let mesh = program.options.stage == ShaderStage::Mesh;
        let passed = |b: usize| {
            let rest = walk(blocks, start, Some(b), next);
            !ends.iter().any(|&e| rest[e])
        };
        let sure = (0..blocks.len()).map(|b| if mesh { spine.contains(&b) } else { inside[b] && passed(b) }).collect();
        let lives = live::entries(blocks, live::back);
        let after = (0..blocks.len()).map(|b| live::after(&blocks[b].insts, live::exits(blocks, &lives, b), live::back)).collect();
        let reach: Vec<Vec<bool>> = (0..blocks.len()).map(|b| walk(blocks, b, None, next)).collect();
        let late = Self::late(blocks, &reach);
        Some(Self { start, inside, spine, sure, after, late, reach })
    }

    fn late(blocks: &[Block], reach: &[Vec<bool>]) -> Vec<Option<usize>> {
        let writes = blocks.iter().flat_map(|b| &b.insts).any(writes_memory);
        let orders = |x: &Inst| writes_memory(x) || writes && x.format == Format::Barrier && x.named("barrier");
        let mut late: Vec<Option<usize>> = blocks.iter().map(|b| b.insts.iter().position(orders)).collect();
        let sources: Vec<usize> = (0..blocks.len()).filter(|&b| late[b].is_some()).collect();
        for b in sources {
            for &n in &blocks[b].next {
                reach[n].iter().enumerate().filter(|r| *r.1).for_each(|(b, _)| late[b] = Some(0));
            }
        }
        late
    }

    fn before(&self, p: Place) -> &Set {
        &self.after[p.block][p.index]
    }
}

struct Found {
    values: Values,
    entry: Vec<Option<Vec<Id>>>,
    sites: Vec<Site>,
}

fn place_number(b: usize, i: usize) -> u32 {
    (b as u32) << 16 | i as u32
}

fn number(program: &Program<'_>, shaped: &Shaped) -> Found {
    let blocks = &program.blocks;
    let mut values = Values::default();
    let mut entry: Vec<Option<Vec<Id>>> = vec![None; blocks.len()];
    let start: Vec<Id> = (0..REGISTERS as u16)
        .map(|r| match r {
            0..EXEC => values.id(Value::Given(r)),
            _ => values.id(Value::Unknown(u32::MAX, r.into())),
        })
        .collect();
    entry[shaped.start] = Some(start);
    let reads = |b: usize, i: usize| shaped.late[b].is_none_or(|from| i < from);
    let mut again = true;
    while again {
        again = false;
        for b in (0..blocks.len()).filter(|&b| shaped.inside[b]) {
            let Some(mut state) = entry[b].clone() else { continue };
            for (i, x) in blocks[b].insts.iter().enumerate() {
                values.follow(&mut state, x, place_number(b, i), reads(b, i));
            }
            for &n in &blocks[b].next {
                match &mut entry[n] {
                    Some(had) => {
                        for (r, own) in had.iter_mut().enumerate() {
                            if *own != state[r] {
                                let mixed = values.id(Value::Unknown(place_number(n, 0xffff), r as u32));
                                again |= *own != mixed;
                                *own = mixed;
                            }
                        }
                    }
                    slot => {
                        *slot = Some(state.clone());
                        again = true;
                    }
                }
            }
        }
    }
    let mut sites = vec![];
    for b in (0..blocks.len()).filter(|&b| shaped.inside[b]) {
        let Some(mut state) = entry[b].clone() else { continue };
        for (i, x) in blocks[b].insts.iter().enumerate() {
            let step = values.follow(&mut state, x, place_number(b, i), reads(b, i));
            if let Some(step) = step.filter(|&step| values.steps[step as usize].load) {
                sites.push(Site { place: Place { block: b, index: i }, step, to: x.defs[0] });
            }
        }
    }
    Found { values, entry, sites }
}

fn state_at(program: &Program<'_>, shaped: &Shaped, found: &mut Found, p: Place) -> Vec<Id> {
    let mut state = found.entry[p.block].clone().expect("a block the title's start reaches");
    for (i, x) in program.blocks[p.block].insts[..p.index].iter().enumerate() {
        let reads = shaped.late[p.block].is_none_or(|from| i < from);
        found.values.follow(&mut state, x, place_number(p.block, i), reads);
    }
    state
}

fn trusted(shaped: &Shaped, found: &Found) -> Vec<bool> {
    let steps = &found.values.steps;
    let certain: HashSet<u32> = found.sites.iter().filter(|s| shaped.sure[s.place.block]).map(|s| s.step).collect();
    let buffers: HashSet<&[Id]> = certain.iter().map(|&s| steps[s as usize].base()).filter(|b| b.len() == 4).collect();
    let fixed = |id: Id| matches!(found.values.list[id as usize], Value::Word(w) if w & !TITLE_HIGH == 0);
    let mut good: Vec<bool> = steps
        .iter()
        .enumerate()
        .map(|(i, step)| !step.load || certain.contains(&(i as u32)) || step.base().len() == 2 && fixed(step.base()[1]) || buffers.contains(step.base()))
        .collect();
    for i in 0..steps.len() {
        let from = steps[i].words().all(|id| match found.values.list[id as usize] {
            Value::Part(step, _) => good[step as usize],
            _ => true,
        });
        good[i] &= from;
    }
    good
}

fn wait_of(x: &Inst, scalars: &[i64], vectors: &[i64], pending: i64, now: i64) -> i64 {
    let mut at = now;
    for a in x.defs.iter().chain(&x.args) {
        if a.sgprs().any(|r| scalars.get(usize::from(r)).is_some_and(|&t| t > now)) {
            at = at.max(pending);
        }
        at = a.vgprs().fold(at, |at, r| at.max(vectors[usize::from(r)]));
    }
    at
}

fn points(program: &Program<'_>, shaped: &Shaped, wanted: &HashMap<(usize, usize), u16>, deepest: u16) -> Vec<Place> {
    let first = Place { block: shaped.start, index: 0 };
    let mut list = vec![first];
    let mut done = vec![0, MISS];
    let mut now = 0;
    let mut pending = 0;
    let mut scalars = vec![0i64; REGISTERS];
    let mut vectors = vec![0i64; 1024];
    for &b in &shaped.spine {
        let insts = &program.blocks[b].insts;
        for (i, x) in insts.iter().enumerate() {
            let at = wait_of(x, &scalars, &vectors, pending, now);
            let ready = *done.last().expect("the first batch");
            let place = Place { block: b, index: i };
            if (list.len() as u16) < deepest && at >= ready && !shaped.before(place).has(SCC) && place != first {
                now = now.max(ready);
                list.push(place);
                done.push(now + MISS);
            }
            now = wait_of(x, &scalars, &vectors, pending, now) + 1;
            let took = match x.format {
                Format::Smem => {
                    let batch = wanted.get(&(b, i)).filter(|&&level| usize::from(level) <= list.len());
                    batch.map_or(MISS, |&level| (done[usize::from(level)] - now).max(HIT))
                }
                Format::Mubuf | Format::Mtbuf | Format::Global => TEXEL,
                Format::Mimg => SAMPLE,
                Format::Ds | Format::Barrier => SHARED,
                _ => 0,
            };
            if x.format == Format::Barrier {
                now += SHARED;
            }
            for d in &x.defs {
                for r in d.sgprs() {
                    scalars[usize::from(r)] = now + took;
                }
                for r in d.vgprs() {
                    vectors[usize::from(r)] = now + took;
                }
            }
            if x.format == Format::Smem {
                pending = pending.max(now + took);
            }
        }
    }
    list
}

struct Region {
    first: Place,
    last: Place,
    between: Vec<usize>,
}

fn region(shaped: &Shaped, from: Place, to: Place) -> Option<Region> {
    if from.block == to.block {
        return (from.index <= to.index).then(|| Region { first: from, last: to, between: vec![] });
    }
    if !shaped.reach[from.block][to.block] {
        return None;
    }
    let through = |b: usize| b != from.block && b != to.block && shaped.reach[from.block][b] && shaped.reach[b][to.block];
    Some(Region { first: from, last: to, between: (0..shaped.reach.len()).filter(|&b| through(b)).collect() })
}

impl Region {
    fn blocks(&self) -> impl Iterator<Item = usize> + '_ {
        [self.first.block, self.last.block].into_iter().chain(self.between.iter().copied())
    }

    fn insts<'a>(&'a self, blocks: &'a [Block]) -> impl Iterator<Item = &'a Inst> + 'a {
        let same = self.first.block == self.last.block;
        let head = &blocks[self.first.block].insts;
        let head = &head[self.first.index..if same { self.last.index } else { head.len() }];
        let tail = if same { &[][..] } else { &blocks[self.last.block].insts[..self.last.index] };
        head.iter().chain(tail).chain(self.between.iter().flat_map(|&b| &blocks[b].insts))
    }

    fn touched(&self, blocks: &[Block]) -> Set {
        let mut set = Set::default();
        for x in self.insts(blocks) {
            x.defs.iter().chain(&x.args).flat_map(Arg::sgprs).for_each(|r| set.put(r));
        }
        set
    }

    fn busy(&self, shaped: &Shaped, blocks: &[Block]) -> Set {
        let mut set = self.touched(blocks);
        set.join(shaped.before(self.first));
        set.join(shaped.before(self.last));
        for &b in &self.between {
            shaped.after[b].iter().for_each(|live| set.join(live));
        }
        if self.first.block != self.last.block {
            shaped.after[self.first.block][self.first.index..].iter().for_each(|live| set.join(live));
            shaped.after[self.last.block][..=self.last.index].iter().for_each(|live| set.join(live));
        } else {
            shaped.after[self.first.block][self.first.index..=self.last.index].iter().for_each(|live| set.join(live));
        }
        set
    }
}

#[derive(Clone)]
struct Kept {
    step: u32,
    from: usize,
    until: usize,
    register: u16,
}

struct Moved {
    site: usize,
    batch: usize,
}

#[derive(Default)]
struct Held {
    first: HashMap<Id, u16>,
    words: HashMap<u16, Id>,
}

impl Held {
    fn put(&mut self, r: u16, id: Id) {
        self.first.entry(id).or_insert(r);
        self.words.insert(r, id);
    }

    fn run(&self, words: &[Id]) -> Option<u16> {
        let align = alignment(words.len() as u16);
        let whole = |r: &u16| r % align == 0 && words.iter().zip(*r..).all(|(id, r)| self.words.get(&r) == Some(id));
        self.words.keys().copied().filter(whole).min()
    }
}

struct Batch<'a> {
    values: &'a Values,
    read_once: &'a HashSet<Id>,
    held: Held,
    runs: Vec<(u16, Words)>,
    made: HashMap<Id, u16>,
    free: Set,
    out: Vec<Inst>,
}

fn tied(x: &Inst) -> Option<usize> {
    let own = match (x.format, x.code) {
        (Format::Sopk, _) => true,
        (Format::Sop1, Code::Console(c)) => matches!(c, 5 | 6 | 27..=30),
        (Format::Sop1, Code::Card(name)) => name.starts_with("s_bitset") || name.starts_with("s_cmov"),
        _ => false,
    };
    if own { x.args.iter().position(|a| *a == x.defs[0]) } else { None }
}

fn alignment(count: u16) -> u16 {
    match count {
        1 => 1,
        2 => 2,
        _ => 4,
    }
}

fn pick(free: &Set, count: u16) -> Option<u16> {
    (0..=SGPRS - count).rev().filter(|r| r % alignment(count) == 0).find(|&r| (r..r + count).all(|q| free.has(q)))
}

impl Batch<'_> {
    fn take(&mut self, count: u16) -> Option<u16> {
        let first = pick(&self.free, count)?;
        (first..first + count).for_each(|r| self.free.cut(r));
        Some(first)
    }

    fn known(&self, id: Id) -> Option<Arg> {
        if let Value::Word(w) = self.values.list[id as usize] {
            return Some(k(w));
        }
        self.made.get(&id).or(self.held.first.get(&id)).map(|&r| s(r, 1))
    }

    fn short(x: u32) -> bool {
        (x as i32) >= -16 && (x as i32) <= 64
    }

    fn register(&mut self, id: Id) -> Option<Arg> {
        let a = self.word(id)?;
        if a.sgpr().is_some() {
            return Some(a);
        }
        let to = s(self.take(1)?, 1);
        self.out.push(mov(to, a));
        Some(to)
    }

    fn word(&mut self, id: Id) -> Option<Arg> {
        if let Some(a) = self.known(id) {
            return Some(a);
        }
        let Value::Part(step, _) = self.values.list[id as usize] else { return None };
        self.make(step, None)?;
        self.known(id)
    }

    fn shape(&mut self, shape: &Shape) -> Option<Arg> {
        match shape {
            Shape::Fixed(x, bytes) => Some(Arg::Value(*x, *bytes)),
            Shape::Words(w) if w.len() == 1 => match self.word(w[0])? {
                a if a.constant().is_some_and(|x| !Self::short(x)) => self.register(w[0]),
                a => Some(a),
            },
            Shape::Words(w) => self.run(w).map(|r| s(r, w.len() as u8)),
        }
    }

    fn make(&mut self, number: u32, to: Option<u16>) -> Option<()> {
        let values = self.values;
        let step = &values.steps[number as usize];
        if step.load {
            return None;
        }
        let mut args: SmallVec<[Arg; 8]> = SmallVec::new();
        let mut flag = None;
        let changed = tied(&step.inst);
        let mut to = to;
        for (i, (a, shape)) in step.inst.args.iter().zip(&step.args).enumerate() {
            if changed == Some(i)
                && let Shape::Words(w) = shape
                && let [id] = w[..]
                && self.read_once.contains(&id)
                && self.known(id).is_none()
                && let Value::Part(before, _) = values.list[id as usize]
                && values.steps[before as usize].inst.defs[0].dwords() == 1
            {
                self.make(before, to)?;
                let made = self.known(id)?;
                to = made.sgpr();
                args.push(made);
            } else if a.sgpr() == Some(SCC) {
                let Shape::Words(w) = shape else { return None };
                flag = Some(w[0]);
                args.push(*a);
            } else {
                args.push(self.shape(shape)?);
            }
        }
        if let Some(id) = flag {
            let Value::Part(from, _) = values.list[id as usize] else { return None };
            self.make(from, None)?;
        }
        let mut defs: SmallVec<[Arg; 3]> = SmallVec::new();
        let mut word = 0;
        for d in &step.inst.defs {
            if d.sgpr() == Some(SCC) {
                defs.push(*d);
                word += 1;
                continue;
            }
            let count = u16::from(d.dwords());
            let r = match to {
                Some(r) if count == 1 => r,
                _ => self.take(count)?,
            };
            for q in 0..count {
                if let Some(&id) = values.places.get(&Value::Part(number, word)) {
                    self.made.insert(id, r + q);
                }
                word += 1;
            }
            defs.push(s(r, d.dwords()));
        }
        if let Some(at) = changed
            && args[at] != defs[0]
        {
            self.out.push(mov(defs[0], args[at]));
            args[at] = defs[0];
        }
        self.out.push(Inst { defs, args, target: None, ..step.inst.clone() });
        Some(())
    }

    fn run(&mut self, words: &Words) -> Option<u16> {
        if let Some((r, _)) = self.runs.iter().find(|(_, own)| own == words) {
            return Some(*r);
        }
        if let Some(r) = self.held.run(words) {
            return Some(r);
        }
        let first = self.take(words.len() as u16)?;
        for (q, &id) in words.iter().enumerate() {
            let to = first + q as u16;
            match self.known(id) {
                Some(a) => self.out.push(mov(s(to, 1), a)),
                None => {
                    let Value::Part(step, _) = self.values.list[id as usize] else { return None };
                    let single = self.values.steps[step as usize].inst.defs[0].dwords() == 1;
                    self.make(step, single.then_some(to))?;
                    if !single {
                        let a = self.known(id)?;
                        self.out.push(mov(s(to, 1), a));
                    }
                }
            }
        }
        self.runs.push((first, words.clone()));
        Some(first)
    }

    fn address(&mut self, step: &Step) -> Option<SmallVec<[Arg; 8]>> {
        let slid = |shape: &Shape| if let Shape::Words(w) = shape { (w.len() == 1).then(|| w[0]) } else { None };
        step.args
            .iter()
            .map(|shape| match slid(shape) {
                Some(id) => self.register(id),
                None => self.shape(shape),
            })
            .collect()
    }

    fn load(&mut self, step: &Step, to: Arg) -> Option<()> {
        let args = self.address(step)?;
        self.out.push(Inst { defs: SmallVec::from_slice(&[to]), args, target: None, ..step.inst.clone() });
        Some(())
    }
}

fn lines(step: &Step) -> impl Iterator<Item = u32> {
    let (from, to) = (step.offset(), step.offset() + step.bytes());
    (from / LINE..=(to - 1) / LINE).map(move |line| (line * LINE).max(from))
}

struct Planner<'a, 'p> {
    program: &'a Program<'p>,
    shaped: &'a Shaped,
    values: &'a Values,
    read_once: &'a HashSet<Id>,
    sites: &'a [Site],
    points: &'a [Place],
    around: &'a [Vec<bool>],
    states: Vec<Vec<Id>>,
    taken: Vec<Set>,
    moved: Vec<Moved>,
    kept: Vec<Kept>,
}

impl Planner<'_, '_> {
    fn held(&self, batch: usize) -> Held {
        let live = self.shaped.before(self.points[batch]);
        let mut held = Held::default();
        (0..EXEC).filter(|&r| live.has(r)).for_each(|r| held.put(r, self.states[batch][usize::from(r)]));
        for m in self.moved.iter().filter(|m| m.batch < batch && self.waits(m, batch)) {
            let site = &self.sites[m.site];
            let first = site.to.sgpr().expect("a scalar register");
            self.parts(site.step).for_each(|(q, id)| held.put(first + q, id));
        }
        for own in self.kept.iter().filter(|own| own.from < batch && batch <= own.until) {
            self.parts(own.step).for_each(|(q, id)| held.put(own.register + q, id));
        }
        held
    }

    fn parts(&self, step: u32) -> impl Iterator<Item = (u16, Id)> + '_ {
        let count = self.values.steps[step as usize].inst.defs[0].dwords();
        (0..count).filter_map(move |q| self.values.places.get(&Value::Part(step, q)).map(|&id| (q.into(), id)))
    }

    fn waits(&self, m: &Moved, batch: usize) -> bool {
        let site = self.sites[m.site].place;
        region(self.shaped, self.points[batch], site).is_some()
    }

    fn needs(&self, id: Id, held: &Held, list: &mut Vec<u32>) -> bool {
        if held.first.contains_key(&id) {
            return true;
        }
        match self.values.list[id as usize] {
            Value::Word(_) => true,
            Value::Part(step, _) => {
                let own = &self.values.steps[step as usize];
                if own.load {
                    if !list.contains(&step) {
                        list.push(step);
                    }
                    return true;
                }
                own.words().collect::<Vec<_>>().into_iter().all(|id| self.needs(id, held, list))
            }
            _ => false,
        }
    }

    fn keep(&mut self, step: u32, until: usize) -> bool {
        let level = usize::from(self.values.steps[step as usize].level);
        if level == 0 || level > self.points.len() || level > until {
            return false;
        }
        let from = level - 1;
        // A load made where the program can pass by leaves its register unwritten on the other path.
        if from >= until || !self.leads(from, self.points[until]) {
            return false;
        }
        let blocks = &self.program.blocks;
        if let Some(at) = self.kept.iter().position(|own| own.step == step) {
            if self.kept[at].until >= until {
                return true;
            }
            let own = self.kept.remove(at);
            self.untake();
            if self.keep(step, until) {
                return true;
            }
            self.kept.push(own);
            self.untake();
            return false;
        }
        let Some(region) = region(self.shaped, self.points[from], self.points[until]) else { return false };
        let mut busy = region.busy(self.shaped, blocks);
        region.blocks().for_each(|b| busy.join(&self.taken[b]));
        let mut free = Set::default();
        (0..SGPRS).filter(|&r| !busy.has(r)).for_each(|r| free.put(r));
        let own = &self.values.steps[step as usize];
        let Some(register) = pick(&free, own.inst.defs[0].dwords().into()) else { return false };
        self.kept.push(Kept { step, from, until, register });
        self.untake();
        let held = self.held(from);
        let mut list = vec![];
        let enough = own.words().collect::<Vec<_>>().into_iter().all(|id| self.needs(id, &held, &mut list));
        if !enough || !list.into_iter().all(|step| self.keep(step, from)) {
            self.kept.retain(|own| own.step != step);
            self.untake();
            return false;
        }
        true
    }

    fn untake(&mut self) {
        let blocks = &self.program.blocks;
        let mut taken = vec![Set::default(); blocks.len()];
        let mut mark = |region: Option<Region>, first: u16, count: u8| {
            for b in region.iter().flat_map(|r| r.blocks().collect::<Vec<_>>()) {
                (first..first + u16::from(count)).for_each(|r| taken[b].put(r));
            }
        };
        for m in &self.moved {
            let site = &self.sites[m.site];
            mark(region(self.shaped, self.points[m.batch], site.place), site.to.sgpr().expect("a scalar register"), site.to.dwords());
        }
        for own in &self.kept {
            let count = self.values.steps[own.step as usize].inst.defs[0].dwords();
            mark(region(self.shaped, self.points[own.from], self.points[own.until]), own.register, count);
        }
        self.taken = taken;
    }

    fn reachable(&mut self, step: u32, batch: usize) -> bool {
        let had = self.kept.clone();
        let held = self.held(batch);
        let mut list = vec![];
        let words: Vec<Id> = self.values.steps[step as usize].words().collect();
        let enough = words.into_iter().all(|id| self.needs(id, &held, &mut list));
        if enough && list.into_iter().all(|step| self.keep(step, batch)) {
            return true;
        }
        self.kept = had;
        self.untake();
        false
    }

    fn movable(&self, at: usize, batch: usize) -> bool {
        let site = &self.sites[at];
        let blocks = &self.program.blocks;
        let point = self.points[batch];
        let Some(first) = site.to.sgpr() else { return false };
        let count = u16::from(site.to.dwords());
        if first + count > SGPRS || blocks[site.place.block].depth != 0 || !self.leads(batch, site.place) {
            return false;
        }
        let Some(region) = region(self.shaped, point, site.place) else { return false };
        let touched = region.touched(blocks);
        let live = self.shaped.before(point);
        let clear = |r: u16| !touched.has(r) && !live.has(r) && !region.blocks().any(|b| self.taken[b].has(r));
        (first..first + count).all(clear)
    }

    fn leads(&self, batch: usize, site: Place) -> bool {
        let point = self.points[batch];
        if point.block == site.block { point.index <= site.index } else { !self.around[batch][site.block] }
    }

    fn write(&self, batch: usize, touches: &[u32]) -> Option<Vec<Inst>> {
        let point = self.points[batch];
        let blocks = &self.program.blocks;
        let live = self.shaped.before(point);
        let mut free = Set::default();
        let ahead = match self.points.get(batch + 1) {
            Some(&next) => region(self.shaped, point, next).map_or(Set::ALL, |r| r.touched(blocks)),
            None => Set::default(),
        };
        let open = |r: u16| !live.has(r) && !self.taken[point.block].has(r);
        (0..SGPRS).filter(|&r| open(r)).for_each(|r| free.put(r));
        for m in self.moved.iter().filter(|m| m.batch == batch) {
            self.sites[m.site].to.sgprs().for_each(|r| free.cut(r));
        }
        let mut writer = Batch { values: self.values, read_once: self.read_once, held: self.held(batch), runs: vec![], made: HashMap::new(), free, out: vec![] };
        let own: Vec<(u32, Arg)> = self
            .kept
            .iter()
            .filter(|own| own.from == batch)
            .map(|own| (own.step, s(own.register, self.values.steps[own.step as usize].inst.defs[0].dwords())))
            .chain(self.moved.iter().filter(|m| m.batch == batch).map(|m| (self.sites[m.site].step, self.sites[m.site].to)))
            .collect();
        let mut loads = vec![];
        for (step, to) in own {
            writer.load(&self.values.steps[step as usize], to)?;
            loads.push(writer.out.pop()?);
        }
        let mut seen: HashSet<(Words, Option<Id>, u32)> = HashSet::new();
        for &step in touches {
            let step = &self.values.steps[step as usize];
            let marks: Vec<u32> = lines(step).filter(|at| seen.insert((step.base().into(), step.slide(), at / LINE))).collect();
            if marks.is_empty() {
                continue;
            }
            let (had, spare, length, runs) = (writer.made.clone(), writer.free, writer.out.len(), writer.runs.len());
            let Some(args) = writer.address(step) else {
                (writer.made, writer.free) = (had, spare);
                writer.out.truncate(length);
                writer.runs.truncate(runs);
                continue;
            };
            for at in marks {
                let quiet = (0..SGPRS).rev().find(|&r| writer.free.has(r) && !ahead.has(r));
                let Some(to) = quiet.or_else(|| pick(&writer.free, 1)) else { break };
                writer.free.cut(to);
                let code = if step.base().len() == 4 { BUFFER_LOAD } else { LOAD };
                let mut list: SmallVec<[Arg; 8]> = SmallVec::from_slice(&[args[0], k(at)]);
                list.extend(args[1..].iter().filter(|a| a.sgpr().is_some()).copied());
                loads.push(Inst::new(Format::Smem, Code::Console(code), &[s(to, 1)], &list));
            }
        }
        writer.out.extend(loads);
        let at = blocks[point.block].insts.get(point.index).map_or(0, |x| x.at);
        Some(writer.out.into_iter().map(|x| x.at(at)).collect())
    }
}

pub(crate) fn early(program: &mut Program<'_>) {
    let Some(shaped) = Shaped::of(program) else { return };
    let mut found = number(program, &shaped);
    let good = trusted(&shaped, &found);
    let wanted: Vec<usize> = (0..found.sites.len())
        .filter(|&i| {
            let step = found.sites[i].step as usize;
            good[step] && found.values.steps[step].level <= DEEPEST
        })
        .collect();
    let heights: Vec<u16> = found.sites.iter().map(|site| found.values.steps[site.step as usize].level).collect();
    let level = |i: usize| heights[i];
    let Some(deepest) = wanted.iter().map(|&i| level(i)).max() else { return };
    let levels: HashMap<(usize, usize), u16> =
        wanted.iter().map(|&i| ((found.sites[i].place.block, found.sites[i].place.index), level(i))).collect();
    let points = points(program, &shaped, &levels, deepest);
    let states: Vec<Vec<Id>> = points.iter().map(|&p| state_at(program, &shaped, &mut found, p)).collect();
    let blocks = &program.blocks;
    let around: Vec<Vec<bool>> = points.iter().map(|p| walk(blocks, shaped.start, Some(p.block), |b| forward(blocks, b))).collect();
    let read_once = found.values.read_once();
    let (moved, texts) = {
        let mut planner = Planner {
            program,
            shaped: &shaped,
            values: &found.values,
            read_once: &read_once,
            sites: &found.sites,
            points: &points,
            around: &around,
            states,
            taken: vec![Set::default(); program.blocks.len()],
            moved: vec![],
            kept: vec![],
        };
        let mut touches: Vec<Vec<u32>> = vec![vec![]; points.len()];
        for batch in 0..points.len() {
            for &i in wanted.iter().filter(|&&i| usize::from(level(i)) == batch + 1) {
                let site = &found.sites[i];
                if !planner.leads(batch, site.place) || !planner.reachable(site.step, batch) {
                    continue;
                }
                if planner.movable(i, batch) {
                    planner.moved.push(Moved { site: i, batch });
                    planner.untake();
                } else if site.place.block != points[batch].block {
                    touches[batch].push(site.step);
                }
            }
        }
        let mut texts = vec![];
        for (batch, touches) in touches.iter().enumerate() {
            let Some(text) = planner.write(batch, touches) else { return };
            texts.push(text);
        }
        (planner.moved.iter().map(|m| found.sites[m.site].place).collect::<Vec<_>>(), texts)
    };
    let mut added: BTreeMap<(usize, usize), Vec<Inst>> = BTreeMap::new();
    let mut count = 0;
    for (p, text) in points.iter().zip(texts) {
        count += text.iter().filter(|x| x.format == Format::Smem).count();
        added.entry((p.block, p.index)).or_default().extend(text);
    }
    for b in 0..program.blocks.len() {
        if !moved.iter().any(|p| p.block == b) && !added.keys().any(|p| p.0 == b) {
            continue;
        }
        let insts = std::mem::take(&mut program.blocks[b].insts);
        let end = insts.len();
        let mut out = Vec::with_capacity(end);
        for (i, x) in insts.into_iter().enumerate() {
            out.extend(added.remove(&(b, i)).unwrap_or_default());
            if !moved.contains(&Place { block: b, index: i }) {
                out.push(x);
            }
        }
        out.extend(added.remove(&(b, end)).unwrap_or_default());
        program.blocks[b].insts = out;
    }
    debug_assert!(added.is_empty(), "loads brought ahead to a place no block has");
    if count > 0 {
        *program.notes.entry(BROUGHT).or_default() += count;
    }
    program.mark_taken();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spirv::Target;

    #[test]
    fn no_load_brought_ahead_reads_a_register_a_skipped_block_would_have_written() {
        let code: Vec<u8> = [
            0xf408_0200, 0xfa00_0000, // s_load_dwordx4 s[8:11], s[0:1], 0
            0xbf88_0001, // s_cbranch_execz over the next instruction
            0xbe94_0308, // s_mov_b32 s20, s8
            0xf408_0604, 0xfa00_0040, // s_load_dwordx4 s[24:27], s[8:9], 0x40
            0xbe95_0318, // s_mov_b32 s21, s24
            0xf408_0304, 0xfa00_0000, // s_load_dwordx4 s[12:15], s[8:9], 0
            0xf408_0406, 0xfa00_0000, // s_load_dwordx4 s[16:19], s[12:13], 0
            0xbefc_0310, // s_mov_b32 m0, s16
            0xbf81_0000u32, // s_endpgm
        ]
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .collect();
        let options = ShaderOptions {
            stage: ShaderStage::Compute,
            user_sgpr_count: 2,
            target: Target { gfx: crate::HostGfx::Gfx12, recode: true, ..Target::default() },
            ..ShaderOptions::default()
        };
        let decoded = gfx10::decode(&code).unwrap();
        let mut program = flow::arrange(Card::Rdna4, &code, &options, &decoded).unwrap();
        let given = live::entries(&program.blocks, live::back)[0];

        early(&mut program);

        assert!(program.notes.contains_key(BROUGHT), "a load was brought ahead");
        assert_eq!(live::entries(&program.blocks, live::back)[0], given, "the registers read before any write");
    }
}
