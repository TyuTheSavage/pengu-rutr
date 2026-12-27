use super::super::ops::*;
use super::cost::{self, Reach};
use super::know::{Facts, Level, Levels};
use super::num::Num;
use super::tree::{Alias, Shape};
use super::*;

const MEMORY: usize = 0;
const SHARED: usize = 1;
const PRIVATE: usize = 2;
const LANES: usize = 3;

enum Undo {
    Truth(Val),
    Fact(Val, Bits, Num),
}

type Word = (u32, Val, Val, Val, u64, u32);

const CHAIN: usize = 8;

#[derive(Clone, Copy)]
struct Join {
    ends: [[u32; 4]; 2],
    after: [u32; 4],
}

pub(super) struct Tidy<'a> {
    pub(super) g: &'a mut Graph,
    shape: Shape,
    alias: Alias,
    pub(super) facts: Facts,
    levels: Levels,
    table: Map<u64, Ins>,
    words: Map<Word, Val>,
    older: Vec<Ins>,
    elder: Map<Val, Val>,
    joins: Map<Blk, Join>,
    truth: Vec<u8>,
    undo: Vec<Undo>,
    list: Vec<Ins>,
    at: Blk,
    origin: Ins,
    epoch: [u32; 4],
    clock: u32,
    crowd: u32,
    crowds: Map<Ins, u32>,
    writes: Vec<[bool; 4]>,
    fixed: Set<u32>,
    gates: Map<Blk, (Blk, Val)>,
    next: Vec<(Blk, u32)>,
    pub(super) changed: usize,
    depth: u32,
}

pub(super) fn tidy(g: &mut Graph) -> usize {
    let shape = Shape::new(g);
    let facts = Facts::new(g);
    let levels = Levels::new(g, &shape);
    let mut stored = Set::default();
    for &b in &shape.order {
        for &i in &g.blocks[b as usize].insts {
            if matches!(g.inst(i).op, Op::VarStore | Op::VarAtomic)
                && let Info::Var { var, .. } = g.info_of(i)
            {
                stored.insert(*var);
            }
        }
    }
    let fixed = g.vars.iter().filter(|v| v.local && !stored.contains(&v.id)).map(|v| v.id).collect();
    let alias = Alias::new(g);
    let mut next = vec![(NONE, 0); g.blocks.len()];
    for &b in &shape.order {
        if know::phis(g, b).next().is_some() {
            for (k, &p) in g.blocks[b as usize].preds.iter().enumerate() {
                next[p as usize] = (b, k as u32);
            }
        }
    }
    let truth = vec![0; g.defs.len()];
    let writes = vec![[false; 4]; g.loops.len()];
    let mut t = Tidy {
        g,
        shape,
        alias,
        facts,
        levels,
        table: Map::default(),
        words: Map::default(),
        older: Vec::new(),
        elder: Map::default(),
        joins: Map::default(),
        truth,
        undo: Vec::new(),
        list: Vec::new(),
        at: 0,
        origin: NONE,
        epoch: [0; 4],
        clock: 1,
        crowd: 0,
        crowds: Map::default(),
        writes,
        fixed,
        gates: Map::default(),
        next,
        changed: 0,
        depth: 0,
    };
    let body = std::mem::take(&mut t.g.body);
    t.loops(&body);
    t.region(&body, false);
    t.g.body = body;
    let mut alias = t.alias;
    let changed = t.changed;
    alias.apply(g);
    g.sweep();
    changed
}

pub(super) fn memory(g: &Graph, i: Ins) -> [bool; 4] {
    let mut w = [false; 4];
    let inst = g.inst(i);
    let class = |v: u32| match g.var(v).class {
        SC_WORKGROUP | SC_TASK_PAYLOAD_WORKGROUP_EXT => Some(SHARED),
        SC_FUNCTION => Some(PRIVATE),
        _ => None,
    };
    match (inst.op, g.info_of(i)) {
        (Op::Read, Info::Read { kind: Kind::Coherent, .. }) => w[MEMORY] = true,
        (Op::Write, Info::Read { kind, .. }) => w[if *kind == Kind::Shared { SHARED } else { MEMORY }] = true,
        (Op::Store | Op::Atomic | Op::ImageStore | Op::ImageAtomic, _) => w[MEMORY] = true,
        (Op::Load, Info::Global { access, .. }) if access & (MEM_ACCESS_VOLATILE | MEM_ACCESS_MAKE_POINTER_VISIBLE) != 0 => w[MEMORY] = true,
        (Op::VarStore | Op::VarAtomic, Info::Var { var, .. }) => {
            if let Some(c) = class(*var) {
                w[c] = true;
            }
        }
        (Op::Barrier | Op::MemoryBarrier | Op::WaveBarrier, _) => {
            w[MEMORY] = true;
            w[SHARED] = true;
        }
        (Op::Demote, _) => w[LANES] = true,
        _ => {}
    }
    w
}

impl Tidy<'_> {
    fn loops(&mut self, region: &[Node]) -> [bool; 4] {
        let mut all = [false; 4];
        for node in region {
            let mut some = [false; 4];
            match *node {
                Node::Block(b) => {
                    for &i in &self.g.blocks[b as usize].insts {
                        let w = memory(self.g, i);
                        for k in 0..4 {
                            some[k] |= w[k];
                        }
                    }
                }
                Node::If(i) => {
                    let arms = std::mem::take(&mut self.g.ifs[i as usize].arms);
                    for arm in &arms {
                        let w = self.loops(arm);
                        for k in 0..4 {
                            some[k] |= w[k];
                        }
                    }
                    self.g.ifs[i as usize].arms = arms;
                }
                Node::Loop(l) => {
                    let body = std::mem::take(&mut self.g.loops[l as usize].body);
                    some = self.loops(&body);
                    self.g.loops[l as usize].body = body;
                    self.writes[l as usize] = some;
                }
            }
            for k in 0..4 {
                all[k] |= some[k];
            }
        }
        all
    }

    fn tick(&mut self, which: [bool; 4]) {
        for (k, &w) in which.iter().enumerate() {
            if w {
                self.clock += 1;
                self.epoch[k] = self.clock;
            }
        }
    }

    fn region(&mut self, region: &[Node], round: bool) {
        let mark = self.undo.len();
        for (k, node) in region.iter().enumerate() {
            match *node {
                Node::Block(b) => {
                    self.block(b, round && k == 0);
                    self.pass_on(b);
                }
                Node::If(i) => self.branch(i, Graph::first(&region[k + 1..])),
                Node::Loop(l) => {
                    self.tick(self.writes[l as usize]);
                    let body = std::mem::take(&mut self.g.loops[l as usize].body);
                    let outer = self.crowd;
                    self.clock += 1;
                    self.crowd = self.clock;
                    self.region(&body, true);
                    self.crowd = if leaves(self.g, &body, true) { self.clock + 1 } else { outer };
                    self.clock += 1;
                    self.g.loops[l as usize].body = body;
                    self.tick(self.writes[l as usize]);
                }
            }
        }
        self.forget(mark);
    }

    fn branch(&mut self, i: u32, join: Blk) {
        let cond = self.pick(self.g.ifs[i as usize].cond);
        if cond != self.g.ifs[i as usize].cond {
            self.g.ifs[i as usize].cond = cond;
            self.changed += 1;
        }
        let arms = std::mem::take(&mut self.g.ifs[i as usize].arms);
        let together = self.levels.at(self.g, self.g.ifs[i as usize].cond, self.at) <= Level::Warp;
        let (epoch, crowd, head) = (self.epoch, self.crowd, self.at);
        let mut ends = [epoch; 2];
        let mut crowds = [crowd; 2];
        for (side, arm) in arms.iter().enumerate() {
            self.epoch = epoch;
            self.crowd = crowd;
            if !together {
                self.clock += 1;
                self.crowd = self.clock;
            }
            let mark = self.undo.len();
            self.assume(cond, side == 0);
            self.region(arm, false);
            self.forget(mark);
            ends[side] = self.epoch;
            crowds[side] = self.crowd;
        }
        let falls = [0, 1].map(|s| self.falls(&arms[s]));
        self.crowd = crowd;
        let lost = if together {
            (0..2).any(|s| falls[s] && crowds[s] != crowd)
        } else {
            arms.iter().any(|a| leaves(self.g, a, false))
        };
        if lost {
            self.clock += 1;
            self.crowd = self.clock;
        }
        for c in 0..4 {
            self.epoch[c] = match falls {
                [true, false] => ends[0][c],
                [false, true] => ends[1][c],
                _ if ends[0][c] == ends[1][c] => ends[0][c],
                _ => {
                    self.clock += 1;
                    self.clock
                }
            };
        }
        self.g.ifs[i as usize].arms = arms;
        if falls == [true; 2] {
            self.gates.insert(join, (head, cond));
            self.joins.insert(join, Join { ends, after: self.epoch });
        }
        match falls {
            [true, false] => self.assume(cond, true),
            [false, true] => self.assume(cond, false),
            _ => {}
        }
    }

    fn falls(&self, region: &[Node]) -> bool {
        let last = Graph::last(region);
        let block = &self.g.blocks[last as usize];
        block.jump == Jump::Next && (self.shape.reachable(last))
    }

    fn forget(&mut self, mark: usize) {
        while self.undo.len() > mark {
            match self.undo.pop().unwrap() {
                Undo::Truth(v) => self.truth[v as usize] = 0,
                Undo::Fact(v, b, n) => {
                    self.facts.bits[v as usize] = b;
                    self.facts.nums[v as usize] = n;
                }
            }
        }
    }

    fn narrow(&mut self, v: Val, b: Bits) {
        let old = self.facts.bits[v as usize];
        let new = old.meet(b);
        if new != old && self.g.op(v) != Op::Const {
            let num = self.facts.nums[v as usize];
            self.undo.push(Undo::Fact(v, old, num));
            self.facts.bits[v as usize] = new;
            self.facts.nums[v as usize] = num::seen(num, new, self.g.bits(v));
            match self.g.op(v) {
                Op::Zext => self.narrow(self.g.operands(v)[0], new),
                Op::Add => {
                    let &[x, k] = self.g.operands(v) else { return };
                    let bits = self.g.bits(v);
                    if let Some(k) = self.g.value(k)
                        && self.facts.bits[x as usize].hi <= mask(bits) - k
                    {
                        self.narrow(x, Bits::between(new.lo.saturating_sub(k), new.hi.saturating_sub(k)));
                    }
                }
                _ => {}
            }
        }
    }

    fn assume(&mut self, v: Val, truth: bool) {
        let v = self.alias.of(v);
        if self.g.op(v) == Op::Const || self.truth[v as usize] != 0 {
            return;
        }
        self.truth[v as usize] = 1 + u8::from(truth);
        self.undo.push(Undo::Truth(v));
        let args = self.g.operands(v).to_vec();
        match (self.g.op(v), truth) {
            (Op::Not, _) => self.assume(args[0], !truth),
            (Op::And, true) | (Op::Or, false) => {
                self.assume(args[0], truth);
                self.assume(args[1], truth);
            }
            (Op::Eq, true) | (Op::Ne, false) => {
                let (a, b) = (self.facts.bits[args[0] as usize], self.facts.bits[args[1] as usize]);
                self.narrow(args[0], b);
                self.narrow(args[1], a);
            }
            (Op::Eq, false) | (Op::Ne, true) => {
                for (x, y) in [(args[0], args[1]), (args[1], args[0])] {
                    if let Some(k) = self.g.value(y) {
                        let b = self.facts.bits[x as usize];
                        if b.lo == k && k < b.hi {
                            self.narrow(x, Bits::between(k + 1, b.hi));
                        } else if b.hi == k && k > b.lo {
                            self.narrow(x, Bits::between(b.lo, k - 1));
                        }
                    }
                }
            }
            (Op::LtU, true) | (Op::GeU, false) => {
                let (a, b) = (self.facts.bits[args[0] as usize], self.facts.bits[args[1] as usize]);
                if b.hi > 0 {
                    self.narrow(args[0], Bits::between(0, b.hi - 1));
                }
                if a.lo < u64::MAX {
                    self.narrow(args[1], Bits::between(a.lo + 1, u64::MAX));
                }
            }
            (Op::LtU, false) | (Op::GeU, true) => {
                let (a, b) = (self.facts.bits[args[0] as usize], self.facts.bits[args[1] as usize]);
                self.narrow(args[0], Bits::between(b.lo, u64::MAX));
                self.narrow(args[1], Bits::between(0, a.hi));
            }
            (Op::FLt | Op::FGe | Op::FEq, true) => {
                let (a, b) = (self.facts.nums[args[0] as usize], self.facts.nums[args[1] as usize]);
                let sane = |n: Num| Num { nan: false, ..n };
                let (mut x, mut y) = (sane(a), sane(b));
                if !a.tiny && !b.tiny {
                    match self.g.op(v) {
                        Op::FLt => {
                            x.hi = x.hi.min(b.hi);
                            y.lo = y.lo.max(a.lo);
                        }
                        Op::FGe => {
                            x.lo = x.lo.max(b.lo);
                            y.hi = y.hi.min(a.hi);
                        }
                        _ => {}
                    }
                }
                self.limit(args[0], x);
                self.limit(args[1], y);
            }
            (Op::FNe, false) if args[0] == args[1] => {
                let n = self.facts.nums[args[0] as usize];
                self.limit(args[0], Num { nan: false, ..n });
            }
            _ => {}
        }
    }

    fn limit(&mut self, v: Val, n: Num) {
        if self.g.op(v) == Op::Const || n.lo > n.hi {
            return;
        }
        let i = v as usize;
        self.undo.push(Undo::Fact(v, self.facts.bits[i], self.facts.nums[i]));
        self.facts.nums[i] = n;
    }

    fn known(&self, v: Val) -> Option<bool> {
        match self.truth[v as usize] {
            0 => self.facts.bits[v as usize].constant().map(|v| v != 0),
            t => Some(t == 2),
        }
    }

    pub(super) fn pick(&mut self, v: Val) -> Val {
        let mut v = self.alias.of(v);
        for _ in 0..32 {
            if self.g.op(v) == Op::Const {
                return v;
            }
            let bits = self.g.bits(v);
            if bits == 1 && self.truth[v as usize] != 0 {
                return self.k(1, u64::from(self.truth[v as usize] - 1));
            }
            if let Some(k) = self.facts.bits[v as usize].constant() {
                return self.k(bits, k);
            }
            let next = match self.g.op(v) {
                Op::Select => {
                    let &[c, a, b] = self.g.operands(v) else { unreachable!() };
                    match self.known(c) {
                        Some(true) => a,
                        Some(false) => b,
                        None => return v,
                    }
                }
                Op::And | Op::Or if bits == 1 && !self.undo.is_empty() => {
                    let &[a, b] = self.g.operands(v) else { unreachable!() };
                    let neutral = self.g.op(v) == Op::And;
                    match (self.known(a), self.known(b)) {
                        (Some(x), _) if x == neutral => b,
                        (_, Some(x)) if x == neutral => a,
                        (None, None) => return v,
                        _ => return self.k(1, u64::from(!neutral)),
                    }
                }
                _ => return v,
            };
            v = self.alias.of(next);
        }
        v
    }

    pub(super) fn k(&mut self, bits: u8, v: u64) -> Val {
        let v = self.g.konst(bits, v);
        self.grow();
        v
    }

    fn grow(&mut self) {
        self.facts.grow(self.g);
        self.levels.grow(self.g);
        self.alias.grow(self.g);
        self.truth.resize(self.g.defs.len(), 0);
    }

    pub(super) fn even(&self, v: Val) -> bool {
        self.levels.at(self.g, v, self.at) <= Level::Warp
    }

    fn file(&mut self, key: u64, i: Ins) {
        if let Some(old) = self.table.insert(key, i) {
            if self.older.len() < self.g.insts.len() {
                self.older.resize(self.g.insts.len(), NONE);
            }
            self.older[i as usize] = old;
        }
    }

    fn word(&self, key: &Word, at: Blk) -> Option<Val> {
        let mut v = *self.words.get(key)?;
        for _ in 0..CHAIN {
            if self.shape.dominates(self.g.def(v).block, at) {
                return Some(v);
            }
            v = *self.elder.get(&v)?;
        }
        None
    }

    fn across(&self, v: Val, side: usize, depth: u32) -> Option<Val> {
        let v = self.alias.peek(v);
        let i = self.g.source(v);
        let inst = *self.g.inst(i);
        if inst.block != self.at {
            return Some(v);
        }
        if inst.op == Op::Phi {
            return Some(self.alias.peek(self.g.args(i)[side]));
        }
        if depth == 0 || !inst.op.pure() {
            return None;
        }
        let args: Option<Vec<Val>> = self.g.args(i).iter().map(|&a| self.across(a, side, depth - 1)).collect();
        let mut args = args?;
        self.rest(inst.op, &mut args);
        let pred = self.g.blocks[self.at as usize].preds[side];
        let old = self.seek(&inst, &args, 0, pred)?;
        Some(self.g.inst(old).out)
    }

    fn carry(&mut self, v: Val, side: usize, depth: u32) -> Option<Val> {
        if let Some(v) = self.across(v, side, depth) {
            return Some(v);
        }
        let v = self.alias.of(v);
        let i = self.g.source(v);
        let inst = *self.g.inst(i);
        if depth == 0 || !inst.op.pure() {
            return None;
        }
        let args = self.g.args(i).to_vec();
        let mut new = Vec::with_capacity(args.len());
        for a in args {
            new.push(self.carry(a, side, depth - 1)?);
        }
        self.rest(inst.op, &mut new);
        let copy = self.plant(&inst, &new, side);
        Some(self.g.inst(copy).out)
    }

    fn plant(&mut self, inst: &Inst, args: &[Val], side: usize) -> Ins {
        let pred = self.g.blocks[self.at as usize].preds[side];
        let copy = self.g.make(inst.op, inst.bits, inst.n, args, inst.info, inst.flags);
        self.g.append(pred, copy);
        let out = self.g.inst(copy).out;
        for k in 0..Val::from(inst.n) {
            if let Some(list) = self.g.hints.get(&(inst.out + k)) {
                let list = list.iter().copied().filter(|h| matches!(h, Hint::Immutable)).collect();
                self.g.hints.insert(out + k, list);
            }
        }
        self.grow();
        self.facts.learn(self.g, copy);
        self.changed += 1;
        copy
    }

    fn rest(&self, op: Op, args: &mut [Val]) {
        if op.commutes() && self.rank(args[0]) > self.rank(args[1]) {
            args.swap(0, 1);
        }
    }

    fn meet(&mut self, bits: u8, args: [Val; 2]) -> Val {
        if args[0] == args[1] {
            return args[0];
        }
        let i = self.g.make(Op::Phi, bits, 1, &args, 0, 0);
        self.g.insts[i as usize].block = self.at;
        self.grow();
        self.facts.learn(self.g, i);
        self.list.push(i);
        self.changed += 1;
        self.g.inst(i).out
    }

    fn since(&self, class: Option<usize>) -> Option<[u32; 2]> {
        let join = self.joins.get(&self.at)?;
        let Some(c) = class else { return Some([0; 2]) };
        (self.epoch[c] == join.after[c]).then(|| [join.ends[0][c], join.ends[1][c]])
    }

    fn bridge(&mut self, i: Ins, args: &[Val], class: Option<usize>) -> Option<Vec<Val>> {
        let epochs = self.since(class)?;
        let inst = *self.g.inst(i);
        let price = cost::of(self.g, i);
        if price < 2 || cost::reach(self.g, i) == Reach::Group {
            return None;
        }
        let mut found = [None; 2];
        for side in 0..2 {
            let new: Option<Vec<Val>> = args.iter().map(|&v| self.across(v, side, 3)).collect();
            if let Some(mut new) = new {
                self.rest(inst.op, &mut new);
                let pred = self.g.blocks[self.at as usize].preds[side];
                found[side] = self.seek(&inst, &new, epochs[side], pred);
            }
        }
        let missing = match found {
            [None, None] => return None,
            [Some(_), Some(_)] => None,
            _ if price < 4 => return None,
            _ => Some(usize::from(found[0].is_some())),
        };
        if let Some(side) = missing {
            let mut new = Vec::with_capacity(args.len());
            for &v in args {
                new.push(self.carry(v, side, 3)?);
            }
            self.rest(inst.op, &mut new);
            found[side] = Some(self.plant(&inst, &new, side));
        }
        let outs = found.map(|f| self.g.inst(f.unwrap()).out);
        Some((0..Val::from(inst.n)).map(|k| self.meet(inst.bits, [outs[0] + k, outs[1] + k])).collect())
    }

    fn bridge_words(&mut self, i: Ins, args: &[Val], keys: &[Word], class: Option<usize>) -> Option<Vec<Val>> {
        let epochs = self.since(class)?;
        let inst = *self.g.inst(i);
        let (tag, base, one, two, offset, _) = keys[0];
        let step = u64::from(inst.bits / 8);
        let mut found: [Option<Vec<Val>>; 2] = [None, None];
        for side in 0..2 {
            let translate = |v: Val| if v == NONE { Some(NONE) } else { self.across(v, side, 3) };
            let (Some(base), Some(one), Some(two)) = (translate(base), translate(one), translate(two)) else { continue };
            let pred = self.g.blocks[self.at as usize].preds[side];
            let (tag_base, tag_one, more) = if tag & 0xff == 2 {
                let (index, more) = self.split(one);
                (base, index, more)
            } else {
                let (base, more) = self.split(base);
                (base, one, more)
            };
            found[side] = (0..keys.len() as u64)
                .map(|k| self.word(&(tag, tag_base, tag_one, two, offset.wrapping_add(more).wrapping_add(k * step), epochs[side]), pred))
                .collect();
        }
        let missing = match found {
            [None, None] => return None,
            [Some(_), Some(_)] => None,
            _ => Some(usize::from(found[0].is_some())),
        };
        if let Some(side) = missing {
            let mut new = Vec::with_capacity(args.len());
            for &v in args {
                new.push(self.carry(v, side, 3)?);
            }
            let copy = self.plant(&inst, &new, side);
            let out = self.g.inst(copy).out;
            found[side] = Some((out..out + Val::from(inst.n)).collect());
        }
        let [Some(left), Some(right)] = found else { unreachable!() };
        Some(left.into_iter().zip(right).map(|(x, y)| self.meet(inst.bits, [x, y])).collect())
    }

    fn fan(&mut self, op: Op, bits: u8, args: &[Val]) -> Option<Val> {
        if !self.joins.contains_key(&self.at) || !args.iter().any(|&v| self.g.op(v) == Op::Phi && self.g.def(v).block == self.at) {
            return None;
        }
        let from = self.g.bits(args[0]);
        let mut ends = [NONE; 2];
        for side in 0..2 {
            let new: Option<Vec<Val>> = args.iter().map(|&v| self.across(v, side, 0)).collect();
            let new = new?;
            let known: Option<Vec<u64>> = new.iter().map(|&v| self.g.value(v)).collect();
            ends[side] = match known.and_then(|k| fold::of(op, bits, from, &k)) {
                Some(k) => self.k(bits, k),
                None => self.trivial(op, &new)?,
            };
        }
        Some(self.meet(bits, ends))
    }

    fn trivial(&mut self, op: Op, a: &[Val]) -> Option<Val> {
        let bits = self.g.bits(a[a.len() - 1]);
        let full = mask(bits);
        let c = |t: &Self, k: usize| t.g.value(a[k]);
        match op {
            Op::Select => c(self, 0).map(|k| a[if k != 0 { 1 } else { 2 }]),
            Op::And | Op::Or | Op::Xor | Op::Add => (0..2).find_map(|k| {
                let v = c(self, k)?;
                let other = a[1 - k];
                match (op, v) {
                    (Op::And, 0) => Some(a[k]),
                    (Op::And, v) if v == full => Some(other),
                    (Op::And, _) => None,
                    (_, 0) => Some(other),
                    (Op::Or, v) if v == full => Some(a[k]),
                    _ => None,
                }
            }),
            _ => None,
        }
    }

    fn block(&mut self, b: Blk, head: bool) {
        self.at = b;
        if !self.shape.reachable(b) {
            return;
        }
        let old = std::mem::take(&mut self.g.blocks[b as usize].insts);
        self.list = Vec::with_capacity(old.len());
        for i in old {
            self.visit(i, head);
        }
        let (mut list, rest): (Vec<Ins>, Vec<Ins>) = std::mem::take(&mut self.list).into_iter().partition(|&i| self.g.inst(i).op == Op::Phi);
        list.extend(rest);
        self.g.blocks[b as usize].insts = list;
    }

    fn replace(&mut self, i: Ins, by: &[Val]) {
        let out = self.g.inst(i).out;
        for (k, &v) in by.iter().enumerate() {
            if out + k as Val != v {
                self.alias.set(out + k as Val, v);
            }
        }
        self.g.insts[i as usize].block = DEAD;
        self.changed += 1;
    }

    fn visit(&mut self, i: Ins, head: bool) {
        let inst = *self.g.inst(i);
        if inst.op == Op::Phi {
            self.phi(i, head);
            return;
        }
        let count = self.g.args(i).len();
        let mut moved = false;
        for k in 0..count {
            let old = self.g.args(i)[k];
            let new = self.pick(old);
            if new != old {
                self.g.args_mut(i)[k] = new;
                moved = true;
            }
        }
        self.changed += usize::from(moved);
        if inst.op.pure() {
            let mut held = [NONE; 4];
            held[..count].copy_from_slice(self.g.args(i));
            self.origin = i;
            let v = self.with(inst.op, inst.bits, &held[..count], inst.flags, inst.info);
            if v != inst.out {
                self.origin = NONE;
                self.replace(i, &[v]);
            }
            return;
        }
        let new = self.g.args(i).to_vec();
        if inst.op.group() {
            self.group(i, &new);
            return;
        }
        match inst.op {
            Op::Load | Op::Read | Op::VarLoad => {
                if self.load(i, &new) {
                    return;
                }
            }
            Op::Tex | Op::ImageLoad | Op::ImageQuery | Op::Interpolate | Op::IsHelper => {
                let epoch = match inst.op {
                    Op::Tex | Op::ImageLoad => self.epoch[MEMORY],
                    Op::IsHelper => self.epoch[LANES],
                    _ => 0,
                };
                if let Some(old) = self.same(&inst, &new, epoch) {
                    let by: Vec<Val> = (0..Val::from(inst.n)).map(|k| self.g.inst(old).out + k).collect();
                    self.replace(i, &by);
                    return;
                }
                let class = match inst.op {
                    Op::Tex | Op::ImageLoad => Some(MEMORY),
                    Op::IsHelper => Some(LANES),
                    _ => None,
                };
                let key = self.key(&inst, &new, epoch);
                if let Some(by) = self.bridge(i, &new, class) {
                    self.replace(i, &by);
                    return;
                }
                self.file(key, i);
            }
            _ => {}
        }
        self.list.push(i);
        self.facts.learn(self.g, i);
        let w = memory(self.g, i);
        self.tick(w);
    }

    fn key(&self, inst: &Inst, args: &[Val], epoch: u32) -> u64 {
        use std::hash::Hasher;
        let mut h = Mix::default();
        h.write_u64(inst.op as u64 | u64::from(inst.bits) << 8 | u64::from(inst.n) << 16 | u64::from(inst.flags) << 24 | u64::from(inst.info) << 32);
        h.write_u32(epoch);
        for &v in args {
            h.write_u32(v);
        }
        h.finish()
    }

    fn same(&self, inst: &Inst, args: &[Val], epoch: u32) -> Option<Ins> {
        self.seek(inst, args, epoch, self.at)
    }

    fn seek(&self, inst: &Inst, args: &[Val], epoch: u32, at: Blk) -> Option<Ins> {
        self.keyed(self.key(inst, args, epoch), inst, args, at)
    }

    fn keyed(&self, key: u64, inst: &Inst, args: &[Val], at: Blk) -> Option<Ins> {
        let mut old = *self.table.get(&key)?;
        for _ in 0..CHAIN {
            let o = self.g.inst(old);
            if o.op == inst.op
                && o.bits == inst.bits
                && o.n == inst.n
                && o.flags == inst.flags
                && o.info == inst.info
                && o.block != DEAD
                && self.g.args(old) == args
                && self.shape.dominates(o.block, at)
            {
                return Some(old);
            }
            old = self.older.get(old as usize).copied().filter(|&o| o != NONE)?;
        }
        None
    }

    fn phi(&mut self, i: Ins, head: bool) {
        let inst = *self.g.inst(i);
        let mut only = NONE;
        let mut mixed = false;
        for k in 0..self.g.args(i).len() {
            let v = self.alias.of(self.g.args(i)[k]);
            self.g.args_mut(i)[k] = v;
            if v == inst.out {
                continue;
            }
            if only == NONE {
                only = v;
            }
            mixed |= v != only;
        }
        if !mixed && only != NONE {
            self.replace(i, &[only]);
            return;
        }
        let args = self.g.args(i).to_vec();
        if !head {
            if inst.bits == 1
                && let Some(v) = self.flag(&args)
            {
                self.replace(i, &[v]);
                return;
            }
            self.facts.learn(self.g, i);
            if let Some(k) = self.facts.bits[inst.out as usize].constant() {
                let v = self.k(inst.bits, k);
                self.replace(i, &[v]);
                return;
            }
        }
        let salted = Inst { info: self.at, flags: 0, ..inst };
        let key = self.key(&salted, &args, 0);
        if let Some(&old) = self.table.get(&key)
            && self.g.inst(old).op == Op::Phi
            && self.g.inst(old).block == self.at
            && self.g.inst(old).bits == inst.bits
            && self.g.args(old) == args
        {
            let v = self.g.inst(old).out;
            self.replace(i, &[v]);
            return;
        }
        self.file(key, i);
        self.list.push(i);
    }

    fn flag(&mut self, args: &[Val]) -> Option<Val> {
        let &[a, b] = args else { return None };
        let &(head, cond) = self.gates.get(&self.at)?;
        if ![a, b].iter().all(|&v| self.shape.dominates(self.g.def(v).block, head)) {
            return None;
        }
        self.origin = NONE;
        let cond = self.alias.of(cond);
        Some(self.with(Op::Select, 1, &[cond, a, b], 0, 0))
    }

    fn pass_on(&mut self, b: Blk) {
        let (to, k) = self.next[b as usize];
        if to == NONE || self.undo.is_empty() {
            return;
        }
        let list: Vec<Ins> = know::phis(self.g, to).collect();
        for i in list {
            let old = self.g.args(i)[k as usize];
            let new = self.pick(old);
            if new != old {
                self.g.args_mut(i)[k as usize] = new;
                self.changed += 1;
            }
        }
    }

    fn load(&mut self, i: Ins, args: &[Val]) -> bool {
        let inst = *self.g.inst(i);
        let info = self.g.info_of(i).clone();
        let mut class = None;
        let (epoch, base, extra, offset) = match (&info, args) {
            (Info::Global { access, .. }, &[address]) => {
                if access & (MEM_ACCESS_VOLATILE | MEM_ACCESS_MAKE_POINTER_VISIBLE) != 0 {
                    return false;
                }
                let (base, offset) = self.split(address);
                if !self.immutable(i) {
                    class = Some(MEMORY);
                }
                (class.map_or(0, |c| self.epoch[c]), base, [NONE; 2], offset)
            }
            (Info::Read { kind: Kind::Scalar | Kind::Invariant, .. }, &[address]) => {
                let (base, offset) = self.split(address);
                (0, base, [NONE; 2], offset)
            }
            (Info::Read { kind: Kind::Mutable, .. }, &[address]) => {
                class = Some(MEMORY);
                let (base, offset) = self.split(address);
                (self.epoch[MEMORY], base, [NONE; 2], offset)
            }
            (Info::Read { kind: Kind::WarpBlock, .. }, &[base, start, limit]) => {
                let (index, offset) = self.split(start);
                (0, base, [index, limit], offset)
            }
            (Info::Read { kind: Kind::Constant, at, .. }, &[low, high, records]) => (0, low, [high, records], u64::from(*at)),
            (Info::Read { kind: Kind::Coherent, .. }, _) => return false,
            (Info::Read { kind: Kind::Place, .. }, &[_, _, live]) if self.g.value(live) == Some(0) => {
                let zero = self.k(inst.bits, 0);
                self.replace(i, &vec![zero; inst.n.into()]);
                return true;
            }
            (Info::Read { kind: Kind::Place, mode, at, .. }, &[base, offset, live]) if mode & READ_BYTES >= 4 => {
                if mode & (READ_UNIFORM | READ_INVARIANT) == 0 && !self.immutable(i) {
                    class = Some(MEMORY);
                }
                (class.map_or(0, |c| self.epoch[c]), base, [offset, live], u64::from(*at))
            }
            (Info::Read { kind: Kind::Shared, at, .. }, &[offset]) => {
                class = Some(SHARED);
                (self.epoch[SHARED], offset, [NONE; 2], u64::from(*at))
            }
            (Info::Read { kind, mode, .. }, _) => {
                let fixed = match kind {
                    Kind::BoundedScalar => true,
                    Kind::ReadBlock => mode & 0x100 != 0,
                    Kind::IndexedRow => *mode == 1,
                    Kind::RawWords => *mode == 2,
                    Kind::Place => mode & (READ_UNIFORM | READ_INVARIANT) != 0,
                    _ => false,
                };
                let class = (!fixed && !self.immutable(i)).then_some(MEMORY);
                return self.whole(i, args, class);
            }
            (Info::Var { var, path, access, .. }, _) => {
                if *access & (MEM_ACCESS_VOLATILE | MEM_ACCESS_MAKE_POINTER_VISIBLE) != 0 {
                    return false;
                }
                let v = self.g.var(*var);
                let class = match v.class {
                    SC_INPUT | SC_PUSH_CONSTANT | SC_UNIFORM => None,
                    SC_WORKGROUP => Some(SHARED),
                    SC_FUNCTION if self.fixed.contains(var) => {
                        if let ([Step::Index], Some(init), Some(k)) = (&path[..], &v.init, args.first().and_then(|&a| self.g.value(a)))
                            && inst.n == 1
                            && let Some(&value) = init.get(k as usize)
                        {
                            self.replace(i, &[value]);
                            return true;
                        }
                        None
                    }
                    SC_FUNCTION => Some(PRIVATE),
                    _ => return false,
                };
                return self.whole(i, args, class);
            }
            _ => return false,
        };
        let tag = match info {
            Info::Global { .. } => 0,
            Info::Read { kind: Kind::Scalar, .. } => 1,
            Info::Read { kind: Kind::WarpBlock, .. } => 2,
            Info::Read { kind: Kind::Invariant, .. } => 3,
            Info::Read { kind: Kind::Constant, .. } => 4,
            Info::Read { kind: Kind::Place, mode, .. } => 5 | (mode & (READ_UNIFORM | READ_INVARIANT)) << 8,
            Info::Read { kind: Kind::Shared, .. } => 6,
            _ => 0,
        } | u32::from(inst.bits) << 8;
        let step = u64::from(inst.bits / 8);
        let keys: Vec<Word> = (0..u64::from(inst.n)).map(|k| (tag, base, extra[0], extra[1], offset.wrapping_add(k * step), epoch)).collect();
        let found: Option<Vec<Val>> = keys.iter().map(|key| self.word(key, self.at)).collect();
        let vals = match found {
            Some(vals) => Some(vals),
            None => self.bridge_words(i, args, &keys, class),
        };
        let outs = vals.clone().unwrap_or_else(|| (inst.out..inst.out + Val::from(inst.n)).collect());
        for (key, out) in keys.into_iter().zip(outs) {
            if self.word(&key, self.at).is_none()
                && let Some(old) = self.words.insert(key, out)
                && old != out
            {
                self.elder.insert(out, old);
            }
        }
        if let Some(vals) = vals {
            self.replace(i, &vals);
            return true;
        }
        false
    }

    fn whole(&mut self, i: Ins, args: &[Val], class: Option<usize>) -> bool {
        let inst = *self.g.inst(i);
        let epoch = class.map_or(0, |c| self.epoch[c]);
        if let Some(old) = self.same(&inst, args, epoch) {
            let by: Vec<Val> = (0..Val::from(inst.n)).map(|k| self.g.inst(old).out + k).collect();
            self.replace(i, &by);
            return true;
        }
        if let Some(by) = self.bridge(i, args, class) {
            self.replace(i, &by);
            return true;
        }
        let key = self.key(&inst, args, epoch);
        self.file(key, i);
        false
    }

    fn immutable(&self, i: Ins) -> bool {
        let out = self.g.inst(i).out;
        self.g.hints.get(&out).is_some_and(|h| h.contains(&Hint::Immutable))
    }

    fn split(&self, address: Val) -> (Val, u64) {
        let (mut v, mut offset) = (address, 0u64);
        while let (Op::Add, &[x, k]) = (self.g.op(v), self.g.operands(v)) {
            let Some(k) = self.g.value(k) else { break };
            offset = offset.wrapping_add(k);
            v = x;
        }
        (v, offset)
    }

    fn group(&mut self, i: Ins, args: &[Val]) {
        let inst = *self.g.inst(i);
        let uniform = |t: &Self, v: Val| t.levels.at(t.g, v, t.at) <= Level::Warp;
        let by = match inst.op {
            Op::Broadcast | Op::BroadcastFirst | Op::Shuffle | Op::ShuffleXor | Op::QuadBroadcast | Op::QuadSwap | Op::Any | Op::All
                if uniform(self, args[0]) =>
            {
                Some(args[0])
            }
            Op::InverseBallot if self.g.op(args[0]) == Op::Ballot && self.g.def(args[0]).out == args[0] => Some(self.g.operands(args[0])[0]),
            _ => None,
        };
        if let Some(v) = by {
            let v = self.pick(v);
            self.replace(i, &[v]);
            return;
        }
        if let Some(old) = self.same(&inst, args, self.crowd | 1 << 31) {
            let by: Vec<Val> = (0..Val::from(inst.n)).map(|k| self.g.inst(old).out + k).collect();
            self.replace(i, &by);
            return;
        }
        let key = self.key(&inst, args, self.crowd | 1 << 31);
        self.file(key, i);
        self.crowds.insert(i, self.crowd);
        self.list.push(i);
        self.facts.learn(self.g, i);
    }

    pub(super) fn new(&mut self, op: Op, bits: u8, args: &[Val]) -> Val {
        self.with(op, bits, args, 0, 0)
    }

    pub(super) fn with(&mut self, op: Op, bits: u8, args: &[Val], flags: u8, info: u32) -> Val {
        let origin = std::mem::replace(&mut self.origin, NONE);
        let mut held = [NONE; 4];
        held[..args.len()].copy_from_slice(args);
        let args = &mut held[..args.len()];
        if self.depth < 24 {
            self.depth += 1;
            let v = self.reduce(op, bits, args, flags, info);
            self.depth -= 1;
            if let Some(v) = v {
                return v;
            }
        }
        if op.commutes() && self.rank(args[0]) > self.rank(args[1]) {
            args.swap(0, 1);
        }
        let inst = Inst { op, flags, bits, n: 1, out: 0, info, block: self.at, at: 0, len: 0 };
        let key = self.key(&inst, args, 0);
        if let Some(old) = self.keyed(key, &inst, args, self.at) {
            return self.g.inst(old).out;
        }
        if let Some(v) = self.fan(op, bits, args) {
            return v;
        }
        let i = if origin != NONE {
            let o = *self.g.inst(origin);
            if (o.op, o.bits, o.flags, o.info) == (op, bits, flags, info) && self.g.args(origin).len() == args.len() {
                self.g.args_mut(origin).copy_from_slice(args);
                origin
            } else {
                self.g.make(op, bits, 1, args, info, flags)
            }
        } else {
            self.g.make(op, bits, 1, args, info, flags)
        };
        self.g.insts[i as usize].block = self.at;
        self.grow();
        self.facts.learn(self.g, i);
        let v = self.g.inst(i).out;
        if let Some(k) = self.facts.bits[v as usize].constant() {
            self.g.insts[i as usize].block = if i == origin { self.at } else { DEAD };
            return self.k(bits, k);
        }
        self.file(key, i);
        self.list.push(i);
        if i != origin {
            self.changed += 1;
        }
        v
    }

    fn rank(&self, v: Val) -> u64 {
        if self.g.op(v) == Op::Const { 1 << 40 | u64::from(v) } else { v.into() }
    }
}

fn leaves(g: &Graph, region: &[Node], round: bool) -> bool {
    region.iter().any(|node| match *node {
        Node::Block(b) => match g.blocks[b as usize].jump {
            Jump::Next => false,
            Jump::Break | Jump::Continue => !round,
            Jump::Return | Jump::Never => true,
        },
        Node::If(i) => g.ifs[i as usize].arms.iter().any(|a| leaves(g, a, round)),
        Node::Loop(l) => leaves(g, &g.loops[l as usize].body, true),
    })
}
