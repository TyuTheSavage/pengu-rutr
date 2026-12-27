use super::tree::{Alias, Shape};
use super::*;

const NEVER: u32 = u32::MAX;
const ALWAYS: u32 = 0;
const WIDEST: usize = 14;
const OPTIMISTIC: usize = 2;
const ROUNDS: usize = 4;

#[derive(Default)]
struct Sets {
    list: Vec<Box<[u32]>>,
    ids: Map<Box<[u32]>, u32>,
    meets: Map<(u32, u32), u32>,
    joins: Map<(u32, u32), u32>,
}

impl Sets {
    fn new() -> Self {
        let mut s = Self::default();
        s.id(Vec::new());
        s
    }

    fn id(&mut self, set: Vec<u32>) -> u32 {
        let set: Box<[u32]> = set.into();
        if let Some(&id) = self.ids.get(&set) {
            return id;
        }
        let id = self.list.len() as u32;
        self.list.push(set.clone());
        self.ids.insert(set, id);
        id
    }

    fn meet(&mut self, a: u32, b: u32) -> u32 {
        if a == b || b == NEVER {
            return a;
        }
        if a == NEVER {
            return b;
        }
        if a == ALWAYS || b == ALWAYS {
            return ALWAYS;
        }
        let key = (a.min(b), a.max(b));
        if let Some(&id) = self.meets.get(&key) {
            return id;
        }
        let other = &self.list[b as usize];
        let both = self.list[a as usize].iter().copied().filter(|l| other.binary_search(l).is_ok()).collect();
        let id = self.id(both);
        self.meets.insert(key, id);
        id
    }

    fn join(&mut self, a: u32, b: u32) -> u32 {
        if a == b || b == ALWAYS || a == NEVER {
            return a;
        }
        if a == ALWAYS || b == NEVER {
            return b;
        }
        if let Some(&id) = self.joins.get(&(a, b)) {
            return id;
        }
        let mut all = self.list[a as usize].to_vec();
        for &l in &self.list[b as usize] {
            if all.len() >= WIDEST {
                break;
            }
            if let Err(at) = all.binary_search(&l) {
                all.insert(at, l);
            }
        }
        let id = self.id(all);
        self.joins.insert((a, b), id);
        id
    }

    fn has(&self, set: u32, literal: u32) -> bool {
        set != NEVER && self.list[set as usize].binary_search(&literal).is_ok()
    }
}

struct When<'a> {
    g: &'a Graph,
    sets: Sets,
    path: Vec<u32>,
    twins: Map<Val, Val>,
    single: Map<u32, u32>,
    need: Vec<u32>,
    tests: Vec<(Val, u32)>,
}

fn opposite(op: Op) -> Option<Op> {
    Some(match op {
        Op::Ne => Op::Eq,
        Op::GeU => Op::LtU,
        Op::GeS => Op::LtS,
        _ => return None,
    })
}

impl When<'_> {
    fn literal(&self, mut v: Val, mut truth: bool) -> u32 {
        while self.g.op(v) == Op::Not {
            v = self.g.operands(v)[0];
            truth = !truth;
        }
        if let Some(&twin) = self.twins.get(&v) {
            return twin << 1 | u32::from(!truth);
        }
        v << 1 | u32::from(truth)
    }

    fn expand(&self, v: Val, truth: bool, depth: u32, out: &mut Vec<u32>) {
        if self.g.op(v) == Op::Const {
            return;
        }
        let l = self.literal(v, truth);
        if let Err(at) = out.binary_search(&l) {
            out.insert(at, l);
        }
        let (mut v, mut truth) = (v, truth);
        while self.g.op(v) == Op::Not {
            v = self.g.operands(v)[0];
            truth = !truth;
        }
        if depth > 0 && matches!((self.g.op(v), truth), (Op::And, true) | (Op::Or, false)) {
            for &x in self.g.operands(v) {
                self.expand(x, truth, depth - 1, out);
            }
        }
    }

    fn given(&mut self, v: Val, truth: bool) -> u32 {
        let key = v << 1 | u32::from(truth);
        if let Some(&id) = self.single.get(&key) {
            return id;
        }
        let mut out = Vec::new();
        self.expand(v, truth, 4, &mut out);
        out.truncate(WIDEST);
        let id = self.sets.id(out);
        self.single.insert(key, id);
        id
    }

    fn paths(&mut self, region: &[Node], mut at: u32) {
        for node in region {
            match *node {
                Node::Block(b) => self.path[b as usize] = at,
                Node::If(i) => {
                    let branch = &self.g.ifs[i as usize];
                    let mut falls = [false; 2];
                    for side in 0..2 {
                        let more = self.given(branch.cond, side == 0);
                        let inner = self.sets.join(at, more);
                        self.paths(&branch.arms[side], inner);
                        falls[side] = self.g.blocks[Graph::last(&branch.arms[side]) as usize].jump == Jump::Next;
                    }
                    if falls[0] != falls[1] {
                        let more = self.given(branch.cond, falls[0]);
                        at = self.sets.join(at, more);
                    }
                }
                Node::Loop(l) => self.paths(&self.g.loops[l as usize].body, at),
            }
        }
    }

    fn want(&mut self, v: Val, set: u32) {
        let old = self.need[v as usize];
        self.need[v as usize] = self.sets.meet(old, set);
    }

    fn round(&mut self, shape: &Shape, back: &Map<Ins, u32>) -> Map<Ins, u32> {
        self.need.iter_mut().for_each(|n| *n = NEVER);
        let g = self.g;
        for k in 0..self.tests.len() {
            let (v, path) = self.tests[k];
            self.want(v, path);
        }
        let mut next = Map::default();
        for &b in &shape.order {
            if !heads(g, shape, b) || !shape.reachable(b) {
                continue;
            }
            for i in know::phis(g, b) {
                let set = back.get(&i).copied().unwrap_or(ALWAYS);
                if set == NEVER {
                    continue;
                }
                for (k, &v) in g.args(i).iter().enumerate().skip(1) {
                    let set = self.sets.join(set, self.path[g.blocks[b as usize].preds[k] as usize]);
                    self.want(v, set);
                }
            }
        }
        for &b in shape.order.iter().rev() {
            if !shape.reachable(b) {
                continue;
            }
            let path = self.path[b as usize];
            let head = heads(g, shape, b);
            for &i in g.blocks[b as usize].insts.iter().rev() {
                let inst = *g.inst(i);
                let args = g.args(i);
                if inst.op == Op::Phi {
                    let mut set = self.need[inst.out as usize];
                    if head {
                        set = outer(g, &mut self.sets, set, shape, b);
                        next.insert(i, set);
                    }
                    for (k, &v) in args.iter().enumerate().take(if head { 1 } else { args.len() }) {
                        let from = g.blocks[b as usize].preds[k];
                        if set != NEVER {
                            let set = self.sets.join(set, self.path[from as usize]);
                            self.want(v, set);
                        }
                    }
                    continue;
                }
                if !inst.op.pure() && inst.op != Op::Copy {
                    for &v in args {
                        self.want(v, path);
                    }
                    continue;
                }
                let mut own = self.need[inst.out as usize];
                if own == NEVER {
                    continue;
                }
                if let Some(hints) = g.hints.get(&inst.out) {
                    for h in hints {
                        if let Hint::LiveUnder(m) = *h
                            && g.bits(m) == 1
                        {
                            let more = self.given(m, true);
                            own = self.sets.join(own, more);
                        }
                    }
                }
                match inst.op {
                    Op::Select => {
                        self.want(args[0], own);
                        for side in 0..2 {
                            let more = self.given(args[0], side == 0);
                            let set = self.sets.join(more, own);
                            self.want(args[1 + side], set);
                        }
                    }
                    Op::And | Op::Or if inst.bits == 1 => {
                        let (first, second) = if self.older(args[0], args[1], shape) { (args[0], args[1]) } else { (args[1], args[0]) };
                        self.want(first, own);
                        let more = self.given(first, inst.op == Op::And);
                        let set = self.sets.join(more, own);
                        self.want(second, set);
                    }
                    _ => {
                        for &v in args {
                            self.want(v, own);
                        }
                    }
                }
            }
        }
        next
    }

    fn older(&self, x: Val, y: Val, shape: &Shape) -> bool {
        let at = |v: Val| {
            let b = self.g.def(v).block;
            if b == NOWHERE { 0 } else { 1 + shape.index[b as usize] }
        };
        (at(x), x) <= (at(y), y)
    }
}

fn heads(g: &Graph, shape: &Shape, b: Blk) -> bool {
    let l = shape.loops[b as usize];
    l != NONE && Graph::first(&g.loops[l as usize].body) == b
}

fn outer(g: &Graph, sets: &mut Sets, set: u32, shape: &Shape, head: Blk) -> u32 {
    if set == NEVER || set == ALWAYS {
        return set;
    }
    let keep = sets.list[set as usize]
        .iter()
        .copied()
        .filter(|&l| {
            let home = g.def(l >> 1).block;
            home == NOWHERE || home != head && home != DEAD && shape.dominates(home, head)
        })
        .collect();
    sets.id(keep)
}

fn conditions(g: &Graph, region: &[Node], path: &[u32], shape: &Shape, out: &mut Vec<(Val, u32)>) {
    let mut last = 0;
    for node in region {
        match *node {
            Node::Block(b) => last = b,
            Node::If(i) => {
                if shape.reachable(last) {
                    out.push((g.ifs[i as usize].cond, path[last as usize]));
                }
                g.ifs[i as usize].arms.iter().for_each(|a| conditions(g, a, path, shape, out));
            }
            Node::Loop(l) => conditions(g, &g.loops[l as usize].body, path, shape, out),
        }
    }
}

pub(super) fn when(g: &mut Graph) -> usize {
    let shape = Shape::new(g);
    let mut compares: Map<(Op, Val, Val), Val> = Map::default();
    for &b in &shape.order {
        for &i in &g.blocks[b as usize].insts {
            if let (Op::Eq | Op::LtU | Op::LtS, &[x, y]) = (g.inst(i).op, g.args(i)) {
                compares.insert((g.inst(i).op, x, y), g.inst(i).out);
            }
        }
    }
    let mut twins = Map::default();
    for &b in &shape.order {
        for &i in &g.blocks[b as usize].insts {
            if let Some(op) = opposite(g.inst(i).op)
                && let Some(&twin) = compares.get(&(op, g.args(i)[0], g.args(i)[1]))
            {
                twins.insert(g.inst(i).out, twin);
            }
        }
    }
    let (path, need) = (vec![ALWAYS; g.blocks.len()], vec![NEVER; g.defs.len()]);
    let view: &Graph = g;
    let mut w = When { g: view, sets: Sets::new(), path, twins, single: Map::default(), need, tests: Vec::new() };
    w.paths(&view.body, ALWAYS);
    conditions(view, &view.body, &w.path, &shape, &mut w.tests);
    let mut back: Map<Ins, u32> = Map::default();
    for &b in &shape.order {
        if heads(view, &shape, b) {
            back.extend(know::phis(view, b).map(|i| (i, NEVER)));
        }
    }
    for pass in 0.. {
        let next = w.round(&shape, &back);
        let mut same = true;
        for (i, set) in next {
            let old = back.get_mut(&i).unwrap();
            let new = w.sets.meet(*old, set);
            if new != *old {
                same = false;
                *old = if pass < OPTIMISTIC { new } else { ALWAYS };
            }
        }
        if same {
            break;
        }
        if pass == ROUNDS {
            back.values_mut().for_each(|set| *set = ALWAYS);
        }
    }
    let When { mut sets, path, twins, need, .. } = w;
    let mut alias = Alias::new(g);
    let mut changed = 0;
    let literal = |g: &Graph, mut v: Val, mut truth: bool| {
        while g.op(v) == Op::Not {
            v = g.operands(v)[0];
            truth = !truth;
        }
        match twins.get(&v) {
            Some(&twin) => twin << 1 | u32::from(!truth),
            None => v << 1 | u32::from(truth),
        }
    };
    let mut touched = Vec::new();
    for &b in &shape.order {
        if !shape.reachable(b) {
            continue;
        }
        let here = path[b as usize];
        let head = heads(g, &shape, b);
        let list = std::mem::take(&mut g.blocks[b as usize].insts);
        for &i in &list {
            let inst = *g.inst(i);
            if inst.op == Op::Phi {
                let own = need[inst.out as usize];
                let own = if head { outer(g, &mut sets, own, &shape, b) } else { own };
                if own == NEVER || own == ALWAYS {
                    continue;
                }
                for k in 0..g.args(i).len() {
                    let v = g.args(i)[k];
                    if g.op(v) == Op::Undef {
                        continue;
                    }
                    let from = path[g.blocks[b as usize].preds[k] as usize];
                    if from == NEVER {
                        continue;
                    }
                    if sets.list[own as usize].iter().any(|&l| sets.has(from, l ^ 1)) {
                        let hole = g.undef(inst.bits);
                        alias.grow(g);
                        g.args_mut(i)[k] = hole;
                        touched.push(inst.out);
                        changed += 1;
                    }
                }
                continue;
            }
            if !inst.op.pure() || need[inst.out as usize] == NEVER {
                continue;
            }
            let own = need[inst.out as usize];
            let holds = |l: u32| sets.has(own, l) || sets.has(here, l);
            for k in 0..g.args(i).len() {
                let v = g.args(i)[k];
                if g.bits(v) != 1 || g.op(v) == Op::Const {
                    continue;
                }
                let truth = if holds(literal(g, v, true)) {
                    1
                } else if holds(literal(g, v, false)) {
                    0
                } else {
                    continue;
                };
                let v = g.konst(1, truth);
                alias.grow(g);
                g.args_mut(i)[k] = v;
                touched.push(inst.out);
                changed += 1;
            }
            if inst.op == Op::Select
                && let Some(k) = g.value(g.args(i)[0])
            {
                let v = g.args(i)[if k != 0 { 1 } else { 2 }];
                alias.set(inst.out, v);
            }
        }
        g.blocks[b as usize].insts = list;
    }
    if changed != 0 {
        for v in touched {
            g.hints.remove(&v);
        }
        alias.apply(g);
        g.settle_phis();
        g.sweep();
    }
    changed
}
