use super::super::ops::*;
use super::cost::{self, Reach};
use super::know::{Level, Levels};
use super::tidy::memory;
use super::tree::Shape;
use super::*;

struct Placer<'a> {
    g: &'a mut Graph,
    shape: Shape,
    levels: Levels,
    whole: Vec<bool>,
    before: Vec<Blk>,
    arm: Vec<u32>,
    home: Vec<Blk>,
    origin: Vec<Blk>,
    pos: Vec<u32>,
}

pub(super) fn place(g: &mut Graph) -> usize {
    let shape = Shape::new(g);
    let levels = Levels::new(g, &shape);
    let mut whole = vec![false; g.blocks.len()];
    convergent(g, &levels, &g.body, true, &mut whole);
    let mut arm = vec![0; g.blocks.len()];
    let mut before = vec![NONE; g.loops.len()];
    let mut tests = Vec::new();
    regions(g, &g.body, 0, &mut arm, &mut before, &mut tests);
    let mut pos = vec![0; g.insts.len()];
    let mut home = vec![DEAD; g.insts.len()];
    let mut count = 0;
    for &b in &shape.order {
        for &i in &g.blocks[b as usize].insts {
            pos[i as usize] = count;
            home[i as usize] = b;
            count += 1;
        }
    }
    let mut p = Placer { g, shape, levels, whole, before, arm, origin: home.clone(), home, pos };
    p.run(&tests)
}

pub(super) fn regions(g: &Graph, region: &[Node], arm: u32, arms: &mut [u32], before: &mut [Blk], tests: &mut Vec<(Val, Blk)>) {
    let mut last = NONE;
    for node in region {
        match *node {
            Node::Block(b) => {
                arms[b as usize] = arm;
                last = b;
            }
            Node::If(i) => {
                let branch = &g.ifs[i as usize];
                tests.push((branch.cond, last));
                regions(g, &branch.arms[0], 2 * i + 1, arms, before, tests);
                regions(g, &branch.arms[1], 2 * i + 2, arms, before, tests);
            }
            Node::Loop(l) => {
                before[l as usize] = last;
                regions(g, &g.loops[l as usize].body, 1 << 31 | l, arms, before, tests);
            }
        }
    }
}

pub(super) fn convergent(g: &Graph, levels: &Levels, region: &[Node], whole: bool, out: &mut [bool]) {
    let mut last = NONE;
    let mut whole = whole;
    for node in region {
        match *node {
            Node::Block(b) => {
                out[b as usize] = whole;
                last = b;
            }
            Node::If(i) => {
                let branch = &g.ifs[i as usize];
                let same = levels.at(g, branch.cond, last) <= Level::Warp;
                for arm in &branch.arms {
                    convergent(g, levels, arm, whole && same, out);
                }
                whole &= same || !branch.arms.iter().any(|a| flow::leaves(g, a));
            }
            Node::Loop(l) => convergent(g, levels, &g.loops[l as usize].body, whole && levels.together(l), out),
        }
    }
}

impl Placer<'_> {
    fn run(&mut self, tests: &[(Val, Blk)]) -> usize {
        let n = self.g.defs.len();
        let mut uses = vec![0u32; n];
        let mut late = vec![NONE; n];
        for &(v, b) in tests {
            if self.shape.reachable(b) {
                uses[v as usize] += 1;
                late[v as usize] = self.meet(late[v as usize], b);
            }
        }
        for &b in &self.shape.order {
            if !self.shape.reachable(b) {
                continue;
            }
            for &i in &self.g.blocks[b as usize].insts {
                let phi = self.g.inst(i).op == Op::Phi;
                for (k, &v) in self.g.args(i).iter().enumerate() {
                    uses[v as usize] += 1;
                    let from = if phi { self.g.blocks[b as usize].preds[k] } else { b };
                    if phi && self.shape.reachable(from) {
                        late[v as usize] = self.meet(late[v as usize], from);
                    }
                }
            }
        }
        let order = self.shape.order.clone();
        let mut writes = vec![[0u32; 4]; order.len() + 1];
        let mut last = [0u32; 4];
        for (k, &b) in order.iter().enumerate() {
            let mut sum = writes[k];
            for &i in &self.g.blocks[b as usize].insts {
                for (c, w) in memory(self.g, i).into_iter().enumerate() {
                    if w {
                        sum[c] += 1;
                        last[c] = k as u32 + 1;
                    }
                }
            }
            writes[k + 1] = sum;
        }
        let mut span = vec![(0, 0); self.g.loops.len()];
        for (l, body) in self.g.loops.iter().map(|l| &l.body).enumerate() {
            if body.is_empty() {
                continue;
            }
            let (a, b) = (Graph::first(body), Graph::last(body));
            span[l] = (self.shape.index[a as usize], self.shape.index[b as usize]);
        }
        let mut up = self.home.clone();
        for &b in &order {
            let l = self.shape.loops[b as usize];
            if l == NONE && self.whole[b as usize] || !self.shape.reachable(b) {
                continue;
            }
            for &i in &self.g.blocks[b as usize].insts {
                let free = match cost::reach(self.g, i) {
                    Reach::Anywhere => true,
                    Reach::Reads if l != NONE => {
                        let (a, z) = span[l as usize];
                        order[a as usize] == b && {
                            let classes = reads(self.g, i);
                            (0..4).all(|c| !classes[c] || writes[z as usize + 1][c] == writes[a as usize][c])
                        }
                    }
                    _ => false,
                };
                if !free || self.g.inst(i).op == Op::Phi {
                    continue;
                }
                let mut top = order[0];
                for &v in self.g.args(i) {
                    let from = self.g.source(v);
                    if self.g.inst(from).block == NOWHERE {
                        continue;
                    }
                    let at = up[from as usize];
                    if self.shape.depth[at as usize] > self.shape.depth[top as usize] {
                        top = at;
                    }
                }
                if l != NONE && cost::reach(self.g, i) == Reach::Reads && self.shape.dominates(top, self.before[l as usize]) {
                    top = self.before[l as usize];
                }
                up[i as usize] = top;
            }
        }
        let mut moved = 0;
        for &b in order.iter().rev() {
            if !self.shape.reachable(b) {
                continue;
            }
            for k in (0..self.g.blocks[b as usize].insts.len()).rev() {
                let i = self.g.blocks[b as usize].insts[k];
                let inst = *self.g.inst(i);
                if inst.op != Op::Phi {
                    let to = self.choose(i, b, &late, &uses, &up, &last);
                    if to != b {
                        self.home[i as usize] = to;
                        moved += 1;
                    }
                }
                if inst.op == Op::Phi {
                    continue;
                }
                let at = self.home[i as usize];
                for k in 0..self.g.args(i).len() {
                    let v = self.g.args(i)[k] as usize;
                    late[v] = self.meet(late[v], at);
                }
            }
        }
        self.rebuild(&order, tests);
        moved
    }

    fn meet(&self, a: Blk, b: Blk) -> Blk {
        if a == NONE || a == b { b } else { self.shape.common(a, b) }
    }

    fn choose(&self, i: Ins, b: Blk, late: &[Blk], uses: &[u32], up: &[Blk], last: &[u32; 4]) -> Blk {
        let inst = self.g.inst(i);
        let reach = cost::reach(self.g, i);
        if inst.n == 0 || matches!(reach, Reach::Pinned | Reach::Group) {
            return b;
        }
        let mut to = NONE;
        for k in 0..usize::from(inst.n) {
            let l = late[inst.out as usize + k];
            if l != NONE {
                to = self.meet(to, l);
            }
        }
        if to == NONE {
            return b;
        }
        let shape = &self.shape;
        let limit = up[i as usize];
        while shape.loops[to as usize] != NONE {
            let outer = self.before[shape.loops[to as usize] as usize];
            if !shape.dominates(limit, outer) {
                break;
            }
            to = outer;
        }
        let even = reach == Reach::Anywhere || self.whole[b as usize];
        if even && (0..Val::from(inst.n)).all(|k| self.levels.raw(inst.out + k) <= Level::Warp) {
            let mut at = to;
            while !self.whole[at as usize] && at != limit && at != shape.order[0] {
                at = shape.idom[at as usize];
            }
            if self.whole[at as usize] && shape.nest[at as usize] <= shape.nest[to as usize] {
                to = at;
            }
        }
        if to == b || !shape.dominates(b, to) {
            let better = shape.nest[to as usize] < shape.nest[b as usize] || self.whole[to as usize] && !self.whole[b as usize];
            return if better { to } else { b };
        }
        if reach == Reach::Reads {
            let classes = reads(self.g, i);
            if classes != [false; 4] && shape.nest[to as usize] != shape.nest[b as usize] {
                return b;
            }
            if (0..4).any(|c| classes[c] && last[c] > shape.index[b as usize]) {
                return b;
            }
        }
        let gain = if inst.bits == 1 { 2 } else { cost::words(inst.bits) * u32::from(inst.n) };
        let args = self.g.args(i);
        let ends: u32 = args.iter().filter(|&&v| uses[v as usize] == 1).map(|&v| cost::words(self.g.bits(v))).sum();
        if gain >= ends || self.arm[to as usize] != self.arm[b as usize] && cost::of(self.g, i) >= 2 * (ends - gain) {
            to
        } else {
            b
        }
    }

    fn rebuild(&mut self, order: &[Blk], tests: &[(Val, Blk)]) {
        let mut lists: Vec<Vec<Ins>> = vec![Vec::new(); self.g.blocks.len()];
        for &b in order {
            for i in std::mem::take(&mut self.g.blocks[b as usize].insts) {
                lists[self.home[i as usize] as usize].push(i);
            }
        }
        for &b in order {
            lists[b as usize].sort_unstable_by_key(|&i| self.pos[i as usize]);
        }
        lay(self.g, order, tests, lists, &|i| self.origin[i as usize] != self.home[i as usize]);
    }
}

pub(super) fn lay(g: &mut Graph, order: &[Blk], tests: &[(Val, Blk)], lists: Vec<Vec<Ins>>, loose: &dyn Fn(Ins) -> bool) {
    let mut wanted = vec![NONE; g.blocks.len()];
    for &(v, b) in tests {
        wanted[b as usize] = v;
    }
    for &b in order {
        for &i in &lists[b as usize] {
            g.insts[i as usize].block = b;
        }
    }
    let mut done = vec![false; g.insts.len()];
    let mut stack: Vec<(Ins, u32)> = Vec::new();
    for &b in order {
        let list = &lists[b as usize];
        let mut out = Vec::with_capacity(list.len());
        for &i in list {
            if g.inst(i).op == Op::Phi {
                out.push(i);
                done[i as usize] = true;
            }
        }
        let fixed: Vec<Ins> = list.iter().copied().filter(|&i| !loose(i) && cost::reach(g, i) != Reach::Anywhere).collect();
        let test = (wanted[b as usize] != NONE).then(|| g.source(wanted[b as usize])).filter(|&i| g.inst(i).block == b);
        let rest: Vec<Ins> = list.iter().copied().filter(|&i| Some(i) != test).chain(test).collect();
        for &root in fixed.iter().chain(&rest) {
            if done[root as usize] {
                continue;
            }
            stack.push((root, 0));
            done[root as usize] = true;
            while let Some((i, k)) = stack.pop() {
                let Some(&v) = g.args(i).get(k as usize) else {
                    out.push(i);
                    continue;
                };
                stack.push((i, k + 1));
                let from = g.source(v);
                if g.inst(from).block == b && !done[from as usize] {
                    done[from as usize] = true;
                    stack.push((from, 0));
                }
            }
        }
        g.blocks[b as usize].insts = out;
    }
}

pub(super) fn reads(g: &Graph, i: Ins) -> [bool; 4] {
    match (g.inst(i).op, g.info_of(i)) {
        (Op::VarLoad, Info::Var { var, .. }) => match g.var(*var).class {
            SC_WORKGROUP => [false, true, false, false],
            SC_FUNCTION => [false, false, true, false],
            _ => [false; 4],
        },
        (Op::Read, Info::Read { kind, mode, .. }) => match kind {
            Kind::Scalar | Kind::Invariant | Kind::BoundedScalar | Kind::WarpBlock | Kind::Constant => [false; 4],
            Kind::Place if mode & (READ_UNIFORM | READ_INVARIANT) != 0 => [false; 4],
            Kind::Shared => [false, true, false, false],
            _ => [true, false, false, false],
        },
        (Op::IsHelper, _) => [false, false, false, true],
        _ => [true, false, false, false],
    }
}
