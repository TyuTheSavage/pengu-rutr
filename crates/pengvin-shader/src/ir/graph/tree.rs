use super::*;

pub(super) struct Alias(Vec<Val>);

impl Alias {
    pub(super) fn new(g: &Graph) -> Self {
        Self((0..g.defs.len() as Val).collect())
    }

    pub(super) fn grow(&mut self, g: &Graph) {
        self.0.extend(self.0.len() as Val..g.defs.len() as Val);
    }

    pub(super) fn of(&mut self, v: Val) -> Val {
        let mut root = v;
        while let Some(&next) = self.0.get(root as usize)
            && next != root
        {
            root = next;
        }
        let mut at = v;
        while at != root {
            at = std::mem::replace(&mut self.0[at as usize], root);
        }
        root
    }

    pub(super) fn peek(&self, mut v: Val) -> Val {
        while let Some(&next) = self.0.get(v as usize)
            && next != v
        {
            v = next;
        }
        v
    }

    pub(super) fn set(&mut self, from: Val, to: Val) {
        self.0[from as usize] = to;
    }

    pub(super) fn apply(&mut self, g: &mut Graph) {
        for b in 0..g.blocks.len() {
            let list = std::mem::take(&mut g.blocks[b].insts);
            for &i in &list {
                for arg in g.args_mut(i) {
                    *arg = self.of(*arg);
                }
            }
            g.blocks[b].insts = list;
        }
        for branch in &mut g.ifs {
            branch.cond = self.of(branch.cond);
        }
        g.rename_hints(self);
    }
}

pub(super) struct Shape {
    pub(super) order: Vec<Blk>,
    pub(super) index: Vec<u32>,
    pub(super) idom: Vec<Blk>,
    pub(super) depth: Vec<u32>,
    pub(super) loops: Vec<u32>,
    pub(super) nest: Vec<u32>,
    enter: Vec<u32>,
    leave: Vec<u32>,
}

impl Shape {
    pub(super) fn new(g: &Graph) -> Self {
        let n = g.blocks.len();
        let mut order = Vec::with_capacity(n);
        let mut loops = vec![NONE; n];
        let mut nest = vec![0; n];
        g.walk(&g.body, &mut |b, inner, depth| {
            order.push(b);
            loops[b as usize] = inner;
            nest[b as usize] = depth;
        });
        let mut index = vec![NONE; n];
        for (k, &b) in order.iter().enumerate() {
            index[b as usize] = k as u32;
        }
        let mut idom = vec![NONE; n];
        let mut depth = vec![0; n];
        let mut children = vec![Vec::new(); n];
        for (k, &b) in order.iter().enumerate().skip(1) {
            let mut dom = NONE;
            for &p in &g.blocks[b as usize].preds {
                if index[p as usize] >= k as u32 || p != order[0] && idom[p as usize] == NONE {
                    continue;
                }
                if dom == NONE {
                    dom = p;
                    continue;
                }
                let mut q = p;
                while dom != q {
                    if depth[dom as usize] >= depth[q as usize] {
                        dom = idom[dom as usize];
                    } else {
                        q = idom[q as usize];
                    }
                }
            }
            if dom == NONE {
                continue;
            }
            idom[b as usize] = dom;
            depth[b as usize] = depth[dom as usize] + 1;
            children[dom as usize].push(b);
        }
        let mut enter = vec![0; n];
        let mut leave = vec![0; n];
        let mut clock = 0;
        if let Some(&first) = order.first() {
            let mut stack = vec![(first, 0)];
            enter[first as usize] = 1;
            clock += 1;
            while let Some((b, at)) = stack.pop() {
                if let Some(&next) = children[b as usize].get(at) {
                    stack.push((b, at + 1));
                    clock += 1;
                    enter[next as usize] = clock;
                    stack.push((next, 0));
                } else {
                    leave[b as usize] = clock;
                }
            }
        }
        Self { order, index, idom, depth, loops, nest, enter, leave }
    }

    pub(super) fn dominates(&self, a: Blk, b: Blk) -> bool {
        if a == NOWHERE || a == b {
            return true;
        }
        let (a, b) = (a as usize, b as usize);
        self.enter[a] != 0 && self.enter[a] <= self.enter[b] && self.leave[b] <= self.leave[a]
    }

    pub(super) fn reachable(&self, b: Blk) -> bool {
        self.enter[b as usize] != 0
    }

    pub(super) fn common(&self, mut a: Blk, mut b: Blk) -> Blk {
        while a != b {
            if self.depth[a as usize] >= self.depth[b as usize] {
                a = self.idom[a as usize];
            } else {
                b = self.idom[b as usize];
            }
        }
        a
    }
}

impl Graph {
    pub(super) fn walk(&self, region: &[Node], visit: &mut impl FnMut(Blk, u32, u32)) {
        self.visit(region, NONE, 0, visit);
    }

    fn visit(&self, region: &[Node], inner: u32, depth: u32, visit: &mut impl FnMut(Blk, u32, u32)) {
        for node in region {
            match *node {
                Node::Block(b) => visit(b, inner, depth),
                Node::If(i) => {
                    let branch = &self.ifs[i as usize];
                    self.visit(&branch.arms[0], inner, depth, visit);
                    self.visit(&branch.arms[1], inner, depth, visit);
                }
                Node::Loop(l) => self.visit(&self.loops[l as usize].body, l, depth + 1, visit),
            }
        }
    }

    pub(super) fn order(&self) -> Vec<Blk> {
        let mut order = Vec::new();
        self.walk(&self.body, &mut |b, _, _| order.push(b));
        order
    }

    pub(super) fn last(region: &[Node]) -> Blk {
        match region.last() {
            Some(&Node::Block(b)) => b,
            other => unreachable!("a region ends in {other:?}"),
        }
    }

    pub(super) fn first(region: &[Node]) -> Blk {
        match region.first() {
            Some(&Node::Block(b)) => b,
            other => unreachable!("a region starts with {other:?}"),
        }
    }

    pub(super) fn relink(&mut self) {
        let mut links = Vec::new();
        self.links(&self.body, vec![], &mut Vec::new(), &mut links);
        for (b, preds) in links {
            let old = std::mem::replace(&mut self.blocks[b as usize].preds, preds);
            if old == self.blocks[b as usize].preds {
                continue;
            }
            let picks: Vec<Option<usize>> = self.blocks[b as usize].preds.iter().map(|p| old.iter().position(|o| o == p)).collect();
            for k in 0..self.blocks[b as usize].insts.len() {
                let i = self.blocks[b as usize].insts[k];
                if self.inst(i).op != Op::Phi {
                    break;
                }
                let bits = self.inst(i).bits;
                let args: Vec<Val> = self.args(i).to_vec();
                let args: Vec<Val> = picks.iter().map(|p| p.map_or_else(|| self.undef(bits), |p| args[p])).collect();
                self.set_args(i, &args);
            }
        }
    }

    fn links(&self, region: &[Node], mut preds: Vec<Blk>, rounds: &mut Vec<(Vec<Blk>, Vec<Blk>)>, out: &mut Vec<(Blk, Vec<Blk>)>) -> Vec<Blk> {
        for node in region {
            match *node {
                Node::Block(b) => {
                    let at = out.len();
                    out.push((b, std::mem::take(&mut preds)));
                    let _ = at;
                    match self.blocks[b as usize].jump {
                        Jump::Next => preds = vec![b],
                        Jump::Break => rounds.last_mut().unwrap().0.push(b),
                        Jump::Continue => rounds.last_mut().unwrap().1.push(b),
                        Jump::Return | Jump::Never => {}
                    }
                }
                Node::If(i) => {
                    let branch = &self.ifs[i as usize];
                    let mut ends = self.links(&branch.arms[0], preds.clone(), rounds, out);
                    ends.extend(self.links(&branch.arms[1], preds, rounds, out));
                    preds = ends;
                }
                Node::Loop(l) => {
                    let head = out.len();
                    rounds.push((Vec::new(), Vec::new()));
                    let falls = self.links(&self.loops[l as usize].body, preds, rounds, out);
                    let (breaks, continues) = rounds.pop().unwrap();
                    out[head].1.extend(continues);
                    out[head].1.extend(falls);
                    preds = breaks;
                }
            }
        }
        preds
    }

    pub(super) fn rename_hints(&mut self, alias: &mut Alias) {
        if self.hints.is_empty() {
            return;
        }
        let old = std::mem::take(&mut self.hints);
        for (v, list) in old {
            let to = self.hints.entry(alias.of(v)).or_default();
            for hint in list {
                let hint = match hint {
                    Hint::LiveUnder(m) => Hint::LiveUnder(alias.of(m)),
                    other => other,
                };
                if !to.contains(&hint) {
                    to.push(hint);
                }
            }
        }
    }

    pub(super) fn settle_phis(&mut self) {
        let shape = Shape::new(self);
        let mut alias = Alias::new(self);
        loop {
            let mut changed = false;
            for &b in &shape.order {
                for k in 0..self.blocks[b as usize].insts.len() {
                    let i = self.blocks[b as usize].insts[k];
                    let inst = *self.inst(i);
                    if inst.op != Op::Phi {
                        break;
                    }
                    if alias.of(inst.out) != inst.out {
                        continue;
                    }
                    let mut only = NONE;
                    let mut mixed = false;
                    let mut holes = false;
                    for &arg in self.args(i) {
                        let v = alias.of(arg);
                        if v == inst.out {
                            continue;
                        }
                        if self.op(v) == Op::Undef {
                            holes = true;
                        } else if only == NONE || only == v {
                            only = v;
                        } else {
                            mixed = true;
                            break;
                        }
                    }
                    if mixed {
                        continue;
                    }
                    let to = if only == NONE {
                        self.undef(inst.bits)
                    } else {
                        only
                    };
                    alias.grow(self);
                    let home = self.def(to).block;
                    if holes && home != NOWHERE && (home == b || !shape.dominates(home, b)) {
                        continue;
                    }
                    alias.set(inst.out, to);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        alias.apply(self);
    }

    pub(super) fn sweep(&mut self) {
        let order = self.order();
        let mut live = vec![false; self.insts.len()];
        let mut todo: Vec<Ins> = Vec::new();
        for &b in &order {
            for &i in &self.blocks[b as usize].insts {
                if self.inst(i).op.effect() {
                    live[i as usize] = true;
                    todo.push(i);
                }
            }
        }
        for v in self.conditions() {
            let i = self.source(v);
            if !std::mem::replace(&mut live[i as usize], true) {
                todo.push(i);
            }
        }
        while let Some(i) = todo.pop() {
            for &v in self.args(i) {
                let from = self.defs[v as usize].ins;
                if !std::mem::replace(&mut live[from as usize], true) {
                    todo.push(from);
                }
            }
        }
        let mut reached = vec![false; self.blocks.len()];
        for &b in &order {
            reached[b as usize] = true;
        }
        for b in 0..self.blocks.len() {
            let mut list = std::mem::take(&mut self.blocks[b].insts);
            list.retain(|&i| {
                let keep = reached[b] && live[i as usize];
                if !keep {
                    self.insts[i as usize].block = DEAD;
                }
                keep
            });
            self.blocks[b].insts = list;
        }
    }

    pub(super) fn conditions(&self) -> Vec<Val> {
        let mut out = Vec::new();
        self.tests(&self.body, &mut out);
        out
    }

    fn tests(&self, region: &[Node], out: &mut Vec<Val>) {
        for node in region {
            match *node {
                Node::Block(_) => {}
                Node::If(i) => {
                    let branch = &self.ifs[i as usize];
                    out.push(branch.cond);
                    self.tests(&branch.arms[0], out);
                    self.tests(&branch.arms[1], out);
                }
                Node::Loop(l) => self.tests(&self.loops[l as usize].body, out),
            }
        }
    }
}
