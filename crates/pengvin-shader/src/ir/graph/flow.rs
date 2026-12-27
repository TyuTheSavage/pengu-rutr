use super::cost::{self, Reach};
use super::know::{Level, Levels};
use super::tree::{Alias, Shape};
use super::*;

const SPLIT: u32 = 14;
const TOGETHER: u32 = 5;
const HELD: u32 = 6;
const COPIES: u32 = 8;

struct Flow<'a> {
    g: &'a mut Graph,
    alias: Alias,
    gone: Map<Blk, Blk>,
    even: Vec<bool>,
    changed: usize,
}

pub(super) fn flow(g: &mut Graph) -> usize {
    let shape = Shape::new(g);
    let levels = Levels::new(g, &shape);
    let even = (0..g.defs.len() as Val).map(|v| levels.raw(v) <= Level::Warp).collect();
    let alias = Alias::new(g);
    let mut f = Flow { g, alias, gone: Map::default(), even, changed: 0 };
    let body = std::mem::take(&mut f.g.body);
    let body = f.region(body);
    f.g.body = body;
    let Flow { mut alias, gone, changed, .. } = f;
    if changed == 0 {
        return 0;
    }
    alias.apply(g);
    for block in &mut g.blocks {
        for p in &mut block.preds {
            while let Some(&to) = gone.get(p) {
                *p = to;
            }
        }
    }
    g.relink();
    g.settle_phis();
    g.sweep();
    changed
}

impl Flow<'_> {
    fn real(&self, mut b: Blk) -> Blk {
        while let Some(&to) = self.gone.get(&b) {
            b = to;
        }
        b
    }

    fn falls(&self, region: &[Node]) -> bool {
        self.g.blocks[Graph::last(region) as usize].jump == Jump::Next
    }

    fn phis(&self, b: Blk) -> Vec<Ins> {
        know::phis(self.g, b).collect()
    }

    fn region(&mut self, nodes: Region) -> Region {
        let mut out: Region = Vec::with_capacity(nodes.len());
        for node in nodes {
            match node {
                Node::Block(b) => {
                    let open = match out.last() {
                        Some(&Node::If(i)) => {
                            let arms = &self.g.ifs[i as usize].arms;
                            self.falls(&arms[0]) || self.falls(&arms[1])
                        }
                        Some(&Node::Loop(l)) => breaks(self.g, &self.g.loops[l as usize].body),
                        _ => true,
                    };
                    if !open {
                        let block = &mut self.g.blocks[b as usize];
                        self.changed += usize::from(block.jump != Jump::Never);
                        block.insts.clear();
                        block.jump = Jump::Never;
                        out.push(node);
                        return out;
                    }
                    self.block(&mut out, b);
                }
                Node::If(i) => {
                    for side in 0..2 {
                        let arm = std::mem::take(&mut self.g.ifs[i as usize].arms[side]);
                        let arm = self.region(arm);
                        self.g.ifs[i as usize].arms[side] = arm;
                    }
                    let mut cond = self.alias.of(self.g.ifs[i as usize].cond);
                    while self.g.op(cond) == Op::Not {
                        cond = self.alias.of(self.g.operands(cond)[0]);
                        self.g.ifs[i as usize].arms.swap(0, 1);
                        self.changed += 1;
                    }
                    self.g.ifs[i as usize].cond = cond;
                    let sure = match self.g.op(cond) {
                        Op::Undef => Some(0),
                        _ => self.g.value(cond),
                    };
                    if let Some(k) = sure {
                        self.changed += 1;
                        let arm = std::mem::take(&mut self.g.ifs[i as usize].arms[usize::from(k == 0)]);
                        for node in arm {
                            match node {
                                Node::Block(b) => self.block(&mut out, b),
                                other => out.push(other),
                            }
                        }
                        if !self.falls(&out) {
                            return out;
                        }
                        continue;
                    }
                    out.push(node);
                }
                Node::Loop(l) => {
                    let body = std::mem::take(&mut self.g.loops[l as usize].body);
                    let mut body = self.region(body);
                    if self.once(&body) {
                        self.changed += 1;
                        let last = Graph::last(&body);
                        self.g.blocks[last as usize].jump = Jump::Next;
                        for node in body.drain(..) {
                            match node {
                                Node::Block(b) => self.block(&mut out, b),
                                other => out.push(other),
                            }
                        }
                        continue;
                    }
                    self.g.loops[l as usize].body = body;
                    out.push(node);
                }
            }
        }
        out
    }

    fn once(&self, body: &[Node]) -> bool {
        let last = Graph::last(body);
        if self.g.blocks[last as usize].jump != Jump::Break {
            return false;
        }
        !body[..body.len() - 1].iter().any(|n| match *n {
            Node::Block(_) => false,
            Node::If(i) => self.g.ifs[i as usize].arms.iter().any(|a| leaves(self.g, a)),
            Node::Loop(_) => false,
        })
    }

    fn block(&mut self, out: &mut Region, b: Blk) {
        if let Some(&Node::Block(a)) = out.last()
            && self.g.blocks[a as usize].jump == Jump::Next
        {
            self.absorb(a, b);
        } else {
            out.push(Node::Block(b));
        }
        loop {
            if !self.flatten(out) && !self.nest(out) && !self.thread(out) {
                break;
            }
            self.changed += 1;
        }
    }

    fn absorb(&mut self, a: Blk, b: Blk) {
        let preds: Vec<Blk> = self.g.blocks[b as usize].preds.iter().map(|&p| self.real(p)).collect();
        let at = preds.iter().position(|&p| p == a);
        let list = std::mem::take(&mut self.g.blocks[b as usize].insts);
        for i in list {
            if self.g.inst(i).op == Op::Phi {
                let out = self.g.inst(i).out;
                let v = match at {
                    Some(k) => self.g.args(i)[k],
                    None => self.undef(self.g.inst(i).bits),
                };
                let v = self.alias.of(v);
                if v != out {
                    self.alias.set(out, v);
                }
                self.g.insts[i as usize].block = DEAD;
            } else {
                self.g.append(a, i);
            }
        }
        self.g.blocks[a as usize].jump = self.g.blocks[b as usize].jump;
        self.gone.insert(b, a);
        self.changed += 1;
    }

    fn undef(&mut self, bits: u8) -> Val {
        let v = self.g.undef(bits);
        self.alias.grow(self.g);
        v
    }

    fn even(&self, v: Val) -> bool {
        self.g.def(v).block == NOWHERE || self.even.get(v as usize).copied().unwrap_or(false)
    }

    fn side(&mut self, i: Ins, join: Blk, end: Blk) -> Val {
        let end = self.real(end);
        let at = (0..self.g.blocks[join as usize].preds.len()).find(|&k| self.real(self.g.blocks[join as usize].preds[k]) == end);
        let v = match at {
            Some(k) => self.g.args(i)[k],
            None => self.undef(self.g.inst(i).bits),
        };
        self.alias.of(v)
    }

    fn sort_phis(&mut self, join: Blk, ends: [Blk; 2]) {
        for i in self.phis(join) {
            let args = [self.side(i, join, ends[0]), self.side(i, join, ends[1])];
            self.g.set_args(i, &args);
        }
        self.g.blocks[join as usize].preds = ends.to_vec();
    }

    fn flatten(&mut self, out: &mut Region) -> bool {
        let n = out.len();
        if n < 3 {
            return false;
        }
        let (Node::Block(head), Node::If(i), Node::Block(join)) = (out[n - 3], out[n - 2], out[n - 1]) else { return false };
        let branch = &self.g.ifs[i as usize];
        let ([Node::Block(a)], [Node::Block(b)]) = (&branch.arms[0][..], &branch.arms[1][..]) else { return false };
        let (a, b, cond) = (*a, *b, branch.cond);
        if self.g.blocks[a as usize].jump != Jump::Next || self.g.blocks[b as usize].jump != Jump::Next {
            return false;
        }
        let limit = if branch.lanes {
            HELD
        } else if self.even(cond) {
            TOGETHER
        } else {
            SPLIT
        };
        let mut sum = 0;
        for arm in [a, b] {
            for &i in &self.g.blocks[arm as usize].insts {
                if cost::reach(self.g, i) != Reach::Anywhere {
                    return false;
                }
                sum += cost::of(self.g, i);
            }
        }
        if sum > limit {
            return false;
        }
        self.sort_phis(join, [a, b]);
        out.truncate(n - 2);
        for arm in [a, b] {
            for i in std::mem::take(&mut self.g.blocks[arm as usize].insts) {
                self.g.append(head, i);
            }
        }
        for i in std::mem::take(&mut self.g.blocks[join as usize].insts) {
            if self.g.inst(i).op == Op::Phi {
                let &[x, y] = self.g.args(i) else { unreachable!() };
                self.g.insts[i as usize].op = Op::Select;
                self.g.set_args(i, &[cond, x, y]);
            }
            self.g.append(head, i);
        }
        self.g.blocks[head as usize].jump = self.g.blocks[join as usize].jump;
        self.gone.insert(join, head);
        self.gone.insert(a, head);
        self.gone.insert(b, head);
        true
    }

    fn nest(&mut self, out: &mut Region) -> bool {
        let n = out.len();
        if n < 3 {
            return false;
        }
        let (Node::Block(_), Node::If(i), Node::Block(join)) = (out[n - 3], out[n - 2], out[n - 1]) else { return false };
        for side in 0..2 {
            let arms = &self.g.ifs[i as usize].arms;
            let ([Node::Block(first), Node::If(j), Node::Block(last)], [Node::Block(other)]) = (&arms[side][..], &arms[1 - side][..]) else { continue };
            let (first, j, last, other) = (*first, *j, *last, *other);
            let quiet = |b: Blk| self.g.blocks[b as usize].insts.is_empty() && self.g.blocks[b as usize].jump == Jump::Next;
            if !quiet(other) || self.g.blocks[last as usize].jump != Jump::Next {
                continue;
            }
            if self.g.blocks[last as usize].insts.iter().any(|&i| self.g.inst(i).op != Op::Phi) {
                continue;
            }
            let Some(skip) = (0..2).find(|&s| matches!(self.g.ifs[j as usize].arms[s][..], [Node::Block(b)] if quiet(b))) else { continue };
            let list = self.g.blocks[first as usize].insts.clone();
            if list.iter().any(|&i| cost::reach(self.g, i) != Reach::Anywhere) || list.iter().map(|&i| cost::of(self.g, i)).sum::<u32>() > TOGETHER {
                continue;
            }
            let &[Node::Block(empty)] = &self.g.ifs[j as usize].arms[skip][..] else { unreachable!() };
            let full = Graph::last(&self.g.ifs[j as usize].arms[1 - skip]);
            let inner = self.phis(last);
            let outer = self.phis(join);
            let mut picks = Vec::with_capacity(outer.len());
            let mut fits = true;
            for &p in &outer {
                let (from, rest) = (self.side(p, join, last), self.side(p, join, other));
                let from = match inner.iter().find(|&&q| self.g.inst(q).out == from) {
                    Some(&q) => [self.side(q, last, empty), self.side(q, last, full)],
                    None => [from; 2],
                };
                fits &= from[0] == rest;
                picks.push([from[1], rest]);
            }
            if !fits || !self.g.blocks[last as usize].preds.len().eq(&2) && !inner.is_empty() {
                continue;
            }
            let taken = std::mem::take(&mut self.g.ifs[j as usize].arms[1 - skip]);
            let Node::Block(head) = out[n - 3] else { unreachable!() };
            for i in std::mem::take(&mut self.g.blocks[first as usize].insts) {
                self.g.append(head, i);
            }
            let (one, two) = (self.g.ifs[i as usize].cond, self.alias.of(self.g.ifs[j as usize].cond));
            let one = if side == 0 { one } else { self.make(head, Op::Not, 1, &[one]) };
            let two = if skip == 1 { two } else { self.make(head, Op::Not, 1, &[two]) };
            let both = self.make(head, Op::And, 1, &[one, two]);
            let lanes = self.g.ifs[j as usize].lanes || self.g.ifs[i as usize].lanes;
            let end = Graph::last(&taken);
            for (&p, pick) in outer.iter().zip(&picks) {
                self.g.set_args(p, pick);
            }
            self.g.blocks[join as usize].preds = vec![end, other];
            let branch = &mut self.g.ifs[i as usize];
            branch.cond = both;
            branch.lanes = lanes;
            branch.arms = [taken, vec![Node::Block(other)]];
            return true;
        }
        false
    }

    fn make(&mut self, b: Blk, op: Op, bits: u8, args: &[Val]) -> Val {
        let v = self.g.emit(b, op, bits, args);
        self.alias.grow(self.g);
        v
    }

    fn given(&mut self, v: Val, truth: bool, out: &mut Vec<(Val, bool)>) {
        let v = self.alias.of(v);
        out.push((v, truth));
        if out.len() > 12 {
            return;
        }
        let args = self.g.operands(v).to_vec();
        match (self.g.op(v), truth) {
            (Op::Not, _) => self.given(args[0], !truth, out),
            (Op::And, true) | (Op::Or, false) => {
                self.given(args[0], truth, out);
                self.given(args[1], truth, out);
            }
            _ => {}
        }
    }

    fn implied(&mut self, v: Val, given: &[(Val, bool)], join: Blk, side: usize, depth: u32) -> Option<bool> {
        let v = self.alias.of(v);
        if let Some(k) = self.g.value(v) {
            return Some(k != 0);
        }
        if let Some(g) = given.iter().find(|g| g.0 == v) {
            return Some(g.1);
        }
        if depth == 0 {
            return None;
        }
        let args = self.g.operands(v).to_vec();
        match self.g.op(v) {
            Op::Phi if self.g.def(v).block == join => self.implied(args[side], given, join, side, depth - 1),
            Op::Not => self.implied(args[0], given, join, side, depth - 1).map(|k| !k),
            op @ (Op::And | Op::Or) => {
                let x = self.implied(args[0], given, join, side, depth - 1);
                let y = self.implied(args[1], given, join, side, depth - 1);
                let strong = op == Op::Or;
                match (x, y) {
                    (Some(k), _) | (_, Some(k)) if k == strong => Some(strong),
                    (Some(_), Some(_)) => Some(!strong),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn effects(&self, region: &[Node]) -> bool {
        region.iter().any(|n| match *n {
            Node::Block(b) => self.g.blocks[b as usize].insts.iter().any(|&i| self.g.inst(i).op.effect()),
            Node::If(i) => self.g.ifs[i as usize].arms.iter().any(|a| self.effects(a)),
            Node::Loop(l) => self.effects(&self.g.loops[l as usize].body),
        })
    }

    fn thread(&mut self, out: &mut Region) -> bool {
        let n = out.len();
        if n < 5 {
            return false;
        }
        let (Node::Block(head), Node::If(one), Node::Block(middle), Node::If(two), Node::Block(join)) = (out[n - 5], out[n - 4], out[n - 3], out[n - 2], out[n - 1])
        else {
            return false;
        };
        let firsts = [0, 1].map(|s| self.falls(&self.g.ifs[one as usize].arms[s]));
        let seconds = [0, 1].map(|s| self.falls(&self.g.ifs[two as usize].arms[s]));
        if firsts != [true; 2] {
            return false;
        }
        let ends = [0, 1].map(|s| Graph::last(&self.g.ifs[one as usize].arms[s]));
        self.sort_phis(middle, ends);
        let (first, second) = (self.g.ifs[one as usize].cond, self.g.ifs[two as usize].cond);
        let mut known = [None; 2];
        for side in 0..2 {
            let mut given = Vec::new();
            self.given(first, side == 0, &mut given);
            known[side] = self.implied(second, &given, middle, side, 4);
        }
        let whole = known[0].is_some() && known[1].is_some();
        let into = if whole {
            0
        } else {
            let Some(side) = (0..2).find(|&s| {
                known[s].is_some_and(|k| {
                    let arm = &self.g.ifs[two as usize].arms[usize::from(!k)];
                    matches!(arm[..], [Node::Block(b)] if self.g.blocks[b as usize].insts.is_empty() && self.g.blocks[b as usize].jump == Jump::Next)
                })
            }) else {
                return false;
            };
            1 - side
        };
        if seconds != [true; 2] {
            return false;
        }
        let calm = !self.effects(&self.g.ifs[one as usize].arms[0]) && !self.effects(&self.g.ifs[one as usize].arms[1]);
        let even = self.even(first);
        let mut stay: Set<Val> = Set::default();
        let mut keep = Vec::new();
        let mut hoist = Vec::new();
        let mut sum = 0;
        for &i in &self.g.blocks[middle as usize].insts {
            let inst = *self.g.inst(i);
            let outs = inst.out..inst.out + Val::from(inst.n);
            if inst.op == Op::Phi {
                stay.extend(outs);
                continue;
            }
            let reach = cost::reach(self.g, i);
            let free = reach == Reach::Anywhere || calm && reach == Reach::Reads;
            let bound = (0..self.g.args(i).len()).any(|k| {
                let v = self.g.args(i)[k];
                stay.contains(&self.alias.peek(v))
            });
            if free && !bound {
                hoist.push(i);
                continue;
            }
            if reach == Reach::Pinned || reach == Reach::Group && !even {
                return false;
            }
            sum += cost::of(self.g, i);
            stay.extend(outs);
            keep.push(i);
        }
        if sum > COPIES {
            return false;
        }
        for &i in &hoist {
            self.g.append(head, i);
        }
        let merged = self.phis(middle);
        let mut maps: [Map<Val, Val>; 2] = Default::default();
        for &p in &merged {
            for side in 0..2 {
                let v = self.alias.of(self.g.args(p)[side]);
                maps[side].insert(self.g.inst(p).out, v);
            }
        }
        let mut copies: [Vec<Ins>; 2] = Default::default();
        for side in 0..2 {
            for &i in &keep {
                let inst = *self.g.inst(i);
                let args: Vec<Val> = self.g.args(i).to_vec();
                let args: Vec<Val> = args.iter().map(|&v| self.moved(v, &maps[side])).collect();
                let copy = self.g.make(inst.op, inst.bits, inst.n, &args, inst.info, inst.flags);
                self.alias.grow(self.g);
                let out = self.g.inst(copy).out;
                for k in 0..Val::from(inst.n) {
                    maps[side].insert(inst.out + k, out + k);
                }
                copies[side].push(copy);
            }
        }
        let targets = [0, 1].map(|s| Graph::last(&self.g.ifs[two as usize].arms[s]));
        self.sort_phis(join, targets);
        let results = self.phis(join);
        let mut arms = std::mem::take(&mut self.g.ifs[one as usize].arms);
        let mut later = std::mem::take(&mut self.g.ifs[two as usize].arms);
        let mut finals = [0; 2];
        if whole {
            let picks = [0, 1].map(|s| usize::from(known[s] == Some(false)));
            if picks[0] == picks[1] {
                self.g.ifs[one as usize].arms = arms;
                self.g.ifs[two as usize].arms = later;
                for (side, list) in copies.into_iter().enumerate() {
                    let _ = (side, list);
                }
                let k = self.g.konst(1, u64::from(picks[0] == 0));
                self.alias.grow(self.g);
                self.restore(middle, &hoist);
                self.g.ifs[two as usize].cond = k;
                return self.straighten(out);
            }
            for side in 0..2 {
                let arm = std::mem::take(&mut later[picks[side]]);
                self.rename(&arm, &maps[side]);
                let end = self.join_copies(&mut arms[side], &copies[side]);
                let _ = end;
                arms[side].extend(arm);
                finals[side] = Graph::last(&arms[side]);
            }
            for &q in &results {
                let args = [0, 1].map(|s| {
                    let v = self.g.args(q)[picks[s]];
                    self.moved(v, &maps[s])
                });
                self.g.set_args(q, &args);
            }
        } else {
            let away = 1 - into;
            let pick = usize::from(known[away] == Some(false));
            for arm in &later {
                self.rename(arm, &maps[into]);
            }
            self.join_copies(&mut arms[into], &copies[into]);
            self.join_copies(&mut arms[away], &copies[away]);
            let inner = self.g.block();
            let from = [Graph::last(&later[0]), Graph::last(&later[1])];
            self.g.blocks[inner as usize].preds = from.to_vec();
            for &q in &results {
                let args = self.g.args(q).to_vec();
                let inside: Vec<Val> = args.iter().map(|&v| self.moved(v, &maps[into])).collect();
                let outside = self.moved(args[pick], &maps[away]);
                let bits = self.g.inst(q).bits;
                let v = self.make(inner, Op::Phi, bits, &inside);
                let mut pair = [v; 2];
                pair[away] = outside;
                self.g.set_args(q, &pair);
            }
            let cond = self.moved(second, &maps[into]);
            let lanes = self.g.ifs[two as usize].lanes;
            let id = self.g.ifs.len() as u32;
            self.g.ifs.push(If { cond, arms: later, lanes });
            let start = self.g.block();
            arms[into].extend([Node::Block(start), Node::If(id), Node::Block(inner)]);
            finals = [0, 1].map(|s| Graph::last(&arms[s]));
        }
        for (k, &i) in keep.iter().enumerate() {
            let inst = *self.g.inst(i);
            for c in 0..Val::from(inst.n) {
                let pair = [0, 1].map(|s| self.g.inst(copies[s][k]).out + c);
                let ins = self.g.make(Op::Phi, inst.bits, 1, &pair, 0, 0);
                self.alias.grow(self.g);
                self.g.insts[ins as usize].block = join;
                self.g.blocks[join as usize].insts.insert(0, ins);
                let v = self.g.inst(ins).out;
                self.alias.set(inst.out + c, v);
            }
            self.g.insts[i as usize].block = DEAD;
        }
        for &p in merged.iter().rev() {
            let args = [0, 1].map(|s| maps[s][&self.g.inst(p).out]);
            self.g.set_args(p, &args);
            self.g.insts[p as usize].block = join;
            self.g.blocks[join as usize].insts.insert(0, p);
        }
        self.g.blocks[middle as usize].insts.clear();
        self.g.blocks[join as usize].preds = finals.to_vec();
        let lanes = self.g.ifs[two as usize].lanes;
        let branch = &mut self.g.ifs[one as usize];
        branch.arms = arms;
        branch.lanes |= whole && lanes;
        out.truncate(n - 3);
        out.push(Node::Block(join));
        for side in 0..2 {
            let arm = std::mem::take(&mut self.g.ifs[one as usize].arms[side]);
            let arm = self.tighten(arm);
            self.g.ifs[one as usize].arms[side] = arm;
        }
        true
    }

    fn restore(&mut self, middle: Blk, hoist: &[Ins]) {
        let moved: Set<Ins> = hoist.iter().copied().collect();
        self.g.blocks[middle as usize].insts.retain(|i| !moved.contains(i));
    }

    fn straighten(&mut self, out: &mut Region) -> bool {
        let n = out.len();
        let (Node::If(two), Node::Block(join)) = (out[n - 2], out[n - 1]) else { unreachable!() };
        let k = self.g.value(self.g.ifs[two as usize].cond).unwrap();
        let arm = std::mem::take(&mut self.g.ifs[two as usize].arms[usize::from(k == 0)]);
        out.truncate(n - 2);
        for node in arm {
            match node {
                Node::Block(b) => self.plain(out, b),
                other => out.push(other),
            }
        }
        self.plain(out, join);
        true
    }

    fn plain(&mut self, out: &mut Region, b: Blk) {
        if let Some(&Node::Block(a)) = out.last() {
            self.absorb(a, b);
        } else {
            out.push(Node::Block(b));
        }
    }

    fn tighten(&mut self, arm: Region) -> Region {
        let mut out = Vec::with_capacity(arm.len());
        for node in arm {
            match node {
                Node::Block(b) => self.block(&mut out, b),
                other => out.push(other),
            }
        }
        out
    }

    fn join_copies(&mut self, arm: &mut Region, list: &[Ins]) -> Blk {
        let end = Graph::last(arm);
        for &i in list {
            self.g.append(end, i);
        }
        end
    }

    fn moved(&mut self, v: Val, map: &Map<Val, Val>) -> Val {
        let v = self.alias.of(v);
        map.get(&v).copied().unwrap_or(v)
    }

    fn rename(&mut self, region: &[Node], map: &Map<Val, Val>) {
        if map.is_empty() {
            return;
        }
        for node in region {
            match *node {
                Node::Block(b) => {
                    let list = std::mem::take(&mut self.g.blocks[b as usize].insts);
                    for &i in &list {
                        for k in 0..self.g.args(i).len() {
                            let v = self.moved(self.g.args(i)[k], map);
                            self.g.args_mut(i)[k] = v;
                        }
                    }
                    self.g.blocks[b as usize].insts = list;
                }
                Node::If(i) => {
                    let cond = self.moved(self.g.ifs[i as usize].cond, map);
                    self.g.ifs[i as usize].cond = cond;
                    for side in 0..2 {
                        let arm = std::mem::take(&mut self.g.ifs[i as usize].arms[side]);
                        self.rename(&arm, map);
                        self.g.ifs[i as usize].arms[side] = arm;
                    }
                }
                Node::Loop(l) => {
                    let body = std::mem::take(&mut self.g.loops[l as usize].body);
                    self.rename(&body, map);
                    self.g.loops[l as usize].body = body;
                }
            }
        }
    }
}

pub(super) fn breaks(g: &Graph, region: &[Node]) -> bool {
    region.iter().any(|n| match *n {
        Node::Block(b) => g.blocks[b as usize].jump == Jump::Break,
        Node::If(i) => g.ifs[i as usize].arms.iter().any(|a| breaks(g, a)),
        Node::Loop(_) => false,
    })
}

pub(super) fn leaves(g: &Graph, region: &[Node]) -> bool {
    region.iter().any(|n| match *n {
        Node::Block(b) => matches!(g.blocks[b as usize].jump, Jump::Break | Jump::Continue),
        Node::If(i) => g.ifs[i as usize].arms.iter().any(|a| leaves(g, a)),
        Node::Loop(_) => false,
    })
}
