use crate::lane::maps::{HashMap, HashSet};

use super::super::ir::*;
use super::super::pass::{Among, Facts};
use super::Seen;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rep {
    Free,
    Bits(u32),
    Same(V),
    Any,
}

impl Rep {
    fn meet(self, other: Self) -> Self {
        match (self, other) {
            (Self::Free, x) | (x, Self::Free) => x,
            (a, b) if a == b => a,
            _ => Self::Any,
        }
    }

    fn agrees(self, other: Self) -> bool {
        self == Self::Free || other == Self::Free || self == other && self != Self::Any
    }
}

struct Walk<'s, 'a> {
    seen: &'s Seen<'a>,
    facts: &'s Facts,
    from: At,
    inside: Vec<bool>,
    join: At,
    whole: bool,
    edges: HashSet<(At, At)>,
    turned: HashMap<V, Rep>,
    memo: HashMap<V, Rep>,
}

fn near(op: Op) -> bool {
    matches!(op, Op::QuadLane(_) | Op::QuadAny | Op::LaneXor(0..32) | Op::Shuffle)
}

fn flood(f: &Func, start: At, join: At) -> Vec<bool> {
    let mut inside = vec![false; f.blocks.len()];
    let mut stack = vec![start];
    while let Some(b) = stack.pop() {
        if b != join && !std::mem::replace(&mut inside[b as usize], true) {
            stack.extend(successors(f.blocks[b as usize].end));
        }
    }
    inside
}

fn folded(op: Op, bits: &[u32]) -> Option<u32> {
    let truth = |on: bool| Some(u32::from(on));
    match (op, bits) {
        (Op::BNot, &[a]) => truth(a == 0),
        (Op::Not, &[a]) => Some(!a),
        (Op::BAnd, &[a, b]) => truth(a != 0 && b != 0),
        (Op::BOr, &[a, b]) => truth(a != 0 || b != 0),
        (Op::BXor, &[a, b]) => truth((a != 0) != (b != 0)),
        (Op::And, &[a, b]) => Some(a & b),
        (Op::Or, &[a, b]) => Some(a | b),
        (Op::Xor, &[a, b]) => Some(a ^ b),
        (Op::IAdd, &[a, b]) => Some(a.wrapping_add(b)),
        (Op::ISub, &[a, b]) => Some(a.wrapping_sub(b)),
        (Op::IMul, &[a, b]) => Some(a.wrapping_mul(b)),
        (Op::Shl, &[a, b]) if b < 32 => Some(a << b),
        (Op::Shr, &[a, b]) if b < 32 => Some(a >> b),
        (Op::UMin, &[a, b]) => Some(a.min(b)),
        (Op::UMax, &[a, b]) => Some(a.max(b)),
        (Op::BitCount, &[a]) => Some(a.count_ones()),
        (Op::Bits, &[a]) => Some(a),
        (Op::UCmp(c), &[a, b]) => truth(c.holds(a, b)),
        (Op::SCmp(c), &[a, b]) => truth(c.holds(a as i32, b as i32)),
        (Op::ScalarNonzero, all) => truth(all.iter().any(|&a| a != 0)),
        _ => None,
    }
}

fn idle_in(kind: Reduce, held: Rep) -> bool {
    let Rep::Bits(bits) = held else { return held == Rep::Free };
    match kind {
        Reduce::Add => bits == 0 || bits == 0x8000_0000,
        Reduce::Or | Reduce::Xor | Reduce::UMax => bits == 0,
        Reduce::And | Reduce::UMin => bits == u32::MAX,
        Reduce::SMin => bits == i32::MAX as u32,
        Reduce::SMax => bits == i32::MIN as u32,
        Reduce::Min => bits == f32::INFINITY.to_bits(),
        Reduce::Max => bits == f32::NEG_INFINITY.to_bits(),
    }
}

impl<'s, 'a> Walk<'s, 'a> {
    fn new(seen: &'s Seen<'a>, facts: &'s Facts, from: At, start: At, join: At, whole: bool) -> Self {
        let inside = flood(seen.f, start, join);
        let edges = [(from, start)].into_iter().collect();
        Self { seen, facts, from, inside, join, whole, edges, turned: HashMap::default(), memo: HashMap::default() }
    }

    fn has(&self, b: At) -> bool {
        self.inside.get(b as usize).copied().unwrap_or(false)
    }

    fn told(&self, v: V) -> Rep {
        match self.facts.get(&v) {
            Some(&on) => Rep::Bits(u32::from(on)),
            None => Rep::Same(v),
        }
    }

    fn held(&self, home: At) -> bool {
        self.seen.graph.dominates(home, self.from)
    }

    fn value(&mut self, v: V) -> Rep {
        let f = self.seen.f;
        if let Some(bits) = f.constant(v) {
            return Rep::Bits(bits);
        }
        if f.undefined(v) {
            return Rep::Free;
        }
        if !self.has(self.seen.early(v)) && (self.facts.contains_key(&v) || f.ty(v) != Ty::Bool && f.op(v) != Op::Select) {
            return self.told(v);
        }
        if let Some(&rep) = self.memo.get(&v) {
            return rep;
        }
        let inst = &f.insts[v.0 as usize];
        let rep = if inst.home != NOWHERE && self.has(inst.home) {
            if inst.op == Op::Phi {
                return self.turned.get(&v).copied().unwrap_or(if self.held(inst.home) { self.told(v) } else { Rep::Free });
            }
            let first = if self.held(inst.home) { self.told(v) } else { Rep::Free };
            if !self.arrives(inst.home) {
                first
            } else if inst.op.fixed_read() && self.unmoved(v) {
                self.told(v)
            } else if self.whole && near(inst.op) && inst.guard.is_none() && !self.seen.partial(inst.home) {
                match self.value(inst.args[0]) {
                    rep @ (Rep::Bits(_) | Rep::Free) => rep,
                    _ => Rep::Any,
                }
            } else {
                Rep::Any
            }
        } else if inst.home != NOWHERE {
            self.told(v)
        } else {
            self.computed(v)
        };
        self.memo.insert(v, rep);
        rep
    }

    fn unmoved(&mut self, v: V) -> bool {
        let f = self.seen.f;
        f.args(v).iter().all(|&a| match self.value(a) {
            Rep::Same(b) => a == b,
            Rep::Bits(bits) => f.constant(a) == Some(bits) || self.facts.contains_key(&a),
            _ => false,
        })
    }

    fn computed(&mut self, v: V) -> Rep {
        let f = self.seen.f;
        let op = f.op(v);
        if f.args(v).is_empty() {
            return self.told(v);
        }
        let args: Args = Args::from_slice(f.args(v));
        let reps: Vec<Rep> = args.iter().map(|&a| self.value(a)).collect();
        match (op, &reps[..]) {
            (Op::BAnd, reps) if reps.contains(&Rep::Bits(0)) => return Rep::Bits(0),
            (Op::BOr, reps) if reps.contains(&Rep::Bits(1)) => return Rep::Bits(1),
            (Op::BAnd, &[Rep::Bits(1), x] | &[x, Rep::Bits(1)]) => return x,
            (Op::BOr, &[Rep::Bits(0), x] | &[x, Rep::Bits(0)]) => return x,
            (Op::And | Op::IMul | Op::UMin, reps) if reps.contains(&Rep::Bits(0)) => return Rep::Bits(0),
            (Op::IAdd | Op::Or | Op::Xor | Op::UMax, &[Rep::Bits(0), x] | &[x, Rep::Bits(0)]) => return x,
            (Op::Select, &[Rep::Bits(on), a, b]) => return if on != 0 { a } else { b },
            (Op::Select, &[_, a, b]) if a == b && a != Rep::Any => return a,
            _ => {}
        }
        if reps.contains(&Rep::Free) {
            return Rep::Free;
        }
        let bits: Option<Vec<u32>> = reps.iter().map(|&rep| if let Rep::Bits(bits) = rep { Some(bits) } else { None }).collect();
        if let Some(done) = bits.and_then(|bits| folded(op, &bits)) {
            return Rep::Bits(done);
        }
        if self.unmoved(v) { self.told(v) } else { Rep::Any }
    }

    fn arrives(&self, b: At) -> bool {
        self.seen.f.blocks[b as usize].preds.iter().any(|&p| self.edges.contains(&(p, b)))
    }

    fn arrived(&mut self, b: At, phi: V) -> Rep {
        let f = self.seen.f;
        let mut all = Rep::Free;
        for (k, &p) in f.blocks[b as usize].preds.iter().enumerate() {
            if self.edges.contains(&(p, b)) {
                all = all.meet(self.value(f.args(phi)[k]));
            }
        }
        all
    }

    fn settle(&mut self) -> bool {
        let f = self.seen.f;
        let order: Vec<At> = self.seen.graph.order.iter().copied().filter(|&b| self.has(b)).collect();
        for _ in 0..4 * order.len() + 16 {
            let mut again = false;
            self.memo.clear();
            for &b in &order {
                if !self.arrives(b) {
                    continue;
                }
                for &p in &f.blocks[b as usize].phis {
                    let mut next = self.arrived(b, p);
                    if self.held(b) {
                        next = next.meet(self.told(p));
                    }
                    let old = self.turned.get(&p).copied().unwrap_or(Rep::Free);
                    let next = old.meet(next);
                    if self.turned.insert(p, next) != Some(next) {
                        self.memo.clear();
                        again = true;
                    }
                }
                match f.blocks[b as usize].end {
                    End::Jump(to) => again |= self.edges.insert((b, to)),
                    End::If(c, yes, no) => {
                        let rep = self.value(c);
                        if !matches!(rep, Rep::Bits(0)) {
                            again |= self.edges.insert((b, yes));
                        }
                        if !matches!(rep, Rep::Bits(1..)) {
                            again |= self.edges.insert((b, no));
                        }
                    }
                    End::Stop if self.join as usize == f.blocks.len() => {}
                    _ => return false,
                }
            }
            if !again {
                return true;
            }
        }
        false
    }

    fn led(&mut self, lane: V) -> bool {
        let f = self.seen.f;
        let inst = &f.insts[lane.0 as usize];
        if inst.op != Op::Reduce(Reduce::UMin) || inst.guard.is_some() {
            return false;
        }
        let own = inst.args[0];
        let &[on, place, none] = f.args(own) else { return false };
        let elects = f.op(own) == Op::Select && f.op(place) == Op::Input(Input::LaneInWave) && f.is(none, u32::MAX);
        elects && self.value(on) == Rep::Bits(0)
    }

    fn quiet(&mut self) -> bool {
        let f = self.seen.f;
        self.memo.clear();
        let order: Vec<At> = self.seen.graph.order.iter().copied().filter(|&b| self.has(b) && self.arrives(b)).collect();
        for b in order {
            for &v in &f.blocks[b as usize].body {
                if !self.seen.live[v.0 as usize] {
                    continue;
                }
                let inst = &f.insts[v.0 as usize];
                if inst.guard.is_some_and(|guard| self.value(guard) == Rep::Bits(0)) {
                    continue;
                }
                if inst.op.writes() && inst.op != Op::Fence {
                    return false;
                }
                let first = inst.args.first().copied();
                let still = match inst.op {
                    op if self.whole && near(op) => true,
                    Op::AnyLane | Op::MaskWord(_) | Op::HalfMask | Op::Prefix | Op::QuadAny => self.value(first.unwrap()) == Rep::Bits(0),
                    Op::Reduce(kind) | Op::ReduceHalf(kind) => {
                        let held = self.value(first.unwrap());
                        idle_in(kind, held)
                    }
                    Op::First => self.seen.even(first.unwrap(), Among::Wave),
                    Op::ReadLane => self.seen.even(first.unwrap(), Among::Wave) || self.led(inst.args[1]),
                    Op::Sample(how) => how.gather.is_some() || !matches!(how.lod, Lod::Implicit | Lod::Bias),
                    Op::QueryLod(_) => false,
                    op => !op.lanes(),
                };
                if !still {
                    return false;
                }
            }
        }
        true
    }

    fn kept(&mut self) -> bool {
        let f = self.seen.f;
        if !self.has(self.from) {
            return true;
        }
        let mut stack: Vec<V> = Vec::new();
        for &b in &self.seen.graph.order {
            let block = &f.blocks[b as usize];
            if !self.has(b) {
                for &v in block.body.iter().filter(|v| self.seen.live[v.0 as usize]) {
                    let inst = &f.insts[v.0 as usize];
                    stack.extend(inst.args.iter().chain(&inst.guard).copied());
                }
                if let End::If(c, ..) = block.end {
                    stack.push(c);
                }
            }
            for &p in block.phis.iter().filter(|p| self.seen.live[p.0 as usize]) {
                for (&from, &a) in block.preds.iter().zip(f.args(p)) {
                    if !self.has(from) {
                        stack.push(a);
                    }
                }
            }
        }
        let mut known = HashSet::default();
        while let Some(v) = stack.pop() {
            if !known.insert(v) {
                continue;
            }
            let inst = &f.insts[v.0 as usize];
            if inst.home == NOWHERE {
                stack.extend(inst.args.iter().copied());
            } else if self.has(inst.home) && (!self.held(inst.home) || !self.value(v).agrees(self.told(v))) {
                return false;
            }
        }
        true
    }

    fn leaves(&mut self) -> Vec<Rep> {
        let f = self.seen.f;
        if self.join as usize >= f.blocks.len() {
            return Vec::new();
        }
        let phis: Vec<V> = f.blocks[self.join as usize].phis.iter().copied().filter(|p| self.seen.live[p.0 as usize]).collect();
        phis.into_iter().map(|p| self.arrived(self.join, p)).collect()
    }
}

pub(in crate::lane) fn idles(seen: &Seen, b: At, go: At, skip: At, facts: &Facts, vote: V, whole: bool) -> bool {
    let join = seen.after(b);
    if go == skip {
        return true;
    }
    let mut there = Walk::new(seen, facts, b, go, join, whole);
    let mut here = Walk::new(seen, facts, b, skip, join, whole);
    let both = there.inside.iter().zip(&here.inside).any(|(a, b)| *a && *b);
    if both || here.has(b) || !there.settle() || !here.settle() {
        return false;
    }
    if there.has(b) && there.arrives(b) && there.value(vote) != Rep::Bits(0) {
        return false;
    }
    if !there.quiet() || !here.quiet() || !there.kept() {
        return false;
    }
    let (first, second) = (there.leaves(), here.leaves());
    first.into_iter().zip(second).all(|(a, b)| a.agrees(b))
}
