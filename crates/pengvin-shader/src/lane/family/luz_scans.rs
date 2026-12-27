use crate::lane::maps::{HashMap, HashSet};

use super::super::flow::{swap_uses, swap_values};
use super::super::ir::*;
use super::super::pass::{Among, Facts, learn};
use super::super::{Refused, refuse};
use super::luz_tables::whole;
use super::{Idiom, Seen, Site, Turns};
use crate::spirv::{ShaderOptions, ShaderStage};

const DEEP: u32 = 256;
const MOST_CASES: usize = 24;
const OWN: u32 = 0;
const HALF: u32 = 1;

pub(super) struct Scans;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Val {
    Free,
    Bits(u32),
    Same(V),
    Any,
}

impl Val {
    fn meet(self, other: Self) -> Self {
        match (self, other) {
            (Self::Free, x) | (x, Self::Free) => x,
            (a, b) if a == b => a,
            _ => Self::Any,
        }
    }
}

struct Scan {
    left: V,
    union: V,
    before: At,
    latch: At,
    test: At,
    out: At,
    first: bool,
}

#[derive(Default)]
struct Marks {
    index: HashSet<V>,
    bit: HashSet<V>,
}

#[derive(Clone, Default)]
struct Case {
    facts: Facts,
    flags: Vec<V>,
    ways: HashMap<At, usize>,
}

fn unmasked(f: &Func, v: V) -> V {
    if f.op(v) == Op::And && f.is(f.args(v)[1], 31) { f.args(v)[0] } else { v }
}

fn is_index(f: &Func, v: V, left: V) -> bool {
    let v = unmasked(f, v);
    f.op(v) == Op::LowBit && f.args(v)[0] == left
}

fn is_bit(f: &Func, v: V, left: V) -> bool {
    f.op(v) == Op::Shl && f.is(f.args(v)[0], 1) && is_index(f, f.args(v)[1], left)
}

fn below(f: &Func, v: V, left: V) -> bool {
    let of = f.args(v);
    match f.op(v) {
        Op::IAdd => of[0] == left && f.is(of[1], u32::MAX),
        Op::ISub => of[0] == left && f.is(of[1], 1),
        _ => false,
    }
}

pub(super) fn lowered(f: &Func, next: V, left: V) -> bool {
    let of = f.args(next);
    match f.op(next) {
        Op::Xor => of[0] == left && is_bit(f, of[1], left) || of[1] == left && is_bit(f, of[0], left),
        Op::ISub => of[0] == left && is_bit(f, of[1], left),
        Op::And => [(of[0], of[1]), (of[1], of[0])].into_iter().any(|(a, b)| {
            a == left && (below(f, b, left) || f.op(b) == Op::Not && is_bit(f, f.args(b)[0], left))
        }),
        _ => false,
    }
}

fn compared(f: &Func, c: V) -> Option<(V, V, bool)> {
    match f.op(c) {
        Op::UCmp(Cmp::Eq) | Op::SCmp(Cmp::Eq) => Some((f.args(c)[0], f.args(c)[1], true)),
        Op::UCmp(Cmp::Ne) | Op::SCmp(Cmp::Ne) => Some((f.args(c)[0], f.args(c)[1], false)),
        _ => None,
    }
}

fn spent(f: &Func, c: V, left: V, next: V) -> Option<bool> {
    let (a, b, same) = compared(f, c)?;
    let done = [(a, b), (b, a)].into_iter().any(|(x, y)| x == next && f.is(y, 0) || x == left && is_bit(f, y, left));
    done.then_some(same)
}

fn empty(f: &Func, c: V, left: V) -> Option<bool> {
    let (a, b, same) = compared(f, c)?;
    (a == left && f.is(b, 0) || b == left && f.is(a, 0)).then_some(same)
}

pub(super) fn leaving(seen: &Seen, l: &Turns, left: V, next: V) -> Option<(At, At, bool)> {
    let f = seen.f;
    l.exits.iter().find_map(|&(test, out)| {
        let End::If(c, yes, no) = f.blocks[test as usize].end else { return None };
        if yes == no {
            return None;
        }
        let (c, on) = super::straight(f, c);
        let leaves = (yes == out) == on;
        if test == l.header && empty(f, c, left) == Some(leaves) {
            return Some((test, out, true));
        }
        (spent(f, c, left, next) == Some(leaves)).then_some((test, out, false))
    })
}

fn closed(seen: &Seen, left: V, next: V, test: At) -> bool {
    let f = seen.f;
    let ends = |v: V| {
        let uses = seen.uses(v);
        uses.ends.iter().all(|&b| b == test)
            && uses.values.iter().all(|&u| f.op(u) == Op::BNot && seen.uses(u).values.is_empty() && seen.uses(u).ends.iter().all(|&b| b == test))
    };
    let asks = |v: V| spent(f, v, left, next).is_some() || empty(f, v, left).is_some();
    let own = |u: V| {
        u == next
            || f.op(u) == Op::LowBit
            || below(f, u, left) && seen.uses(u).values.iter().all(|&w| w == next)
            || asks(u) && ends(u)
    };
    let uses = seen.uses(left);
    uses.ends.is_empty()
        && uses.values.iter().all(|&u| own(u))
        && seen.uses(next).ends.is_empty()
        && seen.uses(next).values.iter().all(|&u| u == left || asks(u) && ends(u))
}

fn asked_once(seen: &Seen, union: V, left: V) -> bool {
    let f = seen.f;
    let uses = seen.uses(union);
    uses.ends.is_empty()
        && uses.values.iter().all(|&u| u == left || compared(f, u).is_some_and(|(a, b, _)| f.is(a, 0) || f.is(b, 0)))
}

fn scan(seen: &Seen, l: &Turns) -> Option<Scan> {
    let f = seen.f;
    let (before, &[latch]) = (l.before?, &l.latches[..]) else { return None };
    let header = &f.blocks[l.header as usize];
    if header.preds.len() != 2 {
        return None;
    }
    let from = |b: At, phi: V| header.preds.iter().position(|&p| p == b).map(|k| f.args(phi)[k]);
    header.phis.iter().copied().filter(|p| seen.live[p.0 as usize] && f.ty(*p) == Ty::U32).find_map(|left| {
        let (union, next) = (from(before, left)?, from(latch, left)?);
        if f.op(union) != Op::Reduce(Reduce::Or) || f.insts[union.0 as usize].guard.is_some() || !lowered(f, next, left) {
            return None;
        }
        let (test, out, first) = leaving(seen, l, left, next)?;
        (closed(seen, left, next, test) && asked_once(seen, union, left))
            .then_some(Scan { left, union, before, latch, test, out, first })
    })
}

pub(super) fn alone(seen: &Seen, l: &Turns) -> bool {
    let f = seen.f;
    l.blocks.iter().all(|&b| {
        f.blocks[b as usize].body.iter().filter(|v| seen.live[v.0 as usize]).all(|&v| {
            let op = f.op(v);
            let beside = match op {
                Op::LoadShared | Op::RayGet { .. } | Op::QueryLod(_) => true,
                Op::Sample(how) => how.gather.is_none() && matches!(how.lod, Lod::Implicit | Lod::Bias),
                Op::Memory { coherent, .. } | Op::Typed { coherent, .. } | Op::ImageRead { coherent, .. } => coherent,
                op => op.writes() || op.lanes(),
            };
            !beside
        })
    })
}

fn learn_way(seen: &Seen, facts: &mut Facts, b: At, k: usize) {
    let f = seen.f;
    let top = seen.graph.idom[b as usize];
    let (mut to, mut at) = (b, f.blocks[b as usize].preds[k]);
    loop {
        if let End::If(c, yes, no) = f.blocks[at as usize].end
            && yes != no
        {
            learn(f, facts, c, yes == to);
        }
        let &[up] = &f.blocks[at as usize].preds[..] else { return };
        if at == top {
            return;
        }
        (to, at) = (at, up);
    }
}

fn picks(seen: &Seen, l: &Turns, v: V) -> Option<At> {
    let f = seen.f;
    let home = f.insts[v.0 as usize].home;
    let settled = f.op(v) == Op::Phi
        && home != NOWHERE
        && !l.has(home)
        && seen.graph.dominates(home, l.header)
        && seen.loops().iter().all(|other| other.header != home)
        && f.blocks[home as usize].preds.iter().all(|&p| seen.graph.reached(p));
    settled.then_some(home)
}

fn arm(seen: &Seen, b: At, v: V, k: usize, case: &Case) -> Case {
    let f = seen.f;
    let mut next = case.clone();
    next.ways.insert(b, k);
    learn_way(seen, &mut next.facts, b, k);
    let from = f.args(v)[k];
    next.flags.extend(f.blocks[b as usize].phis.iter().copied().filter(|&p| f.args(p)[k] == from));
    next
}

fn shared_masks(seen: &Seen, flags: V) -> HashSet<V> {
    let f = seen.f;
    let mut out = HashSet::default();
    let mut stack = vec![flags];
    while let Some(v) = stack.pop() {
        let of = f.args(v);
        match f.op(v) {
            Op::And => {
                for &x in of {
                    if seen.even(x, Among::Wave) { out.insert(x); } else { stack.push(x) }
                }
            }
            Op::Select if f.is(of[2], 0) => stack.push(of[1]),
            Op::Select if f.is(of[1], 0) => stack.push(of[2]),
            _ => {}
        }
    }
    out
}

fn zeros(seen: &Seen, l: &Turns, flags: V) -> Option<Vec<Case>> {
    let f = seen.f;
    let shared = shared_masks(seen, flags);
    let mut open = vec![(vec![flags], Case::default())];
    let mut done = Vec::new();
    while let Some((mut todo, mut case)) = open.pop() {
        if open.len() + done.len() > MOST_CASES {
            return None;
        }
        let Some(v) = todo.pop() else {
            done.push(case);
            continue;
        };
        case.flags.push(v);
        let of = f.args(v);
        match f.op(v) {
            Op::Select => {
                for (on, x) in [(true, of[1]), (false, of[2])] {
                    if case.facts.get(&of[0]) != Some(&!on) {
                        let (mut todo, mut next) = (todo.clone(), case.clone());
                        learn(f, &mut next.facts, of[0], on);
                        todo.push(x);
                        open.push((todo, next));
                    }
                }
            }
            Op::And => {
                for &x in of.iter().filter(|x| !shared.contains(x)) {
                    let mut todo = todo.clone();
                    todo.push(x);
                    open.push((todo, case.clone()));
                }
            }
            Op::Or => {
                todo.extend(of.iter().copied());
                open.push((todo, case));
            }
            Op::Phi => {
                let Some(b) = picks(seen, l, v) else {
                    open.push((todo, case));
                    continue;
                };
                for (k, &x) in of.iter().enumerate() {
                    if case.ways.get(&b).is_none_or(|&way| way == k) {
                        let mut todo = todo.clone();
                        todo.push(x);
                        open.push((todo, arm(seen, b, v, k, &case)));
                    }
                }
            }
            _ => open.push((todo, case)),
        }
    }
    Some(done)
}

fn ones(seen: &Seen, l: &Turns, flags: V) -> Case {
    let f = seen.f;
    let mut case = Case::default();
    let mut todo = vec![flags];
    while let Some(v) = todo.pop() {
        case.flags.push(v);
        let of = f.args(v);
        match f.op(v) {
            Op::And => todo.extend(of.iter().copied()),
            Op::Select if f.is(of[2], 0) => {
                learn(f, &mut case.facts, of[0], true);
                todo.push(of[1]);
            }
            Op::Select if f.is(of[1], 0) => {
                learn(f, &mut case.facts, of[0], false);
                todo.push(of[2]);
            }
            Op::Phi => {
                let some: Vec<usize> = (0..of.len()).filter(|&k| !f.is(of[k], 0)).collect();
                if let (Some(b), &[k]) = (picks(seen, l, v), &some[..]) {
                    case = arm(seen, b, v, k, &case);
                    todo.push(of[k]);
                }
            }
            _ => {}
        }
    }
    case
}

fn tested(f: &Func, v: V, marks: &Marks) -> Option<V> {
    let of = f.args(v);
    match f.op(v) {
        Op::UBits if f.is(of[2], 1) && marks.index.contains(&of[1]) => Some(of[0]),
        Op::And if f.is(of[1], 1) && f.op(of[0]) == Op::Shr && marks.index.contains(&f.args(of[0])[1]) => Some(f.args(of[0])[0]),
        Op::And if marks.bit.contains(&of[1]) => Some(of[0]),
        Op::And if marks.bit.contains(&of[0]) => Some(of[1]),
        _ => None,
    }
}

fn marks(f: &Func, left: V) -> Marks {
    let mut out = Marks::default();
    for (k, inst) in f.insts.iter().enumerate() {
        let v = V(k as u32);
        if matches!(inst.op, Op::LowBit | Op::And) && is_index(f, v, left) {
            out.index.insert(v);
        } else if inst.op == Op::Shl && is_bit(f, v, left) {
            out.bit.insert(v);
        }
    }
    out
}

struct Turn<'a, 'b> {
    seen: &'a Seen<'b>,
    l: &'a Turns,
    scan: &'a Scan,
    marks: &'a Marks,
    case: &'a Case,
    met: HashMap<V, Val>,
    memo: HashMap<V, Val>,
    edges: HashSet<(At, At)>,
}

impl Turn<'_, '_> {
    fn value(&mut self, v: V, depth: u32) -> Val {
        let f = self.seen.f;
        if let Some(bits) = f.constant(v) {
            return Val::Bits(bits);
        }
        if f.undefined(v) {
            return Val::Free;
        }
        if let Some(&on) = self.case.facts.get(&v) {
            return Val::Bits(u32::from(on));
        }
        if let Some(&known) = self.memo.get(&v) {
            return known;
        }
        if depth == 0 {
            return Val::Any;
        }
        let home = f.insts[v.0 as usize].home;
        let made = if home == NOWHERE {
            self.computed(v, depth - 1)
        } else if f.op(v) != Op::Phi || home == self.l.header {
            Val::Same(v)
        } else if self.l.has(home) {
            self.met.get(&v).copied().unwrap_or(Val::Any)
        } else if let Some(&k) = self.case.ways.get(&home) {
            self.value(f.args(v)[k], depth - 1)
        } else {
            Val::Same(v)
        };
        self.memo.insert(v, made);
        made
    }

    fn cleared(&mut self, flags: V, depth: u32) -> Option<Val> {
        if self.case.flags.contains(&flags) {
            return Some(Val::Bits(0));
        }
        match self.value(flags, depth) {
            Val::Free => Some(Val::Free),
            Val::Bits(0) => Some(Val::Bits(0)),
            Val::Same(v) if self.case.flags.contains(&v) => Some(Val::Bits(0)),
            _ => None,
        }
    }

    fn computed(&mut self, v: V, depth: u32) -> Val {
        let f = self.seen.f;
        let op = f.op(v);
        if f.args(v).is_empty() {
            return Val::Same(v);
        }
        if let Some(flags) = tested(f, v, self.marks)
            && let Some(known) = self.cleared(flags, depth)
        {
            return known;
        }
        let args = Args::from_slice(f.args(v));
        if op == Op::Select {
            let on = self.value(args[0], depth);
            if let Val::Bits(on) = on {
                return self.value(args[if on != 0 { 1 } else { 2 }], depth);
            }
            let either = self.value(args[1], depth).meet(self.value(args[2], depth));
            if either != Val::Any || on == Val::Free {
                return either;
            }
        }
        let of: Vec<Val> = args.iter().map(|&a| self.value(a, depth)).collect();
        match (op, &of[..]) {
            (Op::BAnd | Op::And | Op::IMul | Op::UMin, of) if of.contains(&Val::Bits(0)) => return Val::Bits(0),
            (Op::BOr, of) if of.contains(&Val::Bits(1)) => return Val::Bits(1),
            (Op::BAnd, &[Val::Bits(1), x] | &[x, Val::Bits(1)]) => return x,
            (Op::BOr | Op::BXor | Op::IAdd | Op::Or | Op::Xor | Op::UMax, &[Val::Bits(0), x] | &[x, Val::Bits(0)]) => return x,
            _ => {}
        }
        if of.contains(&Val::Any) {
            return Val::Any;
        }
        if of.contains(&Val::Free) {
            return Val::Free;
        }
        let bits: Option<Vec<u32>> = of.iter().map(|&x| if let Val::Bits(bits) = x { Some(bits) } else { None }).collect();
        if let Some(bits) = bits {
            return whole(op, &bits).map_or(Val::Any, Val::Bits);
        }
        let kept = args.iter().zip(&of).all(|(&a, &x)| x == Val::Same(a) || f.constant(a).is_some());
        if kept { Val::Same(v) } else { Val::Any }
    }

    fn arrive(&mut self, b: At) -> bool {
        let seen = self.seen;
        let f = seen.f;
        let block = &f.blocks[b as usize];
        let ways: Vec<usize> = (0..block.preds.len()).filter(|&k| self.edges.contains(&(block.preds[k], b))).collect();
        for &phi in block.phis.iter().filter(|p| seen.live[p.0 as usize]) {
            let mut all = Val::Free;
            for &k in &ways {
                all = all.meet(self.value(f.args(phi)[k], DEEP));
            }
            self.met.insert(phi, all);
        }
        !ways.is_empty()
    }

    fn passes(&mut self) -> bool {
        let (seen, l) = (self.seen, self.l);
        let f = seen.f;
        for &b in &l.blocks {
            if b != l.header {
                if !self.arrive(b) {
                    continue;
                }
                if seen.loops().iter().any(|other| other.header == b) {
                    return false;
                }
            }
            let ways = match f.blocks[b as usize].end {
                End::Jump(to) => vec![to],
                End::If(..) if self.scan.first && b == self.scan.test => {
                    successors(f.blocks[b as usize].end).into_iter().filter(|&to| l.has(to)).collect()
                }
                End::If(c, yes, no) => match self.value(c, DEEP) {
                    Val::Bits(on) => vec![if on != 0 { yes } else { no }],
                    _ => vec![yes, no],
                },
                End::Stop | End::Open => return false,
            };
            for to in ways {
                if !l.has(to) && (b, to) != (self.scan.test, self.scan.out) {
                    return false;
                }
                self.edges.insert((b, to));
            }
        }
        true
    }

    fn keeps(&mut self) -> bool {
        let (seen, scan) = (self.seen, self.scan);
        let f = seen.f;
        let header = &f.blocks[self.l.header as usize];
        if !self.edges.contains(&(scan.latch, self.l.header)) {
            return false;
        }
        let Some(k) = header.preds.iter().position(|&p| p == scan.latch) else { return false };
        header.phis.iter().filter(|&&p| seen.live[p.0 as usize] && p != scan.left).all(|&p| {
            let next = self.value(f.args(p)[k], DEEP);
            next == Val::Same(p) || next == Val::Free
        })
    }
}

fn idle(seen: &Seen, l: &Turns, scan: &Scan) -> bool {
    let marks = marks(seen.f, scan.left);
    let Some(cases) = zeros(seen, l, seen.f.args(scan.union)[0]) else { return false };
    cases.iter().all(|case| {
        let mut turn = Turn { seen, l, scan, marks: &marks, case, met: HashMap::default(), memo: HashMap::default(), edges: HashSet::default() };
        turn.passes() && turn.keeps()
    })
}

fn nexts(f: &Func, header: At, latch: At, left: V, live: impl Fn(V) -> bool) -> Option<HashMap<V, V>> {
    let block = &f.blocks[header as usize];
    let k = block.preds.iter().position(|&p| p == latch)?;
    let mut out = HashMap::default();
    for &phi in block.phis.iter().filter(|&&p| p != left && live(p)) {
        let next = f.args(phi)[k];
        if next != phi
            && let Some(other) = out.insert(next, phi)
            && f.args(other) != f.args(phi)
        {
            return None;
        }
    }
    Some(out)
}

fn told_after(seen: &Seen, l: &Turns, scan: &Scan) -> Option<Vec<V>> {
    let f = seen.f;
    let live = |v: V| seen.live[v.0 as usize];
    let mut nexts = nexts(f, l.header, scan.latch, scan.left, live)?;
    nexts.retain(|&next, _| l.has(seen.early(next)));
    let (mut later, mut there) = (Vec::new(), Vec::new());
    for &b in &seen.graph.order {
        let block = &f.blocks[b as usize];
        if !l.has(b) {
            for &v in block.body.iter().filter(|&&v| live(v)) {
                let inst = &f.insts[v.0 as usize];
                later.extend(inst.args.iter().chain(&inst.guard).copied());
            }
            if let End::If(c, ..) = block.end {
                later.push(c);
            }
        }
        for &phi in block.phis.iter().filter(|&&p| live(p)) {
            for (&p, &a) in block.preds.iter().zip(f.args(phi)) {
                if !l.has(p) {
                    later.push(a);
                } else if (p, b) == (scan.test, scan.out) {
                    there.push(a);
                }
            }
        }
    }
    let mut held = Vec::new();
    for (direct, start) in [(true, later), (false, there)] {
        let mut stack = start;
        let mut known = HashSet::default();
        while let Some(v) = stack.pop() {
            if !l.has(seen.early(v)) || !known.insert(v) {
                continue;
            }
            if let Some(&phi) = nexts.get(&v) {
                if direct && l.exits.len() > 1 {
                    return None;
                }
                if !held.contains(&phi) {
                    held.push(phi);
                }
            } else if f.insts[v.0 as usize].home == NOWHERE {
                stack.extend(f.args(v).iter().copied());
            } else {
                return None;
            }
        }
    }
    Some(held)
}

fn by_record(seen: &Seen, l: &Turns, scan: &Scan) -> bool {
    let f = seen.f;
    let marks = marks(f, scan.left);
    l.blocks.iter().any(|&b| {
        f.blocks[b as usize].body.iter().filter(|v| seen.live[v.0 as usize] && f.op(**v).reads()).any(|&v| {
            let mut stack = f.args(v).to_vec();
            let mut known = HashSet::default();
            while let Some(v) = stack.pop() {
                if marks.index.contains(&v) {
                    return true;
                }
                if f.insts[v.0 as usize].home == NOWHERE && known.insert(v) {
                    stack.extend(f.args(v).iter().copied());
                }
            }
            false
        })
    })
}

fn each_its_own(seen: &Seen, l: &Turns, scan: &Scan) -> bool {
    let f = seen.f;
    let header = &f.blocks[l.header as usize];
    let Some(k) = header.preds.iter().position(|&p| p == scan.latch) else { return false };
    let mut carried = header.phis.iter().filter(|&&p| seen.live[p.0 as usize] && p != scan.left).peekable();
    carried.peek().is_some() && carried.all(|&p| !seen.even(f.args(p)[k], Among::Wave)) && by_record(seen, l, scan)
}

fn site(seen: &Seen, l: &Turns) -> Option<Site> {
    let f = seen.f;
    let scan = scan(seen, l)?;
    if !alone(seen, l) {
        return None;
    }
    let own = seen.opts.stage == ShaderStage::Compute && (idle(seen, l, &scan) || each_its_own(seen, l, &scan));
    if !own && !f.paired {
        return None;
    }
    let held = if scan.first { Vec::new() } else { told_after(seen, l, &scan)? };
    let mut out = Site { entry: l.header, exit: scan.out, ..Site::default() };
    let known = if own { ones(seen, l, f.args(scan.union)[0]) } else { Case::default() };
    let facts: Vec<(V, bool)> = known.facts.into_iter().collect();
    out.values = vec![scan.left];
    out.values.extend(&held);
    out.values.extend(facts.iter().map(|fact| fact.0));
    out.values.extend(&known.flags);
    out.words = vec![
        if own { OWN } else { HALF },
        scan.before,
        scan.latch,
        scan.test,
        u32::from(scan.first),
        held.len() as u32,
        facts.len() as u32,
    ];
    out.words.extend(facts.iter().map(|fact| u32::from(fact.1)));
    out.words.extend(&l.blocks);
    Some(out)
}

pub(super) fn instead(f: &mut Func, from: At, old: At, new: At) {
    let to = |b: At| if b == old { new } else { b };
    let end = match f.blocks[from as usize].end {
        End::Jump(b) => End::Jump(to(b)),
        End::If(c, yes, no) => End::If(c, to(yes), to(no)),
        end => end,
    };
    f.blocks[from as usize].end = end;
}

fn after(f: &mut Func, spot: V, new: &[V]) {
    let home = f.insts[spot.0 as usize].home;
    let body = &mut f.blocks[home as usize].body;
    let k = body.iter().position(|&v| v == spot).map_or(body.len(), |k| k + 1);
    body.splice(k..k, new.iter().copied());
}

impl Idiom for Scans {
    fn name(&self) -> &'static str {
        "lights of a wave read by the lanes they reach"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        if !matches!(seen.opts.stage, ShaderStage::Compute | ShaderStage::Pixel) {
            return Vec::new();
        }
        if !seen.f.insts.iter().any(|inst| inst.op == Op::Reduce(Reduce::Or)) {
            return Vec::new();
        }
        let mut loops: Vec<&Turns> = seen.loops().iter().collect();
        loops.sort_by_key(|l| (std::cmp::Reverse(l.depth), l.header));
        let mut taken: HashSet<At> = HashSet::default();
        let mut out = Vec::new();
        for l in loops {
            let Some(site) = site(seen, l) else { continue };
            let mut own: HashSet<At> = l.blocks.iter().copied().collect();
            own.extend([site.words[1], site.exit]);
            if own.is_disjoint(&taken) {
                taken.extend(own);
                out.push(site);
            }
        }
        out
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let &[kind, before, latch, test, first, held, facts, ref rest @ ..] = &site.words[..] else { return refuse("a scan cut short") };
        let (header, out, left) = (site.entry, site.exit, site.values[0]);
        let (held, told) = site.values[1..].split_at(held as usize);
        let (known, flags) = told.split_at(facts as usize);
        let (ways, blocks) = rest.split_at(facts as usize);
        let Some(k) = f.blocks[header as usize].preds.iter().position(|&p| p == before) else { return refuse("a scan entered another way") };
        let union = f.args(left)[k];
        if f.op(union) != Op::Reduce(Reduce::Or) {
            return refuse("a scan of something that is no union");
        }
        let inside: HashSet<At> = blocks.iter().copied().collect();
        let (mine, home) = (f.args(union)[0], f.insts[union.0 as usize].home);
        let zero = f.word(0);
        let some = f.b(Op::UCmp(Cmp::Ne), &[mine, zero]);
        let any = f.raw(Op::AnyLane, Ty::Bool, Args::from_slice(&[some]), home);
        after(f, union, &[any]);
        let set = if kind == OWN {
            mine
        } else {
            let half = f.raw(Op::ReduceHalf(Reduce::Or), Ty::U32, Args::from_slice(&[mine]), home);
            after(f, union, &[half]);
            half
        };
        let none = f.not(any);
        let mut swaps = HashMap::default();
        for (n, inst) in f.insts.iter().enumerate() {
            if inst.args.contains(&union)
                && let Some((a, b, same)) = compared(f, V(n as u32))
                && (f.is(a, 0) || f.is(b, 0))
            {
                swaps.insert(V(n as u32), if same { none } else { any });
            }
        }
        swap_values(f, &swaps);
        f.insts[left.0 as usize].args[k] = set;
        if first == 0 {
            let (gate, join) = (f.block(), f.block());
            instead(f, before, header, gate);
            f.blocks[header as usize].preds[k] = gate;
            f.blocks[gate as usize].preds.push(before);
            let on = f.b(Op::UCmp(Cmp::Ne), &[set, zero]);
            f.blocks[gate as usize].end = End::If(on, header, join);
            instead(f, test, out, join);
            let Some(from) = f.blocks[out as usize].preds.iter().position(|&p| p == test) else { return refuse("a scan left another way") };
            f.blocks[out as usize].preds[from] = join;
            f.blocks[join as usize].preds.extend([test, gate]);
            f.blocks[join as usize].end = End::Jump(out);
            let Some(again) = f.blocks[header as usize].preds.iter().position(|&p| p == latch) else { return refuse("a scan with no way back") };
            let mut later = HashMap::default();
            let mut made = HashSet::default();
            for &phi in held {
                let (start, next) = (f.args(phi)[k], f.args(phi)[again]);
                let ty = f.ty(phi);
                let last = f.phi(join, ty);
                f.insts[last.0 as usize].args = Args::from_slice(&[next, start]);
                later.insert(next, last);
                made.insert(last);
            }
            swap_uses(f, &later, |b| !inside.contains(&b), &made);
        }
        if kind != OWN {
            return Ok(());
        }
        let mut sure: HashMap<V, V> = HashMap::default();
        for (&c, &on) in known.iter().zip(ways) {
            let on = f.yes(on != 0);
            sure.insert(c, on);
        }
        let (marks, one) = (marks(f, left), f.word(1));
        for n in 0..f.insts.len() {
            let v = V(n as u32);
            if let Some(of) = tested(f, v, &marks).filter(|of| flags.contains(of)) {
                let of_bit = f.args(v).iter().copied().find(|a| *a != of && marks.bit.contains(a));
                sure.insert(v, of_bit.unwrap_or(one));
            }
        }
        swap_uses(f, &sure, |b| inside.contains(&b) && (first == 0 || b != header), &HashSet::default());
        Ok(())
    }
}
