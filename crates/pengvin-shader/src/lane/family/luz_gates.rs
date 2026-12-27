use crate::lane::maps::HashSet;

use super::super::ir::*;
use super::super::{Refused, refuse};
use super::corpo_ways::Ways;
use super::luz_late::{beside, toward};
use super::{Idiom, Seen, Site, straight};
use crate::spirv::ShaderOptions;

const DEEP: u32 = 24;
const MOST_LIFTS: usize = 3;
const MOST_LEAF: usize = 64;
const MOST_COST: usize = 128;
const MOST_PARTS: u32 = 3;

pub(super) struct Gates;

#[derive(Clone, Debug, PartialEq)]
enum Test {
    No,
    Yes,
    Is(V, bool),
    Nil(V),
    Any(Vec<Test>),
    All(Vec<Test>),
}

impl Test {
    fn any(list: Vec<Test>) -> Test {
        let mut out: Vec<Test> = Vec::new();
        for test in list {
            match test {
                Test::Yes => return Test::Yes,
                Test::No => {}
                test if out.contains(&test) => {}
                test => out.push(test),
            }
        }
        match out.len() {
            0 => Test::No,
            1 => out.remove(0),
            _ => Test::Any(out),
        }
    }

    fn all(list: Vec<Test>) -> Test {
        let mut out: Vec<Test> = Vec::new();
        for test in list {
            match test {
                Test::No => return Test::No,
                Test::Yes => {}
                test if out.contains(&test) => {}
                test => out.push(test),
            }
        }
        match out.len() {
            0 => Test::Yes,
            1 => out.remove(0),
            _ => Test::All(out),
        }
    }

    fn weighs(&self) -> bool {
        match self {
            Test::Nil(_) => true,
            Test::Any(list) | Test::All(list) => list.iter().any(Test::weighs),
            _ => false,
        }
    }

    fn build(&self, f: &mut Func) -> V {
        match self {
            Test::No => f.yes(false),
            Test::Yes => f.yes(true),
            &Test::Is(c, true) => c,
            &Test::Is(c, false) => f.not(c),
            &Test::Nil(v) => {
                let zero = f.float(0.0);
                f.b(Op::FCmp(Cmp::Eq, false), &[v, zero])
            }
            Test::Any(list) => list.iter().fold(f.yes(false), |held, test| {
                let next = test.build(f);
                f.or(held, next)
            }),
            Test::All(list) => list.iter().fold(f.yes(true), |held, test| {
                let next = test.build(f);
                f.and(held, next)
            }),
        }
    }
}

struct Look<'a> {
    seen: &'a Seen<'a>,
    ways: &'a Ways<'a>,
    top: At,
    gate: At,
    inside: &'a HashSet<At>,
    asked: HashSet<V>,
    held: HashSet<V>,
    lifts: Vec<V>,
}

impl Look<'_> {
    fn ready(&mut self, v: V) -> bool {
        let f = self.seen.f;
        let last = f.blocks[self.top as usize].body.len();
        let mut lifts = self.lifts.clone();
        let mut own = HashSet::default();
        let mut stack = vec![v];
        while let Some(v) = stack.pop() {
            if self.held.contains(&v) || f.constant(v).is_some() || !own.insert(v) {
                continue;
            }
            let inst = &f.insts[v.0 as usize];
            if inst.home == NOWHERE {
                stack.extend(inst.args.iter().copied());
            } else if self.ways.ready(v, (self.top, last)) {
                own.remove(&v);
            } else if matches!(inst.op, Op::Memory { coherent: false, .. }) && inst.guard.is_none() && self.inside.contains(&inst.home) {
                lifts.push(v);
                stack.extend(inst.args.iter().copied());
            } else {
                return false;
            }
            if own.len() > MOST_LEAF {
                return false;
            }
        }
        if self.held.len() + own.len() > MOST_COST || lifts.len() > MOST_LIFTS {
            return false;
        }
        self.held.extend(own);
        self.lifts = lifts;
        true
    }

    fn picked(&self, c: V, way: usize) -> Option<bool> {
        let f = self.seen.f;
        let (mut c, mut on) = straight(f, c);
        if f.op(c) == Op::Phi && f.insts[c.0 as usize].home == self.gate {
            let next = straight(f, f.args(c)[way]);
            (c, on) = (next.0, next.1 == on);
        }
        f.constant(c).map(|bits| (bits != 0) == on)
    }

    fn missed(&mut self, from: At) -> Vec<Test> {
        let mut out = Vec::new();
        for (c, on) in toward(self.seen, self.top, from) {
            if self.ready(c) {
                out.push(Test::Is(c, !on));
            }
        }
        out
    }

    fn leaf(&mut self, v: V) -> Test {
        if !self.asked.contains(&v) && self.ready(v) { Test::Nil(v) } else { Test::No }
    }

    fn zeroed(&mut self, v: V, way: usize, depth: u32) -> Test {
        let f = self.seen.f;
        if let Some(bits) = f.constant(v) {
            let x = f32::from_bits(bits);
            return if x == 0.0 || x.is_nan() { Test::Yes } else { Test::No };
        }
        if depth == 0 || f.ty(v) != Ty::F32 {
            return Test::No;
        }
        let of = Args::from_slice(f.args(v));
        let next = depth - 1;
        match f.op(v) {
            Op::FMul | Op::FMulLegacy => Test::any(vec![self.zeroed(of[0], way, next), self.zeroed(of[1], way, next)]),
            Op::FNeg | Op::FAbs => self.zeroed(of[0], way, next),
            Op::FSat => self.leaf(v),
            Op::FMax if of.iter().any(|&a| f.is(a, 0)) => self.leaf(v),
            Op::Select => match self.picked(of[0], way) {
                Some(on) => self.zeroed(of[if on { 1 } else { 2 }], way, next),
                None => {
                    let (yes, no) = (self.zeroed(of[1], way, next), self.zeroed(of[2], way, next));
                    if yes == Test::No && no == Test::No {
                        Test::No
                    } else if self.ready(of[0]) {
                        let sides = vec![Test::all(vec![Test::Is(of[0], true), yes]), Test::all(vec![Test::Is(of[0], false), no])];
                        Test::any(sides)
                    } else {
                        Test::all(vec![yes, no])
                    }
                }
            },
            Op::Phi => {
                let home = f.insts[v.0 as usize].home;
                if home == self.gate {
                    return self.zeroed(of[way], way, next);
                }
                if !self.inside.contains(&home) || self.seen.loops().iter().any(|l| l.header == home) {
                    return Test::No;
                }
                let mut all = Vec::new();
                for (&p, &a) in f.blocks[home as usize].preds.iter().zip(&of) {
                    if self.seen.graph.reached(p) {
                        let mut ways = vec![self.zeroed(a, way, next)];
                        ways.extend(self.missed(p));
                        all.push(Test::any(ways));
                    }
                }
                Test::all(all)
            }
            _ => Test::No,
        }
    }
}

fn above_zero(f: &Func, c: V, depth: u32, out: &mut Vec<V>) {
    let of = f.args(c);
    let low = |v: V| f.constant(v).is_some_and(|bits| f32::from_bits(bits) >= 0.0);
    match f.op(c) {
        Op::BAnd if depth != 0 => of.iter().for_each(|&part| above_zero(f, part, depth - 1, out)),
        Op::FCmp(Cmp::Lt, true) if low(of[0]) => out.push(of[1]),
        Op::FCmp(Cmp::Gt, true) if low(of[1]) => out.push(of[0]),
        _ => {}
    }
}

fn gate(seen: &Seen, g: At) -> Option<(At, Vec<V>)> {
    let f = seen.f;
    let End::If(c, yes, no) = f.blocks[g as usize].end else { return None };
    let (cond, on) = straight(f, c);
    let (open, shut) = if on { (yes, no) } else { (no, yes) };
    let mut values = Vec::new();
    above_zero(f, cond, MOST_PARTS, &mut values);
    let alone = yes != no && shut == seen.after(g) && f.blocks[open as usize].preds == [g];
    (alone && !values.is_empty()).then_some((open, values))
}

fn hidden(seen: &Seen, g: At, open: At) -> bool {
    let f = seen.f;
    let mut stack: Vec<V> = f.blocks[g as usize].phis.iter().copied().filter(|p| seen.live[p.0 as usize]).collect();
    let mut met = HashSet::default();
    let past = |b: At| seen.graph.dominates(open, b);
    while let Some(v) = stack.pop() {
        if !met.insert(v) {
            continue;
        }
        let uses = seen.uses(v);
        if !uses.ends.iter().all(|&b| b == g || past(b)) {
            return false;
        }
        for &u in &uses.values {
            let inst = &f.insts[u.0 as usize];
            let fine = match (inst.op, inst.home) {
                (Op::Phi, home) => f.blocks[home as usize].preds.iter().zip(&inst.args).all(|(&p, &a)| a != v || past(p)),
                (_, NOWHERE) => {
                    stack.push(u);
                    true
                }
                (_, home) => past(home),
            };
            if !fine {
                return false;
            }
        }
    }
    true
}

fn between(seen: &Seen, top: At, arm: At, g: At) -> Option<HashSet<At>> {
    let f = seen.f;
    let mut inside = HashSet::default();
    let mut stack = vec![arm];
    let mut read = false;
    while let Some(b) = stack.pop() {
        if b == g || !inside.insert(b) {
            continue;
        }
        if b == top || !seen.graph.dominates(top, b) {
            return None;
        }
        let block = &f.blocks[b as usize];
        for &v in block.body.iter().filter(|v| seen.live[v.0 as usize]) {
            let op = f.op(v);
            if op.writes() || beside(op) {
                return None;
            }
            read |= matches!(op, Op::Sample(_) | Op::Fetch { .. });
        }
        stack.extend(successors(block.end));
    }
    let preds = &f.blocks[g as usize].preds;
    (read && preds.iter().all(|p| *p == top || inside.contains(p) || !seen.graph.reached(*p))).then_some(inside)
}

fn compared(f: &Func, c: V) -> HashSet<V> {
    let mut out = HashSet::default();
    let mut met = HashSet::default();
    let mut stack = vec![c];
    while let Some(v) = stack.pop() {
        if !met.insert(v) || f.insts[v.0 as usize].home != NOWHERE {
            continue;
        }
        let of = f.args(v);
        if let Op::FCmp(Cmp::Eq | Cmp::Ne, _) = f.op(v) {
            out.extend(of.iter().copied().filter(|&a| f.constant(a).is_none()));
        }
        stack.extend(of.iter().copied());
    }
    out
}

fn plan(seen: &Seen, ways: &Ways, top: At, g: At) -> Option<(Test, Vec<V>)> {
    let f = seen.f;
    let (open, values) = gate(seen, g)?;
    let End::If(c, yes, no) = f.blocks[top as usize].end else { return None };
    if yes == no || seen.after(top) != g || yes != g && no != g || !hidden(seen, g, open) {
        return None;
    }
    let inside = between(seen, top, if yes == g { no } else { yes }, g)?;
    let preds = &f.blocks[g as usize].preds;
    let skip = preds.iter().position(|&p| p == top)?;
    let asked = compared(f, c);
    values.into_iter().find_map(|x| {
        let mut look =
            Look { seen, ways, top, gate: g, inside: &inside, asked: asked.clone(), held: HashSet::default(), lifts: Vec::new() };
        if look.zeroed(x, skip, DEEP) != Test::Yes {
            return None;
        }
        let mut all = Vec::new();
        for (k, &p) in preds.iter().enumerate().filter(|&(k, &p)| k != skip && seen.graph.reached(p)) {
            let mut any = vec![look.zeroed(x, k, DEEP)];
            any.extend(look.missed(p));
            all.push(Test::any(any));
        }
        let test = Test::all(all);
        let mut lifts = look.lifts;
        lifts.sort_by_key(|&v| {
            let (home, spot) = ways.spot(v);
            (seen.graph.number[home as usize], spot)
        });
        test.weighs().then_some((test, lifts))
    })
}

impl Idiom for Gates {
    fn name(&self) -> &'static str {
        "a light that adds nothing is left before its shadow"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        let list: Vec<At> = seen.graph.order.iter().copied().filter(|&g| gate(seen, g).is_some()).collect();
        if list.is_empty() {
            return Vec::new();
        }
        let ways = Ways::of(seen);
        let mut taken: HashSet<At> = HashSet::default();
        let mut out = Vec::new();
        for g in list {
            let tops = f.blocks[g as usize].preds.iter().copied().filter(|&p| seen.graph.reached(p));
            for top in tops {
                if !taken.contains(&top) && plan(seen, &ways, top, g).is_some() {
                    taken.insert(top);
                    out.push(Site { entry: top, exit: g, ..Site::default() });
                    break;
                }
            }
        }
        out
    }

    fn rewrite(&self, f: &mut Func, site: &Site, opts: &ShaderOptions) -> Result<(), Refused> {
        let (top, g) = (site.entry, site.exit);
        let found = {
            let seen = Seen::of(f, opts);
            let ways = Ways::of(&seen);
            plan(&seen, &ways, top, g)
        };
        let Some((test, lifts)) = found else { return refuse("a light that is no longer left early") };
        for v in lifts {
            let home = f.insts[v.0 as usize].home;
            f.blocks[home as usize].body.retain(|&x| x != v);
            f.insts[v.0 as usize].home = top;
            f.blocks[top as usize].body.push(v);
        }
        let nothing = test.build(f);
        let End::If(c, yes, no) = f.blocks[top as usize].end else { return refuse("a light with no test") };
        let c = if yes == g {
            f.or(c, nothing)
        } else {
            let some = f.not(nothing);
            f.and(c, some)
        };
        f.blocks[top as usize].end = End::If(c, yes, no);
        Ok(())
    }
}
