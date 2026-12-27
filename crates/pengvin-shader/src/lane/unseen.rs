use crate::lane::maps::HashMap;
use std::rc::Rc;

use super::graph::Graph;
use super::ir::*;
use super::pass::{earliest, needed};

const MOST_FACTS: usize = 64;
const DEPTH: u32 = 4;

type Known = Rc<[(V, bool)]>;

fn nothing() -> Known {
    Rc::from(Vec::<(V, bool)>::new())
}

fn told(known: &[(V, bool)], v: V) -> Option<bool> {
    known.binary_search_by_key(&v, |fact| fact.0).ok().map(|k| known[k].1)
}

fn joined(op: Op, a: Option<bool>, b: Option<bool>) -> Option<bool> {
    let stop = op == Op::BOr;
    if a == Some(stop) || b == Some(stop) { Some(stop) } else { a.and(b) }
}

fn holds(f: &Func, known: &[(V, bool)], v: V, depth: u32) -> Option<bool> {
    if let Some(bits) = f.constant(v) {
        return Some(bits != 0);
    }
    if let Some(on) = told(known, v) {
        return Some(on);
    }
    if depth == 0 {
        return None;
    }
    let arg = |k: usize| holds(f, known, f.args(v)[k], depth - 1);
    match f.op(v) {
        Op::BNot => arg(0).map(|on| !on),
        op @ (Op::BAnd | Op::BOr) => joined(op, arg(0), arg(1)),
        _ => None,
    }
}

fn with(f: &Func, known: &Known, c: V, on: bool) -> Known {
    let mut all: Vec<(V, bool)> = Vec::new();
    let mut stack = vec![(c, on)];
    while let Some((c, on)) = stack.pop() {
        let settled = matches!(f.op(c), Op::Const(_) | Op::Undef);
        if settled || told(known, c).is_some() || all.iter().any(|fact| fact.0 == c) {
            continue;
        }
        all.push((c, on));
        match (f.op(c), on) {
            (Op::BNot, _) => stack.push((f.args(c)[0], !on)),
            (Op::BAnd, true) | (Op::BOr, false) => stack.extend(f.args(c).iter().map(|&a| (a, on))),
            _ => {}
        }
    }
    if all.is_empty() || known.len() + all.len() > MOST_FACTS {
        return known.clone();
    }
    all.extend_from_slice(known);
    all.sort_unstable_by_key(|fact| fact.0);
    all.into()
}

fn beside(op: Op) -> bool {
    match op {
        Op::ReadLane | Op::Shuffle | Op::QuadLane(_) | Op::LaneXor(_) | Op::Slope { .. } | Op::QueryLod(_) => true,
        Op::Sample(how) => how.gather.is_none() && matches!(how.lod, Lod::Implicit | Lod::Bias),
        _ => false,
    }
}

fn loose(inst: &Inst) -> bool {
    inst.op.fixed_read() || matches!(inst.op, Op::Root { .. } | Op::Table { .. } | Op::PushAt | Op::Row(_)) || inst.home == NOWHERE && !inst.op.pure()
}

fn masks(f: &Func) -> Vec<bool> {
    let mut on: Vec<bool> = f.insts.iter().map(|inst| matches!(inst.op, Op::MaskWord(_))).collect();
    let mut again = true;
    while again {
        again = false;
        for (k, inst) in f.insts.iter().enumerate() {
            let passes = matches!(inst.op, Op::Phi | Op::And | Op::Or | Op::Xor | Op::Not | Op::Select);
            if passes && !on[k] && inst.args.iter().any(|a| on[a.0 as usize]) {
                on[k] = true;
                again = true;
            }
        }
    }
    on
}

fn held(f: &Func, live: &[bool]) -> Vec<bool> {
    let masks = masks(f);
    let mut stack: Vec<V> = Vec::new();
    for (k, inst) in f.insts.iter().enumerate().filter(|&(k, _)| live[k]) {
        if loose(inst) || beside(inst.op) || inst.op == Op::Phi && masks[k] {
            stack.extend(inst.args.iter().copied());
        }
    }
    let mut held: Vec<bool> = f.insts.iter().zip(masks).map(|(inst, on)| on && inst.op == Op::Phi).collect();
    while let Some(v) = stack.pop() {
        if std::mem::replace(&mut held[v.0 as usize], true) {
            continue;
        }
        let inst = &f.insts[v.0 as usize];
        if inst.home == NOWHERE || matches!(inst.op, Op::Phi | Op::First | Op::AnyLane | Op::Reduce(_)) {
            stack.extend(inst.args.iter().copied());
        }
    }
    held
}

struct Sight<'a> {
    f: &'a Func,
    g: Graph,
    early: Vec<At>,
    facts: Vec<Known>,
    edges: HashMap<(At, At), Known>,
    held: Vec<bool>,
    under: Vec<Option<Known>>,
    work: Vec<V>,
    waits: Vec<bool>,
}

impl<'a> Sight<'a> {
    fn of(f: &'a Func) -> Self {
        let g = Graph::of(f);
        let none = nothing();
        let mut facts = vec![none.clone(); f.blocks.len()];
        let mut past = facts.clone();
        let mut edges: HashMap<(At, At), Known> = HashMap::default();
        for &b in &g.order {
            let mut known = if b == 0 { none.clone() } else { past[g.idom[b as usize] as usize].clone() };
            if let [only] = f.blocks[b as usize].preds[..]
                && let Some(edge) = edges.get(&(only, b))
            {
                known = edge.clone();
            }
            facts[b as usize] = known.clone();
            for &v in f.blocks[b as usize].body.iter().filter(|&&v| f.op(v) == Op::Leave) {
                known = with(f, &known, f.args(v)[0], false);
            }
            match f.blocks[b as usize].end {
                End::If(c, yes, no) if yes != no => {
                    edges.insert((b, yes), with(f, &known, c, true));
                    edges.insert((b, no), with(f, &known, c, false));
                }
                end => {
                    for to in successors(end) {
                        edges.insert((b, to), known.clone());
                    }
                }
            }
            past[b as usize] = known;
        }
        let early = earliest(f, &g);
        let held = held(f, &needed(f, &g.order));
        Self { f, g, early, facts, edges, held, under: vec![None; f.insts.len()], work: Vec::new(), waits: vec![false; f.insts.len()] }
    }

    fn ask(&mut self, v: V, known: Known) {
        if matches!(self.f.op(v), Op::Const(_) | Op::Undef) {
            return;
        }
        let known = if self.held[v.0 as usize] { nothing() } else { known };
        let next: Known = match &self.under[v.0 as usize] {
            Some(old) => {
                let stays = |&(c, on): &(V, bool)| told(&known, c) == Some(on);
                if Rc::ptr_eq(old, &known) || old.iter().all(stays) {
                    return;
                }
                old.iter().copied().filter(stays).collect::<Vec<_>>().into()
            }
            None => known,
        };
        self.under[v.0 as usize] = Some(next);
        if !std::mem::replace(&mut self.waits[v.0 as usize], true) {
            self.work.push(v);
        }
    }

    fn ask_args(&mut self, v: V) {
        let f = self.f;
        let inst = &f.insts[v.0 as usize];
        let mut known = self.facts[inst.home as usize].clone();
        if let Some(guard) = inst.guard {
            self.ask(guard, known.clone());
            known = with(f, &known, guard, true);
        }
        for &a in &inst.args {
            self.ask(a, known.clone());
        }
    }

    fn above(&self, v: V, at: At) -> bool {
        let from = self.early[v.0 as usize];
        from != at && self.g.dominates(from, at)
    }

    fn entering(&self, c: V, at: At, k: usize, edge: &Known, depth: u32) -> Option<bool> {
        let f = self.f;
        if f.op(c) == Op::Phi && f.insts[c.0 as usize].home == at {
            return holds(f, edge, f.args(c)[k], DEPTH);
        }
        if self.above(c, at) {
            return holds(f, edge, c, DEPTH);
        }
        if depth == 0 {
            return None;
        }
        let arg = |n: usize| self.entering(f.args(c)[n], at, k, edge, depth - 1);
        match f.op(c) {
            Op::BNot => arg(0).map(|on| !on),
            op @ (Op::BAnd | Op::BOr) => joined(op, arg(0), arg(1)),
            _ => None,
        }
    }

    fn arm(&self, phi: V, k: usize, known: &Known) -> Option<Known> {
        let f = self.f;
        let at = f.insts[phi.0 as usize].home;
        let edge = &self.edges[&(f.blocks[at as usize].preds[k], at)];
        let mut next = edge.clone();
        for &(c, on) in known.iter() {
            if self.entering(c, at, k, edge, DEPTH) == Some(!on) {
                return None;
            }
            if f.op(c) == Op::Phi && f.insts[c.0 as usize].home == at {
                next = with(f, &next, f.args(c)[k], on);
            } else if self.above(c, at) {
                next = with(f, &next, c, on);
            }
        }
        Some(next)
    }

    fn arms(&self, phi: V) -> Vec<usize> {
        let preds = &self.f.blocks[self.f.insts[phi.0 as usize].home as usize].preds;
        (0..preds.len()).filter(|&k| self.g.reached(preds[k])).collect()
    }

    fn visit(&mut self, v: V) {
        let f = self.f;
        let inst = &f.insts[v.0 as usize];
        let Some(known) = self.under[v.0 as usize].clone() else { return };
        if inst.op == Op::Phi {
            for k in self.arms(v) {
                if let Some(next) = self.arm(v, k, &known) {
                    self.ask(inst.args[k], next);
                }
            }
            return;
        }
        if inst.home != NOWHERE {
            return self.ask_args(v);
        }
        match inst.op {
            Op::Select => {
                let c = inst.args[0];
                let on = holds(f, &known, c, DEPTH);
                self.ask(c, known.clone());
                for (way, x) in [(true, inst.args[1]), (false, inst.args[2])] {
                    if on != Some(!way) {
                        self.ask(x, with(f, &known, c, way));
                    }
                }
            }
            Op::BAnd | Op::BOr => {
                let shut = u32::from(inst.op == Op::BOr);
                let phi = |k: usize| f.op(inst.args[k]) == Op::Phi;
                let shuts = |k: usize| phi(k) && f.args(inst.args[k]).iter().any(|&a| f.is(a, shut));
                let first = usize::from(phi(1) && (!phi(0) || shuts(1) && !shuts(0)));
                let (c, x) = (inst.args[first], inst.args[1 - first]);
                let open = inst.op == Op::BAnd;
                self.ask(c, known.clone());
                if holds(f, &known, c, DEPTH) != Some(!open) {
                    self.ask(x, with(f, &known, c, open));
                }
            }
            _ => {
                for &a in &inst.args {
                    self.ask(a, known.clone());
                }
            }
        }
    }

    fn look(&mut self) {
        let f = self.f;
        for b in self.g.order.clone() {
            let block = &f.blocks[b as usize];
            for &v in block.body.iter().filter(|&&v| f.op(v).writes()) {
                self.ask_args(v);
            }
            if let End::If(c, ..) = block.end {
                self.ask(c, self.facts[b as usize].clone());
            }
        }
        while let Some(v) = self.work.pop() {
            self.waits[v.0 as usize] = false;
            self.visit(v);
        }
    }

    fn unseen(&self) -> Vec<(V, usize)> {
        let f = self.f;
        let mut out = Vec::new();
        for (n, known) in self.under.iter().enumerate() {
            let v = V(n as u32);
            let Some(known) = known.as_ref().filter(|_| f.op(v) == Op::Phi) else { continue };
            let mut arms = self.arms(v);
            arms.retain(|&k| !f.undefined(f.args(v)[k]) && self.arm(v, k, known).is_none());
            out.extend(arms.into_iter().map(|k| (v, k)));
        }
        out
    }
}

pub(super) fn unseen(f: &Func) -> Vec<(V, usize)> {
    let mut sight = Sight::of(f);
    sight.look();
    sight.unseen()
}

pub(super) fn forget_unseen(f: &mut Func) -> usize {
    let list = unseen(f);
    for &(phi, k) in &list {
        let hole = f.undef(f.ty(phi));
        f.insts[phi.0 as usize].args[k] = hole;
    }
    list.len()
}
