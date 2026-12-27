use crate::lane::maps::HashSet;
use std::rc::Rc;

use super::super::ir::*;
use super::super::pass::{Facts, learn};
use super::Seen;
use crate::native::ResourceType;
use crate::spirv::ShaderOptions;

pub(in crate::lane) struct Ways<'a> {
    seen: &'a Seen<'a>,
    facts: Vec<Rc<Facts>>,
    spots: Vec<usize>,
}

fn moves(op: Op) -> bool {
    op.writes() && !matches!(op, Op::StoreShared | Op::SharedAtomic(_))
}

pub(super) fn holds(f: &Func, facts: &Facts, c: V) -> bool {
    if f.is(c, 1) || facts.get(&c) == Some(&true) {
        return true;
    }
    match f.op(c) {
        Op::BNot => fails(f, facts, f.args(c)[0]),
        Op::BAnd => f.args(c).iter().all(|&a| holds(f, facts, a)),
        Op::BOr => f.args(c).iter().any(|&a| holds(f, facts, a)),
        _ => false,
    }
}

pub(super) fn fails(f: &Func, facts: &Facts, c: V) -> bool {
    if f.is(c, 0) || facts.get(&c) == Some(&false) {
        return true;
    }
    match f.op(c) {
        Op::BNot => holds(f, facts, f.args(c)[0]),
        Op::BAnd => f.args(c).iter().any(|&a| fails(f, facts, a)),
        Op::BOr => f.args(c).iter().all(|&a| fails(f, facts, a)),
        _ => false,
    }
}

fn user(f: &Func, opts: &ShaderOptions, table: V) -> Option<u32> {
    let word = match f.op(table) {
        Op::Push(word) => u32::from(word),
        Op::Row(word) => return Some(word.into()),
        _ => return None,
    };
    word.checked_sub(opts.user_sgpr_base)
}

pub(super) fn read_only(f: &Func, opts: &ShaderOptions, base: V) -> bool {
    if f.op(base) != Op::Join64 {
        return false;
    }
    let mut low = f.args(base)[0];
    while f.op(low) == Op::And {
        low = f.args(low)[0];
    }
    let Op::Part(k) = f.op(low) else { return false };
    let row = f.args(low)[0];
    let Op::Title { offset, .. } = f.op(row) else { return false };
    let &[table, _] = f.args(row) else { return false };
    let Some(user) = user(f, opts, table) else { return false };
    let Ok(place) = u32::try_from(offset + 4 * i32::from(k)) else { return false };
    let mut views = opts.table_views.iter().filter(|view| u32::from(view.user_data) == user && view.table_offset_dwords == place / 4);
    let Some(view) = views.next() else { return false };
    view.kind == ResourceType::Srv && views.next().is_none()
}

impl<'a> Ways<'a> {
    pub fn of(seen: &'a Seen<'a>) -> Self {
        let (f, g) = (seen.f, &seen.graph);
        let mut facts = vec![Rc::new(Facts::default()); f.blocks.len()];
        let mut spots = vec![0; f.insts.len()];
        for &b in &g.order {
            for (k, &v) in f.blocks[b as usize].body.iter().enumerate() {
                spots[v.0 as usize] = k;
            }
            if b == 0 {
                continue;
            }
            let mut known = facts[g.idom[b as usize] as usize].clone();
            if let [only] = f.blocks[b as usize].preds[..]
                && let End::If(c, yes, no) = f.blocks[only as usize].end
                && yes != no
            {
                learn(f, Rc::make_mut(&mut known), c, yes == b);
            }
            facts[b as usize] = known;
        }
        Self { seen, facts, spots }
    }

    pub fn known(&self, b: At) -> &Facts {
        &self.facts[b as usize]
    }

    pub fn at(&self, v: V) -> Facts {
        let inst = &self.seen.f.insts[v.0 as usize];
        let mut facts = self.known(inst.home).clone();
        if let Some(guard) = inst.guard {
            learn(self.seen.f, &mut facts, guard, true);
        }
        facts
    }

    pub fn spot(&self, v: V) -> (At, usize) {
        (self.seen.f.insts[v.0 as usize].home, self.spots[v.0 as usize])
    }

    pub fn ready(&self, v: V, (b, before): (At, usize)) -> bool {
        let f = self.seen.f;
        let mut stack = vec![v];
        let mut met = HashSet::default();
        while let Some(v) = stack.pop() {
            if !met.insert(v) {
                continue;
            }
            let inst = &f.insts[v.0 as usize];
            if inst.home == NOWHERE {
                stack.extend(inst.args.iter().copied());
            } else if inst.home == b {
                if inst.op != Op::Phi && self.spots[v.0 as usize] >= before {
                    return false;
                }
            } else if !self.seen.graph.dominates(inst.home, b) {
                return false;
            }
        }
        true
    }

    fn still(&self, b: At, from: usize, to: usize) -> bool {
        let f = self.seen.f;
        f.blocks[b as usize].body[from..to].iter().all(|&v| !moves(f.op(v)))
    }

    pub fn whole(&self, b: At) -> bool {
        self.still(b, 0, self.seen.f.blocks[b as usize].body.len())
    }

    pub fn between(&self, a: At, b: At) -> HashSet<At> {
        let f = self.seen.f;
        let mut ahead = HashSet::default();
        let mut stack = successors(f.blocks[a as usize].end).to_vec();
        while let Some(x) = stack.pop() {
            if x != a && ahead.insert(x) {
                stack.extend(successors(f.blocks[x as usize].end));
            }
        }
        let mut both = HashSet::default();
        let mut stack = f.blocks[b as usize].preds.clone();
        while let Some(x) = stack.pop() {
            if x != a && ahead.contains(&x) && both.insert(x) {
                stack.extend(f.blocks[x as usize].preds.iter().copied());
            }
        }
        both
    }

    pub fn calm(&self, from: V, to: V) -> bool {
        let ((a, i), (b, k)) = (self.spot(from), self.spot(to));
        if a == b && i < k {
            return self.still(a, i + 1, k);
        }
        let last = self.seen.f.blocks[a as usize].body.len();
        self.still(a, i + 1, last) && self.still(b, 0, k) && self.between(a, b).into_iter().all(|x| self.whole(x))
    }

    pub fn joins(&self, lead: V, v: V, loose: bool) -> bool {
        let f = self.seen.f;
        let guard = |v: V| f.insts[v.0 as usize].guard;
        let (home, own) = (self.spot(lead).0, self.spot(v).0);
        (guard(lead).is_none() || guard(lead) == guard(v))
            && (home == own || self.seen.graph.dominates(home, own))
            && self.ready(f.args(v)[1], self.spot(lead))
            && (loose || self.calm(lead, v))
    }

    pub fn follows(&self, a: At, b: At) -> bool {
        let count = self.seen.f.blocks.len();
        let mut x = a;
        while (x as usize) < count {
            if x == b {
                return true;
            }
            x = self.seen.after(x);
        }
        false
    }

    pub fn waited(&self, waits: &[V], from: V, to: V) -> bool {
        let ((x, i), (y, k)) = (self.spot(from), self.spot(to));
        waits.iter().any(|&wait| {
            let (b, at) = self.spot(wait);
            let past = if b == x { at > i } else { self.follows(x, b) };
            let before = if b == y { at < k } else { self.seen.graph.dominates(b, y) };
            past && before
        })
    }

    pub fn beside(&self, a: At, b: At) -> bool {
        a == b
            || self.seen.graph.dominates(a, b)
                && self.follows(a, b)
                && self.seen.loops().iter().all(|l| l.has(a) == l.has(b))
    }
}
