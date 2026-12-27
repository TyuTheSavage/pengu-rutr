use crate::lane::maps::HashMap;

use super::super::flow::{split, swap_values};
use super::super::ir::*;
use super::super::pass::Among;
use super::super::{Refused, refuse};
use super::ceu_copy::within;
use super::{Idiom, Seen, Site, Sum, Turns, straight};
use crate::spirv::{ShaderOptions, ShaderStage};

const WARP: u32 = 32;
const MOST_WORDS: u32 = 16;
const LEAST_WORDS: u32 = 4;

pub(super) struct Words;

struct Plan {
    before: At,
    home: At,
    read: V,
    counter: V,
    count: u32,
    list: Sum,
    idle: At,
}

fn plan(seen: &Seen, l: &Turns) -> Option<Plan> {
    let f = seen.f;
    let count = l.count.as_ref()?;
    let turns = count.turns.filter(|n| (LEAST_WORDS..=MOST_WORDS).contains(n))?;
    let counter = l.counter(count.counter).filter(|c| c.step == 1 && f.is(c.start, 0))?;
    let before = l.before?;
    if seen.partial(before) || f.blocks[before as usize].end != End::Jump(l.header) {
        return None;
    }
    let read = within(seen, l).into_iter().find(|&v| matches!(f.op(v), Op::Typed { stored: false, coherent: false }))?;
    let inst = &f.insts[read.0 as usize];
    let home = inst.home;
    let &[cell, at] = &inst.args[..] else { return None };
    if inst.guard.is_some() || !l.once(seen, home) || !l.holds(seen, cell) || !seen.even(cell, Among::Wave) {
        return None;
    }
    let mut list = Sum::of(f, at);
    let own = list.terms.iter().position(|&term| term == (counter.phi, 1))?;
    list.terms.remove(own);
    let still = list.terms.iter().all(|term| l.holds(seen, term.0));
    if !still || list.terms.iter().all(|term| seen.even(term.0, Among::Wave)) {
        return None;
    }
    let End::If(c, yes, no) = f.blocks[home as usize].end else { return None };
    let (c, on) = straight(f, c);
    let (idle, used) = match f.op(c) {
        Op::UCmp(Cmp::Ne) => (if on { no } else { yes }, if on { yes } else { no }),
        Op::UCmp(Cmp::Eq) => (if on { yes } else { no }, if on { no } else { yes }),
        _ => return None,
    };
    let all = f.args(c)[0];
    let word = |v: V| {
        let v = if f.op(v) == Op::Bits { f.args(v)[0] } else { v };
        f.op(v) == Op::Part(0) && f.args(v)[0] == read
    };
    let whole = f.is(f.args(c)[1], 0) && f.op(all) == Op::Reduce(Reduce::Or) && word(f.args(all)[0]) && f.insts[all.0 as usize].home == home;
    let parts = seen.uses(read).ends.is_empty() && seen.uses(read).values.iter().all(|&u| f.op(u) == Op::Part(0));
    let block = &f.blocks[home as usize];
    let body: Vec<V> = block.body.iter().copied().filter(|v| seen.live[v.0 as usize]).collect();
    let first = body.first() == Some(&read);
    let calm = body.iter().all(|&v| v == read || v == all || f.op(v).fixed_read());
    let leans = |v: V| {
        let mut stack = vec![v];
        while let Some(v) = stack.pop() {
            let inst = &f.insts[v.0 as usize];
            if v == read || inst.home == home && inst.op != Op::Phi {
                return true;
            }
            if inst.home == NOWHERE {
                stack.extend(inst.args.iter().copied());
            }
        }
        false
    };
    let k = f.blocks[idle as usize].preds.iter().position(|&p| p == home)?;
    let same = f.blocks[idle as usize].phis.iter().all(|&p| !leans(f.args(p)[k]));
    let fits = whole && parts && first && calm && same && idle != used && l.has(idle) && !seen.partial(home);
    fits.then_some(Plan { before, home, read, counter: counter.phi, count: turns, list, idle })
}

impl Idiom for Words {
    fn name(&self) -> &'static str {
        "the light words of a tile read at once"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        let asks = seen.body().any(|(_, v)| f.op(v) == Op::Reduce(Reduce::Or));
        if seen.opts.stage != ShaderStage::Compute || f.paired || !asks || !seen.threads().is_multiple_of(WARP) {
            return Vec::new();
        }
        let l = seen.loops().iter().find(|l| plan(seen, l).is_some());
        l.map(|l| Site { entry: l.header, ..Site::default() }).into_iter().collect()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, opts: &ShaderOptions) -> Result<(), Refused> {
        let plan = {
            let seen = Seen::of(f, opts);
            seen.loops().iter().find(|l| l.header == site.entry).and_then(|l| plan(&seen, l))
        };
        let Some(plan) = plan else { return refuse("light words no longer read in turns") };
        let (before, home, read) = (plan.before, plan.home, plan.read);
        let Inst { op, ty, args, .. } = f.insts[read.0 as usize].clone();
        let index = f.u(Op::Input(Input::Index), &[]);
        let [zero, one, half, low, high, whole] = [0, 1, 16, 15, WARP - 1, (1 << plan.count) - 1].map(|k| f.word(k));
        let count = f.word(plan.count);
        let list = plan.list.build(f);
        let least = f.anchor(before, Op::Reduce(Reduce::UMin), Ty::U32, &[list]);
        let most = f.anchor(before, Op::Reduce(Reduce::UMax), Ty::U32, &[list]);
        let (off, over) = (f.b(Op::UCmp(Cmp::Ne), &[list, least]), f.b(Op::UCmp(Cmp::Ne), &[list, most]));
        let other = f.and(off, over);
        let many = f.anchor(before, Op::AnyLane, Ty::Bool, &[other]);
        let few = f.not(many);
        let lane = f.u(Op::And, &[index, high]);
        let column = f.u(Op::And, &[lane, low]);
        let first = f.b(Op::UCmp(Cmp::Lt), &[lane, half]);
        let apart = f.b(Op::UCmp(Cmp::Ne), &[least, most]);
        let (inside, side) = (f.b(Op::UCmp(Cmp::Lt), &[column, count]), f.or(first, apart));
        let on = f.and(inside, side);
        let on = f.and(few, on);
        let row = f.select(first, least, most);
        let at = f.u(Op::IAdd, &[row, column]);
        let piece = f.anchor(before, op, ty, &[args[0], at]);
        f.only_where(piece, Some(on));
        let piece = f.part(piece, 0);
        let piece = f.cast(piece, Ty::U32);
        let piece = f.select(on, piece, zero);
        let some = f.b(Op::UCmp(Cmp::Ne), &[piece, zero]);
        let marks = f.anchor(before, Op::MaskWord(0), Ty::U32, &[some]);
        let upper = f.u(Op::Shr, &[marks, half]);
        let marks = f.u(Op::Or, &[marks, upper]);
        let marks = f.u(Op::And, &[marks, whole]);
        let ready = f.select(few, marks, whole);

        let bit = f.u(Op::Shr, &[ready, plan.counter]);
        let bit = f.u(Op::And, &[bit, one]);
        let asked = f.b(Op::UCmp(Cmp::Ne), &[bit, zero]);
        let k = f.blocks[home as usize].body.iter().position(|&v| v == read);
        let Some(k) = k else { return refuse("a light word that is gone") };
        let busy = split(f, home, k);
        f.blocks[busy as usize].apart = f.blocks[home as usize].apart;
        f.end(home, End::If(asked, busy, plan.idle));
        let Some(k) = f.blocks[plan.idle as usize].preds.iter().position(|&p| p == busy) else { return refuse("a word with no way around") };
        for p in f.blocks[plan.idle as usize].phis.clone() {
            let a = f.args(p)[k];
            f.insts[p.0 as usize].args.push(a);
        }
        let own = f.b(Op::UCmp(Cmp::Eq), &[list, least]);
        let second = f.select(own, zero, half);
        let from = f.u(Op::IAdd, &[plan.counter, second]);
        let shared = f.raw(Op::Shuffle, Ty::U32, Args::from_slice(&[piece, from]), busy);
        f.blocks[busy as usize].body.insert(1, shared);
        f.only_where(read, Some(many));
        let mut swaps = HashMap::default();
        for k in 0..f.insts.len() as u32 {
            if f.op(V(k)) == Op::Part(0) && f.args(V(k))[0] == read {
                let ty = f.ty(V(k));
                let own = f.cast(V(k), Ty::U32);
                let word = f.select(few, shared, own);
                swaps.insert(V(k), f.cast(word, ty));
            }
        }
        swap_values(f, &swaps);
        Ok(())
    }
}
