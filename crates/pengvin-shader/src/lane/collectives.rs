use crate::lane::maps::HashMap;

use super::flow::swap_values;
use super::ir::*;

pub(super) fn counted(f: &mut Func, kind: Reduce, of: V) -> Option<V> {
    if f.op(of) != Op::Select || f.ty(of) != Ty::U32 {
        return None;
    }
    let [on, a, b] = [0, 1, 2].map(|k| f.args(of)[k]);
    let lane = |v: V| f.op(v) == Op::Input(Input::LaneInWave);
    let (plain, inverse) = match kind {
        Reduce::Add => (f.is(a, 1) && f.is(b, 0), f.is(a, 0) && f.is(b, 1)),
        Reduce::UMin => (lane(a) && f.is(b, u32::MAX), f.is(a, u32::MAX) && lane(b)),
        _ => return None,
    };
    if plain {
        Some(on)
    } else if inverse {
        Some(f.not(on))
    } else {
        None
    }
}

pub(super) fn prefix(f: &mut Func, word: V) -> V {
    let lane = f.u(Op::Input(Input::LaneInWave), &[]);
    let [one, last, all] = [1, 31, u32::MAX].map(|k| f.word(k));
    let place = f.u(Op::And, &[lane, last]);
    let bit = f.u(Op::Shl, &[one, place]);
    let below = f.u(Op::IAdd, &[bit, all]);
    let own = f.u(Op::And, &[word, below]);
    f.u(Op::BitCount, &[own])
}

fn predicate(f: &mut Func, v: V) -> Option<V> {
    let a = f.args(v)[0];
    match f.op(v) {
        Op::MaskWord(0) | Op::HalfMask | Op::AnyLane | Op::Prefix => Some(a),
        Op::Reduce(kind) => counted(f, kind, a),
        _ => None,
    }
}

fn from_word(f: &mut Func, op: Op, word: V) -> V {
    match op {
        Op::Reduce(Reduce::Add) => f.u(Op::BitCount, &[word]),
        Op::Reduce(Reduce::UMin) => f.u(Op::LowBit, &[word]),
        Op::Prefix => prefix(f, word),
        Op::AnyLane => f.cast(word, Ty::Bool),
        Op::MaskWord(0) | Op::HalfMask => word,
        _ => unreachable!(),
    }
}

pub(super) fn recover(f: &mut Func) -> usize {
    let mut swaps = HashMap::default();
    let mut seen = HashMap::default();
    let mut aliases = Vec::new();
    let mut uses: HashMap<V, Vec<V>> = HashMap::default();
    for i in 0..f.blocks.len() {
        if !f.blocks[i].body.iter().any(|&v| f.op(v).lanes()) {
            continue;
        }
        seen.clear();
        uses.clear();
        let body = std::mem::take(&mut f.blocks[i].body);
        for &v in &body {
            let inst = &f.insts[v.0 as usize];
            if !inst.op.lanes() || matches!(inst.op, Op::Meet | Op::Slope { .. }) {
                continue;
            }
            let key = (inst.op, inst.ty, inst.exact, inst.guard, inst.args.clone());
            if let Some(&same) = seen.get(&key) {
                aliases.push((v, same));
                swaps.insert(v, same);
            } else {
                seen.insert(key, v);
                if !f.paired && inst.guard.is_none() && let Some(on) = predicate(f, v) {
                    uses.entry(on).or_default().push(v);
                }
            }
        }
        let mut out = Vec::with_capacity(body.len());
        for v in body {
            if swaps.contains_key(&v) {
                continue;
            }
            if !uses.is_empty() && f.op(v).lanes()
                && let Some(on) = predicate(f, v)
                && let Some(list) = uses.get(&on)
                && list[0] == v
                && list.len() > 1
            {
                let word = f.raw(Op::HalfMask, Ty::U32, Args::from_slice(&[on]), i as At);
                out.push(word);
                for &user in list {
                    let op = f.op(user);
                    swaps.insert(user, from_word(f, op, word));
                }
            } else {
                out.push(v);
            }
        }
        f.blocks[i].body = out;
    }
    for (old, same) in aliases {
        if let Some(&to) = swaps.get(&same) {
            swaps.insert(old, to);
        }
    }
    swap_values(f, &swaps);
    swaps.len()
}
