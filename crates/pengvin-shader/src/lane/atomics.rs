use crate::lane::maps::{HashMap, HashSet};

use super::flow::{split, swap_values};
use super::ir::*;

const LOOK: Op = Op::Memory {
    dwords: 1,
    align: 4,
    coherent: true,
    fixed: false,
};

fn choice(op: Op) -> Option<Op> {
    match op {
        Op::BufferAtomic(Atomic::FMin) => Some(Op::FMin),
        Op::BufferAtomic(Atomic::FMax) => Some(Op::FMax),
        _ => None,
    }
}

fn place(f: &Func, at: V) -> (V, u32) {
    match f.args(at) {
        &[base, k] if f.op(at) == Op::Add64 => f.constant(k).map_or((at, 0), |k| (base, k)),
        _ => (at, 0),
    }
}

fn leans(f: &Func, v: V, on: &[V]) -> bool {
    let mut stack = vec![v];
    let mut seen = HashSet::default();
    while let Some(v) = stack.pop() {
        if on.contains(&v) {
            return true;
        }
        if f.insts[v.0 as usize].home == NOWHERE && seen.insert(v) {
            stack.extend(f.args(v).iter().copied());
        }
    }
    false
}

fn together(f: &Func, body: &[V]) -> usize {
    let at = |v: V| place(f, f.args(v)[0]);
    let first = body[0];
    (1..body.len())
        .find(|&n| {
            let v = body[n];
            choice(f.op(v)).is_none()
                || at(v).0 != at(first).0
                || f.args(v)[1] != f.args(first)[1]
                || body[..n].iter().any(|&w| at(w).1.abs_diff(at(v).1) < 4)
                || leans(f, f.args(v)[2], &body[..n])
        })
        .unwrap_or(body.len())
}

pub(super) fn turn_floats(f: &mut Func) -> usize {
    let mut swaps = HashMap::default();
    for top in 0..f.blocks.len() as At {
        let mut b = top;
        while let Some(from) = f.blocks[b as usize]
            .body
            .iter()
            .position(|&v| choice(f.op(v)).is_some())
        {
            let count = together(f, &f.blocks[b as usize].body[from..]);
            let rest = split(f, b, from);
            let own: Vec<V> = f.blocks[rest as usize].body.drain(..count).collect();
            let (head, turn) = (f.block(), f.block());
            f.end(b, End::Jump(head));
            let mut all = f.yes(true);
            for v in own {
                let (Some(op), &[at, inside, value]) = (choice(f.op(v)), f.args(v)) else {
                    unreachable!()
                };
                let look = f.anchor(b, LOOK, Ty::Words(1), &[at, inside]);
                let look = f.part(look, 0);
                let (was, seen) = (f.phi(head, Ty::U32), f.phi(head, Ty::U32));
                let (held, given) = (f.cast(seen, Ty::F32), f.cast(value, Ty::F32));
                let next = f.f(op, &[held, given]);
                let next = f.cast(next, Ty::U32);
                let same = f.b(Op::UCmp(Cmp::Eq), &[next, seen]);
                all = f.and(all, same);
                let got = f.anchor(
                    turn,
                    Op::BufferAtomic(Atomic::CmpSwap),
                    Ty::U32,
                    &[at, inside, next, seen],
                );
                let took = f.b(Op::UCmp(Cmp::Eq), &[got, seen]);
                let settled = f.or(same, took);
                let (kept, again) = (f.select(settled, was, got), f.select(settled, next, got));
                f.insts[was.0 as usize].args = Args::from_slice(&[look, kept]);
                f.insts[seen.0 as usize].args = Args::from_slice(&[look, again]);
                swaps.insert(v, was);
            }
            f.end(head, End::If(all, rest, turn));
            f.end(turn, End::Jump(head));
            b = rest;
        }
    }
    swap_values(f, &swaps);
    swaps.len()
}
