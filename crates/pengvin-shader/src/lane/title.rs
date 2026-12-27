use crate::lane::maps::HashMap;
use std::ops::Range;

use super::ir::*;
use super::mem::CODE_HIGH;
use crate::spirv::{Addresses, ShaderOptions};

const TITLE_HIGH: u32 = 1 << (37 - 32);
const DWORD: u32 = !3;
const FIXED: u32 = 1 << 23;
const SUMS: u32 = 2;
const DEPTH: u32 = 6;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Past {
    Window { least: bool },
    Nothing,
}

struct Guard<'a> {
    f: &'a mut Func,
    user: Range<u32>,
    past: Past,
    reads: bool,
    held: HashMap<(V, bool, bool), Option<V>>,
}

impl Guard<'_> {
    fn ours(&self, v: V, depth: u32) -> bool {
        let of = self.f.args(v);
        match self.f.op(v) {
            Op::Push(word) => !self.user.contains(&word.into()),
            Op::And | Op::Or | Op::UBits | Op::Low64 | Op::High64 | Op::Join64 | Op::Add64 | Op::Shl64 | Op::Select if depth != 0 => {
                of.iter().any(|&v| self.ours(v, depth - 1))
            }
            _ => false,
        }
    }

    fn in_code(&self, v: V, depth: u32) -> bool {
        let of = self.f.args(v);
        let any = |of: &[V]| depth != 0 && of.iter().any(|&v| self.in_code(v, depth - 1));
        match self.f.op(v) {
            Op::Const(CODE_HIGH) => true,
            Op::Add64 | Op::First => any(&of[..1]),
            Op::Join64 => any(&of[1..2]),
            Op::Select => any(&of[1..3]),
            Op::Phi | Op::IAdd | Op::Or | Op::High64 => any(of),
            _ => false,
        }
    }

    fn high(&mut self, v: V) -> Option<V> {
        if self.in_code(v, DEPTH) || self.ours(v, DEPTH) {
            return None;
        }
        let Past::Window { least } = self.past else { return Some(v) };
        if self.f.most(v, DEPTH) <= TITLE_HIGH {
            return Some(v);
        }
        if self.reads {
            let mask = self.f.word(TITLE_HIGH - 1);
            return Some(self.f.u(Op::And, &[v, mask]));
        }
        let end = self.f.word(TITLE_HIGH);
        if least {
            return Some(self.f.u(Op::UMin, &[v, end]));
        }
        let (inside, past) = (self.f.b(Op::UCmp(Cmp::Lt), &[v, end]), self.f.word(TITLE_HIGH + 1));
        Some(self.f.select(inside, v, past))
    }

    fn inside(&mut self, at: V) -> V {
        let mut base = at;
        while self.f.op(base) == Op::Add64 {
            base = self.f.args(base)[0];
        }
        let high = if self.f.op(base) == Op::Join64 { self.f.args(base)[1] } else { self.f.u(Op::High64, &[base]) };
        self.below(high)
    }

    fn below(&mut self, high: V) -> V {
        if self.f.most(high, DEPTH) < TITLE_HIGH {
            return self.f.yes(true);
        }
        let end = self.f.word(TITLE_HIGH);
        self.f.b(Op::UCmp(Cmp::Lt), &[high, end])
    }

    fn dword(&mut self, v: V) -> V {
        if self.f.zeros(v, DEPTH) & !DWORD == !DWORD {
            return v;
        }
        if self.f.op(v) == Op::IAdd
            && let &[a, k] = self.f.args(v)
            && self.f.constant(k).is_some_and(|k| k & !DWORD == 0)
        {
            let a = self.dword(a);
            return self.f.u(Op::IAdd, &[a, k]);
        }
        let mask = self.f.word(DWORD);
        self.f.u(Op::And, &[v, mask])
    }

    fn address(&mut self, at: V, words: bool, sums: u32) -> Option<V> {
        let of = Args::from_slice(self.f.args(at));
        match self.f.op(at) {
            Op::Join64 => {
                let high = self.high(of[1])?;
                let low = if words { self.dword(of[0]) } else { of[0] };
                Some(self.f.pure(Op::Join64, Ty::U64, &[low, high]))
            }
            Op::Add64 if sums != 0 || self.f.constant(of[1]).is_some_and(|k| k < FIXED) => {
                let fixed = self.f.constant(of[1]).is_some_and(|k| k < FIXED);
                let base = self.address(of[0], words, sums - u32::from(!fixed))?;
                let more = if words { self.dword(of[1]) } else { of[1] };
                Some(self.f.pure(Op::Add64, Ty::U64, &[base, more]))
            }
            _ => {
                if self.in_code(at, DEPTH) || self.ours(at, DEPTH) {
                    return None;
                }
                let [low, high] = [Op::Low64, Op::High64].map(|half| self.f.u(half, &[at]));
                let high = self.high(high)?;
                let low = if words { self.dword(low) } else { low };
                Some(self.f.pure(Op::Join64, Ty::U64, &[low, high]))
            }
        }
    }

    fn held(&mut self, at: V, words: bool) -> Option<V> {
        if let Some(&held) = self.held.get(&(at, words, self.reads)) {
            return held;
        }
        let held = self.address(at, words, SUMS);
        self.held.insert((at, words, self.reads), held);
        held
    }

    fn table(&mut self, low: V, high: V, offset: i32) -> Option<[V; 2]> {
        let held = self.high(high)?;
        let before = offset.min(0).unsigned_abs();
        let mut inside = if self.past == Past::Nothing { self.below(high) } else { self.f.yes(true) };
        let reaches = self.f.least(low, DEPTH) >= before || self.f.least(high, DEPTH) != 0;
        let (first, zero) = (self.f.word(before), self.f.word(0));
        if !reaches {
            let after = self.f.b(Op::UCmp(Cmp::Ge), &[low, first]);
            let above = self.f.b(Op::UCmp(Cmp::Ne), &[high, zero]);
            let after = self.f.or(after, above);
            inside = self.f.and(inside, after);
        }
        Some(if self.past == Past::Nothing {
            [self.f.select(inside, low, first), self.f.select(inside, held, zero)]
        } else {
            let past = self.f.word(TITLE_HIGH + 1);
            [low, self.f.select(inside, held, past)]
        })
    }
}

pub(super) fn hold(f: &mut Func, opts: &ShaderOptions) -> usize {
    let past = match opts.target.addresses {
        Addresses::Direct if opts.target.nvk_ir => Past::Window { least: opts.target.nvidia_sm >= 120 },
        Addresses::Rebased => Past::Nothing,
        _ => return 0,
    };
    let base = opts.user_sgpr_base;
    let user = base..base + u32::from(opts.user_sgpr_count);
    let mut guard = Guard { f, user, past, reads: false, held: HashMap::default() };
    let mut changed = 0;
    for i in 0..guard.f.insts.len() {
        let inst = &guard.f.insts[i];
        let old = inst.args.clone();
        guard.reads = matches!(inst.op, Op::Title { .. } | Op::Block { .. } | Op::Memory { .. });
        let words = match guard.f.insts[i].op {
            Op::Title { offset, .. } => {
                let Some(table) = guard.table(old[0], old[1], offset) else { continue };
                let mut args = old.clone();
                args[..2].copy_from_slice(&table);
                changed += usize::from(args != old);
                guard.f.insts[i].args = args;
                continue;
            }
            Op::Block { .. } => false,
            Op::Memory { align, .. } => align >= 4,
            Op::StoreMemory { unit, .. } => unit >= 4,
            Op::BufferAtomic(_) => true,
            _ => continue,
        };
        let Some(at) = guard.held(old[0], words) else { continue };
        let mut args = old.clone();
        args[0] = at;
        if past == Past::Nothing {
            let inside = guard.inside(at);
            if matches!(guard.f.op(V(i as u32)), Op::Memory { .. }) {
                args[1] = guard.f.and(old[1], inside);
            } else {
                let zero = guard.f.word(0);
                let nowhere = guard.f.pure(Op::Join64, Ty::U64, &[zero, zero]);
                args[0] = guard.f.select(inside, at, nowhere);
            }
        }
        changed += usize::from(args != old);
        guard.f.insts[i].args = args;
    }
    changed
}
