use super::super::ir::*;
use super::super::pass::Facts;
use super::super::{Refused, refuse};
use super::corpo_ways::Ways;
use super::{Idiom, Seen, Site};
use crate::spirv::{ShaderOptions, ShaderStage};

const DEEP: u32 = 6;

pub(super) struct Nothing;

fn idle_at_zero(op: Op) -> bool {
    matches!(op, Op::BufferAtomic(Atomic::Add | Atomic::Sub | Atomic::Or | Atomic::Xor | Atomic::UMax))
}

fn idle_in_group(op: Op) -> bool {
    matches!(op, Op::SharedAtomic(Atomic::Add | Atomic::Sub | Atomic::Or | Atomic::Xor | Atomic::UMax))
}

fn told_apart(f: &Func, facts: &Facts, v: V) -> bool {
    facts.iter().any(|(&c, &on)| match f.op(c) {
        Op::UCmp(Cmp::Ne | Cmp::Gt) => on && f.args(c)[0] == v && f.is(f.args(c)[1], 0),
        Op::UCmp(Cmp::Eq) => !on && f.args(c)[0] == v && f.is(f.args(c)[1], 0),
        _ => false,
    })
}

fn asks(f: &Func, on: V, v: V) -> bool {
    match f.op(on) {
        Op::BAnd => f.args(on).iter().any(|&part| asks(f, part, v)),
        Op::UCmp(Cmp::Ne) => f.args(on)[0] == v && f.is(f.args(on)[1], 0),
        _ => false,
    }
}

impl Idiom for Nothing {
    fn name(&self) -> &'static str {
        "an atomic that adds nothing"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        if seen.opts.stage != ShaderStage::Compute {
            return Vec::new();
        }
        let turning = seen
            .body()
            .filter(|&(b, v)| idle_in_group(f.op(v)) && !seen.used(v) && seen.loops().iter().any(|l| l.has(b)))
            .map(|(_, v)| v)
            .filter(|&v| f.least(f.args(v)[1], DEEP) == 0 && f.constant(f.args(v)[1]).is_none());
        let list: Vec<V> = seen
            .body()
            .map(|(_, v)| v)
            .filter(|&v| idle_at_zero(f.op(v)) && !seen.used(v))
            .filter(|&v| f.op(f.args(v)[2]) == Op::LoadShared && !asks(f, f.args(v)[1], f.args(v)[2]))
            .chain(turning)
            .collect();
        if list.is_empty() {
            return Vec::new();
        }
        let ways = Ways::of(seen);
        let gives = |v: V| f.args(v)[if idle_in_group(f.op(v)) { 1 } else { 2 }];
        list.into_iter()
            .filter(|&v| !told_apart(f, &ways.at(v), gives(v)))
            .map(|v| Site { values: vec![v], ..Site::default() })
            .collect()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let v = site.values[0];
        if idle_in_group(f.op(v)) {
            let (value, zero) = (f.args(v)[1], f.word(0));
            let some = f.b(Op::UCmp(Cmp::Ne), &[value, zero]);
            let guard = f.insts[v.0 as usize].guard.map_or(some, |on| f.and(on, some));
            f.only_where(v, Some(guard));
            return Ok(());
        }
        let &[_, inside, value, ..] = f.args(v) else { return refuse("an atomic with no value") };
        let zero = f.word(0);
        let some = f.b(Op::UCmp(Cmp::Ne), &[value, zero]);
        f.insts[v.0 as usize].args[1] = f.and(inside, some);
        Ok(())
    }
}
