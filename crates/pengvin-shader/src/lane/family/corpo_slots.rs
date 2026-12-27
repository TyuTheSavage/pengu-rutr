use super::super::ir::*;
use super::super::pass::Facts;
use super::super::{Refused, refuse};
use super::corpo_ways::Ways;
use super::{Idiom, Seen, Site, Sum};
use crate::spirv::{ShaderOptions, ShaderStage};

const DEEP: u32 = 12;

pub(super) struct Slots;

pub(super) fn index(f: &Func, v: V) -> bool {
    f.op(v) == Op::Input(Input::Index)
}

pub(super) fn first(facts: &Facts, f: &Func, threads: u32) -> u32 {
    let mut most = threads;
    for (&c, &on) in facts {
        let (Op::UCmp(cmp), &[a, b]) = (f.op(c), f.args(c)) else { continue };
        let Some(n) = f.constant(b).filter(|_| index(f, a)) else { continue };
        let own = match if on { cmp } else { cmp.inverse() } {
            Cmp::Lt => n,
            Cmp::Le => n.saturating_add(1),
            Cmp::Eq if n == 0 => 1,
            _ => continue,
        };
        most = most.min(own);
    }
    most
}

fn bytes(f: &Func, at: V) -> Option<V> {
    let at = if f.op(at) == Op::UMin && f.constant(f.args(at)[1]).is_some() { f.args(at)[0] } else { at };
    (f.op(at) == Op::Shr && f.is(f.args(at)[1], 2)).then(|| f.args(at)[0])
}

pub(super) fn words(f: &Func, at: V) -> Option<Sum> {
    let Some(bytes) = bytes(f, at) else {
        let capped = f.op(at) == Op::UMin && f.constant(f.args(at)[1]).is_some();
        return Some(Sum::of(f, if capped { f.args(at)[0] } else { at }));
    };
    if f.most(bytes, DEEP) == u32::MAX {
        return None;
    }
    let sum = Sum::of(f, bytes);
    if !sum.fixed.is_multiple_of(4) || sum.terms.iter().any(|term| !term.1.is_multiple_of(4)) {
        return None;
    }
    Some(Sum { terms: sum.terms.iter().map(|&(v, by)| (v, by / 4)).collect(), fixed: sum.fixed / 4 })
}

pub(super) fn last(f: &Func, sum: &Sum, count: u32) -> Option<u32> {
    sum.terms.iter().try_fold(sum.fixed, |all, &(v, by)| {
        let most = if index(f, v) { count.saturating_sub(1) } else { f.most(v, DEEP) };
        all.checked_add(most.checked_mul(by)?)
    })
}

pub(super) fn held(seen: &Seen) -> u32 {
    seen.f.shared.unwrap_or(seen.opts.lds_bytes / 4)
}

pub(super) fn shared(op: Op) -> bool {
    matches!(op, Op::LoadShared | Op::StoreShared | Op::SharedAtomic(_))
}

impl Idiom for Slots {
    fn name(&self) -> &'static str {
        "group memory addressed in words"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        if seen.opts.stage != ShaderStage::Compute {
            return Vec::new();
        }
        let far = |v: V| shared(f.op(v)) && bytes(f, f.args(v)[0]).is_some() && words(f, f.args(v)[0]).is_some();
        let list: Vec<(At, V)> = seen.body().filter(|&(_, v)| far(v)).collect();
        if list.is_empty() {
            return Vec::new();
        }
        let ways = Ways::of(seen);
        let held = held(seen);
        list.into_iter()
            .map(|(_, v)| {
                let count = first(&ways.at(v), f, seen.threads());
                let fits = words(f, f.args(v)[0]).and_then(|sum| last(f, &sum, count)).is_some_and(|last| last < held);
                Site { values: vec![v], words: vec![u32::from(fits)], ..Site::default() }
            })
            .collect()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let v = site.values[0];
        let old = f.args(v)[0];
        let Some(sum) = words(f, old) else { return refuse("group memory at an address in bytes") };
        let mut at = sum.build(f);
        if site.words[0] == 0 && f.op(old) == Op::UMin {
            let most = f.args(old)[1];
            at = f.u(Op::UMin, &[at, most]);
        }
        f.insts[v.0 as usize].args[0] = at;
        Ok(())
    }
}
