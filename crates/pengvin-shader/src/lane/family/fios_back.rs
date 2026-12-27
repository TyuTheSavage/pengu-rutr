use crate::lane::maps::HashSet;

use super::super::ir::*;
use super::super::{Refused, refuse};
use super::{Idiom, Seen, Site};
use crate::spirv::ShaderOptions;

const CHANNELS: usize = 4;
const MOST_CHANGED: usize = 2;
const MOST_STEPS: usize = 256;

pub(super) struct Back;

fn bare(f: &Func, mut v: V) -> V {
    while matches!(f.op(v), Op::ToHalf | Op::CutHalf | Op::FromHalf | Op::Bits) {
        v = f.args(v)[0];
    }
    v
}

fn texel(f: &Func, v: V) -> Option<(V, usize)> {
    let v = bare(f, v);
    let Op::Part(k) = f.op(v) else { return None };
    let from = f.args(v)[0];
    matches!(f.op(from), Op::ImageRead { .. }).then_some((from, usize::from(k)))
}

fn same_place(f: &Func, read: V, write: V) -> bool {
    let (Op::ImageRead { dim, .. }, Op::ImageWrite { dim: own, .. }) = (f.op(read), f.op(write)) else { return false };
    let (from, to) = (f.args(read), f.args(write));
    dim == own && to.len() == from.len() + CHANNELS && to[..from.len()] == *from
}

fn once_read(f: &Func, v: V, write: V, channel: usize) -> bool {
    let mut stack = vec![v];
    let mut known = HashSet::default();
    while let Some(v) = stack.pop() {
        let v = bare(f, v);
        if !known.insert(v) {
            continue;
        }
        if known.len() > MOST_STEPS {
            return false;
        }
        if texel(f, v).is_some_and(|(read, k)| k == channel && same_place(f, read, write)) {
            return true;
        }
        match f.op(v) {
            Op::Phi => stack.extend(f.args(v).iter().copied()),
            Op::Select => stack.extend(f.args(v)[1..].iter().copied()),
            _ => {}
        }
    }
    false
}

impl Idiom for Back {
    fn name(&self) -> &'static str {
        "a texel written back only where it changed"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        let mut out = Vec::new();
        for (b, write) in seen.body() {
            if !matches!(f.op(write), Op::ImageWrite { .. }) || f.insts[write.0 as usize].guard.is_some() {
                continue;
            }
            let body = &f.blocks[b as usize].body;
            let of = f.args(write);
            let values = &of[of.len() - CHANNELS..];
            let Some(read) = values.iter().filter_map(|&v| texel(f, v)).map(|held| held.0).find(|&read| {
                let (Some(from), Some(to)) = (body.iter().position(|&v| v == read), body.iter().position(|&v| v == write)) else {
                    return false;
                };
                let calm = from < to && body[from..to].iter().all(|&v| !f.op(v).writes());
                calm && f.insts[read.0 as usize].guard.is_none() && same_place(f, read, write)
            }) else {
                continue;
            };
            let changed: Vec<usize> = (0..CHANNELS).filter(|&k| texel(f, values[k]) != Some((read, k))).collect();
            if changed.len() <= MOST_CHANGED && changed.iter().all(|&k| once_read(f, values[k], write, k)) {
                let words = changed.into_iter().map(|k| k as u32).collect();
                out.push(Site { values: vec![read, write], words, ..Site::default() });
            }
        }
        out
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let &[read, write] = &site.values[..] else { return refuse("a texel read from nowhere") };
        let first = f.args(write).len() - CHANNELS;
        let mut changed = f.yes(false);
        for &k in &site.words {
            let own = bare(f, f.args(write)[first + k as usize]);
            let held = f.part(read, k as u8);
            let (own, held) = (f.cast(own, Ty::U32), f.cast(held, Ty::U32));
            let other = f.b(Op::UCmp(Cmp::Ne), &[own, held]);
            changed = f.or(changed, other);
        }
        f.only_where(write, Some(changed));
        Ok(())
    }
}
