use crate::lane::maps::HashMap;

use super::super::flow::swap_values;
use super::super::ir::*;
use super::super::pass::Among;
use super::super::{Refused, refuse};
use super::corpo_ways::Ways;
use super::{Idiom, Seen, Site};
use crate::spirv::ShaderOptions;

pub(super) struct Masked;

fn union(op: Op) -> bool {
    matches!(op, Op::Reduce(Reduce::Or) | Op::ReduceHalf(Reduce::Or))
}

impl Idiom for Masked {
    fn name(&self) -> &'static str {
        "a mask of the whole wave put inside its union"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        let list: Vec<V> = seen
            .body()
            .map(|(_, v)| v)
            .filter(|&v| union(f.op(v)) && f.ty(v) == Ty::U32 && f.insts[v.0 as usize].guard.is_none())
            .filter(|&v| seen.uses(v).values.iter().any(|&u| f.op(u) == Op::And))
            .collect();
        if list.is_empty() {
            return Vec::new();
        }
        let ways = Ways::of(seen);
        let mut out = Vec::new();
        for v in list {
            let mut masks: Vec<V> = Vec::new();
            for &u in &seen.uses(v).values {
                let &[a, b] = f.args(u) else { continue };
                let mask = if a == v { b } else { a };
                if f.op(u) == Op::And && mask != v && seen.even(mask, Among::Wave) && ways.ready(mask, ways.spot(v)) {
                    masks.push(u);
                }
            }
            if !masks.is_empty() {
                masks.insert(0, v);
                out.push(Site { values: masks, ..Site::default() });
            }
        }
        out
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let v = site.values[0];
        let Inst { op, args, home, .. } = f.insts[v.0 as usize].clone();
        let Some(spot) = f.blocks[home as usize].body.iter().position(|&x| x == v) else {
            return refuse("a union that is gone");
        };
        let mut swaps = HashMap::default();
        for &u in &site.values[1..] {
            let &[a, b] = f.args(u) else { return refuse("a union masked another way") };
            if f.op(u) != Op::And || a != v && b != v {
                return refuse("a union masked another way");
            }
            let own = f.u(Op::And, &[if a == v { b } else { a }, args[0]]);
            let made = f.raw(op, Ty::U32, Args::from_slice(&[own]), home);
            f.blocks[home as usize].body.insert(spot + 1, made);
            swaps.insert(u, made);
        }
        swap_values(f, &swaps);
        Ok(())
    }
}
