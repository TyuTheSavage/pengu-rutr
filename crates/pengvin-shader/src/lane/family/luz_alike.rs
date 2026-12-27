use crate::lane::maps::HashMap;

use super::super::Refused;
use super::super::flow::swap_values;
use super::super::ir::*;
use super::super::pass::Among;
use super::{Idiom, Seen, Site};
use crate::spirv::ShaderOptions;

pub(super) struct Alike;

fn asks(op: Op) -> bool {
    match op {
        Op::AnyLane | Op::First | Op::ReadLane => true,
        Op::Reduce(kind) => !matches!(kind, Reduce::Add | Reduce::Xor),
        _ => false,
    }
}

impl Idiom for Alike {
    fn name(&self) -> &'static str {
        "a question every lane answers alike"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        let told = |v: V| asks(f.op(v)) && f.ty(v) == f.ty(f.args(v)[0]) && seen.even(f.args(v)[0], Among::Wave);
        let values: Vec<V> = seen.body().map(|(_, v)| v).filter(|&v| told(v)).collect();
        if values.is_empty() { Vec::new() } else { vec![Site { values, ..Site::default() }] }
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let swaps: HashMap<V, V> = site.values.iter().map(|&v| (v, f.args(v)[0])).collect();
        swap_values(f, &swaps);
        Ok(())
    }
}
