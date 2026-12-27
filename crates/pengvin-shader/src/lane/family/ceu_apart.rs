use super::super::ir::*;
use super::super::{Refused, meet, refuse};
use super::corpo_slots::shared;
use super::{Idiom, Seen, Site};
use crate::spirv::{ShaderOptions, ShaderStage};

pub(super) struct Apart;

impl Idiom for Apart {
    fn name(&self) -> &'static str {
        "a wide wave whose halves never speak"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        if !f.paired || seen.opts.stage != ShaderStage::Compute {
            return Vec::new();
        }
        let speaks = seen.body().any(|(_, v)| f.op(v).lanes());
        let shares = seen.body().any(|(_, v)| shared(f.op(v)));
        if speaks || !shares { Vec::new() } else { vec![Site::default()] }
    }

    fn rewrite(&self, f: &mut Func, _: &Site, opts: &ShaderOptions) -> Result<(), Refused> {
        f.paired = false;
        if meet::abreast(f, opts) { Ok(()) } else { refuse("halves of a wave that share memory where only some lanes go") }
    }
}
