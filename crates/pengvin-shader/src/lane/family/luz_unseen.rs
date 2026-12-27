use super::super::ir::*;
use super::super::{Refused, refuse, unseen};
use super::{Idiom, Seen, Site};
use crate::spirv::ShaderOptions;

pub(super) struct Unseen;

impl Idiom for Unseen {
    fn name(&self) -> &'static str {
        "values no lane looks at"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let list = unseen::unseen(seen.f);
        if list.is_empty() {
            return Vec::new();
        }
        let (values, words) = list.into_iter().map(|(phi, k)| (phi, k as u32)).unzip();
        vec![Site { values, words, ..Site::default() }]
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        for (&phi, &k) in site.values.iter().zip(&site.words) {
            if f.op(phi) != Op::Phi || f.args(phi).len() <= k as usize {
                return refuse("a value that is gone");
            }
            let hole = f.undef(f.ty(phi));
            f.insts[phi.0 as usize].args[k as usize] = hole;
        }
        Ok(())
    }
}
