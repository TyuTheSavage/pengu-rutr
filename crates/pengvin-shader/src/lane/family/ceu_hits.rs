use std::collections::BTreeMap;
use crate::lane::maps::HashSet;

use super::super::ir::*;
use super::super::rays::Ray;
use super::super::{Refused, refuse};
use super::{Idiom, Seen, Site};
use crate::spirv::ShaderOptions;
use crate::spirv::rayquery::ray_flag;

const FIRST: u32 = ray_flag::ACCEPT_FIRST_HIT_AND_END_SEARCH;
const FLAGS: usize = 1;

pub(super) struct Hits;

impl Idiom for Hits {
    fn name(&self) -> &'static str {
        "a ray that only asks whether it hits"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        let mut starts: BTreeMap<u8, Vec<V>> = BTreeMap::new();
        let mut told: HashSet<u8> = HashSet::default();
        for (_, v) in seen.body() {
            match f.op(v) {
                Op::RayStart { query, .. } => starts.entry(query).or_default().push(v),
                Op::RayTake { query } => {
                    told.insert(query);
                }
                Op::RayGet { query, taken, what } if !taken || what != Ray::Kind => {
                    told.insert(query);
                }
                _ => {}
            }
        }
        starts
            .into_iter()
            .filter(|(query, starts)| !told.contains(query) && starts.len() == 1)
            .filter(|(_, starts)| f.constant(f.args(starts[0])[FLAGS]).is_some_and(|flags| flags & FIRST == 0))
            .map(|(_, values)| Site { values, ..Site::default() })
            .collect()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let start = site.values[0];
        let Some(flags) = f.constant(f.args(start)[FLAGS]) else { return refuse("a ray whose flags no longer stand still") };
        f.insts[start.0 as usize].args[FLAGS] = f.word(flags | FIRST);
        Ok(())
    }
}
