use std::collections::BTreeSet;
use crate::lane::maps::HashMap;

use super::super::flow::{Swap, swap_values};
use super::super::graph::Graph;
use super::super::ir::*;
use super::super::{Refused, refuse};
use super::{Idiom, Seen, Site, Sum};
use crate::spirv::{ShaderOptions, ShaderStage};

const MOST_SLOTS: usize = 64;

pub(super) struct Scratch;

fn shared(op: Op) -> bool {
    matches!(op, Op::LoadShared | Op::StoreShared | Op::SharedAtomic(_))
}

fn own_slot(f: &Func, at: V) -> Option<(V, u32, u32)> {
    let sum = Sum::of(f, at);
    let (lane, step) = sum.only()?;
    (f.op(lane) == Op::Input(Input::Index) && sum.fixed < step).then_some((lane, step, sum.fixed))
}

impl Idiom for Scratch {
    fn name(&self) -> &'static str {
        "group memory each lane keeps to itself"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        if seen.opts.stage != ShaderStage::Compute {
            return Vec::new();
        }
        let all: Vec<V> = seen.body().map(|(_, v)| v).filter(|&v| shared(f.op(v))).collect();
        if all.is_empty() {
            return Vec::new();
        }
        let heard = |v: &V| f.op(*v) == Op::LoadShared || seen.used(*v);
        if !all.iter().any(heard) {
            return vec![Site { values: all, ..Site::default() }];
        }
        let slots: Option<Vec<(V, u32, u32)>> =
            all.iter().map(|&v| if matches!(f.op(v), Op::SharedAtomic(_)) { None } else { own_slot(f, f.args(v)[0]) }).collect();
        let Some(slots) = slots else { return Vec::new() };
        let own = slots.iter().all(|slot| (slot.0, slot.1) == (slots[0].0, slots[0].1));
        let count = slots.iter().map(|slot| slot.2).collect::<BTreeSet<u32>>().len();
        if !own || count > MOST_SLOTS {
            return Vec::new();
        }
        vec![Site { values: all, words: slots.iter().map(|slot| slot.2).collect(), ..Site::default() }]
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        if !site.words.is_empty() {
            in_registers(f, site)?;
        }
        for block in &mut f.blocks {
            block.body.retain(|v| !site.values.contains(v));
        }
        f.shared = Some(0);
        Ok(())
    }
}

fn in_registers(f: &mut Func, site: &Site) -> Result<(), Refused> {
    let g = Graph::of(f);
    let slot: HashMap<V, u32> = site.values.iter().copied().zip(site.words.iter().copied()).collect();
    let names: BTreeSet<u32> = site.words.iter().copied().collect();
    let hole = f.undef(Ty::U32);
    let mut swaps: HashMap<V, V> = HashMap::default();
    let mut out: HashMap<At, HashMap<u32, V>> = HashMap::default();
    let mut open: Vec<(At, u32, V)> = Vec::new();
    for &b in &g.order {
        let preds: Vec<At> = f.blocks[b as usize].preds.iter().copied().filter(|&p| g.reached(p)).collect();
        let mut held: HashMap<u32, V> = match preds[..] {
            [] => names.iter().map(|&k| (k, hole)).collect(),
            [only] if f.blocks[b as usize].preds.len() == 1 => match out.get(&only) {
                Some(held) => held.clone(),
                None => return refuse("a block reached before what leads to it"),
            },
            _ => names
                .iter()
                .map(|&k| {
                    let phi = f.phi(b, Ty::U32);
                    open.push((b, k, phi));
                    (k, phi)
                })
                .collect(),
        };
        for v in f.blocks[b as usize].body.clone() {
            let Some(&k) = slot.get(&v) else { continue };
            if f.op(v) == Op::LoadShared {
                swaps.insert(v, held[&k]);
                continue;
            }
            let (value, guard) = (f.args(v)[1], f.insts[v.0 as usize].guard);
            let mut swap = Swap::new(&swaps);
            let value = swap.map(f, value);
            let guard = guard.map(|guard| swap.map(f, guard));
            let value = f.cast(value, Ty::U32);
            let value = match guard {
                Some(guard) => f.select(guard, value, held[&k]),
                None => value,
            };
            held.insert(k, value);
        }
        out.insert(b, held);
    }
    for (b, k, phi) in open {
        let preds = f.blocks[b as usize].preds.clone();
        let args: Args = preds.iter().map(|p| out.get(p).map_or(hole, |held| held[&k])).collect();
        f.insts[phi.0 as usize].args = args;
    }
    swap_values(f, &swaps);
    Ok(())
}
