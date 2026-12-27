use std::collections::{BTreeMap, BTreeSet};
use crate::lane::maps::HashMap;

use super::super::Refused;
use super::super::flow::swap_values;
use super::super::ir::*;
use super::{Idiom, Seen, Site, Sum};
use crate::spirv::ShaderOptions;
use crate::spirv::indexed_abi::SDIM_2D;

const EDGE: [u32; 4] = [0x0000_01b6, 0x00c0_0000, 0x1400_0000, 0];
const REACH: std::ops::RangeInclusive<i32> = -32..=31;
const SPARED: usize = 2;

pub(super) struct Quads;

struct Texel {
    v: V,
    at: (i32, i32),
    parts: Vec<(u8, V)>,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Spot {
    image: V,
    x: Vec<(V, u32)>,
    y: Vec<(V, u32)>,
    guard: Option<V>,
}

fn texel(seen: &Seen, v: V) -> Option<(Spot, Texel)> {
    let f = seen.f;
    let inst = &f.insts[v.0 as usize];
    let Op::Fetch { dim, mip } = inst.op else { return None };
    if u32::from(dim) != SDIM_2D || mip && !f.is(inst.args[3], 0) {
        return None;
    }
    let uses = seen.uses(v);
    if !uses.ends.is_empty() {
        return None;
    }
    let mut parts = Vec::new();
    for &u in &uses.values {
        let Op::Part(k) = f.op(u) else { return None };
        parts.push((k, u));
    }
    let (x, y) = (Sum::of(f, inst.args[1]), Sum::of(f, inst.args[2]));
    let at = (x.fixed as i32, y.fixed as i32);
    Some((Spot { image: inst.args[0], x: x.terms, y: y.terms, guard: inst.guard }, Texel { v, at, parts }))
}

fn covered(texels: &[Texel]) -> Vec<(i32, i32)> {
    let mut left: BTreeSet<(i32, i32)> = texels.iter().map(|t| (t.at.1, t.at.0)).collect();
    let mut out = Vec::new();
    while let Some(&(y, x)) = left.first() {
        let holds = |cx: i32, cy: i32| [(0, 0), (0, 1), (1, 0), (1, 1)].iter().filter(|&&(dy, dx)| left.contains(&(cy + dy, cx + dx))).count();
        let corner = [(x, y), (x - 1, y)].into_iter().max_by_key(|&(cx, cy)| holds(cx, cy)).unwrap();
        for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            left.remove(&(corner.1 + dy, corner.0 + dx));
        }
        out.push(corner);
    }
    out
}

fn worth(texels: &[Texel]) -> bool {
    let kinds: BTreeSet<u8> = texels.iter().flat_map(|t| t.parts.iter().map(|part| part.0)).collect();
    let places: BTreeSet<(i32, i32)> = texels.iter().map(|t| t.at).collect();
    let (x, y) = texels[0].at;
    let near = places.iter().all(|&(a, b)| {
        let within = |k: Option<i32>| k.is_some_and(|k| REACH.contains(&k) && REACH.contains(&(k - 1)));
        within(a.checked_sub(x)) && within(b.checked_sub(y))
    });
    near && !kinds.is_empty() && covered(texels).len() * kinds.len() + SPARED < places.len()
}

impl Idiom for Quads {
    fn name(&self) -> &'static str {
        "texels read four at a time"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        let mut out = Vec::new();
        for &b in &seen.graph.order {
            let mut groups: Vec<(Spot, Vec<Texel>)> = Vec::new();
            let mut close = |groups: &mut Vec<(Spot, Vec<Texel>)>| {
                for (_, texels) in groups.drain(..) {
                    if texels.len() > SPARED + 1 && worth(&texels) {
                        out.push(Site { entry: b, exit: b, values: texels.iter().map(|t| t.v).collect(), words: Vec::new() });
                    }
                }
            };
            for &v in f.blocks[b as usize].body.iter().filter(|v| seen.live[v.0 as usize]) {
                if f.op(v).writes() {
                    close(&mut groups);
                    continue;
                }
                let Some((spot, texel)) = texel(seen, v) else { continue };
                match groups.iter_mut().find(|group| group.0 == spot) {
                    Some(group) => group.1.push(texel),
                    None => groups.push((spot, vec![texel])),
                }
            }
            close(&mut groups);
        }
        out
    }

    fn rewrite(&self, f: &mut Func, site: &Site, opts: &ShaderOptions) -> Result<(), Refused> {
        let mut users: HashMap<V, Vec<(u8, V)>> = HashMap::default();
        for (k, inst) in f.insts.iter().enumerate() {
            if let Op::Part(part) = inst.op
                && site.values.contains(&inst.args[0])
            {
                users.entry(inst.args[0]).or_default().push((part, V(k as u32)));
            }
        }
        let sums: Vec<[Sum; 2]> = site.values.iter().map(|&v| [Sum::of(f, f.args(v)[1]), Sum::of(f, f.args(v)[2])]).collect();
        let texels: Vec<Texel> = site
            .values
            .iter()
            .zip(&sums)
            .map(|(&v, sum)| Texel {
                v,
                at: (sum[0].fixed as i32, sum[1].fixed as i32),
                parts: users.remove(&v).unwrap_or_default(),
            })
            .collect();
        let first = site.values[0];
        let Inst { args, guard, .. } = f.insts[first.0 as usize].clone();
        let (image, (ox, oy)) = (args[0], texels[0].at);
        let zero = f.word(0);
        let size = f.pure(Op::QuerySize(SDIM_2D as u8), Ty::Words(4), &[image, zero]);
        let one = f.float(1.0);
        let at = [0u8, 1].map(|k| {
            let n = f.part(size, k);
            let n = f.f(Op::UToF, &[n]);
            let step = f.f(Op::Rcp, &[n]);
            let x = f.f(Op::SToF, &[args[1 + usize::from(k)]]);
            let x = f.f(Op::FAdd, &[x, one]);
            f.f(Op::FMul, &[x, step])
        });
        let words = EDGE.map(|word| f.word(word));
        let mut sampler = Args::from_slice(&words);
        if opts.texture_mirror() {
            sampler.push(image);
        }
        let sampler = f.u(Op::Sampler { shadow: false }, &sampler);
        let kinds: BTreeSet<u8> = texels.iter().flat_map(|t| t.parts.iter().map(|part| part.0)).collect();
        let mut made: BTreeMap<(i32, i32, u8), V> = BTreeMap::new();
        let mut fresh = Vec::new();
        for (cx, cy) in covered(&texels) {
            let (dx, dy) = (cx - ox, cy - oy);
            let by = f.word((dx & 63) as u32 | ((dy & 63) as u32) << 8);
            for &kind in &kinds {
                let how = Sampling { dim: SDIM_2D as u8, lod: Lod::Zero, shadow: false, gather: Some(kind), offset: true, clamp: false };
                let v = f.raw(Op::Sample(how), Ty::Floats(4), Args::from_slice(&[image, sampler, at[0], at[1], by]), site.entry);
                f.only_where(v, guard);
                fresh.push(v);
                for (k, (x, y)) in (0u8..).zip([(0, 1), (1, 1), (1, 0), (0, 0)]) {
                    let part = f.part(v, k);
                    made.entry((cx + x, cy + y, kind)).or_insert(part);
                }
            }
        }
        let body = &mut f.blocks[site.entry as usize].body;
        let spot = body.iter().position(|&v| v == first).ok_or(Refused("a texel that is gone".into()))?;
        body.splice(spot..spot, fresh);
        let swaps: HashMap<V, V> = texels
            .iter()
            .flat_map(|t| t.parts.iter().map(|&(kind, part)| (part, made[&(t.at.0, t.at.1, kind)])))
            .collect();
        swap_values(f, &swaps);
        Ok(())
    }
}
