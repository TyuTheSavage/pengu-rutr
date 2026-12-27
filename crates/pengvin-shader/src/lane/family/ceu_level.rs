use super::super::ir::*;
use super::super::pass::Among;
use super::super::{Refused, refuse};
use super::ceu_copy::split_sum;
use super::ceu_lanes::Lanes;
use super::corpo_ways::Ways;
use super::{Idiom, Seen, Site, Sum, group};
use crate::spirv::indexed_abi::SDIM_2D;
use crate::spirv::{ShaderOptions, ShaderStage};

const DEEP: u32 = 12;
const QUAD: [usize; 2] = [1, 2];

pub(super) struct Level;

#[derive(Clone, Debug, Default, PartialEq)]
struct Slope {
    steps: f32,
    by: Vec<V>,
}

struct Look<'l, 's, 'a> {
    lanes: &'l mut Lanes<'s, 'a>,
}

impl Look<'_, '_, '_> {
    fn steps(&mut self, v: V, hop: usize) -> Option<f32> {
        let seen = self.lanes.seen;
        let (_, moving) = split_sum(seen, &Sum::of(seen.f, v));
        let mut place = vec![0i64; self.lanes.threads as usize];
        for (v, by) in moving.terms {
            let row = self.lanes.row(v);
            for (at, told) in place.iter_mut().zip(row.iter()) {
                *at += i64::from((*told)?) * i64::from(by as i32);
            }
        }
        let first = *place.get(hop)? - place[0];
        let same = (0..place.len()).filter(|k| k & hop == 0).all(|k| place.get(k | hop).is_some_and(|far| far - place[k] == first));
        same.then_some(first as f32)
    }

    fn slope(&mut self, v: V, hop: usize, depth: u32) -> Option<Slope> {
        let seen = self.lanes.seen;
        let f = seen.f;
        if f.constant(v).is_some() || seen.even(v, Among::Group) {
            return Some(Slope::default());
        }
        if depth == 0 || f.insts[v.0 as usize].home != NOWHERE {
            return None;
        }
        let of = f.args(v);
        let level = |s: &Slope| s.steps == 0.0;
        let added = |a: Slope, b: Slope| if level(&a) { Some(b) } else { level(&b).then_some(a) };
        match f.op(v) {
            Op::UToF | Op::SToF => self.steps(of[0], hop).map(|steps| Slope { steps, by: Vec::new() }),
            Op::FNeg => self.slope(of[0], hop, depth - 1).map(|s| Slope { steps: -s.steps, ..s }),
            Op::FAdd => added(self.slope(of[0], hop, depth - 1)?, self.slope(of[1], hop, depth - 1)?),
            Op::FMul | Op::Fma => {
                let (a, b) = if seen.even(of[0], Among::Group) { (of[1], of[0]) } else { (of[0], of[1]) };
                if !seen.even(b, Among::Group) {
                    return None;
                }
                let mut own = self.slope(a, hop, depth - 1)?;
                match f.constant(b) {
                    Some(bits) => own.steps *= f32::from_bits(bits),
                    None if own.steps != 0.0 => own.by.push(b),
                    None => {}
                }
                match of.get(2) {
                    Some(&c) => added(own, self.slope(c, hop, depth - 1)?),
                    None => Some(own),
                }
            }
            _ => None,
        }
    }
}

fn regular(f: &Func, v: V) -> bool {
    match f.op(v) {
        Op::Sample(how) => {
            how.lod == Lod::Implicit && how.gather.is_none() && !how.shadow && !how.offset && !how.clamp && u32::from(how.dim) == SDIM_2D
        }
        _ => false,
    }
}

impl Idiom for Level {
    fn name(&self) -> &'static str {
        "the level of an even grid of samples"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        if seen.opts.stage != ShaderStage::Compute || !seen.body().any(|(_, v)| regular(f, v)) {
            return Vec::new();
        }
        let ways = Ways::of(seen);
        let Some(mut lanes) = Lanes::of(seen, &ways) else { return Vec::new() };
        let [_, tall, deep] = group(f, seen.opts);
        if lanes.threads < 4 || tall != 1 || deep != 1 {
            return Vec::new();
        }
        let mut look = Look { lanes: &mut lanes };
        let mut out = Vec::new();
        for (_, v) in seen.body().filter(|&(_, v)| regular(f, v)) {
            let of = f.args(v);
            if !seen.even(of[0], Among::Group) {
                continue;
            }
            let mut site = Site { values: vec![v], ..Site::default() };
            let fits = QUAD.iter().all(|&hop| {
                let sides = [look.slope(of[2], hop, DEEP), look.slope(of[3], hop, DEEP)];
                let [Some(across), Some(down)] = sides else { return false };
                let (side, own) = match (across.steps != 0.0, down.steps != 0.0) {
                    (true, false) => (0, across),
                    (false, true) => (1, down),
                    _ => return false,
                };
                site.words.extend([side, own.steps.abs().to_bits(), own.by.len() as u32]);
                site.values.extend(own.by);
                own.steps.is_finite()
            });
            if fits {
                out.push(site);
            }
        }
        out
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let Some((&v, factors)) = site.values.split_first() else { return refuse("a sample of no grid") };
        let Op::Sample(how) = f.op(v) else { return refuse("a sample of no grid") };
        let mut factors = factors.iter().copied();
        let (image, zero) = (f.args(v)[0], f.word(0));
        let size = f.pure(Op::QuerySize(how.dim), Ty::Words(4), &[image, zero]);
        let mut widest: Option<V> = None;
        for hop in site.words.chunks_exact(3) {
            let texels = f.part(size, hop[0] as u8);
            let texels = f.f(Op::UToF, &[texels]);
            let mut step = f.float_bits(hop[1]);
            for _ in 0..hop[2] {
                let Some(by) = factors.next() else { return refuse("a grid with half a step") };
                step = f.f(Op::FMul, &[step, by]);
            }
            let step = f.f(Op::FAbs, &[step]);
            let wide = f.f(Op::FMul, &[step, texels]);
            widest = Some(widest.map_or(wide, |other| f.f(Op::FMax, &[other, wide])));
        }
        let Some(wide) = widest else { return refuse("a grid with no step") };
        let level = f.f(Op::Log2, &[wide]);
        let inst = &mut f.insts[v.0 as usize];
        inst.op = Op::Sample(Sampling { lod: Lod::Level, ..how });
        inst.args.push(level);
        Ok(())
    }
}
