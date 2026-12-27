use std::collections::BTreeMap;
use crate::lane::maps::{HashMap, HashSet};

use super::super::flow::swap_values;
use super::super::ir::*;
use super::super::{Refused, refuse};
use super::ceu_lanes::Lanes;
use super::corpo_ways::Ways;
use super::{Idiom, Seen, Site};
use crate::spirv::{ShaderOptions, ShaderStage};

const MOST_THREADS: u32 = 64;
const LEAST_CONE: usize = 10;
const LEAST_CHOICE: usize = 8;
const CLOSE: f64 = 1e-6;
const TABLE: u32 = 1 << 31;
const MOST_FIELDS: usize = 2;

pub(super) struct Fixed;

type Told = Vec<Option<u32>>;

fn alike(ty: Ty, told: &[Option<u32>]) -> Option<u32> {
    let mut held = told.iter().flatten().copied();
    let first = held.next()?;
    if held.clone().all(|bits| bits == first) {
        return Some(first);
    }
    if ty != Ty::F32 {
        return None;
    }
    let all: Vec<f64> = told.iter().flatten().map(|&bits| f64::from(f32::from_bits(bits))).collect();
    if all.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let (lo, hi) = all.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &x| (lo.min(x), hi.max(x)));
    let near = lo * hi > 0.0 && hi - lo <= CLOSE * lo.abs().max(hi.abs());
    near.then(|| ((all.iter().sum::<f64>() / all.len() as f64) as f32).to_bits())
}

fn folded(told: &[Option<u32>]) -> Vec<u32> {
    let mut row = told.to_vec();
    while row.len() > 1 {
        let half = row.len() / 2;
        let same = (0..half).all(|k| match (row[k], row[k + half]) {
            (Some(a), Some(b)) => a == b,
            _ => true,
        });
        if !same {
            break;
        }
        for k in 0..half {
            row[k] = row[k].or(row[k + half]);
        }
        row.truncate(half);
    }
    row.into_iter().map(|bits| bits.unwrap_or(0)).collect()
}

struct Hunt<'l, 's, 'a> {
    lanes: &'l mut Lanes<'s, 'a>,
    needs: HashMap<V, Vec<bool>>,
    chosen: BTreeMap<V, Vec<u32>>,
    met: HashSet<V>,
}

impl Hunt<'_, '_, '_> {
    fn told(&mut self, v: V) -> Option<Told> {
        let on = self.needs.get(&v)?;
        self.lanes.told(v, on)
    }

    fn peeled(&mut self, mut v: V) -> V {
        let f = self.lanes.seen.f;
        loop {
            let slight = matches!(
                f.op(v),
                Op::IAdd
                    | Op::ISub
                    | Op::IMul
                    | Op::Shl
                    | Op::Shr
                    | Op::And
                    | Op::Or
                    | Op::Xor
                    | Op::UMin
                    | Op::UMax
                    | Op::SMin
                    | Op::SMax
                    | Op::Bits
                    | Op::FNeg
                    | Op::FAbs
                    | Op::FAdd
                    | Op::FMul
            );
            let mut moving = f.args(v).iter().copied().filter(|&a| f.constant(a).is_none());
            let (Some(next), None) = (moving.next(), moving.next()) else { return v };
            if !slight || self.lanes.cone(next, LEAST_CONE) < LEAST_CONE || self.told(next).is_none() {
                return v;
            }
            v = next;
        }
    }

    fn visit(&mut self, v: V) {
        let f = self.lanes.seen.f;
        let mut stack = vec![v];
        while let Some(v) = stack.pop() {
            if f.insts[v.0 as usize].home != NOWHERE || f.args(v).is_empty() || !self.met.insert(v) {
                continue;
            }
            let Some(told) = self.told(v) else {
                stack.extend(f.args(v).iter().copied());
                continue;
            };
            if let Some(bits) = alike(f.ty(v), &told) {
                self.chosen.insert(v, vec![bits]);
                continue;
            }
            let least = if f.ty(v) == Ty::Bool { LEAST_CHOICE } else { LEAST_CONE };
            if self.lanes.cone(v, least) < least {
                continue;
            }
            let v = if f.ty(v) == Ty::Bool { v } else { self.peeled(v) };
            if self.chosen.contains_key(&v) {
                continue;
            }
            let Some(told) = self.told(v) else { continue };
            let row = match alike(f.ty(v), &told) {
                Some(bits) => vec![bits],
                None => folded(&told),
            };
            self.chosen.insert(v, row);
        }
    }
}

impl Idiom for Fixed {
    fn name(&self) -> &'static str {
        "a sum each lane always works out alike"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        if seen.opts.stage != ShaderStage::Compute || seen.threads() > MOST_THREADS || !seen.threads().is_power_of_two() {
            return Vec::new();
        }
        let ways = Ways::of(seen);
        let Some(mut lanes) = Lanes::of(seen, &ways) else { return Vec::new() };
        let needs = lanes.needs();
        let mut roots: Vec<V> = Vec::new();
        for &b in &seen.graph.order {
            let block = &f.blocks[b as usize];
            for &v in block.phis.iter().chain(&block.body).filter(|v| seen.live[v.0 as usize]) {
                let inst = &f.insts[v.0 as usize];
                roots.extend(inst.args.iter().chain(&inst.guard).copied());
            }
            if let End::If(c, ..) = block.end {
                roots.push(c);
            }
        }
        let mut hunt = Hunt { lanes: &mut lanes, needs, chosen: BTreeMap::new(), met: HashSet::default() };
        for v in roots {
            hunt.visit(v);
        }
        if hunt.chosen.is_empty() {
            return Vec::new();
        }
        let mut site = Site::default();
        for (v, row) in hunt.chosen {
            site.values.push(v);
            site.words.push(if row.len() == 1 { 1 } else { TABLE | row.len() as u32 });
            site.words.extend(row);
        }
        vec![site]
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let index = f.u(Op::Input(Input::Index), &[]);
        let mut swaps = HashMap::default();
        let mut words = &site.words[..];
        for &v in &site.values {
            let Some((&count, rest)) = words.split_first() else { return refuse("a row cut short") };
            let count = (count & !TABLE) as usize;
            if rest.len() < count || count == 0 {
                return refuse("a row cut short");
            }
            let (row, left) = rest.split_at(count);
            words = left;
            let made = match f.ty(v) {
                Ty::Bool => choice(f, index, row),
                Ty::F32 if count == 1 => f.float_bits(row[0]),
                Ty::F32 => {
                    let word = listed(f, index, row);
                    f.cast(word, Ty::F32)
                }
                Ty::U32 => listed(f, index, row),
                _ => return refuse("a row of something no lane lists"),
            };
            swaps.insert(v, made);
        }
        swap_values(f, &swaps);
        Ok(())
    }
}

struct Field {
    from: u32,
    bits: u32,
    by: u32,
}

fn stepped(row: &[u32], shift: u32) -> Option<(Vec<Field>, u32)> {
    let first = row[0] >> shift;
    let steps: Vec<u32> = (0..row.len().ilog2()).map(|bit| (row[1 << bit] >> shift).wrapping_sub(first)).collect();
    let even = row.iter().enumerate().all(|(k, &bits)| {
        let sum = steps.iter().enumerate().filter(|(bit, _)| k >> bit & 1 != 0).fold(first, |sum, (_, &step)| sum.wrapping_add(step));
        sum == bits >> shift
    });
    if !even || steps.iter().any(|&step| step != 0 && !step.is_power_of_two()) {
        return None;
    }
    let mut fields: Vec<Field> = Vec::new();
    for (bit, step) in steps.iter().enumerate().filter(|(_, step)| **step != 0) {
        let (bit, by) = (bit as u32, step.trailing_zeros());
        match fields.last_mut() {
            Some(held) if held.from + held.bits == bit && held.by + held.bits == by => held.bits += 1,
            _ => fields.push(Field { from: bit, bits: 1, by }),
        }
    }
    (fields.len() <= MOST_FIELDS).then_some((fields, first))
}

fn listed(f: &mut Func, index: V, row: &[u32]) -> V {
    if let [bits] = row {
        return f.word(*bits);
    }
    let shift = row.iter().fold(0u32, |all, bits| all | bits).trailing_zeros().min(31);
    if let Some((fields, first)) = stepped(row, shift) {
        let mut sum = f.word(0);
        for Field { from, bits, by } in fields {
            let (from, mask, by) = (f.word(from), f.word((1 << bits) - 1), f.word(by));
            let own = f.u(Op::Shr, &[index, from]);
            let own = f.u(Op::And, &[own, mask]);
            let own = f.u(Op::Shl, &[own, by]);
            sum = f.u(Op::IAdd, &[sum, own]);
        }
        let first = f.word(first);
        let value = f.u(Op::IAdd, &[sum, first]);
        let shift = f.word(shift);
        return f.u(Op::Shl, &[value, shift]);
    }
    let last = f.word(row.len() as u32 - 1);
    let mut args = Args::new();
    args.push(f.u(Op::And, &[index, last]));
    for &bits in row {
        args.push(f.word(bits >> shift));
    }
    let value = f.u(Op::OneOf, &args);
    let shift = f.word(shift);
    f.u(Op::Shl, &[value, shift])
}

fn choice(f: &mut Func, index: V, row: &[u32]) -> V {
    if let [bits] = row {
        return f.yes(*bits != 0);
    }
    let words: Vec<u32> = row.chunks(32).map(|some| some.iter().enumerate().fold(0u32, |word, (k, &on)| word | on << k)).collect();
    let mut word = f.word(words[0]);
    for (k, &next) in words.iter().enumerate().skip(1) {
        let (first, next) = (f.word(32 * k as u32), f.word(next));
        let past = f.b(Op::UCmp(Cmp::Ge), &[index, first]);
        word = f.select(past, next, word);
    }
    let (own, one, zero) = (f.word((row.len() as u32 - 1).min(31)), f.word(1), f.word(0));
    let at = f.u(Op::And, &[index, own]);
    let bit = f.u(Op::Shr, &[word, at]);
    let bit = f.u(Op::And, &[bit, one]);
    f.b(Op::UCmp(Cmp::Ne), &[bit, zero])
}
