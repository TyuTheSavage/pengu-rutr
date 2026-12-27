use std::collections::BTreeSet;
use crate::lane::maps::{HashMap, HashSet};
use std::rc::Rc;

use super::super::flow::swap_values;
use super::super::ir::*;
use super::super::{Refused, refuse};
use super::{Idiom, Seen, Site};
use crate::spirv::{ShaderOptions, ShaderStage};

const DEEP: u32 = 192;
const MOST_THREADS: u32 = 64;
const MOST_WORDS: usize = 4;
const LEAST_CONE: usize = 14;
const CLOSE: f32 = 1e-4;

pub(super) struct Tables;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Cell {
    bits: u32,
    rough: bool,
}

type Row = Option<Rc<[Cell]>>;

struct Rows<'a, 'b> {
    seen: &'a Seen<'b>,
    size: [u32; 3],
    threads: u32,
    known: HashMap<V, Row>,
}

fn place(input: Input, thread: u32, size: [u32; 3], lanes: u32) -> Option<u32> {
    Some(match input {
        Input::Index => thread,
        Input::LaneInWave => thread % lanes,
        Input::WaveInGroup => thread / lanes,
        Input::LocalId(0) => thread % size[0],
        Input::LocalId(1) => thread / size[0] % size[1],
        Input::LocalId(2) => thread / (size[0] * size[1]),
        _ => return None,
    })
}

pub(super) fn whole(op: Op, x: &[u32]) -> Option<u32> {
    let shift = |n: u32| n & 31;
    let on = |yes: bool| u32::from(yes);
    Some(match op {
        Op::Bits => x[0],
        Op::IAdd => x[0].wrapping_add(x[1]),
        Op::ISub => x[0].wrapping_sub(x[1]),
        Op::IMul => x[0].wrapping_mul(x[1]),
        Op::Shl => x[0] << shift(x[1]),
        Op::Shr => x[0] >> shift(x[1]),
        Op::Sar => (x[0] as i32 >> shift(x[1])) as u32,
        Op::And => x[0] & x[1],
        Op::Or => x[0] | x[1],
        Op::Xor => x[0] ^ x[1],
        Op::Not => !x[0],
        Op::UMin => x[0].min(x[1]),
        Op::UMax => x[0].max(x[1]),
        Op::SMin => (x[0] as i32).min(x[1] as i32) as u32,
        Op::SMax => (x[0] as i32).max(x[1] as i32) as u32,
        Op::UBits if x[2] < 32 => x[0] >> shift(x[1]) & ((1 << x[2]) - 1),
        Op::UCmp(c) => on(c.holds(x[0], x[1])),
        Op::SCmp(c) => on(c.holds(x[0] as i32, x[1] as i32)),
        Op::BAnd => x[0] & x[1],
        Op::BOr => x[0] | x[1],
        Op::BXor => x[0] ^ x[1],
        Op::BNot => x[0] ^ 1,
        Op::Select => if x[0] != 0 { x[1] } else { x[2] },
        _ => return None,
    })
}

fn real(op: Op, x: &[f32]) -> Option<f32> {
    Some(match op {
        Op::FAdd => x[0] + x[1],
        Op::FMul => x[0] * x[1],
        Op::Fma => x[0].mul_add(x[1], x[2]),
        Op::FNeg => -x[0],
        Op::FAbs => x[0].abs(),
        Op::FMin => x[0].min(x[1]),
        Op::FMax => x[0].max(x[1]),
        Op::FSat => x[0].clamp(0.0, 1.0),
        Op::Rcp => 1.0 / x[0],
        Op::Sqrt => x[0].sqrt(),
        Op::Rsq => 1.0 / x[0].sqrt(),
        Op::Floor => x[0].floor(),
        Op::Ceil => x[0].ceil(),
        Op::Trunc => x[0].trunc(),
        Op::Round => x[0].round_ties_even(),
        Op::Fract => x[0] - x[0].floor(),
        Op::Sin => turned(x[0]).sin(),
        Op::Cos => turned(x[0]).cos(),
        _ => return None,
    })
}

fn turned(x: f32) -> f32 {
    (x - x.round()) * std::f32::consts::TAU
}

fn cell(op: Op, of: &[Cell]) -> Option<Cell> {
    let rough = of.iter().any(|c| c.rough);
    let bits: Vec<u32> = of.iter().map(|c| c.bits).collect();
    if let Some(bits) = whole(op, &bits) {
        let rough = if op == Op::Select { of[if bits_on(of) { 1 } else { 2 }].rough } else { rough };
        return Some(Cell { bits, rough });
    }
    match op {
        Op::UToF => return Some(Cell { bits: (bits[0] as f32).to_bits(), rough }),
        Op::SToF => return Some(Cell { bits: (bits[0] as i32 as f32).to_bits(), rough }),
        _ => {}
    }
    let x: Vec<f32> = bits.iter().map(|&k| f32::from_bits(k)).collect();
    if x.iter().any(|x| !x.is_finite()) {
        return None;
    }
    let edge = match op {
        Op::FToS | Op::FToU | Op::Floor | Op::Ceil | Op::Trunc | Op::Fract => Some(x[0].round()),
        Op::Round => Some(x[0].floor() + 0.5),
        _ => None,
    };
    if rough && edge.is_some_and(|edge| (x[0] - edge).abs() < CLOSE * x[0].abs().max(1.0)) {
        return None;
    }
    match op {
        Op::FToS => return Some(Cell { bits: x[0] as i32 as u32, rough: false }),
        Op::FToU => return Some(Cell { bits: x[0] as u32, rough: false }),
        Op::FCmp(c, _) => {
            let near = (x[0] - x[1]).abs() < CLOSE * x[0].abs().max(x[1].abs());
            return (!rough || !near).then(|| Cell { bits: u32::from(c.holds(x[0], x[1])), rough: false });
        }
        _ => {}
    }
    let y = real(op, &x)?;
    y.is_finite().then(|| Cell { bits: y.to_bits(), rough: rough || matches!(op, Op::Rcp | Op::Rsq | Op::Sqrt | Op::Sin | Op::Cos) })
}

fn bits_on(of: &[Cell]) -> bool {
    of[0].bits != 0
}

impl Rows<'_, '_> {
    fn of(&mut self, v: V, depth: u32) -> Row {
        if let Some(known) = self.known.get(&v) {
            return known.clone();
        }
        let made = if depth == 0 { None } else { self.made(v, depth - 1) };
        self.known.insert(v, made.clone());
        made
    }

    fn made(&mut self, v: V, depth: u32) -> Row {
        let inst = &self.seen.f.insts[v.0 as usize];
        let threads = 0..self.threads;
        if inst.home != NOWHERE || !matches!(inst.ty, Ty::U32 | Ty::F32 | Ty::Bool) {
            return None;
        }
        match inst.op {
            Op::Const(bits) => return Some(threads.map(|_| Cell { bits, rough: false }).collect()),
            Op::Input(input) => {
                let lanes = if self.seen.opts.wave64 { 64 } else { 32 };
                let row = threads.map(|k| place(input, k, self.size, lanes).map(|bits| Cell { bits, rough: false }));
                return row.collect::<Option<Vec<Cell>>>().map(Rc::from);
            }
            _ if inst.args.is_empty() => return None,
            _ => {}
        }
        let mut of = Vec::with_capacity(inst.args.len());
        for &a in &inst.args {
            of.push(self.of(a, depth)?);
        }
        let row = threads.map(|k| {
            let args: Vec<Cell> = of.iter().map(|row| row[k as usize]).collect();
            cell(inst.op, &args)
        });
        row.collect::<Option<Vec<Cell>>>().map(Rc::from)
    }

    fn cone(&mut self, v: V) -> usize {
        let f = self.seen.f;
        let mut stack = vec![v];
        let mut held = HashSet::default();
        while let Some(v) = stack.pop() {
            if held.len() < LEAST_CONE && !f.args(v).is_empty() && held.insert(v) {
                stack.extend(f.args(v).iter().copied());
            }
        }
        held.len()
    }

    fn choose(&mut self, v: V, chosen: &mut HashMap<V, Vec<u32>>, asked: &mut HashSet<V>) {
        let mut stack = vec![v];
        while let Some(v) = stack.pop() {
            if !asked.insert(v) || self.cone(v) < LEAST_CONE {
                continue;
            }
            let ty = self.seen.f.ty(v);
            let row = self.of(v, DEEP);
            match row.as_deref().filter(|_| ty != Ty::F32).and_then(packed) {
                Some(table) => {
                    chosen.insert(v, table);
                }
                None => stack.extend(self.seen.f.args(v).iter().copied()),
            }
        }
    }
}

fn packed(row: &[Cell]) -> Option<Vec<u32>> {
    let mut period = row.len();
    if !period.is_power_of_two() {
        return None;
    }
    while period > 1 && (0..period / 2).all(|k| row[k].bits == row[k + period / 2].bits) {
        period /= 2;
    }
    let most = row.iter().map(|c| c.bits).max()?;
    let width = (32 - most.leading_zeros()).max(1).next_power_of_two();
    if width > 16 || period * width as usize > 32 * MOST_WORDS {
        return None;
    }
    let each = (32 / width) as usize;
    let mut table = vec![period as u32, width];
    for some in row[..period].chunks(each) {
        table.push(some.iter().enumerate().fold(0, |word, (k, c)| word | c.bits << (k as u32 * width)));
    }
    Some(table)
}

fn dead(seen: &Seen, chosen: &HashMap<V, Vec<u32>>) -> usize {
    let mut gone: HashSet<V> = chosen.keys().copied().collect();
    let mut stack: Vec<V> = chosen.keys().copied().collect();
    while let Some(v) = stack.pop() {
        for &a in seen.f.args(v) {
            let uses = seen.uses(a);
            if seen.f.args(a).is_empty() || !uses.ends.is_empty() || uses.values.iter().any(|u| !gone.contains(u)) {
                continue;
            }
            if gone.insert(a) {
                stack.push(a);
            }
        }
    }
    gone.len()
}

impl Idiom for Tables {
    fn name(&self) -> &'static str {
        "answers a lane always gives"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        let size = seen.opts.workgroup_size.map(|n| n.max(1));
        let threads = seen.threads();
        if seen.opts.stage != ShaderStage::Compute || f.size.is_some() || threads > MOST_THREADS || size.iter().product::<u32>() != threads {
            return Vec::new();
        }
        let mut rows = Rows { seen, size, threads, known: HashMap::default() };
        let mut edges = BTreeSet::new();
        for (k, inst) in f.insts.iter().enumerate().filter(|&(k, _)| seen.live[k]) {
            if inst.home != NOWHERE || rows.of(V(k as u32), DEEP).is_none() {
                edges.extend(inst.args.iter().chain(&inst.guard).copied());
            }
        }
        for &b in &seen.graph.order {
            if let End::If(c, ..) = f.blocks[b as usize].end {
                edges.insert(c);
            }
        }
        let mut chosen = HashMap::default();
        let mut asked = HashSet::default();
        for v in edges {
            if rows.of(v, DEEP).is_some() {
                rows.choose(v, &mut chosen, &mut asked);
            }
        }
        if chosen.is_empty() || dead(seen, &chosen) < 3 * chosen.len() + LEAST_CONE {
            return Vec::new();
        }
        let mut site = Site::default();
        let mut list: Vec<(V, Vec<u32>)> = chosen.into_iter().collect();
        list.sort_unstable();
        for (v, table) in list {
            site.values.push(v);
            site.words.push(table.len() as u32);
            site.words.extend(table);
        }
        vec![site]
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let index = f.u(Op::Input(Input::Index), &[]);
        let zero = f.word(0);
        let mut swaps = HashMap::default();
        let mut words = &site.words[..];
        for &v in &site.values {
            let Some((&count, rest)) = words.split_first() else { return refuse("a table cut short") };
            let (table, left) = rest.split_at(count as usize);
            words = left;
            let [period, width, held @ ..] = table else { return refuse("a table cut short") };
            let each = 32 / width;
            let mut word = f.word(held[0]);
            for (k, &next) in held.iter().enumerate().skip(1) {
                let (last, first, next) = (f.word(period - 1), f.word(k as u32 * each), f.word(next));
                let at = f.u(Op::And, &[index, last]);
                let past = f.b(Op::UCmp(Cmp::Ge), &[at, first]);
                word = f.select(past, next, word);
            }
            let (own, scale, n) = (f.word((*period).min(each) - 1), f.word(width.trailing_zeros()), f.word(*width));
            let at = f.u(Op::And, &[index, own]);
            let at = f.u(Op::Shl, &[at, scale]);
            let value = f.u(Op::UBits, &[word, at, n]);
            let value = if f.ty(v) == Ty::Bool { f.b(Op::UCmp(Cmp::Ne), &[value, zero]) } else { value };
            swaps.insert(v, value);
        }
        swap_values(f, &swaps);
        Ok(())
    }
}
