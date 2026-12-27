use crate::lane::maps::{HashMap, HashSet};
use std::rc::Rc;

use super::super::ir::*;
use super::corpo_ways::Ways;
use super::luz_tables::whole;
use super::{Seen, threads};
use crate::gfx10::exec::num;
use crate::spirv::ShaderStage;

const DEEP: u32 = 256;
const MOST_THREADS: u32 = 1024;

pub(in crate::lane) type Row = Rc<[Option<u32>]>;

pub(in crate::lane) struct Lanes<'s, 'a> {
    pub seen: &'s Seen<'a>,
    pub ways: &'s Ways<'s>,
    pub threads: u32,
    size: [u32; 3],
    none: Row,
    known: HashMap<V, Row>,
    active: HashMap<At, Rc<[bool]>>,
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

fn turned(x: f32) -> f64 {
    let x = f64::from(x);
    (x - x.round()) * std::f64::consts::TAU
}

fn real(op: Op, x: &[f32]) -> Option<f32> {
    let wide = |k: usize| f64::from(x[k]);
    Some(match op {
        Op::FAdd => x[0] + x[1],
        Op::FMul => x[0] * x[1],
        Op::Fma => x[0].mul_add(x[1], x[2]),
        Op::FNeg => -x[0],
        Op::FAbs => x[0].abs(),
        Op::FMin => num::min32(x[0], x[1]),
        Op::FMax => num::max32(x[0], x[1]),
        Op::FSat => num::clamp01(wide(0)) as f32,
        Op::Rcp => 1.0 / x[0],
        Op::Sqrt => x[0].sqrt(),
        Op::Rsq => (1.0 / wide(0).sqrt()) as f32,
        Op::Exp2 => wide(0).exp2() as f32,
        Op::Log2 => wide(0).log2() as f32,
        Op::Sin => turned(x[0]).sin() as f32,
        Op::Cos => turned(x[0]).cos() as f32,
        Op::Floor => x[0].floor(),
        Op::Ceil => x[0].ceil(),
        Op::Trunc => x[0].trunc(),
        Op::Round => x[0].round_ties_even(),
        Op::Fract => x[0] - x[0].floor(),
        _ => return None,
    })
}

pub(super) fn cell(op: Op, x: &[u32]) -> Option<u32> {
    if let Some(bits) = whole(op, x) {
        return Some(bits);
    }
    let float = |k: usize| f32::from_bits(x[k]);
    Some(match op {
        Op::UBits => x[0] >> (x[1] & 31),
        Op::BitCount => x[0].count_ones(),
        Op::LowBit if x[0] != 0 => x[0].trailing_zeros(),
        Op::OneOf => *x.get(1 + x[0] as usize)?,
        Op::UToF => (x[0] as f32).to_bits(),
        Op::SToF => (x[0] as i32 as f32).to_bits(),
        Op::FToU => float(0) as u32,
        Op::FToS => float(0) as i32 as u32,
        Op::FCmp(c, ordered) => {
            let (a, b) = (float(0), float(1));
            u32::from(if a.is_nan() || b.is_nan() { !ordered } else { c.holds(a, b) })
        }
        _ => {
            let x: Vec<f32> = x.iter().map(|&k| f32::from_bits(k)).collect();
            real(op, &x)?.to_bits()
        }
    })
}

impl<'s, 'a> Lanes<'s, 'a> {
    pub fn of(seen: &'s Seen<'a>, ways: &'s Ways<'s>) -> Option<Self> {
        let count = threads(seen.f, seen.opts);
        let size = seen.f.size.unwrap_or(seen.opts.workgroup_size.map(|n| n.max(1)));
        let fair = seen.opts.stage == ShaderStage::Compute && size.iter().product::<u32>() == count && count <= MOST_THREADS;
        fair.then(|| Self {
            seen,
            ways,
            threads: count,
            size,
            none: vec![None; count as usize].into(),
            known: HashMap::default(),
            active: HashMap::default(),
        })
    }

    pub fn row(&mut self, v: V) -> Row {
        self.read(v, DEEP)
    }

    fn read(&mut self, v: V, depth: u32) -> Row {
        if let Some(row) = self.known.get(&v) {
            return row.clone();
        }
        let row = if depth == 0 { self.none.clone() } else { self.made(v, depth - 1) };
        self.known.insert(v, row.clone());
        row
    }

    fn made(&mut self, v: V, depth: u32) -> Row {
        let f = self.seen.f;
        let inst = &f.insts[v.0 as usize];
        if inst.home != NOWHERE || !matches!(inst.ty, Ty::U32 | Ty::F32 | Ty::Bool) {
            return self.none.clone();
        }
        let all = 0..self.threads;
        match inst.op {
            Op::Const(bits) => return all.map(|_| Some(bits)).collect(),
            Op::Input(input) => {
                let lanes = if self.seen.opts.wave64 { 64 } else { 32 };
                return all.map(|k| place(input, k, self.size, lanes)).collect();
            }
            Op::LaneBit => {
                let lanes = if self.seen.opts.wave64 { 64 } else { 32 };
                let words: Vec<Row> = inst.args.iter().map(|&a| self.read(a, depth)).collect();
                return all
                    .map(|k| {
                        let lane = k % lanes;
                        let half = usize::from(lane >= 32 && words.len() == 2);
                        words[half][k as usize].map(|bits| bits >> (lane & 31) & 1)
                    })
                    .collect();
            }
            _ if inst.args.is_empty() => return self.none.clone(),
            _ => {}
        }
        if inst.args.iter().any(|&a| !matches!(f.ty(a), Ty::U32 | Ty::F32 | Ty::Bool)) {
            return self.none.clone();
        }
        let loose = matches!(inst.op, Op::Select | Op::BAnd | Op::BOr);
        let mut of: Vec<Row> = Vec::with_capacity(inst.args.len());
        for &a in &inst.args {
            let row = self.read(a, depth);
            if !loose && row.iter().all(Option::is_none) {
                return self.none.clone();
            }
            of.push(row);
        }
        all.map(|k| {
            let at = |j: usize| of[j][k as usize];
            match inst.op {
                Op::Select => at(0).and_then(|on| if on != 0 { at(1) } else { at(2) }),
                Op::BAnd if at(0) == Some(0) || at(1) == Some(0) => Some(0),
                Op::BOr if at(0) == Some(1) || at(1) == Some(1) => Some(1),
                op => {
                    let args: Option<Vec<u32>> = of.iter().map(|row| row[k as usize]).collect();
                    cell(op, &args?)
                }
            }
        })
        .collect()
    }

    pub fn here(&mut self, b: At) -> Rc<[bool]> {
        if let Some(here) = self.active.get(&b) {
            return here.clone();
        }
        let ways = self.ways;
        let mut here = vec![true; self.threads as usize];
        for (&c, &on) in ways.known(b) {
            let row = self.row(c);
            for (h, told) in here.iter_mut().zip(row.iter()) {
                *h &= told.is_none_or(|k| (k != 0) == on);
            }
        }
        let here: Rc<[bool]> = here.into();
        self.active.insert(b, here.clone());
        here
    }

    pub fn at(&mut self, v: V) -> Vec<bool> {
        let inst = &self.seen.f.insts[v.0 as usize];
        let mut here = self.here(inst.home).to_vec();
        if let Some(guard) = inst.guard {
            let row = self.row(guard);
            for (h, told) in here.iter_mut().zip(row.iter()) {
                *h &= *told != Some(0);
            }
        }
        here
    }

    pub fn told(&mut self, v: V, on: &[bool]) -> Option<Vec<Option<u32>>> {
        let row = self.row(v);
        let some = on.iter().any(|&on| on);
        let all = row.iter().zip(on).all(|(told, &on)| !on || told.is_some());
        (some && all).then(|| row.iter().zip(on).map(|(&told, &on)| told.filter(|_| on)).collect())
    }

    pub fn needs(&mut self) -> HashMap<V, Vec<bool>> {
        let f = self.seen.f;
        let mut needs: HashMap<V, Vec<bool>> = HashMap::default();
        let mut stack: Vec<V> = Vec::new();
        let add = |needs: &mut HashMap<V, Vec<bool>>, stack: &mut Vec<V>, v: V, on: &[bool]| {
            let held = needs.entry(v).or_insert_with(|| vec![false; on.len()]);
            let mut more = false;
            for (h, &on) in held.iter_mut().zip(on) {
                more |= on && !*h;
                *h |= on;
            }
            if more && f.insts[v.0 as usize].home == NOWHERE {
                stack.push(v);
            }
        };
        for &b in &self.seen.graph.order {
            let block = &f.blocks[b as usize];
            for &v in block.body.iter().filter(|v| self.seen.live[v.0 as usize]) {
                let on = self.at(v);
                let inst = &f.insts[v.0 as usize];
                for &a in &inst.args {
                    add(&mut needs, &mut stack, a, &on);
                }
                if let Some(guard) = inst.guard {
                    let here = self.here(b);
                    add(&mut needs, &mut stack, guard, &here);
                }
            }
            if let End::If(c, ..) = block.end {
                let here = self.here(b);
                add(&mut needs, &mut stack, c, &here);
            }
            for &p in block.phis.iter().filter(|p| self.seen.live[p.0 as usize]) {
                for (&from, &a) in block.preds.iter().zip(f.args(p)) {
                    if self.seen.graph.reached(from) {
                        let here = self.here(from);
                        add(&mut needs, &mut stack, a, &here);
                    }
                }
            }
        }
        while let Some(v) = stack.pop() {
            let on = needs[&v].clone();
            let inst = &f.insts[v.0 as usize];
            if inst.op != Op::Select {
                for &a in &inst.args {
                    add(&mut needs, &mut stack, a, &on);
                }
                continue;
            }
            let picks = self.row(inst.args[0]);
            let side = |yes: bool| -> Vec<bool> {
                on.iter().zip(picks.iter()).map(|(&on, told)| on && told.is_none_or(|k| (k != 0) == yes)).collect()
            };
            add(&mut needs, &mut stack, inst.args[0], &on);
            add(&mut needs, &mut stack, inst.args[1], &side(true));
            add(&mut needs, &mut stack, inst.args[2], &side(false));
        }
        needs
    }

    pub fn cone(&self, v: V, enough: usize) -> usize {
        let f = self.seen.f;
        let mut stack = vec![v];
        let mut held = HashSet::default();
        while let Some(v) = stack.pop() {
            if held.len() < enough && f.insts[v.0 as usize].home == NOWHERE && !f.args(v).is_empty() && held.insert(v) {
                stack.extend(f.args(v).iter().copied());
            }
        }
        held.len()
    }
}
