use std::collections::BTreeMap;
use crate::lane::maps::{HashMap, HashSet};

use super::flow::{latest, swap_values};
use super::graph::{Graph, NONE};
use super::ir::*;
use super::pass::needed;
use crate::native::{ResourceType, RootType};
use crate::spirv::ShaderOptions;

pub(super) fn constants(f: &mut Func, opts: &ShaderOptions) -> bool {
    if !opts.target.nvk_ir || !opts.target.tunes(19)
        || !f.insts.iter().any(|i| matches!(i.op, Op::Block { dwords: 1, .. }))
    {
        return false;
    }
    let graph = Graph::of(f);
    let live = needed(f, &graph.order);
    let at = latest(f, &graph, &live);
    let mut rows = BTreeMap::new();
    for (i, inst) in f.insts.iter().enumerate() {
        if !live[i] || inst.op != Op::Part(0) || at[i] == NONE {
            continue;
        }
        let load = &f.insts[inst.args[0].0 as usize];
        let Op::Block { dwords: 1, offset } = load.op else { continue };
        let &[base, size, more] = load.args.as_slice() else { continue };
        if load.home != NOWHERE || !load.uniform || !f.is(more, 0) || offset & 3 != 0 {
            continue;
        }
        if f.op(base) != Op::Join64 || f.zeros(f.args(base)[0], 6) & 12 != 12
            || offset >= crate::spirv::MOST_CONSTANT_BYTES
        {
            continue;
        }
        let row = rows.entry((at[i], [base, size, more], offset & !15)).or_insert([None; 4]);
        row[(offset as usize & 15) / 4] = Some(V(i as u32));
    }
    let mut swaps = HashMap::default();
    for ((_, args, start), words) in rows {
        let wide = opts.target.nvidia_sm >= 120 && words.iter().all(Option::is_some);
        for (k, parts) in words.chunks_exact(if wide { 4 } else { 2 }).enumerate() {
            if parts.iter().any(Option::is_none) {
                continue;
            }
            let offset = start + 8 * k as u32;
            let dwords = parts.len() as u8;
            let row = f.pure(Op::Block { dwords, offset }, Ty::Words(dwords), &args);
            for (n, &old) in parts.iter().flatten().enumerate() {
                swaps.insert(old, f.part(row, n as u8));
            }
        }
    }
    if swaps.is_empty() {
        return false;
    }
    swap_values(f, &swaps);
    true
}

fn table_word(f: &Func, opts: &ShaderOptions, v: V) -> Option<(u8, u32)> {
    let Op::Part(k) = f.op(v) else { return None };
    let load = &f.insts[f.args(v)[0].0 as usize];
    let Op::Title { offset, .. } = load.op else { return None };
    let &[lo, hi] = load.args.as_slice() else { return None };
    let user = match f.op(lo) {
        Op::Push(word) => u32::from(word).checked_sub(opts.user_sgpr_base)?,
        Op::Row(word) => word.into(),
        _ => return None,
    };
    if load.home != NOWHERE || !f.is(hi, 0) || offset & 3 != 0 {
        return None;
    }
    (user < u32::from(opts.user_sgpr_count)).then_some((user as u8, u32::try_from(offset).ok()? / 4 + u32::from(k)))
}

fn element_bytes(f: &Func, opts: &ShaderOptions, high: V, count: V) -> Option<u32> {
    let mut pending = vec![(high, count)];
    let mut seen = HashSet::default();
    let mut bytes = None;
    while let Some((high, count)) = pending.pop() {
        if !seen.insert((high, count)) {
            continue;
        }
        let (a, b) = (f.args(high), f.args(count));
        match (f.op(high), f.op(count)) {
            (Op::Select, Op::Select) if a[0] == b[0] => {
                pending.extend([(a[1], b[1]), (a[2], b[2])]);
            }
            (Op::Phi, Op::Phi) if a.len() == b.len() && f.insts[high.0 as usize].home == f.insts[count.0 as usize].home => {
                pending.extend(a.iter().copied().zip(b.iter().copied()));
            }
            _ => {
                let (user, second) = table_word(f, opts, high)?;
                if table_word(f, opts, count)? != (user, second + 1) {
                    return None;
                }
                let start = second.checked_sub(1)?;
                let mut views = opts.table_views.iter().filter(|v| v.user_data == user && v.table_offset_dwords == start);
                let view = views.next()?;
                if views.next().is_some() || view.root != RootType::Table || view.dwords != 4 {
                    return None;
                }
                let stride = match view.kind {
                    ResourceType::Cbv => 16,
                    ResourceType::Srv | ResourceType::Uav if (4..=0x3fff).contains(&view.stride) && view.stride.is_multiple_of(4) => view.stride,
                    _ => return None,
                };
                if bytes.replace(stride).is_some_and(|old| old != stride) {
                    return None;
                }
            }
        }
    }
    bytes
}

fn buffer_extent(f: &Func, opts: &ShaderOptions, step: V, count: V) -> Option<u32> {
    let field = if f.op(step) == Op::UMax && f.is(f.args(step)[1], 1) { f.args(step)[0] } else { step };
    if f.op(field) != Op::UBits {
        return None;
    }
    let &[high, from, width] = f.args(field) else { return None };
    if !f.is(from, 16) || !f.is(width, 14) {
        return None;
    }
    element_bytes(f, opts, high, count)
}

pub(super) fn resources(f: &mut Func, opts: &ShaderOptions) -> bool {
    if !opts.target.nvk_ir || !opts.target.tunes(18) || opts.table_views.is_empty() || opts.pixel_offsets.is_some() {
        return false;
    }
    let mut swaps = HashMap::default();
    for k in 0..f.insts.len() {
        let inst = &f.insts[k];
        if inst.op != Op::IMul || inst.ty != Ty::U32 {
            continue;
        }
        let (a, b) = (inst.args[0], inst.args[1]);
        for (step, count) in [(a, b), (b, a)] {
            if let Some(bytes) = buffer_extent(f, opts, step, count) {
                let stride = f.word(bytes);
                swaps.insert(V(k as u32), f.u(Op::IMul, &[count, stride]));
                break;
            }
        }
    }
    if swaps.is_empty() {
        return false;
    }
    swap_values(f, &swaps);
    true
}

fn field(f: &Func, v: V) -> Option<(u8, u32, u32)> {
    if f.ty(v) != Ty::U32 {
        return None;
    }
    let args = f.args(v);
    let (source, mask, shift) = match f.op(v) {
        Op::Push(slot) | Op::Row(slot) => return Some((slot, u32::MAX, 0)),
        Op::And => (args[0], f.constant(args[1])?, 0),
        Op::Shr => {
            let shift = f.constant(args[1])? & 31;
            (args[0], u32::MAX << shift, shift)
        }
        Op::UBits => {
            let shift = f.constant(args[1])? & 31;
            let bits = f.constant(args[2])?;
            let mask = if bits >= 32 { u32::MAX } else { (1u32 << bits) - 1 };
            (args[0], mask << shift, shift)
        }
        _ => return None,
    };
    let (Op::Push(slot) | Op::Row(slot)) = f.op(source) else { return None };
    (mask != 0).then_some((slot, mask, shift))
}

fn controlled(f: &Func, opts: &ShaderOptions, condition: V, words: u32) -> Option<(usize, u32)> {
    let mut pending = smallvec::SmallVec::<[V; 8]>::from_slice(&[condition]);
    let mut selector = None;
    let mut mask = 0;
    let mut budget = 24u32;
    while let Some(v) = pending.pop() {
        budget = budget.checked_sub(1)?;
        let inst = &f.insts[v.0 as usize];
        if inst.home != NOWHERE || !inst.uniform {
            return None;
        }
        if let Some((slot, read, _)) = field(f, v) {
            let at = u32::from(slot).checked_sub(opts.user_sgpr_base)?;
            if at >= u32::from(opts.user_sgpr_count) || words & 1u32.checked_shl(at)? == 0 {
                return None;
            }
            if selector.replace(at).is_some_and(|old| old != at) {
                return None;
            }
            mask |= read;
            continue;
        }
        match inst.op {
            Op::Const(_) => {}
            Op::IAdd | Op::ISub | Op::IMul | Op::And | Op::Or | Op::Xor | Op::Not
            | Op::UBits | Op::Shr | Op::Shl | Op::Sar | Op::BAnd | Op::BOr | Op::BXor
            | Op::BNot | Op::Select | Op::UCmp(_) | Op::SCmp(_) | Op::Bits | Op::FCmp(..) => {
                pending.extend_from_slice(&inst.args);
            }
            _ => return None,
        }
    }
    Some((selector? as usize, mask))
}

pub struct MaterialField {
    pub word: u8,
    pub mask: u32,
    compared: Option<u32>,
}

#[derive(Clone, Copy, Debug, Hash)]
pub struct MaterialValue {
    word: u8,
    mask: u32,
    value: u32,
    different: bool,
}

impl MaterialField {
    pub fn classify(&self, raw: u32) -> Option<(u32, MaterialValue)> {
        let masked = raw & self.mask;
        let (class, value, different) = match self.compared {
            Some(value) => (u32::from(masked != value), value, masked != value),
            None if self.mask.count_ones() <= 2 || masked == 0 || masked == self.mask => (masked, masked, false),
            None => return None,
        };
        Some((class, MaterialValue { word: self.word, mask: self.mask, value, different }))
    }
}

fn comparison(f: &Func, v: V) -> Option<(u8, u32, u32, bool)> {
    let Op::UCmp(cmp @ (Cmp::Eq | Cmp::Ne)) = f.op(v) else { return None };
    let args = f.args(v);
    let (slot, mask, shift) = field(f, args[0])?;
    let value = f.constant(args[1])?;
    (value & !(mask >> shift) == 0).then_some((slot, mask, value << shift, cmp == Cmp::Ne))
}

pub(super) fn selector(f: &Func, opts: &ShaderOptions, words: u32) -> Option<MaterialField> {
    let mut scores = [0u32; 32];
    let mut masks = [0u32; 32];
    let mut tests = [None; 32];
    let order = Graph::of(f).order;
    let live = needed(f, &order);
    let mut count = |test: V, weight: u32| {
        if let Some((word, mask)) = controlled(f, opts, test, words) {
            scores[word] += weight;
            masks[word] |= mask;
            if tests[word].is_none() && let Some((_, read, value, _)) = comparison(f, test) {
                tests[word] = Some((read, value));
            }
        }
    };
    for &at in &order {
        if let End::If(test, ..) = f.blocks[at as usize].end {
            count(test, 8);
        }
    }
    for (k, inst) in f.insts.iter().enumerate() {
        if live[k] && inst.op == Op::Select {
            count(inst.args[0], 1);
        }
    }
    let (word, score) = scores.into_iter().enumerate().max_by_key(|&(word, score)| (score, masks[word].count_zeros()))?;
    if score < 3 {
        return None;
    }
    let mut mask = masks[word];
    let mut compared = None;
    if mask.count_ones() > 2 && let Some((read, value)) = tests[word] {
        mask = read;
        compared = Some(value);
    }
    Some(MaterialField { word: word as u8, mask, compared })
}

pub(super) fn material(f: &mut Func, opts: &ShaderOptions) -> bool {
    let Some(MaterialValue { word, mask, value, different }) = opts.material_word else { return false };
    if !opts.target.nvk_ir || !opts.target.tunes(20) || word >= opts.user_sgpr_count {
        return false;
    }
    let Ok(slot) = u8::try_from(opts.user_sgpr_base + u32::from(word)) else { return false };
    let mut swaps = HashMap::default();
    for k in 0..f.insts.len() {
        let v = V(k as u32);
        if different {
            if let Some((source, read, reference, result)) = comparison(f, v)
                && (source, read, reference) == (slot, mask, value)
            {
                swaps.insert(v, f.yes(result));
            }
        } else if let Some((source, read, shift)) = field(f, v) && source == slot && read & !mask == 0 {
            swaps.insert(v, f.word((value & read) >> shift));
        }
    }
    if swaps.is_empty() {
        return false;
    }
    swap_values(f, &swaps);
    true
}
