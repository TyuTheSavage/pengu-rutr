use crate::lane::maps::HashSet;

use smallvec::SmallVec;

use super::build::{EXEC, Piece, Set, VCC, pair, saves_exec};
use super::graph::{Graph, Loop};
use super::ir::*;
use super::meet::{after, ahead, region};
use crate::gfx10::blocks::{Cond, Terminator};
use crate::gfx10::effects::{sgprs, writes_scc};
use crate::gfx10::{Fields, Instruction, NULL, Operand};

const NEVER: Set = 1 << NULL;
const EVERY: Set = !NEVER;
const WAVE_SHARE: usize = 8;

type Turns = SmallVec<[Turn; 3]>;

#[derive(Clone, Copy)]
struct Turn {
    onto: Set,
    by: [Set; 2],
}

#[derive(Clone, Copy, Default)]
pub(super) struct Shore {
    pub parts: bool,
    pub near: Option<Set>,
    /// the innermost branch around the piece that only some lanes take
    pub way: Option<usize>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Leave {
    pub name: &'static str,
    pub taken: bool,
    pub parts: bool,
}

fn either(op: &str, a: Set, b: Set) -> [Set; 2] {
    match op {
        "and" => [a, b],
        "andn2" | "mov" => [a; 2],
        "andn1" => [b; 2],
        "or" | "xor" | "cselect" => [a | b; 2],
        _ => [NEVER; 2],
    }
}

fn turns(inst: &Instruction, wave64: bool) -> Turns {
    let name = inst.name().unwrap_or("");
    let mut out = Turns::new();
    if name.starts_with("v_cmpx_") {
        return out;
    }
    let fields = inst.fields(wave64);
    let exec = pair(EXEC, wave64);
    let onto = |op: &Operand| match *op {
        Operand::Scalar { code, .. } if code < 128 && code != NULL => pair(code, wave64),
        _ => 0,
    };
    let held = |op: &Operand| match *op {
        Operand::Scalar { code: NULL, .. } | Operand::Const(128) | Operand::Literal(0) => 0,
        Operand::Scalar { code, .. } if code < 128 => pair(code, wave64),
        _ => NEVER,
    };
    match &fields {
        Fields::Sop { dst: Some(dst), src, .. } => {
            let wave = if wave64 { "_b64" } else { "_b32" };
            if let Some((op, saves)) = saves_exec(name) {
                let next = either(op, held(&src[0]), exec);
                out.push(Turn { onto: exec, by: next });
                out.push(Turn { onto: onto(dst), by: if saves { [exec; 2] } else { next } });
            } else if let Some(op) = name.strip_prefix("s_").and_then(|n| n.strip_suffix(wave))
                && let (Some(a), Some(b)) = (src.first(), src.last())
            {
                out.push(Turn { onto: onto(dst), by: either(op, held(a), held(b)) });
            }
        }
        Fields::Valu(v) if name.starts_with("v_cmp_") || name.contains("_co_") => {
            let to = if name.starts_with("v_cmp_") { v.dst } else { v.carry };
            out.push(Turn { onto: to.map_or(pair(VCC, wave64), |op| onto(&op)), by: [exec; 2] });
        }
        _ => {}
    }
    let told = out.iter().fold(0, |all, turn| all | turn.onto);
    let lost = sgprs(&fields, name, wave64).write.0 & !told;
    if lost != 0 {
        out.push(Turn { onto: lost, by: [NEVER; 2] });
    }
    out
}

fn turned(near: Set, turns: &[Turn]) -> Set {
    let next = turns.iter().fold(near, |out, turn| {
        if turn.by.iter().any(|&by| near & by == by) { out | turn.onto } else { out & !turn.onto }
    });
    next & EVERY
}

pub(super) fn passed(near: Set, inst: &Instruction, wave64: bool) -> Set {
    turned(near, &turns(inst, wave64))
}

fn parting(piece: &Piece, wave64: bool) -> Option<At> {
    let Terminator::Branch { cond_op: Cond::Op(name), taken, not_taken } = &piece.term else { return None };
    let on = match *name {
        "s_cbranch_execz" => *not_taken,
        "s_cbranch_execnz" => *taken,
        "s_cbranch_scc0" | "s_cbranch_scc1" => {
            let last = piece.insts.iter().rev().find(|inst| inst.name().is_some_and(writes_scc))?;
            let written = sgprs(&last.fields(wave64), last.name()?, wave64).write.0;
            if written & pair(EXEC, wave64) == 0 {
                return None;
            }
            if name.ends_with('1') { *taken } else { *not_taken }
        }
        _ => return None,
    };
    (taken != not_taken).then_some(on as At)
}

fn writes_exec(inst: &Instruction, wave64: bool) -> bool {
    let name = inst.name().unwrap_or("");
    sgprs(&inst.fields(wave64), name, wave64).write.0 & pair(EXEC, wave64) != 0
}

fn empties(piece: &Piece, name: &str, taken: bool, wave64: bool) -> Option<bool> {
    let zero = match name {
        "s_cbranch_execz" => return taken.then_some(true),
        "s_cbranch_execnz" => return (!taken).then_some(true),
        "s_cbranch_scc0" => taken,
        "s_cbranch_scc1" => !taken,
        _ => return None,
    };
    let last = piece.insts.iter().rposition(|inst| writes_exec(inst, wave64))?;
    let told = piece.insts.iter().rposition(|inst| inst.name().is_some_and(writes_scc));
    if told == Some(last) {
        return zero.then_some(true);
    }
    let inst = &piece.insts[last];
    let fields = inst.fields(wave64);
    let Fields::Sop { src, .. } = &fields else { return None };
    let picks = inst.name().is_some_and(|n| n.starts_with("s_cselect_b")) && told.is_none_or(|k| k < last);
    (picks && matches!(src.get(usize::from(zero)), Some(Operand::Const(128)))).then_some(false)
}

fn ways(term: &Terminator) -> Option<SmallVec<[usize; 2]>> {
    match *term {
        Terminator::Jump(to) => Some([to].into_iter().collect()),
        Terminator::Branch { taken, not_taken, .. } => Some([taken, not_taken].into_iter().collect()),
        Terminator::End => Some(SmallVec::new()),
        _ => None,
    }
}

pub(super) fn leaves(list: &mut [Piece], together: &HashSet<usize>, wave64: bool) -> Vec<usize> {
    let roads: Vec<Option<SmallVec<[usize; 2]>>> = list.iter().map(|piece| ways(&piece.term)).collect();
    let mut quiet: Vec<bool> = list
        .iter()
        .zip(&roads)
        .map(|(piece, to)| to.is_some() && piece.walk.is_none() && !piece.insts.iter().any(|inst| writes_exec(inst, wave64)))
        .collect();
    let mut shown: Vec<bool> = list
        .iter()
        .map(|piece| piece.insts.iter().any(|inst| matches!(inst.fields(wave64), Fields::Exp { done: true, .. })))
        .collect();
    let mut again = true;
    while again {
        again = false;
        for b in (0..list.len()).rev() {
            let Some(to) = &roads[b] else { continue };
            let still = quiet[b] && to.iter().all(|&t| quiet[t]);
            let ends = shown[b] || !to.is_empty() && to.iter().all(|&t| shown[t]);
            again |= still != quiet[b] || ends != shown[b];
            (quiet[b], shown[b]) = (still, ends);
        }
    }
    let mut voted = vec![false; list.len()];
    for b in 0..list.len() {
        let Terminator::Branch { cond_op: Cond::Op(name), taken, not_taken } = list[b].term else { continue };
        if taken == not_taken || together.contains(&list[b].id) {
            continue;
        }
        for (side, to, stay) in [(true, taken, not_taken), (false, not_taken, taken)] {
            if quiet[to]
                && shown[to]
                && let Some(parts) = empties(&list[b], name, side, wave64)
            {
                list[b].term = Terminator::Jump(stay);
                list[b].leaves = Some(Leave { name, taken: side, parts });
                voted[b] = !parts;
                break;
            }
        }
    }
    if !voted.contains(&true) {
        return Vec::new();
    }
    let f = flow(list);
    let g = Graph::of(&f);
    let next = after(&f, &g);
    let holds = |top: At| region(&f, &next, top).into_iter().any(|b| voted[b as usize]);
    g.order.iter().filter(|&&b| parting(&list[b as usize], wave64).is_some() && holds(b)).map(|&b| list[b as usize].id).collect()
}

fn flow(list: &[Piece]) -> Func {
    let mut f = Func::default();
    for _ in list {
        f.block();
    }
    for (b, piece) in list.iter().enumerate() {
        let end = match piece.term {
            Terminator::Jump(to) => End::Jump(to as At),
            Terminator::Branch { taken, not_taken, .. } => End::If(V(b as u32), taken as At, not_taken as At),
            _ => End::Stop,
        };
        f.end(b as At, end);
    }
    f
}

pub(super) fn waves(list: &[Piece], wave64: bool) -> Vec<usize> {
    let f = flow(list);
    let g = Graph::of(&f);
    let loops = g.loops(&f);
    if loops.is_empty() {
        return Vec::new();
    }
    let next = after(&f, &g);
    let parts: Vec<bool> = list.iter().map(|piece| parting(piece, wave64).is_some()).collect();
    let leaves = |l: &Loop, b: At| successors(f.blocks[b as usize].end).iter().any(|&to| !l.has(to));
    let heads: Vec<At> = loops
        .iter()
        .filter(|l| !loops.iter().any(|around| around.header != l.header && around.has(l.header)))
        .filter(|l| !g.order.iter().any(|&b| l.has(b) && parts[b as usize] && leaves(l, b)))
        .map(|l| l.header)
        .collect();
    let holds = |inside: &HashSet<At>| heads.iter().any(|h| inside.contains(h));
    let tops: Vec<(At, HashSet<At>)> = g
        .order
        .iter()
        .copied()
        .filter(|&b| parts[b as usize] && !loops.iter().any(|l| l.has(b)))
        .map(|b| (b, region(&f, &next, b)))
        .filter(|(_, inside)| holds(inside))
        .collect();
    let size = |blocks: &HashSet<At>| -> usize { blocks.iter().map(|&b| list[b as usize].insts.len()).sum() };
    let mut out = Vec::new();
    let mut seen: HashSet<At> = HashSet::default();
    for (top, inside) in &tops {
        if seen.contains(top) {
            continue;
        }
        let nest: Vec<At> = tops.iter().map(|t| t.0).filter(|b| b == top || inside.contains(b)).collect();
        seen.extend(&nest);
        let mut trunk = inside.clone();
        for &b in inside.iter().filter(|&&b| parts[b as usize] && !nest.contains(&b)) {
            for own in region(&f, &next, b) {
                trunk.remove(&own);
            }
        }
        if WAVE_SHARE * size(&trunk) <= size(inside) {
            out.extend(nest.iter().map(|&b| list[b as usize].id));
        }
    }
    out
}

pub(super) fn shores(list: &[Piece], walks: &[Set], together: &HashSet<usize>, wave64: bool) -> Vec<Shore> {
    let mut all = vec![Shore::default(); list.len()];
    let on: Vec<Option<At>> = list
        .iter()
        .map(|piece| match (piece.leaves, &piece.term) {
            (Some(leave), &Terminator::Jump(to)) => leave.parts.then_some(to as At),
            _ => parting(piece, wave64).filter(|_| !together.contains(&piece.id)),
        })
        .collect();
    if on.iter().all(Option::is_none) {
        return all;
    }
    let f = flow(list);
    let g = Graph::of(&f);
    let next = after(&f, &g);
    let mut regions: Vec<(At, At, bool, Vec<At>)> = Vec::new();
    for &top in &g.order {
        let Some(on) = on[top as usize] else { continue };
        let gone = list[top as usize].leaves.is_some();
        let inside = if gone { ahead(&f, on) } else { region(&f, &next, top) };
        let mut inside: Vec<At> = inside.into_iter().collect();
        inside.sort_unstable_by_key(|&b| g.number[b as usize]);
        all[top as usize].parts = true;
        for &b in &inside {
            all[b as usize].near = Some(EVERY);
            all[b as usize].way = Some(list[top as usize].id);
        }
        regions.push((top, on, gone, inside));
    }
    let steps: Vec<Vec<Turns>> = list
        .iter()
        .enumerate()
        .map(|(b, piece)| {
            if all[b].near.is_none() {
                return Vec::new();
            }
            let walked: Turns = [Turn { onto: walks[b], by: [NEVER; 2] }].into_iter().collect();
            std::iter::once(walked).chain(piece.insts.iter().map(|inst| turns(inst, wave64))).collect()
        })
        .collect();
    let exec = pair(EXEC, wave64);
    let mut out = vec![EVERY; list.len()];
    let mut held = vec![false; list.len()];
    for (top, on, gone, inside) in regions {
        inside.iter().for_each(|&b| held[b as usize] = true);
        let entered = |b: At, out: &[Set]| {
            f.blocks[b as usize].preds.iter().filter(|&&p| g.reached(p)).fold(EVERY, |near, &p| {
                near & match p {
                    p if p != top && gone && !held[p as usize] => 0,
                    p if p != top => out[p as usize],
                    _ if b == on => exec,
                    _ => 0,
                }
            })
        };
        let mut again = true;
        while again {
            again = false;
            for &b in &inside {
                let near = steps[b as usize].iter().fold(entered(b, &out), |near, turns| turned(near, turns));
                again |= out[b as usize] != near;
                out[b as usize] = near;
            }
        }
        for &b in &inside {
            let near = entered(b, &out);
            let slot = &mut all[b as usize].near;
            *slot = slot.map(|all| all & near);
        }
        for b in inside {
            out[b as usize] = EVERY;
            held[b as usize] = false;
        }
    }
    all
}
