use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::gfx10::{Fields, Instruction, Operand};

use super::instructions::{Context, translate};
use super::*;

const PREHEADER: u32 = 1 << 2;
const HEADER: u32 = 1 << 3;
const EXIT: u32 = 1 << 4;
const LATCH: u32 = 1 << 5;

fn highest_vector(list: &[Instruction], wave64: bool) -> u16 {
    let mut most = 0;
    let mut see = |op: &Operand| {
        if let Operand::Vector { reg, dwords } = *op {
            most = most.max(u16::from(reg) + u16::from(dwords));
        }
    };
    for i in list {
        match i.fields(wave64) {
            Fields::Valu(a) => a.dst.iter().chain(&a.src).for_each(&mut see),
            Fields::Ds { dst, addr, data, .. } => dst.iter().chain(&addr).chain(&data).for_each(&mut see),
            Fields::Buffer { data, addr, .. } => data.iter().chain([&addr]).for_each(&mut see),
            Fields::Image { data, addr, .. } => addr.iter().chain([&data]).for_each(&mut see),
            Fields::Exp { src, .. } => src.iter().flatten().for_each(&mut see),
            Fields::Vintrp { dst, src, .. } => [dst, src].iter().for_each(&mut see),
            Fields::Flat { dst, addr, data, .. } => dst.iter().chain(&addr).chain(&data).for_each(&mut see),
            _ => {}
        }
    }
    most
}

fn far_jumps(list: &[Instruction], len: usize) -> HashMap<usize, usize> {
    let mut found = HashMap::new();
    for (at, i) in list.iter().enumerate() {
        if i.name() != Some("s_setpc_b64") {
            continue;
        }
        let flow = gfx10::control(i, len, |before| list[..at].iter().rev().find(|p| p.offset < before));
        if let Ok(gfx10::Flow::Jump(target)) = flow {
            found.insert(i.offset, target);
        }
    }
    found
}

fn inline_calls(list: &[Instruction]) -> Result<Vec<&Instruction>, Refused> {
    let mut order: Vec<&Instruction> = list.iter().collect();
    let calls: Vec<_> = list.iter().filter(|i| i.name() == Some("s_call_b64")).collect();
    for call in &calls {
        let gfx10::Flow::Branch(target) = gfx10::control(call, usize::MAX, |_| None)? else {
            return refuse(call.offset, "a call without a target");
        };
        let link = call.words[0] >> 16 & 127;
        let returns = |i: &Instruction| i.name() == Some("s_setpc_b64") && i.words[0] & 255 == link;
        let from = order.iter().position(|i| i.offset == target);
        let Some((from, to)) = from.and_then(|from| Some((from, from + order[from..].iter().position(|i| returns(i))?))) else {
            return refuse(call.offset, "a call that does not return");
        };
        let place = order.iter().position(|i| i.offset == call.offset).expect("the call");
        if calls.len() != 1 || from <= place {
            return refuse(call.offset, "a function called from several places");
        }
        let body: Vec<_> = order.drain(from..=to).collect();
        order.splice(place..=place, body[..body.len() - 1].iter().copied());
    }
    Ok(order)
}

struct Pieces {
    starts: Vec<usize>,
    insts: Vec<Vec<Inst>>,
    jump: Vec<Option<usize>>,
    fall: Vec<bool>,
}

fn split(list: Vec<(usize, usize, Vec<Inst>)>, first: usize) -> Result<Pieces, Refused> {
    let mut leaders = BTreeSet::from([first]);
    for (_, next, insts) in &list {
        if let Some(target) = insts.last().and_then(|x| x.target) {
            leaders.extend([target, *next]);
        }
        if insts.last().is_some_and(Inst::ends) {
            leaders.insert(*next);
        }
    }
    let mut starts = vec![];
    let mut insts: Vec<Vec<Inst>> = vec![];
    let mut end = usize::MAX;
    for (at, next, list) in list {
        if leaders.contains(&at) || end != at {
            starts.push(at);
            insts.push(vec![]);
        }
        insts.last_mut().expect("a block is open").extend(list);
        end = next;
    }
    let place: HashMap<usize, usize> = starts.iter().enumerate().map(|(b, at)| (*at, b)).collect();
    let mut jump = vec![];
    let mut fall = vec![];
    for (b, block) in insts.iter().enumerate() {
        let last = block.last();
        let target = match last.and_then(|x| x.target) {
            Some(at) => Some(*place.get(&at).ok_or_else(|| Refused::At { at, what: "a jump outside the program".into() })?),
            None => None,
        };
        jump.push(target);
        let runs_on = !last.is_some_and(|x| x.ends() || x.jumps_always());
        if runs_on && b + 1 == insts.len() {
            return refuse(starts[b], "the program runs past its end");
        }
        fall.push(runs_on);
    }
    Ok(Pieces { starts, insts, jump, fall })
}

/// Puts a run the program jumps out to and straight back from where it runs, without the two jumps: at its address
/// the jump back would be taken for a loop.
fn straighten(pieces: &mut Pieces) {
    loop {
        let always = |b: usize| !pieces.fall[b] && pieces.jump[b].is_some();
        let detour = (0..pieces.starts.len()).find_map(|from| {
            let run = pieces.jump[from].filter(|&run| always(from) && run > from + 1)?;
            let back = always(run) && pieces.jump[run] == Some(from + 1);
            let entered = pieces.jump.iter().filter(|to| **to == Some(run)).count();
            (back && !pieces.fall[run - 1] && entered == 1).then_some((from, run))
        });
        let Some((from, run)) = detour else { return };
        pieces.starts.remove(run);
        pieces.jump.remove(run);
        pieces.fall.remove(run);
        let mut moved = pieces.insts.remove(run);
        moved.pop();
        pieces.insts[from].pop();
        pieces.insts[from].extend(moved);
        pieces.jump[from] = None;
        pieces.fall[from] = true;
        for to in pieces.jump.iter_mut().flatten().filter(|to| **to > run) {
            *to -= 1;
        }
    }
}

fn loops(jump: &[Option<usize>]) -> BTreeMap<usize, usize> {
    let mut found: BTreeMap<usize, usize> = BTreeMap::new();
    for (b, target) in jump.iter().enumerate() {
        if let &Some(head) = target
            && head <= b
        {
            let last = found.entry(head).or_insert(b);
            *last = (*last).max(b);
        }
    }
    loop {
        let list: Vec<_> = found.iter().map(|(a, b)| (*a, *b)).collect();
        let mut again = false;
        for &(outer, end) in &list {
            for &(inner, last) in &list {
                if outer < inner && inner <= end && end < last {
                    found.insert(outer, last);
                    again = true;
                }
            }
        }
        if !again {
            return found;
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Slot {
    Before(usize),
    Real(usize),
    After(usize),
}

pub(crate) fn arrange<'a>(
    card: Card,
    code: &'a [u8],
    options: &'a ShaderOptions,
    decoded: &[Instruction],
) -> Result<Program<'a>, Refused> {
    let first = decoded.first().ok_or(Refused::Stage("an empty program"))?.offset;
    let scratch = highest_vector(decoded, options.wave64);
    if options.wave64 && options.vgprs != 0 && scratch > options.vgprs {
        return Err(Refused::Stage("a vector register both halves of the wave share"));
    }
    let far = far_jumps(decoded, code.len());
    let mut cx = Context { card, options, scratch, used: 0, code_data: false };
    let mut list = Vec::with_capacity(decoded.len());
    for i in inline_calls(decoded)? {
        let mut insts = vec![];
        if let Some(&target) = far.get(&i.offset) {
            let mut x = Inst::card(Format::Sopp, "s_branch", &[], &[]).at(i.offset);
            x.target = Some(target);
            insts.push(x);
        } else {
            translate(&mut cx, i, &mut insts)?;
        }
        list.push((i.offset, i.offset + 4 * i.words.len(), insts));
    }
    let used = if cx.used == 0 { 0 } else { scratch + cx.used };
    let code_data = cx.code_data;
    let mut pieces = split(list, first)?;
    straighten(&mut pieces);
    let loops = loops(&pieces.jump);
    let count = pieces.starts.len();
    let depth = |b: usize| loops.iter().filter(|(head, last)| **head <= b && b <= **last).count() as u32;
    let mut order = vec![];
    for b in 0..count {
        if loops.contains_key(&b) {
            order.push(Slot::Before(b));
        }
        order.push(Slot::Real(b));
        let mut closed: Vec<usize> = loops.iter().filter(|(_, last)| **last == b).map(|(head, _)| *head).collect();
        closed.sort_unstable_by(|a, b| b.cmp(a));
        order.extend(closed.into_iter().map(Slot::After));
    }
    let place: HashMap<Slot, usize> = order.iter().enumerate().map(|(at, slot)| (*slot, at)).collect();
    let enter = |from: usize, to: usize| match loops.get(&to) {
        Some(&last) if !(to <= from && from <= last) => place[&Slot::Before(to)],
        _ => place[&Slot::Real(to)],
    };
    let mut blocks = vec![];
    for (at, slot) in order.iter().enumerate() {
        blocks.push(match *slot {
            Slot::Before(head) => Block { insts: vec![], next: vec![at + 1], kind: PREHEADER, depth: depth(head) - 1 },
            Slot::After(head) => {
                let next = if at + 1 < order.len() { vec![at + 1] } else { vec![] };
                Block { insts: vec![], next, kind: EXIT, depth: depth(head) - 1 }
            }
            Slot::Real(b) => {
                let mut insts = std::mem::take(&mut pieces.insts[b]);
                let mut next = vec![];
                if pieces.fall[b] {
                    next.push(at + 1);
                }
                if let Some(target) = pieces.jump[b] {
                    let to = enter(b, target);
                    insts.last_mut().expect("a jump").target = Some(to);
                    if !next.contains(&to) {
                        next.push(to);
                    }
                }
                Block { insts, next, kind: if loops.contains_key(&b) { HEADER | LATCH } else { 0 }, depth: depth(b) }
            }
        });
    }
    let mut program = Program {
        card,
        options,
        code,
        blocks,
        inputs: vec![],
        vgprs: scratch.max(used),
        scratch,
        taken: live::Set::default(),
        params: 0,
        interpolants: vec![],
        colors: 0,
        color_mask: 0,
        depth: 0,
        depth_control: 0,
        row: None,
        positions: 0,
        clip: 0,
        early: live::Set::default(),
        lds_bytes: options.lds_bytes,
        shares: 1,
        lanes_kept: 0,
        kept_away: 0,
        code_data,
        stores: true,
        notes: BTreeMap::new(),
    };
    program.mark_taken();
    Ok(program)
}
