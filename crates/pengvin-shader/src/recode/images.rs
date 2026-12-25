use std::collections::{BTreeMap, HashSet};

use super::live::{Free, Set};
use super::scalars::{AND, BFE, LSHR, is_move, is_select, lane_masks};
use super::*;

const LEVELS: u32 = 0xff << 12;
const BASE_LEVEL: u32 = 12 | 4 << 16;
const LAST_LEVEL: u32 = 16 | 4 << 16;
const CARD_BASE_LEVEL: u32 = 25 | 4 << 16;
const CARD_LAST_LEVEL: u32 = 15 | 4 << 16;

type Word = (usize, u8);

#[derive(Clone, PartialEq)]
struct Origin {
    loads: Vec<usize>,
    word: u8,
    always: bool,
}

#[derive(Clone, PartialEq, Default)]
struct Held {
    scalars: BTreeMap<u16, Origin>,
    lanes: BTreeMap<(u16, u32), Origin>,
}

fn merge<K: Ord + Clone>(had: &mut BTreeMap<K, Origin>, other: &BTreeMap<K, Origin>) -> bool {
    let mut changed = false;
    for (place, own) in had.iter_mut() {
        if own.always && !other.get(place).is_some_and(|o| o.always && o.word == own.word) {
            own.always = false;
            changed = true;
        }
    }
    for (place, origin) in other {
        match had.get_mut(place) {
            Some(own) => {
                for load in &origin.loads {
                    if own.word == origin.word && !own.loads.contains(load) {
                        own.loads.push(*load);
                        changed = true;
                    }
                }
            }
            None => {
                had.insert(place.clone(), Origin { always: false, ..origin.clone() });
                changed = true;
            }
        }
    }
    changed
}

fn step(held: &mut Held, x: &Inst) {
    if x.format == Format::Smem {
        let old = held.scalars.values_mut().chain(held.lanes.values_mut()).filter(|o| o.loads.contains(&x.at));
        old.for_each(|origin| origin.always = false);
    }
    let from = |a: &Arg, q: usize| a.sgprs().nth(q).and_then(|r| held.scalars.get(&r)).cloned();
    let lane = |i: usize| x.args.get(i).and_then(Arg::constant);
    let mut found: Vec<(u16, Option<Origin>)> = vec![];
    for d in &x.defs {
        for (q, r) in d.sgprs().enumerate() {
            let origin = if x.format == Format::Smem {
                Some(Origin { loads: vec![x.at], word: q as u8, always: true })
            } else if is_move(x) {
                from(&x.args[0], q)
            } else if is_select(x) {
                from(&x.args[0], q).or(from(&x.args[1], q))
            } else if x.is(Format::Vop3, READ_LANE) {
                x.args[0].vgpr().zip(lane(1)).and_then(|place| held.lanes.get(&place)).cloned()
            } else {
                None
            };
            found.push((r, origin));
        }
    }
    let kept = if x.is(Format::Vop3, WRITE_LANE) { from(&x.args[0], 0) } else { None };
    for d in &x.defs {
        for r in d.vgprs() {
            if x.is(Format::Vop3, WRITE_LANE) {
                if let Some(at) = lane(1) {
                    held.lanes.remove(&(r, at));
                    held.lanes.extend(kept.clone().map(|origin| ((r, at), origin)));
                }
            } else {
                held.lanes.retain(|place, _| place.0 != r);
            }
        }
    }
    for (r, origin) in found {
        held.scalars.remove(&r);
        held.scalars.extend(origin.map(|origin| (r, origin)));
    }
}

fn level_field(x: &Inst) -> Option<u32> {
    let field = x.args.get(1)?.constant()?;
    (x.is(Format::Sop2, BFE) && matches!(field, BASE_LEVEL | LAST_LEVEL)).then_some(field)
}

fn unaffected(x: &Inst) -> bool {
    let literal = |i: usize| x.args.get(i).and_then(Arg::constant);
    let either = literal(0).or(literal(1));
    if x.is(Format::Sop2, BFE) {
        return literal(1).is_some_and(|f| {
            let (at, n) = (f & 31, f >> 16 & 127);
            let mask = if n >= 32 { u32::MAX } else { (1u32 << n) - 1 };
            mask << at & LEVELS == 0
        });
    }
    if x.is(Format::Sop2, AND) {
        return either.is_some_and(|mask| mask & LEVELS == 0);
    }
    if x.is(Format::Sop2, LSHR) {
        return literal(1).is_some_and(|n| n & 31 >= 20);
    }
    if x.format == Format::Sopc {
        return either == Some(0);
    }
    x.format == Format::Vop1 && x.named("v_mov_b32") || x.is(Format::Vop3, 0x361) || is_move(x) || is_select(x)
}

pub(crate) fn follow(program: &mut Program<'_>) -> Result<(), Refused> {
    if program.card != Card::Rdna4 {
        return Ok(());
    }
    let count = program.blocks.len();
    let mut entry: Vec<Option<Held>> = vec![None; count];
    entry[0] = Some(Held::default());
    let mut again = true;
    while again {
        again = false;
        for b in 0..count {
            let Some(mut held) = entry[b].clone() else { continue };
            for x in &program.blocks[b].insts {
                step(&mut held, x);
            }
            for next in program.blocks[b].next.clone() {
                match &mut entry[next] {
                    Some(had) => {
                        again |= merge(&mut had.scalars, &held.scalars);
                        again |= merge(&mut had.lanes, &held.lanes);
                    }
                    slot => {
                        *slot = Some(held.clone());
                        again = true;
                    }
                }
            }
        }
    }
    let constants: HashSet<usize> = program
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|x| x.format == Format::Smem && matches!(x.code, Code::Console(8..=12)))
        .map(|x| x.at)
        .collect();
    let mut textures: HashSet<usize> = HashSet::new();
    for b in 0..count {
        let Some(mut held) = entry[b].clone() else { continue };
        for x in &program.blocks[b].insts {
            if x.format == Format::Mimg {
                for (q, r) in x.args[0].sgprs().enumerate() {
                    if let Some(origin) = held.scalars.get(&r)
                        && usize::from(origin.word % 8) == q
                    {
                        let straight: Vec<_> = origin.loads.iter().filter(|load| !constants.contains(load)).collect();
                        textures.extend(if straight.is_empty() { origin.loads.iter().collect() } else { straight });
                    }
                }
            } else if level_field(x).is_some()
                && let Some(r) = x.args[0].sgpr()
                && let Some(origin) = held.scalars.get(&r)
                && origin.always
                && origin.word % 4 == 3
                && origin.loads.iter().all(|load| !constants.contains(load))
            {
                textures.extend(&origin.loads);
            }
            step(&mut held, x);
        }
    }
    if textures.is_empty() {
        return Ok(());
    }
    let lives = live::entries(&program.blocks, live::back);
    let mut converted = 0;
    for b in 0..count {
        let Some(mut held) = entry[b].clone() else { continue };
        let end = live::exits(&program.blocks, &lives, b);
        let insts = std::mem::take(&mut program.blocks[b].insts);
        let after = live::after(&insts, end, live::back);
        let mut out = Vec::with_capacity(insts.len());
        let mut gone: Vec<Gone> = vec![];
        for (i, mut x) in insts.into_iter().enumerate() {
            let levels = |r: u16| -> Option<Word> {
                let origin = held.scalars.get(&r)?;
                let load = origin.loads.iter().find(|load| textures.contains(load))?;
                (origin.word % 8 == 3).then_some((*load, origin.word))
            };
            let hit = x.args.iter().position(|a| a.sgprs().any(|r| levels(r).is_some()));
            let own = matches!(x.format, Format::Mimg | Format::Smem | Format::Mubuf | Format::Mtbuf);
            if let Some(q) = hit.filter(|_| !own && !unaffected(&x)) {
                let r = x.args[q].sgprs().find(|&r| levels(r).is_some()).expect("the word just found");
                let word = levels(r).expect("the word just found");
                let own = &held.scalars[&r];
                if !own.always || !own.loads.iter().all(|load| textures.contains(load)) {
                    let masks = x.format == Format::Sop2 && matches!(x.code, Code::Console(14..=29));
                    let masks = masks && !x.args.iter().any(|a| a.constant().is_some());
                    if x.format.scalar() && !masks && !lane_masks(&x) {
                        return refuse(x.at, "a word that is only sometimes a texture's");
                    }
                    step(&mut held, &x);
                    out.push(x);
                    continue;
                }
                let pairs = |o: &Origin| o.always && o.word + 2 == word.1 && o.loads == own.loads;
                let near = r.checked_sub(2).filter(|low| held.scalars.get(low).is_some_and(pairs));
                let apart = || held.scalars.iter().find(|(_, o)| own.loads.len() == 1 && pairs(o)).map(|(low, _)| *low);
                let needed = level_field(&x) != Some(LAST_LEVEL);
                let mut kept = || gone.iter().rposition(|g| pairs(&g.origin)).and_then(|at| keep_word(&mut gone, at, &mut out));
                let Some(low) = near.or_else(apart).or_else(|| if needed { kept() } else { Some(r) }) else {
                    return refuse(x.at, "a texture's mip range is read apart from its first words");
                };
                if let Some(field) = level_field(&x) {
                    let (from, field) = if field == BASE_LEVEL { (low, CARD_BASE_LEVEL) } else { (r, CARD_LAST_LEVEL) };
                    x.args[0] = s(from, 1);
                    x.args[1] = k(field);
                } else {
                    let mut busy = after[i + 1];
                    x.defs.iter().chain(&x.args).flat_map(Arg::sgprs).for_each(|r| busy.put(r));
                    let mut free = Free::new(&busy, &Set::default(), SGPRS);
                    title_word(&mut x, q, [r, low], &mut free, busy.has(SCC), &mut out)?;
                }
                converted += 1;
            }
            for r in x.defs.iter().flat_map(Arg::sgprs) {
                if let Some(origin) = held.scalars.get(&r)
                    && origin.always
                    && origin.word % 8 == 1
                {
                    gone.push(Gone { origin: origin.clone(), register: r, before: out.len(), live: after[i] });
                }
            }
            if x.format == Format::Smem {
                gone.retain(|g| !g.origin.loads.contains(&x.at));
            }
            step(&mut held, &x);
            out.push(x);
        }
        program.blocks[b].insts = out;
    }
    if converted > 0 {
        *program.notes.entry("texture mip ranges read by the program").or_default() += converted;
    }
    program.mark_taken();
    Ok(())
}

/// A texture's word that an instruction of this block writes over.
struct Gone {
    origin: Origin,
    register: u16,
    before: usize,
    live: Set,
}

/// Copies a word to a register that nothing uses from where it is written over to the end of `out`.
fn keep_word(gone: &mut [Gone], at: usize, out: &mut Vec<Inst>) -> Option<u16> {
    let (register, before) = (gone[at].register, gone[at].before);
    let mut busy = gone[at].live;
    out[before..].iter().flat_map(|x| x.defs.iter().chain(&x.args)).flat_map(Arg::sgprs).for_each(|r| busy.put(r));
    let to = Free::new(&busy, &Set::default(), SGPRS).one()?;
    let copy = mov(s(to, 1), s(register, 1)).at(out.get(before).map_or(0, |x| x.at));
    out.insert(before, copy);
    for other in gone.iter_mut().filter(|g| g.before >= before) {
        other.before += 1;
    }
    Some(to)
}

fn title_word(x: &mut Inst, q: usize, [r, low]: [u16; 2], free: &mut Free, scc: bool, out: &mut Vec<Inst>) -> Result<(), Refused> {
    let none = || Refused::At { at: x.at, what: "no scalar register is free".into() };
    let wide = x.args[q].dwords() == 2;
    let to = if wide { free.pair() } else { free.one() }.ok_or_else(none)?;
    let word = if wide { to + 1 } else { to };
    let part = free.one().ok_or_else(none)?;
    let kept = if scc { Some(free.one().ok_or_else(none)?) } else { None };
    let flag = s(SCC, 1);
    let two = |code: u16, d: u16, a: Arg, b: Arg| Inst::new(Format::Sop2, Code::Console(code), &[s(d, 1), flag], &[a, b]);
    let mut list = vec![];
    if let Some(kept) = kept {
        list.push(save_scc(kept));
    }
    list.push(two(BFE, part, s(r, 1), k(CARD_LAST_LEVEL)));
    list.push(Inst::new(Format::Sop2, Code::Console(scalars::PACK_LL), &[s(part, 1)], &[k(0), s(part, 1)]));
    list.push(two(AND, word, s(r, 1), k(!LEVELS)));
    list.push(two(scalars::OR, word, s(word, 1), s(part, 1)));
    list.push(two(BFE, part, s(low, 1), k(CARD_BASE_LEVEL)));
    list.push(two(scalars::LSHL, part, s(part, 1), k(12)));
    list.push(two(scalars::OR, word, s(word, 1), s(part, 1)));
    if wide {
        list.push(mov(s(to, 1), s(r - 1, 1)));
    }
    if let Some(kept) = kept {
        list.push(restore_scc(kept));
    }
    out.extend(list.into_iter().map(|z| z.at(x.at)));
    x.args[q] = s(to, x.args[q].dwords());
    Ok(())
}

pub(crate) fn save_scc(to: u16) -> Inst {
    Inst::new(Format::Sop2, Code::Console(scalars::SELECT), &[s(to, 1)], &[k(1), k(0), s(SCC, 1)])
}

pub(crate) fn restore_scc(from: u16) -> Inst {
    Inst::card(Format::Sopc, "s_cmp_lg_u32", &[s(SCC, 1)], &[s(from, 1), k(0)])
}
