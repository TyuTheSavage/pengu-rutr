use std::collections::{BTreeMap, HashMap};

use super::live::{self, Set};
use super::*;

pub(crate) const AWAY: u16 = 160;
pub(crate) const MOST_AWAY: u16 = 32;
const MOST: u16 = 256;
const SMALLEST_FILE: u32 = 1024;

fn away(r: u16) -> bool {
    (AWAY..AWAY + MOST_AWAY).contains(&r)
}

fn kin(blocks: &[Block]) -> Vec<usize> {
    let mut parent: Vec<usize> = (0..blocks.len()).collect();
    fn root(parent: &mut [usize], mut b: usize) -> usize {
        while parent[b] != b {
            parent[b] = parent[parent[b]];
            b = parent[b];
        }
        b
    }
    for block in blocks {
        for pair in block.next.windows(2) {
            let (a, b) = (root(&mut parent, pair[0]), root(&mut parent, pair[1]));
            parent[a] = b;
        }
    }
    (0..blocks.len()).map(|b| root(&mut parent, b)).collect()
}

fn furthest(insts: &[Inst], busy: &Set, held: &BTreeMap<u16, u16>) -> Option<u16> {
    let next = |r: u16| insts.iter().position(|x| x.writes(r)).unwrap_or(usize::MAX);
    (0..SGPRS).filter(|r| !busy.has(*r) && !held.values().any(|h| h == r)).max_by_key(|&r| next(r))
}

fn together(moves: Vec<(u16, u16)>, spare: Option<u16>, at: usize) -> Result<Vec<Inst>, Refused> {
    let mut left: Vec<_> = moves.into_iter().filter(|(to, from)| to != from).collect();
    let mut out = vec![];
    while !left.is_empty() {
        if let Some(i) = left.iter().position(|(to, _)| !left.iter().any(|(_, from)| from == to)) {
            let (to, from) = left.remove(i);
            out.push(mov(s(to, 1), s(from, 1)).at(at));
            continue;
        }
        let Some(spare) = spare else { return refuse(at, "no scalar register is free to swap kept values") };
        let from = left[0].1;
        out.push(mov(s(spare, 1), s(from, 1)).at(at));
        left.iter_mut().filter(|m| m.1 == from).for_each(|m| m.1 = spare);
    }
    Ok(out)
}

pub(crate) fn roam(program: &mut Program<'_>) -> Result<(), Refused> {
    if program.kept_away == 0 {
        return Ok(());
    }
    let count = program.blocks.len();
    let lives = live::entries(&program.blocks, live::back);
    let kin = kin(&program.blocks);
    let mut writes = [0usize; SGPRS as usize];
    for x in program.blocks.iter().flat_map(|b| &b.insts) {
        for r in x.defs.iter().flat_map(Arg::sgprs).filter(|r| *r < SGPRS) {
            writes[usize::from(r)] += 1;
        }
    }
    let mut busy = vec![Set::default(); count];
    for b in 0..count {
        let end = live::exits(&program.blocks, &lives, b);
        for &next in &program.blocks[b].next {
            busy[kin[next]].join(&end);
        }
        busy[kin[b]].join(&lives[b]);
    }
    let none = |at: usize| Refused::At { at, what: "no scalar register is free to keep a value in".into() };
    let mut homes: Vec<BTreeMap<u16, u16>> = vec![BTreeMap::new(); count];
    for class in 0..count {
        for j in (AWAY..AWAY + program.kept_away).filter(|j| busy[class].has(*j)) {
            let own = &homes[class];
            let free = (0..SGPRS).filter(|r| !busy[class].has(*r) && !own.values().any(|h| h == r));
            let r = free.min_by_key(|r| writes[usize::from(*r)]).ok_or_else(|| none(0))?;
            homes[class].insert(j, r);
        }
    }
    for b in 0..count {
        let insts = std::mem::take(&mut program.blocks[b].insts);
        let end = live::exits(&program.blocks, &lives, b);
        let after = live::after(&insts, end, live::back);
        let mut home: BTreeMap<u16, u16> =
            homes[kin[b]].iter().filter(|(j, _)| lives[b].has(**j)).map(|(j, r)| (*j, *r)).collect();
        let mut out = Vec::with_capacity(insts.len());
        for (i, x) in insts.iter().enumerate() {
            let mut x = x.clone();
            let mut around = after[i];
            around.join(&after[i + 1]);
            x.defs.iter().flat_map(Arg::sgprs).for_each(|r| around.put(r));
            for a in &mut x.args {
                if let Arg::Reg(r, 1) = *a
                    && away(r)
                {
                    *a = s(home[&r], 1);
                }
            }
            home.retain(|j, _| after[i + 1].has(*j));
            for (j, r) in home.clone() {
                if x.writes(r) {
                    let to = furthest(&insts[i..], &around, &home).ok_or_else(|| none(x.at))?;
                    out.push(mov(s(to, 1), s(r, 1)).at(x.at));
                    home.insert(j, to);
                }
            }
            for d in &mut x.defs {
                if let Arg::Reg(r, 1) = *d
                    && away(r)
                {
                    let to = furthest(&insts[i..], &around, &home).ok_or_else(|| none(x.at))?;
                    *d = s(to, 1);
                    home.insert(r, to);
                }
            }
            out.push(x);
        }
        if let Some(&next) = program.blocks[b].next.first() {
            let homes = &homes[kin[next]];
            let moves: Vec<_> = home.iter().map(|(j, from)| (homes[j], *from)).collect();
            let mut held = homes.clone();
            held.extend(home.iter().map(|(j, r)| (j + MOST_AWAY, *r)));
            let at = out.last().map_or(0, |x| x.at);
            let place = out.len() - usize::from(out.last().is_some_and(|x| x.target.is_some()));
            out.splice(place..place, together(moves, furthest(&[], &end, &held), at)?);
        }
        program.blocks[b].insts = out;
    }
    program.taken = Set::default();
    program.mark_taken();
    Ok(())
}

struct Span {
    block: usize,
    from: usize,
    to: usize,
}

fn spread(blocks: &[Block], own: &[Set], forward: bool, start: Set) -> Vec<Set> {
    let mut sets = vec![Set::default(); blocks.len()];
    if forward {
        sets[0] = start;
    }
    let mut again = true;
    while again {
        again = false;
        for b in 0..blocks.len() {
            for &next in &blocks[b].next {
                let (to, from) = if forward { (next, b) } else { (b, next) };
                let mut set = sets[to];
                set.join(&sets[from]);
                set.join(&own[from]);
                if set != sets[to] {
                    sets[to] = set;
                    again = true;
                }
            }
        }
    }
    sets
}

fn rewritten(insts: &[Inst], r: u16, span: &Span) -> bool {
    let has = |list: &[Arg]| list.iter().any(|a| a.vgprs().contains(&r));
    for (i, x) in insts.iter().enumerate().skip(span.from) {
        if has(&x.args) {
            return false;
        }
        if has(&x.defs) {
            return i >= span.to && live::whole(x);
        }
        if x.writes(EXEC) || x.writes(EXEC + 1) {
            return false;
        }
    }
    false
}

fn min_input_vgprs(program: &Program<'_>) -> u16 {
    match program.options.stage {
        ShaderStage::Compute => 3,
        ShaderStage::Vertex => 4,
        ShaderStage::Mesh => 9,
        ShaderStage::Pixel => {
            let enabled = program
                .inputs
                .iter()
                .find(|i| i.source == Source::PixelInputs)
                .map_or(program.options.ps_input_addr, |i| i.detail);
            let count = [2, 2, 2, 3, 2, 2, 2]
                .into_iter()
                .enumerate()
                .map(|(i, n)| if enabled >> i & 1 != 0 { n } else { 0 })
                .sum::<u16>()
                + (enabled >> 7 & 0x1ff).count_ones() as u16;
            count + 2
        }
        _ => 0,
    }
}

/// Closes empty holes in the scratch VGPR range (`program.scratch..program.vgprs`) left by
/// fixed scratch slot offsets (e.g. `use_scratch(28, 4)` when slots `0..27` are unused).
/// Because every register in a multi-register operand is marked used, order-preserving prefix-sum
/// compaction keeps all contiguous and overlapping multi-register operands contiguous.
fn compact_scratch(program: &mut Program<'_>) {
    let first = program.scratch;
    if program.vgprs <= first || first < min_input_vgprs(program) {
        return;
    }
    let extra = usize::from(program.vgprs - first);
    let mut used = vec![false; extra];
    let mut inspect = |a: &Arg| -> bool {
        let Arg::Reg(r, n) = *a else { return true };
        if r < V0 || n == 0 {
            return true;
        }
        let lo = r - V0;
        let hi = lo + u16::from(n);
        if hi <= first {
            return true;
        }
        if lo < first || hi > program.vgprs {
            return false;
        }
        used[usize::from(lo - first)..usize::from(hi - first)].fill(true);
        true
    };
    for block in &program.blocks {
        for x in &block.insts {
            for a in x.defs.iter().chain(&x.args) {
                if !inspect(a) {
                    return;
                }
            }
        }
    }
    for i in &program.inputs {
        if !inspect(&i.to) {
            return;
        }
    }
    let mut remap = vec![u16::MAX; extra];
    let mut next = first;
    for (idx, &is_used) in used.iter().enumerate() {
        if is_used {
            remap[idx] = next;
            next += 1;
        }
    }
    if next >= program.vgprs {
        return;
    }
    let rewrite = |a: &mut Arg| {
        if let Arg::Reg(r, n) = *a
            && r >= V0 + first
        {
            let idx = usize::from(r - V0 - first);
            *a = v(remap[idx], n);
        }
    };
    for block in &mut program.blocks {
        for x in &mut block.insts {
            x.defs.iter_mut().for_each(rewrite);
            x.args.iter_mut().for_each(rewrite);
        }
    }
    for i in &mut program.inputs {
        rewrite(&mut i.to);
    }
    program.vgprs = next;
    program.note("scratch vector registers compacted");
}

fn room(program: &Program<'_>) -> u16 {
    let options = program.options;
    if program.card != Card::Rdna3 || options.stage != ShaderStage::Compute {
        return MOST;
    }
    let lanes = options.workgroup_size.map(|n| n.max(1)).iter().product::<u32>() * program.shares;
    let one_unit = program.lds_bytes != 0 || program.has_barrier();
    let wave = if options.wave64 { 64 } else { 32 };
    let waves = lanes.div_ceil(wave).div_ceil(if one_unit { 2 } else { 4 });
    let [file, step] = [SMALLEST_FILE, SMALLEST_FILE / 64].map(|n| n * 32 / wave);
    (file / waves / step * step).min(MOST.into()) as u16
}

pub(crate) fn fit(program: &mut Program<'_>) -> Result<(), Refused> {
    compact_scratch(program);
    let room = room(program);
    if program.vgprs <= room {
        return Ok(());
    }
    let first = program.scratch;
    if first > room {
        return Err(Refused::Stage("a group larger than the card's registers"));
    }
    let extra = usize::from(program.vgprs - first);
    let mut group: Vec<usize> = (0..extra).collect();
    let real = |list: &[Arg]| {
        let mut set = Set::default();
        list.iter().flat_map(Arg::vgprs).filter(|r| *r < first).for_each(|r| set.put(r));
        set
    };
    let (mut defined, mut used) = (vec![], vec![]);
    for block in &program.blocks {
        let (mut defs, mut args) = (Set::default(), Set::default());
        for x in &block.insts {
            defs.join(&real(&x.defs));
            args.join(&real(&x.args));
            for a in x.defs.iter().chain(&x.args) {
                let regs: Vec<_> = a.vgprs().filter(|r| *r >= first).map(|r| usize::from(r - first)).collect();
                if let (Some(&low), Some(&high)) = (regs.first(), regs.last()) {
                    let into = group[low..=high].iter().copied().min().expect("a register");
                    let joined: Vec<_> = group[low..=high].to_vec();
                    group.iter_mut().filter(|g| joined.contains(g)).for_each(|g| *g = into);
                }
            }
        }
        defined.push(defs);
        used.push(args);
    }
    let given: Vec<Arg> = program.inputs.iter().map(|i| i.to).collect();
    let before = spread(&program.blocks, &defined, true, real(&given));
    let ahead = spread(&program.blocks, &used, false, Set::default());

    let of = |a: &Arg| a.vgprs().next().filter(|r| *r >= first).map(|r| group[usize::from(r - first)]);
    let mut seen: BTreeMap<usize, BTreeMap<usize, (usize, usize, bool)>> = BTreeMap::new();
    for (b, block) in program.blocks.iter().enumerate() {
        for (i, x) in block.insts.iter().enumerate() {
            for (g, is_def) in x.args.iter().filter_map(of).map(|g| (g, false)).chain(x.defs.iter().filter_map(of).map(|g| (g, true))) {
                seen.entry(g).or_default().entry(b).or_insert((i, i, is_def)).1 = i;
            }
        }
    }
    let passed: Vec<usize> = given.iter().filter_map(of).collect();
    for &g in &passed {
        seen.entry(g).or_default();
    }
    let mut placed: Vec<(Span, u16, u16)> = vec![];
    let mut place: HashMap<(usize, usize), u16> = HashMap::new();
    let mut order: Vec<_> = seen.into_iter().collect();
    order.sort_by_key(|(g, spans)| !(passed.contains(g) || spans.values().any(|s| !s.2)));
    for (g, spans) in order {
        let width = group.iter().filter(|x| **x == g).count() as u16;
        let crosses = passed.contains(&g) || spans.values().any(|s| !s.2);
        let list: Vec<Vec<Span>> = if crosses {
            let mut own = vec![Set::default(); program.blocks.len()];
            spans.keys().for_each(|b| own[*b].put(0));
            let ahead = spread(&program.blocks, &own, false, Set::default());
            let spans = (0..program.blocks.len())
                .filter_map(|b| {
                    let last = spans.get(&b).map(|s| s.1);
                    let to = if ahead[b].has(0) { program.blocks[b].insts.len() } else { last? };
                    Some(Span { block: b, from: 0, to })
                })
                .collect();
            vec![spans]
        } else {
            spans.iter().map(|(&b, s)| vec![Span { block: b, from: s.0, to: s.1 }]).collect()
        };
        for spans in list {
            let clear = |r: u16, span: &Span| {
                let insts = &program.blocks[span.block].insts;
                let hits = |list: &[Arg]| list.iter().any(|a| a.vgprs().contains(&r));
                if insts[span.from..span.to.min(insts.len())].iter().any(|x| hits(&x.defs)) {
                    return false;
                }
                let from = if before[span.block].has(r) { Some(0) } else { insts.iter().position(|x| hits(&x.defs)) };
                let to = if ahead[span.block].has(r) { Some(insts.len()) } else { insts.iter().rposition(|x| hits(&x.args)) };
                let (Some(from), Some(to)) = (from, to) else { return true };
                from.max(span.from) > to.min(span.to) || !crosses && rewritten(insts, r, span)
            };
            let open = |r: u16, span: &Span| {
                !placed.iter().any(|(own, at, n)| own.block == span.block && own.from <= span.to && span.from <= own.to && (*at..at + n).contains(&r))
            };
            let at = (0..=room - width)
                .rev()
                .find(|base| (*base..base + width).all(|r| spans.iter().all(|span| (r >= first || clear(r, span)) && open(r, span))));
            let Some(at) = at else { return Err(Refused::Stage("no vector register is free")) };
            for span in spans {
                place.insert((g, span.block), at);
                placed.push((span, at, width));
            }
        }
    }
    let moved = |a: &mut Arg, b: usize| {
        let Some(g) = of(a) else { return };
        let Arg::Reg(r, n) = *a else { return };
        *a = v(place[&(g, b)] + (r - V0 - first) - g as u16, n);
    };
    for (b, block) in program.blocks.iter_mut().enumerate() {
        for x in &mut block.insts {
            x.defs.iter_mut().for_each(|a| moved(a, b));
            x.args.iter_mut().for_each(|a| moved(a, b));
        }
    }
    for i in &mut program.inputs {
        if of(&i.to).is_some() && !place.contains_key(&(of(&i.to).expect("a group"), 0)) {
            return Err(Refused::Stage("an input nothing reads"));
        }
        moved(&mut i.to, 0);
    }
    program.vgprs = room;
    program.note("vector registers shared with the title's");
    Ok(())
}
