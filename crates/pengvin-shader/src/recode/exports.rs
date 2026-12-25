use super::live::{Free, Set};
use super::*;

pub(crate) const DONE: u32 = 1 << 12;
pub(crate) const ROW: u32 = 1 << 15;
pub(crate) const PACKED: u32 = 1 << 16;
const COMPRESSED: u32 = 1 << 14;

const NOTHING: u32 = 9;
const POSITION: std::ops::RangeInclusive<u32> = 12..=15;
const DEPTH: u32 = 8;
const KILL_ENABLE: u32 = 1 << 6;
const PRIMITIVE: u32 = 20;
const PARAMETER: std::ops::RangeInclusive<u32> = 32..=63;

const LSHL_OR: u16 = 0x36f;

fn target(x: &Inst) -> u32 {
    x.extra.0[0] >> 4 & 0x3f
}

fn is_export(x: &Inst) -> bool {
    x.format == Format::Export
}

pub(crate) fn lower(program: &mut Program<'_>) -> Result<(), Refused> {
    match program.options.stage {
        ShaderStage::Pixel => pixel(program),
        ShaderStage::Mesh | ShaderStage::Vertex => geometry(program),
        _ => match program.blocks.iter().flat_map(|b| &b.insts).find(|x| is_export(x)) {
            Some(x) => refuse(x.at, "an export from a compute program"),
            None => Ok(()),
        },
    }
}

const COLORS: std::ops::RangeInclusive<u32> = 0..=7;

fn compact_colors(program: &mut Program<'_>) {
    let formats = program.colors;
    let has = |target: u32| formats >> (4 * target) & 15 != 0;
    let place = |target: u32| (0..target).filter(|&t| has(t)).count() as u32;
    if program.blends_pair() {
        return;
    }
    for block in &mut program.blocks {
        block.insts.retain_mut(|x| {
            if !is_export(x) || !COLORS.contains(&target(x)) {
                return true;
            }
            let to = target(x);
            let flags = x.extra.0[0] & !(0x3f << 4);
            if has(to) {
                x.extra.0[0] = flags | place(to) << 4;
                return true;
            }
            x.extra.0[0] = flags & !(15 | COMPRESSED) | NOTHING << 4;
            x.args.fill(Arg::None);
            flags & DONE != 0
        });
    }
}

fn color_format(x: &Inst, kind: u8) -> u32 {
    const HALVES: u32 = 4;
    const UNSIGNED: u32 = 7;
    const SIGNED: u32 = 8;
    const WORDS: u32 = 9;
    match (x.extra.0[0] & COMPRESSED != 0, kind) {
        (false, _) => WORDS,
        (true, 1) => UNSIGNED,
        (true, 2) => SIGNED,
        (true, _) => HALVES,
    }
}

fn declare_colors(program: &mut Program<'_>) -> Result<(), Refused> {
    const DEPTH_VALUES: u32 = 1 | 1 << 1 | 1 << 8;
    let o = program.options;
    let declared = o.ps_col_format | o.ps_shader_mask | o.ps_z_format != 0;
    let (mut colors, mut mask, mut depth) = (0, 0, None);
    for x in program.blocks.iter().flat_map(|b| &b.insts).filter(|x| is_export(x) && x.extra.0[0] & 15 != 0) {
        match target(x) {
            to if COLORS.contains(&to) && !declared => {
                let slot = if o.ps_dual_source && to < 2 { 0 } else { to as usize };
                let format = color_format(x, o.ps_output_kinds[slot]);
                let had = colors >> (4 * to) & 15;
                if had != 0 && had != format {
                    return refuse(x.at, "a color exported in two formats");
                }
                colors |= format << (4 * to);
                mask |= 15 << (4 * to);
            }
            DEPTH if o.ps_z_format == 0 && x.extra.0[0] & COMPRESSED != 0 => return refuse(x.at, "a packed depth of an unknown format"),
            DEPTH => *depth.get_or_insert(0) |= x.extra.0[0] & 15,
            _ => {}
        }
    }
    (program.colors, program.color_mask) = if declared { (o.ps_col_format, o.ps_shader_mask) } else { (colors, mask) };
    let known = o.ps_z_format != 0 || declared && o.db_shader_control & DEPTH_VALUES == 0;
    program.depth = match depth {
        None => 0,
        Some(_) if known => o.ps_z_format,
        Some(1) => 1,
        Some(2 | 3) => 2,
        Some(_) => 9,
    };
    program.depth_control = match depth {
        None => o.db_shader_control & !DEPTH_VALUES,
        Some(_) if known => o.db_shader_control,
        Some(values) => o.db_shader_control & !DEPTH_VALUES | values & 3 | (values & 4) << 6,
    };
    // An unrecorded register reads zero. The card then writes depth for discarded pixels, so declare a kill for any
    // program that changes EXEC: one that never does cannot discard.
    let narrows = |x: &Inst| x.defs.iter().any(|d| d.sgpr() == Some(EXEC));
    let narrowed = || program.blocks.iter().flat_map(|b| &b.insts).any(narrows);
    if o.db_shader_control == 0 && program.row.map_or_else(narrowed, |row| row.narrows) {
        program.depth_control |= KILL_ENABLE;
    }
    Ok(())
}

fn pixel(program: &mut Program<'_>) -> Result<(), Refused> {
    declare_colors(program)?;
    compact_colors(program);
    if program.card == Card::Rdna2 {
        return Ok(());
    }
    let dual = program.blends_pair();
    let lives = live::entries(&program.blocks, live::back);
    for b in 0..program.blocks.len() {
        let mut insts = std::mem::take(&mut program.blocks[b].insts);
        for x in insts.iter_mut().filter(|x| is_export(x)) {
            let flags = x.extra.0[0];
            let compressed = flags & COMPRESSED != 0;
            let enabled = flags & 15;
            let enabled = if compressed { u32::from(enabled & 3 != 0) | u32::from(enabled & 12 != 0) << 1 } else { enabled };
            let (to, enabled) = match target(x) {
                NOTHING => (0, 0),
                to @ 0..=8 => (to, enabled),
                _ => return refuse(x.at, "an export target pixels do not have"),
            };
            x.extra.0[0] = enabled | to << 4 | flags & DONE;
        }
        if dual {
            let first = insts.iter().position(|x| is_export(x) && target(x) == 0 && x.extra.0[0] & 15 != 0);
            let second = insts.iter().position(|x| is_export(x) && target(x) == 1);
            if let (Some(first), Some(second)) = (first, second) {
                let Some(first) = bring_together(&mut insts, first, second) else {
                    return refuse(insts[second].at, "two colors that blend together are exported apart");
                };
                let end = live::exits(&program.blocks, &lives, b);
                let after = live::after(&insts, end, live::back)[second + 1];
                if after.has(SCC) || after.has(VCC) || after.has(VCC + 1) {
                    return refuse(insts[second].at, "the lane masks are in use at the last color");
                }
                let two = blend_pair(program, &insts[first], &insts[second], after)?;
                insts.splice(first..=second, two);
            }
        }
        program.blocks[b].insts = insts;
    }
    Ok(())
}

/// Moves the first of two exports down to the second, where nothing between them changes what it sends.
fn bring_together(insts: &mut Vec<Inst>, first: usize, second: usize) -> Option<usize> {
    if first > second {
        return None;
    }
    let sent = insts[first].args.clone();
    let writes = |x: &Inst, a: &Arg| x.defs.iter().flat_map(Arg::vgprs).any(|r| a.vgprs().contains(&r));
    let stays = |x: &Inst| {
        let lanes = x.writes(EXEC) || x.writes(EXEC + 1);
        !lanes && !is_export(x) && !sent.iter().any(|a| writes(x, a))
    };
    if !insts[first + 1..second].iter().all(stays) {
        return None;
    }
    insts[first..second].rotate_left(1);
    Some(second - 1)
}

fn blend_pair(program: &mut Program<'_>, a: &Inst, b: &Inst, after: Set) -> Result<Vec<Inst>, Refused> {
    let none = || Refused::At { at: a.at, what: "no scalar register is free".into() };
    let lanes = program.lanes();
    let mut free = Free::new(&after, &program.taken_by_inputs(), SGPRS);
    let mut mask = || free.mask(lanes).ok_or_else(none);
    let [one, two] = [mask()?, mask()?];
    let enabled = a.extra.0[0] & 15 | b.extra.0[0] & 15;
    let count = enabled.count_ones() as u8;
    let to = program.use_scratch(28, 8);
    let mut args: Vec<Arg> = a.args[..4].iter().chain(&b.args[..4]).copied().collect();
    let defs = [v(to, count), v(to + 4, count), one, two, s(VCC, lanes), s(SCC, 1)];
    let mut out = vec![];
    let missing = |i: usize, arg: &Arg| enabled >> (i % 4) & 1 != 0 && arg.vgpr().is_none();
    if args.iter().enumerate().any(|(i, arg)| missing(i, arg)) {
        let zero = v(program.use_scratch(27, 1), 1);
        out.push(mov(zero, k(0)).at(a.at));
        for (i, arg) in args.iter_mut().enumerate() {
            if missing(i, arg) {
                *arg = zero;
            }
        }
    }
    out.push(Inst::card(Format::DualExport, "p_dual_src_export_gfx11", &defs, &args).with([enabled, 0, 0]).at(a.at));
    Ok(out)
}

struct Ring {
    words: Kept,
    offset: Kept,
    first_lane: Kept,
}

#[derive(Default)]
struct Fetched {
    words: Option<u16>,
    offset: Option<u16>,
    first_lane: Option<u16>,
    wave: Option<u16>,
}

fn fetch(kept: Kept, count: u8, have: &mut Option<u16>, free: &mut Free, at: usize, out: &mut Vec<Inst>) -> Result<u16, Refused> {
    if let Kept::Scalar(r) = kept {
        return Ok(r);
    }
    if let Some(r) = *have {
        return Ok(r);
    }
    let none = || Refused::At { at, what: "no scalar register is free".into() };
    let r = if count == 4 { free.four() } else { free.one() }.ok_or_else(none)?;
    out.extend(kept.get(r, count).into_iter().map(|x| x.at(at)));
    *have = Some(r);
    Ok(r)
}

fn declare_positions(program: &mut Program<'_>) {
    const FOUR_WORDS: u32 = 4;
    const DISTANCES: u32 = 1 << 22;
    let mut written = [None; 4];
    for x in program.blocks.iter().flat_map(|b| &b.insts).filter(|x| is_export(x) && POSITION.contains(&target(x))) {
        *written[(target(x) - POSITION.start()) as usize].get_or_insert(0) |= x.extra.0[0] & 15;
    }
    let (declared, mut clip) = (program.options.vs_pos_format, program.options.vs_clip_cntl);
    let format = |i: usize| match (written[i], declared >> (4 * i) & 15) {
        (None, _) => 0,
        (Some(_), 0) => FOUR_WORDS,
        (Some(_), own) => own,
    };
    program.positions = (0..4).map(|i| format(i) << (4 * i)).sum();
    // Not for a mesh on RDNA 2: it records its clip control, and the translator drops the distances of one without a
    // position format.
    let recorded = program.card == Card::Rdna2 && program.options.stage == ShaderStage::Mesh;
    if !recorded && declared == 0 && clip == 0 {
        for (i, lanes) in written[1..3].iter().enumerate() {
            clip |= lanes.map_or(0, |lanes| lanes << (4 * i) | DISTANCES << i);
        }
    }
    program.clip = clip;
}

fn geometry(program: &mut Program<'_>) -> Result<(), Refused> {
    let mesh = program.options.stage == ShaderStage::Mesh;
    let exports = || program.blocks.iter().flat_map(|b| &b.insts).filter(|x| is_export(x));
    let params = exports().map(target).filter(|t| PARAMETER.contains(t)).map(|t| t - 31).max().unwrap_or(0);
    if let Some(x) = exports().find(|x| {
        let to = target(x);
        !(POSITION.contains(&to) || PARAMETER.contains(&to) || to == PRIMITIVE)
    }) {
        return refuse(x.at, "an export target geometry does not have");
    }
    if exports().any(|x| x.extra.0[0] & COMPRESSED != 0) && program.card != Card::Rdna2 {
        return Err(Refused::Stage("packed geometry exports"));
    }
    program.params = params;
    declare_positions(program);
    if mesh && program.clip == 0 {
        let has_pos3 = program.blocks.iter().flat_map(|b| &b.insts).any(|x| is_export(x) && target(x) == 15);
        let mut dropped = false;
        let mut dropped_done = false;
        for block in &mut program.blocks {
            block.insts.retain(|x| {
                if is_export(x) && matches!(target(x), 13 | 14) {
                    dropped_done |= x.extra.0[0] & DONE != 0;
                    dropped = true;
                    return false;
                }
                true
            });
        }
        if dropped {
            program.positions &= !0x0ff0;
            if dropped_done && !has_pos3 {
                for block in &mut program.blocks {
                    if let Some(pos0) = block.insts.iter_mut().rev().find(|x| is_export(x) && target(x) == 12) {
                        pos0.extra.0[0] |= DONE;
                    }
                }
            }
        }
    }
    if program.card == Card::Rdna2 {
        return Ok(());
    }
    let own = match program.inputs.iter().find(|i| i.source == Source::WaveId) {
        Some(i) => i.to.sgpr().expect("a scalar register"),
        None => {
            let r = program.early(1)?;
            program.inputs.push(Input { source: Source::WaveId, detail: 0, to: s(r, 1) });
            r
        }
    };
    let mut first = vec![];
    let wave = if mesh { Some(program.keep(1)?) } else { None };
    first.extend(wave.iter().flat_map(|kept| kept.put(own, 1)));
    let ring = if params > 0 {
        let ring = Ring { words: program.keep(4)?, offset: program.keep(1)?, first_lane: program.keep(1)? };
        let mut place = |kept: Kept, count: u16| match kept {
            Kept::Scalar(r) => Ok(r),
            _ => program.early(count),
        };
        let (words, offset, lane) = (place(ring.words, 4)?, place(ring.offset, 1)?, place(ring.first_lane, 1)?);
        program.inputs.push(Input { source: Source::AttributeRing, detail: params, to: s(words, 4) });
        program.inputs.push(Input { source: Source::AttributeOffset, detail: 0, to: s(offset, 1) });
        let shift = if program.wave64() { 6 } else { 5 };
        let args = [s(own, 1), k(shift)];
        first.push(Inst::new(Format::Sop2, Code::Console(scalars::LSHL), &[s(lane, 1), s(SCC, 1)], &args));
        first.extend(ring.words.put(words, 4));
        first.extend(ring.offset.put(offset, 1));
        first.extend(ring.first_lane.put(lane, 1));
        Some(ring)
    } else {
        None
    };
    program.blocks[0].insts.splice(0..0, first);
    let waits = program.card == Card::Rdna3 && params > 0;
    let stores: Vec<bool> = program
        .blocks
        .iter()
        .map(|b| b.insts.iter().any(|x| is_export(x) && PARAMETER.contains(&target(x))))
        .collect();
    if waits {
        let mut reached = stores.clone();
        let mut again = true;
        while again {
            again = false;
            for b in (0..program.blocks.len()).rev() {
                if !reached[b] && program.blocks[b].next.iter().any(|&n| reached[n]) {
                    reached[b] = true;
                    again = true;
                }
            }
        }
        for (b, block) in program.blocks.iter().enumerate() {
            let later = block.next.iter().any(|&n| reached[n]);
            if let Some(x) = block.insts.iter().find(|x| is_export(x) && !PARAMETER.contains(&target(x)))
                && (later || stores[b] && target(x) == PRIMITIVE)
            {
                return refuse(x.at, "a primitive leaves before its attributes");
            }
        }
    }
    let wide = program.wave64();
    let lives = live::entries(&program.blocks, live::back);
    let kept = program.taken_by_inputs();
    let mut held = Set::default();
    let ring_values = ring.iter().flat_map(|ring| [(ring.words, 4), (ring.offset, 1), (ring.first_lane, 1)]);
    for (value, count) in ring_values.chain(wave.map(|wave| (wave, 1))) {
        if let Kept::Scalar(r) = value {
            (r..r + count).for_each(|r| held.put(r));
        }
    }
    for b in 0..program.blocks.len() {
        let mut insts = std::mem::take(&mut program.blocks[b].insts);
        if !insts.iter().any(is_export) {
            program.blocks[b].insts = insts;
            continue;
        }
        if waits {
            attributes_first(&mut insts)?;
        }
        if program.card == Card::Rdna4 && mesh {
            narrow_indices(&mut insts, program);
        }
        let from = insts.iter().position(is_export).expect("an export");
        let mut busy = live::exits(&program.blocks, &lives, b);
        busy.join(&held);
        for x in &insts[from..] {
            x.defs.iter().chain(&x.args).flat_map(Arg::sgprs).for_each(|r| busy.put(r));
        }
        let mut free = Free::new(&busy, &if b == 0 { kept } else { Set::default() }, SGPRS);
        let mut have = Fetched::default();
        let mut row_set = false;
        let mut lane: Option<u16> = None;
        let mut waited = false;
        let mut out = Vec::with_capacity(insts.len() + 8);
        for mut x in insts {
            if x.writes(M0) {
                row_set = false;
            }
            if !is_export(&x) {
                out.push(x);
                continue;
            }
            let at = x.at;
            let to = target(&x);
            if let Some(ring) = ring.as_ref().filter(|_| PARAMETER.contains(&to)) {
                let index = match lane {
                    Some(r) => r,
                    None => {
                        let r = program.use_scratch(25, 1);
                        let name = "v_mbcnt_lo_u32_b32";
                        let base = fetch(ring.first_lane, 1, &mut have.first_lane, &mut free, at, &mut out)?;
                        out.push(Inst::vop3(name, &[v(r, 1)], &[k(u32::MAX), s(base, 1)]).at(at));
                        if wide {
                            out.push(Inst::vop3("v_mbcnt_hi_u32_b32_e64", &[v(r, 1)], &[k(u32::MAX), v(r, 1)]).at(at));
                        }
                        lane = Some(r);
                        r
                    }
                };
                let words = fetch(ring.words, 4, &mut have.words, &mut free, at, &mut out)?;
                let offset = fetch(ring.offset, 1, &mut have.offset, &mut free, at, &mut out)?;
                store(program, &x, to - 32, [words, offset], index, &mut out);
                continue;
            }
            if waits && !waited {
                out.push(Inst::card(Format::Barrier, "attributes", &[], &[]).at(at));
                waited = true;
            }
            if let Some(wave) = wave {
                if !row_set {
                    let wave = fetch(wave, 1, &mut have.wave, &mut free, at, &mut out)?;
                    out.push(mov(s(M0, 1), s(wave, 1)).at(at));
                    row_set = true;
                }
                x.args.push(s(M0, 1));
                x.extra.0[0] |= ROW;
            }
            x.extra.0[0] &= !(1 << 13 | PACKED);
            out.push(x);
        }
        program.blocks[b].insts = out;
    }
    Ok(())
}

fn store(program: &mut Program<'_>, x: &Inst, param: u32, [words, offset]: [u16; 2], index: u16, out: &mut Vec<Inst>) {
    let row = program.options.row_param.is_some_and(|row| u32::from(row) == param);
    let reads = program.options.pixel_reads.0.filter(|_| !row);
    let read = reads.map_or(15, |reads| (0..4).fold(0, |all, c| all | ((reads[c] >> param & 1) as u32) << c));
    let enabled = x.extra.0[0] & 15 & read;
    let count = 32 - enabled.leading_zeros();
    if count == 0 {
        return;
    }
    let regs: Vec<Option<u16>> =
        (0..count as usize).map(|c| (enabled >> c & 1 != 0).then(|| x.args[c].vgpr()).flatten()).collect();
    let first = regs.iter().enumerate().find_map(|(c, r)| r.map(|r| r as i32 - c as i32)).unwrap_or(-1);
    let together = first >= 0 && regs.iter().enumerate().all(|(c, r)| r.is_none_or(|r| i32::from(r) == first + c as i32));
    let data = if together {
        first as u16
    } else {
        let to = program.use_scratch(28 + 4 * (param as u16 & 1), 4);
        for (c, r) in regs.iter().enumerate() {
            if let Some(r) = *r {
                out.push(mov(v(to + c as u16, 1), v(r, 1)).at(x.at));
            }
        }
        to
    };
    let name = ["buffer_store_dword", "buffer_store_dwordx2", "buffer_store_dwordx3", "buffer_store_dwordx4"][count as usize - 1];
    let args = [s(words, 4), v(index, 1), s(offset, 1), v(data, count as u8)];
    out.push(Inst::card(Format::Mubuf, name, &[], &args).with([16 * param, STORE | IDXEN | RING, 0]).at(x.at));
}

fn attributes_first(insts: &mut Vec<Inst>) -> Result<(), Refused> {
    let Some(first) = insts.iter().position(|x| is_export(x) && !PARAMETER.contains(&target(x))) else { return Ok(()) };
    let Some(last) = insts.iter().rposition(|x| is_export(x) && PARAMETER.contains(&target(x))) else { return Ok(()) };
    if last < first {
        return Ok(());
    }
    if let Some(x) = insts[first..=last].iter().find(|x| !is_export(x)) {
        return refuse(x.at, "work between a vertex's position and its attributes");
    }
    insts[first..=last].sort_by_key(|x| !PARAMETER.contains(&target(x)));
    Ok(())
}

fn narrow_indices(insts: &mut Vec<Inst>, program: &mut Program<'_>) {
    let mut at = 0;
    while at < insts.len() {
        let x = &insts[at];
        if !is_export(x) || target(x) != PRIMITIVE || x.extra.0[0] & PACKED != 0 {
            at += 1;
            continue;
        }
        let Some(r) = x.args[0].vgpr() else {
            at += 1;
            continue;
        };
        if shifts_changed(insts, at, r) {
            at += 1;
            continue;
        }
        let place = insts[at].at;
        let [a, b, c] = [program.use_scratch(28, 1), program.use_scratch(29, 1), program.use_scratch(30, 1)];
        let vop3 = |name: &'static str, d: u16, args: &[Arg]| Inst::vop3(name, &[v(d, 1)], args).at(place);
        let list = [
            vop3("v_bfe_u32", a, &[v(r, 1), k(0), k(8)]),
            vop3("v_bfe_u32", b, &[v(r, 1), k(10), k(8)]),
            vop3("v_bfe_u32", c, &[v(r, 1), k(20), k(8)]),
            vop3("v_lshl_or_b32", a, &[v(b, 1), k(9), v(a, 1)]),
            vop3("v_lshl_or_b32", a, &[v(c, 1), k(18), v(a, 1)]),
            vop3("v_bfi_b32", a, &[k(1 << 31), v(r, 1), v(a, 1)]),
        ];
        let count = list.len();
        insts.splice(at..at, list);
        insts[at + count].args[0] = v(a, 1);
        program.note("primitive indices repacked");
        at += count + 1;
    }
}

fn shifts_changed(insts: &mut [Inst], at: usize, r: u16) -> bool {
    let writer = |insts: &[Inst], before: usize, r: u16| {
        let i = insts[..before].iter().rposition(|x| x.defs.iter().any(|d| d.vgprs().contains(&r)))?;
        let x = &insts[i];
        let plain = x.is(Format::Vop3, LSHL_OR) && x.extra.0 == [0; 3] && x.args[2].vgpr().is_some();
        (plain && x.defs[0] == v(r, 1)).then_some(i)
    };
    let Some(last) = writer(insts, at, r) else { return false };
    if insts[last].args[1] != k(20) {
        return false;
    }
    let low = insts[last].args[2].vgpr().expect("a vector register");
    let Some(first) = writer(insts, last, low) else { return false };
    if insts[first].args[1] != k(10) {
        return false;
    }
    let reads = |x: &Inst, r: u16| x.args.iter().any(|a| a.vgprs().contains(&r));
    let clean = insts[first + 1..last].iter().all(|x| !reads(x, low))
        && insts[last + 1..].iter().enumerate().all(|(i, x)| last + 1 + i == at || !reads(x, low) && !reads(x, r));
    let bounded = |x: &Inst| {
        let value = x.args[0].vgpr();
        value.is_some_and(|value| {
            insts[..last].iter().rev().find(|z| z.defs.iter().any(|d| d.vgprs().contains(&value))).is_some_and(|z| z.is(Format::Vop2, 0x13))
        })
    };
    if !clean || !bounded(&insts[first]) || !bounded(&insts[last]) {
        return false;
    }
    insts[first].args[1] = k(9);
    insts[last].args[1] = k(18);
    true
}

impl Program<'_> {
    pub(crate) fn taken_by_inputs(&self) -> Set {
        let mut held = Set::default();
        for i in &self.inputs {
            i.to.sgprs().for_each(|r| held.put(r));
        }
        held
    }
}
