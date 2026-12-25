use crate::spirv::cfg::Cond;
use super::cfg::{BasicBlock, Cfg, Terminator};
use crate::gfx10::effects::{self, Sgprs};
use super::{ShaderOptions, ShaderStage};
use crate::gfx10::{Encoding, Fields, Instruction, Operand};

struct Fetch {
    index: u8,
    heap: u8,
    offset: u8,
    descriptor: u8,
    remaining: u8,
    scratch: Sgprs,
}

fn scalar(reg: u8) -> Operand {
    Operand::Scalar { code: reg, dwords: 1 }
}

fn sop(i: &Instruction, name: &str, reg: u8, operands: &[Operand]) -> bool {
    i.name() == Some(name)
        && matches!(i.fields(false), Fields::Sop { dst: Some(d), src, .. } if d == scalar(reg) && src == operands)
}

fn fetch(block: &BasicBlock, wide: bool) -> Option<Fetch> {
    use Operand::{Const, Literal, Scalar};
    let Terminator::Branch { cond_op: Cond::Op("s_cbranch_scc1"), taken, not_taken } = block.term else {
        return None;
    };
    let ops = &block.insts;
    if taken != block.id || not_taken != block.id + 1 || ops.len() != if wide { 19 } else { 16 } {
        return None;
    }
    let Fields::Valu(read) = ops[0].fields(false) else { return None };
    let [Operand::Vector { reg: index, .. }] = read.src[..] else { return None };
    let Scalar { code: key, .. } = read.dst? else { return None };
    let Fields::Sop { src, .. } = ops[2].fields(false) else { return None };
    let [Scalar { code: heap, .. }, _] = src[..] else { return None };
    let Fields::Smem {
        data: Some(Scalar { code: d, dwords: 4 }),
        base: Scalar { code: ptr, dwords: 2 },
        offset: 0,
        soffset: Scalar { code: 125, .. },
        cache,
    } = ops[4].fields(false)
    else {
        return None;
    };
    let end = ops.last()?;
    let remaining = end.words[0] as u8;
    if key >= 106
        || heap >= 106
        || remaining >= 106
        || d > 102
        || ptr > 104
        || (d..d + 4).contains(&key)
        || (ptr..ptr + 2).contains(&key)
        || ops[0].name()? != "v_readfirstlane_b32"
        || ops[0].words.len() != 1
        || ops[1].words[..] != [0x7d24_0000 | u32::from(index) << 9 | u32::from(key)]
        || !sop(&ops[2], "s_add_u32", ptr, &[scalar(heap), scalar(key)])
        || !sop(&ops[3], "s_add_u32", ptr + 1, &[Const(128), Const(253)])
        || ops[4].name()? != "s_load_dwordx4"
        || cache != Default::default()
        || ops[5].name()? != "s_waitcnt"
        || !sop(&ops[6], "s_bfe_u32", key, &[scalar(d + 1), Literal(0xe0010)])
        || !sop(&ops[7], "s_max_u32", key, &[scalar(key), Const(129)])
        || !sop(&ops[8], "s_and_b32", d + 3, &[scalar(d + 3), Literal(0xcfffffff)])
        || !sop(&ops[9], "s_mul_i32", d + 2, &[scalar(d + 2), scalar(key)])
        || !sop(&ops[10], "s_or_b32", d + 3, &[scalar(d + 3), Literal(0x30000000)])
        || !sop(&ops[11], "s_and_b32", d + 1, &[scalar(d + 1), Literal(0xc000ffff)])
        || ops[12].name()? != "s_clause"
        || !sop(end, "s_andn2_wrexec_b32", remaining, &[scalar(remaining)])
    {
        return None;
    }
    if wide
        && (!sop(&ops[16], "s_mov_b32", ptr, &[scalar(heap)])
            || !sop(&ops[17], "s_mov_b32", ptr + 1, &[Const(128)]))
    {
        return None;
    }
    let offset = *ops[13].words.get(1)? as u8;
    let (opcode, offsets): (u32, &[u32]) =
        if wide { (0xe038_1000, &[0, 16, 32]) } else { (0xe030_1000, &[56, 48]) };
    for (load, &at) in ops[13..].iter().zip(offsets) {
        let [op, args] = load.words[..] else { return None };
        let out = (args >> 8) as u8;
        if op != opcode | at
            || args & !0xff00 != 0x8000_0000 | u32::from(d) << 14 | u32::from(offset)
            || (out..=out.saturating_add(if wide { 3 } else { 0 })).contains(&index)
            || (wide && (out..=out.saturating_add(3)).contains(&offset))
            || (at == 56 && out == offset)
        {
            return None;
        }
    }
    let scratch = Sgprs::pair(key, false)
        .or(Sgprs::pair(ptr, true))
        .or(Sgprs::pair(d, true))
        .or(Sgprs::pair(d + 2, true));
    if scratch.has(heap as usize) || scratch.has(remaining as usize) || heap == remaining {
        return None;
    }
    Some(Fetch { index, heap, offset, descriptor: d, remaining, scratch })
}

fn intervening_writes(i: &Instruction, inputs: &[bool; 256]) -> Option<Sgprs> {
    let name = i.name()?;
    let fields = i.fields(false);
    if !matches!(fields, Fields::Valu(_))
        && !matches!(
            name,
            "s_mov_b32"
                | "s_bitcmp0_b32"
                | "s_and_b32"
                | "s_or_b32"
                | "s_load_dwordx4"
                | "s_buffer_load_dwordx8"
                | "buffer_load_dword"
                | "buffer_load_dwordx2"
                | "buffer_load_dwordx3"
                | "s_waitcnt"
                | "s_clause"
                | "s_nop"
                | "s_inst_prefetch"
        )
    {
        return None;
    }
    if matches!(fields, Fields::Buffer { tfe: true, .. })
        || super::lower::inst_writes_any_vgpr(i, false, inputs)
    {
        return None;
    }
    Some(effects::sgprs(&fields, name, false).write)
}

struct Pair {
    first: usize,
    second: usize,
    test: Instruction,
    descriptor: u8,
}

fn pair(cfg: &Cfg, first: usize) -> Option<Pair> {
    let blocks = &cfg.blocks;
    let wide = fetch(&blocks[first], true)?;
    let before = &blocks[first.checked_sub(1)?];
    let guard = blocks.get(first + 1)?;
    let Terminator::Branch { cond_op: Cond::Op("s_cbranch_scc0"), taken, not_taken } = guard.term else {
        return None;
    };
    let setup = blocks.get(taken)?;
    let second = taken + 1;
    let narrow = fetch(blocks.get(second)?, false)?;
    // With identical successors the narrow loads always run, but fusion would fill their
    // temporary VGPRs only when SCC is clear.
    if taken <= guard.id
        || not_taken == taken
        || !matches!(before.term, Terminator::Jump(t) if t == first)
        || !matches!(setup.term, Terminator::Jump(t) if t == second)
        || wide.index != narrow.index
        || wide.heap != narrow.heap
        || wide.offset != narrow.offset
        || !before
            .insts
            .last_chunk::<5>()?
            .iter()
            .all(|i| matches!(i.name(), Some("s_nop" | "s_inst_prefetch")))
    {
        return None;
    }
    for block in blocks {
        if matches!(block.term, Terminator::Call { .. } | Terminator::IndirectJump { .. }) {
            return None;
        }
        for to in cfg.successors(block.id) {
            if (to == first && block.id != before.id && block.id != first)
                || (to == guard.id && block.id != first)
                || (to == taken && block.id != guard.id)
                || (to == second && block.id != taken && block.id != second)
            {
                return None;
            }
        }
    }
    let test =
        guard.insts.iter().rev().find(|i| crate::gfx10::effects::writes_scc(i.name().unwrap_or_default()))?;
    if test.name()? != "s_bitcmp0_b32" {
        return None;
    }
    let Fields::Sop { src, .. } = test.fields(false) else { return None };
    let [Operand::Scalar { code: flag, .. }, Operand::Const(128..=159)] = src[..] else {
        return None;
    };
    let restore = guard.insts.iter().find(|i| i.words[0] & !0xff == 0xbefe_0300)?;
    let saved = restore.words[0] as u8;
    if saved >= 106
        || flag >= 106
        || wide.scratch.has(saved as usize)
        || wide.scratch.has(flag as usize)
        || [saved, flag].contains(&wide.remaining)
    {
        return None;
    }
    let start = before.insts.iter().rposition(|i| i.words == restore.words)?;
    let mut armed = false;
    for i in &before.insts[start + 1..] {
        let s = effects::sgprs(&i.fields(false), i.name()?, false).write;
        if s.has(126) || s.has(saved as usize) {
            return None;
        }
        if s.has(wide.remaining as usize) {
            armed = sop(i, "s_mov_b32", wide.remaining, &[scalar(126)]);
        }
    }
    if !armed {
        return None;
    }
    let mut restored = false;
    let mut ready = false;
    let mut inputs = [false; 256];
    inputs[wide.index as usize] = true;
    inputs[wide.offset as usize] = true;
    for i in guard.insts.iter().chain(&setup.insts) {
        let s = intervening_writes(i, &inputs)?;
        if s.has(126) {
            if i != restore {
                return None;
            }
            restored = true;
        }
        if s.has(narrow.remaining as usize) {
            ready = restored && sop(i, "s_mov_b32", narrow.remaining, &[scalar(126)]);
        }
        if s.has(wide.heap as usize) || s.has(flag as usize) || s.has(saved as usize) {
            return None;
        }
    }
    if !ready {
        return None;
    }
    let (live, _) = cfg.compute_sgpr_liveness(false);
    let needed = live.get(second + 1)?.regs;
    if narrow.scratch.overlaps(needed) {
        return None;
    }
    Some(Pair { first, second, test: test.clone(), descriptor: wide.descriptor })
}

pub(super) fn fuse(cfg: &mut std::borrow::Cow<'_, Cfg>, opts: &ShaderOptions) {
    if opts.stage != ShaderStage::Compute
        || opts.wave64
        || !opts.target.native_lanes()
        || opts.target.nvidia_shapes
        || opts.full_buffers
        || opts.harness.is_some()
        || opts.probe.is_some()
        || opts.variants.is_some()
        || opts.card_check.is_some()
        || opts.card_range.is_some()
        || opts.card_missed.is_some()
        || cfg.uses_dynamic_vgprs
        || cfg.max_vgpr > 254
    {
        return;
    }
    let Some(Pair { first, second, mut test, descriptor }) =
        (1..cfg.blocks.len()).find_map(|id| pair(cfg, id))
    else {
        return;
    };
    let cfg = cfg.to_mut();
    let mut later = cfg.blocks[second].insts.split_off(13);
    let tail = &mut cfg.blocks[second];
    tail.insts.clear();
    let advance = later.pop().unwrap();
    for (n, load) in later.iter_mut().enumerate() {
        let temp = u32::from(cfg.max_vgpr) + n as u32;
        let args = load.words[1];
        let dest = (args >> 8) & 255;
        tail.insts.push(Instruction::new(
            load.offset,
            Encoding::Vop1,
            1,
            vec![0x7e00_0300 | dest << 17 | temp],
        ));
        load.words[1] = 0x8000_0000 | u32::from(descriptor) << 14 | temp << 8 | (args & 255);
        cfg.read_vgprs[temp as usize] = true;
    }
    cfg.max_vgpr += 2;
    tail.insts.push(advance);
    tail.term = Terminator::Jump(second + 1);
    let padding = &mut cfg.blocks[first - 1].insts;
    padding.truncate(padding.len() - 5);
    let head = &mut cfg.blocks[first].insts;
    for inst in &mut head[..16] {
        inst.offset -= 20;
    }
    test.offset = head[16].offset - 20;
    later[0].offset = test.offset + 4;
    later[1].offset = test.offset + 12;
    head.splice(16..16, std::iter::once(test).chain(later));
    let mut cuts = vec![Vec::new(); cfg.blocks.len()];
    cuts[first] = vec![17, 19];
    cfg.split_blocks(cuts);
    cfg.blocks[first].term =
        Terminator::Branch { cond_op: Cond::Op("s_cbranch_scc1"), taken: first + 2, not_taken: first + 1 };
}
