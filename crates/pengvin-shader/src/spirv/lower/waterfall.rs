use super::{
    Encoding, Fields, Instruction, LoweringCtx, Operand, RegKey, Region, ShaderStage, SpirvError,
};
use crate::gfx10::effects;
use crate::spirv::{Addresses, wave64::extract_single_block_loop};

fn sgpr(operand: Operand, width: u8) -> Option<u8> {
    match operand {
        Operand::Scalar { code, dwords } if dwords == width && code <= 106 - width => Some(code),
        _ => None,
    }
}

pub(super) struct BufferWaterfall<'a> {
    block: usize,
    remaining: u8,
    offset: u8,
    key: u8,
    body: &'a [Instruction],
}

impl<'a> LoweringCtx<'a> {
    pub(super) fn buffer_waterfall(&self, body: &Region) -> Option<BufferWaterfall<'a>> {
        let rebased = self.nvidia_shapes && self.opts.target.addresses == Addresses::Rebased;
        if !(rebased || self.opts.nvk_ir())
            || self.opts.stage != ShaderStage::Compute
            || self.opts.wave64
            || self.cfg.uses_dynamic_vgprs
            || self.rq.is_active()
            || self.opts.card_check.is_some()
            || self.opts.card_range.is_some()
            || self.lane_gate.is_some()
        {
            return None;
        }
        let (block, "s_cbranch_execnz" | "s_cbranch_scc1", true) = extract_single_block_loop(body)?
        else {
            return None;
        };
        let insts = &self.cfg.blocks[block].insts;
        let mut ops = insts
            .iter()
            .enumerate()
            .filter(|(_, i)| !matches!(i.name(), Some("s_waitcnt" | "s_nop" | "s_clause")));
        let (_, first) = ops.next()?;
        let (start, compare) = ops.next()?;
        let (end, advance) = ops.next_back()?;
        if first.name()? != "v_readfirstlane_b32"
            || first.encoding != Encoding::Vop1
            || first.words.len() != 1
            || !matches!(compare.name()?, "v_cmpx_eq_i32" | "v_cmpx_eq_u32")
            || compare.encoding != Encoding::Vopc
            || compare.words.len() != 1
            || advance.name()? != "s_andn2_wrexec_b32"
        {
            return None;
        }
        let Fields::Valu(read) = first.fields(false) else {
            return None;
        };
        let [value @ Operand::Vector { reg: offset, .. }] = read.src[..] else {
            return None;
        };
        let Fields::Valu(eq) = compare.fields(false) else {
            return None;
        };
        let Fields::Sop {
            dst: Some(mask),
            src,
            ..
        } = advance.fields(false)
        else {
            return None;
        };
        let key = sgpr(read.dst?, 1)?;
        let remaining = sgpr(mask, 1)?;
        if key == remaining
            || eq.src != [read.dst?, value]
            || src != [mask]
            || self.cache.get(&RegKey::S(remaining))? != self.cache.get(&RegKey::S(126))?
        {
            return None;
        }
        let body = &insts[start + 1..end];
        let live = self.sgpr_live_out.get(block)?;
        let mut reads = effects::Sgprs::NONE;
        let mut external = effects::Sgprs::NONE;
        let mut writes = effects::Sgprs::pair(key, false);
        let mut scc = false;
        let mut fetch = false;
        let mut output = false;
        for i in body {
            let name = i.name()?;
            let fields = i.fields(false);
            match (name, &fields) {
                ("s_waitcnt" | "s_nop" | "s_clause", _) => continue,
                (
                    "s_add_u32" | "s_bfe_u32" | "s_and_b32" | "s_or_b32" | "s_mul_i32"
                    | "s_max_u32" | "s_mov_b32" | "s_lshl_b32",
                    Fields::Sop { .. },
                ) => {}
                (
                    "s_load_dwordx4" | "s_buffer_load_dword" | "s_buffer_load_dwordx2"
                    | "s_buffer_load_dwordx4",
                    Fields::Smem { cache, .. },
                ) if *cache == Default::default() && self.plain_scalar_load(i.offset) => {
                    fetch |= name == "s_load_dwordx4"
                }
                (
                    "buffer_load_dword"
                    | "buffer_load_dwordx2"
                    | "buffer_load_dwordx3"
                    | "buffer_load_dwordx4"
                    | "buffer_load_format_x"
                    | "tbuffer_load_format_xy",
                    Fields::Buffer {
                        lds: false,
                        tfe: false,
                        cache,
                        ..
                    },
                ) if *cache == Default::default() => output = true,
                ("v_mov_b32", Fields::Valu(v))
                    if i.encoding == Encoding::Vop1
                        && i.words.len() == 1
                        && matches!(v.src[..], [Operand::Scalar { .. }]) =>
                {
                    output = true
                }
                _ => return None,
            }
            if !scc && effects::reads_scc(&fields, name) {
                return None;
            }
            scc |= effects::writes_scc(name);
            let regs = effects::sgprs(&fields, name, false);
            external = external.or(regs.read.minus(writes));
            reads = reads.or(regs.read);
            writes = writes.or(regs.write);
        }
        if !fetch
            || !output
            || external.and(writes).any()
            || reads.or(writes).has(usize::from(remaining))
            || reads.has(126) || reads.has(127)
            || writes.minus(effects::Sgprs::ALLOCATABLE.minus(live.regs)).any()
        {
            return None;
        }
        Some(BufferWaterfall {
            block,
            remaining,
            offset,
            key,
            body,
        })
    }

    pub(super) fn lower_buffer_waterfall(
        &mut self,
        plan: BufferWaterfall<'_>,
    ) -> Result<bool, SpirvError> {
        self.last_block = Some(plan.block);
        self.exec_all = false;
        let active = self.exec_active();
        let body = self.b.alloc_id();
        let merge = self.b.alloc_id();
        self.b.selection_merge_lanes(merge);
        self.b.branch_cond(active, body, merge);
        self.b.label(body);
        let offset = self.read_vgpr(plan.offset);
        self.write_sgpr(plan.key, offset);
        self.exec_all = true;
        let loads = self.nvk_loads;
        for inst in plan.body {
            self.nvk_loads = if self.opts.nvk_vectors() && inst.encoding == Encoding::Mubuf {
                loads
            } else {
                crate::spirv::nvk::Loads::Portable
            };
            self.lower_inst(inst)?;
        }
        self.nvk_loads = loads;
        self.exec_all = false;
        self.b.branch(merge);
        self.b.label(merge);
        self.invalidate_cache();
        let zero = self.b.const_u32(0);
        let clear = self.b.const_bool(false);
        self.write_sgpr(plan.remaining, zero);
        self.write_sgpr(126, zero);
        self.write_scc(clear);
        Ok(false)
    }
}
