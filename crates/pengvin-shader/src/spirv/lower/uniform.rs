use super::{LoweringCtx, SpirvError};
use crate::gfx10::{Fields, ImageOp, Instruction, Operand, effects::Vgprs};

fn chain(insts: &[Instruction], wide: bool) -> Option<(usize, Vgprs)> {
    let mut written = Vgprs::default();
    let mut end = 0;
    for (i, inst) in insts.iter().enumerate() {
        let name = inst.name()?;
        let fields = inst.fields(wide);
        match &fields {
            Fields::Valu(v) if name == "v_readfirstlane_b32" && v.dpp.is_none() && v.sdwa.is_none() => {
                if !matches!(v.dst, Some(Operand::Scalar { code: 0..=105, .. }))
                    || !matches!(v.src.as_slice(), [Operand::Vector {reg, ..}] if written.contains(*reg))
                {
                    break;
                }
                end = i + 1;
            }
            _ if end != 0 => break,
            Fields::Sopp { .. } if name == "s_waitcnt" || name == "s_nop" => {}
            Fields::Sop { dst, .. }
                if (name.starts_with("s_cmp_") || name == "s_mov_b32")
                    && matches!(
                        dst,
                        None | Some(Operand::Scalar {
                            code: 0..=105,
                            dwords: 1
                        })
                    ) => {}
            Fields::Valu(v)
                if v.dpp.is_none()
                    && v.sdwa.is_none()
                    && v.carry.is_none()
                    && matches!(
                        name,
                        "v_mov_b32"
                            | "v_add_u32"
                            | "v_sub_u32"
                            | "v_and_b32"
                            | "v_or_b32"
                            | "v_xor_b32"
                            | "v_lshlrev_b32"
                            | "v_lshrrev_b32"
                            | "v_mul_lo_u32"
                    )
                    && v.src.iter().all(|s| match s {
                        Operand::Vector { reg, dwords: 1 } => written.contains(*reg),
                        Operand::Scalar { code: 0..=105, .. } | Operand::Literal(_) => true,
                        Operand::Const(c) => super::inline_const(*c).is_some(),
                        _ => false,
                    }) =>
            {
                let Some(Operand::Vector { reg, dwords: 1 }) = v.dst else {
                    break;
                };
                written.insert(reg);
            }
            Fields::Image {
                op: ImageOp::Load { .. },
                data: Operand::Vector { reg, dwords },
                addr,
                rsrc: Operand::Scalar { code: 0..=98, .. },
                cache,
                tfe: false,
                lwe: false,
                d16: false,
                dmask,
                ..
            } if !cache.glc
                && !cache.slc
                && !cache.dlc
                && dmask.count_ones() == u32::from(*dwords)
                && super::super::image::flatten_addr_vgprs(addr).all(|r| written.contains(r)) =>
            {
                for k in 0..*dwords {
                    written.insert(reg.checked_add(k)?);
                }
            }
            _ => break,
        }
    }
    (end != 0).then_some((end, written))
}

impl LoweringCtx<'_> {
    pub(super) fn uniform_run(&mut self, insts: &[Instruction], all: bool) -> Result<usize, SpirvError> {
        let Some((end, written)) = chain(insts, self.wave64) else {
            return Ok(0);
        };
        if written.regs().any(|r| self.is_shared_vgpr(r)) {
            return Ok(0);
        }
        self.close_fused_group();
        self.flush_pending_rfl();
        let mut old = Vec::new();
        if !all {
            for reg in written.regs() {
                old.push((reg, self.read_vgpr(reg)));
            }
        }
        self.exec_all = true;
        for inst in &insts[..end] {
            if inst.name() == Some("v_readfirstlane_b32")
                && let Fields::Valu(v) = inst.fields(self.wave64)
                && let Some(Operand::Scalar { code, .. }) = v.dst
            {
                let value = self.read_op_u32(&v.src[0]);
                self.write_sgpr(code, value);
                self.rebuild_masks(inst.offset);
            } else {
                self.lower_inst(inst)?;
            }
        }
        self.exec_all = false;
        if !old.is_empty() {
            let active = self.exec_active();
            let ty = self.b.ty_u32();
            for (reg, prior) in old {
                let value = self.read_vgpr(reg);
                let masked = self.b.select(ty, active, value, prior);
                self.write_vgpr_raw(reg, masked);
            }
        }
        Ok(end)
    }
}
