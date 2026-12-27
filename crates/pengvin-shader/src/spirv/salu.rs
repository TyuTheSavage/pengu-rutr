use crate::gfx10::{Instruction, NULL, Operand};

use super::SpirvError;
use super::buffer_modes::KnownModes;
use super::lower::{CachedSBufferVSharp, LoweringCtx, SaluBoolKind, SaluMask, classify_salu_bool};
use super::ops::*;
use super::valu::{int_compare, shift_op, unsupported};

impl<'a> LoweringCtx<'a> {
    pub(crate) fn lower_salu(
        &mut self,
        inst: &Instruction,
        name: &str,
        dst: Option<Operand>,
        src: &[Operand],
        imm: Option<u16>,
    ) -> Result<(), SpirvError> {
        if self.lane_masks() && self.lower_mask_op(inst, name, dst, src)? {
            return Ok(());
        }
        let u32_ty = self.b.ty_u32();
        let u64_ty = self.b.ty_u64();
        let bool_ty = self.b.ty_bool();
        let zero32 = self.b.const_u32(0);
        let zero64 = self.b.const_u64(0);

        let dst_code = match dst {
            Some(Operand::Scalar { code, .. }) => code,
            _ => NULL,
        };

        // Propagate or elide SALU bitwise lane-mask ops when all operands resolve to per-lane
        // booleans (`lane_bool_cache`, `EXEC`, or all-0 / all-1 constants).
        let propagated_bool = if self.lane_bool_elision_enabled()
            && self.lane_bool_pass_active
            && self.salu_mask != SaluMask::Scalar
            && dst_code < 108
            && (!self.wave64 || dst_code < 107)
            && !self.in_region
            && let Some(kind) = classify_salu_bool(name, self.wave64)
        {
            if self.w64.folded {
                let elide = self.salu_mask == SaluMask::Elide;
                let halves = self.lane_bool_halves(elide, dst_code, |ctx| ctx.lane_bool_op(inst, kind, src))?;
                if elide {
                    return Ok(());
                }
                Some(halves)
            } else {
                let res = self.lane_bool_op(inst, kind, src)?;
                if self.salu_mask == SaluMask::Elide {
                    if self.wave64 && dst_code > 0 {
                        self.lane_bool_cache.remove(&(dst_code - 1));
                    }
                    if self.wave64 {
                        self.lane_bool_cache.remove(&(dst_code + 1));
                    }
                    self.lane_bool_cache.insert(dst_code, res);
                    return Ok(());
                }
                Some([res; 2])
            }
        } else {
            None
        };

        let wide = name.ends_with("64");
        let ty = if wide { u64_ty } else { u32_ty };
        let zero = if wide { zero64 } else { zero32 };
        let simm = i32::from(imm.unwrap_or(0) as i16) as u32;

        match name {
            "s_mov_b32" | "s_mov_b64" => {
                let v = self.read_op_w(&src[0], wide);
                if let Operand::Scalar { code, .. } = src[0] {
                    self.move_card_words(inst.offset, dst_code, code);
                }
                self.write_sgpr_w(dst_code, v, wide);
            }
            "s_movk_i32" => {
                let v = self.b.const_u32(simm);
                self.write_sgpr(dst_code, v);
            }
            "s_cmov_b32" | "s_cmov_b64" | "s_cmovk_i32" | "s_cselect_b32" | "s_cselect_b64" => {
                let scc = self.read_scc();
                let a = if name == "s_cmovk_i32" {
                    self.b.const_u32(simm)
                } else {
                    self.read_op_w(&src[0], wide)
                };
                let b = if name.starts_with("s_cselect") {
                    self.read_op_w(&src[1], wide)
                } else {
                    self.read_sgpr_w(dst_code, wide)
                };
                let res = self.b.select(ty, scc, a, b);
                self.write_sgpr_w(dst_code, res, wide);
            }

            "s_add_u32" | "s_sub_u32" | "s_addc_u32" | "s_subb_u32" => {
                let a = self.read_op_u32(&src[0]);
                let b = self.read_op_u32(&src[1]);
                let carry_in = matches!(name, "s_addc_u32" | "s_subb_u32").then(|| self.read_scc());
                let op = if name.starts_with("s_add") { OP_I_ADD_CARRY } else { OP_I_SUB_BORROW };
                let (res, c) = self.carry_chain(op, a, b, carry_in);
                self.write_sgpr(dst_code, res);
                self.write_scc(c);
            }
            "s_add_i32" | "s_sub_i32" | "s_addk_i32" => {
                let (a, b) = if name == "s_addk_i32" {
                    let a = self.read_sgpr(dst_code);
                    let b = match self.selected_addend {
                        Some((site, value)) if site == inst.offset => value,
                        _ => self.b.const_u32(simm),
                    };
                    (a, b)
                } else {
                    (self.read_op_u32(&src[0]), self.read_op_u32(&src[1]))
                };
                let sub = name == "s_sub_i32";
                let res = self.b.emit_res(if sub { OP_I_SUB } else { OP_I_ADD }, u32_ty, &[a, b]);
                let (x1, x2) = if sub { ([a, b], [a, res]) } else { ([a, res], [b, res]) };
                let x1 = self.b.emit_res(OP_BITWISE_XOR, u32_ty, &x1);
                let x2 = self.b.emit_res(OP_BITWISE_XOR, u32_ty, &x2);
                let ov = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[x1, x2]);
                let sgn = self.b.const_u32(0x8000_0000);
                let ov_bit = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[ov, sgn]);
                let scc = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[ov_bit, zero32]);
                self.write_sgpr(dst_code, res);
                self.write_scc(scc);
            }
            "s_mul_i32" | "s_mulk_i32" => {
                let (a, b) = if name == "s_mulk_i32" {
                    (self.read_sgpr(dst_code), self.b.const_u32(simm))
                } else {
                    (self.read_op_u32(&src[0]), self.read_op_u32(&src[1]))
                };
                let res = self.b.emit_res(OP_I_MUL, u32_ty, &[a, b]);
                self.write_sgpr(dst_code, res);
            }
            "s_mul_hi_u32" | "s_mul_hi_i32" => {
                let a = self.read_op_u32(&src[0]);
                let b = self.read_op_u32(&src[1]);
                let op = if name == "s_mul_hi_i32" { OP_S_MUL_EXTENDED } else { OP_U_MUL_EXTENDED };
                let hi = self.extended_hi(op, a, b);
                self.write_sgpr(dst_code, hi);
            }
            "s_min_i32" | "s_min_u32" | "s_max_i32" | "s_max_u32" => {
                let a = self.read_op_u32(&src[0]);
                let b = self.read_op_u32(&src[1]);
                let cmp_op = match name {
                    "s_min_i32" => OP_S_LESS_THAN,
                    "s_min_u32" => OP_U_LESS_THAN,
                    "s_max_i32" => OP_S_GREATER_THAN,
                    _ => OP_U_GREATER_THAN,
                };
                let cond = self.b.emit_res(cmp_op, bool_ty, &[a, b]);
                let res = self.b.select(u32_ty, cond, a, b);
                self.write_sgpr(dst_code, res);
                self.write_scc(cond);
            }
            "s_abs_i32" => {
                let a = self.read_op_u32(&src[0]);
                let res = self.abs_i32(a);
                self.write_sgpr_nz(dst_code, res, wide);
            }
            "s_absdiff_i32" => {
                let a = self.read_op_u32(&src[0]);
                let b = self.read_op_u32(&src[1]);
                let diff = self.b.emit_res(OP_I_SUB, u32_ty, &[a, b]);
                let res = self.abs_i32(diff);
                self.write_sgpr_nz(dst_code, res, wide);
            }

            "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
                let sh = u32::from(name.as_bytes()[6] - b'0');
                let a = self.read_op_u32(&src[0]);
                let b = self.read_op_u32(&src[1]);
                if self.opts.nvk_ir() {
                    let factor = self.b.const_u32(1 << sh);
                    let sum = self.b.nvk_imad(a, factor, b);
                    let max = self.b.const_u32(u32::MAX >> sh);
                    let shifted_out = self.b.emit_res(OP_U_GREATER_THAN, bool_ty, &[a, max]);
                    let wrapped = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[sum, b]);
                    let carry = self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[shifted_out, wrapped]);
                    self.write_sgpr(dst_code, sum);
                    self.write_scc(carry);
                    return Ok(());
                }
                let csh = self.b.const_u32(sh);
                let shifted = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[a, csh]);
                let (sum, carry) = self.carry_parts(OP_I_ADD_CARRY, shifted, b);
                let left = self.b.const_u32(32 - sh);
                let pushed_out = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[a, left]);
                let over = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[carry, pushed_out]);
                let c = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[over, zero32]);
                self.write_sgpr(dst_code, sum);
                self.write_scc(c);
            }

            "s_and_b32" | "s_or_b32" | "s_xor_b32" | "s_andn2_b32" | "s_orn2_b32"
            | "s_nand_b32" | "s_nor_b32" | "s_xnor_b32" | "s_and_b64" | "s_or_b64" | "s_xor_b64"
            | "s_andn2_b64" | "s_orn2_b64" | "s_nand_b64" | "s_nor_b64" | "s_xnor_b64" => {
                let a = self.read_op_w(&src[0], wide);
                let b = self.read_op_w(&src[1], wide);
                let res = self.emit_logic(name, ty, a, b);
                self.write_sgpr_nz(dst_code, res, wide);
            }
            "s_not_b32" | "s_not_b64" => {
                let a = self.read_op_w(&src[0], wide);
                let res = self.b.emit_res(OP_NOT, ty, &[a]);
                self.write_sgpr_nz(dst_code, res, wide);
            }

            _ if name.contains("_saveexec_") || name.contains("_wrexec_") => {
                let saves = name.contains("_saveexec_");
                let old_exec = self.read_sgpr_w(126, wide);
                let s0 = self.read_op_w(&src[0], wide);
                if saves {
                    self.write_sgpr_w(dst_code, old_exec, wide);
                }
                let new_exec = self.emit_logic(name, ty, s0, old_exec);
                if !saves {
                    self.write_sgpr_w(dst_code, new_exec, wide);
                }
                self.write_sgpr_w(126, new_exec, wide);
                let nz = self.scc_nonzero(new_exec, wide);
                self.write_scc(nz);
            }

            "s_wqm_b32" | "s_wqm_b64" => {
                self.b.add_capability(CAP_GROUP_NON_UNIFORM);
                self.b.add_capability(CAP_GROUP_NON_UNIFORM_QUAD);
                let s0 = self.read_op_w(&src[0], wide);
                let (lo_in, hi_in) = if wide { self.unpack_u64(s0) } else { (s0, zero32) };
                if self.w64.folded {
                    let [lo, hi] = [lo_in, hi_in].map(|word| self.quads_with_a_lane(word));
                    let res = self.pack_u64(lo, hi);
                    self.write_sgpr_nz(dst_code, res, wide);
                    return Ok(());
                }
                let bit = self.lane_bit_from_mask(lo_in, hi_in);
                let scope = self.b.const_u32(SCOPE_SUBGROUP);
                let dir_h = self.b.const_u32(0);
                let dir_v = self.b.const_u32(1);
                let h = self.b.emit_res(
                    OP_GROUP_NON_UNIFORM_QUAD_SWAP,
                    bool_ty,
                    &[scope, bit, dir_h],
                );
                let qh = self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[bit, h]);
                let v = self.b.emit_res(
                    OP_GROUP_NON_UNIFORM_QUAD_SWAP,
                    bool_ty,
                    &[scope, qh, dir_v],
                );
                let wqm = self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[qh, v]);
                let (lo, hi) = self.ballot_lane_bool(wqm, false);
                let res = if wide { self.pack_u64(lo, hi) } else { lo };
                self.write_sgpr_nz(dst_code, res, wide);
            }
            "s_quadmask_b32" | "s_quadmask_b64" => {
                let s0 = self.read_op_w(&src[0], wide);
                let mut acc = zero;
                let c15 = self.const_w(0xF, wide);
                let quads: u64 = if wide { 16 } else { 8 };
                for q in 0..quads {
                    let sh = self.const_w(q * 4, wide);
                    let nib = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, ty, &[s0, sh]);
                    let m = self.b.emit_res(OP_BITWISE_AND, ty, &[nib, c15]);
                    let nz = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[m, zero]);
                    let bit = self.const_w(1 << q, wide);
                    let add = self.b.select(ty, nz, bit, zero);
                    acc = self.b.emit_res(OP_BITWISE_OR, ty, &[acc, add]);
                }
                self.write_sgpr_nz(dst_code, acc, wide);
            }

            "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" | "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" => {
                let a = self.read_op_w(&src[0], wide);
                let sh_raw = self.read_op_u32(&src[1]);
                let sh = self.bit_index(sh_raw, wide);
                let res = self.b.emit_res(shift_op(name), ty, &[a, sh]);
                self.write_sgpr_nz(dst_code, res, wide);
            }

            "s_bfe_u32" if self.known_strides.contains_key(&inst.offset) => {
                let stride = self.b.const_u32(self.known_strides[&inst.offset]);
                self.write_sgpr_nz(dst_code, stride, wide);
            }

            "s_bfe_u32" | "s_bfe_i32" => {
                let a = self.read_op_u32(&src[0]);
                let ctrl = self.read_op_u32(&src[1]);
                let m31 = self.b.const_u32(31);
                let c16 = self.b.const_u32(16);
                let m7f = self.b.const_u32(0x7F);
                let c32 = self.b.const_u32(32);
                let right = if name == "s_bfe_i32" { OP_SHIFT_RIGHT_ARITHMETIC } else { OP_SHIFT_RIGHT_LOGICAL };
                let off = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[ctrl, m31]);
                let w_sh = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[ctrl, c16]);
                let width = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[w_sh, m7f]);
                if self.opts.nvk_ir() {
                    let room = self.b.emit_res(OP_I_SUB, u32_ty, &[c32, off]);
                    let bits = self.b.glsl(u32_ty, GLSL_U_MIN, &[width, room]);
                    let op = if name == "s_bfe_i32" { OP_BITFIELD_S_EXTRACT } else { OP_BITFIELD_U_EXTRACT };
                    let value = self.b.emit_res(op, u32_ty, &[a, off, bits]);
                    self.write_sgpr_nz(dst_code, value, wide);
                    return Ok(());
                }
                let kept = self.b.glsl(u32_ty, GLSL_U_MIN, &[width, c32]);
                let from = self.b.emit_res(right, u32_ty, &[a, off]);
                let above = self.b.emit_res(OP_I_SUB, u32_ty, &[c32, kept]);
                let above = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[above, m31]);
                let up = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[from, above]);
                let ext = self.b.emit_res(right, u32_ty, &[up, above]);
                let is_zero = self.b.emit_res(OP_I_EQUAL, bool_ty, &[width, zero32]);
                let res = self.b.select(u32_ty, is_zero, zero32, ext);
                self.write_sgpr_nz(dst_code, res, wide);
            }
            "s_bfe_u64" | "s_bfe_i64" => {
                let a = self.read_op_u64(&src[0]);
                let ctrl = self.read_op_u32(&src[1]);
                let m63 = self.b.const_u32(63);
                let c16 = self.b.const_u32(16);
                let m7f = self.b.const_u32(0x7F);
                let off = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[ctrl, m63]);
                let w_sh = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[ctrl, c16]);
                let width = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[w_sh, m7f]);
                let c64 = self.b.const_u32(64);
                let w_clamped = self.b.glsl(u32_ty, GLSL_U_MIN, &[width, c64]);
                let rem = self.b.emit_res(OP_I_SUB, u32_ty, &[c64, w_clamped]);
                let sh_left = self.b.emit_res(OP_I_SUB, u32_ty, &[rem, off]);
                let left = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u64_ty, &[a, sh_left]);
                let r_op = if name == "s_bfe_i64" {
                    OP_SHIFT_RIGHT_ARITHMETIC
                } else {
                    OP_SHIFT_RIGHT_LOGICAL
                };
                let ext = self.b.emit_res(r_op, u64_ty, &[left, rem]);
                let is_zero = self.b.emit_res(OP_I_EQUAL, bool_ty, &[width, zero32]);
                let res = self.b.select(u64_ty, is_zero, zero64, ext);
                self.write_sgpr_nz(dst_code, res, wide);
            }
            "s_bfm_b32" | "s_bfm_b64" => {
                let w_raw = self.read_op_u32(&src[0]);
                let o_raw = self.read_op_u32(&src[1]);
                let res = self.bitfield_mask(w_raw, o_raw, wide);
                self.write_sgpr_w(dst_code, res, wide);
            }
            "s_bitset0_b32" | "s_bitset1_b32" | "s_bitset0_b64" | "s_bitset1_b64" => {
                let bit_raw = self.read_op_u32(&src[0]);
                let old = self.read_sgpr_w(dst_code, wide);
                let bit = self.bit_index(bit_raw, wide);
                let one = self.const_w(1, wide);
                let mask = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, ty, &[one, bit]);
                let res = if name.starts_with("s_bitset1") {
                    self.b.emit_res(OP_BITWISE_OR, ty, &[old, mask])
                } else {
                    let inv = self.b.emit_res(OP_NOT, ty, &[mask]);
                    self.b.emit_res(OP_BITWISE_AND, ty, &[old, inv])
                };
                self.write_sgpr_w(dst_code, res, wide);
            }
            "s_bcnt1_i32_b32" | "s_bcnt0_i32_b32" | "s_bcnt1_i32_b64" | "s_bcnt0_i32_b64" => {
                let v = self.read_op_not(&src[0], wide, name.starts_with("s_bcnt0"));
                let res = if wide {
                    let (lo, hi) = self.unpack_u64(v);
                    let c0 = self.b.emit_res(OP_BIT_COUNT, u32_ty, &[lo]);
                    let c1 = self.b.emit_res(OP_BIT_COUNT, u32_ty, &[hi]);
                    self.b.emit_res(OP_I_ADD, u32_ty, &[c0, c1])
                } else {
                    self.b.emit_res(OP_BIT_COUNT, u32_ty, &[v])
                };
                self.write_sgpr_nz(dst_code, res, false);
            }
            "s_ff1_i32_b32" | "s_ff0_i32_b32" => {
                let v = self.read_op_not(&src[0], false, name == "s_ff0_i32_b32");
                let res = self.b.glsl(u32_ty, GLSL_FIND_I_LSB, &[v]);
                self.write_sgpr(dst_code, res);
            }
            // GFX12 requests a 64-lane subgroup for this wave size, so a ballot bit search sees the pair in one operation;
            // paired 32-lane host subgroups, and the wave plan's, would see the low word alone.
            "s_ff1_i32_b64" | "s_ff0_i32_b64" | "s_flbit_i32_b64"
                if self.wave64
                    && self.opts.stage == super::ShaderStage::Compute
                    && matches!(self.opts.target.gfx, super::HostGfx::Gfx10_3 | super::HostGfx::Gfx12)
                    && self.opts.target.wave64 == super::Wave64::Native
                    && !self.wave_halves =>
            {
                let v = self.read_op_not(&src[0], true, name == "s_ff0_i32_b64");
                let (lo, hi) = self.unpack_u64(v);
                let uvec4_ty = self.b.ty_uvec4();
                let bits = self.b.composite_construct(uvec4_ty, &[lo, hi, zero32, zero32]);
                self.b.add_capability(CAP_GROUP_NON_UNIFORM);
                self.b.add_capability(CAP_GROUP_NON_UNIFORM_BALLOT);
                let scope = self.b.const_u32(SCOPE_SUBGROUP);
                let find = if name == "s_flbit_i32_b64" {
                    OP_GROUP_NON_UNIFORM_BALLOT_FIND_MSB
                } else {
                    OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB
                };
                let at = self.b.emit_res(find, u32_ty, &[scope, bits]);
                let at = if name == "s_flbit_i32_b64" {
                    let c63 = self.b.const_u32(63);
                    self.b.emit_res(OP_I_SUB, u32_ty, &[c63, at])
                } else {
                    at
                };
                // No bit set: the find is undefined, the console's answer -1.
                let none = self.b.emit_res(OP_I_EQUAL, bool_ty, &[v, zero64]);
                let neg1 = self.b.const_u32(u32::MAX);
                let res = self.b.select(u32_ty, none, neg1, at);
                self.write_sgpr(dst_code, res);
            }
            "s_ff1_i32_b64" | "s_ff0_i32_b64" => {
                let v = self.read_op_not(&src[0], true, name == "s_ff0_i32_b64");
                let (lo, hi) = self.unpack_u64(v);
                let l0 = self.b.glsl(u32_ty, GLSL_FIND_I_LSB, &[lo]);
                let l1 = self.b.glsl(u32_ty, GLSL_FIND_I_LSB, &[hi]);
                let c32 = self.b.const_u32(32);
                let neg1 = self.b.const_u32(u32::MAX);
                let hi_is_none = self.b.emit_res(OP_I_EQUAL, bool_ty, &[l1, neg1]);
                let l1_plus = self.b.emit_res(OP_I_ADD, u32_ty, &[l1, c32]);
                let hi_res = self.b.select(u32_ty, hi_is_none, neg1, l1_plus);
                let lo_is_none = self.b.emit_res(OP_I_EQUAL, bool_ty, &[l0, neg1]);
                let res = self.b.select(u32_ty, lo_is_none, hi_res, l0);
                self.write_sgpr(dst_code, res);
            }
            "s_flbit_i32_b32" | "s_flbit_i32" => {
                let a = self.read_op_u32(&src[0]);
                let res = self.leading_zeros(a, name == "s_flbit_i32");
                self.write_sgpr(dst_code, res);
            }
            "s_flbit_i32_b64" | "s_flbit_i32_i64" => {
                let a = self.read_op_u64(&src[0]);
                let (lo, hi) = self.unpack_u64(a);
                let (lo, hi) = if name == "s_flbit_i32_i64" {
                    let c31 = self.b.const_u32(31);
                    let sign = self.b.emit_res(OP_SHIFT_RIGHT_ARITHMETIC, u32_ty, &[hi, c31]);
                    let hi_x = self.b.emit_res(OP_BITWISE_XOR, u32_ty, &[hi, sign]);
                    let lo_x = self.b.emit_res(OP_BITWISE_XOR, u32_ty, &[lo, sign]);
                    (lo_x, hi_x)
                } else {
                    (lo, hi)
                };
                let m_hi = self.b.glsl(u32_ty, GLSL_FIND_U_MSB, &[hi]);
                let m_lo = self.b.glsl(u32_ty, GLSL_FIND_U_MSB, &[lo]);
                let c31 = self.b.const_u32(31);
                let c63 = self.b.const_u32(63);
                let neg1 = self.b.const_u32(u32::MAX);
                let clz_hi = self.b.emit_res(OP_I_SUB, u32_ty, &[c31, m_hi]);
                let clz_lo = self.b.emit_res(OP_I_SUB, u32_ty, &[c63, m_lo]);
                let lo_none = self.b.emit_res(OP_I_EQUAL, bool_ty, &[m_lo, neg1]);
                let lo_res = self.b.select(u32_ty, lo_none, neg1, clz_lo);
                let hi_none = self.b.emit_res(OP_I_EQUAL, bool_ty, &[m_hi, neg1]);
                let res = self.b.select(u32_ty, hi_none, lo_res, clz_hi);
                self.write_sgpr(dst_code, res);
            }
            "s_brev_b32" => {
                let a = self.read_op_u32(&src[0]);
                let res = self.b.emit_res(OP_BIT_REVERSE, u32_ty, &[a]);
                self.write_sgpr(dst_code, res);
            }
            "s_brev_b64" => {
                let a = self.read_op_u64(&src[0]);
                let (lo, hi) = self.unpack_u64(a);
                let r_hi = self.b.emit_res(OP_BIT_REVERSE, u32_ty, &[lo]);
                let r_lo = self.b.emit_res(OP_BIT_REVERSE, u32_ty, &[hi]);
                let res = self.pack_u64(r_lo, r_hi);
                self.write_sgpr64(dst_code, res);
            }
            "s_sext_i32_i8" | "s_sext_i32_i16" => {
                let a = self.read_op_u32(&src[0]);
                let width = self.b.const_u32(if name == "s_sext_i32_i8" { 8 } else { 16 });
                let res = self
                    .b
                    .emit_res(OP_BITFIELD_S_EXTRACT, u32_ty, &[a, zero32, width]);
                self.write_sgpr(dst_code, res);
            }
            "s_bitreplicate_b64_b32" => {
                let a = self.read_op_u32(&src[0]);
                let mut acc = zero64;
                let one32 = self.b.const_u32(1);
                for i in 0..32u64 {
                    let sh = self.b.const_u32(i as u32);
                    let shifted = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[a, sh]);
                    let bit = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[shifted, one32]);
                    let is_set = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[bit, zero32]);
                    let pair = self.b.const_u64(3u64 << (2 * i));
                    let add = self.b.select(u64_ty, is_set, pair, zero64);
                    acc = self.b.emit_res(OP_BITWISE_OR, u64_ty, &[acc, add]);
                }
                self.write_sgpr64(dst_code, acc);
            }
            "s_pack_ll_b32_b16" | "s_pack_lh_b32_b16" | "s_pack_hh_b32_b16" => {
                let a = self.read_op_u32(&src[0]);
                let b = self.read_op_u32(&src[1]);
                let m16 = self.b.const_u32(0xFFFF);
                let c16 = self.b.const_u32(16);
                let lo = if name == "s_pack_hh_b32_b16" {
                    self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[a, c16])
                } else {
                    self.b.emit_res(OP_BITWISE_AND, u32_ty, &[a, m16])
                };
                let hi = if name == "s_pack_ll_b32_b16" {
                    self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[b, c16])
                } else {
                    let mask_hi = self.b.const_u32(0xFFFF_0000);
                    self.b.emit_res(OP_BITWISE_AND, u32_ty, &[b, mask_hi])
                };
                let res = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[lo, hi]);
                self.write_sgpr(dst_code, res);
            }

            "s_cmp_eq_i32" | "s_cmp_eq_u32" | "s_cmp_lg_i32" | "s_cmp_lg_u32" | "s_cmp_gt_i32"
            | "s_cmp_ge_i32" | "s_cmp_lt_i32" | "s_cmp_le_i32" | "s_cmp_gt_u32" | "s_cmp_ge_u32"
            | "s_cmp_lt_u32" | "s_cmp_le_u32" | "s_cmp_eq_u64" | "s_cmp_lg_u64" | "s_cmpk_eq_i32"
            | "s_cmpk_lg_i32" | "s_cmpk_gt_i32" | "s_cmpk_ge_i32" | "s_cmpk_lt_i32"
            | "s_cmpk_le_i32" | "s_cmpk_eq_u32" | "s_cmpk_lg_u32" | "s_cmpk_gt_u32"
            | "s_cmpk_ge_u32" | "s_cmpk_lt_u32" | "s_cmpk_le_u32" => {
                let loop_reg = self
                    .loop_xor
                    .filter(|&(at, _)| at == inst.offset && matches!(name, "s_cmp_eq_i32" | "s_cmp_eq_u32"));
                let rest = name.strip_prefix("s_cmpk_");
                let (a, b) = if let Some((_, reg)) = loop_reg {
                    (self.read_sgpr(reg), zero32)
                } else if let Some(rest) = rest {
                    let a = self.read_op_u32(&src[0]);
                    let k = if rest.ends_with("_i32") { simm } else { u32::from(imm.unwrap_or(0)) };
                    (a, self.b.const_u32(k))
                } else {
                    (self.read_op_w(&src[0], wide), self.read_op_w(&src[1], wide))
                };
                let (cond, kind) = rest.or_else(|| name.strip_prefix("s_cmp_")).unwrap_or(name).split_at(2);
                let op = int_compare(cond, kind == "_i32").expect("a listed scalar compare");
                let c = self.b.emit_res(op, bool_ty, &[a, b]);
                self.write_scc(c);
            }
            "s_bitcmp0_b32" | "s_bitcmp1_b32" | "s_bitcmp0_b64" | "s_bitcmp1_b64" => {
                let a = self.read_op_w(&src[0], wide);
                let bit_raw = self.read_op_u32(&src[1]);
                let bit = self.bit_index(bit_raw, wide);
                let sh = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, ty, &[a, bit]);
                let one = self.const_w(1, wide);
                let v = self.b.emit_res(OP_BITWISE_AND, ty, &[sh, one]);
                let op = if name.starts_with("s_bitcmp1") {
                    OP_I_NOT_EQUAL
                } else {
                    OP_I_EQUAL
                };
                let c = self.b.emit_res(op, bool_ty, &[v, zero]);
                self.write_scc(c);
            }

            "s_getpc_b64" | "s_swappc_b64" => {
                let pc = (inst.offset + 4) as u64;
                let v = self.b.const_u64(pc);
                self.write_sgpr64(dst_code, v);
                if name == "s_swappc_b64" {
                    self.invalidate_cache();
                }
            }
            "s_getreg_b32" => {
                self.write_sgpr(dst_code, zero32);
            }
            "s_setreg_imm32_b32" | "s_setreg_b32" => {
                let field = imm.unwrap_or(0);
                let (id, at, size) = (field & 0x3F, u32::from(field >> 6 & 0x1F), u32::from(field >> 11) + 1);
                if self.half_by_variable && id == 1 && at < 4 && at + size > 2 {
                    let bits = (2..4).filter(|&bit| bit >= at && bit < at + size);
                    let written = bits.clone().fold(0u32, |m, bit| m | 1 << (bit - 2));
                    let placed = (name == "s_setreg_b32").then(|| {
                        let value = self.read_op_u32(&src[0]);
                        let by = self.b.const_u32(at.abs_diff(2));
                        let shift = if at <= 2 { OP_SHIFT_RIGHT_LOGICAL } else { OP_SHIFT_LEFT_LOGICAL };
                        self.b.emit_res(shift, u32_ty, &[value, by])
                    });
                    let var = self.round_half_var();
                    let old = self.b.load(u32_ty, var);
                    let keep = self.b.const_u32(!written & 3);
                    let set = match placed {
                        Some(_) => self.b.const_u32(written),
                        None => {
                            let value = inst.words.get(1).copied().unwrap_or(0);
                            self.b.const_u32(bits.fold(0, |m, bit| m | (value >> (bit - at) & 1) << (bit - 2)))
                        }
                    };
                    let kept = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[old, keep]);
                    let set = match placed {
                        Some(placed) => self.b.emit_res(OP_BITWISE_AND, u32_ty, &[placed, set]),
                        None => set,
                    };
                    let new = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[kept, set]);
                    self.b.store(var, new);
                }
            }
            "s_version"
            | "s_waitcnt_vscnt"
            | "s_waitcnt_vmcnt"
            | "s_waitcnt_expcnt"
            | "s_waitcnt_lgkmcnt"
            | "s_subvector_loop_begin"
            | "s_subvector_loop_end"
            | "s_set_gpr_idx_idx"
            | "s_set_gpr_idx_on"
            | "s_set_gpr_idx_off"
            | "s_set_gpr_idx_mode" => {
            }
            _ => return Err(unsupported(inst, name)),
        }
        if let Some(halves) = propagated_bool {
            if self.w64.folded {
                self.keep_lane_bools(dst_code, halves);
            } else {
                self.lane_bool_cache.insert(dst_code, halves[0]);
            }
        }
        Ok(())
    }

    fn quads_with_a_lane(&mut self, mask: u32) -> u32 {
        let ty = self.b.ty_u32();
        let mut bits = mask;
        for shift in [1, 2] {
            let by = self.b.const_u32(shift);
            let next = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, ty, &[bits, by]);
            bits = self.b.emit_res(OP_BITWISE_OR, ty, &[bits, next]);
        }
        let first = self.b.const_u32(0x1111_1111);
        let all = self.b.const_u32(15);
        let bits = self.b.emit_res(OP_BITWISE_AND, ty, &[bits, first]);
        self.b.emit_res(OP_I_MUL, ty, &[bits, all])
    }

    fn lane_bool_op(&mut self, inst: &Instruction, kind: SaluBoolKind, src: &[Operand]) -> Result<u32, SpirvError> {
        let bool_ty = self.b.ty_bool();
        let can_use_exec_bit = self.can_use_exec_lane_bool();
        let resolve = |ctx: &mut Self, op: &Operand| -> Option<(u32, bool)> {
            match *op {
                Operand::Scalar { code, .. } if code == 126 && can_use_exec_bit => {
                    Some((ctx.exec_active(), true))
                }
                Operand::Scalar { code, .. } if code < 108 && (!ctx.wave64 || code < 107) => {
                    ctx.lane_bool_cache.get(&code).copied().map(|b| (b, true))
                }
                Operand::Const(128) | Operand::Literal(0) => {
                    Some((ctx.b.const_bool(false), false))
                }
                Operand::Const(193) => Some((ctx.b.const_bool(true), false)),
                Operand::Literal(u32::MAX) if !ctx.wave64 => {
                    Some((ctx.b.const_bool(true), false))
                }
                _ => None,
            }
        };
        let s0 = src.first().and_then(|o| resolve(self, o));
        let s1 = if kind.is_unary() {
            Some((0, false))
        } else {
            src.get(1).and_then(|o| resolve(self, o))
        };
        if let (Some((b0, u0)), Some((b1, u1))) = (s0, s1)
            && (u0 || u1)
        {
            let res_b = match kind {
                SaluBoolKind::Mov => b0,
                SaluBoolKind::Not => self.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[b0]),
                SaluBoolKind::And => self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[b0, b1]),
                SaluBoolKind::Or => self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[b0, b1]),
                SaluBoolKind::Xor => self.b.emit_res(OP_LOGICAL_NOT_EQUAL, bool_ty, &[b0, b1]),
                SaluBoolKind::AndN2 => {
                    let nb1 = self.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[b1]);
                    self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[b0, nb1])
                }
                SaluBoolKind::OrN2 => {
                    let nb1 = self.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[b1]);
                    self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[b0, nb1])
                }
                SaluBoolKind::Nand => {
                    let a = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[b0, b1]);
                    self.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[a])
                }
                SaluBoolKind::Nor => {
                    let o = self.b.emit_res(OP_LOGICAL_OR, bool_ty, &[b0, b1]);
                    self.b.emit_res(OP_LOGICAL_NOT, bool_ty, &[o])
                }
                SaluBoolKind::Xnor => self.b.emit_res(OP_LOGICAL_EQUAL, bool_ty, &[b0, b1]),
            };
            Ok(res_b)
        } else {
            Err(SpirvError::Lowering(format!(
                "planned lane-bool SALU op `{}` at +{:#x} missed cached operand(s)",
                inst.name().unwrap_or(""),
                inst.offset
            )))
        }
    }

    /// The 32-bit integer absolute value of `x`, which stays `i32::MIN` for `i32::MIN`, as `SAbs` and the card do.
    pub(super) fn abs_i32(&mut self, x: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        if !self.opts.target.abs_as_select {
            return self.b.glsl(u32_ty, GLSL_S_ABS, &[x]);
        }
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let negative = self.b.emit_res(OP_S_LESS_THAN, bool_ty, &[x, zero]);
        let negated = self.b.emit_res(OP_S_NEGATE, u32_ty, &[x]);
        self.b.select(u32_ty, negative, negated, x)
    }

    fn read_op_w(&mut self, op: &Operand, wide: bool) -> u32 {
        if wide { self.read_op_u64(op) } else { self.read_op_u32(op) }
    }

    fn read_op_not(&mut self, op: &Operand, wide: bool, invert: bool) -> u32 {
        let v = self.read_op_w(op, wide);
        if !invert {
            return v;
        }
        let ty = if wide { self.b.ty_u64() } else { self.b.ty_u32() };
        self.b.emit_res(OP_NOT, ty, &[v])
    }

    fn read_sgpr_w(&mut self, code: u8, wide: bool) -> u32 {
        if wide { self.read_sgpr64(code) } else { self.read_sgpr(code) }
    }

    fn write_sgpr_w(&mut self, code: u8, value: u32, wide: bool) {
        if wide {
            self.write_sgpr64(code, value);
        } else {
            self.write_sgpr(code, value);
        }
    }

    fn const_w(&mut self, value: u64, wide: bool) -> u32 {
        if wide { self.b.const_u64(value) } else { self.b.const_u32(value as u32) }
    }

    fn scc_nonzero(&mut self, value: u32, wide: bool) -> u32 {
        if wide {
            return self.scc_from_u64_nz(value);
        }
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[value, zero])
    }

    fn write_sgpr_nz(&mut self, code: u8, value: u32, wide: bool) {
        self.write_sgpr_w(code, value, wide);
        let nz = self.scc_nonzero(value, wide);
        self.write_scc(nz);
    }

    pub(super) fn carry_parts(&mut self, op: u32, a: u32, b: u32) -> (u32, u32) {
        let u32_ty = self.b.ty_u32();
        let carry_ty = self.b.ty_carry_result();
        let pair = self.b.emit_res(op, carry_ty, &[a, b]);
        let low = self.b.composite_extract(u32_ty, pair, 0);
        (low, self.b.composite_extract(u32_ty, pair, 1))
    }

    pub(super) fn carry_chain(
        &mut self,
        op: u32,
        a: u32,
        b: u32,
        carry_in: Option<u32>,
    ) -> (u32, u32) {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let carry_in = carry_in.map(|set| {
            let one = self.b.const_u32(1);
            let zero = self.b.const_u32(0);
            self.b.select(u32_ty, set, one, zero)
        });
        let (mut res, mut carry) = self.carry_parts(op, a, b);
        if let Some(carry_in) = carry_in {
            let (sum, second) = self.carry_parts(op, res, carry_in);
            res = sum;
            carry = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[carry, second]);
        }
        let zero = self.b.const_u32(0);
        (res, self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[carry, zero]))
    }

    pub(super) fn extended_hi(&mut self, op: u32, a: u32, b: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let carry_ty = self.b.ty_carry_result();
        let pair = self.b.emit_res(op, carry_ty, &[a, b]);
        self.b.composite_extract(u32_ty, pair, 1)
    }

    pub(super) fn bit_index(&mut self, raw: u32, wide: bool) -> u32 {
        let u32_ty = self.b.ty_u32();
        let mask = self.b.const_u32(if wide { 63 } else { 31 });
        self.b.emit_res(OP_BITWISE_AND, u32_ty, &[raw, mask])
    }

    pub(super) fn bitfield_mask(&mut self, w_raw: u32, o_raw: u32, wide: bool) -> u32 {
        let ty = if wide { self.b.ty_u64() } else { self.b.ty_u32() };
        let w = self.bit_index(w_raw, wide);
        let o = self.bit_index(o_raw, wide);
        let one = self.const_w(1, wide);
        let sh = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, ty, &[one, w]);
        let mask = self.b.emit_res(OP_I_SUB, ty, &[sh, one]);
        self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, ty, &[mask, o])
    }

    pub(super) fn leading_zeros(&mut self, a: u32, signed: bool) -> u32 {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let find = if signed { GLSL_FIND_S_MSB } else { GLSL_FIND_U_MSB };
        let msb = self.b.glsl(u32_ty, find, &[a]);
        let c31 = self.b.const_u32(31);
        let neg1 = self.b.const_u32(u32::MAX);
        let clz = self.b.emit_res(OP_I_SUB, u32_ty, &[c31, msb]);
        let is_none = self.b.emit_res(OP_I_EQUAL, bool_ty, &[msb, neg1]);
        self.b.select(u32_ty, is_none, neg1, clz)
    }

    pub(super) fn emit_logic(&mut self, name: &str, ty: u32, a: u32, b: u32) -> u32 {
        let (op, not_a, not_b, not_res) = match name[2..].split('_').next() {
            Some("and") => (OP_BITWISE_AND, false, false, false),
            Some("or") => (OP_BITWISE_OR, false, false, false),
            Some("xor") => (OP_BITWISE_XOR, false, false, false),
            Some("andn1") => (OP_BITWISE_AND, true, false, false),
            Some("orn1") => (OP_BITWISE_OR, true, false, false),
            Some("andn2") => (OP_BITWISE_AND, false, true, false),
            Some("orn2") => (OP_BITWISE_OR, false, true, false),
            Some("nand") => (OP_BITWISE_AND, false, false, true),
            Some("nor") => (OP_BITWISE_OR, false, false, true),
            _ => (OP_BITWISE_XOR, false, false, true),
        };
        let a = if not_a { self.b.emit_res(OP_NOT, ty, &[a]) } else { a };
        let b = if not_b { self.b.emit_res(OP_NOT, ty, &[b]) } else { b };
        let res = self.b.emit_res(op, ty, &[a, b]);
        if not_res { self.b.emit_res(OP_NOT, ty, &[res]) } else { res }
    }

    pub(crate) fn lower_sopp(
        &mut self,
        inst: &Instruction,
        name: &str,
        imm: u16,
    ) -> Result<(), SpirvError> {
        match name {
            "s_round_mode" if !self.half_by_variable => {}
            "s_round_mode" => {
                let var = self.round_half_var();
                let mode = self.b.const_u32(u32::from(imm >> 2 & 3));
                self.b.store(var, mode);
            }
            "s_barrier" if self.barriers_left_out.contains(&inst.offset) => {}
            "s_barrier" => {
                assert!(
                    self.w64_hoist.is_none(),
                    "s_barrier inside a UniformW64Plan HoistedYieldIf arm"
                );
                self.w64_lds_written = false;
                self.w64_lds_read = false;
                if self.w64.coop.is_some() {
                    self.coop_yield(true);
                } else {
                    let wg = self.b.const_u32(SCOPE_WORKGROUP);
                    let sem = self
                        .b
                        .const_u32(MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_WORKGROUP_MEMORY | self.resource_barrier_memory);
                    self.b.emit(OP_CONTROL_BARRIER, &[wg, wg, sem]);
                }
            }
            "s_sendmsg" | "s_sendmsghalt" => {
                let msg = imm & 0xF;
                if msg == 9 || msg == 10 {
                    self.emit_mesh_set_outputs();
                } else if msg == 2 && self.opts.stage == super::ShaderStage::Geometry {
                    let op = (imm >> 4) & 3;
                    if op == 2 || op == 3 {
                        self.b.emit(OP_EMIT_VERTEX, &[]);
                    }
                    if op == 1 || op == 3 {
                        self.b.emit(OP_END_PRIMITIVE, &[]);
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub(super) fn arena_scalar_words(&mut self, base_va: u32, total: u32, limit: u32, dwords: u8) -> Vec<u32> {
        let u32_ty = self.b.ty_u32();
        let u64_ty = self.b.ty_u64();
        let bool_ty = self.b.ty_bool();
        let zero = self.b.const_u32(0);
        let zero64 = self.b.const_u64(0);
        let dword = self.b.const_u64(4);
        let (arena, arena_size) = self.arena_and_size();
        let last_base = self.b.emit_res(OP_I_SUB, u64_ty, &[arena_size, dword]);
        let in_arena = self.b.emit_res(OP_U_LESS_THAN_EQUAL, bool_ty, &[base_va, last_base]);
        let room = self.b.emit_res(OP_I_SUB, u64_ty, &[arena_size, base_va]);
        let avail = self.b.select(u64_ty, in_arena, room, zero64);
        let valid_limit = self.b.glsl(u64_ty, GLSL_U_MIN, &[limit, avail]);
        let base_off = self.b.select(u64_ty, in_arena, base_va, zero64);
        let read_only = self.scalar_cache_only && !self.coherent;
        if read_only && self.nvk_bounded_loads() {
            return self.nvk_bounded_words(base_off, total, valid_limit, usize::from(dwords));
        }
        let tag = if read_only { 4 | READ_ONLY_BLOCK } else { 4 };
        let mut vals = Vec::with_capacity(usize::from(dwords));
        if self.opts.target.nvidia_shapes {
            for (k, n) in Self::word_chunks(usize::from(dwords)) {
                let ends: Vec<u32> = (k..k + n)
                    .map(|k| {
                        let end = self.b.const_u64(4 * (k as u64 + 1));
                        self.b.emit_res(OP_I_ADD, u64_ty, &[total, end])
                    })
                    .collect();
                let valid: Vec<u32> =
                    ends.into_iter().map(|end| self.b.emit_res(OP_U_LESS_THAN_EQUAL, bool_ty, &[end, valid_limit])).collect();
                let off = if k == 0 {
                    total
                } else {
                    let delta = self.b.const_u64(4 * k as u64);
                    self.b.emit_res(OP_I_ADD, u64_ty, &[total, delta])
                };
                let off = self.b.emit_res(OP_I_ADD, u64_ty, &[base_off, off]);
                let off = self.vector_load_address(off, n, valid[0], arena_size, zero64);
                let at = self.b.emit_res(OP_I_ADD, u64_ty, &[arena, off]);
                let words = self.load_word_chunks(at, n, tag, read_only);
                vals.extend(words.into_iter().zip(valid).map(|(word, valid)| self.b.select(u32_ty, valid, word, zero)));
            }
            return vals;
        }
        for k in 0..u64::from(dwords) {
            let off = if k == 0 {
                total
            } else {
                let delta = self.b.const_u64(4 * k);
                self.b.emit_res(OP_I_ADD, u64_ty, &[total, delta])
            };
            let end = self.b.emit_res(OP_I_ADD, u64_ty, &[off, dword]);
            let valid = self.b.emit_res(OP_U_LESS_THAN_EQUAL, bool_ty, &[end, valid_limit]);
            let off_from_arena = self.b.emit_res(OP_I_ADD, u64_ty, &[base_off, off]);
            let clamped_off = self.b.select(u64_ty, valid, off_from_arena, base_off);
            let at = self.b.emit_res(OP_I_ADD, u64_ty, &[arena, clamped_off]);
            let ptr = self.card_ptr(at, u32_ty, tag);
            let raw = if read_only {
                self.b.load_aligned(u32_ty, ptr, 4)
            } else {
                self.memory_load(u32_ty, ptr, 4)
            };
            vals.push(self.b.select(u32_ty, valid, raw, zero));
        }
        vals
    }

    pub(super) fn draw_word(&mut self, index: u32) -> u32 {
        let u32_ty = self.b.ty_u32();
        let pc = self.b.push_constants_var();
        self.b.add_interface_var(pc);
        let ptr_ty = self.b.ty_ptr(SC_PUSH_CONSTANT, u32_ty);
        let zero = self.b.const_u32(0);
        let at = self.b.const_u32(index);
        let ptr = self.b.access_chain(ptr_ty, pc, &[zero, at]);
        self.b.load(u32_ty, ptr)
    }

    pub(crate) fn lower_smem(
        &mut self,
        inst: &Instruction,
        name: &str,
        data: Option<Operand>,
        base: Operand,
        offset: i32,
        soffset: Operand,
    ) -> Result<(), SpirvError> {
        if matches!(
            name,
            "s_gl1_inv" | "s_dcache_inv" | "s_dcache_wb" | "s_atc_probe" | "s_atc_probe_buffer"
        ) || name.starts_with("s_dcache_discard")
        {
            return Ok(());
        }
        if matches!(name, "s_memtime" | "s_memrealtime") {
            if let Some(Operand::Scalar { code, .. }) = data {
                self.b.add_capability(CAP_SHADER_CLOCK_KHR);
                self.b.add_extension("SPV_KHR_shader_clock");
                let scope = self.b.const_u32(if name == "s_memtime" {
                    SCOPE_SUBGROUP
                } else {
                    SCOPE_DEVICE
                });
                let u64_ty = self.b.ty_u64();
                let clock = self.b.emit_res(OP_READ_CLOCK_KHR, u64_ty, &[scope]);
                self.write_sgpr64(code, clock);
            }
            return Ok(());
        }

        let Some(Operand::Scalar { code: dst_code, dwords }) = data else {
            return Ok(());
        };
        let u32_ty = self.b.ty_u32();
        let u64_ty = self.b.ty_u64();
        let bool_ty = self.b.ty_bool();

        if name.starts_with("s_buffer_") {
            if name.starts_with("s_buffer_load_dword")
                && let Some(words) = self.root_scalar_words(inst, soffset, offset, dwords)
            {
                self.write_loaded(inst.offset, dst_code, words);
                return Ok(());
            }
            if name.starts_with("s_buffer_load_dword")
                && let Operand::Scalar { code, .. } = base
                && self.opts.null_window()
                && self.opts.mesh_offset.and_then(|o| o.delta(inst.offset, offset)).is_none()
            {
                let words = [0, 1, 2].map(|k| self.read_sgpr(code.saturating_add(k)));
                if let Some(words) = self.guarded_scalar_words(inst.offset, words, &soffset, offset, dwords) {
                    self.write_loaded(inst.offset, dst_code, words);
                    return Ok(());
                }
            }
            if name.starts_with("s_buffer_load_dword")
                && let Some(&slot) = self.table_cbv.buffer_loads.get(&inst.offset)
                && let Some(words) = self.load_table_cbv_words(slot, (offset as u32) & !3, dwords)
            {
                self.write_loaded(inst.offset, dst_code, words);
                return Ok(());
            }

            let Operand::Scalar { code: rsrc_code, .. } = base else {
                return Err(unsupported(inst, name));
            };

            let is_store = name.starts_with("s_buffer_store_");
            let is_atomic = name.starts_with("s_buffer_atomic_");

            if is_store || is_atomic {
                let soff = self.read_op_u32(&soffset);
                let imm_off = self.b.const_u32(offset as u32);
                let total_off_32 = self.b.emit_res(OP_I_ADD, u32_ty, &[soff, imm_off]);
                let [w0, w1, num_records] =
                    [0, 1, 2].map(|k| self.read_sgpr(rsrc_code.saturating_add(k)));
                let mask16 = self.b.const_u32(0xFFFF);
                let hi16 = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[w1, mask16]);
                let base_va = self.pack_u64(w0, hi16);

                if is_atomic {
                    let off64 = self.b.emit_res(OP_U_CONVERT, u64_ty, &[total_off_32]);
                    let addr = self.b.emit_res(OP_I_ADD, u64_ty, &[base_va, off64]);
                    self.lower_smem_atomic(name, dst_code, addr, dwords)?;
                    return Ok(());
                }

                let c16 = self.b.const_u32(16);
                let mask14 = self.b.const_u32(0x3FFF);
                let stride_sh = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[w1, c16]);
                let stride = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[stride_sh, mask14]);
                let zero32 = self.b.const_u32(0);
                let unstrided = self.b.emit_res(OP_I_EQUAL, bool_ty, &[stride, zero32]);
                let wide_ty = self.b.ty_carry_result();
                let scaled = self.b.emit_res(OP_U_MUL_EXTENDED, wide_ty, &[num_records, stride]);
                let scaled_lo = self.b.composite_extract(u32_ty, scaled, 0);
                let scaled_hi = self.b.composite_extract(u32_ty, scaled, 1);
                let limit = self.b.select(u32_ty, unstrided, num_records, scaled_lo);
                let huge = self.b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[scaled_hi, zero32]);
                let below = |ctx: &mut Self, off: u32| -> u32 {
                    let lt = ctx.b.emit_res(OP_U_LESS_THAN, bool_ty, &[off, limit]);
                    ctx.b.emit_res(OP_LOGICAL_OR, bool_ty, &[huge, lt])
                };
                for k in 0..dwords {
                    let val = self.read_sgpr(dst_code.saturating_add(k));
                    let k_off = self.b.const_u32(u32::from(k) * 4);
                    let off = self.b.emit_res(OP_I_ADD, u32_ty, &[total_off_32, k_off]);
                    let off64 = self.b.emit_res(OP_U_CONVERT, u64_ty, &[off]);
                    let addr = self.b.emit_res(OP_I_ADD, u64_ty, &[base_va, off64]);
                    let in_bounds = below(self, off);
                    let then_lbl = self.b.alloc_id();
                    let merge_lbl = self.b.alloc_id();
                    self.b.selection_merge(merge_lbl);
                    self.b.branch_cond(in_bounds, then_lbl, merge_lbl);
                    self.b.label(then_lbl);
                    self.phys_store_u32(addr, val);
                    self.b.branch(merge_lbl);
                    self.b.label(merge_lbl);
                    self.invalidate_cache();
                }
                return Ok(());
            }

            let mut card = Vec::new();
            let texture = self.tsharps.loads.contains_key(&inst.offset);
            if self.native_buffers() {
                let [w0, w1, num_records] =
                    [0, 1, 2].map(|k| self.read_sgpr(rsrc_code.saturating_add(k)));
                let zero = self.b.const_u32(0);
                let const_soff = match soffset {
                    Operand::Const(125) | Operand::Scalar { code: 125, .. } => Some(0u32),
                    Operand::Const(c) => super::lower::inline_const(c),
                    Operand::Literal(v) => Some(v),
                    _ => None,
                };
                let imm_aligned = (offset as u32) & !3;
                let small_imm = offset >= 0 && imm_aligned <= 0x00FF_FFC0;
                let (desc, dynamic_soff, base_off) = if let Some(s) = const_soff
                    && offset >= 0
                    && let Some(total_const) = (s & !3).checked_add(imm_aligned)
                    && total_const <= 0x00FF_FFC0
                {
                    (self.native_scalar_vsharp(w0, w1, num_records), None, total_const)
                } else {
                    let soff = self.read_op_u32(&soffset);
                    let aligned = self.b.const_u32(!3);
                    let soff_dwords = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[soff, aligned]);
                    if small_imm {
                        // The card bounds soffset + offset against the title's V# as the console does
                        // (vk::instructions::scalar_buffer_loads_end_where_the_console_bounds_them).
                        (self.native_scalar_vsharp(w0, w1, num_records), Some(soff_dwords), imm_aligned)
                    } else {
                        let vsharp = self.decode_sbuffer_vsharp([w0, w1, num_records]);
                        let (start_lo, start_hi, records) =
                            self.scalar_window_in_halves(vsharp, soff_dwords, imm_aligned);
                        (self.native_scalar_vsharp(start_lo, start_hi, records), None, 0)
                    }
                };
                let mut flags = RAW_DESC_DIM_BUFFER | RAW_DESC_FLAG_SCALAR;
                if self.coherent {
                    flags |= RAW_DESC_FLAG_COHERENT;
                }
                let share_offset = dwords >= 8
                    && !self.coherent
                    && self.opts.native_rdna2_or_3()
                    && matches!(self.opts.stage, super::ShaderStage::Mesh | super::ShaderStage::Pixel);
                for first in (0..usize::from(dwords)).step_by(4) {
                    let n = (usize::from(dwords) - first).min(4);
                    // The console's scalar loads are 1, 2, 4, 8 or 16 dwords; three in one load is GFX12-only,
                    // and the driver's compiler makes it four on an older host, reading a dword past what was asked.
                    debug_assert!(n != 3, "a scalar buffer load of three dwords");
                    let at = base_off + 4 * first as u32;
                    let (off, base) = match dynamic_soff {
                        Some(soff) => (soff, at),
                        None if share_offset => (self.b.const_u32(base_off), 4 * first as u32),
                        None => (self.b.const_u32(at), 0),
                    };
                    let n = if n == 4 && !texture && !self.coherent && self.scalar_triples.contains(&(inst.offset, first)) {
                        3
                    } else {
                        n
                    };
                    let loaded = self.native_load(flags, desc, [zero, off, zero], base, n);
                    if texture || self.opts.card_check.is_some() {
                        card.extend(loaded);
                        continue;
                    }
                    for (k, v) in loaded.into_iter().enumerate() {
                        self.write_sgpr(dst_code.saturating_add((first + k) as u8), v);
                    }
                }
                if self.opts.card_check.is_none() {
                    if texture {
                        self.write_loaded(inst.offset, dst_code, card);
                    }
                    return Ok(());
                }
            }

            let soff = self.read_op_u32(&soffset);
            let dynamic = self.opts.mesh_offset.and_then(|o| o.delta(inst.offset, offset));
            let imm_off = if let Some(delta) = dynamic {
                let first = self.draw_word(super::MESH_OFFSET);
                if delta == 0 {
                    first
                } else {
                    let add = self.b.const_u32(delta);
                    self.b.emit_res(OP_I_ADD, u32_ty, &[first, add])
                }
            } else {
                self.b.const_u32(offset as u32)
            };
            let total_off_32 = self.b.emit_res(OP_I_ADD, u32_ty, &[soff, imm_off]);
            let [w0, w1, num_records] =
                [0, 1, 2].map(|k| self.read_sgpr(rsrc_code.saturating_add(k)));
            let vsharp = self.decode_sbuffer_vsharp([w0, w1, num_records]);
            let aligned = self.b.const_u32(!3);
            let base_va = self.pack_u64(vsharp.base_lo, vsharp.hi16);
            let soff_dwords = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[soff, aligned]);
            let soff64 = self.b.emit_res(OP_U_CONVERT, u64_ty, &[soff_dwords]);
            let imm = if dynamic.is_some() {
                self.b.emit_res(OP_U_CONVERT, u64_ty, &[imm_off])
            } else {
                self.b.const_u64(u64::from(offset as u32 & !3))
            };
            let total = self.b.emit_res(OP_I_ADD, u64_ty, &[soff64, imm]);
            let bytes = self.b.emit_res(OP_U_CONVERT, u64_ty, &[num_records]);
            let limit = match self.table_views.buffers.get(&inst.offset).and_then(|binding| binding.view.stride()) {
                Some(0) => bytes,
                Some(stride) => {
                    let step = self.b.const_u64(u64::from(stride));
                    self.b.emit_res(OP_I_MUL, u64_ty, &[bytes, step])
                }
                None => {
                    let strided_bytes = self.pack_u64(vsharp.scaled_lo, vsharp.scaled_hi);
                    self.b.select(u64_ty, vsharp.unstrided, bytes, strided_bytes)
                }
            };
            let dword = self.b.const_u64(4);
            let offset_at = |ctx: &mut Self, k: u8| -> (u32, u32) {
                let delta = ctx.b.const_u64(4 * u64::from(k));
                let off = ctx.b.emit_res(OP_I_ADD, u64_ty, &[total, delta]);
                let addr = ctx.b.emit_res(OP_I_ADD, u64_ty, &[base_va, off]);
                (off, addr)
            };
            let below = |ctx: &mut Self, off: u32| -> u32 {
                let end = ctx.b.emit_res(OP_I_ADD, u64_ty, &[off, dword]);
                ctx.b.emit_res(OP_U_LESS_THAN_EQUAL, bool_ty, &[end, limit])
            };

            let zero = self.b.const_u32(0);
            let mut full: Vec<u32> = if self.reads_cannot_fault() {
                self.arena_scalar_words(base_va, total, limit, dwords)
            } else if self.code_space {
                let (first_off, first) = offset_at(self, 0);
                let nowhere = self.b.const_u64(0);
                let mut vals = Vec::with_capacity(usize::from(dwords));
                for k in 0..dwords {
                    let (off, addr) = if k == 0 { (first_off, first) } else { offset_at(self, k) };
                    let in_bounds = below(self, off);
                    let at = self.b.select(u64_ty, in_bounds, addr, nowhere);
                    let value = self.scalar_load_u32(at);
                    vals.push(self.b.select(u32_ty, in_bounds, value, zero));
                }
                vals
            } else {
                let (first_off, first) = offset_at(self, 0);
                let wide = if dwords > 1 {
                    let (last_off, _) = offset_at(self, dwords - 1);
                    let whole = below(self, last_off);
                    let wide_lbl = self.b.alloc_id();
                    let parts_lbl = self.b.alloc_id();
                    let done_lbl = self.b.alloc_id();
                    self.b.selection_merge(done_lbl);
                    self.b.branch_cond(whole, wide_lbl, parts_lbl);
                    self.b.label(wide_lbl);
                    self.invalidate_cache();
                    let wide_vals = self.load_words(first, usize::from(dwords), true);
                    let wide_end = self.b.current_label();
                    self.b.branch(done_lbl);
                    self.b.label(parts_lbl);
                    self.invalidate_cache();
                    Some((done_lbl, wide_end, wide_vals))
                } else {
                    None
                };
                let mut part_vals = Vec::with_capacity(usize::from(dwords));
                for k in 0..dwords {
                    let (off, addr) = if k == 0 { (first_off, first) } else { offset_at(self, k) };
                    let in_bounds = below(self, off);
                    let before_lbl = self.b.current_label();
                    let then_lbl = self.b.alloc_id();
                    let next_lbl = self.b.alloc_id();
                    self.b.selection_merge(next_lbl);
                    self.b.branch_cond(in_bounds, then_lbl, next_lbl);
                    self.b.label(then_lbl);
                    let v = self.scalar_load_u32(addr);
                    let then_end = self.b.current_label();
                    self.b.branch(next_lbl);
                    self.b.label(next_lbl);
                    part_vals.push(self.b.phi(u32_ty, &[(v, then_end), (zero, before_lbl)]));
                }
                if let Some((done_lbl, wide_end, wide_vals)) = wide {
                    let parts_end = self.b.current_label();
                    self.b.branch(done_lbl);
                    self.b.label(done_lbl);
                    self.invalidate_cache();
                    wide_vals
                        .iter()
                        .zip(&part_vals)
                        .map(|(&wv, &pv)| self.b.phi(u32_ty, &[(wv, wide_end), (pv, parts_end)]))
                        .collect()
                } else {
                    self.invalidate_cache();
                    part_vals
                }
            };
            if let Some(ring) = self.opts.card_check
                && !card.is_empty()
            {
                self.b.add_capability(CAP_GROUP_NON_UNIFORM);
                let scope = self.b.const_u32(SCOPE_SUBGROUP);
                let elected = self.b.emit_res(OP_GROUP_NON_UNIFORM_ELECT, bool_ty, &[scope]);
                let w3 = self.read_sgpr(rsrc_code.saturating_add(3));
                let zero = self.b.const_u32(0);
                let fields = [inst.offset as u32, zero, total_off_32, super::CARD_CHECK_SCALAR_LOAD];
                self.card_check_differ(ring, &card, &full, elected, fields, [w0, w1, num_records, w3]);
                if self.opts.card_check_takes {
                    full = card;
                }
            }
            self.write_loaded(inst.offset, dst_code, full);
            return Ok(());
        }

        let soff = self.read_op_u32(&soffset);
        let base_va = self.read_op_u64(&base);
        let (base_va, soff, offset) = if name.starts_with("s_load_dword") {
            let align_offset = self.b.const_u32(!3);
            (
                self.scalar_load_base(base_va),
                self.b.emit_res(OP_BITWISE_AND, u32_ty, &[soff, align_offset]),
                offset & !3,
            )
        } else {
            (base_va, soff, offset)
        };
        let soff64 = self.b.emit_res(OP_U_CONVERT, u64_ty, &[soff]);
        let addr0 = self.b.emit_res(OP_I_ADD, u64_ty, &[base_va, soff64]);
        let mut subtracted_from = None;
        let mut more = None;
        let imm64 = if let Some((site, value)) = self.selected_addend
            && site == inst.offset
        {
            more = Some(value);
            self.b.emit_res(OP_U_CONVERT, u64_ty, &[value])
        } else if let Some(shift) = self.opts.pixel_offsets.and_then(|o| o.shift(inst, offset)) {
            let word = self.draw_word(super::PIXEL_OFFSETS);
            let start = self.b.const_u32(shift);
            let width = self.b.const_u32(4);
            let slot = self.b.emit_res(OP_BITFIELD_U_EXTRACT, u32_ty, &[word, start, width]);
            let five = self.b.const_u32(5);
            let bytes = self.b.emit_res(OP_SHIFT_LEFT_LOGICAL, u32_ty, &[slot, five]);
            more = Some(bytes);
            self.b.emit_res(OP_U_CONVERT, u64_ty, &[bytes])
        } else {
            subtracted_from = (offset < 0).then_some(addr0);
            self.b.const_u64(i64::from(offset) as u64)
        };
        let addr_base = self.b.emit_res(OP_I_ADD, u64_ty, &[addr0, imm64]);

        if name.starts_with("s_atomic_") {
            self.lower_smem_atomic(name, dst_code, addr_base, dwords)?;
        } else if name.starts_with("s_store_") {
            let vals: Vec<u32> = (0..dwords).map(|k| self.read_sgpr(dst_code.saturating_add(k))).collect();
            self.store_words(addr_base, &vals);
        } else {
            if self.mirror.tags.loads.contains_key(&inst.offset) {
                let table = self.read_table(&base);
                let from = self.read_op_u32(&soffset);
                let bytes = if more.is_some() { 0 } else { i64::from(offset) };
                let parts = [Some(table), Some(from), more].into_iter().flatten().collect::<smallvec::SmallVec<[u32; 3]>>();
                self.tag_load(inst.offset, &parts, bytes);
            }
            let plain = subtracted_from.is_none()
                && self.selected_addend.is_none_or(|(site, _)| site != inst.offset)
                && self.opts.pixel_offsets.and_then(|o| o.shift(inst, offset)).is_none();
            let replaced = self.holds_only_views(inst.offset, dwords);
            let guarded = if plain && !replaced && !self.mirrored_load(inst.offset) && name.starts_with("s_load_dword") {
                self.guarded_pointer_words(inst.offset, &base, [addr0, addr_base], offset, &soffset, dwords, false)
            } else {
                None
            };
            let mut words = if replaced {
                vec![self.b.const_u32(0); usize::from(dwords)]
            } else if self.mirrored_load(inst.offset) {
                let table = self.read_table(&base);
                let from = self.read_op_u32(&soffset);
                let bytes = if more.is_some() { 0 } else { i64::from(offset) };
                let parts = [Some(table), Some(from), more].into_iter().flatten().collect::<smallvec::SmallVec<[u32; 3]>>();
                self.mirrored_words(inst.offset, &parts, bytes, addr_base, dwords, subtracted_from)
            } else if let Some(words) = guarded {
                words
            } else if let Some(words) = self.root_table_words(inst, dwords) {
                words
            } else if subtracted_from.is_none() && !self.coherent && self.descriptor_loads.contains(&inst.offset) && self.windowed() {
                self.window_descriptors(addr_base, usize::from(dwords))
            } else {
                self.direct_scalar_words(addr_base, usize::from(dwords), subtracted_from)
            };
            let pointer = super::mirror::buffers::Pointer {
                site: inst.offset,
                base: &base,
                start: addr0,
                address: addr_base,
                offset,
                soffset: &soffset,
                subtracted_from,
                plain,
            };
            self.place_views(&pointer, &mut words);
            let cells = self.cells_of(inst.offset);
            for view in (0..2).filter(|view| cells >> view & 1 != 0) {
                let near = usize::from(view) * 8 + 4;
                let tail = match words.get(near..near + 3) {
                    Some(tail) => tail.to_vec(),
                    None => self.root_view_tail(inst, view).unwrap_or_else(|| {
                        let at = self.word_address(addr_base, near);
                        self.direct_scalar_words(at, 4, None)
                    }),
                };
                self.hold_cell(inst.offset, view, [tail[0], tail[1], tail[2]]);
            }
            self.loaded_tsharps(inst.offset, dst_code, &mut words);
            for (k, val) in words.iter().copied().enumerate() {
                let reg = dst_code.saturating_add(k as u8);
                self.write_sgpr(reg, val);
                self.vertex_sgpr_loaded_word(reg, addr_base, k);
            }
            if let Some(&slot) = self.table_cbv.desc_loads.get(&inst.offset) {
                self.store_table_cbv(slot, &words);
            }
        }
        Ok(())
    }

    pub(super) fn direct_scalar_words(&mut self, address: u32, count: usize, subtracted_from: Option<u32>) -> Vec<u32> {
        let Some(base) = subtracted_from else {
            return self.load_words(address, count, true);
        };
        let bool_ty = self.b.ty_bool();
        let valid = self.b.emit_res(OP_U_LESS_THAN, bool_ty, &[address, base]);
        let before = self.b.current_label();
        let end = self.open_if(valid);
        let words = self.load_words(address, count, true);
        let read = self.b.current_label();
        self.close_if(end);
        let ty = self.b.ty_u32();
        let zero = self.b.const_u32(0);
        words.into_iter().map(|word| self.b.phi(ty, &[(word, read), (zero, before)])).collect()
    }

    fn write_loaded(&mut self, site: usize, dst: u8, mut words: Vec<u32>) {
        self.loaded_tsharps(site, dst, &mut words);
        for (k, value) in words.into_iter().enumerate() {
            self.write_sgpr(dst.saturating_add(k as u8), value);
        }
    }

    pub(crate) fn decode_sbuffer_vsharp(&mut self, vkey: [u32; 3]) -> CachedSBufferVSharp {
        if let Some(&cached) = self.sbuffer_vsharp_cache.get(&vkey) {
            return cached;
        }
        let [w0, w1, num_records] = vkey;
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let aligned = self.b.const_u32(!3);
        let mask16 = self.b.const_u32(0xFFFF);
        let c16 = self.b.const_u32(16);
        let mask14 = self.b.const_u32(0x3FFF);
        let zero32 = self.b.const_u32(0);
        let base_lo = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[w0, aligned]);
        let hi16 = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[w1, mask16]);
        let stride_sh = self.b.emit_res(OP_SHIFT_RIGHT_LOGICAL, u32_ty, &[w1, c16]);
        let stride = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[stride_sh, mask14]);
        let unstrided = self.b.emit_res(OP_I_EQUAL, bool_ty, &[stride, zero32]);
        let wide_ty = self.b.ty_carry_result();
        let scaled = self.b.emit_res(OP_U_MUL_EXTENDED, wide_ty, &[num_records, stride]);
        let scaled_lo = self.b.composite_extract(u32_ty, scaled, 0);
        let scaled_hi = self.b.composite_extract(u32_ty, scaled, 1);
        let limit_lo = self.b.select(u32_ty, unstrided, num_records, scaled_lo);
        let entry = CachedSBufferVSharp {
            base_lo,
            hi16,
            unstrided,
            scaled_lo,
            scaled_hi,
            limit_lo,
        };
        self.sbuffer_vsharp_cache.insert(vkey, entry);
        entry
    }

    /// The title's first three V# words, stride included: the card bounds a scalar load by
    /// NUM_RECORDS strides as the console does.
    pub(crate) fn native_scalar_vsharp(&mut self, w0: u32, w1: u32, records: u32) -> u32 {
        let known = KnownModes { oob_select: Some(3), ..KnownModes::default() };
        let raw = self.b.const_u32(3 << 28);
        self.native_raw_vsharp([w0, w1, records, raw], false, known, false)
    }

    fn scalar_window_in_halves(&mut self, vsharp: CachedSBufferVSharp, soff: u32, imm: u32) -> (u32, u32, u32) {
        let u32_ty = self.b.ty_u32();
        let bool_ty = self.b.ty_bool();
        let carry_ty = self.b.ty_carry_result();
        let zero = self.b.const_u32(0);
        let imm = self.b.const_u32(imm);
        let total = self.b.emit_res(OP_I_ADD_CARRY, carry_ty, &[soff, imm]);
        let total_lo = self.b.composite_extract(u32_ty, total, 0);
        let total_hi = self.b.composite_extract(u32_ty, total, 1);
        let start = self.b.emit_res(OP_I_ADD_CARRY, carry_ty, &[vsharp.base_lo, total_lo]);
        let start_lo = self.b.composite_extract(u32_ty, start, 0);
        let carry = self.b.composite_extract(u32_ty, start, 1);
        let start_hi = self.b.emit_res(OP_I_ADD, u32_ty, &[vsharp.hi16, total_hi]);
        let start_hi = self.b.emit_res(OP_I_ADD, u32_ty, &[start_hi, carry]);
        let mask16 = self.b.const_u32(0xFFFF);
        let start_hi = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[start_hi, mask16]);
        let left = self.b.emit_res(OP_I_SUB_BORROW, carry_ty, &[vsharp.limit_lo, total_lo]);
        let left_lo = self.b.composite_extract(u32_ty, left, 0);
        let borrow = self.b.composite_extract(u32_ty, left, 1);
        let left_hi = self.b.emit_res(OP_I_SUB, u32_ty, &[vsharp.scaled_hi, total_hi]);
        let left_hi = self.b.emit_res(OP_I_SUB, u32_ty, &[left_hi, borrow]);
        let dword_mask = self.b.const_u32(!3);
        let left_lo = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[left_lo, dword_mask]);
        let below = self.b.emit_res(OP_I_EQUAL, bool_ty, &[left_hi, zero]);
        let left = self.b.select(u32_ty, below, left_lo, zero);
        let wide = self.b.emit_res(OP_S_GREATER_THAN, bool_ty, &[left_hi, zero]);
        let most = self.b.const_u32(0xFFFF_FFFC);
        (start_lo, start_hi, self.b.select(u32_ty, wide, most, left))
    }

    fn lower_smem_atomic(
        &mut self,
        name: &str,
        dst_code: u8,
        addr: u32,
        dwords: u8,
    ) -> Result<(), SpirvError> {
        let is_64 = name.ends_with("_x2") || dwords >= 2 && !name.contains("cmpswap");
        let scope = self.b.const_u32(SCOPE_DEVICE);
        let sem = self.b.const_u32(MEM_SEM_NONE);
        if is_64 {
            self.b.add_capability(CAP_INT64_ATOMICS);
        }
        let ty = if is_64 { self.b.ty_u64() } else { self.b.ty_u32() };
        let ptr = self.phys_ptr(addr, ty, if is_64 { 8 } else { 4 });
        let val = self.read_sgpr_w(dst_code, is_64);
        let res = if name.contains("cmpswap") && !is_64 {
            let cmp = self.read_sgpr(dst_code.saturating_add(1));
            self.b.emit_res(OP_ATOMIC_COMPARE_EXCHANGE, ty, &[ptr, scope, sem, sem, val, cmp])
        } else {
            self.b.emit_res(atomic_op_from_name(name), ty, &[ptr, scope, sem, val])
        };
        self.write_sgpr_w(dst_code, res, is_64);
        Ok(())
    }
}

pub(crate) fn atomic_op_from_name(name: &str) -> u32 {
    if name.contains("_swap") {
        OP_ATOMIC_EXCHANGE
    } else if name.contains("_add") {
        OP_ATOMIC_I_ADD
    } else if name.contains("_sub") {
        OP_ATOMIC_I_SUB
    } else if name.contains("_smin") || name.contains("_min_i") {
        OP_ATOMIC_S_MIN
    } else if name.contains("_umin") || name.contains("_min_u") {
        OP_ATOMIC_U_MIN
    } else if name.contains("_smax") || name.contains("_max_i") {
        OP_ATOMIC_S_MAX
    } else if name.contains("_umax") || name.contains("_max_u") {
        OP_ATOMIC_U_MAX
    } else if name.contains("_and") {
        OP_ATOMIC_AND
    } else if name.contains("_or") {
        OP_ATOMIC_OR
    } else if name.contains("_xor") {
        OP_ATOMIC_XOR
    } else {
        OP_ATOMIC_I_ADD
    }
}
