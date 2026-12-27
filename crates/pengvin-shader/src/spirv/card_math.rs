use super::cfg::Cfg;
use super::lower::LoweringCtx;
use super::ops::*;
use crate::gfx10::Fields;

const HALF_MAX: u32 = 0x477f_e000;
const INFINITY: u32 = 0x7f80_0000;
const TAU_ROUNDED_DOWN_AFTER: u32 = 0x40c9_0fdc;
const TAU_ROUNDED_NEAREST_AFTER: u32 = 0x40c9_0fdb;

pub(super) fn extends_signs(cfg: &Cfg, wave64: bool) -> bool {
    cfg.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        let name = i.name().unwrap_or("");
        ["bfe_i", "ashr", "sext", "_sbyte", "_sshort", "i24"].iter().any(|k| name.contains(k))
            || matches!(i.fields(wave64), Fields::Valu(v) if v.sdwa.is_some_and(|s| s.sext != 0 || s.dst_unused == 1))
    })
}

pub(super) fn steps(name: &str) -> bool {
    matches!(name, "v_floor_f32" | "v_ceil_f32" | "v_fract_f32" | "v_cvt_flr_i32_f32" | "v_cvt_rpi_i32_f32")
}

pub(super) fn has_steps(cfg: &Cfg) -> bool {
    cfg.blocks.iter().flat_map(|b| &b.insts).any(|i| i.name().is_some_and(steps))
}

impl LoweringCtx<'_> {
    pub(super) fn whole_quads_hold(&self) -> bool {
        self.card_math && self.exec_live && self.opts.stage == super::ShaderStage::Pixel && self.harness.is_none()
    }

    pub(super) fn card_approximates(&self) -> bool {
        self.card_math && !self.exact_at.contains(&(self.at as usize))
    }

    pub(super) fn card_turns(&mut self, ty: u32, turns: u32, cosine: bool) -> u32 {
        let f32_ty = self.b.ty_f32();
        let turns = if ty == f32_ty { turns } else { self.b.emit_res(OP_F_CONVERT, f32_ty, &[turns]) };
        let whole = self.b.glsl(f32_ty, GLSL_ROUND_EVEN, &[turns]);
        let part = self.b.emit_res(OP_F_SUB, f32_ty, &[turns, whole]);
        let tau = self.b.const_f32_bits(if self.opts.target.nvk_ir { TAU_ROUNDED_NEAREST_AFTER } else { TAU_ROUNDED_DOWN_AFTER });
        let radians = self.b.emit_res(OP_F_MUL, f32_ty, &[part, tau]);
        let r = self.b.glsl(f32_ty, if cosine { GLSL_COS } else { GLSL_SIN }, &[radians]);
        if ty == f32_ty { r } else { self.b.emit_res(OP_F_CONVERT, ty, &[r]) }
    }

    pub(super) fn card_half_toward_zero(&mut self, bits: u32, unit: bool) -> u32 {
        let (u32_ty, vec2_ty) = (self.b.ty_u32(), self.b.ty_vec2_f32());
        let held = self.card_toward_zero(bits, unit);
        let zero = self.b.const_f32(0.0);
        let pair = self.b.composite_construct(vec2_ty, &[held, zero]);
        self.b.glsl(u32_ty, GLSL_PACK_HALF_2X16, &[pair])
    }

    pub(super) fn card_toward_zero(&mut self, bits: u32, unit: bool) -> u32 {
        let (u32_ty, f32_ty, bool_ty) = (self.b.ty_u32(), self.b.ty_f32(), self.b.ty_bool());
        let kept = self.b.const_u32(!0x1fff);
        let bits = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[bits, kept]);
        let cut = self.b.bitcast(f32_ty, bits);
        if unit {
            return cut;
        }
        let size = self.b.glsl(f32_ty, GLSL_F_ABS, &[cut]);
        let most = self.b.const_f32_bits(HALF_MAX);
        let infinity = self.b.const_f32_bits(INFINITY);
        let past = self.b.emit_res(OP_F_ORD_GREATER_THAN, bool_ty, &[size, most]);
        let finite = self.b.emit_res(OP_F_ORD_LESS_THAN, bool_ty, &[size, infinity]);
        let over = self.b.emit_res(OP_LOGICAL_AND, bool_ty, &[past, finite]);
        let sign = self.b.const_u32(0x8000_0000);
        let sign = self.b.emit_res(OP_BITWISE_AND, u32_ty, &[bits, sign]);
        let most = self.b.const_u32(HALF_MAX);
        let most = self.b.emit_res(OP_BITWISE_OR, u32_ty, &[sign, most]);
        let most = self.b.bitcast(f32_ty, most);
        self.b.select(f32_ty, over, most, cut)
    }

    pub(super) fn hold_half(&mut self, old: u32, packed: u32, high: bool, wide: u32) {
        let mut pair = self.half_floats.get(&old).copied().unwrap_or_default();
        pair[usize::from(high)] = Some(wide);
        self.half_floats.insert(packed, pair);
    }

    pub(super) fn held_pair(&mut self, packed: u32) -> Option<[u32; 2]> {
        let u32_ty = self.b.ty_u32();
        let [low, high] = *self.half_floats.get(&packed)?;
        let pair = [low?, high?];
        Some(pair.map(|wide| self.b.bitcast(u32_ty, wide)))
    }

    pub(super) fn held_half(&self, packed: u32, high: bool) -> Option<u32> {
        self.half_floats.get(&packed).and_then(|pair| pair[usize::from(high)])
    }
}
