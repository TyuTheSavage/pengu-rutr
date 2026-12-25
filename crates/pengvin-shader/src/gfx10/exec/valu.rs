use super::num::{self, f16_to_f32, f32_to_f16, f64_to_f16};
use super::{APPROX, EXEC, InterpKind, M0, Machine, NAN, OPAQUE, Trap, VCC, Val, into_half, plain};
use crate::gfx10::{Dpp, Instruction, Operand, Sdwa, Valu};
use std::cmp::Ordering::{Equal, Greater, Less};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ty {
    Bits,
    F32,
    F16,
}

fn token_ty(token: Option<&str>) -> Ty {
    match token {
        Some("f32") => Ty::F32,
        Some("f16") => Ty::F16,
        _ => Ty::Bits,
    }
}

fn src_ty(name: &str, idx: usize) -> Ty {
    match name {
        "v_ldexp_f32" | "v_cmp_class_f32" | "v_cmpx_class_f32" | "v_cmp_class_f16" | "v_cmpx_class_f16" | "v_ldexp_f16"
            if idx == 1 =>
        {
            Ty::Bits
        }
        "v_cvt_pk_u8_f32" if idx > 0 => Ty::Bits,
        _ => token_ty(name.rsplit('_').next()),
    }
}

fn dst_ty(name: &str) -> Ty {
    let mut parts = name.split('_');
    if parts.nth(1) == Some("cvt") {
        return token_ty(parts.next());
    }
    if name.contains("_cmp") || name == "v_pack_b32_f16" {
        return Ty::Bits;
    }
    token_ty(name.rsplit('_').next())
}

/// Whether a VALU result is 16 bits, which leaves the other half of its register as it was
/// (`Machine::valu`'s `partial`); pcrel takes its taint from that half too.
pub(crate) fn writes_half(name: &str) -> bool {
    !name.starts_with("v_pk_") && (dst_ty(name) == Ty::F16 || narrow(name))
}

fn narrow(name: &str) -> bool {
    if matches!(name, "v_cvt_u16_f16" | "v_cvt_i16_f16" | "v_cvt_norm_u16_f16" | "v_cvt_norm_i16_f16") {
        return true;
    }
    matches!(name.rsplit('_').next(), Some("u16" | "i16" | "b16")) && !name.contains("_pk_") && !name.contains("cvt") && !mixed16(name)
}

/// 16-bit sources 0 and 1 (selected by op_sel), a 32-bit source 2 and a 32-bit result.
fn mixed16(name: &str) -> bool {
    matches!(name, "v_mad_u32_u16" | "v_mad_i32_i16" | "v_sad_u16")
}

fn select(v: u32, sel: u8, sext: bool) -> u32 {
    match sel {
        0..=3 => {
            let b = v >> (8 * u32::from(sel)) & 0xFF;
            if sext { b as u8 as i8 as i32 as u32 } else { b }
        }
        4 | 5 => {
            let w = v >> (16 * u32::from(sel - 4)) & 0xFFFF;
            if sext { w as u16 as i16 as i32 as u32 } else { w }
        }
        _ => v,
    }
}

fn place(old: u32, r: u32, sel: u8, unused: u8) -> u32 {
    let (shift, bits) = match sel {
        0..=3 => (8 * u32::from(sel), 8),
        4 | 5 => (16 * u32::from(sel - 4), 16),
        _ => return r,
    };
    let mask = ((1u32 << bits) - 1) << shift;
    let field = r << shift & mask;
    match unused {
        0 => field,
        1 => {
            let top = shift + bits;
            let sign = r >> (bits - 1) & 1 == 1;
            let high = if top < 32 && sign { u32::MAX << top } else { 0 };
            field | high
        }
        _ => old & !mask | field,
    }
}

pub(super) fn cmp_i<T: PartialOrd>(op: &str, a: T, b: T) -> Option<bool> {
    Some(match op {
        "f" => false,
        "lt" => a < b,
        "eq" => a == b,
        "le" => a <= b,
        "gt" => a > b,
        "ne" | "lg" => a != b,
        "ge" => a >= b,
        "t" | "tru" => true,
        _ => return None,
    })
}

/// `v_cmp_{op}_f*` on the order of the two values: `None` is unordered, a NaN on either side, so
/// `lg` is false and every `n*` true on a NaN.
fn cmp_f(op: &str, a: f64, b: f64) -> Option<bool> {
    let o = a.partial_cmp(&b);
    Some(match op {
        "f" => false,
        "lt" => o == Some(Less),
        "eq" => o == Some(Equal),
        "le" => matches!(o, Some(Less | Equal)),
        "gt" => o == Some(Greater),
        "lg" => matches!(o, Some(Less | Greater)),
        "ge" => matches!(o, Some(Greater | Equal)),
        "o" => o.is_some(),
        "u" => o.is_none(),
        "nge" => !matches!(o, Some(Greater | Equal)),
        "nlg" => !matches!(o, Some(Less | Greater)),
        "ngt" => o != Some(Greater),
        "nle" => !matches!(o, Some(Less | Equal)),
        "neq" => o != Some(Equal),
        "nlt" => o != Some(Less),
        "tru" => true,
        _ => return None,
    })
}

fn clamp01(x: f32) -> f32 {
    num::clamp01(f64::from(x)) as f32
}

fn fop(name: &str, a: f32, b: f32, c: f32) -> Option<(f32, u8)> {
    let (wa, wb, wc) = (f64::from(a), f64::from(b), f64::from(c));
    let product = num::settled(a * b, wa * wb);
    Some(match name {
        "add" => (num::flushed(a + b), 0),
        "sub" => (num::flushed(a - b), 0),
        "subrev" => (num::flushed(b - a), 0),
        "mul" => (product, 0),
        "mul_legacy" => (if a == 0.0 || b == 0.0 { 0.0 } else { product }, 0),
        "min" => (num::min32(a, b), 0),
        "max" => (num::max32(a, b), 0),
        "mac" | "mad" | "madmk" | "madak" => (num::flushed(product + c), 0),
        "fmac" | "fma" | "fmamk" | "fmaak" => (num::settled(a.mul_add(b, c), wa.mul_add(wb, wc)), 0),
        "mad_legacy" | "fma_legacy" | "mac_legacy" | "fmac_legacy" => {
            let value = if a == 0.0 || b == 0.0 {
                num::flushed(0.0 + c)
            } else {
                num::settled(a.mul_add(b, c), wa.mul_add(wb, wc))
            };
            (value, 0)
        }
        "min3" => (num::min32(num::min32(a, b), c), 0),
        "max3" => (num::max32(num::max32(a, b), c), 0),
        "med3" => {
            if a.is_nan() || b.is_nan() || c.is_nan() {
                (num::min32(num::min32(a, b), c), 0)
            } else {
                (num::max32(num::min32(a, b), num::min32(num::max32(a, b), c)), 0)
            }
        }
        "fract" => {
            let r = a - a.floor();
            (if r.is_nan() { r } else { r.min(f32::from_bits(0x3F7F_FFFF)) }, 0)
        }
        "trunc" => (a.trunc(), 0),
        "ceil" => (a.ceil(), 0),
        "floor" => (a.floor(), 0),
        "rndne" => (num::rndne32(a), 0),
        "exp" => (num::flushed(wa.exp2() as f32), APPROX),
        "log" => (num::flushed(wa.log2() as f32), APPROX),
        "rcp" | "rcp_iflag" => (num::settled(1.0 / a, 1.0 / wa), APPROX),
        "rsq" => (num::flushed((1.0 / wa.sqrt()) as f32), APPROX),
        "sqrt" => (num::flushed(a.sqrt()), APPROX),
        "sin" | "cos" => {
            let r = if a.is_nan() {
                // MODE.IEEE is not modeled. The non-IEEE SFU preserves the NaN bits.
                a
            } else if a.is_infinite() {
                f32::from_bits(0xffc0_0000)
            } else {
                // Reduce exactly in turns before using libm, including finite angles above 256.
                let t = wa - wa.round();
                if name == "sin" {
                    if a == 0.0 { a } else if t == 0.0 || t.abs() == 0.5 { 0.0 } else { (t * std::f64::consts::TAU).sin() as f32 }
                } else if t.abs() == 0.25 {
                    0.0
                } else {
                    (t * std::f64::consts::TAU).cos() as f32
                }
            };
            (num::flushed(r), APPROX)
        }
        // With IEEE_MODE clear, as the silicon cases run, a NaN mantissa is written as it is.
        "ldexp" if a.is_nan() => (a, 0),
        "ldexp" => {
            let exact = wa * 2f64.powi((b.to_bits() as i32).clamp(-400, 400));
            (num::settled(exact as f32, exact), 0)
        }
        _ => return None,
    })
}

fn cube(name: &str, xb: u32, yb: u32, zb: u32) -> Option<u32> {
    if !matches!(name, "cubeid" | "cubema" | "cubesc" | "cubetc") {
        return None;
    }
    const SIGN: u32 = 0x8000_0000;
    let [x, y, z] = [xb, yb, zb].map(|w| f32::from_bits(num::flush32(w)));
    let (ax, ay, az) = (x.abs(), y.abs(), z.abs());
    let (major, face, sc, tc) = if az >= ax && az >= ay {
        (z, 4.0f32, if z < 0.0 { xb ^ SIGN } else { xb }, yb ^ SIGN)
    } else if ay >= ax {
        (y, 2.0, xb, if y < 0.0 { zb ^ SIGN } else { zb })
    } else {
        (x, 0.0, if x < 0.0 { zb } else { zb ^ SIGN }, yb ^ SIGN)
    };
    Some(match name {
        "cubeid" => (if major < 0.0 { face + 1.0 } else { face }).to_bits(),
        "cubesc" => sc,
        "cubetc" => tc,
        _ if major == 0.0 => 0,
        _ => num::flush32((2.0 * major).to_bits()),
    })
}

fn iop(name: &str, a: u32, b: u32, c: u32) -> Option<u32> {
    let s24 = |x: u32| ((x << 8) as i32) >> 8;
    let (ia, ib, ic) = (a as i32, b as i32, c as i32);
    Some(match name {
        "v_mov_b32" => a,
        "v_not_b32" => !a,
        "v_bfrev_b32" => a.reverse_bits(),
        "v_ffbh_u32" => {
            if a == 0 {
                u32::MAX
            } else {
                a.leading_zeros()
            }
        }
        "v_ffbl_b32" => {
            if a == 0 {
                u32::MAX
            } else {
                a.trailing_zeros()
            }
        }
        "v_ffbh_i32" => {
            let n = if ia < 0 { a.leading_ones() } else { a.leading_zeros() };
            if n == 32 { u32::MAX } else { n }
        }
        "v_add_nc_u32" | "v_add_nc_i32" => a.wrapping_add(b),
        "v_sub_nc_u32" | "v_sub_nc_i32" => a.wrapping_sub(b),
        "v_subrev_nc_u32" => b.wrapping_sub(a),
        "v_and_b32" => a & b,
        "v_or_b32" => a | b,
        "v_xor_b32" => a ^ b,
        "v_xnor_b32" => !(a ^ b),
        "v_lshlrev_b32" => b << (a & 31),
        "v_lshrrev_b32" => b >> (a & 31),
        "v_ashrrev_i32" => (ib >> (a & 31)) as u32,
        "v_max_i32" => ia.max(ib) as u32,
        "v_min_i32" => ia.min(ib) as u32,
        "v_max_u32" => a.max(b),
        "v_min_u32" => a.min(b),
        "v_mul_lo_u32" | "v_mul_lo_i32" => a.wrapping_mul(b),
        "v_mul_hi_u32" => ((u64::from(a) * u64::from(b)) >> 32) as u32,
        "v_mul_hi_i32" => ((i64::from(ia) * i64::from(ib)) >> 32) as u32,
        "v_mul_u32_u24" => (a & 0xFF_FFFF).wrapping_mul(b & 0xFF_FFFF),
        "v_mul_hi_u32_u24" => ((u64::from(a & 0xFF_FFFF) * u64::from(b & 0xFF_FFFF)) >> 32) as u32,
        "v_mul_i32_i24" => s24(a).wrapping_mul(s24(b)) as u32,
        "v_mul_hi_i32_i24" => ((i64::from(s24(a)) * i64::from(s24(b))) >> 32) as u32,
        "v_mad_u32_u24" => (a & 0xFF_FFFF).wrapping_mul(b & 0xFF_FFFF).wrapping_add(c),
        "v_mad_i32_i24" => s24(a).wrapping_mul(s24(b)).wrapping_add(ic) as u32,
        "v_mad_u32_u16" => (a & 0xFFFF).wrapping_mul(b & 0xFFFF).wrapping_add(c),
        "v_mad_i32_i16" => i32::from(a as i16).wrapping_mul(i32::from(b as i16)).wrapping_add(ic) as u32,
        "v_bfe_u32" => {
            let (at, w) = (b & 31, c & 31);
            if w == 0 { 0 } else { a >> at & ((1u32 << w) - 1) }
        }
        "v_bfe_i32" => {
            let (at, w) = (b & 31, c & 31);
            if w == 0 {
                0
            } else {
                let f = (ia >> at) as u32 & ((1u32 << w) - 1);
                (((f << (32 - w)) as i32) >> (32 - w)) as u32
            }
        }
        "v_bfi_b32" => a & b | !a & c,
        "v_bfm_b32" => ((1u32 << (a & 31)) - 1) << (b & 31),
        "v_alignbit_b32" => ((u64::from(a) << 32 | u64::from(b)) >> (c & 31)) as u32,
        "v_alignbyte_b32" => ((u64::from(a) << 32 | u64::from(b)) >> (8 * (c & 3))) as u32,
        "v_add3_u32" => a.wrapping_add(b).wrapping_add(c),
        "v_lshl_add_u32" => (a << (b & 31)).wrapping_add(c),
        "v_add_lshl_u32" => a.wrapping_add(b) << (c & 31),
        "v_lshl_or_b32" => a << (b & 31) | c,
        "v_and_or_b32" => a & b | c,
        "v_or3_b32" => a | b | c,
        "v_xor3_b32" => a ^ b ^ c,
        "v_xad_u32" => (a ^ b).wrapping_add(c),
        "v_min3_i32" => ia.min(ib).min(ic) as u32,
        "v_max3_i32" => ia.max(ib).max(ic) as u32,
        "v_med3_i32" => ia.min(ib).max(ia.max(ib).min(ic)) as u32,
        "v_min3_u32" => a.min(b).min(c),
        "v_max3_u32" => a.max(b).max(c),
        "v_med3_u32" => a.min(b).max(a.max(b).min(c)),
        "v_bcnt_u32_b32" => a.count_ones().wrapping_add(b),
        "v_cvt_pk_u16_u32" => a.min(0xFFFF) | b.min(0xFFFF) << 16,
        "v_cvt_pk_i16_i32" => (ia.clamp(-32768, 32767) as u32 & 0xFFFF) | (ib.clamp(-32768, 32767) as u32) << 16,
        "v_pack_b32_f16" => a & 0xFFFF | b << 16,
        "v_add_nc_u16" | "v_add_nc_i16" => a.wrapping_add(b) & 0xFFFF,
        "v_sub_nc_u16" | "v_sub_nc_i16" => a.wrapping_sub(b) & 0xFFFF,
        "v_mul_lo_u16" => a.wrapping_mul(b) & 0xFFFF,
        "v_lshlrev_b16" => (b << (a & 15)) & 0xFFFF,
        "v_lshrrev_b16" => (b & 0xFFFF) >> (a & 15),
        "v_ashrrev_i16" => ((b as u16 as i16) >> (a & 15)) as u16 as u32,
        "v_max_u16" => (a & 0xFFFF).max(b & 0xFFFF),
        "v_min_u16" => (a & 0xFFFF).min(b & 0xFFFF),
        "v_max_i16" => (a as u16 as i16).max(b as u16 as i16) as u16 as u32,
        "v_min_i16" => (a as u16 as i16).min(b as u16 as i16) as u16 as u32,
        "v_perm_b32" => {
            let src = u64::from(a) << 32 | u64::from(b);
            let mut r = 0u32;
            for k in 0..4 {
                let sel = c >> (8 * k) & 0xFF;
                let byte = match sel {
                    0..=7 => (src >> (8 * sel)) as u32 & 0xFF,
                    8..=11 => ((src >> ((sel - 8) * 16 + 15)) as u32 & 1) * 0xFF,
                    12 => 0,
                    _ => 0xFF,
                };
                r |= byte << (8 * k);
            }
            r
        }
        _ => return None,
    })
}

impl Machine<'_> {
    fn vread(&self, op: &Operand, lane: usize, ty: Ty) -> Val {
        match *op {
            Operand::Vector { reg, .. } => self.vgpr(reg, lane),
            Operand::Const(c @ 240..=248) if ty == Ty::F16 => Val { v: crate::gfx10::fields::inline(c, 16).unwrap_or(0), t: 0, o: 0 },
            _ => self.scalar(op),
        }
    }

    fn vread64(&self, op: &Operand, lane: usize, signed: bool) -> Val {
        match *op {
            Operand::Vector { reg, dwords } => self.vgprs(reg, lane, dwords >= 2),
            _ => self.scalar64(op, signed),
        }
    }

    fn vdst(&self, inst: &Instruction, name: &str, v: &Valu) -> Result<u8, Trap> {
        v.dst.and_then(Operand::vgpr).map_or_else(|| self.unsupported(inst, name), Ok)
    }

    fn commit(&mut self, d: u8, out: Vec<Option<Val>>, sdwa: Option<Sdwa>) {
        for (lane, val) in out.into_iter().enumerate() {
            match (val, sdwa) {
                (None, _) => {}
                (Some(val), Some(s)) => {
                    let old = self.wave.v[usize::from(d)][lane];
                    self.set_v(d, lane, place(old, val.v as u32, s.dst_sel, s.dst_unused), val.t, 0);
                }
                (Some(val), None) => self.set_v(d, lane, val.v as u32, val.t, val.o),
            }
        }
    }

    fn read_f64(&self, v: &Valu, idx: usize, lane: usize) -> (f64, u8) {
        let val = match v.src[idx] {
            Operand::Literal(x) => Val { v: u64::from(x) << 32, ..Val::default() },
            _ => self.vread64(&v.src[idx], lane, false),
        };
        let x = f64::from_bits(val.v);
        let x = if v.abs >> idx & 1 != 0 { x.abs() } else { x };
        // Either 32-bit word can be the payload of a prior f32 NaN.
        // Do not turn that uncertain bit pattern into an exact f64.
        let t = plain(val.t);
        let t = (t & (APPROX | OPAQUE)) | if t & super::PCREL != 0 { OPAQUE } else { 0 };
        (if v.neg >> idx & 1 != 0 { -x } else { x }, t)
    }

    fn double(&mut self, inst: &Instruction, name: &str, v: &Valu) -> Result<(), Trap> {
        let Some(Operand::Vector { reg, dwords }) = v.dst else {
            return self.unsupported(inst, name);
        };
        // The host operations here only model nearest rounding, with f64 denormals preserved.
        if self.wave.round16() != 0 || v.omod != 0 || v.clamp || v.sdwa.is_some() || v.dpp.is_some() {
            return self.unsupported(inst, name);
        }
        let scale_dst = if name == "v_div_scale_f64" {
            let Some(Operand::Scalar { code, .. }) = v.carry else {
                return self.unsupported(inst, name);
            };
            if v.src[0] != v.src[1] && v.src[0] != v.src[2] {
                return self.unsupported(inst, "v_div_scale_f64 with a distinct first source");
            }
            Some(code)
        } else {
            None
        };
        let vcc = self.mask(VCC);
        let mut scale_mask = 0;
        let mut scale_t = self.exec_t();
        for lane in self.active() {
            let (bits, t) = match name {
                "v_rcp_f64" => {
                    let (a, at) = self.read_f64(v, 0, lane);
                    let f = 1.0 / a;
                    (f.to_bits(), at | if f.is_nan() { OPAQUE } else { APPROX })
                }
                "v_div_scale_f64" | "v_div_fmas_f64" | "v_div_fixup_f64" => {
                    let (a, at) = self.read_f64(v, 0, lane);
                    let (b, bt) = self.read_f64(v, 1, lane);
                    let (c, ct) = self.read_f64(v, 2, lane);
                    let mut t = at | bt | ct;
                    let f = match name {
                        "v_div_scale_f64" => {
                            let (f, flag) = num::div_scale64(a, b, c, v.src[0] == v.src[1]);
                            scale_mask |= u64::from(flag) << lane;
                            scale_t |= bt | ct;
                            f
                        }
                        "v_div_fmas_f64" => {
                            t |= plain(vcc.t);
                            let f = num::div_fmas64(a, b, c, vcc.v >> lane & 1 != 0);
                            if f.is_nan() { t |= OPAQUE; }
                            f
                        }
                        _ => {
                            // Special operands determine the result independently of the estimate.
                            if !b.is_finite() || !c.is_finite() || b == 0.0 || c == 0.0 || num::fixup_underflows(b, c) {
                                t = bt | ct;
                            }
                            num::div_fixup64(a, b, c)
                        }
                    };
                    (f.to_bits(), t)
                }
                "v_cvt_f64_i32" | "v_cvt_f64_u32" | "v_cvt_f64_f32" => {
                    let Some(a) = self.prepared(name, v, 0, lane, false) else { continue };
                    let raw = a.v as u32;
                    let f = match name {
                        "v_cvt_f64_i32" => f64::from(raw as i32),
                        "v_cvt_f64_u32" => f64::from(raw),
                        _ => f64::from(f32::from_bits(num::flush32(raw))),
                    };
                    (f.to_bits(), (a.t & (APPROX | OPAQUE)) | if f.is_nan() { OPAQUE } else { 0 })
                }
                "v_cvt_i32_f64" | "v_cvt_u32_f64" | "v_cvt_f32_f64" => {
                    let (a, t) = self.read_f64(v, 0, lane);
                    let (bits, t) = match name {
                        // The native conversions return zero for NaN and
                        // saturate outside the integer range, just like Rust casts.
                        "v_cvt_i32_f64" => (a as i32 as u32, t),
                        "v_cvt_u32_f64" => (a as u32, t),
                        _ => {
                            let f = num::narrowed(a);
                            (f.to_bits(), t | if f.is_nan() { NAN } else { 0 })
                        }
                    };
                    (u64::from(bits), t)
                }
                "v_add_f64" | "v_mul_f64" | "v_fma_f64" => {
                    let (a, at) = self.read_f64(v, 0, lane);
                    let (b, bt) = self.read_f64(v, 1, lane);
                    let (f, ct) = match name {
                        "v_add_f64" => (a + b, 0),
                        "v_mul_f64" => (a * b, 0),
                        _ => {
                            let (c, t) = self.read_f64(v, 2, lane);
                            (a.mul_add(b, c), t)
                        }
                    };
                    (f.to_bits(), at | bt | ct | if f.is_nan() { OPAQUE } else { 0 })
                }
                _ => return self.unsupported(inst, name),
            };
            self.set_v64(reg, lane, bits, t, dwords == 2);
        }
        if let Some(dst) = scale_dst {
            self.set_mask(dst, scale_mask, scale_t);
        }
        Ok(())
    }

    fn dpp_source(&self, dpp: Dpp, lane: usize) -> Option<Option<usize>> {
        let lanes = self.lanes();
        let exec = self.exec();
        let row = lane & !15;
        let k = lane & 15;
        let (source, fi, zero, masked) = match dpp {
            Dpp::Lanes { sel, fi } => {
                let j = lane & !7 | (sel >> (3 * (lane & 7)) & 7) as usize;
                (Some(j), fi, true, false)
            }
            Dpp::Row { ctrl, row_mask, bank_mask, bound_ctrl, fi } => {
                let n = usize::from(ctrl & 15);
                let j = match ctrl {
                    0x00..=0xFF => Some(lane & !3 | usize::from(ctrl >> (2 * (lane & 3)) & 3)),
                    0x101..=0x10F => (k + n <= 15).then(|| lane + n),
                    0x111..=0x11F => (k >= n).then(|| lane - n),
                    0x121..=0x12F => Some(row | (k + 16 - n) & 15),
                    0x130 => (lane + 1 < lanes).then(|| lane + 1),
                    0x134 => Some((lane + 1) % lanes),
                    0x138 => lane.checked_sub(1),
                    0x13C => Some((lane + lanes - 1) % lanes),
                    0x140 => Some(row | (15 - k)),
                    0x141 => Some(lane & !7 | (7 - (lane & 7))),
                    0x150..=0x15F => Some(row | n),
                    0x160..=0x16F => Some(row | k ^ n),
                    _ => return None,
                };
                let enabled = row_mask >> (lane >> 4 & 3) & 1 == 1 && bank_mask >> (k >> 2) & 1 == 1;
                (j, fi, bound_ctrl, !enabled)
            }
        };
        if masked {
            return Some(None);
        }
        let live = source.filter(|&j| j < lanes && (fi || exec >> j & 1 == 1));
        Some(match live {
            Some(j) => Some(j),
            // DPP8 with FI clear uses a defined zero for an inactive source.
            // DPP16 does the same when bound control asks for a zero.
            None if zero => Some(usize::MAX),
            None => None,
        })
    }

    fn prepared(&mut self, name: &str, v: &Valu, idx: usize, lane: usize, wide16: bool) -> Option<Val> {
        let ty = src_ty(name, idx);
        let op = &v.src[idx];
        let mut val = match (idx, v.dpp) {
            (0, Some(dpp)) => match self.dpp_source(dpp, lane)? {
                None => return None,
                Some(usize::MAX) => Val::default(),
                Some(j) => self.vread(op, j, ty),
            },
            _ => self.vread(op, lane, ty),
        };
        let mut x = val.v as u32;
        if let Some(Sdwa { src_sel, sext, .. }) = v.sdwa
            && idx < 2
        {
            x = select(x, src_sel[idx], sext >> idx & 1 == 1);
        } else if (ty == Ty::F16 || wide16 && ty != Ty::F32) && !matches!(op, Operand::Const(_)) {
            x = if v.sdwa.is_none() && v.opsel >> idx & 1 == 1 && wide16 { x >> 16 } else { x & 0xFFFF };
        }
        // VOP3 abs and neg act on the sign bit of a float opcode's integer sources too.
        let sign = match (ty, name) {
            (Ty::F32, _) => 0x8000_0000,
            (Ty::F16, _) => 0x8000,
            (Ty::Bits, "v_cndmask_b32" | "v_ldexp_f32" | "v_cvt_pk_u8_f32") => 0x8000_0000,
            (Ty::Bits, "v_ldexp_f16") => 0x8000,
            (Ty::Bits, _) => 0,
        };
        if sign != 0 {
            if v.abs >> idx & 1 == 1 {
                x &= !sign;
            }
            if v.neg >> idx & 1 == 1 {
                x ^= sign;
            }
        }
        val.v = u64::from(x);
        Some(val)
    }

    pub(crate) fn valu(&mut self, inst: &Instruction, name: &str, v: &Valu) -> Result<(), Trap> {
        if matches!(name, "v_nop" | "v_pipeflush" | "v_clrexcp") {
            return Ok(());
        }
        let lanes = self.lanes();
        let exec = self.exec();
        let et = self.exec_t();
        let vop3 = matches!(inst.encoding, crate::gfx10::Encoding::Vop3 | crate::gfx10::Encoding::Vop3p);

        match name {
            "v_cvt_f64_i32" | "v_cvt_f64_u32" | "v_cvt_f64_f32"
            | "v_cvt_i32_f64" | "v_cvt_u32_f64" | "v_cvt_f32_f64"
            | "v_add_f64" | "v_mul_f64" | "v_fma_f64" | "v_rcp_f64"
            | "v_div_scale_f64" | "v_div_fmas_f64" | "v_div_fixup_f64" => return self.double(inst, name, v),
            "v_readfirstlane_b32" => {
                let lane = if exec == 0 { 0 } else { exec.trailing_zeros() as usize };
                let x = self.vread(&v.src[0], lane, Ty::Bits);
                if let Some(Operand::Scalar { code, .. }) = v.dst {
                    self.set_s(code, x.v as u32, x.t | et, x.o);
                }
                return Ok(());
            }
            "v_readlane_b32" => {
                let sel = self.scalar(&v.src[1]);
                let lane = sel.v as usize & (lanes - 1);
                let x = self.vread(&v.src[0], lane, Ty::Bits);
                if let Some(Operand::Scalar { code, .. }) = v.dst {
                    self.set_s(code, x.v as u32, x.t | plain(sel.t), x.o);
                }
                return Ok(());
            }
            "v_writelane_b32" => {
                let x = self.scalar(&v.src[0]);
                let sel = self.scalar(&v.src[1]);
                let lane = sel.v as usize & (lanes - 1);
                if let Some(reg) = v.dst.and_then(Operand::vgpr) {
                    self.write_v(reg, lane, x.v as u32, x.t | plain(sel.t) | self.wave.ctl, x.o);
                }
                return Ok(());
            }
            "v_movrels_b32" | "v_movreld_b32" => {
                let (Some(Operand::Vector { reg: dst, .. }), [src]) = (v.dst, v.src.as_slice()) else {
                    return self.unsupported(inst, name);
                };
                let offset = self.get_s(M0);
                let limit = u64::from(self.program.relative_top());
                let (dst, src) = if name == "v_movrels_b32" {
                    let Operand::Vector { reg, .. } = *src else {
                        return self.unsupported(inst, name);
                    };
                    let index = u64::from(reg) + offset.v;
                    let source = if index < limit { index as u8 } else { 0 };
                    (u64::from(dst), Operand::Vector { reg: source, dwords: 1 })
                } else {
                    if plain(offset.t) & (OPAQUE | APPROX) != 0 {
                        return self.unsupported(inst, "relative VGPR write with an uncertain index");
                    }
                    let src = match *src {
                        Operand::Vector { reg, .. } if u64::from(reg) >= limit => Operand::Vector { reg: 0, dwords: 1 },
                        src => src,
                    };
                    (u64::from(dst) + offset.v, src)
                };
                if dst < limit {
                    for lane in self.active() {
                        let x = self.vread(&src, lane, Ty::Bits);
                        self.set_v(dst as u8, lane, x.v as u32, x.t | plain(offset.t), x.o);
                    }
                }
                return Ok(());
            }
            "v_swap_b32" => {
                if let (Some(Operand::Vector { reg: a, .. }), Operand::Vector { reg: b, .. }) = (v.dst, v.src[0]) {
                    for lane in self.active() {
                        let (x, y) = (self.vgpr(a, lane), self.vgpr(b, lane));
                        self.set_v(a, lane, y.v as u32, y.t, y.o);
                        self.set_v(b, lane, x.v as u32, x.t, x.o);
                    }
                }
                return Ok(());
            }
            "v_permlane16_b32" | "v_permlanex16_b32" => {
                let cross = name == "v_permlanex16_b32";
                let d = self.vdst(inst, name, v)?;
                let lo = self.scalar(&v.src[1]);
                let hi = self.scalar(&v.src[2]);
                let table = lo.v & 0xFFFF_FFFF | hi.v << 32;
                let fi = v.opsel & 1 == 1;
                let zero = v.opsel & 2 != 0;
                let st = plain(lo.t | hi.t);
                let mut out = Vec::with_capacity(lanes);
                for lane in 0..lanes {
                    let pick = (table >> (4 * (lane & 15)) & 15) as usize;
                    let row = if cross { (lane & !15) ^ 16 } else { lane & !15 };
                    let j = row | pick;
                    let live = j < lanes && (fi || exec >> j & 1 == 1);
                    let active = exec >> lane & 1 == 1;
                    if active {
                        self.fx.cross_lane.0 += 1;
                        self.fx.cross_lane.1 += u64::from(!live);
                    }
                    let x = if live {
                        self.vread(&v.src[0], j, Ty::Bits)
                    } else if zero {
                        Val::default()
                    } else {
                        self.vgpr(d, lane)
                    };
                    out.push(active.then_some(Val { t: x.t | st, ..x }));
                }
                self.commit(d, out, None);
                return Ok(());
            }
            "v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32" => {
                let d = self.vdst(inst, name, v)?;
                for lane in self.active() {
                    let a = self.vread(&v.src[0], lane, Ty::Bits);
                    let b = self.vread(&v.src[1], lane, Ty::Bits);
                    let below = if name == "v_mbcnt_lo_u32_b32" {
                        if lane >= 32 { u32::MAX } else { (1u32 << lane) - 1 }
                    } else if lane <= 32 {
                        0
                    } else {
                        (1u32 << (lane - 32)) - 1
                    };
                    let r = (a.v as u32 & below).count_ones().wrapping_add(b.v as u32);
                    self.set_v(d, lane, r, plain(a.t | b.t), 0);
                }
                return Ok(());
            }
            "v_cndmask_b32" => {
                let d = self.vdst(inst, name, v)?;
                let mask = match v.src.get(2) {
                    Some(Operand::Scalar { code, .. }) => self.mask(*code),
                    Some(op) => self.scalar64(op, false),
                    None => self.mask(VCC),
                };
                let mut out = vec![None; lanes];
                for lane in self.active() {
                    let (Some(a), Some(b)) = (self.prepared(name, v, 0, lane, false), self.prepared(name, v, 1, lane, false)) else {
                        continue;
                    };
                    let pick = if mask.v >> lane & 1 == 1 { b } else { a };
                    out[lane] = Some(Val { t: pick.t | plain(mask.t), ..pick });
                }
                self.commit(d, out, v.sdwa);
                return Ok(());
            }
            "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" => {
                let d = self.vdst(inst, name, v)?;
                let is_add = name.starts_with("v_add");
                let carry_in = name.contains("_ci_");
                let cin = if carry_in {
                    match v.src.get(2) {
                        Some(Operand::Scalar { code, .. }) => self.mask(*code),
                        _ => self.mask(VCC),
                    }
                } else {
                    Val::default()
                };
                let cout = match v.carry {
                    Some(Operand::Scalar { code, .. }) => code,
                    _ => VCC,
                };
                let mut carries = 0u64;
                let mut ct = et | plain(cin.t);
                let mut out = vec![None; lanes];
                for lane in self.active() {
                    let a = self.vread(&v.src[0], lane, Ty::Bits);
                    let b = self.vread(&v.src[1], lane, Ty::Bits);
                    let c = cin.v >> lane & 1;
                    let (x, y) = (a.v & 0xFFFF_FFFF, b.v & 0xFFFF_FFFF);
                    let (r, carry) = if is_add {
                        let r = x + y + c;
                        (r as u32, r >> 32 != 0)
                    } else {
                        let (p, q) = if name.starts_with("v_subrev") { (y, x) } else { (x, y) };
                        (p.wrapping_sub(q).wrapping_sub(c) as u32, q + c > p)
                    };
                    let t = plain(a.t | b.t | cin.t);
                    ct |= t;
                    carries |= u64::from(carry) << lane;
                    // CLAMP changes only the vector result, not the carry/borrow mask.
                    let saturated = v.clamp && carry;
                    let r = if saturated { if is_add { u32::MAX } else { 0 } } else { r };
                    let o = if !saturated && is_add && (a.o == 0) != (b.o == 0) { a.o | b.o } else { 0 };
                    out[lane] = Some(Val { v: u64::from(r), t, o });
                }
                self.commit(d, out, v.sdwa);
                self.set_mask(cout, carries, ct);
                return Ok(());
            }
            "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64" => {
                let d = self.vdst(inst, name, v)?;
                for lane in self.active() {
                    let n = self.vread(&v.src[0], lane, Ty::Bits);
                    let x = self.vread64(&v.src[1], lane, name == "v_ashrrev_i64");
                    let sh = n.v as u32 & 63;
                    let r = match name {
                        "v_lshlrev_b64" => x.v << sh,
                        "v_lshrrev_b64" => x.v >> sh,
                        _ => ((x.v as i64) >> sh) as u64,
                    };
                    self.set_v64(d, lane, r, plain(n.t | x.t), true);
                }
                return Ok(());
            }
            "v_interp_p1ll_f16" | "v_interp_p2_f16" => {
                let (Some(Operand::Vector { reg: d, .. }), Operand::Attr { index, chan, high }) = (v.dst, v.src[0]) else {
                    return self.unsupported(inst, name);
                };
                let [coord, acc] = [1, 2].map(|i| v.src.get(i).and_then(|o| o.vgpr()));
                let kind = if name == "v_interp_p2_f16" { InterpKind::P2 } else { InterpKind::P1 };
                if kind == InterpKind::P2 && !matches!(self.wave.round16(), 0 | 3) {
                    return self.unsupported(inst, "a half precision rounding mode other than nearest or zero");
                }
                self.interp(kind, d, coord, acc, index, chan, Some(high), v.opsel & 8 != 0);
                return Ok(());
            }
            _ => {}
        }

        if name.starts_with("v_cmp") {
            return self.compare(inst, name, v);
        }
        if name.starts_with("v_fma_mix") {
            return self.fma_mix(inst, name, v);
        }
        if name.starts_with("v_pk_") {
            return self.packed(inst, name, v);
        }
        if name.starts_with("v_dot") && !name.ends_with("_f16") {
            return self.integer_dot(inst, name, v);
        }

        let d = self.vdst(inst, name, v)?;
        let dty = dst_ty(name);
        let narrow = narrow(name);
        let mixed = mixed16(name);
        let wide16 = narrow || mixed || dty == Ty::F16 || (0..v.src.len()).any(|i| src_ty(name, i) == Ty::F16);
        let wide16 = wide16 && vop3;
        let dst_hi = vop3 && v.opsel & 8 != 0;
        let accumulates = matches!(
            name,
            "v_mac_f32" | "v_fmac_f32" | "v_mac_f16" | "v_fmac_f16"
                | "v_mac_legacy_f32" | "v_fmac_legacy_f32"
        );
        let stem = name
            .strip_prefix("v_")
            .and_then(|n| n.strip_suffix("_f32").or_else(|| n.strip_suffix("_f16")))
            .unwrap_or("");
        let round16 = self.wave.round16();
        let mut out = vec![None; lanes];
        for lane in self.active() {
            let mut src = [Val::default(); 3];
            let mut live = true;
            for (i, slot) in src.iter_mut().enumerate().take(v.src.len().min(3)) {
                match self.prepared(name, v, i, lane, wide16 && !(mixed && i == 2)) {
                    Some(val) => *slot = val,
                    None => live = false,
                }
            }
            if !live {
                continue;
            }
            let old = self.vgpr(d, lane);
            if accumulates {
                let acc = match dty {
                    Ty::F16 if dst_hi => old.v >> 16 & 0xFFFF,
                    Ty::F16 => old.v & 0xFFFF,
                    _ => old.v,
                };
                src[2] = Val { v: acc, t: old.t, o: 0 };
            }
            let (a, b, c) = (src[0].v as u32, src[1].v as u32, src[2].v as u32);
            let st = src[0].t | src[1].t | src[2].t;
            let (mut r, mut t, mut o): (u32, u8, u64) = (0, 0, 0);
            let done = if let Some(x) = iop(name, a, b, c) {
                r = x;
                if name == "v_mov_b32" {
                    t = st;
                    o = src[0].o;
                } else {
                    t = plain(st);
                    if matches!(name, "v_add_nc_u32" | "v_and_b32") && (src[0].o == 0) != (src[1].o == 0) {
                        o = src[0].o | src[1].o;
                    }
                }
                true
            } else if name.contains("cvt") || name == "v_frexp_exp_i32_f32" {
                let float = |w: u32, i: usize| f32::from_bits(if src_ty(name, i) == Ty::F32 { num::flush32(w) } else { w });
                let (fa, fb) = (float(a, 0), float(b, 1));
                t = st & (APPROX | OPAQUE);
                let value = match name {
                    "v_cvt_f32_i32" => Some((a as i32 as f32).to_bits()),
                    "v_cvt_f32_u32" => Some((a as f32).to_bits()),
                    "v_cvt_i32_f32" => Some(num::f32_to_i32(fa) as u32),
                    "v_cvt_u32_f32" => Some(num::f32_to_u32(fa)),
                    "v_cvt_f32_ubyte0" => Some(((a & 0xFF) as f32).to_bits()),
                    "v_cvt_f32_ubyte1" => Some(((a >> 8 & 0xFF) as f32).to_bits()),
                    "v_cvt_f32_ubyte2" => Some(((a >> 16 & 0xFF) as f32).to_bits()),
                    "v_cvt_f32_ubyte3" => Some(((a >> 24) as f32).to_bits()),
                    "v_cvt_rpi_i32_f32" => Some(num::floor_to_i32(fa, 0.5) as u32),
                    "v_cvt_flr_i32_f32" => Some(num::floor_to_i32(fa, 0.0) as u32),
                    "v_cvt_f16_f32" => match round16 {
                        0 => Some(u32::from(f32_to_f16(fa, false))),
                        3 => Some(u32::from(f32_to_f16(fa, true))),
                        _ => None,
                    },
                    "v_cvt_f32_f16" => Some(f16_to_f32(a as u16).to_bits()),
                    "v_cvt_u16_f16" => Some(num::f32_to_u32(f16_to_f32(a as u16)).min(0xFFFF)),
                    "v_cvt_i16_f16" => Some(num::f32_to_i32(f16_to_f32(a as u16)).clamp(-32768, 32767) as u32 & 0xFFFF),
                    // The half times the integer's maximum is exact in f64: one rounding.
                    "v_cvt_norm_i16_f16" | "v_cvt_norm_u16_f16" => {
                        let (lo, max) = if name == "v_cvt_norm_i16_f16" { (-1.0, 32767.0) } else { (0.0, 65535.0) };
                        let x = f64::from(f16_to_f32(a as u16));
                        let x = if x.is_nan() { 0.0 } else { x.clamp(lo, 1.0) };
                        Some((x * max).round_ties_even() as i32 as u32 & 0xFFFF)
                    }
                    "v_cvt_f16_u16" => Some(u32::from(f64_to_f16(f64::from(a & 0xFFFF), round16 == 3))),
                    "v_cvt_f16_i16" => Some(u32::from(f64_to_f16(f64::from(a as u16 as i16), round16 == 3))),
                    "v_cvt_pkrtz_f16_f32" => Some(u32::from(f32_to_f16(fa, true)) | u32::from(f32_to_f16(fb, true)) << 16),
                    "v_cvt_pknorm_i16_f32" => {
                        let n = |x: f32| (if x.is_nan() { 0.0 } else { num::rndne32(x.clamp(-1.0, 1.0) * 32767.0) }) as i32 as u32 & 0xFFFF;
                        Some(n(fa) | n(fb) << 16)
                    }
                    "v_cvt_pknorm_u16_f32" => {
                        let n = |x: f32| (if x.is_nan() { 0.0 } else { num::rndne32(x.clamp(0.0, 1.0) * 65535.0) }) as u32 & 0xFFFF;
                        Some(n(fa) | n(fb) << 16)
                    }
                    "v_cvt_pk_u8_f32" => {
                        let x = if fa.is_nan() { 0.0 } else { fa.clamp(0.0, 255.0) };
                        let at = 8 * (b & 3);
                        Some(c & !(0xFF << at) | (num::rndne32(x) as u32) << at)
                    }
                    _ => None,
                };
                match value {
                    Some(x) => {
                        r = x;
                        match dty {
                            Ty::F32 if num::nan32(r) => t |= NAN,
                            Ty::F16 if num::nan16(r as u16) => t |= OPAQUE,
                            Ty::Bits if name == "v_cvt_pkrtz_f16_f32" && (fa.is_nan() || fb.is_nan()) => t |= OPAQUE,
                            _ => {}
                        }
                        if src_ty(name, 0) != Ty::Bits && st & NAN != 0 && dty == Ty::Bits && name.contains("pk") {
                            t |= OPAQUE;
                        }
                        if src_ty(name, 0) == Ty::Bits {
                            t |= plain(st);
                        }
                        true
                    }
                    None => false,
                }
            } else if let Some(x) = cube(stem, a, b, c).filter(|_| dty == Ty::F32) {
                r = x;
                t = st & (APPROX | OPAQUE);
                true
            } else if dty == Ty::F32 {
                let float = |w: u32, i: usize| f32::from_bits(if i >= v.src.len() || src_ty(name, i) == Ty::F32 { num::flush32(w) } else { w });
                match fop(stem, float(a, 0), float(b, 1), float(c, 2)) {
                    Some((x, own)) => {
                        r = x.to_bits();
                        t = st & (APPROX | OPAQUE) | own;
                        true
                    }
                    None => false,
                }
            } else if dty == Ty::F16 {
                let (fa, fb, fc) = (f16_to_f32(a as u16), f16_to_f32(b as u16), f16_to_f32(c as u16));
                match fop(stem, fa, fb, fc) {
                    Some((_, own)) => {
                        let exact = match stem {
                            "add" => Some(f64::from(fa) + f64::from(fb)),
                            "sub" => Some(f64::from(fa) - f64::from(fb)),
                            "subrev" => Some(f64::from(fb) - f64::from(fa)),
                            "mul" => Some(f64::from(fa) * f64::from(fb)),
                            "fma" | "fmac" | "fmamk" | "fmaak" => Some(num::fma_odd(f64::from(fa), f64::from(fb), f64::from(fc))),
                            "mac" | "mad" | "madmk" | "madak" => {
                                let p = f16_to_f32(f64_to_f16(f64::from(fa) * f64::from(fb), round16 == 3));
                                Some(f64::from(p) + f64::from(fc))
                            }
                            // The exponent is the low half as an i16, past every half's range at 100.
                            "ldexp" => Some(f64::from(fa) * 2f64.powi(i32::from(b as u16 as i16).clamp(-100, 100))),
                            _ => None,
                        };
                        let wide = match exact {
                            Some(x) => x,
                            None => f64::from(fop(stem, fa, fb, fc).map_or(0.0, |p| p.0)),
                        };
                        if !matches!(round16, 0 | 3) {
                            false
                        } else {
                            r = u32::from(f64_to_f16(wide, round16 == 3));
                            if stem == "ldexp" && num::nan16(a as u16) {
                                r = a & 0xFFFF;
                            }
                            if stem == "fract" && r == 0x3C00 {
                                r = 0x3BFF;
                            }
                            t = st & (APPROX | OPAQUE) | own;
                            true
                        }
                    }
                    None => false,
                }
            } else {
                false
            };
            if !done {
                return self.unsupported(inst, name);
            }
            match dty {
                Ty::F32 => {
                    let mut x = f32::from_bits(r);
                    // With IEEE_MODE clear, as the silicon cases run, omod leaves a NaN as it is.
                    if v.omod != 0 && !x.is_nan() {
                        // A denormal flushes before omod scales it: cube's face coordinates
                        // come out as the source bits, a denormal one included.
                        x = num::flushed(x);
                        let by = match v.omod {
                            1 => 2.0,
                            2 => 4.0,
                            _ => 0.5,
                        };
                        if x == 0.0 {
                            x = 0.0;
                        }
                        x = num::settled(x * by, f64::from(x) * f64::from(by));
                    }
                    if v.clamp {
                        x = clamp01(x);
                    }
                    if v.omod != 0 || v.clamp {
                        r = x.to_bits();
                    }
                    if num::nan32(r) {
                        t |= NAN;
                    }
                }
                Ty::F16 => {
                    if v.clamp {
                        let x = num::clamp01(f64::from(f16_to_f32(r as u16)));
                        r = u32::from(f64_to_f16(x, round16 == 3));
                    }
                    if num::nan16(r as u16) {
                        t |= OPAQUE;
                    }
                }
                Ty::Bits => {
                    if v.clamp && !matches!(name, "v_add_nc_u32" | "v_sub_nc_u32") {
                        return self.unsupported(inst, "an integer operation with clamp");
                    }
                    if v.clamp {
                        let (x, y) = (u64::from(a), u64::from(b));
                        r = if name == "v_add_nc_u32" { (x + y).min(u64::from(u32::MAX)) as u32 } else { a.saturating_sub(b) };
                    }
                }
            }
            let oldv = old.v as u32;
            let partial = writes_half(name);
            let value = match v.sdwa {
                Some(s) => {
                    if s.dst_sel != 6 {
                        t |= plain(old.t) * u8::from(s.dst_unused == 2);
                        o = 0;
                    }
                    place(oldv, if partial { r & 0xFFFF } else { r }, s.dst_sel, s.dst_unused)
                }
                None if partial => {
                    t |= plain(old.t);
                    o = 0;
                    into_half(oldv, r, dst_hi)
                }
                None => r,
            };
            out[lane] = Some(Val { v: u64::from(value), t, o });
        }
        self.commit(d, out, None);
        Ok(())
    }

    fn compare(&mut self, inst: &Instruction, name: &str, v: &Valu) -> Result<(), Trap> {
        let cmpx = name.starts_with("v_cmpx_");
        let body = name.strip_prefix(if cmpx { "v_cmpx_" } else { "v_cmp_" }).unwrap_or("");
        let Some((op, ty)) = body.rsplit_once('_') else {
            return self.unsupported(inst, name);
        };
        let vop3 = inst.encoding == crate::gfx10::Encoding::Vop3;
        let half = ty.ends_with("16");
        let mut mask = 0u64;
        let mut t = self.exec_t();
        for lane in self.active() {
            let wide = ty.ends_with("64");
            let hit = if ty == "f64" && op != "class" {
                let (a, at) = self.read_f64(v, 0, lane);
                let (b, bt) = self.read_f64(v, 1, lane);
                t |= at | bt;
                cmp_f(op, a, b)
            } else if wide {
                let a = self.vread64(&v.src[0], lane, ty == "i64");
                let b = self.vread64(&v.src[1], lane, ty == "i64");
                t |= plain(a.t | b.t);
                if ty == "i64" { cmp_i(op, a.v as i64, b.v as i64) } else { cmp_i(op, a.v, b.v) }
            } else {
                let (Some(a), Some(b)) = (self.prepared(name, v, 0, lane, half && vop3), self.prepared(name, v, 1, lane, half && vop3)) else {
                    continue;
                };
                let (mut x, mut y) = (a.v as u32, b.v as u32);
                let float = ty.starts_with('f');
                t |= if float { (a.t | b.t) & (APPROX | OPAQUE) } else { plain(a.t | b.t) };
                if ty == "f32" && op != "class" {
                    (x, y) = (num::flush32(x), num::flush32(y));
                } else if ty == "f32" && num::subnormal32(x) && (y >> 4 ^ y >> 5) & 1 != (y >> 7 ^ y >> 6) & 1 {
                    self.fx.ambiguous += 1;
                }
                match (op, ty) {
                    ("class", "f32") => {
                        t |= plain(b.t);
                        Some(num::class32(x) & y != 0)
                    }
                    ("class", "f16") => {
                        t |= plain(b.t);
                        Some(num::class16(x as u16) & y != 0)
                    }
                    (_, "f32") => cmp_f(op, f32::from_bits(x).into(), f32::from_bits(y).into()),
                    (_, "f16") => cmp_f(op, f16_to_f32(x as u16).into(), f16_to_f32(y as u16).into()),
                    (_, "i32") => cmp_i(op, x as i32, y as i32),
                    (_, "u32") => cmp_i(op, x, y),
                    (_, "i16") => cmp_i(op, x as u16 as i16, y as u16 as i16),
                    (_, "u16") => cmp_i(op, x as u16, y as u16),
                    _ => None,
                }
            };
            let Some(hit) = hit else {
                return self.unsupported(inst, name);
            };
            mask |= u64::from(hit) << lane;
        }
        let dst = match v.dst {
            Some(Operand::Scalar { code, .. }) if !cmpx => code,
            _ if cmpx => EXEC,
            _ => VCC,
        };
        self.set_mask(dst, mask, t);
        Ok(())
    }

    fn fma_mix(&mut self, inst: &Instruction, name: &str, v: &Valu) -> Result<(), Trap> {
        let d = self.vdst(inst, name, v)?;
        let round16 = self.wave.round16();
        if !matches!(round16, 0 | 3) {
            return self.unsupported(inst, "a half precision rounding mode other than nearest or zero");
        }
        for lane in self.active() {
            let mut f = [0f64; 3];
            let mut t = 0u8;
            for (i, slot) in f.iter_mut().enumerate() {
                let is16 = v.opsel_hi >> i & 1 == 1;
                let hi = v.opsel >> i & 1 == 1;
                let val = self.vread(&v.src[i], lane, if is16 { Ty::F16 } else { Ty::F32 });
                t |= val.t & (APPROX | OPAQUE);
                let raw = val.v as u32;
                let mut x = if is16 {
                    // An inline constant is picked from its 32-bit word too: the high half of a float is 0.
                    let h = if hi { raw >> 16 } else { raw & 0xFFFF };
                    f64::from(f16_to_f32(h as u16))
                } else {
                    f64::from(f32::from_bits(num::flush32(raw)))
                };
                if v.neg_hi >> i & 1 == 1 {
                    x = x.abs();
                }
                if v.neg >> i & 1 == 1 {
                    x = -x;
                }
                *slot = x;
            }
            let old = self.vgpr(d, lane);
            let (r, t) = match name {
                "v_fma_mix_f32" => {
                    let mut x = num::settled((f[0] as f32).mul_add(f[1] as f32, f[2] as f32), f[0].mul_add(f[1], f[2]));
                    if v.clamp {
                        x = clamp01(x);
                    }
                    let bits = x.to_bits();
                    (bits, t | if num::nan32(bits) { NAN } else { 0 })
                }
                _ => {
                    let mut x = num::fma_odd(f[0], f[1], f[2]);
                    if v.clamp {
                        x = num::clamp01(x);
                    }
                    let h = u32::from(f64_to_f16(x, round16 == 3));
                    let t = t | plain(old.t) | if num::nan16(h as u16) { OPAQUE } else { 0 };
                    let oldv = old.v as u32;
                    (into_half(oldv, h, name == "v_fma_mixhi_f16"), t)
                }
            };
            self.set_v(d, lane, r, t, 0);
        }
        Ok(())
    }

    /// The 4x8 integer dots: four byte products and the accumulator summed exactly, then
    /// saturated when clamped (RX 9070 XT) or wrapped. `c` forms accumulate into the
    /// destination.
    fn integer_dot(&mut self, inst: &Instruction, name: &str, v: &Valu) -> Result<(), Trap> {
        let signed = match name {
            "v_dot4_i32_i8" | "v_dot4c_i32_i8" => true,
            "v_dot4_u32_u8" | "v_dot4c_u32_u8" => false,
            // 2x16 and 8x4 have no card case yet, and two 16-bit products can overflow 32 bits.
            _ => return self.unsupported(inst, name),
        };
        let d = self.vdst(inst, name, v)?;
        if v.sdwa.is_some() {
            return self.unsupported(inst, "an integer dot with SDWA");
        }
        if inst.encoding == crate::gfx10::Encoding::Vop3p && (v.opsel != 0 || v.opsel_hi != 7 || v.neg != 0 || v.neg_hi != 0) {
            return self.unsupported(inst, "an integer dot with op_sel or neg");
        }
        if v.src.iter().any(|op| matches!(op, Operand::Const(240..=248))) {
            return self.unsupported(inst, "an integer dot with a float inline constant");
        }
        let accumulates = name.starts_with("v_dot4c");
        'lane: for lane in self.active() {
            let mut src = [Val::default(); 3];
            for (i, slot) in src.iter_mut().enumerate().take(if accumulates { 2 } else { 3 }) {
                match self.prepared(name, v, i, lane, false) {
                    Some(val) => *slot = val,
                    // DPP reading a disabled lane: the lane keeps its value.
                    None => continue 'lane,
                }
            }
            if accumulates {
                src[2] = self.vgpr(d, lane);
            }
            let (a, b, c) = (src[0].v as u32, src[1].v as u32, src[2].v as u32);
            let byte = |x: u32, i: u32| {
                let x = x >> (8 * i) & 0xFF;
                if signed { i64::from(x as u8 as i8) } else { i64::from(x) }
            };
            let exact = (0..4).map(|i| byte(a, i) * byte(b, i)).sum::<i64>() + if signed { i64::from(c as i32) } else { i64::from(c) };
            let r = match (v.clamp, signed) {
                (true, true) => exact.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as u32,
                (true, false) => exact.min(i64::from(u32::MAX)) as u32,
                (false, _) => exact as u32,
            };
            self.set_v(d, lane, r, plain(src[0].t | src[1].t | src[2].t), 0);
        }
        Ok(())
    }

    fn packed(&mut self, inst: &Instruction, name: &str, v: &Valu) -> Result<(), Trap> {
        let d = self.vdst(inst, name, v)?;
        let round16 = self.wave.round16();
        let Some(op) = name.strip_prefix("v_pk_") else {
            return self.unsupported(inst, name);
        };
        let float = op.ends_with("_f16");
        let vop3p = inst.encoding == crate::gfx10::Encoding::Vop3p;
        if float && !matches!(round16, 0 | 3) {
            return self.unsupported(inst, "a half precision rounding mode other than nearest or zero");
        }
        for lane in self.active() {
            let mut raw = [0u32; 3];
            let mut t = 0u8;
            if op == "fmac_f16" {
                let old = self.vgpr(d, lane);
                raw[2] = old.v as u32;
                t |= plain(old.t);
            }
            for (i, slot) in raw.iter_mut().enumerate().take(v.src.len().min(3)) {
                let val = self.vread(&v.src[i], lane, if float { Ty::F16 } else { Ty::Bits });
                t |= plain(val.t);
                // An inline constant is one 32-bit word that op_sel picks a half of: an integer
                // sign-extended, a float code its f32 word, or in an f16 op its half encoding.
                *slot = val.v as u32;
            }
            let mut out = 0u32;
            for half in 0..2u32 {
                let pick = |i: usize| {
                    let sel = if half == 0 { v.opsel } else { v.opsel_hi };
                    let hi = if vop3p { sel >> i & 1 == 1 } else { half == 1 };
                    (if hi { raw[i] >> 16 } else { raw[i] & 0xFFFF }) as u16
                };
                let neg = if half == 0 { v.neg } else { v.neg_hi };
                let fl = |i: usize| {
                    let x = f64::from(f16_to_f32(pick(i)));
                    if neg >> i & 1 == 1 { -x } else { x }
                };
                let r: u16 = match op {
                    "add_f16" => f64_to_f16(fl(0) + fl(1), round16 == 3),
                    "sub_f16" => f64_to_f16(fl(0) - fl(1), round16 == 3),
                    "mul_f16" => f64_to_f16(fl(0) * fl(1), round16 == 3),
                    "fma_f16" | "fmac_f16" => f64_to_f16(num::fma_odd(fl(0), fl(1), fl(2)), round16 == 3),
                    "min_f16" => f64_to_f16(f64::from(num::min32(fl(0) as f32, fl(1) as f32)), false),
                    "max_f16" => f64_to_f16(f64::from(num::max32(fl(0) as f32, fl(1) as f32)), false),
                    "add_u16" | "add_i16" => pick(0).wrapping_add(pick(1)),
                    "sub_u16" | "sub_i16" => pick(0).wrapping_sub(pick(1)),
                    "mul_lo_u16" => pick(0).wrapping_mul(pick(1)),
                    "lshlrev_b16" => pick(1) << (pick(0) & 15),
                    "lshrrev_b16" => pick(1) >> (pick(0) & 15),
                    "ashrrev_i16" => ((pick(1) as i16) >> (pick(0) & 15)) as u16,
                    "max_u16" => pick(0).max(pick(1)),
                    "min_u16" => pick(0).min(pick(1)),
                    "max_i16" => (pick(0) as i16).max(pick(1) as i16) as u16,
                    "min_i16" => (pick(0) as i16).min(pick(1) as i16) as u16,
                    "mad_u16" | "mad_i16" => pick(0).wrapping_mul(pick(1)).wrapping_add(pick(2)),
                    _ => return self.unsupported(inst, name),
                };
                let r = if float && v.clamp {
                    let x = f64::from(f16_to_f32(r));
                    f64_to_f16(num::clamp01(x), false)
                } else {
                    r
                };
                if float && num::nan16(r) {
                    t |= OPAQUE;
                }
                out |= u32::from(r) << (16 * half);
            }
            self.set_v(d, lane, out, t, 0);
        }
        Ok(())
    }
}
