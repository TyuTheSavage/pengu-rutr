use super::num::{self, f16_to_f32, f32_to_f16};
use super::{APPROX, Machine, OPAQUE, PCREL, Trap, Val, address, into_half, plain, regs};
use crate::gfx10::fields::{data_dwords, ds_pair};
use crate::gfx10::sp3::BUFFER_FORMATS;
use crate::gfx10::{Fields, Instruction, NULL, Operand};

fn extend(value: u32, bytes: usize, signed: bool) -> u32 {
    match (signed, bytes) {
        (true, 1) => value as u8 as i8 as i32 as u32,
        (true, _) => value as u16 as i16 as i32 as u32,
        _ => value,
    }
}

fn narrow_bytes(name: &str) -> Option<(usize, bool)> {
    let signed = name.contains("_sbyte") || name.contains("_sshort") || name.contains("_i8") || name.contains("_i16");
    if name.contains("byte") || name.contains("_b8") || name.contains("_u8") || name.contains("_i8") {
        Some((1, signed))
    } else if name.contains("short") || name.contains("_b16") || name.contains("_u16") || name.contains("_i16") {
        Some((2, signed))
    } else {
        None
    }
}

fn components(name: &str) -> usize {
    if name.ends_with("_xyzw") {
        4
    } else if name.ends_with("_xyz") {
        3
    } else if name.ends_with("_xy") {
        2
    } else {
        1
    }
}

fn atomic(name: &str, old: u64, x: u64, cmp: u64, wide: bool) -> Option<u64> {
    let op = name.rsplit("atomic_").next()?.trim_end_matches("_x2");
    let op = op.trim_end_matches("_rtn");
    let sx = |v: u64| if wide { v as i64 } else { i64::from(v as u32 as i32) };
    let mask = if wide { u64::MAX } else { 0xFFFF_FFFF };
    let float = |pick: fn(f64, f64) -> f64| {
        if wide {
            pick(f64::from_bits(old), f64::from_bits(x)).to_bits()
        } else {
            u64::from((pick(f64::from(f32::from_bits(old as u32)), f64::from(f32::from_bits(x as u32))) as f32).to_bits())
        }
    };
    Some(
        match op {
            "swap" => x,
            "fmin" | "fmax" if !wide => {
                let pick = if op == "fmin" { num::min32 } else { num::max32 };
                let (a, b) = (f32::from_bits(num::flush32(old as u32)), f32::from_bits(num::flush32(x as u32)));
                u64::from(num::flushed(pick(a, b)).to_bits())
            }
            "fmin" => float(|old, x| if x < old || old.is_nan() { x } else { old }),
            "fmax" => float(|old, x| if x > old || old.is_nan() { x } else { old }),
            "fadd" => float(|old, x| old + x),
            "cmpswap" => {
                if old == cmp {
                    x
                } else {
                    old
                }
            }
            "add" => old.wrapping_add(x),
            "sub" => old.wrapping_sub(x),
            "smin" => {
                if sx(x) < sx(old) {
                    x
                } else {
                    old
                }
            }
            "umin" => old.min(x),
            "smax" => {
                if sx(x) > sx(old) {
                    x
                } else {
                    old
                }
            }
            "umax" => old.max(x),
            "and" => old & x,
            "or" => old | x,
            "xor" => old ^ x,
            "inc" => {
                if old >= x {
                    0
                } else {
                    old + 1
                }
            }
            "dec" => {
                if old == 0 || old > x {
                    x
                } else {
                    old - 1
                }
            }
            _ => return None,
        } & mask,
    )
}

#[derive(Clone, Copy)]
struct Format {
    widths: [u32; 4],
    kind: u8,
}

impl Format {
    fn one(self) -> u32 {
        if matches!(self.kind, 4 | 5) { 1 } else { 1f32.to_bits() }
    }
}

fn format(fmt: u32) -> Option<Format> {
    let (bits, kind) = BUFFER_FORMATS.get(fmt as usize)?.rsplit_once('_')?;
    let kind = ["UNORM", "SNORM", "USCALED", "SSCALED", "UINT", "SINT", "FLOAT"].iter().position(|&k| k == kind)?;
    let mut widths = [0; 4];
    for (width, token) in widths.iter_mut().zip(bits.rsplit('_')) {
        *width = token.parse().ok()?;
    }
    Some(Format { widths, kind: kind as u8 })
}

fn small_float(bits: u32, mantissa: u32) -> f32 {
    let e = bits >> mantissa & 0x1F;
    let m = bits & ((1 << mantissa) - 1);
    let half = (e << 10 | m << (10 - mantissa)) as u16;
    f16_to_f32(half)
}

fn decode_channel(raw: u32, width: u32, kind: u8) -> (u32, u8) {
    let signed = if width >= 32 { raw as i32 } else { ((raw << (32 - width)) as i32) >> (32 - width) };
    match kind {
        0 => {
            let max = if width >= 32 { u32::MAX } else { (1 << width) - 1 };
            ((raw as f32 / max as f32).to_bits(), APPROX)
        }
        1 => {
            let max = (1u32 << (width - 1)) - 1;
            ((signed as f32 / max as f32).max(-1.0).to_bits(), APPROX)
        }
        2 => ((raw as f32).to_bits(), 0),
        3 => ((signed as f32).to_bits(), 0),
        4 => (raw, 0),
        5 => (signed as u32, 0),
        _ => match width {
            32 => (raw, 0),
            16 => (f16_to_f32(raw as u16).to_bits(), 0),
            11 => (small_float(raw, 6).to_bits(), 0),
            10 => (small_float(raw, 5).to_bits(), 0),
            _ => (0, OPAQUE),
        },
    }
}

fn encode_channel(value: u32, width: u32, kind: u8) -> (u32, u8) {
    let f = f32::from_bits(value);
    let mask = if width >= 32 { u32::MAX } else { (1 << width) - 1 };
    match kind {
        // A SCALED store converts as the NORM one does: USCALED as UNORM, SSCALED as SNORM.
        // Measured bit for bit on RDNA2 (GFX1036, 16_USCALED and 16_SSCALED against 16_UNORM and
        // 16_SNORM) and on an RX 9070 XT's typed store, every SCALED format it has.
        0 | 2 => {
            let x = if f.is_nan() { 0.0 } else { f.clamp(0.0, 1.0) };
            ((f64::from(x) * f64::from(mask)).round() as u32 & mask, APPROX)
        }
        1 | 3 => {
            let max = (1u32 << (width - 1)) - 1;
            let x = if f.is_nan() { 0.0 } else { f.clamp(-1.0, 1.0) };
            ((f64::from(x) * f64::from(max)).round() as i32 as u32 & mask, APPROX)
        }
        4 => (value.min(mask), 0),
        5 => {
            if width >= 32 {
                (value, 0)
            } else {
                let lim = (1i32 << (width - 1)) - 1;
                ((value as i32).clamp(-lim - 1, lim) as u32 & mask, 0)
            }
        }
        _ => match width {
            32 => (value, 0),
            16 => (u32::from(typed_store_half(value)), 0),
            // A finite value as an RX 9070 XT's typed store has it; RDNA2 (GFX1036) stores a
            // finite negative as 0 and 1.0 as the half's bits, alike. NaN and the infinities are
            // not measured on RDNA2: OPAQUE.
            11 | 10 => (typed_store_small(value, width - 5), if f.is_finite() { 0 } else { OPAQUE }),
            _ => (0, OPAQUE),
        },
    }
}

/// A packed 11- or 10-bit FLOAT channel (`mantissa` 6 or 5 bits): the half's exponent and the
/// high mantissa bits, toward zero; a NaN keeps its high payload bits, at least 1; with no sign
/// bit, a negative value (-0 and -Inf included) is 0.
fn typed_store_small(bits: u32, mantissa: u32) -> u32 {
    if num::nan32(bits) {
        0x1f << mantissa | ((bits & 0x7f_ffff) >> (23 - mantissa)).max(1)
    } else if bits >> 31 != 0 {
        0
    } else {
        u32::from(f32_to_f16(f32::from_bits(bits), true)) >> (10 - mantissa)
    }
}

fn typed_store_half(bits: u32) -> u16 {
    // RDNA2's typed store narrows toward zero regardless of the VALU's FP16 MODE.
    // The format conversion keeps the sign and high payload bits, including signaling NaNs.
    if num::nan32(bits) {
        let sign = (bits >> 16) as u16 & 0x8000;
        let payload = ((bits >> 13) as u16 & 0x03ff).max(1);
        sign | 0x7c00 | payload
    } else {
        f32_to_f16(f32::from_bits(bits), true)
    }
}

/// A channel of a `d16` formatted load, narrowed to the half the register gets. Measured on RDNA2
/// (GFX1036) and alike on GFX12: an integer saturates to 16 bits, a float narrows toward zero
/// and keeps the sign and high payload bits of a NaN, signaling ones included, as a typed store does.
/// A SCALED integer rounds to the nearest half, ties to even, and saturates at 65504 (GFX12).
pub fn d16_load_half(bits: u32, kind: u8) -> u16 {
    match kind {
        2 | 3 => match f32_to_f16(f32::from_bits(bits), false) {
            0x7c00 => 0x7bff,
            0xfc00 => 0xfbff,
            half => half,
        },
        4 => bits.min(0xffff) as u16,
        5 => (bits as i32).clamp(-0x8000, 0x7fff) as u16,
        _ => typed_store_half(bits),
    }
}

/// The format of a T# (word 1 bits 20-28), and its texel's bytes. The title's T#s number formats
/// as GFX11 does (mesa's gfx11-rsrc.json): 20 is 32_UINT on R32_UINT views, 22 32_FLOAT, 29
/// 16_16_FLOAT, 30 10_11_11_FLOAT on R11G11B10_FLOAT, 42 8_8_8_8_UNORM, 57 16_16_16_16_FLOAT, 63
/// 32_32_32_32_FLOAT and 67 5_9_9_9_FLOAT on RGB9E5 views, each on a resource of that DXGI
/// format in a capture's targets.txt. `kind` 7 is the shared-exponent 5_9_9_9.
fn image_format(fmt: u32) -> Option<(Format, usize)> {
    let f = match fmt {
        0..=29 => format(fmt)?,
        30 => format(36)?,
        31 => format(43)?,
        32..=35 => format([44, 45, 48, 49][(fmt - 32) as usize])?,
        36..=63 => format(fmt + 14)?,
        67 => Format { widths: [9, 9, 9, 5], kind: 7 },
        _ => return None,
    };
    Some((f, f.widths.iter().sum::<u32>() as usize / 8))
}

/// A texel's channels x to w as an image load gives them before the T#'s swizzle, each with its
/// taint: a channel the format lacks is 0, and 1 for w.
fn decode_texel(f: Format, bits: u128) -> [(u32, u8); 4] {
    if f.kind == 7 {
        let scale = (f64::from((bits >> 27) as u32 & 0x1f) - 24.0).exp2();
        let m = |k: u32| ((f64::from((bits >> (9 * k)) as u32 & 0x1ff) * scale) as f32).to_bits();
        return [(m(0), 0), (m(1), 0), (m(2), 0), (1f32.to_bits(), 0)];
    }
    let one = f.one();
    let mut at = 0;
    std::array::from_fn(|c| {
        let width = f.widths[c];
        if width == 0 {
            return (if c == 3 { one } else { 0 }, 0);
        }
        let raw = (bits >> at) as u32 & if width >= 32 { u32::MAX } else { (1 << width) - 1 };
        at += width;
        decode_channel(raw, width, f.kind)
    })
}

/// The texel an image store of channels x to w writes, and its taint.
fn encode_texel(f: Format, values: [u32; 4]) -> (u128, u8) {
    if f.kind == 7 {
        // D3D's RGB9E5 rule (round to nearest); the card's own rounding is not measured: APPROX.
        let c = values.map(|v| {
            let x = f32::from_bits(v);
            if x.is_nan() { 0.0 } else { f64::from(x).clamp(0.0, 511.0 / 512.0 * 65536.0) }
        });
        let most = c[0].max(c[1]).max(c[2]);
        let mut e = (most.log2().floor().max(-16.0) + 16.0) as i32;
        if (most / f64::from(e - 24).exp2() + 0.5).floor() >= 512.0 {
            e += 1;
        }
        let m = |x: f64| ((x / f64::from(e - 24).exp2() + 0.5).floor() as u128).min(0x1ff);
        return (m(c[0]) | m(c[1]) << 9 | m(c[2]) << 18 | (e as u128) << 27, APPROX);
    }
    let (mut bits, mut t, mut at) = (0u128, 0u8, 0);
    for (c, &width) in f.widths.iter().enumerate().filter(|(_, w)| **w != 0) {
        let (raw, rt) = encode_channel(values[c], width, f.kind);
        bits |= u128::from(raw) << at;
        t |= rt;
        at += width;
    }
    (bits, t)
}

fn swizzle(sel: u32, chans: &[(u32, u8); 4], one: u32) -> (u32, u8) {
    match sel {
        0 => (0, 0),
        1 => (one, 0),
        4..=7 => chans[sel as usize - 4],
        _ => (0, OPAQUE),
    }
}

struct View {
    va: u64,
    stride: u32,
    records: u32,
    w3: u32,
    t: u8,
    pc: bool,
    origins: [u64; 4],
}

impl Machine<'_> {
    fn view(&self, rsrc: u8) -> View {
        let r = self.sgprs4(rsrc);
        View {
            va: r[0].v | (r[1].v & 0xFFFF) << 32,
            stride: r[1].v as u32 >> 16 & 0x3FFF,
            records: r[2].v as u32,
            w3: r[3].v as u32,
            t: address(r[0].t | r[1].t | r[2].t | r[3].t),
            pc: r[1].t & PCREL != 0,
            origins: [r[0].o, r[1].o, r[2].o, r[3].o],
        }
    }

    /// The OOB_SELECT check as measured on RDNA2: an access is in range only whole (a dword the
    /// limit cuts is neither written nor read; a formatted access spans its element), the
    /// structured check (mode 0) takes `voffset + inst_offset` (not `soffset`) against the stride,
    /// and the raw check (mode 3) takes the full byte offset against `num_records`, never the
    /// index.
    fn in_range(&self, view: &View, index: u32, offset: u32, bytes: u32, indexed: bool) -> bool {
        let records = u64::from(view.records);
        let end = u64::from(offset) + u64::from(bytes);
        let idx = if indexed { u64::from(index) < records } else { records != 0 };
        match view.w3 >> 28 & 3 {
            0 => idx && end <= u64::from(view.stride),
            1 => idx,
            2 => records != 0,
            _ => end <= records,
        }
    }

    pub(crate) fn texels(&mut self, inst: &Instruction, name: &str, fields: &Fields) -> Result<(), Trap> {
        let &Fields::Image { data: Operand::Vector { reg: d, .. }, ref addr, rsrc: Operand::Scalar { code, .. }, dmask, dim, a16, d16, .. } = fields else {
            return self.unsupported(inst, "an image access without VGPR data or SGPR resource");
        };
        if dim != 1 || d16 || !matches!(name, "image_load" | "image_store") {
            return self.unsupported(inst, &format!("{name} of dim {dim}{} on a host that holds images", if d16 { " d16" } else { "" }));
        }
        let w = self.sgprs4(code).map(|x| x.v as u32);
        let base = (u64::from(w[0]) | u64::from(w[1] & 0xff) << 32) << 8;
        let (width, height) = ((w[1] >> 30 | (w[2] & 0xfff) << 2) + 1, (w[2] >> 14 & 0xffff) + 1);
        let Some((format, bytes)) = image_format(w[1] >> 20 & 0x1ff) else {
            return self.unsupported(inst, &format!("image format {}", w[1] >> 20 & 0x1ff));
        };
        let dmask = if dmask == 0 { 1 } else { dmask };
        let et = self.exec_t();
        for lane in self.active() {
            let mut ct = 0;
            let coords: Vec<u32> = regs(addr)
                .map(|r| {
                    let c = self.vgpr(r, lane);
                    ct |= c.t;
                    c.v as u32
                })
                .collect();
            let (x, y) = if a16 { (coords[0] & 0xffff, coords[0] >> 16) } else { (coords[0], coords.get(1).copied().unwrap_or(0)) };
            let inside = x < width && y < height;
            let enabled = (0..4).filter(|c| dmask >> c & 1 != 0);
            if name == "image_store" {
                // shortcut: a channel dmask leaves out is stored as 0; no store of ours leaves one out.
                let mut values = [0u32; 4];
                for (k, c) in enabled.enumerate() {
                    values[c] = self.vgpr(d.wrapping_add(k as u8), lane).v as u32;
                }
                if inside {
                    let texel = encode_texel(format, values).0.to_le_bytes();
                    self.host.store_texel(inst.offset, lane, base, x, y, &texel[..bytes]);
                }
                continue;
            }
            let mut raw = [0u8; 16];
            if inside && !self.host.texel(base, x, y, &mut raw[..bytes]) {
                return Err(Trap::Fault { offset: inst.offset, addr: base, len: bytes as u32, write: false, lane: Some(lane as u8), origins: [0; 6] });
            }
            let channels = decode_texel(format, u128::from_le_bytes(raw));
            let t = plain(ct) | et;
            for (k, c) in enabled.enumerate() {
                let (v, vt) = if inside { swizzle(w[3] >> (3 * c) & 7, &channels, format.one()) } else { (0, 0) };
                self.host.loaded(lane, v);
                self.wave.put_v(usize::from(d.wrapping_add(k as u8)), lane, v, vt | t, 0);
            }
        }
        Ok(())
    }

    pub(crate) fn buffer(&mut self, inst: &Instruction, name: &str, fields: &Fields) -> Result<(), Trap> {
        if name.ends_with("_inv") {
            return Ok(());
        }
        let &Fields::Buffer { data, addr, rsrc, soffset, offset, offen, idxen, format: fmt, lds, cache, .. } = fields else {
            return self.unsupported(inst, name);
        };
        let (Operand::Scalar { code: rsrc, .. }, Operand::Vector { reg: areg, .. }) = (rsrc, addr) else {
            return self.unsupported(inst, name);
        };
        if lds {
            return self.unsupported(inst, "a buffer load into LDS");
        }
        let Some(d) = data.and_then(Operand::vgpr) else {
            return self.unsupported(inst, name);
        };
        let view = self.view(rsrc);
        self.pc_address = view.pc;
        let soff = self.scalar(&soffset);
        let formatted = name.contains("_format_") || fmt.is_some();
        let store = name.contains("_store_");
        let is_atomic = name.contains("_atomic_");
        let d16 = name.contains("_d16_");
        // `_d16_hi`: the one half is the register's high half, the low half stays (GFX1036).
        let d16_hi = name.contains("_d16_hi");
        let add_tid = view.w3 >> 23 & 1 == 1;
        for lane in self.active() {
            let none = Val::default();
            let (vindex, voffset) = match (idxen, offen) {
                (true, true) => (self.vgpr(areg, lane), self.vgpr(areg.wrapping_add(1), lane)),
                (true, false) => (self.vgpr(areg, lane), none),
                (false, true) => (none, self.vgpr(areg, lane)),
                (false, false) => (none, none),
            };
            let index = if add_tid { (vindex.v as u32).wrapping_add(lane as u32) } else { vindex.v as u32 };
            let local_off = (voffset.v as u32).wrapping_add(u32::from(offset));
            let byte_off = local_off.wrapping_add(soff.v as u32);
            let at = view.va.wrapping_add(u64::from(index) * u64::from(view.stride)).wrapping_add(u64::from(byte_off));
            let check_off = if view.w3 >> 28 & 3 == 0 { local_off } else { byte_off };
            let t = view.t | plain(vindex.t | voffset.t | soff.t);
            let l = Some(lane as u8);
            let indexed = idxen || add_tid;
            let [o0, o1, o2, o3] = view.origins;
            let origins = [o0, o1, o2, o3, vindex.o, voffset.o];
            self.viewed(inst, lane as u8, origins);

            if formatted {
                let n = components(name);
                let Some(f) = format(fmt.map_or(view.w3 >> 12 & 0x7F, u32::from)) else {
                    if !store {
                        for c in 0..n.div_ceil(if d16 { 2 } else { 1 }) {
                            self.set_v(d.wrapping_add(c as u8), lane, 0, t | OPAQUE, 0);
                        }
                    }
                    continue;
                };
                let bytes = f.widths.iter().sum::<u32>() / 8;
                let ok = self.in_range(&view, index, check_off, bytes, indexed);
                if store {
                    if !ok {
                        continue;
                    }
                    let mut values = [0u32; 4];
                    let mut wt = t;
                    for c in (0..n).filter(|&c| f.widths[c] != 0) {
                        let x = self.vgpr(d.wrapping_add((if d16 { c / 2 } else { c }) as u8), lane);
                        values[c] = if d16 {
                            let h = if c % 2 == 1 || d16_hi { x.v as u32 >> 16 } else { x.v as u32 & 0xFFFF };
                            match f.kind {
                                4 => h,
                                5 => h as u16 as i16 as u32,
                                _ => f16_to_f32(h as u16).to_bits(),
                            }
                        } else {
                            x.v as u32
                        };
                        wt |= plain(x.t);
                    }
                    let (packed, own) = encode_texel(f, values);
                    self.store(inst, at, &packed.to_le_bytes()[..bytes as usize], wt | own, l, origins)?;
                    continue;
                }
                let mut chans = [(0u32, 0u8); 4];
                if ok {
                    let mut raw = [0u8; 16];
                    let mt = self.load(inst, at, &mut raw[..bytes as usize], l, origins)?;
                    chans = decode_texel(f, u128::from_le_bytes(raw));
                    for (chan, &w) in chans.iter_mut().zip(&f.widths) {
                        if w != 0 {
                            chan.1 |= mt;
                        }
                    }
                }
                let out: [(u32, u8); 4] = std::array::from_fn(|c| {
                    let sel = view.w3 >> (3 * c) & 7;
                    if c < n && (ok || sel == 1) { swizzle(sel, &chans, f.one()) } else { (0, 0) }
                });
                if d16_hi {
                    let held = self.vgpr(d, lane);
                    let half = u32::from(d16_load_half(out[0].0, f.kind));
                    self.set_v(d, lane, into_half(held.v as u32, half, true), t | plain(out[0].1 | held.t), 0);
                } else if d16 {
                    for r in 0..n.div_ceil(2) {
                        let lo = d16_load_half(out[2 * r].0, f.kind);
                        // An odd last channel leaves the register's high half as it was.
                        let (hi, ht) = if 2 * r + 1 < n {
                            (u32::from(d16_load_half(out[2 * r + 1].0, f.kind)), out[2 * r + 1].1)
                        } else {
                            let held = self.vgpr(d.wrapping_add(r as u8), lane);
                            (held.v as u32 >> 16, held.t)
                        };
                        let ht = out[2 * r].1 | ht;
                        self.set_v(d.wrapping_add(r as u8), lane, u32::from(lo) | hi << 16, t | plain(ht), 0);
                    }
                } else {
                    for (c, &(value, vt)) in out.iter().enumerate().take(n) {
                        self.set_v(d.wrapping_add(c as u8), lane, value, t | vt, 0);
                    }
                }
                continue;
            }

            if is_atomic {
                let wide = name.ends_with("_x2");
                let bytes = if wide { 8 } else { 4 };
                if !self.in_range(&view, index, check_off, bytes, indexed) {
                    if cache.glc {
                        self.set_v64(d, lane, 0, t, wide);
                    }
                    continue;
                }
                let mut raw = [0u8; 8];
                let mt = self.load(inst, at, &mut raw[..bytes as usize], l, origins)?;
                let old = u64::from_le_bytes(raw);
                let cmp = if name.contains("cmpswap") { self.vgprs(d.wrapping_add(1 + u8::from(wide)), lane, wide).v } else { 0 };
                let xt = (0..4).fold(0, |m, k| m | self.wave.vt[usize::from(d.wrapping_add(k))][lane]);
                let Some(new) = atomic(name, old, self.vgprs(d, lane, wide).v, cmp, wide) else {
                    return self.unsupported(inst, name);
                };
                self.store(inst, at, &new.to_le_bytes()[..bytes as usize], t | mt | xt | OPAQUE, l, origins)?;
                if cache.glc {
                    self.set_v64(d, lane, old, t | mt | OPAQUE, wide);
                }
                continue;
            }

            if let Some((bytes, signed)) = narrow_bytes(name) {
                let ok = self.in_range(&view, index, check_off, bytes as u32, indexed);
                if store {
                    if ok {
                        let x = self.vgpr(d, lane);
                        self.store(inst, at, &(x.v as u32).to_le_bytes()[..bytes], t | x.t, l, origins)?;
                    }
                } else {
                    let mut raw = [0u8; 4];
                    let mt = if ok { self.load(inst, at, &mut raw[..bytes], l, origins)? } else { 0 };
                    self.set_v(d, lane, extend(u32::from_le_bytes(raw), bytes, signed), t | mt, 0);
                }
                continue;
            }

            for k in 0..data_dwords(name) {
                // Each mode keeps the dword's width in one widened addition, as the SPIR-V `within`
                // does, so a dword whose offset wraps past 2^32 is out of range in both offline
                // paths: mode 0 against the stride, mode 3 against num_records (1 and 2 check no
                // offset). How the card bounds such a dword is not measured.
                let ok = self.in_range(&view, index, check_off, 4 * (u32::from(k) + 1), indexed);
                let a = at.wrapping_add(4 * u64::from(k));
                let r = d.wrapping_add(k);
                if store {
                    if ok {
                        let x = self.vgpr(r, lane);
                        self.store(inst, a, &(x.v as u32).to_le_bytes(), t | x.t, l, origins)?;
                    }
                } else if ok {
                    let v = self.load_u32(inst, a, l, origins)?;
                    self.set_v(r, lane, v.v as u32, t | v.t, v.o);
                } else {
                    self.set_v(r, lane, 0, t, 0);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn flat(&mut self, inst: &Instruction, name: &str, fields: &Fields) -> Result<(), Trap> {
        let &Fields::Flat { dst, addr, data, saddr, offset, lds, .. } = fields else {
            return self.unsupported(inst, name);
        };
        if lds || inst.encoding == crate::gfx10::Encoding::Scratch {
            return self.unsupported(inst, name);
        }
        let base = match saddr {
            Some(Operand::Scalar { code, .. }) if code != NULL => {
                let lo = self.get_s(code);
                let hi = self.get_s(code.saturating_add(1));
                Some((lo.v | hi.v << 32, address(lo.t | hi.t), [lo.o, hi.o], hi.t & PCREL != 0))
            }
            _ => None,
        };
        let load = name.contains("_load_");
        let is_atomic = name.contains("_atomic_");
        for lane in self.active() {
            let (mut at, mut t, mut origins) = match base {
                Some((va, t, o, _)) => (va, t, [o[0], o[1], 0, 0, 0, 0]),
                None => (0, 0, [0; 6]),
            };
            self.pc_address = base.is_some_and(|b| b.3);
            if let Some(Operand::Vector { reg: a, dwords }) = addr {
                let lo = self.vgpr(a, lane);
                t |= address(lo.t);
                if dwords >= 2 {
                    let hi = self.vgpr(a.wrapping_add(1), lane);
                    at = at.wrapping_add(lo.v | hi.v << 32);
                    t |= address(hi.t);
                    self.pc_address |= hi.t & PCREL != 0;
                    if base.is_none() {
                        origins = [lo.o, hi.o, 0, 0, 0, 0];
                    }
                } else {
                    at = at.wrapping_add(lo.v);
                    origins[2] = lo.o;
                }
            }
            at = at.wrapping_add(i64::from(offset) as u64);
            let l = Some(lane as u8);
            if is_atomic {
                let wide = name.ends_with("_x2");
                let bytes = if wide { 8 } else { 4 };
                let Some(x) = data.and_then(Operand::vgpr) else {
                    return self.unsupported(inst, name);
                };
                let mut raw = [0u8; 8];
                let mt = self.load(inst, at, &mut raw[..bytes], l, origins)?;
                let old = u64::from_le_bytes(raw);
                let cmp = if name.contains("cmpswap") { self.vgprs(x.wrapping_add(1 + u8::from(wide)), lane, wide).v } else { 0 };
                let Some(new) = atomic(name, old, self.vgprs(x, lane, wide).v, cmp, wide) else {
                    return self.unsupported(inst, name);
                };
                self.store(inst, at, &new.to_le_bytes()[..bytes], t | mt | OPAQUE, l, origins)?;
                if let Some(d) = dst.and_then(Operand::vgpr) {
                    self.set_v64(d, lane, old, t | mt | OPAQUE, wide);
                }
                continue;
            }
            if load {
                let Some(d) = dst.and_then(Operand::vgpr) else {
                    return self.unsupported(inst, name);
                };
                if let Some((bytes, signed)) = narrow_bytes(name) {
                    let mut raw = [0u8; 4];
                    let mt = self.load(inst, at, &mut raw[..bytes], l, origins)?;
                    let value = extend(u32::from_le_bytes(raw), bytes, signed);
                    if name.contains("_d16") {
                        let old = self.vgpr(d, lane);
                        self.set_v(d, lane, into_half(old.v as u32, value, name.ends_with("_hi")), t | mt | plain(old.t), 0);
                    } else {
                        self.set_v(d, lane, value, t | mt, 0);
                    }
                    continue;
                }
                for k in 0..data_dwords(name) {
                    let v = self.load_u32(inst, at.wrapping_add(4 * u64::from(k)), l, origins)?;
                    self.set_v(d.wrapping_add(k), lane, v.v as u32, t | v.t, v.o);
                }
                continue;
            }
            let Some(x) = data.and_then(Operand::vgpr) else {
                return self.unsupported(inst, name);
            };
            if let Some((bytes, _)) = narrow_bytes(name) {
                let v = self.vgpr(x, lane);
                let value = if name.ends_with("_hi") { v.v as u32 >> 16 } else { v.v as u32 };
                self.store(inst, at, &value.to_le_bytes()[..bytes], t | v.t, l, origins)?;
                continue;
            }
            for k in 0..data_dwords(name) {
                let v = self.vgpr(x.wrapping_add(k), lane);
                self.store(inst, at.wrapping_add(4 * u64::from(k)), &(v.v as u32).to_le_bytes(), t | v.t, l, origins)?;
            }
        }
        Ok(())
    }

    fn lds_load(&mut self, at: u32, bytes: usize) -> (u64, u8) {
        let mut raw = [0u8; 8];
        let mut t = 0;
        for (k, r) in raw.iter_mut().enumerate().take(bytes) {
            let a = at as usize + k;
            match self.wave.lds.get(a) {
                Some(&b) => {
                    *r = b;
                    t |= self.wave.lds_t[a];
                }
                None => t |= OPAQUE,
            }
        }
        (u64::from_le_bytes(raw), t)
    }

    fn lds_store(&mut self, at: u32, value: u64, bytes: usize, t: u8) {
        let t = plain(t) | self.wave.ctl;
        let step = self.fx.steps;
        for k in 0..bytes {
            let a = at as usize + k;
            if a < self.wave.lds.len() {
                let byte = (value >> (8 * k)) as u8;
                let clash = self.wave.lds_step[a] == step && self.wave.lds[a] != byte;
                self.wave.lds[a] = byte;
                self.wave.lds_t[a] = t | if clash { OPAQUE } else { 0 };
                self.wave.lds_step[a] = step;
            }
        }
    }

    pub(crate) fn ds(&mut self, inst: &Instruction, name: &str, fields: &Fields) -> Result<(), Trap> {
        let &Fields::Ds { dst, addr, ref data, offset0, offset1, gds } = fields else {
            return self.unsupported(inst, name);
        };
        if name == "ds_nop" {
            return Ok(());
        }
        if gds || name.starts_with("ds_gws") || name == "ds_ordered_count" {
            return self.unsupported(inst, "a GDS instruction");
        }
        let lanes = self.lanes();
        let exec = self.exec();
        let et = self.exec_t();
        let [d, a, x0, x1] = [dst, addr, data.first().copied(), data.get(1).copied()].map(|o| o.and_then(Operand::vgpr));
        let off16 = u32::from(offset0) | u32::from(offset1) << 8;

        match name {
            "ds_bpermute_b32" | "ds_permute_b32" => {
                let (Some(d), Some(a), Some(x)) = (d, a, x0) else {
                    return self.unsupported(inst, name);
                };
                let mut out = vec![Val::default(); lanes];
                let forward = name == "ds_permute_b32";
                for lane in self.active() {
                    let index = self.vgpr(a, lane);
                    let idx = (index.v as u32).wrapping_add(off16) >> 2;
                    let it = plain(index.t);
                    let other = lane & !31 | (idx as usize & 31);
                    self.fx.cross_lane.0 += 1;
                    self.fx.cross_lane.1 += u64::from(!forward && !(other < lanes && exec >> other & 1 == 1));
                    if forward {
                        if other < lanes {
                            let s = self.vgpr(x, lane);
                            out[other] = Val { t: s.t | it, o: 0, ..s };
                        }
                    } else if other < lanes && exec >> other & 1 == 1 {
                        let s = self.vgpr(x, other);
                        out[lane] = Val { t: s.t | it, ..s };
                    } else {
                        out[lane] = Val { v: 0, t: it, o: 0 };
                    }
                }
                for lane in self.active() {
                    self.set_v(d, lane, out[lane].v as u32, out[lane].t, out[lane].o);
                }
                return Ok(());
            }
            "ds_swizzle_b32" => {
                let (Some(d), Some(a)) = (d, a) else {
                    return self.unsupported(inst, name);
                };
                let pattern = off16;
                let mut out = vec![Val::default(); lanes];
                for lane in self.active() {
                    let other = if pattern & 0x8000 != 0 {
                        lane & !3 | (pattern >> (2 * (lane & 3)) & 3) as usize
                    } else {
                        let k = lane & 31;
                        let k = (k & (pattern & 0x1F) as usize | (pattern >> 5 & 0x1F) as usize) ^ (pattern >> 10 & 0x1F) as usize;
                        lane & !31 | k
                    };
                    self.fx.cross_lane.0 += 1;
                    self.fx.cross_lane.1 += u64::from(!(other < lanes && exec >> other & 1 == 1));
                    out[lane] = if other < lanes && exec >> other & 1 == 1 {
                        Val { o: 0, ..self.vgpr(a, other) }
                    } else {
                        Val::default()
                    };
                }
                for lane in self.active() {
                    self.set_v(d, lane, out[lane].v as u32, out[lane].t, 0);
                }
                return Ok(());
            }
            "ds_append" | "ds_consume" => {
                let Some(d) = d else {
                    return self.unsupported(inst, name);
                };
                let count = exec.count_ones();
                let (old, t) = self.lds_load(off16, 4);
                let old = old as u32;
                let new = if name == "ds_append" { old.wrapping_add(count) } else { old.wrapping_sub(count) };
                self.lds_store(off16, u64::from(new), 4, t | et);
                self.fx.ambiguous += 1;
                for lane in self.active() {
                    self.set_v(d, lane, old, t | OPAQUE, 0);
                }
                return Ok(());
            }
            _ => {}
        }

        let Some(a) = a else {
            return self.unsupported(inst, name);
        };
        let pair = ds_pair(name);
        let st64 = name.contains("st64");
        let wide = name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64") || name.ends_with("_f64");
        let elem = if wide { 8usize } else { 4 };
        for lane in self.active() {
            let base = self.vgpr(a, lane);
            let (base, at) = (base.v as u32, plain(base.t));
            if pair {
                let scale = elem as u32 * if st64 { 64 } else { 1 };
                let p0 = base.wrapping_add(u32::from(offset0) * scale);
                let p1 = base.wrapping_add(u32::from(offset1) * scale);
                if name.starts_with("ds_read") {
                    let Some(d) = d else {
                        return self.unsupported(inst, name);
                    };
                    let (v0, t0) = self.lds_load(p0, elem);
                    let (v1, t1) = self.lds_load(p1, elem);
                    self.set_v64(d, lane, v0, t0 | at, wide);
                    self.set_v64(d.wrapping_add(1 + u8::from(wide)), lane, v1, t1 | at, wide);
                } else if name.starts_with("ds_write") {
                    let (Some(x0), Some(x1)) = (x0, x1) else {
                        return self.unsupported(inst, name);
                    };
                    for (p, x) in [(p0, x0), (p1, x1)] {
                        let x = self.vgprs(x, lane, wide);
                        self.lds_store(p, x.v, elem, x.t | at | et);
                    }
                } else {
                    return self.unsupported(inst, name);
                }
                continue;
            }
            let p = base.wrapping_add(off16);
            if name.starts_with("ds_read") {
                let Some(d) = d else {
                    return self.unsupported(inst, name);
                };
                let (bytes, signed) = narrow_bytes(name).unwrap_or((4 * usize::from(data_dwords(name)), false));
                if bytes > 8 {
                    for k in 0..bytes / 4 {
                        let (v, t) = self.lds_load(p.wrapping_add(4 * k as u32), 4);
                        self.set_v(d.wrapping_add(k as u8), lane, v as u32, t | at, 0);
                    }
                    continue;
                }
                let (v, t) = self.lds_load(p, bytes);
                let value = extend(v as u32, bytes, signed);
                if name.contains("_d16") {
                    let old = self.vgpr(d, lane);
                    self.set_v(d, lane, into_half(old.v as u32, value, name.ends_with("_hi")), t | at | plain(old.t), 0);
                } else {
                    self.set_v(d, lane, value, t | at, 0);
                    if bytes == 8 {
                        self.set_v(d.wrapping_add(1), lane, (v >> 32) as u32, t | at, 0);
                    }
                }
                continue;
            }
            if name.starts_with("ds_write") {
                let Some(x) = x0 else {
                    return self.unsupported(inst, name);
                };
                let bytes = narrow_bytes(name).map_or(4 * usize::from(data_dwords(name)), |n| n.0);
                if bytes <= 2 {
                    let v = self.vgpr(x, lane);
                    let value = if name.ends_with("_hi") { v.v >> 16 } else { v.v };
                    self.lds_store(p, value, bytes, v.t | at | et);
                } else {
                    for k in 0..bytes / 4 {
                        let v = self.vgpr(x.wrapping_add(k as u8), lane);
                        self.lds_store(p.wrapping_add(4 * k as u32), v.v, 4, v.t | at | et);
                    }
                }
                continue;
            }
            let Some(x) = x0 else {
                return self.unsupported(inst, name);
            };
            let returns = name.contains("_rtn");
            let stem = name.strip_prefix("ds_").unwrap_or(name);
            let stem = stem.rsplit_once('_').map_or(stem, |(s, _)| s);
            let stem = stem.trim_end_matches("_rtn");
            let (old, ot) = self.lds_load(p, elem);
            let value = self.vgprs(x, lane, wide);
            let second = x1.map(|r| self.vgpr(r, lane));
            let op = match (stem, name.rsplit('_').next().and_then(|ty| ty.bytes().next())) {
                ("wrxchg", _) => "swap",
                ("cmpst", _) => "cmpswap",
                ("min", Some(b'f')) => "fmin",
                ("max", Some(b'f')) => "fmax",
                ("min_i", _) | ("min", Some(b'i')) => "smin",
                ("max_i", _) | ("max", Some(b'i')) => "smax",
                ("min_u" | "min", _) => "umin",
                ("max_u" | "max", _) => "umax",
                (other, _) => other,
            };
            let (operand, cmp) = if stem == "cmpst" { (second.map_or(0, |s| s.v), value.v) } else { (value.v, 0) };
            let Some(new) = atomic(op, old, operand, cmp, wide) else {
                return self.unsupported(inst, name);
            };
            let t = ot | value.t | at | second.map_or(0, |s| s.t) | OPAQUE;
            self.lds_store(p, new, elem, t | et);
            if returns && let Some(d) = d {
                self.set_v64(d, lane, old, ot | at | OPAQUE, wide);
            }
        }
        Ok(())
    }
}
