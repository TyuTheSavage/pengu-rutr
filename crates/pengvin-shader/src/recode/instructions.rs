use crate::gfx10::{self, Cache, Dpp, Encoding, Fields, ImageOp, Instruction, Operand, Sdwa, Valu};

use super::*;

const TIED: [&str; 10] = [
    "v_fmac_f32",
    "v_fmac_f16",
    "v_mac_f32",
    "v_mac_legacy_f32",
    "v_fmac_legacy_f32",
    "v_dot2c_f32_f16",
    "v_dot4c_i32_i8",
    "v_writelane_b32",
    "v_pk_fmac_f16",
    "v_mac_f16",
];

pub(crate) struct Context<'a> {
    pub card: Card,
    pub options: &'a ShaderOptions,
    pub scratch: u16,
    pub used: u16,
    pub code_data: bool,
}

impl Context<'_> {
    fn lanes(&self) -> u8 {
        if self.options.wave64 { 2 } else { 1 }
    }

    fn exec(&self) -> Arg {
        s(EXEC, self.lanes())
    }

    fn spare(&mut self, slot: u16, count: u8) -> Arg {
        self.used = self.used.max(slot + u16::from(count));
        v(self.scratch + slot, count)
    }
}

fn value(op: &Operand, dwords: u8, half: bool) -> Result<Arg, String> {
    let bytes = if dwords == 2 { 8 } else if half { 2 } else { 4 };
    Ok(match *op {
        Operand::Scalar { code, dwords } => s(code.into(), dwords),
        Operand::Vector { reg, dwords } => v(reg.into(), dwords),
        Operand::Const(c @ 251..=253) => s(c.into(), 1),
        Operand::Const(c) => {
            let bits = u32::from(bytes) * 8;
            Arg::Value(gfx10::inline(c, bits).ok_or_else(|| format!("operand {c}"))?, bytes)
        }
        Operand::Literal(x) if dwords == 2 => Arg::Value(x.into(), 8),
        Operand::Literal(x) => Arg::Value(x.into(), bytes),
        Operand::Attr { index, chan, high } => Arg::Attribute(index, chan, high),
    })
}

fn plain(op: &Operand) -> Result<Arg, String> {
    value(op, 1, false)
}

fn both_halves(op: &Operand) -> Result<Arg, String> {
    Ok(match *op {
        Operand::Const(c @ 240..=248) => Arg::Value(gfx10::inline(c, 16).ok_or_else(|| format!("operand {c}"))?, 4),
        Operand::Const(129..=208) => return Err("integer constant in a packed sum".into()),
        ref other => plain(other)?,
    })
}

fn sets_scc(encoding: Encoding, n: &str) -> bool {
    let starts = |list: &[&str]| list.iter().any(|p| n.starts_with(p));
    match encoding {
        Encoding::Sopc => true,
        Encoding::Sopk => n.starts_with("s_cmpk") || n == "s_addk_i32",
        Encoding::Sop2 => !starts(&["s_cselect", "s_bfm", "s_mul_", "s_pack", "s_cbranch", "s_rfe"]),
        Encoding::Sop1 => {
            starts(&["s_not", "s_wqm", "s_quadmask", "s_bcnt", "s_abs"]) || n.contains("saveexec") || n.contains("wrexec")
        }
        _ => false,
    }
}

fn reads_scc(n: &str) -> bool {
    ["s_cselect", "s_cmov", "s_addc", "s_subb"].iter().any(|p| n.starts_with(p))
}

fn scalar_width(n: &str, i: usize) -> u8 {
    match n {
        "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" | "s_bfe_u64" | "s_bfe_i64" | "s_bitcmp0_b64" | "s_bitcmp1_b64" => {
            2 - i.min(1) as u8
        }
        "s_bfm_b64" | "s_bitset0_b64" | "s_bitset1_b64" | "s_bitreplicate_b64_b32" => 1,
        "s_bcnt0_i32_b64" | "s_bcnt1_i32_b64" | "s_ff0_i32_b64" | "s_ff1_i32_b64" | "s_flbit_i32_b64" | "s_flbit_i32_i64" => 2,
        _ if n.ends_with("64") => 2,
        _ => 1,
    }
}

fn cache(c: Cache) -> u32 {
    u32::from(c.glc) * GLC | u32::from(c.slc) * SLC | u32::from(c.dlc) * DLC
}

pub(crate) fn translate(cx: &mut Context<'_>, i: &Instruction, out: &mut Vec<Inst>) -> Result<(), Refused> {
    let start = out.len();
    one(cx, i, out).or_else(|why| refuse(i.offset, format!("{} ({why})", i.name().unwrap_or("an unknown instruction"))))?;
    for x in &mut out[start..] {
        x.at = i.offset;
    }
    Ok(())
}

fn one(cx: &mut Context<'_>, i: &Instruction, out: &mut Vec<Inst>) -> Result<(), String> {
    let n = i.name().ok_or("no name")?;
    let fields = i.fields(cx.options.wave64);
    let own = opcodes::runs(cx.card, i.encoding, i.opcode);
    match (fields, i.encoding) {
        (Fields::Sopp { imm }, _) => program_control(cx, i, n, imm, out),
        (Fields::Sop { dst, src, imm: Some(imm) }, Encoding::Sopk) => scalar_constant(cx, i, n, dst, &src, imm, out),
        (Fields::Sop { dst, src, .. }, encoding) => scalar(cx, i, n, encoding, dst, &src, own, out),
        (Fields::Smem { data, base, offset, soffset, cache: c }, _) => {
            if !own || !n.contains("load") {
                return Err("scalar memory form".into());
            }
            if offset < 0 && (cx.card == Card::Rdna4 || n.contains("buffer")) {
                return Err("offset below the base".into());
            }
            let mut args = vec![plain(&base)?];
            let offset = k(offset as u32);
            match soffset {
                Operand::Scalar { code: gfx10::NULL, .. } => args.push(offset),
                ref reg if offset == k(0) => args.push(plain(reg)?),
                ref reg => args.extend([offset, plain(reg)?]),
            }
            let data = plain(&data.ok_or("no data")?)?;
            out.push(Inst::new(Format::Smem, Code::Console(i.opcode), &[data], &args).with([0, cache(c), 0]));
            Ok(())
        }
        (Fields::Vintrp { dst, src, attr }, _) => {
            let (dst, attr) = (plain(&dst)?, plain(&attr)?);
            let source = match src {
                Operand::Const(c) => k(c.into()),
                ref reg => plain(reg)?,
            };
            let mut args = vec![source, attr];
            if n == "v_interp_p2_f32" {
                args.push(dst);
            }
            out.push(Inst::new(Format::Vintrp, Code::Console(i.opcode), &[dst], &args));
            Ok(())
        }
        (Fields::Exp { target, src, compr, done, vm }, _) => {
            let mut args = [Arg::None; 4];
            let mut enabled = 0;
            for (q, op) in src.iter().enumerate() {
                let Some(op) = op else { continue };
                let slot = if compr { q / 2 } else { q };
                enabled |= 1 << q;
                args[slot] = plain(op)?;
            }
            let flags = enabled | u32::from(target) << 4 | u32::from(done) << 12 | u32::from(vm) << 13 | u32::from(compr) << 14;
            out.push(Inst::card(Format::Export, "exp", &[], &args).with([flags, 0, 0]));
            Ok(())
        }
        (Fields::Valu(a), encoding) => vector(cx, i, n, &a, encoding, own, out),
        (Fields::Ds { dst, addr, data, offset0, offset1, gds }, _) => {
            if gds || !own {
                return Err("shared memory form".into());
            }
            let mut args = vec![];
            if let Some(addr) = addr {
                args.push(plain(&addr)?);
            }
            for d in &data {
                args.push(plain(d)?);
            }
            if n.contains("cmpst") && cx.card >= Card::Rdna3 && args.len() == 3 {
                args.swap(1, 2);
            }
            let pair = n.contains("read2") || n.contains("write2") || n.contains("wrxchg2");
            let offsets = if pair { [offset0.into(), offset1.into(), 0] } else { [u32::from(offset0) | u32::from(offset1) << 8, 0, 0] };
            let defs: Vec<_> = dst.iter().map(plain).collect::<Result<_, _>>()?;
            out.push(Inst::new(Format::Ds, Code::Console(i.opcode), &defs, &args).with(offsets));
            Ok(())
        }
        (Fields::Buffer { data, addr, rsrc, soffset, offset, offen, idxen, format, lds, tfe, cache: c }, _) => {
            if lds || !own {
                return Err("buffer form".into());
            }
            let data = plain(&data.ok_or("no data")?)?;
            let mut offset = u32::from(offset);
            let base = match soffset {
                Operand::Scalar { code: gfx10::NULL, .. } => k(0),
                Operand::Const(c) => {
                    offset = offset.wrapping_add(gfx10::inline(c, 32).ok_or("offset")? as u32);
                    k(0)
                }
                ref reg => plain(reg)?,
            };
            if offset > 0xfff {
                return Err("offset past its field".into());
            }
            let at = if offen || idxen { plain(&addr)? } else { Arg::None };
            let (store, atomic) = (n.contains("_store_"), n.contains("_atomic_"));
            let returns = !store && (!atomic || c.glc);
            let mut args = vec![plain(&rsrc)?, at, base];
            let mut opcode = i.opcode;
            if store && cx.card != Card::Rdna2 && n.contains("_format_") {
                let (data, code) = whole_texel(cx, n, data, opcode, out)?;
                args.push(data);
                opcode = code;
            } else if store || atomic {
                args.push(data);
            }
            let given = match data {
                Arg::Reg(r, dwords) if atomic && n.contains("cmpswap") => Arg::Reg(r, dwords / 2),
                other => other,
            };
            let defs: &[Arg] = if returns { &[given] } else { &[] };
            let flags = cache(c)
                | u32::from(store) * STORE
                | u32::from(atomic) * ATOMIC
                | u32::from(offen) * OFFEN
                | u32::from(idxen) * IDXEN
                | u32::from(tfe) * TFE
                | u32::from(atomic && returns) * RETURNS;
            let (kind, format) = match format {
                Some(f) if cx.card != Card::Rdna2 && crate::spirv::gfx11_buffer_format(f.into()) == 0 => {
                    return Err("a buffer format the card does not have".into());
                }
                Some(f) => (Format::Mtbuf, u32::from(f)),
                None => (Format::Mubuf, u32::from(n.contains("_format_"))),
            };
            out.push(Inst::new(kind, Code::Console(opcode), defs, &args).with([offset, flags, format]));
            Ok(())
        }
        (Fields::Image { op, data, addr, rsrc, sampler, dmask, dim, unorm, r128, a16, d16, tfe, lwe, cache: c }, _) => {
            let moved = !own && matches!(n, "image_gather4_l_o" | "image_gather4_c_l_o") && !a16;
            if !own && !moved {
                return Err("image form".into());
            }
            if matches!(op, ImageOp::Ray { .. }) {
                return Err("ray walk".into());
            }
            let (store, atomic) = (matches!(op, ImageOp::Store { .. }), matches!(op, ImageOp::Atomic));
            let (data, dmask) = if store && cx.card == Card::Rdna4 {
                every_channel(cx, plain(&data)?, dmask, d16, out)?
            } else {
                (plain(&data)?, dmask)
            };
            let returns = !store && (!atomic || c.glc);
            let mut args = vec![
                plain(&rsrc)?,
                sampler.as_ref().map_or(Ok(Arg::None), plain)?,
                if store || atomic { data } else { Arg::None },
            ];
            let mut regs = vec![];
            for a in &addr {
                regs.extend(plain(a)?.vgprs());
            }
            let mut opcode = i.opcode;
            if moved {
                opcode -= 0x10;
                move_by_texels(cx, &args[0], dim, n.contains("_c_"), &mut regs, out)?;
            }
            let most = match (cx.card, sampler.is_some()) {
                (Card::Rdna2, _) => 13,
                (Card::Rdna3, _) => 5,
                (Card::Rdna4, true) => 4,
                (Card::Rdna4, false) => 5,
            };
            if regs.len() > most {
                let tail = regs.split_off(most - 1);
                args.extend(regs.iter().map(|&r| v(r, 1)));
                let count = tail.len() as u8;
                if tail.windows(2).all(|w| w[1] == w[0] + 1) {
                    args.push(v(tail[0], count));
                } else {
                    let to = cx.spare(8, count);
                    for (at, &from) in to.vgprs().zip(&tail) {
                        out.push(mov(v(at, 1), v(from, 1)));
                    }
                    args.push(to);
                }
            } else {
                args.extend(regs.iter().map(|&r| v(r, 1)));
            }
            let flags = cache(c)
                | u32::from(store) * STORE
                | u32::from(atomic) * ATOMIC
                | u32::from(tfe) * TFE
                | u32::from(lwe) * LWE
                | u32::from(atomic && returns) * RETURNS
                | u32::from(unorm) * UNORM
                | u32::from(a16) * A16
                | u32::from(d16) * D16
                | u32::from(r128) * R128;
            let defs: &[Arg] = if returns { &[data] } else { &[] };
            out.push(Inst::new(Format::Mimg, Code::Console(opcode), defs, &args).with([u32::from(dmask) | u32::from(dim) << 4, flags, 0]));
            Ok(())
        }
        (Fields::Flat { dst, addr, data, saddr, offset, lds, cache: c }, Encoding::Global) => {
            if lds || !own {
                return Err("global form".into());
            }
            let (store, atomic) = (n.contains("_store_"), n.contains("_atomic_"));
            let mut args = vec![
                addr.as_ref().map_or(Ok(Arg::None), plain)?,
                saddr.as_ref().map_or(Ok(Arg::None), plain)?,
            ];
            if let Some(data) = &data {
                args.push(plain(data)?);
            }
            let defs: Vec<_> = dst.iter().map(plain).collect::<Result<_, _>>()?;
            let flags = cache(c)
                | u32::from(store) * STORE
                | u32::from(atomic) * ATOMIC
                | u32::from(atomic && !defs.is_empty()) * RETURNS;
            out.push(Inst::new(Format::Global, Code::Console(i.opcode), &defs, &args).with([offset as i32 as u32, flags, 0]));
            Ok(())
        }
        _ => Err("memory space".into()),
    }
}

/// A store leaves zero in the channels its mask omits. RDNA 4 puts the first channel of the mask there instead, so it is
/// given all four.
fn every_channel(cx: &mut Context<'_>, data: Arg, dmask: u8, d16: bool, out: &mut Vec<Inst>) -> Result<(Arg, u8), String> {
    if matches!(dmask, 0 | 0xf) {
        return Ok((data, dmask));
    }
    if d16 {
        return every_half(cx, data, dmask, out);
    }
    let to = cx.spare(8, 4);
    let mut from = data.vgprs();
    for (channel, r) in to.vgprs().enumerate() {
        let value = if dmask >> channel & 1 != 0 { v(from.next().ok_or("too little data")?, 1) } else { k(0) };
        out.push(mov(v(r, 1), value));
    }
    Ok((to, 0xf))
}

fn every_half(cx: &mut Context<'_>, data: Arg, dmask: u8, out: &mut Vec<Inst>) -> Result<(Arg, u8), String> {
    let from: Vec<u16> = data.vgprs().collect();
    let held = |channel: u16| {
        let place = usize::from(dmask & ((1 << channel) - 1)).count_ones() as usize;
        (dmask >> channel & 1 != 0).then(|| (from.get(place / 2).map(|&r| v(r, 1)), place % 2 != 0))
    };
    let to = cx.spare(8, 2);
    let two = |code: u16, to: Arg, a: Arg, b: Arg| Inst::new(Format::Vop2, Code::Console(code), &[to], &[a, b]);
    for (j, r) in to.vgprs().enumerate() {
        let [low, high] = [held(2 * j as u16), held(2 * j as u16 + 1)];
        let part = |x: Option<(Option<Arg>, bool)>| x.map(|(r, up)| r.map(|r| (r, up)).ok_or("too little data")).transpose();
        let to = v(r, 1);
        out.push(match (part(low)?, part(high)?) {
            (None, None) => mov(to, k(0)),
            (Some((a, false)), None) => two(0x1b, to, k(0xffff), a),
            (Some((a, true)), None) => two(0x16, to, k(16), a),
            (None, Some((b, false))) => two(0x1a, to, k(16), b),
            (None, Some((b, true))) => two(0x1b, to, k(0xffff_0000), b),
            (Some((a, false)), Some(_)) => mov(to, a),
            (Some((a, true)), Some((b, _))) => Inst::vop3("v_alignbit_b32", &[to], &[b, a, k(16)]),
        });
    }
    Ok((to, 0xf))
}

fn whole_texel(cx: &mut Context<'_>, n: &str, data: Arg, opcode: u16, out: &mut Vec<Inst>) -> Result<(Arg, u16), String> {
    if n.contains("_d16_hi_") {
        return Err("a store of a register's high half through a format".into());
    }
    let count = n.rsplit('_').next().map_or(0, str::len);
    if count == 4 {
        return Ok((data, opcode));
    }
    let from: Vec<u16> = data.vgprs().collect();
    let half = n.contains("_d16_");
    let to = cx.spare(8, if half { 2 } else { 4 });
    for (j, r) in to.vgprs().enumerate() {
        let held = if half { count.saturating_sub(2 * j).min(2) } else { 2 * usize::from(j < count) };
        out.push(match held {
            0 => mov(v(r, 1), k(0)),
            1 => Inst::new(Format::Vop2, Code::Console(0x1b), &[v(r, 1)], &[k(0xffff), v(from[j], 1)]),
            _ => mov(v(r, 1), v(from[j], 1)),
        });
    }
    Ok((to, opcode | 3))
}

fn move_by_texels(cx: &mut Context<'_>, texture: &Arg, dim: u8, compares: bool, regs: &mut Vec<u16>, out: &mut Vec<Inst>) -> Result<(), String> {
    const PLANE: u8 = 1;
    const PLANES: u8 = 5;
    const RESINFO: u16 = 0xe;
    if !matches!(dim, PLANE | PLANES) {
        return Err("offset on a texture that is not flat".into());
    }
    let offset = v(regs.remove(0), 1);
    let lod = v(*regs.last().ok_or("no level")?, 1);
    let size = cx.spare(0, 4);
    let part = |q: u16| v(size.vgpr().expect("a vector register") + q, 1);
    let [level, texels] = [cx.spare(4, 1), cx.spare(5, 1)];
    let one = |name: &'static str, d: Arg, a: Arg| Inst::card(Format::Vop1, name, &[d], &[a]);
    let two = |name: &'static str, d: Arg, a: Arg, b: Arg| Inst::card(Format::Vop2, name, &[d], &[a, b]);
    out.push(one("v_mov_b32", level, k(0)));
    out.push(Inst::new(Format::Mimg, Code::Console(RESINFO), &[size], &[*texture, Arg::None, Arg::None, level]).with([15 | u32::from(dim) << 4, 0, 0]));
    out.push(two("v_add_f32", level, k(0.5f32.to_bits()), lod));
    out.push(one("v_cvt_u32_f32", level, level));
    out.push(two("v_add_u32", part(3), k(u32::MAX), part(3)));
    out.push(two("v_min_u32", level, level, part(3)));
    for axis in 0..2 {
        let at = usize::from(compares) + axis;
        let to = cx.spare(6 + axis as u16, 1);
        let wide = part(axis as u16);
        out.push(two("v_lshrrev_b32", wide, level, wide));
        out.push(two("v_max_u32", wide, k(1), wide));
        out.push(one("v_cvt_f32_u32", wide, wide));
        out.push(one("v_rcp_f32", wide, wide));
        out.push(Inst::vop3("v_bfe_i32", &[texels], &[offset, k(8 * axis as u32), k(6)]));
        out.push(one("v_cvt_f32_i32", texels, texels));
        out.push(Inst::vop3("v_fma_f32", &[to], &[texels, wide, v(regs[at], 1)]));
        regs[at] = to.vgpr().expect("a vector register");
    }
    Ok(())
}

fn program_control(cx: &mut Context<'_>, i: &Instruction, n: &str, imm: u16, out: &mut Vec<Inst>) -> Result<(), String> {
    let branch = |name: &'static str, args: &[Arg]| {
        let mut x = Inst::card(Format::Sopp, name, &[], args);
        x.target = usize::try_from(i.offset as i64 + 4 + 4 * i64::from(imm as i16)).ok();
        x
    };
    let lanes = cx.lanes();
    match n {
        "s_waitcnt" | "s_nop" | "s_clause" | "s_inst_prefetch" | "s_code_end" | "s_ttracedata" | "s_waitcnt_depctr" | "s_setprio"
        | "s_sleep" | "s_version" | "s_perfmon_incr" | "s_perfmon_decr" => {}
        "s_barrier" => out.push(Inst::card(Format::Barrier, "barrier", &[], &[])),
        "s_endpgm" => out.push(Inst::card(Format::Sopp, "s_endpgm", &[], &[])),
        "s_round_mode" | "s_denorm_mode" => out.push(Inst::new(Format::Sopp, Code::Console(i.opcode), &[], &[]).with([imm.into(), 0, 0])),
        "s_sendmsg" if imm == 9 => out.push(Inst::card(Format::Sopp, "s_sendmsg", &[], &[s(M0, 1)]).with([9, 0, 0])),
        "s_branch" => out.push(branch("s_branch", &[])),
        "s_cbranch_scc0" => out.push(branch("s_cbranch_scc0", &[s(SCC, 1)])),
        "s_cbranch_scc1" => out.push(branch("s_cbranch_scc1", &[s(SCC, 1)])),
        "s_cbranch_vccz" => out.push(branch("s_cbranch_vccz", &[s(VCC, lanes)])),
        "s_cbranch_vccnz" => out.push(branch("s_cbranch_vccnz", &[s(VCC, lanes)])),
        "s_cbranch_execz" => out.push(branch("s_cbranch_execz", &[cx.exec()])),
        "s_cbranch_execnz" => out.push(branch("s_cbranch_execnz", &[cx.exec()])),
        _ => return Err("program control".into()),
    }
    Ok(())
}

fn compare_constant(n: &str) -> Option<(&'static str, bool)> {
    Some(match n.strip_prefix("s_cmpk_")? {
        "eq_i32" => ("s_cmp_eq_i32", true),
        "lg_i32" => ("s_cmp_lg_i32", true),
        "gt_i32" => ("s_cmp_gt_i32", true),
        "ge_i32" => ("s_cmp_ge_i32", true),
        "lt_i32" => ("s_cmp_lt_i32", true),
        "le_i32" => ("s_cmp_le_i32", true),
        "eq_u32" => ("s_cmp_eq_u32", false),
        "lg_u32" => ("s_cmp_lg_u32", false),
        "gt_u32" => ("s_cmp_gt_u32", false),
        "ge_u32" => ("s_cmp_ge_u32", false),
        "lt_u32" => ("s_cmp_lt_u32", false),
        "le_u32" => ("s_cmp_le_u32", false),
        _ => return None,
    })
}

fn scalar_constant(
    cx: &mut Context<'_>,
    i: &Instruction,
    n: &str,
    dst: Option<Operand>,
    src: &[Operand],
    imm: u16,
    out: &mut Vec<Inst>,
) -> Result<(), String> {
    if n.starts_with("s_waitcnt_") || n == "s_version" {
        // The card's other waits are made from the registers alone, which say nothing of the writes the title waits for.
        if n == "s_waitcnt_vscnt" {
            out.push(Inst::card(Format::Barrier, "memory", &[], &[]).with([imm.min(63).into(), 0, 0]));
        }
        return Ok(());
    }
    let signed = imm as i16 as i32 as u32;
    if let Some((name, sign)) = compare_constant(n) {
        let to = k(if sign { signed } else { imm.into() });
        out.push(Inst::card(Format::Sopc, name, &[s(SCC, 1)], &[plain(&src[0])?, to]));
        return Ok(());
    }
    const MODE: u16 = 1;
    const FLAT_SCRATCH: std::ops::RangeInclusive<u16> = 20..=21;
    if n.starts_with("s_setreg") {
        if FLAT_SCRATCH.contains(&(imm & 63)) {
            return Ok(());
        }
        if imm & 63 != MODE || cx.options.stage == ShaderStage::Pixel && cx.card == Card::Rdna4 && imm >> 6 & 31 >= 8 {
            return Err("hardware register".into());
        }
        out.push(Inst::new(Format::Sopk, Code::Console(i.opcode), &[], &[plain(&src[0])?]).with([imm.into(), 0, 0]));
        return Ok(());
    }
    let to = plain(&dst.ok_or("no destination")?)?;
    let mut x = Inst::new(Format::Sopk, Code::Console(i.opcode), &[to], &[]).with([imm.into(), 0, 0]);
    match n {
        "s_getreg_b32" if imm & 63 == MODE && (imm >> 6 & 31) + (imm >> 11 & 31) < 8 => {}
        "s_movk_i32" => x = mov(to, k(signed)),
        "s_addk_i32" => {
            x.defs.push(s(SCC, 1));
            x.args.push(to);
        }
        "s_mulk_i32" => x.args.push(to),
        "s_cmovk_i32" => x.args.extend([to, s(SCC, 1)]),
        _ => return Err("scalar constant form".into()),
    }
    out.push(x);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn scalar(
    cx: &mut Context<'_>,
    i: &Instruction,
    n: &str,
    encoding: Encoding,
    dst: Option<Operand>,
    src: &[Operand],
    own: bool,
    out: &mut Vec<Inst>,
) -> Result<(), String> {
    if n == "s_getpc_b64" {
        cx.code_data = true;
        let to = plain(&dst.ok_or("no destination")?)?;
        out.push(Inst::card(Format::CodeAddress, "code", &[to], &[]).with([i.offset as u32 + 4, 0, 0]));
        return Ok(());
    }
    if matches!(n, "s_setpc_b64" | "s_swappc_b64" | "s_rfe_b64") || n.starts_with("s_movrel") || !own {
        return Err("scalar form".into());
    }
    let format = match encoding {
        Encoding::Sop2 => Format::Sop2,
        Encoding::Sop1 => Format::Sop1,
        Encoding::Sopc => Format::Sopc,
        _ => return Err("scalar encoding".into()),
    };
    let defs: Vec<_> = dst.iter().map(plain).collect::<Result<_, _>>()?;
    let args: Vec<_> = src.iter().enumerate().map(|(j, o)| value(o, scalar_width(n, j), false)).collect::<Result<_, _>>()?;
    let code = match n {
        "s_mov_b32" | "s_mov_b64" => {
            out.push(mov(defs[0], args[0]));
            return Ok(());
        }
        _ => Code::Console(i.opcode),
    };
    let mut x = Inst::new(format, code, &defs, &args);
    if n.starts_with("s_bitset") || n.starts_with("s_cmov") {
        x.args.push(defs[0]);
    }
    if sets_scc(encoding, n) {
        x.defs.push(s(SCC, 1));
    }
    if n.contains("saveexec") || n.contains("wrexec") {
        x.defs.push(cx.exec());
        x.args.push(cx.exec());
    }
    if reads_scc(n) {
        x.args.push(s(SCC, 1));
    }
    out.push(x);
    Ok(())
}

fn halves(n: &str, j: usize) -> bool {
    match n {
        "v_cvt_f16_f32" => false,
        "v_ldexp_f16" => j == 0,
        _ if n.starts_with("v_cvt_f32_f16") => true,
        _ => n.ends_with("_f16") || n.ends_with("16"),
    }
}

fn wide_source(n: &str, j: usize) -> bool {
    match n {
        "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64" => j == 1,
        "v_ldexp_f64" => j == 0,
        "v_trig_preop_f64" => j == 0,
        _ if n.starts_with("v_mad_") && n.ends_with("64_u32") || n.starts_with("v_mad_") && n.ends_with("64_i32") => j == 2,
        _ if n.starts_with("v_cmp_class_f64") || n.starts_with("v_cmpx_class_f64") => j == 0,
        _ if n.starts_with("v_cvt_") => n.ends_with("64"),
        _ => n.ends_with("64"),
    }
}

fn vector(
    cx: &mut Context<'_>,
    i: &Instruction,
    n: &str,
    a: &Valu,
    encoding: Encoding,
    own: bool,
    out: &mut Vec<Inst>,
) -> Result<(), String> {
    if matches!(n, "v_nop" | "v_pipeflush" | "v_clrexcp") {
        return Ok(());
    }
    if n == "v_movrels_b32" && a.sdwa.is_none() && a.dpp.is_none() {
        return from_one_of(cx, i, a, out);
    }
    if n.starts_with("v_movrel") || n.starts_with("v_swaprel") {
        return Err("relative register".into());
    }
    if n.starts_with("v_interp") {
        return half_interpolation(cx, i, n, a, out);
    }
    let (format, number, e64) = match encoding {
        Encoding::Vop1 => (Format::Vop1, i.opcode, false),
        Encoding::Vop2 => (Format::Vop2, i.opcode, false),
        Encoding::Vopc => (Format::Vopc, i.opcode, false),
        Encoding::Vop3p => (Format::Vop3p, i.opcode, false),
        _ => match i.opcode {
            0..0x100 => (Format::Vopc, i.opcode, true),
            0x100..0x140 => (Format::Vop2, i.opcode - 0x100, true),
            0x180..0x200 => (Format::Vop1, i.opcode - 0x180, true),
            o => (Format::Vop3, o, true),
        },
    };
    let mut args: Vec<Arg> = a
        .src
        .iter()
        .enumerate()
        .map(|(j, o)| {
            if n == "v_pk_fmac_f16" {
                return both_halves(o);
            }
            value(o, if wide_source(n, j) { 2 } else { 1 }, halves(n, j) && encoding != Encoding::Vop3p)
        })
        .collect::<Result<_, _>>()?;
    if n.ends_with("mk_f32") || n.ends_with("mk_f16") {
        args.swap(1, 2);
    }
    let dst = if n.starts_with("v_cmpx") {
        Some(cx.exec())
    } else {
        a.dst.as_ref().map(plain).transpose()?
    };
    let mut defs: Vec<Arg> = dst.into_iter().collect();
    if let Some(carry) = &a.carry {
        defs.push(plain(carry)?);
    }
    if n.starts_with("v_div_fmas") {
        args.push(s(VCC, cx.lanes()));
    }
    if TIED.contains(&n) {
        args.push(dst.ok_or("no destination")?);
    }
    if n == "v_swap_b32" {
        defs.push(args[0]);
        args.push(dst.ok_or("no destination")?);
    }
    let mut mods = Modifiers {
        neg: a.neg,
        neg_hi: a.neg_hi,
        abs: a.abs,
        opsel: a.opsel,
        opsel_hi: a.opsel_hi,
        omod: scale(n, a.omod, cx.options.float_mode),
        clamp: a.clamp,
    };
    if n.starts_with("v_cndmask") {
        mods.neg &= 3;
    }
    let (mut format, mut code, mut e64) = (format, Code::Console(number), e64);
    if !own {
        match n {
            "v_lshlrev_b64" => {
                (format, code, e64) = (Format::Vop2, Code::Card("v_lshlrev_b64"), true);
            }
            "v_dot2c_f32_f16" if mods.none() && a.sdwa.is_none() && a.dpp.is_none() => {
                mods.opsel_hi = 3;
                (format, code, e64) = (Format::Vop3p, Code::Card("v_dot2_f32_f16"), false);
            }
            "v_mac_legacy_f32" if cx.card != Card::Rdna4 => code = Code::Card("v_fmac_legacy_f32"),
            "v_mac_f32" | "v_madmk_f32" | "v_madak_f32" | "v_mad_f32" if a.sdwa.is_none() && a.dpp.is_none() => {
                if cx.options.float_mode >> 4 & 3 != 0 {
                    return Err("small values kept by a rounded product".into());
                }
                let product = cx.spare(0, 1);
                if n == "v_madmk_f32" {
                    args.swap(1, 2);
                }
                let two = |name: &'static str, d: Arg, args: &[Arg], mods: Modifiers| {
                    Inst { e64: true, ..Inst::card(Format::Vop2, name, &[d], args) }.with([mods.pack(), 0, 0])
                };
                let inside = Modifiers { neg: mods.neg & 3, abs: mods.abs & 3, ..Modifiers::default() };
                let last = Modifiers { neg: mods.neg >> 1 & 2, abs: mods.abs >> 1 & 2, omod: mods.omod, clamp: mods.clamp, ..Modifiers::default() };
                out.push(two("v_mul_f32", product, &args[..2], inside));
                out.push(two("v_add_f32", defs[0], &[product, args[2]], last));
                return Ok(());
            }
            _ => return Err("vector form".into()),
        }
    }
    let mut x = Inst::new(format, code, &defs, &args);
    x.e64 = e64;
    let byte_words = a.sdwa.filter(|_| cx.card != Card::Rdna2);
    if let Some(w) = byte_words {
        return narrow(cx, n, x, mods, w, a, out);
    }
    if a.sdwa.is_some() {
        return byte_words_kept(x, mods, a, out);
    }
    x.extra = Extra([mods.pack(), 0, 0]);
    if let Some(dpp) = a.dpp {
        apply_lanes(&mut x, dpp)?;
    }
    out.push(x);
    Ok(())
}

/// A read of the register `m0` places after the one named. It can be any the program has from there on, so all of them are its arguments.
fn from_one_of(cx: &Context<'_>, i: &Instruction, a: &Valu, out: &mut Vec<Inst>) -> Result<(), String> {
    const MOST: u16 = 16;
    let Some(&Operand::Vector { reg, .. }) = a.src.first() else {
        return Err("a relative register that is not a vector's".into());
    };
    let first = u16::from(reg);
    let to = plain(&a.dst.ok_or("no destination")?)?;
    let mut args = vec![v(first, 1), s(M0, 1)];
    let rest: Vec<u16> = (first + 1..cx.scratch).collect();
    args.extend(rest.chunks(MOST.into()).map(|part| v(part[0], part.len() as u8)));
    if args.len() > 8 {
        return Err("a relative register among too many".into());
    }
    out.push(Inst::new(Format::Vop1, Code::Console(i.opcode), &[to], &args));
    Ok(())
}

fn scale(n: &str, omod: u8, float_mode: u8) -> u8 {
    let result = n.strip_prefix("v_cvt_").and_then(|rest| rest.split('_').next()).or_else(|| n.rsplit('_').next());
    let small = if result == Some("f32") { float_mode >> 4 & 3 } else { float_mode >> 6 & 3 };
    if small == 0 { omod } else { 0 }
}

fn apply_lanes(x: &mut Inst, dpp: Dpp) -> Result<(), String> {
    match dpp {
        Dpp::Row { ctrl: 0x130..0x140, .. } => return Err("shift across the wave".into()),
        Dpp::Row { ctrl, row_mask, bank_mask, bound_ctrl, fi } => {
            x.extra.0[1] = 1
                | u32::from(ctrl) << 1
                | u32::from(row_mask) << 12
                | u32::from(bank_mask) << 16
                | u32::from(bound_ctrl) << 20
                | u32::from(fi) << 21;
        }
        Dpp::Lanes { sel, fi } => x.extra.0[2] = 1 | sel << 1 | u32::from(fi) << 25,
    }
    Ok(())
}

pub(super) const KEPT_WORDS: u32 = 1 << 31;

fn writes_16bit(n: &str) -> bool {
    let dest = n.split('_').nth(2).unwrap_or("");
    matches!(dest, "f16" | "i16" | "u16" | "b16")
        || matches!(n, "v_cvt_f16_f32" | "v_cvt_f16_u16" | "v_cvt_f16_i16")
        || (n.ends_with("_f16") && !n.starts_with("v_cvt_f32_") && !n.starts_with("v_cvt_u32_") && !n.starts_with("v_cvt_i32_"))
        || (n.ends_with("_u16") && !n.starts_with("v_cvt_f32_") && !n.starts_with("v_cvt_u32_") && !n.starts_with("v_cvt_i32_"))
        || (n.ends_with("_i16") && !n.starts_with("v_cvt_f32_") && !n.starts_with("v_cvt_u32_") && !n.starts_with("v_cvt_i32_"))
        || (n.ends_with("_b16") && !n.starts_with("v_cvt_"))
}

fn byte_words_kept(mut x: Inst, mods: Modifiers, a: &Valu, out: &mut Vec<Inst>) -> Result<(), String> {
    let w = a.sdwa.ok_or("no selection")?;
    if a.src.iter().take(2).any(|o| matches!(o, Operand::Literal(_))) {
        return Err("literal beside a selection".into());
    }
    if w.dst_unused == 2 && !matches!(x.format, Format::Vopc) {
        let to = x.defs[0];
        if !x.args.contains(&to) {
            x.args.push(to);
        }
    }
    x.extra = Extra([
        mods.pack(),
        0,
        KEPT_WORDS
            | u32::from(w.dst_sel)
            | u32::from(w.dst_unused) << 3
            | u32::from(w.src_sel[0]) << 5
            | u32::from(w.src_sel[1]) << 8
            | u32::from(w.sext) << 11,
    ]);
    out.push(x);
    Ok(())
}

fn field(sel: u8) -> Option<(u32, u32)> {
    Some(match sel {
        0..=3 => (8 * u32::from(sel), 8),
        4 => (0, 16),
        5 => (16, 16),
        _ => return None,
    })
}

fn extract_bits(dst: Arg, src: Arg, at: u32, bits: u32, sext: bool) -> Inst {
    if bits == 16 && at == 16 && !sext {
        let shift = Inst::card(Format::Vop2, "v_lshrrev_b32", &[dst], &[k(16), src]);
        Inst { e64: src.vgpr().is_none(), ..shift }
    } else {
        let name = if sext { "v_bfe_i32" } else { "v_bfe_u32" };
        Inst::vop3(name, &[dst], &[src, k(at), k(bits)])
    }
}

fn narrow_mov(cx: &mut Context<'_>, to: Arg, from: Arg, w: Sdwa, out: &mut Vec<Inst>) -> Result<(), String> {
    let (s_at, s_bits) = field(w.src_sel[0]).unwrap_or((0, 32));
    let sext = w.sext & 1 != 0;
    let Some((d_at, d_bits)) = field(w.dst_sel) else {
        if s_bits < 32 {
            out.push(extract_bits(to, from, s_at, s_bits, sext));
        } else {
            out.push(mov(to, from));
        }
        return Ok(());
    };
    if w.dst_unused == 1 {
        return Err("sign over the unused bits".into());
    }
    if w.dst_unused == 2 {
        let mask = (((1u64 << d_bits) - 1) << d_at) as u32;
        if s_bits >= d_bits {
            if s_at == d_at && from.vgpr().is_some() {
                out.push(Inst::vop3("v_bfi_b32", &[to], &[k(mask), from, to]));
                return Ok(());
            }
            let tmp = cx.spare(0, 1);
            if s_at == d_at {
                out.push(mov(tmp, from));
            } else {
                let (name, dist) = if s_at < d_at { ("v_lshlrev_b32", d_at - s_at) } else { ("v_lshrrev_b32", s_at - d_at) };
                let shift = Inst::card(Format::Vop2, name, &[tmp], &[k(dist), from]);
                out.push(Inst { e64: from.vgpr().is_none(), ..shift });
            }
            out.push(Inst::vop3("v_bfi_b32", &[to], &[k(mask), tmp, to]));
            return Ok(());
        }
        let tmp = cx.spare(0, 1);
        out.push(extract_bits(tmp, from, s_at, s_bits, sext));
        if d_at > 0 {
            out.push(Inst::card(Format::Vop2, "v_lshlrev_b32", &[tmp], &[k(d_at), tmp]));
        }
        out.push(Inst::vop3("v_bfi_b32", &[to], &[k(mask), tmp, to]));
        return Ok(());
    }
    // dst_unused == 0 (PAD_ZERO)
    if s_bits >= d_bits {
        if d_at == 0 {
            out.push(extract_bits(to, from, s_at, d_bits, false));
        } else if d_at + d_bits == 32 && s_at == 0 {
            let shift = Inst::card(Format::Vop2, "v_lshlrev_b32", &[to], &[k(d_at), from]);
            out.push(Inst { e64: from.vgpr().is_none(), ..shift });
        } else {
            out.push(extract_bits(to, from, s_at, d_bits, false));
            out.push(Inst::card(Format::Vop2, "v_lshlrev_b32", &[to], &[k(d_at), to]));
        }
        return Ok(());
    }
    out.push(extract_bits(to, from, s_at, s_bits, sext));
    if sext && d_at + d_bits < 32 {
        out.push(Inst::vop3("v_bfe_u32", &[to], &[to, k(0), k(d_bits)]));
    }
    if d_at > 0 {
        out.push(Inst::card(Format::Vop2, "v_lshlrev_b32", &[to], &[k(d_at), to]));
    }
    Ok(())
}

fn narrow(cx: &mut Context<'_>, n: &str, mut x: Inst, mut mods: Modifiers, w: Sdwa, a: &Valu, out: &mut Vec<Inst>) -> Result<(), String> {
    if n == "v_mov_b32" && mods.none() {
        return narrow_mov(cx, x.defs[0], x.args[0], w, out);
    }
    let compares = x.format == Format::Vopc;
    let sources = if x.format == Format::Vop1 { 1 } else { a.src.len().min(2) };
    for j in 0..sources {
        let Some((at, bits)) = field(w.src_sel[j]) else { continue };
        if halves(n, j) && matches!(w.src_sel[j], 4 | 5) {
            if w.src_sel[j] == 5 {
                mods.opsel |= 1 << j;
            }
            continue;
        }
        let to = cx.spare(j as u16, 1);
        out.push(extract_bits(to, x.args[j], at, bits, w.sext >> j & 1 != 0));
        x.args[j] = to;
    }
    x.extra = Extra([mods.pack(), 0, 0]);
    let vector_second = x.format == Format::Vop1 || x.args.get(1).is_some_and(|b| b.vgpr().is_some());
    let to_vcc = !compares || x.defs[0] == s(if n.starts_with("v_cmpx") { EXEC } else { VCC }, cx.lanes());
    let carry_vcc = x.defs.get(1).is_none_or(|c| *c == s(VCC, cx.lanes()));
    let select_vcc = !n.starts_with("v_cndmask") && !n.contains("_co_ci") || x.args.get(2).is_none_or(|c| *c == s(VCC, cx.lanes()));
    x.e64 = !(mods.none() && vector_second && to_vcc && carry_vcc && select_vcc);
    let part = if compares { None } else { field(w.dst_sel) };
    let Some((at, bits)) = part else {
        let to = x.defs[0];
        out.push(x);
        if !compares && writes_16bit(n) {
            out.push(Inst::vop3("v_bfe_u32", &[to], &[to, k(0), k(16)]));
        }
        return Ok(());
    };
    if w.dst_unused == 1 {
        return Err("sign over the unused bits".into());
    }
    let to = x.defs[0];
    let held = if w.dst_unused == 2 { cx.spare(3, 1) } else { to };
    if w.dst_unused == 2 && x.args.contains(&to) && TIED.contains(&n) {
        return Err("selection of a register it also adds to".into());
    }
    x.defs[0] = held;
    out.push(x);
    if w.dst_unused == 2 {
        let mask = (((1u64 << bits) - 1) << at) as u32;
        if at > 0 {
            out.push(Inst::card(Format::Vop2, "v_lshlrev_b32", &[held], &[k(at), held]));
        }
        out.push(Inst::vop3("v_bfi_b32", &[to], &[k(mask), held, to]));
        return Ok(());
    }
    if at + bits < 32 {
        out.push(Inst::vop3("v_bfe_u32", &[to], &[to, k(0), k(bits)]));
    }
    if at > 0 {
        out.push(Inst::card(Format::Vop2, "v_lshlrev_b32", &[to], &[k(at), to]));
    }
    Ok(())
}

fn half_interpolation(cx: &mut Context<'_>, i: &Instruction, n: &str, a: &Valu, out: &mut Vec<Inst>) -> Result<(), String> {
    let dst = plain(&a.dst.ok_or("no destination")?)?;
    let attr = plain(a.src.first().ok_or("no attribute")?)?;
    let mut args = vec![plain(&a.src[1])?, attr];
    if let Some(third) = a.src.get(2) {
        args.push(plain(third)?);
    }
    if n == "v_interp_p2_f16" {
        args.push(dst);
    }
    let mods = Modifiers { neg: a.neg, abs: a.abs, opsel: a.opsel, omod: a.omod, clamp: a.clamp, ..Modifiers::default() };
    if cx.card != Card::Rdna2 && (a.neg != 0 || a.abs != 0 || a.omod != 0) {
        return Err("modified interpolation".into());
    }
    let mut x = Inst::new(Format::Vintrp, Code::Console(i.opcode), &[dst], &args).with([mods.pack(), 0, 0]);
    x.e64 = true;
    out.push(x);
    Ok(())
}
