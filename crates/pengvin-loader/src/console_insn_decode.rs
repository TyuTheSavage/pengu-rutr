#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ConsoleOnly {
    /// `clwb m8`: write a cache line back – nothing to do, the PC's memory is coherent
    Clwb,
    /// `clwb [base]; add base, 0x40; cmp base, limit; jbe top`: whole write-back loop in one
    /// exception (while also patching the `clwb` instruction to NOPs for subsequent passes).
    ClwbLoop {
        base: u8,
        limit: u8,
        clwb_len: u8,
    },
    Clzero,
    /// `clzero` loop: `clzero; add rax, 0x40; cmp rax, <reg>; jb -12` – zero `[rax..reg)`
    ClzeroLoop {
        end_reg: u8,
    },
    Rdpru,
    Monitorx,
    Mwaitx,
    /// `rdpid r64`: TSC_AUX (the processor number) into the register (CONTEXT order: rax, rcx,
    /// rdx, rbx, rsp, rbp, rsi, rdi, r8..r15)
    Rdpid(u8),
    /// SSE4a `extrq xmm, imm8 (length), imm8 (index)` / `extrq xmm1, xmm2` (`src` Some: the
    /// length and index in xmm2's bits 5:0 and 13:8): a bit field of the low quadword, moved
    /// down and zero-extended (the high quadword zeroed). Registers are XMM numbers 0..15.
    Extrq {
        dst: u8,
        src: Option<u8>,
        len: u8,
        idx: u8,
    },
    /// SSE4a `insertq xmm1, xmm2, imm8 (length), imm8 (index)` / `insertq xmm1, xmm2` (`reg`:
    /// the length and index in xmm2's bits 69:64 and 77:72): the low bits of xmm2 put into a
    /// bit field of xmm1's low quadword.
    Insertq {
        dst: u8,
        src: u8,
        reg: bool,
        len: u8,
        idx: u8,
    },
    Ud2,
}

/// Second compiler form of a `clzero` loop (15 bytes total, with `clzero` at offset +7):
///
/// ```text
/// top: mov rax, a          ; [48|4C] 89 modrm        (3 bytes)
///      add a, 0x40         ; [48|49] 83 (c0|a&7) 40  (4 bytes)
///      clzero              ; 0f 01 fc                (3 bytes)
///      cmp a, b            ; [48..=4f] 39 modrm      (3 bytes)
///      jb  top             ; 72 f1                   (2 bytes)
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ClzeroLoop2 {
    pub(crate) ptr_reg: u8,
    pub(crate) limit_reg: u8,
}

pub(crate) const CMP_FLAGS: u32 = 0x8d5;

/// The status flags `cmp a, b` leaves (CF, PF, AF, ZF, SF, OF) as `EFLAGS` bits.
pub(crate) fn cmp_flags(a: u64, b: u64) -> u32 {
    let r = a.wrapping_sub(b);
    u32::from(a < b)
        | u32::from((r as u8).count_ones().is_multiple_of(2)) << 2
        | (((a ^ b ^ r) >> 4) as u32 & 1) << 4
        | u32::from(r == 0) << 6
        | ((r >> 63) as u32) << 7
        | ((((a ^ b) & (a ^ r)) >> 63) as u32) << 11
}

pub(crate) fn compare_registers(code: &[u8]) -> Option<(u8, u8)> {
    let &[rex @ 0x48..=0x4f, 0x39, modrm] = code else {
        return None;
    };
    (modrm >> 6 == 3).then_some((
        modrm & 7 | (rex & 1) << 3,
        (modrm >> 3) & 7 | (rex & 4) << 1,
    ))
}

/// The `base` value left after a `clwb` loop finishes without wrapping past
/// `u64::MAX`, or `None` if `add base, 0x40` would overflow or wrap (in which
/// case we fall through to single-instruction `clwb` emulation).
pub(crate) fn clwb_loop_end(base: u64, limit: u64) -> Option<u64> {
    let step = if base <= limit {
        ((limit - base) / 64 + 1).checked_mul(64)?
    } else {
        64
    };
    let end = base.checked_add(step)?;
    (end > limit).then_some(end)
}

pub(crate) fn decode_clzero_loop2(window: &[u8]) -> Option<ClzeroLoop2> {
    if window.len() < 15 {
        return None;
    }
    let [
        rex @ (0x48 | 0x4c),
        0x89,
        load,
        add_rex @ (0x48 | 0x49),
        0x83,
        add,
        0x40,
        0x0f,
        0x01,
        0xfc,
        cmp0,
        cmp1,
        cmp2,
        0x72,
        0xf1,
    ] = window[..15]
    else {
        return None;
    };
    let (a, b) = compare_registers(&[cmp0, cmp1, cmp2])?;
    if load & 0xc7 != 0xc0
        || a != ((load >> 3) & 7 | (rex & 4) << 1)
        || add & 0xf8 != 0xc0
        || a != (add & 7 | (add_rex & 1) << 3)
        || a == 0
        || b == 0
    {
        return None;
    }
    Some(ClzeroLoop2 {
        ptr_reg: a,
        limit_reg: b,
    })
}

fn decode_clwb_loop(code: &[u8]) -> Option<(u8, u8, u8, usize)> {
    let (rex, at) = match *code.get(1)? {
        r @ (0x40 | 0x41) => (r, 2),
        _ => (0, 1),
    };
    if *code.first()? != 0x66 || code.get(at..at + 2)? != [0x0f, 0xae] {
        return None;
    }
    let modrm = *code.get(at + 2)?;
    let rm = modrm & 7;
    if modrm >> 6 != 0 || (modrm >> 3) & 7 != 6 || rm == 4 || rm == 5 {
        return None;
    }
    let base = rm | (rex & 1) << 3;
    let clwb_len = at + 3;
    if *code.get(clwb_len..clwb_len + 4)? != [0x48 | (base >> 3), 0x83, 0xc0 | (base & 7), 0x40] {
        return None;
    }
    let cmp = clwb_len + 4;
    let (cmp_rm, limit) = compare_registers(code.get(cmp..cmp + 3)?)?;
    if cmp_rm != base || limit == base {
        return None;
    }
    let jump = cmp + 3;
    let len = jump + 2;
    if *code.get(jump)? != 0x76 || i64::from(*code.get(jump + 1)? as i8) != -(len as i64) {
        return None;
    }
    Some((base, limit, clwb_len as u8, len))
}

fn field_len(len: u8) -> u32 {
    match len & 63 {
        0 => 64,
        n => n as u32,
    }
}

/// EXTRQ on a low quadword: `len` bits from bit `idx`, zero-extended (a field past bit 63 is
/// undefined on the console; here it is what a shift gives).
pub(crate) fn extrq(v: u64, len: u8, idx: u8) -> u64 {
    let (len, idx) = (field_len(len), (idx & 63) as u32);
    let field = v.checked_shr(idx).unwrap_or(0);
    if len >= 64 {
        field
    } else {
        field & ((1u64 << len) - 1)
    }
}

pub(crate) fn insertq(dst: u64, src: u64, len: u8, idx: u8) -> u64 {
    let (len, idx) = (field_len(len), (idx & 63) as u32);
    let ones = if len >= 64 {
        u64::MAX
    } else {
        (1u64 << len) - 1
    };
    let mask = ones.checked_shl(idx).unwrap_or(0);
    (dst & !mask) | ((src & ones).checked_shl(idx).unwrap_or(0) & mask)
}

fn modrm_len(b: &[u8]) -> Option<usize> {
    let modrm = *b.first()?;
    let (md, rm) = (modrm >> 6, modrm & 7);
    if md == 3 {
        return Some(1);
    }
    let mut len = 1;
    let mut base = rm;
    if rm == 4 {
        base = *b.get(1)? & 7;
        len += 1;
    }
    len += match md {
        0 if base == 5 => 4, // disp32 (rip-relative, or a SIB without a base)
        0 => 0,
        1 => 1,
        _ => 4,
    };
    (b.len() >= len).then_some(len)
}

pub(crate) fn decode(code: &[u8]) -> Option<(ConsoleOnly, usize)> {
    let mut i = 0;
    // `rep`: the last of F2 / F3, which decides between them (and over 66) for SSE4a
    let (mut p66, mut pf3, mut rep, mut rex) = (false, false, 0u8, 0u8);
    while let Some(&b) = code.get(i) {
        match b {
            0x66 => p66 = true,
            0xF2 => rep = 0xF2,
            0xF3 => {
                pf3 = true;
                rep = 0xF3;
            }
            0x2E | 0x3E | 0x26 | 0x36 | 0x64 | 0x65 | 0x67 => {}
            // REX counts only right before the opcode: one before a legacy prefix is ignored
            0x40..=0x4F => {
                rex = b;
                i += 1;
                continue;
            }
            _ => break,
        }
        rex = 0;
        i += 1;
    }
    if *code.get(i)? != 0x0F {
        return None;
    }
    match (*code.get(i + 1)?, code.get(i + 2).copied()) {
        (0x01, Some(0xFC)) => {
            // clzero (0F 01 FC); add rax, 0x40 (48 83 C0 40); cmp rax, <reg> ([48|4C] 39 modrm); jb -12 (72 F4)
            // Only without prefixes (`i == 0`), comparing `rax` against a distinct register (`end_reg != 0`),
            // so `jb -12` lands on byte 0 and the limit does not move with `rax`.
            if i == 0
                && code.len() >= 12
                && code[3..7] == [0x48, 0x83, 0xC0, 0x40]
                && code[10..12] == [0x72, 0xF4]
                && let Some((0, end_reg)) = compare_registers(&code[7..10])
                && end_reg != 0
            {
                Some((ConsoleOnly::ClzeroLoop { end_reg }, 12))
            } else {
                Some((ConsoleOnly::Clzero, i + 3))
            }
        }
        (0x01, Some(0xFD)) => Some((ConsoleOnly::Rdpru, i + 3)),
        (0x01, Some(0xFA)) => Some((ConsoleOnly::Monitorx, i + 3)),
        (0x01, Some(0xFB)) => Some((ConsoleOnly::Mwaitx, i + 3)),
        (0x0B, _) => Some((ConsoleOnly::Ud2, i + 2)),
        // SSE4a: register operands only (ModRM mod 3); REX.R extends reg, REX.B rm
        // (the last of F2 / F3 decides: F2 INSERTQ, F3 #UD; neither with 66: EXTRQ)
        (0x78 | 0x79, Some(m)) if (rep == 0xF2 || (rep == 0 && p66)) && m >> 6 == 3 => {
            let reg = ((m >> 3) & 7) | (rex & 4) << 1;
            let rm = (m & 7) | (rex & 1) << 3;
            let imm = |k: usize| code.get(i + 3 + k).copied();
            match (code[i + 1], rep == 0xF2) {
                (0x78, false) if (m >> 3) & 7 == 0 => Some((
                    ConsoleOnly::Extrq {
                        dst: rm,
                        src: None,
                        len: imm(0)?,
                        idx: imm(1)?,
                    },
                    i + 5,
                )),
                (0x79, false) => Some((
                    ConsoleOnly::Extrq {
                        dst: reg,
                        src: Some(rm),
                        len: 0,
                        idx: 0,
                    },
                    i + 3,
                )),
                (0x78, true) => Some((
                    ConsoleOnly::Insertq {
                        dst: reg,
                        src: rm,
                        reg: false,
                        len: imm(0)?,
                        idx: imm(1)?,
                    },
                    i + 5,
                )),
                (0x79, true) => Some((
                    ConsoleOnly::Insertq {
                        dst: reg,
                        src: rm,
                        reg: true,
                        len: 0,
                        idx: 0,
                    },
                    i + 3,
                )),
                _ => None,
            }
        }
        // 66 0F AE /6 with a memory operand (without 66 it is xsaveopt)
        (0xAE, Some(m)) if p66 && (m >> 3) & 7 == 6 && m >> 6 != 3 => {
            if let Some((base, limit, clwb_len, len)) = decode_clwb_loop(code) {
                Some((
                    ConsoleOnly::ClwbLoop {
                        base,
                        limit,
                        clwb_len,
                    },
                    len,
                ))
            } else {
                Some((ConsoleOnly::Clwb, i + 2 + modrm_len(&code[i + 2..])?))
            }
        }
        // F3 0F C7 /7 with a register operand
        (0xC7, Some(m)) if pf3 && (m >> 3) & 7 == 7 && m >> 6 == 3 => {
            Some((ConsoleOnly::Rdpid((m & 7) | (rex & 1) << 3), i + 3))
        }
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct MissingFeatures {
    pub(crate) clwb: bool,
    pub(crate) monitorx: bool,
    pub(crate) clzero: bool,
}

impl MissingFeatures {
    pub(crate) fn any(self) -> bool {
        self.clwb || self.monitorx || self.clzero
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StaticSite {
    Nop {
        offset: usize,
        len: usize,
    },
    Replace3 {
        offset: usize,
        bytes: [u8; 3],
    },
    /// Replace the 12-byte `clzero; add rax, 0x40; cmp rax, reg; jb -12` loop at `offset`.
    ClzeroLoop1 {
        offset: usize,
        cmp: [u8; 3],
    },
    /// Replace the 15-byte `mov rax, a; add a, 0x40; clzero; cmp a, b; jb -15` loop at `offset`.
    ClzeroLoop2 {
        offset: usize,
        mov_add: [u8; 7],
        cmp: [u8; 3],
    },
}

/// Conservative: if any byte in the function fails x86-64 length decoding (e.g. inline
/// data or an unsupported encoding), returns an empty list rather than risking a false
/// positive inside an immediate or displacement. Multi-instruction `clzero` loops are
/// only emitted if no branch within the function targets their interior.
pub(crate) fn scan_function(code: &[u8], missing: MissingFeatures) -> Vec<StaticSite> {
    use iced_x86::{Decoder, DecoderOptions, OpKind};

    if !missing.any()
        || !memchr::memchr_iter(0x0f, code).any(|p| matches!(code.get(p + 1), Some(0x01 | 0xae)))
    {
        return Vec::new();
    }
    let mut sites = Vec::new();
    let mut targets = Vec::new();
    for insn in Decoder::new(64, code, DecoderOptions::NONE) {
        if insn.is_invalid() {
            return Vec::new();
        }
        if matches!(
            insn.op0_kind(),
            OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64
        ) && insn.near_branch_target() < code.len() as u64
        {
            targets.push(insn.near_branch_target() as usize);
        }
        let off = insn.ip() as usize;
        if sites.last().is_some_and(|site| off < site_end(site)) {
            continue;
        }
        let tail = &code[off..];
        if missing.clzero && decode_clzero_loop2(tail).is_some() {
            sites.push(StaticSite::ClzeroLoop2 {
                offset: off,
                mov_add: tail[0..7].try_into().unwrap(),
                cmp: tail[10..13].try_into().unwrap(),
            });
            continue;
        }
        let Some((what, len)) = decode(tail) else {
            continue;
        };
        match what {
            ConsoleOnly::Clwb if missing.clwb => {
                sites.push(StaticSite::Nop { offset: off, len });
            }
            ConsoleOnly::ClwbLoop { clwb_len, .. } if missing.clwb => {
                sites.push(StaticSite::Nop {
                    offset: off,
                    len: usize::from(clwb_len),
                });
            }
            ConsoleOnly::Monitorx if missing.monitorx && len == 3 => {
                sites.push(StaticSite::Replace3 {
                    offset: off,
                    bytes: [0x0f, 0x1f, 0x00],
                });
            }
            ConsoleOnly::Mwaitx if missing.monitorx && len == 3 => {
                sites.push(StaticSite::Replace3 {
                    offset: off,
                    bytes: [0xf3, 0x90, 0x90],
                });
            }
            ConsoleOnly::ClzeroLoop { .. } if missing.clzero && len == 12 => {
                sites.push(StaticSite::ClzeroLoop1 {
                    offset: off,
                    cmp: [tail[7], tail[8], tail[9]],
                });
            }
            _ => {}
        }
    }
    sites.retain(|site| {
        let start = match *site {
            StaticSite::ClzeroLoop1 { offset, .. } | StaticSite::ClzeroLoop2 { offset, .. } => {
                offset
            }
            _ => return true,
        };
        !targets.iter().any(|&t| start < t && t < site_end(site))
    });
    sites
}

fn site_end(site: &StaticSite) -> usize {
    match *site {
        StaticSite::Nop { offset, len } => offset + len,
        StaticSite::Replace3 { offset, .. } => offset + 3,
        StaticSite::ClzeroLoop1 { offset, .. } => offset + 12,
        StaticSite::ClzeroLoop2 { offset, .. } => offset + 15,
    }
}

pub(crate) fn scan_leaf_clzero_loops(code: &[u8]) -> Vec<StaticSite> {
    let mut sites = Vec::new();
    let mut i = 0usize;
    while i + 3 <= code.len() {
        if code[i] == 0x0f && code[i + 1] == 0x01 && code[i + 2] == 0xfc {
            if i >= 7 && i + 8 <= code.len() && decode_clzero_loop2(&code[i - 7..i + 8]).is_some() {
                let start = i - 7;
                if sites.last().is_none_or(|s| site_end(s) <= start) {
                    sites.push(StaticSite::ClzeroLoop2 {
                        offset: start,
                        mov_add: code[start..start + 7].try_into().unwrap(),
                        cmp: code[i + 3..i + 6].try_into().unwrap(),
                    });
                    i += 8;
                    continue;
                }
            }
            if i + 12 <= code.len()
                && matches!(
                    decode(&code[i..i + 12]),
                    Some((ConsoleOnly::ClzeroLoop { .. }, 12))
                )
            {
                sites.push(StaticSite::ClzeroLoop1 {
                    offset: i,
                    cmp: [code[i + 7], code[i + 8], code[i + 9]],
                });
                i += 12;
                continue;
            }
        }
        i += 1;
    }
    sites
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse4a_bit_fields() {
        assert_eq!(extrq(0x1234_5678_9ABC_DEF0, 8, 16), 0xBC);
        assert_eq!(extrq(0x1234_5678_9ABC_DEF0, 0, 0), 0x1234_5678_9ABC_DEF0);
        assert_eq!(extrq(0x8000_0000_0000_0000, 1, 63), 1);
        assert_eq!(
            insertq(0xFFFF_FFFF_FFFF_FFFF, 0xAB, 8, 8),
            0xFFFF_FFFF_FFFF_ABFF
        );
        assert_eq!(insertq(0, 0x1FF, 4, 60), 0xF000_0000_0000_0000);
        assert_eq!(
            insertq(0x1111, 0xDEAD_BEEF_0000_0000, 0, 0),
            0xDEAD_BEEF_0000_0000
        );
        for (v, len, idx) in [
            (0x0123_4567_89AB_CDEFu64, 12u8, 20u8),
            (u64::MAX, 63, 1),
            (0x55, 3, 0),
        ] {
            assert_eq!(extrq(insertq(0, v, len, idx), len, idx), extrq(v, len, 0));
        }
    }

    #[test]
    fn decodes_the_console_only_instructions() {
        assert_eq!(decode(&[0x0F, 0x01, 0xFC]), Some((ConsoleOnly::Clzero, 3)));
        assert_eq!(
            decode(&[
                0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x4C, 0x39, 0xD0, 0x72, 0xF4
            ]),
            Some((ConsoleOnly::ClzeroLoop { end_reg: 10 }, 12))
        );
        assert_eq!(
            decode(&[
                0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x39, 0xD0, 0x72, 0xF4
            ]),
            Some((ConsoleOnly::ClzeroLoop { end_reg: 2 }, 12))
        );
        // cmp rax, rax is NOT a valid clzero loop (limit moves with rax)
        assert_eq!(
            decode(&[
                0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x39, 0xC0, 0x72, 0xF4
            ]),
            Some((ConsoleOnly::Clzero, 3))
        );
        // cmp rcx, rdx is NOT a clzero loop (rm != rax)
        assert_eq!(
            decode(&[
                0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x39, 0xD1, 0x72, 0xF4
            ]),
            Some((ConsoleOnly::Clzero, 3))
        );
        // the same loop after an address-size prefix: that one CLZERO alone
        assert_eq!(
            decode(&[
                0x67, 0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x39, 0xD0, 0x72, 0xF4
            ]),
            Some((ConsoleOnly::Clzero, 4))
        );
        assert_eq!(decode(&[0x0F, 0x01, 0xFD]), Some((ConsoleOnly::Rdpru, 3)));
        assert_eq!(
            decode(&[0x0F, 0x01, 0xFA]),
            Some((ConsoleOnly::Monitorx, 3))
        );
        assert_eq!(decode(&[0x0F, 0x01, 0xFB]), Some((ConsoleOnly::Mwaitx, 3)));
        assert_eq!(decode(&[0x0F, 0x0B]), Some((ConsoleOnly::Ud2, 2)));
        assert_eq!(
            decode(&[0x66, 0x0F, 0xAE, 0x30]),
            Some((ConsoleOnly::Clwb, 4))
        );
        assert_eq!(
            decode(&[0x66, 0x0F, 0xAE, 0x71, 0x40]),
            Some((ConsoleOnly::Clwb, 5))
        );
        assert_eq!(
            decode(&[0x66, 0x0F, 0xAE, 0x74, 0x24, 0x08]),
            Some((ConsoleOnly::Clwb, 6))
        );
        assert_eq!(
            decode(&[0x66, 0x0F, 0xAE, 0x35, 1, 2, 3, 4]),
            Some((ConsoleOnly::Clwb, 8))
        );
        assert_eq!(
            decode(&[0x66, 0x41, 0x0F, 0xAE, 0x30]),
            Some((ConsoleOnly::Clwb, 5))
        );
        assert_eq!(
            decode(&[
                0x66, 0x0f, 0xae, 0x31, 0x48, 0x83, 0xc1, 0x40, 0x48, 0x39, 0xc1, 0x76, 0xf3
            ]),
            Some((
                ConsoleOnly::ClwbLoop {
                    base: 1,
                    limit: 0,
                    clwb_len: 4
                },
                13
            ))
        );
        assert_eq!(
            decode(&[
                0x66, 0x41, 0x0f, 0xae, 0x31, 0x49, 0x83, 0xc1, 0x40, 0x49, 0x39, 0xc1, 0x76, 0xf2
            ]),
            Some((
                ConsoleOnly::ClwbLoop {
                    base: 9,
                    limit: 0,
                    clwb_len: 5
                },
                14
            ))
        );
        assert_eq!(
            decode(&[
                0x66, 0x0f, 0xae, 0x31, 0x48, 0x83, 0xc1, 0x20, 0x48, 0x39, 0xc1, 0x76, 0xf3
            ]),
            Some((ConsoleOnly::Clwb, 4))
        );
        assert_eq!(
            decode(&[
                0x66, 0x0f, 0xae, 0x31, 0x48, 0x83, 0xc1, 0x40, 0x48, 0x39, 0xc1, 0x76, 0xf0
            ]),
            Some((ConsoleOnly::Clwb, 4))
        );
        assert_eq!(
            decode(&[0x66, 0x0f, 0xae, 0x31, 0x48, 0x83, 0xc1, 0x40]),
            Some((ConsoleOnly::Clwb, 4))
        );
        assert_eq!(
            decode(&[0xF3, 0x0F, 0xC7, 0xF8]),
            Some((ConsoleOnly::Rdpid(0), 4))
        );
        assert_eq!(
            decode(&[0xF3, 0x41, 0x0F, 0xC7, 0xF9]),
            Some((ConsoleOnly::Rdpid(9), 5))
        );
        // SSE4a, as a retail game has it (#216: insertq xmm0, xmm1 with length / index bytes)
        assert_eq!(
            decode(&[0xF2, 0x0F, 0x78, 0xC1, 0x08, 0x10]),
            Some((
                ConsoleOnly::Insertq {
                    dst: 0,
                    src: 1,
                    reg: false,
                    len: 8,
                    idx: 16
                },
                6
            ))
        );
        assert_eq!(
            decode(&[0xF2, 0x45, 0x0F, 0x79, 0xC1]),
            Some((
                ConsoleOnly::Insertq {
                    dst: 8,
                    src: 9,
                    reg: true,
                    len: 0,
                    idx: 0
                },
                5
            ))
        );
        assert_eq!(
            decode(&[0x66, 0x0F, 0x78, 0xC2, 0x04, 0x08]),
            Some((
                ConsoleOnly::Extrq {
                    dst: 2,
                    src: None,
                    len: 4,
                    idx: 8
                },
                6
            ))
        );
        assert_eq!(
            decode(&[0x66, 0x0F, 0x79, 0xCA]),
            Some((
                ConsoleOnly::Extrq {
                    dst: 1,
                    src: Some(2),
                    len: 0,
                    idx: 0
                },
                4
            ))
        );
        assert_eq!(
            decode(&[0xF2, 0x0F, 0x78, 0xC1, 0x08]),
            None,
            "an immediate missing"
        );
        assert_eq!(
            decode(&[0x0F, 0x78, 0xC1, 0x08, 0x10]),
            None,
            "VMREAD without a prefix is not SSE4a"
        );
        // prefixes as a Zen 5 runs them (Kalmarv on #209): the last of F2 / F3 decides, 66 next
        // to them does not; 0x67 and a REX before a legacy prefix are ignored
        let insertq = Some((
            ConsoleOnly::Insertq {
                dst: 0,
                src: 1,
                reg: false,
                len: 16,
                idx: 16,
            },
            7,
        ));
        for code in [
            [0x66, 0xF2, 0x0F, 0x78, 0xC1, 0x10, 0x10],
            [0xF2, 0x66, 0x0F, 0x78, 0xC1, 0x10, 0x10],
            [0xF3, 0xF2, 0x0F, 0x78, 0xC1, 0x10, 0x10],
            [0x67, 0xF2, 0x0F, 0x78, 0xC1, 0x10, 0x10],
            [0x41, 0xF2, 0x0F, 0x78, 0xC1, 0x10, 0x10],
        ] {
            assert_eq!(decode(&code), insertq, "{code:02x?}");
        }
        for code in [
            [0xF2, 0xF3, 0x0F, 0x78, 0xC1, 0x10, 0x10],
            [0xF3, 0x66, 0x0F, 0x78, 0xC1, 0x10, 0x10],
            [0x66, 0xF3, 0x0F, 0x78, 0xC0, 0x10, 0x10],
        ] {
            assert_eq!(decode(&code), None, "#UD on the CPU: {code:02x?}");
        }
        assert_eq!(
            decode(&[0x67, 0x0F, 0x01, 0xFC]),
            Some((ConsoleOnly::Clzero, 4))
        );
        assert_eq!(decode(&[0x66, 0x0F, 0xAE, 0x38]), None);
        assert_eq!(decode(&[0x0F, 0xAE, 0x30]), None);
        assert_eq!(decode(&[0x48, 0x8B, 0x01]), None);
        assert_eq!(decode(&[0x66, 0x0F, 0xAE, 0x74, 0x24]), None);
        assert_eq!(decode(&[0x0F]), None);
        assert_eq!(decode(&[0x66, 0x0f, 0xae, 0xb0, 0, 1]), None);
        assert_eq!(decode(&[0x66, 0x0f, 0xae, 0x70]), None);
        assert_eq!(decode(&[0x66, 0x0f, 0xae, 0x34]), None);
        assert_eq!(decode(&[0x66, 0x0f, 0xae, 0x34, 0x25, 0, 0]), None);
        assert_eq!(decode(&[0x66, 0x0f, 0xae]), None);
        assert_eq!(decode(&[0x66]), None);
        assert_eq!(decode(&[]), None);
    }

    #[test]
    fn static_scanner_respects_instruction_boundaries_and_interior_branches() {
        let all = MissingFeatures {
            clwb: true,
            monitorx: true,
            clzero: true,
        };
        // `mov eax, 0x00fa010f` contains the bytes `0f 01 fa` (monitorx) inside its immediate!
        // Followed by real `monitorx`, `mwaitx`, `clwb [rax]`, `clzero` loop 1, `clzero` loop 2, `ret`.
        let mut func = Vec::new();
        func.extend([0xb8, 0x0f, 0x01, 0xfa, 0x00]); // mov eax, 0x00fa010f (5 bytes; must NOT match!)
        let off_monitorx = func.len();
        func.extend([0x0f, 0x01, 0xfa]); // monitorx
        let off_mwaitx = func.len();
        func.extend([0x0f, 0x01, 0xfb]); // mwaitx
        let off_clwb = func.len();
        func.extend([0x66, 0x41, 0x0f, 0xae, 0x31]); // clwb [r9]
        let off_loop1 = func.len();
        func.extend([
            0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x4c, 0x39, 0xd0, 0x72, 0xf4,
        ]);
        let off_loop2 = func.len();
        func.extend([
            0x48, 0x89, 0xd0, 0x48, 0x83, 0xc2, 0x40, 0x0f, 0x01, 0xfc, 0x4c, 0x39, 0xc2, 0x72,
            0xf1,
        ]);
        func.push(0xc3); // ret

        let sites = scan_function(&func, all);
        assert_eq!(
            sites,
            vec![
                StaticSite::Replace3 {
                    offset: off_monitorx,
                    bytes: [0x0f, 0x1f, 0x00],
                },
                StaticSite::Replace3 {
                    offset: off_mwaitx,
                    bytes: [0xf3, 0x90, 0x90],
                },
                StaticSite::Nop {
                    offset: off_clwb,
                    len: 5,
                },
                StaticSite::ClzeroLoop1 {
                    offset: off_loop1,
                    cmp: [0x4c, 0x39, 0xd0],
                },
                StaticSite::ClzeroLoop2 {
                    offset: off_loop2,
                    mov_add: [0x48, 0x89, 0xd0, 0x48, 0x83, 0xc2, 0x40],
                    cmp: [0x4c, 0x39, 0xc2],
                },
            ]
        );

        let mut with_interior_jmp = vec![0xeb, 0x03]; // jmp +3 (lands on `add rax, 0x40` inside loop!)
        with_interior_jmp.extend([
            0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x4c, 0x39, 0xd0, 0x72, 0xf4, 0xc3,
        ]);
        assert!(scan_function(&with_interior_jmp, all).is_empty());

        let mut bad = vec![0x0f, 0x01, 0xfa, 0x06, 0xc3]; // 0x06 is invalid in 64-bit
        assert!(scan_function(&bad, all).is_empty());
        bad[3] = 0x90;
        assert_eq!(scan_function(&bad, all).len(), 1);
    }
}
