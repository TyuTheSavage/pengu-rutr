use super::fields::{EXEC, M0, VCC};
use super::{Encoding, Fields, Instruction, Operand};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Sgprs(pub(crate) u128);

impl Sgprs {
    pub(crate) const NONE: Self = Self(0);
    pub(crate) const EXEC: Self = Self(3u128 << 126);
    pub(crate) const ALLOCATABLE: Self = Self((1u128 << 106) - 1);
    pub(crate) const VCC: Self = Self(3u128 << 106);

    pub(crate) fn pair(code: u8, wave64: bool) -> Self {
        let mut set = Self::NONE;
        set.span(code, 1 + u8::from(wave64));
        set
    }

    pub(crate) fn has(self, code: usize) -> bool {
        code < 128 && self.0 >> code & 1 != 0
    }

    pub(crate) fn any(self) -> bool {
        self.0 != 0
    }

    pub(crate) fn or(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub(crate) fn and(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    pub(crate) fn overlaps(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }

    pub(crate) fn touches(self, first: usize, words: usize) -> bool {
        (first..first + words).any(|r| self.has(r))
    }

    pub(crate) fn update_masks(self, mut written: Self, claim: Option<u8>, wave64: bool) -> Self {
        if let Some(dst) = claim {
            written = written.or(Self::pair(dst, wave64));
        }
        if wave64 {
            written = written.or(Self(written.0 >> 1));
        }
        self.minus(written).or(claim.map_or(Self::NONE, |dst| Self::pair(dst, false)))
    }

    pub(crate) fn minus(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    pub(crate) fn regs(self) -> impl Iterator<Item = usize> {
        let mut bits = self.0;
        std::iter::from_fn(move || {
            if bits == 0 {
                return None;
            }
            let code = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            Some(code)
        })
    }

    pub(crate) fn add(&mut self, code: usize) {
        if code < 128 {
            self.0 |= 1u128 << code;
        }
    }

    fn span(&mut self, code: u8, dwords: u8) {
        for k in 0..dwords {
            self.add(usize::from(code.saturating_add(k)));
        }
    }

    fn operand(&mut self, op: &Operand) {
        match *op {
            Operand::Scalar { code, dwords } => self.span(code, dwords),
            Operand::Const(251) => self.span(VCC, 2),
            _ => {}
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Vgprs(pub(crate) [u64; 4]);

impl Vgprs {
    pub(crate) const NONE: Self = Self([0; 4]);
    pub(crate) const ALL: Self = Self([u64::MAX; 4]);

    pub(crate) fn has(self, reg: usize) -> bool {
        reg < 256 && self.0[reg >> 6] >> (reg & 63) & 1 != 0
    }

    pub(crate) fn or(self, other: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] | other.0[i]))
    }

    pub(crate) fn overlaps(self, other: Self) -> bool {
        self.and(other) != Self::NONE
    }

    pub(crate) fn and(self, other: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] & other.0[i]))
    }

    pub(crate) fn minus(self, other: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] & !other.0[i]))
    }

    pub(crate) fn insert(&mut self, reg: u8) {
        self.add(usize::from(reg));
    }

    pub(crate) fn contains(self, reg: u8) -> bool {
        self.has(usize::from(reg))
    }

    pub(crate) fn clear(&mut self, reg: u8) {
        self.0[usize::from(reg >> 6)] &= !(1u64 << (reg & 63));
    }

    pub(crate) fn clear_range(&mut self, base: u8, count: usize) {
        for r in usize::from(base)..(usize::from(base) + count).min(256) {
            self.clear(r as u8);
        }
    }

    pub(crate) fn intersect_with(&mut self, other: Self) -> bool {
        let old = *self;
        *self = self.and(other);
        *self != old
    }

    pub(crate) fn union_with(&mut self, other: Self) -> bool {
        let old = *self;
        *self = self.or(other);
        *self != old
    }

    pub(crate) fn regs(self) -> impl Iterator<Item = u8> {
        self.0.into_iter().enumerate().flat_map(|(word, mut bits)| {
            std::iter::from_fn(move || {
                if bits == 0 { return None; }
                let reg = word * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                Some(reg as u8)
            })
        })
    }

    pub(crate) fn add(&mut self, reg: usize) {
        if reg < 256 {
            self.0[reg >> 6] |= 1u64 << (reg & 63);
        }
    }

    fn operand(&mut self, op: &Operand, at_least: usize) {
        if let Operand::Vector { reg, dwords } = *op {
            for k in 0..usize::from(dwords.max(1)).max(at_least) {
                self.add(usize::from(reg) + k);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Scalars {
    pub(crate) read: Sgprs,
    pub(crate) write: Sgprs,
    pub(crate) def: Sgprs,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Vectors {
    pub(crate) read: Vgprs,
    pub(crate) write: Vgprs,
    pub(crate) def: Vgprs,
    pub(crate) cross: Vgprs,
    pub(crate) quad: Vgprs,
    pub(crate) relative: bool,
}

impl Vectors {
    pub(crate) fn live(&self, exec_all: bool) -> (Vgprs, Vgprs) {
        if self.relative {
            (Vgprs::ALL, Vgprs::NONE)
        } else if exec_all {
            (self.read.or(self.write.minus(self.def)), self.def)
        } else {
            (self.read.or(self.write), Vgprs::NONE)
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Scc {
    pub(crate) read: bool,
    pub(crate) write: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Exec {
    pub(crate) regs: Sgprs,
    pub(crate) masked: bool,
    pub(crate) write: bool,
    pub(crate) narrows: bool,
    pub(crate) masks: bool,
}

impl Exec {
    pub(crate) fn widens(self) -> bool {
        self.write && !self.narrows
    }

    pub(crate) fn unmasks(self) -> bool {
        self.write && !self.masks
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Spaces(u8);

impl Spaces {
    pub(crate) const NONE: Self = Self(0);
    pub(crate) const SCALAR: Self = Self(1);
    pub(crate) const GLOBAL: Self = Self(2);
    pub(crate) const SCRATCH: Self = Self(4);
    pub(crate) const LDS: Self = Self(8);
    pub(crate) const GDS: Self = Self(16);

    pub(crate) fn any(self) -> bool {
        self.0 != 0
    }

    pub(crate) fn has(self, of: Self) -> bool {
        self.0 & of.0 != 0
    }

    pub(crate) fn or(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Memory {
    pub(crate) read: Spaces,
    pub(crate) write: Spaces,
}

impl Memory {
    pub(crate) fn touches(self, of: Spaces) -> bool {
        self.read.has(of) || self.write.has(of)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Fence {
    pub(crate) barrier: bool,
    pub(crate) cache: bool,
    pub(crate) message: bool,
    pub(crate) mode: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Lanes {
    pub(crate) cross: bool,
    pub(crate) quad: bool,
    pub(crate) mask: Option<u8>,
    pub(crate) mask_only: Sgprs,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Effects {
    pub(crate) sgpr: Scalars,
    pub(crate) scc: Scc,
    pub(crate) exec: Exec,
    pub(crate) vgpr: Vectors,
    pub(crate) memory: Memory,
    pub(crate) fence: Fence,
    pub(crate) lanes: Lanes,
}

impl Effects {
    pub(crate) fn of(inst: &Instruction, fields: &Fields, wave64: bool) -> Self {
        let name = inst.name().unwrap_or("");
        Self {
            sgpr: sgprs(fields, name, wave64),
            scc: Scc {
                read: reads_scc(fields, name),
                write: writes_scc(name),
            },
            exec: exec(inst, fields, name, wave64),
            vgpr: vgprs(fields, name),
            memory: memory(inst, fields, name),
            fence: fence(name),
            lanes: lanes(inst, fields, name, wave64),
        }
    }

    pub(crate) fn live_sgprs(&self) -> Sgprs {
        if self.exec.masked {
            self.sgpr.read.or(self.exec.regs)
        } else {
            self.sgpr.read
        }
    }

    pub(crate) fn cross_lane(&self, pixel: bool) -> bool {
        self.lanes.cross || pixel && self.lanes.quad
    }
}

pub(crate) fn operands(fields: &Fields, name: &str) -> Scalars {
    let mut read = Sgprs::NONE;
    let mut write = Sgprs::NONE;
    match fields {
        Fields::Sop { dst, src, imm } => {
            for s in src {
                read.operand(s);
            }
            if let Some(d) = dst {
                let keeps = name.starts_with("s_bitset") || name.starts_with("s_cmov");
                if keeps
                    || imm.is_some()
                        && !matches!(name, "s_movk_i32" | "s_getreg_b32" | "s_call_b64")
                {
                    read.operand(d);
                }
                write.operand(d);
            }
        }
        Fields::Smem {
            data,
            base,
            soffset,
            ..
        } => {
            read.operand(base);
            read.operand(soffset);
            if let Some(d) = data {
                if name.contains("_store_") || name.contains("_atomic_") {
                    read.operand(d);
                }
                if !name.contains("_store_") {
                    write.operand(d);
                }
            }
        }
        Fields::Valu(v) => {
            for s in &v.src {
                read.operand(s);
            }
            for d in v.dst.iter().chain(&v.carry) {
                match *d {
                    // Its VOP3 and SDWA forms can name another SGPR, which keeps its value: a `v_cmpx` writes exec alone.
                    Operand::Scalar { dwords, .. } if name.starts_with("v_cmpx_") => write.span(EXEC, dwords),
                    _ => write.operand(d),
                }
            }
        }
        Fields::Buffer { rsrc, soffset, .. } => {
            read.operand(rsrc);
            read.operand(soffset);
        }
        Fields::Image { rsrc, sampler, .. } => {
            read.operand(rsrc);
            if let Some(s) = sampler {
                read.operand(s);
            }
        }
        Fields::Flat { saddr: Some(s), .. } => read.operand(s),
        _ => {}
    }
    Scalars {
        read,
        write,
        def: write,
    }
}

pub(crate) fn sgprs(fields: &Fields, name: &str, wave64: bool) -> Scalars {
    let Scalars {
        mut read,
        mut write,
        ..
    } = operands(fields, name);
    let vcc = Sgprs::pair(VCC, wave64);
    let exec = Sgprs::pair(EXEC, wave64);
    if let Fields::Valu(v) = fields {
        if v.carry.is_none() && name.contains("_co_") {
            write = write.or(vcc);
        }
        if name.starts_with("v_div_fmas_") {
            read = read.or(vcc);
        }
    }
    for op in inline_sources(fields) {
        match *op {
            Operand::Const(251) => read = read.or(vcc),
            Operand::Const(252) => read = read.or(exec),
            _ => {}
        }
    }
    if writes_exec_implicitly(name) {
        read = read.or(exec);
        write = write.or(exec);
    }
    if reads_m0(name) {
        read.add(usize::from(M0));
    }
    let mut def = write;
    if name.starts_with("s_movrel") {
        read = read.or(Sgprs::ALLOCATABLE);
        if name.starts_with("s_movreld") {
            write = write.or(Sgprs::ALLOCATABLE);
        }
        def = def.minus(Sgprs::ALLOCATABLE);
    }
    if name.starts_with("s_cmov") {
        def = Sgprs::NONE;
    }
    Scalars { read, write, def }
}

fn inline_sources(fields: &Fields) -> &[Operand] {
    match fields {
        Fields::Sop { src, .. } => src.as_slice(),
        Fields::Valu(v) => v.src.as_slice(),
        Fields::Buffer { soffset, .. } | Fields::Smem { soffset, .. } => {
            std::slice::from_ref(soffset)
        }
        _ => &[],
    }
}

fn writes_exec_implicitly(name: &str) -> bool {
    name.starts_with("v_cmpx_") || name.contains("_saveexec_") || name.contains("_wrexec_")
}

fn reads_m0(name: &str) -> bool {
    name.starts_with("s_sendmsg")
        || name.starts_with("v_movrel")
        || name.starts_with("v_swaprel")
        || name.starts_with("ds_gws")
        || matches!(name, "ds_append" | "ds_consume")
        || name.starts_with("s_set_gpr_idx")
        || name.starts_with("s_movrel")
}

pub(crate) fn reads_scc(fields: &Fields, name: &str) -> bool {
    if matches!(
        name,
        "s_cmov_b32"
            | "s_cmov_b64"
            | "s_cmovk_i32"
            | "s_cselect_b32"
            | "s_cselect_b64"
            | "s_addc_u32"
            | "s_subb_u32"
    ) {
        return true;
    }
    match fields {
        Fields::Sop { .. } | Fields::Valu(_) | Fields::Buffer { .. } | Fields::Smem { .. } => {
            inline_sources(fields)
                .iter()
                .any(|o| matches!(o, Operand::Const(253)))
        }
        _ => false,
    }
}

pub(crate) fn writes_scc(name: &str) -> bool {
    matches!(
        name,
        "s_add_u32"
            | "s_add_i32"
            | "s_sub_u32"
            | "s_sub_i32"
            | "s_addc_u32"
            | "s_subb_u32"
            | "s_addk_i32"
            | "s_min_i32"
            | "s_min_u32"
            | "s_max_i32"
            | "s_max_u32"
            | "s_abs_i32"
            | "s_absdiff_i32"
            | "s_lshl1_add_u32"
            | "s_lshl2_add_u32"
            | "s_lshl3_add_u32"
            | "s_lshl4_add_u32"
            | "s_and_b32"
            | "s_or_b32"
            | "s_xor_b32"
            | "s_andn2_b32"
            | "s_orn2_b32"
            | "s_nand_b32"
            | "s_nor_b32"
            | "s_xnor_b32"
            | "s_not_b32"
            | "s_and_b64"
            | "s_or_b64"
            | "s_xor_b64"
            | "s_andn2_b64"
            | "s_orn2_b64"
            | "s_nand_b64"
            | "s_nor_b64"
            | "s_xnor_b64"
            | "s_not_b64"
            | "s_wqm_b32"
            | "s_wqm_b64"
            | "s_quadmask_b32"
            | "s_quadmask_b64"
            | "s_lshl_b32"
            | "s_lshr_b32"
            | "s_ashr_i32"
            | "s_lshl_b64"
            | "s_lshr_b64"
            | "s_ashr_i64"
            | "s_bfe_u32"
            | "s_bfe_i32"
            | "s_bfe_u64"
            | "s_bfe_i64"
            | "s_bcnt1_i32_b32"
            | "s_bcnt0_i32_b32"
            | "s_bcnt1_i32_b64"
            | "s_bcnt0_i32_b64"
    ) || name.contains("_saveexec_")
        || name.contains("_wrexec_")
        || name.starts_with("s_cmp_")
        || name.starts_with("s_cmpk_")
        || name.starts_with("s_bitcmp0_")
        || name.starts_with("s_bitcmp1_")
}

pub(crate) fn condition(cond: &str, wave64: bool) -> (Sgprs, bool) {
    match cond {
        "s_cbranch_scc0" | "s_cbranch_scc1" => (Sgprs::NONE, true),
        "s_cbranch_vccz" | "s_cbranch_vccnz" => (Sgprs::pair(VCC, wave64), false),
        "s_cbranch_execz" | "s_cbranch_execnz" => (Sgprs::pair(EXEC, wave64), false),
        _ => (Sgprs::NONE, false),
    }
}

pub(crate) fn exec(inst: &Instruction, fields: &Fields, name: &str, wave64: bool) -> Exec {
    let regs = Sgprs::pair(EXEC, wave64);
    let written = operands(fields, name).write;
    let narrows = narrows_exec(fields, name);
    Exec {
        regs,
        masked: matches!(
            inst.encoding,
            Encoding::Vop1
                | Encoding::Vop2
                | Encoding::Vopc
                | Encoding::Vop3
                | Encoding::Vop3p
                | Encoding::Vintrp
                | Encoding::Ds
                | Encoding::Mubuf
                | Encoding::Mtbuf
                | Encoding::Mimg
                | Encoding::Flat
                | Encoding::Global
                | Encoding::Scratch
                | Encoding::Exp
        ),
        write: written.has(usize::from(EXEC))
            || wave64 && written.has(usize::from(EXEC) + 1)
            || writes_exec_implicitly(name),
        narrows,
        masks: narrows && !name.starts_with("s_mov_"),
    }
}

fn narrows_exec(fields: &Fields, name: &str) -> bool {
    let base = name
        .strip_suffix("_b32")
        .or_else(|| name.strip_suffix("_b64"))
        .unwrap_or(name);
    if name.starts_with("v_cmpx_") {
        return true;
    }
    if matches!(
        base,
        "s_and_saveexec" | "s_andn1_saveexec" | "s_andn1_wrexec"
    ) {
        return !matches!(
            fields,
            Fields::Sop {
                dst: Some(Operand::Scalar {
                    code: EXEC | 127,
                    ..
                }),
                ..
            }
        );
    }
    let Fields::Sop {
        dst: Some(Operand::Scalar { code: EXEC, .. }),
        src,
        ..
    } = fields
    else {
        return false;
    };
    let is_exec = |o: &Operand| matches!(o, Operand::Scalar { code: EXEC, .. });
    match base {
        "s_and" => src.iter().any(is_exec),
        "s_andn2" => src.first().is_some_and(is_exec),
        "s_mov" => src
            .first()
            .is_some_and(|o| is_exec(o) || matches!(o, Operand::Const(128))),
        _ => false,
    }
}

pub(crate) fn half(name: &str) -> bool {
    let full = [
        "v_pk_",
        "v_cvt_pk",
        "v_cvt_f32_",
        "v_cvt_u32_",
        "v_cvt_i32_",
        "v_pack_b32_",
        "v_dot",
    ]
    .iter()
    .any(|p| name.starts_with(p))
        || matches!(name, "v_mad_u32_u16" | "v_mad_i32_i16" | "v_sad_u16");
    !full
        && (["_f16", "_u16", "_i16", "_b16"]
            .iter()
            .any(|t| name.ends_with(t))
            || ["_f16_", "_u16_", "_i16_", "_b16_"]
                .iter()
                .any(|t| name.contains(t)))
}

fn merges(v: &super::Valu, name: &str) -> bool {
    v.dpp.is_some()
        || v.sdwa.is_some()
        || matches!(
            name,
            "v_writelane_b32" | "v_permlane16_b32" | "v_permlanex16_b32"
        )
        || name.starts_with("v_fmac_")
        || name.starts_with("v_mac_")
        || name.contains("dot2c")
        || name.contains("dot4c")
        || name.contains("dot8c")
        || half(name)
}

fn crosses(name: &str) -> bool {
    matches!(
        name,
        "v_readlane_b32"
            | "v_readfirstlane_b32"
            | "v_writelane_b32"
            | "v_permlane16_b32"
            | "v_permlanex16_b32"
            | "ds_swizzle_b32"
            | "ds_permute_b32"
            | "ds_bpermute_b32"
    )
}

fn reads_the_quad(fields: &Fields) -> bool {
    let shared = |o: &Operand| !matches!(o, Operand::Vector { .. });
    matches!(fields, Fields::Image { op, rsrc, sampler, .. } if op.implicit_lod() && shared(rsrc) && sampler.as_ref().is_none_or(shared))
}

pub(crate) fn vgprs(fields: &Fields, name: &str) -> Vectors {
    let mut v = Vectors::default();
    if name.starts_with("v_movrel")
        || name.starts_with("v_swaprel")
        || name.starts_with("s_set_gpr_idx")
    {
        v.relative = true;
        v.read = Vgprs::ALL;
        if let ("v_movrels_b32", Fields::Valu(valu)) = (name, fields) {
            if let Some(d) = &valu.dst {
                v.write.operand(d, 1);
            }
        } else if !name.starts_with("s_") {
            v.write = Vgprs::ALL;
        }
        return v;
    }
    let atomic = name.contains("atomic");
    let store = name.contains("store");
    match fields {
        Fields::Valu(valu) => {
            let cross = valu.dpp.is_some() || crosses(name);
            for s in &valu.src {
                v.read.operand(s, 1);
                if cross {
                    v.cross.operand(s, 1);
                }
            }
            if let Some(d) = &valu.dst {
                v.write.operand(d, 1);
                if name == "v_writelane_b32" {
                    v.cross.operand(d, 1);
                }
                if name == "v_swap_b32" {
                    if let Some(s) = valu.src.first() {
                        v.write.operand(s, 1);
                    }
                } else if !merges(valu, name) {
                    v.def.operand(d, 1);
                }
            }
        }
        Fields::Vintrp { dst, src, .. } => {
            v.read.operand(src, 1);
            v.write.operand(dst, 1);
            if !name.contains("_p2_") {
                v.def.operand(dst, 1);
            }
        }
        Fields::Ds {
            dst, addr, data, ..
        } => {
            let cross = crosses(name);
            for op in addr.iter().chain(data) {
                v.read.operand(op, 1);
                if cross {
                    v.cross.operand(op, 1);
                }
            }
            if let Some(d) = dst {
                v.write.operand(d, 1);
                if cross || name.starts_with("ds_read") && !name.contains("_d16") {
                    v.def.operand(d, 1);
                }
            }
        }
        Fields::Buffer {
            data,
            addr,
            offen,
            idxen,
            lds,
            tfe,
            cache,
            ..
        } => {
            if *idxen || *offen {
                v.read.operand(addr, 1 + usize::from(*idxen && *offen));
            }
            if let Some(d) = data {
                if store || atomic {
                    v.read.operand(d, 1);
                }
                if !store && (!atomic || cache.glc) {
                    v.write.operand(d, 1);
                }
                if name.contains("_load_")
                    && !store
                    && !atomic
                    && !lds
                    && !tfe
                    && !name.contains("_d16")
                {
                    v.def.operand(d, 1);
                }
            }
        }
        Fields::Image {
            op,
            data,
            addr,
            dmask,
            d16,
            tfe,
            lwe,
            cache,
            ..
        } => {
            for a in addr {
                v.read.operand(a, 1);
            }
            if reads_the_quad(fields) {
                for a in addr {
                    v.quad.operand(a, 1);
                }
            }
            if store || atomic {
                v.read.operand(data, 1);
            }
            if !store && (!atomic || cache.glc) {
                v.write.operand(data, 1);
            }
            let expected = if op.gather() {
                4
            } else {
                dmask.count_ones() as u8
            };
            if !store
                && !atomic
                && !d16
                && !tfe
                && !lwe
                && !name.contains("bvh")
                && expected > 0
                && matches!(data, Operand::Vector { dwords, .. } if *dwords == expected)
            {
                v.def.operand(data, 1);
            }
        }
        Fields::Flat {
            dst,
            addr,
            data,
            lds,
            ..
        } => {
            for op in addr.iter().chain(data) {
                v.read.operand(op, 1);
            }
            if let Some(d) = dst {
                v.write.operand(d, 1);
                if name.contains("_load_") && !name.contains("_d16") && !lds {
                    v.def.operand(d, 1);
                }
            }
        }
        Fields::Exp { src, .. } => {
            for s in src.iter().flatten() {
                v.read.operand(s, 1);
            }
        }
        Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. } => {}
    }
    v
}

pub(crate) fn memory(inst: &Instruction, fields: &Fields, name: &str) -> Memory {
    let access = |space: Spaces| {
        if name.contains("atomic") {
            Memory {
                read: space,
                write: space,
            }
        } else if name.contains("store") {
            Memory {
                read: Spaces::NONE,
                write: space,
            }
        } else {
            Memory {
                read: space,
                write: Spaces::NONE,
            }
        }
    };
    let mut memory = match inst.encoding {
        Encoding::Smem
            if name.starts_with("s_dcache")
                || matches!(
                    name,
                    "s_gl1_inv"
                        | "s_memtime"
                        | "s_memrealtime"
                        | "s_atc_probe"
                        | "s_atc_probe_buffer"
                ) =>
        {
            Memory::default()
        }
        Encoding::Smem => access(Spaces::SCALAR),
        Encoding::Mubuf | Encoding::Mtbuf if name.starts_with("buffer_gl") => Memory::default(),
        Encoding::Mimg if name.starts_with("image_get_resinfo") => Memory::default(),
        Encoding::Mubuf | Encoding::Mtbuf | Encoding::Mimg | Encoding::Flat | Encoding::Global => {
            access(Spaces::GLOBAL)
        }
        Encoding::Scratch => access(Spaces::SCRATCH),
        Encoding::Ds => {
            let space = if name.starts_with("ds_gws")
                || name == "ds_ordered_count"
                || matches!(fields, Fields::Ds { gds: true, .. })
            {
                Spaces::GDS
            } else {
                Spaces::LDS
            };
            match name {
                "ds_swizzle_b32" | "ds_permute_b32" | "ds_bpermute_b32" | "ds_nop" => {
                    Memory::default()
                }
                _ if name.starts_with("ds_read") => Memory {
                    read: space,
                    write: Spaces::NONE,
                },
                _ if name.starts_with("ds_write") => Memory {
                    read: Spaces::NONE,
                    write: space,
                },
                _ => Memory {
                    read: space,
                    write: space,
                },
            }
        }
        _ => Memory::default(),
    };
    if matches!(
        fields,
        Fields::Buffer { lds: true, .. } | Fields::Flat { lds: true, .. }
    ) {
        memory.write = memory.write.or(Spaces::LDS);
    }
    memory
}

pub(crate) fn fence(name: &str) -> Fence {
    Fence {
        barrier: name == "s_barrier" || name.starts_with("ds_gws"),
        cache: name.starts_with("s_dcache")
            || name.starts_with("s_icache")
            || matches!(name, "s_gl1_inv" | "buffer_gl0_inv" | "buffer_gl1_inv"),
        message: name.starts_with("s_sendmsg") || name.starts_with("s_ttrace"),
        mode: name.starts_with("s_setreg") || matches!(name, "s_round_mode" | "s_denorm_mode"),
    }
}

pub(crate) fn lane_mask(fields: &Fields, name: &str) -> Option<u8> {
    let Fields::Valu(v) = fields else {
        return None;
    };
    if matches!(
        name,
        "v_cndmask_b32" | "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32"
    ) {
        if let Some(&Operand::Scalar { code, .. }) = v.src.get(2) {
            return Some(code & 0x7F);
        }
    } else if name.starts_with("v_div_fmas_") {
        return Some(VCC);
    }
    None
}

pub(crate) fn lanes(inst: &Instruction, fields: &Fields, name: &str, wave64: bool) -> Lanes {
    let mask = lane_mask(fields, name);
    let mask_only = match (mask, fields) {
        (Some(m), Fields::Valu(v)) => {
            let data = if name.starts_with("v_div_fmas_") {
                v.src.as_slice()
            } else {
                &v.src[..v.src.len().min(2)]
            };
            let mut scalar = Sgprs::NONE;
            for s in data {
                match *s {
                    Operand::Scalar { code, dwords } => scalar.span(code & 0x7F, dwords.max(1)),
                    Operand::Const(251) => scalar = scalar.or(Sgprs::pair(VCC, wave64)),
                    Operand::Const(252) => scalar = scalar.or(Sgprs::pair(EXEC, wave64)),
                    _ => {}
                }
            }
            Sgprs::pair(m, wave64).minus(scalar)
        }
        _ => Sgprs::NONE,
    };
    Lanes {
        cross: crosses(name) || matches!(fields, Fields::Valu(v) if v.dpp.is_some()),
        quad: inst.encoding == Encoding::Mimg && reads_the_quad(fields),
        mask,
        mask_only,
    }
}
