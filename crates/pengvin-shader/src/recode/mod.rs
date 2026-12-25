mod ahead;
pub(crate) mod buffers;
pub(crate) mod entry;
pub(crate) mod exports;
mod fit;
pub(crate) mod flow;
mod fresh;
pub(crate) mod images;
pub(crate) mod instructions;
pub(crate) mod interpolation;
pub(crate) mod live;
pub(crate) mod module;
mod opcodes;
mod origin;
pub(crate) mod scalars;

use std::collections::BTreeMap;

use smallvec::SmallVec;

use crate::gfx10::{self, Encoding};
use crate::spirv::{CompiledShader, HostGfx, RayNodes, ShaderOptions, ShaderStage};

pub use entry::rows::free_parameter;
pub use entry::table;
pub use module::{HAS_BARRIER, MAGIC, VERSION, halves, is_module};

pub(crate) const SCC: u16 = 253;
pub(crate) const EXEC: u16 = 126;
pub(crate) const VCC: u16 = 106;
pub(crate) const M0: u16 = 124;
pub(crate) const V0: u16 = 256;
pub(crate) const SGPRS: u16 = 106;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Card {
    Rdna2,
    Rdna3,
    Rdna4,
}

impl Card {
    pub(crate) fn of(gfx: HostGfx) -> Option<Self> {
        match gfx {
            HostGfx::Gfx10_3 => Some(Self::Rdna2),
            HostGfx::Gfx11 => Some(Self::Rdna3),
            HostGfx::Gfx12 => Some(Self::Rdna4),
            HostGfx::Gfx10_1 => None,
        }
    }
}

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum Refused {
    #[error("{0}")]
    Stage(&'static str),
    #[error("{what} at {at:#x}")]
    At { at: usize, what: String },
    #[error(transparent)]
    Decode(#[from] crate::ShaderError),
}

pub(crate) fn refuse<T>(at: usize, what: impl Into<String>) -> Result<T, Refused> {
    Err(Refused::At { at, what: what.into() })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Arg {
    Reg(u16, u8),
    Value(u64, u8),
    Attribute(u8, u8, bool),
    None,
}

pub(crate) fn s(r: u16, n: u8) -> Arg {
    Arg::Reg(r, n)
}

pub(crate) fn v(r: u16, n: u8) -> Arg {
    Arg::Reg(V0 + r, n)
}

pub(crate) fn k(x: u32) -> Arg {
    Arg::Value(x.into(), 4)
}

impl Arg {
    pub(crate) fn sgpr(&self) -> Option<u16> {
        match *self {
            Arg::Reg(r, _) if r < V0 => Some(r),
            _ => None,
        }
    }

    pub(crate) fn vgpr(&self) -> Option<u16> {
        match *self {
            Arg::Reg(r, _) if r >= V0 => Some(r - V0),
            _ => None,
        }
    }

    pub(crate) fn dwords(&self) -> u8 {
        match *self {
            Arg::Reg(_, n) => n,
            _ => 1,
        }
    }

    pub(crate) fn sgprs(&self) -> std::ops::Range<u16> {
        match *self {
            Arg::Reg(r, n) if r < V0 => r..r + u16::from(n),
            _ => 0..0,
        }
    }

    pub(crate) fn vgprs(&self) -> std::ops::Range<u16> {
        match *self {
            Arg::Reg(r, n) if r >= V0 => r - V0..r - V0 + u16::from(n),
            _ => 0..0,
        }
    }

    pub(crate) fn constant(&self) -> Option<u32> {
        match *self {
            Arg::Value(x, _) => Some(x as u32),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub(crate) enum Format {
    Sop1,
    Sop2,
    Sopk,
    Sopp,
    Sopc,
    Smem,
    Vop1,
    Vop2,
    Vopc,
    Vop3,
    Vop3p,
    Vinterp,
    Vintrp,
    LdsDirect,
    Ds,
    Mubuf,
    Mtbuf,
    Mimg,
    Global,
    Export,
    Barrier,
    CodeAddress,
    DualExport,
}

impl Format {
    pub(crate) fn scalar(self) -> bool {
        matches!(self, Self::Sop1 | Self::Sop2 | Self::Sopk | Self::Sopc)
    }

    pub(crate) fn vector(self) -> bool {
        matches!(self, Self::Vop1 | Self::Vop2 | Self::Vopc | Self::Vop3 | Self::Vop3p | Self::Vinterp | Self::Vintrp)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Code {
    Console(u16),
    Card(&'static str),
}

pub(crate) const GLC: u32 = 1 << 0;
pub(crate) const SLC: u32 = 1 << 1;
pub(crate) const DLC: u32 = 1 << 2;
const EXEC_ON_HIER_FAIL: u32 = 1 << 9;
const EXEC_ON_NOOP: u32 = 1 << 10;
pub(crate) const STORE: u32 = 1 << 3;
pub(crate) const ATOMIC: u32 = 1 << 4;
pub(crate) const OFFEN: u32 = 1 << 5;
pub(crate) const IDXEN: u32 = 1 << 6;
pub(crate) const TFE: u32 = 1 << 7;
pub(crate) const RETURNS: u32 = 1 << 8;
pub(crate) const RING: u32 = 1 << 9;
pub(crate) const UNORM: u32 = 1 << 10;
pub(crate) const A16: u32 = 1 << 11;
pub(crate) const D16: u32 = 1 << 12;
pub(crate) const LWE: u32 = 1 << 13;
pub(crate) const R128: u32 = 1 << 14;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct Extra(pub [u32; 3]);

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Modifiers {
    pub neg: u8,
    pub neg_hi: u8,
    pub abs: u8,
    pub opsel: u8,
    pub opsel_hi: u8,
    pub omod: u8,
    pub clamp: bool,
}

impl Modifiers {
    pub(crate) fn pack(self) -> u32 {
        u32::from(self.neg)
            | u32::from(self.neg_hi) << 4
            | u32::from(self.abs) << 8
            | u32::from(self.opsel) << 12
            | u32::from(self.opsel_hi) << 16
            | u32::from(self.omod) << 20
            | u32::from(self.clamp) << 22
    }

    pub(crate) fn none(self) -> bool {
        self.pack() == 0
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Inst {
    pub format: Format,
    pub code: Code,
    pub e64: bool,
    pub defs: SmallVec<[Arg; 3]>,
    pub args: SmallVec<[Arg; 8]>,
    pub extra: Extra,
    pub target: Option<usize>,
    pub at: usize,
}

impl Inst {
    pub(crate) fn new(format: Format, code: Code, defs: &[Arg], args: &[Arg]) -> Self {
        Self {
            format,
            code,
            e64: false,
            defs: SmallVec::from_slice(defs),
            args: SmallVec::from_slice(args),
            extra: Extra::default(),
            target: None,
            at: 0,
        }
    }

    pub(crate) fn card(format: Format, name: &'static str, defs: &[Arg], args: &[Arg]) -> Self {
        Self::new(format, Code::Card(name), defs, args)
    }

    pub(crate) fn vop3(name: &'static str, defs: &[Arg], args: &[Arg]) -> Self {
        Self { e64: true, ..Self::card(Format::Vop3, name, defs, args) }
    }

    pub(crate) fn with(mut self, extra: [u32; 3]) -> Self {
        self.extra = Extra(extra);
        self
    }

    pub(crate) fn at(mut self, at: usize) -> Self {
        self.at = at;
        self
    }

    pub(crate) fn is(&self, format: Format, code: u16) -> bool {
        self.format == format && self.code == Code::Console(code)
    }

    pub(crate) fn named(&self, name: &str) -> bool {
        matches!(self.code, Code::Card(n) if n == name)
    }

    pub(crate) fn ends(&self) -> bool {
        self.format == Format::Sopp && self.named("s_endpgm")
    }

    pub(crate) fn jumps_always(&self) -> bool {
        self.format == Format::Sopp && self.named("s_branch")
    }

    pub(crate) fn writes(&self, r: u16) -> bool {
        self.defs.iter().any(|d| d.sgprs().contains(&r))
    }

    pub(crate) fn reads(&self, r: u16) -> bool {
        self.args.iter().any(|a| a.sgprs().contains(&r))
    }
}

pub(crate) fn mov(to: Arg, from: Arg) -> Inst {
    let vector = matches!(to, Arg::Reg(r, _) if r >= V0);
    match (vector, to.dwords()) {
        (true, _) => Inst::card(Format::Vop1, "v_mov_b32", &[to], &[from]),
        (false, 2) => Inst::card(Format::Sop1, "s_mov_b64", &[to], &[from]),
        (false, _) => Inst::card(Format::Sop1, "s_mov_b32", &[to], &[from]),
    }
}

#[derive(Debug, Default)]
pub(crate) struct Block {
    pub insts: Vec<Inst>,
    pub next: Vec<usize>,
    pub kind: u32,
    pub depth: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum Source {
    PushWord,
    PushAddress,
    GroupX,
    GroupY,
    GroupZ,
    GroupsX,
    GroupsY,
    WaveInfo,
    MergedWave,
    GroupInfo,
    LocalX,
    LocalY,
    LocalZ,
    VertexIndex,
    InstanceIndex,
    BaseVertex,
    BaseInstance,
    PrimitiveMask,
    PixelInputs,
    AttributeRing,
    AttributeOffset,
    Primitive,
    WaveId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Input {
    pub source: Source,
    pub detail: u32,
    pub to: Arg,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Kept {
    Scalar(u16),
    Lanes(u16, u8),
    Away(u16),
}

impl Kept {
    pub(crate) fn put(self, from: u16, count: u8) -> Vec<Inst> {
        match self {
            Self::Scalar(to) if to == from => vec![],
            Self::Scalar(to) | Self::Away(to) => (0..count).map(|q| mov(s(to + u16::from(q), 1), s(from + u16::from(q), 1))).collect(),
            Self::Lanes(at, lane) => (0..count)
                .map(|q| {
                    let args = [s(from + u16::from(q), 1), k(u32::from(lane + q)), v(at, 1)];
                    Inst { e64: true, ..Inst::new(Format::Vop3, Code::Console(WRITE_LANE), &[v(at, 1)], &args) }
                })
                .collect(),
        }
    }

    pub(crate) fn get(self, to: u16, count: u8) -> Vec<Inst> {
        match self {
            Self::Scalar(_) => vec![],
            Self::Away(from) => (0..count).map(|q| mov(s(to + u16::from(q), 1), s(from + u16::from(q), 1))).collect(),
            Self::Lanes(at, lane) => (0..count)
                .map(|q| {
                    let args = [v(at, 1), k(u32::from(lane + q))];
                    Inst { e64: true, ..Inst::new(Format::Vop3, Code::Console(READ_LANE), &[s(to + u16::from(q), 1)], &args) }
                })
                .collect(),
        }
    }
}

pub(crate) const READ_LANE: u16 = 0x360;
pub(crate) const WRITE_LANE: u16 = 0x361;

pub(crate) struct Program<'a> {
    pub card: Card,
    pub options: &'a ShaderOptions,
    pub lds_bytes: u32,
    pub shares: u32,
    pub code: &'a [u8],
    pub blocks: Vec<Block>,
    pub inputs: Vec<Input>,
    pub vgprs: u16,
    pub scratch: u16,
    pub taken: live::Set,
    pub params: u32,
    pub interpolants: Vec<u32>,
    pub colors: u32,
    pub color_mask: u32,
    pub depth: u32,
    pub depth_control: u32,
    pub row: Option<entry::rows::Row>,
    pub positions: u32,
    pub clip: u32,
    pub early: live::Set,
    pub lanes_kept: u8,
    pub kept_away: u16,
    pub code_data: bool,
    pub stores: bool,
    pub notes: BTreeMap<&'static str, usize>,
}

impl Program<'_> {
    pub(crate) fn wave64(&self) -> bool {
        self.options.wave64
    }

    pub(crate) fn blends_pair(&self) -> bool {
        self.options.ps_dual_source && self.colors != 0
    }

    pub(crate) fn lanes(&self) -> u8 {
        if self.options.wave64 { 2 } else { 1 }
    }

    pub(crate) fn exec(&self) -> Arg {
        s(EXEC, self.lanes())
    }

    pub(crate) fn note(&mut self, what: &'static str) {
        *self.notes.entry(what).or_default() += 1;
    }

    pub(crate) fn has_barrier(&self) -> bool {
        self.blocks.iter().flat_map(|b| &b.insts).any(|x| x.format == Format::Barrier && !x.named("memory"))
    }

    pub(crate) fn use_scratch(&mut self, first: u16, count: u16) -> u16 {
        self.vgprs = self.vgprs.max(self.scratch + first + count);
        self.scratch + first
    }

    pub(crate) fn mark_taken(&mut self) {
        let mut taken = self.taken;
        for x in self.blocks.iter().flat_map(|b| &b.insts) {
            for a in x.defs.iter().chain(&x.args) {
                for r in a.sgprs() {
                    taken.put(r);
                }
            }
        }
        for i in &self.inputs {
            for r in i.to.sgprs() {
                taken.put(r);
            }
        }
        self.taken = taken;
    }

    fn unused(count: u16, busy: impl Fn(u16) -> bool) -> Option<u16> {
        let align = if count == 1 { 1 } else if count == 2 { 2 } else { 4 };
        (0..=SGPRS - count).rev().find(|r| r % align == 0 && (*r..r + count).all(|q| !busy(q)))
    }

    pub(crate) fn hold(&mut self, count: u16) -> Option<u16> {
        let first = Self::unused(count, |q| self.taken.has(q) || self.early.has(q))?;
        for r in first..first + count {
            self.taken.put(r);
            self.early.put(r);
        }
        Some(first)
    }

    pub(crate) fn early(&mut self, count: u16) -> Result<u16, Refused> {
        let inputs = self.taken_by_inputs();
        let first = Self::unused(count, |q| self.early.has(q) || inputs.has(q))
            .ok_or(Refused::Stage("no scalar register is free at the start"))?;
        (first..first + count).for_each(|r| self.early.put(r));
        Ok(first)
    }

    pub(crate) fn keep(&mut self, count: u8) -> Result<Kept, Refused> {
        if let Some(r) = self.hold(count.into()) {
            return Ok(Kept::Scalar(r));
        }
        if self.scratch + 26 >= 256 {
            let first = fit::AWAY + self.kept_away;
            self.kept_away += u16::from(count);
            self.note("values kept where the title leaves room");
            return if self.kept_away > fit::MOST_AWAY { Err(Refused::Stage("too many values to keep")) } else { Ok(Kept::Away(first)) };
        }
        let lane = self.lanes_kept;
        if lane + count > 32 {
            return Err(Refused::Stage("no lane is left to keep a value in"));
        }
        self.lanes_kept += count;
        self.note("values kept in a vector register");
        Ok(Kept::Lanes(self.use_scratch(26, 1), lane))
    }
}

fn plain(options: &ShaderOptions) -> Result<Card, Refused> {
    let card = Card::of(options.target.gfx).ok_or(Refused::Stage("the card has another instruction set"))?;
    let off = |why| Err(Refused::Stage(why));
    if !options.target.recodes() || options.strip_custom_ext_for_validation {
        return off("the driver does not take the card's code");
    }
    if options.full_buffers || options.harness.is_some() || options.probe.is_some() || options.card_check.is_some() {
        return off("a measured translation");
    }
    if options.variants.is_some() {
        return off("several programs merged into one");
    }
    if options.separate_sun_depth || options.long_sun_depth || options.tree_fade || options.child_fade || options.raw_reflections {
        return off("a program this version changes");
    }
    if options.scratch_bytes != 0 {
        return off("private memory");
    }
    if options.mesh_draws || options.mesh_statistics || options.payload_bytes != 0 {
        return off("a mesh form kept for the translator");
    }
    if options.ps_in_control >> 9 & 0x1f != 0 {
        return off("attributes of whole primitives");
    }
    if options.stage != ShaderStage::Pixel && !options.ps_input_cntl.is_empty() {
        return off("outputs split for a translated pixel program");
    }
    if options.pixel_offsets.is_some() || options.mesh_offset.is_some() {
        return off("a program shared by several table layouts");
    }
    match options.stage {
        ShaderStage::Compute | ShaderStage::Pixel | ShaderStage::Mesh | ShaderStage::Vertex => Ok(card),
        _ => off("a stage the title does not send"),
    }
}

pub(crate) fn build<'a>(code: &'a [u8], options: &'a ShaderOptions) -> Result<Program<'a>, Refused> {
    build_with(code, options, true)
}

fn build_with<'a>(code: &'a [u8], options: &'a ShaderOptions, early: bool) -> Result<Program<'a>, Refused> {
    let card = plain(options)?;
    let decoded = gfx10::decode(code)?;
    if options.target.ray_nodes != RayNodes::Native
        && decoded.iter().any(|i| i.encoding == Encoding::Mimg && matches!(i.opcode, 0xe6 | 0xe7))
    {
        return Err(Refused::Stage("the title's ray walk is replaced by the card's"));
    }
    let mut program = flow::arrange(card, code, options, &decoded)?;
    program.stores = decoded.iter().any(crate::spirv::writes_memory);
    // Nor does a zero register say that the program stores: the depth test would then drop the pixels that must still
    // run for their stores.
    let stores = options.stage == ShaderStage::Pixel && options.db_shader_control == 0 && program.stores;
    fresh::mark(&mut program, &decoded);
    drop(decoded);
    scalars::unswap(&mut program);
    scalars::code_addresses(&mut program)?;
    images::follow(&mut program)?;
    entry::begin(&mut program)?;
    exports::lower(&mut program)?;
    if stores {
        program.depth_control |= EXEC_ON_HIER_FAIL | EXEC_ON_NOOP;
    }
    fit::roam(&mut program)?;
    buffers::settle(&mut program)?;
    if options.stage == ShaderStage::Pixel {
        interpolation::load(&mut program)?;
    }
    fit::fit(&mut program)?;
    if early {
        ahead::early(&mut program);
    }
    let selects = |x: &Inst| x.extra.0[2] & instructions::KEPT_WORDS != 0;
    let short = |x: &&Inst| !x.e64 && !selects(x) && matches!(x.format, Format::Vop2 | Format::Vopc);
    let scalar = |x: &&Inst| x.args.get(1).is_some_and(|a| a.sgpr().is_some());
    if let Some(x) = program.blocks.iter().flat_map(|b| &b.insts).filter(short).find(scalar) {
        return refuse(x.at, "a short form that takes only a vector register is given a scalar one");
    }
    Ok(program)
}

pub fn recode(code: &[u8], options: &ShaderOptions) -> Result<CompiledShader, Refused> {
    let program = build(code, options)?;
    let mut words = module::encode(&program);
    if program.notes.contains_key(ahead::BROUGHT) {
        words.extend(module::encode(&build_with(code, options, false)?));
    }
    Ok(CompiledShader {
        stage: options.stage,
        words,
        entry_point: options.entry_point.clone(),
        workgroup_size: options.workgroup_size,
        lds_dwords: program.lds_bytes.div_ceil(4),
        uses_raw_desc: true,
        uses_bvh64: false,
        uses_demote: false,
        wave64: options.wave64,
        harness_points: Vec::new(),
        literal_samplers: Vec::new(),
    })
}

pub fn takes(code: &[u8], options: &ShaderOptions) -> Result<(), Refused> {
    build(code, options).map(drop)
}
