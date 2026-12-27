use crate::lane::maps::HashMap;

use smallvec::{SmallVec, smallvec};

use super::rays::Ray;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) struct V(pub u32);

pub(super) type Args = SmallVec<[V; 4]>;
pub(super) type At = u32;

pub(super) const NOWHERE: At = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Ty {
    None,
    Bool,
    U32,
    F32,
    Half,
    U64,
    F64,
    Words(u8),
    Floats(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Cmp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl Cmp {
    pub fn inverse(self) -> Self {
        match self {
            Self::Eq => Self::Ne,
            Self::Ne => Self::Eq,
            Self::Lt => Self::Ge,
            Self::Le => Self::Gt,
            Self::Gt => Self::Le,
            Self::Ge => Self::Lt,
        }
    }

    pub fn swapped(self) -> Self {
        match self {
            Self::Lt => Self::Gt,
            Self::Le => Self::Ge,
            Self::Gt => Self::Lt,
            Self::Ge => Self::Le,
            same => same,
        }
    }

    pub fn holds<T: PartialOrd>(self, a: T, b: T) -> bool {
        match self {
            Self::Eq => a == b,
            Self::Ne => a != b,
            Self::Lt => a < b,
            Self::Le => a <= b,
            Self::Gt => a > b,
            Self::Ge => a >= b,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Reduce {
    Add,
    Min,
    Max,
    UMin,
    UMax,
    SMin,
    SMax,
    And,
    Or,
    Xor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Pair {
    Add,
    Mul,
    Fma,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Picks(pub u16);

impl Picks {
    pub fn new(high: [u8; 2], neg: u8) -> Self {
        Self((0..3).fold(0, |all, k| {
            let bits = u16::from(high[0] >> k & 1) | u16::from(high[1] >> k & 1) << 1 | u16::from(neg >> k & 1) << 2;
            all | bits << (4 * k)
        }))
    }

    pub fn of(self, k: usize, lane: usize) -> u8 {
        (self.0 >> (4 * k + lane) & 1) as u8
    }

    pub fn neg(self, k: usize) -> bool {
        self.0 >> (4 * k + 2) & 1 != 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Atomic {
    Swap,
    CmpSwap,
    Add,
    Sub,
    SMin,
    UMin,
    SMax,
    UMax,
    FMin,
    FMax,
    And,
    Or,
    Xor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Input {
    LocalId(u8),
    GroupId(u8),
    GroupCount(u8),
    LaneInWave,
    WaveInGroup,
    Upper,
    Index,
    FragCoord(u8),
    FrontFacing,
    SampleId,
    SampleMask,
    PrimitiveId,
    Layer,
    Live,
    Weight(u8, u8),
    Thread,
    MeshGroup,
    MeshWave,
    RowEnd(u8),
    Vertex,
    Instance,
    FirstVertex,
    FirstInstance,
}

impl Input {
    pub fn even(self) -> bool {
        matches!(
            self,
            Self::GroupId(_)
                | Self::GroupCount(_)
                | Self::WaveInGroup
                | Self::Upper
                | Self::MeshGroup
                | Self::MeshWave
                | Self::RowEnd(_)
                | Self::FirstVertex
                | Self::FirstInstance
        )
    }

    pub fn even_in_group(self) -> bool {
        self.even() && !matches!(self, Self::WaveInGroup | Self::Upper | Self::MeshWave)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Lod {
    Implicit,
    Bias,
    Level,
    Zero,
    Gradients,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Sampling {
    pub dim: u8,
    pub lod: Lod,
    pub shadow: bool,
    pub gather: Option<u8>,
    pub offset: bool,
    pub clamp: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Interp {
    Set(u8),
    Flat,
    Primitive,
    Vertex(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Op {
    Const(u32),
    Undef,
    Phi,
    Part(u8),

    FAdd,
    FMul,
    FMulLegacy,
    Fma,
    FmaLegacy,
    FMin,
    FMax,
    FNeg,
    FAbs,
    FSat,
    Rcp,
    Rsq,
    Sqrt,
    Exp2,
    Log2,
    Sin,
    Cos,
    Floor,
    Ceil,
    Trunc,
    Round,
    Fract,
    Ldexp,
    FCmp(Cmp, bool),
    FClass(u16),
    CubeFace,
    CubeS,
    CubeT,
    CubeMajor,

    UToF,
    SToF,
    FToU,
    FToS,
    ToHalf,
    CutHalf,
    FromHalf,
    HalfOf(u8),
    PackHalves,
    ConvertHalves(bool),
    HalfBits,
    Paired(Pair, Picks),
    PackUnorm8(u8),

    IAdd,
    ISub,
    IMul,
    UMulHigh,
    SMulHigh,
    Shl,
    Shr,
    Sar,
    And,
    Or,
    Xor,
    Not,
    UMin,
    UMax,
    SMin,
    SMax,
    UBits,
    SBits,
    Insert(u8, u8),
    OneOf,
    BitCount,
    LowBit,
    HighBit,
    HighBitSigned,
    Reverse,
    Carry,
    Borrow,
    UCmp(Cmp),
    SCmp(Cmp),
    Bits,

    Join64,
    Low64,
    High64,
    Shl64,
    Shr64,
    Sar64,
    Add64,
    Nonzero64,
    FAdd64,
    FMul64,
    Fma64,
    FToF64,
    F64ToF,

    BAnd,
    BOr,
    BXor,
    BNot,
    Select,

    LaneBit,
    MaskWord(u8),
    HalfMask,
    AnyLane,
    QuadAny,
    ScalarNonzero,

    First,
    ReadLane,
    Shuffle,
    Reduce(Reduce),
    ReduceHalf(Reduce),
    Meet,
    Abreast,
    Settle,
    QuadLane(u8),
    LaneXor(u8),
    Slope { down: bool, coarse: bool },
    Prefix,

    Push(u8),
    PushAt,
    Row(u8),
    Input(Input),
    Interp { at: u8, chan: u8, mode: Interp },
    InterpHalf { at: u8, chan: u8, mode: Interp },
    Literal(u8),
    Table { at: u32, count: u16 },

    Title { dwords: u8, offset: i32, wide: bool },
    Root { binding: u8, lanes: u8, dwords: u8 },
    Block { dwords: u8, offset: u32 },
    Image,
    Twin,
    Own,
    Kind,
    Sampler { shadow: bool },
    Cell(u8),
    Memory { dwords: u8, align: u8, coherent: bool, fixed: bool },
    Typed { stored: bool, coherent: bool },
    StoreMemory { unit: u8, coherent: bool },
    StoreTyped { chans: u8, coherent: bool },
    BufferAtomic(Atomic),
    LoadShared,
    StoreShared,
    SharedAtomic(Atomic),

    Sample(Sampling),
    QueryLod(u8),
    QuerySize(u8),
    Fetch { dim: u8, mip: bool },
    ImageRead { dim: u8, coherent: bool },
    ImageWrite { dim: u8, coherent: bool },
    ImageAtomic { dim: u8, op: Atomic },

    RayStart { query: u8, own: bool },
    RayStep { query: u8 },
    RayTake { query: u8 },
    RayGet { query: u8, taken: bool, what: Ray },

    Demote,
    Leave,
    Barrier,
    Fence,
    Reorder { bits: u8 },
    Color { slot: u8, index: u8, kind: u8 },
    Depth,
    Stencil,
    Coverage,

    Counts,
    Position,
    Distance { cull: bool, at: u8 },
    Param { at: u8, prim: bool, half: bool, mask: u8 },
    Triangle,
}

impl Op {
    pub fn pure(self) -> bool {
        !matches!(
            self,
            Op::Phi
                | Op::AnyLane
                | Op::QuadAny
                | Op::MaskWord(_)
                | Op::HalfMask
                | Op::First
                | Op::ReadLane
                | Op::Shuffle
                | Op::Reduce(_)
                | Op::ReduceHalf(_)
                | Op::Meet
                | Op::Abreast
                | Op::Settle
                | Op::QuadLane(_)
                | Op::LaneXor(_)
                | Op::Slope { .. }
                | Op::Prefix
                | Op::Memory { .. }
                | Op::Typed { .. }
                | Op::StoreMemory { .. }
                | Op::StoreTyped { .. }
                | Op::BufferAtomic(_)
                | Op::LoadShared
                | Op::StoreShared
                | Op::SharedAtomic(_)
                | Op::Sample(_)
                | Op::QueryLod(_)
                | Op::Fetch { .. }
                | Op::ImageRead { .. }
                | Op::ImageWrite { .. }
                | Op::ImageAtomic { .. }
                | Op::RayStart { .. }
                | Op::RayStep { .. }
                | Op::RayTake { .. }
                | Op::RayGet { .. }
                | Op::Demote
                | Op::Leave
                | Op::Barrier
                | Op::Fence
                | Op::Reorder { .. }
                | Op::Color { .. }
                | Op::Depth
                | Op::Stencil
                | Op::Coverage
                | Op::Counts
                | Op::Position
                | Op::Distance { .. }
                | Op::Param { .. }
                | Op::Triangle
        )
    }

    pub fn writes(self) -> bool {
        matches!(
            self,
            Op::StoreMemory { .. }
                | Op::StoreTyped { .. }
                | Op::BufferAtomic(_)
                | Op::StoreShared
                | Op::SharedAtomic(_)
                | Op::ImageWrite { .. }
                | Op::ImageAtomic { .. }
                | Op::RayStart { .. }
                | Op::RayStep { .. }
                | Op::RayTake { .. }
                | Op::Meet
                | Op::Abreast
                | Op::Settle
                | Op::Demote
                | Op::Leave
                | Op::Barrier
                | Op::Fence
                | Op::Reorder { .. }
                | Op::Color { .. }
                | Op::Depth
                | Op::Stencil
                | Op::Coverage
                | Op::Counts
                | Op::Position
                | Op::Distance { .. }
                | Op::Param { .. }
                | Op::Triangle
        )
    }

    pub fn reads(self) -> bool {
        matches!(
            self,
            Op::Memory { .. }
                | Op::Typed { .. }
                | Op::LoadShared
                | Op::Sample(_)
                | Op::QueryLod(_)
                | Op::Fetch { .. }
                | Op::ImageRead { .. }
        )
    }

    pub fn fixed_read(self) -> bool {
        matches!(self, Op::Title { .. } | Op::Block { .. } | Op::QuerySize(_))
    }

    pub fn lanes(self) -> bool {
        matches!(
            self,
            Op::AnyLane
                | Op::QuadAny
                | Op::MaskWord(_)
                | Op::HalfMask
                | Op::First
                | Op::ReadLane
                | Op::Shuffle
                | Op::Reduce(_)
                | Op::ReduceHalf(_)
                | Op::Meet
                | Op::QuadLane(_)
                | Op::LaneXor(_)
                | Op::Slope { .. }
                | Op::Prefix
        )
    }

    pub fn commutes(self) -> bool {
        matches!(
            self,
            Op::FAdd
                | Op::FMul
                | Op::FMin
                | Op::FMax
                | Op::IAdd
                | Op::IMul
                | Op::UMulHigh
                | Op::SMulHigh
                | Op::And
                | Op::Or
                | Op::Xor
                | Op::UMin
                | Op::UMax
                | Op::SMin
                | Op::SMax
                | Op::BAnd
                | Op::BOr
                | Op::BXor
                | Op::Carry
        )
    }
}

#[derive(Clone, Debug)]
pub(super) struct Inst {
    pub op: Op,
    pub ty: Ty,
    pub args: Args,
    pub guard: Option<V>,
    pub home: At,
    pub uniform: bool,
    pub exact: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum End {
    Open,
    Jump(At),
    If(V, At, At),
    Stop,
}

#[derive(Clone, Debug)]
pub(super) struct Block {
    pub phis: Vec<V>,
    pub body: Vec<V>,
    pub end: End,
    pub preds: Vec<At>,
    pub apart: Option<usize>,
}

impl Block {
    fn new() -> Self {
        Self { phis: Vec::new(), body: Vec::new(), end: End::Open, preds: Vec::new(), apart: None }
    }
}

#[derive(Clone, Default)]
pub(super) struct Func {
    pub insts: Vec<Inst>,
    pub blocks: Vec<Block>,
    pub exact: bool,
    pub paired: bool,
    pub by_slot: bool,
    pub mixed: bool,
    pub parted: bool,
    pub size: Option<[u32; 3]>,
    pub shared: Option<u32>,
    pub joined: u8,
    known: HashMap<(Op, Ty, Args, bool), V>,
}

pub(super) fn successors(end: End) -> SmallVec<[At; 2]> {
    match end {
        End::Jump(b) => smallvec![b],
        End::If(_, a, b) if a == b => smallvec![a],
        End::If(_, a, b) => smallvec![a, b],
        End::Open | End::Stop => smallvec![],
    }
}

pub(super) const HALF_MOST: f32 = 65504.0;

fn f(bits: u32) -> f32 {
    f32::from_bits(bits)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Span {
    pub lo: f64,
    pub hi: f64,
    pub nan: bool,
}

impl Span {
    const ANY: Self = Self { lo: f64::NEG_INFINITY, hi: f64::INFINITY, nan: true };

    fn of(lo: f64, hi: f64, nan: bool) -> Self {
        let most = f64::from(f32::MAX);
        let out = |x: f64, by: f64| {
            let wide = x + by * x.abs() * 1e-6;
            if wide.is_nan() || wide.abs() > most { by * f64::INFINITY } else { wide }
        };
        Self { lo: out(lo, -1.0), hi: out(hi, 1.0), nan }
    }

    pub fn finite(self) -> bool {
        !self.nan && self.lo.is_finite() && self.hi.is_finite()
    }

    pub fn within(self, most: f64) -> bool {
        self.lo >= -most && self.hi <= most
    }

    fn join(self, other: Self) -> Self {
        Self { lo: self.lo.min(other.lo), hi: self.hi.max(other.hi), nan: self.nan || other.nan }
    }

    fn neg(self) -> Self {
        Self { lo: -self.hi, hi: -self.lo, nan: self.nan }
    }

    fn abs(self) -> Self {
        if self.lo >= 0.0 {
            self
        } else if self.hi <= 0.0 {
            self.neg()
        } else {
            Self { lo: 0.0, hi: self.hi.max(-self.lo), nan: self.nan }
        }
    }

    fn min(self, other: Self) -> Self {
        let mut hi = self.hi.min(other.hi);
        if self.nan {
            hi = hi.max(other.hi);
        }
        if other.nan {
            hi = hi.max(self.hi);
        }
        Self { lo: self.lo.min(other.lo), hi, nan: self.nan && other.nan }
    }

    fn add(self, other: Self) -> Self {
        if !self.finite() || !other.finite() {
            return Self::ANY;
        }
        Self::of(self.lo + other.lo, self.hi + other.hi, false)
    }

    fn mul(self, other: Self) -> Self {
        if !self.finite() || !other.finite() {
            return Self::ANY;
        }
        let all = [self.lo * other.lo, self.lo * other.hi, self.hi * other.lo, self.hi * other.hi];
        Self::of(all.into_iter().fold(f64::INFINITY, f64::min), all.into_iter().fold(f64::NEG_INFINITY, f64::max), false)
    }
}

impl Func {
    pub fn block(&mut self) -> At {
        self.blocks.push(Block::new());
        self.blocks.len() as At - 1
    }

    pub fn end(&mut self, at: At, end: End) {
        for to in successors(end) {
            self.blocks[to as usize].preds.push(at);
        }
        self.blocks[at as usize].end = end;
    }

    pub fn op(&self, v: V) -> Op {
        self.insts[v.0 as usize].op
    }

    pub fn ty(&self, v: V) -> Ty {
        self.insts[v.0 as usize].ty
    }

    pub fn args(&self, v: V) -> &[V] {
        &self.insts[v.0 as usize].args
    }

    pub fn uniform(&self, v: V) -> bool {
        self.insts[v.0 as usize].uniform
    }

    pub fn constant(&self, v: V) -> Option<u32> {
        match self.op(v) {
            Op::Const(bits) => Some(bits),
            _ => None,
        }
    }

    pub fn given(&self, v: V) -> bool {
        matches!(self.op(v), Op::Push(_) | Op::PushAt | Op::Row(_) | Op::Const(_))
    }

    pub fn is(&self, v: V, bits: u32) -> bool {
        self.constant(v) == Some(bits)
    }

    pub fn span(&self, v: V, depth: u32) -> Span {
        let of = self.args(v);
        if let Some(bits) = self.constant(v) {
            let x = f64::from(f(bits));
            return if x.is_nan() { Span::ANY } else { Span { lo: x, hi: x, nan: false } };
        }
        if depth == 0 {
            return Span::ANY;
        }
        let at = |k: usize| self.span(of[k], depth - 1);
        match self.op(v) {
            Op::FSat => Span { lo: 0.0, hi: 1.0, nan: false },
            Op::Fract => Span { lo: 0.0, hi: 1.0, nan: !at(0).finite() },
            Op::Sin | Op::Cos => Span { lo: -1.0, hi: 1.0, nan: !at(0).finite() },
            Op::CubeFace => Span { lo: 0.0, hi: 5.0, nan: false },
            Op::UToF => Span::of(0.0, f64::from(self.most(of[0], 6)), false),
            Op::SToF => Span { lo: -2_147_483_648.0, hi: 2_147_483_648.0, nan: false },
            Op::FNeg => at(0).neg(),
            Op::FAbs => at(0).abs(),
            Op::FMin => at(0).min(at(1)),
            Op::FMax => at(0).neg().min(at(1).neg()).neg(),
            Op::FAdd => at(0).add(at(1)),
            Op::FMul => at(0).mul(at(1)),
            Op::Fma => at(0).mul(at(1)).add(at(2)),
            Op::Floor | Op::Ceil | Op::Trunc | Op::Round => {
                let x = at(0);
                Span { lo: x.lo.floor(), hi: x.hi.ceil(), nan: x.nan }
            }
            Op::Exp2 => {
                let x = at(0);
                Span::of(x.lo.exp2(), x.hi.exp2(), x.nan)
            }
            Op::Rcp => {
                let x = at(0);
                if x.lo > 0.0 || x.hi < 0.0 { Span::of(1.0 / x.hi, 1.0 / x.lo, x.nan) } else { Span::ANY }
            }
            Op::Select => at(1).join(at(2)),
            Op::Bits | Op::ToHalf | Op::CutHalf | Op::FromHalf => at(0),
            _ => Span::ANY,
        }
    }

    pub fn inverse(&self, v: V) -> Option<V> {
        let op = match self.op(v) {
            Op::UCmp(c) => Op::UCmp(c.inverse()),
            Op::SCmp(c) => Op::SCmp(c.inverse()),
            Op::FCmp(c, ordered) => Op::FCmp(c.inverse(), !ordered),
            _ => return None,
        };
        let args = Args::from_slice(self.args(v));
        [false, true].into_iter().find_map(|exact| self.known.get(&(op, Ty::Bool, args.clone(), exact)).copied())
    }

    pub fn undefined(&self, v: V) -> bool {
        self.op(v) == Op::Undef
    }

    pub fn raw(&mut self, op: Op, ty: Ty, args: Args, home: At) -> V {
        let uniform = match op {
            Op::Const(_) | Op::Undef | Op::Push(_) | Op::Literal(_) => true,
            Op::AnyLane | Op::MaskWord(_) | Op::First | Op::ReadLane | Op::Reduce(_) => true,
            Op::Input(input) => input.even(),
            Op::Phi | Op::LaneBit | Op::Interp { .. } | Op::InterpHalf { .. } | Op::Prefix | Op::QuadAny | Op::QuadLane(_) | Op::LaneXor(_) | Op::Slope { .. } => false,
            Op::Shuffle | Op::HalfMask | Op::ReduceHalf(_) => false,
            Op::SharedAtomic(_) | Op::BufferAtomic(_) | Op::ImageAtomic { .. } | Op::RayStep { .. } | Op::RayGet { .. } => false,
            _ => args.iter().all(|&a| self.uniform(a)),
        };
        let exact = self.exact && matches!(ty, Ty::F32 | Ty::Half);
        self.insts.push(Inst { op, ty, args, guard: None, home, uniform, exact });
        V(self.insts.len() as u32 - 1)
    }

    pub fn anchor(&mut self, at: At, op: Op, ty: Ty, args: &[V]) -> V {
        let v = self.raw(op, ty, Args::from_slice(args), at);
        self.blocks[at as usize].body.push(v);
        v
    }

    pub fn only_where(&mut self, v: V, on: Option<V>) {
        let all = on.is_none_or(|on| self.uniform(on)) || self.op(v) == Op::First;
        let inst = &mut self.insts[v.0 as usize];
        inst.guard = on;
        inst.uniform &= all;
    }

    pub fn phi(&mut self, at: At, ty: Ty) -> V {
        let v = self.raw(Op::Phi, ty, Args::new(), at);
        self.blocks[at as usize].phis.push(v);
        v
    }

    fn known(&mut self, op: Op, ty: Ty, args: Args) -> V {
        let key = (op, ty, args, self.exact);
        if let Some(&v) = self.known.get(&key) {
            return v;
        }
        let v = self.raw(op, ty, key.2.clone(), NOWHERE);
        self.known.insert(key, v);
        v
    }

    pub fn word(&mut self, bits: u32) -> V {
        self.known(Op::Const(bits), Ty::U32, Args::new())
    }

    pub fn float(&mut self, value: f32) -> V {
        self.known(Op::Const(value.to_bits()), Ty::F32, Args::new())
    }

    pub fn float_bits(&mut self, bits: u32) -> V {
        self.known(Op::Const(bits), Ty::F32, Args::new())
    }

    pub fn half(&mut self, value: f32) -> V {
        self.known(Op::Const(value.to_bits()), Ty::Half, Args::new())
    }

    pub fn yes(&mut self, on: bool) -> V {
        self.known(Op::Const(u32::from(on)), Ty::Bool, Args::new())
    }

    pub fn undef(&mut self, ty: Ty) -> V {
        self.known(Op::Undef, ty, Args::new())
    }

    pub fn u(&mut self, op: Op, args: &[V]) -> V {
        self.pure(op, Ty::U32, args)
    }

    pub fn f(&mut self, op: Op, args: &[V]) -> V {
        self.pure(op, Ty::F32, args)
    }

    pub fn b(&mut self, op: Op, args: &[V]) -> V {
        self.pure(op, Ty::Bool, args)
    }

    pub fn not(&mut self, a: V) -> V {
        self.pure(Op::BNot, Ty::Bool, &[a])
    }

    pub fn and(&mut self, a: V, b: V) -> V {
        self.pure(Op::BAnd, Ty::Bool, &[a, b])
    }

    pub fn or(&mut self, a: V, b: V) -> V {
        self.pure(Op::BOr, Ty::Bool, &[a, b])
    }

    pub fn select(&mut self, c: V, a: V, b: V) -> V {
        let ty = self.ty(a);
        let b = if self.ty(b) == ty { b } else { self.cast(b, ty) };
        self.pure(Op::Select, ty, &[c, a, b])
    }

    pub fn part(&mut self, of: V, k: u8) -> V {
        let ty = match self.ty(of) {
            Ty::Floats(_) => Ty::F32,
            _ => Ty::U32,
        };
        self.pure(Op::Part(k), ty, &[of])
    }

    pub fn cast(&mut self, v: V, ty: Ty) -> V {
        let from = self.ty(v);
        if from == ty {
            return v;
        }
        match (from, ty) {
            (Ty::U32, Ty::F32) | (Ty::F32, Ty::U32) => self.pure(Op::Bits, ty, &[v]),
            (Ty::Half, Ty::F32) => self.pure(Op::FromHalf, ty, &[v]),
            (Ty::F32, Ty::Half) => self.pure(Op::ToHalf, ty, &[v]),
            (Ty::Half, Ty::U32) => self.pure(Op::HalfBits, ty, &[v]),
            (Ty::U32, Ty::Half) => self.pure(Op::HalfOf(0), ty, &[v]),
            (Ty::Bool, _) => {
                let (one, zero) = (self.word(1), self.word(0));
                let word = self.pure(Op::Select, Ty::U32, &[v, one, zero]);
                self.cast(word, ty)
            }
            (_, Ty::Bool) => {
                let word = self.cast(v, Ty::U32);
                let zero = self.word(0);
                self.pure(Op::UCmp(Cmp::Ne), Ty::Bool, &[word, zero])
            }
            _ => unreachable!("a cast from {from:?} to {ty:?}"),
        }
    }

    pub fn pure(&mut self, op: Op, ty: Ty, args: &[V]) -> V {
        let mut args = Args::from_slice(args);
        let op = match op {
            Op::UCmp(c) | Op::SCmp(c)
                if self.constant(args[0]).is_none() && self.constant(args[1]).is_none() && args[0].0 > args[1].0 =>
            {
                args.swap(0, 1);
                if matches!(op, Op::UCmp(_)) { Op::UCmp(c.swapped()) } else { Op::SCmp(c.swapped()) }
            }
            op => op,
        };
        if op.commutes() && args.len() >= 2 {
            let swap = match (self.constant(args[0]).is_some(), self.constant(args[1]).is_some()) {
                (true, false) => true,
                (false, true) => false,
                _ => args[0].0 > args[1].0,
            };
            if swap {
                args.swap(0, 1);
            }
        }
        if let Some(v) = self.fold(op, ty, &args) {
            return v;
        }
        self.known(op, ty, args)
    }

    fn fold(&mut self, op: Op, ty: Ty, args: &[V]) -> Option<V> {
        match ty {
            Ty::Bool => self.fold_bool(op, args),
            Ty::U32 => self.fold_word(op, args),
            Ty::F32 | Ty::Half => self.fold_float(op, ty, args),
            Ty::U64 if matches!(op, Op::Shl64 | Op::Shr64 | Op::Sar64) && self.is(args[1], 0) => Some(args[0]),
            _ => None,
        }
        .or_else(|| self.fold_any(op, ty, args))
    }

    fn fold_any(&mut self, op: Op, ty: Ty, args: &[V]) -> Option<V> {
        let Op::Select = op else { return None };
        let [c, a, b] = [args[0], args[1], args[2]];
        if a == b {
            return Some(a);
        }
        if let Some(on) = self.constant(c) {
            return Some(if on != 0 { a } else { b });
        }
        if self.undefined(a) {
            return Some(b);
        }
        if self.undefined(b) {
            return Some(a);
        }
        if self.op(c) == Op::BNot {
            let c = self.args(c)[0];
            return Some(self.pure(Op::Select, ty, &[c, b, a]));
        }
        if self.op(a) == Op::Select && self.args(a)[0] == c {
            let a = self.args(a)[1];
            return Some(self.pure(Op::Select, ty, &[c, a, b]));
        }
        if self.op(b) == Op::Select && self.args(b)[0] == c {
            let b = self.args(b)[2];
            return Some(self.pure(Op::Select, ty, &[c, a, b]));
        }
        if self.op(b) == Op::Select && self.args(b)[1] == a {
            let (other, rest) = (self.args(b)[0], self.args(b)[2]);
            let either = self.or(c, other);
            return Some(self.pure(Op::Select, ty, &[either, a, rest]));
        }
        if ty == Ty::F32 { self.turned_by_sign(c, a, b) } else { None }
    }

    fn fold_bool(&mut self, op: Op, args: &[V]) -> Option<V> {
        let k = |s: &Self, i: usize| args.get(i).and_then(|&a| s.constant(a));
        Some(match op {
            Op::BNot => match (k(self, 0), self.op(args[0])) {
                (Some(on), _) => self.yes(on == 0),
                (_, Op::BNot) => self.args(args[0])[0],
                (_, Op::UCmp(c)) => {
                    let of = Args::from_slice(self.args(args[0]));
                    self.pure(Op::UCmp(c.inverse()), Ty::Bool, &of)
                }
                (_, Op::SCmp(c)) => {
                    let of = Args::from_slice(self.args(args[0]));
                    self.pure(Op::SCmp(c.inverse()), Ty::Bool, &of)
                }
                (_, Op::FCmp(c, ordered)) => {
                    let of = Args::from_slice(self.args(args[0]));
                    self.pure(Op::FCmp(c.inverse(), !ordered), Ty::Bool, &of)
                }
                _ => return None,
            },
            Op::BAnd => {
                let (a, b) = (args[0], args[1]);
                if a == b || k(self, 1) == Some(1) {
                    return Some(a);
                }
                if k(self, 1) == Some(0) || self.opposite(a, b) {
                    return Some(self.yes(false));
                }
                for (x, y) in [(a, b), (b, a)] {
                    match self.op(y) {
                        Op::BAnd if self.args(y).contains(&x) => return Some(y),
                        Op::BOr if self.args(y).contains(&x) => return Some(x),
                        Op::BAnd if self.args(y).iter().any(|&z| self.opposite(x, z)) => return Some(self.yes(false)),
                        Op::BOr => {
                            let of = Args::from_slice(self.args(y));
                            for (p, q) in [(of[0], of[1]), (of[1], of[0])] {
                                if self.opposite(x, p) {
                                    return Some(self.and(x, q));
                                }
                            }
                        }
                        Op::BNot => {
                            let inner = self.args(y)[0];
                            if self.op(inner) == Op::BAnd {
                                let of = Args::from_slice(self.args(inner));
                                for (p, q) in [(of[0], of[1]), (of[1], of[0])] {
                                    if p == x {
                                        let q = self.not(q);
                                        return Some(self.and(x, q));
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                return None;
            }
            Op::BOr => {
                let (a, b) = (args[0], args[1]);
                if a == b || k(self, 1) == Some(0) {
                    return Some(a);
                }
                if k(self, 1) == Some(1) || self.opposite(a, b) {
                    return Some(self.yes(true));
                }
                for (x, y) in [(a, b), (b, a)] {
                    match self.op(y) {
                        Op::BOr if self.args(y).contains(&x) => return Some(y),
                        Op::BAnd if self.args(y).contains(&x) => return Some(x),
                        Op::BAnd => {
                            let of = Args::from_slice(self.args(y));
                            for (p, q) in [(of[0], of[1]), (of[1], of[0])] {
                                if self.opposite(x, p) {
                                    return Some(self.or(x, q));
                                }
                                if self.op(x) == Op::BAnd {
                                    let other = Args::from_slice(self.args(x));
                                    for (r, s) in [(other[0], other[1]), (other[1], other[0])] {
                                        if r == p && self.opposite(q, s) {
                                            return Some(p);
                                        }
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                return None;
            }
            Op::BXor if self.swapped(op, args).is_some() => self.swapped(op, args)?,
            Op::BXor => match (args[0], k(self, 1)) {
                (a, _) if a == args[1] => self.yes(false),
                (a, Some(0)) => a,
                (a, Some(_)) => self.not(a),
                (a, None) if self.opposite(a, args[1]) => self.yes(true),
                _ => return None,
            },
            Op::Select => {
                let (c, a, b) = (args[0], args[1], args[2]);
                match (self.constant(a), self.constant(b)) {
                    (Some(x), Some(y)) if x == y => a,
                    (Some(1), Some(0)) => c,
                    (Some(0), Some(1)) => self.not(c),
                    (Some(1), None) => self.or(c, b),
                    (None, Some(0)) => self.and(c, a),
                    (Some(0), None) => {
                        let c = self.not(c);
                        self.and(c, b)
                    }
                    (None, Some(1)) => {
                        let c = self.not(c);
                        self.or(c, a)
                    }
                    _ => return None,
                }
            }
            Op::UCmp(c) | Op::SCmp(c) => {
                let (a, b) = (args[0], args[1]);
                if a == b {
                    return Some(self.yes(matches!(c, Cmp::Eq | Cmp::Le | Cmp::Ge)));
                }
                let signed = matches!(op, Op::SCmp(_));
                if let (Some(x), Some(y)) = (k(self, 0), k(self, 1)) {
                    let on = if signed { c.holds(x as i32, y as i32) } else { c.holds(x, y) };
                    return Some(self.yes(on));
                }
                if k(self, 0).is_some() {
                    let op = if signed { Op::SCmp(c.swapped()) } else { Op::UCmp(c.swapped()) };
                    return Some(self.pure(op, Ty::Bool, &[b, a]));
                }
                if signed && matches!(c, Cmp::Eq | Cmp::Ne) {
                    return Some(self.pure(Op::UCmp(c), Ty::Bool, args));
                }
                if signed && [a, b].iter().all(|&v| self.most(v, 6) <= i32::MAX as u32) {
                    return Some(self.pure(Op::UCmp(c), Ty::Bool, args));
                }
                if let Some(y) = k(self, 1).filter(|_| !signed) {
                    let (low, high) = (self.least(a, 6), self.most(a, 6));
                    let on = match c {
                        Cmp::Lt if high < y => true,
                        Cmp::Lt if low >= y => false,
                        Cmp::Le if high <= y => true,
                        Cmp::Le if low > y => false,
                        Cmp::Gt if low > y => true,
                        Cmp::Gt if high <= y => false,
                        Cmp::Ge if low >= y => true,
                        Cmp::Ge if high < y => false,
                        Cmp::Eq | Cmp::Ne if low > y || high < y => c == Cmp::Ne,
                        _ => return self.compared(op, args),
                    };
                    return Some(self.yes(on));
                }
                if let Some(v) = self.compared(op, args) {
                    return Some(v);
                }
                return None;
            }
            Op::FCmp(c, ordered) => {
                let (x, y) = (f(k(self, 0)?), f(k(self, 1)?));
                self.yes(if x.is_nan() || y.is_nan() { !ordered } else { c.holds(x, y) })
            }
            Op::FClass(mask) => {
                let x = f(k(self, 0)?);
                let class = if x.is_nan() {
                    1
                } else {
                    let (negative, kind) = (x.is_sign_negative(), x.classify());
                    match (kind, negative) {
                        (std::num::FpCategory::Infinite, true) => 2,
                        (std::num::FpCategory::Normal, true) => 3,
                        (std::num::FpCategory::Subnormal, true) => 4,
                        (std::num::FpCategory::Zero, true) => 5,
                        (std::num::FpCategory::Zero, false) => 6,
                        (std::num::FpCategory::Subnormal, false) => 7,
                        (std::num::FpCategory::Normal, false) => 8,
                        _ => 9,
                    }
                };
                self.yes(mask >> class & 1 != 0 || x.is_nan() && mask & 3 != 0)
            }
            Op::LaneBit => {
                let (lo, hi) = (args[0], args.get(1).copied().unwrap_or(args[0]));
                match (self.constant(lo), self.constant(hi)) {
                    (Some(0), Some(0)) => return Some(self.yes(false)),
                    (Some(u32::MAX), Some(u32::MAX)) => return Some(self.yes(true)),
                    _ => {}
                }
                if let (Op::MaskWord(0), Op::MaskWord(k)) = (self.op(lo), self.op(hi))
                    && self.args(lo)[0] == self.args(hi)[0]
                    && usize::from(k) + 1 == args.len()
                {
                    return Some(self.args(lo)[0]);
                }
                if self.op(lo) == Op::Select && self.op(hi) == Op::Select && self.args(lo)[0] == self.args(hi)[0] {
                    let (a, b) = (Args::from_slice(self.args(lo)), Args::from_slice(self.args(hi)));
                    let pair = |x: V, y: V| if args.len() == 2 { Args::from_slice(&[x, y]) } else { Args::from_slice(&[x]) };
                    let on = self.pure(Op::LaneBit, Ty::Bool, &pair(a[1], b[1]));
                    let off = self.pure(Op::LaneBit, Ty::Bool, &pair(a[2], b[2]));
                    return Some(self.pure(Op::Select, Ty::Bool, &[a[0], on, off]));
                }
                return None;
            }
            Op::ScalarNonzero => {
                if args.iter().all(|&a| self.constant(a).is_some()) {
                    let any = args.iter().any(|&a| self.constant(a) != Some(0));
                    return Some(self.yes(any));
                }
                if args.len() == 1 {
                    let zero = self.word(0);
                    return Some(self.pure(Op::UCmp(Cmp::Ne), Ty::Bool, &[args[0], zero]));
                }
                return None;
            }
            Op::Carry => match k(self, 1) {
                Some(0) => self.yes(false),
                Some(y) => self.yes(k(self, 0)?.checked_add(y).is_none()),
                None => return None,
            },
            Op::Borrow => match (k(self, 0), k(self, 1)) {
                (_, Some(0)) => self.yes(false),
                (Some(x), Some(y)) => self.yes(x < y),
                _ => return None,
            },
            _ => return None,
        })
    }

    fn compared(&mut self, op: Op, args: &[V]) -> Option<V> {
        let (Op::UCmp(c) | Op::SCmp(c)) = op else { return None };
        let signed = matches!(op, Op::SCmp(_));
        let (a, b) = (args[0], args[1]);
        if self.is(b, 0) && !signed && c == Cmp::Gt {
            return Some(self.pure(Op::UCmp(Cmp::Ne), Ty::Bool, args));
        }
        for (choice, other, c) in [(a, b, c), (b, a, c.swapped())] {
            if self.op(choice) != Op::Select {
                continue;
            }
            let of = Args::from_slice(self.args(choice));
            let how = if signed { Op::SCmp(c) } else { Op::UCmp(c) };
            for k in [1, 2] {
                if self.constant(of[k]).is_none() {
                    continue;
                }
                let one = self.pure(how, Ty::Bool, &[of[k], other]);
                if self.constant(one).is_none() {
                    continue;
                }
                let rest = self.pure(how, Ty::Bool, &[of[3 - k], other]);
                let (yes, no) = if k == 1 { (one, rest) } else { (rest, one) };
                return Some(self.pure(Op::Select, Ty::Bool, &[of[0], yes, no]));
            }
        }
        None
    }

    fn opposite(&self, a: V, b: V) -> bool {
        if self.op(a) == Op::BNot && self.args(a)[0] == b || self.op(b) == Op::BNot && self.args(b)[0] == a {
            return true;
        }
        if self.args(a) != self.args(b) {
            return false;
        }
        match (self.op(a), self.op(b)) {
            (Op::UCmp(x), Op::UCmp(y)) | (Op::SCmp(x), Op::SCmp(y)) => x == y.inverse(),
            (Op::FCmp(x, p), Op::FCmp(y, q)) => x == y.inverse() && p != q,
            _ => false,
        }
    }

    pub fn most(&self, v: V, depth: u32) -> u32 {
        if let Some(bits) = self.constant(v) {
            return bits;
        }
        if depth == 0 {
            return u32::MAX;
        }
        let of = self.args(v);
        let next = |k: usize| self.most(of[k], depth - 1);
        match self.op(v) {
            Op::And => next(0).min(next(1)),
            Op::Or | Op::Xor => {
                let either = next(0) | next(1);
                if either == 0 { 0 } else { u32::MAX >> either.leading_zeros() }
            }
            Op::Shr => match self.constant(of[1]) {
                Some(n) => next(0) >> (n & 31),
                None => next(0),
            },
            Op::Shl => match self.constant(of[1]) {
                Some(n) => next(0).checked_mul(1u32.checked_shl(n).unwrap_or(0)).unwrap_or(u32::MAX),
                None => u32::MAX,
            },
            Op::UBits => match self.constant(of[2]) {
                Some(n) if n < 32 => (1u32 << n) - 1,
                _ => u32::MAX,
            },
            Op::UMin => next(0).min(next(1)),
            Op::UMax => next(0).max(next(1)),
            Op::IAdd => next(0).checked_add(next(1)).unwrap_or(u32::MAX),
            Op::IMul => next(0).checked_mul(next(1)).unwrap_or(u32::MAX),
            Op::Select => self.most(of[1], depth - 1).max(self.most(of[2], depth - 1)),
            Op::OneOf => of[1..].iter().map(|&a| self.most(a, depth - 1)).max().unwrap_or(u32::MAX),
            Op::ConvertHalves(_) if of.len() == 1 => 0xffff,
            Op::BitCount | Op::HalfBits => {
                if self.op(v) == Op::BitCount { 32 } else { 0xffff }
            }
            Op::Prefix => 63,
            Op::Reduce(Reduce::Add) if self.op(of[0]) == Op::Select && self.args(of[0])[1..].iter().all(|&a| self.constant(a).is_some_and(|k| k < 2)) => 64,
            Op::Input(Input::LaneInWave) => 63,
            Op::Input(Input::Thread) => 31,
            Op::Input(Input::WaveInGroup) => 31,
            Op::Input(Input::MeshWave) => 15,
            Op::Input(Input::MeshGroup) => (1 << 22) - 1,
            Op::Input(Input::GroupId(_)) => (1 << 20) - 1,
            Op::Input(Input::LocalId(_) | Input::Index) => 1023,
            _ => u32::MAX,
        }
    }

    pub fn least(&self, v: V, depth: u32) -> u32 {
        if let Some(bits) = self.constant(v) {
            return bits;
        }
        if depth == 0 {
            return 0;
        }
        let of = self.args(v);
        let next = |k: usize| self.least(of[k], depth - 1);
        match self.op(v) {
            Op::UMin => next(0).min(next(1)),
            Op::UMax | Op::Or => next(0).max(next(1)),
            Op::Select => next(1).min(next(2)),
            Op::IAdd if self.most(of[0], depth - 1).checked_add(self.most(of[1], depth - 1)).is_some() => next(0) + next(1),
            Op::Shr => self.constant(of[1]).map_or(0, |n| next(0) >> (n & 31)),
            _ => 0,
        }
    }

    fn clear(&self, v: V) -> u32 {
        let most = self.most(v, 6);
        let high = if most == 0 { u32::MAX } else { !(u32::MAX >> most.leading_zeros()) };
        self.zeros(v, 6) | high
    }

    fn wide(&self, v: V) -> Option<u64> {
        let of = self.args(v);
        match self.op(v) {
            Op::Join64 => Some(u64::from(self.constant(of[0])?) | u64::from(self.constant(of[1])?) << 32),
            Op::Shl64 => Some(self.wide(of[0])? << (self.constant(of[1])? & 63)),
            Op::Shr64 => Some(self.wide(of[0])? >> (self.constant(of[1])? & 63)),
            Op::Sar64 => Some((self.wide(of[0])? as i64 >> (self.constant(of[1])? & 63)) as u64),
            Op::Add64 => Some(self.wide(of[0])?.wrapping_add(u64::from(self.constant(of[1])?))),
            _ => None,
        }
    }

    pub fn zeros(&self, v: V, depth: u32) -> u32 {
        if let Some(bits) = self.constant(v) {
            return !bits;
        }
        if depth == 0 || self.ty(v) != Ty::U32 {
            return 0;
        }
        let of = self.args(v);
        let next = |k: usize| self.zeros(of[k], depth - 1);
        let by = |k: usize| self.constant(of[k]).filter(|&n| n < 32);
        match self.op(v) {
            Op::And => next(0) | next(1),
            Op::Or | Op::Xor => next(0) & next(1),
            Op::Shl => by(1).map_or(0, |n| next(0) << n | ((1u32 << n) - 1)),
            Op::Shr => by(1).map_or(0, |n| next(0) >> n | !(u32::MAX >> n)),
            Op::UBits => match (by(1), by(2)) {
                (Some(at), Some(n)) => next(0) >> at | !(u32::MAX >> at) | !((1u32 << n) - 1),
                (_, Some(n)) => !((1u32 << n) - 1),
                _ => 0,
            },
            Op::Insert(at, n) => {
                let field = if n >= 32 { u32::MAX } else { ((1u32 << n) - 1) << at };
                next(0) & !field | next(1) << at & field
            }
            Op::IAdd => {
                let low = next(0).trailing_ones().min(next(1).trailing_ones());
                if low >= 32 { u32::MAX } else { (1u32 << low) - 1 }
            }
            Op::IMul => {
                let low = next(0).trailing_ones() + next(1).trailing_ones();
                if low >= 32 { u32::MAX } else { (1u32 << low) - 1 }
            }
            Op::Select => next(1) & next(2),
            Op::HalfBits => 0xffff_0000,
            Op::OneOf => (1..of.len()).fold(u32::MAX, |held, k| held & next(k)),
            _ => match self.most(v, 1) {
                0 => u32::MAX,
                most => !(u32::MAX >> most.leading_zeros()),
            },
        }
    }

    fn low_half(&mut self, v: V, depth: u32) -> Option<V> {
        match self.op(v) {
            Op::HalfOf(k) => {
                let word = self.args(v)[0];
                if k == 0 {
                    return Some(word);
                }
                let n = self.word(16);
                Some(self.u(Op::Shr, &[word, n]))
            }
            Op::Select if depth != 0 => {
                let of = Args::from_slice(self.args(v));
                let a = self.low_half(of[1], depth - 1)?;
                let b = self.low_half(of[2], depth - 1)?;
                Some(self.u(Op::Select, &[of[0], a, b]))
            }
            Op::Const(bits) => {
                let bits = crate::gfx10::exec::num::f32_to_f16(f(bits), false);
                Some(self.word(bits.into()))
            }
            _ => None,
        }
    }

    fn joined_halves(&mut self, low: V, high: V) -> Option<V> {
        let words = [low, high].map(|v| self.low_half_of_a_word(v, 3));
        let known = [low, high].map(|v| self.constant(v).is_some());
        if words == [false; 2] && known != [true; 2] {
            return None;
        }
        if self.op(low) == Op::HalfOf(0) && self.op(high) == Op::HalfOf(0) {
            let [a, b] = [low, high].map(|h| self.args(h)[0]);
            if let op @ Op::ConvertHalves(_) = self.op(a)
                && self.op(b) == op
            {
                return Some(self.u(op, &[self.args(a)[0], self.args(b)[0]]));
            }
        }
        if let (Op::HalfOf(k), Op::HalfOf(1)) = (self.op(low), self.op(high)) {
            let (first, second) = (self.args(low)[0], self.args(high)[0]);
            if k == 0 && first == second {
                return Some(first);
            }
        }
        if self.op(high) == Op::HalfOf(1) {
            let word = self.args(high)[0];
            let low = self.low_half(low, 3).unwrap_or_else(|| self.u(Op::HalfBits, &[low]));
            return Some(self.u(Op::Insert(0, 16), &[word, low]));
        }
        let low = self.low_half(low, 3).unwrap_or_else(|| self.u(Op::HalfBits, &[low]));
        let high = self.low_half(high, 3).unwrap_or_else(|| self.u(Op::HalfBits, &[high]));
        Some(self.u(Op::Insert(16, 16), &[low, high]))
    }

    fn low_half_of_a_word(&self, v: V, depth: u32) -> bool {
        match self.op(v) {
            Op::HalfOf(_) => true,
            Op::Select if depth != 0 => {
                let of = &self.args(v)[1..];
                of.iter().all(|&a| self.constant(a).is_some() || self.low_half_of_a_word(a, depth - 1))
                    && of.iter().any(|&a| self.constant(a).is_none())
            }
            _ => false,
        }
    }

    fn fits(&self, v: V, bits: u32) -> bool {
        if self.most(v, 6) < 1 << (bits - 1) {
            return true;
        }
        let known = |k: usize| self.args(v).get(k).and_then(|&a| self.constant(a));
        match self.op(v) {
            Op::SBits => known(2).is_some_and(|n| n <= bits),
            Op::Sar => known(1).is_some_and(|n| 32 - (n & 31) <= bits),
            _ => false,
        }
    }

    fn shorter(&self, v: V, n: u32) -> bool {
        let (of, c) = match self.op(v) {
            Op::IAdd => match self.constant(self.args(v)[1]) {
                Some(c) => (self.args(v)[0], c),
                None => return false,
            },
            _ => (v, 0),
        };
        self.op(of) == Op::Shl
            && self.constant(self.args(of)[1]).is_some_and(|m| (n..32).contains(&m))
            && c & ((1 << n) - 1) == 0
            && self.most(of, 12) != u32::MAX
            && self.most(of, 12).checked_add(c).is_some()
    }

    fn index_of(&self, lane: V, base: V) -> bool {
        self.op(lane) == Op::Input(Input::LaneInWave)
            && self.op(base) == Op::Shl
            && self.op(self.args(base)[0]) == Op::Input(Input::MeshWave)
            && matches!(self.constant(self.args(base)[1]), Some(5 | 6))
    }

    fn swapped(&self, op: Op, args: &[V]) -> Option<V> {
        for (a, b) in [(args[0], args[1]), (args[1], args[0])] {
            if self.op(b) == op {
                let of = self.args(b);
                if of[0] == a {
                    return Some(of[1]);
                }
                if of[1] == a {
                    return Some(of[0]);
                }
            }
        }
        None
    }

    fn fold_word(&mut self, op: Op, args: &[V]) -> Option<V> {
        let k = |s: &Self, i: usize| args.get(i).and_then(|&a| s.constant(a));
        if op == Op::OneOf {
            return k(self, 0).and_then(|at| args.get(1 + at as usize).copied());
        }
        let (x, y) = (k(self, 0), k(self, 1));
        if let (Some(x), Some(y)) = (x, y) {
            let folded = match op {
                Op::IAdd => Some(x.wrapping_add(y)),
                Op::ISub => Some(x.wrapping_sub(y)),
                Op::IMul => Some(x.wrapping_mul(y)),
                Op::UMulHigh => Some((u64::from(x) * u64::from(y) >> 32) as u32),
                Op::SMulHigh => Some((i64::from(x as i32) * i64::from(y as i32) >> 32) as u32),
                Op::Shl => Some(x << (y & 31)),
                Op::Shr => Some(x >> (y & 31)),
                Op::Sar => Some((x as i32 >> (y & 31)) as u32),
                Op::And => Some(x & y),
                Op::Or => Some(x | y),
                Op::Xor => Some(x ^ y),
                Op::UMin => Some(x.min(y)),
                Op::UMax => Some(x.max(y)),
                Op::SMin => Some((x as i32).min(y as i32) as u32),
                Op::SMax => Some((x as i32).max(y as i32) as u32),
                _ => None,
            };
            if let Some(bits) = folded {
                return Some(self.word(bits));
            }
        }
        if let Some(x) = x
            && !matches!(op, Op::MaskWord(_))
        {
            let folded = match op {
                Op::Not => Some(!x),
                Op::BitCount => Some(x.count_ones()),
                Op::Reverse => Some(x.reverse_bits()),
                Op::LowBit => Some(if x == 0 { u32::MAX } else { x.trailing_zeros() }),
                Op::HighBit => Some(if x == 0 { u32::MAX } else { 31 - x.leading_zeros() }),
                Op::Bits => Some(x),
                Op::ConvertHalves(cut) => {
                    let low = crate::gfx10::exec::num::f32_to_f16(f(x), cut);
                    let high = if args.len() == 2 { crate::gfx10::exec::num::f32_to_f16(f(y?), cut) } else { 0 };
                    Some(u32::from(low) | u32::from(high) << 16)
                }
                Op::FToU => Some(f(x).trunc() as u32),
                Op::FToS => Some(f(x).trunc() as i32 as u32),
                _ => None,
            };
            if let Some(bits) = folded {
                return Some(self.word(bits));
            }
        }
        let a = args.first().copied()?;
        if matches!(op, Op::FToU | Op::FToS) {
            return self.whole_word(a, op == Op::FToS);
        }
        if op == Op::PushAt {
            return x.map(|word| self.u(Op::Push(word as u8), &[]));
        }
        if op == Op::Xor
            && let Some(v) = self.swapped(op, args)
        {
            return Some(v);
        }
        Some(match (op, y) {
            (Op::IAdd | Op::ISub | Op::Or | Op::Xor | Op::Shl | Op::Shr | Op::Sar | Op::UMax, Some(0)) => a,
            (Op::And | Op::IMul | Op::UMin, Some(0)) => self.word(0),
            (Op::And | Op::UMin, Some(u32::MAX)) => a,
            (Op::Or | Op::UMax, Some(u32::MAX)) => self.word(u32::MAX),
            (Op::Xor, Some(u32::MAX)) => self.u(Op::Not, &[a]),
            (Op::IMul, Some(1)) => a,
            (Op::ISub, Some(c)) => {
                let c = self.word(c.wrapping_neg());
                self.u(Op::IAdd, &[a, c])
            }
            (Op::IAdd, Some(c)) if self.op(a) == Op::IAdd && self.constant(self.args(a)[1]).is_some() => {
                let (inner, first) = (self.args(a)[0], self.constant(self.args(a)[1]).unwrap());
                let c = self.word(first.wrapping_add(c));
                self.u(Op::IAdd, &[inner, c])
            }
            (Op::Or, Some(c)) if self.op(a) == Op::And && self.constant(self.args(a)[1]).is_some_and(|kept| kept | c == u32::MAX) => {
                let inner = self.args(a)[0];
                self.u(Op::Or, &[inner, args[1]])
            }
            (Op::And, Some(c)) => {
                if c & c.wrapping_add(1) == 0 && self.most(a, 6) <= c {
                    return Some(a);
                }
                let zeros = self.clear(a);
                if zeros | c == u32::MAX {
                    return Some(a);
                }
                if zeros & c == c {
                    return Some(self.word(0));
                }
                match (self.op(a), self.args(a).get(1).and_then(|&b| self.constant(b))) {
                    (Op::And, Some(first)) => {
                        let inner = self.args(a)[0];
                        let c = self.word(first & c);
                        self.u(Op::And, &[inner, c])
                    }
                    (Op::Shr, Some(n)) if c & c.wrapping_add(1) == 0 && c.count_ones() + (n & 31) >= 32 => a,
                    (Op::Or, _) => {
                        let of = Args::from_slice(self.args(a));
                        let gone = [0, 1].map(|k| self.clear(of[k]) & c == c);
                        let kept = if gone[0] { of[1] } else if gone[1] { of[0] } else { return None };
                        self.u(Op::And, &[kept, args[1]])
                    }
                    _ => return None,
                }
            }
            (Op::Shl, Some(n)) if self.op(a) == Op::Shl && self.constant(self.args(a)[1]).is_some() => {
                let (inner, first) = (self.args(a)[0], self.constant(self.args(a)[1]).unwrap());
                if first + n > 31 {
                    return Some(self.word(0));
                }
                let n = self.word(first + n);
                self.u(Op::Shl, &[inner, n])
            }
            (Op::Shr, Some(n)) if self.op(a) == Op::Or && n < 32 => {
                let of = Args::from_slice(self.args(a));
                let gone = [0, 1].map(|k| self.clear(of[k]) | !(u32::MAX << n) == u32::MAX);
                let kept = if gone[0] { of[1] } else if gone[1] { of[0] } else { return None };
                self.u(Op::Shr, &[kept, args[1]])
            }
            (Op::Shr, Some(n)) if n < 32 && self.shorter(a, n) => {
                let (of, c) = match self.op(a) {
                    Op::IAdd => (self.args(a)[0], self.constant(self.args(a)[1]).unwrap_or(0)),
                    _ => (a, 0),
                };
                let (inner, m) = (self.args(of)[0], self.constant(self.args(of)[1])?);
                let by = self.word(m - n);
                let at = self.u(Op::Shl, &[inner, by]);
                let c = self.word(c >> n);
                self.u(Op::IAdd, &[at, c])
            }
            (Op::Shr, Some(n)) if self.op(a) == Op::Shl && self.is(self.args(a)[1], n) && n < 32 => {
                let inner = self.args(a)[0];
                let mask = self.word(u32::MAX >> n);
                self.u(Op::And, &[inner, mask])
            }
            (Op::Shl, Some(n)) if self.op(a) == Op::Shr && self.is(self.args(a)[1], n) && n < 32 => {
                let inner = self.args(a)[0];
                let mask = self.word(u32::MAX << n);
                self.u(Op::And, &[inner, mask])
            }
            (Op::Shr, Some(n)) if self.op(a) == Op::Shr && self.constant(self.args(a)[1]).is_some() => {
                let (inner, first) = (self.args(a)[0], self.constant(self.args(a)[1]).unwrap());
                if first + n > 31 {
                    return Some(self.word(0));
                }
                let n = self.word(first + n);
                self.u(Op::Shr, &[inner, n])
            }
            (Op::UMin, Some(c)) if self.most(a, 6) <= c => a,
            (Op::Not, _) if self.op(a) == Op::Not => self.args(a)[0],
            (Op::Bits, _) if self.op(a) == Op::Bits => self.args(a)[0],
            (Op::UBits | Op::SBits, Some(0)) if self.is(args[2], 32) => a,
            (Op::SBits, Some(at)) => {
                let n = k(self, 2)?;
                if n == 0 {
                    return Some(self.word(0));
                }
                if at + n > 32 {
                    return None;
                }
                if let Some(x) = x {
                    return Some(self.word(((x << (32 - at - n)) as i32 >> (32 - n)) as u32));
                }
                if at == 0 && self.fits(a, n) {
                    return Some(a);
                }
                return None;
            }
            (Op::UBits, Some(at)) => {
                let n = k(self, 2)?;
                if let Some(x) = x {
                    let mask = if n >= 32 { u32::MAX } else { (1 << n) - 1 };
                    return Some(self.word(x >> (at & 31) & mask));
                }
                if n < 32
                    && at < 32
                    && matches!(self.op(a), Op::Shl | Op::Shr)
                    && let Some(by) = self.constant(self.args(a)[1])
                {
                    let (inner, down) = (self.args(a)[0], self.op(a) == Op::Shr);
                    if down && at + by + n <= 32 || !down && by <= at {
                        let at = self.word(if down { at + by } else { at - by });
                        return Some(self.u(Op::UBits, &[inner, at, args[2]]));
                    }
                }
                if n < 32 && at < 32 {
                    let field = ((1u32 << n) - 1) << at;
                    let zeros = self.clear(a);
                    if zeros & field == field {
                        return Some(self.word(0));
                    }
                    if self.op(a) == Op::Or {
                        let of = Args::from_slice(self.args(a));
                        let gone = [0, 1].map(|k| self.clear(of[k]) & field == field);
                        if gone[0] || gone[1] {
                            return Some(self.u(Op::UBits, &[if gone[0] { of[1] } else { of[0] }, args[1], args[2]]));
                        }
                    }
                    let above = if at + n >= 32 { 0 } else { u32::MAX << (at + n) };
                    if at != 0 && zeros & above == above {
                        let at = self.word(at);
                        return Some(self.u(Op::Shr, &[a, at]));
                    }
                }
                if at == 0 && n < 32 {
                    let mask = self.word((1 << n) - 1);
                    return Some(self.u(Op::And, &[a, mask]));
                }
                if at + n >= 32 {
                    let at = self.word(at);
                    return Some(self.u(Op::Shr, &[a, at]));
                }
                return None;
            }
            (Op::HalfBits, _) if self.op(a) == Op::HalfOf(0) => {
                let inner = self.args(a)[0];
                let mask = self.word(0xffff);
                self.u(Op::And, &[inner, mask])
            }
            (Op::HalfBits, _) if self.op(a) == Op::HalfOf(1) => {
                let (inner, n) = (self.args(a)[0], self.word(16));
                self.u(Op::Shr, &[inner, n])
            }
            (Op::HalfBits, _) if x.is_some() => self.low_half(a, 0)?,
            (Op::HalfBits, _) if self.low_half_of_a_word(a, 3) => {
                let (word, mask) = (self.low_half(a, 3)?, self.word(0xffff));
                self.u(Op::And, &[word, mask])
            }
            (Op::Insert(0, _), _) if self.undefined(a) => args[1],
            (Op::PackHalves, _) => return self.joined_halves(a, args[1]),
            (Op::Insert(at, n), y) if x.is_some() && y.is_some() && n < 32 => {
                let field = ((1u32 << n) - 1) << at;
                self.word(x.unwrap() & !field | y.unwrap() << at & field)
            }
            (Op::Low64, _) if self.op(a) == Op::Join64 => self.args(a)[0],
            (Op::High64, _) if self.op(a) == Op::Join64 => self.args(a)[1],
            (Op::Low64 | Op::High64, _) if self.wide(a).is_some() => {
                let bits = self.wide(a).unwrap();
                self.word(if op == Op::Low64 { bits as u32 } else { (bits >> 32) as u32 })
            }
            (Op::Low64, _) if self.op(a) == Op::Shr64 && self.op(self.args(a)[0]) == Op::Join64 => {
                let (wide, n) = (self.args(a)[0], self.args(a)[1]);
                let n = self.constant(n).filter(|n| (32..64).contains(n))?;
                let high = self.args(wide)[1];
                let n = self.word(n - 32);
                self.u(Op::Shr, &[high, n])
            }
            (Op::High64, _) if self.op(a) == Op::Shr64 && self.op(self.args(a)[0]) == Op::Join64 => {
                let (wide, n) = (self.args(a)[0], self.args(a)[1]);
                let n = self.constant(n)?;
                if n >= 32 {
                    return Some(self.word(0));
                }
                let high = self.args(wide)[1];
                let n = self.word(n);
                self.u(Op::Shr, &[high, n])
            }
            (Op::IAdd, None) if self.index_of(a, args[1]) || self.index_of(args[1], a) => self.u(Op::Input(Input::Index), &[]),
            (Op::First, _) if self.uniform(a) => a,
            _ => {
                if op == Op::And && a == args[1] || op == Op::Or && a == args[1] {
                    return Some(a);
                }
                if op == Op::Xor && a == args[1] || op == Op::ISub && a == args[1] {
                    return Some(self.word(0));
                }
                return None;
            }
        })
    }

    fn fold_float(&mut self, op: Op, ty: Ty, args: &[V]) -> Option<V> {
        let k = |s: &Self, i: usize| args.get(i).and_then(|&a| s.constant(a)).map(f);
        let a = args.first().copied()?;
        let make = |s: &mut Self, x: f32| if ty == Ty::Half { s.half(x) } else { s.float(x) };
        let (x, y) = (k(self, 0), k(self, 1));
        let known = match (op, x, y, k(self, 2)) {
            (Op::Bits, Some(_), ..) => return Some(self.float_bits(self.constant(a).unwrap())),
            (Op::FAdd, Some(x), Some(y), _) => x + y,
            (Op::FMul, Some(x), Some(y), _) => x * y,
            (Op::Fma, Some(x), Some(y), Some(z)) => x.mul_add(y, z),
            (Op::FMulLegacy, Some(x), Some(y), _) => if x == 0.0 || y == 0.0 { 0.0 } else { x * y },
            (Op::FMulLegacy, Some(0.0), ..) | (Op::FMulLegacy, _, Some(0.0), _) => 0.0,
            (Op::FMin, Some(x), Some(y), _) => crate::gfx10::exec::num::min32(x, y),
            (Op::FMax, Some(x), Some(y), _) => crate::gfx10::exec::num::max32(x, y),
            (Op::FNeg, Some(x), ..) => -x,
            (Op::FAbs, Some(x), ..) => x.abs(),
            (Op::FSat, Some(x), ..) => crate::gfx10::exec::num::clamp01(f64::from(x)) as f32,
            (Op::Rcp, Some(x), ..) => 1.0 / x,
            (Op::Floor, Some(x), ..) => x.floor(),
            (Op::Ceil, Some(x), ..) => x.ceil(),
            (Op::Trunc, Some(x), ..) => x.trunc(),
            (Op::UToF, Some(_), ..) => self.constant(a).unwrap() as f32,
            (Op::SToF, Some(_), ..) => self.constant(a).unwrap() as i32 as f32,
            (Op::ToHalf | Op::FromHalf, Some(x), ..) => x,
            (Op::CutHalf, Some(x), ..) => if x.is_finite() { x.clamp(-HALF_MOST, HALF_MOST) } else { x },
            (Op::HalfOf(k), Some(_), ..) => {
                let bits = (self.constant(a).unwrap() >> (16 * u32::from(k))) as u16;
                let value = half_value(bits);
                if value.is_nan() {
                    return None;
                }
                value
            }
            _ => {
                return Some(match (op, self.op(a)) {
                    (Op::FNeg, Op::FNeg) => self.args(a)[0],
                    (Op::FAbs, Op::FNeg | Op::FAbs) => {
                        let inner = self.args(a)[0];
                        self.pure(Op::FAbs, ty, &[inner])
                    }
                    (Op::FSat, Op::FSat) => a,
                    (Op::Bits, Op::Bits) => self.args(a)[0],
                    (Op::FromHalf, Op::ToHalf) | (Op::ToHalf, Op::FromHalf) => self.args(a)[0],
                    (Op::CutHalf, Op::FromHalf)
                        if matches!(self.op(self.args(a)[0]), Op::CutHalf | Op::HalfOf(_) | Op::InterpHalf { .. }) =>
                    {
                        self.args(a)[0]
                    }
                    (Op::HalfOf(0), Op::HalfBits) => self.args(a)[0],
                    (Op::HalfOf(k), Op::PackHalves) => self.args(a)[usize::from(k)],
                    (Op::HalfOf(1), Op::HalfBits) => self.half(0.0),
                    (Op::HalfOf(k), Op::Insert(at @ (0 | 16), 16)) => {
                        let of = Args::from_slice(self.args(a));
                        if u32::from(at) == 16 * u32::from(k) {
                            self.pure(Op::HalfOf(0), ty, &[of[1]])
                        } else {
                            self.pure(Op::HalfOf(k), ty, &[of[0]])
                        }
                    }
                    (Op::HalfOf(k), Op::Or) => {
                        let of = Args::from_slice(self.args(a));
                        let half = 0xffffu32 << (16 * u32::from(k));
                        let gone = [0, 1].map(|j| self.clear(of[j]) & half == half);
                        let kept = if gone[0] { of[1] } else if gone[1] { of[0] } else { return None };
                        self.pure(op, ty, &[kept])
                    }
                    (Op::HalfOf(k), Op::Bits) if self.ty(self.args(a)[0]) == Ty::U32 => {
                        let inner = self.args(a)[0];
                        self.pure(Op::HalfOf(k), ty, &[inner])
                    }
                    (Op::HalfOf(0), Op::And) if self.constant(self.args(a)[1]).is_some_and(|m| m & 0xffff == 0xffff) => {
                        let inner = self.args(a)[0];
                        self.pure(op, ty, &[inner])
                    }
                    (Op::HalfOf(0), Op::Shr) if self.is(self.args(a)[1], 16) => {
                        let inner = self.args(a)[0];
                        self.pure(Op::HalfOf(1), ty, &[inner])
                    }
                    (Op::HalfOf(1), Op::Shl) if self.is(self.args(a)[1], 16) => {
                        let inner = self.args(a)[0];
                        self.pure(Op::HalfOf(0), ty, &[inner])
                    }
                    (Op::FmaLegacy, _) if x == Some(0.0) || y == Some(0.0) => args[2],
                    (Op::FMul, _) if ty == Ty::F32 && self.masked_product(a, args[1]).is_some() => {
                        self.masked_product(a, args[1])?
                    }
                    (Op::FMul, _) if ty == Ty::F32 && self.field_product(a, args[1]).is_some() => {
                        let by = self.field_product(a, args[1])?;
                        self.pure(op, ty, &by)
                    }
                    (Op::Fma, _) if ty == Ty::F32 && self.field_product(a, args[1]).is_some() => {
                        let [x, k] = self.field_product(a, args[1])?;
                        self.pure(op, ty, &[x, k, args[2]])
                    }
                    (Op::FMul, _) if y == Some(1.0) => a,
                    (Op::FMul, _) if y == Some(-1.0) => self.pure(Op::FNeg, ty, &[a]),
                    (Op::Fma, _) if y == Some(1.0) => self.pure(Op::FAdd, ty, &[a, args[2]]),
                    (Op::Fma, _)
                        if self.is(args[2], 0x8000_0000)
                            || self.is(args[2], 0) && self.span(a, 4).mul(self.span(args[1], 4)).lo > 0.0 =>
                    {
                        self.pure(Op::FMul, ty, &[a, args[1]])
                    }
                    (Op::FAdd, _) if self.is(args[1], 0x8000_0000) || self.is(args[1], 0) && self.span(a, 4).lo > 0.0 => a,
                    _ => return None,
                });
            }
        };
        Some(make(self, known))
    }
}

pub(super) fn half_value(bits: u16) -> f32 {
    let sign = if bits >> 15 != 0 { -1.0f32 } else { 1.0 };
    let (exp, frac) = (u32::from(bits >> 10 & 0x1f), u32::from(bits & 0x3ff));
    sign * match exp {
        0 => frac as f32 * (-24f32).exp2(),
        31 if frac == 0 => f32::INFINITY,
        31 => f32::NAN,
        _ => f32::from_bits((exp + 112) << 23 | frac << 13),
    }
}
