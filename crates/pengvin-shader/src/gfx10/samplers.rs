use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use super::exec::Program;
use super::effects::{self, Sgprs, Vgprs};
use super::{Fields, ImageOp, Instruction, NULL, Operand, blocks};

/// The sampler fields that decide how a point sampler rounds its coordinates, from a GFX10 S#.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SamplerBits {
    /// Word 0 bit 27, TRUNC_COORD: point sampling truncates the coordinate instead of rounding it.
    pub trunc_coord: bool,
    /// Word 2 bits 20-21, XY_MAG_FILTER: 0 point, 1 bilinear, 2 and 3 anisotropic.
    pub mag: u8,
    /// Word 2 bits 22-23, XY_MIN_FILTER.
    pub min: u8,
    /// Word 2 bits 26-27, MIP_FILTER: 0 none, 1 point, 2 linear.
    pub mip: u8,
}

impl SamplerBits {
    pub fn of(s: [u32; 4]) -> Self {
        Self {
            trunc_coord: s[0] >> 27 & 1 != 0,
            mag: (s[2] >> 20 & 3) as u8,
            min: (s[2] >> 22 & 3) as u8,
            mip: (s[2] >> 26 & 3) as u8,
        }
    }

    pub fn point(&self) -> bool {
        self.mag == 0 && self.min == 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Cause {
    Vector,
    Paths,
    ProgramCounter,
    NotFollowed(&'static str),
    TooDeep,
    Unsettled,
    Unreached,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Why {
    pub cause: Cause,
    pub address: bool,
}

impl From<Cause> for Why {
    fn from(cause: Cause) -> Self {
        Self { cause, address: false }
    }
}

impl fmt::Display for Why {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.address {
            f.write_str("loaded at an address ")?;
        }
        match self.cause {
            Cause::Vector => f.write_str("written by a vector instruction"),
            Cause::Paths => f.write_str("set differently on two paths"),
            Cause::ProgramCounter => f.write_str("relative to the program counter"),
            Cause::NotFollowed(name) => write!(f, "computed by {name}, not followed"),
            Cause::TooDeep => f.write_str("too deep to follow"),
            Cause::Unsettled => f.write_str("in control flow that did not settle"),
            Cause::Unreached => f.write_str("in code no branch reaches"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Op {
    Add,
    Carry,
    AddC,
    CarryC,
    Sub,
    Borrow,
    SubB,
    BorrowB,
    Mul,
    MulHiU,
    Lsl,
    Lsr,
    Asr,
    And,
    Or,
    Xor,
    AndN2,
    OrN2,
    Nand,
    Nor,
    Xnor,
    Not,
    Bfm,
    BfeU,
    BfeI,
    LshlAdd(u8),
    MinU,
    MinI,
    MaxU,
    MaxI,
    NonZero,
    Select,
    Sext8,
    Sext16,
    Brev,
    Bfm64Lo,
    Bfm64Hi,
    PackLl,
    PackLh,
    PackHh,
    Eq,
    Lg,
    GtI,
    GeI,
    LtI,
    LeI,
    GtU,
    GeU,
    LtU,
    LeU,
    BitCmp0,
    BitCmp1,
}

impl Op {
    pub(crate) fn apply(self, v: &[u32]) -> u32 {
        let a = v[0];
        let b = v.get(1).copied().unwrap_or(0);
        let c = v.get(2).copied().unwrap_or(0);
        let flag = |x: bool| u32::from(x);
        match self {
            Op::Add => a.wrapping_add(b),
            Op::Carry => flag(a.overflowing_add(b).1),
            Op::AddC => a.wrapping_add(b).wrapping_add(flag(c != 0)),
            Op::CarryC => flag((u64::from(a) + u64::from(b) + u64::from(c != 0)) >> 32 != 0),
            Op::Sub => a.wrapping_sub(b),
            Op::Borrow => flag(a < b),
            Op::SubB => a.wrapping_sub(b).wrapping_sub(flag(c != 0)),
            Op::BorrowB => flag(i64::from(a) - i64::from(b) - i64::from(c != 0) < 0),
            Op::Mul => a.wrapping_mul(b),
            Op::MulHiU => ((u64::from(a) * u64::from(b)) >> 32) as u32,
            Op::Lsl => a << (b & 31),
            Op::Lsr => a >> (b & 31),
            Op::Asr => ((a as i32) >> (b & 31)) as u32,
            Op::And => a & b,
            Op::Or => a | b,
            Op::Xor => a ^ b,
            Op::AndN2 => a & !b,
            Op::OrN2 => a | !b,
            Op::Nand => !(a & b),
            Op::Nor => !(a | b),
            Op::Xnor => !(a ^ b),
            Op::Not => !a,
            Op::Bfm => ((1u32 << (a & 31)) - 1) << (b & 31),
            Op::BfeU | Op::BfeI => {
                let (at, width) = (b & 31, b >> 16 & 0x7F);
                let mut r = if self == Op::BfeI { ((a as i32) >> at) as u32 } else { a >> at };
                if width == 0 {
                    r = 0;
                } else if width < 32 {
                    r &= (1 << width) - 1;
                    if self == Op::BfeI {
                        r = (((r << (32 - width)) as i32) >> (32 - width)) as u32;
                    }
                }
                r
            }
            Op::LshlAdd(n) => ((u64::from(a) << n) + u64::from(b)) as u32,
            Op::MinU => a.min(b),
            Op::MinI => (a as i32).min(b as i32) as u32,
            Op::MaxU => a.max(b),
            Op::MaxI => (a as i32).max(b as i32) as u32,
            Op::NonZero => flag(a != 0),
            Op::Select => {
                if a != 0 {
                    b
                } else {
                    c
                }
            }
            Op::Sext8 => a as i8 as i32 as u32,
            Op::Brev => a.reverse_bits(),
            Op::Bfm64Lo | Op::Bfm64Hi => {
                let mask = ((1u64 << (a & 63)) - 1) << (b & 63);
                if self == Op::Bfm64Lo { mask as u32 } else { (mask >> 32) as u32 }
            }
            Op::Sext16 => a as i16 as i32 as u32,
            Op::PackLl => a & 0xFFFF | b << 16,
            Op::PackLh => a & 0xFFFF | b & 0xFFFF_0000,
            Op::PackHh => a >> 16 | b & 0xFFFF_0000,
            Op::Eq => flag(a == b),
            Op::Lg => flag(a != b),
            Op::GtI => flag((a as i32) > (b as i32)),
            Op::GeI => flag((a as i32) >= (b as i32)),
            Op::LtI => flag((a as i32) < (b as i32)),
            Op::LeI => flag((a as i32) <= (b as i32)),
            Op::GtU => flag(a > b),
            Op::GeU => flag(a >= b),
            Op::LtU => flag(a < b),
            Op::LeU => flag(a <= b),
            Op::BitCmp0 => flag(a >> (b & 31) & 1 == 0),
            Op::BitCmp1 => flag(a >> (b & 31) & 1 == 1),
        }
    }
}

/// Where an unknown value originated, so distinct unknown writes are never equated in XOR
/// cancellation while one unknown value XORed with itself (or across an XOR swap) still cancels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Site {
    Inst(usize, u16),
    Join(usize, u16),
    StartScc,
    StartLane(usize),
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Const(u32),
    Start(u8),
    /// The dword at `(hi & 0xffff) << 32 | lo`, plus `soffset` and `imm`, dword aligned. With
    /// `buffer`, an `s_buffer_load`: the V#'s words 1 and 2 (stride and records), which bound it.
    Load { lo: Value, hi: Value, soffset: Value, imm: i32, buffer: Option<(Value, Value)> },
    Op(Op, Vec<Value>),
    Unknown(Why, Option<Site>),
}

#[derive(Debug)]
struct Node {
    kind: Kind,
    size: u32,
    depth: u8,
    why: Option<Why>,
    identifiable: bool,
}

#[derive(Clone, Debug)]
pub struct Value(Arc<Node>);

impl PartialEq for Value {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0) || self.0.kind == other.0.kind
    }
}

impl Eq for Value {}

const LONGEST: u32 = 512;
const DEEPEST: u8 = 8;

impl Value {
    fn of(kind: Kind, size: u32, depth: u8, why: Option<Why>, identifiable: bool) -> Self {
        Self(Arc::new(Node { kind, size, depth, why, identifiable }))
    }

    pub fn constant(v: u32) -> Self {
        Self::of(Kind::Const(v), 1, 0, None, true)
    }

    pub fn start(r: u8) -> Self {
        Self::of(Kind::Start(r), 1, 0, None, true)
    }

    pub fn unknown(why: impl Into<Why>) -> Self {
        let why = why.into();
        Self::of(Kind::Unknown(why, None), 1, 0, Some(why), false)
    }

    fn unknown_at(why: impl Into<Why>, site: Site) -> Self {
        let why = why.into();
        Self::of(Kind::Unknown(why, Some(site)), 1, 0, Some(why), true)
    }

    fn stamp(self, site: Site) -> Self {
        match self.why() {
            Some(why) if !self.0.identifiable => Self::unknown_at(why, site),
            _ => self,
        }
    }

    pub(super) fn kind(&self) -> &Kind {
        &self.0.kind
    }

    pub fn as_const(&self) -> Option<u32> {
        match self.0.kind {
            Kind::Const(v) => Some(v),
            _ => None,
        }
    }

    pub fn why(&self) -> Option<Why> {
        self.0.why
    }

    pub fn terms(&self) -> (Vec<u8>, u32, bool) {
        match &self.0.kind {
            Kind::Const(c) => (Vec::new(), *c, false),
            Kind::Start(r) => (vec![*r], 0, false),
            Kind::Op(Op::Add, args) => args.iter().fold((Vec::new(), 0, false), |(mut sgprs, k, other), a| {
                let (s, c, o) = a.terms();
                sgprs.extend(s);
                (sgprs, k.wrapping_add(c), other || o)
            }),
            _ => (Vec::new(), 0, true),
        }
    }

    pub fn depth(&self) -> u8 {
        self.0.depth
    }

    fn xor(a: Value, b: Value) -> Self {
        if let (Some(x), Some(y)) = (a.as_const(), b.as_const()) {
            return Self::constant(x ^ y);
        }
        if a.as_const() == Some(0) {
            return b;
        }
        if b.as_const() == Some(0) {
            return a;
        }
        if a.0.identifiable && a == b {
            return Self::constant(0);
        }
        if let Kind::Op(Op::Xor, args) = &a.0.kind {
            if b.0.identifiable && args[1] == b {
                return args[0].clone();
            }
            if b.0.identifiable && args[0] == b {
                return args[1].clone();
            }
        }
        if let Kind::Op(Op::Xor, args) = &b.0.kind {
            if a.0.identifiable && args[0] == a {
                return args[1].clone();
            }
            if a.0.identifiable && args[1] == a {
                return args[0].clone();
            }
        }
        if !a.0.identifiable || !b.0.identifiable {
            return Self::unknown(a.why().or_else(|| b.why()).expect("unidentifiable value must be unknown"));
        }
        let size = 1 + a.0.size + b.0.size;
        if size > LONGEST {
            return Self::unknown(Cause::TooDeep);
        }
        let depth = a.depth().max(b.depth());
        let why = a.why().or_else(|| b.why());
        Self::of(Kind::Op(Op::Xor, vec![a, b]), size, depth, why, true)
    }

    fn op(op: Op, args: Vec<Value>) -> Self {
        if op == Op::Xor {
            return Self::xor(args[0].clone(), args[1].clone());
        }
        if let Some(why) = args.iter().find_map(Value::why) {
            return Self::unknown(why);
        }
        if let Some(v) = args.iter().map(Value::as_const).collect::<Option<Vec<u32>>>() {
            return Self::constant(op.apply(&v));
        }
        let size = 1 + args.iter().map(|a| a.0.size).sum::<u32>();
        if size > LONGEST {
            return Self::unknown(Cause::TooDeep);
        }
        let depth = args.iter().map(Value::depth).max().unwrap_or(0);
        Self::of(Kind::Op(op, args), size, depth, None, true)
    }

    fn load(lo: Value, hi: Value, soffset: Value, imm: i32, buffer: Option<(Value, Value)>) -> Self {
        let parts = [Some(&lo), Some(&hi), Some(&soffset), buffer.as_ref().map(|b| &b.0), buffer.as_ref().map(|b| &b.1)];
        let parts: Vec<&Value> = parts.into_iter().flatten().collect();
        if let Some(why) = parts.iter().find_map(|p| p.why()) {
            return Self::unknown(Why { address: true, ..why });
        }
        let depth = 1 + parts.iter().map(|p| p.depth()).max().unwrap_or(0);
        let size = 1 + parts.iter().map(|p| p.0.size).sum::<u32>();
        if depth > DEEPEST || size > LONGEST {
            return Self::unknown(Cause::TooDeep);
        }
        Self::of(Kind::Load { lo, hi, soffset, imm, buffer }, size, depth, None, true)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Unresolved {
    NotGiven(u8),
    Null,
    Unreadable,
    Static(Why),
}

impl fmt::Display for Unresolved {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Unresolved::NotGiven(r) => write!(f, "starts from s{r}, which is not user data"),
            Unresolved::Null => f.write_str("loaded through a null address"),
            Unresolved::Unreadable => f.write_str("loaded from memory that cannot be read"),
            Unresolved::Static(why) => write!(f, "{why}"),
        }
    }
}

pub fn resolve<const N: usize>(words: &[Value; N], start: impl Fn(u8) -> Option<u32>, mut read: impl FnMut(u64) -> Option<u32>) -> Result<[u32; N], Unresolved> {
    let mut known: HashMap<*const Node, Result<u32, Unresolved>> = HashMap::new();
    let mut out = [0u32; N];
    for (k, w) in words.iter().enumerate() {
        out[k] = eval(w, &start, &mut read, &mut known)?;
    }
    Ok(out)
}

fn eval(
    v: &Value,
    start: &impl Fn(u8) -> Option<u32>,
    read: &mut impl FnMut(u64) -> Option<u32>,
    known: &mut HashMap<*const Node, Result<u32, Unresolved>>,
) -> Result<u32, Unresolved> {
    let key = Arc::as_ptr(&v.0);
    if let Some(r) = known.get(&key) {
        return *r;
    }
    let r = match &v.0.kind {
        Kind::Const(c) => Ok(*c),
        Kind::Start(r) => start(*r).ok_or(Unresolved::NotGiven(*r)),
        Kind::Unknown(why, _) => Err(Unresolved::Static(*why)),
        Kind::Op(op, args) => {
            let mut vals = Vec::with_capacity(args.len());
            for a in args {
                vals.push(eval(a, start, read, known)?);
            }
            Ok(op.apply(&vals))
        }
        Kind::Load { lo, hi, soffset, imm, buffer } => (|| {
            let base = u64::from(eval(hi, start, read, known)? & 0xFFFF) << 32 | u64::from(eval(lo, start, read, known)? & !3);
            let within = i64::from(eval(soffset, start, read, known)? & !3) + i64::from(*imm & !3);
            if let Some((w1, w2)) = buffer {
                let (stride, records) = (eval(w1, start, read, known)? >> 16 & 0x3FFF, eval(w2, start, read, known)?);
                let range = if stride == 0 { u64::from(records) } else { u64::from(records) * u64::from(stride) };
                if within < 0 || within as u64 >= range {
                    return Ok(0);
                }
            }
            if base == 0 {
                return Err(Unresolved::Null);
            }
            let at = (base as i64).wrapping_add(within) as u64;
            read(at).ok_or(Unresolved::Unreadable)
        })(),
    };
    known.insert(key, r);
    r
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SamplerSource {
    Literal([u32; 4]),
    Loaded([Value; 4]),
    Other(Why),
}

impl SamplerSource {
    pub fn depth(&self) -> u8 {
        match self {
            SamplerSource::Loaded(words) => words.iter().map(Value::depth).max().unwrap_or(0),
            _ => 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SamplerUse {
    pub at: usize,
    pub gather: bool,
    pub source: SamplerSource,
}

struct LaneMap {
    index: HashMap<(u8, u8), usize>,
    by_vgpr: HashMap<u8, Vec<usize>>,
    lane_mask: u32,
}

impl LaneMap {
    fn of(program: &Program) -> Self {
        let lane_mask = if program.wave64 { 63 } else { 31 };
        let mut map = Self { index: HashMap::new(), by_vgpr: HashMap::new(), lane_mask };
        let mut add = |reg: u8, lane: u8| {
            let next = map.index.len();
            if let std::collections::hash_map::Entry::Vacant(e) = map.index.entry((reg, lane)) {
                e.insert(next);
                map.by_vgpr.entry(reg).or_default().push(next);
            }
        };
        for (inst, fields) in program.insts.iter().zip(&program.fields) {
            if inst.name() == Some("v_writelane_b32")
                && let Fields::Valu(v) = fields
                && let Some(Operand::Vector { reg, .. }) = v.dst
                && let Some(sel) = v.src.get(1)
            {
                match *sel {
                    Operand::Const(c @ 128..=192) => add(reg, (u32::from(c - 128) & lane_mask) as u8),
                    Operand::Literal(val) => add(reg, (val & lane_mask) as u8),
                    Operand::Scalar { code: NULL, .. } => add(reg, 0),
                    _ => {
                        for lane in 0..=(lane_mask as u8) {
                            add(reg, lane);
                        }
                    }
                }
            }
        }
        map
    }

    fn len(&self) -> usize {
        self.index.len()
    }
}

#[derive(Clone, PartialEq, Eq)]
pub(super) struct State {
    s: Vec<Value>,
    scc: Value,
    lanes: Vec<Value>,
}

fn followed(inst: &Instruction, fields: &Fields, lane_map: &LaneMap, wave64: bool) -> bool {
    let name = inst.name().unwrap_or("");
    let lanes = || {
        let written = effects::vgprs(fields, name).write;
        written == Vgprs::ALL || written.regs().any(|reg| lane_map.by_vgpr.contains_key(&reg))
    };
    matches!(fields, Fields::Sop { .. } | Fields::Smem { .. })
        || matches!(name, "v_readlane_b32" | "v_writelane_b32")
        || effects::sgprs(fields, name, wave64).write != Sgprs::NONE
        || !lane_map.by_vgpr.is_empty() && lanes()
}

impl State {
    pub(super) fn get(&self, op: &Operand) -> Value {
        match *op {
            Operand::Scalar { code: NULL, .. } => Value::constant(0),
            Operand::Scalar { code, .. } => self.s.get(usize::from(code)).cloned().unwrap_or(Value::unknown(Cause::NotFollowed("register"))),
            Operand::Literal(v) => Value::constant(v),
            Operand::Const(253) => self.scc.clone(),
            Operand::Const(c) => match super::fields::inline(c, 32) {
                Some(v) => Value::constant(v as u32),
                None => Value::unknown(Cause::NotFollowed("special source")),
            },
            _ => Value::unknown(Cause::Vector),
        }
    }

    /// A 64-bit source as two dwords: a register pair, a literal (zero-extended) or an inline
    /// integer (sign-extended).
    fn get64(&self, op: &Operand) -> (Value, Value) {
        match *op {
            Operand::Scalar { code: NULL, .. } => (Value::constant(0), Value::constant(0)),
            Operand::Scalar { code, .. } => (self.get(op), self.get(&Operand::Scalar { code: code.saturating_add(1), dwords: 1 })),
            Operand::Literal(v) => (Value::constant(v), Value::constant(0)),
            Operand::Const(c @ (128..=208 | 240..=248)) => {
                let v = super::inline(c, 64).unwrap();
                (Value::constant(v as u32), Value::constant((v >> 32) as u32))
            }
            _ => (Value::unknown(Cause::NotFollowed("64-bit special source")), Value::unknown(Cause::NotFollowed("64-bit special source"))),
        }
    }

    fn step(&mut self, inst_idx: usize, inst: &Instruction, fields: &Fields, lane_map: &LaneMap, wave64: bool) {
        let name = inst.name().unwrap_or("");
        let mut set: Vec<(u8, Value)> = Vec::new();
        let mut scc: Option<Value> = None;
        let mut followed = false;
        match fields {
            Fields::Sop { dst, src, imm } => {
                followed = self.salu(name, dst.as_ref(), src, *imm, &mut set, &mut scc);
            }
            Fields::Smem { data: Some(Operand::Scalar { code: to, dwords }), base: Operand::Scalar { code: base, .. }, offset, soffset, .. }
                if name.starts_with("s_load_dword") || name.starts_with("s_buffer_load_dword") =>
            {
                followed = true;
                let soffset = self.get(soffset);
                let reg = |k: u8| self.get(&Operand::Scalar { code: base.saturating_add(k), dwords: 1 });
                let (lo, hi, buffer) = if name.starts_with("s_buffer") {
                    (reg(0), reg(1), Some((reg(1), reg(2))))
                } else {
                    (reg(0), reg(1), None)
                };
                for k in 0..*dwords {
                    let imm = offset.wrapping_add(4 * i32::from(k));
                    set.push((to + k, Value::load(lo.clone(), hi.clone(), soffset.clone(), imm, buffer.clone())));
                }
            }
            Fields::Valu(v) if name == "v_readlane_b32" => {
                if let (Some(Operand::Scalar { code: to, .. }), Some(src0), Some(src1)) = (v.dst, v.src.first(), v.src.get(1))
                    && let Some(sel) = self.get(src1).as_const()
                {
                    let lane = (sel & lane_map.lane_mask) as u8;
                    let val = match *src0 {
                        Operand::Vector { reg, .. } => lane_map
                            .index
                            .get(&(reg, lane))
                            .map(|&slot| self.lanes[slot].clone())
                            .unwrap_or_else(|| Value::unknown_at(Cause::Vector, Site::Inst(inst_idx, u16::from(to)))),
                        _ => self.get(src0),
                    };
                    set.push((to, val));
                    followed = true;
                }
            }
            Fields::Valu(v) if name == "v_writelane_b32" => {
                if let (Some(Operand::Vector { reg, .. }), Some(src0), Some(src1)) = (v.dst, v.src.first(), v.src.get(1)) {
                    if let Some(sel) = self.get(src1).as_const() {
                        let lane = (sel & lane_map.lane_mask) as u8;
                        if let Some(&slot) = lane_map.index.get(&(reg, lane)) {
                            self.lanes[slot] = self.get(src0).stamp(Site::Inst(inst_idx, 129 + slot as u16));
                        }
                    } else if let Some(slots) = lane_map.by_vgpr.get(&reg) {
                        for &slot in slots {
                            self.lanes[slot] = Value::unknown_at(Cause::Vector, Site::Inst(inst_idx, 129 + slot as u16));
                        }
                    }
                    followed = true;
                }
            }
            _ => {}
        }
        if !lane_map.by_vgpr.is_empty() && name != "v_writelane_b32" {
            let written = effects::vgprs(fields, name).write;
            if written == Vgprs::ALL {
                for (slot, v) in self.lanes.iter_mut().enumerate() {
                    *v = Value::unknown_at(Cause::Vector, Site::Inst(inst_idx, 129 + slot as u16));
                }
            } else {
                for r in written.regs() {
                    if let Some(slots) = lane_map.by_vgpr.get(&r) {
                        for &slot in slots {
                            self.lanes[slot] = Value::unknown_at(Cause::Vector, Site::Inst(inst_idx, 129 + slot as u16));
                        }
                    }
                }
            }
        }
        let why = match fields {
            Fields::Valu(_) | Fields::Vintrp { .. } => Cause::Vector,
            _ if matches!(name, "s_getpc_b64" | "s_call_b64") => Cause::ProgramCounter,
            _ => Cause::NotFollowed(name),
        };
        let written = effects::sgprs(fields, name, wave64).write;
        for (r, v) in self.s.iter_mut().enumerate() {
            if written.has(r) {
                *v = Value::unknown_at(why, Site::Inst(inst_idx, r as u16));
            }
        }
        for (r, v) in set {
            if let Some(slot) = self.s.get_mut(usize::from(r)) {
                *slot = v.stamp(Site::Inst(inst_idx, u16::from(r)));
            }
        }
        match scc {
            Some(v) => self.scc = v.stamp(Site::Inst(inst_idx, 128)),
            None if matches!(fields, Fields::Sop { .. }) && !followed => self.scc = Value::unknown_at(Cause::NotFollowed(name), Site::Inst(inst_idx, 128)),
            None => {}
        }
    }

    fn salu(&self, name: &'static str, dst: Option<&Operand>, src: &[Operand], imm: Option<u16>, set: &mut Vec<(u8, Value)>, scc: &mut Option<Value>) -> bool {
        let to = match dst {
            Some(Operand::Scalar { code, .. }) => Some(*code),
            _ => None,
        };
        let a = || src.first().map_or(Value::unknown(Cause::NotFollowed(name)), |s| self.get(s));
        let b = || src.get(1).map_or(Value::unknown(Cause::NotFollowed(name)), |s| self.get(s));
        let simm = || Value::constant(imm.map_or(0, |i| i as i16 as i32 as u32));
        let old = || to.map_or(Value::unknown(Cause::NotFollowed(name)), |t| self.get(&Operand::Scalar { code: t, dwords: 1 }));
        let two = |op: Op| Value::op(op, vec![a(), b()]);
        let compare = |op: Op, scc: &mut Option<Value>| *scc = Some(two(op));
        let result = |v: Value, flag: Option<Value>, set: &mut Vec<(u8, Value)>, scc: &mut Option<Value>| {
            if let Some(t) = to {
                set.push((t, v));
            }
            if let Some(f) = flag {
                *scc = Some(f);
            }
        };
        let nonzero = |v: &Value| Value::op(Op::NonZero, vec![v.clone()]);
        let wide = |op: Op, set: &mut Vec<(u8, Value)>, scc: &mut Option<Value>| {
            let (Some(t), Some(x), Some(y)) = (to, src.first(), src.get(1)) else { return };
            let ((alo, ahi), (blo, bhi)) = (self.get64(x), self.get64(y));
            let lo = Value::op(op, vec![alo, blo]);
            let hi = Value::op(op, vec![ahi, bhi]);
            *scc = Some(Value::op(Op::NonZero, vec![Value::op(Op::Or, vec![lo.clone(), hi.clone()])]));
            set.push((t, lo));
            set.push((t + 1, hi));
        };
        let logic = |n: &str| match n {
            "and" => Some(Op::And),
            "or" => Some(Op::Or),
            "xor" => Some(Op::Xor),
            "andn2" => Some(Op::AndN2),
            "orn2" => Some(Op::OrN2),
            "nand" => Some(Op::Nand),
            "nor" => Some(Op::Nor),
            "xnor" => Some(Op::Xnor),
            _ => None,
        };
        if let Some(stem) = name.strip_prefix("s_").and_then(|n| n.strip_suffix("_b64"))
            && let Some(op) = logic(stem)
        {
            wide(op, set, scc);
            return true;
        }
        if let Some(stem) = name.strip_prefix("s_").and_then(|n| n.strip_suffix("_b32"))
            && let Some(op) = logic(stem)
        {
            let v = two(op);
            let f = nonzero(&v);
            result(v, Some(f), set, scc);
            return true;
        }
        match name {
            "s_mov_b32" => result(a(), None, set, scc),
            "s_mov_b64" => {
                if let (Some(t), Some(x)) = (to, src.first()) {
                    let (lo, hi) = self.get64(x);
                    set.push((t, lo));
                    set.push((t + 1, hi));
                }
            }
            "s_cmov_b32" => result(Value::op(Op::Select, vec![self.scc.clone(), a(), old()]), None, set, scc),
            "s_cselect_b32" => result(Value::op(Op::Select, vec![self.scc.clone(), a(), b()]), None, set, scc),
            "s_cselect_b64" => {
                if let (Some(t), Some(x), Some(y)) = (to, src.first(), src.get(1)) {
                    let ((alo, ahi), (blo, bhi)) = (self.get64(x), self.get64(y));
                    set.push((t, Value::op(Op::Select, vec![self.scc.clone(), alo, blo])));
                    set.push((t + 1, Value::op(Op::Select, vec![self.scc.clone(), ahi, bhi])));
                }
            }
            "s_movk_i32" => result(simm(), None, set, scc),
            "s_cmovk_i32" => result(Value::op(Op::Select, vec![self.scc.clone(), simm(), old()]), None, set, scc),
            "s_addk_i32" => result(Value::op(Op::Add, vec![old(), simm()]), Some(Value::unknown(Cause::NotFollowed("s_addk_i32 overflow"))), set, scc),
            "s_mulk_i32" => result(Value::op(Op::Mul, vec![old(), simm()]), None, set, scc),
            "s_not_b32" => {
                let v = Value::op(Op::Not, vec![a()]);
                let f = nonzero(&v);
                result(v, Some(f), set, scc);
            }
            "s_brev_b32" => result(Value::op(Op::Brev, vec![a()]), None, set, scc),
            "s_bfm_b64" => {
                // A mask of `a` bits at bit `b`, 64 bits wide.
                if let Some(t) = to {
                    set.push((t, Value::op(Op::Bfm64Lo, vec![a(), b()])));
                    set.push((t + 1, Value::op(Op::Bfm64Hi, vec![a(), b()])));
                }
            }
            "s_sext_i32_i8" => result(Value::op(Op::Sext8, vec![a()]), None, set, scc),
            "s_sext_i32_i16" => result(Value::op(Op::Sext16, vec![a()]), None, set, scc),
            "s_bitset0_b32" => result(Value::op(Op::AndN2, vec![old(), Value::op(Op::Lsl, vec![Value::constant(1), a()])]), None, set, scc),
            "s_bitset1_b32" => result(Value::op(Op::Or, vec![old(), Value::op(Op::Lsl, vec![Value::constant(1), a()])]), None, set, scc),
            "s_add_u32" => result(two(Op::Add), Some(two(Op::Carry)), set, scc),
            "s_sub_u32" => result(two(Op::Sub), Some(two(Op::Borrow)), set, scc),
            "s_addc_u32" => result(
                Value::op(Op::AddC, vec![a(), b(), self.scc.clone()]),
                Some(Value::op(Op::CarryC, vec![a(), b(), self.scc.clone()])),
                set,
                scc,
            ),
            "s_subb_u32" => result(
                Value::op(Op::SubB, vec![a(), b(), self.scc.clone()]),
                Some(Value::op(Op::BorrowB, vec![a(), b(), self.scc.clone()])),
                set,
                scc,
            ),
            "s_add_i32" | "s_sub_i32" => {
                let op = if name == "s_add_i32" { Op::Add } else { Op::Sub };
                result(two(op), Some(Value::unknown(Cause::NotFollowed("signed overflow"))), set, scc);
            }
            "s_mul_i32" => result(two(Op::Mul), None, set, scc),
            "s_mul_hi_u32" => result(two(Op::MulHiU), None, set, scc),
            "s_bfm_b32" => result(two(Op::Bfm), None, set, scc),
            "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" | "s_bfe_u32" | "s_bfe_i32" => {
                let op = match name {
                    "s_lshl_b32" => Op::Lsl,
                    "s_lshr_b32" => Op::Lsr,
                    "s_ashr_i32" => Op::Asr,
                    "s_bfe_u32" => Op::BfeU,
                    _ => Op::BfeI,
                };
                let v = two(op);
                let f = nonzero(&v);
                result(v, Some(f), set, scc);
            }
            "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
                let n = name.as_bytes()[6] - b'0';
                result(two(Op::LshlAdd(n)), Some(Value::unknown(Cause::NotFollowed("s_lshlN_add_u32 carry"))), set, scc);
            }
            "s_min_u32" => result(two(Op::MinU), Some(two(Op::LtU)), set, scc),
            "s_min_i32" => result(two(Op::MinI), Some(two(Op::LtI)), set, scc),
            "s_max_u32" => result(two(Op::MaxU), Some(two(Op::GtU)), set, scc),
            "s_max_i32" => result(two(Op::MaxI), Some(two(Op::GtI)), set, scc),
            "s_pack_ll_b32_b16" => result(two(Op::PackLl), None, set, scc),
            "s_pack_lh_b32_b16" => result(two(Op::PackLh), None, set, scc),
            "s_pack_hh_b32_b16" => result(two(Op::PackHh), None, set, scc),
            "s_cmp_eq_i32" | "s_cmp_eq_u32" => compare(Op::Eq, scc),
            "s_cmp_lg_i32" | "s_cmp_lg_u32" => compare(Op::Lg, scc),
            "s_cmp_gt_i32" => compare(Op::GtI, scc),
            "s_cmp_ge_i32" => compare(Op::GeI, scc),
            "s_cmp_lt_i32" => compare(Op::LtI, scc),
            "s_cmp_le_i32" => compare(Op::LeI, scc),
            "s_cmp_gt_u32" => compare(Op::GtU, scc),
            "s_cmp_ge_u32" => compare(Op::GeU, scc),
            "s_cmp_lt_u32" => compare(Op::LtU, scc),
            "s_cmp_le_u32" => compare(Op::LeU, scc),
            "s_bitcmp0_b32" => compare(Op::BitCmp0, scc),
            "s_bitcmp1_b32" => compare(Op::BitCmp1, scc),
            _ => return false,
        }
        true
    }
}

fn join(block: usize, into: &mut State, from: &State) -> bool {
    let mut changed = false;
    for (slot, (a, b)) in into
        .s
        .iter_mut()
        .zip(&from.s)
        .chain(std::iter::once((&mut into.scc, &from.scc)))
        .chain(into.lanes.iter_mut().zip(&from.lanes))
        .enumerate()
    {
        if *a != *b {
            let top = Value::unknown_at(Cause::Paths, Site::Join(block, slot as u16));
            if *a != top {
                *a = top;
                changed = true;
            }
        }
    }
    changed
}

pub fn sampler_uses(program: &Program) -> Vec<SamplerUse> {
    let mut uses = Vec::new();
    walk(program, |inst, fields, state| {
        if let Fields::Image { sampler: Some(Operand::Scalar { code, .. }), .. } = fields {
            let gather = inst.name().unwrap_or("").starts_with("image_gather4");
            let source = match state {
                Err(why) => SamplerSource::Other(why.into()),
                Ok(s) => source(std::array::from_fn(|w| s.get(&Operand::Scalar { code: code + w as u8, dwords: 1 }))),
            };
            uses.push(SamplerUse { at: inst.offset, gather, source });
        }
    });
    uses.sort_by_key(|u| u.at);
    uses
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImageStore {
    Slot { user: u8, offset: u32 },
    Words(Box<[Value; 8]>),
    Unknown(Why),
}

impl ImageStore {
    fn of(words: [Value; 8]) -> Self {
        if let Some(why) = words.iter().find_map(Value::why) {
            return Self::Unknown(why);
        }
        let slot = |value: &Value| match &value.0.kind {
            Kind::Load { lo, hi, soffset, imm, buffer: None } if hi.as_const() == Some(0) && soffset.as_const() == Some(0) => {
                match lo.0.kind {
                    Kind::Start(user) => Some((user, u32::try_from(*imm).ok()?)),
                    _ => None,
                }
            }
            _ => None,
        };
        match slot(&words[0]) {
            Some((user, offset)) if words.iter().zip(0..).all(|(word, k)| slot(word) == Some((user, offset + 4 * k))) => {
                Self::Slot { user, offset }
            }
            _ => Self::Words(Box::new(words)),
        }
    }
}

pub fn stores_an_image(code: &[u8]) -> bool {
    code.as_chunks::<4>().0.iter().any(|word| {
        let word = u32::from_le_bytes(*word);
        word >> 26 == 0x3c && word & 1 == 0 && matches!(word >> 18 & 0x7f, 8..=11 | 15..=31)
    })
}

pub fn image_stores(program: &Program) -> Vec<ImageStore> {
    let mut stores = Vec::new();
    walk(program, |_, fields, state| {
        let Fields::Image { op: ImageOp::Store { .. } | ImageOp::Atomic, rsrc, r128, .. } = fields else { return };
        let store = match (state, rsrc) {
            (Err(Cause::Unreached), _) => return,
            (Err(why), _) => ImageStore::Unknown(why.into()),
            (Ok(s), Operand::Scalar { code, .. }) if !r128 => {
                ImageStore::of(std::array::from_fn(|w| s.get(&Operand::Scalar { code: code + w as u8, dwords: 1 })))
            }
            _ => ImageStore::Unknown(Cause::NotFollowed("a short image descriptor").into()),
        };
        if !stores.contains(&store) {
            stores.push(store);
        }
    });
    stores
}

pub(super) fn walk(program: &Program, mut visit: impl FnMut(&Instruction, &Fields, Result<&State, Cause>)) {
    let Ok(blocks) = blocks::split(&program.insts, program.code.len(), program.wave64) else {
        for (inst, fields) in program.insts.iter().zip(&program.fields) {
            visit(inst, fields, Err(Cause::Unsettled));
        }
        return;
    };
    let returns = blocks::Terminator::returns(blocks.iter().map(|block| &block.term));
    let lane_map = LaneMap::of(program);
    let follows: Vec<bool> =
        program.insts.iter().zip(&program.fields).map(|(inst, fields)| followed(inst, fields, &lane_map, program.wave64)).collect();
    let start = State {
        s: (0..128).map(|r| Value::start(r as u8)).collect(),
        scc: Value::unknown_at(Cause::NotFollowed("SCC at the start"), Site::StartScc),
        lanes: (0..lane_map.len()).map(|i| Value::unknown_at(Cause::Vector, Site::StartLane(i))).collect(),
    };
    let mut flow = blocks::Forward::new(blocks.len(), start, join);
    let mut settled = true;
    let mut remaining = (130 + lane_map.len()) * blocks.len() + 64;
    while let Some((b, mut state)) = flow.earliest() {
        if remaining == 0 {
            settled = false;
            break;
        }
        remaining -= 1;
        for k in blocks[b].range.clone().filter(|&k| follows[k]) {
            state.step(k, &program.insts[k], &program.fields[k], &lane_map, program.wave64);
        }
        for next in blocks[b].term.outgoing(&returns) {
            flow.send(next, &state);
        }
    }
    for (block, mut state) in blocks.iter().zip(flow.inputs) {
        for k in block.range.clone() {
            let (inst, fields) = (&program.insts[k], &program.fields[k]);
            let here = match &state {
                None => Err(Cause::Unreached),
                Some(_) if !settled => Err(Cause::Unsettled),
                Some(s) => Ok(s),
            };
            visit(inst, fields, here);
            if let Some(s) = state.as_mut().filter(|_| follows[k]) {
                s.step(k, inst, fields, &lane_map, program.wave64);
            }
        }
    }
}

fn source(words: [Value; 4]) -> SamplerSource {
    if let Some(why) = words.iter().find_map(Value::why) {
        return SamplerSource::Other(why);
    }
    match words.iter().map(Value::as_const).collect::<Option<Vec<u32>>>() {
        Some(v) => SamplerSource::Literal([v[0], v[1], v[2], v[3]]),
        None => SamplerSource::Loaded(words),
    }
}
