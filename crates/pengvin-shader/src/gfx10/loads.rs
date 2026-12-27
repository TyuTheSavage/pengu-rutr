use std::collections::{HashMap, HashSet};

use super::exec::Program;
use super::samplers::{Cause, Kind, Op, State, Value, walk};
use super::{Encoding, Fields, ImageOp, Operand};

const MOST_NODES: usize = 1024;
const MOST_FOUND: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Bits {
    pub user: u8,
    pub shift: u8,
    pub mask: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Load {
    pub base: u8,
    pub index: Option<Bits>,
    pub offset: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Address {
    lo: u16,
    hi: u16,
    more: u16,
    imm: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum At {
    Slot(Load),
    Far(Address),
    Words([u16; 4]),
    Pointer { user: u8, from: u32, bytes: u32 },
    Memory { at: Address, bytes: u32 },
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum What {
    Constants,
    Buffer,
    Image,
    Rays,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Touch {
    pub at: At,
    pub what: What,
    pub write: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Node {
    Const(u32),
    User(u8),
    Load { at: Address, bounds: Option<(u16, u16)> },
    Op { op: Op, args: [u16; 3], count: u8 },
}

#[derive(Clone, Debug, Default)]
pub struct Recipe(Box<[Node]>);

#[derive(Clone, Debug, Default)]
pub struct Touches {
    pub found: Vec<Touch>,
    pub recipe: Recipe,
    pub flattens: bool,
    pub flat_writes: bool,
}

impl Load {
    pub fn at(&self, user: impl Fn(u8) -> Option<u32>) -> Option<u64> {
        let base = user(self.base).filter(|&base| base != 0)?;
        let index = match self.index {
            Some(bits) => user(bits.user)? >> bits.shift & bits.mask,
            None => 0,
        };
        Some(u64::from(base) + 32 * u64::from(index) + u64::from(self.offset))
    }
}

impl Address {
    pub fn at(&self, values: &[Option<u32>]) -> Option<u64> {
        let value = |at: u16| values.get(usize::from(at)).copied().flatten();
        let base = u64::from(value(self.hi)? & 0xffff) << 32 | u64::from(value(self.lo)? & !3);
        let within = i64::from(value(self.more)? & !3) + i64::from(self.imm & !3);
        (base != 0).then(|| base.wrapping_add_signed(within))
    }

    fn within(&self, values: &[Option<u32>]) -> Option<i64> {
        let more = values.get(usize::from(self.more)).copied().flatten()?;
        Some(i64::from(more & !3) + i64::from(self.imm & !3))
    }
}

impl Recipe {
    pub fn users(&self) -> u64 {
        self.0.iter().fold(0, |all, node| match node {
            Node::User(at) => all | 1 << (*at).min(63),
            _ => all,
        })
    }

    pub fn run(&self, user: impl Fn(u8) -> Option<u32>, mut read: impl FnMut(u64) -> Option<u32>, values: &mut Vec<Option<u32>>) {
        values.clear();
        values.reserve(self.0.len());
        for node in &self.0 {
            let value = match *node {
                Node::Const(value) => Some(value),
                Node::User(at) => user(at),
                Node::Load { at, bounds } => load(at, bounds, values, &mut read),
                Node::Op { op, args, count } => {
                    let mut given = [0; 3];
                    let count = usize::from(count);
                    let known = given.iter_mut().zip(args).take(count).all(|(given, at)| {
                        values[usize::from(at)].map(|value| *given = value).is_some()
                    });
                    known.then(|| op.apply(&given[..count]))
                }
            };
            values.push(value);
        }
    }
}

fn load(at: Address, bounds: Option<(u16, u16)>, values: &[Option<u32>], read: &mut impl FnMut(u64) -> Option<u32>) -> Option<u32> {
    if let Some((high, records)) = bounds {
        let stride = values[usize::from(high)]? >> 16 & 0x3fff;
        let range = u64::from(values[usize::from(records)]?) * u64::from(stride.max(1));
        let within = at.within(values)?;
        if within < 0 || within as u64 >= range {
            return Some(0);
        }
    }
    read(at.at(values)?)
}

#[derive(Default)]
struct Gather {
    nodes: Vec<Node>,
    known: HashMap<Node, u16>,
    seen: HashSet<Touch>,
    pointers: HashMap<u8, (u32, u32)>,
    found: Vec<Touch>,
    flattens: bool,
    flat_writes: bool,
}

impl Gather {
    fn node(&mut self, value: &Value) -> Option<u16> {
        let node = match value.kind() {
            Kind::Const(value) => Node::Const(*value),
            Kind::Start(at) => Node::User(*at),
            Kind::Load { lo, hi, soffset, imm, buffer } => {
                let at = self.address(lo, hi, soffset, *imm)?;
                let bounds = match buffer {
                    Some((high, records)) => Some((self.node(high)?, self.node(records)?)),
                    None => None,
                };
                Node::Load { at, bounds }
            }
            Kind::Op(op, given) => {
                let mut args = [0; 3];
                if given.len() > args.len() {
                    return None;
                }
                for (arg, value) in args.iter_mut().zip(given) {
                    *arg = self.node(value)?;
                }
                Node::Op { op: *op, args, count: given.len() as u8 }
            }
            Kind::Unknown(..) => return None,
        };
        if let Some(&at) = self.known.get(&node) {
            return Some(at);
        }
        if self.nodes.len() == MOST_NODES {
            return None;
        }
        let at = self.nodes.len() as u16;
        self.nodes.push(node);
        self.known.insert(node, at);
        Some(at)
    }

    fn address(&mut self, lo: &Value, hi: &Value, more: &Value, imm: i32) -> Option<Address> {
        Some(Address { lo: self.node(lo)?, hi: self.node(hi)?, more: self.node(more)?, imm })
    }

    fn touch(&mut self, at: At, what: What, write: bool) {
        let touch = Touch { at, what, write };
        if !self.seen.insert(touch) {
            return;
        }
        if self.found.len() == MOST_FOUND {
            for (what, write) in [(What::Constants, false), (What::Buffer, false), (What::Buffer, true)] {
                let rest = Touch { at: At::Unknown, what, write };
                if self.seen.insert(rest) {
                    self.found.push(rest);
                }
            }
            return;
        }
        self.found.push(touch);
    }

    fn descriptor(&mut self, words: &[Value], write: bool) -> Option<At> {
        if words.iter().take(2).any(|word| word.why().is_some_and(|why| why.cause == Cause::ProgramCounter)) {
            return None;
        }
        let whole = together(words);
        if let Some((lo, hi, more, imm)) = whole.or_else(|| flattened(words)) {
            self.flattens |= whole.is_none();
            self.flat_writes |= whole.is_none() && write;
            if let Some(slot) = slot(lo, hi, more, imm) {
                return Some(At::Slot(slot));
            }
            return Some(self.address(lo, hi, more, imm).map_or(At::Unknown, At::Far));
        }
        let [a, b, c, d] = words else { return Some(At::Unknown) };
        let made = [a, b, c, d].map(|word| self.node(word));
        Some(match made {
            [Some(a), Some(b), Some(c), Some(d)] => At::Words([a, b, c, d]),
            _ => At::Unknown,
        })
    }

    fn memory(&mut self, lo: &Value, hi: &Value, more: &Value, imm: i32, bytes: u32) {
        if hi.as_const() == Some(0) {
            return;
        }
        if [lo, hi].iter().any(|word| word.why().is_some_and(|why| why.cause == Cause::ProgramCounter)) {
            return;
        }
        if let (Kind::Start(user), Some(more)) = (lo.kind(), more.as_const())
            && high_of(hi) == user.checked_add(1)
            && let Ok(from) = u32::try_from(i64::from(more & !3) + i64::from(imm & !3))
        {
            let span = self.pointers.entry(*user).or_insert((from, from + bytes));
            *span = (span.0.min(from), span.1.max(from + bytes));
            return;
        }
        let at = self.address(lo, hi, more, imm).map_or(At::Unknown, |at| At::Memory { at, bytes });
        self.touch(at, What::Constants, false);
    }
}

fn high_of(value: &Value) -> Option<u8> {
    match value.kind() {
        Kind::Start(at) => Some(*at),
        Kind::Op(Op::And, args) => match (args[0].kind(), args[1].as_const()) {
            (Kind::Start(at), Some(0xffff)) => Some(*at),
            _ => match (args[1].kind(), args[0].as_const()) {
                (Kind::Start(at), Some(0xffff)) => Some(*at),
                _ => None,
            },
        },
        _ => None,
    }
}

fn together(words: &[Value]) -> Option<(&Value, &Value, &Value, i32)> {
    let Kind::Load { lo, hi, soffset, imm, buffer: None } = words.first()?.kind() else { return None };
    let follows = words.iter().zip(0..).all(|(word, k)| {
        matches!(word.kind(), Kind::Load { lo: a, hi: b, soffset: c, imm: at, buffer: None }
            if *at == imm.wrapping_add(4 * k) && a == lo && b == hi && c == soffset)
    });
    follows.then_some((lo, hi, soffset, *imm))
}

fn with(value: &Value, op: Op) -> impl Iterator<Item = (&Value, &Value)> {
    let args = match value.kind() {
        Kind::Op(held, args) if *held == op => args.as_slice(),
        _ => &[],
    };
    let pair = <&[Value; 2]>::try_from(args).ok();
    pair.into_iter().flat_map(|[a, b]| [(a, b), (b, a)])
}

fn flattened(words: &[Value]) -> Option<(&Value, &Value, &Value, i32)> {
    const STRIDE: u32 = 14 << 16 | 16;
    const RAW: u32 = 3 << 28;
    let [low, high, records, modes] = words else { return None };
    let Kind::Load { lo, hi, soffset, imm, buffer: None } = low.kind() else { return None };
    let word = |value: &Value, k: i32| {
        matches!(value.kind(), Kind::Load { lo: a, hi: b, soffset: c, imm: at, buffer: None }
            if *at == imm.wrapping_add(4 * k) && a == lo && b == hi && c == soffset)
    };
    let field = |value: &Value| matches!(value.kind(), Kind::Op(Op::BfeU, args) if word(&args[0], 1) && args[1].as_const() == Some(STRIDE));
    let stride = |value: &Value| with(value, Op::MaxU).any(|(held, least)| least.as_const() == Some(1) && field(held));
    let kept = |value: &Value| word(value, 3) || with(value, Op::And).any(|(held, mask)| word(held, 3) && mask.as_const().is_some());
    let based = with(high, Op::And).any(|(held, mask)| word(held, 1) && mask.as_const().is_some_and(|mask| mask & 0x3fff_ffff == 0xffff));
    let sized = with(records, Op::Mul).any(|(count, by)| word(count, 2) && stride(by));
    let raw = with(modes, Op::Or).any(|(held, more)| kept(held) && more.as_const().is_some_and(|more| more & RAW == RAW));
    (based && sized && raw).then_some((lo, hi, soffset, *imm))
}

fn slot(lo: &Value, hi: &Value, more: &Value, imm: i32) -> Option<Load> {
    let (Kind::Start(base), Some(0)) = (lo.kind(), hi.as_const()) else { return None };
    let (index, more) = match more.as_const() {
        Some(more) => (None, more),
        None => (Some(index(more)?), 0),
    };
    let offset = u32::try_from(i64::from(more & !3) + i64::from(imm & !3)).ok()?;
    Some(Load { base: *base, index, offset })
}

fn index(value: &Value) -> Option<Bits> {
    let Kind::Op(Op::Lsl, args) = value.kind() else { return None };
    let held = bits(&args[0])?;
    (args[1].as_const() == Some(5)).then_some(Bits { mask: held.mask & u32::MAX >> 5, ..held })
}

fn bits(value: &Value) -> Option<Bits> {
    let (op, args) = match value.kind() {
        Kind::Start(user) => return Some(Bits { user: *user, shift: 0, mask: u32::MAX }),
        Kind::Op(op, args) => (*op, args),
        _ => return None,
    };
    let (held, by) = match (args.first()?.as_const(), args.get(1)?.as_const()) {
        (_, Some(by)) => (bits(&args[0])?, by),
        (Some(by), None) if op == Op::And => (bits(&args[1])?, by),
        _ => return None,
    };
    let further = |by: u32| u8::try_from(u32::from(held.shift) + by).ok().filter(|shift| *shift < 32);
    match op {
        Op::Lsr if by < 32 => Some(Bits { shift: further(by)?, mask: held.mask >> by, ..held }),
        Op::And => Some(Bits { mask: held.mask & by, ..held }),
        Op::BfeU => {
            let (from, wide) = (by & 31, by >> 16 & 127);
            (1..32).contains(&wide).then_some(())?;
            Some(Bits { shift: further(from)?, mask: held.mask >> from & ((1 << wide) - 1), ..held })
        }
        _ => None,
    }
}

fn words(state: &State, of: &Operand, count: u8) -> Option<Vec<Value>> {
    let Operand::Scalar { code, .. } = of else { return None };
    Some((0..count).map(|k| state.get(&Operand::Scalar { code: code.saturating_add(k), dwords: 1 })).collect())
}

pub fn touches(code: &[u8], wave64: bool) -> Touches {
    let unknown = |what, write| Touch { at: At::Unknown, what, write };
    let Ok(program) = Program::new(code, wave64) else {
        return Touches {
            found: vec![unknown(What::Constants, false), unknown(What::Buffer, false), unknown(What::Buffer, true)],
            ..Touches::default()
        };
    };
    let mut gather = Gather::default();
    walk(&program, |inst, fields, state| {
        if matches!(state, Err(Cause::Unreached)) {
            return;
        }
        let name = inst.name().unwrap_or("");
        let changes = name.contains("store") || name.contains("atomic");
        let (of, count, what, write) = match fields {
            Fields::Image { op: ImageOp::Size | ImageOp::QueryLod, .. } => return,
            Fields::Image { op, rsrc, r128, .. } => {
                let count = if *r128 || matches!(op, ImageOp::Ray { .. }) { 4 } else { 8 };
                let what = if matches!(op, ImageOp::Ray { .. }) { What::Rays } else { What::Image };
                (rsrc, count, what, matches!(op, ImageOp::Store { .. } | ImageOp::Atomic | ImageOp::Other))
            }
            Fields::Buffer { .. } if name.ends_with("_inv") => return,
            Fields::Buffer { rsrc, .. } => (rsrc, 4, What::Buffer, changes),
            Fields::Smem { base, .. } if name.starts_with("s_buffer_load_dword") => (base, 4, What::Constants, false),
            Fields::Smem { data: Some(Operand::Scalar { dwords, .. }), base, offset, soffset, .. } if name.starts_with("s_load_dword") => {
                match state.ok().and_then(|state| Some((words(state, base, 2)?, state.get(soffset)))) {
                    Some((base, more)) => gather.memory(&base[0], &base[1], &more, *offset, 4 * u32::from(*dwords)),
                    None => gather.touch(At::Unknown, What::Constants, false),
                }
                return;
            }
            Fields::Smem { .. } if changes => return gather.touch(At::Unknown, What::Buffer, true),
            Fields::Flat { .. } if inst.encoding == Encoding::Scratch => return,
            Fields::Flat { .. } => {
                gather.touch(At::Unknown, What::Buffer, false);
                if changes {
                    gather.touch(At::Unknown, What::Buffer, true);
                }
                return;
            }
            Fields::Ds { gds: true, .. } => return gather.touch(At::Unknown, What::Buffer, true),
            _ => return,
        };
        let at = match state.ok().and_then(|state| words(state, of, count)) {
            Some(words) => gather.descriptor(&words, write),
            None => Some(At::Unknown),
        };
        if let Some(at) = at {
            gather.touch(at, what, write);
        }
    });
    let mut pointers: Vec<_> = std::mem::take(&mut gather.pointers).into_iter().collect();
    pointers.sort_unstable();
    for (user, (from, end)) in pointers {
        gather.touch(At::Pointer { user, from, bytes: end - from }, What::Constants, false);
    }
    Touches { found: gather.found, recipe: Recipe(gather.nodes.into()), flattens: gather.flattens, flat_writes: gather.flat_writes }
}
