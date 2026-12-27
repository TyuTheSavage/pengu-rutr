use crate::lane::maps::{HashMap, HashSet};

use super::build::{Lane, Reg};
use super::ir::*;
use super::{CONSTANT_STEPS, RECORD_STEPS, Refused, TABLE_STEPS, refuse};
use crate::gfx10::{Fields, Instruction, NULL, Operand};
use crate::native::{ResourceType, UsedResource, VERTEX_TABLE_ENTRIES};
use crate::spirv::indexed_abi::{HEADER_SIGNED, HEADER_UNSIGNED, NUM_I32, NUM_U32};
use crate::spirv::roots::{Root, Source};
use crate::spirv::{MESH_ROW_WORDS, ShaderStage};

type Done = Result<(), Refused>;
pub(super) type Spot = (usize, usize);
pub(super) type Own = HashMap<Spot, Vec<Option<u32>>>;

pub(super) const CODE_HIGH: u32 = 0xc0de;

const BEFORE_TABLE: u32 = 256;
const ROW: u32 = 16;
const MOST_CONSTANT_BYTES: u32 = 1 << 16;
const MOST_FIXED: u32 = 1 << 16;

#[derive(Clone, Copy)]
pub(super) struct Slot {
    pub lo: V,
    pub hi: V,
    pub more: Option<V>,
    pub offset: i32,
}

#[derive(Clone, Copy)]
pub(super) struct Whole {
    any: V,
    signed: V,
}

struct View {
    words: [V; 4],
    slot: Option<Slot>,
    root: Option<Root>,
    stride: Option<u32>,
    end: Option<V>,
    constant: bool,
    step: u32,
}

fn record_bytes(view: &UsedResource) -> Option<u32> {
    match view.kind {
        ResourceType::Cbv => Some(ROW),
        ResourceType::Srv | ResourceType::Uav => {
            Some(view.stride).filter(|s| (4..=0x3fff).contains(s) && s.is_multiple_of(4))
        }
        _ => None,
    }
}

fn step_of(bytes: u32) -> u32 {
    1 << bytes.trailing_zeros().clamp(2, 4)
}

#[derive(Clone, Copy)]
struct Byte {
    more: Option<V>,
    fixed: u32,
}

enum Reach {
    Root(Root),
    Address { start: V, fixed: u32, inside: V },
}

pub(super) fn astray(f: &Func, live: &[bool]) -> Done {
    for inst in f.insts.iter().zip(live).filter_map(|(inst, &live)| live.then_some(inst)) {
        let mut stack = match inst.op {
            Op::Memory { .. } | Op::StoreMemory { .. } | Op::BufferAtomic(_) | Op::Block { .. } => vec![inst.args[0]],
            Op::Title { .. } => vec![inst.args[1]],
            _ => continue,
        };
        let mut seen = HashSet::default();
        while let Some(v) = stack.pop() {
            if !seen.insert(v) {
                continue;
            }
            let of = f.args(v);
            match f.op(v) {
                Op::Const(CODE_HIGH) => return refuse("a word of the program read where the card has no memory"),
                Op::Add64 | Op::First => stack.push(of[0]),
                Op::Join64 => stack.push(of[1]),
                Op::Select => stack.extend([of[1], of[2]]),
                Op::Phi | Op::IAdd | Op::Or | Op::UMin => stack.extend(of.iter().copied()),
                _ => {}
            }
        }
    }
    Ok(())
}

pub(super) fn dword_count(name: &str) -> u8 {
    let tail = name.rsplit('_').next().unwrap_or("");
    tail.strip_prefix("dwordx").and_then(|n| n.parse().ok()).unwrap_or(1)
}

fn atomic(op: &str) -> Option<Atomic> {
    Some(match op {
        "swap" => Atomic::Swap,
        "cmpswap" => Atomic::CmpSwap,
        "add" => Atomic::Add,
        "sub" => Atomic::Sub,
        "smin" => Atomic::SMin,
        "umin" => Atomic::UMin,
        "smax" => Atomic::SMax,
        "umax" => Atomic::UMax,
        "fmin" => Atomic::FMin,
        "fmax" => Atomic::FMax,
        "and" => Atomic::And,
        "or" => Atomic::Or,
        "xor" => Atomic::Xor,
        _ => return None,
    })
}

fn formats_of(kinds: &[u32]) -> u128 {
    (0..128).filter(|&format| kinds.contains(&(crate::spirv::gfx10_format_entry(format) >> 24 & 7))).fold(0, |all, format| all | 1 << format)
}

fn small(rest: &str) -> Option<(bool, u32, bool, bool, bool)> {
    let (rest, high) = match rest.strip_suffix("_d16_hi") {
        Some(rest) => (rest, true),
        None => (rest, false),
    };
    let (rest, half) = match rest.strip_suffix("_d16") {
        Some(rest) => (rest, true),
        None => (rest, high),
    };
    let (write, kind) = rest.strip_prefix("read_").map(|k| (false, k)).or(rest.strip_prefix("write_").map(|k| (true, k)))?;
    let bits = match kind {
        "b8" | "u8" | "i8" => 8,
        "b16" | "u16" | "i16" => 16,
        _ => return None,
    };
    Some((write, bits, kind.starts_with('i'), high, half))
}

impl Lane<'_> {
    fn one_of(&mut self, format: V, set: u128) -> V {
        let (five, low) = (self.f.word(5), self.f.word(31));
        let at = self.f.u(Op::Shr, &[format, five]);
        let bit = self.f.u(Op::And, &[format, low]);
        let mut word = self.f.word(0);
        for k in 0..4 {
            let bits = (set >> (32 * k)) as u32;
            if bits == 0 {
                continue;
            }
            let (k, bits) = (self.f.word(k), self.f.word(bits));
            let here = self.f.b(Op::UCmp(Cmp::Eq), &[at, k]);
            word = self.f.select(here, bits, word);
        }
        let one = self.f.word(1);
        let held = self.f.u(Op::UBits, &[word, bit, one]);
        self.f.cast(held, Ty::Bool)
    }

    fn whole_cells(&mut self, view: &View) -> Whole {
        let (at, n) = (self.f.word(12), self.f.word(7));
        let format = self.f.u(Op::UBits, &[view.words[3], at, n]);
        Whole { any: self.one_of(format, formats_of(&[4, 5])), signed: self.one_of(format, formats_of(&[5])) }
    }

    pub fn whole_texels(&mut self, view: &[V]) -> Whole {
        let (class, kinds) = if self.opts.texture_mirror() {
            (self.f.u(Op::Kind, &view[..8]), [HEADER_UNSIGNED, HEADER_SIGNED])
        } else {
            let (at, n) = (self.f.word(4), self.f.word(2));
            (self.f.u(Op::UBits, &[view[0], at, n]), [NUM_U32, NUM_I32])
        };
        let [unsigned, signed] = kinds.map(|k| {
            let k = self.f.word(k);
            self.f.b(Op::UCmp(Cmp::Eq), &[class, k])
        });
        Whole { any: self.f.or(unsigned, signed), signed }
    }

    pub fn widen_half(&mut self, half: V, whole: Whole) -> V {
        let float = self.f.cast(half, Ty::F32);
        if matches!(self.f.op(half), Op::ToHalf | Op::CutHalf) {
            return float;
        }
        let bits = self.f.cast(half, Ty::U32);
        let (zero, n) = (self.f.word(0), self.f.word(16));
        let signed = self.f.u(Op::SBits, &[bits, zero, n]);
        let number = self.f.select(whole.signed, signed, bits);
        let number = self.f.cast(number, Ty::F32);
        self.f.select(whole.any, number, float)
    }

    pub fn texel_half(&mut self, value: V, whole: Whole) -> V {
        if !self.exact_halves() {
            return self.narrow_half(value, whole);
        }
        let bits = self.f.cast(value, Ty::U32);
        let packed = self.f.u(Op::ConvertHalves(false), &[value]);
        let word = self.f.select(whole.any, bits, packed);
        self.f.cast(word, Ty::Half)
    }

    pub fn narrow_half(&mut self, value: V, whole: Whole) -> V {
        let float = self.f.cast(value, Ty::F32);
        let float = self.to_half(float, true);
        let word = self.f.cast(value, Ty::U32);
        let [least, most, all] = [i32::from(i16::MIN) as u32, 0x7fff, 0xffff].map(|k| self.f.word(k));
        let unsigned = self.f.u(Op::UMin, &[word, all]);
        let signed = self.f.u(Op::SMax, &[word, least]);
        let signed = self.f.u(Op::SMin, &[signed, most]);
        let number = self.f.select(whole.signed, signed, unsigned);
        let number = self.f.cast(number, Ty::Half);
        self.f.select(whole.any, number, float)
    }

    fn firm(&self, slot: Slot) -> bool {
        slot.more.is_none() && self.f.constant(slot.hi).is_some() && self.f.given(slot.lo)
    }

    pub fn title(&mut self, slot: Slot, dwords: u8) -> Vec<V> {
        let mut args = vec![slot.lo, slot.hi];
        args.extend(slot.more);
        let fixed = self.firm(slot);
        let mut out = Vec::with_capacity(usize::from(dwords));
        while out.len() < usize::from(dwords) {
            let first = out.len() as i32;
            let count = (dwords - first as u8).min(4);
            let op = Op::Title { dwords: count, offset: slot.offset + 4 * first, wide: false };
            let load = if fixed || self.still {
                self.f.pure(op, Ty::Words(count), &args)
            } else {
                self.table_read(op, Ty::Words(count), &args)
            };
            out.extend((0..count).map(|k| self.f.part(load, k)));
        }
        out
    }

    fn held(&self, word: V) -> Option<(V, i32)> {
        let Op::Part(k) = self.f.op(word) else { return None };
        let load = self.f.args(word)[0];
        let Op::Title { offset, .. } = self.f.op(load) else { return None };
        Some((load, offset + 4 * i32::from(k)))
    }

    pub fn slot_of(&self, words: &[V]) -> Option<Slot> {
        let (first, offset) = self.held(words[0])?;
        for (k, &w) in words.iter().enumerate() {
            let (load, at) = self.held(w)?;
            if at != offset + 4 * k as i32 || self.f.args(load) != self.f.args(first) {
                return None;
            }
        }
        let args = self.f.args(first);
        Some(Slot { lo: args[0], hi: args[1], more: args.get(2).copied(), offset })
    }

    pub fn known_slot(&mut self, words: &[V]) -> Option<Slot> {
        if let Some(slot) = self.descriptor(words) {
            return Some(slot);
        }
        let first = *self.places.get(&words[0])?;
        let whole = words.iter().enumerate().all(|(k, w)| {
            self.places.get(w).is_some_and(|p| {
                (p.lo, p.hi, p.more, p.offset) == (first.lo, first.hi, first.more, first.offset + 4 * k as i32)
            })
        });
        whole.then_some(first)
    }

    pub fn descriptor(&mut self, words: &[V]) -> Option<Slot> {
        let slot = self.slot_of(words)?;
        for &w in words {
            let (load, _) = self.held(w)?;
            if let Op::Title { dwords, offset, .. } = self.f.op(load)
                && (offset - slot.offset) % 16 == 0
            {
                self.f.insts[load.0 as usize].op = Op::Title { dwords, offset, wide: dwords.is_power_of_two() };
            }
        }
        Some(slot)
    }

    pub fn smem(
        &mut self,
        inst: &Instruction,
        name: &str,
        data: Option<&Operand>,
        base: &Operand,
        offset: i32,
        soffset: &Operand,
    ) -> Done {
        let Some(data) = data else { return Ok(()) };
        let dwords = dword_count(name);
        let more = match soffset {
            Operand::Scalar { code: NULL, .. } => None,
            other => {
                let v = self.scalar32(other)?;
                (!self.f.is(v, 0)).then_some(v)
            }
        };
        if name.starts_with("s_buffer_load_dword") {
            let (more, offset) = match self.opts.mesh_offset.and_then(|o| o.delta(inst.offset, offset)) {
                Some(delta) => {
                    let first = self.f.u(Op::Push(crate::spirv::MESH_OFFSET as u8), &[]);
                    let delta = self.f.word(delta);
                    let first = self.f.u(Op::IAdd, &[first, delta]);
                    (Some(more.map_or(first, |m| self.f.u(Op::IAdd, &[m, first]))), 0)
                }
                None => (more, offset),
            };
            let words = self.words(base)?;
            let words = self.settled(words);
            let values = self.constants(inst.offset, &[words[0], words[1], words[2], words[3]], more, offset as u32 & !3, dwords)?;
            self.write_words(data, &values);
            return Ok(());
        }
        if !name.starts_with("s_load_dword") {
            return Err(Refused(format!("{name} is not translated")));
        }
        let (more, offset) = match self.opts.pixel_offsets.and_then(|o| o.shift(inst, offset)) {
            Some(shift) => {
                let word = self.f.u(Op::Push(crate::spirv::PIXEL_OFFSETS as u8), &[]);
                let (shift, four, five) = (self.f.word(shift), self.f.word(4), self.f.word(5));
                let slot = self.f.u(Op::UBits, &[word, shift, four]);
                let bytes = self.f.u(Op::Shl, &[slot, five]);
                (Some(more.map_or(bytes, |m| self.f.u(Op::IAdd, &[m, bytes]))), 0)
            }
            None => (more, offset),
        };
        let base = self.words(base)?;
        let base = self.settled(base);
        let held = self.roots.tables.get(&inst.offset).copied();
        let values = match held {
            Some((root, first)) if more.is_none() => {
                let away = self.f.word((offset as u32 & !3).wrapping_sub(4 * first));
                (0..u32::from(dwords))
                    .map(|k| {
                        let at = self.f.word(4 * (first + k));
                        self.f.pure(
                            Op::Root { binding: root.binding, lanes: 0, dwords: 1 },
                            Ty::U32,
                            &[at, base[0], base[1], away],
                        )
                    })
                    .collect()
            }
            _ if self.from_code(base[1], 4, true) => self.own_words([base[0], base[1]], more, offset as u32 & !3, dwords, true)?,
            _ => self.title(Slot { lo: base[0], hi: base[1], more, offset: offset & !3 }, dwords),
        };
        if held.is_some() {
            for (k, &v) in values.iter().enumerate() {
                self.places.insert(v, Slot { lo: base[0], hi: base[1], more, offset: (offset & !3) + 4 * k as i32 });
            }
        }
        self.write_words(data, &values);
        Ok(())
    }

    fn root_word(&mut self, root: Root, more: Option<V>, bytes: u32) -> V {
        let fixed = self.f.word(bytes);
        let at = match more {
            Some(more) => self.f.u(Op::IAdd, &[more, fixed]),
            None => fixed,
        };
        self.f.pure(Op::Root { binding: root.binding, lanes: 0, dwords: 1 }, Ty::U32, &[at])
    }

    fn constants(&mut self, at: usize, words: &[V; 4], more: Option<V>, offset: u32, dwords: u8) -> Result<Vec<V>, Refused> {
        let more = more.map(|m| {
            let mask = self.f.word(!3);
            self.f.u(Op::And, &[m, mask])
        });
        if let Some(root) = self.roots.sites.get(&at).copied()
            && root.constant()
        {
            return Ok((0..u32::from(dwords)).map(|k| self.root_word(root, more, offset + 4 * k)).collect());
        }
        let view = self.view(at, words);
        if let Some(at) = self.code_view(&view)? {
            let byte = match more.and_then(|m| self.f.constant(m)) {
                Some(k) => Byte { more: None, fixed: offset.saturating_add(k) },
                None => Byte { more, fixed: offset },
            };
            return self.code_words(at, &view, byte, dwords, 4);
        }
        let last = offset.checked_add(4 * u32::from(dwords));
        let loose = self.opts.target.tunes(21) && view.step < ROW && self.f.zeros(view.words[0], 6) & 12 != 12;
        if super::module(self.opts)
            && view.constant
            && last.is_some_and(|end| end <= MOST_CONSTANT_BYTES)
            && (!loose || more.is_none() && last.is_some_and(|end| end <= MOST_CONSTANT_BYTES - 12))
        {
            let base = self.view_base(&view);
            let rows = view.words[2];
            let Some(more) = more else {
                let zero = self.f.word(0);
                return Ok((0..u32::from(dwords))
                    .map(|k| {
                        let op = Op::Block { dwords: 1, offset: offset + 4 * k };
                        let row = self.fixed_read(op, Ty::Words(1), &[base, rows, zero], &[base, rows]);
                        self.f.part(row, 0)
                    })
                    .collect());
            };
            let mut out = Vec::new();
            while out.len() < usize::from(dwords) {
                let first = out.len() as u32;
                let count = (u32::from(dwords) - first).min(4) as u8;
                let op = Op::Block { dwords: count, offset: offset + 4 * first };
                let row = self.fixed_read(op, Ty::Words(count), &[base, rows, more], &[base, rows]);
                out.extend((0..count).map(|k| self.f.part(row, k)));
            }
            return Ok(out);
        }
        Ok(self.scalar_words(&view, more, offset, dwords))
    }

    fn scalar_words(&mut self, view: &View, more: Option<V>, offset: u32, dwords: u8) -> Vec<V> {
        let Byte { more, fixed } = match more {
            Some(more) => self.apart(more),
            None => Byte { more: None, fixed: 0 },
        };
        let (more, offset) = match fixed.checked_add(offset).filter(|&k| k < MOST_FIXED) {
            Some(fixed) => (more, fixed),
            None => {
                let fixed = self.f.word(fixed);
                (Some(more.map_or(fixed, |m| self.f.u(Op::IAdd, &[m, fixed]))), offset)
            }
        };
        let base = self.scalar_base(view);
        let start = more.map_or(base, |m| self.address(base, m));
        let calm = self.calm && view.slot.is_some_and(|slot| self.firm(slot));
        let mut out = Vec::with_capacity(usize::from(dwords));
        while out.len() < usize::from(dwords) {
            let step = 4 * out.len() as u32;
            let at = u64::from(offset) + u64::from(step);
            let left = (dwords - out.len() as u8).min(4);
            let (count, inside) = if self.opts.target.tunes(21) {
                let count = self.scalar_span(view, more, at, left);
                let inside = self.scalar_inside(view, more, at + 4 * u64::from(count) - 1);
                (count, inside)
            } else {
                (left, self.inside(view, more, at as u32, 4))
            };
            let align = self.alignment(view, more, at as u32, count);
            let (at, inside) = if let Ok(at) = u32::try_from(at) {
                self.kept(start, at, inside)
            } else {
                let fixed = self.f.word(offset);
                let first = self.address(start, fixed);
                self.kept(first, step, inside)
            };
            let op = Op::Memory { dwords: count, align, coherent: false, fixed: calm };
            let load = if calm || self.still {
                self.f.pure(op, Ty::Words(count), &[at, inside])
            } else {
                self.table_read(op, Ty::Words(count), &[at, inside])
            };
            out.extend((0..count).map(|k| self.f.part(load, k)));
        }
        out
    }

    fn scalar_span(&self, view: &View, more: Option<V>, at: u64, left: u8) -> u8 {
        if left == 1 {
            return left;
        }
        let row = match view.stride {
            Some(stride) if stride != 0 && more.is_none() => stride,
            stride => {
                let end = stride.filter(|&s| s != 0).map_or_else(
                    || self.f.zeros(view.words[2], 6).trailing_ones(),
                    u32::trailing_zeros,
                );
                let moving = more.map_or(4, |m| self.f.zeros(m, 6).trailing_ones());
                1 << end.min(moving).min(4)
            }
        };
        let words = (row - (at % u64::from(row)) as u32) / 4;
        match words.clamp(1, u32::from(left)) {
            3 => 2,
            n => n as u8,
        }
    }

    fn scalar_inside(&mut self, view: &View, more: Option<V>, last: u64) -> V {
        let records = view.words[2];
        if let Some(stride) = view.stride && more.is_none() {
            let row = last / u64::from(stride.max(1));
            let Ok(row) = u32::try_from(row) else { return self.f.yes(false) };
            let row = self.f.word(row);
            return self.f.b(Op::UCmp(Cmp::Lt), &[row, records]);
        }
        if self.opts.target.tunes(super::room::BOUND_CHECKS)
            && let Ok(last) = u32::try_from(last)
        {
            let bytes = self.most_bytes(view);
            let room = more.map_or(bytes, |more| super::room::after(&mut self.f, bytes, more));
            let last = self.f.word(last);
            return self.f.b(Op::UCmp(Cmp::Lt), &[last, room]);
        }
        let step = self.view_stride(view);
        let one = self.f.word(1);
        let step = self.f.u(Op::UMax, &[step, one]);
        let bytes = self.f.u(Op::IMul, &[records, step]);
        let high = self.f.u(Op::UMulHigh, &[records, step]);
        let rest = self.f.word(last as u32);
        let top = self.f.word((last >> 32) as u32);
        let (rest, top) = if let Some(more) = more {
            let carry = self.f.b(Op::Carry, &[more, rest]);
            let carry = self.f.cast(carry, Ty::U32);
            (self.f.u(Op::IAdd, &[more, rest]), self.f.u(Op::IAdd, &[carry, top]))
        } else {
            (rest, top)
        };
        let below = self.f.b(Op::UCmp(Cmp::Lt), &[top, high]);
        let equal = self.f.b(Op::UCmp(Cmp::Eq), &[top, high]);
        let fits = self.f.b(Op::UCmp(Cmp::Lt), &[rest, bytes]);
        let fits = self.f.and(equal, fits);
        self.f.or(below, fits)
    }

    fn most_bytes(&mut self, view: &View) -> V {
        let records = view.words[2];
        if view.stride == Some(0) {
            return records;
        }
        if let Some(stride) = view.stride {
            let (most, stride) = (self.f.word(u32::MAX / stride), self.f.word(stride));
            let records = self.f.u(Op::UMin, &[records, most]);
            return self.f.u(Op::IMul, &[records, stride]);
        }
        let (step, one) = (self.view_stride(view), self.f.word(1));
        let step = self.f.u(Op::UMax, &[step, one]);
        let bytes = self.f.u(Op::IMul, &[records, step]);
        let high = self.f.u(Op::UMulHigh, &[records, step]);
        let (zero, most) = (self.f.word(0), self.f.word(u32::MAX));
        let fits = self.f.b(Op::UCmp(Cmp::Eq), &[high, zero]);
        self.f.select(fits, bytes, most)
    }

    fn apart(&self, at: V) -> Byte {
        if let Some(fixed) = self.f.constant(at) {
            return Byte { more: None, fixed };
        }
        if self.f.op(at) == Op::IAdd
            && let [x, k] = *self.f.args(at)
            && let Some(k) = self.f.constant(k)
            && k < MOST_FIXED
            && self.f.most(x, 8) <= u32::MAX - k
        {
            return Byte { more: Some(x), fixed: k };
        }
        Byte { more: Some(at), fixed: 0 }
    }

    fn unturned(&mut self, byte: Byte) -> Byte {
        let Some(more) = byte.more.filter(|_| byte.fixed != 0) else { return byte };
        if self.f.most(more, 8).checked_add(byte.fixed).is_some() {
            return byte;
        }
        Byte { more: Some(self.sum(byte)), fixed: 0 }
    }

    fn sum(&mut self, byte: Byte) -> V {
        let fixed = self.f.word(byte.fixed);
        byte.more.map_or(fixed, |m| self.f.u(Op::IAdd, &[m, fixed]))
    }

    fn inside(&mut self, view: &View, more: Option<V>, fixed: u32, bytes: u32) -> V {
        let last = fixed.saturating_add(bytes - 1);
        let Some(more) = more else {
            let (at, limit) = match view.stride.filter(|&s| s != 0) {
                Some(row) => (last / row, view.words[2]),
                None => (last, self.view_bytes(view)),
            };
            let at = self.f.word(at);
            return self.f.b(Op::UCmp(Cmp::Lt), &[at, limit]);
        };
        let mut limit = self.view_bytes(view);
        if last != 0 {
            let last = self.f.word(last);
            limit = self.f.u(Op::UMax, &[limit, last]);
            limit = self.f.u(Op::ISub, &[limit, last]);
        }
        self.f.b(Op::UCmp(Cmp::Lt), &[more, limit])
    }

    pub fn kept(&mut self, start: V, fixed: u32, inside: V) -> (V, V) {
        let fixed = self.f.word(fixed);
        (self.address(start, fixed), inside)
    }

    fn view_bytes(&mut self, view: &View) -> V {
        let records = view.words[2];
        match view.stride {
            Some(0) => records,
            Some(stride) => {
                let stride = self.f.word(stride);
                self.f.u(Op::IMul, &[records, stride])
            }
            None => {
                let (stride, one) = (self.view_stride(view), self.f.word(1));
                let step = self.f.u(Op::UMax, &[stride, one]);
                self.f.u(Op::IMul, &[records, step])
            }
        }
    }

    pub fn user_word(&self, v: V) -> Option<u32> {
        match self.f.op(v) {
            Op::Push(word) => Some(word.into()),
            Op::Row(word) => Some(self.opts.user_sgpr_base + u32::from(word)),
            Op::PushAt => {
                let at = self.f.args(v)[0];
                let field = if self.f.op(at) == Op::IAdd { self.f.constant(self.f.args(at)[1])? } else { 0 };
                Some(MESH_ROW_WORDS.start as u32 + field)
            }
            _ => None,
        }
    }

    fn view(&mut self, at: usize, words: &[V; 4]) -> View {
        let slot = self.known_slot(words);
        if slot.is_none() && self.opts.target.tunes(TABLE_STEPS) {
            self.whole_descriptor(words);
        }
        let root = self.roots.sites.get(&at).copied();
        let known = slot.filter(|s| s.more.is_none()).and_then(|slot| {
            let user = self.user_word(slot.lo)?.checked_sub(self.opts.user_sgpr_base)?;
            let dword = u32::try_from(slot.offset).ok()? / 4;
            self.opts.table_views.iter().find(|r| u32::from(r.user_data) == user && r.table_offset_dwords == dword)
        });
        let constant = match root {
            Some(root) => root.source == Source::Constants,
            None => known.is_some_and(|r| r.kind == ResourceType::Cbv),
        };
        let raw = |view: &UsedResource| view.kind != ResourceType::Cbv && view.stride == 1;
        let told = known.or_else(|| self.declared(words[0], 0));
        let rows = told.and_then(|view| if raw(view) { Some(ROW) } else { record_bytes(view) });
        let sure = self.opts.target.tunes(if constant { CONSTANT_STEPS } else { RECORD_STEPS });
        let step = rows.filter(|_| sure && root.is_none()).map_or(4, step_of);
        let stride = match (root, known) {
            (Some(root), _) => Some(root.stride()),
            _ if constant => Some(ROW),
            (_, Some(r)) => Some(r.stride).filter(|s| (4..=0x3fff).contains(s) && s.is_multiple_of(4)),
            _ => None,
        };
        View { words: *words, slot, root, stride, end: None, constant, step }
    }

    fn declared(&self, word: V, at: i32) -> Option<&UsedResource> {
        let (load, offset) = self.held(word)?;
        let &[low, _] = self.f.args(load) else { return None };
        let user = self.user_word(low)?.checked_sub(self.opts.user_sgpr_base)?;
        let dword = u32::try_from(offset - 4 * at).ok()? / 4;
        self.opts.table_views.iter().find(|r| u32::from(r.user_data) == user && r.table_offset_dwords == dword)
    }

    fn table_part(&self, word: V) -> Option<(V, i32)> {
        let mut part = word;
        while matches!(self.f.op(part), Op::And | Op::Or) {
            part = self.f.args(part)[0];
        }
        if self.f.op(part) == Op::IMul {
            return self.f.args(part).iter().find_map(|&factor| self.held(factor));
        }
        self.held(part)
    }

    fn whole_descriptor(&mut self, words: &[V; 4]) {
        let Some((first, start)) = self.held(words[0]) else { return };
        let mut loads = vec![first];
        for (k, &word) in words.iter().enumerate().skip(1) {
            match self.table_part(word) {
                Some((load, at)) if at == start + 4 * k as i32 && self.f.args(load) == self.f.args(first) => loads.push(load),
                None if k == 3 && self.f.constant(word).is_some() => {}
                _ => return,
            }
        }
        for load in loads {
            if let Op::Title { dwords, offset, .. } = self.f.op(load)
                && (offset - start) % 16 == 0
            {
                self.f.insts[load.0 as usize].op = Op::Title { dwords, offset, wide: dwords.is_power_of_two() };
            }
        }
    }

    fn whole_units(&self, records: V, unit: u32) -> bool {
        if self.f.zeros(records, 6) & (unit - 1) == unit - 1 {
            return true;
        }
        if self.f.op(records) != Op::IMul {
            return false;
        }
        self.f.args(records).iter().any(|&step| {
            let field = if self.f.op(step) == Op::UMax && self.f.is(self.f.args(step)[1], 1) { self.f.args(step)[0] } else { step };
            let &[high, from, width] = self.f.args(field) else { return false };
            self.f.op(field) == Op::UBits
                && self.f.is(from, 16)
                && self.f.is(width, 14)
                && self.declared(high, 1).and_then(record_bytes).is_some_and(|bytes| bytes.is_multiple_of(unit))
        })
    }

    fn one_row(&self, view: &View, byte: Byte, bytes: u32) -> bool {
        self.opts.target.tunes(RECORD_STEPS)
            && view.stride.is_none()
            && view.step == ROW
            && byte.fixed % ROW + bytes <= ROW
            && byte.more.is_none_or(|m| self.f.zeros(m, 8) & (ROW - 1) == ROW - 1)
            && self.whole_units(view.words[2], ROW)
    }

    fn whole_span(&self, view: &View, byte: Byte) -> u32 {
        let low = byte.more.map_or(4, |m| self.f.zeros(m, 8).trailing_ones());
        let step = 1u32 << view.step.trailing_zeros().min(low).clamp(2, 4);
        let ends = |unit: u32| match view.stride {
            Some(stride) if stride != 0 => stride.is_multiple_of(unit),
            _ => self.whole_units(view.words[2], unit),
        };
        [16, 8].into_iter().find(|&unit| unit <= step && ends(unit)).unwrap_or(4)
    }

    fn record_step(&self, view: &View, index: Option<V>, byte: Byte, dwords: u8) -> u8 {
        let most = u32::from(dwords).next_power_of_two().trailing_zeros() + 2;
        let row = match index {
            Some(_) if view.stride != Some(0) => view.stride.map_or(2, u32::trailing_zeros),
            _ => 4,
        };
        let low = byte.more.map_or(4, |m| self.f.zeros(m, 8).trailing_ones());
        let known = view.step.trailing_zeros().min(row).min(low).min(byte.fixed.trailing_zeros());
        1 << known.clamp(2, most.min(4))
    }

    fn leans_on(&self, v: V, on: V) -> bool {
        let mut stack = vec![v];
        let mut seen = HashSet::default();
        while let Some(v) = stack.pop() {
            if v == on || self.f.op(v) == Op::Phi && self.f.args(v).is_empty() {
                return true;
            }
            if seen.insert(v) {
                stack.extend(self.f.args(v).iter().copied());
            }
        }
        false
    }

    fn end_vertices(&mut self, view: &mut View) -> Done {
        if !self.opts.vertex_buffer_extents.0 || self.opts.stage != ShaderStage::Vertex {
            return Ok(());
        }
        let base = self.opts.user_sgpr_base;
        let [low, high] = [base, base + 1].map(|word| self.f.u(Op::Push(word as u8), &[]));
        let slot = match view.slot {
            Some(slot) if slot.lo == low => slot,
            slot => {
                let from = slot.map_or(view.words.to_vec(), |slot| [slot.lo, slot.hi].into_iter().chain(slot.more).collect());
                if from.into_iter().any(|v| self.leans_on(v, low)) {
                    return refuse("a vertex buffer chosen at run time");
                }
                return Ok(());
            }
        };
        let mut hi = slot.hi;
        while matches!(self.f.op(hi), Op::And | Op::UBits) {
            hi = self.f.args(hi)[0];
        }
        let table = 16 * VERTEX_TABLE_ENTRIES as i32;
        if hi != high || slot.more.is_some() || !(0..table).contains(&slot.offset) || slot.offset % 16 != 0 {
            return refuse("a vertex buffer chosen at run time");
        }
        view.end = Some(self.title(Slot { offset: table + slot.offset / 4, ..slot }, 1)[0]);
        view.root = None;
        Ok(())
    }

    fn cut(&mut self, view: &View, index: Option<V>, offset: V, bytes: u32, word: V) -> V {
        let (Some(end), Some(index)) = (view.end, index) else { return word };
        let stride = self.view_stride(view);
        let at = self.f.u(Op::IMul, &[index, stride]);
        let at = self.f.u(Op::IAdd, &[at, offset]);
        let last = self.f.word(bytes - 1);
        let most = self.f.u(Op::UMax, &[end, last]);
        let most = self.f.u(Op::ISub, &[most, last]);
        let fits = self.f.b(Op::UCmp(Cmp::Lt), &[at, most]);
        let zero = self.f.word(0);
        self.f.select(fits, word, zero)
    }

    fn low_byte(&mut self, view: &View, index: Option<V>, byte: V) -> V {
        let rows = view.root.is_none() && view.stride.is_none_or(|stride| !stride.is_multiple_of(4));
        let Some(index) = index.filter(|_| rows) else { return byte };
        let stride = self.view_stride(view);
        let at = self.f.u(Op::IMul, &[index, stride]);
        self.f.u(Op::IAdd, &[at, byte])
    }

    fn view_stride(&mut self, view: &View) -> V {
        if let Some(stride) = view.stride {
            return self.f.word(stride);
        }
        let (at, n) = (self.f.word(16), self.f.word(14));
        self.f.u(Op::UBits, &[view.words[1], at, n])
    }

    fn grain(&self, view: &View) -> u32 {
        match view.stride {
            _ if view.constant => ROW,
            Some(stride) if stride != 0 => 1 << stride.trailing_zeros().min(4),
            _ => 4,
        }
    }

    fn alignment(&self, view: &View, more: Option<V>, fixed: u32, dwords: u8) -> u8 {
        let most = u32::from(dwords).next_power_of_two().trailing_zeros() + 2;
        let low = more.map_or(4, |m| self.f.zeros(m, 6).trailing_ones());
        let base = if self.opts.target.tunes(21) {
            (self.f.zeros(view.words[0], 6) | 3).trailing_ones()
        } else {
            self.grain(view).trailing_zeros()
        };
        let base = base.max(view.step.trailing_zeros());
        let known = base.min(low).min(fixed.trailing_zeros());
        1 << known.clamp(2, most.min(4))
    }

    fn view_base(&mut self, view: &View) -> V {
        if view.step == 4 {
            return self.base_from(view.words[0], view);
        }
        let mask = self.f.word(!(view.step - 1));
        let lo = self.f.u(Op::And, &[view.words[0], mask]);
        self.base_from(lo, view)
    }

    fn scalar_base(&mut self, view: &View) -> V {
        let grain = if view.constant || self.opts.target.tunes(21) { 4 } else { self.grain(view) };
        let mask = self.f.word(!(grain.max(view.step) - 1));
        let lo = self.f.u(Op::And, &[view.words[0], mask]);
        self.base_from(lo, view)
    }

    fn base_from(&mut self, lo: V, view: &View) -> V {
        let mask = self.f.word(0xffff);
        let hi = self.f.u(Op::And, &[view.words[1], mask]);
        self.f.pure(Op::Join64, Ty::U64, &[lo, hi])
    }

    pub fn address(&mut self, base: V, offset: V) -> V {
        if self.f.is(offset, 0) {
            return base;
        }
        if self.f.op(base) == Op::Join64 && self.f.args(base).iter().all(|&w| self.f.is(w, 0)) && self.f.constant(offset).is_some() {
            let zero = self.f.word(0);
            return self.f.pure(Op::Join64, Ty::U64, &[offset, zero]);
        }
        self.f.pure(Op::Add64, Ty::U64, &[base, offset])
    }

    fn whole_steps(&mut self, at: V, unit: u32) -> V {
        if self.f.zeros(at, 8) & (unit - 1) == unit - 1 {
            return at;
        }
        let mask = self.f.word(!(unit - 1));
        self.f.u(Op::And, &[at, mask])
    }

    fn whole_byte(&mut self, byte: Byte, unit: u32) -> Byte {
        match byte {
            Byte { more: None, fixed } => Byte { more: None, fixed: fixed & !(unit - 1) },
            Byte { more: Some(more), fixed } if fixed.is_multiple_of(unit) => Byte { more: Some(self.whole_steps(more, unit)), fixed },
            _ => {
                let at = self.sum(byte);
                Byte { more: Some(self.whole_steps(at, unit)), fixed: 0 }
            }
        }
    }

    fn reach(&mut self, view: &View, index: Option<V>, byte: Byte, bytes: u32, unit: u32) -> Reach {
        if let Some(root) = view.root
            && matches!(root.source, Source::Buffer { .. })
        {
            return Reach::Root(root);
        }
        let Some(index) = index.filter(|_| view.stride != Some(0)) else {
            let byte = self.whole_byte(byte, unit);
            let inside = self.inside(view, byte.more, byte.fixed, bytes);
            let base = self.view_base(view);
            let start = byte.more.map_or(base, |m| self.address(base, m));
            return Reach::Address { start, fixed: byte.fixed, inside };
        };
        let stride = self.view_stride(view);
        let at = self.f.u(Op::IMul, &[index, stride]);
        let at = byte.more.map_or(at, |m| self.f.u(Op::IAdd, &[at, m]));
        let (at, fixed) = if byte.fixed.is_multiple_of(unit) {
            (at, byte.fixed)
        } else {
            let fixed = self.f.word(byte.fixed);
            (self.f.u(Op::IAdd, &[at, fixed]), 0)
        };
        let at = self.whole_steps(at, unit);
        let inside = self.f.b(Op::UCmp(Cmp::Lt), &[index, view.words[2]]);
        let base = self.view_base(view);
        Reach::Address { start: self.address(base, at), fixed, inside }
    }

    fn code_word(&mut self, byte: u32) -> V {
        let at = byte as usize;
        let word = self.code.get(at..at + 4).map_or(0, |w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]));
        self.f.word(word)
    }

    fn settled(&mut self, words: Vec<V>) -> Vec<V> {
        if self.f.op(words[1]) != Op::Phi {
            return words;
        }
        let spot = (self.piece, self.offset);
        let Some(own) = self.own.get(&spot).cloned() else {
            self.asked.push((spot, words.clone()));
            return words;
        };
        words.into_iter().zip(own).map(|(v, bits)| bits.map_or(v, |bits| self.f.word(bits))).collect()
    }

    pub fn own_views(&mut self) -> Own {
        let asked = std::mem::take(&mut self.asked);
        let mut all = Own::default();
        if asked.is_empty() || !self.f.insts.iter().any(|inst| inst.op == Op::Const(CODE_HIGH)) {
            return all;
        }
        let bits = super::pass::settled(&self.f);
        for (spot, words) in asked {
            let known: Vec<Option<u32>> = words.iter().map(|v| bits[v.0 as usize]).collect();
            let held = all.entry(spot).or_insert_with(|| known.clone());
            if *held != known {
                held.clear();
            }
        }
        all.retain(|_, known| known.get(1).copied().flatten().is_some_and(|high| high & 0xffff == CODE_HIGH));
        all
    }

    fn code_view(&mut self, view: &View) -> Result<Option<u32>, Refused> {
        let (Some(at), Some(high)) = (self.f.constant(view.words[0]), self.f.constant(view.words[1])) else {
            if self.from_code(view.words[1], 4, true) {
                return refuse("a view over the program at an address chosen at run time");
            }
            return Ok(None);
        };
        if high & 0xffff != CODE_HIGH {
            return Ok(None);
        }
        if high >> 16 != 0 || !at.is_multiple_of(4) {
            return refuse("a view over the program in steps");
        }
        Ok(Some(at))
    }

    fn code_words(&mut self, at: u32, view: &View, byte: Byte, dwords: u8, width: u32) -> Result<Vec<V>, Refused> {
        let Some(bytes) = self.f.constant(view.words[2]) else { return refuse("a table of the program with no known end") };
        let bytes = bytes.min((self.code.len() as u32).saturating_sub(at));
        let zero = self.f.word(0);
        if bytes.saturating_sub(byte.fixed) < width {
            return Ok(vec![zero; usize::from(dwords)]);
        }
        let Some(moving) = byte.more else {
            let left = bytes - byte.fixed;
            return Ok((0..u32::from(dwords))
                .map(|k| {
                    if 4 * k + width > left {
                        return zero;
                    }
                    let pos = at + byte.fixed + 4 * k;
                    if width == 4 {
                        return self.code_word(pos);
                    }
                    let mut word = [0; 4];
                    word[..width as usize].copy_from_slice(&self.code[pos as usize..(pos + width) as usize]);
                    self.f.word(u32::from_le_bytes(word))
                })
                .collect());
        };
        let (moving, fixed) = if byte.fixed.is_multiple_of(4) { (moving, byte.fixed) } else { (self.sum(byte), 0) };
        let (two, first) = (self.f.word(2), self.f.word(fixed / 4));
        let row = self.f.u(Op::Shr, &[moving, two]);
        let index = self.f.u(Op::IAdd, &[row, first]);
        let shift = if self.whole_words(moving, 4) {
            None
        } else {
            let three = self.f.word(3);
            let within = self.f.u(Op::And, &[moving, three]);
            Some(self.f.u(Op::Shl, &[within, three]))
        };
        let take = dwords + u8::from(shift.is_some() && width > 1);
        let count = bytes.div_ceil(4);
        let count = if bytes <= MOST_CONSTANT_BYTES { count } else { count.min(self.f.most(index, 6).saturating_add(u32::from(take))) };
        let words = self.code_table(at / 4, count, index, take)?;
        Ok((0..usize::from(dwords))
            .map(|k| {
                let word = match shift {
                    Some(n) if width == 1 => self.f.u(Op::Shr, &[words[k], n]),
                    Some(n) => self.shift64(Op::Shr64, [words[k], words[k + 1]], n)[0],
                    None => words[k],
                };
                if shift.is_none() && bytes.is_multiple_of(4) {
                    return word;
                }
                let limit = self.f.word((bytes - fixed).saturating_sub(4 * k as u32 + width - 1));
                let fits = self.f.b(Op::UCmp(Cmp::Lt), &[moving, limit]);
                self.f.select(fits, word, zero)
            })
            .collect())
    }

    fn code_table(&mut self, at: u32, count: u32, index: V, dwords: u8) -> Result<Vec<V>, Refused> {
        let zero = self.f.word(0);
        if count == 0 {
            return Ok(vec![zero; usize::from(dwords)]);
        }
        if count > MOST_CONSTANT_BYTES / 4 {
            return refuse("a table of the program past 64 KiB");
        }
        let op = Op::Table { at, count: count as u16 };
        let (last, end) = (self.f.word(count - 1), self.f.word(count));
        Ok((0..u32::from(dwords))
            .map(|k| {
                let more = self.f.word(k);
                let place = self.f.u(Op::IAdd, &[index, more]);
                if self.f.most(place, 6) < count {
                    return self.f.u(op, &[place]);
                }
                let held = self.f.u(Op::UMin, &[place, last]);
                let word = self.f.u(op, &[held]);
                let inside = self.f.b(Op::UCmp(Cmp::Lt), &[place, end]);
                self.f.select(inside, word, zero)
            })
            .collect())
    }

    fn from_code(&self, high: V, depth: u32, every: bool) -> bool {
        if let Some(bits) = self.f.constant(high) {
            return bits == CODE_HIGH;
        }
        let of = self.f.args(high);
        let part = |k: usize| self.from_code(of[k], depth - 1, every);
        depth != 0
            && match self.f.op(high) {
                Op::IAdd | Op::Or => part(0) || part(1),
                Op::First => part(0),
                Op::Select if every => part(1) && part(2),
                Op::Select => part(1) || part(2),
                _ => false,
            }
    }

    fn table_start(&self, at: V) -> Option<u32> {
        let of = self.f.args(at);
        match self.f.op(at) {
            Op::IAdd => {
                let fixed = self.f.constant(of[1])?;
                let first = if self.f.op(of[0]) == Op::First { self.table_start(of[0]).unwrap_or(0) } else { 0 };
                Some(first.wrapping_add(fixed))
            }
            Op::And if self.f.is(of[1], !3) => self.table_start(of[0]).map(|start| start & !3),
            Op::First => self.table_start(of[0]),
            _ => None,
        }
    }

    fn whole_words(&self, bytes: V, depth: u32) -> bool {
        let of = self.f.args(bytes);
        match self.f.op(bytes) {
            Op::Low64 => self.f.op(of[0]) == Op::Shl64 && self.f.constant(self.f.args(of[0])[1]).is_some_and(|n| n >= 2),
            Op::IAdd if depth != 0 => of.iter().all(|&part| self.whole_words(part, depth - 1)),
            _ => self.f.zeros(bytes, 6) & 3 == 3,
        }
    }

    fn own_address(&mut self, low: V, more: Option<V>, offset: u32) -> V {
        let fixed = self.f.word(offset);
        let at = self.f.u(Op::IAdd, &[low, fixed]);
        more.map_or(at, |more| self.f.u(Op::IAdd, &[at, more]))
    }

    fn where_it_loads(&mut self, v: V) -> V {
        let exec = self.exec();
        if self.f.constant(exec).is_some() { v } else { self.under_exec(exec, v) }
    }

    fn own_words(&mut self, pair: [V; 2], more: Option<V>, offset: u32, dwords: u8, scalar: bool) -> Result<Vec<V>, Refused> {
        let [low, high] = pair;
        let (from, step) = if scalar {
            let mask = self.f.word(!3);
            let mut aligned = |v| if self.whole_words(v, 4) { v } else { self.f.u(Op::And, &[v, mask]) };
            (aligned(low), more.map(aligned))
        } else {
            (low, more)
        };
        let at = self.own_address(from, step, offset);
        if self.f.is(high, CODE_HIGH)
            && let Some(at) = self.f.constant(at)
        {
            if !at.is_multiple_of(4) {
                return refuse("a word of the program read at any byte");
            }
            return Ok((0..u32::from(dwords)).map(|k| self.code_word(at.saturating_add(4 * k))).collect());
        }
        let size = self.code.len() as u32;
        let given = self.own_address(low, more, offset);
        let start = self.table_start(given).map(|start| if scalar { start & !3 } else { start });
        let Some(start) = start.filter(|&start| start.is_multiple_of(4) && start < size) else {
            return refuse("a table of the program with no known start");
        };
        let known = self.f.word(start);
        let moving = self.f.u(Op::ISub, &[at, known]);
        let moving = self.where_it_loads(moving);
        if !scalar && !self.whole_words(moving, 4) {
            return refuse("a word of the program read at any byte");
        }
        let before = if self.f.most(moving, 6) < size { 0 } else { start.min(BEFORE_TABLE) };
        let (back, two) = (self.f.word(before), self.f.word(2));
        let moving = self.f.u(Op::IAdd, &[moving, back]);
        let index = self.f.u(Op::Shr, &[moving, two]);
        let start = start - before;
        let count = ((size - start) / 4).min(self.f.most(index, 6).saturating_add(u32::from(dwords)));
        let words = self.code_table(start / 4, count, index, dwords)?;
        let (own, zero) = (self.f.word(CODE_HIGH), self.f.word(0));
        let own = self.f.b(Op::UCmp(Cmp::Eq), &[high, own]);
        Ok(words.into_iter().map(|word| self.f.select(own, word, zero)).collect())
    }

    fn load_words(&mut self, view: &View, index: Option<V>, byte: Byte, dwords: u8, split: bool) -> Result<Vec<V>, Refused> {
        if let Some(at) = self.code_view(view)? {
            let offset = self.sum(byte);
            let offset = self.whole_steps(offset, 4);
            return self.code_words(at, view, self.apart(offset), dwords, 4);
        }
        let byte = if split { self.whole_byte(byte, 4) } else { byte };
        let span = if split && self.opts.target.tunes(RECORD_STEPS) { self.whole_span(view, byte) } else { 4 };
        let piece = |at: u32, left: u8| {
            if !split {
                dwords
            } else if left >= 4 && span == 16 && at.is_multiple_of(16) {
                4
            } else if left >= 2 && span >= 8 && at.is_multiple_of(8) {
                2
            } else {
                1
            }
        };
        let bytes = 4 * u32::from(piece(byte.fixed, dwords));
        let load = match self.reach(view, index, byte, bytes, 4) {
            Reach::Root(root) => {
                let index = index.unwrap_or_else(|| self.f.word(0));
                let offset = self.sum(byte);
                let offset = self.whole_steps(offset, 4);
                self.f.pure(
                    Op::Root { binding: root.binding, lanes: 1, dwords },
                    Ty::Words(dwords),
                    &[index, offset],
                )
            }
            Reach::Address { start, fixed, inside } => {
                let mut words = Vec::with_capacity(usize::from(dwords));
                while words.len() < usize::from(dwords) {
                    let first = words.len() as u8;
                    let offset = fixed + 4 * u32::from(first);
                    let width = piece(offset, dwords - first);
                    let align = if split { 4 * width } else { self.record_step(view, index, byte, width) };
                    let op = Op::Memory { dwords: width, align, coherent: self.coherent, fixed: false };
                    let fits = if first == 0 { inside } else { self.inside(view, byte.more, offset, 4 * u32::from(width)) };
                    let (at, fits) = self.kept(start, offset, fits);
                    let load = self.look(op, Ty::Words(width), &[at, fits]);
                    words.extend((0..width).map(|j| self.f.part(load, j)));
                }
                return Ok(words);
            }
        };
        Ok((0..dwords).map(|k| self.f.part(load, k)).collect())
    }

    fn texel(&mut self, view: &View, index: V) -> Result<[V; 3], Refused> {
        let words = match view.slot {
            Some(slot) => {
                let words = self.title(Slot { offset: slot.offset + 16, ..slot }, 4);
                self.descriptor(&words);
                words
            }
            None => (0..4).map(|k| self.f.u(Op::Cell(k), &view.words)).collect(),
        };
        let at = self.f.u(Op::IAdd, &[words[1], index]);
        let inside = self.f.b(Op::UCmp(Cmp::Lt), &[index, words[2]]);
        let none = self.f.word(u32::MAX);
        Ok([words[0], self.f.select(inside, at, none), inside])
    }

    fn texel_alpha(&mut self, view: &View, whole: Option<Whole>, inside: V, alpha: V) -> V {
        let (start, bits, one) = (self.f.word(9), self.f.word(3), self.f.word(1));
        let selector = self.f.u(Op::UBits, &[view.words[3], start, bits]);
        let explicit = self.f.b(Op::UCmp(Cmp::Eq), &[selector, one]);
        let whole = whole.unwrap_or_else(|| self.whole_cells(view));
        let (float, zero) = (self.f.float(1.0), self.f.word(0));
        let unit = self.f.select(whole.any, one, float);
        let outside = self.f.select(explicit, unit, zero);
        self.f.select(inside, alpha, outside)
    }

    pub fn buffer(&mut self, inst: &Instruction, name: &str, fields: &Fields) -> Done {
        let Fields::Buffer { data, addr, rsrc, soffset, offset, offen, idxen, format, lds, tfe, cache } = fields else {
            unreachable!()
        };
        if name.ends_with("_inv") {
            return Ok(());
        }
        if *lds || *tfe {
            return refuse("a buffer access to group memory or with a status word");
        }
        let words = self.words(rsrc)?;
        let words = self.settled(words);
        let mut view = self.view(inst.offset, &[words[0], words[1], words[2], words[3]]);
        let Operand::Vector { reg: at, .. } = *addr else { return refuse("a buffer address in scalars") };
        let index = idxen.then(|| {
            let index = self.seen(Reg::Word(at));
            self.reached(index)
        });
        if *idxen {
            self.end_vertices(&mut view)?;
        }
        let mut place = Byte { more: None, fixed: u32::from(*offset) };
        if *offen {
            let more = self.seen(Reg::Word(at.wrapping_add(u8::from(*idxen))));
            place.more = Some(self.reached(more));
        }
        let more = self.scalar32(soffset)?;
        match self.f.constant(more) {
            Some(k) if k < MOST_FIXED - 4096 => place.fixed += k,
            _ => place.more = Some(place.more.map_or(more, |m| self.f.u(Op::IAdd, &[m, more]))),
        }
        if let Some(more) = place.more {
            let own = self.apart(more);
            if own.fixed + place.fixed < MOST_FIXED {
                place = self.unturned(Byte { more: own.more, fixed: own.fixed + place.fixed });
            }
        }
        let byte = self.sum(place);
        let Some(data) = data else { return refuse("a buffer access with no data") };
        let Operand::Vector { reg, .. } = *data else { return refuse("buffer data in scalars") };
        if let Some(op) = name.strip_prefix("buffer_atomic_") {
            let Some(op) = atomic(op) else { return Err(Refused(format!("{name} is not translated"))) };
            return self.buffer_atomic(&view, op, index, place, reg, cache.glc);
        }
        let typed = name.contains("_format_");
        if typed {
            return self.typed(&view, name, index, place, reg, *format);
        }
        let store = name.starts_with("buffer_store_");
        let narrow = match name {
            "buffer_load_ubyte" | "buffer_store_byte" => Some((8, false)),
            "buffer_load_sbyte" => Some((8, true)),
            "buffer_load_ushort" | "buffer_store_short" => Some((16, false)),
            "buffer_load_sshort" => Some((16, true)),
            _ => None,
        };
        if let Some((bits, signed)) = narrow {
            if store {
                let value = self.seen(Reg::Word(reg));
                return self.store_view(&view, index, place, (bits / 8) as u8, &[value]);
            }
            if let Some(at) = self.code_view(&view)? {
                let word = self.code_words(at, &view, self.apart(byte), 1, bits / 8)?[0];
                let (zero, n) = (self.f.word(0), self.f.word(bits));
                let value = self.f.u(if signed { Op::SBits } else { Op::UBits }, &[word, zero, n]);
                self.write(reg, value);
                return Ok(());
            }
            let three = self.f.word(3);
            let low = self.low_byte(&view, index, byte);
            let within = self.f.u(Op::And, &[low, three]);
            let word = self.load_words(&view, index, place, 1, false)?[0];
            let word = self.cut(&view, index, byte, bits / 8, word);
            let shift = self.f.u(Op::Shl, &[within, three]);
            let n = self.f.word(bits);
            let v = self.f.u(if signed { Op::SBits } else { Op::UBits }, &[word, shift, n]);
            self.write(reg, v);
            return Ok(());
        }
        let dwords = dword_count(name);
        if store {
            let values: Vec<V> = (0..dwords).map(|k| self.seen(Reg::Word(reg.wrapping_add(k)))).collect();
            return self.store_view(&view, index, place, 4, &values);
        }
        if !name.starts_with("buffer_load_dword") {
            return Err(Refused(format!("{name} is not translated")));
        }
        let bytes = 4 * u32::from(dwords);
        let split = dwords > 1
            && view.root.is_none()
            && !self.one_row(&view, place, bytes)
            && index.is_none_or(|_| view.stride == Some(0))
            && view.stride.filter(|&s| s != 0).is_none_or(|stride| {
                let step = place.more.map_or(stride, |m| {
                    1u32 << self.f.zeros(m, 6).trailing_ones().min(stride.trailing_zeros())
                });
                step - place.fixed % step < bytes
            });
        let words = self.load_words(&view, index, place, dwords, split)?;
        for (k, v) in words.into_iter().enumerate() {
            let v = self.cut(&view, index, byte, 4 * k as u32 + 4, v);
            let v = if dwords == 1 && *offen && !*idxen { self.sun_bias(at, *offset, v) } else { v };
            self.write(reg.wrapping_add(k as u8), v);
        }
        Ok(())
    }

    fn store_view(&mut self, view: &View, index: Option<V>, byte: Byte, unit: u8, values: &[V]) -> Done {
        let own = View { words: view.words, slot: view.slot, root: None, stride: view.stride, end: None, constant: view.constant, step: view.step };
        let Reach::Address { start, fixed, inside } = self.reach(&own, index, byte, u32::from(unit) * values.len() as u32, u32::from(unit)) else {
            unreachable!()
        };
        let fixed = self.f.word(fixed);
        let at = self.address(start, fixed);
        let op = Op::StoreMemory { unit, coherent: self.coherent };
        let yes = self.f.yes(true);
        let (held, inside) = if super::module(self.opts) { (yes, inside) } else { (inside, yes) };
        let mut args = vec![at, inside];
        args.extend(values);
        self.effect_where(held, op, Ty::None, &args);
        Ok(())
    }

    fn buffer_atomic(&mut self, view: &View, op: Atomic, index: Option<V>, byte: Byte, reg: u8, returns: bool) -> Done {
        let own = View { words: view.words, slot: view.slot, root: None, stride: view.stride, end: None, constant: view.constant, step: view.step };
        let Reach::Address { start, fixed, inside } = self.reach(&own, index, byte, 4, 4) else { unreachable!() };
        let fixed = self.f.word(fixed);
        let at = self.address(start, fixed);
        let yes = self.f.yes(true);
        let mut args = vec![at, yes, self.read(Reg::Word(reg))];
        if op == Atomic::CmpSwap {
            args.push(self.read(Reg::Word(reg.wrapping_add(1))));
        }
        let v = self.effect_where(inside, Op::BufferAtomic(op), Ty::U32, &args);
        if returns {
            let zero = self.f.word(0);
            let v = self.f.select(inside, v, zero);
            self.write(reg, v);
        }
        Ok(())
    }

    fn typed(&mut self, view: &View, name: &str, index: Option<V>, place: Byte, reg: u8, format: Option<u8>) -> Done {
        let half = name.contains("_d16_");
        if name.contains("_d16_hi") || half && format.is_some() {
            return Err(Refused(format!("{name} is not translated")));
        }
        let chans = match name.rsplit('_').next() {
            Some("x") => 1u8,
            Some("xy") => 2,
            Some("xyz") => 3,
            Some("xyzw") => 4,
            _ => return Err(Refused(format!("{name} is not translated"))),
        };
        let store = name.contains("_store_");
        if let Some(format) = format {
            if store {
                return refuse("a store with its own format");
            }
            return self.formatted(view, index, place, reg, chans, format);
        }
        if view.end.is_some() {
            return refuse("a vertex buffer read by the format of its view");
        }
        if place.more.is_some() || place.fixed != 0 {
            return refuse("a typed buffer read at bytes");
        }
        let index = index.unwrap_or_else(|| self.f.word(0));
        let [place, at, inside] = self.texel(view, index)?;
        let whole = half.then(|| self.whole_cells(view));
        if store {
            let mut args = vec![place, at];
            for k in 0..4 {
                let v = if k >= chans {
                    self.f.float(0.0)
                } else if let Some(whole) = whole {
                    let r = reg.wrapping_add(k / 2);
                    let h = self.read(if k % 2 == 1 { Reg::High(r) } else { Reg::Low(r) });
                    self.widen_half(h, whole)
                } else {
                    let w = self.read(Reg::Word(reg.wrapping_add(k)));
                    self.f.cast(w, Ty::F32)
                };
                args.push(v);
            }
            self.effect(Op::StoreTyped { chans, coherent: self.coherent }, Ty::None, &args);
            return Ok(());
        }
        let coherent = self.coherent;
        let stored = coherent || self.shown(&view.words) == Some(ResourceType::Uav);
        let v = self.look(Op::Typed { stored, coherent }, Ty::Floats(4), &[place, at]);
        for k in 0..chans {
            let mut w = self.f.part(v, k);
            if k == 3 && self.opts.target.nvk_ir && super::mesh::geometry(self.opts) {
                w = self.texel_alpha(view, whole, inside, w);
            }
            if let Some(whole) = whole {
                let h = self.narrow_half(w, whole);
                self.write_half(reg.wrapping_add(k / 2), k % 2 == 1, h);
            } else {
                self.write(reg.wrapping_add(k), w);
            }
        }
        Ok(())
    }

    fn normalized(&mut self, x: V, bits: u32) -> V {
        let limit = ((1u32 << bits) - 1) as f32;
        if !self.exact_halves() || bits == 1 {
            let scale = self.f.float(1.0 / limit);
            return self.f.f(Op::FMul, &[x, scale]);
        }
        let place = (1u32 << (f32::MANTISSA_DIGITS / bits * bits)) as f32;
        let high = self.f.float((place - 1.0) / limit / place);
        let low = self.f.float(1.0 / limit / place);
        let was = std::mem::replace(&mut self.f.exact, true);
        let main = self.f.f(Op::FMul, &[x, high]);
        let value = self.f.f(Op::Fma, &[x, low, main]);
        self.f.exact = was;
        value
    }

    fn formatted(&mut self, view: &View, index: Option<V>, place: Byte, reg: u8, chans: u8, format: u8) -> Done {
        let offset = self.sum(place);
        let (fields, first): (&[u32], u8) = match format {
            1..=6 => (&[8], 1),
            7..=13 => (&[16], 7),
            14..=19 => (&[8, 8], 14),
            20..=22 => (&[32], 16),
            36 => (&[11, 11, 10], 30),
            23..=29 => (&[16, 16], 23),
            50..=55 => (&[10, 10, 10, 2], 50),
            56..=61 => (&[8, 8, 8, 8], 56),
            62..=64 => (&[32, 32], 58),
            65..=71 => (&[16, 16, 16, 16], 65),
            72..=74 => (&[32, 32, 32], 68),
            75..=77 => (&[32, 32, 32, 32], 71),
            _ => return Err(Refused(format!("a load with its own format {format}"))),
        };
        let kind = format - first;
        let bits: u32 = fields.iter().sum();
        let words = bits.div_ceil(32) as u8;
        let mut within = None;
        if bits < 32 {
            let three = self.f.word(3);
            let low = self.low_byte(view, index, offset);
            let low = self.f.u(Op::And, &[low, three]);
            within = Some(self.f.u(Op::Shl, &[low, three]));
        }
        let mut loaded = self.load_words(view, index, place, words, false)?;
        for word in &mut loaded {
            *word = self.cut(view, index, offset, bits / 8, *word);
        }
        if let Some(shift) = within {
            loaded[0] = self.f.u(Op::Shr, &[loaded[0], shift]);
        }
        let real = kind < 4 || kind == 6;
        let mut at = 0;
        for k in 0..chans {
            let v = match fields.get(usize::from(k)) {
                None => self.f.word(match (k, real) {
                    (3, true) => 0x3f80_0000,
                    (3, false) => 1,
                    _ => 0,
                }),
                Some(32) => loaded[usize::from(k)],
                Some(&n) => {
                    let word = loaded[(at / 32) as usize];
                    let low = at % 32;
                    if kind == 6 {
                        let (word, low) = if n == 16 {
                            (word, low)
                        } else {
                            let (from, count, up) = (self.f.word(low), self.f.word(n), self.f.word(15 - n));
                            let raw = self.f.u(Op::UBits, &[word, from, count]);
                            (self.f.u(Op::Shl, &[raw, up]), 0)
                        };
                        let h = self.f.pure(Op::HalfOf((low / 16) as u8), Ty::Half, &[word]);
                        let f = self.f.cast(h, Ty::F32);
                        self.f.cast(f, Ty::U32)
                    } else {
                        let signed = matches!(kind, 1 | 3 | 5);
                        let (from, count) = (self.f.word(low), self.f.word(n));
                        let raw = self.f.u(if signed { Op::SBits } else { Op::UBits }, &[word, from, count]);
                        if kind >= 4 {
                            raw
                        } else {
                            let x = self.f.f(if signed { Op::SToF } else { Op::UToF }, &[raw]);
                            let x = match kind {
                                0 => self.normalized(x, n),
                                1 => {
                                    let low = self.f.float(-1.0);
                                    let x = self.normalized(x, n - 1);
                                    self.f.f(Op::FMax, &[x, low])
                                }
                                _ => x,
                            };
                            self.f.cast(x, Ty::U32)
                        }
                    }
                }
            };
            at += fields.get(usize::from(k)).copied().unwrap_or(0);
            self.write(reg.wrapping_add(k), v);
        }
        Ok(())
    }

    pub fn flat(&mut self, name: &str, fields: &Fields) -> Done {
        let Fields::Flat { dst, addr, data, saddr, offset, .. } = fields else { unreachable!() };
        if !name.starts_with("global_") {
            return Err(Refused(format!("{name} is not translated")));
        }
        let addr = match addr {
            Some(a) => self.words(a)?,
            None => Vec::new(),
        };
        let (pair, more) = match saddr {
            Some(Operand::Scalar { code: NULL, .. }) | None => ([addr[0], addr[1]], None),
            Some(s) => {
                let base = self.words(s)?;
                ([base[0], base[1]], addr.first().copied())
            }
        };
        let own = self.settled(pair.to_vec());
        let pair = [own[0], own[1]];
        if self.from_code(pair[1], 4, false) {
            let own = pair.map(|v| self.where_it_loads(v));
            if self.from_code(own[1], 4, true) {
                if !name.starts_with("global_load_dword") {
                    return refuse("a write or a part of a word inside the program");
                }
                let values = self.own_words(own, more, i32::from(*offset) as u32, dword_count(name), false)?;
                if let Some(dst) = dst {
                    self.write_words(dst, &values);
                }
                return Ok(());
            }
        }
        let base = self.f.pure(Op::Join64, Ty::U64, &pair);
        let base = more.map_or(base, |more| self.address(base, more));
        let k = self.f.word(i32::from(*offset).unsigned_abs());
        let at = if *offset < 0 {
            let lo = self.f.u(Op::Low64, &[base]);
            let hi = self.f.u(Op::High64, &[base]);
            let borrow = self.f.b(Op::Borrow, &[lo, k]);
            let lo = self.f.u(Op::ISub, &[lo, k]);
            let one = self.f.word(1);
            let prev = self.f.u(Op::ISub, &[hi, one]);
            let hi = self.f.select(borrow, prev, hi);
            self.f.pure(Op::Join64, Ty::U64, &[lo, hi])
        } else {
            self.address(base, k)
        };
        let inside = if self.still || self.runs_beside() { self.exec() } else { self.f.yes(true) };
        let dwords = dword_count(name);
        if name.starts_with("global_load_dword") {
            let Some(dst) = dst else { return Ok(()) };
            let op = Op::Memory { dwords, align: 4, coherent: self.coherent, fixed: false };
            let v = self.look(op, Ty::Words(dwords), &[at, inside]);
            let values: Vec<V> = (0..dwords).map(|k| self.f.part(v, k)).collect();
            self.write_words(dst, &values);
            return Ok(());
        }
        if name.starts_with("global_store_dword") {
            let Some(data) = data else { return Ok(()) };
            let mut args = vec![at, inside];
            args.extend(self.words(data)?);
            self.effect(Op::StoreMemory { unit: 4, coherent: self.coherent }, Ty::None, &args);
            return Ok(());
        }
        if let Some(op) = name.strip_prefix("global_atomic_").and_then(atomic) {
            let Some(data) = data else { return Ok(()) };
            let mut args = vec![at, inside];
            args.extend(self.words(data)?);
            let v = self.effect(Op::BufferAtomic(op), Ty::U32, &args);
            if let Some(dst) = dst {
                self.write_words(dst, &[v]);
            }
            return Ok(());
        }
        Err(Refused(format!("{name} is not translated")))
    }

    fn shared_at(&mut self, base: V, bytes: u32) -> V {
        let (k, two) = (self.f.word(bytes), self.f.word(2));
        let at = self.f.u(Op::IAdd, &[base, k]);
        let at = self.f.u(Op::Shr, &[at, two]);
        let held = self.opts.lds_bytes / 4;
        if self.f.most(at, 12) < held {
            return at;
        }
        let end = self.f.word(held);
        self.f.u(Op::UMin, &[at, end])
    }

    fn append(&mut self, up: bool, bytes: u32, dst: Option<&Operand>) -> Done {
        let (zero, one) = (self.f.word(0), self.f.word(1));
        let exec = self.exec();
        let each = self.f.select(exec, one, zero);
        let count = self.f.anchor(self.at, Op::Reduce(Reduce::Add), Ty::U32, &[each]);
        let before = self.f.anchor(self.at, Op::Prefix, Ty::U32, &[exec]);
        let lead = self.f.b(Op::UCmp(Cmp::Eq), &[before, zero]);
        let at = self.shared_at(zero, bytes);
        let kind = if up { Atomic::Add } else { Atomic::Sub };
        let old = self.effect_where(lead, Op::SharedAtomic(kind), Ty::U32, &[at, count]);
        let old = self.f.anchor(self.at, Op::First, Ty::U32, &[old]);
        if !self.f.is(exec, 1) {
            self.f.only_where(old, Some(exec));
        }
        if let Some(dst) = dst {
            self.write_words(dst, &[old]);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn shared_small(
        &mut self,
        base: V,
        place: u32,
        value: Option<V>,
        bits: u32,
        signed: bool,
        high: bool,
        half: bool,
        dst: Option<&Operand>,
    ) -> Done {
        let at = self.shared_at(base, place);
        let (k, three) = (self.f.word(place), self.f.word(3));
        let byte = self.f.u(Op::IAdd, &[base, k]);
        let byte = self.f.u(Op::And, &[byte, three]);
        let shift = self.f.u(Op::Shl, &[byte, three]);
        let field = self.f.word((1 << bits) - 1);
        let sixteen = self.f.word(16);
        if let Some(value) = value {
            let value = if high { self.f.u(Op::Shr, &[value, sixteen]) } else { value };
            let value = self.f.u(Op::And, &[value, field]);
            let value = self.f.u(Op::Shl, &[value, shift]);
            let hole = self.f.u(Op::Shl, &[field, shift]);
            let hole = self.f.u(Op::Not, &[hole]);
            self.effect(Op::SharedAtomic(Atomic::And), Ty::U32, &[at, hole]);
            self.effect(Op::SharedAtomic(Atomic::Or), Ty::U32, &[at, value]);
            return Ok(());
        }
        let Some(&Operand::Vector { reg, .. }) = dst else { return Ok(()) };
        let word = self.effect(Op::LoadShared, Ty::U32, &[at]);
        let n = self.f.word(bits);
        let got = self.f.u(if signed { Op::SBits } else { Op::UBits }, &[word, shift, n]);
        if !half {
            self.write(reg, got);
            return Ok(());
        }
        let old = self.read(Reg::Word(reg));
        let low = self.f.word(0xffff);
        let joined = if high {
            let up = self.f.u(Op::Shl, &[got, sixteen]);
            let rest = self.f.u(Op::And, &[old, low]);
            self.f.u(Op::Or, &[rest, up])
        } else {
            let top = self.f.word(0xffff_0000);
            let rest = self.f.u(Op::And, &[old, top]);
            let got = self.f.u(Op::And, &[got, low]);
            self.f.u(Op::Or, &[rest, got])
        };
        self.write(reg, joined);
        Ok(())
    }

    fn swizzle_source(&mut self, pattern: u32) -> V {
        let lane = self.lane();
        if pattern & 0x8000 == 0 {
            let keep = self.f.word(pattern & !(pattern >> 5) & 31);
            let flip = self.f.word(((pattern >> 5) ^ (pattern >> 10)) & 31);
            let group = self.f.u(Op::And, &[lane, keep]);
            return self.f.u(Op::Xor, &[group, flip]);
        }
        let (low, high) = (self.f.word(3), self.f.word(28));
        let group = self.f.u(Op::And, &[lane, high]);
        let index = self.f.u(Op::And, &[lane, low]);
        let shift = self.f.u(Op::IAdd, &[index, index]);
        let (choices, two) = (self.f.word(pattern & 255), self.f.word(2));
        let other = self.f.u(Op::UBits, &[choices, shift, two]);
        self.f.u(Op::Or, &[group, other])
    }

    pub fn shared(&mut self, name: &str, fields: &Fields) -> Done {
        let Fields::Ds { dst, addr, data, offset0, offset1, gds } = fields else { unreachable!() };
        if *gds {
            return refuse("global data share");
        }
        let rest = name.strip_prefix("ds_").unwrap_or(name);
        let place = u32::from(*offset0) | u32::from(*offset1) << 8;
        if matches!(rest, "swizzle_b32" | "bpermute_b32") {
            let (Some(Operand::Vector { reg, .. }), Some(addr)) = (dst, addr) else {
                return refuse("a lane exchange without its registers");
            };
            let base = self.words(addr)?[0];
            let (value, from) = if rest == "swizzle_b32" {
                (base, self.swizzle_source(place))
            } else {
                let [src] = data.as_slice() else { return refuse("a backward permute without its source") };
                let offset = self.f.word(place);
                let bytes = self.f.u(Op::IAdd, &[base, offset]);
                let (two, five) = (self.f.word(2), self.f.word(5));
                (self.words(src)?[0], self.f.u(Op::UBits, &[bytes, two, five]))
            };
            let word = self.f.anchor(self.at, Op::Shuffle, Ty::U32, &[value, from]);
            let exec = self.exec();
            let full = self.at == 0 && self.opts.stage == ShaderStage::Compute
                && self.opts.workgroup_size.iter().map(|&n| n.max(1)).product::<u32>().is_multiple_of(32);
            let got = if full && self.f.is(exec, 1) {
                word
            } else {
                let active = self.f.anchor(self.at, Op::HalfMask, Ty::U32, &[exec]);
                let one = self.f.word(1);
                let bit = self.f.u(Op::UBits, &[active, from, one]);
                let valid = self.f.b(Op::UCmp(Cmp::Eq), &[bit, one]);
                let zero = self.f.word(0);
                self.f.select(valid, word, zero)
            };
            self.write(*reg, got);
            return Ok(());
        }
        if matches!(rest, "append" | "consume") {
            return self.append(rest == "append", place, dst.as_ref());
        }
        if let (Some(addr), Some((write, bits, signed, high, half))) = (addr, small(rest)) {
            let base = self.words(addr)?[0];
            let value = if write { Some(self.words(data.first().ok_or(Refused(name.into()))?)?[0]) } else { None };
            return self.shared_small(base, place, value, bits, signed, high, half, dst.as_ref());
        }
        let narrow = ["_b8", "_b16", "_u8", "_i8", "_u16", "_i16", "_d16", "_f32", "_f64"].iter().any(|part| rest.contains(part));
        let base = match addr {
            Some(a) if !narrow => self.words(a)?[0],
            _ => return Err(Refused(format!("{name} is not translated"))),
        };
        let pair = rest.starts_with("read2") || rest.starts_with("write2");
        let size: u32 = match rest.rsplit('_').next() {
            Some("b64" | "u64" | "i64") => 2,
            Some("b96") => 3,
            Some("b128") => 4,
            _ => 1,
        };
        let scale = 4 * size * if rest.contains("st64") { 64 } else { 1 };
        let places: Vec<u32> = if pair {
            vec![u32::from(*offset0) * scale, u32::from(*offset1) * scale]
        } else {
            vec![u32::from(*offset0) | u32::from(*offset1) << 8]
        };
        let two = self.f.word(2);
        let held = self.opts.lds_bytes / 4;
        let word_at = |s: &mut Self, bytes: u32| {
            let k = s.f.word(bytes);
            let at = s.f.u(Op::IAdd, &[base, k]);
            let at = s.f.u(Op::Shr, &[at, two]);
            if s.f.most(at, 12) < held {
                return at;
            }
            let end = s.f.word(held);
            s.f.u(Op::UMin, &[at, end])
        };
        if rest.starts_with("read") && !rest.contains("addtid") {
            let mut out = Vec::new();
            for &p in &places {
                for k in 0..size {
                    let at = word_at(self, p + 4 * k);
                    out.push(self.effect(Op::LoadShared, Ty::U32, &[at]));
                }
            }
            let Some(dst) = dst else { return Ok(()) };
            self.write_words(dst, &out);
            return Ok(());
        }
        if rest.starts_with("write") && !rest.contains("addtid") {
            for (&p, d) in places.iter().zip(data) {
                let values = self.words(d)?;
                for k in 0..size {
                    let at = word_at(self, p + 4 * k);
                    self.effect(Op::StoreShared, Ty::None, &[at, values[k as usize]]);
                }
            }
            return Ok(());
        }
        let (op, returns) = match rest.split_once("_rtn_") {
            Some((op, _)) => (op, true),
            None => (rest.rsplit_once('_').map_or(rest, |x| x.0), false),
        };
        if size != 1 {
            return Err(Refused(format!("{name} is not translated")));
        }
        let unsigned = rest.ends_with("u32");
        let kind = match op {
            "add" => Atomic::Add,
            "sub" => Atomic::Sub,
            "and" => Atomic::And,
            "or" => Atomic::Or,
            "xor" => Atomic::Xor,
            "min" if unsigned => Atomic::UMin,
            "max" if unsigned => Atomic::UMax,
            "min" => Atomic::SMin,
            "max" => Atomic::SMax,
            "wrxchg" => Atomic::Swap,
            "cmpst" => Atomic::CmpSwap,
            _ => return Err(Refused(format!("{name} is not translated"))),
        };
        let at = word_at(self, places[0]);
        let mut args = vec![at];
        for d in data {
            args.push(self.words(d)?[0]);
        }
        if kind == Atomic::CmpSwap {
            args.swap(1, 2);
        }
        let v = self.effect(Op::SharedAtomic(kind), Ty::U32, &args);
        if returns && let Some(dst) = dst {
            self.write_words(dst, &[v]);
        }
        Ok(())
    }
}
