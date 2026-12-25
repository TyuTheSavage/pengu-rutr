//! D31: the input layouts the title's own code makes from constants, for the vertex shaders no
//! technique of the UI's table draws. A shader with a layout from a pipeline of the archive is
//! tried with them too: the title may draw it with another.
//!
//! The title makes every vertex declaration with one function, called with an array of packed
//! elements and their count. Most callers pass constants. They are read by following constants
//! through each function's code; the function is the one call target that is given
//! such arrays again and again ([`declaration`]). Nothing is known by address, and a binary with no
//! such function, or more than one, gives no layouts.
//!
//! The code does not say which shader a declaration is for, so a vertex file is built with each one
//! that feeds it ([`passes`]): a closed set of layouts the title makes, and not all of them drawn.
//! A layout made from data at run time (a mesh's) is not among them.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;

use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpAccess, OpKind, Register};
use pengvin_shader::linkage::{InputElement, vertex_format_bytes};

use super::shipped::{Pass, collect_chunks, signature_rows};
use super::ui_layouts::{Image, SEMANTICS, binary, supplies};

/// A call target with fewer different declarations of two elements or more is taken for chance.
const FEWEST: usize = 4;
const MOST_ELEMENTS: u64 = 16;

/// What [`read`] found.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Found {
    pub layouts: Vec<Vec<InputElement>>,
    /// Calls of the function, and those of them whose array is not constants.
    pub calls: usize,
    pub unread: usize,
}

/// The elements packed in `words`, if they are a vertex declaration: semantic (bits 0-2), index
/// (3-6), DXGI format (7-12), byte offset (13-19) and slot (20-23), with the semantic and index
/// again in bits 26-30 and each slot's elements one after the other from 0.
fn declaration(words: &[u32]) -> Option<Vec<InputElement>> {
    let mut ends = [0u32; 16];
    let mut seen = HashSet::new();
    words
        .iter()
        .map(|&w| {
            let (semantic, index, format, offset, slot) = (w & 7, w >> 3 & 15, w >> 7 & 63, w >> 13 & 127, w >> 20 & 15);
            let again = if semantic == 7 || index < 4 { (semantic << 28).wrapping_add(index << 26) } else { 7 << 28 };
            let end = &mut ends[slot as usize];
            if w & 0xff00_0000 != again || offset != *end || !seen.insert((semantic, index)) {
                return None;
            }
            *end += vertex_format_bytes(format)?;
            Some(InputElement { name: SEMANTICS[semantic as usize].to_vec(), index, format, slot, offset, per_instance: false, step: 0 })
        })
        .collect()
}

/// An address as a base and an offset from it. Base 0 is address 0; every other base is a value
/// the code does not show, as a stack pointer.
type Place = (u32, i64);
type Bytes = [u8; 32];

#[derive(Clone, Copy)]
struct Store {
    place: Place,
    /// [`FROM`] for a write of unknown reach that starts at or after `place`.
    len: usize,
    /// None where the stored value is not a constant.
    bytes: Option<Bytes>,
}

/// The length of a write through an index or a count: somewhere from its address on.
const FROM: usize = usize::MAX;

/// What the code walked so far has made of registers and memory. Memory reached through two different
/// bases is taken for two different places.
struct State<'a> {
    image: &'a Image<'a>,
    /// A register's value, a constant being an offset from base 0.
    gpr: [Option<Place>; 16],
    vector: [Option<Bytes>; 32],
    stores: Vec<Store>,
    /// The writes of the last step, for [`walk`]'s caller: each store, and each write of unknown
    /// reach from an address of base 0.
    written: Vec<Store>,
    bases: u32,
    info: InstructionInfoFactory,
}

/// The number of a general register `r` is the low part of.
fn low_gpr(r: Register) -> Option<usize> {
    (r.is_gpr() && !matches!(r, Register::AH | Register::BH | Register::CH | Register::DH)).then(|| r.full_register().number())
}

fn le_bytes(value: i64, len: usize) -> Bytes {
    let mut out = [0; 32];
    out[..len.min(8)].copy_from_slice(&value.to_le_bytes()[..len.min(8)]);
    out
}

impl<'a> State<'a> {
    fn new(image: &'a Image<'a>) -> Self {
        Self { image, gpr: [None; 16], vector: [None; 32], stores: Vec::new(), written: Vec::new(), bases: 0, info: InstructionInfoFactory::new() }
    }

    fn put(&mut self, store: Store) {
        self.stores.push(store);
        self.written.push(store);
    }

    /// A write the walk cannot place (through an index, a count or a segment) may be to any
    /// memory: nothing stored before it is known any more. `from` is where it starts, where
    /// that is an address of base 0.
    fn write_somewhere(&mut self, from: Option<u64>) {
        self.stores.clear();
        if let Some(from) = from {
            self.written.push(Store { place: (0, from as i64), len: FROM, bytes: None });
        }
    }

    /// The address `base` + `displacement` where it is one of base 0.
    fn fixed(&self, base: Register, displacement: u64) -> Option<u64> {
        match base {
            Register::None | Register::RIP => Some(displacement),
            r => match self.gpr[low_gpr(r).filter(|_| r.size() == 8)?]? {
                (0, at) => Some((at as u64).wrapping_add(displacement)),
                _ => None,
            },
        }
    }

    fn forget(&mut self) {
        self.gpr = [None; 16];
        self.vector = [None; 32];
        self.stores.clear();
    }

    /// A call keeps only what the Windows x64 convention keeps, and may write any memory.
    fn forget_for_call(&mut self) {
        for r in [0, 1, 2, 8, 9, 10, 11] {
            self.gpr[r] = None;
        }
        self.vector = [None; 32];
        self.stores.clear();
    }

    fn value(&mut self, r: usize) -> Place {
        if let Some(v) = self.gpr[r] {
            return v;
        }
        self.bases += 1;
        self.gpr[r] = Some((self.bases, 0));
        (self.bases, 0)
    }

    /// The address of `i`'s memory operand.
    fn address(&mut self, i: &Instruction) -> Option<Place> {
        if i.segment_prefix() != Register::None || i.memory_index() != Register::None {
            return None;
        }
        let offset = i.memory_displacement64() as i64;
        if i.is_ip_rel_memory_operand() || i.memory_base() == Register::None {
            return Some((0, offset));
        }
        let (base, at) = self.value(low_gpr(i.memory_base()).filter(|_| i.memory_base().size() == 8)?);
        Some((base, at.wrapping_add(offset)))
    }

    fn load(&self, (base, at): Place, len: usize) -> Option<Bytes> {
        let mut out = [0; 32];
        for (k, byte) in out.iter_mut().enumerate().take(len) {
            let at = at.checked_add(k as i64)?;
            let over = |s: &&Store| s.place.0 == base && at.checked_sub(s.place.1).is_some_and(|o| (0..s.len as i64).contains(&o));
            *byte = match self.stores.iter().rev().find(over) {
                Some(s) => s.bytes?[(at - s.place.1) as usize],
                None if base == 0 => self.image.constant(at as u64, 1)?[0],
                None => return None,
            };
        }
        Some(out)
    }

    /// Operand `k` of `i`, `len` bytes wide, where it is a constant.
    fn operand(&mut self, i: &Instruction, k: u32, len: usize) -> Option<Bytes> {
        match i.op_kind(k) {
            OpKind::Register => {
                let r = i.op_register(k);
                if r.is_vector_register() {
                    return self.vector[r.number()];
                }
                let (base, value) = self.gpr[low_gpr(r)?]?;
                (base == 0).then(|| le_bytes(value, len))
            }
            OpKind::Memory => {
                let place = self.address(i)?;
                self.load(place, len)
            }
            kind if is_immediate(kind) => Some(le_bytes(i.immediate(k) as i64, len)),
            _ => None,
        }
    }

    /// Write `bytes` (a constant, or None) to `i`'s first operand.
    fn write(&mut self, i: &Instruction, len: usize, bytes: Option<Bytes>) {
        match i.op_kind(0) {
            OpKind::Register => {
                let r = i.op_register(0);
                if r.is_vector_register() {
                    // A VEX write of fewer bytes than the register has zeroes the rest.
                    self.vector[r.number()] = bytes.map(|mut b| {
                        b[len.min(32)..].fill(0);
                        b
                    });
                } else if r.is_gpr() {
                    let whole = r.full_register().number();
                    // A narrow write keeps the rest of the register: that mix is not followed.
                    self.gpr[whole] = bytes.filter(|_| len >= 4).map(|b| (0, i64::from_le_bytes(b[..8].try_into().unwrap())));
                }
            }
            OpKind::Memory => match self.address(i) {
                Some(place) => self.put(Store { place, len, bytes }),
                None => {
                    let from = self.fixed(i.memory_base(), i.memory_displacement64());
                    self.write_somewhere(from.filter(|_| i.segment_prefix() == Register::None));
                }
            },
            _ => {}
        }
    }

    fn step(&mut self, i: &Instruction) {
        let register = |k| i.op_count() > k && i.op_kind(k) == OpKind::Register;
        let len = match register(0) {
            true => i.op_register(0).size(),
            false => i.memory_size().size(),
        };
        let same = |a, b| register(a) && register(b) && i.op_register(a) == i.op_register(b);
        match i.mnemonic() {
            Mnemonic::Mov if register(0) && register(1) && len == 8 && i.op_register(0).is_gpr() && i.op_register(1).is_gpr() => {
                let from = self.value(i.op_register(1).number());
                self.gpr[i.op_register(0).number()] = Some(from);
            }
            Mnemonic::Mov | Mnemonic::Vmovaps | Mnemonic::Vmovups | Mnemonic::Vmovdqa | Mnemonic::Vmovdqu if len <= 32 => {
                let bytes = self.operand(i, 1, len);
                self.write(i, len, bytes);
            }
            Mnemonic::Lea if len == 8 => {
                let at = self.address(i);
                self.gpr[i.op_register(0).number()] = at;
            }
            Mnemonic::Xor if len >= 4 && same(0, 1) => self.write(i, len, Some([0; 32])),
            Mnemonic::Vxorps | Mnemonic::Vpxor if len <= 32 && same(1, 2) => self.write(i, len, Some([0; 32])),
            Mnemonic::Add | Mnemonic::Sub if len == 8 && register(0) && is_immediate(i.op_kind(1)) => {
                let by = i.immediate(1) as i64;
                let (base, at) = self.value(i.op_register(0).number());
                let at = if i.mnemonic() == Mnemonic::Add { at.wrapping_add(by) } else { at.wrapping_sub(by) };
                self.gpr[i.op_register(0).number()] = Some((base, at));
            }
            _ => self.lose(i),
        }
    }

    /// Forget what `i` writes.
    fn lose(&mut self, i: &Instruction) {
        let writes = |access| matches!(access, OpAccess::Write | OpAccess::CondWrite | OpAccess::ReadWrite | OpAccess::ReadCondWrite);
        let info = self.info.info(i);
        // The memory written, before the registers that address it are forgotten: (base, displacement).
        let memory: Vec<(Register, u64)> = info.used_memory().iter().filter(|m| writes(m.access())).map(|m| (m.base(), m.displacement())).collect();
        let registers: Vec<Register> = info.used_registers().iter().filter(|r| writes(r.access())).map(|r| r.register()).collect();
        let counted = i.has_rep_prefix() || i.has_repe_prefix() || i.has_repne_prefix();
        let explicit = i.op_count() > 0 && i.op_kind(0) == OpKind::Memory && !counted;
        for (base, displacement) in memory {
            match explicit.then(|| self.address(i)).flatten() {
                Some(place) => self.put(Store { place, len: i.memory_size().size(), bytes: None }),
                None => {
                    let from = self.fixed(base, displacement);
                    self.write_somewhere(from);
                }
            }
        }
        for r in registers {
            if r.is_gpr() {
                // What the register becomes may still point into what it pointed at: a store
                // through it is not known to miss those stored through the old value.
                if let Some((base @ 1.., _)) = self.gpr[r.full_register().number()].take() {
                    self.stores.retain(|s| s.place.0 != base);
                }
            } else if r.is_vector_register() {
                self.vector[r.number()] = None;
            }
        }
    }
}

fn is_immediate(kind: OpKind) -> bool {
    matches!(
        kind,
        OpKind::Immediate8 | OpKind::Immediate16 | OpKind::Immediate32 | OpKind::Immediate64 | OpKind::Immediate8to16 | OpKind::Immediate8to32 | OpKind::Immediate8to64 | OpKind::Immediate32to64
    )
}

/// Walk one function's `code`, loaded at `start`: `call` takes the state before each direct call and
/// its target, `store` each store.
///
/// Where paths join, a general register keeps a value every path in agrees on. Nothing is kept
/// where a path in is not walked yet (a loop) or not known (a function with a jump table).
fn walk<'a>(state: &mut State<'a>, start: u64, code: &'a [u8], mut call: impl FnMut(&mut State<'a>, u64), mut store: impl FnMut(&Store)) {
    let all: Vec<Instruction> = Decoder::with_ip(64, code, start, DecoderOptions::NONE).into_iter().collect();
    let branches = |i: &Instruction| matches!(i.flow_control(), FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch);
    let targets = || all.iter().filter(|i| branches(i)).map(|i| (i.near_branch64(), i.ip()));
    let joined: HashSet<u64> = targets().map(|(to, _)| to).collect();
    let unknown: HashSet<u64> = targets().filter(|(to, from)| to <= from).map(|(to, _)| to).collect();
    let jump_table = all.iter().any(|i| i.flow_control() == FlowControl::IndirectBranch);
    let mut paths: HashMap<u64, [Option<Place>; 16]> = HashMap::new();
    // Whether the instruction before goes on to this one.
    let mut falls = false;
    state.forget();
    for i in &all {
        if joined.contains(&i.ip()) {
            let here = falls.then_some(state.gpr);
            state.forget();
            if !jump_table && !unknown.contains(&i.ip()) {
                state.gpr = match (paths.remove(&i.ip()), here) {
                    (Some(a), Some(b)) => agreed(&a, &b),
                    (a, b) => a.or(b).unwrap_or_default(),
                };
            }
        } else if !falls {
            state.forget();
        }
        if branches(i) {
            let met = paths.get(&i.near_branch64()).map_or(state.gpr, |other| agreed(other, &state.gpr));
            paths.insert(i.near_branch64(), met);
        }
        falls = true;
        match i.flow_control() {
            FlowControl::Call | FlowControl::IndirectCall => {
                if i.op_count() > 0 && i.op_kind(0) == OpKind::NearBranch64 {
                    call(state, i.near_branch64());
                }
                state.forget_for_call();
            }
            FlowControl::Next => {
                state.written.clear();
                state.step(i);
                state.written.iter().for_each(&mut store);
            }
            FlowControl::ConditionalBranch => {}
            _ => falls = false,
        }
    }
}

fn agreed(a: &[Option<Place>; 16], b: &[Option<Place>; 16]) -> [Option<Place>; 16] {
    std::array::from_fn(|r| a[r].filter(|_| a[r] == b[r]))
}

/// The calls of one target, as far as they can be to the declaration function.
#[derive(Default)]
struct Calls {
    total: usize,
    layouts: BTreeSet<Vec<u32>>,
    read: usize,
    /// (address, element count) of arrays in memory the program writes.
    written: Vec<(u64, usize)>,
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect()
}

/// Run `f` over every function of `image`, in parallel parts.
fn each_part<T: Send>(functions: &[(u64, usize)], threads: usize, f: impl Fn(&[(u64, usize)]) -> T + Sync) -> Result<Vec<T>, String> {
    let per = functions.len().div_ceil(threads.max(1)).max(1);
    let f = &f;
    std::thread::scope(|scope| {
        let parts: Vec<_> = functions.chunks(per).map(|part| scope.spawn(move || vec![f(part)])).collect();
        collect_chunks(parts)
    })
}

fn calls_in(image: &Image, functions: &[(u64, usize)]) -> HashMap<u64, Calls> {
    let mut out: HashMap<u64, Calls> = HashMap::new();
    let mut state = State::new(image);
    for &(start, len) in functions {
        let Some(code) = image.at(start, len) else { continue };
        let seen = |state: &mut State, target| {
            let calls = out.entry(target).or_default();
            calls.total += 1;
            let Some((0, count @ 1..)) = state.gpr[2] else { return };
            let Some((base, at)) = state.gpr[1].filter(|_| count as u64 <= MOST_ELEMENTS) else { return };
            let mut array = Vec::new();
            for k in 0..count {
                let Some(word) = state.load((base, at.wrapping_add(4 * k)), 4) else {
                    if base == 0 {
                        calls.written.push((at as u64, count as usize));
                    }
                    return;
                };
                array.extend_from_slice(&word[..4]);
            }
            let array = words(&array);
            if declaration(&array).is_some() {
                calls.read += 1;
                calls.layouts.insert(array);
            }
        };
        walk(&mut state, start, code, seen, |_| {});
    }
    out
}

/// The bytes constants leave at each address of `wanted`; none at one written twice differently or
/// with something else. And each address of `wanted` a write of unknown reach starts at.
fn written_in(image: &Image, functions: &[(u64, usize)], wanted: &HashSet<u64>) -> (Vec<(u64, Option<u8>)>, Vec<u64>) {
    let (mut out, mut from) = (Vec::new(), Vec::new());
    let mut state = State::new(image);
    for &(start, len) in functions {
        let Some(code) = image.at(start, len) else { continue };
        walk(&mut state, start, code, |_, _| {}, |s| {
            if s.place.0 == 0 && s.len == FROM {
                from.extend(Some(s.place.1 as u64).filter(|at| wanted.contains(at)));
            } else if s.place.0 == 0 {
                let byte = |k: usize| ((s.place.1 as u64).wrapping_add(k as u64), s.bytes.and_then(|b| b.get(k).copied()));
                out.extend((0..s.len).map(byte).filter(|(at, _)| wanted.contains(at)));
            }
        });
    }
    (out, from)
}

/// The layouts `binary`'s code makes. None where it has not exactly one function that makes them.
fn layouts_in(binary: &[u8], threads: usize) -> Result<Option<Found>, String> {
    let Some(image) = Image::parse(binary) else { return Ok(None) };
    let Some(functions) = image.functions() else { return Ok(None) };
    let mut calls: HashMap<u64, Calls> = HashMap::new();
    for part in each_part(&functions, threads, |part| calls_in(&image, part))? {
        for (target, more) in part {
            let all = calls.entry(target).or_default();
            all.total += more.total;
            all.read += more.read;
            all.layouts.extend(more.layouts);
            all.written.extend(more.written);
        }
    }
    let mut makers = calls.into_values().filter(|c| c.layouts.iter().filter(|w| w.len() > 1).count() >= FEWEST);
    let (Some(mut maker), None) = (makers.next(), makers.next()) else { return Ok(None) };

    let span = |at: u64, count: usize| at..at.saturating_add(4 * count as u64);
    let wanted: HashSet<u64> = maker.written.iter().flat_map(|&(at, count)| span(at, count)).collect();
    if !wanted.is_empty() {
        let mut memory: HashMap<u64, Option<u8>> = HashMap::new();
        let mut patched: HashSet<u64> = HashSet::new();
        for (bytes, from) in each_part(&functions, threads, |part| written_in(&image, part, &wanted))? {
            patched.extend(from);
            for (at, byte) in bytes {
                let kept = memory.entry(at).or_insert(byte);
                if *kept != byte {
                    *kept = None;
                }
            }
        }
        for &(at, count) in &maker.written {
            // An array a write through an index or a count starts in is not its constants alone.
            if span(at, count).any(|a| patched.contains(&a)) {
                continue;
            }
            let bytes: Option<Vec<u8>> = span(at, count).map(|a| memory.get(&a).copied().flatten()).collect();
            if let Some(array) = bytes.map(|b| words(&b)).filter(|w| declaration(w).is_some()) {
                maker.read += 1;
                maker.layouts.insert(array);
            }
        }
    }
    let layouts = maker.layouts.iter().filter_map(|w| declaration(w)).collect();
    Ok(Some(Found { layouts, calls: maker.total, unread: maker.total - maker.read }))
}

/// The layouts the first of the title's `binaries` that makes them makes. None where none does.
pub(crate) fn read(game: &Path, binaries: &[&str], threads: usize) -> Result<Option<Found>, String> {
    for name in binaries {
        if let Some(bytes) = binary(game, name)?
            && let Some(found) = layouts_in(&bytes, threads)?
        {
            return Ok(Some(found));
        }
    }
    Ok(None)
}

/// The different ways `layouts` feed a vertex file that reads `rows` ([`signature_rows`]): of each
/// layout with an element for every input, the elements it reads.
fn feeding(layouts: &[Vec<InputElement>], rows: &[(Vec<u8>, u32, u32)]) -> Vec<Vec<InputElement>> {
    let mut out: Vec<Vec<InputElement>> = Vec::new();
    for layout in layouts.iter().filter(|l| supplies(l, rows)) {
        let read = |e: &&InputElement| rows.iter().any(|(name, index, system)| *system == 0 && e.name.eq_ignore_ascii_case(name) && e.index == *index);
        let read: Vec<InputElement> = layout.iter().filter(read).cloned().collect();
        if !read.is_empty() && !out.contains(&read) {
            out.push(read);
        }
    }
    out
}

/// Each of `pairs` whose vertex file `wants` one, once with every one of `layouts` that feeds the
/// file.
pub(crate) fn passes(
    layouts: &[Vec<InputElement>],
    pairs: &[Pass],
    files: &HashMap<[u8; 16], Vec<u8>>,
    wants: impl Fn(&[u8; 16], &[u8]) -> bool,
) -> Vec<(Pass, Vec<InputElement>)> {
    let mut by_file: HashMap<[u8; 16], Vec<Vec<InputElement>>> = HashMap::new();
    let mut out = Vec::new();
    for pass in pairs {
        let fed = by_file.entry(pass.0).or_insert_with(|| {
            files
                .get(&pass.0)
                .filter(|f| wants(&pass.0, f))
                .and_then(|f| signature_rows(f, *b"ISG1"))
                .map_or_else(Vec::new, |rows| feeding(layouts, &rows))
        });
        out.extend(fed.iter().map(|layout| (*pass, layout.clone())));
    }
    out
}
