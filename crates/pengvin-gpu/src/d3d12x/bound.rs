//! Not seen, so a frame's lines are a lower bound: heap-indexed slots, tables of vertex, geometry and amplification programs, and pipelines not parsed yet.
//! Recording threads only gather addresses and never parse a pipeline's programs; sizes and placement are looked up on a thread of this module's, in pieces so unified memory's lock is never held long.

use std::collections::HashSet;
use std::hash::BuildHasherDefault;
use crate::d3d12x::slot_map::FastHasher;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, OnceLock, mpsc};
use smallvec::SmallVec;
use pengvin_probe::Mutex;
use std::time::{Duration, Instant};

use pengvin_probe::facts::{Binding, Place};

use crate::d3d12x::crumbs;
use crate::d3d12x::descriptors::{Held, held};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Stage {
    Mesh,
    Vertex,
    Compute,
}

const STAGES: usize = 3;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Buffer,
    Slots,
    Root,
    Index,
    VertexBuffer,
    Unsized,
    Arguments,
}

const KINDS: usize = 7;

const fn binding(kind: usize) -> Binding {
    match kind {
        0 => Binding::Buffer,
        1 => Binding::Descriptors,
        2 => Binding::Root,
        3 => Binding::Index,
        4 => Binding::Vertex,
        5 => Binding::Unsized,
        _ => Binding::Arguments,
    }
}

const FULL: u32 = u32::MAX;
const EVERY: Duration = Duration::from_secs(1);
const CAP: u64 = 256 << 20;
const ROOT: u64 = 4 << 10;
const SLOT: u64 = 32;
const BACK: usize = 64;

static SAMPLING: Capture = Capture::new();
static READING: AtomicBool = AtomicBool::new(false);
static DEEP: Capture = Capture::new();
static DEEP_FRAME: Mutex<Option<u64>> = Mutex::new(None);

pub(super) fn can_spread() -> bool {
    super::slot_map::tracks_slots() && !super::textures::covering()
}

pub(super) fn full_frame() -> bool {
    DEEP.active() || SAMPLING.slice() == FULL
}

pub(crate) fn sampling(ordinal: u64, pipeline: usize) -> bool {
    let slice = SAMPLING.slice();
    if slice == 0 {
        return DEEP.active();
    }
    if slice == FULL {
        return true;
    }
    let phase = (pipeline as u32).wrapping_mul(0x9e37_79b9) >> (32 - u32::BITS.ilog2());
    slice & 1u32.wrapping_shl((ordinal as u32).wrapping_add(phase)) != 0 || DEEP.active()
}

#[derive(Default)]
pub(crate) struct Given<'a> {
    tables: SmallVec<[(u64, &'a crumbs::Offsets); 4]>,
    roots: SmallVec<[u64; 4]>,
    index: Option<(u64, u64)>,
    vertex: SmallVec<[(u64, u64); 4]>,
    arguments: SmallVec<[(u64, u64); 2]>,
    targets: SmallVec<[(u64, u64); 5]>,
}

impl<'a> Given<'a> {
    pub(super) fn table(&mut self, table: u64, offsets: &'a crumbs::Offsets) {
        if table != 0 && !offsets.words.is_empty() {
            self.tables.push((table, offsets));
        }
    }

    pub(crate) fn root(&mut self, va: u64) {
        if va != 0 {
            self.roots.push(va);
        }
    }

    pub(crate) fn index(&mut self, va: u64, bytes: u64) {
        if va != 0 {
            self.index = Some((va, bytes));
        }
    }

    pub(crate) fn target(&mut self, va: u64, image: u64) {
        if image != 0 {
            self.targets.push((va, image));
        }
    }

    pub(crate) fn vertex(&mut self, words: [u32; 4], bytes: u32) {
        let base = u64::from(words[0]) | u64::from(words[1] & 0xffff) << 32;
        if base != 0 && bytes != 0 {
            self.vertex.push((base, u64::from(bytes)));
        }
    }
}

type AddressSet<T> = HashSet<T, BuildHasherDefault<FastHasher<32>>>;

struct Table {
    stage: usize,
    at: u64,
    slots: Arc<[u32]>,
}

#[derive(Default)]
struct Window {
    lane: usize,
    seen: AddressSet<(usize, u64, u64)>,
    tables: Vec<Table>,
    ranges: [[Vec<(u64, u64)>; KINDS]; STAGES],
    images: [Vec<u64>; 3],
    targets: [AddressSet<(u64, u64)>; STAGES],
}

const LANES: usize = 16;

struct Lane {
    current: Option<Window>,
    spare: Option<Window>,
}

struct Capture {
    slice: AtomicU32,
    lanes: [Mutex<Lane>; LANES],
}

impl Capture {
    const fn new() -> Self {
        Self { slice: AtomicU32::new(0), lanes: [const { Mutex::new(Lane { current: None, spare: None }) }; LANES] }
    }

    fn slice(&self) -> u32 {
        self.slice.load(Ordering::Acquire)
    }

    fn active(&self) -> bool {
        self.slice() != 0
    }

    fn open(&self, slice: u32) {
        self.slice.store(slice, Ordering::Release);
    }

    fn close(&self) -> Vec<Window> {
        self.slice.store(0, Ordering::Release);
        self.lanes.iter().filter_map(|lane| lane.lock().unwrap_or_else(|e| e.into_inner()).current.take()).collect()
    }

    fn capture(&self, stage: Stage, given: &Given<'_>) {
        if !self.active() {
            return;
        }
        let lane = pengvin_linux::wait::thread_id() as usize % LANES;
        let mut slot = self.lanes[lane].lock().unwrap_or_else(|e| e.into_inner());
        if self.active() {
            let Lane { current, spare } = &mut *slot;
            let w = current.get_or_insert_with(|| spare.take().unwrap_or_else(|| Window { lane, ..Window::default() }));
            w.gather(stage as usize, given);
        }
    }

    fn recycle(&self, windows: Vec<Window>) {
        for mut w in windows {
            if w.reset() && let Ok(mut slot) = self.lanes[w.lane].try_lock() && slot.spare.is_none() {
                slot.spare = Some(w);
            }
        }
    }
}

enum Closed {
    Used(Vec<Window>),
    Deep(u64, Vec<Window>),
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Access {
    pub span: Option<(u64, u64)>,
    pub image: Option<(u64, u32, u64)>,
}

pub(super) fn memory_of(row: &[u8; 32]) -> Option<Access> {
    let words: [u32; 8] = std::array::from_fn(|k| u32::from_le_bytes(row[4 * k..4 * k + 4].try_into().unwrap()));
    if words[..4] == [0; 4] {
        return Some(Access::default());
    }
    if held(&words).is_image() {
        let view = super::release_slots::try_exact_view(&words)?;
        let span = super::textures::memory_of(view.0, view.2)?;
        return Some(Access { span: Some(span), image: Some(view) });
    }
    let [a, b, c, d, rest @ ..] = words;
    let words = super::descriptors::mirror::buffer::view([a, b, c, d], || rest);
    let base = u64::from(words[0]) | u64::from(words[1] & 0xffff) << 32;
    let stride = u64::from(words[1] >> 16 & 0x3fff);
    let records = u64::from(words[2]);
    let bytes = match words[3] >> 28 & 3 {
        3 => records,
        2 if records != 0 => return None,
        _ => records * stride.max(1),
    };
    Some(Access { span: (base != 0 && bytes != 0).then_some((base, bytes)), image: None })
}

fn named(words: &[u32; 8]) -> Option<Named> {
    if words[..4].iter().all(|&w| w == 0) {
        return None;
    }
    match held(words) {
        Held::Tsharp => {
            let base = super::descriptors::native::decode_tsharp_base_va([words[0], words[1]]);
            return (base != 0).then_some(Named::Image(base));
        }
        Held::ImageHandle | Held::Header => return None,
        Held::Buffer => {}
    }
    let [a, b, c, d, rest @ ..] = *words;
    let words = super::descriptors::mirror::buffer::view([a, b, c, d], || rest);
    let base = u64::from(words[0]) | u64::from(words[1] & 0xffff) << 32;
    let stride = u64::from(words[1] >> 16 & 0x3fff);
    let records = u64::from(words[2]);
    let bytes = match words[3] >> 28 & 3 {
        3 => records,
        2 if records != 0 => u64::MAX,
        _ => records * stride.max(1),
    };
    (base != 0 && bytes != 0).then_some(Named::Buffer(base, bytes.min(CAP)))
}

#[derive(Debug, PartialEq, Eq)]
enum Named {
    Buffer(u64, u64),
    Image(u64),
}

pub(crate) fn call(stage: Stage, given: Given<'_>) {
    SAMPLING.capture(stage, &given);
    DEEP.capture(stage, &given);
}

#[inline]
pub(super) fn arguments(kind: u32, ranges: [(u64, u64); 2]) {
    if SAMPLING.active() || DEEP.active() {
        let stage = match kind {
            super::indirect::ARG_DISPATCH | super::indirect::ARG_DISPATCH_SINGLE => Stage::Compute,
            super::indirect::ARG_DISPATCH_MESH => Stage::Mesh,
            _ => Stage::Vertex,
        };
        let arguments = ranges.into_iter().filter(|&(at, _)| at != 0).collect();
        call(stage, Given { arguments, ..Given::default() });
    }
}

impl Window {
    fn reset(&mut self) -> bool {
        let ranges = self.ranges.iter().flatten().map(Vec::capacity).sum::<usize>();
        let images = self.images.iter().map(Vec::capacity).sum::<usize>();
        let targets = self.targets.iter().map(HashSet::capacity).sum::<usize>();
        if self.tables.capacity() * size_of::<Table>() + ranges * 16 + images * 8 + (self.seen.capacity() + targets) * 48 > 2 << 20 {
            return false;
        }
        self.seen.clear();
        self.tables.clear();
        self.ranges.iter_mut().flatten().for_each(Vec::clear);
        self.images.iter_mut().for_each(Vec::clear);
        self.targets.iter_mut().for_each(HashSet::clear);
        true
    }

    fn gather(&mut self, s: usize, given: &Given<'_>) {
        for &(at, offsets) in &given.tables {
            if self.seen.insert((s, at, offsets.id)) {
                self.tables.push(Table { stage: s, at, slots: Arc::clone(&offsets.words) });
            }
        }
        self.ranges[s][Kind::Root as usize].extend(given.roots.iter().map(|&va| (va, ROOT)));
        self.ranges[s][Kind::Index as usize].extend(given.index);
        self.ranges[s][Kind::VertexBuffer as usize].extend(given.vertex.iter().map(|&(base, bytes)| (base, bytes.min(CAP))));
        self.ranges[s][Kind::Arguments as usize].extend(given.arguments.iter().map(|&(at, bytes)| (at, bytes.min(CAP))));
        for &target in &given.targets {
            self.targets[s].insert(target);
        }
    }
}

impl Window {
    fn read(&mut self, scratch: &mut Vec<u8>) {
        for Table { stage, at, slots } in self.tables.drain(..) {
            let (Some(&first), Some(&last)) = (slots.first(), slots.last()) else {
                continue;
            };
            let len = (last - first + 32) as usize;
            if scratch.len() < len {
                scratch.resize(len, 0);
            }
            if !crumbs::peek_slots(at + u64::from(first), &slots, &mut scratch[..len]) {
                continue;
            }
            let ranges = &mut self.ranges[stage];
            ranges[Kind::Slots as usize].reserve(slots.len());
            for &offset in slots.iter() {
                let row = &scratch[(offset - first) as usize..][..32];
                let words = std::array::from_fn(|k| u32::from_le_bytes(row[4 * k..4 * k + 4].try_into().unwrap()));
                ranges[Kind::Slots as usize].push((at + u64::from(offset), SLOT));
                match named(&words) {
                    Some(Named::Buffer(base, CAP)) => ranges[Kind::Unsized as usize].push((base, CAP)),
                    Some(Named::Buffer(base, bytes)) => ranges[Kind::Buffer as usize].push((base, bytes)),
                    Some(Named::Image(base)) => self.images[stage].push(base),
                    None => {}
                }
            }
        }
    }
}

pub(crate) fn deep_frame(frame: u64, chosen: bool) {
    let closed = {
        let mut deep = DEEP_FRAME.lock().unwrap_or_else(|e| e.into_inner());
        let closed = deep.take().map(|frame| (frame, DEEP.close()));
        if chosen {
            *deep = Some(frame);
            DEEP.open(1);
        }
        closed
    };
    if let Some((frame, w)) = closed
        && let Some(lookup) = lookup()
    {
        let _ = lookup.lock().unwrap_or_else(|e| e.into_inner()).send(Closed::Deep(frame, w));
    }
}

struct State {
    started: Option<Instant>,
    previous: Option<Instant>,
    swept: u32,
}

static STATE: Mutex<State> = Mutex::new(State { started: None, previous: None, swept: FULL });

fn next_slice(previous: u32, frame: Duration) -> u32 {
    let frames = (EVERY.as_nanos() / frame.as_nanos().max(1)).clamp(1, u128::from(u32::BITS)) as u32;
    let width = u32::BITS.div_ceil(frames);
    let first = u32::BITS - previous.leading_zeros();
    (FULL >> (u32::BITS - width)) << first
}

pub(crate) fn presented() {
    let wanted = crate::um::pressed() || crate::d3d12x::textures::covering();
    let slice = SAMPLING.slice();
    if !wanted && slice == 0 {
        return;
    }
    let now = Instant::now();
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let frame = s.previous.replace(now).map_or(Duration::ZERO, |last| now.saturating_duration_since(last));
    if slice != 0 {
        s.swept = slice;
        read_later(SAMPLING.close());
    }
    if !wanted {
        s.swept = FULL;
        return;
    }
    if READING.load(Ordering::Acquire) {
        return;
    }
    let spread = can_spread();
    let unfinished = s.swept.leading_zeros() != 0;
    if spread && unfinished {
        SAMPLING.open(next_slice(s.swept, frame));
    } else if unfinished || s.started.is_none_or(|t| now.duration_since(t) >= EVERY) {
        s.started = Some(now);
        SAMPLING.open(if spread { next_slice(0, frame) } else { FULL });
    }
}

fn read_later(windows: Vec<Window>) {
    if windows.is_empty() {
        return;
    }
    let Some(lookup) = lookup() else {
        return;
    };
    READING.store(true, Ordering::Release);
    if lookup.lock().unwrap_or_else(|e| e.into_inner()).send(Closed::Used(windows)).is_err() {
        READING.store(false, Ordering::Release);
    }
}

fn lookup() -> Option<&'static Mutex<mpsc::Sender<Closed>>> {
    static SENDER: OnceLock<Option<Mutex<mpsc::Sender<Closed>>>> = OnceLock::new();
    SENDER
        .get_or_init(|| {
            let (tx, rx) = mpsc::channel::<Closed>();
            pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Background, "bound placement", 0, move || {
                crate::topology::pin_background_worker();
                let mut scratch = Vec::new();
                let mut images = Vec::new();
                let mut listed = None::<Instant>;
                for closed in rx {
                    if matches!(closed, Closed::Deep(..)) || listed.is_none_or(|at| at.elapsed() >= EVERY) {
                        images = crate::d3d12x::textures::image_memory();
                        listed = Some(Instant::now());
                    }
                    match closed {
                        Closed::Used(mut w) => {
                            for w in &mut w {
                                w.read(&mut scratch);
                                used(w, &images, &crate::d3d12x::textures::target_memory);
                            }
                            SAMPLING.recycle(w);
                            READING.store(false, Ordering::Release);
                        }
                        Closed::Deep(frame, mut w) => {
                            w.iter_mut().for_each(|w| w.read(&mut scratch));
                            lives(frame, &w, &images, &crate::d3d12x::textures::target_memory);
                            DEEP.recycle(w);
                        }
                    }
                }
            })
            .ok()?;
            Some(Mutex::new(tx))
        })
        .as_ref()
}

fn used(w: &Window, images: &[(u64, u64)], target: &dyn Fn(u64, u64) -> Option<(u64, u64)>) {
    let mut sampled = Vec::new();
    for s in 0..STAGES {
        for &(at, bytes) in w.ranges[s].iter().flatten() {
            crate::um::used("a bound table, root descriptor, index or vertex buffer", at, bytes);
        }
        for &base in &w.images[s] {
            if let Some((at, bytes)) = image_at(images, base) {
                crate::um::used("an image a bound table names", at, bytes);
                sampled.push(at);
            }
        }
        for &(va, image) in &w.targets[s] {
            if let Some((at, bytes)) = target(va, image) {
                crate::um::used("a render target", at, bytes);
            }
        }
    }
    if crate::d3d12x::textures::covering() {
        crate::d3d12x::textures::drawn(&sampled);
    }
}

const BINDINGS: usize = Binding::NAMES.len();
const TOLD: usize = 16;

fn lives(frame: u64, lanes: &[Window], images: &[(u64, u64)], target: &dyn Fn(u64, u64) -> Option<(u64, u64)>) {
    let mut bound: [Vec<(usize, usize)>; BINDINGS] = Default::default();
    for w in lanes {
        for s in 0..STAGES {
            for (kind, ranges) in w.ranges[s].iter().enumerate() {
                bound[binding(kind) as usize].extend(ranges.iter().map(|&(at, bytes)| (at as usize, bytes as usize)));
            }
            for &base in &w.images[s] {
                if let Some((at, bytes)) = image_at(images, base) {
                    bound[Binding::Image as usize].push((at as usize, bytes as usize));
                }
            }
            for &(va, image) in &w.targets[s] {
                if let Some((at, bytes)) = target(va, image) {
                    bound[Binding::Target as usize].push((at as usize, bytes as usize));
                }
            }
        }
    }
    let mut outside = Vec::new();
    for (at, ranges) in bound.iter_mut().enumerate() {
        let Some(binding) = Binding::from_value(at as u64) else {
            continue;
        };
        let merged = merged(ranges);
        let mut places = [(0u64, 0u64); Place::NAMES.len()];
        for (&(base, bytes), lives) in merged.iter().zip(crate::um::lives_each(&merged)) {
            if lives.gtt + lives.ram > 0 {
                outside.push((lives.gtt + lives.ram, base, bytes, binding));
            }
            for (place, bytes) in [(Place::Vram, lives.vram), (Place::Gtt, lives.gtt), (Place::Ram, lives.ram), (Place::Nowhere, lives.nowhere)] {
                if bytes > 0 {
                    places[place as usize].0 += bytes;
                    places[place as usize].1 += 1;
                }
            }
        }
        for (place, &(bytes, ranges)) in places.iter().enumerate() {
            if let (Some(place), true) = (Place::from_value(place as u64), bytes > 0) {
                pengvin_probe::emit!(Lives { frame, place, bound: binding, bytes, ranges });
            }
        }
    }
    outside.sort_unstable_by_key(|&(ram, base, ..)| (std::cmp::Reverse(ram), base));
    for (ram, at, bytes, bound) in outside.into_iter().take(TOLD) {
        tracing::info!(frame, at = format_args!("{at:#x}"), bytes, ram, bound = bound.name(), "a deep frame reads this outside the card");
    }
}

fn merged(ranges: &mut [(usize, usize)]) -> Vec<(usize, usize)> {
    ranges.sort_unstable();
    let mut out: Vec<(usize, usize)> = Vec::new();
    for &(at, bytes) in ranges.iter().filter(|&&(_, bytes)| bytes > 0) {
        let end = at.saturating_add(bytes);
        match out.last_mut() {
            Some((start, len)) if at <= *start + *len => *len = end.max(*start + *len) - *start,
            _ => out.push((at, end - at)),
        }
    }
    out
}

fn image_at(images: &[(u64, u64)], base: u64) -> Option<(u64, u64)> {
    let k = images.partition_point(|&(at, _)| at <= base);
    images[..k]
        .iter()
        .rev()
        .take(BACK)
        .find(|&&(at, bytes)| base < at.saturating_add(bytes))
        .copied()
}
