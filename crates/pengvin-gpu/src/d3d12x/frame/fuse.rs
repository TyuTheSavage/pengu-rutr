use std::borrow::Cow;
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, RwLock};

use pengvin_core::gpu::nvidia::{Plan, Work};
use pengvin_shader::lane::fuse::{Grain, Link, MOST_WORDS, Member, Relation, Texel};
use pengvin_shader::native::StageIo;
use smallvec::{SmallVec, smallvec};

use super::super::list::deferred::{self, DrawCall};
use super::super::list::launches::{self, Sized, Unsent};
use super::super::pipeline::{self, Binding, CompactCompute};
use super::super::reach::Stage;
use super::super::sends::{self, Note};
use super::super::textures::ImageViewKey;
use super::super::{backend, compiler, descriptors, list, waves};
use super::cost;
use super::memory::{Slot, Uses};
use super::pass::{Kind, Pass};
use crate::fast_hash::FastMap;
use crate::resource::ResourceDesc;
use crate::vk::ffi::{VK_PIPELINE_BIND_POINT_COMPUTE, VK_SHADER_STAGE_COMPUTE_BIT, VkCommandBuffer, VkShaderEXT};

const MOST: usize = 4;
const TRIES: usize = 4;
const NEAR: u32 = 192;
const SLACK: u32 = 8;
const STEPS: usize = 2048;
const WIDEST: u32 = 65535;
const WARM: u32 = 8;
const FLYING: usize = 2;
const DULL: u64 = 240;
const KEPT: usize = 1024;
const OLD: u64 = 4096;
const VIEWS: usize = 1 << 16;
const LEAST: u64 = 2_000;
const TEXEL: u64 = 16;
const ARGUMENTS: u64 = 12;

pub(in crate::d3d12x) struct Launch {
    pub(in crate::d3d12x) program: Arc<CompactCompute>,
    pub(in crate::d3d12x) pso: usize,
    pub(in crate::d3d12x) bound: Arc<Binding>,
    pub(in crate::d3d12x) shader: VkShaderEXT,
    pub(in crate::d3d12x) root: [u32; 64],
    pub(in crate::d3d12x) bytes: u32,
    pub(in crate::d3d12x) threads: Option<[u32; 3]>,
    pub(in crate::d3d12x) call: DrawCall,
    pub(in crate::d3d12x) sized: Option<Sized>,
    pub(in crate::d3d12x) tag: u32,
}

pub(in crate::d3d12x) struct Sent<'a> {
    pub(in crate::d3d12x) launch: &'a Launch,
    pub(in crate::d3d12x) bound: &'a Arc<Binding>,
    pub(in crate::d3d12x) shader: VkShaderEXT,
    pub(in crate::d3d12x) root: Cow<'a, [u32; 64]>,
    pub(in crate::d3d12x) bytes: u32,
    pub(in crate::d3d12x) call: DrawCall,
}

impl<'a> From<&'a Launch> for Sent<'a> {
    fn from(launch: &'a Launch) -> Self {
        Self { launch, bound: &launch.bound, shader: launch.shader, root: Cow::Borrowed(&launch.root), bytes: launch.bytes, call: launch.call }
    }
}

pub(in crate::d3d12x) trait Body {
    fn launch(&self) -> Option<&Launch>;
    fn of(launch: Launch) -> Self;
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::d3d12x) enum Fate {
    Kept,
    Replaced,
    Needed,
}

impl Fate {
    pub(in crate::d3d12x) fn after<'a>(uses: impl IntoIterator<Item = &'a Uses>, (start, end): (u64, u64)) -> Self {
        let mut fate = Self::Kept;
        for uses in uses {
            if !uses.unnamed_reads.with(uses.unnamed_constants).with(uses.unnamed_writes).is_empty() {
                return Self::Needed;
            }
            for span in uses.spans.iter().filter(|span| span.start < end && start < span.end) {
                if !(span.write && span.whole && span.start <= start && end <= span.end) {
                    return Self::Needed;
                }
                fate = Self::Replaced;
            }
        }
        fate
    }
}

pub(in crate::d3d12x) struct Join<B> {
    pub(in crate::d3d12x) members: SmallVec<[u32; 8]>,
    pub(in crate::d3d12x) pass: Pass<B>,
}

pub(in crate::d3d12x) struct Seat {
    unsent: Unsent,
    shader: Option<VkShaderEXT>,
    sets: bool,
    heap: Option<u32>,
    root: [u32; 64],
    valid: u32,
}

impl Default for Seat {
    fn default() -> Self {
        Self { unsent: Unsent::default(), shader: None, sets: false, heap: None, root: [0; 64], valid: 0 }
    }
}

impl Seat {
    pub(in crate::d3d12x) fn rise(&mut self, vk: &backend::VkBackend, cmd: VkCommandBuffer) {
        self.unsent.send(vk, cmd);
    }

    fn sit(&mut self, vk: &backend::VkBackend, cmd: VkCommandBuffer, (shader, root, bytes): (VkShaderEXT, &[u32; 64], u32)) {
        if vk.descriptors.regain(cmd, &mut self.heap) {
            self.valid = 0;
        }
        if !self.sets {
            self.sets = true;
            if vk.descriptors.heap().is_none() {
                vk.descriptors.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pipeline_layout);
            }
        }
        if self.shader.replace(shader) != Some(shader) {
            vk.cmd_bind_shaders(cmd, &[VK_SHADER_STAGE_COMPUTE_BIT], &[shader]);
        }
        if let Some((first, last)) = list::push_diff_range(&self.root, self.valid, root, bytes) {
            let span = first as usize..=last as usize;
            list::push_words(vk, cmd, 4 * first, &root[span.clone()]);
            self.root[span.clone()].copy_from_slice(&root[span]);
            self.valid = self.valid.max(bytes);
        }
    }
}

impl Launch {
    pub(in crate::d3d12x) fn record(&self, vk: &backend::VkBackend, cmd: VkCommandBuffer, seat: &mut Seat) {
        seat.sit(vk, cmd, (self.shader, &self.root, self.bytes));
        self.called(cmd);
        if !self.sized.as_ref().is_some_and(|sized| sized.record(vk, cmd, self.call, &mut seat.unsent)) {
            deferred::emit(vk, cmd, self.call, None, None);
        }
    }

    pub(in crate::d3d12x) fn send(&self, vk: &backend::VkBackend, cmd: VkCommandBuffer, seat: &mut Seat, with: (VkShaderEXT, &[u32; 64], u32), call: DrawCall) {
        seat.sit(vk, cmd, with);
        self.called(cmd);
        deferred::emit(vk, cmd, call, None, None);
    }

    fn called(&self, cmd: VkCommandBuffer) {
        if pengvin_probe::ON {
            crate::vk::probe::tag(cmd, self.tag);
        }
        waves::dispatched(self.shader, self.program.code.program_id());
    }

    pub(in crate::d3d12x) fn filled(&self) -> bool {
        self.sized.as_ref().is_some_and(Sized::filled)
    }

    pub(in crate::d3d12x) fn row(&self) -> Option<(u64, u32)> {
        self.sized.as_ref().filter(|sized| sized.filled()).map(Sized::row)
    }

    pub(in crate::d3d12x) fn filled_with(&self) -> Option<([u64; 3], [u32; 4])> {
        self.sized.as_ref().filter(|sized| sized.filled()).map(Sized::filled_with)
    }

    pub(in crate::d3d12x) fn fill(&self, place: [u64; 3], send: [u32; 4]) {
        if let Some(sized) = &self.sized {
            sized.fill(self.call, place, send);
        }
    }

    pub(in crate::d3d12x) fn forget_size(&self) {
        if let Some(sized) = self.sized.as_ref().filter(|sized| sized.filled()) {
            sized.forget();
        }
    }

    pub(in crate::d3d12x) fn sent_by(table: u64, row: u32) -> u64 {
        launches::sent_by(table, row)
    }

    fn size(&self) -> Option<[u32; 3]> {
        match &self.program.io {
            StageIo::Cs(io) => Some(io.threads.map(|n| n.max(1))),
            _ => None,
        }
    }

    fn users(&self) -> usize {
        match &self.program.io {
            StageIo::Cs(io) => usize::from(io.user_sgprs()).min(pengvin_shader::spirv::DISPATCH_THREADS as usize),
            _ => 0,
        }
    }

    fn shares(&self) -> bool {
        matches!(&self.program.io, StageIo::Cs(io) if io.lds_bytes() != 0)
    }

    fn groups(&self) -> Option<[u32; 3]> {
        match self.call {
            DrawCall::Dispatch(groups) if !groups.contains(&0) => Some(groups),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Shown {
    format: u32,
    mips: (u32, u32),
    layers: (u32, u32),
    plane: u32,
    picks: [u8; 4],
    size: [u32; 3],
}

static SHOWN: LazyLock<RwLock<FastMap<[u32; 8], Shown>>> = LazyLock::new(Default::default);

pub(in crate::d3d12x) fn shown(words: &[u32; 8], key: &ImageViewKey, desc: &ResourceDesc) {
    const VOLUME: u32 = 4;
    if key.min_lod != 0 || pengvin_core::gpu::nvidia::plan().is_none() {
        return;
    }
    let level = |side: u32| (side >> key.base_mip.min(31)).max(1);
    let depth = if desc.dimension == VOLUME { level(u32::from(desc.depth_or_array_size)) } else { 1 };
    let now = Shown {
        format: key.dxgi_format,
        mips: (key.base_mip, key.base_mip.saturating_add(key.mip_count.max(1))),
        layers: (key.base_layer, key.base_layer.saturating_add(key.layer_count.max(1))),
        plane: key.plane_slice,
        picks: std::array::from_fn(|k| (key.swizzle_mapping >> (3 * k) & 7) as u8),
        size: [level(u32::try_from(desc.width).unwrap_or(u32::MAX)), level(desc.height), depth],
    };
    if SHOWN.read().unwrap_or_else(|e| e.into_inner()).get(words) == Some(&now) {
        return;
    }
    let mut views = SHOWN.write().unwrap_or_else(|e| e.into_inner());
    if views.len() >= VIEWS {
        views.clear();
    }
    views.insert(*words, now);
}

impl Shown {
    fn texel(&self) -> Option<Texel> {
        let (grain, parts, whole) = match self.format {
            2 => (Grain::Word, 4, false),
            3 | 4 => (Grain::Word, 4, true),
            6 => (Grain::Word, 3, false),
            7 | 8 => (Grain::Word, 3, true),
            16 => (Grain::Word, 2, false),
            17 | 18 => (Grain::Word, 2, true),
            41 => (Grain::Word, 1, false),
            42 | 43 => (Grain::Word, 1, true),
            10 => (Grain::Half, 4, false),
            34 => (Grain::Half, 2, false),
            54 => (Grain::Half, 1, false),
            11 => (Grain::Unorm(16), 4, false),
            35 => (Grain::Unorm(16), 2, false),
            56 => (Grain::Unorm(16), 1, false),
            28 | 87 => (Grain::Unorm(8), 4, false),
            49 => (Grain::Unorm(8), 2, false),
            61 => (Grain::Unorm(8), 1, false),
            _ => return None,
        };
        Some(Texel::new(grain, parts, whole, self.picks))
    }

    fn deep(&self) -> u32 {
        self.size[2].max(self.layers.1 - self.layers.0)
    }

    fn covers(&self, sides: &[u32; 3]) -> bool {
        sides[0] <= self.size[0] && sides[1] <= self.size[1] && sides[2] <= self.deep()
    }

    fn meets(&self, other: &Self) -> bool {
        let over = |a: (u32, u32), b: (u32, u32)| a.0 < b.1 && b.0 < a.1;
        self.plane == other.plane && over(self.mips, other.mips) && over(self.layers, other.layers)
    }
}

struct Order {
    starts: Vec<u32>,
    later: Vec<u32>,
    home: Vec<u32>,
    held: Vec<SmallVec<[u32; 2]>>,
    level: Vec<u32>,
    log: Vec<(u32, u32)>,
    stack: Vec<u32>,
}

impl Order {
    fn new<'a>(count: usize, waits: &impl Fn(usize) -> &'a [u32]) -> Self {
        let mut starts = vec![0u32; count + 1];
        let mut level = vec![0u32; count];
        for at in 0..count {
            for &near in waits(at) {
                starts[near as usize + 1] += 1;
                level[at] = level[at].max(level[near as usize] + 1);
            }
        }
        for at in 0..count {
            starts[at + 1] += starts[at];
        }
        let mut next = starts.clone();
        let mut later = vec![0u32; starts[count] as usize];
        for at in 0..count {
            for &near in waits(at) {
                let to = &mut next[near as usize];
                later[*to as usize] = at as u32;
                *to += 1;
            }
        }
        Self {
            starts,
            later,
            home: (0..count as u32).collect(),
            held: (0..count as u32).map(|at| smallvec![at]).collect(),
            level,
            log: Vec::new(),
            stack: Vec::new(),
        }
    }

    fn near(&self, a: u32, b: u32) -> bool {
        let level = |at: u32| self.level[self.home[at as usize] as usize];
        level(a).abs_diff(level(b)) <= SLACK
    }

    fn join(&mut self, a: u32, b: u32) -> bool {
        let (a, b) = (self.home[a as usize], self.home[b as usize]);
        if a == b {
            return true;
        }
        let level = self.level[a as usize].max(self.level[b as usize]);
        let split = self.held[a as usize].len();
        let moved = std::mem::take(&mut self.held[b as usize]);
        for &at in &moved {
            self.home[at as usize] = a;
        }
        self.held[a as usize].extend_from_slice(&moved);
        self.log.clear();
        self.log.push((a, self.level[a as usize]));
        self.level[a as usize] = level;
        self.stack.clear();
        self.stack.push(a);
        if self.settle(a) {
            return true;
        }
        while let Some((at, level)) = self.log.pop() {
            self.level[at as usize] = level;
        }
        for &at in &moved {
            self.home[at as usize] = b;
        }
        self.held[a as usize].truncate(split);
        self.held[b as usize] = moved;
        false
    }

    fn settle(&mut self, root: u32) -> bool {
        let mut steps = 0;
        while let Some(group) = self.stack.pop() {
            let level = self.level[group as usize];
            for k in 0..self.held[group as usize].len() {
                let at = self.held[group as usize][k] as usize;
                for edge in self.starts[at] as usize..self.starts[at + 1] as usize {
                    let next = self.home[self.later[edge] as usize];
                    steps += 1;
                    if next == group || self.level[next as usize] > level {
                        continue;
                    }
                    if next == root || steps > STEPS {
                        return false;
                    }
                    self.log.push((next, self.level[next as usize]));
                    self.level[next as usize] = level + 1;
                    self.stack.push(next);
                }
            }
        }
        true
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct Shape {
    programs: SmallVec<[usize; MOST]>,
    relation: Relation,
}

type Made = Arc<OnceLock<Option<Arc<Binding>>>>;

enum State {
    Seen(u32),
    Asked(Made),
    Ready(Arc<Binding>),
    Refused,
}

struct Entry {
    programs: SmallVec<[Arc<CompactCompute>; MOST]>,
    state: State,
    frame: u64,
}

#[derive(Default)]
struct Known {
    shapes: HashMap<Shape, Entry>,
    dull: FastMap<u64, u64>,
}

static KNOWN: LazyLock<Mutex<Known>> = LazyLock::new(Default::default);
static ASKED: AtomicUsize = AtomicUsize::new(0);

static LANDED: AtomicU64 = AtomicU64::new(0);

pub(in crate::d3d12x) fn landed() -> u64 {
    LANDED.load(Acquire)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::d3d12x) enum Waiting {
    #[default]
    Nothing,
    Shader,
    Frames,
}

struct Flight(Made);

impl Drop for Flight {
    fn drop(&mut self) {
        let _ = self.0.set(None);
        ASKED.fetch_sub(1, Relaxed);
        LANDED.fetch_add(1, Release);
    }
}

fn ask(programs: SmallVec<[Arc<CompactCompute>; MOST]>, relation: Relation) -> Made {
    let made = Made::default();
    let flight = Flight(Arc::clone(&made));
    ASKED.fetch_add(1, Relaxed);
    compiler::specialize_soon(move || {
        let ids: SmallVec<[u32; MOST]> = programs.iter().map(|program| program.code.program_id()).collect();
        match pipeline::fused(&programs, &relation) {
            Ok(binding) => {
                tracing::info!(programs = format_args!("{ids:08x?}"), "passes joined into one shader");
                let _ = flight.0.set(Some(binding));
            }
            Err(why) => tracing::info!(programs = format_args!("{ids:08x?}"), %why, "passes left apart"),
        }
    });
    made
}

impl Known {
    fn find(&mut self, parts: &[Part<'_>], relation: Relation, now: u64) -> Option<Arc<Binding>> {
        let programs = parts.iter().map(|part| Arc::as_ptr(&part.launch.program) as usize).collect();
        let shape = Shape { programs, relation };
        let Some(entry) = self.shapes.get_mut(&shape) else {
            if self.shapes.len() >= KEPT {
                self.shapes.retain(|_, entry| now.saturating_sub(entry.frame) < OLD);
            }
            if self.shapes.len() < KEPT {
                let programs = parts.iter().map(|part| Arc::clone(&part.launch.program)).collect();
                self.shapes.insert(shape, Entry { programs, state: State::Seen(1), frame: now });
            }
            return None;
        };
        let fresh = std::mem::replace(&mut entry.frame, now) != now;
        let next = match &entry.state {
            State::Ready(binding) => return Some(Arc::clone(binding)),
            State::Refused => return None,
            State::Seen(times) if *times < WARM => State::Seen(times + u32::from(fresh)),
            State::Seen(_) if ASKED.load(Relaxed) >= FLYING => return None,
            State::Seen(_) => State::Asked(ask(entry.programs.clone(), shape.relation)),
            State::Asked(made) => match made.get() {
                None => return None,
                Some(Some(binding)) => State::Ready(Arc::clone(binding)),
                Some(None) => State::Refused,
            },
        };
        entry.state = next;
        match &entry.state {
            State::Ready(binding) => Some(Arc::clone(binding)),
            _ => None,
        }
    }

    fn waits_for(&self, parts: &[Part<'_>], relation: &Relation) -> Option<Waiting> {
        let programs = parts.iter().map(|part| Arc::as_ptr(&part.launch.program) as usize).collect();
        let shape = Shape { programs, relation: relation.clone() };
        match self.shapes.get(&shape).map(|entry| &entry.state) {
            Some(State::Refused) => None,
            Some(State::Seen(times)) if *times < WARM => Some(Waiting::Frames),
            _ => Some(Waiting::Shader),
        }
    }

    fn bored(&mut self, pair: u64, now: u64) {
        if self.dull.len() >= 8 * KEPT {
            self.dull.retain(|_, until| *until > now);
        }
        self.dull.insert(pair, now + DULL + pair % 64);
    }
}

struct Part<'a> {
    launch: &'a Launch,
    uses: &'a Uses,
    stage: &'a Stage,
    size: [u32; 3],
}

impl<'a> Part<'a> {
    fn of<B: Body>(pass: &'a Pass<B>) -> Option<Self> {
        let launch = pass.body.launch()?;
        if pass.kind != Kind::Compute || !pass.uses.unnamed_writes.is_empty() {
            return None;
        }
        let bound = &launch.bound.bound;
        if bound.native_compute || bound.compute_special || !bound.roots().is_empty() {
            return None;
        }
        let fits = match launch.call {
            DrawCall::Dispatch(groups) => !groups.contains(&0),
            DrawCall::DispatchIndirect { count, .. } => count == 1 && launch.threads.is_none(),
            _ => false,
        };
        let stage: &Stage = launch.program.code.stage(launch.program.wave64);
        if !fits || stage.rays() || stage.flat_writes {
            return None;
        }
        Some(Self { launch, uses: &pass.uses, stage, size: launch.size()? })
    }

    fn whole(&self) -> Option<[u32; 3]> {
        let groups = self.launch.groups()?;
        let mut out = [0; 3];
        for (out, (groups, size)) in out.iter_mut().zip(groups.into_iter().zip(self.size)) {
            *out = groups.checked_mul(size)?;
        }
        Some(out)
    }

    fn threads(&self) -> Option<[u32; 3]> {
        let whole = self.whole()?;
        Some(match self.launch.threads {
            Some(threads) => std::array::from_fn(|k| threads[k].min(whole[k])),
            None => whole,
        })
    }

    fn field(&self) -> Field {
        let wave64 = self.launch.program.wave64;
        match self.launch.call {
            DrawCall::DispatchIndirect { va, .. } => Field { wave64, at: va, sides: self.size },
            _ => Field { wave64, at: 0, sides: self.whole().unwrap_or_default().map(|n| n.next_multiple_of(16)) },
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Field {
    wave64: bool,
    at: u64,
    sides: [u32; 3],
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Spot {
    Image { id: u64, mip: u32, layer: u32, plane: u32 },
    Buffer(u64),
}

struct Touch {
    member: usize,
    seat: Option<(u8, u32)>,
    constant: bool,
    slot: Slot,
    image: Option<(u64, u32, u64)>,
    start: u64,
    end: u64,
    shown: Option<Shown>,
    spot: Option<Spot>,
}

impl Touch {
    fn plain(&self) -> bool {
        self.seat.is_some() && !self.constant
    }

    fn meets(&self, other: &Self) -> bool {
        if self.start >= other.end || other.start >= self.end {
            return false;
        }
        match (self.image, other.image, &self.shown, &other.shown) {
            (Some(a), Some(b), Some(mine), Some(other)) if a.2 == b.2 => mine.meets(other),
            _ => true,
        }
    }
}

fn words_of(row: &[u8; 32]) -> [u32; 8] {
    std::array::from_fn(|k| u32::from_le_bytes([row[4 * k], row[4 * k + 1], row[4 * k + 2], row[4 * k + 3]]))
}

struct Root {
    words: [u32; 64],
    used: usize,
}

impl Root {
    fn push(&mut self, words: &[u32]) -> Option<u8> {
        let (first, end) = (self.used, self.used + words.len());
        if end > MOST_WORDS {
            return None;
        }
        self.words[first..end].copy_from_slice(words);
        self.used = end;
        Some(first as u8)
    }
}

struct Related {
    relation: Relation,
    root: [u32; 64],
    call: DrawCall,
    saved: u64,
}

struct Domain {
    lead: usize,
    flat: [bool; 3],
    call: DrawCall,
    whole: Option<[u32; 3]>,
    limits: SmallVec<[Option<[u32; 3]>; MOST]>,
}

fn domain(parts: &[Part<'_>]) -> Option<Domain> {
    let first = parts.first()?;
    if parts.iter().any(|part| part.launch.program.wave64 != first.launch.program.wave64) {
        return None;
    }
    if let DrawCall::DispatchIndirect { va, .. } = first.launch.call {
        let same = |part: &Part<'_>| {
            part.size == first.size && matches!(part.launch.call, DrawCall::DispatchIndirect { va: other, .. } if other == va)
        };
        return parts.iter().all(same).then(|| Domain {
            lead: 0,
            flat: [false; 3],
            call: first.launch.call,
            whole: None,
            limits: parts.iter().map(|_| None).collect(),
        });
    }
    let volume = |sides: &[u32; 3]| sides.iter().fold(1u64, |all, &n| all.saturating_mul(u64::from(n)));
    let wholes: SmallVec<[[u32; 3]; MOST]> = parts.iter().map(Part::whole).collect::<Option<_>>()?;
    let reach: SmallVec<[[u32; 3]; MOST]> = parts.iter().map(Part::threads).collect::<Option<_>>()?;
    let weight = |at: usize| (volume(&wholes[at]), parts[at].launch.shares(), volume(&parts[at].size), std::cmp::Reverse(at));
    let lead = (0..parts.len()).max_by_key(|&at| weight(at))?;
    let whole = wholes[lead];
    if parts.iter().any(|part| part.launch.shares() && part.size != parts[lead].size) {
        return None;
    }
    if reach.iter().any(|sides| (0..3).any(|k| sides[k] > whole[k]) || 2 * volume(sides) < volume(&whole)) {
        return None;
    }
    let groups = parts[lead].launch.groups()?;
    Some(Domain {
        lead,
        flat: groups.map(|n| n == 1),
        call: DrawCall::Dispatch(groups),
        whole: Some(whole),
        limits: reach.iter().map(|&sides| (sides != whole).then_some(sides)).collect(),
    })
}

fn touched(parts: &[Part<'_>], views: &FastMap<[u32; 8], Shown>) -> Vec<Touch> {
    let mut out = Vec::new();
    for (member, part) in parts.iter().enumerate() {
        let first = out.len();
        for (slot, access) in part.uses.named() {
            let (start, bytes) = access.span.unwrap_or((0, 0));
            let shown = access.image.and_then(|_| views.get(&words_of(&slot.words)).copied());
            let spot = match (access.image, &shown) {
                (Some((.., id)), Some(shown)) => Some(Spot::Image { id, mip: shown.mips.0, layer: shown.layers.0, plane: shown.plane }),
                (Some(_), None) => None,
                (None, _) => Some(Spot::Buffer(start)),
            };
            out.push(Touch { member, seat: None, constant: false, slot, image: access.image, start, end: start.saturating_add(bytes), shown, spot });
        }
        let mut next = first;
        for (user, offset, constant) in part.stage.named() {
            let base = part.launch.root.get(usize::from(user)).map_or(0, |&word| u64::from(word & !3));
            if base == 0 {
                continue;
            }
            let at = base + u64::from(offset);
            let Some(k) = out[next..].iter().position(|touch| touch.slot.at == at) else { continue };
            (out[next + k].seat, out[next + k].constant) = (Some((user, offset)), constant);
            next += k + 1;
        }
    }
    out
}

fn relate(parts: &[Part<'_>], direct: &[[bool; MOST]; MOST], unread: &dyn Fn(u64, u64) -> bool) -> Option<Related> {
    let Domain { lead, flat, call, whole, limits } = domain(parts)?;
    let count = parts.len();
    let mut ordered = *direct;
    for k in 0..count {
        for a in 0..count {
            for b in 0..count {
                ordered[a][b] |= ordered[a][k] && ordered[k][b];
            }
        }
    }
    let after = |a: usize, b: usize| ordered[a][b] || ordered[b][a];
    let touches = touched(parts, &SHOWN.read().unwrap_or_else(|e| e.into_inner()));
    let mut tied: SmallVec<[Spot; 8]> = SmallVec::new();
    let mut handed = [[false; MOST]; MOST];
    for (k, a) in touches.iter().enumerate() {
        for b in &touches[..k] {
            if a.member == b.member || !(a.slot.write || b.slot.write) || !after(a.member, b.member) || !a.meets(b) {
                continue;
            }
            let spot = a.spot.filter(|_| a.spot == b.spot && a.plain() && b.plain())?;
            if !tied.contains(&spot) {
                tied.push(spot);
            }
            (handed[a.member][b.member], handed[b.member][a.member]) = (true, true);
        }
    }
    for a in 0..count {
        for b in 0..count {
            if direct[a][b] && !handed[a][b] {
                return None;
            }
        }
    }
    for a in touches.iter().filter(|touch| touch.spot.is_some_and(|spot| tied.contains(&spot))) {
        if !a.plain() || touches.iter().any(|b| b.spot != a.spot && b.meets(a)) {
            return None;
        }
    }
    let arguments = match call {
        DrawCall::DispatchIndirect { va, .. } => Some((va, va + ARGUMENTS)),
        _ => None,
    };
    for touch in touches.iter().filter(|touch| touch.slot.write) {
        if arguments.is_some_and(|(start, end)| touch.start < end && start < touch.end) {
            return None;
        }
        for (_, part) in parts.iter().enumerate().filter(|&(member, _)| after(member, touch.member)) {
            if touch.shown.is_none() && !part.uses.unnamed_constants.is_empty() {
                return None;
            }
            let reads = part.stage.pointers().iter().any(|&(user, from, bytes)| {
                let word = |at: usize| part.launch.root.get(at).copied().unwrap_or(0);
                let va = u64::from(word(usize::from(user)) & !3) | u64::from(word(usize::from(user) + 1) & 0xffff) << 32;
                let start = va + u64::from(from);
                va != 0 && start < touch.end && touch.start < start + u64::from(bytes)
            });
            if reads {
                return None;
            }
        }
    }
    for (member, part) in parts.iter().enumerate() {
        if (0..count).any(|other| after(member, other)) && (!part.uses.unnamed_reads.is_empty() || part.stage.hides()) {
            return None;
        }
    }

    let mut root = Root { words: [0; 64], used: 0 };
    let mut pointers: SmallVec<[(u64, u8); 8]> = SmallVec::new();
    let mut members: Vec<Member> = Vec::with_capacity(count);
    for (part, limit) in parts.iter().zip(&limits) {
        let given = &part.launch.root[..part.launch.users()];
        let mut map = vec![u8::MAX; given.len()];
        let mut own: SmallVec<[(u64, usize); 8]> = SmallVec::new();
        for &(user, ..) in part.stage.pointers() {
            let at = usize::from(user);
            if at + 1 >= given.len() || map[at] != u8::MAX || map[at + 1] != u8::MAX || own.iter().any(|held| held.1.abs_diff(at) < 2) {
                continue;
            }
            let value = u64::from(given[at]) | u64::from(given[at + 1]) << 32;
            match pointers.iter().find(|held| value != 0 && held.0 == value) {
                Some(&(_, word)) => (map[at], map[at + 1]) = (word, word + 1),
                None => own.push((value, at)),
            }
        }
        for (at, &word) in given.iter().enumerate() {
            if map[at] == u8::MAX {
                map[at] = root.push(&[word])?;
            }
        }
        pointers.extend(own.into_iter().filter(|&(value, at)| value != 0 && map[at + 1] == map[at] + 1).map(|(value, at)| (value, map[at])));
        let threads = match limit {
            Some(sides) => Some(root.push(sides)?),
            None => None,
        };
        let partial = limit.is_some_and(|sides| (0..3).any(|k| !sides[k].is_multiple_of(part.size[k])));
        members.push(Member { root: map, links: Vec::new(), threads, partial });
    }

    let mut extents: SmallVec<[Option<u8>; 8]> = SmallVec::new();
    for spot in &tied {
        let shown = touches.iter().find(|touch| touch.spot == Some(*spot)).and_then(|touch| touch.shown);
        extents.push(match shown {
            Some(shown) if !whole.is_some_and(|sides| shown.covers(&sides)) => {
                let [w, h, _] = shown.size;
                if shown.deep() != 1 || w > WIDEST || h > WIDEST {
                    return None;
                }
                Some(root.push(&[w | h << 16])?)
            }
            _ => None,
        });
    }

    let most = whole.map_or(u64::MAX, |sides| sides.iter().fold(TEXEL, |all, &n| all.saturating_mul(u64::from(n))));
    let mut saved = 0u64;
    let mut views: Vec<(&[u8; 32], usize)> = Vec::new();
    for touch in &touches {
        let Some((user, offset)) = touch.seat else { continue };
        let bytes = (touch.end - touch.start).min(most);
        let view = match views.iter().position(|held| *held.0 == touch.slot.words) {
            Some(at) => {
                if views[at].1 != touch.member && !touch.slot.write {
                    saved = saved.saturating_add(bytes / 4);
                }
                at
            }
            None => {
                views.push((&touch.slot.words, touch.member));
                views.len() - 1
            }
        };
        let tie = touch.spot.and_then(|spot| tied.iter().position(|held| *held == spot));
        if tie.is_some() && !touch.slot.write {
            saved = saved.saturating_add(bytes);
        }
        let texel = match (tie, &touch.shown) {
            (None, _) => None,
            (Some(_), Some(shown)) => shown.texel(),
            (Some(_), None) => {
                let [a, b, c, d, rest @ ..] = words_of(&touch.slot.words);
                Texel::of_buffer(descriptors::mirror::buffer::view([a, b, c, d], || rest)[3])
            }
        };
        members[touch.member].links.push(Link {
            user,
            offset,
            view: view as u16,
            memory: tie.map_or(0, |tie| tie as u16 + 1),
            texel,
            extent: tie.and_then(|tie| extents[tie]),
            written: touches.iter().any(|other| other.slot.write && other.meets(touch)),
        });
    }
    let lost = tied
        .iter()
        .enumerate()
        .filter(|&(_, spot)| {
            let held = touches.iter().filter(|touch| touch.spot == Some(*spot));
            let (start, end) = held.fold((u64::MAX, 0), |(start, end), touch| (start.min(touch.start), end.max(touch.end)));
            unread(start, end)
        })
        .map(|(tie, _)| tie as u16 + 1)
        .collect();
    Some(Related {
        relation: Relation { lead: lead as u8, flat, words: root.used as u8, members, lost },
        root: root.words,
        call,
        saved,
    })
}

struct Chain {
    members: SmallVec<[u32; MOST]>,
    made: Option<(Arc<Binding>, Related)>,
}

struct Joiner<'a, B, P, W, F> {
    count: usize,
    pass: P,
    waits: W,
    fate: F,
    order: Order,
    card: &'static Plan,
    now: u64,
    waiting: Waiting,
    of: std::marker::PhantomData<&'a B>,
}

impl<'a, B, P, W, F> Joiner<'a, B, P, W, F>
where
    B: Body + 'a,
    P: Fn(usize) -> &'a Pass<B>,
    W: Fn(usize) -> &'a [u32],
    F: Fn(usize, (u64, u64)) -> Fate,
{
    fn launch(&self, at: u32) -> Option<&'a Launch> {
        (self.pass)(at as usize).body.launch()
    }

    fn waited(&self, a: u32, b: u32) -> bool {
        (self.waits)(a.max(b) as usize).contains(&a.min(b))
    }

    fn unread(&self, members: &[u32], start: u64, end: u64) -> bool {
        let first = members.iter().copied().min().unwrap_or(0) as usize;
        (first..self.count)
            .filter(|&at| !members.contains(&(at as u32)))
            .map(|at| (self.fate)(at, (start, end)))
            .find(|&fate| fate != Fate::Kept)
            == Some(Fate::Replaced)
    }

    fn pair(&self, members: &[u32], at: u32) -> u64 {
        let mut hasher = DefaultHasher::new();
        for &member in members.iter().chain([&at]) {
            if let Some(launch) = self.launch(member) {
                launch.pso.hash(&mut hasher);
                launch.groups().hash(&mut hasher);
                launch.threads.is_some().hash(&mut hasher);
            }
            self.waited(member, at).hash(&mut hasher);
        }
        hasher.finish()
    }

    fn extend(&mut self, known: &mut Known, chain: &Chain, at: u32) -> Option<(Arc<Binding>, Related)> {
        let last = *chain.members.last()?;
        if chain.members.len() >= MOST || at - last > NEAR || !self.order.near(last, at) {
            return None;
        }
        let pair = self.pair(&chain.members, at);
        if known.dull.get(&pair).is_some_and(|&until| until > self.now) {
            return None;
        }
        let members: SmallVec<[u32; MOST]> = chain.members.iter().copied().chain([at]).collect();
        let parts: Option<SmallVec<[Part<'_>; MOST]>> = members.iter().map(|&at| Part::of((self.pass)(at as usize))).collect();
        let Some(parts) = parts else {
            sends::note(Note::ApartUnfit);
            return None;
        };
        let mut direct = [[false; MOST]; MOST];
        for (b, &later) in members.iter().enumerate() {
            for (a, &before) in members[..b].iter().enumerate() {
                direct[a][b] = self.waited(before, later);
            }
        }
        let Some(related) = relate(&parts, &direct, &|start, end| self.unread(&members, start, end)) else {
            sends::note(Note::ApartUnlike);
            known.bored(pair, self.now);
            return None;
        };
        let drained = if direct.iter().flatten().any(|&direct| direct) { cost::BUBBLE } else { 0 };
        if drained + cost::moved_ns(self.card, related.saved) < LEAST {
            sends::note(Note::ApartCheap);
            known.bored(pair, self.now);
            return None;
        }
        let Some(binding) = known.find(&parts, related.relation.clone(), self.now) else {
            match known.waits_for(&parts, &related.relation) {
                Some(waiting) => {
                    sends::note(Note::ApartWaiting);
                    self.waiting = self.waiting.max(waiting);
                }
                None => {
                    sends::note(Note::ApartRefused);
                    known.bored(pair, self.now);
                }
            }
            return None;
        };
        self.order.join(last, at).then_some((binding, related))
    }

    fn chains(&mut self) -> Vec<Chain> {
        let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
        let mut chains: Vec<Chain> = Vec::new();
        let mut home = vec![u32::MAX; self.count];
        let mut lately: FastMap<Field, SmallVec<[u32; 2]>> = FastMap::default();
        for at in 0..self.count as u32 {
            let Some(part) = Part::of((self.pass)(at as usize)) else { continue };
            let field = part.field();
            let mut tries: SmallVec<[u32; TRIES]> = SmallVec::new();
            let before = (self.waits)(at as usize).iter().rev().map(|&near| home[near as usize]);
            let beside = lately.get(&field).into_iter().flatten().rev().copied();
            for chain in before.chain(beside).filter(|&chain| chain != u32::MAX) {
                if tries.len() < TRIES && !tries.contains(&chain) {
                    tries.push(chain);
                }
            }
            let found = tries.into_iter().find_map(|chain| Some((chain, self.extend(&mut known, &chains[chain as usize], at)?)));
            let chain = match found {
                Some((chain, made)) => {
                    let held = &mut chains[chain as usize];
                    held.members.push(at);
                    held.made = Some(made);
                    chain
                }
                None => {
                    chains.push(Chain { members: smallvec![at], made: None });
                    chains.len() as u32 - 1
                }
            };
            home[at as usize] = chain;
            let lately = lately.entry(field).or_default();
            if lately.last() != Some(&chain) {
                if lately.len() == 2 {
                    lately.remove(0);
                }
                lately.push(chain);
            }
        }
        chains.retain(|chain| chain.made.is_some());
        chains
    }

    fn pass(&self, members: SmallVec<[u32; 8]>, lead: u32, launch: Launch) -> Join<B> {
        let first = (self.pass)(members[0] as usize);
        let main = (self.pass)(lead as usize);
        let mut uses = Uses::default();
        let (mut units, mut work) = (main.units, Work::default());
        for &at in &members {
            let pass = (self.pass)(at as usize);
            units = units.with(pass.units);
            uses.spans.extend(pass.uses.spans.iter().copied());
            uses.unnamed_constants = uses.unnamed_constants.with(pass.uses.unnamed_constants);
            uses.unnamed_reads = uses.unnamed_reads.with(pass.uses.unnamed_reads);
            uses.unnamed_writes = uses.unnamed_writes.with(pass.uses.unnamed_writes);
            work.instructions = work.instructions.saturating_add(pass.work.instructions);
            work.bytes = work.bytes.saturating_add(pass.work.bytes);
            work.textures = work.textures.saturating_add(pass.work.textures);
            work.ray_tests = work.ray_tests.saturating_add(pass.work.ray_tests);
            work.serial_cycles = work.serial_cycles.saturating_add(pass.work.serial_cycles);
        }
        let pass = Pass { kind: Kind::Compute, family: main.family, units, uses, work, program: main.program, place: first.place, body: B::of(launch) };
        Join { members, pass }
    }

    fn chain(&self, chain: Chain) -> Option<Join<B>> {
        let (binding, related) = chain.made?;
        let lead = *chain.members.get(usize::from(related.relation.lead))?;
        let main = self.launch(lead)?;
        let launch = Launch {
            program: Arc::clone(&main.program),
            pso: main.pso,
            shader: binding.bound.shaders()[0],
            bound: binding,
            root: related.root,
            bytes: 4 * u32::from(related.relation.words),
            threads: None,
            call: related.call,
            sized: None,
            tag: main.tag,
        };
        Some(self.pass(chain.members.iter().copied().collect(), lead, launch))
    }
}

pub(in crate::d3d12x) fn chosen<B: Body>(body: &B) -> bool {
    body.launch().is_some_and(|launch| matches!(launch.call, DrawCall::DispatchIndirect { .. }))
}

pub(in crate::d3d12x) fn joins<'a, B: Body + 'a>(
    count: usize,
    pass: impl Fn(usize) -> &'a Pass<B>,
    waits: impl Fn(usize) -> &'a [u32],
    fate: impl Fn(usize, (u64, u64)) -> Fate,
) -> (Vec<Join<B>>, Waiting) {
    let Some(card) = pengvin_core::gpu::nvidia::plan() else { return (Vec::new(), Waiting::Nothing) };
    if (0..count).filter(|&at| pass(at).body.launch().is_some()).nth(1).is_none() {
        return (Vec::new(), Waiting::Nothing);
    }
    let order = Order::new(count, &waits);
    let now = crate::frame::current();
    let mut joiner = Joiner { count, pass, waits, fate, order, card, now, waiting: Waiting::Nothing, of: std::marker::PhantomData::<&'a B> };
    let chains = joiner.chains();
    let out = chains.into_iter().filter_map(|chain| joiner.chain(chain)).collect();
    (out, joiner.waiting)
}
