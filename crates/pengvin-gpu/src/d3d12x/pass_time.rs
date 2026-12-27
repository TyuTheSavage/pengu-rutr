use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use super::backend::{self, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VkBackend, VkCommandBuffer, VkQueryPool};
use super::frame::pass::Kind;
use super::marks::InternalSite;
use crate::vk::{ffi, sent};
use super::objects::Bound;

const STAMPS: u32 = 1 << 17;
const COUNTS: u32 = 1 << 15;
const DETAILED: usize = 512;
const PIXEL_SHADER_INVOCATIONS: u32 = 0x80;
const DRAW: u64 = 1 << 32;
const PASS: u64 = 1 << 40;
const END: u64 = u64::MAX;
const COPYING: u8 = 2;
const MESHING: u8 = 4;

const OFF: u8 = 0;
const TIMING: u8 = 1;
const COUNTING: u8 = 2;
const HOLDING: u8 = 3;

pub const SMALL_DISPATCHES: &str = "small dispatches";
pub const OTHER_DRAWS: &str = "other draws";
pub const COPIES: &str = "copies and twins";
pub const OURS: &str = "our own kernels";
pub const MESHES: &str = "meshes in compute";
const MIXED: &str = "mixed dispatch passes";
const INNER: [&str; 5] = ["upscale", "acceleration structures", "our uploads", "textures retiled", "copies to the title's RAM"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Detail {
    Passes,
    Programs,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Spent {
    pub pass: &'static str,
    pub program: u32,
    pub ns: u64,
    pub beside_ns: u64,
    pub share_ns: u64,
    pub times: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Drawn {
    pub pass: &'static str,
    pub program: u32,
    pub shaded: u64,
    pub shown: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Pixels {
    pub rows: Vec<Drawn>,
    pub skipped: u32,
    pub lost: u32,
    pub full: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Copied {
    pub what: &'static str,
    pub detail: String,
    pub queue: &'static str,
    pub times: u32,
    pub between_draws: u32,
    pub bytes: u64,
    pub ns: u64,
    pub beside_ns: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Taken {
    pub rows: Vec<Spent>,
    pub stamps: u32,
    pub copy_bytes: u64,
    pub copy_ns: u64,
    pub copied: Vec<Copied>,
    pub timeline: Timeline,
    pub segments: Vec<Segment>,
    pub paths: Vec<(&'static str, u64, u64)>,
    pub selections: [u64; 2],
    pub lost: u32,
    pub full: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Timeline {
    pub span_ns: u64,
    pub covered_ns: u64,
    pub overlap_ns: u64,
    pub largest_gap_ns: u64,
    pub unassigned_ns: u64,
    pub queues: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Segment {
    pub frame: u64,
    pub pass: &'static str,
    pub path: &'static str,
    pub programs: [u32; 4],
    pub selection: Option<Selection>,
    pub ns: u64,
    pub share_ns: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub struct Selection {
    pub word: u8,
    pub mask: u32,
    pub value: u32,
    pub specialized: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Tag {
    programs: [u32; 4],
    selection: Option<Selection>,
    path: u8,
}

const PATHS: [&str; 10] = ["all", "draw", "mesh", "stream", "dispatch", "native", "merged", "grid", "materials", "held"];

static SELECTIONS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static ENTRIES: [AtomicU64; PATHS.len()] = [const { AtomicU64::new(0) }; PATHS.len()];
static ROWS: [AtomicU64; PATHS.len()] = [const { AtomicU64::new(0) }; PATHS.len()];

fn entered(path: u8, rows: usize) {
    ENTRIES[path as usize].fetch_add(1, Relaxed);
    ROWS[path as usize].fetch_add(rows as u64, Relaxed);
}

struct Location {
    programs: [AtomicU32; 4],
    selector: AtomicU32,
    mask_value: AtomicU64,
    path: AtomicU8,
    opens: AtomicBool,
    frame: AtomicU64,
    copy_bytes: AtomicU64,
}

struct Names {
    passes: Vec<&'static str>,
    programs: Vec<(u32, u8)>,
    inner: u8,
}

#[derive(Clone, Copy)]
struct Last {
    what: u64,
    tag: Tag,
    at: u32,
}

#[derive(Clone, Copy)]
pub(crate) enum Inner {
    Upscaler,
    Structures,
    Uploads,
    Retiles,
    Readbacks,
}

struct Clock {
    vk: &'static VkBackend,
    pool: VkQueryPool,
    reset: ffi::PFN_vkResetQueryPool,
    copies: bool,
    cmds: Box<[AtomicU64]>,
    locations: Box<[Location]>,
    whats: Box<[AtomicU64]>,
}

struct Tally {
    vk: &'static VkBackend,
    shaded: VkQueryPool,
    shown: VkQueryPool,
    whats: Box<[AtomicU64]>,
}

static CLOCK: OnceLock<Option<Clock>> = OnceLock::new();
static TALLY: OnceLock<Option<Tally>> = OnceLock::new();
static STATE: AtomicU8 = AtomicU8::new(OFF);
static PROGRAMS: AtomicBool = AtomicBool::new(false);
static NEXT: AtomicU32 = AtomicU32::new(0);
static COUNTED: AtomicU32 = AtomicU32::new(0);
static SKIPPED: AtomicU32 = AtomicU32::new(0);
static TALLIES: AtomicU32 = AtomicU32::new(0);
static OPEN: Mutex<BTreeMap<u64, Last>> = Mutex::new(BTreeMap::new());
static LISTS: AtomicU32 = AtomicU32::new(0);
static DETAILS: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn opened() -> MutexGuard<'static, BTreeMap<u64, Last>> {
    OPEN.lock().unwrap_or_else(|e| e.into_inner())
}

fn details() -> MutexGuard<'static, Vec<String>> {
    DETAILS.lock().unwrap_or_else(|e| e.into_inner())
}

thread_local! {
    static DETAIL: Cell<u32> = const { Cell::new(0) };
    static NAMED: Cell<(u64, u32, u8)> = const { Cell::new((u64::MAX, 0, 0)) };
    static DRAWN: Cell<(u32, u64)> = const { Cell::new((0, 0)) };
}

fn names() -> &'static Names {
    static NAMES: OnceLock<Names> = OnceLock::new();
    NAMES.get_or_init(|| {
        let mut passes = vec![SMALL_DISPATCHES, OTHER_DRAWS, COPIES, OURS, MESHES];
        let mut programs = Vec::new();
        for line in include_str!("passes.txt").lines() {
            let Some((name, ids)) = line.split_once(": ") else { continue };
            let pass = passes.len() as u8;
            passes.push(name);
            programs.extend(ids.split(' ').filter_map(|id| Some((u32::from_str_radix(id, 16).ok()?, pass))));
        }
        passes.push(MIXED);
        let inner = passes.len() as u8;
        passes.extend(INNER);
        programs.sort_unstable();
        Names { passes, programs, inner }
    })
}

fn named(program: u32) -> Option<u8> {
    let names = names();
    names.programs.binary_search_by_key(&program, |&(id, _)| id).ok().map(|at| names.programs[at].1)
}

fn copies(what: u64) -> bool {
    let (pass, names) = (what / PASS, names());
    pass == u64::from(COPYING) || pass > u64::from(names.inner + Inner::Structures as u8) && pass < names.passes.len() as u64
}

fn copy_named(what: u64) -> &'static str {
    let pass = what / PASS;
    if pass != u64::from(COPYING) {
        return names().passes[pass as usize];
    }
    let name = InternalSite::from_code(what as u32).map_or(COPIES, InternalSite::name);
    name.rsplit("::").next().unwrap_or(name)
}

pub fn number(name: &str) -> Option<u8> {
    names().passes.iter().position(|pass| *pass == name).map(|at| at as u8)
}

fn drawn_in(phase: &str) -> Option<u8> {
    number(match phase {
        "terrain virtual texture" => "weathering",
        "lighting" => "tiled lighting",
        _ if phase.starts_with("g-buffer") => "g-buffer and depth",
        _ if phase.contains("shadows") && !phase.starts_with("ray-traced") => "drawn shadows",
        _ if phase.starts_with("scene") || phase.starts_with("water") => "transparency",
        _ => return None,
    })
}

pub fn pass_of(program: u32, draw: bool, phase: Option<&str>) -> &'static str {
    names().passes[usize::from(classed(program, draw, phase))]
}

fn classed(program: u32, draw: bool, phase: Option<&str>) -> u8 {
    named(program).or_else(|| drawn_in(phase.filter(|_| draw)?)).unwrap_or(u8::from(draw))
}

fn open() -> Option<Clock> {
    let vk = backend::get()?;
    let reset = vk.ctx.dev.reset_query_pool.filter(|_| vk.ctx.host_query_reset)?;
    let graphics = vk.queue_family(backend::QueueKind::from_d3d12(0)?);
    if !vk.supports_clock_query(graphics) {
        return None;
    }
    let pool = vk.create_query_pool(backend::VK_QUERY_TYPE_TIMESTAMP, STAMPS, 0)?;
    let blank = || (0..STAMPS).map(|_| AtomicU64::new(0)).collect::<Vec<_>>().into_boxed_slice();
    let copies = vk.ctx.queue_families.iter().all(|family| family.timestampValidBits != 0);
    let locations = (0..STAMPS).map(|_| Location {
        programs: Default::default(),
        selector: AtomicU32::new(0),
        mask_value: AtomicU64::new(0),
        path: AtomicU8::new(0),
        opens: AtomicBool::new(false),
        frame: AtomicU64::new(0),
        copy_bytes: AtomicU64::new(0),
    }).collect();
    Some(Clock { vk, pool, reset, copies, cmds: blank(), whats: blank(), locations })
}

fn open_tally() -> Option<Tally> {
    let vk = backend::get()?;
    if !vk.ctx.host_query_reset || !vk.ctx.pipeline_statistics_query {
        return None;
    }
    let shown = vk.create_query_pool(backend::VK_QUERY_TYPE_OCCLUSION, COUNTS, 0)?;
    let shaded = vk.create_query_pool(backend::VK_QUERY_TYPE_PIPELINE_STATISTICS, COUNTS, PIXEL_SHADER_INVOCATIONS)?;
    Some(Tally { vk, shaded, shown, whats: (0..COUNTS).map(|_| AtomicU64::new(0)).collect() })
}

pub fn sent_to_compute() -> Option<u64> {
    let vk = backend::initialized()?;
    if vk.compute_family == vk.graphics_family {
        return None;
    }
    let mut execution = pengvin_core::diagnostics::gpu::Execution::default();
    super::sync::progress(&mut execution);
    let lanes = execution.lanes.iter().enumerate();
    Some(lanes.filter(|&(lane, _)| vk.lane_family(lane) == vk.compute_family).map(|(_, lane)| lane.submitted).sum())
}

pub fn start(detail: Detail) -> bool {
    let Some(clock) = CLOCK.get_or_init(open) else { return false };
    names();
    unsafe { (clock.reset)(clock.vk.device, clock.pool, 0, STAMPS) };
    PROGRAMS.store(detail == Detail::Programs, Relaxed);
    details().clear();
    opened().clear();
    LISTS.store(0, Relaxed);
    NEXT.store(0, Relaxed);
    for counter in ENTRIES.iter().chain(&ROWS).chain(&SELECTIONS) {
        counter.store(0, Relaxed);
    }
    sent::start_sample();
    STATE.store(TIMING, Release);
    true
}

pub fn count_pixels() -> bool {
    let Some(tally) = TALLY.get_or_init(open_tally) else { return false };
    tally.vk.reset_query_pool(tally.shaded, COUNTS);
    tally.vk.reset_query_pool(tally.shown, COUNTS);
    PROGRAMS.store(true, Relaxed);
    COUNTED.store(0, Relaxed);
    SKIPPED.store(0, Relaxed);
    TALLIES.fetch_add(1, Relaxed);
    STATE.store(COUNTING, Release);
    true
}

pub fn hold() {
    PROGRAMS.store(true, Relaxed);
    STATE.store(HOLDING, Release);
}

pub fn stop() {
    STATE.store(OFF, Release);
}

fn full(state: u8) {
    let _ = STATE.compare_exchange(state, OFF, Release, Relaxed);
}

#[inline(always)]
pub(super) fn active() -> bool {
    STATE.load(Relaxed) == TIMING
}

#[inline(always)]
pub(super) fn counting() -> bool {
    STATE.load(Relaxed) == COUNTING
}

pub(super) fn by_program() -> bool {
    matches!(STATE.load(Relaxed), TIMING | HOLDING) && PROGRAMS.load(Relaxed)
}

fn stamp(cmd: VkCommandBuffer, what: u64, tag: Tag) {
    if crate::vk::tape::is_reel(cmd) {
        return;
    }
    let tag = if PROGRAMS.load(Relaxed) { tag } else { Tag::default() };
    if let Some(s) = tag.selection {
        SELECTIONS[usize::from(s.specialized)].fetch_add(1, Relaxed);
    }
    let Some(clock) = CLOCK.get().and_then(Option::as_ref) else { return };
    let mut open = opened();
    let last = open.get(&(cmd as u64)).copied();
    if last.is_some_and(|last| (last.what, last.tag) == (what, tag)) {
        return;
    }
    let at = NEXT.fetch_add(1, Relaxed);
    if at >= STAMPS {
        drop(open);
        full(TIMING);
        return;
    }
    open.insert(cmd as u64, Last { what, tag, at });
    LISTS.store(open.len() as u32, Release);
    drop(open);
    write(clock, cmd, what, tag, at, last.is_none());
}

fn write(clock: &Clock, cmd: VkCommandBuffer, what: u64, tag: Tag, at: u32, opens: bool) {
    let location = &clock.locations[at as usize];
    location.opens.store(opens, Relaxed);
    location.copy_bytes.store(0, Relaxed);
    location.frame.store(crate::frame::current(), Relaxed);
    location.path.store(tag.path, Relaxed);
    let selector = tag.selection.map_or(0, |s| {
        location.mask_value.store(u64::from(s.mask) << 32 | u64::from(s.value), Relaxed);
        1 << 9 | u32::from(s.specialized) << 8 | u32::from(s.word)
    });
    location.selector.store(selector, Relaxed);
    for (slot, id) in location.programs.iter().zip(tag.programs) {
        slot.store(id, Relaxed);
    }
    clock.cmds[at as usize].store(cmd as u64, Relaxed);
    clock.whats[at as usize].store(what, Release);
    clock.vk.write_timestamp(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, clock.pool, at);
}

fn what(program: u32, draw: bool) -> u64 {
    let call = u64::from(program) | if draw { DRAW } else { 0 };
    let phase = pengvin_core::gpu::phase::current().filter(|_| draw);
    let known = NAMED.get();
    let pass = if (known.0, known.1) == (call, phase.unwrap_or(u32::MAX)) {
        known.2
    } else {
        let pass = classed(program, draw, phase.and_then(crate::frame::phase_name));
        NAMED.set((call, phase.unwrap_or(u32::MAX), pass));
        pass
    };
    u64::from(pass) * PASS | if PROGRAMS.load(Relaxed) { call } else { 0 }
}

#[inline]
pub(super) fn compute(cmd: VkCommandBuffer, bound: &Bound, material: impl FnOnce() -> Option<Selection>) {
    if active() {
        let path = if bound.variant().is_some() { 6 } else if bound.native_compute { 5 } else { 4 };
        let programs = bound.programs();
        let selection = if by_program() { material() } else { None };
        entered(path, 1);
        stamp(cmd, what(programs[0], false), Tag { programs, selection, path });
    }
}

#[inline]
pub(super) fn grouped(cmd: VkCommandBuffer, programs: [u32; 4], group: Group, rows: usize) {
    if active() {
        let path = group as u8;
        entered(path, rows);
        stamp(cmd, what(programs[0], false), Tag { programs, selection: None, path });
    }
}

pub(super) fn materials(cmd: VkCommandBuffer, mut ids: impl ExactSizeIterator<Item = u32>) {
    if !active() {
        return;
    }
    let rows = ids.len();
    let Some(first) = ids.next() else { return };
    let pass = classed(first, false, None);
    let mut others = ids.filter(|&id| id != first).peekable();
    if others.peek().is_none() {
        grouped(cmd, [first, 0, 0, 0], Group::Materials, rows);
        return;
    }
    let path = Group::Materials as u8;
    entered(path, rows);
    let label = if others.any(|id| classed(id, false, None) != pass) { number(MIXED).unwrap() } else { pass };
    stamp(cmd, u64::from(label) * PASS, Tag { path, ..Tag::default() });
}

#[inline]
pub(super) fn meshes(cmd: VkCommandBuffer, program: u32) {
    if active() {
        let what = u64::from(MESHING) * PASS | if PROGRAMS.load(Relaxed) { u64::from(program) } else { 0 };
        stamp(cmd, what, Tag { programs: [program, 0, 0, 0], selection: None, path: 3 });
    }
}

#[inline]
pub(super) fn planned(cmd: VkCommandBuffer, kind: Kind, program: Option<u64>) {
    if active() {
        time_planned(cmd, kind, program.map_or(0, |id| id as u32));
    }
}

#[cold]
fn time_planned(cmd: VkCommandBuffer, kind: Kind, program: u32) {
    let (pass, path) = match kind {
        Kind::Draws => (u64::from(classed(program, true, None)), 1),
        Kind::Compute if program != 0 => (u64::from(classed(program, false, None)), 4),
        Kind::Compute | Kind::Wall => (3, 0),
        Kind::Copy | Kind::Clear => (u64::from(COPYING), 0),
        Kind::Build => (u64::from(names().inner + Inner::Structures as u8), 0),
    };
    if path == 0 {
        if CLOCK.get().and_then(Option::as_ref).is_none_or(|clock| !clock.copies) {
            return;
        }
        stamp(cmd, pass * PASS, Tag::default());
        return;
    }
    entered(path, 1);
    let call = u64::from(program) | if kind == Kind::Draws { DRAW } else { 0 };
    let call = if PROGRAMS.load(Relaxed) { call } else { 0 };
    stamp(cmd, pass * PASS | call, Tag { programs: [program, 0, 0, 0], selection: None, path });
}

pub(super) enum Group {
    Grid = 7,
    Materials = 8,
    Held = 9,
}

#[inline]
pub(super) fn draws(cmd: VkCommandBuffer, bound: &Bound, material: impl FnOnce() -> Option<Selection>) {
    let state = STATE.load(Relaxed);
    if state == TIMING || state == COUNTING {
        let programs = bound.programs();
        let shown = programs.into_iter().find(|&id| named(id).is_some()).or_else(|| programs.into_iter().rfind(|id| *id != 0));
        let what = what(shown.unwrap_or(0), true);
        match state {
            TIMING => {
                let path = if bound.mesh_stream().is_some() { 3 } else if bound.stages().contains(&ffi::VK_SHADER_STAGE_MESH_BIT_EXT) { 2 } else { 1 };
                entered(path, 1);
                let selection = if by_program() { material() } else { None };
                stamp(cmd, what, Tag { programs, selection, path });
            }
            COUNTING => DRAWN.set((TALLIES.load(Relaxed), what)),
            _ => {}
        }
    }
}

#[cold]
pub(super) fn count(cmd: VkCommandBuffer, title_counts: bool) -> Option<u32> {
    let tally = TALLY.get()?.as_ref()?;
    let (tally_of, what) = DRAWN.get();
    if title_counts || tally_of != TALLIES.load(Relaxed) {
        SKIPPED.fetch_add(1, Relaxed);
        return None;
    }
    let at = COUNTED.fetch_add(1, Relaxed);
    if at >= COUNTS {
        full(COUNTING);
        return None;
    }
    tally.whats[at as usize].store(what, Release);
    unsafe {
        (tally.vk.fns.cmd_begin_query)(cmd, tally.shown, at, backend::VK_QUERY_CONTROL_PRECISE_BIT);
        (tally.vk.fns.cmd_begin_query)(cmd, tally.shaded, at, 0);
    }
    Some(at)
}

#[cold]
pub(super) fn counted(cmd: VkCommandBuffer, at: u32) {
    let Some(tally) = TALLY.get().and_then(Option::as_ref) else { return };
    unsafe {
        (tally.vk.fns.cmd_end_query)(cmd, tally.shaded, at);
        (tally.vk.fns.cmd_end_query)(cmd, tally.shown, at);
    }
}

#[inline]
pub(super) fn ours(cmd: VkCommandBuffer, site: InternalSite) {
    let detail = DETAIL.take();
    if !active() || CLOCK.get().and_then(Option::as_ref).is_none_or(|clock| !clock.copies) {
        return;
    }
    let pass = match site {
        InternalSite::GatherQueries
        | InternalSite::Predicate
        | InternalSite::TabledRecords
        | InternalSite::BatchRecords
        | InternalSite::RecordsHere => 3,
        _ => u64::from(COPYING),
    };
    stamp(cmd, pass * PASS | if PROGRAMS.load(Relaxed) { site as u64 } else { 0 }, Tag { programs: [0, detail, 0, 0], ..Tag::default() });
}

#[inline]
pub(crate) fn inner(cmd: VkCommandBuffer, work: Inner) {
    let detail = DETAIL.take();
    if active() && CLOCK.get().and_then(Option::as_ref).is_some_and(|clock| clock.copies) {
        stamp(cmd, u64::from(names().inner + work as u8) * PASS, Tag { programs: [0, detail, 0, 0], ..Tag::default() });
    }
}

#[inline]
pub(crate) fn about(detail: impl FnOnce() -> String) {
    if active() && PROGRAMS.load(Relaxed) {
        describe(detail());
    }
}

#[cold]
fn describe(detail: String) {
    let mut known = details();
    let at = known.iter().position(|one| *one == detail).unwrap_or(known.len());
    if at == known.len() {
        if at == DETAILED {
            return;
        }
        known.push(detail);
    }
    DETAIL.set(at as u32 + 1);
}

#[inline]
pub(crate) fn copied(cmd: VkCommandBuffer, bytes: u64) {
    if !active() || !PROGRAMS.load(Relaxed) {
        return;
    }
    if let Some(clock) = CLOCK.get().and_then(Option::as_ref)
        && let Some(last) = opened().get(&(cmd as u64)).copied()
        && copies(last.what)
        && let Some(location) = clock.locations.get(last.at as usize)
    {
        location.copy_bytes.fetch_add(bytes, Relaxed);
    }
}

#[inline]
pub(super) fn began(cmd: VkCommandBuffer) {
    if LISTS.load(Acquire) != 0 {
        left(cmd);
    }
}

fn left(cmd: VkCommandBuffer) -> bool {
    let mut open = opened();
    let was = open.remove(&(cmd as u64)).is_some();
    if was {
        LISTS.store(open.len() as u32, Release);
    }
    was
}

#[inline]
pub(super) fn ending(cmd: VkCommandBuffer) {
    if LISTS.load(Acquire) == 0 || !left(cmd) || NEXT.load(Relaxed) >= STAMPS {
        return;
    }
    let at = NEXT.fetch_add(1, Relaxed);
    if at < STAMPS && let Some(clock) = CLOCK.get().and_then(Option::as_ref) {
        write(clock, cmd, END, Tag::default(), at, false);
    }
}

fn results(vk: &VkBackend, pool: VkQueryPool, count: u32) -> Option<Vec<[u64; 2]>> {
    let mut values = vec![[0u64; 2]; count as usize];
    let result = unsafe {
        (vk.ctx.dev.get_query_pool_results)(
            vk.device,
            pool,
            0,
            count,
            size_of_val(&values[..]),
            values.as_mut_ptr().cast(),
            16,
            ffi::VK_QUERY_RESULT_64_BIT | ffi::VK_QUERY_RESULT_WITH_AVAILABILITY_BIT,
        )
    };
    matches!(result, ffi::VK_SUCCESS | ffi::VK_NOT_READY).then_some(values)
}

pub fn take_pixels() -> Option<Pixels> {
    let tally = TALLY.get()?.as_ref()?;
    let made = COUNTED.load(Acquire);
    let count = made.min(COUNTS);
    let mut pixels = Pixels { skipped: SKIPPED.load(Relaxed), full: made > COUNTS, ..Pixels::default() };
    if count == 0 {
        return Some(pixels);
    }
    let shaded = results(tally.vk, tally.shaded, count)?;
    let shown = results(tally.vk, tally.shown, count)?;
    let mut drawn: HashMap<u64, [u64; 2]> = HashMap::new();
    for ((what, &[shaded, a]), &[shown, b]) in tally.whats.iter().zip(&shaded).zip(&shown) {
        if a == 0 || b == 0 {
            pixels.lost += 1;
            continue;
        }
        let sum = drawn.entry(what.load(Acquire)).or_default();
        sum[0] += shaded;
        sum[1] += shown;
    }
    let names = &names().passes;
    pixels.rows = drawn
        .into_iter()
        .map(|(what, [shaded, shown])| Drawn { pass: names[(what / PASS) as usize], program: what as u32, shaded, shown })
        .collect();
    Some(pixels)
}

pub fn take() -> Option<Taken> {
    let queues = sent::take_sample();
    let clock = CLOCK.get()?.as_ref()?;
    let made = NEXT.load(Acquire);
    let count = made.min(STAMPS);
    let paths = PATHS.iter().enumerate().filter_map(|(at, name)| {
        let entries = ENTRIES[at].load(Relaxed);
        (entries > 0).then(|| (*name, entries, ROWS[at].load(Relaxed)))
    }).collect();
    let selections = SELECTIONS.each_ref().map(|n| n.load(Relaxed));
    let mut taken = Taken { stamps: count, full: made > STAMPS, paths, selections, ..Taken::default() };
    if count == 0 {
        return Some(taken);
    }
    let values = results(clock.vk, clock.pool, count)?;
    let mut open: HashMap<usize, (usize, u64, bool)> = HashMap::new();
    let mut spans = Vec::new();
    for (at, &[value, ready]) in values.iter().enumerate() {
        let what = clock.whats[at].load(Acquire);
        let cmd = clock.cmds[at].load(Relaxed) as usize;
        let opens = clock.locations[at].opens.load(Relaxed);
        let mut drew = false;
        if let Some((first, label, after_draw)) = open.remove(&cmd) {
            let [from, began] = values[first];
            let copying = copies(label);
            if !opens && began != 0 && ready != 0 && value >= from {
                let queue = queues.get(&cmd).copied().unwrap_or(0);
                let between_draws = copying && after_draw && what != END && what & DRAW != 0;
                spans.push(Span { first, label, from, to: value, queue, overlap: 0, share: 0.0, between_draws });
            } else {
                taken.lost += 1;
            }
            drew = !opens && if copying { after_draw } else { label & DRAW != 0 };
        }
        if what != END {
            open.insert(cmd, (at, what, drew));
        }
    }
    taken.lost += open.len() as u32;
    let period = f64::from(clock.vk.ctx.properties.limits.timestamp_period);
    let ns = |ticks: u64| (ticks as f64 * period).round() as u64;
    taken.timeline = timeline(&mut spans, ns);
    let names = &names().passes;
    let mut spent: HashMap<u64, (u64, u64, f64, u32)> = HashMap::new();
    let mut copied: HashMap<(u64, u32, &'static str), Copied> = HashMap::new();
    let kinds = queue_names(clock.vk);
    let known = details();
    for span in spans {
        let sum = spent.entry(span.label).or_default();
        sum.0 += span.to - span.from;
        sum.1 += span.overlap;
        sum.2 += span.share;
        sum.3 += 1;
        let location = &clock.locations[span.first];
        let path = location.path.load(Relaxed) as usize;
        let bytes = location.copy_bytes.load(Relaxed);
        let elapsed = ns(span.to - span.from);
        if copies(span.label) {
            let detail = location.programs[1].load(Relaxed);
            let queue = kinds.iter().find(|(queue, _)| *queue == span.queue).map_or("?", |&(_, name)| name);
            let row = copied.entry((span.label, detail, queue)).or_insert_with(|| Copied {
                what: copy_named(span.label),
                detail: (detail as usize).checked_sub(1).and_then(|at| known.get(at)).cloned().unwrap_or_default(),
                queue, times: 0, between_draws: 0, bytes: 0, ns: 0, beside_ns: 0,
            });
            row.times += 1;
            row.between_draws += u32::from(span.between_draws);
            row.bytes = row.bytes.saturating_add(bytes);
            row.ns += elapsed;
            row.beside_ns += ns(span.overlap);
        }
        if span.label == (u64::from(COPYING) * PASS | InternalSite::CopyMemory as u64) && bytes > 0 && elapsed > 0 {
            taken.copy_bytes = taken.copy_bytes.saturating_add(bytes);
            taken.copy_ns = taken.copy_ns.saturating_add(elapsed);
        }
        let selector = location.selector.load(Relaxed);
        let selection = (selector != 0).then(|| {
            let pair = location.mask_value.load(Relaxed);
            Selection { word: selector as u8, mask: (pair >> 32) as u32, value: pair as u32, specialized: selector & (1 << 8) != 0 }
        });
        taken.segments.push(Segment {
            selection,
            frame: location.frame.load(Relaxed),
            pass: names[(span.label / PASS) as usize],
            path: PATHS[path],
            programs: location.programs.each_ref().map(|id| id.load(Relaxed)),
            ns: elapsed,
            share_ns: (span.share * period).round() as u64,
        });
    }
    taken.rows = spent.into_iter().map(|(what, (ticks, beside, share, times))| Spent {
        pass: names[(what / PASS) as usize],
        program: what as u32,
        ns: ns(ticks),
        beside_ns: ns(beside),
        share_ns: (share * period).round() as u64,
        times,
    }).collect();
    taken.rows.sort_unstable_by_key(|s| (std::cmp::Reverse(s.ns), s.pass, s.program));
    taken.copied = copied.into_values().collect();
    taken.copied.sort_unstable_by(|a, b| b.ns.cmp(&a.ns).then_with(|| (a.what, &a.detail, a.queue).cmp(&(b.what, &b.detail, b.queue))));
    Some(taken)
}

fn queue_names(vk: &VkBackend) -> Vec<(usize, &'static str)> {
    vk.ctx.lanes().iter().map(|lane| {
        let name = match VkBackend::queue_kind_for_family(lane.family(), vk.graphics_family, vk.compute_family) {
            backend::QueueKind::Graphics => "graphics",
            backend::QueueKind::Compute => "compute",
            backend::QueueKind::Transfer => "copy",
        };
        (*lane.lock(), name)
    }).collect()
}

struct Span {
    first: usize,
    label: u64,
    from: u64,
    to: u64,
    queue: usize,
    overlap: u64,
    share: f64,
    between_draws: bool,
}

fn timeline(spans: &mut [Span], ns: impl Fn(u64) -> u64) -> Timeline {
    let mut edges: Vec<_> = spans.iter().enumerate().filter(|(_, span)| span.to > span.from)
        .flat_map(|(id, span)| [(span.from, true, id), (span.to, false, id)]).collect();
    edges.sort_unstable();
    let Some(&(start, _, _)) = edges.first() else { return Timeline::default() };
    let mut queues = HashMap::<usize, usize>::new();
    let (mut active, mut parallel, mut previous) = (0usize, 0usize, start);
    let (mut covered, mut unknown, mut overlap, mut largest, mut share) = (0, 0, 0, 0, 0.0);
    for (now, begins, id) in edges {
        let ticks = now - previous;
        if active == 0 {
            largest = largest.max(ticks);
        } else {
            covered += ticks;
            share += ticks as f64 / active as f64;
            if parallel >= 2 {
                overlap += ticks;
            }
            if queues.get(&0).copied().unwrap_or(0) > 0 {
                unknown += ticks;
            }
        }
        let span = &mut spans[id];
        let running = queues.entry(span.queue).or_default();
        if begins {
            active += 1;
            parallel += usize::from(span.queue != 0 && *running == 0);
            *running += 1;
            span.overlap = overlap;
            span.share = share;
        } else {
            active -= 1;
            *running -= 1;
            parallel -= usize::from(span.queue != 0 && *running == 0);
            span.overlap = if span.queue == 0 { 0 } else { overlap - span.overlap };
            span.share = share - span.share;
        }
        previous = now;
    }
    Timeline {
        span_ns: ns(previous - start),
        covered_ns: ns(covered),
        overlap_ns: ns(overlap),
        largest_gap_ns: ns(largest),
        unassigned_ns: ns(unknown),
        queues: queues.keys().filter(|&&queue| queue != 0).count() as u32,
    }
}
