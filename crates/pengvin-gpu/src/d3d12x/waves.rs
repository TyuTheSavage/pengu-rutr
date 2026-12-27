use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard};

use super::backend;
use super::objects::Bound;
use crate::vk::ffi::{
    VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_TASK_BIT_EXT, VK_SUCCESS, VkDevice, VkResult, VkShaderEXT, load_device_fn,
};

const SMS: usize = 512;
const COUNTED: u32 = 0;
const WITHOUT_ROW: u32 = 2;
const LIKELY_MHZ: std::ops::RangeInclusive<f64> = 100.0..=5000.0;

#[repr(C)]
struct Card {
    ns: u64,
    clocks: [u64; SMS],
    sms: u32,
    rows: u32,
    refused: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Row {
    waves: u64,
    cycles: u64,
    ended: u64,
    state: u32,
    registers: u32,
    fits: u32,
    instructions: u32,
}

type Get = unsafe extern "system" fn(VkDevice, u32, *mut Card, u32, *const VkShaderEXT, *mut Row) -> VkResult;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[repr(C)]
pub struct Activity {
    pub voting_lanes: u64,
    pub minority_lanes: u64,
    pub load_sectors: u64,
    pub load_bytes: u64,
    pub ttu_bundles: u64,
    pub ttu_lanes: u64,
    pub matrix_steps: u64,
    pub matrix_ops: u64,
}

impl Activity {
    fn since(self, previous: Self) -> Self {
        Self {
            voting_lanes: self.voting_lanes.wrapping_sub(previous.voting_lanes),
            minority_lanes: self.minority_lanes.wrapping_sub(previous.minority_lanes),
            load_sectors: self.load_sectors.wrapping_sub(previous.load_sectors),
            load_bytes: self.load_bytes.wrapping_sub(previous.load_bytes),
            ttu_bundles: self.ttu_bundles.wrapping_sub(previous.ttu_bundles),
            ttu_lanes: self.ttu_lanes.wrapping_sub(previous.ttu_lanes),
            matrix_steps: self.matrix_steps.wrapping_sub(previous.matrix_steps),
            matrix_ops: self.matrix_ops.wrapping_sub(previous.matrix_ops),
        }
    }
}

impl std::ops::AddAssign for Activity {
    fn add_assign(&mut self, other: Self) {
        self.voting_lanes += other.voting_lanes;
        self.minority_lanes += other.minority_lanes;
        self.load_sectors += other.load_sectors;
        self.load_bytes += other.load_bytes;
        self.ttu_bundles += other.ttu_bundles;
        self.ttu_lanes += other.ttu_lanes;
        self.matrix_steps += other.matrix_steps;
        self.matrix_ops += other.matrix_ops;
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[repr(C)]
pub struct Profile {
    #[serde(skip)]
    branches: u64,
    #[serde(skip)]
    activity: Activity,
    pub static_cycles: u64,
    pub spills: u32,
    pub fills: u32,
    pub scratch: u32,
    pub shared: u32,
    pub loads: u32,
    pub stores: u32,
    pub constants: u32,
    pub textures: u32,
    pub wait_sites: u32,
    pub ttu_go: u32,
    pub mma: u32,
    pub tensor_ops: u32,
}

type ProfileFn = unsafe extern "system" fn(VkDevice, u32, *mut Card, u32, *const VkShaderEXT, *mut Row, u32, *mut Profile) -> VkResult;

struct Used {
    programs: Vec<u32>,
    stage: u32,
    before: Option<(Row, Option<Profile>)>,
}

#[derive(Default)]
struct Watch {
    departed: u32,
    used: HashMap<VkShaderEXT, Used>,
    card: Option<Box<Card>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Waves {
    pub programs: Vec<u32>,
    pub stage: u32,
    pub waves: u64,
    pub lanes: u64,
    pub helpers: u64,
    pub ended: u64,
    pub cycles: u64,
    pub registers: u32,
    pub fits: u32,
    pub instructions: u32,
    pub profile: Option<Profile>,
    pub activity: Option<Activity>,
    pub branch_samples: u64,
    pub splits: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Taken {
    pub rows: Vec<Waves>,
    pub sms: u32,
    pub busy_sms: u32,
    pub mhz: Option<f64>,
    pub missed: u32,
    pub refused: u32,
}

static WATCHING: AtomicBool = AtomicBool::new(false);
static TURN: AtomicU64 = AtomicU64::new(1);
static WATCH: Mutex<Option<Watch>> = Mutex::new(None);

thread_local! {
    static LAST: Cell<(u64, VkShaderEXT, u32)> = const { Cell::new((0, 0, 0)) };
}

fn held() -> MutexGuard<'static, Option<Watch>> {
    WATCH.lock().unwrap_or_else(|e| e.into_inner())
}

fn getter() -> Option<(VkDevice, Get)> {
    let vk = backend::initialized()?;
    let get = unsafe { load_device_fn::<Get>(vk.ctx.inst.get_device_proc_addr, vk.device, c"vkGetNvkWavesPENGVIN") }?;
    Some((vk.device, get))
}

fn profiles() -> Option<(VkDevice, ProfileFn)> {
    let vk = backend::initialized()?;
    let get = unsafe { load_device_fn::<ProfileFn>(vk.ctx.inst.get_device_proc_addr, vk.device, c"vkGetNvkProgramProfilePENGVIN") }?;
    Some((vk.device, get))
}

pub fn watch() -> bool {
    start(getter().is_some())
}

pub fn watch_programs() -> bool {
    start(profiles().is_some())
}

fn start(available: bool) -> bool {
    if !available {
        return false;
    }
    *held() = Some(Watch::default());
    TURN.fetch_add(1, Relaxed);
    WATCHING.store(true, Relaxed);
    true
}

pub fn stop() {
    WATCHING.store(false, Relaxed);
    *held() = None;
}

#[inline]
fn watching() -> bool {
    WATCHING.load(Relaxed)
}

#[cold]
fn note(shader: VkShaderEXT, stage: u32, program: u32) {
    let turn = TURN.load(Relaxed);
    if shader == 0 || LAST.replace((turn, shader, program)) == (turn, shader, program) {
        return;
    }
    let mut held = held();
    let Some(watch) = held.as_mut() else { return };
    let used = watch.used.entry(shader).or_insert_with(|| Used { programs: Vec::new(), stage, before: None });
    if program != 0
        && let Err(at) = used.programs.binary_search(&program)
    {
        used.programs.insert(at, program);
    }
}

#[inline]
pub(super) fn dispatched(shader: VkShaderEXT, program: u32) {
    if watching() {
        note(shader, VK_SHADER_STAGE_COMPUTE_BIT, program);
    }
}

#[inline]
pub(super) fn drawn(bound: &Bound) {
    if watching() {
        drawing(bound);
    }
}

#[cold]
fn drawing(bound: &Bound) {
    let programs = bound.programs();
    let last = programs.into_iter().rfind(|id| *id != 0).unwrap_or(0);
    let amplified = bound.stages().iter().zip(bound.shaders()).any(|(stage, shader)| *stage == VK_SHADER_STAGE_TASK_BIT_EXT && *shader != 0);
    let geometry = programs[usize::from(amplified)];
    for (&stage, &shader) in bound.stages().iter().zip(bound.shaders()) {
        let program = match stage {
            VK_SHADER_STAGE_FRAGMENT_BIT => last,
            VK_SHADER_STAGE_TASK_BIT_EXT => programs[0],
            _ => geometry,
        };
        note(shader, stage, program);
    }
    if let Some((_, mesh)) = bound.mesh_stream() {
        for shader in bound.steps().into_iter().flatten().chain([mesh.shader()]) {
            note(shader, VK_SHADER_STAGE_COMPUTE_BIT, geometry);
        }
    }
}

pub(super) fn gone(shader: VkShaderEXT) {
    if watching()
        && let Some(watch) = held().as_mut()
    {
        if watch.used.remove(&shader).is_some() {
            watch.departed = watch.departed.saturating_add(1);
        }
        TURN.fetch_add(1, Relaxed);
    }
}

type Measured = (VkShaderEXT, Row, Option<Profile>);

fn read(watch: &Watch, clock: bool) -> Option<(Box<Card>, Vec<Measured>)> {
    let shaders: Vec<VkShaderEXT> = watch.used.keys().copied().collect();
    let mut rows = vec![Row::default(); shaders.len()];
    let mut card = Box::new(Card { ns: 0, clocks: [0; SMS], sms: 0, rows: 0, refused: 0, _pad: 0 });
    let mut details = Vec::new();
    let count = shaders.len() as u32;
    let size = size_of::<Card>() as u32;
    let mut result = if let Some((device, get)) = profiles() {
        details.resize(shaders.len(), Profile::default());
        let card = if clock { &raw mut *card } else { std::ptr::null_mut() };
        unsafe { get(device, size, card, count, shaders.as_ptr(), rows.as_mut_ptr(), size_of::<Profile>() as u32, details.as_mut_ptr()) }
    } else if clock {
        let (device, get) = getter()?;
        unsafe { get(device, size, &mut *card, count, shaders.as_ptr(), rows.as_mut_ptr()) }
    } else {
        return None;
    };
    if clock && result != VK_SUCCESS && !details.is_empty() {
        details.clear();
        let (device, get) = getter()?;
        result = unsafe { get(device, size, &mut *card, count, shaders.as_ptr(), rows.as_mut_ptr()) };
    }
    if result != VK_SUCCESS {
        return None;
    }
    let rows = shaders.into_iter().zip(rows).enumerate().map(|(at, (shader, row))| (shader, row, details.get(at).copied())).collect();
    Some((card, rows))
}

pub fn take_programs() -> Option<Vec<Waves>> {
    let mut held = held();
    let watch = held.take()?;
    let result = read(&watch, false);
    WATCHING.store(false, Relaxed);
    let (_, rows) = result?;
    let mut taken = Vec::with_capacity(rows.len());
    for (shader, row, profile) in rows {
        let Some(used) = watch.used.get(&shader) else { continue };
        taken.push(since(used, &row, &row, profile, profile));
    }
    Some(taken)
}

pub fn begin() -> bool {
    let mut held = held();
    let Some(watch) = held.as_mut() else { return false };
    let Some((card, rows)) = read(watch, true) else { return false };
    for (shader, row, profile) in rows {
        if let Some(used) = watch.used.get_mut(&shader) {
            used.before = Some((row, profile));
        }
    }
    watch.card = Some(card);
    true
}

pub fn take() -> Option<Taken> {
    let mut held = held();
    let watch = held.as_ref()?;
    let (card, rows) = read(watch, true)?;
    let from = watch.card.as_ref()?;
    let (mhz, busy_sms) = pace(from, &card);
    let mut taken = Taken { sms: card.sms, busy_sms, mhz, missed: watch.departed, ..Taken::default() };
    for (shader, row, profile) in rows {
        let Some(used) = watch.used.get(&shader) else { continue };
        let Some((before, previous)) = used.before.filter(|_| row.state == COUNTED) else {
            taken.missed += 1;
            taken.refused += u32::from(row.state == WITHOUT_ROW);
            continue;
        };
        taken.rows.push(since(used, &before, &row, previous, profile));
    }
    drop(held.take());
    WATCHING.store(false, Relaxed);
    Some(taken)
}

fn since(used: &Used, before: &Row, now: &Row, previous: Option<Profile>, mut profile: Option<Profile>) -> Waves {
    let halves = |from: u64, to: u64| {
        let by = to.wrapping_sub(from);
        (by & 0xffff_ffff, by >> 32)
    };
    let (branch_samples, splits) = previous.zip(profile).map_or((0, 0), |(a, b)| halves(a.branches, b.branches));
    let activity = previous.zip(profile).map(|(a, b)| b.activity.since(a.activity));
    if let Some(data) = profile.as_mut() {
        data.branches = 0;
        data.activity = Activity::default();
    }
    let (waves, lanes) = halves(before.waves, now.waves);
    let (ended, helpers) = halves(before.ended, now.ended);
    Waves {
        programs: used.programs.clone(),
        stage: used.stage,
        waves,
        lanes,
        helpers,
        ended,
        cycles: now.cycles.wrapping_sub(before.cycles),
        registers: now.registers,
        fits: now.fits,
        instructions: now.instructions,
        profile,
        activity,
        branch_samples,
        splits,
    }
}

fn pace(from: &Card, to: &Card) -> (Option<f64>, u32) {
    let ns = to.ns.saturating_sub(from.ns) as f64;
    let ran = from.clocks.iter().zip(&to.clocks).filter(|(from, to)| **from != 0 && to > from);
    let mut mhz: Vec<f64> = ran.map(|(from, to)| (to - from) as f64 * 1e3 / ns.max(1.0)).collect();
    mhz.sort_unstable_by(f64::total_cmp);
    let middle = mhz.get(mhz.len() / 2).copied();
    (middle.filter(|mhz| LIKELY_MHZ.contains(mhz)), mhz.len() as u32)
}
