use std::cmp::{Ordering as CmpOrdering, Reverse};
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use pengvin_probe::{Condvar, Mutex};
use std::time::{Duration, Instant};

use pengvin_shader::native::{NativeProgram, header as nh, primitive_header as ph};

use super::compiler::{self, HeavyRoom, HeavySemaphore, JobWeight, StageSize};
use super::first_use::{self, Use};
use super::object_store::catalog::Outcome;
use super::objects::StageInput;
use super::pipeline::{self, Built, PipelineState, ShippedGraphics, Targets};
use super::shipped::{ShaderSize, Shipped, Sources};
use crate::vk::host::PrecompileBuckets;

pub(super) mod lookahead;
pub(super) mod smart;

pengvin_core::switch!(pub BESIDE = "dev.gpu.shaders_while_playing", Nvidia, Launch, "Starts the title sooner and prepares the shaders left while you play.");
pengvin_core::switch!(pub ONE_CACHE = "dev.gpu.one_shader_cache", Nvidia, Launch, "Keeps each prepared shader on disk once.");

const STATE: &str = "precompile.state";
const BESIDE_STATE: &str = "precompile-beside.state";
const POISONED: &str = "precompile-poisoned.txt";
pub(super) const COMPLETE: &str = "all";

pub struct Left {
    pub first_uses: bool,
    pub all: bool,
    pub poisoned: Option<String>,
}

/// What a precompile is run for, and what its state and stamps are kept under: the run's stamp,
/// the title's BVH builder where its programs are built, and the job kinds a pass plans beyond the
/// entries and first uses ([`JOB_KINDS`]). So a cache completed by a build that planned other
/// kinds is not taken as complete.
pub struct Inputs {
    pub(super) seed: [u8; 32],
    bvh: Option<Vec<u8>>,
}

/// The file jobs ([`file_jobs`]) and the pass jobs ([`pair_jobs`]) a full pass plans, as its
/// stamp names them. A change to what either plans changes its name here.
const JOB_KINDS: &[u8] = b"\0jobs: files v2, drawn masked and dual-source\0jobs: effect passes v1";

pub fn native_shader_hash(automatic: bool) -> Option<blake3::Hash> {
    super::native::hash(automatic)
}

impl Inputs {
    pub fn new(stamp: &str, nvidia_game: Option<&Path>) -> Self {
        let bvh = nvidia_game.map(read_bvh);
        let mut h = blake3::Hasher::new();
        h.update(stamp.as_bytes());
        if let Some(bytes) = &bvh {
            h.update(bytes);
        }
        h.update(JOB_KINDS);
        Self { seed: *h.finalize().as_bytes(), bvh }
    }
}

fn device_seed(cache: &Path, seed: &[u8; 32], identity: super::object_store::ObjectStoreIdentity, capacity: [u32; 4]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(seed);
    identity.hash_device(&mut h);
    if identity.device.0 == pengvin_core::gpu::NVIDIA {
        h.update(b"pengvin-nvidia-capacity-v1");
        for size in capacity {
            h.update(&size.to_le_bytes());
        }
    }
    if let Ok(generation) = std::fs::read(super::object_store::objects_in(cache).join("literal-generation")) {
        h.update(&generation);
    }
    *h.finalize().as_bytes()
}

pub fn inspect(cache: &Path, mut inputs: Inputs, smart: bool) -> Result<Left, String> {
    let (vendor, device, uuid, version, capacity) = crate::vk::VkContext::shader_identity().map_err(|err| err.to_string())?;
    inputs.seed = device_seed(
        cache,
        &inputs.seed,
        super::object_store::ObjectStoreIdentity::of((vendor, device), uuid, version, &[]),
        capacity,
    );
    let essential = smart && first_use::stamp_matches(cache, smart::ESSENTIAL, &inputs.seed);
    let mut missing = left(cache, inputs);
    missing.first_uses &= !essential;
    Ok(missing)
}

pub fn left(cache: &Path, inputs: Inputs) -> Left {
    let seed = inputs.seed;
    let dir = super::object_store::shaders_in(cache);
    Left {
        first_uses: !first_use::unchanged_in(cache, &seed),
        all: !first_use::stamp_matches(cache, COMPLETE, &seed),
        poisoned: std::fs::read_to_string(dir.join(POISONED))
            .ok()
            .map(|text| text.trim_end().to_owned())
            .filter(|text| !text.is_empty()),
    }
}

pub fn roots_stamp(cache: &Path) -> Option<blake3::Hash> {
    let path = super::object_store::shaders_in(cache).join(first_use::ROOTS);
    first_use::roots_stamp(&std::fs::read(path).ok()?)
}

const STATE_MAGIC: &[u8; 8] = b"PVPRST01";
const START: u8 = 1;
const END: u8 = 2;
const QUEUED: u8 = 3;
const POISON: u8 = 4;
const FINISHED: u8 = 5;
const END_OK: u8 = 6;
const DIED: u8 = 7;
const REFUSED: u8 = 8;
const REFUSED_BY_TRANSLATION: u8 = 1;
const REFUSED_BY_DRIVER: u8 = 2;
const REFUSED_FILE: &str = "precompile-refused.txt";
const WORDS: u8 = 9;
const WORDS_RECORD: usize = 1 + 32 + 4 + 1;
const WORDS_SPIRV: u8 = 12;
const WORDS_SPIRV_RECORD: usize = WORDS_RECORD + 32;
const WORDS_BARRIER: u8 = 1;
const WORDS_REFUSED: u8 = 2;
/// A job's stages are being translated to size it: a death then names it as a build's would.
const SIZING: u8 = 10;
const SIZED: u8 = 11;
/// Around [`plan_from_files`]: a launch that dies between them died planning the shader file jobs.
const PLANNING: u8 = 13;
const PLANNED: u8 = 14;
/// Carried to the step's later launches after such a death: they leave those jobs out.
const UNPLANNED: u8 = 15;
const DEATHS_WITH_NOTHING_BETWEEN: usize = 3;
const JOB_RECORD: usize = 1 + 32 + 1 + 4;

const GUESSED_ROOTS: [u32; 3] = [0xc00, 0x0, 0x400];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Material {
    Native(usize),
    Files(usize),
    Pair(usize),
}

impl Material {
    fn plain(self) -> Job {
        match self {
            Self::Native(k) => Job::Graphics(k),
            Self::Files(k) => Job::Files(k, 0),
            Self::Pair(i) => Job::Pair(i, 0),
        }
    }

    fn made(self, programs: &Programs, drawn: u8) -> Result<(PipelineState, Targets), Skip> {
        match self {
            Self::Native(k) => {
                let g = programs.db.graphics(k).map_err(|_| Skip::Refused)?;
                if g.other_stages {
                    return Err(Skip::OtherStages);
                }
                let pso = pipeline::native_graphics_state(&g).ok_or(Skip::Refused)?;
                let targets = pipeline::declared(&pso).ok_or(Skip::UnknownTargets)?;
                Ok((pso, targets))
            }
            Self::Files(k) => from_files(programs, k, drawn),
            Self::Pair(i) => from_pair(programs, i, drawn),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Job {
    Graphics(usize),
    Compute(usize, bool),
    Merged(usize, bool),
    Use(usize),
    /// The batched shadow draw of a journaled graphics use. Its plain draw keeps the journal key.
    Shadow(usize),
    Table(usize),
    Material(Material, bool),
    ComputeGuess(usize, u8),
    Bvh(usize),
    /// A graphics entry with its stages from the archive's shader files ([`file_jobs`]), as drawn
    /// with the [`DrawnAs`] bits given.
    Files(usize, u8),
    /// A graphics pass with an optional pixel shader ([`pair_jobs`]), by its
    /// index in [`Programs::pairs`], as drawn with the [`DrawnAs`] bits given.
    Pair(usize, u8),
}

/// How a file or pass job's pipeline is drawn, as bits: a pixel stage's key takes both ([`drawn_as`]).
struct DrawnAs;

impl DrawnAs {
    const BATCHED: u8 = 4;
    /// Under a quad mask ([`Targets::masked`]).
    const MASKED: u8 = 1;
    /// Into its first colour target alone, blending the pixel stage's second output in
    /// ([`pipeline::dual_sourced`]).
    const DUAL_SOURCE: u8 = 2;
    /// Every combination of the bits.
    const ALL: u8 = 4;
}

impl Job {
    fn encode(self) -> [u8; 5] {
        let (tag, index) = match self {
            Job::Graphics(k) => (0u8, k),
            Job::Compute(k, false) => (1, k),
            Job::Compute(k, true) => (2, k),
            Job::Use(i) => (3, i),
            Job::Shadow(i) => (10, i),
            Job::Table(i) => (11, i),
            Job::Material(Material::Native(k), mask) => (24 + u8::from(mask), k),
            Job::Material(Material::Files(k), mask) => (26 + u8::from(mask), k),
            Job::Material(Material::Pair(i), mask) => (28 + u8::from(mask), i),
            Job::ComputeGuess(k, g) => (4 + g, k),
            Job::Files(k, v) => (16 + v, k),
            Job::Pair(i, v) => (20 + v, i),
            Job::Merged(k, counted) => (7 + u8::from(counted), k),
            Job::Bvh(k) => (9, k),
        };
        let mut out = [tag, 0, 0, 0, 0];
        out[1..].copy_from_slice(&(index as u32).to_le_bytes());
        out
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        let index = u32::from_le_bytes(bytes[1..5].try_into().ok()?) as usize;
        match bytes[0] {
            0 => Some(Job::Graphics(index)),
            1 => Some(Job::Compute(index, false)),
            2 => Some(Job::Compute(index, true)),
            3 => Some(Job::Use(index)),
            10 => Some(Job::Shadow(index)),
            11 => Some(Job::Table(index)),
            24 | 25 => Some(Job::Material(Material::Native(index), bytes[0] == 25)),
            26 | 27 => Some(Job::Material(Material::Files(index), bytes[0] == 27)),
            28 | 29 => Some(Job::Material(Material::Pair(index), bytes[0] == 29)),
            g @ 4..=6 => Some(Job::ComputeGuess(index, g - 4)),
            t @ 16..=19 => Some(Job::Files(index, t - 16)),
            t @ 20..=23 => Some(Job::Pair(index, t - 20)),
            7 | 8 => Some(Job::Merged(index, bytes[0] == 8)),
            9 if index < BVH.len() => Some(Job::Bvh(index)),
            _ => None,
        }
    }
}

#[derive(Default)]
struct Counts {
    recovered: AtomicUsize,
    done: AtomicUsize,
    cached: AtomicUsize,
    compiled: AtomicUsize,
    failed: AtomicUsize,
    failed_translation: AtomicUsize,
    failed_driver: AtomicUsize,
    failed_spare: AtomicUsize,
    store_failed: AtomicBool,
    refused: AtomicUsize,
    wrong_guesses: AtomicUsize,
    unknown_targets: AtomicUsize,
    other_stages: AtomicUsize,
    same: AtomicUsize,
    unreplayable: AtomicUsize,
    poisoned: AtomicUsize,
    live_builds: AtomicUsize,
    carried: AtomicUsize,
    carried_cached: AtomicUsize,
    carried_rebuilt: AtomicUsize,
    work_done: AtomicU64,
    work_total: AtomicU64,
}

pub struct Progress {
    pub skipped: usize,
    pub recovered: usize,
    pub done: usize,
    pub total: usize,
    pub cached: usize,
    pub compiled: usize,
    pub failed: usize,
    pub elapsed: Duration,
    /// The [`job_work`] of the jobs done and of all of them: the heavy jobs run first, so the time
    /// left follows these, not the counts. Both 0 where no job has an estimate.
    pub work_done: u64,
    pub work_total: u64,
}

pub struct Poisoned {
    pub key: [u8; 32],
    pub what: String,
    pub why: String,
}

#[derive(Default)]
pub struct Report {
    pub graphics_entries: usize,
    pub compute_entries: usize,
    pub distinct_entries: usize,
    pub pipelines: usize,
    pub cached: usize,
    pub compiled: usize,
    pub failed: usize,
    pub failed_translation: usize,
    pub failed_driver: usize,
    pub carried: usize,
    pub carried_cached: usize,
    pub carried_rebuilt: usize,
    pub refused: usize,
    pub unknown_targets: usize,
    pub other_stages: usize,
    pub unknown_roots: usize,
    pub wrong_guesses: usize,
    pub same_pipeline: usize,
    pub ordered_by_first_use: usize,
    pub first_uses: usize,
    pub first_uses_covered: usize,
    pub first_uses_by_kind: [(usize, usize); 3],
    pub first_uses_rekeyed: usize,
    pub first_uses_folded: usize,
    pub first_uses_dropped: usize,
    pub first_uses_new: Option<usize>,
    pub skipped_poisoned: usize,
    pub poisoned: Vec<Poisoned>,
    pub slowest: Vec<(Duration, String)>,
    pub object_store: Option<String>,
    pub read: Duration,
    pub wall: Duration,
    pub checkpoint: bool,
    pub done: usize,
    pub total: usize,
    pub first_uses_unchanged: bool,
    /// Why the jobs that build from the title's shader files were not planned, where they were
    /// not: the run built the rest and is not complete ([`unplanned_text`]).
    pub unplanned: Option<String>,
}

fn planned_or_left_out(guard: &Guard, plan: impl FnOnce() -> Result<Vec<Job>, String>) -> Result<Vec<Job>, String> {
    if guard.unplanned {
        return Err("an earlier launch of this step died planning them".to_string());
    }
    guard.state.record([PLANNING]);
    let planned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(plan));
    guard.state.record([PLANNED]);
    planned.unwrap_or_else(|panic| Err(format!("planning them panicked: {}", panic_text(&*panic))))
}

fn planned_from_files(
    programs: &mut Programs,
    game: &Path,
    guard: &Guard,
    batched: HashSet<ObjectKey>,
    note: impl FnMut(&str),
) -> Result<Vec<Job>, String> {
    let planned = planned_or_left_out(guard, || plan_from_files(programs, game, batched, note));
    if planned.is_err() {
        programs.files = HashMap::new();
        programs.layouts = HashMap::new();
        programs.pairs = Vec::new();
        programs.laid = Vec::new();
    }
    planned
}

/// What a run says where it left out the jobs that build from the title's shader files.
pub fn unplanned_text(why: &str) -> String {
    format!(
        "the jobs that build from the title's shader files were not planned ({why}): the rest is built, the pipelines they make compile in game, and this run is not complete, so the next one plans them again"
    )
}

pub struct Died {
    pub code: i32,
}

enum Skip {
    Refused,
    WrongGuess,
    UnknownTargets,
    OtherStages,
    Unreplayable,
}

enum Ready {
    Shipped(Box<pipeline::Shipped>),
    Variant(Box<PipelineState>, Targets),
    Compute(Box<NativeProgram>, bool),
    /// Near-identical compute programs built as one ([`near_identical_groups`]).
    Merged(Vec<NativeProgram>, bool),
}

impl Ready {
    fn kind(&self) -> BuildKind {
        match self {
            Ready::Compute(..) | Ready::Merged(..) => BuildKind::Compute,
            Ready::Shipped(_) | Ready::Variant(..) => BuildKind::Graphics,
        }
    }

    fn members(&self) -> Vec<&NativeProgram> {
        match self {
            Ready::Merged(members, _) => members.iter().collect(),
            _ => Vec::new(),
        }
    }

    fn key(&self) -> Option<[u8; 32]> {
        match self {
            Ready::Shipped(s) => Some(s.key()),
            Ready::Variant(pso, targets) => pso.variant_key(targets),
            Ready::Compute(cs, counted) => Some(pipeline::compute_key(cs, *counted)),
            Ready::Merged(_, counted) => Some(pipeline::merged_compute_key(&self.members(), *counted)),
        }
    }

    fn build(&self) -> (Built, Option<pipeline::Refusal>) {
        match self {
            Ready::Shipped(s) => s.build(),
            Ready::Variant(pso, targets) => pso.build_variant(targets),
            Ready::Compute(cs, counted) => pipeline::build_shipped_compute(cs, *counted),
            Ready::Merged(_, counted) => pipeline::build_merged_compute(&self.members(), *counted),
        }
    }

    fn translations(&self, visit: &mut pipeline::EachTranslation<'_>) {
        match self {
            Ready::Shipped(s) => s.translations(visit),
            Ready::Variant(pso, targets) => pso.variant_translations(targets, visit),
            Ready::Compute(cs, counted) => pipeline::compute_translation(cs, *counted, visit),
            Ready::Merged(_, counted) => pipeline::merged_compute_translation(&self.members(), *counted, visit),
        }
    }

    fn objects(&self, vk: &super::backend::VkBackend, visit: &mut pipeline::EachObject<'_>) {
        match self {
            Ready::Shipped(s) => s.objects(vk, visit),
            Ready::Variant(pso, targets) => pso.variant_objects(targets, vk, visit),
            Ready::Compute(cs, counted) => pipeline::compute_objects(vk, cs, *counted, visit),
            Ready::Merged(_, counted) => pipeline::merged_compute_objects(vk, &self.members(), *counted, visit),
        }
    }
}

/// What the sizing pass found for each stage key: None where the translator refuses it.
type Sizes = HashMap<[u8; 32], Option<StageSize>>;

/// A stored binary the driver refuses still compiles, gated by its own words. With `sizes`, a
/// missing stage's words are the sizing pass's and nothing is translated, and a stage whose
/// SPIR-V key is already in the object store compiles nothing (delta binary load only).
fn compiled_words(prepared: &Result<Ready, Skip>, sizes: Option<&Sizes>) -> Option<usize> {
    let (Ok(ready), Some(vk)) = (prepared, super::backend::get()) else {
        return None;
    };
    let sized = |key: &[u8; 32]| sized_words(sizes?, key);
    let stored = |key: &[u8; 32]| {
        vk.object_is_stored(key)
            || sizes
                .and_then(|s| s.get(key))
                .and_then(|s| s.as_ref())
                .and_then(|s| s.spirv_key)
                .is_some_and(|sk| vk.object_is_stored_by_spirv(&sk))
    };
    largest_missing(
        &mut |visit| ready.objects(vk, visit),
        &stored,
        sizes.is_some().then_some(&sized as &dyn Fn(&[u8; 32]) -> Option<usize>),
    )
}

/// A stage the pass did not size is a bug: translating it here would charge it unseen.
fn sized_words(sizes: &Sizes, key: &[u8; 32]) -> Option<usize> {
    match sizes.get(key) {
        Some(size) => size.map(|s| s.words),
        None => panic!("stage {} was not sized before its job was looked at", hex(key)),
    }
}

/// A stored stage's words by its key.
type Words<'a> = dyn Fn(&[u8; 32]) -> Option<usize> + 'a;

/// None where every stage is stored or refused by the translator: nothing compiles. Without
/// `words`, a missing stage counts 0 words.
fn largest_missing(
    objects: &mut dyn FnMut(&mut pipeline::EachObject<'_>),
    stored: &dyn Fn(&[u8; 32]) -> bool,
    words: Option<&Words<'_>>,
) -> Option<usize> {
    let mut largest = None;
    let mut looked = HashSet::new();
    objects(&mut |key, _| {
        if looked.insert(key) && !stored(&key) {
            largest = match words {
                Some(words) => largest.max(words(&key)),
                None => Some(0),
            };
        }
    });
    largest
}

#[derive(Default)]
struct Output(Option<Mutex<File>>);

impl Output {
    fn record(&self, bytes: impl AsRef<[u8]>) {
        if let Some(file) = &self.0 {
            let _ = file.lock().unwrap_or_else(|e| e.into_inner()).write_all(bytes.as_ref());
        }
    }
}

const JOBS: &str = "precompile-jobs.tsv";
const JOBS_HEADER: &str = "start_unix_ms\ttook_ms\tdriver_ms\tpermit_wait_ms\tresult\tkind\tkey\twhat\n";

fn job_line(
    start_unix_ms: u128,
    took: Duration,
    (driver, waited): (Duration, Duration),
    result: &str,
    kind: &str,
    key: &[u8; 32],
    what: &str,
) -> String {
    let ms = |d: Duration| d.as_secs_f64() * 1000.0;
    format!(
        "{start_unix_ms}\t{:.1}\t{:.1}\t{:.1}\t{result}\t{kind}\t{}\t{what}\n",
        ms(took),
        ms(driver),
        ms(waited),
        hex(&key[..4]),
    )
}

fn open_jobs(state: &Path, goes_on: bool) -> Output {
    let path = if state.ends_with(BESIDE_STATE) { state.with_extension("tsv") } else { state.with_file_name(JOBS) };
    let file = if goes_on && path.is_file() {
        std::fs::OpenOptions::new().append(true).open(&path)
    } else {
        File::create(&path).and_then(|mut f| f.write_all(JOBS_HEADER.as_bytes()).map(|()| f))
    };
    Output(file.ok().map(Mutex::new))
}

fn job_record(op: u8, key: &[u8; 32], job: Job) -> [u8; JOB_RECORD] {
    let mut r = [0u8; JOB_RECORD];
    r[0] = op;
    r[1..33].copy_from_slice(key);
    r[33..].copy_from_slice(&job.encode());
    r
}

fn push_text(out: &mut Vec<u8>, text: &str) {
    let bytes = &text.as_bytes()[..text.len().min(u16::MAX as usize)];
    out.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
    out.extend_from_slice(bytes);
}

fn field<const N: usize>(data: &mut &[u8]) -> Option<[u8; N]> {
    data.split_off(..N)?.try_into().ok()
}

fn read_text(data: &mut &[u8]) -> Option<String> {
    let len = u16::from_le_bytes(field(data)?) as usize;
    Some(String::from_utf8_lossy(data.split_off(..len)?).into_owned())
}

fn poison_record(p: &Poisoned) -> Vec<u8> {
    let mut r = vec![POISON];
    r.extend_from_slice(&p.key);
    push_text(&mut r, &p.what);
    push_text(&mut r, &p.why);
    r
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Refused {
    key: [u8; 32],
    whose: u8,
    line: String,
}

fn words_record(key: &[u8; 32], size: Option<StageSize>) -> Vec<u8> {
    let spirv_key = size.and_then(|s| s.spirv_key);
    let mut r = Vec::with_capacity(if spirv_key.is_some() { WORDS_SPIRV_RECORD } else { WORDS_RECORD });
    r.push(if spirv_key.is_some() { WORDS_SPIRV } else { WORDS });
    r.extend_from_slice(key);
    let (words, flags) = match size {
        Some(s) => (s.words, if s.barrier { WORDS_BARRIER } else { 0 }),
        None => (0, WORDS_REFUSED),
    };
    r.extend_from_slice(&u32::try_from(words).unwrap_or(u32::MAX).to_le_bytes());
    r.push(flags);
    if let Some(sk) = spirv_key {
        r.extend_from_slice(&sk);
    }
    r
}

fn refused_record(r: &Refused) -> Vec<u8> {
    let mut out = vec![REFUSED];
    out.extend_from_slice(&r.key);
    out.push(r.whose);
    push_text(&mut out, &r.line);
    out
}

enum Attempt {
    Building(Job),
    Done,
    EndOnly,
}

#[derive(Default)]
struct Past {
    refused: Vec<Refused>,
    attempts: HashMap<[u8; 32], Attempt>,
    completed: HashMap<[u8; 32], Job>,
    queued: HashMap<[u8; 32], Job>,
    poisoned: Vec<Poisoned>,
    finished: bool,
    deaths: Vec<(i32, u32)>,
    words: Sizes,
    /// Jobs between their SIZING and SIZED: apart from builds, as jobs sharing a pipeline are
    /// sized side by side, and a sized job is not a built one.
    sizing: HashSet<([u8; 32], Job)>,
    sized: u32,
    /// The launch was planning the shader file jobs ([`PLANNING`] with no [`PLANNED`] after it).
    planning: bool,
    /// A launch of this step died planning them ([`UNPLANNED`]).
    unplanned: bool,
}

impl Past {
    fn read(&mut self, data: &mut &[u8]) -> Option<()> {
        match *data.split_off_first()? {
            op @ (START | END | END_OK | QUEUED | SIZING | SIZED) => {
                let key = field(data)?;
                let Some(job) = Job::decode(data.split_off(..5)?) else { return Some(()) };
                match op {
                    START => { self.attempts.insert(key, Attempt::Building(job)); }
                    QUEUED => { self.queued.insert(key, job); }
                    SIZING => { self.sizing.insert((key, job)); }
                    SIZED => self.sized += u32::from(self.sizing.remove(&(key, job))),
                    _ => {
                        if let Some(attempt @ Attempt::Building(_)) = self.attempts.get_mut(&key) {
                            *attempt = Attempt::Done;
                        }
                        if op == END_OK {
                            self.completed.insert(key, job);
                        } else {
                            self.attempts.entry(key).or_insert(Attempt::EndOnly);
                            self.completed.remove(&key);
                        }
                    }
                }
            }
            POISON => {
                let key = field(data)?;
                let what = read_text(data)?;
                let why = read_text(data).filter(|s| !s.is_empty())?;
                self.poisoned.push(Poisoned { key, what, why });
            }
            REFUSED => {
                let key = field(data)?;
                let whose = *data.split_off_first()?;
                let line = read_text(data)?;
                if !self.refused.iter().any(|r| r.key == key) {
                    self.refused.push(Refused { key, whose, line });
                }
            }
            op @ (WORDS | WORDS_SPIRV) => {
                let key = field(data)?;
                let words = u32::from_le_bytes(field(data)?) as usize;
                let flags = *data.split_off_first()?;
                let spirv_key = if op == WORDS_SPIRV { Some(field(data)?) } else { None };
                let barrier = flags & WORDS_BARRIER != 0;
                self.words.insert(key, (flags & WORDS_REFUSED == 0).then_some(StageSize { words, barrier, spirv_key }));
            }
            DIED => self.deaths.push((i32::from_le_bytes(field(data)?), u32::from_le_bytes(field(data)?))),
            FINISHED => self.finished = true,
            PLANNING => self.planning = true,
            PLANNED => self.planning = false,
            UNPLANNED => self.unplanned = true,
            _ => return None,
        }
        Some(())
    }
}

fn past(data: &[u8], stamp: &[u8; 32]) -> Past {
    let mut p = Past::default();
    if let Some(mut records) = data.strip_prefix(STATE_MAGIC).and_then(|rest| rest.strip_prefix(stamp)) {
        while p.read(&mut records).is_some() {}
    }
    p
}

/// Pipelines built or sized to the end in the launch that died.
fn finished(p: &Past) -> u32 {
    p.attempts.values().filter(|a| matches!(a, Attempt::Done)).count() as u32 + p.sized
}

/// What was compiling, or being sized, when the launch died: one entry per pipeline.
fn compiling(p: &Past) -> Vec<([u8; 32], Job)> {
    let building = p.attempts.iter().filter_map(|(&key, a)| match a {
        Attempt::Building(job) => Some((key, *job)),
        _ => None,
    });
    let mut seen = HashSet::new();
    building.chain(p.sizing.iter().copied()).filter(|(k, _)| seen.insert(*k)).collect()
}

fn dies_on_everything(deaths: &[(i32, u32)]) -> bool {
    let Some(last) = deaths.len().checked_sub(DEATHS_WITH_NOTHING_BETWEEN).map(|from| &deaths[from..]) else {
        return false;
    };
    last.iter().all(|&(code, finished)| code == last[0].0 && finished == 0)
}

#[derive(Default)]
struct Guard {
    state: Output,
    jobs: Output,
    poisoned: HashSet<[u8; 32]>,
    refused: Vec<Refused>,
    completed: HashSet<[u8; 32]>,
    queued: HashSet<[u8; 32]>,
    /// Stages sized by an earlier launch of this step.
    words: Sizes,
    /// A launch of this step died planning the shader file jobs: this one leaves them out.
    unplanned: bool,
}

enum Opened {
    Run(Box<Guard>, Vec<Poisoned>),
    Finished(Vec<Poisoned>),
}

pub(crate) fn hex(key: &[u8]) -> String {
    key.iter().map(|b| format!("{b:02x}")).collect()
}

fn retain_completed(p: &mut Past, died: Option<&Died>, keep_completed: bool) {
    if !keep_completed || (p.finished && died.is_none()) {
        p.completed.clear();
    }
    if p.finished && died.is_none() {
        p.refused.clear();
        p.words.clear();
        p.unplanned = false;
    }
}

fn fresh_state(p: &Past, stamp: &[u8; 32]) -> Vec<u8> {
    let mut fresh = Vec::with_capacity(40 + JOB_RECORD * (p.queued.len() + p.completed.len()));
    fresh.extend_from_slice(STATE_MAGIC);
    fresh.extend_from_slice(stamp);
    for poisoned in &p.poisoned {
        fresh.extend_from_slice(&poison_record(poisoned));
    }
    for refused in &p.refused {
        fresh.extend_from_slice(&refused_record(refused));
    }
    for &(code, completed) in &p.deaths {
        fresh.push(DIED);
        fresh.extend_from_slice(&code.to_le_bytes());
        fresh.extend_from_slice(&completed.to_le_bytes());
    }
    for (key, job) in &p.completed {
        fresh.extend_from_slice(&job_record(END_OK, key, *job));
    }
    for (key, job) in &p.queued {
        fresh.extend_from_slice(&job_record(QUEUED, key, *job));
    }
    for (key, size) in &p.words {
        fresh.extend_from_slice(&words_record(key, *size));
    }
    if p.unplanned {
        fresh.push(UNPLANNED);
    }
    fresh
}

fn leave_out_the_skipped(p: &mut Past) {
    p.queued.retain(|key, _| !matches!(p.attempts.get(key), Some(Attempt::Done | Attempt::EndOnly)));
    for key in p.poisoned.iter().map(|x| &x.key).chain(p.refused.iter().map(|x| &x.key)) {
        p.queued.remove(key);
        p.completed.remove(key);
    }
}

fn end_record_op(warmed: bool, keep_completed: bool) -> u8 {
    if warmed && keep_completed {
        END_OK
    } else {
        END
    }
}

/// What the launch that `died` leaves the next one to skip, from what it was doing: the one
/// pipeline it compiled is poisoned, several compile one at a time, and the jobs that build from
/// the title's shader files are left out of this step where it died planning them (no pipeline is
/// to blame then, and the rest still build).
fn after_death(p: &mut Past, died: &Died, describe: &dyn Fn(Job) -> String, notes: &mut Vec<String>) -> Result<(), String> {
    let finished = finished(p);
    p.deaths.push((died.code, finished));
    let how = format!("exit code {}", died.code);
    if dies_on_everything(&p.deaths) {
        return Err(format!(
            "the step died {DEATHS_WITH_NOTHING_BETWEEN} times in a row ({how}), each time before it finished a pipeline: the driver's compiler dies on whatever it is given, so no pipeline is the one to skip, and what is not compiled compiles in game"
        ));
    }
    let compiling = compiling(p);
    match compiling.as_slice() {
        _ if p.planning => {
            p.unplanned = true;
            notes.push(format!(
                "the step died ({how}) while it planned the jobs that build from the title's shader files: this run leaves them out"
            ));
        }
        [] => {
            return Err(format!(
                "the step died ({how}) with no pipeline compiling, so there is nothing to skip"
            ));
        }
        [(key, job)] => {
            p.queued.remove(key);
            p.poisoned.push(Poisoned {
                key: *key,
                what: describe(*job),
                why: format!("the step died ({how}) while it compiled only this pipeline"),
            });
        }
        many => {
            notes.push(format!(
                "the step died ({how}) with {} pipelines compiling: they compile one at a time after the rest",
                many.len()
            ));
            p.queued.extend(many.iter().copied());
        }
    }
    Ok(())
}

fn open_guard(
    stamp: &[u8; 32],
    died: Option<&Died>,
    keep_completed: bool,
    describe: &dyn Fn(Job) -> String,
    notes: &mut Vec<String>,
    file: &str,
) -> Result<Opened, String> {
    let path = super::object_store::shaders_dir().join(file);
    let data = std::fs::read(&path).unwrap_or_default();
    let mut p = past(&data, stamp);
    if died.is_none() {
        p.deaths.clear();
    }
    if let Some(died) = died {
        if p.finished {
            notes.push(format!(
                "the step had finished its work when its process died (exit code {})",
                died.code
            ));
            return Ok(Opened::Finished(p.poisoned));
        }
        after_death(&mut p, died, describe, notes)?;
    }
    retain_completed(&mut p, died, keep_completed);
    leave_out_the_skipped(&mut p);
    let goes_on = !p.queued.is_empty() || !p.completed.is_empty();
    let fresh = fresh_state(&p, stamp);
    let file = std::fs::create_dir_all(path.parent().unwrap_or(Path::new(".")))
        .and_then(|()| File::create(&path))
        .and_then(|mut f| f.write_all(&fresh).map(|()| f));
    let (state, jobs) = match file {
        Ok(f) => (Output(Some(Mutex::new(f))), open_jobs(&path, goes_on)),
        Err(e) => {
            notes.push(format!("{}: {e}; a driver crash in this run cannot be traced to its pipeline", path.display()));
            Default::default()
        }
    };
    Ok(Opened::Run(
        Box::new(Guard {
            state,
            jobs,
            poisoned: p.poisoned.iter().map(|x| x.key).collect(),
            refused: p.refused,
            completed: p.completed.into_keys().collect(),
            queued: p.queued.into_keys().collect(),
            words: p.words,
            unplanned: p.unplanned,
        }),
        p.poisoned,
    ))
}

fn keep_text(name: &str, text: String) {
    let path = super::object_store::shaders_dir().join(name);
    let _ = if text.is_empty() { std::fs::remove_file(path) } else { std::fs::write(path, text) };
}

pub fn line(p: &Poisoned) -> String {
    format!("shaders: failed ({}) key={}: driver: killed: {}, skipped from now on", p.what, hex(&p.key), p.why)
}

fn failed_line(what: &str, key: &[u8; 32], refusal: Option<&pipeline::Refusal>) -> String {
    let (programs, whose, why) = match refusal {
        Some(r) => match &r.why {
            pipeline::Why::Translation(why) => (r.programs.as_str(), "translation", why.as_str()),
            pipeline::Why::Driver(why) => (r.programs.as_str(), "driver", why.as_str()),
            pipeline::Why::Unbuilt(why) | pipeline::Why::NotStored(why) => (r.programs.as_str(), "unbuilt", *why),
        },
        None => ("", "unbuilt", "no reason given"),
    };
    let why = why.split_whitespace().collect::<Vec<_>>().join(" ");
    let programs = if programs.is_empty() { String::new() } else { format!("{programs} ") };
    format!("failed {programs}({what}) key={}: {whose}: {why}", hex(key))
}

pub fn failed_count(r: &Report) -> String {
    let killed = r.poisoned.len();
    format!(
        "shaders: failed {}: translation {}, driver {}, unbuilt {}, killed {killed}",
        r.failed + killed,
        r.failed_translation,
        r.failed_driver,
        r.failed.saturating_sub(r.failed_translation + r.failed_driver)
    )
}

const COMPUTE_PACKET_FLAGS: usize = 0x12;
const COMPUTE_PACKET_WAVE32: u16 = 1 << 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BuildKind {
    Compute,
    Graphics,
}

impl BuildKind {
    fn as_str(self) -> &'static str {
        match self {
            BuildKind::Compute => "compute",
            BuildKind::Graphics => "graphics",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SlowBuild {
    duration: Duration,
    kind: BuildKind,
    key: [u8; 32],
    spirv_words: usize,
    shape: Option<pengvin_shader::SpirvShape>,
    job: Job,
}

impl Ord for SlowBuild {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.duration
            .cmp(&other.duration)
            .then_with(|| self.key.cmp(&other.key))
    }
}

impl PartialOrd for SlowBuild {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

struct SlowestTracker {
    cap: usize,
    heap: BinaryHeap<Reverse<SlowBuild>>,
}

impl SlowestTracker {
    fn new(cap: usize) -> Self {
        Self {
            cap,
            heap: BinaryHeap::with_capacity(cap.saturating_add(1)),
        }
    }

    fn record(&mut self, entry: SlowBuild) {
        if self.cap == 0 {
            return;
        }
        if self.heap.len() < self.cap {
            self.heap.push(Reverse(entry));
        } else if let Some(min) = self.heap.peek()
            && entry.duration > min.0.duration
        {
            self.heap.pop();
            self.heap.push(Reverse(entry));
        }
    }

    fn into_sorted_desc(self) -> Vec<SlowBuild> {
        let mut items: Vec<SlowBuild> = self.heap.into_iter().map(|Reverse(x)| x).collect();
        items.sort_by(|a, b| {
            b.duration
                .cmp(&a.duration)
                .then_with(|| a.key.cmp(&b.key))
        });
        items
    }
}

fn format_slowest_summary(
    entries: &[SlowBuild],
    heavy_jobs: usize,
    heavy_permits: compiler::HeavyAdmission,
) -> String {
    if entries.is_empty() {
        return format!(
            "precompile slowest: none (heavy_jobs={heavy_jobs}, heavy_permits={heavy_permits})"
        );
    }
    let parts: Vec<String> = entries
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let shape = match &e.shape {
                Some(shape) => shape.to_string(),
                None => format!("{} words estimated", e.spirv_words),
            };
            format!(
                "#{} {} ({}, {shape}) {:.1}ms",
                i + 1,
                hex(&e.key[..4]),
                e.kind.as_str(),
                e.duration.as_secs_f64() * 1000.0
            )
        })
        .collect();
    format!(
        "precompile slowest: {} (heavy_jobs={heavy_jobs}, heavy_permits={heavy_permits})",
        parts.join(", ")
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct JobComplexity {
    weight: JobWeight,
    estimated_spirv_words: usize,
}

const UNKNOWN: JobComplexity = JobComplexity { weight: JobWeight::Normal, estimated_spirv_words: 0 };

fn u32_le(bytes: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(bytes.get(off..off + 4)?.try_into().ok()?))
}

fn compute_wave64(packet: &[u8]) -> bool {
    packet
        .get(COMPUTE_PACKET_FLAGS..COMPUTE_PACKET_FLAGS + 2)
        .is_none_or(|b| (u16::from_le_bytes([b[0], b[1]]) & COMPUTE_PACKET_WAVE32) == 0)
}

fn pixel_wave64(g: &super::shipped::Graphics<'_>) -> bool {
    let ps_in_ctrl_off = if g.primitive.is_some() {
        ph::PS_IN_CONTROL
    } else {
        nh::PS_IN_CONTROL
    };
    u32_le(g.header, ps_in_ctrl_off).is_none_or(|v| (v & nh::PS_W32) == 0)
}

fn graphics_has_barrier(g: &super::shipped::Graphics<'_>) -> bool {
    g.primitive.or(g.vertex).is_some_and(|(c, _)| compiler::gfx10_has_barrier(c))
        || g.pixel.is_some_and(|(c, _)| compiler::gfx10_has_barrier(c))
}

fn graphics_size(g: &super::shipped::Graphics<'_>) -> ShaderSize {
    let geom = g.primitive.or(g.vertex);
    let geom_len = geom.map_or(0, |(c, _)| c.len());
    let px_len = g.pixel.map_or(0, |(c, _)| c.len());
    let geom_mult = if g.primitive.is_some() { 5 } else { 2 };
    let px_mult = if pixel_wave64(g) { 4 } else { 2 };
    ShaderSize {
        words: geom_len.saturating_mul(geom_mult).saturating_add(px_len.saturating_mul(px_mult)),
        barrier: graphics_has_barrier(g),
    }
}

fn compute_size(code: &[u8], wave64: bool) -> ShaderSize {
    ShaderSize {
        words: code.len().saturating_mul(if wave64 { 4 } else { 2 }),
        barrier: compiler::gfx10_has_barrier(code),
    }
}

fn estimate(size: ShaderSize) -> JobComplexity {
    JobComplexity {
        weight: compiler::classify_estimated(size.words, size.barrier),
        estimated_spirv_words: size.words,
    }
}

fn estimate_graphics(db: &Shipped, k: usize) -> JobComplexity {
    db.graphics_size(k).map_or_else(|| db.graphics(k).map_or(UNKNOWN, |g| estimate(graphics_size(&g))), estimate)
}

fn estimate_compute(db: &Shipped, k: usize) -> JobComplexity {
    db.compute_size(k).map_or_else(|| db.compute(k).map_or(UNKNOWN, |c| estimate_cs(c.code, compute_wave64(c.packet))), estimate)
}

fn estimate_cs(code: &[u8], wave64: bool) -> JobComplexity {
    estimate(compute_size(code, wave64))
}

fn classify_job(programs: &Programs, job: Job) -> JobComplexity {
    let Programs { db, uses, bvh, .. } = programs;
    match job {
        Job::Bvh(k) => estimate_cs(&bvh[&k].code, bvh[&k].wave64),
        // The shader files hold the same programs as the entry's code pieces.
        Job::Material(source, _) => classify_job(programs, source.plain()),
        Job::Graphics(k) | Job::Files(k, _) => estimate_graphics(db, k),
        // As a stream naming the two files is estimated: by their bytes.
        Job::Pair(i, _) => {
            let bytes: Vec<&[u8]> = programs.pair_files(i).into_iter().flatten().collect();
            let estimated_spirv_words = bytes.iter().map(|b| b.len()).sum::<usize>().saturating_mul(2);
            let has_barrier = bytes.iter().any(|b| compiler::gfx10_has_barrier(b));
            JobComplexity { weight: compiler::classify_estimated(estimated_spirv_words, has_barrier), estimated_spirv_words }
        }
        Job::Compute(k, _) | Job::Merged(k, _) | Job::ComputeGuess(k, _) => estimate_compute(db, k),
        Job::Use(i) | Job::Shadow(i) | Job::Table(i) => match uses.get(i).and_then(|u| u.origin).map(|id| programs.walk(id, |_, _| {})) {
            Some(first_use::Walked::Found(job)) => classify_job(programs, job),
            Some(first_use::Walked::Recorded(_, _, payload)) => estimate_cs(payload, false),
            _ => UNKNOWN,
        },
    }
}

/// What a word of a compute program takes to build against a graphics program's. Measured over four
/// cold precompiles on an RX 7900 XT (RADV): 4.1 to 5.0, the heavy compute programs most of it.
const COMPUTE_WORK: u64 = 5;

/// A job's share of the precompile's time, in graphics words: its estimate, scaled by [`COMPUTE_WORK`]
/// where it builds a compute program.
fn job_work(uses: &[Use], job: Job, estimated_words: usize) -> u64 {
    let compute = match job {
        Job::Bvh(_) | Job::Compute(..) | Job::Merged(..) | Job::ComputeGuess(..) => true,
        Job::Graphics(_) | Job::Files(..) | Job::Pair(..) | Job::Shadow(_) | Job::Table(_) | Job::Material(..) => false,
        // As [`prepare`] builds it: every kind but graphics as a compute pipeline.
        Job::Use(i) => uses.get(i).is_some_and(|u| u.kind != first_use::GRAPHICS),
    };
    (estimated_words as u64).saturating_mul(if compute { COMPUTE_WORK } else { 1 })
}

struct QueueState<T> {
    heavy: VecDeque<T>,
    normal: VecDeque<T>,
}

struct PrecompileQueue<T> {
    state: Mutex<QueueState<T>>,
}

impl<T> PrecompileQueue<T> {
    fn new(items: Vec<(T, u8, JobComplexity)>, work: impl Fn(&T) -> u64) -> Self {
        let mut heavy_items: Vec<(T, u8, usize)> = Vec::new();
        let mut normal = VecDeque::new();
        let mut tail = Vec::new();
        for (item, tier, complexity) in items {
            match complexity.weight {
                JobWeight::Heavy => {
                    heavy_items.push((item, tier, complexity.estimated_spirv_words));
                }
                JobWeight::Normal if tier == 0 => normal.push_back(item),
                JobWeight::Normal => tail.push((Reverse(work(&item)), item)),
            }
        }
        tail.sort_by_key(|&(cost, _)| cost);
        normal.extend(tail.into_iter().map(|(_, item)| item));
        heavy_items.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| b.2.cmp(&a.2)));
        let heavy: VecDeque<T> = heavy_items.into_iter().map(|(item, _, _)| item).collect();
        Self {
            state: Mutex::new(QueueState { heavy, normal }),
        }
    }

    fn pop_lazy(&self, heavy_sem: &HeavySemaphore) -> Option<(T, bool)> {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !s.heavy.is_empty() {
            if heavy_sem.would_admit_one() {
                return s.heavy.pop_front().map(|item| (item, true));
            }
            if let Some(item) = s.normal.pop_front() {
                return Some((item, false));
            }
            return s.heavy.pop_front().map(|item| (item, true));
        }
        s.normal.pop_front().map(|item| (item, false))
    }

    fn has_pending(&self) -> bool {
        let s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        !s.heavy.is_empty() || !s.normal.is_empty()
    }

    fn stop(&self) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.heavy.clear();
        s.normal.clear();
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum StageKey {
    Geom(usize, usize),
    MaterialMesh(usize, usize),
    /// A vertex file built with an input layout of its own ([`Programs::laid`]): the file, and
    /// the layout by what it holds. Another object than the file's with its usual layout.
    Laid(usize, usize, u64),
    Pixel(usize, usize, [u8; 8]),
    Compute(usize, usize, bool),
    Origin([u8; 32], [u8; 8]),
    Spirv([u8; 32]),
}

#[derive(Default)]
struct JobMeta {
    weight: usize,
    bucket: u8,
    stages: [Option<StageKey>; 3],
}

fn graphics_info(
    db: &Shipped,
    k: usize,
    buckets: PrecompileBuckets,
    override_output_kinds: Option<[u8; 8]>,
) -> JobMeta {
    let Ok(g) = db.graphics(k) else {
        return JobMeta::default();
    };
    let primitive = g.primitive.is_some();
    let px = g.pixel.map(|(code, _)| (code.as_ptr() as usize, code.len()));
    let geom = g
        .primitive
        .or(g.vertex)
        .map(|(code, _)| (code.as_ptr() as usize, code.len()));
    let px_len = px.map_or(0, |x| x.1);
    let geom_len = geom.map_or(0, |x| x.1);
    let ps_wave64 = pixel_wave64(&g);
    let geom_mult = if primitive {
        buckets.primitive_geom_mult
    } else {
        buckets.vertex_geom_mult
    };
    let px_mult = if ps_wave64 {
        buckets.wave64_pixel_mult
    } else {
        buckets.wave32_pixel_mult
    };
    let weight = geom_len
        .saturating_mul(geom_mult)
        .saturating_add(px_len.saturating_mul(px_mult));
    let output_kinds =
        override_output_kinds.unwrap_or_else(|| pipeline::native_target_output_kinds(g.targets));
    let stages = [
        geom.map(|(p, l)| StageKey::Geom(p, l)),
        px.map(|(p, l)| StageKey::Pixel(p, l, output_kinds)),
        None,
    ];
    let bucket = buckets.bucket(true, primitive || ps_wave64, weight);
    JobMeta {
        weight,
        bucket,
        stages,
    }
}

fn compute_info(db: &Shipped, k: usize, counted: bool, buckets: PrecompileBuckets) -> JobMeta {
    match db.compute(k) {
        Ok(c) if !c.code.is_empty() => cs_info(c.code, compute_wave64(c.packet), counted, buckets),
        _ => JobMeta::default(),
    }
}

fn cs_info(code: &[u8], wave64: bool, counted: bool, buckets: PrecompileBuckets) -> JobMeta {
    let weight = if wave64 { code.len().saturating_mul(buckets.wave64_compute_mult) } else { code.len() };
    JobMeta {
        weight,
        bucket: buckets.bucket(false, false, weight),
        stages: [Some(StageKey::Compute(code.as_ptr() as usize, code.len(), counted)), None, None],
    }
}

struct ScheduleCtx<'a> {
    p: &'a Programs,
    buckets: PrecompileBuckets,
}

/// The stage lock of a pass's vertex file: the file's own, or with a layout of the pass's own
/// (`laid`) one named by that layout too. Built with another layout the file makes another
/// object, which the lock of the file alone would count as made once the plain pass has built.
fn vertex_lock(vertex: &[u8], laid: Option<&[pengvin_shader::linkage::InputElement]>) -> StageKey {
    use std::hash::{Hash, Hasher};
    let (at, len) = (vertex.as_ptr() as usize, vertex.len());
    let Some(layout) = laid else { return StageKey::Geom(at, len) };
    let mut hash = std::collections::hash_map::DefaultHasher::new();
    for e in layout {
        (&e.name, e.index, e.format, e.slot, e.offset, e.per_instance, e.step).hash(&mut hash);
    }
    StageKey::Laid(at, len, hash.finish())
}

/// The output kinds a pixel shader file's stage lock is named by: per target the file declares,
/// the class of the target it is built for (`targets`: an entry's, by slot; a pass's are of the
/// classes the file declares), and zero for the others, which the stage does not write. So an
/// entry's file job and a pass's job that make the same pixel object from the file hold one lock,
/// whatever other targets the entry has.
fn written_kinds(targets: Option<[u8; 8]>, pixel: &[u8]) -> [u8; 8] {
    let Some(declared) = pipeline::declared_outputs(pixel) else { return targets.unwrap_or_default() };
    std::array::from_fn(|k| match (declared[k], targets) {
        (0, _) => 0,
        (_, Some(targets)) => targets[k],
        (30, None) => 1,
        (32, None) => 2,
        (_, None) => 0,
    })
}

/// Lock only stages present in the pass.
fn pair_info(ctx: &ScheduleCtx<'_>, i: usize) -> JobMeta {
    let files = &ctx.p.files;
    let Some((vertex, pixel)) = ctx.p.pairs.get(i).and_then(|(v, p)| Some((files.get(v)?, p.as_ref().and_then(|h| files.get(h))))) else {
        return JobMeta::default();
    };
    let pixel_key = pixel.map(|p| StageKey::Pixel(p.as_ptr() as usize, p.len(), written_kinds(None, p)));
    let weight = vertex.len().saturating_mul(ctx.buckets.vertex_geom_mult)
        .saturating_add(pixel.map_or(0, Vec::len).saturating_mul(ctx.buckets.wave32_pixel_mult));
    JobMeta {
        weight,
        bucket: ctx.buckets.bucket(true, false, weight),
        stages: [Some(vertex_lock(vertex, laid_of(ctx.p.pairs.len(), &ctx.p.laid, i))), pixel_key, None],
    }
}

/// The layout of its own that pass `i` of `pairs` passes has: the last `laid.len()` have one each.
fn laid_of(pairs: usize, laid: &[Vec<pengvin_shader::linkage::InputElement>], i: usize) -> Option<&[pengvin_shader::linkage::InputElement]> {
    laid.get(i.checked_sub(pairs.checked_sub(laid.len())?)?).map(Vec::as_slice)
}

/// The entry's weight and bucket; its stage locks are the shader files', whose objects are not
/// the entry's: shared with the entry's job they would count as warm once it built.
fn files_info(ctx: &ScheduleCtx<'_>, k: usize) -> JobMeta {
    let mut meta = graphics_info(&ctx.p.db, k, ctx.buckets, None);
    let files = ctx.p.db.graphics(k).ok().and_then(|g| super::shipped::entry_containers(&g, &ctx.p.files));
    let kinds = match meta.stages[1] {
        Some(StageKey::Pixel(_, _, kinds)) => kinds,
        _ => [0; 8],
    };
    meta.stages = match files {
        Some(f) => [
            f[5].or(f[0]).map(|b| StageKey::Geom(b.as_ptr() as usize, b.len())),
            f[1].map(|b| StageKey::Pixel(b.as_ptr() as usize, b.len(), written_kinds(Some(kinds), b))),
            None,
        ],
        None => [None; 3],
    };
    meta
}

fn origin_info(ctx: &ScheduleCtx<'_>, u: &Use) -> JobMeta {
    let is_gfx = u.kind == first_use::GRAPHICS;
    let output_kinds = if is_gfx { pipeline::target_output_kinds(&u.targets) } else { [0; 8] };
    match u.origin.map(|id| ctx.p.walk(id, |_, _| {})) {
        Some(first_use::Walked::Found(Job::Graphics(k))) => graphics_info(&ctx.p.db, k, ctx.buckets, Some(output_kinds)),
        Some(first_use::Walked::Found(Job::Compute(k, _))) => compute_info(&ctx.p.db, k, u.kind == first_use::COUNTED, ctx.buckets),
        Some(first_use::Walked::Recorded(id, _, payload)) => {
            let weight = if is_gfx { payload.len().saturating_mul(ctx.buckets.origin_graphics_mult) } else { payload.len() };
            let tag = if is_gfx { output_kinds } else { [u.kind; 8] };
            JobMeta {
                weight,
                bucket: ctx.buckets.bucket(is_gfx, false, weight),
                stages: [Some(StageKey::Origin(id, tag)), None, None],
            }
        }
        _ => JobMeta::default(),
    }
}

/// A drawn variant's pixel stage is another object than its plain job's ([`DrawnAs`]), so its lock
/// is another: shared, the variant would count as warm once the plain job built and be charged
/// nothing for a stage it compiles.
fn drawn_locks(mut meta: JobMeta, drawn: u8) -> JobMeta {
    for stage in meta.stages.iter_mut().flatten() {
        if let StageKey::Pixel(_, _, kinds) = stage {
            kinds.iter_mut().for_each(|k| *k |= drawn << 4);
        }
    }
    meta
}

fn job_schedule_info(ctx: &ScheduleCtx<'_>, job: Job) -> JobMeta {
    match job {
        Job::Graphics(k) => graphics_info(&ctx.p.db, k, ctx.buckets, None),
        Job::Material(source, masked) => {
            let mut info = drawn_locks(job_schedule_info(ctx, source.plain()), DrawnAs::BATCHED | u8::from(masked));
            for stage in info.stages.iter_mut().flatten() {
                if let StageKey::Geom(at, bytes) = *stage {
                    *stage = StageKey::MaterialMesh(at, bytes);
                }
            }
            info
        }
        Job::Files(k, drawn) => drawn_locks(files_info(ctx, k), drawn),
        Job::Pair(i, drawn) => drawn_locks(pair_info(ctx, i), drawn),
        Job::Compute(k, counted) | Job::Merged(k, counted) => compute_info(&ctx.p.db, k, counted, ctx.buckets),
        Job::ComputeGuess(k, _) => compute_info(&ctx.p.db, k, false, ctx.buckets),
        Job::Bvh(k) => {
            let cs = &ctx.p.bvh[&k];
            cs_info(&cs.code, cs.wave64, BVH[k].1, ctx.buckets)
        }
        Job::Use(i) | Job::Shadow(i) | Job::Table(i) => ctx.p.uses.get(i).map_or_else(JobMeta::default, |u| origin_info(ctx, u)),
    }
}

#[derive(Clone, Copy)]
struct ScheduledItem<T: Copy> {
    tier: u8,
    weight: usize,
    bucket: u8,
    kind: Kind,
    stages: [Option<StageKey>; 3],
    seq: usize,
    job: T,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Light,
    /// Classified heavy, not yet looked at; a worker takes it whatever the permits, to look.
    Unprobed,
    /// Charged by its largest stage: its stages compile one after another on its worker.
    Heavy(u64),
}

type ItemKey = (Reverse<u8>, usize, Reverse<usize>);

const FIRST_KEY: ItemKey = (Reverse(u8::MAX), 0, Reverse(usize::MAX));

const LAST_KEY: ItemKey = (Reverse(0), usize::MAX, Reverse(0));

type HeavyAt = (Reverse<u8>, u64, ItemKey);

/// The largest that fits in the best tier with one that fits: a first use goes before a guess.
fn heavy_fitting<T: Copy>(
    heavy: &BTreeMap<HeavyAt, ScheduledItem<T>>,
    room: HeavyRoom,
) -> Option<(&HeavyAt, &ScheduledItem<T>)> {
    let most = match room {
        HeavyRoom::Any => u64::MAX,
        HeavyRoom::Bytes(bytes) => bytes,
        HeavyRoom::Full => return None,
    };
    let mut tier = heavy.last_key_value()?.0.0;
    loop {
        let mut fits = heavy.range((tier, 0, FIRST_KEY)..=(tier, most, LAST_KEY));
        if let Some(found) = fits.next_back() {
            return Some(found);
        }
        tier = heavy.range(..(tier, 0, FIRST_KEY)).next_back()?.0.0;
    }
}

impl<T: Copy> PartialEq for ScheduledItem<T> {
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key()
    }
}

impl<T: Copy> Eq for ScheduledItem<T> {}

impl<T: Copy> PartialOrd for ScheduledItem<T> {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl<T: Copy> Ord for ScheduledItem<T> {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        self.key().cmp(&other.key())
    }
}

impl<T: Copy> ScheduledItem<T> {
    fn key(&self) -> ItemKey {
        (Reverse(self.tier), self.weight, Reverse(self.seq))
    }

    fn blocking_stage(&self, active: &HashSet<StageKey>) -> Option<StageKey> {
        self.stages.into_iter().flatten().find(|st| active.contains(st))
    }

    fn all_warm(&self, warm: &HashSet<StageKey>) -> bool {
        let mut any = false;
        for st in self.stages.into_iter().flatten() {
            any = true;
            if !warm.contains(&st) {
                return false;
            }
        }
        any
    }
}

struct SchedulerState<T: Copy> {
    heaps: [[BinaryHeap<ScheduledItem<T>>; 2]; 3],
    heavy: [BTreeMap<HeavyAt, ScheduledItem<T>>; 3],
    bucket_mb: [usize; 3],
    active_stages: HashSet<StageKey>,
    warm_stages: HashSet<StageKey>,
    waiting_on: HashMap<StageKey, Vec<ScheduledItem<T>>>,
    mem_used_mb: usize,
    mem_budget_mb: usize,
    tail_budget_mb: usize,
    /// Bucket 0 jobs stay counted while parked on a stage or running.
    small_remaining: usize,
    in_flight: usize,
    /// Counted from the pop, before they hold a permit.
    heavy_in_flight: usize,
    heavy_bytes: u64,
    stopped: bool,
    taken: usize,
}

impl<T: Copy> SchedulerState<T> {
    fn bucket_fits(&self, b: usize) -> bool {
        let budget = if self.small_remaining == 0 {
            self.tail_budget_mb
        } else {
            self.mem_budget_mb
        };
        self.in_flight == 0 || self.bucket_mb[b] <= budget.saturating_sub(self.mem_used_mb)
    }

    fn count_heavy(&mut self, charge: u64) {
        self.heavy_in_flight += 1;
        self.heavy_bytes = self.heavy_bytes.saturating_add(charge);
    }

    fn uncount_heavy(&mut self, charge: u64) {
        self.heavy_in_flight = self.heavy_in_flight.saturating_sub(1);
        self.heavy_bytes = self.heavy_bytes.saturating_sub(charge);
    }
}

/// Passes over heavy items the semaphore would not admit, so a worker waits for a permit only
/// when nothing else can run.
struct Scheduler<T: Copy> {
    state: Mutex<SchedulerState<T>>,
    cv: Condvar,
}

struct Dispatched<T: Copy> {
    item: ScheduledItem<T>,
    locked_stages: [Option<StageKey>; 3],
    charged_mb: usize,
    small: bool,
    heavy: Option<u64>,
}

enum Next<T: Copy> {
    Item(Box<Dispatched<T>>),
    Done,
    Wait,
    WaitForHeavy,
}

const HEAVY_RECHECK: Duration = Duration::from_millis(100);

impl<T: Copy> Scheduler<T> {
    fn new(
        items: impl IntoIterator<Item = (u8, T, JobMeta, Kind)>,
        bucket_mb: [usize; 3],
        mem_budget_mb: usize,
        tail_budget_mb: usize,
    ) -> Self {
        let mut state = SchedulerState {
            heaps: Default::default(),
            heavy: Default::default(),
            bucket_mb,
            active_stages: HashSet::new(),
            warm_stages: HashSet::new(),
            waiting_on: HashMap::new(),
            mem_used_mb: 0,
            mem_budget_mb,
            tail_budget_mb,
            small_remaining: 0,
            in_flight: 0,
            heavy_in_flight: 0,
            heavy_bytes: 0,
            stopped: false,
            taken: 0,
        };
        Self::take_in(&mut state, items);
        Self {
            state: Mutex::new(state),
            cv: Condvar::new(),
        }
    }

    fn take_in(state: &mut SchedulerState<T>, items: impl IntoIterator<Item = (u8, T, JobMeta, Kind)>) {
        for (tier, job, meta, kind) in items {
            let bucket = usize::from(meta.bucket).min(state.bucket_mb.len() - 1);
            let item = ScheduledItem {
                tier,
                weight: meta.weight,
                bucket: bucket as u8,
                kind,
                stages: meta.stages,
                seq: state.taken,
                job,
            };
            state.taken += 1;
            state.small_remaining += usize::from(bucket == 0);
            Self::push(state, bucket, item);
        }
    }

    fn add(&self, items: impl IntoIterator<Item = (u8, T, JobMeta, Kind)>) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        Self::take_in(&mut s, items);
        self.cv.notify_all();
    }

    fn push(state: &mut SchedulerState<T>, bucket: usize, item: ScheduledItem<T>) {
        match item.kind {
            Kind::Light => state.heaps[bucket][0].push(item),
            Kind::Unprobed => state.heaps[bucket][1].push(item),
            Kind::Heavy(charge) => {
                let at = (Reverse(item.tier), charge, item.key());
                state.heavy[bucket].insert(at, item);
            }
        }
    }

    fn stop(&self) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.stopped = true;
        self.cv.notify_all();
    }

    fn has_pending(&self) -> bool {
        let s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.heaps.iter().flatten().any(|h| !h.is_empty())
            || s.heavy.iter().any(|h| !h.is_empty())
            || !s.waiting_on.is_empty()
    }

    fn in_flight(&self) -> usize {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).in_flight
    }

    fn pop(&self, heavy_sem: &HeavySemaphore) -> Option<Dispatched<T>> {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            s = match self.next(&mut s, heavy_sem) {
                Next::Item(d) => return Some(*d),
                Next::Done => return None,
                Next::Wait => {
                    pengvin_core::measurement::instruments::timed("shader.queue_wait_ns", || {
                        self.cv.wait(s)
                    })
                    .unwrap_or_else(|e| e.into_inner())
                }
                // The RSS can fall, or a permit be released, with nothing here finishing.
                Next::WaitForHeavy => {
                    let waited = pengvin_core::measurement::instruments::timed(
                        "shader.permit_wait_ns",
                        || self.cv.wait_timeout(s, HEAVY_RECHECK),
                    );
                    waited.unwrap_or_else(|e| e.into_inner()).0
                }
            };
        }
    }

    /// Under the lock: O(log N) per bucket and tier, and one RSS read only where a heavy waits.
    fn next(&self, state: &mut SchedulerState<T>, heavy_sem: &HeavySemaphore) -> Next<T> {
        // Asked once: by the RSS it reads /proc.
        let mut room = None;
        loop {
            if state.stopped {
                self.cv.notify_all();
                return Next::Done;
            }
            let fits = |b: usize| state.bucket_fits(b);
            let buckets = 0..state.bucket_mb.len();
            let heavy_waits = buckets
                .clone()
                .any(|b| fits(b) && !state.heavy[b].is_empty());
            let room = if heavy_waits {
                *room.get_or_insert_with(|| {
                    heavy_sem.room_beside(state.heavy_in_flight, state.heavy_bytes)
                })
            } else {
                HeavyRoom::Full
            };
            let mut pick: Option<(ItemKey, Pick)> = None;
            let mut consider = |key: ItemKey, at: Pick| {
                if pick.is_none_or(|(best, _)| key > best) {
                    pick = Some((key, at));
                }
            };
            for b in buckets.clone().filter(|&b| fits(b)) {
                for (heap, h) in state.heaps[b].iter().enumerate() {
                    if let Some(item) = h.peek() {
                        consider(item.key(), Pick::Heap(b, heap));
                    }
                }
                if let Some((&at, item)) = heavy_fitting(&state.heavy[b], room) {
                    consider(item.key(), Pick::Heavy(b, at));
                }
            }
            let pick = match pick {
                Some((_, at)) => at,
                None if state.in_flight > 0 && heavy_waits => return Next::WaitForHeavy,
                None if state.in_flight > 0 => return Next::Wait,
                // Nothing in flight: the best heavy item runs alone, whatever the room.
                None => match buckets
                    .filter_map(|b| Some((b, *state.heavy[b].last_key_value()?.0)))
                    .max_by_key(|&(_, at)| at)
                {
                    Some((b, at)) => Pick::Heavy(b, at),
                    None => {
                        self.cv.notify_all();
                        return Next::Done;
                    }
                },
            };
            let (b, item) = match pick {
                Pick::Heap(b, heap) => (b, state.heaps[b][heap].pop().unwrap()),
                Pick::Heavy(b, at) => (b, state.heavy[b].remove(&at).unwrap()),
            };
            if let Some(blocker) = item.blocking_stage(&state.active_stages) {
                state.waiting_on.entry(blocker).or_default().push(item);
                continue;
            }
            let was_warm = item.all_warm(&state.warm_stages);
            let charged_mb = if was_warm { 0 } else { state.bucket_mb[b] };
            let mut locked_stages = [None, None, None];
            for (slot, st) in locked_stages.iter_mut().zip(item.stages) {
                if let Some(st) = st
                    && !state.warm_stages.contains(&st)
                    && state.active_stages.insert(st)
                {
                    *slot = Some(st);
                }
            }
            let heavy = match item.kind {
                Kind::Heavy(charge) => Some(charge),
                Kind::Light | Kind::Unprobed => None,
            };
            if let Some(charge) = heavy {
                state.count_heavy(charge);
            }
            state.in_flight += 1;
            state.mem_used_mb = state.mem_used_mb.saturating_add(charged_mb);
            return Next::Item(Box::new(Dispatched {
                item,
                locked_stages,
                charged_mb,
                small: b == 0,
                heavy,
            }));
        }
    }

    /// Whether a looked-at item builds now: as light where nothing compiles, else as heavy where
    /// [`Self::next`] would take it; otherwise it goes back to wait with the heavy ones.
    fn settle(
        &self,
        d: &mut Dispatched<T>,
        charge: Option<u64>,
        heavy_sem: &HeavySemaphore,
    ) -> bool {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let state = &mut *s;
        let Some(charge) = charge else {
            state.mem_used_mb = state.mem_used_mb.saturating_sub(d.charged_mb);
            if d.charged_mb > 0 {
                self.cv.notify_all();
            }
            d.charged_mb = 0;
            return true;
        };
        d.item.kind = Kind::Heavy(charge);
        // After the checkpoint stopped the step no build is started: the next launch has it.
        let starts = !state.stopped
            && heavy_sem
                .room_beside(state.heavy_in_flight, state.heavy_bytes)
                .fits(charge);
        if starts {
            state.count_heavy(charge);
            d.heavy = Some(charge);
            return true;
        }
        Self::push(state, usize::from(d.item.bucket), d.item);
        state.small_remaining += usize::from(d.item.bucket == 0);
        self.release(state, d, false);
        self.cv.notify_all();
        false
    }

    fn finish(&self, d: &Dispatched<T>, warmed: bool) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        self.release(&mut s, d, warmed);
    }

    fn release(&self, state: &mut SchedulerState<T>, d: &Dispatched<T>, warmed: bool) {
        let locked_stages = d.locked_stages;
        state.small_remaining -= usize::from(d.small);
        state.in_flight = state.in_flight.saturating_sub(1);
        if let Some(charge) = d.heavy {
            state.uncount_heavy(charge);
        }
        state.mem_used_mb = state.mem_used_mb.saturating_sub(d.charged_mb);
        if warmed {
            state.warm_stages.extend(locked_stages.into_iter().flatten());
        }
        let mut unlocked = 0usize;
        for st in locked_stages.into_iter().flatten() {
            state.active_stages.remove(&st);
            if let Some(waiters) = state.waiting_on.remove(&st) {
                unlocked += waiters.len();
                for mut w in waiters {
                    let bucket = if w.all_warm(&state.warm_stages) {
                        state.small_remaining += usize::from(w.bucket != 0);
                        if matches!(w.kind, Kind::Heavy(_)) {
                            w.kind = Kind::Unprobed;
                        }
                        0
                    } else {
                        usize::from(w.bucket)
                    };
                    Self::push(state, bucket, w);
                }
            }
        }
        let reserve_freed =
            d.small && state.small_remaining == 0 && state.tail_budget_mb > state.mem_budget_mb;
        let can_wake_mem = (d.charged_mb > 0 || reserve_freed)
            && (state.heaps[1..].iter().flatten().any(|h| !h.is_empty())
                || state.heavy[1..].iter().any(|h| !h.is_empty()));
        if unlocked > 1 || can_wake_mem || d.heavy.is_some() || state.in_flight == 0 {
            self.cv.notify_all();
        } else if unlocked == 1 {
            self.cv.notify_one();
        }
    }
}

#[derive(Clone, Copy)]
enum Pick {
    Heap(usize, usize),
    Heavy(usize, HeavyAt),
}

enum WorkQueue {
    Standard(Box<PrecompileQueue<(Job, usize)>>),
    Bucketed(Box<Scheduler<(Job, usize)>>),
}

impl WorkQueue {
    fn stop(&self) {
        match self {
            WorkQueue::Standard(q) => q.stop(),
            WorkQueue::Bucketed(s) => s.stop(),
        }
    }

    fn has_pending(&self) -> bool {
        match self {
            WorkQueue::Standard(q) => q.has_pending(),
            WorkQueue::Bucketed(s) => s.has_pending(),
        }
    }

    fn in_flight(&self) -> usize {
        match self {
            WorkQueue::Standard(_) => 0,
            WorkQueue::Bucketed(s) => s.in_flight(),
        }
    }
}

type ComputeGroups = HashMap<(usize, bool), Vec<usize>>;

/// What a job is prepared from.
struct Programs {
    bvh: BTreeMap<usize, NativeProgram>,
    db: Shipped,
    roots: HashMap<[u8; 32], Option<u32>>,
    by_source: HashMap<[u8; 32], Job>,
    uses: Vec<Use>,
    origins: HashMap<[u8; 32], (u8, Vec<u8>)>,
    /// The shader files the [`Job::Files`] and [`Job::Pair`] planned build from, by source hash
    /// ([`plan_from_files`]); while those are planned, every file an entry or a pass names.
    files: HashMap<[u8; 16], Vec<u8>>,
    /// The input layouts of the vertex shader files among `files` that call their fetch out of
    /// line ([`pipeline::file_layouts`], then [`super::ui_layouts`]).
    layouts: HashMap<[u8; 16], Vec<pengvin_shader::linkage::InputElement>>,
    /// (vertex-like file, optional pixel file) passes of the archive's effects and pairs of the
    /// binaries' embedded files, sorted ([`Job::Pair`] indexes it), then those of `laid`.
    pairs: Vec<super::shipped::Pass>,
    /// The input layouts of the last of `pairs`, in order: passes listed before, again, each with a
    /// layout other than its file's of `layouts` ([`super::code_layouts`], [`super::ui_layouts::shared`]).
    laid: Vec<Vec<pengvin_shader::linkage::InputElement>>,
    /// The scheduled leader maps to the programs in variant order, which can start elsewhere.
    merged: ComputeGroups,
}

impl Programs {
    fn new(
        db: Shipped,
        roots: HashMap<[u8; 32], Option<u32>>,
        by_source: HashMap<[u8; 32], Job>,
        uses: Vec<Use>,
        origins: HashMap<[u8; 32], (u8, Vec<u8>)>,
    ) -> Self {
        Programs {
            db,
            roots,
            by_source,
            uses,
            origins,
            bvh: BTreeMap::new(),
            merged: HashMap::new(),
            files: HashMap::new(),
            layouts: HashMap::new(),
            pairs: Vec::new(),
            laid: Vec::new(),
        }
    }

    fn open(db: Shipped, uses: Vec<Use>) -> Result<(Self, Vec<(usize, [u8; 32])>), String> {
        let ids = sources(&db)?;
        Ok(Self::identified(db, uses, ids))
    }

    fn identified(db: Shipped, uses: Vec<Use>, (graphics, compute): (Sources, Sources)) -> (Self, Vec<(usize, [u8; 32])>) {
        let roots = first_use::roots();
        let (by_source, unrooted) = jobs_by_source(graphics, compute, &roots, None);
        (Self::new(db, roots, by_source, uses, first_use::origins()), unrooted)
    }

    fn prediction(game: &Path, uses: Vec<Use>, only_requested: bool) -> Result<Self, String> {
        let origins = first_use::origins();
        let wanted = only_requested.then(|| {
            let mut native = HashSet::new();
            for id in uses.iter().filter_map(|u| u.origin) {
                if let first_use::Walked::Lost(base) = first_use::walk(id, &origins, |_| None::<()>, |_, _| {}) {
                    native.insert(base);
                }
            }
            native
        });
        if wanted.as_ref().is_some_and(HashSet::is_empty) {
            return Ok(Self::new(Shipped::empty()?, HashMap::new(), HashMap::new(), uses, origins));
        }
        let (db, (graphics, compute)) = Shipped::prediction(game, prediction_sources)?;
        let roots = first_use::roots();
        let (by_source, _) = jobs_by_source(graphics, compute, &roots, wanted.as_ref());
        Ok(Self::new(db, roots, by_source, uses, origins))
    }

    fn bare(db: Shipped) -> Self {
        Self::new(db, first_use::roots(), HashMap::new(), Vec::new(), HashMap::new())
    }

    fn describe(&self, job: Job) -> String {
        describe(&self.uses, &self.origins, job)
    }

    fn walk<'a>(&'a self, id: [u8; 32], through: impl FnMut([u8; 32], &'a [u8])) -> first_use::Walked<'a, Job> {
        first_use::walk(id, &self.origins, |at| self.by_source.get(at).copied(), through)
    }

    /// Pair `i`'s vertex-like and pixel files.
    fn pair_files(&self, i: usize) -> [Option<&[u8]>; 2] {
        match self.pairs.get(i) {
            Some((v, p)) => [self.files.get(v).map(Vec::as_slice), p.as_ref().and_then(|h| self.files.get(h)).map(Vec::as_slice)],
            None => [None, None],
        }
    }

    /// How many of `pairs` come before those of `laid`.
    fn own_pairs(&self) -> usize {
        self.pairs.len().saturating_sub(self.laid.len())
    }

    /// Pair `i`'s vertex file's input layout ([`Programs::laid`], [`Programs::layouts`]); empty for a
    /// mesh file or a vertex file with none.
    fn pair_layout(&self, i: usize) -> &[pengvin_shader::linkage::InputElement] {
        match laid_of(self.pairs.len(), &self.laid, i) {
            Some(layout) => layout,
            None => self.pairs.get(i).and_then(|(v, _)| self.layouts.get(v)).map_or(&[], Vec::as_slice),
        }
    }
}

#[derive(Default)]
struct Builds {
    in_group: HashMap<Job, Job>,
    made: HashMap<[u8; 5], [u8; 32]>,
    built: HashMap<[u8; 32], bool>,
    deferred: Option<Vec<Job>>,
    refused: Vec<Refused>,
    apart: HashSet<Job>,
    late: Vec<Job>,
}

enum Admission {
    Poisoned,
    Refused(u8),
    Duplicate,
    Deferred,
    Build([u8; 32]),
}

impl Guard {
    fn blocked(&self, key: &[u8; 32]) -> Option<Admission> {
        if self.poisoned.contains(key) {
            return Some(Admission::Poisoned);
        }
        self.refused.iter().find(|r| r.key == *key).map(|r| Admission::Refused(r.whose))
    }
}

struct Shared {
    programs: Programs,
    total: AtomicUsize,
    /// The sizing pass's, read-only once workers start; empty where it did not run.
    sizes: Sizes,
    queue: WorkQueue,
    started: Instant,
    workers: usize,
    width: Mutex<usize>,
    resized: Condvar,
    checkpoint_completed: bool,
    heavy_jobs: usize,
    heavy_permits: compiler::HeavyAdmission,
    builds: Mutex<Builds>,
    slowest: Mutex<SlowestTracker>,
    counts: Counts,
    guard: Guard,
    tick: mpsc::SyncSender<()>,
    failures: Mutex<Vec<String>>,
}

fn take_failures(shared: &Shared) -> Vec<String> {
    std::mem::take(&mut *shared.failures.lock().unwrap_or_else(|e| e.into_inner()))
}

fn watch(
    shared: &Shared,
    updates: &mpsc::Receiver<()>,
    note: &mut impl FnMut(&str),
    progress: &mut impl FnMut(&Progress),
    mut until: impl FnMut(&Progress, &mut dyn FnMut(&str)) -> bool,
) {
    loop {
        for line in take_failures(shared) {
            note(&line);
        }
        let p = shared.progress();
        progress(&p);
        if until(&p, &mut *note) {
            break;
        }
        let _ = updates.recv_timeout(Duration::from_millis(250));
    }
    shared.set_width(shared.workers);
    super::compiler::drain_pool();
    for line in take_failures(shared) {
        note(&line);
    }
}

const JOINED_WORK: u64 = 60_000;

fn join_hits(shared: &Arc<Shared>, updates: &mpsc::Receiver<()>, note: &mut impl FnMut(&str), progress: &mut impl FnMut(&Progress)) {
    let wanted = pipeline::hits::planned();
    if wanted.is_empty() {
        return;
    }
    let started = Instant::now();
    let programs = &shared.programs;
    let ids: HashSet<u32> = wanted.iter().flatten().copied().collect();
    let entries: Vec<usize> = (0..programs.db.compute_count()).collect();
    let found = chunked(&entries, |&k| {
        let cs = shipped_compute(programs, k)?;
        let id = pengvin_shader::spirv::program_id(&cs.code);
        ids.contains(&id).then_some((id, cs))
    });
    let known: HashMap<u32, NativeProgram> = match found {
        Ok(found) => found.into_iter().flatten().collect(),
        Err(why) => return note(&format!("ray hits are joined while you play: {why}")),
    };
    let families: Vec<_> = wanted
        .iter()
        .filter_map(|ids| pipeline::hits::Planned::of(ids.iter().filter_map(|id| known.get(id).cloned()).collect()))
        .collect();
    let count = families.len();
    if count == 0 {
        return;
    }
    shared.total.fetch_add(count, Ordering::Relaxed);
    shared.counts.work_total.fetch_add(count as u64 * JOINED_WORK, Ordering::Relaxed);
    families.iter().flat_map(|family| family.parts()).for_each(compiler::submit);
    let joined = Arc::new(AtomicUsize::new(0));
    for family in families {
        let (one, joined) = (Arc::clone(shared), Arc::clone(&joined));
        compiler::submit(move || {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| family.make())) {
                Ok(Ok(programs)) => {
                    joined.fetch_add(programs, Ordering::Relaxed);
                }
                Ok(Err(why)) => tracing::warn!(%why, "a family of ray hits is left for the title to join"),
                Err(_) => tracing::error!("a family of ray hits panicked and is left for the title to join"),
            }
            one.counts.finish(JOINED_WORK);
            let _ = one.tick.try_send(());
        });
    }
    let end = shared.counts.done.load(Ordering::Relaxed) + count;
    watch(shared, updates, note, progress, |p, _| p.done >= end.min(p.total));
    note(&format!(
        "{} ray hit programs joined into {count} shaders in {:.0}s",
        joined.load(Ordering::Relaxed),
        started.elapsed().as_secs_f64()
    ));
}

fn conclude(report: &mut Report, vk: &super::backend::VkBackend, c: &Counts, note: &mut impl FnMut(&str)) {
    report.object_store = super::backend::object_store_stats();
    if let Some(catalog) = &vk.object_store.catalog {
        note(&catalog.report());
    }
    report.cached = c.cached.load(Ordering::Relaxed);
    report.compiled = c.compiled.load(Ordering::Relaxed);
    report.failed = c.failed.load(Ordering::Relaxed);
    report.failed_translation = c.failed_translation.load(Ordering::Relaxed);
    report.failed_driver = c.failed_driver.load(Ordering::Relaxed);
    report.carried = c.carried.load(Ordering::Relaxed);
    report.carried_cached = c.carried_cached.load(Ordering::Relaxed);
    report.carried_rebuilt = c.carried_rebuilt.load(Ordering::Relaxed);
    report.refused = c.refused.load(Ordering::Relaxed);
    report.wrong_guesses = c.wrong_guesses.load(Ordering::Relaxed);
    report.unknown_targets = c.unknown_targets.load(Ordering::Relaxed);
    report.other_stages = c.other_stages.load(Ordering::Relaxed);
    report.same_pipeline = c.same.load(Ordering::Relaxed);
    report.skipped_poisoned = c.poisoned.load(Ordering::Relaxed);
    report.pipelines = report.cached + report.compiled + report.failed;
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct FirstUseCensus {
    pub graphics_entries: usize,
    pub compute_entries: usize,
    pub uses: [usize; 3],
    pub from_archive: [usize; 3],
    pub compute_without_root: [usize; 3],
    pub in_origins: [usize; 5],
    pub derived_from_archive: usize,
    pub unknown: [usize; 3],
    pub depth_formats: Vec<(u32, usize)>,
    pub recorded_without_d16_s8: bool,
}

#[derive(Debug, Default)]
pub struct ProgramSet {
    pub graphics_entries: usize,
    pub compute_entries: usize,
    pub unreadable: Vec<(char, usize, String)>,
    pub other_stages: usize,
    pub graphics: Vec<[u8; 32]>,
    pub compute: Vec<[u8; 32]>,
    pub stage_binaries: usize,
    pub stage_sets: usize,
    pub code_blobs: usize,
    pub hash: [u8; 32],
}

fn set_hash(graphics: &[[u8; 32]], compute: &[[u8; 32]]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"programs");
    for list in [graphics, compute] {
        h.update(&(list.len() as u64).to_le_bytes());
        for source in list {
            h.update(source);
        }
    }
    *h.finalize().as_bytes()
}

pub fn program_set(game: &Path) -> Result<ProgramSet, String> {
    let db = Shipped::open(game)?;
    let mut set = ProgramSet { graphics_entries: db.graphics_count(), compute_entries: db.compute_count(), ..ProgramSet::default() };
    let mut graphics = HashSet::new();
    let mut compute = HashSet::new();
    let mut binaries = HashSet::new();
    let mut sets = HashSet::new();
    let mut codes = HashSet::new();
    let hash_of = |bytes: &[u8]| *blake3::hash(bytes).as_bytes();
    for k in 0..db.graphics_count() {
        match db.graphics(k) {
            Err(e) => set.unreadable.push(('g', k, e)),
            Ok(g) if g.other_stages => set.other_stages += 1,
            Ok(g) => {
                graphics.insert(g.source());
                let stages = [g.pixel, g.vertex, g.primitive].map(|piece| piece.map(|(code, _)| hash_of(code)));
                for code in stages.iter().flatten() {
                    binaries.insert(*code);
                    codes.insert(*code);
                }
                sets.insert(stages);
            }
        }
    }
    for k in 0..db.compute_count() {
        match db.compute(k) {
            Err(e) => set.unreadable.push(('c', k, e)),
            Ok(c) => {
                compute.insert(c.source());
                codes.insert(hash_of(c.code));
            }
        }
    }
    let mut graphics: Vec<[u8; 32]> = graphics.into_iter().collect();
    let mut compute: Vec<[u8; 32]> = compute.into_iter().collect();
    graphics.sort_unstable();
    compute.sort_unstable();
    set.hash = set_hash(&graphics, &compute);
    set.graphics = graphics;
    set.compute = compute;
    set.stage_binaries = binaries.len();
    set.stage_sets = sets.len();
    set.code_blobs = codes.len();
    Ok(set)
}

struct EntryStages {
    source: [u8; 32],
    stages: Vec<[u8; 16]>,
    complete: bool,
}

#[derive(Debug)]
struct Program {
    stages: Vec<[u8; 16]>,
    complete: bool,
}

#[derive(Debug, Default)]
pub struct ShippedStages {
    pub entry_stages: usize,
    pub unpaired_containers: usize,
    pub embedded_only: usize,
    pub entry_stages_without_container: usize,
    pub archive_containers: usize,
    pub embedded_containers: usize,
    pub unreadable_entries: usize,
    pub incomplete_entries: usize,
    pub shared_sources: usize,
    pub shared_sources_differing: usize,
    pub broken_containers: usize,
    pub unhashed_containers: usize,
    pub stages: Vec<[u8; 16]>,
    pub hash: [u8; 32],
    containers: Vec<[u8; 16]>,
    programs: HashMap<[u8; 32], Program>,
}

impl ShippedStages {
    fn from_parts(
        entries: Vec<EntryStages>,
        unreadable_entries: usize,
        archive: &HashSet<[u8; 16]>,
        (broken_containers, unhashed_containers): (usize, usize),
        embedded: &HashSet<[u8; 16]>,
    ) -> Self {
        let incomplete_entries = entries.iter().filter(|e| !e.complete).count();
        let mut sources: HashMap<[u8; 32], Vec<EntryStages>> = HashMap::new();
        for e in entries {
            sources.entry(e.source).or_default().push(e);
        }
        let shared_sources = sources.values().filter(|v| v.len() > 1).count();
        let shared_sources_differing = sources
            .values()
            .filter(|v| {
                let list = |e: &EntryStages| {
                    let mut s = e.stages.clone();
                    s.sort_unstable();
                    s.dedup();
                    s
                };
                v.iter().any(|e| list(e) != list(&v[0]))
            })
            .count();
        let programs: HashMap<[u8; 32], Program> = sources
            .into_iter()
            .map(|(source, v)| {
                let complete = v.iter().all(|e| e.complete);
                let mut stages: Vec<[u8; 16]> = v.into_iter().flat_map(|e| e.stages).collect();
                stages.sort_unstable();
                stages.dedup();
                (source, Program { stages, complete })
            })
            .collect();
        let entry: HashSet<[u8; 16]> = programs.values().flat_map(|p| p.stages.iter()).copied().collect();
        let unpaired: HashSet<[u8; 16]> = archive.difference(&entry).copied().collect();
        let only: HashSet<[u8; 16]> = embedded.iter().filter(|h| !entry.contains(*h) && !archive.contains(*h)).copied().collect();
        let mut stages: Vec<[u8; 16]> = entry.iter().chain(&unpaired).chain(&only).copied().collect();
        stages.sort_unstable();
        let mut containers: Vec<[u8; 16]> = archive.union(embedded).copied().collect();
        containers.sort_unstable();
        let mut h = blake3::Hasher::new();
        h.update(b"stages");
        h.update(&(stages.len() as u64).to_le_bytes());
        for stage in &stages {
            h.update(stage);
        }
        ShippedStages {
            entry_stages: entry.len(),
            unpaired_containers: unpaired.len(),
            embedded_only: only.len(),
            entry_stages_without_container: entry.difference(archive).count(),
            archive_containers: archive.len(),
            embedded_containers: embedded.len(),
            unreadable_entries,
            incomplete_entries,
            shared_sources,
            shared_sources_differing,
            broken_containers,
            unhashed_containers,
            stages,
            hash: *h.finalize().as_bytes(),
            containers,
            programs,
        }
    }

    pub fn contains(&self, stage: &[u8; 16]) -> bool {
        self.stages.binary_search(stage).is_ok()
    }

    pub fn has_container(&self, stage: &[u8; 16]) -> bool {
        self.containers.binary_search(stage).is_ok()
    }
}

pub fn stage_set(game: &Path) -> Result<ShippedStages, String> {
    let db = Shipped::open(game)?;
    let mut entries = Vec::new();
    let mut unreadable = 0;
    for k in 0..db.graphics_count() {
        let Ok(g) = db.graphics(k) else {
            unreadable += 1;
            continue;
        };
        let metas = db.graphics_stage_metas(k).ok();
        let stages: Vec<[u8; 16]> = metas.iter().flatten().filter_map(|m| super::shipped::source_hash(m)).collect();
        let complete = metas.is_some_and(|m| !m.is_empty() && m.len() == stages.len());
        entries.push(EntryStages { source: g.source(), stages, complete });
    }
    for k in 0..db.compute_count() {
        let Ok(c) = db.compute(k) else {
            unreadable += 1;
            continue;
        };
        let stages: Vec<[u8; 16]> = super::shipped::source_hash(c.meta).into_iter().collect();
        entries.push(EntryStages { source: c.source(), complete: !stages.is_empty(), stages });
    }
    let mut archive: HashSet<[u8; 16]> = HashSet::new();
    let (mut broken, mut unhashed) = (0, 0);
    super::shipped::visit_named_containers(game, "", |_, container| match container.as_ref().map(container_hash) {
        Ok(Some(h)) => {
            archive.insert(h);
        }
        Ok(None) => unhashed += 1,
        Err(_) => broken += 1,
    })?;
    Ok(ShippedStages::from_parts(entries, unreadable, &archive, (broken, unhashed), &embedded_hashes(game)))
}

fn container_hash(c: &pengvin_shader::Container<'_>) -> Option<[u8; 16]> {
    c.part(pengvin_shader::FourCC(*b"HASH"))?.data.get(4..20)?.try_into().ok()
}

fn embedded_hashes(game: &Path) -> HashSet<[u8; 16]> {
    EMBEDDED.iter().flat_map(|f| super::shipped::embedded_hashes(&game.join(f))).collect()
}

fn source_sets(db: &Shipped) -> Result<[HashSet<[u8; 32]>; 2], String> {
    let (graphics, compute) = sources(db)?;
    Ok([graphics, compute].map(|list| list.into_iter().flatten().collect()))
}

fn stage_metas(db: &Shipped) -> (Vec<&[u8]>, usize) {
    let (mut metas, mut unreadable) = (Vec::new(), 0);
    for k in 0..db.graphics_count() {
        match db.graphics_stage_metas(k) {
            Ok(stage_metas) => metas.extend(stage_metas),
            Err(_) => unreadable += 1,
        }
    }
    metas.extend((0..db.compute_count()).filter_map(|k| Some(db.compute(k).ok()?.meta)));
    (metas, unreadable)
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct OutsideStages {
    pub uses: usize,
    pub archive_uses: usize,
    pub title_code_uses: usize,
    pub incomplete_archive_uses: usize,
    pub native_uses: usize,
    pub unresolved_uses: usize,
    pub no_origin_uses: usize,
    pub unknown_origin_uses: usize,
    pub unknown_origins: usize,
    pub unknown_listed: Vec<[u8; 32]>,
    pub unhashed_shader_uses: usize,
    pub stages: usize,
    pub archive_stages: usize,
    pub title_code_stages: usize,
    pub roots: usize,
    pub roots_outside: usize,
    pub roots_unrecorded: usize,
    pub roots_listed: Vec<[u8; 32]>,
    pub root_stages_outside: usize,
    pub root_stages_listed: Vec<[u8; 16]>,
    pub outside_stages: usize,
    pub title_code_outside: usize,
    pub archive_outside: usize,
    pub outside_listed: Vec<[u8; 16]>,
    pub archive_stages_without_container: usize,
    pub journal_faults: Vec<String>,
}

impl OutsideStages {
    pub fn proven(&self) -> bool {
        self.journal_faults.is_empty()
            && self.uses != 0
            && self.outside_stages == 0
            && self.roots_unrecorded == 0
            && self.root_stages_outside == 0
            && self.unresolved_uses == 0
            && self.incomplete_archive_uses == 0
            && self.unhashed_shader_uses == 0
    }
}

pub fn outside_stages(set: &ShippedStages, journal: &Path) -> OutsideStages {
    let (uses, roots) = first_use::journals_in(journal);
    let natives = first_use::native_stages(journal);
    let mut out = outside_stages_of(set, &uses, &first_use::origin_records(journal), &natives);
    count_roots(set, roots.into_keys(), &natives, &mut out);
    out.journal_faults = first_use::journal_faults(journal, uses.len());
    out
}

fn count_roots(
    set: &ShippedStages,
    roots: impl Iterator<Item = [u8; 32]>,
    natives: &HashMap<[u8; 32], [u8; 16]>,
    out: &mut OutsideStages,
) {
    let mut outside = HashSet::new();
    for source in roots {
        out.roots += 1;
        if set.programs.contains_key(&source) {
            continue;
        }
        out.roots_outside += 1;
        match natives.get(&source) {
            None => out.roots_listed.push(source),
            Some(stage) if !set.contains(stage) => {
                outside.insert(*stage);
            }
            Some(_) => {}
        }
    }
    out.roots_unrecorded = out.roots_listed.len();
    out.roots_listed.sort_unstable();
    out.roots_listed.truncate(5);
    out.root_stages_outside = outside.len();
    out.root_stages_listed = outside.into_iter().collect();
    out.root_stages_listed.sort_unstable();
    out.root_stages_listed.truncate(5);
}

fn outside_stages_of(
    set: &ShippedStages,
    uses: &[Use],
    records: &HashMap<[u8; 32], (u8, Vec<u8>)>,
    natives: &HashMap<[u8; 32], [u8; 16]>,
) -> OutsideStages {
    let mut out = OutsideStages { uses: uses.len(), ..OutsideStages::default() };
    let (mut archive, mut title): (HashSet<[u8; 16]>, HashSet<[u8; 16]>) = (HashSet::new(), HashSet::new());
    let mut unknown: HashSet<[u8; 32]> = HashSet::new();
    for u in uses {
        let Some(o) = u.origin else {
            out.unresolved_uses += 1;
            out.no_origin_uses += 1;
            continue;
        };
        let (at, end) = match first_use::walk(o, records, |id| set.programs.get(id), |_, _| {}) {
            first_use::Walked::Found(p) => {
                if p.complete {
                    out.archive_uses += 1;
                    archive.extend(&p.stages);
                } else {
                    out.incomplete_archive_uses += 1;
                }
                continue;
            }
            first_use::Walked::Recorded(at, _, payload) => (at, Some(payload)),
            first_use::Walked::Lost(at) => (at, None),
        };
        if end.is_none()
            && !records.contains_key(&at)
            && let Some(stage) = natives.get(&at)
        {
            out.native_uses += 1;
            title.insert(*stage);
            continue;
        }
        let hashes = end.and_then(|payload| pipeline::recorded_source_hashes(payload).map(|(list, _)| (list, payload)));
        match hashes {
            Some((list, payload)) if !list.is_empty() => {
                out.title_code_uses += 1;
                out.unhashed_shader_uses += usize::from(pipeline::recorded_unhashed_shaders(payload) != 0);
                title.extend(&list);
            }
            _ => {
                out.unresolved_uses += 1;
                if end.is_none() && !records.contains_key(&at) {
                    out.unknown_origin_uses += 1;
                    unknown.insert(at);
                }
            }
        }
    }
    out.unknown_origins = unknown.len();
    out.unknown_listed = unknown.into_iter().collect();
    out.unknown_listed.sort_unstable();
    out.unknown_listed.truncate(5);
    let outside_of = |stages: &HashSet<[u8; 16]>| stages.iter().filter(|h| !set.contains(h)).copied().collect::<HashSet<_>>();
    let (archive_outside, title_outside) = (outside_of(&archive), outside_of(&title));
    let mut outside: Vec<[u8; 16]> = archive_outside.union(&title_outside).copied().collect();
    outside.sort_unstable();
    out.stages = archive.union(&title).count();
    out.archive_stages = archive.len();
    out.title_code_stages = title.len();
    out.outside_stages = outside.len();
    out.title_code_outside = title_outside.len();
    out.archive_outside = archive_outside.len();
    out.archive_stages_without_container = archive.iter().filter(|h| !set.has_container(h)).count();
    out.outside_listed = outside.into_iter().take(5).collect();
    out
}

pub fn first_use_census(game: &Path, journal: &Path) -> Result<FirstUseCensus, String> {
    let db = Shipped::open(game)?;
    let [graphics, compute] = source_sets(&db)?;
    let (uses, roots) = first_use::journals_in(journal);
    let origins = first_use::origin_records(journal);
    let mut census = FirstUseCensus {
        graphics_entries: db.graphics_count(),
        compute_entries: db.compute_count(),
        ..FirstUseCensus::default()
    };
    let mut depth: HashMap<u32, usize> = HashMap::new();
    for u in &uses {
        let kind = usize::from(u.kind.min(2));
        census.uses[kind] += 1;
        if u.kind == first_use::GRAPHICS {
            *depth.entry(u.targets.depth).or_default() += 1;
        }
        match u.origin {
            Some(o) if compute.contains(&o) && roots.contains_key(&o) => census.from_archive[kind] += 1,
            Some(o) if compute.contains(&o) => census.compute_without_root[kind] += 1,
            Some(o) if graphics.contains(&o) => census.from_archive[kind] += 1,
            Some(o) => match origins.get(&o) {
                Some(&(origin_kind, _)) => {
                    census.in_origins[usize::from(origin_kind.min(4))] += 1;
                    let walked = first_use::walk(o, &origins, |at| graphics.contains(at).then_some(()), |_, _| {});
                    census.derived_from_archive += usize::from(matches!(walked, first_use::Walked::Found(())));
                }
                None => census.unknown[kind] += 1,
            },
            None => census.unknown[kind] += 1,
        }
    }
    census.recorded_without_d16_s8 =
        census.uses[0] != 0 && !depth.contains_key(&(crate::vk::ffi::VK_FORMAT_D16_UNORM_S8_UINT));
    census.depth_formats = depth.into_iter().collect();
    census.depth_formats.sort_unstable();
    Ok(census)
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct OutsidePrograms {
    pub uses: usize,
    pub programs: usize,
    pub by_kind: [usize; 3],
    pub every_shader_in_archive: usize,
    pub some_shader_in_archive: usize,
    pub no_shader_in_archive: usize,
    pub unreadable: usize,
    pub control_containers: usize,
    pub control_in_archive: usize,
    pub every_shader_a_container: usize,
    pub with_embedded_shader: usize,
    pub embedded_containers: usize,
}

const BVH_FILE: &str = "XboxBvhBuilder.dll";

// BLAKE3 of each complete DXBC container and the dispatch mode seen in all ten NVIDIA traces.
// The HASH part alone can survive a change to the native program.
const BVH: &[(&str, bool)] = &[
    ("14394a322f6dd5c2e2714b27fac2118f3a122bf9252e1c38fff36ccdb7284178", false),
    ("162216b9cfd91aaffa47e390958fd299ecbc154b965632a08da6a29842399ebe", false),
    ("190fbf0ebe040169fd3f8c6149fea5b40cc7b4a505ce4773b6a784982691ab36", false),
    ("198f6dfd2b81bcea7015d1d7606047dc0f8f44f024d0450146b60d661db49b30", false),
    ("28918b7150a7aad583605d88eeb89181aada834a36e8864d7140fa9556afd9e0", true),
    ("35e51bb27a4632942a92569b250cf70eab7b01b7b234e59cd7a29ffdc6e06438", false),
    ("3b90165a77d95cdff2246325555a2f32d5c1fa18e0d227d9e9745a11bf25e4fb", false),
    ("3cea4534bbc15632f9c1be77271980d2f2325fe049ca449764a39e04e60ebc74", false),
    ("3df629ffc3d0a2a691eea5111e0fcdd9fea9a72d381a79d9608da39b57dc28a3", false),
    ("4b5aedc0e96b077079d47e1ac3aaba9acb9829b3fd6e538cac7c566eb389971d", false),
    ("4ddd6f9702fab2a72a3e45a6cff86e440ec525fb2c36d8d63c3740366c5488ae", true),
    ("5062bc7a48e842f8e10098683fffd04b8e51a09900e7fdf9ce957c58a88ab441", true),
    ("5279ae36796c31fcee2449432489eb2c245b81cb81dbf2ebc53a7808d5b6ed17", false),
    ("5552dac6a2b7a1fde2b70ca2477d749fbde1c4bc129e6a77aa81eda3c0a005a9", false),
    ("5c09eb42b7a3c362c359e417ba4a9f9cd47c7c0ff5d13762699368b1625f519c", false),
    ("5e19e7c728d956dfa6137c74085e59d067fa832c745549ec2077f98d67fe9d60", false),
    ("5e68767498c57eb6820bec6824e0c96519260bc2519f78cb2db0f121b979b283", false),
    ("6f6a359d1166bb27e44f59863da988210ffa24bfa0e537f39b176071fbd7f31d", false),
    ("7bb5b1b91d283a28a2e695661f7149a348a6331c75ba031f6a05f72e00edb858", false),
    ("894c91654720595fdfa99a00f22aa4c73c6acd5b33fc1f20366318474b4409c4", false),
    ("9205d2655bf8cc88dbac82dc3ae884680d9d489fc7ae8fcc6d3d7ddff6316bd9", false),
    ("a197f50cd84815413cb22f4812646b20846cb3a112238b9f9cc43e30448d675f", false),
    ("a63e2dfc25ba3155919dacb9d593a13a57989253cca92ad5aa204c5d91689831", false),
    ("bb55c842c391589f4f482e15ea6dfd8c68e13d22fd6c19914c528b95dd3c47f1", false),
    ("c42a31951201f9a08e5df50087bf3ac556a036e6bbbdebd08c897d58d533f4de", false),
    ("c85822de2e41cfaad86f1dbcb5d974f6ffb19ad8eba79e91382367150d6ee827", false),
    ("caa78b8ca62bc3d68d8de4d3fe00f4219786282c01abaac51621a12b38c61eca", true),
    ("cb9647e77864cb3a7bacf4c69eda2b42631bd32492358401aebaad046e1475e0", false),
    ("e63d22c4def9ba6a73c143ccdc4a8564c23970cede3563f86bf3675d348e60a5", false),
    ("e95858837a9aa22d7068f34d2a3ffa419c3a062f6f978fda8a5c63964733c5af", false),
    ("f28a33a89eaa2caabd5fc78df9bd645d830e5a24c40b48da455567ea47af8918", false),
    ("f6e47efa50226beb5574b5038367bffebcb40affe88b4c787e78fcb77b1a60c9", false),
    ("f6eb6498409ca97484810c07765626e95e706379caf4653d5988366f9f357a9b", false),
    ("f94e5d8bf4e1cf058c3ca859957e3c23113c178320408020208614eca9941291", false),
    ("ffd93c8a029ff016e8fdc8ef435bb2fc122c0200bbd65ac9c8c11cc35a203f2a", false),
];

fn read_bvh(game: &Path) -> Vec<u8> {
    std::fs::read(game.join(BVH_FILE)).unwrap_or_default()
}

fn bvh_index(container: &[u8]) -> Option<usize> {
    let hash = blake3::hash(container).to_hex();
    BVH.iter().position(|&(source, _)| source == hash.as_str())
}

fn bvh_programs(bytes: &[u8]) -> BTreeMap<usize, NativeProgram> {
    let mut programs = BTreeMap::new();
    super::shipped::visit_embedded(bytes, |_, container| {
        if let Some(k) = bvh_index(container)
            && let Ok(pso) = pipeline::plain_compute(container, false)
            && let Some(cs) = pso.compute_program()
        {
            programs.insert(k, cs);
        }
    });
    programs
}

pub const EMBEDDED: [&str; 3] =
    [BVH_FILE, "game_scarlett_master.exe", "amd_fidelityfx_upscaler_xbox.dll"];

pub fn outside_programs(game: &Path, journal: &Path) -> Result<OutsidePrograms, String> {
    let db = Shipped::open(game)?;
    let [graphics, compute] = source_sets(&db)?;
    let stages: HashSet<[u8; 16]> = stage_metas(&db).0.into_iter().filter_map(super::shipped::source_hash).collect();
    let (uses, _) = first_use::journals_in(journal);
    let records = first_use::origin_records(journal);
    let mut out = OutsidePrograms::default();
    let mut containers: HashSet<[u8; 16]> = HashSet::new();
    super::shipped::visit_named_containers(game, "", |_, container| {
        let Some(hash) = container.as_ref().ok().and_then(container_hash) else { return };
        out.control_containers += 1;
        containers.insert(hash);
        out.control_in_archive += usize::from(stages.contains(&hash));
    })?;
    let embedded = embedded_hashes(game);
    out.embedded_containers = embedded.len();
    let mut seen: HashSet<[u8; 32]> = HashSet::new();
    for u in &uses {
        let Some(o) = u.origin.filter(|o| !compute.contains(o)) else { continue };
        let first_use::Walked::Recorded(id, kind, payload) = first_use::walk(o, &records, |at| graphics.contains(at).then_some(()), |_, _| {}) else {
            continue;
        };
        out.uses += 1;
        if !seen.insert(id) {
            continue;
        }
        out.programs += 1;
        out.by_kind[match kind {
            first_use::STREAM => 0,
            first_use::PLAIN_GRAPHICS => 1,
            _ => 2,
        }] += 1;
        match pipeline::recorded_source_hashes(payload) {
            Some((list, _)) if !list.is_empty() => {
                if list.iter().all(|h| containers.contains(h)) {
                    out.every_shader_a_container += 1;
                }
                if list.iter().any(|h| embedded.contains(h) && !containers.contains(h)) {
                    out.with_embedded_shader += 1;
                }
                let inside = list.iter().filter(|h| stages.contains(*h)).count();
                if inside == list.len() {
                    out.every_shader_in_archive += 1;
                } else if inside > 0 {
                    out.some_shader_in_archive += 1;
                } else {
                    out.no_shader_in_archive += 1;
                }
            }
            _ => out.unreadable += 1,
        }
    }
    Ok(out)
}

pub use super::first_use::MergeCount;

pub fn first_use_merge(game: &Path, out: &Path, inputs: &[&Path]) -> Result<Vec<MergeCount>, String> {
    let [graphics, compute] = source_sets(&Shipped::open(game)?)?;
    first_use::merge_journals(inputs, &graphics, &compute, out)
}

fn prediction_sources(db: &Shipped) -> Result<(Sources, Sources, Vec<ShaderSize>), String> {
    let graphics = chunked(&(0..db.graphics_count()).collect::<Vec<_>>(), |&k| match db.graphics(k) {
        Ok(g) => (Ok(g.source()), graphics_size(&g)),
        Err(why) => (Err(why), ShaderSize::default()),
    })?;
    let (graphics, mut sizes): (Sources, Vec<_>) = graphics.into_iter().unzip();
    let compute = chunked(&(0..db.compute_count()).collect::<Vec<_>>(), |&k| match db.compute(k) {
        Ok(c) => (Ok(c.source()), compute_size(c.code, compute_wave64(c.packet))),
        Err(why) => (Err(why), ShaderSize::default()),
    })?;
    let compute = compute.into_iter().map(|(source, size)| {
        sizes.push(size);
        source
    }).collect();
    Ok((graphics, compute, sizes))
}

fn sources(db: &Shipped) -> Result<(Sources, Sources), String> {
    let graphics = chunked(&(0..db.graphics_count()).collect::<Vec<_>>(), |&k| db.graphics(k).map(|g| g.source()))?;
    let compute = chunked(&(0..db.compute_count()).collect::<Vec<_>>(), |&k| db.compute(k).map(|c| c.source()))?;
    Ok((graphics, compute))
}

#[allow(clippy::type_complexity)]
fn jobs_by_source(
    graphics: Sources,
    compute: Sources,
    roots: &HashMap<[u8; 32], Option<u32>>,
    wanted: Option<&HashSet<[u8; 32]>>,
) -> (HashMap<[u8; 32], Job>, Vec<(usize, [u8; 32])>) {
    let (mut by_source, mut unrooted) = (HashMap::new(), Vec::new());
    for (k, source) in compute.into_iter().enumerate() {
        match source {
            Ok(s) if wanted.is_some_and(|ids| !ids.contains(&s)) => continue,
            Ok(s) if roots.contains_key(&s) => {
                by_source.entry(s).or_insert(Job::Compute(k, false));
            }
            Ok(s) => unrooted.push((k, s)),
            Err(_) => {}
        }
    }
    for (k, s) in graphics.into_iter().enumerate().filter_map(|(k, s)| Some((k, s.ok()?))) {
        if wanted.is_none_or(|ids| ids.contains(&s)) {
            by_source.entry(s).or_insert(Job::Graphics(k));
        }
    }
    (by_source, unrooted)
}

fn replay(programs: &Programs, id: [u8; 32]) -> Result<PipelineState, String> {
    let mut patches = Vec::new();
    let base = match programs.walk(id, |_, payload| patches.push(&payload[32..])) {
        first_use::Walked::Found(Job::Graphics(k)) => {
            let g = programs.db.graphics(k)?;
            if g.other_stages {
                return Err(format!("graphics pipeline {k} of shaders.rpf has stages not translated"));
            }
            pipeline::native_graphics_state(&g).ok_or_else(|| format!("graphics pipeline {k} of shaders.rpf is refused"))?
        }
        first_use::Walked::Recorded(_, kind, payload) => pipeline::replay_recorded(kind, payload)?,
        _ => return Err("neither in shaders.rpf nor in origins.bin, or a derived pipeline chain that does not end".into()),
    };
    patches.iter().rev().try_fold(base, |pso, patches| pipeline::replay_derived(&pso, patches))
}

/// Graphics entry `k` as a stream description naming the archive's shader files for its stages
/// makes it: its state, those files' code, and for a vertex file that calls its fetch out of line
/// the input layout the archive's pipelines with it were compiled against (none otherwise).
fn from_files(programs: &Programs, k: usize, drawn: u8) -> Result<(PipelineState, Targets), Skip> {
    let g = programs.db.graphics(k).ok().ok_or(Skip::Refused)?;
    if g.other_stages {
        return Err(Skip::OtherStages);
    }
    let containers = super::shipped::entry_containers(&g, &programs.files).ok_or(Skip::Refused)?;
    applies(containers[1], drawn)?;
    let entry = pipeline::native_graphics_state(&g).ok_or(Skip::Refused)?;
    let vertex = if g.primitive.is_some() { None } else { g.vertex };
    let layout = vertex.and_then(|(_, meta)| super::shipped::source_hash(meta)).and_then(|h| programs.layouts.get(&h));
    let pso = pipeline::from_containers(&entry, containers, layout.map_or(&[], Vec::as_slice))
        .ok().ok_or(Skip::Refused)?;
    drawn_as(pso, drawn)
}

/// Whether drawing a pipeline with `pixel` as `drawn` ([`DrawnAs`]) can make a pixel stage object
/// other than drawing it plainly: only with a pixel stage, a quad mask only on a host where it
/// changes the stage ([`pipeline::masked_differs`]), and dual-source blending only for a pixel
/// shader that writes exactly targets 0 and 1, both floats, the outputs D3D12 blends dual-source.
fn applies(pixel: Option<&[u8]>, drawn: u8) -> Result<(), Skip> {
    if drawn == 0 {
        return Ok(());
    }
    let outputs = pixel.and_then(pipeline::declared_outputs).ok_or(Skip::Refused)?;
    if drawn & DrawnAs::MASKED != 0 && !pipeline::masked_differs() {
        return Err(Skip::Refused);
    }
    if drawn & DrawnAs::DUAL_SOURCE != 0 && !dual_source_outputs(&outputs) {
        return Err(Skip::Refused);
    }
    Ok(())
}

/// A pixel shader's declared target formats ([`pipeline::declared_outputs`]) are those of one
/// D3D12 can blend dual-source: targets 0 and 1, both floats, and no other.
fn dual_source_outputs(outputs: &[u32; 8]) -> bool {
    outputs[0] == 28 && outputs[1] == 28 && outputs[2..].iter().all(|&f| f == 0)
}

/// `pso` as drawn with the [`DrawnAs`] bits `drawn`, and the targets it is built for.
fn drawn_as(pso: PipelineState, drawn: u8) -> Result<(PipelineState, Targets), Skip> {
    let pso = if drawn & DrawnAs::DUAL_SOURCE != 0 { pipeline::dual_sourced(&pso).ok_or(Skip::Refused)? } else { pso };
    let mut targets = pipeline::declared(&pso).ok_or(Skip::UnknownTargets)?;
    targets.masked = drawn & DrawnAs::MASKED != 0;
    Ok((pso, targets))
}

/// Pair `i` as a stream description naming its files makes it, with no entry's state: its
/// stage objects for colour targets of the classes the pixel file declares, and for a vertex file
/// that calls its fetch out of line the layout the archive's pipelines with it were compiled
/// against (as [`from_files`] gives it).
fn from_pair(programs: &Programs, i: usize, drawn: u8) -> Result<(PipelineState, Targets), Skip> {
    let [Some(vertex), pixel] = programs.pair_files(i) else { return Err(Skip::Refused) };
    if programs.pairs[i].1.is_some() && pixel.is_none() {
        return Err(Skip::Refused);
    }
    applies(pixel, drawn)?;
    let mut containers: [Option<&[u8]>; 6] = [None; 6];
    containers[pipeline::file_slot(vertex).filter(|s| *s != 1).ok_or(Skip::Refused)?] = Some(vertex);
    containers[1] = pixel;
    let outputs = pixel.map_or(Some([0; 8]), pipeline::declared_outputs).ok_or(Skip::Refused)?;
    let targets = pair_targets(outputs);
    let pso = pipeline::from_files_alone(containers, targets, programs.pair_layout(i)).ok().ok_or(Skip::Refused)?;
    drawn_as(pso, drawn)
}

fn pair_targets(mut outputs: [u32; 8]) -> [u32; 8] {
    const FLOAT: u32 = 10;
    const UNORM: u32 = 28;
    let host = super::backend::shader_target();
    if !host.nvk_ir || !host.lane_ir {
        return outputs;
    }
    if matches!(outputs, [UNORM, UNORM, UNORM, UNORM, UNORM, 0 | UNORM, 0, 0]) {
        outputs[4] = FLOAT;
        return outputs;
    }
    outputs.map(|format| if format == UNORM { FLOAT } else { format })
}

fn material_targets(pso: &PipelineState, targets: Targets, masked: bool) -> Option<Targets> {
    (targets.count == 6 && targets.samples == 1 && !targets.mesh_statistics && pso.material_stages()
        && (!masked || pipeline::masked_differs()))
        .then_some(Targets { mesh_rows: true, masked, ..targets })
}

fn prepare(programs: &Programs, job: Job) -> Result<Ready, Skip> {
    match job {
        Job::Material(source, masked) => {
            let (pso, targets) = source.made(programs, 0)?;
            let targets = material_targets(&pso, targets, masked).ok_or(Skip::Refused)?;
            Ok(Ready::Variant(Box::new(pso), targets))
        }
        Job::Files(k, drawn) => Material::Files(k).made(programs, drawn).map(|(pso, targets)| Ready::Variant(Box::new(pso), targets)),
        Job::Pair(i, drawn) => Material::Pair(i).made(programs, drawn).map(|(pso, targets)| Ready::Variant(Box::new(pso), targets)),
        Job::Graphics(k) => {
            let g = programs.db.graphics(k).ok().ok_or(Skip::Refused)?;
            if g.other_stages {
                return Err(Skip::OtherStages);
            }
            match pipeline::shipped_graphics(&g) {
                ShippedGraphics::Refused => Err(Skip::Refused),
                ShippedGraphics::UnknownTargets => Err(Skip::UnknownTargets),
                ShippedGraphics::Ready(s) => Ok(Ready::Shipped(s)),
            }
        }
        Job::Compute(k, counted) => shipped_compute(programs, k)
            .map(|cs| Ready::Compute(Box::new(cs), counted))
            .ok_or(Skip::Refused),
        Job::Merged(k, counted) => {
            let group = programs.merged.get(&(k, counted)).ok_or(Skip::Refused)?;
            let members: Option<Vec<_>> = group.iter().map(|&m| shipped_compute(programs, m)).collect();
            Ok(Ready::Merged(members.ok_or(Skip::Refused)?, counted))
        }
        Job::ComputeGuess(k, g) => {
            let e = programs.db.compute(k).ok().ok_or(Skip::Refused)?;
            let flags = GUESSED_ROOTS.get(usize::from(g)).copied();
            prepare_compute(&e, flags)
                .map(|cs| Ready::Compute(Box::new(cs), false))
                .ok().ok_or(Skip::WrongGuess)
        }
        Job::Bvh(k) => Ok(Ready::Compute(Box::new(programs.bvh[&k].clone()), BVH[k].1)),
        Job::Use(i) | Job::Shadow(i) | Job::Table(i) => {
            let u = &programs.uses[i];
            let pso = u.origin.and_then(|id| replay(programs, id).ok()).ok_or(Skip::Unreplayable)?;
            match u.kind {
                first_use::GRAPHICS => {
                    let targets = Targets { mesh_rows: matches!(job, Job::Shadow(_)), mesh_table: matches!(job, Job::Table(_)), ..u.targets };
                    if targets.mesh_table && !pipeline::depth::takes_table(&pso, &targets) {
                        return Err(Skip::Refused);
                    }
                    Ok(Ready::Variant(Box::new(pso), targets))
                }
                kind => pso
                    .compute_program()
                    .map(|cs| Ready::Compute(Box::new(cs), kind == first_use::COUNTED))
                    .ok_or(Skip::Unreplayable),
            }
        }
    }
}

fn prepare_compute(e: &super::shipped::Compute<'_>, flags: Option<u32>) -> Result<NativeProgram, pengvin_shader::ShaderError> {
    let mut cs = pengvin_shader::fspx_compute_slices(e.packet, e.hash, e.code, e.meta, flags)?;
    super::pro_shadows::apply(&mut cs);
    super::sun_rays::apply(&mut cs);
    Ok(cs)
}

fn shipped_compute(programs: &Programs, k: usize) -> Option<NativeProgram> {
    let e = programs.db.compute(k).ok()?;
    let flags = programs.roots.get(&e.source()).copied().flatten();
    prepare_compute(&e, flags).ok()
}

impl Programs {
    fn covers(&self, job: Job) -> usize {
        match job {
            Job::Merged(k, counted) => self.merged.get(&(k, counted)).map_or(1, Vec::len),
            _ => 1,
        }
    }
}

/// Groups the wave32 compute jobs whose programs share their options and differ in few enough
/// instructions to merge: per group's first job, the group.
fn near_identical_groups(programs: &Programs, jobs: &[Job]) -> HashMap<(usize, bool), Vec<usize>> {
    use pengvin_shader::merge;
    // Only NVIDIA's compiler builds a merged program faster than its members one by one. On RADV
    // the merged programs cost more than they save: a cold precompile on an RX 7900 XT took
    // about 18% longer with them.
    let host = super::backend::shader_target();
    if !host.nvidia_shapes || host.lane_ir || crate::vk::warps::asked() {
        return HashMap::new();
    }
    struct Group {
        leader: merge::Candidate,
        members: Vec<(usize, NativeProgram)>,
    }
    let mut buckets: HashMap<_, Vec<_>> = HashMap::new();
    for job in jobs.iter() {
        let &Job::Compute(k, counted) = job else { continue };
        let Some(cs) = shipped_compute(programs, k).filter(|cs| !cs.wave64) else { continue };
        buckets.entry((pipeline::compute_options_key(&cs, counted), counted)).or_default().push((k, cs));
    }
    // Only the order within a bucket affects which leader takes a job.
    let mut buckets: Vec<_> = buckets.into_iter().filter(|(_, jobs)| jobs.len() > 1).collect();
    buckets.sort_by_cached_key(|(_, jobs)| jobs.iter().map(|(_, cs)| cs.code.len()).sum::<usize>());
    let parallel = buckets.len() > 1 && compiler::workers() > 1;
    let queue = Mutex::new(buckets);
    let work = || {
        let mut groups = HashMap::new();
        loop {
            let Some(((_, counted), jobs)) = queue.lock().unwrap().pop() else { break };
            let mut bucket: Vec<Group> = Vec::new();
            for (k, cs) in jobs {
                let Some(candidate) = merge::Candidate::new(cs.patched_code()) else { continue };
                let joins = bucket.iter_mut().find(|g| {
                    g.members.len() < merge::MAX_PROGRAMS
                        && g.leader.near_identical(&candidate)
                        && pipeline::merges(&g.members.iter().map(|(_, cs)| cs).chain([&cs]).collect::<Vec<_>>(), counted)
                });
                match joins {
                    Some(g) => g.members.push((k, cs)),
                    None => bucket.push(Group { leader: candidate, members: vec![(k, cs)] }),
                }
            }
            for g in bucket.into_iter().filter(|g| g.members.len() > 1) {
                groups.insert((g.members[0].0, counted), g.members.into_iter().map(|(k, _)| k).collect::<Vec<_>>());
            }
        }
        groups
    };
    // Limit memory for simultaneous merge checks to two workers, including the caller.
    if parallel {
        std::thread::scope(|scope| {
            let other = scope.spawn(work);
            let mut groups = work();
            groups.extend(other.join().unwrap());
            groups
        })
    } else {
        work()
    }
}

fn reuse_groups(vk: &super::backend::VkBackend, programs: &Programs, jobs: &[Job], planned: usize) -> ComputeGroups {
    let mut groups = ComputeGroups::new();
    let mut candidates = HashMap::<_, Vec<(Job, StageInput, u32)>>::new();
    let mut uncovered = HashSet::new();
    for (i, &job) in jobs.iter().enumerate() {
        let Job::Compute(k, counted) = job else { continue };
        let Some(cs) = shipped_compute(programs, k) else {
            continue;
        };
        let input = pipeline::compute_stage_input(vk, &cs, counted);
        let key = input.key();
        let standalone = vk.object_is_stored(&key);
        if !standalone {
            uncovered.insert(job);
        }
        if let Some((merged, slot)) = vk.stored_merged(&key) {
            if i >= planned && !candidates.contains_key(&merged) {
                continue;
            }
            candidates.entry(merged).or_default().push((job, input, slot));
        }
    }
    for (merged, entries) in candidates {
        let members: Vec<Job> = entries.iter().map(|e| e.0).collect();
        let candidates = restore_groups(
            &members,
            members.len(),
            |k, counted| entries.iter().find(|e| e.0 == Job::Compute(k, counted)).map(|e| e.1),
            |key| entries.iter().find(|e| e.1.key() == *key).map(|e| (merged, e.2)),
            |key| vk.object_is_stored(key),
            |members, counted| {
                let shaders = members
                    .iter()
                    .map(|&k| shipped_compute(programs, k).filter(|cs| !cs.wave64))
                    .collect::<Option<Vec<_>>>()?;
                let refs = shaders.iter().collect::<Vec<_>>();
                let mut hash = None;
                pipeline::merged_compute_translation(&refs, counted, &mut |_, h, _| hash = Some(h));
                hash
            },
        );
        if let Some(valid) = candidates {
            for job in &members {
                uncovered.remove(job);
            }
            groups.extend(valid);
        }
    }
    let remaining: Vec<Job> = jobs.iter().copied().filter(|job| uncovered.contains(job)).collect();
    let wanted: HashSet<Job> = jobs[..planned].iter().copied().collect();
    let mut new = near_identical_groups(programs, &remaining);
    new.retain(|&(leader, counted), _| wanted.contains(&Job::Compute(leader, counted)));
    groups.extend(new);
    groups
}

/// Redirects name variant slots, while the first job in the current plan sets priority.
/// Reject the whole reconstruction if any planned build lacks a matching object.
fn restore_groups(
    jobs: &[Job],
    planned: usize,
    input: impl Fn(usize, bool) -> Option<StageInput>,
    redirect: impl Fn(&[u8; 32]) -> Option<([u8; 32], u32)>,
    stored: impl Fn(&[u8; 32]) -> bool,
    translation: impl Fn(&[usize], bool) -> Option<[u8; 32]>,
) -> Option<ComputeGroups> {
    let mut records: HashMap<_, Vec<_>> = HashMap::new();
    for (index, &job) in jobs.iter().enumerate() {
        let Job::Compute(k, counted) = job else { continue };
        let stage = match input(k, counted) {
            Some(stage) => stage,
            None if index >= planned => continue,
            None => return None,
        };
        let key = stage.key();
        let Some((destination, slot)) = redirect(&key) else {
            if index < planned && !stored(&key) {
                return None;
            }
            continue;
        };
        // A prior prefix build can leave orphaned redirects outside this plan.
        if index >= planned && !records.contains_key(&destination) {
            continue;
        }
        let group = records.entry(destination).or_default();
        if group.is_empty() {
            let merged = StageInput { translation: destination, ..stage };
            if !stored(&merged.key()) {
                return None;
            }
        }
        group.push((slot, k, counted));
    }
    let mut groups = ComputeGroups::new();
    for (destination, mut group) in records {
        let (_, leader, counted) = group[0];
        group.sort_unstable_by_key(|m| m.0);
        if group.len() < 2
            || group.iter().enumerate().any(|(i, &(slot, _, mode))| slot as usize != i || mode != counted)
        {
            return None;
        }
        let members: Vec<_> = group.into_iter().map(|(_, k, _)| k).collect();
        // A missing last variant leaves consecutive slots but changes the translation.
        if translation(&members, counted)? != destination {
            return None;
        }
        groups.insert((leader, counted), members);
    }
    Some(groups)
}

/// Keep each group's first job. Members beyond the plan contribute to the merged
/// object but must not re-enter as standalone builds if the group fails.
fn merge_jobs(
    jobs: &mut Vec<Job>,
    groups: &ComputeGroups,
    first_use_count: usize,
    planned: usize,
) -> (usize, HashMap<Job, Job>) {
    let mut in_group = merged_members(groups);
    for job in jobs.drain(planned..) {
        in_group.remove(&job);
    }
    if groups.is_empty() {
        return (first_use_count, in_group);
    }
    let mut index = 0;
    let mut priority = first_use_count;
    jobs.retain_mut(|job| {
        index += 1;
        let Job::Compute(k, counted) = *job else { return true };
        let Some(&group) = in_group.get(job) else { return true };
        if group != Job::Merged(k, counted) {
            if index <= first_use_count {
                priority -= 1;
            }
            return false;
        }
        *job = group;
        true
    });
    (priority, in_group)
}

/// Each program of a merged group, its group's build job.
fn merged_members(merged: &HashMap<(usize, bool), Vec<usize>>) -> HashMap<Job, Job> {
    merged
        .iter()
        .flat_map(|(&(first, counted), g)| g.iter().map(move |&k| (Job::Compute(k, counted), Job::Merged(first, counted))))
        .collect()
}

impl Builds {
    fn covered_build(&self, job: Job) -> Option<[u8; 32]> {
        self.made.get(&job.encode()).copied().filter(|key| self.built.get(key) == Some(&true))
    }

    fn standalone_jobs(&self) -> Vec<Job> {
        let mut jobs: Vec<_> = self.in_group.iter()
            .filter_map(|(&member, &group)| self.covered_build(group).is_none().then_some(member))
            .chain(self.late.iter().copied())
            .filter(|member| !self.apart.contains(member))
            .collect();
        jobs.sort_unstable_by_key(|job| job.encode());
        jobs.dedup();
        jobs
    }

    fn journal_key(&self, own_key: impl Fn(usize, bool) -> Option<[u8; 32]>, job: Job) -> Option<([u8; 32], [u8; 32])> {
        match (self.in_group.get(&job), job) {
            (Some(&group), Job::Compute(k, counted)) => {
                let key = own_key(k, counted)?;
                Some((key, self.covered_build(group).unwrap_or(key)))
            }
            _ => self.made.get(&job.encode()).map(|&key| (key, key)),
        }
    }
}

fn exact_spirv_shape(programs: &Programs, job: Job) -> Option<pengvin_shader::SpirvShape> {
    let ready = prepare(programs, job).ok()?;
    let mut total = pengvin_shader::SpirvShape::default();
    let catalog = super::backend::initialized().and_then(|vk| vk.object_store.catalog.as_ref());
    ready.translations(&mut |_, key, translate: &dyn Fn() -> (Duration, Vec<u32>)| {
        let shape = catalog.and_then(|c| c.translation_shape(&key))
            .unwrap_or_else(|| pengvin_shader::spirv_shape(&translate().1));
        total.add(&shape);
    });
    (total.words > 0).then_some(total)
}

impl Shared {
    fn builds(&self) -> pengvin_probe::MutexGuard<'_, Builds> {
        self.builds.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn spare(&self, job: Job) -> bool {
        matches!(job, Job::Merged(k, counted) if !self.builds().in_group.contains_key(&Job::Compute(k, counted)))
    }

    fn admit(&self, job: Job, key: [u8; 32]) -> Admission {
        let blocked = self.guard.blocked(&key);
        let mut builds = self.builds();
        builds.made.insert(job.encode(), key);
        if let Some(reason) = blocked {
            return reason;
        }
        if builds.deferred.is_some() && builds.built.contains_key(&key) {
            return Admission::Duplicate;
        }
        builds.built.insert(key, false);
        if let Some(deferred) = &mut builds.deferred && self.guard.queued.contains(&key) {
            deferred.push(job);
            return Admission::Deferred;
        }
        Admission::Build(key)
    }

    fn build_apart(&self, leader: usize, counted: bool, left_out: &LeftOut) {
        let (WorkQueue::Bucketed(queue), Some(group)) = (&self.queue, self.programs.merged.get(&(leader, counted))) else { return };
        let Some(buckets) = super::backend::compile_policy().precompile_buckets else { return };
        let members: Vec<usize> = match left_out {
            LeftOut::Every | LeftOut::Later => group.clone(),
            LeftOut::Nobody | LeftOut::Dead => return,
        };
        let mut builds = self.builds();
        let mut jobs: Vec<Job> = members.into_iter().map(|k| Job::Compute(k, counted)).collect();
        jobs.retain(|job| builds.in_group.contains_key(job));
        if matches!(left_out, LeftOut::Later) {
            builds.apart.extend(jobs);
            return;
        }
        if builds.deferred.is_none() {
            builds.late.extend(jobs);
            return;
        }
        jobs.retain(|job| builds.apart.insert(*job));
        drop(builds);
        if jobs.is_empty() {
            return;
        }
        let ctx = ScheduleCtx { p: &self.programs, buckets };
        let items: Vec<_> = jobs
            .into_iter()
            .map(|job| {
                let JobComplexity { weight, estimated_spirv_words: words } = classify_job(&self.programs, job);
                self.counts.work_total.fetch_add(job_work(&self.programs.uses, job, words), Ordering::Relaxed);
                let kind = match weight {
                    JobWeight::Heavy => Kind::Heavy(compiler::global_heavy_semaphore().charge(words)),
                    JobWeight::Normal => Kind::Light,
                };
                (0, (job, words), job_schedule_info(&ctx, job), kind)
            })
            .collect();
        self.total.fetch_add(items.len(), Ordering::Relaxed);
        queue.add(items);
    }

    fn set_width(&self, limit: usize) {
        let mut width = self.width.lock().unwrap_or_else(|e| e.into_inner());
        if limit > *width {
            self.resized.notify_all();
        }
        *width = limit;
    }

    fn adjust_width(&self) {
        let current = *self.width.lock().unwrap_or_else(|e| e.into_inner());
        let next = match super::objects::warm::available() {
            n if n < 2 * WORKER_BYTES => 1,
            n if n < 4 * WORKER_BYTES => current.div_ceil(2),
            n if n < 6 * WORKER_BYTES => current,
            _ => (current + 1).min(self.workers),
        };
        if next != current {
            self.set_width(next);
        }
    }

    fn progress(&self) -> Progress {
        let c = &self.counts;
        Progress {
            skipped: [
                &c.refused,
                &c.wrong_guesses,
                &c.unknown_targets,
                &c.other_stages,
                &c.unreplayable,
            ]
            .iter()
            .map(|n| n.load(Ordering::Relaxed))
            .sum(),
            recovered: c.recovered.load(Ordering::Relaxed),
            done: c.done.load(Ordering::Relaxed),
            total: self.total.load(Ordering::Relaxed),
            cached: c.cached.load(Ordering::Relaxed),
            compiled: c.compiled.load(Ordering::Relaxed),
            failed: c.failed.load(Ordering::Relaxed) + c.poisoned.load(Ordering::Relaxed),
            elapsed: self.started.elapsed(),
            work_done: c.work_done.load(Ordering::Relaxed),
            work_total: c.work_total.load(Ordering::Relaxed),
        }
    }
}

fn run_worker(shared: &Shared, index: usize) {
    let before_job = || {
        let mut width = shared.width.lock().unwrap_or_else(|e| e.into_inner());
        while index >= *width {
            width = shared.resized.wait(width).unwrap_or_else(|e| e.into_inner());
        }
        drop(width);
        compiler::wait_for_room();
    };
    match &shared.queue {
        WorkQueue::Standard(queue) => {
            let sem = compiler::global_heavy_semaphore();
            loop {
                before_job();
                let Some(((job, estimated_words), is_heavy)) = queue.pop_lazy(sem) else { break };
                build_or_fail(shared, job, estimated_words, is_heavy);
            }
        }
        WorkQueue::Bucketed(sched) => {
            let heavy_sem = compiler::global_heavy_semaphore();
            loop {
                before_job();
                let Some(d) = sched.pop(heavy_sem) else { break };
                let (job, estimated_words) = d.item.job;
                let build = JobBuild {
                    guard: BuildGuard::new(shared, job, estimated_words),
                    estimated_words,
                };
                run_item(sched, heavy_sem, d, build);
                let _ = shared.tick.try_send(());
            }
        }
    }
}

/// A precompile job, or a test's stand-in.
trait ItemBuild {
    type Prepared;
    /// A panic from here on counts it as failed and done.
    fn prepare(&mut self) -> Self::Prepared;
    /// The SPIR-V words of the largest stage building it compiles, none where it compiles none;
    /// 0 for any stage when not `sized`.
    fn compiled_words(&mut self, prepared: &Self::Prepared, sized: bool) -> Option<usize>;
    /// Whether its stages are warm now.
    fn build(self, prepared: Self::Prepared, heavy: bool) -> bool;
    /// Neither built nor counted: it is taken again.
    fn given_back(self);
}

struct JobBuild<'a> {
    guard: BuildGuard<'a>,
    estimated_words: usize,
}

impl ItemBuild for JobBuild<'_> {
    type Prepared = Result<Ready, Skip>;

    fn prepare(&mut self) -> Self::Prepared {
        prepare(&self.guard.shared.programs, self.guard.job)
    }

    fn compiled_words(&mut self, prepared: &Self::Prepared, sized: bool) -> Option<usize> {
        compiled_words(prepared, sized.then_some(&self.guard.shared.sizes))
    }

    fn build(self, prepared: Self::Prepared, heavy: bool) -> bool {
        compiler::with_heavy_job(heavy, || {
            build_prepared(self.guard, prepared, self.estimated_words)
        })
    }

    fn given_back(mut self) {
        self.guard.finished = true;
    }
}

/// Finishes once, a panic included, unless given back.
struct FinishGuard<'a, T: Copy> {
    sched: &'a Scheduler<T>,
    d: Dispatched<T>,
    warmed: bool,
    given_back: bool,
}

impl<T: Copy> Drop for FinishGuard<'_, T> {
    fn drop(&mut self) {
        if !self.given_back {
            self.sched.finish(&self.d, self.warmed);
        }
    }
}

fn run_item<T: Copy>(
    sched: &Scheduler<T>,
    heavy_sem: &HeavySemaphore,
    d: Dispatched<T>,
    job: impl ItemBuild,
) {
    let mut finish = FinishGuard {
        sched,
        d,
        warmed: false,
        given_back: false,
    };
    let held = &mut finish;
    let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let mut job = job;
        let prepared = job.prepare();
        let heavy = match held.d.item.kind {
            Kind::Light => false,
            Kind::Heavy(_) => true,
            Kind::Unprobed => {
                // A fixed count charges nothing: only whether a stage is missing matters.
                let words = job.compiled_words(&prepared, heavy_sem.charges());
                let charge = words.map(|words| heavy_sem.charge(words));
                if !sched.settle(&mut held.d, charge, heavy_sem) {
                    job.given_back();
                    held.given_back = true;
                    return None;
                }
                charge.is_some()
            }
        };
        Some(job.build(prepared, heavy))
    }));
    if let Ok(Some(warmed)) = built {
        finish.warmed = warmed;
    }
}

fn build_or_fail(shared: &Shared, job: Job, estimated_words: usize, heavy: bool) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut build = JobBuild {
            guard: BuildGuard::new(shared, job, estimated_words),
            estimated_words,
        };
        let prepared = build.prepare();
        build.build(prepared, heavy)
    }));
    let _ = shared.tick.try_send(());
}

struct BuildGuard<'a> {
    shared: &'a Shared,
    job: Job,
    /// Its [`job_work`], counted with it.
    work: u64,
    started_key: Option<[u8; 32]>,
    finished: bool,
}

impl Counts {
    fn refused_by(&self, whose: Option<u8>, spare: bool) {
        match whose {
            Some(REFUSED_BY_TRANSLATION) => self.failed_translation.fetch_add(1, Ordering::Relaxed),
            Some(REFUSED_BY_DRIVER) => self.failed_driver.fetch_add(1, Ordering::Relaxed),
            _ => 0,
        };
        if spare && whose != Some(REFUSED_BY_TRANSLATION) {
            self.failed_spare.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn wants_retry(&self) -> bool {
        let [failed, translation, spare] =
            [&self.failed, &self.failed_translation, &self.failed_spare].map(|n| n.load(Ordering::Relaxed));
        failed > translation + spare
    }

    /// One more job done, built or not, and its [`job_work`] with it.
    fn finish(&self, work: u64) {
        self.work_done.fetch_add(work, Ordering::Relaxed);
        self.done.fetch_add(1, Ordering::Relaxed);
    }
}

impl Drop for BuildGuard<'_> {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        tracing::error!(
            job = %self.shared.programs.describe(self.job),
            "the precompile's build of a pipeline panicked: counted as failed"
        );
        if let Some(key) = self.started_key {
            self.shared.guard.state.record(job_record(END, &key, self.job));
        }
        self.shared.counts.failed.fetch_add(1, Ordering::Relaxed);
        self.shared.counts.refused_by(None, self.shared.spare(self.job));
        self.shared.counts.finish(self.work);
    }
}

impl<'a> BuildGuard<'a> {
    /// Taken before the job is prepared: a panic from then on counts it as failed.
    fn new(shared: &'a Shared, job: Job, estimated_words: usize) -> Self {
        Self {
            shared,
            job,
            work: job_work(&shared.programs.uses, job, estimated_words),
            started_key: None,
            finished: false,
        }
    }
}

fn build_prepared(
    mut guard: BuildGuard<'_>,
    prepared: Result<Ready, Skip>,
    estimated_words: usize,
) -> bool {
    let (shared, job) = (guard.shared, guard.job);
    let c = &shared.counts;
    let mut warmed = false;
    let mut left_out = LeftOut::Every;
    let tally = match prepared {
        Err(Skip::Refused) => &c.refused,
        Err(Skip::WrongGuess) => &c.wrong_guesses,
        Err(Skip::UnknownTargets) => &c.unknown_targets,
        Err(Skip::OtherStages) => &c.other_stages,
        Err(Skip::Unreplayable) => &c.unreplayable,
        Ok(ready) => match ready.key().map(|key| shared.admit(job, key)) {
            None => &c.refused,
            Some(Admission::Poisoned) => {
                left_out = LeftOut::Dead;
                &c.poisoned
            }
            Some(Admission::Refused(whose)) => {
                c.refused_by(Some(whose), shared.spare(job));
                &c.failed
            }
            Some(Admission::Duplicate) => {
                warmed = true;
                left_out = LeftOut::Nobody;
                &c.same
            }
            Some(Admission::Deferred) => {
                guard.finished = true;
                return false;
            }
            Some(Admission::Build(key)) => {
                let carried = shared.guard.completed.contains(&key);
                guard.started_key = Some(key);
                shared.guard.state.record(job_record(START, &key, job));
                let start_unix_ms = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(0, |d| d.as_millis());
                let started = Instant::now();
                let vk = super::backend::initialized().unwrap();
                let catalog = vk.object_store.catalog.as_ref().filter(|_| vk.keeps_objects());
                let skip =
                    !matches!(ready, Ready::Merged(..)) && catalog.is_some_and(|c| c.covered(&key))
                        || ready.covered_by_group(vk);
                let (((built, refusal), objects, recovered), inside) = super::backend::time_job(|| {
                    super::object_store::catalog::recording(|| {
                        if skip {
                            return (Built::Cached, None);
                        }
                        ready.build()
                    })
                });
                let took = started.elapsed();
                let refusal = refusal.map(pipeline::Refusal::settled);
                if refusal.as_ref().is_some_and(|refusal| refusal.why.passes()) {
                    left_out = LeftOut::Later;
                }
                if recovered && built == Built::Cached {
                    c.recovered.fetch_add(1, Ordering::Relaxed);
                }
                if !skip && let Some(catalog) = catalog {
                    let status = Outcome::of(built, refusal.as_ref());
                    catalog.job(&key, &objects, took.as_micros() as u64, status);
                }
                if built == Built::Failed {
                    let whose = match refusal.as_ref().map(|r| &r.why) {
                        Some(pipeline::Why::Translation(_)) => Some(REFUSED_BY_TRANSLATION),
                        Some(pipeline::Why::Driver(_)) => Some(REFUSED_BY_DRIVER),
                        Some(pipeline::Why::NotStored(_)) => {
                            c.store_failed.store(true, Ordering::Relaxed);
                            None
                        }
                        _ => None,
                    };
                    c.refused_by(whose, shared.spare(job));
                    let line = failed_line(&shared.programs.describe(job), &key, refusal.as_ref());
                    if let Some(whose) = whose {
                        let refused = Refused { key, whose, line: line.clone() };
                        shared.guard.state.record(refused_record(&refused));
                        shared.builds().refused.push(refused);
                    }
                    shared.failures.lock().unwrap_or_else(|e| e.into_inner()).push(line);
                }
                warmed = matches!(built, Built::Cached | Built::Compiled);
                let end_op = end_record_op(warmed, shared.checkpoint_completed);
                shared.guard.state.record(job_record(end_op, &key, job));
                shared.guard.jobs.record(job_line(
                    start_unix_ms,
                    took,
                    inside,
                    match built {
                        Built::Cached => "cached",
                        Built::Compiled => "compiled",
                        Built::Failed => "failed",
                    },
                    ready.kind().as_str(),
                    &key,
                    &shared.programs.describe(job),
                ));
                guard.started_key = None;
                c.live_builds.fetch_add(1, Ordering::Relaxed);
                if matches!(built, Built::Compiled) {
                    let kind = ready.kind();
                    shared
                        .slowest
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .record(SlowBuild {
                            duration: took,
                            kind,
                            key,
                            spirv_words: estimated_words,
                            shape: None,
                            job,
                        });
                }
                if warmed {
                    shared.builds().built.insert(key, true);
                    left_out = LeftOut::Nobody;
                }
                account(c, carried, &built)
            }
        },
    };
    tally.fetch_add(1, Ordering::Relaxed);
    if let Job::Merged(k, counted) = job {
        shared.build_apart(k, counted, &left_out);
    }
    c.finish(guard.work);
    guard.finished = true;
    warmed
}

enum LeftOut {
    Later,
    Every,
    Nobody,
    Dead,
}

fn account<'c>(c: &'c Counts, carried: bool, built: &Built) -> &'c AtomicUsize {
    if carried {
        c.carried.fetch_add(1, Ordering::Relaxed);
        match built {
            Built::Cached => {
                c.carried_cached.fetch_add(1, Ordering::Relaxed);
            }
            Built::Compiled => {
                c.carried_rebuilt.fetch_add(1, Ordering::Relaxed);
            }
            Built::Failed => {}
        }
    }
    match built {
        Built::Cached => &c.cached,
        Built::Compiled => &c.compiled,
        Built::Failed => &c.failed,
    }
}

fn describe(uses: &[Use], origins: &HashMap<[u8; 32], (u8, Vec<u8>)>, job: Job) -> String {
    match job {
        Job::Graphics(k) => format!("graphics pipeline {k} of shaders.rpf"),
        Job::Material(source, masked) => format!("batched material{}: {}", drawn_text(u8::from(masked)), describe(uses, origins, source.plain())),
        Job::Files(k, drawn) => format!("graphics pipeline {k} of shaders.rpf, stages from the archive's shader files{}", drawn_text(drawn)),
        Job::Pair(i, drawn) => format!("shader file pass {i}, of the archive's effects, a pair the title's binaries embed, or one of those again with another input layout the title makes{}", drawn_text(drawn)),
        Job::ComputeGuess(k, g) => format!(
            "compute pipeline {k} of shaders.rpf, root flags guessed {:#x}",
            GUESSED_ROOTS.get(usize::from(g)).copied().unwrap_or(0)
        ),
        Job::Merged(k, false) => format!("merged compute group starting at pipeline {k}"),
        Job::Merged(k, true) => format!("merged compute group starting at pipeline {k}, counted dispatch"),
        Job::Bvh(k) => format!("compute pipeline {} of {BVH_FILE}, counted={}", BVH[k].0, BVH[k].1),
        Job::Compute(k, false) => format!("compute pipeline {k} of shaders.rpf"),
        Job::Compute(k, true) => format!("compute pipeline {k} of shaders.rpf, counted dispatch"),
        Job::Shadow(i) => format!("shadow batch for first use {i} of the journal"),
        Job::Table(i) => format!("depth table for first use {i} of the journal"),
        Job::Use(i) => {
            let made = match uses.get(i).and_then(|u| u.origin).and_then(|o| origins.get(&o)) {
                Some((first_use::STREAM, _)) => "a stream pipeline",
                Some((first_use::DERIVED, _)) => "a derived pipeline",
                Some((first_use::PLAIN_GRAPHICS, _)) => "a plain graphics pipeline",
                Some((first_use::PLAIN_COMPUTE, _)) => "a plain compute pipeline",
                _ => "a pipeline of shaders.rpf",
            };
            let file = if uses.get(i).is_some_and(|u| u.targets.masked) { "first-use-masked.bin" } else { "first-use.bin" };
            format!("first use {i} of the journal, in {file}, {made}")
        }
    }
}

fn drawn_text(drawn: u8) -> &'static str {
    match (drawn & DrawnAs::MASKED != 0, drawn & DrawnAs::DUAL_SOURCE != 0) {
        (false, false) => "",
        (true, false) => ", drawn under a quad mask",
        (false, true) => ", blended dual-source",
        (true, true) => ", blended dual-source under a quad mask",
    }
}

fn plan_jobs(programs: &Programs, first_uses_only: bool) -> (Vec<Job>, Vec<Option<Job>>, usize) {
    let Programs { uses, by_source, origins, bvh, .. } = programs;
    let mut jobs = Vec::with_capacity(by_source.len() + uses.len());
    let mut queued = HashSet::new();
    let mut push = |job: Job, jobs: &mut Vec<Job>| {
        if queued.insert(job) {
            jobs.push(job);
        }
    };
    let mut use_jobs = Vec::with_capacity(uses.len());
    for (i, u) in uses.iter().enumerate() {
        let job = u.origin.and_then(|id| {
            let compute = matches!(u.kind, first_use::COMPUTE | first_use::COUNTED);
            let counted = u.kind == first_use::COUNTED;
            if let Some(source) = by_source.get(&id) {
                return Some(match *source {
                    Job::Compute(k, _) if compute => Job::Compute(k, counted),
                    _ => Job::Use(i),
                });
            }
            let (kind, payload) = origins.get(&id)?;
            if compute && *kind == first_use::PLAIN_COMPUTE && !bvh.is_empty()
                && let Some(k) = pipeline::recorded_compute_container(payload).and_then(bvh_index)
                && bvh.contains_key(&k) && BVH[k].1 == counted
            {
                return Some(Job::Bvh(k));
            }
            Some(Job::Use(i))
        });
        if let Some(job) = job {
            push(job, &mut jobs);
        }
        use_jobs.push(job);
    }
    for &k in bvh.keys() {
        push(Job::Bvh(k), &mut jobs);
    }
    let ordered_by_first_use = jobs.len();
    let mut rest: Vec<Job> = if first_uses_only { Vec::new() } else { by_source.values().copied().collect() };
    rest.sort_by_key(|j| match *j {
        Job::Compute(k, _) | Job::Merged(k, _) => (0, k),
        Job::Graphics(k) => (1, k),
        Job::Use(i) | Job::Shadow(i) | Job::Table(i) => (2, i),
        Job::ComputeGuess(k, _) => (3, k),
        Job::Bvh(k) => (4, k),
        // Never a source's job: these are planned after, in their own order ([`by_drawing`]).
        Job::Files(k, _) | Job::Pair(k, _) => (5, k),
        Job::Material(Material::Native(k) | Material::Files(k) | Material::Pair(k), _) => (6, k),
    });
    for job in rest {
        push(job, &mut jobs);
    }
    (jobs, use_jobs, ordered_by_first_use)
}

/// The candidates, in order, that make a stage object neither `made` nor a candidate before them
/// makes.
fn adding<I, K: Copy + Eq + std::hash::Hash>(made: &mut HashSet<K>, candidates: impl IntoIterator<Item = (I, Vec<K>)>) -> Vec<I> {
    candidates
        .into_iter()
        .filter_map(|(k, keys)| {
            let new = keys.iter().any(|key| !made.contains(key));
            made.extend(keys);
            new.then_some(k)
        })
        .collect()
}

/// The title resolves an ordinary shadow draw before it can batch it. The journal only
/// holds that ordinary use. Plan one more job per distinct batched mesh stage, without
/// replacing the journal entry or making its key depend on this host's batching support.
fn shadow_jobs(programs: &Programs, made: &mut HashSet<ObjectKey>) -> Vec<Job> {
    if !super::SHADOW_BATCH.load(Ordering::Relaxed) {
        return Vec::new();
    }
    let gfx = super::backend::shader_target().gfx;
    let candidates = programs.uses.iter().enumerate().flat_map(|(i, u)| {
        let colors = matches!(gfx, pengvin_shader::HostGfx::Gfx11 | pengvin_shader::HostGfx::Gfx12) && u.targets.count != 0 && u.targets.topology_type == 0;
        if u.kind != first_use::GRAPHICS || !(colors || u.targets.mesh_pass(gfx)) || u.targets.mesh_statistics
            || u.targets.masked && u.targets.count == 0
        {
            return [None, None];
        }
        let Some(pso) = u.origin.and_then(|id| replay(programs, id).ok()) else { return [None, None] };
        let rows = Targets { mesh_rows: true, ..u.targets };
        let table = Targets { mesh_table: true, ..u.targets };
        [
            (u.targets.mesh_pass(gfx) && pso.batches_mesh(&u.targets)).then(|| (Job::Shadow(i), pipeline::stage_keys(&pso, &rows))),
            pipeline::rows::may_take_rows(&pso, &u.targets).then(|| (Job::Table(i), pipeline::stage_keys(&pso, &table))),
        ]
    });
    adding(made, candidates.flatten())
}

/// A stage object as [`pipeline::stage_keys`] names it.
type ObjectKey = (u32, bool, [u8; 32]);
type Drawings = Vec<Option<Vec<ObjectKey>>>;
type MaterialJobs = Vec<(Job, Vec<ObjectKey>)>;

fn drawn_keys(programs: &Programs, source: Material, drawn: u8, materials: &mut MaterialJobs) -> Option<Vec<ObjectKey>> {
    let (pso, targets) = source.made(programs, drawn).ok()?;
    for masked in [false, true].into_iter().filter(|_| drawn == 0) {
        let Some(t) = material_targets(&pso, targets, masked) else { break };
        materials.push((Job::Material(source, masked), pipeline::stage_keys(&pso, &t)));
    }
    Some(pipeline::stage_keys(&pso, &targets))
}

fn chunked<T: Sync, R: Send>(items: &[T], each: impl Fn(&T) -> R + Sync) -> Result<Vec<R>, String> {
    let (per, each) = (items.len().div_ceil(compiler::pass_threads()).max(1), &each);
    std::thread::scope(|scope| {
        let parts: Vec<_> = items.chunks(per).map(|chunk| scope.spawn(move || chunk.iter().map(each).collect::<Vec<R>>())).collect();
        super::shipped::collect_chunks(parts)
    })
}

type FileJobs = (Vec<Job>, usize, HashSet<ObjectKey>, BuiltPasses);
/// Passes some entry's file job builds, each with the drawing ([`DrawnAs`] bits) it builds it in.
type BuiltPasses = HashSet<(super::shipped::Pass, u8)>;

/// The title also makes graphics pipelines from stream descriptions that name the archive's shader
/// files for an entry's stages. That code is not the entry's code piece, so their stage objects
/// are not the ones the entry's job makes. A [`Job::Files`] per graphics entry builds the entry
/// that way, kept where it makes a stage object that neither the entries' jobs, the first uses'
/// jobs nor an earlier such job make (its state does not change a stage object). Returns the jobs,
/// how many entries have a shader file for every stage, the stage objects all of those make, and
/// the (vertex-like file, pixel file) of each entry built that way with the drawings it builds in.
fn file_jobs(programs: &Programs, mut made: HashSet<ObjectKey>) -> Result<FileJobs, String> {
    let mut entries: Vec<usize> = programs
        .by_source
        .values()
        .filter_map(|job| match *job {
            Job::Graphics(k) => Some(k),
            _ => None,
        })
        .collect();
    entries.sort_unstable();
    let mut looked: Vec<(usize, Vec<ObjectKey>, Drawings, MaterialJobs)> = chunked(&entries, |&k| {
        let mut materials = Vec::new();
        let native = drawn_keys(programs, Material::Native(k), 0, &mut materials).unwrap_or_default();
        let drawings = (0..DrawnAs::ALL).map(|d| drawn_keys(programs, Material::Files(k), d, &mut materials)).collect();
        (k, native, drawings, materials)
    })?;
    made.extend(looked.iter().flat_map(|(_, own, _, _)| own.iter().copied()));
    for u in programs.uses.iter().filter(|u| u.kind == first_use::GRAPHICS) {
        if let Some(pso) = u.origin.and_then(|o| replay(programs, o).ok()) {
            made.extend(pipeline::stage_keys(&pso, &u.targets));
        }
    }
    let materials = adding(&mut made, looked.iter_mut().flat_map(|(_, _, _, jobs)| jobs.drain(..)));
    let with_files = looked.iter().filter(|(_, _, f, _)| f[0].is_some()).count();
    let built = looked
        .iter()
        .filter_map(|(k, _, drawings, _)| {
            let g = programs.db.graphics(*k).ok()?;
            let source = |stage: Option<(_, &[u8])>| stage.and_then(|(_, meta)| super::shipped::source_hash(meta));
            Some(built_in((source(g.primitive.or(g.vertex))?, source(g.pixel)), drawings))
        })
        .flatten()
        .collect();
    let kept = adding(&mut made, by_drawing(looked.into_iter().map(|(k, _, f, _)| (k, f))));
    let jobs = kept.into_iter().map(|(k, drawn)| Job::Files(k, drawn)).chain(materials).collect();
    Ok((jobs, with_files, made, built))
}

/// `pass` in each drawing that builds it ([`DrawnAs`] order; None where it builds nothing).
fn built_in(pass: super::shipped::Pass, drawings: &[Option<Vec<ObjectKey>>]) -> impl Iterator<Item = (super::shipped::Pass, u8)> {
    (0u8..).zip(drawings).filter(|(_, keys)| keys.is_some()).map(move |(drawn, _)| (pass, drawn))
}

/// The drawings a [`Job::Pair`] is planned in per pass (its index in `pairs`): those no entry's
/// file job already builds with the same two files. That job has the entry's own state; the pass's
/// stand-in state (no entry's, targets from the pixel file's outputs) would only add stage objects
/// for targets the entry does not draw. A drawing the entry's file job cannot be built in is
/// planned, and so is every drawing of a pass from `own` on ([`Programs::laid`]): the entry's job
/// has another layout.
fn passes_to_plan(pairs: &[super::shipped::Pass], own: usize, built: &BuiltPasses) -> Vec<(usize, Vec<u8>)> {
    pairs
        .iter()
        .enumerate()
        .map(|(i, pass)| (i, (0..DrawnAs::ALL).filter(|drawn| i >= own || !built.contains(&(*pass, *drawn))).collect::<Vec<u8>>()))
        .filter(|(_, drawings)| !drawings.is_empty())
        .collect()
}

/// Per candidate its stage objects as each drawing builds them ([`DrawnAs`] order; None where it
/// builds nothing), as [`adding`] takes them: every candidate drawn plainly first, then each other
/// drawing in turn, so a plain job is kept before a variant that makes the same objects.
fn by_drawing(looked: impl IntoIterator<Item = (usize, Vec<Option<Vec<ObjectKey>>>)>) -> Vec<((usize, u8), Vec<ObjectKey>)> {
    let mut out: Vec<((usize, u8), Vec<ObjectKey>)> = looked
        .into_iter()
        .flat_map(|(k, drawings)| drawings.into_iter().zip(0u8..).filter_map(move |(keys, drawn)| Some(((k, drawn), keys?))))
        .collect();
    out.sort_by_key(|((k, drawn), _)| (*drawn, *k));
    out
}

/// Keep a pass only when it adds an object beyond the entry jobs and earlier passes.
fn pair_jobs(
    programs: &Programs,
    made: &mut HashSet<ObjectKey>,
    built: &BuiltPasses,
) -> Result<Vec<Job>, String> {
    let planned = passes_to_plan(&programs.pairs, programs.own_pairs(), built);
    let mut looked: Vec<(usize, Drawings, MaterialJobs)> = chunked(&planned, |(i, wanted)| {
        let mut materials = Vec::new();
        let drawn = (0..DrawnAs::ALL)
            .map(|d| wanted.contains(&d).then(|| drawn_keys(programs, Material::Pair(*i), d, &mut materials)).flatten())
            .collect();
        (*i, drawn, materials)
    })?;
    let materials = adding(made, looked.iter_mut().flat_map(|(_, _, jobs)| jobs.drain(..)));
    let drawings = by_drawing(looked.into_iter().map(|(i, drawn, _)| (i, drawn)));
    Ok(adding(made, drawings).into_iter().map(|(i, drawn)| Job::Pair(i, drawn)).chain(materials).collect())
}

/// Reads the title's shader files into `programs` and plans the jobs that build from them:
/// [`file_jobs`] and [`pair_jobs`]. `programs` keeps only the files those jobs name: the rest
/// would stay in memory for the whole run.
fn plan_from_files(programs: &mut Programs, game: &Path, batched: HashSet<ObjectKey>, mut note: impl FnMut(&str)) -> Result<Vec<Job>, String> {
    let started = Instant::now();
    let planning = started;
    let threads = compiler::pass_threads();
    let read = super::shipped::shader_files(game, &programs.db, &EMBEDDED, pipeline::file_slot, threads)?;
    if let Some(why) = read.passes_skipped {
        note(&format!("the archive's effect passes were not read ({why}): only the binaries' shader file pairs are built"));
    }
    if read.other_code != 0 {
        note(&format!(
            "{} shader files have the source hash of an earlier file of other code: a pipeline names a file by that hash, so only the earlier one is built",
            read.other_code
        ));
    }
    programs.files = read.files;
    programs.pairs = read.passes;
    programs.laid.clear();
    let files_read = started.elapsed();
    let started = Instant::now();
    programs.layouts = pipeline::file_layouts(&programs.db, &programs.files, threads)?;
    let recovered = programs.layouts.len();
    let declared = super::ui_layouts::read(game, &EMBEDDED, &read.techniques)?;
    if declared.is_empty() && !read.techniques.is_empty() {
        note("the title's binaries hold no table of its UI's input layouts that reads: those vertex files are built without one");
    }
    // The table over the pipelines: it is what the title declares, where a pipeline's code
    // shows only the channels its shader reads (RGBA8_UINT read for its first is R8_UINT).
    // A table layout that reads an input from another place than the pipelines do is not
    // that: the pipelines' is kept.
    let table = super::ui_layouts::by_file(&declared, &read.techniques, &programs.files);
    // A UI shader also draws meshes whose declaration another UI shader made: every file a
    // technique of the table names, those `by_file` gives no one layout among them.
    let ui = super::ui_layouts::files_named(&declared, &read.techniques);
    let shared = super::ui_layouts::shared(&declared);
    let mut again = super::code_layouts::passes(&shared, &programs.pairs, &programs.files, |file, bytes| ui.contains(file) && pipeline::fetches_out_of_line(bytes));
    note(&format!("the title's UI table has {} different input layouts: {} passes to try with them", shared.len(), again.len()));
    let reading = Instant::now();
    match super::code_layouts::read(game, &EMBEDDED, threads)? {
        Some(found) => {
            let wants = |file: &[u8; 16], bytes: &[u8]| !ui.contains(file) && pipeline::fetches_out_of_line(bytes);
            let more = super::code_layouts::passes(&found.layouts, &programs.pairs, &programs.files, wants);
            note(&format!(
                "the title's code makes {} input layouts from constants, at all but {} of {} places: {} passes to try with them ({:.1} s)",
                found.layouts.len(),
                found.unread,
                found.calls,
                more.len(),
                reading.elapsed().as_secs_f64()
            ));
            again.extend(more);
        }
        None => note("the title's code makes no input layouts that read: vertex files with a layout from nowhere else are built without one"),
    }
    for (pass, layout) in again {
        programs.pairs.push(pass);
        programs.laid.push(layout);
    }
    let files = &programs.files;
    use pengvin_shader::linkage::InputElement;
    let fits = |file: &[u8; 16], r: &[InputElement], t: &[InputElement]| files.get(file).is_some_and(|f| pipeline::declares_what_is_read(f, r, t));
    let (from_table, left) = super::ui_layouts::put_over(&mut programs.layouts, table, fits);
    if left != 0 {
        note(&format!(
            "{left} vertex files keep the input layout of the archive's pipelines: the title's UI table reads an input of theirs from another place"
        ));
    }
    let (mut jobs, with_files, mut made, built) = file_jobs(programs, batched)?;
    note(&format!(
        "shader files: {} read, {} of them an entry's or a pass's ({:.1} s), {recovered} vertex files with an input layout from the archive's pipelines, {from_table} with the one the title's UI table gives, {} in all; {} graphics entries also built with their stages from them, of {with_files} with a file for every stage ({:.1} s)",
        read.read,
        programs.files.len(),
        files_read.as_secs_f64(),
        programs.layouts.len(),
        jobs.iter().filter(|job| matches!(job, Job::Files(..))).count(),
        started.elapsed().as_secs_f64()
    ));
    let started = Instant::now();
    let more = pair_jobs(programs, &mut made, &built)?;
    note(&format!(
        "shader file passes and embedded pairs: {}; {} built, each making a stage object nothing else makes ({:.1} s)",
        programs.own_pairs(),
        more.iter().filter(|job| matches!(job, Job::Pair(..))).count(),
        started.elapsed().as_secs_f64()
    ));
    jobs.extend(more);
    let materials = jobs.iter().filter(|job| matches!(job, Job::Material(..))).count();
    if materials > 0 {
        note(&format!("{materials} additional batched material builds after deduplication"));
    }
    let entry = |k: usize| programs.db.graphics(k).map(|g| super::shipped::entry_files(&g).collect()).unwrap_or_default();
    let used = files_of(&jobs, entry, &programs.pairs);
    let held = programs.files.len();
    programs.files.retain(|hash, _| used.contains(hash));
    // Every launch of the step plans again: what it costs is said, to be measured.
    let resident = std::fs::read_to_string("/proc/self/status").ok().and_then(|s| parse_resident(&s));
    note(&format!(
        "shader files: planned in {:.1} s; {} of {held} files kept for the jobs; {}",
        planning.elapsed().as_secs_f64(),
        programs.files.len(),
        match resident {
            Some(r) => format!("resident {} MiB, the process's peak so far {} MiB", r.now >> 20, r.peak >> 20),
            None => "resident size unknown".to_string(),
        }
    ));
    Ok(jobs)
}

/// The shader files (by source hash) `jobs` build from: a [`Job::Files`]'s `entry` files and a
/// [`Job::Pair`]'s pass of `pairs`.
fn files_of(jobs: &[Job], entry: impl Fn(usize) -> Vec<[u8; 16]>, pairs: &[super::shipped::Pass]) -> HashSet<[u8; 16]> {
    let mut used = HashSet::new();
    for job in jobs {
        match *job {
            Job::Files(k, _) | Job::Material(Material::Files(k), _) => used.extend(entry(k)),
            Job::Pair(i, _) | Job::Material(Material::Pair(i), _) => used.extend(pairs.get(i).into_iter().flat_map(|(v, p)| std::iter::once(*v).chain(*p))),
            _ => {}
        }
    }
    used
}

/// A job's largest missing stage in real SPIR-V words, whether any missing stage is heavy, and
/// (when every dominant heavy stage has a deterministic unpatched SPIR-V key) its distinct SPIR-V
/// stage keys for cross-key deduplication in [`Scheduler`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct JobSize {
    words: usize,
    heavy: bool,
    spirv_stages: [Option<[u8; 32]>; 3],
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Sizing {
    /// None where nothing of it compiles, or the build skips it.
    Size(Option<JobSize>),
    /// Never scheduled: counted failed.
    Failed(String),
}

/// What the sizing pass looks at, or a test's stand-in.
trait SizeSource: Sync {
    type Ready;
    /// Its pipeline key; None where the build skips it or makes nothing to size.
    fn prepare(&self, job: Job) -> Option<([u8; 32], BuildKind, Self::Ready)>;
    fn objects(&self, ready: &Self::Ready, visit: &mut pipeline::EachObject<'_>);
    fn stored(&self, key: &[u8; 32]) -> bool;
}

struct PrecompileSizes<'a> {
    programs: &'a Programs,
    guard: &'a Guard,
    vk: &'a super::backend::VkBackend,
}

impl SizeSource for PrecompileSizes<'_> {
    type Ready = Ready;

    fn prepare(&self, job: Job) -> Option<([u8; 32], BuildKind, Self::Ready)> {
        let ready = prepare(self.programs, job).ok()?;
        let key = ready.key()?;
        self.guard.blocked(&key).is_none().then_some((key, ready.kind(), ready))
    }

    fn objects(&self, ready: &Self::Ready, visit: &mut pipeline::EachObject<'_>) {
        ready.objects(self.vk, visit);
    }

    fn stored(&self, key: &[u8; 32]) -> bool {
        self.vk.object_is_stored(key)
    }
}

enum Slot {
    /// From the saved state, not yet asked for by any job of this launch.
    Saved(Option<StageSize>),
    Sizing,
    Sized(Option<StageSize>),
    Panicked,
}

enum Look {
    Stages(Vec<[u8; 32]>),
    /// The step died with it among those compiling: it is sized alone after the rest.
    Alone,
    Failed(String),
}

struct SizingPass<'a, S> {
    source: &'a S,
    record: &'a (dyn Fn(&[u8]) + Sync),
    slots: Mutex<HashMap<[u8; 32], Slot>>,
    /// Compute, then graphics: stages translated and the time their translations took.
    translated: [AtomicUsize; 2],
    took_ns: [std::sync::atomic::AtomicU64; 2],
    saved_used: AtomicUsize,
}

fn on_workers<R: Send>(threads: usize, n: usize, work: impl Fn(usize) -> R + Sync, mut got: impl FnMut(usize, R), mut tick: impl FnMut(usize)) {
    let next = AtomicUsize::new(0);
    let (sent, results) = std::sync::mpsc::channel();
    std::thread::scope(|s| {
        for _ in 0..threads {
            let (sent, next, work) = (sent.clone(), &next, &work);
            s.spawn(move || {
                loop {
                    let at = next.fetch_add(1, Ordering::Relaxed);
                    if at >= n || sent.send((at, work(at))).is_err() {
                        break;
                    }
                }
            });
        }
        drop(sent);
        let (mut done, mut shown) = (0, Instant::now());
        loop {
            match results.recv_timeout(Duration::from_millis(500)) {
                Ok((at, result)) => {
                    got(at, result);
                    done += 1;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
            if shown.elapsed() >= Duration::from_secs(5) {
                tick(done);
                shown = Instant::now();
            }
        }
    });
}

fn panic_text(panic: &(dyn std::any::Any + Send)) -> String {
    panic
        .downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| panic.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown".into())
}

impl<S: SizeSource> SizingPass<'_, S> {
    /// Each missing stage is translated by the first job to reach it, between that job's SIZING
    /// and SIZED records.
    fn look(&self, job: Job, alone: &HashSet<[u8; 32]>, may_defer: bool) -> Look {
        let mut stages = Vec::new();
        let mut sizing = None;
        let walked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let Some((key, kind, ready)) = self.source.prepare(job) else {
                return true;
            };
            if may_defer && alone.contains(&key) {
                return false;
            }
            let mut looked = HashSet::new();
            self.source.objects(&ready, &mut |stage, size| {
                if !looked.insert(stage) || self.source.stored(&stage) {
                    return;
                }
                stages.push(stage);
                let claimed = {
                    let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
                    match slots.entry(stage) {
                        std::collections::hash_map::Entry::Vacant(v) => {
                            v.insert(Slot::Sizing);
                            true
                        }
                        std::collections::hash_map::Entry::Occupied(mut o) => {
                            if let Slot::Saved(size) = *o.get() {
                                o.insert(Slot::Sized(size));
                                self.saved_used.fetch_add(1, Ordering::Relaxed);
                            }
                            false
                        }
                    }
                };
                if !claimed {
                    return;
                }
                if sizing.is_none() {
                    (self.record)(&job_record(SIZING, &key, job));
                    sizing = Some(key);
                }
                let took = Instant::now();
                let found = std::panic::catch_unwind(std::panic::AssertUnwindSafe(size));
                let k = usize::from(kind == BuildKind::Graphics);
                self.took_ns[k].fetch_add(took.elapsed().as_nanos() as u64, Ordering::Relaxed);
                self.translated[k].fetch_add(1, Ordering::Relaxed);
                let found = match found {
                    Ok(found) => {
                        (self.record)(&words_record(&stage, found));
                        Slot::Sized(found)
                    }
                    Err(_) => Slot::Panicked,
                };
                self.slots.lock().unwrap_or_else(|e| e.into_inner()).insert(stage, found);
            });
            true
        }));
        if let Some(key) = sizing {
            (self.record)(&job_record(SIZED, &key, job));
        }
        match walked {
            Ok(true) => Look::Stages(stages),
            Ok(false) => Look::Alone,
            Err(panic) => Look::Failed(format!("its sizing panicked: {}", panic_text(&*panic))),
        }
    }
}

/// Compute, then graphics stages translated, and stages whose size the saved state gave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SizingCounts {
    translated: [usize; 2],
    saved: usize,
}

fn job_size(stages: &[[u8; 32]], slots: &HashMap<[u8; 32], Slot>) -> Sizing {
    let mut size: Option<(usize, bool)> = None;
    for stage in stages {
        match slots.get(stage) {
            Some(Slot::Sized(Some(s))) => {
                let heavy = s.weight() == JobWeight::Heavy;
                size = Some(size.map_or((s.words, heavy), |(words, was_heavy)| {
                    (words.max(s.words), was_heavy || heavy)
                }));
            }
            Some(Slot::Sized(None)) => {}
            Some(Slot::Panicked) => {
                return Sizing::Failed(format!("the translation of stage {} panicked while sizing", hex(stage)));
            }
            Some(Slot::Saved(_) | Slot::Sizing) | None => {
                return Sizing::Failed(format!("stage {} was left unsized", hex(stage)));
            }
        }
    }
    // Only lock heavy stages that dominate the pipeline's compile time (>= half of the largest
    // stage): locking a small shared vertex stage for the entire duration of a 30s pixel shader
    // would serialize unrelated heavy pixel shaders behind a 1ms vertex compile.
    let mut spirv_stages = [None; 3];
    if let Some((max_words, true)) = size {
        let mut count = 0;
        for stage in stages {
            let Some(Slot::Sized(Some(s))) = slots.get(stage) else { continue };
            if s.words < max_words.div_ceil(2) || s.weight() != JobWeight::Heavy {
                continue;
            }
            if s.spirv_key.is_none() {
                spirv_stages.fill(None);
                break;
            }
            if !spirv_stages.contains(&s.spirv_key) {
                let Some(slot) = spirv_stages.get_mut(count) else {
                    spirv_stages.fill(None);
                    break;
                };
                *slot = s.spirv_key;
                count += 1;
            }
        }
    }
    Sizing::Size(size.map(|(words, heavy)| JobSize {
        words,
        heavy,
        spirv_stages,
    }))
}

/// Translates every distinct missing stage of `jobs` once, on `workers` threads, keeping only
/// its size; `known` are not translated again. Jobs in `alone` are sized one at a time after the
/// rest, as they are built.
fn size_jobs<S: SizeSource>(
    source: &S,
    jobs: &[Job],
    known: Sizes,
    alone: &HashSet<[u8; 32]>,
    workers: usize,
    record: &(dyn Fn(&[u8]) + Sync),
    note: &mut dyn FnMut(&str),
) -> (Sizes, Vec<Sizing>, SizingCounts) {
    let started = Instant::now();
    let pass = SizingPass {
        source,
        record,
        slots: Mutex::new(known.into_iter().map(|(k, s)| (k, Slot::Saved(s))).collect()),
        translated: Default::default(),
        took_ns: Default::default(),
        saved_used: AtomicUsize::new(0),
    };
    let mut looks: Vec<Option<Look>> = std::iter::repeat_with(|| None).take(jobs.len()).collect();
    let threads = workers.clamp(1, jobs.len().max(1));
    on_workers(threads, jobs.len(), |at| pass.look(jobs[at], alone, true), |at, look| looks[at] = Some(look), |done| {
        let translated = pass.translated.iter().map(|n| n.load(Ordering::Relaxed)).sum::<usize>();
        note(&format!("sizing: {done}/{} jobs looked at, {translated} stages translated, {:.0}s", jobs.len(), started.elapsed().as_secs_f64()));
    });
    for (look, &job) in looks.iter_mut().zip(jobs) {
        if matches!(look, Some(Look::Alone)) {
            *look = Some(pass.look(job, alone, false));
        }
    }
    let slots = pass.slots.into_inner().unwrap_or_else(|e| e.into_inner());
    let sized: Vec<Sizing> = looks
        .into_iter()
        .map(|look| match look {
            Some(Look::Stages(stages)) => job_size(&stages, &slots),
            Some(Look::Failed(why)) => Sizing::Failed(why),
            Some(Look::Alone) | None => Sizing::Failed("it was not looked at".into()),
        })
        .collect();
    let heavy = sized.iter().filter(|s| matches!(s, Sizing::Size(Some(JobSize { heavy: true, .. })))).count();
    let reused = pass.saved_used.load(Ordering::Relaxed);
    let kind = |k: usize| {
        let secs = pass.took_ns[k].load(Ordering::Relaxed) as f64 / 1e9;
        format!("{} stages {secs:.1} s", pass.translated[k].load(Ordering::Relaxed))
    };
    note(&format!(
        "sizing: compute {}, graphics {} (translation time summed over {threads} threads), {reused} stages from the saved state; {} jobs, {heavy} heavy, {:.1} s",
        kind(0),
        kind(1),
        jobs.len(),
        started.elapsed().as_secs_f64(),
    ));
    let sizes = slots
        .into_iter()
        .filter_map(|(k, slot)| match slot {
            Slot::Sized(size) | Slot::Saved(size) => Some((k, size)),
            Slot::Sizing | Slot::Panicked => None,
        })
        .collect();
    let counts = SizingCounts {
        translated: [0, 1].map(|k| pass.translated[k].load(Ordering::Relaxed)),
        saved: reused,
    };
    (sizes, sized, counts)
}

/// Where real words are known, they alone give a job's weight, bucket and whether it is looked at
/// as heavy; when every dominant heavy stage has a SPIR-V key, lock on those so distinct
/// translation keys sharing identical SPIR-V serialize and warm together.
fn sized_meta(size: Option<JobSize>, stages: impl FnOnce() -> [Option<StageKey>; 3], buckets: PrecompileBuckets, bytes_per_word: u64) -> (JobMeta, Kind) {
    let words = size.map_or(0, |s| s.words);
    let kind = if size.is_some_and(|s| s.heavy) { Kind::Unprobed } else { Kind::Light };
    let stages = match size {
        Some(s) if s.heavy && s.spirv_stages[0].is_some() => s.spirv_stages.map(|sk| sk.map(StageKey::Spirv)),
        _ => stages(),
    };
    let meta = JobMeta {
        weight: words,
        bucket: buckets.bucket_for_words(words, bytes_per_word),
        stages,
    };
    (meta, kind)
}

/// Only where heavy compiles are charged by size are jobs sized before they are scheduled.
fn sizes_up_front(heavy_permits: compiler::HeavyAdmission, buckets: Option<PrecompileBuckets>) -> bool {
    buckets.is_some() && matches!(heavy_permits, compiler::HeavyAdmission::ByRss { .. })
}

const WORKER_BYTES: u64 = 512 << 20;
const SLOWEST: usize = 50;

pub(super) fn status_bytes(status: &str, field: &str) -> Option<u64> {
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix(field) {
            let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kib << 10);
        }
    }
    None
}

fn process_rss_bytes() -> Option<u64> {
    super::accounts::process_rss().total
}

fn workers(memory: Option<u64>) -> usize {
    let threads = super::compiler::host_threads();
    memory.map_or(threads, |bytes| threads.min((bytes / WORKER_BYTES) as usize).max(1))
}

#[derive(Clone, Copy, Default)]
pub struct Pass {
    pub first_uses: bool,
    pub smart: bool,
    pub beside: bool,
}

pub fn run(
    game: &Path,
    inputs: Inputs,
    died: Option<&Died>,
    memory: Option<u64>,
    Pass { first_uses: first_uses_only, smart, beside }: Pass,
    mut note: impl FnMut(&str),
    mut progress: impl FnMut(&Progress),
) -> Result<Report, String> {
    let t0 = Instant::now();
    let initial_workers = workers(memory);
    if beside {
        super::compiler::beside();
    } else {
        super::compiler::full_width();
    }
    super::compiler::set_pool_workers(initial_workers);
    let vk = super::backend::get().ok_or("no Vulkan device")?;
    let stamp = device_seed(
        &crate::settings::settings().cache,
        &inputs.seed,
        vk.object_store.identity,
        vk.ctx.shader_capacity,
    );
    let state_seed = if smart {
        *blake3::keyed_hash(&stamp, smart::ESSENTIAL.as_bytes()).as_bytes()
    } else {
        stamp
    };
    let cache = &crate::settings::settings().cache;
    if first_uses_only && died.is_none() && first_use::unchanged_in(cache, &stamp) {
        return Ok(Report {
            first_uses_unchanged: true,
            wall: t0.elapsed(),
            ..Report::default()
        });
    }
    // The heavy builds' share of the budget is the driver's: asked once the device is made.
    let policy = super::backend::compile_policy();
    super::compiler::set_heavy_permits(
        super::compiler::precompile_heavy_permits(memory, policy, initial_workers),
        process_rss_bytes,
    );
    if crate::host_rt::probe() {
        note(if crate::host_rt::ray_tracing_loaded() {
            "ray tracing: the host's acceleration structures, every walk a ray query"
        } else {
            "ray tracing: unloaded, ray queries forced to miss"
        });
    }
    use pengvin_core::measurement::instruments::span_us;
    let reading = span_us("prep.open_us");
    let (db, known) = if first_uses_only && vk.keeps_objects() && super::backend::shader_target().nvk_ir {
        let (db, ids) = Shipped::prediction(game, prediction_sources)?;
        (db, Some(ids))
    } else {
        (Shipped::open(game)?, None)
    };
    drop(reading);
    let planning = span_us("prep.plan_us");
    let read = t0.elapsed();
    let (mut uses, unread, use_snapshot) = first_use::uses();
    let history = vk
        .object_store
        .catalog
        .as_ref()
        .map(|catalog| {
            let kind = if smart {
                smart::ESSENTIAL
            } else if first_uses_only {
                first_use::USES_STAMP
            } else {
                COMPLETE
            };
            note(&format!("checking shader cache: {}", catalog.reason(kind, &stamp)));
            catalog.history()
        })
        .unwrap_or_default();
    if smart {
        smart::essentials(&mut uses, &history);
        note(&format!(
            "{} essential variants before launch; the rest can run while idle",
            uses.len()
        ));
    }
    let retargeted = first_use::to_host(&mut uses);
    let (mut programs, unrooted) = match known {
        Some(ids) => Programs::identified(db, uses, ids),
        None => Programs::open(db, uses)?,
    };

    let mut report = Report {
        graphics_entries: programs.db.graphics_count(),
        compute_entries: programs.db.compute_count(),
        read,
        ..Report::default()
    };
    let keep_completed = policy.precompile_rss_limit.is_some();
    let mut notes = Vec::new();
    let opened = open_guard(
        &state_seed,
        died,
        keep_completed,
        &|job| programs.describe(job),
        &mut notes,
        if beside { BESIDE_STATE } else { STATE },
    );
    for n in &notes {
        note(n);
    }
    if unread != 0 {
        note(&format!("{unread} records of first-use.bin and first-use-masked.bin name more colour targets than a pipeline has: left out"));
    }
    if retargeted != 0 {
        note(&format!("{retargeted} first uses were recorded with D16_UNORM_S8_UINT targets, which this host binds as D32_SFLOAT_S8_UINT: built for that"));
    }
    let (mut guard, poisoned) = match opened? {
        Opened::Run(guard, poisoned) => (*guard, poisoned),
        Opened::Finished(poisoned) => {
            report.poisoned = poisoned;
            report.wall = t0.elapsed();
            return Ok(report);
        }
    };

    if let Some(catalog) = vk.object_store.catalog.as_ref().filter(|_| vk.keeps_objects()) {
        for key in &guard.poisoned {
            catalog.job(key, &[], 0, Outcome::Quarantined);
        }
        for (key, outcome) in catalog.blocked() {
            if outcome == Outcome::Quarantined {
                guard.poisoned.insert(key);
            }
            if outcome == Outcome::Translation && !guard.refused.iter().any(|r| r.key == key) {
                guard.refused.push(Refused {
                    key,
                    whose: REFUSED_BY_TRANSLATION,
                    line: format!("{}: previously refused by this translator", hex(&key)),
                });
            }
        }
    }
    let (mut guesses, mut guessed) = (Vec::new(), HashSet::new());
    report.unknown_roots = unrooted.len();
    for (k, s) in unrooted {
        if guessed.insert(s) {
            guesses.extend((0..GUESSED_ROOTS.len() as u8).map(|g| Job::ComputeGuess(k, g)));
        }
    }
    report.distinct_entries = programs.by_source.len();

    let host = super::backend::shader_target();
    let nvidia = host.nvidia_shapes;
    let shares = nvidia && !host.lane_ir && vk.keeps_objects();
    if let Some(bytes) = inputs.bvh.filter(|_| nvidia) {
        programs.bvh = bvh_programs(&bytes);
        note(&format!("{BVH_FILE}: {} of {} observed compute stages available", programs.bvh.len(), BVH.len()));
    }
    let include_suffix = first_uses_only && nvidia && !host.lane_ir;
    let (mut jobs, use_jobs, ordered_by_first_use) = plan_jobs(&programs, first_uses_only && !include_suffix);
    if !first_uses_only {
        jobs.extend(guesses);
    }

    let pool_workers = super::compiler::workers().max(1);
    let heavy_permits = super::compiler::precompile_heavy_permits(memory, policy, pool_workers);
    super::compiler::set_heavy_permits(heavy_permits, process_rss_bytes);
    note(&format!("heavy compiles: {heavy_permits}"));
    let grouping = Instant::now();
    let planned = if first_uses_only { ordered_by_first_use } else { jobs.len() };
    programs.merged = if shares {
        reuse_groups(vk, &programs, &jobs, planned)
    } else {
        near_identical_groups(&programs, &jobs[..planned])
    };
    let (priority, in_group) = merge_jobs(&mut jobs, &programs.merged, ordered_by_first_use, planned);
    report.ordered_by_first_use = priority;
    let merged_away = planned - jobs.len();
    if !programs.merged.is_empty() {
        let scope = if include_suffix { "planned " } else { "" };
        note(&format!(
            "{} {scope}near-identical compute programs merged into {} groups: {merged_away} fewer planned builds, grouped in {:.1}s",
            in_group.len(),
            programs.merged.len(),
            grouping.elapsed().as_secs_f64()
        ));
    }
    let mut batched = HashSet::new();
    let shadows = shadow_jobs(&programs, &mut batched);
    if !shadows.is_empty() {
        note(&format!("{} distinct batched draws from the first uses", shadows.len()));
        jobs.extend(shadows);
    }
    // The jobs before these are main's and build whatever becomes of these: a failure to plan them
    // leaves them out, says so, and leaves the run without its completion stamp.
    if !first_uses_only {
        match planned_from_files(&mut programs, game, &guard, batched, &mut note) {
            Ok(more) => jobs.extend(more),
            Err(why) => {
                note(&unplanned_text(&why));
                report.unplanned = Some(why);
            }
        }
    }
    let sized_first = sizes_up_front(heavy_permits, policy.precompile_buckets);
    let total = jobs.len();
    let costs = vk.object_store.catalog.as_ref().map(|c| c.costs()).unwrap_or_default();
    let classified: Vec<(u8, Job, JobComplexity)> = smart::ordered(jobs, priority, &programs.uses, &use_jobs, &history, &costs)
        .into_iter()
        .map(|(tier, job)| (tier, job, classify_job(&programs, job)))
        .collect();
    let work_total: u64 = classified
        .iter()
        .map(|&(_, job, cx)| job_work(&programs.uses, job, cx.estimated_spirv_words))
        .sum();
    drop(planning);
    let sizing = span_us("prep.schedule_us");
    let mut sizes = Sizes::new();
    let mut failed_sizing = Vec::new();
    let mut heavy_jobs = 0;
    let queue = if let Some(buckets) = policy.precompile_buckets {
        let mut measured = if sized_first {
            let known = std::mem::take(&mut guard.words);
            let _size = span_us("prep.size_us");
            let source = PrecompileSizes { programs: &programs, guard: &guard, vk };
            let all: Vec<_> = classified.iter().map(|&(_, job, _)| job).collect();
            let (found, sized, _) = size_jobs(&source, &all, known, &guard.queued, pool_workers, &|bytes| guard.state.record(bytes), &mut note);
            sizes = found;
            Some(sized.into_iter())
        } else {
            None
        };
        let mem_budget = buckets.budget_mb(memory, pool_workers);
        let tail_budget = if measured.is_some() { buckets.budget_mb(memory, 0) } else { mem_budget };
        let ctx = ScheduleCtx { p: &programs, buckets };
        let items = classified.into_iter().filter_map(|(tier, job, cx)| {
            let words = cx.estimated_spirv_words;
            let (meta, kind) = match measured.as_mut().map(|sizes| sizes.next().expect("one size per job")) {
                Some(Sizing::Failed(why)) => {
                    failed_sizing.push((job, why, job_work(&programs.uses, job, words)));
                    return None;
                }
                Some(Sizing::Size(size)) => sized_meta(size, || job_schedule_info(&ctx, job).stages, buckets, policy.precompile_heavy_bytes_per_word),
                None => (job_schedule_info(&ctx, job), if cx.weight == JobWeight::Heavy { Kind::Unprobed } else { Kind::Light }),
            };
            heavy_jobs += usize::from(!matches!(kind, Kind::Light));
            let tier = if beside { tier + (meta.weight / programs.covers(job)).checked_ilog2().unwrap_or(0) as u8 } else { tier };
            Some((tier, (job, words), meta, kind))
        });
        WorkQueue::Bucketed(Box::new(Scheduler::new(items, buckets.bucket_mb, mem_budget, tail_budget)))
    } else {
        let items = classified.into_iter().map(|(tier, job, cx)| {
            heavy_jobs += usize::from(cx.weight == JobWeight::Heavy);
            ((job, cx.estimated_spirv_words), tier, cx)
        }).collect();
        WorkQueue::Standard(Box::new(PrecompileQueue::new(items, |&(job, words)| job_work(&programs.uses, job, words))))
    };
    drop(sizing);
    let building = span_us("prep.build_us");
    let (tick, updates) = mpsc::sync_channel(1);
    let shared = Arc::new(Shared {
        programs,
        total: AtomicUsize::new(total),
        sizes,
        queue,
        started: t0,
        workers: pool_workers,
        width: Mutex::new(pool_workers),
        resized: Condvar::new(),
        checkpoint_completed: keep_completed,
        heavy_jobs,
        heavy_permits,
        builds: Mutex::new(Builds { in_group, deferred: Some(Vec::new()), ..Builds::default() }),
        slowest: Mutex::new(SlowestTracker::new(SLOWEST)),
        counts: Counts::default(),
        guard,
        tick,
        failures: Mutex::new(Vec::new()),
    });
    shared.counts.work_total.store(work_total, Ordering::Relaxed);
    for (job, why, work) in failed_sizing {
        let what = shared.programs.describe(job);
        tracing::error!(job = %what, "{why}: counted as failed");
        shared.failures.lock().unwrap_or_else(|e| e.into_inner()).push(format!("failed ({what}): sizing: {why}"));
        shared.counts.failed.fetch_add(1, Ordering::Relaxed);
        shared.counts.refused_by(None, shared.spare(job));
        shared.counts.finish(work);
    }
    let deferred = |shared: &Shared| shared.builds().deferred.as_ref().map_or(0, Vec::len);
    let rss_limit_bytes = memory.and_then(|bytes| policy.precompile_rss_checkpoint(bytes));
    shared.adjust_width();
    let mut sampled = Instant::now();
    for index in 0..pool_workers {
        let shared = Arc::clone(&shared);
        super::compiler::submit(move || run_worker(&shared, index));
    }
    let mut checkpointed = false;
    watch(&shared, &updates, &mut note, &mut progress, |p, note| {
        if p.done + deferred(&shared) >= p.total {
            return true;
        }
        if checkpointed {
            return shared.queue.in_flight() == 0;
        }
        if let Some(limit) = rss_limit_bytes
            && shared.counts.live_builds.load(Ordering::Relaxed) > 0
            && shared.queue.has_pending()
            && let Some(rss) = process_rss_bytes()
            && rss >= limit
        {
            checkpointed = true;
            shared.queue.stop();
            let active = shared.queue.in_flight();
            note(&format!(
                "memory checkpoint reached ({} MiB RSS); draining {active} in-flight pipelines before restart",
                rss >> 20
            ));
            return active == 0;
        }
        if sampled.elapsed() >= Duration::from_millis(250) {
            shared.adjust_width();
            sampled = Instant::now();
        }
        false
    });
    pipeline::flush_outputs();
    if checkpointed && shared.counts.done.load(Ordering::Relaxed) + deferred(&shared) < shared.total.load(Ordering::Relaxed) {
        if let Some(state) = &shared.guard.state.0 {
            let _ = state.lock().unwrap_or_else(|e| e.into_inner()).flush();
        }
        conclude(&mut report, vk, &shared.counts, &mut note);
        let p = shared.progress();
        progress(&p);
        report.checkpoint = true;
        report.done = p.done;
        report.total = p.total;
        report.wall = t0.elapsed();
        return Ok(report);
    }
    let alone = shared.builds().deferred.take().unwrap();
    let mut run_serial = |job| {
        let one = Arc::clone(&shared);
        let before = shared.counts.done.load(Ordering::Relaxed);
        let estimated_words = classify_job(&shared.programs, job).estimated_spirv_words;
        super::compiler::submit(move || build_or_fail(&one, job, estimated_words, false));
        watch(&shared, &updates, &mut note, &mut progress, |p, _| p.done > before);
    };
    for job in alone {
        run_serial(job);
    }

    let fallback = shared.builds().standalone_jobs();
    // The parallel queue has drained. Admit one fallback at a time under its own
    // checkpoint key, even if the group died during sizing or a previous build.
    shared.total.fetch_add(fallback.len(), Ordering::Relaxed);
    let fallback_work: u64 = fallback
        .iter()
        .map(|&job| job_work(&shared.programs.uses, job, classify_job(&shared.programs, job).estimated_spirv_words))
        .sum();
    shared.counts.work_total.fetch_add(fallback_work, Ordering::Relaxed);
    for job in fallback {
        run_serial(job);
    }
    join_hits(&shared, &updates, &mut note, &mut progress);
    progress(&shared.progress());
    drop(building);
    let _finalize = span_us("prep.finalize_us");
    let retained = vk.keeps_objects() && !shared.counts.store_failed.load(Ordering::Relaxed);
    let descriptors = (retained && !shared.counts.wants_retry()).then_some(vk.ctx.host().descriptors());
    let complete = !first_uses_only && report.unplanned.is_none();
    if complete && let Err(why) = first_use::keep_stamp(cache, COMPLETE, &stamp, descriptors) {
        note(&format!("{COMPLETE}: {why}; the next run rechecks the catalog"));
    }
    conclude(&mut report, vk, &shared.counts, &mut note);
    let builds = std::mem::take(&mut *shared.builds());
    let mut listed = HashSet::new();
    let mut kept = Vec::new();
    let mut carried = HashMap::new();
    let mut covered_keys = Vec::new();
    let own_key = |k, counted| prepare(&shared.programs, Job::Compute(k, counted)).ok()?.key();
    for (u, job) in shared.programs.uses.iter().zip(&use_jobs) {
        let Some((key, built_as)) = job.and_then(|job| builds.journal_key(own_key, job)) else {
            report.first_uses_dropped += 1;
            continue;
        };
        if !smart && key != u.key && !history.contains_key(&key) && let Some(&past) = history.get(&u.key) {
            carried.entry(key).or_insert(past).merge(past);
        }
        if !listed.insert(key) {
            report.first_uses_folded += 1;
            continue;
        }
        if key != u.key {
            report.first_uses_rekeyed += 1;
        }
        let covered = builds.built.get(&built_as) == Some(&true);
        let slot = &mut report.first_uses_by_kind[usize::from(u.kind.min(2))];
        slot.0 += 1;
        if covered {
            slot.1 += 1;
            report.first_uses_covered += 1;
            covered_keys.push(key);
        }
        kept.push(Use { key, ..*u });
    }
    report.first_uses = kept.len();
    if !shared.programs.db.intact(game) {
        return Err("shader archive could not be read consistently; keeping the previous journal".into());
    }
    shared.guard.state.record([FINISHED]);
    if smart {
        if let Err(why) = first_use::keep_stamp(cache, smart::ESSENTIAL, &stamp, descriptors) {
            note(&format!("essential coverage not saved: {why}"));
        }
    } else if !beside {
        match first_use::rewrite_uses(cache, &kept, &use_snapshot, &stamp, descriptors) {
            Ok(true) => {
                if let Some(catalog) = vk.object_store.catalog.as_ref().filter(|_| vk.keeps_objects()) {
                    catalog.carry_history(&carried);
                }
            }
            Ok(false) => note(
                "the first-use journal changed while precompiling; its rekey was skipped and will be done on a later run",
            ),
            Err(why) => {
                note(&format!(
                    "the first-use journal could not be rewritten with the current keys: {why}"
                ));
            }
        }
        match first_use::new_since_last_precompile(&covered_keys) {
            Ok(new) => report.first_uses_new = new,
            Err(why) => note(&format!(
                "the list of the first uses this precompile built was not kept: {why}"
            )),
        }
    }
    let mut slowest_builds = std::mem::replace(
        &mut *shared.slowest.lock().unwrap_or_else(|e| e.into_inner()),
        SlowestTracker::new(0),
    )
    .into_sorted_desc();
    let shapes = Arc::new(Mutex::new((0..slowest_builds.len()).map(|_| None).collect::<Vec<_>>()));
    let mut next = 0;
    while next < slowest_builds.len() {
        shared.adjust_width();
        let width = (*shared.width.lock().unwrap_or_else(|e| e.into_inner())).max(1);
        let batch = next..(next + width).min(slowest_builds.len());
        for i in batch.clone() {
            let (one, shapes, job) = (Arc::clone(&shared), Arc::clone(&shapes), slowest_builds[i].job);
            compiler::submit(move || {
                let shape = exact_spirv_shape(&one.programs, job);
                shapes.lock().unwrap_or_else(|e| e.into_inner())[i] = shape;
            });
        }
        compiler::drain_pool();
        next = batch.end;
    }
    let shapes = std::mem::take(&mut *shapes.lock().unwrap_or_else(|e| e.into_inner()));
    for (entry, shape) in slowest_builds.iter_mut().zip(shapes) {
        entry.shape = shape;
    }
    let summary = format_slowest_summary(
        &slowest_builds,
        shared.heavy_jobs,
        shared.heavy_permits,
    );
    tracing::info!("{summary}");
    note(&summary);
    report.slowest = slowest_builds
        .into_iter()
        .map(|entry| (entry.duration, shared.programs.describe(entry.job)))
        .collect();
    if beside {
        report.poisoned = poisoned;
        report.wall = t0.elapsed();
        return Ok(report);
    }
    keep_text(POISONED, poisoned.iter().map(|p| format!("{}\n", line(p))).collect());
    keep_text(REFUSED_FILE, shared.guard.refused.iter().chain(&builds.refused).map(|r| format!("shaders: {}\n", r.line)).collect());
    report.poisoned = poisoned;
    report.wall = t0.elapsed();
    Ok(report)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Alone {
    pub index: usize,
    pub counted: bool,
    pub guess: Option<u8>,
    /// The other programs of a merge built as one with `index` (`compute:A+B+C`).
    pub merged_with: Vec<usize>,
}

impl std::str::FromStr for Alone {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        let wrong = || {
            format!(
                "{s}: expected compute:INDEX, compute:INDEX:counted, compute:INDEX:guess=0..{} or compute:INDEX+INDEX[+...] for a merge",
                GUESSED_ROOTS.len() - 1
            )
        };
        let mut parts = s.split(':');
        if parts.next() != Some("compute") {
            return Err(wrong());
        }
        let indices: Vec<usize> = parts.next().ok_or_else(wrong)?.split('+').map(|i| i.parse().ok()).collect::<Option<_>>().ok_or_else(wrong)?;
        let mut alone = Alone { index: indices[0], counted: false, guess: None, merged_with: indices[1..].to_vec() };
        match parts.next() {
            None => {}
            Some("counted") => alone.counted = true,
            Some(g) => {
                let g: u8 = g.strip_prefix("guess=").and_then(|g| g.parse().ok()).ok_or_else(wrong)?;
                if usize::from(g) >= GUESSED_ROOTS.len() {
                    return Err(wrong());
                }
                alone.guess = Some(g);
            }
        }
        if parts.next().is_some() || (alone.guess.is_some() && !alone.merged_with.is_empty()) {
            return Err(wrong());
        }
        Ok(alone)
    }
}

/// `which`'s programs built as one merged program, as a precompile builds a group: each with its
/// recorded root, refused as the precompile refuses a merge.
/// `spirv` keeps the merged module, translated again once the build's memory is noted.
fn alone_merged(db: Shipped, which: &Alone, spirv: Option<&Path>, mut note: impl FnMut(&str)) -> Result<(), String> {
    let programs = Programs::bare(db);
    let indices: Vec<usize> = std::iter::once(which.index).chain(which.merged_with.iter().copied()).collect();
    let members: Vec<NativeProgram> = indices
        .iter()
        .map(|&k| shipped_compute(&programs, k).ok_or_else(|| format!("compute pipeline {k} of shaders.rpf has no recorded root or is refused before translation")))
        .collect::<Result<_, _>>()?;
    let refs: Vec<&NativeProgram> = members.iter().collect();
    note(&format!("alone: compute pipelines {indices:?} merged"));
    note(&resident_line("opened the device and shaders.rpf", resident_since_last()));
    let started = Instant::now();
    let (built, refusal) = pipeline::build_merged_compute(&refs, which.counted);
    note(&format!(
        "alone: merged {} in {:.1}s{}",
        match built {
            Built::Compiled => "compiled",
            Built::Cached => "served by the driver's cache",
            Built::Failed => "failed",
        },
        started.elapsed().as_secs_f64(),
        refusal.map_or(String::new(), |r| format!(" ({:?})", r.why))
    ));
    note(&resident_line("pipeline destroyed", resident_since_last()));
    let not_built = matches!(built, Built::Failed).then(|| format!("the merge of compute pipelines {indices:?} was not built"));
    if let Some(path) = spirv {
        let mut words = None;
        pipeline::merged_compute_translation(&refs, which.counted, &mut |_, _, translate| words = Some(translate().1));
        // A merge the driver refused still has a module worth keeping; one with no module was
        // refused before translation, and that refusal is the error to give.
        let Some(words) = words else {
            return Err(not_built.unwrap_or_else(|| format!("the merge of compute pipelines {indices:?} has no module to keep")));
        };
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        note(&format!("alone: kept the merged module, {} SPIR-V words, in {}", words.len(), path.display()));
    }
    not_built.map_or(Ok(()), Err)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Resident {
    now: u64,
    peak: u64,
}

fn parse_resident(status: &str) -> Option<Resident> {
    Some(Resident {
        now: status_bytes(status, "VmRSS:")?,
        peak: status_bytes(status, "VmHWM:")?,
    })
}

fn resident_since_last() -> Option<Resident> {
    let r = std::fs::read_to_string("/proc/self/status").ok().and_then(|s| parse_resident(&s));
    let _ = std::fs::write("/proc/self/clear_refs", "5");
    r
}

fn resident_line(point: &str, r: Option<Resident>) -> String {
    match r {
        Some(r) => format!("alone: {point}: rss {} MiB, peak since the line before {} MiB", r.now >> 20, r.peak >> 20),
        None => format!("alone: {point}: /proc/self/status gives no VmRSS or VmHWM"),
    }
}

pub fn probe(game: &Path, compute: Option<u32>) -> Result<(Option<String>, u64, u64, bool), String> {
    let start = Instant::now();
    super::backend::get().ok_or("no Vulkan device")?;
    let Some(index) = compute else {
        return Ok((None, start.elapsed().as_micros() as u64, resident_since_last().map_or(0, |r| r.peak), false));
    };
    let mut sample = None;
    alone_measured(game, format!("compute:{index}").parse::<Alone>()?, None, |_| {}, |hash, micros, cached| {
        sample = Some((Some(hash), micros, resident_since_last().map_or(0, |r| r.peak), cached));
    })?;
    sample.ok_or_else(|| "no pipeline measurement".into())
}

pub fn alone(game: &Path, which: Alone, spirv: Option<&Path>, note: impl FnMut(&str)) -> Result<(), String> {
    alone_measured(game, which, spirv, note, |_, _, _| {})
}

fn alone_measured(game: &Path, which: Alone, spirv: Option<&Path>, mut note: impl FnMut(&str), measured: impl FnOnce(String, u64, bool)) -> Result<(), String> {
    super::compiler::set_pool_workers(1);
    super::backend::get().ok_or("no Vulkan device")?;
    if crate::host_rt::probe() {
        note(if crate::host_rt::ray_tracing_loaded() {
            "ray tracing: the host's acceleration structures, every walk a ray query"
        } else {
            "ray tracing: unloaded, ray queries forced to miss"
        });
    }
    let db = Shipped::open(game)?;
    if !which.merged_with.is_empty() {
        return alone_merged(db, &which, spirv, note);
    }
    if which.index >= db.compute_count() {
        return Err(format!("shaders.rpf has {} compute pipelines, no {}", db.compute_count(), which.index));
    }
    let e = db.compute(which.index)?;
    let flags = match which.guess {
        Some(g) => GUESSED_ROOTS.get(usize::from(g)).copied(),
        None => match first_use::roots().get(&e.source()) {
            Some(flags) => *flags,
            None => {
                return Err(format!(
                    "compute pipeline {} of shaders.rpf has no root signature in native-roots.bin: a precompile builds it with guessed flags, compute:{}:guess=0..{} asks for one of them",
                    which.index,
                    which.index,
                    GUESSED_ROOTS.len() - 1
                ));
            }
        },
    };
    let cs = prepare_compute(&e, flags)
        .map_err(|why| format!("compute pipeline {} of shaders.rpf is refused before translation: {why}", which.index))?;
    let job = match which.guess {
        Some(g) => Job::ComputeGuess(which.index, g),
        None => Job::Compute(which.index, which.counted),
    };
    note(&format!(
        "alone: {}, root flags {}",
        describe(&[], &HashMap::new(), job),
        flags.map_or("none".to_string(), |f| format!("{f:#x}"))
    ));
    note(&resident_line("opened the device and shaders.rpf", resident_since_last()));
    let started = Instant::now();
    let mut stage = started;
    let mut kept = Ok(());
    let (built, _) = pipeline::build_shipped_compute_seen(&cs, which.counted, &mut |step| {
        let point = match step {
            pipeline::ComputeStep::Translating => "before translation".to_string(),
            pipeline::ComputeStep::Translated(words) => {
                if let Some(path) = spirv {
                    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                    kept = std::fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()));
                }
                format!("after translation, {} SPIR-V words in {:.1}s", words.len(), stage.elapsed().as_secs_f64())
            }
            pipeline::ComputeStep::Untranslated(why) => {
                format!("after translation, which made no SPIR-V in {:.1}s ({why})", stage.elapsed().as_secs_f64())
            }
            pipeline::ComputeStep::Created(Ok(())) => format!("after pipeline creation, {:.1}s", stage.elapsed().as_secs_f64()),
            pipeline::ComputeStep::Created(Err(why)) => {
                format!("after pipeline creation, refused in {:.1}s ({why})", stage.elapsed().as_secs_f64())
            }
        };
        note(&resident_line(&point, resident_since_last()));
        stage = Instant::now();
    });
    let micros = started.elapsed().as_micros() as u64;
    measured(blake3::hash(e.code).to_hex().to_string(), micros, matches!(built, Built::Cached));
    note(&format!("alone: {} in {:.1}s", match built {
        Built::Compiled => "compiled",
        Built::Cached => "served by the driver's cache from a module identifier: nothing was translated or compiled",
        Built::Failed => "failed",
    }, micros as f64 / 1e6));
    note(&resident_line("pipeline destroyed", resident_since_last()));
    kept?;
    if matches!(built, Built::Failed) {
        return Err(format!("compute pipeline {} of shaders.rpf was not built", which.index));
    }
    if let Some(path) = spirv.filter(|p| !p.exists()) {
        return Err(format!("{}: nothing was translated, so no SPIR-V is written", path.display()));
    }
    Ok(())
}

pub fn export_corpus(game: &Path, out: &Path) -> Result<(usize, usize, usize), String> {
    super::shipped::export(game, out)
}

pub fn export_containers(
    game: &Path,
    out: &Path,
    compute: &[usize],
    graphics: &[usize],
) -> Result<Vec<(String, Option<String>)>, String> {
    super::shipped::export_containers(game, out, compute, graphics)
}

pub fn translation_requests(
    game: &Path,
    first_uses_only: bool,
    mut visit: impl FnMut(usize, [u8; 32], &dyn Fn() -> (Duration, Vec<u32>)),
) -> Result<usize, String> {
    translation_requests_named(game, first_uses_only, |place, _, key, translate| visit(place, key, translate))
}

fn stable_job_id(uses: &[Use], job: Job) -> String {
    match job {
        Job::Bvh(k) => format!("bvh:{}:counted={}", BVH[k].0, BVH[k].1),
        Job::Graphics(k) => format!("shipped:graphics:{k}"),
        Job::Material(source, masked) => format!("{}:material:masked={masked}", stable_job_id(uses, source.plain())),
        Job::Files(k, 0) => format!("files:{k}"),
        Job::Files(k, drawn) => format!("files:{k}:drawn={drawn}"),
        Job::Pair(i, 0) => format!("pair:{i}"),
        Job::Pair(i, drawn) => format!("pair:{i}:drawn={drawn}"),
        Job::Compute(k, false) => format!("shipped:compute:{k}"),
        Job::Compute(k, true) => format!("shipped:compute:{k}:counted"),
        Job::Merged(k, false) => format!("shipped:merged:{k}"),
        Job::Merged(k, true) => format!("shipped:merged:{k}:counted"),
        Job::ComputeGuess(k, g) => format!(
            "shipped:compute:{k}:guess={:#x}",
            GUESSED_ROOTS.get(usize::from(g)).copied().unwrap_or(0)
        ),
        Job::Shadow(i) => format!("{}:shadow", stable_job_id(uses, Job::Use(i))),
        Job::Table(i) => format!("{}:table", stable_job_id(uses, Job::Use(i))),
        Job::Use(i) => match uses.get(i) {
            Some(u) => {
                let kind = match u.kind {
                    first_use::COMPUTE => "compute",
                    first_use::COUNTED => "counted",
                    _ => "graphics",
                };
                let origin = u.origin.unwrap_or([0; 32]);
                let mut h = blake3::Hasher::new();
                for c in u.targets.colors {
                    h.update(&c.to_le_bytes());
                }
                h.update(&[
                    u.targets.count,
                    u8::from(u.targets.masked),
                    u8::from(u.targets.rect),
                    u8::from(u.targets.mesh_statistics),
                ]);
                for v in [
                    u.targets.depth,
                    u.targets.stencil,
                    u.targets.samples,
                    u.targets.topology_type,
                ] {
                    h.update(&v.to_le_bytes());
                }
                let th = h.finalize();
                format!("use:{kind}:{}:{}", hex(&origin), &th.to_hex()[..16])
            }
            None => format!("use:missing:{i}"),
        },
    }
}

pub struct Named<'a> {
    pub what: &'a str,
    pub stable_id: &'a str,
    pub stage: &'static str,
    pub native: Option<(usize, bool, [u8; 32])>,
}

pub fn translation_requests_named(
    game: &Path,
    first_uses_only: bool,
    mut visit: impl FnMut(usize, &Named, [u8; 32], &dyn Fn() -> (Duration, Vec<u32>)),
) -> Result<usize, String> {
    let db = Shipped::open(game)?;
    let (uses, _, _) = first_use::uses();
    let (mut programs, _) = Programs::open(db, uses)?;
    if translation_target().nvidia_shapes {
        programs.bvh = bvh_programs(&read_bvh(game));
    }
    let (mut jobs, _, _) = plan_jobs(&programs, first_uses_only);
    if !first_uses_only {
        // As the precompile does: without the file jobs where planning them fails, and saying so.
        match planned_from_files(&mut programs, game, &Guard::default(), HashSet::new(), |_| {}) {
            Ok(more) => jobs.extend(more),
            Err(why) => eprintln!("{}", unplanned_text(&why)),
        }
    }
    let mut made = HashSet::new();
    for (place, &job) in jobs.iter().enumerate() {
        let Ok(ready) = prepare(&programs, job) else {
            continue;
        };
        if ready.key().is_some_and(|key| !made.insert(key)) {
            continue;
        }
        let what = programs.describe(job);
        visit_named(&programs, job, &ready, &what, &mut |named: &Named, key: [u8; 32], translate: &dyn Fn() -> (Duration, Vec<u32>)| {
            visit(place, named, key, translate)
        });
    }
    Ok(jobs.len())
}

type EachNamed<'a> = dyn FnMut(&Named, [u8; 32], &dyn Fn() -> (Duration, Vec<u32>)) + 'a;

fn visit_named(programs: &Programs, job: Job, ready: &Ready, what: &str, visit: &mut EachNamed<'_>) {
    let stable_id = stable_job_id(&programs.uses, job);
    let native = match ready {
        Ready::Compute(cs, _) => Some((cs.code.len(), cs.wave64, *blake3::hash(&cs.code).as_bytes())),
        _ => None,
    };
    ready.translations(&mut |stage: &'static str, key: [u8; 32], translate: &dyn Fn() -> (Duration, Vec<u32>)| {
        visit(&Named { what, stable_id: &stable_id, stage, native }, key, translate)
    });
}

/// The stages of the graphics and compute pipelines of `shaders.rpf` asked for by index, each under its own
/// name: none of [`translation_requests_named`]'s merging of pipelines that share a source or a key, which
/// would hand a pipeline to the journal's first use of it or to a lower index. A compute pipeline needs its
/// root flags from the journal, as the catalogue walk does. What could not be prepared, by name and why.
pub fn translation_requests_asked(
    game: &Path,
    graphics: &[usize],
    compute: &[usize],
    mut visit: impl FnMut(&Named, [u8; 32], &dyn Fn() -> (Duration, Vec<u32>)),
) -> Result<Vec<(String, &'static str)>, String> {
    let programs = Programs::bare(Shipped::open(game)?);
    let jobs = graphics.iter().map(|&k| Job::Graphics(k)).chain(compute.iter().map(|&k| Job::Compute(k, false)));
    let mut unprepared = Vec::new();
    for job in jobs {
        let what = programs.describe(job);
        if let Job::Compute(k, _) = job
            && !programs.db.compute(k).is_ok_and(|e| programs.roots.contains_key(&e.source()))
        {
            unprepared.push((what, "not in shaders.rpf, or no root flags for it in the journal"));
            continue;
        }
        let ready = match prepare(&programs, job) {
            Ok(ready) => ready,
            Err(skip) => {
                unprepared.push((what, match skip {
                    Skip::Refused => "refused, or not in shaders.rpf",
                    Skip::UnknownTargets => "its render targets are not declared",
                    Skip::OtherStages => "it has stages that are not translated",
                    Skip::WrongGuess | Skip::Unreplayable => "not prepared",
                }));
                continue;
            }
        };
        visit_named(&programs, job, &ready, &what, &mut visit);
    }
    Ok(unprepared)
}

pub fn translation_target() -> pengvin_shader::Target {
    super::backend::shader_target()
}

pub fn translate_for(target: pengvin_shader::Target) {
    super::backend::translate_for(target);
}

pub fn named_target(name: &str) -> Option<pengvin_shader::Target> {
    match name {
        "native" => Some(pengvin_shader::Target { fragment_barycentric: false, ..pengvin_shader::Target::default() }),
        "nvidia" => Some(crate::vk::host::nvidia_target()),
        "nvidia-partial-ftz" => {
            let mut target = crate::vk::host::nvidia_target();
            target.partial_hw_f32_flush = true;
            Some(target)
        }
        _ => None,
    }
}

pub fn visit_shipped_shaders(
    game: &Path,
    prefix: &str,
    visit: impl FnMut(&str, Result<pengvin_shader::Container<'_>, String>),
) -> Result<(), String> {
    super::shipped::visit_named_containers(game, prefix, visit)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum RankKind {
    Compute,
    Graphics,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RankRoot {
    /// In native-roots.bin, with the flags it holds (none when the program has no root signature).
    Recorded(Option<u32>),
    /// Not in native-roots.bin: the precompile builds it once per `GUESSED_ROOTS` entry.
    Guessed,
    /// A graphics program.
    None,
    /// shaders.rpf's entry does not read, so the precompile builds nothing for it.
    Unreadable,
}

/// What `pengvin shaders rank --translate` made of a row's program.
#[derive(Clone, Debug, PartialEq, Eq)]
enum RankSpirv {
    Words { words: usize, ms: u64 },
    Refused(String),
    /// A graphics or unreadable row: nothing is translated.
    Skipped,
}

/// One program of shaders.rpf as `pengvin shaders rank` lists it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankRow {
    kind: RankKind,
    index: usize,
    /// Compute: the program and 0. Graphics: the geometry (primitive or vertex) and pixel stages.
    code_bytes: [usize; 2],
    primitive: bool,
    /// Graphics: the pixel stage's, `None` without one.
    wave64: Option<bool>,
    estimate: JobComplexity,
    /// The bounded (NVIDIA) scheduler's weight and memory bucket.
    scheduler: (usize, u8),
    /// The precompile estimate's guess, which can make a job heavy: its scan of the code for the
    /// `s_barrier` DWORD, which a literal operand can match too.
    barrier_guess: bool,
    root: RankRoot,
    /// Jobs the precompile's pass over shaders.rpf makes for it: 0 for a later program with the
    /// same source as an earlier one.
    jobs: usize,
    hash: [u8; 4],
    /// With `--translate`, what the translation made; `None` without it.
    spirv: Option<RankSpirv>,
}

impl RankRow {
    /// A row for a program whose shaders.rpf entry has not been read yet.
    fn unread(kind: RankKind, index: usize, estimate: JobComplexity, meta: &JobMeta) -> Self {
        RankRow {
            kind,
            index,
            code_bytes: [0, 0],
            primitive: false,
            wave64: Some(true),
            estimate,
            scheduler: (meta.weight, meta.bucket),
            barrier_guess: false,
            root: RankRoot::Unreadable,
            jobs: 0,
            hash: [0; 4],
            spirv: None,
        }
    }

    fn translated_words(&self) -> Option<usize> {
        match self.spirv {
            Some(RankSpirv::Words { words, .. }) => Some(words),
            _ => None,
        }
    }
}

/// What the binary prints above the rows of [`rank_line`].
pub const RANK_HEADER: &str = "kind\tindex\tcode_bytes\tgeometry_bytes\tpixel_bytes\tgeometry\twave\testimated_words\tweight\tscheduler_weight\tbucket\tbarrier_guess\troot\tjobs\thash\talone";

/// The columns `--translate` adds after [`RANK_HEADER`]'s.
pub const RANK_TRANSLATED_COLUMNS: &str = "spirv_words\ttranslate_ms\trefusal";

/// The SPIR-V words compute 2689 came to on the card at main 0c7bf747, the smaller of the two pipelines that
/// needed 11 GB or more.
const RANK_MARK_WORDS: usize = 586_586;

/// Every compute and graphics program of shaders.rpf with what the precompile estimates for it
/// and what its scheduler makes of it, largest estimate first. Opens no device: the scheduler's
/// numbers are the bounded (NVIDIA) policy's, and the roots are what native-roots.bin holds.
pub fn rank(game: &Path) -> Result<Vec<RankRow>, String> {
    Ok(ranked(rank_rows(&Shipped::open(game)?)?, false))
}

/// [`rank`]'s rows in program order.
fn rank_rows(db: &Shipped) -> Result<Vec<RankRow>, String> {
    let buckets = crate::vk::host::CompilePolicy::bounded()
        .precompile_buckets
        .ok_or("the bounded compile policy has no precompile buckets")?;
    let roots = first_use::roots();
    // As `run` keys its jobs: a later program with an earlier one's source makes none.
    let (mut by_source, mut guessed) = (HashSet::new(), HashSet::new());
    let mut rows = Vec::with_capacity(db.compute_count() + db.graphics_count());
    for k in 0..db.compute_count() {
        let mut row = RankRow::unread(RankKind::Compute, k, estimate_compute(db, k), &compute_info(db, k, false, buckets));
        if let Ok(c) = db.compute(k) {
            let source = c.source();
            (row.root, row.jobs) = match roots.get(&source) {
                Some(&flags) => (RankRoot::Recorded(flags), usize::from(by_source.insert(source))),
                None if guessed.insert(source) => (RankRoot::Guessed, GUESSED_ROOTS.len()),
                None => (RankRoot::Guessed, 0),
            };
            row.code_bytes = [c.code.len(), 0];
            row.wave64 = Some(compute_wave64(c.packet));
            row.barrier_guess = compiler::gfx10_has_barrier(c.code);
            row.hash = short_hash(&[c.code]);
        }
        rows.push(row);
    }
    for k in 0..db.graphics_count() {
        let mut row = RankRow::unread(RankKind::Graphics, k, estimate_graphics(db, k), &graphics_info(db, k, buckets, None));
        if let Ok(g) = db.graphics(k) {
            let geom = g.primitive.or(g.vertex).map_or(&[][..], |(c, _)| c);
            let pixel = g.pixel.map_or(&[][..], |(c, _)| c);
            row.root = RankRoot::None;
            row.jobs = usize::from(by_source.insert(g.source()));
            row.code_bytes = [geom.len(), pixel.len()];
            row.primitive = g.primitive.is_some();
            row.wave64 = g.pixel.is_some().then(|| pixel_wave64(&g));
            row.barrier_guess = graphics_has_barrier(&g);
            row.hash = short_hash(&[geom, pixel]);
        }
        rows.push(row);
    }
    Ok(rows)
}

/// [`rank`] with every readable compute program translated, as `pengvin shaders rank
/// --translate` lists it.
pub struct RankTranslated {
    pub rows: Vec<RankRow>,
    pub threads: usize,
    pub wall: Duration,
    /// The [`named_target`] the programs were translated for.
    pub target: String,
}

/// A second mark just below compute 1522's 1,698,795 words on the card, the smaller of the two
/// that took over 100 s to compile.
const RANK_LARGE_WORDS: usize = 1_500_000;

/// [`rank`], with each readable compute program translated as a precompile translates it (its
/// recorded root, `GUESSED_ROOTS[0]` for a guessed one, uncounted) on every core, and the compute
/// rows ordered by the SPIR-V words they came to. The translation is for [`named_target`]
/// `target`, pinned with [`translate_for`], so the process never opens the Vulkan device; it is
/// called once, before anything else asks for the device. Words differ by target: on the RTX 4060
/// Ti only `nvidia` gives the card's. `note` hears a line of progress about every five seconds.
pub fn rank_translated(game: &Path, target: &str, mut note: impl FnMut(&str)) -> Result<RankTranslated, String> {
    let started = Instant::now();
    translate_for(named_target(target).ok_or_else(|| format!("no target named {target}"))?);
    let db = Shipped::open(game)?;
    let mut rows = rank_rows(&db)?;
    let mut todo = Vec::new();
    for (at, row) in rows.iter_mut().enumerate() {
        let flags = match (row.kind, row.root) {
            (RankKind::Compute, RankRoot::Recorded(flags)) => flags,
            (RankKind::Compute, RankRoot::Guessed) => Some(GUESSED_ROOTS[0]),
            _ => {
                row.spirv = Some(RankSpirv::Skipped);
                continue;
            }
        };
        todo.push((at, row.index, flags));
    }
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(todo.len()).max(1);
    on_workers(
        threads,
        todo.len(),
        |i| rank_translate(&db, todo[i].1, todo[i].2),
        |i, spirv| rows[todo[i].0].spirv = Some(spirv),
        |done| note(&format!("rank: translated {done}/{}", todo.len())),
    );
    Ok(RankTranslated {
        rows: ranked(rows, true),
        threads,
        wall: started.elapsed(),
        target: target.to_string(),
    })
}

/// The near-identical compute groups a precompile builds as one, each translated for
/// [`named_target`] `target` as its programs alone and merged, without the Vulkan device
/// ([`translate_for`]). One line per group: its compute indices, the programs' words, the merged
/// program's words or why it was refused.
pub fn merges(game: &Path, target: &str, mut note: impl FnMut(&str)) -> Result<Vec<String>, String> {
    translate_for(named_target(target).ok_or_else(|| format!("no target named {target}"))?);
    let programs = Programs::bare(Shipped::open(game)?);
    let (_, compute) = sources(&programs.db)?;
    let jobs: Vec<Job> = compute
        .iter()
        .enumerate()
        .filter(|(_, s)| s.as_ref().is_ok_and(|s| programs.roots.contains_key(s)))
        .map(|(k, _)| Job::Compute(k, false))
        .collect();
    let before = jobs.len();
    let mut groups: Vec<Vec<usize>> = near_identical_groups(&programs, &jobs).into_values().collect();
    groups.sort();
    note(&format!("{before} compute programs with a recorded root; {} groups hold {}", groups.len(), groups.iter().map(Vec::len).sum::<usize>()));
    let words = |translate: &mut dyn FnMut(&mut pipeline::EachTranslation<'_>)| {
        let mut total = 0;
        translate(&mut |_, _, t| total += t().1.len());
        total
    };
    let line = |g: &Vec<usize>| -> String {
        let members: Vec<NativeProgram> = g.iter().filter_map(|&k| shipped_compute(&programs, k)).collect();
        let refs: Vec<&NativeProgram> = members.iter().collect();
        let alone: usize = refs.iter().map(|cs| words(&mut |v| pipeline::compute_translation(cs, false, v))).sum();
        let merged = words(&mut |v| pipeline::merged_compute_translation(&refs, false, v));
        let names: Vec<String> = g.iter().map(usize::to_string).collect();
        format!("{}\t{alone}\t{}", names.join(","), if merged == 0 { "refused".to_string() } else { merged.to_string() })
    };
    let mut lines = vec![String::new(); groups.len()];
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(groups.len()).max(1);
    let made = |k: usize| {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| line(&groups[k]))).unwrap_or_else(|_| format!("{:?}\tpanicked", groups[k]))
    };
    on_workers(threads, groups.len(), made, |k, text| lines[k] = text, |_| {});
    Ok(lines)
}

/// Compute program `k` of `db` with root flags `flags`, translated as the precompile does.
fn rank_translate(db: &Shipped, k: usize, flags: Option<u32>) -> RankSpirv {
    let tried = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let e = db.compute(k)?;
        let cs = prepare_compute(&e, flags)
            .map_err(|why| format!("refused before translation: {why}"))?;
        let started = Instant::now();
        let words = pipeline::translate_shipped_compute(&cs, false)?.len();
        Ok::<_, String>((words, started.elapsed()))
    }));
    match tried {
        Ok(Ok((words, took))) => RankSpirv::Words { words, ms: took.as_millis() as u64 },
        Ok(Err(why)) => RankSpirv::Refused(why),
        Err(panic) => RankSpirv::Refused(format!("the translation panicked: {}", panic_text(&*panic))),
    }
}

/// The lines the binary prints to stderr after [`rank_totals`]' with `--translate`.
pub fn rank_translated_totals(t: &RankTranslated) -> Vec<String> {
    let compute = || t.rows.iter().filter(|r| r.kind == RankKind::Compute && r.jobs > 0);
    let shared = t
        .rows
        .iter()
        .filter(|r| r.kind == RankKind::Compute && r.jobs == 0)
        .filter(|r| matches!(r.spirv, Some(RankSpirv::Words { .. } | RankSpirv::Refused(_))))
        .count();
    let words: Vec<usize> = compute().filter_map(RankRow::translated_words).collect();
    let refused = compute().filter(|r| matches!(r.spirv, Some(RankSpirv::Refused(_)))).count();
    let at_least = |n: usize| words.iter().filter(|&&w| w >= n).count();
    vec![
        format!(
            "rank: translated {} compute programs for the {} target, {refused} refused, {} SPIR-V words in all ({shared} more with an earlier one's source not counted), in {:.1}s on {} threads",
            words.len(),
            t.target,
            words.iter().sum::<usize>(),
            t.wall.as_secs_f64(),
            t.threads
        ),
        format!(
            "rank: translated to at least {RANK_MARK_WORDS} words: {}; to at least {RANK_LARGE_WORDS}: {}",
            at_least(RANK_MARK_WORDS),
            at_least(RANK_LARGE_WORDS)
        ),
    ]
}

fn short_hash(parts: &[&[u8]]) -> [u8; 4] {
    let mut h = blake3::Hasher::new();
    for p in parts {
        h.update(&(p.len() as u64).to_le_bytes());
        h.update(p);
    }
    h.finalize().as_bytes()[..4].try_into().unwrap()
}

/// One row of `pengvin shaders rank`, tab-separated as [`RANK_HEADER`] names the columns.
pub fn rank_line(row: &RankRow) -> String {
    let [first, second] = row.code_bytes;
    let (code, geometry_bytes, pixel_bytes, geometry) = match row.kind {
        RankKind::Compute => (first.to_string(), "-".to_string(), "-".to_string(), "-"),
        RankKind::Graphics => (
            (first + second).to_string(),
            first.to_string(),
            second.to_string(),
            if row.root == RankRoot::Unreadable {
                "-"
            } else if row.primitive {
                "primitive"
            } else if first > 0 {
                "vertex"
            } else {
                "none"
            },
        ),
    };
    let root = match row.root {
        RankRoot::Recorded(Some(flags)) => format!("recorded {flags:#x}"),
        RankRoot::Recorded(None) => "recorded none".to_string(),
        RankRoot::Guessed => "guessed".to_string(),
        RankRoot::None => "-".to_string(),
        RankRoot::Unreadable => "unreadable".to_string(),
    };
    let alone = match row.root {
        RankRoot::Recorded(_) => format!("compute:{}", row.index),
        RankRoot::Guessed => format!("compute:{}:guess=0", row.index),
        RankRoot::None | RankRoot::Unreadable => "-".to_string(),
    };
    let kind = match row.kind {
        RankKind::Compute => "compute",
        RankKind::Graphics => "graphics",
    };
    let weight = match row.estimate.weight {
        JobWeight::Heavy => "heavy",
        JobWeight::Normal => "normal",
    };
    let read = row.root != RankRoot::Unreadable;
    let wave = match (read, row.wave64) {
        (false, _) | (true, None) => "-",
        (true, Some(true)) => "64",
        (true, Some(false)) => "32",
    };
    let hash = if read { hex(&row.hash) } else { "-".to_string() };
    let spirv = row.spirv.as_ref().map(|s| match s {
        RankSpirv::Words { words, ms } => [words.to_string(), ms.to_string(), "-".to_string()],
        RankSpirv::Refused(why) => ["-".to_string(), "-".to_string(), why.split_whitespace().collect::<Vec<_>>().join(" ")],
        RankSpirv::Skipped => ["-", "-", "-"].map(str::to_string),
    });
    [
        kind.to_string(),
        row.index.to_string(),
        code,
        geometry_bytes,
        pixel_bytes,
        geometry.to_string(),
        wave.to_string(),
        row.estimate.estimated_spirv_words.to_string(),
        weight.to_string(),
        row.scheduler.0.to_string(),
        row.scheduler.1.to_string(),
        (if row.barrier_guess { "yes" } else { "no" }).to_string(),
        root,
        row.jobs.to_string(),
        hash,
        alone,
    ]
    .into_iter()
    .chain(spirv.into_iter().flatten())
    .collect::<Vec<_>>()
    .join("\t")
}

/// The lines the binary prints to stderr after the rows: totals per kind and per weight, and how
/// many rows reach [`RANK_MARK_WORDS`].
pub fn rank_totals(rows: &[RankRow]) -> Vec<String> {
    let mut lines = Vec::new();
    let split = |pick: &dyn Fn(&RankRow) -> bool| {
        let compute = rows.iter().filter(|r| r.kind == RankKind::Compute && pick(r)).count();
        let graphics = rows.iter().filter(|r| r.kind == RankKind::Graphics && pick(r)).count();
        format!("{} ({compute} compute, {graphics} graphics)", compute + graphics)
    };
    for (kind, name) in [(RankKind::Compute, "compute"), (RankKind::Graphics, "graphics")] {
        let of: Vec<&RankRow> = rows.iter().filter(|r| r.kind == kind).collect();
        let words: usize = of.iter().map(|r| r.estimate.estimated_spirv_words).sum();
        let jobs: usize = of.iter().map(|r| r.jobs).sum();
        let unreadable = of.iter().filter(|r| r.root == RankRoot::Unreadable).count();
        let mut line = format!("rank: {name}: {} programs, {jobs} base-pass jobs (first-use jobs not counted), {words} estimated words, {unreadable} unreadable", of.len());
        if kind == RankKind::Compute {
            let recorded = of.iter().filter(|r| matches!(r.root, RankRoot::Recorded(_))).count();
            let guessed = of.iter().filter(|r| r.root == RankRoot::Guessed).count();
            line += &format!(", {recorded} with a recorded root, {guessed} guessed");
            if recorded == 0 && guessed > 0 {
                line += " (no compute program matched a native-roots.bin record: the file is read from the shaders folder of paths.cache)";
            }
        }
        lines.push(line);
    }
    lines.push(format!("rank: heavy: {}", split(&|r| r.estimate.weight == JobWeight::Heavy)));
    lines.push(format!("rank: normal: {}", split(&|r| r.estimate.weight == JobWeight::Normal)));
    lines.push(format!(
        "rank: estimated at or above {RANK_MARK_WORDS} words (compute 2689's SPIR-V on the card at main 0c7bf747): {}",
        split(&|r| r.estimate.estimated_spirv_words >= RANK_MARK_WORDS)
    ));
    lines
}

/// Largest estimate first; with `translated`, the compute rows first by their SPIR-V words (a
/// refused or untranslated one after every translated one), then the graphics rows by estimate.
fn ranked(mut rows: Vec<RankRow>, translated: bool) -> Vec<RankRow> {
    if translated {
        rows.sort_by(|a, b| {
            a.kind
                .cmp(&b.kind)
                .then_with(|| match a.kind {
                    RankKind::Compute => b.translated_words().cmp(&a.translated_words()),
                    RankKind::Graphics => b.estimate.estimated_spirv_words.cmp(&a.estimate.estimated_spirv_words),
                })
                .then(a.index.cmp(&b.index))
        });
        return rows;
    }
    rows.sort_by(|a, b| {
        b.estimate
            .estimated_spirv_words
            .cmp(&a.estimate.estimated_spirv_words)
            .then(a.kind.cmp(&b.kind))
            .then(a.index.cmp(&b.index))
    });
    rows
}

/// The archive's named containers by the stage their program header names, and how many of each
/// the archive's stage metadata names by source hash (`outside_programs`' control). Of the ones it
/// does not, how many have their hash elsewhere in some stage's metadata, at a 4-byte offset, and
/// how many of the programs a first-use journal recorded outside the archive name one of them.
#[derive(Debug, Default)]
pub struct ContainerCensus {
    /// (program kind, containers, of them named by a stage's source hash, hash elsewhere in a meta)
    pub by_kind: Vec<(u16, usize, usize, usize)>,
    pub without_hash: usize,
    pub without_program: usize,
    /// Graphics entries whose stage metadata could not be read: their stages are not compared.
    pub unreadable_graphics: usize,
    /// Per journal folder: (programs recorded in its origins with readable shader hashes, of them
    /// naming an unmatched container, the journal's uses of those).
    pub journals: Vec<(usize, usize, usize)>,
    /// The commonest name prefixes (up to the first `_`) among unmatched containers.
    pub unmatched_names: Vec<(String, usize)>,
}

pub fn container_census(game: &Path, journals: &[&Path]) -> Result<ContainerCensus, String> {
    let db = Shipped::open(game)?;
    let (metas, unreadable_graphics) = stage_metas(&db);
    let stages: HashSet<[u8; 16]> = metas.iter().filter_map(|m| super::shipped::source_hash(m)).collect();
    let mut anywhere: HashSet<[u8; 16]> = HashSet::new();
    for m in &metas {
        for at in (0..m.len().saturating_sub(15)).step_by(4) {
            anywhere.insert(m[at..at + 16].try_into().unwrap());
        }
    }
    let mut out = ContainerCensus { unreadable_graphics, ..ContainerCensus::default() };
    let mut unmatched: HashSet<[u8; 16]> = HashSet::new();
    let mut kinds: HashMap<u16, (usize, usize, usize)> = HashMap::new();
    let mut names: HashMap<String, usize> = HashMap::new();
    super::shipped::visit_named_containers(game, "", |name, container| {
        let Ok(c) = container else { return };
        let Some(hash) = container_hash(&c) else {
            out.without_hash += 1;
            return;
        };
        let Some(kind) = pengvin_shader::dxbc::selected_native_part(&c)
            .and_then(|p| p.data.get(0..4))
            .map(|v| (u32::from_le_bytes(v.try_into().unwrap()) >> 16) as u16)
        else {
            out.without_program += 1;
            return;
        };
        let row = kinds.entry(kind).or_default();
        row.0 += 1;
        if stages.contains(&hash) {
            row.1 += 1;
        } else {
            unmatched.insert(hash);
            if anywhere.contains(&hash) {
                row.2 += 1;
            }
            let prefix = name.split('_').next().unwrap_or(name).to_owned();
            *names.entry(prefix).or_default() += 1;
        }
    })?;
    out.by_kind = kinds.into_iter().map(|(k, (n, m, e))| (k, n, m, e)).collect();
    out.by_kind.sort_unstable();
    out.unmatched_names = names.into_iter().collect();
    out.unmatched_names.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out.unmatched_names.truncate(15);
    for journal in journals {
        let mut naming: HashSet<[u8; 32]> = HashSet::new();
        let mut readable = 0;
        for (id, (_, payload)) in first_use::origin_records(journal) {
            let Some((hashes, _)) = pipeline::recorded_source_hashes(&payload) else { continue };
            readable += 1;
            if hashes.iter().any(|h| unmatched.contains(h)) {
                naming.insert(id);
            }
        }
        let (uses, _) = first_use::journals_in(journal);
        let used = uses.iter().filter(|u| u.origin.is_some_and(|o| naming.contains(&o))).count();
        out.journals.push((readable, naming.len(), used));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scheduler_releases_the_small_reserve_only_after_the_last_small_job_finishes() {
        let policy = crate::vk::host::CompilePolicy::bounded();
        let buckets = policy.precompile_buckets.unwrap();
        let memory = 6 << 30;
        let sem = HeavySemaphore::new(8);
        let admission = compiler::heavy_permits_for_step(memory, policy, 8);
        sem.set_admission(admission, || Some(0));
        let shared = Some(StageKey::Spirv([1; 32]));
        let sched = Scheduler::new(
            [
                (0, (2, shared)),
                (0, (2, None)),
                (0, (1, None)),
                (0, (1, None)),
                (0, (0, shared)),
            ].into_iter().map(|(tier, job @ (bucket, stage))| {
                let meta = JobMeta { weight: usize::from(bucket), bucket, stages: [stage, None, None] };
                let kind = match bucket {
                    0 => Kind::Unprobed,
                    1 => Kind::Heavy(1024 << 20),
                    _ => Kind::Heavy(2500 << 20),
                };
                (tier, job, meta, kind)
            }),
            buckets.bucket_mb,
            buckets.budget_mb(Some(memory), 8),
            buckets.budget_mb(Some(memory), 0),
        );
        let next = || sched.next(&mut sched.state.lock().unwrap(), &sem);
        let Next::Item(first) = next() else { panic!() };
        assert!(matches!(next(), Next::Wait));
        sched.finish(&first, true);

        let Next::Item(large) = next() else { panic!() };
        let Next::Item(mut probe) = next() else { panic!() };
        assert_eq!(probe.item.bucket, 0);
        sem.set_admission(admission, || Some(2 << 30));
        assert!(!sched.settle(&mut probe, Some(64 << 20), &sem));
        sem.set_admission(admission, || Some(0));
        let Next::Item(small) = next() else { panic!() };
        assert_eq!(small.item.bucket, 0);
        assert!(matches!(next(), Next::Wait));
        sched.finish(&small, true);

        sem.set_admission(admission, || Some(1 << 30));
        assert!(matches!(next(), Next::WaitForHeavy));
        sem.set_admission(admission, || Some(0));
        let Next::Item(medium) = next() else { panic!() };
        assert_eq!(medium.item.bucket, 1);
        assert!(matches!(next(), Next::Wait));
        sched.finish(&medium, true);
        sched.finish(&large, true);
    }

    #[test]
    fn a_launch_that_died_planning_the_file_jobs_leaves_them_out_of_the_step() {
        let stamp = [0; 32];
        let died = Died { code: 137 };
        let after = |records: &[u8]| {
            let mut state = fresh_state(&Past::default(), &stamp);
            state.extend_from_slice(records);
            let mut p = past(&state, &stamp);
            let mut notes = Vec::new();
            let ended = after_death(&mut p, &died, &|_| String::new(), &mut notes);
            (p, ended.is_ok(), notes.len())
        };
        // Died planning: nothing is poisoned, and the step goes on without those jobs.
        let (mut p, went_on, notes) = after(&[PLANNING]);
        assert!(went_on && p.unplanned && p.poisoned.is_empty());
        assert_eq!(notes, 1, "the run says what it leaves out");
        // The step's next launch (a restart, or after a checkpoint) reads that back.
        retain_completed(&mut p, None, true);
        let carried = past(&fresh_state(&p, &stamp), &stamp);
        assert!(carried.unplanned && !carried.planning);
        // A run after the step finished plans them again.
        p.finished = true;
        retain_completed(&mut p, None, true);
        assert!(!past(&fresh_state(&p, &stamp), &stamp).unplanned);
        // Died after planning, with no pipeline compiling: as before, nothing to skip.
        let (p, went_on, _) = after(&[PLANNING, PLANNED]);
        assert!(!went_on && !p.unplanned);
        // Died compiling one pipeline after planning: that pipeline is the one skipped.
        let key = [7; 32];
        let mut records = vec![PLANNING, PLANNED];
        records.extend_from_slice(&job_record(START, &key, Job::Files(3, 0)));
        let (p, went_on, _) = after(&records);
        assert!(went_on && !p.unplanned);
        assert_eq!(p.poisoned.iter().map(|x| x.key).collect::<Vec<_>>(), [key]);
        // A plan that fails or panics, or one not tried after such a death, leaves the jobs out
        // and the rest of the run standing.
        let job = Job::Pair(1, 0);
        type Plan = fn() -> Result<Vec<Job>, String>;
        let cases: [(&str, bool, Plan, bool); 4] = [
            ("planned", false, || Ok(vec![Job::Pair(1, 0)]), true),
            ("fails", false, || Err("unreadable".into()), false),
            ("panics", false, || panic!("a parser bug"), false),
            ("died before", true, || unreachable!("not planned again in this step"), false),
        ];
        for (case, died_planning, plan, planned) in cases {
            let got = planned_or_left_out(&Guard { unplanned: died_planning, ..Guard::default() }, plan);
            assert_eq!(got.as_deref().ok(), planned.then_some(&[job][..]), "{case}");
        }
    }
}
