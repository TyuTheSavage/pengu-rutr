use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use pengvin_probe::{Condvar, Mutex, MutexGuard};
use std::time::Duration;

type Job = Box<dyn FnOnce() + Send>;

#[derive(Default)]
struct Queues {
    urgent: VecDeque<Job>,
    ahead: VecDeque<Job>,
    making_ahead: usize,
    reaches: VecDeque<Job>,
    first: VecDeque<Job>,
    later: VecDeque<Job>,
    scans: VecDeque<Job>,
    scanning: usize,
    soon: VecDeque<Job>,
    following: VecDeque<Job>,
    specializations: VecDeque<Job>,
    specializing: usize,
    specialization_limit: usize,
    joining: usize,
    asking: usize,
    running: usize,
}

impl Queues {
    fn idle(&self) -> bool {
        self.running == 0
            && self.urgent.is_empty()
            && self.ahead.is_empty()
            && self.reaches.is_empty()
            && self.first.is_empty()
            && self.later.is_empty()
            && self.scans.is_empty()
            && self.soon.is_empty()
            && self.following.is_empty()
            && self.specializations.is_empty()
    }

    fn take(&mut self, place: Place) -> Option<(Job, Lane)> {
        if place != Place::Behind && let Some(job) = self.urgent.pop_front() {
            return Some((job, Lane::Urgent));
        }
        if place != Place::Behind && self.making_ahead < AHEAD_WORKERS && let Some(job) = self.ahead.pop_front() {
            self.making_ahead += 1;
            return Some((job, Lane::Ahead));
        }
        if let Some(job) = self.reaches.pop_front() {
            return Some((job, Lane::Reach));
        }
        if place == Place::Urgent {
            return None;
        }
        if let Some(job) = self.first.pop_front() {
            return Some((job, Lane::First));
        }
        if self.joining < soon_workers()
            && self.joining + self.specializing < soon_workers().max(self.specialization_limit)
            && let Some(job) = self.soon.pop_front()
        {
            self.joining += 1;
            return Some((job, Lane::Soon));
        }
        if self.specializing < self.specialization_limit
            && let Some(job) = self.following.pop_front()
        {
            self.specializing += 1;
            return Some((job, Lane::Follow));
        }
        if let Some(job) = self.later.pop_front() {
            return Some((job, Lane::Later));
        }
        if self.scanning < SCAN_WORKERS && let Some(job) = self.scans.pop_front() {
            self.scanning += 1;
            return Some((job, Lane::Scan));
        }
        if self.specializing >= self.specialization_limit {
            return None;
        }
        let job = self.specializations.pop_front()?;
        self.specializing += 1;
        Some((job, Lane::Specialize))
    }
}

const SCAN_WORKERS: usize = 2;
const URGENT_WORKERS: usize = 2;
const AHEAD_WORKERS: usize = URGENT_WORKERS - 1;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Place {
    Urgent,
    Behind,
    Any,
}

struct Pool {
    queue: Mutex<Queues>,
    asked: Condvar,
    ready: Condvar,
    idle: Condvar,
}

static POOL: OnceLock<Pool> = OnceLock::new();
static WORKERS: AtomicUsize = AtomicUsize::new(0);
static FULL_WIDTH: AtomicBool = AtomicBool::new(false);

const TITLE_PROCESSORS: usize = 0x3fff;

thread_local! {
    static STAGE: RefCell<Option<Arc<StagePriority>>> = const { RefCell::new(None) };
    static WORKER: Cell<bool> = const { Cell::new(false) };
    static FIRST_LANE: Cell<bool> = const { Cell::new(false) };
    static HEAVY_JOB: Cell<bool> = const { Cell::new(false) };
    static HEAVY_PERMIT_HELD: Cell<bool> = const { Cell::new(false) };
}

struct Tally {
    ahead_hits: AtomicU64,
    ahead_compiles: AtomicU64,
    urgent_hits: AtomicU64,
    urgent_compiles: AtomicU64,
    first_builds: AtomicU64,
    busy_us: AtomicU64,
    built_total: AtomicU64,
    compiled_total: AtomicU64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    pub(crate) ahead_hits: u64,
    pub(crate) ahead_compiles: u64,
    pub(crate) urgent_hits: u64,
    pub(crate) urgent_compiles: u64,
    pub(crate) first_builds: u64,
    pub(crate) queued: [usize; 3],
    pub(crate) window_ms: u64,
    pub(crate) busy_ms: u64,
    pub(crate) built_total: u64,
}

impl Tally {
    const fn new() -> Self {
        Tally {
            ahead_hits: AtomicU64::new(0),
            ahead_compiles: AtomicU64::new(0),
            urgent_hits: AtomicU64::new(0),
            urgent_compiles: AtomicU64::new(0),
            first_builds: AtomicU64::new(0),
            busy_us: AtomicU64::new(0),
            built_total: AtomicU64::new(0),
            compiled_total: AtomicU64::new(0),
        }
    }

    fn build(&self, ahead: bool, hit: bool, first_lane: bool) {
        let count = match (ahead, hit) {
            (true, true) => &self.ahead_hits,
            (true, false) => &self.ahead_compiles,
            (false, true) => &self.urgent_hits,
            (false, false) => &self.urgent_compiles,
        };
        count.fetch_add(1, Ordering::Relaxed);
        self.built_total.fetch_add(1, Ordering::Relaxed);
        if !hit {
            self.compiled_total.fetch_add(1, Ordering::Relaxed);
        }
        if first_lane {
            self.first_builds.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn busy(&self, took: Duration) {
        self.busy_us.fetch_add(took.as_micros() as u64, Ordering::Relaxed);
    }

    fn take(&self) -> Counts {
        Counts {
            ahead_hits: self.ahead_hits.swap(0, Ordering::Relaxed),
            ahead_compiles: self.ahead_compiles.swap(0, Ordering::Relaxed),
            urgent_hits: self.urgent_hits.swap(0, Ordering::Relaxed),
            urgent_compiles: self.urgent_compiles.swap(0, Ordering::Relaxed),
            first_builds: self.first_builds.swap(0, Ordering::Relaxed),
            queued: [0; 3],
            window_ms: 0,
            busy_ms: self.busy_us.swap(0, Ordering::Relaxed) / 1000,
            built_total: self.built_total.load(Ordering::Relaxed),
        }
    }
}

static TALLY: Tally = Tally::new();

pub fn building() -> (usize, u64) {
    let left = POOL.get().map_or(0, |pool| {
        let q = lock(pool);
        q.running + q.urgent.len() + q.first.len() + q.later.len() + q.scans.len() + q.soon.len() + q.following.len() + q.specializations.len()
    });
    (left, TALLY.built_total.load(Ordering::Relaxed))
}

pub fn compiled() -> u64 {
    TALLY.compiled_total.load(Ordering::Relaxed)
}

static STARTED_AT: OnceLock<std::time::Instant> = OnceLock::new();
static LAST_LOGGED_MS: AtomicU64 = AtomicU64::new(0);

const WINDOW_MS: u64 = 5_000;

fn window_due(now_ms: u64, last_ms: u64) -> bool {
    now_ms.saturating_sub(last_ms) >= WINDOW_MS
}

fn claim_window(last: &AtomicU64, now_ms: u64) -> Option<u64> {
    let prev = last.load(Ordering::Relaxed);
    if !window_due(now_ms, prev) {
        return None;
    }
    last.compare_exchange(prev, now_ms, Ordering::Relaxed, Ordering::Relaxed)
        .ok()
        .map(|prev| now_ms - prev)
}

fn line(c: &Counts) -> String {
    format!(
        "ahead_hits={} ahead_compiles={} urgent_hits={} urgent_compiles={} \
         first_builds={} queued_urgent={} queued_first={} \
         queued_later={} window_ms={} busy_ms={} built_total={}",
        c.ahead_hits,
        c.ahead_compiles,
        c.urgent_hits,
        c.urgent_compiles,
        c.first_builds,
        c.queued[0],
        c.queued[1],
        c.queued[2],
        c.window_ms,
        c.busy_ms,
        c.built_total
    )
}

fn window_from(tally: &Tally, window_ms: u64) -> Counts {
    let mut w = tally.take();
    w.window_ms = window_ms;
    if let Some(p) = POOL.get() {
        let q = lock(p);
        w.queued = [q.urgent.len(), q.first.len(), q.ahead.len() + q.later.len() + q.scans.len() + q.soon.len() + q.following.len() + q.specializations.len()];
    }
    w
}

fn log_store_io() {
    if let Some(objects) = crate::d3d12x::object_store::io_stats() {
        tracing::info!("stats: store_io {objects}");
    }
}

fn maybe_log_window_at(tally: &Tally, last_ms: &AtomicU64, now_ms: u64) -> Option<Counts> {
    let window_ms = claim_window(last_ms, now_ms)?;
    let w = window_from(tally, window_ms);
    tracing::info!("stats: compile {} {}", line(&w), crate::d3d12x::pipeline::object_stats());
    log_store_io();
    Some(w)
}

fn log_window() {
    let Some(start) = STARTED_AT.get() else {
        return;
    };
    let now = start.elapsed().as_millis() as u64;
    let _ = maybe_log_window_at(&TALLY, &LAST_LOGGED_MS, now);
}

pub(crate) fn close_window() {
    let Some(start) = STARTED_AT.get() else {
        return;
    };
    let w = close_window_at(&TALLY, &LAST_LOGGED_MS, start.elapsed().as_millis() as u64);
    tracing::info!("stats: compile {} {}", line(&w), crate::d3d12x::pipeline::object_stats());
    log_store_io();
}

fn close_window_at(tally: &Tally, last_ms: &AtomicU64, now_ms: u64) -> Counts {
    let prev = last_ms.swap(now_ms, Ordering::Relaxed);
    window_from(tally, now_ms.saturating_sub(prev))
}

fn record_built(
    tally: &Tally,
    last_ms: &AtomicU64,
    (ahead, hit, first_lane): (bool, bool, bool),
    now_ms: u64,
) -> Option<Counts> {
    tally.build(ahead, hit, first_lane);
    maybe_log_window_at(tally, last_ms, now_ms)
}

static URGENT_COMPILE: OnceLock<extern "win64" fn()> = OnceLock::new();

pub fn on_urgent_compile(heartbeat: extern "win64" fn()) {
    let _ = URGENT_COMPILE.set(heartbeat);
}

static TITLE_SHADERS: AtomicU64 = AtomicU64::new(0);

/// The shaders the title waited for and got, counted since the start.
pub fn title_shaders() -> u64 {
    TITLE_SHADERS.load(Ordering::Relaxed)
}

pub(super) fn title_shader_ready() {
    TITLE_SHADERS.fetch_add(1, Ordering::Relaxed);
    if let Some(heartbeat) = URGENT_COMPILE.get() {
        heartbeat();
    }
}

pub(crate) fn built(ahead: bool, hit: bool) {
    if !ahead && !hit {
        title_shader_ready();
        crate::frame::benchmark_urgent_work(crate::frame::UrgentWork::Compile);
    }
    let start = STARTED_AT.get_or_init(std::time::Instant::now);
    let _ = record_built(
        &TALLY,
        &LAST_LOGGED_MS,
        (ahead, hit, FIRST_LANE.with(Cell::get)),
        start.elapsed().as_millis() as u64,
    );
}

pub(crate) fn on_worker() -> bool {
    WORKER.with(Cell::get)
}

pub(super) fn working_ahead() -> bool {
    on_worker() && STAGE.with_borrow(|stage| stage.as_ref().is_some_and(|priority| !priority.urgent()))
}

pub(crate) fn host_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

static BESIDE: AtomicBool = AtomicBool::new(false);

pub(crate) fn beside() {
    BESIDE.store(true, Ordering::Relaxed);
    let _ = pengvin_linux::thread::fall_behind();
}

pub(crate) fn is_beside() -> bool {
    BESIDE.load(Ordering::Relaxed)
}

pub(crate) fn pass_threads() -> usize {
    if is_beside() { workers() } else { host_threads() }
}

pub(crate) fn wait_for_room() {
    const ROOM: u64 = 3 << 30;
    while is_beside() && super::objects::warm::available() < ROOM {
        std::thread::park_timeout(std::time::Duration::from_millis(250));
    }
}

fn worker_processors() -> usize {
    crate::topology::worker_cpus().map_or(0, |cpus| cpus.len())
}

pub(crate) fn full_width() {
    FULL_WIDTH.store(true, Ordering::Relaxed);
    WORKERS.store(host_threads(), Ordering::Relaxed);
}

pub(crate) fn is_full_width() -> bool {
    FULL_WIDTH.load(Ordering::Relaxed)
}

pub(crate) const HEAVY_SPIRV_WORDS_THRESHOLD: usize = 16_384;
pub(crate) const HEAVY_BARRIER_SPIRV_WORDS_THRESHOLD: usize = 8_192;
const GFX10_S_BARRIER: u32 = 0xBF8A_0000;
const GIB: u64 = 1 << 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum JobWeight {
    Normal,
    Heavy,
}

pub(crate) fn classify_spirv(words: &[u32]) -> JobWeight {
    StageSize::of(words).weight()
}

/// What a stage's translation came to, kept in place of its SPIR-V.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StageSize {
    pub words: usize,
    pub barrier: bool,
    /// `objects::spirv_object_key` when the stage has no literal samplers (so unpatched SPIR-V
    /// equals the final compiled SPIR-V byte-for-byte).
    pub spirv_key: Option<[u8; 32]>,
}

impl StageSize {
    pub(crate) fn of(spirv: &[u32]) -> Self {
        Self {
            words: if pengvin_shader::recode::is_module(spirv) { 0 } else { spirv.len() },
            barrier: pengvin_shader::spirv::has_control_barrier(spirv),
            spirv_key: None,
        }
    }

    pub(crate) fn with_spirv_key(spirv: &[u32], spirv_key: Option<[u8; 32]>) -> Self {
        Self {
            spirv_key,
            ..Self::of(spirv)
        }
    }

    pub(crate) fn weight(self) -> JobWeight {
        classify_estimated(self.words, self.barrier)
    }
}

/// Scans aligned 32-bit GFX10 machine code words for `s_barrier` (`0xBF8A0000`).
pub(crate) fn gfx10_has_barrier(code: &[u8]) -> bool {
    code.as_chunks::<4>()
        .0
        .iter()
        .any(|w| u32::from_le_bytes(*w) == GFX10_S_BARRIER)
}

pub(crate) fn classify_estimated(spirv_words: usize, has_barrier: bool) -> JobWeight {
    if spirv_words >= HEAVY_SPIRV_WORDS_THRESHOLD
        || (has_barrier && spirv_words >= HEAVY_BARRIER_SPIRV_WORDS_THRESHOLD)
    {
        JobWeight::Heavy
    } else {
        JobWeight::Normal
    }
}

pub(crate) fn parse_memtotal_bytes(meminfo: &str) -> Option<u64> {
    for line in meminfo.lines() {
        let Some(rest) = line.strip_prefix("MemTotal:") else {
            continue;
        };
        let kib = rest.split_whitespace().next()?.parse::<u64>().ok()?;
        return kib.checked_mul(1024);
    }
    None
}

pub(crate) fn host_memory_bytes() -> Option<u64> {
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        parse_memtotal_bytes(&text)
    }
}

/// Tiers by host RAM:
/// - `<= 24 GiB` (or unknown): `2` permits
/// - `<= 40 GiB`: `4` permits
/// - `> 40 GiB`: `8` permits
pub(crate) fn heavy_permits_for_ram(ram_bytes: Option<u64>, max_workers: usize) -> usize {
    let cap = max_workers.max(1);
    let scaled = match ram_bytes {
        None => 2,
        Some(bytes) if bytes <= 24 * GIB => 2,
        Some(bytes) if bytes <= 40 * GIB => 4,
        Some(_) => 8,
    };
    scaled.min(cap)
}

pub(crate) fn heavy_permits(memory_fallback: Option<u64>, max_workers: usize) -> usize {
    heavy_permits_for_ram(host_memory_bytes().or(memory_fallback), max_workers)
}

fn heavy_permits_for_budget(budget: u64, build_bytes: u64, max_workers: usize) -> usize {
    let cap = max_workers.max(1);
    usize::try_from(budget / build_bytes.max(1)).unwrap_or(usize::MAX).clamp(1, cap)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeavyAdmission {
    Fixed(usize),
    /// Admitted up to the RSS checkpoint `limit`, not the budget: past it the step would restart
    /// again and again; the room above is for what is in flight when it fires (#1562).
    ByRss {
        charge: HeavyCharge,
        budget: u64,
        limit: u64,
        cap: usize,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HeavyCharge {
    pub per_word: u64,
    pub min: u64,
    pub max: u64,
}

impl HeavyCharge {
    pub(crate) fn of_policy(policy: crate::vk::host::CompilePolicy) -> Self {
        Self {
            per_word: policy.precompile_heavy_bytes_per_word,
            min: policy.precompile_heavy_min_bytes,
            max: policy.precompile_heavy_build_bytes,
        }
    }

    pub(crate) fn of(self, words: usize) -> u64 {
        heavy_charge(words, self.per_word, self.min, self.max)
    }
}

pub(crate) fn heavy_charge(words: usize, per_word: u64, min: u64, max: u64) -> u64 {
    let bytes = u64::try_from(words)
        .unwrap_or(u64::MAX)
        .saturating_mul(per_word);
    bytes.clamp(min.min(max), max)
}

impl HeavyAdmission {
    pub(crate) fn cap(self) -> usize {
        match self {
            Self::Fixed(n) => n,
            Self::ByRss { cap, .. } => cap,
        }
    }
}

impl std::fmt::Display for HeavyAdmission {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::Fixed(n) => write!(f, "{n}"),
            Self::ByRss {
                charge,
                budget,
                limit,
                cap,
            } => write!(
                f,
                "by RSS and size, {} B/word, {}..{} MiB each, budget {} MiB, admitted up to {} MiB, at most {cap}",
                charge.per_word,
                charge.min >> 20,
                charge.max >> 20,
                budget >> 20,
                limit >> 20
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeavyRoom {
    /// None is held: one of any charge.
    Any,
    Bytes(u64),
    Full,
}

impl HeavyRoom {
    pub(crate) fn fits(self, charge: u64) -> bool {
        match self {
            Self::Any => true,
            Self::Bytes(room) => charge <= room,
            Self::Full => false,
        }
    }
}

/// A charge `c` fits where `base + held_bytes + c <= limit`, `base` the RSS read with nothing
/// held so a running compile is counted once; `rss + c <= limit`; and `rss + held_bytes + c <=
/// budget`, which bounds a burst the first two miss while `base` is stale. One always may start.
pub(crate) fn heavy_room(
    rss: u64,
    base: Option<u64>,
    held: usize,
    held_bytes: u64,
    lines: HeavyLines,
    cap: usize,
) -> HeavyRoom {
    if held >= cap.max(1) {
        return HeavyRoom::Full;
    }
    if held == 0 {
        return HeavyRoom::Any;
    }
    let committed = base.unwrap_or(rss).saturating_add(held_bytes);
    let under_limit = lines.limit.checked_sub(committed.max(rss));
    let under_budget = lines.budget.checked_sub(rss.saturating_add(held_bytes));
    match under_limit.zip(under_budget) {
        Some((limit, budget)) => HeavyRoom::Bytes(limit.min(budget)),
        None => HeavyRoom::Full,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HeavyLines {
    /// The step's RSS checkpoint.
    pub limit: u64,
    /// The step's `--memory` budget.
    pub budget: u64,
}

pub(crate) fn heavy_permits_for_step(budget: u64, policy: crate::vk::host::CompilePolicy, max_workers: usize) -> HeavyAdmission {
    let Some(limit) = policy.precompile_rss_checkpoint(budget) else {
        return HeavyAdmission::Fixed(heavy_permits_for_budget(budget, policy.precompile_heavy_build_bytes, max_workers));
    };
    HeavyAdmission::ByRss {
        charge: HeavyCharge::of_policy(policy),
        budget,
        limit,
        cap: max_workers.max(1),
    }
}

pub(crate) fn precompile_heavy_permits(
    memory: Option<u64>,
    policy: crate::vk::host::CompilePolicy,
    max_workers: usize,
) -> HeavyAdmission {
    let Some(budget) = memory else {
        return HeavyAdmission::Fixed(heavy_permits(None, max_workers));
    };
    heavy_permits_for_step(budget, policy, max_workers)
}

/// Builds finishing lower the RSS without a permit being released.
const HEAVY_RSS_RECHECK: Duration = Duration::from_millis(100);

#[derive(Clone, Copy)]
struct ByRss {
    charge: HeavyCharge,
    lines: HeavyLines,
    rss: fn() -> Option<u64>,
    /// The RSS read when no permit was out.
    base: Option<u64>,
}

pub(super) struct StagePriority {
    urgent: AtomicBool,
    dependency: Mutex<Option<Weak<Self>>>,
    maker: Mutex<Maker>,
}

#[derive(Default)]
struct Maker {
    tid: Option<u32>,
    awaited: Option<pengvin_linux::priority::Awaited>,
}

impl Maker {
    fn hurry(&mut self) {
        if self.awaited.is_none() {
            self.awaited = self.tid.map(pengvin_linux::priority::await_thread);
        }
    }
}

impl StagePriority {
    fn on_title() -> bool {
        !on_worker() && !is_full_width() && !super::objects::warm::background()
    }

    pub(super) fn current() -> Arc<Self> {
        STAGE.with_borrow(Clone::clone).unwrap_or_else(|| Arc::new(Self {
            urgent: AtomicBool::new(Self::on_title()),
            dependency: Mutex::new(None),
            maker: Mutex::default(),
        }))
    }

    fn maker(&self) -> MutexGuard<'_, Maker> {
        self.maker.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn behind() -> Arc<Self> {
        Arc::new(Self {
            urgent: AtomicBool::new(false),
            dependency: Mutex::new(None),
            maker: Mutex::default(),
        })
    }

    pub(super) fn make<T>(self: Arc<Self>, make: impl FnOnce() -> T) -> T {
        struct Restore(Option<Arc<StagePriority>>, Arc<StagePriority>, Maker);
        impl Drop for Restore {
            fn drop(&mut self) {
                *self.1.maker() = std::mem::take(&mut self.2);
                STAGE.set(self.0.take());
            }
        }
        let mut maker = self.maker();
        let before = std::mem::replace(&mut *maker, Maker { tid: Some(pengvin_linux::thread::tid()), awaited: None });
        if self.urgent() {
            maker.hurry();
        }
        drop(maker);
        let _restore = Restore(STAGE.replace(Some(Arc::clone(&self))), self, before);
        make()
    }

    fn urgent(&self) -> bool {
        self.urgent.load(Ordering::Acquire)
    }

    fn promote(&self) {
        if self.urgent.swap(true, Ordering::AcqRel) {
            return;
        }
        self.maker().hurry();
        let dependency = self.dependency.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(producer) = dependency.and_then(|task| task.upgrade()) {
            producer.promote();
        }
        if let Some(sem) = GLOBAL_HEAVY_SEM.get() {
            let _held = sem.in_use.lock().unwrap_or_else(|e| e.into_inner());
            sem.released.notify_all();
        }
    }

    pub(super) fn register_wait(self: &Arc<Self>) -> bool {
        if Self::on_title() {
            self.promote();
            return true;
        }
        if let Some(parent) = STAGE.with_borrow(Clone::clone) {
            let mut dependency = parent.dependency.lock().unwrap_or_else(|e| e.into_inner());
            if parent.urgent() {
                drop(dependency);
                self.promote();
            } else {
                *dependency = Some(Arc::downgrade(self));
            }
        }
        false
    }
}

#[derive(Clone, Copy, Default)]
struct Held {
    count: usize,
    bytes: u64,
    /// Taken outside a heavy job: a stage heavy by its own words in a job the scheduler ran light.
    outside: usize,
    outside_bytes: u64,
}

/// Bounded counting semaphore that caps simultaneous heavy shader compiles so
/// high-memory driver backends do not OOM 16-32 GiB hosts while lightweight
/// shaders continue running at full worker concurrency (#755 P71d).
pub(crate) struct HeavySemaphore {
    limit: AtomicUsize,
    loading: AtomicUsize,
    in_use: Mutex<Held>,
    released: Condvar,
    /// Read while `in_use` is held.
    by_rss: Mutex<Option<ByRss>>,
    /// Tickets of the compiles waiting, in order; read while `in_use` is held.
    line: Mutex<VecDeque<Arc<StagePriority>>>,
}

pub(crate) struct HeavyPermit<'a> {
    sem: &'a HeavySemaphore,
    charge: u64,
    outside: bool,
}

pub(crate) struct ScopedHeavyPermit {
    _permit: HeavyPermit<'static>,
}

impl Drop for ScopedHeavyPermit {
    fn drop(&mut self) {
        HEAVY_PERMIT_HELD.with(|held| held.set(false));
    }
}

static GLOBAL_HEAVY_SEM: OnceLock<HeavySemaphore> = OnceLock::new();

pub(super) fn loading_room(planned: u64) -> HeavyRoom {
    let sem = global_heavy_semaphore();
    let held = sem.in_use.lock().unwrap_or_else(|e| e.into_inner());
    if !sem.line().is_empty() {
        return HeavyRoom::Full;
    }
    let (room, by_rss) = sem.room(*held);
    let charged = planned.max(held.bytes);
    drop(held);
    if by_rss || room != HeavyRoom::Any || charged == 0 {
        return room;
    }
    let free = pengvin_linux::mem::available() as u64;
    HeavyRoom::Bytes(free.saturating_sub(GIB).saturating_sub(charged))
}

pub(crate) fn global_heavy_semaphore() -> &'static HeavySemaphore {
    GLOBAL_HEAVY_SEM.get_or_init(|| HeavySemaphore::new(heavy_permits(None, workers())))
}

pub(crate) fn set_heavy_permits(admission: HeavyAdmission, rss: fn() -> Option<u64>) {
    if let Some(sem) = GLOBAL_HEAVY_SEM.get() {
        sem.set_admission(admission, rss);
    } else {
        let _ = GLOBAL_HEAVY_SEM.set(HeavySemaphore::new(admission.cap()));
        if let Some(sem) = GLOBAL_HEAVY_SEM.get() {
            sem.set_admission(admission, rss);
        }
    }
}

pub(crate) fn in_heavy_job() -> bool {
    HEAVY_JOB.with(Cell::get)
}

pub(crate) fn with_heavy_job<R>(heavy: bool, f: impl FnOnce() -> R) -> R {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            HEAVY_JOB.with(|flag| flag.set(self.0));
        }
    }
    let prev = HEAVY_JOB.with(|flag| flag.replace(heavy));
    let _reset = Reset(prev);
    f()
}

pub(crate) fn acquire_heavy_permit(words: usize) -> Option<ScopedHeavyPermit> {
    if HEAVY_PERMIT_HELD.with(Cell::get) {
        return None;
    }
    let permit = heavy_permit_of(global_heavy_semaphore(), words);
    HEAVY_PERMIT_HELD.with(|held| held.set(true));
    Some(ScopedHeavyPermit { _permit: permit })
}

fn heavy_permit_of(sem: &HeavySemaphore, words: usize) -> HeavyPermit<'_> {
    let charge = if is_full_width() || sem.charges() {
        sem.charge(words)
    } else {
        HeavyCharge::of_policy(super::backend::compile_policy()).of(words)
    };
    sem.acquire_as(charge, !in_heavy_job())
}

impl HeavySemaphore {
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            limit: AtomicUsize::new(limit.max(1)),
            loading: AtomicUsize::new(0),
            in_use: Mutex::new(Held::default()),
            released: Condvar::new(),
            by_rss: Mutex::new(None),
            line: Mutex::new(VecDeque::new()),
        }
    }

    pub(crate) fn limit(&self) -> usize {
        self.limit.load(Ordering::Relaxed)
    }

    pub(crate) fn set_admission(&self, admission: HeavyAdmission, rss: fn() -> Option<u64>) {
        let _guard = self.in_use.lock().unwrap_or_else(|e| e.into_inner());
        self.limit.store(admission.cap().max(1), Ordering::Relaxed);
        *self.by_rss.lock().unwrap_or_else(|e| e.into_inner()) = match admission {
            HeavyAdmission::Fixed(_) => None,
            HeavyAdmission::ByRss {
                charge,
                budget,
                limit,
                ..
            } => Some(ByRss {
                charge,
                lines: HeavyLines { limit, budget },
                rss,
                base: rss(),
            }),
        };
        self.released.notify_all();
    }

    /// The room beside `held`, and whether it depends on the RSS. An unknown RSS lets one in alone.
    fn room(&self, held: Held) -> (HeavyRoom, bool) {
        let limit = self.limit.load(Ordering::Relaxed);
        let count_only = if held.count < limit {
            HeavyRoom::Any
        } else {
            HeavyRoom::Full
        };
        match *self.by_rss.lock().unwrap_or_else(|e| e.into_inner()) {
            None if held.count < self.loading.load(Ordering::Relaxed) => (HeavyRoom::Any, false),
            None => (count_only, false),
            // One compile always runs and none past the cap: the RSS is not read for either.
            Some(_) if held.count == 0 || held.count >= limit => (count_only, true),
            Some(r) => {
                let rss = (r.rss)().unwrap_or(u64::MAX);
                let room = heavy_room(rss, r.base, held.count, held.bytes, r.lines, limit);
                (room, true)
            }
        }
    }

    pub(crate) fn charge(&self, words: usize) -> u64 {
        let by_rss = *self.by_rss.lock().unwrap_or_else(|e| e.into_inner());
        by_rss.map_or(0, |r| r.charge.of(words))
    }

    /// The room beside a caller's `count` jobs charged `bytes`, which count before they ask, plus
    /// the permits taken outside them; the max with all held, as the caller's own are among them.
    /// None while a compile waits: more let in would keep it waiting.
    pub(crate) fn room_beside(&self, count: usize, bytes: u64) -> HeavyRoom {
        let guard = self.in_use.lock().unwrap_or_else(|e| e.into_inner());
        if !self.line().is_empty() {
            return HeavyRoom::Full;
        }
        let held = *guard;
        let held = Held {
            count: held.count.max(count.saturating_add(held.outside)),
            bytes: held.bytes.max(bytes.saturating_add(held.outside_bytes)),
            ..held
        };
        self.room(held).0
    }

    pub(crate) fn would_admit_beside(&self, count: usize, bytes: u64, charge: u64) -> bool {
        self.room_beside(count, bytes).fits(charge)
    }

    /// Whether a compile is charged by its size; a fixed count charges nothing.
    pub(crate) fn charges(&self) -> bool {
        self.by_rss.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }

    /// Whether one more permit of the least charge would be granted now.
    pub(crate) fn would_admit_one(&self) -> bool {
        if !self.charges() {
            return self.in_use() < self.limit();
        }
        self.would_admit_beside(0, 0, self.charge(0))
    }

    pub(crate) fn in_use(&self) -> usize {
        self.in_use.lock().unwrap_or_else(|e| e.into_inner()).count
    }

    pub(crate) fn acquire_as(&self, charge: u64, outside: bool) -> HeavyPermit<'_> {
        let mut held = self.in_use.lock().unwrap_or_else(|e| e.into_inner());
        // Declared after `held`, so an unwind leaves the line while the lock is still held.
        let mut place = InLine {
            sem: self,
            stage: StagePriority::current(),
            waiting: false,
        };
        loop {
            let by_memory = if place.first() {
                let (mut room, by_rss) = self.room(*held);
                if !by_rss && held.bytes != 0 && room == HeavyRoom::Any {
                    let free = pengvin_linux::mem::available() as u64;
                    room = HeavyRoom::Bytes(free.saturating_sub(GIB).saturating_sub(held.bytes));
                }
                if room.fits(charge) || pengvin_win32::psm::ending() {
                    break;
                }
                by_rss || charge != 0
            } else {
                false
            };
            if !place.waiting {
                self.line().push_back(Arc::clone(&place.stage));
                place.waiting = true;
            }
            let _wait = pengvin_core::measurement::instruments::sum_ns("shader.permit_wait_ns");
            held = if by_memory {
                let waited = self.released.wait_timeout(held, HEAVY_RSS_RECHECK);
                waited.unwrap_or_else(|e| e.into_inner()).0
            } else {
                self.released.wait(held).unwrap_or_else(|e| e.into_inner())
            };
        }
        drop(place);
        self.take(&mut held, charge, outside)
    }

    fn line(&self) -> MutexGuard<'_, VecDeque<Arc<StagePriority>>> {
        self.line.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn take(&self, held: &mut Held, charge: u64, outside: bool) -> HeavyPermit<'_> {
        held.count += 1;
        held.bytes = held.bytes.saturating_add(charge);
        if outside {
            held.outside += 1;
            held.outside_bytes = held.outside_bytes.saturating_add(charge);
        }
        HeavyPermit {
            sem: self,
            charge,
            outside,
        }
    }
}

/// A compile's place among those waiting for a permit, given up on drop, an unwind included.
struct InLine<'a> {
    sem: &'a HeavySemaphore,
    stage: Arc<StagePriority>,
    waiting: bool,
}

impl InLine<'_> {
    fn first(&self) -> bool {
        let line = self.sem.line();
        if let Some(stage) = line.iter().find(|stage| stage.urgent()) {
            Arc::ptr_eq(stage, &self.stage)
        } else {
            self.stage.urgent() || line.front().is_none_or(|stage| Arc::ptr_eq(stage, &self.stage))
        }
    }
}

impl Drop for InLine<'_> {
    fn drop(&mut self) {
        if self.waiting {
            self.sem.line().retain(|stage| !Arc::ptr_eq(stage, &self.stage));
            self.sem.released.notify_all();
        }
    }
}

struct TrimGate {
    trimming: std::sync::atomic::AtomicBool,
    /// Stores `elapsed_ms + 1` after the last completed trim (`0` = never trimmed).
    last_ms: std::sync::atomic::AtomicU64,
}

impl TrimGate {
    const COOLDOWN_MS: u64 = 500;

    const fn new() -> Self {
        Self {
            trimming: std::sync::atomic::AtomicBool::new(false),
            last_ms: std::sync::atomic::AtomicU64::new(0),
        }
    }

    fn try_run(&self, now_ms: impl Fn() -> u64, force: bool, trim: impl FnOnce()) -> bool {
        if self
            .trimming
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return false;
        }
        let last_ms = self.last_ms.load(Ordering::Relaxed);
        if !force && last_ms != 0 && now_ms().saturating_sub(last_ms - 1) < Self::COOLDOWN_MS {
            self.trimming.store(false, Ordering::Release);
            return false;
        }
        trim();
        self.last_ms
            .store(now_ms().saturating_add(1), Ordering::Relaxed);
        self.trimming.store(false, Ordering::Release);
        true
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn trim_glibc_heaps(force: bool) {
    use std::time::Instant;

    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    static GATE: TrimGate = TrimGate::new();

    let origin = *ORIGIN.get_or_init(Instant::now);
    let _ = GATE.try_run(
        || origin.elapsed().as_millis() as u64,
        force,
        || {
            // SAFETY: `libc::malloc_trim(0)` is thread-safe in glibc and returns freed arena pages
            // to the OS via `madvise(MADV_DONTNEED)` without affecting live allocations.
            unsafe {
                let _ = libc::malloc_trim(0);
            }
            pengvin_linux::region::trim();
        },
    );
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn trim_glibc_heaps(_force: bool) {}

impl Drop for HeavyPermit<'_> {
    fn drop(&mut self) {
        let (has_by_rss, drained_all) = {
            let mut held = self.sem.in_use.lock().unwrap_or_else(|e| e.into_inner());
            debug_assert!(held.count > 0);
            held.count = held.count.saturating_sub(1);
            held.bytes = held.bytes.saturating_sub(self.charge);
            if self.outside {
                held.outside = held.outside.saturating_sub(1);
                held.outside_bytes = held.outside_bytes.saturating_sub(self.charge);
            }
            let mut by_rss = self.sem.by_rss.lock().unwrap_or_else(|e| e.into_inner());
            let has_by_rss = by_rss.is_some();
            if held.count == 0
                && let Some(r) = by_rss.as_mut()
            {
                // Refresh `base` before releasing the locks so a concurrent arrival while
                // `trim_glibc_heaps` runs still sees a fresh baseline.
                r.base = (r.rss)();
            }
            drop(by_rss);
            if !has_by_rss {
                self.sem.released.notify_all();
            }
            (has_by_rss, held.count == 0)
        };
        if has_by_rss {
            // Return freed glibc per-thread arena pages from finished driver compiles outside the
            // semaphore locks, then refresh `base` again if still idle so it reflects post-trim RSS.
            trim_glibc_heaps(drained_all);
            let held = self.sem.in_use.lock().unwrap_or_else(|e| e.into_inner());
            if drained_all && held.count == 0 {
                let mut by_rss = self.sem.by_rss.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(r) = by_rss.as_mut() {
                    r.base = (r.rss)();
                }
            }
            drop(held);
            // Smaller compiles may fit where this one was, more than one of them.
            self.sem.released.notify_all();
        }
    }
}

pub(crate) fn workers() -> usize {
    let n = match WORKERS.load(Ordering::Relaxed) {
        0 => match worker_processors() {
            0 => host_threads()
                .saturating_sub(TITLE_PROCESSORS.count_ones() as usize)
                .max(1),
            n => n,
        },
        n => n,
    };
    crate::d3d12x::backend::compile_policy().clamp_workers(
        n,
        host_threads(),
        is_full_width(),
        crate::d3d12x::backend::compile_limit_override(),
    )
}

pub(crate) fn inline_limit() -> usize {
    host_threads().saturating_sub(workers()).max(1)
}

#[doc(hidden)]
pub fn set_pool_workers(n: usize) {
    WORKERS.store(n.max(1), Ordering::Relaxed);
}

#[doc(hidden)]
pub fn drain_pool() {
    let p = pool();
    let mut q = lock(p);
    while !q.idle() {
        q = p.idle.wait(q).unwrap_or_else(|e| e.into_inner());
    }
}

fn lock(p: &Pool) -> MutexGuard<'_, Queues> {
    p.queue.lock().unwrap_or_else(|e| e.into_inner())
}

/// A compile worker's place beside the title (#1627 N23d): on the workers' processors where the
/// host partitions them, and behind every other thread, so a burst of compiles takes only what the
/// title's threads leave. Full width (the title waits on the pool) keeps both.
fn beside_the_title() {
    if FULL_WIDTH.load(Ordering::Relaxed) {
        return;
    }
    crate::topology::pin_background_worker();
    fall_behind("a pipeline compile worker");
}

fn fall_behind(who: &str) {
    static SAID: std::sync::Once = std::sync::Once::new();
    if let Err(error) = pengvin_linux::thread::fall_behind() {
        SAID.call_once(|| tracing::warn!(%error, "{who} still takes turns with the title"));
    }
}

struct Loader {
    send: std::sync::mpsc::SyncSender<Job>,
    thread: std::thread::JoinHandle<Result<(), u32>>,
}

#[derive(Default)]
pub(super) struct LoadingCrew(Vec<Loader>);

impl LoadingCrew {
    pub(super) fn allowed(&self) -> bool {
        WORKERS.load(Ordering::Relaxed) == 0 && super::backend::compile_limit_override() == 0 && !is_full_width()
    }

    pub(super) fn heavy_limit(&self, slots: usize) {
        let sem = if slots > 0 {
            global_heavy_semaphore()
        } else if let Some(sem) = GLOBAL_HEAVY_SEM.get() {
            sem
        } else {
            return;
        };
        let _held = sem.in_use.lock().unwrap_or_else(|e| e.into_inner());
        if sem.loading.swap(slots, Ordering::Relaxed) < slots {
            sem.released.notify_all();
        }
    }

    pub(super) fn lend(&mut self, wanted: usize) -> usize {
        let Some(fixed) = crate::topology::worker_cpus() else { return 0 };
        let (host, placement) = pengvin_linux::cpu::host();
        let spare = placement.all().without(&fixed);
        let count = wanted.min(host.cores_in(&spare)).min(8);
        for i in self.0.len()..count {
            let (send, jobs) = std::sync::mpsc::sync_channel::<Job>(0);
            let thread = crate::host_thread::spawn(
                pengvin_linux::thread::Class::Compile,
                format!("pengvin-load-{i}"),
                move || {
                    fall_behind("a shader loading worker");
                    if pengvin_linux::cpu::pin_current(&spare).is_err() {
                        return;
                    }
                    WORKER.with(|w| w.set(true));
                    for job in jobs {
                        run(pool(), job, Lane::First);
                    }
                },
            );
            let Ok(thread) = thread else { break };
            self.0.push(Loader { send, thread });
        }
        count.min(self.0.len())
    }

    pub(super) fn submit(&self, work: impl FnOnce() + Send + 'static) {
        use std::sync::mpsc::TrySendError;
        let mut job: Job = Box::new(work);
        let mut queue = lock(pool());
        for worker in &self.0 {
            match worker.send.try_send(job) {
                Ok(()) => {
                    queue.running += 1;
                    return;
                }
                Err(TrySendError::Full(work) | TrySendError::Disconnected(work)) => job = work,
            }
        }
        drop(queue);
        push(job, Lane::First);
    }
}

impl Drop for LoadingCrew {
    fn drop(&mut self) {
        self.heavy_limit(0);
        for Loader { send, thread } in self.0.drain(..) {
            drop(send);
            let _ = thread.join();
        }
    }
}

fn work(pool: &'static Pool, urgent: bool) {
    WORKER.with(|w| w.set(true));
    let (place, signal) = if urgent {
        crate::topology::pin_background_worker();
        (Place::Urgent, &pool.asked)
    } else {
        beside_the_title();
        (if pengvin_linux::thread::is_behind() { Place::Behind } else { Place::Any }, &pool.ready)
    };
    loop {
        let (job, lane) = {
            let mut q = lock(pool);
            loop {
                if let Some(taken) = q.take(place) {
                    q.running += 1;
                    break taken;
                }
                q.asking += usize::from(urgent);
                q = signal.wait(q).unwrap_or_else(|e| e.into_inner());
                q.asking -= usize::from(urgent);
            }
        };
        run(pool, job, lane);
    }
}

fn run(pool: &Pool, job: Job, lane: Lane) {
    FIRST_LANE.with(|f| f.set(matches!(lane, Lane::First)));
    let started = std::time::Instant::now();
    let compiling = pengvin_probe::span!("pipeline: a compile job");
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
    compiling.end();
    TALLY.busy(started.elapsed());
    FIRST_LANE.with(|f| f.set(false));
    log_window();
    let mut q = lock(pool);
    q.running -= 1;
    match lane {
        Lane::Ahead => q.making_ahead -= 1,
        Lane::Scan => q.scanning -= 1,
        Lane::Soon => q.joining -= 1,
        Lane::Specialize | Lane::Follow => q.specializing -= 1,
        _ => {}
    }
    if q.idle() {
        pool.idle.notify_all();
    }
}

fn pool() -> &'static Pool {
    POOL.get_or_init(|| Pool {
        queue: Mutex::new(Queues::default()),
        asked: Condvar::new(),
        ready: Condvar::new(),
        idle: Condvar::new(),
    })
}

pub(crate) fn submit(job: impl FnOnce() + Send + 'static) {
    push(Box::new(job), Lane::First);
}

pub(crate) fn submit_later(job: impl FnOnce() + Send + 'static) {
    push(Box::new(job), Lane::Later);
}

pub(super) fn specialize(job: impl FnOnce() + Send + 'static) {
    push(Box::new(job), Lane::Specialize);
}

pub(super) fn soon_workers() -> usize {
    (workers() / 2).max(1)
}

pub(super) fn specialize_soon(job: impl FnOnce() + Send + 'static) {
    push(Box::new(job), Lane::Soon);
}

pub(super) fn follow(job: impl FnOnce() + Send + 'static) {
    push(Box::new(job), Lane::Follow);
}

pub(super) fn offer_stage<T: Send + Sync + 'static>(
    make: impl FnOnce() -> T + Send + 'static,
) -> Option<Arc<OnceLock<T>>> {
    if !StagePriority::on_title() || super::backend::compile_limit_override() != 0 {
        return None;
    }
    let pool = POOL.get()?;
    let minimum = super::backend::compile_policy().precompile_heavy_min_bytes;
    if workers() < 2 || !loading_room(minimum).fits(minimum) {
        return None;
    }
    let mut queue = lock(pool);
    if queue.asking <= queue.urgent.len() {
        return None;
    }
    let slot = Arc::new(OnceLock::new());
    let target = Arc::downgrade(&slot);
    let priority = StagePriority::current();
    queue.urgent.push_back(Box::new(move || {
        if let Some(slot) = target.upgrade() {
            slot.get_or_init(|| priority.make(make));
        }
    }));
    drop(queue);
    pool.asked.notify_one();
    Some(slot)
}

pub(super) fn scan_tables(job: impl FnOnce() + Send + 'static) {
    if super::bound::can_spread() {
        push(Box::new(job), Lane::Scan);
    } else {
        submit_later(job);
    }
}

pub(super) fn scan_reach(job: impl FnOnce() + Send + 'static) {
    push(Box::new(job), Lane::Reach);
}

pub(crate) fn submit_urgent(job: impl FnOnce() + Send + 'static) {
    push(Box::new(job), Lane::Urgent);
}

pub(super) fn submit_ahead(job: impl FnOnce() + Send + 'static) {
    push(Box::new(job), Lane::Ahead);
}

enum Lane {
    Urgent,
    Ahead,
    Reach,
    First,
    Later,
    Scan,
    Follow,
    Soon,
    Specialize,
}

fn push(job: Job, lane: Lane) {
    static STARTED: OnceLock<()> = OnceLock::new();
    let p = pool();
    STARTED.get_or_init(|| {
        let _ = STARTED_AT.set(std::time::Instant::now());
        let n = workers();
        tracing::info!(
            workers = n,
            processors = %crate::topology::worker_cpus().map_or_else(|| "any".to_string(), |cpus| cpus.to_string()),
            inline = inline_limit(),
            "pipeline compile pool"
        );
        for i in 0..n {
            let _ = crate::host_thread::spawn(pengvin_linux::thread::Class::Compile, format!("pengvin-compile-{i}"), move || work(pool(), false));
        }
        for i in 0..if is_full_width() { 0 } else { URGENT_WORKERS } {
            let _ = crate::host_thread::spawn(pengvin_linux::thread::Class::Compile, format!("pengvin-urgent-{i}"), move || work(pool(), true));
        }
    });
    {
        let mut q = lock(p);
        match lane {
            Lane::Urgent | Lane::Ahead => {
                if matches!(lane, Lane::Ahead) { &mut q.ahead } else { &mut q.urgent }.push_back(job);
                if !is_full_width() {
                    drop(q);
                    p.asked.notify_one();
                    return;
                }
            }
            Lane::Reach => {
                q.reaches.push_back(job);
                p.asked.notify_one();
            }
            Lane::First => q.first.push_back(job),
            Lane::Later => q.later.push_back(job),
            Lane::Soon => {
                q.soon.push_back(job);
                if q.joining + q.soon.len() > soon_workers() {
                    return;
                }
            }
            Lane::Specialize | Lane::Follow => {
                if q.specialization_limit == 0 {
                    q.specialization_limit = workers().saturating_sub(1).clamp(1, 2);
                }
                if matches!(lane, Lane::Follow) { &mut q.following } else { &mut q.specializations }.push_back(job);
                if q.specializing + q.following.len() + q.specializations.len() > q.specialization_limit {
                    return;
                }
            }
            Lane::Scan => {
                q.scans.push_back(job);
                if q.scanning + q.scans.len() > SCAN_WORKERS {
                    return;
                }
            }
        }
    }
    p.ready.notify_one();
}

#[cfg(test)]
mod trim_tests {
    use super::*;

    #[test]
    fn nvidia_calibrated_charge_admits_within_16gib_and_32gib_checkpoints() {
        // Arrange: NVIDIA bounded policy on 16 GiB (10,240 MiB budget) and 32 GiB (21,019 MiB
        // budget) hosts with a 700 MiB process baseline and representative heavy tail builds.
        let policy = crate::vk::host::CompilePolicy::for_driver(
            crate::vk::ffi::VK_DRIVER_ID_NVIDIA_PROPRIETARY,
        );
        let charge_of = HeavyCharge::of_policy(policy);
        let base = 700u64 << 20;
        let cases = [
            // Rising-RSS cases exercise the live-RSS + held-charge budget guard.
            ("16gib_1m_words", 10_240u64 << 20, 993_295usize, 1_129u64 << 20, 3usize),
            ("16gib_1.56m_words", 10_240u64 << 20, 1_561_232usize, 2_189u64 << 20, 2usize),
            ("32gib_1m_words", 21_019u64 << 20, 993_295usize, 1_129u64 << 20, 7usize),
            ("32gib_1.56m_words", 21_019u64 << 20, 1_561_232usize, 2_189u64 << 20, 4usize),
            // Flat-RSS burst cases (before driver allocations materialize) exercise the
            // `base + held_bytes <= limit` checkpoint guard; without it, 16 GiB admits 6 / 3.
            ("16gib_1m_words_flat_rss", 10_240u64 << 20, 993_295usize, 0u64, 3usize),
            ("16gib_1.56m_words_flat_rss", 10_240u64 << 20, 1_561_232usize, 0u64, 2usize),
        ];

        for (label, budget, words, measured_delta, want_admitted) in cases {
            // Act: admit builds one by one under `heavy_room` with realistic live RSS growth.
            let limit = policy.precompile_rss_checkpoint(budget).unwrap();
            let lines = HeavyLines { limit, budget };
            let charge = charge_of.of(words);
            let mut admitted = 0usize;
            while heavy_room(
                base + admitted as u64 * measured_delta,
                Some(base),
                admitted,
                admitted as u64 * charge,
                lines,
                32,
            )
            .fits(charge)
            {
                admitted += 1;
            }

            // Assert: calibrated charge admits the expected concurrency while staying below limit.
            assert_eq!(admitted, want_admitted, "{label}");
            assert!(
                base + admitted as u64 * measured_delta <= limit,
                "{label}: live RSS exceeded checkpoint"
            );
        }
    }
}
