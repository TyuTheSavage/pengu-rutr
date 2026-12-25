mod pacing;
pub use pacing::frontend;
pub(in crate::d3d12x) use pacing::{Backlog, background, can_follow, draw_wait, journal_activity, keep_binary, loading, moment, present, yield_to_title};

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use pengvin_probe::Mutex;

use super::{Asker, Link, Made, Maker, Registry, StageInput, StageObject, stage_in};
use super::backend::{self, StageSubgroups};
use super::super::{first_use, object_store::ObjectStore, pipeline, precompile::lookahead};

const FILE: &str = "made.inputs";
const RECORD: usize = 32 + 5 * 4;
/// The newest inputs kept from one run to the next: a run asks for about 2,000.
pub(crate) const MAX_INPUTS: usize = 65_536;
const MAX_WARMED: usize = 8_192;

pub(in crate::d3d12x) fn available() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| super::super::precompile::status_bytes(&s, "MemAvailable:"))
        .unwrap_or(4 << 30)
}

pub(in crate::d3d12x) fn memory_budget() -> usize {
    static BUDGET: AtomicUsize = AtomicUsize::new(0);
    static CHECK: AtomicUsize = AtomicUsize::new(0);
    if CHECK.fetch_add(1, Ordering::Relaxed).is_multiple_of(256) {
        BUDGET.store(
            (available() as usize / 64).clamp(16 << 20, 256 << 20),
            Ordering::Relaxed,
        );
    }
    BUDGET.load(Ordering::Relaxed).max(16 << 20)
}

fn object_limit() -> usize {
    ((available() as usize / 64) / (64 << 10)).clamp(256, MAX_WARMED)
}

fn encode(input: &StageInput) -> [u8; RECORD] {
    let mut out = [0u8; RECORD];
    out[..32].copy_from_slice(&input.translation);
    let words = [
        input.stage,
        input.link.next_stage,
        input.link.flags,
        input.subgroups.flags,
        input.subgroups.required_size.unwrap_or(0),
    ];
    for (i, word) in words.iter().enumerate() {
        out[32 + 4 * i..36 + 4 * i].copy_from_slice(&word.to_le_bytes());
    }
    out
}

fn decode(record: &[u8]) -> StageInput {
    let word = |i: usize| u32::from_le_bytes(record[32 + 4 * i..36 + 4 * i].try_into().expect("4 bytes"));
    StageInput {
        translation: record[..32].try_into().expect("32 bytes"),
        stage: word(0),
        link: Link { next_stage: word(1), flags: word(2) },
        subgroups: StageSubgroups { flags: word(3), required_size: Some(word(4)).filter(|&size| size != 0) },
    }
}

/// The inputs listed in `bytes`, each once at its last place, the newest `max` of them. The bool
/// says whether that differs from `bytes`, so the file is to be written again.
fn compacted(bytes: &[u8], max: usize) -> (Vec<StageInput>, bool) {
    let (records, _) = bytes.as_chunks::<RECORD>();
    let mut seen = HashSet::new();
    let mut kept: Vec<StageInput> = Vec::new();
    for record in records.iter().rev() {
        if kept.len() == max {
            break;
        }
        let input = decode(record);
        if seen.insert(input.key()) {
            kept.push(input);
        }
    }
    kept.reverse();
    let changed = kept.len() * RECORD != bytes.len();
    (kept, changed)
}

/// What this run made and has not yet appended to the list: kept in memory so the title's thread
/// only queues 52 bytes, and so what it makes before the device names the store's folder is
/// listed too.
#[derive(Default)]
struct Noted {
    keys: HashSet<[u8; 32]>,
    unwritten: Vec<u8>,
    seen: HashSet<[u8; 32]>,
}

impl Noted {
    /// Each run lists what it asked for again, once, so the file keeps the order of last use and
    /// its compaction drops the oldest.
    fn push(&mut self, input: &StageInput) {
        if self.keys.insert(input.key()) {
            self.unwritten.extend_from_slice(&encode(input));
        }
    }
}

/// `Some` from the start of the title's process: nothing is listed in any other.
static NOTED: Mutex<Option<Noted>> = Mutex::new(None);

pub(in crate::d3d12x) fn observe(key: [u8; 32]) -> Option<(u8, usize)> {
    let mut guard = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let noted = guard.as_mut()?;
    noted.seen.insert(key).then(|| (pacing::phase(), noted.seen.len()))
}

pub(crate) fn listing() -> bool {
    NOTED.lock().unwrap_or_else(|e| e.into_inner()).is_some()
}

pub(in crate::d3d12x) fn reads_on_demand() -> bool {
    WARMING.load(Ordering::Relaxed)
        && backend::await_backend().is_some_and(|vk| vk.keeps_objects() && vk.object_store.catalog.is_some())
        && backend::shader_target().nvk_ir
}

pub(in crate::d3d12x) fn playing() -> bool {
    WARMING.load(Ordering::Relaxed) && !loading()
}

/// A title's ask got `object`: its input is listed again, and the warm-up's hold on the object, if
/// it made it, goes to the title.
pub(crate) fn asked(input: &StageInput, object: &Arc<StageObject>) {
    if !background() && let Some(noted) = NOTED.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        noted.push(input);
    }
    handoff(object);
}

pub(super) fn handoff(object: &Arc<StageObject>) {
    if background() {
        if PREFETCH.get() && HELD.len() < object_limit() {
            drop(HELD.keep(Arc::clone(object)));
        }
        return;
    }
    if WARMING.load(Ordering::Relaxed) {
        drop(HELD.hand_over(object.key()));
    }
}

/// Set once, before the title's first ask, in a process whose warm-up is on: elsewhere (the
/// precompile, or `warm_objects` off) nothing is held, so no ask is kept track of either.
static WARMING: AtomicBool = AtomicBool::new(false);
static ON_TRAIL: AtomicBool = AtomicBool::new(false);

/// The objects the warm-up made that the title has not asked for yet: the registry holds them
/// only weakly. Once the title asks for a key, the title holds its object, so the warm-up never
/// holds that key again, whichever of the two got to it first.
struct Held {
    state: Mutex<Option<HeldState>>,
    count: AtomicUsize,
}

#[derive(Default)]
struct HeldState {
    objects: HashMap<[u8; 32], Arc<StageObject>>,
    asked: HashSet<[u8; 32]>,
}

impl Held {
    const fn new() -> Self {
        Self {
            state: Mutex::new(None),
            count: AtomicUsize::new(0),
        }
    }

    fn with<T>(&self, then: impl FnOnce(&mut HeldState) -> T) -> T {
        then(
            self.state
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_or_insert_with(HeldState::default),
        )
    }

    /// Holds `object` unless the title has asked for it already. What is not held is returned, to
    /// be dropped outside the lock.
    fn keep(&self, object: Arc<StageObject>) -> Option<Arc<StageObject>> {
        self.with(|held| {
            if held.asked.contains(object.key()) {
                return Some(object);
            }
            let prev = held.objects.insert(*object.key(), object);
            self.count.store(held.objects.len(), Ordering::Relaxed);
            prev
        })
    }

    fn hand_over(&self, key: &[u8; 32]) -> Option<Arc<StageObject>> {
        self.with(|held| {
            held.asked.insert(*key);
            let prev = held.objects.remove(key);
            self.count.store(held.objects.len(), Ordering::Relaxed);
            prev
        })
    }

    fn asked(&self, key: &[u8; 32]) -> bool {
        self.with(|held| held.asked.contains(key))
    }

    fn trim(&self, limit: usize, history: &HashMap<[u8; 32], super::super::object_store::catalog::History>) {
        if self.len() <= limit {
            return;
        }
        let phase = pacing::phase();
        let mut keys = self.with(|held| held.objects.keys().copied().collect::<Vec<_>>());
        keys.sort_by_cached_key(|key| {
            history
                .get(key)
                .map_or((false, 0), |h| (h.phase >= phase, h.priority(0)))
        });
        let n = keys.len().saturating_sub(limit);
        for batch in keys[..n].chunks(64) {
            drop(self.with(|held| {
                let removed = batch
                    .iter()
                    .filter_map(|key| held.objects.remove(key))
                    .collect::<Vec<_>>();
                self.count.store(held.objects.len(), Ordering::Relaxed);
                removed
            }));
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.count.load(Ordering::Relaxed)
    }
}

static HELD: Held = Held::new();

thread_local! {
    static PREFETCH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(in crate::d3d12x) fn prefetch<T>(make: impl FnOnce() -> T) -> T {
    struct Background(bool, bool);
    impl Drop for Background {
        fn drop(&mut self) {
            pacing::BACKGROUND.set(self.0);
            PREFETCH.set(self.1);
        }
    }
    let _background = Background(pacing::BACKGROUND.replace(true), PREFETCH.replace(true));
    make()
}

pub(in crate::d3d12x) fn progress() -> Option<usize> {
    if pacing::phase() >= 3 {
        return None;
    }
    NOTED.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|n| n.seen.len().max(first_use::requested()))
}

pub(in crate::d3d12x) fn anticipate(make: impl FnOnce() -> Option<Arc<StageObject>> + Send + 'static) {
    if !WARMING.load(Ordering::Relaxed) || ON_TRAIL.load(Ordering::Relaxed) || background() {
        return;
    }
    super::super::compiler::specialize(move || {
        if ON_TRAIL.load(Ordering::Relaxed) {
            return;
        }
        prefetch(|| {
            if let Some(object) = make() && HELD.len() < object_limit() {
                drop(HELD.keep(object));
            }
        });
    });
}


/// Reading ahead needs just the keys. Only the title's listing thread rewrites the file.
pub(crate) fn listed_keys(root: &Path) -> Option<Vec<[u8; 32]>> {
    let bytes = std::fs::read(root.join(FILE)).ok()?;
    let (listed, _) = compacted(&bytes, MAX_INPUTS);
    Some(listed.iter().map(StageInput::key).collect())
}

fn previous_inputs(store: &ObjectStore) -> Vec<StageInput> {
    let Some(catalog) = &store.catalog else { return Vec::new() };
    let mut seen = HashSet::new();
    let mut listed = Vec::new();
    'stores: for (root, changed) in catalog.previous_stores() {
        let Ok(bytes) = std::fs::read(root.join(FILE)) else { continue };
        let (inputs, _) = compacted(&bytes, MAX_INPUTS);
        let replay = changed && store.layout_changed();
        for input in inputs.into_iter().rev() {
            let key = input.key();
            if !seen.contains(&key) && (store.contains(&key) || (replay && catalog.previous_spirv(&key).is_some())) {
                seen.insert(key);
                listed.push(input);
                if listed.len() == MAX_INPUTS {
                    break 'stores;
                }
            }
        }
    }
    listed.reverse();
    listed
}

fn compact(path: &Path, fallback: Option<&ObjectStore>) -> Vec<StageInput> {
    let Some(dir) = path.parent() else { return Vec::new() };
    first_use::locked(dir, || {
        let (mut listed, mut changed) = match std::fs::read(path) {
            Ok(bytes) => compacted(&bytes, MAX_INPUTS),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => (Vec::new(), false),
            Err(_) => return Vec::new(),
        };
        if listed.is_empty()
            && let Some(store) = fallback
        {
            listed = previous_inputs(store);
            changed |= !listed.is_empty();
        }
        if changed {
            let _ = first_use::replace(dir, FILE, &listed.iter().flat_map(encode).collect::<Vec<u8>>());
        }
        listed
    }).unwrap_or_default()
}

fn append(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if bytes.is_empty() {
        return Ok(());
    }
    first_use::locked(path.parent().unwrap(), || {
        let mut file = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
        first_use::append_whole(&mut file, 0, RECORD, bytes)
    })?
}

/// What could not be written stays queued, ahead of what is noted since, for the next tick.
fn write_noted(path: &Path, queue: &Mutex<Option<Noted>>) {
    let bytes = match queue.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        Some(noted) => std::mem::take(&mut noted.unwritten),
        None => return,
    };
    if let Err(why) = append(path, &bytes) {
        if let Some(noted) = queue.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            let later = std::mem::replace(&mut noted.unwritten, bytes);
            noted.unwritten.extend_from_slice(&later);
        }
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(%why, "shader objects: the made ones could not be listed yet; tried again at the next write"));
    }
}

type Key = [u8; 32];

#[derive(Default)]
pub(in crate::d3d12x) struct Flights(Mutex<HashMap<Key, Arc<AtomicBool>>>);

pub(in crate::d3d12x) struct Owner<'a> {
    flights: &'a Flights,
    key: Key,
    ready: Arc<AtomicBool>,
}

impl Drop for Owner<'_> {
    fn drop(&mut self) {
        self.flights.0.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.key);
    }
}

impl Owner<'_> {
    pub(in crate::d3d12x) fn publish(self) {
        self.ready.store(true, Ordering::Release);
    }
}

impl Flights {
    pub(in crate::d3d12x) fn start(&self, key: Key) -> Result<Owner<'_>, Arc<AtomicBool>> {
        let mut flights = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ready) = flights.get(&key) {
            return Err(ready.clone());
        }
        if let Some(ready) = Registry::global().compiled.watch(&key) {
            return Err(ready);
        }
        let ready = Arc::new(AtomicBool::new(false));
        flights.insert(key, ready.clone());
        Ok(Owner { flights: self, key, ready })
    }
}

pub(in crate::d3d12x) struct Missing {
    pub input: StageInput,
    pub content: Key,
    pub program: u32,
    prepared: Arc<super::Prepared>,
}

impl Missing {
    pub(in crate::d3d12x) fn module(&self) -> Arc<super::Spirv> {
        Arc::clone(&self.prepared.module)
    }
}

#[derive(Default)]
pub(in crate::d3d12x) struct Inspection {
    pub inputs: smallvec::SmallVec<[Key; 3]>,
    pub loaded: usize,
    pub recovered: usize,
    pub missing: usize,
    pub heavy: bool,
    pub live_only: bool,
    pub flights: Option<Arc<Flights>>,
    pub work: smallvec::SmallVec<[Missing; 3]>,
    pub waiting: smallvec::SmallVec<[Arc<AtomicBool>; 3]>,
    pub shared: usize,
    pub imported: usize,
    pub prior: usize,
    pub fallback: bool,
}

impl Inspection {
    fn shared(&mut self, content: &Key) -> Option<bool> {
        let flights = self.flights.as_ref()?;
        if let Some(ready) = flights.0.lock().unwrap_or_else(|e| e.into_inner()).get(content) {
            self.waiting.push(ready.clone());
            return Some(false);
        }
        let compiled = &Registry::global().compiled;
        if let Some(ready) = compiled.watch(content) {
            self.waiting.push(ready);
            return Some(false);
        }
        if compiled.live(content).is_some() {
            self.shared += 1;
            return Some(true);
        }
        None
    }

    fn missing(
        &mut self,
        input: &StageInput,
        program: u32,
        prepared: Arc<super::Prepared>,
        verified: bool,
    ) -> bool {
        use super::super::compiler::{JobWeight, classify_spirv};
        let Ok(words) = &prepared.module.words else { return self.retry() };
        self.missing = self.missing.max(words.len());
        self.heavy |= classify_spirv(words) == JobWeight::Heavy;
        if verified && self.flights.is_some() {
            self.work.push(Missing { input: *input, content: prepared.content, prepared, program });
        } else {
            self.fallback = true;
        }
        false
    }

    fn retry(&mut self) -> bool {
        self.fallback = true;
        false
    }

    fn prior(&mut self, make: impl FnOnce(bool) -> Option<(Arc<StageObject>, Made)>) -> bool {
        let live_only = self.live_only || HELD.len() >= object_limit();
        let Some((object, made)) = make(live_only) else { return false };
        if made == Made::Binary {
            self.loaded += 1;
            self.prior += 1;
        }
        if !live_only {
            drop(HELD.keep(object));
        }
        true
    }

    pub(in crate::d3d12x) fn revalidate(
        &mut self,
        vk: &backend::VkBackend,
        input: &StageInput,
        program: u32,
        prior: impl FnOnce(bool) -> Option<(Arc<StageObject>, Made)>,
        translate: impl FnOnce() -> Arc<super::Spirv>,
    ) -> bool {
        let key = input.key();
        self.inputs.push(key);
        let registry = Registry::global();
        if registry.has_stage(&key) {
            return true;
        }
        let store = &vk.object_store;
        let known = store.verified_spirv(&key);
        if let Some(ready) = known.as_ref().and_then(|content| self.shared(content)) {
            return ready;
        }
        if self.flights.is_some() && let Some(ready) = registry.objects.watch(&key) {
            self.waiting.push(ready);
            return false;
        }
        if self.live_only || !vk.keeps_objects() {
            return self.prior(prior) || self.retry();
        }
        let stored = vk.object_is_stored(&key);
        let result = if stored {
            if HELD.len() >= object_limit() {
                return self.retry();
            }
            restore(registry, vk, input, &|key| vk.warm_object_binary(key))
        } else {
            let Some(catalog) = &store.catalog else { return self.retry() };
            let (spirv, prepared) = if let Some(digest) = known.filter(|digest| vk.object_is_stored_by_spirv(digest)) {
                (digest, None)
            } else {
                let Ok(stage) = registry.prepare(key, input, translate) else { return self.retry() };
                let digest = stage.content;
                catalog.associate(&key, &stage.module.proofs, &digest);
                let verified = store.verified_spirv(&key) == Some(digest);
                if verified && let Some(ready) = self.shared(&digest) {
                    return ready;
                }
                if !vk.object_is_stored_by_spirv(&digest) && !store.peer_has_spirv(&digest) {
                    return self.prior(prior) || self.missing(input, program, stage, verified);
                }
                (digest, Some(stage))
            };
            if HELD.len() >= object_limit() {
                return self.retry();
            }
            let words = prepared.as_ref().and_then(|stage| stage.module.words.as_deref().ok());
            let result = restore_spirv(registry, vk, vk, input, spirv, words, &|_| None);
            if matches!(&result, Ok((_, Made::Binary))) {
                store.restore_primary(&key, &spirv);
            } else if result.is_err() && let Some(stage) = prepared {
                let verified = store.verified_spirv(&key) == Some(spirv);
                return self.prior(prior) || self.missing(input, program, stage, verified);
            }
            result
        };
        let Ok((object, made)) = result else { return self.prior(prior) || self.retry() };
        if made == Made::Binary {
            self.loaded += 1;
            self.recovered += usize::from(!stored);
        }
        drop(HELD.keep(object));
        true
    }
}

pub(in crate::d3d12x) fn current_ready(vk: &backend::VkBackend, input: &StageInput) -> bool {
    let key = input.key();
    let registry = Registry::global();
    registry.has_stage(&key)
        || vk.object_is_stored(&key)
        || vk.object_store.verified_spirv(&key).is_some_and(|content| {
            registry.compiled.live(&content).is_some() || vk.object_is_stored_by_spirv(&content)
        })
}

pub(in crate::d3d12x) fn recover_prior(
    vk: &backend::VkBackend,
    input: &StageInput,
    live_only: bool,
    check_layout: bool,
    previous_available: impl FnOnce() -> bool,
    translate: impl FnOnce() -> Arc<super::Spirv>,
) -> Option<(Arc<StageObject>, Made)> {
    let key = input.key();
    let registry = Registry::global();
    if let Some(object) = registry.objects.live(&key) {
        return Some((object, Made::Registry));
    }
    if live_only || !vk.keeps_objects() {
        return None;
    }
    let store = &vk.object_store;
    let known = store.verified_spirv(&key);
    if let Some(content) = known {
        if vk.object_is_stored_by_spirv(&content) {
            return restore_spirv(registry, vk, vk, input, content, None, &|_| None).ok();
        }
        if !store.peer_has_spirv(&content) {
            return None;
        }
    } else if !store.has_prior_binary(&key) && !previous_available() {
        return None;
    }
    let catalog = store.catalog.as_ref()?;
    let prepared = registry.prepare(key, input, translate).ok()?;
    let module = &prepared.module;
    if module.proofs.is_empty() {
        return None;
    }
    let words = module.words.as_deref().ok()?;
    if check_layout && !super::super::object_store::set_zero_only(words) {
        return None;
    }
    let content = prepared.content;
    if !vk.object_is_stored_by_spirv(&content) && !store.peer_has_spirv(&content) {
        return None;
    }
    catalog.associate(&key, &module.proofs, &content);
    if store.verified_spirv(&key) != Some(content) {
        return None;
    }
    let result = restore_spirv(registry, vk, vk, input, content, Some(words), &|_| None).ok()?;
    store.restore_primary(&key, &content);
    Some(result)
}

pub(in crate::d3d12x) fn restore_kernel(vk: &backend::VkBackend, words: &[u32]) {
    let input = super::internal_input(vk, words);
    let key = input.key();
    if HELD.asked(&key) || HELD.len() >= object_limit() {
        return;
    }
    let content = input.spirv_key(words);
    let recover = if vk.object_is_stored(&key) {
        None
    } else if vk.object_is_stored_by_spirv(&content) || vk.object_store.peer_has_spirv(&content) {
        Some(words)
    } else {
        return;
    };
    let stored = |key: &[u8; 32]| vk.warm_object_binary(key);
    if let Ok((object, _)) = restore_spirv(Registry::global(), vk, vk, &input, content, recover, &stored) {
        drop(HELD.keep(object));
    }
}

fn restore_spirv(
    registry: &Arc<Registry>,
    maker: &dyn Maker,
    vk: &backend::VkBackend,
    input: &StageInput,
    spirv: [u8; 32],
    words: Option<&[u32]>,
    stored: &dyn Fn(&[u8; 32]) -> Option<Vec<u8>>,
) -> Result<(Arc<StageObject>, Made), String> {
    let key = input.key();
    registry.get_or_make(key, input, |_| {
        registry.compiled.get_or_make(spirv, registry, || {
            let direct = if words.is_none() { stored(&key) } else { None };
            let binary = direct.or_else(|| vk.stored_object_by_spirv(&spirv));
            let shader = if let Some(binary) = binary {
                maker.create(&input.desc(backend::ShaderCode::Binary(&binary)))?
            } else {
                vk.object_store.recover(vk, input, &spirv, words.ok_or_else(String::new)?).ok_or_else(String::new)?
            };
            Ok((registry.compiled(shader, Some(spirv)), Made::Binary))
        })
    })
}

fn restore(
    registry: &Arc<Registry>,
    maker: &dyn Maker,
    input: &StageInput,
    stored: &dyn Fn(&[u8; 32]) -> Option<Vec<u8>>,
) -> Result<(Arc<StageObject>, Made), String> {
    let key = input.key();
    if let Some(vk) = maker.device().filter(|vk| vk.keeps_objects()) {
        let replay = if vk.object_store.layout_changed()
            && vk.ctx.host().shader_target().is_some_and(|target| target.nvk_ir)
            && !vk.object_is_stored(&key)
        {
            vk.object_store.catalog.as_ref().and_then(|catalog| catalog.replay(input))
        } else {
            None
        };
        if let Some(spirv) = replay.as_ref().map(|r| r.0).or_else(|| vk.object_store.verified_spirv(&key)) {
            let words = replay.as_ref().map(|r| r.1.as_slice());
            return restore_spirv(registry, maker, vk, input, spirv, words, stored);
        }
    }
    let none = |_: &[u8; 32]| None;
    let untranslated = || super::Spirv::plain(Err(String::new()));
    stage_in(registry, maker, input, stored, &none, &untranslated, Asker::WarmUp)
}

/// Makes each of `inputs` from its stored binary on `threads` threads and gives each object made
/// to `held`, stopping early once `held.len() >= limit`. Returns `(made, scanned)` so callers can
/// scan past missing binaries without wasting the startup warm-up budget.
fn make_up_to(
    registry: &Arc<Registry>,
    maker: &(dyn Maker + Sync),
    inputs: &[StageInput],
    stored: &(dyn Fn(&[u8; 32]) -> Option<Vec<u8>> + Sync),
    threads: usize,
    held: &Held,
    passed: &AtomicUsize,
    limit: usize,
) -> (usize, usize) {
    let made = AtomicUsize::new(0);
    let next = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads.clamp(1, inputs.len().max(1)) {
            scope.spawn(|| {
                while held.len() < limit {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    let Some(input) = inputs.get(idx) else {
                        break;
                    };
                    if held.asked(&input.key()) {
                        continue;
                    }
                    match restore(registry, maker, input, stored) {
                        Ok((object, how)) => {
                            drop(held.keep(object));
                            if how == Made::Binary {
                                made.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        Err(_) => {
                            passed.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            });
        }
    });
    (made.into_inner(), next.into_inner().min(inputs.len()))
}

/// Makes each of `inputs` from its stored binary on `threads` threads and gives each object made
/// to `held`. An input with no stored binary, or one the driver refuses, is counted in `passed`
/// and left to the title.
fn make(
    registry: &Arc<Registry>,
    maker: &(dyn Maker + Sync),
    inputs: &[StageInput],
    stored: &(dyn Fn(&[u8; 32]) -> Option<Vec<u8>> + Sync),
    threads: usize,
    held: &Held,
    passed: &AtomicUsize,
) -> usize {
    make_up_to(registry, maker, inputs, stored, threads, held, passed, usize::MAX).0
}

fn restore_later(vk: &backend::VkBackend, mut later: Vec<(usize, StageInput)>) {
    use std::time::{Duration, Instant};
    if later.is_empty() {
        return;
    }
    later.sort_unstable_by_key(|&(rank, _)| rank);
    let limit = (object_limit() / 8).min(256);
    let deadline = Instant::now() + Duration::from_secs(300);
    let mut kept = 0;
    let mut restored = 0;
    'next: for (_, input) in later {
        let key = input.key();
        loop {
            if kept >= limit || !vk.keeps_objects() || Instant::now() >= deadline {
                break 'next;
            }
            if HELD.asked(&key) {
                continue 'next;
            }
            if can_follow() && HELD.len() < object_limit() * 7 / 8 {
                break;
            }
            std::thread::park_timeout(Duration::from_millis(125));
        }
        if vk.object_is_stored(&key)
            && let Ok((object, how)) = prefetch(|| restore(Registry::global(), vk, &input, &|key| vk.warm_object_binary(key)))
            && HELD.keep(object).is_none()
        {
            kept += 1;
            restored += usize::from(how == Made::Binary);
        }
    }
    tracing::info!(restored, "NVK restored gameplay shaders beyond the opening path");
}

const AHEAD_AGAIN: std::time::Duration = std::time::Duration::from_secs(60);
const AHEAD_NEEDS: u64 = 2 << 30;

fn keep_known(vk: &'static backend::VkBackend) {
    let store = &vk.object_store;
    let Some(catalog) = store.catalog.as_ref().filter(|_| vk.keeps_objects()) else { return };
    let started = std::time::Instant::now();
    let (uses, ..) = first_use::uses();
    let mut seen = HashSet::new();
    let mut contents = Vec::new();
    for uses in uses.chunks(128) {
        let jobs: Vec<_> = uses.iter().map(|one| one.key).collect();
        contents.extend(catalog.built_objects(&jobs).into_iter().filter(|content| seen.insert(*content)));
    }
    drop(seen);
    while available() < AHEAD_NEEDS {
        std::thread::park_timeout(AHEAD_AGAIN);
    }
    let (mut files, mut bytes) = (0u64, 0);
    for (at, content) in contents.iter().enumerate() {
        if let Some(size) = store.keep_ahead(content) {
            files += 1;
            bytes += size;
        } else if store.keeps_no_more() {
            break;
        }
        if at % 64 == 63 {
            std::thread::park_timeout(std::time::Duration::from_millis(2));
        }
    }
    tracing::info!(
        uses = uses.len(),
        objects = contents.len(),
        files,
        mb = bytes >> 20,
        ms = started.elapsed().as_millis() as u64,
        "shader objects: the known ones kept in memory for the title"
    );
}

/// Starts listing the objects the title makes, and with `warm` makes the ones earlier runs listed
/// once the device is up. Called once, by the title's process only: the precompile makes its
/// objects through the same path and must not list them.
pub fn start(warm: bool, game: &Path, smart: bool) {
    let game = game.to_owned();
    WARMING.store(warm, Ordering::Relaxed);
    *NOTED.lock().unwrap_or_else(|e| e.into_inner()) = Some(Noted::default());
    if warm {
        pipeline::plan::open();
    }
    let threads = std::thread::available_parallelism().map_or(1, |n| (n.get() / 2).clamp(1, 8));
    let spawned = pengvin_linux::thread::spawn(
        pengvin_linux::thread::Class::Background,
        "pengvin-objects-list",
        0,
        move || {
            let Some(vk) = backend::await_backend() else { return };
            let nvk = warm && backend::shader_target().nvk_ir && vk.keeps_objects();
            let catalog = vk.object_store.catalog.as_ref().filter(|_| nvk);
            let collecting = catalog.map(|_| first_use::collect_sources());
            let path = vk.object_store_root().join(FILE);
            let first = !path.metadata().is_ok_and(|m| m.len() >= RECORD as u64);
            let mut listed = compact(&path, warm.then_some(&vk.object_store));
            let minimum = lookahead::FIRST_PASS;
            let generation = vk.ctx.host().shader_facts.nvk_shader_version;
            let mut trail = catalog.and_then(|catalog| lookahead::Trail::read(catalog, generation, &listed));
            let mut later = Vec::new();
            let predict = if let (Some(trail), Some(catalog)) = (&mut trail, catalog) {
                ON_TRAIL.store(true, Ordering::Relaxed);
                let stages = trail.stages();
                let all = listed.len();
                listed.retain(|input| {
                    let key = input.key();
                    if stages.contains(&key) {
                        return true;
                    }
                    if let Some(rank) = trail.late_rank(&key) {
                        later.push((rank, *input));
                    }
                    false
                });
                let remaining = trail.remaining();
                let ready = remaining == 0;
                let predict = trail.retain_missing() && available() >= 6 << 30;
                if predict && !ready && catalog.needs_playback(generation, 1) {
                    listed.retain(|input| trail.direct(&input.key()));
                }
                tracing::info!(all, selected = listed.len(), remaining, ready, "NVK warming the last path to gameplay");
                predict
            } else {
                nvk && (first || listed.len() < minimum
                    || catalog.is_some_and(|catalog| catalog.needs_playback(generation, minimum))
                    || listed.iter().any(|input| !vk.object_is_stored(&input.key())))
            };
            drop(collecting);
            if predict || (smart && trail.is_none()) {
                let launched = pengvin_linux::thread::spawn(
                    pengvin_linux::thread::Class::Background,
                    "shader-idle",
                    0,
                    move || {
                        pacing::BACKGROUND.set(true);
                        let _ = pengvin_linux::thread::fall_behind();
                        if predict {
                            crate::topology::pin_background_worker();
                        }
                        let result = match trail {
                            Some(trail) => trail.run(&game),
                            None => super::super::precompile::smart::background(&game, predict, smart),
                        };
                        if let Err(why) = result {
                            ON_TRAIL.store(false, Ordering::Relaxed);
                            tracing::warn!(%why,"background shaders left to the title");
                        }
                    },
                );
                if let Err(why) = launched {
                    ON_TRAIL.store(false, Ordering::Relaxed);
                    tracing::warn!(%why,"no background shader worker");
                }
            }
            if warm && (!listed.is_empty() || !later.is_empty()) {
                let spawned = pengvin_linux::thread::spawn(
                    pengvin_linux::thread::Class::Background,
                    "pengvin-objects-warm",
                    0,
                    move || {
                        use crate::d3d12x::accounts::{heap_usage, mb, process_rss};
                        // Startup runs concurrently. These are process snapshots, not per-object costs.
                        let rss_before = process_rss().total.map(mb);
                        let heaps_before = heap_usage();
                        let started = std::time::Instant::now();
                        let passed = AtomicUsize::new(0);
                        let history = vk
                            .object_store
                            .catalog
                            .as_ref()
                            .map(|c| c.history())
                            .unwrap_or_default();
                        if vk.ctx.extensions.generated_compute {
                            let replaced: HashSet<_> = listed.iter().filter_map(|input| {
                                let direct = input.direct()?;
                                vk.object_is_stored(&input.key()).then(|| direct.key())
                            }).collect();
                            listed.retain(|input| !replaced.contains(&input.key()));
                        }
                        listed.reverse();
                        listed.sort_by_cached_key(|input| {
                            history
                                .get(&input.key())
                                .map_or((u8::MAX, usize::MAX, std::cmp::Reverse(0)), |h| {
                                    (h.phase, h.position / 128, std::cmp::Reverse(h.priority(0)))
                                })
                        });
                        let warm_up = |inputs: &[StageInput], threads| {
                            make(Registry::global(), vk, inputs, &|key| vk.warm_object_binary(key), threads, &HELD, &passed)
                        };
                        let startup_limit = object_limit();
                        let (warmed, scanned) = make_up_to(
                            Registry::global(),
                            vk,
                            &listed,
                            &|key| vk.warm_object_binary(key),
                            threads,
                            &HELD,
                            &passed,
                            startup_limit,
                        );
                        let elapsed = started.elapsed();
                        let heaps_after = heap_usage();
                        tracing::info!(
                            rss_before_mib = rss_before,
                            rss_after_mib = process_rss().total.map(mb),
                            device_heap_before_mib = heaps_before.map(|(device, _)| mb(device)),
                            device_heap_after_mib = heaps_after.map(|(device, _)| mb(device)),
                            host_heap_before_mib = heaps_before.map(|(_, host)| mb(host)),
                            host_heap_after_mib = heaps_after.map(|(_, host)| mb(host)),
                            listed = listed.len(),
                            attempted = scanned,
                            warmed,
                            held = HELD.len(),
                            passed = passed.load(Ordering::Relaxed),
                            threads,
                            ms = elapsed.as_millis() as u64,
                            "shader objects: restored from stored binaries at startup"
                        );
                        for batch in listed[scanned..].chunks(64) {
                            while HELD.len() + batch.len() > object_limit() {
                                std::thread::park_timeout(std::time::Duration::from_secs(1));
                            }
                            yield_to_title();
                            warm_up(batch, 1);
                        }
                        restore_later(vk, later);
                    },
                );
                if let Err(why) = spawned {
                    tracing::warn!(%why, "shader objects: no thread to make the listed ones with");
                }
            }
            if warm && let Err(why) = pengvin_linux::thread::spawn(
                pengvin_linux::thread::Class::Background,
                "pipeline-plans",
                0,
                move || pipeline::plan::run(vk),
            ) {
                tracing::warn!(%why, "pipelines: no thread to plan the known ones with");
            }
            if warm && let Err(why) = pengvin_linux::thread::spawn(
                pengvin_linux::thread::Class::Background,
                "shader-ahead",
                0,
                move || keep_known(vk),
            ) {
                tracing::warn!(%why, "shader objects: no thread to keep the known ones in memory with");
            }
            if nvk {
                prefetch(|| super::super::kernels::warm(vk));
            }
            vk.warm_families(warm);
            loop {
                if warm && HELD.len() > 256 {
                    let cap = object_limit();
                    if HELD.len() > cap
                        && let Some(catalog) = &vk.object_store.catalog
                    {
                        HELD.trim(cap, &catalog.history());
                    }
                }
                write_noted(&path, &NOTED);
                std::thread::park_timeout(std::time::Duration::from_secs(2));
            }
        },
    );
    if let Err(why) = spawned {
        tracing::warn!(%why, "shader objects: no thread to list the made ones with");
    }
}
