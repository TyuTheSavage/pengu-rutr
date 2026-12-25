use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;
use std::sync::{Arc, OnceLock, Weak, mpsc};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use pengvin_probe::Mutex;

use crate::vk::host::Descriptors;
use super::object_store;
use super::objects::warm;
use super::pipeline::{self, CompactCompute, Targets};
use super::precompile::hex;

const USES: &str = "first-use.bin";
const MASKED: &str = "first-use-masked.bin";
pub(crate) const ROOTS: &str = "native-roots.bin";
const ORIGINS: &str = "origins.bin";
const STAGES: &str = "native-stages.bin";
const USES_MAGIC: &[u8; 8] = b"PVUSES02";
const MASKED_MAGIC: &[u8; 8] = b"PVUSEM02";
const ROOTS_MAGIC: &[u8; 8] = b"PVROOT01";
const ORIGINS_MAGIC: &[u8; 8] = b"PVORIG01";
const STAGES_MAGIC: &[u8; 8] = b"PVSTAG01";
const PRECOMPILED: &str = "first-uses-precompiled.bin";
const PRECOMPILED_MAGIC: &[u8; 8] = b"PVPREC01";
const SHIPPED_USES: &[u8] = include_bytes!("../../../../first-uses/first-use.bin");
const SHIPPED_MASKED: &[u8] = include_bytes!("../../../../first-uses/first-use-masked.bin");
const SHIPPED_ROOTS: &[u8] = include_bytes!("../../../../first-uses/native-roots.bin");
const SHIPPED_ORIGINS: &[u8] = include_bytes!("../../../../first-uses/origins.bin");
const TARGETS: usize = 1 + 4 * 12;
const USE_RECORD: usize = 1 + 32 + 32 + TARGETS;
const ROOT_RECORD: usize = 37;
const STAGE_RECORD: usize = 32 + 16;
const ORIGIN_HEAD: usize = 32 + 1 + 4;

pub(crate) const GRAPHICS: u8 = 0;
pub(crate) const COMPUTE: u8 = 1;
pub(crate) const COUNTED: u8 = 2;
const COUNTED_GRAPHICS: u8 = 3;

pub(crate) const NATIVE: u8 = 0;
pub(crate) const STREAM: u8 = 1;
pub(crate) const DERIVED: u8 = 2;
pub(crate) const PLAIN_GRAPHICS: u8 = 3;
pub(crate) const PLAIN_COMPUTE: u8 = 4;

pub(crate) struct Use {
    pub kind: u8,
    pub key: [u8; 32],
    pub origin: Option<[u8; 32]>,
    pub targets: Targets,
}

pub(super) type Request = [u8; 34 + TARGETS];

fn request(origin: [u8; 32], kind: u8, targets: &Targets) -> Request {
    let mut out = [0; 34 + TARGETS];
    out[..32].copy_from_slice(&origin);
    out[32] = kind;
    out[33] = u8::from(targets.masked) | (u8::from(targets.mesh_statistics) << 1);
    out[34..].copy_from_slice(&targets_bytes(targets));
    out
}

impl Use {
    pub(super) fn request(&self) -> Option<Request> {
        Some(request(self.origin?, self.kind, &self.targets))
    }

    pub(super) fn from_request(bytes: Request) -> Option<Self> {
        let origin = key(&bytes);
        let kind = bytes[32];
        if origin == [0; 32] || !matches!(kind, GRAPHICS | COMPUTE | COUNTED) || bytes[33] > 3 {
            return None;
        }
        let targets = Targets {
            masked: bytes[33] & 1 != 0,
            mesh_statistics: bytes[33] & 2 != 0,
            ..targets_from(&bytes[34..])?
        };
        Some(Self { kind, key: [0; 32], origin: Some(origin), targets })
    }
}

pub(super) struct Visit {
    pub id: Request,
    pub key: [u8; 32],
    pub moment: Option<(u64, u8)>,
}

pub(super) type Playback = [HashMap<Request, usize>; 3];

pub(super) fn bundled_requests(playback: &Playback) -> HashMap<Request, usize> {
    let mut uses: Vec<_> = both_uses(SHIPPED_USES, SHIPPED_MASKED).collect();
    to_host(&mut uses);
    let seen: HashSet<_> = playback.iter().flat_map(|run| run.keys().map(|id| &id[..34])).collect();
    let mut order = HashMap::with_capacity(uses.len());
    for (at, id) in uses.iter().filter_map(Use::request).enumerate() {
        if !seen.contains(&id[..34]) || playback.iter().any(|run| run.contains_key(&id)) {
            order.entry(id).or_insert(at);
        }
    }
    order
}

pub(super) fn playback(requests: [Vec<Request>; 3], uses: &mut Vec<Use>) -> Playback {
    if requests.iter().all(Vec::is_empty) {
        return Default::default();
    }
    let mut known: HashSet<_> = uses.iter().filter_map(Use::request).collect();
    requests.map(|run| {
        let mut ordered = HashMap::new();
        let mut previous: Vec<_> = run.into_iter().filter_map(Use::from_request).collect();
        to_host(&mut previous);
        for u in previous {
            let Some(id) = u.request() else { continue };
            let slot = ordered.len();
            ordered.entry(id).or_insert(slot);
            if known.insert(id) {
                uses.push(u);
            }
        }
        ordered
    })
}

pub(crate) struct Origin {
    pub(super) id: [u8; 32],
    kind: u8,
    payload: Box<[u8]>,
    base: Option<Arc<Origin>>,
}

impl Origin {
    pub(crate) fn native(source: [u8; 32]) -> Arc<Self> {
        Arc::new(Self {
            id: source,
            kind: NATIVE,
            payload: Box::default(),
            base: None,
        })
    }

    pub(super) fn archived(&self) -> bool {
        self.kind == NATIVE
    }

    pub(crate) fn recorded(kind: u8, payload: Vec<u8>) -> Arc<Self> {
        let id = origin_id(kind, &payload);
        let known = JOURNAL
            .get()
            .is_some_and(|j| j.lock().unwrap_or_else(|e| e.into_inner()).origins.contains(&id));
        Arc::new(Self {
            id,
            kind,
            payload: if known { Box::default() } else { payload.into() },
            base: None,
        })
    }

    pub(crate) fn derived(base: &Arc<Origin>, patches: &[u8]) -> Arc<Self> {
        let mut payload = Vec::with_capacity(32 + patches.len());
        payload.extend_from_slice(&base.id);
        payload.extend_from_slice(patches);
        Arc::new(Self {
            id: origin_id(DERIVED, &payload),
            kind: DERIVED,
            payload: payload.into(),
            base: Some(Arc::clone(base)),
        })
    }
}

fn origin_id(kind: u8, payload: &[u8]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"pipeline origin");
    h.update(&[kind]);
    h.update(payload);
    *h.finalize().as_bytes()
}

pub(crate) enum Pending {
    Graphics(Box<pipeline::FirstGraphics>, Option<Arc<Origin>>),
    Compute(Arc<CompactCompute>, bool, Option<Arc<Origin>>),
    Root([u8; 32], Option<u32>, Option<[u8; 16]>),
}

impl Pending {
    fn direct(&self) -> Option<Request> {
        match self {
            Self::Graphics(first, Some(origin)) => Some(request(origin.id, GRAPHICS, &first.direct_targets()?)),
            Self::Compute(_, counted, Some(origin)) => {
                let kind = if *counted { COUNTED } else { COMPUTE };
                Some(request(origin.id, kind, &Targets::default()))
            }
            _ => None,
        }
    }
}

struct Journal {
    requested: HashMap<Request, i64>,
    uses: HashMap<[u8; 32], bool>,
    earlier: HashSet<[u8; 32]>,
    roots: HashMap<[u8; 32], Option<u32>>,
    origins: HashSet<[u8; 32]>,
    stages: HashSet<[u8; 32]>,
    uses_ok: bool,
    masked_ok: bool,
    roots_ok: bool,
    origins_ok: bool,
    stages_ok: bool,
}

static JOURNAL: OnceLock<Mutex<Journal>> = OnceLock::new();
static PENDING: Mutex<Queue> = Mutex::new(Queue { items: Vec::new(), scheduled: false, next: 0 });
static REQUESTED: AtomicUsize = AtomicUsize::new(0);

struct Queue {
    items: Vec<(Pending, (u64, u8), bool)>,
    scheduled: bool,
    next: i64,
}

struct Watch {
    sources: HashMap<[u8; 32], Mutex<Weak<CompactCompute>>>,
    tx: mpsc::SyncSender<Option<Request>>,
    missed: AtomicBool,
}

pub(super) struct LiveRequests {
    watch: Arc<Watch>,
    rx: mpsc::Receiver<Option<Request>>,
}

impl LiveRequests {
    pub(super) fn pending(&self) -> impl Iterator<Item = Request> + '_ {
        let mut earlier = Vec::new();
        if self.watch.missed.swap(false, Ordering::AcqRel) && let Some(journal) = JOURNAL.get() {
            let j = journal.lock().unwrap_or_else(|e| e.into_inner());
            earlier.extend(j.requested.iter().map(|(&id, &position)| (position, id)));
            drop(j);
            earlier.sort_unstable_by_key(|&(position, _)| position);
        }
        earlier.into_iter().map(|(_, id)| id).chain(self.rx.try_iter().flatten())
    }

    pub(super) fn wait(&self, timeout: std::time::Duration) -> Result<Option<Request>, mpsc::RecvTimeoutError> {
        if self.watch.missed.load(Ordering::Acquire) {
            return Ok(None);
        }
        self.rx.recv_timeout(timeout)
    }

    pub(super) fn program(&self, id: &Request) -> Option<Weak<CompactCompute>> {
        let slot = self.watch.sources.get(&id[..32])?;
        let program = slot.lock().unwrap_or_else(|e| e.into_inner());
        (program.strong_count() != 0).then(|| program.clone())
    }
}

pub(super) type Opening = Mutex<HashMap<[u8; 32], Weak<CompactCompute>>>;

static OPENING: OnceLock<Weak<Opening>> = OnceLock::new();
static WATCH: OnceLock<Weak<Watch>> = OnceLock::new();

pub(super) fn collect_sources() -> Arc<Opening> {
    let opening = Arc::new(Mutex::new(HashMap::new()));
    let _ = OPENING.set(Arc::downgrade(&opening));
    opening
}

pub(super) fn created(source: [u8; 32], program: &Arc<CompactCompute>) {
    if WATCH.get().is_none() && let Some(opening) = OPENING.get().and_then(Weak::upgrade) {
        let mut programs = opening.lock().unwrap_or_else(|e| e.into_inner());
        if WATCH.get().is_none() {
            if programs.len() < 8192 || programs.contains_key(&source) {
                programs.insert(source, Arc::downgrade(program));
            }
            return;
        }
    }
    if let Some(watch) = WATCH.get().and_then(Weak::upgrade)
        && let Some(slot) = watch.sources.get(&source)
    {
        *slot.lock().unwrap_or_else(|e| e.into_inner()) = Arc::downgrade(program);
        let _ = watch.tx.try_send(None);
    }
}

pub(super) fn live_requests(sources: HashSet<[u8; 32]>) -> LiveRequests {
    let (tx, rx) = mpsc::sync_channel(512);
    let opening = OPENING.get().and_then(Weak::upgrade);
    let programs = opening.as_ref().map(|list| list.lock().unwrap_or_else(|e| e.into_inner()));
    let sources = sources.into_iter().map(|source| {
        let program = programs.as_ref().and_then(|list| list.get(&source)).cloned().unwrap_or_default();
        (source, Mutex::new(program))
    }).collect();
    let watch = Arc::new(Watch { sources, tx, missed: AtomicBool::new(true) });
    let _ = WATCH.set(Arc::downgrade(&watch));
    LiveRequests { watch, rx }
}

pub(super) fn requested() -> usize {
    REQUESTED.load(Ordering::Relaxed)
}

#[derive(Default, PartialEq)]
pub(crate) struct UsesSnapshot {
    plain: Option<Vec<u8>>,
    masked: Option<Vec<u8>>,
}

fn fixed(size: usize) -> impl Fn(&[u8]) -> usize {
    move |body| body.len() / size * size
}

fn origins_whole(body: &[u8]) -> usize {
    parse_origins(body).map(|(_, _, payload)| ORIGIN_HEAD + payload.len()).sum()
}

/// The sibling lock file serializes the journal's initialization, repair, appends and
/// rewrites across processes. It is never renamed, unlike the journal files.
const LOCK: &str = "first-use.lock";

pub(super) fn locked<T>(dir: &std::path::Path, f: impl FnOnce() -> T) -> std::io::Result<T> {
    std::fs::create_dir_all(dir)?;
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(false)
        .open(dir.join(LOCK))?;
    lock.lock()?;
    Ok(f())
}

fn records(name: &str, magic: &[u8; 8], whole: impl Fn(&[u8]) -> usize) -> (Vec<u8>, bool) {
    records_in(&super::object_store::shaders_dir(), name, magic, whole)
}

pub(super) fn records_in(
    dir: &Path,
    name: &str,
    magic: &[u8; 8],
    whole: impl Fn(&[u8]) -> usize,
) -> (Vec<u8>, bool) {
    let path = dir.join(name);
    locked(dir, || {
        let mut data = Vec::new();
        match File::open(&path) {
            // Only create on NotFound; recreating on other open errors (e.g. EACCES) would truncate an existing journal.
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => return (Vec::new(), false),
            // std retains partial bytes on read error; falling through would `set_len`-truncate a good journal.
            Ok(mut f) => {
                if f.read_to_end(&mut data).is_err() {
                    return (Vec::new(), false);
                }
            }
        }
        let ok = if data.starts_with(magic) {
            data.drain(..magic.len());
            data.truncate(whole(&data));
            let end = (magic.len() + data.len()) as u64;
            std::fs::OpenOptions::new().write(true).open(&path).and_then(|f| f.set_len(end)).is_ok()
        } else {
            data.clear();
            File::create(&path).and_then(|mut f| f.write_all(magic)).is_ok()
        };
        (data, ok)
    })
    .unwrap_or_default()
}

pub(super) fn append_fixed(dir: &Path, name: &str, magic: &[u8; 8], stride: usize, bytes: &[u8]) -> bool {
    locked(dir, || {
        let mut file = std::fs::OpenOptions::new().read(true).append(true).open(dir.join(name)).ok()?;
        let mut header = [0; 8];
        file.read_exact(&mut header).ok()?;
        (&header == magic).then(|| append_whole(&mut file, header.len(), stride, bytes).ok()).flatten()
    }).ok().flatten().is_some()
}

pub(super) fn append_whole(file: &mut File, header: usize, stride: usize, bytes: &[u8]) -> std::io::Result<()> {
    let len = file.metadata()?.len();
    let end = len - len.saturating_sub(header as u64) % stride as u64;
    if end != len {
        file.set_len(end)?;
    }
    file.write_all(bytes).inspect_err(|_| {
        let _ = file.set_len(end);
    })
}

fn read_only(name: &str, magic: &[u8; 8]) -> Vec<u8> {
    let data = std::fs::read(super::object_store::shaders_dir().join(name)).unwrap_or_default();
    if data.starts_with(magic) {
        data[magic.len()..].to_vec()
    } else {
        Vec::new()
    }
}

fn key(bytes: &[u8]) -> [u8; 32] {
    bytes[..32].try_into().unwrap()
}

fn word(bytes: &[u8], k: usize) -> u32 {
    u32::from_le_bytes(bytes[4 * k..4 * k + 4].try_into().unwrap())
}

/// The topology word of a use drawn through our rect stage, as journals have held it since `U80j`.
const RECT_RECORD: u32 = 5;

fn targets_bytes(t: &Targets) -> [u8; TARGETS] {
    let mut out = [0u8; TARGETS];
    out[0] = t.count;
    let rest = [t.depth, t.stencil, t.samples, if t.rect { RECT_RECORD } else { t.topology_type }];
    for (k, w) in t.colors.iter().chain(&rest).enumerate() {
        out[1 + 4 * k..5 + 4 * k].copy_from_slice(&w.to_le_bytes());
    }
    out
}

fn targets_from(bytes: &[u8]) -> Option<Targets> {
    let w = &bytes[1..];
    let colors: [u32; 8] = std::array::from_fn(|k| word(w, k));
    (usize::from(bytes[0]) <= colors.len()).then(|| Targets {
        colors,
        count: bytes[0],
        mesh_statistics: false,
        mesh_rows: false,
        mesh_table: false,
        depth: word(w, 8),
        stencil: word(w, 9),
        samples: word(w, 10),
        topology_type: match word(w, 11) {
            RECT_RECORD => super::backend::topology_type(super::backend::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST),
            topology_type => topology_type,
        },
        rect: word(w, 11) == RECT_RECORD,
        masked: false,
    })
}

fn parse_use(r: &[u8], masked: bool) -> Option<Use> {
    let origin = key(&r[33..65]);
    Some(Use {
        kind: if r[0] == COUNTED_GRAPHICS { GRAPHICS } else { r[0] },
        key: key(&r[1..33]),
        origin: (origin != [0; 32]).then_some(origin),
        targets: Targets {
            masked,
            mesh_statistics: r[0] == COUNTED_GRAPHICS,
            ..targets_from(&r[65..USE_RECORD])?
        },
    })
}

fn parse_uses<'a>(name: &'static str, body: &'a [u8]) -> impl Iterator<Item = Use> + 'a {
    let masked = name == MASKED;
    let records = body.as_chunks::<USE_RECORD>().0.iter();
    let unread = records.clone().filter(|r| parse_use(*r, masked).is_none()).count();
    if unread != 0 {
        tracing::warn!(
            unread,
            of = records.len(),
            "{name} holds records that name more colour targets than a pipeline has: left out"
        );
    }
    records.filter_map(move |r| parse_use(r, masked))
}

fn both_uses<'a>(plain: &'a [u8], masked: &'a [u8]) -> impl Iterator<Item = Use> + 'a {
    parse_uses(USES, use_body(plain, USES_MAGIC)).chain(parse_uses(MASKED, use_body(masked, MASKED_MAGIC)))
}

fn use_bytes(out: &mut Vec<u8>, kind: u8, key: &[u8; 32], origin: Option<[u8; 32]>, targets: &Targets) {
    out.push(if targets.mesh_statistics { COUNTED_GRAPHICS } else { kind });
    out.extend_from_slice(key);
    out.extend_from_slice(&origin.unwrap_or([0; 32]));
    out.extend_from_slice(&targets_bytes(targets));
}

fn parse_roots(body: &[u8]) -> impl Iterator<Item = ([u8; 32], Option<u32>)> + '_ {
    body.as_chunks::<ROOT_RECORD>().0.iter().map(|r| (key(r), (r[32] != 0).then(|| word(&r[33..], 0))))
}

fn root_bytes(out: &mut Vec<u8>, source: &[u8; 32], flags: Option<u32>) {
    out.extend_from_slice(source);
    out.push(u8::from(flags.is_some()));
    out.extend_from_slice(&flags.unwrap_or(0).to_le_bytes());
}

fn origin_bytes(out: &mut Vec<u8>, id: &[u8; 32], kind: u8, payload: &[u8]) {
    out.extend_from_slice(id);
    out.push(kind);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
}

fn parse_origins(body: &[u8]) -> impl Iterator<Item = ([u8; 32], u8, &[u8])> {
    let mut at = 0;
    std::iter::from_fn(move || {
        let head = body.get(at..at + ORIGIN_HEAD)?;
        let len = u32::from_le_bytes(head[33..37].try_into().unwrap()) as usize;
        let payload = body.get(at + ORIGIN_HEAD..at + ORIGIN_HEAD + len)?;
        at += ORIGIN_HEAD + len;
        Some((key(head), head[32], payload))
    })
}

fn journal() -> &'static Mutex<Journal> {
    JOURNAL.get_or_init(|| {
        let mut known = HashMap::new();
        let mut ok = [false; 2];
        for (ok, (name, magic)) in ok.iter_mut().zip([(USES, USES_MAGIC), (MASKED, MASKED_MAGIC)]) {
            let (uses, whole) = records(name, magic, fixed(USE_RECORD));
            *ok = whole;
            for u in parse_uses(name, &uses) {
                *known.entry(u.key).or_insert(false) |= u.origin.is_some();
            }
        }
        let [uses_ok, masked_ok] = ok;
        let (roots_raw, roots_ok) = records(ROOTS, ROOTS_MAGIC, fixed(ROOT_RECORD));
        let roots = parse_roots(&roots_raw).collect();
        drop(roots_raw);
        let (origins_raw, origins_ok) = records(ORIGINS, ORIGINS_MAGIC, origins_whole);
        let origins = parse_origins(&origins_raw).map(|(id, _, _)| id).collect();
        drop(origins_raw);
        let (stages_raw, stages_ok) = records(STAGES, STAGES_MAGIC, fixed(STAGE_RECORD));
        let stages = stages_raw.as_chunks::<STAGE_RECORD>().0.iter().map(|r| key(r)).collect();
        drop(stages_raw);
        Mutex::new(Journal {
            requested: HashMap::new(),
            earlier: known.keys().copied().collect(),
            uses: known,
            roots,
            origins,
            stages,
            uses_ok,
            masked_ok,
            roots_ok,
            origins_ok,
            stages_ok,
        })
    })
}

pub(crate) fn used_before(key: &[u8; 32]) -> bool {
    journal().lock().unwrap_or_else(|e| e.into_inner()).earlier.contains(key)
}

pub(crate) fn note(item: Pending) {
    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    let announced = WATCH.get().and_then(Weak::upgrade).is_some_and(|watch| {
        item.direct().is_some_and(|id| watch.tx.try_send(Some(id)).is_ok())
    });
    let moment = if matches!(&item, Pending::Root(..)) { (0, 0) } else { warm::moment() };
    p.items.push((item, moment, announced));
    if !p.scheduled {
        p.scheduled = true;
        drop(p);
        warm::journal_activity();
        super::compiler::submit_urgent(flush);
    }
}

fn chain(j: &mut Journal, origin: &Arc<Origin>, out: &mut Vec<u8>) {
    if origin.kind == NATIVE || j.origins.contains(&origin.id) {
        return;
    }
    if let Some(base) = &origin.base {
        chain(j, base, out);
    }
    j.origins.insert(origin.id);
    origin_bytes(out, &origin.id, origin.kind, &origin.payload);
}

fn flush() {
    let (pending, start) = {
        let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        p.scheduled = false;
        let start = p.next;
        let batch = std::mem::take(&mut p.items);
        p.next += batch.len() as i64;
        (batch, start)
    };
    let mut uses = Vec::new();
    let mut roots = Vec::new();
    for (slot, (item, moment, announced)) in pending.into_iter().enumerate() {
        let position = start + slot as i64;
        match item {
            Pending::Graphics(first, origin) => {
                let key = first.key;
                let targets = first.targets();
                uses.push((position, moment, GRAPHICS, key, origin, targets, Some(first), announced));
            }
            Pending::Compute(program, counted, origin) => uses.push((
                position,
                moment,
                if counted { COUNTED } else { COMPUTE },
                pipeline::compute_key(&program, counted),
                origin,
                Targets::default(),
                None,
                announced,
            )),
            Pending::Root(source, flags, stage) => roots.push((source, flags, stage)),
        }
    }
    let catalog = super::backend::initialized()
        .filter(|vk| !uses.is_empty() && vk.keeps_objects() && super::backend::shader_target().nvk_ir)
        .and_then(|vk| Some((vk.object_store.catalog.as_ref()?, vk.ctx.host().shader_facts.nvk_shader_version)))
        .filter(|_| warm::listing());
    let mut requests = Vec::new();
    let mut j = journal().lock().unwrap_or_else(|e| e.into_inner());
    let predictions = WATCH.get().and_then(Weak::upgrade);
    let mut used = Vec::new();
    let mut masked = Vec::new();
    let mut origins = Vec::new();
    for (position, moment, kind, key, origin, targets, first, announced) in uses {
        let had = j.uses.get(&key).copied();
        let known = had == Some(true) || had.is_some() && origin.is_none();
        if known && (catalog.is_none() || origin.is_none()) {
            continue;
        }
        let origin = match (origin, first.and_then(|f| f.derived_patches())) {
            (Some(base), Some(patches)) => Some(Origin::derived(&base, &patches)),
            (origin, _) => origin,
        };
        if let Some(origin) = &origin {
            chain(&mut j, origin, &mut origins);
            if catalog.is_some() {
                let id = request(origin.id, kind, &targets);
                let first = j.requested.entry(id).or_insert(i64::MAX);
                if position < *first {
                    if !announced && *first == i64::MAX
                        && let Some(watch) = &predictions
                        && watch.tx.try_send(Some(id)).is_err()
                    {
                        watch.missed.store(true, Ordering::Release);
                    }
                    *first = position;
                    requests.push((position, Visit { id, key, moment: Some(moment) }));
                }
            }
        }
        if known {
            continue;
        }
        j.uses.insert(key, origin.is_some());
        let out = if targets.masked { &mut masked } else { &mut used };
        use_bytes(out, kind, &key, origin.map(|o| o.id), &targets);
    }
    let mut out = Vec::new();
    let mut stages = Vec::new();
    for (source, flags, stage) in roots {
        if let Some(stage) = stage
            && j.stages.insert(source)
        {
            stages.extend_from_slice(&source);
            stages.extend_from_slice(&stage);
        }
        if j.roots.insert(source, flags) != Some(flags) {
            root_bytes(&mut out, &source, flags);
        }
    }
    let batches = [
        (ORIGINS, j.origins_ok, 1, origins),
        (USES, j.uses_ok, USE_RECORD, used),
        (MASKED, j.masked_ok, USE_RECORD, masked),
        (ROOTS, j.roots_ok, ROOT_RECORD, out),
        (STAGES, j.stages_ok, STAGE_RECORD, stages),
    ];
    if !requests.is_empty() {
        REQUESTED.store(j.requested.len(), Ordering::Relaxed);
    }
    drop(j);
    let dir = super::object_store::shaders_dir();
    let _ = locked(&dir, || {
        for (name, _, stride, bytes) in batches.iter().filter(|(_, ok, _, bytes)| *ok && !bytes.is_empty()) {
            if let Ok(mut f) = std::fs::OpenOptions::new().append(true).open(dir.join(name)) {
                let _ = append_whole(&mut f, USES_MAGIC.len(), *stride, bytes);
            }
        }
    });
    if let Some((catalog, generation)) = catalog && !requests.is_empty() {
        warm::keep_binary(move || catalog.record_requests(generation, &requests));
    }
    pipeline::flush_outputs();
}

fn read_or_missing(path: &Path) -> std::io::Result<Option<Vec<u8>>> {
    match std::fs::read(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        read => read.map(Some),
    }
}

fn raw_uses(dir: &std::path::Path) -> UsesSnapshot {
    let read = |name| read_or_missing(&dir.join(name)).ok().map(Option::unwrap_or_default);
    UsesSnapshot { plain: read(USES), masked: read(MASKED) }
}

fn use_body<'a>(data: &'a [u8], magic: &[u8; 8]) -> &'a [u8] {
    data.strip_prefix(magic).unwrap_or_default()
}

pub(super) fn by_origin() -> HashMap<[u8; 32], Vec<(u8, Targets)>> {
    let (mut uses, ..) = uses();
    to_host(&mut uses);
    let mut known: HashMap<_, Vec<_>> = HashMap::with_capacity(uses.len());
    for one in uses {
        let Some(origin) = one.origin else { continue };
        let targets = known.entry(origin).or_default();
        if !targets.contains(&(one.kind, one.targets)) {
            targets.push((one.kind, one.targets));
        }
    }
    known
}

pub(crate) fn uses() -> (Vec<Use>, usize, UsesSnapshot) {
    uses_in(&super::object_store::shaders_dir(), [SHIPPED_USES, SHIPPED_MASKED])
}

fn uses_in(dir: &Path, [shipped_plain, shipped_masked]: [&[u8]; 2]) -> (Vec<Use>, usize, UsesSnapshot) {
    let snapshot = locked(dir, || raw_uses(dir)).unwrap_or_default();
    let (plain, masked) = (snapshot.plain.as_deref().unwrap_or_default(), snapshot.masked.as_deref().unwrap_or_default());
    let local: Vec<Use> = both_uses(plain, masked).collect();
    let unread = (use_body(plain, USES_MAGIC).len() + use_body(masked, MASKED_MAGIC).len()) / USE_RECORD - local.len();
    let mut out: Vec<Use> = Vec::new();
    let mut at: HashMap<[u8; 32], usize> = HashMap::new();
    for u in local.into_iter().chain(both_uses(shipped_plain, shipped_masked)) {
        match at.get(&u.key) {
            Some(&i) => out[i].origin = out[i].origin.or(u.origin),
            None => {
                at.insert(u.key, out.len());
                out.push(u);
            }
        }
    }
    (out, unread, snapshot)
}

pub(super) fn replace(dir: &std::path::Path, name: &str, out: &[u8]) -> std::io::Result<()> {
    let path = dir.join(name);
    if std::fs::read(&path).is_ok_and(|was| was == out) {
        return Ok(());
    }
    object_store::ObjectStore::put(&path, &[], out)
}

pub(crate) fn rewrite_uses(
    cache: &Path,
    uses: &[Use],
    snapshot: &UsesSnapshot,
    seed: &[u8; 32],
    descriptors: Option<Descriptors>,
) -> std::io::Result<bool> {
    let dir = &object_store::shaders_in(cache);
    if JOURNAL.get().is_some() {
        return Err(std::io::Error::other("this process appends to the journal"));
    }
    if snapshot.plain.is_none() || snapshot.masked.is_none() {
        return Ok(false);
    }
    let mut out = Vec::with_capacity(USES_MAGIC.len() + uses.len() * USE_RECORD);
    out.extend_from_slice(USES_MAGIC);
    let mut masked = MASKED_MAGIC.to_vec();
    for u in uses {
        let out = if u.targets.masked { &mut masked } else { &mut out };
        use_bytes(out, u.kind, &u.key, u.origin, &u.targets);
    }
    locked(dir, || {
        let current = raw_uses(dir);
        if &current != snapshot {
            return Ok(false);
        }
        replace(dir, USES, &out)?;
        if masked.len() > MASKED_MAGIC.len() || dir.join(MASKED).exists() {
            replace(dir, MASKED, &masked)?;
        }
        keep_stamp(cache, USES_STAMP, seed, descriptors)?;
        Ok(true)
    })?
}

pub(crate) fn new_since_last_precompile(built: &[[u8; 32]]) -> std::io::Result<Option<usize>> {
    let dir = super::object_store::shaders_dir();
    locked(&dir, || {
        let listed: Option<HashSet<[u8; 32]>> = read_or_missing(&dir.join(PRECOMPILED))?
            .and_then(|data| Some(data.strip_prefix(PRECOMPILED_MAGIC.as_slice())?.as_chunks::<32>().0.iter().copied().collect()));
        replace(&dir, PRECOMPILED, &[PRECOMPILED_MAGIC.as_slice(), built.as_flattened()].concat())?;
        Ok(listed.map(|listed| built.iter().filter(|k| !listed.contains(*k)).count()))
    })?
}

pub(super) const USES_STAMP: &str = "first";

fn journal_bytes(dir: &Path) -> Option<[Vec<u8>; 2]> {
    let snapshot = raw_uses(dir);
    let mut parts = [snapshot.plain?, snapshot.masked?];
    for (bytes, magic) in parts.iter_mut().zip([USES_MAGIC, MASKED_MAGIC]) {
        if bytes.is_empty() {
            continue;
        }
        if !bytes.starts_with(magic) {
            return None;
        }
        bytes.drain(..magic.len());
        bytes.truncate(bytes.len() / USE_RECORD * USE_RECORD);
    }
    Some(parts)
}

pub(crate) fn unchanged_in(cache: &Path, seed: &[u8; 32]) -> bool {
    let dir = &object_store::shaders_in(cache);
    locked(dir, || {
        object_store::catalog::matches(cache, USES_STAMP, seed, |snapshot| {
            let mut extra = Vec::new();
            if snapshot.len() != 80 {
                return None;
            }
            for ((bytes, proof), name) in journal_bytes(dir)?
                .into_iter()
                .zip(snapshot.chunks_exact(40))
                .zip([USES, MASKED])
            {
                let end = u64::from_le_bytes(proof[..8].try_into().ok()?) as usize;
                let (before, after) = bytes.split_at_checked(end)?;
                if blake3::hash(before).as_bytes() != &proof[8..] {
                    return None;
                }
                let start = extra.len();
                extra.extend(parse_uses(name, after).map(|u| u.key));
                if extra.len() - start != after.len() / USE_RECORD {
                    return None;
                }
            }
            Some(extra)
        })
    })
    .unwrap_or(false)
}

pub(super) fn stamp_matches(cache: &Path, name: &str, stamp: &[u8; 32]) -> bool {
    object_store::catalog::matches(cache, name, stamp, |_| Some(Vec::new()))
}

pub(super) fn keep_stamp(
    cache: &Path,
    name: &str,
    stamp: &[u8; 32],
    descriptors: Option<Descriptors>,
) -> std::io::Result<()> {
    let Some(mode) = descriptors else { return Ok(()) };
    let mut snapshot = Vec::new();
    if name == USES_STAMP {
        for bytes in journal_bytes(&object_store::shaders_in(cache))
            .ok_or_else(|| std::io::Error::other("invalid first-use journal"))?
        {
            snapshot.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            snapshot.extend_from_slice(blake3::hash(&bytes).as_bytes());
        }
    }
    object_store::catalog::keep(cache, name, stamp, mode == Descriptors::Indexed, &snapshot)
}

// Console 16-bit depth+stencil (DXGI 118..=120) maps to D16_UNORM_S8_UINT where supported and falls back
// otherwise; reverse mapping is ambiguous with true 32-bit targets, so shipped journals record where D16_S8 exists.
pub(crate) fn to_host(uses: &mut [Use]) -> usize {
    const D16_S8: u32 = 118;
    let recorded = crate::vk::ffi::VK_FORMAT_D16_UNORM_S8_UINT;
    let here = crate::vk::image::dxgi_to_vk_format_for(D16_S8, crate::vk::image::format_support()).map_or(recorded, |f| f as u32);
    let mut moved = 0;
    for u in uses {
        let recorded_as = u.targets;
        for format in [&mut u.targets.depth, &mut u.targets.stencil] {
            if *format == recorded {
                *format = here;
            }
        }
        moved += usize::from(u.targets != recorded_as);
    }
    moved
}

pub(crate) fn journals_in(dir: &Path) -> (Vec<Use>, HashMap<[u8; 32], Option<u32>>) {
    let read = |name: &str| std::fs::read(dir.join(name)).unwrap_or_default();
    let (plain, masked, roots) = (read(USES), read(MASKED), read(ROOTS));
    (both_uses(&plain, &masked).collect(), parse_roots(use_body(&roots, ROOTS_MAGIC)).collect())
}

pub(crate) enum Walked<'a, F> {
    Found(F),
    Recorded([u8; 32], u8, &'a [u8]),
    Lost([u8; 32]),
}

pub(crate) fn walk<'a, F, P: AsRef<[u8]>>(
    mut at: [u8; 32],
    records: &'a HashMap<[u8; 32], (u8, P)>,
    found: impl Fn(&[u8; 32]) -> Option<F>,
    mut through: impl FnMut([u8; 32], &'a [u8]),
) -> Walked<'a, F> {
    let mut steps = 0;
    loop {
        if let Some(found) = found(&at) {
            return Walked::Found(found);
        }
        match records.get(&at).map(|(kind, payload)| (*kind, payload.as_ref())) {
            Some((DERIVED, payload)) if payload.len() >= 32 && steps < 64 => {
                through(at, payload);
                at = key(payload);
                steps += 1;
            }
            Some((kind @ (STREAM | PLAIN_GRAPHICS | PLAIN_COMPUTE), payload)) => return Walked::Recorded(at, kind, payload),
            _ => return Walked::Lost(at),
        }
    }
}

pub(crate) fn native_stages(dir: &Path) -> HashMap<[u8; 32], [u8; 16]> {
    let data = std::fs::read(dir.join(STAGES)).unwrap_or_default();
    use_body(&data, STAGES_MAGIC)
        .as_chunks::<STAGE_RECORD>()
        .0
        .iter()
        .map(|r| (key(r), r[32..].try_into().unwrap()))
        .collect()
}

pub(crate) fn journal_faults(dir: &Path, read_uses: usize) -> Vec<String> {
    let mut faults = Vec::new();
    let (mut use_files, mut whole) = (0, 0);
    let files = [
        (USES, USES_MAGIC),
        (MASKED, MASKED_MAGIC),
        (ORIGINS, ORIGINS_MAGIC),
        (ROOTS, ROOTS_MAGIC),
        (STAGES, STAGES_MAGIC),
    ];
    for (name, magic) in files {
        let data = match read_or_missing(&dir.join(name)) {
            Ok(Some(data)) if !data.is_empty() => data,
            Ok(_) => continue,
            Err(e) => {
                faults.push(format!("{name}: {e}"));
                continue;
            }
        };
        use_files += usize::from(name == USES || name == MASKED);
        let Some(body) = data.strip_prefix(magic) else {
            faults.push(format!("{name}: does not start with its magic"));
            continue;
        };
        if name == ORIGINS {
            let read = origins_whole(body);
            if read != body.len() {
                faults.push(format!("{name}: {} bytes after the last whole record", body.len() - read));
            }
            continue;
        }
        let size = match name {
            ROOTS => ROOT_RECORD,
            STAGES => STAGE_RECORD,
            _ => USE_RECORD,
        };
        if body.len() % size != 0 {
            faults.push(format!("{name}: {} bytes after the last whole record", body.len() % size));
        }
        if size != USE_RECORD {
            continue;
        }
        let left_out = body.as_chunks::<USE_RECORD>().0.iter().filter(|r| parse_use(*r, name == MASKED).is_none()).count();
        if left_out != 0 {
            faults.push(format!("{name}: {left_out} records the reader leaves out"));
        }
        whole += body.len() / USE_RECORD - left_out;
    }
    if use_files == 0 {
        faults.push(format!("no {USES} or {MASKED} in {}", dir.display()));
    } else if whole != read_uses {
        faults.push(format!("{whole} whole use records now, {read_uses} when the uses were read: written to meanwhile"));
    }
    faults
}

pub(crate) fn origin_records(dir: &Path) -> HashMap<[u8; 32], (u8, Vec<u8>)> {
    let data = std::fs::read(dir.join(ORIGINS)).unwrap_or_default();
    parse_origins(use_body(&data, ORIGINS_MAGIC)).map(|(id, kind, payload)| (id, (kind, payload.to_vec()))).collect()
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct MergeCount {
    pub uses: usize,
    pub kept: usize,
    pub same: usize,
    pub title_code: usize,
    pub unresolved: usize,
    pub origins_added: usize,
    pub roots_added: usize,
}

enum Resolved {
    Archive(Vec<[u8; 32]>),
    TitleCode,
    Unresolved,
}

fn resolve(
    origin: Option<[u8; 32]>,
    graphics: &HashSet<[u8; 32]>,
    compute: &HashSet<[u8; 32]>,
    roots: &HashMap<[u8; 32], Option<u32>>,
    origins: &HashMap<[u8; 32], (u8, &[u8])>,
) -> Resolved {
    let Some(o) = origin else { return Resolved::Unresolved };
    if compute.contains(&o) {
        return if roots.contains_key(&o) { Resolved::Archive(Vec::new()) } else { Resolved::Unresolved };
    }
    let mut chain = Vec::new();
    let walked = walk(o, origins, |at| graphics.contains(at).then_some(()), |at, _| chain.insert(0, at));
    match walked {
        Walked::Found(()) => Resolved::Archive(chain),
        Walked::Recorded(..) => Resolved::TitleCode,
        Walked::Lost(_) => Resolved::Unresolved,
    }
}

pub(crate) fn merge_journals(
    inputs: &[&Path],
    graphics: &HashSet<[u8; 32]>,
    compute: &HashSet<[u8; 32]>,
    out: &Path,
) -> Result<Vec<MergeCount>, String> {
    let read = |dir: &Path, name: &str| {
        read_or_missing(&dir.join(name)).map(Option::unwrap_or_default).map_err(|e| format!("{}: {e}", dir.join(name).display()))
    };
    let mut files = Vec::with_capacity(inputs.len());
    for dir in inputs {
        let plain = read(dir, USES)?;
        if !plain.starts_with(USES_MAGIC) {
            return Err(format!("{}: no {USES} with its magic", dir.display()));
        }
        files.push([plain, read(dir, MASKED)?, read(dir, ROOTS)?, read(dir, ORIGINS)?, read(dir, STAGES)?]);
    }

    let d16_s8 = crate::vk::ffi::VK_FORMAT_D16_UNORM_S8_UINT;
    let mut roots: HashMap<[u8; 32], Option<u32>> = HashMap::new();
    let mut root_order = Vec::new();
    let mut roots_added = vec![0; inputs.len()];
    for (i, [plain, masked, recorded, _, _]) in files.iter().enumerate() {
        let graphics_uses = both_uses(plain, masked)
            .filter(|u| u.kind == GRAPHICS)
            .map(|u| u.targets.depth)
            .collect::<Vec<_>>();
        if !graphics_uses.is_empty() && !graphics_uses.contains(&d16_s8) {
            return Err(format!(
                "{}: no graphics use names D16_UNORM_S8_UINT ({d16_s8}): recorded where the format does not exist, not a journal to merge",
                inputs[i].display()
            ));
        }
        for (source, flags) in parse_roots(use_body(recorded, ROOTS_MAGIC)) {
            match roots.get(&source) {
                Some(&had) if had != flags => {
                    return Err(format!(
                        "{}: root of source {} is {flags:?}, an earlier input has {had:?}",
                        inputs[i].display(),
                        hex(&source)
                    ));
                }
                Some(_) => {}
                None => {
                    roots.insert(source, flags);
                    root_order.push(source);
                    roots_added[i] += 1;
                }
            }
        }
    }

    let mut stages: HashMap<[u8; 32], &[u8]> = HashMap::new();
    let mut stages_bytes = STAGES_MAGIC.to_vec();
    for (i, [.., stage_bytes]) in files.iter().enumerate() {
        for record in use_body(stage_bytes, STAGES_MAGIC).as_chunks::<STAGE_RECORD>().0 {
            let (source, shader) = (key(record), &record[32..]);
            match stages.insert(source, shader) {
                Some(had) if had != shader => {
                    return Err(format!(
                        "{}: shader of source {} is {}, an earlier input has {}",
                        inputs[i].display(),
                        hex(&source),
                        hex(shader),
                        hex(had)
                    ));
                }
                Some(_) => {}
                None => stages_bytes.extend_from_slice(record),
            }
        }
    }

    let mut seen = HashSet::new();
    let mut origin_out: HashMap<[u8; 32], (u8, Vec<u8>)> = HashMap::new();
    let (mut plain_out, mut masked_out, mut origins_bytes) =
        (USES_MAGIC.to_vec(), MASKED_MAGIC.to_vec(), ORIGINS_MAGIC.to_vec());
    let mut counts = Vec::with_capacity(inputs.len());
    for (i, [plain, masked, _, recorded, _]) in files.iter().enumerate() {
        let origins: HashMap<[u8; 32], (u8, &[u8])> = parse_origins(use_body(recorded, ORIGINS_MAGIC))
            .map(|(id, kind, payload)| (id, (kind, payload)))
            .collect();
        let mut c = MergeCount { roots_added: roots_added[i], ..MergeCount::default() };
        for u in both_uses(plain, masked) {
            c.uses += 1;
            let chain = match resolve(u.origin, graphics, compute, &roots, &origins) {
                Resolved::Archive(chain) => chain,
                Resolved::TitleCode => {
                    c.title_code += 1;
                    continue;
                }
                Resolved::Unresolved => {
                    c.unresolved += 1;
                    continue;
                }
            };
            let mut records = Vec::with_capacity(chain.len());
            let mut base: Option<[u8; 32]> = None;
            for id in &chain {
                let (kind, payload) = origins[id];
                let mut payload = payload.to_vec();
                if let Some(b) = base {
                    payload[..32].copy_from_slice(&b);
                }
                pipeline::clear_patch_pads(&mut payload[32..]);
                let id = origin_id(kind, &payload);
                base = Some(id);
                records.push((id, kind, payload));
            }
            let origin = base.unwrap_or_else(|| u.origin.expect("a resolved use has an origin"));
            if !seen.insert((u.kind, origin, u.targets)) {
                c.same += 1;
                continue;
            }
            for (id, kind, payload) in records {
                let payload = payload.as_slice();
                match origin_out.get(&id) {
                    Some((k, p)) if (*k, p.as_slice()) != (kind, payload) => {
                        return Err(format!(
                            "{}: origin {} differs from an earlier input's record of it",
                            inputs[i].display(),
                            hex(&id)
                        ));
                    }
                    Some(_) => {}
                    None => {
                        origin_bytes(&mut origins_bytes, &id, kind, payload);
                        origin_out.insert(id, (kind, payload.to_vec()));
                        c.origins_added += 1;
                    }
                }
            }
            let file = if u.targets.masked { &mut masked_out } else { &mut plain_out };
            use_bytes(file, u.kind, &u.key, Some(origin), &u.targets);
            c.kept += 1;
        }
        counts.push(c);
    }

    let mut roots_bytes = ROOTS_MAGIC.to_vec();
    for source in root_order {
        root_bytes(&mut roots_bytes, &source, roots[&source]);
    }
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    if stages.is_empty() {
        match std::fs::remove_file(out.join(STAGES)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                return Err(format!("{}: {e}", out.join(STAGES).display()));
            }
            _ => {}
        }
    } else {
        replace(out, STAGES, &stages_bytes).map_err(|e| format!("{}: {e}", out.join(STAGES).display()))?;
    }
    for (name, bytes) in [(ORIGINS, &origins_bytes), (ROOTS, &roots_bytes), (MASKED, &masked_out), (USES, &plain_out)] {
        replace(out, name, bytes).map_err(|e| format!("{}: {e}", out.join(name).display()))?;
    }
    Ok(counts)
}

pub(crate) fn roots() -> HashMap<[u8; 32], Option<u32>> {
    let kept = read_only(ROOTS, ROOTS_MAGIC);
    parse_roots(use_body(SHIPPED_ROOTS, ROOTS_MAGIC)).chain(parse_roots(&kept)).collect()
}

pub(crate) fn roots_stamp(local: &[u8]) -> Option<blake3::Hash> {
    roots_stamp_with(local, SHIPPED_ROOTS)
}

fn roots_stamp_with(local: &[u8], shipped: &[u8]) -> Option<blake3::Hash> {
    // The build already stamps shipped roots. Check every local row, even overrides later undone.
    if let Some(body) = local.strip_prefix(ROOTS_MAGIC)
        && body.len().is_multiple_of(ROOT_RECORD)
    {
        let shipped: HashMap<_, _> = parse_roots(use_body(shipped, ROOTS_MAGIC)).collect();
        if parse_roots(body).all(|(source, flags)| shipped.get(&source) == Some(&flags)) {
            return None;
        }
    }
    Some(blake3::hash(local))
}

pub(crate) fn origins() -> HashMap<[u8; 32], (u8, Vec<u8>)> {
    let kept = read_only(ORIGINS, ORIGINS_MAGIC);
    let shipped = parse_origins(use_body(SHIPPED_ORIGINS, ORIGINS_MAGIC));
    shipped
        .chain(parse_origins(&kept))
        .map(|(id, kind, payload)| (id, (kind, payload.to_vec())))
        .collect()
}
