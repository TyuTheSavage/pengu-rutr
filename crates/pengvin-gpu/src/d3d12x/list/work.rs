use super::{CommandList, DrawCall, This, VkCommandBuffer, backend, pipeline};
use crate::frame::PresentMark;
use crate::vk::recorded;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, mpsc};

pub mod planes;
mod raster;
pub(super) use raster::Raster;
mod replay;
pub use replay::{Report, replay};

const MAGIC: &[u8; 8] = b"PVWORK01";
const MAX_BYTES: u64 = 128 << 20;
const MAX_COMMANDS: usize = 1_000_000;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) enum Input {
    Begin,
    ClearState,
    NewBuffer,
    Reset,
    Raster(Box<Raster>),
    Bind(Box<Bind>),
    Emit(DrawCall),
    Resume,
    Pipeline {
        compute: bool,
        programs: [u32; 4],
        origin: Option<[u8; 32]>,
    },
    Root {
        graphics: bool,
        parameter: u32,
        start: u32,
        words: Box<[u32]>,
        changed: bool,
    },
    Heaps([u64; 2]),
    Targets(pipeline::Targets),
    Draw {
        indexed: bool,
        count: u32,
        instances: u32,
        first: u32,
        base: i32,
        start: u32,
    },
    Mesh {
        raw: [u32; 3],
        groups: [u32; 3],
    },
    Records(super::commands::Table),
    Table {
        at: u64,
        n: u32,
        max: u32,
        parallel: bool,
        packed: bool,
        grid: [u32; 3],
    },
    Dispatch {
        groups: [u32; 3],
        threads: Option<([u32; 3], [u32; 3])>,
    },
    Indirect {
        kind: u32,
        va: u64,
        stride: u32,
        max: u32,
        count: u64,
        direct: bool,
    },
    Push {
        range: Option<(u32, u32)>,
        valid: u32,
        previous: Box<[u32]>,
        next: Box<[u32]>,
    },
    MeshRow {
        compatible: bool,
        material: bool,
        previous: Box<[u32]>,
        next: Box<[u32]>,
    },
    Prune {
        dirty: super::barriers::DirtyStages,
        image: bool,
        masks: [u64; 4],
        expected: Option<[u64; 4]>,
    },
    ResourceBarrier {
        kind: u32,
        before: u32,
        after: u32,
        subresource: u32,
        flags: u32,
        expected: Option<[u64; 4]>,
    },
    Barrier {
        kind: u32,
        count: u32,
    },
    Enhanced {
        kind: u32,
        masks: [u32; 4],
        expected: Option<[u64; 4]>,
    },
    Copy {
        src: u64,
        dst: u64,
        bytes: u64,
    },
    Fill {
        dst: u64,
        bytes: u64,
        pattern: Box<[u32]>,
    },
    ImageCopy {
        to_image: bool,
        address: u64,
        bytes: u64,
    },
    Pass {
        colors: u8,
        depth: u32,
    },
    EndPass,
    Close,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(super) struct Bind {
    stages: Box<[u32]>,
    id: super::BoundId,
    previous: Option<super::BoundId>,
    programs: [u32; 4],
    compute: bool,
}

#[derive(Clone, Default, Serialize, Deserialize)]
struct Stream {
    names: Vec<String>,
    calls: Vec<(u32, u32)>,
    buffers: Vec<Option<[u64; 3]>>,
    packets: BTreeMap<u8, u64>,
    converted: u64,
}

#[derive(Clone, Serialize, Deserialize)]
pub(in crate::d3d12x) struct List {
    kind: u32,
    pub(super) queue: backend::QueueKind,
    pub(super) rt: bool,
    #[serde(skip)]
    serial: u64,
    #[serde(skip)]
    cursor: Option<recorded::Cursor>,
    inputs: Vec<Input>,
    stream: Stream,
}

impl Stream {
    fn finish(&mut self, cmd: VkCommandBuffer) {
        let Some((calls, converted)) = recorded::take(cmd) else {
            return;
        };
        self.converted += converted;
        let mut names = BTreeMap::new();
        self.calls.reserve(calls.len());
        for (tag, name) in calls {
            let id = *names.entry(name).or_insert_with(|| {
                let id = self.names.len() as u32;
                self.names.push(name.to_owned());
                id
            });
            self.calls.push((tag, id));
        }
        let stream = backend::get().and_then(|vk| recorded::stream(vk.ctx, cmd));
        let sizes = stream.map(|data| {
            for (i, &count) in data[3..].iter().enumerate() {
                if count > 0 {
                    *self.packets.entry(i as u8).or_default() += count;
                }
            }
            [data[0], data[1], data[2]]
        });
        self.buffers.push(sizes);
    }
}

impl List {
    pub(super) fn new(kind: u32) -> Option<Box<Self>> {
        ARMED.load(Ordering::Relaxed).then(|| {
            static NEXT: AtomicU64 = AtomicU64::new(1);
            Box::new(Self {
                kind,
                queue: backend::QueueKind::Graphics,
                rt: crate::host_rt::active(),
                serial: NEXT.fetch_add(1, Ordering::Relaxed),
                cursor: None,
                inputs: vec![Input::Begin],
                stream: Stream::default(),
            })
        })
    }

    pub(in crate::d3d12x) fn prune(
        &mut self,
        cmd: VkCommandBuffer,
        dirty: super::barriers::DirtyStages,
        image: bool,
        masks: [u64; 4],
        result: Option<(u64, u64, u64, u64)>,
    ) {
        let expected = result.map(|(ss, sa, ds, da)| [ss, sa, ds, da]);
        self.add(
            cmd,
            Input::Prune {
                dirty,
                image,
                masks,
                expected,
            },
        );
    }

    pub(super) fn bind(
        &mut self,
        cmd: VkCommandBuffer,
        bound: &crate::d3d12x::objects::Bound,
        previous: Option<super::BoundId>,
        compute: bool,
    ) {
        self.add(
            cmd,
            Input::Bind(Box::new(Bind {
                stages: bound.stages().into(),
                id: bound.id(),
                previous,
                programs: bound.programs(),
                compute,
            })),
        );
    }

    pub(super) fn open(&mut self, cmd: VkCommandBuffer) {
        self.cursor = Some(recorded::begin(cmd, (self.inputs.len() - 1) as u32));
    }

    pub(super) fn close(&mut self, opened: &[(VkCommandBuffer, u64)]) {
        self.cursor = None;
        for &(cmd, _) in opened {
            self.stream.finish(cmd);
        }
    }

    pub(super) fn add(&mut self, cmd: VkCommandBuffer, input: Input) {
        if self.inputs.len() <= MAX_COMMANDS {
            if let Some(cursor) = &self.cursor {
                cursor.set(cmd, self.inputs.len() as u32);
            }
            self.inputs.push(input);
        }
    }
}

impl CommandList {
    #[inline]
    pub(super) fn work(&mut self, input: impl FnOnce() -> Input) {
        if let Some(log) = &mut self.work {
            log.add(self.cmd, input());
        }
    }

    pub(super) fn direct(&mut self, call: DrawCall) {
        if self.work.is_none() {
            return;
        }
        let input = match call {
            DrawCall::Vertices {
                count,
                instances,
                first,
                first_instance,
            } => Input::Draw {
                indexed: false,
                count,
                instances,
                first,
                base: 0,
                start: first_instance,
            },
            DrawCall::Indexed {
                count,
                instances,
                first,
                base_vertex,
                first_instance,
            } => Input::Draw {
                indexed: true,
                count,
                instances,
                first,
                base: base_vertex,
                start: first_instance,
            },
            _ => return,
        };
        self.work(|| input);
    }
}

#[derive(Serialize, Deserialize)]
enum Step {
    Execute {
        queue: u32,
        lane: usize,
        batches: u64,
        draws: u64,
        lists: Vec<u32>,
    },
    Fence {
        queue: u32,
        lane: usize,
        signal: bool,
        fence: u32,
        value: u64,
    },
}

#[derive(Serialize, Deserialize)]
struct Point {
    semaphore: u32,
    value: u64,
    stages: u64,
}

#[derive(Serialize, Deserialize)]
struct Batch {
    commands: u32,
    waits: Vec<Point>,
    signals: Vec<Point>,
}

#[derive(Default, Serialize, Deserialize)]
struct Delivery {
    prologues: Vec<Stream>,
    submits: Vec<Vec<Batch>>,
}

#[derive(Default)]
struct Pending {
    semaphores: BTreeMap<u64, u32>,
    remaining: u64,
    presented: bool,
    picture: Option<planes::Snapshot>,
    capture: Option<(mpsc::SyncSender<WriteJob>, PathBuf, Frame)>,
    lanes: BTreeMap<usize, Delivery>,
}

#[derive(Serialize, Deserialize)]
pub struct Frame {
    lanes: BTreeMap<usize, Delivery>,
    pub number: u64,
    pub elapsed_ns: u64,
    pub boundary: u64,
    lists: Vec<List>,
    steps: Vec<Step>,
}

struct WriteJob(PathBuf, Frame, Option<planes::Snapshot>);

struct Writer {
    send: mpsc::SyncSender<WriteJob>,
    done: mpsc::Receiver<u64>,
}

fn writer() -> Result<Writer, String> {
    let (send, rx) = mpsc::sync_channel(1);
    let (finished, done) = mpsc::channel();
    std::thread::Builder::new()
        .name("frame-work".into())
        .spawn(move || {
            let mut saved = 0;
            for WriteJob(path, frame, picture) in rx {
                match frame.save(&path, picture) {
                    Ok(()) => {
                        saved += 1;
                        tracing::info!(
                            frame = frame.number,
                            boundary = frame.boundary,
                            elapsed_ns = frame.elapsed_ns,
                            lists = frame.lists.len(),
                            path = %path.display(),
                            "frame work recorded"
                        );
                    }
                    Err(error) => tracing::error!(%error, path = %path.display(), "could not save frame work"),
                }
            }
            let _ = finished.send(saved);
        })
        .map_err(|e| format!("frame writer: {e}"))?;
    Ok(Writer { send, done })
}

pub fn drain() -> Result<(), String> {
    let Some(session) = SESSION.get() else { return Ok(()) };
    let mut r = session.lock().unwrap_or_else(|e| e.into_inner());
    ARMED.store(false, Ordering::Release);
    let expected = r.requested + r.selected.len() as u64 + r.times.values().sum::<u64>();
    r.times.clear();
    r.selected.clear();
    let Some(Writer { send, done }) = r.writer.take() else {
        return Ok(());
    };
    drop(r);
    drop(send);
    let saved = done
        .recv_timeout(std::time::Duration::from_secs(10))
        .map_err(|_| "frame writer did not finish")?;
    if saved != expected {
        return Err(format!(
            "incomplete frame recording: saved {saved} of {expected} requested frames"
        ));
    }
    Ok(())
}

struct Recorder {
    writer: Option<Writer>,
    dir: PathBuf,
    current: Option<PresentMark>,
    pending: BTreeMap<PresentMark, Pending>,
    selected: BTreeSet<u64>,
    times: BTreeMap<u64, u64>,
    start: Option<u64>,
    images: bool,
    number: u64,
    requested: u64,
    steps: Vec<Step>,
    lists: Vec<List>,
    generations: BTreeMap<u64, u32>,
    objects: BTreeMap<usize, u32>,
    count: usize,
    incomplete: Option<String>,
}

static SESSION: OnceLock<Mutex<Recorder>> = OnceLock::new();
static ARMED: AtomicBool = AtomicBool::new(false);
static ASKED: AtomicBool = AtomicBool::new(false);
const SCENE: &str = "scene";

pub fn start(dir: &Path, frames: &str, images: bool) -> Result<(), String> {
    let mut selected = BTreeSet::new();
    let mut times = BTreeMap::new();
    let mut requested = 0u64;
    for field in frames.split(',') {
        if let Some((second, amount)) = field.trim().split_once("s+") {
            let offset = second.parse::<u32>().map_err(|_| format!("invalid time: {field}"))?;
            let n = amount
                .parse::<u32>()
                .map_err(|_| format!("invalid frame count: {field}"))?;
            requested += u64::from(n);
            if n == 0 || requested > 256 || times.insert(u64::from(offset) * 1_000_000_000, u64::from(n)).is_some() {
                return Err(format!("invalid frame selection: {field}"));
            }
            continue;
        }
        let (lo, hi) = field.split_once('-').unwrap_or((field, field));
        let parse = |s: &str| s.trim().parse::<u32>().ok().filter(|&n| n != 0).map(u64::from);
        let (Some(lo), Some(hi)) = (parse(lo), parse(hi)) else {
            return Err(format!("invalid frame selection: {field}"));
        };
        if hi < lo || hi - lo >= 256 {
            return Err(format!("invalid frame range: {field}"));
        }
        selected.extend(lo..=hi);
        if selected.len() > 256 {
            return Err("select up to 256 frames".into());
        }
    }
    if requested + selected.len() as u64 > 256 {
        return Err("select up to 256 frames".into());
    }
    prepare(dir, selected, times, images)?;
    ARMED.store(true, Ordering::Release);
    Ok(())
}

pub fn open(dir: &Path, images: bool) -> Result<(), String> {
    prepare(dir, BTreeSet::new(), BTreeMap::new(), images)?;
    ARMED.store(true, Ordering::Release);
    Ok(())
}

pub fn ask(frames: u32) -> Result<(), String> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let session = SESSION.get().ok_or("no frame work folder was given")?;
    if frames == 0 || frames > 64 || ASKED.load(Ordering::Acquire) {
        return Err("frame work takes 1 to 64 frames, once at a time".into());
    }
    if !crate::frame::start_present_sampling(SCENE, 1, 0, || NEXT.fetch_add(1, Ordering::Relaxed)) {
        return Err("presents are being sampled already".into());
    }
    let mut r = session.lock().unwrap_or_else(|e| e.into_inner());
    let first = r.number + 4;
    r.selected.extend(first..first + u64::from(frames));
    recorded::pause(false);
    ASKED.store(true, Ordering::Release);
    ARMED.store(true, Ordering::Release);
    Ok(())
}

pub fn busy() -> bool {
    if !ASKED.load(Ordering::Acquire) {
        return false;
    }
    let Some(session) = SESSION.get() else { return false };
    let r = session.lock().unwrap_or_else(|e| e.into_inner());
    if !r.selected.is_empty() || r.pending.values().any(|pending| pending.capture.is_some()) {
        return true;
    }
    drop(r);
    crate::frame::stop_present_sampling(SCENE);
    recorded::pause(true);
    ASKED.store(false, Ordering::Release);
    false
}

fn prepare(dir: &Path, selected: BTreeSet<u64>, times: BTreeMap<u64, u64>, images: bool) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for &number in &selected {
        let path = file(dir, number);
        if path.exists() || (images && path.with_extension("pvplanes").exists()) {
            return Err(format!("{} already exists", path.display()));
        }
    }
    SESSION
        .set(Mutex::new(Recorder {
            writer: Some(writer()?),
            dir: dir.to_owned(),
            current: None,
            pending: BTreeMap::new(),
            selected,
            times,
            start: None,
            images,
            number: 0,
            requested: 0,
            steps: Vec::new(),
            lists: Vec::new(),
            generations: BTreeMap::new(),
            objects: BTreeMap::new(),
            count: 0,
            incomplete: None,
        }))
        .map_err(|_| "a frame work capture is already running")?;
    recorded::enable();
    Ok(())
}

fn file(dir: &Path, number: u64) -> PathBuf {
    dir.join(format!("frame-{number:06}.pvwork"))
}

impl Recorder {
    fn object(&mut self, ptr: This) -> u32 {
        let next = self.objects.len() as u32;
        *self.objects.entry(ptr as usize).or_insert(next)
    }

    fn advance(&mut self) -> Option<(PathBuf, Frame)> {
        let now = crate::frame::monotonic_ns();
        let elapsed_ns = now.saturating_sub(*self.start.get_or_insert(now));
        let number = self.number;
        let steps = std::mem::take(&mut self.steps);
        let incomplete = std::mem::take(&mut self.incomplete);
        self.objects.clear();
        self.generations.clear();
        let lists = std::mem::take(&mut self.lists);
        self.count = 0;
        self.number += 1;
        let save = self.selected.remove(&number);
        while self.times.first_key_value().is_some_and(|(&ns, _)| ns <= elapsed_ns) {
            let (_, n) = self.times.pop_first().unwrap();
            self.selected.extend(self.number..self.number + n);
        }
        if self.times.is_empty() && self.selected.is_empty() {
            ARMED.store(false, Ordering::Release);
        }
        if !save {
            return None;
        }
        self.requested += 1;
        if let Some(reason) = incomplete {
            tracing::error!(number, reason, "frame work: refusing a partial frame");
            return None;
        }
        let Some(mark) = self.current else {
            tracing::error!(number, "frame work: no submitted lists");
            return None;
        };
        Some((
            file(&self.dir, number),
            Frame {
                number,
                boundary: mark.boundary(),
                elapsed_ns,
                lanes: BTreeMap::new(),
                lists,
                steps,
            },
        ))
    }
    fn update(
        &mut self,
        mark: PresentMark,
        apply: impl FnOnce(&mut Pending),
    ) -> Option<(mpsc::SyncSender<WriteJob>, WriteJob)> {
        let pending = self.pending.get_mut(&mark)?;
        apply(pending);
        if !pending.presented || pending.remaining != 0 {
            return None;
        }
        let pending = self.pending.remove(&mark).unwrap();
        let (writer, path, mut frame) = pending.capture?;
        if self.images && pending.picture.is_none() {
            return None;
        }
        frame.lanes = pending.lanes;
        Some((writer, WriteJob(path, frame, pending.picture)))
    }

    fn coalesced(&mut self, mark: PresentMark, merged: u64) {
        if merged == 0 {
            return;
        }
        if let Some(pending) = self.pending.get_mut(&mark) {
            pending.remaining = pending.remaining.saturating_sub(merged);
        }
    }
}

pub(in crate::d3d12x) fn present() -> Option<crate::frame::PresentCall> {
    let enter = crate::frame::PresentCall::enter;
    if !ARMED.load(Ordering::Relaxed) {
        return enter();
    }
    let Some(session) = SESSION.get().filter(|_| crate::frame::benchmark_measured_active() || ASKED.load(Ordering::Acquire)) else {
        return enter();
    };
    let mut session = session.lock().unwrap_or_else(|e| e.into_inner());
    let value = enter();
    let capture = session.advance();
    if let Some(mark) = session.current.take() {
        if let Some((path, frame)) = capture
            && value.is_some()
            && let Some(writer) = &session.writer
        {
            let send = writer.send.clone();
            session.pending.entry(mark).or_default().capture = Some((send, path, frame));
        } else {
            session.pending.remove(&mark);
        }
    }
    while session.pending.len() > 8 {
        session.pending.pop_first();
        tracing::error!("frame work: a pending present did not arrive");
    }
    value
}

fn update(mark: PresentMark, apply: impl FnOnce(&mut Pending)) {
    let Some(session) = SESSION.get() else { return };
    let job = {
        let mut session = session.lock().unwrap_or_else(|e| e.into_inner());
        session.update(mark, apply)
    };
    if let Some((writer, job)) = job
        && writer.send(job).is_err()
    {
        tracing::error!("frame work: writer disconnected");
    }
}

/// Releases `merged` pending batch counts that were coalesced into a single physical submit under
/// `mark`, leaving the remaining count to be decremented when `submitted` records that submit.
pub(in crate::d3d12x) fn coalesced(mark: PresentMark, merged: u64) {
    if merged == 0 {
        return;
    }
    let Some(session) = SESSION.get() else { return };
    let mut session = session.lock().unwrap_or_else(|e| e.into_inner());
    session.coalesced(mark, merged);
}

pub(in crate::d3d12x) fn prologue<T, E>(
    mark: Option<PresentMark>,
    lane: usize,
    cmd: VkCommandBuffer,
    record: impl FnOnce() -> Result<T, E>,
) -> Result<T, E> {
    let Some(mark) = mark.filter(|m| {
        SESSION
            .get()
            .is_some_and(|s| s.lock().unwrap_or_else(|e| e.into_inner()).pending.contains_key(m))
    }) else {
        return record();
    };
    recorded::begin(cmd, 0);
    let result = record();
    if result.is_ok() {
        let mut stream = Stream::default();
        stream.finish(cmd);
        update(mark, |pending| {
            pending.lanes.entry(lane).or_default().prologues.push(stream);
        });
    } else {
        recorded::take(cmd);
    }
    result
}

pub(in crate::d3d12x) fn submitted(mark: PresentMark, lane: usize, batches: &[crate::vk::Submission<'_>], title: bool) {
    update(mark, |pending| {
        if title {
            pending.remaining = pending.remaining.saturating_sub(1);
        }
        let mut points = |values: &[crate::vk::ffi::VkSemaphoreSubmitInfo]| {
            values
                .iter()
                .map(|value| {
                    let next = pending.semaphores.len() as u32;
                    let semaphore = *pending.semaphores.entry(value.semaphore).or_insert(next);
                    Point {
                        semaphore,
                        value: value.value,
                        stages: value.stageMask,
                    }
                })
                .collect()
        };
        let sent = batches
            .iter()
            .map(|b| Batch {
                commands: b.cmds.len() as u32,
                waits: points(b.waits),
                signals: points(b.signals),
            })
            .collect();
        pending.lanes.entry(lane).or_default().submits.push(sent);
    });
}

pub(in crate::d3d12x) fn finish(
    mark: PresentMark,
    ctx: &'static crate::vk::VkContext,
    planes: &[crate::vk::Plane<'_>],
    waits: Option<&[(crate::vk::ffi::VkSemaphore, u64)]>,
) {
    let Some(session) = SESSION.get() else { return };
    let images = {
        let r = session.lock().unwrap_or_else(|e| e.into_inner());
        if !r.pending.contains_key(&mark) {
            return;
        }
        r.images
    };
    let picture = if images {
        match waits.map(|w| planes::capture(ctx, planes, w)) {
            Some(Ok(snapshot)) => Some(snapshot),
            Some(Err(error)) => {
                tracing::error!(%error, "could not record presentation layers");
                None
            }
            None => {
                tracing::error!("frame work: presentation submission failed");
                None
            }
        }
    } else {
        None
    };
    update(mark, |pending| {
        pending.picture = picture;
        pending.presented = true;
    });
}

fn current() -> Option<std::sync::MutexGuard<'static, Recorder>> {
    if !ARMED.load(Ordering::Relaxed) {
        return None;
    }
    let r = SESSION.get()?.lock().unwrap_or_else(|e| e.into_inner());
    (r.selected.first() == Some(&r.number)).then_some(r)
}

pub(in crate::d3d12x) fn execute(
    queue: This,
    lane: usize,
    lists: &[This],
    batches: u64,
    draws: u64,
    mark: impl FnOnce() -> Option<PresentMark>,
) -> Option<PresentMark> {
    let Some(session) = SESSION.get().filter(|_| ARMED.load(Ordering::Relaxed)) else {
        return mark();
    };
    let mut r = session.lock().unwrap_or_else(|e| e.into_inner());
    let boundary = mark();
    if batches == 0 || r.selected.first() != Some(&r.number) || r.incomplete.is_some() {
        return boundary;
    }
    let Some(mark) = boundary else {
        r.incomplete = Some("no sampled submission boundary".into());
        return None;
    };
    if r.current.replace(mark).is_some_and(|old| old != mark) {
        r.incomplete = Some("submission boundary changed before present".into());
    }
    r.pending.entry(mark).or_default().remaining += batches;
    let queue = r.object(queue);
    let mut captured = Vec::new();
    for (index, &ptr) in lists.iter().enumerate() {
        let Some(list) = (unsafe { ptr.cast::<CommandList>().as_ref() }).filter(|l| l.closed && !l.opened.is_empty())
        else {
            continue;
        };
        let Some(log) = list.work.as_ref() else {
            r.incomplete = Some(format!(
                "lane {lane}, list {index}: no recording for {} command buffers",
                list.opened.len()
            ));
            break;
        };
        if let Some(&id) = r.generations.get(&log.serial) {
            captured.push(id);
            continue;
        }
        r.count += log.inputs.len();
        if r.count > MAX_COMMANDS {
            r.incomplete = Some(format!(
                "lane {lane}, list {index}: {} inputs exceed the limit",
                r.count
            ));
            break;
        }
        if log.stream.buffers.len() != list.opened.len() {
            r.incomplete = Some(format!(
                "lane {lane}, list {index}: recorded {} of {} command buffers",
                log.stream.buffers.len(),
                list.opened.len()
            ));
            break;
        }
        let id = r.lists.len() as u32;
        r.generations.insert(log.serial, id);
        r.lists.push(List::clone(log));
        captured.push(id);
    }
    r.steps.push(Step::Execute {
        queue,
        lane,
        batches,
        draws,
        lists: captured,
    });
    boundary
}

pub(in crate::d3d12x) fn fence(queue: This, lane: usize, ptr: This, value: u64, signal: bool) {
    if let Some(mut r) = current() {
        let queue = r.object(queue);
        let fence = r.object(ptr);
        r.steps.push(Step::Fence {
            queue,
            lane,
            signal,
            fence,
            value,
        });
    }
}

impl Frame {
    fn save(&self, path: &Path, picture: Option<planes::Snapshot>) -> std::io::Result<()> {
        if path.try_exists()? {
            return Err(std::io::ErrorKind::AlreadyExists.into());
        }
        self.validate().map_err(std::io::Error::other)?;
        let mut tmp = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
        let data = serde_json::to_vec(self)?;
        if data.len() as u64 > MAX_BYTES {
            return Err(std::io::Error::other("frame exceeds 128 MiB"));
        }
        tmp.write_all(MAGIC)?;
        let id = blake3::hash(&data);
        tmp.write_all(id.as_bytes())?;
        let mut writer = zstd::stream::write::Encoder::new(&mut tmp, 1)?;
        writer.write_all(&data)?;
        writer.finish()?;
        if let Some(picture) = picture {
            planes::save(&path.with_extension("pvplanes"), id.to_hex().to_string(), picture)?;
        }
        tmp.persist_noclobber(path)?;
        Ok(())
    }

    pub fn read(path: &Path) -> std::io::Result<(Self, String)> {
        let mut f = std::fs::File::open(path)?;
        let mut header = [0; 40];
        f.read_exact(&mut header)?;
        if &header[..8] != MAGIC {
            return Err(std::io::Error::other("not a PVWORK01 recording"));
        }
        let mut data = Vec::new();
        let mut reader = zstd::stream::read::Decoder::new(f)?;
        reader.window_log_max(27)?;
        reader.take(MAX_BYTES + 1).read_to_end(&mut data)?;
        let hash = blake3::hash(&data);
        if data.len() as u64 > MAX_BYTES || hash.as_bytes() != &header[8..] {
            return Err(std::io::Error::other("incomplete or damaged frame recording"));
        }
        let frame: Self = serde_json::from_slice(&data)?;
        frame.validate().map_err(std::io::Error::other)?;
        Ok((frame, hash.to_hex().to_string()))
    }
}
