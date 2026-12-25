use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering::Relaxed};
use std::sync::{Arc, OnceLock, mpsc};

use pengvin_probe::Mutex;
use pengvin_shader::native::HwStage;

use super::{BoundAttachment, CommandList, D3d12BarrierGroup, D3d12ResourceBarrier, This, crumbs, index_bytes, indirect, pipeline, resource, textures};
use crate::d3d12x::barriers::{BUFFER_BARRIER_BYTES, GLOBAL_BARRIER_BYTES, MOST_READ, TEXTURE_BARRIER_BYTES};

mod walk;
pub(super) use walk::Usage;
use walk::{Seen, USAGES, Walk};

pub(super) type Extra = (Usage, u64, u64, u32);

const PAGE: u64 = 64 << 10;
const REACH: u64 = 256 << 20;
const PAGES_AT_ONCE: usize = 2048;
const HELD: usize = 64;

const IDLE: u8 = 0;
const ASKED: u8 = 1;
const ARMED: u8 = 2;
const LEAD: u32 = 3;
const PATIENCE: u32 = 400;

static STATE: AtomicU8 = AtomicU8::new(IDLE);
static UNWRITTEN: AtomicU32 = AtomicU32::new(0);
static SHELF: Mutex<Shelf> = Mutex::new(Shelf { writer: None, waited: 0, bare: false, skip: 0, left: 0, events: Vec::new() });
static FOUND: Mutex<Found> = Mutex::new(Found { rows: String::new(), codes: Vec::new() });

struct Shelf {
    writer: Option<mpsc::Sender<Frame>>,
    waited: u32,
    bare: bool,
    skip: u32,
    left: u32,
    events: Vec<Event>,
}

struct Found {
    rows: String,
    codes: Vec<(String, Vec<u8>)>,
}

enum Event {
    Execute { lane: usize, queue: usize, owner: u64, log: Option<Arc<Log>> },
    Fence { lane: usize, queue: usize, fence: usize, value: u64, signal: bool },
}

struct Frame {
    number: u64,
    events: Vec<Event>,
}

struct Call {
    call: u32,
    what: &'static str,
    pipeline: usize,
    programs: [u32; 4],
    details: (u32, u32),
    spans: u32,
    roots: u32,
}

struct Span {
    usage: Usage,
    stage: u8,
    known: bool,
    from: u32,
    at: u64,
    bytes: u64,
    held: u32,
}

#[derive(Default)]
pub(super) struct Log {
    calls: Vec<Call>,
    details: Vec<u64>,
    spans: Vec<Span>,
    roots: Vec<(u8, u8, [u32; 32])>,
    words: Vec<u32>,
    held: HashMap<(u64, u32), u32>,
    dynamic: Vec<u64>,
}

const fn stage_name(stage: u8) -> &'static str {
    const NAMES: [&str; 10] = ["ls", "hs", "es", "gs", "vs", "ps", "ms", "cs", "as", "-"];
    NAMES[if stage < 9 { stage as usize } else { 9 }]
}

fn stage_code(stage: HwStage) -> u8 {
    match stage {
        HwStage::Ls => 0,
        HwStage::Hs => 1,
        HwStage::Es => 2,
        HwStage::Gs => 3,
        HwStage::Vs => 4,
        HwStage::Ps => 5,
        HwStage::Ms => 6,
        HwStage::Cs => 7,
        HwStage::As => 8,
    }
}

#[inline]
fn armed() -> bool {
    STATE.load(Relaxed) == ARMED
}

fn peek(at: u64, out: &mut [u32]) -> bool {
    let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), 4 * out.len()) };
    crumbs::peek(at, bytes)
}

impl Log {
    pub(super) fn begin() -> Option<Arc<Self>> {
        armed().then(Arc::default)
    }

    fn call(&mut self, call: u32, what: &'static str, detail: &[u64], pipeline: usize, programs: [u32; 4]) {
        let first = self.details.len() as u32;
        self.details.extend_from_slice(detail);
        self.calls.push(Call {
            call,
            what,
            pipeline,
            programs,
            details: (first, detail.len() as u32),
            spans: self.spans.len() as u32,
            roots: self.roots.len() as u32,
        });
    }

    fn hold(&mut self, at: u64, words: &[u32]) -> u32 {
        if words.is_empty() {
            return 0;
        }
        let key = (at, words.len() as u32);
        if let Some(&held) = self.held.get(&key)
            && self.words[held as usize - 1..][..words.len()] == *words
        {
            return held;
        }
        let held = self.words.len() as u32 + 1;
        self.words.extend_from_slice(words);
        self.held.insert(key, held);
        held
    }

    fn seen(&mut self, stage: u8, seen: Seen<'_>) {
        let from = self.calls.last().map_or(0, |call| call.spans as usize);
        let twin = self.spans[from..].iter().any(|span| {
            span.stage == stage && span.usage == seen.usage && span.known == seen.known && span.at == seen.at && span.bytes == seen.bytes
                && (seen.known || span.from == seen.from)
        });
        if twin {
            return;
        }
        let held = self.hold(seen.at, seen.words);
        self.spans.push(Span { usage: seen.usage, stage, known: seen.known, from: seen.from, at: seen.at, bytes: seen.bytes, held });
    }

    fn extra(&mut self, spans: &[Extra]) {
        for &(usage, at, bytes, from) in spans {
            let mut words = [0u32; HELD];
            let taken = if matches!(usage, Usage::Arguments | Usage::Count) { (bytes as usize / 4).min(HELD) } else { 0 };
            let held = if taken != 0 && peek(at, &mut words[..taken]) { self.hold(at, &words[..taken]) } else { 0 };
            self.spans.push(Span { usage, stage: 9, known: true, from, at, bytes, held });
        }
    }
}

struct Stage {
    code: u8,
    first: u8,
    wave64: bool,
    user: pipeline::StageUser,
    walk: Arc<Walk>,
}

struct Plan {
    programs: [u32; 4],
    stages: Vec<Stage>,
}

fn user_of(stage: HwStage, users: &[pipeline::StageUser]) -> Option<pipeline::StageUser> {
    use pipeline::StageKind::{Amplification, Compute, Geometry, Mesh, Pixel, Vertex};
    let kind = |kind| users.iter().copied().find(|user| user.kind == kind);
    match stage {
        HwStage::Ps => kind(Pixel),
        HwStage::Cs => kind(Compute),
        HwStage::As => kind(Amplification),
        HwStage::Ms => kind(Mesh).or_else(|| kind(Vertex)),
        HwStage::Gs => kind(Geometry).or_else(|| kind(Vertex)),
        _ => kind(Vertex),
    }
}

fn walk_of(program: u32, stage: HwStage, wave64: bool, code: impl FnOnce() -> Vec<u8>) -> Arc<Walk> {
    static WALKS: OnceLock<Mutex<HashMap<(u32, bool), Arc<Walk>>>> = OnceLock::new();
    let walks = WALKS.get_or_init(Mutex::default);
    if let Some(walk) = walks.lock().unwrap_or_else(|e| e.into_inner()).get(&(program, wave64)) {
        return Arc::clone(walk);
    }
    let code = code();
    let walk = Arc::new(Walk::new(&code, wave64));
    let name = format!("{program:08x}-{}-wave{}.bin", stage_name(stage_code(stage)), if wave64 { 64 } else { 32 });
    FOUND.lock().unwrap_or_else(|e| e.into_inner()).codes.push((name, code));
    Arc::clone(walks.lock().unwrap_or_else(|e| e.into_inner()).entry((program, wave64)).or_insert(walk))
}

fn plan(pso: &pipeline::PipelineState) -> Arc<Plan> {
    static PLANS: OnceLock<Mutex<HashMap<usize, Arc<Plan>>>> = OnceLock::new();
    let plans = PLANS.get_or_init(Mutex::default);
    if let Some(plan) = plans.lock().unwrap_or_else(|e| e.into_inner()).get(&pso.serial) {
        return Arc::clone(plan);
    }
    let (programs, origin) = pso.work_identity();
    let mut stages = Vec::new();
    if let Some(graphics) = pso.graphics_programs() {
        for (stage, code, inputs) in graphics.iter() {
            let Some(user) = user_of(*stage, pso.users()) else { continue };
            let late = matches!(stage, HwStage::Hs | HwStage::Gs | HwStage::Es | HwStage::Ls) || *stage == HwStage::Ms && inputs.ngg_es_verts != 0;
            let walk = walk_of(code.program_id(), *stage, inputs.wave64, || code.bytes().into_owned());
            stages.push(Stage { code: stage_code(*stage), first: if late { 8 } else { 0 }, wave64: inputs.wave64, user, walk });
        }
    } else if let Some(args) = pso.dispatch
        && let Some(program) = pso.compute_program()
    {
        let wave64 = program.wave64;
        let walk = walk_of(programs[0], HwStage::Cs, wave64, || program.code);
        stages.push(Stage { code: stage_code(HwStage::Cs), first: 0, wave64, user: args.user, walk });
    }
    let mut row = format!("{}\t{}\t", pso.serial, programs.map(|id| format!("{id:08x}")).join(","));
    if let Some(origin) = origin {
        origin.iter().for_each(|byte| {
            let _ = write!(row, "{byte:02x}");
        });
    }
    let _ = write!(row, "\t{}", stages.iter().map(|s| format!("{}:{}:{}:{:?}", stage_name(s.code), s.first, s.user.sgprs, s.user.kind)).collect::<Vec<_>>().join(","));
    let _ = writeln!(row, "\t{}", pso.fixed_text());
    FOUND.lock().unwrap_or_else(|e| e.into_inner()).rows.push_str(&row);
    let plan = Arc::new(Plan { programs, stages });
    Arc::clone(plans.lock().unwrap_or_else(|e| e.into_inner()).entry(pso.serial).or_insert(plan))
}

fn place(att: &BoundAttachment) -> u32 {
    att.mip | att.first_layer << 8 | att.layer_count << 20
}

fn buffer_or_image(res: This) -> (u64, u64) {
    resource::made(res).map_or((0, 0), |made| (made.address, if made.desc.dimension < 2 { made.desc.width } else { 0 }))
}

impl CommandList {
    #[inline]
    pub(super) fn witnessed(&mut self, what: &'static str, detail: &[u64], spans: &[Extra]) {
        if self.witness.is_some() {
            self.note(what, detail, spans);
        }
    }

    #[cold]
    fn note(&mut self, what: &'static str, detail: &[u64], spans: &[Extra]) {
        let call = self.calls;
        if let Some(log) = self.witness.as_mut().and_then(Arc::get_mut) {
            log.call(call, what, detail, 0, [0; 4]);
            log.extra(spans);
        }
    }

    #[inline]
    pub(super) fn witness_work(&mut self, graphics: bool, what: &'static str, detail: &[u64], spans: &[Extra]) {
        if self.witness.is_some() {
            self.gather(graphics, what, detail, spans);
        }
    }

    #[cold]
    fn gather(&mut self, graphics: bool, what: &'static str, detail: &[u64], spans: &[Extra]) {
        let Some(mut shared) = self.witness.take() else { return };
        if let Some(log) = Arc::get_mut(&mut shared)
            && self.cmd != 0
        {
            let pso = self.point_mut(graphics).pso.take();
            if let Some(pso) = pso.as_deref() {
                let plan = plan(pso);
                if graphics {
                    self.dynamic(log);
                }
                log.call(self.calls, what, detail, pso.serial, plan.programs);
                if graphics && self.graphics.has_vertex && (self.vb_dirty || self.vb_table_va == 0) {
                    self.stage_vertex_table();
                }
                for stage in &plan.stages {
                    let mut file = [0u32; 32];
                    self.fill_stage_file(&mut file, stage.user, graphics);
                    let root = self.point(graphics).root;
                    let heaps = if root.inline_heaps != 0 && root.end != u8::MAX { usize::from(root.end) + usize::from(root.inline_heaps) } else { 0 };
                    let lead = if stage.user.kind == pipeline::StageKind::Vertex { 3 } else { 2 };
                    let count = usize::from(stage.user.sgprs).max(heaps).max(lead).min(32);
                    log.roots.push((stage.code, count as u8, file));
                    let mut user = [(0u8, 0u32); 32];
                    for (k, slot) in user.iter_mut().enumerate() {
                        *slot = (stage.first + k as u8, file[k]);
                    }
                    stage.walk.run(stage.wave64, &user[..count], peek, |seen| log.seen(stage.code, seen));
                }
            } else {
                log.call(self.calls, what, detail, 0, [0; 4]);
            }
            log.extra(spans);
            self.point_mut(graphics).pso = pso;
        }
        self.witness = Some(shared);
    }

    fn dynamic(&self, log: &mut Log) {
        let bits = |value: f32| u64::from(value.to_bits());
        let mut now = vec![self.viewport_count as u64];
        for v in &self.viewports[..self.viewport_count] {
            now.extend([v.x, v.y, v.width, v.height, v.minDepth, v.maxDepth].map(bits));
        }
        now.push(self.scissor_count as u64);
        for r in &self.scissors[..self.scissor_count] {
            now.extend([r.offset.x as u32, r.offset.y as u32, r.extent.width, r.extent.height].map(u64::from));
        }
        now.push(self.topology.map_or(u64::MAX, u64::from));
        now.extend(self.blend_constants.map(bits));
        now.extend([self.stencil_ref_front, self.stencil_ref_back].map(u64::from));
        now.extend([self.depth_bounds_min, self.depth_bounds_max].map(bits));
        let bias = self.depth_bias.unwrap_or(self.graphics.depth_bias);
        now.extend([bias.0, bias.1, bias.2].map(bits));
        now.extend([self.sample_mask, u64::from(self.quad_hidden)]);
        if log.dynamic != now {
            log.call(self.calls, "state", &now, 0, [0; 4]);
            log.dynamic = now;
        }
    }

    pub(super) fn witness_draw(&mut self, indexed: bool, [count, instances, first, base, start]: [u32; 5]) {
        if self.witness.is_none() {
            return;
        }
        let detail = [count, instances, first, base, start].map(u64::from);
        if indexed {
            let each = u64::from(index_bytes(self.index_buffer.format));
            let index = (Usage::Index, self.index_buffer.va + u64::from(first) * each, u64::from(count) * each, self.index_buffer.format);
            self.gather(true, "draw indexed", &detail, &[index]);
        } else {
            self.gather(true, "draw", &detail, &[]);
        }
    }

    pub(super) fn witness_indirect(&mut self, kind: u32, va: u64, stride: u32, max: u32, count: u64) {
        if self.witness.is_none() {
            return;
        }
        let (graphics, what) = match kind {
            indirect::ARG_DISPATCH | indirect::ARG_DISPATCH_SINGLE => (false, "dispatch indirect"),
            indirect::ARG_DISPATCH_MESH => (true, "mesh indirect"),
            indirect::ARG_DRAW => (true, "draw indirect"),
            _ => (true, "draw indexed indirect"),
        };
        let detail = [u64::from(kind), u64::from(stride), u64::from(max)];
        let index = (Usage::Index, self.index_buffer.va, u64::from(self.index_buffer.size), self.index_buffer.format);
        let arguments = (Usage::Arguments, va, u64::from(stride) * u64::from(max.max(1)), 0);
        let mut spans = vec![arguments];
        if count != 0 {
            spans.push((Usage::Count, count, 4, 0));
        }
        if kind == indirect::ARG_DRAW_INDEXED {
            spans.push(index);
        }
        self.gather(graphics, what, &detail, &spans);
    }

    pub(super) fn witness_targets(&mut self) {
        if self.witness.is_none() {
            return;
        }
        let (mut detail, mut spans) = (Vec::new(), Vec::new());
        let colors = self.rtvs[..self.rtv_count].iter().flatten().map(|att| (Usage::Color, att));
        for (usage, att) in colors.chain(self.dsv.iter().map(|att| (Usage::Depth, att))) {
            detail.extend([att.native.map_or(0, |n| n.image), u64::from(att.dxgi_format), u64::from(att.width), u64::from(att.height)]);
            spans.push((usage, att.va, 0, place(att)));
        }
        self.note("targets", &detail, &spans);
    }

    pub(super) fn witness_clear(&mut self, att: &BoundAttachment, depth: bool, aspect: u32, value: super::VkClearValue, rects: (u32, *const [i32; 4])) {
        if self.witness.is_none() {
            return;
        }
        let usage = if depth { Usage::Depth } else { Usage::Color };
        let image = att.native.map_or(0, |n| n.image);
        let value = if depth {
            let value = unsafe { value.depthStencil };
            [value.depth.to_bits(), value.stencil, 0, 0]
        } else {
            unsafe { value.color.uint32 }
        };
        let mut detail = vec![image, u64::from(aspect), u64::from(att.width), u64::from(att.height)];
        detail.extend(value.map(u64::from));
        if !rects.1.is_null() {
            let rects = unsafe { std::slice::from_raw_parts(rects.1, (rects.0 as usize).min(64)) };
            detail.extend(rects.iter().flatten().map(|&edge| u64::from(edge as u32)));
        }
        self.note("clear", &detail, &[(usage, att.va, 0, place(att)), (Usage::Clear, att.va, 0, place(att))]);
    }

    pub(super) fn witness_resources(&mut self, what: &'static str, detail: &[u64], spans: &[(Usage, This, u64, u32)]) {
        if self.witness.is_none() {
            return;
        }
        let spans: Vec<Extra> = spans
            .iter()
            .map(|&(usage, res, offset, from)| {
                let (at, bytes) = buffer_or_image(res);
                (usage, at + offset, bytes.saturating_sub(offset), from)
            })
            .collect();
        self.note(what, detail, &spans);
    }

    pub(super) fn witness_states(&mut self, slice: &[D3d12ResourceBarrier]) {
        if self.witness.is_none() {
            return;
        }
        let (mut detail, mut spans) = (Vec::new(), Vec::new());
        for (k, b) in slice.iter().enumerate() {
            let t = &b.transition;
            detail.extend([b.ty, b.flags].map(u64::from));
            if b.ty == 0 {
                detail.extend([t.subresource, t.state_before, t.state_after].map(u64::from));
            }
            let (at, bytes) = if b.ty == 1 || t.resource.is_null() { (0, 0) } else { buffer_or_image(t.resource) };
            spans.push((Usage::Barrier, at, bytes, k as u32));
        }
        self.note("state barriers", &detail, &spans);
    }

    pub(super) fn witness_groups(&mut self, groups: &[D3d12BarrierGroup]) {
        if self.witness.is_none() {
            return;
        }
        let (mut detail, mut spans) = (Vec::new(), Vec::new());
        for group in groups {
            let (stride, resource) = match group.ty {
                0 => (GLOBAL_BARRIER_BYTES, None),
                1 => (TEXTURE_BARRIER_BYTES, Some(6)),
                2 => (BUFFER_BARRIER_BYTES, Some(4)),
                _ => continue,
            };
            if group.ptr.is_null() || group.count > MOST_READ {
                continue;
            }
            for k in 0..group.count as usize {
                let raw: Vec<u32> = (0..stride / 4).map(|w| unsafe { group.ptr.add(k * stride + 4 * w).cast::<u32>().read_unaligned() }).collect();
                let entry = detail.len() as u32;
                detail.push(u64::from(group.ty));
                detail.extend(raw.iter().map(|&w| u64::from(w)));
                let (at, bytes) = resource.map_or((0, 0), |at: usize| {
                    let pointer = u64::from(raw[at]) | u64::from(raw[at + 1]) << 32;
                    if pointer == 0 { (0, 0) } else { buffer_or_image(pointer as usize as This) }
                });
                spans.push((Usage::Barrier, at, bytes, entry));
            }
        }
        self.note("barriers", &detail, &spans);
    }

    pub(super) fn witness_builds(&mut self, builds: &[crate::host_rt::OwnedBuild]) {
        if self.witness.is_none() {
            return;
        }
        let (mut detail, mut spans) = (Vec::new(), Vec::new());
        for (k, build) in builds.iter().enumerate() {
            let k = k as u32;
            detail.extend([u64::from(build.is_tlas), u64::from(build.flags), u64::from(build.num_descs), build.geometries.len() as u64]);
            spans.push((Usage::Tree, build.dest_va, 0, k));
            if build.source_va != 0 {
                spans.push((Usage::CopySource, build.source_va, 0, k));
            }
            spans.push((Usage::Scratch, build.scratch_va, 0, k));
            if build.instance_descs_va != 0 {
                spans.push((Usage::Vertices, build.instance_descs_va, 0, k));
            }
        }
        self.note("structures built", &detail, &spans);
    }
}

pub fn open(dir: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dir.join("programs")).map_err(|why| format!("{}: {why}", dir.display()))?;
    let (send, frames) = mpsc::channel::<Frame>();
    let dir = dir.to_path_buf();
    std::thread::Builder::new()
        .name("frame-witness".into())
        .spawn(move || {
            for frame in frames {
                let number = frame.number;
                match write(&dir, &frame) {
                    Ok(calls) => tracing::info!(number, calls, dir = %dir.display(), "frame witness written"),
                    Err(why) => tracing::error!(number, %why, "frame witness not written"),
                }
                UNWRITTEN.fetch_sub(1, Relaxed);
            }
        })
        .map_err(|why| format!("frame witness: {why}"))?;
    SHELF.lock().unwrap_or_else(|e| e.into_inner()).writer = Some(send);
    Ok(())
}

pub fn ask(frames: u32) -> Result<(), String> {
    let mut shelf = SHELF.lock().unwrap_or_else(|e| e.into_inner());
    if shelf.writer.is_none() {
        return Err("the frame witness has no folder".into());
    }
    if shelf.left != 0 || frames == 0 {
        return Err("the frame witness takes one to a few frames, once at a time".into());
    }
    (shelf.waited, shelf.bare) = (0, false);
    (shelf.skip, shelf.left) = (LEAD, frames);
    shelf.events.clear();
    UNWRITTEN.fetch_add(frames, Relaxed);
    STATE.store(ASKED, Relaxed);
    Ok(())
}

pub fn busy() -> bool {
    UNWRITTEN.load(Relaxed) != 0
}

#[inline]
pub(in crate::d3d12x) fn executed(queue: This, lane: usize, lists: &[This]) {
    if !armed() {
        return;
    }
    let mut shelf = SHELF.lock().unwrap_or_else(|e| e.into_inner());
    for &list in lists {
        let Some(list) = (unsafe { list.cast::<CommandList>().as_ref() }) else { continue };
        shelf.events.push(Event::Execute { lane, queue: queue as usize, owner: list.recording, log: list.witness.clone() });
    }
}

#[inline]
pub(in crate::d3d12x) fn fence(queue: This, lane: usize, fence: This, value: u64, signal: bool) {
    if armed() {
        let event = Event::Fence { lane, queue: queue as usize, fence: fence as usize, value, signal };
        SHELF.lock().unwrap_or_else(|e| e.into_inner()).events.push(event);
    }
}

#[inline]
pub(in crate::d3d12x) fn present() {
    let state = STATE.load(Relaxed);
    if state == IDLE {
        return;
    }
    let mut shelf = SHELF.lock().unwrap_or_else(|e| e.into_inner());
    if state == ASKED {
        let bare = pengvin_probe::bare();
        let turned = std::mem::replace(&mut shelf.bare, bare) && !bare;
        shelf.waited += 1;
        if turned || shelf.waited >= PATIENCE {
            STATE.store(ARMED, Relaxed);
        }
        return;
    }
    let events = std::mem::take(&mut shelf.events);
    if shelf.skip != 0 {
        shelf.skip -= 1;
        return;
    }
    if shelf.left == 0 {
        return;
    }
    shelf.left -= 1;
    if shelf.left == 0 {
        STATE.store(IDLE, Relaxed);
    }
    let frame = Frame { number: crate::frame::current(), events };
    if shelf.writer.as_ref().is_none_or(|writer| writer.send(frame).is_err()) {
        UNWRITTEN.fetch_sub(1, Relaxed);
    }
}

struct Sheet(zstd::stream::write::Encoder<'static, BufWriter<std::fs::File>>);

impl Sheet {
    fn new(path: PathBuf) -> std::io::Result<Self> {
        Ok(Self(zstd::stream::write::Encoder::new(BufWriter::new(std::fs::File::create(path)?), 1)?))
    }

    fn row(&mut self, row: std::fmt::Arguments<'_>) -> std::io::Result<()> {
        self.0.write_fmt(row)?;
        self.0.write_all(b"\n")
    }

    fn end(self) -> std::io::Result<()> {
        self.0.finish()?.flush()
    }
}

fn joined<T: std::fmt::LowerHex>(values: &[T]) -> String {
    let mut out = String::new();
    for (k, value) in values.iter().enumerate() {
        let _ = write!(out, "{}{value:x}", if k == 0 { "" } else { "," });
    }
    out
}

fn write(dir: &Path, frame: &Frame) -> std::io::Result<usize> {
    let name = |what: &str| dir.join(format!("{:06}-{what}.zst", frame.number));
    let mut calls = Sheet::new(name("calls.tsv"))?;
    let mut accesses = Sheet::new(name("accesses.tsv"))?;
    let mut memory = Sheet::new(name("memory.bin"))?;
    calls.row(format_args!("seq\tlane\texecute\towner\tcall\twhat\tpipeline\tprograms\tdetail\troots"))?;
    accesses.row(format_args!("seq\tstage\tusage\tknown\tat\tbytes\tfrom\theld"))?;
    let mut based: HashMap<*const Log, u32> = HashMap::new();
    let (mut seq, mut base) = (0usize, 0u32);
    let mut ranges = Vec::new();
    for (execute, event) in frame.events.iter().enumerate() {
        let (lane, owner, log) = match event {
            Event::Execute { lane, queue, owner, log } => {
                calls.row(format_args!("{seq}\t{lane}\t{execute}\t{owner}\t0\tlist\t0\t0\t{queue:x}\t"))?;
                seq += 1;
                (lane, owner, log)
            }
            Event::Fence { lane, queue, fence, value, signal } => {
                let what = if *signal { "signal" } else { "wait" };
                calls.row(format_args!("{seq}\t{lane}\t{execute}\t0\t0\t{what}\t0\t0\t{queue:x},{fence:x},{value:x}\t"))?;
                seq += 1;
                continue;
            }
        };
        let Some(log) = log else {
            calls.row(format_args!("{seq}\t{lane}\t{execute}\t{owner}\t0\tnot witnessed\t0\t0\t\t"))?;
            seq += 1;
            continue;
        };
        let start = match based.get(&Arc::as_ptr(log)) {
            Some(&start) => start,
            None => {
                let start = base;
                based.insert(Arc::as_ptr(log), start);
                for word in &log.words {
                    memory.0.write_all(&word.to_le_bytes())?;
                }
                base += log.words.len() as u32;
                start
            }
        };
        for (k, call) in log.calls.iter().enumerate() {
            let next = log.calls.get(k + 1);
            let details = &log.details[call.details.0 as usize..][..call.details.1 as usize];
            let roots = &log.roots[call.roots as usize..next.map_or(log.roots.len(), |next| next.roots as usize)];
            let mut text = String::new();
            for (stage, count, file) in roots {
                let _ = write!(text, "{}{}:{}", if text.is_empty() { "" } else { ";" }, stage_name(*stage), joined(&file[..usize::from(*count)]));
            }
            calls.row(format_args!(
                "{seq}\t{lane}\t{execute}\t{owner}\t{}\t{}\t{}\t{}\t{}\t{text}",
                call.call, call.what, call.pipeline, joined(&call.programs), joined(details)
            ))?;
            for span in &log.spans[call.spans as usize..next.map_or(log.spans.len(), |next| next.spans as usize)] {
                let held = if span.held == 0 { 0 } else { u64::from(start) + u64::from(span.held) };
                accesses.row(format_args!(
                    "{seq}\t{}\t{}\t{}\t{:x}\t{}\t{:x}\t{held}",
                    stage_name(span.stage), USAGES[span.usage as usize], u8::from(span.known), span.at, span.bytes, span.from
                ))?;
                if span.known && span.at != 0 {
                    ranges.push((span.at, span.bytes.clamp(1, REACH)));
                }
            }
            seq += 1;
        }
    }
    calls.end()?;
    accesses.end()?;
    memory.end()?;
    let mut images = Sheet::new(name("images.tsv"))?;
    images.row(format_args!("{}", textures::ROWS))?;
    for (row, span) in textures::rows() {
        images.row(format_args!("{row}"))?;
        ranges.extend(span);
    }
    images.end()?;
    places(Sheet::new(name("places.tsv"))?, ranges)?;
    let found = std::mem::replace(&mut *FOUND.lock().unwrap_or_else(|e| e.into_inner()), Found { rows: String::new(), codes: Vec::new() });
    let mut pipelines = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("pipelines.tsv"))?;
    pipelines.write_all(found.rows.as_bytes())?;
    for (name, code) in found.codes {
        std::fs::write(dir.join("programs").join(name), code)?;
    }
    Ok(seq)
}

fn places(mut sheet: Sheet, mut ranges: Vec<(u64, u64)>) -> std::io::Result<()> {
    sheet.row(format_args!("at\tbytes\tplace\tpool\toffset\tabout"))?;
    ranges.sort_unstable();
    let mut pages: Vec<usize> = Vec::new();
    for (at, bytes) in ranges {
        let (first, last) = (at / PAGE, (at + bytes - 1) / PAGE);
        let first = pages.last().map_or(first, |&page| first.max((page as u64 / PAGE) + 1));
        pages.extend((first..=last).map(|page| (page * PAGE) as usize));
    }
    let mut run: Option<(usize, usize, &'static str, Option<crate::um::Under>)> = None;
    let mut told = std::collections::HashSet::new();
    let mut flush = |run: Option<(usize, usize, &'static str, Option<crate::um::Under>)>| {
        let Some((at, bytes, place, under)) = run else { return Ok(()) };
        let (pool, offset) = under.map_or((-1, 0), |under| (i64::from(under.pool), under.offset));
        let about = if told.insert((pool, place)) { crate::um::tell_now(at) } else { String::new() };
        sheet.row(format_args!("{at:x}\t{bytes}\t{place}\t{pool}\t{offset:x}\t{about}"))
    };
    for pages in pages.chunks(PAGES_AT_ONCE) {
        let spans: Vec<(usize, usize)> = pages.iter().map(|&page| (page, PAGE as usize)).collect();
        let at: Vec<u64> = pages.iter().map(|&page| page as u64).collect();
        let lives = crate::um::lives_each(&spans);
        let under = crate::um::pages_at_each(&at);
        for ((&page, lives), under) in pages.iter().zip(lives).zip(under) {
            let place = [("vram", lives.vram), ("gtt", lives.gtt), ("ram", lives.ram), ("nowhere", lives.nowhere)].into_iter().max_by_key(|&(_, bytes)| bytes).map_or("nowhere", |(place, _)| place);
            match &mut run {
                Some((at, bytes, held, known))
                    if *at + *bytes == page && *held == place
                        && known.map(|known| (known.pool, known.offset + *bytes as u64)) == under.map(|under| (under.pool, under.offset)) =>
                {
                    *bytes += PAGE as usize;
                }
                _ => {
                    flush(run.take())?;
                    run = Some((page, PAGE as usize, place, under));
                }
            }
        }
    }
    flush(run)?;
    sheet.end()
}
