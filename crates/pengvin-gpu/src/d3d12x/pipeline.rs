#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use pengvin_probe::Mutex;

use pengvin_shader::native::{self, DepthClass, HwStage, NativeProgram, StageIo, header as nh, primitive_header as ph};
use pengvin_shader::linkage::InputElement;
use pengvin_shader::{Container, FourCC};
use pengvin_shader::spirv::{MeshTopology, Root, StageInputs};

use crate::d3d12x::backend::{
    self, Program, Recipe, ShaderCode, ShaderObjectDesc,
    VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_GEOMETRY_BIT,
    VK_SHADER_STAGE_MESH_BIT_EXT, VK_SHADER_STAGE_TASK_BIT_EXT, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
    VK_SHADER_STAGE_VERTEX_BIT,
};
use super::draw_state::{Blend, DrawState, Face};
use crate::d3d12x::compiler::StageSize;
use crate::d3d12x::objects::{self, Bound, Made, StageInput, StageObject};
use crate::object::{
    self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid,
};
use crate::resource::PAGEABLE_IIDS;

mod demand;
pub(super) mod depth;
mod fused;
pub(super) mod hits;
mod joined;
mod material;
pub(super) mod order;
pub(super) mod plan;
mod revalidate;
pub(super) mod rows;
mod rules;
mod specialize;
pub(in crate::d3d12x) use fused::fused;
pub(in crate::d3d12x) use revalidate::{precompile_object, revalidate_compute};

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const STATE_OBJECT_IIDS: [Iid; 4] = [
    guid(
        0x47016943,
        0xfca8,
        0x4594,
        [0x93, 0xea, 0xaf, 0x25, 0x8b, 0x55, 0x34, 0x6d],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

type CachedSpirv = Arc<objects::Spirv>;

#[derive(Default)]
struct Translations {
    entries: HashMap<[u8; 32], (CachedSpirv, u64)>,
    clock: u64,
    bytes: usize,
}

static SHADER_CACHE: std::sync::LazyLock<Mutex<Translations>> = std::sync::LazyLock::new(Default::default);

struct Blake3Feed<'a>(&'a mut blake3::Hasher);

impl std::hash::Hasher for Blake3Feed<'_> {
    fn write(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }

    fn finish(&self) -> u64 {
        0
    }
}

pub(super) fn compiler_profile(hash: &mut blake3::Hasher, target: &pengvin_shader::Target) {
    hash.update(b"pengvin-prediction-profile-v1");
    target.hash(&mut Blake3Feed(hash));
    hash.update(&super::c2::shader_key());
    hash.update(&super::pro_shadows::shader_key());
    hash.update(&super::sun_rays::shader_key());
    hash.update(&pengvin_shader::hit_sun::shader_key());
    hash.update(&[u8::from(crate::external::raw::offered())]);
    if let Some(card) = pengvin_core::gpu::nvidia::plan() {
        hash.update(b"topology");
        for word in [card.sm, card.sms, card.warps_per_sm, card.shared_bytes] {
            hash.update(&word.to_le_bytes());
        }
        hash.update(&card.l2_bytes.to_le_bytes());
    }
    for switch in pengvin_core::switch::all() {
        if switch.applies() == pengvin_core::switch::Applies::Launch {
            hash.update(switch.key().as_bytes());
            hash.update(&[u8::from(switch.on())]);
        }
    }
}

fn graphics_body(code: &[u8]) -> Option<&[u8]> {
    let (tags, body) = code.split_at_checked(24)?;
    if !tags.chunks_exact(12).all(|tag| u32_at(tag, 0) >> 16 == 0xd580 && u32_at(tag, 4) >> 18 == 0xff) {
        return None;
    }
    let reads_pc = body.as_chunks::<4>().0.iter().any(|word| {
        let w = u32::from_le_bytes(*word);
        w >> 23 == 0x176 || matches!(w & 0xff80_ff00, 0xbe80_1f00 | 0xbe80_2000 | 0xbe80_2100)
    });
    (!reads_pc).then_some(body)
}

impl Recipe<'_> {
    fn translation(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        let key = rules::key_options(self, &mut hasher);
        key.as_ref().unwrap_or(&self.options).hash(&mut Blake3Feed(&mut hasher));
        if let Program::Native(module) = self.program {
            hasher.update(module.hash().as_bytes());
        }
        let code = self.source();
        if matches!(self.program, Program::Title) && self.options.nvk_sfu_program(code) {
            hasher.update(b"nvk-sfu-v1");
        }
        hasher.update(&(code.len() as u64).to_le_bytes());
        if self.options.target.nvidia_shapes
            && matches!(self.stage, HwStage::Ms | HwStage::Ps | HwStage::Vs)
            && matches!(self.program, Program::Title)
            && !self.options.long_sun_depth
            && !self.options.separate_sun_depth
            && self.options.rq_part_off.is_none()
            && let Some(body) = graphics_body(code)
        {
            hasher.update(b"graphics-body");
            hasher.update(body);
        } else {
            hasher.update(code);
        }
        *hasher.finalize().as_bytes()
    }

    fn roots(&self, object: &StageObject, translation: &[u8; 32]) -> Arc<[Root]> {
        static KNOWN: OnceLock<Mutex<HashMap<[u8; 32], Arc<[Root]>>>> = OnceLock::new();
        if !self.options.target.root_buffers
            || matches!(self.program, Program::Native(_))
            || object.translation() != translation
        {
            return Arc::default();
        }
        let known = KNOWN.get_or_init(Default::default);
        if let Some(roots) = known.lock().unwrap_or_else(|e| e.into_inner()).get(translation) {
            return Arc::clone(roots);
        }
        let roots: Arc<[Root]> = pengvin_shader::spirv::roots(self.source(), &self.options)
            .inspect_err(|why| tracing::error!(program = format_args!("{:08x}", self.id), %why, "a program's root buffers are unknown"))
            .unwrap_or_default()
            .into();
        known.lock().unwrap_or_else(|e| e.into_inner()).insert(*translation, Arc::clone(&roots));
        roots
    }

    fn unpatched(&self, key: &[u8; 32]) -> Result<super::object_store::translation::Module, String> {
        let catalog = backend::initialized().and_then(|vk| vk.object_store.catalog.as_ref());
        super::object_store::translation::Module::translate(catalog, key, self)
    }
}

fn cached(recipe: &Recipe<'_>, key: [u8; 32]) -> CachedSpirv {
    {
        let mut cache = SHADER_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        cache.clock += 1;
        let tick = cache.clock;
        if let Some((hit, last)) = cache.entries.get_mut(&key) {
            *last = tick;
            return hit.clone();
        }
    }
    let mut proof = None;
    let result = recipe.unpatched(&key).and_then(|mut module| {
        let mut bound = 0;
        backend::bind_literals(&mut module.words, &module.literal_samplers, |_, _| bound += 1);
        if bound == module.literal_samplers.len() {
            proof = module.proof;
        } else if super::compiler::is_beside() {
            return Err(UNNUMBERED.to_owned());
        }
        Ok(module.words)
    });
    let size = result.as_ref().map_or(0, |words| words.len() * 4);
    let arc = Arc::new(objects::Spirv { words: result, proofs: proof.into_iter().collect() });
    let mut cache = SHADER_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((hit, _)) = cache.entries.get(&key) {
        return hit.clone();
    }
    let budget = super::objects::warm::memory_budget();
    while cache.entries.len() >= 512 || cache.bytes + size > budget {
        let Some((&old, _)) = cache.entries.iter().min_by_key(|(_, (_, tick))| tick) else {
            break;
        };
        if let Some((old, _)) = cache.entries.remove(&old) {
            cache.bytes -= old.words.as_ref().map_or(0, |words| words.len() * 4);
        }
    }
    let tick = cache.clock;
    if size <= budget {
        cache.entries.insert(key, (arc.clone(), tick));
        cache.bytes += size;
    }
    arc
}

type CachedCompiled = Arc<Result<super::object_store::translation::Module, String>>;

fn sized(input: &StageInput, compiled: &CachedCompiled) -> Option<StageSize> {
    let compiled = (**compiled).as_ref().ok()?;
    let spirv_key = compiled
        .literal_samplers
        .is_empty()
        .then(|| input.spirv_key(&compiled.words));
    Some(StageSize::with_spirv_key(&compiled.words, spirv_key))
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct DispatchArgs {
    pub threads: [u32; 3],
    pub user: StageUser,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StageKind {
    /// A vertex shader of the console's vertex ABI: s[0:1] the vertex buffer table, s2 the
    /// vertex offset.
    Vertex,
    /// A merged geometry stage (NGG primitive): s0..s7 are system values.
    Geometry,
    Mesh,
    Amplification,
    Pixel,
    Compute,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct StageUser {
    pub kind: StageKind,
    pub sgprs: u8,
}

const MAX_STAGE_USERS: usize = 6;

#[derive(Clone, Copy, Debug)]
struct InlineStageUsers {
    items: [StageUser; MAX_STAGE_USERS],
    len: u8,
}

impl Default for InlineStageUsers {
    fn default() -> Self {
        Self {
            items: [StageUser { kind: StageKind::Vertex, sgprs: 0 }; MAX_STAGE_USERS],
            len: 0,
        }
    }
}

impl InlineStageUsers {
    fn try_push(&mut self, user: StageUser) -> Result<(), String> {
        let idx = usize::from(self.len);
        if idx >= MAX_STAGE_USERS {
            return Err(format!("graphics pipeline has more than {MAX_STAGE_USERS} stage users"));
        }
        self.items[idx] = user;
        self.len += 1;
        Ok(())
    }

    #[inline]
    fn as_slice(&self) -> &[StageUser] {
        &self.items[..usize::from(self.len)]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "frame-work", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Targets {
    pub colors: [u32; 8],
    pub count: u8,
    pub depth: u32,
    pub stencil: u32,
    pub samples: u32,
    pub topology_type: u32,
    /// Drawn as the console's rect list on a card without one: our geometry stage is bound behind
    /// the vertex stage, and `topology_type` is the triangle list it is drawn as.
    pub rect: bool,
    /// Drawn under a quad mask on a host whose pixel stages demote the pixels it hides: there a pixel
    /// stage that tests depth before the shader tests it after, so a hidden pixel writes no depth.
    pub masked: bool,
    pub mesh_statistics: bool,
    pub mesh_rows: bool,
    #[cfg_attr(feature = "frame-work", serde(default))]
    pub mesh_table: bool,
}

impl Targets {
    pub(super) fn compact_mesh_rows(&self) -> bool {
        self.count == 0 || self.count == 6 && backend::get().is_some_and(|vk| vk.quad_mask_on_card().is_some())
    }

    pub(super) fn mesh_pass(&self, gfx: pengvin_shader::HostGfx) -> bool {
        use crate::vk::ffi::{VK_FORMAT_D16_UNORM, VK_FORMAT_D32_SFLOAT_S8_UINT};
        self.samples == 1
            && (self.count == 0 && matches!(self.depth, VK_FORMAT_D16_UNORM | VK_FORMAT_D32_SFLOAT_S8_UINT)
                || self.count == 6 && self.depth == VK_FORMAT_D32_SFLOAT_S8_UINT
                    && matches!(gfx, pengvin_shader::HostGfx::Gfx10_3 | pengvin_shader::HostGfx::Gfx11))
    }
}

/// `DB_SHADER_CONTROL.DEPTH_BEFORE_SHADER`.
const DEPTH_BEFORE_SHADER: u32 = 1 << 12;

enum CodeData {
    Raw(Box<[u8]>),
    Deflated(Box<[u8]>),
}

struct CodeBytes {
    table_loads: [OnceLock<Box<[(super::crumbs::Source, u32)]>>; 2],
    stages: [OnceLock<Arc<super::reach::Stage>>; 2],
    hash: [u8; 32],
    raw_len: usize,
    program_id: u32,
    interned: bool,
    data: CodeData,
}


static CODE_STORE: OnceLock<Mutex<HashMap<[u8; 32], Weak<CodeBytes>>>> = OnceLock::new();

fn code_store() -> &'static Mutex<HashMap<[u8; 32], Weak<CodeBytes>>> {
    CODE_STORE.get_or_init(|| Mutex::new(HashMap::new()))
}

impl Drop for CodeBytes {
    fn drop(&mut self) {
        if self.interned
            && let Some(store) = CODE_STORE.get()
            && let Ok(mut map) = store.lock()
            && map.get(&self.hash).is_some_and(|w| w.strong_count() == 0)
        {
            map.remove(&self.hash);
        }
    }
}

#[derive(Clone)]
pub(crate) struct CodeBlob(Arc<CodeBytes>);

impl CodeBlob {
    fn new(code: Vec<u8>, compact: bool) -> Self {
        if compact { Self::compact(code) } else { Self::raw(code) }
    }

    pub(super) fn table_loads(&self, wave64: bool) -> &[(super::crumbs::Source, u32)] {
        self.0.table_loads[usize::from(wave64)].get_or_init(|| super::crumbs::stage_loads(&self.bytes(), wave64))
    }

    pub(super) fn stage(&self, wave64: bool) -> &Arc<super::reach::Stage> {
        self.0.stages[usize::from(wave64)].get_or_init(|| Arc::new(super::reach::Stage::of(&self.bytes(), wave64)))
    }

    pub(crate) fn raw(code: Vec<u8>) -> Self {
        let raw_len = code.len();
        let program_id = pengvin_shader::spirv::program_id(&code);
        Self(Arc::new(CodeBytes {
            table_loads: Default::default(),
            stages: Default::default(),
            hash: [0; 32],
            raw_len,
            program_id,
            interned: false,
            data: CodeData::Raw(code.into_boxed_slice()),
        }))
    }

    pub(crate) fn compact(code: Vec<u8>) -> Self {
        let hash = *blake3::hash(&code).as_bytes();
        if let Some(existing) = code_store()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&hash)
            .and_then(Weak::upgrade)
        {
            return Self(existing);
        }
        let raw_len = code.len();
        let program_id = pengvin_shader::spirv::program_id(&code);
        let data = compress_code(code);
        let mut map = code_store().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(&hash).and_then(Weak::upgrade) {
            return Self(existing);
        }
        let arc = Arc::new(CodeBytes {
            table_loads: Default::default(),
            stages: Default::default(),
            hash,
            raw_len,
            program_id,
            interned: true,
            data,
        });
        map.insert(hash, Arc::downgrade(&arc));
        Self(arc)
    }

    pub(crate) fn program_id(&self) -> u32 {
        self.0.program_id
    }

    pub(crate) fn raw_len(&self) -> usize {
        self.0.raw_len
    }

    pub(crate) fn bytes(&self) -> Cow<'_, [u8]> {
        match &self.0.data {
            CodeData::Raw(bytes) => Cow::Borrowed(bytes),
            CodeData::Deflated(packed) => {
                let mut out = vec![0u8; self.0.raw_len];
                let (inflated, rc) = zlib_rs::decompress_slice(
                    &mut out,
                    packed,
                    zlib_rs::InflateConfig { window_bits: -15 },
                );
                debug_assert_eq!(rc, zlib_rs::ReturnCode::Ok);
                debug_assert_eq!(inflated.len(), self.0.raw_len);
                Cow::Owned(out)
            }
        }
    }
}

fn compress_code(code: Vec<u8>) -> CodeData {
    if code.len() <= 128 {
        return CodeData::Raw(code.into_boxed_slice());
    }
    thread_local! {
        static SCRATCH: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }
    const SCRATCH_CAP: usize = 256 << 10;
    let bound = zlib_rs::compress_bound(code.len());
    let config = zlib_rs::DeflateConfig {
        window_bits: -15,
        ..zlib_rs::DeflateConfig::new(1)
    };
    let packed = SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < bound {
            buf.resize(bound, 0);
        }
        let (out, rc) = zlib_rs::compress_slice(&mut buf[..bound], &code, config);
        let kept = (rc == zlib_rs::ReturnCode::Ok && out.len() + 16 < code.len())
            .then(|| out.to_vec().into_boxed_slice());
        if buf.capacity() > SCRATCH_CAP {
            *buf = Vec::new();
        }
        kept
    });
    match packed {
        Some(bytes) => CodeData::Deflated(bytes),
        None => CodeData::Raw(code.into_boxed_slice()),
    }
}

pub(crate) type GraphicsPrograms = Arc<[(HwStage, CodeBlob, StageInputs)]>;

pub(crate) type CompactCompute = NativeProgram<CodeBlob>;

impl<'a> From<&'a CodeBlob> for Cow<'a, [u8]> {
    fn from(code: &'a CodeBlob) -> Self {
        code.bytes()
    }
}

struct InternedFixedState {
    hash: u64,
    interned: bool,
    state: FixedState,
}

static FIXED_STATES: OnceLock<Mutex<HashMap<u64, Vec<Weak<InternedFixedState>>>>> = OnceLock::new();

fn fixed_states() -> &'static Mutex<HashMap<u64, Vec<Weak<InternedFixedState>>>> {
    FIXED_STATES.get_or_init(|| Mutex::new(HashMap::new()))
}

impl Drop for InternedFixedState {
    fn drop(&mut self) {
        if self.interned
            && let Some(store) = FIXED_STATES.get()
            && let Ok(mut map) = store.lock()
            && let Some(bucket) = map.get_mut(&self.hash)
        {
            bucket.retain(|w| w.strong_count() > 0);
            if bucket.is_empty() {
                map.remove(&self.hash);
            }
        }
    }
}

#[derive(Clone)]
struct FixedStateRef(Arc<InternedFixedState>);

impl FixedStateRef {
    fn raw(state: FixedState) -> Self {
        Self(Arc::new(InternedFixedState {
            hash: 0,
            interned: false,
            state,
        }))
    }

    fn intern(state: FixedState) -> Self {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        state.hash(&mut hasher);
        let hash = hasher.finish();
        // Hold any upgraded probes until after releasing the table lock so dropping the last
        // strong reference never re-enters `FIXED_STATES` from `InternedFixedState::drop`.
        let mut probed: Vec<Arc<InternedFixedState>> = Vec::new();
        let mut found = None;
        let mut map = fixed_states().lock().unwrap_or_else(|e| e.into_inner());
        let bucket = map.entry(hash).or_default();
        bucket.retain(|w| match w.upgrade() {
            Some(arc) => {
                if found.is_none() && arc.state == state {
                    found = Some(arc);
                } else {
                    probed.push(arc);
                }
                true
            }
            None => false,
        });
        let result = if let Some(existing) = found {
            Self(existing)
        } else {
            let arc = Arc::new(InternedFixedState {
                hash,
                interned: true,
                state,
            });
            bucket.push(Arc::downgrade(&arc));
            Self(arc)
        };
        drop(map);
        drop(probed);
        result
    }
}

impl std::ops::Deref for FixedStateRef {
    type Target = FixedState;
    fn deref(&self) -> &FixedState {
        &self.0.state
    }
}

struct ComputeTemplate {
    tables: Arc<super::crumbs::Tables>,
    reach: Arc<super::reach::Cell>,
    program: Arc<CompactCompute>,
    plain: ObjectCell,
    counted: ObjectCell,
    trace: Arc<TraceCell>,
    joined: Arc<joined::JoinedCell>,
    measuring: Arc<joined::JoinedCell>,
    resolves: OnceLock<bool>,
}

impl ComputeTemplate {
    fn new(program: Arc<CompactCompute>) -> Self {
        Self {
            program,
            tables: Arc::default(),
            reach: Arc::default(),
            plain: ObjectCell::empty(),
            counted: ObjectCell::empty(),
            trace: Arc::default(),
            joined: Arc::default(),
            measuring: Arc::default(),
            resolves: OnceLock::new(),
        }
    }

    fn cell(&self, counted: bool) -> &ObjectCell {
        if counted { &self.counted } else { &self.plain }
    }
}

#[derive(Default)]
struct TraceCell {
    asked: AtomicBool,
    bound: OnceLock<Option<Arc<Binding>>>,
}

struct GraphicsTemplate {
    draw_offsets: [u32; 2],
    tables: Arc<super::crumbs::Tables>,
    reach: Arc<super::reach::Cell>,
    programs: GraphicsPrograms,
    state: FixedStateRef,
    imposters: bool,
    first: OnceLock<Box<Variant>>,
}

struct Variant {
    targets: Targets,
    mip_bias: i16,
    cell: ObjectCell,
    next: OnceLock<Box<Variant>>,
}

impl Variant {
    fn new(targets: Targets, mip_bias: i16) -> Self {
        Self { targets, mip_bias, cell: ObjectCell::empty(), next: OnceLock::new() }
    }
}

#[repr(align(64))]
pub(super) struct Binding {
    material_calls: std::sync::atomic::AtomicU32,
    material: OnceLock<Option<Arc<material::Material>>>,
    specialized: OnceLock<Arc<Binding>>,
    order: Arc<order::Cell>,
    hits: Arc<hits::Cell>,
    pub(super) draw_state_id: u32,
    pub(super) bound: Bound,
    pub(super) draw: Option<Box<DrawState>>,
}

enum PipelineKind {
    Graphics(GraphicsTemplate),
    Compute(ComputeTemplate),
    StateObject,
}

struct PromotingBinding {
    settled: OnceLock<Arc<Binding>>,
    slot: Mutex<Arc<Binding>>,
}

enum CachedBinding {
    Stable(Arc<Binding>),
    Promoting(Box<PromotingBinding>),
}

impl CachedBinding {
    fn new(binding: Arc<Binding>) -> Self {
        if binding.bound.pending_batch {
            Self::Promoting(Box::new(PromotingBinding {
                settled: OnceLock::new(),
                slot: Mutex::new(binding),
            }))
        } else {
            Self::Stable(binding)
        }
    }

    fn current(&self) -> Arc<Binding> {
        match self {
            Self::Stable(binding) => Arc::clone(binding.specialized.get().unwrap_or(binding)),
            Self::Promoting(promoting) => {
                if let Some(ready) = promoting.settled.get() {
                    return Arc::clone(ready.specialized.get().unwrap_or(ready));
                }
                let mut binding = promoting.slot.lock().unwrap_or_else(|e| e.into_inner());
                while let Some(ready) = binding.specialized.get() {
                    *binding = Arc::clone(ready);
                }
                if !binding.bound.pending_batch {
                    let _ = promoting.settled.set(Arc::clone(&binding));
                }
                Arc::clone(&binding)
            }
        }
    }
}

struct ObjectCell {
    bound: OnceLock<Option<CachedBinding>>,
    noted: AtomicBool,
    taken: AtomicU8,
    plan: OnceLock<Box<plan::Plan>>,
    ahead: OnceLock<Box<Ahead>>,
}

/// Who makes a cell's binding, so that no second job waits for the first: nobody yet, the job
/// started ahead of the first draw, or a draw.
const FREE: u8 = 0;
const BY_AHEAD: u8 = 1;
const BY_DRAW: u8 = 2;

struct Ahead {
    priority: Arc<super::compiler::StagePriority>,
    key: OnceLock<[u8; 32]>,
    done: Done,
}

impl ObjectCell {
    const fn empty() -> Self {
        Self {
            bound: OnceLock::new(),
            noted: AtomicBool::new(false),
            taken: AtomicU8::new(FREE),
            plan: OnceLock::new(),
            ahead: OnceLock::new(),
        }
    }

    fn planned(&self, programs: impl FnOnce() -> [u32; 4]) -> Option<([u8; 32], Bound)> {
        self.plan.get()?.bind(programs())
    }

    fn made(&self) -> bool {
        self.bound.get().is_some()
    }

    fn get_or_make(
        &self,
        programs: impl FnOnce() -> [u32; 4],
        make: impl FnOnce() -> Option<Arc<Binding>>,
    ) -> Option<Arc<Binding>> {
        let made = self.made();
        if !made && pengvin_win32::psm::ending() {
            return None;
        }
        let _waiting = if made { None } else { pengvin_linux::title_wait::begin(programs) };
        self.bound
            .get_or_init(|| {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(make)).ok().flatten().map(CachedBinding::new)
            })
            .as_ref()
            .map(CachedBinding::current)
    }
}

const DEPTH_WRITES: u8 = 1 << 0;
const STENCIL_WRITES: u8 = 1 << 1;
const DEPTH_OR_STENCIL_TESTS: u8 = 1 << 2;
const STENCIL_TESTS: u8 = 1 << 3;
const DEPTH_FLAGS_ALL: u8 = DEPTH_WRITES | STENCIL_WRITES | DEPTH_OR_STENCIL_TESTS | STENCIL_TESTS;

static PIPELINE_RELEASES: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(super) fn release_epoch() -> u64 {
    PIPELINE_RELEASES.load(Ordering::Relaxed)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum VrsMode {
    #[default]
    Auto,
    FullRes,
}

#[repr(C)]
pub(crate) struct PipelineState {
    object: Object,
    pub serial: usize,
    pub compute: bool,
    pub mesh: bool,
    pub storage: bool,
    pub wave32: bool,
    pub depth_bounds: bool,
    pub vrs_mode: VrsMode,
    pub regeneration: Option<crate::external::rr::Role>,
    pub counts_draws: bool,
    derived_parts: Option<u8>,
    depth_flags: u8,
    mesh_batch_depth: bool,
    mesh_batch_depth_stencil: bool,
    mesh_batch_color_limit: u8,
    depth: depth::Depth,
    rows: rows::Rows,
    pub strip_cut: u32,
    pub cull: (u32, u32),
    pub draw_offsets: [u32; 2],
    pub depth_bias: (f32, f32, f32),
    users: InlineStageUsers,
    pub dispatch: Option<DispatchArgs>,
    pub root_flags: Option<u32>,
    source: Option<Arc<super::first_use::Origin>>,
    /// The sun's trace for the frames Ray Reconstruction does not clean ([`super::sun_rays`]).
    filtered: Option<Held>,
    kind: PipelineKind,
}

fn next_pipeline() -> usize {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

impl PipelineState {
    fn graphics_template(&self) -> Option<&GraphicsTemplate> {
        match &self.kind {
            PipelineKind::Graphics(g) => Some(g),
            _ => None,
        }
    }

    pub(crate) fn resolves_hits(&self) -> bool {
        self.wave32
            && self.dispatch.is_some_and(|args| args.threads == [32, 1, 1])
            && self.compute_template().is_some_and(|c| {
                *c.resolves.get_or_init(|| pengvin_shader::spirv::resolves_hits(&c.program.code.bytes()))
            })
    }

    pub(crate) fn compute_program_id(&self) -> Option<u32> {
        self.compute_template().map(|c| c.program.code.program_id())
    }

    fn compute_template(&self) -> Option<&ComputeTemplate> {
        match &self.kind {
            PipelineKind::Compute(c) => Some(c),
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn users(&self) -> &[StageUser] {
        self.users.as_slice()
    }

    pub(super) fn material_stages(&self) -> bool {
        self.graphics_template().is_some_and(|t| t.programs.len() == 2
            && t.programs.iter().any(|(stage, _, opts)| *stage == HwStage::Ms && opts.mesh_rows))
    }

    #[inline]
    pub(super) fn batches_mesh(&self, targets: &Targets) -> bool {
        match (targets.count, targets.stencil) {
            (0, 0) => self.mesh_batch_depth,
            (0, _) => self.mesh_batch_depth_stencil,
            (count, _) => count <= self.mesh_batch_color_limit,
        }
    }

    pub(super) fn fills_triangles(&self) -> bool {
        const WIREFRAME: u32 = 2;
        self.graphics_template().is_some_and(|g| {
            u32_at(&g.state.rasterizer, 0) != WIREFRAME && u32_at(&g.state.rasterizer, 40) == 0
        })
    }

    pub(super) fn draws_store(&self) -> bool {
        use super::crumbs::Shaders;
        self.graphics_template().is_none_or(|g| {
            g.tables.stores(|| Shaders::Graphics(Arc::clone(&g.programs))).copied().unwrap_or(true)
        })
    }

    pub(super) fn writes_color_zero(&self) -> bool {
        self.graphics_template().is_some_and(|g| {
            g.state.blend[8 + 36] & 0xf != 0 && written_slots(&g.programs) & 1 != 0
        })
    }

    pub(super) fn tests_equal_depth_only(&self) -> bool {
        !self.mesh && self.graphics_template().is_some_and(|g| g.state.read_only_equal())
    }

    pub(super) fn leaves_stencil(&self) -> bool {
        !self.mesh && self.depth_flags & STENCIL_TESTS == 0
    }

    #[inline]
    pub(crate) fn writes_depth(&self) -> bool {
        self.depth_flags & DEPTH_WRITES != 0
    }

    #[inline]
    pub(crate) fn writes_stencil(&self) -> bool {
        self.depth_flags & STENCIL_WRITES != 0
    }

    #[inline]
    pub(crate) fn cull_and_front_face(&self) -> (u32, u32) {
        self.cull
    }

    #[inline]
    pub(crate) fn tests_depth_or_stencil(&self) -> bool {
        self.depth_flags & DEPTH_OR_STENCIL_TESTS != 0
    }

    #[inline]
    pub(super) fn draw_offsets(&self) -> [u32; 2] {
        self.draw_offsets
    }

    pub(super) fn graphics_programs(&self) -> Option<&GraphicsPrograms> {
        self.graphics_template().map(|g| &g.programs)
    }

    pub(super) fn table_offsets(&self, source: super::crumbs::Source) -> Option<&super::crumbs::Offsets> {
        use super::crumbs::Shaders;
        match &self.kind {
            PipelineKind::Compute(c) => c.tables.get(source, || Shaders::Compute(Arc::clone(&c.program))),
            PipelineKind::Graphics(g) => g.tables.get(source, || Shaders::Graphics(Arc::clone(&g.programs))),
            PipelineKind::StateObject => None,
        }
    }

    #[inline]
    pub(super) fn first_reads(&self) -> Option<&'static crate::vk::tape::warm::Plan> {
        use super::crumbs::Shaders;
        match &self.kind {
            PipelineKind::Compute(c) => c.tables.plan(|| Shaders::Compute(Arc::clone(&c.program))),
            PipelineKind::Graphics(g) => g.tables.plan(|| Shaders::Graphics(Arc::clone(&g.programs))),
            PipelineKind::StateObject => None,
        }
    }

    pub(super) fn image_writes(&self) -> Option<&super::crumbs::ImageWrites> {
        use super::crumbs::Shaders;
        match &self.kind {
            PipelineKind::Compute(c) => c.tables.image_writes(|| Shaders::Compute(Arc::clone(&c.program))),
            PipelineKind::Graphics(g) => g.tables.image_writes(|| Shaders::Graphics(Arc::clone(&g.programs))),
            PipelineKind::StateObject => None,
        }
    }

    /// The memory its dispatches can touch, once a thread of ours has read the program and if it can be told.
    pub(super) fn reach(&self) -> Option<&Arc<super::reach::Reach>> {
        use super::crumbs::Shaders;
        match &self.kind {
            PipelineKind::Compute(c) => c.reach.get(|| Shaders::Compute(Arc::clone(&c.program))),
            PipelineKind::Graphics(g) => g.reach.get(|| Shaders::Graphics(Arc::clone(&g.programs))),
            PipelineKind::StateObject => None,
        }
    }

    pub(super) fn compact_compute(&self) -> Option<&Arc<CompactCompute>> {
        self.compute_template().map(|c| &c.program)
    }

    pub(super) fn compute_bound(&self, counted: bool) -> Option<Arc<Binding>> {
        let c = self.compute_template()?;
        self.first_compute(c, counted);
        let cell = c.cell(counted);
        let programs = || [c.program.code.program_id(), 0, 0, 0];
        cell.get_or_make(programs, || {
            if let Some((_, bound)) = cell.planned(programs) {
                return Some(Binding::new_compute(bound));
            }
            let binding = Binding::new_compute(use_compute(&c.program, counted)?);
            if binding.may_specialize() {
                binding.specialize_compute(Arc::clone(&c.program), counted);
            }
            Some(binding)
        })
    }

    #[cfg(feature = "frame-work")]
    pub(super) fn work_identity(&self) -> ([u32; 4], Option<[u8; 32]>) {
        let mut ids = [0; 4];
        if let Some(graphics) = self.graphics_template() {
            for (id, (_, code, _)) in ids.iter_mut().zip(graphics.programs.iter()) {
                *id = code.program_id();
            }
        } else {
            ids[0] = self.compute_template().map_or(0, |c| c.program.code.program_id());
        }
        (ids, self.source.as_ref().map(|o| o.id))
    }

    #[cfg(feature = "frame-work")]
    pub(super) fn fixed_text(&self) -> String {
        let Some(g) = self.graphics_template() else { return String::new() };
        let hex = |bytes: &[u8]| bytes.iter().map(|byte| format!("{byte:02x}")).collect::<String>();
        let s = &g.state;
        let colors = s.rtv_formats[..(s.rtv_count as usize).min(8)].iter().map(u32::to_string).collect::<Vec<_>>().join(",");
        format!("{}\t{}\t{}\t{:x}\t{colors}\t{}\t{}", hex(&s.blend), hex(&s.rasterizer), hex(&s.depth), s.sample_mask, s.dsv_format, s.samples)
    }

    pub(super) fn trace_bound(&self) -> Result<Arc<Binding>, &'static str> {
        let c = self.compute_template().ok_or("it is not a compute program")?;
        if !c.trace.asked.swap(true, Ordering::Relaxed) {
            let (program, trace) = (Arc::clone(&c.program), Arc::clone(&c.trace));
            super::compiler::specialize(move || {
                let bound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| trace_binding(&program))).ok().flatten();
                let _ = trace.bound.set(bound);
            });
        }
        match c.trace.bound.get() {
            Some(Some(bound)) => Ok(Arc::clone(bound)),
            Some(None) => Err("its trace is not one that can leave the filtering out"),
            None => Err("its trace is still compiling"),
        }
    }

    /// Builds the trace with the title's history and blur next to a raw one, on a thread of ours.
    fn filter_sun(&mut self) {
        let Some(c) = self.compute_template() else { return };
        let Some(cs) = super::sun_rays::filtered(&c.program, c.program.code.program_id()) else { return };
        let pso = Box::new(PipelineState { root_flags: self.root_flags, ..build_compute_pso(cs, true) });
        if let Some(c) = pso.compute_template() {
            // Its origin makes the raw one.
            c.plain.noted.store(true, Ordering::Relaxed);
        }
        let filtered = Held::new(Box::leak(pso));
        let building = Held::new(&filtered);
        super::compiler::specialize(move || drop({ building }.compute_bound(false)));
        self.filtered = Some(filtered);
    }

    /// The pipeline to record: a raw trace of the sun only while Ray Reconstruction cleans it.
    pub(super) fn current(&self) -> &Self {
        let built = |pso: &Self| pso.compute_template().is_some_and(|c| matches!(c.plain.bound.get(), Some(Some(_))));
        match &self.filtered {
            Some(filtered) if !crate::external::raw::reconstructing() && built(filtered) => filtered,
            _ => self,
        }
    }

    fn first_compute(&self, c: &ComputeTemplate, counted: bool) {
        let cell = c.cell(counted);
        if !cell.noted.load(Ordering::Relaxed) && !cell.noted.swap(true, Ordering::Relaxed) {
            super::first_use::note(super::first_use::Pending::Compute(
                Arc::clone(&c.program),
                counted,
                self.source.clone(),
            ));
        }
    }

    fn first_graphics(&self, t: &GraphicsTemplate, targets: &Targets, key: [u8; 32]) {
        if targets.mesh_rows || targets.mesh_table {
            return;
        }
        super::first_use::note(super::first_use::Pending::Graphics(
            Box::new(FirstGraphics {
                key,
                state: t.state.clone(),
                targets: *targets,
                derived_parts: self.derived_parts,
            }),
            self.source.clone(),
        ));
    }

    pub(super) fn graphics_made(&self, targets: &Targets) -> bool {
        self.graphics_template().is_some_and(|t| t.variant(*targets).cell.made())
    }

    pub(super) fn graphics_soon(&self, targets: &Targets, wait: std::time::Duration) -> Option<Arc<Binding>> {
        let cell = &self.graphics_template()?.variant(*targets).cell;
        if !cell.made() {
            let done = match (cell.taken.swap(BY_DRAW, Ordering::AcqRel), cell.ahead.get()) {
                (FREE, _) => {
                    let done = Done::default();
                    let asked = Asked { pso: Held::new(self), targets: *targets, done: Arc::clone(&done) };
                    let priority = super::compiler::StagePriority::current();
                    super::compiler::submit_urgent(move || {
                        let asked = asked;
                        priority.make(|| drop(asked.pso.graphics_bound(&asked.targets)));
                    });
                    done
                }
                (BY_AHEAD, Some(ahead)) => {
                    ahead.priority.register_wait();
                    Arc::clone(&ahead.done)
                }
                _ => return None,
            };
            if !wait.is_zero() {
                let ready = done.0.lock().unwrap_or_else(|e| e.into_inner());
                drop(done.1.wait_timeout_while(ready, wait, |ready| !*ready));
            }
            if !cell.made() {
                return None;
            }
        }
        self.graphics_bound(targets)
    }

    pub(super) fn graphics_bound(&self, targets: &Targets) -> Option<Arc<Binding>> {
        let t = self.graphics_template()?;
        let variant = t.variant(*targets);
        let cell = &variant.cell;
        if let Some(ahead) = cell.ahead.get() && !cell.made() {
            cell.taken.store(BY_DRAW, Ordering::Release);
            ahead.priority.register_wait();
        }
        let binding = cell.get_or_make(
            || t.program_ids(),
            || self.make_graphics(t, variant, |key| self.first_graphics(t, targets, key)),
        );
        if let Some(&key) = cell.ahead.get().and_then(|ahead| ahead.key.get())
            && !cell.noted.load(Ordering::Relaxed)
            && !cell.noted.swap(true, Ordering::Relaxed)
        {
            self.first_graphics(t, targets, key);
        }
        binding
    }

    pub(super) fn graphics_ahead(&self, targets: &Targets) {
        let Some(t) = self.graphics_template() else { return };
        let variant = t.variant(*targets);
        let cell = &variant.cell;
        let Some(ahead) = cell.ahead.get().filter(|_| !cell.made()) else { return };
        if cell.taken.compare_exchange(FREE, BY_AHEAD, Ordering::AcqRel, Ordering::Relaxed).is_err() {
            return;
        }
        Arc::clone(&ahead.priority).make(|| {
            drop(cell.get_or_make(
                || t.program_ids(),
                || {
                    self.make_graphics(t, variant, |key| {
                        let _ = ahead.key.set(key);
                    })
                },
            ));
        });
        tell(&ahead.done);
    }

    fn make_graphics(&self, t: &GraphicsTemplate, of: &Variant, first: impl FnOnce([u8; 32])) -> Option<Arc<Binding>> {
        let targets = &of.targets;
        if let Some((key, bound)) = of.cell.planned(|| t.program_ids()) {
            first(key);
            return Some(t.binding(targets, bound, false));
        }
        let staging = t.staging_at(targets, of.mip_bias);
        if targets.mesh_table && !staging.takes_table() {
            return None;
        }
        let key = staging.key();
        first(key);
        if declared_targets(&t.state, self.mesh) != Some(Targets { mesh_statistics: false, mesh_rows: false, mesh_table: false, ..*targets }) {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                tracing::warn!(
                    declared = ?declared_targets(&t.state, self.mesh),
                    drawn = ?targets,
                    "a draw's targets differ from its pipeline's declared formats: that variant is compiled at the draw"
                );
            });
        }
        let bound = staging.bind(t, key)?;
        Some(t.binding(targets, bound, staging.fills_rect))
    }
}

type Done = Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>;

fn tell(done: &Done) {
    *done.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
    done.1.notify_all();
}

struct Asked {
    pso: Held,
    targets: Targets,
    done: Done,
}

impl Drop for Asked {
    fn drop(&mut self) {
        if let Some(template) = self.pso.graphics_template() {
            let cell = &template.variant(self.targets).cell;
            if !cell.made() {
                cell.taken.store(FREE, Ordering::Release);
            }
        }
        tell(&self.done);
    }
}

struct Held(std::ptr::NonNull<PipelineState>);

unsafe impl Send for Held {}
unsafe impl Sync for Held {}

impl Held {
    fn new(pso: &PipelineState) -> Self {
        object::add_ref(std::ptr::from_ref(pso).cast());
        Self(std::ptr::NonNull::from(pso))
    }
}

impl std::ops::Deref for Held {
    type Target = PipelineState;
    fn deref(&self) -> &PipelineState {
        unsafe { self.0.as_ref() }
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        object::release_through_table(self.0.as_ptr().cast());
    }
}

impl GraphicsTemplate {
    fn new(draw_offsets: [u32; 2], tables: Arc<super::crumbs::Tables>, programs: GraphicsPrograms, state: FixedStateRef) -> Self {
        let imposters = programs.iter()
            .any(|(stage, code, _)| *stage == HwStage::Ps && super::imposters::drawn_by(code.program_id()));
        Self {
            draw_offsets,
            tables,
            reach: Arc::default(),
            programs,
            state,
            imposters,
            first: OnceLock::new(),
        }
    }

    fn mip_bias(&self) -> i16 {
        if self.imposters { super::imposters::mip_bias() } else { 0 }
    }

    fn staging(&self, targets: &Targets) -> Staging<'_> {
        self.staging_at(targets, self.mip_bias())
    }

    fn staging_at(&self, targets: &Targets, mip_bias: i16) -> Staging<'_> {
        Staging::new(&self.programs, &self.state, targets, mip_bias)
    }

    fn program_ids(&self) -> [u32; 4] {
        std::array::from_fn(|k| self.programs.get(k).map_or(0, |(_, code, _)| code.program_id()))
    }

    fn binding(&self, targets: &Targets, bound: Bound, fills_rect: bool) -> Arc<Binding> {
        let mut state = self.state.draw(targets, written_slots(&self.programs));
        if fills_rect {
            state.polygon_mode = crate::vk::ffi::VK_POLYGON_MODE_FILL_RECTANGLE_NV;
        }
        let state_id = super::draw_state::intern(&state);
        Binding::new_graphics(bound, state, state_id)
    }

    fn variant(&self, targets: Targets) -> &Variant {
        let mip_bias = self.mip_bias();
        let mut slot = &self.first;
        loop {
            let variant = slot.get_or_init(|| Box::new(Variant::new(targets, mip_bias)));
            if variant.targets == targets && variant.mip_bias == mip_bias {
                return variant;
            }
            slot = &variant.next;
        }
    }
}

fn declared_targets(state: &FixedState, mesh: bool) -> Option<Targets> {
    let mut t = Targets {
        count: state.rtv_count.min(8) as u8,
        samples: state.samples.max(1),
        topology_type: if mesh { 0 } else { state.topology_type },
        ..Targets::default()
    };
    if !mesh && !(1..=4).contains(&t.topology_type) {
        return None;
    }
    if !t.samples.is_power_of_two() || t.samples > 64 {
        return None;
    }
    for k in 0..usize::from(t.count) {
        if state.rtv_formats[k] != 0 {
            t.colors[k] = crate::vk::image::rtv_vk_format_for(state.rtv_formats[k], crate::vk::image::format_support())
                .map_or(0, |format| format as u32);
            if t.colors[k] == 0 {
                return None;
            }
        }
    }
    if state.dsv_format != 0 {
        let family = crate::vk::image::depth_family(state.dsv_format).unwrap_or(state.dsv_format);
        t.depth = backend::dxgi_to_vk_format(family);
        if t.depth == 0 || backend::vk_format_aspect(t.depth) & backend::VK_IMAGE_ASPECT_DEPTH_BIT == 0 {
            return None;
        }
        if backend::vk_format_aspect(t.depth) & backend::VK_IMAGE_ASPECT_STENCIL_BIT != 0 {
            t.stencil = t.depth;
        }
    }
    Some(t)
}

impl PipelineState {
    fn new(functions: &'static Table<24>, kind: PipelineKind) -> Self {
        Self {
            object: Object::new(functions),
            serial: next_pipeline(),
            kind,
            users: InlineStageUsers::default(),
            dispatch: None,
            source: None,
            filtered: None,
            depth_bias: (0.0, 0.0, 0.0),
            cull: (0, 0),
            draw_offsets: [0; 2],
            strip_cut: 0,
            root_flags: None,
            regeneration: None,
            counts_draws: false,
            compute: false,
            mesh: false,
            storage: true,
            wave32: false,
            depth_bounds: false,
            vrs_mode: VrsMode::Auto,
            derived_parts: None,
            depth_flags: DEPTH_FLAGS_ALL,
            mesh_batch_depth: false,
            mesh_batch_depth_stencil: false,
            mesh_batch_color_limit: 0,
            depth: depth::Depth::default(),
            rows: rows::Rows::default(),
        }
    }

    fn graphics(template: GraphicsTemplate, users: InlineStageUsers, mesh: bool, wave32: bool, derived_parts: Option<u8>) -> Self {
        let depth_bounds = template.state.depth_bounds;
        let depth_bias = template.state.depth_bias();
        let cull = (
            vk_cull_mode(u32_at(&template.state.rasterizer, 4)),
            vk_front_face(u32_at(&template.state.rasterizer, 8) != 0),
        );
        let draw_offsets = template.draw_offsets;
        let strip_cut = template.state.strip_cut;
        let depth_test = u32_at(&template.state.depth, 0) != 0;
        let writes_depth = depth_test && u32_at(&template.state.depth, 4) != 0;
        let stencil_test = u32_at(&template.state.depth, 12) != 0;
        let writes_stencil = stencil_test
            && (template.state.depth[17] != 0 || template.state.stencil_back_masks.is_some_and(|m| m[1] != 0));
        let depth_flags = (u8::from(writes_depth) * DEPTH_WRITES)
            | (u8::from(writes_stencil) * STENCIL_WRITES)
            | (u8::from(depth_test || stencil_test) * DEPTH_OR_STENCIL_TESTS)
            | (u8::from(stencil_test) * STENCIL_TESTS);
        let mesh_batch_depth =
            matches!(&*template.programs, [(HwStage::Ms, _, opts)] if opts.mesh_rows) && writes_depth;
        let mesh_batch_depth_stencil = mesh_batch_depth && (!writes_stencil || template.state.replaces_stencil_on_depth_pass());
        let mesh_batch_color_limit = if depth_test
            && template.programs.len() == 2
            && template.programs.iter().any(|(stage, _, opts)| *stage == HwStage::Ms && opts.mesh_rows)
        {
            let independent = u32_at(&template.state.blend, 4) != 0;
            let mut limit = 0u8;
            while limit < 8 {
                let at = 8 + 40 * if independent { usize::from(limit) } else { 0 };
                if u32_at(&template.state.blend, at) != 0 || u32_at(&template.state.blend, at + 4) != 0 {
                    break;
                }
                limit += 1;
            }
            limit
        } else {
            0
        };
        let vrs_mode = classify_vrs_mode(&template.programs);
        Self {
            users,
            depth_bias,
            cull,
            draw_offsets,
            strip_cut,
            mesh,
            wave32,
            depth_bounds,
            vrs_mode,
            derived_parts,
            depth_flags,
            mesh_batch_depth,
            mesh_batch_depth_stencil,
            mesh_batch_color_limit,
            depth: depth::Depth::new(&template.programs, &template.state),
            rows: rows::Rows::new(&template.programs),
            ..Self::new(&PIPELINE_FUNCTIONS, PipelineKind::Graphics(template))
        }
    }

    fn derive(&self, template: &GraphicsTemplate, state: FixedStateRef, new_parts: u8) -> PipelineState {
        let parts = self.derived_parts.unwrap_or(0) | new_parts;
        let derived = GraphicsTemplate::new(template.draw_offsets, Arc::clone(&template.tables), Arc::clone(&template.programs), state);
        PipelineState {
            source: self.source.clone(),
            root_flags: self.root_flags,
            storage: self.storage,
            ..PipelineState::graphics(derived, self.users, self.mesh, self.wave32, (parts != 0).then_some(parts))
        }
    }
}

fn hand_out(pso: PipelineState, iid: *const Iid, out: *mut This) -> HRESULT {
    let result = object::hand_out(PIPELINE, Box::new(pso), iid, &PIPELINE_IIDS, out);
    if result >= 0
        && let Some(&this) = unsafe { out.as_ref() }
    {
        plan::created(this);
    }
    result
}

pub(crate) fn inspect<'a>(this: This) -> Option<&'a PipelineState> {
    if this.is_null() {
        return None;
    }
    let vtable = unsafe { *this.cast::<*const ()>() };
    if vtable != PIPELINE_FUNCTIONS.0.as_ptr().cast()
        && vtable != STATE_OBJECT_FUNCTIONS.0.as_ptr().cast()
    {
        return None;
    }
    Some(unsafe { &*this.cast::<PipelineState>() })
}

extern "win64" fn pipeline_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        PIPELINE,
        iid,
        object::is(iid, &PIPELINE_IIDS).then_some(this),
        out,
    )
}

extern "win64" fn state_object_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        PIPELINE,
        iid,
        object::is(iid, &STATE_OBJECT_IIDS).then_some(this),
        out,
    )
}

extern "win64" fn pipeline_release(this: This) -> u32 {
    let left = object::release_boxed::<PipelineState>(this);
    if left == 0 {
        PIPELINE_RELEASES.fetch_add(1, Ordering::Relaxed);
    }
    left
}

pub(crate) static PIPELINE_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = pipeline_query as *const ();
    f[2] = pipeline_release as *const ();
    f[7] = crate::device::parent_device as *const ();
    Table(f)
};

pub(crate) static STATE_OBJECT_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = state_object_query as *const ();
    f[2] = pipeline_release as *const ();
    f[7] = crate::device::parent_device as *const ();
    Table(f)
};

#[derive(Clone, Debug)]
struct FixedState {
    blend: [u8; 328],
    sample_mask: u32,
    rasterizer: [u8; 44],
    depth: [u8; 52],
    depth_bounds: bool,
    bias_units: Option<f32>,
    stencil_back_masks: Option<[u8; 2]>,
    strip_cut: u32,
    topology_type: u32,
    rtv_count: u32,
    rtv_formats: [u32; 8],
    dsv_format: u32,
    samples: u32,
}

impl PartialEq for FixedState {
    fn eq(&self, other: &Self) -> bool {
        self.blend == other.blend
            && self.sample_mask == other.sample_mask
            && self.rasterizer == other.rasterizer
            && self.depth == other.depth
            && self.depth_bounds == other.depth_bounds
            && self.bias_units.map(f32::to_bits) == other.bias_units.map(f32::to_bits)
            && self.stencil_back_masks == other.stencil_back_masks
            && self.strip_cut == other.strip_cut
            && self.topology_type == other.topology_type
            && self.rtv_count == other.rtv_count
            && self.rtv_formats == other.rtv_formats
            && self.dsv_format == other.dsv_format
            && self.samples == other.samples
    }
}

impl Eq for FixedState {}

impl Hash for FixedState {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.blend.hash(state);
        self.sample_mask.hash(state);
        self.rasterizer.hash(state);
        self.depth.hash(state);
        self.depth_bounds.hash(state);
        self.bias_units.map(f32::to_bits).hash(state);
        self.stencil_back_masks.hash(state);
        self.strip_cut.hash(state);
        self.topology_type.hash(state);
        self.rtv_count.hash(state);
        self.rtv_formats.hash(state);
        self.dsv_format.hash(state);
        self.samples.hash(state);
    }
}

impl Default for FixedState {
    fn default() -> Self {
        let mut s = Self {
            blend: [0; 328],
            sample_mask: u32::MAX,
            rasterizer: [0; 44],
            depth: [0; 52],
            depth_bounds: false,
            bias_units: None,
            stencil_back_masks: None,
            strip_cut: 0,
            topology_type: 3,
            rtv_count: 0,
            rtv_formats: [0; 8],
            dsv_format: 0,
            samples: 1,
        };
        s.rasterizer[0..4].copy_from_slice(&3u32.to_le_bytes());
        s.rasterizer[4..8].copy_from_slice(&3u32.to_le_bytes());
        for k in 0..8 {
            s.blend[8 + 40 * k + 36] = 0xF;
        }
        s
    }
}

fn u32_at(b: &[u8], off: usize) -> u32 {
    b.get(off..off + 4)
        .map_or(0, |s| u32::from_le_bytes(s.try_into().unwrap()))
}

fn f32_at(b: &[u8], off: usize) -> f32 {
    f32::from_bits(u32_at(b, off))
}

fn d3d_blend_to_vk(f: u32) -> u32 {
    match f {
        1 => 0,
        2 => 1,
        3 => 2,
        4 => 3,
        5 => 6,
        6 => 7,
        7 => 8,
        8 => 9,
        9 => 4,
        10 => 5,
        11 => 14,
        14 => 10,
        15 => 11,
        16 => 15,
        17 => 16,
        18 => 17,
        19 => 18,
        20 => 12,
        21 => 13,
        _ => 1,
    }
}

fn d3d_blend_op_to_vk(op: u32) -> u32 {
    match op {
        2 => 1,
        3 => 2,
        4 => 3,
        5 => 4,
        _ => 0,
    }
}

fn d3d_compare_to_vk(c: u32) -> u32 {
    match c {
        1 => 0,
        2 => 1,
        3 => 2,
        4 => 3,
        5 => 4,
        6 => 5,
        7 => 6,
        8 => 7,
        _ => 1,
    }
}

fn d3d_stencil_op_to_vk(op: u32) -> u32 {
    match op {
        2 => 1,
        3 => 2,
        4 => 3,
        5 => 4,
        6 => 5,
        7 => 6,
        8 => 7,
        _ => 0,
    }
}

fn blend_enabled(enable: u32, format: u32) -> bool {
    enable != 0 && format != 0 && backend::vk_format_class(format) == 0
}

impl FixedState {
    /// Whether the console writes depth before this pixel shader, where our discard at a partial EXEC would make it late.
    fn writes_depth_early(&self, db_shader_control: u32) -> bool {
        DepthClass::of(db_shader_control) == DepthClass::Early && !self.alpha_to_coverage()
    }

    fn alpha_to_coverage(&self) -> bool {
        u32_at(&self.blend, 0) != 0
    }

    fn pixel_outputs(&self, opts: &mut StageInputs, targets: &Targets, written: u8) {
        opts.ps_output_kinds = output_kinds(targets, written);
        opts.ps_dual_source = self.dual_source(targets);
        let host = backend::shader_target();
        if host.nvk_ir && host.lane_ir {
            opts.ps_normalized = self.normalized_outputs(targets, written);
            if host.tunes(17) && !opts.ps_dual_source && !self.alpha_to_coverage() {
                opts.ps_unused_channels = self.unused_channels(targets, written);
            }
        }
    }

    fn unused_channels(&self, targets: &Targets, written: u8) -> u32 {
        use crate::vk::ffi::*;
        let independent = u32_at(&self.blend, 4) != 0;
        let mut unused = 0;
        for (k, &format) in targets.colors.iter().enumerate() {
            if written & (1 << k) == 0 {
                continue;
            }
            let at = 8 + 40 * if independent { k } else { 0 };
            let mask = u32::from(self.blend[at + 36] & 15);
            let read = if k >= usize::from(targets.count) || format == 0 || mask == 0 {
                0
            } else if blend_enabled(u32_at(&self.blend, at), format) {
                15
            } else {
                let channels = match format {
                    VK_FORMAT_R8_UNORM..=VK_FORMAT_R8_SINT | VK_FORMAT_R16_UNORM..=VK_FORMAT_R16_SFLOAT
                    | VK_FORMAT_R32_UINT..=VK_FORMAT_R32_SFLOAT => 1,
                    VK_FORMAT_R8G8_UNORM..=VK_FORMAT_R8G8_SINT | VK_FORMAT_R16G16_UNORM..=VK_FORMAT_R16G16_SFLOAT
                    | VK_FORMAT_R32G32_UINT..=VK_FORMAT_R32G32_SFLOAT => 3,
                    VK_FORMAT_R32G32B32_UINT..=VK_FORMAT_R32G32B32_SFLOAT | VK_FORMAT_B10G11R11_UFLOAT_PACK32
                    | VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 | VK_FORMAT_R5G6B5_UNORM_PACK16 => 7,
                    _ => 15,
                };
                mask & channels
            };
            unused |= (15 ^ read) << (4 * k);
        }
        unused
    }

    fn normalized_outputs(&self, targets: &Targets, written: u8) -> u8 {
        use crate::vk::ffi::*;
        if self.alpha_to_coverage() || self.dual_source(targets) {
            return 0;
        }
        let independent = u32_at(&self.blend, 4) != 0;
        let mut normalized = 0;
        for (k, &format) in targets.colors.iter().take(usize::from(targets.count)).enumerate() {
            let at = 8 + 40 * if independent { k } else { 0 };
            if u32_at(&self.blend, at + 4) != 0 {
                return 0;
            }
            if written & (1 << k) == 0 || u32_at(&self.blend, at) != 0 {
                continue;
            }
            if matches!(format,
                VK_FORMAT_R8_UNORM | VK_FORMAT_R8_SNORM | VK_FORMAT_R8G8_UNORM | VK_FORMAT_R8G8_SNORM
                | VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_R8G8B8A8_SNORM | VK_FORMAT_R8G8B8A8_SRGB
                | VK_FORMAT_B8G8R8A8_UNORM | VK_FORMAT_B8G8R8A8_SRGB | VK_FORMAT_A2B10G10R10_UNORM_PACK32
                | VK_FORMAT_R16_UNORM | VK_FORMAT_R16_SNORM | VK_FORMAT_R16G16_UNORM | VK_FORMAT_R16G16_SNORM
                | VK_FORMAT_R16G16B16A16_UNORM | VK_FORMAT_R16G16B16A16_SNORM | VK_FORMAT_R5G6B5_UNORM_PACK16
                | VK_FORMAT_A1R5G5B5_UNORM_PACK16 | VK_FORMAT_A4R4G4B4_UNORM_PACK16 | VK_FORMAT_A8_UNORM_KHR
            ) {
                normalized |= 1 << k;
            }
        }
        if written == u8::MAX && matches!(targets.count, 1 | 5 | 6) {
            const MATERIAL_COLORS: u8 = 0b10_1111;
            let bound = MATERIAL_COLORS & ((1 << targets.count) - 1);
            if normalized & bound == bound {
                return MATERIAL_COLORS;
            }
        }
        normalized
    }

    fn dual_source(&self, targets: &Targets) -> bool {
        let f = |i: usize| u32_at(&self.blend, 8 + 4 * i);
        targets.count != 0 && blend_enabled(f(0), targets.colors[0])
            && [2, 3, 5, 6].into_iter().any(|i| (16..=19).contains(&f(i)))
    }

    fn from_plain(desc: *const u8) -> Self {
        let mut s = Self::default();
        let r = |at: usize| unsafe { desc.add(at).cast::<u32>().read_unaligned() };
        unsafe {
            std::ptr::copy_nonoverlapping(desc.add(0x78), s.blend.as_mut_ptr(), 328);
            std::ptr::copy_nonoverlapping(desc.add(0x1c4), s.rasterizer.as_mut_ptr(), 44);
            std::ptr::copy_nonoverlapping(desc.add(0x1f0), s.depth.as_mut_ptr(), 52);
        }
        s.sample_mask = r(0x1c0);
        s.strip_cut = strip_cut_value(r(0x238));
        s.topology_type = r(0x23c);
        s.rtv_count = r(0x240).min(8);
        for (k, format) in s.rtv_formats.iter_mut().enumerate() {
            *format = r(0x244 + 4 * k);
        }
        s.dsv_format = r(0x264);
        s.samples = r(0x268).max(1);
        s.clear_pads();
        s
    }

    fn from_render_state(
        r: &native::RenderState,
        col_format: u32,
        shader_mask: u32,
        z_format: u32,
    ) -> Self {
        let mut s = Self::default();
        let d3d_factor = |f: u32| -> u32 {
            match f {
                0 => 1,
                1 => 2,
                2 => 3,
                3 => 4,
                4 => 5,
                5 => 6,
                6 => 7,
                7 => 8,
                8 => 9,
                9 => 10,
                10 => 11,
                13 => 14,
                14 => 15,
                15 => 16,
                16 => 17,
                17 => 18,
                18 => 19,
                19 => 20,
                20 => 21,
                _ => 2,
            }
        };
        let d3d_op = |c: u32| -> u32 {
            match c {
                1 => 2,
                2 => 4,
                3 => 5,
                4 => 3,
                _ => 1,
            }
        };
        let d3d_stencil_op = |o: u32| -> u32 {
            match o {
                1 => 2,
                3 => 3,
                5 => 4,
                6 => 5,
                7 => 6,
                8 => 7,
                9 => 8,
                _ => 1,
            }
        };

        s.blend[4..8].copy_from_slice(&1u32.to_le_bytes());
        for (t, &b) in r.blend.iter().enumerate() {
            let at = 8 + 40 * t;
            let write_mask = ((r.target_mask >> (4 * t)) & 0xf) as u8;
            let enable = (b >> 30) & 1;
            s.blend[at..at + 4].copy_from_slice(&enable.to_le_bytes());
            s.blend[at + 36] = write_mask;
            if enable != 0 {
                let (sc, comb, dc) = (b & 31, (b >> 5) & 7, (b >> 8) & 31);
                let (sa, ca, da) = if (b >> 29) & 1 != 0 {
                    ((b >> 16) & 31, (b >> 21) & 7, (b >> 24) & 31)
                } else {
                    (sc, comb, dc)
                };
                s.blend[at + 8..at + 12].copy_from_slice(&d3d_factor(sc).to_le_bytes());
                s.blend[at + 12..at + 16].copy_from_slice(&d3d_factor(dc).to_le_bytes());
                s.blend[at + 16..at + 20].copy_from_slice(&d3d_op(comb).to_le_bytes());
                s.blend[at + 20..at + 24].copy_from_slice(&d3d_factor(sa).to_le_bytes());
                s.blend[at + 24..at + 28].copy_from_slice(&d3d_factor(da).to_le_bytes());
                s.blend[at + 28..at + 32].copy_from_slice(&d3d_op(ca).to_le_bytes());
            }
        }

        let fill = if (r.mode_cntl >> 3) & 3 != 0 { 2u32 } else { 3u32 };
        let cull = match r.mode_cntl & 3 {
            0 => 1u32,
            1 => 2u32,
            2 => 3u32,
            _ => 1u32,
        };
        let front_ccw = u32::from((r.mode_cntl >> 2) & 1 == 0);
        let depth_bias = f32::from_bits(r.poly_offset[2]).round() as i32 as u32;
        // `PA_SU_POLY_OFFSET_FRONT_SCALE` holds the slope times 16 (the console's driver writes it so:
        // a desc slope of 1.8125 is the register's 29.0), and RADV multiplies the Vulkan slope by 16
        // again when it writes the register (`radv_emit_depth_bias_state`). The clamp and the
        // constant go to their registers unscaled on both sides.
        let slope = f32::from_bits(r.poly_offset[1]) / 16.0;
        let depth_clip = u32::from((r.clip_cntl >> 26) & 1 == 0);
        s.rasterizer[0..4].copy_from_slice(&fill.to_le_bytes());
        s.rasterizer[4..8].copy_from_slice(&cull.to_le_bytes());
        s.rasterizer[8..12].copy_from_slice(&front_ccw.to_le_bytes());
        s.rasterizer[12..16].copy_from_slice(&depth_bias.to_le_bytes());
        s.rasterizer[16..20].copy_from_slice(&r.poly_offset[0].to_le_bytes());
        s.rasterizer[20..24].copy_from_slice(&slope.to_le_bytes());
        s.rasterizer[24..28].copy_from_slice(&depth_clip.to_le_bytes());
        s.rasterizer[40..44].copy_from_slice(&u32::from(r.overestimates()).to_le_bytes());

        let dc = r.depth_control;
        let sc = r.stencil_control;
        s.depth_bounds = (dc >> 3) & 1 != 0;
        let depth_en = (dc >> 1) & 1;
        let depth_write = (dc >> 2) & 1;
        let depth_func = ((dc >> 4) & 7) + 1;
        let stencil_en = dc & 1;
        s.depth[0..4].copy_from_slice(&depth_en.to_le_bytes());
        s.depth[4..8].copy_from_slice(&depth_write.to_le_bytes());
        s.depth[8..12].copy_from_slice(&depth_func.to_le_bytes());
        s.depth[12..16].copy_from_slice(&stencil_en.to_le_bytes());
        s.depth[16] = ((r.stencil_ref_mask >> 8) & 0xff) as u8;
        s.depth[17] = ((r.stencil_ref_mask >> 16) & 0xff) as u8;

        let mut write_face = |dst_off: usize, sc_shift: u32, func: u32| {
            s.depth[dst_off..dst_off + 4]
                .copy_from_slice(&d3d_stencil_op((sc >> sc_shift) & 0xf).to_le_bytes());
            s.depth[dst_off + 4..dst_off + 8]
                .copy_from_slice(&d3d_stencil_op((sc >> (sc_shift + 8)) & 0xf).to_le_bytes());
            s.depth[dst_off + 8..dst_off + 12]
                .copy_from_slice(&d3d_stencil_op((sc >> (sc_shift + 4)) & 0xf).to_le_bytes());
            s.depth[dst_off + 12..dst_off + 16].copy_from_slice(&(func + 1).to_le_bytes());
        };
        write_face(20, 0, (dc >> 8) & 7);
        if (dc >> 7) & 1 != 0 {
            write_face(36, 12, (dc >> 20) & 7);
        } else {
            let front = s.depth[20..36].to_vec();
            s.depth[36..52].copy_from_slice(&front);
        }

        let _ = (col_format, shader_mask, z_format);
        s
    }

    fn replaces_stencil_on_depth_pass(&self) -> bool {
        const KEEP: u32 = 1;
        const REPLACE: u32 = 3;
        const ALWAYS: u32 = 8;
        self.depth[20..36] == self.depth[36..52]
            && self.stencil_back_masks.is_none_or(|masks| masks[1] == self.depth[17])
            && u32_at(&self.depth, 20) == KEEP
            && u32_at(&self.depth, 24) == KEEP
            && u32_at(&self.depth, 28) == REPLACE
            && u32_at(&self.depth, 32) == ALWAYS
    }

    fn read_only_equal(&self) -> bool {
        !self.depth_bounds
            && u32_at(&self.depth, 0) != 0
            && u32_at(&self.depth, 4) == 0
            && u32_at(&self.depth, 8) == 3
            && u32_at(&self.depth, 12) == 0
    }

    fn depth_bias(&self) -> (f32, f32, f32) {
        (
            self.bias_units.unwrap_or(u32_at(&self.rasterizer, 12) as i32 as f32),
            f32_at(&self.rasterizer, 16),
            f32_at(&self.rasterizer, 20),
        )
    }

    unsafe fn read_stream_subobject(&mut self, kind: u32, at: *const u8) {
        let data = unsafe { at.add(4) };
        match kind {
            8 => {
                unsafe { std::ptr::copy_nonoverlapping(data, self.blend.as_mut_ptr(), 328) };
                clear_blend_pads(&mut self.blend);
            }
            9 => self.sample_mask = unsafe { data.cast::<u32>().read_unaligned() },
            10 => {
                unsafe { std::ptr::copy_nonoverlapping(data, self.rasterizer.as_mut_ptr(), 44) };
                self.bias_units = None;
            }
            11 => {
                unsafe { std::ptr::copy_nonoverlapping(data, self.depth.as_mut_ptr(), 52) };
                clear_depth_pads(&mut self.depth);
                self.stencil_back_masks = None;
                self.depth_bounds = false;
            }
            21 => {
                unsafe { std::ptr::copy_nonoverlapping(data, self.depth.as_mut_ptr(), 52) };
                clear_depth_pads(&mut self.depth);
                self.stencil_back_masks = None;
                self.depth_bounds = unsafe { data.add(52).cast::<u32>().read_unaligned() } != 0;
            }
            100 => {
                let d = unsafe { std::slice::from_raw_parts(data, 60) };
                self.depth[0..16].copy_from_slice(&d[0..16]);
                self.depth[16] = d[32];
                self.depth[17] = d[33];
                self.depth[20..36].copy_from_slice(&d[16..32]);
                self.depth[36..52].copy_from_slice(&d[36..52]);
                clear_depth_pads(&mut self.depth);
                self.stencil_back_masks = Some([d[52], d[53]]);
                self.depth_bounds = u32_at(d, 56) != 0;
            }
            101 | 102 => {
                let r = unsafe { std::slice::from_raw_parts(data, if kind == 101 { 44 } else { 40 }) };
                self.rasterizer = [0; 44];
                self.rasterizer[0..12].copy_from_slice(&r[0..12]);
                self.rasterizer[16..28].copy_from_slice(&r[16..28]);
                if kind == 101 {
                    self.rasterizer[28..44].copy_from_slice(&r[28..44]);
                } else {
                    self.rasterizer[36..44].copy_from_slice(&r[32..40]);
                }
                self.bias_units = Some(f32_at(r, 12));
            }
            13 => self.strip_cut = strip_cut_value(unsafe { data.cast::<u32>().read_unaligned() }),
            // Packed as in the native header: the type in the low nibble, a strip cut above it (seen: 0x13).
            14 => {
                let packed = unsafe { data.cast::<u32>().read_unaligned() };
                self.topology_type = packed & 0xf;
                if packed >> 4 != 0 {
                    self.strip_cut = strip_cut_value(packed >> 4);
                }
            }
            15 => {
                let count = unsafe { data.add(32).cast::<u32>().read_unaligned() };
                self.rtv_count = count.min(8);
                for (k, format) in self.rtv_formats.iter_mut().enumerate() {
                    *format = unsafe { data.add(4 * k).cast::<u32>().read_unaligned() };
                }
            }
            16 => self.dsv_format = unsafe { data.cast::<u32>().read_unaligned() },
            17 => self.samples = unsafe { data.cast::<u32>().read_unaligned() }.max(1),
            25..=29 => {
                static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SEEN.fetch_or(1 << kind, std::sync::atomic::Ordering::Relaxed) & (1 << kind) == 0 {
                    tracing::warn!(kind, "an Xbox pipeline subobject is not applied");
                }
            }
            _ => {}
        }
    }

    fn draw(&self, targets: &Targets, written: u8) -> DrawState {
        let alpha_to_coverage = self.alpha_to_coverage();
        let independent = u32_at(&self.blend, 4) != 0;
        let mut logic_op_enable = false;
        let mut logic_op = 3u32;
        let count = usize::from(targets.count);
        let mut blend = Blend { count, ..Blend::default() };
        for (k, &format) in targets.colors[..count].iter().enumerate() {
            let at = 8 + 40 * if independent { k } else { 0 };
            let f = |i: usize| u32_at(&self.blend, at + 4 * i);
            if f(1) != 0 {
                logic_op_enable = true;
                logic_op = f(8);
            }
            blend.masks[k] = if format == 0 || written & (1 << k) == 0 {
                0
            } else {
                u32::from(self.blend[at + 36] & 0xF)
            };
            blend.enabled[k] = u32::from(blend_enabled(f(0), format));
            blend.equations[k] = [
                d3d_blend_to_vk(f(2)),
                d3d_blend_to_vk(f(3)),
                d3d_blend_op_to_vk(f(4)),
                d3d_blend_to_vk(f(5)),
                d3d_blend_to_vk(f(6)),
                d3d_blend_op_to_vk(f(7)),
            ];
        }

        let fill = u32_at(&self.rasterizer, 0);
        let depth_bias_units = self.bias_units.unwrap_or(u32_at(&self.rasterizer, 12) as i32 as f32);
        let slope_scaled = f32_at(&self.rasterizer, 20);
        let depth_clip = u32_at(&self.rasterizer, 24) != 0;
        let conservative = u32_at(&self.rasterizer, 40) != 0;

        let depth_test = u32_at(&self.depth, 0) != 0;
        let depth_write = u32_at(&self.depth, 4) != 0;
        let depth_func = u32_at(&self.depth, 8);
        let stencil_test = u32_at(&self.depth, 12) != 0;
        let front_masks = [self.depth[16], self.depth[17]];
        let back_masks = self.stencil_back_masks.unwrap_or(front_masks);
        let face = |at, [read, write]: [u8; 2]| Face {
            ops: [
                d3d_stencil_op_to_vk(u32_at(&self.depth, at)),
                d3d_stencil_op_to_vk(u32_at(&self.depth, at + 8)),
                d3d_stencil_op_to_vk(u32_at(&self.depth, at + 4)),
                d3d_compare_to_vk(u32_at(&self.depth, at + 12)),
            ],
            read: u32::from(read),
            write: u32::from(write),
        };

        DrawState {
            polygon_mode: u32::from(fill == 2),
            depth_clamp: u32::from(!depth_clip),
            conservative: u32::from(conservative),
            depth_bias: u32::from(depth_bias_units != 0.0 || slope_scaled != 0.0),
            depth_test: u32::from(depth_test && targets.depth != 0),
            depth_write: u32::from(depth_write && targets.depth != 0),
            depth_compare_op: d3d_compare_to_vk(depth_func),
            stencil_test: u32::from(stencil_test && targets.stencil != 0),
            stencil: [face(20, front_masks), face(36, back_masks)],
            alpha_to_coverage: u32::from(alpha_to_coverage),
            logic_op_enable: u32::from(logic_op_enable),
            logic_op,
            blend,
            samples: targets.samples.max(1),
            sample_mask: self.sample_mask,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Bytecode {
    ptr: *const u8,
    len: usize,
}

fn bytecode_slice<'a>(bc: Bytecode) -> Option<&'a [u8]> {
    (!bc.ptr.is_null() && bc.len > 0)
        .then(|| unsafe { std::slice::from_raw_parts(bc.ptr, bc.len) })
}

fn read_slice<'a>(at: usize, n: usize) -> Option<&'a [u8]> {
    (at != 0 && n > 0 && n <= 16 << 20)
        .then(|| unsafe { std::slice::from_raw_parts(at as *const u8, n) })
}

fn container_programs(bytes: &[u8]) -> Result<Vec<NativeProgram>, String> {
    let c = Container::parse(bytes).map_err(|e| e.to_string())?;
    if let Some(part) = pengvin_shader::selected_native_part(&c) {
        let programs = if part.fourcc == FourCC(*b"FSPX") {
            native::fspx_program(part.data).map(|p| vec![p]).map_err(|e| e.to_string())
        } else {
            pengvin_shader::native_programs(part.data).map_err(|e| e.to_string())
        };
        return programs;
    }
    let mut tags = c
        .parts
        .iter()
        .map(|p| p.fourcc.to_string())
        .collect::<Vec<_>>();
    tags.sort();
    let key = tags.join(" ");
    let mut refused = REFUSED_CONTAINERS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let count = refused.entry(key.clone()).or_default();
    *count += 1;
    if *count == 1 {
        tracing::info!(tags = %key, "DXBC container refused: no DXIL/FSPX native shader part");
    }
    Err("DXBC container has no DXIL/FSPX native shader part".into())
}

static REFUSED_CONTAINERS: OnceLock<Mutex<HashMap<String, u64>>> = OnceLock::new();

fn pick(programs: &[NativeProgram], wanted: &[HwStage]) -> Option<NativeProgram> {
    wanted
        .iter()
        .find_map(|&w| programs.iter().find(|p| p.stage == w).cloned())
}

fn hw_stage_to_vk(stage: HwStage) -> u32 {
    match stage {
        HwStage::Vs | HwStage::Ls | HwStage::Es => VK_SHADER_STAGE_VERTEX_BIT,
        HwStage::Hs => VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
        HwStage::Gs => VK_SHADER_STAGE_GEOMETRY_BIT,
        HwStage::Ps => VK_SHADER_STAGE_FRAGMENT_BIT,
        HwStage::Ms => VK_SHADER_STAGE_MESH_BIT_EXT,
        HwStage::As => VK_SHADER_STAGE_TASK_BIT_EXT,
        HwStage::Cs => VK_SHADER_STAGE_COMPUTE_BIT,
    }
}

fn compute_options<C>(cs: &NativeProgram<C>, counted: bool) -> StageInputs {
    StageInputs {
        dispatch_threads: counted,
        table_views: views_read(|| cs.used.clone()),
        ..StageInputs::for_pipeline(cs)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Refusal {
    pub(crate) programs: String,
    pub(crate) why: Why,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Why {
    Translation(String),
    Driver(String),
    Unbuilt(&'static str),
    NotStored(&'static str),
}

const UNNUMBERED: &str = "one of its samplers gets its number when the title next starts";

impl Why {
    pub(crate) fn passes(&self) -> bool {
        matches!(self, Self::Unbuilt(UNNUMBERED))
    }
}

impl Refusal {
    pub(crate) fn settled(mut self) -> Self {
        if matches!(&self.why, Why::Translation(why) if why.ends_with(UNNUMBERED)) {
            self.why = Why::Unbuilt(UNNUMBERED);
        }
        self
    }

    fn new(programs: String, why: Why) -> Option<Self> {
        Some(Self { programs, why })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Built {
    Cached,
    Compiled,
    Failed,
}

#[derive(Default)]
struct CreationCost {
    count: AtomicU64,
    elapsed: AtomicU64,
}

#[derive(Default)]
struct CreationTimes {
    exact: CreationCost,
    delta: CreationCost,
    spirv: CreationCost,
    registry: CreationCost,
    compiled: CreationCost,
    longest_ms: AtomicU64,
}

static CREATION: std::sync::LazyLock<CreationTimes> = std::sync::LazyLock::new(CreationTimes::default);

impl CreationTimes {
    fn note(&self, made: Made, took: std::time::Duration) {
        let cost = match made {
            Made::Binary => &self.exact,
            Made::DeltaBinary => &self.delta,
            Made::Shared => &self.spirv,
            Made::Registry => &self.registry,
            Made::Compiled => &self.compiled,
        };
        let elapsed = if made == Made::Compiled {
            let ms = took.as_millis() as u64;
            self.longest_ms.fetch_max(ms, Ordering::Relaxed);
            ms
        } else {
            took.as_micros() as u64
        };
        cost.count.fetch_add(1, Ordering::Relaxed);
        cost.elapsed.fetch_add(elapsed, Ordering::Relaxed);
    }

    fn line(&self) -> String {
        let read = |c: &CreationCost| (c.count.load(Ordering::Relaxed), c.elapsed.load(Ordering::Relaxed));
        let (exact, exact_us) = read(&self.exact);
        let (delta, delta_us) = read(&self.delta);
        let (spirv, spirv_us) = read(&self.spirv);
        let (shared, shared_us) = read(&self.registry);
        let (misses, ms) = read(&self.compiled);
        let longest = self.longest_ms.load(Ordering::Relaxed);
        format!(
            "from_binary={} from_binary_us={} exact_binary={exact} exact_binary_us={exact_us} delta_binary={delta} delta_binary_us={delta_us} spirv_shared={spirv} spirv_shared_us={spirv_us} shared={shared} shared_us={shared_us} misses={misses} missed_ms={ms} longest_miss_ms={longest}",
            exact.wrapping_add(delta), exact_us.wrapping_add(delta_us)
        )
    }
}

pub(crate) fn object_stats() -> String {
    format!("objects={} {}", objects::Registry::global().len(), CREATION.line())
}

fn probe_stages(stages: &[MadeStage]) {
    use pengvin_probe::facts::Cache;
    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<u64>>> = std::sync::Mutex::new(None);
    if !pengvin_probe::wired() {
        return;
    }
    for stage in stages {
        let cache = match stage.made {
            Made::Registry | Made::Shared => Cache::Memory,
            Made::Binary | Made::DeltaBinary => Cache::Disk,
            Made::Compiled => Cache::Miss,
        };
        let shader = u64::from(stage.program);
        let took = stage.took.as_nanos() as u64;
        pengvin_probe::emit!(Compile { shader, cache, took });
        let fresh = SEEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(stage.object.shader());
        if fresh {
            for driver in super::twins::plain(stage.object.shader()).into_iter().chain([stage.object.shader()]) {
                pengvin_probe::emit!(Variant { shader, driver, bytes: 0 });
            }
        }
    }
}

pub(crate) fn probe_programs(pso: &PipelineState, metas: &[(HwStage, &[u8])]) {
    use pengvin_probe::facts::Stage;
    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<u32>>> = std::sync::Mutex::new(None);
    if !pengvin_probe::wired() {
        return;
    }
    let note = |id: u32, stage: HwStage, bytes: usize| {
        if id == 0 || !SEEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(id) {
            return;
        }
        let meta = metas.iter().find(|(known, _)| *known == stage).map(|(_, meta)| *meta);
        let hash = meta.and_then(super::shipped::source_hash).map_or(0, |hash| u64::from_le_bytes(hash[..8].try_into().unwrap_or_default()));
        let stage = match stage {
            HwStage::Vs | HwStage::Es | HwStage::Ls => Stage::Vertex,
            HwStage::Hs => Stage::Hull,
            HwStage::Gs => Stage::Geometry,
            HwStage::Ps => Stage::Pixel,
            HwStage::Ms => Stage::Mesh,
            HwStage::As => Stage::Amplification,
            HwStage::Cs => Stage::Compute,
        };
        pengvin_probe::emit!(Shader { id: u64::from(id), hash, stage, bytes: bytes as u64 });
    };
    match &pso.kind {
        PipelineKind::Compute(c) => note(c.program.code.program_id(), HwStage::Cs, c.program.code.raw_len()),
        PipelineKind::Graphics(g) => {
            for (stage, code, _) in g.programs.iter() {
                note(code.program_id(), *stage, code.raw_len());
            }
        }
        PipelineKind::StateObject => {}
    }
}

fn used_in_title(stages: &[MadeStage], programs: &str, kind: &str, variant: impl FnOnce() -> [u8; 32]) {
    probe_stages(stages);
    let key = variant();
    keep_after_title(stages, key);
    let mut variant = Some(|| key);
    let mut journal: Option<(String, &'static str)> = None;
    let ahead = super::compiler::working_ahead();
    for stage in stages {
        CREATION.note(stage.made, stage.took);
        if stage.made == Made::Registry {
            continue;
        }
        let from_binary = matches!(stage.made, Made::Binary | Made::DeltaBinary);
        crate::d3d12x::compiler::built(ahead, from_binary || stage.made == Made::Shared);
        if from_binary || ahead {
            continue;
        }
        let made_here = if stage.made == Made::Shared {
            "given the driver object of a stage with the same SPIR-V"
        } else {
            "compiled on demand"
        };
        let (variant, before) = journal.get_or_insert_with(|| {
            let key = variant.take().map_or([0; 32], |key| key());
            let before = if super::first_use::used_before(&key) { "used in an earlier run" } else { "first used in this run" };
            (crate::d3d12x::precompile::hex(&key), before)
        });
        tracing::info!(
            seconds = stage.took.as_secs_f64(),
            "a stage the title uses was not ready: programs {programs} ({kind}, variant {variant}, {before}), stage {:#x} of program {:08x}, object {}; translated where it was not and {made_here}, at the draw or dispatch that asked for it",
            stage.object.stage(),
            stage.program,
            crate::d3d12x::precompile::hex(stage.object.key()),
        );
    }
}

/// A stage the title's thread had to make (`Compiled`, or `DeltaBinary` or `Shared` under a new key) is
/// written to the object store on a compiler worker, so the next start finds it as `Binary`.
/// The precompile cannot rebuild these: they come from programs it has no source for (#1576).
fn keep_after_title(stages: &[MadeStage], variant: [u8; 32]) {
    let Some((phase, position)) = super::objects::warm::observe(variant) else {
        return;
    };
    let objects: Vec<_> = stages.iter().map(|s| *s.object.key()).collect();
    let mut waits: Vec<_> = stages
        .iter()
        .map(|s| (*s.object.key(), s.took.as_micros() as u64))
        .collect();
    waits.push((variant, waits.iter().map(|(_, us)| us).sum()));
    let keep: Vec<MadeStage> = stages
        .iter()
        .filter(|stage| stage.object.unstored() && kept_after_title(stage.made))
        .cloned()
        .collect();
    super::objects::warm::keep_binary(move || {
        let Some(vk) = backend::get().filter(|vk| vk.keeps_objects()) else {
            return;
        };
        if let Err(why) = store_objects(vk, &keep) {
            tracing::warn!(%why, "a stage the title's thread made was not stored: the next start makes it again");
        } else if let Some(catalog) = &vk.object_store.catalog {
            catalog.job(&variant, &objects, 0, super::object_store::catalog::Outcome::Ready);
            catalog.learn(phase, position, &waits);
        }
    });
}

fn kept_after_title(made: Made) -> bool {
    matches!(made, Made::Compiled | Made::DeltaBinary | Made::Shared)
}

pub(crate) enum ComputeStep<'a> {
    Translating,
    Translated(&'a [u32]),
    Untranslated(&'a str),
    Created(Result<(), &'a str>),
}

#[derive(Clone)]
struct MadeStage {
    object: Arc<StageObject>,
    made: Made,
    took: std::time::Duration,
    program: u32,
}

pub(crate) fn compute_stage_input(vk: &backend::VkBackend, cs: &NativeProgram, counted: bool) -> StageInput {
    Recipe::compute(cs, counted).input(vk)
}

struct OfProgram<'a> {
    vk: &'a backend::VkBackend,
    program: u32,
}

impl objects::Maker for OfProgram<'_> {
    fn device(&self) -> Option<&backend::VkBackend> {
        Some(self.vk)
    }
    fn create(&self, desc: &ShaderObjectDesc) -> Result<crate::vk::ffi::VkShaderEXT, String> {
        self.vk.create_shader_object(&ShaderObjectDesc { program: Some(self.program), ..*desc }).map_err(Into::into)
    }
}

struct ComputeMaker<'a> {
    vk: &'a backend::VkBackend,
    program: u32,
    refused_code: Cell<bool>,
}

impl objects::Maker for ComputeMaker<'_> {
    fn device(&self) -> Option<&backend::VkBackend> {
        Some(self.vk)
    }
    fn create(&self, desc: &ShaderObjectDesc) -> Result<crate::vk::ffi::VkShaderEXT, String> {
        self.vk.create_shader_object(&ShaderObjectDesc { program: Some(self.program), ..*desc }).map_err(|error| {
            const VK_ERROR_UNKNOWN: i32 = -13;
            const VK_ERROR_INVALID_SHADER_NV: i32 = -1_000_012_000;
            if matches!(desc.code, ShaderCode::Spirv(_))
                && matches!(error, backend::ShaderError::Driver(VK_ERROR_UNKNOWN | VK_ERROR_INVALID_SHADER_NV))
            {
                self.refused_code.set(true);
            }
            error.into()
        })
    }
}

impl<'a> Recipe<'a> {
    fn compute<C>(cs: &'a NativeProgram<C>, counted: bool) -> Self
    where
        &'a C: Into<Cow<'a, [u8]>>,
    {
        Self::resolve(cs.patched(), cs.stage, compute_options(cs, counted))
    }

    fn key(&self) -> [u8; 32] {
        compute_key_from_hash(&self.translation(), self.options.dispatch_threads)
    }

    fn bind(&self, stage: Arc<objects::StageObject>, programs: [u32; 4]) -> Option<Bound> {
        let bound = Bound::compute(stage)
            .inspect_err(|why| tracing::error!(%why, "a compute stage's object cannot be bound: its dispatches are skipped"))
            .ok()?;
        let mut bound = self.rooted(bound);
        bound.native_compute = matches!(self.program, Program::Native(_));
        Some(bound.of_programs(programs))
    }

    fn rooted(&self, bound: Bound) -> Bound {
        let roots = bound.only().map(|object| self.roots(object, &self.translation()));
        match roots {
            Some(roots) if !roots.is_empty() => bound.with_roots(roots.to_vec()),
            _ => bound,
        }
    }

    fn material(&self, vk: &backend::VkBackend) -> bool {
        vk.ctx.extensions.generated_compute
            && self.options.target.nvidia_sm == 0
            && !self.options.target.root_buffers
            && !self.options.dispatch_threads
            && self.options.workgroup_size == [32, 1, 1]
            && !self.options.wave64
            && self.resolves()
    }

    fn resolves(&self) -> bool {
        self.resolves.unwrap_or_else(|| pengvin_shader::spirv::resolves_hits(&self.code))
    }

    fn input(&self, vk: &backend::VkBackend) -> StageInput {
        let translation = self.translation();
        let fixed = vk.shader_object_subgroups(VK_SHADER_STAGE_COMPUTE_BIT, self.options.wave64);
        let subgroups = if !self.options.dispatch_threads
            && self.options.variants.is_none()
            && self.full_groups
            && self.code.len() <= 2048
            && let Some(variable) = vk.variable_compute()
        {
            static FLEXIBLE: OnceLock<Mutex<HashMap<[u8; 32], bool>>> = OnceLock::new();
            let cache = FLEXIBLE.get_or_init(Default::default);
            let known = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&translation).copied();
            let flexible = known.unwrap_or_else(|| {
                let allowed = self.unpatched(&translation)
                    .is_ok_and(|shader| pengvin_shader::spirv::independent_lanes(&shader.words));
                cache.lock().unwrap_or_else(|e| e.into_inner()).insert(translation, allowed);
                allowed
            });
            if flexible { variable } else { fixed }
        } else {
            fixed
        };
        let mut link = objects::Link::default();
        if self.material(vk) {
            link.flags |= crate::vk::generated::INDIRECT_BINDABLE;
        }
        StageInput { translation, stage: VK_SHADER_STAGE_COMPUTE_BIT, link, subgroups }
    }

    fn name(&self) -> String {
        format!("Cs-{:08x}", self.id)
    }

    fn translations(&self, visit: &mut EachTranslation<'_>) {
        visit("cs", self.translation(), &|| timed_translation(self));
    }

    fn objects(&self, vk: &backend::VkBackend, visit: &mut EachObject<'_>) {
        let input = self.input(vk);
        visit(input.key(), &|| sized(&input, &Arc::new(self.unpatched(&input.translation))));
    }

    fn make(&mut self, vk: &backend::VkBackend, seen: &mut dyn FnMut(ComputeStep<'_>)) -> Result<MadeStage, Refusal> {
        let maker = ComputeMaker { vk, program: self.id, refused_code: Cell::new(false) };
        let result = try_compute(&maker, self, seen);
        if maker.refused_code.get() && let Program::Native(module) = self.program {
            tracing::warn!(?module, "driver refused native compute code, translating the title's program instead");
            self.options.target.fast_shaders = false;
            self.options.target.automatic_shaders = false;
            self.options.target.recode = false;
            self.use_title();
            return try_compute(&maker, self, seen);
        }
        if maker.refused_code.get() && self.options.target.recodes() {
            tracing::warn!(program = format_args!("{:08x}", self.id), "driver refused a recoded program, translating it instead");
            self.options.target.recode = false;
            return try_compute(&maker, self, seen);
        }
        result
    }

    fn build(mut self, seen: &mut dyn FnMut(ComputeStep<'_>)) -> (Built, Option<Refusal>) {
        let Some(vk) = backend::get() else {
            return (Built::Failed, Refusal::new(self.name(), Why::Unbuilt("no device")));
        };
        match self.make(vk, seen) {
            Ok(stage) => stored(vk, || self.name(), std::slice::from_ref(&stage)),
            Err(refusal) => (Built::Failed, Some(refusal)),
        }
    }
}

fn try_compute(
    maker: &ComputeMaker<'_>,
    recipe: &Recipe<'_>,
    seen: &mut dyn FnMut(ComputeStep<'_>),
) -> Result<MadeStage, Refusal> {
    let vk = maker.vk;
    let program = recipe.id;
    let name = || recipe.name();
    let input = recipe.input(vk);
    let _naming = backend::naming(|| format!("key={} programs=Cs:{program:08x}", crate::d3d12x::precompile::hex(&input.translation)));
    let seen = RefCell::new(seen);
    let translated: RefCell<Option<CachedSpirv>> = RefCell::new(None);
    let _making = pengvin_probe::span!("pipeline: a compute program is made");
    let started = std::time::Instant::now();
    let made = objects::stage(
        maker,
        &input,
        &|key| vk.stored_object(key),
        &|sk| vk.stored_object_by_spirv(sk),
        &|| {
        (seen.borrow_mut())(ComputeStep::Translating);
        let spirv = cached(recipe, input.translation);
        match &spirv.words {
            Ok(words) => (seen.borrow_mut())(ComputeStep::Translated(words)),
            Err(why) => (seen.borrow_mut())(ComputeStep::Untranslated(why)),
        }
        *translated.borrow_mut() = Some(spirv.clone());
        spirv
    });
    let took = started.elapsed();
    let translated = translated.into_inner();
    match made {
        Ok((object, made)) => {
            if made == Made::DeltaBinary {
                vk.record_delta_hit();
            }
            if made == Made::Compiled {
                (seen.borrow_mut())(ComputeStep::Created(Ok(())));
            }
            Ok(MadeStage { object, made, took, program })
        }
        Err(why) => match translated.as_deref().map(|s| &s.words) {
            Some(Ok(_)) => {
                (seen.borrow_mut())(ComputeStep::Created(Err(&why)));
                tracing::warn!(programs = name(), %why, "compute stage object creation failed");
                Err(Refusal { programs: name(), why: Why::Driver(why) })
            }
            _ => {
                tracing::warn!(programs = name(), %why, "compute shader SPIR-V translation failed");
                Err(Refusal { programs: name(), why: Why::Translation(why) })
            }
        },
    }
}

/// The merged object a precompile made for this program, when one was recorded and its binary
/// is still taken: never translated here, the program's own object stands in otherwise.
fn use_merged(
    vk: &backend::VkBackend,
    input: &StageInput,
    program: u32,
    counted: bool,
) -> Option<Bound> {
    let (merged, variant) = vk.stored_merged(&input.key())?;
    let started = std::time::Instant::now();
    let stage = StageInput { translation: merged, ..*input };
    let stored = objects::stage(vk, &stage, &|key| vk.stored_object(key), &|_| None, &|| {
        objects::Spirv::plain(Err("a stored compute program is not translated at its first use".to_string()))
    });
    let bound = stored.and_then(|(object, made)| {
        let bound = Bound::merged(Arc::clone(&object), variant)?;
        let stage = MadeStage { object, made, took: started.elapsed(), program };
        used_in_title(&[stage], &format!("{program:08x}"), "merged compute", || compute_key_from_hash(&input.translation, counted));
        Ok(bound)
    });
    match bound {
        Ok(bound) => {
            tracing::info!(program = format_args!("{program:08x}"), variant, "a compute program bound as a variant of its merged object");
            Some(bound)
        }
        Err(why) => {
            tracing::warn!(program = format_args!("{program:08x}"), %why, "a merged program's object did not bind");
            None
        }
    }
}

fn trace_binding(cs: &CompactCompute) -> Option<Arc<Binding>> {
    let vk = backend::get()?;
    let id = cs.code.program_id();
    let mut code = cs.patched();
    crate::external::rr::trace_only(code.to_mut())?;
    let mut recipe = Recipe::resolve(code, cs.stage, compute_options(cs, false));
    let stage = recipe.make(vk, &mut |_| {}).ok()?;
    if let Err(why) = store_objects(vk, std::slice::from_ref(&stage)) {
        tracing::warn!(%why, "the unfiltered distant shadow trace could not be saved");
    }
    Some(Binding::new_compute(recipe.rooted(Bound::compute(stage.object).ok()?).of_programs([id, 0, 0, 0])))
}

fn cached_stage(vk: &backend::VkBackend, input: &StageInput) -> bool {
    let key = input.key();
    objects::Registry::global().has_stage(&key) || vk.object_is_stored(&key)
}

fn use_compute(cs: &CompactCompute, counted: bool) -> Option<Bound> {
    let vk = backend::get()?;
    let mut recipe = Recipe::compute(cs, counted);
    let programs = [cs.code.program_id(), 0, 0, 0];
    if recipe.options.target.nvidia_shapes || recipe.material(vk) {
        let input = recipe.input(vk);
        if recipe.options.target.nvidia_shapes
            && let Some(bound) = use_merged(vk, &input, programs[0], counted)
        {
            return Some(recipe.rooted(bound).of_programs(programs));
        }
        if let Some(direct) = input.direct()
            && !cached_stage(vk, &input)
            && objects::warm::listing()
            && let Some((object, _)) = objects::stored_stage(vk, &direct, || vk.stored_object(&direct.key()))
        {
            objects::warm::asked(&direct, &object);
            if let Some(mut bound) = recipe.bind(object, programs) {
                bound.pending_batch = true;
                return Some(bound);
            }
        }
    }
    let stage = recipe.make(vk, &mut |_| {}).ok()?;
    used_in_title(
        std::slice::from_ref(&stage),
        &format!("{:08x}", cs.code.program_id()),
        if counted { "compute, counted dispatch" } else { "compute" },
        || recipe.key(),
    );
    recipe.bind(stage.object, programs)
}

/// `in_store` is false for a key whose stored entry made no object and was not rewritten since
/// (unreadable or refused by the driver): that entry is replaced.
fn needs_storing(made: Made, in_store: bool) -> bool {
    match made {
        Made::Binary => false,
        Made::Compiled => true,
        Made::Registry | Made::Shared | Made::DeltaBinary => !in_store,
    }
}

fn store_objects(vk: &backend::VkBackend, stages: &[MadeStage]) -> Result<(), String> {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !vk.keeps_objects() {
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!("the shader object store keeps nothing in this run: precompiled stage objects are not saved");
        }
        return Ok(());
    }
    for stage in stages {
        let key = stage.object.key();
        super::object_store::catalog::observe(*key);
        if stage.made == Made::Compiled && !stage.object.unstored() {
            continue;
        }
        let in_store = !stage.object.unstored() && vk.object_is_stored(key);
        if !needs_storing(stage.made, in_store) {
            continue;
        }
        let binary = vk.shader_object_binary(stage.object.shader())?;
        vk.store_object_with_spirv(
            key,
            stage.object.spirv_key(),
            stage.made == Made::Compiled,
            &binary,
        )
        .map_err(|e| format!("the binary of stage object {} was not stored: {e}", crate::d3d12x::precompile::hex(key)))?;
        stage.object.mark_stored();
    }
    Ok(())
}

fn stored(vk: &backend::VkBackend, name: impl FnOnce() -> String, stages: &[MadeStage]) -> (Built, Option<Refusal>) {
    if let Err(why) = store_objects(vk, stages) {
        tracing::warn!(%why, "a precompiled stage object's binary is not in the store");
        return (Built::Failed, Refusal::new(name(), Why::NotStored("a stage object's binary was not stored")));
    }
    let compiled = stages.iter().any(|stage| stage.made == Made::Compiled);
    (if compiled { Built::Compiled } else { Built::Cached }, None)
}

fn compute_key_from_hash(program_hash: &[u8; 32], counted: bool) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&[u8::from(counted)]);
    h.update(program_hash);
    *h.finalize().as_bytes()
}

pub(crate) fn compute_key<'a, C>(cs: &'a NativeProgram<C>, counted: bool) -> [u8; 32]
where
    &'a C: Into<Cow<'a, [u8]>>,
{
    Recipe::compute(cs, counted).key()
}

pub(crate) struct FirstGraphics {
    pub key: [u8; 32],
    state: FixedStateRef,
    targets: Targets,
    derived_parts: Option<u8>,
}

impl FirstGraphics {
    pub(super) fn direct_targets(&self) -> Option<Targets> {
        self.derived_parts.is_none().then_some(self.targets)
    }

    pub(crate) fn targets(&self) -> Targets {
        self.targets
    }

    pub(crate) fn derived_patches(&self) -> Option<Vec<u8>> {
        self.derived_parts.map(|parts| canonical_patches(&self.state, parts))
    }
}

fn programs_name(programs: &[(HwStage, CodeBlob, StageInputs)]) -> String {
    programs.iter().map(|(stage, code, _)| format!("{stage:?}-{:08x}", code.program_id())).collect::<Vec<_>>().join("_")
}

pub(crate) struct Shipped {
    pso: PipelineState,
    targets: Targets,
}

impl Shipped {
    pub(crate) fn key(&self) -> [u8; 32] {
        self.pso.variant_key(&self.targets).expect("a shipped graphics pipeline")
    }

    pub(crate) fn build(&self) -> (Built, Option<Refusal>) {
        self.pso.build_variant(&self.targets)
    }

    pub(crate) fn translations(
        &self,
        visit: &mut EachTranslation<'_>,
    ) {
        self.pso.variant_translations(&self.targets, visit);
    }

    pub(crate) fn objects(&self, vk: &backend::VkBackend, visit: &mut EachObject<'_>) {
        self.pso.variant_objects(&self.targets, vk, visit);
    }
}

/// None where the translator refuses the stage.
pub(crate) type StageWords<'a> = dyn Fn() -> Option<StageSize> + 'a;

pub(crate) type EachObject<'a> = dyn FnMut([u8; 32], &StageWords<'_>) + 'a;

/// Visits a stage's key and what translates it, timed.
pub(crate) type EachTranslation<'a> = dyn FnMut(&'static str, [u8; 32], &dyn Fn() -> (std::time::Duration, Vec<u32>)) + 'a;

fn hw_stage_tag(stage: HwStage) -> &'static str {
    match stage {
        HwStage::Ls => "ls",
        HwStage::Hs => "hs",
        HwStage::Es => "es",
        HwStage::Gs => "gs",
        HwStage::Vs => "vs",
        HwStage::Ps => "ps",
        HwStage::Ms => "ms",
        HwStage::Cs => "cs",
        HwStage::As => "as",
    }
}

pub(crate) fn compute_translation(
    cs: &NativeProgram,
    counted: bool,
    visit: &mut EachTranslation<'_>,
) {
    Recipe::compute(cs, counted).translations(visit);
}

pub(crate) fn compute_objects(
    vk: &backend::VkBackend,
    cs: &NativeProgram,
    counted: bool,
    visit: &mut EachObject<'_>,
) {
    Recipe::compute(cs, counted).objects(vk, visit);
}

fn timed_translation(recipe: &Recipe<'_>) -> (std::time::Duration, Vec<u32>) {
    let _translating = pengvin_probe::span!("pipeline: a program is translated");
    let started = std::time::Instant::now();
    let words = recipe.words(false);
    let took = started.elapsed();
    if let Err(why) = &words {
        eprintln!("{}", refused_line(recipe.id, why));
    }
    (took, words.unwrap_or_default())
}

fn refused_line(program: u32, why: &str) -> String {
    format!("translation refused {program:08x}: {}", why.split_whitespace().collect::<Vec<_>>().join(" "))
}

pub(crate) enum ShippedGraphics {
    Ready(Box<Shipped>),
    Refused,
    UnknownTargets,
}

pub(crate) fn native_graphics_state(g: &super::shipped::Graphics) -> Option<PipelineState> {
    let (stages, state) = build_native_graphics_from_slices(g.header, g.targets, g.pixel, g.vertex, g.primitive)?;
    build_graphics_pso(stages, state, false).ok()
}

pub(crate) fn shipped_graphics(g: &super::shipped::Graphics) -> ShippedGraphics {
    let Some(pso) = native_graphics_state(g) else {
        return ShippedGraphics::Refused;
    };
    match declared(&pso) {
        Some(targets) => ShippedGraphics::Ready(Box::new(Shipped { pso, targets })),
        None => ShippedGraphics::UnknownTargets,
    }
}

impl PipelineState {
    pub(crate) fn variant_key(&self, targets: &Targets) -> Option<[u8; 32]> {
        Some(self.graphics_template()?.staging(targets).key())
    }

    pub(crate) fn build_variant(&self, targets: &Targets) -> (Built, Option<Refusal>) {
        let Some(t) = self.graphics_template() else {
            return (Built::Failed, Refusal::new(String::new(), Why::Unbuilt("no graphics template")));
        };
        let Some(vk) = backend::get() else {
            return (Built::Failed, Refusal::new(programs_name(&t.programs), Why::Unbuilt("no device")));
        };
        t.staging(targets).precompile(vk)
    }

    pub(crate) fn variant_translations(
        &self,
        targets: &Targets,
        visit: &mut EachTranslation<'_>,
    ) {
        if let Some(t) = self.graphics_template() {
            t.staging(targets).translations(visit);
        }
    }

    pub(crate) fn variant_objects(
        &self,
        targets: &Targets,
        vk: &backend::VkBackend,
        visit: &mut EachObject<'_>,
    ) {
        if let Some(t) = self.graphics_template() {
            t.staging(targets).objects(vk, visit);
        }
    }

    fn record_source(&mut self, source: Arc<super::first_use::Origin>) {
        if let Some(compute) = self.compute_template() {
            super::first_use::created(source.id, &compute.program);
        }
        self.source = Some(source);
    }

    pub(crate) fn compute_program(&self) -> Option<NativeProgram> {
        let program = self.compute_template()?.program.as_ref();
        Some(program.clone().map_code(|blob| blob.bytes().into_owned()))
    }
}

pub(crate) fn build_shipped_compute(cs: &NativeProgram, counted: bool) -> (Built, Option<Refusal>) {
    build_shipped_compute_seen(cs, counted, &mut |_| {})
}

pub(crate) fn build_shipped_compute_seen(
    cs: &NativeProgram,
    counted: bool,
    seen: &mut dyn FnMut(ComputeStep<'_>),
) -> (Built, Option<Refusal>) {
    Recipe::compute(cs, counted).build(seen)
}

/// The translation options of `cs` with its code left out: programs that share them may merge.
/// A table CBV's register (`lower_bound`) is left out: the translator finds table CBVs by user
/// data and table offset alone, so two programs that differ only there translate alike, and the
/// merged program translates with the first one's options. Only for grouping: every program's
/// own key still holds its registers.
pub(crate) fn compute_options_key(cs: &NativeProgram, counted: bool) -> [u8; 32] {
    let mut opts = compute_options(cs, counted);
    for cbv in &mut opts.table_cbvs {
        cbv.lower_bound = 0;
    }
    Recipe::resolve(&[][..], cs.stage, opts).translation()
}

/// The merged code of near-identical compute programs that share their options, and the
/// options it translates with.
fn merged_compute(members: &[&NativeProgram], counted: bool) -> Result<Recipe<'static>, String> {
    let first = members.first().ok_or("no programs to merge")?;
    let shared = compute_options_key(first, counted);
    if members.iter().any(|cs| compute_options_key(cs, counted) != shared) {
        return Err("merged programs differ in their options".into());
    }
    let codes: Vec<_> = members.iter().map(|cs| cs.patched()).collect();
    let mut resolves = None;
    for (cs, code) in members.iter().zip(&codes) {
        let recipe = Recipe::resolve(code.as_ref(), cs.stage, compute_options(cs, counted));
        // Merging changes the program digest before either selection or correction can match it.
        if !matches!(recipe.program, Program::Title) {
            return Err("a native or corrected compute shader runs on its own".into());
        }
        let own = recipe.options.workgroup_size == [32, 1, 1] && recipe.resolves();
        if resolves.replace(own).is_some_and(|other| other != own) {
            return Err("merged programs differ in how they can be dispatched".into());
        }
    }
    let programs: Vec<&[u8]> = codes.iter().map(AsRef::as_ref).collect();
    let merged = pengvin_shader::merge::merge(&programs)?;
    let mut recipe = Recipe::prepare(merged.code, first.stage, compute_options(first, counted));
    recipe.options.variants = Some(merged.variants);
    recipe.resolves = resolves;
    pengvin_shader::spirv::merged::keeps_facts(&programs, &recipe.code, &recipe.options)
        .map_err(|e| e.to_string())?;
    recipe.select();
    Ok(recipe)
}

/// Whether `members` merge, each keeping what the translator knows at its instructions.
pub(crate) fn merges(members: &[&NativeProgram], counted: bool) -> bool {
    merged_compute(members, counted).is_ok()
}

pub(crate) fn merged_compute_key(members: &[&NativeProgram], counted: bool) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"merged");
    for cs in members {
        h.update(&compute_key(cs, counted));
    }
    *h.finalize().as_bytes()
}

pub(crate) fn merged_compute_translation(
    members: &[&NativeProgram],
    counted: bool,
    visit: &mut EachTranslation<'_>,
) {
    if let Ok(merged) = merged_compute(members, counted) {
        merged.translations(visit);
    }
}

pub(crate) fn merged_compute_objects(
    vk: &backend::VkBackend,
    members: &[&NativeProgram],
    counted: bool,
    visit: &mut EachObject<'_>,
) {
    if let Ok(merged) = merged_compute(members, counted) {
        merged.objects(vk, visit);
    }
}

/// The merged object of near-identical compute programs, with a record per program of the
/// merged object and the variant it runs as ([`use_merged`]).
pub(crate) fn build_merged_compute(members: &[&NativeProgram], counted: bool) -> (Built, Option<Refusal>) {
    let name = || members.iter().map(|cs| format!("Cs-{:08x}", pengvin_shader::spirv::program_id(&cs.code))).collect::<Vec<_>>().join("+");
    let Some(vk) = backend::get() else {
        return (Built::Failed, Refusal::new(name(), Why::Unbuilt("no device")));
    };
    let (recipe, trace) = pengvin_shader::dependencies::trace(|| merged_compute(members, counted));
    let mut merged = match recipe {
        Ok(merged) => merged,
        Err(why) => return (Built::Failed, Refusal::new(name(), Why::Translation(why))),
    };
    let stage = match merged.make(vk, &mut |_| {}) {
        Ok(stage) => stage,
        Err(refusal) => return (Built::Failed, Some(refusal)),
    };
    let built = stored(vk, name, std::slice::from_ref(&stage));
    if built.0 == Built::Failed {
        return built;
    }
    let translation = merged.translation();
    let proof = vk.object_store.catalog.as_ref().and_then(|c| c.retain(&trace));
    for (variant, cs) in members.iter().enumerate() {
        let key = compute_stage_input(vk, cs, counted).key();
        if let Err(e) = vk.store_merged(&key, &translation, variant as u32, proof.as_ref()) {
            tracing::warn!(%e, "a merged program's record was not stored");
            return (Built::Failed, Refusal::new(name(), Why::NotStored("a merged program's record was not stored")));
        }
    }
    built
}

/// Uses `backend::shader_target`, which opens the device unless `backend::translate_for` ran first.
pub(crate) fn translate_shipped_compute(cs: &NativeProgram, counted: bool) -> Result<Vec<u32>, String> {
    Recipe::compute(cs, counted).words(false)
}

fn anticipate_material(program: &Arc<CompactCompute>) {
    let weak = Arc::downgrade(program);
    objects::warm::anticipate(move || {
        let vk = backend::initialized()?;
        let program = weak.upgrade()?;
        let mut recipe = Recipe::compute(&program, false);
        let input = recipe.input(vk);
        let direct = input.direct()?;
        if !super::first_use::used_before(&recipe.key())
            || cached_stage(vk, &input)
            || cached_stage(vk, &direct)
            || vk.stored_merged(&input.key()).is_some()
        {
            return None;
        }
        let stage = recipe.make(vk, &mut |_| {}).ok()?;
        if stage.made != Made::Registry {
            super::compiler::built(true, stage.made != Made::Compiled);
            if let Err(why) = store_objects(vk, std::slice::from_ref(&stage)) {
                tracing::warn!(%why, "a material shader could not be saved");
            }
        }
        Some(stage.object)
    });
}

/// Vertex shaders driving the full-screen deferred PBR material resolve (`TL_PS_PBR_MATERIAL_*`).
fn is_tiled_deferred_lighting_vs(program_id: u32) -> bool {
    matches!(
        program_id,
        0x6eba_578d // VS_TiledLighting_6ab2dd90
            | 0x4a20_5358 // VS_TiledLighting_9f8dbb34
            | 0x70ea_1d36 // VS_TiledLighting_FullScreen_bd146321
            | 0x701f_8036 // VS_TiledLighting_fbbe4c3c
            | 0xb343_b9d5 // VS_TiledLighting_fdbb4ddc
    )
}

fn classify_vrs_mode(programs: &GraphicsPrograms) -> VrsMode {
    let resolves = programs.iter().any(|(s, c, _)| *s == HwStage::Vs && is_tiled_deferred_lighting_vs(c.program_id()));
    if resolves { VrsMode::FullRes } else { VrsMode::Auto }
}

/// Culls the lights and windows of distant buildings and writes the counts of the draws that tint them.
const COUNTS_LIGHT_DRAWS: u32 = 0x45c8_3551;

fn build_compute_pso(mut cs: NativeProgram, compact: bool) -> PipelineState {
    super::pro_shadows::apply(&mut cs);
    super::sun_rays::apply(&mut cs);
    super::c2::classify(&mut cs.code);
    let (threads, sgprs) = match &cs.io {
        StageIo::Cs(io) | StageIo::As(native::AmplificationIo { cs: io, .. }) => (io.threads, io.user_sgprs()),
        _ => ([1; 3], 30),
    };
    let wave32 = !cs.wave64;
    let material = compact && wave32 && threads == [32, 1, 1]
        && pengvin_core::gpu::nvidia::plan().is_none()
        && backend::initialized().is_some_and(|vk| vk.ctx.extensions.generated_compute)
        && pengvin_shader::spirv::resolves_hits(&cs.code);
    let program = Arc::new(cs.map_code(|code| CodeBlob::new(code, compact)));
    if material {
        anticipate_material(&program);
    }
    let shipped = super::pro_shadows::shipped_id(program.code.program_id());
    let regeneration = crate::external::rr::Role::of(shipped);
    let state = PipelineState {
        dispatch: Some(DispatchArgs {
            threads,
            user: StageUser { kind: StageKind::Compute, sgprs },
        }),
        regeneration,
        counts_draws: shipped == COUNTS_LIGHT_DRAWS,
        compute: true,
        wave32,
        ..PipelineState::new(&PIPELINE_FUNCTIONS, PipelineKind::Compute(ComputeTemplate::new(program)))
    };
    if regeneration == Some(crate::external::rr::Role::Shadows) && crate::external::rr::attached() {
        let _ = state.trace_bound();
    }
    state
}

fn output_kinds(targets: &Targets, written: u8) -> [u8; 8] {
    std::array::from_fn(|k| if written & (1 << k) != 0 { backend::vk_format_class(targets.colors[k]) } else { 0 })
}

fn written_slots<C>(programs: &[(HwStage, C, StageInputs)]) -> u8 {
    let Some((_, _, ps)) = programs.iter().find(|(s, _, _)| *s == HwStage::Ps) else {
        return 0;
    };
    if ps.ps_col_format == 0 && ps.ps_shader_mask == 0 {
        return 0xff;
    }
    native::export_slots(ps.ps_col_format, ps.ps_shader_mask)
        .into_iter()
        .flatten()
        .fold(0u8, |m, s| m | (1 << s))
}

struct Unlinked {
    cntl: Vec<u32>,
    splits: Vec<(u8, u8)>,
    config: u32,
    reads: Option<[u64; 4]>,
    program: Program,
}

struct Linked<'a> {
    recipe: Recipe<'a>,
    key: [u8; 32],
    link: Option<Unlinked>,
}

impl<'a> Linked<'a> {
    fn new(recipe: Recipe<'a>) -> Self {
        Self { key: recipe.translation(), recipe, link: None }
    }

    fn link_outputs(&mut self, reads: [u64; 4], writes: [u64; 4]) {
        let recipe = &mut self.recipe;
        let opts = &mut recipe.options;
        let channels = reads.map(|bits| bits & writes[0]);
        let used = if recipe.stage == HwStage::Ms && !opts.mesh_statistics
            && (opts.target.native_lanes() || opts.target.nvk_ir && !opts.target.mesh_via_compute)
        {
            channels
        } else {
            [channels.into_iter().fold(0, |a, b| a | b); 4]
        };
        if used != writes {
            opts.pixel_reads.0 = Some(used);
            recipe.select();
            self.key = recipe.translation();
        }
    }

    fn fill_rect(&mut self) {
        self.recipe.options.fills_rect = true;
        self.key = self.recipe.translation();
    }

    fn translate(&mut self) {
        let target = &mut self.recipe.options.target;
        if std::mem::take(&mut target.recode) {
            self.key = self.recipe.translation();
        }
    }

    fn stream(&mut self) {
        self.recipe.options.target.mesh_via_compute = true;
        if self.recipe.stage == HwStage::Ms {
            self.recipe.select();
        }
        self.key = self.recipe.translation();
    }

    /// Every parameter at the location of its own number, for a recoded pixel program. It reads the
    /// title's parameters, so neither the translator's layout, nor its idea of what the pixel program
    /// reads, nor a program written for either may stay.
    fn unlink(&mut self) {
        let recipe = &mut self.recipe;
        let opts = &mut recipe.options;
        let (cntl, splits) = (std::mem::take(&mut opts.ps_input_cntl), std::mem::take(&mut opts.ps_input_splits));
        let reads = opts.pixel_reads.0;
        opts.pixel_reads.0 = reads.map(|reads| pengvin_shader::spirv::unlinked_reads(reads, &cntl, opts.ps_in_control, &splits));
        let config = std::mem::take(&mut opts.vs_out_config);
        let program = std::mem::replace(&mut recipe.program, Program::Title);
        recipe.select();
        self.link = Some(Unlinked { cntl, splits, config, reads, program });
        self.key = self.recipe.translation();
    }

    fn relink(&mut self) {
        if let Some(link) = self.link.take() {
            let opts = &mut self.recipe.options;
            opts.ps_input_cntl = link.cntl;
            opts.ps_input_splits = link.splits;
            opts.vs_out_config = link.config;
            opts.pixel_reads.0 = link.reads;
            self.recipe.program = link.program;
        }
    }

    /// Takes our own program off a pixel stage whose title program is recoded. Kept, it would have its producer
    /// translated, whose positions differ in their last bits from those the depth pass has of the recoded one,
    /// and a draw that tests for equal depth then loses pixels.
    fn drop_native(&mut self) -> bool {
        if !matches!(self.recipe.program, Program::Native(_)) {
            return false;
        }
        let (native, key) = (std::mem::replace(&mut self.recipe.program, Program::Title), self.key);
        self.key = self.recipe.translation();
        let recodes = self.recodes();
        if !recodes {
            (self.recipe.program, self.key) = (native, key);
        }
        recodes
    }

    fn translates(&self) -> bool {
        !matches!(self.recipe.program, Program::Native(_)) && cached(&self.recipe, self.key).words.is_ok()
    }

    fn recodes(&self) -> bool {
        if !self.recipe.options.target.recodes() || matches!(self.recipe.program, Program::Native(_)) {
            return false;
        }
        if let Some(&known) = RECODES.lock().unwrap_or_else(|e| e.into_inner()).get(&self.key) {
            return known;
        }
        let module = cached(&self.recipe, self.key);
        let takes = module.words.as_ref().is_ok_and(|words| pengvin_shader::recode::is_module(words));
        RECODES.lock().unwrap_or_else(|e| e.into_inner()).insert(self.key, takes);
        if module.words.is_ok() && let [proof] = module.proofs[..] {
            note_recodes(&self.key, &proof, takes);
        }
        takes
    }

    fn pair(&mut self, module: super::native::Module) {
        self.recipe.program = Program::Native(module);
        self.key = self.recipe.translation();
    }

    fn descriptor(&self) -> (u32, bool, [u8; 32]) {
        (hw_stage_to_vk(self.recipe.stage), self.recipe.options.wave64, self.key)
    }
}

type Staged<'a> = [Linked<'a>];

// Composite NMB reads the same noise texel for jitter and for final dithering.
// Match the complete pair before changing the translator's private GFX10 input.
fn reuse_composite_noise(staged: &mut [(HwStage, Cow<'_, [u8]>, StageInputs)], targets: &Targets) {
    use crate::vk::ffi::{VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_B10G11R11_UFLOAT_PACK32};
    use sha2::{Digest, Sha256};

    let [(HwStage::Ps, ps, opts), (HwStage::Vs, vs, vertex)] = staged else {
        return;
    };
    if vs.len() != 408 || !opts.wave64 || !vertex.wave64
        || opts.vgprs != 32 || opts.user_sgprs != 10 || opts.ps_input_addr != 0x8002
        || opts.ps_per_sample || opts.ps_dual_source || targets.masked || targets.rect
        || targets.samples != 1 || targets.count != 1 || targets.depth != 0 || targets.stencil != 0
    {
        return;
    }
    let expected = match (ps.len(), targets.colors[0]) {
        (5336, VK_FORMAT_A2B10G10R10_UNORM_PACK32) => SDR,
        (5272, VK_FORMAT_B10G11R11_UFLOAT_PACK32) => HDR,
        _ => return,
    };
    if !backend::shader_target().native_lanes() {
        return;
    }
    // SHA-256 of VS 2d0b1e40 followed by PS e9d8e789 (SDR) or 41a96d65 (HDR).
    // Both pixel programs are identical up to 0x1370, after the last edit below.
    const SDR: [u8; 32] = [
        0x69, 0xa8, 0x04, 0x7f, 0x62, 0x96, 0xd3, 0x14, 0x87, 0x27, 0xf7, 0xd5, 0xb5, 0x7d, 0x0d, 0x52,
        0x31, 0x37, 0xb7, 0x74, 0x67, 0xfe, 0x89, 0x96, 0x85, 0xd3, 0xe3, 0xf3, 0x6d, 0xca, 0x24, 0x0a,
    ];
    const HDR: [u8; 32] = [
        0x3b, 0xf7, 0x65, 0xbd, 0x20, 0x64, 0x14, 0xa0, 0x88, 0xcd, 0x55, 0x99, 0x2a, 0xd7, 0xbc, 0x35,
        0xcd, 0x17, 0x66, 0x7f, 0x46, 0x85, 0x6c, 0x90, 0x31, 0x20, 0xb0, 0x58, 0x68, 0x41, 0x8d, 0x64,
    ];
    if Sha256::new().chain_update(vs.as_ref()).chain_update(ps.as_ref()).finalize()[..] != expected {
        return;
    }

    // Replace two scheduling hints the translator ignores. Save the uniform early
    // path flag (b6+0x514) before s29 is reused, then the raw XY result of 0xa14
    // before its first FMA. The transposed read at 0xa1c stays independent.
    // s88 is unused and the last read of v31 was at 0x284.
    let code = ps.to_mut();
    code[0x4a0..0x4a4].copy_from_slice(&0xbed8_031du32.to_le_bytes()); // s_mov_b32 s88, s29
    code[0xa4c..0xa50].copy_from_slice(&0x7e3e_030eu32.to_le_bytes()); // v_mov_b32 v31, v14

    // EXEC was restored to live lanes at 0x1310, a subset of the early quad mask.
    // Both fetches use the immutable SRV at s8+0x2a0, XY mod 64 and the same
    // layer (CBV at s8+0xc0, word at 0x5f0 mod 32). No branch crosses this insertion.
    if expected == HDR {
        // Conversion and dithering share the descriptor at s[14:15] + 0x500.
        // Load it once at their common entry. Preserve the dither mode (+0xc)
        // in unused s89 before conversion can overwrite s[20:23] with +0x2c.
        // Apply edits backwards so offsets always address the original program.
        code.copy_within(0x1368..0x1370, 0x1318); // load dither weights before the branch
        let join = [
            0xbf82_0001u32, // s_branch past the move after the fallback fetch
            0x7e06_031f,    // v_mov_b32 v3, v31
            0xbe89_0359,    // s_mov_b32 s9, s89
        ];
        code.splice(0x1360..0x1370, join.into_iter().flat_map(u32::to_le_bytes));
        let guard = [
            0xbf00_8058u32, // s_cmp_eq_i32 s88, 0
            0xbf84_0011,    // s_cbranch_scc0 to the move above
        ];
        code.splice(0x1320..0x1320, guard.into_iter().flat_map(u32::to_le_bytes));

        code.copy_within(0x1114..0x111c, 0x110c); // s_load_dwordx4 s[20:23], s[14:15], 0x500
        let conversion = [
            0xf420_164au32, 0xfa00_000c, // s_buffer_load_dword s89, s[20:23], 0xc
            0xbf01_801d,                 // s_cmp_lg_i32 s29, 0
            0xbf85_0020,                 // s_cbranch_scc1 past conversion (original 0x119c)
        ];
        code.splice(0x1114..0x111c, conversion.into_iter().flat_map(u32::to_le_bytes));

        let exposure_xy = [0x7e42_0501u32, 0xbf82_0004];
        code.drain(0x530..0x554);
        code.splice(0x524..0x528, exposure_xy.into_iter().flat_map(u32::to_le_bytes));
        code[0x514..0x518].copy_from_slice(&0xe004_0000u32.to_le_bytes());
        code[0x504..0x508].copy_from_slice(&0xbf84_0009u32.to_le_bytes());
        return;
    }
    let reuse = [
        0xbf00_8058u32, // s_cmp_eq_i32 s88, 0
        0xbf85_0002,    // s_cbranch_scc1 to the original fetch
        0x7e06_031f,    // v_mov_b32 v3, v31
        0xbf82_0010,    // s_branch past 0x1320..0x1360
    ];
    code.splice(0x1320..0x1320, reuse.into_iter().flat_map(u32::to_le_bytes));
}

struct Staging<'a> {
    mip_bias: i16,
    programs: &'a [(HwStage, CodeBlob, StageInputs)],
    state: &'a FixedState,
    targets: Targets,
    staged: Vec<Linked<'a>>,
    leaves: Option<[usize; 2]>,
    steps: Option<[usize; 2]>,
    fills_rect: bool,
}

fn another<'a>(recipe: &Recipe<'a>) -> Recipe<'a> {
    Recipe {
        code: recipe.code.clone(),
        options: recipe.options.clone(),
        program: Program::Title,
        stage: recipe.stage,
        id: recipe.id,
        full_groups: recipe.full_groups,
        resolves: recipe.resolves,
        mip_bias: recipe.mip_bias,
    }
}

fn rect_corners(stages: &[Linked<'_>], state: &FixedState) -> Option<usize> {
    let vertex = stages.iter().position(|s| s.recipe.stage == HwStage::Vs)?;
    let pixel = stages.iter().find(|s| s.recipe.stage == HwStage::Ps);
    let recipe = &stages[vertex].recipe;
    (stages.len() == 1 + usize::from(pixel.is_some())
        && matches!(recipe.program, Program::Title)
        && recipe.options.vs_pos_format == 4
        && u32_at(&state.rasterizer, 0) != 2
        && u32_at(&state.rasterizer, 40) == 0
        && pixel.is_none_or(|pixel| outputs_of(pixel) == Some([0; 4])))
    .then_some(vertex)
}

fn color_fits(kind: u32, format: u32) -> bool {
    const UNORM: [u32; 20] = [2, 3, 4, 5, 6, 7, 8, 9, 16, 23, 30, 37, 44, 51, 58, 64, 70, 77, 84, 91];
    const SNORM: [u32; 13] = [10, 17, 24, 31, 38, 45, 52, 59, 65, 71, 78, 85, 92];
    let whole = backend::vk_format_class(format) != 0;
    match kind {
        4 => !whole,
        5 => UNORM.contains(&format),
        6 => SNORM.contains(&format),
        7 | 8 => whole,
        _ => true,
    }
}

fn pixel_recodes(opts: &pengvin_shader::ShaderOptions, state: &FixedState, targets: &Targets) -> bool {
    let slots = pengvin_shader::native::export_slots(opts.ps_col_format, opts.ps_shader_mask);
    let fits = opts.ps_dual_source || slots.iter().enumerate().all(|(k, slot)| {
        slot.is_none_or(|target| {
            let format = targets.colors[usize::from(target)];
            format == 0 || color_fits(opts.ps_col_format >> (4 * k) & 15, format)
        })
    });
    fits && !(state.alpha_to_coverage() && opts.ps_z_format != 0)
}

fn pair_recodes(stages: &mut [Linked<'_>], state: &FixedState, targets: &Targets) {
    if !stages.iter().any(|s| s.recipe.options.target.recodes()) {
        return;
    }
    if targets.rect || targets.masked && stages.iter().any(|s| s.recipe.options.target.quad_mask_word) {
        return stages.iter_mut().for_each(Linked::translate);
    }
    // Recoded VS+PS passes corrupt pause-menu/submenu transitions with a checkerboard on RDNA 2;
    // translate VS pipelines there while keeping CS and 3D MS+PS recoded.
    if stages.iter().any(|s| s.recipe.stage == HwStage::Vs)
        && stages.iter().any(|s| s.recipe.options.target.gfx == pengvin_shader::HostGfx::Gfx10_3)
    {
        return stages.iter_mut().for_each(Linked::translate);
    }
    let pixel = stages.iter().position(|s| s.recipe.stage == HwStage::Ps);
    if let Some(pixel) = pixel && !pixel_recodes(&stages[pixel].recipe.options, state, targets) {
        stages[pixel].translate();
    }
    let linked = |s: &Linked<'_>| matches!(s.recipe.stage, HwStage::Vs | HwStage::Ms) && !s.recipe.options.ps_input_cntl.is_empty();
    let Some(producer) = stages.iter().position(linked) else { return };
    if pixel.is_some_and(|at| stages[at].recodes() || stages[at].drop_native()) {
        stages[producer].unlink();
    } else {
        stages[producer].translate();
    }
}

impl<'a> Staging<'a> {
    fn new(
        programs: &'a [(HwStage, CodeBlob, StageInputs)],
        state: &'a FixedState,
        targets: &Targets,
        mip_bias: i16,
    ) -> Self {
        let written = written_slots(programs);
        let row_param = rows::parameter(programs, targets);
        let mut staged: Vec<_> = programs
            .iter()
            .map(|(stage, code, opts)| {
                let mut opts = opts.clone();
                opts.mesh_draws = targets.mesh_rows && targets.count == 6 && !targets.mesh_statistics;
                opts.row_param = row_param;
                if *stage == HwStage::Ps {
                    opts.mip_bias = mip_bias;
                    state.pixel_outputs(&mut opts, targets, written);
                    let host = backend::shader_target();
                    opts.no_hidden_pixels = !targets.masked && (host.nvidia_shapes || host.pixels.early_depth);
                    if opts.no_hidden_pixels && state.writes_depth_early(opts.db_shader_control) {
                        opts.db_shader_control |= DEPTH_BEFORE_SHADER;
                    }
                    if targets.masked && backend::shader_target().quad_mask_word {
                        opts.db_shader_control &= !DEPTH_BEFORE_SHADER;
                    }
                } else if *stage == HwStage::Ms {
                    opts.mesh_statistics = targets.mesh_statistics;
                    opts.mesh_rows &= targets.mesh_rows && !targets.mesh_statistics && targets.compact_mesh_rows();
                    opts.mesh_table = targets.mesh_table;
                }
                (*stage, code.bytes(), opts)
            })
            .collect();
        reuse_composite_noise(&mut staged, targets);
        let mut staged = link(staged, state, targets);
        pair_recodes(&mut staged, state, targets);
        let corners = (targets.rect && backend::initialized().is_some_and(backend::VkBackend::fills_rects))
            .then(|| rect_corners(&staged, state))
            .flatten();
        if let Some(at) = corners {
            staged[at].fill_rect();
        }
        let mut made = Self {
            mip_bias, programs, state, targets: *targets, staged, leaves: None, steps: None, fills_rect: corners.is_some(),
        };
        if made.by_compute(false) {
            made.staged.iter_mut().for_each(Linked::stream);
            made.split_leaves();
            made.split_steps();
        }
        made
    }

    fn split_steps(&mut self) {
        let Some(mesh) = self.staged.iter().find(|s| s.recipe.stage == HwStage::Ms).map(|s| &s.recipe) else { return };
        let Program::Native(module) = &mesh.program else { return };
        let Some(steps) = super::native::steps(module, &mesh.code, &mesh.options) else { return };
        let made = steps.map(|step| {
            let mut recipe = another(mesh);
            recipe.program = Program::Native(step);
            Linked::new(recipe)
        });
        let at = self.staged.len();
        self.staged.extend(made);
        self.steps = Some([at, at + 1]);
    }

    fn split_leaves(&mut self) {
        const KILL_ENABLE: u32 = 1 << 6;
        const EVERY_CHANNEL: u32 = u32::MAX;
        let targets = &self.targets;
        if !backend::LEAVES_FIRST.on()
            || targets.count == 0 || targets.depth == 0 || targets.samples != 1
            || targets.masked || targets.rect || targets.mesh_statistics
            || self.state.alpha_to_coverage()
            || depth::colors_the_nearest(self.state, self.programs, targets).is_none()
        {
            return;
        }
        let Some(pixel) = self.staged.iter().find(|s| s.recipe.stage == HwStage::Ps).map(|s| &s.recipe) else { return };
        let opts = &pixel.options;
        if !opts.target.lane_ir || opts.ps_z_format != 0 || opts.ps_dual_source || opts.ps_per_sample
            || opts.db_shader_control & (KILL_ENABLE | DEPTH_BEFORE_SHADER) != KILL_ENABLE
            || pengvin_shader::spirv::stores(&pixel.code)
        {
            return;
        }
        let mut lay = another(pixel);
        (lay.options.ps_unused_channels, lay.options.ps_normalized) = (EVERY_CHANNEL, 0);
        lay.select();
        let mut shade = another(pixel);
        shade.options.db_shader_control |= DEPTH_BEFORE_SHADER;
        shade.select();
        let at = self.staged.len();
        self.staged.extend([Linked::new(lay), Linked::new(shade)]);
        self.leaves = Some([at, at + 1]);
    }

    fn by_compute(&self, refused: bool) -> bool {
        /// Bytes of the title's code. The mesh stage has too few registers for programs this long: they spill hundreds of times.
        const LONG_MESH: usize = 18_000;
        self.staged.iter().find(|s| s.recipe.stage == HwStage::Ms).is_some_and(|mesh| {
            let options = &mesh.recipe.options;
            let target = &options.target;
            let long = mesh.recipe.code.len() >= LONG_MESH
                && backend::LONG_MESHES.on()
                && !matches!(mesh.recipe.program, Program::Native(_));
            target.nvk_ir && !target.mesh_via_compute && options.payload_bytes == 0 && (refused || target.whole_waves.geometry || long)
        })
    }

    fn translated(&self) -> Option<Self> {
        if !self.staged.iter().any(|s| s.recipe.options.target.recodes()) {
            return None;
        }
        tracing::warn!(programs = programs_name(self.programs), "driver refused a recoded pipeline, translating its programs instead");
        let mut again = Self::new(self.programs, self.state, &self.targets, self.mip_bias);
        again.staged.iter_mut().for_each(Linked::relink);
        again.staged.iter_mut().for_each(Linked::translate);
        Some(again)
    }

    fn streamed(&self) -> Option<Self> {
        if !self.by_compute(true) {
            return None;
        }
        tracing::warn!(programs = programs_name(self.programs), "a pipeline was not made with the card's mesh stage, making its triangles in a compute pass instead");
        let mut again = Self::new(self.programs, self.state, &self.targets, self.mip_bias);
        again.staged.iter_mut().for_each(Linked::stream);
        again.split_steps();
        Some(again)
    }

    fn key(&self) -> [u8; 32] {
        let (staged, state, targets) = (&self.staged, self.state, &self.targets);
        let mut h = blake3::Hasher::new();
        for (stage, wave64, key) in staged.iter().map(Linked::descriptor) {
            h.update(&stage.to_le_bytes());
            h.update(&[u8::from(wave64)]);
            h.update(&key);
        }
        h.update(&state.blend);
        h.update(&state.sample_mask.to_le_bytes());
        h.update(&state.rasterizer);
        h.update(&state.depth);
        h.update(&[u8::from(state.depth_bounds)]);
        h.update(&state.bias_units.map_or([0xff; 5], |b| {
            let [a, b2, c, d] = b.to_le_bytes();
            [1, a, b2, c, d]
        }));
        h.update(&state.stencil_back_masks.map_or([0xff; 3], |[r, w]| [1, r, w]));
        h.update(&state.strip_cut.to_le_bytes());
        h.update(&state.topology_type.to_le_bytes());
        h.update(&state.rtv_count.to_le_bytes());
        for fmt in state.rtv_formats {
            h.update(&fmt.to_le_bytes());
        }
        h.update(&state.dsv_format.to_le_bytes());
        h.update(&state.samples.to_le_bytes());
        for c in targets.colors {
            h.update(&c.to_le_bytes());
        }
        h.update(&[targets.count, written_slots(self.programs)]);
        for v in [targets.depth, targets.stencil, targets.samples, targets.topology_type] {
            h.update(&v.to_le_bytes());
        }
        if self.fills_rect {
            h.update(b"rect fill");
        } else if targets.rect {
            h.update(b"rect stage");
        }
        *h.finalize().as_bytes()
    }

    fn plan(&self, vk: &backend::VkBackend) -> Vec<Planned> {
        let rects = if self.fills_rect { Rects::Filled } else { Rects::of(vk, &self.targets) };
        let mut stages: Vec<_> = self.staged.iter().map(Linked::descriptor).enumerate()
            .map(|(at, (stage, wave64, key))| (stage, wave64, key, Source::Title(at)))
            .collect();
        let streams = stages.iter().position(|s| s.0 == VK_SHADER_STAGE_MESH_BIT_EXT)
            .filter(|&at| self.staged[at].recipe.options.target.mesh_via_compute);
        if let Some(at) = streams {
            for at in self.steps.into_iter().flatten().chain([at]) {
                stages[at].0 = VK_SHADER_STAGE_COMPUTE_BIT;
            }
            stages.push((VK_SHADER_STAGE_VERTEX_BIT, false, self.staged[at].key, Source::MeshVertex(at)));
        }
        if rects == (Rects::Ours { bound: true }) {
            let at = |bit: u32| stages.iter().position(|(stage, ..)| *stage == bit);
            let (vertex, pixel) = (at(VK_SHADER_STAGE_VERTEX_BIT), at(VK_SHADER_STAGE_FRAGMENT_BIT));
            let key = rect_stage_key(vertex.map(|at| &stages[at].2), pixel.map(|at| &stages[at].2));
            stages.insert(pixel.unwrap_or(stages.len()), (VK_SHADER_STAGE_GEOMETRY_BIT, false, key, Source::Rect { vertex, pixel }));
        }
        let bits: Vec<u32> = stages.iter().map(|(stage, ..)| *stage).collect();
        let rect_or_pixel = VK_SHADER_STAGE_GEOMETRY_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
        stages
            .into_iter()
            .zip(objects::links(&bits))
            .map(|((stage, wave64, translation, source), mut link)| {
                if matches!(rects, Rects::Ours { .. })
                    && stage == VK_SHADER_STAGE_VERTEX_BIT
                    && rect_or_pixel & link.next_stage != 0
                {
                    link.next_stage = rect_or_pixel;
                }
                if stage == VK_SHADER_STAGE_COMPUTE_BIT && vk.ctx.extensions.generated_compute && streams.is_some() {
                    link.flags |= crate::vk::generated::INDIRECT_BINDABLE;
                }
                Planned { input: StageInput { translation, stage, link, subgroups: vk.shader_object_subgroups(stage, wave64) }, source }
            })
            .collect()
    }

    /// What `stages` makes of the pipeline's stage plan, given how each stage is made: a refusal with
    /// no stage to make.
    fn stages<R>(
        &self,
        vk: &backend::VkBackend,
        key: impl FnOnce() -> [u8; 32],
        stages: impl FnOnce(&[Planned], &mut MakeStage<'_>) -> R,
    ) -> Result<R, Refusal> {
        let (programs, staged, targets) = (self.programs, &self.staged, &self.targets);
        let rect = targets.rect;
        let name = || format!("{}{}", programs_name(programs), if rect { "_rects" } else { "" });
        let plan = self.plan(vk);
        if plan.is_empty() {
            return Err(Refusal { programs: name(), why: Why::Unbuilt("no stage") });
        }
        let _naming = backend::naming(|| {
            let stages: Vec<_> = programs.iter().map(|(stage, code, _)| format!("{stage:?}:{:08x}", code.program_id())).collect();
            format!(
                "key={} programs={}{}",
                crate::d3d12x::precompile::hex(&key()),
                stages.join(","),
                if rect { " rect stage" } else { "" }
            )
        });
        let mut make = |planned: &Planned| {
            let skipped_pixel = std::cell::Cell::new(None);
            let refused: RefCell<Option<StageRefusal>> = RefCell::new(None);
            let _making = pengvin_probe::span!("pipeline: a graphics stage is made");
            let started = std::time::Instant::now();
            let program = planned.program(programs);
            let object = objects::stage(
                &OfProgram { vk, program },
                &planned.input,
                &|key| vk.stored_object(key),
                &|sk| vk.stored_object_by_spirv(sk),
                &|| {
                    let mut source = planned.source;
                    if let Source::Rect { pixel: Some(at), vertex } = source
                        && let Some(pixel) = plan.iter().find(|p| p.source == Source::Title(at))
                    {
                        // The hint can go stale. The pixel stage still has to load or build its object.
                        let key = pixel.input.key();
                        let pixel = &staged[at].recipe;
                        if (objects::Registry::global().has_stage(&key) || vk.object_is_stored(&key))
                            && pengvin_shader::spirv::rect_interpolates_all(&pixel.code, &pixel.options)
                        {
                            skipped_pixel.set(Some(at));
                            source = Source::Rect { vertex, pixel: None };
                        }
                    }
                    match planned_spirv(staged, source) {
                        Ok(spirv) => spirv,
                        Err(why) => {
                            *refused.borrow_mut() = Some(why);
                            objects::Spirv::plain(Err(String::new()))
                        }
                    }
                },
            );
            let took = started.elapsed();
            let mut refused = refused.into_inner();
            // Keep the original refusal order: vertex translation, pixel translation, then geometry.
            if object.is_err()
                && let Some(at) = skipped_pixel.get()
                && !matches!(refused, Some(StageRefusal::Translation(..)))
                && let Err(why) = planned_spirv(staged, Source::Title(at))
            {
                refused = Some(why);
            }
            let (object, how) = match (object, refused) {
                (Ok(object), _) => {
                    if object.1 == Made::DeltaBinary {
                        vk.record_delta_hit();
                    }
                    object
                }
                (Err(_), Some(StageRefusal::Translation(stage, why))) => {
                    tracing::warn!(programs = name(), ?stage, %why, "graphics stage SPIR-V translation failed");
                    return Err(Refusal { programs: name(), why: Why::Translation(format!("{stage:?}: {why}")) });
                }
                (Err(_), Some(StageRefusal::Rect(why))) => {
                    static REFUSED: std::sync::Once = std::sync::Once::new();
                    REFUSED.call_once(|| tracing::error!(%why, "a rect list pipeline has no geometry stage of ours: its draws are skipped (this logs once)"));
                    let why = format!("no geometry stage of ours for the rect list: {why}");
                    return Err(Refusal { programs: name(), why: Why::Translation(why) });
                }
                (Err(why), None) => {
                    tracing::warn!(programs = name(), ?targets, stage = planned.input.stage, %why, "graphics stage object creation failed");
                    return Err(Refusal { programs: name(), why: Why::Driver(why) });
                }
            };
            Ok(MadeStage { object, made: how, took, program })
        };
        Ok(stages(&plan, &mut make))
    }

    fn roots(&self, plan: &[Planned], stages: &[MadeStage]) -> Vec<Root> {
        if !backend::shader_target().root_buffers {
            return Vec::new();
        }
        let title = plan.iter().zip(stages).filter_map(|(planned, stage)| match planned.source {
            Source::Title(at) => Some(self.staged[at].recipe.roots(&stage.object, &planned.input.translation)),
            _ => None,
        });
        title.flat_map(|roots| roots.to_vec()).collect()
    }

    fn timed_pixel(&self) -> Option<u32> {
        let pixel = self.staged.iter().find(|s| s.recipe.stage == HwStage::Ps)?;
        super::dispatch_time::selected_pixel(&pixel.recipe.code, || matches!(pixel.recipe.program, Program::Native(_)))
    }

    fn bind(&self, template: &GraphicsTemplate, key: [u8; 32]) -> Option<Bound> {
        self.bind_own(template, key)
            .or_else(|| self.translated()?.bind_own(template, key))
            .or_else(|| self.streamed()?.bind_own(template, key))
    }

    fn bind_own(&self, template: &GraphicsTemplate, key: [u8; 32]) -> Option<Bound> {
        let vk = backend::get()?;
        let (programs, staged) = (self.programs, &self.staged);
        let made = self.stages(vk, || key, |plan, make| {
            let stages = demand::draw(vk, template, (self.targets, self.mip_bias), key, plan, make)?;
            let roots = self.roots(plan, &stages);
            Ok::<_, Refusal>((stages, roots))
        });
        let (mut stages, roots) = made.ok()?.ok()?;
        let mut pair = |at: [usize; 2]| {
            let second = stages.remove(at[1]);
            (stages.remove(at[0]), second)
        };
        let steps = self.steps.map(&mut pair).map(|(first, second)| [first.object, second.object]);
        let leaves = self.leaves.map(&mut pair);
        let stream = if let Some(at) = stages.iter().position(|s| s.object.stage() == VK_SHADER_STAGE_COMPUTE_BIT) {
            let mesh = &staged.iter().find(|s| s.recipe.stage == HwStage::Ms)?.recipe;
            Some((at, mesh.stream().ok()?))
        } else {
            None
        };
        let ids: Vec<String> = programs.iter().map(|(_, code, _)| format!("{:08x}", code.program_id())).collect();
        used_in_title(&stages, &ids.join("/"), "graphics", || key);
        let stream = stream.map(|(at, layout)| (layout, stages.remove(at).object));
        let program_ids = std::array::from_fn(|k| programs.get(k).map_or(0, |(_, code, _)| code.program_id()));
        let leaves = leaves.and_then(|(lay, shade)| {
            let vertex = stages.iter().find(|s| s.object.stage() == VK_SHADER_STAGE_VERTEX_BIT)?;
            let with = |pixel: MadeStage| {
                let objects = vec![Arc::clone(&vertex.object), pixel.object];
                Some(Bound::graphics(vk.stage_set(), objects).ok()?.of_programs(program_ids))
            };
            let greater = depth::colors_the_nearest(self.state, programs, &self.targets)?;
            Some(objects::Leaves { lay: with(lay)?, shade: with(shade)?, greater })
        });
        Bound::graphics(vk.stage_set(), stages.into_iter().map(|stage| stage.object).collect())
            .map(|bound| bound.with_stream(stream).with_steps(steps).with_roots(roots).with_leaves(leaves))
            .inspect_err(|why| {
                static REFUSED: std::sync::Once = std::sync::Once::new();
                REFUSED.call_once(|| tracing::error!(%why, programs = ids.join("/"), "a program's stage objects cannot be bound on this device: its draws are skipped (this logs once)"));
            })
            .ok()
            .map(|mut bound| {
                bound.timed_pixel = self.timed_pixel();
                bound.of_programs(program_ids)
            })
    }

    fn precompile(&self, vk: &backend::VkBackend) -> (Built, Option<Refusal>) {
        let made = self.precompile_own(vk);
        let made = match &made {
            (_, Some(Refusal { why: Why::Driver(_), .. })) => self.translated().map_or(made, |again| again.precompile_own(vk)),
            _ => made,
        };
        match &made {
            (_, Some(_)) => self.streamed().map_or(made, |again| again.precompile_own(vk)),
            _ => made,
        }
    }

    fn precompile_own(&self, vk: &backend::VkBackend) -> (Built, Option<Refusal>) {
        let name = || programs_name(self.programs);
        self.stages(vk, || self.key(), |plan, make| {
            precompiled(plan, make, |stages| stored(vk, name, stages))
        })
        .unwrap_or_else(|refusal| (Built::Failed, Some(refusal)))
    }

    fn objects(&self, vk: &backend::VkBackend, visit: &mut EachObject<'_>) {
        let staged = &self.staged;
        let plan = self.plan(vk);
        let rect = plan.iter().any(|planned| matches!(planned.source, Source::Rect { .. }));
        // A rect stage is made from its partners' SPIR-V: each is translated once for both.
        let kept: Vec<std::cell::OnceCell<CachedCompiled>> = (0..staged.len()).map(|_| Default::default()).collect();
        let translated = |at: usize| {
            let stage = &staged[at];
            let once = || Arc::new(stage.recipe.unpatched(&stage.key));
            if rect { kept[at].get_or_init(once).clone() } else { once() }
        };
        for planned in plan {
            let words = || match planned.source {
                Source::Title(at) => sized(&planned.input, &translated(at)),
                Source::Rect { .. } | Source::MeshVertex(_) => {
                    let spirv = planned_spirv_with(staged, planned.source, &|at| {
                        let compiled = translated(at);
                        objects::Spirv::plain(
                            (*compiled)
                                .as_ref()
                                .map(|c| c.words.clone())
                                .map_err(String::clone),
                        )
                    })
                    .ok()?;
                    let words = spirv.words.as_ref().ok()?;
                    let spirv_key = Some(planned.input.spirv_key(words));
                    Some(StageSize::with_spirv_key(words, spirv_key))
                }
            };
            visit(planned.input.key(), &words);
        }
    }

    fn translations(&self, visit: &mut EachTranslation<'_>) {
        for stage in &self.staged {
            visit(hw_stage_tag(stage.recipe.stage), stage.key, &|| timed_translation(&stage.recipe));
        }
    }
}

#[derive(Default)]
struct OutputMasks {
    channels: OnceLock<Option<[u64; 4]>>,
}

type OutputCell = Arc<OutputMasks>;
static OUTPUTS: std::sync::LazyLock<Mutex<HashMap<[u8; 32], OutputCell>>> = std::sync::LazyLock::new(Default::default);
static OUTPUT_DIR: OnceLock<std::path::PathBuf> = OnceLock::new();
static NEW_OUTPUTS: Mutex<Vec<u8>> = Mutex::new(Vec::new());
static RECODES: std::sync::LazyLock<Mutex<HashMap<[u8; 32], bool>>> = std::sync::LazyLock::new(Default::default);
static NEW_RECODES: Mutex<Vec<u8>> = Mutex::new(Vec::new());
const RECODED: &str = "stage-recodes.bin";
const RECODED_RECORD: usize = 88;
const RECODED_MAGIC: &[u8; 8] = b"PVRECO01";
const MASKS: &str = "stage-masks.bin";
const MASK_RECORD: usize = 112;
const MASK_MAGIC: &[u8; 8] = b"PVMASK02";

pub(super) fn load_outputs(store: &super::object_store::ObjectStore) {
    if !super::object_store::ObjectStore::keeps() {
        return;
    }
    let Some(catalog) = &store.catalog else { return };
    let dir = store.root();
    let (data, writable) = super::first_use::records_in(dir, MASKS, MASK_MAGIC, |body| body.len() / MASK_RECORD * MASK_RECORD);
    let mut outputs = OUTPUTS.lock().unwrap_or_else(|e| e.into_inner());
    for row in data.as_chunks::<MASK_RECORD>().0 {
        if !catalog.accepts(row[64..96].try_into().unwrap())
            || blake3::hash(&row[..96]).as_bytes()[..16] != row[96..]
        {
            continue;
        }
        let key: [u8; 32] = row[..32].try_into().unwrap();
        let mask = std::array::from_fn(|i| u64::from_le_bytes(row[32 + 8 * i..40 + 8 * i].try_into().unwrap()));
        outputs.entry(key).or_insert_with(|| Arc::new(OutputMasks {
            channels: OnceLock::from(Some(mask)),
        }));
    }
    drop(outputs);
    load_recodes(catalog, dir);
    if writable {
        let _ = OUTPUT_DIR.set(dir.to_owned());
    }
}

fn load_recodes(catalog: &super::object_store::catalog::Catalog, dir: &std::path::Path) {
    let (data, _) = super::first_use::records_in(dir, RECODED, RECODED_MAGIC, |body| body.len() / RECODED_RECORD * RECODED_RECORD);
    let mut known = RECODES.lock().unwrap_or_else(|e| e.into_inner());
    for row in data.as_chunks::<RECODED_RECORD>().0 {
        if catalog.accepts(row[32..64].try_into().unwrap()) && blake3::hash(&row[..72]).as_bytes()[..16] == row[72..] {
            known.entry(row[..32].try_into().unwrap()).or_insert(row[64] != 0);
        }
    }
}

fn note_recodes(key: &[u8; 32], proof: &[u8; 32], takes: bool) {
    if OUTPUT_DIR.get().is_none() || !super::object_store::ObjectStore::keeps() {
        return;
    }
    let mut row = [0u8; RECODED_RECORD];
    row[..32].copy_from_slice(key);
    row[32..64].copy_from_slice(proof);
    row[64] = u8::from(takes);
    let hash = blake3::hash(&row[..72]);
    row[72..].copy_from_slice(&hash.as_bytes()[..16]);
    NEW_RECODES.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(&row);
}

pub(super) fn flush_outputs() {
    let Some(dir) = OUTPUT_DIR.get() else { return };
    let files = [(&NEW_OUTPUTS, MASKS, MASK_MAGIC, MASK_RECORD), (&NEW_RECODES, RECODED, RECODED_MAGIC, RECODED_RECORD)];
    for (queue, name, magic, record) in files {
        let bytes = std::mem::take(&mut *queue.lock().unwrap_or_else(|e| e.into_inner()));
        if !bytes.is_empty() && super::object_store::ObjectStore::keeps()
            && !super::first_use::append_fixed(dir, name, magic, record, &bytes)
        {
            queue.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(&bytes);
        }
    }
}

fn output_masks(key: [u8; 32]) -> OutputCell {
    OUTPUTS.lock().unwrap_or_else(|e| e.into_inner()).entry(key).or_default().clone()
}

fn outputs_of(stage: &Linked<'_>) -> Option<[u64; 4]> {
    let key = stage.key;
    let cell = output_masks(key);
    *cell.channels.get_or_init(|| {
        let code = &stage.recipe.code;
        let options = &stage.recipe.options;
        let recording = pengvin_shader::dependencies::Recording::start();
        let mask = match stage.recipe.stage {
            HwStage::Ps if options.target.nvidia_shapes => pengvin_shader::spirv::pixel_io(code, options)?.0,
            HwStage::Ps => pengvin_shader::spirv::pixel_reads(code, options)?,
            _ => pengvin_shader::spirv::written_outputs(code, options)?,
        };
        if OUTPUT_DIR.get().is_some() && super::object_store::ObjectStore::keeps()
            && let Some(catalog) = backend::initialized().and_then(|vk| vk.object_store.catalog.as_ref())
            && let Some(proof) = catalog.retain(&recording.finish())
        {
            let mut row = [0u8; MASK_RECORD];
            row[..32].copy_from_slice(&key);
            for (word, bits) in row[32..64].as_chunks_mut::<8>().0.iter_mut().zip(mask) {
                word.copy_from_slice(&bits.to_le_bytes());
            }
            row[64..96].copy_from_slice(&proof);
            let hash = blake3::hash(&row[..96]);
            row[96..].copy_from_slice(&hash.as_bytes()[..16]);
            NEW_OUTPUTS.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(&row);
        }
        Some(mask)
    })
}

fn link<'a, C: Into<Cow<'a, [u8]>>>(stages: Vec<(HwStage, C, StageInputs)>, state: &FixedState, targets: &Targets) -> Vec<Linked<'a>> {
    let full_coverage = targets.depth != 0 && targets.samples == 1 && !targets.masked && !state.alpha_to_coverage();
    let mut stages: Vec<_> = stages.into_iter()
        .map(|(stage, code, input)| {
            let mut recipe = Recipe::resolve(code, stage, input);
            let opts = &mut recipe.options;
            if full_coverage && stage == HwStage::Ps && opts.target.nvk_ir && opts.target.tunes(6)
                && opts.no_hidden_pixels && !opts.ps_per_sample && opts.ps_z_format == 0
                && opts.db_shader_control & DEPTH_BEFORE_SHADER == 0
            {
                opts.target.nvidia_tuning |= 1 << 23;
            }
            Linked::new(recipe)
        })
        .collect();
    if stages.iter().any(|s| matches!(s.recipe.stage, HwStage::Gs | HwStage::Hs | HwStage::Ls | HwStage::Es)) {
        return stages;
    }
    let Some(at) = stages.iter().position(|s| matches!(s.recipe.stage, HwStage::Vs | HwStage::Ms)) else {
        return stages;
    };
    let pixel = stages.iter().position(|s| s.recipe.stage == HwStage::Ps);
    let reads = pixel.map_or(Some([0; 4]), |i| outputs_of(&stages[i]));
    let producer = &mut stages[at];
    if let Some(reads) = reads && let Some(writes) = outputs_of(producer) {
        producer.link_outputs(reads, writes);
    }
    if stages.len() == 2 && let Some(pixel) = pixel {
        let a = &stages[at].recipe;
        let b = &stages[pixel].recipe;
        if let Some((ms, ps)) = super::native::select_pair(&a.code, &a.options, &b.code, &b.options) {
            stages[at].pair(ms);
            stages[pixel].pair(ps);
        }
    }
    stages
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    Title(usize),
    MeshVertex(usize),
    Rect { vertex: Option<usize>, pixel: Option<usize> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Planned {
    input: StageInput,
    source: Source,
}

impl Planned {
    fn program(&self, programs: &[(HwStage, CodeBlob, StageInputs)]) -> u32 {
        match self.source {
            Source::Title(at) | Source::MeshVertex(at) | Source::Rect { vertex: Some(at), .. } => {
                let pixel = || programs.iter().find(|(stage, ..)| *stage == HwStage::Ps);
                programs.get(at).or_else(pixel).map_or(0, |(_, code, _)| code.program_id())
            }
            Source::Rect { vertex: None, .. } => 0,
        }
    }
}

/// How a stage set meets the console's rect list on this host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rects {
    /// The card draws rect lists, or has no geometry stages and refuses the draw.
    Card,
    /// Our geometry stage makes the rectangles. Every vertex stage is made to feed it as well as the
    /// pixel stage, so one vertex object serves both kinds of draw; `bound` adds the geometry stage.
    Ours { bound: bool },
    Filled,
}

impl Rects {
    fn of(vk: &backend::VkBackend, targets: &Targets) -> Self {
        if vk.rects_through_our_stage() { Rects::Ours { bound: targets.rect } } else { Rects::Card }
    }
}

fn planned_spirv(staged: &Staged<'_>, source: Source) -> Result<CachedSpirv, StageRefusal> {
    planned_spirv_with(staged, source, &|at| cached(&staged[at].recipe, staged[at].key))
}

fn planned_spirv_with(
    staged: &Staged<'_>,
    source: Source,
    translate: &dyn Fn(usize) -> CachedSpirv,
) -> Result<CachedSpirv, StageRefusal> {
    let refused = |at: usize, why: &str| StageRefusal::Translation(staged[at].recipe.stage, why.to_string());
    match source {
        Source::Title(at) => {
            let spirv = translate(at);
            if let Err(why) = &spirv.words {
                return Err(refused(at, why));
            }
            Ok(spirv)
        }
        Source::MeshVertex(at) => {
            let recording = pengvin_shader::dependencies::Recording::start();
            let mesh = &staged[at].recipe;
            let stream = mesh.stream().map_err(|e| refused(at, &e.to_string()))?;
            Ok(objects::Spirv::recorded(stream.vertex(&mesh.options), &recording.finish(), &[]))
        }
        Source::Rect { vertex, pixel } => {
            let mut partners = Vec::with_capacity(2);
            let mut parents = Vec::with_capacity(2);
            for at in [vertex, pixel].into_iter().flatten() {
                let parent = translate(at);
                match &parent.words {
                    Ok(words) => partners.push((hw_stage_to_vk(staged[at].recipe.stage), staged[at].recipe.options.wave64, words.clone())),
                    Err(why) => return Err(refused(at, why)),
                }
                parents.push(parent);
            }
            let recording = pengvin_shader::dependencies::Recording::start();
            let rect = with_rect_stage(partners)
                .map_err(StageRefusal::Rect)?
                .into_iter()
                .find(|(stage, ..)| *stage == VK_SHADER_STAGE_GEOMETRY_BIT)
                .ok_or_else(|| StageRefusal::Rect("no geometry stage was made".into()))?;
            Ok(objects::Spirv::recorded(rect.2, &recording.finish(), &parents))
        }
    }
}

enum StageRefusal {
    Translation(HwStage, String),
    Rect(String),
}

/// A precompile's build of the stages of `plan`: every stage `make` makes is handed to `keep`
/// (which stores them), though another is refused. Each is an object of its own, the one every
/// pipeline with that stage is made of, and the precompile plans one job per stage object
/// (`precompile::adding`): the job planned for another of this pipeline's stages counts on this
/// one's being stored. Failed, with the first refusal, where a stage was refused.
fn precompiled<'a, P: 'a, T>(
    plan: impl IntoIterator<Item = &'a P>,
    mut make: impl FnMut(&P) -> Result<T, Refusal>,
    keep: impl FnOnce(&[T]) -> (Built, Option<Refusal>),
) -> (Built, Option<Refusal>) {
    let mut refused = None;
    let plan = plan.into_iter();
    let mut made = Vec::with_capacity(plan.size_hint().1.unwrap_or_default());
    for planned in plan {
        match make(planned) {
            Ok(stage) => made.push(stage),
            Err(why) => {
                refused.get_or_insert(why);
            }
        }
    }
    let kept = keep(&made);
    match refused {
        // A stage that was not stored says so first: the run is then not one to call complete.
        Some(refusal) if kept.1.is_none() => (Built::Failed, Some(refusal)),
        _ => kept,
    }
}

type MakeStage<'a> = dyn FnMut(&Planned) -> Result<MadeStage, Refusal> + 'a;

/// Bumped when what [`with_rect_stage`] generates for the same two partners changes: the rect
/// stage's object is stored under a key of this and its partners' translation keys, and the
/// generator is not part of what the store's directory is named for (#1701 `D33`).
const RECT_GEOMETRY_VERSION: u32 = 1;

fn rect_stage_key(vertex: Option<&[u8; 32]>, pixel: Option<&[u8; 32]>) -> [u8; 32] {
    let none = [0u8; 32];
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"rect-stage");
    hasher.update(&RECT_GEOMETRY_VERSION.to_le_bytes());
    hasher.update(&objects::rect_translation_key(vertex.unwrap_or(&none), pixel.unwrap_or(&none)));
    *hasher.finalize().as_bytes()
}

pub(crate) fn with_rect_stage(mut stages: Vec<(u32, bool, Vec<u32>)>) -> Result<Vec<(u32, bool, Vec<u32>)>, String> {
    use pengvin_shader::spirv::rect_gs::{pixel_reads, rect_list_gs};
    let words = |bit: u32| stages.iter().find(|(stage, _, _)| *stage == bit).map(|(_, _, words)| words);
    let vs = words(VK_SHADER_STAGE_VERTEX_BIT).ok_or("a rect list with no vertex stage")?;
    let reads = match words(VK_SHADER_STAGE_FRAGMENT_BIT) {
        Some(ps) => pixel_reads(ps).map_err(|e| e.to_string())?,
        None => Default::default(),
    };
    if reads.per_vertex || reads.per_primitive {
        return Err("the pixel stage reads its inputs per vertex or per primitive".into());
    }
    let gs = rect_list_gs(vs, &reads.copy).map_err(|e| e.to_string())?;
    let at = stages.iter().position(|(stage, _, _)| *stage == VK_SHADER_STAGE_FRAGMENT_BIT).unwrap_or(stages.len());
    stages.insert(at, (VK_SHADER_STAGE_GEOMETRY_BIT, false, gs));
    Ok(stages)
}

/// D3D12 `CullMode` (1 none, 2 front, 3 back) as a Vulkan cull mode.
fn vk_cull_mode(cull: u32) -> u32 {
    match cull {
        2 => 1,
        3 => 2,
        _ => 0,
    }
}

/// D3D12 `FrontCounterClockwise` as a Vulkan front face (CCW 0, CW 1).
fn vk_front_face(front_ccw: bool) -> u32 {
    if front_ccw { 0 } else { 1 }
}

fn stage_kind(stage: HwStage) -> StageKind {
    match stage {
        HwStage::Ps => StageKind::Pixel,
        HwStage::Cs => StageKind::Compute,
        HwStage::Vs | HwStage::Ls | HwStage::Es => StageKind::Vertex,
        HwStage::Hs | HwStage::Gs => StageKind::Geometry,
        HwStage::Ms => StageKind::Mesh,
        HwStage::As => StageKind::Amplification,
    }
}

fn mesh_batch_supported(stages: &Stages, shared: bool) -> bool {
    if !super::SHADOW_BATCH.load(Ordering::Relaxed) {
        return false;
    }
    let Some(vk) = backend::get() else { return false };
    if vk.mesh_via_compute() || vk.fns.cmd_draw_mesh_tasks_indirect2.is_none() || !vk.ctx.mesh_grid_limits {
        return false;
    }
    mesh_batch_allowed(
        stages,
        vk.ctx.driver_id,
        vk.host_gfx,
        vk.ctx.host().card,
        shared && vk.ctx.mesh_multi_draw,
        |code, ms| {
            let mut opts = backend::shader_options(code, HwStage::Ms, ms);
            opts.mesh_rows = true;
            pengvin_shader::lane::joins_draws(code, &opts)
        },
        |code, ms, pixel| {
            pengvin_shader::spirv::mesh_grid_supported(code, &backend::shader_options(code, HwStage::Ms, ms))
                && pixel.is_none_or(|(frag, ps)| {
                    pengvin_shader::spirv::mesh_grid_pixel_supported(frag, &backend::shader_options(frag, HwStage::Ps, ps))
                })
        },
    )
}

fn mesh_batch_allowed(
    stages: &Stages,
    driver_id: u32,
    host_gfx: pengvin_shader::HostGfx,
    card: crate::vk::host::Card,
    shared_multi_draw: bool,
    joins: impl FnOnce(&[u8], &StageInputs) -> bool,
    grid: impl FnOnce(&[u8], &StageInputs, Option<(&[u8], &StageInputs)>) -> bool,
) -> bool {
    use crate::vk::host::{MenuFacts, MeshBatches, driver_mesh_batches};
    use pengvin_shader::HostGfx::{Gfx10_1, Gfx10_3, Gfx11, Gfx12};
    match driver_mesh_batches(driver_id) {
        MeshBatches::Never => return false,
        MeshBatches::Lanes => {
            let [(HwStage::Ms, code, ms)] = stages.as_slice() else { return false };
            return joins(code, ms);
        }
        MeshBatches::Grid => {}
    }
    let supported = match host_gfx {
        Gfx10_1 => false,
        Gfx10_3 => MenuFacts::discrete_rdna2(card.device),
        Gfx11 => MenuFacts::rdna3(card.vendor, card.device),
        Gfx12 => true,
    };
    if !supported {
        return false;
    }
    match stages.as_slice() {
        [(HwStage::Ms, code, ms)] => grid(code, ms, None),
        [(HwStage::Ms, code, ms), (HwStage::Ps, frag, ps)]
        | [(HwStage::Ps, frag, ps), (HwStage::Ms, code, ms)] if shared_multi_draw && matches!(host_gfx, Gfx10_3 | Gfx11) => {
            grid(code, ms, Some((frag, ps)))
        }
        _ => false,
    }
}

fn graphics_user_layout(stages: &mut Stages) -> bool {
    let shared = match stages.as_slice() {
        [(HwStage::Ms, _, ms), (HwStage::Ps, _, ps)] | [(HwStage::Ps, _, ps), (HwStage::Ms, _, ms)] => {
            let host = backend::shader_target();
            ms.user_sgprs == ps.user_sgprs && ms.user_sgprs < 32 && !host.mesh_via_compute && !host.nvk_ir
        }
        _ => false,
    };
    for (stage, _, opts) in stages.iter_mut() {
        opts.user_sgpr_base = if *stage == HwStage::Ps && !shared { 32 } else { 0 };
    }
    if mesh_batch_supported(stages, shared)
        && let Some((_, _, ms)) = stages.iter_mut().find(|(stage, _, _)| *stage == HwStage::Ms)
    {
        ms.mesh_rows = true;
    }
    shared
}

fn build_graphics_pso(
    mut programs: Vec<(HwStage, Vec<u8>, StageInputs)>,
    state: FixedState,
    compact: bool,
) -> Result<PipelineState, String> {
    let mut users = InlineStageUsers::default();
    let shared = graphics_user_layout(&mut programs);
    let mut is_mesh = false;
    let mut wave32 = false;
    let mut draw_offsets = [0; 2];
    let parameterize = shared && {
        let target = backend::shader_target();
        target.nvidia_shapes && target.quad_mask_word
    };
    for (stage, code, opts) in &mut programs {
        if *stage == HwStage::Ps {
            super::binoculars::apply(code);
        }
        if parameterize && *stage == HwStage::Ps {
            opts.pixel_offsets = pengvin_shader::spirv::PixelOffsets::for_program(code);
            draw_offsets[0] = opts.pixel_offsets.map_or(0, |offsets| offsets.word);
        }
        if parameterize && *stage == HwStage::Ms {
            opts.mesh_offset = pengvin_shader::spirv::MeshOffset::for_program(code);
            draw_offsets[1] = opts.mesh_offset.map_or(0, |offset| offset.bytes);
        }
        opts.vertex_buffer_extents = *stage == HwStage::Vs && opts.user_sgprs >= 2;
        if *stage == HwStage::Ms {
            is_mesh = true;
        }
        if !opts.wave64 {
            wave32 = true;
        }
        if !shared || *stage != HwStage::Ps {
            users.try_push(StageUser {
                kind: stage_kind(*stage),
                sgprs: opts.user_sgprs.min(32),
            })?;
        }
    }
    let programs: GraphicsPrograms = programs
        .into_iter()
        .map(|(stage, code, opts)| (stage, CodeBlob::new(code, compact), opts))
        .collect();
    let state = if compact {
        FixedStateRef::intern(state)
    } else {
        FixedStateRef::raw(state)
    };
    let template = GraphicsTemplate::new(draw_offsets, Arc::default(), programs, state);
    Ok(PipelineState::graphics(template, users, is_mesh, wave32, None))
}

type Stages = Vec<(HwStage, Vec<u8>, StageInputs)>;

fn graphics_from_containers(
    containers: [Option<&[u8]>; 6],
    layout: &[InputElement],
    state: FixedState,
    for_title: bool,
) -> Result<PipelineState, String> {
    build_graphics_pso(container_stages(containers, layout, for_title)?, state, for_title)
}

fn container_stages(
    containers: [Option<&[u8]>; 6],
    layout: &[InputElement],
    for_title: bool,
) -> Result<Stages, String> {
    use crate::frame::{UrgentWork, benchmark_urgent_work};

    let mut stages = Vec::new();
    let (mut mesh, mut pixel, mut vertex) = (None, None, None);
    let slot_prefs: [(usize, &[HwStage]); 6] = [
        (0, &[HwStage::Vs, HwStage::Es, HwStage::Gs]),
        (1, &[HwStage::Ps]),
        (2, &[HwStage::Gs, HwStage::Es, HwStage::Vs]),
        (3, &[HwStage::Hs, HwStage::Ls]),
        (4, &[HwStage::Gs]),
        (5, &[HwStage::Ms, HwStage::Gs]),
    ];
    for (idx, prefs) in slot_prefs {
        if let Some(bytes) = containers[idx] {
            let progs = container_programs(bytes)?;
            if let Some(p) = pick(&progs, prefs) {
                let opts = StageInputs::for_pipeline(&p);
                let mut code = p.patched_code();
                let stage = p.stage;
                if stage == HwStage::Vs && !layout.is_empty() {
                    let container = Container::parse(bytes).map_err(|e| e.to_string())?;
                    if let Some(linked) = pengvin_shader::linkage::vertex_fetch_link(&container, &p, layout).map_err(|e| e.to_string())? {
                        if for_title {
                            benchmark_urgent_work(UrgentWork::Link);
                        }
                        static TOLD: AtomicBool = AtomicBool::new(false);
                        if !TOLD.swap(true, Ordering::Relaxed) {
                            tracing::info!(elements = layout.len(), "a vertex shader's out-of-line fetch is linked from the pipeline's input layout (#35)");
                        }
                        code = linked;
                    }
                }
                match stage {
                    HwStage::Vs => vertex = Some((p.clone(), bytes)),
                    HwStage::Ms => mesh = Some((stages.len(), p, bytes)),
                    HwStage::Ps => pixel = Some((stages.len(), p, bytes)),
                    _ => {}
                }
                stages.push((stage, code, opts));
            }
        }
    }
    if stages.is_empty() {
        return Err("graphics PSO has no extractable shader stages".into());
    }
    if let (Some((vertex, vertex_bytes)), Some((ps, pixel, pixel_bytes))) = (&vertex, &pixel) {
        let vertex_container = pengvin_shader::Container::parse(vertex_bytes).map_err(|e| e.to_string())?;
        let pixel_container = pengvin_shader::Container::parse(pixel_bytes).map_err(|e| e.to_string())?;
        if let Some(cntl) = pengvin_shader::linkage::vertex_pixel_link(&vertex_container, vertex, &pixel_container, pixel).map_err(|e| e.to_string())? {
            if for_title {
                benchmark_urgent_work(UrgentWork::Link);
            }
            stages[*ps].2.ps_input_cntl = cntl;
        }
    }
    if let (Some((ms, mesh, mesh_bytes)), Some((ps, pixel, pixel_bytes))) = (mesh, pixel) {
        let mesh_container = pengvin_shader::Container::parse(mesh_bytes).map_err(|e| e.to_string())?;
        let pixel_container = pengvin_shader::Container::parse(pixel_bytes).map_err(|e| e.to_string())?;
        if let Some(link) = pengvin_shader::linkage::mesh_pixel_link(&mesh_container, &mesh, &pixel_container, &pixel).map_err(|e| e.to_string())? {
            if for_title {
                benchmark_urgent_work(UrgentWork::Link);
            }
            stages[ms].2.ps_input_cntl = link.input_cntl.clone();
            stages[ms].2.ps_in_control = link.in_control;
            stages[ms].2.vs_out_config = link.vs_out_config;
            stages[ps].1 = link.pixel_code;
            stages[ps].2.ps_input_cntl = link.input_cntl;
            stages[ps].2.ps_in_control = link.in_control;
        }
    }
    Ok(stages)
}

fn plain_graphics<'a>(
    desc: *const u8,
    stage: impl Fn(usize) -> Option<&'a [u8]>,
    layout: Option<Vec<u8>>,
    for_title: bool,
) -> Result<PipelineState, String> {
    let [vs, ps, ds, hs, gs] = PLAIN_GRAPHICS_STAGES.map(stage);
    let layout = layout.as_deref().and_then(input_layout).unwrap_or_default();
    graphics_from_containers([vs, ps, ds, hs, gs, None], &layout, FixedState::from_plain(desc), for_title)
}

pub(crate) fn plain_compute(container: &[u8], compact: bool) -> Result<PipelineState, String> {
    let progs = container_programs(container)?;
    let cs = pick(&progs, &[HwStage::Cs]).ok_or_else(|| "missing CS stage".to_string())?;
    Ok(build_compute_pso(cs, compact))
}

pub(crate) extern "win64" fn create_graphics(
    _: This,
    desc: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if desc.is_null() {
        return E_INVALIDARG;
    }
    let stage = |at: usize| bytecode_slice(unsafe { desc.add(at).cast::<Bytecode>().read_unaligned() });
    let layout = layout_bytes(unsafe { desc.add(PLAIN_GRAPHICS_LAYOUT) });
    match plain_graphics(desc, stage, layout.clone(), true) {
        Ok(mut pso) => {
            let bytes = unsafe { std::slice::from_raw_parts(desc, PLAIN_GRAPHICS_DESC) };
            let layout: Vec<_> = layout.map(|l| (PLAIN_GRAPHICS_LAYOUT, l)).into_iter().collect();
            pso.source = Some(super::first_use::Origin::recorded(
                super::first_use::PLAIN_GRAPHICS,
                origin_payload(bytes, &PLAIN_GRAPHICS_STAGES, &PLAIN_GRAPHICS_POINTERS, &layout),
            ));
            hand_out(pso, iid, out)
        }
        Err(why) => {
            tracing::warn!(%why, "CreateGraphicsPipelineState failed");
            E_INVALIDARG
        }
    }
}

pub(crate) extern "win64" fn create_compute(
    _: This,
    desc: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if desc.is_null() {
        return E_INVALIDARG;
    }
    let Some(container) = bytecode_slice(unsafe { desc.add(PLAIN_COMPUTE_STAGE).cast::<Bytecode>().read_unaligned() })
    else {
        return E_INVALIDARG;
    };
    match plain_compute(container, true) {
        Ok(mut pso) => {
            let bytes = unsafe { std::slice::from_raw_parts(desc, PLAIN_COMPUTE_DESC) };
            pso.root_flags = crate::root::flags(unsafe { desc.cast::<This>().read_unaligned() });
            pso.record_source(super::first_use::Origin::recorded(
                super::first_use::PLAIN_COMPUTE,
                origin_payload(bytes, &[PLAIN_COMPUTE_STAGE], &PLAIN_COMPUTE_POINTERS, &[]),
            ));
            hand_out(pso, iid, out)
        }
        Err(why) => {
            tracing::warn!(%why, "CreateComputePipelineState failed");
            E_INVALIDARG
        }
    }
}

pub(crate) extern "win64" fn create_compute_x(
    this: This,
    desc: *const u8,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

pub(super) fn stream_subobject_layout(kind: u32) -> Option<(usize, Option<usize>)> {
    let stage = |slot| Some((24, Some(slot)));
    match kind {
        1 => stage(0),
        2 => stage(1),
        3 => stage(2),
        4 => stage(3),
        5 => stage(4),
        6 => stage(6),
        23 => stage(7),
        24 => stage(5),
        0 | 17 | 28 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 | 25 => Some((40, None)),
        8 => Some((336, None)),
        10 | 101 | 102 => Some((48, None)),
        11 => Some((56, None)),
        21 | 27 | 100 => Some((64, None)),
        22 | 26 | 29 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

fn stream_pointers(kind: u32) -> &'static [usize] {
    match kind {
        0..=6 | 12 | 19 | 23 | 24 => &[8],
        7 => &[8, 24],
        22 => &[16],
        _ => &[],
    }
}

const PLAIN_GRAPHICS_DESC: usize = 0x290;
const PLAIN_GRAPHICS_STAGES: [usize; 5] = [0x08, 0x18, 0x28, 0x38, 0x48];
const PLAIN_GRAPHICS_POINTERS: [usize; 5] = [0x00, 0x58, 0x68, 0x228, 0x278];
const PLAIN_COMPUTE_DESC: usize = 0x38;
const PLAIN_COMPUTE_STAGE: usize = 0x08;
const PLAIN_COMPUTE_POINTERS: [usize; 2] = [0x00, 0x20];

fn stream_origin(stream: &[u8]) -> Vec<u8> {
    let (mut bytecodes, mut pointers, mut layouts) = (Vec::new(), Vec::new(), Vec::new());
    let mut at = 0;
    while at + 8 <= stream.len() {
        let kind = u32_at(stream, at);
        let Some((size, slot)) = stream_subobject_layout(kind).filter(|&(size, _)| at + size <= stream.len()) else {
            break;
        };
        if slot.is_some() {
            bytecodes.push(at + 8);
        }
        if kind == INPUT_LAYOUT_SUBOBJECT
            && let Some(layout) = layout_bytes(unsafe { stream.as_ptr().add(at + 8) })
        {
            layouts.push((at + 8, layout));
        }
        pointers.extend(stream_pointers(kind).iter().map(|p| at + p));
        at += size;
    }
    origin_payload(stream, &bytecodes, &pointers, &layouts)
}

fn origin_payload(desc: &[u8], bytecodes: &[usize], pointers: &[usize], layouts: &[(usize, Vec<u8>)]) -> Vec<u8> {
    let mut pieces = Vec::new();
    let mut normal = desc.to_vec();
    for &at in bytecodes {
        if let Some(code) = bytecode_slice(unsafe { desc.as_ptr().add(at).cast::<Bytecode>().read_unaligned() }) {
            pieces.push((at, code));
        }
    }
    pieces.extend(layouts.iter().map(|(at, layout)| (*at, layout.as_slice())));
    for &at in bytecodes.iter().chain(pointers) {
        normal[at..at + 8].fill(0);
    }
    let desc = normal;
    let mut out = Vec::with_capacity(8 + desc.len() + pieces.iter().map(|(_, c)| 8 + c.len()).sum::<usize>());
    out.extend_from_slice(&(desc.len() as u32).to_le_bytes());
    out.extend_from_slice(&desc);
    out.extend_from_slice(&(pieces.len() as u32).to_le_bytes());
    for (at, code) in pieces {
        out.extend_from_slice(&(at as u32).to_le_bytes());
        out.extend_from_slice(&(code.len() as u32).to_le_bytes());
        out.extend_from_slice(code);
    }
    out
}

fn origin_pieces(payload: &[u8]) -> Option<(&[u8], HashMap<usize, &[u8]>)> {
    let len = |at: usize| Some(u32::from_le_bytes(payload.get(at..at + 4)?.try_into().ok()?) as usize);
    let desc_len = len(0)?;
    let desc = payload.get(4..4 + desc_len)?;
    let mut at = 4 + desc_len;
    let count = len(at)?;
    at += 4;
    let mut pieces = HashMap::with_capacity(count);
    for _ in 0..count {
        let (word, size) = (len(at)?, len(at + 4)?);
        pieces.insert(word, payload.get(at + 8..at + 8 + size)?);
        at += 8 + size;
    }
    (at == payload.len()).then_some((desc, pieces))
}

pub(crate) fn recorded_compute_container(payload: &[u8]) -> Option<&[u8]> {
    let (_, pieces) = origin_pieces(payload)?;
    pieces.get(&PLAIN_COMPUTE_STAGE).copied()
}

pub(crate) fn recorded_source_hashes(payload: &[u8]) -> Option<(Vec<[u8; 16]>, usize)> {
    let (_, pieces) = origin_pieces(payload)?;
    let (mut hashes, mut other) = (Vec::new(), 0);
    for bytes in pieces.values() {
        let hash = Container::parse(bytes)
            .ok()
            .and_then(|c| c.part(FourCC(*b"HASH")).and_then(|p| p.data.get(4..20)).and_then(|h| <[u8; 16]>::try_from(h).ok()));
        match hash {
            Some(h) => hashes.push(h),
            None => other += 1,
        }
    }
    Some((hashes, other))
}

pub(crate) fn recorded_unhashed_shaders(payload: &[u8]) -> usize {
    let Some((_, pieces)) = origin_pieces(payload) else { return 0 };
    pieces
        .values()
        .filter(|bytes| bytes.starts_with(b"DXBC"))
        .filter(|bytes| Container::parse(bytes).ok().and_then(|c| c.part(FourCC(*b"HASH")).and_then(|p| p.data.get(4..20)).map(|_| ())).is_none())
        .count()
}

pub(crate) fn replay_recorded(kind: u8, payload: &[u8]) -> Result<PipelineState, String> {
    let (desc, pieces) = origin_pieces(payload).ok_or("a malformed journaled pipeline")?;
    match kind {
        super::first_use::STREAM => {
            let stream = parse_stream(desc, |at| pieces.get(&at).copied(), |at| pieces.get(&at).map(|l| l.to_vec()))?;
            stream_pso(&stream, false).and_then(|made| stream_state(made, false))
        }
        super::first_use::PLAIN_GRAPHICS if desc.len() == PLAIN_GRAPHICS_DESC => {
            let layout = pieces.get(&PLAIN_GRAPHICS_LAYOUT).map(|l| l.to_vec());
            plain_graphics(desc.as_ptr(), |at| pieces.get(&at).copied(), layout, false)
        }
        super::first_use::PLAIN_COMPUTE => {
            plain_compute(pieces.get(&PLAIN_COMPUTE_STAGE).copied().ok_or("no compute shader")?, false)
        }
        other => Err(format!("a journaled pipeline of kind {other}")),
    }
}

/// D31: the pipeline a stream would make from `entry`'s state with its stages taken from the
/// archive's shader files (`containers` by stream slot 0 VS .. 5 MS) and the input `layout`, the
/// way [`create_stream`] makes it.
pub(crate) fn from_containers(entry: &PipelineState, containers: [Option<&[u8]>; 6], layout: &[InputElement]) -> Result<PipelineState, String> {
    let t = entry.graphics_template().ok_or("an entry without graphics state")?;
    graphics_from_files(containers, layout, (*t.state).clone())
}

/// NVK has no code for a vertex shader whose out-of-line fetch `layout` does not link, so the
/// precompile makes the other stages without it.
fn graphics_from_files(containers: [Option<&[u8]>; 6], layout: &[InputElement], state: FixedState) -> Result<PipelineState, String> {
    let mut stages = container_stages(containers, layout, false)?;
    if backend::shader_target().nvk_ir {
        stages.retain(|(stage, code, _)| *stage != HwStage::Vs || !calls_its_fetch(code));
    }
    build_graphics_pso(stages, state, false)
}

/// The vertex program of a shader file, where it calls its attribute fetch out of line.
fn swappc_vertex(file: &[u8]) -> Option<NativeProgram> {
    let vs = pick(&container_programs(file).ok()?, &[HwStage::Vs])?;
    calls_its_fetch(&vs.patched()).then_some(vs)
}

fn calls_its_fetch(code: &[u8]) -> bool {
    pengvin_shader::gfx10::decode(code).is_ok_and(|insts| insts.iter().filter(|i| i.name() == Some("s_swappc_b64")).count() == 1)
}

/// Whether `file` is a vertex shader that calls its fetch out of line, so that its input layout is
/// part of the stage object made from it.
pub(crate) fn fetches_out_of_line(file: &[u8]) -> bool {
    swappc_vertex(file).is_some()
}

/// D31: whether `declared` gives the vertex shader `file` each input it reads as the layout
/// `recovered` by [`file_layouts`] does ([`pengvin_shader::linkage::declares_what_is_read`]).
pub(crate) fn declares_what_is_read(file: &[u8], recovered: &[InputElement], declared: &[InputElement]) -> bool {
    let (Some(vs), Ok(container)) = (swappc_vertex(file), Container::parse(file)) else { return false };
    pengvin_shader::linkage::declares_what_is_read(&container, &vs, recovered, declared).unwrap_or(false)
}

/// D31: per vertex shader file (by source hash) that calls its fetch out of line, the input layout
/// the archive's own pipelines with that file were compiled against, as their inline fetch reads
/// it ([`pengvin_shader::linkage::fetch_layout`]). A stream description naming the file links
/// its fetch from its layout (#35), so a pipeline made from the file with this layout makes the
/// vertex stage object such a stream makes, where the title's layout is the one the archive's
/// pipelines were compiled against.
pub(crate) fn file_layouts(
    db: &super::shipped::Shipped,
    files: &HashMap<[u8; 16], Vec<u8>>,
    threads: usize,
) -> Result<HashMap<[u8; 16], Vec<InputElement>>, String> {
    use pengvin_shader::linkage::{FetchRead, fetch_layout, inline_fetch};
    let swappc: HashMap<[u8; 16], NativeProgram> =
        files.iter().filter_map(|(h, f)| swappc_vertex(f).map(|vs| (*h, vs))).collect();
    let entries: Vec<usize> = (0..db.graphics_count()).collect();
    let per = entries.len().div_ceil(threads.max(1)).max(1);
    let read = |k: usize| -> Option<([u8; 16], Option<Vec<FetchRead>>)> {
        let g = db.graphics(k).ok().filter(|g| !g.other_stages && g.primitive.is_none())?;
        let hash = super::shipped::source_hash(g.vertex?.1).filter(|h| swappc.contains_key(h))?;
        let code = native_graphics_state(&g).and_then(|e| stage_codes(&e).into_iter().find(|(s, _)| s == "Vs").map(|(_, c)| c));
        Some((hash, code.and_then(|c| inline_fetch(&c).ok().flatten())))
    };
    let found: Vec<([u8; 16], Option<Vec<FetchRead>>)> = std::thread::scope(|scope| {
        let parts: Vec<_> = entries.chunks(per).map(|chunk| scope.spawn(move || chunk.iter().filter_map(|&k| read(k)).collect::<Vec<_>>())).collect();
        super::shipped::collect_chunks(parts)
    })?;
    // Every pipeline of a file has to read cleanly; one that does not leaves the file out.
    let mut reads: HashMap<[u8; 16], Option<Vec<FetchRead>>> = HashMap::new();
    for (hash, r) in found {
        let all = reads.entry(hash).or_insert_with(|| Some(Vec::new()));
        match (all.as_mut(), r) {
            (Some(all), Some(r)) => all.extend(r),
            _ => *all = None,
        }
    }
    Ok(reads
        .into_iter()
        .filter_map(|(hash, r)| {
            let container = Container::parse(&files[&hash]).ok()?;
            let layout = fetch_layout(&container, &swappc[&hash], &r?).ok().flatten()?;
            Some((hash, layout))
        })
        .collect())
}

/// D31: a pipeline from shader files alone (`containers` by stream slot), with no entry to take
/// state from: default state, input `layout`, and colour targets `rtv` (DXGI formats; their
/// count is the highest non-zero slot + 1). Only its stage objects are wanted from it: they
/// depend on the code, the stages' link, the layout an out-of-line fetch links from and each
/// written target's format class, not on the rest of the state.
pub(crate) fn from_files_alone(containers: [Option<&[u8]>; 6], rtv: [u32; 8], layout: &[InputElement]) -> Result<PipelineState, String> {
    let s = FixedState {
        rtv_count: rtv.iter().rposition(|&f| f != 0).map_or(0, |k| k as u32 + 1),
        rtv_formats: rtv,
        ..FixedState::default()
    };
    graphics_from_files(containers, layout, s)
}

/// D31: `pso` drawn into its first colour target alone with dual-source blending (the pixel
/// stage's second output blends into the first target), the way a title pipeline whose pixel
/// shader writes targets 0 and 1 may be made: the pixel stage's key takes the blend
/// ([`FixedState::dual_source`]). None without graphics state or a first colour target.
pub(crate) fn dual_sourced(pso: &PipelineState) -> Option<PipelineState> {
    let t = pso.graphics_template()?;
    let s = dual_source_state(&t.state)?;
    Some(pso.derive(t, FixedStateRef::raw(s), 0))
}

/// [`dual_sourced`]'s state: `state` with its first colour target alone, blended ONE × source +
/// SRC1_COLOR × destination.
fn dual_source_state(state: &FixedState) -> Option<FixedState> {
    const ONE: u32 = 2;
    const SRC1_COLOR: u32 = 16;
    let mut s = state.clone();
    // Blending is for a float-class target alone ([`blend_enabled`]): into another, the state
    // set below would key no dual-source pixel stage, and the pipeline would be the plain one.
    if !blend_enabled(1, backend::dxgi_to_vk_format(s.rtv_formats[0])) {
        return None;
    }
    s.rtv_count = 1;
    s.rtv_formats[1..].fill(0);
    for (at, v) in [(8, 1), (16, ONE), (20, SRC1_COLOR)] {
        s.blend[at..at + 4].copy_from_slice(&u32::to_le_bytes(v));
    }
    Some(s)
}

/// Whether a draw under a quad mask makes other pixel stage objects on this host (see
/// [`Targets::masked`]).
pub(crate) fn masked_differs() -> bool {
    backend::shader_target().quad_mask_word
}

/// The stream slot a shader file's native program goes in for a graphics pipeline: 1 pixel, 5
/// mesh, 0 vertex; None for other files (compute, hull, domain, unreadable).
pub(crate) fn file_slot(bytes: &[u8]) -> Option<usize> {
    let programs = container_programs(bytes).ok()?;
    [(1, HwStage::Ps), (5, HwStage::Ms), (0, HwStage::Vs)].into_iter().find(|(_, s)| programs.iter().any(|p| p.stage == *s)).map(|(slot, _)| slot)
}

/// The colour targets a pixel shader file declares in its output signature (`OSG1`), one DXGI
/// format per `SV_Target` slot that stands for its component type's class: float 28
/// (R8G8B8A8_UNORM), uint 30, sint 32. Zero where no slot is declared. None where a target's
/// component type is none of the three: its class is then not known, and is not guessed.
pub(crate) fn declared_outputs(pixel: &[u8]) -> Option<[u32; 8]> {
    let mut out = [0u32; 8];
    let Some(sig) = Container::parse(pixel).ok().and_then(|c| c.part(FourCC(*b"OSG1")).map(|p| p.data)) else { return Some(out) };
    let (count, start) = (u32_at(sig, 0) as usize, u32_at(sig, 4) as usize);
    for k in 0..count.min(64) {
        let Some(row) = sig.get(start + 32 * k..start + 32 * (k + 1)) else { break };
        let name = sig.get(u32_at(row, 4) as usize..).and_then(|s| s.split(|&b| b == 0).next()).unwrap_or_default();
        let index = u32_at(row, 8) as usize;
        if !name.eq_ignore_ascii_case(b"SV_Target") || index >= 8 {
            continue;
        }
        // D3D_REGISTER_COMPONENT_TYPE: 1 UINT32, 2 SINT32, 3 FLOAT32.
        out[index] = match u32_at(row, 16) {
            1 => 30,
            2 => 32,
            3 => 28,
            _ => return None,
        };
    }
    Some(out)
}

/// The targets a graphics pipeline declares, as a precompile builds a shipped entry for.
pub(crate) fn declared(pso: &PipelineState) -> Option<Targets> {
    declared_targets(&pso.graphics_template()?.state, pso.mesh)
}

pub(crate) fn stage_keys(pso: &PipelineState, targets: &Targets) -> Vec<(u32, bool, [u8; 32])> {
    let Some(t) = pso.graphics_template() else { return Vec::new() };
    let staging = t.staging(targets);
    let mut out: Vec<_> = match backend::initialized() {
        Some(vk) if vk.ctx.properties.vendor_id == pengvin_core::gpu::NVIDIA => staging.plan(vk).into_iter().map(|stage| {
            let wave64 = match stage.source {
                Source::Title(at) => staging.staged[at].recipe.options.wave64,
                Source::MeshVertex(_) | Source::Rect { .. } => false,
            };
            (stage.input.stage, wave64, stage.input.key())
        }).collect(),
        _ => staging.staged.iter().map(Linked::descriptor).collect(),
    };
    out.sort_unstable();
    out.dedup();
    out
}

/// Each stage of a pipeline: its hardware stage and the native code it runs.
pub(crate) fn stage_codes(pso: &PipelineState) -> Vec<(String, Vec<u8>)> {
    match &pso.kind {
        PipelineKind::Graphics(g) => {
            g.programs.iter().map(|(stage, code, _)| (format!("{stage:?}"), code.bytes().into_owned())).collect()
        }
        PipelineKind::Compute(c) => vec![(format!("{:?}", c.program.stage), c.program.code.bytes().into_owned())],
        PipelineKind::StateObject => Vec::new(),
    }
}

pub(crate) fn replay_derived(base: &PipelineState, patches: &[u8]) -> Result<PipelineState, String> {
    let template = base.graphics_template().ok_or("derived from a pipeline without graphics state")?;
    if !patches.len().is_multiple_of(DERIVED_PATCH) {
        return Err(format!("{} bytes of patches", patches.len()));
    }
    let (state, new_parts) = derived_state(&template.state, patches).map_err(|part| format!("unknown patch part {part}"))?;
    Ok(base.derive(template, FixedStateRef::raw(state), new_parts))
}

struct Stream<'a> {
    containers: [Option<&'a [u8]>; 8],
    state: FixedState,
    layout: Vec<InputElement>,
}

fn parse_stream<'a>(
    stream: &[u8],
    bytecode: impl Fn(usize) -> Option<&'a [u8]>,
    layout: impl Fn(usize) -> Option<Vec<u8>>,
) -> Result<Stream<'a>, String> {
    let mut containers = [None; 8];
    let mut elements = Vec::new();
    let mut state = FixedState::default();
    let mut at = 0;
    while at + 8 <= stream.len() {
        let kind = u32_at(stream, at);
        let (size, slot) =
            stream_subobject_layout(kind).ok_or_else(|| format!("unknown subobject kind {kind}"))?;
        if at + size > stream.len() {
            return Err(format!(
                "subobject kind {kind} at {at} runs past the stream's {} bytes",
                stream.len()
            ));
        }
        if let Some(slot) = slot {
            containers[slot] = bytecode(at + 8);
        }
        if kind == INPUT_LAYOUT_SUBOBJECT {
            elements = layout(at + 8).as_deref().and_then(input_layout).unwrap_or_default();
        }
        unsafe { state.read_stream_subobject(kind, stream.as_ptr().add(at)) };
        at += size;
    }
    Ok(Stream { containers, state, layout: elements })
}

const INPUT_LAYOUT_SUBOBJECT: u32 = 12;
const PLAIN_GRAPHICS_LAYOUT: usize = 0x228;

fn layout_bytes(at: *const u8) -> Option<Vec<u8>> {
    // SAFETY: the title's description, valid for the call that creates the pipeline.
    unsafe {
        let elements = at.cast::<*const u8>().read_unaligned();
        let count = at.add(8).cast::<u32>().read_unaligned();
        if elements.is_null() || count == 0 || count > 32 {
            return None;
        }
        let mut out = count.to_le_bytes().to_vec();
        for k in 0..count as usize {
            let e = elements.add(32 * k);
            let name = e.cast::<*const std::ffi::c_char>().read_unaligned();
            if name.is_null() {
                return None;
            }
            for field in 0..6 {
                out.extend_from_slice(&e.add(8 + 4 * field).cast::<u32>().read_unaligned().to_le_bytes());
            }
            let name = std::ffi::CStr::from_ptr(name).to_bytes();
            out.extend_from_slice(&(name.len() as u32).to_le_bytes());
            out.extend_from_slice(name);
        }
        Some(out)
    }
}

fn input_layout(mut rest: &[u8]) -> Option<Vec<InputElement>> {
    fn take<'a>(rest: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
        let (head, tail) = rest.split_at_checked(n)?;
        *rest = tail;
        Some(head)
    }
    let word = |rest: &mut &[u8]| Some(u32::from_le_bytes(take(rest, 4)?.try_into().ok()?));
    let count = word(&mut rest)?;
    let mut elements = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let [index, format, slot, offset, class, step] = [(); 6].map(|()| word(&mut rest));
        let len = word(&mut rest)? as usize;
        elements.push(InputElement {
            name: take(&mut rest, len)?.to_vec(),
            index: index?,
            format: format?,
            slot: slot?,
            offset: offset?,
            per_instance: class? == 1,
            step: step?,
        });
    }
    rest.is_empty().then_some(elements)
}

#[expect(clippy::large_enum_variant, reason = "one is made and matched at once, never stored")]
enum StreamPso {
    Compute(NativeProgram),
    Graphics(Stages, FixedState),
}

fn stream_state(made: StreamPso, compact: bool) -> Result<PipelineState, String> {
    match made {
        StreamPso::Compute(cs) => Ok(build_compute_pso(cs, compact)),
        StreamPso::Graphics(stages, state) => build_graphics_pso(stages, state, compact),
    }
}

fn stream_pso(stream: &Stream, for_title: bool) -> Result<StreamPso, String> {
    if let Some(cs) = stream.containers[6] {
        let programs = container_programs(cs)?;
        return pick(&programs, &[HwStage::Cs])
            .map(StreamPso::Compute)
            .ok_or_else(|| "missing CS in stream".to_string());
    }
    let mut stages = container_stages(std::array::from_fn(|k| stream.containers[k]), &stream.layout, for_title)?;
    if let Some(task) = stream.containers[7] {
        let programs = container_programs(task)?;
        let task = pick(&programs, &[HwStage::As])
            .ok_or_else(|| "the amplification shader's container holds no amplification program".to_string())?;
        let opts = StageInputs::for_pipeline(&task);
        let mesh = stages
            .iter_mut()
            .find(|(stage, ..)| *stage == HwStage::Ms)
            .ok_or_else(|| "an amplification shader without a mesh shader".to_string())?;
        mesh.2.payload_bytes = opts.payload_bytes;
        stages.insert(0, (HwStage::As, task.patched_code(), opts));
    }
    Ok(StreamPso::Graphics(stages, stream.state.clone()))
}

pub(crate) extern "win64" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let bytes = unsafe { std::slice::from_raw_parts(desc.stream, desc.size) };
    let made = parse_stream(
        bytes,
        |at| bytecode_slice(unsafe { bytes.as_ptr().add(at).cast::<Bytecode>().read_unaligned() }),
        |at| layout_bytes(unsafe { bytes.as_ptr().add(at) }),
    )
    .and_then(|stream| stream_pso(&stream, true));
    match made.and_then(|made| stream_state(made, true)) {
        Ok(mut pso) => {
            pso.record_source(super::first_use::Origin::recorded(super::first_use::STREAM, stream_origin(bytes)));
            hand_out(pso, iid, out)
        }
        Err(why) => {
            tracing::warn!(%why, "CreatePipelineState failed");
            E_INVALIDARG
        }
    }
}

#[derive(Default)]
struct VsWaveLogState {
    seen_programs: HashSet<[u8; 32]>,
    reason_counts: HashMap<String, u64>,
}

static VS_WAVE_LOG: OnceLock<Mutex<VsWaveLogState>> = OnceLock::new();

pub(crate) fn vs_wave_reason_stats() -> Vec<(String, u64)> {
    let mut stats = VS_WAVE_LOG
        .get_or_init(|| Mutex::new(VsWaveLogState::default()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .reason_counts
        .iter()
        .map(|(k, v)| (k.clone(), *v))
        .collect::<Vec<_>>();
    stats.sort_by(|a, b| a.0.cmp(&b.0));
    stats
}

fn detect_wave64(code: &[u8]) -> bool {
    let Ok(insts) = pengvin_shader::gfx10::decode(code) else {
        return true;
    };
    let mut w32 = 0usize;
    let mut w64 = 0usize;
    for i in &insts {
        match native::lane_mask_width(i) {
            Some(32) => w32 += 1,
            Some(64) => w64 += 1,
            _ => {}
        }
    }
    w64 >= w32
}

fn vs_wave_check_reason(code: &[u8], guessed_wave64: bool) -> Option<String> {
    match native::vertex_wave_size(code) {
        Ok(wave) if (wave == 64) == guessed_wave64 => None,
        Ok(wave) => Some(format!("native::graphics_stages expects wave{wave}")),
        Err(why) => {
            let reason = why.to_string();
            if reason.contains("unknown wave size") {
                None
            } else {
                Some(reason)
            }
        }
    }
}

fn record_vs_wave_reason(
    state: &mut VsWaveLogState,
    hash: [u8; 32],
    guessed_wave64: bool,
    reason: String,
) -> bool {
    let count = state.reason_counts.entry(reason.clone()).or_default();
    *count += 1;
    if *count == 1 {
        let id = format!(
            "{:02x}{:02x}{:02x}{:02x}",
            hash[0], hash[1], hash[2], hash[3]
        );
        tracing::warn!(
            stage = "vs",
            program = %id,
            guessed = if guessed_wave64 { 64 } else { 32 },
            %reason,
            "0x1c8 vertex shader wave size differs from native::graphics_stages"
        );
        return true;
    }
    false
}

fn log_vs_wave_mismatch_in(
    state: &Mutex<VsWaveLogState>,
    code: &[u8],
    guessed_wave64: bool,
) -> bool {
    let hash = *blake3::hash(code).as_bytes();
    {
        let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.seen_programs.insert(hash) {
            return false;
        }
    }
    let Some(reason) = vs_wave_check_reason(code, guessed_wave64) else {
        return false;
    };
    let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
    record_vs_wave_reason(&mut guard, hash, guessed_wave64, reason)
}

fn log_vs_wave_mismatch(code: &[u8], guessed_wave64: bool) -> bool {
    let state = VS_WAVE_LOG.get_or_init(|| Mutex::new(VsWaveLogState::default()));
    log_vs_wave_mismatch_in(state, code, guessed_wave64)
}

fn vgprs_from_rsrc1(rsrc1: u32, wave64: bool) -> u16 {
    let granules = (rsrc1 & 0x3f) + 1;
    (granules * if wave64 { 4 } else { 8 }).min(256) as u16
}

fn graphics_views(meta: &[u8]) -> Vec<native::UsedResource> {
    views_read(|| native::fspx_used(meta, true))
}

fn views_read(used: impl FnOnce() -> Vec<native::UsedResource>) -> Vec<native::UsedResource> {
    let target = backend::shader_target();
    if target.root_buffers {
        pengvin_shader::spirv::root_views(&used())
    } else if target.reads_views() {
        pengvin_shader::spirv::table_views(&used())
    } else {
        Vec::new()
    }
}

fn trim_native_piece(code_slice: &[u8], meta_slice: &[u8]) -> Vec<u8> {
    let dwords = u32_at(meta_slice, 8) as usize;
    let len = if dwords > 0 && dwords * 4 <= code_slice.len() {
        dwords * 4
    } else {
        code_slice.len()
    };
    code_slice[..len].to_vec()
}

/// The stages of a native graphics pipeline: each one's code and how it is translated.

fn build_native_graphics_from_slices(
    header: &[u8],
    block: &[u8],
    ps_piece: Option<(&[u8], &[u8])>,
    vs_piece: Option<(&[u8], &[u8])>,
    ms_piece: Option<(&[u8], &[u8])>,
) -> Option<(Stages, FixedState)> {
    let primitive = ms_piece.is_some();
    let h = |off: usize| u32_at(header, off);

    let (ps_in_addr_off, ps_in_ctrl_off, z_fmt_off, db_ctrl_off, col_fmt_off, sh_mask_off) =
        if primitive {
            (
                ph::PS_INPUT_ADDR,
                ph::PS_IN_CONTROL,
                ph::Z_FORMAT,
                ph::DB_SHADER_CONTROL,
                ph::COL_FORMAT,
                nh::SHADER_MASK + ph::STATE_SHIFT,
            )
        } else {
            (
                nh::PS_INPUT_ADDR,
                nh::PS_IN_CONTROL,
                nh::Z_FORMAT,
                nh::DB_SHADER_CONTROL,
                nh::COL_FORMAT,
                nh::SHADER_MASK,
            )
        };
    let ps_input_addr = h(ps_in_addr_off);
    let ps_in_control = h(ps_in_ctrl_off);
    let ps_z_format = h(z_fmt_off);
    let db_shader_control = h(db_ctrl_off);
    let ps_col_format = h(col_fmt_off);
    let ps_shader_mask = h(sh_mask_off);
    let mode_cntl_off = nh::PA_SC_MODE_CNTL_1 + if primitive { ph::STATE_SHIFT } else { 0 };
    let ps_per_sample = h(mode_cntl_off) & nh::PS_ITER_SAMPLE != 0;
    let ps_wave64 = (ps_in_control & nh::PS_W32) == 0;
    let ps_vgprs = vgprs_from_rsrc1(h(nh::PS_RSRC1), ps_wave64);
    let user_count = |rsrc2: u32| ((rsrc2 >> 1) & 0x1f) as u8;
    let ps_user = user_count(h(if primitive { ph::PS_RSRC2 } else { nh::PS_RSRC2 }));

    let mut stages = Vec::new();
    let has_ps = ps_piece.is_some();
    let mut read_by_pixel: Option<(Vec<u32>, u32, Vec<(u8, u8)>)> = None;
    if let Some((ps_code_s, ps_meta_s)) = ps_piece {
        let ps_code = trim_native_piece(ps_code_s, ps_meta_s);
        let cntl_at = if primitive { ph::PS_INPUT_CNTL } else { nh::PS_INPUT_CNTL };
        let cntl: Vec<u32> = (0..(ps_in_control & 0x3f) as usize)
            .map(|k| h(cntl_at + 4 * k))
            .collect();
        let float_mode = native::float_mode(h(nh::PS_RSRC1));
        let split_opts = pengvin_shader::ShaderOptions {
            wave64: ps_wave64,
            float_mode,
            ps_input_addr,
            user_sgpr_count: ps_user,
            target: backend::shader_target(),
            ..pengvin_shader::ShaderOptions::default()
        };
        let splits = pengvin_shader::spirv::checked_pixel_splits(&ps_code, &cntl, ps_in_control, &split_opts)
            .inspect_err(|why| tracing::warn!(%why, "0x1c8 pixel shader refused"))
            .ok()?;
        if pengvin_shader::spirv::pixel_link_wanted(&cntl, ps_in_control, &splits) {
            read_by_pixel = Some((cntl.clone(), ps_in_control, splits.clone()));
        }
        stages.push((
            HwStage::Ps,
            ps_code,
            StageInputs {
                ps_input_cntl: cntl,
                ps_input_splits: splits,
                wave64: ps_wave64,
                vgprs: ps_vgprs,
                float_mode,
                user_sgprs: ps_user,
                ps_input_addr,
                ps_in_control,
                ps_col_format,
                ps_shader_mask,
                ps_z_format,
                db_shader_control,
                ps_per_sample,
                table_views: graphics_views(ps_meta_s),
                ..StageInputs::default()
            },
        ));
    }
    if let Some((ms_code_s, ms_meta_s)) = ms_piece {
        let p = match native::primitive_stage(
            header,
            native::GraphicsPieces {
                code: ms_code_s,
                meta: ms_meta_s,
            },
        ) {
            Ok(p) => p,
            Err(why) => {
                tracing::warn!(%why, "0x1c8 primitive shader refused");
                return None;
            }
        };
        let (ps_input_cntl, ps_in_control, vs_out_config, ps_input_splits) = match &read_by_pixel {
            Some((cntl, control, splits)) => (cntl.clone(), *control, h(ph::VS_OUT_CONFIG), splits.clone()),
            None => (Vec::new(), 0, 0, Vec::new()),
        };
        stages.push((
            HwStage::Ms,
            p.code,
            StageInputs {
                ps_input_cntl,
                ps_input_splits,
                ps_in_control,
                vs_out_config,
                wave64: p.wave64,
                vgprs: p.vgprs,
                float_mode: p.float_mode,
                user_sgprs: p.user_sgprs,
                lds_bytes: p.lds_bytes,
                threads: [p.threads, 1, 1],
                mesh_limits: [p.max_vertices, p.max_primitives],
                vs_pos_format: p.pos_format,
                vs_clip_cntl: p.clip_cntl,
                ngg_es_verts: p.es_verts,
                table_views: graphics_views(ms_meta_s),
                mesh_topology: match p.topology {
                    0 => MeshTopology::Points,
                    1 => MeshTopology::Lines,
                    _ => MeshTopology::Triangles,
                },
                ..StageInputs::default()
            },
        ));
    } else if let Some((vs_code_s, vs_meta_s)) = vs_piece {
        let vs_code = trim_native_piece(vs_code_s, vs_meta_s);
        let vs_wave64 = detect_wave64(&vs_code);
        if cfg!(feature = "diagnostics") {
            log_vs_wave_mismatch(&vs_code, vs_wave64);
        }
        let vs_vgprs = vgprs_from_rsrc1(h(nh::VS_RSRC1), vs_wave64);
        let (ps_input_cntl, ps_in_control, vs_out_config, ps_input_splits) = match &read_by_pixel {
            Some((cntl, control, splits)) => (cntl.clone(), *control, h(nh::VS_OUT_CONFIG), splits.clone()),
            None => (Vec::new(), 0, 0, Vec::new()),
        };
        stages.push((
            HwStage::Vs,
            vs_code,
            StageInputs {
                ps_input_cntl,
                ps_input_splits,
                ps_in_control,
                vs_out_config,
                wave64: vs_wave64,
                vgprs: vs_vgprs,
                float_mode: native::float_mode(h(nh::VS_RSRC1)),
                user_sgprs: user_count(h(nh::VS_RSRC2)),
                vs_pos_format: h(nh::POS_FORMAT),
                vs_clip_cntl: h(nh::CLIP_CNTL),
                table_views: graphics_views(vs_meta_s),
                ..StageInputs::default()
            },
        ));
    } else if !has_ps {
        return None;
    }

    let mut state = native::render_state(header, primitive).map_or_else(
        |_| FixedState::default(),
        |rs| {
            FixedState::from_render_state(
                &rs,
                if has_ps { ps_col_format } else { 0 },
                if has_ps { ps_shader_mask } else { 0 },
                ps_z_format,
            )
        },
    );
    state.declare_native(block);
    Some((stages, state))
}

pub(crate) extern "win64" fn create_native_graphics(
    _: This,
    desc: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let _creating = pengvin_probe::span!("pipeline: a graphics pipeline is created");
    let Some(d) = read_slice(desc as usize, 0x88) else {
        return E_INVALIDARG;
    };
    let words: Vec<u64> = d
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| u64::from_le_bytes(*c))
        .collect();
    // The title keeps these in memory it maps write-combined for the card, which the CPU reads at
    // ~25 MB/s against ~10 GB/s for our own copy (#755 P15b, RX 9070 XT). Every check below walks
    // the pieces, so each is read from the title once, here, and the rest works on the copy.
    let Some(header) = read_slice(words[1] as usize, words[2] as usize).map(<[u8]>::to_vec) else {
        return E_INVALIDARG;
    };
    let header = header.as_slice();
    let primitive = words.get(13).copied().unwrap_or(0) != 0;
    let owned_pair = |code_idx: usize, meta_idx: usize| -> Option<(Vec<u8>, Vec<u8>)> {
        let code_ptr = words.get(code_idx).copied().unwrap_or(0) as usize;
        let code_len = words.get(code_idx + 1).copied().unwrap_or(0) as usize;
        let meta_ptr = words.get(meta_idx).copied().unwrap_or(0) as usize;
        let meta_len = words.get(meta_idx + 1).copied().unwrap_or(0) as usize;
        Some((read_slice(code_ptr, code_len)?.to_vec(), read_slice(meta_ptr, meta_len)?.to_vec()))
    };
    let ps_owned = owned_pair(5, 7);
    let vs_owned = if primitive { None } else { owned_pair(9, 11) };
    let ms_owned = if primitive { owned_pair(13, 15) } else { None };
    fn borrow(p: &Option<(Vec<u8>, Vec<u8>)>) -> Option<(&[u8], &[u8])> {
        p.as_ref().map(|(code, meta)| (code.as_slice(), meta.as_slice()))
    }
    let (ps_piece, vs_piece, ms_piece) = (borrow(&ps_owned), borrow(&vs_owned), borrow(&ms_owned));
    let block = read_slice(words[3] as usize, words[4] as usize).map(<[u8]>::to_vec);
    let block = block.as_deref();
    let Some((stages, state)) =
        build_native_graphics_from_slices(header, block.unwrap_or(&[]), ps_piece, vs_piece, ms_piece)
    else {
        return E_INVALIDARG;
    };
    let mut pso = match build_graphics_pso(stages, state, true) {
        Ok(pso) => pso,
        Err(why) => {
            tracing::warn!(%why, "CreateNativeGraphicsPipelineState failed");
            return E_INVALIDARG;
        }
    };
    let metas: Vec<(HwStage, &[u8])> = [(HwStage::Ps, ps_piece), (HwStage::Vs, vs_piece), (HwStage::Ms, ms_piece), (HwStage::Gs, ms_piece)]
        .into_iter()
        .filter_map(|(stage, piece)| piece.map(|(_, meta)| (stage, meta)))
        .collect();
    probe_programs(&pso, &metas);
    pso.storage = metas.iter().any(|(_, meta)| native::graphics_storage(meta));
    pso.root_flags = crate::root::flags(words[0] as This);
    pso.source = Some(super::first_use::Origin::native(super::shipped::graphics_source(
        header,
        block.unwrap_or(&[]),
        ps_piece,
        vs_piece,
        ms_piece,
    )));
    hand_out(pso, iid, out)
}

const DERIVED_PATCH: usize = 0x14c;

/// Zeroes the padding of a `D3D12_DEPTH_STENCIL_DESC` / `DESC1`: the two bytes between
/// `StencilWriteMask` and `FrontFace`. The title leaves them uninitialized, so without this the
/// same state hashes as many (#1446).
fn clear_depth_pads(depth: &mut [u8]) {
    depth[18..20].fill(0);
}

fn clear_blend_pads(blend: &mut [u8]) {
    for k in 0..8 {
        let mask = 8 + 40 * k + 36;
        blend[mask + 1..mask + 4].fill(0);
    }
}

pub(crate) fn clear_patch_pads(patches: &mut [u8]) {
    if !patches.len().is_multiple_of(DERIVED_PATCH) {
        return;
    }
    for patch in patches.as_chunks_mut::<DERIVED_PATCH>().0 {
        match u32_at(patch, 0) {
            0 => clear_depth_pads(&mut patch[4..4 + 52]),
            2 => clear_blend_pads(&mut patch[4..4 + 328]),
            _ => {}
        }
    }
}

const NATIVE_TARGET_FORMATS: usize = 0x10;
const NATIVE_DEPTH_FORMAT: usize = 0x24;
const NATIVE_TARGET_COUNT: usize = 0x25;
const NATIVE_TOPOLOGY_AND_CUT: usize = 0x26;
const NATIVE_SAMPLES: usize = 0x28;

pub(crate) fn target_output_kinds(targets: &Targets) -> [u8; 8] {
    std::array::from_fn(|k| backend::vk_format_class(targets.colors[k]))
}

pub(crate) fn native_target_output_kinds(block: &[u8]) -> [u8; 8] {
    let mut kinds = [0u8; 8];
    if block.len() < NATIVE_SAMPLES + 4 {
        return kinds;
    }
    let count = usize::from(block[NATIVE_TARGET_COUNT]).min(8);
    for (k, slot) in kinds.iter_mut().enumerate().take(count) {
        let dxgi = u32::from(block[NATIVE_TARGET_FORMATS + k]);
        if dxgi != 0 {
            let vk = backend::dxgi_to_vk_format(dxgi);
            *slot = backend::vk_format_class(vk);
        }
    }
    kinds
}

impl FixedState {
    fn clear_pads(&mut self) {
        clear_depth_pads(&mut self.depth);
        clear_blend_pads(&mut self.blend);
    }

    fn declare_native(&mut self, block: &[u8]) {
        if block.len() < NATIVE_SAMPLES + 4 {
            return;
        }
        for k in 0..8 {
            self.rtv_formats[k] = u32::from(block[NATIVE_TARGET_FORMATS + k]);
        }
        self.rtv_count = u32::from(block[NATIVE_TARGET_COUNT]).min(8);
        self.dsv_format = u32::from(block[NATIVE_DEPTH_FORMAT]);
        self.topology_type = u32::from(block[NATIVE_TOPOLOGY_AND_CUT] & 0xf);
        self.strip_cut = strip_cut_value(u32::from(block[NATIVE_TOPOLOGY_AND_CUT] >> 4));
        self.samples = u32::from(u16::from_le_bytes([block[NATIVE_SAMPLES], block[NATIVE_SAMPLES + 1]])).max(1);
    }
}

fn strip_cut_value(value: u32) -> u32 {
    match value {
        0 => 0,
        1 => 0xffff,
        2 => 0xffff_ffff,
        other => {
            tracing::warn!(value = other, "unknown index buffer strip cut value: strips are not cut");
            0
        }
    }
}

fn derived_state(base: &FixedState, patches: &[u8]) -> Result<(FixedState, u8), u32> {
    let mut state = base.clone();
    let mut parts = 0u8;
    for patch in patches.as_chunks::<DERIVED_PATCH>().0 {
        let body = &patch[4..];
        match u32_at(patch, 0) {
            0 => {
                state.depth.copy_from_slice(&body[..52]);
                state.stencil_back_masks = None;
                parts |= 1 << 0;
            }
            1 => {
                state.rasterizer.copy_from_slice(&body[..44]);
                state.bias_units = None;
                parts |= 1 << 1;
            }
            2 => {
                state.blend.copy_from_slice(&body[..328]);
                parts |= 1 << 2;
            }
            3 => {
                state.sample_mask = u32_at(body, 0);
                parts |= 1 << 3;
            }
            5 => {}
            part => return Err(part),
        }
    }
    state.clear_pads();
    Ok((state, parts))
}

fn canonical_patches(state: &FixedState, parts: u8) -> Vec<u8> {
    let count = (parts & 0x0f).count_ones() as usize;
    let mut out = vec![0u8; count * DERIVED_PATCH];
    let mut at = 0;
    if parts & (1 << 0) != 0 {
        out[at..at + 4].copy_from_slice(&0u32.to_le_bytes());
        out[at + 4..at + 4 + 52].copy_from_slice(&state.depth);
        at += DERIVED_PATCH;
    }
    if parts & (1 << 1) != 0 {
        out[at..at + 4].copy_from_slice(&1u32.to_le_bytes());
        out[at + 4..at + 4 + 44].copy_from_slice(&state.rasterizer);
        at += DERIVED_PATCH;
    }
    if parts & (1 << 2) != 0 {
        out[at..at + 4].copy_from_slice(&2u32.to_le_bytes());
        out[at + 4..at + 4 + 328].copy_from_slice(&state.blend);
        at += DERIVED_PATCH;
    }
    if parts & (1 << 3) != 0 {
        out[at..at + 4].copy_from_slice(&3u32.to_le_bytes());
        out[at + 4..at + 8].copy_from_slice(&state.sample_mask.to_le_bytes());
    }
    out
}

pub(crate) extern "win64" fn create_derived(
    _: This,
    base: This,
    count: u32,
    patches: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let Some(base) = inspect(base) else {
        return E_INVALIDARG;
    };
    let Some(template) = base.graphics_template() else {
        return E_INVALIDARG;
    };
    let patches = match count {
        0 => &[][..],
        n => match read_slice(patches as usize, n as usize * DERIVED_PATCH) {
            Some(p) => p,
            None => return E_INVALIDARG,
        },
    };
    let (state, new_parts) = match derived_state(&template.state, patches) {
        Ok(res) => res,
        Err(part) => {
            tracing::warn!(part, "CreateDerivedPipelineStateX: unknown patch part");
            return E_INVALIDARG;
        }
    };
    let pso = base.derive(template, FixedStateRef::intern(state), new_parts);
    hand_out(pso, iid, out)
}

pub(crate) extern "win64" fn create_native_compute(
    _: This,
    desc: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let _creating = pengvin_probe::span!("pipeline: a compute pipeline is created");
    let Some(d) = read_slice(desc as usize, 0x48) else {
        return E_INVALIDARG;
    };
    let w = |i: usize| u64::from_le_bytes(d[8 * i..8 * i + 8].try_into().unwrap()) as usize;
    let (Some(packet), Some(hash), Some(code), Some(meta)) = (
        read_slice(w(1), w(2)).map(<[u8]>::to_vec),
        read_slice(w(3), w(4)).map(<[u8]>::to_vec),
        read_slice(w(5), w(6)).map(<[u8]>::to_vec),
        read_slice(w(7), w(8)).map(<[u8]>::to_vec),
    ) else {
        return E_INVALIDARG;
    };
    let (packet, hash, code, meta) = (packet.as_slice(), hash.as_slice(), code.as_slice(), meta.as_slice());
    let root_flags = crate::root::flags(w(0) as This);
    let source = super::shipped::compute_source(packet, hash, code, meta);
    let stage = super::shipped::source_hash(meta);
    super::first_use::note(super::first_use::Pending::Root(source, root_flags, stage));
    match pengvin_shader::fspx_compute_slices(packet, hash, code, meta, root_flags) {
        Ok(cs) => {
            let mut pso = build_compute_pso(cs, true);
            probe_programs(&pso, &[(HwStage::Cs, meta)]);
            pso.record_source(super::first_use::Origin::native(source));
            pso.root_flags = root_flags;
            pso.filter_sun();
            hand_out(pso, iid, out)
        }
        Err(why) => {
            tracing::warn!(%why, "CreateNativeComputePipelineState (0x218) failed");
            E_INVALIDARG
        }
    }
}

#[repr(C)]
struct StateSubobject {
    ty: u32,
    desc: *const u8,
}

#[repr(C)]
struct StateObjectDesc {
    ty: u32,
    num_subobjects: u32,
    subobjects: *const StateSubobject,
}

pub(crate) extern "win64" fn create_state_object(
    _: This,
    desc: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let Some(so) = (unsafe { desc.cast::<StateObjectDesc>().as_ref() }) else {
        return E_INVALIDARG;
    };
    if !so.subobjects.is_null() && so.num_subobjects > 0 {
        let subs = unsafe { std::slice::from_raw_parts(so.subobjects, so.num_subobjects as usize) };
        for sub in subs {
            if sub.ty == 5 && !sub.desc.is_null() {
                let bc = unsafe { sub.desc.cast::<Bytecode>().read_unaligned() };
                if let Some(bytes) = bytecode_slice(bc)
                    && let Ok(progs) = container_programs(bytes)
                {
                    for p in progs {
                        let opts = StageInputs::for_pipeline(&p);
                        let code = p.patched_code();
                        let recipe = Recipe::resolve(code, p.stage, opts);
                        let _ = cached(&recipe, recipe.translation());
                    }
                }
            }
        }
    }
    let pso = Box::new(PipelineState {
        compute: true,
        wave32: true,
        ..PipelineState::new(&STATE_OBJECT_FUNCTIONS, PipelineKind::StateObject)
    });
    object::hand_out(PIPELINE, pso, iid, &STATE_OBJECT_IIDS, out)
}

#[allow(clippy::type_complexity)]
fn radv_compile_cache() -> &'static Mutex<HashMap<[u8; 32], Result<(), String>>> {
    static CACHE: OnceLock<Mutex<HashMap<[u8; 32], Result<(), String>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn find_dump_piece(dir: &std::path::Path, word: usize) -> Option<Vec<u8>> {
    let prefix = format!("w{word}_");
    std::fs::read_dir(dir).ok()?.flatten().find_map(|entry| {
        let name = entry.file_name().into_string().ok()?;
        name.starts_with(&prefix)
            .then(|| std::fs::read(entry.path()).ok())
            .flatten()
    })
}

fn hash_compute_vk(stage_hash: &[u8; 32], wave64: bool) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&[0u8, u8::from(wave64)]);
    h.update(stage_hash);
    *h.finalize().as_bytes()
}

fn hash_graphics_vk(stage_hashes: &[(u32, bool, [u8; 32])], state: &FixedState) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(&[1u8]);
    h.update(&(stage_hashes.len() as u32).to_le_bytes());
    for (stage_bit, wave64, sh) in stage_hashes {
        h.update(&stage_bit.to_le_bytes());
        h.update(&[u8::from(*wave64)]);
        h.update(sh);
    }
    h.update(&state.blend);
    h.update(&state.sample_mask.to_le_bytes());
    h.update(&state.rasterizer);
    h.update(&state.depth);
    h.update(&state.bias_units.map_or([0xff; 4], f32::to_le_bytes));
    h.update(&state.stencil_back_masks.map_or([0xff; 3], |[r, w]| [1, r, w]));
    h.update(&[u8::from(state.depth_bounds)]);
    h.update(&state.topology_type.to_le_bytes());
    h.update(&state.rtv_count.to_le_bytes());
    for fmt in state.rtv_formats {
        h.update(&fmt.to_le_bytes());
    }
    h.update(&state.dsv_format.to_le_bytes());
    h.update(&state.samples.to_le_bytes());
    *h.finalize().as_bytes()
}

#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct DumpStage {
    pub stage: HwStage,
    pub native_code_bytes: usize,
    pub words: usize,
    pub validation: Option<Vec<u32>>,
    pub translate: std::time::Duration,
    pub translate_cpu: std::time::Duration,
    pub program: u32,
    pub code_array_bytes: usize,
    pub shape: Option<pengvin_shader::spirv::ControlFlowShape>,
    /// What RADV made of the stage; `None` when nothing was compiled or the driver's blob is not RADV's.
    pub isa: Option<IsaStats>,
}

/// The final program as RADV's shader object blob records it (`radv_shader_binary_legacy`, Mesa 26.3).
#[doc(hidden)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct IsaStats {
    pub code_bytes: u32,
    pub vgprs: u32,
    pub sgprs: u32,
    pub spilled_vgprs: u32,
    pub spilled_sgprs: u32,
    pub scratch_per_wave: u32,
}


impl IsaStats {
    /// Cache UUID (16), metadata (4), presence (4), BLAKE3 (32), total size (4), then the binary:
    /// its `ac_shader_config` at +4, its code size at +640.
    fn of_radv_blob(blob: &[u8]) -> Option<Self> {
        const BINARY: usize = 60;
        let at = |o: usize| Some(u32::from_le_bytes(blob.get(BINARY + o..BINARY + o + 4)?.try_into().ok()?));
        (u32::from_le_bytes(blob.get(20..24)?.try_into().ok()?) == 1).then_some(())?;
        Some(Self {
            sgprs: at(4)?,
            vgprs: at(8)?,
            spilled_sgprs: at(16)?,
            spilled_vgprs: at(20)?,
            scratch_per_wave: at(40)?,
            code_bytes: at(640)?,
        })
    }
}

#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct DumpCompile {
    pub key: [u8; 32],
    pub source_index: Option<usize>,
    pub kind: &'static str,
    pub fresh: bool,
    pub compile: std::time::Duration,
    pub compile_cpu: std::time::Duration,
    pub stages: Vec<DumpStage>,
}

static TRANSLATE_ONLY: AtomicBool = AtomicBool::new(false);

#[doc(hidden)]
pub fn set_translate_only(on: bool) {
    TRANSLATE_ONLY.store(on, Ordering::Relaxed);
}

fn code_array_bytes(spirv: &[u32]) -> usize {
    let mut words32: Vec<u32> = Vec::new();
    let mut quads: Vec<u32> = Vec::new();
    let mut arrays: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut constants: HashMap<u32, u32> = HashMap::new();
    let mut pointees: HashMap<u32, u32> = HashMap::new();
    let mut bytes = 0;
    let mut at = 5;
    while let Some(&first) = spirv.get(at) {
        let (count, op) = ((first >> 16) as usize, first & 0xffff);
        let Some(w) = spirv.get(at..at + count.max(1)) else {
            break;
        };
        match op {
            21 if count >= 4 && w[2] == 32 => words32.push(w[1]),
            23 if count >= 4 && w[3] == 4 && words32.contains(&w[2]) => quads.push(w[1]),
            28 if count >= 4 => {
                arrays.insert(w[1], (w[2], w[3]));
            }
            43 if count >= 4 => {
                constants.insert(w[2], w[3]);
            }
            32 if count >= 4 => {
                pointees.insert(w[1], w[3]);
            }
            59 if count >= 5 && w[3] == 7 => {
                let array = pointees.get(&w[1]).and_then(|t| arrays.get(t));
                if let Some(&(element, length)) = array
                    && quads.contains(&element)
                {
                    bytes = bytes.max(16 * constants.get(&length).copied().unwrap_or(0) as usize);
                }
            }
            _ => {}
        }
        at += count.max(1);
    }
    bytes
}

fn thread_cpu() -> std::time::Duration {
    #[repr(C)]
    struct Timespec {
        seconds: i64,
        nanoseconds: i64,
    }
    unsafe extern "C" {
        fn clock_gettime(clock: i32, out: *mut Timespec) -> i32;
    }
    const CLOCK_THREAD_CPUTIME_ID: i32 = 3;
    let mut ts = Timespec { seconds: 0, nanoseconds: 0 };
    if unsafe { clock_gettime(CLOCK_THREAD_CPUTIME_ID, &mut ts) } != 0 {
        return std::time::Duration::ZERO;
    }
    std::time::Duration::new(ts.seconds as u64, ts.nanoseconds as u32)
}

fn translate_dump_stage(recipe: &Recipe<'_>, validate: bool) -> Result<(Vec<u32>, DumpStage), String> {
    let stage = recipe.stage;
    let t = std::time::Instant::now();
    let cpu = thread_cpu();
    let words = recipe.words(false).map_err(|e| format!("SPIR-V translate ({stage:?}): {e}"))?;
    let translate = t.elapsed();
    let translate_cpu = thread_cpu().saturating_sub(cpu);
    let shape = pengvin_shader::spirv::control_flow_shape(&recipe.code, recipe.options.wave64).ok();
    let validation = validate.then(|| recipe.words(true)).transpose()?;
    let info = DumpStage {
        stage,
        native_code_bytes: recipe.code.len(),
        words: words.len(),
        validation,
        translate,
        translate_cpu,
        program: recipe.id,
        code_array_bytes: code_array_bytes(&words),
        shape,
        isa: None,
    };
    Ok((words, info))
}

#[doc(hidden)]
pub fn compile_dump_pso_radv(
    dir: &std::path::Path,
    validate: bool,
) -> Result<DumpCompile, String> {
    let vk = backend::get().ok_or_else(|| "Vulkan backend unavailable".to_string())?;
    let name = dir
        .file_name()
        .map(|s| s.to_string_lossy())
        .ok_or_else(|| "missing directory name".to_string())?;

    if !["218_", "1c8_", "2b0_"].iter().any(|&prefix| name.starts_with(prefix)) {
        return Err(format!("unknown dump PSO directory prefix: {name}"));
    }
    match dump_pso(dir, &name)? {
        StreamPso::Compute(cs) => compile_dump_compute(vk, &cs, validate),
        StreamPso::Graphics(stages, state) => compile_dump_graphics(vk, stages, state, validate),
    }
}

fn dump_pso(dir: &std::path::Path, name: &str) -> Result<StreamPso, String> {
    if name.starts_with("218_") {
        let packet = find_dump_piece(dir, 1).ok_or("missing 218 w1 packet")?;
        let hash = find_dump_piece(dir, 3).unwrap_or_default();
        let code = find_dump_piece(dir, 5).ok_or("missing 218 w5 code")?;
        let meta = find_dump_piece(dir, 7).ok_or("missing 218 w7 meta")?;
        let root_flags = std::fs::read(dir.join("rts0.bin"))
            .ok()
            .and_then(|b| crate::root::blob_flags(&b));
        let cs = pengvin_shader::fspx_compute_slices(&packet, &hash, &code, &meta, root_flags)
            .map_err(|e| format!("fspx_compute_slices failed: {e}"))?;
        return Ok(StreamPso::Compute(cs));
    }
    if name.starts_with("2b0_") {
        return dump_stream(dir);
    }
    let header = find_dump_piece(dir, 1).ok_or("missing 1c8 w1 header")?;
    let block = find_dump_piece(dir, 3).unwrap_or_default();
    let ps = find_dump_piece(dir, 5).zip(find_dump_piece(dir, 7));
    let vs = find_dump_piece(dir, 9).zip(find_dump_piece(dir, 11));
    let ms = find_dump_piece(dir, 13).zip(find_dump_piece(dir, 15));
    let (stages, state) = build_native_graphics_from_slices(
        &header,
        &block,
        ps.as_ref().map(|(c, m)| (c.as_slice(), m.as_slice())),
        vs.as_ref().map(|(c, m)| (c.as_slice(), m.as_slice())),
        ms.as_ref().map(|(c, m)| (c.as_slice(), m.as_slice())),
    )
    .ok_or("no valid graphics stages in 1c8 dump")?;
    Ok(StreamPso::Graphics(stages, state))
}

fn compile_dump_object(vk: &backend::VkBackend, words: &[u32], stage: u32, link: objects::Link, wave64: bool) -> Result<Option<IsaStats>, String> {
    with_dump_object(vk, words, stage, link, wave64, |shader| {
        Ok(vk.shader_object_binary(shader).ok().and_then(|blob| IsaStats::of_radv_blob(super::twins::first(&blob))))
    })
}

fn with_dump_object<T>(
    vk: &backend::VkBackend,
    words: &[u32],
    stage: u32,
    link: objects::Link,
    wave64: bool,
    inspect: impl FnOnce(crate::vk::ffi::VkShaderEXT) -> Result<T, String>,
) -> Result<T, String> {
    let subgroups = vk.shader_object_subgroups(stage, wave64);
    let shader = vk.create_shader_object(&ShaderObjectDesc {
        stage,
        next_stage: link.next_stage,
        flags: link.flags | subgroups.flags,
        required_subgroup_size: subgroups.required_size,
        code: ShaderCode::Spirv(words),
        program: None,
    })?;
    let result = inspect(shader);
    vk.destroy_shader_object(shader);
    result
}

/// Measure one compute module from `translation_dump --target nvidia` after installing a private cache.
pub fn measure_compute_object(words: &[u32]) -> Result<(), String> {
    let ctx = crate::vk::VkContext::global().map_err(|e| format!("no Vulkan device: {e}"))?;
    if ctx.driver_id != crate::vk::ffi::VK_DRIVER_ID_NVIDIA_PROPRIETARY {
        return Err(format!("expected the NVIDIA driver, got {}", ctx.device_name));
    }
    println!("device={} words={}", ctx.device_name, words.len());
    backend::ready()?;
    let vk = backend::get().expect("backend ready");
    // NVIDIA runs both wave sizes in 32-lane subgroups.
    let (result, (create, _)) = backend::time_job(|| {
        with_dump_object(vk, words, VK_SHADER_STAGE_COMPUTE_BIT, objects::Link::default(), false, |shader| {
            let start = std::time::Instant::now();
            let binary = vk.shader_object_binary(shader)?;
            Ok((binary.len(), start.elapsed()))
        })
    });
    let (bytes, extract) = result?;
    println!(
        "create_ms={:.3} extract_ms={:.3} binary_bytes={bytes}",
        create.as_secs_f64() * 1e3,
        extract.as_secs_f64() * 1e3,
    );
    Ok(())
}

fn compile_dump_compute(
    vk: &backend::VkBackend,
    cs: &NativeProgram,
    validate: bool,
) -> Result<DumpCompile, String> {
    let recipe = Recipe::compute(cs, false);
    let key = hash_compute_vk(&recipe.translation(), recipe.options.wave64);
    if let Some(cached) = cached_dump(key, "cs") {
        return cached;
    }
    let (words, info) = translate_dump_stage(&recipe, validate)?;
    compiled_dump(key, "cs", vec![info], |infos| {
        infos[0].isa = compile_dump_object(vk, &words, VK_SHADER_STAGE_COMPUTE_BIT, objects::Link::default(), recipe.options.wave64)?;
        Ok(())
    })
}

fn cached_dump(key: [u8; 32], kind: &'static str) -> Option<Result<DumpCompile, String>> {
    let cached = radv_compile_cache().lock().unwrap().get(&key).cloned()?;
    Some(cached.map(|()| DumpCompile {
        key,
        source_index: None,
        kind,
        fresh: false,
        compile: std::time::Duration::ZERO,
        compile_cpu: std::time::Duration::ZERO,
        stages: Vec::new(),
    }))
}

fn compiled_dump(
    key: [u8; 32],
    kind: &'static str,
    mut stages: Vec<DumpStage>,
    make: impl FnOnce(&mut [DumpStage]) -> Result<(), String>,
) -> Result<DumpCompile, String> {
    let t = std::time::Instant::now();
    let cpu = thread_cpu();
    let compiled = if TRANSLATE_ONLY.load(Ordering::Relaxed) {
        Ok(())
    } else {
        make(&mut stages)
    };
    let compile = t.elapsed();
    let compile_cpu = thread_cpu().saturating_sub(cpu);
    radv_compile_cache()
        .lock()
        .unwrap()
        .entry(key)
        .or_insert_with(|| compiled.clone());
    compiled.map(|()| DumpCompile {
        key,
        source_index: None,
        kind,
        fresh: true,
        compile,
        compile_cpu,
        stages,
    })
}

#[doc(hidden)]
pub fn compile_shipped_compute_indices_radv(
    game: &std::path::Path,
    indices: &[usize],
) -> Vec<(usize, Result<DumpCompile, String>)> {
    let db = match super::shipped::Shipped::open(game) {
        Ok(db) => db,
        Err(e) => return indices.iter().map(|&k| (k, Err(e.clone()))).collect(),
    };
    let roots = super::first_use::roots();
    indices
        .iter()
        .map(|&k| {
            let result = (|| {
                let e = db.compute(k)?;
                let root_flags = roots.get(&e.source()).copied().flatten();
                let cs = pengvin_shader::fspx_compute_slices(
                    e.packet, e.hash, e.code, e.meta, root_flags,
                )
                .map_err(|e| format!("fspx_compute_slices failed: {e}"))?;
                let mut out = compile_dump_compute(
                    backend::get().ok_or("Vulkan backend unavailable")?,
                    &cs,
                    false,
                )?;
                out.source_index = Some(k);
                Ok(out)
            })();
            (k, result)
        })
        .collect()
}

#[doc(hidden)]
pub fn census_shipped_stencil_back_masks(
    game: &std::path::Path,
) -> Result<(usize, usize, usize), String> {
    let db = super::shipped::Shipped::open(game)?;
    let mut stencil_enabled = 0;
    let mut differing_back_masks = 0;
    for index in 0..db.graphics_count() {
        let (header, primitive) = db.graphics_render_state_header(index)?;
        let state = native::render_state(header, primitive)
            .map_err(|e| format!("shipped graphics {index}: {e}"))?;
        if state.depth_control & 1 == 0 {
            continue;
        }
        stencil_enabled += 1;
        let masks = |value: u32| [((value >> 8) & 0xff) as u8, ((value >> 16) & 0xff) as u8];
        if masks(state.stencil_ref_mask_bf) != masks(state.stencil_ref_mask) {
            differing_back_masks += 1;
        }
    }
    Ok((db.graphics_count(), stencil_enabled, differing_back_masks))
}

fn compile_dump_graphics(
    vk: &backend::VkBackend,
    mut stages: Stages,
    state: FixedState,
    validate: bool,
) -> Result<DumpCompile, String> {
    let kind = graphics_kind(&stages);
    let mesh = stages.iter().any(|(s, _, _)| *s == HwStage::Ms);
    let targets = declared_targets(&state, mesh)
        .ok_or_else(|| format!("declared targets unknown: formats {:?} depth {} topology type {} samples {}", state.rtv_formats, state.dsv_format, state.topology_type, state.samples))?;

    graphics_user_layout(&mut stages);
    let written = written_slots(&stages);
    for (stage, _, opts) in &mut stages {
        if *stage == HwStage::Ps {
            state.pixel_outputs(opts, &targets, written);
        }
    }
    let mut stages = link(stages, &state, &targets);
    pair_recodes(&mut stages, &state, &targets);
    let stage_hashes: Vec<_> = stages.iter().map(Linked::descriptor).collect();
    let key = hash_graphics_vk(&stage_hashes, &state);
    if let Some(cached) = cached_dump(key, kind) {
        return cached;
    }

    let mut vk_stages: Vec<(u32, bool, Vec<u32>)> = Vec::with_capacity(stages.len());
    let mut infos = Vec::with_capacity(stages.len());
    for Linked { recipe, .. } in stages {
        let stage = recipe.stage;
        let opts = &recipe.options;
        let (words, info) = translate_dump_stage(&recipe, validate)?;
        if stage == HwStage::Ms && opts.target.mesh_via_compute {
            let vertex = recipe.stream().map_err(|e| e.to_string())?.vertex(opts);
            infos.push(DumpStage { stage: HwStage::Cs, ..info });
            vk_stages.push((VK_SHADER_STAGE_COMPUTE_BIT, opts.wave64, words));
            infos.push(DumpStage {
                stage: HwStage::Vs,
                native_code_bytes: 0,
                words: vertex.len(),
                validation: validate.then(|| vertex.clone()),
                translate: std::time::Duration::ZERO,
                translate_cpu: std::time::Duration::ZERO,
                program: recipe.id,
                code_array_bytes: 0,
                shape: None,
                isa: None,
            });
            vk_stages.push((VK_SHADER_STAGE_VERTEX_BIT, false, vertex));
        } else {
            infos.push(info);
            vk_stages.push((hw_stage_to_vk(stage), opts.wave64, words));
        }
    }
    compiled_dump(key, kind, infos, |infos| {
        let bits: Vec<u32> = vk_stages.iter().map(|(stage, ..)| *stage).collect();
        vk_stages
            .iter()
            .zip(objects::links(&bits))
            .zip(infos.iter_mut())
            .try_for_each(|(((stage, wave64, words), link), info)| {
                info.isa = compile_dump_object(vk, words, *stage, link, *wave64)?;
                Ok(())
            })
    })
}

fn graphics_kind(stages: &Stages) -> &'static str {
    let has = |wanted: &[HwStage]| stages.iter().any(|(s, _, _)| wanted.contains(s));
    let ps = has(&[HwStage::Ps]);
    match (has(&[HwStage::Ms]), has(&[HwStage::Hs, HwStage::Ls]), has(&[HwStage::Vs, HwStage::Es, HwStage::Gs])) {
        (true, _, _) if ps && has(&[HwStage::As]) => "as+ms+ps",
        (true, _, _) if has(&[HwStage::As]) => "as+ms",
        (true, _, _) if ps => "ms+ps",
        (true, _, _) => "ms",
        (_, true, _) if ps => "tess+ps",
        (_, true, _) => "tess",
        (_, _, true) if ps => "vs+ps",
        (_, _, true) => "vs",
        _ => "ps",
    }
}

fn dump_stream(dir: &std::path::Path) -> Result<StreamPso, String> {
    let desc = std::fs::read(dir.join("desc.bin")).map_err(|e| format!("desc.bin: {e}"))?;
    let pieces: HashMap<usize, Vec<u8>> = std::fs::read_dir(dir)
        .map_err(|e| e.to_string())?
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name().into_string().ok()?;
            let word = name.strip_prefix('w')?.split_once('_')?.0.parse().ok()?;
            Some((word, std::fs::read(entry.path()).ok()?))
        })
        .collect();
    let names = std::fs::read_to_string(dir.join("semantics.txt")).unwrap_or_default();
    let layout = |at: usize| {
        let raw = pieces.get(&(at / 8))?;
        let names: Vec<&str> = names.lines().collect();
        let count = raw.len() / 32;
        let mut out = (count as u32).to_le_bytes().to_vec();
        for (e, name) in raw.as_chunks::<32>().0.iter().zip(names.iter().chain(std::iter::repeat(&""))) {
            out.extend_from_slice(&e[8..32]);
            out.extend_from_slice(&(name.len() as u32).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
        }
        Some(out)
    };
    let stream = parse_stream(&desc, |at| pieces.get(&(at / 8)).map(Vec::as_slice), layout)?;
    stream_pso(&stream, false)
}

#[doc(hidden)]
pub struct PooledPso {
    pso: Box<PipelineState>,
    targets: Option<Targets>,
}

impl PooledPso {
    #[doc(hidden)]
    pub fn first_use(&self) -> bool {
        if self.pso.compute {
            self.pso.compute_bound(false).is_some()
        } else {
            self.targets.is_some_and(|t| self.pso.graphics_bound(&t).is_some())
        }
    }
}

#[doc(hidden)]
pub fn create_dump_pso(dir: &std::path::Path) -> Result<PooledPso, String> {
    let name = dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let pso = stream_state(dump_pso(dir, &name)?, false)?;
    let targets = declared(&pso);
    Ok(PooledPso {
        pso: Box::new(pso),
        targets,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn precomputed_mesh_batch_and_depth_flags_match_state() {
        let make_pso = |stages: Vec<(HwStage, bool)>, state: FixedState| {
            let programs: GraphicsPrograms = stages
                .into_iter()
                .map(|(stage, mesh_rows)| {
                    (stage, CodeBlob::raw(vec![0; 4]), StageInputs { mesh_rows, ..StageInputs::default() })
                })
                .collect();
            let template = GraphicsTemplate::new([0; 2], Arc::default(), programs, FixedStateRef::raw(state));
            PipelineState::graphics(template, InlineStageUsers::default(), true, false, None)
        };
        let mut depth_write = FixedState::default();
        depth_write.depth[0..4].copy_from_slice(&1u32.to_le_bytes());
        depth_write.depth[4..8].copy_from_slice(&1u32.to_le_bytes());

        // Depth-only mesh_rows requires depth write.
        let pso_depth = make_pso(vec![(HwStage::Ms, true)], depth_write.clone());
        assert!(pso_depth.batches_mesh(&Targets { count: 0, ..Targets::default() }));
        assert!(!pso_depth.batches_mesh(&Targets { count: 1, ..Targets::default() }));
        assert!((pso_depth.writes_depth(), pso_depth.writes_stencil(), pso_depth.tests_depth_or_stencil()) == (true, false, true));

        // Independent blend: targets 0..3 opaque, target 3 blended -> batches for count 1..=3, not 4+.
        let mut indep = depth_write.clone();
        indep.blend[4..8].copy_from_slice(&1u32.to_le_bytes()); // IndependentBlendEnable
        indep.blend[8 + 40 * 3..12 + 40 * 3].copy_from_slice(&1u32.to_le_bytes()); // RT[3].BlendEnable
        indep.depth[12..16].copy_from_slice(&1u32.to_le_bytes()); // StencilEnable
        indep.stencil_back_masks = Some([0xff, 0x0f]);
        let pso_pair = make_pso(vec![(HwStage::Ms, true), (HwStage::Ps, false)], indep);
        for (count, want) in [(0, false), (1, true), (3, true), (4, false), (6, false)] {
            assert_eq!(pso_pair.batches_mesh(&Targets { count, ..Targets::default() }), want, "count={count}");
        }
        assert!((pso_pair.writes_depth(), pso_pair.writes_stencil(), pso_pair.tests_depth_or_stencil()) == (true, true, true));

        // No depth test disables color mesh batching and depth/stencil flags.
        let mut no_depth = FixedState::default();
        no_depth.depth[4..8].copy_from_slice(&1u32.to_le_bytes());
        let pso_none = make_pso(vec![(HwStage::Ms, true), (HwStage::Ps, false)], no_depth);
        assert!(!pso_none.batches_mesh(&Targets { count: 6, ..Targets::default() }));
        assert!((pso_none.writes_depth(), pso_none.writes_stencil(), pso_none.tests_depth_or_stencil()) == (false, false, false));

        // Cull / front-face and draw_offsets precomputes match rasterizer state and survive derive().
        let cull_cases = [
            (1u32, 0u32, (0u32, 1u32)), // NONE, CW
            (2u32, 0u32, (1u32, 1u32)), // FRONT, CW
            (3u32, 1u32, (2u32, 0u32)), // BACK, CCW
        ];
        for (cull_mode, ccw, want) in cull_cases {
            let mut st = FixedState::default();
            st.rasterizer[4..8].copy_from_slice(&cull_mode.to_le_bytes());
            st.rasterizer[8..12].copy_from_slice(&ccw.to_le_bytes());
            let programs: GraphicsPrograms = Arc::from([]);
            let template = GraphicsTemplate::new([0x11, 0x22], Arc::default(), programs, FixedStateRef::raw(st));
            let pso = PipelineState::graphics(template, InlineStageUsers::default(), false, false, None);
            assert_eq!(pso.cull_and_front_face(), want, "cull={cull_mode} ccw={ccw}");
            assert_eq!(pso.draw_offsets(), [0x11, 0x22]);
            let derived = pso.derive(pso.graphics_template().unwrap(), FixedStateRef::raw(FixedState::default()), 1);
            assert_eq!(derived.draw_offsets(), [0x11, 0x22]);
        }

        // More than MAX_STAGE_USERS stages is refused with Err instead of panicking.
        let too_many = (0..=MAX_STAGE_USERS)
            .map(|_| (HwStage::Vs, vec![0; 4], StageInputs::default()))
            .collect();
        assert!(build_graphics_pso(too_many, FixedState::default(), false).is_err());
    }

    fn header(poly_offset: [f32; 3], conservative_cntl: u32) -> FixedState {
        let state = native::RenderState {
            blend: [0; 8],
            color_control: 0,
            target_mask: 0,
            clip_cntl: 0,
            mode_cntl: 0,
            poly_offset: poly_offset.map(f32::to_bits),
            depth_control: 0,
            stencil_control: 0,
            stencil_ref_mask: 0,
            stencil_ref_mask_bf: 0,
            conservative_cntl,
        };
        FixedState::from_render_state(&state, 0, 0, 0)
    }

    #[test]
    fn a_shipped_slope_register_becomes_the_vulkan_slope_radv_writes_back() {
        assert_eq!(header([0.003, 29.0, 0.0], 0x10_0000).depth_bias(), (0.0, 0.003, 1.8125));
        assert_eq!(header([0.0, 16.0, 1.0], 0x10_0000).depth_bias(), (1.0, 0.0, 1.0));
    }
}
