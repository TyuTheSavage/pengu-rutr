use super::super::backend::VkBackend;
use super::pipeline::PixelLayout;
use super::{Job, Programs, Ready, StageInput, StageSize, pipeline, prepare};
use pengvin_shader::ShaderOptions;
use pengvin_shader::spirv::MeshTopology;
use pengvin_shader::spirv::family::{MeshFamily, PixelFamily};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

type Key = [u8; 32];
const LIMIT: usize = 620_000;
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Stage {
    Pixel(PixelLayout, bool),
    Mesh,
}

impl Stage {
    fn key(self) -> Key {
        match self {
            Self::Mesh => pipeline::mesh_layout_key(),
            Self::Pixel(layout, wave64) => pipeline::pixel_layout_key(layout, wave64),
        }
    }
    fn limits(self) -> (usize, usize) {
        match self {
            Self::Mesh => (8, 32),
            Self::Pixel(..) => (12, 128),
        }
    }
}

#[derive(Eq, PartialEq, Hash)]
struct Mesh {
    flags: u32,
    next: u32,
    subgroup: Option<u32>,
    users: u8,
    fp: u8,
    group: [u32; 3],
    lds: u32,
    position: u32,
    clip: u32,
    output: u32,
    topology: MeshTopology,
    vertices: u32,
    primitives: u32,
    exports: u32,
    outputs: Option<[u64; 4]>,
}

impl Mesh {
    fn of(input: StageInput, opts: &ShaderOptions) -> Self {
        Self {
            flags: input.flags(),
            next: input.link.next_stage,
            subgroup: input.subgroups.required_size,
            users: opts.user_sgpr_count,
            fp: opts.float_mode,
            group: opts.workgroup_size,
            lds: opts.lds_bytes,
            position: opts.vs_pos_format,
            clip: opts.vs_clip_cntl,
            output: opts.vs_out_config,
            topology: opts.mesh_topology,
            vertices: opts.mesh_max_vertices,
            primitives: opts.mesh_max_primitives,
            exports: opts.ngg_es_verts,
            outputs: pipeline::mesh_outputs(input, opts),
        }
    }
}

#[derive(Eq, PartialEq, Hash)]
enum Interface {
    Pixel(Pixel),
    Mesh(Mesh),
}

#[derive(Eq, PartialEq, Hash)]
struct Pixel {
    io: Option<pengvin_shader::spirv::PixelIo>,
    layout: PixelLayout,
    flags: u32,
    next: u32,
    subgroup: Option<u32>,
    wave64: bool,
    fp: u8,
    base: u32,
    users: u8,
    color_mask: u32,
    color_format: u32,
    control: u32,
    barycentrics: u32,
    inputs: u32,
    interpolators: Vec<u32>,
    split: Vec<(u8, u8)>,
    colors: [u8; 8],
    depth: u32,
    depth_control: u32,
    dual: bool,
    sample: bool,
}

impl Pixel {
    fn of(input: StageInput, layout: PixelLayout, code: &[u8], opts: &ShaderOptions) -> Self {
        Self {
            io: pipeline::pixel_io(input, code, opts),
            layout,
            flags: input.flags(),
            next: input.link.next_stage,
            subgroup: input.subgroups.required_size,
            base: opts.user_sgpr_base,
            users: opts.user_sgpr_count,
            color_mask: opts.ps_shader_mask,
            color_format: opts.ps_col_format,
            control: opts.ps_in_control,
            barycentrics: opts.ps_baryc_cntl,
            wave64: opts.wave64,
            fp: opts.float_mode,
            inputs: opts.ps_input_addr,
            interpolators: opts.ps_input_cntl.clone(),
            split: opts.ps_input_splits.clone(),
            colors: opts.ps_output_kinds,
            depth: opts.ps_z_format,
            depth_control: opts.db_shader_control,
            dual: opts.ps_dual_source,
            sample: opts.ps_per_sample,
        }
    }
}

impl Ready {
    fn mesh<R>(
        &self,
        vk: &VkBackend,
        visit: impl FnOnce(StageInput, &[u8], &ShaderOptions) -> R,
    ) -> Option<R> {
        match self {
            Self::Shipped(s) => s.mesh_member(vk, visit),
            Self::Variant(pso, targets) => pso.mesh_member(targets, vk, visit),
            _ => None,
        }
    }

    fn pixel<R>(
        &self,
        vk: &VkBackend,
        visit: impl FnOnce(StageInput, PixelLayout, &[u8], &ShaderOptions) -> R,
    ) -> Option<R> {
        match self {
            Self::Shipped(s) => s.pixel_member(vk, visit),
            Self::Variant(pso, targets) => pso.pixel_member(targets, vk, visit),
            _ => None,
        }
    }
}

struct Member {
    input: StageInput,
    jobs: Vec<Job>,
    bytes: usize,
}

struct Batch {
    stage: Stage,
    inputs: Vec<StageInput>,
    jobs: Vec<Job>,
    key: Key,
    ready: OnceLock<u128>,
    native: Vec<OnceLock<Option<StageSize>>>,
}

impl Batch {
    fn stored(&self, vk: &VkBackend, members: &[StageInput]) -> bool {
        match self.stage {
            Stage::Pixel(..) => vk.stored_pixel_family(members, &self.stage.key()).is_some(),
            Stage::Mesh => vk.stored_mesh_family(members).is_some(),
        }
    }

    fn build(&self, programs: &Programs, vk: &VkBackend) -> Option<u128> {
        if self.stored(vk, &self.inputs) {
            return Some(u128::MAX);
        }
        let recording = pengvin_shader::dependencies::Recording::start();
        let mut pixel = match self.stage {
            Stage::Pixel(layout, _) => Some(PixelFamily::new(vk.pixel_derivatives()?, layout)),
            Stage::Mesh => None,
        };
        let mut mesh = MeshFamily::default();
        let mut members = Vec::with_capacity(self.inputs.len());
        let mut program = None;
        let mut accepted = 0u128;
        let minimum = self.stage.limits().0;
        for (index, (&job, expected)) in self.jobs.iter().zip(&self.inputs).enumerate() {
            if members.len() + self.inputs.len() - index < minimum {
                return None;
            }
            let Ok(member) = prepare(programs, job) else {
                continue;
            };
            let id = match self.stage {
                Stage::Pixel(layout, wave64) => member.pixel(vk, |input, actual, code, opts| {
                    if input != *expected || actual != layout || opts.wave64 != wave64 {
                        return None;
                    }
                    pixel.as_mut()?.try_add(code, opts).ok()?;
                    Some(pengvin_shader::spirv::program_id(code))
                }),
                Stage::Mesh => member.mesh(vk, |input, code, opts| {
                    if input != *expected {
                        return None;
                    }
                    mesh.try_add(code, opts).ok()?;
                    Some(pengvin_shader::spirv::program_id(code))
                }),
            };
            if let Some(Some(id)) = id {
                program.get_or_insert(id);
                members.push(*expected);
                accepted |= 1u128 << index;
            }
        }
        if members.len() < minimum {
            return None;
        }
        if members.len() < self.inputs.len() && self.stored(vk, &members) {
            return Some(accepted);
        }
        let program = program?;
        let linked = match pixel {
            Some(family) => family.link(),
            None => mesh.link(),
        }
        .ok()?;
        if linked.words.len() > LIMIT {
            return None;
        }
        let trace = recording.finish();
        match self.stage {
            Stage::Mesh => pipeline::keep_mesh_family(vk, &members, linked, program, trace),
            Stage::Pixel(..) => {
                pipeline::keep_pixel_family(vk, &members, &self.stage.key(), linked, program, trace)
            }
        }
        .ok()?;
        Some(accepted)
    }
}

struct Assignment {
    key: Key,
    index: usize,
    batch: Arc<Batch>,
}

impl Assignment {
    fn accepted(&self) -> Option<bool> {
        self.batch
            .ready
            .get()
            .map(|mask| mask & (1u128 << self.index) != 0)
    }
}

#[derive(Default)]
struct Draw {
    mesh: Option<Assignment>,
    pixel: Option<Assignment>,
}

impl Draw {
    fn entries(&self) -> impl Iterator<Item = &Assignment> {
        self.mesh.iter().chain(self.pixel.iter())
    }
}

#[derive(Default)]
pub(super) struct Groups {
    jobs: HashMap<Job, Draw>,
    price_fallbacks: AtomicBool,
}

impl Groups {
    pub(super) fn plan(programs: &Programs, vk: &VkBackend, jobs: &[Job], first: usize) -> Self {
        let mut groups = Self::default();
        let derivatives = vk.pixel_derivatives();
        let mesh = vk.mesh_families_supported();
        if derivatives.is_none() && !mesh {
            return groups;
        }
        let mut native = HashSet::new();
        let mut buckets = HashMap::<Interface, HashMap<Key, Member>>::new();
        for (n, &job) in jobs.iter().enumerate() {
            if !matches!(
                job,
                Job::Graphics(_) | Job::Files(..) | Job::Pair(..) | Job::Use(_) | Job::Shadow(_)
            ) {
                continue;
            }
            let Ok(ready) = prepare(programs, job) else {
                continue;
            };
            if n < first || matches!(job, Job::Use(_) | Job::Shadow(_)) {
                ready.objects(vk, &mut |key, _| {
                    native.insert(key);
                });
                continue;
            }
            let mut include = |class: Interface, input: StageInput, bytes: usize| {
                let key = input.key();
                if native.contains(&key) {
                    return;
                }
                buckets
                    .entry(class)
                    .or_default()
                    .entry(key)
                    .or_insert_with(|| Member {
                        input,
                        jobs: Vec::new(),
                        bytes,
                    })
                    .jobs
                    .push(job);
            };
            if let Some(derivatives) = derivatives {
                ready.pixel(vk, |input, layout, code, opts| {
                    if code.len() >= 4096 && derivatives.allows(opts) {
                        include(
                            Interface::Pixel(Pixel::of(input, layout, code, opts)),
                            input,
                            code.len(),
                        );
                    }
                });
            }
            if mesh {
                ready.mesh(vk, |input, code, opts| {
                    if code.len() >= 2048 {
                        include(Interface::Mesh(Mesh::of(input, opts)), input, code.len());
                    }
                });
            }
        }
        for (class, entries) in buckets {
            let stage = match class {
                Interface::Pixel(ps) => Stage::Pixel(ps.layout, ps.wave64),
                Interface::Mesh(_) => Stage::Mesh,
            };
            let (min, max) = stage.limits();
            if entries.len() < min {
                continue;
            }
            let mut members: Vec<_> = entries
                .into_iter()
                .filter(|(key, _)| !native.contains(key) && !vk.object_is_stored(key))
                .collect();
            if members.len() < min {
                continue;
            }
            members.sort_unstable_by_key(|(key, m)| (std::cmp::Reverse(m.bytes), *key));
            let size = members.len().div_ceil(members.len().div_ceil(max));
            for chunk in members.chunks(size) {
                let mut hash = blake3::Hasher::new();
                hash.update(b"graphics family");
                hash.update(&stage.key());
                for (key, _) in chunk {
                    hash.update(key);
                }
                let batch = Arc::new(Batch {
                    stage,
                    inputs: chunk.iter().map(|(_, m)| m.input).collect(),
                    jobs: chunk.iter().map(|(_, m)| m.jobs[0]).collect(),
                    key: *hash.finalize().as_bytes(),
                    ready: OnceLock::new(),
                    native: chunk.iter().map(|_| OnceLock::new()).collect(),
                });
                for (index, (key, m)) in chunk.iter().enumerate() {
                    for &job in &m.jobs {
                        let draw = groups.jobs.entry(job).or_default();
                        let slot = match stage {
                            Stage::Mesh => &mut draw.mesh,
                            Stage::Pixel(..) => &mut draw.pixel,
                        };
                        *slot = Some(Assignment {
                            key: *key,
                            index,
                            batch: Arc::clone(&batch),
                        });
                    }
                }
            }
        }
        groups
    }

    pub(super) fn delayed(&self, job: Job) {
        if let Some(draw) = self.jobs.get(&job)
            && draw.entries().any(|slot| slot.accepted() == Some(false))
        {
            self.price_fallbacks.store(true, Ordering::Relaxed);
        }
    }

    pub(super) fn objects(
        &self,
        job: Job,
        ready: &Ready,
        vk: &VkBackend,
        visit: &mut pipeline::EachObject<'_>,
    ) -> Option<usize> {
        let Some(draw) = self.jobs.get(&job) else {
            ready.objects(vk, visit);
            return None;
        };
        let mut fallback = None;
        ready.objects(vk, &mut |key, words| {
            let Some(slot) = draw.entries().find(|slot| slot.key == key) else {
                return visit(key, words);
            };
            let batch = &slot.batch;
            if let Some(accepted) = slot.accepted() {
                if accepted || vk.object_is_stored(&key) {
                    return;
                }
                if self.price_fallbacks.load(Ordering::Relaxed)
                    && let Some(size) = batch.native[slot.index].get_or_init(|| {
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(words))
                            .ok()
                            .flatten()
                    })
                {
                    if !size
                        .spirv_key
                        .is_some_and(|sk| vk.object_is_stored_by_spirv(&sk))
                    {
                        fallback = fallback.max(Some(size.words));
                    }
                    return;
                }
            }
            visit(batch.key, &|| {
                Some(StageSize {
                    words: LIMIT,
                    barrier: matches!(batch.stage, Stage::Mesh),
                    spirv_key: Some(batch.key),
                })
            });
        });
        fallback
    }

    pub(super) fn ensure(&self, programs: &Programs, job: Job) {
        let Some(draw) = self.jobs.get(&job) else {
            return;
        };
        for slot in draw.entries() {
            slot.batch.ready.get_or_init(|| {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let vk = super::super::backend::get()?;
                    slot.batch.build(programs, vk)
                }))
                .ok()
                .flatten()
                .unwrap_or(0)
            });
        }
    }
}
