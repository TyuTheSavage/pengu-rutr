use std::sync::Arc;
use std::time::Instant;

use pengvin_shader::dependencies::{self, Trace};
use pengvin_shader::spirv::family::{ComputeFamily, LinkedFamily, resolve_prefix};
use pengvin_shader::spirv::program_id;
use pengvin_shader::{ShaderOptions, ShaderStage};

use super::{
    Binding, Bound, CompactCompute, DrawState, GraphicsTemplate, GraphicsVariant, Targets,
};
use super::{
    Built, EachObject, HwStage, Made, MadeStage, NativeProgram, Refusal, StageInput, StageIo,
    StageSize, VK_SHADER_STAGE_COMPUTE_BIT, Why, backend, compute_key, compute_options,
    compute_stage_input, objects, store_objects,
};
use super::{Program, Recipe};

const MAX_WORDS: usize = 620_000;

pub(super) fn eligible(recipe: &Recipe<'_>) -> bool {
    let opts = &recipe.options;
    opts.stage == ShaderStage::Compute
        && !opts.wave64
        && opts.workgroup_size == [32, 1, 1]
        && !opts.dispatch_threads
        && opts.variants.is_none()
        && ordinary(recipe)
}

pub(super) fn ordinary(recipe: &Recipe<'_>) -> bool {
    let opts = &recipe.options;
    opts.target.nvidia_shapes
        && opts.probe.is_none()
        && opts.harness.is_none()
        && opts.card_check.is_none()
        && opts.card_range.is_none()
        && opts.rq_part_off.is_none()
        && !opts.long_sun_depth
        && !opts.separate_sun_depth
        && matches!(recipe.program, Program::Title)
}

fn candidate(cs: &NativeProgram) -> Option<(&[u8], ShaderOptions)> {
    let StageIo::Cs(io) = &cs.io else { return None };
    if cs.stage != HwStage::Cs || cs.wave64 || io.threads != [32, 1, 1] {
        return None;
    }
    let code = &cs.code;
    let prefix = resolve_prefix(code)?;
    let recipe = Recipe::resolve(code.as_slice(), cs.stage, compute_options(cs, false));
    eligible(&recipe).then_some((prefix, recipe.options))
}

pub(crate) fn family_candidate(cs: &NativeProgram) -> Option<[u8; 32]> {
    let (prefix, _) = candidate(cs)?;
    Some(*blake3::hash(prefix).as_bytes())
}

pub(crate) fn family_key(members: &[&NativeProgram]) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(b"compute-family-v1");
    for cs in members {
        h.update(&compute_key(cs, false));
    }
    *h.finalize().as_bytes()
}

pub(crate) fn family_objects(
    vk: &backend::VkBackend,
    members: &[&NativeProgram],
    visit: &mut EachObject<'_>,
) {
    let input = StageInput {
        translation: family_key(members),
        stage: VK_SHADER_STAGE_COMPUTE_BIT,
        link: objects::Link::default(),
        subgroups: vk.shader_object_subgroups(VK_SHADER_STAGE_COMPUTE_BIT, false),
    };
    visit(input.key(), &|| {
        Some(StageSize {
            words: MAX_WORDS,
            barrier: false,
            spirv_key: None,
        })
    });
}

fn link(members: &[&NativeProgram], options: Vec<ShaderOptions>) -> Result<LinkedFamily, Why> {
    let _timer = pengvin_core::measurement::instruments::sum_ns("shader.translate_ns");
    let linked = std::panic::catch_unwind(|| {
        let mut family = ComputeFamily::default();
        for (cs, opts) in members.iter().zip(options) {
            family.add(&cs.code, &opts)?;
        }
        family.link()
    })
    .map_err(|_| Why::Translation("the compute family linker panicked".into()))?
    .map_err(|error| Why::Translation(error.to_string()))?;
    if linked.words.len() > MAX_WORDS {
        return Err(Why::Translation(
            "the compute family exceeded its size estimate".into(),
        ));
    }
    Ok(linked)
}

fn build(members: &[&NativeProgram]) -> Result<Built, Why> {
    if !(2..=32).contains(&members.len()) {
        return Err(Why::Unbuilt("a compute family needs 2 to 32 programs"));
    }
    let vk = backend::get().ok_or(Why::Unbuilt("no device"))?;
    let mut prefix = None;
    let mut options = Vec::with_capacity(members.len());
    let mut inputs = Vec::with_capacity(members.len());
    for cs in members {
        let (entry, opts) = candidate(cs).ok_or(Why::Unbuilt("not a compute family candidate"))?;
        if prefix.replace(entry).is_some_and(|prior| prior != entry) {
            return Err(Why::Unbuilt(
                "the compute programs have different entry code",
            ));
        }
        options.push(opts);
        inputs.push(compute_stage_input(vk, cs, false));
    }
    if vk.stored_compute_family(&inputs).is_some() {
        return Ok(Built::Cached);
    }
    if !vk.keeps_objects() {
        return Err(Why::NotStored(
            "the compute family needs a persistent object store",
        ));
    }
    let started = Instant::now();
    let (linked, trace) = dependencies::trace(|| link(members, options));
    let LinkedFamily {
        mut words,
        table,
        literal_samplers,
        ..
    } = linked?;
    for literal in literal_samplers {
        let dest = words
            .get_mut(literal.word_offset)
            .ok_or_else(|| Why::Translation("invalid sampler offset".into()))?;
        *dest = vk
            .descriptors
            .literal_sampler_slot(literal.ssharp, literal.compare)
            .filter(|&slot| slot >= 2)
            .ok_or(Why::NotStored("a compute family sampler was not kept"))?;
    }
    let family = vk
        .compute_family(&inputs, &words, &table)
        .map_err(|error| Why::Translation(error.to_string()))?;
    drop(table);
    let _naming = backend::naming(|| {
        format!(
            "key={} programs={}",
            crate::d3d12x::precompile::hex(&family.input.translation),
            programs(members)
        )
    });
    let stage = family_object(vk, &family.input, words, trace, program_id(&members[0].code), started)?;
    let made = stage.made;
    store_objects(vk, &[stage]).map_err(|why| {
        tracing::warn!(%why, "a compute family binary was not stored");
        Why::NotStored("a compute family binary was not stored")
    })?;
    vk.store_compute_family(&family).map_err(|why| {
        tracing::warn!(%why, "a compute family table or alias was not stored");
        Why::NotStored("a compute family table or alias was not stored")
    })?;
    Ok(if made == Made::Compiled {
        Built::Compiled
    } else {
        Built::Cached
    })
}

fn graphics_samplers(vk: &backend::VkBackend, linked: &mut LinkedFamily) -> Result<(), Why> {
    for literal in &linked.literal_samplers {
        let dest = linked
            .words
            .get_mut(literal.word_offset)
            .filter(|word| **word == 0)
            .ok_or_else(|| Why::Translation("invalid sampler offset".into()))?;
        *dest = vk
            .descriptors
            .literal_sampler_slot(literal.ssharp, literal.compare)
            .filter(|&slot| slot >= 2)
            .ok_or(Why::NotStored("a graphics family sampler was not kept"))?;
    }
    Ok(())
}

pub(crate) fn keep_pixel_family(
    vk: &backend::VkBackend,
    inputs: &[StageInput],
    layout: &[u8; 32],
    mut linked: LinkedFamily,
    program: u32,
    trace: Trace,
) -> Result<(), Why> {
    let started = Instant::now();
    graphics_samplers(vk, &mut linked)?;
    let LinkedFamily { words, table, .. } = linked;
    let family = vk
        .pixel_family(inputs, &words, &table, layout)
        .map_err(|error| Why::Translation(error.to_string()))?;
    drop(table);
    let stage = family_object(vk, &family.input, words, trace, program, started)?;
    store_objects(vk, &[stage])
        .map_err(|_| Why::NotStored("a pixel family binary was not stored"))?;
    vk.store_pixel_family(&family)
        .map_err(|_| Why::NotStored("a pixel family table or alias was not stored"))
}

pub(crate) fn keep_mesh_family(
    vk: &backend::VkBackend,
    inputs: &[StageInput],
    mut linked: LinkedFamily,
    program: u32,
    trace: Trace,
) -> Result<(), Why> {
    let started = Instant::now();
    if linked.words.len() > MAX_WORDS {
        return Err(Why::Unbuilt("unsupported mesh family"));
    }
    graphics_samplers(vk, &mut linked)?;
    let LinkedFamily { words, table, .. } = linked;
    let family = vk
        .mesh_family(inputs, &words, &table)
        .map_err(|error| Why::Translation(error.to_string()))?;
    drop(table);
    let stage = family_object(vk, &family.input, words, trace, program, started)?;
    store_objects(vk, &[stage])
        .map_err(|_| Why::NotStored("a mesh family binary was not stored"))?;
    vk.store_mesh_family(&family)
        .map_err(|_| Why::NotStored("a mesh family table or alias was not stored"))
}

fn family_object(
    vk: &backend::VkBackend,
    input: &StageInput,
    words: Vec<u32>,
    trace: Trace,
    program: u32,
    started: Instant,
) -> Result<MadeStage, Why> {
    let spirv = objects::Spirv::recorded(words, trace, &[]);
    let (object, made) =
        objects::stage(vk, input, &|key| vk.stored_object(key), &|key| vk.stored_object_by_spirv(key), &|| {
            Arc::clone(&spirv)
        })
        .map_err(Why::Driver)?;
    Ok(MadeStage {
        object,
        made,
        took: started.elapsed(),
        program,
    })
}

fn programs(members: &[&NativeProgram]) -> String {
    members
        .iter()
        .map(|cs| format!("Cs-{:08x}", program_id(&cs.code)))
        .collect::<Vec<_>>()
        .join("+")
}

pub(crate) fn build_family(members: &[&NativeProgram]) -> (Built, Option<Refusal>) {
    match build(members) {
        Ok(built) => (built, None),
        Err(why) => (Built::Failed, Refusal::new(programs(members), why)),
    }
}

impl Binding {
    #[inline]
    pub(crate) fn may_specialize(&self) -> bool {
        self.promotion.pending()
            || !self.draw_variant.is_empty()
            || self.bound.pending_batch
            || self.bound.variant().is_some_and(objects::ComputeVariant::has_table)
    }

    pub(super) fn new_compute(bound: Bound) -> Arc<Self> {
        Arc::new(Self {
            promotion: Default::default(),
            specialized: Default::default(),
            draw_variant: GraphicsVariant::default(),
            draw_state_id: 0,
            bound,
            draw: None,
        })
    }

    pub(super) fn new_graphics(bound: Bound, state: DrawState, draw_state_id: u32, draw_variant: GraphicsVariant) -> Arc<Self> {
        Arc::new(Self {
            promotion: Default::default(),
            specialized: Default::default(),
            draw_variant,
            draw_state_id,
            bound,
            draw: Some(Box::new(state)),
        })
    }

    fn specialize(
        self: &Arc<Self>,
        build: impl FnOnce(&backend::VkBackend, &Self) -> Option<(Bound, Vec<MadeStage>, [u8; 32])>
        + Send
        + 'static,
    ) {
        if !objects::warm::listing() {
            return;
        }
        let ticket = if self.promotion.pending() {
            let Some(ticket) = self.promotion.claim() else { return };
            Some(ticket)
        } else {
            None
        };
        let shared = Arc::downgrade(self);
        crate::d3d12x::compiler::specialize(move || {
            let Some(shared) = shared.upgrade() else {
                return;
            };
            let Some(vk) = backend::initialized() else {
                return;
            };
            let Some((bound, stages, key)) = build(vk, &shared) else {
                return;
            };
            let next = match shared.draw.as_deref() {
                Some(&state) => Self::new_graphics(bound, state, shared.draw_state_id, GraphicsVariant::default()),
                None => Self::new_compute(bound),
            };
            for stage in &stages {
                if stage.made != Made::Registry {
                    crate::d3d12x::compiler::built(true, stage.made != Made::Compiled);
                }
            }
            if shared.specialized.set(next).is_ok() && let Some(ticket) = &ticket {
                ticket.completed();
            }
            if let Err(why) = store_objects(vk, &stages) {
                tracing::warn!(%why, "a specialized shader could not be saved");
            } else if ticket.is_some() && let Some(catalog) = &vk.object_store.catalog {
                let objects: Vec<_> = stages.iter().map(|stage| *stage.object.key()).collect();
                if objects.iter().all(|object| vk.object_is_stored(object)) {
                    catalog.job(&key, &objects, 0, crate::d3d12x::object_store::catalog::Outcome::Ready);
                }
            }
        });
    }

    pub(super) fn specialize_compute(self: &Arc<Self>, program: Arc<CompactCompute>, counted: bool) {
        self.specialize(move |vk, shared| {
            let mut recipe = Recipe::compute(&program, counted);
            let stage = recipe.make(vk, &mut |_| {}).ok()?;
            let bound = recipe.bind(Arc::clone(&stage.object), shared.bound.programs())?;
            Some((bound, vec![stage], recipe.key()))
        });
    }

    pub(super) fn specialize_graphics(
        self: &Arc<Self>,
        template: &GraphicsTemplate,
        targets: Targets,
        mip_bias: i16,
    ) {
        let programs = Arc::clone(&template.programs);
        let state = template.state.clone();
        self.specialize(move |vk, shared| {
            let staging = super::Staging::new(&programs, &state, &targets, mip_bias);
            let key = staging.key();
            let stages = staging
                .stages(vk, || key, |plan, make| {
                    plan.iter().map(make).collect::<Result<Vec<_>, _>>()
                })
                .ok()?
                .ok()?;
            let mut objects: Vec<_> = stages.iter().map(|stage| Arc::clone(&stage.object)).collect();
            let stream = if let Some((layout, _)) = shared.bound.mesh_stream() {
                let at = objects.iter().position(|stage| stage.stage() == VK_SHADER_STAGE_COMPUTE_BIT)?;
                Some((layout, objects.remove(at)))
            } else {
                None
            };
            let mut bound = Bound::graphics(vk.stage_set(), objects)
                .ok()?
                .with_stream(stream)
                .of_programs(shared.bound.programs());
            bound.timed_pixel = shared.bound.timed_pixel;
            Some((bound, stages, key))
        });
    }
}
