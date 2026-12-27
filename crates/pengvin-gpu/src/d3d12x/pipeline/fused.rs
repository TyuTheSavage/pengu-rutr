use std::hash::Hash;
use std::sync::Arc;
use std::time::Instant;

use pengvin_shader::dependencies;
use pengvin_shader::lane::fuse::{Program as Part, Relation, VERSION, fuse};
use pengvin_shader::native::StageIo;

use super::{
    Binding, Blake3Feed, Bound, CompactCompute, Made, MadeStage, Program, Recipe, StageInput,
    VK_SHADER_STAGE_COMPUTE_BIT, backend, compute_options, objects, store_objects,
};
use crate::d3d12x::compiler;

pub(in crate::d3d12x) fn fused(programs: &[Arc<CompactCompute>], relation: &Relation) -> Result<Arc<Binding>, String> {
    let vk = backend::initialized().ok_or("no device")?;
    let card = pengvin_core::gpu::nvidia::plan().ok_or("no plan of the card")?;
    let lead = programs.get(usize::from(relation.lead)).ok_or("no program leads")?;
    let threads = match &lead.io {
        StageIo::Cs(io) => io.threads.iter().map(|&n| n.max(1)).product::<u32>(),
        _ => return Err("a program that is not compute".into()),
    };
    let recipes: Vec<Recipe<'_>> =
        programs.iter().map(|program| Recipe::resolve(program.patched(), program.stage, compute_options(program.as_ref(), false))).collect();
    if recipes.iter().any(|recipe| matches!(recipe.program, Program::Native(_))) {
        return Err("a program with a shader of its own for the card".into());
    }
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"fused-passes");
    hasher.update(&VERSION.to_le_bytes());
    for word in [card.sm, card.warps_per_sm, card.shared_bytes] {
        hasher.update(&word.to_le_bytes());
    }
    relation.hash(&mut Blake3Feed(&mut hasher));
    for recipe in &recipes {
        hasher.update(&recipe.translation());
    }
    let input = StageInput {
        translation: *hasher.finalize().as_bytes(),
        stage: VK_SHADER_STAGE_COMPUTE_BIT,
        link: objects::Link::default(),
        subgroups: vk.shader_object_subgroups(VK_SHADER_STAGE_COMPUTE_BIT, lead.wave64),
    };
    let started = Instant::now();
    let translate = || {
        let parts: Vec<Part<'_>> = recipes.iter().map(|recipe| Part { code: recipe.source(), opts: &recipe.options }).collect();
        let warps = |registers, shared| card.resident_warps(threads, registers, shared);
        let (made, trace) = dependencies::trace(|| fuse(&parts, relation, &warps));
        let mut module = match made {
            Ok(module) => module,
            Err(why) => return objects::Spirv::plain(Err(why.0)),
        };
        let mut numbered = 0;
        backend::bind_literals(&mut module.words, &module.literal_samplers, |_, _| numbered += 1);
        if numbered != module.literal_samplers.len() {
            return objects::Spirv::plain(Err("a sampler with no number yet".into()));
        }
        objects::Spirv::recorded(module.words, &trace, &[])
    };
    let (object, made) = objects::stage(
        vk,
        &input,
        &|key| vk.stored_object(key),
        &|key| vk.stored_object_by_spirv(key),
        &translate,
    )?;
    let program = lead.code.program_id();
    if made != Made::Registry {
        compiler::built(true, made != Made::Compiled);
    }
    let stage = MadeStage { object, made, took: started.elapsed(), program };
    if let Err(why) = store_objects(vk, std::slice::from_ref(&stage)) {
        tracing::warn!(%why, "a shader of joined passes could not be saved");
    }
    Ok(Binding::new_compute(Bound::compute(stage.object)?.of_programs([program, 0, 0, 0])))
}
