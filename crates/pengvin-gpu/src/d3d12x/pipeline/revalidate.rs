use super::*;
use super::objects::warm::{Inspection, Missing};

pub(in crate::d3d12x) fn revalidate_compute(
    vk: &backend::VkBackend,
    cs: &NativeProgram,
    counted: bool,
    scan: &mut Inspection,
) -> bool {
    let recipe = Recipe::compute(cs, counted);
    let input = recipe.input(vk);
    scan.fallback |= matches!(recipe.program, Program::Native(_));
    scan.revalidate(vk, &input, recipe.id, || cached(&recipe, input.translation))
}

impl Shipped {
    pub(in crate::d3d12x) fn revalidate(&self, vk: &backend::VkBackend, scan: &mut Inspection) -> bool {
        self.pso.revalidate_variant(vk, &self.targets, scan)
    }
}

impl PipelineState {
    pub(in crate::d3d12x) fn revalidate_variant(
        &self,
        vk: &backend::VkBackend,
        targets: &Targets,
        scan: &mut Inspection,
    ) -> bool {
        let Some(template) = self.graphics_template() else { return false };
        let staging = template.staging(targets);
        let plan = staging.plan(vk);
        let mut ready = !plan.is_empty();
        for stage in plan {
            let program = match stage.source {
                Source::Title(at) | Source::MeshVertex(at) => staging.staged[at].recipe.id,
                Source::Rect { .. } => 0,
            };
            ready &= scan.revalidate(vk, &stage.input, program, || {
                planned_spirv(&staging.staged, stage.source).unwrap_or_else(|_| objects::Spirv::plain(Err(String::new())))
            });
        }
        ready
    }
}

pub(in crate::d3d12x) fn precompile_object(vk: &backend::VkBackend, stage: Missing) -> (Built, Option<Refusal>) {
    let Missing { input, program, .. } = stage;
    let name = || format!("{:x}:{program:08x}", input.stage);
    let _naming = backend::naming(|| {
        format!("key={} programs={}", crate::d3d12x::precompile::hex(&input.translation), name())
    });
    let start = std::time::Instant::now();
    let result = objects::stage(
        &OfProgram { vk, program },
        &input,
        &|key| vk.stored_object(key),
        &|content| vk.stored_object_by_spirv(content),
        &|| stage.module(),
    );
    match result {
        Ok((object, made)) => {
            if made == Made::DeltaBinary {
                vk.record_delta_hit();
            }
            stored(vk, name, &[MadeStage { object, made, took: start.elapsed(), program }])
        }
        Err(why) => (Built::Failed, Refusal::new(name(), Why::Driver(why))),
    }
}
