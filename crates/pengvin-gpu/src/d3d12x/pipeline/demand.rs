use super::*;
use crate::d3d12x::compiler;

pub(super) fn draw(
    vk: &'static backend::VkBackend,
    template: &GraphicsTemplate,
    (targets, mip_bias): (Targets, i16),
    key: [u8; 32],
    plan: &[Planned],
    make: &mut MakeStage<'_>,
    mut select: impl FnMut(&Planned) -> Option<MadeStage>,
) -> Result<Vec<MadeStage>, Refusal> {
    let registry = objects::Registry::global();
    if plan.len() < 2
        || !backend::shader_target().nvk_ir
        || objects::warm::background()
        || plan
            .iter()
            .filter(|p| !registry.has_stage(&p.input.key()))
            .nth(1)
            .is_none()
    {
        return plan
            .iter()
            .map(|p| select(p).map_or_else(|| make(p), Ok))
            .collect();
    }
    let ready: smallvec::SmallVec<[Option<MadeStage>; 3]> = plan.iter().map(&mut select).collect();
    let partner = plan
        .iter()
        .enumerate()
        .filter(|&(index, p)| {
            ready[index].is_none()
                && matches!(p.source, Source::Title(_))
                && !objects::warm::current_ready(vk, &p.input)
        })
        .nth(1);
    let offered = partner.and_then(|(index, &expected)| {
        let programs = Arc::clone(&template.programs);
        let state = template.state.clone();
        let slot = compiler::offer_stage(move || {
            let staging = Staging::new(&programs, &state, &targets, mip_bias);
            if staging.key() != key {
                return None;
            }
            staging
                .stages(
                    vk,
                    || key,
                    |plan, make| {
                        let planned = plan.get(index)?;
                        (*planned == expected).then(|| make(planned))
                    },
                )
                .ok()
                .flatten()
        })?;
        Some((index, slot))
    });
    let mut stages = Vec::with_capacity(plan.len());
    for (index, (planned, stage)) in plan.iter().zip(ready).enumerate() {
        if let Some(stage) = stage {
            stages.push(stage);
            continue;
        }
        if let Some((at, slot)) = &offered
            && index == *at
        {
            let start = std::time::Instant::now();
            let waiting = slot.get().is_none();
            if let Some(result) = slot.get_or_init(|| None) {
                let mut stage = (*result).clone()?;
                stage.took = start.elapsed();
                if waiting && matches!(stage.made, Made::Registry | Made::Shared) {
                    compiler::title_shader_ready();
                }
                stages.push(stage);
                continue;
            }
        }
        stages.push(make(planned)?);
    }
    Ok(stages)
}
