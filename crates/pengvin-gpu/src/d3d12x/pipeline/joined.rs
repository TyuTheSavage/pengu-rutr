use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use super::{Binding, CompactCompute, PipelineState, Program, Recipe, store_objects};
use crate::d3d12x::backend;
use crate::d3d12x::objects::Bound;

#[derive(Default)]
pub(super) struct JoinedCell {
    asked: AtomicBool,
    bound: OnceLock<Option<Arc<Binding>>>,
}

impl PipelineState {
    pub(in crate::d3d12x) fn joined_bound(&self) -> Option<&Arc<Binding>> {
        let compute = self.compute_template()?;
        let cell = &compute.joined;
        if let Some(made) = cell.bound.get() {
            return made.as_ref();
        }
        if !cell.asked.swap(true, Ordering::Relaxed) {
            let (program, cell) = (Arc::clone(&compute.program), Arc::clone(cell));
            crate::d3d12x::compiler::specialize(move || {
                let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| make(&program)));
                let _ = cell.bound.set(made.ok().flatten());
            });
        }
        None
    }
}

fn make(program: &CompactCompute) -> Option<Arc<Binding>> {
    let vk = backend::initialized()?;
    let mut recipe = Recipe::compute(program, false);
    if !recipe.options.target.recodes() {
        return None;
    }
    if matches!(recipe.program, Program::Native(_)) {
        recipe.use_title();
    }
    recipe.options.dispatch_rows = true;
    if let Err(why) = pengvin_shader::recode::takes(recipe.source(), &recipe.options) {
        tracing::debug!(program = format_args!("{:08x}", recipe.id), %why, "its dispatches are not joined");
        return None;
    }
    let stage = recipe.make(vk, &mut |_| {}).ok()?;
    if let Err(why) = store_objects(vk, std::slice::from_ref(&stage)) {
        tracing::warn!(%why, "a program of joined dispatches could not be saved");
    }
    let bound = Bound::compute(stage.object).ok()?.of_programs([recipe.id, 0, 0, 0]);
    Some(Binding::new_compute(bound))
}
