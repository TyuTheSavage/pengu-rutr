use std::sync::Arc;

use super::{Binding, Bound, CompactCompute, DrawState, Made, Recipe, backend, objects, store_objects};
use crate::d3d12x::compiler;

impl Binding {
    #[inline]
    pub(crate) fn may_specialize(&self) -> bool {
        self.bound.pending_batch
    }

    #[inline]
    pub(crate) fn needs_recheck(&self) -> bool {
        self.specialized.get().is_some()
    }

    fn new(bound: Bound, draw: Option<Box<DrawState>>, draw_state_id: u32) -> Arc<Self> {
        Arc::new(Self {
            specialized: Default::default(),
            order: Default::default(),
            hits: Default::default(),
            material_calls: Default::default(),
            material: Default::default(),
            draw_state_id,
            bound,
            draw,
        })
    }

    pub(super) fn new_compute(bound: Bound) -> Arc<Self> {
        Self::new(bound, None, 0)
    }

    pub(super) fn new_graphics(bound: Bound, state: DrawState, draw_state_id: u32) -> Arc<Self> {
        Self::new(bound, Some(Box::new(state)), draw_state_id)
    }

    pub(super) fn specialize_compute(self: &Arc<Self>, program: Arc<CompactCompute>, counted: bool) {
        if !objects::warm::listing() {
            return;
        }
        let shared = Arc::downgrade(self);
        compiler::specialize(move || {
            let (Some(shared), Some(vk)) = (shared.upgrade(), backend::initialized()) else { return };
            let mut recipe = Recipe::compute(program.as_ref(), counted);
            let Ok(stage) = recipe.make(vk, &mut |_| {}) else { return };
            let Some(bound) = recipe.bind(Arc::clone(&stage.object), shared.bound.programs()) else { return };
            if stage.made != Made::Registry {
                compiler::built(true, stage.made != Made::Compiled);
            }
            let _ = shared.specialized.set(Self::new_compute(bound));
            if let Err(why) = store_objects(vk, &[stage]) {
                tracing::warn!(%why, "a specialized shader could not be saved");
            }
        });
    }
}
