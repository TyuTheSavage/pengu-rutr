use std::sync::Arc;

use super::super::pipeline::{Binding, PipelineState};
use super::super::{draw_state, objects, pass_time, waves};
use super::{CommandList, DYN_CULL, DYN_DRAW, DYN_STENCIL, DYN_TOPOLOGY, DrawCall, backend};
use crate::d3d12x::backend::{VK_STENCIL_FACE_BACK_BIT, VK_STENCIL_FACE_FRONT_BIT};

const EQUAL: u32 = 2;

struct Leaf {
    held: Arc<Binding>,
    words: [u32; 64],
    draw: DrawCall,
    stencil: (u32, u32),
    cull: (u32, u32),
}

#[derive(Default)]
pub(super) struct Pending {
    draws: Vec<Leaf>,
    greater: bool,
}

impl Pending {
    #[inline]
    pub(super) fn any(&self) -> bool {
        !self.draws.is_empty()
    }

    pub(super) fn abandon(&mut self) {
        self.draws.clear();
    }
}

impl CommandList {
    pub(super) fn keep_leaves(
        &mut self,
        vk: &backend::VkBackend,
        pso: &PipelineState,
        quad_mask: u64,
        words: &[u32; 64],
        draw: DrawCall,
    ) -> bool {
        let Some(held) = self.graphics_resolved.shared(self.graphics.resolved) else { return false };
        let Some(greater) = held.bound.leaves().map(|leaves| leaves.greater) else { return false };
        if !self.outside_queries_and_predication() {
            return false;
        }
        let steady = self.rendering
            && self.leaves.greater == greater
            && (vk.quad_mask_on_card().is_none() || self.quad_on_card == Some(quad_mask))
            && self.dynamic_dirty & !self.deferred_dynamic(true) & !(DYN_DRAW | DYN_STENCIL | DYN_CULL) == 0;
        if !steady {
            self.flush_leaves();
        }
        self.prepare_draw(vk, pso, quad_mask);
        if !self.leaves.any() {
            self.sync_dynamic_state(vk, true);
        }
        self.note_draw(pso, draw);
        self.leaves.greater = greater;
        let stencil = (self.stencil_ref_front, self.stencil_ref_back);
        self.leaves.draws.push(Leaf { held, words: *words, draw, stencil, cull: self.graphics.cull });
        true
    }

    #[inline]
    pub(super) fn flush_leaves(&mut self) {
        if self.leaves.any() {
            self.draw_leaves();
        }
    }

    #[inline(never)]
    fn draw_leaves(&mut self) {
        let mut draws = std::mem::take(&mut self.leaves.draws);
        let Some(vk) = backend::get() else { return };
        let Some(set_topology) = vk.fns.cmd_set_primitive_topology else { return };
        pengvin_probe::total!("leaves drawn depth first", draws.len() as u64);
        let topology = backend::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        if self.applied_dynamic.topology != Some(topology) {
            unsafe { set_topology(self.cmd, topology) };
            self.applied_dynamic.topology = Some(topology);
        }
        self.apply_restart(0, false);
        self.bind_stream_indices(vk);
        for shade in [false, true] {
            for leaf in &draws {
                let (Some(leaves), Some(state)) = (leaf.held.bound.leaves(), leaf.held.draw.as_deref()) else { continue };
                let bound = if shade { &leaves.shade } else { &leaves.lay };
                let state = if shade { shaded(state) } else { laid(state) };
                state.apply(&vk.fns, self.cmd, &mut self.applied_dynamic.draw);
                if self.targets.stencil != 0 {
                    self.stencil_references(vk, leaf.stencil);
                }
                if self.applied_dynamic.cull != Some(leaf.cull) {
                    unsafe {
                        (vk.fns.cmd_set_cull_mode)(self.cmd, leaf.cull.0);
                        (vk.fns.cmd_set_front_face)(self.cmd, leaf.cull.1);
                    }
                    self.applied_dynamic.cull = Some(leaf.cull);
                }
                let programs = self.bind_leaves(vk, bound);
                self.push_changed(vk, &leaf.words, 256);
                self.emit_call(vk, self.cmd, leaf.draw, programs, None);
            }
        }
        self.applied_dynamic.draw_id = 0;
        self.dynamic_dirty |= DYN_DRAW | DYN_STENCIL | DYN_CULL | DYN_TOPOLOGY;
        self.cmd_pushed_pso = 0;
        draws.clear();
        self.leaves.draws = draws;
    }

    fn stencil_references(&mut self, vk: &backend::VkBackend, (front, back): (u32, u32)) {
        let applied = &mut self.applied_dynamic;
        for (bit, value, was) in [
            (VK_STENCIL_FACE_FRONT_BIT, front, &mut applied.stencil_front),
            (VK_STENCIL_FACE_BACK_BIT, back, &mut applied.stencil_back),
        ] {
            if *was != Some(value) {
                unsafe { (vk.fns.cmd_set_stencil_reference)(self.cmd, bit, value) };
                *was = Some(value);
            }
        }
    }

    fn bind_leaves(&mut self, vk: &backend::VkBackend, bound: &objects::Bound) -> Option<[u32; 4]> {
        let ids = bound.programs();
        pass_time::draws(self.cmd, bound, || None);
        waves::drawn(bound);
        let changed = bound.bind_diff(vk, self.cmd, self.graphics.bound.as_ref());
        if changed {
            self.binds.bound(true, self.draws_recorded, ids);
            if self.graphics.bound.is_none() {
                self.bind_sets(vk, true);
            }
            self.graphics.bound = Some(bound.id());
        }
        if self.pen.marks() && (changed || self.pen.unsaid(true)) {
            self.step(true, ids);
        }
        super::marks::enabled().then_some(ids)
    }
}

fn laid(state: &draw_state::DrawState) -> draw_state::DrawState {
    let mut laid = *state;
    laid.blend.masks = [0; 8];
    laid
}

fn shaded(state: &draw_state::DrawState) -> draw_state::DrawState {
    const KEEP: u32 = 0;
    let stencil = state.stencil.map(|face| draw_state::Face { ops: [KEEP, KEEP, KEEP, face.ops[3]], write: 0, ..face });
    draw_state::DrawState { depth_write: 0, depth_compare_op: EQUAL, stencil, ..*state }
}
