use std::sync::Arc;

use super::{CommandList, DrawCall, allocator, backend, barriers, deferred, kernels, pipeline, push_words, to_gpu_va};
use crate::d3d12x::frame::hits::{FEWEST, Room, Shot, What, ready};
use crate::d3d12x::pipeline::hits::{self, Hit};
use crate::d3d12x::{pass_time, waves};
use crate::vk::ffi::*;

const USERS: usize = pengvin_shader::lane::merge::ROWS as usize;

pub(super) struct Held {
    binding: Arc<pipeline::Binding>,
    hit: Hit,
    root: [u32; USERS],
    va: u64,
}

impl Held {
    fn programs(&self) -> [u32; 4] {
        self.binding.bound.programs()
    }
}

impl CommandList {
    pub(super) fn queue_hit(&mut self, pso: &pipeline::PipelineState, call: DrawCall) -> bool {
        let DrawCall::DispatchIndirect { va, count: 1, .. } = call else { return false };
        if va == 0
            || !backend::ray_hits()
            || crate::vk::warps::asked()
            || !self.can_group_compute(pso)
            || !self.resolve_compute(pso, false)
        {
            return false;
        }
        let (Some(args), Some(program)) = (pso.dispatch, pso.compact_compute()) else { return false };
        let Some(binding) = self.compute_resolved.shared(self.compute.resolved) else { return false };
        let bound = &binding.bound;
        if bound.compute_special || bound.variant().is_some() || !bound.roots().is_empty() {
            return false;
        }
        hits::tick();
        let Some(hit) = binding.hit(program) else { return false };
        self.end_rendering();
        let mut root = [0; USERS];
        self.fill_stage_file(&mut root, args.user, false);
        self.dirty_stages.mark(barriers::DirtyStages::COMPUTE);
        self.hits.push(Held { binding, hit, root, va });
        if self.hits.len() == kernels::HIT_MOST_ROWS as usize {
            self.flush_hits();
        }
        true
    }

    pub(super) fn flush_hits(&mut self) {
        if self.hits.is_empty() {
            return;
        }
        let mut held = std::mem::take(&mut self.hits);
        if let Some(vk) = backend::get()
            && !self.shade_together(vk, &held)
        {
            self.shade_apart(vk, &held);
        }
        held.clear();
        self.hits = held;
        self.compute_clobbered();
    }

    fn shade_together(&mut self, vk: &'static backend::VkBackend, held: &[Held]) -> bool {
        if held.len() < FEWEST || !ready() {
            return false;
        }
        let Some(allocator) = allocator(self.allocator) else { return false };
        let shots = held.iter().map(|one| Shot { root: &one.root, arguments: to_gpu_va(one.va), hit: one.hit.clone() }).collect();
        let Some(room) = Room::new(vk, shots) else { return false };
        let compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        let access = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
        barriers::emit(self.cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, compute, access);
        self.pen.own(self.cmd, *b"HITS", held.len() as u32);
        for what in What::ALL {
            if what == What::Shade {
                self.pen.rest(self.cmd);
                pass_time::materials(self.cmd, held.iter().map(|one| one.programs()[0]));
                self.say_hits(held);
            }
            room.record(what, vk, self.cmd);
            let (stages, accesses) = match what {
                What::Shade => continue,
                What::Spans => (VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT),
                What::Rows | What::Bins => (0, 0),
            };
            barriers::emit(self.cmd, compute, VK_ACCESS_2_SHADER_WRITE_BIT, stages | compute, accesses | access);
        }
        allocator.pool.lock().unwrap_or_else(|e| e.into_inner()).hits.push(room);
        true
    }

    fn say_hits(&mut self, held: &[Held]) {
        let Some((first, rest)) = held.split_first().filter(|_| self.pen.marks()) else { return };
        let calls = self.draws_recorded + self.dispatches_recorded;
        if self.pen.step(self.cmd, false, calls, first.programs()) {
            self.say_programs_again();
        }
        rest.iter().for_each(|one| self.pen.also(false, calls, one.programs()));
    }

    fn shade_apart(&mut self, vk: &'static backend::VkBackend, held: &[Held]) {
        vk.descriptors.bind(self.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pipeline_layout);
        for one in held {
            let (shader, programs) = (one.binding.bound.shaders()[0], one.programs());
            if self.pen.marks() {
                self.step(false, programs);
            }
            waves::dispatched(shader, programs[0]);
            vk.cmd_bind_shaders(self.cmd, &[VK_SHADER_STAGE_COMPUTE_BIT], &[shader]);
            push_words(vk, self.cmd, 0, &one.root);
            deferred::emit(vk, self.cmd, DrawCall::DispatchIndirect { va: one.va, stride: 12, count: 1 }, None, None);
        }
    }
}
