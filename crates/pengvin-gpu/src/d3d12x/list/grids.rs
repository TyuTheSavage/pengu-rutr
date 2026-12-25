use pengvin_shader::spirv::{DISPATCH_THREADS, DispatchRows};

use super::{BoundId, CommandList, UNRESOLVED, backend, barriers, pipeline, push_batch};
use crate::vk::ffi::{VK_PIPELINE_BIND_POINT_COMPUTE, VK_SHADER_STAGE_COMPUTE_BIT, VkShaderEXT};

pub(super) struct Grid {
    shader: VkShaderEXT,
    id: BoundId,
    program: u32,
    root: [u32; 64],
    groups: [u32; 3],
    layout: DispatchRows,
    rows: usize,
}

impl CommandList {
    pub(super) fn queue_grid(&mut self, pso: &pipeline::PipelineState, groups: [u32; 3], threads: Option<[u32; 3]>) -> bool {
        let Some(args) = pso.dispatch else { return false };
        if !(5..=11).contains(&args.user.sgprs) || !self.can_group_compute(pso) || !self.resolve_compute(pso, threads.is_some()) {
            return false;
        }
        let Some(held) = self.compute_resolved.held(self.compute.resolved) else { return false };
        if !held.bound.dispatch_grid || held.bound.compute_special || held.bound.variant().is_some() {
            return false;
        }
        let shader = held.bound.shaders()[0];
        let id = held.bound.id();
        let program = held.bound.programs()[0];
        self.compute_resolved.activate(self.compute.resolved);
        self.flush_materials();
        self.end_rendering();
        let mut root = [0; 32];
        self.fill_stage_file(&mut root, args.user, false);
        let layout = DispatchRows::new(args.user.sgprs);
        let common = DispatchRows::COMMON;
        let [x, y, z] = groups;
        let [nx, ny, nz] = threads.unwrap_or_default();
        let count = DISPATCH_THREADS as usize;
        if self.grid.as_ref().is_some_and(|grid| {
            grid.id != id || grid.layout != layout || grid.groups[0].saturating_add(x) > 65535
                || grid.groups[1..] != [y, z] || grid.root[count + 1..count + 3] != [ny, nz]
                || grid.root[..common] != root[..common]
        }) {
            self.flush_grid();
        }
        let grid = self.grid.get_or_insert_with(|| {
            let mut data = [0; 64];
            data[..common].copy_from_slice(&root[..common]);
            data[count + 1..count + 3].copy_from_slice(&[ny, nz]);
            Grid { shader, id, program, root: data, groups: [0, y, z], layout, rows: 0 }
        });
        if grid.rows != 0 {
            grid.root[layout.starts().start + grid.rows - 1] = !grid.groups[0];
        }
        grid.root[layout.words(grid.rows)].copy_from_slice(&root[layout.words(0)]);
        grid.root[layout.threads(grid.rows)] = nx;
        grid.rows += 1;
        grid.groups[0] += x;
        self.dirty_stages.mark(barriers::DirtyStages::COMPUTE);
        if grid.rows == layout.count() {
            self.flush_grid();
        }
        true
    }

    pub(super) fn flush_grid(&mut self) {
        let Some(grid) = self.grid.take() else { return };
        let vk = backend::get().unwrap();
        let bound = self.compute.bound == Some(grid.id);
        if self.pen.marks() && (!bound || self.pen.unsaid(false)) {
            self.step(false, [grid.program, 0, 0, 0]);
        }
        if !bound {
            vk.cmd_bind_shaders(self.cmd, &[VK_SHADER_STAGE_COMPUTE_BIT], &[grid.shader]);
            if self.compute.bound.is_none() {
                vk.descriptors.bind(self.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pipeline_layout);
            }
            self.compute.bound = Some(grid.id);
        }
        self.compute_resolved.active = UNRESOLVED;
        self.compute_variant = None;
        self.cmd_pushed_pso = 0;
        push_batch(vk, self.cmd, &mut self.cmd_pushed, &mut self.cmd_pushed_bytes, &grid.root);
        let [x, y, z] = grid.groups;
        unsafe { (vk.fns.cmd_dispatch)(self.cmd, x, y, z) };
        self.dirty_stages.mark(barriers::DirtyStages::COMPUTE);
    }
}
