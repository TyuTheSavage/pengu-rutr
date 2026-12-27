use pengvin_shader::spirv::{CULL_AHEAD, CULL_BEHIND, CULL_OUTSIDE, CULL_SMALL, MESH_SHAPE};

use super::{CommandList, DrawCall, backend, bound, indirect, pipeline};

const MOST: usize = 32;
const KNOWN: u64 = backend::MESH_GROUPS_KNOWN;

struct Launches {
    first: u64,
    stride: u64,
    count: u32,
}

impl Launches {
    fn of(call: DrawCall) -> Option<Self> {
        match call {
            DrawCall::Mesh([groups, ..]) => Some(Self { first: KNOWN | u64::from(groups), stride: 0, count: 1 }),
            DrawCall::Indirect { kind: indirect::ARG_DISPATCH_MESH, range, count, max }
                if count.address == 0 && (1..=MOST as u32).contains(&max) =>
            {
                Some(Self { first: crate::um::to_gpu_va(range.address), stride: range.stride, count: max })
            }
            _ => None,
        }
    }
}

pub(super) fn native(vk: &backend::VkBackend) -> bool {
    backend::shader_target().nvk_ir && !vk.mesh_via_compute()
}

pub(super) fn tables() -> bool {
    backend::get().is_some_and(|vk| {
        native(vk)
            && vk.fns.cmd_draw_mesh_table.is_some()
            && vk.fns.cmd_draw_mesh_batch.is_some()
            && !crate::d3d12x::marks::enabled()
            && !timed()
    })
}

pub(super) fn raw(va: u64, stride: u64, max: u32, count_va: u64) -> Option<DrawCall> {
    let vk = backend::get()?;
    if !native(vk)
        || vk.fns.cmd_draw_mesh_batch.is_none()
        || count_va != 0
        || va == 0
        || !(1..=MOST as u32).contains(&max)
        || crate::d3d12x::marks::enabled()
        || timed()
    {
        return None;
    }
    crate::um::reach("indirect mesh arguments", va, stride * u64::from(max - 1) + 12);
    Some(DrawCall::indirect(indirect::ARG_DISPATCH_MESH, va, stride, max, 0))
}

impl CommandList {
    pub(super) fn continue_meshes(
        &mut self,
        vk: &backend::VkBackend,
        pso: &pipeline::PipelineState,
        call: DrawCall,
        quad_mask: u64,
    ) -> bool {
        if self.mesh_batch.emit.is_none() {
            return false;
        }
        let launches = Launches::of(call).filter(|launches| {
            self.mesh_batch.draws.len() + launches.count as usize <= MOST
                && self.mesh_batch.serial == pso.serial
                && self.mesh_batch.resolved == self.graphics.resolved
                && self.mesh_batch.quad_mask == quad_mask
                && self.rendering
                && self.dynamic_dirty & !self.deferred_dynamic(true) == 0
                && joins_meshes()
                && self.wears(pso, call)
        });
        let Some(launches) = launches else {
            self.mesh_batch.flush(self.cmd);
            return false;
        };
        if bound::sampling(self.draws_recorded, pso.serial) {
            self.bound_work(bound::Stage::Mesh, pso, false);
        }
        self.launch_meshes(vk, pso, &launches);
        true
    }

    pub(super) fn open_meshes(
        &mut self,
        vk: &backend::VkBackend,
        pso: &pipeline::PipelineState,
        call: DrawCall,
        quad_mask: u64,
        marked: bool,
    ) -> bool {
        self.take_shape(pso);
        if marked || timed() {
            return false;
        }
        let (Some(emit), Some(launches)) = (vk.fns.cmd_draw_mesh_batch, Launches::of(call)) else {
            return false;
        };
        self.push_graphics_roots(vk);
        self.mesh_batch.emit = Some(emit);
        self.mesh_batch.serial = pso.serial;
        self.mesh_batch.resolved = self.graphics.resolved;
        self.mesh_batch.quad_mask = quad_mask;
        self.launch_meshes(vk, pso, &launches);
        if !joins_meshes() {
            self.mesh_batch.flush(self.cmd);
        }
        true
    }

    fn launch_meshes(&mut self, vk: &backend::VkBackend, pso: &pipeline::PipelineState, launches: &Launches) {
        for k in 0..launches.count {
            self.mesh_batch.draws.push(backend::MeshBatchDraw {
                address: launches.first + launches.stride * u64::from(k),
                tag: self.calls,
                offset: 0,
                size: 0,
            });
            if k == 0 {
                self.patch_mesh(vk, pso);
            }
        }
        if self.mesh_batch.draws.len() == MOST {
            self.mesh_batch.flush(self.cmd);
        }
    }

    fn wears(&self, pso: &pipeline::PipelineState, call: DrawCall) -> bool {
        let at = self.graphics.resolved;
        let words = self.graphics.root.material_words;
        self.graphics_resolved.held(at).is_some_and(|held| {
            let bound = match self.graphics_resolved.key(at) {
                Some(&targets) if words != 0 && matches!(call, DrawCall::Mesh(_)) => {
                    held.material(pso, Some(targets), words, &self.graphics_user)
                }
                _ => &held.bound,
            };
            self.graphics.bound == Some(bound.id())
        })
    }

    pub(super) fn take_shape(&mut self, pso: &pipeline::PipelineState) {
        let amplified = pso.users().iter().any(|user| user.kind == pipeline::StageKind::Amplification);
        let shape = (!amplified).then(|| self.triangle_shape(pso));
        if self.mesh_shape != shape {
            self.mesh_shape = shape;
            self.cmd_pushed_pso = 0;
        }
    }

    pub(super) fn triangle_shape(&self, pso: &pipeline::PipelineState) -> [u32; MESH_SHAPE as usize] {
        const FRONT: u32 = 1;
        const BACK: u32 = 2;
        const CLOCKWISE: u32 = 1;
        if self.viewport_count != 1 || !pso.fills_triangles() || super::super::c2::enabled() {
            return [0; MESH_SHAPE as usize];
        }
        let view = self.viewports[0];
        let (wide, tall) = (0.5 * view.width, 0.5 * view.height);
        let place = [wide, tall, view.x + wide - 0.5, view.y + tall - 0.5];
        if wide == 0.0 || tall == 0.0 || place.iter().any(|v| !v.is_finite()) {
            return [0; MESH_SHAPE as usize];
        }
        let (mode, front) = self.graphics.cull;
        let (ahead, behind) = if front == CLOCKWISE { (FRONT, BACK) } else { (BACK, FRONT) };
        let mut flags = CULL_OUTSIDE;
        for (on, bit) in [(mode & ahead != 0, CULL_AHEAD), (mode & behind != 0, CULL_BEHIND), (self.targets.samples <= 1, CULL_SMALL)] {
            if on {
                flags |= bit;
            }
        }
        let [a, b, c, d] = place.map(f32::to_bits);
        [a, b, c, d, flags]
    }
}

pub(super) fn timed() -> bool {
    super::super::dispatch_time::draws_active() || super::super::pass_time::counting()
}

fn joins_meshes() -> bool {
    !bound::full_frame() && !super::super::draw_probe::active()
}
