use pengvin_shader::spirv::{MeshTopology, STREAM_ADDRESS, STREAM_BASE, STREAM_FIRST_GROUP};

use super::{
    CommandList, DYN_TOPOLOGY, DrawCall, backend, barriers, deferred, indirect, kernels,
    pipeline,
};
use backend::{VkDeviceAddressRange, VkStridedDeviceAddressRange};

impl CommandList {
    pub(super) fn draw_stream(
        &mut self,
        vk: &backend::VkBackend,
        pso: &pipeline::PipelineState,
        call: DrawCall,
        quad_mask: u64,
    ) {
        let Some((layout, shader)) = self.graphics_resolved.held(self.graphics.resolved).and_then(|h| h.bound.mesh_stream()) else {
            return;
        };
        let Some(buffer) = vk.mesh_scratch() else {
            return;
        };
        let topology = match layout.topology {
            MeshTopology::Triangles => backend::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            MeshTopology::Lines => backend::VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
            MeshTopology::Points => backend::VK_PRIMITIVE_TOPOLOGY_POINT_LIST,
        };
        let Some(set_topology) = vk.fns.cmd_set_primitive_topology else {
            return;
        };
        let indexed = layout.indexed();
        let kind = if indexed { indirect::ARG_DRAW_INDEXED } else { indirect::ARG_DRAW };
        let address = super::halves(buffer.device_address);
        let mut compute = [0; 64];
        self.graphics_words_into(&mut compute, pso);
        let mut raster = compute;
        raster[..2].copy_from_slice(&address);
        compute[STREAM_ADDRESS as usize..STREAM_ADDRESS as usize + 2].copy_from_slice(&address);
        compute[STREAM_FIRST_GROUP as usize] = 0;
        if let Some((at, max)) = self.batch_stream((layout, &shader), buffer.size, &compute, call) {
            let range = VkStridedDeviceAddressRange {
                address: at + if indexed { u64::from(kernels::REGION_ROWS) * kernels::STREAM_RECORD } else { 12 },
                size: kernels::STREAM_RECORD * u64::from(max) - if indexed { 8 } else { 12 },
                stride: kernels::STREAM_RECORD,
            };
            let count = VkDeviceAddressRange { address: 0, size: 4 };
            let draw = DrawCall::Indirect { kind, range, count, max };
            self.draw_from_stream(vk, pso, quad_mask, (topology, set_topology), &raster, draw);
            return;
        }
        // The windows below use the whole stream, so no batch may have draws in it on either side of them.
        self.run_batch();
        let zero = self.transient(4);
        if zero == 0 {
            return;
        }
        // SAFETY: `zero` is four bytes of the list's upload memory.
        unsafe { (zero as *mut u32).write(0) };
        let zero = crate::um::to_gpu_va(zero);
        compute[STREAM_BASE as usize..STREAM_BASE as usize + 2].copy_from_slice(&super::halves(zero));
        let capacity = (buffer.size / u64::from(layout.group_bytes()))
            .min(u64::from(kernels::MESH_GROUPS)) as u32;
        if capacity == 0 {
            return;
        }
        let vertices = layout.draw_vertices();
        let (records, draws, groups) = match call {
            DrawCall::Mesh([n, _, _]) if n <= kernels::MESH_GROUPS => (None, 1, n),
            DrawCall::Mesh(_) => {
                warn_once!("a mesh dispatch exceeds the group limit");
                return;
            }
            DrawCall::Indirect {
                range, count, max, ..
            } => {
                let Some(at) = self.stream_records(
                    range.address,
                    range.stride as u32,
                    max,
                    count.address,
                    capacity,
                    layout,
                ) else {
                    warn_once!("could not prepare indirect mesh stream records");
                    return;
                };
                (Some(at), max, kernels::MESH_GROUPS)
            }
            _ => return,
        };
        let windows = groups.div_ceil(capacity);
        let attachments = backend::VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT
            | backend::VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
            | backend::VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
        for row in 0..draws {
            for window in 0..windows {
                let first = window * capacity;
                let n = capacity.min(groups - first);
                let (dispatch, draw) = if let Some(at) = records {
                    let offset = u64::from(row * windows + window) * kernels::STREAM_RECORD;
                    (
                        DrawCall::DispatchIndirect { va: at + offset, stride: 12, count: 1 },
                        if indexed {
                            let out = at + offset + u64::from(draws * windows) * kernels::STREAM_RECORD;
                            DrawCall::indirect(kind, out, 20, 1, 0)
                        } else {
                            DrawCall::indirect(kind, at + offset + 12, 16, 1, 0)
                        },
                    )
                } else if indexed {
                    (DrawCall::Dispatch([n, 1, 1]), DrawCall::Indexed {
                        count: vertices * n,
                        instances: 1,
                        first: n * (layout.vertex_bytes() / 4),
                        base_vertex: 0,
                        first_instance: 0,
                    })
                } else {
                    (
                        DrawCall::Dispatch([n, 1, 1]),
                        DrawCall::Vertices {
                            count: vertices,
                            instances: n,
                            first: 0,
                            first_instance: 0,
                        },
                    )
                };
                self.pause_rendering();
                self.quiesce();
                self.rest();
                barriers::emit(
                    self.cmd,
                    backend::VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                    backend::VK_ACCESS_2_MEMORY_WRITE_BIT,
                    backend::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    backend::VK_ACCESS_2_MEMORY_READ_BIT | backend::VK_ACCESS_2_MEMORY_WRITE_BIT,
                );
                vk.cmd_bind_shaders(self.cmd, &[backend::VK_SHADER_STAGE_COMPUTE_BIT], &[shader.shader()]);
                vk.descriptors.bind(
                    self.cmd,
                    backend::VK_PIPELINE_BIND_POINT_COMPUTE,
                    vk.pipeline_layout,
                );
                compute[STREAM_FIRST_GROUP as usize] = first;
                self.push_changed(vk, &compute, 256);
                self.title_work_outside();
                self.pen.own(self.cmd, *b"MSTR", 0);
                deferred::emit(vk, self.cmd, dispatch, None, None);
                self.quiesce();
                self.rest();
                self.compute_clobbered();
                barriers::emit(
                    self.cmd,
                    backend::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | attachments,
                    backend::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
                        | backend::VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
                        | backend::VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                    backend::VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | backend::VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT | attachments,
                    backend::VK_ACCESS_2_SHADER_STORAGE_READ_BIT | backend::VK_ACCESS_2_INDEX_READ_BIT
                        | backend::VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT
                        | backend::VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
                        | backend::VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                        | backend::VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                );
                self.draw_from_stream(vk, pso, quad_mask, (topology, set_topology), &raster, draw);
            }
        }
        self.run_batch();
    }

    /// Draws what a mesh program left in the stream; `raster` are the draw's push words.
    fn draw_from_stream(
        &mut self,
        vk: &backend::VkBackend,
        pso: &pipeline::PipelineState,
        quad_mask: u64,
        (topology, set_topology): (u32, backend::SetValue),
        raster: &[u32; 64],
        draw: DrawCall,
    ) {
        self.prepare_draw(vk, pso, quad_mask);
        let programs = self.bind_resolved_graphics(vk, self.graphics.resolved);
        self.sync_dynamic_state(vk, true);
        if self.applied_dynamic.topology != Some(topology) {
            unsafe { set_topology(self.cmd, topology) };
            self.applied_dynamic.topology = Some(topology);
        }
        self.dynamic_dirty |= DYN_TOPOLOGY;
        self.apply_restart(0, false);
        if draw.indexed() && !self.stream_index_bound {
            let Some(buffer) = vk.mesh_scratch() else { return };
            let info = super::VkBindIndexBuffer3Info {
                sType: super::VK_STRUCTURE_TYPE_BIND_INDEX_BUFFER_3_INFO_KHR,
                pNext: std::ptr::null(),
                range: VkDeviceAddressRange { address: buffer.device_address, size: buffer.size },
                flags: 0,
                indexType: backend::VK_INDEX_TYPE_UINT32,
            };
            unsafe { (vk.fns.cmd_bind_index_buffer3)(self.cmd, &info) };
            self.stream_index_bound = true;
            self.ib_dirty = true;
        }
        self.push_changed(vk, raster, 256);
        self.cmd_pushed_pso = 0;
        deferred::emit(vk, self.cmd, draw, programs, None);
    }
}
