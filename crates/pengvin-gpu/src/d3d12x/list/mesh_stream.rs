use pengvin_shader::spirv::{MeshTopology, STREAM_ADDRESS, STREAM_BASE, STREAM_FIRST_GROUP, STREAM_STEP};

use super::plan::SHOWN;
use super::{CommandList, DYN_TOPOLOGY, DrawCall, backend, barriers, deferred, indirect, kernels, pipeline};
use crate::d3d12x::frame::memory::Uses;
use crate::d3d12x::frame::pass::{CARD, EVERYTHING, Kind};
use crate::vk::ffi::pass::{Stale, Units};
use crate::vk::ffi::{VK_ACCESS_2_INDEX_READ_BIT, VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT};
use backend::{
    VK_INDEX_TYPE_UINT32, VK_STRUCTURE_TYPE_BIND_INDEX_BUFFER_3_INFO_KHR, VkBindIndexBuffer3Info, VkDeviceAddressRange,
    VkStridedDeviceAddressRange,
};

const ANY: Stale = Stale(SHOWN.0 | Stale::CONSTANT.0 | Stale::INDIRECT.0);

impl CommandList {
    pub(super) fn draw_stream(
        &mut self,
        vk: &backend::VkBackend,
        pso: &pipeline::PipelineState,
        call: DrawCall,
        quad_mask: u64,
    ) {
        let Some((layout, shader, steps, program)) = self.graphics_resolved.held(self.graphics.resolved).and_then(|h| {
            let (layout, shader) = h.bound.mesh_stream()?;
            Some((layout, shader, h.bound.steps(), h.bound.programs()[0]))
        }) else {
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
        let arguments = if layout.indexed() { indirect::ARG_DRAW_INDEXED } else { indirect::ARG_DRAW };
        let address = super::halves(buffer.device_address);
        let memory = (buffer.device_address, buffer.device_address + buffer.size);
        let size = buffer.size - kernels::STEP_RECORD * u64::from(kernels::REGION_ROWS);
        let mut compute = [0; 64];
        self.take_shape(pso);
        self.graphics_words_into(&mut compute, pso);
        let mut raster = compute;
        raster[..2].copy_from_slice(&address);
        compute[STREAM_ADDRESS as usize..STREAM_ADDRESS as usize + 2].copy_from_slice(&address);
        compute[STREAM_FIRST_GROUP as usize] = 0;
        if let Some((at, max)) = self.batch_stream((layout, &shader, program), steps, (buffer.device_address, size), &compute, call) {
            let range = VkStridedDeviceAddressRange {
                address: at + 12,
                size: kernels::STREAM_RECORD * u64::from(max) - 12,
                stride: kernels::STREAM_RECORD,
            };
            let draw = DrawCall::Indirect { kind: arguments, range, count: VkDeviceAddressRange { address: 0, size: 4 }, max };
            if layout.indexed() && self.keep_leaves(vk, pso, quad_mask, &raster, draw) {
                return;
            }
            self.flush_leaves();
            self.draw_from_stream(vk, pso, quad_mask, (topology, set_topology), &raster, draw);
            return;
        }
        // The windows below use the whole stream, so no batch may have draws in it on either side of them.
        self.run_batch();
        let capacity = ((size / u64::from(layout.group_bytes())) as u32).min(kernels::MESH_GROUPS);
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
                let (record, dispatch, draw) = if let Some(at) = records {
                    let record = at + u64::from(row * windows + window) * kernels::STREAM_RECORD;
                    let stride = if layout.indexed() { 20 } else { 16 };
                    (
                        record,
                        DrawCall::DispatchIndirect { va: record, stride: 12, count: 1 },
                        DrawCall::indirect(arguments, record + 12, stride, 1, 0),
                    )
                } else {
                    const WORDS: usize = kernels::STREAM_RECORD as usize / 4;
                    let record = self.transient(4 * WORDS);
                    if record == 0 {
                        return;
                    }
                    let mut words = [0u32; WORDS];
                    words[0] = n;
                    unsafe { (record as *mut [u32; WORDS]).write(words) };
                    let draw = if layout.indexed() {
                        DrawCall::Indexed { count: vertices * n, instances: 1, first: 0, base_vertex: 0, first_instance: 0 }
                    } else {
                        DrawCall::Vertices { count: vertices, instances: n, first: 0, first_instance: 0 }
                    };
                    (record, DrawCall::Dispatch([n, 1, 1]), draw)
                };
                let base = crate::um::to_gpu_va(record + kernels::STREAM_RECORD - 4);
                compute[STREAM_BASE as usize..STREAM_BASE as usize + 2].copy_from_slice(&super::halves(base));
                self.pause_rendering();
                self.quiesce();
                self.rest();
                if steps.is_some() {
                    compute[STREAM_STEP as usize] = size as u32;
                }
                if self.planned() {
                    self.stray();
                    self.ask(CARD, Units::COMPUTE, ANY, EVERYTHING);
                } else {
                    barriers::emit(
                        self.cmd,
                        backend::VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                        backend::VK_ACCESS_2_MEMORY_WRITE_BIT,
                        backend::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        backend::VK_ACCESS_2_MEMORY_READ_BIT | backend::VK_ACCESS_2_MEMORY_WRITE_BIT,
                    );
                }
                self.bind_sets(vk, false);
                compute[STREAM_FIRST_GROUP as usize] = first;
                self.push_changed(vk, &compute, 256);
                self.title_work_outside();
                self.pen.own(self.cmd, *b"MSTR", 0);
                let run = |shader, call| {
                    vk.cmd_bind_shaders(self.cmd, &[backend::VK_SHADER_STAGE_COMPUTE_BIT], &[shader]);
                    deferred::emit(vk, self.cmd, call, None, None);
                };
                if let Some([find, work]) = steps {
                    let none = [0u32, 1, 1, 0];
                    unsafe { (vk.ctx.dev.cmd_update_buffer)(self.cmd, buffer.buffer, size, 16, none.as_ptr().cast()) };
                    barriers::emit(
                        self.cmd,
                        backend::VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                        backend::VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        backend::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        backend::VK_ACCESS_2_SHADER_STORAGE_READ_BIT | backend::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    );
                    run(find, dispatch);
                    super::commands::between_steps(self.cmd);
                    run(work, DrawCall::DispatchIndirect { va: buffer.device_address + size, stride: 12, count: 1 });
                    super::commands::between_steps(self.cmd);
                }
                run(shader.shader(), dispatch);
                self.quiesce();
                self.rest();
                self.compute_clobbered();
                if self.planned() {
                    self.seal_stream(dispatch, memory, layout.writes_memory());
                } else {
                    barriers::emit(
                        self.cmd,
                        backend::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | attachments,
                        backend::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
                            | backend::VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
                            | backend::VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                        backend::VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT | attachments,
                        backend::VK_ACCESS_2_SHADER_STORAGE_READ_BIT
                            | VK_ACCESS_2_INDEX_READ_BIT
                            | backend::VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT
                            | backend::VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT
                            | backend::VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT
                            | backend::VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                    );
                }
                self.draw_from_stream(vk, pso, quad_mask, (topology, set_topology), &raster, draw);
            }
        }
        self.run_batch();
    }

    fn seal_stream(&mut self, dispatch: DrawCall, memory: (u64, u64), writes: bool) {
        let mut uses = Uses::default();
        uses.unnamed(Units::COMPUTE, false);
        uses.constants(Units::COMPUTE);
        uses.add(memory.0, memory.1 - memory.0, Units::COMPUTE, true);
        if writes {
            uses.unnamed(Units::COMPUTE, true);
        }
        if let DrawCall::DispatchIndirect { va, .. } = dispatch {
            uses.add(va, 12, Units::FRONT, false);
        }
        if let Some(at) = self.predicate_at() {
            uses.add(at, 4, Units::FRONT, false);
        }
        let units = if self.outside_queries_and_predication() { Units::COMPUTE } else { Units::COMPUTE.with(Units::GEOMETRY) };
        self.seal(Kind::Compute, units, uses, Default::default(), None);
        self.ask(Units::COMPUTE, Units::GEOMETRY.with(Units::FRONT), Stale::DATA, memory);
        if writes {
            self.ask(Units::COMPUTE, CARD, ANY, EVERYTHING);
        }
    }

    pub(super) fn bind_stream_indices(&mut self, vk: &backend::VkBackend) {
        let Some(stream) = vk.mesh_scratch() else { return };
        let info = VkBindIndexBuffer3Info {
            sType: VK_STRUCTURE_TYPE_BIND_INDEX_BUFFER_3_INFO_KHR,
            pNext: std::ptr::null(),
            range: VkDeviceAddressRange { address: stream.device_address, size: stream.size },
            flags: 0,
            indexType: VK_INDEX_TYPE_UINT32,
        };
        unsafe { (vk.fns.cmd_bind_index_buffer3)(self.cmd, &info) };
        self.ib_dirty = true;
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
        self.note_draw(pso, draw);
        if let Some(buffer) = vk.mesh_scratch() {
            self.note_read((buffer.device_address, buffer.device_address + buffer.size), Units::GEOMETRY);
        }
        let programs = self.bind_resolved_graphics(vk, self.graphics.resolved);
        self.sync_dynamic_state(vk, true);
        if self.applied_dynamic.topology != Some(topology) {
            unsafe { set_topology(self.cmd, topology) };
            self.applied_dynamic.topology = Some(topology);
        }
        self.dynamic_dirty |= DYN_TOPOLOGY;
        self.apply_restart(0, false);
        if draw.indexed() {
            self.bind_stream_indices(vk);
        }
        self.push_changed(vk, raster, 256);
        self.cmd_pushed_pso = 0;
        deferred::emit(vk, self.cmd, draw, programs, None);
    }
}
