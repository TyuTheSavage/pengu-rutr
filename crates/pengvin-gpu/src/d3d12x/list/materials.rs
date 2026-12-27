use std::sync::{Arc, Mutex};

use super::{CommandList, DrawCall, allocator, backend, barriers, bound, deferred, halves, kernels, marks, pipeline, push_words, to_gpu_va};
use crate::d3d12x::objects::StageObject;
use crate::vk::ffi::*;
use crate::vk::generated::{CAPACITY, ComputePass, ROOT_WORDS};
use crate::vk::trail::own;

#[repr(C)]
#[derive(Clone, Copy)]
struct Job {
    grid: u64,
    rows_and_shader: u32,
    destination: u32,
    root: [u32; ROOT_WORDS],
}

const _: () = assert!(size_of::<Job>() == 176 && CAPACITY == kernels::REGION_ROWS as usize);

pub(super) struct Material {
    shader: Arc<StageObject>,
    program: u32,
    address: u64,
    job: Job,
}

impl Material {
    pub(super) fn stream(shader: &Arc<StageObject>, address: u64, words: &[u32; 64]) -> Self {
        let mut root = [0; ROOT_WORDS];
        root.copy_from_slice(&words[..ROOT_WORDS]);
        let at = pengvin_shader::spirv::STREAM_BASE as usize;
        let base = to_gpu_va(address + kernels::STREAM_RECORD - 4);
        root[at..at + 2].copy_from_slice(&halves(base));
        Self { shader: Arc::clone(shader), program: 0, address, job: Job { grid: to_gpu_va(address), rows_and_shader: 0, destination: 0, root } }
    }

    fn programs(&self) -> [u32; 4] {
        if self.program == 0 { own(*b"MSTR", 0) } else { [self.program, 0, 0, 0] }
    }
}

struct Page {
    pass: ComputePass,
    shaders: Vec<Arc<StageObject>>,
}

const SMALLEST: usize = 8;
const SIZES: usize = (CAPACITY / SMALLEST).ilog2() as usize + 1;
static FREE: Mutex<[Vec<Page>; SIZES]> = Mutex::new([const { Vec::new() }; SIZES]);

#[derive(Default)]
pub(super) struct Pages(Vec<(usize, Page)>);

impl Pages {
    pub(super) fn reset(&mut self) {
        if self.0.is_empty() {
            return;
        }
        for (_, page) in &mut self.0 {
            page.shaders.clear();
        }
        let mut free = FREE.lock().unwrap_or_else(|e| e.into_inner());
        for (size, page) in self.0.drain(..) {
            free[size].push(page);
        }
    }

    fn reserve(&mut self, vk: &'static backend::VkBackend, rows: &[Material]) -> Option<&mut Page> {
        let commands = vk.grouped_compute.as_ref()?;
        let capacity = rows.len().next_power_of_two().max(SMALLEST);
        let size = (capacity / SMALLEST).ilog2() as usize;
        let free = FREE.lock().unwrap_or_else(|e| e.into_inner())[size].pop();
        let page = match free {
            Some(page) => page,
            None => {
                let range = VkPushConstantRange {
                    stageFlags: VK_SHADER_STAGE_ALL,
                    offset: 0,
                    size: backend::SHARED_PUSH_RANGE_BYTES,
                };
                let sets = vk.descriptors.set_layouts();
                let pass = unsafe {
                    ComputePass::new(commands, sets, range, rows[0].shader.shader(), capacity)?
                };
                Page { pass, shaders: Vec::new() }
            }
        };
        self.0.push((size, page));
        self.0.last_mut().map(|(_, page)| page)
    }
}

impl CommandList {
    pub(super) fn flush_compute_pass(&mut self) {
        self.measured = None;
        self.close_launches();
        self.close_swarms();
        self.flush_hits();
        self.flush_joined();
        self.flush_materials();
    }

    pub(super) fn can_group_compute(&self, pso: &pipeline::PipelineState) -> bool {
        if pso.regeneration.is_some()
            || !self.outside_queries_and_predication() || self.batch.is_some()
            || !self.readback.exact && super::super::readback::has_targets() || super::super::dispatch_time::active()
            || super::super::pass_time::by_program() || marks::enabled() || bound::full_frame()
        {
            return false;
        }
        #[cfg(feature = "frame-work")]
        if self.work.is_some() {
            return false;
        }
        true
    }

    pub(super) fn queue_material(&mut self, pso: &pipeline::PipelineState, call: DrawCall) -> bool {
        let DrawCall::DispatchIndirect { va, count: 1, .. } = call else { return false };
        if !self.can_group_compute(pso) { return false }
        let Some(args) = pso.dispatch else { return false };
        let Some(vk) = backend::get() else { return false };
        if !pso.wave32 || args.threads != [32, 1, 1] || !vk.ctx.extensions.generated_compute
            || !self.resolve_compute(pso, false)
        {
            return false;
        }
        let Some(held) = self.compute_resolved.held(self.compute.resolved) else { return false };
        let Some(shader) = held.bound.indirect_shader().cloned() else { return false };
        let program = held.bound.programs()[0];
        let mut root = [0; ROOT_WORDS];
        if let Some(variant) = held.bound.variant() {
            let at = pengvin_shader::spirv::VARIANT as usize;
            let words = variant.words();
            root[at..at + words.len()].copy_from_slice(words);
        }
        self.compute_resolved.activate(self.compute.resolved);
        self.end_rendering();
        self.fill_stage_file(&mut root[..32], args.user, false);
        self.dirty_stages.mark(barriers::DirtyStages::COMPUTE);
        let job = Job { grid: to_gpu_va(va), rows_and_shader: 0, destination: 0, root };
        self.materials.push(Material { shader, program, address: va, job });
        if self.materials.len() == CAPACITY {
            self.flush_materials();
        }
        true
    }

    pub(super) fn flush_materials(&mut self) {
        if self.materials.is_empty() {
            return;
        }
        let vk = backend::get().unwrap();
        let mut rows = std::mem::take(&mut self.materials);
        crate::d3d12x::pass_time::materials(self.cmd, rows.iter().map(|row| row.program));
        rows.iter().for_each(|row| crate::d3d12x::waves::dispatched(row.shader.shader(), row.program));
        vk.descriptors.bind(self.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pipeline_layout);
        self.record_queued(vk, self.cmd, &rows);
        rows.clear();
        self.materials = rows;
        self.compute_clobbered();
    }

    pub(super) fn record_queued(&mut self, vk: &'static backend::VkBackend, cmd: VkCommandBuffer, jobs: &[Material]) {
        for rows in jobs.chunks(CAPACITY) {
            if rows.len() >= 4 && self.generate_materials(vk, cmd, rows, None) {
                continue;
            }
            let mut shader = None;
            let mut root = [0; 64];
            let mut valid = 0;
            for row in rows {
                let next = row.shader.shader();
                let changed = shader.replace(next) != Some(next);
                if self.pen.marks() && (changed || self.pen.unsaid(false)) {
                    self.step_in(cmd, false, row.programs());
                }
                if changed {
                    vk.cmd_bind_shaders(cmd, &[VK_SHADER_STAGE_COMPUTE_BIT], &[next]);
                }
                super::push_batch(vk, cmd, &mut root, &mut valid, &row.job.root);
                let call = DrawCall::DispatchIndirect { va: row.address, stride: 12, count: 1 };
                deferred::emit(vk, cmd, call, None, None);
            }
        }
    }

    #[cold]
    fn say_materials(&mut self, cmd: VkCommandBuffer, rows: &[Material]) {
        self.step_in(cmd, false, rows[0].programs());
        let calls = self.draws_recorded + self.dispatches_recorded;
        for pair in rows.windows(2).filter(|pair| pair[0].program != pair[1].program) {
            self.pen.also(false, calls, pair[1].programs());
        }
        self.say_programs_again();
    }

    pub(super) fn generate_materials(
        &mut self, vk: &'static backend::VkBackend, cmd: VkCommandBuffer, rows: &[Material], regions: Option<(u64, u32)>,
    ) -> bool {
        let program = if regions.is_some() { kernels::Kernel::QueuedRegions } else { kernels::Kernel::MaterialQueue };
        let Some(kernel) = kernels::bound(program) else { return false };
        let Some(allocator) = allocator(self.allocator) else { return false };
        let jobs = self.transient(rows.len() * size_of::<Job>());
        if jobs == 0 {
            return false;
        }
        let mut pool = allocator.pool.lock().unwrap_or_else(|e| e.into_inner());
        let Some(page) = pool.materials.reserve(vk, rows) else {
            warn_once!("the material queue is unavailable; recording individual dispatches");
            return false;
        };
        for (at, row) in rows.iter().enumerate() {
            if page.shaders.last().is_none_or(|prev| !Arc::ptr_eq(prev, &row.shader)) {
                page.shaders.push(Arc::clone(&row.shader));
            }
            let job = Job { rows_and_shader: ((page.shaders.len() - 1) as u32) << 16, ..row.job };
            unsafe { (jobs as *mut Job).add(at).write(job) };
        }
        let [a, b] = halves(to_gpu_va(jobs));
        let [c, d] = halves(page.pass.stream_address());
        let compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        if regions.is_none() {
            barriers::emit(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, compute, VK_ACCESS_2_SHADER_READ_BIT);
        }
        self.pen.own(cmd, *b"KRNL", program as u32);
        kernel.bind(vk, cmd);
        if let Some((address, size)) = regions {
            let [lo, hi] = halves(to_gpu_va(address));
            push_words(vk, cmd, 0, &[a, b, c, d, rows.len() as u32, size, lo, hi]);
        } else {
            push_words(vk, cmd, 0, &[a, b, c, d, rows.len() as u32]);
        }
        unsafe { (vk.fns.cmd_dispatch)(cmd, 1, 1, 1) };
        self.pen.rest(cmd);
        barriers::emit(cmd, compute, VK_ACCESS_2_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT
                | if regions.is_some() { compute } else { 0 },
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT
                | if regions.is_some() { VK_ACCESS_2_SHADER_READ_BIT } else { 0 });
        vk.cmd_bind_shaders(cmd, &[VK_SHADER_STAGE_COMPUTE_BIT], &[rows[0].shader.shader()]);
        if self.pen.marks() {
            self.say_materials(cmd, rows);
        }
        unsafe { page.pass.record(cmd, rows.len(), page.shaders.iter().map(|s| s.shader())) };
        true
    }
}
