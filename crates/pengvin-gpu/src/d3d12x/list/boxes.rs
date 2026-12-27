use std::sync::{Arc, Once, OnceLock};

use pengvin_core::cuts::Cut;
use pengvin_linux::thread::{Class, spawn};
use pengvin_probe::Mutex;

use super::deferred::{self, DrawCall};
use super::{CommandList, DYN_VRS, UNRESOLVED, Writer, allocator};
use crate::d3d12x::backend::{self, UnifiedArena};
use crate::d3d12x::kernels::{self, Kernel};
use crate::d3d12x::marks::InternalSite;
use crate::d3d12x::objects::{self, Bound};
use crate::d3d12x::{barriers, draw_probe, pipeline, sample_mask, textures};
use crate::object::This;
use crate::um::to_gpu_va;

static BOXES: Cut = Cut::new(55);

const VERTEX: u32 = 0x9a60_501b;
const PIXEL: u32 = 0xa97a_22ce;
const TABLE: usize = crate::d3d12x::GRAPHICS_FIRST_USER as usize;
const MOST: u32 = 256;
const ROWS: usize = 16;
const BLOCK: usize = 4 * MOST as usize * ROWS;
const SUMS: usize = 64;

static COUNTERS: UnifiedArena = UnifiedArena::new(true, 256 << 10);
static FREE: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static PROGRAM: OnceLock<Option<Arc<Bound>>> = OnceLock::new();

pub(crate) fn register() {
    BOXES.register("boxes-one-draw");
}

pub(super) fn ready() -> bool {
    BOXES.on() && PROGRAM.get().is_some_and(Option::is_some)
}

fn program() -> Option<&'static Arc<Bound>> {
    static ASKED: Once = Once::new();
    if let Some(made) = PROGRAM.get() {
        return made.as_ref();
    }
    ASKED.call_once(|| {
        let made = spawn(Class::Compile, "pengvin-boxes", 0, || {
            crate::topology::pin_background_worker();
            let made = make().inspect_err(|why| tracing::error!(%why, "boxes: the title's are counted one by one")).ok();
            let _ = PROGRAM.set(made);
        });
        if let Err(why) = made {
            tracing::error!(%why, "boxes: no thread to make their shaders with");
        }
    });
    None
}

fn make() -> Result<Arc<Bound>, String> {
    let vk = backend::get().ok_or("no device")?;
    kernels::bound(Kernel::Boxes).ok_or("their samples have no kernel")?;
    let vertex = crate::shader_words(include_bytes!(concat!(env!("OUT_DIR"), "/boxes_vertex.raw.spv")));
    let pixel = crate::shader_words(include_bytes!(concat!(env!("OUT_DIR"), "/boxes_pixel.raw.spv")));
    let bound = objects::internal_graphics(
        vk,
        &[(backend::VK_SHADER_STAGE_VERTEX_BIT, &vertex), (backend::VK_SHADER_STAGE_FRAGMENT_BIT, &pixel)],
    )?;
    for &shader in bound.shaders() {
        crate::vk::probe::ours("the title's boxes, at once", true, shader, false);
    }
    Ok(bound)
}

#[derive(Clone, Copy)]
pub(super) struct Run {
    at: u64,
    n: u32,
}

impl Run {
    fn end(&self) -> u64 {
        self.at + 4 * u64::from(self.n)
    }

    fn placed(&self) -> (u64, u32) {
        let inside = self.at % BLOCK as u64;
        (self.at - inside, (inside / 4) as u32)
    }
}

pub(super) fn join(runs: &mut Vec<Run>, at: u64) {
    match runs.last_mut() {
        Some(run) if run.end() == at => run.n += 1,
        _ => runs.push(Run { at, n: 1 }),
    }
}

#[derive(Default)]
pub(super) struct Blocks {
    all: Vec<u64>,
    used: usize,
}

impl Blocks {
    pub(super) fn reset(&mut self) {
        self.used = 0;
    }

    fn take(&mut self) -> Option<u64> {
        if self.used == self.all.len() {
            let spare = FREE.lock().unwrap_or_else(|e| e.into_inner()).pop();
            let block = spare.or_else(|| {
                let at = COUNTERS.alloc(BLOCK, BLOCK)?;
                unsafe { std::ptr::write_bytes(at as *mut u8, 0, BLOCK) };
                Some(at as u64)
            })?;
            crate::um::used("the samples of the title's boxes", block, BLOCK as u64);
            self.all.push(block);
        }
        self.used += 1;
        Some(self.all[self.used - 1])
    }
}

impl Drop for Blocks {
    fn drop(&mut self) {
        FREE.lock().unwrap_or_else(|e| e.into_inner()).append(&mut self.all);
    }
}

struct Open {
    vk: &'static backend::VkBackend,
    program: &'static Arc<Bound>,
    serial: usize,
    resolved: u16,
    shape: [u32; 3],
    corners: [u32; 4],
    tables: u64,
    first: u64,
    n: u32,
    most: u32,
    tag: u32,
}

#[derive(Default)]
pub(super) struct Boxes {
    open: Option<Open>,
    block: u64,
    taken: u32,
    runs: Vec<Run>,
    known: (usize, bool),
}

impl Boxes {
    pub(super) fn pending(&self) -> bool {
        self.open.is_some()
    }
}

#[repr(C)]
struct DrawArgs {
    corners: u64,
    tables: u64,
    counts: u64,
    stride: u32,
    records: u32,
    first: u32,
    pad: u32,
}

#[repr(C)]
struct CountArgs {
    counts: u64,
    singles: u64,
    wholes: u64,
    first: u32,
    rows: u32,
    sums: u32,
    empty: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Whole {
    destination: u64,
    first: u32,
    count: u32,
}

pub(super) fn held<'a>(this: This) -> &'a mut CommandList {
    let l = super::staging(this);
    if !l.boxes.pending() {
        l.settle();
    }
    l
}

impl CommandList {
    pub(super) fn settle(&mut self) {
        if self.boxes.pending() || self.mesh_rows.is_some() || self.mesh_batch.emit.is_some() || self.rows.any() {
            self.flush_mesh_rows();
        }
        self.flush_compute_pass();
    }

    pub(super) fn count_box(&mut self, count: u32, instances: u32, first: u32, base: i32, start: u32) -> bool {
        if !self.queries.occluding() || (instances, start) != (1, 0) || self.cmd == 0 || !BOXES.on() {
            return false;
        }
        let Some(pso) = self.graphics.pso.take() else { return false };
        let shape = [count, first, base as u32];
        let taken = self.box_joins(&pso, shape) || {
            self.settle();
            self.box_begins(&pso, shape)
        };
        self.graphics.pso = Some(pso);
        let Some(open) = self.boxes.open.as_mut().filter(|_| taken) else { return false };
        let at = open.first + 4 * u64::from(open.n);
        unsafe { (open.tables as *mut u32).add(open.n as usize).write(self.graphics_user[TABLE]) };
        open.n += 1;
        let full = open.n == open.most;
        self.boxes.taken += 1;
        join(&mut self.boxes.runs, at);
        self.queries.count_in(at);
        self.draws_recorded += 1;
        if full {
            self.flush_boxes();
        }
        true
    }

    fn box_state(&self) -> bool {
        (self.pipeline_after_mask || self.sample_mask == sample_mask::ALL)
            && !self.has_predicate()
            && !self.counting_statistics()
    }

    fn box_joins(&self, pso: &pipeline::PipelineState, shape: [u32; 3]) -> bool {
        self.boxes.open.as_ref().is_some_and(|open| {
            open.serial == pso.serial
                && open.resolved == self.graphics.resolved
                && open.shape == shape
                && open.corners == self.vertex_buffers[0]
                && !self.ib_dirty
                && self.rendering
                && self.dynamic_dirty & !self.deferred_dynamic(false) == 0
                && self.box_state()
        })
    }

    fn box_begins(&mut self, pso: &pipeline::PipelineState, shape: [u32; 3]) -> bool {
        if self.boxes.known.0 != pso.serial {
            let theirs = !pso.mesh && pso.graphics_programs().is_some_and(|programs| {
                [VERTEX, PIXEL].iter().all(|id| programs.iter().any(|(_, code, _)| code.program_id() == *id))
            });
            self.boxes.known = (pso.serial, theirs);
        }
        if !self.boxes.known.1
            || !self.box_state()
            || self.rect_stage
            || self.targets.samples != 1
            || self.index_buffer.va == 0
            || draw_probe::active()
        {
            return false;
        }
        let Some(vk) = backend::get() else { return false };
        if !backend::shader_target().native_lanes() {
            return false;
        }
        let Some(topology @ 3) = self.topology.map(backend::topology_type) else { return false };
        let Some(program) = program() else { return false };
        if self.boxes.block == 0 || self.boxes.taken == MOST {
            let Some(block) = allocator(self.allocator).and_then(|a| a.box_block()) else { return false };
            (self.boxes.block, self.boxes.taken) = (block, 0);
        }
        let most = MOST - self.boxes.taken;
        let tables = self.alloc_list_upload(Writer::Cpu, 4 * most as usize, 16);
        if tables == 0 {
            return false;
        }
        let mut dirty = barriers::DirtyStages::GFX_SHADERS;
        if self.has_rtv {
            dirty |= barriers::DirtyStages::COLOR_ATT;
        }
        if self.dsv.is_some() {
            dirty |= barriers::DirtyStages::DEPTH_ATT;
        }
        self.dirty_stages.mark(dirty);
        self.quad_hidden = 0;
        let in_twin = self.dsv.is_some_and(|dsv| dsv.tested_in_twin);
        self.select_read_depth(
            || if in_twin { pso.leaves_stencil() } else { vk.ctx.extensions.maintenance8 && pso.tests_equal_depth_only() },
            textures::read_depth,
        );
        if !self.resolve_with_depth(|list| list.resolve_graphics(pso, topology, false, false, true)) {
            return false;
        }
        let colourless = self.graphics_resolved.held(self.graphics.resolved).and_then(|held| held.draw.as_deref())
            .is_some_and(|draw| draw.samples == 1 && draw.alpha_to_coverage == 0 && draw.blend.masks[..draw.blend.count].iter().all(|&mask| mask == 0));
        if !colourless {
            return false;
        }
        self.prepare_draw(vk, pso, sample_mask::ALL);
        self.close_occlusion();
        let paced = (self.shading_rate, self.graphics.vrs_mode);
        (self.shading_rate, self.graphics.vrs_mode) = ([1, 1], pipeline::VrsMode::FullRes);
        self.dynamic_dirty |= DYN_VRS;
        self.sync_dynamic_state(vk, false);
        (self.shading_rate, self.graphics.vrs_mode) = paced;
        self.apply_restart(pso.strip_cut, true);
        if !self.bind_index_buffer() {
            self.dynamic_dirty |= DYN_VRS;
            return false;
        }
        self.boxes.open = Some(Open {
            vk,
            program,
            serial: pso.serial,
            resolved: self.graphics.resolved,
            shape,
            corners: self.vertex_buffers[0],
            tables,
            first: self.boxes.block + 4 * u64::from(self.boxes.taken),
            n: 0,
            most,
            tag: self.calls,
        });
        true
    }

    pub(super) fn flush_boxes(&mut self) {
        let Some(open) = self.boxes.open.take() else { return };
        self.dynamic_dirty |= DYN_VRS;
        let vk = open.vk;
        if pengvin_probe::ON {
            crate::vk::probe::tag(self.cmd, open.tag);
        }
        if self.graphics.bound.is_none() {
            vk.descriptors.bind(self.cmd, backend::VK_PIPELINE_BIND_POINT_GRAPHICS, vk.pipeline_layout);
        }
        if self.pen.marks() {
            self.step(true, crate::vk::trail::own(*b"BOXS", 0));
        }
        open.program.bind_diff(vk, self.cmd, self.graphics.bound.as_ref());
        self.graphics.bound = Some(open.program.id());
        self.graphics_resolved.active = UNRESOLVED;
        let [low, high, records, _] = open.corners;
        let (counts, first) = Run { at: open.first, n: open.n }.placed();
        let args = DrawArgs {
            corners: to_gpu_va(u64::from(high & 0xffff) << 32 | u64::from(low)),
            tables: to_gpu_va(open.tables),
            counts: to_gpu_va(counts),
            stride: high >> 16 & 0x3fff,
            records,
            first,
            pad: 0,
        };
        const WORDS: usize = size_of::<DrawArgs>() / 4;
        let mut words = [0; 64];
        words[..WORDS].copy_from_slice(unsafe { &*(&raw const args).cast::<[u32; WORDS]>() });
        self.push_changed(vk, &words, 4 * WORDS as u32);
        self.cmd_pushed_pso = 0;
        let [count, start, base] = open.shape;
        let call = DrawCall::Indexed { count, instances: open.n, first: start, base_vertex: base as i32, first_instance: 0 };
        deferred::emit(vk, self.cmd, call, None, None);
        if pengvin_probe::ON {
            crate::vk::probe::tag(self.cmd, self.calls);
        }
        if open.n > 1 {
            static FIRST: Once = Once::new();
            FIRST.call_once(|| tracing::info!(boxes = open.n, "boxes: the title's are counted at once"));
        }
    }

    pub(super) fn gather_boxes(&mut self, vk: &backend::VkBackend, wanted: &[(Run, u64)]) {
        let keep = self.queries.holds_boxes();
        let runs = if keep { self.boxes.runs.clone() } else { std::mem::take(&mut self.boxes.runs) };
        for run in runs {
            let mut singles = vec![0u64; run.n as usize];
            let mut wholes = Vec::new();
            for &(one, destination) in wanted.iter().filter(|(one, _)| (run.at..run.end()).contains(&one.at)) {
                let first = ((one.at - run.at) / 4) as usize;
                if one.n == 1 && singles[first] == 0 {
                    singles[first] = destination;
                } else {
                    wholes.push(Whole { destination, first: first as u32, count: one.n });
                }
            }
            let at = self.transient(size_of_val(&singles[..]));
            let sums = if wholes.is_empty() { 0 } else { self.transient(size_of_val(&wholes[..])) };
            if at == 0 || (sums == 0) != wholes.is_empty() {
                self.recording_error = crate::object::E_OUTOFMEMORY;
                return;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(singles.as_ptr(), at as *mut u64, singles.len());
                std::ptr::copy_nonoverlapping(wholes.as_ptr(), sums as *mut Whole, wholes.len());
            }
            let parts = wholes.len().div_ceil(SUMS).max(1);
            let (counts, box_first) = run.placed();
            for part in 0..parts {
                let last = part + 1 == parts;
                if last && part != 0 {
                    between_kernels(self.cmd);
                }
                let args = CountArgs {
                    counts: to_gpu_va(counts),
                    singles: if last { to_gpu_va(at) } else { 0 },
                    wholes: to_gpu_va(sums) + (part * SUMS * size_of::<Whole>()) as u64,
                    first: box_first,
                    rows: run.n,
                    sums: (wholes.len() - part * SUMS).min(SUMS) as u32,
                    empty: u32::from(last && !keep),
                };
                self.own(*b"KRNL", Kernel::Boxes as u32);
                super::commands::run_kernel(vk, self.cmd, Kernel::Boxes, super::commands::bytes_of(&args), InternalSite::GatherQueries, 1);
            }
        }
    }

    pub(super) fn has_box_samples(&self) -> bool {
        !self.boxes.runs.is_empty()
    }
}

pub(super) fn between_kernels(cmd: backend::VkCommandBuffer) {
    barriers::emit(
        cmd,
        backend::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        backend::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        backend::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        backend::VK_ACCESS_2_SHADER_STORAGE_READ_BIT | backend::VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    );
}

impl super::CommandAllocator {
    fn box_block(&self) -> Option<u64> {
        self.pool.lock().unwrap_or_else(|e| e.into_inner()).boxes.take()
    }
}
