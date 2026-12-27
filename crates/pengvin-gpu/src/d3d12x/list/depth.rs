use std::hash::{Hash, Hasher};
use std::sync::Arc;

use pengvin_core::cuts::Cut;
use pengvin_shader::recode::table;

use crate::vk::tape::warm;

use super::super::pipeline::depth::Leaves;
use super::super::{dispatch_time, draw_probe};
use super::rows::{LOOSE, ROWS};
use super::*;

pub(in crate::d3d12x) static TABLES: Cut = Cut::new(40);

pub(super) const WORDS: usize = table::WORDS.end - table::WORDS.start;
const PLACES: usize = 1024;
pub(super) const GIVEN: u64 = 1;
pub(super) const CHANGED: u16 = DYN_VIEWPORT | DYN_SCISSOR | DYN_CULL | DYN_STENCIL | DYN_DEPTH_BOUNDS | DYN_DEPTH_BIAS | DYN_DRAW | DYN_VRS;

#[derive(Clone, Copy)]
pub(super) enum Groups {
    Given(u32),
    Read { source: u64, count: u64 },
}

impl Groups {
    pub(super) fn needs_single_draw(self, list: &CommandList) -> bool {
        matches!(self, Self::Given(_))
            && !list.has_rtv
            && list.dsv.is_some_and(|d| {
                matches!(d.width, 1024 | 2048 | 4096) && d.height == 4 * d.width && list.scissors[0].offset.y == (3 * d.width) as i32
            })
            && super::super::SUN_FIT.load(std::sync::atomic::Ordering::Relaxed) & super::super::OUTER != 0
    }

    pub(super) fn call(self) -> Option<DrawCall> {
        mesh::tables().then(|| match self {
            Self::Given(n) => DrawCall::Mesh([n, 1, 1]),
            Self::Read { source, .. } => DrawCall::indirect(indirect::ARG_DISPATCH_MESH, source, 12, 1, 0),
        })
    }

    pub(super) fn pair(self) -> [u64; 2] {
        match self {
            Self::Given(n) => [u64::from(n), GIVEN],
            Self::Read { source, count } => [to_gpu_va(source), to_gpu_va(count)],
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Left {
    greater: bool,
    colors: u32,
    stencil: Option<(u8, Option<u32>)>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Look {
    pub(super) bound: BoundId,
    pub(super) state: u32,
    pub(super) cull: (u32, u32),
    pub(super) bias: [u32; 3],
    pub(super) viewport: [u32; 6],
    pub(super) scissor: [i32; 4],
    pub(super) stencil: Option<(u32, u32)>,
    pub(super) quad_mask: u64,
    pub(super) rate: [u32; 2],
    pub(super) shared: [u32; table::WORDS.start],
}

pub(super) struct Table {
    pub(super) look: Look,
    pub(super) serial: usize,
    pub(super) key: pipeline::Targets,
    pub(super) held: Arc<Binding>,
    pub(super) viewport: VkViewport,
    pub(super) scissor: VkRect2D,
    pub(super) bias: (f32, f32, f32),
    pub(super) tag: u32,
    pub(super) given: bool,
    pub(super) shape: rows::Shape,
    pixel: bool,
}

#[derive(Default)]
pub(super) struct Rows {
    pub(super) words: Vec<[u32; WORDS]>,
    pub(super) pairs: Vec<[u64; 2]>,
    plan: Option<&'static warm::Plan>,
}

pub(super) struct Upload {
    words: u64,
    ends: u64,
    call: DrawCall,
    hint: Option<warm::Rows>,
}

impl Rows {
    pub(super) fn start(&mut self, pso: &pipeline::PipelineState) {
        static EMPTY: warm::Plan = warm::Plan { mesh: None, tables: Vec::new() };
        self.plan = warm::wanted().then(|| pso.first_reads().unwrap_or(&EMPTY));
    }

    pub(super) fn clear(&mut self) {
        self.words.clear();
        self.pairs.clear();
    }
}

struct Mixed(u64);

impl Hasher for Mixed {
    fn finish(&self) -> u64 {
        self.0 ^ self.0 >> 32
    }

    fn write(&mut self, bytes: &[u8]) {
        for part in bytes.chunks(8) {
            let mut word = [0; 8];
            word[..part.len()].copy_from_slice(part);
            self.0 = (self.0.rotate_left(5) ^ u64::from_le_bytes(word)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
}

#[derive(Default)]
struct Places {
    at: Vec<(u32, u32)>,
    turn: u32,
}

impl Places {
    fn start(&mut self) {
        self.turn = self.turn.wrapping_add(1);
        if self.at.is_empty() || self.turn == 0 {
            self.at.clear();
            self.at.resize(PLACES, (0, 0));
            self.turn = 1;
        }
    }

    fn find(&self, look: &Look, tables: &[Table]) -> Result<usize, usize> {
        let mut mixed = Mixed(0);
        look.hash(&mut mixed);
        let mut place = mixed.finish() as usize % PLACES;
        loop {
            match self.at[place] {
                (turn, at) if turn == self.turn => {
                    if tables[at as usize].look == *look {
                        return Ok(place);
                    }
                }
                _ => return Err(place),
            }
            place = (place + 1) % PLACES;
        }
    }
}

#[derive(Default)]
pub(super) struct Pending {
    tables: Vec<Table>,
    rows: Vec<Rows>,
    left: Option<Left>,
    places: Places,
    order: Vec<u32>,
}

impl Pending {
    #[inline]
    pub(super) fn any(&self) -> bool {
        !self.tables.is_empty()
    }

    pub(super) fn abandon(&mut self) {
        self.tables.clear();
        self.rows.iter_mut().for_each(Rows::clear);
        self.left = None;
    }
}

fn disjoint(a: VkRect2D, b: VkRect2D) -> bool {
    let before = |x: i32, width: u32, y: i32| i64::from(x) + i64::from(width) <= i64::from(y);
    before(a.offset.x, a.extent.width, b.offset.x)
        || before(b.offset.x, b.extent.width, a.offset.x)
        || before(a.offset.y, a.extent.height, b.offset.y)
        || before(b.offset.y, b.extent.height, a.offset.y)
}

fn launch(total: u32) -> [u32; 3] {
    let y = total.div_ceil(kernels::MESH_GROUPS).max(1);
    [total.div_ceil(y), y, 1]
}

impl CommandList {
    pub(super) fn join_depth(&mut self, groups: Groups) -> bool {
        if self.targets.depth == 0 || self.cmd == 0 || !TABLES.on() {
            return false;
        }
        if self.targets.count != 0 {
            let r = self.scissors[0];
            if !LOOSE.on() || self.dsv.is_none_or(|d| {
                r.offset.x == 0 && r.offset.y == 0 && r.extent.width >= d.width && r.extent.height >= d.height
            }) {
                return false;
            }
        }
        if self.shadows_traced {
            self.finish_shadows();
        }
        let Some(pso) = self.graphics.pso.take() else { return false };
        let joined = self.holds_depth_back(&pso) || self.join_table(&pso, groups);
        self.graphics.pso = Some(pso);
        joined
    }

    fn depth_left(&self, pso: &pipeline::PipelineState) -> Option<Option<Left>> {
        let (greater, stencil, colors) = match pso.leaves(&self.targets) {
            Leaves::Nothing => return Some(None),
            Leaves::Nearest { greater, stencil, colors } => (greater, stencil, colors),
            Leaves::Ordered => return None,
        };
        let stencil = match stencil {
            Some(mask) if colors != 0 => Some((mask, None)),
            Some(mask) if self.stencil_ref_front == self.stencil_ref_back => Some((mask, Some(self.stencil_ref_front))),
            Some(_) => return None,
            None => None,
        };
        Some(Some(Left { greater, colors, stencil }))
    }

    pub(super) fn order_depth(&mut self, pso: &pipeline::PipelineState) {
        let may_switch = self.dynamic_dirty & (DYN_VIEWPORT | DYN_SCISSOR) != 0
            && super::super::c2::enabled()
            && self.dsv.is_some_and(|d| d.height == d.width * 4);
        if self.targets.count == 0 && !may_switch
            && let Some(held) = self.depth.left
            && self.depth_left(pso).is_some_and(|left| left.is_none_or(|left| left == held))
        {
            return;
        }
        pengvin_probe::total!("depth tables cut short by a draw", 1);
        self.flush_depth();
    }

    fn join_table(&mut self, pso: &pipeline::PipelineState, groups: Groups) -> bool {
        if !pso.mesh || pso.regeneration.is_some() || self.read_depth.is_some() || groups.needs_single_draw(self) {
            return false;
        }
        let Some(reads) = pso.row_reads().filter(|reads| reads.pixel.is_none() || ROWS.on()) else { return false };
        if reads.pixel.is_some() && mesh::tables() {
            return false;
        }
        let Some(Some(left)) = self.depth_left(pso) else { return false };
        let quad_mask = if self.pipeline_after_mask { sample_mask::ALL } else { self.sample_mask };
        if quad_mask != sample_mask::ALL && self.targets.count == 0
            || self.viewport_count != 1
            || self.scissor_count != 1
            || !self.outside_queries_and_predication()
            || bound::full_frame()
            || draw_probe::active()
            || dispatch_time::draws_active()
        {
            return false;
        }
        let Some(vk) = backend::get() else { return false };
        if !rows::takes_tables(vk)
            || self.targets.samples != 1
            || self.targets.count == 0 && !self.targets.mesh_pass(vk.host_gfx)
        {
            return false;
        }
        let native = mesh::tables();
        match groups {
            Groups::Given(0) => return true,
            Groups::Given(n) if n > kernels::MESH_GROUPS => return false,
            Groups::Read { source, count } if native => {
                if count != 0 || source == 0 {
                    return false;
                }
                crate::um::reach("indirect mesh arguments", source, 12);
            }
            _ => {}
        }
        let Some(row) = self.row(pso, reads) else { return false };
        let pair = groups.pair();
        if self.depth.left.is_some_and(|held| held != left) {
            pengvin_probe::total!("depth tables cut short by a state", 1);
            self.flush_depth();
        }
        if self.boxes.pending() || self.mesh_rows.is_some() || self.mesh_batch.emit.is_some() || self.rows.any() || self.leaves.any() {
            self.flush_mesh_rows();
        }
        if pair[1] != GIVEN && !native && !self.open_batch() {
            return false;
        }
        self.prepare_draw(vk, pso, quad_mask);
        if !self.rendering {
            return false;
        }
        let Some((key, held)) = self.row_binding(pso) else { return false };
        let shape = if native { self.triangle_shape(pso) } else { Default::default() };
        self.note_row(pso, groups);
        let bias = self.depth_bias.unwrap_or(self.graphics.depth_bias);
        let (viewport, scissor) = (self.viewports[0], self.scissors[0]);
        let look = Look {
            bound: held.bound.id(),
            state: held.draw_state_id,
            cull: self.graphics.cull,
            bias: [bias.0, bias.1, bias.2].map(f32::to_bits),
            viewport: viewport_bits(viewport),
            scissor: [scissor.offset.x, scissor.offset.y, scissor.extent.width as i32, scissor.extent.height as i32],
            stencil: left.stencil.map(|_| (self.stencil_ref_front, self.stencil_ref_back)),
            quad_mask,
            rate: self.draw_rate(),
            shared: row.shared_read(),
        };
        let tag = self.calls;
        let depth = &mut self.depth;
        if depth.tables.is_empty() {
            depth.places.start();
        } else if depth.tables.len() == PLACES / 2 {
            self.flush_depth();
            return self.join_table(pso, groups);
        }
        let at = match depth.places.find(&look, &depth.tables) {
            Ok(place) if {
                let at = depth.places.at[place].1 as usize;
                depth.rows[at].words.len() < table::ROWS
                    && (key.count == 0 || depth.tables[at + 1..].iter().all(|t| disjoint(scissor, t.scissor)))
            } => depth.places.at[place].1 as usize,
            Ok(place) | Err(place) => {
                let at = depth.tables.len();
                if depth.rows.len() == at {
                    depth.rows.push(Rows::default());
                }
                depth.rows[at].start(pso);
                let pixel = reads.pixel.is_some();
                depth.tables.push(Table { look, serial: pso.serial, key, held, viewport, scissor, bias, tag, given: true, shape, pixel });
                depth.places.at[place] = (depth.places.turn, at as u32);
                at
            }
        };
        depth.left = Some(left);
        depth.tables[at].given &= pair[1] == GIVEN;
        let rows = &mut depth.rows[at];
        rows.words.push(row.words);
        rows.pairs.push(pair);
        self.draws_recorded += 1;
        if bound::sampling(self.draws_recorded, pso.serial) {
            self.bound_work(bound::Stage::Mesh, pso, false);
        }
        true
    }

    #[inline]
    pub(super) fn flush_depth(&mut self) {
        self.flush_leaves();
        if self.depth.any() {
            self.flush_mesh_rows();
            self.emit_tables();
        }
    }

    #[inline(never)]
    fn emit_tables(&mut self) {
        let mut depth = std::mem::take(&mut self.depth);
        let Some(vk) = backend::get() else {
            depth.abandon();
            self.depth = depth;
            return;
        };
        let raster = (self.viewports[0], self.viewport_count, self.scissors[0], self.scissor_count);
        let given = (self.depth_bias, self.graphics.cull, self.graphics.depth_bounds, self.stencil_ref_front, self.stencil_ref_back);
        let paced = (self.shading_rate, self.graphics.vrs_mode);
        (self.viewport_count, self.scissor_count, self.graphics.depth_bounds) = (1, 1, false);
        self.graphics.vrs_mode = pipeline::VrsMode::FullRes;
        pengvin_probe::total!("depth tables", depth.tables.len() as u64);
        let Pending { tables, rows, order, .. } = &mut depth;
        order.clear();
        order.extend(0..tables.len() as u32);
        let colors = tables[0].key.count != 0;
        if !colors {
            order.sort_unstable_by_key(|&at| {
                let table = &tables[at as usize];
                let Look { viewport, scissor, state, stencil, quad_mask, rate, cull, bias, bound, .. } = table.look;
                (viewport, scissor, quad_mask, rate, table.pixel, state, stencil, cull, bias, bound.word(), at)
            });
        }
        for at in order.iter().map(|&at| at as usize) {
            pengvin_probe::total!("depth table draws", rows[at].words.len() as u64);
            self.emit_table(vk, &tables[at], &rows[at]);
            rows[at].clear();
        }
        tables.clear();
        depth.left = None;
        self.depth = depth;
        (self.viewports[0], self.viewport_count, self.scissors[0], self.scissor_count) = raster;
        (self.depth_bias, self.graphics.cull, self.graphics.depth_bounds, self.stencil_ref_front, self.stencil_ref_back) = given;
        (self.shading_rate, self.graphics.vrs_mode) = paced;
        self.graphics.resolved = UNRESOLVED;
        self.dynamic_dirty |= CHANGED;
        self.cmd_pushed_pso = 0;
        self.dirty_stages.mark(barriers::DirtyStages::GFX_SHADERS | barriers::DirtyStages::DEPTH_ATT);
        if colors {
            self.dirty_stages.mark(barriers::DirtyStages::COLOR_ATT);
        }
        if pengvin_probe::ON {
            crate::vk::probe::tag(self.cmd, self.calls);
        }
    }

    pub(super) fn emit_table(&mut self, vk: &'static backend::VkBackend, table: &Table, rows: &Rows) {
        let upload = if mesh::tables() { None } else { self.table_memory(rows, table.given) };
        if upload.is_none() && !mesh::tables() {
            self.recording_error = object::E_OUTOFMEMORY;
            return;
        }
        let resolved = match self.graphics_resolved.find(table.serial, &table.key) {
            Some(at) => at,
            None => self.graphics_resolved.place(table.serial, table.key, Arc::clone(&table.held)),
        };
        let applied = self.applied_dynamic.stencil_front.zip(self.applied_dynamic.stencil_back);
        if let Some(references) = table.look.stencil.or(applied) {
            (self.stencil_ref_front, self.stencil_ref_back) = references;
        }
        if let Some(set) = vk.quad_mask_on_card()
            && self.quad_on_card != Some(table.look.quad_mask)
        {
            unsafe { set(self.cmd, table.look.quad_mask) };
            self.quad_on_card = Some(table.look.quad_mask);
        }
        self.graphics.resolved = resolved;
        self.graphics.cull = table.look.cull;
        self.depth_bias = Some(table.bias);
        self.shading_rate = table.look.rate;
        self.viewports[0] = table.viewport;
        self.scissors[0] = table.scissor;
        self.dynamic_dirty |= CHANGED;
        if pengvin_probe::ON {
            crate::vk::probe::tag(self.cmd, table.tag);
        }
        let programs = self.bind_resolved_graphics(vk, resolved);
        self.sync_dynamic_state(vk, true);
        match upload {
            Some(upload) => self.draw_table(vk, upload, &table.look.shared, rows.words.len(), programs),
            None => {
                if self.draw_rows(vk, rows, &table.look.shared, &table.shape).is_none() {
                    self.recording_error = object::E_OUTOFMEMORY;
                }
            }
        }
    }

    pub(super) fn draw_table(
        &mut self,
        vk: &'static backend::VkBackend,
        upload: Upload,
        shared: &[u32; table::WORDS.start],
        n: usize,
        programs: Option<[u32; 4]>,
    ) {
        let Upload { words, ends, call, hint } = upload;
        let mut push = [0; table::PUSH_WORDS];
        push[..table::WORDS.start].copy_from_slice(shared);
        push[table::ROWS_ADDRESS..][..2].copy_from_slice(&halves(to_gpu_va(words)));
        let short = if n <= table::SHORT_ROWS { table::SHORT } else { 0 };
        push[table::ENDS_ADDRESS..][..2].copy_from_slice(&halves(to_gpu_va(ends) | u64::from(short)));
        self.push_changed(vk, &push, 4 * table::PUSH_WORDS as u32);
        if let Some(hint) = hint {
            warm::rows(self.cmd, hint);
        }
        self.emit_call(vk, self.cmd, call, programs, None);
    }

    pub(super) fn table_memory(&mut self, rows: &Rows, given: bool) -> Option<Upload> {
        let n = rows.words.len();
        let held = size_of_val(&rows.words[..]);
        let needs_pairs = !given || rows.plan.is_some_and(|p| p.mesh.is_some());
        let room = held + if needs_pairs { size_of_val(&rows.pairs[..]) } else { 0 };
        let words = Some(self.alloc_list_upload(Writer::Cpu, room, 64)).filter(|&at| at != 0)?;
        unsafe { std::ptr::copy_nonoverlapping(rows.words.as_ptr(), words as *mut [u32; WORDS], n) };
        let pairs = words + held as u64;
        if needs_pairs {
            unsafe { std::ptr::copy_nonoverlapping(rows.pairs.as_ptr(), pairs as *mut [u64; 2], n) };
        }
        let hint = rows.plan.map(|plan| warm::Rows { words: to_gpu_va(words), groups: to_gpu_va(pairs), count: n as u32, plan });
        let size = table::ENDS as usize + 4 * n.next_multiple_of(16);
        if given {
            let ends = Some(self.alloc_list_upload(Writer::Cpu, size, 64)).filter(|&at| at != 0)?;
            let mut out = [0u32; (table::ENDS - table::TOPS) as usize / 4 + table::ROWS];
            let (tops, lasts) = out.split_at_mut((table::ENDS - table::TOPS) as usize / 4);
            let mut total = 0;
            for (i, last) in lasts.iter_mut().enumerate() {
                total += rows.pairs.get(i).map_or(0, |row| row[0] as u32);
                *last = total;
            }
            for (top, last) in tops.iter_mut().zip(lasts.iter().skip(15).step_by(16)) {
                *top = *last;
            }
            let bytes = size - table::TOPS as usize;
            unsafe { std::ptr::copy_nonoverlapping(out.as_ptr().cast::<u8>(), (ends + u64::from(table::TOPS)) as *mut u8, bytes) };
            return Some(Upload { words, ends, call: DrawCall::Mesh(launch(total)), hint });
        }
        let copy = Some(self.alloc_list_upload(Writer::Gpu, held + size, 64)).filter(|&at| at != 0)?;
        let ends = copy + held as u64;
        let stats = Some(commands::stats_block(Records::Mesh)).filter(|&at| at != 0)?;
        let slot = self.table_job()?;
        let job = tables::Job {
            pairs: to_gpu_va(pairs),
            destination: to_gpu_va(ends),
            stats: to_gpu_va(stats),
            words: to_gpu_va(words),
            copy: to_gpu_va(copy),
            rows: n as u32,
            most: kernels::MESH_GROUPS,
        };
        unsafe { slot.write(job) };
        Some(Upload { words: copy, ends, call: DrawCall::indirect(indirect::ARG_DISPATCH_MESH, ends, 12, 1, 0), hint })
    }
}
