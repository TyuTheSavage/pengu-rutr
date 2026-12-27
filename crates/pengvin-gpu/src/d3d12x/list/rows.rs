use std::sync::Arc;

use pengvin_core::cuts::Cut;
use pengvin_shader::lane::table as native_table;
use pengvin_shader::recode::table;
use pengvin_shader::spirv::MESH_SHAPE;
use smallvec::SmallVec;

use super::super::{dispatch_time, draw_probe};
use super::depth::{GIVEN, Groups, Rows, WORDS};
use super::*;

pub(in crate::d3d12x) static ROWS: Cut = Cut::new(35);
pub(in crate::d3d12x) static LOOSE: Cut = Cut::new(36);

pub(super) type Shape = [u32; MESH_SHAPE as usize];

#[derive(Clone, Copy)]
pub(super) struct Row {
    shared: [u32; table::WORDS.start],
    reads: u32,
    pub(super) words: [u32; WORDS],
}

impl Row {
    pub(super) fn shared_read(&self) -> [u32; table::WORDS.start] {
        std::array::from_fn(|w| if self.reads >> w & 1 != 0 { self.shared[w] } else { 0 })
    }

    fn shares(&self, held: &[u32; table::WORDS.start]) -> bool {
        self.shared.iter().zip(held).enumerate().all(|(w, (own, held))| own == held || self.reads >> w & 1 == 0)
    }
}

struct Next {
    key: pipeline::Targets,
    held: Arc<Binding>,
    row: Row,
    groups: Groups,
}

pub(super) struct Pending {
    next: Option<Next>,
    table: Option<(pipeline::Targets, Arc<Binding>)>,
    serial: usize,
    resolved: u16,
    quad_mask: u64,
    tag: u32,
    first: Groups,
    given: bool,
    shared: [u32; table::WORDS.start],
    plain: [u32; 64],
    plain_bytes: u32,
    rows: Rows,
}

impl Default for Pending {
    fn default() -> Self {
        Self {
            next: None,
            table: None,
            serial: 0,
            resolved: UNRESOLVED,
            quad_mask: sample_mask::ALL,
            tag: 0,
            first: Groups::Given(0),
            given: true,
            shared: [0; table::WORDS.start],
            plain: [0; 64],
            plain_bytes: 0,
            rows: Rows::default(),
        }
    }
}

impl Pending {
    #[inline]
    pub(super) fn any(&self) -> bool {
        !self.rows.words.is_empty()
    }

    #[inline]
    pub(super) fn begins(&self) -> bool {
        self.next.is_some()
    }

    pub(super) fn abandon(&mut self) {
        self.next = None;
        self.table = None;
        self.rows.clear();
    }

    fn push(&mut self, row: &Row, groups: Groups) {
        self.rows.words.push(row.words);
        self.rows.pairs.push(groups.pair());
        self.given &= matches!(groups, Groups::Given(_));
    }
}

pub(super) fn takes_tables(vk: &backend::VkBackend) -> bool {
    mesh::tables() || joins_colors(vk)
}

fn joins_colors(vk: &backend::VkBackend) -> bool {
    matches!(vk.host_gfx, pengvin_shader::HostGfx::Gfx11 | pengvin_shader::HostGfx::Gfx12)
        && !vk.mesh_via_compute()
        && vk.quad_mask_on_card().is_some()
        && vk.fns.cmd_draw_mesh_tasks_indirect2.is_some()
        && kernels::bound(kernels::Kernel::TableRows).is_some()
}

fn launches(&[groups, how]: &[u64; 2]) -> u64 {
    if how == GIVEN { backend::MESH_GROUPS_KNOWN | groups } else { groups }
}

impl CommandList {
    pub(super) fn join_rows(&mut self, groups: Groups) -> bool {
        if self.cmd == 0 || !ROWS.on() || groups.needs_single_draw(self) {
            return false;
        }
        if self.shadows_traced {
            self.finish_shadows();
        }
        let Some(pso) = self.graphics.pso.take() else { return false };
        let joined = self.join_row(&pso, groups);
        self.graphics.pso = Some(pso);
        joined
    }

    fn join_row(&mut self, pso: &pipeline::PipelineState, groups: Groups) -> bool {
        let Some(reads) = pso.row_reads().filter(|_| pso.mesh) else { return false };
        match groups {
            Groups::Given(0) => return true,
            Groups::Given(n) if n > kernels::MESH_GROUPS => return false,
            _ => {}
        }
        let Some(row) = self.row(pso, reads) else { return false };
        if self.follows(pso, &row, groups) {
            self.rows.push(&row, groups);
            self.draws_recorded += 1;
            if bound::sampling(self.draws_recorded, pso.serial) {
                self.bound_work(bound::Stage::Mesh, pso, false);
            }
            return true;
        }
        self.flush_mesh_rows();
        if !self.takes_rows(pso) {
            return false;
        }
        let read = matches!(groups, Groups::Read { .. });
        if read && !self.open_batch() {
            return false;
        }
        let Some((key, held)) = self.row_binding(pso) else { return false };
        self.rows.next = Some(Next { key, held, row, groups });
        self.draws_recorded += 1;
        self.draw_bound(pso, true, DrawCall::Mesh([1; 3]));
        self.rows.next = None;
        true
    }

    fn takes_rows(&self, pso: &pipeline::PipelineState) -> bool {
        let Some(vk) = backend::get() else { return false };
        joins_colors(vk)
            && pso.regeneration.is_none()
            && self.outside_queries_and_predication()
            && !bound::full_frame()
            && !draw_probe::active()
            && !dispatch_time::draws_active()
    }

    fn follows(&self, pso: &pipeline::PipelineState, row: &Row, groups: Groups) -> bool {
        let rows = &self.rows;
        let quad_mask = if self.pipeline_after_mask { sample_mask::ALL } else { self.sample_mask };
        rows.any()
            && rows.serial == pso.serial
            && rows.quad_mask == quad_mask
            && rows.resolved == self.graphics.resolved
            && self.graphics.resolved != UNRESOLVED
            && row.shares(&rows.shared)
            && rows.rows.words.len() < table::ROWS
            && self.rendering
            && self.dynamic_dirty & !self.deferred_dynamic(true) == 0
            && self.outside_queries_and_predication()
            && (matches!(groups, Groups::Given(_)) || self.batch.is_some())
    }

    pub(super) fn row(&mut self, pso: &pipeline::PipelineState, reads: pipeline::rows::Reads) -> Option<Row> {
        let mut mesh = [0; 32];
        let mut pixel = [0; 32];
        if let Some(user) = self.graphics.mesh_user {
            self.fill_stage_file(&mut mesh, user, true);
            pixel = mesh;
        } else {
            for &user in pso.users() {
                let into = if user.kind == pipeline::StageKind::Pixel { &mut pixel } else { &mut mesh };
                self.fill_stage_file(into, user, true);
            }
        }
        let differ = table::WORDS.filter(|&w| mesh[w] != pixel[w]).fold(0u32, |all, w| all | 1 << w) & reads.pixel.unwrap_or(0);
        if differ & reads.mesh != 0 {
            return None;
        }
        table::WORDS.filter(|&w| differ >> w & 1 != 0).for_each(|w| mesh[w] = pixel[w]);
        let (shared, rest) = mesh.split_first_chunk()?;
        Some(Row { shared: *shared, reads: reads.mesh, words: *rest.first_chunk()? })
    }

    pub(super) fn row_binding(&mut self, pso: &pipeline::PipelineState) -> Option<(pipeline::Targets, Arc<Binding>)> {
        let key = pipeline::Targets {
            topology_type: 0,
            rect: false,
            masked: false,
            mesh_statistics: false,
            mesh_rows: false,
            mesh_table: true,
            ..self.targets
        };
        if let Some(at) = self.graphics_resolved.find(pso.serial, &key) {
            return Some((key, self.graphics_resolved.slots[usize::from(at)].held.clone()?));
        }
        if super::super::objects::warm::playing() && !pso.graphics_made(&key) {
            let _ = pso.graphics_soon(&key, std::time::Duration::ZERO);
            return None;
        }
        let Some(held) = pso.graphics_bound(&key) else {
            pso.refuse_rows();
            return None;
        };
        self.graphics.resolved = UNRESOLVED;
        self.graphics_resolved.place(pso.serial, key, Arc::clone(&held));
        Some((key, held))
    }

    pub(super) fn begin_rows(&mut self, vk: &'static backend::VkBackend, pso: &pipeline::PipelineState, quad_mask: u64) {
        let Some(Next { key, held, row, groups }) = self.rows.next.take() else { return };
        let plain_key = pipeline::Targets { mesh_table: false, ..key };
        let plain = self.graphics_resolved.held(self.graphics.resolved).expect("resolved graphics state");
        let same = self.graphics_resolved.key(self.graphics.resolved) == Some(&plain_key) && plain.draw_state_id == held.draw_state_id;
        let short = self.graphics.mesh_user.filter(|_| vk.quad_mask_on_card().is_some());
        let mut plain = [0; 64];
        match short {
            Some(user) => self.fill_stage_file(&mut plain[..32], user, true),
            None => self.graphics_words_into(&mut plain, pso),
        }
        let rows = &mut self.rows;
        rows.table = Some((key, held));
        rows.serial = pso.serial;
        rows.resolved = self.graphics.resolved;
        rows.quad_mask = quad_mask;
        rows.tag = self.calls;
        rows.first = groups;
        rows.given = true;
        rows.shared = row.shared;
        rows.plain = plain;
        rows.plain_bytes = if short.is_some() { 128 } else { 256 };
        rows.rows.start(pso);
        rows.push(&row, groups);
        if !same {
            self.flush_rows();
        }
    }

    #[inline]
    pub(super) fn flush_rows(&mut self) {
        if self.rows.any() {
            self.emit_rows();
        }
    }

    #[inline(never)]
    fn emit_rows(&mut self) {
        let mut rows = std::mem::take(&mut self.rows);
        let Some(vk) = backend::get() else { return };
        if pengvin_probe::ON {
            crate::vk::probe::tag(self.cmd, rows.tag);
        }
        let done = if rows.rows.words.len() == 1 { self.emit_plain(vk, &rows) } else { self.emit_joined(vk, &rows) };
        if done.is_none() {
            self.recording_error = object::E_OUTOFMEMORY;
        }
        self.cmd_pushed_pso = 0;
        if pengvin_probe::ON {
            crate::vk::probe::tag(self.cmd, self.calls);
        }
        rows.abandon();
        self.rows = rows;
    }

    fn emit_plain(&mut self, vk: &'static backend::VkBackend, rows: &Pending) -> Option<()> {
        let call = match rows.first {
            Groups::Given(n) => DrawCall::Mesh([n, 1, 1]),
            Groups::Read { source, count } => {
                let records = self.mesh_records(source, 12, 1, count)?;
                DrawCall::indirect(indirect::ARG_DISPATCH_MESH, records, 12, 1, 0)
            }
        };
        let programs = self.bind_resolved_graphics(vk, rows.resolved);
        self.push_changed(vk, &rows.plain, rows.plain_bytes);
        self.emit_call(vk, self.cmd, call, programs, None);
        Some(())
    }

    fn emit_joined(&mut self, vk: &'static backend::VkBackend, rows: &Pending) -> Option<()> {
        pengvin_probe::total!("row tables", 1);
        pengvin_probe::total!("row table draws", rows.rows.words.len() as u64);
        let upload = self.table_memory(&rows.rows, rows.given)?;
        let (key, held) = rows.table.as_ref()?;
        let at = match self.graphics_resolved.find(rows.serial, key) {
            Some(at) => at,
            None => {
                self.graphics.resolved = UNRESOLVED;
                self.graphics_resolved.place(rows.serial, *key, Arc::clone(held))
            }
        };
        let programs = self.bind_resolved_graphics(vk, at);
        self.draw_table(vk, upload, &rows.shared, rows.rows.words.len(), programs);
        Some(())
    }

    pub(super) fn draw_rows(
        &mut self,
        vk: &'static backend::VkBackend,
        rows: &Rows,
        shared: &[u32; table::WORDS.start],
        shape: &Shape,
    ) -> Option<()> {
        const SHAPE: usize = pengvin_shader::spirv::MESH_SHAPE_WORD as usize;
        let emit = vk.fns.cmd_draw_mesh_table?;
        let n = rows.words.len();
        pengvin_probe::total!("row tables", 1);
        pengvin_probe::total!("row table draws", n as u64);
        let words = Some(self.alloc_list_upload(Writer::Cpu, size_of_val(&rows.words[..]), 64)).filter(|&at| at != 0)?;
        unsafe { std::ptr::copy_nonoverlapping(rows.words.as_ptr(), words as *mut [u32; WORDS], n) };
        let line = size_of::<[u32; WORDS]>() * native_table::ROWS;
        for (k, pairs) in rows.pairs.chunks(native_table::ROWS).enumerate() {
            let mut push = [0; native_table::ENDS];
            push.copy_from_slice(&self.cmd_pushed[..native_table::ENDS]);
            push[..table::WORDS.start].copy_from_slice(shared);
            push[table::ROWS_ADDRESS..][..2].copy_from_slice(&halves(to_gpu_va(words + (k * line) as u64)));
            push[SHAPE..].copy_from_slice(shape);
            self.push_changed(vk, &push, size_of_val(&push) as u32);
            let groups: SmallVec<[u64; native_table::ROWS]> = pairs.iter().map(launches).collect();
            unsafe { emit(self.cmd, groups.len() as u32, groups.as_ptr(), 4 * native_table::ENDS as u32) };
            self.cmd_pushed_bytes = 4 * native_table::ENDS as u32;
        }
        self.cmd_pushed_pso = 0;
        Some(())
    }

    pub(super) fn note_row(&mut self, pso: &pipeline::PipelineState, groups: Groups) {
        if let Some(call) = groups.call() {
            self.note_draw(pso, call);
        }
    }
}
