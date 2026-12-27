use std::borrow::Cow;
use std::cmp::Reverse;
use std::sync::{Arc, OnceLock};

use pengvin_core::cuts::Cut;
use pengvin_shader::spirv::{DISPATCH_TABLE, DispatchCell, DispatchRow};

use smallvec::SmallVec;

use super::{BoundId, CommandList, DrawCall, UNRESOLVED, backend, barriers, bound, halves, pipeline, push_words};
use crate::d3d12x::frame::fuse::{Launch, Seat, Sent};
use crate::d3d12x::frame::memory::Uses;
use crate::d3d12x::frame::pass::Body;
use crate::d3d12x::pass_time;
use crate::d3d12x::sends::{self, Note};
use crate::um::to_gpu_va;
use crate::vk::ffi::{VK_PIPELINE_BIND_POINT_COMPUTE, VK_SHADER_STAGE_COMPUTE_BIT, VkCommandBuffer, VkShaderEXT};

pengvin_core::switch!(PLANNED_CROWDS = "dev.gpu.planned_crowds", Nvk, Launch, "Runs a planned list's dispatches of one program as one.");

const LEAST: usize = 4;
const MOST: usize = 4096;
const IDLE: u32 = 256;
const FILLS_THE_CARD: u32 = 1024;
const MOST_CELLS: u32 = 16_384;

static JOIN: Cut = Cut::new(100);

pub(in crate::d3d12x) fn install() {
    JOIN.register("dispatches-in-table");
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub(in crate::d3d12x) struct Row(pub(in crate::d3d12x) [u32; DispatchRow::WORDS]);

type Cell = [u32; DispatchCell::WORDS];

impl Row {
    fn size(&self) -> u32 {
        let [columns, lines] = self.groups();
        columns.saturating_mul(lines)
    }

    fn groups(&self) -> [u32; 2] {
        [self.0[DispatchRow::COLUMNS], self.0[DispatchRow::LINES]]
    }
}

struct Set {
    shader: VkShaderEXT,
    id: BoundId,
    program: u32,
    joined: Option<Arc<pipeline::Binding>>,
    rows: Vec<Row>,
}

#[derive(Default)]
pub(super) struct Joined {
    sets: Vec<Set>,
    spare: Vec<Vec<Row>>,
}

impl Joined {
    pub(super) fn is_empty(&self) -> bool {
        self.sets.is_empty()
    }
}

fn by_cell() -> bool {
    static CELLS: OnceLock<bool> = OnceLock::new();
    *CELLS.get_or_init(|| !backend::shader_target().recodes())
}

pub(in crate::d3d12x) fn cells_bytes(rows: &[Row]) -> usize {
    rows_at(rows) + size_of_val(rows)
}

fn rows_at(rows: &[Row]) -> usize {
    let groups: usize = rows.iter().map(|row| row.size() as usize).sum();
    (groups * size_of::<Cell>()).next_multiple_of(size_of::<Row>())
}

pub(in crate::d3d12x) unsafe fn write_cells(rows: &[Row], memory: u64) -> Option<(u64, u32)> {
    let first = rows_at(rows);
    let at = to_gpu_va(memory);
    if memory == 0 || at >> 32 != (at + cells_bytes(rows) as u64) >> 32 {
        return None;
    }
    let mut cell = memory as *mut Cell;
    let mut groups = 0;
    for (k, row) in rows.iter().enumerate() {
        let [columns, lines] = row.groups();
        let held = (first + k * size_of::<Row>()) as u32;
        groups += row.size();
        for line in 0..lines {
            for column in 0..columns {
                unsafe {
                    cell.write([held, column | line << 16]);
                    cell = cell.add(1);
                }
            }
        }
    }
    unsafe { std::ptr::copy_nonoverlapping(rows.as_ptr(), (memory + first as u64) as *mut Row, rows.len()) };
    Some((at, groups))
}

fn runs(rows: &[Row]) -> impl Iterator<Item = ([u32; 2], &[Row])> {
    let mut rest = rows;
    std::iter::from_fn(move || {
        let [columns, lines] = rest.first()?.groups();
        let mut idle = 0;
        let count = rest
            .iter()
            .take_while(|row| {
                let [x, y] = row.groups();
                idle += columns.saturating_mul(lines).saturating_sub(x * y);
                x <= columns && idle <= IDLE
            })
            .count();
        let (run, after) = rest.split_at(count);
        rest = after;
        Some(([columns, lines], run))
    })
}

fn grids(rows: &[Row]) -> impl Iterator<Item = &[Row]> {
    let mut rest = rows;
    std::iter::from_fn(move || {
        let mut groups = 0;
        let count = rest
            .iter()
            .take_while(|row| {
                groups += row.size();
                groups <= MOST_CELLS
            })
            .count();
        let (grid, after) = rest.split_at(count);
        rest = after;
        (!grid.is_empty()).then_some(grid)
    })
}

pub(super) struct Crowd {
    pub step: usize,
    shader: VkShaderEXT,
    joined: Option<Arc<pipeline::Binding>>,
    rows: Vec<Row>,
}

pub(in crate::d3d12x) struct Crowded {
    lead: Launch,
    joined: Option<Arc<pipeline::Binding>>,
    rows: Vec<Row>,
    grids: SmallVec<[(u64, u32); 1]>,
}

impl Crowded {
    pub(in crate::d3d12x) fn each<'a>(&'a self, mut with: impl FnMut(Sent<'a>)) {
        const AT: usize = DISPATCH_TABLE as usize;
        let mut root = self.lead.root;
        let Some(joined) = self.joined.as_ref().filter(|_| !self.grids.is_empty()) else {
            for row in &self.rows {
                root[..DispatchRow::USERS].copy_from_slice(&row.0[..DispatchRow::USERS]);
                let [x, y] = row.groups();
                with(Sent { root: Cow::Owned(root), call: DrawCall::Dispatch([x, y, 1]), ..Sent::from(&self.lead) });
            }
            return;
        };
        for &(table, groups) in &self.grids {
            root[AT..AT + 2].copy_from_slice(&halves(to_gpu_va(table)));
            with(Sent {
                bound: joined,
                shader: joined.bound.shaders()[0],
                root: Cow::Owned(root),
                bytes: 4 * (AT + 2) as u32,
                call: DrawCall::Dispatch([1, 1, groups]),
                ..Sent::from(&self.lead)
            });
        }
    }

    pub(in crate::d3d12x) fn record(&self, vk: &backend::VkBackend, cmd: VkCommandBuffer, seat: &mut Seat) {
        self.each(|sent| self.lead.send(vk, cmd, seat, (sent.shader, &sent.root, sent.bytes), sent.call));
    }
}

impl CommandList {
    pub(super) fn crowd(&mut self, pso: &pipeline::PipelineState, launch: &Launch, uses: &mut Uses) -> bool {
        let DrawCall::Dispatch(groups @ [x, y, 1]) = launch.call else { return false };
        let users = pso.dispatch.map_or(usize::MAX, |args| usize::from(args.user.sgprs));
        let bound = &launch.bound.bound;
        if launch.threads.is_some() || !groups.iter().all(|n| (1..=65535).contains(n)) || users > DispatchRow::USERS
            || x.saturating_mul(y) > FILLS_THE_CARD || !JOIN.on() || !PLANNED_CROWDS.on() || !by_cell() || bound.compute_special || bound.variant().is_some()
            || pass_time::by_program() || super::super::readback::has_targets()
        {
            return false;
        }
        let shader = bound.shaders()[0];
        let Some(plan) = &mut self.plan else { return false };
        let mut words = [0; DispatchRow::WORDS];
        words[..DispatchRow::USERS].copy_from_slice(&launch.root[..DispatchRow::USERS]);
        [words[DispatchRow::COLUMNS], words[DispatchRow::LINES]] = [x, y];
        if let Some(at) = plan.crowds.iter().rposition(|crowd| crowd.shader == shader) {
            let crowd = &plan.crowds[at];
            if crowd.rows.len() < MOST && !plan.barred(crowd.step, uses) {
                let step = crowd.step;
                plan.absorb(step, uses);
                let crowd = &mut plan.crowds[at];
                crowd.rows.push(Row(words));
                if crowd.joined.is_none() {
                    crowd.joined = pso.joined_bound().cloned();
                }
                return true;
            }
            let crowd = plan.crowds.swap_remove(at);
            self.seat_crowd(crowd);
        }
        let Some(plan) = &mut self.plan else { return false };
        let step = plan.next_step();
        plan.crowds.push(Crowd { step, shader, joined: None, rows: vec![Row(words)] });
        false
    }

    pub(super) fn seat_crowds(&mut self) {
        let crowds = self.plan.as_mut().map(|plan| std::mem::take(&mut plan.crowds)).unwrap_or_default();
        crowds.into_iter().for_each(|crowd| self.seat_crowd(crowd));
    }

    fn seat_crowd(&mut self, crowd: Crowd) {
        let Crowd { step, shader, joined, mut rows } = crowd;
        if rows.len() < 2 {
            return;
        }
        let mut tables = SmallVec::new();
        if joined.is_some() {
            rows.sort_unstable_by_key(|row| Reverse(row.size()));
            for grid in grids(&rows) {
                let memory = self.transient(cells_bytes(grid));
                match unsafe { write_cells(grid, memory) } {
                    Some((_, groups)) => tables.push((memory, groups)),
                    None => {
                        tables.clear();
                        break;
                    }
                }
            }
        }
        if !tables.is_empty() {
            sends::count(Note::Crowded, rows.len() as u64);
        }
        let Some(plan) = &mut self.plan else { return };
        plan.recast(step, |body| match body {
            Body::Launch(mut lead) => {
                lead.shader = shader;
                lead.bytes = lead.bytes.min(4 * DISPATCH_TABLE);
                Body::Crowded(Box::new(Crowded { lead: *lead, joined, rows, grids: tables }))
            }
            body => body,
        });
    }

    pub(super) fn queue_joined(&mut self, pso: &pipeline::PipelineState, groups: [u32; 3], threads: Option<[u32; 3]>) -> bool {
        if threads.is_some() || groups[2] != 1 || !JOIN.on() || !self.can_group_compute(pso) {
            return false;
        }
        let Some(args) = pso.dispatch else { return false };
        if usize::from(args.user.sgprs) > DispatchRow::USERS || !self.resolve_compute(pso, false) {
            return false;
        }
        let Some(held) = self.compute_resolved.held(self.compute.resolved) else { return false };
        if held.bound.compute_special || held.bound.variant().is_some() {
            return false;
        }
        let (shader, id, program) = (held.bound.shaders()[0], held.bound.id(), held.bound.programs()[0]);
        if bound::sampling(self.dispatches_recorded, pso.serial) {
            self.bound_work(bound::Stage::Compute, pso, false);
        }
        self.end_rendering();
        let mut words = [0; DispatchRow::WORDS];
        self.fill_stage_file(&mut words[..DispatchRow::USERS], args.user, false);
        [words[DispatchRow::COLUMNS], words[DispatchRow::LINES]] = [groups[0], groups[1]];
        self.dirty_stages.mark(barriers::DirtyStages::COMPUTE);
        let Joined { sets, spare } = &mut self.joined;
        let at = sets.iter().rposition(|set| set.shader == shader).unwrap_or_else(|| {
            sets.push(Set { shader, id, program, joined: None, rows: spare.pop().unwrap_or_default() });
            sets.len() - 1
        });
        let set = &mut sets[at];
        set.rows.push(Row(words));
        if set.rows.len() == if by_cell() { 2 } else { LEAST } {
            set.joined = pso.joined_bound().cloned();
        }
        if set.rows.len() == MOST {
            self.flush_joined();
        }
        true
    }

    #[inline]
    pub(super) fn flush_joined(&mut self) {
        if !self.joined.is_empty() {
            self.send_sets();
        }
    }

    fn send_sets(&mut self) {
        let vk = backend::get().unwrap();
        let mut sets = std::mem::take(&mut self.joined.sets);
        for mut set in sets.drain(..) {
            pass_time::grouped(self.cmd, [set.program, 0, 0, 0], pass_time::Group::Grid, set.rows.len());
            match set.joined.take() {
                Some(joined) if by_cell() => self.send_cells(vk, &joined, &mut set),
                Some(joined) if self.send_table(vk, &joined, set.program, &mut set.rows) => {}
                _ => self.send_each(vk, &set, &set.rows),
            }
            set.rows.clear();
            self.joined.spare.push(set.rows);
        }
        self.joined.sets = sets;
        self.compute_resolved.active = UNRESOLVED;
        self.compute_variant = None;
        self.cmd_pushed_pso = 0;
        self.dirty_stages.mark(barriers::DirtyStages::COMPUTE);
    }

    fn bind_set(&mut self, vk: &backend::VkBackend, shader: VkShaderEXT, id: BoundId, program: u32) {
        let bound = self.compute.bound == Some(id);
        if self.pen.marks() && (!bound || self.pen.unsaid(false)) {
            self.step(false, [program, 0, 0, 0]);
        }
        if bound {
            return;
        }
        vk.cmd_bind_shaders(self.cmd, &[VK_SHADER_STAGE_COMPUTE_BIT], &[shader]);
        if self.compute.bound.is_none() {
            vk.descriptors.bind(self.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pipeline_layout);
        }
        self.compute.bound = Some(id);
    }

    fn send_each(&mut self, vk: &backend::VkBackend, set: &Set, rows: &[Row]) {
        self.bind_set(vk, set.shader, set.id, set.program);
        for row in rows {
            let mut words = [0; 32];
            words[..DispatchRow::USERS].copy_from_slice(&row.0[..DispatchRow::USERS]);
            self.push_changed(vk, &words, 128);
            let [x, y] = row.groups();
            unsafe { (vk.fns.cmd_dispatch)(self.cmd, x, y, 1) };
        }
    }

    fn send_table(&mut self, vk: &backend::VkBackend, joined: &pipeline::Binding, program: u32, rows: &mut [Row]) -> bool {
        const AT: usize = DISPATCH_TABLE as usize;
        let table = self.transient(size_of_val(rows));
        if table == 0 {
            return false;
        }
        if rows.iter().any(|row| row.groups() != rows[0].groups()) {
            rows.sort_unstable_by_key(|row| {
                let [x, y] = row.groups();
                Reverse((y, x))
            });
        }
        unsafe { std::ptr::copy_nonoverlapping(rows.as_ptr(), table as *mut Row, rows.len()) };
        self.bind_set(vk, joined.bound.shaders()[0], joined.bound.id(), program);
        let mut first = to_gpu_va(table);
        for ([x, y], run) in runs(rows) {
            let words = halves(first);
            push_words(vk, self.cmd, 4 * DISPATCH_TABLE, &words);
            self.cmd_pushed[AT..AT + 2].copy_from_slice(&words);
            unsafe { (vk.fns.cmd_dispatch)(self.cmd, x, y, run.len() as u32) };
            first += size_of_val(run) as u64;
        }
        true
    }

    fn send_cells(&mut self, vk: &backend::VkBackend, joined: &pipeline::Binding, set: &mut Set) {
        set.rows.sort_unstable_by_key(|row| Reverse(row.size()));
        let large = set.rows.partition_point(|row| row.size() > FILLS_THE_CARD);
        let (large, rest) = set.rows.split_at(large);
        if !large.is_empty() {
            self.send_each(vk, set, large);
        }
        for rows in grids(rest) {
            if !self.send_grid(vk, joined, set.program, rows) {
                self.send_each(vk, set, rows);
            }
        }
    }

    fn send_grid(&mut self, vk: &backend::VkBackend, joined: &pipeline::Binding, program: u32, rows: &[Row]) -> bool {
        const AT: usize = DISPATCH_TABLE as usize;
        if rows.len() < 2 {
            return false;
        }
        let memory = self.transient(cells_bytes(rows));
        let Some((at, groups)) = (unsafe { write_cells(rows, memory) }) else { return false };
        self.bind_set(vk, joined.bound.shaders()[0], joined.bound.id(), program);
        let words = halves(at);
        push_words(vk, self.cmd, 4 * DISPATCH_TABLE, &words);
        self.cmd_pushed[AT..AT + 2].copy_from_slice(&words);
        unsafe { (vk.fns.cmd_dispatch)(self.cmd, 1, 1, groups) };
        true
    }
}
