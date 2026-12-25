use std::cmp::Reverse;
use std::sync::Arc;

use pengvin_core::cuts::Cut;
use pengvin_shader::spirv::{DISPATCH_TABLE, DispatchRow};

use super::{BoundId, CommandList, UNRESOLVED, backend, barriers, bound, halves, pipeline, push_words};
use crate::um::to_gpu_va;
use crate::vk::ffi::{VK_PIPELINE_BIND_POINT_COMPUTE, VK_SHADER_STAGE_COMPUTE_BIT, VkShaderEXT};

const LEAST: usize = 4;
const MOST: usize = 4096;
const IDLE: u32 = 256;

static JOIN: Cut = Cut::new(100);

pub(in crate::d3d12x) fn install() {
    JOIN.register("dispatches-in-table");
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Row([u32; DispatchRow::WORDS]);

impl Row {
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

impl CommandList {
    pub(super) fn queue_joined(&mut self, pso: &pipeline::PipelineState, groups: [u32; 3], threads: Option<[u32; 3]>) -> bool {
        if threads.is_some() || groups[2] != 1 || !JOIN.on() || !self.can_group_compute(pso) {
            return false;
        }
        let Some(args) = pso.dispatch else { return false };
        if usize::from(args.user.sgprs) > DispatchRow::USERS || !self.resolve_compute(pso, false) {
            return false;
        }
        let Some(held) = self.compute_resolved.held(self.compute.resolved) else { return false };
        if held.bound.compute_special || held.bound.dispatch_grid || held.bound.variant().is_some() {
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
        if set.rows.len() == LEAST {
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
            match set.joined.take() {
                Some(joined) if self.send_table(vk, &joined, set.program, &mut set.rows) => self.kept.push(joined),
                _ => self.send_each(vk, &set),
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

    fn send_each(&mut self, vk: &backend::VkBackend, set: &Set) {
        self.bind_set(vk, set.shader, set.id, set.program);
        for row in &set.rows {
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
}
