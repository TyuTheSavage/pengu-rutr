use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use smallvec::SmallVec;

use super::{CommandList, DrawCall, InternalSite, Writer, backend, barriers, commands, kernels, pipeline, to_gpu_va};
use crate::d3d12x::frame::memory::Uses;
use crate::d3d12x::frame::pass::Body;
use crate::d3d12x::frame::in_waves;
use crate::d3d12x::sends::{self, Note};
use crate::vk::ffi::pass::Units;
use crate::vk::ffi::*;
use crate::vk::tape;

pengvin_core::switch!(PLANNED_SIZES = "dev.gpu.planned_sizes", Nvk, Launch, "Fills the sizes of a planned list's indirect dispatches together.");

const MOST: u32 = 256;
const LEAST: u32 = 4;
const MOST_ASKS: usize = 64;
const KERNEL_LANES: u32 = 64;
const TABLE: usize = MOST as usize * size_of::<Launch>();

#[repr(C)]
struct Launch {
    place: [u64; 3],
    groups: u64,
    send: u64,
}

type Send = [u32; 4];

const SENDS: u64 = TABLE as u64;
const BYTES: usize = TABLE + MOST as usize * size_of::<Send>();

#[derive(Default)]
pub(super) struct Launches {
    at: u64,
    used: u32,
    said: Vec<(u64, [u32; 4])>,
}

impl Launches {
    pub(super) fn open(&self) -> bool {
        self.at != 0
    }

    pub(super) fn say(&mut self, calls: u64, programs: [u32; 4]) {
        self.said.push((calls, programs));
    }
}

struct Table {
    at: u64,
    filled: AtomicBool,
}

pub(in crate::d3d12x) struct Sized {
    table: Arc<Table>,
    row: u32,
}

#[derive(Default)]
pub(in crate::d3d12x) struct Unsent {
    table: u64,
    rows: std::ops::Range<u32>,
}

impl Unsent {
    pub(in crate::d3d12x) fn send(&mut self, vk: &backend::VkBackend, cmd: VkCommandBuffer) {
        let Self { table, rows } = std::mem::take(self);
        if let Some(send) = vk.fns.cmd_send_filled.filter(|_| !rows.is_empty()) {
            unsafe { send(cmd, to_gpu_va(sent_by(table, rows.start)), rows.len() as u32) };
        }
    }
}

pub(in crate::d3d12x) fn sent_by(table: u64, row: u32) -> u64 {
    table + SENDS + u64::from(row) * size_of::<Send>() as u64
}

impl Sized {
    pub(in crate::d3d12x) fn filled(&self) -> bool {
        self.table.filled.load(Relaxed)
    }

    pub(in crate::d3d12x) fn row(&self) -> (u64, u32) {
        (self.table.at, self.row)
    }

    pub(in crate::d3d12x) fn filled_with(&self) -> ([u64; 3], [u32; 4]) {
        let row = unsafe { (self.table.at as *const Launch).add(self.row as usize).read() };
        (row.place, unsafe { (sent_by(self.table.at, self.row) as *const Send).read() })
    }

    pub(in crate::d3d12x) fn forget(&self) {
        unsafe { (&raw mut (*(self.table.at as *mut Launch).add(self.row as usize)).place).write([0; 3]) };
    }

    pub(in crate::d3d12x) fn fill(&self, call: DrawCall, place: [u64; 3], send: [u32; 4]) {
        let DrawCall::DispatchIndirect { va, .. } = call else { return };
        let at = sent_by(self.table.at, self.row);
        let row = Launch { place, groups: to_gpu_va(va), send: to_gpu_va(at) };
        unsafe {
            (self.table.at as *mut Launch).add(self.row as usize).write(row);
            (at as *mut Send).write(send);
        }
    }

    pub(in crate::d3d12x) fn record(&self, vk: &backend::VkBackend, cmd: VkCommandBuffer, call: DrawCall, unsent: &mut Unsent) -> bool {
        let DrawCall::DispatchIndirect { va, .. } = call else { return false };
        let Some(launch) = vk.fns.cmd_dispatch_filled.filter(|_| self.filled()) else { return false };
        let table = self.table.at;
        if unsent.table != table || unsent.rows.end != self.row {
            unsent.send(vk, cmd);
            *unsent = Unsent { table, rows: self.row..self.row };
        }
        unsent.rows.end += 1;
        let groups = to_gpu_va(va);
        let row = unsafe { &mut *(table as *mut Launch).add(self.row as usize) };
        let send = sent_by(table, self.row);
        row.groups = groups;
        row.send = to_gpu_va(send);
        let send = send as *mut Send;
        unsafe {
            send.write([0; 4]);
            launch(cmd, groups, &mut row.place, send);
        }
        true
    }
}

pub(super) struct Sizes {
    table: Arc<Table>,
    used: u32,
    uses: Uses,
    fetched: Vec<u64>,
    pub step: usize,
    pub seen: usize,
    pub asked: SmallVec<[Option<(u64, u64)>; 8]>,
}

impl Sizes {
    fn takes(&self, (start, end): (u64, u64)) -> bool {
        self.used < MOST
            && self.asked.len() <= MOST_ASKS
            && !self.asked.iter().any(|memory| memory.is_none_or(|(from, to)| from < end && start < to))
    }
}

impl CommandList {
    pub(super) fn size_later(&mut self, uses: &mut Uses, call: DrawCall) -> Option<Sized> {
        let DrawCall::DispatchIndirect { va, count: 1, .. } = call else { return None };
        if !PLANNED_SIZES.on() || in_waves() {
            return None;
        }
        let fns = &backend::get()?.fns;
        fns.cmd_dispatch_filled.and(fns.cmd_send_filled)?;
        kernels::bound(kernels::Kernel::Launches)?;
        let args = (va, va + 12);
        let plan = self.plan.as_mut()?;
        plan.catch_up();
        if !plan.sizes.as_ref().is_some_and(|sizes| sizes.takes(args)) {
            self.fill_sizes();
            let at = self.alloc_list_upload(Writer::Cpu, BYTES, 64);
            if at == 0 {
                return None;
            }
            let plan = self.plan.as_mut()?;
            let step = plan.reserve();
            let table = Arc::new(Table { at, filled: AtomicBool::new(false) });
            plan.sizes = Some(Sizes { table, used: 0, uses: Uses::default(), fetched: Vec::new(), step, seen: step + 2, asked: SmallVec::new() });
        }
        let sizes = self.plan.as_mut()?.sizes.as_mut()?;
        let row = sizes.used;
        if row.is_multiple_of(KERNEL_LANES) {
            let lanes = KERNEL_LANES as usize;
            unsafe { std::ptr::write_bytes((sizes.table.at as *mut Launch).add(row as usize), 0, lanes) };
        }
        sizes.used += 1;
        sizes.uses.add(va, 12, Units::COMPUTE, false);
        if uses.drop_read(va, 12, Units::FRONT) {
            sizes.fetched.push(va);
        }
        uses.add(sizes.table.at, TABLE as u64, Units::FRONT, false);
        Some(Sized { table: Arc::clone(&sizes.table), row })
    }

    pub(super) fn fill_sizes(&mut self) {
        let Some(sizes) = self.plan.as_mut().and_then(|plan| plan.sizes.take()) else { return };
        let Some(vk) = backend::get().filter(|_| sizes.used >= LEAST) else { return self.fetch_sizes(&sizes) };
        let Sizes { ref table, used, ref uses, step, .. } = sizes;
        let mut uses = uses.clone();
        let groups = used.div_ceil(KERNEL_LANES);
        self.own(*b"KRNL", kernels::Kernel::Launches as u32);
        let words = to_gpu_va(table.at).to_le_bytes();
        let ran = commands::run_kernel(vk, self.cmd, kernels::Kernel::Launches, &words, InternalSite::BatchRecords, groups);
        if let Some(cut) = tape::cut(self.cmd)
            && let Some(plan) = self.plan.as_mut().filter(|_| ran)
        {
            uses.add(table.at, TABLE as u64, Units::COMPUTE, true);
            plan.fill(step, uses, cut);
            table.filled.store(true, Relaxed);
            sends::count(Note::Sized, u64::from(used));
        } else {
            self.fetch_sizes(&sizes);
        }
        self.forget_state();
    }

    fn fetch_sizes(&mut self, sizes: &Sizes) {
        let Some(plan) = &mut self.plan else { return };
        for pass in plan.passes_since(sizes.step) {
            match &pass.body {
                Body::Launch(launch) => {
                    let own = launch.sized.as_ref().is_some_and(|sized| Arc::ptr_eq(&sized.table, &sizes.table));
                    if let (true, DrawCall::DispatchIndirect { va, .. }) = (own, launch.call) {
                        pass.uses.add(va, 12, Units::FRONT, false);
                    }
                }
                Body::Crowded(_) => sizes.fetched.iter().for_each(|&va| pass.uses.add(va, 12, Units::FRONT, false)),
                _ => {}
            }
        }
    }

    fn launches_fit(&self, pso: &pipeline::PipelineState, call: DrawCall) -> bool {
        matches!(call, DrawCall::DispatchIndirect { count: 1, .. })
            && (self.launches.open() || pso.resolves_hits())
            && self.can_group_compute(pso)
    }

    pub(super) fn open_launches(&mut self, pso: &pipeline::PipelineState, call: DrawCall) {
        if !self.launches_fit(pso, call) || self.launches.used == MOST {
            self.close_launches();
        }
        if self.launches.open() || !self.launches_fit(pso, call) {
            return;
        }
        let Some(vk) = backend::get() else { return };
        if vk.fns.cmd_dispatch_filled.is_none()
            || vk.fns.cmd_send_filled.is_none()
            || kernels::bound(kernels::Kernel::Launches).is_none()
        {
            return;
        }
        let at = self.alloc_list_upload(Writer::Cpu, BYTES, 64);
        if at == 0 {
            return;
        }
        unsafe { std::ptr::write_bytes(at as *mut u8, 0, BYTES) };
        self.end_rendering();
        let compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        barriers::emit(self.cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, compute, VK_ACCESS_2_SHADER_READ_BIT);
        self.pen.own(self.cmd, *b"KRNL", kernels::Kernel::Launches as u32);
        let table = to_gpu_va(at).to_le_bytes();
        let ran = commands::run_kernel(vk, self.cmd, kernels::Kernel::Launches, &table, InternalSite::BatchRecords, MOST / KERNEL_LANES);
        self.pen.rest(self.cmd);
        barriers::emit(self.cmd, compute, VK_ACCESS_2_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
        self.compute_clobbered();
        if ran {
            self.launches.at = at;
        }
    }

    pub(super) fn launch_filled(&mut self, vk: &backend::VkBackend, call: DrawCall) -> bool {
        let DrawCall::DispatchIndirect { va, count: 1, .. } = call else { return false };
        let run = &mut self.launches;
        let Some(launch) = vk.fns.cmd_dispatch_filled.filter(|_| run.open() && run.used < MOST) else { return false };
        let groups = to_gpu_va(va);
        let row = unsafe { &mut *(run.at as *mut Launch).add(run.used as usize) };
        let send = run.at + SENDS + u64::from(run.used) * size_of::<Send>() as u64;
        run.used += 1;
        row.groups = groups;
        row.send = to_gpu_va(send);
        unsafe { launch(self.cmd, groups, &mut row.place, send as *mut Send) };
        true
    }

    pub(super) fn close_launches(&mut self) {
        if !self.launches.open() {
            return;
        }
        let Launches { at, used, said } = std::mem::take(&mut self.launches);
        let Some(send) = backend::get().and_then(|vk| vk.fns.cmd_send_filled).filter(|_| used != 0) else { return };
        if let Some((&(calls, first), rest)) = said.split_first() {
            if self.pen.step(self.cmd, false, calls, first) {
                self.say_programs_again();
            }
            rest.iter().for_each(|&(calls, programs)| self.pen.also(false, calls, programs));
        }
        unsafe { send(self.cmd, to_gpu_va(at) + SENDS, used) };
    }
}
