use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use pengvin_core::cuts::Cut;
use pengvin_shader::spirv::{DISPATCH_TABLE, DispatchCell, DispatchRow};
use smallvec::SmallVec;

use super::joined::Row;
use super::{CommandList, DrawCall, InternalSite, UNRESOLVED, Writer, backend, barriers, commands, halves, kernels, pipeline, push_words, to_gpu_va};
use crate::d3d12x::pass_time;
use crate::vk::ffi::*;

pub(in crate::d3d12x) const MOST: usize = 128;
const CELLS: usize = 8192;
const KINDS: usize = 4;
const WORTH: u64 = 8;
const LONGEST: u64 = 255;
const KNOWN: usize = 512;

static JOIN: Cut = Cut::new(101);
static RUNS: [AtomicU64; KNOWN] = [const { AtomicU64::new(0) }; KNOWN];

pub(in crate::d3d12x) fn install() {
    JOIN.register("indirect-dispatches-in-table");
}

type Send = [u32; 4];

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Launch {
    place: [u64; 3],
    groups: u64,
    send: u64,
}

#[repr(C, align(64))]
struct Block {
    card: u64,
    used: u32,
    cells: u32,
    whole: Launch,
    unused: u64,
    launches: [Launch; MOST],
    words: [Row; MOST],
    sends: [Send; MOST],
}

#[repr(C, align(64))]
struct Card {
    cells: [[u32; DispatchCell::WORDS]; CELLS],
    words: [Row; MOST],
    size: [u32; 4],
}

const _: () = assert!(size_of::<Block>() == 15424 && std::mem::offset_of!(Block, words) == 5184);
const _: () = assert!(std::mem::offset_of!(Card, words) == 8 * CELLS);

pub(in crate::d3d12x) struct Swarm {
    block: u64,
    used: u32,
}

pub(in crate::d3d12x) struct Alone {
    groups: u64,
    place: *mut u64,
    send: *mut Send,
}

impl Alone {
    pub(in crate::d3d12x) unsafe fn record(&self, cmd: VkCommandBuffer, launch: PFN_vkCmdDispatchFilledPENGVIN) {
        unsafe { launch(cmd, self.groups, self.place.cast(), self.send) };
    }
}

impl Swarm {
    pub(in crate::d3d12x) const BLOCK: usize = size_of::<Block>();
    pub(in crate::d3d12x) const CARD: usize = size_of::<Card>();

    pub(in crate::d3d12x) unsafe fn at(block: u64, card: u64) -> Option<Self> {
        let at = to_gpu_va(card);
        if block == 0 || card == 0 || at >> 32 != (at + Self::CARD as u64) >> 32 {
            return None;
        }
        let head = unsafe { &mut *(block as *mut Block) };
        head.card = at;
        head.used = 0;
        head.cells = CELLS as u32;
        head.whole = Launch::default();
        Some(Self { block, used: 0 })
    }

    pub(in crate::d3d12x) fn full(&self) -> bool {
        self.used as usize == MOST
    }

    pub(in crate::d3d12x) fn used(&self) -> u32 {
        self.used
    }

    pub(in crate::d3d12x) unsafe fn add(&mut self, users: &[u32], groups: u64) -> Alone {
        let block = unsafe { &mut *(self.block as *mut Block) };
        let k = self.used as usize;
        let mut words = [0; DispatchRow::WORDS];
        words[..users.len()].copy_from_slice(users);
        block.words[k] = Row(words);
        block.sends[k] = [0; 4];
        let send = std::ptr::from_mut(&mut block.sends[k]);
        block.launches[k] = Launch { place: [0; 3], groups, send: to_gpu_va(send as u64) };
        self.used += 1;
        block.used = self.used;
        Alone { groups, place: block.launches[k].place.as_mut_ptr(), send }
    }

    pub(in crate::d3d12x) fn table(&self) -> u64 {
        unsafe { (*(self.block as *const Block)).card }
    }

    pub(in crate::d3d12x) fn whole(&self) -> Alone {
        let block = self.block as *mut Block;
        let groups = self.table() + std::mem::offset_of!(Card, size) as u64;
        unsafe {
            (*block).whole.groups = groups;
            Alone { groups, place: (&raw mut (*block).whole.place).cast(), send: std::ptr::null_mut() }
        }
    }

    pub(in crate::d3d12x) fn sends(&self) -> (u64, u32) {
        (to_gpu_va(self.block + std::mem::offset_of!(Block, sends) as u64), self.used)
    }
}

struct Kind {
    serial: usize,
    program: u32,
    joined: Arc<pipeline::Binding>,
    swarm: Swarm,
}

#[derive(Default)]
pub(super) struct Swarms {
    kinds: SmallVec<[Kind; KINDS]>,
    blocks: u64,
    cards: u64,
    next: Option<usize>,
    runs: SmallVec<[(usize, u64); KINDS]>,
}

impl Swarms {
    pub(super) fn open(&self) -> bool {
        self.blocks != 0
    }

    fn ran(&mut self, serial: usize) {
        match self.runs.iter_mut().find(|run| run.0 == serial) {
            Some(run) => run.1 += 1,
            None => self.runs.push((serial, 1)),
        }
    }

    fn learn(&mut self) {
        for (serial, count) in self.runs.drain(..) {
            RUNS[serial % KNOWN].store((serial as u64) << 8 | count.min(LONGEST), Relaxed);
        }
    }
}

fn comes_in_swarms(serial: usize) -> bool {
    let known = RUNS[serial % KNOWN].load(Relaxed);
    known >> 8 == (serial as u64) << 8 >> 8 && known & LONGEST >= WORTH
}

impl CommandList {
    pub(super) fn swarm(&mut self, pso: &pipeline::PipelineState, call: DrawCall) -> bool {
        if !matches!(call, DrawCall::DispatchIndirect { count: 1, .. }) || !backend::shader_target().joins_dispatches() {
            return false;
        }
        self.swarms.ran(pso.serial);
        self.swarms.next = None;
        if self.launches.open() || pso.resolves_hits() {
            return false;
        }
        if !JOIN.on() || !self.swarms.open() && !comes_in_swarms(pso.serial) || !self.can_group_compute(pso) {
            return false;
        }
        if pso.dispatch.is_none_or(|args| usize::from(args.user.sgprs) > DispatchRow::USERS) || !self.resolve_compute(pso, false) {
            return false;
        }
        let Some(held) = self.compute_resolved.held(self.compute.resolved) else { return false };
        if held.bound.compute_special || held.bound.variant().is_some() {
            return false;
        }
        let program = held.bound.programs()[0];
        let Some(joined) = pso.joined_bound().cloned() else { return false };
        let at = match self.swarms.kinds.iter().position(|kind| kind.serial == pso.serial && !kind.swarm.full()) {
            Some(at) => at,
            None => {
                if self.swarms.kinds.len() == KINDS {
                    self.send_swarms();
                }
                if !self.swarms.open() && !self.open_swarms() {
                    return false;
                }
                let at = self.swarms.kinds.len();
                let (block, card) = (self.swarms.blocks + (at * Swarm::BLOCK) as u64, self.swarms.cards + (at * Swarm::CARD) as u64);
                let Some(swarm) = (unsafe { Swarm::at(block, card) }) else { return false };
                self.swarms.kinds.push(Kind { serial: pso.serial, program, joined, swarm });
                at
            }
        };
        self.swarms.next = Some(at);
        true
    }

    fn open_swarms(&mut self) -> bool {
        let Some(vk) = backend::get() else { return false };
        if vk.fns.cmd_dispatch_filled.is_none() || vk.fns.cmd_send_filled.is_none() || kernels::bound(kernels::Kernel::Swarm).is_none() {
            return false;
        }
        let blocks = self.alloc_list_upload(Writer::Cpu, KINDS * Swarm::BLOCK, 64);
        let cards = self.alloc_list_upload(Writer::Gpu, KINDS * Swarm::CARD, 256);
        if blocks == 0 || cards == 0 {
            return false;
        }
        for k in 0..KINDS {
            unsafe { (*(blocks as *mut Block).add(k)).used = 0 };
        }
        self.end_rendering();
        let compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        barriers::emit(self.cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, compute, VK_ACCESS_2_SHADER_READ_BIT);
        self.pen.own(self.cmd, *b"KRNL", kernels::Kernel::Swarm as u32);
        let words = to_gpu_va(blocks).to_le_bytes();
        let ran = commands::run_kernel(vk, self.cmd, kernels::Kernel::Swarm, &words, InternalSite::BatchRecords, KINDS as u32);
        self.pen.rest(self.cmd);
        barriers::emit(
            self.cmd,
            compute,
            VK_ACCESS_2_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | compute,
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT,
        );
        self.compute_clobbered();
        if ran {
            (self.swarms.blocks, self.swarms.cards) = (blocks, cards);
        }
        ran
    }

    pub(super) fn swarm_filled(&mut self, vk: &backend::VkBackend, call: DrawCall) -> bool {
        let Some(at) = self.swarms.next.take() else { return false };
        let (DrawCall::DispatchIndirect { va, count: 1, .. }, Some(launch)) = (call, vk.fns.cmd_dispatch_filled) else { return false };
        let swarm = &mut self.swarms.kinds[at].swarm;
        unsafe { swarm.add(&self.cmd_pushed[..DispatchRow::USERS], to_gpu_va(va)).record(self.cmd, launch) };
        true
    }

    pub(super) fn close_swarms(&mut self) {
        self.swarms.learn();
        if self.swarms.open() {
            self.send_swarms();
        }
    }

    fn send_swarms(&mut self) {
        const AT: usize = DISPATCH_TABLE as usize;
        let kinds = std::mem::take(&mut self.swarms.kinds);
        (self.swarms.blocks, self.swarms.cards, self.swarms.next) = (0, 0, None);
        let Some(vk) = backend::get() else { return };
        let (Some(launch), Some(send)) = (vk.fns.cmd_dispatch_filled, vk.fns.cmd_send_filled) else { return };
        for Kind { program, joined, swarm, .. } in kinds.iter().filter(|kind| kind.swarm.used() != 0) {
            pass_time::grouped(self.cmd, [*program, 0, 0, 0], pass_time::Group::Grid, swarm.used() as usize);
            if self.pen.marks() {
                self.step(false, [*program, 0, 0, 0]);
            }
            vk.cmd_bind_shaders(self.cmd, &[VK_SHADER_STAGE_COMPUTE_BIT], &[joined.bound.shaders()[0]]);
            self.compute.bound = Some(joined.bound.id());
            let words = halves(swarm.table());
            push_words(vk, self.cmd, 4 * DISPATCH_TABLE, &words);
            self.cmd_pushed[AT..AT + 2].copy_from_slice(&words);
            let (sends, count) = swarm.sends();
            unsafe {
                swarm.whole().record(self.cmd, launch);
                send(self.cmd, sends, count);
            }
        }
        self.compute_resolved.active = UNRESOLVED;
        self.compute_variant = None;
        self.cmd_pushed_pso = 0;
        self.dirty_stages.mark(barriers::DirtyStages::COMPUTE);
    }
}
