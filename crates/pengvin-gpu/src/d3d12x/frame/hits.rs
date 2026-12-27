use std::collections::BTreeMap;
use std::mem::offset_of;
use std::sync::Arc;

use pengvin_core::gpu::nvidia::{self, Work};
use pengvin_shader::lane::merge::{BIN_BYTES, PUSH_WORDS, ROW_BYTES, ROW_VARIANT, ROWS, WIDEST_GRID};

use super::super::backend::{
    self, TITLE_ADDRESS, VK_SHADER_STAGE_COMPUTE_BIT, VK_STRUCTURE_TYPE_DISPATCH_INDIRECT_2_INFO_KHR, VkBackend,
    VkDeviceAddressRange, VkDispatchIndirect2Info,
};
use super::super::buffer_pool::{Pool, Pooled, Usage};
use super::super::kernels::{self, HIT_MOST_BINS, HIT_MOST_ROWS, HIT_WIDEST, Kernel};
use super::super::list::deferred::DrawCall;
use super::super::list::push_words;
use super::super::pipeline::hits::{self, Family, Hit};
use super::memory::Uses;
use super::pass::{Body, Kind, Pass};
use crate::um::to_gpu_va;
use crate::vk::ffi::pass::Units;
use crate::vk::ffi::{VK_PIPELINE_BIND_POINT_COMPUTE, VkCommandBuffer};

pub(in crate::d3d12x) const FEWEST: usize = 4;
const APART: usize = 32;
const PARTS: u64 = 4;
const WAVE: u32 = 32;
const BLOCKS: u32 = HIT_MOST_BINS / 256;
const GROUPS: u64 = 16;
const STARTS: u64 = GROUPS + 4 * (HIT_MOST_ROWS as u64 + 4);
const SUMS: u64 = HIT_MOST_BINS as u64 / 64;
const FRONT: Units = Units(Units::FRONT.0 | Units::COMPUTE.0);

static TABLES: Pool = Pool::new(Usage::Rows);
static PLACES: Pool = Pool::new(Usage::Bins);

pub(in crate::d3d12x) struct Stretch {
    pub members: Vec<u32>,
    pub chain: Vec<Pass>,
}

#[repr(C)]
struct Row {
    user: [u32; 32],
    variant: u32,
    together: u32,
    arguments: u64,
    constants: u32,
    materials: u32,
    lists: u32,
    counts: u32,
    table: u32,
    program: u32,
    rest: [u32; 22],
}

const _: () = assert!(size_of::<Row>() == ROW_BYTES as usize && offset_of!(Row, variant) == 4 * ROW_VARIANT as usize);
const _: () = assert!(STARTS % 16 == 0 && SUMS % 16 == 0 && HIT_WIDEST == WIDEST_GRID);

#[repr(C)]
struct Span {
    groups: [u32; 4],
    entries: [u32; 4],
    rows: [u32; 4],
    rest: [u32; 4],
}

#[repr(C)]
struct Told {
    rows: u64,
    starts: u64,
    bins: u64,
    sums: u64,
    spans: u64,
    title: u64,
    row_count: u32,
    span_count: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::d3d12x) enum What {
    Rows,
    Bins,
    Spans,
    Shade,
}

pub(in crate::d3d12x) struct Room {
    table: Pooled,
    place: Pooled,
    rows: u32,
    families: Vec<Arc<Family>>,
}

pub(in crate::d3d12x) struct Step {
    what: What,
    room: Arc<Room>,
}

pub(in crate::d3d12x) struct Shot<'a> {
    pub root: &'a [u32],
    pub arguments: u64,
    pub hit: Hit,
}

struct Seen<'a> {
    at: usize,
    pass: &'a Pass,
    shot: Shot<'a>,
}

fn title() -> u64 {
    const SOMEWHERE: u64 = 1 << 32;
    to_gpu_va(SOMEWHERE).wrapping_sub(SOMEWHERE)
}

impl Room {
    pub(in crate::d3d12x) fn new(vk: &VkBackend, mut shots: Vec<Shot<'_>>) -> Option<Self> {
        shots.sort_by_key(|Shot { hit, .. }| (Arc::as_ptr(&hit.family) as usize, hit.variant));
        let mut families: Vec<Arc<Family>> = Vec::new();
        let mut spans: Vec<Span> = Vec::new();
        for (k, shot) in shots.iter().enumerate() {
            if families.last().is_none_or(|held| !Arc::ptr_eq(held, &shot.hit.family)) {
                families.push(Arc::clone(&shot.hit.family));
                spans.push(Span { groups: [0, 1, 1, 0], entries: [0; 4], rows: [k as u32, 0, 0, 0], rest: [0; 4] });
            }
            spans.last_mut()?.rows[1] += 1;
        }
        let table = TABLES.take(vk.ctx, (size_of::<Row>() * shots.len() + size_of::<Span>() * spans.len()) as u64)?;
        let place = PLACES.take(vk.ctx, STARTS + SUMS + u64::from(BIN_BYTES * HIT_MOST_BINS))?;
        let rows = table.mapped.cast::<Row>();
        for (k, shot) in shots.iter().enumerate() {
            let Hit { family, variant, lists } = &shot.hit;
            let mut user = [0; 32];
            user.copy_from_slice(&shot.root[..32]);
            let row = Row {
                user,
                variant: *variant,
                together: if family.whole { WAVE } else { 1 },
                arguments: shot.arguments,
                constants: lists.constants,
                materials: lists.materials,
                lists: lists.lists,
                counts: lists.counts,
                table: lists.table,
                program: lists.program,
                rest: [0; 22],
            };
            unsafe { rows.add(k).write(row) };
        }
        let kept = unsafe { rows.add(shots.len()) }.cast::<Span>();
        for (k, span) in spans.into_iter().enumerate() {
            unsafe { kept.add(k).write(span) };
        }
        Some(Self { table, place, rows: shots.len() as u32, families })
    }

    fn spans(&self) -> u64 {
        self.table.device_address + size_of::<Row>() as u64 * u64::from(self.rows)
    }

    fn starts(&self) -> u64 {
        self.place.device_address
    }

    fn bins(&self) -> u64 {
        self.starts() + STARTS + SUMS
    }

    fn told(&self) -> Told {
        Told {
            rows: self.table.device_address,
            starts: self.starts(),
            bins: self.bins(),
            sums: self.starts() + STARTS,
            spans: self.spans(),
            title: title(),
            row_count: self.rows,
            span_count: self.families.len() as u32,
        }
    }

    pub(in crate::d3d12x) fn record(&self, what: What, vk: &VkBackend, cmd: VkCommandBuffer) {
        if vk.descriptors.heap().is_some() {
            vk.descriptors.regain(cmd, &mut None);
        } else {
            vk.descriptors.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk.pipeline_layout);
        }
        let Some(kernel) = what.kernel() else { return self.shade(vk, cmd) };
        let Some(kernel) = kernels::bound(kernel) else { return };
        kernel.bind(vk, cmd);
        push_words(vk, cmd, 0, &[self.told()]);
        let groups = if what == What::Rows { 1 } else { BLOCKS };
        unsafe { (vk.fns.cmd_dispatch)(cmd, groups, 1, 1) };
    }

    fn shade(&self, vk: &VkBackend, cmd: VkCommandBuffer) {
        let base = title();
        let from = |address: u64| {
            let address = address.wrapping_sub(base);
            [address as u32, (address >> 32) as u32]
        };
        for (k, family) in self.families.iter().enumerate() {
            let span = self.spans() + size_of::<Span>() as u64 * k as u64;
            let entries = span + offset_of!(Span, entries) as u64;
            let words = [from(self.table.device_address), from(self.bins()), from(entries), from(family.constants)];
            const _: () = assert!(size_of::<[[u32; 2]; 4]>() == 4 * (PUSH_WORDS - ROWS) as usize);
            vk.cmd_bind_shaders(cmd, &[VK_SHADER_STAGE_COMPUTE_BIT], &[family.shader]);
            push_words(vk, cmd, 4 * ROWS, words.as_flattened());
            indirect(vk, cmd, span);
        }
    }
}

fn indirect(vk: &VkBackend, cmd: VkCommandBuffer, address: u64) {
    let info = VkDispatchIndirect2Info {
        sType: VK_STRUCTURE_TYPE_DISPATCH_INDIRECT_2_INFO_KHR,
        pNext: std::ptr::null(),
        range: VkDeviceAddressRange { address, size: 12 },
        flags: TITLE_ADDRESS,
    };
    unsafe { (vk.fns.cmd_dispatch_indirect2)(cmd, &info) };
}

impl What {
    pub(in crate::d3d12x) const ALL: [Self; 4] = [Self::Rows, Self::Bins, Self::Spans, Self::Shade];

    fn kernel(self) -> Option<Kernel> {
        match self {
            Self::Rows => Some(Kernel::HitRows),
            Self::Bins => Some(Kernel::HitBins),
            Self::Spans => Some(Kernel::HitSpans),
            Self::Shade => None,
        }
    }
}

impl Step {
    pub(in crate::d3d12x) fn record(&self, vk: &VkBackend, cmd: VkCommandBuffer) {
        self.room.record(self.what, vk, cmd);
    }
}

pub(in crate::d3d12x) fn ready() -> bool {
    What::ALL.into_iter().filter_map(What::kernel).all(|kernel| kernels::bound(kernel).is_some())
}

fn seen(at: usize, pass: &Pass) -> Option<Seen<'_>> {
    let Body::Launch(launch) = &pass.body else { return None };
    let DrawCall::DispatchIndirect { va, count: 1, .. } = launch.call else { return None };
    if launch.threads.is_some() || va == 0 {
        return None;
    }
    let hit = launch.bound.hit(&launch.program)?;
    Some(Seen { at, pass, shot: Shot { root: &launch.root, arguments: to_gpu_va(va), hit } })
}

fn stretch(vk: &VkBackend, part: Vec<Seen<'_>>) -> Option<Stretch> {
    let like = part.iter().max_by_key(|seen| seen.at)?.pass;
    let members = part.iter().map(|seen| seen.at as u32).collect();
    let room = Arc::new(Room::new(vk, part.into_iter().map(|seen| seen.shot).collect())?);
    let card = nvidia::plan()?;
    let shading = Work {
        instructions: card.budget_ns(like.family) / PARTS * u64::from(card.sms) * u64::from(card.core_mhz) * 128 / 1000,
        ..Work::default()
    };
    let chain = What::ALL.map(|what| {
        let shade = what == What::Shade;
        let mut uses = Uses::default();
        uses.unnamed(Units::COMPUTE, false);
        uses.unnamed(Units::COMPUTE, true);
        Pass {
            kind: Kind::Compute,
            family: like.family,
            units: if shade { FRONT } else { Units::COMPUTE },
            uses,
            work: if shade { shading } else { Work { bytes: STARTS, ..Work::default() } },
            program: like.program.filter(|_| shade),
            place: like.place,
            body: Body::Hits(Box::new(Step { what, room: Arc::clone(&room) })),
        }
    });
    Some(Stretch { members, chain: chain.into() })
}

pub(in crate::d3d12x) fn stretches<'a, 'b>(
    count: usize,
    pass: impl Fn(usize) -> &'a Pass,
    near: impl Fn(usize) -> &'b [u32],
) -> Vec<Stretch> {
    let Some(vk) = backend::get().filter(|_| backend::ray_hits() && !crate::vk::warps::asked()) else { return Vec::new() };
    hits::tick();
    let mut level = vec![0u32; count];
    let mut found: BTreeMap<u32, Vec<Vec<Seen<'a>>>> = BTreeMap::new();
    for at in 0..count {
        let deep = near(at).iter().map(|&near| level[near as usize]).max().unwrap_or(0);
        level[at] = deep;
        let Some(seen) = seen(at, pass(at)) else { continue };
        level[at] = deep + 1;
        let parts = found.entry(deep).or_default();
        match parts.last_mut().filter(|part| part.len() < HIT_MOST_ROWS as usize && at - part[part.len() - 1].at <= APART) {
            Some(part) => part.push(seen),
            None => parts.push(vec![seen]),
        }
    }
    let parts: Vec<_> = found.into_values().flatten().filter(|part| part.len() >= FEWEST).collect();
    if parts.is_empty() || !ready() {
        return Vec::new();
    }
    let made: Vec<_> = parts.into_iter().filter_map(|part| stretch(vk, part)).collect();
    pengvin_probe::count!("d3d12x: ray hits shaded by families", made.iter().map(|stretch| stretch.members.len() as u64).sum::<u64>());
    made
}
