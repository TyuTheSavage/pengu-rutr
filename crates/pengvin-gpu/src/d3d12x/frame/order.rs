use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use pengvin_core::gpu::nvidia::Work;
use pengvin_shader::spirv::{ORDER, ORDER_WINDOW, ORDER_WORDS};

use super::super::backend::{self, VkBackend};
use super::super::buffer_pool::{Pool, Pooled, Usage};
use super::super::list::deferred::DrawCall;
use super::super::pipeline::Binding;
use super::super::pipeline::order::Worth;
use super::fuse::{Launch, Seat};
use super::hits::Stretch;
use super::memory::{STRUCTURES, Uses};
use super::pass::{Body, Kind, Pass};
use crate::vk::ffi::VkCommandBuffer;
use crate::vk::ffi::pass::Units;

const AT: usize = ORDER as usize;
const WAVE: u32 = 32;
const JOINED: u32 = ORDER_WINDOW / WAVE;
const FEWEST: u32 = 4;
const MOST: u32 = (1 << 21) / ORDER_WINDOW;
const KEY: u64 = 128;
const HELD: u64 = 96 << 20;

static PLACES: Pool = Pool::new(Usage::Order);
static TOLD: Pool = Pool::new(Usage::Told);
static TAKEN: AtomicU64 = AtomicU64::new(0);

struct Room {
    places: Pooled,
    told: Pooled,
    windows: u32,
    worth: Arc<Worth>,
}

impl Room {
    fn new(vk: &VkBackend, windows: u32, worth: &Arc<Worth>) -> Option<Self> {
        let bytes = 2 * u64::from(windows * ORDER_WINDOW);
        if TAKEN.load(Relaxed) + bytes > HELD {
            return None;
        }
        let places = PLACES.take(vk.ctx, bytes)?;
        let told = TOLD.take(vk.ctx, 4 * u64::from(windows))?;
        unsafe { std::ptr::write_bytes(told.mapped, 0, 4 * windows as usize) };
        TAKEN.fetch_add(places.size, Relaxed);
        Some(Self { places, told, windows, worth: Arc::clone(worth) })
    }

    fn words(&self) -> [u32; ORDER_WORDS] {
        let (places, told) = (self.places.device_address, self.told.device_address);
        [places as u32, (places >> 32) as u32, self.windows * ORDER_WINDOW, told as u32, (told >> 32) as u32]
    }
}

impl Drop for Room {
    fn drop(&mut self) {
        TAKEN.fetch_sub(self.places.size, Relaxed);
        let told = self.told.mapped.cast::<u32>();
        let (mut spared, mut last) = (0, 0);
        for at in 0..self.windows {
            let word = unsafe { told.add(at as usize).read_volatile() };
            if word != 0 {
                spared += (word & 0xffff).saturating_sub(word >> 16);
                last = at + 1;
            }
        }
        let next = if last == self.windows { 2 * last } else { last + last / 4 };
        self.worth.learn(spared, (last * JOINED).max(1), next);
    }
}

pub(in crate::d3d12x) struct Step {
    launch: Launch,
    _room: Arc<Room>,
}

impl Step {
    pub(in crate::d3d12x) fn record(&self, vk: &VkBackend, cmd: VkCommandBuffer) {
        self.launch.record(vk, cmd, &mut Seat::default());
    }
}

fn windows(call: DrawCall) -> Option<u32> {
    match call {
        DrawCall::Dispatch([x, y, z]) => {
            let windows = u64::from(x.div_ceil(JOINED)) * u64::from(y) * u64::from(z);
            (windows >= FEWEST.into()).then_some(windows.min(MOST.into()) as u32)
        }
        DrawCall::DispatchIndirect { count: 1, .. } => Some(MOST),
        _ => None,
    }
}

fn step(from: &Pass, of: &Launch, bound: &Arc<Binding>, room: &Arc<Room>, uses: Uses, work: Work) -> Pass {
    let mut root = of.root;
    root[AT..AT + ORDER_WORDS].copy_from_slice(&room.words());
    let launch = Launch {
        program: Arc::clone(&of.program),
        pso: of.pso,
        bound: Arc::clone(bound),
        shader: bound.bound.shaders()[0],
        root,
        bytes: 4 * (AT + ORDER_WORDS) as u32,
        threads: None,
        call: of.call,
        sized: None,
        tag: of.tag,
    };
    Pass {
        kind: Kind::Compute,
        family: from.family,
        units: from.units,
        uses,
        work,
        program: from.program,
        place: from.place,
        body: Body::Ordered(Box::new(Step { launch, _room: Arc::clone(room) })),
    }
}

fn split(vk: &VkBackend, from: &Pass) -> Option<Vec<Pass>> {
    let Body::Launch(launch) = &from.body else { return None };
    let traces = from.uses.spans.iter().any(|span| !span.write && (span.start, span.end) == STRUCTURES);
    if !traces || launch.threads.is_some() || launch.shader != launch.bound.bound.shaders()[0] || launch.bytes as usize > 4 * AT {
        return None;
    }
    let most = windows(launch.call)?;
    let pair = launch.bound.ordered(&launch.program)?;
    let windows = pair.worth.windows().clamp(FEWEST, MOST).next_power_of_two().min(most);
    let room = Arc::new(Room::new(vk, windows, &pair.worth)?);
    let mut reads = from.uses.without_rows();
    reads.spans.retain(|span| !span.write);
    reads.unnamed_writes = Units::NONE;
    let lanes = u64::from(windows * ORDER_WINDOW);
    let sorts = Work { instructions: lanes * KEY, bytes: 2 * lanes, ..Work::default() };
    Some(vec![
        step(from, launch, &pair.keys, &room, reads, sorts),
        step(from, launch, &pair.body, &room, from.uses.without_rows(), from.work),
    ])
}

pub(in crate::d3d12x) fn stretches<'a>(count: usize, pass: impl Fn(usize) -> &'a Pass) -> Vec<Stretch> {
    let Some(vk) = backend::get().filter(|_| backend::ray_hits() && backend::shader_target().joins_groups()) else { return Vec::new() };
    let chain = |at: usize| Some(Stretch { members: vec![at as u32], chain: split(vk, pass(at))? });
    (0..count).filter_map(chain).collect()
}
