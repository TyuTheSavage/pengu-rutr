use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use super::{backend::*, crumbs, sync};
use crate::external::raw::image;
use crate::host_rt::{
    self,
    parts::{self, Part},
};
use crate::vk::compute::Storage;
use crate::vk::ffi::{VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VkShaderEXT};
use crate::vk::{NativeImage, VkBufferAlloc};

const SLOTS: u32 = 1 << 19;
const REGIONS: u32 = 1 << 14;
const QUEUE: u32 = 1 << 18;
const REFLECTED: u32 = 1 << 17;
const FRAMES: usize = 32;
const REST: Duration = Duration::from_secs(1);
const RAYS_PER_PROBE: u32 = 128;

const RAYS: &[u32] = &[42];
const DEPTH: &[u32] = &[40, 41];
const SURFACE: &[u32] = &[87];
const MATERIAL: &[u32] = &[57];
const LIGHT: &[u32] = &[2, 10, 26];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Step {
    Traced { binned: bool },
    Reflected { binned: bool },
    Sorted,
    Missed,
    Shaded,
}

pub(super) fn step(program: u32) -> Option<Step> {
    match super::pro_shadows::shipped_id(program) {
        0x49fe_ac3c | 0x7092_fb0d | 0x6214_2fc4 | 0x07a7_2baf => Some(Step::Traced { binned: true }),
        0x0fd6_e973 | 0xebd6_852d | 0xec00_f895 | 0x106b_e9ce => Some(Step::Traced { binned: false }),
        0xf5ac_780e | 0x7530_5ff8 | 0x7aeb_02d1 | 0x8654_95e4 => Some(Step::Reflected { binned: true }),
        0xa550_0c72 | 0xc1c1_0d9b => Some(Step::Reflected { binned: false }),
        0xf00b_97d0 => Some(Step::Sorted),
        0x2622_8b20 => Some(Step::Missed),
        0xea66_71fd => Some(Step::Shaded),
        _ => None,
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Frame {
    probes: u64,
    requests: u64,
    radiance: u64,
    distances: u64,
    materials: u64,
    hits: u64,
    bins: u64,
    special: u64,
    view: u64,
    world: u64,
    exposure: u64,
    sun: u64,
    screen: u64,
    objects: u64,
    slots: u64,
    cells: u64,
    pasts: u64,
    sides: u64,
    sums: u64,
    regions: u64,
    queue: u64,
    touched: u64,
    counters: u64,
    now: u32,
    rays: u32,
    bin_count: u32,
    slot_mask: u32,
    region_mask: u32,
    queue_length: u32,
    touched_length: u32,
    kind: u32,
    serving: u32,
}

const _: () = assert!(size_of::<Frame>() == 224);

struct Pass {
    code: &'static [u8],
    shader: OnceLock<Option<VkShaderEXT>>,
}

fn unavailable(why: impl std::fmt::Display) {
    tracing::warn!(reason = %why, "Radiance cache unavailable");
}

impl Pass {
    const fn new(code: &'static [u8]) -> Self {
        Self { code, shader: OnceLock::new() }
    }

    fn shader(&self, vk: &VkBackend) -> Option<VkShaderEXT> {
        *self.shader.get_or_init(|| {
            let stage = VK_SHADER_STAGE_COMPUTE_BIT;
            let group = vk.shader_object_subgroups(stage, false);
            vk.create_shader_object(&ShaderObjectDesc {
                stage,
                next_stage: 0,
                flags: group.flags,
                required_subgroup_size: group.required_size,
                code: ShaderCode::Spirv(&crate::shader_words(self.code)),
            })
            .map_err(|why| unavailable(String::from(why)))
            .ok()
        })
    }
}

macro_rules! code {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".raw.spv"))
    };
}

static LOOKUP: Pass = Pass::new(code!("lookup"));
static LEARN: Pass = Pass::new(code!("learn"));
static SETTLE: Pass = Pass::new(code!("settle"));
static REGION: Pass = Pass::new(code!("regions"));

type Reflect = Storage<5, 0, 2, 4>;
type Fill = Storage<2, 0, 2, 1>;

fn images<P>(pass: &'static OnceLock<Option<P>>, make: impl FnOnce() -> Result<P, crate::vk::VkError>) -> Option<&'static P> {
    pass.get_or_init(|| make().map_err(unavailable).ok()).as_ref()
}

fn reflect(vk: &VkBackend) -> Option<&'static Reflect> {
    static PASS: OnceLock<Option<Reflect>> = OnceLock::new();
    images(&PASS, || Storage::new(vk.ctx, code!("reflect"), "reflection cache"))
}

fn fill(vk: &VkBackend) -> Option<&'static Fill> {
    static PASS: OnceLock<Option<Fill>> = OnceLock::new();
    images(&PASS, || Storage::new(vk.ctx, code!("fill"), "reflection cache fill"))
}

struct Stream {
    queue: VkBufferAlloc,
    length: u32,
    touched: VkBufferAlloc,
    counters: VkBufferAlloc,
}

struct Cache {
    slots: VkBufferAlloc,
    cells: VkBufferAlloc,
    pasts: VkBufferAlloc,
    sides: VkBufferAlloc,
    sums: VkBufferAlloc,
    regions: VkBufferAlloc,
    light: Stream,
    reflections: Stream,
    frames: VkBufferAlloc,
    opened: AtomicU32,
    now: AtomicU32,
    last: Mutex<Instant>,
    lit: Mutex<Option<Arc<VkBufferAlloc>>>,
}

fn on_card(vk: &VkBackend, bytes: u64, extra: u32) -> Result<VkBufferAlloc, String> {
    let usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | extra;
    vk.ctx.create_shared_buffer(bytes, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true).map_err(|why| why.to_string())
}

impl Stream {
    fn new(vk: &VkBackend, length: u32) -> Result<Self, String> {
        Ok(Self {
            queue: on_card(vk, u64::from(length) * 32, 0)?,
            length,
            touched: on_card(vk, u64::from(SLOTS) * 4, 0)?,
            counters: on_card(vk, 40, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT)?,
        })
    }

    fn reset(&self, vk: &VkBackend, cmd: VkCommandBuffer) {
        let counters = [0u32, 1, 1, 0, 0, 1, 1, 0, 0, 0];
        unsafe {
            (vk.ctx.dev.cmd_update_buffer)(cmd, self.counters.buffer, 0, size_of_val(&counters) as u64, counters.as_ptr().cast())
        };
    }

    fn learn(&self, vk: &VkBackend, cmd: VkCommandBuffer, push: &[u32]) -> Option<()> {
        let counters = self.counters.device_address;
        dispatch(vk, cmd, LEARN.shader(vk)?, push, Groups::Indirect(counters));
        indirect_barrier(vk, cmd);
        dispatch(vk, cmd, SETTLE.shader(vk)?, push, Groups::Indirect(counters + 16));
        Some(())
    }
}

impl Cache {
    fn new(vk: &VkBackend) -> Result<Self, String> {
        let card = |count: u32, stride: u64| on_card(vk, u64::from(count) * stride, 0);
        Ok(Self {
            slots: card(SLOTS, 8)?,
            cells: card(SLOTS, 16)?,
            pasts: card(SLOTS, 16)?,
            sides: card(SLOTS, 4)?,
            sums: card(SLOTS, 16)?,
            regions: card(REGIONS + 1, 32)?,
            light: Stream::new(vk, QUEUE)?,
            reflections: Stream::new(vk, REFLECTED)?,
            frames: vk
                .ctx
                .create_fed_buffer((FRAMES * size_of::<Frame>()) as u64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true)
                .map_err(|why| why.to_string())?,
            opened: AtomicU32::new(0),
            now: AtomicU32::new(0),
            last: Mutex::new(Instant::now()),
            lit: Mutex::new(None),
        })
    }

    fn get(vk: &VkBackend) -> Option<&'static Self> {
        static CACHE: OnceLock<Option<Cache>> = OnceLock::new();
        CACHE.get_or_init(|| Self::new(vk).map_err(unavailable).ok()).as_ref()
    }

    fn block(&self, slot: usize) -> *mut Frame {
        unsafe { self.frames.mapped.cast::<Frame>().add(slot) }
    }

    fn push(&self, slot: usize) -> [u32; 2] {
        let address = self.frames.device_address + (slot * size_of::<Frame>()) as u64;
        [address as u32, (address >> 32) as u32]
    }

    fn open(&self, stream: &Stream, traced: Frame) -> usize {
        let slot = self.opened.fetch_add(1, Ordering::Relaxed) as usize % FRAMES;
        let frame = Frame {
            slots: self.slots.device_address,
            cells: self.cells.device_address,
            pasts: self.pasts.device_address,
            sides: self.sides.device_address,
            sums: self.sums.device_address,
            regions: self.regions.device_address,
            queue: stream.queue.device_address,
            touched: stream.touched.device_address,
            counters: stream.counters.device_address,
            slot_mask: SLOTS - 1,
            region_mask: REGIONS - 1,
            queue_length: stream.length,
            touched_length: SLOTS,
            ..traced
        };
        unsafe { self.block(slot).write_volatile(frame) };
        slot
    }

    fn lit(&self, vk: &VkBackend, bytes: u64) -> Option<Arc<VkBufferAlloc>> {
        let mut lit = held(&self.lit);
        if lit.as_ref().is_none_or(|lit| lit.size < bytes) {
            *lit = Some(Arc::new(on_card(vk, bytes, 0).map_err(unavailable).ok()?));
        }
        lit.clone()
    }

    fn clear(&self, vk: &VkBackend, cmd: VkCommandBuffer) {
        for buffer in [&self.slots, &self.cells, &self.pasts, &self.sides, &self.sums, &self.regions] {
            unsafe { (vk.ctx.dev.cmd_fill_buffer)(cmd, buffer.buffer, 0, VK_WHOLE_SIZE, 0) };
        }
    }
}

struct Kept {
    cmd: VkCommandBuffer,
    slot: usize,
    rays: u32,
    requests: u64,
    mirrored: Option<usize>,
}

struct Rays {
    frame: Frame,
    global: u32,
    size: [u32; 2],
    images: [Arc<NativeImage>; 4],
}

struct Mirrored {
    slot: usize,
    global: u32,
    size: [u32; 2],
    lit: Arc<VkBufferAlloc>,
}

struct Pending {
    traced: Option<Frame>,
    kept: Option<Kept>,
    rays: VecDeque<Rays>,
    mirrored: VecDeque<Mirrored>,
}

const RECENT: usize = 4;

static PENDING: Mutex<Pending> =
    Mutex::new(Pending { traced: None, kept: None, rays: VecDeque::new(), mirrored: VecDeque::new() });
static SERVING: AtomicBool = AtomicBool::new(false);

fn held<T>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(|e| e.into_inner())
}

fn keep<T>(queue: &mut VecDeque<T>, entry: T) {
    if queue.len() == RECENT {
        queue.pop_front();
    }
    queue.push_back(entry);
}

fn take<T>(queue: &mut VecDeque<T>, wanted: impl Fn(&T) -> bool) -> Option<T> {
    let at = queue.iter().rposition(wanted)?;
    queue.drain(..=at).next_back()
}

fn descriptor(table: u32, slot: u32) -> Option<(u64, [u32; 4])> {
    let mut bytes = [0; 16];
    crumbs::peek(u64::from(table) + u64::from(slot) * 32, &mut bytes).then_some(())?;
    let words = std::array::from_fn(|at| u32::from_le_bytes(bytes[at * 4..][..4].try_into().unwrap()));
    Some((u64::from(words[0]) | u64::from(words[1] & 0xffff) << 32, words))
}

fn mapped(address: u64, bytes: u64) -> Option<u64> {
    (address >= 0x10000 && bytes != 0 && crate::um::mapped(address as usize, usize::try_from(bytes).ok()?))
        .then(|| crate::um::to_gpu_va(address))
}

fn buffer(table: u32, slot: u32, stride: u32) -> Option<(u64, u32)> {
    let (address, [_, high, count, _]) = descriptor(table, slot)?;
    (high >> 16 & 0x3fff == stride).then_some(())?;
    Some((mapped(address, u64::from(count) * u64::from(stride))?, count))
}

fn packed((address, count): (u64, u32)) -> Option<u64> {
    (address >> 48 == 0 && count != 0).then(|| address | u64::from(count.min(0xffff)) << 48)
}

fn constants(table: u32, slot: u32, bytes: u64) -> Option<u64> {
    mapped(descriptor(table, slot)?.0, bytes)
}

fn traced(global: u32, pass: u32, binned: bool) -> Option<Frame> {
    let at = |slot: u32| if binned { slot } else { slot - 2 };
    let (probes, probe_count) = buffer(pass, at(7), 12)?;
    let rays = probe_count.checked_mul(RAYS_PER_PROBE)?;
    let per_ray = |table, slot, stride, each: u32| {
        buffer(table, slot, stride).filter(|&(_, count)| count >= rays * each).map(|(address, _)| address)
    };
    let (bins, bin_count) = buffer(pass, at(8), 4)?;
    (probe_count <= 65535).then_some(())?;
    Some(Frame {
        probes,
        requests: per_ray(global, 7, 4, 1)?,
        distances: per_ray(pass, at(4), 2, 1)?,
        materials: per_ray(pass, at(10), 2, 1)?,
        hits: per_ray(pass, at(11), 4, 3)?,
        bins,
        view: constants(pass, at(5), 0x54)?,
        world: constants(pass, at(13), 0xd0)? + 0xc0,
        exposure: constants(global, 23, 12)?,
        sun: constants(global, 28, 0xf8)? + 0xec,
        rays,
        bin_count,
        ..Frame::default()
    })
}

fn reflected(global: u32, pass: u32, binned: bool) -> Option<Rays> {
    let at = |slot: u32| if binned { slot } else { slot - 1 };
    let rays = image(pass, u64::from(at(20)), RAYS, None)?;
    let size = [rays.desc.width, rays.desc.height];
    let (hits, hit_count) = buffer(pass, at(16), 4)?;
    let (bins, bin_count) = buffer(pass, at(15), 4)?;
    let (special, special_count) = buffer(pass, at(11), 4)?;
    let depths = image(pass, u64::from(at(10)), DEPTH, Some(size))?;
    let surfaces = image(pass, u64::from(at(9)), SURFACE, None)?;
    let materials = image(pass, u64::from(at(19)), MATERIAL, Some(size))?;
    Some(Rays {
        frame: Frame {
            hits,
            bins,
            special,
            view: constants(pass, at(6), 0x54)?,
            world: constants(pass, at(21), 0xd0)? + 0xc0,
            exposure: constants(global, 22, 12)?,
            sun: constants(global, 25, 0xf8)? + 0xec,
            screen: constants(global, 129, 0x208)?,
            rays: hit_count / 3,
            bin_count: bin_count.min(special_count),
            kind: 1,
            ..Frame::default()
        },
        global,
        size,
        images: [rays, depths, surfaces, materials],
    })
}

fn compute_barrier(vk: &VkBackend, cmd: VkCommandBuffer) {
    let compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    let shader = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    let memory = VkMemoryBarrier2::between((compute, VK_ACCESS_2_SHADER_WRITE_BIT), (compute, shader));
    unsafe { vk.ctx.barriers(cmd, &[memory], &[], &[]) };
}

fn indirect_barrier(vk: &VkBackend, cmd: VkCommandBuffer) {
    let compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    let shader = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    let memory = VkMemoryBarrier2::between(
        (compute, VK_ACCESS_2_SHADER_WRITE_BIT),
        (compute | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, shader | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT),
    );
    unsafe { vk.ctx.barriers(cmd, &[memory], &[], &[]) };
}

fn transfer_to_compute_barrier(vk: &VkBackend, cmd: VkCommandBuffer) {
    let compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    let transfer = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    let shader = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    let memory = VkMemoryBarrier2::between(
        (compute | transfer, VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT),
        (compute, shader),
    );
    unsafe { vk.ctx.barriers(cmd, &[memory], &[], &[]) };
}

fn compute_to_transfer_barrier(vk: &VkBackend, cmd: VkCommandBuffer) {
    let compute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    let transfer = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    let memory = VkMemoryBarrier2::between(
        (compute, VK_ACCESS_2_SHADER_WRITE_BIT),
        (transfer, VK_ACCESS_2_TRANSFER_WRITE_BIT),
    );
    unsafe { vk.ctx.barriers(cmd, &[memory], &[], &[]) };
}

enum Groups {
    Direct([u32; 3]),
    Indirect(u64),
}

fn dispatch(vk: &VkBackend, cmd: VkCommandBuffer, shader: VkShaderEXT, push: &[u32], groups: Groups) {
    vk.cmd_bind_shaders(cmd, &[VK_SHADER_STAGE_COMPUTE_BIT], &[shader]);
    unsafe {
        (vk.ctx.dev.cmd_push_constants)(
            cmd,
            vk.pipeline_layout,
            VK_SHADER_STAGE_ALL,
            0,
            size_of_val(push) as u32,
            push.as_ptr().cast(),
        );
        match groups {
            Groups::Direct([x, y, z]) => (vk.ctx.dev.cmd_dispatch)(cmd, x, y, z),
            Groups::Indirect(address) => {
                let info = VkDispatchIndirect2Info {
                    sType: VK_STRUCTURE_TYPE_DISPATCH_INDIRECT_2_INFO_KHR,
                    pNext: std::ptr::null(),
                    range: VkDeviceAddressRange { address, size: 12 },
                    flags: TITLE_ADDRESS,
                };
                (vk.fns.cmd_dispatch_indirect2)(cmd, &info);
            }
        }
    }
}

fn looked_up(vk: &VkBackend, cmd: VkCommandBuffer, pass: u32) -> Option<()> {
    let mut pending = held(&PENDING);
    let traced = pending.traced.take_if(|traced| buffer(pass, 1, 4).is_some_and(|(bins, _)| bins == traced.bins))?;
    let cache = Cache::get(vk)?;
    let shader = LOOKUP.shader(vk)?;
    let now = cache.now.fetch_add(1, Ordering::Relaxed) + 1;
    let slot = cache.open(&cache.light, Frame { now, ..traced });
    pending.kept = Some(Kept { cmd, slot, rays: traced.rays, requests: traced.requests, mirrored: None });
    drop(pending);
    let last = std::mem::replace(&mut *held(&cache.last), Instant::now());
    compute_to_transfer_barrier(vk, cmd);
    if now == 1 || last.elapsed() > REST {
        cache.clear(vk, cmd);
    }
    cache.light.reset(vk, cmd);
    transfer_to_compute_barrier(vk, cmd);
    dispatch(vk, cmd, shader, &cache.push(slot), Groups::Direct([traced.rays / RAYS_PER_PROBE, 2, 1]));
    compute_barrier(vk, cmd);
    Some(())
}

fn mirrored(vk: &VkBackend, cmd: VkCommandBuffer, pass: u32) -> Option<()> {
    let mut pending = held(&PENDING);
    pending.kept.as_ref().filter(|kept| kept.cmd == cmd && kept.mirrored.is_none())?;
    let rays = take(&mut pending.rays, |rays| buffer(pass, 1, 4).is_some_and(|(bins, _)| bins == rays.frame.bins))?;
    let cache = Cache::get(vk)?;
    let run = reflect(vk)?;
    fill(vk)?;
    LEARN.shader(vk)?;
    SETTLE.shader(vk)?;
    let kept = rays.images[3].typed_storage_view().map_err(unavailable).ok()?;
    let pixels = rays.size[0] * rays.size[1];
    let lit = cache.lit(vk, u64::from(pixels) * 4)?;
    let frame = Frame {
        radiance: lit.device_address,
        rays: rays.frame.rays.min(pixels),
        now: cache.now.load(Ordering::Relaxed),
        serving: u32::from(SERVING.load(Ordering::Relaxed)),
        ..rays.frame
    };
    let slot = cache.open(&cache.reflections, frame);
    if let Some(light) = pending.kept.as_mut() {
        light.mirrored = Some(slot);
    }
    keep(&mut pending.mirrored, Mirrored { slot, global: rays.global, size: rays.size, lit: lit.clone() });
    drop(pending);
    compute_to_transfer_barrier(vk, cmd);
    cache.reflections.reset(vk, cmd);
    transfer_to_compute_barrier(vk, cmd);
    let [traced, depths, surfaces, materials] = rays.images.each_ref().map(|image| image.default_view);
    let groups = [rays.size[0].div_ceil(8), rays.size[1].div_ceil(8), 1];
    unsafe { run.dispatch(cmd, [traced, depths, surfaces, materials, kept], [], cache.push(slot), groups) };
    compute_barrier(vk, cmd);
    sync::hold(cmd, (rays.images, lit));
    Some(())
}

fn filled(vk: &VkBackend, cmd: VkCommandBuffer, global: u32, pass: u32) -> Option<()> {
    let Mirrored { slot, size, lit, .. } = take(&mut held(&PENDING).mirrored, |rays| rays.global == global)?;
    let cache = Cache::get(vk)?;
    let output = image(pass, 13, LIGHT, None).filter(|output| output.desc.width >= size[0] && output.desc.height >= size[1]);
    let target = output.as_ref().and_then(|output| output.typed_storage_view().map_err(unavailable).ok());
    SERVING.store(target.is_some(), Ordering::Relaxed);
    let (output, target) = (output?, target?);
    let push = cache.push(slot);
    compute_barrier(vk, cmd);
    let groups = [size[0].div_ceil(8), size[1].div_ceil(8), 1];
    unsafe { fill(vk)?.dispatch(cmd, [output.default_view, target], [], push, groups) };
    indirect_barrier(vk, cmd);
    cache.reflections.learn(vk, cmd, &push)?;
    sync::hold(cmd, (output, lit));
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| tracing::info!("Radiance cache active in rough reflections"));
    Some(())
}

fn learnt(vk: &VkBackend, cmd: VkCommandBuffer, global: u32, pass: u32) -> Option<()> {
    let Kept { slot, rays, requests, mirrored, .. } = held(&PENDING).kept.take()?;
    let cache = Cache::get(vk)?;
    let regions = REGION.shader(vk)?;
    (buffer(global, 7, 4)?.0 == requests).then_some(())?;
    let objects = packed(buffer(pass, 7, 64)?)?;
    let (radiance, count) = buffer(pass, 4, 4)?;
    (count >= rays).then_some(())?;
    unsafe {
        (&raw mut (*cache.block(slot)).radiance).write_volatile(radiance);
        for block in [Some(slot), mirrored].into_iter().flatten().map(|slot| cache.block(slot)) {
            (&raw mut (*block).objects).write_volatile(objects);
        }
    }
    let push = cache.push(slot);
    indirect_barrier(vk, cmd);
    cache.light.learn(vk, cmd, &push)?;
    compute_barrier(vk, cmd);
    dispatch(vk, cmd, regions, &push, Groups::Direct([REGIONS / 64, 1, 1]));
    static FIRST: std::sync::Once = std::sync::Once::new();
    FIRST.call_once(|| tracing::info!("Radiance cache active"));
    Some(())
}

fn wanted(part: Part) -> bool {
    crate::settings::settings().radiance_cache && host_rt::ray_tracing() && parts::parts_off() & part.bit() == 0
}

pub(super) fn record(vk: &VkBackend, cmd: VkCommandBuffer, step: Step, [global, pass, layer]: [u32; 3]) -> bool {
    match step {
        Step::Traced { binned } => {
            let traced = wanted(Part::Lighting).then(|| traced(global, pass, binned)).flatten();
            held(&PENDING).traced = traced;
            false
        }
        Step::Reflected { binned } => {
            if layer == 0 && wanted(Part::Lighting) && wanted(Part::Reflections) {
                match reflected(global, pass, binned) {
                    Some(rays) => keep(&mut held(&PENDING).rays, rays),
                    None => {
                        static REFUSED: std::sync::Once = std::sync::Once::new();
                        REFUSED.call_once(|| tracing::warn!("Radiance cache left reflections out: their inputs are not the known ones"));
                    }
                }
            }
            false
        }
        Step::Sorted => looked_up(vk, cmd, pass).or_else(|| mirrored(vk, cmd, pass)).is_some(),
        Step::Missed => layer == 0 && filled(vk, cmd, global, pass).is_some(),
        Step::Shaded => learnt(vk, cmd, global, pass).is_some(),
    }
}
