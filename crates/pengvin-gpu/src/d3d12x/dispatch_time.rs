use super::{
    backend::{
        self, QueueKind, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VkBackend, VkCommandBuffer,
        VkQueryPool,
    },
    first_use,
    pipeline::PipelineState,
    shipped::Shipped,
};
use std::{
    collections::HashMap,
    path::Path,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU32, Ordering},
    },
};

use pengvin_core::measurement::{ComputePath, instruments};

#[derive(Clone, Copy)]
pub struct Timing {
    pub row: [u64; 6],
    pub path: ComputePath,
}
struct Program {
    code: Vec<u8>,
    index: u32,
    used: u32,
    seen: u64,
}
struct State {
    programs: HashMap<u32, Vec<Program>>,
    queries: Queries<Timing>,
    samples: u32,
    stride: u32,
}
static STUDY: OnceLock<Mutex<State>> = OnceLock::new();
static ACTIVE: AtomicBool = AtomicBool::new(false);
static POSITION: AtomicU32 = AtomicU32::new(0);

pub fn progress(permille: u32) {
    POSITION.fetch_max(permille.min(999), Ordering::Relaxed);
}

pub fn select(game: &Path, indices: &[u32]) -> Result<(), String> {
    if indices.is_empty() || indices.len() > 128 {
        return Err("select 1 to 128 compute shaders".into());
    }
    let db = Shipped::open(game)?;
    let roots = first_use::roots();
    let mut programs = HashMap::<u32, Vec<Program>>::new();
    for &index in indices {
        let e = db.compute(index as usize)?;
        let flags = roots.get(&e.source()).copied().flatten();
        let code = pengvin_shader::fspx_compute_slices(e.packet, e.hash, e.code, e.meta, flags)
            .map_err(|why| why.to_string())?
            .code;
        let items = programs
            .entry(pengvin_shader::spirv::program_id(&code))
            .or_default();
        if items.iter().any(|p| p.code == code) {
            return Err(format!(
                "compute {index} duplicates another selected program"
            ));
        }
        items.push(Program {
            index,
            code,
            used: 0,
            seen: 0,
        });
    }
    let study = instruments::inputs();
    let samples = study.and_then(|i| i.dispatch_samples).unwrap_or(64);
    let stride = study.and_then(|i| i.dispatch_stride).unwrap_or(1);
    if !(1..=4096).contains(&samples)
        || !(1..=10000).contains(&stride)
        || indices.len() * samples as usize > 8192
    {
        return Err("invalid dispatch sampling plan".into());
    }
    STUDY
        .set(Mutex::new(State {
            programs,
            queries: Queries::new(indices.len() as u32 * samples),
            samples,
            stride,
        }))
        .map_err(|_| "compute selection already set".to_string())
}
pub fn start() {
    DRAW_ACTIVE.store(DRAW.get().is_some(), Ordering::Relaxed);
    if STUDY.get().is_some() {
        ACTIVE.store(true, Ordering::Relaxed)
    }
}
#[inline]
pub(super) fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

pub(super) fn binding(bound: &super::objects::Bound) -> (u32, ComputePath) {
    let path = if bound.variant().is_some() {
        ComputePath::Merged
    } else if bound.native_compute {
        ComputePath::Native
    } else {
        ComputePath::Translated
    };
    (bound.programs()[0], path)
}

pub(super) fn begin(
    vk: &VkBackend,
    cmd: VkCommandBuffer,
    kind: u32,
    pso: &PipelineState,
    (program, path): (u32, ComputePath),
    groups: [u32; 3],
) -> Option<(VkQueryPool, u32)> {
    let mut state = STUDY.get()?.lock().ok()?;
    let (samples, stride) = (state.samples, state.stride);
    let allowed = (POSITION.load(Ordering::Relaxed) * samples / 1000 + 1).min(samples);
    let choices = state.programs.get_mut(&program)?;
    if choices.iter().all(|p| p.used >= allowed)
        || !vk.supports_clock_query(vk.queue_family(QueueKind::from_d3d12(kind)?))
    {
        return None;
    }
    let code = pso.compute_program()?.code;
    let selected = choices
        .iter_mut()
        .find(|p| p.used < allowed && p.code == code)?;
    selected.seen += 1;
    if !(selected.seen - 1).is_multiple_of(u64::from(stride)) {
        return None;
    }
    selected.used += 1;
    let index = selected.index;
    let mark = state.queries.begin(
        vk,
        cmd,
        Timing {
            path,
            row: [
                index.into(),
                crate::light::at_us(),
                0,
                groups[0].into(),
                groups[1].into(),
                groups[2].into(),
            ],
        },
        false,
    );
    if state.queries.full() {
        ACTIVE.store(false, Ordering::Relaxed);
    }
    mark
}

struct Queries<T> {
    pending: Vec<(u32, T)>,
    pool: Option<VkQueryPool>,
    count: u32,
    limit: u32,
}

impl<T: Copy> Queries<T> {
    fn new(limit: u32) -> Self {
        Self {
            pending: Vec::new(),
            pool: None,
            count: 0,
            limit,
        }
    }

    fn full(&self) -> bool {
        self.count >= self.limit
    }

    fn begin(
        &mut self,
        vk: &VkBackend,
        cmd: VkCommandBuffer,
        data: T,
        rendering: bool,
    ) -> Option<(VkQueryPool, u32)> {
        if self.full() {
            return None;
        }
        let pool = match self.pool {
            Some(p) => p,
            None => {
                let reset = if rendering {
                    if !vk.ctx.host_query_reset {
                        return None;
                    }
                    Some(vk.ctx.dev.reset_query_pool?)
                } else {
                    None
                };
                let p =
                    vk.create_query_pool(backend::VK_QUERY_TYPE_TIMESTAMP, self.limit * 2, 0)?;
                if let Some(reset) = reset {
                    unsafe { reset(vk.device, p, 0, self.limit * 2) };
                }
                self.pool = Some(p);
                p
            }
        };
        let slot = self.count * 2;
        self.count += 1;
        if !rendering {
            unsafe { (vk.ctx.dev.cmd_reset_query_pool)(cmd, pool, slot, 2) };
        }
        vk.write_timestamp(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool, slot);
        self.pending.push((slot, data));
        Some((pool, slot + 1))
    }

    fn drain(&mut self, mut record: impl FnMut(T, u64)) {
        let Some(&(first, _)) = self.pending.first() else {
            return;
        };
        let Some(pool) = self.pool else { return };
        let Some(vk) = backend::get() else {
            return;
        };
        use crate::vk::ffi;
        let count = self.count * 2 - first;
        let mut values = vec![[0u64; 2]; count as usize];
        let result = unsafe {
            (vk.ctx.dev.get_query_pool_results)(
                vk.device,
                pool,
                first,
                count,
                size_of_val(&values[..]),
                values.as_mut_ptr().cast(),
                16,
                ffi::VK_QUERY_RESULT_64_BIT | ffi::VK_QUERY_RESULT_WITH_AVAILABILITY_BIT,
            )
        };
        if !matches!(result, ffi::VK_SUCCESS | ffi::VK_NOT_READY) {
            return;
        }
        self.pending.retain(|(slot, item)| {
            let i = (*slot - first) as usize;
            let [a, start_ready] = values[i];
            let [b, end_ready] = values[i + 1];
            if start_ready == 0 || end_ready == 0 {
                return true;
            }
            let ns =
                (b.saturating_sub(a) as f64 * f64::from(vk.ctx.properties.limits.timestamp_period)).round() as u64;
            if ns > 0 {
                record(*item, ns);
            }
            false
        });
    }
}

struct DrawTarget {
    digest: [u8; 32],
    native: bool,
    metric: instruments::Metric,
    queries: Mutex<Queries<(u64, u32)>>,
}

static DRAW: OnceLock<DrawTarget> = OnceLock::new();
static DRAW_ACTIVE: AtomicBool = AtomicBool::new(false);

pub fn select_draw() -> Result<(), String> {
    let Some(metric) = instruments::metric("gpu.draw_ms") else {
        return Ok(());
    };
    let mut digest = [0; 32];
    for (index, word) in digest.chunks_exact_mut(8).enumerate() {
        let value = instruments::parameter(&format!("pixel.sha{index}"))
            .ok_or("Missing pixel shader digest")?;
        word.copy_from_slice(&value.to_be_bytes());
    }
    let native = match instruments::parameter("pixel.native") {
        Some(n @ 0..=1) => n == 1,
        _ => return Err("Missing pixel shader implementation".into()),
    };
    DRAW.set(DrawTarget {
        digest,
        native,
        metric,
        queries: Mutex::new(Queries::new(2048)),
    })
    .map_err(|_| "Pixel shader already selected".into())
}

pub(super) fn selected_pixel(code: &[u8], native: impl FnOnce() -> bool) -> Option<u32> {
    use sha2::{Digest, Sha256};
    let target = DRAW.get()?;
    (Sha256::digest(code)[..] == target.digest && native() == target.native)
        .then(|| pengvin_shader::spirv::program_id(code))
}

#[inline]
pub(super) fn draws_active() -> bool {
    DRAW_ACTIVE.load(Ordering::Relaxed)
}

pub(super) fn draw(
    vk: &VkBackend,
    cmd: VkCommandBuffer,
    kind: u32,
    program: u32,
) -> Option<(VkQueryPool, u32)> {
    let mut queries = DRAW.get()?.queries.lock().ok()?;
    let allowed = POSITION.load(Ordering::Relaxed) * queries.limit / 1000 + 1;
    if queries.count >= allowed
        || !vk.supports_clock_query(vk.queue_family(QueueKind::from_d3d12(kind)?))
    {
        return None;
    }
    let pair = queries.begin(vk, cmd, (crate::light::at_us(), program), true);
    if queries.full() {
        DRAW_ACTIVE.store(false, Ordering::Relaxed);
    }
    pair
}

pub(super) fn end(vk: &VkBackend, cmd: VkCommandBuffer, (pool, slot): (VkQueryPool, u32)) {
    vk.write_timestamp(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool, slot);
}
pub fn drain() -> Vec<Timing> {
    if let Some(target) = DRAW.get()
        && let Ok(mut queries) = target.queries.lock()
    {
        queries
            .drain(|(at, program), ns| target.metric.record_at(at, Some(program), ns as f64 / 1e6));
    }
    let mut rows = Vec::new();
    if let Some(study) = STUDY.get()
        && let Ok(mut state) = study.lock()
    {
        state.queries.drain(|mut timing, ns| {
            timing.row[2] = ns;
            rows.push(timing);
        });
    }
    rows
}
