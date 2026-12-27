use std::ffi::{CStr, c_void};
use std::sync::{Arc, LazyLock, Mutex};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use pengvin_probe::facts::{self, Command, Counted};

use super::super::context::VkContext;
use super::super::ffi;
use super::super::ffi::{
    PFN_vkDestroyQueryPool, PFN_vkResetCommandBuffer, PFN_vkResetCommandPool,
    PFN_vkAllocateCommandBuffers, PFN_vkCmdWriteTimestamp2, PFN_vkCreateQueryPool, PFN_vkDestroyCommandPool,
    PFN_vkFreeCommandBuffers, PFN_vkGetQueryPoolResults, PFN_vkResetQueryPool, VK_PIPELINE_BIND_POINT_COMPUTE,
    VK_PIPELINE_BIND_POINT_GRAPHICS, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_QUERY_RESULT_64_BIT,
    VK_QUERY_RESULT_WITH_AVAILABILITY_BIT, VK_QUERY_TYPE_TIMESTAMP, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_STAGE_FRAGMENT_BIT,
    VK_SHADER_STAGE_GEOMETRY_BIT, VK_SHADER_STAGE_MESH_BIT_EXT, VK_SHADER_STAGE_TASK_BIT_EXT, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
    VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, VK_SHADER_STAGE_VERTEX_BIT, VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
    VkCommandBuffer, VkCommandBufferAllocateInfo, VkCommandPool, VkDevice, VkQueryPool, VkQueryPoolCreateInfo,
    VkQueueFamilyProperties,
};
use super::{PROBE, Probe, SHARDS, Stamper, shard};
use crate::fast_hash::FastMap;

// Short lists each pin a chunk until their command pool resets.
const QUERIES: u32 = 32;
const CHUNKS: u32 = 1_048_576 / QUERIES;
const PIXEL_SHADER_INVOCATIONS: u32 = 0x80;
// as PengVIn's RADV keys a draw's shader objects
const GRAPHICS_STAGES: [u32; 7] = [
    VK_SHADER_STAGE_VERTEX_BIT,
    VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
    VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
    VK_SHADER_STAGE_GEOMETRY_BIT,
    VK_SHADER_STAGE_TASK_BIT_EXT,
    VK_SHADER_STAGE_MESH_BIT_EXT,
    VK_SHADER_STAGE_FRAGMENT_BIT,
];

pub(super) struct Queries {
    device: VkDevice,
    pool: VkQueryPool,
    destroyed: AtomicBool,
    destroy_pool: PFN_vkDestroyQueryPool,
    free: Arc<Mutex<Vec<u32>>>,
    resets: Mutex<FastMap<u32, ResetPool>>,
    write: PFN_vkCmdWriteTimestamp2,
    reset: PFN_vkResetQueryPool,
    results: PFN_vkGetQueryPoolResults,
    pixels: Option<Pixels>,
    lists: [Mutex<FastMap<u64, Queried>>; SHARDS],
}

struct Pixels {
    pool: VkQueryPool,
    begin: unsafe extern "system" fn(VkCommandBuffer, VkQueryPool, u32, u32),
    end: unsafe extern "system" fn(VkCommandBuffer, VkQueryPool, u32),
}

impl Pixels {
    fn make(ctx: &VkContext, create: PFN_vkCreateQueryPool) -> Option<Self> {
        if !ctx.pipeline_statistics_query {
            return None;
        }
        let (begin, end) = (found(ctx.device, c"vkCmdBeginQuery")?, found(ctx.device, c"vkCmdEndQuery")?);
        let info = VkQueryPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            queryType: ffi::VK_QUERY_TYPE_PIPELINE_STATISTICS,
            queryCount: QUERIES * CHUNKS,
            pipelineStatistics: PIXEL_SHADER_INVOCATIONS,
        };
        let mut pool = 0;
        let made = unsafe { create(ctx.device, &info, std::ptr::null(), &mut pool) };
        if made != ffi::VK_SUCCESS {
            tracing::warn!(made, "profiling: no query pool for pixel shader invocations");
            return None;
        }
        Some(Self { pool, begin, end })
    }
}

// the command buffers of each pool, kept from before the probe starts, so a destroyed pool lets go of its lists
static POOLS: LazyLock<Mutex<FastMap<VkCommandPool, Vec<u64>>>> = LazyLock::new(Mutex::default);

#[derive(Default)]
pub(super) enum Usage {
    #[default]
    Unordered,
    Single,
    Title { owner: u64, frame: u64, family: u32 },
}

#[derive(Debug, PartialEq)]
pub(super) enum Read {
    Host,
    Copy(u64, u32),
}

#[derive(Default)]
struct Queried {
    list: u64,
    chunks: Vec<u32>,
    used: u32,
    unstamped: u32,
    call: u32,
    bound: Bound,
    commands: Commands,
    resets: Vec<VkCommandBuffer>,
    title: Option<Arc<Title>>,
    closed: bool,
    usage: Usage,
    submitted: bool,
    read: bool,
    deep: bool,
    title_queries: u32,
    counting: Option<u32>,
    pixels: Vec<u32>,
}

#[derive(Default)]
struct Commands {
    packed: Vec<u64>,
    origins: Vec<u64>,
    builds: Vec<facts::RayBuild>,
}

struct Title {
    chunks: Vec<u32>,
    pixels: Vec<u32>,
    free: Arc<Mutex<Vec<u32>>>,
    commands: Commands,
    resets: Vec<VkCommandBuffer>,
}

impl Drop for Title {
    fn drop(&mut self) {
        self.free.lock().unwrap_or_else(|e| e.into_inner()).append(&mut self.chunks);
    }
}

// A reset must still be possible if allocating or recording a readback fails at submit.
// Cache one simultaneous-use reset per chunk and queue family before writing any stamps.
#[derive(Default)]
struct ResetPool {
    pool: VkCommandPool,
    commands: FastMap<u32, VkCommandBuffer>,
    spare: VkCommandBuffer,
}

impl ResetPool {
    fn reserve(&mut self, family: u32, queries: VkQueryPool, pixels: Option<VkQueryPool>, chunk: u32) -> Option<VkCommandBuffer> {
        if let Some(&cmd) = self.commands.get(&chunk) {
            return Some(cmd);
        }
        let ctx = VkContext::global().ok()?;
        if self.pool == 0 {
            let info = ffi::VkCommandPoolCreateInfo {
                sType: ffi::VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                pNext: std::ptr::null(),
                flags: ffi::VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                queueFamilyIndex: family,
            };
            let mut pool = 0;
            if unsafe { (ctx.dev.create_command_pool)(ctx.device, &info, std::ptr::null(), &mut pool) } != ffi::VK_SUCCESS {
                return None;
            }
            self.pool = pool;
        }
        if self.spare == 0 {
            let info = VkCommandBufferAllocateInfo {
                sType: ffi::VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                pNext: std::ptr::null(),
                commandPool: self.pool,
                level: ffi::VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                commandBufferCount: 1,
            };
            if unsafe { (ctx.dev.allocate_command_buffers)(ctx.device, &info, &mut self.spare) } != ffi::VK_SUCCESS {
                return None;
            }
        }
        let cmd = self.spare;
        let begin = ffi::VkCommandBufferBeginInfo {
            sType: ffi::VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: std::ptr::null(),
            flags: ffi::VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
            pInheritanceInfo: std::ptr::null(),
        };
        if unsafe { (ctx.dev.begin_command_buffer)(cmd, &begin) } != ffi::VK_SUCCESS {
            return None;
        }
        for pool in std::iter::once(queries).chain(pixels) {
            unsafe { (ctx.dev.cmd_reset_query_pool)(cmd, pool, chunk * QUERIES, QUERIES) };
        }
        if unsafe { (ctx.dev.end_command_buffer)(cmd) } != ffi::VK_SUCCESS {
            return None;
        }
        self.spare = 0;
        self.commands.insert(chunk, cmd);
        Some(cmd)
    }
}

#[derive(Default)]
struct Bound {
    graphics: [u64; 8],
    compute: [u64; 2],
    state: Option<(bool, u64)>,
}

impl Bound {
    // keyed as PengVIn's RADV keys a command's state: the pipeline, then each stage's shader object
    fn state(&mut self, kind: Command) -> u64 {
        let graphics = match kind {
            kind if draws(kind) => true,
            Command::Dispatch | Command::DispatchIndirect => false,
            _ => return 0,
        };
        if let Some((was, id)) = self.state
            && was == graphics
        {
            return id;
        }
        let key: &[u64] = if graphics { &self.graphics } else { &self.compute };
        let id = super::state(std::ptr::null_mut(), key[0], key[1..].as_ptr(), key.len() as u32 - 1);
        self.state = Some((graphics, id));
        id
    }
}

fn found<T: Copy>(device: VkDevice, name: &CStr) -> Option<T> {
    let address = super::super::ffi::driver_proc_addr(device, name)?;
    Some(unsafe { std::mem::transmute_copy::<unsafe extern "system" fn(), T>(&address) })
}

fn queries_supported(
    host_query_reset: bool,
    timestamp_period_ns: f32,
    stamp_families: &[u32],
    families: &[VkQueueFamilyProperties],
) -> Result<(), &'static str> {
    if !host_query_reset {
        return Err("profiling: this driver has no stamps of its own and cannot reset queries from the host, so what the card ran is not recorded; the RADV of deps/mesa stamps");
    }
    // the reader puts the card's ticks on our clock as they are, so a stamp that wraps would be lost
    let narrow = |family: &u32| families.get(*family as usize).is_none_or(|family| family.timestampValidBits < 64);
    if !timestamp_period_ns.is_finite() || timestamp_period_ns <= 0.0 || stamp_families.iter().any(narrow) {
        return Err("profiling: this driver has no stamps of its own and no 64-bit timestamps on every queue we use, so what the card ran is not recorded; the RADV of deps/mesa stamps");
    }
    Ok(())
}

pub(super) fn start(ctx: &VkContext) -> Option<Queries> {
    let families = &ctx.queue_families;
    let (Some(destroy_pool), Some(create), Some(reset), Some(write), Some(results)) = (
        found::<PFN_vkDestroyQueryPool>(ctx.device, c"vkDestroyQueryPool"),
        found::<PFN_vkCreateQueryPool>(ctx.device, c"vkCreateQueryPool"),
        found::<PFN_vkResetQueryPool>(ctx.device, c"vkResetQueryPool"),
        found::<PFN_vkCmdWriteTimestamp2>(ctx.device, c"vkCmdWriteTimestamp2"),
        found::<PFN_vkGetQueryPoolResults>(ctx.device, c"vkGetQueryPoolResults"),
    ) else {
        tracing::warn!("profiling: this driver has neither PengVIn's stamps nor timestamp queries, so what the card ran is not recorded");
        return None;
    };
    if let Err(why) = queries_supported(ctx.host_query_reset, ctx.properties.limits.timestamp_period, &ctx.stamp_families(), families) {
        tracing::warn!("{why}");
        return None;
    }
    let info = VkQueryPoolCreateInfo {
        sType: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        queryType: VK_QUERY_TYPE_TIMESTAMP,
        queryCount: QUERIES * CHUNKS,
        pipelineStatistics: 0,
    };
    let mut pool = 0;
    let made = unsafe { create(ctx.device, &info, std::ptr::null(), &mut pool) };
    if made != 0 {
        tracing::warn!(made, "profiling: no query pool for the card's stamps");
        return None;
    }
    let pixels = Pixels::make(ctx, create);
    for (family, properties) in families.iter().enumerate() {
        pengvin_probe::emit!(QueryStamps { family: family as u32, valid_bits: properties.timestampValidBits });
    }
    tracing::info!("profiling: timestamp queries measure command intervals without driver counters");
    Some(Queries {
        device: ctx.device,
        pool,
        destroyed: AtomicBool::new(false),
        destroy_pool,
        free: Arc::new(Mutex::new((0..CHUNKS).rev().collect())),
        resets: Mutex::default(),
        write,
        reset,
        results,
        pixels,
        lists: std::array::from_fn(|_| Mutex::new(FastMap::default())),
    })
}

impl Queries {
    fn lists(&self, cmd: u64) -> std::sync::MutexGuard<'_, FastMap<u64, Queried>> {
        self.lists[shard(cmd)].lock().unwrap_or_else(|e| e.into_inner())
    }

    pub(super) fn destroy(&self) {
        if !self.destroyed.swap(true, Ordering::AcqRel) {
            let pools = std::mem::take(&mut *self.resets.lock().unwrap_or_else(|e| e.into_inner()));
            for resets in pools.into_values() {
                if resets.pool != 0 && let Ok(ctx) = VkContext::global() {
                    unsafe { (ctx.dev.destroy_command_pool)(self.device, resets.pool, std::ptr::null()) };
                }
            }
            for pool in std::iter::once(self.pool).chain(self.pixels.as_ref().map(|pixels| pixels.pool)) {
                unsafe { (self.destroy_pool)(self.device, pool, std::ptr::null()) };
            }
        }
    }

    pub(super) fn began(&self, cmd: VkCommandBuffer, list: u64, usage: Usage) {
        let stamp = !matches!(usage, Usage::Unordered);
        let old = self.lists(cmd as u64).insert(cmd as u64, Queried { list, usage, ..Queried::default() });
        if let Some(old) = old {
            self.release(old);
        }
        if stamp {
            self.stamp(cmd, None);
        } else {
            pengvin_probe::count!("card: reusable recordings without timestamp queries", 1);
        }
    }

    pub(super) fn deepen(&self, cmd: VkCommandBuffer) {
        if self.pixels.is_some() && let Some(queried) = self.lists(cmd as u64).get_mut(&(cmd as u64)) {
            queried.deep = true;
            for &chunk in &queried.chunks {
                self.reset_pixels(chunk);
            }
        }
    }

    fn reset_pixels(&self, chunk: u32) {
        if let Some(pixels) = &self.pixels {
            unsafe { (self.reset)(self.device, pixels.pool, chunk * QUERIES, QUERIES) };
        }
    }

    fn retire(&self, cmd: VkCommandBuffer) -> Option<u64> {
        let old = self.lists(cmd as u64).remove(&(cmd as u64))?;
        let list = old.list;
        self.release(old);
        Some(list)
    }

    pub(super) fn forget(&self, probe: &Probe, cmd: VkCommandBuffer) {
        if let Some(list) = self.retire(cmd) {
            let mut cmds = probe.cmds[shard(cmd as u64)].lock().unwrap_or_else(|e| e.into_inner());
            if cmds.get(&(cmd as u64)) == Some(&list) {
                cmds.remove(&(cmd as u64));
            }
            drop(cmds);
            super::forget(probe, list);
        }
    }

    fn release(&self, old: Queried) {
        if self.destroyed.load(Ordering::Acquire) {
            return;
        }
        let mut recycle = true;
        if old.closed && !old.submitted {
            pengvin_probe::count!("card: lists closed and never run", 1);
        } else if matches!(old.usage, Usage::Single) && old.submitted && !old.read && old.used > 0 {
            if let Some(ticks) = self.ticks(&old) {
                pengvin_probe::emit!(Stamps { list: old.list, first: 0 }, &ticks);
                self.count(&old);
            } else {
                pengvin_probe::count!("card: timestamp lists unreadable at retirement", 1);
                // keep ranges out of the free list when queries are still pending or unreadable
                recycle = false;
            }
        }
        if recycle && !old.chunks.is_empty() {
            self.free.lock().unwrap_or_else(|e| e.into_inner()).extend(old.chunks);
        }
    }

    fn take_chunk(&self, queried: &mut Queried) -> Option<u32> {
        let Some(chunk) = self.free.lock().unwrap_or_else(|e| e.into_inner()).pop() else {
            pengvin_probe::count!("card: timestamp query pool exhausted", 1);
            return None;
        };
        if let Usage::Title { family, .. } = queried.usage {
            let mut pools = self.resets.lock().unwrap_or_else(|e| e.into_inner());
            let Some(reset) = pools.entry(family).or_default().reserve(family, self.pool, self.pixels.as_ref().map(|pixels| pixels.pool), chunk) else {
                self.free.lock().unwrap_or_else(|e| e.into_inner()).push(chunk);
                pengvin_probe::count!("card: no reset command for timestamp queries", 1);
                return None;
            };
            queried.resets.push(reset);
        }
        unsafe { (self.reset)(self.device, self.pool, chunk * QUERIES, QUERIES) };
        if queried.deep {
            self.reset_pixels(chunk);
        }
        queried.chunks.push(chunk);
        Some(chunk)
    }

    fn starting(&self, cmd: VkCommandBuffer, kind: Command) {
        let Some(pixels) = &self.pixels else { return };
        if !draws(kind) || self.destroyed.load(Ordering::Acquire) {
            return;
        }
        let query = {
            let mut lists = self.lists(cmd as u64);
            let Some(queried) = lists.get_mut(&(cmd as u64)) else { return };
            if !queried.deep || queried.closed || queried.unstamped > 0 || queried.used == 0 || queried.title_queries > 0 {
                return;
            }
            let index = queried.used;
            let chunk = match queried.chunks.get((index / QUERIES) as usize) {
                Some(&chunk) => Some(chunk),
                None => self.take_chunk(queried),
            };
            let Some(chunk) = chunk else { return };
            let query = chunk * QUERIES + index % QUERIES;
            queried.pixels.push(index);
            queried.counting = Some(query);
            query
        };
        unsafe { (pixels.begin)(cmd, pixels.pool, query, 0) };
    }

    fn drawn(&self, cmd: VkCommandBuffer) {
        let Some(pixels) = &self.pixels else { return };
        let query = self.lists(cmd as u64).get_mut(&(cmd as u64)).and_then(|queried| queried.counting.take());
        if let Some(query) = query {
            unsafe { (pixels.end)(cmd, pixels.pool, query) };
        }
    }

    fn asked(&self, cmd: VkCommandBuffer, begins: bool) {
        if self.pixels.is_some() && let Some(queried) = self.lists(cmd as u64).get_mut(&(cmd as u64)) {
            queried.title_queries = if begins { queried.title_queries + 1 } else { queried.title_queries.saturating_sub(1) };
        }
    }

    fn count(&self, queried: &Queried) {
        let Some(pixels) = &self.pixels else { return };
        for &index in &queried.pixels {
            let Some(&chunk) = queried.chunks.get((index / QUERIES) as usize) else { continue };
            let mut pair = [0; 2];
            if self.read_from(pixels.pool, chunk * QUERIES + index % QUERIES, 1, &mut pair) {
                counted(queried.list, index, pair[0]);
            }
        }
    }

    // single-view only (viewMask == 0): each vkCmdWriteTimestamp2 consumes one query slot
    fn stamp(&self, cmd: VkCommandBuffer, kind: Option<Command>) {
        if self.destroyed.load(Ordering::Acquire) {
            return;
        }
        let query = {
            let mut lists = self.lists(cmd as u64);
            let Some(queried) = lists.get_mut(&(cmd as u64)) else {
                return;
            };
            // once a stamp is missed, a later one would add the missed command's time to its own
            if queried.closed {
                return;
            }
            if matches!(queried.usage, Usage::Unordered) || queried.unstamped > 0 {
                queried.unstamped += 1;
                return;
            }
            let index = queried.used;
            let chunk = match queried.chunks.get((index / QUERIES) as usize) {
                Some(&chunk) => Some(chunk),
                None if kind.is_none() || index > 0 => self.take_chunk(queried),
                None => None,
            };
            let Some(chunk) = chunk else {
                if kind.is_some() {
                    queried.unstamped += 1;
                }
                return;
            };
            if let Some(kind) = kind {
                let state = queried.bound.state(kind);
                queried.commands.packed.push(facts::pack(kind, state, queried.call));
                queried.commands.origins.push(pengvin_probe::origin());
            }
            queried.used += 1;
            chunk * QUERIES + index % QUERIES
        };
        unsafe { (self.write)(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, self.pool, query) };
    }

    pub(super) fn tag(&self, cmd: VkCommandBuffer, call: u32) {
        if let Some(queried) = self.lists(cmd as u64).get_mut(&(cmd as u64)) {
            queried.call = call;
        }
    }

    pub(super) fn ray_build(&self, cmd: VkCommandBuffer, build: facts::RayBuild) {
        if let Some(q) = self.lists(cmd as u64).get_mut(&(cmd as u64))
            && matches!(q.usage, Usage::Title { .. })
        {
            q.commands.builds.push(build);
        }
    }

    fn bind(&self, cmd: VkCommandBuffer, set: impl FnOnce(&mut Bound)) {
        if let Some(queried) = self.lists(cmd as u64).get_mut(&(cmd as u64)) {
            set(&mut queried.bound);
            queried.bound.state = None;
        }
    }

    pub(super) fn ending(&self, cmd: VkCommandBuffer, list: u64) -> (u32, u32) {
        let mut lists = self.lists(cmd as u64);
        let Some(queried) = lists.get_mut(&(cmd as u64)).filter(|queried| queried.list == list) else {
            return (0, 0);
        };
        queried.closed = true;
        let commands = std::mem::take(&mut queried.commands);
        let counts = (commands.packed.len() as u32, queried.unstamped);
        if matches!(queried.usage, Usage::Title { .. }) && queried.used != 0 {
            queried.title = Some(Arc::new(Title {
                chunks: std::mem::take(&mut queried.chunks),
                pixels: std::mem::take(&mut queried.pixels),
                free: self.free.clone(),
                commands,
                resets: std::mem::take(&mut queried.resets),
            }));
        } else {
            drop(lists);
            commands.emit(list);
        }
        counts
    }

    pub(super) fn submitted(&self, cmd: VkCommandBuffer, list: u64) -> Option<Read> {
        let mut lists = self.lists(cmd as u64);
        let q = lists.get_mut(&(cmd as u64)).filter(|q| q.list == list && q.closed)?;
        let replay = std::mem::replace(&mut q.submitted, true);
        if q.used == 0 {
            return None;
        }
        let Usage::Title { owner, frame, .. } = q.usage else {
            return (!replay).then_some(Read::Host);
        };
        let title = q.title.clone()?;
        let (used, unstamped) = (q.used, q.unstamped);
        drop(lists);
        let id = if replay {
            // The reader joins a list to its first submission. Give each replay its own rows.
            let id = pengvin_probe::id();
            pengvin_probe::emit!(List { id, frame, driver: cmd as u64, owner });
            let stamped = title.commands.packed.len() as u32;
            pengvin_probe::emit!(Recorded { list: id, commands: stamped + unstamped, stamped, unstamped });
            for &build in &title.commands.builds {
                pengvin_probe::emit!(RayBuild { list: id, ..build });
            }
            id
        } else {
            list
        };
        title.commands.emit(id);
        Some(Read::Copy(id, used))
    }

    fn copies(&self, cmds: impl ExactSizeIterator<Item = VkCommandBuffer>) -> Option<QueryCopies> {
        if self.destroyed.load(Ordering::Acquire) {
            return None;
        }
        let end = cmds.len();
        let mut copies = QueryCopies { count: 0, groups: Vec::new(), runs: Vec::new() };
        let mut seen = std::collections::HashSet::with_capacity(end);
        let pixels = self.pixels.as_ref().map_or(0, |pixels| pixels.pool);
        let mut group = QueryGroup { pool: self.pool, pixels, before: end, ranges: Vec::new() };
        for (at, cmd) in cmds.enumerate() {
            let lists = self.lists(cmd as u64);
            let Some(q) = lists.get(&(cmd as u64)).filter(|q| q.closed) else { continue };
            let Some(title) = &q.title else { continue };
            // Copy and reset before the same recording can write these slots again.
            if !seen.insert(cmd) {
                group.before = at;
                copies.groups.push(group);
                group = QueryGroup { pool: self.pool, pixels, before: end, ranges: Vec::new() };
                seen.clear();
                seen.insert(cmd);
            }
            copies.runs.push(QueryRun {
                title: title.clone(), after: at, recording: q.list, offset: copies.count, count: q.used, list: None,
            });
            let stamps = copies.count;
            copies.count += u64::from(q.used);
            let counts = copies.count;
            if !title.pixels.is_empty() {
                copies.count += 2 * u64::from(q.used);
            }
            for (i, &chunk) in title.chunks.iter().enumerate() {
                let at = i as u32 * QUERIES;
                group.ranges.push(QueryRange {
                    first: chunk * QUERIES,
                    count: (q.used - at).min(QUERIES),
                    stamps: 8 * (stamps + u64::from(at)),
                    pixels: (!title.pixels.is_empty()).then_some(8 * (counts + 2 * u64::from(at))),
                });
            }
        }
        if group.ranges.is_empty() {
            return None;
        }
        copies.groups.push(group);
        Some(copies)
    }

    pub(super) fn pending(&self, cmd: u64, list: u64, late: bool) -> bool {
        if self.destroyed.load(Ordering::Acquire) {
            return false;
        }
        let mut lists = self.lists(cmd);
        let Some(queried) = lists.get_mut(&cmd).filter(|q| q.list == list && q.submitted && !q.read) else {
            return false;
        };
        let Some(ticks) = self.ticks(queried) else {
            if late {
                pengvin_probe::count!("card: timestamp lists still pending at deadline", 1);
            }
            return !late;
        };
        queried.read = true;
        self.count(queried);
        drop(lists);
        pengvin_probe::emit!(Stamps { list, first: 0 }, &ticks);
        false
    }

    fn read(&self, first: u32, count: u32, pairs: &mut [u64]) -> bool {
        self.read_from(self.pool, first, count, pairs)
    }

    fn read_from(&self, pool: VkQueryPool, first: u32, count: u32, pairs: &mut [u64]) -> bool {
        let flags = VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT;
        let got = unsafe { (self.results)(self.device, pool, first, count, count as usize * 16, pairs.as_mut_ptr().cast(), 16, flags) };
        got == ffi::VK_SUCCESS && pairs[..2 * count as usize].chunks(2).all(|pair| pair[1] != 0)
    }

    fn done(&self, queried: &Queried) -> bool {
        let Some(last) = queried.used.checked_sub(1) else {
            return false;
        };
        queried.chunks.get((last / QUERIES) as usize).is_some_and(|&chunk| self.read(chunk * QUERIES + last % QUERIES, 1, &mut [0; 2]))
    }

    fn ticks(&self, queried: &Queried) -> Option<Vec<u64>> {
        if !self.done(queried) {
            return None;
        }
        let mut pairs = [0u64; 2 * QUERIES as usize];
        let mut ticks = Vec::with_capacity(queried.used as usize);
        for (at, &chunk) in queried.chunks.iter().enumerate() {
            let count = queried.used.saturating_sub(at as u32 * QUERIES).min(QUERIES);
            if !self.read(chunk * QUERIES, count, &mut pairs) {
                return None;
            }
            ticks.extend(pairs[..2 * count as usize].chunks(2).map(|pair| pair[0]));
        }
        Some(ticks)
    }
}

impl Commands {
    fn emit(&self, list: u64) {
        if !self.origins.is_empty() {
            pengvin_probe::emit!(Commands { list, first: 0 }, &self.packed);
            pengvin_probe::emit!(Origins { list, first: 0 }, &self.origins);
        }
    }
}

pub struct QueryCopies {
    pub count: u64,
    groups: Vec<QueryGroup>,
    pub runs: Vec<QueryRun>,
}

impl QueryCopies {
    // A partial readback would expose unwritten staging memory. Replace the whole
    // batch's copies with the resets reserved while the lists were recorded.
    pub fn commands<T: Copy>(
        &self,
        cmds: &[T],
        mut tail: impl FnMut(&QueryGroup) -> Option<VkCommandBuffer>,
        info: impl Fn(VkCommandBuffer) -> T,
    ) -> (Vec<T>, bool) {
        let mut commands = Vec::with_capacity(cmds.len() + self.groups.len());
        let mut from = 0;
        for group in &self.groups {
            let Some(cmd) = tail(group) else {
                commands.clear();
                from = 0;
                for run in &self.runs {
                    commands.extend_from_slice(&cmds[from..=run.after]);
                    commands.extend(run.title.resets.iter().copied().map(&info));
                    from = run.after + 1;
                }
                commands.extend_from_slice(&cmds[from..]);
                return (commands, false);
            };
            commands.extend_from_slice(&cmds[from..group.before]);
            commands.push(info(cmd));
            from = group.before;
        }
        (commands, true)
    }
}

pub struct QueryRun {
    // The allocator can time out before the last submission completes.
    title: Arc<Title>,
    after: usize,
    recording: u64,
    offset: u64,
    count: u32,
    list: Option<u64>,
}

impl QueryRun {
    pub fn submitted(&mut self, recording: u64, list: u64, count: u32) -> bool {
        if self.recording != recording || self.count != count {
            return false;
        }
        self.list = Some(list);
        true
    }

    pub fn ticks(&self, size: u64) -> Option<(u64, usize, usize)> {
        let list = self.list?;
        if self.offset.checked_add(u64::from(self.count)).is_none_or(|end| end > size / 8) {
            pengvin_probe::count!("card: timestamp readback out of bounds", 1);
            return None;
        }
        Some((list, self.offset as usize, self.count as usize))
    }

    pub fn pixels(&self, list: u64, words: &[u64]) {
        for &index in &self.title.pixels {
            let at = self.count as usize + 2 * index as usize;
            if let Some(&[invocations, ready]) = words.get(at..at + 2)
                && ready != 0
            {
                counted(list, index, invocations);
            }
        }
    }
}

fn counted(list: u64, stamp: u32, count: u64) {
    pengvin_probe::emit!(CardCounts { list, index: stamp - 1, counted: Counted::PixelInvocations, count });
}

pub struct QueryGroup {
    before: usize,
    pool: VkQueryPool,
    pixels: VkQueryPool,
    ranges: Vec<QueryRange>,
}

#[derive(Debug, PartialEq)]
struct QueryRange {
    first: u32,
    count: u32,
    stamps: u64,
    pixels: Option<u64>,
}

impl QueryGroup {
    /// # Safety
    /// Record outside rendering on the submitting graphics or compute queue. The destination
    /// must hold all the batch's timestamps in coherent, host-visible memory.
    pub unsafe fn record(&self, ctx: &VkContext, cmd: VkCommandBuffer, buffer: ffi::VkBuffer) {
        for &QueryRange { first, count, stamps, pixels } in &self.ranges {
            unsafe {
                (ctx.dev.cmd_copy_query_pool_results)(
                    cmd, self.pool, first, count, buffer, stamps, 8,
                    VK_QUERY_RESULT_64_BIT | ffi::VK_QUERY_RESULT_WAIT_BIT,
                );
            }
            if let Some(pixels) = pixels {
                unsafe {
                    (ctx.dev.cmd_copy_query_pool_results)(
                        cmd, self.pixels, first, count, buffer, pixels, 16,
                        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT,
                    );
                    (ctx.dev.cmd_reset_query_pool)(cmd, self.pixels, first, count);
                }
            }
            // Reset orders the copy before the next write on this queue. Lane timelines
            // order executions on different queues, including their reset commands.
            unsafe { (ctx.dev.cmd_reset_query_pool)(cmd, self.pool, first, count) };
        }
        let memory = ffi::VkMemoryBarrier2 {
            sType: ffi::VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            pNext: std::ptr::null(),
            srcStageMask: ffi::VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
            srcAccessMask: ffi::VK_ACCESS_2_TRANSFER_WRITE_BIT,
            dstStageMask: ffi::VK_PIPELINE_STAGE_2_HOST_BIT,
            dstAccessMask: ffi::VK_ACCESS_2_HOST_READ_BIT,
        };
        let dependency = ffi::VkDependencyInfo {
            sType: ffi::VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            pNext: std::ptr::null(),
            dependencyFlags: 0,
            memoryBarrierCount: 1,
            pMemoryBarriers: &memory,
            bufferMemoryBarrierCount: 0,
            pBufferMemoryBarriers: std::ptr::null(),
            imageMemoryBarrierCount: 0,
            pImageMemoryBarriers: std::ptr::null(),
        };
        unsafe { (ctx.dev.cmd_pipeline_barrier2)(cmd, &dependency) };
    }
}

pub fn query_copies(cmds: impl ExactSizeIterator<Item = VkCommandBuffer>) -> Option<QueryCopies> {
    queries()?.1.copies(cmds)
}

fn queries() -> Option<(&'static Probe, &'static Queries)> {
    let probe = PROBE.get()?.as_ref()?;
    match &probe.stamper {
        Stamper::Queries(queries) => Some((probe, queries)),
        Stamper::Driver { .. } => None,
    }
}

fn draws(kind: Command) -> bool {
    matches!(
        kind,
        Command::Draw | Command::DrawIndexed | Command::DrawIndirect | Command::DrawIndexedIndirect | Command::Mesh | Command::MeshIndirect
    )
}

fn starting(cmd: VkCommandBuffer, kind: Command) {
    if let Some((_, queries)) = queries() {
        queries.starting(cmd, kind);
    }
}

fn stamped(cmd: VkCommandBuffer, kind: Command) {
    if let Some((_, queries)) = queries() {
        queries.drawn(cmd);
        queries.stamp(cmd, Some(kind));
    }
}

static BIND_PIPELINE: AtomicUsize = AtomicUsize::new(0);
static BIND_SHADERS: AtomicUsize = AtomicUsize::new(0);
static BEGIN_QUERY: AtomicUsize = AtomicUsize::new(0);
static END_QUERY: AtomicUsize = AtomicUsize::new(0);
static ALLOCATE: AtomicUsize = AtomicUsize::new(0);
static FREE: AtomicUsize = AtomicUsize::new(0);
static DESTROY_POOL: AtomicUsize = AtomicUsize::new(0);

// a pipeline unbinds its bind point's shader objects, and a shader object the pipeline, as PengVIn's RADV keeps them
unsafe extern "system" fn bind_pipeline(cmd: VkCommandBuffer, point: u32, pipeline: u64) {
    let real: unsafe extern "system" fn(VkCommandBuffer, u32, u64) = unsafe { std::mem::transmute(BIND_PIPELINE.load(Ordering::Acquire)) };
    unsafe { real(cmd, point, pipeline) };
    if let Some((_, queries)) = queries() {
        queries.bind(cmd, |bound| match point {
            VK_PIPELINE_BIND_POINT_GRAPHICS => bound.graphics = [pipeline, 0, 0, 0, 0, 0, 0, 0],
            VK_PIPELINE_BIND_POINT_COMPUTE => bound.compute = [pipeline, 0],
            _ => {}
        });
    }
}

unsafe extern "system" fn bind_shaders(cmd: VkCommandBuffer, count: u32, stages: *const u32, shaders: *const u64) {
    let real: unsafe extern "system" fn(VkCommandBuffer, u32, *const u32, *const u64) = unsafe { std::mem::transmute(BIND_SHADERS.load(Ordering::Acquire)) };
    unsafe { real(cmd, count, stages, shaders) };
    let Some((_, queries)) = queries() else {
        return;
    };
    if count == 0 || stages.is_null() {
        return;
    }
    let stages = unsafe { std::slice::from_raw_parts(stages, count as usize) };
    let shader = |at: usize| if shaders.is_null() { 0 } else { unsafe { *shaders.add(at) } };
    queries.bind(cmd, |bound| {
        for (at, &stage) in stages.iter().enumerate() {
            if stage == VK_SHADER_STAGE_COMPUTE_BIT {
                bound.compute = [0, shader(at)];
            } else if let Some(slot) = GRAPHICS_STAGES.iter().position(|&known| known == stage) {
                bound.graphics[0] = 0;
                bound.graphics[1 + slot] = shader(at);
            }
        }
    });
}

unsafe extern "system" fn begin_query(cmd: VkCommandBuffer, pool: VkQueryPool, query: u32, flags: u32) {
    let real: unsafe extern "system" fn(VkCommandBuffer, VkQueryPool, u32, u32) = unsafe { std::mem::transmute(BEGIN_QUERY.load(Ordering::Acquire)) };
    unsafe { real(cmd, pool, query, flags) };
    if let Some((_, queries)) = queries() {
        queries.asked(cmd, true);
    }
}

unsafe extern "system" fn end_query(cmd: VkCommandBuffer, pool: VkQueryPool, query: u32) {
    let real: unsafe extern "system" fn(VkCommandBuffer, VkQueryPool, u32) = unsafe { std::mem::transmute(END_QUERY.load(Ordering::Acquire)) };
    unsafe { real(cmd, pool, query) };
    if let Some((_, queries)) = queries() {
        queries.asked(cmd, false);
    }
}

fn track_allocated(pool: VkCommandPool, cmds: &[VkCommandBuffer]) {
    let mut pools = POOLS.lock().unwrap_or_else(|e| e.into_inner());
    pools.entry(pool).or_default().extend(cmds.iter().map(|&cmd| cmd as u64));
}

fn untrack_freed(pool: VkCommandPool, cmds: &[VkCommandBuffer], mut retire: impl FnMut(VkCommandBuffer)) {
    if let Some(held) = POOLS.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&pool) {
        held.retain(|cmd| !cmds.contains(&(*cmd as VkCommandBuffer)));
    }
    for &cmd in cmds {
        retire(cmd);
    }
}

fn untrack_destroyed_pool(pool: VkCommandPool, mut retire: impl FnMut(VkCommandBuffer)) {
    let held = POOLS.lock().unwrap_or_else(|e| e.into_inner()).remove(&pool);
    for cmd in held.into_iter().flatten() {
        retire(cmd as VkCommandBuffer);
    }
}

fn retire_reset_pool(pool: VkCommandPool, mut retire: impl FnMut(VkCommandBuffer)) {
    let held = POOLS.lock().unwrap_or_else(|e| e.into_inner()).get(&pool).cloned();
    for cmd in held.into_iter().flatten() {
        retire(cmd as VkCommandBuffer);
    }
}

unsafe extern "system" fn allocate(device: VkDevice, info: *const VkCommandBufferAllocateInfo, cmds: *mut VkCommandBuffer) -> i32 {
    let real: PFN_vkAllocateCommandBuffers = unsafe { std::mem::transmute(ALLOCATE.load(Ordering::Acquire)) };
    let made = unsafe { real(device, info, cmds) };
    if made == 0 && !info.is_null() && !cmds.is_null() {
        let info = unsafe { &*info };
        if info.commandBufferCount > 0 {
            let made = unsafe { std::slice::from_raw_parts(cmds, info.commandBufferCount as usize) };
            track_allocated(info.commandPool, made);
        }
    }
    made
}

unsafe extern "system" fn free(device: VkDevice, pool: VkCommandPool, count: u32, cmds: *const VkCommandBuffer) {
    if count > 0 && !cmds.is_null() {
        let cmds = unsafe { std::slice::from_raw_parts(cmds, count as usize) };
        untrack_freed(pool, cmds, |cmd| {
            if let Some((probe, queries)) = queries() {
                queries.forget(probe, cmd);
            }
        });
    }
    let real: PFN_vkFreeCommandBuffers = unsafe { std::mem::transmute(FREE.load(Ordering::Acquire)) };
    unsafe { real(device, pool, count, cmds) };
}

unsafe extern "system" fn destroy_pool(device: VkDevice, pool: VkCommandPool, allocator: *const std::ffi::c_void) {
    untrack_destroyed_pool(pool, |cmd| {
        if let Some((probe, queries)) = queries() {
            queries.forget(probe, cmd);
        }
    });
    let real: PFN_vkDestroyCommandPool = unsafe { std::mem::transmute(DESTROY_POOL.load(Ordering::Acquire)) };
    unsafe { real(device, pool, allocator) };
}

static RESET_CMD: AtomicUsize = AtomicUsize::new(0);
static RESET_POOL: AtomicUsize = AtomicUsize::new(0);

unsafe extern "system" fn reset_cmd(cmd: VkCommandBuffer, flags: u32) -> i32 {
    let real: PFN_vkResetCommandBuffer = unsafe { std::mem::transmute(RESET_CMD.load(Ordering::Acquire)) };
    let result = unsafe { real(cmd, flags) };
    if result == 0 && let Some((probe, queries)) = queries() {
        queries.forget(probe, cmd);
    }
    result
}

unsafe extern "system" fn reset_pool(device: VkDevice, pool: VkCommandPool, flags: u32) -> i32 {
    let real: PFN_vkResetCommandPool = unsafe { std::mem::transmute(RESET_POOL.load(Ordering::Acquire)) };
    let result = unsafe { real(device, pool, flags) };
    if result == 0 {
        retire_reset_pool(pool, |cmd| {
            if let Some((probe, queries)) = queries() {
                queries.forget(probe, cmd);
            }
        });
    }
    result
}

macro_rules! stamping {
    ($( $kind:ident: $name:literal ( $( $arg:ident: $ty:ty ),* ); )*) => {
        pub(crate) fn stamping(name: &str, target: usize) -> usize {
            let hooked: Option<(&AtomicUsize, usize)> = match name {
                "vkCmdBindPipeline" => Some((&BIND_PIPELINE, bind_pipeline as *const () as usize)),
                "vkCmdBindShadersEXT" => Some((&BIND_SHADERS, bind_shaders as *const () as usize)),
                "vkCmdBeginQuery" => Some((&BEGIN_QUERY, begin_query as *const () as usize)),
                "vkCmdEndQuery" => Some((&END_QUERY, end_query as *const () as usize)),
                "vkAllocateCommandBuffers" => Some((&ALLOCATE, allocate as *const () as usize)),
                "vkFreeCommandBuffers" => Some((&FREE, free as *const () as usize)),
                "vkResetCommandBuffer" => Some((&RESET_CMD, reset_cmd as *const () as usize)),
                "vkResetCommandPool" => Some((&RESET_POOL, reset_pool as *const () as usize)),
                "vkDestroyCommandPool" => Some((&DESTROY_POOL, destroy_pool as *const () as usize)),
                _ => None,
            };
            if let Some((real, hook)) = hooked {
                real.store(target, Ordering::Release);
                return hook;
            }
            $(
                if name == $name {
                    static REAL: AtomicUsize = AtomicUsize::new(0);
                    unsafe extern "system" fn thunk(cmd: VkCommandBuffer, $( $arg: $ty ),*) {
                        let real: unsafe extern "system" fn(cmd: VkCommandBuffer, $( $arg: $ty ),*) = unsafe { std::mem::transmute(REAL.load(Ordering::Acquire)) };
                        starting(cmd, Command::$kind);
                        unsafe { real(cmd, $( $arg ),*) };
                        stamped(cmd, Command::$kind);
                    }
                    REAL.store(target, Ordering::Release);
                    return thunk as *const () as usize;
                }
            )*
            target
        }
    };
}

stamping! {
    Draw: "vkCmdDraw" (a: u32, b: u32, c: u32, d: u32);
    DrawIndexed: "vkCmdDrawIndexed" (a: u32, b: u32, c: u32, d: i32, e: u32);
    DrawIndirect: "vkCmdDrawIndirect" (a: ffi::VkBuffer, b: ffi::VkDeviceSize, c: u32, d: u32);
    DrawIndirect: "vkCmdDrawIndirectCount" (a: ffi::VkBuffer, b: ffi::VkDeviceSize, c: ffi::VkBuffer, d: ffi::VkDeviceSize, e: u32, f: u32);
    DrawIndirect: "vkCmdDrawIndirectCountKHR" (a: ffi::VkBuffer, b: ffi::VkDeviceSize, c: ffi::VkBuffer, d: ffi::VkDeviceSize, e: u32, f: u32);
    DrawIndirect: "vkCmdDrawIndirect2KHR" (a: *const c_void);
    DrawIndirect: "vkCmdDrawIndirectCount2KHR" (a: *const c_void);
    DrawIndexedIndirect: "vkCmdDrawIndexedIndirect" (a: ffi::VkBuffer, b: ffi::VkDeviceSize, c: u32, d: u32);
    DrawIndexedIndirect: "vkCmdDrawIndexedIndirectCount" (a: ffi::VkBuffer, b: ffi::VkDeviceSize, c: ffi::VkBuffer, d: ffi::VkDeviceSize, e: u32, f: u32);
    DrawIndexedIndirect: "vkCmdDrawIndexedIndirectCountKHR" (a: ffi::VkBuffer, b: ffi::VkDeviceSize, c: ffi::VkBuffer, d: ffi::VkDeviceSize, e: u32, f: u32);
    DrawIndexedIndirect: "vkCmdDrawIndexedIndirect2KHR" (a: *const c_void);
    DrawIndexedIndirect: "vkCmdDrawIndexedIndirectCount2KHR" (a: *const c_void);
    Mesh: "vkCmdDrawMeshTasksEXT" (a: u32, b: u32, c: u32);
    Mesh: "vkCmdDrawMeshBatchPENGVIN" (a: u32, b: *const ffi::MeshBatchDraw, c: *const u32);
    Mesh: "vkCmdDrawMeshTablePENGVIN" (a: u32, b: *const u64, c: u32);
    MeshIndirect: "vkCmdDrawMeshTasksIndirectEXT" (a: ffi::VkBuffer, b: ffi::VkDeviceSize, c: u32, d: u32);
    MeshIndirect: "vkCmdDrawMeshTasksIndirectCountEXT" (a: ffi::VkBuffer, b: ffi::VkDeviceSize, c: ffi::VkBuffer, d: ffi::VkDeviceSize, e: u32, f: u32);
    MeshIndirect: "vkCmdDrawMeshTasksIndirect2EXT" (a: *const c_void);
    MeshIndirect: "vkCmdDrawMeshTasksIndirectCount2EXT" (a: *const c_void);
    Dispatch: "vkCmdDispatch" (a: u32, b: u32, c: u32);
    DispatchIndirect: "vkCmdDispatchIndirect" (a: ffi::VkBuffer, b: ffi::VkDeviceSize);
    DispatchIndirect: "vkCmdDispatchIndirect2KHR" (a: *const c_void);
    Generated: "vkCmdExecuteGeneratedCommandsEXT" (a: u32, b: *const c_void);
    BuildStructure: "vkCmdBuildAccelerationStructuresKHR" (a: u32, b: *const ffi::VkAccelerationStructureBuildGeometryInfoKHR, c: *const *const ffi::VkAccelerationStructureBuildRangeInfoKHR);
    CopyStructure: "vkCmdCopyAccelerationStructureKHR" (a: *const ffi::VkCopyAccelerationStructureInfoKHR);
    CopyBuffer: "vkCmdCopyBuffer" (a: ffi::VkBuffer, b: ffi::VkBuffer, c: u32, d: *const ffi::VkBufferCopy);
    CopyBuffer: "vkCmdCopyMemoryKHR" (a: *const c_void);
    CopyImage: "vkCmdCopyImage" (a: ffi::VkImage, b: ffi::VkImageLayout, c: ffi::VkImage, d: ffi::VkImageLayout, e: u32, f: *const c_void);
    CopyImage: "vkCmdCopyImage2" (a: *const ffi::VkCopyImageInfo2);
    CopyBufferImage: "vkCmdCopyBufferToImage" (a: ffi::VkBuffer, b: ffi::VkImage, c: ffi::VkImageLayout, d: u32, e: *const c_void);
    CopyBufferImage: "vkCmdCopyBufferToImage2" (a: *const ffi::VkCopyBufferToImageInfo2);
    CopyBufferImage: "vkCmdCopyMemoryToImageKHR" (a: *const c_void);
    CopyImageBuffer: "vkCmdCopyImageToBuffer" (a: ffi::VkImage, b: ffi::VkImageLayout, c: ffi::VkBuffer, d: u32, e: *const c_void);
    CopyImageBuffer: "vkCmdCopyImageToBuffer2" (a: *const ffi::VkCopyImageToBufferInfo2);
    CopyImageBuffer: "vkCmdCopyImageToMemoryKHR" (a: *const c_void);
    Fill: "vkCmdFillBuffer" (a: ffi::VkBuffer, b: ffi::VkDeviceSize, c: ffi::VkDeviceSize, d: u32);
    Fill: "vkCmdFillMemoryKHR" (a: *const c_void, b: u32, c: u32);
    Update: "vkCmdUpdateBuffer" (a: ffi::VkBuffer, b: ffi::VkDeviceSize, c: ffi::VkDeviceSize, d: *const c_void);
    Update: "vkCmdUpdateMemoryKHR" (a: *const c_void, b: u32, c: ffi::VkDeviceSize, d: *const c_void);
    ClearColor: "vkCmdClearColorImage" (a: ffi::VkImage, b: ffi::VkImageLayout, c: *const c_void, d: u32, e: *const ffi::VkImageSubresourceRange);
    ClearDepth: "vkCmdClearDepthStencilImage" (a: ffi::VkImage, b: ffi::VkImageLayout, c: *const c_void, d: u32, e: *const ffi::VkImageSubresourceRange);
    ClearAttachments: "vkCmdClearAttachments" (a: u32, b: *const ffi::VkClearAttachment, c: u32, d: *const ffi::VkClearRect);
    Resolve: "vkCmdResolveImage" (a: ffi::VkImage, b: ffi::VkImageLayout, c: ffi::VkImage, d: ffi::VkImageLayout, e: u32, f: *const c_void);
    Blit: "vkCmdBlitImage2" (a: *const ffi::VkBlitImageInfo2);
    Barrier: "vkCmdPipelineBarrier2" (a: *const ffi::VkDependencyInfo);
    Barrier: "vkCmdPipelineBarrier2KHR" (a: *const ffi::VkDependencyInfo);
}
