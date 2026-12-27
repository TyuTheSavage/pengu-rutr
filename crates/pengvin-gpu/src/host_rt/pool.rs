use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};
use pengvin_probe::Mutex;

use crate::host_rt::types::{hash_u64, remap_table_cap_for};
use crate::host_rt::kernels::{REMAP_PROBES, REMAP_ROW_LEFT, REMAP_STATS_WORDS, RemapStats};
use crate::vk::context::{VkBufferAlloc, VkContext};
use crate::vk::ffi::*;

pub const RETIRE_LAG_SUBS: u64 = 128;

const AS_SLAB_BYTES: u64 = 16 << 20;
const AS_ALIGN: u64 = 256;
const AS_SPARE_BYTES: u64 = 3 * AS_SLAB_BYTES;
const AS_SPARE_TIME: Duration = Duration::from_millis(250);

const SCRATCH_CHUNK_BYTES: u64 = 8 << 20;
const STAGING_CHUNK_BYTES: u64 = 8 << 20;
const COMPACTED_CHUNK_BYTES: u64 = 64 << 10;
const RING_MIN_SPARES: usize = 2;
const RING_KEEP: Duration = Duration::from_secs(10);
const RING_KEEP_PRESSED: Duration = Duration::from_secs(1);
const RING_TRIM_EVERY: Duration = Duration::from_millis(250);

pub const QUERY_SLAB_CAP: u32 = 256;
const QUERY_RING_MAX_IDLE: usize = 2;

#[track_caller]
fn on_card_or_system(
    ctx: &'static VkContext,
    on_card: Result<VkBufferAlloc, crate::vk::VkError>,
    size: u64,
    usage: VkFlags,
    label: &str,
) -> Result<(VkBufferAlloc, bool), String> {
    let dev_err = match on_card {
        Ok(buf) => return Ok((buf, true)),
        Err(dev_err) => dev_err,
    };
    tracing::warn!(
        label,
        size,
        err = %dev_err,
        "host_rt: device-local allocation failed; falling back to system memory"
    );
    ctx.create_buffer(size, usage, 0, true)
        .map(|buf| (buf, false))
        .map_err(|sys_err| format!("{label} ({size}B): dev={dev_err}, sys={sys_err}"))
}

struct AsSlab {
    id: u64,
    buf: VkBufferAlloc,
    free: Vec<(u64, u64)>,
    used_bytes: u64,
    /// Card-pool slab that fell back to system memory under VRAM pressure.
    spilled: bool,
}

struct AsSlabPoolInner {
    ctx: &'static VkContext,
    usage: VkFlags,
    /// Slabs in system memory instead of the card's: where pooled structures wait while ray tracing is off.
    ram: bool,
    next_id: u64,
    slabs: Vec<AsSlab>,
    large: VecDeque<(Instant, VkBufferAlloc)>,
    total_slab_bytes: u64,
}

enum AsBacking {
    /// In place in the title's identity-mapped host buffer: dropping destroys only the `VkAccelerationStructureKHR` handle.
    InPlace,
    Block { _held: Arc<crate::host_rt::blocks::BlockBuf> },
    Slab {
        ram: bool,
        pool: Arc<Mutex<AsSlabPoolInner>>,
        slab_id: u64,
        buffer: VkBuffer,
        offset: u64,
        size: u64,
    },
    Dedicated {
        ram: bool,
        spilled: bool,
        pool: Arc<Mutex<AsSlabPoolInner>>,
        buf: Option<VkBufferAlloc>,
    },
}

impl AsBacking {
    fn in_ram(&self) -> Option<bool> {
        match self {
            Self::InPlace | Self::Block { .. } => None,
            Self::Slab { ram, .. } | Self::Dedicated { ram, .. } => Some(*ram),
        }
    }

    fn buffer_and_offset(&self) -> (VkBuffer, u64) {
        match self {
            Self::InPlace | Self::Block { .. } => (VK_NULL_HANDLE, 0),
            Self::Slab { buffer, offset, .. } => (*buffer, *offset),
            Self::Dedicated { buf, .. } => (buf.as_ref().unwrap().buffer, 0),
        }
    }
}

impl Drop for AsBacking {
    fn drop(&mut self) {
        match self {
            Self::InPlace | Self::Block { .. } => {}
            Self::Slab {
                pool,
                slab_id,
                offset,
                size,
                ..
            } => {
                let mut inner = pool.lock().unwrap_or_else(|e| e.into_inner());
                let gone = inner.free_slice(*slab_id, *offset, *size);
                drop(inner);
                drop(gone);
            }
            Self::Dedicated { pool, buf, spilled, .. } => {
                let Some(buf) = buf.take() else {
                    return;
                };
                if *spilled || buf.size > AS_SPARE_BYTES {
                    return;
                }
                let mut inner = pool.lock().unwrap_or_else(|e| e.into_inner());
                inner.large.push_back((Instant::now(), buf));
                let mut total = inner.large.iter().map(|(_, b)| b.size).sum::<u64>();
                let mut gone = Vec::new();
                while total > AS_SPARE_BYTES {
                    let (_, old) = inner.large.pop_front().unwrap();
                    total -= old.size;
                    gone.push(old);
                }
                drop(inner);
                drop(gone);
            }
        }
    }
}

impl AsSlabPoolInner {
    #[track_caller]
    fn create(ctx: &'static VkContext, usage: VkFlags, ram: bool, size: u64, label: &str) -> Result<(VkBufferAlloc, bool), String> {
        if !ram {
            let on_card = ctx.create_buffer(size, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true);
            return on_card_or_system(ctx, on_card, size, usage, label).map(|(buf, on_card)| (buf, !on_card));
        }
        ctx.create_buffer(size, usage, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true)
            .map(|buf| (buf, false))
            .map_err(|e| format!("{label} in RAM ({size}B): {e}"))
    }

    fn alloc_slice(pool_arc: &Arc<Mutex<Self>>, alloc_size: u64) -> Result<AsBacking, String> {
        let alloc_size = alloc_size.max(AS_ALIGN).next_multiple_of(AS_ALIGN);
        let mut inner = pool_arc.lock().unwrap_or_else(|e| e.into_inner());
        let (ctx, usage, ram) = (inner.ctx, inner.usage, inner.ram);
        if alloc_size > AS_SLAB_BYTES {
            let best = inner
                .large
                .iter()
                .enumerate()
                .filter(|(_, (_, b))| b.size >= alloc_size)
                .min_by_key(|(_, (_, b))| b.size)
                .map(|(i, _)| i);
            let spare = best.and_then(|i| inner.large.remove(i));
            drop(inner);
            let (buf, spilled) = match spare {
                Some((_, buf)) => {
                    pengvin_probe::tally!("ray tracing: large structure bytes reused", alloc_size);
                    (buf, false)
                }
                None => {
                    let (made, spilled) = Self::create(ctx, usage, ram, alloc_size, "host_rt dedicated AS")?;
                    pengvin_probe::tally!(
                        "ray tracing: large structure bytes allocated",
                        alloc_size
                    );
                    (made, spilled)
                }
            };
            return Ok(AsBacking::Dedicated {
                ram,
                spilled,
                pool: Arc::clone(pool_arc),
                buf: Some(buf),
            });
        }

        let mut best: Option<(usize, usize, bool, u64, u64)> = None;
        for (si, slab) in inner.slabs.iter().enumerate() {
            for (fi, &(_, len)) in slab.free.iter().enumerate() {
                if len >= alloc_size {
                    let better = match best {
                        None => true,
                        Some((_, _, best_spilled, best_len, best_used)) => {
                            (!slab.spilled && best_spilled)
                                || (slab.spilled == best_spilled
                                    && (len < best_len || (len == best_len && slab.used_bytes > best_used)))
                        }
                    };
                    if better {
                        best = Some((si, fi, slab.spilled, len, slab.used_bytes));
                    }
                }
            }
        }
        if let Some((si, fi, _, _, _)) = best {
            let slab = &mut inner.slabs[si];
            let (off, len) = slab.free[fi];
            if len == alloc_size {
                slab.free.remove(fi);
            } else {
                slab.free[fi] = (off + alloc_size, len - alloc_size);
            }
            slab.used_bytes += alloc_size;
            return Ok(AsBacking::Slab {
                ram,
                pool: Arc::clone(pool_arc),
                slab_id: slab.id,
                buffer: slab.buf.buffer,
                offset: off,
                size: alloc_size,
            });
        }

        drop(inner);
        let (buf, spilled) = Self::create(ctx, usage, ram, AS_SLAB_BYTES, "host_rt AS slab")?;
        let mut inner = pool_arc.lock().unwrap_or_else(|e| e.into_inner());
        let id = inner.next_id;
        inner.next_id += 1;
        let buffer = buf.buffer;
        let rem = buf.size.saturating_sub(alloc_size);
        let free = if rem > 0 {
            vec![(alloc_size, rem)]
        } else {
            Vec::new()
        };
        inner.total_slab_bytes = inner.total_slab_bytes.saturating_add(buf.size);
        inner.slabs.push(AsSlab {
            id,
            buf,
            free,
            used_bytes: alloc_size,
            spilled,
        });
        Ok(AsBacking::Slab {
            ram,
            pool: Arc::clone(pool_arc),
            slab_id: id,
            buffer,
            offset: 0,
            size: alloc_size,
        })
    }

    fn free_slice(&mut self, slab_id: u64, offset: u64, size: u64) -> Option<VkBufferAlloc> {
        let si = self.slabs.iter().position(|s| s.id == slab_id)?;
        let slab = &mut self.slabs[si];
        slab.used_bytes = slab.used_bytes.saturating_sub(size);

        let pos = slab.free.partition_point(|&(off, _)| off < offset);
        let new_off = offset;
        let mut new_len = size;
        let merge_right = pos < slab.free.len() && new_off + new_len == slab.free[pos].0;
        let merge_left = pos > 0 && slab.free[pos - 1].0 + slab.free[pos - 1].1 == new_off;
        match (merge_left, merge_right) {
            (true, true) => {
                let right_len = slab.free.remove(pos).1;
                slab.free[pos - 1].1 += new_len + right_len;
            }
            (true, false) => {
                slab.free[pos - 1].1 += new_len;
            }
            (false, true) => {
                new_len += slab.free[pos].1;
                slab.free[pos] = (new_off, new_len);
            }
            (false, false) => {
                slab.free.insert(pos, (new_off, new_len));
            }
        }

        if slab.used_bytes == 0 {
            let spilled = slab.spilled;
            let empty_count = self.slabs.iter().filter(|s| !s.spilled && s.used_bytes == 0).count();
            if spilled || empty_count > 1 {
                let dead = self.slabs.swap_remove(si);
                self.total_slab_bytes = self.total_slab_bytes.saturating_sub(dead.buf.size);
                return Some(dead.buf);
            }
        }
        None
    }
}

#[derive(Clone)]
pub struct AsSlabPool(Arc<Mutex<AsSlabPoolInner>>);

pub(super) struct Slice {
    pub(super) va: u64,
    _backing: AsBacking,
}

impl AsSlabPool {
    pub fn new(ctx: &'static VkContext) -> Self {
        Self::on(ctx, false, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR)
    }

    /// A pool of what builds read.
    pub(super) fn of_inputs(ctx: &'static VkContext) -> Self {
        Self::on(ctx, false, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR)
    }

    /// A pool whose slabs are in system memory.
    pub fn in_ram(ctx: &'static VkContext) -> Self {
        Self::on(ctx, true, VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR)
    }

    fn on(ctx: &'static VkContext, ram: bool, usage: VkFlags) -> Self {
        Self(Arc::new(Mutex::new(AsSlabPoolInner {
            ctx,
            usage,
            ram,
            next_id: 1,
            slabs: Vec::new(),
            large: VecDeque::new(),
            total_slab_bytes: 0,
        })))
    }

    pub(super) fn take(&self, bytes: u64) -> Result<Slice, String> {
        let backing = AsSlabPoolInner::alloc_slice(&self.0, bytes)?;
        let va = match &backing {
            AsBacking::Slab { slab_id, offset, .. } => {
                let inner = self.0.lock().unwrap_or_else(|e| e.into_inner());
                inner.slabs.iter().find(|slab| slab.id == *slab_id).map(|slab| slab.buf.device_address + offset)
            }
            AsBacking::Dedicated { buf, .. } => buf.as_ref().map(|buf| buf.device_address),
            AsBacking::InPlace | AsBacking::Block { .. } => None,
        };
        Ok(Slice { va: va.ok_or("a slice of no slab")?, _backing: backing })
    }

    pub(super) fn trim(&self) {
        let Ok(mut inner) = self.0.try_lock() else {
            return;
        };
        if inner.large.is_empty() {
            return;
        }
        let now = Instant::now();
        let mut gone = Vec::new();
        while inner
            .large
            .front()
            .is_some_and(|(since, _)| now.duration_since(*since) >= AS_SPARE_TIME)
        {
            gone.push(inner.large.pop_front().unwrap().1);
        }
        drop(inner);
        if !gone.is_empty() {
            crate::d3d12x::sync::retire_submitted(gone);
        }
    }

    pub fn stats(&self) -> (usize, u64) {
        let inner = self.0.lock().unwrap_or_else(|e| e.into_inner());
        (inner.slabs.len(), inner.total_slab_bytes)
    }
}

/// `Drop` destroys `handle` BEFORE returning `_backing` to the pool (if pooled).
pub struct OwnedAs {
    pub(super) layout: super::UpdateLayout,
    ctx: &'static VkContext,
    pub handle: VkAccelerationStructureKHR,
    pub bda: u64,
    pub size: u64,
    _backing: AsBacking,
    _hud_usage: Option<crate::d3d12x::usage::Charge>,
    pub(crate) reach: std::sync::atomic::AtomicU8,
    /// Bytes of the title's memory a pooled structure stands for, 0 where unknown.
    pub(super) title_bytes: u64,
    /// For a top tree in the pool, what it names.
    pub(super) named: Option<Arc<super::remap::Named>>,
    /// More than one title address names it, so an update must not change it.
    pub(super) shared: std::sync::atomic::AtomicBool,
    pub(super) living: Option<crate::d3d12x::rq_null_tlas::LivingTop>,
}

impl OwnedAs {
    pub fn is_in_place(&self) -> bool {
        matches!(self._backing, AsBacking::InPlace | AsBacking::Block { .. })
    }

    /// For a pooled structure, whether it sits in system memory; `None` for one in the title's memory.
    pub fn in_ram(&self) -> Option<bool> {
        self._backing.in_ram()
    }
}

impl Drop for OwnedAs {
    fn drop(&mut self) {
        // Before `_backing` goes: a new tree in its place would be listed at the same address.
        self.living = None;
        if self.handle != VK_NULL_HANDLE
            && let Some(destroy) = self.ctx.dev.destroy_acceleration_structure_khr
        {
            unsafe { destroy(self.ctx.device, self.handle, std::ptr::null()) };
            self.handle = VK_NULL_HANDLE;
        }
        // `_backing` drops automatically AFTER `destroy_acceleration_structure_khr`.
    }
}

// SAFETY: Lifetime governed by `sync::hold` and deferred retirement.
unsafe impl Send for OwnedAs {}
unsafe impl Sync for OwnedAs {}

pub fn create_as_in_place(
    ctx: &'static VkContext,
    buffer: VkBuffer,
    offset: u64,
    as_type: u32,
    size: u64,
) -> Result<OwnedAs, String> {
    create_as_on(ctx, as_type, size, |_| Ok((buffer, offset, AsBacking::InPlace)))
}

pub(crate) fn create_as_in_block(
    ctx: &'static VkContext,
    block: &Arc<crate::host_rt::blocks::BlockBuf>,
    offset: u64,
    as_type: u32,
    size: u64,
) -> Result<OwnedAs, String> {
    create_as_on(ctx, as_type, size, |_| Ok((block.buffer, offset, AsBacking::Block { _held: Arc::clone(block) })))
}

pub fn create_as_in_pool(
    ctx: &'static VkContext,
    pool: &AsSlabPool,
    as_type: u32,
    size: u64,
) -> Result<OwnedAs, String> {
    create_as_on(ctx, as_type, size, |alloc_size| {
        let backing = AsSlabPoolInner::alloc_slice(&pool.0, alloc_size)?;
        let (buffer, offset) = backing.buffer_and_offset();
        Ok((buffer, offset, backing))
    })
}

fn create_as_on(
    ctx: &'static VkContext,
    as_type: u32,
    size: u64,
    place: impl FnOnce(u64) -> Result<(VkBuffer, u64, AsBacking), String>,
) -> Result<OwnedAs, String> {
    let create_as = ctx
        .dev
        .create_acceleration_structure_khr
        .ok_or("missing vkCreateAccelerationStructureKHR")?;
    let get_addr = ctx
        .dev
        .get_acceleration_structure_device_address_khr
        .ok_or("missing vkGetAccelerationStructureDeviceAddressKHR")?;

    let alloc_size = size.max(AS_ALIGN).next_multiple_of(AS_ALIGN);
    let (buffer, offset, backing) = place(alloc_size)?;
    let pooled = backing.in_ram();
    let info = VkAccelerationStructureCreateInfoKHR {
        sType: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
        pNext: std::ptr::null(),
        createFlags: 0,
        buffer,
        offset,
        size: alloc_size,
        r#type: as_type,
        deviceAddress: 0,
    };
    let mut handle = VK_NULL_HANDLE;
    let res = unsafe { create_as(ctx.device, &info, std::ptr::null(), &mut handle) };
    if res != VK_SUCCESS || handle == VK_NULL_HANDLE {
        let at = if pooled.is_none() { "(in-place)" } else { "" };
        return Err(format!("vkCreateAccelerationStructureKHR{at} failed ({res})"));
    }
    let addr_info = VkAccelerationStructureDeviceAddressInfoKHR {
        sType: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
        pNext: std::ptr::null(),
        accelerationStructure: handle,
    };
    let bda = unsafe { get_addr(ctx.device, &addr_info) };
    Ok(OwnedAs {
        layout: super::UpdateLayout::Fixed,
        ctx,
        handle,
        bda,
        size: alloc_size,
        _backing: backing,
        reach: std::sync::atomic::AtomicU8::new(0),
        title_bytes: 0,
        named: None,
        shared: std::sync::atomic::AtomicBool::new(false),
        living: None,
        _hud_usage: (pooled == Some(false)).then(|| crate::d3d12x::usage::Charge::acceleration_structure(alloc_size)),
    })
}

struct Chunk {
    buf: Arc<VkBufferAlloc>,
    reusable: bool,
    since: Instant,
}

impl Chunk {
    fn free(&mut self) -> bool {
        Arc::get_mut(&mut self.buf).is_some()
    }

    fn bytes(&self) -> u64 {
        self.buf.size
    }
}

#[derive(Default, Debug, Clone, Copy)]
pub struct RingStats {
    pub made: u64,
    pub reused: u64,
    pub given_back: u64,
    pub off_card: u64,
    pub bytes: u64,
    pub peak_bytes: u64,
}

pub struct DeviceRing {
    ctx: &'static VkContext,
    usage: VkFlags,
    chunk_bytes: u64,
    upload: bool,
    label: &'static str,
    current: Option<Chunk>,
    offset: u64,
    spares: Vec<Chunk>,
    trimmed: Option<Instant>,
    stats: RingStats,
}

impl DeviceRing {
    pub fn new(
        ctx: &'static VkContext,
        usage: VkFlags,
        chunk_bytes: u64,
        label: &'static str,
    ) -> Self {
        Self {
            ctx,
            usage,
            chunk_bytes,
            upload: false,
            label,
            current: None,
            offset: 0,
            spares: Vec::new(),
            trimmed: None,
            stats: RingStats::default(),
        }
    }

    pub(super) fn decode_tables(ctx: &'static VkContext) -> Self {
        let mut ring = Self::new(ctx, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 256 << 10, "host_rt decode tables");
        ring.upload = true;
        ring
    }

    pub(super) fn alloc_pinned(&mut self, bytes: u64, pinned: &mut PinnedResources) -> Result<u64, String> {
        let (va, buf) = self.reserve(bytes, 16)?;
        pinned.push_buf(Arc::clone(buf));
        Ok(va)
    }

    pub fn alloc(&mut self, bytes: u64, align: u64) -> Result<(u64, Arc<VkBufferAlloc>), String> {
        let (va, buf) = self.reserve(bytes, align)?;
        Ok((va, Arc::clone(buf)))
    }

    fn reserve(&mut self, bytes: u64, align: u64) -> Result<(u64, &Arc<VkBufferAlloc>), String> {
        let align = align.max(16);
        let bytes = bytes.max(16);
        let aligned = self.offset.next_multiple_of(align);
        let offset = if self.current.as_ref().is_some_and(|cur| aligned.saturating_add(bytes) <= cur.bytes()) {
            aligned
        } else {
            self.grow(bytes)?;
            0
        };
        self.offset = offset + bytes;
        let buf = &self.current.as_ref().unwrap().buf;
        Ok((buf.device_address + offset, buf))
    }

    fn grow(&mut self, bytes: u64) -> Result<(), String> {
        let need = bytes
            .checked_next_multiple_of(self.chunk_bytes)
            .ok_or_else(|| format!("{}: {bytes}B does not fit a chunk", self.label))?;
        let next = match self.take_free(need) {
            Some(chunk) => {
                self.stats.reused += 1;
                chunk
            }
            None => self.make(need)?,
        };
        if let Some(prev) = self.current.replace(next) {
            self.put_back(prev);
        }
        Ok(())
    }

    pub(super) fn buffers(&self) -> impl Iterator<Item = (&'static str, &VkBufferAlloc)> {
        self.current.iter().chain(&self.spares).map(|chunk| (self.label, chunk.buf.as_ref()))
    }

    pub fn stats(&self) -> RingStats {
        self.stats
    }

    pub fn chunk_bytes(&self) -> u64 {
        self.chunk_bytes
    }

    pub fn trim(&mut self, pressed: bool) {
        if self.spares.len() <= RING_MIN_SPARES && self.spares.iter().all(|c| c.bytes() == self.chunk_bytes) {
            return;
        }
        let now = Instant::now();
        if self.trimmed.is_some_and(|at| now.duration_since(at) < RING_TRIM_EVERY) {
            return;
        }
        self.trimmed = Some(now);
        let keep = if pressed { RING_KEEP_PRESSED } else { RING_KEEP };
        self.spares.sort_unstable_by_key(|c| std::cmp::Reverse(c.since));
        let mut floor = 0;
        let mut gone = Vec::new();
        gone.extend(self.spares.extract_if(.., |chunk| {
            if !chunk.free() {
                return false;
            }
            if chunk.bytes() == self.chunk_bytes && floor < RING_MIN_SPARES {
                floor += 1;
                return false;
            }
            now.duration_since(chunk.since) >= keep
        }).map(|chunk| chunk.buf));
        self.gave_back(gone.iter().map(|b| b.size).sum(), gone.len());
        if !gone.is_empty() {
            crate::d3d12x::sync::retire_submitted(gone);
        }
    }

    fn take_free(&mut self, need: u64) -> Option<Chunk> {
        let mut best: Option<usize> = None;
        for i in 0..self.spares.len() {
            if self.spares[i].bytes() < need || !self.spares[i].free() {
                continue;
            }
            let better = best.is_none_or(|b| {
                let (c, b) = (&self.spares[i], &self.spares[b]);
                (c.bytes(), std::cmp::Reverse(c.since)) < (b.bytes(), std::cmp::Reverse(b.since))
            });
            if better {
                best = Some(i);
            }
        }
        best.map(|i| self.spares.swap_remove(i))
    }

    fn put_back(&mut self, mut chunk: Chunk) {
        if chunk.reusable {
            chunk.since = Instant::now();
            self.spares.push(chunk);
        } else {
            self.gave_back(chunk.bytes(), 1);
            crate::d3d12x::sync::retire_submitted(chunk.buf);
        }
    }

    fn gave_back(&mut self, bytes: u64, n: usize) {
        self.stats.given_back += n as u64;
        self.stats.bytes = self.stats.bytes.saturating_sub(bytes);
    }

    fn drop_free(&mut self) -> usize {
        let before = self.spares.len();
        let mut freed = 0;
        self.spares.retain_mut(|c| {
            let go = c.free();
            if go {
                freed += c.bytes();
            }
            !go
        });
        let n = before - self.spares.len();
        self.gave_back(freed, n);
        n
    }

    fn make(&mut self, need: u64) -> Result<Chunk, String> {
        let allocate = |ring: &Self| {
            if ring.upload {
                ring.ctx.create_fed_buffer(need, ring.usage, true)
            } else {
                ring.ctx.create_buffer(need, ring.usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true)
            }
        };
        let made = match allocate(self) {
            Err(_) if self.drop_free() > 0 => allocate(self),
            made => made,
        };
        let (alloc, reusable) = match made {
            Err(err) if self.upload => return Err(format!("{} ({need}B): {err}", self.label)),
            made => on_card_or_system(self.ctx, made, need, self.usage, self.label)?,
        };
        self.stats.off_card += u64::from(!reusable);
        self.stats.made += 1;
        self.stats.bytes += alloc.size;
        self.stats.peak_bytes = self.stats.peak_bytes.max(self.stats.bytes);
        Ok(Chunk { buf: Arc::new(alloc), reusable, since: Instant::now() })
    }
}

#[derive(Clone)]
pub struct CompactedSizeSlot {
    pub buf: Arc<VkBufferAlloc>,
    pub offset: u64,
}

impl CompactedSizeSlot {
    /// Reads the GPU-written 64-bit compacted size from coherent host memory (0 if not ready).
    pub fn read_size(&self) -> u64 {
        if self.buf.mapped.is_null() || self.offset + 8 > self.buf.size {
            return 0;
        }
        unsafe {
            std::ptr::read_volatile(
                self.buf
                .mapped
                    .add(self.offset as usize)
                    .cast::<u64>(),
            )
        }
    }

    pub fn read_bytes<const N: usize>(&self, at: u64) -> Option<[u8; N]> {
        let start = self.offset + at;
        if self.buf.mapped.is_null() || start + N as u64 > self.buf.size {
            return None;
        }
        let mut out = [0u8; N];
        unsafe { std::ptr::copy_nonoverlapping(self.buf.mapped.add(start as usize), out.as_mut_ptr(), N) };
        Some(out)
    }
}

pub struct CompactedSizeRing {
    ctx: &'static VkContext,
    current: Option<Arc<VkBufferAlloc>>,
    offset: u64,
}

impl CompactedSizeRing {
    pub fn new(ctx: &'static VkContext) -> Self {
        Self {
            ctx,
            current: None,
            offset: 0,
        }
    }

    pub fn alloc_batch(
        &mut self,
        count: usize,
    ) -> Result<(Arc<VkBufferAlloc>, u64, Option<Arc<VkBufferAlloc>>), String> {
        let bytes = (count as u64)
            .checked_mul(8)
            .filter(|&b| b > 0)
            .ok_or_else(|| format!("invalid compacted-size batch count {count}"))?;
        let aligned = self.offset.next_multiple_of(8);
        if let Some(cur) = &self.current
            && aligned.saturating_add(bytes) <= cur.size
        {
            unsafe {
                std::ptr::write_bytes(cur.mapped.add(aligned as usize), 0, bytes as usize);
            }
            self.offset = aligned + bytes;
            return Ok((Arc::clone(cur), aligned, None));
        }

        let chunk_size = COMPACTED_CHUNK_BYTES.max(bytes);
        let alloc = self
            .ctx
            .create_buffer(
                chunk_size,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                    | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                    | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                true,
            )
            .map_err(|e| format!("host_rt compacted-size ring: {e}"))?;
        unsafe { std::ptr::write_bytes(alloc.mapped, 0, alloc.size as usize) };
        let next = Arc::new(alloc);
        let retired = self.current.replace(Arc::clone(&next));
        self.offset = bytes;
        Ok((next, 0, retired))
    }
}

const REMAP_TAIL_BYTES: u64 = (REMAP_STATS_WORDS * 4) as u64;
const REMAP_TAILS: u64 = 8;

#[derive(Default)]
struct UploadedRows {
    source: Option<Arc<()>>,
    version: u64,
}

#[derive(Default)]
pub(crate) struct RowUpdates {
    source: Arc<()>,
    version: u64,
    full: u64,
    groups: Vec<u64>,
}

impl RowUpdates {
    const ROWS: usize = 16;

    pub(super) fn reset(&mut self, rows: usize) {
        self.version += 1;
        self.full = self.version;
        self.groups.resize(rows.div_ceil(Self::ROWS), 0);
    }

    pub(super) fn touch(&mut self, at: usize) {
        self.version += 1;
        self.groups[at / Self::ROWS] = self.version;
    }

    fn upload(
        &self,
        last: &mut UploadedRows,
        slots: &[[u64; 2]],
        mut copy: impl FnMut(usize, &[[u64; 2]]),
    ) {
        if last
            .source
            .as_ref()
            .is_none_or(|src| !Arc::ptr_eq(src, &self.source))
        {
            copy(0, slots);
            last.source = Some(Arc::clone(&self.source));
        } else if last.version == self.version {
            return;
        } else if last.version < self.full
            || self.version - last.version >= self.groups.len() as u64 / 8
        {
            copy(0, slots);
        } else {
            let mut i = 0;
            while i < self.groups.len() {
                if self.groups[i] <= last.version {
                    i += 1;
                    continue;
                }
                let begin = i * Self::ROWS;
                i += 1;
                while i < self.groups.len() && self.groups[i] > last.version {
                    i += 1;
                }
                copy(begin, &slots[begin..slots.len().min(i * Self::ROWS)]);
            }
        }
        last.version = self.version;
    }
}

#[derive(Clone)]
pub struct RemapTableBuf {
    uploaded: Arc<Mutex<UploadedRows>>,
    rows: Arc<VkBufferAlloc>,
    counts: Arc<VkBufferAlloc>,
    on_card: bool,
    pub cap: u32,
    stats_offset: u64,
}

impl RemapTableBuf {
    pub fn create(ctx: &'static VkContext, blas_count: usize, on_card: bool) -> Result<Self, String> {
        let cap = remap_table_cap_for(blas_count);
        let bytes = u64::from(cap) * 16;
        let told = |e| format!("host_rt BLAS address table ({bytes}B): {e}");
        let host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let card = on_card
            .then(|| ctx.create_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true).ok())
            .flatten()
            .filter(|rows| !rows.mapped.is_null());
        let on_card = card.is_some();
        let rows = match card {
            Some(rows) => rows,
            None => ctx.create_fed_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false).map_err(told)?,
        };
        let counts = ctx
            .create_buffer(REMAP_TAILS * REMAP_TAIL_BYTES, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host, true)
            .map_err(told)?;
        unsafe {
            std::ptr::write_bytes(rows.mapped, 0, bytes as usize);
            std::ptr::write_bytes(counts.mapped, 0, counts.size as usize);
        }
        Ok(Self {
            rows: Arc::new(rows),
            counts: Arc::new(counts),
            on_card,
            cap,
            stats_offset: 0,
            uploaded: Default::default(),
        })
    }

    pub(super) fn on_card(&self) -> bool {
        self.on_card
    }

    pub(super) fn next_tail(&self, blas_count: usize) -> Option<Self> {
        let stats_offset = self.stats_offset + REMAP_TAIL_BYTES;
        (self.cap == remap_table_cap_for(blas_count)
            && stats_offset < REMAP_TAILS * REMAP_TAIL_BYTES)
            .then(|| Self {
                stats_offset,
                ..self.clone()
            })
    }

    fn owns_rows(&self) -> bool {
        self.stats_offset == 0
    }

    pub(super) fn pin(&self, pinned: &mut PinnedResources) {
        pinned.push_buf(Arc::clone(&self.rows));
        pinned.push_buf(Arc::clone(&self.counts));
    }

    /// Streams a pre-hashed table into the mapped buffer and zeroes the stats tail; never reads the mapped (WC) memory.
    pub(super) fn write_hashed(&self, slots: &[[u64; 2]], updates: &RowUpdates) {
        let mapped = self.rows.mapped;
        if mapped.is_null() || self.counts.mapped.is_null() {
            return;
        }
        assert_eq!(slots.len(), self.cap as usize);
        if self.owns_rows() {
            let mut last = self.uploaded.lock().unwrap_or_else(|e| e.into_inner());
            updates.upload(&mut last, slots, |at, rows| unsafe {
                std::ptr::copy_nonoverlapping(
                    rows.as_ptr().cast::<u8>(),
                    mapped.add(at * 16),
                    std::mem::size_of_val(rows),
                );
            });
        }
        unsafe {
            std::ptr::write_bytes(self.counts.mapped.add(self.stats_offset as usize), 0, REMAP_STATS_WORDS * 4);
        }
    }

    pub fn alone(&self) -> bool {
        [&self.rows, &self.counts].into_iter().all(|buf| Arc::strong_count(buf) == 1 && Arc::weak_count(buf) == 0)
    }

    pub fn table_va(&self) -> u64 {
        self.rows.device_address
    }

    pub fn stats_va(&self) -> u64 {
        self.counts.device_address + self.stats_offset
    }

    /// The stats tail as the card left it; meaningful only once every command buffer that ran the instance pass over it has finished.
    pub fn read_stats(&self) -> RemapStats {
        if self.counts.mapped.is_null() {
            return RemapStats::default();
        }
        let mut words = [0u32; REMAP_STATS_WORDS];
        unsafe {
            let ptr = self
                .counts
                .mapped
                .add(self.stats_offset as usize)
                .cast::<u32>();
            for (k, w) in words.iter_mut().enumerate() {
                *w = std::ptr::read_volatile(ptr.add(k));
            }
        }
        RemapStats::from_words(&words)
    }
}

pub(crate) fn probes(va: u64, slots: usize) -> impl Iterator<Item = usize> {
    debug_assert!(slots.is_power_of_two());
    let mask = (slots as u32).wrapping_sub(1);
    let base = hash_u64(va);
    (0..REMAP_PROBES).map(move |step| (base.wrapping_add(step) & mask) as usize)
}

pub fn hash_remap_rows(slots: &mut [[u64; 2]], rows: impl Iterator<Item = (u64, u64)>) -> usize {
    let mut unplaced = 0;
    for (console_va, bda) in rows {
        if console_va == 0 {
            continue;
        }
        debug_assert_eq!(bda & REMAP_ROW_LEFT, 0, "a structure address {bda:#x} that is not 256-byte aligned");
        let placed = probes(console_va, slots.len()).any(|slot| {
            let free = slots[slot][0] == 0 || slots[slot][0] == console_va;
            if free {
                slots[slot] = [console_va, bda];
            }
            free
        });
        unplaced += usize::from(!placed);
    }
    unplaced
}

pub fn remap_row(slots: &[[u64; 2]], console_va: u64) -> Option<usize> {
    if slots.is_empty() {
        return None;
    }
    probes(console_va, slots.len())
        .take_while(|&slot| slots[slot][0] != 0)
        .find(|&slot| slots[slot][0] == console_va)
}

const MAX_POOLED_REMAP_TABLES: usize = 64;

/// Completed tables may still be pinned by their command buffer; they wait in `retired` until `alone()`, so no buffer is reused while referenced.
#[derive(Default)]
pub struct RemapTablePool {
    /// The card had no memory to show the processor, so tables stay in RAM.
    off_card: bool,
    free: Vec<RemapTableBuf>,
    retired: Vec<RemapTableBuf>,
}

impl RemapTablePool {
    /// The ledger's hashed table is kept for one size, so a table of another size rehashes it.
    pub fn try_acquire(&mut self, blas_count: usize, on_card: bool) -> Option<RemapTableBuf> {
        self.reclaim();
        let needed = remap_table_cap_for(blas_count);
        let on_card = on_card && !self.off_card;
        let idx = self.free.iter().position(|t| t.cap == needed && t.on_card() == on_card && t.alone())?;
        Some(self.free.swap_remove(idx))
    }

    pub(super) fn make(&mut self, ctx: &'static VkContext, blas_count: usize, on_card: bool) -> Result<RemapTableBuf, String> {
        let on_card = on_card && !self.off_card;
        let made = RemapTableBuf::create(ctx, blas_count, on_card)?;
        self.off_card |= on_card && !made.on_card();
        Ok(made)
    }

    pub fn retire(&mut self, table: RemapTableBuf) {
        if !table.owns_rows() {
            return;
        }
        if table.alone() {
            if self.free.len() < MAX_POOLED_REMAP_TABLES {
                self.free.push(table);
            }
        } else if self.retired.len() < MAX_POOLED_REMAP_TABLES * 2
            && !self.retired.iter().any(|t| Arc::ptr_eq(&t.rows, &table.rows))
        {
            self.retired.push(table);
        }
    }

    fn reclaim(&mut self) {
        let mut i = 0;
        while i < self.retired.len() {
            if self.retired[i].alone() {
                let t = self.retired.swap_remove(i);
                if self.free.len() < MAX_POOLED_REMAP_TABLES {
                    self.free.push(t);
                }
            } else {
                i += 1;
            }
        }
    }
}

pub struct QuerySlab {
    ctx: &'static VkContext,
    pub pool: VkQueryPool,
    pub query_type: u32,
    pub capacity: u32,
}

impl Drop for QuerySlab {
    fn drop(&mut self) {
        if self.pool != VK_NULL_HANDLE {
            unsafe {
                (self.ctx.dev.destroy_query_pool)(self.ctx.device, self.pool, std::ptr::null())
            };
            self.pool = VK_NULL_HANDLE;
        }
    }
}

unsafe impl Send for QuerySlab {}
unsafe impl Sync for QuerySlab {}

struct QueryTypeRing {
    current: Option<(Arc<QuerySlab>, u32)>,
    idle: VecDeque<Arc<QuerySlab>>,
}

pub struct QueryPoolRing {
    ctx: &'static VkContext,
    by_type: HashMap<u32, QueryTypeRing>,
}

impl QueryPoolRing {
    pub fn new(ctx: &'static VkContext) -> Self {
        Self {
            ctx,
            by_type: HashMap::new(),
        }
    }

    pub fn alloc(&mut self, query_type: u32, count: u32) -> Result<(Arc<QuerySlab>, u32), String> {
        if count == 0 || count > QUERY_SLAB_CAP {
            return Err(format!(
                "query batch size {count} exceeds slab capacity {QUERY_SLAB_CAP}"
            ));
        }
        let ring = self
            .by_type
            .entry(query_type)
            .or_insert_with(|| QueryTypeRing {
                current: None,
                idle: VecDeque::new(),
            });
        if let Some((slab, next)) = &mut ring.current
            && *next + count <= slab.capacity
        {
            let first = *next;
            *next += count;
            return Ok((Arc::clone(slab), first));
        }

        let slab = if let Some(pos) = ring.idle.iter().position(|s| Arc::strong_count(s) == 1) {
            ring.idle.remove(pos).unwrap()
        } else {
            let info = VkQueryPoolCreateInfo {
                sType: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                pNext: std::ptr::null(),
                flags: 0,
                queryType: query_type,
                queryCount: QUERY_SLAB_CAP,
                pipelineStatistics: 0,
            };
            let mut pool = VK_NULL_HANDLE;
            let res = unsafe {
                (self.ctx.dev.create_query_pool)(
                    self.ctx.device,
                    &info,
                    std::ptr::null(),
                    &mut pool,
                )
            };
            if res != VK_SUCCESS || pool == VK_NULL_HANDLE {
                return Err(format!(
                    "vkCreateQueryPool(type={query_type}) failed ({res})"
                ));
            }
            Arc::new(QuerySlab {
                ctx: self.ctx,
                pool,
                query_type,
                capacity: QUERY_SLAB_CAP,
            })
        };

        if let Some((prev, _)) = ring.current.replace((Arc::clone(&slab), count))
            && ring.idle.len() < QUERY_RING_MAX_IDLE
        {
            ring.idle.push_back(prev);
        }
        Ok((slab, 0))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BlasHistory {
    pub initial_size: u64,
    pub compacted_since_build: bool,
    /// Bytes of the title's memory the structure stands for at its address, 0 where unknown.
    pub title_bytes: u64,
}

pub struct BlasEntry {
    pub as_obj: Arc<OwnedAs>,
    pub vk_flags: VkFlags,
    pub compacted_slot: Option<CompactedSizeSlot>,
    pub history: BlasHistory,
    /// The title destroyed a buffer resource over the structure's address that did not own the memory; the structure stands on and follows it.
    pub left: bool,
    pub ram_copy: Option<Arc<OwnedAs>>,
    pub(crate) bounds: super::near::Bounds,
}

/// The top-level structure at a title address: its host structure is the same address's, so a program names it with
/// no table.
pub struct Tlas {
    pub rays: bool,
    pub as_obj: Arc<OwnedAs>,
    pub vk_flags: VkFlags,
    pub compacted_slot: Option<CompactedSizeSlot>,
}

#[derive(Default)]
pub struct PinnedResources {
    /// Clones of what the engine's `outlived` watches to know that the list is done.
    pub(super) done: Vec<Arc<()>>,
    pub accel_structs: Vec<Arc<OwnedAs>>,
    pub buffers: Vec<Arc<VkBufferAlloc>>,
    pub query_slabs: Vec<Arc<QuerySlab>>,
    pub(super) slices: Vec<Arc<Slice>>,
}

impl PinnedResources {
    pub fn push_as(&mut self, obj: Arc<OwnedAs>) {
        self.accel_structs.push(obj);
    }

    pub fn push_buf(&mut self, buf: Arc<VkBufferAlloc>) {
        if self.buffers.last().is_none_or(|last| !Arc::ptr_eq(last, &buf)) {
            self.buffers.push(buf);
        }
    }

    pub fn push_query_slab(&mut self, slab: Arc<QuerySlab>) {
        if !self.query_slabs.iter().any(|s| Arc::ptr_eq(s, &slab)) {
            self.query_slabs.push(slab);
        }
    }

    pub fn extend(&mut self, mut other: Self) {
        self.done.append(&mut other.done);
        self.accel_structs.append(&mut other.accel_structs);
        self.buffers.append(&mut other.buffers);
        self.slices.append(&mut other.slices);
        for s in other.query_slabs {
            self.push_query_slab(s);
        }
    }
}

#[derive(Default)]
pub struct Retirement {
    retired: VecDeque<(u64, Arc<dyn std::any::Any + Send + Sync>)>,
}

impl Retirement {
    pub(crate) fn retire(&mut self, sub: u64, held: Arc<dyn std::any::Any + Send + Sync>) {
        self.retired.push_back((sub, held));
    }

    pub fn gc(&mut self, sub: u64) {
        while self.retired.front().is_some_and(|(s, _)| sub.saturating_sub(*s) >= RETIRE_LAG_SUBS) {
            self.retired.pop_front();
        }
    }
}

pub fn make_scratch_ring(ctx: &'static VkContext) -> DeviceRing {
    DeviceRing::new(
        ctx,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        SCRATCH_CHUNK_BYTES,
        "host_rt scratch ring",
    )
}

pub fn make_staging_ring(ctx: &'static VkContext) -> DeviceRing {
    DeviceRing::new(
        ctx,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
        STAGING_CHUNK_BYTES,
        "host_rt staging ring",
    )
}
