//! - Every `CommandList` has `put == limit == 0` in its Xbox ABI header so the
//!   title invokes all out-of-line vtable methods directly into Rust on the
//!   title's own thread, recording straight into its `VkCommandBuffer`.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::mem::offset_of;
use std::sync::Arc;
use pengvin_probe::Mutex;

use crate::d3d12x::backend::{
    self, NativeImageHandle, QueueKind, UnifiedArena, VK_ATTACHMENT_LOAD_OP_CLEAR,
    VK_ATTACHMENT_LOAD_OP_LOAD,
    VK_ATTACHMENT_STORE_OP_STORE, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_DEPTH_BIT,
    VK_IMAGE_ASPECT_STENCIL_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_NULL_HANDLE,
    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_SHADER_STAGE_ALL,
    VK_STENCIL_FACE_BACK_BIT, VK_STENCIL_FACE_FRONT_BIT,
    VK_STRUCTURE_TYPE_BIND_INDEX_BUFFER_3_INFO_KHR, VK_STRUCTURE_TYPE_COPY_DEVICE_MEMORY_IMAGE_INFO_KHR,
    VK_STRUCTURE_TYPE_COPY_DEVICE_MEMORY_INFO_KHR, VK_STRUCTURE_TYPE_DEVICE_MEMORY_COPY_KHR,
    VK_STRUCTURE_TYPE_DEVICE_MEMORY_IMAGE_COPY_KHR, VK_STRUCTURE_TYPE_MEMORY_MARKER_INFO_AMD, VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
    VK_STRUCTURE_TYPE_RENDERING_INFO, VkBindIndexBuffer3Info, VkClearAttachment,
    VkClearColorValue, VkClearDepthStencilValue, VkClearRect, VkClearValue, VkCommandBuffer,
    VkCopyDeviceMemoryImageInfo, VkCopyDeviceMemoryInfo, VkDeviceAddressRange,
    VkDeviceMemoryCopy, VkDeviceMemoryImageCopy, VkExtent2D, VkExtent3D, VkImageCopy2, VkImageResolve,
    VkImageSubresourceLayers, VkImageSubresourceRange, VkImageView, VkMemoryMarkerInfo,
    VkOffset2D, VkOffset3D, VkRect2D, VkRenderingAttachmentInfo, VkRenderingInfo,
    VkViewport,
};
use crate::d3d12x::barriers::{self, D3d12BarrierGroup, D3d12ResourceBarrier};
use crate::d3d12x::frame::memory::Uses;
use crate::d3d12x::frame::pass::Kind;
use crate::d3d12x::marks::{self, InternalSite};
use crate::d3d12x::objects::{BoundId, ComputeVariant};
use crate::d3d12x::pipeline::Binding;
use crate::d3d12x::queue::{Gate, Hold};
use crate::d3d12x::{RootLayout, RootLocation, bound, crumbs, draw_state, heap, indirect, kernels, pipeline, sample_mask, textures, views};
use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::resource::{self, PAGEABLE_IIDS};
use crate::um::to_gpu_va;
use crate::vk::ffi::pass::Units;
use crate::vk::trail::Pen;
use crate::vk::{NativeImage, VkContext};

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

const FIRST_UPLOAD: usize = UPLOAD_CHUNK / 2;
const UPLOAD_CHUNK: usize = 256 << 10;

static UPLOAD_ARENA: UnifiedArena = UnifiedArena::new(true, UPLOAD_CHUNK);
// The feed's CPU shadow cannot see GPU writes. Never recycle their bytes as CPU uploads.
#[derive(Clone, Copy)]
enum Writer {
    Cpu,
    Gpu,
}

static UPLOAD_FREE_SLABS: [Mutex<Vec<(usize, usize)>>; 2] = [const { Mutex::new(Vec::new()) }; 2];

macro_rules! warn_once {
    ($what:expr $(,)?) => {{
        static SEEN: std::sync::Once = std::sync::Once::new();
        SEEN.call_once(|| tracing::warn!("{}", $what));
    }};
}

pub(crate) mod a8_copy;
pub mod aside;
pub(crate) mod boxes;
mod commands;
pub(super) mod depth;
pub(super) mod rows;
mod tables;
#[cfg(feature = "frame-work")]
pub mod work;
#[cfg(feature = "frame-work")]
pub mod witness;
#[cfg(feature = "frame-work")]
pub mod pictures;
#[cfg(feature = "frame-work")]
use work::Input;
mod direct_depth;
mod fog;
mod leaves;
mod mesh;
mod mesh_stream;
mod materials;
mod hits;
pub(super) mod measured;
pub(super) mod launches;
mod plan;
mod roots;
mod prepass;
pub(super) mod joined;
pub(super) mod swarm;
mod template;
pub(crate) mod deferred;
pub(super) mod stock;

include!("c2_draw.rs");

pub(crate) use commands::{Records, report_refused};
use deferred::DrawCall;
use plan::Memory;

#[derive(Default)]
struct AllocatorPool {
    query_pools: Vec<commands::QuerySlab>,
    family: Option<u32>,
    used_cmds: Vec<VkCommandBuffer>,
    uploads: [Slabs; 2],
    materials: materials::Pages,
    hits: Vec<super::frame::hits::Room>,
    boxes: boxes::Blocks,
}

#[derive(Default)]
struct Slabs {
    free: Vec<(usize, usize)>,
    used: Vec<(usize, usize, usize)>,
}

#[repr(C)]
pub(crate) struct CommandAllocator {
    object: Object,
    kind: u32,
    pool: Mutex<AllocatorPool>,
}

impl AllocatorPool {
    fn new(family: Option<u32>) -> Self {
        let mut pool = Self::default();
        pool.family = family;
        pool
    }

    fn release(&mut self) {
        let used = std::mem::take(&mut self.used_cmds);
        let ready = super::sync::recycle(&used, || {
            let mut busy = std::mem::replace(self, Self::new(self.family));
            busy.used_cmds = used.clone();
            busy
        });
        if ready && let Some(family) = self.family {
            stock::give(family, used);
        }
    }
}

impl Drop for AllocatorPool {
    fn drop(&mut self) {
        if let Some(family) = self.family {
            stock::give(family, std::mem::take(&mut self.used_cmds));
        }
        commands::destroy_query_pools(self);
        for (slabs, free) in self.uploads.iter_mut().zip(&UPLOAD_FREE_SLABS) {
            slabs.reset();
            free.lock().unwrap_or_else(|e| e.into_inner()).append(&mut slabs.free);
        }
        self.materials.reset();
    }
}

impl Drop for CommandAllocator {
    fn drop(&mut self) {
        self.pool.lock().unwrap_or_else(|e| e.into_inner()).release();
    }
}

fn allocator<'a>(this: This) -> Option<&'a CommandAllocator> {
    (!this.is_null()).then(|| unsafe { &*this.cast::<CommandAllocator>() })
}

pub(super) fn tree_upload_slab(bytes: usize) -> Option<usize> {
    alloc_upload_slab(&UPLOAD_ARENA, bytes).map(|(at, _)| at)
}

fn alloc_upload_slab(arena: &UnifiedArena, need: usize) -> Option<(usize, usize)> {
    let size = need.checked_next_multiple_of(pengvin_linux::mem::PAGE)?;
    let base = arena.alloc(size, pengvin_linux::mem::PAGE)?;
    Some((base, size))
}

impl CommandAllocator {
    pub(super) fn family(&self) -> Option<u32> {
        self.pool.lock().unwrap_or_else(|e| e.into_inner()).family
    }

    fn acquire_cmd(&self) -> VkCommandBuffer {
        let mut p = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        let Some(cmd) = p.family.and_then(stock::take) else {
            return 0;
        };
        p.used_cmds.push(cmd);
        cmd
    }

    fn bump(&self, writer: Writer, bytes: usize, align: usize) -> Option<u64> {
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        pool.uploads[writer as usize].bump(bytes, align, &UPLOAD_FREE_SLABS[writer as usize])
    }
}

impl Slabs {
    fn reset(&mut self) {
        self.free.extend(self.used.drain(..).map(|(base, cap, _)| (base, cap)));
    }

    fn bump(&mut self, bytes: usize, align: usize, global: &Mutex<Vec<(usize, usize)>>) -> Option<u64> {
        let align = align.max(16).next_power_of_two();
        let bytes = bytes.max(16);
        let fit = |next: usize, limit: usize| {
            let at = next.checked_next_multiple_of(align)?;
            (at.checked_add(bytes)? <= limit).then_some(at)
        };
        for (base, cap, next) in self.used.iter_mut().rev().take(4) {
            if let Some(at) = fit(*next, *base + *cap) {
                *next = at + bytes;
                return Some(at as u64);
            }
        }
        let take = |free: &mut Vec<(usize, usize)>| {
            let idx = free.iter().rposition(|&(base, cap)| fit(base, base + cap).is_some())?;
            Some(free.swap_remove(idx))
        };
        let recycled = take(&mut self.free)
            .or_else(|| take(&mut global.lock().unwrap_or_else(|e| e.into_inner())));
        let slab = match recycled {
            Some(slab) => slab,
            None => {
                let need = bytes.checked_add(align.saturating_sub(pengvin_linux::mem::PAGE))?;
                let chunk = if self.used.len() < 2 { FIRST_UPLOAD } else { UPLOAD_CHUNK };
                alloc_upload_slab(&UPLOAD_ARENA, need.max(chunk))?
            }
        };
        // Residency moves a page of the arena back to the card only if the card used it lately.
        crate::um::used("an upload arena's slab", slab.0 as u64, slab.1 as u64);
        let at = slab.0.next_multiple_of(align);
        self.used.push((slab.0, slab.1, at + bytes));
        Some(at as u64)
    }
}

pub(crate) extern "win64" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let Some(family) = QueueKind::from_d3d12(kind) else {
        tracing::warn!(kind, "a command allocator of a list type there is no queue for is refused");
        return E_INVALIDARG;
    };
    let family = backend::get().map(|vk| vk.queue_family(family));
    let a = Box::new(CommandAllocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
        pool: Mutex::new(AllocatorPool::new(family)),
    });
    object::hand_out(ALLOCATOR, a, iid, &ALLOCATOR_IIDS, out)
}

extern "win64" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        ALLOCATOR,
        iid,
        object::is(iid, &ALLOCATOR_IIDS).then_some(this),
        out,
    )
}

extern "win64" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<CommandAllocator>(this)
}

extern "win64" fn allocator_reset(this: This) -> HRESULT {
    let Some(a) = allocator(this) else {
        return E_INVALIDARG;
    };
    let mut p = a.pool.lock().unwrap_or_else(|e| e.into_inner());
    p.release();
    commands::reset_query_pools(&mut p);
    p.materials.reset();
    p.hits.clear();
    for slabs in &mut p.uploads {
        slabs.reset();
    }
    S_OK
}

extern "win64" fn allocator_memory_callback(_: This, _callback: usize, _context: usize) {}

pub(crate) static ALLOCATOR_FUNCTIONS: Table<16> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 16>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = crate::device::parent_device as *const ();
    f[8] = allocator_reset as *const ();
    f[9] = allocator_memory_callback as *const ();
    Table(f)
};

const USER_DATA: usize = crate::d3d12x::GRAPHICS_USER_LIMIT as usize + 64;
const VB_SLOTS: usize = 32;

const AMPLIFICATION_LEAD: usize = (crate::d3d12x::GRAPHICS_USER_LIMIT - crate::d3d12x::COMPUTE_USER_LIMIT) as usize;

fn spill_start(graphics: bool) -> usize {
    if graphics {
        crate::d3d12x::GRAPHICS_USER_LIMIT as usize
    } else {
        crate::d3d12x::COMPUTE_USER_LIMIT as usize
    }
}

pub(super) fn param_set(given: u64, param: usize) -> bool {
    given.checked_shr(param as u32).is_some_and(|g| g & 1 != 0)
}

fn root_word(location: RootLocation, graphics: bool) -> usize {
    match location {
        RootLocation::UserSgpr(at) => at as usize,
        RootLocation::Spill(at) => spill_start(graphics) + at as usize,
    }
}

#[inline]
fn halves(value: u64) -> [u32; 2] {
    [value as u32, (value >> 32) as u32]
}

/// Shared mode: makes the card's writes so far visible to the title's CPU, before any marker or copy that follows.
pub(super) fn host_barrier(cmd: VkCommandBuffer) {
    if crate::um::shared() {
        barriers::emit(
            cmd,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            backend::VK_ACCESS_2_MEMORY_WRITE_BIT,
            backend::VK_PIPELINE_STAGE_2_HOST_BIT | backend::VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
            backend::VK_ACCESS_2_HOST_READ_BIT | backend::VK_ACCESS_2_TRANSFER_WRITE_BIT,
        );
    }
}

#[inline]
fn marked<R>(cmd: VkCommandBuffer, site: InternalSite, f: impl FnOnce() -> R) -> R {
    let mark = marks::begin_internal(cmd, site);
    let out = f();
    marks::end(cmd, mark);
    out
}

#[inline]
pub(super) fn push_words<T>(vk: &backend::VkBackend, cmd: VkCommandBuffer, offset: u32, words: &[T]) {
    record_push(&vk.fns, vk.pipeline_layout, cmd, offset, words);
}

#[inline]
fn record_push<T>(fns: &backend::DrawCommands, layout: backend::VkPipelineLayout, cmd: VkCommandBuffer, offset: u32, words: &[T]) {
    if let Some(push) = fns.cmd_push_data {
        // SAFETY: `cmd` is recording and `words` outlive the call.
        unsafe { push(cmd, &crate::vk::heap::push_data(offset, words)) };
        return;
    }
    unsafe {
        (fns.cmd_push_constants)(
            cmd,
            layout,
            VK_SHADER_STAGE_ALL,
            offset,
            size_of_val(words) as u32,
            words.as_ptr().cast(),
        );
    }
}

fn whole_rect(width: u32, height: u32) -> VkRect2D {
    VkRect2D { offset: VkOffset2D { x: 0, y: 0 }, extent: VkExtent2D { width, height } }
}

fn offset3([x, y, z]: [u32; 3]) -> VkOffset3D {
    VkOffset3D { x: x as i32, y: y as i32, z: z as i32 }
}

fn boxed(b: [u32; 6]) -> (VkOffset3D, VkExtent3D) {
    let extent = VkExtent3D {
        width: b[3].saturating_sub(b[0]),
        height: b[4].saturating_sub(b[1]),
        depth: b[5].saturating_sub(b[2]),
    };
    (offset3([b[0], b[1], b[2]]), extent)
}

fn mip_extent(image: &NativeImageHandle, mip: u32) -> VkExtent3D {
    VkExtent3D {
        width: (image.width >> mip).max(1),
        height: (image.height >> mip).max(1),
        depth: (image.depth >> mip).max(1),
    }
}

fn image_layers(aspect: u32, mip: u32, layer: u32, count: u32) -> VkImageSubresourceLayers {
    VkImageSubresourceLayers { aspectMask: aspect, mipLevel: mip, baseArrayLayer: layer, layerCount: count }
}

fn copy_device_memory(vk: &backend::VkBackend, cmd: VkCommandBuffer, site: InternalSite, dst: u64, src: u64, bytes: u64) {
    let region = VkDeviceMemoryCopy {
        sType: VK_STRUCTURE_TYPE_DEVICE_MEMORY_COPY_KHR,
        pNext: std::ptr::null(),
        src: VkDeviceAddressRange { address: to_gpu_va(src), size: bytes },
        srcFlags: backend::TITLE_ADDRESS,
        dst: VkDeviceAddressRange { address: to_gpu_va(dst), size: bytes },
        dstFlags: backend::TITLE_ADDRESS,
    };
    let info = VkCopyDeviceMemoryInfo {
        sType: VK_STRUCTURE_TYPE_COPY_DEVICE_MEMORY_INFO_KHR,
        pNext: std::ptr::null(),
        regionCount: 1,
        regions: &region,
    };
    marked(cmd, site, || unsafe { (vk.fns.cmd_copy_memory)(cmd, &info) });
}

pub(super) fn copy_memory_image(
    vk: &backend::VkBackend,
    cmd: VkCommandBuffer,
    image: backend::VkImage,
    regions: &[VkDeviceMemoryImageCopy],
    to_image: bool,
) {
    let info = VkCopyDeviceMemoryImageInfo {
        sType: VK_STRUCTURE_TYPE_COPY_DEVICE_MEMORY_IMAGE_INFO_KHR,
        pNext: std::ptr::null(),
        image,
        regionCount: regions.len() as u32,
        regions: regions.as_ptr(),
    };
    let bytes = regions.iter().map(|region| region.range.size).sum::<u64>();
    super::pass_time::about(|| sized(bytes));
    if to_image {
        marked(cmd, InternalSite::CopyMemoryToImage, || unsafe { (vk.fns.cmd_copy_memory_to_image)(cmd, &info) });
    } else {
        marked(cmd, InternalSite::CopyImageToMemory, || unsafe { (vk.fns.cmd_copy_image_to_memory)(cmd, &info) });
    }
    super::pass_time::copied(cmd, bytes);
}

fn sized(bytes: u64) -> String {
    format!("up to {} bytes", bytes.max(1).next_power_of_two())
}

fn attachment(view: VkImageView, clear: Option<VkClearValue>) -> VkRenderingAttachmentInfo {
    let mut info = VkRenderingAttachmentInfo {
        sType: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        pNext: std::ptr::null(),
        imageView: view,
        imageLayout: VK_IMAGE_LAYOUT_GENERAL,
        resolveMode: 0,
        resolveImageView: VK_NULL_HANDLE,
        resolveImageLayout: 0,
        loadOp: VK_ATTACHMENT_LOAD_OP_LOAD,
        storeOp: VK_ATTACHMENT_STORE_OP_STORE,
        clearValue: VkClearValue::default(),
    };
    if let Some(value) = clear {
        info.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        info.clearValue = value;
    }
    info
}

fn depth_stencil(
    view: VkImageView,
    format: backend::VkFormat,
    clear: Option<(u32, VkClearValue)>,
) -> (VkRenderingAttachmentInfo, Option<VkRenderingAttachmentInfo>) {
    let cleared = |bit: u32| clear.filter(|&(aspect, _)| aspect & bit != 0).map(|(_, value)| value);
    let depth = attachment(view, cleared(VK_IMAGE_ASPECT_DEPTH_BIT));
    let stencil = (backend::vk_format_aspect(format) & VK_IMAGE_ASPECT_STENCIL_BIT != 0)
        .then(|| attachment(view, cleared(VK_IMAGE_ASPECT_STENCIL_BIT)));
    (depth, stencil)
}

fn rendering_info(
    (width, height, layers): (u32, u32, u32),
    colors: &[VkRenderingAttachmentInfo],
    depth: Option<&VkRenderingAttachmentInfo>,
    stencil: Option<&VkRenderingAttachmentInfo>,
) -> VkRenderingInfo {
    VkRenderingInfo {
        sType: VK_STRUCTURE_TYPE_RENDERING_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        renderArea: whole_rect(width, height),
        layerCount: layers,
        viewMask: 0,
        colorAttachmentCount: colors.len() as u32,
        pColorAttachments: if colors.is_empty() { std::ptr::null() } else { colors.as_ptr() },
        pDepthAttachment: depth.map_or(std::ptr::null(), std::ptr::from_ref),
        pStencilAttachment: stencil.map_or(std::ptr::null(), std::ptr::from_ref),
    }
}

fn clear_pass(ctx: &VkContext, cmd: VkCommandBuffer, info: &VkRenderingInfo, inside: impl FnOnce()) {
    unsafe { (ctx.dev.cmd_begin_rendering)(cmd, info) };
    inside();
    unsafe { (ctx.dev.cmd_end_rendering)(cmd) };
}

#[derive(Clone, Copy, Debug)]
struct BoundAttachment {
    va: u64,
    native: Option<NativeImageHandle>,
    view: VkImageView,
    width: u32,
    height: u32,
    dxgi_format: u32,
    format: backend::VkFormat,
    mip: u32,
    first_layer: u32,
    layer_count: u32,
    twin: Option<NativeImageHandle>,
    stencil_twin: Option<NativeImageHandle>,
    shared_shadow: bool,
    tested_in_twin: bool,
    packed4: Option<textures::Packed4Target>,
}

impl BoundAttachment {
    fn drawn(&self) -> bool {
        self.view != VK_NULL_HANDLE
    }

    fn tested_alone(self, (depth, view): (NativeImageHandle, VkImageView), dxgi_format: u32) -> Self {
        Self {
            native: Some(depth),
            view,
            format: depth.format,
            dxgi_format,
            stencil_twin: None,
            shared_shadow: textures::reads_the_twin(self.va, depth.image),
            ..self
        }
    }

    fn level(&self, aspect: u32) -> VkImageSubresourceLayers {
        image_layers(aspect, self.mip, self.first_layer, self.layer_count.max(1))
    }

    fn range(&self, aspect: u32) -> VkImageSubresourceRange {
        VkImageSubresourceRange {
            aspectMask: aspect,
            baseMipLevel: self.mip,
            levelCount: 1,
            baseArrayLayer: self.first_layer,
            layerCount: self.layer_count.max(1),
        }
    }
}

fn drawn_targets(rtvs: &[Option<BoundAttachment>], dsv: Option<BoundAttachment>) -> impl Iterator<Item = BoundAttachment> {
    rtvs.iter().flatten().copied().chain(dsv).filter(BoundAttachment::drawn)
}

fn mark_rendered_inner(rtvs: &[Option<BoundAttachment>], dsv: Option<BoundAttachment>, clear_dirty: bool) {
    if !clear_dirty {
        return;
    }
    for att in drawn_targets(rtvs, dsv) {
        if let Some(n) = att.native {
            textures::clear_dirty(att.va, n.image);
        }
    }
}

fn rendering_targets(rtvs: &[Option<BoundAttachment>], dsv: Option<BoundAttachment>) -> pipeline::Targets {
    let mut targets = pipeline::Targets {
        count: rtvs.len() as u8,
        samples: 1,
        ..pipeline::Targets::default()
    };
    for (k, att) in rtvs.iter().enumerate() {
        if let Some(att) = att
            && att.view != VK_NULL_HANDLE
        {
            targets.colors[k] = att.format;
            targets.samples = att.native.map_or(1, |n| n.samples.max(1));
        }
    }
    if let Some(dsv) = dsv
        && dsv.view != VK_NULL_HANDLE
    {
        targets.depth = dsv.format;
        targets.samples = dsv.native.map_or(1, |n| n.samples.max(1));
        if backend::vk_format_aspect(dsv.format) & VK_IMAGE_ASPECT_STENCIL_BIT != 0 {
            targets.stencil = dsv.format;
        }
    }
    targets
}

fn track_materials(rtvs: &[Option<BoundAttachment>], dsv: Option<BoundAttachment>) {
    use crate::vk::ffi::{VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16G16_SFLOAT};
    let [Some(base), Some(normal), Some(specular), Some(extra), Some(motion), Some(mask)] = rtvs else { return };
    let Some(depth) = dsv else { return };
    let Some(z) = depth.native else { return };
    if [base, normal, specular, extra, motion, mask, &depth].iter().any(|a| {
        a.mip != 0 || a.first_layer != 0 || a.layer_count != 1 || a.view == 0 || a.width != z.width || a.height != z.height
    }) || base.format != VK_FORMAT_R8G8B8A8_SRGB || motion.format != VK_FORMAT_R16G16_SFLOAT
        || [normal, specular, extra, mask].iter().any(|a| a.format != VK_FORMAT_R8G8B8A8_UNORM) {
        return;
    }
    let [Some(a), Some(b), Some(c), Some(m)] = [base, normal, specular, motion].map(|t| t.native) else { return };
    if a.format == base.format && b.format == normal.format && c.format == specular.format {
        crate::external::dlss::guides::observe(
            [z.image, depth.twin.map_or(0, |t| t.image)], (motion.va, m.image), [(base.va, a), (normal.va, b), (specular.va, c)],
        );
    }
}

#[derive(Clone, Copy)]
struct PendingClear {
    att: BoundAttachment,
    depth: bool,
    aspect: u32,
    value: VkClearValue,
}

impl PendingClear {
    #[inline]
    fn image(&self) -> u64 {
        self.att.native.map_or(0, |n| n.image)
    }

    #[inline]
    fn layers(&self) -> u32 {
        self.att.layer_count.max(1)
    }

    #[inline]
    fn samples(&self) -> u32 {
        self.att.native.map_or(1, |n| n.samples.max(1))
    }

    #[inline]
    fn shape(&self) -> (u32, u32, u32, u32) {
        (self.att.width, self.att.height, self.layers(), self.samples())
    }
}

fn clears_in_one_pass(clears: &[PendingClear]) -> usize {
    let Some(first) = clears.first() else {
        return 0;
    };
    let shape = first.shape();
    let (mut colors, mut depth) = (0, false);
    for (n, pc) in clears.iter().enumerate() {
        if pc.shape() != shape || clears[..n].iter().any(|seen| seen.image() == pc.image()) {
            return n;
        }
        if pc.depth {
            if depth {
                return n;
            }
            depth = true;
        } else {
            if colors == 8 {
                return n;
            }
            colors += 1;
        }
    }
    clears.len()
}

/// Computes the dynamic rendering area `(w, h, layers)` for a set of bound targets.
fn rendering_area(rtvs: &[Option<BoundAttachment>], dsv: Option<BoundAttachment>) -> (u32, u32, u32) {
    drawn_targets(&rtvs[..rtvs.len().min(8)], dsv).fold((u32::MAX, u32::MAX, u32::MAX), |(w, h, layers), att| {
        (w.min(att.width), h.min(att.height), layers.min(att.layer_count.max(1)))
    })
}

/// Extracts pending clears that can fold directly into `LOAD_OP_CLEAR` for the upcoming
/// render pass on `(rtvs, dsv)`. Any unabsorbed clears remain in `pending` (in original order)
/// so the caller flushes them before `vkCmdBeginRendering`.
fn absorb_pending_clears(
    pending: &mut Vec<PendingClear>,
    rtvs: &[Option<BoundAttachment>],
    dsv: Option<BoundAttachment>,
) -> ([Option<VkClearValue>; 8], Option<(u32, VkClearValue)>) {
    let mut color_clears = [None; 8];
    let mut depth_clear = None;
    if pending.is_empty() {
        return (color_clears, depth_clear);
    }
    let (w, h, layers) = rendering_area(rtvs, dsv);
    if w == u32::MAX {
        return (color_clears, depth_clear);
    }
    let color_count = rtvs.len().min(8);
    let mut remaining = Vec::new();
    for pc in pending.drain(..) {
        if pc.att.width != w || pc.att.height != h || pc.layers() != layers {
            remaining.push(pc);
            continue;
        }
        if !pc.depth {
            let mut matched = None;
            let mut dup = false;
            for (i, att) in rtvs[..color_count].iter().enumerate() {
                if let Some(att) = att
                    && att.view == pc.att.view
                {
                    if matched.is_some() {
                        dup = true;
                        break;
                    }
                    matched = Some(i);
                }
            }
            if let Some(idx) = matched
                && !dup
                && color_clears[idx].is_none()
            {
                color_clears[idx] = Some(pc.value);
                continue;
            }
        } else if let Some(bound) = dsv
            && bound.view == pc.att.view
            && depth_clear.is_none()
        {
            depth_clear = Some((pc.aspect, pc.value));
            continue;
        }
        remaining.push(pc);
    }
    *pending = remaining;
    (color_clears, depth_clear)
}

fn twin_targets(rtvs: &[Option<BoundAttachment>], depth: Option<BoundAttachment>) -> Option<crate::vk::tape::twin::Targets> {
    use crate::vk::tape::twin::{Target, Targets};
    if rtvs.len() != 6 {
        return None;
    }
    let depth = depth.filter(BoundAttachment::drawn)?;
    let mut planes = [Target::default(); 7];
    for (plane, att) in planes.iter_mut().zip(rtvs.iter().copied().chain([Some(depth)])) {
        let Some(att) = att.filter(BoundAttachment::drawn) else { continue };
        let native = att.native?;
        let whole = native.samples <= 1 && att.mip == 0 && att.first_layer == 0 && att.layer_count <= 1;
        if !whole || (native.width, native.height) != (depth.width, depth.height) {
            return None;
        }
        *plane = Target { image: native.image, view: att.view, made: native.format, seen: att.format };
    }
    Some(Targets { planes, width: depth.width, height: depth.height })
}

fn begin_rendering(
    ctx: &VkContext,
    cmd: VkCommandBuffer,
    rtvs: &[Option<BoundAttachment>],
    dsv: Option<BoundAttachment>,
    color_clears: &[Option<VkClearValue>; 8],
    depth_clear: Option<(u32, VkClearValue)>,
) {
    if rtvs.len() == 6 && crate::external::dlss::guides::enabled() {
        track_materials(rtvs, dsv);
    }
    let color_count = rtvs.len().min(8);
    let mut colors = [attachment(VK_NULL_HANDLE, None); 8];
    for ((dst, att), &clear) in colors.iter_mut().zip(&rtvs[..color_count]).zip(color_clears) {
        if let Some(att) = att.filter(BoundAttachment::drawn) {
            *dst = attachment(att.view, clear);
        }
    }
    let (depth, stencil) = match dsv.filter(BoundAttachment::drawn) {
        Some(dsv) => {
            let (depth, stencil) = depth_stencil(dsv.view, dsv.format, depth_clear);
            (Some(depth), stencil)
        }
        None => (None, None),
    };
    let (mut w, mut h, mut layers) = rendering_area(rtvs, dsv);
    if w == u32::MAX {
        // No target: the pixel program only writes memory, so the viewport and scissor alone
        // bound the pixels. The area must not cut them (see `no_target_area`).
        let Some(vk) = backend::get() else { return };
        (w, h) = vk.no_target_area();
        layers = 1;
    }
    let info = rendering_info((w.max(1), h.max(1), layers.max(1)), &colors[..color_count], depth.as_ref(), stencil.as_ref());
    unsafe { (ctx.dev.cmd_begin_rendering)(cmd, &info) };
}

fn bind_index(cmd: VkCommandBuffer, ib: BoundIndexBuffer) {
    let Some(vk) = backend::get() else {
        return;
    };
    crate::um::reach("an index buffer", ib.va, u64::from(ib.size));
    let info = VkBindIndexBuffer3Info {
        sType: VK_STRUCTURE_TYPE_BIND_INDEX_BUFFER_3_INFO_KHR,
        pNext: std::ptr::null(),
        range: VkDeviceAddressRange {
            address: to_gpu_va(ib.va),
            size: u64::from(ib.size),
        },
        flags: backend::TITLE_ADDRESS,
        indexType: index_type(ib.format),
    };
    unsafe { (vk.fns.cmd_bind_index_buffer3)(cmd, &info) };
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct TwinSame {
    cmd: VkCommandBuffer,
    twin: backend::VkImage,
    mip: u32,
    first_layer: u32,
    layer_count: u32,
}

impl TwinSame {
    fn of(cmd: VkCommandBuffer, att: &BoundAttachment) -> Option<Self> {
        if att.shared_shadow {
            return None;
        }
        let twin = att.twin.or(att.stencil_twin)?;
        att.native?;
        Some(Self { cmd, twin: twin.image, mip: att.mip, first_layer: att.first_layer, layer_count: att.layer_count })
    }
}

fn twin_sync_planes(has_depth: bool, has_stencil: bool, to_depth: bool, uav_mask: u8) -> (bool, bool, bool) {
    let copy_depth = has_depth && (!to_depth || (uav_mask & 1) != 0);
    let copy_stencil = has_stencil && (!to_depth || (uav_mask & 2) != 0);
    let copied_all = (copy_depth || copy_stencil)
        && (!has_depth || copy_depth)
        && (!has_stencil || copy_stencil);
    (copy_depth, copy_stencil, copied_all)
}

fn missing_twin_mip(mip: u32, depth_mips: u32, twins: [Option<u32>; 2]) -> Option<u32> {
    let mips = twins.into_iter().flatten().fold(depth_mips, u32::min);
    (mip >= mips).then_some(mips)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TwinCopy {
    ToDepth,
    FromDepth,
    ReadDepth,
}

fn sync_twin(cmd: VkCommandBuffer, att: &BoundAttachment, copy: TwinCopy, ordered: bool) -> bool {
    let to_depth = copy != TwinCopy::FromDepth;
    let Some(depth) = att.native else {
        return false;
    };
    if att.twin.is_none() && att.stencil_twin.is_none() {
        return false;
    }
    let zs = backend::VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
        | backend::VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
    let other = backend::VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT
        | backend::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
        | backend::VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    let depth_rw = backend::VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT
        | backend::VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    if att.shared_shadow {
        // The views already have the same bytes. Keep the memory dependency in both
        // directions, including read-before-write hazards when a full clear starts a pass.
        let writes = backend::VK_ACCESS_2_SHADER_WRITE_BIT | backend::VK_ACCESS_2_TRANSFER_WRITE_BIT
            | backend::VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        if copy == TwinCopy::ReadDepth {
            let writers = backend::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                | backend::VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
                | backend::VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            let written = backend::VK_ACCESS_2_SHADER_WRITE_BIT | backend::VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barriers::emit(cmd, writers, written, zs, depth_rw);
        } else if to_depth {
            barriers::emit(cmd, other, writes, zs, depth_rw);
        } else {
            barriers::emit(cmd, zs, backend::VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, other,
                writes | depth_rw | backend::VK_ACCESS_2_SHADER_READ_BIT | backend::VK_ACCESS_2_TRANSFER_READ_BIT);
        }
        return false;
    }
    let uav_mask = match copy {
        TwinCopy::ToDepth => textures::twin_uav_mask(att.va, depth.image),
        TwinCopy::FromDepth => 0b11,
        TwinCopy::ReadDepth => 0b01,
    };
    let (copy_depth, copy_stencil, copied_all) =
        twin_sync_planes(att.twin.is_some(), att.stencil_twin.is_some(), to_depth, uav_mask);
    let depth_twin = att.twin.filter(|_| copy_depth);
    let stencil_twin = att.stencil_twin.filter(|_| copy_stencil);
    if depth_twin.is_none() && stencil_twin.is_none() {
        return false;
    }
    let twin_mips = [depth_twin, stencil_twin].map(|twin| twin.map(|image| image.mip_levels));
    if let Some(mips) = missing_twin_mip(att.mip, depth.mip_levels, twin_mips) {
        static SEEN: std::sync::Once = std::sync::Once::new();
        SEEN.call_once(|| tracing::warn!(mip = att.mip, mips, "depth twin copy outside image mip range (#948)"));
        return false;
    }
    let Some(vk) = backend::get() else {
        return false;
    };
    let extent = VkExtent3D { depth: 1, ..mip_extent(&depth, att.mip) };
    let ds_aspect = if depth_twin.is_some() { VK_IMAGE_ASPECT_DEPTH_BIT } else { 0 }
        | if stencil_twin.is_some() { VK_IMAGE_ASPECT_STENCIL_BIT } else { 0 };
    let around_copy = |into_copy: bool| {
        let mut imgs = [barriers::image_barrier(0, 0, 0, 0, 0, att.range(0)); 2];
        let mut n = 0usize;
        if to_depth == into_copy {
            if copy == TwinCopy::ReadDepth {
                // The title's barriers cover only the combined attachment, not this private image.
                imgs[n] = barriers::image_barrier(
                    zs | backend::VK_PIPELINE_STAGE_2_COPY_BIT,
                    depth_rw | backend::VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    backend::VK_PIPELINE_STAGE_2_COPY_BIT,
                    backend::VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    depth.image,
                    att.range(VK_IMAGE_ASPECT_DEPTH_BIT),
                );
                n += 1;
            }
            for twin in [depth_twin, stencil_twin].into_iter().flatten() {
                let range = att.range(VK_IMAGE_ASPECT_COLOR_BIT);
                imgs[n] = if into_copy {
                    barriers::image_barrier(
                        other,
                        backend::VK_ACCESS_2_SHADER_WRITE_BIT | backend::VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        backend::VK_PIPELINE_STAGE_2_COPY_BIT,
                        backend::VK_ACCESS_2_TRANSFER_READ_BIT,
                        twin.image,
                        range,
                    )
                } else {
                    barriers::image_barrier(
                        backend::VK_PIPELINE_STAGE_2_COPY_BIT,
                        backend::VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        other,
                        backend::VK_ACCESS_2_SHADER_READ_BIT
                            | backend::VK_ACCESS_2_SHADER_WRITE_BIT
                            | backend::VK_ACCESS_2_TRANSFER_READ_BIT
                            | backend::VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        twin.image,
                        range,
                    )
                };
                n += 1;
            }
        } else {
            imgs[0] = if into_copy {
                barriers::image_barrier(
                    zs,
                    backend::VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                    backend::VK_PIPELINE_STAGE_2_COPY_BIT,
                    backend::VK_ACCESS_2_TRANSFER_READ_BIT,
                    depth.image,
                    att.range(ds_aspect),
                )
            } else {
                barriers::image_barrier(
                    backend::VK_PIPELINE_STAGE_2_COPY_BIT,
                    backend::VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    zs,
                    depth_rw,
                    depth.image,
                    att.range(ds_aspect),
                )
            };
            n = 1;
        }
        barriers::emit_images(cmd, &imgs[..n]);
    };
    if ordered {
        around_copy(true);
    }
    for (twin, ds_aspect) in [
        (depth_twin, VK_IMAGE_ASPECT_DEPTH_BIT),
        (stencil_twin, VK_IMAGE_ASPECT_STENCIL_BIT),
    ] {
        let Some(twin) = twin else {
            continue;
        };
        let (src, dst, src_aspect, dst_aspect) = if to_depth {
            (twin, depth, VK_IMAGE_ASPECT_COLOR_BIT, ds_aspect)
        } else {
            (depth, twin, ds_aspect, VK_IMAGE_ASPECT_COLOR_BIT)
        };
        let region = VkImageCopy2::whole(att.level(src_aspect), att.level(dst_aspect), [extent.width, extent.height, extent.depth]);
        super::pass_time::about(|| format!("format {} {}x{}, level {} of {}, {}",
            depth.format, extent.width, extent.height, att.mip, depth.mip_levels, if to_depth { "to depth" } else { "from depth" }));
        marked(cmd, InternalSite::SyncTwin, || unsafe {
            vk.ctx.copy_image(cmd, (src.image, VK_IMAGE_LAYOUT_GENERAL), (dst.image, VK_IMAGE_LAYOUT_GENERAL), &[region]);
        });
    }
    if ordered {
        around_copy(false);
    }
    copied_all
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BoundIndexBuffer {
    pub va: u64,
    pub size: u32,
    pub format: u32,
}

const LIST_UPLOAD_CHUNK: usize = 8 << 10;
const GRAPHICS_RESOLVED: usize = 512;
const COMPUTE_RESOLVED: usize = 256;
const UNRESOLVED: u16 = u16::MAX;
const USED_PAGE_SLOTS: usize = 128;

trait ResolvedKey: Copy + PartialEq + Default {
    fn salt(&self) -> u64;
}

impl ResolvedKey for pipeline::Targets {
    #[inline]
    fn salt(&self) -> u64 {
        u64::from(self.mesh_rows)
            | (u64::from(self.masked) << 1)
            | (u64::from(self.rect) << 2)
            | (u64::from(self.mesh_statistics) << 3)
            | (u64::from(self.count) << 4)
            | (u64::from(self.topology_type) << 8)
            | (u64::from(self.mesh_table) << 12)
            | (u64::from(self.depth) << 16)
    }
}

impl ResolvedKey for bool {
    #[inline]
    fn salt(&self) -> u64 {
        u64::from(*self)
    }
}

#[cfg(test)]
impl ResolvedKey for u32 {
    #[inline]
    fn salt(&self) -> u64 {
        u64::from(*self)
    }
}

trait ResolvedValue {
    fn may_specialize(&self) -> bool;
    fn needs_recheck(&self) -> bool;
}

impl ResolvedValue for Binding {
    #[inline]
    fn may_specialize(&self) -> bool {
        Binding::may_specialize(self)
    }

    #[inline]
    fn needs_recheck(&self) -> bool {
        Binding::needs_recheck(self)
    }
}

struct Slot<K, V = Binding> {
    pso: usize,
    key: K,
    held: Option<Arc<V>>,
}

struct Resolved<K, const N: usize, V = Binding> {
    slots: Box<[Slot<K, V>; N]>,
    /// 3-bit tree-PLRU state per 4-way set (up to 128 sets for N <= 512).
    plru: [u8; 128],
    occupied: [u64; 8],
    unspecialized: [u64; 8],
    active: u16,
}

impl<K: ResolvedKey, const N: usize, V: ResolvedValue> Resolved<K, N, V> {
    fn new() -> Self {
        const { assert!(N.is_power_of_two() && N >= 4 && N <= 512) };
        Self {
            slots: Box::new(std::array::from_fn(|_| Slot { pso: 0, key: K::default(), held: None })),
            plru: [0; 128],
            occupied: [0; 8],
            unspecialized: [0; 8],
            active: UNRESOLVED,
        }
    }

    #[inline]
    fn set_of(pso: usize, key: &K) -> usize {
        let mixed = (pso as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ key.salt().wrapping_mul(0x517c_c1b7_2722_0a95);
        ((mixed >> 40) as usize) & (N - 1) & !3
    }

    #[inline]
    fn word_bit(at: usize) -> (usize, u64) {
        (at >> 6, 1u64 << (at & 63))
    }

    fn held(&self, at: u16) -> Option<&V> {
        self.slots.get(usize::from(at)).and_then(|slot| slot.held.as_deref())
    }

    fn shared(&self, at: u16) -> Option<Arc<V>> {
        self.slots.get(usize::from(at)).and_then(|slot| slot.held.clone())
    }

    fn activate(&mut self, at: u16) -> Option<(&V, bool)> {
        let idx = usize::from(at);
        let held = self.slots.get(idx)?.held.as_deref()?;
        let same = self.active == at;
        self.active = at;
        Some((held, same))
    }

    fn key(&self, at: u16) -> Option<&K> {
        self.slots.get(usize::from(at)).filter(|slot| slot.held.is_some()).map(|slot| &slot.key)
    }

    #[inline]
    fn used(&mut self, at: usize) {
        let set = at >> 2;
        let way = at & 3;
        let p = self.plru[set];
        self.plru[set] = if way < 2 {
            (p & !0b011) | 0b001 | (((way ^ 1) as u8) << 1)
        } else {
            (p & !0b101) | ((((way & 1) ^ 1) as u8) << 2)
        };
    }

    #[inline]
    fn find(&mut self, pso: usize, key: &K) -> Option<u16> {
        let set = Self::set_of(pso, key);
        for at in set..set + 4 {
            let slot = &self.slots[at];
            if slot.held.is_some() && slot.pso == pso && slot.key == *key {
                self.used(at);
                return Some(at as u16);
            }
        }
        None
    }

    fn place(&mut self, pso: usize, key: K, held: Arc<V>) -> u16 {
        let set = Self::set_of(pso, &key);
        let at = (set..set + 4)
            .find(|&i| self.slots[i].held.is_none())
            .unwrap_or_else(|| {
                let p = self.plru[set >> 2];
                let way = if p & 1 == 0 {
                    ((p >> 1) & 1) as usize
                } else {
                    2 + ((p >> 2) & 1) as usize
                };
                set + way
            });
        let (w, bit) = Self::word_bit(at);
        let may_spec = held.may_specialize();
        let slot = &mut self.slots[at];
        slot.held = Some(held);
        if self.active == at as u16 {
            self.active = UNRESOLVED;
        }
        self.occupied[w] |= bit;
        if may_spec {
            self.unspecialized[w] |= bit;
        } else {
            self.unspecialized[w] &= !bit;
        }
        (slot.pso, slot.key) = (pso, key);
        self.used(at);
        at as u16
    }

    #[inline]
    fn clear_active(&mut self) {
        self.active = UNRESOLVED;
    }

    fn reset_recording(&mut self) {
        self.active = UNRESOLVED;
        for w in 0..8 {
            let mut mask = self.unspecialized[w];
            if mask == 0 {
                continue;
            }
            let base = w << 6;
            let mut drop_mask = 0u64;
            while mask != 0 {
                let bit = mask & mask.wrapping_neg();
                let at = base + mask.trailing_zeros() as usize;
                mask ^= bit;
                if self.slots[at].held.as_deref().is_some_and(V::needs_recheck) {
                    self.slots[at].held = None;
                    drop_mask |= bit;
                }
            }
            if drop_mask != 0 {
                self.unspecialized[w] &= !drop_mask;
                self.occupied[w] &= !drop_mask;
            }
        }
    }

    fn clear(&mut self) {
        self.active = UNRESOLVED;
        self.plru = [0; 128];
        self.unspecialized = [0; 8];
        for w in 0..8 {
            let mut mask = self.occupied[w];
            if mask == 0 {
                continue;
            }
            self.occupied[w] = 0;
            let base = w << 6;
            while mask != 0 {
                let at = base + mask.trailing_zeros() as usize;
                mask &= mask - 1;
                self.slots[at].held = None;
            }
        }
    }
}

const DYN_VIEWPORT: u16 = 1 << 0;
const DYN_SCISSOR: u16 = 1 << 1;
const DYN_TOPOLOGY: u16 = 1 << 2;
const DYN_CULL: u16 = 1 << 3;
const DYN_BLEND: u16 = 1 << 4;
const DYN_STENCIL: u16 = 1 << 5;
const DYN_DEPTH_BOUNDS: u16 = 1 << 6;
const DYN_DEPTH_BIAS: u16 = 1 << 7;
const DYN_DRAW: u16 = 1 << 8;
const DYN_VRS: u16 = 1 << 9;
const DYN_ALL: u16 = u16::MAX;

struct PipelineRef(std::ptr::NonNull<pipeline::PipelineState>);

impl PipelineRef {
    fn new(this: This) -> Self {
        let ptr = std::ptr::NonNull::new(this.cast_mut().cast()).expect("a selected pipeline");
        object::add_ref(this);
        Self(ptr)
    }
}

impl std::ops::Deref for PipelineRef {
    type Target = pipeline::PipelineState;

    fn deref(&self) -> &Self::Target {
        unsafe { self.0.as_ref() }
    }
}

impl Drop for PipelineRef {
    fn drop(&mut self) {
        object::release_through_table(self.0.as_ptr().cast());
    }
}

struct BindPoint {
    pso: Option<PipelineRef>,
    serial: usize,
    bound: Option<BoundId>,
    resolved: u16,
    has_vertex: bool,
    mesh_user: Option<pipeline::StageUser>,
    cull: (u32, u32),
    depth_bounds: bool,
    vrs_mode: pipeline::VrsMode,
    depth_bias: (f32, f32, f32),
    root_obj: usize,
    root: RootPlan,
    param_bases: [u8; 64],
    spill_va: u64,
    spill_dirty: bool,
    given: u64,
}

impl BindPoint {
    fn clear_pipeline(&mut self) {
        self.pso = None;
        self.serial = 0;
        self.resolved = UNRESOLVED;
    }
}

impl Default for BindPoint {
    fn default() -> Self {
        Self {
            pso: None,
            serial: 0,
            bound: None,
            resolved: UNRESOLVED,
            has_vertex: false,
            mesh_user: None,
            cull: (0, 0),
            depth_bounds: false,
            vrs_mode: pipeline::VrsMode::Auto,
            depth_bias: (0.0, 0.0, 0.0),
            root_obj: 0,
            root: RootPlan::new(None, 0),
            param_bases: [u8::MAX; 64],
            spill_va: 0,
            spill_dirty: false,
            given: 0,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct AppliedDynamic {
    viewports: [VkViewport; 16],
    viewport_count: usize,
    scissors: [VkRect2D; 16],
    scissor_count: usize,
    topology: Option<u32>,
    cull: Option<(u32, u32)>,
    blend: Option<[u32; 4]>,
    stencil_front: Option<u32>,
    stencil_back: Option<u32>,
    depth_bounds_enable: Option<bool>,
    depth_bounds: Option<(u32, u32)>,
    bias: Option<(u32, u32, u32)>,
    vrs: Option<[u32; 2]>,
    draw_id: u32,
    draw: Option<draw_state::DrawState>,
    fixed: bool,
}

#[inline]
fn decode_d3d12_shading_rate(rate: u32) -> [u32; 2] {
    // D3D12_SHADING_RATE encodes log2(width) in bits [3:2] and log2(height) in bits [1:0].
    // Clamp each axis to 2 (2x2 max fragment size guaranteed by Tier 1 pipeline VRS).
    let w = 1u32 << ((rate >> 2) & 3).min(1);
    let h = 1u32 << (rate & 3).min(1);
    [w, h]
}

#[inline]
fn fast_lighting_vrs_rate(
    targets: &pipeline::Targets,
    vrs_mode: pipeline::VrsMode,
    fast_lighting: bool,
) -> [u32; 2] {
    use crate::vk::ffi::VK_FORMAT_R16G16B16A16_SFLOAT;
    if !fast_lighting || targets.samples != 1 {
        return [1, 1];
    }
    match vrs_mode {
        pipeline::VrsMode::FullRes => [1, 1],
        pipeline::VrsMode::Auto => {
            // Apply 2x2 hardware VRS to rgba16f forward transparency, local/volumetric light, particle and
            // subsurface passes (1 or 2 color targets with an active depth buffer), while keeping depth
            // edges, G-buffer geometry and deferred resolves (`FullRes`) at 1x1.
            if targets.depth != 0
                && matches!(targets.count, 1 | 2)
                && targets.colors[0] == VK_FORMAT_R16G16B16A16_SFLOAT
            {
                [2, 2]
            } else {
                [1, 1]
            }
        }
    }
}

#[inline]
fn viewport_bits(v: VkViewport) -> [u32; 6] {
    [
        v.x.to_bits(),
        v.y.to_bits(),
        v.width.to_bits(),
        v.height.to_bits(),
        v.minDepth.to_bits(),
        v.maxDepth.to_bits(),
    ]
}

#[inline]
fn viewports_eq(a: &[VkViewport], b: &[VkViewport]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(&x, &y)| viewport_bits(x) == viewport_bits(y))
}

#[inline]
fn rects_eq(a: &[VkRect2D], b: &[VkRect2D]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b.iter()).all(|(x, y)| {
            x.offset.x == y.offset.x
                && x.offset.y == y.offset.y
                && x.extent.width == y.extent.width
                && x.extent.height == y.extent.height
        })
}

#[inline]
fn compute_push_words_from(
    cmd_pushed: &[u32; 64],
    threads: Option<[u32; 3]>,
) -> [u32; marks::COMPUTE_ROOT_WORDS] {
    let words = if threads.is_some() {
        marks::COMPUTE_ROOT_WORDS
    } else {
        pengvin_shader::spirv::DISPATCH_THREADS as usize
    };
    let mut root = [0u32; marks::COMPUTE_ROOT_WORDS];
    root[..words].copy_from_slice(&cmd_pushed[..words]);
    root
}

fn push_batch<const N: usize>(
    vk: &backend::VkBackend,
    cmd: VkCommandBuffer,
    previous: &mut [u32; 64],
    valid: &mut u32,
    next: &[u32; N],
) {
    const { assert!(N <= 64) };
    let bytes = (N * 4) as u32;
    if let Some((first, last)) = push_diff_range(previous, *valid, next, bytes) {
        let span = first as usize..=last as usize;
        push_words(vk, cmd, 4 * first, &next[span.clone()]);
        previous[span.clone()].copy_from_slice(&next[span]);
        *valid = (*valid).max(bytes);
    }
}

#[inline]
pub(super) fn push_diff_range<const N: usize>(cmd_pushed: &[u32; 64], valid_bytes: u32, next: &[u32; N], bytes: u32) -> Option<(u32, u32)> {
    let n = ((bytes / 4) as usize).min(64).min(N);
    if n == 0 {
        return None;
    }
    let valid = ((valid_bytes / 4) as usize).min(n);
    let mut diff = if valid < n {
        let span_mask = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        let valid_mask = if valid == 0 { 0 } else { (1u64 << valid) - 1 };
        span_mask & !valid_mask
    } else {
        0u64
    };
    let mut i = 0usize;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        use std::arch::x86_64::{
            _mm256_castsi256_ps, _mm256_cmpeq_epi32, _mm256_loadu_si256, _mm256_movemask_ps,
        };
        while i + 8 <= valid {
            unsafe {
                let a = _mm256_loadu_si256(cmd_pushed.as_ptr().add(i).cast());
                let b = _mm256_loadu_si256(next.as_ptr().add(i).cast());
                let eq = _mm256_cmpeq_epi32(a, b);
                let eq_mask = _mm256_movemask_ps(_mm256_castsi256_ps(eq)) as u32;
                diff |= u64::from((!eq_mask) & 0xff) << i;
            }
            i += 8;
        }
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        use std::arch::x86_64::{
            _mm_castsi128_ps, _mm_cmpeq_epi32, _mm_loadu_si128, _mm_movemask_ps,
        };
        while i + 4 <= valid {
            unsafe {
                let a = _mm_loadu_si128(cmd_pushed.as_ptr().add(i).cast());
                let b = _mm_loadu_si128(next.as_ptr().add(i).cast());
                let eq = _mm_cmpeq_epi32(a, b);
                let eq_mask = _mm_movemask_ps(_mm_castsi128_ps(eq)) as u32;
                diff |= u64::from((!eq_mask) & 0xf) << i;
            }
            i += 4;
        }
    }
    while i < valid {
        if next[i] != cmd_pushed[i] {
            diff |= 1u64 << i;
        }
        i += 1;
    }
    if diff == 0 {
        None
    } else {
        Some((diff.trailing_zeros(), 63 - diff.leading_zeros()))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct RootPlan {
    material_words: u32,
    spill: u32,
    end: u8,
    first_heap: u8,
    inline_heaps: u8,
    spilled_heaps: u8,
}

impl RootPlan {
    fn new(layout: Option<&RootLayout>, flags: u32) -> Self {
        let indexed = flags & 0xc00;
        let count = indexed.count_ones() as u8;
        let memory = layout.is_some_and(|l| l.memory);
        let mut material_words = 0;
        if let Some(layout) = layout && backend::initialized().is_some() {
            let host = backend::shader_target();
            if host.nvk_ir && host.lane_ir && host.tunes(20) {
                for param in &layout.params {
                    if param.kind == crate::root_signature::PARAM_32BIT_CONSTANTS
                        && let RootLocation::UserSgpr(at) = param.location
                    {
                        for word in at..at.saturating_add(param.dwords).min(pengvin_shader::spirv::ROOT_SHIFTS - 32) {
                            material_words |= 1 << word;
                        }
                    }
                }
            }
        }
        Self {
            material_words,
            spill: layout.map_or(0, |l| l.spill_dwords),
            end: layout.map_or(u8::MAX, |l| l.end.min(u8::MAX as u32) as u8),
            first_heap: u8::from(indexed == 0x800),
            inline_heaps: if memory { 0 } else { count },
            spilled_heaps: if memory { count } else { 0 },
        }
    }

    fn spills(self) -> bool {
        self.spill != 0 || self.spilled_heaps != 0
    }

    fn stage_word(self, at: u8, user: &[u32], heaps: [u32; 2]) -> Option<u32> {
        if at < 2 && self.spills() {
            return None;
        }
        if self.inline_heaps != 0 {
            if self.end == u8::MAX {
                return None;
            }
            if let Some(heap) = at.checked_sub(self.end).filter(|&heap| heap < self.inline_heaps) {
                return heaps.get(usize::from(heap)).copied();
            }
        }
        user.get(usize::from(at)).copied()
    }

    fn heap_words(self, heaps: [u64; 2]) -> [u32; 2] {
        [heaps[usize::from(self.first_heap)] as u32, heaps[1] as u32]
    }
}

#[repr(C)]
pub(crate) struct CommandList {
    // --- Exact Xbox ABI Header: put == limit == 0 forces out-of-line vtable calls ---
    object: Object,
    kind: u32,
    put: *mut u32,
    limit: *mut u32,
    limit_draw: *mut u32,
    limit_api: *mut u32,
    unbiased: *mut u32,
    reserved: [u32; 64],
    cpu: [u8; 4],
    graphics_headers: [u32; 128],
    compute_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    newer: [u32; 256],

    allocator: This,
    cmd: VkCommandBuffer,
    closed: bool,
    recording_error: HRESULT,
    rendering: bool,
    hud: super::floating_ui::Writes,
    twin_same: Option<TwinSame>,
    targets: pipeline::Targets,

    graphics: BindPoint,
    compute: BindPoint,
    compute_variant: Option<ComputeVariant>,
    graphics_layout: Option<Arc<RootLayout>>,
    compute_layout: Option<Arc<RootLayout>>,
    graphics_user: [u32; USER_DATA],
    compute_user: [u32; USER_DATA],
    descriptor_heaps: [u64; 2],
    roots: Box<roots::RootBuffers>,
    cmd_pushed: [u32; 64],
    cmd_pushed_bytes: u32,
    cmd_pushed_pso: usize,
    heap_seen: Option<u32>,
    mesh_rows: Option<MeshRows>,
    depth: depth::Pending,
    leaves: leaves::Pending,
    rows: rows::Pending,
    table_jobs: tables::Jobs,
    materials: Vec<materials::Material>,
    hits: Vec<hits::Held>,
    launches: launches::Launches,
    swarms: swarm::Swarms,
    plan: Option<Box<plan::Plan>>,
    mesh_shape: Option<[u32; pengvin_shader::spirv::MESH_SHAPE as usize]>,
    joined: joined::Joined,
    measured: Option<measured::Measured>,
    instead: Option<(Arc<Binding>, [u32; 2])>,
    counts_unread: bool,
    mesh_batch: MeshBatch,
    unread_mesh: Option<DrawCall>,
    applied_dynamic: AppliedDynamic,
    dynamic_dirty: u16,
    upload_cur: [(usize, usize); 2],

    vertex_buffers: [[u32; 4]; VB_SLOTS],
    vertex_buffer_sizes: [u32; VB_SLOTS],
    vb_table_va: u64,
    vb_dirty: bool,
    index_buffer: BoundIndexBuffer,
    ib_dirty: bool,
    /// Distant shadows were traced here and may still have to be filtered.
    shadows_traced: bool,

    rtvs: [Option<BoundAttachment>; 8],
    rtv_count: usize,
    dsv: Option<BoundAttachment>,
    has_rtv: bool,
    targets_dirty_cleared: bool,

    viewports: [VkViewport; 16],
    viewport_count: usize,
    scissors: [VkRect2D; 16],
    scissor_count: usize,
    /// `None` while the title's topology is the console's rect list and the card has none.
    topology: Option<u32>,
    rect_stage: bool,
    blend_constants: [f32; 4],
    stencil_ref_front: u32,
    stencil_ref_back: u32,
    sample_mask: u64,
    pipeline_after_mask: bool,
    quad_hidden: u8,
    /// The mask `vkCmdSetQuadMaskPENGVIN` last gave `cmd`. It is set back to every sample only where `cmd`
    /// begins: ClearState and our own recordings into `cmd` leave the card's mask as it was.
    quad_on_card: Option<u64>,
    depth_bounds_min: f32,
    depth_bounds_max: f32,
    depth_bias: Option<(f32, f32, f32)>,
    shading_rate: [u32; 2],
    /// True when the Vulkan device enabled `VK_KHR_fragment_shading_rate` (`cmd_set_fragment_shading_rate`).
    vrs_active: bool,
    /// Snapshot of `settings().fast_lighting` refreshed at list reset / `ClearState`.
    fast_lighting: bool,

    #[cfg(feature = "frame-work")]
    work: Option<Box<work::List>>,
    #[cfg(feature = "frame-work")]
    witness: Option<Arc<witness::Log>>,
    draws_recorded: u64,
    dispatches_recorded: u64,
    calls: u32,
    pass: u64,
    recording: u64,
    queries: commands::Queries,
    boxes: boxes::Boxes,
    predicate: commands::Predicate,
    restart: Option<bool>,
    gates: Vec<(usize, Hold)>,
    batch: Option<commands::Batch>,
    overdue: Vec<commands::Batch>,
    builds: Vec<crate::host_rt::OwnedBuild>,
    spare_records: Vec<commands::Recorded>,
    stream_rows: commands::StreamRows,
    seg_work: bool,
    opened: Vec<(VkCommandBuffer, u64)>,
    dirty_stages: barriers::DirtyStages,
    pending_clears: Vec<PendingClear>,
    used_pages: [u64; USED_PAGE_SLOTS],
    compute_resolved: Resolved<bool, COMPUTE_RESOLVED>,
    graphics_resolved: Resolved<pipeline::Targets, GRAPHICS_RESOLVED>,
    resolved_epoch: u64,
    readback: ReadbackListState,
    binds: Arc<super::last_binds::Binds>,
    pen: Pen,
    c2_pass: Option<BoundAttachment>,
    c2_clears: Vec<super::c2::Initialization>,
    foreign: bool,
    read_depth: Option<BoundAttachment>,
    aside: std::sync::atomic::AtomicU32,
}

const _: () = assert!(offset_of!(CommandList, put) == 0x18);
const _: () = assert!(offset_of!(CommandList, limit) == 0x20);
const _: () = assert!(offset_of!(CommandList, cpu) == 0x140);
const _: () = assert!(offset_of!(CommandList, graphics_headers) == 0x144);
const _: () = assert!(offset_of!(CommandList, compute_headers) == 0x344);
const _: () = assert!(offset_of!(CommandList, pipeline_shadow) == 0x544);

unsafe impl Send for CommandList {}

static SHADOW_DRAWS_SAVED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn shadow_draws_saved() -> Option<u64> {
    (pengvin_probe::ON && super::SHADOW_BATCH.load(std::sync::atomic::Ordering::Relaxed))
        .then(|| SHADOW_DRAWS_SAVED.load(std::sync::atomic::Ordering::Relaxed))
}

#[derive(Default)]
struct MeshBatch {
    plan: Option<template::Program>,
    dirty: u32,
    invalid: bool,
    emit: Option<backend::PFN_vkCmdDrawMeshBatchPENGVIN>,
    draws: Vec<backend::MeshBatchDraw>,
    constants: Vec<u32>,
    serial: usize,
    resolved: u16,
    quad_mask: u64,
}

impl MeshBatch {
    fn flush(&mut self, cmd: VkCommandBuffer) {
        let Some(emit) = self.emit.take() else { return };
        unsafe { emit(cmd, self.draws.len() as u32, self.draws.as_ptr(), self.constants.as_ptr()) };
        self.draws.clear();
        self.constants.clear();
    }
}

struct MeshRows {
    vk: &'static backend::VkBackend,
    address: u64,
    grid: Option<commands::MeshGrid>,
    quad_mask: u64,
    resolved: u16,
    serial: usize,
    count: u32,
    tag: u32,
    words: [u32; 64],
}

fn list<'a>(this: This) -> &'a mut CommandList {
    let l = compute_state(this);
    l.flush_compute_pass();
    l
}

fn compute_state<'a>(this: This) -> &'a mut CommandList {
    let l = staging(this);
    if l.boxes.pending() || l.mesh_rows.is_some() || l.mesh_batch.emit.is_some() || l.rows.any() || l.leaves.any() {
        l.flush_mesh_rows();
    }
    l
}

fn staging<'a>(this: This) -> &'a mut CommandList {
    let l = settled(this);
    l.seg_work = true;
    l
}

fn settled<'a>(this: This) -> &'a mut CommandList {
    aside::settle(this);
    let list = unsafe { &mut *(this as *mut CommandList) };
    if !list.builds.is_empty() {
        let builds = std::mem::take(&mut list.builds);
        record_joined(this, &builds);
    }
    if pengvin_probe::ON {
        list.called();
    }
    list
}

/// The title splits one frame's structures over calls of 16 at most. They are kept back until its next other call on the
/// list, so that one command builds them all and the card works on them together.
pub(crate) fn join_builds(this: This, builds: Vec<crate::host_rt::OwnedBuild>) {
    aside::settle(this);
    let list = unsafe { &mut *(this as *mut CommandList) };
    if list.cmd == 0 || list.closed {
        return;
    }
    if pengvin_probe::ON {
        list.called();
    }
    #[cfg(feature = "frame-work")]
    list.witness_builds(&builds);
    if list.builds.is_empty() {
        list.builds = builds;
    } else {
        list.builds.extend(builds);
    }
}

#[cold]
fn record_joined(this: This, builds: &[crate::host_rt::OwnedBuild]) {
    crate::host_rt::record_builds_runtime(this.cast_mut().cast(), builds);
}

pub(crate) fn record_foreign<R>(this: This, name: [u8; 4], part: u32, f: impl FnOnce(VkCommandBuffer) -> R) -> Option<R> {
    between_calls(this)?.plainly(|l| l.record_between(name, part, crate::d3d12x::sync::memory_barrier, f))
}

/// Whether the title's list is being recorded for the card's graphics queue.
pub(crate) fn on_graphics_queue(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // Its reset may still be under way on the barrier thread.
    aside::settle(this);
    let list = unsafe { &*this.cast::<CommandList>() };
    // Only while it is recorded is its allocator sure to be there.
    list.cmd != 0 && !list.closed && backend::get().is_some_and(|vk| list.on_graphics_queue(vk))
}

/// Records `f` with `order` before and after it: what waits for `f` beyond that waits in the title's own barriers.
pub(crate) fn record_ordered<R>(
    this: This,
    name: [u8; 4],
    part: u32,
    builds: &[crate::host_rt::OwnedBuild],
    order: impl Fn(VkCommandBuffer),
    f: impl FnOnce(VkCommandBuffer) -> R,
) -> Option<R> {
    let l = between_calls(this)?;
    if l.planned() {
        return Some(l.structures(builds, f));
    }
    let out = l.record_between(name, part, order, f);
    l.dirty_stages.mark(barriers::DirtyStages::COMPUTE | barriers::DirtyStages::TRANSFER);
    Some(out)
}

fn between_calls<'a>(this: This) -> Option<&'a mut CommandList> {
    if this.is_null() {
        return None;
    }
    let l = list(this);
    if l.cmd == 0 || l.closed {
        return None;
    }
    l.run_batch();
    l.end_rendering();
    Some(l)
}

pub(super) fn append_recording(
    this: This,
    batch: &mut Vec<VkCommandBuffer>,
    mut split: impl FnMut(Vec<VkCommandBuffer>, Hold),
) -> u64 {
    if !this.is_null() {
        aside::settle(this);
    }
    let Some(l) = (unsafe { this.cast::<CommandList>().as_ref() }) else {
        return 0;
    };
    if !l.closed || l.opened.is_empty() {
        static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
            tracing::error!(closed = l.closed, error = format_args!("{:#x}", l.recording_error), kind = l.kind, "a list the title hands in is not run, with every value it writes");
        }
        return 0;
    }
    l.roots.sent();
    l.hud.submit();
    for clear in &l.c2_clears {
        clear.submit();
    }
    let mut start = 0;
    for &(end, ref hold) in &l.gates {
        batch.extend(l.opened[start..end].iter().map(|&(cmd, _)| cmd));
        split(std::mem::take(batch), hold.clone());
        start = end;
    }
    batch.extend(l.opened[start..].iter().map(|&(cmd, _)| cmd));
    l.draws_recorded
}

/// `D3d12GraphicsCommandList6_DispatchMesh` reports "ThreadGroupCountY and Z should be 1" and
/// emits a packet (0x4003d500, `xgs12_pc_xs+0xab700`) that carries x and the payload address only.
fn console_mesh_groups(x: u32, _y: u32, _z: u32) -> [u32; 3] {
    [x, 1, 1]
}

impl Drop for CommandList {
    fn drop(&mut self) {
        aside::settle(std::ptr::from_mut(self).cast());
        self.abandon();
    }
}

impl CommandList {
    fn on_graphics_queue(&self, vk: &backend::VkBackend) -> bool {
        self.kind == 0 && allocator(self.allocator).and_then(CommandAllocator::family) == Some(vk.queue_family(QueueKind::Graphics))
    }

    fn barrier_queue(&self) -> QueueKind {
        let kind = QueueKind::from_d3d12(self.kind).unwrap_or(QueueKind::Graphics);
        backend::get().map_or(kind, |vk| vk.barrier_queue_kind(kind))
    }

    fn record_between<R>(&mut self, name: [u8; 4], part: u32, order: impl Fn(VkCommandBuffer), f: impl FnOnce(VkCommandBuffer) -> R) -> R {
        self.rest();
        order(self.cmd);
        let cmd = self.cmd;
        self.pen.own(cmd, name, part);
        if name == *b"UPSC" {
            super::pass_time::inner(cmd, super::pass_time::Inner::Upscaler);
        }
        let out = self.pen.lend(|| f(cmd));
        self.rest();
        order(self.cmd);
        if crate::um::shared() && crate::host_rt::active() {
            self.dirty_stages.mark(barriers::DirtyStages::TRANSFER);
        }
        self.reset_cmd_vulkan_state();
        self.seg_work = true;
        out
    }

    fn abandon(&mut self) {
        self.c2_clears.clear();
        self.depth.abandon();
        self.leaves.abandon();
        self.rows.abandon();
        self.table_jobs.clear();
        #[cfg(feature = "frame-work")]
        if self.work.take().is_some() && !self.closed {
            for &(cmd, _) in &self.opened {
                crate::vk::recorded::take(cmd);
            }
        }
        crate::d3d12x::sync::abandon_list(&mut self.opened);
        self.gates.clear();
    }

    pub(super) fn open(&mut self, cmd: VkCommandBuffer) {
        self.pen = if self.planned() { Pen::default() } else { Pen::list() };
        self.pen.begin(cmd);
        let turn = match self.opened.first() {
            None => super::sync::opened(cmd),
            Some(&(_, start)) => super::sync::opened_in(cmd, Some(start)),
        };
        #[cfg(feature = "frame-work")]
        if let Some(log) = &mut self.work {
            log.open(cmd);
            if !self.opened.is_empty() {
                log.add(cmd, Input::NewBuffer);
            }
        }
        self.opened.push((cmd, turn));
    }

    fn record_result(&mut self, result: Result<(), backend::VkResult>) -> bool {
        let Err(res) = result else { return true };
        tracing::error!(res, kind = self.kind, "command list: the driver refused the recording");
        super::queue::count_refused(res);
        self.recording_error = match res {
            backend::VK_ERROR_OUT_OF_HOST_MEMORY | backend::VK_ERROR_OUT_OF_DEVICE_MEMORY => object::E_OUTOFMEMORY,
            _ => E_INVALIDARG,
        };
        if res == backend::VK_ERROR_DEVICE_LOST {
            super::report_failure("VK_ERROR_DEVICE_LOST recording a command list", true);
        }
        false
    }

    fn begin(&self, vk: &backend::VkBackend, cmd: VkCommandBuffer) -> Result<(), backend::VkResult> {
        if self.planned() {
            crate::vk::tape::open_reel(cmd);
            return Ok(());
        }
        self.begin_plain(vk, cmd)
    }

    fn begin_plain(&self, vk: &backend::VkBackend, cmd: VkCommandBuffer) -> Result<(), backend::VkResult> {
        vk.try_begin_command_buffer_for(cmd, self.owner(), || {
            let family = allocator(self.allocator).and_then(CommandAllocator::family)?;
            if !vk.supports_clock_query(family) {
                return None;
            }
            super::sync::clock_query_recorded(cmd);
            Some(family)
        })
    }

    fn continuation(&self, vk: &backend::VkBackend) -> Option<VkCommandBuffer> {
        let cmd = allocator(self.allocator)?.acquire_cmd();
        if cmd == 0 {
            return None;
        }
        match self.begin(vk, cmd) {
            Ok(()) => Some(cmd),
            Err(res) => {
                if res == backend::VK_ERROR_DEVICE_LOST {
                    super::report_failure("VK_ERROR_DEVICE_LOST continuing a command list", true);
                }
                None
            }
        }
    }

    fn note_readback_image(&mut self, img: backend::VkImage) {
        if super::readback::has_targets() && super::readback::is_target(img) {
            self.readback.written(img);
        }
    }

    fn overwritten(&mut self, va: u64, image: backend::VkImage) {
        textures::clear_dirty(va, image);
        self.note_readback_image(image);
    }

    fn note_compute_uav_readbacks(&mut self) {
        let Some(layout) = self.compute_layout.as_deref() else {
            return;
        };
        self.readback.dispatch(
            layout,
            &self.compute_user,
            self.compute.given,
            crumbs::peek,
            super::readback::image_at_va,
            super::readback::image_for_uav_descriptor,
            super::readback::note_uav_range_cut,
        );
    }

    fn note_image_writes(&mut self, pso: &pipeline::PipelineState, graphics: bool) {
        let Some(writes) = pso.image_writes() else {
            self.readback.unsure = true;
            if !graphics {
                self.note_compute_uav_readbacks();
            }
            return;
        };
        self.readback.unsure |= writes.elsewhere;
        if writes.slots.is_empty() && writes.words.is_empty() {
            return;
        }
        let root = self.point(graphics).root;
        let heaps = root.heap_words(self.descriptor_heaps);
        let user = self.user(graphics);
        let word = |at: u8| root.stage_word(at, user, heaps);
        let mut found = smallvec::SmallVec::<[backend::VkImage; 8]>::new();
        let mut unsure = false;
        for &(sgpr, offset) in &writes.slots {
            let mut raw = [0; 32];
            match word(sgpr) {
                Some(0) => {}
                Some(base) if crumbs::peek(u64::from(base) + u64::from(offset), &mut raw) => {
                    let words = std::array::from_fn(|i| u32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap()));
                    found.extend(super::readback::image_for_uav_descriptor(&words));
                }
                _ => unsure = true,
            }
        }
        for (first, words) in &writes.words {
            let read = |at| {
                let mut raw = [0; 4];
                crumbs::peek(at, &mut raw).then(|| u32::from_le_bytes(raw))
            };
            match pengvin_shader::gfx10::samplers::resolve(words, |r| word(r.checked_sub(*first)?), read) {
                Ok(words) => found.extend(super::readback::image_for_uav_descriptor(&words)),
                Err(_) => unsure = true,
            }
        }
        self.readback.unsure |= unsure;
        for image in found {
            self.readback.shown(image);
        }
    }

    fn record_readbacks(&mut self) {
        if self.cmd != 0 && let Some(ended_loops) = super::loop_cap::owed() {
            self.readback.values.push(ended_loops);
        }
        let known = self.readback.known();
        let compute = self.kind != 3;
        let read = self.plan_readbacks();
        self.record_readbacks_with(
            super::readback::has_targets,
            super::readback::uav_targets,
            |cmd, values| {
                if let Some(vk) = backend::get() {
                    super::readback::record_values_for_cmd(vk, cmd, values);
                }
            },
            |cmd, marked, audit| {
                if let Some(vk) = backend::get() {
                    super::readback::record_copies_marked_for_cmd(vk, cmd, marked, audit, compute, &known);
                }
            },
        );
        if let Some(uses) = read {
            self.seal_after(uses);
        }
    }

    fn plan_readbacks(&mut self) -> Option<Uses> {
        if !self.planned() || self.cmd == 0 || self.readback.is_empty() {
            return None;
        }
        self.stray();
        let mut uses = Uses::default();
        for &(at, bytes) in &self.readback.values {
            uses.add(at, bytes, plan::RETILES, false);
        }
        let marked = self.readback.written.iter().chain(&self.readback.dispatch_only);
        let spans: Option<Vec<_>> = marked.map(|&image| super::readback::memory_of(image)).collect();
        if spans.is_none() || self.readback.null_uav_barrier {
            uses.unnamed(plan::RETILES, false);
        }
        for (start, end) in spans.into_iter().flatten() {
            uses.add(start, end - start, plan::RETILES, true);
        }
        Some(uses)
    }

    fn record_readbacks_with(
        &mut self,
        has_targets: impl FnOnce() -> bool,
        uav_targets: impl FnOnce() -> Vec<backend::VkImage>,
        record_values: impl FnOnce(VkCommandBuffer, &[(u64, u64)]),
        record_copies: impl FnOnce(VkCommandBuffer, &[(backend::VkImage, bool)], bool),
    ) {
        if self.cmd != 0 && !self.readback.values.is_empty() {
            record_values(self.cmd, &self.readback.values);
        }
        self.readback.values.clear();
        if self.cmd == 0 || !has_targets() {
            self.readback.clear();
            return;
        }
        let marked = self.readback.finish(uav_targets);
        let audit = std::mem::take(&mut self.readback.audit);
        if audit || !marked.is_empty() {
            record_copies(self.cmd, &marked, audit);
        }
        debug_assert!(self.readback.is_empty());
    }

    fn reset_state(&mut self, alloc: This, initial_pso: This) {
        self.abandon();
        self.roots.reset();
        #[cfg(feature = "frame-work")]
        { self.work = work::List::new(self.kind); self.witness = witness::Log::begin(); }
        self.readback.clear();
        self.readback.exact = EXACT_READBACKS.on();
        self.batch = None;
        self.overdue.clear();
        self.spare_records.clear();
        self.stream_rows.reset();
        self.allocator = alloc;
        self.upload_cur = [(0, 0); 2];
        self.used_pages = [0; USED_PAGE_SLOTS];
        let epoch = pipeline::release_epoch();
        if epoch != self.resolved_epoch {
            self.compute_resolved.clear();
            self.graphics_resolved.clear();
            self.resolved_epoch = epoch;
        } else {
            self.compute_resolved.reset_recording();
            self.graphics_resolved.reset_recording();
        }
        self.put = std::ptr::null_mut();
        self.limit = std::ptr::null_mut();
        self.limit_draw = std::ptr::null_mut();
        self.limit_api = std::ptr::null_mut();
        self.unbiased = std::ptr::null_mut();
        self.closed = false;
        self.recording_error = S_OK;
        self.rendering = false;
        self.hud.clear();
        self.pending_clears.clear();
        self.c2_pass = None;
        self.read_depth = None;
        self.twin_same = None;
        self.targets = pipeline::Targets::default();
        self.reset_api_state();
        self.reset_cmd_vulkan_state();
        self.draws_recorded = 0;
        self.dispatches_recorded = 0;
        self.binds.began();
        self.seg_work = false;
        self.counts_unread = false;
        self.reset_commands();
        if self.kind == 1 {
            warn_once!("bundle command lists are not supported: their commands are not recorded");
            self.cmd = 0;
            return;
        }
        self.plan = self.wants_plan().then(|| self.plan.take().unwrap_or_default());
        if self.plan.is_some() {
            super::heap::keep_tables_in_ram();
        }
        if let Some(plan) = &mut self.plan {
            plan.reset();
        }
        self.cmd = allocator(alloc).map_or(0, CommandAllocator::acquire_cmd);
        if self.cmd != 0 && self.planned() && !crate::vk::tape::reels(self.cmd) {
            warn_once!("a list cannot be planned with this driver or probe: it is recorded as the title gives it");
            self.plan = None;
        }
        if self.cmd == 0 && allocator(alloc).and_then(CommandAllocator::family).is_some() {
            self.recording_error = object::E_OUTOFMEMORY;
            return;
        }
        if self.cmd != 0
            && let Some(vk) = backend::get()
        {
            self.calls = 0;
            self.recording = pengvin_probe::id();
            if !self.record_result(self.begin(vk, self.cmd)) {
                self.cmd = 0;
                return;
            }
            self.quad_on_card = self.fresh_mask();
            self.open(self.cmd);
        }
        if !initial_pso.is_null() {
            self.set_pipeline(initial_pso);
        }
    }

    fn owner(&self) -> u64 {
        self.recording
    }

    #[inline]
    fn called(&mut self) {
        if self.closed || self.cmd == 0 {
            return;
        }
        self.calls = self.calls.wrapping_add(1);
        if !self.planned() || self.rendering {
            crate::vk::probe::tag(self.cmd, self.calls);
        }
    }

    fn pass_begins(&mut self, depth_attachment: Option<BoundAttachment>) {
        if !pengvin_probe::attached() {
            return;
        }
        let (mut width, mut height, mut colors) = (u32::MAX, u32::MAX, 0u64);
        for (at, rtv) in self.rtvs[..self.rtv_count].iter().enumerate() {
            if let Some(rtv) = rtv.filter(BoundAttachment::drawn) {
                (width, height) = (width.min(rtv.width), height.min(rtv.height));
                colors |= u64::from(rtv.dxgi_format as u8) << (8 * at.min(7));
            }
        }
        let depth = depth_attachment.filter(BoundAttachment::drawn).map_or(0, |dsv| {
            (width, height) = (width.min(dsv.width), height.min(dsv.height));
            dsv.dxgi_format
        });
        if width == u32::MAX {
            (width, height) = (0, 0);
        }
        let id = pengvin_probe::id();
        self.pass = id;
        let list = crate::vk::probe::list_of(self.cmd);
        pengvin_probe::emit!(Pass { id, list, first: self.calls, width, height, colors, depth });
    }

    fn pass_ends(&mut self) {
        let pass = std::mem::take(&mut self.pass);
        if pass != 0 {
            pengvin_probe::emit!(PassEnd { pass, end: self.calls });
        }
    }

    fn reset_api_state(&mut self) {
        self.graphics = BindPoint::default();
        self.compute = BindPoint::default();
        self.compute_variant = None;
        self.graphics_layout = None;
        self.compute_layout = None;
        self.graphics_user = [0; USER_DATA];
        self.compute_user = [0; USER_DATA];
        self.descriptor_heaps = [0; 2];
        self.cmd_pushed_pso = 0;
        self.dynamic_dirty = DYN_ALL;
        self.vertex_buffers = [[0; 4]; VB_SLOTS];
        self.vertex_buffer_sizes = [0; VB_SLOTS];
        self.vb_table_va = 0;
        self.vb_dirty = true;
        self.index_buffer = BoundIndexBuffer::default();
        self.mesh_shape = None;
        self.ib_dirty = true;
        self.rtvs = [None; 8];
        self.rtv_count = 0;
        self.dsv = None;
        self.has_rtv = false;
        self.targets_dirty_cleared = false;
        self.targets = pipeline::Targets::default();
        self.viewport_count = 0;
        self.scissor_count = 0;
        self.topology = Some(backend::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
        self.rect_stage = false;
        self.blend_constants = [1.0; 4];
        self.stencil_ref_front = 0;
        self.stencil_ref_back = 0;
        self.sample_mask = sample_mask::ALL;
        self.pipeline_after_mask = false;
        self.quad_hidden = 0;
        self.depth_bounds_min = 0.0;
        self.depth_bounds_max = 1.0;
        self.depth_bias = None;
        self.shading_rate = [1, 1];
        self.vrs_active = backend::get().is_some_and(|vk| vk.fns.cmd_set_fragment_shading_rate.is_some());
        self.fast_lighting = crate::settings::settings().fast_lighting;
        if !self.vrs_active {
            self.dynamic_dirty &= !DYN_VRS;
        }
        self.restart = None;
    }

    #[inline]
    fn mark_used_page64(&mut self, va: u64) {
        if va == 0 {
            return;
        }
        let page = va >> 16;
        let slot = ((page ^ (page >> 7)) as usize) & (USED_PAGE_SLOTS - 1);
        if self.used_pages[slot] != page {
            self.used_pages[slot] = page;
            crate::um::used("a page a recorded call names", va, 1);
        }
    }

    #[inline]
    fn mark_used_range(&mut self, va: u64, len: u64) {
        if va == 0 {
            return;
        }
        let end = va.saturating_add(len.max(1) - 1);
        if (va >> 16) == (end >> 16) {
            self.mark_used_page64(va);
        } else {
            crate::um::used("a range a recorded call names", va, len);
        }
    }

    fn alloc_list_upload(&mut self, writer: Writer, bytes: usize, align: usize) -> u64 {
        let cur = &mut self.upload_cur[writer as usize];
        let align = align.max(16).next_power_of_two();
        let size = bytes.max(16);
        if cur.0 != 0 {
            let at = cur.0.next_multiple_of(align);
            if at.checked_add(size).is_some_and(|e| e <= cur.1) {
                cur.0 = at + size;
                return at as u64;
            }
        }
        if size <= LIST_UPLOAD_CHUNK / 2
            && align <= 256
            && let Some(a) = allocator(self.allocator)
            && let Some(base) = a.bump(writer, LIST_UPLOAD_CHUNK, 256)
        {
            let base = base as usize;
            let at = base.next_multiple_of(align);
            *cur = (at + size, base + LIST_UPLOAD_CHUNK);
            return at as u64;
        }
        allocator(self.allocator).and_then(|a| a.bump(writer, bytes, align)).unwrap_or(0)
    }

    fn transient(&mut self, bytes: usize) -> u64 {
        self.alloc_list_upload(Writer::Cpu, bytes, 256)
    }

    fn gpu_output(&mut self, bytes: usize) -> u64 {
        self.alloc_list_upload(Writer::Gpu, bytes, 256)
    }

    pub(crate) fn end_rendering(&mut self) {
        self.leave_pass(true);
    }

    pub(crate) fn pause_rendering(&mut self) {
        self.leave_pass(false);
    }

    fn pause_rendering_keep_clears(&mut self) {
        self.seg_work = true;
        if self.rendering {
            self.close_pass();
        }
    }

    fn flush_pending_clears(&mut self) {
        // Packed clears already reached the native image. Any work touching it outside a pass flushes pending clears first.
        self.pending_clears.retain(|pc| pc.att.packed4.is_none());
        if self.pending_clears.is_empty() {
            return;
        }
        let clears = std::mem::take(&mut self.pending_clears);
        if self.cmd == 0 {
            return;
        }
        let Ok(ctx) = VkContext::global() else {
            return;
        };
        self.stray();
        let mut rest = &clears[..];
        while !rest.is_empty() {
            let (pass, after) = rest.split_at(clears_in_one_pass(rest));
            rest = after;
            let (w, h, layers, _) = pass[0].shape();
            let mut colors = [attachment(VK_NULL_HANDLE, None); 8];
            let mut color_count = 0usize;
            let (mut depth, mut stencil) = (None, None);
            for pc in pass {
                if pc.depth {
                    let (d, s) = depth_stencil(pc.att.view, pc.att.format, Some((pc.aspect, pc.value)));
                    (depth, stencil) = (Some(d), s);
                } else {
                    colors[color_count] = attachment(pc.att.view, Some(pc.value));
                    color_count += 1;
                }
            }
            let info = rendering_info((w, h, layers), &colors[..color_count], depth.as_ref(), stencil.as_ref());
            clear_pass(ctx, self.cmd, &info, || {});
            self.seal_clears(pass.iter().map(|pc| (pc.att, pc.depth, !pc.depth || pc.aspect == backend::vk_format_aspect(pc.att.format))));
        }
    }

    fn leave_pass(&mut self, work: bool) {
        self.seg_work = true;
        if self.rendering {
            self.close_pass();
        }
        if !self.pending_clears.is_empty() {
            self.flush_pending_clears();
        }
        if work {
            self.twin_same = None;
        }
    }

    fn twin_to(&mut self, att: &BoundAttachment, copy: TwinCopy) {
        let same = TwinSame::of(self.cmd, att);
        if same.is_some() && same == self.twin_same {
            return;
        }
        if copy == TwinCopy::ToDepth && same.is_some() && textures::DIRECT_DEPTH.on() {
            if att.tested_in_twin {
                self.carry_to_depth(att);
            }
            self.twin_same = same;
            return;
        }
        if att.twin.is_some() || att.stencil_twin.is_some() {
            self.own_site(InternalSite::SyncTwin);
        }
        if self.twin_synced(att, copy) {
            self.dirty_stages.mark(barriers::DirtyStages::TRANSFER);
            self.twin_same = same;
        } else if copy == TwinCopy::FromDepth {
            self.twin_same = None;
        }
    }

    fn select_read_depth(
        &mut self,
        eligible: impl FnOnce() -> bool,
        read_depth: impl FnOnce(u64, backend::VkImage) -> Option<(NativeImageHandle, VkImageView)>,
    ) {
        use crate::vk::ffi::{
            VK_FORMAT_D16_UNORM_S8_UINT, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_FORMAT_R16_UNORM,
            VK_FORMAT_R32_SFLOAT,
        };

        let in_twin = self.dsv.is_some_and(|dsv| dsv.tested_in_twin);
        if textures::DIRECT_DEPTH.on() && !in_twin {
            return;
        }
        if self.read_depth.is_some() {
            if !eligible() {
                debug_assert!(self.rendering);
                self.close_pass();
            }
            return;
        }
        let (expected_twin, read_dxgi) = match self.targets.depth {
            VK_FORMAT_D32_SFLOAT_S8_UINT => (VK_FORMAT_R32_SFLOAT, 40),
            VK_FORMAT_D16_UNORM_S8_UINT => (VK_FORMAT_R16_UNORM, 55),
            _ => return,
        };
        if self.rendering || !eligible() {
            return;
        }
        let Some(att) = self.dsv else { return };
        let (Some(native), Some(twin)) = (att.native, att.twin) else { return };
        if att.dxgi_format != 118 || !att.drawn() || att.stencil_twin.is_none() || att.shared_shadow
            || native.dimension != 3 || native.samples != 1
            || att.mip != 0 || att.first_layer != 0 || att.layer_count != 1
            || twin.format != expected_twin
            || self.twin_same == TwinSame::of(self.cmd, &att)
        {
            return;
        }
        // Limit the optimisation to the measured tiled lighting and subsurface resolve passes.
        let color = |i: usize| self.rtvs[i].filter(BoundAttachment::drawn).map(|rtv| rtv.dxgi_format);
        if !in_twin && (!matches!(self.rtv_count, 1 | 2) || color(0) != Some(10) || (self.rtv_count == 2 && color(1) != Some(42))) {
            return;
        }
        let Some(read) = read_depth(att.va, native.image) else { return };
        self.read_depth = Some(att.tested_alone(read, read_dxgi));
        self.targets.depth = read.0.format;
        self.targets.stencil = 0;
        self.graphics.resolved = UNRESOLVED;
        if self.vrs_active {
            self.dynamic_dirty |= DYN_VRS;
        }
    }

    fn clear_in_twin(&mut self, att: &BoundAttachment, aspect: u32, value: VkClearValue, rects: &[VkRect2D]) -> bool {
        let (Some(native), Some(vk)) = (att.native, backend::get().filter(|_| self.cmd != 0)) else { return false };
        let Some(read) = textures::read_depth(att.va, native.image) else { return false };
        let stencil = VkClearColorValue { uint32: [unsafe { value.depthStencil.stencil }, 0, 0, 0] };
        if aspect & VK_IMAGE_ASPECT_STENCIL_BIT != 0 && let Some(plane) = att.stencil_twin {
            self.pause_rendering_keep_clears();
            let memory = Memory::from(plan::attachment_memory(att));
            self.stray();
            self.before_wipe(memory);
            self.own_site(InternalSite::ClearColorImage);
            let range = VkImageSubresourceRange::whole(VK_IMAGE_ASPECT_COLOR_BIT, 1, 1);
            marked(self.cmd, InternalSite::ClearColorImage, || unsafe {
                (vk.ctx.dev.cmd_clear_color_image)(self.cmd, plane.image, VK_IMAGE_LAYOUT_GENERAL, &stencil, 1, &range);
            });
            self.dirty_stages.mark(barriers::DirtyStages::TRANSFER);
            self.plan_copy(Kind::Clear, plan::WIPES, Memory::Nowhere, memory, 0);
            self.after_wipe(memory, None);
        }
        self.twin_same = None;
        let alone = BoundAttachment { twin: None, shared_shadow: false, tested_in_twin: false, ..att.tested_alone(read, 40) };
        aspect & VK_IMAGE_ASPECT_DEPTH_BIT == 0
            || clear_attachment(self, alone, true, VK_IMAGE_ASPECT_DEPTH_BIT, value, rects)
    }

    fn restore_depth(&mut self) {
        self.read_depth = None;
        self.targets = rendering_targets(&self.rtvs[..self.rtv_count], self.dsv);
        self.graphics.resolved = UNRESOLVED;
        if self.vrs_active {
            self.dynamic_dirty |= DYN_VRS;
        }
    }

    fn resolve_with_depth(&mut self, mut resolve: impl FnMut(&mut Self) -> bool) -> bool {
        if resolve(self) {
            return true;
        }
        if self.read_depth.is_none() {
            return false;
        }
        if self.rendering {
            self.close_pass();
        } else {
            self.restore_depth();
        }
        resolve(self)
    }

    fn close_pass(&mut self) {
        self.flush_depth();
        self.flush_rows();
        if self.cmd != 0
            && let Some(vk) = backend::get()
        {
            self.leave_rendering();
            #[cfg(feature = "frame-work")]
            self.work(|| Input::EndPass);
            unsafe { (vk.ctx.dev.cmd_end_rendering)(self.cmd) };
            self.pass_ends();
            self.rendering = false;
            self.seal_draws();
            self.flush_pending_clocks(vk);
            if let Some(pass) = self.c2_pass.take() {
                self.c2_publish(vk, pass);
                self.stray();
            }
            if self.read_depth.is_none() && let Some(dsv) = self.dsv {
                self.twin_to(&dsv, TwinCopy::FromDepth);
            }
            self.sync_packed4(&[None; 8], |cmd, att| commands::sync_packed4(cmd, att, false));
        }
        self.rendering = false;
        if self.read_depth.is_some() {
            self.restore_depth();
        }
        self.run_due_batch();
    }

    fn sync_packed4(&mut self, clears: &[Option<VkClearValue>; 8], mut sync: impl FnMut(VkCommandBuffer, &BoundAttachment) -> bool) {
        let mut bound = false;
        for slot in 0..self.rtv_count {
            if clears[slot].is_none() && let Some(att) = self.rtvs[slot].filter(BoundAttachment::drawn) {
                if att.packed4.is_some() {
                    self.own_site(InternalSite::SyncPacked4);
                }
                bound |= sync(self.cmd, &att);
            }
        }
        if bound {
            self.compute_clobbered();
            self.dirty_stages.mark(barriers::DirtyStages::TRANSFER);
            self.stray();
        }
    }

    pub(crate) fn ensure_rendering(&mut self) {
        if self.rendering || self.cmd == 0 {
            return;
        }
        self.seg_work = true;
        let Some(vk) = backend::get() else {
            return;
        };
        self.begin_pass(vk.ctx, |cmd, att| commands::sync_packed4(cmd, att, true));
    }

    fn begin_pass(&mut self, ctx: &VkContext, unpack: impl FnMut(VkCommandBuffer, &BoundAttachment) -> bool) {
        #[cfg(feature = "frame-work")]
        if let Some(log) = &mut self.work {
            log.add(self.cmd, Input::Pass { colors: self.targets.count, depth: self.targets.depth });
        }
        self.stray();
        mark_rendered_inner(&self.rtvs[..self.rtv_count], self.dsv, !self.targets_dirty_cleared);
        if self.rtv_count > 1 {
            for att in self.rtvs[..self.rtv_count].iter().flatten() {
                if let Some(n) = att.native {
                    self.hud.other_write(n.image, att.dxgi_format);
                }
            }
        }
        if super::readback::has_targets() {
            for i in 0..self.rtv_count {
                if let Some(n) = self.rtvs[i].filter(BoundAttachment::drawn).and_then(|att| att.native) {
                    self.note_readback_image(n.image);
                }
            }
        }
        self.targets_dirty_cleared = true;
        if let Some(depth) = self.read_depth {
            if !depth.tested_in_twin || !depth.shared_shadow {
                self.own_site(InternalSite::SyncTwin);
                self.twin_synced(&depth, TwinCopy::ReadDepth);
                self.dirty_stages.mark(barriers::DirtyStages::TRANSFER);
            }
        } else if let Some(dsv) = self.dsv
            && dsv.view != VK_NULL_HANDLE
        {
            self.twin_to(&dsv, TwinCopy::ToDepth);
        }
        let depth = self.read_depth.or(self.c2_pass).or(self.dsv);
        let (color_clears, depth_clear) =
            absorb_pending_clears(&mut self.pending_clears, &self.rtvs[..self.rtv_count], depth);
        if !self.pending_clears.is_empty() {
            self.flush_pending_clears();
        }
        self.before_rendering();
        // After predication closes: a false predicate must not skip the unpack's kernel (#573).
        self.sync_packed4(&color_clears, unpack);
        self.pass_begins(depth);
        if self.rtv_count == 6 && crate::vk::framegen::needs_inputs()
            && let Some(dsv) = depth
            && let Some(z) = dsv.native
            && let Some(motion) = self.rtvs[4].and_then(|m| m.native)
            && motion.format == crate::vk::ffi::VK_FORMAT_R16G16_SFLOAT
        {
            let images = [z.image, dsv.twin.map_or(0, |t| t.image)];
            crate::external::camera::observe(self.graphics_user[9], images, motion.image);
        }
        self.begin_draws(depth, color_clears.map(|clear| clear.is_some()), depth_clear.map_or(0, |(aspect, _)| aspect));
        crate::vk::tape::twin::targets(self.cmd, || twin_targets(&self.rtvs[..self.rtv_count], depth));
        begin_rendering(ctx, self.cmd, &self.rtvs[..self.rtv_count], depth, &color_clears, depth_clear);
        self.rendering = true;
        if self.targets.stencil != 0 {
            self.dynamic_dirty |= DYN_STENCIL;
        }
        if self.targets.depth != 0 {
            self.dynamic_dirty |= DYN_DEPTH_BOUNDS;
        }
        self.entered_rendering();
    }

    pub(super) fn reset_cmd_vulkan_state(&mut self) {
        #[cfg(feature = "frame-work")]
        self.work(|| Input::Reset);
        self.forget_state();
        self.queries.reset_clock_pool();
    }

    fn forget_state(&mut self) {
        if self.planned() {
            self.quad_on_card = None;
        }
        self.graphics.bound = None;
        self.compute.bound = None;
        self.heap_seen = None;
        self.cmd_pushed_bytes = 0;
        self.cmd_pushed_pso = 0;
        self.applied_dynamic = AppliedDynamic::default();
        self.dynamic_dirty = DYN_ALL;
        self.restart = None;
        self.ib_dirty = true;
        self.dirty_stages = barriers::DirtyStages::ALL;
    }

    #[inline]
    fn sync_dynamic_state(&mut self, vk: &backend::VkBackend, mesh: bool) {
        if self.dynamic_dirty == 0 {
            return;
        }
        let deferred = self.deferred_dynamic(mesh);
        let active = self.dynamic_dirty & !deferred;
        if active != 0 || !self.applied_dynamic.fixed {
            let restore = self.c2_raster_state(active);
            #[cfg(feature = "frame-work")]
            if self.work.is_some() {
                let raster = work::Raster::capture(self, active, &vk.fns);
                self.work(|| Input::Raster(raster));
            }
            self.apply_dynamic_state(&vk.fns, active, #[cfg(feature = "frame-work")] None);
            #[cfg(feature = "frame-work")]
            self.work(|| Input::Resume);
            if let Some((vp, rect)) = restore {
                self.viewports[0] = vp;
                self.scissors[0] = rect;
            }
            self.dynamic_dirty &= deferred;
        }
    }

    #[inline]
    fn draw_rate(&self) -> [u32; 2] {
        let fast = fast_lighting_vrs_rate(
            &self.targets,
            self.graphics.vrs_mode,
            self.fast_lighting,
        );
        [self.shading_rate[0].max(fast[0]), self.shading_rate[1].max(fast[1])]
    }

    fn deferred_dynamic(&self, mesh: bool) -> u16 {
        (u16::from(mesh) * DYN_TOPOLOGY)
            | (u16::from(self.targets.stencil == 0) * DYN_STENCIL)
            | (u16::from(self.targets.depth == 0) * DYN_DEPTH_BOUNDS)
            | (u16::from(!self.vrs_active) * DYN_VRS)
    }

    fn apply_dynamic_state(
        &mut self,
        fns: &crate::vk::ffi::DrawCommands,
        dirty: u16,
        #[cfg(feature = "frame-work")] replay: Option<(u32, &draw_state::DrawState)>,
    ) {
        let a = &mut self.applied_dynamic;
        if !a.fixed {
            draw_state::set_fixed_state(fns, self.cmd);
            a.fixed = true;
        }
        unsafe {
            if dirty & DYN_VIEWPORT != 0 {
                let vn = self.viewport_count;
                if vn > 0
                    && (a.viewport_count != vn || !viewports_eq(&a.viewports[..vn], &self.viewports[..vn]))
                    && let Some(f) = fns.cmd_set_viewport_with_count
                {
                    f(self.cmd, vn as u32, self.viewports.as_ptr());
                    a.viewports[..vn].copy_from_slice(&self.viewports[..vn]);
                    a.viewport_count = vn;
                }
            }
            if dirty & DYN_SCISSOR != 0 {
                let sn = self.scissor_count;
                if sn > 0
                    && (a.scissor_count != sn || !rects_eq(&a.scissors[..sn], &self.scissors[..sn]))
                    && let Some(f) = fns.cmd_set_scissor_with_count
                {
                    f(self.cmd, sn as u32, self.scissors.as_ptr());
                    a.scissors[..sn].copy_from_slice(&self.scissors[..sn]);
                    a.scissor_count = sn;
                }
            }
            if dirty & DYN_TOPOLOGY != 0
                && let Some(topology) = self.topology
                && a.topology != Some(topology)
                && let Some(f) = fns.cmd_set_primitive_topology
            {
                f(self.cmd, topology);
                a.topology = Some(topology);
            }
            if dirty & DYN_CULL != 0 {
                let cull = self.graphics.cull;
                if a.cull != Some(cull) {
                    (fns.cmd_set_cull_mode)(self.cmd, cull.0);
                    (fns.cmd_set_front_face)(self.cmd, cull.1);
                    a.cull = Some(cull);
                }
            }
            if dirty & DYN_BLEND != 0 {
                let blend = self.blend_constants.map(f32::to_bits);
                if a.blend != Some(blend) {
                    (fns.cmd_set_blend_constants)(self.cmd, &self.blend_constants);
                    a.blend = Some(blend);
                }
            }
            if dirty & DYN_STENCIL != 0 {
                let front_diff = a.stencil_front != Some(self.stencil_ref_front);
                let back_diff = a.stencil_back != Some(self.stencil_ref_back);
                if front_diff && back_diff && self.stencil_ref_front == self.stencil_ref_back {
                    (fns.cmd_set_stencil_reference)(
                        self.cmd,
                        VK_STENCIL_FACE_FRONT_BIT | VK_STENCIL_FACE_BACK_BIT,
                        self.stencil_ref_front,
                    );
                    a.stencil_front = Some(self.stencil_ref_front);
                    a.stencil_back = Some(self.stencil_ref_back);
                } else {
                    if front_diff {
                        (fns.cmd_set_stencil_reference)(self.cmd, VK_STENCIL_FACE_FRONT_BIT, self.stencil_ref_front);
                        a.stencil_front = Some(self.stencil_ref_front);
                    }
                    if back_diff {
                        (fns.cmd_set_stencil_reference)(self.cmd, VK_STENCIL_FACE_BACK_BIT, self.stencil_ref_back);
                        a.stencil_back = Some(self.stencil_ref_back);
                    }
                }
            }
            if dirty & DYN_DEPTH_BOUNDS != 0 {
                let depth_bounds = self.graphics.depth_bounds;
                if a.depth_bounds_enable != Some(depth_bounds)
                    && let Some(f) = fns.cmd_set_depth_bounds_test_enable
                {
                    f(self.cmd, u32::from(depth_bounds));
                    a.depth_bounds_enable = Some(depth_bounds);
                }
                let bounds = (self.depth_bounds_min.to_bits(), self.depth_bounds_max.to_bits());
                if a.depth_bounds != Some(bounds) {
                    (fns.cmd_set_depth_bounds)(self.cmd, self.depth_bounds_min, self.depth_bounds_max);
                    a.depth_bounds = Some(bounds);
                }
            }
            if dirty & DYN_DEPTH_BIAS != 0 {
                let bias = self.depth_bias.unwrap_or(self.graphics.depth_bias);
                let bias_bits = (bias.0.to_bits(), bias.1.to_bits(), bias.2.to_bits());
                if a.bias != Some(bias_bits) {
                    (fns.cmd_set_depth_bias)(self.cmd, bias.0, bias.1, bias.2);
                    a.bias = Some(bias_bits);
                }
            }
            if dirty & DYN_VRS != 0
                && let Some(f) = fns.cmd_set_fragment_shading_rate
            {
                let fl = fast_lighting_vrs_rate(
                    &self.targets,
                    self.graphics.vrs_mode,
                    self.fast_lighting,
                );
                let rate = [self.shading_rate[0].max(fl[0]), self.shading_rate[1].max(fl[1])];
                if a.vrs != Some(rate) {
                    let size = VkExtent2D { width: rate[0], height: rate[1] };
                    let ops = [crate::vk::ffi::VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR; 2];
                    f(self.cmd, &size, &ops);
                    a.vrs = Some(rate);
                }
            }
            if dirty & DYN_DRAW != 0 {
                let draw = self.graphics_resolved.held(self.graphics.resolved)
                    .and_then(|held| held.draw.as_deref().map(|state| (held.draw_state_id, state)));
                #[cfg(feature = "frame-work")]
                let draw = replay.or(draw);
                if let Some((id, state)) = draw && a.draw_id != id {
                    state.apply(fns, self.cmd, &mut a.draw);
                    a.draw_id = id;
                }
            }
        }
    }

    pub(crate) fn set_pipeline(&mut self, pso_ptr: This) {
        let Some(pso) = pipeline::inspect(pso_ptr) else {
            warn_once!("a pipeline state the device did not create was set: draws and dispatches are skipped until a valid one is set");
            self.graphics.clear_pipeline();
            self.compute.clear_pipeline();
            self.cmd_pushed_pso = 0;
            return;
        };
        let pso = pso.current();
        #[cfg(feature = "frame-work")]
        self.work(|| {
            let (programs, origin) = pso.work_identity();
            Input::Pipeline { compute: pso.compute, programs, origin }
        });
        let point = if pso.compute { &mut self.compute } else { &mut self.graphics };
        let changed = point.serial != pso.serial;
        let mut dyn_dirty = 0u16;
        if changed {
            point.pso = Some(PipelineRef::new(std::ptr::from_ref(pso).cast()));
            point.serial = pso.serial;
            point.resolved = UNRESOLVED;
            if !pso.compute {
                let users = pso.users();
                point.has_vertex = !pso.mesh && users.iter().any(|u| u.kind == pipeline::StageKind::Vertex);
                point.mesh_user = match users {
                    [user] if user.kind == pipeline::StageKind::Mesh => Some(*user),
                    _ => None,
                };
                let cull = pso.cull_and_front_face();
                if point.cull != cull {
                    point.cull = cull;
                    dyn_dirty |= DYN_CULL;
                }
                if point.depth_bounds != pso.depth_bounds {
                    point.depth_bounds = pso.depth_bounds;
                    dyn_dirty |= DYN_DEPTH_BOUNDS;
                }
                if point.vrs_mode != pso.vrs_mode {
                    point.vrs_mode = pso.vrs_mode;
                    if self.vrs_active {
                        dyn_dirty |= DYN_VRS;
                    }
                }
                if (point.depth_bias.0.to_bits(), point.depth_bias.1.to_bits(), point.depth_bias.2.to_bits())
                    != (pso.depth_bias.0.to_bits(), pso.depth_bias.1.to_bits(), pso.depth_bias.2.to_bits())
                {
                    point.depth_bias = pso.depth_bias;
                    dyn_dirty |= DYN_DEPTH_BIAS;
                }
            }
            self.cmd_pushed_pso = 0;
        }
        if !pso.compute {
            if self.depth_bias.take().is_some() {
                dyn_dirty |= DYN_DEPTH_BIAS;
            }
            if dyn_dirty != 0 {
                self.dynamic_dirty |= dyn_dirty;
            }
            self.pipeline_after_mask = true;
        }
    }

    #[inline]
    fn point(&self, graphics: bool) -> &BindPoint {
        if graphics { &self.graphics } else { &self.compute }
    }

    #[inline]
    fn point_mut(&mut self, graphics: bool) -> &mut BindPoint {
        if graphics { &mut self.graphics } else { &mut self.compute }
    }

    #[inline]
    fn user(&self, graphics: bool) -> &[u32; USER_DATA] {
        if graphics { &self.graphics_user } else { &self.compute_user }
    }

    fn set_root_signature(&mut self, graphics: bool, root_obj: This) {
        if !root_obj.is_null() && self.point(graphics).root_obj == root_obj as usize {
            return;
        }
        let (layout, flags) = crate::root::cached_layout(root_obj, !graphics);
        let point = self.point_mut(graphics);
        point.root_obj = root_obj as usize;
        point.root = RootPlan::new(layout.as_deref(), flags);
        point.param_bases.fill(u8::MAX);
        if let Some(l) = &layout {
            for (idx, slot) in l.params.iter().enumerate().take(64) {
                let base = root_word(slot.location, graphics);
                if base < USER_DATA {
                    point.param_bases[idx] = base as u8;
                }
            }
        }
        point.spill_dirty = true;
        point.given = 0;
        self.cmd_pushed_pso = 0;
        if graphics {
            self.mesh_batch.invalid = true;
            self.graphics_layout = layout;
        } else {
            self.compute_layout = layout;
        }
    }

    #[inline]
    fn root_param_base(&self, graphics: bool, param_idx: u32) -> Option<usize> {
        if let Some(&base) = self.point(graphics).param_bases.get(param_idx as usize) {
            return (base != u8::MAX).then_some(base as usize);
        }
        let layout = if graphics { &self.graphics_layout } else { &self.compute_layout };
        let slot = layout.as_ref()?.params.get(param_idx as usize)?;
        Some(root_word(slot.location, graphics))
    }

    #[inline]
    fn write_root(&mut self, graphics: bool, param_idx: u32, start: usize, values: &[u32]) -> bool {
        let n = values.len().min(USER_DATA.saturating_sub(start));
        let data = if graphics { &mut self.graphics_user } else { &mut self.compute_user };
        let changed = n != 0 && data[start..start + n].iter().zip(values).any(|(held, value)| held != value);
        if changed {
            data[start..start + n].copy_from_slice(&values[..n]);
            if graphics && start < 32 && self.mesh_batch.emit.is_some() {
                self.mesh_batch.dirty |= (u32::MAX >> (32 - n.min(32))) << start;
            }
            self.cmd_pushed_pso = 0;
        }
        let point = self.point_mut(graphics);
        point.given |= 1u64.checked_shl(param_idx).unwrap_or(0);
        if changed && start + n > crate::d3d12x::COMPUTE_USER_LIMIT as usize {
            point.spill_dirty = true;
        }
        #[cfg(feature = "frame-work")]
        self.work(|| Input::Root { graphics, parameter: param_idx, start: start.min(USER_DATA) as u32, words: values[..n].into(), changed });
        changed
    }

    #[inline]
    fn set_root_u32(&mut self, graphics: bool, param_idx: u32, dest_offset: u32, value: u32) {
        let Some(base) = self.root_param_base(graphics, param_idx) else {
            return;
        };
        let start = base + dest_offset as usize;
        if start >= USER_DATA {
            self.write_root(graphics, param_idx, start, &[value]);
            return;
        }
        let data = if graphics { &mut self.graphics_user } else { &mut self.compute_user };
        let changed = data[start] != value;
        if changed {
            data[start] = value;
            if graphics && start < 32 && self.mesh_batch.emit.is_some() {
                self.mesh_batch.dirty |= 1u32 << start;
            }
            self.cmd_pushed_pso = 0;
        }
        let point = self.point_mut(graphics);
        point.given |= 1u64.checked_shl(param_idx).unwrap_or(0);
        if changed && start + 1 > crate::d3d12x::COMPUTE_USER_LIMIT as usize {
            point.spill_dirty = true;
        }
        #[cfg(feature = "frame-work")]
        self.work(|| Input::Root { graphics, parameter: param_idx, start: start as u32, words: [value].into(), changed });
    }

    pub(crate) fn set_root_constants(&mut self, graphics: bool, param_idx: u32, dest_offset: u32, values: &[u32]) {
        if let Some(base) = self.root_param_base(graphics, param_idx) {
            self.write_root(graphics, param_idx, base + dest_offset as usize, values);
        }
    }

    #[inline]
    fn write_root_u64(&mut self, graphics: bool, param_idx: u32, start: usize, gpu_va: u64) -> bool {
        if start + 2 > USER_DATA {
            return self.write_root(graphics, param_idx, start, &halves(gpu_va));
        }
        let [lo, hi] = halves(gpu_va);
        let data = if graphics { &mut self.graphics_user } else { &mut self.compute_user };
        let changed = data[start] != lo || data[start + 1] != hi;
        if changed {
            data[start] = lo;
            data[start + 1] = hi;
            if graphics && start < 32 && self.mesh_batch.emit.is_some() {
                self.mesh_batch.dirty |= if start == 31 { 1u32 << 31 } else { 0b11u32 << start };
            }
            self.cmd_pushed_pso = 0;
        }
        let point = self.point_mut(graphics);
        point.given |= 1u64.checked_shl(param_idx).unwrap_or(0);
        if changed && start + 2 > crate::d3d12x::COMPUTE_USER_LIMIT as usize {
            point.spill_dirty = true;
        }
        #[cfg(feature = "frame-work")]
        self.work(|| Input::Root { graphics, parameter: param_idx, start: start as u32, words: [lo, hi].into(), changed });
        changed
    }

    pub(crate) fn set_root_descriptor(&mut self, graphics: bool, param_idx: u32, gpu_va: u64) {
        let changed = match self.root_param_base(graphics, param_idx) {
            Some(base) => self.write_root_u64(graphics, param_idx, base, gpu_va),
            None => true,
        };
        if changed {
            self.mark_used_page64(gpu_va);
        }
    }

    /// A descriptor table is the 32-bit address of its first descriptor: the console keeps its
    /// heaps in the low 4 GiB (`heap::HEAP_ARENA`).
    pub(crate) fn set_root_table(&mut self, graphics: bool, param_idx: u32, table_va: u64) {
        self.set_root_u32(graphics, param_idx, 0, table_va as u32);
    }

    pub(crate) fn set_vertex_buffer_single(&mut self, slot: u32, va: u64, size: u32, stride: u32) {
        let Some(entry) = self.vertex_buffers.get_mut(slot as usize) else {
            return;
        };
        let (va, size) = input_buffer(va, size, stride.max(1));
        let encoded = super::descriptors::encode_vertex_buffer_vsharp(va, size, stride);
        if *entry == encoded && self.vertex_buffer_sizes[slot as usize] == size {
            return;
        }
        *entry = encoded;
        self.vertex_buffer_sizes[slot as usize] = size;
        self.vb_dirty = true;
        self.mark_used_range(va, u64::from(size));
    }

    pub(crate) fn set_index_buffer_raw(&mut self, va: u64, size: u32, format: u32) {
        let (va, size) = input_buffer(va, size, index_bytes(format));
        let next = BoundIndexBuffer { va, size, format };
        if self.index_buffer == next {
            return;
        }
        self.index_buffer = next;
        self.ib_dirty = true;
        self.mark_used_range(va, u64::from(size));
    }

    fn stage_vertex_table(&mut self) -> bool {
        if !self.vb_dirty && self.vb_table_va != 0 {
            return true;
        }
        let va = self.transient(VB_SLOTS * 20);
        if va == 0 {
            warn_once!("a draw could not stage its vertex buffer table and is skipped");
            return false;
        }
        unsafe {
            let out = va as *mut [u32; 4];
            std::ptr::copy_nonoverlapping(self.vertex_buffers.as_ptr(), out, VB_SLOTS);
            std::ptr::copy_nonoverlapping(self.vertex_buffer_sizes.as_ptr(), out.add(VB_SLOTS).cast::<u32>(), VB_SLOTS);
        }
        if self.vb_table_va != va {
            self.vb_table_va = va;
            self.cmd_pushed_pso = 0;
        }
        self.vb_dirty = false;
        true
    }

    fn fill_stage_file(&mut self, f: &mut [u32], user: pipeline::StageUser, graphics: bool) {
        let own = match user.kind {
            pipeline::StageKind::Vertex => self.vb_table_va,
            pipeline::StageKind::Pixel | pipeline::StageKind::Compute | pipeline::StageKind::Mesh
                if self.point(graphics).root.spills() => self.spill_table(graphics),
            _ => 0,
        };
        self.place_words(f, user, graphics, own);
        const SHAPE: usize = pengvin_shader::spirv::MESH_SHAPE_WORD as usize;
        if graphics
            && user.kind == pipeline::StageKind::Mesh
            && let Some(shape) = self.mesh_shape
            && usize::from(user.sgprs).min(32) <= SHAPE
            && f.len() == 32
        {
            f[SHAPE..].copy_from_slice(&shape);
        }
    }

    fn place_words(&self, f: &mut [u32], user: pipeline::StageUser, graphics: bool, own: u64) {
        let n = usize::from(user.sgprs).min(32);
        f[..n].copy_from_slice(&self.user(graphics)[..n]);
        let root = self.point(graphics).root;
        match user.kind {
            pipeline::StageKind::Vertex => {
                f[..2].copy_from_slice(&halves(own));
                f[2] = 0;
            }
            pipeline::StageKind::Pixel | pipeline::StageKind::Compute | pipeline::StageKind::Mesh => {
                if root.spills() {
                    f[..2].copy_from_slice(&halves(own));
                }
            }
            pipeline::StageKind::Geometry | pipeline::StageKind::Amplification => {}
        }
        if root.inline_heaps != 0 {
            let count = usize::from(root.inline_heaps);
            let at = if root.end == u8::MAX { n.saturating_sub(count) } else { usize::from(root.end) };
            let words = root.heap_words(self.descriptor_heaps);
            if at < f.len() {
                f[at] = words[0];
                if count == 2 && at + 1 < f.len() {
                    f[at + 1] = words[1];
                }
            }
        }
    }

    fn spill_table(&mut self, graphics: bool) -> u64 {
        let point = self.point(graphics);
        if !point.spill_dirty && point.spill_va != 0 {
            return point.spill_va;
        }
        let root = point.root;
        let start = spill_start(graphics);
        let lead = if graphics { AMPLIFICATION_LEAD } else { 0 };
        let dwords = (root.spill as usize).min(USER_DATA - start);
        let heaps = root.heap_words(self.descriptor_heaps);
        let n = usize::from(root.spilled_heaps);
        let base = self.transient((lead + dwords + n).max(1) * 4);
        if base == 0 {
            self.recording_error = object::E_OUTOFMEMORY;
            return 0;
        }
        let va = base + 4 * lead as u64;
        let data = self.user(graphics);
        unsafe {
            std::ptr::copy_nonoverlapping(data[start - lead..].as_ptr(), base as *mut u32, lead + dwords);
            std::ptr::copy_nonoverlapping(heaps.as_ptr(), (va as *mut u32).add(dwords), n);
        }
        let point = self.point_mut(graphics);
        point.spill_dirty = false;
        if std::mem::replace(&mut point.spill_va, va) != va {
            self.cmd_pushed_pso = 0;
        }
        va
    }

    fn graphics_words_into(&mut self, pc: &mut [u32; 64], pso: &pipeline::PipelineState) {
        let mut low_filled = false;
        let mut has_low_stage = false;
        let mut has_amp = false;
        for &user in pso.users().iter() {
            if user.kind == pipeline::StageKind::Amplification {
                has_amp = true;
                continue;
            }
            let at = if user.kind == pipeline::StageKind::Pixel { 32 } else { 0 };
            if at == 0 && user.kind != pipeline::StageKind::Compute {
                if low_filled {
                    if !has_low_stage {
                        has_low_stage = pc[..32].iter().any(|&w| w != 0);
                    }
                    if has_low_stage {
                        continue;
                    }
                }
                low_filled = true;
            }
            self.fill_stage_file(&mut pc[at..at + 32], user, true);
        }
        if has_amp {
            let va = self.spill_table(true);
            if va != 0 {
                let table = va - 4 * AMPLIFICATION_LEAD as u64;
                let at = pengvin_shader::spirv::AMPLIFICATION_TABLE as usize;
                pc[at..at + 2].copy_from_slice(&halves(table));
            }
        }
        let offsets = pso.draw_offsets();
        if offsets != [0; 2] {
            let at = pengvin_shader::spirv::PIXEL_OFFSETS as usize;
            pc[at..at + offsets.len()].copy_from_slice(&offsets);
        }
        pc[roots::AT..roots::AT + 2].copy_from_slice(&self.roots.shifts(true));
        pc[pengvin_shader::spirv::QUAD_HIDDEN as usize] = u32::from(self.quad_hidden);
    }

    fn push(
        &mut self,
        vk: &backend::VkBackend,
        graphics: bool,
        pso: &pipeline::PipelineState,
        threads: Option<[u32; 3]>,
        variant: Option<ComputeVariant>,
    ) {
        self.keep_heap(vk);
        let point = self.point(graphics);
        const AT: usize = pengvin_shader::spirv::DISPATCH_THREADS as usize;
        const VARIANT: usize = pengvin_shader::spirv::VARIANT as usize;
        const _: () = assert!(AT + 3 == VARIANT && VARIANT + 1 == 36);
        let words = variant.as_ref().map_or(&[][..], ComputeVariant::words);
        let mesh_only = point.mesh_user.is_some();
        let bytes = if mesh_only && vk.quad_mask_on_card().is_some() {
            128
        } else if graphics {
            256
        } else if variant.is_some() {
            4 * (VARIANT + words.len()) as u32
        } else if threads.is_some() {
            4 * (pengvin_shader::spirv::DISPATCH_THREADS + 3)
        } else {
            128
        };
        if threads.is_none()
            && point.serial != 0
            && self.cmd_pushed_pso == point.serial
            && self.cmd_pushed_bytes >= bytes
            && (!point.spill_dirty || ((!graphics || mesh_only) && !point.root.spills()))
        {
            return;
        }
        let single = match pso.dispatch {
            Some(args) => Some(args.user),
            None if bytes == 128 => point.mesh_user,
            None => None,
        };
        if let Some(user) = single {
            if threads.is_some() || variant.is_some() {
                // The counted dispatch's threads, then a merged program's variant past them.
                let mut pc = [0u32; VARIANT + 3];
                self.fill_stage_file(&mut pc[..32], user, false);
                if let Some(threads) = threads {
                    pc[AT..AT + 3].copy_from_slice(&threads);
                }
                pc[VARIANT..VARIANT + words.len()].copy_from_slice(words);
                self.push_changed(vk, &pc, bytes);
            } else {
                let mut pc = [0u32; 32];
                self.fill_stage_file(&mut pc, user, graphics);
                self.push_changed(vk, &pc, 128);
            }
        } else {
            let mut pc = [0u32; 64];
            self.graphics_words_into(&mut pc, pso);
            if variant.is_some() {
                pc[VARIANT..VARIANT + words.len()].copy_from_slice(words);
            }
            self.push_changed(vk, &pc, 256);
        }
        self.cmd_pushed_pso = if threads.is_none() { self.point(graphics).serial } else { 0 };
    }

    #[inline]
    fn push_changed<const N: usize>(&mut self, vk: &backend::VkBackend, pc: &[u32; N], bytes: u32) {
        let range = push_diff_range(&self.cmd_pushed, self.cmd_pushed_bytes, pc, bytes);
        #[cfg(feature = "frame-work")]
        if let Some(log) = &mut self.work {
            let n = bytes as usize / 4;
            log.add(self.cmd, Input::Push {
                range, valid: self.cmd_pushed_bytes, previous: self.cmd_pushed[..n].into(), next: pc[..n].into(),
            });
        }
        if let Some((first, last)) = range {
            self.push_at(vk, first as usize, &pc[first as usize..=last as usize]);
            self.cmd_pushed_bytes = self.cmd_pushed_bytes.max(bytes);
        }
        #[cfg(feature = "frame-work")]
        self.work(|| Input::Resume);
    }

    #[inline]
    fn push_at(&mut self, vk: &backend::VkBackend, at: usize, words: &[u32]) {
        if let Some(draw) = self.mesh_batch.draws.last_mut() {
            debug_assert_eq!(draw.size, 0);
            draw.offset = (4 * at) as u16;
            draw.size = size_of_val(words) as u16;
            self.mesh_batch.constants.extend_from_slice(words);
        } else {
            push_words(vk, self.cmd, 4 * at as u32, words);
        }
        self.cmd_pushed[at..at + words.len()].copy_from_slice(words);
    }

    fn draws_the_scene(&self, pso: &pipeline::PipelineState) -> bool {
        self.dsv.is_some_and(|d| {
            let whole = |a: &BoundAttachment| a.mip == 0 && a.first_layer == 0 && a.layer_count <= 1;
            self.targets.stencil != 0
                && pso.writes_depth()
                && d.width >= 640
                && d.width > d.height
                && whole(&d)
                && self.rtvs[..self.rtv_count]
                    .iter()
                    .flatten()
                    .all(|c| whole(c) && (c.width, c.height) == (d.width, d.height))
        })
    }

    fn leaves_out_whole(&self) -> bool {
        self.targets.count == 0 || prepass::Thing::of(&self.graphics_user).is_none_or(|thing| thing.leaves_out_colour())
    }

    fn holds_depth_back(&self, pso: &pipeline::PipelineState) -> bool {
        self.targets.count == 0
            && self.draws_the_scene(pso)
            && prepass::Thing::of(&self.graphics_user).is_some_and(|thing| !thing.lays_depth(!super::objects::warm::playing()))
    }

    fn resolve_graphics(&mut self, pso: &pipeline::PipelineState, topology_type: u32, masked: bool, mesh_rows: bool, geometry: bool) -> bool {
        let rect = self.rect_stage && !pso.mesh;
        if self
            .graphics_resolved
            .key(self.graphics.resolved)
            .is_some_and(|key| key.topology_type == topology_type && key.rect == rect && key.masked == masked && key.mesh_rows == mesh_rows)
        {
            return true;
        }
        let mesh_statistics = pso.mesh && self.counting_statistics()
            && backend::shader_target().native_lanes();
        let key = pipeline::Targets { topology_type, rect, masked, mesh_statistics, mesh_rows, ..self.targets };
        let at = match self.graphics_resolved.find(pso.serial, &key) {
            Some(found) => found,
            None => {
                let made = if !super::objects::warm::playing() {
                    pso.graphics_bound(&key)
                } else if mesh_rows {
                    pso.graphics_soon(&key, std::time::Duration::ZERO)
                } else if geometry && self.draws_the_scene(pso) {
                    pso.graphics_soon(&key, super::objects::warm::draw_wait()).or_else(|| {
                        if self.leaves_out_whole() {
                            pengvin_probe::tally!("pipeline: draws left out while their shaders are made", 1);
                            None
                        } else {
                            pengvin_probe::tally!("pipeline: draws waited for, over the depth they laid", 1);
                            pso.graphics_bound(&key)
                        }
                    })
                } else {
                    pso.graphics_bound(&key)
                };
                let Some(held) = made else {
                    return false;
                };
                self.graphics_resolved.place(pso.serial, key, held)
            }
        };
        self.graphics.resolved = at;
        if self.graphics_resolved.held(at).is_some_and(|held| held.draw_state_id != self.applied_dynamic.draw_id) {
            self.dynamic_dirty |= DYN_DRAW;
        }
        true
    }

    #[cold]
    fn skipped_by_probe(&self, pso: &pipeline::PipelineState) -> bool {
        let Some(slot) = self.graphics_resolved.slots.get(usize::from(self.graphics.resolved)) else {
            return false;
        };
        slot.held.as_ref().is_some_and(|held| super::draw_probe::skipped(held.bound.programs(), &slot.key, pso))
    }

    fn resolve_compute(&mut self, pso: &pipeline::PipelineState, counted: bool) -> bool {
        if self.compute_resolved.key(self.compute.resolved) == Some(&counted) {
            return true;
        }
        let at = match self.compute_resolved.find(pso.serial, &counted) {
            Some(found) => found,
            None => {
                let Some(held) = pso.compute_bound(counted) else {
                    return false;
                };
                self.compute_resolved.place(pso.serial, counted, held)
            }
        };
        self.compute.resolved = at;
        true
    }

    /// A draw of the console's rect list on a card with neither rect lists nor geometry stages is
    /// not recorded (README, Debt).
    fn refuse_rect_list(&self) {
        let Some(vk) = backend::get() else {
            return;
        };
        let device = &vk.ctx.device_name;
        static REFUSED: std::sync::Once = std::sync::Once::new();
        REFUSED.call_once(|| tracing::error!(%device, kind = self.kind, "a draw of the console's rect list is skipped: this card has no rect lists and no geometry stages"));
    }

    fn bind_resolved_graphics(&mut self, vk: &backend::VkBackend, resolved: u16) -> Option<[u32; 4]> {
        self.bind_graphics_material(vk, resolved, None)
    }

    fn bind_graphics_material(&mut self, vk: &backend::VkBackend, resolved: u16, direct: Option<&pipeline::PipelineState>) -> Option<[u32; 4]> {
        let words = self.graphics.root.material_words;
        let material = if words == 0 { None } else { direct.zip(self.graphics_resolved.key(resolved).copied()) };
        let (held, same) = self.graphics_resolved.activate(resolved).expect("resolved graphics state");
        let bound = match material {
            Some((pso, targets)) => held.material(pso, Some(targets), words, &self.graphics_user),
            None => &held.bound,
        };
        let programs = marks::enabled().then(|| bound.programs());
        super::pass_time::draws(self.cmd, bound, || {
            material.and_then(|_| held.timed_material(words, &self.graphics_user, bound))
        });
        super::waves::drawn(bound);
        if same && self.graphics.bound == Some(bound.id()) {
            return programs;
        }
        let (id, ids) = (bound.id(), bound.programs());
        #[cfg(feature = "frame-work")]
        if let Some(log) = &mut self.work { log.bind(self.cmd, bound, self.graphics.bound, false); }
        let changed = bound.bind_diff(vk, self.cmd, self.graphics.bound.as_ref());
        #[cfg(feature = "frame-work")]
        if let Some(log) = &mut self.work { log.add(self.cmd, Input::Resume); }
        if changed {
            self.binds.bound(true, self.draws_recorded, ids);
            if self.graphics.bound.is_none() {
                self.bind_sets(vk, true);
            }
            self.graphics.bound = Some(id);
        }
        if self.pen.marks() && (changed || self.pen.unsaid(true)) {
            self.step(true, ids);
        }
        programs
    }

    #[inline]
    fn rest(&mut self) {
        if self.pen.marks() {
            self.rest_marked();
        }
    }

    #[cold]
    fn rest_marked(&mut self) {
        self.pen.rest(self.cmd);
        self.say_programs_again();
    }

    #[inline]
    pub(super) fn own(&mut self, name: [u8; 4], part: u32) {
        if self.pen.marks() {
            self.own_marked(name, part);
        }
    }

    #[cold]
    fn own_marked(&mut self, name: [u8; 4], part: u32) {
        self.pen.own(self.cmd, name, part);
        self.say_programs_again();
    }

    #[inline]
    pub(super) fn own_site(&mut self, site: InternalSite) {
        self.own(*b"WORK", site as u32);
    }

    #[inline]
    fn rest_begun(&mut self) {
        if self.pen.marks() {
            self.rest_marked();
            self.pen.begin(self.cmd);
        }
    }

    fn step(&mut self, graphics: bool, programs: [u32; 4]) {
        self.step_in(self.cmd, graphics, programs);
    }

    #[cold]
    fn step_in(&mut self, cmd: VkCommandBuffer, graphics: bool, programs: [u32; 4]) {
        if self.pen.step(cmd, graphics, self.draws_recorded + self.dispatches_recorded, programs) {
            self.say_programs_again();
        }
    }

    fn say_programs_again(&mut self) {
        self.graphics_resolved.active = UNRESOLVED;
        self.compute_resolved.active = UNRESOLVED;
    }

    #[inline]
    fn emit_call(
        &mut self,
        vk: &backend::VkBackend,
        cmd: VkCommandBuffer,
        call: DrawCall,
        programs: Option<[u32; 4]>,
        root: Option<&[u32; marks::COMPUTE_ROOT_WORDS]>,
    ) {
        #[cfg(feature = "frame-work")]
        if let Some(log) = &mut self.work { log.add(cmd, Input::Emit(call)); }
        let counted = if super::pass_time::counting() && call.draws() { super::pass_time::count(cmd, self.title_counts()) } else { None };
        if self.rendering && self.queries.occluding() {
            self.count_samples();
        }
        deferred::emit(vk, cmd, call, programs, root);
        if let Some(at) = counted { super::pass_time::counted(cmd, at); }
        #[cfg(feature = "frame-work")]
        if let Some(log) = &mut self.work { log.add(cmd, Input::Resume); }
    }

    fn flush_mesh_rows(&mut self) {
        use pengvin_shader::spirv::{MATERIAL_PREFIX, MESH_ROW_PREFIX};
        let mut max = 1;
        self.flush_leaves();
        self.flush_boxes();
        self.flush_rows();
        self.mesh_batch.flush(self.cmd);
        let Some(mut rows) = self.mesh_rows.take() else { return };
        let address = if let Some(grid) = rows.grid {
            let (address, ends) = self.finish_mesh_grid(grid, rows.count);
            if pengvin_probe::ON && self.targets.count == 0 {
                SHADOW_DRAWS_SAVED.fetch_add(u64::from(rows.count - 1), std::sync::atomic::Ordering::Relaxed);
            }
            if let Some(ends) = ends {
                let prefix = if self.targets.count == 0 { MESH_ROW_PREFIX } else { MATERIAL_PREFIX };
                rows.words[prefix].copy_from_slice(&ends);
            } else {
                max = rows.count;
            }
            address
        } else {
            rows.address
        };
        if pengvin_probe::ON {
            crate::vk::probe::tag(self.cmd, rows.tag);
        }
        let programs = self.bind_resolved_graphics(rows.vk, rows.resolved);
        self.push_row_roots(rows.vk, rows.resolved, &mut rows.words);
        let bytes = if rows.count == 1 && rows.vk.quad_mask_on_card().is_some() { 128 } else { 256 };
        self.push_changed(rows.vk, &rows.words, bytes);
        self.cmd_pushed_pso = 0;
        let call = DrawCall::indirect(indirect::ARG_DISPATCH_MESH, address, 12, max, 0);
        self.emit_call(rows.vk, self.cmd, call, programs, None);
        if pengvin_probe::ON {
            crate::vk::probe::tag(self.cmd, self.calls);
        }
    }

    fn append_mesh_row(&mut self, pso: &pipeline::PipelineState, call: DrawCall) -> bool {
        use pengvin_shader::spirv::{MATERIAL_DRAW_COUNT, MATERIAL_WORDS, MESH_ROW_COUNT, MESH_ROW_WORDS, material_row, mesh_row};
        let DrawCall::Indirect { kind: indirect::ARG_DISPATCH_MESH, range, count, max: 1 } = call else { return false };
        let Some(rows) = &self.mesh_rows else { return false };
        let deferred = self.targets.count == 6;
        let quad_mask = if self.pipeline_after_mask { sample_mask::ALL } else { self.sample_mask };
        if rows.serial != pso.serial || rows.quad_mask != quad_mask
            || !self.rendering || self.graphics.resolved == UNRESOLVED
            || self.dynamic_dirty & !self.deferred_dynamic(true) != 0
            || count.address != 0 || range.size != 12 || !self.mesh_rows_allowed()
            || rows.resolved != self.graphics.resolved
            || rows.grid.as_ref().is_some_and(|grid| !self.follows_mesh_grid(grid, rows.count, range.address))
        {
            return false;
        }
        let mut words = [0; 32];
        self.fill_stage_file(&mut words, pso.users()[0], true);
        let Some(rows) = &self.mesh_rows else { return false };
        let varying = if deferred { MATERIAL_WORDS } else { MESH_ROW_WORDS };
        let compatible = same_mesh_state(&rows.words, &words, varying.clone());
        #[cfg(feature = "frame-work")]
        if let Some(log) = &mut self.work {
            log.add(self.cmd, Input::MeshRow { compatible, material: deferred, previous: rows.words[..32].into(), next: words.into() });
        }
        if !compatible {
            return false;
        }
        if rows.count == 1 {
            let masked = self.quad_hidden != 0 && rows.vk.quad_mask_on_card().is_none();
            let Some(grid) = self.reserve_mesh_grid(rows.address, range.address) else { return false };
            if !self.resolve_graphics(pso, 0, masked, true, true) {
                return false;
            }
            let rows = self.mesh_rows.as_mut().unwrap();
            rows.grid = Some(grid);
            rows.resolved = self.graphics.resolved;
            let vk = rows.vk;
            self.sync_dynamic_state(vk, true);
        }
        let rows = self.mesh_rows.as_mut().unwrap();
        let (range, limit) = if deferred {
            (material_row(rows.count), MATERIAL_DRAW_COUNT)
        } else {
            (mesh_row(rows.count), MESH_ROW_COUNT)
        };
        rows.words[range].copy_from_slice(&words[varying]);
        rows.count += 1;
        if rows.count == limit {
            self.flush_mesh_rows();
        }
        true
    }

    // Only the fourth tile of the directional depth atlas.
    // Filter on both program IDs without reading title-owned GPU virtual addresses.
    fn outer_cable(&self) -> bool {
        let Some(tile) = self.dsv.map(|d| d.width) else { return false };
        if !matches!(tile, 1024 | 2048 | 4096) { return false; }
        if self.scissor_count != 1 || self.viewport_count != 1 || self.has_rtv
            || !self.dsv.is_some_and(|d| d.width == tile && d.height == tile * 4)
            || !self.applied_dynamic.draw.is_some_and(|d| d.can_expand_cables())
        {
            return false;
        }
        let r = self.scissors[0];
        let vp = self.viewports[0];
        if (r.offset.x, r.offset.y, r.extent.width, r.extent.height) != (0, (3 * tile) as i32, tile, tile)
            || vp.width != tile as f32 || vp.height.abs() != tile as f32
        {
            return false;
        }
        self.graphics_resolved.held(self.graphics.resolved).is_some_and(|held| {
            let ids = held.bound.programs();
            ids.contains(&0xbbd7_7fec) && ids.contains(&0xeec1_2969)
        })
    }

    // Branch the UI pass at its first moving widget. Stencil-only draws still
    // run once on the title's shared stencil. Later colour draws must be issued
    // in the same order, including stationary panels covering a marker.
    fn generated_hud(&mut self, vk: &backend::VkBackend, pso: &pipeline::PipelineState, call: DrawCall) {
        use super::floating_ui::active;
        use crate::vk::compose::floating::Motion;

        if !self.rendering || self.rtv_count != 1 {
            return;
        }
        let Some(color) = self.rtvs[0] else { return };
        if !matches!(color.dxgi_format, 27..=29) || !crate::frame_generation_running() || !pso.writes_color_zero() {
            return;
        }
        let Some(target) = color.native else { return };
        let widget = active();
        // Never repeat writes to a shared depth or stencil attachment.
        if self.viewport_count != 1 || color.format != target.format || target.samples != 1
            || color.mip != 0 || color.layer_count != 1 || color.first_layer != 0
            || self.dsv.is_some() && (pso.writes_depth() || pso.writes_stencil())
            || !matches!(call, DrawCall::Indexed { .. } | DrawCall::Vertices { .. })
            || self.c2_pass.is_some() || !self.outside_queries_and_predication()
        {
            self.hud.original(target.image);
            return;
        }
        let end = vk.ctx.dev.cmd_end_rendering;
        let Some(set) = vk.fns.cmd_set_viewport_with_count else {
            self.hud.original(target.image);
            return;
        };
        let Some((motion, first, delta)) = self.hud.draw(target.image, widget, || {
            let count = crate::vk::dlssg::planned_generated();
            let (image, _) = textures::native_at(color.va, target.image)?;
            Motion::allocate(vk.ctx, &image, count)
        }) else { return };
        let viewport = self.applied_dynamic.viewports[0];
        let cmd = self.cmd;
        // SAFETY: this is an active, single-colour dynamic rendering pass.
        // Each alternate view has the same format, size and sample count.
        unsafe { end(cmd) };
        if first {
            motion.start(vk.ctx, cmd, target.image);
        }
        for (view, remaining) in motion.targets() {
            barriers::order_attachments(cmd);
            let shifted = VkViewport {
                x: viewport.x + remaining * delta[0],
                y: viewport.y + remaining * delta[1],
                ..viewport
            };
            let alternate = BoundAttachment { view, ..color };
            begin_rendering(vk.ctx, cmd, &[Some(alternate)], self.dsv, &[None; 8], None);
            unsafe { set(cmd, 1, &shifted) };
            self.emit_call(vk, cmd, call, None, None);
            unsafe { end(cmd) };
        }
        barriers::order_attachments(cmd);
        begin_rendering(vk.ctx, cmd, &[Some(color)], self.dsv, &[None; 8], None);
        unsafe { set(cmd, 1, &viewport) };
    }

    fn prepare_hud(&self, pso: &pipeline::PipelineState, call: DrawCall) -> Option<i32> {
        if self.rtv_count != 1 || self.viewport_count != 1 {
            return None;
        }
        let target = self.rtvs[0]?;
        if !matches!(target.dxgi_format, 27..=29) {
            return None;
        }
        let image = target.native?;
        let viewport = self.viewports[0];
        let table = self.graphics_user[8];
        match call {
            DrawCall::Indexed { instances: 1, .. } | DrawCall::Vertices { instances: 1, .. } => {}
            _ => return None,
        }
        if self.scissor_count != 1 {
            return None;
        }
        super::floating_ui::hud_offset(pso, image, viewport, table, self.vertex_buffers[0])
    }

    fn sync_hud_state(&mut self, vk: &backend::VkBackend, dx: i32) {
        let (viewport, rect) = (self.viewports[0], self.scissors[0]);
        let width = viewport.width as i32;
        let left = rect.offset.x.saturating_add(dx);
        let right = left.saturating_add_unsigned(rect.extent.width).clamp(0, width);
        self.viewports[0].x += dx as f32;
        self.scissors[0].offset.x = left.clamp(0, width);
        self.scissors[0].extent.width = (right - self.scissors[0].offset.x) as u32;
        self.dynamic_dirty |= DYN_VIEWPORT | DYN_SCISSOR;
        self.sync_dynamic_state(vk, false);
        self.viewports[0] = viewport;
        self.scissors[0] = rect;
        self.dynamic_dirty |= DYN_VIEWPORT | DYN_SCISSOR;
    }

    fn draw(&mut self, mesh: bool, call: DrawCall) {
        #[cfg(feature = "frame-work")]
        self.direct(call);
        self.draws_recorded += 1;
        if self.cmd == 0 {
            return;
        }
        if matches!(call, DrawCall::Vertices { count, instances, .. } | DrawCall::Indexed { count, instances, .. } if count == 0 || instances == 0)
            && self.omit_empty_call()
        {
            return;
        }
        let Some(pso) = self.graphics.pso.take() else { return };
        if self.shadows_traced {
            self.finish_shadows();
        }
        self.draw_bound(&pso, mesh, call);
        self.graphics.pso = Some(pso);
    }

    fn batch_mesh_draw(&mut self, vk: &backend::VkBackend, pso: &pipeline::PipelineState, address: u64) {
        self.mesh_batch.draws.push(backend::MeshBatchDraw {
            address: crate::um::to_gpu_va(address),
            tag: self.calls,
            offset: 0,
            size: 0,
        });
        self.patch_mesh(vk, pso);
        if self.mesh_batch.draws.len() == 128 {
            self.mesh_batch.flush(self.cmd);
        }
    }

    fn draw_bound(&mut self, pso: &pipeline::PipelineState, mesh: bool, call: DrawCall) {
        if pso.mesh != mesh {
            if mesh {
                warn_once!("a mesh dispatch with a vertex pipeline bound is skipped");
            } else {
                warn_once!("a draw with a mesh-shader pipeline bound is skipped: D3D12 draws one only with DispatchMesh");
            }
            return;
        }
        if call.indexed() && self.index_buffer.va == 0 {
            return;
        }
        let Some(vk) = backend::get() else {
            return;
        };
        let geometry = mesh || call.indexed();
        if geometry && self.holds_depth_back(pso) {
            pengvin_probe::tally!("pipeline: depth held back until its colour is drawn", 1);
            return;
        }
        if self.readback.exact && super::readback::has_targets() {
            self.note_image_writes(pso, true);
        }
        crate::vk::tape::warm::plan(self.cmd, true, || pso.first_reads());
        let indirect_mesh = match call {
            DrawCall::Indirect { kind: indirect::ARG_DISPATCH_MESH, range, count, max: 1 }
                if count.address == 0 && range.size == 12 => Some(range.address),
            _ => None,
        };
        let quad_mask = if self.pipeline_after_mask { sample_mask::ALL } else { self.sample_mask };
        if mesh && mesh::native(vk) && self.continue_meshes(vk, pso, call, quad_mask) {
            self.note_draw(pso, call);
            return;
        }
        if self.mesh_batch.emit.is_some() {
            if let Some(address) = indirect_mesh
                && self.mesh_batch.serial == pso.serial
                && self.mesh_batch.resolved == self.graphics.resolved
                && self.mesh_batch.quad_mask == quad_mask
                && self.rendering && self.dynamic_dirty & !self.deferred_dynamic(true) == 0
                && self.mesh_rows_allowed()
            {
                if bound::sampling(self.draws_recorded, pso.serial) {
                    self.bound_work(bound::Stage::Mesh, pso, false);
                }
                self.batch_mesh_draw(vk, pso, address);
                return;
            }
            self.mesh_batch.flush(self.cmd);
        }
        if self.depth.any() {
            self.order_depth(pso);
        }
        self.flush_rows();
        if self.mesh_rows.is_some() {
            if self.append_mesh_row(pso, call) {
                if bound::sampling(self.draws_recorded, pso.serial) {
                    self.bound_work(bound::Stage::Mesh, pso, false);
                }
                return;
            }
            self.flush_mesh_rows();
        }
        let topology_type = if mesh {
            0
        } else if self.rect_stage {
            if !vk.ctx.geometry_shader {
                self.refuse_rect_list();
                return;
            }
            backend::topology_type(backend::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST)
        } else if let Some(topology) = self.topology {
            backend::topology_type(topology)
        } else {
            self.refuse_rect_list();
            return;
        };
        if self.graphics.has_vertex && (self.vb_dirty || self.vb_table_va == 0) && !self.stage_vertex_table() {
            return;
        }
        let mut draw_dirty = barriers::DirtyStages::GFX_SHADERS;
        if pso.storage {
            draw_dirty |= barriers::DirtyStages::DRAWN_STORAGE;
        }
        if self.has_rtv {
            draw_dirty |= barriers::DirtyStages::COLOR_ATT;
        }
        if self.dsv.is_some() {
            draw_dirty |= barriers::DirtyStages::DEPTH_ATT;
        }
        self.dirty_stages.mark(draw_dirty);
        if bound::sampling(self.draws_recorded, pso.serial) {
            let stage = if mesh { bound::Stage::Mesh } else { bound::Stage::Vertex };
            self.bound_work(stage, pso, call.indexed());
        }
        // The pipeline's own sample mask is written to the same register as the title's mask.
        let quad_on_card = vk.quad_mask_on_card();
        let new_quad_hidden = if quad_mask == sample_mask::ALL { 0 } else { sample_mask::hidden_pixels(quad_mask, self.targets.samples) };
        if self.quad_hidden != new_quad_hidden {
            self.quad_hidden = new_quad_hidden;
            if quad_on_card.is_none() {
                self.cmd_pushed_pso = 0;
            }
        }
        let masked = quad_on_card.is_none() && self.quad_hidden != 0;
        let packed = indirect_mesh.filter(|_| {
            (self.targets.count == 6 || quad_mask == sample_mask::ALL)
                && self.targets.mesh_pass(vk.host_gfx) && self.mesh_rows_allowed()
                && pso.batches_mesh(&self.targets)
                && (self.targets.count != 0 || self.targets.stencil == 0
                    || self.stencil_ref_front == self.stencil_ref_back || !pso.writes_stencil())
        });
        let in_twin = self.dsv.is_some_and(|dsv| dsv.tested_in_twin);
        self.select_read_depth(
            || if in_twin { pso.leaves_stencil() } else { vk.ctx.extensions.maintenance8 && pso.tests_equal_depth_only() },
            textures::read_depth,
        );
        if !self.resolve_with_depth(|list| list.resolve_graphics(pso, topology_type, masked, false, geometry)) {
            return;
        }
        if super::draw_probe::active() && self.skipped_by_probe(pso) {
            if !self.rendering && self.read_depth.is_some() {
                self.restore_depth();
            }
            return;
        }
        if mesh && self.graphics_resolved.held(self.graphics.resolved).is_some_and(|held| held.bound.streams()) {
            self.draw_stream(vk, pso, self.unread_mesh.unwrap_or(call), quad_mask);
            return;
        }
        self.flush_leaves();
        self.prepare_draw(vk, pso, quad_mask);
        self.note_draw(pso, call);
        let programs = if packed.is_none() && !self.rows.begins() {
            let direct = matches!(call, DrawCall::Vertices { .. } | DrawCall::Indexed { .. } | DrawCall::Mesh(_));
            self.bind_graphics_material(vk, self.graphics.resolved, direct.then_some(pso))
        } else {
            None
        };
        if !mesh && let Some(dx) = self.prepare_hud(pso, call) {
            self.sync_hud_state(vk, dx);
        } else {
            self.sync_dynamic_state(vk, mesh);
        }
        if !mesh {
            self.apply_restart(pso.strip_cut, call.indexed());
        }
        if self.rows.begins() {
            self.begin_rows(vk, pso, quad_mask);
            return;
        }
        if let Some(address) = packed {
            let mut words = [0; 64];
            self.fill_stage_file(&mut words[..32], pso.users()[0], true);
            words[pengvin_shader::spirv::QUAD_HIDDEN as usize] = u32::from(self.quad_hidden);
            self.mesh_rows = Some(MeshRows {
                vk,
                address,
                grid: None,
                quad_mask,
                resolved: self.graphics.resolved,
                serial: pso.serial,
                count: 1,
                tag: self.calls,
                words,
            });
            return;
        }
        if mesh && mesh::native(vk) && self.open_meshes(vk, pso, call, quad_mask, programs.is_some()) {
            return;
        }
        if let Some(address) = indirect_mesh
            && let Some(emit) = vk.fns.cmd_draw_mesh_batch
            && supports_mesh_batch(vk.host_gfx)
            && programs.is_none() && !super::dispatch_time::draws_active() && !super::pass_time::counting()
            && self.rendering && self.mesh_rows_allowed()
        {
            self.mesh_batch.emit = Some(emit);
            self.mesh_batch.serial = pso.serial;
            self.mesh_batch.resolved = self.graphics.resolved;
            self.mesh_batch.quad_mask = quad_mask;
            self.batch_mesh_draw(vk, pso, address);
            return;
        }
        self.push_graphics_roots(vk);
        self.push(vk, true, pso, None, None);
        if call.indexed() && !self.bind_index_buffer() {
            return;
        }
        if matches!(call, DrawCall::Mesh(_))
            && !backend::shader_target().nvk_ir
            && super::SUN_FIT.load(std::sync::atomic::Ordering::Relaxed) & super::OUTER != 0
            && self.outer_cable()
        {
            if let Some(set) = vk.fns.cmd_set_conservative_rasterization_mode {
                static FIRST: std::sync::Once = std::sync::Once::new();
                FIRST.call_once(|| tracing::info!("sun shadows: conservative C3 cable draw"));
                // SAFETY: active command buffer, extension enabled, known disabled prior state.
                unsafe { set(self.cmd, 1) };
                self.emit_call(vk, self.cmd, call, programs, None);
                unsafe { set(self.cmd, 0) };
                return;
            }
            warn_once!("sun shadows: conservative rasterization unavailable, keeping ordinary cable draws");
        }
        if !mesh { self.generated_hud(vk, pso, call); }
        let mark = if super::dispatch_time::draws_active() && call.single_draw() {
            self.graphics_resolved.held(self.graphics.resolved)
                .and_then(|held| held.bound.timed_pixel)
                .and_then(|program| super::dispatch_time::draw(vk, self.cmd, self.kind, program))
        } else { None };
        self.emit_call(vk, self.cmd, call, programs, None);
        if let Some(mark) = mark { super::dispatch_time::end(vk, self.cmd, mark); }
    }

    fn prepare_draw(&mut self, vk: &backend::VkBackend, pso: &pipeline::PipelineState, quad_mask: u64) {
        if super::c2::enabled() {
            self.c2_select_pass();
        }
        if !self.rendering {
            self.ensure_rendering();
        }
        if self.twin_same.is_some() {
            let on_target = pso.tests_depth_or_stencil()
                && self.dsv.and_then(|d| TwinSame::of(self.cmd, &d)) == self.twin_same;
            let writes_stencil = self.dsv.is_some_and(|d| d.stencil_twin.is_some()) && pso.writes_stencil();
            if pso.writes_depth() || writes_stencil || !on_target {
                self.twin_same = None;
            }
        }
        if let Some(set) = vk.quad_mask_on_card()
            && self.quad_on_card != Some(quad_mask)
        {
            // SAFETY: `self.cmd` is recording, and the call only stores the mask in its state.
            unsafe { set(self.cmd, quad_mask) };
            self.quad_on_card = Some(quad_mask);
        }
    }

    fn bound_work(&mut self, stage: bound::Stage, pso: &pipeline::PipelineState, indexed: bool) {
        let graphics = stage != bound::Stage::Compute;
        let mut given = bound::Given::default();
        let (layout, user, set) = if graphics {
            (&self.graphics_layout, &self.graphics_user, self.graphics.given)
        } else {
            (&self.compute_layout, &self.compute_user, self.compute.given)
        };
        let params = layout.iter().flat_map(|l| l.params.iter()).enumerate();
        for (_, slot) in params.filter(|&(param, _)| param_set(set, param)) {
            let at = root_word(slot.location, graphics);
            match slot.kind {
                0 => {
                    let source = match slot.location {
                        RootLocation::UserSgpr(sgpr) => u16::try_from(sgpr).ok(),
                        RootLocation::Spill(dword) => crumbs::loaded(0, dword),
                    };
                    if let (Some(source), Some(&table)) = (source, user.get(at))
                        && let Some(offsets) = pso.table_offsets(source)
                    {
                        given.table(u64::from(table), offsets);
                    }
                }
                2..=4 => {
                    if let (Some(&lo), Some(&hi)) = (user.get(at), user.get(at + 1)) {
                        given.root(u64::from(hi) << 32 | u64::from(lo));
                    }
                }
                _ => {}
            }
        }
        if indexed {
            given.index(self.index_buffer.va, u64::from(self.index_buffer.size));
        }
        if stage == bound::Stage::Vertex {
            for (words, bytes) in self.vertex_buffers.into_iter().zip(self.vertex_buffer_sizes) {
                given.vertex(words, bytes);
            }
        }
        if graphics {
            for att in drawn_targets(&self.rtvs[..self.rtv_count], self.dsv) {
                if let Some(native) = att.native {
                    given.target(att.va, native.image);
                }
            }
        }
        bound::call(stage, given);
    }

    fn restart_for(&self, cut: u32, indexed: bool) -> bool {
        let strip = cut != 0 && self.topology.is_some_and(backend::is_strip);
        let matches = cut == restart_index(self.index_buffer.format);
        if strip && indexed && !matches {
            warn_once!("an indexed strip draw's index format does not match its pipeline's strip cut value: strips are not cut");
        }
        strip && matches
    }

    fn apply_restart(&mut self, cut: u32, indexed: bool) {
        let restart = self.restart_for(cut, indexed);
        if self.restart == Some(restart) {
            return;
        }
        let Some(vk) = backend::get() else {
            return;
        };
        unsafe { (vk.fns.cmd_set_primitive_restart_enable)(self.cmd, u32::from(restart)) };
        self.restart = Some(restart);
    }

    fn bind_index_buffer(&mut self) -> bool {
        if self.index_buffer.va == 0 {
            return false;
        }
        if self.ib_dirty {
            bind_index(self.cmd, self.index_buffer);
            self.ib_dirty = false;
        }
        true
    }

    fn regenerate(&mut self, pso: &pipeline::PipelineState, role: crate::external::rr::Role, call: DrawCall) -> bool {
        use crate::external::rr::{self, Role};
        if let Role::Rays(part) = role {
            rr::traced(part);
            return false;
        }
        if role == Role::Settling {
            return rr::settled(self.compute_user[5]);
        }
        let Some(vk) = backend::get() else { return false };
        if role == Role::FogOver {
            return self.lay_fog(pso, call);
        }
        let after = matches!(role, Role::Fog(_) | Role::FogRays(_));
        if after {
            self.dispatch_here(pso, None, call);
        }
        match role {
            Role::FogRays(_) => {
                self.keep_fog_lamps();
                return true;
            }
            Role::Fog(1) if crate::external::every::runs() => self.trace_fog(),
            _ => {}
        }
        let trace = if role == Role::Shadows { pso.trace_bound().map(Some) } else { Ok(None) };
        self.end_rendering();
        self.title_work_outside();
        let cmd = self.cmd;
        let [global, pass] = [self.compute_user[4], self.compute_user[5]];
        self.rest_begun();
        let list = &mut *self;
        let retrace = trace.map(|trace| trace.map(|held| move || {
            list.compute_clobbered();
            held.bound.bind(vk, cmd);
            list.bind_sets(vk, false);
            list.push(vk, false, pso, None, None);
            list.push_compute_roots(vk, Some(held.bound.roots()));
            let programs = marks::enabled().then(|| held.bound.programs());
            let root = programs.map(|_| compute_push_words_from(&list.cmd_pushed, None));
            if list.pen.marks() {
                list.step(false, held.bound.programs());
            }
            list.emit_call(vk, cmd, call, programs, root.as_ref());
        }));
        let filtered = rr::record(cmd, global, pass, role, retrace);
        if filtered {
            self.pen.own(cmd, *b"RRGN", pso.compute_program_id().unwrap_or_default());
            self.rest();
            self.compute_clobbered();
        }
        self.shadows_traced |= filtered && role == Role::Shadows;
        after || filtered && rr::replaces(role)
    }

    fn finish_shadows(&mut self) {
        self.shadows_traced = false;
        self.flush_compute_pass();
        self.end_rendering();
        self.title_work_outside();
        self.rest_begun();
        if crate::external::rr::finish(self.cmd) {
            self.pen.own(self.cmd, *b"RRGN", 0);
            self.rest();
            self.compute_clobbered();
        }
    }

    #[cold]
    fn copy_sky(&mut self, program: u32) {
        let Some(vk) = backend::get() else { return };
        self.flush_compute_pass();
        self.end_rendering();
        self.title_work_outside();
        self.rest_begun();
        if super::sky::copy(vk, self.cmd, program, [self.compute_user[4], self.compute_user[5]]) {
            self.pen.own(self.cmd, *b"SKYR", program);
            self.rest();
        }
    }

    fn dispatch(&mut self, threads: Option<[u32; 3]>, call: DrawCall) {
        self.dispatches_recorded += u64::from(call.dispatches());
        if self.cmd == 0 {
            return;
        }
        if matches!(call, DrawCall::Dispatch(groups) if groups.contains(&0)) && self.omit_empty_call() {
            return;
        }
        let Some(pso) = self.compute.pso.take() else { return };
        if let DrawCall::Dispatch(groups) = call
            && groups[1].max(groups[2]) > MOST_GROUPS
        {
            oversized(groups, &pso);
            self.compute.pso = Some(pso);
            return;
        }
        if super::draw_probe::active() && pso.compute_program_id().is_some_and(super::draw_probe::skips_dispatch) {
            self.compute.pso = Some(pso);
            return;
        }
        if self.shadows_traced && pso.regeneration != Some(crate::external::rr::Role::Shadows) {
            self.finish_shadows();
        }
        if let Some(program) = super::sky::wanted(|| pso.compute_program_id()) {
            self.plainly(|list| list.copy_sky(program));
        }
        if self.readback.exact && super::readback::has_targets() {
            self.note_image_writes(&pso, false);
        }
        if self.planned() {
            self.launch(&pso, threads, call);
        } else {
            let queued = self.measured(&pso, threads, call) || match call {
                DrawCall::Dispatch(groups) if groups.into_iter().all(|n| (1..=65535).contains(&n)) => {
                    self.queue_joined(&pso, groups, threads)
                }
                DrawCall::DispatchIndirect { .. } if threads.is_none() => {
                    if pengvin_core::gpu::nvidia::plan().is_none() { self.queue_material(&pso, call) } else { self.queue_hit(&pso, call) }
                }
                _ => false,
            };
            if !queued {
                if matches!(call, DrawCall::DispatchIndirect { .. }) {
                    self.flush_materials();
                } else {
                    self.flush_compute_pass();
                }
                if threads.is_none() && !self.swarm(&pso, call) {
                    self.open_launches(&pso, call);
                }
                self.dispatch_bound(&pso, threads, call);
            }
        }
        self.counts_unread |= pso.counts_draws && self.kind == 0;
        self.compute.pso = Some(pso);
    }

    /// Without async compute the title asks for this wait before it culls, not after, so the draws
    /// could read their counts too soon and draw nothing.
    fn wait_for_counts(&mut self) {
        if self.counts_unread {
            self.full_barrier();
        }
    }

    fn compute_material<'a>(&self, held: &'a Binding, pso: &pipeline::PipelineState, threads: Option<[u32; 3]>, call: DrawCall) -> &'a super::objects::Bound {
        let words = self.compute.root.material_words;
        if words != 0 && !held.bound.compute_special && threads.is_none() && matches!(call, DrawCall::Dispatch(_)) {
            held.material(pso, None, words, &self.compute_user)
        } else {
            &held.bound
        }
    }

    fn note_dispatch(&mut self, pso: &pipeline::PipelineState) {
        if !self.readback.exact && super::readback::has_targets() {
            self.note_compute_uav_readbacks();
        }
        if bound::sampling(self.dispatches_recorded, pso.serial) {
            self.bound_work(bound::Stage::Compute, pso, false);
        }
    }

    fn dispatch_bound(&mut self, pso: &pipeline::PipelineState, threads: Option<[u32; 3]>, call: DrawCall) {
        self.dirty_stages.mark(barriers::DirtyStages::COMPUTE);
        self.note_dispatch(pso);
        let empty = matches!(call, DrawCall::Dispatch(groups) if groups.contains(&0))
            || matches!(call, DrawCall::DispatchIndirect { count: 0, .. });
        if let Some(role) = pso.regeneration {
            self.note_fog(pso, role, call);
        }
        if !empty && threads.is_none()
            && let Some(role) = pso.regeneration
            && crate::external::rr::wants(role)
            && self.regenerate(pso, role, call)
        {
            return;
        }
        self.dispatch_here(pso, threads, call);
    }

    fn dispatch_here(&mut self, pso: &pipeline::PipelineState, threads: Option<[u32; 3]>, call: DrawCall) {
        let resolved = self.resolve_compute(pso, threads.is_some());
        self.end_rendering();
        if !resolved {
            return;
        }
        let Some(vk) = backend::get() else {
            return;
        };
        if self.compute_resolved.held(self.compute.resolved).is_some_and(|held| held.bound.compute_special) {
            self.close_launches();
            self.close_swarms();
            self.flush_hits();
            self.rest_begun();
        }
        let Some((held, same)) = self.compute_resolved.activate(self.compute.resolved) else {
            return;
        };
        let special = held.bound.compute_special;
        let c2_program = if special { held.bound.programs()[0] } else { 0 };
        let programs = marks::enabled().then(|| held.bound.programs());
        if special
            && let Some(step) = crate::external::raw::step(c2_program)
            && crate::external::raw::record(self.cmd, self.compute_user[4], self.compute_user[5], step)
        {
            self.foreign = true;
            self.pen.own(self.cmd, *b"RRAW", c2_program);
            self.compute_clobbered();
            return;
        }
        if special
            && let Some(step) = super::light_cache::step(c2_program)
            && super::light_cache::record(vk, self.cmd, step, [4, 5, 6].map(|at| self.compute_user[at]))
        {
            self.foreign = true;
            self.pen.own(self.cmd, *b"LITE", c2_program);
            self.compute.bound = None;
            self.cmd_pushed_bytes = 0;
            self.cmd_pushed_pso = 0;
            self.dirty_stages.mark_all();
        }
        let unbound = self.compute.bound.is_none();
        if unbound {
            self.bind_sets(vk, false);
        }
        let Some(held) = self.compute_resolved.held(self.compute.resolved) else {
            return;
        };
        let bound = match &self.instead {
            Some((both, _)) => &both.bound,
            None => self.compute_material(held, pso, threads, call),
        };
        if !same || unbound || self.compute.bound != Some(bound.id()) {
            let id = bound.id();
            let changed = self.compute.bound != Some(id);
            #[cfg(feature = "frame-work")]
            if let Some(log) = &mut self.work { log.bind(self.cmd, bound, self.compute.bound, true); }
            if changed {
                bound.bind(vk, self.cmd);
            }
            #[cfg(feature = "frame-work")]
            if let Some(log) = &mut self.work { log.add(self.cmd, Input::Resume); }
            if changed {
                self.compute.bound = Some(id);
            }
            let variant = bound.variant();
            let other = changed || variant != self.compute_variant;
            if other {
                self.binds.bound(false, self.draws_recorded, bound.programs());
                if variant != self.compute_variant {
                    self.cmd_pushed_pso = 0;
                }
                self.compute_variant = variant;
            }
            if self.pen.marks() && (other || self.pen.unsaid(false)) {
                let calls = self.draws_recorded + self.dispatches_recorded;
                if self.launches.open() {
                    self.launches.say(calls, bound.programs());
                } else if self.pen.step(self.cmd, false, calls, bound.programs()) {
                    self.graphics_resolved.active = UNRESOLVED;
                }
            }
        }
        super::pass_time::compute(self.cmd, bound, || {
            if threads.is_none() && matches!(call, DrawCall::Dispatch(_)) {
                held.timed_material(self.compute.root.material_words, &self.compute_user, bound)
            } else {
                None
            }
        });
        super::waves::dispatched(bound.shaders()[0], bound.programs()[0]);
        let timed = (super::dispatch_time::active() && call.dispatches() == 1)
            .then(|| super::dispatch_time::binding(bound));
        crate::vk::tape::warm::plan(self.cmd, false, || pso.first_reads());
        self.push(vk, false, pso, threads, self.compute_variant);
        self.push_compute_roots(vk, None);
        self.push_measured(vk);
        if special {
            if crate::external::raw::offered() && pengvin_shader::spirv::raw_reflection_program(c2_program) {
                self.push_at(vk, pengvin_shader::spirv::RAW_REFLECTION_FRAME as usize, &[crate::external::raw::word_for(c2_program)]);
            }
            if crate::external::raw::light_program(c2_program) {
                let raw = u32::from(crate::external::raw::reconstructs());
                self.push_at(vk, pengvin_shader::spirv::RAW_REFLECTION_FRAME as usize, &[raw]);
            }
            if matches!(c2_program, pengvin_shader::spirv::TREE_CULL | pengvin_shader::spirv::CHILD_CULL) {
                const AT: u32 = pengvin_shader::spirv::TREE_FADE_WORD;
                let pair = super::TREE_HANDOFF.load(std::sync::atomic::Ordering::Relaxed);
                let table = if f32::from_bits(pair as u32) > 1.0 {
                    super::tree_visibility::upload(c2_program, |bytes| self.transient(bytes))
                } else {
                    0
                };
                let words = [pair as u32, (pair >> 32) as u32, table as u32, (table >> 32) as u32];
                // Publish the stock scale and clear the table address on a live reset.
                self.push_at(vk, AT as usize, &words);
            }
            if super::c2::resolve(c2_program) {
                // Keep the command-list shadow of the shared graphics push range coherent.
                let words = super::c2::words(c2_program, self.cmd_pushed[4], &self.c2_clears);
                self.foreign |= words != [0; 8];
                if words != [0; 8] && !self.planned() {
                    // A full private clear may have been emitted by end_rendering above.
                    let (stage, access) = barriers::mask_for_queue(
                        self.barrier_queue(),
                        backend::VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                            | backend::VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                        backend::VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                        backend::VK_ACCESS_2_MEMORY_WRITE_BIT,
                    );
                    barriers::emit(
                        self.cmd,
                        stage,
                        access,
                        backend::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        backend::VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                    );
                }
                self.push_at(vk, 40, &words);
            }
            if c2_program == super::objects::BVH_DECOMPRESS
                && (super::readback::values_copied() || crate::um::shared())
                && let Some(header) = decompressed_in_place(&self.cmd_pushed)
            {
                if super::readback::values_copied() {
                    self.readback.values.push((header, 4));
                } else {
                    super::sync::hold(self.cmd, pengvin_linux::mem::far::direct(header as usize));
                }
            }
            if super::c2::long_program(c2_program) {
                // Always publish both values, including when a camera rejects a fit.
                const AT: u32 = pengvin_shader::spirv::SUN_BIAS_WORD;
                let fit = super::SUN_FIT.load(std::sync::atomic::Ordering::Relaxed);
                let words = super::sun_resolve_words(fit);
                if words[1] != 0 && pengvin_shader::spirv::sun_caster_program(c2_program) {
                    static FIRST: std::sync::Once = std::sync::Once::new();
                    FIRST.call_once(|| tracing::info!(program = c2_program,
                        "sun shadows: C2/C3 overlap requested for four-region caster culling"));
                }
                self.push_at(vk, AT as usize, &words);
            }
        }
        self.title_work_outside();
        if special && !self.planned() && plan::counts_luminance(c2_program) {
            let compute = backend::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            let read = backend::VK_ACCESS_2_SHADER_READ_BIT;
            let write = backend::VK_ACCESS_2_SHADER_WRITE_BIT;
            let access = if c2_program == super::objects::COUNT_LUMINANCE { read | write } else { read };
            barriers::emit(self.cmd, compute, write, compute, access);
        }
        let root_args = programs.map(|_| compute_push_words_from(&self.cmd_pushed, threads));
        if let Some(binding) = timed {
            let groups = match call { DrawCall::Dispatch(n) => n, _ => [0; 3] };
            let mark = super::dispatch_time::begin(vk, self.cmd, self.kind, pso, binding, groups);
            self.emit_call(vk, self.cmd, call, programs, root_args.as_ref());
            if let Some(mark) = mark { super::dispatch_time::end(vk, self.cmd, mark); }
        } else if threads.is_some() || !(self.swarm_filled(vk, call) || self.launch_filled(vk, call)) {
            self.emit_call(vk, self.cmd, call, programs, root_args.as_ref());
        }
    }

    fn compute_clobbered(&mut self) {
        self.compute.bound = None;
        self.heap_seen = None;
        self.cmd_pushed_bytes = 0;
        self.cmd_pushed_pso = 0;
        self.dirty_stages.mark_all();
    }

    pub(crate) fn record_draw(&mut self, vertex_count: u32, instance_count: u32, start_vertex: u32, start_instance: u32) {
        #[cfg(feature = "frame-work")]
        self.witness_draw(false, [vertex_count, instance_count, start_vertex, 0, start_instance]);
        self.draw(
            false,
            DrawCall::Vertices {
                count: vertex_count,
                instances: instance_count,
                first: start_vertex,
                first_instance: start_instance,
            },
        );
    }

    pub(crate) fn record_draw_indexed(
        &mut self,
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    ) {
        #[cfg(feature = "frame-work")]
        self.witness_draw(true, [index_count, instance_count, start_index, base_vertex as u32, start_instance]);
        self.draw(
            false,
            DrawCall::Indexed {
                count: index_count,
                instances: instance_count,
                first: start_index,
                base_vertex,
                first_instance: start_instance,
            },
        );
    }

    pub(crate) fn record_dispatch_threads(&mut self, threads: [u32; 3], wave32: bool) {
        let pso = self.compute.pso.as_deref();
        if pso.is_some_and(|p| p.wave32 != wave32) {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| tracing::warn!(wave32, "a DispatchX's wave size differs from its pipeline's"));
        }
        let size = pso.and_then(|p| p.dispatch).map_or([1; 3], |args| args.threads);
        let groups = dispatch_groups(threads, size);
        #[cfg(feature = "frame-work")]
        self.work(|| Input::Dispatch { groups, threads: Some((threads, size)) });
        #[cfg(feature = "frame-work")]
        self.witness_work(false, "dispatch", &[groups, threads].concat().iter().map(|&n| u64::from(n)).collect::<Vec<_>>(), &[]);
        self.dispatch(Some(threads), DrawCall::Dispatch(groups));
    }

    pub(crate) fn record_dispatch(&mut self, x: u32, y: u32, z: u32) {
        #[cfg(feature = "frame-work")]
        self.work(|| Input::Dispatch { groups: [x, y, z], threads: None });
        #[cfg(feature = "frame-work")]
        self.witness_work(false, "dispatch", &[x, y, z].map(u64::from), &[]);
        self.dispatch(None, DrawCall::Dispatch([x, y, z]));
    }

    pub(crate) fn record_dispatch_mesh(&mut self, x: u32, y: u32, z: u32) {
        if (y, z) != (1, 1) {
            warn_once!("DispatchMesh with ThreadGroupCountY or Z not 1: run with 1, as the console does");
        }
        let groups = console_mesh_groups(x, y, z);
        #[cfg(feature = "frame-work")]
        self.work(|| Input::Mesh { raw: [x, y, z], groups });
        #[cfg(feature = "frame-work")]
        self.witness_work(true, "mesh", &groups.map(u64::from), &[]);
        if self.join_depth(depth::Groups::Given(groups[0])) || self.join_rows(depth::Groups::Given(groups[0])) {
            return;
        }
        if self.boxes.pending() || self.mesh_rows.is_some() || self.mesh_batch.emit.is_some() || self.rows.any() {
            self.flush_mesh_rows();
        }
        self.draw(true, DrawCall::Mesh(groups));
    }

    pub(crate) fn record_indirect(&mut self, kind: u32, va: u64, stride: u32, max: u32, count_va: u64) {
        self.wait_for_counts();
        if self.boxes.pending()
            || (self.mesh_rows.is_some() || self.mesh_batch.emit.is_some() || self.rows.any()) && (kind != indirect::ARG_DISPATCH_MESH || max != 1)
        {
            self.flush_mesh_rows();
        }
        if !self.joined.is_empty() && !(matches!(kind, indirect::ARG_DISPATCH | indirect::ARG_DISPATCH_SINGLE)
            && can_direct_indirect(kind, va, u64::from(stride), count_va))
        {
            self.flush_joined();
        }
        if (self.launches.open() || self.swarms.open() || !self.materials.is_empty() || !self.hits.is_empty()) && (max != 1 || !matches!(kind, indirect::ARG_DISPATCH | indirect::ARG_DISPATCH_SINGLE)
            || !can_direct_indirect(kind, va, u64::from(stride), count_va))
        {
            self.close_launches();
            self.close_swarms();
            self.flush_hits();
            self.flush_materials();
        }
        self.mark_used_range(va, u64::from(stride) * u64::from(max.max(1)));
        if count_va != 0 {
            self.mark_used_range(count_va, 4);
        }
        #[cfg(feature = "frame-work")]
        self.witness_indirect(kind, va, stride, max, count_va);
        let fenced = INDIRECT_BARRIERS.on()
            && matches!(kind, indirect::ARG_DISPATCH | indirect::ARG_DISPATCH_SINGLE)
            && self.cmd != 0
            && self.compute.pso.is_some();
        if fenced {
            self.flush_compute_pass();
            self.full_barrier();
        }
        self.record_indirect_calls(kind, va, stride, max, count_va);
        if fenced {
            self.full_barrier();
        }
    }

    fn record_indirect_calls(&mut self, kind: u32, va: u64, stride: u32, max: u32, count_va: u64) {
        let stride = u64::from(stride);
        bound::arguments(kind, [(va, stride * u64::from(max.max(1))), (count_va, 4)]);
        let direct = can_direct_indirect(kind, va, stride, count_va);
        #[cfg(feature = "frame-work")]
        self.work(|| Input::Indirect { kind, va, stride: stride as u32, max, count: count_va, direct });
        match kind {
            indirect::ARG_DISPATCH | indirect::ARG_DISPATCH_SINGLE => {
                if self.compute.pso.is_none() || self.cmd == 0 {
                    return;
                }
                if direct {
                    crate::um::reach("indirect dispatch groups", va, stride * u64::from(max.saturating_sub(1)) + 12);
                    self.dispatch(None, DrawCall::DispatchIndirect { va, stride, count: max });
                    return;
                }
                let kinds = if kind == indirect::ARG_DISPATCH { Records::Dispatch } else { Records::Single };
                let Some(records) = self.dispatch_records(va, stride as u32, max, count_va, kinds) else {
                    warn_once!("an indirect dispatch whose records could not be read is not run");
                    return;
                };
                self.dispatch(None, DrawCall::DispatchIndirect { va: records, stride: 12, count: max });
            }
            indirect::ARG_DISPATCH_MESH => {
                if self.cmd == 0 || self.graphics.pso.as_ref().is_none_or(|p| !p.mesh) {
                    return;
                }
                let groups = depth::Groups::Read { source: va, count: count_va };
                if max == 1 && mesh::tables() && self.join_depth(groups) {
                    return;
                }
                if let Some(call) = mesh::raw(va, stride, max, count_va) {
                    self.draw(true, call);
                    return;
                }
                if backend::get().is_some_and(|vk| vk.mesh_via_compute()) {
                    self.draw(true, DrawCall::indirect(kind, va, stride, max, count_va));
                    return;
                }
                if max == 1 && (self.join_depth(groups) || self.join_rows(groups)) {
                    return;
                }
                let Some(records) = self.mesh_records(va, stride as u32, max, count_va) else {
                    warn_once!("an indirect mesh dispatch whose records could not be read is not run");
                    return;
                };
                self.unread_mesh = Some(DrawCall::indirect(kind, va, stride, max, count_va));
                self.draw(true, DrawCall::indirect(kind, records, 12, max, 0));
                self.unread_mesh = None;
            }
            indirect::ARG_DRAW | indirect::ARG_DRAW_INDEXED => {
                if self.cmd == 0 || self.graphics.pso.as_ref().is_none_or(|p| p.mesh) {
                    return;
                }
                let words = if kind == indirect::ARG_DRAW { 4 } else { 5 };
                if direct {
                    crate::um::reach("indirect draw arguments", va, stride * u64::from(max));
                    if count_va != 0 {
                        crate::um::reach("an indirect draw count", count_va, 4);
                    } else if let Some((records, count)) = self.visible_draws(va, stride as u32, max, words) {
                        self.draw(false, DrawCall::indirect(kind, records, kernels::DRAW_RECORD, max, count));
                        return;
                    }
                    self.draw(false, DrawCall::indirect(kind, va, stride, max, count_va));
                    return;
                }
                let Some(records) = self.draw_records(va, stride as u32, max, count_va, words) else {
                    warn_once!("an indirect draw whose records could not be read is not run");
                    return;
                };
                self.draw(false, DrawCall::indirect(kind, records, kernels::DRAW_RECORD, max, 0));
            }
            _ => {}
        }
    }

    fn copy_memory(&mut self, dst: u64, src: u64, bytes: u64) {
        if dst == 0 || src == 0 || bytes == 0 || self.cmd == 0 {
            return;
        }
        #[cfg(feature = "frame-work")]
        self.work(|| Input::Copy { src, dst, bytes });
        #[cfg(feature = "frame-work")]
        self.witnessed("copy memory", &[bytes], &[(witness::Usage::CopySource, src, bytes, 0), (witness::Usage::CopyTarget, dst, bytes, 0)]);
        crate::um::used("a copy's destination", dst, bytes);
        crate::um::used("a copy's source", src, bytes);
        crate::um::reach("a copy's destination", dst, bytes);
        crate::um::reach("a copy's source", src, bytes);
        let Some(vk) = self.outside_pass() else {
            return;
        };
        self.stray();
        self.own_site(InternalSite::CopyMemory);
        super::pass_time::about(|| sized(bytes));
        copy_device_memory(vk, self.cmd, InternalSite::CopyMemory, dst, src, bytes);
        super::pass_time::copied(self.cmd, bytes);
        self.dirty_stages.mark(barriers::DirtyStages::TRANSFER | barriers::DirtyStages::BUF_TRANSFER);
        self.plan_copy(Kind::Copy, Units::COPY, Memory::Part(src, src + bytes), Memory::Whole(dst, dst + bytes), bytes);
        self.gpu_wrote(dst, bytes);
    }

    fn outside_pass(&mut self) -> Option<&'static backend::VkBackend> {
        self.run_batch();
        self.end_rendering();
        backend::get()
    }

    fn fill_memory(&mut self, dst: u64, bytes: u64, pattern: &[u32]) {
        #[cfg(feature = "frame-work")]
        self.work(|| Input::Fill { dst, bytes, pattern: pattern.into() });
        #[cfg(feature = "frame-work")]
        self.witnessed("fill", &pattern.iter().map(|&w| u64::from(w)).collect::<Vec<_>>(), &[(witness::Usage::Fill, dst, bytes, 0)]);
        if dst == 0 || bytes < 4 || self.cmd == 0 || pattern.is_empty() {
            return;
        }
        crate::um::used("a fill's destination", dst, bytes);
        crate::um::reach("a fill's destination", dst, bytes);
        let Some(vk) = self.outside_pass() else {
            return;
        };
        self.stray();
        let cmd = self.cmd;
        self.own_site(InternalSite::FillMemory);
        let unit = 4 * pattern.len() as u64;
        let bytes = bytes / unit * unit;
        super::pass_time::about(|| sized(bytes));
        if pattern.iter().all(|&w| w == pattern[0]) {
            let range = VkDeviceAddressRange { address: to_gpu_va(dst), size: bytes };
            marked(cmd, InternalSite::FillMemory, || unsafe { (vk.fns.cmd_fill_memory)(cmd, &range, 0, pattern[0]) });
        } else {
            let first = bytes.min(65536 / unit * unit);
            let words: Vec<u32> = pattern.iter().copied().cycle().take((first / 4) as usize).collect();
            let range = VkDeviceAddressRange { address: to_gpu_va(dst), size: first };
            marked(cmd, InternalSite::UpdateMemory, || unsafe {
                (vk.fns.cmd_update_memory)(cmd, &range, 0, first, words.as_ptr().cast());
            });
            let mut filled = first;
            while filled < bytes {
                crate::d3d12x::sync::memory_barrier(cmd);
                let n = filled.min(bytes - filled);
                copy_device_memory(vk, cmd, InternalSite::FillCopyMemory, dst + filled, dst, n);
                filled += n;
            }
        }
        super::pass_time::copied(cmd, bytes);
        self.dirty_stages.mark(barriers::DirtyStages::TRANSFER | barriers::DirtyStages::BUF_TRANSFER);
        self.plan_copy(Kind::Clear, plan::WIPES, Memory::Nowhere, Memory::Whole(dst, dst + bytes), bytes / 2);
        self.gpu_wrote(dst, bytes);
    }

    fn host_visible(&mut self) {
        if !self.planned() && crate::um::shared() && self.dirty_stages.show_host() {
            self.pause_rendering();
            host_barrier(self.cmd);
        }
    }

    fn write_marker(&mut self, dst: u64, values: &[u32], bottom: bool) {
        let stage = if bottom {
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT
        } else {
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT
        };
        self.write_marker_after(dst, values, stage);
    }

    fn write_marker_after(&mut self, dst: u64, values: &[u32], stage: u64) {
        if dst == 0 {
            return;
        }
        if self.cmd == 0 {
            static LOGGED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                tracing::error!(at = format_args!("{dst:#x}"), ?values, kind = self.kind, "a value the title writes is lost: its list has no command buffer");
            }
            return;
        }
        #[cfg(feature = "frame-work")]
        self.witnessed("marker", &[u64::from(stage != VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT), u64::from(values[0])], &[(witness::Usage::Marker, dst, 4 * values.len() as u64, 0)]);
        self.seg_work = true;
        self.run_batch();
        if stage == RELEASED || self.planned() || self.queries.has_pending_clocks() {
            self.end_rendering();
        }
        self.stray();
        let Some(vk) = backend::get() else {
            return;
        };
        crate::um::reach("a marker's destination", dst, 4 * values.len() as u64);
        let bottom = stage != VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
        if bottom {
            self.host_visible();
        }
        let mark = |at: u64, size: u64, marker: u32| {
            let info = VkMemoryMarkerInfo {
                sType: VK_STRUCTURE_TYPE_MEMORY_MARKER_INFO_AMD,
                pNext: std::ptr::null(),
                stage,
                dst: VkDeviceAddressRange { address: to_gpu_va(at), size },
                flags: backend::TITLE_ADDRESS,
                marker,
            };
            unsafe { (vk.fns.cmd_write_marker)(self.cmd, &info) };
        };
        match *values {
            [low, 0] if stage == RELEASED && dst.is_multiple_of(8) => mark(dst, 8, low),
            _ => values.iter().enumerate().for_each(|(k, &v)| mark(dst + 4 * k as u64, 4, v)),
        }
        self.dirty_stages.mark(barriers::DirtyStages::TRANSFER | barriers::DirtyStages::BUF_TRANSFER);
        if bottom {
            // The title may poll the value before the list ends.
            self.host_visible();
        }
        self.plan_marker(dst, 4 * values.len() as u64);
        self.readback.value_written(dst, 4 * values.len() as u64);
        let mark = match *values {
            [value] => Some((u64::from(value), false)),
            [low, high] => Some((u64::from(low) | u64::from(high) << 32, true)),
            _ => None,
        };
        if let Some((value, wide)) = mark {
            crate::d3d12x::queue::marked(self.cmd, dst, value, wide, stage == RELEASED);
        }
    }

    /// `D3D12XBOX_WRITE_VALUE_BOP_FLAG_GPU_TIMESTAMP`: the card's clock, 64 bits at `dst`, taken when
    /// the work before it has finished. False where the driver cannot write it.
    fn write_clock(&mut self, dst: u64) -> bool {
        if dst == 0 || self.cmd == 0 {
            return true;
        }
        #[cfg(feature = "frame-work")]
        self.witnessed("clock", &[], &[(witness::Usage::Marker, dst, 8, 0)]);
        self.seg_work = true;
        self.run_batch();
        self.stray();
        let Some(vk) = backend::get() else {
            return true;
        };
        match self.record_clock(vk, dst) {
            commands::ClockWriteOutcome::Written => {
                if !self.rendering {
                    self.plan_marker(dst, 8);
                }
                self.dirty_stages.mark(barriers::DirtyStages::TRANSFER | barriers::DirtyStages::BUF_TRANSFER);
                self.readback.value_written(dst, 8);
                crate::um::reach("a marker's destination", dst, 8);
                true
            }
            commands::ClockWriteOutcome::SkippedInvalidDestination => true,
            commands::ClockWriteOutcome::Fallback(why) => {
                static SEEN: std::sync::Once = std::sync::Once::new();
                SEEN.call_once(|| tracing::error!(%why, "the driver does not write the card's clock: a GPU timestamp the title asks for is the value it passed, 0"));
                false
            }
        }
    }

    fn barrier_point(&mut self) {
        self.run_batch();
        self.pause_rendering();
        self.rest();
    }

    fn full_barrier(&mut self) {
        self.barrier_point();
        self.counts_unread = false;
        if self.planned() {
            return self.full_ask();
        }
        barriers::full_barrier(self.cmd);
        self.dirty_stages.clear_all();
    }

    fn on_dma(&self) -> bool {
        self.kind == 3 && backend::get().is_some_and(|vk| vk.copies_on_dma())
    }

    fn try_leading_wait(&mut self, gate: Gate) -> bool {
        if self.seg_work {
            return false;
        }
        // Keep the first buffer behind the wait instead of cutting off an empty buffer.
        self.seg_work = true;
        self.gates.push((0, Hold::Memory(gate)));
        true
    }

    fn gate(&mut self, gate: Gate) -> bool {
        if self.cmd == 0 {
            return false;
        }
        if !self.cut(Hold::Memory(gate)) {
            tracing::error!(?gate, kind = self.kind, "a memory wait has no command buffer to continue in: it waits on the GPU");
            return false;
        }
        static SEEN: [std::sync::Once; 4] = [const { std::sync::Once::new() }; 4];
        SEEN[(self.kind & 3) as usize].call_once(|| tracing::info!(?gate, kind = self.kind, "a list waits on memory: the rest of the list is submitted after the marker that writes the value, or once the CPU sees it there"));
        true
    }

    fn cut(&mut self, hold: Hold) -> bool {
        if self.cmd == 0 {
            return false;
        }
        self.run_batch();
        let Some(vk) = backend::get() else {
            return false;
        };
        let Some(next) = self.continuation(vk) else {
            return false;
        };
        self.end_rendering();
        self.quiesce();
        self.record_readbacks();
        self.pen.rest(self.cmd);
        self.host_visible();
        self.end_cmd(vk);
        self.pen.close(super::sync::closed(self.cmd));
        self.gates.push((self.opened.len(), hold));
        self.go_on(next);
        true
    }

    fn go_on(&mut self, next: VkCommandBuffer) {
        self.switch_cmd(next, |list, cmd| {
            list.open(cmd);
            if !list.planned() {
                crate::vk::probe::tag(cmd, list.calls);
            }
        });
    }

    fn switch_cmd(&mut self, next: VkCommandBuffer, on_open: impl FnOnce(&mut Self, VkCommandBuffer)) {
        self.cmd = next;
        self.quad_on_card = self.fresh_mask();
        on_open(self, next);
        self.reset_cmd_vulkan_state();
    }

    fn gpu_wrote(&mut self, at: u64, len: u64) {
        self.gpu_wrote_spans([(at, len)]);
    }

    fn gpu_wrote_spans(&mut self, spans: impl IntoIterator<Item = (u64, u64)>) {
        let jobs = textures::gpu_write_jobs(spans);
        if jobs.is_empty() {
            return;
        }
        if self.on_dma() {
            static SEEN: std::sync::Once = std::sync::Once::new();
            SEEN.call_once(|| tracing::info!("a copy list wrote texture memory: its retile runs on a compute lane once the copy is done"));
            crate::d3d12x::sync::retile_after(self.cmd, jobs);
            return;
        }
        self.quiesce();
        if self.planned() {
            return self.plan_retiles(jobs);
        }
        self.rest();
        crate::d3d12x::sync::memory_barrier(self.cmd);
        self.pen.own(self.cmd, *b"RTIL", jobs.len() as u32);
        let mut used = textures::RetileHold::with_capacity(jobs.len());
        textures::time_retiles(self.cmd, &jobs);
        used.record(self.cmd, jobs);
        self.rest();
        crate::d3d12x::sync::hold(self.cmd, used);
        crate::d3d12x::sync::memory_barrier(self.cmd);
        self.compute_clobbered();
    }

    /// Lays the mods' pictures over `res`, which the title is done drawing or copying into.
    fn lay_over(&mut self, res: This) {
        if self.cmd == 0 || self.kind != 0 {
            return;
        }
        let Some(made) = resource::made(res) else {
            return;
        };
        let layers = super::texture_layers::over(&made.desc);
        if layers.is_empty() {
            return;
        }
        let Some((image, _)) = textures::lookup(&made) else {
            return;
        };
        let Some(vk) = backend::get() else {
            return;
        };
        self.hud.other_write(image.image, made.desc.format);
        self.stray();
        crate::d3d12x::sync::memory_barrier(self.cmd);
        for layer in layers {
            let at = self.transient(layer.upload_bytes());
            if at == 0 {
                continue;
            }
            // SAFETY: the allocator gave this list `upload_bytes` writable bytes at `at`.
            let upload = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, layer.upload_bytes()) };
            let regions: Vec<_> = layer
                .pack(upload)
                .map(|([left, top, right, bottom], offset, size)| VkDeviceMemoryImageCopy {
                    sType: VK_STRUCTURE_TYPE_DEVICE_MEMORY_IMAGE_COPY_KHR,
                    pNext: std::ptr::null(),
                    range: VkDeviceAddressRange { address: to_gpu_va(at + offset as u64), size: size as u64 },
                    flags: backend::TITLE_ADDRESS,
                    rowLength: 0,
                    imageHeight: 0,
                    subresource: image_layers(VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1),
                    layout: VK_IMAGE_LAYOUT_GENERAL,
                    offset: VkOffset3D { x: left as i32, y: top as i32, z: 0 },
                    extent: VkExtent3D { width: right - left, height: bottom - top, depth: 1 },
                })
                .collect();
            self.own_site(InternalSite::CopyMemoryToImage);
            copy_memory_image(vk, self.cmd, image.image, &regions, true);
            layer.count();
        }
        crate::d3d12x::sync::memory_barrier(self.cmd);
        self.stray();
        self.note_readback_image(image.image);
    }

    fn copy_buffer_texture(
        &mut self,
        to_image: bool,
        (image, memory): (NativeImageHandle, Memory),
        region: VkDeviceMemoryImageCopy,
        copy: PlacedCopy,
    ) {
        if self.cmd == 0 {
            return;
        }
        let Some(vk) = self.outside_pass() else {
            return;
        };
        #[cfg(feature = "frame-work")]
        self.work(|| Input::ImageCopy { to_image, address: region.range.address, bytes: region.range.size });
        let card = VkDeviceMemoryImageCopy {
            range: VkDeviceAddressRange { address: to_gpu_va(region.range.address), ..region.range },
            ..region
        };
        self.stray();
        self.own_site(if to_image { InternalSite::CopyMemoryToImage } else { InternalSite::CopyImageToMemory });
        copy_memory_image(vk, self.cmd, image.image, &[card], to_image);
        // Both directions touch a buffer (`to_image` reads a buffer, `!to_image` writes one), so
        // keep `COPY_BIT` live for subsequent WAR/RAW buffer barriers on this command list.
        self.dirty_stages.mark(barriers::DirtyStages::TRANSFER | barriers::DirtyStages::BUF_TRANSFER);
        let placed = Memory::Part(region.range.address, region.range.address + region.range.size);
        let (reads, writes) = if to_image { (placed, memory) } else { (memory, placed) };
        self.plan_copy(Kind::Copy, Units::COPY, reads, writes, region.range.size);
        if !to_image && textures::held(region.range.address, region.range.size) {
            self.gpu_wrote_spans(copy.spans(region.range.address));
        }
    }

    fn copy_images(
        &mut self,
        (src_dxgi, (src, src_image)): (u32, (NativeImageHandle, Arc<NativeImage>)),
        (dst_va, dst_dxgi, (dst, dst_image)): (u64, u32, (NativeImageHandle, Arc<NativeImage>)),
        [reads, writes]: [Memory; 2],
        regions: &[VkImageCopy2],
    ) {
        if self.cmd == 0 || regions.is_empty() {
            return;
        }
        if (src_dxgi, dst_dxgi) == (textures::PACKED4_DXGI, textures::PACKED4_DXGI) && src.format != dst.format {
            warn_once!("a copy between a 4-bit target and a 4-bit texture is not recorded (dev.gpu.wide_4bit_targets=false records it)");
            return;
        }
        self.hud.other_write(dst.image, dst_dxgi);
        if a8_copy::needs_staging(src_dxgi, dst_dxgi, src, dst) {
            let Some(packed) = a8_copy::pack(src, dst, regions) else {
                a8_copy::invalid();
                return;
            };
            let copy = a8_copy::Copy::new(src_image, dst_image, packed, src, dst);
            if self.cut(Hold::A8Copy(Arc::new(copy))) {
                self.overwritten(dst_va, dst.image);
            } else {
                crate::d3d12x::report_failure("no command buffer to continue a list at an A8 texture copy", false);
            }
            return;
        }
        self.overwritten(dst_va, dst.image);
        let Some(vk) = self.outside_pass() else {
            return;
        };
        self.stray();
        let cmd = self.cmd;
        self.own_site(InternalSite::CopyImage);
        super::pass_time::about(|| format!("format {} to {}, {}x{}, {} regions",
            src.format, dst.format, regions[0].extent.width, regions[0].extent.height, regions.len()));
        marked(cmd, InternalSite::CopyImage, || unsafe {
            vk.ctx.copy_image(cmd, (src.image, VK_IMAGE_LAYOUT_GENERAL), (dst.image, VK_IMAGE_LAYOUT_GENERAL), regions);
        });
        self.dirty_stages.mark(barriers::DirtyStages::TRANSFER);
        let texels = regions.iter().map(|r| u64::from(r.extent.width) * u64::from(r.extent.height) * u64::from(r.extent.depth.max(r.dstSubresource.layerCount)));
        self.plan_copy(Kind::Copy, Units::COPY, reads, writes, (8 * texels.sum::<u64>()).min(reads.bytes()).min(writes.bytes()));
    }

    #[cfg(test)]
    pub(crate) fn graphics_user(&self) -> &[u32; USER_DATA] {
        &self.graphics_user
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> (u64, u64, bool) {
        (self.draws_recorded, self.dispatches_recorded, self.rendering)
    }
}

fn restart_index(format: u32) -> u32 {
    match index_type(format) {
        backend::VK_INDEX_TYPE_UINT16 => 0xffff,
        backend::VK_INDEX_TYPE_UINT8 => 0xff,
        _ => 0xffff_ffff,
    }
}

fn input_buffer(va: u64, size: u32, stride: u32) -> (u64, u32) {
    if va == 0 || size == 0 || stride > 0x3fff {
        return (0, 0);
    }
    let available = super::descriptors::native::available_bytes("input buffer", va, u64::from(size), &[size, stride]);
    if available < u64::from(stride) {
        return (0, 0);
    }
    if u64::from(size) + u64::from(stride - 1) <= available {
        return (va, size);
    }
    let available = available - available % u64::from(stride);
    (va, u64::from(size).min(available) as u32)
}

fn index_type(format: u32) -> u32 {
    match format {
        57 => backend::VK_INDEX_TYPE_UINT16,
        62 => backend::VK_INDEX_TYPE_UINT8,
        _ => backend::VK_INDEX_TYPE_UINT32,
    }
}

fn index_bytes(format: u32) -> u32 {
    match format {
        57 => 2,
        62 => 1,
        _ => 4,
    }
}

impl CommandList {
    fn new_boxed(kind: u32) -> Box<Self> {
        let table = if crate::device::newer() {
            &NEWER_FUNCTIONS
        } else {
            &FUNCTIONS
        };
        Box::new(CommandList {
            object: Object::new(table),
            kind,
            put: std::ptr::null_mut(),
            limit: std::ptr::null_mut(),
            limit_draw: std::ptr::null_mut(),
            limit_api: std::ptr::null_mut(),
            unbiased: std::ptr::null_mut(),
            reserved: [0; 64],
            cpu: [0; 4],
            graphics_headers: [0; 128],
            compute_headers: [0; 128],
            pipeline_shadow: [0; 8],
            newer: [0; 256],
            allocator: std::ptr::null(),
            cmd: 0,
            closed: true,
            recording_error: S_OK,
            rendering: false,
            hud: Default::default(),
            twin_same: None,
            targets: pipeline::Targets::default(),
            graphics: BindPoint::default(),
            compute: BindPoint::default(),
            compute_variant: None,
            graphics_layout: None,
            compute_layout: None,
            graphics_user: [0; USER_DATA],
            compute_user: [0; USER_DATA],
            descriptor_heaps: [0; 2],
            roots: Box::default(),
            cmd_pushed: [0; 64],
            cmd_pushed_bytes: 0,
            cmd_pushed_pso: 0,
            heap_seen: None,
            mesh_rows: None,
            depth: depth::Pending::default(),
            leaves: leaves::Pending::default(),
            rows: rows::Pending::default(),
            table_jobs: tables::Jobs::default(),
            materials: Vec::new(),
            hits: Vec::new(),
            launches: Default::default(),
            swarms: Default::default(),
            plan: None,
            mesh_shape: None,
            joined: Default::default(),
            measured: None,
            instead: None,
            counts_unread: false,
            mesh_batch: MeshBatch::default(),
            unread_mesh: None,
            applied_dynamic: AppliedDynamic::default(),
            dynamic_dirty: DYN_ALL,
            upload_cur: [(0, 0); 2],
            vertex_buffers: [[0; 4]; VB_SLOTS],
            vertex_buffer_sizes: [0; VB_SLOTS],
            vb_table_va: 0,
            vb_dirty: true,
            index_buffer: BoundIndexBuffer::default(),
            ib_dirty: true,
            shadows_traced: false,
            rtvs: [None; 8],
            rtv_count: 0,
            dsv: None,
            has_rtv: false,
            targets_dirty_cleared: false,
            viewports: [VkViewport::default(); 16],
            viewport_count: 0,
            scissors: [VkRect2D::default(); 16],
            scissor_count: 0,
            topology: Some(backend::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST),
            rect_stage: false,
            blend_constants: [0.0; 4],
            stencil_ref_front: 0,
            stencil_ref_back: 0,
            sample_mask: sample_mask::ALL,
            pipeline_after_mask: false,
            quad_hidden: 0,
            quad_on_card: Some(sample_mask::ALL),
            depth_bounds_min: 0.0,
            depth_bounds_max: 1.0,
            depth_bias: None,
            shading_rate: [1, 1],
            vrs_active: false,
            fast_lighting: false,
            #[cfg(feature = "frame-work")]
            work: None,
            #[cfg(feature = "frame-work")]
            witness: None,
            draws_recorded: 0,
            dispatches_recorded: 0,
            calls: 0,
            pass: 0,
            recording: 0,
            queries: Default::default(),
            boxes: Default::default(),
            predicate: Default::default(),
            restart: None,
            gates: Vec::new(),
            batch: None,
            overdue: Vec::new(),
            builds: Vec::new(),
            spare_records: Vec::new(),
            stream_rows: commands::StreamRows::default(),
            seg_work: false,
            opened: Vec::new(),
            dirty_stages: barriers::DirtyStages::ALL,
            pending_clears: Vec::new(),
            used_pages: [0; USED_PAGE_SLOTS],
            compute_resolved: Resolved::new(),
            graphics_resolved: Resolved::new(),
            resolved_epoch: pipeline::release_epoch(),
            readback: ReadbackListState::default(),
            binds: super::last_binds::Binds::kept(),
            pen: Pen::default(),
            c2_pass: None,
            c2_clears: Vec::new(),
            foreign: false,
            read_depth: None,
            aside: Default::default(),
        })
    }
}

pub(crate) extern "win64" fn create_list(
    _: This,
    _node_mask: u32,
    kind: u32,
    allocator_ptr: This,
    initial_pso: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator_ptr.is_null() {
        return E_INVALIDARG;
    }
    let mut l = CommandList::new_boxed(kind);
    l.reset_state(allocator_ptr, initial_pso);
    if l.recording_error != S_OK {
        return l.recording_error;
    }
    object::hand_out(LIST, l, iid, &LIST_IIDS, out)
}

#[repr(C)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "win64" fn create_list_x(
    this: This,
    desc: *const ListDesc,
    allocator_ptr: This,
    initial_pso: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    create_list(this, desc.nodes, desc.kind, allocator_ptr, initial_pso, iid, out)
}

extern "win64" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}

extern "win64" fn list_release(this: This) -> u32 {
    object::release_boxed::<CommandList>(this)
}

extern "win64" fn list_type(this: This) -> u32 {
    list(this).kind
}

extern "win64" fn close(this: This) -> HRESULT {
    if aside::close(this) {
        return S_OK;
    }
    close_now(this)
}

fn close_now(this: This) -> HRESULT {
    let _closing = pengvin_probe::span!("d3d12x: a command list closes");
    let l = list(this);
    screen_finished(l);
    l.wait_for_counts();
    l.run_batch();
    if l.shadows_traced {
        l.finish_shadows();
    }
    l.close_queries();
    l.end_rendering();
    l.quiesce();
    l.record_readbacks();
    l.pen.rest(l.cmd);
    l.host_visible();
    if l.cmd != 0
        && let Some(vk) = backend::get()
    {
        l.end_cmd(vk);
    }
    #[cfg(feature = "frame-work")]
    if let Some(log) = &mut l.work {
        log.add(l.cmd, Input::Close);
        log.close(&l.opened);
    }
    l.closed = true;
    l.graphics.clear_pipeline();
    l.compute.clear_pipeline();
    l.upload_cur = [(0, 0); 2];
    l.stream_rows.reset();
    if l.recording_error != S_OK {
        l.abandon();
        l.cmd = 0;
        return l.recording_error;
    }
    l.compute_resolved.clear_active();
    l.graphics_resolved.clear_active();
    let rows = l.roots.finished();
    if !rows.is_empty() {
        if l.gates.iter().any(|&(end, _)| end != 0) {
            let rows = Arc::new(rows);
            for &(end, _) in &l.gates {
                if end != 0 {
                    super::sync::hold(l.opened[end - 1].0, Arc::clone(&rows));
                }
            }
            super::sync::hold(l.cmd, rows);
        } else {
            super::sync::hold(l.cmd, rows);
        }
    }
    let closed = super::sync::closed(l.cmd);
    l.binds.closed(closed);
    l.pen.close(closed);
    S_OK
}

extern "win64" fn reset(this: This, allocator_ptr: This, pipeline_ptr: This) -> HRESULT {
    if allocator_ptr.is_null() {
        return E_INVALIDARG;
    }
    if aside::reset(this, allocator_ptr, pipeline_ptr) {
        return S_OK;
    }
    reset_now(this, allocator_ptr, pipeline_ptr)
}

fn reset_now(this: This, allocator_ptr: This, pipeline_ptr: This) -> HRESULT {
    let l = list(this);
    if !l.closed && let Some(vk) = l.outside_pass() && l.cmd != 0 {
        if l.planned() {
            crate::vk::tape::unsealed(l.cmd);
        } else {
            vk.end_command_buffer(l.cmd);
        }
    }
    l.reset_state(allocator_ptr, pipeline_ptr);
    l.recording_error
}

extern "win64" fn reset_x(this: This, allocator_ptr: This, pipeline_ptr: This, _flags: u32) -> HRESULT {
    reset(this, allocator_ptr, pipeline_ptr)
}

extern "win64" fn clear_state(this: This, pipeline_ptr: This) {
    let l = list(this);
    l.end_rendering();
    l.clear_predication();
    #[cfg(feature = "frame-work")]
    l.work(|| Input::ClearState);
    l.reset_api_state();
    if !pipeline_ptr.is_null() {
        l.set_pipeline(pipeline_ptr);
    }
}

extern "win64" fn draw(this: This, count: u32, instances: u32, first: u32, start: u32) {
    list(this).record_draw(count, instances, first, start);
}

extern "win64" fn draw_indexed(this: This, count: u32, instances: u32, first: u32, base: i32, start: u32) {
    let l = boxes::held(this);
    if !l.count_box(count, instances, first, base, start) {
        l.settle();
        l.record_draw_indexed(count, instances, first, base, start);
    }
}

extern "win64" fn draw_indexed_x(this: This, va: u64, format: u32, count: u32, offset: u32) {
    let l = list(this);
    l.set_index_buffer_raw(va, count.saturating_add(offset).saturating_mul(index_bytes(format)), format);
    l.record_draw_indexed(count, 1, offset, 0, 0);
}

extern "win64" fn dispatch(this: This, x: u32, y: u32, z: u32) {
    compute_state(this).record_dispatch(x, y, z);
}

extern "win64" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    crate::light::Counter::DispatchX.add(1);
    const USE_THREAD_DIMENSIONS: u32 = 0x20;
    const W32: u32 = 0x8000;
    if flags & USE_THREAD_DIMENSIONS != 0 {
        compute_state(this).record_dispatch_threads([x, y, z], flags & W32 != 0);
    } else {
        compute_state(this).record_dispatch(x, y, z);
    }
}

extern "win64" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
    let l = staging(this);
    l.flush_compute_pass();
    l.record_dispatch_mesh(x, y, z);
}

extern "win64" fn set_pipeline(this: This, pso: This) {
    staging(this).set_pipeline(pso);
}

extern "win64" fn compute_root_signature(this: This, root: This) {
    compute_state(this).set_root_signature(false, root);
}

extern "win64" fn graphics_root_signature(this: This, root: This) {
    staging(this).set_root_signature(true, root);
}

extern "win64" fn compute_table(this: This, i: u32, handle: u64) {
    compute_state(this).set_root_table(false, i, handle);
}

extern "win64" fn graphics_table(this: This, i: u32, handle: u64) {
    staging(this).set_root_table(true, i, handle);
}

extern "win64" fn compute_constant(this: This, i: u32, v: u32, at: u32) {
    compute_state(this).set_root_u32(false, i, at, v);
}

extern "win64" fn graphics_constant(this: This, i: u32, v: u32, at: u32) {
    staging(this).set_root_u32(true, i, at, v);
}

extern "win64" fn compute_constants(this: This, i: u32, n: u32, v: *const u32, at: u32) {
    if !v.is_null() && n > 0 {
        let slice = unsafe { std::slice::from_raw_parts(v, n as usize) };
        compute_state(this).set_root_constants(false, i, at, slice);
    }
}

extern "win64" fn graphics_constants(this: This, i: u32, n: u32, v: *const u32, at: u32) {
    if !v.is_null() && n > 0 {
        let slice = unsafe { std::slice::from_raw_parts(v, n as usize) };
        staging(this).set_root_constants(true, i, at, slice);
    }
}

extern "win64" fn compute_view(this: This, i: u32, va: u64) {
    compute_state(this).set_root_descriptor(false, i, va);
}

extern "win64" fn graphics_view(this: This, i: u32, va: u64) {
    staging(this).set_root_descriptor(true, i, va);
}

extern "win64" fn descriptor_heaps(this: This, n: u32, heaps_ptr: *const This) {
    if heaps_ptr.is_null() || aside::heaps(this, n, heaps_ptr) {
        return;
    }
    heaps_now(this, n, heaps_ptr);
}

fn heaps_now(this: This, n: u32, heaps_ptr: *const This) {
    // Selecting heaps only changes CPU state, so a wait can still lead the list.
    let l = settled(this);
    let heaps = unsafe { std::slice::from_raw_parts(heaps_ptr, n as usize) };
    let mut changed = false;
    for &h in heaps {
        if let Some((kind, start)) = heap::heap_kind_and_start(h) {
            match kind {
                0 if l.descriptor_heaps[0] != start => {
                    l.descriptor_heaps[0] = start;
                    changed = true;
                }
                1 if l.descriptor_heaps[1] != start => {
                    l.descriptor_heaps[1] = start;
                    changed = true;
                }
                _ => {}
            }
        }
    }
    #[cfg(feature = "frame-work")]
    if let Some(log) = &mut l.work {
        log.add(l.cmd, Input::Heaps(l.descriptor_heaps));
    }
    if changed {
        l.graphics.spill_dirty = true;
        l.compute.spill_dirty = true;
        l.mesh_batch.invalid = true;
        l.cmd_pushed_pso = 0;
    }
}

fn drawn_topology(topology: u32, provider: crate::vk::host::ProviderFacts) -> (Option<u32>, bool) {
    match backend::d3d12_topology_to_vk(topology, provider) {
        None if topology == 17 => (Some(backend::VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST), true),
        next => (next, false),
    }
}

extern "win64" fn topology(this: This, topo: u32) {
    let Some(vk) = backend::get() else {
        return;
    };
    let l = staging(this);
    let (next, rect_stage) = drawn_topology(topo, vk.ctx.host().provider);
    l.rect_stage = rect_stage;
    if l.topology != next {
        l.topology = next;
        l.dynamic_dirty |= DYN_TOPOLOGY;
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct D3d12Viewport {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    min: f32,
    max: f32,
}

extern "win64" fn viewports(this: This, n: u32, vp_ptr: *const D3d12Viewport) {
    if vp_ptr.is_null() {
        return;
    }
    let l = staging(this);
    let n = (n as usize).min(16);
    let slice = unsafe { std::slice::from_raw_parts(vp_ptr, n) };
    let mut next = [VkViewport::default(); 16];
    for (k, v) in slice.iter().enumerate() {
        next[k] = VkViewport {
            x: v.x,
            y: v.y + v.h,
            width: v.w,
            height: -v.h,
            minDepth: v.min,
            maxDepth: v.max,
        };
    }
    if viewports_eq(&l.viewports[..l.viewport_count], &next[..n]) {
        return;
    }
    l.flush_mesh_rows();
    l.viewports[..n].copy_from_slice(&next[..n]);
    l.viewport_count = n;
    l.dynamic_dirty |= DYN_VIEWPORT;
}

extern "win64" fn scissors(this: This, n: u32, rect_ptr: *const [i32; 4]) {
    if rect_ptr.is_null() {
        return;
    }
    let l = staging(this);
    let n = (n as usize).min(16);
    let slice = unsafe { std::slice::from_raw_parts(rect_ptr, n) };
    let mut next = [VkRect2D::default(); 16];
    for (k, r) in slice.iter().enumerate() {
        let x0 = r[0].max(0);
        let y0 = r[1].max(0);
        next[k] = VkRect2D {
            offset: VkOffset2D { x: x0, y: y0 },
            extent: VkExtent2D {
                width: (r[2] - x0).max(0) as u32,
                height: (r[3] - y0).max(0) as u32,
            },
        };
    }
    if rects_eq(&l.scissors[..l.scissor_count], &next[..n]) {
        return;
    }
    l.flush_mesh_rows();
    l.scissors[..n].copy_from_slice(&next[..n]);
    l.scissor_count = n;
    l.dynamic_dirty |= DYN_SCISSOR;
}

extern "win64" fn blend_factor(this: This, factor: *const [f32; 4]) {
    let l = staging(this);
    let next = unsafe { factor.as_ref() }.copied().unwrap_or([1.0; 4]);
    if l.blend_constants.map(f32::to_bits) == next.map(f32::to_bits) {
        return;
    }
    l.flush_mesh_rows();
    l.blend_constants = next;
    l.dynamic_dirty |= DYN_BLEND;
}

extern "win64" fn stencil_ref(this: This, reference: u32) {
    stencil_refs(this, reference, reference);
}

extern "win64" fn stencil_refs(this: This, front: u32, back: u32) {
    let l = staging(this);
    if l.stencil_ref_front != front || l.stencil_ref_back != back {
        l.stencil_ref_front = front;
        l.stencil_ref_back = back;
        l.dynamic_dirty |= DYN_STENCIL;
    }
}

extern "win64" fn depth_bounds(this: This, min: f32, max: f32) {
    let l = staging(this);
    if l.depth_bounds_min.to_bits() != min.to_bits() || l.depth_bounds_max.to_bits() != max.to_bits() {
        l.flush_mesh_rows();
        l.depth_bounds_min = min;
        l.depth_bounds_max = max;
        l.dynamic_dirty |= DYN_DEPTH_BOUNDS;
    }
}

extern "win64" fn depth_bias_x(this: This, bias: i32, clamp: f32, slope: f32, _clip: u32) {
    let l = list(this);
    l.depth_bias = Some((bias as f32, clamp, slope));
    l.dynamic_dirty |= DYN_DEPTH_BIAS;
}

#[repr(C)]
struct IndexView {
    va: u64,
    size: u32,
    format: u32,
}

#[repr(C)]
struct VertexView {
    va: u64,
    size: u32,
    stride: u32,
}

extern "win64" fn index_buffer(this: This, view: *const IndexView) {
    let l = boxes::held(this);
    match unsafe { view.as_ref() } {
        Some(v) => l.set_index_buffer_raw(v.va, v.size, v.format),
        None => l.set_index_buffer_raw(0, 0, 0),
    }
}

extern "win64" fn vertex_buffers(this: This, start: u32, n: u32, views_ptr: *const VertexView) {
    let l = boxes::held(this);
    if views_ptr.is_null() {
        for k in 0..n {
            l.set_vertex_buffer_single(start + k, 0, 0, 0);
        }
        return;
    }
    let slice = unsafe { std::slice::from_raw_parts(views_ptr, n as usize) };
    for (k, v) in slice.iter().enumerate() {
        l.set_vertex_buffer_single(start + k as u32, v.va, v.size, v.stride);
    }
}

fn bound_attachment(handle: u64, depth: bool) -> Option<BoundAttachment> {
    let (va, resolved, width, height, dxgi_format, mip, first_layer, layer_count, packed4) =
        views::resolve_rtv_dsv(handle)?;
    let (native, view, format) = match (resolved, packed4) {
        (Some((img, _, _)), Some(p)) => (Some(img), p.view, p.format),
        (Some((img, v, f)), None) => (Some(img), v, f),
        (None, _) => (None, VK_NULL_HANDLE, 0),
    };
    let twins = native.filter(|_| depth).map_or_else(textures::Twins::default, |n| textures::twins(va, n.image));
    Some(BoundAttachment {
        va,
        native,
        view,
        width,
        height,
        dxgi_format,
        format,
        mip,
        first_layer,
        layer_count,
        twin: twins.depth,
        stencil_twin: twins.stencil,
        shared_shadow: twins.shared,
        tested_in_twin: twins.tested,
        packed4,
    })
}

/// The title stops drawing into its targets: if that is a lone 8-bit RGBA colour target a mod watches (a screen,
/// `crate::screens`), its reads and paints are recorded now, over what the title drew. Only a single-sampled
/// target of one layer is a screen: the copies take one layer of one sample.
fn screen_finished(l: &mut CommandList) {
    if !crate::screens::any() || l.cmd == 0 || l.rtv_count != 1 || l.dsv.is_some() {
        return;
    }
    let Some(att) = l.rtvs[0] else { return };
    let (Some(native), true) = (att.native, matches!(att.dxgi_format, 27..=29)) else { return };
    if att.view == VK_NULL_HANDLE || native.samples != 1 || att.layer_count != 1 {
        return;
    }
    if !crate::screens::watched(att.width, att.height) {
        return;
    }
    let id = screen_id(att.va, att.mip, att.first_layer);
    let work = crate::screens::finished(att.width, att.height, id, std::time::Instant::now());
    if work.is_empty() {
        return;
    }
    let Some(vk) = backend::get() else { return };
    l.run_batch();
    l.pause_rendering();
    l.stray();
    l.note_readback_image(native.image);
    let screen = super::screens::Screen { image: native.image, mip: att.mip, layer: att.first_layer };
    let cmd = l.cmd;
    if super::screens::record(vk.ctx, cmd, screen, id, &work, |thing| crate::d3d12x::sync::hold(cmd, thing)) {
        l.compute_clobbered();
    }
    l.stray();
}

/// A screen's id: the title's address of the resource and the subresource drawn, mixed (SplitMix64's finalizer) into
/// a nonzero word. The address stays the same while the title keeps the picture, where the card's handle for it may
/// be reused for another.
fn screen_id(va: u64, mip: u32, layer: u32) -> u64 {
    let mut z = va ^ (u64::from(mip) << 32 | u64::from(layer)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (z ^ (z >> 31)).max(1)
}

extern "win64" fn targets(this: This, count: u32, rtv_handles: *const u64, single_range: u32, dsv_handle: *const u64) {
    let l = list(this);
    screen_finished(l);
    l.pause_rendering_keep_clears();
    l.rtvs = [None; 8];
    let n = (count as usize).min(8);
    l.rtv_count = n;
    let mut has_rtv = false;
    if !rtv_handles.is_null() && n > 0 {
        let base = unsafe { *rtv_handles };
        for (k, rtv) in l.rtvs[..n].iter_mut().enumerate() {
            let handle = if single_range != 0 {
                base.wrapping_add((k as u64) * u64::from(heap::RTV_INCREMENT))
            } else {
                unsafe { *rtv_handles.add(k) }
            };
            let att = bound_attachment(handle, false);
            has_rtv |= att.is_some();
            *rtv = att;
        }
    }
    l.has_rtv = has_rtv;
    l.dsv = if dsv_handle.is_null() {
        None
    } else {
        bound_attachment(unsafe { *dsv_handle }, true)
    };
    let next_targets = rendering_targets(&l.rtvs[..l.rtv_count], l.dsv);
    #[cfg(feature = "frame-work")]
    l.work(|| Input::Targets(next_targets));
    #[cfg(feature = "frame-work")]
    l.witness_targets();
    if l.targets != next_targets {
        l.targets = next_targets;
        l.graphics.resolved = UNRESOLVED;
        if l.vrs_active {
            l.dynamic_dirty |= DYN_VRS;
        }
    }
    l.targets_dirty_cleared = false;
}

extern "win64" fn barrier(this: This, n: u32, ptr: *const D3d12ResourceBarrier) -> u32 {
    if n == 0 || ptr.is_null() {
        return 0;
    }
    let l = compute_state(this);
    let slice = unsafe { std::slice::from_raw_parts(ptr, n as usize) };
    let queue = l.barrier_queue();
    let measured = l.measured;
    let mut asks = barriers::Asks::new();
    if l.planned() {
        barriers::asks_of_resources(slice, &mut asks);
        l.before_asks();
    } else {
        l.barrier_point();
        l.measured = measured;
    }
    #[cfg(feature = "frame-work")]
    l.witness_states(slice);
    #[cfg(feature = "frame-work")]
    if let Some(log) = &mut l.work {
        log.queue = queue;
        for b in slice {
            let (before, after, subresource) = if b.ty == 0 {
                (b.transition.state_before, b.transition.state_after, b.transition.subresource)
            } else {
                (0, 0, 0)
            };
            let expected = (b.flags != 1).then(|| barriers::resource_scope(queue, log.rt, b.ty, before, after));
            log.add(l.cmd, Input::ResourceBarrier { kind: b.ty, before, after, subresource, flags: b.flags, expected });
        }
    }
    if super::readback::has_targets() {
        const WRITE_STATES: u32 = barriers::STATE_RENDER_TARGET
            | barriers::STATE_UNORDERED_ACCESS
            | barriers::STATE_COPY_DEST
            | barriers::STATE_RESOLVE_DEST;
        for b in slice {
            match b.ty {
                0 if (b.transition.state_before & WRITE_STATES) != 0 => {
                    if let Some(made) = resource::made(b.transition.resource)
                        && let Some(img) = super::readback::image_at_va(made.address)
                    {
                        l.note_readback_image(img);
                    }
                }
                2 => {
                    if b.transition.resource.is_null() {
                        l.readback.null_barrier();
                    } else if let Some(made) = resource::made(b.transition.resource)
                        && let Some(img) = super::readback::image_at_va(made.address)
                    {
                        l.note_readback_image(img);
                    }
                }
                _ => {}
            }
        }
    }
    if super::texture_layers::any() {
        barriers::left_by_states(slice, |res| l.lay_over(res));
    }
    if l.planned() {
        l.plan_barrier(asks);
    } else {
        barriers::record_resource_barriers(
            l.cmd, queue, slice, &mut l.dirty_stages,
            #[cfg(feature = "frame-work")]
            l.work.as_deref_mut(),
        );
    }
    l.cross_states(slice);
    0
}

extern "win64" fn barrier_groups(this: This, n: u32, groups: *const D3d12BarrierGroup) {
    if n == 0 || groups.is_null() || aside::barriers(this, n, groups) {
        return;
    }
    barriers_now(this, n, groups);
}

fn barriers_now(this: This, n: u32, groups: *const D3d12BarrierGroup) {
    let l = compute_state(this);
    let slice = unsafe { std::slice::from_raw_parts(groups, n as usize) };
    let native = l.barrier_queue();
    let queue = if l.kind == 2 { QueueKind::Compute } else { native };
    if l.planned() {
        return l.plan_groups(slice, queue);
    }
    let measured = l.measured;
    l.run_batch();
    let paused_pass = l.rendering;
    let empty_range = VkImageSubresourceRange::whole(0, 1, 1);
    let mut paused_imgs = [(0u64, empty_range, false); 9];
    let mut paused_len = 0usize;
    let mut color_fallback = false;
    let mut depth_fallback = false;
    if paused_pass {
        let targets = l.rtvs[..l.rtv_count].iter().flatten().map(|att| (att, false));
        for (att, depth) in targets.chain(l.dsv.iter().map(|att| (att, true))) {
            match att.native.filter(|n| n.image != 0) {
                Some(n) => {
                    let aspect = if depth { backend::vk_format_aspect(n.format) } else { VK_IMAGE_ASPECT_COLOR_BIT };
                    paused_imgs[paused_len] = (n.image, att.range(aspect), depth);
                    paused_len += 1;
                }
                None if depth => depth_fallback = true,
                None => color_fallback = true,
            }
        }
    }
    let paused = barriers::PausedPass {
        color_fallback,
        depth_fallback,
        images: &paused_imgs[..paused_len],
    };
    l.barrier_point();
    l.measured = measured;
    #[cfg(feature = "frame-work")]
    l.witness_groups(slice);
    #[cfg(feature = "frame-work")]
    if let Some(log) = &mut l.work {
        log.queue = native;
        for g in slice {
            let stride = match g.ty {
                0 => barriers::GLOBAL_BARRIER_BYTES,
                1 => barriers::TEXTURE_BARRIER_BYTES,
                2 => barriers::BUFFER_BARRIER_BYTES,
                _ => 0,
            };
            if stride == 0 || g.ptr.is_null() || g.count > barriers::MOST_READ {
                log.add(l.cmd, Input::Barrier { kind: g.ty, count: g.count });
                continue;
            }
            for i in 0..g.count as usize {
                let masks = unsafe { g.ptr.add(i * stride).cast::<[u32; 4]>().read_unaligned() };
                let expected = barriers::enhanced_scope(queue, log.rt, masks);
                log.add(l.cmd, Input::Enhanced { kind: g.ty, masks, expected });
            }
        }
    }
    if super::texture_layers::any() {
        barriers::left_by_groups(slice, |res| l.lay_over(res));
    }
    let mut cleared = Vec::new();
    barriers::record_barrier_groups(
        l.cmd, slice, queue, paused, &mut l.dirty_stages, &mut cleared,
        #[cfg(feature = "frame-work")]
        l.work.as_deref_mut(),
    );
    l.cross_groups(slice);
    if super::readback::has_targets() {
        for img in cleared {
            l.note_readback_image(img);
        }
    }
}

extern "win64" fn sync_x(this: This, _: u32, _: u32, _: u64, _: u64) {
    list(this).full_barrier();
}

extern "win64" fn flush_pipeline_x(this: This, _: u32, _: u64, _: usize) {
    list(this).full_barrier();
}

fn clear_rects(rect_count: u32, rects: *const [i32; 4], w: u32, h: u32) -> Vec<VkRect2D> {
    if rect_count == 0 || rects.is_null() {
        return vec![whole_rect(w, h)];
    }
    unsafe { std::slice::from_raw_parts(rects, rect_count as usize) }
        .iter()
        .filter_map(|r| {
            let x0 = r[0].max(0);
            let y0 = r[1].max(0);
            let x1 = r[2].min(w as i32);
            let y1 = r[3].min(h as i32);
            (x1 > x0 && y1 > y0).then_some(VkRect2D {
                offset: VkOffset2D { x: x0, y: y0 },
                extent: VkExtent2D {
                    width: (x1 - x0) as u32,
                    height: (y1 - y0) as u32,
                },
            })
        })
        .collect()
}

#[derive(Debug, PartialEq, Eq)]
enum Packed4Clear {
    Native,
    ClearProxy,
    UnpackAndClearProxy,
}

fn packed4_clear(full: bool, predicated: bool, color: [f32; 4]) -> Packed4Clear {
    if !full || predicated {
        Packed4Clear::UnpackAndClearProxy
    } else if color.iter().all(|&c| c == 0.0 || c == 1.0) {
        // Only endpoints are guaranteed to round identically through the RGBA8 proxy.
        Packed4Clear::Native
    } else {
        Packed4Clear::ClearProxy
    }
}

fn clear_attachment(
    l: &mut CommandList,
    att: BoundAttachment,
    depth: bool,
    aspect: u32,
    value: VkClearValue,
    rects: &[VkRect2D],
) -> bool {
    if rects.is_empty() {
        return false;
    }
    if !l.planned() || att.packed4.is_some() || l.has_predicate() {
        l.run_batch();
    }
    let full = matches!(rects, [r] if r.offset.x == 0 && r.offset.y == 0 && r.extent.width == att.width && r.extent.height == att.height);
    if !depth && let Some(n) = att.native {
        l.hud.other_write(n.image, att.dxgi_format);
    }
    let layers = att.layer_count.max(1);
    let packed4 = att.packed4.is_some();
    let predicated = l.has_predicate();
    if depth && full && !predicated && att.tested_in_twin && l.clear_in_twin(&att, aspect, value, rects) {
        return true;
    }
    let has_twin = att.shared_shadow || att.twin.is_some() || att.stencil_twin.is_some();
    let drawn = if depth { barriers::DirtyStages::DEPTH_ATT } else { barriers::DirtyStages::COLOR_ATT };
    if full && !packed4 && !predicated && att.native.is_some() && (!depth || !has_twin) {
        let was_rendering = l.rendering;
        l.pause_rendering_keep_clears();
        if was_rendering {
            l.order_attachments();
        }
        let img = att.native.map_or(0, |n| n.image);
        if let Some(existing) = l
            .pending_clears
            .iter_mut()
            .find(|pc| pc.att.view == att.view && pc.depth == depth)
        {
            if depth {
                if aspect & VK_IMAGE_ASPECT_DEPTH_BIT != 0 {
                    existing.value.depthStencil.depth = unsafe { value.depthStencil.depth };
                    existing.aspect |= VK_IMAGE_ASPECT_DEPTH_BIT;
                }
                if aspect & VK_IMAGE_ASPECT_STENCIL_BIT != 0 {
                    existing.value.depthStencil.stencil = unsafe { value.depthStencil.stencil };
                    existing.aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
                }
            } else {
                existing.value = value;
            }
        } else {
            if img != 0 && l.pending_clears.iter().any(|pc| pc.image() == img) {
                l.flush_pending_clears();
                l.order_attachments();
            }
            l.pending_clears.push(PendingClear { att, depth, aspect, value });
        }
        l.dirty_stages.mark(drawn);
        return true;
    }
    if l.cmd == 0 {
        return false;
    }
    let Ok(ctx) = VkContext::global() else {
        return false;
    };
    let had_pass = l.rendering || !l.pending_clears.is_empty();
    l.pause_rendering();
    if had_pass {
        l.order_attachments();
    }
    let need_twin_in = att.shared_shadow
        || !full
        || predicated
        || (att.twin.is_some() && aspect & VK_IMAGE_ASPECT_DEPTH_BIT == 0)
        || (att.stencil_twin.is_some() && aspect & VK_IMAGE_ASPECT_STENCIL_BIT == 0);
    if depth && need_twin_in {
        l.twin_to(&att, TwinCopy::ToDepth);
    }
    l.twin_same = None;
    let mut packed4_bound = false;
    if packed4 {
        l.quiesce();
        let color = unsafe { value.color };
        match packed4_clear(full, predicated, unsafe { color.float32 }) {
            Packed4Clear::Native => 'native: {
                let Some(native) = att.native else { break 'native };
                let range = att.range(VK_IMAGE_ASPECT_COLOR_BIT);
                ctx.memory_barrier(l.cmd);
                l.own_site(InternalSite::ClearColorImage);
                marked(l.cmd, InternalSite::ClearColorImage, || unsafe {
                    (ctx.dev.cmd_clear_color_image)(l.cmd, native.image, VK_IMAGE_LAYOUT_GENERAL, &color, 1, &range);
                });
                ctx.memory_barrier(l.cmd);
                l.dirty_stages.mark(barriers::DirtyStages::TRANSFER);
                l.stray();
                // Endpoint colours survive the round trip, so LOAD_OP_CLEAR can initialise the proxy.
                l.pending_clears.push(PendingClear { att, depth, aspect, value });
                return true;
            }
            Packed4Clear::ClearProxy => {}
            Packed4Clear::UnpackAndClearProxy => {
                l.own_site(InternalSite::SyncPacked4);
                packed4_bound = commands::sync_packed4(l.cmd, &att, true);
            }
        }
    }
    if predicated {
        l.title_work_outside();
    }
    let clear = (full && !predicated).then_some((aspect, value));
    let area = (att.width, att.height, layers);
    let (target, stencil) = if depth {
        depth_stencil(att.view, att.format, clear)
    } else {
        (attachment(att.view, clear.map(|(_, value)| value)), None)
    };
    let info = if depth {
        rendering_info(area, &[], Some(&target), stencil.as_ref())
    } else {
        rendering_info(area, std::slice::from_ref(&target), None, None)
    };
    let cmd = l.cmd;
    l.own_site(InternalSite::ClearAttachments);
    if clear.is_some() {
        clear_pass(ctx, cmd, &info, || {});
    } else {
        let cleared = VkClearAttachment {
            aspectMask: aspect,
            colorAttachment: 0,
            clearValue: value,
        };
        let clear_rects: Vec<VkClearRect> = rects
            .iter()
            .map(|&rect| VkClearRect {
                rect,
                baseArrayLayer: 0,
                layerCount: layers,
            })
            .collect();
        clear_pass(ctx, cmd, &info, || {
            marked(cmd, InternalSite::ClearAttachments, || unsafe {
                (ctx.dev.cmd_clear_attachments)(cmd, 1, &cleared, clear_rects.len() as u32, clear_rects.as_ptr());
            });
        });
    }
    l.dirty_stages.mark(drawn);
    if depth && (att.twin.is_some() || att.stencil_twin.is_some()) {
        l.own_site(InternalSite::SyncTwin);
    }
    if !packed4 {
        l.seal_clears([(att, depth, clear.is_some() && (!depth || aspect == backend::vk_format_aspect(att.format)))]);
    }
    if depth && l.twin_synced(&att, TwinCopy::FromDepth) {
        l.twin_same = TwinSame::of(l.cmd, &att);
    }
    if packed4 {
        l.quiesce();
        l.own_site(InternalSite::SyncPacked4);
        packed4_bound |= commands::sync_packed4(l.cmd, &att, false);
        l.stray();
    }
    if packed4_bound {
        l.compute_clobbered();
        l.dirty_stages.mark(barriers::DirtyStages::TRANSFER);
    }
    true
}

fn clear_view(
    this: This,
    handle: u64,
    depth: bool,
    (rect_count, rects): (u32, *const [i32; 4]),
    clear: impl FnOnce(&BoundAttachment) -> Option<(u32, VkClearValue)>,
) {
    let l = list(this);
    let Some(att) = bound_attachment(handle, depth) else {
        return;
    };
    if !att.drawn() || l.cmd == 0 {
        return;
    }
    let Some((aspect, value)) = clear(&att) else {
        return;
    };
    #[cfg(feature = "frame-work")]
    l.witness_clear(&att, depth, aspect, value, (rect_count, rects));
    if let Some(n) = att.native {
        l.overwritten(att.va, n.image);
    }
    let mut apply = |rects: &[VkRect2D]| {
        if clear_attachment(l, att, depth, aspect, value, rects)
            && depth && aspect == VK_IMAGE_ASPECT_DEPTH_BIT && att.width == C2_TILE
        {
            l.c2_clear(att, value, rects);
        }
    };
    if rect_count == 0 || rects.is_null() {
        apply(&[whole_rect(att.width, att.height)]);
    } else {
        apply(&clear_rects(rect_count, rects, att.width, att.height));
    }
}

extern "win64" fn clear_rtv(this: This, rtv: u64, color_ptr: *const [f32; 4], rect_count: u32, rects: *const [i32; 4]) {
    let color = unsafe { color_ptr.as_ref() }.copied().unwrap_or([0.0; 4]);
    clear_view(this, rtv, false, (rect_count, rects), |att| {
        let value = match backend::vk_format_class(att.format) {
            1 => VkClearValue { color: VkClearColorValue { uint32: color.map(|c| c as u32) } },
            2 => VkClearValue { color: VkClearColorValue { int32: color.map(|c| c as i32) } },
            _ => VkClearValue { color: VkClearColorValue { float32: color } },
        };
        Some((VK_IMAGE_ASPECT_COLOR_BIT, value))
    });
}

extern "win64" fn clear_dsv(
    this: This,
    dsv: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    rect_count: u32,
    rects: *const [i32; 4],
) {
    clear_view(this, dsv, true, (rect_count, rects), |att| {
        let mut aspect = 0u32;
        if flags & 1 != 0 {
            aspect |= VK_IMAGE_ASPECT_DEPTH_BIT;
        }
        if flags & 2 != 0 && backend::vk_format_aspect(att.format) & VK_IMAGE_ASPECT_STENCIL_BIT != 0 {
            aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
        }
        let value = VkClearValue {
            depthStencil: VkClearDepthStencilValue { depth, stencil: u32::from(stencil) },
        };
        (aspect != 0).then_some((aspect, value))
    });
}

fn clear_uav(l: &mut CommandList, cpu: u64, res: This, value: VkClearColorValue, raw: [u32; 4]) {
    let vk = l.outside_pass();
    let Some(made) = resource::made(res) else {
        return;
    };
    #[cfg(feature = "frame-work")]
    {
        let buffer = if made.desc.dimension < 2 { super::descriptors::read_uav_buffer_range(cpu) } else { None };
        let (at, bytes) = buffer.map_or((made.address, 0), |(va, bytes, _)| (va, bytes));
        l.witnessed("clear view", &raw.map(u64::from), &[(witness::Usage::Clear, at, bytes, 0)]);
    }
    if made.desc.dimension < 2 {
        if let Some((va, bytes, stride)) = super::descriptors::read_uav_buffer_range(cpu) {
            let words = (stride / 4).clamp(1, 4) as usize;
            if bytes >= 4 * words as u64 && l.cmd != 0 {
                let memory = Memory::Whole(va, va + bytes);
                l.before_wipe(memory);
                l.fill_memory(va, bytes, &raw[..words]);
                l.after_wipe(memory, None);
            }
        }
        return;
    }
    let Some((native, _, shared_shadow)) = textures::lookup_with_shadow_gen(&made).0 else {
        return;
    };
    let (Some(vk), true) = (vk, l.cmd != 0) else {
        return;
    };
    let native = vk.descriptors.resolve_uav_clear_image(made.address, native, cpu);
    l.hud.other_write(native.image, made.desc.format);
    l.overwritten(made.address, native.image);
    let memory = match textures::memory_of_resource(&made) {
        Some((start, end)) if !shared_shadow => Memory::Whole(start, end),
        memory => Memory::from(memory),
    };
    l.stray();
    l.before_wipe(memory);
    let range = VkImageSubresourceRange::whole(VK_IMAGE_ASPECT_COLOR_BIT, native.mip_levels, native.array_layers);
    let cmd = l.cmd;
    l.own_site(InternalSite::ClearColorImage);
    super::pass_time::about(|| format!("format {} {}x{}", native.format, native.width, native.height));
    marked(cmd, InternalSite::ClearColorImage, || unsafe {
        (vk.ctx.dev.cmd_clear_color_image)(cmd, native.image, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
    });
    l.dirty_stages.mark(barriers::DirtyStages::TRANSFER);
    l.plan_copy(Kind::Clear, plan::WIPES, Memory::Nowhere, memory, 0);
    l.after_wipe(memory, (!shared_shadow).then_some((native.image, range)));
}

extern "win64" fn clear_uav_uint(this: This, _gpu: u64, cpu: u64, res: This, v: *const [u32; 4], _n: u32, _r: *const [i32; 4]) {
    let vals = unsafe { v.as_ref() }.copied().unwrap_or([0; 4]);
    clear_uav(list(this), cpu, res, VkClearColorValue { uint32: vals }, vals);
}

extern "win64" fn clear_uav_float(this: This, _gpu: u64, cpu: u64, res: This, v: *const [f32; 4], _n: u32, _r: *const [i32; 4]) {
    let vals = unsafe { v.as_ref() }.copied().unwrap_or([0.0; 4]);
    clear_uav(list(this), cpu, res, VkClearColorValue { float32: vals }, vals.map(f32::to_bits));
}

extern "win64" fn copy_buffer_region(this: This, dst: This, dst_off: u64, src: This, src_off: u64, bytes: u64) {
    let (Some(d), Some(s)) = (resource::made(dst), resource::made(src)) else {
        return;
    };
    list(this).copy_memory(d.address.wrapping_add(dst_off), s.address.wrapping_add(src_off), bytes);
}

extern "win64" fn copy_memory_x(this: This, dst: u64, src: u64, bytes: u64, _flags: u32) {
    list(this).copy_memory(dst, src, bytes);
}

extern "win64" fn fill32_x(this: This, dst: u64, bytes: u64, value: u32, _flags: u32) {
    list(this).fill_memory(dst, bytes, &[value]);
}

extern "win64" fn fill64_x(this: This, dst: u64, bytes: u64, value: u64, _flags: u32) {
    list(this).fill_memory(dst, bytes, &halves(value));
}

extern "win64" fn fill128_x(this: This, dst: u64, bytes: u64, value: *const [u32; 4], _flags: u32) {
    let v = unsafe { value.as_ref() }.copied().unwrap_or([0; 4]);
    list(this).fill_memory(dst, bytes, &v);
}

fn full_copy_regions(src: &NativeImageHandle, dst: &NativeImageHandle, aspect: u32) -> Vec<VkImageCopy2> {
    let mips = dst.mip_levels.min(src.mip_levels);
    let layers = dst.array_layers.min(src.array_layers);
    (0..mips)
        .map(|mip| {
            let level = image_layers(aspect, mip, 0, layers);
            let VkExtent3D { width, height, depth } = mip_extent(dst, mip);
            VkImageCopy2::whole(level, level, [width, height, depth])
        })
        .collect()
}

extern "win64" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    let l = list(this);
    let (Some(d), Some(s)) = (resource::made(dst), resource::made(src)) else {
        return;
    };
    #[cfg(feature = "frame-work")]
    if d.desc.dimension != 1 {
        l.witness_resources("copy resource", &[], &[(witness::Usage::CopySource, src, 0, 0), (witness::Usage::CopyTarget, dst, 0, 0)]);
    }
    if d.desc.dimension == 1 {
        l.copy_memory(d.address, s.address, d.desc.width.min(s.desc.width));
        return;
    }
    let (Some((d_img, d_kept)), Some((s_img, s_kept))) = (
        textures::acquire(&d, textures::Claim { call: "a copy of a whole resource into it", mip: 0 }),
        textures::acquire(&s, textures::Claim { call: "a copy of it whole into a resource", mip: 0 }),
    ) else {
        return;
    };
    if !textures::whole(&d) {
        return;
    }
    let regions = full_copy_regions(&s_img, &d_img, backend::vk_format_aspect(d_img.format));
    let writes = Memory::from(textures::memory_of_resource(&d)).whole();
    let memory = [Memory::from(textures::memory_of_resource(&s)), writes];
    l.before_copying(&s);
    l.copy_images((s.desc.format, (s_img, s_kept)), (d.address, d.desc.format, (d_img, d_kept)), memory, &regions);
    l.after_copying(&d);
}

extern "win64" fn copy_resource(this: This, dst: This, src: This) {
    copy_resource_x(this, dst, src, 0);
}

fn first_refusal(check: &'static str) -> bool {
    static SAID: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.contains(&check) {
        return false;
    }
    said.push(check);
    true
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Footprint {
    offset: u64,
    format: u32,
    width: u32,
    height: u32,
    depth: u32,
    row_pitch: u32,
}

impl Footprint {
    // The D16S8 fallback has no conversion for 16-bit or packed title rows.
    fn widened_depth_offset(
        self, [x, y, z]: [u32; 3], extent: VkExtent3D, size: u64, dimension: u32, buffer_bytes: u64,
    ) -> Option<u64> {
        if dimension != 1 || resource::element(self.format) != Some((4, 1))
            || !self.row_pitch.is_multiple_of(4)
            || extent.width > self.width.min(self.row_pitch / 4).saturating_sub(x)
            || extent.height > self.height.saturating_sub(y)
            || extent.depth > self.depth.max(1).saturating_sub(z)
        {
            return None;
        }
        let offset = self.copy_offset([x, y, z], 4, 1)?;
        (offset.is_multiple_of(4) && offset.checked_add(size)? <= buffer_bytes).then_some(offset)
    }

    fn copy_offset(self, [x, y, z]: [u32; 3], elem: u64, block: u32) -> Option<u64> {
        let row = u64::from(z) * u64::from(self.height.div_ceil(block)) + u64::from(y / block);
        let col = u64::from(x / block) * elem;
        self.offset.checked_add(row.checked_mul(u64::from(self.row_pitch))?)?.checked_add(col)
    }
}

#[derive(Clone, Copy)]
struct PlacedCopy {
    row_pitch: u64,
    row_bytes: u64,
    rows: u64,
    slice_pitch: u64,
    slices: u64,
    size: u64,
}

impl PlacedCopy {
    fn element_bytes(format: backend::VkFormat, aspect: u32, logical_bytes: u32) -> u64 {
        match (format, aspect) {
            (_, VK_IMAGE_ASPECT_STENCIL_BIT) => 1,
            (crate::vk::ffi::VK_FORMAT_D32_SFLOAT_S8_UINT, VK_IMAGE_ASPECT_DEPTH_BIT) => 4,
            _ => u64::from(logical_bytes),
        }
    }

    fn new(row_length: u32, image_height: u32, extent: VkExtent3D, elem: u64, block: u32) -> Option<Self> {
        let row_pitch = u64::from(row_length.div_ceil(block)) * elem;
        let row_bytes = u64::from(extent.width.div_ceil(block)) * elem;
        let rows = u64::from(extent.height.div_ceil(block));
        let footprint_rows = u64::from(image_height.div_ceil(block));
        let slices = u64::from(extent.depth);
        if row_bytes == 0 || rows == 0 || slices == 0 || row_bytes > row_pitch || rows > footprint_rows {
            return None;
        }
        let slice_pitch = row_pitch.checked_mul(footprint_rows)?;
        let size = slice_pitch.checked_mul(slices - 1)?
            .checked_add(row_pitch * (rows - 1))?
            .checked_add(row_bytes)?;
        Some(Self { row_pitch, row_bytes, rows, slice_pitch, slices, size })
    }

    fn spans(self, base: u64) -> impl Iterator<Item = (u64, u64)> {
        let (rows, bytes) = if self.row_bytes == self.row_pitch {
            (1, self.row_bytes * self.rows)
        } else {
            (self.rows, self.row_bytes)
        };
        let (slices, bytes) = if bytes == self.slice_pitch { (1, self.size) } else { (self.slices, bytes) };
        (0..slices).flat_map(move |slice| {
            let start = base + slice * self.slice_pitch;
            (0..rows).map(move |row| (start + row * self.row_pitch, bytes))
        })
    }
}

#[repr(C)]
struct TextureCopyLocation {
    resource: This,
    ty: u32,
    footprint: Footprint,
}

fn subresource(native: &NativeImageHandle, index: u32) -> (u32, u32, u32) {
    let mips = native.mip_levels.max(1);
    let per_plane = mips * if native.dimension == 4 { 1 } else { native.array_layers.max(1) };
    let all = backend::vk_format_aspect(native.format);
    let (aspect, index) = if all == VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT {
        if index / per_plane == 0 { (VK_IMAGE_ASPECT_DEPTH_BIT, index) } else { (VK_IMAGE_ASPECT_STENCIL_BIT, index % per_plane) }
    } else {
        (all, index % per_plane)
    };
    (index % mips, index / mips, aspect)
}

#[allow(clippy::too_many_arguments)]
extern "win64" fn copy_texture_region(
    this: This,
    dst: *const TextureCopyLocation,
    dst_x: u32,
    dst_y: u32,
    dst_z: u32,
    src: *const TextureCopyLocation,
    src_box: *const [u32; 6],
) {
    let l = list(this);
    let (Some(dst), Some(src)) = (unsafe { (dst.as_ref(), src.as_ref()) }) else {
        return;
    };
    let (Some(d), Some(s)) = (resource::made(dst.resource), resource::made(src.resource)) else {
        return;
    };
    let bx = unsafe { src_box.as_ref() }.copied();
    #[cfg(feature = "frame-work")]
    {
        let part = |at: &TextureCopyLocation| if at.ty == 0 { (0, at.footprint.offset as u32) } else { (at.footprint.offset, u32::MAX) };
        let ((from, a), (to, b)) = (part(src), part(dst));
        let whole = bx.unwrap_or([0; 6]).map(u64::from);
        let detail = [&[dst_x, dst_y, dst_z].map(u64::from)[..], &whole[..]].concat();
        l.witness_resources("copy texture", &detail, &[(witness::Usage::CopySource, src.resource, from, a), (witness::Usage::CopyTarget, dst.resource, to, b)]);
    }
    match (dst.ty, src.ty) {
        (0, 0) => {
            let (Some((d_img, d_kept)), Some((s_img, s_kept))) = (
                textures::acquire(
                    &d,
                    textures::Claim { call: "a copy into it from a texture", mip: textures::mip_of(&d.desc, dst.footprint.offset as u32) },
                ),
                textures::acquire(
                    &s,
                    textures::Claim { call: "a copy from it into a texture", mip: textures::mip_of(&s.desc, src.footprint.offset as u32) },
                ),
            ) else {
                return;
            };
            let (s_mip, s_layer, _) = subresource(&s_img, src.footprint.offset as u32);
            let (d_mip, d_layer, aspect) = subresource(&d_img, dst.footprint.offset as u32);
            let (src_offset, extent) = bx.map_or_else(|| (VkOffset3D::default(), mip_extent(&s_img, s_mip)), boxed);
            // D3D12 copies nothing for an empty box.
            if extent.width == 0 || extent.height == 0 || extent.depth == 0 {
                return;
            }
            if !textures::whole(&d) {
                return;
            }
            let region = VkImageCopy2::region(
                (image_layers(aspect, s_mip, s_layer, 1), src_offset),
                (image_layers(aspect, d_mip, d_layer, 1), offset3([dst_x, dst_y, dst_z])),
                extent,
            );
            let memory = [&s, &d].map(|made| Memory::from(textures::memory_of_resource(made)));
            l.before_copying(&s);
            l.before_copying(&d);
            l.copy_images((s.desc.format, (s_img, s_kept)), (d.address, d.desc.format, (d_img, d_kept)), memory, &[region]);
            l.after_copying(&d);
        }
        (0, 1) | (1, 0) => {
            let to_image = dst.ty == 0;
            let (tex, tex_loc, buf, buf_loc) = if to_image { (d, dst, s, src) } else { (s, src, d, dst) };
            let call = if to_image { "a copy into it from a buffer" } else { "a copy from it into a buffer" };
            let claim = textures::Claim { call, mip: textures::mip_of(&tex.desc, tex_loc.footprint.offset as u32) };
            if textures::ensure_registered(&tex, claim).is_none() {
                return;
            }
            let Some((img, desc)) = textures::lookup(&tex) else {
                return;
            };
            if to_image && !textures::whole(&tex) {
                return;
            }
            let fp = buf_loc.footprint;
            let (mip, layer, aspect) = subresource(&img, tex_loc.footprint.offset as u32);
            let (elem, block) = resource::element(fp.format).or_else(|| resource::element(desc.format)).unwrap_or((4, 1));
            let block = block as u32;
            let at = [dst_x, dst_y, dst_z];
            let (buf_origin, img_offset, extent) = match (to_image, bx) {
                (true, Some(b)) => ([b[0], b[1], b[2]], offset3(at), boxed(b).1),
                (true, None) => ([0; 3], offset3(at), VkExtent3D { width: fp.width, height: fp.height, depth: fp.depth.max(1) }),
                (false, Some(b)) => {
                    let (offset, extent) = boxed(b);
                    (at, offset, extent)
                }
                (false, None) => (at, VkOffset3D::default(), mip_extent(&img, mip)),
            };
            let refuse = |check: &'static str, native: Option<(u64, u32)>| {
                if first_refusal(check) {
                    tracing::error!(
                        check,
                        to_image,
                        address = format_args!("{:#x}", buf.address),
                        offset = format_args!("{:#x}", fp.offset),
                        footprint_format = fp.format,
                        row_pitch = fp.row_pitch,
                        height = fp.height,
                        src_box = ?bx,
                        extent = ?(extent.width, extent.height, extent.depth),
                        elem,
                        block,
                        native_elem = ?native.map(|n| n.0),
                        native_block = ?native.map(|n| n.1),
                        frame = crate::frame::current(),
                        "a copy between a placed footprint and a texture is not recorded: a check refused its numbers"
                    );
                }
            };
            let Some(row_length) = (fp.row_pitch / elem as u32).checked_mul(block) else {
                refuse("the row length in texels overflows", None);
                return;
            };
            // The placed format gives the row length in texels. Vulkan uses its own image
            // aspect's element size to stride that row (in particular for stencil).
            let native_format = crate::vk::image::resource_format(desc.format, desc.flags);
            let Some(info) = crate::vk::image::dxgi_format_info(native_format) else {
                refuse("the texture's native format has no element size", None);
                return;
            };
            let native_elem = PlacedCopy::element_bytes(img.format, aspect, info.element_bytes);
            let native = Some((native_elem, info.block_dim));
            if desc.format == textures::PACKED4_DXGI && native_elem != elem {
                refuse("a 4-bit target is an 8-bit image here (dev.gpu.wide_4bit_targets=false copies it)", native);
                return;
            }
            let Some(copy) = PlacedCopy::new(row_length, fp.height, extent, native_elem, info.block_dim) else {
                refuse("the extent does not fit the footprint, or its size overflows", native);
                return;
            };
            let offset = if native_elem > u64::from(info.element_bytes) {
                let offset = fp.widened_depth_offset(buf_origin, extent, copy.size, buf.desc.dimension, buf.desc.width);
                if offset.is_none() || !buf.address.is_multiple_of(4) {
                    refuse("the widened depth copy needs a 32-bit plane that fits the buffer", native);
                    return;
                }
                offset
            } else {
                fp.copy_offset(buf_origin, elem, block)
            };
            let Some(va) = offset.and_then(|offset| buf.address.checked_add(offset)) else {
                refuse("the copy's start address overflows", native);
                return;
            };
            if va.checked_add(copy.size).is_none() {
                refuse("the copy's end address overflows", native);
                return;
            }
            crate::um::reach("the memory of a copy between a buffer and a texture", va, copy.size);
            let region = VkDeviceMemoryImageCopy {
                sType: VK_STRUCTURE_TYPE_DEVICE_MEMORY_IMAGE_COPY_KHR,
                pNext: std::ptr::null(),
                range: VkDeviceAddressRange { address: va, size: copy.size },
                flags: backend::TITLE_ADDRESS,
                rowLength: row_length,
                imageHeight: fp.height,
                subresource: image_layers(aspect, mip, layer, 1),
                layout: VK_IMAGE_LAYOUT_GENERAL,
                offset: img_offset,
                extent,
            };
            if to_image {
                l.hud.other_write(img.image, tex.desc.format);
                l.overwritten(tex.address, img.image);
            }
            l.before_copying(&tex);
            l.copy_buffer_texture(to_image, (img, Memory::from(textures::memory_of_resource(&tex))), region, copy);
            if to_image {
                l.after_copying(&tex);
            }
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
extern "win64" fn copy_texture_region_x(
    this: This,
    dst: *const TextureCopyLocation,
    dst_x: u32,
    dst_y: u32,
    dst_z: u32,
    src: *const TextureCopyLocation,
    src_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, dst_x, dst_y, dst_z, src, src_box);
}

extern "win64" fn resolve(this: This, dst: This, dst_sub: u32, src: This, src_sub: u32, _format: u32) {
    let l = list(this);
    #[cfg(feature = "frame-work")]
    l.witness_resources("resolve", &[], &[(witness::Usage::CopySource, src, 0, src_sub), (witness::Usage::CopyTarget, dst, 0, dst_sub)]);
    let vk = l.outside_pass();
    let (Some(d), Some(s)) = (resource::made(dst), resource::made(src)) else {
        return;
    };
    let (Some((d_img, _)), Some((s_img, _))) = (textures::lookup(&d), textures::lookup(&s)) else {
        return;
    };
    if !textures::whole(&d) {
        return;
    }
    let (Some(vk), true) = (vk, l.cmd != 0) else {
        return;
    };
    let (s_mip, s_layer, _) = subresource(&s_img, src_sub);
    let (d_mip, d_layer, aspect) = subresource(&d_img, dst_sub);
    l.hud.other_write(d_img.image, d.desc.format);
    l.overwritten(d.address, d_img.image);
    let region = VkImageResolve {
        srcSubresource: image_layers(aspect, s_mip, s_layer, 1),
        srcOffset: VkOffset3D::default(),
        dstSubresource: image_layers(aspect, d_mip, d_layer, 1),
        dstOffset: VkOffset3D::default(),
        extent: VkExtent3D { depth: 1, ..mip_extent(&d_img, d_mip) },
    };
    l.stray();
    let cmd = l.cmd;
    l.own_site(InternalSite::ResolveImage);
    marked(cmd, InternalSite::ResolveImage, || unsafe {
        (vk.fns.cmd_resolve_image)(cmd, s_img.image, VK_IMAGE_LAYOUT_GENERAL, d_img.image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
    });
    l.dirty_stages.mark(barriers::DirtyStages::TRANSFER);
    let [reads, writes] = [&s, &d].map(|made| Memory::from(textures::memory_of_resource(made)));
    l.plan_copy(Kind::Copy, plan::RESOLVES, reads, writes, reads.bytes());
}

extern "win64" fn execute_indirect_fn(
    this: This,
    signature: This,
    max: u32,
    args: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    indirect::execute_indirect(staging(this), signature, max, args, offset, count, count_offset);
}

pengvin_core::switch!(
    INDIRECT_BARRIERS = "dev.gpu.indirect_barriers", Never, Live,
    "Waits for all earlier work before each indirect dispatch, and for the dispatch before anything after it."
);

const BOP_GPU_TIMESTAMP: u32 = 1;
const FLUSH_FOR_QUEUES: u32 = 0x800;
const RELEASED: u64 = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | backend::VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;

extern "win64" fn write_breadcrumb(_: This, _dst: u64, _value: u32, _flush: u32, _flags: u32) {}

extern "win64" fn write64(this: This, dst: u64, value: u64, flush: u32, flags: u32) {
    if flags == BOP_GPU_TIMESTAMP && list(this).write_clock(dst) {
        return;
    }
    let released = flush & FLUSH_FOR_QUEUES != 0
        && dst.is_multiple_of(8)
        && value <= u64::from(u32::MAX)
        && list(this).kind != 3
        && crate::vk::labels::on()
        && backend::get().is_some_and(|vk| vk.ctx.host().waits_by_label());
    let stage = if released { RELEASED } else { VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT };
    list(this).write_marker_after(dst, &halves(value), stage);
}

extern "win64" fn write32_top(this: This, dst: u64, value: u32) {
    list(this).write_marker(dst, &[value], false);
}

extern "win64" fn write64_top(this: This, dst: u64, value: u64) {
    list(this).write_marker(dst, &halves(value), false);
}

extern "win64" fn write32_shader(this: This, dst: u64, value: u32, _stage: u32) {
    list(this).write_marker(dst, &[value], true);
}

#[repr(C)]
struct WriteBufferImmediateParameter {
    dest: u64,
    value: u32,
}

const _: () = assert!(std::mem::size_of::<WriteBufferImmediateParameter>() == 16);
const _: () = assert!(std::mem::offset_of!(WriteBufferImmediateParameter, value) == 8);

extern "win64" fn write_buffer_immediate(this: This, n: u32, params: *const WriteBufferImmediateParameter, modes: *const u32) {
    if params.is_null() {
        return;
    }
    let l = list(this);
    for (k, p) in unsafe { std::slice::from_raw_parts(params, n as usize) }.iter().enumerate() {
        let mode = if modes.is_null() { 0 } else { unsafe { *modes.add(k) } };
        l.write_marker(p.dest, &[p.value], mode != 1);
    }
}

// Xbox `AllocateFromCommandAllocatorX` takes two `UINT`s, not 64-bit sizes.
extern "win64" fn allocate_upload(this: This, size: u32, align: u32) -> *mut u8 {
    let l = list(this);
    let va = l.alloc_list_upload(Writer::Cpu, size as usize, align.max(256) as usize);
    if va == 0 {
        return std::ptr::null_mut();
    }
    va as usize as *mut u8
}

/// `D3D12_DISCARD_REGION`: rects (u32, then padding), the rects' address, first subresource, count.
#[repr(C)]
struct DiscardRegion {
    _rects: u32,
    _rect: *const [i32; 4],
    _first: u32,
    _count: u32,
}

/// Slot 55 is taken to be `DiscardResource` by position and arity (2); not proven. Nothing is done on the host.
extern "win64" fn discard_resource(_: This, _: This, _: *const DiscardRegion) {}

extern "win64" fn quiet(_: This) {}
extern "win64" fn quiet1(_: This, _: usize) {}
extern "win64" fn quiet2(_: This, _: usize, _: usize) {}
extern "win64" fn quiet3(_: This, _: usize, _: usize, _: usize) {}
extern "win64" fn quiet6(_: This, _: usize, _: usize, _: usize, _: usize, _: usize, _: usize) {}
extern "win64" fn zero(_: This) -> u32 {
    0
}
extern "win64" fn nop_x(_: This, _: u32) {}
extern "win64" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}
extern "win64" fn write_gds_x(_: This, _offset: u32, _count: u32, _values: *const u32, _flags: u32) {
    warn_once!("WriteGDSX is not supported: the global data share is not written");
}
extern "win64" fn read_gds_x(_: This, _offset: u32, _count: u32, _destination: u64, _flags: u32) {
    warn_once!("ReadGDSX is not supported: its destination is not written");
}
extern "win64" fn msaa_parameters_x(_: This, locations: *const u8, centroid: *const u8, parameters: *const u8) {
    if !locations.is_null() || !centroid.is_null() || !parameters.is_null() {
        warn_once!("RSSetMSAAParametersX is not applied: the standard sample locations stay");
    }
}
extern "win64" fn view_instance_mask(_: This, mask: u32) {
    if mask & !1 != 0 {
        warn_once!("SetViewInstanceMask is not applied: view instancing is not supported");
    }
}
extern "win64" fn shading_rate(this: This, rate: u32, combiners: *const [u32; 2]) {
    let l = staging(this);
    let next = decode_d3d12_shading_rate(rate);
    if l.shading_rate != next {
        l.flush_mesh_rows();
        l.shading_rate = next;
        if l.vrs_active {
            l.dynamic_dirty |= DYN_VRS;
        }
    }
    let combined = unsafe { combiners.as_ref() }.is_some_and(|c| c.iter().any(|&k| k != 0));
    if combined {
        warn_once!("variable rate shading combiners are not applied: only the per-draw shading rate is used");
    } else if next != [1, 1] && backend::get().is_some_and(|vk| vk.fns.cmd_set_fragment_shading_rate.is_none()) {
        warn_once!("variable rate shading is not supported by this Vulkan device: every pixel is shaded");
    }
}
extern "win64" fn shading_rate_image(_: This, image: This) {
    if !image.is_null() {
        warn_once!("variable rate shading image is not applied: every pixel is shaded");
    }
}
extern "win64" fn shading_rate_x(_: This, settings: *const u8) {
    if !settings.is_null() {
        warn_once!("RSSetShadingRateX is not applied: every pixel is shaded");
    }
}
extern "win64" fn sample_mask_x(this: This, mask: u64) {
    let l = staging(this);
    if l.mesh_rows.is_some() && l.targets.count != 6 {
        l.flush_mesh_rows();
    }
    l.sample_mask = mask;
    l.pipeline_after_mask = false;
    if mask != sample_mask::ALL
        && !sample_mask::leaves_pixel_out(mask)
        && backend::get().is_some_and(|vk| vk.quad_mask_on_card().is_none())
    {
        warn_once!("OMSetSampleMaskX: a pixel is left out only where the mask leaves it no sample; a pixel with some of its samples masked is drawn whole");
    }
}

const fn table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    f[0] = list_query as *const ();
    f[2] = list_release as *const ();
    f[7] = crate::device::parent_device as *const ();
    f[8] = list_type as *const ();
    f[9] = close as *const ();
    f[10] = reset as *const ();
    f[11] = clear_state as *const ();

    let methods: [(usize, *const ()); 79] = [
        (12, draw as *const ()),
        (13, draw_indexed as *const ()),
        (14, dispatch as *const ()),
        (15, copy_buffer_region as *const ()),
        (16, copy_texture_region as *const ()),
        (17, copy_resource as *const ()),
        (19, resolve as *const ()),
        (20, topology as *const ()),
        (21, viewports as *const ()),
        (22, scissors as *const ()),
        (23, blend_factor as *const ()),
        (24, stencil_ref as *const ()),
        (25, set_pipeline as *const ()),
        (26, barrier as *const ()),
        (27, commands::execute_bundle as *const ()),
        (28, commands::begin_query as *const ()),
        (29, commands::end_query as *const ()),
        (30, commands::resolve_queries as *const ()),
        (31, commands::predication as *const ()),
        (32, descriptor_heaps as *const ()),
        (33, compute_root_signature as *const ()),
        (34, graphics_root_signature as *const ()),
        (35, compute_table as *const ()),
        (36, graphics_table as *const ()),
        (37, compute_constant as *const ()),
        (38, graphics_constant as *const ()),
        (39, compute_constants as *const ()),
        (40, graphics_constants as *const ()),
        (41, compute_view as *const ()),
        (42, graphics_view as *const ()),
        (43, compute_view as *const ()),
        (44, graphics_view as *const ()),
        (45, compute_view as *const ()),
        (46, graphics_view as *const ()),
        (47, index_buffer as *const ()),
        (48, vertex_buffers as *const ()),
        (50, targets as *const ()),
        (51, clear_dsv as *const ()),
        (52, clear_rtv as *const ()),
        (53, clear_uav_uint as *const ()),
        (54, clear_uav_float as *const ()),
        (55, discard_resource as *const ()),
        (56, quiet3 as *const ()),
        (57, quiet3 as *const ()),
        (58, quiet as *const ()),
        (59, quiet3 as *const ()),
        (60, quiet1 as *const ()),
        (61, execute_indirect_fn as *const ()),
        (62, copy_memory_x as *const ()),
        (63, fill32_x as *const ()),
        (64, fill64_x as *const ()),
        (65, fill128_x as *const ()),
        (66, quiet1 as *const ()),
        (67, quiet1 as *const ()),
        (68, quiet1 as *const ()),
        (69, flush_pipeline_x as *const ()),
        (70, depth_bounds as *const ()),
        (71, write_breadcrumb as *const ()),
        (72, write64 as *const ()),
        (73, commands::wait32 as *const ()),
        (74, commands::wait64 as *const ()),
        (75, quiet1 as *const ()),
        (78, write_gds_x as *const ()),
        (79, read_gds_x as *const ()),
        (80, dispatch_x as *const ()),
        (81, quiet2 as *const ()),
        (82, msaa_parameters_x as *const ()),
        (83, draw_indexed_x as *const ()),
        (84, nop_x as *const ()),
        (85, copy_texture_region_x as *const ()),
        (86, copy_resource_x as *const ()),
        (90, write32_top as *const ()),
        (91, write64_top as *const ()),
        (92, write32_shader as *const ()),
        (93, zero as *const ()),
        (95, quiet as *const ()),
        (96, depth_bias_x as *const ()),
        (97, quiet6 as *const ()),
        (101, driver_hint as *const ()),
    ];
    let mut i = 0;
    while i < methods.len() {
        let (slot, method) = methods[i];
        if newer || slot < 59 {
            f[slot] = method;
        } else if slot >= 61 {
            f[slot - 2] = method;
        }
        i += 1;
    }

    let more: [(usize, *const ()); 16] = [
        (106, quiet as *const ()),
        (109, depth_bounds as *const ()),
        (112, view_instance_mask as *const ()),
        (113, write_buffer_immediate as *const ()),
        (114, quiet1 as *const ()),
        (126, shading_rate as *const ()),
        (127, shading_rate_image as *const ()),
        (128, shading_rate_x as *const ()),
        (129, dispatch_mesh as *const ()),
        (131, sync_x as *const ()),
        (132, sync_x as *const ()),
        (135, quiet2 as *const ()),
        (136, quiet1 as *const ()),
        (137, write_breadcrumb as *const ()),
        (138, write64 as *const ()),
        (139, reset_x as *const ()),
    ];
    let mut i = 0;
    while i < more.len() {
        let (slot, method) = more[i];
        f[if newer { slot } else { slot - 2 }] = method;
        i += 1;
    }

    if newer {
        f[142] = sample_mask_x as *const ();
        f[146] = barrier_groups as *const ();
        f[147] = stencil_refs as *const ();
        f[148] = allocate_upload as *const ();
    }
    f
}

pub(crate) static FUNCTIONS: Table<160> = Table(table(false));
pub(crate) static NEWER_FUNCTIONS: Table<160> = Table(table(true));

const MOST_GROUPS: u32 = 65535;

#[cold]
fn oversized(groups: [u32; 3], pso: &pipeline::PipelineState) {
    static SEEN: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());
    let program = pso.compute_program_id().unwrap_or_default();
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if groups.contains(&0) || seen.contains(&program) {
        return;
    }
    seen.push(program);
    let [x, y, z] = groups;
    let from = crate::object::callers(6);
    tracing::error!("the title asked for {x} x {y} x {z} workgroups of program {program:08x}, more than a card takes, from {from}: skipped");
}

fn dispatch_groups(threads: [u32; 3], size: [u32; 3]) -> [u32; 3] {
    std::array::from_fn(|c| threads[c].div_ceil(size[c].max(1)))
}

fn same_mesh_state(previous: &[u32], next: &[u32], varying: std::ops::Range<usize>) -> bool {
    let fixed = varying.end..pengvin_shader::spirv::mesh_row(1).start;
    next[..varying.start] == previous[..varying.start] && next[fixed.clone()] == previous[fixed]
}

/// Indirect mesh dispatches use the record kernel: the console runs X groups and ignores Y/Z, while Vulkan reads the title's `[x, 0, 0]` as zero workgroups.
fn can_direct_indirect(kind: u32, va: u64, stride: u64, count_va: u64) -> bool {
    if va == 0 || (va & 3) != 0 || (stride & 3) != 0 {
        return false;
    }
    match kind {
        indirect::ARG_DISPATCH | indirect::ARG_DISPATCH_SINGLE => count_va == 0 && stride >= 12,
        indirect::ARG_DISPATCH_MESH => false,
        indirect::ARG_DRAW => stride >= 16 && (count_va == 0 || (count_va & 3) == 0),
        indirect::ARG_DRAW_INDEXED => stride >= 20 && (count_va == 0 || (count_va & 3) == 0),
        _ => false,
    }
}

#[cfg(test)]
mod clear_tests;

#[cfg(test)]
mod shadow_tests;

fn supports_mesh_batch(gfx: pengvin_shader::HostGfx) -> bool {
    matches!(gfx, pengvin_shader::HostGfx::Gfx10_3 | pengvin_shader::HostGfx::Gfx12)
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_leading_memory_wait_keeps_previous_lists_before_the_gate() {
        use super::*;

        let sampler = [[1, 1, 1, 0], [0x1_0000, 0, 16, 0]];
        let mut heap = std::ptr::null();
        assert_eq!(
            heap::create_heap(std::ptr::null(), sampler.as_ptr(), &object::IUNKNOWN, &mut heap),
            S_OK
        );
        let mut l = CommandList::new_boxed(0);
        l.closed = false;
        l.cmd = 0x2850_0001;
        l.opened.push((l.cmd, 0));
        let this = std::ptr::from_mut(&mut *l).cast();
        descriptor_heaps(this, 1, &heap);
        commands::wait64(this, 0x2000, 3, 5, 0);
        l.closed = true;
        object::release_through_table(heap);

        let mut batch = vec![0x2850_0000];
        let mut before = Vec::new();
        append_recording(std::ptr::from_ref(&*l).cast(), &mut batch, |cmds, hold| {
            let Hold::Memory(gate) = hold else { panic!("expected memory gate") };
            before.push((cmds, gate));
        });
        assert_eq!(before, [(vec![0x2850_0000], Gate::new(0x2000, 3, 5, u64::MAX, true).unwrap())]);
        assert_eq!(batch, [l.cmd]);
    }

    #[test]
    fn a_recycled_upload_keeps_the_mesh_count_null_after_gpu_output() {
        let (output_bytes, table_bytes) = (4096 + 12, 86 * 48);
        let (output, table) = super::recycled_upload_addresses(0x1000_0000, output_bytes, table_bytes);
        let output = output..output + output_bytes as u64;
        let table = table..table + table_bytes as u64;
        assert!(table.end <= output.start || output.end <= table.start, "the table {table:x?} reuses the GPU output {output:x?}");
    }

    #[test]
    fn a_mesh_dispatch_runs_the_groups_along_x_only() {
        assert_eq!(super::console_mesh_groups(7, 3, 2), [7, 1, 1]);
        assert_eq!(super::console_mesh_groups(5, 1, 1), [5, 1, 1]);
        assert_eq!(super::console_mesh_groups(0, 4, 4), [0, 1, 1]);
    }

    #[test]
    fn push_diff_range_matches_scalar_across_all_spans_and_bit_positions() {
        fn scalar(cmd_pushed: &[u32; 64], valid_bytes: u32, next: &[u32; 64], bytes: u32) -> Option<(u32, u32)> {
            let n = ((bytes / 4) as usize).min(64);
            let valid = ((valid_bytes / 4) as usize).min(64);
            let mut first = None;
            let mut last = 0usize;
            for i in 0..n {
                if i >= valid || next[i] != cmd_pushed[i] {
                    if first.is_none() {
                        first = Some(i);
                    }
                    last = i;
                }
            }
            first.map(|f| (f as u32, last as u32))
        }

        let base = std::array::from_fn::<u32, 64, _>(|i| (i as u32).wrapping_mul(0x9e37_79b9));
        for bytes in [0u32, 4, 28, 32, 36, 128, 140, 252, 256] {
            for valid_bytes in [0u32, 4, 28, 32, 36, 128, 140, 252, 256] {
                assert_eq!(
                    super::push_diff_range(&base, valid_bytes, &base, bytes),
                    scalar(&base, valid_bytes, &base, bytes),
                    "equal arrays bytes={bytes} valid_bytes={valid_bytes}"
                );
                for bit in [0usize, 1, 7, 8, 15, 31, 32, 34, 62, 63] {
                    let mut next = base;
                    next[bit] ^= 1;
                    assert_eq!(
                        super::push_diff_range(&base, valid_bytes, &next, bytes),
                        scalar(&base, valid_bytes, &next, bytes),
                        "single diff bit={bit} bytes={bytes} valid_bytes={valid_bytes}"
                    );
                }
            }
        }
        for lo in [0usize, 7, 31, 32] {
            for hi in [lo, 8, 33, 63] {
                if hi < lo {
                    continue;
                }
                let mut next = base;
                next[lo] ^= 0x55;
                next[hi] ^= 0xaa;
                assert_eq!(
                    super::push_diff_range(&base, 256, &next, 256),
                    scalar(&base, 256, &next, 256),
                    "pair diff lo={lo} hi={hi}"
                );
            }
        }
    }

    #[test]
    fn resolved_cache_tracks_usage_eviction_reset_and_epoch_clear() {
        use super::{Arc, CommandList, Resolved, ResolvedValue, UNRESOLVED, pipeline};

        #[derive(Debug)]
        struct FakeBinding {
            id: u32,
            may_spec: bool,
            recheck: std::sync::atomic::AtomicBool,
        }
        impl FakeBinding {
            fn new(id: u32, may_spec: bool) -> Arc<Self> {
                Arc::new(Self {
                    id,
                    may_spec,
                    recheck: std::sync::atomic::AtomicBool::new(false),
                })
            }
        }
        impl ResolvedValue for FakeBinding {
            fn may_specialize(&self) -> bool {
                self.may_spec
            }
            fn needs_recheck(&self) -> bool {
                self.recheck.load(std::sync::atomic::Ordering::Relaxed)
            }
        }

        let mut cache: Resolved<u32, 4, FakeBinding> = Resolved::new();
        let (pso_a, pso_b, pso_c, pso_d, pso_e) = (0x1000usize, 0x1040, 0x1080, 0x10c0, 0x1100);

        let b1 = FakeBinding::new(1, false);
        let b2 = FakeBinding::new(2, true);
        let b3 = FakeBinding::new(3, false);
        let b4 = FakeBinding::new(4, false);
        let b5 = FakeBinding::new(5, false);

        let s1 = cache.place(pso_a, 10, Arc::clone(&b1));
        let s2 = cache.place(pso_b, 20, Arc::clone(&b2));
        let s3 = cache.place(pso_c, 30, Arc::clone(&b3));
        let s4 = cache.place(pso_d, 40, Arc::clone(&b4));
        assert_eq!([s1, s2, s3, s4], [0, 1, 2, 3]);

        // `activate` marks `same` only on back-to-back activations of the same slot.
        assert_eq!(cache.activate(s1).map(|(v, same)| (v.id, same)), Some((1, false)));
        assert_eq!(cache.activate(s1).map(|(v, same)| (v.id, same)), Some((1, true)));
        assert_eq!(cache.activate(s2).map(|(v, same)| (v.id, same)), Some((2, false)));

        // Touching `s1`, `s3`, `s4` via `find` leaves `s2` as the tree-PLRU victim in the 4-way set.
        assert_eq!(cache.find(pso_a, &10), Some(s1));
        assert_eq!(cache.find(pso_c, &30), Some(s3));
        assert_eq!(cache.find(pso_d, &40), Some(s4));
        let s5 = cache.place(pso_e, 50, Arc::clone(&b5));
        assert_eq!(s5, s2, "tree-PLRU victim s2 should be overwritten");
        // Overwriting the previously active slot clears `active`, so the next activation is not `same`.
        assert_eq!(cache.activate(s5).map(|(v, same)| (v.id, same)), Some((5, false)));

        // `clear_active` resets the active marker on command-list close while keeping entries resident.
        cache.clear_active();
        assert_eq!(cache.active, UNRESOLVED);

        // Second recording: `s3` is tree-PLRU, so placing `b6` evicts `s3` while `s5` remains resident.
        let b6 = FakeBinding::new(6, true);
        let s6 = cache.place(pso_b, 21, Arc::clone(&b6));
        assert_ne!(s6, s5);
        assert!(cache.held(s6).is_some());

        // `reset_recording` keeps unspecialized entries resident while `needs_recheck()` is false,
        // then drops them once specialization lands or promotion is due.
        cache.reset_recording();
        assert_eq!(cache.find(pso_b, &21), Some(s6), "pending unspecialized slot stays resident until recheck");
        assert_eq!(cache.find(pso_e, &50), Some(s5), "specialized slot survives reset_recording");
        b6.recheck.store(true, std::sync::atomic::Ordering::Relaxed);
        cache.reset_recording();
        assert!(cache.find(pso_b, &21).is_none(), "unspecialized slot must be dropped once needs_recheck is true");
        assert_eq!(cache.find(pso_e, &50), Some(s5), "specialized slot survives reset_recording");
        assert_eq!(cache.unspecialized, [0; 8]);

        // Key-mixed set hashing spreads `(pso, mesh_rows=false)` and `(pso, mesh_rows=true)` into different sets.
        let t_plain = pipeline::Targets { count: 6, mesh_rows: false, ..pipeline::Targets::default() };
        let t_rows = pipeline::Targets { count: 6, mesh_rows: true, ..pipeline::Targets::default() };
        assert_ne!(
            Resolved::<pipeline::Targets, 256, FakeBinding>::set_of(pso_a, &t_plain),
            Resolved::<pipeline::Targets, 256, FakeBinding>::set_of(pso_a, &t_rows),
            "mesh_rows variants of the same PSO should hash to distinct sets"
        );

        // `clear` (used when `pipeline::release_epoch()` advances) drops every retained slot.
        cache.clear();
        assert_eq!(cache.occupied, [0; 8]);
        assert_eq!(cache.active, UNRESOLVED);
        assert!(cache.find(pso_e, &50).is_none());
        assert!(cache.held(s5).is_none());

        // Advancing the list's recorded release epoch forces `reset_state` to refresh it.
        let mut l = CommandList::new_boxed(0);
        l.resolved_epoch = pipeline::release_epoch().wrapping_sub(1);
        l.reset_state(std::ptr::null(), std::ptr::null());
        assert_eq!(l.resolved_epoch, pipeline::release_epoch());
    }
}

/// The header XboxBvhBuilder's 04_DecompressHeader clears COMPRESSED in on the card. A stale CPU flag makes the title
/// decompress the expanded nodes a second time.
fn decompressed_in_place(root: &[u32; 64]) -> Option<u64> {
    use pengvin_linux::mem::{SPACE, read_words};

    // The shader masks s1 to eight bits before loading the two VAs at +0x4c.
    let args = root[0] as usize | ((root[1] as usize & 0xff) << 32);
    let mut addresses = [0; 2];
    read_words(args + 0x4c, &mut addresses).ok()?;
    let [src, dst] = addresses;
    (src == dst && (SPACE.start..=SPACE.end - 4).contains(&(dst as usize))).then_some(dst)
}

pengvin_core::switch!(pub(super) EXACT_READBACKS = "dev.gpu.exact_readbacks", NvidiaAndNvk, Live, "Copies back to the title's memory only the linear targets a list wrote, instead of all of them at each barrier that names none.");

static UNSURE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[derive(Default)]
struct ReadbackListState {
    written: Vec<backend::VkImage>,
    dispatch_only: Vec<backend::VkImage>,
    dispatched: Vec<backend::VkImage>,
    null_uav_barrier: bool,
    values: Vec<(u64, u64)>,
    exact: bool,
    unsure: bool,
    audit: bool,
}

impl ReadbackListState {
    fn is_empty(&self) -> bool {
        self.written.is_empty()
            && self.dispatch_only.is_empty()
            && !self.null_uav_barrier
            && self.values.is_empty()
    }

    fn clear(&mut self) {
        self.written.clear();
        self.dispatch_only.clear();
        self.dispatched.clear();
        self.null_uav_barrier = false;
        self.values.clear();
        self.unsure = false;
        self.audit = false;
    }

    fn shown(&mut self, img: backend::VkImage) {
        if !self.written.contains(&img) && !self.dispatch_only.contains(&img) {
            self.dispatch_only.push(img);
        }
    }

    fn known(&mut self) -> Vec<backend::VkImage> {
        let mut known = std::mem::take(&mut self.dispatched);
        known.extend_from_slice(&self.written);
        known.extend_from_slice(&self.dispatch_only);
        known
    }

    fn value_written(&mut self, dst: u64, bytes: u64) {
        if dst != 0 && bytes != 0 && super::readback::values_copied() {
            self.values.push((dst, bytes));
        }
    }

    fn written(&mut self, img: backend::VkImage) {
        if !self.written.contains(&img) {
            self.written.push(img);
        }
        self.dispatch_only.retain(|&x| x != img);
    }

    fn null_barrier(&mut self) {
        self.null_uav_barrier = true;
        if !self.exact {
            self.dispatched.append(&mut self.dispatch_only);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &mut self,
        layout: &RootLayout,
        user: &[u32],
        given: u64,
        mut peek: impl FnMut(u64, &mut [u8]) -> bool,
        mut resolve_va: impl FnMut(u64) -> Option<backend::VkImage>,
        mut resolve_desc: impl FnMut(&[u32; 8]) -> Option<backend::VkImage>,
        mut on_uav_range_cut: impl FnMut(usize, u32, u32),
    ) {
        const MAX_BOUNDED_UAV_SLOTS: u32 = 256;
        const MAX_UNBOUNDED_UAV_SLOTS: u32 = 64;
        const DESCRIPTOR_BYTES: usize = 32;

        for (param, slot) in layout.params.iter().enumerate() {
            if slot.kind != 4 || !param_set(given, param) {
                continue;
            }
            let at = match slot.location {
                RootLocation::UserSgpr(at) => at as usize,
                RootLocation::Spill(at) => spill_start(false) + at as usize,
            };
            if let (Some(&lo), Some(&hi)) = (user.get(at), user.get(at + 1)) {
                let va = u64::from(hi) << 32 | u64::from(lo);
                if va != 0
                    && let Some(img) = resolve_va(va)
                {
                    self.shown(img);
                }
            }
        }

        for range in &layout.uav_tables {
            if !param_set(given, range.param) {
                continue;
            }
            let Some(slot) = layout.params.get(range.param) else {
                continue;
            };
            let at = match slot.location {
                RootLocation::UserSgpr(at) => at as usize,
                RootLocation::Spill(at) => spill_start(false) + at as usize,
            };
            let Some(&table_lo) = user.get(at) else {
                continue;
            };
            let table_va = u64::from(table_lo);
            if table_va == 0 {
                continue;
            }
            let (count, bounded_cut) = if range.count == u32::MAX {
                (MAX_UNBOUNDED_UAV_SLOTS, false)
            } else if range.count > MAX_BOUNDED_UAV_SLOTS {
                (MAX_BOUNDED_UAV_SLOTS, true)
            } else {
                (range.count, false)
            };
            if bounded_cut {
                on_uav_range_cut(range.param, range.count, MAX_BOUNDED_UAV_SLOTS);
            }
            let mut stopped_early = false;
            for k in 0..count {
                let slot_va =
                    table_va + u64::from(range.offset.saturating_add(k)) * DESCRIPTOR_BYTES as u64;
                let mut raw = [0u8; DESCRIPTOR_BYTES];
                if !peek(slot_va, &mut raw) {
                    stopped_early = true;
                    break;
                }
                let words: [u32; 8] = std::array::from_fn(|i| {
                    u32::from_le_bytes(raw[4 * i..4 * i + 4].try_into().unwrap())
                });
                if let Some(img) = resolve_desc(&words) {
                    self.shown(img);
                }
            }
            if range.count == u32::MAX && !stopped_early {
                let probe_va = table_va
                    + u64::from(range.offset.saturating_add(MAX_UNBOUNDED_UAV_SLOTS))
                        * DESCRIPTOR_BYTES as u64;
                let mut probe = [0u8; DESCRIPTOR_BYTES];
                if peek(probe_va, &mut probe) {
                    on_uav_range_cut(range.param, u32::MAX, MAX_UNBOUNDED_UAV_SLOTS);
                }
            }
        }
    }

    fn finish(
        &mut self,
        all_uav_targets: impl FnOnce() -> Vec<backend::VkImage>,
    ) -> Vec<(backend::VkImage, bool)> {
        let written = std::mem::take(&mut self.written);
        let dispatch_only = std::mem::take(&mut self.dispatch_only);
        let mut null_uav_barrier = std::mem::take(&mut self.null_uav_barrier);
        let unsure = std::mem::take(&mut self.unsure);
        if self.exact {
            if !null_uav_barrier {
                if unsure {
                    UNSURE.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            } else if !unsure && !UNSURE.swap(false, std::sync::atomic::Ordering::Relaxed) {
                null_uav_barrier = false;
                self.audit = true;
            }
        }
        let mut out: Vec<(backend::VkImage, bool)> =
            written.into_iter().map(|img| (img, false)).collect();
        if null_uav_barrier {
            for img in all_uav_targets() {
                if !out.iter().any(|&(x, _)| x == img) {
                    out.push((img, false));
                }
            }
        }
        for img in dispatch_only {
            if !out.iter().any(|&(x, _)| x == img) {
                out.push((img, true));
            }
        }
        out
    }
}

#[cfg(test)]
mod queued_allocator_reset_tests {
    use super::*;

    #[test]
    fn allocator_reset_over_queued_list_keeps_readbacks_and_values_until_submitted_and_drained() {
        use crate::d3d12x::readback::{TestSemaphore, drain_for_test, record_pair, recorded_on};
        let cmd: VkCommandBuffer = 0x1842_0001;
        let (copy_va, val_va) = (0x1842_1000u64, 0x1842_2000u64);
        let sem = TestSemaphore::new();
        let mut alloc_this: This = std::ptr::null_mut();
        assert_eq!(create_allocator(std::ptr::null(), 0, &ALLOCATOR_IIDS[0], &mut alloc_this), S_OK);
        {
            let a = allocator(alloc_this).expect("allocator");
            let mut p = a.pool.lock().unwrap_or_else(|e| e.into_inner());
            p.family = None;
            p.used_cmds.push(cmd);
        }

        let batch = crate::d3d12x::sync::deferred(&[cmd]);
        record_pair(cmd, copy_va, val_va);
        assert_eq!(allocator_reset(alloc_this), S_OK);
        allocator_release(alloc_this);
        assert!(recorded_on(&[cmd]));
        batch.submitted(0, (sem.handle(), 1));
        assert!(!recorded_on(&[cmd]));
        assert_eq!(drain_for_test(sem.handle(), 0), (vec![], vec![]));
        assert_eq!(drain_for_test(sem.handle(), 1), (vec![(copy_va, vec![0x55; 4])], vec![(val_va, vec![0x77; 4])]));
        assert_eq!(drain_for_test(sem.handle(), 1), (vec![], vec![]));
    }
}

#[cfg(test)]
pub(crate) fn recycled_upload_addresses(base: usize, output_bytes: usize, table_bytes: usize) -> (u64, u64) {
    let mut alloc: This = std::ptr::null();
    let mut cmd: This = std::ptr::null();
    let null = std::ptr::null();
    assert_eq!(create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut alloc), S_OK);
    let a = allocator(alloc).unwrap();
    {
        let mut pool = a.pool.lock().unwrap();
        pool.family = None;
        for (i, slabs) in pool.uploads.iter_mut().enumerate() {
            slabs.free.push((base + i * 16384, 16384));
        }
    }
    assert_eq!(create_list(null, 0, 0, alloc, null, &LIST_IIDS[0], &mut cmd), S_OK);
    let output = list(cmd).gpu_output(output_bytes);
    assert_eq!(allocator_reset(alloc), S_OK);
    list(cmd).reset_state(alloc, null);
    let table = list(cmd).transient(table_bytes);
    a.pool.lock().unwrap().uploads = Default::default();
    list_release(cmd);
    allocator_release(alloc);
    (output, table)
}
