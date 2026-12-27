#![allow(non_snake_case)]

use std::ffi::{CStr, c_void};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use super::descriptors::SamplerDesc;
use super::ffi::*;
use super::{VkBufferAlloc, VkContext, VkError};

pengvin_core::switch!(
    pub DESCRIPTOR_HEAP = "dev.gpu.descriptor_heap", Never, Launch,
    "Keeps the title's descriptors in the card's own table, so shaders need not look them up."
);

pub(super) const EXTENSIONS: [&CStr; 2] = [c"VK_EXT_descriptor_heap", c"VK_NV_push_constant_bank"];
pub(super) const HEAP_FEATURES: VkStructureType = 1_000_135_009;
pub(super) const BANK_FEATURES: VkStructureType = 1_000_580_001;

pub const DESCRIPTOR: usize = 32;
const BUFFER_DESCRIPTOR: usize = 16;
pub const MOST_SAMPLERS: u32 = 4_080;
const MOST_IMAGES: u32 = (1 << 20) - RESERVED_IMAGES;
const RESERVED_IMAGES: u32 = 3_024;
const RESERVED_SAMPLERS: u32 = 16;
const GLOBALS_BANK: usize = 1;
/// Where graphics and compute take their constants and buffers, a bank each: an address for each constant buffer, then a place in the heap for each other buffer.
const ROOT_BANKS: [usize; 2] = [2, 3];

const USAGE: VkFlags = 0x1000_0000;
const SHADER_FLAG: VkFlags = 0x400;
const IMAGE_DESCRIPTOR_INFO: VkStructureType = 1_000_135_001;
const RESOURCE_DESCRIPTOR_INFO: VkStructureType = 1_000_135_002;
const BIND_HEAP_INFO: VkStructureType = 1_000_135_003;
const PUSH_DATA_INFO: VkStructureType = 1_000_135_004;
const MAPPING: VkStructureType = 1_000_135_005;
const MAPPING_INFO: VkStructureType = 1_000_135_006;
const BANK_INFO: VkStructureType = 1_000_580_000;
const EVERY_RESOURCE: VkFlags = 0x7FFF_FFFF;
const CONSTANT_OFFSET: u32 = 0;
const PUSH_INDEX: u32 = 1;
const PUSH_DATA: u32 = 5;
const PUSH_ADDRESS: u32 = 6;

pub type Descriptor = [u32; DESCRIPTOR / 4];

#[repr(C)]
struct HostRange {
    address: *mut c_void,
    size: usize,
}

#[repr(C)]
struct ImageInfo {
    sType: VkStructureType,
    pNext: *const c_void,
    pView: *const VkImageViewCreateInfo,
    layout: VkImageLayout,
}

#[repr(C)]
struct ResourceInfo {
    sType: VkStructureType,
    pNext: *const c_void,
    r#type: VkDescriptorType,
    data: *const c_void,
}

#[repr(C)]
struct BindInfo {
    sType: VkStructureType,
    pNext: *const c_void,
    address: VkDeviceAddress,
    size: VkDeviceSize,
    reservedRangeOffset: VkDeviceSize,
    reservedRangeSize: VkDeviceSize,
}

#[repr(C)]
pub struct PushData {
    sType: VkStructureType,
    pNext: *const c_void,
    offset: u32,
    address: *const c_void,
    size: usize,
}

#[repr(C)]
struct BankInfo {
    sType: VkStructureType,
    pNext: *const c_void,
    bank: u32,
}

/// The union of what a mapping takes, by [`Source`].
#[repr(C, align(8))]
struct SourceData([u32; 14]);

enum Source {
    Array { at: u32 },
    Globals,
    RootAddress { root: u32 },
    RootBuffer { root: u32 },
}

#[repr(C)]
struct Mapping {
    sType: VkStructureType,
    pNext: *const c_void,
    descriptorSet: u32,
    firstBinding: u32,
    bindingCount: u32,
    resourceMask: VkFlags,
    source: u32,
    sourceData: SourceData,
}

#[repr(C)]
struct MappingInfo {
    sType: VkStructureType,
    pNext: *const c_void,
    mappingCount: u32,
    pMappings: *const Mapping,
}

const _: () = assert!(size_of::<ResourceInfo>() == 32 && size_of::<BindInfo>() == 48 && size_of::<PushData>() == 40);
const _: () = assert!(size_of::<SourceData>() == 56 && size_of::<Mapping>() == 96);

type WriteResources = unsafe extern "system" fn(VkDevice, u32, *const ResourceInfo, *const HostRange) -> VkResult;
type WriteSamplers = unsafe extern "system" fn(VkDevice, u32, *const VkSamplerCreateInfo, *const HostRange) -> VkResult;
type BindHeap = unsafe extern "system" fn(VkCommandBuffer, *const BindInfo);
pub type PushDataFn = unsafe extern "system" fn(VkCommandBuffer, *const PushData);

struct Calls {
    write_resources: WriteResources,
    write_samplers: WriteSamplers,
    bind_resources: BindHeap,
    bind_samplers: BindHeap,
    push_data: PushDataFn,
}

/// Where a run of bindings of set 0 begins in the heap, in descriptors.
#[derive(Clone, Copy, Debug)]
pub struct Placed {
    pub first: u32,
    pub count: u32,
    pub at: u32,
}

/// The constants and buffers of a call: `each` bindings of either kind from binding 0 of `set`, and where in the heap the buffers' descriptors begin.
#[derive(Clone, Copy, Debug)]
pub struct Roots {
    pub set: u32,
    pub each: u32,
    pub buffers_at: u32,
}

impl Roots {
    /// The words of its bank that `binding` takes.
    pub const fn words(self, binding: u32) -> std::ops::Range<usize> {
        if binding < self.each {
            2 * binding as usize..2 * binding as usize + 2
        } else {
            (self.each + binding) as usize..(self.each + binding) as usize + 1
        }
    }
}

struct Banks([BankInfo; 4]);

// SAFETY: the banks are written once, here, and their `pNext` is null.
unsafe impl Sync for Banks {}

static BANKS: Banks = Banks([
    BankInfo { sType: BANK_INFO, pNext: std::ptr::null(), bank: 0 },
    BankInfo { sType: BANK_INFO, pNext: std::ptr::null(), bank: 1 },
    BankInfo { sType: BANK_INFO, pNext: std::ptr::null(), bank: 2 },
    BankInfo { sType: BANK_INFO, pNext: std::ptr::null(), bank: 3 },
]);

fn bank(index: usize) -> *const c_void {
    (&raw const BANKS.0[index]).cast()
}

struct Mapped(Vec<Mapping>);

// SAFETY: the pointers inside are to `BANKS`.
unsafe impl Send for Mapped {}
unsafe impl Sync for Mapped {}

pub struct DescriptorHeap {
    ctx: &'static VkContext,
    calls: Calls,
    images: VkBufferAlloc,
    samplers: VkBufferAlloc,
    image_slots: u32,
    mapped: [Mapped; 2],
}

/// Counts, by command buffer, the calls that leave the card without the heap: a set bound or constants pushed the older way.
static LOST: [AtomicU32; 1024] = [const { AtomicU32::new(0) }; 1024];

#[inline]
fn lost(cmd: VkCommandBuffer) -> &'static AtomicU32 {
    &LOST[((cmd as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 54) as usize]
}

#[inline]
pub fn lose(cmd: VkCommandBuffer) {
    lost(cmd).fetch_add(1, Relaxed);
}

#[inline]
pub fn losses(cmd: VkCommandBuffer) -> u32 {
    lost(cmd).load(Relaxed)
}

type BindSets = PFN_vkCmdBindDescriptorSets;

static REAL: OnceLock<(BindSets, PFN_vkCmdPushConstants, Option<PFN_vkCmdPushDescriptorSetKHR>)> = OnceLock::new();

pub(super) fn intercept(dev: &mut VkDeviceFns) {
    if REAL.set((dev.cmd_bind_descriptor_sets, dev.cmd_push_constants, dev.cmd_push_descriptor_set_khr)).is_ok() {
        dev.cmd_bind_descriptor_sets = bind_sets;
        dev.cmd_push_constants = push_constants;
        dev.cmd_push_descriptor_set_khr = dev.cmd_push_descriptor_set_khr.map(|_| push_descriptors as PFN_vkCmdPushDescriptorSetKHR);
    }
}

unsafe extern "system" fn bind_sets(
    cmd: VkCommandBuffer, point: u32, layout: VkPipelineLayout, first: u32, count: u32,
    sets: *const VkDescriptorSet, offsets: u32, dynamic: *const u32,
) {
    lose(cmd);
    if let Some((real, ..)) = REAL.get() {
        // SAFETY: the caller's.
        unsafe { real(cmd, point, layout, first, count, sets, offsets, dynamic) };
    }
}

unsafe extern "system" fn push_constants(cmd: VkCommandBuffer, layout: VkPipelineLayout, stages: VkFlags, offset: u32, size: u32, values: *const c_void) {
    lose(cmd);
    if let Some((_, real, _)) = REAL.get() {
        // SAFETY: the caller's.
        unsafe { real(cmd, layout, stages, offset, size, values) };
    }
}

unsafe extern "system" fn push_descriptors(
    cmd: VkCommandBuffer, point: u32, layout: VkPipelineLayout, set: u32, count: u32, writes: *const VkWriteDescriptorSet,
) {
    lose(cmd);
    if let Some((_, _, Some(real))) = REAL.get() {
        // SAFETY: the caller's.
        unsafe { real(cmd, point, layout, set, count, writes) };
    }
}

fn mapping(set: u32, first: u32, source: &Source, compute: bool, roots: Roots) -> Mapping {
    let size = DESCRIPTOR as u32;
    let root_bank = bank(ROOT_BANKS[usize::from(compute)]);
    let push_at = |root: u32| 4 * roots.words(root).start as u32;
    let mut data = [0; 14];
    let (source, next) = match *source {
        Source::Array { at } => {
            data[..2].copy_from_slice(&[at * size, size]);
            (CONSTANT_OFFSET, std::ptr::null())
        }
        Source::Globals => (PUSH_DATA, bank(GLOBALS_BANK)),
        Source::RootAddress { root } => {
            data[0] = push_at(root);
            (PUSH_ADDRESS, root_bank)
        }
        Source::RootBuffer { root } => {
            data[..3].copy_from_slice(&[roots.buffers_at * size, push_at(root), size]);
            (PUSH_INDEX, root_bank)
        }
    };
    Mapping {
        sType: MAPPING,
        pNext: next,
        descriptorSet: set,
        firstBinding: first,
        bindingCount: 1,
        resourceMask: EVERY_RESOURCE,
        source,
        sourceData: SourceData(data),
    }
}

fn mapped(globals: u32, samplers: u32, images: &[Placed], roots: Roots, compute: bool) -> Mapped {
    let images = images.iter().flat_map(|p| (0..p.count).map(|i| (0, p.first + i, Source::Array { at: p.at })));
    let constants = (0..roots.each).map(|root| (roots.set, root, Source::RootAddress { root }));
    let buffers = (roots.each..2 * roots.each).map(|root| (roots.set, root, Source::RootBuffer { root }));
    let all = [(0, globals, Source::Globals), (0, samplers, Source::Array { at: 0 })].into_iter().chain(images).chain(constants).chain(buffers);
    Mapped(all.map(|(set, binding, source)| mapping(set, binding, &source, compute, roots)).collect())
}

/// A buffer's descriptor in the heap, as NVIDIA's driver writes it.
pub const fn buffer(address: u64, bytes: u32) -> Descriptor {
    [address as u32, (address >> 32) as u32, bytes, 0, 0, 0, 0, 0]
}

impl DescriptorHeap {
    /// Room for `image_slots` descriptors. `globals`, `samplers` and `placed` say which bindings of set 0 read what.
    pub fn new(ctx: &'static VkContext, image_slots: u32, globals: u32, samplers: u32, placed: &[Placed], roots: Roots) -> Result<Self, VkError> {
        if !ctx.extensions.descriptor_heap {
            return Err(VkError::Unsupported("VK_EXT_descriptor_heap is not enabled".into()));
        }
        if image_slots > MOST_IMAGES {
            return Err(VkError::Unsupported(format!("a heap of {image_slots} images, past {MOST_IMAGES}")));
        }
        let calls = Calls {
            write_resources: ctx.heap_fn(c"vkWriteResourceDescriptorsEXT")?,
            write_samplers: ctx.heap_fn(c"vkWriteSamplerDescriptorsEXT")?,
            bind_resources: ctx.heap_fn(c"vkCmdBindResourceHeapEXT")?,
            bind_samplers: ctx.heap_fn(c"vkCmdBindSamplerHeapEXT")?,
            push_data: ctx.heap_fn(c"vkCmdPushDataEXT")?,
        };
        let shown = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let made = |slots: u32, usage| -> Result<VkBufferAlloc, VkError> {
            let made = ctx.create_shared_buffer(u64::from(slots) * DESCRIPTOR as u64, USAGE | usage, shown, true)?;
            // SAFETY: the buffer's own mapping, whole.
            unsafe { made.mapped.write_bytes(0, made.size as usize) };
            Ok(made)
        };
        let heap = Self {
            ctx,
            calls,
            images: made(image_slots + RESERVED_IMAGES, VK_BUFFER_USAGE_TRANSFER_DST_BIT)?,
            samplers: made(MOST_SAMPLERS + RESERVED_SAMPLERS, 0)?,
            image_slots,
            mapped: [false, true].map(|compute| mapped(globals, samplers, placed, roots, compute)),
        };
        let probe = (heap.images.device_address, 0x1230);
        let shown = heap.describe_buffer(probe.0, probe.1);
        if shown != Some(buffer(probe.0, probe.1)) {
            return Err(VkError::Unsupported(format!("this driver writes a buffer's descriptor as {shown:08x?}")));
        }
        Ok(heap)
    }

    fn describe(&self, kind: VkDescriptorType, data: *const c_void) -> Option<Descriptor> {
        let info = ResourceInfo { sType: RESOURCE_DESCRIPTOR_INFO, pNext: std::ptr::null(), r#type: kind, data };
        let mut out: Descriptor = [0; DESCRIPTOR / 4];
        let size = if kind == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER { BUFFER_DESCRIPTOR } else { DESCRIPTOR };
        let range = HostRange { address: out.as_mut_ptr().cast(), size };
        // SAFETY: `data` is what `kind` takes, of a live resource, written into bytes of ours.
        let res = unsafe { (self.calls.write_resources)(self.ctx.device, 1, &info, &range) };
        (res == VK_SUCCESS).then_some(out)
    }

    fn describe_buffer(&self, address: u64, bytes: u32) -> Option<Descriptor> {
        let range = [address, u64::from(bytes)];
        self.describe(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, range.as_ptr().cast())
    }

    pub fn describe_image(&self, view: &VkImageViewCreateInfo, kind: VkDescriptorType) -> Option<Descriptor> {
        let image = ImageInfo { sType: IMAGE_DESCRIPTOR_INFO, pNext: std::ptr::null(), pView: view, layout: VK_IMAGE_LAYOUT_GENERAL };
        self.describe(kind, (&raw const image).cast())
    }

    pub fn describe_sampler(&self, desc: &SamplerDesc) -> Option<Descriptor> {
        let mut out: Descriptor = [0; DESCRIPTOR / 4];
        let range = HostRange { address: out.as_mut_ptr().cast(), size: DESCRIPTOR };
        // SAFETY: a sampler of plain values, written into `DESCRIPTOR` bytes of ours.
        let res = self.ctx.descriptors().sampler_info(desc, |info| unsafe { (self.calls.write_samplers)(self.ctx.device, 1, info, &range) });
        (res == VK_SUCCESS).then_some(out)
    }

    pub fn write_image(&self, slot: u32, descriptor: &Descriptor) {
        assert!(slot < self.image_slots);
        // SAFETY: `slot` lies in the images' mapping; only its holder writes it.
        unsafe { self.images.mapped.cast::<Descriptor>().add(slot as usize).write_volatile(*descriptor) };
    }

    pub fn write_sampler(&self, slot: u32, descriptor: &Descriptor) {
        assert!(slot < MOST_SAMPLERS);
        // SAFETY: `slot` lies in the samplers' mapping; only its holder writes it.
        unsafe { self.samplers.mapped.cast::<Descriptor>().add(slot as usize).write_volatile(*descriptor) };
    }

    pub fn images(&self) -> VkBuffer {
        self.images.buffer
    }

    pub fn bind<T>(&self, cmd: VkCommandBuffer, globals: &T) {
        let bound = |buffer: &VkBufferAlloc, reserved: u32| {
            let reserved = u64::from(reserved) * DESCRIPTOR as u64;
            BindInfo {
                sType: BIND_HEAP_INFO,
                pNext: std::ptr::null(),
                address: buffer.device_address,
                size: buffer.size,
                reservedRangeOffset: buffer.size - reserved,
                reservedRangeSize: reserved,
            }
        };
        let push = PushData { pNext: bank(GLOBALS_BANK), ..push_data(0, std::slice::from_ref(globals)) };
        // SAFETY: `cmd` is recording and both buffers outlive the device's work.
        unsafe {
            (self.calls.bind_samplers)(cmd, &bound(&self.samplers, RESERVED_SAMPLERS));
            (self.calls.bind_resources)(cmd, &bound(&self.images, RESERVED_IMAGES));
            (self.calls.push_data)(cmd, &push);
        }
    }

    pub fn push_roots(&self, cmd: VkCommandBuffer, compute: bool, first: usize, words: &[u32]) {
        let push = PushData { pNext: bank(ROOT_BANKS[usize::from(compute)]), ..push_data(4 * first as u32, words) };
        // SAFETY: `cmd` is recording and `words` outlive the call.
        unsafe { (self.calls.push_data)(cmd, &push) };
    }

    /// What a shader object takes to find its bindings in the heap: a `pNext`, put before `next`, and flags.
    pub fn with_shader<R>(&self, compute: bool, next: *const c_void, make: impl FnOnce(*const c_void, VkFlags) -> R) -> R {
        let Mapped(mappings) = &self.mapped[usize::from(compute)];
        let info = MappingInfo {
            sType: MAPPING_INFO,
            pNext: next,
            mappingCount: mappings.len() as u32,
            pMappings: mappings.as_ptr(),
        };
        make((&raw const info).cast(), SHADER_FLAG)
    }
}

pub fn push_data<T>(offset: u32, words: &[T]) -> PushData {
    PushData { sType: PUSH_DATA_INFO, pNext: std::ptr::null(), offset, address: words.as_ptr().cast(), size: size_of_val(words) }
}
