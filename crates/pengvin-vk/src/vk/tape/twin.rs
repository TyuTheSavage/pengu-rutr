use std::sync::atomic::AtomicU64;

use pengvin_core::takes::{Take, offer};

use super::*;
use crate::vk::context::{Buffer, VkContext};

static LEFT: AtomicU64 = AtomicU64::new(0);
static TURNED: AtomicU64 = AtomicU64::new(0);
static KERNEL: AtomicU64 = AtomicU64::new(0);

const PLANES: usize = 7;
const SAMPLES: usize = 24;
const MODES: usize = 4;
const TURN: u64 = 32;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Given {
    Title,
    Sorted,
    Loose,
    Backwards,
}

const ORDERS: [Given; MODES] = [Given::Title, Given::Sorted, Given::Loose, Given::Backwards];

#[derive(Clone, Copy, Default, PartialEq)]
pub struct Target {
    pub image: VkImage,
    pub view: VkImageView,
    pub made: VkFormat,
    pub seen: VkFormat,
}

#[derive(Clone, Copy, PartialEq)]
pub struct Targets {
    pub planes: [Target; PLANES],
    pub width: u32,
    pub height: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Counts {
    any: u32,
    planes: [u32; PLANES + 1],
    samples: u32,
    pad: [u32; 6],
    at: [[u32; 4]; SAMPLES],
}

struct Twins {
    of: Targets,
    images: [VkImage; PLANES],
    views: [VkImageView; PLANES],
    copies: [Buffer<'static>; 2],
    counts: Buffer<'static>,
    passes: [u64; MODES],
    skipped: u64,
}

unsafe impl Send for Twins {}

static TWINS: Mutex<Option<Twins>> = Mutex::new(None);

pub fn with(kernel: VkShaderEXT) {
    KERNEL.store(kernel, Ordering::Release);
    offer(Take {
        name: "twins",
        start: |passes| {
            tell();
            LEFT.store(u64::from(passes), Ordering::Release);
            Ok(())
        },
        busy: || LEFT.load(Ordering::Acquire) != 0,
    });
}

pub fn wanted() -> bool {
    LEFT.load(Ordering::Acquire) != 0 && KERNEL.load(Ordering::Acquire) != 0
}

fn tell() {
    let slot = twins();
    let Some(twins) = slot.as_ref() else { return };
    for (mode, given) in ORDERS.iter().enumerate() {
        let Counts { any, planes, samples, at, .. } = unsafe { twins.counts.mapped.cast::<Counts>().add(mode).read_volatile() };
        tracing::info!(
            "order twin given={given:?} passes={} texels={} differ={any} planes={planes:?} skipped={} pairs_turned={} at={:x?}",
            twins.passes[mode],
            twins.of.texels(),
            twins.skipped,
            TURNED.load(Ordering::Relaxed),
            &at[..SAMPLES.min(samples as usize)],
        );
    }
}

fn complete() -> bool {
    [&barrier::REAL, &copy_image::REAL, &copy_image_to_buffer::REAL, &dispatch::REAL, &push_constants::REAL, &bind_shaders::REAL]
        .iter()
        .all(|real| real.load(Ordering::Relaxed) != 0)
}

#[inline]
pub fn targets(cmd: VkCommandBuffer, targets: impl FnOnce() -> Option<Targets>) {
    if wanted()
        && let On::Tape(tape) = on(cmd)
        && let Some(targets) = targets()
    {
        tape.ink().lay(Kind::targets, warm::nothing, targets);
    }
}

fn aspect(plane: usize) -> VkFlags {
    if plane + 1 == PLANES { VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT } else { VK_IMAGE_ASPECT_COLOR_BIT }
}

fn range(plane: usize) -> VkImageSubresourceRange {
    VkImageSubresourceRange {
        aspectMask: aspect(plane),
        baseMipLevel: 0,
        levelCount: 1,
        baseArrayLayer: 0,
        layerCount: 1,
    }
}

fn layers(aspect: VkFlags) -> VkImageSubresourceLayers {
    VkImageSubresourceLayers {
        aspectMask: aspect,
        mipLevel: 0,
        baseArrayLayer: 0,
        layerCount: 1,
    }
}

const CORNER: VkOffset3D = VkOffset3D { x: 0, y: 0, z: 0 };

impl Targets {
    fn extent(&self) -> VkExtent3D {
        VkExtent3D {
            width: self.width,
            height: self.height,
            depth: 1,
        }
    }

    fn texels(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }

    fn plane(&self) -> u64 {
        (4 * self.texels()).next_multiple_of(256)
    }

    fn drawn(&self) -> impl Iterator<Item = usize> {
        (0..PLANES).filter(|&plane| self.planes[plane].view != 0)
    }

    fn comparable(&self) -> bool {
        (1..=65535 * 256).contains(&self.texels())
            && self.planes[PLANES - 1].made == VK_FORMAT_D32_SFLOAT_S8_UINT
            && self.planes[..PLANES - 1].iter().all(|target| {
                target.view == 0 || matches!(
                    target.made,
                    VK_FORMAT_R8G8B8A8_UNORM..=VK_FORMAT_A2B10G10R10_UINT_PACK32
                        | VK_FORMAT_R16G16_UNORM..=VK_FORMAT_R16G16_SFLOAT
                        | VK_FORMAT_R32_UINT..=VK_FORMAT_R32_SFLOAT
                        | VK_FORMAT_B10G11R11_UFLOAT_PACK32
                        | VK_FORMAT_E5B9G9R9_UFLOAT_PACK32
                )
            })
    }
}

impl Twins {
    fn new(of: &Targets) -> Result<Self, String> {
        let ctx = VkContext::global().map_err(|e| e.to_string())?;
        let twins = Self {
            of: Targets {
                planes: [Target::default(); PLANES],
                ..*of
            },
            images: [0; PLANES],
            views: [0; PLANES],
            copies: [0, 1].map(|_| ctx.create_buffer((PLANES as u64 + 1) * of.plane(), VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true)).into_iter().collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?.try_into().map_err(|_| "two copies")?,
            counts: ctx
                .create_buffer((MODES * size_of::<Counts>()) as u64, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true)
                .map_err(|e| e.to_string())?,
            passes: [0; MODES],
            skipped: 0,
        };
        unsafe { twins.counts.mapped.cast::<[Counts; MODES]>().write([Counts::default(); MODES]) };
        Ok(twins)
    }

    fn fit(&mut self, targets: &Targets) -> Result<bool, String> {
        if (self.of.width, self.of.height) != (targets.width, targets.height) {
            return Ok(false);
        }
        let ctx = VkContext::global().map_err(|e| e.to_string())?;
        for plane in targets.drawn() {
            let target = targets.planes[plane];
            let held = self.of.planes[plane];
            if held.view != 0 {
                if (held.made, held.seen) != (target.made, target.seen) {
                    return Ok(false);
                }
                continue;
            }
            let attachment = if plane + 1 == PLANES { VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT } else { VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT };
            let info = VkImageCreateInfo {
                sType: VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                pNext: null(),
                flags: VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
                imageType: VK_IMAGE_TYPE_2D,
                format: target.made,
                extent: targets.extent(),
                mipLevels: 1,
                arrayLayers: 1,
                samples: VK_SAMPLE_COUNT_1_BIT,
                tiling: VK_IMAGE_TILING_OPTIMAL,
                usage: attachment | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                sharingMode: VK_SHARING_MODE_EXCLUSIVE,
                queueFamilyIndexCount: 0,
                pQueueFamilyIndices: null(),
                initialLayout: VK_IMAGE_LAYOUT_UNDEFINED,
            };
            let made = |result: VkResult, what: &str| if result == VK_SUCCESS { Ok(()) } else { Err(format!("{what}: {result}")) };
            unsafe {
                made((ctx.dev.create_image)(ctx.device, &info, null(), &mut self.images[plane]), "image")?;
                let mut needs = VkMemoryRequirements::default();
                (ctx.dev.get_image_memory_requirements)(ctx.device, self.images[plane], &mut needs);
                let memory_type = ctx.find_memory_type(needs.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0).ok_or("no memory for a twin")?;
                let asked = VkMemoryAllocateInfo {
                    sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                    pNext: null(),
                    allocationSize: needs.size,
                    memoryTypeIndex: memory_type,
                };
                let mut memory = 0;
                made((ctx.dev.allocate_memory)(ctx.device, &asked, null(), &mut memory), "memory")?;
                made((ctx.dev.bind_image_memory)(ctx.device, self.images[plane], memory, 0), "bind")?;
                let view = VkImageViewCreateInfo {
                    sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                    pNext: null(),
                    flags: 0,
                    image: self.images[plane],
                    viewType: VK_IMAGE_VIEW_TYPE_2D,
                    format: target.seen,
                    components: VkComponentMapping::default(),
                    subresourceRange: range(plane),
                };
                made((ctx.dev.create_image_view)(ctx.device, &view, null(), &mut self.views[plane]), "view")?;
            }
            self.of.planes[plane] = target;
        }
        Ok(true)
    }

    unsafe fn wait(&self, cmd: VkCommandBuffer, fresh: bool) {
        let whole = VkMemoryBarrier2 {
            sType: VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            pNext: null(),
            srcStageMask: VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            srcAccessMask: VK_ACCESS_2_MEMORY_WRITE_BIT,
            dstStageMask: VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            dstAccessMask: VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
        };
        let images: SmallVec<[VkImageMemoryBarrier2; PLANES]> = self
            .of
            .drawn()
            .filter(|_| fresh)
            .map(|plane| VkImageMemoryBarrier2 {
                sType: VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                pNext: null(),
                srcStageMask: VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                srcAccessMask: VK_ACCESS_2_MEMORY_WRITE_BIT,
                dstStageMask: VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                dstAccessMask: VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                oldLayout: VK_IMAGE_LAYOUT_UNDEFINED,
                newLayout: VK_IMAGE_LAYOUT_GENERAL,
                srcQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED,
                dstQueueFamilyIndex: VK_QUEUE_FAMILY_IGNORED,
                image: self.images[plane],
                subresourceRange: range(plane),
            })
            .collect();
        let info = VkDependencyInfo {
            sType: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            pNext: null(),
            dependencyFlags: 0,
            memoryBarrierCount: 1,
            pMemoryBarriers: &whole,
            bufferMemoryBarrierCount: 0,
            pBufferMemoryBarriers: null(),
            imageMemoryBarrierCount: images.len() as u32,
            pImageMemoryBarriers: images.as_ptr(),
        };
        unsafe { barrier::real()(cmd, &info) };
    }

    unsafe fn start(&self, cmd: VkCommandBuffer, targets: &Targets) {
        unsafe { self.wait(cmd, true) };
        for plane in targets.drawn() {
            let region = VkImageCopy2 {
                sType: VK_STRUCTURE_TYPE_IMAGE_COPY_2,
                pNext: null(),
                srcSubresource: layers(aspect(plane)),
                srcOffset: CORNER,
                dstSubresource: layers(aspect(plane)),
                dstOffset: CORNER,
                extent: targets.extent(),
            };
            let info = VkCopyImageInfo2 {
                sType: VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
                pNext: null(),
                srcImage: targets.planes[plane].image,
                srcImageLayout: VK_IMAGE_LAYOUT_GENERAL,
                dstImage: self.images[plane],
                dstImageLayout: VK_IMAGE_LAYOUT_GENERAL,
                regionCount: 1,
                pRegions: &region,
            };
            unsafe { copy_image::real()(cmd, &info) };
        }
        unsafe { self.wait(cmd, false) };
    }

    unsafe fn lower(&self, cmd: VkCommandBuffer, image: VkImage, plane: usize, to: &Buffer<'static>) {
        let part = |aspect: VkFlags, slot: usize| VkBufferImageCopy2 {
            sType: VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
            pNext: None,
            bufferOffset: slot as u64 * self.of.plane(),
            bufferRowLength: 0,
            bufferImageHeight: 0,
            imageSubresource: layers(aspect),
            imageOffset: CORNER,
            imageExtent: self.of.extent(),
        };
        let depth = [part(VK_IMAGE_ASPECT_DEPTH_BIT, PLANES - 1), part(VK_IMAGE_ASPECT_STENCIL_BIT, PLANES)];
        let color = [part(VK_IMAGE_ASPECT_COLOR_BIT, plane)];
        let regions = if plane + 1 == PLANES { &depth[..] } else { &color[..] };
        let info = VkCopyImageToBufferInfo2 {
            sType: VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2,
            pNext: null(),
            srcImage: image,
            srcImageLayout: VK_IMAGE_LAYOUT_GENERAL,
            dstBuffer: to.buffer,
            regionCount: regions.len() as u32,
            pRegions: regions.as_ptr(),
        };
        unsafe { copy_image_to_buffer::real()(cmd, &info) };
    }
}

fn twins() -> MutexGuard<'static, Option<Twins>> {
    TWINS.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) unsafe fn start(cmd: VkCommandBuffer, targets: &Targets) -> bool {
    if !targets.comparable() {
        return false;
    }
    let mut slot = twins();
    let ready = (|| {
        if slot.is_none() {
            if !complete() {
                return Err("a command is missing".to_string());
            }
            *slot = Some(Twins::new(targets)?);
        }
        slot.as_mut().map_or(Ok(false), |twins| twins.fit(targets))
    })();
    match (ready, slot.as_ref()) {
        (Ok(true), Some(twins)) => {
            unsafe { twins.start(cmd, targets) };
            true
        }
        (Err(why), _) => {
            tracing::warn!("order twin: {why}");
            KERNEL.store(0, Ordering::Release);
            false
        }
        _ => false,
    }
}

pub(super) unsafe fn begin(cmd: VkCommandBuffer, info: &VkRenderingInfo) {
    let slot = twins();
    let Some(twins) = slot.as_ref() else { return };
    unsafe { twins.wait(cmd, false) };
    let swapped = |at: *const VkRenderingAttachmentInfo, plane: usize| {
        let mut own = unsafe { at.read() };
        if own.imageView != VK_NULL_HANDLE {
            own.imageView = twins.views[plane];
        }
        own
    };
    let colors: SmallVec<[VkRenderingAttachmentInfo; 8]> =
        (0..info.colorAttachmentCount as usize).map(|plane| swapped(unsafe { info.pColorAttachments.add(plane) }, plane)).collect();
    let [depth, stencil] = [info.pDepthAttachment, info.pStencilAttachment].map(|at| (!at.is_null()).then(|| swapped(at, PLANES - 1)));
    let own = VkRenderingInfo {
        pColorAttachments: colors.as_ptr(),
        pDepthAttachment: depth.as_ref().map_or(null(), std::ptr::from_ref),
        pStencilAttachment: stencil.as_ref().map_or(null(), std::ptr::from_ref),
        ..unsafe { std::ptr::read(info) }
    };
    unsafe { begin_rendering::real()(cmd, &own) };
}

#[repr(C)]
struct Asked {
    real: u64,
    twin: u64,
    counts: u64,
    plane: u64,
    texels: u32,
    drawn: u32,
}

pub(super) unsafe fn compare(cmd: VkCommandBuffer, targets: &Targets, given: Given, layout: VkPipelineLayout, stages: VkFlags) {
    let mode = given as usize;
    let mut slot = twins();
    let Some(twins) = slot.as_mut() else { return };
    let kernel = KERNEL.load(Ordering::Acquire);
    let asked = Asked {
        real: twins.copies[0].device_address,
        twin: twins.copies[1].device_address,
        counts: twins.counts.device_address + (mode * size_of::<Counts>()) as u64,
        plane: twins.of.plane(),
        texels: twins.of.texels() as u32,
        drawn: targets.drawn().fold(0, |all, plane| all | 1 << plane | u32::from(plane + 1 == PLANES) << PLANES),
    };
    unsafe {
        twins.wait(cmd, false);
        for plane in targets.drawn() {
            twins.lower(cmd, targets.planes[plane].image, plane, &twins.copies[0]);
            twins.lower(cmd, twins.images[plane], plane, &twins.copies[1]);
        }
        twins.wait(cmd, false);
        bind_shaders::real()(cmd, 1, &VK_SHADER_STAGE_COMPUTE_BIT, &kernel);
        push_constants::real()(cmd, layout, stages, 0, size_of::<Asked>() as u32, (&raw const asked).cast());
        dispatch::real()(cmd, asked.texels.div_ceil(256), 1, 1);
        twins.wait(cmd, false);
    }
    twins.passes[mode] += 1;
    drop(slot);
    if LEFT.try_update(Ordering::AcqRel, Ordering::Acquire, |left| left.checked_sub(1)) == Ok(1) {
        tell();
    }
}

pub(super) fn next() -> Given {
    twins().as_ref().map_or(Given::Title, |twins| ORDERS[(twins.passes.iter().sum::<u64>() / TURN) as usize % MODES])
}

pub(super) fn turned(draws: usize) {
    TURNED.fetch_add((draws * (draws - 1) / 2) as u64, Ordering::Relaxed);
}

pub(super) fn skip() {
    if let Some(twins) = twins().as_mut() {
        twins.skipped += 1;
    }
}
