use std::sync::Arc;

use once_cell::sync::OnceCell;
use pengvin_formats::texture::{BlockPattern, COORD_BITS, Desc, Dimension, Layout, Pipes, Swizzle};

use super::VkError;
use super::context::{PushLayout, VkBufferAlloc, VkContext};
use super::ffi::*;
use super::image::NativeImage;

const FLIPS_WORDS: usize = 3 * COORD_BITS;

#[derive(Debug, Clone)]
pub enum RetileParams {
    Linear {
        row_pitch: u32,
        slice_pitch: u64,
    },
    Swizzled {
        swizzle: Swizzle,
        pipes: Pipes,
        pipe_bank_xor: u32,
    },
    Layout(Box<Layout>),
}

impl RetileParams {
    pub fn from_layout(layout: Layout) -> Self {
        Self::Layout(Box::new(layout))
    }
    pub fn swizzled(swizzle: Swizzle) -> Self {
        Self::Swizzled {
            swizzle,
            pipes: Pipes::SERIES_X,
            pipe_bank_xor: 0,
        }
    }

    pub fn linear(row_pitch: u32, slice_pitch: u64) -> Self {
        Self::Linear {
            row_pitch,
            slice_pitch,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct RetilePushConstants {
    src_va: u64,       // offset 0
    slice_size: u64,   // offset 8
    mip_offset: u64,   // offset 16
    flips_va: u64,     // offset 24
    width: u32,        // offset 32
    height: u32,       // offset 36
    depth: u32,        // offset 40
    base_z: u32,       // offset 44
    pitch: u32,        // offset 48 (bytes if linear, blocks_per_row if tiled)
    block_log2: u32,   // offset 52
    block_w_log2: u32, // offset 56
    block_h_log2: u32, // offset 60
    block_d_log2: u32, // offset 64
    tail_x: u32,       // offset 68
    tail_y: u32,       // offset 72
    xor_base: u32,     // offset 76
    flags: u32,        // offset 80 (bit 0 = is_linear)
    dst_base_z: u32,   // offset 84 (base array layer in dst view for D1Array / D2Array)
}

const _: () = assert!(size_of::<RetilePushConstants>() == 88);

const FLAG_LINEAR: u32 = 1 << 0;

const MULTI_MAX_WGS: u32 = 65_535;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct RetileMultiMip {
    mip_offset: u32,   // byte offset from src_va
    width_height: u32, // width (low 16) | (height << 16)
    pitch_tail: u32,   // pitch (low 16) | (tail_x << 16) | (tail_y << 24)
    wg_end: u32,       // cumulative 8x8 workgroup count after this mip
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct RetileMultiPushConstants {
    src_va: u64,       // offset 0
    flips_va: u64,     // offset 8
    xor_base: u32,     // offset 16
    packed_meta: u32,  // offset 20: block_log2 | (block_w_log2 << 8) | (block_h_log2 << 16) | (flags << 24)
    mips: [RetileMultiMip; MULTI_MAX_MIPS], // offset 24..120
}

const _: () = assert!(size_of::<RetileMultiPushConstants>() == 120);

macro_rules! retile {
    ($($dim:ident => $image:ident),+; $($elem:ident => $bytes:literal),+) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum RetileDim { $($dim),+ }

        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum ElementSize { $($elem),+ }

        impl ElementSize {
            pub fn from_bytes(bytes: u32) -> Option<Self> {
                match bytes {
                    $($bytes => Some(Self::$elem),)+
                    _ => None,
                }
            }

            pub const fn bytes(self) -> u32 {
                match self { $(Self::$elem => $bytes,)+ }
            }
        }

        macro_rules! module {
            ($name:expr, $size:expr) => {
                match $size {
                    $(ElementSize::$elem => super::shader_words(include_bytes!(concat!(
                        env!("OUT_DIR"), "/", $name, "_", stringify!($bytes), ".raw.spv"
                    ))),)+
                }
            };
        }

        pub fn generate_retile_spirv(dim: RetileDim, elem: ElementSize) -> Vec<u32> {
            match dim {
                $(RetileDim::$dim => module!(stringify!($dim), elem),)+
            }
        }

        pub fn generate_retile_multi_2d_spirv(elem: ElementSize) -> Vec<u32> {
            module!("MULTI", elem)
        }
    };
}

include!("retile/variants.rs");

impl ElementSize {
    fn of(image: &NativeImage) -> Result<Self, VkError> {
        let bytes = image.format_info.element_bytes;
        Self::from_bytes(bytes).ok_or_else(|| {
            VkError::Unsupported(format!("unsupported element size {bytes} bytes for GPU retile"))
        })
    }
}

struct Pass<P, const VIEWS: usize, const VARIANTS: usize> {
    kernels: super::compute::Kernels<VARIANTS, PushLayout>,
    constants: std::marker::PhantomData<P>,
}

impl<P, const VIEWS: usize, const VARIANTS: usize> Pass<P, VIEWS, VARIANTS> {
    fn new(ctx: &'static VkContext) -> Result<Self, VkError> {
        let binding = VkDescriptorSetLayoutBinding {
            binding: 0,
            descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            descriptorCount: VIEWS as u32,
            stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
            pImmutableSamplers: std::ptr::null(),
        };
        let range = VkPushConstantRange {
            stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: size_of::<P>() as u32,
        };
        Ok(Self {
            kernels: super::compute::Kernels::new(ctx.push_layout(&[binding], &[range])?),
            constants: std::marker::PhantomData,
        })
    }

    fn pipeline(&self, slot: usize, shader: impl FnOnce() -> Vec<u32>) -> Result<VkPipeline, VkError> {
        self.kernels.get(slot, || {
            let name = if VIEWS == 1 { "a texture retiled" } else { "textures retiled, several levels" };
            (shader(), name)
        })
    }

    fn dispatch(
        &self,
        cmd: VkCommandBuffer,
        pipeline: VkPipeline,
        last: &mut VkPipeline,
        views: [VkImageView; VIEWS],
        pc: &P,
        [x, y, z]: [u32; 3],
    ) {
        let dev = &self.kernels.layout.ctx.dev;
        if pipeline != *last {
            unsafe { (dev.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline) };
            *last = pipeline;
        }
        let images = views.map(|view| VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            imageView: view,
            imageLayout: VK_IMAGE_LAYOUT_GENERAL,
        });
        let write = VkWriteDescriptorSet {
            sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            pNext: std::ptr::null(),
            dstSet: VK_NULL_HANDLE,
            dstBinding: 0,
            dstArrayElement: 0,
            descriptorCount: VIEWS as u32,
            descriptorType: VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            pImageInfo: images.as_ptr(),
            pBufferInfo: std::ptr::null(),
            pTexelBufferView: std::ptr::null(),
        };
        let layout = self.kernels.layout.raw;
        unsafe {
            self.kernels.layout.write(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, &[write]);
            (dev.cmd_push_constants)(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, size_of::<P>() as u32, std::ptr::from_ref(pc).cast());
            (dev.cmd_dispatch)(cmd, x, y, z);
        }
    }
}

pub struct GpuRetiler {
    ctx: &'static VkContext,
    single: Pass<RetilePushConstants, 1, 25>,
    multi: Pass<RetileMultiPushConstants, MULTI_MAX_MIPS, 5>,
    flips: Box<[OnceCell<VkBufferAlloc>]>,
}

impl GpuRetiler {
    pub fn new(ctx: &'static VkContext) -> Result<Self, VkError> {
        Ok(Self {
            ctx,
            single: Pass::new(ctx)?,
            multi: Pass::new(ctx)?,
            flips: (0..BlockPattern::COUNT).map(|_| OnceCell::new()).collect(),
        })
    }

    fn flips_address(&self, layout: &Layout) -> Result<u64, VkError> {
        let pattern = layout.block_pattern().ok_or_else(|| {
            VkError::Unsupported(format!("no retile pattern for {:?}", layout.desc.swizzle))
        })?;
        let buf = self.flips[pattern.slot()].get_or_try_init(|| {
            let table = split_flips(pattern.axes().as_flattened());
            let bytes = size_of_val(&table) as u64;
            let host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            let local = host | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            let buf = self
                .ctx
                .find_memory_type(u32::MAX, local, 0)
                .filter(|&kind| self.ctx.device_local_fits(kind, bytes))
                .and_then(|kind| {
                    self.ctx
                        .create_shared_buffer_in(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, local, true, 1u32 << kind)
                        .ok()
                        .filter(|b| !b.mapped.is_null())
                })
                .map_or_else(
                    || self.ctx.create_shared_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host, true),
                    Ok,
                )?;
            unsafe { std::ptr::copy_nonoverlapping(table.as_ptr().cast::<u8>(), buf.mapped, bytes as usize) };
            Ok::<_, VkError>(buf)
        })?;
        Ok(buf.device_address)
    }

    /// Precondition: `dst` subresource `(mip, base_layer..base_layer+layer_count)` must be
    /// in `VK_IMAGE_LAYOUT_GENERAL`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_retile(
        &self,
        cmd: VkCommandBuffer,
        src_va: u64,
        dst: &NativeImage,
        mip: u32,
        base_layer: u32,
        layer_count: u32,
        pitch_or_swizzle: RetileParams,
    ) -> Result<(), VkError> {
        self.record_retile_into(cmd, src_va, dst, mip, base_layer, mip, base_layer, layer_count, pitch_or_swizzle)
    }

    pub fn upload<'a>(
        &'a self,
        cmd: VkCommandBuffer,
        src_va: u64,
        dst: &'a NativeImage,
        layout: &'a Layout,
        last: &'a mut VkPipeline,
    ) -> RetileUpload<'a> {
        RetileUpload { retiler: self, cmd, src_va, dst, layout, last }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_retile_into(
        &self,
        cmd: VkCommandBuffer,
        src_va: u64,
        dst: &NativeImage,
        dst_mip: u32,
        dst_layer: u32,
        mip: u32,
        base_layer: u32,
        layer_count: u32,
        pitch_or_swizzle: RetileParams,
    ) -> Result<(), VkError> {
        if src_va == 0 {
            return Err(VkError::InvalidArgument("src_va must be non-zero".into()));
        }
        if layer_count == 0 {
            return Ok(());
        }
        let base_pc = match pitch_or_swizzle {
            RetileParams::Linear {
                row_pitch,
                slice_pitch,
            } => {
                let (width, height, _) = dst.mip_element_extent(dst_mip);
                RetilePushConstants {
                    src_va,
                    slice_size: slice_pitch,
                    width,
                    height,
                    pitch: row_pitch,
                    flags: FLAG_LINEAR,
                    ..Default::default()
                }
            }
            RetileParams::Swizzled {
                swizzle,
                pipes,
                pipe_bank_xor,
            } => {
                let dimension = match dst.desc.image_type {
                    VK_IMAGE_TYPE_1D => Dimension::Tex1d,
                    VK_IMAGE_TYPE_3D => Dimension::Tex3d,
                    _ => Dimension::Tex2d,
                };
                let desc = Desc {
                    dimension,
                    width: dst.desc.width,
                    height: if dimension == Dimension::Tex1d { 1 } else { dst.desc.height },
                    depth: if dimension == Dimension::Tex3d { dst.desc.depth } else { dst.desc.array_layers },
                    mips: dst.desc.mip_levels,
                    element_bytes: dst.format_info.element_bytes,
                    block: dst.format_info.block_dim,
                    samples: dst.desc.samples.max(1),
                    swizzle,
                };
                let layout = Layout::for_gpu(&desc, pipes, pipe_bank_xor).map_err(|e| {
                    VkError::InvalidArgument(format!("pengvin-formats layout failed: {e:?}"))
                })?;
                self.layout_pc(src_va, &layout, mip)?
            }
            RetileParams::Layout(layout) => {
                self.layout_pc(src_va, &layout, mip)?
            }
        };

        let mut last = VK_NULL_HANDLE;
        self.record_dispatches(cmd, dst, dst_mip, dst_layer, base_layer, layer_count, base_pc, &mut last)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_dispatches(
        &self,
        cmd: VkCommandBuffer,
        dst: &NativeImage,
        dst_mip: u32,
        dst_layer: u32,
        base_layer: u32,
        layer_count: u32,
        base_pc: RetilePushConstants,
        last: &mut VkPipeline,
    ) -> Result<(), VkError> {
        let elem = ElementSize::of(dst)?;
        visit_views(dst, dst_mip, dst_layer, layer_count, |view, dim, layer| {
            let slot = dim as usize * 5 + elem as usize;
            let pipeline = self.single.pipeline(slot, || generate_retile_spirv(dim, elem))?;
            let mut pc = base_pc;
            (pc.base_z, pc.dst_base_z, pc.depth) = match dim {
                RetileDim::D3 => (0, 0, dst.mip_element_extent(dst_mip).2),
                RetileDim::D1Array | RetileDim::D2Array => (base_layer, dst_layer, layer_count),
                RetileDim::D1 | RetileDim::D2 => (base_layer + layer, 0, 1),
            };
            let groups = if matches!(dim, RetileDim::D1 | RetileDim::D1Array) {
                [pc.width.div_ceil(64), 1, pc.depth]
            } else {
                [pc.width.div_ceil(32), pc.height.div_ceil(8), pc.depth]
            };
            self.single.dispatch(cmd, pipeline, last, [view], &pc, groups);
            Ok(())
        })
    }

    fn layout_pc(&self, src_va: u64, layout: &Layout, mip: u32) -> Result<RetilePushConstants, VkError> {
        let m = layout.mips.get(mip as usize).ok_or_else(|| {
            VkError::InvalidArgument(format!("mip {mip} out of range for layout"))
        })?;
        let mut pc = RetilePushConstants {
            src_va,
            slice_size: layout.slice_size,
            mip_offset: m.offset,
            width: m.width,
            height: m.height,
            ..Default::default()
        };
        if layout.desc.swizzle == Swizzle::LINEAR {
            pc.pitch = m.pitch * layout.desc.element_bytes;
            pc.flags = FLAG_LINEAR;
        } else {
            pc.flips_va = self.flips_address(layout)?;
            pc.block_log2 = layout.alignment.trailing_zeros();
            pc.block_w_log2 = layout.block[0].trailing_zeros();
            pc.block_h_log2 = layout.block[1].trailing_zeros();
            pc.block_d_log2 = layout.block[2].trailing_zeros();
            pc.xor_base = layout.block_xor();
            pc.pitch = m.pitch / layout.block[0];
            (pc.tail_x, pc.tail_y) = m.tail.map_or((0, 0), |t| (t.x, t.y));
        }
        Ok(pc)
    }
}

pub fn extract_flips_table(
    swizzle: Swizzle,
    thick: bool,
    element_bytes: u32,
    pipes: Pipes,
) -> Result<[u32; FLIPS_WORDS], VkError> {
    let desc = Desc {
        dimension: if thick { Dimension::Tex3d } else { Dimension::Tex2d },
        width: 1,
        height: 1,
        depth: 1,
        mips: 1,
        element_bytes,
        block: 1,
        samples: 1,
        swizzle,
    };
    let layout = Layout::for_gpu(&desc, pipes, 0).map_err(|e| {
        VkError::Unsupported(format!("cannot extract GFX10 flips for swizzle={swizzle:?} thick={thick} bpe={element_bytes}: {e:?}"))
    })?;
    if swizzle == Swizzle::LINEAR {
        return Ok(std::array::from_fn(|bit| if bit < COORD_BITS { (element_bytes << bit) & 255 } else { 0 }));
    }
    let pattern = layout.block_pattern().ok_or_else(|| VkError::Unsupported(format!("no retile pattern for {swizzle:?}")))?;
    Ok(std::array::from_fn(|i| u32::from(pattern.axes().as_flattened()[i])))
}

pub struct RetileUpload<'a> {
    retiler: &'a GpuRetiler,
    cmd: VkCommandBuffer,
    src_va: u64,
    dst: &'a NativeImage,
    layout: &'a Layout,
    last: &'a mut VkPipeline,
}

impl<'a> RetileUpload<'a> {
    pub fn level(
        &mut self,
        mip: u32,
        dst_mip: u32,
        layer: u32,
        layer_count: u32,
        used: &mut Vec<Arc<NativeImage>>,
    ) -> Result<(), VkError> {
        if self.src_va == 0 {
            return Err(VkError::InvalidArgument("src_va must be non-zero".into()));
        }
        if layer_count == 0 {
            return Ok(());
        }
        let cmd = self.cmd;
        let dst = self.dst;
        let ctx = self.retiler.ctx;
        let pc = self.retiler.layout_pc(self.src_va, self.layout, mip)?;
        if writes_directly(dst) {
            return self.retiler.record_dispatches(cmd, dst, dst_mip, layer, layer, layer_count, pc, self.last);
        }
        let unsupported = || VkError::Unsupported(format!("no staging retile for DXGI format {}", dst.desc.dxgi_format));
        let format = staging_format(dst.format_info.element_bytes).ok_or_else(unsupported)?;
        let three_d = dst.desc.image_type == VK_IMAGE_TYPE_3D;
        let (width, height, depth) = dst.mip_element_extent(dst_mip);
        let layers = if three_d { 1 } else { layer_count };
        let staging = Arc::new(NativeImage::create(
            ctx,
            super::image::NativeImageDesc {
                dxgi_format: format,
                image_type: dst.desc.image_type,
                width,
                height,
                depth,
                mip_levels: 1,
                array_layers: layers,
                samples: 1,
                usage: VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                flags: 0,
                is_cube: false,
                exclusive: true,
            },
        )?);
        used.push(staging.clone());
        cmd_transition_image(
            ctx, cmd, staging.image, VK_IMAGE_ASPECT_COLOR_BIT,
            staging.desc.initial_layout(staging.linear), VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
        );
        self.retiler.record_dispatches(cmd, &staging, 0, 0, layer, layer_count, pc, self.last)?;
        ctx.memory_barrier(cmd);
        let subresource = |aspect_mask, mip_level, base_array_layer| VkImageSubresourceLayers {
            aspectMask: aspect_mask,
            mipLevel: mip_level,
            baseArrayLayer: base_array_layer,
            layerCount: layers,
        };
        let region = VkImageCopy2::whole(
            subresource(VK_IMAGE_ASPECT_COLOR_BIT, 0, 0),
            subresource(dst.format_info.aspect_mask(), dst_mip, if three_d { 0 } else { layer }),
            [width, height, depth],
        );
        unsafe { ctx.copy_image(cmd, (staging.image, VK_IMAGE_LAYOUT_GENERAL), (dst.image, VK_IMAGE_LAYOUT_GENERAL), &[region]) };
        Ok(())
    }

    pub fn batch(&mut self, levels: impl IntoIterator<Item = Option<(u32, u32)>>) -> MultiBatch<'_, 'a> {
        let mut batch = MultiBatch {
            upload: self,
            levels: [(0, 0); MULTI_MAX_MIPS],
            mips: [RetileMultiMip::default(); MULTI_MAX_MIPS],
            len: 0,
        };
        let dst = batch.upload.dst;
        if writes_directly(dst) && dst.desc.image_type == VK_IMAGE_TYPE_2D && dst.desc.array_layers <= 1 {
            let mut end = 0;
            for pair in levels.into_iter().take(MULTI_MAX_MIPS) {
                let Some(pair) = pair else { break };
                let Some(mip) = RetileMultiMip::pack(batch.upload.layout, pair.0, end) else {
                    break;
                };
                batch.levels[batch.len] = pair;
                batch.mips[batch.len] = mip;
                end = mip.wg_end;
                batch.len += 1;
            }
            for mip in &mut batch.mips[batch.len..] {
                mip.wg_end = end;
            }
        }
        batch
    }
}

impl RetileMultiMip {
    fn pack(layout: &Layout, mip: u32, end: u32) -> Option<Self> {
        let m = layout.mips.get(mip as usize)?;
        let width = u16::try_from(m.width).ok()?;
        let height = u16::try_from(m.height).ok()?;
        let groups = m.width.div_ceil(8) * m.height.div_ceil(8);
        if groups == 0 || groups + end > MULTI_MAX_WGS {
            return None;
        }
        let (pitch, x, y) = if layout.desc.swizzle == Swizzle::LINEAR {
            (m.pitch.checked_mul(layout.desc.element_bytes)?, 0, 0)
        } else {
            let (x, y) = m.tail.map_or((0, 0), |t| (t.x, t.y));
            (m.pitch.checked_div(layout.block[0])?, x, y)
        };
        let pitch = u16::try_from(pitch).ok()?;
        let x = u8::try_from(x).ok()?;
        let y = u8::try_from(y).ok()?;
        Some(Self {
            mip_offset: m.offset.try_into().ok()?,
            width_height: u32::from(width) | u32::from(height) << 16,
            pitch_tail: u32::from(pitch) | u32::from(x) << 16 | u32::from(y) << 24,
            wg_end: groups + end,
        })
    }
}

pub struct MultiBatch<'batch, 'upload> {
    upload: &'batch mut RetileUpload<'upload>,
    levels: [(u32, u32); MULTI_MAX_MIPS],
    mips: [RetileMultiMip; MULTI_MAX_MIPS],
    len: usize,
}

impl MultiBatch<'_, '_> {
    pub fn levels(&self) -> &[(u32, u32)] {
        &self.levels[..self.len]
    }

    pub fn record(&mut self) -> Result<(), VkError> {
        let upload = &mut self.upload;
        if upload.src_va == 0 || self.len == 0 {
            return Err(VkError::InvalidArgument("missing multi-mip source or levels".into()));
        }
        let layout = upload.layout;
        let dst = upload.dst;
        let elem = ElementSize::of(dst)?;
        let pass = &upload.retiler.multi;
        let (flips_va, packed_meta) = if layout.desc.swizzle == Swizzle::LINEAR {
            (0, FLAG_LINEAR << 24)
        } else {
            let meta = layout.alignment.trailing_zeros()
                | (layout.block[0].trailing_zeros() << 8)
                | (layout.block[1].trailing_zeros() << 16);
            (upload.retiler.flips_address(layout)?, meta)
        };
        let pipeline = pass.pipeline(elem as usize, || generate_retile_multi_2d_spirv(elem))?;
        let first = dst.storage_view_for_retile(self.levels[0].1)?;
        let mut views = [first; MULTI_MAX_MIPS];
        for (view, &(_, mip)) in views.iter_mut().zip(&self.levels[..self.len]).skip(1) {
            *view = dst.storage_view_for_retile(mip)?;
        }
        let pc = RetileMultiPushConstants {
            src_va: upload.src_va,
            flips_va,
            xor_base: layout.block_xor(),
            packed_meta,
            mips: self.mips,
        };
        let groups = self.mips[MULTI_MAX_MIPS - 1].wg_end;
        pass.dispatch(upload.cmd, pipeline, upload.last, views, &pc, [groups, 1, 1]);
        Ok(())
    }
}

fn visit_views(
    dst: &NativeImage,
    mip: u32,
    layer: u32,
    count: u32,
    mut visit: impl FnMut(VkImageView, RetileDim, u32) -> Result<(), VkError>,
) -> Result<(), VkError> {
    let array = dst.desc.array_layers > 1;
    let single = if dst.desc.image_type == VK_IMAGE_TYPE_1D { RetileDim::D1 } else { RetileDim::D2 };
    if dst.desc.image_type == VK_IMAGE_TYPE_3D {
        return visit(dst.storage_view_for_retile(mip)?, RetileDim::D3, 0);
    }
    // One layer per view: NVIDIA 620.73.04 reports `blockTexelViewCompatibleMultipleLayers` yet writes to layers past the first land in layer 0's other levels.
    if array && dst.format_info.is_compressed {
        for i in 0..count {
            visit(dst.storage_view(mip, layer + i)?, single, i)?;
        }
        return Ok(());
    }
    let dim = match (array, single) {
        (true, RetileDim::D1) => RetileDim::D1Array,
        (true, _) => RetileDim::D2Array,
        _ => single,
    };
    visit(dst.storage_view_for_retile(mip)?, dim, 0)
}

pub fn make_retile_views(
    dst: &NativeImage,
    mip: u32,
    layer: u32,
    count: u32,
) -> Result<(), VkError> {
    visit_views(dst, mip, layer, count, |_, _, _| Ok(()))
}

pub fn writes_directly(image: &NativeImage) -> bool {
    image.effective_usage & VK_IMAGE_USAGE_STORAGE_BIT != 0
}

pub fn writes_staged(info: &super::image::FormatInfo) -> bool {
    !info.is_depth_stencil() && staging_format(info.element_bytes).is_some()
}

pub fn staging_format(element_bytes: u32) -> Option<u32> {
    Some(match element_bytes {
        1 => 62,
        2 => 57,
        4 => 42,
        8 => 17,
        16 => 3,
        _ => return None,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn cmd_transition_image(
    ctx: &VkContext,
    cmd: VkCommandBuffer,
    image: VkImage,
    aspect_mask: VkFlags,
    old_layout: VkImageLayout,
    new_layout: VkImageLayout,
    src_stage: VkFlags64,
    src_access: VkFlags64,
    dst_stage: VkFlags64,
    dst_access: VkFlags64,
) {
    let barrier = image_transition(
        image,
        aspect_mask,
        old_layout,
        new_layout,
        src_stage,
        src_access,
        dst_stage,
        dst_access,
    );
    cmd_image_barriers(ctx, cmd, &[barrier]);
}

#[allow(clippy::too_many_arguments)]
pub fn image_transition(
    image: VkImage,
    aspect_mask: VkFlags,
    old_layout: VkImageLayout,
    new_layout: VkImageLayout,
    src_stage: VkFlags64,
    src_access: VkFlags64,
    dst_stage: VkFlags64,
    dst_access: VkFlags64,
) -> VkImageMemoryBarrier2 {
    VkImageMemoryBarrier2::transition(
        image,
        VkImageSubresourceRange::whole(
            aspect_mask,
            VK_REMAINING_MIP_LEVELS,
            VK_REMAINING_ARRAY_LAYERS,
        ),
        (old_layout, src_stage, src_access),
        (new_layout, dst_stage, dst_access),
    )
}

pub fn cmd_image_barriers(
    ctx: &VkContext,
    cmd: VkCommandBuffer,
    barriers: &[VkImageMemoryBarrier2],
) {
    if barriers.is_empty() {
        return;
    }
    unsafe { ctx.barriers(cmd, &[], &[], barriers) };
}

const HALF_SIZE: usize = 1 << HALF_BITS;
const _: () = assert!(HALF_BITS * 2 == COORD_BITS);

fn split_flips(basis: &[u16]) -> [[u32; HALF_SIZE]; 6] {
    let mut table = [[0; HALF_SIZE]; 6];
    for (values, bits) in table.iter_mut().zip(basis.as_chunks::<HALF_BITS>().0) {
        for (i, &flip) in bits.iter().enumerate() {
            let at = 1 << i;
            for j in 0..at {
                values[at + j] = values[j] ^ u32::from(flip);
            }
        }
    }
    table
}
