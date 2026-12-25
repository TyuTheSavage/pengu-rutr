use super::fixtures::{Case, PASS, SCENE};
use pengvin_gpu::vk::harness::Runner;
use pengvin_gpu::vk::{NativeImage, NativeImageDesc, VkContext, cmd_transition_image, ffi::*};
use std::ptr::null;

pub struct Input {
    ctx: &'static VkContext,
    image: NativeImage,
    view: VkImageView,
}
impl Drop for Input {
    fn drop(&mut self) {
        if self.view != VK_NULL_HANDLE {
            unsafe { (self.ctx.dev.destroy_image_view)(self.ctx.device, self.view, null()) };
        }
    }
}
impl Input {
    pub fn new(
        ctx: &'static VkContext,
        dxgi: u32,
        width: u32,
        height: u32,
        data: &[u8],
        green: bool,
        requested_mip: u32,
    ) -> Self {
        let ds = matches!(dxgi, 21 | 22);
        let mip = if ds { 0 } else { requested_mip };
        let desc = if ds {
            NativeImageDesc::depth_stencil(20, width, height)
        } else {
            NativeImageDesc::tex2d(dxgi, width << mip, height << mip, mip + 1)
        };
        let image = NativeImage::create(ctx, desc).unwrap();
        let aspect = match dxgi {
            21 => VK_IMAGE_ASPECT_DEPTH_BIT,
            22 => VK_IMAGE_ASPECT_STENCIL_BIT,
            _ => VK_IMAGE_ASPECT_COLOR_BIT,
        };
        let size = if dxgi == 22 {
            1
        } else {
            image.format_info.element_bytes as usize
        };
        assert_eq!(data.len(), size * width as usize * height as usize);
        let buf = ctx
            .create_buffer(
                data.len().max(64) as u64,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                false,
            )
            .unwrap();
        // SAFETY: the coherent allocation holds the whole plane and is idle until submission.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), buf.mapped, data.len()) };
        ctx.submit_one_shot(ctx.compute_queue(), |cmd| {
            cmd_transition_image(
                ctx,
                cmd,
                image.image,
                image.format_info.aspect_mask(),
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_2_NONE,
                VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT,
            );
            let region = VkBufferImageCopy2::packed(
                0,
                VkImageSubresourceLayers::single(aspect, mip, 0),
                [width, height, 1],
            );
            unsafe { ctx.buffer_to_image(cmd, buf.buffer, (image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL), &[region]) };
            cmd_transition_image(
                ctx,
                cmd,
                image.image,
                image.format_info.aspect_mask(),
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
            );
            Ok(())
        })
        .unwrap();
        // Depth and stencil use different aspects of D32S8. Keep the
        // integer green swizzle for both stencil and R8_UINT mask.
        let view = if green || ds || mip > 0 {
            let r = VK_COMPONENT_SWIZZLE_R;
            let z = VK_COMPONENT_SWIZZLE_ZERO;
            let components = if mip > 0 && !green {
                let identity = VK_COMPONENT_SWIZZLE_IDENTITY;
                VkComponentMapping {
                    r: identity,
                    g: identity,
                    b: identity,
                    a: identity,
                }
            } else if green {
                VkComponentMapping {
                    r: z,
                    g: r,
                    b: z,
                    a: VK_COMPONENT_SWIZZLE_ONE,
                }
            } else {
                VkComponentMapping {
                    r,
                    g: z,
                    b: z,
                    a: VK_COMPONENT_SWIZZLE_ONE,
                }
            };
            let range = VkImageSubresourceRange {
                aspectMask: aspect,
                baseMipLevel: mip,
                levelCount: 1,
                baseArrayLayer: 0,
                layerCount: 1,
            };
            image
                .create_custom_view(
                    VK_IMAGE_VIEW_TYPE_2D,
                    image.format_info.vk_format,
                    components,
                    range,
                )
                .unwrap()
        } else {
            VK_NULL_HANDLE
        };
        Self { ctx, image, view }
    }
    pub fn view(&self) -> VkImageView {
        if self.view != VK_NULL_HANDLE {
            self.view
        } else {
            self.image.default_view
        }
    }
    pub fn descriptor(&self) -> [u32; 8] {
        let host = self.ctx.sampled_image_tsharp(self.view(), VK_IMAGE_LAYOUT_GENERAL);
        let m = self.image.desc.mip_levels - 1;
        if self.ctx.host().shader_target().unwrap().gfx == pengvin_shader::HostGfx::Gfx12 {
            assert_eq!(host[1] >> 25 & 31, m);
            assert_eq!(host[3] >> 15 & 31, m);
        } else {
            assert_eq!(host[3] >> 12 & 15, m);
            assert_eq!(host[3] >> 16 & 15, m);
        }
        host
    }
}

pub fn incident_mips(r: &Runner) -> NativeImage {
    let mut texels = Vec::new();
    for mip in 0..5 {
        let width = 32usize >> mip;
        // RGB9E5: R=1 at mip one; every other level is black.
        let value = if mip == 1 { 0x80000100u32 } else { 0 };
        for _ in 0..width * width {
            texels.extend_from_slice(&value.to_le_bytes());
        }
    }
    let image = r
        .texture(NativeImageDesc::tex2d(67, 32, 32, 5), &texels)
        .unwrap();
    let ctx = r.context();
    ctx.submit_one_shot(ctx.compute_queue(), |cmd| {
        cmd_transition_image(
            ctx,
            cmd,
            image.image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
        );
        Ok(())
    })
    .unwrap();
    image
}

// Descriptor offsets and DXGI view formats.
const READS: [(u32, u32); 20] = [
    (0x700, 62),
    (0x740, 22),
    (0x820, 34),
    (0xa00, 2),
    (0xac0, 21),
    (0x20, 54),
    (0x40, 28),
    (0x60, 26),
    (0x80, 62),
    (0xa0, 67),
    (0xc0, 62),
    (0xe0, 34),
    (0x100, 62),
    (0x120, 67),
    (0x140, 57),
    (0x160, 26),
    (0x180, 57),
    (0x1a0, 67),
    (0x1c0, 49),
    (0x1e0, 67),
];
const WRITES: [(u32, u32); 11] = [
    (0x200, 54),
    (0x220, 62),
    (0x240, 49),
    (0x260, 42),
    (0x280, 42),
    (0x2a0, 42),
    (0x2c0, 42),
    (0x2e0, 42),
    (0x300, 26),
    (0x320, 42),
    (0x340, 57),
];
pub trait Bind {
    fn read(&mut self, input: &Input, dxgi: u32) -> [u32; 8];
    fn written(&mut self, ctx: &'static VkContext, image: &NativeImage, dxgi: u32) -> [u32; 8];
}
#[derive(Clone)]
pub struct Host;
impl Bind for Host {
    fn read(&mut self, input: &Input, _: u32) -> [u32; 8] {
        input.descriptor()
    }
    fn written(&mut self, ctx: &'static VkContext, image: &NativeImage, _: u32) -> [u32; 8] {
        ctx.storage_image_tsharp(image.default_view, VK_IMAGE_LAYOUT_GENERAL)
    }
}
pub fn inputs(r: &Runner, c: Case, d: &mut [u32], mip: u32, bind: &mut impl Bind) -> Vec<Input> {
    let ctx = r.context();
    let mut images = vec![];
    for (off, fmt) in READS {
        let (w, h) = c.dimensions(off);
        let pixels = c.data(off, fmt);
        let image = Input::new(ctx, fmt, w, h, &pixels, matches!(off, 0x740 | 0x100), mip);
        let base = if off >= 0x700 { SCENE } else { PASS };
        let desc = bind.read(&image, fmt);
        let loc = (base + off as usize) / 4;
        d[loc..loc + 8].copy_from_slice(&desc);
        images.push(image);
    }
    images
}
pub struct Out {
    pub img: NativeImage,
    pub off: u32,
    pub bytes: usize,
    pub fill: u8,
}
pub fn outputs(r: &Runner, c: Case, d: &mut [u32], guard: bool, bind: &mut impl Bind) -> Vec<Out> {
    let ctx = r.context();
    let mut images = vec![];
    for (off, mut fmt) in WRITES {
        let loc = (PASS + off as usize) / 4;
        // Three pairs refer to the same storage in the measured pass.
        // Leave them separate in the unpacked and extra sentinel cases.
        let key = if c.alias {
            match off {
                0x2a0 => 0x280,
                0x2e0 => 0x2c0,
                0x320 => 0x260,
                _ => off,
            }
        } else {
            off
        };
        if key != off {
            let src = (PASS + key as usize) / 4;
            d.copy_within(src..src + 8, loc);
            continue;
        }
        if !c.alias && matches!(off, 0x2a0 | 0x2c0 | 0x320) {
            fmt = 26;
        }
        let (w, h) = c.dimensions(off);
        let (ww, hh) = if guard { (w + 3, h + 2) } else { (w, h) };
        let mut desc = NativeImageDesc::tex2d(fmt, ww, hh, 1);
        desc.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
        let bytes = match fmt {
            62 => 1,
            54 | 49 | 57 => 2,
            _ => 4,
        };
        let fill = 0x80 + (off / 32) as u8;
        let img = r
            .written(desc, &vec![fill; ww as usize * hh as usize * bytes])
            .unwrap();
        let desc = bind.written(ctx, &img, fmt);
        d[loc..][..8].copy_from_slice(&desc);
        images.push(Out {
            img,
            off,
            bytes,
            fill,
        });
    }
    images
}
