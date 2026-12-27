use super::*;
use crate::vk::VkContext;

pub use crate::upscaler::{offer_xess as offer, request_xess as request};

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct View {
    pub view: VkImageView,
    pub image: VkImage,
    pub range: VkImageSubresourceRange,
    pub format: VkFormat,
    pub width: u32,
    pub height: u32,
}

impl View {
    fn of(img: &NativeImage, usage: u32) -> Result<Self, String> {
        let d = &img.desc;
        if d.mip_levels != 1
            || d.array_layers != 1
            || d.samples != 1
            || img.effective_usage & usage == 0
        {
            return Err(format!("incompatible XeSS image: {d:?}"));
        }
        let view = if usage & VK_IMAGE_USAGE_STORAGE_BIT != 0 {
            img.typed_storage_view()
                .map_err(|e| format!("incompatible XeSS storage image: {e:?}"))?
        } else {
            if img.default_view == 0 {
                return Err(format!("incompatible XeSS image: {d:?}"));
            }
            img.default_view
        };
        Ok(Self {
            view,
            image: img.image,
            range: VkImageSubresourceRange::whole(
                if img.depth_view.is_some() {
                    VK_IMAGE_ASPECT_DEPTH_BIT
                } else {
                    VK_IMAGE_ASPECT_COLOR_BIT
                },
                1,
                1,
            ),
            format: img.format_info.vk_format,
            width: d.width,
            height: d.height,
        })
    }
}

fn transition(
    ctx: &VkContext,
    cmd: VkCommandBuffer,
    inputs: &[View; 3],
    from: VkImageLayout,
    to: VkImageLayout,
) {
    let barriers = inputs.map(|input| {
        let mut range = input.range;
        if input.format == VK_D32_SFLOAT_S8_UINT {
            range.aspectMask |= VK_IMAGE_ASPECT_STENCIL_BIT;
        }
        VkImageMemoryBarrier2::transition(
            input.image,
            range,
            (from, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT),
            (to, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT),
        )
    });
    unsafe { ctx.barriers(cmd, &[], &[], &barriers) };
}

pub fn record(
    list: *const c_void,
    [color, motion, depth, output]: [*const c_void; 4],
    exposure: *const c_void,
    run: impl FnOnce(VkCommandBuffer, [View; 3], View) -> Result<(), String>,
    prepare: impl FnOnce(VkCommandBuffer, &Image, &Image),
) -> Result<(), String> {
    let ctx = backend::get().ok_or("no Vulkan backend")?.ctx;
    let (_, c, color) = texture(color)?;
    let (_, m, motion) = texture(motion)?;
    let (_, z, depth) = texture(depth)?;
    if c.format != VK_R16G16B16A16_SFLOAT
        || m.format != VK_R16G16_SFLOAT
        || !matches!(
            z.format,
            VK_D32_SFLOAT_S8_UINT | VK_D32_SFLOAT | VK_R32_SFLOAT
        )
    {
        return Err(format!(
            "unsupported XeSS formats: {}, {}, {}",
            c.format, m.format, z.format
        ));
    }
    let exposure = (!exposure.is_null()).then(|| texture(exposure)).transpose()?.map(|(_, _, image)| image);
    let lights = steady::Lights::of(&color, exposure.as_ref(), false);
    let color = lights.as_ref().map_or(color, |lights| lights.steadied.clone());
    let inputs = [
        View::of(&color, VK_IMAGE_USAGE_SAMPLED_BIT)?,
        View::of(&motion, VK_IMAGE_USAGE_SAMPLED_BIT)?,
        View::of(&depth, VK_IMAGE_USAGE_SAMPLED_BIT)?,
    ];
    let (address, dest, destination) = texture(output)?;
    let out = if dest.format == VK_R16G16B16A16_SFLOAT {
        destination.clone()
    } else {
        own_image(
            dest.width,
            dest.height,
            DXGI_R16G16B16A16_FLOAT,
            "XeSS output",
        )
        .ok_or("cannot allocate XeSS output")?
    };
    let packed = (dest.format == VK_E5B9G9R9_UFLOAT)
        .then(|| {
            e5b9::Packed::new(&destination)
        })
        .transpose()?;
    let target = View::of(&out, VK_IMAGE_USAGE_STORAGE_BIT)?;
    let provider = crate::upscaler::Provider::Xess as u32;
    list::record_foreign(list.cast::<crate::object::Object>() as This, *b"UPSC", provider, |cmd| {
        if let Some(lights) = &lights {
            lights.record(cmd)?;
        }
        sync::hold(cmd, (color, motion, depth, destination, out.clone()));
        transition(
            ctx,
            cmd,
            &inputs,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        );
        let result = run(cmd, inputs, target);
        transition(
            ctx,
            cmd,
            &inputs,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL,
        );
        result?;
        if out.image != dest.image {
            match &packed {
                Some(packed) => e5b9::record(cmd, &out, packed)?,
                None => blit(cmd, &handle(&out), &dest),
            }
        }
        let usage = match z.format {
            VK_D32_SFLOAT_S8_UINT => FFX_USAGE_DEPTHTARGET | FFX_USAGE_STENCILTARGET,
            VK_D32_SFLOAT => FFX_USAGE_DEPTHTARGET,
            _ => 0,
        };
        prepare(
            cmd,
            &image(&z, FFX_R32_FLOAT, usage),
            &image(&m, FFX_R16G16_FLOAT, 0),
        );
        textures::clear_dirty(address, dest.image);
        upscaler_dispatched(true);
        Ok(())
    })
    .ok_or("XeSS: no recording command buffer")?
}
