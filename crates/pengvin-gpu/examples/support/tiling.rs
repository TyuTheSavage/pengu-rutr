use pengvin_formats::texture::{Desc, Dimension, Layout, Pipes, Swizzle};
use pengvin_gpu::vk::VkContext;
use pengvin_gpu::vk::ffi::*;
use pengvin_gpu::vk::image::{NativeImage, NativeImageDesc, dxgi_format_info};

pub type Subresource = (u32, u32, Vec<u8>);

pub fn pattern(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut out = vec![0u8; len];
    for chunk in out.chunks_mut(8) {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let v = state.wrapping_mul(0x2545_f491_4f6c_dd1d).to_le_bytes();
        chunk.copy_from_slice(&v[..chunk.len()]);
    }
    out
}

pub fn layout(image: &NativeImageDesc, swizzle: Swizzle, pipes: Pipes, xor: u32) -> Result<(Layout, usize), String> {
    let f = dxgi_format_info(image.dxgi_format).ok_or("no such format")?;
    let three_d = image.image_type == VK_IMAGE_TYPE_3D;
    let desc = Desc {
        dimension: match image.image_type {
            VK_IMAGE_TYPE_1D => Dimension::Tex1d,
            VK_IMAGE_TYPE_3D => Dimension::Tex3d,
            _ => Dimension::Tex2d,
        },
        width: image.width,
        height: image.height,
        depth: if three_d { image.depth } else { image.array_layers },
        mips: image.mip_levels,
        element_bytes: f.element_bytes,
        block: f.block_dim,
        samples: 1,
        swizzle,
    };
    let layout = Layout::for_gpu(&desc, pipes, xor).map_err(|e| format!("the console does not lay it out: {e:?}"))?;
    Ok((layout, f.element_bytes as usize))
}

pub fn tile(layout: &Layout, element: usize, layers: u32, seed: impl Fn(u32, u32) -> u64) -> Result<(Vec<u8>, Vec<Subresource>), String> {
    let mut tiled = vec![0u8; layout.size as usize];
    let mut linear = Vec::new();
    for mip in 0..layout.desc.mips {
        let m = &layout.mips[mip as usize];
        let row = m.width as usize * element;
        let rows = row * m.height as usize;
        for layer in 0..layers {
            let bytes = pattern(rows * m.depth as usize, seed(mip, layer));
            layout
                .tile(&mut tiled, mip, layer, &bytes, row, rows)
                .map_err(|e| format!("the CPU does not tile mip {mip} layer {layer}: {e:?}"))?;
            linear.push((mip, layer, bytes));
        }
    }
    Ok((tiled, linear))
}

pub fn read_back(
    ctx: &VkContext,
    image: &NativeImage,
    parts: &[Subresource],
    prepare: impl FnOnce(VkCommandBuffer),
) -> Result<Vec<u8>, String> {
    let total: usize = parts.iter().map(|p| p.2.len()).sum();
    let host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    let back = ctx
        .create_buffer(total.max(16) as u64, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host, false)
        .map_err(|e| format!("{e}"))?;
    let three_d = image.desc.image_type == VK_IMAGE_TYPE_3D;
    let mut at = 0u64;
    let regions: Vec<VkBufferImageCopy2> = parts
        .iter()
        .map(|(mip, layer, bytes)| {
            let (width, height, depth) = image.mip_extent(*mip);
            let region = VkBufferImageCopy2::packed(
                at,
                VkImageSubresourceLayers::single(
                    VK_IMAGE_ASPECT_COLOR_BIT,
                    *mip,
                    if three_d { 0 } else { *layer },
                ),
                [width, height, depth],
            );
            at += bytes.len() as u64;
            region
        })
        .collect();
    let copied = ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
        prepare(cmd);
        unsafe { ctx.image_to_buffer(cmd, (image.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL), back.buffer, &regions) };
        Ok(())
    });
    copied
        .map(|()| unsafe { std::slice::from_raw_parts(back.mapped, total) }.to_vec())
        .map_err(|e| format!("the image does not read back: {e}"))
}
