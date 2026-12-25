use pengvin_formats::texture::{Desc, Dimension, Layout, Pipes, Swizzle};

use super::context::VkContext;
use super::ffi::*;
use super::image::{NativeImage, NativeImageDesc, dxgi_format_info};
use super::retile::{
    GpuRetiler, MULTI_MAX_MIPS, RetileParams, cmd_transition_image,
    };

fn fill_pattern(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = vec![0u8; len];
    for chunk in out.chunks_mut(8) {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        let v = state.wrapping_mul(0x2545_F491_4F6C_DD1D).to_le_bytes();
        chunk.copy_from_slice(&v[..chunk.len()]);
    }
    out
}

#[test]
#[ignore = "hardware: RADV with identity memory, CPU-visible VRAM and a separate compute family"]
fn pager_upload_changes_only_the_gpu_copy_across_queues_until_the_redirect_is_restored() {
    use super::arena::tests::{copy, for_a_copy, for_the_cpu, read};
    use crate::um;
    const BLOCK: usize = 2 << 20;

    let ctx = VkContext::global().unwrap();
    let graphics = ctx.graphics_queue();
    let compute = ctx.compute_queue();
    assert_ne!(graphics.family(), compute.family(), "the two queues must cross families");
    let at = um::own(BLOCK, false, um::Origin::Ours).expect("a CPU window");
    let len = BLOCK as u64;
    let identity = um::identity_buffer_at(at as u64, len).unwrap();
    let host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    let upload = ctx.create_shared_buffer(len, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host, false).unwrap();
    let readback = ctx.create_shared_buffer(len, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host, false).unwrap();
    let original = fill_pattern(BLOCK, 1);
    // SAFETY: this test owns both mappings for the complete block.
    unsafe { std::ptr::copy_nonoverlapping(original.as_ptr(), at as *mut u8, BLOCK) };
    let (memory, _) = um::pager_memory(BLOCK, um::PagerRequest::Prefetch).expect("a pager block");
    let buffer = um::keep_cpu_buffer(memory, len, VK_BUFFER_USAGE_TRANSFER_DST_BIT).unwrap();
    assert!(um::map_gpu_only_keep_cpu(memory, 0, BLOCK, at));
    for (queue, seed) in [(compute, 2), (graphics, 3), (compute, 4)] {
        let expected = fill_pattern(BLOCK, seed);
        // SAFETY: the previous one-shot submission has completed.
        unsafe { std::ptr::copy_nonoverlapping(expected.as_ptr(), upload.mapped, BLOCK) };
        ctx.submit_one_shot(queue, |cmd| {
            copy(ctx, cmd, (upload.buffer, 0), (buffer, 0), len);
            for_a_copy(ctx, cmd);
            copy(ctx, cmd, identity, (readback.buffer, 0), len);
            for_the_cpu(ctx, cmd);
            Ok(())
        })
        .unwrap();
        assert!(read(&readback, len) == expected, "GPU sees its new upload on family {}", queue.family());
        // SAFETY: redirecting the GPU leaves the CPU window mapped.
        let cpu = unsafe { std::slice::from_raw_parts(at as *const u8, BLOCK) };
        assert!(cpu == original, "CPU mapping must stay intact");
    }
    assert!(um::restore_gpu_identity(at, BLOCK));
    um::destroy_keep_cpu_buffer(buffer);
    um::free_card_memory_for_keep_cpu(memory);
    ctx.submit_one_shot(graphics, |cmd| {
        copy(ctx, cmd, identity, (readback.buffer, 0), len);
        for_the_cpu(ctx, cmd);
        Ok(())
    })
    .unwrap();
    assert!(read(&readback, len) == original, "GPU sees the CPU's bytes again");
    um::disown(at);
}

fn verify_gpu_retile_bit_exact(
    ctx: &'static VkContext,
    retiler: &GpuRetiler,
    img_desc: NativeImageDesc,
    swizzle: Swizzle,
    pipes: Pipes,
    pipe_bank_xor: u32,
    seed: u64,
) {
    let fmt = dxgi_format_info(img_desc.dxgi_format).expect("valid DXGI format");
    let vf_dim = match img_desc.image_type {
        VK_IMAGE_TYPE_1D => Dimension::Tex1d,
        VK_IMAGE_TYPE_3D => Dimension::Tex3d,
        _ => Dimension::Tex2d,
    };
    let is_3d = img_desc.image_type == VK_IMAGE_TYPE_3D;
    let vf_desc = Desc {
        dimension: vf_dim,
        width: img_desc.width,
        height: if img_desc.image_type == VK_IMAGE_TYPE_1D {
            1
        } else {
            img_desc.height
        },
        depth: if is_3d {
            img_desc.depth
        } else {
            img_desc.array_layers
        },
        mips: img_desc.mip_levels,
        element_bytes: fmt.element_bytes,
        block: fmt.block_dim,
        samples: 1,
        swizzle,
    };
    let layout = Layout::for_gpu(&vf_desc, pipes, pipe_bank_xor).expect("pengvin-formats Layout");

    let mut tiled_cpu = vec![0u8; layout.size as usize];
    let layers = if is_3d { 1 } else { img_desc.array_layers };
    let mut expected: Vec<(u32, u32, Vec<u8>)> = Vec::new();

    for mip in 0..img_desc.mip_levels {
        let m = &layout.mips[mip as usize];
        let row_bytes = m.width as usize * fmt.element_bytes as usize;
        let slice_bytes = row_bytes * m.height as usize;
        let sub_depth = m.depth as usize;
        for layer in 0..layers {
            let linear = fill_pattern(
                slice_bytes * sub_depth,
                seed ^ ((mip as u64) << 32) ^ ((layer as u64) << 16) ^ (swizzle.0 as u64),
            );
            layout
                .tile(&mut tiled_cpu, mip, layer, &linear, row_bytes, slice_bytes)
                .expect("pengvin-formats tile");

            let mut roundtrip = vec![0u8; linear.len()];
            layout
                .detile(&tiled_cpu, mip, layer, &mut roundtrip, row_bytes, slice_bytes)
                .expect("pengvin-formats detile");
            assert_eq!(roundtrip, linear, "pengvin-formats tile/detile sanity");

            expected.push((mip, layer, linear));
        }
    }

    let src_buf = ctx
        .create_buffer(
            tiled_cpu.len().max(16) as u64,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            true,
        )
        .expect("create src BDA buffer");
    unsafe {
        std::ptr::copy_nonoverlapping(tiled_cpu.as_ptr(), src_buf.mapped, tiled_cpu.len());
    }

    let dst_img = NativeImage::create(ctx, img_desc).expect("create NativeImage");
    let max_readback: usize = expected.iter().map(|(_, _, v)| v.len()).max().unwrap_or(16);
    let readback_buf = ctx
        .create_buffer(
            max_readback.max(16) as u64,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            false,
        )
        .expect("create readback buffer");

    ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
        cmd_transition_image(
            ctx,
            cmd,
            dst_img.image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_NONE,
            VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        );

        for mip in 0..img_desc.mip_levels {
            retiler.record_retile(
                cmd,
                src_buf.device_address,
                &dst_img,
                mip,
                0,
                layers,
                RetileParams::Swizzled { swizzle, pipes, pipe_bank_xor },
            )?;
        }

        cmd_transition_image(
            ctx,
            cmd,
            dst_img.image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COPY_BIT,
            VK_ACCESS_2_TRANSFER_READ_BIT,
        );
        Ok(())
    })
    .expect("execute GpuRetiler on GPU");

    for (mip, layer, exp) in &expected {
        let (tw, th, td) = dst_img.mip_extent(*mip);
        ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
            let region = VkBufferImageCopy2::packed(
                0,
                VkImageSubresourceLayers::single(
                    VK_IMAGE_ASPECT_COLOR_BIT,
                    *mip,
                    if is_3d { 0 } else { *layer },
                ),
                [tw, th, td],
            );
            unsafe { ctx.image_to_buffer(cmd, (dst_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL), readback_buf.buffer, &[region]) };
            Ok(())
        })
        .expect("copy image to readback buffer");

        let got = unsafe { std::slice::from_raw_parts(readback_buf.mapped, exp.len()) };
        if got != exp.as_slice() {
            let first_diff = got
                .iter()
                .zip(exp.iter())
                .position(|(a, b)| a != b)
                .unwrap();
            panic!(
                "BIT MISMATCH for dxgi={} swizzle={:?} xor={:#x} mip={} layer={} at byte {}: got {:#04x}, expected {:#04x}",
                img_desc.dxgi_format,
                swizzle,
                pipe_bank_xor,
                mip,
                layer,
                first_diff,
                got[first_diff],
                exp[first_diff]
            );
        }
    }

}

#[test]
fn gpu_retile_multi_mip_2d_bit_exact() {
    let ctx = VkContext::global().expect("VkContext::global");
    let retiler = GpuRetiler::new(ctx).expect("GpuRetiler::new");

    let cases = [
        (61u32, 128u32, 128u32, 8u32, Swizzle::SW_64KB_S, 0x15u32, 101u64),
        (56u32, 128, 128, 8, Swizzle::SW_64KB_D, 0x2Au32, 202),
        (28u32, 128, 128, 8, Swizzle::SW_64KB_R_X, 0x3Bu32, 303),
        (71u32, 256, 256, 8, Swizzle::SW_64KB_S, 0x0Cu32, 404),
        (98u32, 256, 256, 8, Swizzle::SW_64KB_R_X, 0x1Fu32, 505),
        (28u32, 64, 64, 7, Swizzle::LINEAR, 0, 606),
    ];

    for (dxgi, w, h, mips, swizzle, xor, seed) in cases {
        let img_desc = NativeImageDesc::tex2d(dxgi, w, h, mips);
        let fmt = dxgi_format_info(dxgi).expect("valid dxgi");
        let vf_desc = Desc {
            dimension: Dimension::Tex2d,
            width: w,
            height: h,
            depth: 1,
            mips,
            element_bytes: fmt.element_bytes,
            block: fmt.block_dim,
            samples: 1,
            swizzle,
        };
        let layout = Layout::for_gpu(&vf_desc, Pipes::SERIES_X, xor).expect("Layout::for_gpu");
        let mut tiled_cpu = vec![0u8; layout.size as usize];
        let mut expected = Vec::new();
        for mip in 0..mips {
            let m = &layout.mips[mip as usize];
            let row_bytes = m.width as usize * fmt.element_bytes as usize;
            let slice_bytes = row_bytes * m.height as usize;
            let linear = fill_pattern(slice_bytes, seed ^ ((mip as u64) << 32));
            layout
                .tile(&mut tiled_cpu, mip, 0, &linear, row_bytes, slice_bytes)
                .expect("tile");
            expected.push((mip, linear));
        }

        let src_buf = ctx
            .create_buffer(
                tiled_cpu.len().max(16) as u64,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                true,
            )
            .expect("create src");
        unsafe {
            std::ptr::copy_nonoverlapping(tiled_cpu.as_ptr(), src_buf.mapped, tiled_cpu.len());
        }
        let dst_img = NativeImage::create(ctx, img_desc).expect("create image");
        let max_rb = expected.iter().map(|(_, v)| v.len()).max().unwrap_or(16);
        let readback_buf = ctx
            .create_buffer(
                max_rb.max(16) as u64,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                false,
            )
            .expect("create rb");

        let all_mips: Vec<(u32, u32)> = (0..mips).map(|mip| (mip, mip)).collect();
        ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
            cmd_transition_image(
                ctx,
                cmd,
                dst_img.image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                0,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            );
            let mut last_pipe = VK_NULL_HANDLE;
            let mut upload = retiler.upload(cmd, src_buf.device_address, &dst_img, &layout, &mut last_pipe);
            for chunk in all_mips.chunks(MULTI_MAX_MIPS) {
                upload.batch(chunk.iter().copied().map(Some)).record()?;
            }
            cmd_transition_image(
                ctx,
                cmd,
                dst_img.image,
                VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_LAYOUT_GENERAL,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COPY_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT,
            );
            Ok(())
        })
        .expect("multi-mip retile submit");

        for (mip, exp) in &expected {
            let tw = (w >> mip).max(1);
            let th = (h >> mip).max(1);
            ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
                let region = VkBufferImageCopy2::packed(
                    0,
                    VkImageSubresourceLayers::single(VK_IMAGE_ASPECT_COLOR_BIT, *mip, 0),
                    [tw, th, 1],
                );
                unsafe { ctx.image_to_buffer(cmd, (dst_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL), readback_buf.buffer, &[region]) };
                Ok(())
            })
            .expect("readback");
            let got = unsafe { std::slice::from_raw_parts(readback_buf.mapped, exp.len()) };
            assert_eq!(
                got,
                exp.as_slice(),
                "multi-mip bit mismatch for dxgi={dxgi} swizzle={swizzle:?} xor={xor:#x} mip={mip}"
            );
        }

    }
}

#[test]
fn gpu_retiler_is_bit_exact_across_formats_swizzles_and_dimensions() {
    let ctx = VkContext::global().expect("VkContext::global");
    let retiler = GpuRetiler::new(ctx).expect("GpuRetiler::new");

    let every_swizzle = |desc: NativeImageDesc, xor: u32, seed: u64| {
        [
            (Swizzle::LINEAR, 0),
            (Swizzle::SW_64KB_S, 0),
            (Swizzle::SW_64KB_D, 0),
            (Swizzle::SW_64KB_R_X, 0),
            (Swizzle::SW_64KB_R_X, xor),
        ]
        .map(|(swizzle, xor)| (desc, swizzle, xor, seed))
    };
    let tex1d = NativeImageDesc {
        dxgi_format: 28,
        image_type: VK_IMAGE_TYPE_1D,
        width: 193,
        height: 1,
        depth: 1,
        mip_levels: 4,
        array_layers: 1,
        samples: VK_SAMPLE_COUNT_1_BIT,
        usage: VK_IMAGE_USAGE_SAMPLED_BIT
            | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
            | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        flags: 0,
        is_cube: false,
        exclusive: false,
    };

    let mut cases = Vec::new();
    cases.extend(every_swizzle(NativeImageDesc::tex2d(28, 137, 91, 8), 0x15, 0xA11CE));
    cases.extend(every_swizzle(NativeImageDesc::tex2d(71, 256, 192, 6), 0x0B, 0xBC10));
    for dxgi in [98u32, 99] {
        cases.extend(every_swizzle(NativeImageDesc::tex2d(dxgi, 260, 140, 6), 0x1D, 0xBC70));
    }
    for dxgi in [61u32, 54, 10, 2] {
        let desc = NativeImageDesc::tex2d(dxgi, 96, 72, 5);
        cases.push((desc, Swizzle::SW_64KB_S, 0, 0xE1E0 + u64::from(dxgi)));
        cases.push((desc, Swizzle::SW_64KB_R_X, 0x09, 0xE2E0 + u64::from(dxgi)));
    }
    cases.push((NativeImageDesc::tex2d_array(98, 128, 128, 4, 4), Swizzle::SW_64KB_R_X, 0x07, 0xA88A));
    cases.push((NativeImageDesc::tex3d(28, 48, 36, 20, 4), Swizzle::SW_64KB_S, 0, 0x3D3D));
    cases.push((tex1d, Swizzle::LINEAR, 0, 0x1D1D));

    for (desc, swizzle, xor, seed) in cases {
        verify_gpu_retile_bit_exact(ctx, &retiler, desc, swizzle, Pipes::SERIES_X, xor, seed);
    }
}

#[test]
#[ignore = "hardware: RADV with the private shadow-pair entry"]
fn shadow_pair_exposes_every_depth_texel_as_color_and_back() {
    let ctx = VkContext::global().unwrap();
    let host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    let general = VK_IMAGE_LAYOUT_GENERAL;
    for (width, height, layers) in [
        (128, 128, 6),
        (256, 256, 6),
        (768, 768, 6),
        (513, 333, 2),
        (256, 256, 3),
        (512, 512, 3),
        (1024, 1024, 3),
        (512, 512, 1),
        (1024, 1024, 1),
        (2048, 2048, 1),
    ] {
        let descs = [55, 56].map(|format| {
            let mut d = NativeImageDesc::tex2d_array(format, width, height, layers, 1);
            d.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
            d
        });
        let reqs = NativeImage::query_memory_requirements(ctx, &descs[0], true).unwrap();
        let heap = super::image::SharedMemoryHeap::allocate(ctx, reqs.size, reqs.memoryTypeBits).unwrap();
        let at = |room| NativeImage::shadow_pair(ctx, descs, heap.memory, 0, room, heap.memory_type);
        let pair = at(reqs.size).expect("a shared depth map");
        let mut mismatch = descs;
        mismatch[1].width -= 1;
        assert!(
            NativeImage::shadow_pair(ctx, mismatch, heap.memory, 0, reqs.size, heap.memory_type).is_none(),
            "a different storage extent must be rejected even if it fits"
        );
        assert!(
            at(pair[0].memory_size - 1).is_none(),
            "must not overwrite the next target"
        );
        let bytes = u64::from(width * height * layers * 2);
        let upload = ctx
            .create_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host, false)
            .unwrap();
        let read = ctx
            .create_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host, false)
            .unwrap();
        let aspects = [VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_ASPECT_COLOR_BIT];
        let region = |aspect| VkBufferImageCopy2::packed(
            0,
            VkImageSubresourceLayers {
                aspectMask: aspect,
                mipLevel: 0,
                baseArrayLayer: 0,
                layerCount: layers,
            },
            [width, height, 1],
        );
        ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
            for i in 0..2 {
                cmd_transition_image(
                    ctx,
                    cmd,
                    pair[i].image,
                    aspects[i],
                    VK_IMAGE_LAYOUT_UNDEFINED,
                    general,
                    VK_PIPELINE_STAGE_2_NONE,
                    VK_ACCESS_2_NONE,
                    VK_PIPELINE_STAGE_2_COPY_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT,
                );
            }
            Ok(())
        })
        .unwrap();
        for src in 0..2 {
            let dst = 1 - src;
            let expected = fill_pattern(bytes as usize, 123 + src as u64);
            // SAFETY: the upload buffer holds exactly this pattern, between submissions.
            unsafe { std::ptr::copy_nonoverlapping(expected.as_ptr(), upload.mapped, expected.len()) };
            ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
                unsafe { ctx.buffer_to_image(cmd, upload.buffer, (pair[src].image, general), &[region(aspects[src])]) };
                super::arena::tests::for_a_copy(ctx, cmd);
                unsafe { ctx.image_to_buffer(cmd, (pair[dst].image, general), read.buffer, &[region(aspects[dst])]) };
                super::arena::tests::for_the_cpu(ctx, cmd);
                Ok(())
            })
            .unwrap();
            let got = super::arena::tests::read(&read, bytes);
            if let Some(at) = got.iter().zip(&expected).position(|(a, b)| a != b) {
                panic!(
                    "{width}x{height}x{layers} from {} byte {at}: {} != {}",
                    descs[src].dxgi_format, got[at], expected[at]
                );
            }
        }
    }
}
