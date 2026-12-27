use crate::compile_glsl as compile;
use super::{BoundAttachment, CommandList, NativeImageHandle, backend, clear_attachment};
use crate::vk::ffi::*;
use crate::vk::harness::{Held, Runner, Seen, Shader};
use crate::vk::{NativeImage, NativeImageDesc, SharedMemoryHeap};

pub(super) const VERTEX: &str = r#"#version 460
void main() {
    gl_Position = vec4(gl_VertexIndex == 1 ? 3.0 : -1.0, gl_VertexIndex == 2 ? 3.0 : -1.0, 0.5, 1.0);
}
"#;

const DEPTH: &str = r#"#version 460
layout(push_constant) uniform Params { uint pass, seed; };
void main() {
    uvec2 p = uvec2(gl_FragCoord.xy);
    if (((p.x ^ p.y ^ pass) & 7u) == 0) discard;
    uint a = seed + p.x * 739u + p.y * 9833u + (p.x ^ p.y) * 1048583u;
    gl_FragDepth = float((a ^ (a >> 13)) & 65535u) / 65535.0;
}
"#;

const EDIT: &str = r#"#version 460
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 0, r16ui) uniform uimage2D shadow;
layout(binding = 1, std430) buffer Log { uint seed; uint observed[]; };
void main() {
    uvec2 p = gl_GlobalInvocationID.xy;
    uvec2 size = uvec2(imageSize(shadow));
    if (any(greaterThanEqual(p, size))) return;
    uint v = imageLoad(shadow, ivec2(p)).r;
    observed[p.y * size.x + p.x] = v;
    uint next = (v * 35465u + seed + ((p.x << 11) ^ p.y)) & 65535u;
    imageStore(shadow, ivec2(p), uvec4(next));
}
"#;

pub(super) fn handle(image: &NativeImage) -> NativeImageHandle {
    NativeImageHandle {
        image: image.image,
        format: image.format_info.vk_format,
        width: image.desc.width,
        height: image.desc.height,
        depth: 1,
        mip_levels: 1,
        array_layers: 1,
        samples: 1,
        dimension: 3,
    }
}

#[test]
#[ignore = "hardware: RADV with the private shadow-pair entry and glslangValidator"]
fn shared_shadow_preserves_depth_tests_and_compute_writes_in_one_submission() {
    let vk = backend::get().expect("D3D12 backend");
    let ctx = vk.ctx;
    let runner = Runner::new(ctx).unwrap();
    let stages = [
        Shader { stage: VK_SHADER_STAGE_VERTEX_BIT, lanes: None, words: &compile("vert", VERTEX) },
        Shader { stage: VK_SHADER_STAGE_FRAGMENT_BIT, lanes: None, words: &compile("frag", DEPTH) },
    ];
    let draw = runner.drawn_title(&stages, &runner.canvas(&[], Some(55), 1, 1).unwrap()).unwrap();
    let edit = compile("comp", EDIT);
    // Include a partial workgroup and a map large enough to exercise cache eviction.
    for (width, height) in [(256u32, 256u32), (513, 333), (1024, 1024), (2048, 2048)] {
        let descs = [55, 56].map(|format| {
            let mut desc = NativeImageDesc::tex2d(format, width, height, 1);
            desc.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
            desc
        });
        let reqs = NativeImage::query_memory_requirements(ctx, &descs[0], true).unwrap();
        let heap = SharedMemoryHeap::allocate(ctx, reqs.size, reqs.memoryTypeBits).unwrap();
        let [depth, storage] = NativeImage::shadow_pair(ctx, descs, heap.memory, 0, reqs.size, heap.memory_type).unwrap();
        // The default single-aspect depth view is for sampling. Request the same
        // attachment usage as resolve_rtv_dsv so RADV builds the depth state.
        let depth_view = vk.create_image_view(
            depth.image,
            VK_IMAGE_VIEW_TYPE_2D,
            VK_FORMAT_D16_UNORM,
            backend::VkComponentMapping::default(),
            backend::VkImageSubresourceRange::whole(VK_IMAGE_ASPECT_DEPTH_BIT, 1, 1),
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
            0.0,
            false,
        ).unwrap();
        let att = BoundAttachment {
            va: 0,
            native: Some(handle(&depth)),
            view: depth_view,
            width, height,
            dxgi_format: 55,
            format: VK_FORMAT_D16_UNORM,
            mip: 0,
            first_layer: 0,
            layer_count: 1,
            twin: Some(handle(&storage)),
            stencil_twin: None,
            shared_shadow: true,
            tested_in_twin: false,
            packed4: None,
        };
        let count = (width * height) as usize;
        let view = storage.storage_view(0, 0).unwrap();
        let seeds = [0u32, 1, 2, 3].map(|pass| 1_404_561 + 983_039 * pass);
        let logs = seeds.map(|seed| {
            let log = runner.bound_buffer((count + 1) * 4).unwrap();
            // The first word is the compute seed. Unwritten outputs must fail the comparison.
            unsafe {
                log.mapped.cast::<u32>().write(seed);
                log.mapped.cast::<u32>().add(1).write_bytes(0xff, count);
            }
            log
        });
        let sets = logs.each_ref().map(|log| [
            Seen { binding: 0, held: Held::Written(view) },
            Seen { binding: 1, held: Held::Storage(log) },
        ]);
        let compute = runner.native(&edit, 32, &sets[0]).unwrap();
        ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
            for image in [&depth, &storage] {
                crate::vk::retile::cmd_transition_image(
                    ctx, cmd, image.image, image.format_info.aspect_mask(), VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                );
            }
            let mut list = CommandList::new_boxed(0);
            list.cmd = cmd;
            list.dsv = Some(att);
            let area = backend::VkRect2D {
                offset: backend::VkOffset2D { x: 0, y: 0 },
                extent: backend::VkExtent2D { width, height },
            };
            let clear = |list: &mut CommandList, depth| {
                let value = backend::VkClearValue { depthStencil: backend::VkClearDepthStencilValue { depth, stencil: 0 } };
                assert!(clear_attachment(list, att, true, VK_IMAGE_ASPECT_DEPTH_BIT, value, &[area]));
            };
            clear(&mut list, 1.0);
            let viewport = VkViewport { x: 0., y: 0., width: width as f32, height: height as f32, minDepth: 0., maxDepth: 1. };
            let scissor = VkRect2D { offset: VkOffset2D { x: 0, y: 0 }, extent: VkExtent2D { width, height } };
            unsafe {
                (ctx.dev.cmd_set_viewport)(cmd, 0, 1, &viewport);
                (ctx.dev.cmd_set_scissor)(cmd, 0, 1, &scissor);
                (ctx.dev.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, draw.pipeline);
            }
            // Only the command list orders the depth and storage accesses between passes.
            for (pass, set) in sets.iter().enumerate() {
                list.ensure_rendering();
                let push = [pass as u32, seeds[pass]];
                unsafe {
                    (ctx.dev.cmd_push_constants)(cmd, draw.layout(), VK_SHADER_STAGE_ALL, 0, 8, push.as_ptr().cast());
                    (ctx.dev.cmd_draw)(cmd, 3, 1, 0, 0);
                }
                list.close_pass();
                runner.record_native(cmd, &compute, set, [width.div_ceil(8), height.div_ceil(8), 1])?;
            }
            // Even a full overwrite must wait for the last compute read.
            clear(&mut list, 0.0);
            ctx.compute_to_host(cmd);
            Ok(())
        }).unwrap();
        runner.destroy_native(compute);
        vk.destroy_image_view(depth_view);

        let mut depth_values = vec![65535u32; count];
        for (pass, (log, seed)) in logs.into_iter().zip(seeds).enumerate() {
            // The one submission has finished, and the coherent log has one word per texel after the seed.
            let observed = unsafe { std::slice::from_raw_parts(log.mapped.cast::<u32>().add(1), count) };
            for (i, (value, &got)) in depth_values.iter_mut().zip(observed).enumerate() {
                let (x, y) = (i as u32 % width, i as u32 / width);
                if (x ^ y ^ pass as u32) & 7 != 0 {
                    let a = seed + x * 739 + y * 9833 + (x ^ y) * 1048583;
                    *value = (*value).min((a ^ (a >> 13)) & 65535);
                }
                assert_eq!(got, *value, "{width}×{height} pass {pass} at ({x},{y})");
                *value = (*value * 35465 + seed + ((x << 11) ^ y)) & 65535;
            }
        }
    }
    runner.destroy_drawn(draw);
}
