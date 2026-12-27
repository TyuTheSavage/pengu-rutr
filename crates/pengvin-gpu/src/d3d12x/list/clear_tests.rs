use super::shadow_tests::{VERTEX, handle};
use crate::compile_glsl as compile;
use super::{BoundAttachment, CommandList, NativeImageHandle, PendingClear, absorb_pending_clears, backend, clear_attachment};
use crate::vk::ffi::*;
use crate::vk::harness::{Held, Runner, Seen, Shader};
use crate::vk::{NativeImage, NativeImageDesc};

const CHECKER: &str = r#"#version 460
layout(location = 0) out vec4 colour;
void main() {
    uvec2 p = uvec2(gl_FragCoord.xy);
    if (((p.x ^ p.y) & 1u) != 0u) discard;
    colour = vec4(1.0, 0.0, 1.0, 0.0);
}
"#;

const READ: &str = r#"#version 460
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 0, rgba8) uniform readonly image2D target;
layout(binding = 1, std430) buffer Log { uint seen[]; };
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    ivec2 size = imageSize(target);
    if (any(greaterThanEqual(p, size))) return;
    uvec4 c = uvec4(round(imageLoad(target, p) * 255.0));
    seen[p.y * size.x + p.x] = c.r | c.g << 8 | c.b << 16 | c.a << 24;
}
"#;

const RED: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
const GREEN: [f32; 4] = [0.0, 1.0, 0.0, 1.0];
const BLUE: [f32; 4] = [0.0, 0.0, 1.0, 1.0];
const YELLOW: [f32; 4] = [1.0, 1.0, 0.0, 1.0];
const DRAWN: [f32; 4] = [1.0, 0.0, 1.0, 0.0];

fn texel(colour: [f32; 4]) -> u32 {
    colour.iter().rev().fold(0, |word, &channel| word << 8 | (channel * 255.0) as u32)
}

pub(super) fn target(view: u64, image: u64, width: u32, height: u32, layers: u32, samples: u32) -> BoundAttachment {
    BoundAttachment {
        va: image,
        native: Some(NativeImageHandle {
            image,
            format: 37,
            width,
            height,
            depth: 1,
            mip_levels: 1,
            array_layers: layers,
            samples,
            dimension: 3,
        }),
        view,
        width,
        height,
        dxgi_format: 28,
        format: 37,
        mip: 0,
        first_layer: 0,
        layer_count: layers,
        twin: None,
        stencil_twin: None,
        shared_shadow: false,
        tested_in_twin: false,
        packed4: None,
    }
}

fn colour(att: BoundAttachment, value: [f32; 4]) -> PendingClear {
    PendingClear {
        att,
        depth: false,
        aspect: VK_IMAGE_ASPECT_COLOR_BIT,
        value: backend::VkClearValue { color: backend::VkClearColorValue { float32: value } },
    }
}

fn depth(att: BoundAttachment, depth: f32, stencil: u32) -> PendingClear {
    PendingClear {
        att,
        depth: true,
        aspect: VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
        value: backend::VkClearValue { depthStencil: backend::VkClearDepthStencilValue { depth, stencil } },
    }
}

#[test]
fn a_pass_takes_the_pending_clears_of_its_own_targets_and_leaves_the_rest_in_order() {
    let rtv0 = target(100, 1, 2016, 846, 1, 1);
    let rtv1 = target(101, 2, 2016, 846, 1, 1);
    let dsv = target(200, 3, 2016, 846, 1, 1);
    let other_size = target(300, 4, 1024, 512, 1, 1);
    let unbound = target(400, 5, 2016, 846, 1, 1);
    let mut pending =
        vec![colour(rtv0, RED), colour(other_size, GREEN), colour(rtv1, GREEN), colour(unbound, RED), depth(dsv, 0.0, 7)];

    let (colours, depth_clear) = absorb_pending_clears(&mut pending, &[Some(rtv0), Some(rtv1)], Some(dsv));

    let taken = colours.map(|value| value.map(|value| unsafe { value.color.float32 }));
    assert_eq!(taken[..3], [Some(RED), Some(GREEN), None]);
    let (aspect, value) = depth_clear.expect("the bound depth target's clear");
    assert_eq!(aspect, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
    assert_eq!(unsafe { value.depthStencil.stencil }, 7);
    assert_eq!(pending.iter().map(|pc| pc.att.view).collect::<Vec<_>>(), [300, 400]);

    let mut twice = vec![colour(rtv0, RED)];
    let (colours, _) = absorb_pending_clears(&mut twice, &[Some(rtv0), Some(rtv0)], None);
    assert!(colours.iter().all(Option::is_none), "a view bound to two slots has no one slot to clear");
    assert_eq!(twice.len(), 1);
}

#[test]
#[ignore = "hardware: RADV with the backend's device extensions and glslangValidator"]
fn deferred_clears_land_before_the_compute_and_the_pass_recorded_after_them() {
    let vk = backend::get().expect("D3D12 backend");
    let ctx = vk.ctx;
    let runner = Runner::new(ctx).unwrap();
    let (width, height) = (64u32, 64u32);
    let count = (width * height) as usize;
    let stages = [
        Shader { stage: VK_SHADER_STAGE_VERTEX_BIT, lanes: None, words: &compile("vert", VERTEX) },
        Shader { stage: VK_SHADER_STAGE_FRAGMENT_BIT, lanes: None, words: &compile("frag", CHECKER) },
    ];
    let draw = runner.drawn_title(&stages, &runner.canvas(&[28], None, 1, 1).unwrap()).unwrap();
    let read = compile("comp", READ);
    let images = [(); 2].map(|()| {
        let mut desc = NativeImageDesc::render_target(28, width, height);
        desc.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
        NativeImage::create(ctx, desc).unwrap()
    });
    let atts = images.each_ref().map(|image| {
        let view = vk
            .create_image_view(
                image.image,
                VK_IMAGE_VIEW_TYPE_2D,
                image.format_info.vk_format,
                backend::VkComponentMapping::default(),
                backend::VkImageSubresourceRange::whole(VK_IMAGE_ASPECT_COLOR_BIT, 1, 1),
                VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                0.0,
                false,
            )
            .unwrap();
        BoundAttachment {
            va: 0,
            native: Some(handle(image)),
            view,
            width,
            height,
            dxgi_format: 28,
            format: image.format_info.vk_format,
            mip: 0,
            first_layer: 0,
            layer_count: 1,
            twin: None,
            stencil_twin: None,
            shared_shadow: false,
            tested_in_twin: false,
            packed4: None,
        }
    });
    let texels = images.each_ref().map(|image| image.typed_storage_view().unwrap());
    let logs = [(); 4].map(|()| {
        let log = runner.bound_buffer(count * 4).unwrap();
        unsafe { log.mapped.cast::<u32>().write_bytes(0xa5, count) };
        log
    });
    let sets: [[Seen; 2]; 4] = std::array::from_fn(|k| {
        [Seen { binding: 0, held: Held::Written(texels[k % 2]) }, Seen { binding: 1, held: Held::Storage(&logs[k]) }]
    });
    let compute = runner.native(&read, 32, &sets[0]).unwrap();
    let groups = [width.div_ceil(8), height.div_ceil(8), 1];
    ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
        for image in &images {
            crate::vk::retile::cmd_transition_image(
                ctx, cmd, image.image, image.format_info.aspect_mask(), VK_IMAGE_LAYOUT_UNDEFINED,
                VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
            );
        }
        let mut list = CommandList::new_boxed(0);
        list.cmd = cmd;
        let area = backend::VkRect2D {
            offset: backend::VkOffset2D { x: 0, y: 0 },
            extent: backend::VkExtent2D { width, height },
        };
        let clear = |list: &mut CommandList, k: usize, value: [f32; 4]| {
            let value = backend::VkClearValue { color: backend::VkClearColorValue { float32: value } };
            assert!(clear_attachment(list, atts[k], false, VK_IMAGE_ASPECT_COLOR_BIT, value, &[area]));
        };

        clear(&mut list, 0, RED);
        clear(&mut list, 1, GREEN);
        list.end_rendering();
        crate::d3d12x::sync::memory_barrier(cmd);
        for set in &sets[..2] {
            runner.record_native(cmd, &compute, set, groups)?;
        }
        crate::d3d12x::sync::memory_barrier(cmd);

        clear(&mut list, 0, BLUE);
        clear(&mut list, 1, YELLOW);
        list.rtvs[0] = Some(atts[0]);
        list.rtv_count = 1;
        list.ensure_rendering();
        let viewport = VkViewport { x: 0., y: 0., width: width as f32, height: height as f32, minDepth: 0., maxDepth: 1. };
        let scissor = VkRect2D { offset: VkOffset2D { x: 0, y: 0 }, extent: VkExtent2D { width, height } };
        unsafe {
            (ctx.dev.cmd_set_viewport)(cmd, 0, 1, &viewport);
            (ctx.dev.cmd_set_scissor)(cmd, 0, 1, &scissor);
            (ctx.dev.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, draw.pipeline);
            (ctx.dev.cmd_draw)(cmd, 3, 1, 0, 0);
        }
        list.close_pass();
        crate::d3d12x::sync::memory_barrier(cmd);
        for set in &sets[2..] {
            runner.record_native(cmd, &compute, set, groups)?;
        }
        ctx.compute_to_host(cmd);
        Ok(())
    })
    .unwrap();
    runner.destroy_native(compute);
    for att in atts {
        vk.destroy_image_view(att.view);
    }

    let seen = logs.each_ref().map(|log| unsafe { std::slice::from_raw_parts(log.mapped.cast::<u32>(), count) }.to_vec());
    assert!(seen[0].iter().all(|&got| got == texel(RED)), "a clear left pending was not there for the compute after it");
    assert!(seen[1].iter().all(|&got| got == texel(GREEN)), "the second clear of the same pass was not there either");
    for (i, &got) in seen[2].iter().enumerate() {
        let (x, y) = (i as u32 % width, i as u32 / width);
        let want = if (x ^ y) & 1 != 0 { texel(BLUE) } else { texel(DRAWN) };
        assert_eq!(got, want, "the pass's own target at ({x},{y})");
    }
    assert!(seen[3].iter().all(|&got| got == texel(YELLOW)), "a clear of a target the pass does not bind was lost");
    runner.destroy_drawn(draw);
}
