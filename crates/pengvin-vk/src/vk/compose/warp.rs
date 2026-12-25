use super::*;
use crate::vk::dlssg::{WarpInput, take_warp};
use camera::{Camera, Transform};
use std::sync::Arc;

mod camera;
mod paced;
pub(crate) use paced::Paced;

struct Source {
    input: WarpInput,
    frame: u64,
    camera: Camera,
    previous: Option<Camera>,
    hud: VkImageView,
    shown: [f32; 2],
}

pub(crate) struct Warp {
    pass: Pass,
    scenes: [Grid; 2],
    source: Option<Source>,
}

impl Warp {
    pub fn new(composer: &Composer, extent: VkExtent2D) -> Result<Self, VkError> {
        let ctx = composer.ctx;
        let format =
            if composer.output == Output::Hdr10 { composer.grid_format } else { composer.format };
        let make = || Grid::make(ctx, [extent.width, extent.height], format, RenderUse::Composite);
        let scenes = [make()?, make()?];
        Ok(Self { pass: Pass::new(composer, extent, false)?, scenes, source: None })
    }

    pub fn prepare<'a>(
        &mut self,
        composer: &Composer,
        frame: u64,
        planes: &[Plane<'a>],
        sdr: bool,
    ) -> Option<Over<'a>> {
        let last = self.source.take();
        let input = take_warp(frame)?;
        input.origin.latest()?;
        let camera =
            Camera::from_frame(input.values, input.origin.player, self.pass.aspect(planes)?)?;
        let mut over = composer.split(planes, self.pass.extent, sdr)?;
        composer.cache_layer(&mut over, self.pass.extent, false)?;
        let previous = last
            .filter(|p| {
                p.frame.checked_add(1) == Some(frame)
                    && input.origin.same_capture(p.input.origin)
                    && camera.continuous(&p.camera)
            })
            .map(|p| p.camera);
        self.scenes.swap(0, 1);
        self.source = Some(Source {
            input,
            frame,
            camera,
            previous,
            hud: over.cached_view()?,
            shown: [0.0; 2],
        });
        Some(over)
    }

    pub fn clear(&mut self) {
        self.source = None;
    }

    pub fn ready(&self) -> Option<(VkSemaphore, u64)> {
        Some(self.source.as_ref()?.input.ready)
    }

    pub fn depth(&self) -> Option<Arc<Grid>> {
        Some(Arc::clone(&self.source.as_ref()?.input.depth))
    }

    pub fn latest(&self) -> Option<Option<[f32; 2]>> {
        let source = self.source.as_ref()?;
        let delta = source.input.origin.latest()?;
        Some((source.shown != delta).then_some(delta))
    }

    pub fn record(
        &mut self,
        composer: &Composer,
        cmd: VkCommandBuffer,
        planes: &[Plane],
        target: (VkImage, VkImageView),
        over: &Over,
        overlays: Overlays<'_>,
    ) -> Option<u64> {
        let scene = &self.scenes[0];
        let discard =
            (VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_NONE);
        let drawn = (
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        );
        let placed = place(&[planes[0].shape()], self.pass.extent);
        composer.barrier(cmd, Some(&WRITTEN), &[transition(scene.image, discard, drawn)]);
        composer.begin(cmd, scene.view, self.pass.extent, VK_ATTACHMENT_LOAD_OP_DONT_CARE);
        composer.draw_planes(
            cmd,
            usize::from(composer.output == Output::Hdr10),
            &planes[..1],
            &placed,
        );
        composer.finish_frame(cmd, scene.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        let cost = composer.record_layer(cmd, self.pass.extent, over, overlays, 0.0);
        self.draw(composer, cmd, target, self.latest().flatten().unwrap_or_default());
        cost
    }

    pub fn draw(
        &mut self,
        composer: &Composer,
        cmd: VkCommandBuffer,
        target: (VkImage, VkImageView),
        delta: [f32; 2],
    ) {
        let source = self.source.as_mut().unwrap();
        let transform = source.camera.project_turn(delta, source.previous);
        source.shown = delta;
        let current = self.scenes[0].view;
        let old = if source.previous.is_some() { self.scenes[1].view } else { current };
        self.pass.draw(
            composer,
            cmd,
            target,
            [current, source.hud, source.input.depth.view, old],
            transform,
        );
    }
}

struct Pass {
    ctx: &'static VkContext,
    layout: PushLayout,
    pipeline: VkPipeline,
    _samplers: [Sampler<'static>; 2],
    extent: VkExtent2D,
    scene_layout: VkImageLayout,
}

impl Pass {
    fn new(composer: &Composer, extent: VkExtent2D, paced: bool) -> Result<Self, VkError> {
        let ctx = composer.ctx;
        let samplers =
            [Composer::sampler(ctx, VK_FILTER_LINEAR)?, Composer::sampler(ctx, VK_FILTER_NEAREST)?];
        let bindings = [0, 1, 2, 3].map(|binding| VkDescriptorSetLayoutBinding {
            binding,
            descriptorType: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            descriptorCount: 1,
            stageFlags: VK_SHADER_STAGE_FRAGMENT_BIT,
            pImmutableSamplers: &samplers[usize::from(binding == 2)].raw,
        });
        let range = VkPushConstantRange {
            stageFlags: VK_SHADER_STAGE_FRAGMENT_BIT,
            offset: 0,
            size: size_of::<Transform>() as u32,
        };
        let layout = ctx.push_layout(&bindings, &[range])?;
        let vertex = ctx.shader(&builtin!("warp_vertex"))?;
        let frag = match composer.output {
            Output::Sdr => builtin!("warp"),
            Output::Hdr10 if paced => builtin!("warp_pq"),
            Output::Hdr10 => builtin!("warp_hdr"),
        };
        let pipeline =
            layout.screen_pipeline(vertex.raw, &frag, [], false, composer.format, "Frame Warp")?;
        let scene_layout =
            if paced { VK_IMAGE_LAYOUT_GENERAL } else { VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL };
        Ok(Self { ctx, layout, pipeline, _samplers: samplers, extent, scene_layout })
    }

    fn aspect(&self, planes: &[Plane]) -> Option<f32> {
        let scene = planes.first()?.shape();
        let placed = place(&[scene], self.extent).into_iter().next()??;
        if placed.uv != [0.0, 0.0, 1.0, 1.0]
            || placed.viewport.x.abs() > 0.5
            || placed.viewport.y.abs() > 0.5
            || (placed.viewport.width - self.extent.width as f32).abs() > 0.5
            || (placed.viewport.height - self.extent.height as f32).abs() > 0.5
        {
            return None;
        }
        Some(placed.viewport.width / placed.viewport.height)
    }

    fn draw(
        &self,
        composer: &Composer,
        cmd: VkCommandBuffer,
        (image, view): (VkImage, VkImageView),
        views: [VkImageView; 4],
        transform: Transform,
    ) {
        let [scene, hud, depth, history] = views;
        let sampled = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        let infos = [
            (scene, self.scene_layout),
            (hud, sampled),
            (depth, self.scene_layout),
            (history, self.scene_layout),
        ]
        .map(|(view, layout)| VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            imageView: view,
            imageLayout: layout,
        });
        let writes = [0, 1, 2, 3].map(|binding| VkWriteDescriptorSet {
            sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            pNext: std::ptr::null(),
            dstSet: VK_NULL_HANDLE,
            dstBinding: binding,
            dstArrayElement: 0,
            descriptorCount: 1,
            descriptorType: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            pImageInfo: &infos[binding as usize],
            pBufferInfo: std::ptr::null(),
            pTexelBufferView: std::ptr::null(),
        });
        let discard =
            (VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_NONE);
        let drawn = (
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        );
        composer.barrier(cmd, None, &[transition(image, discard, drawn)]);
        composer.begin(cmd, view, self.extent, VK_ATTACHMENT_LOAD_OP_DONT_CARE);
        let viewport = VkViewport {
            x: 0.0,
            y: 0.0,
            width: self.extent.width as f32,
            height: self.extent.height as f32,
            minDepth: 0.0,
            maxDepth: 1.0,
        };
        let dev = &self.ctx.dev;
        unsafe {
            self.layout.write(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, &writes);
            (dev.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, self.pipeline);
            (dev.cmd_push_constants)(
                cmd,
                self.layout.raw,
                VK_SHADER_STAGE_FRAGMENT_BIT,
                0,
                size_of::<Transform>() as u32,
                (&raw const transform).cast(),
            );
            (dev.cmd_set_viewport)(cmd, 0, 1, &viewport);
            (dev.cmd_draw)(cmd, 4, 1, 0, 0);
        }
        composer.finish_frame(cmd, image, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
    }
}

impl Drop for Pass {
    fn drop(&mut self) {
        unsafe {
            (self.ctx.dev.destroy_pipeline)(self.ctx.device, self.pipeline, std::ptr::null())
        };
    }
}
