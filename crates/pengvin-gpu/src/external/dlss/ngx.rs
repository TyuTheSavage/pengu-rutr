use std::sync::Arc;

use super::{Active, Files, Frame, Image, Quality, RawFrame, RawImage, Upscale, guides};
use super::{FFX_DEPTH_INVERTED, FFX_HDR, FFX_JITTERED_MOTION, VK_D32_SFLOAT_S8_UINT};
use crate::d3d12x::{backend, sync};
use crate::vk::dlssg::{OwnImage, barrier, image_barrier};
use crate::vk::ffi::*;
use crate::vk::ngx::{Create, Device, Evaluate, Feature, NgxImageViewInfoVk, Reconstruction};
use crate::vk::{NativeImage, VkContext, VkError};

pub(super) fn flags(ffx: u32) -> i32 {
    // Low-resolution motion and automatic exposure. FFX's infinite-depth bit is reserved by NGX.
    let mut flags = (1 << 1) | (1 << 6);
    if ffx & FFX_HDR != 0 {
        flags |= 1;
    }
    if ffx & FFX_JITTERED_MOTION != 0 {
        flags |= 1 << 2;
    }
    if ffx & FFX_DEPTH_INVERTED != 0 {
        flags |= 1 << 3;
    }
    flags
}

struct Live {
    desc: Create,
    range: [[u32; 2]; 2],
    feature: Arc<Feature>,
}

pub(super) fn history(
    live: Option<(Create, [[u32; 2]; 2])>,
    next: Create,
    last_mode: Option<bool>,
    reset: bool,
) -> (bool, bool) {
    let recreate = live.is_none_or(|(old, [min, max])| {
        old.output != next.output
            || old.quality != next.quality
            || old.hint != next.hint
            || old.flags != next.flags
            || (old.render != next.render
                && (0..2).any(|i| !(min[i]..=max[i]).contains(&next.render[i])))
    });
    (recreate, recreate || reset || last_mode != Some(next.reconstruction))
}

pub(super) struct Slot {
    pub(super) files: Files,
    ctx: &'static VkContext,
    device: &'static Device,
    quality: Quality,
    sr_hint: u32,
    ray: Option<(Active, u32, guides::Native)>,
    live: [Option<Live>; 2],
    last_mode: Option<bool>,
    sampled: [Option<Arc<SampledView>>; 3],
    scratch: Option<(VkFormat, [u32; 2], Arc<OwnImage>)>,
}

impl Slot {
    pub(super) fn new(files: &Files, quality: Quality) -> Option<Self> {
        let sr_hint = files.native_hint(files.preset.active())?;
        let ctx = backend::get()?.ctx;
        let device = ctx.ngx.as_ref()?;
        let ray = files.reconstruction.active()
            .filter(|_| device.reconstruction)
            .and_then(|active| Some((active, files.native_hint(active)?, guides::Native::new())));
        Some(Self {
            files: files.clone(),
            ctx,
            device,
            quality,
            sr_hint,
            ray,
            live: [None, None],
            last_mode: None,
            sampled: Default::default(),
            scratch: None,
        })
    }

    pub(super) fn needs_camera(&self) -> bool {
        self.ray.is_some()
    }

    pub(super) fn handles(&self, active: Active) -> bool {
        self.ray.as_ref().is_some_and(|(rr, _, _)| *rr == active)
    }

    pub(super) fn retire(&mut self) {
        self.live = [None, None];
        self.last_mode = None;
        self.sampled = Default::default();
        self.scratch = None;
    }

    fn scratch(&mut self, format: VkFormat, size: [u32; 2]) -> Result<Arc<OwnImage>, String> {
        if let Some((f, s, image)) = &self.scratch
            && (*f, *s) == (format, size)
        {
            return Ok(image.clone());
        }
        let image = Arc::new(OwnImage::new(
            self.ctx,
            size,
            format,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
            "DLSS aliased output",
        )?);
        self.scratch = Some((format, size, image.clone()));
        Ok(image)
    }

    pub(super) fn record(
        &mut self,
        u: &Upscale,
        frame: &Frame,
        raw: RawFrame,
    ) -> Result<Active, String> {
        if let Some((active, hint, guides)) = &mut self.ray
            && let Some(data) = guides.prepare(u, frame, &raw).transpose()
        {
            let (active, hint) = (*active, *hint);
            match data.and_then(|data| self.evaluate(u, frame, raw, hint, Some(&data))) {
                Ok(()) => {
                    // Super Resolution only covers the frames without guides.
                    self.live[0] = None;
                    return Ok(active);
                }
                Err(why) => {
                    tracing::warn!(%why, "Native DLSS RR failed, using Super Resolution");
                    self.ray = None;
                    self.live[1] = None;
                }
            }
        }
        self.evaluate(u, frame, raw, self.sr_hint, None)?;
        Ok(self.files.preset.active())
    }

    fn evaluate(
        &mut self,
        u: &Upscale,
        frame: &Frame,
        raw: RawFrame,
        hint: u32,
        reconstruction: Option<&Reconstruction>,
    ) -> Result<(), String> {
        let ctx = self.ctx;
        let cmd = u.cmd;
        let [color, motion, depth] = u.inputs.as_ref().ok_or("missing DLSS inputs")?;
        let destination = u.destination.as_ref().ok_or("missing DLSS output")?;
        let inputs = [
            sampled(ctx, &mut self.sampled[0], raw.color, u.color, color)?,
            sampled(ctx, &mut self.sampled[1], raw.depth, u.depth, depth)?,
            sampled(ctx, &mut self.sampled[2], raw.motion, u.motion, motion)?,
        ];
        let mut output = view(raw.output, u.output);
        let scratch = if raw.color.image == raw.output.image {
            let image = self.scratch(output.format, frame.output)?;
            output.image = image.image;
            output.image_view = image.view;
            [output.width, output.height] = frame.output;
            Some(image)
        } else {
            if output.image_view == 0 {
                if output.image != destination.image {
                    return Err("missing intermediate DLSS storage view".into());
                }
                output.image_view = destination
                    .typed_storage_view()
                    .map_err(|why| why.to_string())?;
            }
            None
        };
        let desc = Create {
            render: frame.render,
            output: frame.output,
            quality: self.quality,
            reconstruction: reconstruction.is_some(),
            hint,
            flags: flags(frame.context_flags),
        };
        let live = &mut self.live[usize::from(desc.reconstruction)];
        let (recreate, reset) = history(
            live.as_ref().map(|live| (live.desc, live.range)),
            desc,
            self.last_mode,
            frame.reset,
        );
        let feature = match live {
            Some(current) if !recreate => &current.feature,
            _ => {
                let range = self.device.render_range(desc).unwrap_or([desc.render; 2]);
                // SAFETY: the title's open command buffer on this device. Every recording retains its feature.
                let feature = Arc::new(unsafe { self.device.create(cmd, desc)? });
                let ngx_bytes = self.device.allocated_bytes(desc.reconstruction);
                let guide_bytes = reconstruction.map_or(0, |rr| rr.guide_bytes);
                tracing::info!(?desc, ?range, ngx_bytes, guide_bytes, "NGX: created DLSS");
                &live.insert(Live { desc, range, feature }).feature
            }
        };
        sync::hold(
            cmd,
            (
                feature.clone(),
                u.inputs.clone(),
                self.sampled.clone(),
                destination.clone(),
                scratch.clone(),
            ),
        );
        if let Some(first) = scratch.as_ref().and_then(|image| image.to_general()) {
            barrier(ctx, cmd, &[first]);
        }
        let transition = |from, to| {
            let guides = reconstruction
                .into_iter()
                .flat_map(|rr| rr.materials.into_iter().chain(rr.hit_distance));
            let changes: smallvec::SmallVec<[_; 7]> = inputs
                .into_iter()
                .chain(guides)
                .map(|input| {
                    let mut range = input.subresource_range;
                    if input.format == VK_D32_SFLOAT_S8_UINT {
                        range.aspectMask |= VK_IMAGE_ASPECT_STENCIL_BIT;
                    }
                    image_barrier(input.image, range, from, to)
                })
                .collect();
            barrier(ctx, cmd, &changes);
        };
        transition(
            VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        );
        // SAFETY: RECORD serializes NGX access. Inputs are read-only and the distinct output stays in GENERAL.
        let result = unsafe {
            feature.evaluate(
                cmd,
                Evaluate {
                    reconstruction,
                    images: [inputs[0], inputs[1], inputs[2], output],
                    jitter: frame.jitter,
                    motion_scale: frame.motion_scale,
                    render: frame.render,
                    reset,
                    pre_exposure: frame.pre_exposure,
                    frame_ms: frame.frame_ms,
                },
            )
        };
        transition(
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL,
        );
        result?;
        self.last_mode = Some(desc.reconstruction);
        if let Some(image) = scratch {
            let layers = VkImageSubresourceLayers::single(VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
            let copy = VkImageCopy2::whole(layers, layers, [output.width, output.height, 1]);
            unsafe {
                ctx.copy_image(
                    cmd,
                    (image.image, VK_IMAGE_LAYOUT_GENERAL),
                    (raw.output.image, VK_IMAGE_LAYOUT_GENERAL),
                    &[copy],
                );
            }
            barrier(ctx, cmd, &[]);
        }
        Ok(())
    }
}

fn view(raw: RawImage, image: Image) -> NgxImageViewInfoVk {
    NgxImageViewInfoVk {
        image_view: raw.view,
        image: raw.image,
        subresource_range: VkImageSubresourceRange::whole(raw.aspect, 1, 1),
        format: raw.format as VkFormat,
        width: image.description[2],
        height: image.description[3],
    }
}

struct SampledView(&'static VkContext, VkImageView, Arc<NativeImage>);

impl Drop for SampledView {
    fn drop(&mut self) {
        unsafe { (self.0.dev.destroy_image_view)(self.0.device, self.1, std::ptr::null()) };
    }
}

fn sampled(
    ctx: &'static VkContext,
    cached: &mut Option<Arc<SampledView>>,
    raw: RawImage,
    image: Image,
    source: &Arc<NativeImage>,
) -> Result<NgxImageViewInfoVk, String> {
    debug_assert_eq!(source.image, raw.image);
    if source.effective_usage & VK_IMAGE_USAGE_SAMPLED_BIT == 0 {
        return Err("DLSS input lacks sampled usage".into());
    }
    let mut info = view(raw, image);
    if source.desc.mip_levels == 1 && source.desc.array_layers == 1 && source.default_view != 0 {
        *cached = None;
        info.image_view = source.default_view;
        return Ok(info);
    }
    if let Some(view) = cached
        && Arc::ptr_eq(&view.2, source)
    {
        info.image_view = view.1;
        return Ok(info);
    }
    let usage = VkImageViewUsageCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
        pNext: std::ptr::null(),
        usage: VK_IMAGE_USAGE_SAMPLED_BIT,
    };
    let create = VkImageViewCreateInfo {
        sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        pNext: (&raw const usage).cast(),
        flags: 0,
        image: info.image,
        viewType: VK_IMAGE_VIEW_TYPE_2D,
        format: info.format,
        components: VkComponentMapping::default(),
        subresourceRange: info.subresource_range,
    };
    VkError::check("DLSS input view", unsafe {
        (ctx.dev.create_image_view)(ctx.device, &create, std::ptr::null(), &mut info.image_view)
    })
    .map_err(|why| why.to_string())?;
    *cached = Some(Arc::new(SampledView(ctx, info.image_view, source.clone())));
    Ok(info)
}
