//! Offline deterministic multi-backend frame generation replay.
//!
//! Reads a `.pvfg` capture recorded by [`super::capture::Recorder`], feeds the exact same
//! `backbuffer`, `depth`, `motion vectors`, and camera metadata through any supported Vulkan FG
//! backend (`anr`, `xefg`, `dlssg`, `dlssg-lite`) on PengVIn's `VkContext`, measures exact GPU
//! execution time via Vulkan timestamp queries, and optionally computes ground-truth PSNR/MAE
//! (`stride = 2`) and streams generated frames to the caller for PNG/MP4 export.

use std::sync::Arc;
use std::time::Instant;

use crate::vk::context::{VkBufferAlloc, VkContext};
use crate::vk::ffi::*;

use super::capture::{CapturedFrame, FileHeader, readback_buffer};
use super::{
    COLOUR, Generation, Generator, Inputs, Mode, OwnImage, Shown, apply_switch, barrier, buffer_region,
    image_barrier, switch,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackendSpec {
    pub mode: Mode,
    pub multiplier: usize,
}

impl BackendSpec {
    pub fn parse(text: &str) -> Result<Self, String> {
        let (kind, mult) = text.split_once(':').unwrap_or((text, "2"));
        let multiplier: usize = mult.parse().map_err(|_| format!("invalid multiplier in '{text}'"))?;
        let mode = match kind.to_ascii_lowercase().as_str() {
            "xefg" => Mode::Xefg,
            "dlssg" | "dlssg-full" | "full" => Mode::Full,
            "dlssg-lite" | "lite" => Mode::Lite,
            "apex" | "apex-nr" | "anr" => Mode::Apex,
            other => return Err(format!("unknown FG backend '{other}' (expected xefg, dlssg, dlssg-lite, apex)")),
        };
        if !(2..=6).contains(&multiplier) {
            return Err(format!("multiplier must be 2..=6, got {multiplier}"));
        }
        Ok(Self { mode, multiplier })
    }

    fn names(&self) -> (&'static str, &'static str) {
        match self.mode {
            Mode::Xefg => ("xefg", "XeFG"),
            Mode::Full => ("dlssg", "DLSS-G Full"),
            Mode::Lite => ("dlssg-lite", "DLSS-G Lite"),
            Mode::Apex => ("apex-nr", "Apex NR"),
            Mode::Fsr => ("fsr-mfg", "FSR MFG"),
            Mode::Off => ("off", "Off"),
        }
    }

    pub fn label(&self) -> String {
        format!("{}_{}x", self.names().0, self.multiplier)
    }

    pub fn display_name(&self) -> String {
        format!("{} {}x", self.names().1, self.multiplier)
    }
}

#[derive(Clone, Debug)]
pub struct BackendReport {
    pub spec: BackendSpec,
    pub init_ms: f64,
    pub frames_evaluated: usize,
    pub generated_frames: usize,
    pub gpu_ms_samples: Vec<f64>,
    pub gpu_ms_mean: f64,
    pub gpu_ms_p50: f64,
    pub gpu_ms_p95: f64,
    pub gpu_ms_p99: f64,
    pub gt_psnr_db: Option<f64>,
    pub gt_ssim: Option<f64>,
    pub gt_mae: Option<f64>,
    pub gt_samples: usize,
}

/// Event emitted for each replayed title frame (real frame + its `N-1` generated frames).
pub struct ReplayStep<'a> {
    /// Index in the replayed sequence (`0, 1, 2, ...`).
    pub step: usize,
    /// Original index in the `.pvfg` capture.
    pub capture_index: usize,
    /// Real frame bytes in the captured color format.
    pub real_rgba: &'a [u8],
    /// Generated intermediate frames in the captured color format, in display order.
    pub generated_rgba: &'a [&'a [u8]],
    /// Ground-truth SDR RGBA8 frames paired 1:1 with `generated_rgba` when
    /// `stride == multiplier` and `step >= 1` (`cap_idx >= stride`); empty otherwise.
    pub ground_truth_rgba: &'a [&'a [u8]],
    /// Exact GPU execution time (ms) of `Generator::record` for this step.
    pub gpu_ms: f64,
}

#[derive(Default)]
pub struct Quality {
    count: usize,
    psnr: f64,
    ssim: f64,
    mae: f64,
}

impl Quality {
    pub fn compare(&mut self, a: &[u8], b: &[u8], [width, height]: [u32; 2]) {
        let (psnr, mae) = image_metrics_rgba(a, b);
        self.psnr += psnr;
        self.ssim += image_ssim_rgba(a, b, width, height);
        self.mae += mae;
        self.count += 1;
    }

    pub fn means(&self) -> [Option<f64>; 3] {
        [self.psnr, self.ssim, self.mae].map(|sum| (self.count > 0).then(|| sum / self.count as f64))
    }
}

/// Computes `(PSNR in dB, MAE in [0..255])` on RGB channels of two RGBA8 images.
pub fn image_metrics_rgba(a: &[u8], b: &[u8]) -> (f64, f64) {
    let pixels = a.len().min(b.len()) / 4;
    if pixels == 0 {
        return (0.0, 0.0);
    }
    let mut sum_abs = 0u64;
    let mut sum_sq = 0u64;
    for i in 0..pixels {
        let base = i * 4;
        for c in 0..3 {
            let d = a[base + c].abs_diff(b[base + c]) as u64;
            sum_abs += d;
            sum_sq += d * d;
        }
    }
    let count = (pixels * 3) as f64;
    let mae = sum_abs as f64 / count;
    let mse = sum_sq as f64 / count;
    let psnr = if mse <= 1e-12 { 99.0 } else { 10.0 * ((255.0 * 255.0) / mse).log10() };
    (psnr, mae)
}

/// Computes mean blockwise luminance SSIM in `[0.0, 1.0]` over 8x8 blocks of two RGBA8 images.
pub fn image_ssim_rgba(a: &[u8], b: &[u8], width: u32, height: u32) -> f64 {
    let w = width as usize;
    let h = height as usize;
    let needed = w.saturating_mul(h).saturating_mul(4);
    if w < 8 || h < 8 || a.len() < needed || b.len() < needed {
        return 0.0;
    }
    const C1: f64 = (0.01 * 255.0) * (0.01 * 255.0);
    const C2: f64 = (0.03 * 255.0) * (0.03 * 255.0);
    let mut ssim_sum = 0.0f64;
    let mut blocks = 0u64;
    let luma = |buf: &[u8], idx: usize| -> f64 {
        0.299 * f64::from(buf[idx]) + 0.587 * f64::from(buf[idx + 1]) + 0.114 * f64::from(buf[idx + 2])
    };
    let mut by = 0;
    while by + 8 <= h {
        let mut bx = 0;
        while bx + 8 <= w {
            let mut sum_x = 0.0;
            let mut sum_y = 0.0;
            let mut sum_xx = 0.0;
            let mut sum_yy = 0.0;
            let mut sum_xy = 0.0;
            for y in by..by + 8 {
                let row = y * w;
                for x in bx..bx + 8 {
                    let idx = (row + x) * 4;
                    let lx = luma(a, idx);
                    let ly = luma(b, idx);
                    sum_x += lx;
                    sum_y += ly;
                    sum_xx += lx * lx;
                    sum_yy += ly * ly;
                    sum_xy += lx * ly;
                }
            }
            let n = 64.0;
            let mx = sum_x / n;
            let my = sum_y / n;
            let vx = (sum_xx / n - mx * mx).max(0.0);
            let vy = (sum_yy / n - my * my).max(0.0);
            let cov = sum_xy / n - mx * my;
            let num = (2.0 * mx * my + C1) * (2.0 * cov + C2);
            let den = (mx * mx + my * my + C1) * (vx + vy + C2);
            ssim_sum += (num / den).clamp(-1.0, 1.0);
            blocks += 1;
            bx += 8;
        }
        by += 8;
    }
    if blocks == 0 { 0.0 } else { ssim_sum / blocks as f64 }
}

/// Generates an amplified RGB error heatmap (RGBA8) highlighting visual differences between `a` and `b`.
pub fn diff_heatmap_rgba(a: &[u8], b: &[u8]) -> Vec<u8> {
    let pixels = a.len().min(b.len()) / 4;
    let mut out = vec![0u8; pixels * 4];
    for i in 0..pixels {
        let base = i * 4;
        let dr = a[base].abs_diff(b[base]) as f32;
        let dg = a[base + 1].abs_diff(b[base + 1]) as f32;
        let db = a[base + 2].abs_diff(b[base + 2]) as f32;
        // Amplify 6x so subtle ghosting/disocclusion artifacts stand out clearly.
        let t = (((dr + dg + db) / 3.0) * 6.0 / 255.0).clamp(0.0, 1.0);
        let (r, g, bl) = if t < 0.33 {
            let k = t / 0.33;
            (0.0, 0.0, k)
        } else if t < 0.66 {
            let k = (t - 0.33) / 0.33;
            (k, 0.0, 1.0 - k)
        } else {
            let k = (t - 0.66) / 0.34;
            (1.0, k, 0.0)
        };
        out[base] = (r * 255.0) as u8;
        out[base + 1] = (g * 255.0) as u8;
        out[base + 2] = (bl * 255.0) as u8;
        out[base + 3] = 255;
    }
    out
}

fn resets_history(frames: &[CapturedFrame], end: usize, stride: usize) -> bool {
    end < stride || frames[end - stride..=end].windows(2).any(|pair| {
        pair[1].meta.values.reset || pair[0].meta.title_frame.checked_add(1) != Some(pair[1].meta.title_frame)
    })
}

pub fn supports_sdr_output(header: &FileHeader) -> bool {
    header.color_format == VK_FORMAT_R8G8B8A8_UNORM && !header.pq
}

/// Pick one continuous interval near the midpoint for all backends.
pub fn sample_step(frames: &[CapturedFrame], stride: usize) -> Option<usize> {
    let stride = stride.max(1);
    let midpoint = frames.len() / stride / 2;
    (0..frames.len()).step_by(stride).enumerate()
        .filter(|&(_, end)| !resets_history(frames, end, stride))
        .map(|(step, _)| step)
        .min_by_key(|step| step.abs_diff(midpoint))
}

/// Replays `frames` through `spec` on `ctx`, returning exact GPU timing and optional ground-truth
/// image quality metrics (`stride == 2` compares generated intermediate frames against real odd
/// frames).
pub fn run_backend(
    ctx: &'static VkContext,
    header: &FileHeader,
    frames: &[CapturedFrame],
    spec: BackendSpec,
    stride: usize,
    mut on_step: impl FnMut(ReplayStep<'_>) -> Result<(), String>,
) -> Result<BackendReport, String> {
    let stride = stride.max(1);
    let shown = Shown::new(spec.multiplier as u32).map_err(|e| format!("{e}"))?;
    let init_start = Instant::now();
    switch(spec.mode, shown, false);
    apply_switch();
    let mut g = Generator::new(ctx, 1).ok_or_else(|| format!("{} failed to initialize (check deps/setup)", spec.display_name()))?;
    let report = (|| -> Result<BackendReport, String> {
        let n = spec.multiplier - 1;
        if g.frames() < n {
            return Err(format!("{} requested, but this backend supports up to {}x in this build", spec.display_name(), g.frames() + 1));
        }
        let [w, h] = [header.width, header.height];
        let [rw, rh] = header.depth_size;
        let [mw, mh] = header.motion_size;
        let transfer = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        let colour = VK_IMAGE_ASPECT_COLOR_BIT;

        // Create dedicated replay images and staging/readback buffers.
        let inputs = Arc::new(Inputs {
            depth: OwnImage::new(ctx, [rw, rh], header.depth_format, transfer, header.depth_aspect, "replay depth")?,
            motion: OwnImage::new(ctx, [mw, mh], header.motion_format, transfer, colour, "replay motion")?,
            descriptions: [[0; 8]; 2],
        });
        let real = OwnImage::new(ctx, [w, h], header.color_format, transfer, colour, "replay real")?;
        let generated_imgs: Vec<OwnImage> = (0..n)
            .map(|_| OwnImage::new(ctx, [w, h], header.color_format, transfer, colour, "replay generated"))
            .collect::<Result<_, _>>()?;
        let targets: Vec<VkImage> = generated_imgs.iter().map(|i| i.image).collect();

        let (cb, db, mb) = (header.color_bytes(), header.depth_bytes(), header.motion_bytes());
        let mut replay = Replay::new(
            [(&real, cb), (&inputs.depth, db), (&inputs.motion, mb)],
            Destination::Generated(&generated_imgs),
            cb,
        )?;

        let first_flags = frames.first().map_or(0, |f| f.meta.values.upscaler_flags);
        let ready_res = g.ready([w, h], header.color_format, [rw, rh], first_flags, header.pq, header.color_format);
        let init_ms = init_start.elapsed().as_secs_f64() * 1000.0;
        ready_res.map_err(|why| format!("{} feature creation failed: {why}", spec.display_name()))?;

        let compare_ground_truth = supports_sdr_output(header) && stride == spec.multiplier;
        let mut quality = Quality::default();
        let mut generated_total = 0usize;
        let mut prev_prepare = None;

        for (step, cap_idx) in (0..frames.len()).step_by(stride).enumerate() {
            let frame = &frames[cap_idx];
            let mut values = frame.meta.values;
            if stride > 1 {
                // Captured motion vectors span 1 title frame; when skipping `stride` frames between inputs
                // (e.g. `stride == 2` for ground-truth 2x evaluation), scale motion to match the wider step.
                values.motion_scale[0] *= stride as f32;
                values.motion_scale[1] *= stride as f32;
            }
            let reset = resets_history(frames, cap_idx, stride);
            if reset {
                prev_prepare = None;
            }
            values.reset = reset;
            let camera = g.ngx_camera(&values, prev_prepare.as_ref(), [w, h]);
            prev_prepare = Some(values);

            let generation = Generation {
                ready: (0, 0),
                origin: None,
                title_frame: frame.meta.title_frame,
                inputs: Arc::clone(&inputs),
                values,
                camera,
                pq: header.pq,
            };
            let planes = [frame.color.as_slice(), &frame.depth, &frame.motion];
            let (all, gpu_ms) = replay.submit(step, planes, |cmd| {
                let record_targets = if reset { &[][..] } else { &targets };
                g.record(cmd, 0, generation, Some(real.image), record_targets, None)
            })
            .map_err(|why| format!("{} step {step} submission failed: {why}", spec.display_name()))?;
            let gen_slices: Vec<_> = all.chunks_exact(cb).collect();
            generated_total += gen_slices.len();

            // Ground-truth comparison when `stride == spec.multiplier`:
            // Feeding frames `0, S, 2S, ...` means step `s >= 1` interpolates between `S*(s-1)` and `S*s`,
            // whose real ground-truth intermediates are captured frames `cap_idx - stride + 1 + k`.
            let mut gt_slices = Vec::new();
            if compare_ground_truth && step != 0 {
                let between = &frames[cap_idx - stride + 1..cap_idx];
                for (image, gt) in gen_slices.iter().zip(between) {
                    quality.compare(image, &gt.color, [w, h]);
                    gt_slices.push(gt.color.as_slice());
                }
            }

            on_step(ReplayStep {
                step,
                capture_index: cap_idx,
                real_rgba: &frame.color,
                generated_rgba: &gen_slices,
                ground_truth_rgba: &gt_slices,
                gpu_ms,
            })?;
        }

        let [gpu_ms_mean, gpu_ms_p50, gpu_ms_p95, gpu_ms_p99] = replay.times();
        let [gt_psnr_db, gt_ssim, gt_mae] = quality.means();
        Ok(BackendReport {
            spec,
            init_ms,
            frames_evaluated: frames.len().div_ceil(stride),
            generated_frames: generated_total,
            gpu_ms_samples: std::mem::take(&mut replay.samples),
            gpu_ms_mean,
            gpu_ms_p50,
            gpu_ms_p95,
            gpu_ms_p99,
            gt_psnr_db,
            gt_ssim,
            gt_mae,
            gt_samples: quality.count,
        })
    })();
    g.destroy();
    report
}

#[derive(Clone, Copy)]
pub enum Destination<'a> {
    Upscaled(&'a OwnImage),
    Generated(&'a [OwnImage]),
}

impl<'a> Destination<'a> {
    fn images(self) -> &'a [OwnImage] {
        match self {
            Self::Upscaled(image) => std::slice::from_ref(image),
            Self::Generated(images) => images,
        }
    }
}

pub struct Replay<'a> {
    ctx: &'static VkContext,
    input: [(&'a OwnImage, usize); 3],
    destination: Destination<'a>,
    output_bytes: usize,
    samples: Vec<f64>,
    upload: VkBufferAlloc,
    readback: VkBufferAlloc,
    pool: crate::vk::Timestamps,
}

impl<'a> Replay<'a> {
    pub fn new(
        input: [(&'a OwnImage, usize); 3],
        destination: Destination<'a>,
        output_bytes: usize,
    ) -> Result<Self, String> {
        let ctx = input[0].0.ctx;
        for (image, bytes) in input.into_iter().chain(destination.images().iter().map(|i| (i, output_bytes))) {
            let [w, h] = image.size;
            let pixel = match (image.aspect, image.format) {
                (VK_IMAGE_ASPECT_COLOR_BIT, VK_FORMAT_R16G16B16A16_SFLOAT) => 8,
                (VK_IMAGE_ASPECT_COLOR_BIT, VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_B8G8R8A8_UNORM
                    | VK_FORMAT_R8G8B8A8_SRGB | VK_FORMAT_B8G8R8A8_SRGB | VK_FORMAT_A2R10G10B10_UNORM_PACK32
                    | VK_FORMAT_A2B10G10R10_UNORM_PACK32 | VK_FORMAT_B10G11R11_UFLOAT_PACK32
                    | VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 | VK_FORMAT_R16G16_SFLOAT | VK_FORMAT_R32_SFLOAT) => 4,
                (VK_IMAGE_ASPECT_DEPTH_BIT, VK_FORMAT_D32_SFLOAT | VK_FORMAT_D32_SFLOAT_S8_UINT) => 4,
                _ => return Err(format!("unsupported replay format {}", image.format)),
            };
            if !matches!(w, 1..=16384) || !matches!(h, 1..=16384) || bytes != w as usize * h as usize * pixel {
                return Err("capture size does not match image format".into());
            }
        }
        let bytes: usize = input.iter().map(|(_, len)| len).sum();
        let output = output_bytes * destination.images().len();
        let host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        Ok(Self {
            ctx, input, destination, output_bytes,
            samples: Vec::new(),
            upload: ctx.create_buffer(bytes as u64, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host, false).map_err(|e| e.to_string())?,
            readback: readback_buffer(ctx, output as u64).map_err(|e| e.to_string())?,
            pool: crate::vk::Timestamps::new(ctx, 2).map_err(|e| e.to_string())?,
        })
    }

    fn upload(&self, cmd: VkCommandBuffer, first: bool) {
        let ctx = self.ctx;
        let [(color, _), (depth, _), (motion, _)] = self.input;
        let general = VK_IMAGE_LAYOUT_GENERAL;
        let mut layouts: Vec<_> = [depth.to_general(), motion.to_general()].into_iter().flatten().collect();
        let (copy, ready) = match self.destination {
            Destination::Upscaled(output) => {
                layouts.extend(color.to_general());
                layouts.extend(output.to_general());
                (general, general)
            }
            Destination::Generated(_) => {
                let from = if first { VK_IMAGE_LAYOUT_UNDEFINED } else { VK_IMAGE_LAYOUT_PRESENT_SRC_KHR };
                layouts.push(image_barrier(color.image, COLOUR, from, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL));
                (VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR)
            }
        };
        if !layouts.is_empty() {
            barrier(ctx, cmd, &layouts);
        }
        let mut offset = 0;
        layouts.clear();
        for ((image, bytes), (from, to)) in self.input.into_iter().zip([(copy, ready), (general, general), (general, general)]) {
            let region = buffer_region(offset, image.aspect, image.size);
            unsafe { ctx.buffer_to_image(cmd, self.upload.buffer, (image.image, from), &[region]) };
            layouts.push(image_barrier(image.image, image.range(), from, to));
            offset += bytes;
        }
        if let Destination::Upscaled(output) = self.destination {
            layouts.push(image_barrier(output.image, output.range(), general, general));
        }
        barrier(ctx, cmd, &layouts);
    }

    fn download(&self, cmd: VkCommandBuffer, made: usize) {
        let (from, to) = match self.destination {
            Destination::Upscaled(_) => (VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL),
            Destination::Generated(_) => (VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL),
        };
        for (index, image) in self.destination.images()[..made].iter().enumerate() {
            barrier(self.ctx, cmd, &[image_barrier(image.image, image.range(), from, to)]);
            let region = buffer_region(index * self.output_bytes, image.aspect, image.size);
            unsafe { self.ctx.image_to_buffer(cmd, (image.image, to), self.readback.buffer, &[region]) };
        }
        if matches!(self.destination, Destination::Generated(_)) {
            barrier(self.ctx, cmd, &[]);
        }
    }

    pub fn submit(
        &mut self,
        step: usize,
        planes: [&[u8]; 3],
        record: impl FnOnce(VkCommandBuffer) -> usize,
    ) -> Result<(&[u8], f64), crate::vk::VkError> {
        let ctx = self.ctx;
        let query_pool = self.pool.raw;
        let (staging, readback) = (&self.upload, &self.readback);
        // SAFETY: staging buffer is host-visible and idle between submissions.
        let dst = unsafe { std::slice::from_raw_parts_mut(staging.mapped, staging.size as usize) };
        let mut offset = 0;
        for ((_, bytes), source) in self.input.into_iter().zip(planes) {
            if source.len() != bytes {
                return Err(crate::vk::VkError::InvalidArgument("wrong replay plane size".into()));
            }
            dst[offset..offset + bytes].copy_from_slice(source);
            offset += bytes;
        }
        let mut made = 0;
        ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
            self.upload(cmd, step == 0);
            unsafe {
                (ctx.dev.cmd_reset_query_pool)(cmd, query_pool, 0, 2);
                (ctx.dev.cmd_write_timestamp2)(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, query_pool, 0);
            }
            made = record(cmd);
            unsafe {
                (ctx.dev.cmd_write_timestamp2)(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, query_pool, 1);
            }
            self.download(cmd, made);
            Ok(())
        })?;
        let mut ts = [0u64; 2];
        let qres = self.pool.read(0, &mut ts, VK_QUERY_RESULT_WAIT_BIT);
        let gpu_ms = if qres == VK_SUCCESS && ts[1] >= ts[0] {
            (ts[1] - ts[0]) as f64 * f64::from(ctx.properties.limits.timestamp_period) / 1_000_000.0
        } else {
            0.0
        };
        // SAFETY: submission finished; readback holds `made` RGBA8 frames.
        let all = unsafe { std::slice::from_raw_parts(readback.mapped, made * self.output_bytes) };
        if step >= 2 && made > 0 {
            self.samples.push(gpu_ms);
        }
        Ok((all, gpu_ms))
    }

    pub fn times(&self) -> [f64; 4] {
        if self.samples.is_empty() {
            return [0.0; 4];
        }
        let mean = self.samples.iter().sum::<f64>() / self.samples.len() as f64;
        let mut sorted = self.samples.clone();
        sorted.sort_by(f64::total_cmp);
        let percentile = |p: f64| sorted[((sorted.len() - 1) as f64 * p).round() as usize];
        [mean, percentile(0.50), percentile(0.95), percentile(0.99)]
    }
}
