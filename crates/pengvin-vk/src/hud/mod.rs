//! The sampled performance HUD and the benchmark curtain and report. Drawn on the CPU and composed as a plane.
//! With frame generation it is copied onto each frame AMD shows, after generation (`Hud::record_held`), so it is
//! never generated. The mods' overlay is painted on the card and composed as a plane on every path
//! ([`ModOverlay`]).

pub mod console;
pub(crate) mod encode;
pub(crate) use pengvin_canvas::font;
mod layout;
mod load;
mod mod_layer;
mod model;
mod overlay;
mod overlay_worker;
pub(crate) mod paint;
mod results;
mod stats;
pub(crate) mod theme;

pub use results::{Report, Results, ResultsExport, ResultsSettings, SystemInfo};

use std::sync::{Arc, Mutex, OnceLock, Weak, mpsc};

use crate::layers::{Layer, Pass};

pub use layout::BenchmarkLayer;
pub use mod_layer::CardPainter;
pub(crate) use mod_layer::{Controls, ModOverlay};
pub use pengvin_canvas::{ModCanvas, ModFrame};

pub use pengvin_core::hud::Corner;
use pengvin_core::hud::Level;
use pengvin_mod::overlay::Overlay;

use crate::vk::context::{VkBufferAlloc, VkContext};
use crate::vk::compose::Plane;
use crate::vk::ffi::*;
use crate::vk::image::{NativeImage, NativeImageDesc};

/// How often the numbers change: a digit that changes every frame cannot be read.
const REFRESH_NS: u64 = 250_000_000;

/// How the performance HUD looks: `display.perf_hud_alpha`, `display.perf_hud_background`,
/// `display.perf_hud_scale` and `display.perf_hud_corner`. The pause menu changes it while the title runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    /// The whole HUD's opacity; `None` is 0.9 in Ultra and 1 in the other levels.
    pub alpha: Option<f32>,
    /// The panel's background opacity, times `alpha`; its figures, lines and graph keep `alpha`.
    pub background: f32,
    pub scale: f32,
    pub corner: Corner,
}

impl Default for Look {
    fn default() -> Self {
        Look { alpha: None, background: 1.0, scale: 1.0, corner: Corner::TopLeft }
    }
}

impl Look {
    /// In range: opacities from 0 to 1, the scale from 0.5 to 2; a value that is not a number is the default.
    fn bounded(self) -> Self {
        let within = |value: f32, low: f32, high: f32, default: f32| {
            if value.is_finite() { value.clamp(low, high) } else { default }
        };
        Look {
            alpha: self.alpha.filter(|value| value.is_finite()).map(|value| value.clamp(0.0, 1.0)),
            background: within(self.background, 0.0, 1.0, 1.0),
            scale: within(self.scale, 0.5, 2.0, 1.0),
            corner: self.corner,
        }
    }
}

#[derive(Clone, Copy)]
struct Appearance {
    look: Look,
    upscaler: &'static str,
    /// `display.ray_tracing` as the run has it now, "On", "Minimal" or "Custom", and Custom's traced parts.
    ray_tracing: (&'static str, &'static str),
    /// The build's short revision.
    build: &'static str,
}

static APPEARANCE: Mutex<Appearance> = Mutex::new(Appearance {
    look: Look { alpha: None, background: 1.0, scale: 1.0, corner: Corner::TopLeft },
    upscaler: "-",
    ray_tracing: ("", ""),
    build: "",
});

pub static RAY_REGENERATION: OnceLock<fn() -> Option<(&'static str, &'static str)>> = OnceLock::new();

fn appearance() -> Appearance {
    *APPEARANCE.lock().unwrap_or_else(|error| error.into_inner())
}

pub(crate) fn enabled(level: Level) -> bool {
    level != Level::Off && appearance().opacity(level) != 0
}

/// The look, the upscaler and the ray tracing choice the run starts with, and the build it is.
pub fn configure(look: Look, upscaler: &'static str, ray_tracing: (&'static str, &'static str), build: &'static str) {
    *APPEARANCE.lock().unwrap_or_else(|error| error.into_inner()) =
        Appearance { look: look.bounded(), upscaler, ray_tracing, build };
}

/// The ray tracing choice after a live switch, and Custom's traced parts.
pub fn set_ray_tracing(choice: (&'static str, &'static str)) {
    APPEARANCE.lock().unwrap_or_else(|error| error.into_inner()).ray_tracing = choice;
}

/// A new look, from the next panel the HUD paints on (a few times a second).
pub fn set_look(look: Look) {
    APPEARANCE.lock().unwrap_or_else(|error| error.into_inner()).look = look.bounded();
}

pub fn set_upscaler(preset: &'static str) {
    APPEARANCE.lock().unwrap_or_else(|error| error.into_inner()).upscaler = preset;
}

pub fn look() -> Look {
    appearance().look
}

/// The opacity `level` is drawn at: `alpha`, or without one 0.9 in Ultra and 1 in the other levels.
pub fn drawn_alpha(alpha: Option<f32>, level: Level) -> f32 {
    alpha.unwrap_or(if level == Level::Ultra { 0.9 } else { 1.0 })
}

impl Appearance {
    fn opacity(self, level: Level) -> u8 {
        (drawn_alpha(self.look.alpha, level) * 255.0).round() as u8
    }

    fn background(self) -> u8 {
        (self.look.background * 255.0).round() as u8
    }

    fn placement(self, canvas: &paint::Canvas, layout_scale: f32, output: (u32, u32)) -> [f32; 4] {
        let (w, h) = (output.0 as f32, output.1 as f32);
        let (width, height) = (canvas.width as f32, canvas.height as f32);
        let margin = 24.0 * layout_scale;
        let scale = self.look.scale.min(w / (width + margin)).min(h / (height + margin));
        let offset = (margin * scale).floor();
        let width = (width * scale).floor().clamp(1.0, w - offset);
        let height = (height * scale).floor().clamp(1.0, h - offset);
        let left = if self.look.corner.right() { w - offset - width } else { offset };
        let top = if self.look.corner.bottom() { h - offset - height } else { offset };
        [left / w, top / h, (left + width) / w, (top + height) / h]
    }
}

/// Where a `size` panel's top-left texel sits on an `output` picture, `margin` in from `corner`; `None` when the
/// picture cannot hold the panel and its margin.
fn corner_offset(corner: Corner, margin: u32, size: VkExtent2D, output: (u32, u32)) -> Option<(u32, u32)> {
    let left = |room: u32, length: u32, far: bool| {
        let rest = room.checked_sub(length)?.checked_sub(margin)?;
        Some(if far { rest } else { margin })
    };
    Some((left(output.0, size.width, corner.right())?, left(output.1, size.height, corner.bottom())?))
}

#[derive(Clone, Copy)]
struct Request {
    level: Level,
    output: (u32, u32),
    pq: bool,
    shown: Option<u64>,
    made: Option<u64>,
}

impl Request {
    fn same_surface(self, other: Self) -> bool {
        self.level == other.level && self.output == other.output && self.pq == other.pq
    }
}

pub(crate) struct SampledPanel {
    pub(crate) pixels: Vec<[u8; 4]>,
    pub(crate) size: (u32, u32),
    pub(crate) placement: [f32; 4],
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Encoding(VkFormat, Option<u32>);

impl Encoding {
    fn encoder(self) -> Option<impl Fn([u8; 3]) -> u32 + Copy> {
        encode::encoder(self.0, self.1.map(f32::from_bits))
    }
}

struct Template {
    layout: layout::Layout,
    times: model::Times,
    encoded: Vec<u32>,
    dynamic_rows: Vec<(usize, usize)>,
    runs: Option<Vec<Run>>,
}

enum Content {
    Blend(Arc<SampledPanel>),
    Copy(Box<Template>),
}

struct Panel {
    request: Request,
    encoding: Option<Encoding>,
    built: u64,
    content: Content,
}

impl Panel {
    fn matches(&self, request: Request, encoding: Option<Encoding>) -> bool {
        self.request.same_surface(request) && self.encoding == encoding
    }
}

impl layout::Layout {
    fn live(&self, canvas: &mut paint::Canvas, frames: &model::Frames, times: &model::Times, frame: u64) {
        if let Some(graph) = &self.graph {
            graph.draw(canvas, &frames.columns(graph.columns()), times, self.scale);
        }
        if let Some(at) = self.frame_at {
            layout::frame_number(canvas, at, self.tracking_64, frame);
        }
    }

    fn render(mut self, request: Request, encoding: Option<Encoding>, frames: &model::Frames, times: model::Times, frame: u64) -> Option<Content> {
        if let Some(key) = encoding {
            let mut encoded = vec![0; self.canvas.pixels.len()];
            encode_pixels(&mut encoded, &self.canvas.pixels, key.encoder()?);
            let runs = self.alpha.as_deref().map(|alpha| encode::drawn_runs(alpha, self.canvas.width));
            let dynamic_rows = dynamic_row_ranges(&self);
            return Some(Content::Copy(Box::new(Template { layout: self, times, encoded, dynamic_rows, runs })));
        }
        if let Some(graph) = &self.graph {
            graph.draw(&mut self.canvas, &frames.columns(graph.columns()), &times, self.scale);
        }
        if let Some(at) = self.frame_at {
            layout::frame_number(&mut self.canvas, at, self.tracking_64, frame);
        }
        let options = appearance();
        Some(Content::Blend(Arc::new(SampledPanel {
            pixels: encode::plane_pixels(&self.canvas, options.opacity(request.level), options.background(), self.alpha.as_deref()),
            placement: options.placement(&self.canvas, self.scale, request.output),
            size: (self.canvas.width as u32, self.canvas.height as u32),
        })))
    }
}

struct Worker {
    frames: mpsc::SyncSender<(u64, Request, Option<Encoding>)>,
    panel: Arc<arc_swap::ArcSwapOption<Panel>>,
}

impl Worker {
    fn spawn(ctx: &'static VkContext) -> Option<Self> {
        let (frames, input) = mpsc::sync_channel::<(u64, Request, Option<Encoding>)>(1024);
        let panel = Arc::new(arc_swap::ArcSwapOption::<Panel>::empty());
        let publish = Arc::clone(&panel);
        pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Background, "performance-hud", 0, move || {
            crate::topology::pin_background_worker();
            let mut stats = stats::Sampler::default();
            let mut frames = model::Frames::default();
            let mut load = load::Sampler::default();
            let mut frame = 0;
            while let Ok((now, request, encoding)) = input.recv() {
                let watched = request.level > Level::Mini;
                crate::frame_cost::watch(watched.then_some(ctx));
                if watched {
                    load.frame();
                } else {
                    load = load::Sampler::default();
                }
                if request.level == Level::Off {
                    publish.store(None);
                    stats = stats::Sampler::default();
                    frames = model::Frames::default();
                    continue;
                }
                frames.frame(now, request.shown, request.made);
                frame += 1;
                if publish.load().as_ref().is_some_and(|p| p.matches(request, encoding) && now.saturating_sub(p.built) < REFRESH_NS) {
                    continue;
                }
                let measurement = crate::frame::begin_hud_sample();
                let times = frames.times();
                let figures = layout::Stats {
                    load: load.read(times.frame_ms),
                    ..stats.gather(ctx, request.output, request.pq, request.level)
                };
                let layout = layout::lay_out(request.level, font::atlas_for_rows(request.output.1), &times, &figures);
                let content = layout.render(request, encoding, &frames, times, frame);
                publish.store(content.map(|content| Arc::new(Panel { request, encoding, built: now, content })));
                crate::frame::finish_hud_sample(measurement);
            }
        }).inspect_err(|error| tracing::warn!(%error, "performance HUD sampler unavailable")).ok()?;
        Some(Self { frames, panel })
    }
}

struct BenchmarkPanel {
    output: (u32, u32),
    layer: BenchmarkLayer,
    canvas: paint::Canvas,
    /// For a layer with no panel behind it: the only parts of the canvas that are copied.
    regions: Option<Arc<[VkBufferImageCopy2]>>,
}

pub use pengvin_core::hud::{Labels, TypingView};

#[derive(Default)]
pub struct Status {
    pub level: Level,
    pub capture_toggles: u8,
}

pub type OverlayDraw = Arc<dyn Fn(&Overlay) + Send + Sync>;

#[derive(Clone, Default)]
pub struct FrameInput {
    pub level: Level,
    pub overlay: Option<OverlayDraw>,
    pub controls: Option<OverlayDraw>,
    pub layer: BenchmarkLayer,
}

impl BenchmarkLayer {
    fn same_picture(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Curtain, Self::Curtain) => true,
            (Self::Landing(a, a_labels), Self::Landing(b, b_labels)) => Arc::ptr_eq(a, b) && a_labels == b_labels,
            (Self::PreparationError(a), Self::PreparationError(b)) => Arc::ptr_eq(a, b),
            (Self::Typing(a), Self::Typing(b)) => a == b,
            (Self::Results(a, a_export, a_focus, a_labels), Self::Results(b, b_export, b_focus, b_labels)) => {
                Arc::ptr_eq(a, b) && a_export == b_export && a_focus == b_focus && a_labels == b_labels
            }
            _ => false,
        }
    }
}

pub(crate) struct Hud {
    worker: Option<Worker>,
    worker_refused: bool,
    worker_on: bool,
    perf: Layer<Weak<SampledPanel>>,
    benchmark_panel: Option<BenchmarkPanel>,
    benchmark_uploaded: Vec<Option<Encoding>>,
    staging_gen: Vec<Option<u64>>,
    scratch: Vec<[u8; 3]>,
    regions: Option<Arc<[VkBufferImageCopy2]>>,
    built: Option<u64>,
    /// The benchmark layers' own staging, so their upload never rewrites or destroys the perf HUD's source.
    benchmark_staging: Vec<Option<VkBufferAlloc>>,
    frames: model::Frames,
    frame: u64,
    /// The panel on the card for the frames AMD shows of one present. Its commands run on the queue after the
    /// present's, so the next present's copy into it waits for them with a barrier.
    shown: Option<VkBufferAlloc>,
}

/// The panel `Hud::record_held` left on the card, for `copy` onto each frame shown.
pub(crate) struct Held {
    pub buffer: VkBuffer,
    pub place: Place,
    pub size: VkExtent2D,
    /// Only these regions of the panel are copied, placed from the panel's top-left texel; `None` copies all of it.
    pub regions: Option<Arc<[VkBufferImageCopy2]>>,
}

/// Panels `Hud::record_held` left on the card, copied over each frame shown: the F3 perf HUD.
#[derive(Default)]
pub(crate) struct HeldPanels {
    pub perf_hud: Option<Held>,
}

impl HeldPanels {
    pub(crate) fn iter(&self) -> impl Iterator<Item = &Held> {
        self.perf_hud.iter()
    }
}

/// Performance panels follow a corner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Place {
    Corner { corner: Corner, margin: u32 },
}

impl Place {
    /// The panel's top-left texel on an `output` picture; `None` when the picture cannot hold the panel there.
    pub(crate) fn at(self, size: VkExtent2D, output: (u32, u32)) -> Option<(u32, u32)> {
        match self {
            Self::Corner { corner, margin } => corner_offset(corner, margin, size, output),
        }
    }
}

/// A stretch of one row of a panel, in its pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Run {
    pub x: u32,
    pub y: u32,
    pub width: u32,
}

/// What `Hud::paint` left in a staging buffer.
struct Painted {
    buffer: VkBuffer,
    place: Place,
    size: VkExtent2D,
    regions: Option<Arc<[VkBufferImageCopy2]>>,
}

/// Where the panel's corner sits from the picture's, in pixels.
fn panel_margin(layout_scale: f32) -> u32 {
    (24.0 * layout_scale).round() as u32
}

/// A panel has few colours, and an HDR10 encode costs six `powf`: each colour is encoded once and then looked up,
/// until another colour takes its place in the table.
fn encode_pixels(dst: &mut [u32], src: &[[u8; 3]], encode: impl Fn([u8; 3]) -> u32) {
    let mut known = [(u32::MAX, 0); 1024]; // no colour has the top byte set
    for (texel, &[r, g, b]) in dst.iter_mut().zip(src) {
        let colour = u32::from_le_bytes([r, g, b, 0]);
        let entry = &mut known[(colour.wrapping_mul(0x9e37_79b1) >> 22) as usize];
        if entry.0 != colour {
            *entry = (colour, encode([r, g, b]));
        }
        *texel = entry.1;
    }
}

fn dynamic_row_ranges(layout: &layout::Layout) -> Vec<(usize, usize)> {
    let mut ranges = Vec::with_capacity(2);
    if let Some(graph) = &layout.graph {
        let (y0, y1) = graph.row_bounds(&layout.canvas, layout.scale);
        if y0 < y1 {
            ranges.push((y0, y1));
        }
    }
    if let Some(at) = layout.frame_at {
        let (y0, y1) = layout::frame_number_row_bounds(&layout.canvas, at);
        if y0 < y1 {
            ranges.push((y0, y1));
        }
    }
    ranges.sort_unstable_by_key(|&(y0, _)| y0);
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (y0, y1) in ranges {
        if let Some(last) = merged.last_mut()
            && y0 <= last.1
        {
            last.1 = last.1.max(y1);
        } else {
            merged.push((y0, y1));
        }
    }
    merged
}

/// What the present knows of the picture.
pub(crate) struct Picture {
    pub image: VkImage,
    pub extent: VkExtent2D,
    pub format: VkFormat,
    /// The image is HDR10 (ST 2084).
    pub pq: bool,
    /// With frame generation, the running count of frames it has shown.
    pub shown: Option<u64>,
    /// With our frame generation, the running count of frames made, real and generated.
    pub made: Option<u64>,
}

impl Picture {
    fn output(&self) -> (u32, u32) {
        (self.extent.width, self.extent.height)
    }

    fn encoding(&self) -> Encoding {
        Encoding(self.format, self.pq.then(|| crate::vk::hdr_settings::settings().ui_white.to_bits()))
    }

    fn request(&self, level: Level) -> Request {
        Request { level, output: self.output(), pq: self.pq, shown: self.shown, made: self.made }
    }
}

impl Hud {
    pub(crate) fn new(frames_in_flight: usize) -> Hud {
        Hud {
            worker: None,
            worker_refused: false,
            worker_on: false,
            perf: Layer::new(frames_in_flight),
            benchmark_panel: None,
            benchmark_uploaded: vec![None; frames_in_flight],
            staging_gen: vec![None; frames_in_flight],
            scratch: Vec::new(),
            regions: None,
            built: None,
            benchmark_staging: (0..frames_in_flight).map(|_| None).collect(),
            frames: model::Frames::default(),
            frame: 0,
            shown: None,
        }
    }

    fn sample(&mut self, ctx: &'static VkContext, now: u64, request: Request, encoding: Option<Encoding>) -> Option<Arc<Panel>> {
        let on = enabled(request.level);
        if !on && !self.worker_on {
            return None;
        }
        if self.worker.is_none() && !self.worker_refused {
            self.worker = Worker::spawn(ctx);
            self.worker_refused = self.worker.is_none();
        }
        let worker = self.worker.as_ref()?;
        let frame = if on { request } else { Request { level: Level::Off, ..request } };
        let missed = worker.frames.try_send((now, frame, encoding)).is_err();
        self.worker_on = on || missed;
        worker.panel.load_full().filter(|p| on && p.matches(request, encoding))
    }

    pub(crate) fn prepare(&mut self, pass: Pass, picture: &Picture, layer: &BenchmarkLayer, level: Level) {
        let ready = self.sample(pass.ctx, crate::frame::monotonic_ns(), picture.request(level), None);
        let panel = match (layer, ready.as_deref().map(|p| &p.content)) {
            (BenchmarkLayer::None, Some(Content::Blend(panel))) => Some(panel),
            _ => None,
        };
        self.staging_gen[pass.slot] = None;
        self.perf.panel(pass, panel);
    }

    pub(crate) fn plane(&self) -> Option<Plane<'_>> {
        self.perf.plane()
    }

    /// One presented frame: records the performance HUD's copy into `cmd`, which the caller has left with the image
    /// ready to present. The slot's fence must have been waited for.
    pub(crate) fn record(&mut self, ctx: &'static VkContext, cmd: VkCommandBuffer, slot: usize, picture: &Picture, input: &FrameInput) {
        let output = (picture.extent.width, picture.extent.height);
        if let Some(painted) = self.paint(ctx, slot, picture, input)
            && let Some(at) = painted.place.at(painted.size, output)
        {
            copy(ctx, cmd, painted.buffer, picture.image, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, at, painted.size, output, painted.regions.as_deref());
        }
    }

    /// One presented frame whose shown frames AMD draws later on the same queue: records the performance HUD's copy
    /// into its device-local buffer in `cmd`, for `copy` onto each of them. The slot's fence must have been waited for.
    pub(crate) fn record_held(&mut self, ctx: &'static VkContext, cmd: VkCommandBuffer, slot: usize, picture: &Picture, input: &FrameInput) -> HeldPanels {
        let perf_hud = self
            .paint(ctx, slot, picture, input)
            .and_then(|p| Self::copy_to_held(ctx, cmd, &mut self.shown, p, "performance HUD"));
        HeldPanels { perf_hud }
    }

    fn copy_to_held(
        ctx: &'static VkContext,
        cmd: VkCommandBuffer,
        shown: &mut Option<VkBufferAlloc>,
        painted: Painted,
        label: &str,
    ) -> Option<Held> {
        let Painted { buffer: staging, place, size, regions } = painted;
        let bytes = u64::from(size.width) * u64::from(size.height) * 4;
        if shown.as_ref().is_none_or(|b| b.size < bytes) {
            if let Some(small) = shown.take() {
                // AMD's frames of earlier presents may still read it; a bigger panel is rare (a new level or size).
                let _ = ctx.graphics_queue().wait_idle(ctx);
                drop(small);
            }
            let made = ctx.create_buffer(
                bytes,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                false,
            );
            match made {
                Ok(buffer) => *shown = Some(buffer),
                Err(e) => {
                    tracing::warn!("{label}: no buffer for the frames shown: {e}");
                    return None;
                }
            }
        }
        let held = shown.as_ref()?.buffer;
        let barrier = |src_stage, src_access, dst_stage, dst_access| {
            let memory = VkMemoryBarrier2::between((src_stage, src_access), (dst_stage, dst_access));
            // SAFETY: a barrier in a command buffer being recorded.
            unsafe { ctx.barriers(cmd, &[memory], &[], &[]) };
        };
        // The frames AMD showed of the last present read `held` via vkCmdCopyBufferToImage on this queue.
        barrier(VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        let region = VkBufferCopy { srcOffset: 0, dstOffset: 0, size: bytes };
        // SAFETY: both buffers hold `bytes`; outside a render pass.
        unsafe { (ctx.dev.cmd_copy_buffer)(cmd, staging, held, 1, &region) };
        barrier(VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        Some(Held { buffer: held, place, size, regions })
    }

    /// Counts the frame and paints the F3 performance HUD (if enabled) into its staging buffer for `slot`.
    fn paint(&mut self, ctx: &'static VkContext, slot: usize, picture: &Picture, input: &FrameInput) -> Option<Painted> {
        let now = crate::frame::monotonic_ns();
        self.frames.frame(now, picture.shown, picture.made);
        self.frame += 1;
        let encoding = picture.encoding();
        let panel = self.sample(ctx, now, picture.request(input.level), Some(encoding));
        panel.and_then(|p| self.paint_perf(ctx, slot, &p, encoding))
    }

    fn paint_perf(&mut self, ctx: &'static VkContext, slot: usize, ready: &Panel, encoding: Encoding) -> Option<Painted> {
        let Content::Copy(panel) = &ready.content else { return None };
        let encode = encoding.encoder()?;
        let output = ready.request.output;
        if self.built != Some(ready.built) {
            self.built = Some(ready.built);
            self.regions = panel.runs.as_ref().map(|runs| run_regions(runs, panel.layout.canvas.width as u32).into());
        }
        let still = &panel.layout.canvas;
        let place = Place::Corner { corner: appearance().look.corner, margin: panel_margin(panel.layout.scale) };
        let (width, height) = (still.width as u32, still.height as u32);
        place.at(VkExtent2D { width, height }, output)?; // the picture cannot hold this level

        let bytes = u64::from(width) * u64::from(height) * 4;
        let store = self.perf.staging(slot)?;
        let prev_mapped = store.as_ref().map(|b| b.mapped);
        let buffer = Self::buffer(ctx, store, bytes, "performance HUD")?;
        let buffer_recreated = prev_mapped != Some(buffer.mapped);
        // SAFETY: the buffer is mapped, host coherent and at least `bytes` long, and the card is
        // done with it: its slot's fence was waited for.
        let texels = unsafe { std::slice::from_raw_parts_mut(buffer.mapped.cast::<u32>(), still.pixels.len()) };
        if buffer_recreated || self.staging_gen[slot] != self.built {
            texels.copy_from_slice(&panel.encoded);
            self.staging_gen[slot] = self.built;
        }
        if !panel.dynamic_rows.is_empty() {
            if self.scratch.len() != still.pixels.len() {
                self.scratch.resize(still.pixels.len(), [0; 3]);
            }
            let row_w = still.width;
            for &(y0, y1) in &panel.dynamic_rows {
                let start = y0 * row_w;
                let end = y1 * row_w;
                self.scratch[start..end].copy_from_slice(&still.pixels[start..end]);
            }
            // This copy is not blended, so the background is not told apart.
            let mut canvas = paint::Canvas {
                width: still.width,
                height: still.height,
                pixels: std::mem::take(&mut self.scratch),
                atlas: still.atlas,
                surface: None,
            };
            panel.layout.live(&mut canvas, &self.frames, &panel.times, self.frame);
            self.scratch = canvas.pixels;
            for &(y0, y1) in &panel.dynamic_rows {
                let start = y0 * row_w;
                let end = y1 * row_w;
                encode_pixels(&mut texels[start..end], &self.scratch[start..end], encode);
            }
        }
        Some(Painted { buffer: buffer.buffer, place, size: VkExtent2D { width, height }, regions: self.regions.clone() })
    }

    pub(crate) fn record_benchmark(
        &mut self,
        ctx: &'static VkContext,
        cmd: VkCommandBuffer,
        slot: usize,
        picture: &Picture,
        layer: BenchmarkLayer,
    ) -> bool {
        if matches!(layer, BenchmarkLayer::None) {
            return false;
        }
        let encoding = picture.encoding();
        let Some(encode) = encoding.encoder() else {
            return false;
        };
        let output = (picture.extent.width, picture.extent.height);
        if self
            .benchmark_panel
            .as_ref()
            .is_none_or(|panel| panel.output != output || !panel.layer.same_picture(&layer))
        {
            let mut regions = None;
            let canvas = match &layer {
                BenchmarkLayer::Curtain => results::curtain(output),
                BenchmarkLayer::Landing(availability, labels) => layout::landing_hint(output, availability, *labels),
                BenchmarkLayer::PreparationError(reason) => {
                    layout::benchmark_hint(output, "Benchmark could not start", Some(reason))
                }
                BenchmarkLayer::Typing(view) => {
                    let (canvas, alpha) = layout::typing_panel(output, *view);
                    let runs = encode::drawn_runs(&alpha, canvas.width);
                    regions = Some(block_regions(&runs, canvas.width as u32).into());
                    canvas
                }

                BenchmarkLayer::Results(report, export, focus, labels) => {
                    results::paint(report, export, *focus, *labels, output)
                }
                BenchmarkLayer::None => unreachable!(),
            };
            self.benchmark_panel = Some(BenchmarkPanel {
                output,
                layer,
                canvas,
                regions,
            });
            self.benchmark_uploaded.fill(None);
        }
        let panel = self.benchmark_panel.as_ref().unwrap();
        let canvas = &panel.canvas;
        let bytes = canvas.pixels.len() as u64 * 4;
        let store = self.benchmark_staging.get_mut(slot);
        let Some(store) = store else {
            return false;
        };
        let Some(buffer) = Self::buffer(ctx, store, bytes, "performance HUD") else {
            return false;
        };
        if self.benchmark_uploaded[slot] != Some(encoding) {
            upload(buffer, canvas, encode);
            self.benchmark_uploaded[slot] = Some(encoding);
        }
        let (width, height) = (canvas.width as u32, canvas.height as u32);
        let offset = if matches!(panel.layer, BenchmarkLayer::Landing(..) | BenchmarkLayer::PreparationError(_)) {
            let margin = output.1 / 24;
            (margin.min(output.0 - width), (output.1 - height).saturating_sub(margin))
        } else if matches!(panel.layer, BenchmarkLayer::Typing(_)) {
            // Low in the middle, clear of the title's prompts in the corner.
            ((output.0 - width) / 2, (output.1 - height).saturating_sub(output.1 / 10))
        } else {
            ((output.0 - width) / 2, (output.1 - height) / 2)
        };
        copy(
            ctx,
            cmd,
            buffer.buffer,
            picture.image,
            VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            offset,
            VkExtent2D { width, height },
            output,
            panel.regions.as_deref(),
        );
        matches!(panel.layer, BenchmarkLayer::Curtain)
    }

    fn buffer<'a>(
        ctx: &'static VkContext,
        held: &'a mut Option<VkBufferAlloc>,
        bytes: u64,
        label: &str,
    ) -> Option<&'a VkBufferAlloc> {
        if held.as_ref().is_none_or(|b| b.size < bytes) {
            *held = None;
            let made = ctx.create_buffer(
                bytes,
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                false,
            );
            match made {
                Ok(buffer) => *held = Some(buffer),
                Err(e) => {
                    tracing::warn!("{label}: no staging buffer: {e}");
                    return None;
                }
            }
        }
        held.as_ref().filter(|b| !b.mapped.is_null())
    }

    /// The card must be idle.
    pub(crate) fn destroy(&mut self) {
        self.perf.destroy();
        self.benchmark_staging.clear();
        self.shown = None;
    }

    pub(crate) fn invalidate_upload(&mut self) {
        self.perf.invalidate();
    }
}

fn upload(buffer: &VkBufferAlloc, canvas: &paint::Canvas, encode: impl Fn([u8; 3]) -> u32) {
    // SAFETY: the mapped, coherent buffer holds the canvas and its slot fence has completed.
    let texels =
        unsafe { std::slice::from_raw_parts_mut(buffer.mapped.cast::<u32>(), canvas.pixels.len()) };
    let mut last = ([0; 3], encode([0; 3]));
    for (texel, &pixel) in texels.iter_mut().zip(&canvas.pixels) {
        if pixel != last.0 {
            last = (pixel, encode(pixel));
        }
        *texel = last.1;
    }
}

/// Copies the panel in `buffer` onto `image` at `offset`, leaving the image in `layout`: all of it, or only
/// `regions`, which carry their own place on the image.
#[allow(clippy::too_many_arguments)]
pub(crate) fn copy(
    ctx: &VkContext,
    cmd: VkCommandBuffer,
    buffer: VkBuffer,
    image: VkImage,
    layout: VkImageLayout,
    offset: (u32, u32),
    size: VkExtent2D,
    output: (u32, u32),
    regions: Option<&[VkBufferImageCopy2]>,
) {
    let Some(copies) = copies(offset, size, output, regions) else {
        return;
    };
    // With `run --profiling`: the cpu that recording the mini line's copy takes, a frame, and its region count.
    let _copying = regions.map(|regions| pengvin_probe::span!("hud: the mini line is copied onto a frame", regions.len()));
    let transition = |old, new, src_access, dst_access| {
        crate::vk::retile::cmd_transition_image(
            ctx,
            cmd,
            image,
            VK_IMAGE_ASPECT_COLOR_BIT,
            old,
            new,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            src_access,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            dst_access,
        );
    };
    transition(
        layout,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_ACCESS_2_MEMORY_WRITE_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT,
    );
    record_copies(ctx, cmd, buffer, image, copies.regions());
    transition(
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        layout,
        VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_ACCESS_2_MEMORY_READ_BIT,
    );
}

/// Records in `cmd` the upload of a `width` by `height` picture of DXGI `format` from `pixels`, through `staging`, into `current`
/// when it has that size and else into a new image; the image is left to be sampled, in `GENERAL`. The staging is one frame
/// slot's own and that slot's fence has been waited for, so no earlier copy still reads it. Whoever replaces `current` keeps it
/// until the frames that sample it are done.
#[allow(clippy::too_many_arguments)]
pub(crate) fn upload_layer(
    ctx: &'static VkContext,
    cmd: VkCommandBuffer,
    staging: &mut Option<VkBufferAlloc>,
    current: Option<&Arc<NativeImage>>,
    format: u32,
    (width, height): (u32, u32),
    pixels: &[u8],
    label: &str,
) -> Option<Arc<NativeImage>> {
    let buffer = Hud::buffer(ctx, staging, pixels.len() as u64, label)?;
    // SAFETY: `Hud::buffer` gave a mapped buffer of at least `pixels.len()` bytes that nothing else reads.
    unsafe { std::ptr::copy_nonoverlapping(pixels.as_ptr(), buffer.mapped, pixels.len()) };
    let (image, previous) = match current {
        Some(image) if (image.desc.width, image.desc.height) == (width, height) => (Arc::clone(image), VK_IMAGE_LAYOUT_GENERAL),
        _ => {
            let made = NativeImage::create(ctx, NativeImageDesc::tex2d(format, width, height, 1))
                .inspect_err(|error| tracing::warn!(%error, "{label}: image unavailable"))
                .ok()?;
            (Arc::new(made), VK_IMAGE_LAYOUT_UNDEFINED)
        }
    };
    let to = |old, new, src_stage, src_access, dst_stage, dst_access| {
        crate::vk::retile::cmd_transition_image(ctx, cmd, image.image, VK_IMAGE_ASPECT_COLOR_BIT,
            old, new, src_stage, src_access, dst_stage, dst_access);
    };
    to(previous, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
        VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    record_copy(ctx, cmd, buffer.buffer, image.image, (0, 0), VkExtent2D { width, height });
    to(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    Some(image)
}

fn record_copy(
    ctx: &VkContext,
    cmd: VkCommandBuffer,
    buffer: VkBuffer,
    image: VkImage,
    offset: (u32, u32),
    size: VkExtent2D,
) {
    record_copies(ctx, cmd, buffer, image, &[region(0, 0, offset, size)]);
}

/// A panel of `size` at `offset` lies inside an `output` picture.
fn fits(offset: (u32, u32), size: VkExtent2D, output: (u32, u32)) -> bool {
    u64::from(offset.0) + u64::from(size.width) <= u64::from(output.0)
        && u64::from(offset.1) + u64::from(size.height) <= u64::from(output.1)
}

/// What a copy of a panel records.
enum Copies {
    Whole(VkBufferImageCopy2),
    Only(Vec<VkBufferImageCopy2>),
}

impl Copies {
    fn regions(&self) -> &[VkBufferImageCopy2] {
        match self {
            Copies::Whole(region) => std::slice::from_ref(region),
            Copies::Only(regions) => regions,
        }
    }
}

/// The copy of a `size` panel at `offset` onto an `output` picture: all of it, or only `regions` (placed from
/// the panel's top-left texel), moved to `offset`; `None` when the picture cannot hold the panel or no region is
/// drawn.
fn copies(
    offset: (u32, u32),
    size: VkExtent2D,
    output: (u32, u32),
    regions: Option<&[VkBufferImageCopy2]>,
) -> Option<Copies> {
    if !fits(offset, size, output) {
        return None;
    }
    match regions {
        None => Some(Copies::Whole(region(0, 0, offset, size))),
        Some([]) => None,
        Some(regions) => Some(Copies::Only(
            regions
                .iter()
                .map(|region| {
                    let mut moved = *region;
                    moved.imageOffset.x += offset.0 as i32;
                    moved.imageOffset.y += offset.1 as i32;
                    moved
                })
                .collect(),
        )),
    }
}

/// A copy of `size` texels from `buffer_offset` in a buffer `row_length` texels wide (0: as wide as `size`)
/// to `offset` in the image.
fn region(buffer_offset: u64, row_length: u32, offset: (u32, u32), size: VkExtent2D) -> VkBufferImageCopy2 {
    VkBufferImageCopy2 {
        sType: VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2,
        pNext: None,
        bufferOffset: buffer_offset,
        bufferRowLength: row_length,
        bufferImageHeight: 0,
        imageSubresource: VkImageSubresourceLayers::single(VK_IMAGE_ASPECT_COLOR_BIT, 0, 0),
        imageOffset: VkOffset3D {
            x: offset.0 as i32,
            y: offset.1 as i32,
            z: 0,
        },
        imageExtent: VkExtent3D {
            width: size.width,
            height: size.height,
            depth: 1,
        },
    }
}

/// One copy region a run: its texels in a panel `width` texels wide, to the same place from the panel's
/// top-left texel (`copies` moves them to where the panel goes).
fn run_regions(runs: &[Run], width: u32) -> Vec<VkBufferImageCopy2> {
    runs.iter()
        .map(|run| {
            let texel = u64::from(run.y) * u64::from(width) + u64::from(run.x);
            region(texel * 4, width, (run.x, run.y), VkExtent2D { width: run.width, height: 1 })
        })
        .collect()
}

/// `run_regions` with fewer copies: a run that the row above also has, from the same column and as wide,
/// is one block with it. `runs` come a row at a time, top to bottom.
fn block_regions(runs: &[Run], width: u32) -> Vec<VkBufferImageCopy2> {
    // (x, y, width, height) of each block; `open` are the ones the last row reached.
    let mut blocks: Vec<(u32, u32, u32, u32)> = Vec::new();
    let mut open: Vec<usize> = Vec::new();
    let mut at = 0;
    while at < runs.len() {
        let y = runs[at].y;
        let mut reached = Vec::new();
        while at < runs.len() && runs[at].y == y {
            let run = &runs[at];
            let above = open.iter().copied().find(|&block| {
                let (x, top, w, h) = blocks[block];
                x == run.x && w == run.width && top + h == y
            });
            reached.push(match above {
                Some(block) => {
                    blocks[block].3 += 1;
                    block
                }
                None => {
                    blocks.push((run.x, y, run.width, 1));
                    blocks.len() - 1
                }
            });
            at += 1;
        }
        open = reached;
    }
    blocks
        .into_iter()
        .map(|(x, y, w, h)| {
            let texel = u64::from(y) * u64::from(width) + u64::from(x);
            region(texel * 4, width, (x, y), VkExtent2D { width: w, height: h })
        })
        .collect()
}

fn record_copies(ctx: &VkContext, cmd: VkCommandBuffer, buffer: VkBuffer, image: VkImage, regions: &[VkBufferImageCopy2]) {
    // SAFETY: outside a render pass, the buffer holds the regions and the regions are inside the image.
    unsafe { ctx.buffer_to_image(cmd, buffer, (image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL), &regions) };
}
