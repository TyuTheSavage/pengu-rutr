use super::VkError;
use super::context::{PushLayout, Sampler, VkContext};
use super::ffi::*;
use super::image::{NativeImage, RenderUse};
use pengvin_probe::Mutex;

pengvin_core::switch!(STACK_HDR = "dev.gpu.stack_hdr", NvidiaAndNvk, Launch,
    "Blends an unscaled interface onto its HDR scene and encodes both in one pass.");

pub mod floating;
pub mod grade;
mod layers;
pub(crate) mod warp;
pub(crate) use grade::Grade;
pub(crate) use layers::Over;

/// What a plane's values are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    /// sRGB-encoded BT.709 (DXGI_COLOR_SPACE_RGB_FULL_G22_NONE_P709).
    Srgb,
    /// PQ-encoded BT.2020 (DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020).
    Pq,
}

impl Space {
    /// A PresentX plane's DXGI color space; none for one that is not shown.
    pub fn from_dxgi(color_space: u32) -> Option<Self> {
        match color_space {
            0 => Some(Self::Srgb),
            12 => Some(Self::Pq),
            _ => None,
        }
    }
}

/// What a composer writes: sRGB-encoded BT.709, or HDR10 (PQ-encoded BT.2020) composed in linear light.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    Sdr,
    Hdr10,
}

impl Output {
    /// The output a present's planes are shown on: HDR10 when any of them is PQ.
    pub fn for_planes(planes: &[Plane]) -> Self {
        if planes.iter().any(|p| p.space == Space::Pq) { Self::Hdr10 } else { Self::Sdr }
    }
}

#[derive(Clone, Copy)]
pub struct Plane<'a> {
    pub image: &'a NativeImage,
    pub space: Space,
    pub source: Option<[i32; 4]>,
    pub placement: Option<[f32; 4]>,
    pub key: Option<[f32; 4]>,
    /// Keep UI colours even when this is the first or only plane, as on the splash and its prompt readback.
    pub ui_only: bool,
}

/// Normalize the title's PresentX list before taking the UI plane or a capture. Do not
/// reorder the splash's own planes: its keyed PQ prompt belongs above the background.
pub fn scene_first(planes: &mut [Plane]) {
    if let Some(scene) = planes.iter().position(|p| p.space == Space::Pq) {
        planes[..=scene].rotate_right(1);
    }
}

impl<'a> Plane<'a> {
    pub fn new(image: &'a NativeImage, space: Space) -> Self {
        Self { image, space, source: None, placement: None, key: None, ui_only: false }
    }

    pub fn ui(image: &'a NativeImage, space: Space) -> Self {
        Self { ui_only: true, ..Self::new(image, space) }
    }

    fn shape(&self) -> Shape {
        Shape {
            width: self.image.desc.width,
            height: self.image.desc.height,
            source: self.source,
            placement: self.placement,
        }
    }
}

pub(crate) struct HdrComposition<'a> {
    planes: Vec<Plane<'a>>,
    extent: VkExtent2D,
    hdr: Hdr,
}

#[derive(Clone, Copy)]
pub(crate) struct PerfHud<'a> {
    pub plane: Plane<'a>,
    pub query: Option<VkQueryPool>,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Overlays<'a> {
    pub mod_overlay: Option<PerfHud<'a>>,
    pub controls: Option<PerfHud<'a>>,
    pub perf_hud: Option<PerfHud<'a>>,
    pub layered: Option<PerfHud<'a>>,
    pub banners: &'a [Option<PerfHud<'a>>],
}

impl Overlays<'_> {
    fn is_empty(&self) -> bool {
        self.mod_overlay.is_none() && self.controls.is_none() && self.perf_hud.is_none() && self.layered.is_none()
            && self.banners.iter().all(Option::is_none)
    }
}

struct OverlayTimes {
    hud: Option<u64>,
    banners: u64,
}

#[derive(Clone, Copy)]
enum Hdr {
    Stack(VkPipeline),
    Grid((VkImage, VkImageView, VkExtent2D)),
    Unchanged,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Shape {
    pub width: u32,
    pub height: u32,
    pub source: Option<[i32; 4]>,
    pub placement: Option<[f32; 4]>,
}

impl Shape {
    fn rect(&self) -> [i32; 4] {
        self.source
            .unwrap_or([0, 0, self.width as i32, self.height as i32])
    }

    fn covers(&self, extent: VkExtent2D) -> bool {
        (self.width, self.height) == (extent.width, extent.height)
            && self.rect() == [0, 0, self.width as i32, self.height as i32]
            && self.spot() == [0.0, 0.0, 1.0, 1.0]
    }

    fn spot(&self) -> [f32; 4] {
        self.placement
            .unwrap_or([0.0, 0.0, 1.0, 1.0])
            .map(|f| f.clamp(0.0, 1.0))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Placed {
    pub viewport: VkViewport,
    pub uv: [f32; 4],
    pub footprint: [f32; 2],
}

// The first plane writes RGBA without blending or discarding. Its actual
// viewport decides whether the render area still needs black borders.
fn scene_load_op(first: Option<&Placed>, extent: VkExtent2D) -> u32 {
    if let Some(Placed { viewport: v, .. }) = first
        && v.x == 0.0 && v.y == 0.0
        && v.width == extent.width as f32 && v.height == extent.height as f32
    {
        VK_ATTACHMENT_LOAD_OP_DONT_CARE
    } else {
        VK_ATTACHMENT_LOAD_OP_CLEAR
    }
}

fn canvas(base: &Shape) -> Option<(f32, f32)> {
    let [sx0, sy0, sx1, sy1] = base.rect();
    let [left, top, right, bottom] = base.spot();
    let canvas = (
        (sx1 - sx0).unsigned_abs() as f32 / (right - left),
        (sy1 - sy0).unsigned_abs() as f32 / (bottom - top),
    );
    (canvas.0.is_finite() && canvas.1.is_finite() && canvas.0 > 0.0 && canvas.1 > 0.0)
        .then_some(canvas)
}

fn content(canvas: (f32, f32), extent: VkExtent2D) -> ((f32, f32), (f32, f32)) {
    let window = (extent.width as f32, extent.height as f32);
    let scale = (window.0 / canvas.0).min(window.1 / canvas.1);
    let size = ((canvas.0 * scale).round(), (canvas.1 * scale).round());
    let origin = (
        ((window.0 - size.0) / 2.0).floor(),
        ((window.1 - size.1) / 2.0).floor(),
    );
    (origin, size)
}

/// The title's picture in a window of `extent`: left, top, right and bottom as fractions, as
/// `content` places it. `None` when the first plane has no canvas.
pub(crate) fn picture_in(base: &Plane, extent: VkExtent2D) -> Option<[f32; 4]> {
    let (origin, size) = content(canvas(&base.shape())?, extent);
    let (w, h) = (extent.width as f32, extent.height as f32);
    (w > 0.0 && h > 0.0).then(|| {
        [origin.0 / w, origin.1 / h, (origin.0 + size.0) / w, (origin.1 + size.1) / h]
    })
}

/// The title's picture covers a window of `extent` whole, without bars.
pub(crate) fn fills(base: &Plane, extent: VkExtent2D) -> bool {
    let whole = [0.0, 0.0, 1.0, 1.0];
    base.shape().spot() == whole && picture_in(base, extent) == Some(whole)
}

/// From larp's `planes::place` (GIMZZY's build, after Darner; GPL-3.0-or-later).
fn spot_on(plane: &Shape, canvas: (f32, f32)) -> [f32; 4] {
    let spot = plane.spot();
    let [sx0, sy0, sx1, sy1] = plane.rect();
    let (pw, ph) = ((sx1 - sx0).unsigned_abs() as f32, (sy1 - sy0).unsigned_abs() as f32);
    if spot != [0.0, 0.0, 1.0, 1.0] || pw <= 0.0 || ph <= 0.0 {
        return spot;
    }
    let ratio = (pw / ph) / (canvas.0 / canvas.1);
    if (ratio - 1.0).abs() <= 0.01 {
        spot
    } else if ratio < 1.0 {
        let x = (1.0 - ratio) / 2.0;
        [x, 0.0, 1.0 - x, 1.0]
    } else {
        let y = (1.0 - 1.0 / ratio) / 2.0;
        [0.0, y, 1.0, 1.0 - y]
    }
}

fn keep_shapes() -> bool {
    crate::frame::listed_wide().is_some()
}

fn spots(planes: &[Shape], canvas: (f32, f32), keep: bool) -> impl Iterator<Item = (&Shape, [f32; 4])> {
    planes
        .iter()
        .enumerate()
        .map(move |(i, p)| {
        (p, if i == 0 || !keep { p.spot() } else { spot_on(p, canvas) })
    })
}

pub(crate) fn place(planes: &[Shape], extent: VkExtent2D) -> Vec<Option<Placed>> {
    place_keeping(planes, extent, keep_shapes())
}

fn place_keeping(planes: &[Shape], extent: VkExtent2D, keep: bool) -> Vec<Option<Placed>> {
    let Some(base) = planes.first() else {
        return Vec::new();
    };
    let Some(canvas) = canvas(base) else {
        return planes.iter().map(|_| None).collect();
    };
    let (origin, size) = content(canvas, extent);
    spots(planes, canvas, keep)
        .map(|(plane, [left, top, right, bottom])| {
            let (w, h) = (plane.width as f32, plane.height as f32);
            let [sx0, sy0, sx1, sy1] = plane.rect().map(|v| v as f32);
            let viewport = VkViewport {
                x: origin.0 + left * size.0,
                y: origin.1 + top * size.1,
                width: (right - left) * size.0,
                height: (bottom - top) * size.1,
                minDepth: 0.0,
                maxDepth: 1.0,
            };
            (viewport.width > 0.0 && viewport.height > 0.0 && w > 0.0 && h > 0.0).then_some(
                Placed {
                    viewport,
                    uv: [sx0 / w, sy0 / h, sx1 / w, sy1 / h],
                    footprint: [
                        (sx1 - sx0).abs() / viewport.width,
                        (sy1 - sy0).abs() / viewport.height,
                    ],
                },
            )
        })
        .collect()
}

pub(crate) fn grid(planes: &[Shape], limit: u32) -> Option<VkExtent2D> {
    let canvas = canvas(planes.first()?)?;
    let density = spots(planes, canvas, keep_shapes())
        .map(|(plane, [left, top, right, bottom])| {
            let [sx0, sy0, sx1, sy1] = plane.rect();
            let across = (sx1 - sx0).unsigned_abs() as f32 / ((right - left) * canvas.0);
            let down = (sy1 - sy0).unsigned_abs() as f32 / ((bottom - top) * canvas.1);
            across.max(down)
        })
        .filter(|d| d.is_finite())
        .fold(0.0f32, f32::max);
    let scale = density
        .min(limit as f32 / canvas.0)
        .min(limit as f32 / canvas.1);
    let (width, height) = ((canvas.0 * scale).round(), (canvas.1 * scale).round());
    (width >= 1.0 && height >= 1.0).then_some(VkExtent2D {
        width: width as u32,
        height: height as u32,
    })
}

/// Whether a lone PQ plane can be written to the target as it is instead of decoded to the
/// grid and encoded back: only a texel-for-texel cover in the target's own format keeps every code.
pub(crate) fn pq_unchanged(
    shape: &Shape,
    format: VkFormat,
    key: Option<[f32; 4]>,
    target: VkFormat,
    extent: VkExtent2D,
) -> bool {
    key.is_none()
        && format == target
        && shape.covers(extent)
}

const GRID_FORMAT: VkFormat = VK_FORMAT_A2B10G10R10_UNORM_PACK32;

pub use super::image::RenderImage as Grid;

impl Grid {
    pub fn target(&self) -> (VkImage, VkImageView) {
        (self.image, self.view)
    }

    pub fn capture(ctx: &'static VkContext, extent: VkExtent2D) -> Result<Self, VkError> {
        Self::make(ctx, [extent.width, extent.height], VK_FORMAT_R8G8B8A8_UNORM, RenderUse::Capture)
    }

    fn extent(&self) -> VkExtent2D {
        VkExtent2D { width: self.size[0], height: self.size[1] }
    }
}

#[derive(Default)]
struct Grids {
    held: Option<Grid>,
    refused: Option<VkExtent2D>,
}

const WRITTEN: VkMemoryBarrier2 = VkMemoryBarrier2::between(
    (VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT),
    (VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT),
);

const COLOR: VkImageSubresourceRange = VkImageSubresourceRange::whole(VK_IMAGE_ASPECT_COLOR_BIT, 1, 1);

fn transition(
    image: VkImage,
    from: (VkImageLayout, VkFlags64, VkFlags64),
    to: (VkImageLayout, VkFlags64, VkFlags64),
) -> VkImageMemoryBarrier2 {
    VkImageMemoryBarrier2::transition(image, COLOR, from, to)
}

/// `frame` (in its layout) copied whole into `output`, which is then left as `to` says; `frame` goes back to its layout.
pub(crate) fn copy_shown(
    ctx: &VkContext,
    cmd: VkCommandBuffer,
    frame: (VkImage, VkImageLayout),
    output: (VkImage, (VkImageLayout, VkFlags64, VkFlags64)),
    extent: VkExtent2D,
) {
    let (image, to) = output;
    let held = (frame.1, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    let source = (VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    let target = (VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    let barrier = |images: &[VkImageMemoryBarrier2]| {
        unsafe { ctx.barriers(cmd, &[], &[], images) };
    };
    // The output's old contents are not wanted: the copy writes all of it.
    let fresh = (VK_IMAGE_LAYOUT_UNDEFINED, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_NONE);
    barrier(&[transition(frame.0, held, source), transition(image, fresh, target)]);
    let whole = VkImageSubresourceLayers::single(VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
    let region = VkImageCopy2::whole(whole, whole, [extent.width, extent.height, 1]);
    unsafe { ctx.copy_image(cmd, (frame.0, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL), (image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL), &[region]) };
    barrier(&[transition(frame.0, source, held), transition(image, target, to)]);
}

/// Indexed by onto (0 the target, 1 the grid), over (drawn over the planes beneath), the plane's space (`Space as
/// usize`), whether its view is sRGB, and the filter.
type Pipelines = [[[[[VkPipeline; FILTER_SLOTS]; 2]; 2]; 2]; 2];

/// The scene pipelines that apply the Colour Filter, for the output and the intermediate grid (an HDR10 output has the
/// grid only), indexed by space, sRGB view and filter.
type Graded = [[[VkPipeline; FILTER_SLOTS]; 2]; 2];

pub struct Composer {
    ctx: &'static VkContext,
    format: VkFormat,
    output: Output,
    grid_format: VkFormat,
    layout: PushLayout,
    _sampler: Sampler<'static>,
    pipelines: Pipelines,
    graded: [Graded; 2],
    /// Whether `colour.toml` asks for a correction at all: the corrected pipelines exist only then.
    can_correct: bool,
    colour_filter: &'static std::sync::atomic::AtomicBool,
    unchanged: VkPipeline,
    stacked: [[VkPipeline; 2]; 2],
    combine: VkPipeline,
    staging: Mutex<Grids>,
    phase_layers: Mutex<Vec<Grids>>,
    limit: u32,
    grids: Mutex<Grids>,
}

#[repr(C)]
struct Push {
    uv: [f32; 4],
    footprint: [f32; 2],
    size: [f32; 2],
    key: [f32; 4],
}

const PUSH_STAGES: VkFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

enum Composition {
    Legacy,
    PreserveNativeSdr,
    Scene,
}

impl Composer {
    pub fn new(ctx: &'static VkContext, format: VkFormat, output: Output) -> Result<Self, VkError> {
        let grade = Grade::asked().map(Grade::constants);
        Self::create(ctx, format, output, grade, &grade::ENABLED)
    }

    #[cfg(feature = "frame-work")]
    pub fn capture_grade() -> Option<[u32; 7]> {
        grade::enabled().then(Grade::asked).flatten().map(Grade::constants)
    }

    #[cfg(feature = "frame-work")]
    pub fn for_layers(ctx: &'static VkContext, grade: Option<[u32; 7]>) -> Result<Self, VkError> {
        static FIXED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
        if grade.is_some_and(|g| g.into_iter().map(f32::from_bits).any(|v| !v.is_finite() || v.abs() > 16.0)) {
            return Err(VkError::InvalidArgument("invalid recorded colour correction".into()));
        }
        Self::create(ctx, VK_FORMAT_R8G8B8A8_UNORM, Output::Sdr, grade, &FIXED)
    }

    fn sampler(ctx: &'static VkContext, filter: u32) -> Result<Sampler<'static>, VkError> {
        let sampler_info = VkSamplerCreateInfo {
            sType: VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            magFilter: filter,
            minFilter: filter,
            mipmapMode: VK_SAMPLER_MIPMAP_MODE_NEAREST,
            addressModeU: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            addressModeV: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            addressModeW: VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
            mipLodBias: 0.0,
            anisotropyEnable: VK_FALSE,
            maxAnisotropy: 1.0,
            compareEnable: VK_FALSE,
            compareOp: 0,
            minLod: 0.0,
            maxLod: 0.0,
            borderColor: VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
            unnormalizedCoordinates: VK_FALSE,
        };
        ctx.sampler(&sampler_info)
    }

    fn create(
        ctx: &'static VkContext,
        format: VkFormat,
        output: Output,
        grade: Option<[u32; 7]>,
        colour_filter: &'static std::sync::atomic::AtomicBool,
    ) -> Result<Self, VkError> {
        let sampler = Self::sampler(ctx, VK_FILTER_LINEAR)?;
        let bindings = [0, 1].map(|binding| VkDescriptorSetLayoutBinding {
            binding,
            descriptorType: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            descriptorCount: 1,
            stageFlags: VK_SHADER_STAGE_FRAGMENT_BIT,
            pImmutableSamplers: &sampler.raw,
        });
        let range = VkPushConstantRange {
            stageFlags: PUSH_STAGES,
            offset: 0,
            size: size_of::<Push>() as u32,
        };
        let layout = ctx.push_layout(&bindings, &[range])?;
        let mut this = Self {
            ctx,
            format,
            output,
            grid_format: match output {
                Output::Sdr => GRID_FORMAT,
                Output::Hdr10 => VK_FORMAT_R16G16B16A16_SFLOAT,
            },
            layout,
            _sampler: sampler,
            pipelines: [[[[[VK_NULL_HANDLE; FILTER_SLOTS]; 2]; 2]; 2]; 2],
            graded: [[[[VK_NULL_HANDLE; FILTER_SLOTS]; 2]; 2]; 2],
            can_correct: grade.is_some(),
            colour_filter,
            unchanged: VK_NULL_HANDLE,
            stacked: [[VK_NULL_HANDLE; 2]; 2],
            combine: VK_NULL_HANDLE,
            staging: Mutex::new(Grids::default()),
            phase_layers: Mutex::new(Vec::new()),
            limit: ctx.properties.limits.max_image_dimension2_d,
            grids: Mutex::new(Grids::default()),
        };
        let vertex = ctx.shader(&builtin!("quad"))?;
        match output {
            Output::Sdr => this.build_planes(vertex.raw, &[(0, this.format), (1, this.grid_format)], grade),
            Output::Hdr10 => this.build_hdr10(vertex.raw, grade),
        }?;
        let combine = match output {
            Output::Hdr10 => builtin!("combine_hdr"),
            Output::Sdr => builtin!("combine"),
        };
        this.combine = this.pipeline(vertex.raw, &combine, [], false, format)?;
        Ok(this)
    }

    /// A pipeline for a plane of `space` with the transfer this composer's output gives it, drawn over what is beneath
    /// or not: an SDR plane drawn over is premultiplied, a PQ one is not.
    fn plane_pipeline(
        &self,
        vertex: VkShaderModule,
        (space, over, srgb, filter): (Space, bool, bool, Filter),
        format: VkFormat,
        grade: Option<[u32; 7]>,
    ) -> Result<VkPipeline, VkError> {
        let white = super::hdr_settings::settings().ui_white;
        let [r, g, b, highlights, saturation, vibrance, contrast] = grade.unwrap_or([0; 7]);
        let constants = [
            srgb as u32,
            over as u32,
            (space == Space::Pq) as u32,
            (self.output == Output::Sdr) as u32,
            matches!(filter, Filter::Aligned(_)) as u32,
            (white / 100.0).to_bits(),
            (100.0 / white).to_bits(),
            grade.is_some() as u32,
            r, g, b, highlights, saturation, vibrance, contrast,
        ];
        self.pipeline(vertex, &filter.shader(), constants, over && filter != Filter::Stack, format)
    }

    /// The planes' pipelines onto the grid (`onto` 1), and for SDR onto the target too.
    fn build_planes(&mut self, vertex: VkShaderModule, onto: &[(usize, VkFormat)], grade: Option<[u32; 7]>) -> Result<(), VkError> {
        for &(at, format) in onto {
            for over in [false, true] {
                for space in [Space::Srgb, Space::Pq] {
                    // A PQ plane's values are codes: never read through an sRGB view.
                    let views: &[bool] = if space == Space::Srgb { &[false, true] } else { &[false] };
                    for &srgb in views {
                        for (i, filter) in plane_filters(self.output == Output::Hdr10).enumerate() {
                            self.pipelines[at][usize::from(over)][space as usize][usize::from(srgb)][i] =
                                self.plane_pipeline(vertex, (space, over, srgb, filter), format, None)?;
                            if !over && grade.is_some() {
                                self.graded[at][space as usize][usize::from(srgb)][i] =
                                    self.plane_pipeline(vertex, (space, over, srgb, filter), format, grade)?;
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The planes are drawn onto the linear grid before it is encoded onto the target.
    fn build_hdr10(&mut self, vertex: VkShaderModule, grade: Option<[u32; 7]>) -> Result<(), VkError> {
        self.build_planes(vertex, &[(1, self.grid_format)], grade)?;
        self.pipelines[0][0][0][0][0] = self.plane_pipeline(
            vertex, (Space::Srgb, false, false, Filter::Bilinear), self.format, None,
        )?;
        self.unchanged = self.pipeline(vertex, &builtin!("unchanged"), [], false, self.format)?;
        if STACK_HDR.on() && self.ctx.properties.vendor_id == pengvin_core::gpu::NVIDIA {
            for correction in std::iter::once(None).chain(grade.map(Some)) {
                for srgb in [false, true] {
                    let settings = (Space::Srgb, true, srgb, Filter::Stack);
                    let pipeline = self.plane_pipeline(vertex, settings, self.format, correction);
                    self.stacked[usize::from(correction.is_some())][usize::from(srgb)] = match pipeline {
                        Ok(pipeline) => pipeline,
                        Err(why) => {
                            tracing::warn!(?why, "using the HDR grid instead of the single pass");
                            VK_NULL_HANDLE
                        }
                    };
                }
            }
        }
        Ok(())
    }

    pub fn format(&self) -> VkFormat {
        self.format
    }

    fn pipeline<const N: usize>(
        &self,
        vertex: VkShaderModule,
        fragment: &[u32],
        constants: [u32; N],
        over: bool,
        format: VkFormat,
    ) -> Result<VkPipeline, VkError> {
        self.layout.screen_pipeline(vertex, fragment, constants, over, format, "the frame composed for the window")
    }

    fn grid(&self, want: VkExtent2D) -> Option<(VkImage, VkImageView, VkExtent2D)> {
        self.intermediate(&self.grids, want, self.grid_format)
    }

    pub(super) fn phase_layer(&self, index: usize, want: VkExtent2D) -> Option<(VkImage, VkImageView)> {
        let format = match self.output {
            Output::Sdr => self.format,
            Output::Hdr10 => self.grid_format,
        };
        let mut layers = self.phase_layers.lock().unwrap_or_else(|e| e.into_inner());
        if layers.len() <= index {
            layers.resize_with(index + 1, Grids::default);
        }
        let slot = &mut layers[index];
        let covers = |g: &Grid| g.extent().width >= want.width && g.extent().height >= want.height;
        if let Some(g) = slot.held.as_ref().filter(|g| covers(g)) {
            return Some((g.image, g.view));
        }
        if slot.refused == Some(want) {
            return None;
        }
        let extent = slot.held.as_ref().map_or(want, |g| VkExtent2D {
            width: g.extent().width.max(want.width),
            height: g.extent().height.max(want.height),
        });
        if slot.held.is_some() {
            let _ = self.ctx.graphics_queue().wait_idle(self.ctx);
            let _ = self.ctx.compute_queue().wait_idle(self.ctx);
            slot.held = None;
        }
        match Grid::make(self.ctx, [extent.width, extent.height], format, RenderUse::Composite) {
            Ok(g) => {
                let made = (g.image, g.view);
                slot.held = Some(g);
                slot.refused = None;
                Some(made)
            }
            Err(why) => {
                tracing::warn!(?why, index, width = extent.width, height = extent.height,
                    "the moving-HUD phase layer could not be made");
                slot.refused = Some(want);
                None
            }
        }
    }

    fn intermediate(&self, grids: &Mutex<Grids>, want: VkExtent2D, format: VkFormat) -> Option<(VkImage, VkImageView, VkExtent2D)> {
        let mut grids = grids.lock().unwrap_or_else(|e| e.into_inner());
        let covers = |g: &Grid| g.extent().width >= want.width && g.extent().height >= want.height;
        if let Some(g) = grids.held.as_ref().filter(|g| covers(g)) {
            return Some((g.image, g.view, g.extent()));
        }
        if grids.refused == Some(want) {
            return None;
        }
        let extent = grids.held.as_ref().map_or(want, |g| VkExtent2D {
            width: g.extent().width.max(want.width),
            height: g.extent().height.max(want.height),
        });
        if grids.held.is_some() {
            let _ = self.ctx.graphics_queue().wait_idle(self.ctx);
            grids.held = None;
        }
        match Grid::make(self.ctx, [extent.width, extent.height], format, RenderUse::Composite) {
            Ok(g) => {
                let made = (g.image, g.view, g.extent());
                grids.held = Some(g);
                grids.refused = None;
                Some(made)
            }
            Err(why) => {
                tracing::warn!(
                    ?why,
                    width = extent.width,
                    height = extent.height,
                    "the intermediate composition image could not be made"
                );
                grids.refused = Some(want);
                None
            }
        }
    }

    fn barrier(
        &self,
        cmd: VkCommandBuffer,
        memory: Option<&VkMemoryBarrier2>,
        images: &[VkImageMemoryBarrier2],
    ) {
        unsafe { self.ctx.barriers(cmd, memory.copied().as_slice(), &[], images) };
    }

    fn begin(&self, cmd: VkCommandBuffer, view: VkImageView, extent: VkExtent2D, load_op: u32) {
        self.begin_clearing(cmd, view, extent, load_op, 1.0);
    }

    fn begin_clearing(&self, cmd: VkCommandBuffer, view: VkImageView, extent: VkExtent2D, load_op: u32, alpha: f32) {
        let area = VkRect2D {
            offset: VkOffset2D { x: 0, y: 0 },
            extent,
        };
        let attachment = VkRenderingAttachmentInfo {
            sType: VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
            pNext: std::ptr::null(),
            imageView: view,
            imageLayout: VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            resolveMode: VK_RESOLVE_MODE_NONE,
            resolveImageView: VK_NULL_HANDLE,
            resolveImageLayout: VK_IMAGE_LAYOUT_UNDEFINED,
            loadOp: load_op,
            storeOp: VK_ATTACHMENT_STORE_OP_STORE,
            clearValue: VkClearValue {
                color: VkClearColorValue { float32: [0.0, 0.0, 0.0, alpha] },
            },
        };
        let rendering = VkRenderingInfo {
            sType: VK_STRUCTURE_TYPE_RENDERING_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            renderArea: area,
            layerCount: 1,
            viewMask: 0,
            colorAttachmentCount: 1,
            pColorAttachments: &attachment,
            pDepthAttachment: std::ptr::null(),
            pStencilAttachment: std::ptr::null(),
        };
        unsafe {
            (self.ctx.dev.cmd_begin_rendering)(cmd, &rendering);
            (self.ctx.dev.cmd_set_scissor)(cmd, 0, 1, &area);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw(
        &self,
        cmd: VkCommandBuffer,
        pipeline: VkPipeline,
        view: VkImageView,
        layout: VkImageLayout,
        size: (u32, u32),
        placed: &Placed,
        key: Option<[f32; 4]>,
    ) {
        self.bind_texture(cmd, 0, view, layout);
        let ctx = self.ctx;
        let push = Push {
            uv: placed.uv,
            footprint: placed.footprint,
            size: [size.0 as f32, size.1 as f32],
            key: key.unwrap_or([0.0; 4]),
        };
        unsafe {
            (ctx.dev.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            (ctx.dev.cmd_push_constants)(
                cmd,
                self.layout.raw,
                PUSH_STAGES,
                0,
                size_of::<Push>() as u32,
                (&raw const push).cast(),
            );
            (ctx.dev.cmd_set_viewport)(cmd, 0, 1, &placed.viewport);
            (ctx.dev.cmd_draw)(cmd, 4, 1, 0, 0);
        }
    }

    fn bind_texture(&self, cmd: VkCommandBuffer, binding: u32, view: VkImageView, layout: VkImageLayout) {
        let image = VkDescriptorImageInfo {
            sampler: VK_NULL_HANDLE,
            imageView: view,
            imageLayout: layout,
        };
        let write = VkWriteDescriptorSet {
            sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            pNext: std::ptr::null(),
            dstSet: VK_NULL_HANDLE,
            dstBinding: binding,
            dstArrayElement: 0,
            descriptorCount: 1,
            descriptorType: VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            pImageInfo: &image,
            pBufferInfo: std::ptr::null(),
            pTexelBufferView: std::ptr::null(),
        };
        unsafe { self.layout.write(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, &[write]) };
    }

    fn draw_planes(
        &self,
        cmd: VkCommandBuffer,
        onto: usize,
        planes: &[Plane],
        placed: &[Option<Placed>],
    ) {
        for (k, (plane, placed)) in planes.iter().zip(placed).enumerate() {
            if let Some(placed) = placed {
                self.draw_plane(cmd, onto, k > 0, plane, placed);
            }
        }
    }

    /// Whether the scene is drawn through the Colour Filter's correction now.
    fn correcting(&self, plane: &Plane) -> bool {
        !plane.ui_only && self.can_correct && self.colour_filter.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// `over`: drawn over the planes beneath (every plane but the first): blended, and an SDR one premultiplied. How
    /// its values are read is its space's, whatever its place.
    fn draw_plane(&self, cmd: VkCommandBuffer, onto: usize, over: bool, plane: &Plane, placed: &Placed) {
        let srgb = plane.space == Space::Srgb && plane.image.format_info.is_srgb;
        let sampling = plane_filter(self.output == Output::Hdr10, plane.image, placed);
        // Grade the scene before blending the HUD, including when both planes share a scaling grid.
        let graded = self.graded[onto][plane.space as usize][usize::from(srgb)][sampling];
        let pipeline = if !over && graded != VK_NULL_HANDLE && self.correcting(plane) {
            graded
        } else {
            self.pipelines[onto][usize::from(over)][plane.space as usize][usize::from(srgb)][sampling]
        };
        self.draw(
            cmd,
            pipeline,
            plane.image.default_view,
            VK_IMAGE_LAYOUT_GENERAL,
            (plane.image.desc.width, plane.image.desc.height),
            placed,
            plane.key,
        );
    }

    /// The planes alone, as the title shows them, without PengVIn's menu: what a capture of the title reads.
    pub fn record_alone(
        &self,
        cmd: VkCommandBuffer,
        planes: &[Plane],
        target: (VkImage, VkImageView),
        extent: VkExtent2D,
        final_layout: VkImageLayout,
    ) {
        let (image, view) = target;
        self.record_into(cmd, planes, image, view, extent, final_layout, Composition::PreserveNativeSdr, None,
            Overlays::default());
    }

    fn stack_hdr(&self, planes: &[Plane], extent: VkExtent2D) -> Option<VkPipeline> {
        let [scene, hud] = planes else { return None };
        let pipeline = self.stacked[usize::from(self.correcting(scene))][usize::from(hud.image.format_info.is_srgb)];
        if pipeline == VK_NULL_HANDLE || scene.space != Space::Pq || hud.space != Space::Srgb
            || scene.key.is_some_and(|key| key[3] > 0.0)
        {
            return None;
        }
        let whole = Placed {
            viewport: VkViewport {
                x: 0.0, y: 0.0, width: extent.width as f32, height: extent.height as f32,
                minDepth: 0.0, maxDepth: 1.0,
            },
            uv: [0.0, 0.0, 1.0, 1.0],
            footprint: [1.0, 1.0],
        };
        planes.iter().all(|plane| {
            plane.shape().covers(extent) && plane_filter(true, plane.image, &whole) == TEXEL_SLOT
        }).then_some(pipeline)
    }

    /// An HDR10 composition of `planes`, whatever their spaces, in their order.
    pub(crate) fn prepare_hdr10<'a>(
        &self,
        planes: &[Plane<'a>],
        extent: VkExtent2D,
    ) -> Result<HdrComposition<'a>, VkError> {
        if let Some(pipeline) = self.stack_hdr(planes, extent) {
            return Ok(HdrComposition { planes: planes.to_vec(), extent, hdr: Hdr::Stack(pipeline) });
        }
        let lone = match planes {
            [plane]
                if plane.space == Space::Pq
                    && pq_unchanged(&plane.shape(), plane.image.format_info.vk_format, plane.key, self.format, extent) =>
            {
                Some(*plane)
            }
            _ => None,
        };
        // The Colour Filter corrects on the grid, so it takes a lone plane off the shortcut. With no grid to draw on
        // that plane goes out as the title made it.
        let grid = if lone.is_none_or(|plane| self.correcting(&plane)) { self.grid(extent) } else { None };
        match (grid, lone) {
            (Some(grid), _) => Ok(HdrComposition { planes: planes.to_vec(), extent, hdr: Hdr::Grid(grid) }),
            (None, Some(plane)) => Ok(HdrComposition { planes: vec![plane], extent, hdr: Hdr::Unchanged }),
            (None, None) => Err(VkError::Unsupported("HDR10 linear composition image is unavailable".into())),
        }
    }

    fn draws_directly(&self, planes: &[Plane], shapes: &[Shape], placed: &[Option<Placed>]) -> bool {
        matches!(self.format, VK_FORMAT_B8G8R8A8_UNORM | VK_FORMAT_R8G8B8A8_UNORM)
            && planes.len() == 2
            && planes.iter().all(|p| p.space == Space::Srgb && p.image.desc.dxgi_format == 28)
            && shapes[0].rect() == [0, 0, shapes[0].width as i32, shapes[0].height as i32]
            && shapes[0].spot() == [0.0, 0.0, 1.0, 1.0]
            && placed[0].is_some_and(|p| {
                p.footprint == [1.0, 1.0]
                    || crisp_reduction([shapes[0].width, shapes[0].height], &p)
            })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_with_overlays(
        &self,
        cmd: VkCommandBuffer,
        planes: &[Plane],
        (target, view, final_layout): (VkImage, VkImageView, VkImageLayout),
        extent: VkExtent2D,
        sdr_output: bool,
        hdr: Option<&HdrComposition<'_>>,
        overlays: Overlays<'_>,
    ) -> Option<u64> {
        let planes = hdr.map_or(planes, |prepared| prepared.planes.as_slice());
        let extent = hdr.map_or(extent, |prepared| prepared.extent);
        let mode = if sdr_output { Composition::PreserveNativeSdr } else { Composition::Legacy };
        self.record_into(cmd, planes, target, view, extent, final_layout,
            mode, hdr.map(|prepared| prepared.hdr), overlays)
    }

    fn draw_overlays(&self, cmd: VkCommandBuffer, onto: usize, extent: VkExtent2D, overlays: Overlays<'_>) -> OverlayTimes {
        let draw = |overlay| self.draw_overlay(cmd, onto, extent, overlay);
        if let Some(layer) = overlays.mod_overlay {
            draw(layer);
        }
        if let Some(layer) = overlays.controls {
            draw(layer);
        }
        let hud = overlays.perf_hud.map(draw);
        if let Some(layer) = overlays.layered {
            draw(layer);
        }
        let banners = overlays.banners.iter().flatten().copied().map(draw).sum();
        OverlayTimes { hud, banners }
    }

    fn draw_overlay(&self, cmd: VkCommandBuffer, onto: usize, extent: VkExtent2D, hud: PerfHud<'_>) -> u64 {
        let cpu = std::time::Instant::now();
        let [left, top, right, bottom] = hud.plane.placement.expect("HUD placement");
        let width = ((right - left) * extent.width as f32).round();
        let height = ((bottom - top) * extent.height as f32).round();
        let image = hud.plane.image;
        let size = (image.desc.width, image.desc.height);
        let [sx0, sy0, sx1, sy1] = hud.plane.shape().rect().map(|v| v as f32);
        let placed = Placed {
            viewport: VkViewport {
                x: (left * extent.width as f32).round(),
                y: (top * extent.height as f32).round(),
                width,
                height,
                minDepth: 0.0,
                maxDepth: 1.0,
            },
            uv: [
                sx0 / size.0 as f32,
                sy0 / size.1 as f32,
                sx1 / size.0 as f32,
                sy1 / size.1 as f32,
            ],
            footprint: [(sx1 - sx0) / width, (sy1 - sy0) / height],
        };
        let stamp = |index| {
            if let Some(pool) = hud.query {
                unsafe { (self.ctx.dev.cmd_write_timestamp2)(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, pool, index) };
            }
        };
        let sampling = plane_filter(onto == 1 && self.output == Output::Hdr10, image, &placed);
        stamp(2);
        self.draw(cmd, self.pipelines[onto][1][Space::Srgb as usize][0][sampling], image.default_view,
            VK_IMAGE_LAYOUT_GENERAL, size, &placed, None);
        stamp(3);
        cpu.elapsed().as_nanos() as u64
    }

    #[allow(clippy::too_many_arguments)]
    fn record_into(
        &self,
        cmd: VkCommandBuffer,
        planes: &[Plane],
        target: VkImage,
        view: VkImageView,
        extent: VkExtent2D,
        final_layout: VkImageLayout,
        mode: Composition,
        mut hdr: Option<Hdr>,
        mut overlays: Overlays<'_>,
    ) -> Option<u64> {
        if matches!(hdr, Some(Hdr::Unchanged | Hdr::Stack(_))) && !overlays.is_empty() {
            if let Some(grid) = self.grid(extent) {
                hdr = Some(Hdr::Grid(grid));
            } else {
                overlays = Overlays::default();
            }
        }
        let mut hud_cpu_ns = None;
        let shapes: Vec<_> = planes.iter().map(Plane::shape).collect();
        let placed = place(&shapes, extent);
        let shrunk = placed
            .iter()
            .flatten()
            .any(|p| p.footprint[0] > 1.0 || p.footprint[1] > 1.0);
        let direct = match mode {
            Composition::Legacy => false,
            Composition::Scene => true,
            Composition::PreserveNativeSdr => self.draws_directly(planes, &shapes, &placed),
        };
        let composed = if let Some(Hdr::Grid(hdr_grid)) = hdr {
            Some((None, extent, hdr_grid))
        } else if hdr.is_some() {
            None
        } else if !direct && planes.len() > 1 && shrunk {
            shapes
                .first()
                .and_then(canvas)
                .zip(grid(&shapes, self.limit))
                .and_then(|(canvas, want)| Some((Some(canvas), want, self.grid(want)?)))
        } else {
            None
        };
        let drawn = (
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
            VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        );
        let to_draw = transition(
            target,
            (
                VK_IMAGE_LAYOUT_UNDEFINED,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_NONE,
            ),
            drawn,
        );
        match composed {
            Some((canvas, want, (grid, grid_view, held))) => {
                let to_grid = transition(
                    grid,
                    (
                        VK_IMAGE_LAYOUT_UNDEFINED,
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                        VK_ACCESS_2_NONE,
                    ),
                    drawn,
                );
                self.barrier(cmd, Some(&WRITTEN), &[to_grid]);
                let on_grid = place(&shapes, want);
                self.begin(cmd, grid_view, want, scene_load_op(on_grid.first().and_then(Option::as_ref), want));
                self.draw_planes(cmd, 1, planes, &on_grid);
                if hdr.is_some() {
                    hud_cpu_ns = self.draw_overlays(cmd, 1, want, overlays).hud;
                }
                unsafe { (self.ctx.dev.cmd_end_rendering)(cmd) };
                let to_read = transition(
                    grid,
                    drawn,
                    (
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                    ),
                );
                self.barrier(cmd, None, &[to_read, to_draw]);
                let (origin, size) = canvas.map_or_else(
                    || ((0.0, 0.0), (extent.width as f32, extent.height as f32)),
                    |canvas| content(canvas, extent),
                );
                let whole = Placed {
                    viewport: VkViewport {
                        x: origin.0,
                        y: origin.1,
                        width: size.0,
                        height: size.1,
                        minDepth: 0.0,
                        maxDepth: 1.0,
                    },
                    uv: [
                        0.0,
                        0.0,
                        want.width as f32 / held.width as f32,
                        want.height as f32 / held.height as f32,
                    ],
                    footprint: [want.width as f32 / size.0, want.height as f32 / size.1],
                };
                self.begin(cmd, view, extent, scene_load_op(Some(&whole), extent));
                self.draw(
                    cmd,
                    self.pipelines[0][0][0][0][filter(whole.footprint)],
                    grid_view,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    (held.width, held.height),
                    &whole,
                    None,
                );
            }
            None => {
                self.barrier(cmd, Some(&WRITTEN), &[to_draw]);
                let first = placed.first().and_then(Option::as_ref);
                self.begin(cmd, view, extent, scene_load_op(first, extent));
                if let Some(Hdr::Stack(pipeline)) = hdr {
                    let [scene, hud] = planes else { unreachable!() };
                    self.bind_texture(cmd, 1, hud.image.default_view, VK_IMAGE_LAYOUT_GENERAL);
                    self.draw(
                        cmd,
                        pipeline,
                        scene.image.default_view,
                        VK_IMAGE_LAYOUT_GENERAL,
                        (extent.width, extent.height),
                        first.unwrap(),
                        hud.key,
                    );
                } else if let Some(Hdr::Unchanged) = hdr {
                    if let ([plane], [Some(whole)]) = (planes, placed.as_slice()) {
                        self.draw(
                            cmd,
                            self.unchanged,
                            plane.image.default_view,
                            VK_IMAGE_LAYOUT_GENERAL,
                            (plane.image.desc.width, plane.image.desc.height),
                            whole,
                            None,
                        );
                    }
                } else {
                    self.draw_planes(cmd, 0, planes, &placed);
                }
            }
        }
        if hdr.is_none() && self.output == Output::Sdr {
            hud_cpu_ns = self.draw_overlays(cmd, 0, extent, overlays).hud;
        }
        unsafe { (self.ctx.dev.cmd_end_rendering)(cmd) };
        let shown = transition(
            target,
            drawn,
            (
                final_layout,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                VK_ACCESS_2_MEMORY_READ_BIT,
            ),
        );
        self.barrier(cmd, None, &[shown]);
        hud_cpu_ns
    }
}

impl Drop for Composer {
    fn drop(&mut self) {
        let (dev, device) = (&self.ctx.dev, self.ctx.device);
        unsafe {
            let pipelines = self.pipelines.into_iter().flatten().flatten().flatten().flatten();
            let graded = self.graded.into_iter().flatten().flatten().flatten();
            let stacked = self.stacked.into_iter().flatten();
            for p in pipelines.chain(graded).chain(stacked).chain([self.unchanged, self.combine]) {
                if p != VK_NULL_HANDLE {
                    (dev.destroy_pipeline)(device, p, std::ptr::null());
                }
            }
        }
    }
}

impl Filter {
    pub(crate) fn shader(self) -> Vec<u32> {
        match self {
            Self::Bilinear => builtin!("plane0"),
            Self::Texel => builtin!("plane1"),
            Self::Stack => builtin!("stack_hdr"),
            Self::Aligned(2) | Self::Area(2) => builtin!("plane2"),
            Self::Aligned(3) | Self::Area(3) => builtin!("plane3"),
            Self::Aligned(4) | Self::Area(4) => builtin!("plane4"),
            Self::Area(5) => builtin!("plane5"),
            Self::AreaLoop => builtin!("plane-1"),
            _ => unreachable!("unknown plane filter"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Filter {
    Bilinear,
    Texel,
    Stack,
    Area(u32),
    Aligned(u32),
    AreaLoop,
}

const FILTERS: [Filter; 8] = [
    Filter::Bilinear,
    Filter::Area(3),
    Filter::Area(4),
    Filter::Area(5),
    Filter::Aligned(2),
    Filter::Aligned(3),
    Filter::Aligned(4),
    Filter::AreaLoop,
];

// The HDR grid replaces bilinear sampling with a 2x2 filter and adds one aligned variant.
const TEXEL_SLOT: usize = FILTERS.len();
const FILTER_SLOTS: usize = TEXEL_SLOT + 1;

pub(crate) fn plane_filters(hdr: bool) -> impl Iterator<Item = Filter> {
    let mut filters = FILTERS;
    if hdr {
        filters[0] = Filter::Area(2);
    }
    filters.into_iter().chain(hdr.then_some(Filter::Texel))
}

// For a scale k + 1/d, the starting phases are 0, 1/d, ..., (d-1)/d.
// Even the last phase ends at k+1, so k+1 taps always suffice. After k
// whole texels per pixel, each extra texel must span exactly d pixels.
fn aligned_taps(src: u32, dst: f32) -> Option<u32> {
    if dst <= 0.0 || dst.fract() != 0.0 || src <= dst as u32 {
        return None;
    }
    let dst = dst as u32;
    let taps = src.div_ceil(dst);
    let extra = src - (taps - 1) * dst;
    dst.is_multiple_of(extra).then_some(taps)
}

const CRISP_MAX: f32 = 1.34;

fn crisp_reduction(size: [u32; 2], placed: &Placed) -> bool {
    FILTERS.get(reduction(size, placed)) == Some(&Filter::Aligned(2))
        && placed.footprint[0] < CRISP_MAX
        && placed.footprint[1] < CRISP_MAX
}

fn reduction([width, height]: [u32; 2], placed: &Placed) -> usize {
    let v = placed.viewport;
    if placed.uv == [0.0, 0.0, 1.0, 1.0]
        && v.x.fract() == 0.0
        && v.y.fract() == 0.0
        && let Some(n) = aligned_taps(width, v.width)
        && aligned_taps(height, v.height) == Some(n)
        && let Some(index) = FILTERS.iter().position(|&f| f == Filter::Aligned(n))
    {
        return index;
    }
    filter(placed.footprint)
}

fn plane_filter(hdr: bool, image: &NativeImage, placed: &Placed) -> usize {
    let sampling = reduction([image.desc.width, image.desc.height], placed);
    if !hdr || sampling != 0 {
        return sampling;
    }
    let unit = matches!(
        image.format_info.vk_format,
        VK_FORMAT_A2B10G10R10_UNORM_PACK32 | VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_R8G8B8A8_SRGB
    ) && image.desc.width.max(image.desc.height) <= 1 << 23
        && placed.footprint.iter().all(|&f| f > 0.0 && f <= 1.0)
        && placed.uv.iter().all(|v| (0.0..=1.0).contains(v));
    if !unit {
        return 1;
    }
    // At an integer origin a full, unscaled plane covers exactly one texel per pixel.
    // A unit footprint alone also admits fractional offsets, which need all four taps.
    let v = placed.viewport;
    if placed.uv == [0.0, 0.0, 1.0, 1.0]
        && v.width == image.desc.width as f32
        && v.height == image.desc.height as f32
        && v.x.fract() == 0.0
        && v.y.fract() == 0.0
    {
        return TEXEL_SLOT;
    }
    0
}

pub(crate) fn filter(footprint: [f32; 2]) -> usize {
    let widest = footprint[0].max(footprint[1]);
    if widest <= 1.0 {
        return 0;
    }
    let taps = widest.ceil() as u32 + 1;
    FILTERS
        .iter()
        .position(|&f| matches!(f, Filter::Area(n) if n >= taps))
        .unwrap_or(FILTERS.len() - 1)
}

#[cfg(test)]
#[path = "compose_tests.rs"]
mod tests;
