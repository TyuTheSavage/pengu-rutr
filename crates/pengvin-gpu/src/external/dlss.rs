use std::ffi::{CStr, CString, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use pengvin_probe::Mutex;

use super::{
    FFX_R9G9B9E5_SHAREDEXP, FFX_R11G11B10_FLOAT, FFX_R16G16_FLOAT, FFX_R16G16B16A16_FLOAT,
    FFX_R32_FLOAT,
};
use super::{FFX_USAGE_DEPTHTARGET, FFX_USAGE_STENCILTARGET, Image, Upscale};
use super::{
    VK_B10G11R11_UFLOAT, VK_D32_SFLOAT, VK_D32_SFLOAT_S8_UINT, VK_E5B9G9R9_UFLOAT, VK_R16G16_SFLOAT,
};
use super::{VK_R16G16B16A16_SFLOAT, VK_R32_SFLOAT};
use crate::d3d12x::{backend, sync};
use crate::vk::cuda::Architecture;
use crate::vk::ffi::{
    VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, VK_IMAGE_LAYOUT_GENERAL,
};

mod adapter;
pub(crate) mod guides;
mod ngx;
pub use crate::vk::ngx::Quality;
pub use crate::settings::Dlss;
pub use crate::upscaler::presets::{Active, Arithmetic, Preset, Reconstruction};

pub const ENGINE: &str = "libpengvin_dlss.so.2";

pub fn engine_path(dir: &Path, preset: Active) -> PathBuf {
    let engine = dir.join(ENGINE);
    if engine.is_file() || matches!(preset, Active::E | Active::F) {
        engine
    } else {
        dir.join("libpengvin_dlss.so")
    }
}

const ABI: u32 = 1;
const MODEL_DYNAMIC_RESOLUTION: u32 = 2;
const MODEL_PRESET_L: u32 = 16;
/// FidelityFX's `FFX_UPSCALE_ENABLE_*` context flags this path reads.
const FFX_HDR: u32 = 1 << 0;
const FFX_DISPLAY_RESOLUTION_MOTION: u32 = 1 << 1;
const FFX_JITTERED_MOTION: u32 = 1 << 2;
const FFX_DEPTH_INVERTED: u32 = 1 << 3;
const FFX_DEPTH_INFINITE: u32 = 1 << 4;
/// The engine's smallest render size on either axis (`GameUpscalerM`).
const MIN_RENDER: u32 = 64;

pub const LEGACY: &str = "libd4r_engine.so";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Files {
    folder: PathBuf,
    pub preset: Preset,
    pub native: bool,
    /// The native libraries need PengVIn's NVML stand-in, as NVK has no NVML.
    pub nvml: bool,
    pub kernels: Option<Architecture>,
    pub reconstruction: Reconstruction,
    pub arithmetic: Vec<Arithmetic>,
}

impl Files {
    pub fn new(folder: &Path, preset: Preset, reconstruction: Reconstruction) -> Self {
        Self {
            folder: folder.to_owned(),
            native: false,
            nvml: false,
            kernels: None,
            preset,
            reconstruction,
            arithmetic: Arithmetic::ALL.to_vec(),
        }
    }

    pub fn folder(&self) -> &Path {
        &self.folder
    }

    pub fn supports(&self, preset: Active) -> bool {
        self.native_hint(preset).is_some() || self.arithmetic.iter().any(|&card| preset.runs_on(card))
    }

    pub fn native_hint(&self, preset: Active) -> Option<u32> {
        (self.native && !preset.legacy_ray()).then_some(preset as u32 % 100)
    }

    pub fn native_reconstruction(&self) -> Option<Active> {
        self.reconstruction.active().filter(|&p| self.native_hint(p).is_some())
    }

    pub fn native_only(&self) -> bool {
        self.requested().all(|p| self.native_hint(p).is_some())
    }

    pub fn requested(&self) -> impl Iterator<Item = Active> {
        std::iter::once(self.preset.active()).chain(self.reconstruction.active().filter(|&p| self.supports(p)))
    }
}

/// `D4rMImage`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RawImage {
    image: u64,
    view: u64,
    format: i32,
    layout: i32,
    aspect: u32,
    x: u32,
    y: u32,
}

/// `D4rMFrame`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RawFrame {
    color: RawImage,
    depth: RawImage,
    motion: RawImage,
    output: RawImage,
    jitter: [f32; 2],
    motion_to_render: [f32; 2],
    motion_offset: [f32; 2],
    render: [u32; 2],
    reset: u32,
    depth_inverted: u32,
    display_motion: u32,
}

const _: () = assert!(size_of::<RawImage>() == 40);
const _: () = assert!(size_of::<RawFrame>() == 208);

type Error = *const c_char;

type AbiVersion = unsafe extern "C" fn() -> u32;
type ModelCreate =
    unsafe extern "C" fn(usize, usize, *const c_char, u32, *mut *mut c_void) -> Error;
type ModelFlags = unsafe extern "C" fn(*const c_void) -> u32;
type UpscalerCreate =
    unsafe extern "C" fn(*mut c_void, usize, usize, u32, u32, u32, u32, *mut *mut c_void) -> Error;
type UpscalerRecord = unsafe extern "C" fn(*mut c_void, usize, *const RawFrame) -> Error;
type UpscalerDestroy = unsafe extern "C" fn(*mut c_void);

struct Lib {
    model_create: ModelCreate,
    model_flags: ModelFlags,
    upscaler_create: UpscalerCreate,
    upscaler_record: UpscalerRecord,
    upscaler_destroy: UpscalerDestroy,
}

fn error(at: Error) -> Option<String> {
    // SAFETY: a NUL-terminated message the library keeps until the thread's next call into it.
    (!at.is_null()).then(|| unsafe { CStr::from_ptr(at) }.to_string_lossy().into_owned())
}

static LIB: OnceLock<Result<Lib, String>> = OnceLock::new();

/// The engine, loaded from `path` on the first call and kept for the process's life.
fn load(path: &Path) -> Result<&'static Lib, String> {
    LIB.get_or_init(|| open(path))
        .as_ref()
        .map_err(Clone::clone)
}

/// The engine [`load`] loaded.
fn lib() -> Result<&'static Lib, String> {
    LIB.get()
        .ok_or("d4r's engine is not loaded")?
        .as_ref()
        .map_err(Clone::clone)
}

pub(super) fn symbols(path: &Path) -> Result<impl Fn(&CStr) -> Result<*mut c_void, String> + '_, String> {
    let c_path = CString::new(path.as_os_str().as_encoded_bytes())
        .map_err(|why| format!("{}: {why}", path.display()))?;
    // SAFETY: dlopen of a path; the handle is kept for the process's life.
    let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if handle.is_null() {
        // SAFETY: dlerror's message, read right after the failed call.
        let why = unsafe { libc::dlerror() };
        let why = if why.is_null() {
            String::from("not loaded")
        } else {
            // SAFETY: as above, NUL-terminated.
            unsafe { CStr::from_ptr(why) }
                .to_string_lossy()
                .into_owned()
        };
        return Err(format!("{}: {why}", path.display()));
    }
    Ok(move |name: &CStr| {
        // SAFETY: a symbol of the library just opened.
        let at = unsafe { libc::dlsym(handle, name.as_ptr()) };
        (!at.is_null())
            .then_some(at)
            .ok_or_else(|| format!("{} has no {}", path.display(), name.to_string_lossy()))
    })
}

fn open(path: &Path) -> Result<Lib, String> {
    let symbol = symbols(path)?;
    // SAFETY: the functions capi.h declares, with the signatures above.
    unsafe {
        let abi = std::mem::transmute::<*mut c_void, AbiVersion>(symbol(c"d4r_m_abi_version")?);
        if abi() != ABI {
            return Err(format!(
                "{} speaks C interface {} where PengVIn speaks {ABI}",
                path.display(),
                abi()
            ));
        }
        tracing::info!(path = %path.display(), "DLSS: d4r's engine loaded");
        Ok(Lib {
            model_create: std::mem::transmute::<*mut c_void, ModelCreate>(symbol(
                c"d4r_m_model_create",
            )?),
            model_flags: std::mem::transmute::<*mut c_void, ModelFlags>(symbol(
                c"d4r_m_model_flags",
            )?),
            upscaler_create: std::mem::transmute::<*mut c_void, UpscalerCreate>(symbol(
                c"d4r_m_upscaler_create",
            )?),
            upscaler_record: std::mem::transmute::<*mut c_void, UpscalerRecord>(symbol(
                c"d4r_m_upscaler_record",
            )?),
            upscaler_destroy: std::mem::transmute::<*mut c_void, UpscalerDestroy>(symbol(
                c"d4r_m_upscaler_destroy",
            )?),
        })
    }
}

/// A loaded model: weights and pipelines, kept for the process's life (an upscaler may still be retiring).
struct Model {
    raw: *mut c_void,
    flags: u32,
}

// SAFETY: the engine's model is immutable after creation; recording that touches it holds `RECORD`.
unsafe impl Send for Model {}
// SAFETY: as above.
unsafe impl Sync for Model {}

static MODELS: Mutex<Vec<(PathBuf, Arc<Model>)>> = Mutex::new(Vec::new());

/// Engine recording is serialized: upscalers share a model, whose weights the first frame uploads.
static RECORD: Mutex<()> = Mutex::new(());

fn model(dir: &Path) -> Result<Arc<Model>, String> {
    let mut models = MODELS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, m)) = models.iter().find(|(d, _)| d == dir) {
        return Ok(Arc::clone(m));
    }
    let lib = lib()?;
    let vk = backend::get().ok_or("no Vulkan device")?;
    let c_dir = CString::new(dir.as_os_str().as_encoded_bytes()).map_err(|e| e.to_string())?;
    let mut raw = std::ptr::null_mut();
    let started = std::time::Instant::now();
    let network = check_device(vk.ctx)?;
    // SAFETY: the device lives for the process and supports the selected stages.
    if let Some(why) = error(unsafe {
        (lib.model_create)(
            vk.ctx.physical_device,
            vk.ctx.device,
            c_dir.as_ptr(),
            network as u32,
            &mut raw,
        )
    }) {
        return Err(format!("model {}: {why}", dir.display()));
    }
    // SAFETY: the model just made.
    let flags = unsafe { (lib.model_flags)(raw) };
    tracing::info!(dir = %dir.display(), ?network, flags = format_args!("{flags:#x}"), ms = started.elapsed().as_millis(), "DLSS: model loaded");
    let made = Arc::new(Model { raw, flags });
    models.push((dir.to_path_buf(), Arc::clone(&made)));
    Ok(made)
}

/// The dot2 argument of d4r_m_model_create in engine/capi.h.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
enum Network {
    Matrix = 0,
    Dot2 = 1,
}

fn select_network(fp8: bool, dot2: bool, forced: Option<&str>) -> Result<Network, String> {
    // d4r reads this override even when called through the C API. Reject an unsupported
    // override before it can compile incompatible pipelines and crash the driver.
    match forced {
        Some("matrix") if !fp8 => Err("D4R_ENGINE_M_NETWORK=matrix requires FP8 cooperative matrices".into()),
        Some("dot2") if !dot2 => Err("D4R_ENGINE_M_NETWORK=dot2 requires mixed float and integer dot products".into()),
        Some("dot2") => Ok(Network::Dot2),
        _ if fp8 => Ok(Network::Matrix),
        _ if dot2 => Ok(Network::Dot2),
        _ => Err("DLSS L/M needs FP8 cooperative matrices or VK_VALVE_shader_mixed_float_dot_product with integer dot products".into()),
    }
}

fn check_device(ctx: &crate::vk::VkContext) -> Result<Network, String> {
    let needs = [
        (
            ctx.subgroups.supports(crate::vk::ffi::VK_SHADER_STAGE_COMPUTE_BIT, 32),
            "32-lane compute subgroups",
        ),
        (ctx.subgroups.control, "subgroupSizeControl"),
        (ctx.subgroups.full, "computeFullSubgroups"),
        (ctx.vulkan_memory_model, "vulkanMemoryModel"),
    ];
    let missing: Vec<_> = needs
        .iter()
        .filter_map(|&(on, name)| (!on).then_some(name))
        .collect();
    if missing.is_empty() {
        select_network(
            ctx.extensions.fp8_cooperative_matrix,
            ctx.extensions.dlss_dot2,
            std::env::var("D4R_ENGINE_M_NETWORK").ok().as_deref(),
        )
    } else {
        Err(format!(
            "PengVIn's device was made without {}",
            missing.join(", ")
        ))
    }
}

/// One engine (its history and planes): destroyed once every frame recorded with it has completed.
struct Engine {
    born: u64,
    raw: *mut c_void,
    output: [u32; 2],
    capacity: [u32; 2],
    borrowed: guides::Borrowed,
    _model: Arc<Model>,
}

// SAFETY: used under `RECORD`, destroyed once, by whoever drops it.
unsafe impl Send for Engine {}

impl Engine {
    fn new(model: &Arc<Model>, output: [u32; 2], capacity: [u32; 2]) -> Result<Self, String> {
        let lib = lib()?;
        let vk = backend::get().ok_or("no Vulkan device")?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: a model of this device; the sizes are checked by the engine.
        let made = unsafe {
            (lib.upscaler_create)(
                model.raw,
                vk.ctx.physical_device,
                vk.ctx.device,
                output[0],
                output[1],
                capacity[0],
                capacity[1],
                &mut raw,
            )
        };
        if let Some(why) = error(made) {
            return Err(why);
        }
        tracing::info!(?output, ?capacity, "DLSS: transformer created");
        Ok(Self {
            raw,
            born: sync::now(),
            output,
            capacity,
            borrowed: guides::Borrowed::default(),
            _model: Arc::clone(model),
        })
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        if let Ok(lib) = lib() {
            // SAFETY: made by `upscaler_create`; its frames have completed (`retire`).
            unsafe { (lib.upscaler_destroy)(self.raw) };
        }
    }
}

/// The title's values of one upscaling that the engine takes.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub context_flags: u32,
    pub render: [u32; 2],
    pub output: [u32; 2],
    pub jitter: [f32; 2],
    pub motion_scale: [f32; 2],
    pub reset: bool,
    pub pre_exposure: f32,
    pub frame_ms: f32,
    pub camera: Option<[[f32; 3]; 4]>,
    pub near: f32,
    pub far: f32,
    pub fov: f32,
}

enum Resolution {
    Native(ngx::Slot),
    Transformer(Transformer),
    Adapter(adapter::Slot),
}

impl Resolution {
    fn d4r(files: &Files, flags: u32, render: [u32; 2], output: [u32; 2]) -> Result<Self, String> {
        let preset = files.preset.active();
        if matches!(preset, Active::M | Active::L) {
            Transformer::new(files, flags, render, output).map(Self::Transformer)
        } else {
            adapter::Slot::new(files, preset, flags).map(Self::Adapter)
        }
    }
}

pub struct Upscaler {
    preset: Active,
    sr: Resolution,
    rr: Option<adapter::Slot>,
    previous: Option<Active>,
    previous_jitter: [f32; 2],
}

impl Upscaler {
    pub fn new(
        files: &Files,
        quality: Option<Quality>,
        context_flags: u32,
        max_render: [u32; 2],
        max_output: [u32; 2],
    ) -> Result<Self, String> {
        if context_flags & FFX_DISPLAY_RESOLUTION_MOTION != 0 {
            return Err("DLSS needs render-resolution motion vectors".into());
        }
        let preset = files.preset.active();
        let sr = match quality.and_then(|mode| ngx::Slot::new(files, mode)) {
            Some(slot) => Resolution::Native(slot),
            None => Resolution::d4r(files, context_flags, max_render, max_output)?,
        };
        let rr = files.reconstruction.active()
            .filter(|&active| !matches!(&sr, Resolution::Native(slot) if slot.handles(active)))
            .and_then(|active| {
                adapter::Slot::new(files, active, context_flags)
                    .inspect_err(|why| tracing::warn!(%why, "DLSS RR unavailable, using Super Resolution"))
                    .ok()
            });
        Ok(Self {
            preset,
            sr,
            rr,
            previous: None,
            previous_jitter: [0.0; 2],
        })
    }

    pub fn needs_camera(&self) -> bool {
        self.rr.is_some() || matches!(&self.sr, Resolution::Native(slot) if slot.needs_camera())
    }

    pub fn record(&mut self, u: &Upscale, frame: &Frame) -> Result<Active, String> {
        if (0..2).any(|i| {
            frame.render[i] < MIN_RENDER
                || frame.render[i] > frame.output[i]
                || frame.output[i] > 16384
                || [u.color, u.depth, u.motion]
                    .iter()
                    .any(|img| img.description[2 + i] < frame.render[i])
                || u.output.description[2 + i] < frame.output[i]
        }) {
            return Err(format!(
                "DLSS: unsupported dimensions {:?} to {:?}",
                frame.render, frame.output
            ));
        }
        let mut raw = raw_frame(u, frame, self.previous_jitter)?;
        let _serial = RECORD.lock().unwrap_or_else(|e| e.into_inner());
        let mut active = self.preset;
        if let Some(rr) = self.rr.as_mut()
            && let Some(mut guides) = guides::take(u, frame, &raw)
        {
            raw.reset = (frame.reset || self.previous != Some(rr.active)).into();
            if super::raw::reconstructs()
                && let Err(why) = guides.merge(u, frame)
            {
                static REFUSED: std::sync::Once = std::sync::Once::new();
                REFUSED.call_once(|| tracing::warn!(%why, "DLSS RR: water and glass keep the scene's materials"));
            }
            match rr.record(u.cmd, frame, raw, Some(guides)) {
                Ok(()) => active = rr.active,
                Err(why) => {
                    tracing::error!(%why, "DLSS RR failed, using Super Resolution");
                    self.rr = None;
                }
            }
        }
        if !active.ray() {
            raw.reset = (frame.reset || self.previous != Some(active)).into();
            if let Resolution::Native(slot) = &mut self.sr {
                match slot.record(u, frame, raw) {
                    Ok(model) => active = model,
                    Err(why) => {
                        self.sr = Resolution::d4r(&slot.files, frame.context_flags, frame.render, frame.output)
                            .map_err(|error| format!("Native DLSS failed ({why}), d4r unavailable ({error})"))?;
                        tracing::warn!(%why, "Native DLSS failed, using d4r");
                        raw.reset = 1;
                    }
                }
            }
            match &mut self.sr {
                Resolution::Native(_) => {}
                Resolution::Transformer(engine) => engine.record(u, frame, raw)?,
                Resolution::Adapter(slot) => slot.record(u.cmd, frame, raw, None)?,
            }
        }
        if active.ray() {
            super::raw::reconstructed();
        }
        if self.previous != Some(active) {
            if !active.ray() && self.needs_camera() {
                tracing::info!(
                    camera = frame.camera.is_some(),
                    "DLSS RR: waiting for matching guides and camera; using Super Resolution"
                );
            }
            if active.ray() && self.rr.is_some() {
                match &mut self.sr {
                    Resolution::Native(slot) => slot.retire(),
                    Resolution::Transformer(engine) => engine.retire(),
                    Resolution::Adapter(slot) => slot.retire(),
                }
            }
            tracing::info!(model=active.name(),render=?frame.render,output=?frame.output,"DLSS: recording frames");
        }
        self.previous = Some(active);
        self.previous_jitter = frame.jitter;
        Ok(active)
    }
}

struct Transformer {
    engine: Option<Engine>,
    model: Arc<Model>,
}

impl Transformer {
    fn new(
        files: &Files,
        context_flags: u32,
        max_render: [u32; 2],
        max_output: [u32; 2],
    ) -> Result<Self, String> {
        let native = engine_path(files.folder(), files.preset.active());
        load(&if native.is_file() { native } else { files.folder().join(LEGACY) })?;
        let dir = model_folder(
            &files.folder().join(files.preset.active().folder()),
            context_flags,
        );
        let model = model(&dir)?;
        if (model.flags & MODEL_PRESET_L != 0) != (files.preset == Preset::L) {
            return Err(format!("{} holds the wrong DLSS preset", dir.display()));
        }
        let capacity = [
            max_render[0].min(max_output[0]),
            max_render[1].min(max_output[1]),
        ];
        let engine = (files.reconstruction == Reconstruction::Off)
            .then(|| Engine::new(&model, max_output, capacity))
            .transpose()?;
        Ok(Self { engine, model })
    }

    fn record(&mut self, u: &Upscale, frame: &Frame, mut raw: RawFrame) -> Result<(), String> {
        let lib = lib()?;
        let fits = self.engine.as_ref().is_some_and(|e| {
            e.output == frame.output
                && frame.render[0] <= e.capacity[0]
                && frame.render[1] <= e.capacity[1]
        });
        if !fits {
            let old = self.engine.take();
            let capacity = old.as_ref().map_or(frame.render, |e| {
                [
                    e.capacity[0].max(frame.render[0]),
                    e.capacity[1].max(frame.render[1]),
                ]
            });
            let capacity = [
                capacity[0].min(frame.output[0]),
                capacity[1].min(frame.output[1]),
            ];
            if let Some(old) = old {
                let born = old.born;
                sync::retire_since(old, born);
            }
            self.engine = Some(Engine::new(&self.model, frame.output, capacity)?);
        }
        let engine = self.engine.as_ref().ok_or("no engine")?;
        if engine.capacity != frame.render && self.model.flags & MODEL_DYNAMIC_RESOLUTION == 0 {
            return Err(format!(
                "render size {:?} differs from {:?} and the model predates dynamic resolution",
                frame.render, engine.capacity
            ));
        }
        // The engine's texture coordinates are fractions of its capacity, so a smaller frame has to be copied.
        if engine.capacity == frame.render {
            engine.borrowed.lend(&guides::sources(u, &raw, frame.render), &mut raw);
            let lent = [raw.color, raw.motion, raw.depth].map(|plane| plane.view != 0);
            static ONCE: OnceLock<()> = OnceLock::new();
            if ONCE.set(()).is_ok() {
                tracing::info!(colour = lent[0], motion = lent[1], depth = lent[2], "DLSS: reads the title's images without a copy");
            }
            if lent == [true; 3] {
                // The engine waits for the work before it only when it copies an input.
                sync::memory_barrier(u.cmd);
            }
        }
        // SAFETY: the engine records into the title's open list; the images are the title's, alive while it runs, and
        // in GENERAL. The engine orders its work against everything after it, and its copies against everything before.
        if let Some(why) = error(unsafe { (lib.upscaler_record)(engine.raw, crate::vk::tape::driver(u.cmd), &raw) }) {
            return Err(why);
        }
        Ok(())
    }
}

fn raw_frame(u: &Upscale, frame: &Frame, previous_jitter: [f32; 2]) -> Result<RawFrame, String> {
    let motion_offset = if frame.context_flags & FFX_JITTERED_MOTION != 0
        && frame.motion_scale.iter().all(|&s| s != 0.0)
    {
        [
            (frame.jitter[0] - previous_jitter[0]) / frame.motion_scale[0],
            (frame.jitter[1] - previous_jitter[1]) / frame.motion_scale[1],
        ]
    } else {
        [0.0; 2]
    };
    // FidelityFX and the engine agree on both conventions (checked on d4r-m with a synthetic scene): a render
    // pixel's centre samples the scene at centre - jitter, and a vector points from the pixel to its place in the
    // previous frame. So the title's jitter and motion scale go through unchanged.
    let mut raw = RawFrame {
        color: image(&u.color, "colour", |f, _| match f {
            FFX_R16G16B16A16_FLOAT => Some(VK_R16G16B16A16_SFLOAT),
            FFX_R11G11B10_FLOAT => Some(VK_B10G11R11_UFLOAT),
            FFX_R9G9B9E5_SHAREDEXP => Some(VK_E5B9G9R9_UFLOAT),
            _ => None,
        })?,
        depth: image(&u.depth, "depth", depth_format)?,
        motion: image(&u.motion, "motion", |f, _| {
            (f == FFX_R16G16_FLOAT).then_some(VK_R16G16_SFLOAT)
        })?,
        output: image(&u.output, "output", |f, _| match f {
            FFX_R16G16B16A16_FLOAT => Some(VK_R16G16B16A16_SFLOAT),
            FFX_R11G11B10_FLOAT => Some(VK_B10G11R11_UFLOAT),
            _ => None,
        })?,
        jitter: frame.jitter,
        motion_to_render: frame.motion_scale,
        motion_offset,
        render: frame.render,
        reset: frame.reset.into(),
        depth_inverted: (frame.context_flags & FFX_DEPTH_INVERTED != 0).into(),
        display_motion: 0,
    };
    raw.output.view = u.output_view;
    Ok(raw)
}

impl Drop for Transformer {
    fn drop(&mut self) {
        self.retire();
    }
}

impl Transformer {
    fn retire(&mut self) {
        if let Some(engine) = self.engine.take() {
            let born = engine.born;
            sync::retire_since(engine, born);
        }
    }
}

/// The model folder for a context: `model` with HDR colour, else its `-ldr` sibling.
fn model_folder(model: &Path, context_flags: u32) -> PathBuf {
    if context_flags & FFX_HDR != 0 {
        return model.to_path_buf();
    }
    let mut name = model.file_name().unwrap_or_default().to_os_string();
    name.push("-ldr");
    model.with_file_name(name)
}

/// `external::upscale` describes a depth image as R32 with the depth (and stencil) usage, as AMD's DLL reads it.
fn depth_format(ffx: u32, usage: u32) -> Option<u32> {
    match ffx {
        FFX_R32_FLOAT if usage & FFX_USAGE_STENCILTARGET != 0 => Some(VK_D32_SFLOAT_S8_UINT),
        FFX_R32_FLOAT if usage & FFX_USAGE_DEPTHTARGET != 0 => Some(VK_D32_SFLOAT),
        FFX_R32_FLOAT => Some(VK_R32_SFLOAT),
        _ => None,
    }
}

fn image(
    i: &Image,
    what: &str,
    format: impl Fn(u32, u32) -> Option<u32>,
) -> Result<RawImage, String> {
    let [_, ffx, ..] = i.description;
    let vk = format(ffx, i.description[7])
        .ok_or_else(|| format!("{what}: FidelityFX format {ffx} is not one the engine takes"))?;
    let depth = matches!(vk, VK_D32_SFLOAT | VK_D32_SFLOAT_S8_UINT);
    Ok(RawImage {
        image: i.image,
        view: 0,
        format: vk as i32,
        layout: VK_IMAGE_LAYOUT_GENERAL as i32,
        aspect: if depth {
            VK_IMAGE_ASPECT_DEPTH_BIT
        } else {
            VK_IMAGE_ASPECT_COLOR_BIT
        },
        x: 0,
        y: 0,
    })
}
