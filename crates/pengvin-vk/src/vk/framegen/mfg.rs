//! FSR multi-frame generation: AMD's frame generation with the MFG shim in front of AMD's DLL (it exports
//! `ffxMfgMaxGeneratedFrames`), driven by PengVIn's own frame generation presenter ([`super::super::dlssg`]) rather
//! than AMD's swapchain. Per present, recorded into the presenter's command buffer: the frame is configured, prepared
//! from the presenter's copies of the title's depth and motion vectors, and generated, N frames in one dispatch (the
//! shim re-runs AMD's last compositor pass per extra frame, each at its own time k/(N+1)). The presenter draws the
//! planes and HUD over each frame and paces them, as it does for DLSS-G and XeFG.

use std::ffi::c_void;
use std::ptr::{null, null_mut};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use super::{
    Backend, ConfigureFrameGeneration, CreateFrameGeneration, DispatchFrameGeneration, FNS, Fns, Header, Prepare, Resource, Version, BACKEND_VK,
    CONFIGURE_FRAMEGENERATION, CREATE_FRAMEGENERATION, FRAMEGENERATION_API, FRAMEGENERATION_VERSION, HDR, NO_RESOURCE,
    OK, SHARED_FLAGS, UPSCALER,
};
use crate::vk::context::VkContext;
use crate::vk::ffi::*;

pub type SetU32 = unsafe extern "win64" fn(u32);

struct Shim {
    max: u32,
    set_lean: SetU32,
    set_decisive: SetU32,
}

static SHIM: OnceLock<Shim> = OnceLock::new();
static LEAN: AtomicU32 = AtomicU32::new(2);
static DECISIVE: AtomicU32 = AtomicU32::new(1);
static FAILED: AtomicBool = AtomicBool::new(false);

/// The shim stands in front of AMD's DLL (already given to [`super::serve`]): it generates up to `max` frames a
/// dispatch, and takes its lean and decisive through these setters.
pub fn bind(max: u32, set_lean: SetU32, set_decisive: SetU32) {
    if SHIM.set(Shim { max: max.clamp(1, 4), set_lean, set_decisive }).is_ok() {
        tracing::info!(max, "frame generation: the FSR multi-frame generation shim stands in front of AMD's DLL");
        tune(LEAN.load(Ordering::Relaxed), DECISIVE.load(Ordering::Relaxed));
    }
}

/// The shim's lean (how hard a generated frame leans to its nearer real frame) and decisiveness; live.
pub fn tune(lean: u32, decisive: u32) {
    LEAN.store(lean, Ordering::Relaxed);
    DECISIVE.store(decisive, Ordering::Relaxed);
    if let Some(shim) = SHIM.get() {
        // SAFETY: the shim's exports, which take a plain number (it ignores values it has no variants for).
        unsafe {
            (shim.set_lean)(lean);
            (shim.set_decisive)(decisive);
        }
    }
}

/// The most frames one dispatch generates; `None` without the shim.
pub fn max() -> Option<u32> {
    SHIM.get().map(|s| s.max)
}

/// AMD's DLL is served and nothing failed (enough for 2x; 3x and up also require the MFG shim).
pub fn available() -> bool {
    FNS.get().is_some() && !FAILED.load(Ordering::Acquire)
}

/// Whether PengVIn's presenter can generate `shown` frames per rendered frame via AMD's DLL
/// (2x works with AMD's stock DLL alone; 3x and up require the MFG shim).
pub fn available_for(shown: u32) -> bool {
    available() && (shown <= 2 || SHIM.get().is_some())
}

pub(crate) fn failed(why: &str) {
    if !FAILED.swap(true, Ordering::AcqRel) {
        tracing::error!(why, "FSR multi-frame generation: off for this run, frames are presented as the title renders them");
    }
}

const DISPATCH_FRAMEGENERATION: u64 = 0x2_0003;
/// `FFX_FRAMEGENERATION_FLAG_NO_SWAPCHAIN_CONTEXT_NOTIFY`: no swapchain of AMD's is told of the frames.
const NO_SWAPCHAIN_CONTEXT_NOTIFY: u32 = 1 << 3;
const TEXTURE_2D: u32 = 2;
const USAGE_UAV: u32 = 1 << 1;
/// `FFX_API_RESOURCE_STATE_UNORDERED_ACCESS`: GENERAL, where the presenter keeps its images.
const STATE_UAV: u32 = 2;
const TRANSFER_SRGB: u32 = 0;
const TRANSFER_PQ: u32 = 1;

/// One frame's inputs, as the presenter holds them (images in GENERAL).
pub(crate) struct Frame<'a> {
    pub depth: (VkImage, [u32; 8]),
    pub motion: (VkImage, [u32; 8]),
    pub values: Prepare,
    /// The real frame, hudless, and the images generated into, all `size` in `format`.
    pub back: VkImage,
    pub outputs: &'a [VkImage],
}

/// An FFX frame generation context of PengVIn's own, for one display size and format.
pub(crate) struct Engine {
    context: *mut c_void,
    size: [u32; 2],
    format: u32,
    max_render: [u32; 2],
    hdr: bool,
    frame: u64,
    _chain: (Box<Backend>, Box<Version>),
}

// SAFETY: the context is the DLL's, used by the presenter alone.
unsafe impl Send for Engine {}

fn fns() -> Result<&'static Fns, String> {
    FNS.get().ok_or_else(|| "AMD's frame generation DLL is not served".to_string())
}

impl Engine {
    pub(crate) fn new(ctx: &VkContext, size: [u32; 2], format: VkFormat, render: [u32; 2], hdr: bool) -> Result<Self, String> {
        let fns = fns()?;
        let format = super::surface_format(format).ok_or_else(|| format!("VkFormat {format} is not one AMD's frame generation takes"))?;
        let (max_render, upscaler_flags) = (*UPSCALER.lock().unwrap_or_else(|e| e.into_inner())).ok_or("no FidelityFX upscaler context yet")?;
        let max_render = [max_render[0].max(render[0]), max_render[1].max(render[1])];
        let mut version = Box::new(Version { header: Header { kind: FRAMEGENERATION_VERSION, next: null_mut() }, version: FRAMEGENERATION_API });
        let mut backend = Box::new(Backend {
            header: Header { kind: BACKEND_VK, next: &raw mut version.header },
            device: ctx.device,
            physical_device: ctx.physical_device,
            get_device_proc_addr: super::dll_get_device_proc_addr(ctx),
        });
        let flags = (upscaler_flags & SHARED_FLAGS) | if hdr { HDR } else { 0 };
        let mut create = CreateFrameGeneration {
            header: Header { kind: CREATE_FRAMEGENERATION, next: &raw mut backend.header },
            flags,
            display: size,
            max_render,
            back_buffer_format: format,
        };
        let mut context = null_mut();
        // SAFETY: a chain of our own, kept with the context.
        let code = unsafe { (fns.create)(&mut context, &mut create.header, null()) };
        if code != OK {
            return Err(format!("AMD's DLL refused the context ({code:#x}) for {size:?}, render up to {max_render:?}"));
        }
        tracing::info!(?size, ?max_render, flags = format_args!("{flags:#x}"), hdr, "FSR multi-frame generation: the context is made");
        Ok(Self { context, size, format, max_render, hdr, frame: 0, _chain: (backend, version) })
    }

    pub(crate) fn fits(&self, size: [u32; 2], format: VkFormat, render: [u32; 2], hdr: bool) -> bool {
        self.hdr == hdr && self.size == size && super::surface_format(format) == Some(self.format) && render[0] <= self.max_render[0] && render[1] <= self.max_render[1]
    }

    /// Records the generation of `f.outputs.len()` frames between the last real frame and `f.back` into `cmd`.
    pub(crate) fn generate(&mut self, cmd: VkCommandBuffer, f: &Frame<'_>) -> Result<(), String> {
        let fns = fns()?;
        let count = f.outputs.len();
        if count == 0 || count > 4 {
            return Err(format!("{count} frames asked of one dispatch"));
        }
        self.frame += 1;
        let frame = self.frame;
        let mut configure = ConfigureFrameGeneration {
            header: Header { kind: CONFIGURE_FRAMEGENERATION, next: null_mut() },
            swapchain: 0,
            present_callback: None,
            present_context: null_mut(),
            generation_callback: None,
            generation_context: null_mut(),
            enabled: true,
            async_workloads: false,
            hudless: NO_RESOURCE,
            flags: NO_SWAPCHAIN_CONTEXT_NOTIFY,
            only_generated: false,
            rect: [0; 4],
            frame,
        };
        // SAFETY: a configuration on our context.
        let code = unsafe { (fns.configure)(&mut self.context, &mut configure.header) };
        if code != OK {
            return Err(format!("AMD's DLL refused a configuration ({code:#x})"));
        }
        let mut prepare = f.values.dispatch(frame, cmd, f.depth, f.motion);
        // SAFETY: a preparation on our context, into the presenter's command buffer; the images live through it.
        let code = unsafe { (fns.dispatch)(&mut self.context, &mut prepare.header) };
        if code != OK {
            return Err(format!("AMD's DLL refused a preparation ({code:#x})"));
        }
        let texture = |image: VkImage, usage| Resource {
            resource: image as usize as *mut c_void,
            description: [TEXTURE_2D, self.format, self.size[0], self.size[1], 1, 1, 0, usage],
            state: STATE_UAV,
        };
        let mut outputs = [NO_RESOURCE; 4];
        for (o, &image) in outputs.iter_mut().zip(f.outputs) {
            *o = texture(image, USAGE_UAV);
        }
        let (transfer, luminance) = if self.hdr { (TRANSFER_PQ, [0.0, crate::vk::hdr_settings::settings().peak]) } else { (TRANSFER_SRGB, [0.0, 0.0]) };
        let mut dispatch = DispatchFrameGeneration {
            header: Header { kind: DISPATCH_FRAMEGENERATION, next: null_mut() },
            command_buffer: crate::vk::tape::driver(cmd) as *mut c_void,
            present_color: texture(f.back, 0),
            outputs,
            count: count as u32,
            reset: f.values.reset,
            transfer,
            luminance,
            rect: [0, 0, self.size[0] as i32, self.size[1] as i32],
            frame,
        };
        // SAFETY: as the preparation.
        let code = unsafe { (fns.dispatch)(&mut self.context, &mut dispatch.header) };
        if code != OK {
            return Err(format!("AMD's DLL refused a generation ({code:#x})"));
        }
        super::COUNTS.generated.fetch_add(count as u64, Ordering::Relaxed);
        Ok(())
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        if let Some(fns) = FNS.get() {
            // SAFETY: our context; the presenter waited for the card before dropping the engine.
            unsafe { (fns.destroy)(&mut self.context, null()) };
        }
    }
}
