use std::sync::{Arc, OnceLock};

use crate::frame::{
    CompositionClock, CompositionQuery, CompositionTiming, PresentAttempt, PresentMetrics,
};
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};

use super::VkError;
use super::commands::{CommandPool, Fence};
use super::compose::{Composer, Output, Overlays, PerfHud, Plane};
use super::context::VkContext;
use super::ffi::*;
use super::hdr_surface::hdr10_format;
use super::in_order::{self, Lead};
use crate::vk::image::NativeImage;
use pengvin_win32::window::NativeWindow;

mod warp;

const FRAMES_IN_FLIGHT: usize = 3;
const PRESENT_WAIT_NS: u64 = 100_000_000;
const PACED_ACQUIRE_WAIT_NS: u64 = 1_000_000;
const WITHHELD_AFTER: std::time::Duration = std::time::Duration::from_secs(1);
const RENEW_EVERY: std::time::Duration = std::time::Duration::from_secs(30);

/// Live VSync override (`0` = default / follow `display.vsync`, `1` = off / mailbox or immediate, `2` = on / FIFO).
static LIVE_VSYNC: AtomicU8 = AtomicU8::new(0);
static LIVE_RESIZE_GEN: AtomicU32 = AtomicU32::new(0);

/// Surface presentation capabilities of the active swapchain:
/// bit 0 = native Wayland surface, bit 1 = `VK_PRESENT_MODE_MAILBOX_KHR` supported.
static SURFACE_PRESENT_CAPS: AtomicU8 = AtomicU8::new(0);
const CAP_WAYLAND: u8 = 1 << 0;
const CAP_MAILBOX: u8 = 1 << 1;

/// Whether the active display output exposes VRR.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RefreshSupport {
    #[default]
    Unknown,
    Variable,
    /// Display does not expose VRR; carries the rounded refresh rate in Hz when known.
    Fixed(Option<u32>),
}

/// Display and swapchain facts used to warn when VSync only adds overhead or stalls
/// frame rates below a fixed refresh.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VsyncAdviceContext {
    /// Native Wayland surface whose swapchain offers `MAILBOX` when VSync is off
    /// (already tear-free without `FIFO` vblank stalls).
    pub wayland_mailbox: bool,
    /// Whether the target display exposes VRR or runs at a fixed refresh rate.
    pub refresh: RefreshSupport,
}

fn surface_present_caps(wayland: bool, modes: &[u32]) -> u8 {
    (u8::from(wayland) * CAP_WAYLAND)
        | (u8::from(modes.contains(&VK_PRESENT_MODE_MAILBOX_KHR)) * CAP_MAILBOX)
}

fn caps_have_wayland_mailbox(caps: u8) -> bool {
    (caps & (CAP_WAYLAND | CAP_MAILBOX)) == (CAP_WAYLAND | CAP_MAILBOX)
}

pub fn vsync_advice_context() -> VsyncAdviceContext {
    let caps = SURFACE_PRESENT_CAPS.load(Ordering::Acquire);
    let refresh = match crate::pacing::policy().fixed_refresh_hz() {
        Some(hz) => RefreshSupport::Fixed(Some(hz)),
        None => RefreshSupport::Unknown,
    };
    VsyncAdviceContext {
        wayland_mailbox: caps_have_wayland_mailbox(caps),
        refresh,
    }
}

/// Lightweight, instance-only probe for the launcher GUI: checks whether the current
/// session is native Wayland and a Vulkan physical device exposes `VK_PRESENT_MODE_MAILBOX_KHR`
/// on a bare Wayland surface. Creates no `VkDevice` and caches the result for the process.
pub fn probe_wayland_mailbox() -> bool {
    static PROBED: OnceLock<bool> = OnceLock::new();
    *PROBED.get_or_init(probe_wayland_mailbox_uncached)
}

fn probe_wayland_mailbox_uncached() -> bool {
    let has_wayland = std::env::var_os("WAYLAND_DISPLAY").is_some_and(|v| !v.is_empty())
        || std::env::var_os("WAYLAND_SOCKET").is_some_and(|v| !v.is_empty());
    if !has_wayland {
        return false;
    }
    let Ok(display) = pengvin_win32::wayland::Display::open() else {
        return false;
    };
    let Ok(lib) = VulkanLibrary::load() else {
        return false;
    };
    // SAFETY: `vkCreateInstance` is a standard global Vulkan loader symbol.
    let Some(create_instance): Option<PFN_vkCreateInstance> =
        (unsafe { lib.load_instance_fn(0, c"vkCreateInstance") })
    else {
        return false;
    };
    let exts = [
        c"VK_KHR_surface".as_ptr(),
        c"VK_KHR_wayland_surface".as_ptr(),
    ];
    let app = VkApplicationInfo {
        sType: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        pNext: std::ptr::null(),
        pApplicationName: c"PengVIn".as_ptr(),
        applicationVersion: 1,
        pEngineName: c"PengVIn".as_ptr(),
        engineVersion: 1,
        apiVersion: VK_API_VERSION_1_3,
    };
    let ci = VkInstanceCreateInfo {
        sType: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        pApplicationInfo: &app,
        enabledLayerCount: 0,
        ppEnabledLayerNames: std::ptr::null(),
        enabledExtensionCount: exts.len() as u32,
        ppEnabledExtensionNames: exts.as_ptr(),
    };
    let mut instance: VkInstance = 0;
    // SAFETY: `ci` and its pointed-to arrays live across `vkCreateInstance`.
    if unsafe { create_instance(&ci, std::ptr::null(), &mut instance) } != VK_SUCCESS || instance == 0 {
        return false;
    }
    let result = (|| {
        let inst = VkInstanceFns::load(&lib, instance).ok()?;
        let create_surface = inst.create_wayland_surface_khr?;
        let destroy_surface = inst.destroy_surface_khr?;
        let get_modes = inst.get_physical_device_surface_present_modes_khr?;
        let devices = super::context::device_handles(instance, &inst).ok()?;
        display
            .with_bare_surface(|wl_surface| {
                let sci = VkWaylandSurfaceCreateInfoKHR {
                    sType: VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR,
                    pNext: std::ptr::null(),
                    flags: 0,
                    display: display.raw_display(),
                    surface: wl_surface,
                };
                let mut surface: VkSurfaceKHR = VK_NULL_HANDLE;
                if unsafe { create_surface(instance, &sci, std::ptr::null(), &mut surface) } != VK_SUCCESS
                    || surface == VK_NULL_HANDLE
                {
                    return false;
                }
                let has_mailbox = devices.iter().any(|&phys| {
                    surface_modes(get_modes, phys, surface).is_ok_and(|modes| modes.contains(&VK_PRESENT_MODE_MAILBOX_KHR))
                });
                // SAFETY: `surface` was created on `instance` above and has no swapchain.
                unsafe { destroy_surface(instance, surface, std::ptr::null()) };
                has_mailbox
            })
            .ok()
    })()
    .unwrap_or(false);
    if let Some(destroy_instance) = unsafe { lib.load_instance_fn::<PFN_vkDestroyInstance>(instance, c"vkDestroyInstance") } {
        // SAFETY: all surfaces made on `instance` were destroyed above.
        unsafe { destroy_instance(instance, std::ptr::null()) };
    }
    result
}

pub fn set_live_vsync(enabled: Option<bool>) {
    let val = match enabled {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    LIVE_VSYNC.store(val, Ordering::SeqCst);
}

pub fn request_live_resize() {
    LIVE_RESIZE_GEN.fetch_add(1, Ordering::SeqCst);
}

pub(crate) fn synced_present() -> bool {
    match LIVE_VSYNC.load(Ordering::Acquire) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    crate::settings::settings().vsync
}

/// A Vulkan surface of a native window, destroyed with it.
pub(crate) struct Surface {
    ctx: &'static VkContext,
    pub(crate) handle: VkSurfaceKHR,
    wayland: bool,
    question: Option<pengvin_win32::wayland::Question>,
}

impl Surface {
    pub(crate) fn new(ctx: &'static VkContext, window: NativeWindow) -> Result<Self, VkError> {
        if ctx.inst.destroy_surface_khr.is_none() {
            return Err(VkError::Unsupported("vkDestroySurfaceKHR is missing".into()));
        }
        let wayland = matches!(window, NativeWindow::Wayland { .. });
        let mut handle = VK_NULL_HANDLE;
        match window {
            NativeWindow::Wayland { display, surface } => {
                let create = ctx.inst.create_wayland_surface_khr.ok_or_else(|| {
                    VkError::Unsupported("VK_KHR_wayland_surface not enabled on VkInstance".into())
                })?;
                let ci = VkWaylandSurfaceCreateInfoKHR {
                    sType: VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR,
                    pNext: std::ptr::null(),
                    flags: 0,
                    display,
                    surface,
                };
                // SAFETY: the display's live wl_display and wl_surface, which outlive the Vulkan surface.
                VkError::check("vkCreateWaylandSurfaceKHR", unsafe {
                    create(ctx.instance, &ci, std::ptr::null(), &mut handle)
                })?;
            }
            NativeWindow::X11 { connection, window } => {
                let create = ctx.inst.create_xcb_surface_khr.ok_or_else(|| {
                    VkError::Unsupported("VK_KHR_xcb_surface not enabled on VkInstance".into())
                })?;
                let ci = VkXcbSurfaceCreateInfoKHR {
                    sType: VK_STRUCTURE_TYPE_XCB_SURFACE_CREATE_INFO_KHR,
                    pNext: std::ptr::null(),
                    flags: 0,
                    connection,
                    window,
                };
                // SAFETY: the display's live xcb connection and a window of it, which outlive the Vulkan surface.
                VkError::check("vkCreateXcbSurfaceKHR", unsafe {
                    create(ctx.instance, &ci, std::ptr::null(), &mut handle)
                })?;
            }
        }
        Ok(Self { ctx, handle, wayland, question: pengvin_win32::wayland::Question::of(window) })
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        if let Some(destroy) = self.ctx.inst.destroy_surface_khr {
            // SAFETY: made by `new` on this instance; whatever was made of it (a swapchain) is gone first.
            unsafe { destroy(self.ctx.instance, self.handle, std::ptr::null()) };
        }
    }
}

pub(crate) fn surface_formats(
    ctx: &VkContext,
    surface: VkSurfaceKHR,
) -> Result<Vec<VkSurfaceFormatKHR>, VkError> {
    let get_formats = ctx
        .inst
        .get_physical_device_surface_formats_khr
        .ok_or_else(|| {
            VkError::Unsupported("vkGetPhysicalDeviceSurfaceFormatsKHR missing".into())
        })?;
    VkError::enumerate("vkGetPhysicalDeviceSurfaceFormatsKHR", |count, out| unsafe {
        get_formats(ctx.physical_device, surface, count, out)
    })
}

fn surface_modes(
    get: PFN_vkGetPhysicalDeviceSurfacePresentModesKHR,
    physical: VkPhysicalDevice,
    surface: VkSurfaceKHR,
) -> Result<Vec<u32>, VkError> {
    VkError::enumerate("vkGetPhysicalDeviceSurfacePresentModesKHR", |count, out| unsafe {
        get(physical, surface, count, out)
    })
}

const COMPOSITOR_HOLDS: u32 = 2;

pub(crate) fn present_mode_for(modes: &[u32], synced: bool) -> u32 {
    if synced {
        VK_PRESENT_MODE_FIFO_KHR
    } else if modes.contains(&VK_PRESENT_MODE_MAILBOX_KHR) {
        VK_PRESENT_MODE_MAILBOX_KHR
    } else if modes.contains(&VK_PRESENT_MODE_IMMEDIATE_KHR) {
        VK_PRESENT_MODE_IMMEDIATE_KHR
    } else {
        VK_PRESENT_MODE_FIFO_KHR
    }
}

pub(crate) fn present_mode_name(mode: u32) -> &'static str {
    match mode {
        VK_PRESENT_MODE_IMMEDIATE_KHR => "IMMEDIATE",
        VK_PRESENT_MODE_MAILBOX_KHR => "MAILBOX",
        VK_PRESENT_MODE_FIFO_KHR => "FIFO",
        VK_PRESENT_MODE_FIFO_RELAXED_KHR => "FIFO_RELAXED",
        _ => "other",
    }
}

struct FrameSlot {
    cmd: VkCommandBuffer,
    acquired: VkSemaphore,
    fence: Fence<'static>,
    let_go: Option<Fence<'static>>,
    query: Option<Arc<CompositionQuery>>,
    pending: Option<Vec<Arc<NativeImage>>>,
    depth: Option<Arc<super::compose::Grid>>,
    motion: Option<Arc<super::dlssg::OwnImage>>,
}

impl FrameSlot {
    fn new(ctx: &'static VkContext, cmd: VkCommandBuffer) -> Result<Self, VkError> {
        Ok(Self {
            cmd,
            fence: ctx.fence()?,
            let_go: None,
            acquired: ctx.create_binary_semaphore()?,
            query: None,
            pending: None,
            depth: None,
            motion: None,
        })
    }

    fn is_free(&self) -> Result<bool, VkError> {
        Ok(self.pending.is_none() || self.fence.ctx.wait_fence_for(self.fence.raw, 0)?)
    }

    fn reuse(&mut self) -> Result<bool, VkError> {
        if self.pending.is_some() {
            let wait = crate::light::start();
            {
                let _waiting = pengvin_core::diagnostics::perf::title::waiting(pengvin_core::diagnostics::perf::Subsystem::Fence);
                while !self.fence.ctx.wait_fence_for(self.fence.raw, PRESENT_WAIT_NS)? {
                    if pengvin_win32::psm::ending() {
                        return Ok(false);
                    }
                }
            }
            crate::light::Counter::Fence.since(wait);
            self.pending = None;
            self.depth = None;
            self.motion = None;
        }
        Ok(true)
    }
}

impl Drop for FrameSlot {
    fn drop(&mut self) {
        self.fence.ctx.destroy_semaphore(self.acquired);
    }
}

struct Backbuffer {
    ctx: &'static VkContext,
    image: VkImage,
    view: VkImageView,
    done: VkSemaphore,
}

impl Backbuffer {
    fn new(ctx: &'static VkContext, image: VkImage, format: VkFormat) -> Result<Self, VkError> {
        let info = VkImageViewCreateInfo {
            sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            image,
            viewType: VK_IMAGE_VIEW_TYPE_2D,
            format,
            components: VkComponentMapping::default(),
            subresourceRange: VkImageSubresourceRange::whole(VK_IMAGE_ASPECT_COLOR_BIT, 1, 1),
        };
        let view = VkError::output("vkCreateImageView(swapchain)", |out| unsafe {
            (ctx.dev.create_image_view)(ctx.device, &info, std::ptr::null(), out)
        })?;
        let mut back = Self { ctx, image, view, done: VK_NULL_HANDLE };
        back.done = ctx.create_binary_semaphore()?;
        Ok(back)
    }
}

impl Drop for Backbuffer {
    fn drop(&mut self) {
        unsafe { (self.ctx.dev.destroy_image_view)(self.ctx.device, self.view, std::ptr::null()) };
        self.ctx.destroy_semaphore(self.done);
    }
}

#[derive(Clone, Copy)]
struct Acquired {
    index: u32,
    ready: VkSemaphore,
}

struct Chain {
    ctx: &'static VkContext,
    raw: VkSwapchainKHR,
    amd: Option<super::framegen::Swapchain>,
}

impl Drop for Chain {
    fn drop(&mut self) {
        if let Some(amd) = self.amd.take() {
            amd.destroy(self.ctx, self.raw);
            super::framegen::release_queue();
        } else {
            unsafe { (self.ctx.dev.destroy_swapchain_khr.unwrap())(self.ctx.device, self.raw, std::ptr::null()) };
        }
    }
}

impl Chain {
    fn replace(
        ctx: &'static VkContext,
        mut old: Option<Self>,
        mut ci: VkSwapchainCreateInfoKHR,
        timing: bool,
        amd_pace: Option<bool>,
        format_changed: bool,
    ) -> Result<Self, VkError> {
        if let Some(pace) = amd_pace {
            let attempt = match old.take() {
                Some(mut chain) if !format_changed && chain.amd.as_ref().is_some_and(|amd| amd.extent() == ci.imageExtent) => {
                    let mut handle = chain.raw;
                    let result = chain.amd.as_mut().unwrap().recreate(ctx, &ci, &mut handle, pace);
                    if result == VK_SUCCESS {
                        chain.raw = handle;
                        return Ok(chain);
                    }
                    if result == VK_ERROR_SURFACE_LOST_KHR {
                        return Err(VkError::Vulkan("AMD swapchain recreation", result));
                    }
                    format!("AMD's swapchain could not be made again (VkResult {result})")
                }
                previous => {
                    drop(previous);
                    super::framegen::take_queue();
                    let mut raw = VK_NULL_HANDLE;
                    match super::framegen::Swapchain::create(ctx, &ci, &mut raw, pace) {
                        Some(Ok(amd)) => return Ok(Self { ctx, raw, amd: Some(amd) }),
                        Some(Err(why)) => format!("AMD's swapchain could not stand for PengVIn's: {why}"),
                        None => "AMD's swapchain functions are not available".into(),
                    }
                }
            };
            super::framegen::give_up(&attempt);
        } else {
            drop(old.take_if(|chain| chain.amd.is_some()));
            super::framegen::release_queue();
        }
        if let Some(previous) = &old {
            ci.oldSwapchain = previous.raw;
        }
        if timing {
            ci.flags |= VK_SWAPCHAIN_CREATE_PRESENT_TIMING_BIT_EXT;
        }
        let order = VkSwapchainImagesListedByUsePENGVIN {
            sType: VK_STRUCTURE_TYPE_SWAPCHAIN_IMAGES_LISTED_BY_USE_PENGVIN,
            pNext: ci.pNext,
        };
        if super::host::driver_lists_swapchain_images_by_use(ctx.driver_id) {
            ci.pNext = (&raw const order).cast();
        }
        let raw = VkError::output("vkCreateSwapchainKHR", |out| unsafe {
            (ctx.dev.create_swapchain_khr.unwrap())(ctx.device, &ci, std::ptr::null(), out)
        })?;
        Ok(Self { ctx, raw, amd: None })
    }

    fn images(&self, format: VkFormat) -> Result<Vec<Backbuffer>, VkError> {
        let device = self.ctx.device;
        let images = VkError::enumerate("vkGetSwapchainImagesKHR", |count, out| unsafe {
            match &self.amd {
                Some(amd) => amd.images(device, self.raw, count, out),
                None => (self.ctx.dev.get_swapchain_images_khr.unwrap())(device, self.raw, count, out),
            }
        })?;
        images.into_iter().map(|image| Backbuffer::new(self.ctx, image, format)).collect()
    }

    fn acquire(&self, ready: VkSemaphore, timeout: u64, index: &mut u32) -> VkResult {
        let _waiting = super::sent::idle::doing(super::sent::idle::What::Acquire);
        let _presenting = super::shown::presenting();
        unsafe {
            match &self.amd {
                Some(amd) => amd.acquire(self.ctx.device, self.raw, timeout, ready, index),
                None => (self.ctx.dev.acquire_next_image_khr.unwrap())(self.ctx.device, self.raw, timeout, ready, VK_NULL_HANDLE, index),
            }
        }
    }

    fn acquire_free(&self, ready: VkSemaphore, let_go: VkFence, index: &mut u32) -> VkResult {
        let _presenting = super::shown::presenting();
        unsafe { (self.ctx.dev.acquire_next_image_khr.unwrap())(self.ctx.device, self.raw, 0, ready, let_go, index) }
    }
}

struct Active {
    images: Vec<Backbuffer>,
    acquirable: usize,
    chain: Chain,
    composer: Composer,
    warp: Option<super::compose::warp::Warp>,
    paced_warp: Option<super::compose::warp::Paced>,
    refresh: Option<warp::Refresh>,
    neural: Option<super::dlssnr::Session>,
    /// The swapchain's paced presents ran on `ctx.framegen_present_queue()`.
    dedicated_present: bool,
    /// The swapchain images were created with `VK_SHARING_MODE_CONCURRENT` including `ctx.compute_queue()`.
    concurrent_with_compute: bool,
    /// Latched when `timeout == 0` returns `VK_NOT_READY` and a subsequent non-zero-timeout acquire
    /// succeeds without any intervening paced present (e.g. NVIDIA Wayland `MAILBOX`), so paced
    /// acquires start at `PACED_ACQUIRE_WAIT_NS` instead of stalling 1 ms in `wait_for_present`.
    acquire_needs_wait: bool,
}

pub struct SwapchainPresenter {
    ctx: &'static VkContext,
    /// Dropped after `Drop::drop` has destroyed the swapchain made of it.
    surface: Surface,
    active: Option<Active>,
    neural_build: super::dlssnr::Build,
    format: VkSurfaceFormatKHR,
    composite_alpha: VkFlags,
    extent: VkExtent2D,
    present_mode: u32,
    surface_modes: Vec<u32>,
    output: Output,
    needs_recreate: bool,
    seen_resize_gen: u32,
    present_ids: Result<(), &'static str>,
    /// The id of the time domain presents ask for their records on, or why they ask for none.
    present_timing: Result<u64, &'static str>,
    /// Presents carry the time they are not to be shown before ([`crate::pacing`]'s targets).
    present_at: bool,

    _pool: CommandPool<'static>,
    frames: Vec<FrameSlot>,
    held: smallvec::SmallVec<[Acquired; 4]>,
    withheld: bool,
    renewed: Option<std::time::Instant>,
    composition_clock: OnceLock<Option<CompositionClock>>,
    frame_index: usize,
    hud: crate::hud::Hud,
    mod_overlay: crate::hud::ModOverlay,
    controls: crate::hud::Controls,
    layers: crate::layers::Stack,
    base_rate: super::framegen::BaseRate,
    dlssg: Option<super::dlssg::Generator>,
}

// SAFETY: Synchronized externally by the presenter owner; all Vulkan device/queue calls
// acquire the queue mutex where required.
unsafe impl Send for SwapchainPresenter {}

impl SwapchainPresenter {

    /// A swapchain on the title's window, for `output`.
    pub fn new(
        ctx: &'static VkContext,
        window: NativeWindow,
        width: u32,
        height: u32,
        output: Output,
    ) -> Result<Self, VkError> {
        let surface = Surface::new(ctx, window)?;
        if !ctx.extensions.swapchain
            || ctx.dev.create_swapchain_khr.is_none()
            || ctx.dev.queue_present_khr.is_none()
            || ctx.dev.destroy_swapchain_khr.is_none()
            || ctx.dev.get_swapchain_images_khr.is_none()
            || ctx.dev.acquire_next_image_khr.is_none()
        {
            return Err(VkError::Unsupported(
                "VK_KHR_swapchain not available on VkDevice".into(),
            ));
        }

        if let Some(get_support) = ctx.inst.get_physical_device_surface_support_khr {
            let mut supported: VkBool32 = VK_FALSE;
            VkError::check("vkGetPhysicalDeviceSurfaceSupportKHR", unsafe {
                get_support(
                    ctx.physical_device,
                    ctx.graphics_queue().family(),
                    surface.handle,
                    &mut supported,
                )
            })?;
            if supported == VK_FALSE {
                return Err(VkError::Unsupported(
                    "graphics queue family does not support presenting to this surface".into(),
                ));
            }
        }

        let (pool, cmds) = ctx.commands::<FRAMES_IN_FLIGHT>(
            ctx.graphics_queue(), VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        )?;
        let frames = cmds.into_iter().map(|cmd| FrameSlot::new(ctx, cmd)).collect::<Result<_, _>>()?;
        let mut presenter = Self {
            ctx,
            surface,
            active: None,
            neural_build: Default::default(),
            format: VkSurfaceFormatKHR::default(),
            composite_alpha: 0,
            extent: VkExtent2D {
                width: width.max(1),
                height: height.max(1),
            },
            present_mode: VK_PRESENT_MODE_FIFO_KHR,
            surface_modes: Vec::new(),
            output,
            needs_recreate: false,
            seen_resize_gen: LIVE_RESIZE_GEN.load(Ordering::Acquire),
            present_ids: Err("no swapchain yet"),
            present_timing: Err("no swapchain yet"),
            present_at: false,
            _pool: pool,
            frames,
            composition_clock: OnceLock::new(),
            frame_index: 0,
            hud: crate::hud::Hud::new(FRAMES_IN_FLIGHT),
            mod_overlay: crate::hud::ModOverlay::new(FRAMES_IN_FLIGHT),
            controls: crate::hud::Controls::new(FRAMES_IN_FLIGHT),
            layers: crate::layers::Stack::new(FRAMES_IN_FLIGHT),
            base_rate: super::framegen::BaseRate::default(),
            dlssg: None,
            held: Default::default(),
            withheld: false,
            renewed: None,
        };
        // Made before the first swapchain, which takes its extra images, usage and present settings only from a
        // generator that is there. AMD's frame generation (asked for: it holds a queue) takes the swapchain instead.
        if !super::framegen::holds_queue() {
            presenter.dlssg = super::dlssg::Generator::new(ctx, FRAMES_IN_FLIGHT);
        }
        presenter.recreate_swapchain()?;
        Ok(presenter)
    }

    pub fn present_mode(&self) -> &'static str {
        present_mode_name(self.present_mode)
    }

    pub fn surface_modes(&self) -> Vec<&'static str> {
        self.surface_modes.iter().map(|&m| present_mode_name(m)).collect()
    }

    /// Whether the surface reports when presents go out, and whether it also takes a time to show one at.
    fn timing_surface(&self) -> Result<bool, &'static str> {
        if !self.ctx.extensions.present_timing
            || self.ctx.dev.get_past_presentation_timing_ext.is_none()
            || self.ctx.dev.set_swapchain_present_timing_queue_size_ext.is_none()
        {
            return Err("the device lacks VK_EXT_present_timing");
        }
        let Some(get_caps2) = self.ctx.inst.get_physical_device_surface_capabilities2_khr else {
            return Err("the instance lacks VK_KHR_get_surface_capabilities2");
        };
        let mut timing = VkPresentTimingSurfaceCapabilitiesEXT {
            sType: VK_STRUCTURE_TYPE_PRESENT_TIMING_SURFACE_CAPABILITIES_EXT,
            pNext: std::ptr::null_mut(),
            presentTimingSupported: 0,
            presentAtAbsoluteTimeSupported: 0,
            presentAtRelativeTimeSupported: 0,
            presentStageQueries: 0,
        };
        let info = VkPhysicalDeviceSurfaceInfo2KHR {
            sType: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR,
            pNext: std::ptr::null(),
            surface: self.surface.handle,
        };
        // SAFETY: plain data, every field written by the driver or zero.
        let mut caps = VkSurfaceCapabilities2KHR {
            sType: VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR,
            pNext: (&raw mut timing).cast(),
            surfaceCapabilities: unsafe { std::mem::zeroed() },
        };
        let res = unsafe { get_caps2(self.ctx.physical_device, &info, &mut caps) };
        timing_from_surface(res, timing.presentTimingSupported != 0, timing.presentStageQueries)?;
        let at_time = timing.presentAtAbsoluteTimeSupported != 0;
        static TOLD: std::sync::Once = std::sync::Once::new();
        TOLD.call_once(|| {
            tracing::info!(
                surface = at_time,
                device = self.ctx.extensions.present_at_time,
                relative = timing.presentAtRelativeTimeSupported != 0,
                "presents at an absolute time (the surface; the device)"
            )
        });
        Ok(at_time && self.ctx.extensions.present_at_time)
    }

    pub(super) fn timing_queue(ctx: &VkContext, swapchain: VkSwapchainKHR) -> Result<(), &'static str> {
        let set = ctx.dev.set_swapchain_present_timing_queue_size_ext.ok_or("the device lacks VK_EXT_present_timing")?;
        match unsafe { set(ctx.device, swapchain, super::shown::TIMING_QUEUE) } {
            VK_SUCCESS => Ok(()),
            _ => Err("vkSetSwapchainPresentTimingQueueSizeEXT failed"),
        }
    }

    pub(super) fn time_domains(ctx: &VkContext, swapchain: VkSwapchainKHR) -> Result<Vec<(i32, u64)>, &'static str> {
        let get = ctx.dev.get_swapchain_time_domain_properties_ext.ok_or("the device lacks VK_EXT_present_timing")?;
        let mut domains = [0i32; 8];
        let mut ids = [0u64; 8];
        let mut props = VkSwapchainTimeDomainPropertiesEXT {
            sType: VK_STRUCTURE_TYPE_SWAPCHAIN_TIME_DOMAIN_PROPERTIES_EXT,
            pNext: std::ptr::null_mut(),
            timeDomainCount: domains.len() as u32,
            pTimeDomains: domains.as_mut_ptr(),
            pTimeDomainIds: ids.as_mut_ptr(),
        };
        // SAFETY: both arrays hold `timeDomainCount` entries, as many as the call may write; the counter is not asked.
        let res = unsafe { get(ctx.device, swapchain, &mut props, std::ptr::null_mut()) };
        if res != VK_SUCCESS && res != VK_INCOMPLETE {
            return Err("vkGetSwapchainTimeDomainPropertiesEXT failed");
        }
        let n = (props.timeDomainCount as usize).min(domains.len());
        Ok(domains[..n].iter().copied().zip(ids[..n].iter().copied()).collect())
    }

    /// The id of the time domain presents ask for their records on: one the swapchain offers, read beside
    /// `CLOCK_MONOTONIC` ([`super::shown::offered`]).
    fn time_domain(&self, swapchain: VkSwapchainKHR) -> Result<u64, &'static str> {
        Self::timing_queue(self.ctx, swapchain)?;
        let offered = Self::time_domains(self.ctx, swapchain)?;
        super::shown::offered(self.ctx, swapchain, offered).ok_or("the swapchain offers no time domain read beside CLOCK_MONOTONIC")
    }

    pub fn extent(&self) -> VkExtent2D {
        self.extent
    }

    pub fn format(&self) -> VkSurfaceFormatKHR {
        self.format
    }

    pub fn is_opaque(&self) -> bool {
        self.composite_alpha == VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        let width = width.max(1);
        let height = height.max(1);
        if self.extent.width != width || self.extent.height != height {
            self.extent = VkExtent2D { width, height };
            self.needs_recreate = true;
        }
    }

    /// A generator that gave up goes, after presenting what it holds; the swapchain is then made again without
    /// what it needed (extra images, the copy usage, present ids and timing off).
    fn drop_dlssg_given_up(&mut self) -> Result<(), VkError> {
        if self.dlssg.is_some() && !super::dlssg::generating() {
            super::dlssg::Generator::retire(&mut self.dlssg)?;
            self.needs_recreate = true;
        }
        Ok(())
    }

    fn patience(&self) -> std::time::Duration {
        if self.withheld { std::time::Duration::from_nanos(PRESENT_WAIT_NS) } else { WITHHELD_AFTER }
    }

    fn compositor_answers(&mut self) -> bool {
        let patience = self.patience();
        if self.surface.question.as_mut().is_none_or(|question| question.answered(patience)) {
            return true;
        }
        if !std::mem::replace(&mut self.withheld, true) {
            tracing::warn!("the compositor does not answer: the title goes on, and its frames are not shown");
        }
        self.needs_recreate = true;
        false
    }

    fn recreate_swapchain(&mut self) -> Result<bool, VkError> {
        // A frame the pacing thread still holds is presented on the swapchain it was acquired from.
        if let Some(dlssg) = &self.dlssg {
            dlssg.flush();
            dlssg.take_pacing_error()?;
        }
        let (width, height) = (self.extent.width, self.extent.height);
        let get_caps = self
            .ctx
            .inst
            .get_physical_device_surface_capabilities_khr
            .ok_or_else(|| {
                VkError::Unsupported("vkGetPhysicalDeviceSurfaceCapabilitiesKHR missing".into())
            })?;
        let get_modes = self
            .ctx
            .inst
            .get_physical_device_surface_present_modes_khr
            .ok_or_else(|| {
                VkError::Unsupported("vkGetPhysicalDeviceSurfacePresentModesKHR missing".into())
            })?;
        let mut caps = VkSurfaceCapabilitiesKHR::default();
        VkError::check("vkGetPhysicalDeviceSurfaceCapabilitiesKHR", unsafe {
            get_caps(self.ctx.physical_device, self.surface.handle, &mut caps)
        })?;
        if caps.currentExtent.width == 0 || caps.currentExtent.height == 0 {
            self.needs_recreate = true;
            return Ok(false);
        }
        self.ctx.graphics_queue().wait_idle(self.ctx)?;
        if self.dlssg.is_some() {
            self.ctx.compute_queue().wait_idle(self.ctx)?;
        }
        if self.active.as_ref().is_some_and(|a| a.dedicated_present)
            && let Some(pq) = self.ctx.framegen_present_queue()
        {
            pq.wait_idle(self.ctx)?;
        }
        if let Some(framegen) = self.amd() {
            framegen.drain();
        }

        let stands = super::framegen::stands();
        let formats = surface_formats(self.ctx, self.surface.handle)?;
        let chosen_format = if self.output == Output::Hdr10 {
            hdr10_format(&formats).ok_or_else(|| {
                VkError::Unsupported(
                    "the title's window does not offer a packed HDR10 surface format".into(),
                )
            })?
        } else {
            formats
                .iter()
                .copied()
                .find(|f| {
                    f.format == VK_FORMAT_B8G8R8A8_UNORM
                        && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR
                })
                .or_else(|| {
                    formats.iter().copied().find(|f| {
                        f.format == VK_FORMAT_R8G8B8A8_UNORM
                            && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR
                    })
                })
                .or_else(|| {
                    formats
                        .iter()
                        .copied()
                        .find(|f| f.colorSpace != VK_COLOR_SPACE_HDR10_ST2084_EXT)
                })
                .ok_or_else(|| VkError::Unsupported("surface reports no SDR format".into()))?
        };

        let modes = surface_modes(get_modes, self.ctx.physical_device, self.surface.handle)?;
        let synced = synced_present();
        let present_mode = present_mode_for(&modes, synced);
        crate::pacing::policy().set_aim(synced);

        let extent = if caps.currentExtent.width != u32::MAX {
            caps.currentExtent
        } else {
            VkExtent2D {
                width: width
                    .max(1)
                    .clamp(caps.minImageExtent.width, caps.maxImageExtent.width.max(1)),
                height: height.max(1).clamp(
                    caps.minImageExtent.height,
                    caps.maxImageExtent.height.max(1),
                ),
            }
        };

        // NVIDIA's frame generation copies the composed frame out of the swapchain's image: without that usage on
        // this surface it cannot run, and the swapchain is made as without it.
        if self.dlssg.is_some() && caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT == 0 {
            super::dlssg::give_up("the surface's images cannot be copied from (no VK_IMAGE_USAGE_TRANSFER_SRC_BIT)");
        }
        self.drop_dlssg_given_up()?;
        let mut neural = super::dlssnr::Session::for_surface(
            self.ctx, chosen_format, caps.supportedUsageFlags, extent,
        );
        let dlssg_extra = self.dlssg.as_ref().map_or(0, super::dlssg::Generator::extra_swapchain_images);
        let held = if self.surface.wayland && !stands && present_mode == VK_PRESENT_MODE_MAILBOX_KHR { COMPOSITOR_HOLDS } else { 0 };
        let mut image_count = (caps.minImageCount + 1 + held + dlssg_extra).max(FRAMES_IN_FLIGHT as u32);
        if caps.maxImageCount > 0 {
            image_count = image_count.min(caps.maxImageCount);
        }

        let composite_alpha =
            if (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) != 0 {
                VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
            } else {
                1u32 << caps.supportedCompositeAlpha.trailing_zeros()
            };

        let format_changed = self.format.format != chosen_format.format
            || self.format.colorSpace != chosen_format.colorSpace;
        let next_composer = (format_changed || self.active.is_none())
            .then(|| Composer::new(self.ctx, chosen_format.format, self.output)).transpose()?;
        // Use the same decision for image sharing and the pacing thread's queue.
        let prefer_dedicated = self.dlssg.as_ref().is_some_and(|g| g.prefers_dedicated_present());
        let supported_present_family = (prefer_dedicated && !stands)
            .then(|| self.ctx.framegen_present_queue())
            .flatten()
            .filter(|pq| {
                let Some(get_support) = self.ctx.inst.get_physical_device_surface_support_khr else {
                    return false;
                };
                let mut supported = 0u32;
                let res = unsafe {
                    get_support(self.ctx.physical_device, pq.family(), self.surface.handle, &mut supported)
                };
                res == VK_SUCCESS && supported != 0
            })
            .map(|pq| pq.family());
        let gfx_family = self.ctx.graphics_queue().family();
        let (dedicated_present_family, concurrent_families) =
            dedicated_present_sharing(prefer_dedicated, stands, supported_present_family, gfx_family);
        let latency = (!stands).then(|| super::reflex::create_info(self.ctx, self.surface.handle, present_mode)).flatten();
        let ci = VkSwapchainCreateInfoKHR {
            sType: VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
            pNext: latency.as_ref().map_or(std::ptr::null(), |info| std::ptr::from_ref(info).cast()),
            flags: 0,
            surface: self.surface.handle,
            minImageCount: image_count,
            imageFormat: chosen_format.format,
            imageColorSpace: chosen_format.colorSpace,
            imageExtent: extent,
            imageArrayLayers: 1,
            imageUsage: VK_IMAGE_USAGE_TRANSFER_DST_BIT
                | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                | if self.dlssg.is_some() || neural.is_some() { VK_IMAGE_USAGE_TRANSFER_SRC_BIT } else { 0 },
            imageSharingMode: if concurrent_families.is_some() {
                VK_SHARING_MODE_CONCURRENT
            } else {
                VK_SHARING_MODE_EXCLUSIVE
            },
            queueFamilyIndexCount: if concurrent_families.is_some() { 2 } else { 0 },
            pQueueFamilyIndices: concurrent_families
                .as_ref()
                .map_or(std::ptr::null(), |f| f.as_ptr()),
            preTransform: if (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) != 0
            {
                VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR
            } else {
                caps.currentTransform
            },
            compositeAlpha: composite_alpha,
            presentMode: present_mode,
            clipped: VK_TRUE,
            oldSwapchain: VK_NULL_HANDLE,
        };

        let timing_surface = self.timing_surface();
        let pace_amd = self.surface.wayland && present_mode == VK_PRESENT_MODE_MAILBOX_KHR && timing_surface.is_ok();
        if let Some(active) = &mut self.active
            && let Some(next) = &neural
            && let Some(mut previous) = active.neural.take_if(|old| old.compatible(next))
        {
            previous.pause();
            neural = Some(previous);
        } else {
            self.neural_build.retire();
        }
        super::reflex::swapchain(VK_NULL_HANDLE);
        let _retiring = super::shown::retiring();
        self.needs_recreate = true;
        let (old, composer) = match self.active.take() {
            Some(Active { images, chain, composer, .. }) => {
                drop(images);
                (Some(chain), next_composer.unwrap_or(composer))
            }
            None => (None, next_composer.expect("first swapchain")),
        };
        let chain = Chain::replace(self.ctx, old, ci, timing_surface.is_ok(), stands.then_some(pace_amd), format_changed)?;
        if latency.is_some() {
            super::reflex::swapchain(chain.raw);
        }
        let dedicated = dedicated_present_family.is_some() && chain.amd.is_none();
        let concurrent_with_compute = chain.amd.is_none()
            && concurrent_families.is_some_and(|f| f.contains(&self.ctx.compute_queue().family()));
        if let Some(dlssg) = &self.dlssg {
            dlssg.set_dedicated_present(dedicated);
            if !prefer_dedicated && !stands && chain.amd.is_none() {
                tracing::info!(gfx_family, "Frame generation: paced FSR presents use the graphics queue");
            }
            if dedicated {
                tracing::info!(
                    present_family = dedicated_present_family.unwrap(),
                    gfx_family,
                    concurrent = concurrent_families.is_some(),
                    "Frame generation: paced presents use the dedicated present queue"
                );
            }
        }
        let images = chain.images(chosen_format.format)?;
        let acquirable = images.len().saturating_sub(caps.minImageCount as usize);
        let amd = chain.amd.is_some();
        self.present_ids = present_ids_on(
            self.ctx.extensions.present_wait && self.ctx.dev.wait_for_present_khr.is_some(),
            amd,
        ).and(if self.dlssg.is_some() { Err("DLSS frame generation controls presentation") } else { Ok(()) });
        self.present_timing = match (amd, timing_surface) {
            (true, _) => Err("AMD's frame generation swapchain presents"),
            (false, Err(why)) => Err(why),
            (false, Ok(_)) => self.time_domain(chain.raw),
        };
        self.present_at = matches!(timing_surface, Ok(true)) && self.present_timing.is_ok();
        // Start each swapchain with the active mode where DRM can identify it. Presentation
        // feedback supersedes it with the exact period, but some presenters never report one.
        let monitor = pengvin_win32::settings::settings().monitor.as_ref().map(|m| m.as_str());
        let refresh = menu_refresh_ns(&pengvin_linux::drm::connected_connectors(), monitor);
        crate::pacing::policy().set_menu_refresh(refresh);
        if let Err(why) = self.present_timing {
            static TOLD: pengvin_probe::Mutex<Vec<&'static str>> = pengvin_probe::Mutex::new(Vec::new());
            let mut told = TOLD.lock().unwrap_or_else(|e| e.into_inner());
            if !told.contains(&why) {
                told.push(why);
                tracing::info!(why, "presents do not ask when their first pixel went out: a present's wait returning counts as shown");
            }
        }
        self.set_hdr_metadata(&chain);
        let warping = super::dlssg::warp_enabled() && chain.amd.is_none();
        let paced_warp = if warping && self.dlssg.is_some() {
            super::compose::warp::Paced::new(&composer, extent)
                .inspect_err(|why| tracing::warn!(%why, "Frame Warp: using normal interpolation")).ok()
        } else {
            None
        };
        let warp = if warping && self.dlssg.is_none() {
            super::compose::warp::Warp::new(&composer, extent)
                .inspect_err(|why| tracing::warn!(%why, "Frame Warp: using normal presentation")).ok()
        } else {
            None
        };
        let refresh = warp.as_ref().filter(|_| acquirable > 0)
            .and_then(|_| warp::Refresh::new(self.ctx, &chain, present_mode, self.present_timing.is_ok()));
        self.active = Some(Active {
            images,
            acquirable,
            chain,
            composer,
            neural,
            warp,
            paced_warp,
            refresh,
            dedicated_present: dedicated,
            concurrent_with_compute,
            acquire_needs_wait: false,
        });
        self.format = chosen_format;
        self.composite_alpha = composite_alpha;
        self.extent = extent;
        self.present_mode = present_mode;
        SURFACE_PRESENT_CAPS.store(surface_present_caps(self.surface.wayland, &modes), Ordering::Release);
        self.surface_modes = modes;
        self.needs_recreate = false;
        if format_changed || (width, height) != (extent.width, extent.height) {
            tracing::info!(
                format = self.format.format,
                color_space = self.format.colorSpace,
                width = extent.width,
                height = extent.height,
                vsync = synced,
                "title swapchain recreated"
            );
        }
        tracing::info!(
            present_mode = present_mode_name(present_mode),
            synced,
            surface_modes = ?self.surface_modes.iter().map(|&m| present_mode_name(m)).collect::<Vec<_>>(),
            "title swapchain present mode"
        );
        Ok(true)
    }

    fn amd(&self) -> Option<&super::framegen::Swapchain> {
        self.active.as_ref()?.chain.amd.as_ref()
    }

    fn set_hdr_metadata(&self, chain: &Chain) {
        if self.output != Output::Hdr10 {
            return;
        }
        let settings = super::hdr_settings::settings();
        // The title is told this display's luminance (`XDisplayTryEnableHdrMode`) and grades for it, so the content
        // stays inside it: the compositor need not tone-map.
        let (max_content, max_average) = (settings.peak, settings.full_frame);
        let metadata = VkHdrMetadataEXT {
            sType: VK_STRUCTURE_TYPE_HDR_METADATA_EXT,
            pNext: std::ptr::null(),
            displayPrimaryRed: VkXYColorEXT { x: 0.708, y: 0.292 },
            displayPrimaryGreen: VkXYColorEXT { x: 0.170, y: 0.797 },
            displayPrimaryBlue: VkXYColorEXT { x: 0.131, y: 0.046 },
            whitePoint: VkXYColorEXT {
                x: 0.3127,
                y: 0.3290,
            },
            maxLuminance: settings.peak,
            minLuminance: settings.min,
            maxContentLightLevel: max_content,
            maxFrameAverageLightLevel: max_average,
        };
        if !self.ctx.extensions.hdr_metadata {
            tracing::info!(
                "HDR10 swapchain metadata unavailable; continuing without VK_EXT_hdr_metadata"
            );
            return;
        }
        if let Some(framegen) = &chain.amd {
            // AMD's handle means nothing to the driver: the DLL's own function hands the metadata on.
            if !framegen.set_hdr_metadata(self.ctx.device, chain.raw, &metadata) {
                tracing::warn!("frame generation: AMD's DLL gave no HDR metadata function; the swapchain goes without");
                return;
            }
            tracing::info!(peak_nits = settings.peak, "HDR10 swapchain metadata set through AMD's swapchain");
        } else if let Some(set_metadata) = self.ctx.dev.set_hdr_metadata_ext {
            // SAFETY: this swapchain belongs to the device, and both one-element arrays
            // remain valid for the duration of vkSetHdrMetadataEXT.
            unsafe {
                set_metadata(self.ctx.device, 1, &chain.raw, &metadata);
            }
            tracing::info!(
                peak_nits = settings.peak,
                peak_from = ?settings.peak_from,
                minimum_nits = metadata.minLuminance,
                max_content_nits = max_content,
                max_frame_average_nits = max_average,
                "HDR10 swapchain metadata set"
            );
        } else {
            tracing::warn!(
                "VK_EXT_hdr_metadata was enabled but vkSetHdrMetadataEXT could not be loaded"
            );
        }
    }

    /// `title_frame` is the title's frame current at its PresentX, for Anti-Lag's PRESENT update.
    pub fn present(&mut self, planes: &[Plane], title_frame: u64) -> Result<bool, VkError> {
        self.present_sampled(&crate::frame::FrameContext::default(), planes, Output::for_planes(planes), title_frame, &mut None, &mut Vec::new(), None)
    }

    fn composition_query(
        &mut self,
        slot: usize,
        attempt: Option<&PresentAttempt>,
    ) -> Option<Arc<CompositionQuery>> {
        let clock = self
            .composition_clock
            .get_or_init(|| {
                CompositionClock::for_queue(self.ctx, self.ctx.graphics_queue().family())
            })
            .as_ref()?;
        let pool = &mut self.frames[slot].query;
        if pool.is_none() {
            *pool = clock.allocate_present();
        }
        let pool = pool.as_mut()?;
        if Arc::get_mut(pool).is_none() && let Some(attempt) = attempt {
            attempt.refresh_queries();
        }
        // The slot fence has already completed and exclusive ownership rules out a concurrent reader.
        let query = Arc::get_mut(pool)?;
        if let Some(attempt) = attempt {
            clock.reset_present(query, attempt.key());
        } else {
            clock.reset(query, crate::light::QUERY_EPOCH);
        }
        Some(Arc::clone(pool))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn present_sampled(
        &mut self,
        frame: &crate::frame::FrameContext,
        planes: &[Plane],
        output: Output,
        title_frame: u64,
        attempt: &mut Option<PresentAttempt>,
        retired: &mut Vec<Arc<NativeImage>>,
        lead: Option<&mut dyn Lead>,
    ) -> Result<bool, VkError> {
        self.invalidate_held()?;
        let slot = self.frame_index;
        let presented = self.present_acquired(frame, planes, output, title_frame, attempt, retired, lead);
        if let Err(VkError::Vulkan(op, VK_ERROR_DEVICE_LOST)) = &presented {
            let why = match *op {
                "vkQueueSubmit2" => "VK_ERROR_DEVICE_LOST in vkQueueSubmit2",
                "vkQueuePresentKHR" => "VK_ERROR_DEVICE_LOST in vkQueuePresentKHR",
                _ => "VK_ERROR_DEVICE_LOST during PresentX",
            };
            crate::console_side::report_failure(why, true);
            return presented;
        }
        if presented.is_err() {
            self.needs_recreate = true;
            if !self.held.is_empty() && self.frames[slot].pending.is_none() {
                self.hud.invalidate_upload();
                self.mod_overlay.invalidate_upload();
                self.controls.invalidate_upload();
                self.layers.invalidate_upload();
            }
        }
        self.invalidate_held()?;
        presented
    }

    fn acquire_image(&mut self, semaphore: VkSemaphore) -> Option<VkResult> {
        let asked = std::time::Instant::now();
        let patience = self.patience();
        let deadline = (self.dlssg.is_some() && !self.held.is_empty())
            .then(|| std::time::Instant::now() + std::time::Duration::from_nanos(PRESENT_WAIT_NS));
        let mut attempt = 0u32;
        let mut zero_not_ready_at = None;
        while !pengvin_win32::psm::ending() {
            let pacing = self.dlssg.as_ref().map(super::dlssg::Generator::pacing_snapshot);
            let paced_pending = pacing.is_some_and(|(_, pending)| pending);
            let needs_wait = self.active.as_ref().unwrap().acquire_needs_wait;
            // Keep attempt 0 non-blocking while the pacer has queued frames so `shown::presenting()`
            // is not held across a wait. When the pacer is idle, once latched for a WSI that skips
            // image reclaim at `timeout == 0`, or after a non-blocking attempt sees no image ready,
            // pass >= 1 ms so blocking acquire paths can dispatch compositor release events.
            let timeout = if paced_pending {
                if !needs_wait && attempt == 0 { 0 } else { PACED_ACQUIRE_WAIT_NS }
            } else {
                deadline.map_or(PRESENT_WAIT_NS, |d| {
                    let left = u64::try_from(
                        d.saturating_duration_since(std::time::Instant::now()).as_nanos(),
                    )
                    .unwrap_or(u64::MAX);
                    left.clamp(PACED_ACQUIRE_WAIT_NS, PRESENT_WAIT_NS)
                })
            };
            let mut index = 0;
            let res = self.active.as_ref().unwrap().chain.acquire(semaphore, timeout, &mut index);
            if matches!(res, VK_TIMEOUT | VK_NOT_READY) {
                if timeout == 0 && res == VK_NOT_READY {
                    zero_not_ready_at = pacing.map(|(seen, _)| seen);
                }
                let keep_trying = if self.held.is_empty() {
                    asked.elapsed() < patience
                } else {
                    deadline.is_some_and(|d| std::time::Instant::now() < d)
                };
                if keep_trying {
                    if let (Some(dlssg), Some((seen, true))) = (&self.dlssg, pacing) {
                        dlssg.wait_for_present(seen, std::time::Duration::from_millis(1));
                    } else if res == VK_NOT_READY {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                    attempt = attempt.saturating_add(1);
                    continue;
                }
                if self.held.is_empty() {
                    if !std::mem::replace(&mut self.withheld, true) {
                        tracing::warn!("the compositor gives no image back: the title goes on, and its frames are not shown");
                    }
                    if self.renewed.is_none_or(|at| at.elapsed() >= RENEW_EVERY) {
                        self.renewed = Some(std::time::Instant::now());
                        self.needs_recreate = true;
                    }
                    return None;
                }
                return (!pengvin_win32::psm::ending()).then_some(res);
            }
            if present_accepted(res) {
                if std::mem::take(&mut self.withheld) {
                    tracing::info!("the title's frames are shown again");
                }
                if let (Some(seen_at_zero), Some(dlssg)) = (zero_not_ready_at, &self.dlssg)
                    && timeout > 0
                    && dlssg.pacing_snapshot().0 == seen_at_zero
                {
                    self.active.as_mut().unwrap().acquire_needs_wait = true;
                }
                self.held.push(Acquired { index, ready: semaphore });
            }
            return Some(res);
        }
        None
    }

    fn acquire_free(&mut self, slot: usize) -> Result<Option<(VkResult, bool)>, VkError> {
        let let_go = match self.frames[slot].let_go.take() {
            Some(fence) => {
                VkError::check("vkResetFences(acquire)", unsafe {
                    (self.ctx.dev.reset_fences)(self.ctx.device, 1, &fence.raw)
                })?;
                fence
            }
            None => self.ctx.fence()?,
        };
        let ready = self.frames[slot].acquired;
        let mut index = 0;
        let chain = &self.active.as_ref().expect("created before acquisition").chain;
        let res = chain.acquire_free(ready, let_go.raw, &mut index);
        if !present_accepted(res) {
            self.frames[slot].let_go = Some(let_go);
            return Ok(None);
        }
        self.held.push(Acquired { index, ready });
        let free = self.ctx.wait_fence_for(let_go.raw, 0)?;
        if free {
            self.frames[slot].let_go = Some(let_go);
        }
        Ok(Some((res, free)))
    }

    fn invalidate_held(&mut self) -> Result<(), VkError> {
        if self.held.is_empty() {
            return Ok(());
        }
        let waits: smallvec::SmallVec<[_; 8]> = self.held.iter().map(|image| VkSemaphoreSubmitInfo::point(image.ready, 0)).collect();
        let batch = super::Submission { waits: &waits, ..Default::default() };
        self.needs_recreate = true;
        let drained = self.ctx.graphics_queue().submit2(self.ctx, batch, VK_NULL_HANDLE);
        if matches!(drained, Err(VkError::Vulkan(_, VK_ERROR_DEVICE_LOST))) {
            crate::console_side::report_failure("VK_ERROR_DEVICE_LOST in vkQueueSubmit2", true);
        }
        drained?;
        self.held.clear();
        Ok(())
    }

    fn present_acquired(
        &mut self,
        frame: &crate::frame::FrameContext,
        planes: &[Plane],
        output: Output,
        title_frame: u64,
        attempt: &mut Option<PresentAttempt>,
        retired: &mut Vec<Arc<NativeImage>>,
        mut lead: Option<&mut dyn Lead>,
    ) -> Result<bool, VkError> {
        let mut observation = crate::frame::Observation(None);
        if planes.is_empty() || pengvin_win32::psm::ending() {
            return Ok(false);
        }
        pengvin_win32::steam_overlay::answer_recording();
        let hdr10 = output == Output::Hdr10;
        if output != self.output {
            self.output = output;
            self.needs_recreate = true;
        }
        if !self.surface_modes.is_empty()
            && present_mode_for(&self.surface_modes, synced_present()) != self.present_mode
        {
            self.needs_recreate = true;
        }
        let rgen = LIVE_RESIZE_GEN.load(Ordering::Acquire);
        if rgen != self.seen_resize_gen {
            self.seen_resize_gen = rgen;
            self.needs_recreate = true;
        }
        if super::dlssg::apply_switch() || self.dlssg.as_ref().is_some_and(super::dlssg::Generator::stopped) {
            self.base_rate.clear();
            super::dlssg::Generator::retire(&mut self.dlssg)?;
            self.dlssg = super::dlssg::Generator::new(self.ctx, FRAMES_IN_FLIGHT);
            self.needs_recreate = true;
        }
        // FSR multi-frame generation is wanted only once the title's FidelityFX DLL is served with the shim, after the
        // first swapchain (made while AMD's frame generation held its queue): its generator comes then. A generator that
        // fails gives up (no longer wanted); one not yet active returns at once.
        if self.dlssg.is_none() && self.amd().is_none() && super::dlssg::wanted() && !super::framegen::stands() {
            self.dlssg = super::dlssg::Generator::new(self.ctx, FRAMES_IN_FLIGHT);
            self.needs_recreate |= self.dlssg.is_some();
        }
        if self.amd().is_some() != super::framegen::stands() {
            self.needs_recreate = true;
        }
        self.drop_dlssg_given_up()?;
        let slot = self.frame_index;
        if let Some(leading) = lead.as_deref_mut() {
            let plain = !self.needs_recreate
                && self.dlssg.is_none()
                && self.active.as_ref().is_some_and(|a| a.chain.amd.is_none() && a.warp.is_none() && a.neural.is_none());
            if !plain {
                leading.alone();
                lead = None;
            } else if leading.waiting() && !self.frames[slot].is_free()? {
                leading.go();
            }
        }
        if self.needs_recreate && !(self.compositor_answers() && self.recreate_swapchain()?) {
            return Ok(false);
        }
        self.mod_overlay.request(self.extent, &frame.hud);
        let flight = &mut self.frames[slot];
        if !flight.reuse()? {
            return Ok(false);
        }
        let fence = flight.fence.raw;
        let acquire_sem = flight.acquired;
        let cmd = flight.cmd;

        let layer = frame.hud.layer.clone();
        let active = self.active.as_ref().expect("created before acquisition");
        // Flush the old gameplay batch before the first native menu frame. Direct
        // presents also keep the menu cadence out of the generator's smoothing history.
        let menu_open = crate::pacing::policy().menu_open();
        let allow_dlssg = !menu_open && active.chain.amd.is_none() && matches!(layer, crate::hud::BenchmarkLayer::None);
        let mut generation = None;
        let mut planned_frames = 0usize;
        if let Some(dlssg) = self.dlssg.as_mut() {
            if allow_dlssg {
                let hud_prepared = planes
                    .get(1)
                    .and_then(|p| super::compose::floating::prepared_count(title_frame, p.image));
                planned_frames = dlssg.fittable_frames(active.chain.raw, active.acquirable, hud_prepared);
                if dlssg.reserve_for(active.acquirable, planned_frames) {
                    self.needs_recreate = true;
                }
                dlssg.take_pacing_error()?;
                generation = dlssg.begin(slot, title_frame, self.extent, self.format)?;
            } else {
                if menu_open {
                    dlssg.suspend_for_menu();
                }
                if dlssg.flush() {
                    self.needs_recreate = true;
                }
                dlssg.take_pacing_error()?;
            }
        }

        let acquire = crate::light::start();
        let acquiring = pengvin_core::diagnostics::perf::title::waiting(pengvin_core::diagnostics::perf::Subsystem::Acquire);
        let mut early = None;
        if let Some(leading) = lead.as_deref_mut().filter(|lead| lead.waiting()) {
            let got = self.acquire_free(slot)?;
            early = got.map(|(res, _)| res);
            if !matches!(got, Some((_, true))) {
                leading.go();
            }
        }
        let Some(acq_res) = early.map_or_else(|| self.acquire_image(acquire_sem), Some) else { return Ok(false) };
        if acq_res == VK_ERROR_OUT_OF_DATE_KHR {
            // Made for the old swapchain's size.
            generation = None;
            if let Some(leading) = lead.take() {
                leading.alone();
            }
            if !(self.compositor_answers() && self.recreate_swapchain()?) {
                return Ok(false);
            }
            let Some(retry) = self.acquire_image(acquire_sem) else { return Ok(false) };
            if !present_accepted(retry) {
                return Err(VkError::Vulkan("vkAcquireNextImageKHR(retry)", retry));
            }
        } else if !present_accepted(acq_res) {
            return Err(VkError::Vulkan("vkAcquireNextImageKHR", acq_res));
        }
        drop(acquiring);
        crate::light::Counter::Acquire.since(acquire);
        let plan = crate::pacing::accept();
        let image_index = self.held[0].index;
        let active = self.active.as_ref().expect("acquired swapchain");
        let to_acquire = match (&generation, &self.dlssg) {
            (Some(g), Some(dlssg)) if !g.values.reset => {
                let frames = planned_frames.min(active.acquirable);
                if active.acquirable < dlssg.requested_frames() {
                    static TOLD: std::sync::Once = std::sync::Once::new();
                    TOLD.call_once(|| {
                        tracing::warn!(images = active.images.len(), acquirable = active.acquirable, generated = frames,
                            "Frame generation: the swapchain has too few images for every generated frame; fewer are shown");
                    });
                }
                Some(frames)
            }
            _ => None,
        };
        if let Some(frames) = to_acquire {
            for k in 0..frames {
                let semaphore = self.dlssg.as_ref().unwrap().acquire_semaphore(slot, k);
                let Some(result) = self.acquire_image(semaphore) else { return Ok(false) };
                match result {
                    VK_SUCCESS => {}
                    VK_SUBOPTIMAL_KHR => self.needs_recreate = true,
                    VK_ERROR_OUT_OF_DATE_KHR => {
                        self.needs_recreate = true;
                        break;
                    }
                    VK_TIMEOUT | VK_NOT_READY => break,
                    other => return Err(VkError::Vulkan("vkAcquireNextImageKHR(generated)", other)),
                }
            }
            if self.held.len() == 1 {
                generation = None;
            }
        }


        VkError::check("vkResetCommandBuffer(present)", unsafe {
            (self.ctx.dev.reset_command_buffer)(cmd, 0)
        })?;

        self.ctx.begin_commands(cmd, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT)?;
        crate::vk::probe::began(cmd, 0, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT);
        if lead.is_some() || in_order::own() {
            self.ctx.memory_barrier(cmd);
        }
        let benchmark = attempt.is_some() && self.amd().is_none();
        let query = if benchmark || crate::light::sample_gpu(crate::light::Stage::Composition) {
            self.composition_query(slot, attempt.as_ref())
        } else {
            None
        };
        if let Some(query) = &query {
            unsafe {
                (self.ctx.dev.cmd_write_timestamp2)(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, query.pool(), 0);
            }
        }

        let active = self.active.as_mut().unwrap();
        let composer = &active.composer;
        let chain = &mut active.chain;
        let swapchain = chain.raw;
        let image = &active.images[image_index as usize];
        let generated_images = &self.held[1..];
        let sdr_output = self.format.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
        let presenting = chain.amd.as_mut().map(|fg| fg.configure(swapchain));
        self.layers.prepare(self.ctx, cmd, slot, self.extent, frame);
        let title_has_ui = planes.len() == 2;
        let mut overlays = self.layers.planes().peekable();
        let combined_planes: smallvec::SmallVec<[Plane<'_>; 6]>;
        let planes = if overlays.peek().is_some() {
            combined_planes = planes.iter().copied().chain(overlays).collect();
            combined_planes.as_slice()
        } else {
            planes
        };
        if pengvin_core::picture::wanted()
            && let Some(rect) = planes.first().and_then(|base| super::compose::picture_in(base, self.extent))
        {
            pengvin_core::picture::publish(rect, (self.extent.width, self.extent.height));
        }
        let hdr_composition = hdr10.then(|| composer.prepare_hdr10(planes, self.extent)).transpose()?;
        // Also discard completed builds on surfaces where neural rendering is unavailable.
        let available = self.neural_build.reap();
        let amd_over = chain.amd.as_ref().is_some_and(|fg| fg.shows_over());
        let generating = amd_over || generation.is_some();
        let requested = available && active.neural.is_some() && super::dlssnr::enabled();
        // Both effects need the same unadorned real frame. Keep the HUD separate
        // through interpolation and composite it once for each displayed frame.
        let split = (generating || requested).then_some(composer).and_then(|composer| {
            let mut over = composer.split(planes, self.extent, sdr_output)?;
            composer.cache_layer(&mut over, self.extent, generation.is_none())?;
            if generating && title_has_ui {
                over.track_hud(title_frame, planes.len());
            }
            if generating && planes.len() > 1 {
                static FIRST: std::sync::Once = std::sync::Once::new();
                FIRST.call_once(|| tracing::info!(hdr10, amd_over, planes = planes.len(),
                    "frame generation: interpolating the scene without the title's UI"));
            }
            Some(over)
        });
        let neural = active.neural.as_mut().and_then(|session| {
            if requested && split.is_some() && session.ready(&mut self.neural_build, self.ctx) {
                Some(session)
            } else {
                session.pause();
                None
            }
        });
        let motion = neural.as_ref().and_then(|_| super::dlssg::take_motion(title_frame))
            .filter(|_| planes.first().is_some_and(|base| super::compose::fills(base, self.extent)));
        let (over, standalone) = if generating { (split, None) } else { (None, split) };
        let warped = active.warp.as_mut().and_then(|warp| {
            if !allow_dlssg || neural.is_some() || over.is_some() || !super::dlssg::warp_enabled() {
                warp.clear();
                return None;
            }
            warp.prepare(composer, title_frame, planes, sdr_output)
        });
        let curtain;
        let mut hud = PresentMetrics {
            sim_to_present_ns: plan.and_then(|p| p.sim_to_present_ns),
            ..PresentMetrics::default()
        };
        let mut hud_query = false;
        let mut shown_hud = crate::hud::HeldPanels::default();
        let mut recorded = None;
        let level = frame.hud.level;
        let dlssg_timed = generation.is_some()
            && self.present_timing.is_ok()
            && (crate::hud::enabled(level) || crate::light::capturing() || super::dlssg::refresh_slots() || super::dlssg::evens_screen());
        let counts = if dlssg_timed {
            self.dlssg.as_mut().and_then(|g| g.frame_counts(swapchain))
        } else {
            None
        };
        let mut async_fsr_pending = None;
        {
            let started = attempt.is_some().then(std::time::Instant::now);
            let picture = crate::hud::Picture {
                image: image.image,
                extent: self.extent,
                format: self.format.format,
                pq: hdr10,
                shown: if chain.amd.is_some() {
                    Some(pengvin_win32::vk_thunk::dll_presents())
                } else {
                    counts.map(|(shown, _)| shown)
                },
                made: counts.map(|(_, made)| made),
            };
            let pass = crate::layers::Pass { ctx: self.ctx, cmd, slot, extent: self.extent };
            // With AMD's frame generation the performance HUD is copied over each frame it shows (`record_held`);
            // the mods' overlay and the controls' feedback are planes on every path.
            let perf_hud = if chain.amd.is_none() {
                self.hud.prepare(pass, &picture, &layer, level);
                hud.cpu_ns = started.map(|start| start.elapsed().as_nanos() as u64);
                hud.no_plane = !crate::hud::enabled(level);
                self.hud
                    .plane()
                    .map(|plane| PerfHud { plane, query: query.as_ref().map(|query| query.pool()) })
            } else {
                None
            };
            self.mod_overlay.prepare(pass, &picture, &layer);
            let mod_overlay = self.mod_overlay.plane().map(|plane| PerfHud { plane, query: None });
            self.controls.prepare(pass, &picture, &layer, &frame.hud);
            let controls = self.controls.plane().map(|plane| PerfHud { plane, query: None });
            let banners = self.layers.banners();
            let overlays = Overlays {
                mod_overlay,
                controls,
                perf_hud,
                layered: self.layers.surface(),
                banners: &banners,
            };
            let mut scene_copy = Some(picture.image);
            let drawn = if let (Some(warp), Some(split)) = (&mut active.warp, warped.as_ref()) {
                warp.record(composer, cmd, planes, (picture.image, image.view), split, overlays)
            } else if let Some(over) = &over {
                let direct = generation.as_ref().and(self.dlssg.as_ref()).and_then(|g| g.scene_target(cmd, self.format.format));
                let (target, view) = direct.unwrap_or((picture.image, image.view));
                let layout = if direct.is_some() && neural.is_none() {
                    VK_IMAGE_LAYOUT_GENERAL
                } else {
                    VK_IMAGE_LAYOUT_PRESENT_SRC_KHR
                };
                composer.record_scene(cmd, planes, target, view, picture.extent, layout);
                if let Some(session) = neural {
                    session.record(cmd, target, title_frame, motion.as_ref());
                    if direct.is_some() {
                        use super::dlssg::{barrier, image_barrier, COLOUR};
                        barrier(self.ctx, cmd, &[image_barrier(target, COLOUR, layout, VK_IMAGE_LAYOUT_GENERAL)]);
                    }
                }
                if direct.is_some() {
                    scene_copy = None;
                }
                // Static UI is composed once. With motion each output needs
                // its own layer, including the final unshifted real frame.
                if over.moving() {
                    None
                } else {
                    composer.record_layer(cmd, self.extent, over, overlays, 0.0)
                }
            } else if let (Some(session), Some(split)) = (neural, standalone) {
                composer.record_scene(cmd, planes, picture.image, image.view, picture.extent, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR);
                session.record(cmd, picture.image, title_frame, motion.as_ref());
                composer.record_over_scene(cmd, (picture.image, image.view), picture.extent, &split, overlays)
            } else {
                composer.record_with_overlays(
                    cmd, planes, (picture.image, image.view, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR),
                    picture.extent, sdr_output, hdr_composition.as_ref(), overlays,
                )
            };
            let drawn = std::cell::Cell::new(drawn);
            if let (Some(generation), Some(dlssg)) = (generation.take(), self.dlssg.as_mut()) {
                let targets: Vec<_> = generated_images.iter().map(|a| active.images[a.index as usize].image).collect();
                let pair = active.paced_warp.as_mut().filter(|_| super::dlssg::warp_enabled())
                    .and_then(|warp| warp.sample(title_frame, &generation, planes, over.as_ref()?));
                let moving = over.as_ref().is_some_and(|o| o.moving());
                let mut async_hud_layers = None;
                if pair.is_none()
                    && dlssg.can_async_fsr(self.format, active.concurrent_with_compute, targets.len())
                    && (scene_copy.is_some() || over.is_some())
                {
                    if moving {
                        if let Some(over) = &over {
                            let mut layers_out = Vec::with_capacity(targets.len());
                            let mut ok = true;
                            for k in 0..targets.len() {
                                let remaining = (targets.len() - k) as f32 / (targets.len() + 1) as f32;
                                let mut gen_overlays = overlays;
                                if let Some(hud) = &mut gen_overlays.perf_hud {
                                    hud.query = None;
                                }
                                if let Some(view) = composer.record_phase_layer(cmd, self.extent, over, gen_overlays, remaining, k) {
                                    layers_out.push(Some(view));
                                } else {
                                    ok = false;
                                    break;
                                }
                            }
                            if ok {
                                let cost = composer.record_layer(cmd, self.extent, over, overlays, 0.0);
                                drawn.set(cost);
                                async_hud_layers = Some(layers_out);
                            }
                        }
                    } else {
                        async_hud_layers = Some(vec![over.as_ref().and_then(|o| o.cached_view()); targets.len()]);
                    }
                }
                if let Some(hud_layers) = async_hud_layers {
                    let compose_real = over.as_ref().map(|over| |source: VkImageView| {
                        composer.combine_layer(
                            cmd, (source, VK_IMAGE_LAYOUT_GENERAL),
                            (image.image, image.view, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR), self.extent, over,
                        );
                    });
                    if let Some((timeline, prev_done, v_scene)) = dlssg.record_async_fsr_gfx(
                        cmd,
                        scene_copy,
                        compose_real.as_ref().map(|f| f as &dyn Fn(VkImageView)),
                    ) {
                        async_fsr_pending = Some((generation, targets, hud_layers, timeline, prev_done, v_scene));
                    }
                } else {
                    let (ready, values) = (generation.ready, generation.values);
                    let combine = over.as_ref().map(|over| |k: usize, source, remaining| {
                        if over.moving() {
                            let real = k == generated_images.len();
                            let mut layers = overlays;
                            if !real && let Some(hud) = &mut layers.perf_hud {
                                hud.query = None;
                            }
                            let cost = composer.record_layer(cmd, self.extent, over, layers, remaining);
                            if real {
                                drawn.set(cost);
                            }
                        }
                        let target = generated_images.get(k).map_or(image, |a| &active.images[a.index as usize]);
                        if let Some(pair) = &pair && pair.draw(composer, cmd, (target.image, target.view), source, remaining) {
                            return;
                        }
                        composer.combine_layer(
                            cmd, (source, VK_IMAGE_LAYOUT_GENERAL),
                            (target.image, target.view, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR), self.extent, over,
                        );
                    });
                    let made = dlssg.record(cmd, slot, generation, scene_copy, &targets,
                        combine.as_ref().map(|draw| draw as &dyn Fn(usize, VkImageView, f32)));
                    if let Some(cap) = &mut dlssg.capture {
                        cap.composed(slot, cmd, self.format.format, &targets, picture.image, made);
                    }
                    recorded = Some((ready, values, made));
                }
            }
            if let Some(draw) = drawn.get() {
                hud.cpu_ns = hud.cpu_ns.map(|prepare| prepare + draw);
                hud_query = true;
            }
            if chain.amd.is_some() {
                if hud_after_generation(amd_over, over.is_some()) {
                    shown_hud = self.hud.record_held(self.ctx, cmd, slot, &picture, &frame.hud);
                } else {
                    self.hud.record(self.ctx, cmd, slot, &picture, &frame.hud);
                }
            }
            curtain = self.hud.record_benchmark(self.ctx, cmd, slot, &picture, layer);
        }

        if let Some(query) = &query {
            unsafe {
                (self.ctx.dev.cmd_write_timestamp2)(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, query.pool(), 1);
            }
        }
        crate::vk::probe::ending(cmd);
        let async_recorded = async_fsr_pending.is_some();
        let mut discard = |generator: &mut Option<super::dlssg::Generator>| {
            if let Some(session) = &mut active.neural {
                session.pause();
            }
            if (recorded.is_some() || async_recorded) && let Some(dlssg) = generator {
                dlssg.discard_recording(slot);
            }
        };
        VkError::check("vkEndCommandBuffer(present)", unsafe {
            (self.ctx.dev.end_command_buffer)(cmd)
        }).inspect_err(|_| discard(&mut self.dlssg))?;

        let render_done_sem = image.done;
        let mut batch = super::SubmitBatch::new(&[cmd], &[(acquire_sem, 0)], &[(render_done_sem, 0)], &[]);
        if let Some(warp) = &active.warp && let Some((producer, value)) = warp.ready() {
            batch.waits.push(VkSemaphoreSubmitInfo::point(producer, value));
            self.frames[slot].depth = warp.depth();
        }
        if let Some(motion) = motion {
            batch.waits.push(VkSemaphoreSubmitInfo::point(motion.ready.0, motion.ready.1));
            self.frames[slot].motion = Some(motion.image);
        }
        let mut generated = Vec::new();
        let mut batch_done = None;
        let composition = match query {
            Some(query) => CompositionTiming::Pending { query, submitted_ns: crate::frame::monotonic_ns(), with_hud: hud_query },
            None if attempt.is_some()
                && self.composition_clock.get().is_some_and(Option::is_some) =>
            {
                CompositionTiming::Lost
            }
            None => CompositionTiming::Unavailable,
        };
        VkError::check("vkResetFences(present)", unsafe {
            (self.ctx.dev.reset_fences)(self.ctx.device, 1, &fence)
        }).inspect_err(|_| discard(&mut self.dlssg))?;
        if let Some((generation, targets, hud_layers, timeline, prev_done, v_scene)) = async_fsr_pending {
            let (ready, values) = (generation.ready, generation.values);
            let mut gen_waits = Vec::with_capacity(generated_images.len());
            let mut gen_signals = Vec::with_capacity(generated_images.len());
            for &Acquired { index, ready: semaphore } in generated_images {
                let done = active.images[index as usize].done;
                generated.push((index, done));
                gen_waits.push(semaphore);
                gen_signals.push(done);
            }
            if prev_done > 0 {
                batch.waits.push(VkSemaphoreSubmitInfo::point(timeline, prev_done));
            }
            batch.signals.push(VkSemaphoreSubmitInfo::point(timeline, v_scene));
            self.ctx.graphics_queue().submit_marked(self.ctx, batch.view(), VK_NULL_HANDLE, true)
                .inspect_err(|_| discard(&mut self.dlssg))?;
            // Graphics has consumed `self.held[0].ready`; drop it now so a compute failure
            // cannot make `invalidate_held()` double-wait on the already-consumed semaphore.
            let _ = self.held.remove(0);
            let done_sig = self.dlssg.as_mut().unwrap().next_signal();
            batch_done = Some(done_sig);
            let made = self.dlssg.as_mut().unwrap().submit_async_fsr_compute(
                slot,
                generation,
                &targets,
                &gen_waits,
                &gen_signals,
                batch_done,
                &hud_layers,
                self.format.format,
                v_scene,
                fence,
            ).inspect_err(|_| {
                let wait = [VkSemaphoreSubmitInfo::point(timeline, v_scene)];
                let empty = super::Submission { waits: &wait, ..Default::default() };
                if self.ctx.compute_queue().submit2(self.ctx, empty, fence).is_ok() {
                    self.frames[slot].pending = Some(std::mem::take(retired));
                } else {
                    let _ = self.ctx.graphics_queue().wait_idle(self.ctx);
                }
                discard(&mut self.dlssg);
            })?;
            recorded = Some((ready, values, made));
            self.frames[slot].pending = Some(std::mem::take(retired));
            self.held.clear();
        } else {
            if let Some(dlssg) = self.dlssg.as_mut()
                && let Some((sem, val)) = dlssg.take_async_fsr_wait()
            {
                batch.waits.push(VkSemaphoreSubmitInfo::point(sem, val));
            }
            if let (Some(((producer, value), _, _)), Some(dlssg)) = (recorded, self.dlssg.as_mut()) {
                batch.waits.push(VkSemaphoreSubmitInfo::point(producer, value));
                for &Acquired { index, ready: semaphore } in generated_images {
                    let done = active.images[index as usize].done;
                    generated.push((index, done));
                    batch.waits.push(VkSemaphoreSubmitInfo::point(semaphore, 0));
                    batch.signals.push(VkSemaphoreSubmitInfo::point(done, 0));
                }
                if !generated_images.is_empty() {
                    let done_sig = dlssg.next_signal();
                    batch_done = Some(done_sig);
                    batch.signals.push(VkSemaphoreSubmitInfo::point(done_sig.0, done_sig.1));
                }
            } else {
                batch.waits[0].stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            }
            lead.as_deref_mut()
                .and_then(|lead| lead.with(&batch, fence))
                .unwrap_or_else(|| self.ctx.graphics_queue().submit_marked(self.ctx, batch.view(), fence, true))
                .inspect_err(|_| discard(&mut self.dlssg))?;
            self.frames[slot].pending = Some(std::mem::take(retired));
            if recorded.is_some() {
                self.held.clear();
            } else {
                self.held.remove(0);
            }
        }

        if !benchmark && let CompositionTiming::Pending { query, .. } = &composition {
            crate::light::query(crate::light::Stage::Composition, Arc::clone(query));
        }

        let present_id = self.present_ids.is_ok().then(|| super::reflex::present_id(title_frame));
        let timing_asked = present_id.is_some() && self.present_timing.is_ok() && super::shown::may_time(swapchain);
        // Given no time, Mesa's Wayland swapchain asks for half a millisecond before the next refresh. A compositor that
        // picks its picture earlier misses that refresh each time, and vsync halves the rate: ask for the frame at once.
        let not_before = (self.present_at && shown_in_order(self.present_mode))
            .then(|| plan.map(|p| p.target.not_before).filter(|&t| t != 0).unwrap_or_else(crate::frame::monotonic_ns));
        let domain = self.present_timing.unwrap_or_default();
        let timing = present_timing(not_before, domain, |t| {
            super::shown::to_domain(self.ctx, swapchain, self.present_timing.ok()?, t)
        });
        let timings = VkPresentTimingsInfoEXT {
            sType: VK_STRUCTURE_TYPE_PRESENT_TIMINGS_INFO_EXT,
            pNext: std::ptr::null(),
            swapchainCount: 1,
            pTimingInfos: &timing,
        };
        let id_info = present_id.as_ref().map(|id| VkPresentIdKHR {
            sType: VK_STRUCTURE_TYPE_PRESENT_ID_KHR,
            pNext: if timing_asked { (&raw const timings).cast() } else { std::ptr::null() },
            swapchainCount: 1,
            pPresentIds: id,
        });
        let present_info = VkPresentInfoKHR {
            sType: VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
            pNext: id_info.as_ref().map_or(std::ptr::null(), |info| {
                (info as *const VkPresentIdKHR).cast()
            }),
            waitSemaphoreCount: 1,
            pWaitSemaphores: &render_done_sem,
            swapchainCount: 1,
            pSwapchains: &swapchain,
            pImageIndices: &image_index,
            pResults: std::ptr::null_mut(),
        };
        super::anti_lag::present(title_frame);
        // A title frame that generated nothing goes out through the pacing thread too, after the frames it still
        // holds and paced like them: presented here at once, it would go out beside them and they would not be shown.
        // The pacing thread presents under `shown::presenting` itself, so it is not held here.
        let paced_plain = recorded.is_none() && allow_dlssg && self.dlssg.is_some();
        let guard = (recorded.is_none() && !paced_plain).then(super::shown::presenting);
        // No first pixel of this present goes out before its call begins: the lower bound of when it went out.
        let handed = std::time::Instant::now();
        let handing = pengvin_core::diagnostics::perf::title::waiting(pengvin_core::diagnostics::perf::Subsystem::Present);
        let direct = recorded.is_none() && chain.amd.is_none() && !paced_plain;
        let timing = (self.present_timing.ok(), dlssg_timed);
        let pres_res = if let (Some((_, values, made)), Some(dlssg)) = (recorded, self.dlssg.as_mut()) {
            let result = dlssg.present(swapchain, &generated, made, (image_index, render_done_sem), timing, batch_done);
            dlssg.recorded(title_frame, present_accepted(result).then_some((values, made + 1)));
            result
        } else if let Some(dlssg) = self.dlssg.as_mut().filter(|_| paced_plain) {
            let result = dlssg.present(swapchain, &[], 0, (image_index, render_done_sem), (timing.0, false), None);
            dlssg.recorded(title_frame, None);
            result
        } else if let Some(amd) = &chain.amd {
            // AMD's present submits to the graphics queue through `framegen`'s submit, which takes the lock.
            let q = *self.ctx.graphics_queue().lock();
            let shown = super::framegen::Shown { composer, over, hud: shown_hud,
                mod_overlay: self.mod_overlay.plane().map(|plane| PerfHud { plane, query: None }),
                controls: self.controls.plane().map(|plane| PerfHud { plane, query: None }),
                layered: self.layers.surface(),
                overlays: self.layers.banners(),
            };
            super::framegen::presenting(&shown, || unsafe { amd.present(q, &present_info) })
        } else {
            if let Some(dlssg) = self.dlssg.as_mut() {
                dlssg.recorded(title_frame, None);
            }
            let q = self.ctx.graphics_queue().lock();
            unsafe { (self.ctx.dev.queue_present_khr.unwrap())(*q, &present_info) }
        };
        drop(handing);
        if present_accepted(pres_res) {
            // When the generator normally owns presentation there is no present-wait
            // thread to report a mode change or a new swapchain's refresh in the menu.
            if menu_open && direct && present_id.is_none() && self.present_timing.is_ok()
                && let Some(period) = guard.as_ref().and_then(|g| super::shown::refresh_period(g, self.ctx, swapchain))
            {
                crate::pacing::policy().set_menu_refresh(period.as_nanos() as u64);
            }
            crate::light::history();
            if crate::settings::settings().frame_generation_guard {
                if chain.amd.is_some() || self.dlssg.is_some() {
                    self.base_rate.presented(std::time::Instant::now(), menu_open);
                } else {
                    self.base_rate.clear();
                }
            }
            crate::upscaler::rendered(direct);
            if crate::light::enabled() {
                crate::light::Counter::Present.add(handed.elapsed().as_nanos() as u64);
                crate::light::rendered(self.extent.width, self.extent.height, hdr10);
            }
        }
        super::anti_lag::present_done(title_frame);
        let timed = match (present_id, &guard) {
            (Some(id), Some(guard)) if timing_asked => super::shown::time_asked(guard, swapchain, id, pres_res),
            _ => false,
        };
        drop(guard);
        observation.0 = Some(pres_res);
        drop(observation);
        if let Some(attempt) = attempt.take() {
            let present_id = attempt.id();
            if chain.amd.is_some() {
                // AMD's replacement does not expose the base frame's host WSI result.
                attempt.unobserved();
            } else {
                attempt.wsi(pres_res, composition, self.ctx.extensions.calibrated_timestamps, hud);
            }
            // INFO is an unbuffered stderr write: only curtain changes, not every measured present.
            static LAST_CURTAIN: AtomicU8 = AtomicU8::new(2);
            let now = u8::from(curtain);
            if LAST_CURTAIN.swap(now, Ordering::Relaxed) != now {
                tracing::info!(
                    target: "pengvin::benchmark",
                    present_id,
                    curtain = if curtain { "on" } else { "off" },
                    accepted = pres_res == VK_SUCCESS || pres_res == VK_SUBOPTIMAL_KHR,
                    "benchmark present curtain"
                );
            }
        }
        pengvin_probe::emit!(Present {
            id: present_id.unwrap_or(0),
            frame: crate::frame::current(),
            step: pengvin_probe::facts::PresentStep::Handed,
            at: 0,
        });
        drop(presenting);
        match pres_res {
            VK_SUCCESS => {}
            VK_SUBOPTIMAL_KHR | VK_ERROR_OUT_OF_DATE_KHR => {
                self.needs_recreate = true;
            }
            other => return Err(VkError::Vulkan("vkQueuePresentKHR", other)),
        }
        if let Some(dlssg) = &self.dlssg {
            dlssg.take_pacing_error()?;
        }
        if let Some(id) = present_id.filter(|_| present_accepted(pres_res)) {
            if let Some(plan) = &plan {
                crate::pacing::policy().aimed(id, plan);
            }
            super::shown::queued(self.ctx, swapchain, id, timed, self.present_timing.is_ok(), handed, self.extent);
        }

        self.frame_index = (self.frame_index + 1) % FRAMES_IN_FLIGHT;
        Ok(present_accepted(pres_res))
    }
}

fn menu_refresh_ns(screens: &[pengvin_linux::drm::ConnectorInfo], monitor: Option<&str>) -> u64 {
    let mut rates = screens.iter()
        .filter(|s| monitor.is_none_or(|name| s.name.eq_ignore_ascii_case(name)))
        .map(|s| s.refresh_hz.unwrap_or(0));
    // An unreadable output can still host the window. Every candidate must agree.
    match rates.next() {
        Some(hz) if hz != 0 && rates.all(|other| other == hz) => 1_000_000_000u64.div_ceil(u64::from(hz)),
        _ => 0,
    }
}

fn present_ids_on(device_can: bool, framegen: bool) -> Result<(), &'static str> {
    if !device_can {
        Err("the device lacks VK_KHR_present_id and VK_KHR_present_wait")
    } else if framegen {
        Err("AMD's frame generation swapchain presents")
    } else {
        Ok(())
    }
}

fn timing_from_surface(res: i32, supported: bool, stages: u32) -> Result<(), &'static str> {
    if res != VK_SUCCESS {
        Err("vkGetPhysicalDeviceSurfaceCapabilities2KHR failed")
    } else if !supported {
        Err("the surface does not report present timing (no presentation feedback)")
    } else if stages & VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT == 0 {
        Err("the surface does not report when a present's first pixel went out")
    } else {
        Ok(())
    }
}

/// A present's timing: when its first pixel went out is asked on `domain`; one aimed at a refresh carries its target's
/// `not_before` there (`to_domain` places a CLOCK_MONOTONIC time on it), three quarters of a refresh ahead of that
/// refresh, and the presentation engine shows it on the first refresh at or after that time: its target, never the
/// refresh before. Without `VK_PRESENT_TIMING_INFO_PRESENT_AT_NEAREST_REFRESH_CYCLE_BIT_EXT`: gamescope (whose WSI layer
/// hands a present's timing to it) and Mesa's Wayland swapchain take just under half a refresh off a time with it,
/// gamescope half of the window's cycle, which its frame limiter lengthens; with it, frames went out a refresh before
/// their target.
pub(super) fn present_timing(not_before: Option<u64>, domain: u64, to_domain: impl FnOnce(u64) -> Option<u64>) -> VkPresentTimingInfoEXT {
    VkPresentTimingInfoEXT {
        sType: VK_STRUCTURE_TYPE_PRESENT_TIMING_INFO_EXT,
        pNext: std::ptr::null(),
        flags: 0,
        targetTime: not_before.and_then(to_domain).unwrap_or(0),
        timeDomainId: domain,
        presentStageQueries: VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT,
        targetTimeDomainPresentStage: VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT,
    }
}

fn shown_in_order(mode: u32) -> bool {
    mode == VK_PRESENT_MODE_FIFO_KHR || mode == VK_PRESENT_MODE_FIFO_RELAXED_KHR
}

/// Bracketed composes wait at all commands: the start stamp is top of pipe and may run before a colour-output wait.
fn present_accepted(result: VkResult) -> bool {
    result == VK_SUCCESS || result == VK_SUBOPTIMAL_KHR
}

impl Drop for SwapchainPresenter {
    fn drop(&mut self) {
        self.base_rate.clear();
        SURFACE_PRESENT_CAPS.store(0, Ordering::Release);
        if let Some(generator) = self.dlssg.take() {
            generator.destroy();
        } else {
            let _ = self.ctx.graphics_queue().wait_idle(self.ctx);
        }
        if self.active.as_ref().is_some_and(|a| a.dedicated_present)
            && let Some(pq) = self.ctx.framegen_present_queue()
        {
            let _ = pq.wait_idle(self.ctx);
        }
        super::reflex::swapchain(VK_NULL_HANDLE);
        let _retiring = super::shown::retiring();
        drop(self.active.take());
        self.hud.destroy();
        self.mod_overlay.destroy();
        self.controls.destroy();
        self.layers.destroy();
    }
}

fn hud_after_generation(shows_over: bool, split: bool) -> bool {
    shows_over || split
}

fn dedicated_present_sharing(
    prefer_dedicated: bool,
    stands: bool,
    present_family: Option<u32>,
    gfx_family: u32,
) -> (Option<u32>, Option<[u32; 2]>) {
    let dedicated_family = (prefer_dedicated && !stands).then_some(present_family).flatten();
    let concurrent = dedicated_family
        .filter(|&f| f != gfx_family)
        .map(|f| [gfx_family, f]);
    (dedicated_family, concurrent)
}
