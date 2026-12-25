//! DLSSNR-AMD records on the presenter's graphics queue, where its temporal history
//! and scratch space are used in submission order. The presenter drains the queue
//! before dropping a runtime or replacing its swapchain.

use pengvin_probe::{Mutex, MutexGuard};
use std::ffi::{CStr, CString, c_char, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Once, OnceLock};
use std::thread::{self, JoinHandle};

use super::VkContext;
use super::context::VkQueueHandle;
use super::dlssg::TitleMotion;
use super::ffi::*;

mod hdr;

pub const LIBRARY: &str = "libpengvin-dlssnr.so";
pub const RELEASE: &str = "0.1.1-alpha-hotfix";
pub const MODEL_SMALL: &str = "CC_SMALL_FP8.bin";
pub const MODEL_SILVER: &str = "CC_SILVER_AARDWOLD.bin";

// Setup writes this stamp only for adapters with the v2 controls export.
pub const BUILD_STAMP: &str = "build-v2.sha256";

// Keep in sync with PengvinControls in bridge.cpp.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Controls {
    pub style: u32,
    pub intensity: f32,
    pub local_tone: f32,
    pub local_structure: f32,
    pub skin_structure: f32,
    pub history_strength: f32,
    pub automatic_mask: bool,
    pub skin_linked: bool,
    pub seed_fixed: bool,
    pub pre_history: bool,
    pub style_grade: bool,
    pub grade_acceleration: bool,
    pub history_f16: bool,
}

const _: () = assert!(std::mem::size_of::<Controls>() == 32);

impl Controls {
    pub const DEFAULT: Self = Self {
        style: 0,
        intensity: 1.0,
        local_tone: 1.0,
        local_structure: 1.0,
        skin_structure: 1.0,
        history_strength: 1.0,
        automatic_mask: true,
        skin_linked: true,
        seed_fixed: false,
        pre_history: true,
        style_grade: true,
        grade_acceleration: true,
        history_f16: true,
    };
}

static CONTROLS: Mutex<Controls> = Mutex::new(Controls::DEFAULT);

pub fn controls() -> Controls {
    *CONTROLS.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn edit_controls(edit: impl FnOnce(&mut Controls)) {
    edit(&mut CONTROLS.lock().unwrap_or_else(|e| e.into_inner()));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Models {
    small: bool,
    silver: bool,
}

impl Models {
    fn installed(root: &Path) -> Self {
        let data = root.join("dlssnr-amd");
        let has = |name: &str, bytes| {
            data.join(name)
                .metadata()
                .is_ok_and(|f| f.is_file() && f.len() == bytes)
        };
        Self {
            small: has(MODEL_SMALL, 113_917_248),
            silver: has(MODEL_SILVER, 147_756_560),
        }
    }

    fn network(self, prefer_silver: bool) -> Option<i32> {
        match (self.small, self.silver) {
            (false, false) => None,
            (false, true) => Some(0),
            (true, true) if prefer_silver => Some(0),
            _ => Some(1),
        }
    }
}

pub struct Installation {
    root: PathBuf,
    network: i32,
    pub selectable: bool,
    pub adjustable: bool,
}

static INSTALLATION: OnceLock<Installation> = OnceLock::new();
static ENABLED: AtomicBool = AtomicBool::new(false);
/// The installed adapter takes the title's motion vectors.
static TAKES_MOTION: AtomicBool = AtomicBool::new(false);

fn installation(root: &Path, prefer_silver: bool) -> Option<Installation> {
    if !root.join(LIBRARY).is_file() || !root.join("dlssnr-amd/shaders/temporal").is_dir() {
        return None;
    }
    let models = Models::installed(root);
    Some(Installation {
        root: root.into(),
        network: models.network(prefer_silver)?,
        selectable: models.small && models.silver,
        adjustable: root.join(BUILD_STAMP).is_file(),
    })
}

pub fn inspect(root: &Path) -> Option<Installation> {
    installation(root, false)
}

pub fn installed(root: &Path) -> bool {
    inspect(root).is_some()
}

pub fn configure(root: PathBuf, enabled: bool, prefer_silver: bool, controls: Controls) {
    if let Some(install) = installation(&root, prefer_silver) {
        let _ = INSTALLATION.set(install);
    } else if enabled {
        tracing::warn!("DLSSNR-AMD is not installed");
    }
    edit_controls(|current| *current = controls);
    // Preserve the saved choice so it can still be switched off if setup went away.
    set_enabled(enabled);
}

pub fn configured() -> bool {
    INSTALLATION.get().is_some()
}

pub fn adjustable() -> bool {
    INSTALLATION.get().is_some_and(|install| install.adjustable)
}

pub fn selectable() -> bool {
    INSTALLATION.get().is_some_and(|install| install.selectable)
}

pub fn set_enabled(enabled: bool) {
    ENABLED.store(enabled, Ordering::Release);
}

pub fn requested() -> bool {
    ENABLED.load(Ordering::Acquire)
}

pub(super) fn enabled() -> bool {
    configured() && requested()
}

pub(super) fn takes_motion() -> bool {
    enabled() && TAKES_MOTION.load(Ordering::Acquire)
}

pub(crate) fn supports_surface(format: VkSurfaceFormatKHR, usage: VkFlags) -> bool {
    let sdr = format.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR
        && matches!(
            format.format,
            VK_FORMAT_B8G8R8A8_UNORM | VK_FORMAT_R8G8B8A8_UNORM
        );
    let transfer = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    usage & transfer == transfer && (sdr || super::hdr_surface::hdr10_format(&[format]).is_some())
}

type LockQueue = unsafe extern "C" fn(*const c_void) -> *mut c_void;
type UnlockQueue = unsafe extern "C" fn(*mut c_void);

type Create = unsafe extern "C" fn(
    VkInstance,
    VkPhysicalDevice,
    VkDevice,
    VkQueue,
    u32,
    *const c_void,
    LockQueue,
    UnlockQueue,
    *const c_char,
    u32,
    u32,
    VkFormat,
    i32,
    *mut c_char,
    usize,
) -> *mut c_void;
type LegacyRecord = unsafe extern "C" fn(
    *mut c_void,
    VkCommandBuffer,
    VkImage,
    VkFormat,
    u32,
    u32,
    bool,
    *mut c_char,
    usize,
) -> i32;
type TunedRecord = unsafe extern "C" fn(
    *mut c_void,
    VkCommandBuffer,
    VkImage,
    VkFormat,
    u32,
    u32,
    bool,
    *const Controls,
    *mut c_char,
    usize,
) -> i32;

type MotionRecord = unsafe extern "C" fn(
    *mut c_void,
    VkCommandBuffer,
    VkImage,
    VkFormat,
    u32,
    u32,
    bool,
    *const Controls,
    *const Motion,
    *mut c_char,
    usize,
) -> i32;

// Keep in sync with PengvinMotion in bridge.cpp.
#[repr(C)]
struct Motion {
    image: VkImage,
    format: VkFormat,
    width: u32,
    height: u32,
    scale: [f32; 2],
}

const _: () = assert!(std::mem::size_of::<Motion>() == 32);

enum Record {
    Legacy(LegacyRecord),
    Tuned(TunedRecord),
    Motion(MotionRecord),
}

type Destroy = unsafe extern "C" fn(*mut c_void);

struct Library(NonNull<c_void>);

impl Library {
    fn open(root: &Path) -> Result<Self, String> {
        let path = CString::new(root.join(LIBRARY).as_os_str().as_bytes())
            .map_err(|why| why.to_string())?;
        // SAFETY: the absolute path names the optional adapter built by setup.
        NonNull::new(unsafe { libc::dlopen(path.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) })
            .map(Self)
            .ok_or_else(dl_error)
    }

    fn symbol(&self, name: &CStr) -> Result<NonNull<c_void>, String> {
        // SAFETY: this library stays loaded while its functions are in use.
        NonNull::new(unsafe { libc::dlsym(self.0.as_ptr(), name.as_ptr()) }).ok_or_else(dl_error)
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        unsafe { libc::dlclose(self.0.as_ptr()) };
    }
}

fn dl_error() -> String {
    // SAFETY: dlerror returns a null pointer or a thread-local, terminated string.
    let error = unsafe { libc::dlerror() };
    if error.is_null() {
        "native adapter could not be loaded".into()
    } else {
        unsafe { CStr::from_ptr(error) }
            .to_string_lossy()
            .into_owned()
    }
}

fn message(error: &[c_char; 512]) -> String {
    // SAFETY: the buffer starts zeroed and the adapter writes with snprintf.
    unsafe { CStr::from_ptr(error.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

unsafe extern "C" fn lock_queue(queue: *const c_void) -> *mut c_void {
    // SAFETY: this points to the global Vulkan context's graphics queue.
    let queue = unsafe { &*queue.cast::<VkQueueHandle>() };
    Box::into_raw(Box::new(queue.lock())).cast()
}

unsafe extern "C" fn unlock_queue(guard: *mut c_void) {
    // SAFETY: the upstream constructor pairs these callbacks on its build thread.
    drop(unsafe { Box::from_raw(guard.cast::<MutexGuard<'_, VkQueue>>()) });
}

/// A build uses the device, never the swapchain. The presenter owns the worker
/// across resizes and joins it at shutdown after releasing the retirement guard.
#[derive(Default)]
pub(super) struct Build {
    worker: Option<JoinHandle<Result<Runtime, String>>>,
    retired: bool,
}

impl Build {
    pub(super) fn retire(&mut self) {
        self.retired = self.worker.is_some();
    }

    /// Wait for a stale build to finish across frames before starting another.
    pub(super) fn reap(&mut self) -> bool {
        if self.retired {
            if !self.worker.as_ref().unwrap().is_finished() {
                return false;
            }
            let _ = self.worker.take().unwrap().join();
            self.retired = false;
        }
        true
    }
}

impl Drop for Build {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// A network can survive swapchain replacement at the same extent and format.
pub(super) struct Session {
    extent: VkExtent2D,
    format: VkFormat,
    runtime: Option<Runtime>,
    failed: bool,
}

impl Session {
    pub(super) fn for_surface(
        ctx: &VkContext,
        format: VkSurfaceFormatKHR,
        usage: VkFlags,
        extent: VkExtent2D,
    ) -> Option<Self> {
        let supported = supports_surface(format, usage);
        if !ctx.extensions.dlssnr || !supported {
            if enabled() {
                tracing::warn!(
                    device = ctx.extensions.dlssnr,
                    surface = supported,
                    "DLSSNR-AMD needs a supported device and a readable SDR or HDR10 surface"
                );
            }
            return None;
        }
        Some(Self {
            extent,
            format: format.format,
            runtime: None,
            failed: false,
        })
    }

    pub(super) fn compatible(&self, next: &Self) -> bool {
        self.extent == next.extent && self.format == next.format
    }

    pub(super) fn ready(&mut self, build: &mut Build, ctx: &'static VkContext) -> bool {
        if self.failed {
            return false;
        }
        if self.runtime.is_some() {
            return true;
        }
        if let Some(worker) = &build.worker {
            if !worker.is_finished() {
                return false;
            }
            let worker = build.worker.take().unwrap();
            match worker
                .join()
                .unwrap_or_else(|_| Err("build thread failed".to_owned()))
            {
                Ok(runtime) => self.runtime = Some(runtime),
                Err(why) => {
                    self.failed = true;
                    tracing::warn!(%why, "DLSSNR-AMD could not initialize");
                }
            }
        } else {
            let (extent, format) = (self.extent, self.format);
            match thread::Builder::new()
                .name("dlssnr-build".into())
                .spawn(move || Runtime::new(ctx, extent, format))
            {
                Ok(worker) => build.worker = Some(worker),
                Err(why) => {
                    self.failed = true;
                    tracing::warn!(%why, "DLSSNR-AMD worker could not start");
                }
            }
        }
        self.runtime.is_some()
    }

    pub(super) fn record(
        &mut self,
        cmd: VkCommandBuffer,
        image: VkImage,
        frame: u64,
        motion: Option<&TitleMotion>,
    ) {
        if let Some(runtime) = &mut self.runtime
            && let Err(why) = runtime.record(cmd, image, frame, motion)
        {
            // Earlier submissions may still reference the runtime.
            self.failed = true;
            tracing::warn!(%why, "DLSSNR-AMD recording failed");
        }
    }

    pub(super) fn pause(&mut self) {
        if let Some(runtime) = &mut self.runtime {
            runtime.pause();
        }
    }
}

pub(super) struct Runtime {
    _library: Library,
    inner: NonNull<c_void>,
    record: Record,
    destroy: Destroy,
    format: VkFormat,
    extent: VkExtent2D,
    hdr: Option<hdr::Conversion>,
    last_frame: Option<u64>,
    last_controls: Controls,
    last_estimated: bool,
}

// SAFETY: the presenter owns the runtime and serializes all access and graphics submissions.
unsafe impl Send for Runtime {}

static FOLLOWED: Once = Once::new();
static ESTIMATED: Once = Once::new();

fn reset_history(last: Option<u64>, next: u64) -> bool {
    last.and_then(|frame| frame.checked_add(1)) != Some(next)
}

/// `motion` is whether the title started over, when its vectors are used. Estimating compares with the previous
/// picture, which the runtime keeps only while it estimates.
fn restarts(motion: Option<bool>, last_estimated: bool) -> bool {
    motion.unwrap_or(!last_estimated)
}

impl Runtime {
    fn new(ctx: &'static VkContext, extent: VkExtent2D, format: VkFormat) -> Result<Self, String> {
        let install = INSTALLATION.get().ok_or("DLSSNR-AMD is not installed")?;
        let root = &install.root;
        let library = Library::open(root)?;
        // SAFETY: the versioned exports use the signatures in bridge.cpp.
        let (create, record, destroy): (Create, Record, Destroy) = unsafe {
            (
                std::mem::transmute(library.symbol(c"pengvin_dlssnr_create_v1")?.as_ptr()),
                if let Ok(record) = library.symbol(c"pengvin_dlssnr_record_v3") {
                    Record::Motion(std::mem::transmute::<*mut c_void, MotionRecord>(
                        record.as_ptr(),
                    ))
                } else if install.adjustable {
                    Record::Tuned(std::mem::transmute::<*mut c_void, TunedRecord>(
                        library.symbol(c"pengvin_dlssnr_record_v2")?.as_ptr(),
                    ))
                } else {
                    Record::Legacy(std::mem::transmute::<*mut c_void, LegacyRecord>(
                        library.symbol(c"pengvin_dlssnr_record_v1")?.as_ptr(),
                    ))
                },
                std::mem::transmute(library.symbol(c"pengvin_dlssnr_destroy_v1")?.as_ptr()),
            )
        };
        let path = CString::new(root.as_os_str().as_bytes()).map_err(|why| why.to_string())?;
        let (format, hdr) = match format {
            VK_FORMAT_A2B10G10R10_UNORM_PACK32 | VK_FORMAT_A2R10G10B10_UNORM_PACK32 => (
                VK_FORMAT_R8G8B8A8_UNORM,
                Some(hdr::Conversion::new(ctx, extent)?),
            ),
            _ => (format, None),
        };
        let queue = ctx.graphics_queue();
        let mut error = [0; 512];
        let handle = *queue.lock();
        // SAFETY: the constructor borrows this global queue and takes its host lock for each upload submit.
        let inner = unsafe {
            create(
                ctx.instance,
                ctx.physical_device,
                ctx.device,
                handle,
                queue.family(),
                std::ptr::from_ref(queue).cast(),
                lock_queue,
                unlock_queue,
                path.as_ptr(),
                extent.width,
                extent.height,
                format,
                install.network,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        let inner = NonNull::new(inner).ok_or_else(|| message(&error))?;
        TAKES_MOTION.store(matches!(record, Record::Motion(_)), Ordering::Release);
        tracing::info!(extent = ?(extent.width, extent.height), "DLSSNR-AMD initialized");
        Ok(Self {
            _library: library,
            inner,
            record,
            destroy,
            format,
            extent,
            hdr,
            last_frame: None,
            last_controls: Controls::DEFAULT,
            last_estimated: false,
        })
    }

    pub(super) fn record(
        &mut self,
        cmd: VkCommandBuffer,
        image: VkImage,
        title_frame: u64,
        motion: Option<&TitleMotion>,
    ) -> Result<(), String> {
        let mut error = [0; 512];
        let current = controls();
        let motion = motion.filter(|_| matches!(self.record, Record::Motion(_)));
        let reset = reset_history(self.last_frame, title_frame)
            || current != self.last_controls
            || restarts(motion.map(|motion| motion.reset), self.last_estimated);
        let vectors = motion.map(|motion| Motion {
            image: motion.image.image,
            format: motion.image.format,
            width: motion.image.size[0],
            height: motion.image.size[1],
            scale: motion.scale,
        });
        let (width, height) = (self.extent.width, self.extent.height);
        let runtime = self.inner.as_ptr();
        let target = self
            .hdr
            .as_ref()
            .map_or(image, |hdr| hdr.prepare(cmd, image));
        // SAFETY: the presenter provides a recording command buffer and a compatible image.
        // The adapter only borrows this frame's snapshots for the duration of the call.
        let result = unsafe {
            match self.record {
                Record::Motion(record) => record(
                    runtime,
                    cmd,
                    target,
                    self.format,
                    width,
                    height,
                    reset,
                    &current,
                    vectors
                        .as_ref()
                        .map_or(std::ptr::null(), std::ptr::from_ref),
                    error.as_mut_ptr(),
                    error.len(),
                ),
                Record::Tuned(record) => record(
                    runtime,
                    cmd,
                    target,
                    self.format,
                    width,
                    height,
                    reset,
                    &current,
                    error.as_mut_ptr(),
                    error.len(),
                ),
                Record::Legacy(record) => record(
                    runtime,
                    cmd,
                    target,
                    self.format,
                    width,
                    height,
                    reset,
                    error.as_mut_ptr(),
                    error.len(),
                ),
            }
        };
        if let Some(hdr) = &self.hdr {
            hdr.finish(cmd, image, result > 0);
        }
        if result < 0 {
            return Err(message(&error));
        }
        if result != 0 {
            if self.last_frame.is_none() {
                tracing::info!(title_frame, "DLSSNR-AMD recorded neural rendering");
            }
            self.last_frame = Some(title_frame);
            self.last_controls = current;
            self.last_estimated = motion.is_none();
            let told = if motion.is_some() {
                &FOLLOWED
            } else {
                &ESTIMATED
            };
            told.call_once(|| {
                tracing::info!(
                    title_frame,
                    title_motion = motion.is_some(),
                    "DLSSNR-AMD motion"
                );
            });
        }
        Ok(())
    }

    pub(super) fn pause(&mut self) {
        self.last_frame = None;
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        unsafe { (self.destroy)(self.inner.as_ptr()) };
    }
}
