//! Driver 615.78.08 / SR 310.9.16: the per-feature extension queries return `FAIL_NotImplemented` (`0xbad00012`), so `RequiredExtensions` supplies them.
//! Portions adapted from `UMCEKO/vesuvite` (`upscale.rs`, rev `e898c77`, GPL-3.0-or-later), built on `gamingwithhomie/larp` (GPL-3.0-or-later); see `THIRD-PARTY.md`.

#![warn(dead_code)]

use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::marker::PhantomData;
use std::path::Path;
use std::ptr::{null, null_mut};
use std::sync::OnceLock;

use pengvin_probe::{Mutex, MutexGuard};

use super::ffi::{
    PFN_vkGetDeviceProcAddr, PFN_vkGetInstanceProcAddr, VK_DRIVER_ID_MESA_NVK,
    VK_DRIVER_ID_NVIDIA_PROPRIETARY, VkBuffer, VkCommandBuffer, VkDevice, VkExtensionProperties,
    VkFormat, VkImage, VkImageSubresourceRange, VkImageView, VkInstance, VkPhysicalDevice,
    load_device_fn,
};

#[cfg(test)]
const NGX_SUCCESS: u32 = 1;
const NGX_FAIL_BASE: u32 = 0xBAD0_0000;
#[cfg(test)]
const NGX_FAIL_INVALID_PARAMETER: u32 = NGX_FAIL_BASE | 5;

// Itanium C++ ABI vtable slot indices for `NVSDK_NGX_Parameter` (no virtual destructor).
const SLOT_SET_F32: usize = 1;
const SLOT_SET_U32: usize = 3;
const SLOT_SET_I32: usize = 4;
const SLOT_SET_PTR: usize = 7;
const SLOT_GET_U64: usize = 8;
const SLOT_GET_U32: usize = 11;
const SLOT_GET_I32: usize = 12;
const SLOT_GET_PTR: usize = 15;

#[inline]
fn ngx_succeeded(result: u32) -> bool {
    result & 0xFFF0_0000 != NGX_FAIL_BASE
}

type FnNgxLogCallback = unsafe extern "C" fn(*const c_char, u32, i32);

#[repr(C)]
#[derive(Clone, Copy)]
struct NgxPathListInfo {
    path: *const *const u32,
    length: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NgxLoggingInfo {
    logging_callback: Option<FnNgxLogCallback>,
    minimum_logging_level: u32,
    disable_other_logging_sinks: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NgxFeatureCommonInfo {
    path_list_info: NgxPathListInfo,
    internal_data: *mut c_void,
    logging_info: NgxLoggingInfo,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NgxProjectIdDescription {
    project_id: *const c_char,
    engine_type: i32,
    engine_version: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
union NgxApplicationIdUnion {
    project_desc: NgxProjectIdDescription,
    application_id: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NgxApplicationIdentifier {
    identifier_type: i32,
    v: NgxApplicationIdUnion,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NgxFeatureDiscoveryInfo {
    sdk_version: u32,
    feature_id: i32,
    identifier: NgxApplicationIdentifier,
    application_data_path: *const u32,
    feature_info: *const NgxFeatureCommonInfo,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NgxFeatureRequirement {
    feature_supported: u32,
    min_hw_architecture: u32,
    min_os_version: [c_char; 255],
}

impl Default for NgxFeatureRequirement {
    fn default() -> Self {
        Self {
            feature_supported: 0,
            min_hw_architecture: 0,
            min_os_version: [0; 255],
        }
    }
}

#[repr(C)]
pub(super) struct NgxParams {
    vtable: *const usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NgxImageViewInfoVk {
    pub image_view: VkImageView,
    pub image: VkImage,
    pub subresource_range: VkImageSubresourceRange,
    pub format: VkFormat,
    pub width: u32,
    pub height: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NgxBufferInfoVk {
    buffer: VkBuffer,
    size_in_bytes: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union NgxResourceVkUnion {
    image_view_info: NgxImageViewInfoVk,
    buffer_info: NgxBufferInfoVk,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NgxResourceVk {
    resource: NgxResourceVkUnion,
    res_type: u32,
    read_write: bool,
}

pub(super) struct ParamMap<'a> {
    params: *mut NgxParams,
    _owner: PhantomData<&'a NgxParams>,
}

impl<'a> ParamMap<'a> {
    /// # Safety
    /// `params` must point to a valid, non-null `NVSDK_NGX_Parameter` object alive for `'a`
    /// whose vtable follows the Itanium C++ ABI declaration order of `nvsdk_ngx_params.h`.
    pub(super) unsafe fn from_raw(params: *mut NgxParams) -> Self {
        debug_assert!(!params.is_null());
        Self {
            params,
            _owner: PhantomData,
        }
    }

    #[inline]
    fn slot(&self, index: usize) -> usize {
        unsafe { (*self.params).vtable.add(index).read() }
    }

    pub(super) fn set_f32(&self, name: &CStr, value: f32) {
        let f: unsafe extern "C" fn(*mut NgxParams, *const c_char, f32) =
            unsafe { std::mem::transmute(self.slot(SLOT_SET_F32)) };
        unsafe { f(self.params, name.as_ptr(), value) };
    }

    pub(super) fn set_u32(&self, name: &CStr, value: u32) {
        let f: unsafe extern "C" fn(*mut NgxParams, *const c_char, u32) =
            unsafe { std::mem::transmute(self.slot(SLOT_SET_U32)) };
        unsafe { f(self.params, name.as_ptr(), value) };
    }

    pub(super) fn set_i32(&self, name: &CStr, value: i32) {
        let f: unsafe extern "C" fn(*mut NgxParams, *const c_char, i32) =
            unsafe { std::mem::transmute(self.slot(SLOT_SET_I32)) };
        unsafe { f(self.params, name.as_ptr(), value) };
    }

    /// # Safety
    /// If NGX dereferences `value` for the given key (for example a pointer to `NgxResourceVk`),
    /// `value` must remain valid and properly aligned until NGX finishes reading it.
    pub(super) unsafe fn set_ptr(&self, name: &CStr, value: *const c_void) {
        let f: unsafe extern "C" fn(*mut NgxParams, *const c_char, *const c_void) =
            unsafe { std::mem::transmute(self.slot(SLOT_SET_PTR)) };
        unsafe { f(self.params, name.as_ptr(), value) };
    }

    unsafe fn set_hit_distance(&self, hit: Option<&NgxResourceVk>) {
        // The parameter map survives menu toggles. Clear the previous frame's pointer when reflections are off.
        let ptr = hit.map_or(null(), |image| std::ptr::from_ref(image).cast());
        unsafe { self.set_ptr(c"DLSSD.SpecularHitDistance", ptr) };
    }

    /// # Safety
    /// The named capability must be an NGX callback taking this parameter map and returning an NGX result.
    unsafe fn call(&self, name: &CStr) -> Option<()> {
        let ptr = self.get_ptr(name).filter(|ptr| !ptr.is_null())?;
        let callback: unsafe extern "C" fn(*mut NgxParams) -> u32 =
            unsafe { std::mem::transmute(ptr) };
        ngx_succeeded(unsafe { callback(self.params) }).then_some(())
    }

    fn get_u64(&self, name: &CStr) -> Option<u64> {
        let mut out = 0u64;
        let f: unsafe extern "C" fn(*const NgxParams, *const c_char, *mut u64) -> u32 =
            unsafe { std::mem::transmute(self.slot(SLOT_GET_U64)) };
        let res = unsafe { f(self.params, name.as_ptr(), &mut out) };
        ngx_succeeded(res).then_some(out)
    }

    pub(super) fn get_u32(&self, name: &CStr) -> Option<u32> {
        let mut out = 0u32;
        let f: unsafe extern "C" fn(*const NgxParams, *const c_char, *mut u32) -> u32 =
            unsafe { std::mem::transmute(self.slot(SLOT_GET_U32)) };
        let res = unsafe { f(self.params, name.as_ptr(), &mut out) };
        ngx_succeeded(res).then_some(out)
    }

    pub(super) fn get_i32(&self, name: &CStr) -> Option<i32> {
        let mut out = 0i32;
        let f: unsafe extern "C" fn(*const NgxParams, *const c_char, *mut i32) -> u32 =
            unsafe { std::mem::transmute(self.slot(SLOT_GET_I32)) };
        let res = unsafe { f(self.params, name.as_ptr(), &mut out) };
        ngx_succeeded(res).then_some(out)
    }

    pub(super) fn get_ptr(&self, name: &CStr) -> Option<*mut c_void> {
        let mut out: *mut c_void = std::ptr::null_mut();
        let f: unsafe extern "C" fn(*const NgxParams, *const c_char, *mut *mut c_void) -> u32 =
            unsafe { std::mem::transmute(self.slot(SLOT_GET_PTR)) };
        let res = unsafe { f(self.params, name.as_ptr(), &mut out) };
        ngx_succeeded(res).then_some(out)
    }
}

const API_VERSION: u32 = 0x15;
const SUPER_SAMPLING: i32 = 1;
const RAY_RECONSTRUCTION: i32 = 13;
const NOT_IMPLEMENTED: u32 = NGX_FAIL_BASE | 18;
const PROJECT: NgxProjectIdDescription = NgxProjectIdDescription {
    project_id: c"861fba18-e931-4a37-a881-8aa9d324adf3".as_ptr(),
    engine_type: 0,
    engine_version: c"1.0".as_ptr(),
};

type Extensions = *mut *mut VkExtensionProperties;
type Names = *mut *const *const c_char;
type GetParams = unsafe extern "C" fn(*mut *mut NgxParams) -> u32;
type Handle = *mut c_void;

struct Api {
    instance: unsafe extern "C" fn(*const NgxFeatureDiscoveryInfo, *mut u32, Extensions) -> u32,
    device: unsafe extern "C" fn(
        VkInstance,
        VkPhysicalDevice,
        *const NgxFeatureDiscoveryInfo,
        *mut u32,
        Extensions,
    ) -> u32,
    required: unsafe extern "C" fn(*mut u32, Names, *mut u32, Names) -> u32,
    requirements: unsafe extern "C" fn(
        VkInstance,
        VkPhysicalDevice,
        *const NgxFeatureDiscoveryInfo,
        *mut NgxFeatureRequirement,
    ) -> u32,
    // The Linux driver export takes the version before the common info, unlike Init_with_ProjectID in the SDK.
    init: unsafe extern "C" fn(
        *const c_char,
        i32,
        *const c_char,
        *const u32,
        VkInstance,
        VkPhysicalDevice,
        VkDevice,
        PFN_vkGetInstanceProcAddr,
        PFN_vkGetDeviceProcAddr,
        u32,
        *const NgxFeatureCommonInfo,
    ) -> u32,
    capabilities: GetParams,
    allocate: GetParams,
    destroy: unsafe extern "C" fn(*mut NgxParams) -> u32,
    create:
        unsafe extern "C" fn(VkDevice, VkCommandBuffer, i32, *mut NgxParams, *mut Handle) -> u32,
    evaluate: unsafe extern "C" fn(VkCommandBuffer, Handle, *mut NgxParams, *const c_void) -> u32,
    release: unsafe extern "C" fn(Handle) -> u32,
    // The raw Linux export writes the remaining reference count through its second argument.
    shutdown: unsafe extern "C" fn(VkDevice, *mut u32) -> i32,
}

fn api() -> Result<&'static Api, &'static String> {
    static API: OnceLock<Result<Api, String>> = OnceLock::new();
    API.get_or_init(Api::load).as_ref()
}

pub fn core_available() -> bool {
    api().is_ok()
}

impl Api {
    fn load() -> Result<Self, String> {
        use super::dlssg::{open, symbol};
        let lib = open(Path::new("libnvidia-ngx.so.1"))?;
        // SAFETY: Linux NGX core exports, with the C signatures above. The loader keeps lib open.
        unsafe {
            Ok(Self {
                instance: symbol(
                    lib,
                    c"NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements",
                )?,
                device: symbol(
                    lib,
                    c"NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements",
                )?,
                required: symbol(lib, c"NVSDK_NGX_VULKAN_RequiredExtensions")?,
                requirements: symbol(lib, c"NVSDK_NGX_VULKAN_GetFeatureRequirements")?,
                init: symbol(lib, c"NVSDK_NGX_VULKAN_Init_ProjectID_Ext")?,
                capabilities: symbol(lib, c"NVSDK_NGX_VULKAN_GetCapabilityParameters")?,
                allocate: symbol(lib, c"NVSDK_NGX_VULKAN_AllocateParameters")?,
                destroy: symbol(lib, c"NVSDK_NGX_VULKAN_DestroyParameters")?,
                create: symbol(lib, c"NVSDK_NGX_VULKAN_CreateFeature1")?,
                evaluate: symbol(lib, c"NVSDK_NGX_VULKAN_EvaluateFeature")?,
                release: symbol(lib, c"NVSDK_NGX_VULKAN_ReleaseFeature")?,
                shutdown: symbol(lib, c"NVSDK_NGX_VULKAN_Shutdown1")?,
            })
        }
    }
}

// NGX is not thread-safe. A completed command list can release a feature on another thread.
fn lock() -> MutexGuard<'static, ()> {
    static NGX: Mutex<()> = Mutex::new(());
    NGX.lock().unwrap_or_else(|e| e.into_inner())
}

fn check(call: &str, result: u32) -> Result<(), String> {
    if ngx_succeeded(result) {
        Ok(())
    } else {
        Err(format!("NGX {call} failed ({result:#x})"))
    }
}

fn optional<T>(result: Result<T, String>) -> Option<T> {
    result
        .inspect_err(|why| tracing::warn!(%why, "Native DLSS unavailable"))
        .ok()
}

fn extension_names(
    result: u32,
    legacy: impl FnOnce() -> Result<Vec<CString>, String>,
    feature: impl FnOnce() -> Vec<CString>,
) -> Result<Vec<CString>, String> {
    if result == NOT_IMPLEMENTED {
        return legacy();
    }
    check("extension requirements", result)?;
    Ok(feature())
}

/// `nvmlDeviceArchitecture_t` of the chip NVK names in the device's name, "NVIDIA GeForce RTX 4070 (NVK AD103)".
fn architecture(device_name: &str) -> Option<u32> {
    let (_, chip) = device_name.rsplit_once("NVK ")?;
    [("TU", 6), ("GA", 7), ("AD", 8), ("GB", 10)]
        .into_iter()
        .find_map(|(family, number)| chip.starts_with(family).then_some(number))
}

/// Why NVK cannot run the DLSS kernels, from its `vkGetNvkCudaVersionPENGVIN`.
///
/// Without the function NVK drops some of the kernels and runs others on unset constants.
fn missing_from_nvk(cuda_version: Option<u32>) -> Option<&'static str> {
    match cuda_version {
        None => Some("Native DLSS needs a newer NVK. Run pengvin setup mesa"),
        Some(0) => Some("NVK can't run native DLSS on this card yet"),
        Some(_) => None,
    }
}

/// The `pengvin-nvml` crate's library, which tells NGX about the card on NVK.
struct Nvml {
    set_uuid: unsafe extern "C" fn(*const u8),
    set_architecture: extern "C" fn(u32),
}

impl Nvml {
    /// NGX's `dlopen("libnvidia-ml.so.1")` finds this library by its soname, if it is loaded first.
    fn load(folder: &Path) -> Result<Self, String> {
        use super::dlssg::{NVML, open, symbol};
        let lib = open(&folder.join(NVML))?;
        // SAFETY: the crate's exports, with the C signatures above. The loader keeps lib open.
        unsafe {
            Ok(Self {
                set_uuid: symbol(lib, c"pengvin_nvml_stub_set_uuid")?,
                set_architecture: symbol(lib, c"pengvin_nvml_stub_set_architecture")?,
            })
        }
    }

    fn describe(&self, device_name: &str, uuid: &[u8; 16]) -> Result<(), String> {
        let architecture = architecture(device_name)
            .ok_or_else(|| format!("{device_name} has no DLSS kernels"))?;
        (self.set_architecture)(architecture);
        // SAFETY: 16 bytes.
        unsafe { (self.set_uuid)(uuid.as_ptr()) };
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct Libraries {
    pub folder: std::path::PathBuf,
    pub reconstruction: bool,
    /// For NVK: `folder` also holds the NVML stand-in.
    pub nvml: bool,
}

pub(super) struct Discovery {
    reconstruction: bool,
    nvml: Option<Nvml>,
    api: &'static Api,
    folder: Vec<u32>,
    data: Vec<u32>,
    names: Vec<CString>,
}

fn wide(path: &Path) -> Result<Vec<u32>, String> {
    let path = path.to_str().ok_or("non-UTF-8 NGX path")?;
    Ok(path.chars().map(u32::from).chain([0]).collect())
}

impl Discovery {
    pub(super) fn instance(
        available: &HashMap<String, u32>,
        enabled: &mut Vec<*const c_char>,
    ) -> Option<Self> {
        let settings = crate::settings::settings();
        let libraries = settings.ngx.as_ref()?;
        let data = settings.cache.join("ngx");
        optional((|| {
            let nvml = libraries.nvml.then(|| Nvml::load(&libraries.folder)).transpose()?;
            let api = api().map_err(Clone::clone)?;
            std::fs::create_dir_all(&data).map_err(|why| format!("{}: {why}", data.display()))?;
            let mut sr = Self {
                api,
                folder: wide(&libraries.folder)?,
                reconstruction: libraries.reconstruction,
                nvml,
                data: wide(&data)?,
                names: Vec::new(),
            };
            sr.extensions(None, available, enabled)?;
            enabled.extend(sr.names.iter().map(|name| name.as_ptr()));
            Ok(sr)
        })())
    }

    /// The `VkDriverId` the libraries were prepared for.
    pub(super) fn driver_id(&self) -> u32 {
        if self.nvml.is_some() {
            VK_DRIVER_ID_MESA_NVK
        } else {
            VK_DRIVER_ID_NVIDIA_PROPRIETARY
        }
    }

    pub(super) fn device(
        mut self,
        instance: VkInstance,
        physical: VkPhysicalDevice,
        (device_name, uuid): (&str, &[u8; 16]),
        available: &HashMap<String, u32>,
        enabled: &[*const c_char],
    ) -> Option<Self> {
        if let Some(nvml) = &self.nvml {
            optional(nvml.describe(device_name, uuid))?;
        }
        optional(self.extensions(Some((instance, physical)), available, enabled))?;
        Some(self)
    }

    pub(super) fn names(&self) -> Vec<&CStr> {
        self.names.iter().map(|name| name.as_c_str()).collect()
    }

    fn with_info<T>(&self, feature_id: i32, run: impl FnOnce(&NgxFeatureDiscoveryInfo) -> T) -> T {
        let path = self.folder.as_ptr();
        let common = NgxFeatureCommonInfo {
            path_list_info: NgxPathListInfo {
                path: &path,
                length: 1,
            },
            internal_data: null_mut(),
            logging_info: NgxLoggingInfo {
                logging_callback: None,
                minimum_logging_level: 0,
                disable_other_logging_sinks: false,
            },
        };
        run(&NgxFeatureDiscoveryInfo {
            sdk_version: API_VERSION,
            feature_id,
            identifier: NgxApplicationIdentifier {
                identifier_type: 1,
                v: NgxApplicationIdUnion {
                    project_desc: PROJECT,
                },
            },
            application_data_path: self.data.as_ptr(),
            feature_info: &common,
        })
    }

    fn extensions(
        &mut self,
        device: Option<(VkInstance, VkPhysicalDevice)>,
        available: &HashMap<String, u32>,
        enabled: &[*const c_char],
    ) -> Result<(), String> {
        self.names = self.feature_extensions(SUPER_SAMPLING, device, available, enabled)?;
        if self.reconstruction {
            match self.feature_extensions(RAY_RECONSTRUCTION, device, available, enabled) {
                Ok(extra) => {
                    for name in extra {
                        if !self.names.contains(&name) {
                            self.names.push(name);
                        }
                    }
                }
                Err(why) => {
                    tracing::warn!(%why, "NGX Ray Reconstruction unavailable");
                    self.reconstruction = false;
                }
            }
        }
        Ok(())
    }

    fn feature_extensions(
        &self,
        feature_id: i32,
        device: Option<(VkInstance, VkPhysicalDevice)>,
        available: &HashMap<String, u32>,
        enabled: &[*const c_char],
    ) -> Result<Vec<CString>, String> {
        let _lock = lock();
        let mut count = 0;
        let mut props = null_mut();
        let result = self.with_info(feature_id, |info| unsafe {
            if let Some((instance, physical)) = device {
                let mut req = NgxFeatureRequirement::default();
                let status = (self.api.requirements)(instance, physical, info, &mut req);
                // CheckNotPresent and NotImplemented still permit a capability query after initialization.
                const DRIVER_ADAPTER_OR_OS_UNSUPPORTED: u32 = 2 | 4 | 8;
                if ngx_succeeded(status)
                    && req.feature_supported & DRIVER_ADAPTER_OR_OS_UNSUPPORTED != 0
                {
                    return Err(format!("NGX unsupported: {:#x}", req.feature_supported));
                }
                Ok((self.api.device)(
                    instance, physical, info, &mut count, &mut props,
                ))
            } else {
                Ok((self.api.instance)(info, &mut count, &mut props))
            }
        })?;
        // Both queries return driver-owned arrays. Copy before the next NGX call.
        let mut names = extension_names(
            result,
            || {
                let (mut ni, mut nd) = (0, 0);
                let (mut inst, mut dev) = (null(), null());
                check("RequiredExtensions", unsafe {
                    (self.api.required)(&mut ni, &mut inst, &mut nd, &mut dev)
                })?;
                let (n, names) = if device.is_some() {
                    (nd, dev)
                } else {
                    (ni, inst)
                };
                Ok((0..n as usize)
                    .map(|i| unsafe { CStr::from_ptr(*names.add(i)).to_owned() })
                    .collect())
            },
            || {
                (0..count as usize)
                    .map(|i| unsafe {
                        let property = &*props.add(i);
                        CStr::from_ptr(property.extensionName.as_ptr()).to_owned()
                    })
                    .collect()
            },
        )?;
        // Vulkan 1.2 bufferDeviceAddress is mandatory here and excludes the older EXT extension.
        names.retain(|name| name.as_c_str() != c"VK_EXT_buffer_device_address");
        for name in &names {
            if !available.contains_key(name.to_str().unwrap_or_default()) {
                return Err(format!("missing NGX extension {name:?}"));
            }
        }
        // The base extensions are static Vulkan names.
        names.retain(|name| {
            !enabled
                .iter()
                .any(|&p| unsafe { CStr::from_ptr(p) } == name.as_c_str())
        });
        Ok(names)
    }

    pub(super) fn init(
        self,
        instance: VkInstance,
        physical: VkPhysicalDevice,
        device: VkDevice,
        gipa: PFN_vkGetInstanceProcAddr,
        gdpa: PFN_vkGetDeviceProcAddr,
    ) -> Option<Device> {
        let api = self.api;
        type Version = unsafe extern "system" fn(VkDevice) -> u32;
        if self.nvml.is_some() {
            let version = unsafe { load_device_fn::<Version>(gdpa, device, c"vkGetNvkCudaVersionPENGVIN") }
                .map(|version| unsafe { version(device) });
            if let Some(missing) = missing_from_nvk(version) {
                tracing::warn!("{missing}");
                return None;
            }
        }
        let result = self.with_info(SUPER_SAMPLING, |info| unsafe {
            let _lock = lock();
            (api.init)(
                PROJECT.project_id,
                PROJECT.engine_type,
                PROJECT.engine_version,
                info.application_data_path,
                instance,
                physical,
                device,
                gipa,
                gdpa,
                API_VERSION,
                info.feature_info,
            )
        });
        optional(check("Init_ProjectID_Ext", result))?;
        let mut sr = Device {
            api,
            device,
            reconstruction: false,
        };
        let caps = optional(sr.parameters(api.capabilities))?;
        let _lock = lock();
        let p = caps.map();
        if p.get_i32(c"SuperSampling.Available") != Some(1) {
            tracing::warn!("NGX does not offer DLSS Super Resolution");
            return None;
        }
        sr.reconstruction = self.reconstruction
            && p.get_i32(c"SuperSamplingDenoising.Available") == Some(1);
        tracing::info!(
            reconstruction = sr.reconstruction,
            "NGX: native DLSS Super Resolution available"
        );
        Some(sr)
    }
}

pub struct Device {
    pub reconstruction: bool,
    api: &'static Api,
    device: VkDevice,
}

impl Drop for Device {
    fn drop(&mut self) {
        let _lock = lock();
        let mut remaining = 0;
        unsafe { (self.api.shutdown)(self.device, &mut remaining) };
    }
}

struct Parameters {
    api: &'static Api,
    raw: *mut NgxParams,
}

impl Parameters {
    fn map(&self) -> ParamMap<'_> {
        unsafe { ParamMap::from_raw(self.raw) }
    }
}

impl Drop for Parameters {
    fn drop(&mut self) {
        let _lock = lock();
        unsafe { (self.api.destroy)(self.raw) };
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Quality {
    Performance = 0,
    Balanced = 1,
    Quality = 2,
    UltraPerformance = 3,
    UltraQuality = 4,
    Dlaa = 5,
}

impl Quality {
    fn key(self, reconstruction: bool) -> &'static CStr {
        if reconstruction {
            return match self {
                Self::Performance => c"RayReconstruction.Hint.Render.Preset.Performance",
                Self::Balanced => c"RayReconstruction.Hint.Render.Preset.Balanced",
                Self::Quality => c"RayReconstruction.Hint.Render.Preset.Quality",
                Self::UltraPerformance => c"RayReconstruction.Hint.Render.Preset.UltraPerformance",
                Self::UltraQuality => c"RayReconstruction.Hint.Render.Preset.UltraQuality",
                Self::Dlaa => c"RayReconstruction.Hint.Render.Preset.DLAA",
            };
        }
        match self {
            Self::Performance => c"DLSS.Hint.Render.Preset.Performance",
            Self::Balanced => c"DLSS.Hint.Render.Preset.Balanced",
            Self::Quality => c"DLSS.Hint.Render.Preset.Quality",
            Self::UltraPerformance => c"DLSS.Hint.Render.Preset.UltraPerformance",
            Self::UltraQuality => c"DLSS.Hint.Render.Preset.UltraQuality",
            Self::Dlaa => c"DLSS.Hint.Render.Preset.DLAA",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Create {
    pub reconstruction: bool,
    pub render: [u32; 2],
    pub output: [u32; 2],
    pub flags: i32,
    pub quality: Quality,
    pub hint: u32,
}

impl Create {
    fn configure(self, p: &ParamMap<'_>) -> i32 {
        p.set_u32(c"CreationNodeMask", 1);
        p.set_u32(c"VisibilityNodeMask", 1);
        p.set_u32(c"Width", self.render[0]);
        p.set_u32(c"Height", self.render[1]);
        p.set_u32(c"OutWidth", self.output[0]);
        p.set_u32(c"OutHeight", self.output[1]);
        p.set_i32(c"PerfQualityValue", self.quality as i32);
        p.set_i32(c"DLSS.Feature.Create.Flags", self.flags);
        p.set_u32(self.quality.key(self.reconstruction), self.hint);
        if self.reconstruction {
            p.set_i32(c"DLSS.Denoise.Mode", 1);
            p.set_u32(c"DLSS.Roughness.Mode", 1); // packed in normals.w
            p.set_u32(c"DLSS.Use.HW.Depth", 1);
            RAY_RECONSTRUCTION
        } else {
            p.set_i32(c"DLSS.Enable.Output.Subrects", 1);
            SUPER_SAMPLING
        }
    }
}

pub struct Feature {
    device: &'static Device,
    handle: Handle,
    params: Parameters,
}

// The NGX lock serializes evaluation and release. A recording retains the feature until GPU completion.
unsafe impl Send for Feature {}
unsafe impl Sync for Feature {}

impl Drop for Feature {
    fn drop(&mut self) {
        let _lock = lock();
        unsafe { (self.device.api.release)(self.handle) };
    }
}

impl Device {
    fn parameters(&self, get: GetParams) -> Result<Parameters, String> {
        let _lock = lock();
        let mut raw = null_mut();
        check("get parameters", unsafe { get(&mut raw) })?;
        Ok(Parameters { api: self.api, raw })
    }

    pub fn allocated_bytes(&self, reconstruction: bool) -> Option<u64> {
        let caps = self.parameters(self.api.capabilities).ok()?;
        let _lock = lock();
        let p = caps.map();
        let name = if reconstruction { c"DLSSDGetStatsCallback" } else { c"DLSSGetStatsCallback" };
        // SAFETY: NGX_DLSS_GET_STATS uses the capability map's stats callback.
        unsafe { p.call(name)? };
        p.get_u64(c"SizeInBytes")
    }

    pub fn render_range(&self, desc: Create) -> Option<[[u32; 2]; 2]> {
        let caps = self.parameters(self.api.capabilities).ok()?;
        let _lock = lock();
        let p = caps.map();
        let name = if desc.reconstruction {
            c"DLSSDOptimalSettingsCallback"
        } else {
            c"DLSSOptimalSettingsCallback"
        };
        p.set_u32(c"Width", desc.output[0]);
        p.set_u32(c"Height", desc.output[1]);
        p.set_i32(c"PerfQualityValue", desc.quality as i32);
        p.set_i32(c"RTXValue", 0);
        // SAFETY: NGX_DLSS_GET_OPTIMAL_SETTINGS uses the capability map's optimal settings callback.
        unsafe { p.call(name)? };
        Some([
            [
                p.get_u32(c"DLSS.Get.Dynamic.Min.Render.Width")?,
                p.get_u32(c"DLSS.Get.Dynamic.Min.Render.Height")?,
            ],
            [
                p.get_u32(c"DLSS.Get.Dynamic.Max.Render.Width")?,
                p.get_u32(c"DLSS.Get.Dynamic.Max.Render.Height")?,
            ],
        ])
    }

    /// # Safety
    /// The command buffer is recording on this device. Retain the feature until its commands finish.
    pub unsafe fn create(
        &'static self,
        cmd: VkCommandBuffer,
        desc: Create,
    ) -> Result<Feature, String> {
        let params = self.parameters(self.api.allocate)?;
        let _lock = lock();
        let feature_id = desc.configure(&params.map());
        let mut handle = null_mut();
        check("CreateFeature1", unsafe {
            (self.api.create)(self.device, super::tape::driver(cmd), feature_id, params.raw, &mut handle)
        })?;
        Ok(Feature {
            device: self,
            handle,
            params,
        })
    }
}

pub struct Reconstruction {
    pub materials: [NgxImageViewInfoVk; 3],
    pub hit_distance: Option<NgxImageViewInfoVk>,
    pub guide_bytes: u64,
    pub view: [[f32; 4]; 4],
    pub projection: [[f32; 4]; 4],
}

impl From<&super::image::RenderImage> for NgxImageViewInfoVk {
    fn from(image: &super::image::RenderImage) -> Self {
        Self {
            image_view: image.view,
            image: image.image,
            subresource_range: image.range(),
            format: image.format,
            width: image.size[0],
            height: image.size[1],
        }
    }
}

pub struct Evaluate<'a> {
    pub reconstruction: Option<&'a Reconstruction>,
    pub images: [NgxImageViewInfoVk; 4],
    pub jitter: [f32; 2],
    pub motion_scale: [f32; 2],
    pub render: [u32; 2],
    pub reset: bool,
    pub pre_exposure: f32,
    pub frame_ms: f32,
}

impl Feature {
    /// # Safety
    /// The command buffer and views belong to this device and all resources,
    /// including the feature, must outlive the recorded GPU work.
    pub unsafe fn evaluate(&self, cmd: VkCommandBuffer, frame: Evaluate<'_>) -> Result<(), String> {
        let _lock = lock();
        let p = self.params.map();
        let resource = |image_view_info| NgxResourceVk {
            resource: NgxResourceVkUnion { image_view_info },
            res_type: 0,
            read_write: false,
        };
        let mut resources = frame.images.map(resource);
        resources[3].read_write = true;
        for (name, resource) in [c"Color", c"Depth", c"MotionVectors", c"Output"]
            .into_iter()
            .zip(&resources)
        {
            unsafe { p.set_ptr(name, std::ptr::from_ref(resource).cast()) };
        }
        let guides;
        let hit;
        if let Some(rr) = frame.reconstruction {
            guides = rr.materials.map(resource);
            hit = rr.hit_distance.map(resource);
            for (name, image) in [
                c"GBuffer.Normals",
                c"DLSS.Input.DiffuseAlbedo",
                c"DLSS.Input.SpecularAlbedo",
            ]
            .into_iter()
            .zip(&guides)
            {
                unsafe { p.set_ptr(name, std::ptr::from_ref(image).cast()) };
            }
            unsafe {
                p.set_hit_distance(hit.as_ref());
                p.set_ptr(c"WorldToViewMatrix", rr.view.as_ptr().cast());
                p.set_ptr(c"ViewToClipMatrix", rr.projection.as_ptr().cast());
            }
        }
        p.set_f32(c"Jitter.Offset.X", frame.jitter[0]);
        p.set_f32(c"Jitter.Offset.Y", frame.jitter[1]);
        p.set_i32(c"Reset", frame.reset.into());
        let scale = frame.motion_scale.map(|v| if v == 0.0 { 1.0 } else { v });
        p.set_f32(c"MV.Scale.X", scale[0]);
        p.set_f32(c"MV.Scale.Y", scale[1]);
        p.set_f32(c"FrameTimeDeltaInMsec", frame.frame_ms);
        p.set_f32(
            c"DLSS.Pre.Exposure",
            if frame.pre_exposure > 0.0 {
                frame.pre_exposure
            } else {
                1.0
            },
        );
        p.set_f32(c"DLSS.Exposure.Scale", 1.0);
        p.set_u32(c"DLSS.Render.Subrect.Dimensions.Width", frame.render[0]);
        p.set_u32(c"DLSS.Render.Subrect.Dimensions.Height", frame.render[1]);
        check("EvaluateFeature", unsafe {
            (self.device.api.evaluate)(super::tape::driver(cmd), self.handle, self.params.raw, null())
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::mem::{align_of, offset_of, size_of};

    use super::*;

    #[test]
    fn struct_layouts_match_ngx_v310_headers_lp64() {
        assert_eq!(size_of::<NgxPathListInfo>(), 16);
        assert_eq!(align_of::<NgxPathListInfo>(), 8);
        assert_eq!(offset_of!(NgxPathListInfo, path), 0);
        assert_eq!(offset_of!(NgxPathListInfo, length), 8);

        assert_eq!(size_of::<NgxLoggingInfo>(), 16);
        assert_eq!(align_of::<NgxLoggingInfo>(), 8);
        assert_eq!(offset_of!(NgxLoggingInfo, logging_callback), 0);
        assert_eq!(offset_of!(NgxLoggingInfo, minimum_logging_level), 8);
        assert_eq!(offset_of!(NgxLoggingInfo, disable_other_logging_sinks), 12);

        assert_eq!(size_of::<NgxFeatureCommonInfo>(), 40);
        assert_eq!(align_of::<NgxFeatureCommonInfo>(), 8);
        assert_eq!(offset_of!(NgxFeatureCommonInfo, path_list_info), 0);
        assert_eq!(offset_of!(NgxFeatureCommonInfo, internal_data), 16);
        assert_eq!(offset_of!(NgxFeatureCommonInfo, logging_info), 24);

        assert_eq!(size_of::<NgxProjectIdDescription>(), 24);
        assert_eq!(align_of::<NgxProjectIdDescription>(), 8);
        assert_eq!(offset_of!(NgxProjectIdDescription, project_id), 0);
        assert_eq!(offset_of!(NgxProjectIdDescription, engine_type), 8);
        assert_eq!(offset_of!(NgxProjectIdDescription, engine_version), 16);

        assert_eq!(size_of::<NgxApplicationIdentifier>(), 32);
        assert_eq!(align_of::<NgxApplicationIdentifier>(), 8);
        assert_eq!(offset_of!(NgxApplicationIdentifier, identifier_type), 0);
        assert_eq!(offset_of!(NgxApplicationIdentifier, v), 8);

        assert_eq!(size_of::<NgxFeatureDiscoveryInfo>(), 56);
        assert_eq!(align_of::<NgxFeatureDiscoveryInfo>(), 8);
        assert_eq!(offset_of!(NgxFeatureDiscoveryInfo, sdk_version), 0);
        assert_eq!(offset_of!(NgxFeatureDiscoveryInfo, feature_id), 4);
        assert_eq!(offset_of!(NgxFeatureDiscoveryInfo, identifier), 8);
        assert_eq!(
            offset_of!(NgxFeatureDiscoveryInfo, application_data_path),
            40
        );
        assert_eq!(offset_of!(NgxFeatureDiscoveryInfo, feature_info), 48);

        assert_eq!(size_of::<NgxFeatureRequirement>(), 264);
        assert_eq!(align_of::<NgxFeatureRequirement>(), 4);
        assert_eq!(offset_of!(NgxFeatureRequirement, feature_supported), 0);
        assert_eq!(offset_of!(NgxFeatureRequirement, min_hw_architecture), 4);
        assert_eq!(offset_of!(NgxFeatureRequirement, min_os_version), 8);

        assert_eq!(size_of::<NgxImageViewInfoVk>(), 48);
        assert_eq!(align_of::<NgxImageViewInfoVk>(), 8);
        assert_eq!(offset_of!(NgxImageViewInfoVk, image_view), 0);
        assert_eq!(offset_of!(NgxImageViewInfoVk, image), 8);
        assert_eq!(offset_of!(NgxImageViewInfoVk, subresource_range), 16);
        assert_eq!(offset_of!(NgxImageViewInfoVk, format), 36);
        assert_eq!(offset_of!(NgxImageViewInfoVk, width), 40);
        assert_eq!(offset_of!(NgxImageViewInfoVk, height), 44);

        assert_eq!(size_of::<NgxBufferInfoVk>(), 16);
        assert_eq!(align_of::<NgxBufferInfoVk>(), 8);
        assert_eq!(offset_of!(NgxBufferInfoVk, buffer), 0);
        assert_eq!(offset_of!(NgxBufferInfoVk, size_in_bytes), 8);

        assert_eq!(size_of::<NgxResourceVk>(), 56);
        assert_eq!(align_of::<NgxResourceVk>(), 8);
        assert_eq!(offset_of!(NgxResourceVk, resource), 0);
        assert_eq!(offset_of!(NgxResourceVk, res_type), 48);
        assert_eq!(offset_of!(NgxResourceVk, read_write), 52);

        assert_eq!(size_of::<VkExtensionProperties>(), 260);
        assert_eq!(offset_of!(VkExtensionProperties, extensionName), 0);
        assert_eq!(offset_of!(VkExtensionProperties, specVersion), 256);
    }

    #[test]
    fn param_map_vtable_layout_0_round_trips_all_types() {
        #[repr(C)]
        struct FakeParams {
            vtable: *const usize,
            f32s: HashMap<String, f32>,
            u32s: HashMap<String, u32>,
            i32s: HashMap<String, i32>,
            ptrs: HashMap<String, *mut c_void>,
        }

        unsafe extern "C" fn set_f32(this: *mut NgxParams, name: *const c_char, val: f32) {
            let p = unsafe { &mut *this.cast::<FakeParams>() };
            let k = unsafe { CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned();
            p.f32s.insert(k, val);
        }
        unsafe extern "C" fn set_u32(this: *mut NgxParams, name: *const c_char, val: u32) {
            let p = unsafe { &mut *this.cast::<FakeParams>() };
            let k = unsafe { CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned();
            p.u32s.insert(k, val);
        }
        unsafe extern "C" fn set_i32(this: *mut NgxParams, name: *const c_char, val: i32) {
            let p = unsafe { &mut *this.cast::<FakeParams>() };
            let k = unsafe { CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned();
            p.i32s.insert(k, val);
        }
        unsafe extern "C" fn set_ptr(
            this: *mut NgxParams,
            name: *const c_char,
            val: *const c_void,
        ) {
            let p = unsafe { &mut *this.cast::<FakeParams>() };
            let k = unsafe { CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned();
            p.ptrs.insert(k, val.cast_mut());
        }
        unsafe extern "C" fn get_u64(
            _: *const NgxParams,
            name: *const c_char,
            out: *mut u64,
        ) -> u32 {
            if unsafe { CStr::from_ptr(name) } != c"SizeInBytes" {
                return NGX_FAIL_INVALID_PARAMETER;
            }
            unsafe { *out = 0x1_2345_6789 };
            NGX_SUCCESS
        }
        unsafe extern "C" fn get_u32(
            this: *const NgxParams,
            name: *const c_char,
            out: *mut u32,
        ) -> u32 {
            let p = unsafe { &*this.cast::<FakeParams>() };
            let k = unsafe { CStr::from_ptr(name) }.to_string_lossy();
            match p.u32s.get(k.as_ref()) {
                Some(&v) => {
                    unsafe { *out = v };
                    NGX_SUCCESS
                }
                None => NGX_FAIL_INVALID_PARAMETER,
            }
        }
        unsafe extern "C" fn get_i32(
            this: *const NgxParams,
            name: *const c_char,
            out: *mut i32,
        ) -> u32 {
            let p = unsafe { &*this.cast::<FakeParams>() };
            let k = unsafe { CStr::from_ptr(name) }.to_string_lossy();
            match p.i32s.get(k.as_ref()) {
                Some(&v) => {
                    unsafe { *out = v };
                    NGX_SUCCESS
                }
                None => NGX_FAIL_INVALID_PARAMETER,
            }
        }
        unsafe extern "C" fn get_ptr(
            this: *const NgxParams,
            name: *const c_char,
            out: *mut *mut c_void,
        ) -> u32 {
            let p = unsafe { &*this.cast::<FakeParams>() };
            let k = unsafe { CStr::from_ptr(name) }.to_string_lossy();
            match p.ptrs.get(k.as_ref()) {
                Some(&v) => {
                    unsafe { *out = v };
                    NGX_SUCCESS
                }
                None => NGX_FAIL_INVALID_PARAMETER,
            }
        }
        unsafe extern "C" fn unused_slot() {
            panic!("unexpected vtable slot invoked");
        }

        let vtable: [usize; 17] = [
            unused_slot as *const () as usize,
            set_f32 as *const () as usize,
            unused_slot as *const () as usize,
            set_u32 as *const () as usize,
            set_i32 as *const () as usize,
            unused_slot as *const () as usize,
            unused_slot as *const () as usize,
            set_ptr as *const () as usize,
            get_u64 as *const () as usize,
            unused_slot as *const () as usize,
            unused_slot as *const () as usize,
            get_u32 as *const () as usize,
            get_i32 as *const () as usize,
            unused_slot as *const () as usize,
            unused_slot as *const () as usize,
            get_ptr as *const () as usize,
            unused_slot as *const () as usize,
        ];
        let mut fake = FakeParams {
            vtable: vtable.as_ptr(),
            f32s: HashMap::new(),
            u32s: HashMap::new(),
            i32s: HashMap::new(),
            ptrs: HashMap::new(),
        };
        let sentinel_target = 0xCAFE_BABE_u64;
        let sentinel_ptr = (&raw const sentinel_target).cast::<c_void>();

        let map = unsafe { ParamMap::from_raw((&raw mut fake).cast()) };
        map.set_f32(c"k.f32", 2.75);
        map.set_u32(c"k.u32", 0x1234_5678);
        map.set_i32(c"k.i32", -42);
        unsafe { map.set_ptr(c"k.ptr", sentinel_ptr) };

        assert_eq!(map.get_u32(c"k.u32"), Some(0x1234_5678));
        assert_eq!(map.get_u64(c"SizeInBytes"), Some(0x1_2345_6789));
        assert_eq!(map.get_i32(c"k.i32"), Some(-42));
        assert_eq!(map.get_ptr(c"k.ptr"), Some(sentinel_ptr.cast_mut()));
        assert_eq!(map.get_u32(c"k.missing"), None);

        let rr = Create {
            reconstruction: true,
            quality: Quality::Performance,
            hint: 6,
            flags: 0x4b,
            render: [960, 540],
            output: [1920, 1080],
        };
        assert_eq!(rr.configure(&map), 13);
        assert_eq!(map.get_i32(c"DLSS.Feature.Create.Flags"), Some(0x4b));
        assert_eq!(map.get_i32(c"DLSS.Denoise.Mode"), Some(1));
        assert_eq!(map.get_u32(c"DLSS.Roughness.Mode"), Some(1));
        assert_eq!(map.get_u32(c"DLSS.Use.HW.Depth"), Some(1));
        assert_eq!(
            map.get_u32(c"RayReconstruction.Hint.Render.Preset.Performance"),
            Some(6)
        );
        assert_eq!(map.get_u32(c"DLSS.Hint.Render.Preset.Performance"), None);

        unsafe {
            map.set_ptr(c"DLSSD.SpecularHitDistance", sentinel_ptr);
            map.set_hit_distance(None);
        }
        assert_eq!(map.get_ptr(c"DLSSD.SpecularHitDistance"), Some(null_mut()));
    }
}
