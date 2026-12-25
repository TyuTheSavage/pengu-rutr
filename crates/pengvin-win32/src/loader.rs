#![allow(non_snake_case)]

use std::collections::HashMap;
use std::ffi::{c_char, c_void};
use std::path::PathBuf;
use std::sync::{LazyLock, Mutex, OnceLock};
use crate::fail;
use crate::winerror::{ERROR_INVALID_PARAMETER, ERROR_MOD_NOT_FOUND};


pub type BOOL = i32;
pub type HMODULE = *mut c_void;

pub const GET_MODULE_HANDLE_EX_FLAG_PIN: u32 = 0x1;
pub const GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT: u32 = 0x2;
pub const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x4;

/// One mapped PE image, as module enumeration reports it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModuleImage {
    pub base: usize,
    pub size: u32,
    pub entry: u32,
    pub name: String,
}

pub trait Modules: Sync {
    fn main(&self) -> Option<usize>;
    fn at(&self, address: usize) -> Option<usize>;
    fn named(&self, file: &str) -> Option<usize>;
    /// Every mapped PE image.
    fn images(&self) -> Vec<ModuleImage>;
    /// One mapped PE image by base address.
    fn image(&self, base: usize) -> Option<ModuleImage> {
        self.images().into_iter().find(|image| image.base == base)
    }
}

static MODULES: OnceLock<&'static dyn Modules> = OnceLock::new();

/// Host paths of mapped images, recorded by the loader before `DllMain`
/// runs so `GetModuleFileName` answers correctly during attach (the app's
/// real-path registration lands after load and takes precedence there).
static MODULE_PATHS: LazyLock<Mutex<HashMap<usize, PathBuf>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

pub fn register_module_path(base: usize, path: PathBuf) {
    MODULE_PATHS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(base, path);
}

pub fn module_path(base: usize) -> Option<PathBuf> {
    MODULE_PATHS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&base)
        .cloned()
}

/// By-name lookup over the module-path registry (registered at map time,
/// before DllMain — the window where IMAGE_PATHS-style registries set after
/// load are still empty).
pub fn module_named(file: &str) -> Option<usize> {
    MODULE_PATHS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .find(|(_, p)| p.file_name().is_some_and(|n| n.eq_ignore_ascii_case(file)))
        .map(|(b, _)| *b)
}

static FORGET_HOOK: std::sync::OnceLock<fn(usize)> = std::sync::OnceLock::new();

/// Register a callback run whenever a module path registration is forgotten
/// (unload), so path registries keyed elsewhere (the HLE IMAGE_PATHS) stay
/// in step instead of serving a stale path for a reused base.
pub fn set_forget_hook(hook: fn(usize)) {
    let _ = FORGET_HOOK.set(hook);
}

pub fn forget_module_path(base: usize) {
    MODULE_PATHS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&base);
    if let Some(hook) = FORGET_HOOK.get() {
        hook(base);
    }
}

pub fn set_modules(modules: &'static dyn Modules) -> bool {
    MODULES.set(modules).is_ok()
}

/// The registered mapped images, or `None` when no loader registry is attached.
pub fn images() -> Option<Vec<ModuleImage>> {
    Some(MODULES.get()?.images())
}

pub fn main() -> Option<usize> {
    MODULES.get()?.main()
}

/// One registered mapped image by base, when a loader registry is attached.
pub fn image(base: usize) -> Option<ModuleImage> {
    MODULES.get()?.image(base)
}

fn module_file(name: &str) -> String {
    let file = name.rsplit(['\\', '/']).next().unwrap_or(name);
    if let Some(bare) = file.strip_suffix('.') {
        bare.to_owned()
    } else if file.contains('.') {
        file.to_owned()
    } else {
        format!("{file}.dll")
    }
}

/// # Safety
///
/// `lpModuleName` must be null, an address (with `FROM_ADDRESS`), or a
/// NUL-terminated UTF-16 string; `phModule` null or writable.
pub(crate) unsafe fn module_handle_ex<T: crate::fs::Text>(
    dwFlags: u32,
    lpModuleName: *const T,
    phModule: *mut HMODULE,
    modules: Option<&dyn Modules>,
) -> BOOL {
    const KNOWN: u32 = GET_MODULE_HANDLE_EX_FLAG_PIN
        | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT
        | GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS;
    const BOTH: u32 = GET_MODULE_HANDLE_EX_FLAG_PIN | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
    if phModule.is_null() {
        return fail(ERROR_INVALID_PARAMETER, 0);
    }
    if dwFlags & !KNOWN != 0 || dwFlags & BOTH == BOTH {
        // SAFETY: the caller's promise.
        unsafe { phModule.write(std::ptr::null_mut()) };
        return fail(ERROR_INVALID_PARAMETER, 0);
    }
    let found = modules.and_then(|modules| {
        if lpModuleName.is_null() {
            modules.main()
        } else if dwFlags & GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS != 0 {
            modules.at(lpModuleName as usize)
        } else {
            // SAFETY: the caller's promise.
            let name = unsafe { crate::fs::read_text(lpModuleName) }?;
            modules.named(&module_file(&name))
        }
    });
    // SAFETY: the caller's promise.
    unsafe { phModule.write(found.unwrap_or(0) as HMODULE) };
    if found.is_none() {
        return fail(ERROR_MOD_NOT_FOUND, 0);
    }
    1
}

/// # Safety
///
/// As [`module_handle_ex`].
pub unsafe extern "win64" fn GetModuleHandleExW(
    dwFlags: u32,
    lpModuleName: *const u16,
    phModule: *mut HMODULE,
) -> BOOL {
    // SAFETY: the caller's promise.
    unsafe { module_handle_ex(dwFlags, lpModuleName, phModule, MODULES.get().copied()) }
}

pub unsafe extern "win64" fn GetModuleHandleExA(
    dwFlags: u32,
    lpModuleName: *const c_char,
    phModule: *mut HMODULE,
) -> BOOL {
    unsafe { module_handle_ex(dwFlags, lpModuleName, phModule, MODULES.get().copied()) }
}

pub extern "win64" fn WerRegisterFile(
    _pwzFile: *const u16,
    _regFileType: i32,
    _dwFlags: u32,
) -> i32 {
    0
}

pub extern "win64" fn RtlDllShutdownInProgress() -> u8 {
    0
}

/// # Safety
/// None needed; `unsafe` matches `windows-sys`. The module is not unloaded
/// (our images stay mapped); the calling thread exits like `ExitThread`.
pub unsafe extern "win64" fn FreeLibraryAndExitThread(
    module: *mut c_void,
    exit_code: u32,
) -> ! {
    let _ = module;
    crate::thread::ExitThread(exit_code)
}

pub fn resolve(_dll: &str, name: &str) -> Option<usize> {
    resolve_exports! { name;
        FreeLibraryAndExitThread, GetModuleHandleExW, GetModuleHandleExA, WerRegisterFile,
        RtlDllShutdownInProgress;
        "RtlNtStatusToDosError" => crate::nt::RtlNtStatusToDosError as *const () as usize,
        _ => return None,
    }
}
