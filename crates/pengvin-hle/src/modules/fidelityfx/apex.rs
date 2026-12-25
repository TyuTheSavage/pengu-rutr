use super::win::{heap_alloc, module_a, process_heap};
use pengvin_gpu::vk::dlssg::apex;
use pengvin_loader::{ImportResolver, Provenance, Resolution};
use pengvin_pe::ImportSymbol;
use pengvin_win32 as win;
use std::{ffi::c_void, path::Path};

pub fn attach(dir: &Path) -> Result<(), String> {
    if !apex::has_models(dir) {
        return Err(format!(
            "Apex NR FG V.B20 models missing from {}",
            dir.display()
        ));
    }
    let resolver = Compat(crate::HleResolver::default());
    let (base, modules) =
        unsafe { pengvin_loader::load_late(apex::DLL, dir, &|_| false, &resolver, false) }
            .map_err(|e| e.to_string())?
            .ok_or("missing Apex NR provider")?;
    let module = modules
        .iter()
        .find(|m| m.base == base)
        .ok_or("another nvngx_dlssg.dll is already loaded")?;
    if !module.bound.missing.is_empty() {
        return Err(format!(
            "Apex NR missing imports: {:?}",
            module.bound.missing
        ));
    }
    crate::runtime::set_image_path(base, &dir.join(apex::DLL));
    unsafe { apex::install(|name| pengvin_loader::proc_address(base, name, &|_, _| None)) }
}

struct Compat(crate::HleResolver);

impl ImportResolver for Compat {
    fn accepts_late_image(&self, image: &[u8]) -> bool {
        apex::verify(image)
    }

    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        let name = symbol.to_string();
        let address = match name.as_str() {
            "GetModuleHandleExA" => module_a as *const (),
            "GetProcessHeap" => process_heap as *const (),
            "HeapAlloc" => heap_alloc as *const (),
            "HeapFree" => heap_free as *const (),
            "HeapSize" => heap_size as *const (),
            "HeapReAlloc" => heap_resize as *const (),
            "VirtualProtect" => super::win::vprotect as *const (),
            "FindClose" => win::fs::FindClose as *const (),
            "AreFileApisANSI" => ansi as *const (),
            "GetEnvironmentStringsW" => environment as *const (),
            "FreeEnvironmentStringsW" => free_environment as *const (),
            "CreateToolhelp32Snapshot" | "GetTimeZoneInformation" => invalid as *const (),
            "FreeLibraryAndExitThread" => exit_thread as *const (),
            "GetUserDefaultLCID" => locale as *const (),
            "GetAsyncKeyState"
            | "GetKeyNameTextA"
            | "MapVirtualKeyA"
            | "GetConsoleMode"
            | "GetConsoleOutputCP"
            | "GetConsoleScreenBufferInfo"
            | "ReadConsoleW"
            | "WriteConsoleA"
            | "WriteConsoleW"
            | "SetConsoleCtrlHandler"
            | "SetConsoleTextAttribute"
            | "SetStdHandle"
            | "EnumSystemLocalesW"
            | "GetDateFormatW"
            | "GetTimeFormatW"
            | "GetLocaleInfoW"
            | "IsValidLocale"
            | "IsValidCodePage"
            | "CompareStringW"
            | "LCMapStringW"
            | "GetShortPathNameW"
            | "GetSystemDirectoryW"
            | "GetThreadTimes"
            | "K32EnumProcessModules"
            | "Module32FirstW"
            | "Module32NextW"
            | "HeapQueryInformation"
            | "FindResourceW"
            | "LoadResource"
            | "LockResource"
            | "SizeofResource" => unsupported as *const (),
            _ => return self.0.resolve(dll, symbol),
        };
        Resolution::Found {
            address: address as usize,
            provenance: Provenance::Hle,
        }
    }
}

extern "win64" fn unsupported() -> usize {
    win::thread::set_last_error(50);
    0
}
extern "win64" fn invalid() -> usize {
    win::thread::set_last_error(50);
    usize::MAX
}
extern "win64" fn ansi() -> i32 {
    1
}
extern "win64" fn locale() -> u32 {
    0x409
}
extern "win64" fn environment() -> *mut u16 {
    unsafe { libc::calloc(2, 2).cast() }
}
unsafe extern "win64" fn free_environment(p: *mut c_void) -> i32 {
    unsafe { libc::free(p) };
    1
}
extern "win64" fn exit_thread(_: usize, code: u32) -> ! {
    win::thread::ExitThread(code)
}
unsafe extern "win64" fn heap_free(heap: usize, _: u32, p: *mut c_void) -> i32 {
    if heap != process_heap() {
        return 0;
    }
    unsafe { apex::free(p) };
    1
}
unsafe extern "win64" fn heap_size(heap: usize, _: u32, p: *mut c_void) -> usize {
    if heap != process_heap() || p.is_null() {
        return usize::MAX;
    }
    unsafe { libc::malloc_usable_size(p) }
}
unsafe extern "win64" fn heap_resize(
    heap: usize,
    flags: u32,
    p: *mut c_void,
    n: usize,
) -> *mut c_void {
    if heap != process_heap() || p.is_null() || flags & 16 != 0 {
        return std::ptr::null_mut();
    }
    let old = unsafe { libc::malloc_usable_size(p) };
    let result = unsafe { libc::realloc(p, n.max(1)) };
    if !result.is_null() && flags & 8 != 0 && n > old {
        unsafe { result.cast::<u8>().add(old).write_bytes(0, n - old) };
    }
    result
}
