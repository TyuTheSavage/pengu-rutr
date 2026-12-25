use super::super::kernel;
use pengvin_gpu::external::rr;
use pengvin_loader::{ImportResolver, Provenance, Resolution};
use pengvin_pe::ImportSymbol;
use std::ffi::{CStr, c_void};
use std::path::Path;
use std::sync::OnceLock;

struct Compat(crate::HleResolver);
static IMPORTS: OnceLock<[usize; 3]> = OnceLock::new();
static D3D12: u8 = 1;
static AMDXC: u8 = 2;

fn module(name: &str) -> Option<*mut c_void> {
    let token = if name.eq_ignore_ascii_case("d3d12.dll") {
        &D3D12
    } else if name.eq_ignore_ascii_case("amdxc64.dll") {
        &AMDXC
    } else {
        return None;
    };
    Some(std::ptr::from_ref(token).cast_mut().cast())
}

extern "win64" fn handle_a(name: *const u8) -> *mut c_void {
    if !name.is_null()
        && let Ok(name) = unsafe { CStr::from_ptr(name.cast()) }.to_str()
        && let Some(m) = module(name)
    {
        return m;
    }
    kernel::GetModuleHandleA(name)
}

extern "win64" fn handle_w(name: *const u16) -> *mut c_void {
    if !name.is_null() {
        let len = (0..).take_while(|&i| unsafe { *name.add(i) != 0 }).count();
        let text = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(name, len) });
        if let Some(m) = module(&text) {
            return m;
        }
    }
    kernel::GetModuleHandleW(name)
}

extern "win64" fn proc(m: *mut c_void, symbol: *const u8) -> *mut c_void {
    let amd = m.cast_const() == std::ptr::from_ref(&AMDXC).cast();
    if !amd && m.cast_const() != std::ptr::from_ref(&D3D12).cast() {
        return kernel::GetProcAddress(m, symbol);
    }
    if symbol as usize >= 65536
        && let Some(imports) = IMPORTS.get()
    {
        match (amd, unsafe { CStr::from_ptr(symbol.cast()) }.to_bytes()) {
            (true, b"AmdExtD3DCreateInterface") => return imports[1] as _,
            (false, b"D3D12SerializeRootSignature") => return imports[2] as _,
            _ => (),
        }
    }
    std::ptr::null_mut()
}

impl ImportResolver for Compat {
    fn accepts_late_image(&self, image: &[u8]) -> bool {
        rr::verify(image)
    }

    fn resolve(&self, dll: &str, s: &ImportSymbol) -> Resolution {
        let address = match s.to_string().as_str() {
            "CreateDXGIFactory2" => IMPORTS.get().unwrap()[0],
            "GetProcAddress" => proc as *const () as usize,
            "GetModuleHandleW" => handle_w as *const () as usize,
            "GetModuleHandleA" => handle_a as *const () as usize,
            _ => return self.0.resolve(dll, s),
        };
        Resolution::Found {
            address,
            provenance: Provenance::Hle,
        }
    }
}

pub fn attach(dir: &Path) -> Result<(), String> {
    let bridge = rr::Bridge::open(dir)?;
    IMPORTS
        .set(bridge.imports()?)
        .map_err(|_| "Denoiser already loaded")?;
    let compat = Compat(crate::HleResolver::new(crate::HostPolicy::none()));
    let (base, modules) =
        unsafe { pengvin_loader::load_late(rr::DLL, dir, &|_| false, &compat, false) }
            .map_err(|e| format!("{e:#}"))?
            .ok_or("Missing denoiser")?;
    let dll = modules
        .iter()
        .find(|m| m.base == base)
        .ok_or("Denoiser already mapped")?;
    if !dll.bound.missing.is_empty() {
        return Err(format!("Missing imports: {:?}", dll.bound.missing));
    }
    crate::runtime::set_image_path(base, &dir.join(rr::DLL));
    let export = |name| {
        pengvin_loader::proc_address(base, name, &|_, _| None)
            .ok_or_else(|| format!("Missing {name}"))
    };
    bridge.install([
        export("ffxCreateContext")?,
        export("ffxDestroyContext")?,
        export("ffxDispatch")?,
        export("ffxConfigure")?,
    ])
}
