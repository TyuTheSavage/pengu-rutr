use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::path::Path;
use std::sync::OnceLock;

static STAND_IN: OnceLock<CString> = OnceLock::new();

#[repr(C)]
struct LinkMap {
    base: usize,
    name: *const c_char,
    dynamic: *const Dynamic,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Dynamic {
    tag: i64,
    value: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Relocation {
    offset: usize,
    kind: u32,
    symbol: u32,
    addend: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Symbol {
    name: u32,
    rest: [u8; 20],
}

const NULL: i64 = 0;
const CALLS_SIZE: i64 = 2;
const NAMES: i64 = 5;
const SYMBOLS: i64 = 6;
const CALLS: i64 = 23;
const JUMP_SLOT: u32 = 7;
const PAGE: usize = 4096;

unsafe extern "C" fn open(name: *const c_char, flags: c_int) -> *mut c_void {
    let nvml = !name.is_null() && unsafe { CStr::from_ptr(name) } == c"libnvidia-ml.so.1";
    let name = STAND_IN.get().filter(|_| nvml).map_or(name, |path| path.as_ptr());
    unsafe { libc::dlopen(name, flags) }
}

pub(super) fn answer(library: *mut c_void, stand_in: &Path) -> Result<(), String> {
    let path = CString::new(stand_in.as_os_str().as_encoded_bytes()).map_err(|why| why.to_string())?;
    STAND_IN.get_or_init(|| path);
    let slot = unsafe { slot(library, c"dlopen") }.ok_or("NVIDIA's frame generation library does not open NVML itself")?;
    let page = slot as usize & !(PAGE - 1);
    if unsafe { libc::mprotect(page as *mut c_void, PAGE, libc::PROT_READ | libc::PROT_WRITE) } != 0 {
        return Err(format!("the NVML stand-in: {}", std::io::Error::last_os_error()));
    }
    unsafe { slot.write(open as *const () as usize) };
    Ok(())
}

unsafe fn slot(library: *mut c_void, wanted: &CStr) -> Option<*mut usize> {
    let mut map: *const LinkMap = std::ptr::null();
    if unsafe { libc::dlinfo(library, libc::RTLD_DI_LINKMAP, (&raw mut map).cast()) } != 0 || map.is_null() {
        return None;
    }
    let map = unsafe { &*map };
    let entries = (0..).map(|at| unsafe { *map.dynamic.add(at) }).take_while(|entry| entry.tag != NULL);
    let entries: Vec<Dynamic> = entries.collect();
    let value = |tag| entries.iter().find(|entry| entry.tag == tag).map(|entry| entry.value);
    let at = |tag| value(tag).map(|at| if at < map.base { at + map.base } else { at });
    let (names, symbols, calls) = (at(NAMES)?, at(SYMBOLS)? as *const Symbol, at(CALLS)? as *const Relocation);
    let calls = unsafe { std::slice::from_raw_parts(calls, value(CALLS_SIZE)? / size_of::<Relocation>()) };
    calls
        .iter()
        .find(|call| {
            let name = unsafe { (*symbols.add(call.symbol as usize)).name } as usize;
            call.kind == JUMP_SLOT && unsafe { CStr::from_ptr((names + name) as *const c_char) } == wanted
        })
        .map(|call| (map.base + call.offset) as *mut usize)
}
