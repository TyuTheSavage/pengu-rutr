use pengvin_win32 as win;
use std::ffi::{CStr, c_char, c_void};

pub(super) unsafe extern "win64" fn module_a(
    flags: u32,
    name: *const c_char,
    out: *mut *mut c_void,
) -> i32 {
    if flags & 4 != 0 || name.is_null() {
        return unsafe { win::loader::GetModuleHandleExW(flags, name.cast(), out) };
    }
    let w: Vec<_> = unsafe { CStr::from_ptr(name) }
        .to_string_lossy()
        .encode_utf16()
        .chain([0])
        .collect();
    unsafe { win::loader::GetModuleHandleExW(flags, w.as_ptr(), out) }
}
pub(super) extern "win64" fn process_heap() -> usize {
    static ID: u64 = 0;
    &ID as *const _ as usize
}
pub(super) unsafe extern "win64" fn heap_alloc(h: usize, f: u32, n: usize) -> *mut c_void {
    if h != process_heap() {
        return std::ptr::null_mut();
    }
    unsafe {
        if f & 8 != 0 {
            libc::calloc(1, n)
        } else {
            libc::malloc(n)
        }
    }
}
pub(super) unsafe extern "win64" fn heap_free(h: usize, _: u32, p: *mut c_void) -> i32 {
    if h != process_heap() {
        return 0;
    }
    unsafe { libc::free(p) };
    1
}

pub(super) unsafe extern "win64" fn vprotect(
    addr: *const c_void,
    n: usize,
    flags: u32,
    out: *mut u32,
) -> i32 {
    unsafe { win::winmem::VirtualProtect(addr, n, flags, out) }
}
