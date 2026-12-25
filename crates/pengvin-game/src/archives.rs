use std::ffi::{CStr, c_char};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use pengvin_core::diagnostics::FileFault;
use pengvin_loader::detour;
use pengvin_win32::fs::{self, HANDLE};

use crate::frame_rate::Patched;
use crate::resolution::{Site, matches};

const LOAD_INDEX: Site = Site {
    at: 0xfc_2490,
    what: "the archive index loader",
    bytes: &[
        0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x30, 0x48, 0x89, 0xd6, 0x48, 0x89, 0xcb, 0xb9, 0x80,
        0x00, 0x00, 0x00, 0xba, 0x08, 0x00, 0x00, 0x00, 0x4d, 0x89, 0xce, 0x44, 0x89, 0xc5,
    ],
};
const LOAD_INDEX_DISPLACED: usize = 6;
const OPEN_ARCHIVE: Site = Site {
    at: 0xfc_21c0,
    what: "the archive opener",
    bytes: &[
        0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28, 0x4c, 0x89, 0xc3, 0x49, 0x89, 0xd6, 0x48, 0x89, 0xce,
        0x4d, 0x85, 0xc0, 0x74, 0x08, 0x81, 0x3b, 0x39, 0x46, 0x50, 0x52,
    ],
};
const PACK_OPENS: Site = Site {
    at: 0x1d4_cccd,
    what: "a pack's call of the archive opener",
    bytes: &[0xe8, 0xee, 0x54, 0x27, 0xff],
};

const ARCHIVE_HANDLE: usize = 0x18;
const ARCHIVE_PATH: usize = 0x38;
const TEXT_KIND: usize = 0xf;

type LoadIndex = unsafe extern "win64" fn(usize, *mut usize, u32, usize, usize, u8, u8) -> *mut usize;
type OpenArchive = unsafe extern "win64" fn(*mut usize, *const c_char, usize) -> *mut usize;

pub struct Host {
    pub refused: fn(HANDLE, &str, &mut dyn FnMut() -> bool),
    pub unopened: fn(&str, FileFault),
}

static LOAD: AtomicUsize = AtomicUsize::new(0);
static OPEN: AtomicUsize = AtomicUsize::new(0);
static HOST: OnceLock<Host> = OnceLock::new();

fn leaf(path: &str) -> &str {
    path.rsplit(['\\', '/']).next().unwrap_or(path)
}

unsafe fn archive_path(archive: usize) -> String {
    let text = archive + ARCHIVE_PATH;
    let inline = unsafe { *((text + TEXT_KIND) as *const i8) } < 0;
    let start = if inline { text as *const c_char } else { unsafe { *(text as *const *const c_char) } };
    if start.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(start) }.to_string_lossy().into_owned()
}

unsafe extern "win64" fn load_index(
    archive: usize,
    out: *mut usize,
    kind: u32,
    held: usize,
    header: usize,
    kept: u8,
    shared: u8,
) -> *mut usize {
    let original = unsafe { std::mem::transmute::<usize, LoadIndex>(LOAD.load(Ordering::Acquire)) };
    let mut loaded = unsafe { original(archive, out, kind, held, header, kept, shared) };
    if held == 0
        && unsafe { *out } == 0
        && let Some(host) = HOST.get()
    {
        let handle = unsafe { *((archive + ARCHIVE_HANDLE) as *const HANDLE) };
        (host.refused)(handle, leaf(&unsafe { archive_path(archive) }), &mut || {
            loaded = unsafe { original(archive, out, kind, held, 0, kept, shared) };
            unsafe { *out != 0 }
        });
    }
    loaded
}

unsafe extern "win64" fn open_pack(out: *mut usize, path: *const c_char, header: usize) -> *mut usize {
    let original = unsafe { std::mem::transmute::<usize, OpenArchive>(OPEN.load(Ordering::Acquire)) };
    let opened = unsafe { original(out, path, header) };
    if unsafe { *out } == 0
        && !path.is_null()
        && let Some(host) = HOST.get()
    {
        let denied = fs::last_error() == fs::ERROR_ACCESS_DENIED;
        let path = unsafe { CStr::from_ptr(path) }.to_string_lossy();
        (host.unopened)(leaf(&path), if denied { FileFault::Unreadable } else { FileFault::Missing });
    }
    opened
}

pub unsafe fn install(base: usize, size: usize, host: Host) {
    for site in [&LOAD_INDEX, &OPEN_ARCHIVE, &PACK_OPENS] {
        if unsafe { matches(base, size, site) } != Patched::Done {
            tracing::warn!(what = site.what, "archives: the title's bytes are not the ones expected (another build?)");
            return;
        }
    }
    let _ = HOST.set(host);
    OPEN.store(base + OPEN_ARCHIVE.at, Ordering::Release);
    let load = load_index as *const () as usize;
    let open = open_pack as *const () as usize;
    let placed = unsafe {
        detour::detour(base + LOAD_INDEX.at, &LOAD_INDEX.bytes[..LOAD_INDEX_DISPLACED], &[], load, &LOAD)
            .and_then(|()| detour::call_site(base + PACK_OPENS.at, PACK_OPENS.bytes.first_chunk().unwrap(), open))
    };
    if let Err(error) = placed {
        tracing::warn!(%error, "archives: a damaged archive will not be read again or named");
    }
}
