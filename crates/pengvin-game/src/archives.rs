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
const MOUNT_PACK: Site = Site {
    at: 0x1d4_c980,
    what: "the pack mounter",
    bytes: &[
        0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xec, 0x98, 0x00, 0x00,
        0x00, 0x48, 0x85, 0xd2, 0x0f, 0x84, 0x2e, 0x09, 0x00, 0x00, 0x48, 0x8b, 0x02, 0x48,
    ],
};
const MOUNT_PACK_DISPLACED: usize = 6;

const ARCHIVE_HANDLE: usize = 0x18;
const ARCHIVE_PATH: usize = 0x38;
const ENTRY_MOUNT: usize = 0x70;
const ENTRY_PATH: usize = 0x80;
const TEXT_KIND: usize = 0xf;

type LoadIndex = unsafe extern "win64" fn(usize, *mut usize, u32, usize, usize, u8, u8) -> *mut usize;
type OpenArchive = unsafe extern "win64" fn(*mut usize, *const c_char, usize) -> *mut usize;
type MountPack = unsafe extern "win64" fn(usize, usize, usize) -> u8;

pub struct Host {
    pub refused: fn(HANDLE, &str, &mut dyn FnMut() -> bool),
    pub unopened: fn(&str, FileFault),
    pub pack_refused: fn(Option<&str>, Option<&str>, u32),
    pub note: fn(String),
}

static LOAD: AtomicUsize = AtomicUsize::new(0);
static OPEN: AtomicUsize = AtomicUsize::new(0);
static MOUNT: AtomicUsize = AtomicUsize::new(0);
static HOST: OnceLock<Host> = OnceLock::new();

fn leaf(path: &str) -> &str {
    path.rsplit(['\\', '/']).next().unwrap_or(path)
}

unsafe fn sso_string(text: usize) -> String {
    let inline = unsafe { *((text + TEXT_KIND) as *const i8) } < 0;
    let start = if inline { text as *const c_char } else { unsafe { *(text as *const *const c_char) } };
    if start.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(start) }.to_string_lossy().into_owned()
}

unsafe fn archive_path(archive: usize) -> String {
    unsafe { sso_string(archive + ARCHIVE_PATH) }
}

unsafe fn entry_kind(entry: usize) -> u32 {
    let vtable = unsafe { *(entry as *const *const usize) };
    if vtable.is_null() {
        return 0;
    }
    let query: unsafe extern "win64" fn(usize, *mut u32) = unsafe { std::mem::transmute(*vtable.add(1)) };
    let mut kind = 0u32;
    unsafe { query(entry, &mut kind) };
    kind
}

fn has_pack_strings(kind: u32) -> bool {
    matches!(kind, 0x9c58_a181 | 0x04a8_a809 | 0xc87b_3ffd | 0xf091_1813)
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

unsafe extern "win64" fn mount_pack(this: usize, entry: usize, context: usize) -> u8 {
    let original = unsafe { std::mem::transmute::<usize, MountPack>(MOUNT.load(Ordering::Acquire)) };
    let ok = unsafe { original(this, entry, context) };
    if ok == 0
        && let Some(host) = HOST.get()
    {
        if entry == 0 {
            (host.pack_refused)(None, None, 0);
        } else {
            let kind = unsafe { entry_kind(entry) };
            if has_pack_strings(kind) {
                let path = unsafe { sso_string(entry + ENTRY_PATH) };
                let mount = unsafe { sso_string(entry + ENTRY_MOUNT) };
                let path = (!path.is_empty()).then_some(path.as_str());
                let mount = (!mount.is_empty()).then_some(mount.as_str());
                (host.pack_refused)(path, mount, kind);
            } else {
                (host.pack_refused)(None, None, kind);
            }
        }
    }
    ok
}

pub unsafe fn install(base: usize, size: usize, host: Host) {
    for site in [&LOAD_INDEX, &OPEN_ARCHIVE, &PACK_OPENS, &MOUNT_PACK] {
        if unsafe { matches(base, size, site) } != Patched::Done {
            let message = format!("archives: {} bytes are not the ones expected (another build?)", site.what);
            tracing::warn!(what = site.what, "{message}");
            (host.note)(message);
            return;
        }
    }
    let _ = HOST.set(host);
    OPEN.store(base + OPEN_ARCHIVE.at, Ordering::Release);
    let load = load_index as *const () as usize;
    let open = open_pack as *const () as usize;
    let mount = mount_pack as *const () as usize;
    let placed = unsafe {
        detour::detour(base + LOAD_INDEX.at, &LOAD_INDEX.bytes[..LOAD_INDEX_DISPLACED], &[], load, &LOAD)
            .and_then(|()| detour::call_site(base + PACK_OPENS.at, PACK_OPENS.bytes.first_chunk().unwrap(), open))
            .and_then(|()| {
                detour::detour(base + MOUNT_PACK.at, &MOUNT_PACK.bytes[..MOUNT_PACK_DISPLACED], &[], mount, &MOUNT)
            })
    };
    if let Err(error) = placed {
        let message = format!("archives: failed to install archive hooks ({error})");
        tracing::warn!(%error, "{message}");
        if let Some(host) = HOST.get() {
            (host.note)(message);
        }
    }
}
