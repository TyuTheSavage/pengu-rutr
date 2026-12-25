use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::io;
use std::ops::Range;
use std::os::fd::{AsRawFd, IntoRawFd, OwnedFd, RawFd};
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock, PoisonError};

use pengvin_linux::programs::{receive, send, socket_pair};

pub const HELPER: &str = "steam-overlay-sockets";

const LIBRARY: &[u8] = b"/gameoverlayrenderer.so";
const DT_NULL: u64 = 0;
const DT_PLTRELSZ: u64 = 2;
const DT_STRTAB: u64 = 5;
const DT_SYMTAB: u64 = 6;
const DT_RELA: u64 = 7;
const DT_RELASZ: u64 = 8;
const DT_JMPREL: u64 = 23;
const R_X86_64_GLOB_DAT: u32 = 6;
const R_X86_64_JUMP_SLOT: u32 = 7;
const QUEUED_ALREADY: c_int = 0;

static HOST: OnceLock<Mutex<OwnedFd>> = OnceLock::new();

#[repr(C)]
#[derive(Clone, Copy)]
struct Dyn {
    tag: u64,
    value: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Rela {
    offset: u64,
    info: u64,
    _addend: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Symbol {
    name: u32,
    _rest: [u8; 20],
}

struct Overlay {
    path: CString,
    base: usize,
    dynamic: usize,
    read_only: Range<usize>,
}

impl Overlay {
    fn find() -> Option<Overlay> {
        let mut found: Option<Overlay> = None;
        unsafe { libc::dl_iterate_phdr(Some(visit), (&raw mut found).cast()) };
        found
    }

    fn address(&self, value: u64) -> usize {
        let value = value as usize;
        if value < self.base {
            self.base + value
        } else {
            value
        }
    }

    fn slots(&self, name: &CStr) -> Vec<usize> {
        let (mut symbols, mut strings) = (0, 0);
        let mut tables = [(0, 0); 2];
        let mut at = self.dynamic as *const Dyn;
        loop {
            let entry = unsafe { at.read() };
            match entry.tag {
                DT_NULL => break,
                DT_SYMTAB => symbols = self.address(entry.value),
                DT_STRTAB => strings = self.address(entry.value),
                DT_JMPREL => tables[0].0 = self.address(entry.value),
                DT_PLTRELSZ => tables[0].1 = entry.value as usize,
                DT_RELA => tables[1].0 = self.address(entry.value),
                DT_RELASZ => tables[1].1 = entry.value as usize,
                _ => {}
            }
            at = unsafe { at.add(1) };
        }
        if symbols == 0 || strings == 0 {
            return Vec::new();
        }
        tables
            .into_iter()
            .filter(|&(table, _)| table != 0)
            .flat_map(|(table, bytes)| {
                (0..bytes / size_of::<Rela>())
                    .map(move |i| unsafe { (table as *const Rela).add(i).read() })
            })
            .filter(|rela| matches!(rela.info as u32, R_X86_64_GLOB_DAT | R_X86_64_JUMP_SLOT))
            .filter(|rela| {
                let symbol = unsafe {
                    (symbols as *const Symbol)
                        .add((rela.info >> 32) as usize)
                        .read()
                };
                let named =
                    unsafe { CStr::from_ptr((strings + symbol.name as usize) as *const c_char) };
                named == name
            })
            .map(|rela| self.base + rela.offset as usize)
            .collect()
    }

    fn point(&self, slots: &[usize], to: usize) -> io::Result<()> {
        let page = page_size();
        for &slot in slots {
            let start = (slot & !(page - 1)) as *mut c_void;
            if unsafe { libc::mprotect(start, page, libc::PROT_READ | libc::PROT_WRITE) } != 0 {
                return Err(io::Error::last_os_error());
            }
            unsafe { (slot as *mut usize).write(to) };
            if self.read_only.contains(&slot)
                && unsafe { libc::mprotect(start, page, libc::PROT_READ) } != 0
            {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(())
    }
}

unsafe extern "C" fn visit(info: *mut libc::dl_phdr_info, _: usize, found: *mut c_void) -> c_int {
    let info = unsafe { &*info };
    if info.dlpi_name.is_null() {
        return 0;
    }
    let path = unsafe { CStr::from_ptr(info.dlpi_name) };
    if !path.to_bytes().ends_with(LIBRARY) {
        return 0;
    }
    let headers =
        unsafe { std::slice::from_raw_parts(info.dlpi_phdr, usize::from(info.dlpi_phnum)) };
    let base = info.dlpi_addr as usize;
    let Some(dynamic) = headers.iter().find(|h| h.p_type == libc::PT_DYNAMIC) else {
        return 0;
    };
    let page = page_size();
    let read_only = headers
        .iter()
        .find(|h| h.p_type == libc::PT_GNU_RELRO)
        .map(|h| {
            let start = base + h.p_vaddr as usize;
            start & !(page - 1)..(start + h.p_memsz as usize) & !(page - 1)
        })
        .unwrap_or(0..0);
    let overlay = Overlay {
        path: path.to_owned(),
        base,
        dynamic: base + dynamic.p_vaddr as usize,
        read_only,
    };
    unsafe { *found.cast::<Option<Overlay>>() = Some(overlay) };
    1
}

fn page_size() -> usize {
    unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
}

pub fn keep_sockets_on_host() {
    let Some(overlay) = Overlay::find() else {
        return;
    };
    let slots = overlay.slots(c"socket");
    if slots.is_empty() {
        tracing::warn!("Steam overlay makes no sockets of its own: Steam can't record the title");
        return;
    }
    let helper = match start_helper() {
        Ok(helper) => helper,
        Err(error) => {
            tracing::warn!(%error, "Steam can't record the title: no socket helper");
            return;
        }
    };
    if HOST.set(Mutex::new(helper)).is_err() {
        return;
    }
    let hook: unsafe extern "C" fn(c_int, c_int, c_int) -> c_int = host_socket;
    match overlay.point(&slots, hook as usize) {
        Ok(()) => tracing::info!("Steam overlay sockets reach Steam outside the title's network"),
        Err(error) => {
            tracing::warn!(%error, "Steam can't record the title: overlay sockets unchanged")
        }
    }
}

fn start_helper() -> io::Result<OwnedFd> {
    let [ours, theirs] = socket_pair()?;
    Command::new("/proc/self/exe")
        .arg(HELPER)
        .stdin(Stdio::from(theirs))
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .env_remove("LD_PRELOAD")
        .spawn()?;
    Ok(ours)
}

pub fn serve() -> ! {
    let mut kind = [0u8; size_of::<c_int>()];
    while let Ok((got, _)) = receive(libc::STDIN_FILENO, &mut kind, 0)
        && got == kind.len()
    {
        let made = unsafe { libc::socket(libc::AF_UNIX, c_int::from_ne_bytes(kind), 0) };
        let sent = send(
            libc::STDIN_FILENO,
            &[u8::from(made >= 0)],
            (made >= 0).then_some(made),
        );
        if made >= 0 {
            unsafe { libc::close(made) };
        }
        if sent.is_err() {
            break;
        }
    }
    std::process::exit(0)
}

unsafe extern "C" fn host_socket(domain: c_int, kind: c_int, protocol: c_int) -> c_int {
    if domain == libc::AF_UNIX
        && let Some(fd) = from_host(kind)
    {
        return fd;
    }
    unsafe { libc::socket(domain, kind, protocol) }
}

fn from_host(kind: c_int) -> Option<RawFd> {
    let helper = HOST.get()?.lock().unwrap_or_else(PoisonError::into_inner);
    send(helper.as_raw_fd(), &kind.to_ne_bytes(), None).ok()?;
    let (_, fds) = receive(helper.as_raw_fd(), &mut [0], 1).ok()?;
    fds.into_iter().next().map(IntoRawFd::into_raw_fd)
}

struct Pump {
    events_queued: unsafe extern "C" fn(*mut c_void, c_int) -> c_int,
    display: *mut c_void,
}

unsafe impl Send for Pump {}
unsafe impl Sync for Pump {}

impl Pump {
    fn open() -> Option<Pump> {
        if std::env::var_os("GAMESCOPE_WAYLAND_DISPLAY").is_some() {
            return None;
        }
        let overlay = Overlay::find()?;
        let library =
            unsafe { libc::dlopen(overlay.path.as_ptr(), libc::RTLD_NOW | libc::RTLD_NOLOAD) };
        if library.is_null() {
            return None;
        }
        let events_queued = unsafe { libc::dlsym(library, c"XEventsQueued".as_ptr()) };
        if events_queued.is_null() {
            return None;
        }
        let x11 =
            unsafe { libc::dlopen(c"libX11.so.6".as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) };
        let open_display = if x11.is_null() {
            std::ptr::null_mut()
        } else {
            unsafe { libc::dlsym(x11, c"XOpenDisplay".as_ptr()) }
        };
        if open_display.is_null() {
            tracing::warn!("Steam can't record the title: no libX11");
            return None;
        }
        let open_display: unsafe extern "C" fn(*const c_char) -> *mut c_void =
            unsafe { std::mem::transmute(open_display) };
        let display = unsafe { open_display(std::ptr::null()) };
        if display.is_null() {
            tracing::warn!("Steam can't record the title: no X server");
            return None;
        }
        Some(Pump {
            events_queued: unsafe { std::mem::transmute::<*mut c_void, _>(events_queued) },
            display,
        })
    }
}

pub fn answer_recording() {
    static PUMP: OnceLock<Option<Pump>> = OnceLock::new();
    if let Some(pump) = PUMP.get_or_init(Pump::open) {
        unsafe { (pump.events_queued)(pump.display, QUEUED_ALREADY) };
    }
}
