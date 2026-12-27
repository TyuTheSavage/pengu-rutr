
#![allow(non_snake_case)]

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void};
use pengvin_probe::Mutex;
use std::sync::atomic::{AtomicI32, Ordering};

use crate::crt::{invalid_parameter, refuse};

type File = *mut c_void;

const EOF: c_int = -1;
/// `WEOF`: MSVC's `wint_t` is 16 bits.
const WEOF: u32 = 0xFFFF;

unsafe extern "C" {
    static stdin: File;
    static stdout: File;
    static stderr: File;
    fn fclose(f: File) -> c_int;
    fn fread(p: *mut c_void, size: usize, n: usize, f: File) -> usize;
    fn fseeko(f: File, offset: i64, whence: c_int) -> c_int;
    fn ftello(f: File) -> i64;
    fn setvbuf(f: File, buf: *mut c_char, mode: c_int, size: usize) -> c_int;
    fn ferror(f: File) -> c_int;
    fn fwrite(p: *const c_void, size: usize, n: usize, f: File) -> usize;
    fn flockfile(f: File);
    fn funlockfile(f: File);
}

crate::crt::host_calls! {
    fflush(f: File) -> c_int;
    fgetc(f: File) -> c_int;
    fputc(c: c_int, f: File) -> c_int;
    fputs(s: *const c_char, f: File) -> c_int;
    rewind(f: File);
    ungetc(c: c_int, f: File) -> c_int;
}

pub(crate) unsafe extern "win64" fn __acrt_iob_func(n: u32) -> File {
    // SAFETY: glibc's standard streams.
    unsafe {
        match n {
            0 => stdin,
            1 => stdout,
            2 => stderr,
            _ => std::ptr::null_mut(),
        }
    }
}

/// The pointers `_get_stream_buffer_pointers` hands out for one stream: msvcp140's `filebuf`
/// keeps them as its get and put areas. This CRT shares no buffer with it, so they describe an
/// empty one and every read and write goes through the `FILE` functions.
#[repr(C)]
struct StreamPointers {
    base: *mut c_char,
    ptr: *mut c_char,
    count: c_int,
}

struct Shared(Box<StreamPointers>);
// SAFETY: only the stream's own users touch it, as with the UCRT's buffer.
unsafe impl Send for Shared {}

static STREAM_POINTERS: Mutex<Option<HashMap<usize, Shared>>> = Mutex::new(None);

/// Host buffers (by capacity) for title `setvbuf` streams: glibc's unguarded refills fault on watched pages.
static STREAM_BUFFERS: Mutex<Option<HashMap<usize, Vec<u8>>>> = Mutex::new(None);

pub(crate) unsafe extern "win64" fn _get_stream_buffer_pointers(
    file: File,
    base: *mut *mut *mut c_char,
    ptr: *mut *mut *mut c_char,
    count: *mut *mut c_int,
) -> c_int {
    if file.is_null() {
        invalid_parameter();
        return libc::EINVAL;
    }
    let mut map = crate::locked(&STREAM_POINTERS);
    let entry = map.get_or_insert_with(HashMap::new).entry(file as usize).or_insert_with(|| {
        Shared(Box::new(StreamPointers {
            base: std::ptr::null_mut(),
            ptr: std::ptr::null_mut(),
            count: 0,
        }))
    });
    let p: *mut StreamPointers = &mut *entry.0;
    // SAFETY: the caller's out pointers (each may be null); `p` lives until `fclose`.
    unsafe {
        if !base.is_null() {
            *base = &raw mut (*p).base;
        }
        if !ptr.is_null() {
            *ptr = &raw mut (*p).ptr;
        }
        if !count.is_null() {
            *count = &raw mut (*p).count;
        }
    }
    0
}

pub(crate) unsafe extern "win64" fn win_fclose(file: File) -> c_int {
    if file.is_null() {
        invalid_parameter();
        return EOF;
    }
    if let Some(map) = crate::locked(&STREAM_POINTERS).as_mut() {
        map.remove(&(file as usize));
    }
    let buffer = crate::locked(&STREAM_BUFFERS)
        .as_mut()
        .and_then(|map| map.remove(&(file as usize)));
    // SAFETY: a glibc stream the title holds.
    let closed = unsafe { fclose(file) };
    drop(buffer);
    closed
}

pub(crate) unsafe extern "win64" fn win_fgetwc(file: File) -> u32 {
    // SAFETY: as above.
    match unsafe { host::fgetc(file) } {
        EOF => WEOF,
        c => c as u32,
    }
}

pub(crate) unsafe extern "win64" fn win_fputwc(c: u32, file: File) -> u32 {
    let c = c & 0xFFFF;
    if c > 0xFF {
        crate::crt::set_host_errno(libc::EILSEQ);
        return WEOF;
    }
    // SAFETY: as above.
    match unsafe { host::fputc(c as c_int, file) } {
        EOF => WEOF,
        _ => c,
    }
}

pub(crate) unsafe extern "win64" fn win_fread(p: *mut c_void, size: usize, n: usize, file: File) -> usize {
    // glibc reads a request of a whole buffer or more straight into the caller's memory: the
    // kernel writes there, so write-watched card pages are opened for it.
    let _opened = pengvin_linux::mem::dirty::open(p as usize, size.saturating_mul(n));
    // SAFETY: as above, with the caller's buffer.
    unsafe { fread(p, size, n, file) }
}

pub(crate) unsafe extern "win64" fn win_fwrite(p: *const c_void, size: usize, n: usize, file: File) -> usize {
    // glibc has the kernel read a large request straight from the caller's memory.
    let _kept = pengvin_linux::mem::far::kept(p as usize, size.saturating_mul(n));
    // SAFETY: as above, with the caller's buffer.
    unsafe { fwrite(p, size, n, file) }
}

pub(crate) unsafe extern "win64" fn win_fseek(file: File, offset: c_int, whence: c_int) -> c_int {
    // SAFETY: as above; `SEEK_*` have the same values.
    unsafe { fseeko(file, i64::from(offset), whence) }
}

pub(crate) unsafe extern "win64" fn _fseeki64(file: File, offset: i64, whence: c_int) -> c_int {
    // SAFETY: as above.
    unsafe { fseeko(file, offset, whence) }
}

pub(crate) unsafe extern "win64" fn win_ftell(file: File) -> c_int {
    // SAFETY: as above.
    let at = unsafe { ftello(file) };
    match c_int::try_from(at) {
        Ok(at) => at,
        Err(_) => {
            crate::crt::set_host_errno(libc::EINVAL);
            -1
        }
    }
}

pub(crate) unsafe extern "win64" fn _ftelli64(file: File) -> i64 {
    // SAFETY: as above.
    unsafe { ftello(file) }
}

pub(crate) unsafe extern "win64" fn win_fgetpos(file: File, pos: *mut i64) -> c_int {
    if pos.is_null() {
        invalid_parameter();
        return libc::EINVAL;
    }
    // SAFETY: as above.
    let at = unsafe { ftello(file) };
    if at < 0 {
        return -1;
    }
    // SAFETY: the caller's `fpos_t`.
    unsafe { *pos = at };
    0
}

pub(crate) unsafe extern "win64" fn win_fsetpos(file: File, pos: *const i64) -> c_int {
    if pos.is_null() {
        invalid_parameter();
        return libc::EINVAL;
    }
    // SAFETY: as above, with the caller's `fpos_t`.
    unsafe { fseeko(file, *pos, libc::SEEK_SET) }
}


/// `setvbuf`: MSVC's `_IOFBF` 0, `_IOLBF` 0x40, `_IONBF` 4 to glibc's 0, 1, 2; buffered streams always get a host buffer.
pub(crate) unsafe extern "win64" fn win_setvbuf(file: File, _buf: *mut c_char, mode: c_int, size: usize) -> c_int {
    let mode = match mode {
        0x0000 => libc::_IOFBF,
        0x0040 => libc::_IOLBF,
        0x0004 => libc::_IONBF,
        _ => return refuse(libc::EINVAL, -1),
    };
    if file.is_null() || (mode != libc::_IONBF && !(2..=i32::MAX as usize).contains(&size)) {
        return refuse(libc::EINVAL, -1);
    }
    let mut own = Vec::<u8>::new();
    if mode != libc::_IONBF && own.try_reserve_exact(size).is_err() {
        crate::crt::set_host_errno(libc::ENOMEM);
        return -1;
    }
    let (host, size) = match mode {
        libc::_IONBF => (std::ptr::null_mut(), 0),
        _ => (own.as_mut_ptr().cast(), size),
    };
    // SAFETY: a glibc stream the title holds, locked so the kept buffer matches the one glibc uses.
    unsafe {
        flockfile(file);
        let set = setvbuf(file, host, mode, size);
        let replaced = (set == 0).then(|| {
            let mut buffers = crate::locked(&STREAM_BUFFERS);
            let buffers = buffers.get_or_insert_with(HashMap::new);
            match mode {
                libc::_IONBF => buffers.remove(&(file as usize)),
                _ => buffers.insert(file as usize, own),
            }
        });
        funlockfile(file);
        drop(replaced);
        set
    }
}

pub(crate) unsafe extern "win64" fn win_ungetwc(c: u32, file: File) -> u32 {
    if c == WEOF || c > 0xFF {
        return WEOF;
    }
    // SAFETY: as above.
    match unsafe { host::ungetc(c as c_int, file) } {
        EOF => WEOF,
        _ => c,
    }
}

pub(crate) unsafe extern "win64" fn win_ferror(file: File) -> c_int {
    if file.is_null() {
        return refuse(libc::EINVAL, 0);
    }
    // SAFETY: as above.
    c_int::from(unsafe { ferror(file) } != 0)
}

// Low-level I/O: a CRT file descriptor is the host's (`_open`/`_wopen` return the host's), so
// 0, 1 and 2 are the process's stdin, stdout and stderr. Every descriptor is binary: nothing
// opens one in text mode here, so no CR/LF or Ctrl-Z translation is done.

fn host_errno() -> c_int {
    std::io::Error::last_os_error()
        .raw_os_error()
        .unwrap_or(libc::EIO)
}

fn open_fd(fd: c_int) -> bool {
    // SAFETY: `F_GETFD` only reads the descriptor's flags.
    if fd >= 0 && unsafe { libc::fcntl(fd, libc::F_GETFD) } != -1 {
        return true;
    }
    refuse(libc::EBADF, false)
}

fn settled(fd: c_int, buf: *const c_void, count: u32) -> Option<c_int> {
    if !open_fd(fd) {
        return Some(-1);
    }
    if count == 0 {
        return Some(0);
    }
    if buf.is_null() || count > i32::MAX as u32 {
        return Some(refuse(libc::EINVAL, -1));
    }
    None
}

pub(crate) unsafe extern "win64" fn _read(fd: c_int, buf: *mut c_void, count: u32) -> c_int {
    if let Some(answer) = settled(fd, buf, count) {
        return answer;
    }
    // The kernel writes into the caller's buffer: write-watched card pages are opened for it.
    let _opened = pengvin_linux::mem::dirty::open(buf as usize, count as usize);
    loop {
        // SAFETY: the caller's buffer of `count` bytes.
        let n = unsafe { libc::read(fd, buf, count as usize) };
        if n >= 0 {
            return n as c_int;
        }
        match host_errno() {
            libc::EINTR => {}
            e => {
                crate::crt::set_host_errno(e);
                return -1;
            }
        }
    }
}

pub(crate) unsafe extern "win64" fn _write(fd: c_int, buf: *const c_void, count: u32) -> c_int {
    if let Some(answer) = settled(fd, buf, count) {
        return answer;
    }
    let _kept = pengvin_linux::mem::far::kept(buf as usize, count as usize);
    let mut done = 0usize;
    while done < count as usize {
        // SAFETY: the caller's `count` bytes, from `done` on.
        let n = unsafe {
            libc::write(fd, buf.cast::<u8>().add(done).cast(), count as usize - done)
        };
        if n > 0 {
            done += n as usize;
            continue;
        }
        let e = if n == 0 { libc::ENOSPC } else { host_errno() };
        if e == libc::EINTR {
            continue;
        }
        if done == 0 {
            crate::crt::set_host_errno(e);
            return -1;
        }
        break;
    }
    done as c_int
}

/// `_close`. Descriptors 0 to 2 are the runtime's own output too: they stay open on the host,
/// and the call succeeds.
pub(crate) unsafe extern "win64" fn _close(fd: c_int) -> c_int {
    if !open_fd(fd) {
        return -1;
    }
    if fd <= 2 {
        return 0;
    }
    // SAFETY: a descriptor the title holds; not retried on `EINTR`, as Linux closes it anyway.
    if unsafe { libc::close(fd) } == 0 {
        return 0;
    }
    crate::crt::set_host_errno(host_errno());
    -1
}

pub(crate) unsafe extern "win64" fn _lseeki64(fd: c_int, offset: i64, origin: c_int) -> i64 {
    if !open_fd(fd) {
        return -1;
    }
    if !(0..=2).contains(&origin) {
        crate::crt::set_host_errno(libc::EINVAL);
        return -1;
    }
    // SAFETY: `SEEK_SET`, `SEEK_CUR` and `SEEK_END` are 0, 1 and 2 in both CRTs.
    let at = unsafe { libc::lseek(fd, offset, origin) };
    if at < 0 {
        crate::crt::set_host_errno(host_errno());
        return -1;
    }
    at
}

pub(crate) unsafe extern "win64" fn _lock_file(file: File) {
    // SAFETY: as above.
    unsafe { flockfile(file) }
}

pub(crate) unsafe extern "win64" fn _unlock_file(file: File) {
    // SAFETY: as above.
    unsafe { funlockfile(file) }
}

static COMMODE: AtomicI32 = AtomicI32::new(0);

pub(crate) unsafe extern "win64" fn __p__commode() -> *mut c_int {
    COMMODE.as_ptr()
}

/// `_fmode`: the default translation mode of new streams. Streams here are opened as glibc's,
/// which never translate, so binary (0x8000) is what every stream does.
static FMODE: AtomicI32 = AtomicI32::new(0x8000);

pub(crate) unsafe extern "win64" fn _set_fmode(mode: c_int) -> c_int {
    if mode != 0x4000 && mode != 0x8000 {
        invalid_parameter();
        return libc::EINVAL;
    }
    FMODE.store(mode, Ordering::Relaxed);
    0
}

pub(crate) unsafe extern "win64" fn _get_fmode(out: *mut c_int) -> c_int {
    if out.is_null() {
        invalid_parameter();
        return libc::EINVAL;
    }
    // SAFETY: the caller's pointer.
    unsafe { *out = FMODE.load(Ordering::Relaxed) };
    0
}

pub fn resolve(_dll: &str, name: &str) -> Option<usize> {
    resolve_exports! { name;
        __acrt_iob_func, _get_stream_buffer_pointers, _fseeki64, _ftelli64, _read, _write, _close,
        _lseeki64, _lock_file, _unlock_file, __p__commode, _set_fmode, _get_fmode,
        fflush, fputs, rewind, ungetc;
        "fclose" => win_fclose as *const () as usize,
        "fgetc" | "getc" => fgetc as *const () as usize,
        "fgetwc" | "getwc" => win_fgetwc as *const () as usize,
        "fputc" | "putc" => fputc as *const () as usize,
        "fputwc" | "putwc" => win_fputwc as *const () as usize,
        "fread" => win_fread as *const () as usize,
        "fwrite" => win_fwrite as *const () as usize,
        "fseek" => win_fseek as *const () as usize,
        "ftell" => win_ftell as *const () as usize,
        "fgetpos" => win_fgetpos as *const () as usize,
        "fsetpos" => win_fsetpos as *const () as usize,
        "setvbuf" => win_setvbuf as *const () as usize,
        "ungetwc" => win_ungetwc as *const () as usize,
        "ferror" => win_ferror as *const () as usize,
        _ => return crate::ucrt::resolve(_dll, name),
    }
}
