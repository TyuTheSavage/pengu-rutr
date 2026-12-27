use std::fs::File;
use std::io::{Error, Result, Write};
use std::mem::offset_of;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, Ordering};

use crate::thread::{self, Class};

const TIDS: usize = 1 << 22;
const HELLO: &[u8] = b"title 1";
const UPDATE: &[u8] = b"update 1";
const DOCKED: &[u8] = b"docked";
const AGAIN: &str = "again";
const UPDATED: &str = "updated";

pub const FOLDERS: [&str; 2] = ["/run/pengvin-priority", "/run/host/run/pengvin-priority"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Hint {
    Usual = 0,
    Prompt = 1,
    Behind = 2,
}

const KINDS: u8 = 15;
const AWAITED: u8 = 16;

static KEPT: [AtomicU8; TIDS] = [const { AtomicU8::new(0) }; TIDS];
static SHARED: AtomicPtr<AtomicU8> = AtomicPtr::new(std::ptr::null_mut());
static ON: AtomicBool = AtomicBool::new(false);
static MOVING: Mutex<()> = Mutex::new(());

fn change(tid: u32, change: impl Fn(u8) -> u8) {
    let Some(kept) = KEPT.get(tid as usize) else { return };
    kept.update(Ordering::AcqRel, Ordering::Acquire, change);
    publish(tid);
}

fn publish(tid: u32) {
    let shared = SHARED.load(Ordering::Acquire);
    if !shared.is_null() {
        // SAFETY: a published mapping holds one byte for each of `TIDS` and is never unmapped, and
        // `KEPT` has the same length, so the index is inside both.
        unsafe { &*shared.add(tid as usize) }.store(KEPT[tid as usize].load(Ordering::Acquire), Ordering::Release);
    }
}

pub(crate) fn hint(tid: u32, hint: Hint) {
    change(tid, |was| was & !KINDS | hint as u8);
}

pub(crate) fn forget(tid: u32) {
    change(tid, |_| 0);
}

pub struct Awaited(u32);

pub fn await_thread(tid: u32) -> Awaited {
    change(tid, |was| was.saturating_add(AWAITED));
    if ON.load(Ordering::Relaxed) && tid != thread::tid() {
        let _ = crate::sys::affinity(tid as i32).and_then(|cpus| crate::sys::set_affinity(tid as i32, &cpus));
    }
    Awaited(tid)
}

impl Drop for Awaited {
    fn drop(&mut self) {
        change(self.0, |was| if was >= AWAITED { was - AWAITED } else { was });
    }
}

pub fn is_on() -> bool {
    ON.load(Ordering::Relaxed)
}

pub fn socket(folder: &str) -> PathBuf {
    // SAFETY: `getuid` takes nothing and cannot fail.
    Path::new(folder).join(format!("{}.sock", unsafe { libc::getuid() }))
}

fn connect(path: &Path, message: &[u8], file: Option<&OwnedFd>) -> Result<OwnedFd> {
    // SAFETY: plain integers; a new descriptor or -1.
    let fd = unsafe { libc::socket(libc::AF_UNIX, libc::SOCK_SEQPACKET | libc::SOCK_CLOEXEC, 0) };
    if fd < 0 {
        return Err(Error::last_os_error());
    }
    // SAFETY: `fd` is the descriptor just opened, owned by nothing else.
    let socket = unsafe { OwnedFd::from_raw_fd(fd) };
    // SAFETY: `sockaddr_un` is integers, for which all zeroes is a value.
    let mut address: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    address.sun_family = libc::AF_UNIX as libc::sa_family_t;
    let bytes = path.as_os_str().as_bytes();
    if bytes.len() >= address.sun_path.len() {
        return Err(Error::from_raw_os_error(libc::ENAMETOOLONG));
    }
    for (to, from) in address.sun_path.iter_mut().zip(bytes) {
        *to = *from as libc::c_char;
    }
    let length = (offset_of!(libc::sockaddr_un, sun_path) + bytes.len() + 1) as libc::socklen_t;
    // SAFETY: `address` is a `sockaddr_un` of at least `length` bytes, alive across the call.
    if unsafe { libc::connect(socket.as_raw_fd(), (&raw const address).cast(), length) } < 0 {
        return Err(Error::last_os_error());
    }
    say(&socket, message, file)?;
    Ok(socket)
}

fn say(socket: &OwnedFd, text: &[u8], file: Option<&OwnedFd>) -> Result<()> {
    let mut space = [0u64; 4];
    let mut iov = libc::iovec { iov_base: text.as_ptr().cast_mut().cast(), iov_len: text.len() };
    let mut message: libc::msghdr = unsafe { std::mem::zeroed() };
    message.msg_iov = &mut iov;
    message.msg_iovlen = 1;
    if let Some(file) = file {
        message.msg_control = space.as_mut_ptr().cast();
        unsafe {
            message.msg_controllen = libc::CMSG_SPACE(4) as _;
            let header = libc::CMSG_FIRSTHDR(&message);
            (*header).cmsg_level = libc::SOL_SOCKET;
            (*header).cmsg_type = libc::SCM_RIGHTS;
            (*header).cmsg_len = libc::CMSG_LEN(4) as _;
            libc::CMSG_DATA(header).cast::<i32>().write_unaligned(file.as_raw_fd());
        }
    }
    if unsafe { libc::sendmsg(socket.as_raw_fd(), &message, libc::MSG_NOSIGNAL) } < 0 {
        return Err(Error::last_os_error());
    }
    Ok(())
}

fn hear(socket: &OwnedFd) -> Option<(String, Option<OwnedFd>)> {
    let mut text = [0u8; 512];
    let mut space = [0u64; 4];
    let mut iov = libc::iovec { iov_base: text.as_mut_ptr().cast(), iov_len: text.len() };
    // SAFETY: `msghdr` is integers and raw pointers, for which all zeroes is a value.
    let mut message: libc::msghdr = unsafe { std::mem::zeroed() };
    message.msg_iov = &mut iov;
    message.msg_iovlen = 1;
    message.msg_control = space.as_mut_ptr().cast();
    message.msg_controllen = size_of_val(&space);
    let got = loop {
        // SAFETY: `message` points at `iov`, `text` and `space`, all alive and writable across the call.
        let got = unsafe { libc::recvmsg(socket.as_raw_fd(), &mut message, libc::MSG_CMSG_CLOEXEC) };
        if got >= 0 || Error::last_os_error().raw_os_error() != Some(libc::EINTR) {
            break got;
        }
    };
    let got = usize::try_from(got).ok().filter(|&got| got > 0)?;
    // SAFETY: `recvmsg` left a valid control buffer in `space`; a header it returns has its data in
    // that buffer, and a rights message of ours holds one descriptor, now owned by this process.
    let fd = unsafe {
        let header = libc::CMSG_FIRSTHDR(&message);
        (!header.is_null() && (*header).cmsg_type == libc::SCM_RIGHTS)
            .then(|| OwnedFd::from_raw_fd(libc::CMSG_DATA(header).cast::<i32>().read_unaligned()))
    };
    Some((String::from_utf8_lossy(&text[..got]).into_owned(), fd))
}

fn adopt(hints: &OwnedFd) -> Result<()> {
    let protection = libc::PROT_READ | libc::PROT_WRITE;
    // SAFETY: a new shared mapping at an address the kernel picks touches no memory already in use.
    let shared = unsafe { libc::mmap(std::ptr::null_mut(), TIDS, protection, libc::MAP_SHARED, hints.as_raw_fd(), 0) };
    if shared == libc::MAP_FAILED {
        return Err(Error::last_os_error());
    }
    let _moving = MOVING.lock().unwrap_or_else(|e| e.into_inner());
    SHARED.store(shared.cast(), Ordering::Release);
    for tid in std::fs::read_dir("/proc/self/task")?.flatten().filter_map(|task| task.file_name().to_str()?.parse().ok()) {
        if (tid as usize) < TIDS {
            publish(tid);
        }
    }
    ON.store(true, Ordering::Release);
    Ok(())
}

fn follow(socket: &OwnedFd) -> bool {
    let mut again = false;
    while let Some((said, hints)) = hear(socket) {
        if let Some(watts) = said.strip_prefix("docked ") {
            match watts {
                "0" => tracing::info!("docked power: back to the usual limit until the handheld is plugged in"),
                watts => tracing::info!(watts, "docked power: on"),
            }
            continue;
        }
        if let Some(why) = said.strip_prefix("undocked ") {
            tracing::warn!(why, "docked power: off");
            continue;
        }
        match (said.strip_prefix("off "), hints) {
            (None, Some(hints)) => match adopt(&hints) {
                Ok(()) => tracing::info!("CPU priority: on"),
                Err(error) => tracing::warn!(%error, "CPU priority: the title could not say which threads come first"),
            },
            (None, None) if said == AGAIN => again = true,
            (why, _) => {
                ON.store(false, Ordering::Release);
                tracing::warn!(why = why.unwrap_or(&said), "CPU priority: off");
            }
        }
    }
    again
}

fn keep(docked: bool) {
    loop {
        let Some(socket) = FOLDERS.iter().find_map(|folder| connect(&socket(folder), HELLO, None).ok()) else {
            tracing::debug!("CPU priority is not turned on");
            break;
        };
        if docked && let Err(error) = say(&socket, DOCKED, None) {
            tracing::warn!(%error, "docked power was not asked for");
        }
        if !follow(&socket) {
            break;
        }
    }
    if ON.swap(false, Ordering::AcqRel) {
        tracing::warn!("CPU priority: its service stopped");
    }
}

pub fn update(program: &[u8]) -> std::result::Result<(), String> {
    let program = sealed(program).map_err(|error| error.to_string())?;
    let path = FOLDERS.iter().map(|folder| socket(folder)).find(|path| path.exists()).ok_or("it is not turned on")?;
    let socket = connect(&path, UPDATE, Some(&program)).map_err(|error| error.to_string())?;
    match hear(&socket) {
        Some((said, _)) if said == UPDATED => Ok(()),
        Some((said, _)) => Err(said.strip_prefix("off ").unwrap_or(&said).to_owned()),
        None => Err("its service stopped".into()),
    }
}

fn sealed(bytes: &[u8]) -> Result<OwnedFd> {
    let flags = libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING;
    let fd = unsafe { libc::memfd_create(c"pengvin-priority".as_ptr(), flags) };
    if fd < 0 {
        return Err(Error::last_os_error());
    }
    let mut file = unsafe { File::from_raw_fd(fd) };
    file.write_all(bytes)?;
    let seals = libc::F_SEAL_WRITE | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL;
    if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, seals) } < 0 {
        return Err(Error::last_os_error());
    }
    Ok(file.into())
}

pub fn ask(docked: bool) -> Result<()> {
    thread::spawn(Class::Background, "priority", 0, move || keep(docked)).map(drop)
}
