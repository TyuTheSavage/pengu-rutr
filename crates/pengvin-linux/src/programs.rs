//! Programs started for the title's mods. Once the card is open, a process the title starts waits
//! on the card as it closes the card's file it inherited (amdgpu drains the file's queues on every
//! close, and the title keeps them busy), so programs are started by a helper started before the
//! card opens: this program run again with [`HELPER`] as its only argument, which calls [`serve`].
//! Started before the title cuts its own network too, the helper starts a program with the
//! network only when asked, and every other one cut off as the title is.
//!
//! The title and the helper share a socket pair. A request is one message: the number of extra
//! outputs, whether the program has the network, then the program and its arguments, each ended by a NUL, with the program's input as
//! an attached descriptor if it has one. The answer is one message: 0 or an errno, then the
//! program's pid, with the read ends of its output, its errors and its extra outputs attached.

use std::ffi::OsStr;
use std::fs::File;
use std::io;
use std::os::fd::{AsRawFd, BorrowedFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;

/// The argument that makes this program the helper.
pub const HELPER: &str = "programs-helper";
/// Given after [`HELPER`], the helper cuts its own network first, as the title does: no mod asked
/// for the network, so no program it starts may have it.
pub const OFFLINE: &str = "offline";
/// The most outputs a program may have past its output and errors: descriptors 3 on.
pub const MOST_EXTRA: usize = 8;
/// The most bytes a program and its arguments may take.
pub const MOST_ARGUMENTS: usize = 64 << 10;
/// The request flag that gives a program the network.
const NETWORK: u8 = 1;
/// The helper's end of the socket pair.
const SOCKET: RawFd = 3;
/// Where a program's extra outputs go: descriptors 3 on.
const FIRST_EXTRA: RawFd = 3;

/// A program started: its pid and the read ends of its output, errors and extra outputs.
#[derive(Debug)]
pub struct Started {
    pub pid: u32,
    pub output: File,
    pub errors: File,
    pub extra: Vec<File>,
}

/// The title's end of the helper.
pub struct Helper {
    socket: Mutex<OwnedFd>,
}

impl Helper {
    /// Starts the helper: `exe` run with `args`, which must make it call [`serve`].
    pub fn start(exe: &Path, args: &[&str]) -> io::Result<Helper> {
        let [ours, theirs] = socket_pair()?;
        let theirs_fd = theirs.as_raw_fd();
        let mut command = Command::new(exe);
        command.args(args).stdin(Stdio::null());
        // SAFETY: `dup2` and `fcntl` are async-signal-safe and touch only descriptors.
        unsafe {
            command.pre_exec(move || {
                // `dup2` onto itself would keep close-on-exec, so that case clears it instead.
                let moved = if theirs_fd == SOCKET {
                    libc::fcntl(SOCKET, libc::F_SETFD, 0)
                } else {
                    libc::dup2(theirs_fd, SOCKET)
                };
                if moved < 0 {
                    Err(io::Error::last_os_error())
                } else {
                    Ok(())
                }
            });
        }
        command.spawn()?;
        drop(theirs);
        Ok(Helper {
            socket: Mutex::new(ours),
        })
    }

    /// Starts `argv[0]` with the rest as its arguments, its input `input` or nothing, `extra`
    /// outputs past its errors, and the network if `network`; a helper without the network
    /// answers `ENETUNREACH` to a program that asks for it. The caller ends what it starts by closing what it reads: a
    /// program writing to a closed pipe ends.
    pub fn run(
        &self,
        argv: &[&OsStr],
        input: Option<BorrowedFd<'_>>,
        extra: usize,
        network: bool,
    ) -> io::Result<Started> {
        let request = request(argv, extra, network)?;
        let socket = self.socket.lock().unwrap_or_else(|e| e.into_inner());
        send(socket.as_raw_fd(), &request, input.map(|fd| fd.as_raw_fd()))?;
        let mut answer = [0u8; 8];
        let (got, fds) = receive(socket.as_raw_fd(), &mut answer, 2 + MOST_EXTRA)?;
        drop(socket);
        if got != answer.len() {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "the programs helper has gone",
            ));
        }
        let errno = i32::from_le_bytes(answer[..4].try_into().unwrap_or_default());
        if errno != 0 {
            return Err(io::Error::from_raw_os_error(errno));
        }
        if fds.len() != 2 + extra {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "the programs helper sent too few pipes",
            ));
        }
        let mut files = fds.into_iter().map(File::from);
        let (Some(output), Some(errors)) = (files.next(), files.next()) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "the programs helper sent too few pipes",
            ));
        };
        Ok(Started {
            pid: u32::from_le_bytes(answer[4..].try_into().unwrap_or_default()),
            output,
            errors,
            extra: files.collect(),
        })
    }
}

/// A request for `argv` with `extra` outputs and the network if `network`, or why it cannot be
/// made.
fn request(argv: &[&OsStr], extra: usize, network: bool) -> io::Result<Vec<u8>> {
    let refused = |why| io::Error::new(io::ErrorKind::InvalidInput, why);
    if argv.is_empty() || argv[0].is_empty() {
        return Err(refused("no program"));
    }
    if extra > MOST_EXTRA {
        return Err(refused("too many extra outputs"));
    }
    let mut request = vec![extra as u8, if network { NETWORK } else { 0 }];
    for arg in argv {
        let bytes = arg.as_bytes();
        if bytes.contains(&0) {
            return Err(refused("an argument holds a NUL"));
        }
        request.extend_from_slice(bytes);
        request.push(0);
    }
    if request.len() > MOST_ARGUMENTS {
        return Err(refused("the arguments are too long"));
    }
    Ok(request)
}

/// What a request asks: the program and its arguments, how many extra outputs, and whether it
/// has the network.
fn parse(request: &[u8]) -> Option<(Vec<&OsStr>, usize, bool)> {
    let [extra, flags, rest @ ..] = request else {
        return None;
    };
    let extra = usize::from(*extra);
    let rest = rest.strip_suffix(&[0])?;
    let argv: Vec<&OsStr> = rest.split(|&b| b == 0).map(OsStr::from_bytes).collect();
    (extra <= MOST_EXTRA && *flags & !NETWORK == 0 && !argv[0].is_empty()).then_some((
        argv,
        extra,
        *flags == NETWORK,
    ))
}

/// The helper: starts the programs asked for on [`SOCKET`] until the title's end closes. Called
/// by the program the title started with [`HELPER`], before anything else; `offline` when it was
/// started with [`OFFLINE`] too.
pub fn serve(offline: bool) -> ! {
    // Only the socket is kept, and no program it starts inherits it.
    // SAFETY: plain descriptor calls on this process's own table.
    unsafe {
        libc::close_range(SOCKET as u32 + 1, u32::MAX, 0);
        libc::fcntl(SOCKET, libc::F_SETFD, libc::FD_CLOEXEC);
    }
    // A helper that cannot cut its network starts nothing: the title finds it gone.
    if offline && crate::net::isolate_loopback_only().is_err() {
        std::process::exit(1);
    }
    let online = crate::net::is_isolated().is_ok_and(|isolated| !isolated);
    let mut running: Vec<Child> = Vec::new();
    let mut request = vec![0u8; MOST_ARGUMENTS + 1];
    loop {
        let refused = || Err(io::Error::from_raw_os_error(libc::EINVAL));
        let answer = match receive(SOCKET, &mut request, 1) {
            Ok((0, _)) => std::process::exit(0),
            Ok((got, fds)) => match parse(&request[..got]) {
                Some((_, _, true)) if !online => {
                    Err(io::Error::from_raw_os_error(libc::ENETUNREACH))
                }
                Some((argv, extra, network)) => {
                    start(&argv, fds.into_iter().next(), extra, network)
                }
                None => refused(),
            },
            Err(e) if e.kind() == io::ErrorKind::InvalidData => refused(),
            Err(_) => std::process::exit(1),
        };
        // Programs that ended are reaped here, each time one is asked for.
        running.retain_mut(|child| matches!(child.try_wait(), Ok(None)));
        let sent = match answer {
            Ok((child, pipes)) => {
                let mut head = 0i32.to_le_bytes().to_vec();
                head.extend_from_slice(&child.id().to_le_bytes());
                running.push(child);
                send_fds(
                    SOCKET,
                    &head,
                    &pipes.iter().map(AsRawFd::as_raw_fd).collect::<Vec<_>>(),
                )
            }
            Err(e) => {
                let mut head = e.raw_os_error().unwrap_or(libc::EIO).to_le_bytes().to_vec();
                head.extend_from_slice(&0u32.to_le_bytes());
                send_fds(SOCKET, &head, &[])
            }
        };
        if sent.is_err() {
            std::process::exit(1);
        }
    }
}

/// Starts a program for [`serve`]: the child and the read ends of its output, errors and extras.
fn start(
    argv: &[&OsStr],
    input: Option<OwnedFd>,
    extra: usize,
    network: bool,
) -> io::Result<(Child, Vec<OwnedFd>)> {
    let pipes = (0..extra).map(|_| pipe()).collect::<io::Result<Vec<_>>>()?;
    let writes: Vec<RawFd> = pipes.iter().map(|(_, write)| write.as_raw_fd()).collect();
    let mut command = Command::new(argv[0]);
    command
        .args(&argv[1..])
        .stdin(input.map_or_else(Stdio::null, Stdio::from))
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let aside_from = FIRST_EXTRA + MOST_EXTRA as RawFd;
    // SAFETY: `fcntl` and `dup2` are async-signal-safe; `writes` was made before the fork. Each
    // write end goes out of the way of descriptors 3 on first, so none is overwritten before it
    // is moved, then to its place, where it stays open across the exec. Cutting the network
    // allocates, which is sound here: the helper has one thread, so no lock is held across the
    // fork.
    unsafe {
        command.pre_exec(move || {
            if !network {
                crate::net::isolate_loopback_only().map_err(io::Error::other)?;
            }
            for (i, &write) in writes.iter().enumerate() {
                let aside = libc::fcntl(write, libc::F_DUPFD_CLOEXEC, aside_from);
                if aside < 0 || libc::dup2(aside, FIRST_EXTRA + i as RawFd) < 0 {
                    return Err(io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
    let mut child = command.spawn()?;
    let (Some(output), Some(errors)) = (child.stdout.take(), child.stderr.take()) else {
        return Err(io::Error::from_raw_os_error(libc::EIO));
    };
    let mut reads = vec![OwnedFd::from(output), OwnedFd::from(errors)];
    reads.extend(pipes.into_iter().map(|(read, _)| read));
    Ok((child, reads))
}

pub fn socket_pair() -> io::Result<[OwnedFd; 2]> {
    let mut fds = [0; 2];
    // SAFETY: `fds` has room for the two descriptors.
    let made = unsafe {
        libc::socketpair(
            libc::AF_UNIX,
            libc::SOCK_SEQPACKET | libc::SOCK_CLOEXEC,
            0,
            fds.as_mut_ptr(),
        )
    };
    if made < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: both were just made and are owned by no one else.
    Ok(fds.map(|fd| unsafe { OwnedFd::from_raw_fd(fd) }))
}

/// A pipe: its read end, then its write end, both closed on exec.
fn pipe() -> io::Result<(OwnedFd, OwnedFd)> {
    let mut fds = [0; 2];
    // SAFETY: `fds` has room for the two descriptors.
    if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) } < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: both were just made and are owned by no one else.
    Ok(unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) })
}

pub fn send(socket: RawFd, bytes: &[u8], fd: Option<RawFd>) -> io::Result<()> {
    send_fds(socket, bytes, fd.as_slice())
}

/// Sends one message with `fds` attached.
fn send_fds(socket: RawFd, bytes: &[u8], fds: &[RawFd]) -> io::Result<()> {
    let room = cmsg_space(fds.len());
    let mut control = vec![0u8; room];
    let mut iov = libc::iovec {
        iov_base: bytes.as_ptr() as *mut _,
        iov_len: bytes.len(),
    };
    // SAFETY: zeroed `msghdr` is valid; the pointers set below live for the call.
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    if !fds.is_empty() {
        msg.msg_control = control.as_mut_ptr().cast();
        msg.msg_controllen = room as _;
        // SAFETY: `control` has room for one header with `fds`.
        unsafe {
            let header = libc::CMSG_FIRSTHDR(&msg);
            (*header).cmsg_level = libc::SOL_SOCKET;
            (*header).cmsg_type = libc::SCM_RIGHTS;
            (*header).cmsg_len = libc::CMSG_LEN(size_of_val(fds) as u32) as _;
            std::ptr::copy_nonoverlapping(fds.as_ptr(), libc::CMSG_DATA(header).cast(), fds.len());
        }
    }
    // SAFETY: `msg` describes live buffers.
    if unsafe { libc::sendmsg(socket, &msg, libc::MSG_NOSIGNAL) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Receives one message into `bytes`, with at most `most` descriptors attached, closed on exec.
/// The bytes received and the descriptors; 0 bytes when the other end closed.
pub fn receive(socket: RawFd, bytes: &mut [u8], most: usize) -> io::Result<(usize, Vec<OwnedFd>)> {
    let room = cmsg_space(most);
    let mut control = vec![0u8; room];
    let mut iov = libc::iovec {
        iov_base: bytes.as_mut_ptr().cast(),
        iov_len: bytes.len(),
    };
    // SAFETY: zeroed `msghdr` is valid; the pointers set below live for the call.
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = control.as_mut_ptr().cast();
    msg.msg_controllen = room as _;
    let got = loop {
        // SAFETY: `msg` describes live buffers.
        let got = unsafe { libc::recvmsg(socket, &mut msg, libc::MSG_CMSG_CLOEXEC) };
        if got >= 0 {
            break got as usize;
        }
        let e = io::Error::last_os_error();
        if e.kind() != io::ErrorKind::Interrupted {
            return Err(e);
        }
    };
    let mut fds = Vec::new();
    // SAFETY: the kernel filled `control` and set its length; each header is walked in it.
    unsafe {
        let mut header = libc::CMSG_FIRSTHDR(&msg);
        while !header.is_null() {
            if (*header).cmsg_level == libc::SOL_SOCKET && (*header).cmsg_type == libc::SCM_RIGHTS {
                let data = libc::CMSG_DATA(header).cast::<RawFd>();
                let count =
                    ((*header).cmsg_len as usize - libc::CMSG_LEN(0) as usize) / size_of::<RawFd>();
                for i in 0..count {
                    fds.push(OwnedFd::from_raw_fd(data.add(i).read_unaligned()));
                }
            }
            header = libc::CMSG_NXTHDR(&msg, header);
        }
    }
    let cut = msg.msg_flags & (libc::MSG_TRUNC | libc::MSG_CTRUNC) != 0;
    if cut {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "a message was cut short",
        ));
    }
    Ok((got, fds))
}

fn cmsg_space(fds: usize) -> usize {
    // SAFETY: a pure size computation.
    unsafe { libc::CMSG_SPACE((fds * size_of::<RawFd>()) as u32) as usize }
}
