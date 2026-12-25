//! Listeners on the machine's own loopback for mods. The title lives in a network of its own with
//! only its own loopback ([`crate::net::isolate_loopback_only`]), so a socket it makes cannot be
//! reached by programs on the machine. A helper started before the network is cut (this program
//! run again with [`HELPER`] as its only argument, which calls [`serve`]) makes the socket in the
//! machine's network and passes it back; a socket stays in the network it was made in.
//!
//! The title and the helper share a socket pair. A request is one message: the port (`u16`), two
//! zero bytes, then the backlog (`u32`), little-endian. The answer is one message: 0 or an errno
//! (`i32`), with the listening socket attached on 0. The helper also makes HTTPS GETs
//! ([`crate::host_fetch`]): a GET message carries a socket of its own, on which the answer comes,
//! and is answered on the shared pair with 0 or an errno alone.

use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::process::{Command, Stdio};
use std::sync::Mutex;

use crate::host_fetch::{self, Curl, Get};
use crate::programs::{receive, send, socket_pair};

/// The argument that makes this program the helper.
pub const HELPER: &str = "host-sockets-helper";

const REQUEST: usize = 8;

/// The title's end of the helper.
pub struct HostSockets {
    socket: Mutex<OwnedFd>,
}

impl HostSockets {
    /// Starts the helper: this program again, as [`HELPER`], on the machine's network.
    pub fn start() -> io::Result<HostSockets> {
        let [ours, theirs] = socket_pair()?;
        Command::new("/proc/self/exe")
            .arg(HELPER)
            .stdin(Stdio::from(theirs))
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .env_remove("LD_PRELOAD")
            .spawn()?;
        Ok(HostSockets::over(ours))
    }

    /// The title's end of a helper serving the other end of `socket`'s pair.
    pub fn over(socket: OwnedFd) -> HostSockets {
        HostSockets { socket: Mutex::new(socket) }
    }

    /// A TCP socket listening on the machine's 127.0.0.1:`port` (0 picks a free port), not
    /// blocking and closed on exec, and the port it is bound to.
    pub fn listen(&self, port: u16, backlog: u32) -> io::Result<(OwnedFd, u16)> {
        let mut request = [0u8; REQUEST];
        request[..2].copy_from_slice(&port.to_le_bytes());
        request[4..].copy_from_slice(&backlog.to_le_bytes());
        let socket = self.socket.lock().unwrap_or_else(|e| e.into_inner());
        send(socket.as_raw_fd(), &request, None)?;
        let mut answer = [0u8; 4];
        let (got, fds) = receive(socket.as_raw_fd(), &mut answer, 1)?;
        drop(socket);
        if got != answer.len() {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "the host sockets helper has gone"));
        }
        let errno = i32::from_le_bytes(answer);
        if errno != 0 {
            return Err(io::Error::from_raw_os_error(errno));
        }
        let Some(fd) = fds.into_iter().next() else {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "the host sockets helper sent no socket"));
        };
        let raw = fd.as_raw_fd();
        // SAFETY: plain descriptor calls on a socket this process now owns.
        let set = unsafe {
            let flags = libc::fcntl(raw, libc::F_GETFL);
            flags >= 0 && libc::fcntl(raw, libc::F_SETFL, flags | libc::O_NONBLOCK) >= 0
        };
        if !set {
            return Err(io::Error::last_os_error());
        }
        Ok((fd, local_port(raw)?))
    }

    /// Hands `get` to the helper, which makes it on the machine's network; the title's end of the
    /// request, on which [`host_fetch::receive_answer`] waits for its answer and whose closing
    /// cancels it.
    pub fn get(&self, get: &Get) -> io::Result<OwnedFd> {
        let [ours, theirs] = socket_pair()?;
        let socket = self.socket.lock().unwrap_or_else(|e| e.into_inner());
        send(socket.as_raw_fd(), &get.encode(), Some(theirs.as_raw_fd()))?;
        drop(theirs);
        let mut answer = [0u8; 4];
        let (got, _) = receive(socket.as_raw_fd(), &mut answer, 0)?;
        drop(socket);
        if got != answer.len() {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "the host sockets helper has gone"));
        }
        match i32::from_le_bytes(answer) {
            0 => Ok(ours),
            errno => Err(io::Error::from_raw_os_error(errno)),
        }
    }
}

/// The port `fd` is bound to.
pub fn local_port(fd: RawFd) -> io::Result<u16> {
    // SAFETY: zeroed `sockaddr_in` is valid; `getsockname` writes at most `len` bytes of it.
    let mut addr: libc::sockaddr_in = unsafe { std::mem::zeroed() };
    let mut len = size_of::<libc::sockaddr_in>() as libc::socklen_t;
    // SAFETY: `addr` and `len` live for the call.
    if unsafe { libc::getsockname(fd, (&raw mut addr).cast(), &mut len) } < 0 {
        return Err(io::Error::last_os_error());
    }
    if i32::from(addr.sin_family) != libc::AF_INET {
        return Err(io::Error::from_raw_os_error(libc::EAFNOSUPPORT));
    }
    Ok(u16::from_be(addr.sin_port))
}

/// The helper: answers requests on its input until the title's end closes. Called by the program
/// the title started with [`HELPER`], before anything else.
pub fn serve() -> ! {
    // Only the socket is kept.
    // SAFETY: plain descriptor calls on this process's own table.
    unsafe { libc::close_range(libc::STDERR_FILENO as u32 + 1, u32::MAX, 0) };
    serve_on(libc::STDIN_FILENO);
    std::process::exit(0)
}

/// Answers requests on `socket` until its other end closes.
pub fn serve_on(socket: RawFd) {
    serve_with(socket, &host_fetch::CURL);
}

/// [`serve_on`], making GETs with `curl`.
fn serve_with(socket: RawFd, curl: &'static Curl) {
    let mut request = vec![0u8; host_fetch::MOST_REQUEST + 1];
    loop {
        let answer = match receive(socket, &mut request, 1) {
            Ok((0, _)) => return,
            Ok((got, fds)) if Get::is_request(&request[..got]) => {
                fetch(curl, &request[..got], fds).map(|()| None)
            }
            Ok((got, _)) => match parse(&request[..got]) {
                Some((port, backlog)) => listen(port, backlog).map(Some),
                None => Err(libc::EINVAL),
            },
            Err(e) if e.kind() == io::ErrorKind::InvalidData => Err(libc::EINVAL),
            Err(_) => return,
        };
        let sent = match answer {
            Ok(fd) => send(socket, &0i32.to_le_bytes(), fd.as_ref().map(AsRawFd::as_raw_fd)),
            Err(errno) => send(socket, &errno.to_le_bytes(), None),
        };
        if sent.is_err() {
            return;
        }
    }
}

/// Starts the GET in `message` on a thread of its own, answering on the one socket attached.
fn fetch(curl: &'static Curl, message: &[u8], fds: Vec<OwnedFd>) -> Result<(), i32> {
    let (Some(get), Ok::<[OwnedFd; 1], _>([answer])) = (Get::decode(message), fds.try_into()) else {
        return Err(libc::EINVAL);
    };
    std::thread::Builder::new()
        .name("pengvin http".into())
        .spawn(move || {
            if let Some(made) = host_fetch::run(curl, &get, answer.as_raw_fd()) {
                let _ = host_fetch::send_answer(answer.as_raw_fd(), &made);
            }
        })
        .map(drop)
        .map_err(|e| e.raw_os_error().unwrap_or(libc::EAGAIN))
}

/// The port and backlog a request asks for.
fn parse(request: &[u8]) -> Option<(u16, u32)> {
    let request: &[u8; REQUEST] = request.try_into().ok()?;
    (request[2..4] == [0, 0]).then(|| {
        (
            u16::from_le_bytes([request[0], request[1]]),
            u32::from_le_bytes([request[4], request[5], request[6], request[7]]),
        )
    })
}

/// A TCP socket listening on 127.0.0.1:`port`, or an errno.
fn listen(port: u16, backlog: u32) -> Result<OwnedFd, i32> {
    let backlog = i32::try_from(backlog).map_err(|_past_int| libc::EINVAL)?;
    let errno = || io::Error::last_os_error().raw_os_error().unwrap_or(libc::EIO);
    // SAFETY: plain socket calls; the descriptor is owned at once.
    unsafe {
        let raw = libc::socket(libc::AF_INET, libc::SOCK_STREAM | libc::SOCK_CLOEXEC | libc::SOCK_NONBLOCK, 0);
        if raw < 0 {
            return Err(errno());
        }
        let fd = OwnedFd::from_raw_fd(raw);
        let on: libc::c_int = 1;
        if libc::setsockopt(raw, libc::SOL_SOCKET, libc::SO_REUSEADDR, (&raw const on).cast(), size_of::<libc::c_int>() as _) < 0 {
            return Err(errno());
        }
        let mut addr: libc::sockaddr_in = std::mem::zeroed();
        addr.sin_family = libc::AF_INET as libc::sa_family_t;
        addr.sin_port = port.to_be();
        addr.sin_addr.s_addr = u32::from(std::net::Ipv4Addr::LOCALHOST).to_be();
        if libc::bind(raw, (&raw const addr).cast(), size_of::<libc::sockaddr_in>() as _) < 0
            || libc::listen(raw, backlog) < 0
        {
            return Err(errno());
        }
        Ok(fd)
    }
}
