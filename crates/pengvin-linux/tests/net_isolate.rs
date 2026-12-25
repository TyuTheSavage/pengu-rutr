//! Uses `harness = false` so the process stays strictly single-threaded before calling
//! `unshare(CLONE_NEWUSER | CLONE_NEWNET)` (just like `apps/pengvin/src/main.rs`).

use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

use pengvin_linux::host_sockets::{self, HostSockets};
use pengvin_linux::net::{
    NetworkIsolation, is_isolated, is_loopback_only, isolate_loopback_only, loopback_is_up,
};

fn main() {
    if std::env::args().nth(1).as_deref() == Some(host_sockets::HELPER) {
        host_sockets::serve();
    }
    let was_isolated = is_loopback_only().expect("is_loopback_only before isolate");
    // Made before the cut, so they stay on the machine's network.
    let host = HostSockets::start().expect("start the host sockets helper");
    // SAFETY: a plain socket call; the descriptor is owned at once.
    let on_host = unsafe {
        OwnedFd::from_raw_fd(libc::socket(libc::AF_INET, libc::SOCK_STREAM | libc::SOCK_CLOEXEC, 0))
    };
    let mode = isolate_loopback_only().expect("isolate in a single-threaded process");
    assert!(is_isolated().expect("is_isolated after isolate"));
    if mode == NetworkIsolation::SocketsRefused {
        let refused = |made: std::io::Result<()>| assert_eq!(made.unwrap_err().raw_os_error(), Some(libc::ENETDOWN));
        refused(UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).map(|_| ()));
        refused(TcpListener::bind((Ipv6Addr::LOCALHOST, 0)).map(|_| ()));
        std::os::unix::net::UnixDatagram::unbound().expect("local sockets stay");
        assert_eq!(isolate_loopback_only(), Ok(NetworkIsolation::AlreadyIsolated));
        host.listen(0, 4).expect("listen on the machine's loopback");
        return;
    }
    let expected = if was_isolated { NetworkIsolation::AlreadyIsolated } else { NetworkIsolation::EnteredNamespace };
    assert_eq!(mode, expected);

    assert!(is_loopback_only().expect("is_loopback_only after isolate"));
    assert!(loopback_is_up().expect("loopback_is_up after isolate"));
    assert_eq!(
        isolate_loopback_only().expect("idempotent second isolate"),
        NetworkIsolation::AlreadyIsolated
    );

    let listener = TcpListener::bind((Ipv4Addr::UNSPECIFIED, 0)).expect("bind 0.0.0.0:0");
    let port = listener.local_addr().expect("local_addr").port();
    let client = TcpStream::connect((Ipv4Addr::LOCALHOST, port)).expect("connect 127.0.0.1");
    let (_accepted, peer) = listener.accept().expect("accept");
    assert_eq!(peer.ip(), Ipv4Addr::LOCALHOST);
    drop(client);

    let udp = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).expect("bind udp");
    assert_eq!(udp.send_to(b"ok", (Ipv4Addr::LOCALHOST, 9)).expect("lo udp"), 2);
    assert_eq!(
        udp.send_to(b"no", SocketAddr::from(([8, 8, 8, 8], 53)))
            .unwrap_err()
            .raw_os_error(),
        Some(libc::ENETUNREACH),
        "external UDP must fail with ENETUNREACH from the kernel"
    );
    assert_eq!(
        TcpStream::connect(SocketAddr::from(([93, 184, 216, 34], 80)))
            .unwrap_err()
            .raw_os_error(),
        Some(libc::ENETUNREACH),
        "external TCP must fail with ENETUNREACH from the kernel"
    );
    assert_eq!(
        TcpListener::bind(SocketAddr::from(([192, 0, 2, 1], 0)))
            .unwrap_err()
            .raw_os_error(),
        Some(libc::EADDRNOTAVAIL),
        "non-local bind must fail with EADDRNOTAVAIL from the kernel"
    );

    // A listener from the helper is on the machine's loopback: a socket made before the cut
    // reaches it, one made inside the title's network does not.
    let (fd, port) = host.listen(0, 4).expect("listen on the machine's loopback");
    let listener = TcpListener::from(fd);
    assert_eq!(listener.local_addr().expect("local_addr").port(), port);
    if !was_isolated {
        assert_eq!(
            TcpStream::connect((Ipv4Addr::LOCALHOST, port)).unwrap_err().raw_os_error(),
            Some(libc::ECONNREFUSED),
            "the title's own loopback must not reach the machine's"
        );
    }
    let addr = libc::sockaddr_in {
        sin_family: libc::AF_INET as libc::sa_family_t,
        sin_port: port.to_be(),
        sin_addr: libc::in_addr { s_addr: u32::from(Ipv4Addr::LOCALHOST).to_be() },
        sin_zero: [0; 8],
    };
    // SAFETY: `addr` is a whole `sockaddr_in` for the call.
    let connected = unsafe {
        libc::connect(on_host.as_raw_fd(), (&raw const addr).cast(), size_of::<libc::sockaddr_in>() as _)
    };
    assert_eq!(connected, 0, "connect from the machine's network: {}", std::io::Error::last_os_error());
    listener.set_nonblocking(false).expect("blocking accept");
    let (_accepted, peer) = listener.accept().expect("accept from the machine's network");
    assert_eq!(peer.ip(), Ipv4Addr::LOCALHOST);
}
