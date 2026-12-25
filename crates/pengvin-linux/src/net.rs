
use std::collections::BTreeMap;
use std::ffi::CStr;
use std::io;
use std::os::fd::AsFd;
use std::ptr::null_mut;

use crate::sys;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Interface {
    pub name: String,
    pub flags: u32,
}

impl Interface {
    pub fn is_loopback(&self) -> bool {
        self.flags & (libc::IFF_LOOPBACK as u32) != 0
    }

    pub fn is_up(&self) -> bool {
        self.flags & (libc::IFF_UP as u32) != 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NetworkIsolation {
    AlreadyIsolated,
    EnteredNamespace,
    SocketsRefused,
}

pub fn interfaces() -> Result<Vec<Interface>, String> {
    let mut head: *mut libc::ifaddrs = null_mut();
    // SAFETY: `getifaddrs` writes the head of a linked list freed below with `freeifaddrs`.
    if unsafe { libc::getifaddrs(&mut head) } != 0 {
        return Err(format!("getifaddrs failed: {}", io::Error::last_os_error()));
    }
    struct Guard(*mut libc::ifaddrs);
    impl Drop for Guard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` came from `getifaddrs`.
                unsafe { libc::freeifaddrs(self.0) };
            }
        }
    }
    let _guard = Guard(head);

    let mut by_name: BTreeMap<String, u32> = BTreeMap::new();
    let mut cur = head;
    while !cur.is_null() {
        // SAFETY: `cur` is a valid node in the `getifaddrs` list until `_guard` drops.
        let entry = unsafe { &*cur };
        if !entry.ifa_name.is_null() {
            // SAFETY: kernel-provided NUL-terminated interface name.
            let name = unsafe { CStr::from_ptr(entry.ifa_name) }
                .to_string_lossy()
                .into_owned();
            by_name
                .entry(name)
                .and_modify(|flags| *flags |= entry.ifa_flags)
                .or_insert(entry.ifa_flags);
        }
        cur = entry.ifa_next;
    }

    Ok(by_name
        .into_iter()
        .map(|(name, flags)| Interface { name, flags })
        .collect())
}

fn interfaces_are_loopback_only(ifaces: &[Interface]) -> bool {
    !ifaces.is_empty() && ifaces.iter().all(Interface::is_loopback)
}

fn loopback_interface_is_up(ifaces: &[Interface]) -> bool {
    ifaces
        .iter()
        .any(|iface| iface.is_loopback() && iface.is_up())
}

pub fn is_loopback_only() -> Result<bool, String> {
    Ok(interfaces_are_loopback_only(&interfaces()?))
}

pub fn is_isolated() -> Result<bool, String> {
    Ok(sys::ip_sockets_refused() || is_loopback_only()?)
}

pub fn loopback_is_up() -> Result<bool, String> {
    Ok(loopback_interface_is_up(&interfaces()?))
}

pub fn bring_loopback_up() -> Result<(), String> {
    if loopback_is_up()? {
        return Ok(());
    }

    let socket = std::net::UdpSocket::bind("0.0.0.0:0")
        .or_else(|_| std::net::UdpSocket::bind("[::]:0"))
        .map_err(|e| format!("cannot open control socket to bring lo up: {e}"))?;
    let flags = sys::interface_flags(socket.as_fd(), "lo")
        .map_err(|e| format!("SIOCGIFFLAGS on lo failed: {e}"))?;
    if flags & libc::IFF_UP == 0 {
        sys::set_interface_flags(socket.as_fd(), "lo", flags | libc::IFF_UP)
            .map_err(|e| format!("SIOCSIFFLAGS(IFF_UP) on lo failed: {e}"))?;
    }
    Ok(())
}

pub fn isolate_loopback_only() -> Result<NetworkIsolation, String> {
    if sys::ip_sockets_refused() {
        return Ok(NetworkIsolation::AlreadyIsolated);
    }
    let ifaces = interfaces()?;
    if interfaces_are_loopback_only(&ifaces) {
        if !loopback_interface_is_up(&ifaces) {
            bring_loopback_up()?;
        }
        verify_isolated()?;
        return Ok(NetworkIsolation::AlreadyIsolated);
    }

    let threads = std::fs::read_dir("/proc/self/task")
        .map_err(|err| format!("reading /proc/self/task failed: {err}"))?
        .count();
    if threads != 1 {
        return Err(format!("the network can only be cut before other threads start, and {threads} run"));
    }
    let namespace_usable =
        sys::succeeds_in_child(|| enter_namespace().is_ok()).map_err(|err| format!("trying a network namespace failed: {err}"))?;
    if namespace_usable {
        enter_namespace()?;
        return Ok(NetworkIsolation::EnteredNamespace);
    }
    sys::refuse_ip_sockets().map_err(|err| format!("refusing network sockets failed: {err}"))?;
    if !sys::ip_sockets_refused() {
        return Err("network sockets still open after being refused".into());
    }
    Ok(NetworkIsolation::SocketsRefused)
}

fn enter_namespace() -> Result<(), String> {
    let euid = sys::euid();
    let egid = sys::egid();

    sys::unshare_user_net().map_err(|err| format!("unshare(CLONE_NEWUSER | CLONE_NEWNET) failed: {err}"))?;

    // Kernel requires writing "deny" to setgroups before unprivileged gid_map updates.
    if let Err(err) = std::fs::write("/proc/self/setgroups", "deny\n")
        && err.kind() != io::ErrorKind::NotFound
    {
        return Err(format!("writing /proc/self/setgroups failed: {err}"));
    }
    std::fs::write("/proc/self/uid_map", format!("{euid} {euid} 1\n"))
        .map_err(|err| format!("writing /proc/self/uid_map failed: {err}"))?;
    std::fs::write("/proc/self/gid_map", format!("{egid} {egid} 1\n"))
        .map_err(|err| format!("writing /proc/self/gid_map failed: {err}"))?;

    bring_loopback_up()?;
    verify_isolated()
}

fn verify_isolated() -> Result<(), String> {
    let ifaces = interfaces()?;
    if !interfaces_are_loopback_only(&ifaces) {
        let non_lo: Vec<&str> = ifaces
            .iter()
            .filter(|i| !i.is_loopback())
            .map(|i| i.name.as_str())
            .collect();
        return Err(format!(
            "network namespace still exposes non-loopback interfaces: {}",
            non_lo.join(", ")
        ));
    }
    if !loopback_interface_is_up(&ifaces) {
        return Err("loopback interface lo is still down after isolation".into());
    }
    Ok(())
}
