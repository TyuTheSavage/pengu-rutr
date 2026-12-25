use std::io::Error;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::memory::Memory;
use crate::scheduler::Scheduler;

const HELLO: &[u8] = b"title 1";
const LISTENER: RawFd = 3;
const PATIENCE_MS: i32 = 1000;

static STOPPED: AtomicBool = AtomicBool::new(false);

extern "C" fn stopped(_: i32) {
    STOPPED.store(true, Ordering::Relaxed);
}

fn say(client: &OwnedFd, text: &str, hints: Option<&OwnedFd>) {
    let mut space = [0u64; 4];
    let mut iov = libc::iovec { iov_base: text.as_ptr().cast_mut().cast(), iov_len: text.len() };
    let mut message: libc::msghdr = unsafe { std::mem::zeroed() };
    message.msg_iov = &mut iov;
    message.msg_iovlen = 1;
    if let Some(hints) = hints {
        message.msg_control = space.as_mut_ptr().cast();
        message.msg_controllen = unsafe { libc::CMSG_SPACE(4) } as usize;
        unsafe {
            let header = libc::CMSG_FIRSTHDR(&message);
            (*header).cmsg_level = libc::SOL_SOCKET;
            (*header).cmsg_type = libc::SCM_RIGHTS;
            (*header).cmsg_len = libc::CMSG_LEN(4) as usize;
            libc::CMSG_DATA(header).cast::<i32>().write_unaligned(hints.as_raw_fd());
        }
    }
    unsafe { libc::sendmsg(client.as_raw_fd(), &message, libc::MSG_NOSIGNAL) };
}

fn wait(fds: &[RawFd], ms: i32) -> Vec<bool> {
    let mut polls: Vec<libc::pollfd> = fds.iter().map(|&fd| libc::pollfd { fd, events: libc::POLLIN, revents: 0 }).collect();
    let ready = unsafe { libc::poll(polls.as_mut_ptr(), polls.len() as libc::nfds_t, ms) };
    polls.iter().map(|poll| ready > 0 && poll.revents != 0).collect()
}

fn hear(client: &OwnedFd) -> Option<Vec<u8>> {
    let mut bytes = vec![0; 256];
    let got = unsafe { libc::recv(client.as_raw_fd(), bytes.as_mut_ptr().cast(), bytes.len(), libc::MSG_DONTWAIT) };
    bytes.truncate(usize::try_from(got).ok()?);
    Some(bytes)
}

fn accept() -> Option<OwnedFd> {
    let client = unsafe { libc::accept4(LISTENER, std::ptr::null_mut(), std::ptr::null_mut(), libc::SOCK_CLOEXEC) };
    (client >= 0).then(|| unsafe { OwnedFd::from_raw_fd(client) })
}

fn limited(title: u32) -> bool {
    let groups = std::fs::read_to_string(format!("/proc/{title}/cgroup")).unwrap_or_default();
    let group = groups.lines().find_map(|line| line.strip_prefix("0::/")).unwrap_or_default();
    Path::new("/sys/fs/cgroup").join(group).ancestors().take_while(|folder| folder.starts_with("/sys/fs/cgroup")).any(|folder| {
        let says = |file: &str, limit: fn(&str) -> bool| std::fs::read_to_string(folder.join(file)).is_ok_and(|text| limit(text.trim()));
        says("cpu.max", |quota| !quota.starts_with("max")) || says("cpu.idle", |idle| idle == "1")
    })
}

fn title(client: &OwnedFd) -> Result<u32, String> {
    let mut who = libc::ucred { pid: 0, uid: 0, gid: 0 };
    let mut size = size_of::<libc::ucred>() as libc::socklen_t;
    let asked = unsafe { libc::getsockopt(client.as_raw_fd(), libc::SOL_SOCKET, libc::SO_PEERCRED, (&raw mut who).cast(), &mut size) };
    if asked != 0 || who.pid <= 0 {
        return Err("the title could not be told apart".into());
    }
    if !wait(&[client.as_raw_fd()], PATIENCE_MS)[0] || hear(client).as_deref() != Some(HELLO) {
        return Err("another version of PengVIn asked".into());
    }
    let status = std::fs::read_to_string(format!("/proc/{}/status", who.pid)).map_err(|error| error.to_string())?;
    let numbers = status.lines().find_map(|line| line.strip_prefix("NSpid:")).map_or(1, |numbers| numbers.split_whitespace().count());
    if numbers > 1 {
        return Err("the title runs in a container that numbers its own threads".into());
    }
    if limited(who.pid as u32) {
        return Err("the title runs in a group with a CPU limit".into());
    }
    Ok(who.pid as u32)
}

fn play(client: &OwnedFd) {
    let title = match title(client) {
        Ok(title) => title,
        Err(why) => return say(client, &format!("off {why}"), None),
    };
    let mut memory = Memory::keep(title);
    let mut follow = move || memory.iter_mut().for_each(Memory::follow);
    let mut scheduler = match Scheduler::start(title) {
        Ok(scheduler) => scheduler,
        Err(why) => {
            eprintln!("{why}");
            say(client, &format!("off {}", why.lines().next().unwrap_or_default()), None);
            hold(client, || {
                follow();
                false
            });
            return;
        }
    };
    say(client, "on", Some(&scheduler.hints));
    loop {
        let mut ended = None;
        hold(client, || {
            follow();
            ended = scheduler.ended();
            ended.is_some()
        });
        let Some(ending) = ended else { return };
        eprintln!("the scheduler stopped: {}", ending.why);
        if ending.again && let Ok(next) = Scheduler::start(title) {
            scheduler = next;
            say(client, "on", Some(&scheduler.hints));
            continue;
        }
        say(client, &format!("off {}", ending.why), None);
        hold(client, || {
            follow();
            false
        });
        return;
    }
}

fn hold(client: &OwnedFd, mut over: impl FnMut() -> bool) {
    while !STOPPED.load(Ordering::Relaxed) && !over() {
        let ready = wait(&[client.as_raw_fd(), LISTENER], PATIENCE_MS);
        if ready[0] && hear(client).is_none_or(|heard| heard.is_empty()) {
            return;
        }
        if ready[1] && let Some(other) = accept() {
            if wait(&[other.as_raw_fd()], PATIENCE_MS)[0] {
                hear(&other);
            }
            say(&other, "off another title is open", None);
        }
    }
}

pub fn serve() -> Result<(), String> {
    for signal in [libc::SIGTERM, libc::SIGINT] {
        if unsafe { libc::signal(signal, stopped as *const () as libc::sighandler_t) } == libc::SIG_ERR {
            return Err(Error::last_os_error().to_string());
        }
    }
    if wait(&[LISTENER], PATIENCE_MS)[0] && let Some(client) = accept() {
        play(&client);
    }
    Ok(())
}
