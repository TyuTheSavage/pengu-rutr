use std::fs::File;
use std::io::Error;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::caller::{self, Caller};
use crate::memory::Memory;
use crate::power::Docked;
use crate::scheduler::Scheduler;
use crate::setup;

const HELLO: &[u8] = b"title 1";
const UPDATE: &[u8] = b"update 1";
const DOCKED: &[u8] = b"docked";
const LARGEST_UPDATE: u64 = 16 << 20;
const AGAIN: &str = "again";
const UPDATED: &str = "updated";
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
        message.msg_controllen = unsafe { libc::CMSG_SPACE(4) } as _;
        unsafe {
            let header = libc::CMSG_FIRSTHDR(&message);
            (*header).cmsg_level = libc::SOL_SOCKET;
            (*header).cmsg_type = libc::SCM_RIGHTS;
            (*header).cmsg_len = libc::CMSG_LEN(4) as _;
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

fn take(client: &OwnedFd) -> Option<(Vec<u8>, Option<OwnedFd>)> {
    let mut bytes = vec![0; 256];
    let mut space = [0u64; 3];
    let mut iov = libc::iovec { iov_base: bytes.as_mut_ptr().cast(), iov_len: bytes.len() };
    let mut message: libc::msghdr = unsafe { std::mem::zeroed() };
    message.msg_iov = &mut iov;
    message.msg_iovlen = 1;
    message.msg_control = space.as_mut_ptr().cast();
    message.msg_controllen = unsafe { libc::CMSG_LEN(4) } as _;
    let got = unsafe { libc::recvmsg(client.as_raw_fd(), &mut message, libc::MSG_DONTWAIT | libc::MSG_CMSG_CLOEXEC) };
    bytes.truncate(usize::try_from(got).ok()?);
    let file = unsafe {
        let header = libc::CMSG_FIRSTHDR(&message);
        (!header.is_null() && (*header).cmsg_level == libc::SOL_SOCKET && (*header).cmsg_type == libc::SCM_RIGHTS)
            .then(|| OwnedFd::from_raw_fd(libc::CMSG_DATA(header).cast::<i32>().read_unaligned()))
    };
    Some((bytes, file))
}

fn unchanging(file: OwnedFd) -> Option<Vec<u8>> {
    let sealed = libc::F_SEAL_WRITE | libc::F_SEAL_SHRINK;
    let seals = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
    if seals < 0 || seals & sealed != sealed {
        return None;
    }
    let file = File::from(file);
    let size = file.metadata().ok().map(|file| file.len()).filter(|&size| size <= LARGEST_UPDATE)?;
    let mut bytes = vec![0; size as usize];
    file.read_exact_at(&mut bytes, 0).ok()?;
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

enum Asked {
    Title(Caller),
    Update(Vec<u8>),
}

fn asked(client: &OwnedFd) -> Result<Asked, String> {
    let title = Caller::of(client).ok_or("the title could not be told apart")?;
    if !title.is_the_launcher().map_err(|error| format!("the title could not be told apart: {error}"))? {
        hear(client);
        return Err("it was not turned on in this PengVIn".into());
    }
    let heard = wait(&[client.as_raw_fd()], PATIENCE_MS)[0].then(|| take(client)).flatten();
    match heard {
        Some((said, _)) if said == HELLO => {}
        Some((said, Some(file))) if said == UPDATE => return unchanging(file).map(Asked::Update).ok_or_else(|| "the new version could still change".into()),
        _ => return Err("another version of PengVIn asked".into()),
    }
    let status = std::fs::read_to_string(format!("/proc/{}/status", title.pid)).map_err(|error| error.to_string())?;
    let numbers = status.lines().find_map(|line| line.strip_prefix("NSpid:")).map_or(1, |numbers| numbers.split_whitespace().count());
    if numbers > 1 {
        return Err("the title runs in a container that numbers its own threads".into());
    }
    if limited(title.pid) {
        return Err("the title runs in a group with a CPU limit".into());
    }
    if wait(&[title.process.as_raw_fd()], 0)[0] {
        return Err("the title closed".into());
    }
    Ok(Asked::Title(title))
}

fn play(client: &OwnedFd, title: &Caller) {
    let mut memory = Memory::keep(title.pid);
    let mut follow = move || memory.iter_mut().for_each(Memory::follow);
    let scheduler = Scheduler::start(title.pid);
    let mut docked = Docked::here();
    if let Err(error) = caller::give_up_root() {
        return say(client, &format!("off it could not give up its privileges: {error}"), None);
    }
    let why = match &scheduler {
        Ok(scheduler) => {
            say(client, "on", Some(&scheduler.hints));
            let mut ended = None;
            hold(client, title, &mut docked, || {
                follow();
                ended = scheduler.ended();
                ended.is_some()
            });
            match ended {
                None => return,
                Some(ending) if ending.again => return say(client, AGAIN, None),
                Some(ending) => format!("the scheduler stopped: {}", ending.why),
            }
        }
        Err(why) => why.clone(),
    };
    eprintln!("{why}");
    say(client, &format!("off {}", why.lines().next().unwrap_or_default()), None);
    hold(client, title, &mut docked, || {
        follow();
        false
    });
}

fn hold(client: &OwnedFd, title: &Caller, docked: &mut Option<Docked>, mut over: impl FnMut() -> bool) {
    while !STOPPED.load(Ordering::Relaxed) && !over() {
        match docked.as_mut().and_then(Docked::follow) {
            Some(Ok(watts)) => say(client, &format!("docked {watts}"), None),
            Some(Err(why)) => {
                eprintln!("{why}");
                say(client, &format!("undocked {why}"), None);
            }
            None => {}
        }
        let ready = wait(&[client.as_raw_fd(), title.process.as_raw_fd(), LISTENER], PATIENCE_MS);
        if ready[1] {
            return;
        }
        if ready[0] {
            match (hear(client), docked.as_mut()) {
                (Some(heard), Some(docked)) if heard == DOCKED => docked.ask(),
                (Some(heard), _) if !heard.is_empty() => {}
                _ => return,
            }
        }
        if ready[2] && let Some(other) = accept() {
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
    while !STOPPED.load(Ordering::Relaxed) && wait(&[LISTENER], PATIENCE_MS)[0] {
        let Some(client) = accept() else { continue };
        let done = asked(&client).and_then(|asked| match asked {
            Asked::Title(title) => {
                play(&client, &title);
                Ok(())
            }
            Asked::Update(program) => setup::update(&program).inspect(|()| say(&client, UPDATED, None)),
        });
        match done {
            Ok(()) => break,
            Err(why) => say(&client, &format!("off {why}"), None),
        }
    }
    Ok(())
}
