use std::fs::{self, Metadata};
use std::io::{Error, ErrorKind, Result};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

const LAUNCHERS: &str = "/etc/pengvin-priority";
const LAUNCHER: &str = "pengvin";
const NOBODY: u32 = 65534;
const SAME: u32 = u32::MAX;

pub struct Caller {
    pub pid: u32,
    pub process: OwnedFd,
    user: u32,
    group: u32,
}

fn option<T>(client: &OwnedFd, name: i32, mut value: T) -> Option<T> {
    let mut size = size_of::<T>() as libc::socklen_t;
    let asked = unsafe { libc::getsockopt(client.as_raw_fd(), libc::SOL_SOCKET, name, (&raw mut value).cast(), &mut size) };
    (asked == 0 && size as usize == size_of::<T>()).then_some(value)
}

fn became(done: i32) -> Result<()> {
    if done == 0 { Ok(()) } else { Err(Error::last_os_error()) }
}

fn effective(user: u32) -> Result<()> {
    became(unsafe { libc::setresuid(SAME, user, SAME) })
}

fn effective_group(group: u32) -> Result<()> {
    became(unsafe { libc::setresgid(SAME, group, SAME) })
}

pub fn give_up_root() -> Result<()> {
    became(unsafe { libc::setgroups(0, std::ptr::null()) })?;
    became(unsafe { libc::setresgid(NOBODY, NOBODY, NOBODY) })?;
    became(unsafe { libc::setresuid(NOBODY, NOBODY, NOBODY) })
}

fn file(path: &Path) -> Option<(u64, u64)> {
    fs::metadata(path).ok().filter(Metadata::is_file).map(|file| (file.dev(), file.ino()))
}

fn list(user: u32) -> PathBuf {
    Path::new(LAUNCHERS).join(user.to_string())
}

fn known(user: u32) -> Vec<PathBuf> {
    fs::read_to_string(list(user)).unwrap_or_default().lines().map(PathBuf::from).collect()
}

fn has(path: &Path, launcher: (u64, u64)) -> bool {
    file(path) == Some(launcher)
        || fs::read_dir(path).into_iter().flatten().flatten().any(|version| file(&version.path().join(LAUNCHER)) == Some(launcher))
}

impl Caller {
    pub fn of(client: &OwnedFd) -> Option<Self> {
        let who = option(client, libc::SO_PEERCRED, libc::ucred { pid: 0, uid: SAME, gid: SAME })?;
        let process: RawFd = option(client, libc::SO_PEERPIDFD, -1)?;
        let process = unsafe { OwnedFd::from_raw_fd(process) };
        (who.pid > 0).then_some(Self { pid: who.pid as u32, process, user: who.uid, group: who.gid })
    }

    pub fn is_the_launcher(&self) -> Result<bool> {
        let known = known(self.user);
        effective_group(self.group)?;
        effective(self.user)?;
        let runs = file(Path::new(&format!("/proc/{}/exe", self.pid)));
        let is = runs.is_some_and(|runs| known.iter().any(|path| has(path, runs)));
        effective(0)?;
        effective_group(0)?;
        Ok(is)
    }
}

pub fn with(user: u32, launcher: &Path) -> std::result::Result<(PathBuf, String), String> {
    let named = launcher.to_str().filter(|path| launcher.is_absolute() && !path.contains('\n')).ok_or("the launcher was not said")?;
    let mut all = known(user);
    all.retain(|path| path != launcher && !path.try_exists().is_ok_and(|exists| !exists));
    let earlier = all.iter().filter_map(|path| path.to_str());
    Ok((list(user), earlier.chain([named]).flat_map(|path| [path, "\n"]).collect()))
}

pub fn forget(user: u32) -> Result<()> {
    match fs::remove_file(list(user)) {
        Err(error) if error.kind() != ErrorKind::NotFound => return Err(error),
        _ => {}
    }
    let _ = fs::remove_dir(LAUNCHERS);
    Ok(())
}
