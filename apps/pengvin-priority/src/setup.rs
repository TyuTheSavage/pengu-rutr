use std::fs;
use std::io::{Error, ErrorKind};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::{Command, Stdio};

use crate::caller;
use crate::scheduler::Scheduler;
use crate::signed;

const PROGRAM: &str = "/usr/local/libexec/pengvin-priority";
const SOCKET: &str = "/etc/systemd/system/pengvin-priority@.socket";
const SERVICE: &str = "/etc/systemd/system/pengvin-priority@.service";
const WANTED: &str = "/etc/systemd/system/sockets.target.wants";
const ALLOWED: &str = "CAP_BPF CAP_PERFMON CAP_SYS_ADMIN CAP_DAC_OVERRIDE CAP_SETUID CAP_SETGID";

const SOCKET_UNIT: &str = "[Unit]\n\
     Description=CPU priority for the PengVIn title of user %i\n\n\
     [Socket]\n\
     ListenSequentialPacket=/run/pengvin-priority/%i.sock\n\
     SocketUser=%i\n\
     SocketMode=0600\n\
     RemoveOnStop=yes\n\n\
     [Install]\n\
     WantedBy=sockets.target\n";

fn service() -> String {
    format!(
        "[Unit]\n\
         Description=CPU priority for the PengVIn title of user %i\n\
         Requires=pengvin-priority@%i.socket\n\n\
         [Service]\n\
         ExecStart={PROGRAM} serve\n\
         ExecStopPost={PROGRAM} closed\n\
         RuntimeDirectory=pengvin-priority-%i\n\
         CapabilityBoundingSet={ALLOWED}\n\
         NoNewPrivileges=yes\n\
         OOMScoreAdjust=-900\n\
         ProtectSystem=strict\n\
         ReadWritePaths=/sys/fs/cgroup /usr/local/libexec /etc/systemd/system\n\
         ProtectHome=read-only\n\
         PrivateTmp=yes\n\
         PrivateDevices=yes\n\
         PrivateNetwork=yes\n\
         RestrictAddressFamilies=AF_UNIX\n\
         RestrictNamespaces=yes\n\
         LockPersonality=yes\n\
         MemoryDenyWriteExecute=yes\n\
         MemoryMax=256M\n"
    )
}

fn unit(user: u32, kind: &str) -> String {
    format!("pengvin-priority@{user}.{kind}")
}

fn systemctl(arguments: &[&str]) -> Result<(), String> {
    run(Command::new("systemctl").args(arguments))
}

fn run(command: &mut Command) -> Result<(), String> {
    let output = command.stdin(Stdio::null()).output().map_err(|error| format!("{}: {error}", command.get_program().display()))?;
    if output.status.success() {
        return Ok(());
    }
    Err(String::from_utf8_lossy(&output.stderr).trim().to_owned())
}

fn place(path: &Path, bytes: &[u8], mode: u32) -> Result<(), String> {
    let fresh = path.with_extension(format!("{}.new", std::process::id()));
    let written = path
        .parent()
        .map_or(Ok(()), fs::create_dir_all)
        .and_then(|()| fs::write(&fresh, bytes))
        .and_then(|()| fs::set_permissions(&fresh, fs::Permissions::from_mode(mode)))
        .and_then(|()| fs::rename(&fresh, path));
    written.map_err(|error| {
        let _ = fs::remove_file(&fresh);
        format!("{}: {error}", path.display())
    })
}

fn others(user: u32) -> bool {
    let own = unit(user, "socket");
    fs::read_dir(WANTED)
        .into_iter()
        .flatten()
        .flatten()
        .any(|entry| entry.file_name().to_str().is_some_and(|name| name.starts_with("pengvin-priority@") && name != own))
}

fn clear(user: u32) -> Result<(), String> {
    caller::forget(user).map_err(|error| error.to_string())?;
    if others(user) {
        return Ok(());
    }
    for path in [SOCKET, SERVICE, PROGRAM] {
        match fs::remove_file(path) {
            Err(error) if error.kind() != ErrorKind::NotFound => return Err(format!("{path}: {error}")),
            _ => {}
        }
    }
    systemctl(&["daemon-reload"])
}

fn works() -> Result<(), String> {
    match Scheduler::start(std::process::id()) {
        Err(why) if why != "busy" => Err(why),
        _ => Ok(()),
    }
}

fn own() -> Result<Vec<u8>, String> {
    fs::read("/proc/self/exe").map_err(|error| error.to_string())
}

fn describe() -> Result<(), String> {
    place(Path::new(SOCKET), SOCKET_UNIT.as_bytes(), 0o644)?;
    place(Path::new(SERVICE), service().as_bytes(), 0o644)?;
    if let Some(restore) = ["/usr/sbin/restorecon", "/sbin/restorecon"].iter().find(|path| Path::new(path).exists()) {
        let _ = Command::new(restore).args([PROGRAM, SOCKET, SERVICE]).status();
    }
    systemctl(&["daemon-reload"])
}

pub fn settle() -> Result<(), String> {
    works()?;
    describe()
}

pub fn install(user: u32, launcher: &Path) -> Result<(), String> {
    if user == 0 {
        return Err("PengVIn runs as your own user, not as root".into());
    }
    unsafe { libc::umask(0o022) };
    let (list, launchers) = caller::with(user, launcher)?;
    works()?;
    let own = own()?;
    let done = place(Path::new(PROGRAM), &own, 0o755)
        .and_then(|()| place(&list, launchers.as_bytes(), 0o644))
        .and_then(|()| describe())
        .and_then(|()| systemctl(&["enable", "--now", &unit(user, "socket")]));
    if done.is_err() {
        let _ = systemctl(&["disable", "--now", &unit(user, "socket")]);
        let _ = clear(user);
    }
    done
}

pub fn update(program: &[u8]) -> Result<(), String> {
    let release = signed::release(program).ok_or("the new version is not signed by PengVIn")?;
    if release <= signed::RELEASE {
        return Err(format!("release {release} is not newer than {}", signed::RELEASE));
    }
    let own = own()?;
    place(Path::new(PROGRAM), program, 0o755)?;
    let settled = run(Command::new(PROGRAM).arg("settle"));
    if settled.is_err() {
        place(Path::new(PROGRAM), &own, 0o755)?;
        describe()?;
    }
    settled
}

pub fn remove(user: u32) -> Result<(), String> {
    let _ = systemctl(&["stop", &unit(user, "service")]);
    if Path::new(SOCKET).exists() {
        systemctl(&["disable", "--now", &unit(user, "socket")])?;
    }
    clear(user)
}

pub fn user(argument: Option<String>) -> Result<u32, String> {
    let asked = std::env::var("PKEXEC_UID").or_else(|_| std::env::var("SUDO_UID")).ok().or(argument);
    if unsafe { libc::geteuid() } != 0 {
        return Err(Error::from_raw_os_error(libc::EPERM).to_string());
    }
    asked.and_then(|user| user.parse().ok()).ok_or_else(|| "whose title it is was not said".into())
}
