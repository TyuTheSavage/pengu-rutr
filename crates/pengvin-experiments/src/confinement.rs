use anyhow::{Context, Result, ensure};
use linux_raw_sys::landlock::*;
use std::{
    fs::File,
    io,
    os::{
        fd::{AsRawFd, FromRawFd, OwnedFd},
        unix::fs::OpenOptionsExt,
    },
    path::Path,
};

fn checked(value: libc::c_long) -> io::Result<i32> {
    if value < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(value as i32)
    }
}

fn allow(rules: &OwnedFd, path: &Path, access: u32) -> Result<()> {
    let file = File::options()
        .read(true)
        .custom_flags(libc::O_PATH)
        .open(path)?;
    let rule = landlock_path_beneath_attr {
        allowed_access: access as u64,
        parent_fd: file.as_raw_fd(),
    };
    checked(unsafe {
        libc::syscall(
            libc::SYS_landlock_add_rule,
            rules.as_raw_fd(),
            landlock_rule_type::LANDLOCK_RULE_PATH_BENEATH as u32,
            &rule,
            0,
        )
    })?;
    Ok(())
}

pub fn restrict(root: &Path) -> Result<()> {
    let read = LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_READ_DIR;
    let write = LANDLOCK_ACCESS_FS_WRITE_FILE
        | LANDLOCK_ACCESS_FS_MAKE_REG
        | LANDLOCK_ACCESS_FS_MAKE_DIR
        | LANDLOCK_ACCESS_FS_REMOVE_FILE
        | LANDLOCK_ACCESS_FS_TRUNCATE;
    let handled = (read
        | write
        | LANDLOCK_ACCESS_FS_EXECUTE
        | LANDLOCK_ACCESS_FS_MAKE_SYM
        | LANDLOCK_ACCESS_FS_MAKE_SOCK
        | LANDLOCK_ACCESS_FS_MAKE_BLOCK
        | LANDLOCK_ACCESS_FS_MAKE_CHAR
        | LANDLOCK_ACCESS_FS_MAKE_FIFO
        | LANDLOCK_ACCESS_FS_REMOVE_DIR
        | LANDLOCK_ACCESS_FS_REFER) as u64;
    let fd = checked(unsafe {
        libc::syscall(
            libc::SYS_landlock_create_ruleset,
            &handled,
            size_of_val(&handled),
            0,
        )
    })
    .context("The experiments host requires Landlock ABI 3 or later.")?;
    let rules = unsafe { OwnedFd::from_raw_fd(fd) };
    let signing = crate::signing::identity();
    let signing = signing.canonicalize().unwrap_or(signing);
    for path in [
        "/etc",
        "/usr",
        "/proc",
        "/sys",
        "/nix/store",
        "/run/systemd/resolve",
    ]
    .map(Path::new)
    .into_iter()
    .chain([root])
    {
        if !path.exists() {
            continue;
        }
        let dir = path.canonicalize()?;
        ensure!(
            !signing.starts_with(&dir),
            "The signing key must be outside the host directories."
        );
        allow(&rules, &dir, if path == root { read | write } else { read })?;
    }
    for path in ["/dev/urandom", "/dev/random"] {
        allow(&rules, Path::new(path), LANDLOCK_ACCESS_FS_READ_FILE)?;
    }
    checked(unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) } as libc::c_long)?;
    checked(unsafe { libc::syscall(libc::SYS_landlock_restrict_self, rules.as_raw_fd(), 0) })?;
    Ok(())
}
