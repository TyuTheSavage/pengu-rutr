use anyhow::Result;
use std::{
    io::{Seek, Write},
    os::fd::AsRawFd,
};
use tokio::process::Command;

pub fn install(cmd: &mut Command, benchmark: bool) -> Result<()> {
    use libc::{
        BPF_ABS, BPF_JEQ, BPF_JGE, BPF_JMP, BPF_K, BPF_LD, BPF_RET, BPF_W, SECCOMP_RET_ALLOW,
        SECCOMP_RET_ERRNO, SECCOMP_RET_KILL_PROCESS,
    };
    let mut file = tempfile::tempfile()?;
    let mut emit = |code: u32, yes: u8, no: u8, k: u32| -> std::io::Result<()> {
        file.write_all(&(code as u16).to_ne_bytes())?;
        file.write_all(&[yes, no])?;
        file.write_all(&k.to_ne_bytes())
    };
    let load = BPF_LD | BPF_W | BPF_ABS;
    let equal = BPF_JMP | BPF_JEQ | BPF_K;
    let ret = BPF_RET | BPF_K;
    emit(load, 0, 0, 4)?;
    emit(equal, 1, 0, 0xc000003e)?;
    emit(ret, 0, 0, SECCOMP_RET_KILL_PROCESS)?;
    emit(load, 0, 0, 0)?;
    emit(BPF_JMP | BPF_JGE | BPF_K, 0, 1, 0x40000000)?;
    emit(ret, 0, 0, SECCOMP_RET_KILL_PROCESS)?;
    let mut deny = |nr: libc::c_long| -> std::io::Result<()> {
        emit(equal, 0, 1, nr as u32)?;
        emit(ret, 0, 0, SECCOMP_RET_ERRNO | libc::EPERM as u32)
    };
    for number in [
        libc::SYS_io_uring_setup,
        libc::SYS_io_uring_register,
        libc::SYS_io_uring_enter,
        libc::SYS_ptrace,
        libc::SYS_bpf,
        libc::SYS_keyctl,
        libc::SYS_add_key,
        libc::SYS_request_key,
        libc::SYS_process_vm_readv,
        libc::SYS_process_vm_writev,
        libc::SYS_pidfd_getfd,
        libc::SYS_kcmp,
        libc::SYS_mount,
        libc::SYS_setns,
        libc::SYS_unshare,
    ] {
        deny(number)?;
    }
    if !benchmark {
        deny(libc::SYS_userfaultfd)?;
        deny(libc::SYS_perf_event_open)?;
    }
    emit(ret, 0, 0, SECCOMP_RET_ALLOW)?;
    file.rewind()?;
    cmd.arg("--seccomp").arg(file.as_raw_fd().to_string());
    unsafe {
        cmd.pre_exec(move || {
            if libc::fcntl(file.as_raw_fd(), libc::F_SETFD, 0) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    Ok(())
}
