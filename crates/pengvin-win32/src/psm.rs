#![allow(non_snake_case)]

use pengvin_linux::crash::external::{self, Stage};
use pengvin_probe::{Condvar, Mutex, MutexGuard};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use crate::winerror::ERROR_INVALID_PARAMETER;

pub type Routine = unsafe extern "win64" fn(flag: u8, context: *mut c_void);

type Registration = (usize, Routine, usize);

static ROUTINES: Mutex<Vec<Registration>> = Mutex::new(Vec::new());
static CONSTRAINED: Mutex<Vec<Registration>> = Mutex::new(Vec::new());

fn routines() -> MutexGuard<'static, Vec<Registration>> {
    ROUTINES.lock().unwrap_or_else(|e| e.into_inner())
}

fn constrained() -> MutexGuard<'static, Vec<Registration>> {
    CONSTRAINED.lock().unwrap_or_else(|e| e.into_inner())
}

pub const EXIT_DEADLINE: Duration = Duration::from_secs(4);
/// How long after that deadline the process still has to end, before [`end_anyway`] ends it.
const LAST_RESORT: Duration = Duration::from_secs(15);

static DEFERRALS: Mutex<Option<usize>> = Mutex::new(Some(0));
static DRAINED: Condvar = Condvar::new();

pub struct ExitDeferral(());

pub fn defer_exit() -> Option<ExitDeferral> {
    let mut pending = DEFERRALS.lock().unwrap_or_else(|e| e.into_inner());
    *pending.as_mut()? += 1;
    Some(ExitDeferral(()))
}

impl Drop for ExitDeferral {
    fn drop(&mut self) {
        let mut pending = DEFERRALS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(count) = pending.as_mut() {
            *count -= 1;
            if *count == 0 {
                DRAINED.notify_all();
            }
        }
    }
}

fn register(
    mut list: MutexGuard<'static, Vec<Registration>>,
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    let Some(routine) = routine else {
        return ERROR_INVALID_PARAMETER;
    };
    if registration.is_null() {
        return ERROR_INVALID_PARAMETER;
    }
    static NEXT: AtomicUsize = AtomicUsize::new(1);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    list.push((id, routine, context as usize));
    // SAFETY: checked non-null; the title passes room for its registration.
    unsafe { registration.write(id) };
    0
}

/// # Safety
/// `registration` is null or writable.
pub unsafe extern "win64" fn RegisterAppStateChangeNotification(
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    register(routines(), routine, context, registration)
}

pub extern "win64" fn UnregisterAppStateChangeNotification(registration: usize) {
    routines().retain(|&(id, ..)| id != registration);
}

/// # Safety
/// `registration` is null or writable.
pub unsafe extern "win64" fn RegisterAppConstrainedChangeNotification(
    routine: Option<Routine>,
    context: *mut c_void,
    registration: *mut usize,
) -> u32 {
    register(constrained(), routine, context, registration)
}

pub extern "win64" fn UnregisterAppConstrainedChangeNotification(registration: usize) {
    constrained().retain(|&(id, ..)| id != registration);
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Then {
    Exit,
    /// Ended for signal `n` (`SIGTERM`, `SIGINT`): exit `128 + n` either way, the status a
    /// process ended by that signal has, so whoever sent it still reads it as theirs.
    Signal(libc::c_int),
    Exec(Vec<std::ffi::OsString>),
}

impl Then {
    fn status(&self, done: bool, on_clean_exit: Option<fn() -> bool>) -> i32 {
        match self {
            Then::Exit if done => {
                if on_clean_exit.is_some_and(|notify| !notify()) {
                    tracing::error!("could not notify the launcher to restart");
                    return 1;
                }
                0
            }
            Then::Signal(n) => 128 + n,
            Then::Exit | Then::Exec(_) => 1,
        }
    }
}

/// How the process ends, set by the first [`end_title_then`]. Its lock is held while the process
/// ends, so whoever comes second (the routines or the deadline) waits and never ends it halfway.
static THEN: Mutex<Option<Then>> = Mutex::new(None);

static AFTER_SUSPEND: std::sync::OnceLock<fn()> = std::sync::OnceLock::new();

static SUSPENDED: AtomicBool = AtomicBool::new(false);

pub fn after_suspend(callback: fn()) {
    let _ = AFTER_SUSPEND.set(callback);
}

pub fn end_title(why: &'static str) {
    end_title_then(why, Then::Exit);
}

static ENDING: AtomicBool = AtomicBool::new(false);

static DRAWN: AtomicBool = AtomicBool::new(false);

pub fn drawn() {
    if !DRAWN.load(Ordering::Relaxed) {
        DRAWN.store(true, Ordering::SeqCst);
    }
}

pub fn ending() -> bool {
    ENDING.load(Ordering::Acquire)
}

pub fn end_title_then(why: &'static str, then: Then) {
    begin(why, then, None);
}

/// The launcher keeps a copy of the instance lock while it replaces this process.
pub fn can_restart() -> bool {
    HELD.get().is_some_and(|held| held.inherited) && !ENDING.load(Ordering::SeqCst)
}

/// Only the first close wins. Notify the launcher after suspension and all exit deferrals,
/// including the reply to the command that asked for the restart.
pub fn restart_title(notify: fn() -> bool) -> bool {
    can_restart() && begin("restart requested", Then::Exit, Some(notify))
}

fn begin(why: &'static str, then: Then, on_clean_exit: Option<fn() -> bool>) -> bool {
    if ENDING.swap(true, Ordering::SeqCst) {
        return false;
    }
    external::stage(Stage::Suspending);
    *THEN.lock().unwrap_or_else(|e| e.into_inner()) = Some(then);
    let exit_by = Instant::now() + EXIT_DEADLINE;
    let (constrain, suspend) = if DRAWN.load(Ordering::SeqCst) {
        let constrain: Vec<_> = constrained().iter().map(|r| r.0).collect();
        let suspend: Vec<_> = routines().iter().map(|r| r.0).collect();
        tracing::info!(
            constrained = constrain.len(),
            routines = suspend.len(),
            "{why}: suspending the title"
        );
        (constrain, suspend)
    } else {
        tracing::info!("{why}: the title has not drawn yet and has nothing to suspend");
        (Vec::new(), Vec::new())
    };
    let last = pengvin_linux::thread::spawn(
        pengvin_linux::thread::Class::Background,
        "title last resort",
        0,
        move || end_anyway(exit_by + LAST_RESORT),
    );
    if let Err(e) = last {
        tracing::error!("no thread to end the process from as a last resort: {e}");
    }
    // Not on the calling thread: titles hand the suspend to another thread
    // and wait for it inside the routine.
    let suspending = crate::thread::spawn_title_thread(
        "title suspend",
        0,
        move || {
            constrain_then_suspend(&constrain, &suspend);
            SUSPENDED.store(true, Ordering::SeqCst);
            if let Some(callback) = AFTER_SUSPEND.get() {
                callback();
            }
            finish("title suspended", true, exit_by, on_clean_exit);
        },
    );
    let suspending = match suspending {
        Ok(thread) => Some(thread),
        Err(e) => {
            tracing::error!("no thread to run the suspend routines on: {e}");
            None
        }
    };
    let deadline = pengvin_linux::thread::spawn(
        pengvin_linux::thread::Class::Background,
        "title suspend deadline",
        0,
        move || {
            std::thread::sleep(exit_by.saturating_duration_since(Instant::now()));
            let at_work = suspending.as_ref().is_some_and(|thread| !thread.is_finished());
            match (SUSPENDED.load(Ordering::SeqCst), at_work) {
                (true, true) => {
                    // The close itself succeeded, so a restart asked for still goes ahead.
                    finish("title suspended, the work after it did not end in time", true, exit_by, on_clean_exit);
                }
                (true, false) => {
                    finish("title suspended, the work after it stopped short", false, exit_by, None);
                }
                (false, _) => {
                    external::overdue();
                    finish("title did not finish suspending in time", false, exit_by, None);
                }
            }
        },
    );
    if let Err(e) = deadline {
        tracing::error!("no thread to keep the suspend deadline on: {e}");
    }
    true
}

/// Ends the process at `by`, however the close stands. The deadline above logs a line and takes
/// locks, and a thread the title suspended may hold any of them, or the allocator's. This allocates
/// nothing and takes no lock.
fn end_anyway(by: Instant) -> ! {
    const LINE: &[u8] = b"PengVIn: the title was closed and the process did not end; ending it now\n";
    while let Some(wait) = by.checked_duration_since(Instant::now()) {
        std::thread::sleep(wait);
    }
    // SAFETY: a write of a constant, and `_exit`, which does not return.
    unsafe {
        libc::write(libc::STDERR_FILENO, LINE.as_ptr().cast(), LINE.len());
        libc::_exit(1)
    }
}

fn finish(how: &str, done: bool, exit_by: Instant, on_clean_exit: Option<fn() -> bool>) {
    let mut then = THEN.lock().unwrap_or_else(|e| e.into_inner());
    let then = then.take().unwrap_or(Then::Exit);
    let pending = DEFERRALS.lock().unwrap_or_else(|e| e.into_inner());
    let (mut pending, _) = DRAINED
        .wait_timeout_while(pending, exit_by.saturating_duration_since(Instant::now()), |n| {
            *n != Some(0)
        })
        .unwrap_or_else(|e| e.into_inner());
    let remaining = pending.take().unwrap_or_default();
    drop(pending);
    if remaining != 0 {
        external::stage(Stage::SavePending);
        tracing::warn!(remaining, "the exit deadline expired with work still pending");
    }
    let complete = done && remaining == 0;
    if complete && matches!(then, Then::Signal(_)) {
        external::stage(Stage::Interrupted);
    }
    let mut status = then.status(complete, on_clean_exit);
    tracing::info!(status, "{how}; ending the title");
    if remaining == 0 && let Then::Exec(args) = &then {
        use std::os::unix::process::CommandExt;
        let error = std::env::current_exe()
            .map(|exe| {
                let mut command = std::process::Command::new(exe);
                command.args(args);
                // The relaunched title keeps the instance lock: no moment where another
                // `pengvin` could take it.
                pass_instance_lock();
                pengvin_linux::sys::flush_before_exit();
                pengvin_linux::sys::write_profile();
                command.exec()
            })
            .unwrap_or_else(|e| e);
        external::stage(Stage::RelaunchFailed);
        tracing::error!(%error, ?args, "relaunch failed; the title just ends");
        status = 1;
    }
    pengvin_linux::sys::exit_now(status);
}

static SIGNAL_PIPE: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-1);
static SIGNALLED: AtomicBool = AtomicBool::new(false);

const END_SIGNALS: [libc::c_int; 2] = [libc::SIGTERM, libc::SIGINT];

/// `SIGTERM` or `SIGINT`: the first one wakes the thread; a second one is fatal at once, so a
/// title that does not end can still be stopped. Only async-signal-safe calls.
extern "C" fn on_end_signal(sig: libc::c_int) {
    if SIGNALLED.swap(true, Ordering::SeqCst) {
        // SAFETY: async-signal-safe; the signal is blocked in this handler, so the raised one
        // arrives with the default action once it returns.
        unsafe {
            libc::signal(sig, libc::SIG_DFL);
            libc::raise(sig);
        }
        return;
    }
    let byte = sig as u8;
    // SAFETY: a write of one byte to our own pipe.
    unsafe {
        libc::write(
            SIGNAL_PIPE.load(Ordering::Acquire),
            (&raw const byte).cast(),
            1,
        )
    };
}

pub fn end_on_signals() -> Result<(), String> {
    watch_end_signals(|sig| {
        let why = if sig == libc::SIGINT {
            "SIGINT"
        } else {
            "SIGTERM"
        };
        end_title_then(why, Then::Signal(sig));
    })
}

fn watch_end_signals(then: fn(libc::c_int)) -> Result<(), String> {
    use std::io::Read;
    use std::os::fd::IntoRawFd;
    let (mut read, write) = std::io::pipe().map_err(|e| format!("pipe2: {e}"))?;
    SIGNAL_PIPE.store(write.into_raw_fd(), Ordering::Release);
    std::thread::Builder::new()
        .name("end signals".into())
        .spawn(move || {
            let mut byte = [0u8];
            loop {
                match read.read(&mut byte) {
                    Ok(1) => {
                        then(libc::c_int::from(byte[0]));
                        return;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    _ => return,
                }
            }
        })
        .map_err(|e| format!("no thread for the end signals: {e}"))?;
    for sig in END_SIGNALS {
        // SAFETY: a handler that makes only async-signal-safe calls.
        unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = on_end_signal as *const () as usize;
            action.sa_flags = libc::SA_RESTART;
            libc::sigemptyset(&mut action.sa_mask);
            if libc::sigaction(sig, &action, std::ptr::null_mut()) != 0 {
                return Err(format!(
                    "sigaction({sig}): {}",
                    std::io::Error::last_os_error()
                ));
            }
        }
    }
    Ok(())
}

struct Instance {
    file: std::fs::File,
    inherited: bool,
}

static HELD: std::sync::OnceLock<Instance> = std::sync::OnceLock::new();

pub fn reserve_instance(path: &std::path::Path) -> Result<std::fs::File, String> {
    lock_instance(path).map_err(|refused| refused.to_string())
}

pub fn hold_instance(path: &std::path::Path) -> Result<(), String> {
    let open: Vec<std::os::fd::RawFd> = std::fs::read_dir("/proc/self/fd")
        .into_iter()
        .flatten()
        .filter_map(|entry| entry.ok()?.file_name().to_str()?.parse().ok())
        .collect();
    let held = match open.into_iter().find_map(|fd| adopt_instance_lock(fd, path)) {
        Some(file) => Instance { file, inherited: true },
        None => Instance { file: reserve_instance(path)?, inherited: false },
    };
    let _ = HELD.set(held);
    Ok(())
}

fn adopt_instance_lock(fd: std::os::fd::RawFd, path: &std::path::Path) -> Option<std::fs::File> {
    use std::os::fd::FromRawFd;
    use std::os::unix::fs::MetadataExt;
    let wanted = std::fs::metadata(path).ok()?;
    // SAFETY: an `fstat` into a local.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(fd, &mut st) } != 0
        || st.st_dev != wanted.dev()
        || st.st_ino != wanted.ino()
    {
        return None;
    }
    // SAFETY: `fd` is open (fstat answered) and names our lock file; nothing else owns it.
    unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) };
    Some(unsafe { std::fs::File::from_raw_fd(fd) })
}

fn pass_instance_lock() {
    use std::os::fd::AsRawFd;
    if let Some(held) = HELD.get() {
        // SAFETY: clears close-on-exec on our own descriptor, just before the exec.
        unsafe { libc::fcntl(held.file.as_raw_fd(), libc::F_SETFD, 0) };
    }
}

#[derive(Debug)]
enum Refused {
    Held(std::path::PathBuf),
    Failed(String),
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refused::Held(path) => write!(
                f,
                "another pengvin is running this title on the same data folder (it holds {}); \
                 two would write one save",
                path.display()
            ),
            Refused::Failed(why) => f.write_str(why),
        }
    }
}

fn lock_instance(path: &std::path::Path) -> Result<std::fs::File, Refused> {
    use std::os::fd::AsRawFd;
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path)
        .map_err(|e| Refused::Failed(format!("{}: {e}", path.display())))?;
    // SAFETY: an advisory lock on our own open file.
    if unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } != 0 {
        let error = std::io::Error::last_os_error();
        return Err(if error.raw_os_error() == Some(libc::EWOULDBLOCK) {
            Refused::Held(path.to_owned())
        } else {
            Refused::Failed(format!("{}: {error}", path.display()))
        });
    }
    Ok(file)
}

/// console does when it suspends a title. The title's suspend routine waits
/// for a state that only its constrained routine brings about; called alone
/// it never returns.
fn constrain_then_suspend(constrain: &[usize], suspend: &[usize]) {
    notify(constrained, constrain);
    notify(routines, suspend);
}

fn notify(registered: fn() -> MutexGuard<'static, Vec<Registration>>, ids: &[usize]) {
    for id in ids {
        let current = registered().iter().find(|r| r.0 == *id).copied();
        let Some((_, routine, context)) = current else { continue };
        // SAFETY: a routine the title registered, with its own context.
        unsafe { routine(1, context as *mut c_void) };
    }
}

pub fn resolve(_dll: &str, name: &str) -> Option<usize> {
    resolve_exports! { name;
        RegisterAppStateChangeNotification, UnregisterAppStateChangeNotification,
        RegisterAppConstrainedChangeNotification, UnregisterAppConstrainedChangeNotification,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fs::tests::TempDir;

    #[test]
    fn a_second_instance_on_one_data_folder_is_refused_until_the_first_is_gone() {
        // A child forked while the lock is held holds it on after `drop(first)`.
        let _alone = crate::forks::alone();
        let dir = TempDir::new("psm-lock");
        let path = dir.path().join("instance.lock");
        let first = lock_instance(&path).unwrap();
        let refused = lock_instance(&path).unwrap_err();
        assert!(matches!(&refused, Refused::Held(held) if *held == path), "{refused:?}");
        drop(first);
        assert!(lock_instance(&path).is_ok(), "free once the first lets go");
    }

    #[test]
    fn a_relaunch_adopts_the_lock_it_inherits_and_no_other_file() {
        // A child forked while the lock is held holds it on after `drop(adopted)`.
        let _alone = crate::forks::alone();
        use std::os::fd::{AsRawFd, IntoRawFd};
        let dir = TempDir::new("psm-adopt");
        let path = dir.path().join("instance.lock");
        let other = dir.path().join("other.lock");
        std::fs::write(&other, b"").unwrap();
        let held = lock_instance(&path).unwrap().into_raw_fd();
        assert!(adopt_instance_lock(held, &other).is_none(), "another file");
        let adopted = adopt_instance_lock(held, &path).expect("the lock file");
        assert_eq!(adopted.as_raw_fd(), held);
        let flags = unsafe { libc::fcntl(held, libc::F_GETFD) };
        assert_eq!(
            flags & libc::FD_CLOEXEC,
            libc::FD_CLOEXEC,
            "nothing started later holds it"
        );
        assert!(
            lock_instance(&path).is_err(),
            "still locked: no window for a second pengvin"
        );
        drop(adopted);
        assert!(lock_instance(&path).is_ok());
        assert!(
            adopt_instance_lock(-1, &path).is_none(),
            "no such descriptor"
        );
    }
}
