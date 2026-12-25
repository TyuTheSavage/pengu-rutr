//! The state of one group of hooks that is placed into the title's code, as an explicit state machine.
//! Pure (std atomics only) so it is host-tested (`wears-pure`).
//!
//! ```text
//!   NotInstalled --run--> Installing --Clean-----------------> Installed
//!        ^                    |       \--Degraded(stuck)-----> Degraded      (patches live, a thread would not resume)
//!        |                    |       \--FailedBefore(why)---> FailedBeforeModification
//!        |                    |       \--FailedModified(why)--> FailedModified (patches may be live: never retried)
//!        '--- retry allowed only from NotInstalled and FailedBeforeModification
//! ```
//! `run` is the only way in. A group whose patches are live (or may be) can never be installed a second time: the
//! second attempt would chain a second thunk in front of the first.

use std::sync::atomic::{AtomicU8, Ordering::*};
use std::sync::Mutex;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstallState {
    NotInstalled = 0,
    Installing = 1,
    Installed = 2,
    /// The patches are in place and working; at least one thread could not be resumed after the write (it is
    /// retried until it succeeds).
    Degraded = 3,
    /// Nothing in the title's code was changed (or every change was put back). A retry is allowed.
    FailedBeforeModification = 4,
    /// The title's code may be partly patched (a rollback failed, or the installer panicked midway). Never retried.
    FailedModified = 5,
}

impl InstallState {
    fn from_u8(v: u8) -> InstallState {
        match v {
            1 => InstallState::Installing,
            2 => InstallState::Installed,
            3 => InstallState::Degraded,
            4 => InstallState::FailedBeforeModification,
            5 => InstallState::FailedModified,
            _ => InstallState::NotInstalled,
        }
    }

    /// The hooks work.
    pub fn is_working(self) -> bool {
        matches!(self, InstallState::Installed | InstallState::Degraded)
    }
}

/// What an installation attempt did.
#[derive(Debug, PartialEq, Eq)]
pub enum Outcome {
    Clean,
    /// Written; this many threads could not be resumed.
    Degraded(usize),
    FailedBefore(String),
    FailedModified(String),
}

pub struct Installer {
    state: AtomicU8,
    detail: Mutex<String>,
}

impl Installer {
    pub const fn new() -> Installer {
        Installer { state: AtomicU8::new(0), detail: Mutex::new(String::new()) }
    }

    pub fn state(&self) -> InstallState {
        InstallState::from_u8(self.state.load(Acquire))
    }

    /// Why the last attempt failed, or a note for `Degraded`; empty otherwise.
    pub fn detail(&self) -> String {
        self.detail.try_lock().map(|d| d.clone()).unwrap_or_default()
    }

    fn set_detail(&self, text: String) {
        if let Ok(mut d) = self.detail.lock() {
            *d = text;
        }
    }

    /// Runs one attempt. `Err(state)` when no attempt was made because the group is not in a state that allows one
    /// (`f` is not called). A panic in `f` is `FailedModified`: it cannot be known how far it got.
    pub fn run(&self, f: impl FnOnce() -> Outcome) -> Result<InstallState, InstallState> {
        let from = [InstallState::NotInstalled, InstallState::FailedBeforeModification];
        let started = from.iter().any(|s| self.state.compare_exchange(*s as u8, InstallState::Installing as u8, AcqRel, Acquire).is_ok());
        if !started {
            return Err(self.state());
        }
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|_| Outcome::FailedModified("the installer panicked".into()));
        let (state, detail) = match outcome {
            Outcome::Clean => (InstallState::Installed, String::new()),
            Outcome::Degraded(n) => (InstallState::Degraded, format!("{n} thread(s) could not be resumed after the write; retried until they are")),
            Outcome::FailedBefore(why) => (InstallState::FailedBeforeModification, why),
            Outcome::FailedModified(why) => (InstallState::FailedModified, why),
        };
        self.set_detail(detail);
        self.state.store(state as u8, Release);
        Ok(state)
    }
}

impl Default for Installer {
    fn default() -> Self {
        Installer::new()
    }
}
