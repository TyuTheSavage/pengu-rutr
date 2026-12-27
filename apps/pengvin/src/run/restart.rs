//! Restart at the launcher: only it has the original config layers and can prepare a fresh title.
use std::fs::File;
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::process::ExitCode;

use pengvin_win32::psm;

use super::channel::Message;
use super::clock;
use super::failure::{At, Failure};
use super::report::Outcome;

pub(crate) fn can_restart() -> bool {
    crate::CHANNEL.get().is_some() && psm::can_restart()
}

/// Called on the title thread once the menu has saved. The console keeps its exit deferral
/// until it has written the reply, so this must not wait for the launcher.
pub(crate) fn request() -> Result<(), String> {
    fn notify() -> bool {
        crate::CHANNEL
            .get()
            .is_some_and(|channel| channel.write(&Message::Restart).is_ok())
    }
    if !can_restart() || !psm::restart_title(notify) {
        return Err("The title cannot restart in this run".into());
    }
    Ok(())
}

pub(super) enum After {
    End(ExitCode),
    Restart,
}

/// The launcher holds the same open file description across child processes. Each title
/// adopts its inherited copy in hold_instance, including when run through systemd-run.
#[derive(Default)]
pub(super) struct Launcher {
    instance: Option<File>,
    last_start: Option<libc::time_t>,
    same_second: usize,
    replaced_driver: bool,
}

impl Launcher {
    pub(super) fn run_id(&mut self, started: libc::time_t) -> String {
        // The performance history reader expects date-time-pid. Pad the PID on a
        // same-second restart so even that launch gets a separate log and record.
        if self.last_start.replace(started) == Some(started) {
            self.same_second += 1;
        } else {
            self.same_second = 0;
        }
        format!(
            "{}-{}{}",
            clock::compact(started),
            "0".repeat(self.same_second),
            std::process::id()
        )
    }

    pub(super) fn reserve(&mut self, game: &Path, saves: &Path) -> Result<RawFd, Failure> {
        let id = pengvin_hle::runtime::Title::from_dir(game).id;
        let dir = saves.join(format!("{id:08X}"));
        std::fs::create_dir_all(&dir).at(dir.display())?;
        let path = dir.join("instance.lock");
        // A changed config can point at a different save directory. Lock it before
        // releasing the old one, and recognize another path to the same file.
        if let Some(file) = &self.instance
            && let Ok(current) = path.metadata()
        {
            let held = file.metadata().at(path.display())?;
            if (current.dev(), current.ino()) == (held.dev(), held.ino()) {
                return Ok(file.as_raw_fd());
            }
        }
        let file = psm::reserve_instance(&path).map_err(Failure::Locked)?;
        let fd = file.as_raw_fd();
        self.instance = Some(file);
        Ok(fd)
    }

    pub(super) fn replaces_driver(&mut self, said: &[Message]) -> bool {
        self.instance.is_some() && said.contains(&Message::OtherDriver) && !std::mem::replace(&mut self.replaced_driver, true)
    }

    pub(super) fn after(
        &self,
        said: &[Message],
        outcome: Outcome,
        stopped: bool,
        code: ExitCode,
    ) -> After {
        if stopped {
            return After::End(ExitCode::from(130));
        }
        if self.instance.is_some() && outcome == Outcome::Exited && said.contains(&Message::Restart)
        {
            return After::Restart;
        }
        After::End(code)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_launcher_keeps_the_save_lock_between_titles_and_refuses_a_busy_destination() {
        let root = tempfile::tempdir().unwrap();
        let game = root.path();
        let saves = game.join("saves");
        let other = game.join("other");
        let mut launcher = Launcher::default();
        let mut rival = Launcher::default();
        launcher.reserve(game, &saves).unwrap();
        rival.reserve(game, &other).unwrap();

        launcher.reserve(game, &saves).unwrap();
        assert!(matches!(
            launcher.reserve(game, &other),
            Err(Failure::Locked(_))
        ));
        assert!(matches!(
            rival.reserve(game, &saves),
            Err(Failure::Locked(_))
        ));
    }
}
