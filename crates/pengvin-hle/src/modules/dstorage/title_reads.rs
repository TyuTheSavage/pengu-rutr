use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};

use pengvin_core::diagnostics::FileFault;
use pengvin_win32::fs::{self, FailedRead, ReadFailure};

use super::disk::{self, Again};
use super::{Files, NOTES, ON_FILE_FAULT, noted};

pub fn read_failed(read: &FailedRead<'_>) -> bool {
    let name = named(read.path);
    let (offset, len) = (read.offset, read.len);
    let error = match &read.failure {
        ReadFailure::Mod => {
            say(format!("{name}: a mod failed the read of {offset:#x}+{len:#x}, and the title got the file as it is"));
            return false;
        }
        ReadFailure::Disk(error) => error,
    };
    let Ok(file) = read.file.try_clone() else {
        say(format!("{name}: {offset:#x}+{len:#x}: {error}"));
        return false;
    };
    let files = Files::new(file);
    say(format!("{name}: {offset:#x}+{len:#x}: {error} ({})", disk::filesystem(&files)));
    let left = files.first.metadata().map_or(0, |file| file.len().saturating_sub(offset));
    match Again::read(&files, offset, left.min(len as u64) as usize) {
        Ok(again) => {
            say(format!("{name}: {offset:#x}+{len:#x} was whole when read again{}", again.cached()));
            true
        }
        Err(_) => {
            if !read.from_mod
                && inside(read.path, 'G')
                && let Some(tell) = ON_FILE_FAULT.get()
            {
                tell(&name, FileFault::Unreadable);
            }
            false
        }
    }
}

fn inside(path: &Path, drive: char) -> bool {
    fs::drive_root(drive).is_some_and(|root| path.starts_with(root))
}

fn named(path: &Path) -> String {
    match path.file_name() {
        Some(name) if ('A'..='Y').any(|drive| inside(path, drive)) => name.to_string_lossy().into_owned(),
        _ => "a file outside the title".to_owned(),
    }
}

fn say(note: String) {
    static SAID: AtomicU32 = AtomicU32::new(0);
    tracing::warn!("title read: {note}");
    if SAID.fetch_add(1, Ordering::Relaxed) < NOTES {
        noted(note);
    }
}
