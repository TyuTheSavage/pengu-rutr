use pengvin_core::diagnostics::FileFault;
use pengvin_game::archives::Host;
use pengvin_win32::fs::{self, HANDLE};

use super::disk::{self, Again};
use super::{Files, ON_FILE_FAULT, noted};

const INDEX: u64 = 1 << 20;

pub const ARCHIVES: Host = Host { refused, unopened };

fn refused(handle: HANDLE, name: &str, retry: &mut dyn FnMut() -> bool) {
    let Some(open) = fs::opened(handle).filter(|open| open.name.eq_ignore_ascii_case(name)) else {
        return;
    };
    let files = Files::new(open.file);
    let size = files.first.metadata().map_or(0, |file| file.len().min(INDEX));
    let again = Again::read(&files, 0, size as usize);
    let accepted = retry();
    let (found, fault) = match &again {
        Ok(again) if accepted => (format!("was accepted when read again{}", again.cached()), None),
        Ok(again) => (format!("is damaged on the disk{}", again.cached()), Some(FileFault::Damaged)),
        Err(error) => (format!("could not be read again: {error}"), (!accepted).then_some(FileFault::Unreadable)),
    };
    let note = format!("{name}: the index the title refused {found} ({})", disk::filesystem(&files));
    tracing::warn!("archives: {note}");
    if open.edited {
        return;
    }
    noted(note);
    if let Some(fault) = fault {
        tell(name, fault);
    }
}

fn unopened(name: &str, fault: FileFault) {
    let note = match fault {
        FileFault::Missing => format!("{name}: the title needs it and it is missing"),
        FileFault::Damaged | FileFault::Unreadable => format!("{name}: the title needs it and could not open it"),
    };
    tracing::warn!("archives: {note}");
    noted(note);
    tell(name, fault);
}

fn tell(name: &str, fault: FileFault) {
    if let Some(tell) = ON_FILE_FAULT.get() {
        tell(name, fault);
    }
}
