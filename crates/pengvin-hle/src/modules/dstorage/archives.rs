use pengvin_core::diagnostics::FileFault;
use pengvin_game::archives::Host;
use pengvin_win32::fs::{self, HANDLE};

use super::disk::{self, Again};
use super::{Files, ON_FILE_FAULT, OPENED_FILES, noted};

const INDEX: u64 = 1 << 20;
const DIRECT_FILE_HANDLE: usize = 0x30;

pub const ARCHIVES: Host = Host { refused, unopened, pack_refused, note };

fn direct_file(file: usize) -> Option<fs::Opened> {
    if u32::try_from(file).is_ok() || !file.is_multiple_of(8) || file == usize::MAX {
        return None;
    }
    let object = unsafe { *(file as *const usize) };
    let ours = OPENED_FILES.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|(opened, _)| *opened == object);
    ours.then(|| unsafe { *((file + DIRECT_FILE_HANDLE) as *const HANDLE) }).and_then(fs::opened)
}

fn refused(handle: HANDLE, name: &str, retry: &mut dyn FnMut() -> bool) {
    let Some(open) = fs::opened(handle).or_else(|| direct_file(handle as usize)) else {
        let found = if retry() { "was accepted when read again" } else { "was refused twice" };
        let note = format!("{name}: the index {found} (unknown file handle)");
        tracing::warn!("archives: {note}");
        noted(note);
        return;
    };
    if !open.name.eq_ignore_ascii_case(name) {
        let note = format!("{name}: the index was refused (handle opened as {})", open.name);
        tracing::warn!("archives: {note}");
        noted(note);
        return;
    }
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
        noted(format!("{note} (modified by a mod)"));
        return;
    }
    noted(note);
    if let Some(fault) = fault {
        tell(name, fault);
    }
}

fn pack_refused(path: Option<&str>, mount: Option<&str>, kind: u32) {
    let note = match (path, mount) {
        (Some(path), Some(mount)) => format!("{path}: the title refused this pack (mount {mount}, kind {kind:#010x})"),
        (Some(path), None) => format!("{path}: the title refused this pack (kind {kind:#010x})"),
        (None, Some(mount)) => format!("pack at {mount}: the title refused it (kind {kind:#010x})"),
        (None, None) if kind == 0 => "the title refused a null pack entry".to_owned(),
        (None, None) => format!("the title refused a pack entry (kind {kind:#010x})"),
    };
    tracing::warn!("archives: {note}");
    noted(note);
}

fn note(text: String) {
    noted(text);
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
