//! What each library did the last time the title started with mods, for the launcher's
//! Mods page. The title writes the record; the launcher only reads it.
//!
//! `<folder>/.last-load` holds one line per library, with its path relative to the folder:
//!
//! ```text
//! loaded<TAB>1765749600<TAB>SixM.so
//! failed<TAB>1765749600<TAB>plugins/Menu.asi<TAB>why the host skipped it
//! ```
//!
//! The file sits beside `.data/` and `.shadow/`. Inside `.data/` any name can be a mod's
//! data folder. Neither loader picks it up: it is hidden and has no library extension.
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

const FILE: &str = ".last-load";

/// One library's outcome the last time the title started with mods.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LastLoad {
    /// Relative to the mods folder, as the launcher lists it.
    pub file: String,
    /// Seconds since the Unix epoch.
    pub at: u64,
    /// Why the host skipped the library, or `None` when it loaded.
    pub error: Option<String>,
}

impl LastLoad {
    /// `None` for a path the launcher cannot list: outside `folder` or not UTF-8.
    pub(super) fn now(folder: &Path, path: &Path, outcome: Result<(), String>) -> Option<Self> {
        let file = path.strip_prefix(folder).ok()?.to_str()?.to_owned();
        let at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |since| since.as_secs());
        Some(Self {
            file,
            at,
            error: outcome.err(),
        })
    }

    fn line(&self) -> Option<String> {
        if self.file.contains(char::is_control) {
            return None;
        }
        Some(match &self.error {
            None => format!("loaded\t{}\t{}\n", self.at, self.file),
            Some(why) => format!(
                "failed\t{}\t{}\t{}\n",
                self.at,
                self.file,
                why.replace(char::is_control, " ")
            ),
        })
    }
}

fn parse(text: &str) -> Vec<LastLoad> {
    text.lines()
        .filter_map(|line| {
            let mut fields = line.splitn(4, '\t');
            let (status, at, file) = (fields.next()?, fields.next()?, fields.next()?);
            let error = match (status, fields.next()) {
                ("loaded", None) => None,
                ("failed", Some(why)) => Some(why.to_owned()),
                _ => return None,
            };
            let at = at.parse().ok()?;
            (!file.is_empty()).then(|| LastLoad {
                file: file.to_owned(),
                at,
                error,
            })
        })
        .collect()
}

/// The record of the last start with mods. Empty before the first one.
pub fn last_loads(folder: &Path) -> Vec<LastLoad> {
    fs::read(folder.join(FILE))
        .map(|bytes| parse(&String::from_utf8_lossy(&bytes)))
        .unwrap_or_default()
}

/// What the native mods did at this start. Each is taken as loaded until it fails.
pub(super) struct Record<'a> {
    folder: &'a Path,
    entries: Vec<LastLoad>,
}

impl<'a> Record<'a> {
    pub(super) fn new(folder: &'a Path) -> Self {
        Self {
            folder,
            entries: Vec::new(),
        }
    }

    pub(super) fn loaded(&mut self, path: &Path) {
        self.entries
            .extend(LastLoad::now(self.folder, path, Ok(())));
    }

    pub(super) fn failed_msg(&mut self, path: &Path, why: &str) {
        let failed = LastLoad::now(self.folder, path, Err(why.to_owned()));
        put(&mut self.entries, failed);
    }

    /// Replaces the last start's record.
    pub(super) fn write(&self) {
        write(self.folder, &self.entries);
    }
}

/// Puts one library's outcome in place of the one it had.
fn put(entries: &mut Vec<LastLoad>, entry: Option<LastLoad>) {
    let Some(entry) = entry else { return };
    entries.retain(|old| old.file != entry.file);
    entries.push(entry);
}

/// Replace the record. Best effort: a failure is traced and never changes what loads.
fn write(folder: &Path, entries: &[LastLoad]) {
    let text: String = entries.iter().filter_map(LastLoad::line).collect();
    let file = folder.join(FILE);
    // Two titles sharing a folder never write into the same temporary file.
    let temporary = folder.join(format!("{FILE}.{}", std::process::id()));
    if let Err(why) = fs::write(&temporary, text).and_then(|()| fs::rename(&temporary, &file)) {
        let _ = fs::remove_file(&temporary);
        tracing::warn!(path = %file.display(), %why, "mods: could not record the last load");
    }
}
