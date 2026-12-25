use super::benchmark::profile_root;
use super::{Source, commit, container_dir, current, load, version_number};
use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::time::SystemTime;
use std::{fs, io};

const DEPTH: usize = 10;
const FOLDERS: usize = 20_000;
const KEPT: &str = "saves-before-import";

#[derive(Debug, Default, PartialEq, Eq)]
pub struct ImportedSaves {
    pub imported: usize,
    pub unchanged: usize,
    pub failed: usize,
    pub kept: Option<PathBuf>,
}

struct Found {
    version: PathBuf,
    name: String,
    display: String,
    blobs: Vec<String>,
    modified: SystemTime,
}

fn hex(name: &str, digits: usize) -> bool {
    name.len() == digits && name.bytes().all(|b| b.is_ascii_hexdigit())
}

fn container_folder(name: &str) -> bool {
    name.rsplit_once('~').is_some_and(|(_, hash)| hex(hash, 16))
}

fn newest(dir: &Path) -> Option<Found> {
    let mut numbers: Vec<u64> = fs::read_dir(dir)
        .ok()?
        .flatten()
        .filter(|entry| entry.path().is_dir())
        .filter_map(|entry| entry.file_name().to_str().and_then(version_number))
        .collect();
    numbers.sort_unstable_by(|a, b| b.cmp(a));
    numbers.into_iter().find_map(|number| {
        let version = dir.join(format!("v{number}"));
        let (name, display, blobs) = load(&version).ok()??;
        let modified = fs::metadata(version.join(super::MANIFEST))
            .and_then(|m| m.modified())
            .ok()?;
        Some(Found {
            version,
            name,
            display,
            blobs,
            modified,
        })
    })
}

fn found(from: &Path, title: u32, config: &str, own: Option<&Path>) -> Vec<Found> {
    let title = format!("{title:08X}");
    let mut newest_by_name: BTreeMap<String, Found> = BTreeMap::new();
    let mut queue = VecDeque::from([(from.to_owned(), 0)]);
    let mut seen = 0;
    while let Some((dir, depth)) = queue.pop_front() {
        seen += 1;
        if seen > FOLDERS {
            break;
        }
        if own.is_some_and(|own| fs::canonicalize(&dir).is_ok_and(|dir| dir.starts_with(own))) {
            continue;
        }
        let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or_default();
        if container_folder(name)
            && let Some(save) = newest(&dir)
        {
            match newest_by_name.get(&save.name) {
                Some(kept) if kept.modified >= save.modified => {}
                _ => {
                    newest_by_name.insert(save.name.clone(), save);
                }
            }
            continue;
        }
        if depth >= DEPTH || name.ends_with(".gone") || name.ends_with(".new") {
            continue;
        }
        if hex(name, 8) && !name.eq_ignore_ascii_case(&title) && dir.join("saves").is_dir() {
            continue;
        }
        let user = hex(name, 16);
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            if user
                && !entry
                    .file_name()
                    .to_str()
                    .is_some_and(|n| n.eq_ignore_ascii_case(config))
            {
                continue;
            }
            queue.push_back((path, depth + 1));
        }
    }
    newest_by_name.into_values().collect()
}

fn same(save: &Found, blobs: &[Vec<u8>], here: &super::Version) -> bool {
    here.name == save.name
        && here.display == save.display
        && here.blobs == save.blobs
        && blobs
            .iter()
            .enumerate()
            .all(|(i, data)| fs::read(here.blob(i)).is_ok_and(|ours| ours == *data))
}

enum Outcome {
    Imported { replaced: bool },
    Unchanged,
}

fn install(root: &Path, kept: &Path, save: &Found) -> io::Result<Outcome> {
    let blobs = (0..save.blobs.len())
        .map(|i| fs::read(save.version.join(i.to_string())))
        .collect::<io::Result<Vec<_>>>()?;
    let dir = container_dir(root, &save.name);
    let here = match current(&dir) {
        Ok(here) => here,
        Err(e) if e.kind() == io::ErrorKind::NotFound => None,
        Err(e) => return Err(e),
    };
    if let Some(here) = &here {
        if here.name != save.name {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "another save has this folder",
            ));
        }
        if same(save, &blobs, here) {
            return Ok(Outcome::Unchanged);
        }
    }
    let number = here.as_ref().map_or(1, |v| v.highest + 1);
    let moved = match &here {
        Some(here) => {
            let to = kept.join(dir.file_name().unwrap_or_default());
            fs::create_dir_all(&to)?;
            let to = to.join(here.dir.file_name().unwrap_or_default());
            fs::rename(&here.dir, &to)?;
            Some((here.dir.clone(), to))
        }
        None => None,
    };
    let sources: Vec<_> = save
        .blobs
        .iter()
        .zip(&blobs)
        .map(|(name, data)| (name.as_str(), Source::Data(data)))
        .collect();
    if let Err(e) = commit(&dir, number, &save.name, &save.display, &sources) {
        if let Some((back, from)) = &moved {
            let _ = fs::rename(from, back);
        }
        return Err(e);
    }
    let manifest = dir.join(format!("v{number}")).join(super::MANIFEST);
    if let Err(e) = fs::File::options()
        .write(true)
        .open(&manifest)
        .and_then(|f| f.set_modified(save.modified))
    {
        tracing::debug!(file = %manifest.display(), %e, "an imported save keeps the time of its import");
    }
    Ok(Outcome::Imported {
        replaced: moved.is_some(),
    })
}

pub fn import_saves(
    game: &Path,
    saves: &Path,
    from: &Path,
    stamp: &str,
) -> io::Result<ImportedSaves> {
    let title = crate::runtime::Title::from_dir(game).id;
    if title == 0 {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "the title folder has no MicrosoftGame.config",
        ));
    }
    let root = profile_root(game, saves);
    let config = root
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_owned();
    let title_dir = saves.join(format!("{title:08X}"));
    let own = fs::canonicalize(title_dir.join("saves")).ok();
    let kept = title_dir.join(KEPT).join(stamp);
    let mut out = ImportedSaves::default();
    let _saves = super::saves_lock();
    for save in found(from, title, &config, own.as_deref()) {
        match install(&root, &kept, &save) {
            Ok(Outcome::Imported { replaced }) => {
                out.imported += 1;
                if replaced {
                    out.kept = Some(kept.clone());
                }
            }
            Ok(Outcome::Unchanged) => out.unchanged += 1,
            Err(e) => {
                tracing::warn!(container = save.name, from = %save.version.display(), %e, "a save was not imported");
                out.failed += 1;
            }
        }
    }
    Ok(out)
}
