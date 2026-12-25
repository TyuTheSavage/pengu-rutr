//! Files mods show in the title's folder: each is opened, stated and listed there in place of the
//! title's own or beside them, and none can be changed through it. Nothing is written to the
//! title's folder. [`crate::fs`] asks here when a path is resolved or a folder listed, never when
//! an open file is read.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{RwLock, RwLockReadGuard};

/// The most files and folders one [`Layer`] holds beside the title's folder itself.
const MOST_ENTRIES: usize = 65_535;
/// The longest name of a file on Linux, in bytes.
const LONGEST_NAME: usize = 255;

/// A file or folder as the title finds it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Entry {
    /// Its path in the title's folder.
    pub(crate) shown: PathBuf,
    /// The mod's file. Of a folder, one whose times and attributes stand for it.
    pub(crate) host: PathBuf,
    pub(crate) folder: bool,
}

/// Entries by their path under the title's folder: lower case, `/` between names, the title's
/// folder itself empty. A folder comes before what is in it.
type Entries = BTreeMap<String, Entry>;

/// What one [`add`] shows, with every folder on the way to it.
#[derive(Debug)]
pub struct Layer {
    root: PathBuf,
    entries: Entries,
}

struct Added {
    handle: u64,
    owner: Box<str>,
    entries: Entries,
}

/// One title folder.
struct Mount {
    root: PathBuf,
    /// What paths in the folder start with, lower case: as it is named, and with links followed.
    starts: [String; 2],
    layers: Vec<Added>,
    shown: Entries,
    /// The paths of what is in each folder shown.
    children: HashMap<String, Vec<String>>,
}

struct State {
    next: u64,
    mounts: Vec<Mount>,
}

/// Whether anything is shown; read alone on every path resolved.
static ACTIVE: AtomicBool = AtomicBool::new(false);
static STATE: RwLock<State> = RwLock::new(State { next: 1, mounts: Vec::new() });

fn state() -> RwLockReadGuard<'static, State> {
    STATE.read().unwrap_or_else(|e| e.into_inner())
}

/// Whether any file is shown: one load.
pub(crate) fn active() -> bool {
    ACTIVE.load(Ordering::Acquire)
}

/// Names are the same whatever their case, as [`crate::fs`] finds them on disk.
pub(crate) fn fold(name: &str) -> String {
    name.to_lowercase()
}

fn parent(key: &str) -> &str {
    key.rsplit_once('/').map_or("", |(parent, _)| parent)
}

fn check_name(name: &str) -> Result<(), String> {
    let bad = |c: char| c.is_control() || r#"\/:*?"<>|"#.contains(c);
    if matches!(name, "" | "." | "..") || name.len() > LONGEST_NAME || name.contains(bad) {
        return Err(format!("{name:?} is not a name for a file in the title's folder"));
    }
    Ok(())
}

impl Layer {
    /// `source`, a file or a folder with all that is in it now, as the title is to find it at `at`
    /// in its folder `root`: names with `/` or `\` between them, or empty for `root` itself. Reads
    /// the disk. Refused for a path that could lead out of `root`, a link or a special file in
    /// `source`, a file where the title has a folder, or a folder where it has a file.
    pub fn read(root: &Path, at: &str, source: &Path) -> Result<Layer, String> {
        let mut layer = Layer { root: root.to_owned(), entries: Entries::new() };
        let source_folder = kind(source)?;
        let above = if source_folder { source } else { source.parent().unwrap_or(source) };
        layer.entries.insert(
            String::new(),
            Entry { shown: root.to_owned(), host: above.to_owned(), folder: true },
        );
        let names: Vec<&str> = if at.is_empty() { Vec::new() } else { at.split(['/', '\\']).collect() };
        let mut key = String::new();
        for (i, name) in names.iter().enumerate() {
            let last = i + 1 == names.len();
            let host = if last { source } else { above };
            key = layer.insert(&key, name, host, !last || source_folder)?;
        }
        if !source_folder {
            return if names.is_empty() { Err("a file needs a path".into()) } else { layer.checked() };
        }
        let mut folders = vec![(key, source.to_owned())];
        while let Some((key, folder)) = folders.pop() {
            let read = |e: std::io::Error| format!("{}: {e}", folder.display());
            for item in std::fs::read_dir(&folder).map_err(read)? {
                let item = item.map_err(read)?;
                let host = item.path();
                let is_folder = kind(&host)?;
                let name = item.file_name();
                let name = name.to_str().ok_or_else(|| format!("{}: not UTF-8", host.display()))?;
                let child = layer.insert(&key, name, &host, is_folder)?;
                if is_folder {
                    folders.push((child, host));
                }
            }
        }
        layer.checked()
    }

    fn insert(&mut self, above: &str, name: &str, host: &Path, folder: bool) -> Result<String, String> {
        check_name(name)?;
        let shown = self.entries[above].shown.join(name);
        let mut key = above.to_owned();
        if !key.is_empty() {
            key.push('/');
        }
        key += &fold(name);
        if self.entries.len() > MOST_ENTRIES {
            return Err(format!("more than {MOST_ENTRIES} files and folders"));
        }
        let entry = Entry { shown, host: host.to_owned(), folder };
        if let Some(twin) = self.entries.insert(key.clone(), entry) {
            return Err(format!("{} and {} differ only in case", twin.host.display(), host.display()));
        }
        Ok(key)
    }

    /// The layer, unless the title has a file for a folder of it or a folder for a file.
    fn checked(self) -> Result<Layer, String> {
        // The title's own folders among the layer's, as they are on disk.
        let mut own = HashMap::new();
        for (key, entry) in &self.entries {
            let on_disk = if key.is_empty() {
                Some(self.root.clone())
            } else {
                let name = entry.shown.file_name().and_then(|n| n.to_str()).unwrap_or_default();
                own.get(parent(key)).and_then(|dir: &PathBuf| crate::fs::entry_on_disk(dir, name))
            };
            let Some(on_disk) = on_disk else { continue };
            if on_disk.is_dir() != entry.folder {
                let has = if entry.folder { "a file" } else { "a folder" };
                return Err(format!("the title has {has} at {key:?}"));
            }
            if entry.folder {
                own.insert(key.as_str(), on_disk);
            }
        }
        Ok(self)
    }

    /// How many files it shows.
    pub fn files(&self) -> usize {
        self.entries.values().filter(|e| !e.folder).count()
    }

    pub fn archives(&self) -> bool {
        self.entries.iter().any(|(path, e)| !e.folder && path.ends_with(".rpf"))
    }
}

/// Whether `path` is a folder; refused unless it is that or a plain file.
fn kind(path: &Path) -> Result<bool, String> {
    let kind = path.symlink_metadata().map_err(|e| format!("{}: {e}", path.display()))?.file_type();
    if kind.is_dir() || kind.is_file() {
        return Ok(kind.is_dir());
    }
    Err(format!("{}: neither a file nor a folder", path.display()))
}

impl Mount {
    fn new(root: PathBuf) -> Mount {
        let start = |path: &Path| fold(path.to_string_lossy().trim_end_matches('/'));
        let starts = [start(&root), start(&root.canonicalize().unwrap_or_else(|_| root.clone()))];
        Mount { root, starts, layers: Vec::new(), shown: Entries::new(), children: HashMap::new() }
    }

    /// The first path of `entries` that is shown already, with who shows it. Folders join.
    fn taken(&self, entries: &Entries) -> Option<(&str, &str)> {
        let (key, _) = entries
            .iter()
            .find(|(key, new)| self.shown.get(*key).is_some_and(|old| !(old.folder && new.folder)))?;
        let owner = self.layers.iter().find(|layer| layer.entries.contains_key(key))?;
        let (key, _) = owner.entries.get_key_value(key)?;
        Some((key, &owner.owner))
    }

    fn show(&mut self, entries: &Entries) {
        for (key, entry) in entries {
            if self.shown.contains_key(key) {
                continue;
            }
            self.shown.insert(key.clone(), entry.clone());
            if !key.is_empty() {
                self.children.entry(parent(key).to_owned()).or_default().push(key.clone());
            }
        }
    }

    /// The key of a path in this folder.
    fn key<'a>(&self, folded: &'a str) -> Option<&'a str> {
        self.starts.iter().find_map(|start| match folded.strip_prefix(start.as_str())? {
            "" => Some(""),
            rest => rest.strip_prefix('/'),
        })
    }
}

/// Shows `layer` for the mod `owner` until [`remove`] takes the handle. A path belongs to the first
/// that shows a file there: a layer with a file, or a folder for a file, where another is shown is
/// refused whole, and the refusal names both.
pub fn add(layer: Layer, owner: &str) -> Result<u64, String> {
    let mut state = STATE.write().unwrap_or_else(|e| e.into_inner());
    let at = match state.mounts.iter().position(|m| m.root == layer.root) {
        Some(at) => at,
        None => {
            state.mounts.push(Mount::new(layer.root));
            state.mounts.len() - 1
        }
    };
    if let Some((path, first)) = state.mounts[at].taken(&layer.entries) {
        return Err(format!("{path:?} is already shown by the mod {first:?}"));
    }
    let handle = state.next;
    state.next += 1;
    let mount = &mut state.mounts[at];
    mount.show(&layer.entries);
    mount.layers.push(Added { handle, owner: owner.into(), entries: layer.entries });
    ACTIVE.store(true, Ordering::Release);
    Ok(handle)
}

/// Stops showing what [`add`] returned `handle` for. Files the title has open stay as they are.
/// False if `handle` names nothing shown.
pub fn remove(handle: u64) -> bool {
    let mut state = STATE.write().unwrap_or_else(|e| e.into_inner());
    let found = state.mounts.iter().enumerate().find_map(|(at, mount)| {
        Some((at, mount.layers.iter().position(|layer| layer.handle == handle)?))
    });
    let Some((at, layer)) = found else { return false };
    let mount = &mut state.mounts[at];
    mount.layers.remove(layer);
    let layers = std::mem::take(&mut mount.layers);
    mount.shown.clear();
    mount.children.clear();
    for layer in &layers {
        mount.show(&layer.entries);
    }
    mount.layers = layers;
    if mount.layers.is_empty() {
        state.mounts.remove(at);
    }
    ACTIVE.store(!state.mounts.is_empty(), Ordering::Release);
    true
}

fn with_shown<T>(path: &Path, f: impl Fn(&Mount, &str) -> Option<T>) -> Option<T> {
    let folded = fold(&path.to_string_lossy());
    state().mounts.iter().find_map(|mount| f(mount, mount.key(&folded)?))
}

/// What is shown at `path`, an absolute host path without `.` or `..`.
pub(crate) fn find(path: &Path) -> Option<Entry> {
    with_shown(path, |mount, key| mount.shown.get(key).cloned())
}

/// What is shown in the folder `path`; None unless it is a folder on the way to something shown.
pub(crate) fn children(path: &Path) -> Option<Vec<Entry>> {
    with_shown(path, |mount, key| {
        mount.shown.get(key).filter(|entry| entry.folder)?;
        let keys = mount.children.get(key).map_or(&[][..], Vec::as_slice);
        Some(keys.iter().filter_map(|key| mount.shown.get(key).cloned()).collect())
    })
}
