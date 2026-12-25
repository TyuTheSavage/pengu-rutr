mod cli;
mod crash;
mod environment;
pub(crate) mod gpu;
mod lost;
pub(crate) mod marker;
mod perf;
mod session;
mod storage;
mod transport;

use std::collections::BTreeSet;
use std::io::{Read, Write};
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, ensure};
use pengvin_core::diagnostics::{
    Attachment, Bug, Envelope, Environment, FileKind, Payload, PerformanceReport, SCHEMA,
    Stability, TEXT_LIMIT,
};
use pengvin_core::paths;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub use cli::Cli;
#[cfg(feature = "launcher")]
pub use environment::manual;
pub use environment::{Runtime, display};
pub use pengvin_core::diagnostics::{Category, FILE_BYTES, MAX_FILES, TOTAL_BYTES};
pub use session::{Handoff, Recorder};
pub use transport::{Delivery, deliver_after_exit};
#[cfg(feature = "launcher")]
pub use transport::retry_in;

pub const EXTENSIONS: &[&str] = &[
    "png", "jpg", "jpeg", "pvlight", "pvprof", "json", "dmp", "log", "txt",
];

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct Consent {
    pub performance: bool,
    pub stability: bool,
    pub mods: bool,
    pub dumps: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    pub epoch: u64,
    pub context: Option<Environment>,
    pub consent: Consent,
    pub invite: bool,
    pub changed: bool,
    pub entries: Vec<Entry>,
    pub evidence: Vec<Evidence>,
    pub fields: Vec<Field>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Entry {
    pub id: String,
    pub created: u64,
    pub kind: String,
    pub status: String,
    pub reply: String,
    pub sequence: i64,
    pub failure: String,
    pub can_retry: bool,
    pub fix_pr: Option<u32>,
    pub fixed_in: Option<String>,
    pub manual: bool,
    pub can_reply: bool,
    pub bytes: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Evidence {
    pub path: PathBuf,
    pub kind: String,
    pub created: u64,
    pub bytes: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Field {
    pub permission: String,
    pub name: String,
    pub added: bool,
}

#[derive(Clone)]
pub struct Included {
    pub name: String,
    pub content: Arc<Vec<u8>>,
}

pub struct Selection {
    file: std::fs::File,
    metadata: std::fs::Metadata,
}

impl Selection {
    pub fn open(path: &Path) -> anyhow::Result<Self> {
        ensure!(extension(path).is_some(), "Unsupported attachment");
        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)?;
        let metadata = file.metadata()?;
        ensure!(metadata.is_file(), "Choose a regular file");
        Ok(Self { file, metadata })
    }

    pub fn size(&self) -> u64 {
        self.metadata.len()
    }

    pub fn read(mut self, limit: usize) -> anyhow::Result<Vec<u8>> {
        let len = self.size();
        ensure!(
            len > 0 && len <= limit.min(FILE_BYTES) as u64,
            "Choose nonempty files up to 32 MiB each and 64 MiB in total"
        );
        let mut bytes = Vec::with_capacity(len as usize);
        (&mut self.file).take(len).read_to_end(&mut bytes)?;
        let version = |m: &std::fs::Metadata| {
            (
                m.len(),
                m.mtime(),
                m.mtime_nsec(),
                m.ctime(),
                m.ctime_nsec(),
            )
        };
        ensure!(
            bytes.len() as u64 == len && version(&self.file.metadata()?) == version(&self.metadata),
            "The file changed. Choose it again."
        );
        Ok(bytes)
    }
}

pub struct Draft {
    pub epoch: u64,
    pub context: Option<Environment>,
    pub category: Category,
    pub actual: String,
    pub expected: String,
    pub files: Vec<Included>,
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn home() -> PathBuf {
    if let Some((id, _)) = cli::development() {
        return paths::state_home()
            .join("diagnostics-local")
            .join(id.to_string());
    }
    paths::state_home().join("diagnostics")
}

fn private(path: &Path) -> std::io::Result<()> {
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(path)
}

fn dumps_allowed() -> bool {
    storage::preferences().is_ok_and(|p| p.effective().dumps)
}

pub fn enable_marking() {
    marker::install(marker::Setup {
        dir: home().join("evidence"),
        report: Box::new(|event| {
            if let marker::Report::Marked(mark) = event
                && mark.history
                && let Some(channel) = crate::CHANNEL.get()
            {
                channel.send(&crate::run::channel::Message::Diagnostic(Runtime::Mark(
                    mark,
                )));
            }
        }),
    });
}

fn extension(path: &Path) -> Option<FileKind> {
    Some(
        match path.extension()?.to_str()?.to_ascii_lowercase().as_str() {
            "png" => FileKind::Png,
            "jpg" | "jpeg" => FileKind::Jpeg,
            "pvlight" => FileKind::Pvlight,
            "pvprof" => FileKind::Pvprof,
            "json" => FileKind::Json,
            "dmp" => FileKind::Dmp,
            "log" => FileKind::Log,
            "txt" => FileKind::Txt,
            _ => return None,
        },
    )
}

fn evidence() -> Vec<Evidence> {
    let mut items: Vec<_> = std::fs::read_dir(home().join("evidence"))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            let meta = entry.metadata().ok().filter(|m| m.is_file())?;
            let created = meta
                .modified()
                .ok()?
                .duration_since(UNIX_EPOCH)
                .ok()?
                .as_secs();
            let file = entry.file_name();
            let file = file.to_str()?;
            let kind = match extension(&path)? {
                FileKind::Png | FileKind::Jpeg => "screenshot",
                FileKind::Dmp => "crash",
                FileKind::Pvlight | FileKind::Pvprof => "capture",
                _ if file.ends_with("-prompts.json") => "prompts",
                _ if file.ends_with("-mods.json") => "mods",
                _ if file.contains("controls") => "controls",
                _ if file.ends_with("-frames.json") => "capture",
                _ if file.contains("crash") => "crash",
                _ => "mark",
            };
            Some(Evidence {
                path,
                kind: kind.into(),
                created,
                bytes: meta.len(),
            })
        })
        .collect();
    items.sort_by_key(|e| std::cmp::Reverse(e.created));
    items
}

pub fn erase_evidence(path: &Path) -> Result<(), String> {
    if path.parent() != Some(home().join("evidence").as_path()) || extension(path).is_none() {
        return Err("Not a diagnostic file".into());
    }
    std::fs::remove_file(path).map_err(|e| e.to_string())
}

#[derive(Clone, Default, Serialize, Deserialize)]
struct Manifest {
    #[serde(default)]
    schema: u16,
    fields: BTreeSet<(String, String)>,
}

fn manifest() -> &'static Manifest {
    static MANIFEST: OnceLock<Manifest> = OnceLock::new();
    MANIFEST.get_or_init(|| {
        let mut fields = BTreeSet::new();
        let environment = schemars::schema_for!(Environment).to_value();
        let performance = schemars::schema_for!(PerformanceReport).to_value();
        let stability = schemars::schema_for!(Stability).to_value();
        for (permission, schema) in [("performance", &performance), ("stability", &stability)] {
            for tree in [&environment, schema] {
                let definitions = tree["$defs"]
                    .as_object()
                    .into_iter()
                    .flat_map(|defs| defs.iter().map(|(k, v)| (k.as_str(), v)));
                for (name, ty) in definitions.chain(std::iter::once((
                    tree["title"].as_str().unwrap_or(permission),
                    tree,
                ))) {
                    for key in ty["properties"]
                        .as_object()
                        .into_iter()
                        .flat_map(|o| o.keys())
                    {
                        let permission = match (name, key.as_str()) {
                            ("Mod", _) | ("Stability", "mods") => "mods",
                            _ => permission,
                        };
                        fields.insert((permission.into(), format!("{name}.{key}")));
                    }
                }
            }
        }
        for field in [
            "Registers",
            "Thread stacks",
            "Loaded modules",
            "Exception context",
            "Process maps",
            "Process status",
            "Code at fault",
            "Local crash details",
        ] {
            fields.insert(("dumps".into(), field.into()));
        }
        Manifest {
            schema: SCHEMA,
            fields,
        }
    })
}

pub fn fields() -> Vec<Field> {
    shared_fields(storage::preferences().ok().and_then(|p| p.manifest))
}

fn shared_fields(old: Option<Manifest>) -> Vec<Field> {
    manifest()
        .fields
        .iter()
        .map(|item| Field {
            permission: item.0.clone(),
            name: item.1.clone(),
            added: old
                .as_ref()
                .is_some_and(|prior| !prior.fields.contains(item)),
        })
        .collect()
}

pub fn snapshot() -> anyhow::Result<Snapshot> {
    let mut snapshot = storage::snapshot()?;
    snapshot.evidence = evidence();
    Ok(snapshot)
}

pub fn save(consent: Consent, epoch: u64) -> Result<(), String> {
    storage::configure(Some((consent, epoch))).map_err(|e| e.to_string())
}

pub fn dismiss() -> Result<(), String> {
    storage::configure(None).map_err(|e| e.to_string())
}

pub fn inspect(id: &str) -> Result<String, String> {
    storage::inspect(id, false).map_err(|e| e.to_string())
}

pub fn record_bytes(id: &str) -> Result<Vec<u8>, String> {
    storage::inspect(id, true)
        .map(String::into_bytes)
        .map_err(|e| e.to_string())
}

pub fn export(id: &str, path: &Path) -> Result<(), String> {
    save_copy(path, &record_bytes(id)?).map_err(|e| e.to_string())
}

pub fn save_copy(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    file.write_all(bytes)?;
    file.persist(path)?;
    Ok(())
}

pub fn erase(id: &str) -> Result<(), String> {
    storage::erase(Some(id)).map_err(|e| e.to_string())
}

pub fn erase_all() -> Result<(), String> {
    storage::erase(None).map_err(|e| e.to_string())?;
    for dir in ["review", "evidence"] {
        let files = match std::fs::read_dir(home().join(dir)) {
            Ok(files) => files,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.to_string()),
        };
        for entry in files {
            let path = entry.map_err(|e| e.to_string())?.path();
            if let Err(error) = std::fs::remove_file(path)
                && error.kind() != std::io::ErrorKind::NotFound
            {
                return Err(error.to_string());
            }
        }
    }
    Ok(())
}

pub fn submit(draft: Draft) -> Result<(), String> {
    prepare(draft).map_err(|e| e.to_string())
}

fn prepare(draft: Draft) -> anyhow::Result<()> {
    ensure!(!draft.actual.trim().is_empty(), "Describe what happened");
    ensure!(
        draft.actual.chars().count() <= TEXT_LIMIT && draft.expected.chars().count() <= TEXT_LIMIT,
        "Use up to {TEXT_LIMIT} characters per field"
    );
    ensure!(
        draft.files.len() <= MAX_FILES,
        "Choose up to {MAX_FILES} files"
    );
    let mut files = Vec::new();
    let mut remaining = TOTAL_BYTES;
    for file in &draft.files {
        let kind = extension(Path::new(&file.name)).context("Unsupported attachment")?;
        let bytes = file.content.as_slice();
        ensure!(
            !bytes.is_empty() && bytes.len() <= remaining.min(FILE_BYTES),
            "Choose nonempty files up to 32 MiB each and 64 MiB in total"
        );
        remaining -= bytes.len();
        files.push(Attachment {
            kind,
            bytes: bytes.len() as u64,
            sha256: format!("{:x}", Sha256::digest(bytes)),
        });
    }
    let payload = Payload::Bug(Bug {
        category: draft.category,
        actual: draft.actual,
        expected: draft.expected,
        files,
    });
    storage::submit(
        draft.epoch,
        &Envelope {
            schema: SCHEMA,
            environment: draft.context,
            payload,
        },
        &draft.files,
    )
}

pub fn follow_up(id: &str, text: &str) -> Result<(), String> {
    storage::follow_up(id, text).map_err(|e| e.to_string())
}

pub fn refresh(delivery: Delivery) -> Result<(), String> {
    transport::drain(delivery).map_err(|error| error.to_string())
}
