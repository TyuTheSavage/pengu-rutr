mod moment;
mod recording;

use std::io::Write;
use std::os::unix::fs::DirBuilderExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use pengvin_core::diagnostics::{Category, perf};
use pengvin_linux::thread::Class;
use pengvin_runtime::route::scene::MARKS;
use rico::keyboard_events::controls;
use serde::{Deserialize, Serialize};

const MOST_MARKS: u32 = 24;
const SHOT_MOST: Duration = Duration::from_secs(5);
const RESUME_MOST: Duration = Duration::from_secs(600);
const RESUME_SETTLE_MS: u64 = 600;
const NOTICE_MS: u32 = 3000;

pub struct Setup {
    pub dir: PathBuf,
    pub report: Box<dyn Fn(Report) + Send + Sync>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
    Menu,
    Hotkey,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mark {
    pub id: String,
    pub unix_ms: u64,
    pub session_ms: u64,
    pub at_ns: u64,
    pub history: bool,
    pub origin: Origin,
    pub paused: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Attached {
    pub mark: Option<String>,
    pub category: Category,
    pub file: String,
    pub bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Report {
    Marked(Mark),
    Attached(Attached),
}

struct Installed {
    dir: PathBuf,
    report: Box<dyn Fn(Report) + Send + Sync>,
    started: Instant,
}

static INSTALLED: OnceLock<Installed> = OnceLock::new();
static MADE: AtomicU32 = AtomicU32::new(0);
static MARKING: AtomicBool = AtomicBool::new(false);
static MARKED: AtomicBool = AtomicBool::new(false);
static PAUSED_AT: AtomicU64 = AtomicU64::new(0);
static LAST: Mutex<Option<(String, u64)>> = Mutex::new(None);
static RESUME: Mutex<Resume> = Mutex::new(Resume {
    coming: false,
    waiting: false,
    sharing: Vec::new(),
    prompts: None,
});

struct Resume {
    coming: bool,
    waiting: bool,
    sharing: Vec<String>,
    prompts: Option<Vec<controls::Prompt>>,
}

impl Resume {
    fn lock() -> MutexGuard<'static, Self> {
        RESUME.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn show(&self) {
        MARKED.store(self.coming || self.waiting, Ordering::Release);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Picture {
    Now,
    Resumed,
    Shared,
}

pub fn install(setup: Setup) {
    let installed = Installed {
        dir: setup.dir,
        report: setup.report,
        started: Instant::now(),
    };
    if INSTALLED.set(installed).is_ok() {
        MARKS.when(clear);
        pengvin_runtime::hud::on_mark(hotkey);
    }
}

pub fn key() -> Option<String> {
    let key = pengvin_runtime::hud::mark_key();
    key.bound().then(|| key.to_string())
}

pub fn available() -> bool {
    INSTALLED.get().is_some()
}

pub fn marked() -> bool {
    MARKED.load(Ordering::Relaxed)
}

pub fn recording() -> bool {
    controls::recording()
}

pub fn attachment(mark: &str, extension: &str) -> String {
    format!("{mark}.{extension}")
}

pub fn record_controls() {
    if let Some(installed) = INSTALLED.get() {
        recording::toggle(installed);
    }
}

pub fn mark(origin: Origin) -> Option<Mark> {
    let installed = INSTALLED.get()?;
    if MARKING.swap(true, Ordering::AcqRel) {
        return None;
    }
    let made = MADE.load(Ordering::Relaxed);
    if made >= MOST_MARKS {
        MARKING.store(false, Ordering::Release);
        tracing::warn!(
            most = MOST_MARKS,
            "moment not marked: this session already holds its most"
        );
        notice("No more marks this session");
        return None;
    }
    let paused = paused();
    let session_ms = session_ms(installed);
    let waiting = {
        let mut resume = Resume::lock();
        resume.coming = paused;
        resume.show();
        resume.waiting
    };
    if paused {
        PAUSED_AT.store(session_ms.max(1), Ordering::Relaxed);
    } else if !waiting {
        PAUSED_AT.store(0, Ordering::Relaxed);
    }
    let mark = Mark {
        id: format!("mark-{}-{}", stamp(), made + 1),
        unix_ms: unix_ms(),
        session_ms,
        at_ns: perf::shared::now_ns(),
        history: perf::title::mark(),
        origin,
        paused,
    };
    MADE.store(made + 1, Ordering::Relaxed);
    let job = mark.clone();
    let spawned = pengvin_linux::thread::spawn(Class::Background, "moment mark", 0, move || {
        preserve(installed, job)
    });
    if let Err(error) = spawned {
        let mut resume = Resume::lock();
        resume.coming = false;
        resume.show();
        drop(resume);
        MADE.store(made, Ordering::Relaxed);
        MARKING.store(false, Ordering::Release);
        tracing::warn!(%error, "moment not marked");
        notice("Couldn't mark this moment");
        return None;
    }
    tracing::info!(id = %mark.id, ?origin, paused, "moment marked");
    if origin == Origin::Hotkey {
        notice("Moment marked");
    }
    Some(mark)
}

fn hotkey() {
    mark(Origin::Hotkey);
}

fn paused() -> bool {
    crate::pengvin_menu::menu::pause_is_open() || crate::pengvin_menu::page::is_active()
}

fn session_ms(installed: &Installed) -> u64 {
    installed.started.elapsed().as_millis() as u64
}

fn clear() -> bool {
    let Some(installed) = INSTALLED.get() else {
        return true;
    };
    let now = session_ms(installed);
    if paused() {
        PAUSED_AT.store(now.max(1), Ordering::Relaxed);
        return false;
    }
    let paused_at = PAUSED_AT.load(Ordering::Relaxed);
    if paused_at != 0 && now.saturating_sub(paused_at) < RESUME_SETTLE_MS {
        return false;
    }
    let mut resume = Resume::lock();
    if resume.waiting {
        resume.prompts.get_or_insert_with(controls::prompts);
    }
    true
}

fn notice(text: &str) {
    pengvin_runtime::mods::notice(text, NOTICE_MS);
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn stamp() -> String {
    crate::run::clock::compact(crate::run::clock::now())
}

fn private(dir: &Path) -> std::io::Result<()> {
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)
}

fn write(dir: &Path, name: &str, body: &[u8]) -> std::io::Result<u64> {
    private(dir)?;
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    file.write_all(body)?;
    file.persist(dir.join(name)).map_err(|error| error.error)?;
    Ok(body.len() as u64)
}

fn attach(
    installed: &Installed,
    mark: Option<String>,
    category: Category,
    name: String,
    body: &[u8],
) -> bool {
    match write(&installed.dir, &name, body) {
        Ok(bytes) => {
            (installed.report)(Report::Attached(Attached {
                mark,
                category,
                file: name,
                bytes,
            }));
            true
        }
        Err(error) => {
            tracing::warn!(%error, file = %name, "diagnostic evidence not written");
            false
        }
    }
}

fn preserve(installed: &'static Installed, mark: Mark) {
    (installed.report)(Report::Marked(mark.clone()));
    *LAST.lock().unwrap_or_else(|e| e.into_inner()) = Some((mark.id.clone(), mark.unix_ms));
    let mods = moment::mods();
    let details = serde_json::to_vec_pretty(&moment::read(&mark, &mods));
    if !mods.is_empty()
        && let Ok(body) = serde_json::to_vec_pretty(&mods)
    {
        attach(
            installed,
            Some(mark.id.clone()),
            Category::Mods,
            format!("{}-mods.json", mark.id),
            &body,
        );
    }
    let picture = picture(&mark);
    if picture == Picture::Now {
        shoot(installed, &mark, SHOT_MOST);
    }
    let saved = match details {
        Ok(body) => attach(
            installed,
            Some(mark.id.clone()),
            Category::Other,
            attachment(&mark.id, "json"),
            &body,
        ),
        Err(error) => {
            tracing::warn!(%error, "moment details not written");
            false
        }
    };
    if !saved {
        notice("Couldn't save this moment");
    }
    MARKING.store(false, Ordering::Release);
    match picture {
        Picture::Now => add_sky(installed, std::iter::once(&mark.id)),
        Picture::Resumed => resumed(installed, &mark),
        Picture::Shared => {}
    }
}

fn add_sky<'a>(installed: &Installed, marks: impl Iterator<Item = &'a String>) {
    let Some(sky) = moment::sky().and_then(|sky| serde_json::to_value(sky).ok()) else {
        return;
    };
    for id in marks {
        let name = attachment(id, "json");
        let details = std::fs::read(installed.dir.join(&name))
            .ok()
            .and_then(|body| serde_json::from_slice(&body).ok());
        let Some(serde_json::Value::Object(mut details)) = details else {
            continue;
        };
        details.insert("sky".into(), sky.clone());
        if let Ok(body) = serde_json::to_vec_pretty(&details) {
            attach(installed, Some(id.clone()), Category::Other, name, &body);
        }
    }
}

fn picture(mark: &Mark) -> Picture {
    let mut resume = Resume::lock();
    resume.coming = false;
    let picture = if resume.waiting {
        resume.sharing.push(mark.id.clone());
        Picture::Shared
    } else if mark.paused {
        resume.waiting = true;
        Picture::Resumed
    } else {
        Picture::Now
    };
    resume.show();
    picture
}

fn resumed(installed: &Installed, mark: &Mark) {
    let shot = shoot(installed, mark, RESUME_MOST);
    let (sharing, prompts) = {
        let mut resume = Resume::lock();
        resume.waiting = false;
        resume.show();
        (std::mem::take(&mut resume.sharing), resume.prompts.take())
    };
    if shot.is_some() {
        add_sky(installed, std::iter::once(&mark.id).chain(&sharing));
    }
    if shot.is_some()
        && let Some(prompts) = prompts.filter(|items| !items.is_empty())
        && let Ok(body) = serde_json::to_vec_pretty(&prompts)
    {
        for id in std::iter::once(&mark.id).chain(&sharing) {
            attach(
                installed,
                Some(id.clone()),
                Category::Controls,
                format!("{id}-prompts.json"),
                &body,
            );
        }
    }
    if sharing.is_empty() {
        return;
    }
    let Some(path) = shot else {
        tracing::warn!(marks = sharing.len(), "moment screenshot not shared");
        return;
    };
    match std::fs::read(&path) {
        Ok(body) => {
            for id in sharing {
                let name = attachment(&id, "png");
                attach(installed, Some(id), Category::Graphics, name, &body);
            }
        }
        Err(error) => tracing::warn!(%error, "moment screenshot not shared"),
    }
}

fn shoot(installed: &Installed, mark: &Mark, most: Duration) -> Option<PathBuf> {
    if let Err(error) = private(&installed.dir) {
        tracing::warn!(%error, "moment screenshot not taken");
        return None;
    }
    let name = attachment(&mark.id, "png");
    match MARKS.ask_and_wait(installed.dir.join(&name), most) {
        Ok(path) => {
            let bytes = std::fs::metadata(&path).map_or(0, |meta| meta.len());
            (installed.report)(Report::Attached(Attached {
                mark: Some(mark.id.clone()),
                category: Category::Graphics,
                file: name,
                bytes,
            }));
            Some(path)
        }
        Err(why) => {
            tracing::warn!(%why, "moment screenshot not taken");
            None
        }
    }
}
