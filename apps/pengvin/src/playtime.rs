//! Time played per profile, as Steam keeps it: the total and when the title last ran. Counted while the title runs,
//! a minute at a time, so a run that crashes or is killed still counts up to its last minute.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

const STEP: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Played {
    pub seconds: u64,
    /// Unix time the title last ran until; 0 for never.
    pub last: i64,
}

fn file() -> PathBuf {
    pengvin_core::paths::state_home().join("playtime.json")
}

fn key(profile: Option<&str>) -> &str {
    profile.unwrap_or("default")
}

fn all(path: &Path) -> BTreeMap<String, Played> {
    std::fs::read(path).ok().and_then(|bytes| serde_json::from_slice(&bytes).ok()).unwrap_or_default()
}

pub fn read(profile: Option<&str>) -> Played {
    all(&file()).get(key(profile)).copied().unwrap_or_default()
}

pub fn total() -> u64 {
    all(&file()).values().map(|played| played.seconds).sum()
}

fn add_to(path: &Path, profile: Option<&str>, seconds: u64, now: i64) {
    let mut all = all(path);
    let played = all.entry(key(profile).to_owned()).or_default();
    played.seconds += seconds;
    played.last = now;
    let Ok(text) = serde_json::to_vec_pretty(&all) else { return };
    // Written beside and renamed over, so a crash mid-write cannot lose the totals.
    let temp = path.with_extension("json.new");
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    if std::fs::write(&temp, text).is_ok() {
        let _ = std::fs::rename(&temp, path);
    }
}

/// Counts while it lives: started when the title starts, dropped when it ends.
pub struct Counting {
    stop: Arc<(Mutex<bool>, Condvar)>,
    thread: Option<JoinHandle<()>>,
}

impl Counting {
    pub fn start(profile: Option<String>) -> Self {
        Self::start_at(file(), profile, STEP)
    }

    fn start_at(path: PathBuf, profile: Option<String>, step: Duration) -> Self {
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let flag = stop.clone();
        let thread = std::thread::Builder::new()
            .name("pengvin playtime".into())
            .spawn(move || {
                let (lock, wake) = &*flag;
                let mut since = Instant::now();
                let mut stopped = lock.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if !*stopped {
                        stopped = wake.wait_timeout(stopped, step).unwrap_or_else(|e| e.into_inner()).0;
                    }
                    let seconds = since.elapsed().as_secs();
                    since += Duration::from_secs(seconds);
                    if seconds > 0 {
                        add_to(&path, profile.as_deref(), seconds, crate::run::clock::now());
                    }
                    if *stopped {
                        break;
                    }
                }
            })
            .ok();
        Self { stop, thread }
    }
}

impl Drop for Counting {
    fn drop(&mut self) {
        *self.stop.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.stop.1.notify_all();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
