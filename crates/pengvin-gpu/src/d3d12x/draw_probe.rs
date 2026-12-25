//! `dev.draw_probe`: finds which shaders draw a part of the picture, while the title runs.
//!
//! The setting names a folder. A thread looks at it five times a second:
//! - `skip`: program ids in hex (`3648eefc`), one a line, `#` starts a comment. Every draw whose pipeline holds one of
//!   them, and every dispatch of one, is not recorded, from the next list on. Writing the file again changes the set;
//!   an empty or removed file skips nothing. Halving the set and looking at the screen finds the shader that draws a
//!   pixel. Later work reads what a skipped dispatch would have written, so skipping compute can hang the card itself.
//! - `census` (any content, a number of milliseconds or empty for 100): for that long, every draw is counted by its
//!   pipeline's programs and targets and every dispatch by its program, then `census-N.txt` lists them in the order
//!   first drawn or dispatched, and `census` is removed.
//! - `dump`: program ids as in `skip`. The next draw that uses one writes its code as the card's machine code,
//!   `program-ID-STAGE-wave32|wave64.bin`, once each; then `dump` is removed.
//!
//! Off (no folder), a draw reads one atomic.

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::{Duration, Instant};

use pengvin_probe::Mutex;

use super::pipeline::{CodeBlob, Targets};
use pengvin_shader::native::HwStage;

static ON: AtomicBool = AtomicBool::new(false);
static SKIPPING: AtomicBool = AtomicBool::new(false);
static COUNTING: AtomicBool = AtomicBool::new(false);
static DUMPING: AtomicBool = AtomicBool::new(false);
static DUMP: Mutex<Option<HashSet<u32>>> = Mutex::new(None);
static READY: Mutex<Vec<(HwStage, CodeBlob, bool)>> = Mutex::new(Vec::new());
static SKIP: RwLock<Option<Arc<HashSet<u32>>>> = RwLock::new(None);
static SKIPPED: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Key {
    programs: [u32; 4],
    colors: [u32; 8],
    count: u8,
    depth: u32,
    samples: u32,
}

static COUNTS: Mutex<BTreeMap<Key, (u64, u64)>> = Mutex::new(BTreeMap::new());
/// Compute programs counted for the census: (order first dispatched, dispatches).
static DISPATCHES: Mutex<BTreeMap<u32, (u64, u64)>> = Mutex::new(BTreeMap::new());

/// Starts the folder's watcher: once, from the settings.
pub fn start(dir: Option<PathBuf>) {
    static STARTED: OnceLock<()> = OnceLock::new();
    let Some(dir) = dir else { return };
    STARTED.get_or_init(|| {
        if let Err(why) = std::fs::create_dir_all(&dir) {
            tracing::warn!(dir = %dir.display(), %why, "dev.draw_probe: the folder could not be made; the probe is off");
            return;
        }
        tracing::info!(dir = %dir.display(), "dev.draw_probe: watching skip and census");
        let spawned = std::thread::Builder::new().name("draw-probe".into()).spawn(move || watch(&dir));
        if let Err(why) = spawned {
            tracing::warn!(%why, "dev.draw_probe: no watcher thread");
        } else {
            ON.store(true, Relaxed);
        }
    });
}

#[inline]
pub(super) fn active() -> bool {
    ON.load(Relaxed)
}

pub(super) fn skipped(programs: [u32; 4], targets: &Targets, pipeline: &super::pipeline::PipelineState) -> bool {
    if COUNTING.load(Relaxed) {
        count(programs, targets);
    }
    if DUMPING.load(Relaxed) {
        dump(programs, pipeline);
    }
    if !SKIPPING.load(Relaxed) {
        return false;
    }
    let set = SKIP.read().unwrap_or_else(|e| e.into_inner()).clone();
    let out = set.is_some_and(|set| programs.iter().any(|p| *p != 0 && set.contains(p)));
    if out {
        SKIPPED.fetch_add(1, Relaxed);
    }
    out
}

/// Whether a dispatch of this compute program is left out; counts it for a census.
pub(super) fn skips_dispatch(program: u32) -> bool {
    if COUNTING.load(Relaxed) {
        let mut counts = DISPATCHES.lock().unwrap_or_else(|e| e.into_inner());
        if COUNTING.load(Relaxed) {
            let order = counts.len() as u64;
            counts.entry(program).or_insert((order, 0)).1 += 1;
        }
    }
    if !SKIPPING.load(Relaxed) {
        return false;
    }
    let out = SKIP.read().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|set| set.contains(&program));
    if out {
        SKIPPED.fetch_add(1, Relaxed);
    }
    out
}

fn dump(programs: [u32; 4], pipeline: &super::pipeline::PipelineState) {
    let mut asked = DUMP.lock().unwrap_or_else(|e| e.into_inner());
    let Some(ids) = asked.as_mut() else { return };
    if !programs.iter().any(|p| ids.contains(p)) {
        return;
    }
    let Some(stages) = pipeline.graphics_programs() else { return };
    for (stage, code, opts) in stages.iter() {
        let id = code.program_id();
        if !ids.remove(&id) {
            continue;
        }
        READY.lock().unwrap_or_else(|e| e.into_inner()).push((*stage, code.clone(), opts.wave64));
    }
    if ids.is_empty() {
        *asked = None;
        DUMPING.store(false, Relaxed);
    }
}

fn count(programs: [u32; 4], targets: &Targets) {
    let key = Key { programs, colors: targets.colors, count: targets.count, depth: targets.depth, samples: targets.samples };
    let mut counts = COUNTS.lock().unwrap_or_else(|e| e.into_inner());
    if !COUNTING.load(Relaxed) {
        return;
    }
    let order = counts.len() as u64;
    counts.entry(key).or_insert((order, 0)).1 += 1;
}

fn write_programs(dir: &Path) {
    let ready = std::mem::take(&mut *READY.lock().unwrap_or_else(|e| e.into_inner()));
    for (stage, code, wave64) in ready {
        let id = code.program_id();
        let out = dir.join(format!("program-{id:08x}-{stage:?}-wave{}.bin", if wave64 { 64 } else { 32 }));
        let write = || -> std::io::Result<()> {
            let mut file = tempfile::NamedTempFile::new_in(dir)?;
            file.write_all(&code.bytes())?;
            file.persist(&out)?;
            Ok(())
        };
        match write() {
            Ok(()) => tracing::info!(file = %out.display(), "dev.draw_probe: program written"),
            Err(why) => tracing::warn!(file = %out.display(), %why, "dev.draw_probe: program not written"),
        }
    }
}

fn request(dir: &Path, name: &str) -> Option<String> {
    let path = dir.join(name);
    if !path.is_file() {
        return None;
    }
    let pending = tempfile::NamedTempFile::new_in(dir).ok()?.into_temp_path();
    std::fs::rename(&path, &pending).ok()?;
    match std::fs::read_to_string(&pending) {
        Ok(text) => Some(text),
        Err(why) => {
            tracing::warn!(name, %why, "dev.draw_probe: request not read");
            let _ = pending.persist_noclobber(&path);
            None
        }
    }
}

fn read_skip(path: &Path) {
    let set = match std::fs::read_to_string(path) {
        Ok(text) => parse_ids(&text),
        Err(why) if why.kind() == std::io::ErrorKind::NotFound => HashSet::new(),
        Err(_) => return,
    };
    let mut skip = SKIP.write().unwrap_or_else(|e| e.into_inner());
    if skip.as_deref().map_or(set.is_empty(), |old| *old == set) {
        return;
    }
    let size = set.len();
    *skip = (!set.is_empty()).then(|| Arc::new(set));
    SKIPPING.store(size != 0, Relaxed);
    let was = SKIPPED.swap(0, Relaxed);
    tracing::info!(programs = size, skipped_before = was, "dev.draw_probe: skip set read");
}

fn write_census(dir: &Path, serial: &mut u64, ms: u64) -> std::io::Result<()> {
    COUNTING.store(false, Relaxed);
    let counts = std::mem::take(&mut *COUNTS.lock().unwrap_or_else(|e| e.into_inner()));
    let dispatches = std::mem::take(&mut *DISPATCHES.lock().unwrap_or_else(|e| e.into_inner()));
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    file.write_all(census_text(&counts, &dispatches, ms).as_bytes())?;
    loop {
        *serial += 1;
        let out = dir.join(format!("census-{serial}.txt"));
        match file.persist_noclobber(&out) {
            Ok(_) => {
                tracing::info!(file = %out.display(), kinds = counts.len(), "dev.draw_probe: census written");
                return Ok(());
            }
            Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => file = e.file,
            Err(e) => return Err(e.error),
        }
    }
}

fn watch(dir: &Path) {
    let skip = dir.join("skip");
    let mut serial = 0;
    let mut census = None;
    let interval = Duration::from_millis(200);
    loop {
        if let Some((end, ms)) = census && Instant::now() >= end {
            if let Err(why) = write_census(dir, &mut serial, ms) {
                tracing::warn!(%why, "dev.draw_probe: census not written");
            }
            census = None;
        }
        read_skip(&skip);
        write_programs(dir);
        if let Some(text) = request(dir, "dump") {
            let ids = parse_ids(&text);
            tracing::info!(programs = ids.len(), "dev.draw_probe: dumping the next draws' programs");
            let mut asked = DUMP.lock().unwrap_or_else(|e| e.into_inner());
            *asked = (!ids.is_empty()).then_some(ids);
            DUMPING.store(asked.is_some(), Relaxed);
        }
        if census.is_none() && let Some(asked) = request(dir, "census") {
            let ms = asked.trim().parse::<u64>().unwrap_or(100).clamp(10, 5000);
            census = Some((Instant::now() + Duration::from_millis(ms), ms));
            COUNTING.store(true, Relaxed);
        }
        let delay = census.map_or(interval, |(end, _)| end.saturating_duration_since(Instant::now()).min(interval));
        std::thread::park_timeout(delay);
    }
}

fn parse_ids(text: &str) -> HashSet<u32> {
    text.lines()
        .filter_map(|line| line.split('#').next())
        .flat_map(|line| line.split([' ', ',', '\t']))
        .filter_map(|word| {
            let word = word.trim();
            let word = word.rsplit('-').next().unwrap_or(word);
            u32::from_str_radix(word.trim_start_matches("0x"), 16).ok()
        })
        .collect()
}

fn census_text(counts: &BTreeMap<Key, (u64, u64)>, dispatches: &BTreeMap<u32, (u64, u64)>, ms: u64) -> String {
    let mut rows: Vec<_> = counts.iter().collect();
    rows.sort_by_key(|(_, (first, _))| *first);
    let draws: u64 = rows.iter().map(|(_, (_, n))| n).sum();
    let mut text = format!("# {draws} draws in {ms} ms, {} kinds, in the order first drawn\n", rows.len());
    text.push_str("# programs (stage order of the pipeline) | draws | colour formats | depth format | samples\n");
    for (key, (_, n)) in rows {
        let programs: Vec<String> = key.programs.iter().filter(|p| **p != 0).map(|p| format!("{p:08x}")).collect();
        let colors: Vec<String> = key.colors[..usize::from(key.count).min(8)].iter().map(|c| c.to_string()).collect();
        let _ = writeln!(text, "{} | {n} | [{}] | {} | {}", programs.join(" "), colors.join(","), key.depth, key.samples);
    }
    let mut rows: Vec<_> = dispatches.iter().collect();
    rows.sort_by_key(|(_, (first, _))| *first);
    let total: u64 = rows.iter().map(|(_, (_, n))| n).sum();
    let _ = writeln!(text, "# {total} dispatches, {} compute programs, in the order first dispatched", rows.len());
    text.push_str("# program | dispatches\n");
    for (program, (_, n)) in rows {
        let _ = writeln!(text, "{program:08x} | {n}");
    }
    text
}
