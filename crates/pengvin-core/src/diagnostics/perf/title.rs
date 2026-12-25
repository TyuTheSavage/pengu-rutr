use std::io;
use std::os::fd::OwnedFd;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use super::shared::{self, Gauge, Record, Shared};
use super::{Settings, Subsystem};

const SCRIPT_FRESH: u8 = 16;
const GAUGES_EVERY: u64 = 64;

static SHARED: OnceLock<Shared> = OnceLock::new();
static PENDING: Mutex<Option<Settings>> = Mutex::new(None);

static LATENCY: AtomicU64 = AtomicU64::new(0);
static HELD: AtomicU64 = AtomicU64::new(0);
static COMPILES: AtomicU32 = AtomicU32::new(0);
static LINKS: AtomicU32 = AtomicU32::new(0);
static CONFIRMED: AtomicU32 = AtomicU32::new(0);
static GENERATED: AtomicU64 = AtomicU64::new(0);
static FRAME: AtomicU64 = AtomicU64::new(0);
static INPUT: AtomicU8 = AtomicU8::new(0);
static SCRIPT: AtomicU8 = AtomicU8::new(0);
static SCRIPT_LEFT: AtomicU8 = AtomicU8::new(0);
static SETTINGS: AtomicU8 = AtomicU8::new(0);
static BENCHMARK: AtomicBool = AtomicBool::new(false);
static REFRESH: AtomicU64 = AtomicU64::new(0);

fn get() -> Option<&'static Shared> {
    SHARED.get()
}

pub fn attach(fd: OwnedFd) -> io::Result<()> {
    let shared = Shared::open(fd)?;
    let kept = SHARED.get_or_init(|| shared);
    let pending = PENDING
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(settings) = pending.as_ref() {
        SETTINGS.store(kept.set_settings(settings), Relaxed);
    }
    kept.set_gauge(Gauge::RefreshMhz, REFRESH.load(Relaxed));
    kept.publish_benchmark(BENCHMARK.load(Relaxed));
    Ok(())
}

pub fn on() -> bool {
    SHARED.get().is_some()
}

pub fn frame(generated_total: u64) -> Option<u64> {
    let shared = get()?;
    let generated = generated_total.saturating_sub(GENERATED.swap(generated_total, Relaxed));
    let left = SCRIPT_LEFT.load(Relaxed);
    let mut flags = INPUT.load(Relaxed);
    if left != 0 {
        SCRIPT_LEFT.store(left - 1, Relaxed);
        flags |= shared::SCRIPT | SCRIPT.load(Relaxed);
    }
    if BENCHMARK.load(Relaxed) {
        flags |= shared::BENCHMARK;
    }
    shared.push(&Record {
        at_ns: shared::now_ns(),
        latency_us: (LATENCY.swap(0, Relaxed) / 1000).min(u64::from(u32::MAX)) as u32,
        held_us: (HELD.swap(0, Relaxed) / 1000).min(u64::from(u32::MAX)) as u32,
        generated: generated.min(15) as u8,
        confirmed: CONFIRMED.swap(0, Relaxed).min(15) as u8,
        compiles: COMPILES.swap(0, Relaxed).min(15) as u8,
        links: LINKS.swap(0, Relaxed).min(15) as u8,
        flags,
        settings: SETTINGS.load(Relaxed),
    });
    let frame = FRAME.fetch_add(1, Relaxed);
    frame.is_multiple_of(GAUGES_EVERY).then_some(frame)
}

pub fn latency(ns: u64) {
    if on() {
        LATENCY.store(ns.max(1000), Relaxed);
    }
}

pub fn held(ns: u64) {
    if on() {
        HELD.fetch_add(ns, Relaxed);
    }
}

pub fn compiled() {
    if on() {
        COMPILES.fetch_add(1, Relaxed);
    }
}

pub fn linked() {
    if on() {
        LINKS.fetch_add(1, Relaxed);
    }
}

pub fn confirmed() {
    if on() {
        CONFIRMED.fetch_add(1, Relaxed);
    }
}

pub fn input(found: bool, control: bool, menu: bool, focused: bool) {
    let Some(shared) = get() else {
        return;
    };
    let mut flags = 0;
    if found {
        flags |= shared::INPUT;
    }
    if control {
        flags |= shared::CONTROL;
    }
    if menu {
        flags |= shared::MENU;
    }
    if !focused {
        flags |= shared::UNFOCUSED;
    }
    INPUT.store(flags, Relaxed);
    shared.publish_input(flags);
    shared.step(Subsystem::Input);
}

pub fn script(loading: bool, cutscene: bool) {
    let Some(shared) = get() else {
        return;
    };
    let mut flags = 0;
    if loading {
        flags |= shared::LOADING;
    }
    if cutscene {
        flags |= shared::CUTSCENE;
    }
    SCRIPT.store(flags, Relaxed);
    SCRIPT_LEFT.store(SCRIPT_FRESH, Relaxed);
    shared.publish_script(flags | shared::SCRIPT);
    shared.step(Subsystem::Script);
}

pub fn benchmark(running: bool) {
    BENCHMARK.store(running, Relaxed);
    if let Some(shared) = get() {
        shared.publish_benchmark(running);
    }
}

pub fn settings(settings: &Settings) {
    let mut pending = PENDING
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if pending.as_ref() == Some(settings) {
        return;
    }
    *pending = Some(*settings);
    if let Some(shared) = get() {
        SETTINGS.store(shared.set_settings(settings), Relaxed);
    }
}

pub fn gauge(gauge: Gauge, value: u64) {
    if let Some(shared) = get() {
        shared.set_gauge(gauge, value);
    }
}

pub fn refresh(mhz: u64) {
    REFRESH.store(mhz, Relaxed);
    gauge(Gauge::RefreshMhz, mhz);
}

pub fn gauges_done() {
    if let Some(shared) = get() {
        shared.publish_gauges();
    }
}

pub fn step(subsystem: Subsystem) {
    if let Some(shared) = get() {
        shared.step(subsystem);
    }
}

pub struct Waiting(Option<(&'static Shared, Subsystem)>);

impl Drop for Waiting {
    fn drop(&mut self) {
        if let Some((shared, subsystem)) = self.0 {
            shared.leave(subsystem);
        }
    }
}

pub fn waiting(subsystem: Subsystem) -> Waiting {
    Waiting(get().map(|shared| {
        shared.enter(subsystem);
        (shared, subsystem)
    }))
}

pub fn mark() -> bool {
    let Some(shared) = get() else {
        return false;
    };
    shared.mark(shared::now_ns());
    true
}
