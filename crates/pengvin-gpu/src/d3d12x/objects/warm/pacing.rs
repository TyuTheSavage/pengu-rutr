use std::cell::Cell;
use std::sync::{
    LazyLock,
    atomic::{AtomicU64, AtomicUsize, Ordering},
    mpsc,
};
use std::time::{Duration, Instant};

static START: LazyLock<Instant> = LazyLock::new(Instant::now);
static LAST: AtomicU64 = AtomicU64::new(0);
static PAUSE: AtomicU64 = AtomicU64::new(0);
static JOURNAL: AtomicU64 = AtomicU64::new(0);
static MENU_EXIT: AtomicU64 = AtomicU64::new(u64::MAX);
static FRAMES: AtomicU64 = AtomicU64::new(0);
static TYPICAL: AtomicU64 = AtomicU64::new(0);

fn now() -> u64 {
    START.elapsed().as_micros() as u64
}

pub(in crate::d3d12x) fn journal_activity() {
    JOURNAL.fetch_max(now() + 750_000, Ordering::Relaxed);
}

pub(in crate::d3d12x) fn present() {
    let time = now();
    let previous = LAST.swap(time, Ordering::Relaxed);
    FRAMES.fetch_add(1, Ordering::Relaxed);
    if previous == 0 {
        return;
    }
    let delta = time.saturating_sub(previous);
    let typical = TYPICAL.load(Ordering::Relaxed);
    if delta > typical.saturating_mul(3) / 2 + 2_000 && typical > 0 {
        PAUSE.fetch_max(time + 750_000, Ordering::Relaxed);
    }
    if (1_000..=150_000).contains(&delta) {
        TYPICAL.store(
            if typical == 0 {
                delta
            } else {
                (typical * 31 + delta) / 32
            },
            Ordering::Relaxed,
        );
    }
}

pub fn frontend(in_menu: bool) {
    let start = if in_menu {
        0
    } else {
        FRAMES.load(Ordering::Relaxed).max(1)
    };
    MENU_EXIT.store(start, Ordering::Relaxed);
}

pub(in crate::d3d12x) fn loading() -> bool {
    let last = LAST.load(Ordering::Relaxed);
    phase() < 3 && (last == 0 || now().saturating_sub(last) >= 150_000)
}

pub(in crate::d3d12x) fn draw_wait() -> std::time::Duration {
    const EACH: u64 = 1_000;
    const A_FRAME: u64 = 2;
    static SPENT: AtomicU64 = AtomicU64::new(0);
    let frame = FRAMES.load(Ordering::Relaxed) << 8;
    let spent = SPENT
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |spent| {
            let now = if spent & !0xff == frame { spent } else { frame };
            (now & 0xff < A_FRAME).then_some(now + 1)
        });
    std::time::Duration::from_micros(if spent.is_ok() { EACH } else { 0 })
}

pub(super) fn phase() -> u8 {
    moment().1
}

pub(in crate::d3d12x) fn moment() -> (u64, u8) {
    let frame = FRAMES.load(Ordering::Relaxed);
    let phase = match MENU_EXIT.load(Ordering::Relaxed) {
        0 => 1,
        u64::MAX if frame < 600 => 0,
        u64::MAX if frame <= 2400 => 2,
        u64::MAX => 3,
        exit if frame.saturating_sub(exit) < 1800 => 2,
        _ => 3,
    };
    (frame, phase)
}

fn pressure(path: &str) -> f32 {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| {
            s.split_whitespace()
                .find_map(|field| field.strip_prefix("avg10=")?.parse().ok())
        })
        .unwrap_or(0.)
}

thread_local! {
    static CHECKED:Cell<u64>=const {Cell::new(0)};
    pub(super) static BACKGROUND:Cell<bool>=const {Cell::new(false)};
}

pub(in crate::d3d12x) fn background() -> bool {
    BACKGROUND.get()
}

fn can_start(following: bool) -> bool {
    let time = now();
    if PAUSE.load(Ordering::Relaxed) > time || !following && JOURNAL.load(Ordering::Relaxed) > time {
        return false;
    }
    if CHECKED.get() > time || following && loading() {
        return true;
    }
    if super::available() >= 3 << 30
        && pressure("/proc/pressure/cpu") < 10.
        && pressure("/proc/pressure/memory") < 1.
    {
        CHECKED.set(time + 100_000);
        return true;
    }
    false
}

pub(in crate::d3d12x) fn can_follow() -> bool {
    can_start(true)
}

pub(in crate::d3d12x) fn yield_to_title() {
    while !can_start(false) {
        std::thread::park_timeout(Duration::from_millis(125));
    }
}

type Save = Box<dyn FnOnce() + Send>;

pub(in crate::d3d12x) struct Backlog(usize);

impl Backlog {
    const LIMIT: usize = 64 << 20;

    fn waiting() -> &'static AtomicUsize {
        static WAITING: AtomicUsize = AtomicUsize::new(0);
        &WAITING
    }

    pub(in crate::d3d12x) fn add(bytes: usize) -> Option<Self> {
        Self::waiting()
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |waiting| {
                waiting.checked_add(bytes).filter(|&all| all <= Self::LIMIT)
            })
            .ok()
            .map(|_| Self(bytes))
    }
}

impl Drop for Backlog {
    fn drop(&mut self) {
        Self::waiting().fetch_sub(self.0, Ordering::Relaxed);
    }
}

pub(in crate::d3d12x) fn keep_binary(save: impl FnOnce() + Send + 'static) {
    static WRITER: LazyLock<mpsc::Sender<Save>> = LazyLock::new(|| {
        let (tx, rx) = mpsc::channel::<Save>();
        let _ = pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Background, "shader-save", 0, move || {
            let _ = pengvin_linux::thread::fall_behind();
            for work in rx {
                work();
            }
        });
        tx
    });
    if let Err(mpsc::SendError(save)) = WRITER.send(Box::new(save)) {
        save();
    }
}
