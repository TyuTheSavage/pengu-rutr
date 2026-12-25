use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

static ENABLED: AtomicBool = AtomicBool::new(false);
static DELIVERY: Mutex<()> = Mutex::new(());
static LOOK: Mutex<Look> =
    Mutex::new(Look { epoch: 0, capture: None, player: None, origin: None, pending: [0.0; 2] });

struct Look {
    epoch: u64,
    capture: Option<[f64; 2]>,
    player: Option<([f32; 3], Instant)>,
    origin: Option<Origin>,
    pending: [f64; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct Origin {
    epoch: u64,
    at: Instant,
    angles: [f64; 2],
    per_count: [f64; 2],
    sensitivity: f64,
    pub player: [f32; 3],
}

pub fn enable() {
    ENABLED.store(true, Ordering::Release);
}

pub fn enabled() -> bool {
    ENABLED.load(Ordering::Acquire)
}

impl Look {
    fn invalidate(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        self.origin = None;
        self.pending = [0.0; 2];
    }
}

pub fn capture(sensitivity: Option<[f32; 2]>) {
    if !enabled() {
        return;
    }
    let mut look = LOOK.lock().unwrap_or_else(|e| e.into_inner());
    let capture = sensitivity.map(|s| s.map(f64::from));
    if look.capture != capture {
        look.invalidate();
        look.capture = capture;
    }
}

pub fn player(position: Option<[f32; 3]>) {
    let mut look = LOOK.lock().unwrap_or_else(|e| e.into_inner());
    look.player = position.filter(|p| p.iter().all(|v| v.is_finite())).map(|p| (p, Instant::now()));
    if look.player.is_none() {
        look.invalidate();
    }
}

pub fn deliver<T>(polled: Option<(i32, i32)>, apply: impl FnOnce(Option<(i32, i32)>) -> T) -> T {
    if !enabled() {
        return apply(polled);
    }
    let _delivery = DELIVERY.lock().unwrap_or_else(|e| e.into_inner());
    apply(crate::window::take_pointer_delta())
}

pub fn pending(counts: (f64, f64)) {
    if enabled() {
        LOOK.lock().unwrap_or_else(|e| e.into_inner()).pending = [counts.0, counts.1];
    }
}

pub fn turn(direct: bool, aim: bool, delta: [f32; 2], per_count: [f64; 2]) {
    let mut look = LOOK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(([sens, aim_sens], (player, _))) = look
        .capture
        .zip(look.player)
        .filter(|(_, (_, at))| direct && at.elapsed() < Duration::from_millis(120))
    else {
        look.invalidate();
        return;
    };
    let angles = look.origin.map_or([0.0; 2], |o| o.angles);
    look.pending = [0.0; 2];
    look.origin = Some(Origin {
        epoch: look.epoch,
        at: Instant::now(),
        angles: std::array::from_fn(|i| angles[i] + f64::from(delta[i])),
        per_count,
        sensitivity: if aim { sens * aim_sens } else { sens },
        player,
    });
}

pub fn changed_route() {
    if enabled() {
        LOOK.lock().unwrap_or_else(|e| e.into_inner()).invalidate();
    }
}

pub fn origin() -> Option<Origin> {
    if !enabled() {
        return None;
    }
    LOOK.lock().unwrap_or_else(|e| e.into_inner()).origin
}

impl Origin {
    pub fn same_capture(self, previous: Self) -> bool {
        self.epoch == previous.epoch
    }

    pub fn latest(self) -> Option<[f32; 2]> {
        let _delivery = DELIVERY.lock().unwrap_or_else(|e| e.into_inner());
        let raw = crate::window::pending_pointer_delta()?;
        let look = LOOK.lock().unwrap_or_else(|e| e.into_inner());
        let now = look.origin?;
        if self.epoch != now.epoch || self.at.elapsed() > Duration::from_millis(100) {
            return None;
        }
        let delta = std::array::from_fn(|i| {
            let pending = look.pending[i] + raw[i] * now.sensitivity;
            (now.angles[i] - self.angles[i] + pending * now.per_count[i]) as f32
        });
        delta.iter().all(|v| v.is_finite()).then_some(delta)
    }
}
