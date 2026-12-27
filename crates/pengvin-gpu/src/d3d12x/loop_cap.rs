use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use pengvin_probe::Mutex;
use pengvin_shader::spirv::{LOOP_CAP_HEAD, LOOP_CAP_KEPT, LOOP_CAP_WORDS, LoopCap};

pengvin_core::switch!(LOOP_CAP = "dev.gpu.loop_cap", Nvidia, Launch, "Ends a shader loop that runs away and logs its program, instead of letting the card hang.", guard);

const RING: u64 = (1 << 37) - (24 << 20);
const BYTES: usize = LOOP_CAP_HEAD as usize + 4 * LOOP_CAP_WORDS * LOOP_CAP_KEPT;
const PACES: [&str; 3] = ["one lane", "one wave", "whole group"];

static MADE: OnceLock<bool> = OnceLock::new();
static OWED: AtomicBool = AtomicBool::new(false);
static TOLD: Mutex<u32> = Mutex::new(0);
static ON_ENDED: OnceLock<fn(&Ended)> = OnceLock::new();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ended {
    pub program: u32,
    pub at: u32,
    pub pace: u32,
    pub group: [u32; 3],
    pub compared: [u32; 2],
}

pub fn on_ended(tell: fn(&Ended)) {
    let _ = ON_ENDED.set(tell);
}

pub(crate) fn of(target: &pengvin_shader::Target, program: u32) -> Option<LoopCap> {
    (LOOP_CAP.on() && target.indexed_nvidia() && !target.lane_ir).then_some(LoopCap { ring: RING, program })
}

pub(crate) fn start() {
    MADE.get_or_init(|| {
        if of(&super::backend::shader_target(), 0).is_none() {
            return false;
        }
        let made = crate::um::own_at(RING as usize, BYTES).is_some();
        if !made {
            panic!("the record of ended loops at {RING:#x} cannot be made");
        }
        unsafe { std::ptr::write_bytes(RING as *mut u8, 0, BYTES) };
        tracing::info!("a shader loop that runs away is ended and logged (dev.gpu.loop_cap)");
        true
    });
}

pub(crate) fn owed() -> Option<(u64, u64)> {
    (OWED.load(Ordering::Relaxed) && super::readback::values_copied() && OWED.swap(false, Ordering::Relaxed))
        .then_some((RING, BYTES as u64))
}

fn word(at: usize) -> u32 {
    unsafe { (*((RING as usize + at) as *const AtomicU32)).load(Ordering::Acquire) }
}

pub(crate) fn report() {
    if MADE.get() != Some(&true) {
        return;
    }
    OWED.store(true, Ordering::Relaxed);
    let count = word(0);
    let mut told = TOLD.lock().unwrap_or_else(|e| e.into_inner());
    if count == *told {
        return;
    }
    let kept = LOOP_CAP_KEPT as u32;
    for row in (*told).min(kept)..count.min(kept) {
        let at = LOOP_CAP_HEAD as usize + 4 * LOOP_CAP_WORDS * row as usize;
        let row = std::array::from_fn(|k| word(at + 4 * k));
        tracing::error!("{}", line(row));
        if let Some(tell) = ON_ENDED.get() {
            let [program, at, pace, x, y, z, left, right] = row;
            tell(&Ended { program, at, pace, group: [x, y, z], compared: [left, right] });
        }
    }
    if count > kept && count >= told.saturating_mul(2) {
        tracing::error!(ended = count, "shader loops ended by dev.gpu.loop_cap so far");
    }
    *told = count;
}

fn line([program, at, pace, x, y, z, left, right]: [u32; LOOP_CAP_WORDS]) -> String {
    let place = if at == u32::MAX { "a ray query".to_owned() } else { format!("the loop at {at:#x}") };
    let pace = PACES.get(pace as usize).copied().unwrap_or("?");
    format!(
        "shader loop ended by dev.gpu.loop_cap: program {program:08x}, {place}, {pace}, group {x},{y},{z}, last compared {left:#x} with {right:#x}"
    )
}
