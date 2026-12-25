//! Vehicle gate, live part (owner 12-11: no Villain Wear menu in a vehicle). Rules and tests: vehicle_gate_logic.rs.
//! Script thread (VISE tick, every SCAN_MS): IS_PED_IN_ANY_VEHICLE for the real player (driver or passenger) is
//! published as an atomic fact; the overlay thread checks it (overlay.rs, the single open path SINK.take_toggle, which
//! F3 and the RB + D-pad Left chord both feed). No native for "entering/exiting" is used: none is verified in our
//! docs, so the fact flips when the title reports the ped in the vehicle.
//! Native: hash, layout and citation are fur_hostility::natives's (IS_PED_IN_ANY_VEHICLE, natives-verified-1.0.2.1.md:279).

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};

use crate::ambient as nv;
use crate::vehicle_gate_logic as vg;

const SCAN_MS: u64 = 100;

static CODE: AtomicU8 = AtomicU8::new(vg::UNKNOWN);
static STAMP: AtomicU64 = AtomicU64::new(0);
static NEXT: AtomicU64 = AtomicU64::new(0);

/// Overlay thread: the fact now (unknown when stale).
pub fn effective() -> u8 {
    vg::effective(CODE.load(Relaxed), STAMP.load(Relaxed), crate::preview_copy::now_ms())
}

fn publish(code: u8, now: u64) {
    let prev = CODE.swap(code, Relaxed);
    STAMP.store(now.max(1), Relaxed);
    if prev != code {
        crate::log(&format!("vehicle_gate: state {prev} -> {code} (0 unknown, 1 on foot, 2 in vehicle)"));
    }
}

/// Script thread (VISE tick).
pub fn tick() {
    let now = crate::preview_copy::now_ms();
    if now < NEXT.load(Relaxed) {
        return;
    }
    NEXT.store(now + SCAN_MS, Relaxed);
    if crate::stopping() || !nv::ready() {
        return; // keep the last fact; it goes stale into unknown
    }
    let code = match nv::player_ped() {
        Ok(Some(me)) => match nv::in_any_vehicle(me) {
            Ok(true) => vg::IN_VEHICLE,
            Ok(false) => vg::ON_FOOT,
            Err(_) => vg::UNKNOWN,
        },
        _ => vg::UNKNOWN,
    };
    publish(code, now);
}
