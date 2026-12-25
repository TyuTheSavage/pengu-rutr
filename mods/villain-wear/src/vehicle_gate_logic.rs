//! Vehicle gate, pure part (host-tested in dll/probe-pure). Owner 12-11: "I shouldn't be able to go into the wear menu
//! when in a vehicle." The script thread (vehicle_gate.rs) publishes what IS_PED_IN_ANY_VEHICLE said for the real
//! player; the overlay thread asks `open_allowed` before opening and `should_close` while the menu is open.
//! Fail-safe: unknown (no fresh fact, native refused or faulted) allows the menu; a stale fact counts as unknown.

/// Published fact codes (atomic u8).
pub const UNKNOWN: u8 = 0;
pub const ON_FOOT: u8 = 1;
pub const IN_VEHICLE: u8 = 2;

/// A fact older than this (script tick stopped: paused game, loading) is unknown.
pub const STALE_MS: u64 = 1_500;

/// The fact as the overlay sees it: the code, or unknown when it is stale or never published.
pub fn effective(code: u8, stamp_ms: u64, now_ms: u64) -> u8 {
    if code != ON_FOOT && code != IN_VEHICLE {
        return UNKNOWN;
    }
    if stamp_ms == 0 || now_ms.saturating_sub(stamp_ms) > STALE_MS {
        return UNKNOWN;
    }
    code
}

/// Opening the menu: refused only when the player is known to be in a vehicle.
pub fn open_allowed(eff: u8) -> bool {
    eff != IN_VEHICLE
}

/// Menu open: close it when the player is known to be in a vehicle (entered while open).
pub fn should_close(eff: u8) -> bool {
    eff == IN_VEHICLE
}

pub const WHY_REFUSED: &str = "in_vehicle";
pub const WHY_CLOSED: &str = "entered_vehicle";
/// The on-screen text the refusal would show (no closed-menu text overlay exists; logged only).
pub const NOTICE: &str = "Leave the vehicle to open Villain Wear";
