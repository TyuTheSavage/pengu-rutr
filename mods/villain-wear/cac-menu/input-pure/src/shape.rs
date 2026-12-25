//! Shaping of continuous controller input for the studio camera: dead zone, scaling to -1..1, and the sign
//! of each axis as the camera expects it. Pure and allocation free; the DLL feeds it the raw XInput values and
//! hands the result to the UI, which applies it per fixed time step (so the rate never depends on the frame rate).

/// Radial dead zone of the right stick, as a fraction of full deflection. XInput's own suggestion is about
/// 0.265 (8689 / 32767); a camera stick wants less so a slow orbit stays possible.
pub const STICK_DEAD_ZONE: f32 = 0.2;
/// Dead zone of a trigger, as a fraction of its travel.
pub const TRIGGER_DEAD_ZONE: f32 = 0.1;

fn unit(v: i16) -> f32 {
    // i16::MIN would give a hair under -1.0 with 32767, so clamp
    (v as f32 / 32767.0).clamp(-1.0, 1.0)
}

/// Right stick (raw XInput, y up positive) to (x right, y up) in -1..1 with a radial dead zone: inside it the
/// result is exactly (0, 0); outside it the magnitude is rescaled so it rises from 0 at the edge of the dead
/// zone to 1 at full deflection (no jump). `dead` is clamped to 0..0.95.
pub fn stick(rx: i16, ry: i16, dead: f32) -> (f32, f32) {
    let dead = if dead.is_finite() { dead.clamp(0.0, 0.95) } else { STICK_DEAD_ZONE };
    let (x, y) = (unit(rx), unit(ry));
    let mag = (x * x + y * y).sqrt();
    if mag <= dead || mag <= f32::EPSILON {
        return (0.0, 0.0);
    }
    let scaled = ((mag.min(1.0) - dead) / (1.0 - dead)).clamp(0.0, 1.0);
    ((x / mag * scaled).clamp(-1.0, 1.0), (y / mag * scaled).clamp(-1.0, 1.0))
}

/// Triggers to one zoom value in -1..1, positive zooms in: the right trigger zooms in, the left zooms out, both
/// together cancel. Each trigger has its own dead zone (`dead` is a fraction of its 0..255 travel).
pub fn zoom(lt: u8, rt: u8, dead: f32) -> f32 {
    let dead = if dead.is_finite() { dead.clamp(0.0, 0.95) } else { TRIGGER_DEAD_ZONE };
    let one = |t: u8| {
        let v = t as f32 / 255.0;
        if v <= dead { 0.0 } else { ((v - dead) / (1.0 - dead)).clamp(0.0, 1.0) }
    };
    (one(rt) - one(lt)).clamp(-1.0, 1.0)
}
