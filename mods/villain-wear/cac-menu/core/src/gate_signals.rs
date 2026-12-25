use crate::world::GateInfo;

/// PROVISIONAL, UNMEASURED. Distance (world units) between two observations above which the move is a jump, not
/// walking. Chosen from a single observation (2355 at one reload; continuous otherwise on foot). No distribution of
/// on-foot step sizes, sprint, ragdoll or teleport distances has been measured, and the sampling interval is not
/// accounted for. The cut-off is a choice, not a measurement (vehicles are gated anyway); replace it once measured.
pub const POSITION_JUMP: f32 = 200.0;

/// One sample of the raw values. `None` = could not be read (never guessed).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RawSignals {
    pub pause_byte: Option<u8>,
    pub vehicle_ptr: Option<u64>,
    pub ped_ptr: Option<u64>,
    /// Decoded world position of the player ped (local + sector * 32).
    pub position: Option<[f32; 3]>,
}

/// Any nonzero pause byte is unsafe.
pub fn pause_unsafe(byte: u8) -> bool {
    byte != 0
}

/// Pause byte 2 = load or menu transition.
pub fn pause_is_transition(byte: u8) -> bool {
    byte == 2
}

/// Why this sample counts as a load or rebuild indicator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoadCause {
    pub no_ped: bool,
    pub ped_replaced: bool,
    pub position_jump: bool,
    pub transition_byte: bool,
}

impl LoadCause {
    pub fn any(&self) -> bool {
        self.no_ped || self.ped_replaced || self.position_jump || self.transition_byte
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoadEdge {
    /// Loading indicators appeared (map to `Interrupt::LoadingScreen`).
    Started,
    /// They are gone (map to `Input::Resume`).
    Ended,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Observation {
    pub gate: GateInfo,
    pub cause: LoadCause,
    pub edge: Option<LoadEdge>,
}

/// Stateful decoder: remembers the previous ped pointer and position.
#[derive(Clone, Debug, Default)]
pub struct GateSignals {
    last_ped: Option<u64>,
    last_pos: Option<[f32; 3]>,
    loading: bool,
    clock_stale: bool,
}

fn far(a: [f32; 3], b: [f32; 3]) -> bool {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() > POSITION_JUMP
}

impl GateSignals {
    pub fn new() -> GateSignals {
        GateSignals::default()
    }

    /// A load happened since the clock was last re-asserted: the title may have overwritten it.
    pub fn clock_stale(&self) -> bool {
        self.clock_stale
    }

    /// The Studio re-asserted its clock.
    pub fn clock_reasserted(&mut self) {
        self.clock_stale = false;
    }

    pub fn observe(&mut self, raw: RawSignals) -> Observation {
        let mut cause = LoadCause::default();
        let mut gate = GateInfo::default();

        if let Some(p) = raw.ped_ptr {
            cause.no_ped = p == 0;
            // Replaced: both pointers nonzero and different. 0 -> nonzero is the first appearance, not a replacement.
            if let Some(prev) = self.last_ped {
                cause.ped_replaced = p != 0 && prev != 0 && p != prev;
            }
            self.last_ped = Some(p);
            gate.player_present = Some(p != 0);
        }
        // A NaN position is unreadable: it is neither compared nor kept as the reference (NaN compares "not far" with
        // everything and would hide the next real jump). The last finite position stays.
        let position = raw.position.filter(|p| !p.iter().any(|c| c.is_nan()));
        if let (Some(pos), true) = (position, raw.ped_ptr != Some(0)) {
            if let Some(prev) = self.last_pos {
                cause.position_jump = far(prev, pos);
            }
            self.last_pos = Some(pos);
        } else if raw.ped_ptr == Some(0) {
            // No ped: the next position is a fresh start, compared against nothing.
            self.last_pos = None;
        }
        if let Some(b) = raw.pause_byte {
            gate.paused = Some(pause_unsafe(b));
            cause.transition_byte = pause_is_transition(b);
        }
        if let Some(v) = raw.vehicle_ptr {
            gate.in_vehicle = Some(v != 0);
        }
        // Loading is only claimed from evidence; with no readable signal it stays unknown.
        let any_known = raw.ped_ptr.is_some() || raw.pause_byte.is_some();
        if any_known {
            gate.loading = Some(cause.any());
        }

        let now = cause.any();
        let edge = match (self.loading, now) {
            (false, true) => Some(LoadEdge::Started),
            (true, false) if any_known => Some(LoadEdge::Ended),
            _ => None,
        };
        if any_known {
            self.loading = now;
        }
        if now {
            self.clock_stale = true;
        }
        Observation { gate, cause, edge }
    }
}
