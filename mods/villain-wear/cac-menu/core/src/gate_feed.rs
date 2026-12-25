use crate::gate_signals::{GateSignals, RawSignals};
use crate::world::{GateInfo, GateRefusal, check_gate_info};

pub const ASSESS_EVERY_MS: u64 = 1000;

#[derive(Clone, Debug, PartialEq)]
pub struct StudioSample {
    pub gate: GateInfo,
    pub clock_readable: bool,
}

/// Time without any load indicator before the load counts as over. The placeholder-ped-to-real-ped gap was seen to be
/// about 2 s; this is that plus margin. Not measured beyond that one observation.
pub const LOAD_QUIET_MS: u64 = 3_000;

/// Decodes the packed ped position (ped+0x70: f32 local x, f32 local y, f32 z, i16 sector x, i16 sector y) into world
/// units as `local + sector * 32`. `None` when any float is not finite (never guessed). The sector scale is the one
/// `RawSignals::position` documents.
pub fn decode_position(b: &[u8; 16]) -> Option<[f32; 3]> {
    let f = |i: usize| f32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let (lx, ly, z) = (f(0), f(4), f(8));
    let sx = i16::from_le_bytes([b[12], b[13]]) as f32;
    let sy = i16::from_le_bytes([b[14], b[15]]) as f32;
    let p = [lx + sx * 32.0, ly + sy * 32.0, z];
    p.iter().all(|v| v.is_finite()).then_some(p)
}

#[derive(Clone, Debug, Default)]
pub struct GateFeed {
    signals: GateSignals,
    loading: bool,
    last_indicator_ms: u64,
    gate: GateInfo,
    clock: Option<(u64, bool)>,
}

impl GateFeed {
    pub fn new() -> GateFeed {
        GateFeed::default()
    }

    /// The gate as of the last sample, with `loading` held true through the debounce window.
    pub fn gate(&self) -> &GateInfo {
        &self.gate
    }

    pub fn entry_check(&self) -> Result<(), GateRefusal> {
        check_gate_info(&self.gate)
    }

    /// A load happened since the studio clock was last re-asserted.
    pub fn clock_stale(&self) -> bool {
        self.signals.clock_stale()
    }

    /// A load is in progress or still inside the quiet window.
    pub fn loading(&self) -> bool {
        self.loading
    }

    pub fn pump(&mut self, raw: RawSignals, now_ms: u64) {
        let obs = self.signals.observe(raw);
        self.gate = obs.gate;
        if obs.cause.any() {
            self.last_indicator_ms = now_ms;
            self.loading = true;
        } else if self.loading {
            self.last_indicator_ms = self.last_indicator_ms.min(now_ms);
            if self.gate.loading.is_some() && now_ms - self.last_indicator_ms >= LOAD_QUIET_MS {
                self.loading = false;
                self.signals.clock_reasserted();
            }
        }
        if self.loading {
            self.gate.loading = Some(true);
        }
    }

    pub fn studio_sample(&mut self, now_ms: u64, read: impl FnOnce() -> Option<[u32; 3]>) -> StudioSample {
        let clock_readable = match self.clock {
            Some((last, ok)) if (last..last.saturating_add(ASSESS_EVERY_MS)).contains(&now_ms) => ok,
            _ => {
                let ok = matches!(read(), Some([0..=23, 0..=59, 0..=59]));
                self.clock = Some((now_ms, ok));
                ok
            }
        };
        StudioSample { gate: self.gate.clone(), clock_readable }
    }
}
