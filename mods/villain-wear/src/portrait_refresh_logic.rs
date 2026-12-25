//! Live character-switch wheel portrait refresh, pure state machine.
//!
//! Adapted from `iMex6K/ExtendedShops` v1.1.2 (`src/styles/portrait_refresh.cpp`, GPL-3.0).
//! Watches player (slot 0) and switch partner (slot 1) worn-kit hashes; once a changed look
//! stabilizes for `STABLE_MS` (2 s), requests the portrait streaming preset (`0xE5D3FEB6`) and
//! renders the character portrait when assets are ready (up to `READY_WAIT_MS` = 8 s).
//! Refusals are bounded by `MAX_REFUSALS` (3) so a distant/unavailable partner never spams logs.

/// How often worn kits are polled (ms).
pub const CHECK_EVERY_MS: u64 = 500;
/// A changed look must stay unchanged this long before redrawing (ms).
pub const STABLE_MS: u64 = 2_000;
/// Maximum wait for `STREAMING::_STREAMING_PRESET_ARE_ASSETS_READY` (ms).
pub const READY_WAIT_MS: u64 = 8_000;
/// Consecutive refusals for the same look hash before stopping retries until the next look change.
pub const MAX_REFUSALS: u32 = 3;
/// Streaming preset hash requested before rendering switch-wheel portraits.
pub const PORTRAIT_PRESET: u32 = 0xE5D3_FEB6;

/// Config key in `villain-wear-render.txt`: `portrait_refresh = on|off` (default `on`).
pub const CONFIG_KEY: &str = "portrait_refresh";

pub fn parse_config(cfg_text: &str) -> (bool, Option<String>) {
    match crate::probe_logic::config_value(cfg_text, CONFIG_KEY).map(str::to_ascii_lowercase).as_deref() {
        None | Some("") | Some("on") | Some("true") | Some("1") => (true, None),
        Some("off") | Some("false") | Some("0") => (false, None),
        Some(other) => (true, Some(format!("{CONFIG_KEY} = {other}: not on|off; on"))),
    }
}

/// Stable FNV-1a 64-bit hash over sorted worn kit IDs (always non-zero when non-empty; 0 when empty).
pub fn look_hash(kits: &[u32]) -> u64 {
    if kits.is_empty() {
        return 0;
    }
    let mut sorted = kits.to_vec();
    sorted.sort_unstable();
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for k in sorted {
        h = (h ^ u64::from(k)).wrapping_mul(0x0100_0000_01B3);
    }
    h | 1
}

/// Protagonist model hash -> persistent character hash (Jason / Lucia).
pub fn character_from_model_lo(model_lo32: u32) -> u32 {
    match model_lo32 {
        0x1545_B75D => 0x072B_3FF4, // player_story000_01 (Jason)
        0x3F95_9856 => 0xD058_819F, // player_story000_00 (Lucia)
        _ => 0,
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Watched {
    pub character: u32,
    /// Look hash last drawn (or given up on after `MAX_REFUSALS`). 0 = not drawn yet.
    pub drawn: u64,
    /// Look hash last observed.
    pub seen: u64,
    /// Milliseconds `seen` has stayed unchanged.
    pub stable_ms: u64,
    /// Look hash last refused by `_STREAMING_PRESET_RENDER_CHARACTER`.
    pub refused: u64,
    /// Consecutive refusals for `refused`.
    pub refusals: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pending {
    pub active: bool,
    pub waited_ms: u64,
    pub character: [u32; 2],
    pub look: [u64; 2],
}

impl Pending {
    pub fn has_any(&self) -> bool {
        self.character[0] != 0 || self.character[1] != 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RenderLog {
    Drawn { slot: usize, character: u32, result: u64 },
    FirstRefusal { slot: usize, character: u32, result: u64 },
    GaveUp { slot: usize, character: u32, tries: u32 },
    QuietRefusal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotSample {
    pub character: u32,
    pub look: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepAction {
    None,
    /// Call `STREAMING::_STREAMING_PRESET_REQUEST(PORTRAIT_PRESET)`.
    RequestPreset,
    /// Check `STREAMING::_STREAMING_PRESET_ARE_ASSETS_READY`; if ready or timed out, render pending slots.
    PollReady { timed_out: bool },
}

#[derive(Clone, Debug, Default)]
pub struct PortraitMachine {
    pub watch: [Watched; 2],
    pub pending: Pending,
    pub since_check_ms: u64,
}

impl PortraitMachine {
    pub fn reset(&mut self) {
        self.watch = [Watched::default(); 2];
        self.pending = Pending::default();
        self.since_check_ms = 0;
    }

    /// Advances timers. Returns `PollReady` when a preset request is in flight, or `None` when not due to sample yet.
    pub fn advance(&mut self, dt_ms: u64) -> Option<StepAction> {
        if self.pending.active {
            self.pending.waited_ms = self.pending.waited_ms.saturating_add(dt_ms);
            return Some(StepAction::PollReady {
                timed_out: self.pending.waited_ms >= READY_WAIT_MS,
            });
        }
        self.since_check_ms = self.since_check_ms.saturating_add(dt_ms);
        if self.since_check_ms < CHECK_EVERY_MS {
            return Some(StepAction::None);
        }
        None
    }

    /// Consumes the elapsed check interval and evaluates current player/partner samples.
    /// When `paused` (e.g. menu open / previewing / cutscene), resets stability timers without redrawing.
    pub fn evaluate(&mut self, loading: bool, paused: bool, samples: [SlotSample; 2]) -> StepAction {
        let step_ms = self.since_check_ms;
        self.since_check_ms = 0;

        if loading {
            self.watch = [Watched::default(); 2];
            self.pending = Pending::default();
            return StepAction::None;
        }
        if paused {
            for w in &mut self.watch {
                w.stable_ms = 0;
            }
            return StepAction::None;
        }

        let mut next = Pending::default();
        for i in 0..2 {
            let s = samples[i];
            let w = &mut self.watch[i];
            if s.character == 0 || s.look == 0 {
                w.seen = 0;
                w.stable_ms = 0;
                continue;
            }
            if s.character != w.character {
                *w = Watched { character: s.character, ..Watched::default() };
            }
            if s.look != w.seen {
                w.seen = s.look;
                w.stable_ms = 0;
                continue;
            }
            w.stable_ms = w.stable_ms.saturating_add(step_ms);
            if s.look != w.drawn && w.stable_ms >= STABLE_MS {
                next.character[i] = s.character;
                next.look[i] = s.look;
            }
        }
        if !next.has_any() {
            return StepAction::None;
        }
        next.active = true;
        self.pending = next;
        StepAction::RequestPreset
    }

    /// Records the return value of `_STREAMING_PRESET_RENDER_CHARACTER` for `slot`.
    pub fn note_render_result(&mut self, slot: usize, result: u64) -> RenderLog {
        if slot >= 2 {
            return RenderLog::QuietRefusal;
        }
        let look = self.pending.look[slot];
        let character = self.pending.character[slot];
        let w = &mut self.watch[slot];
        if (result & 0xFF) != 0 {
            w.drawn = look;
            w.refused = 0;
            w.refusals = 0;
            return RenderLog::Drawn { slot, character, result };
        }
        if w.refused != look {
            w.refused = look;
            w.refusals = 0;
        }
        w.refusals = w.refusals.saturating_add(1);
        if w.refusals >= MAX_REFUSALS {
            w.drawn = look;
            return RenderLog::GaveUp { slot, character, tries: w.refusals };
        }
        if w.refusals == 1 {
            return RenderLog::FirstRefusal { slot, character, result };
        }
        RenderLog::QuietRefusal
    }

    pub fn finish_pending(&mut self) {
        self.pending = Pending::default();
    }
}
