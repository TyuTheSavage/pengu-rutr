//! Hail precipitation, using the title's timecycle module as Kerosene does.
//! Scripted weather gates the request; if a mission, cutscene, or interior
//! installs another timecycle modifier, Hail yields until it is cleared (or
//! returns to the baseline modifier we displaced), and releasing Hail restores
//! the modifier it displaced instead of always clearing to -1.

use pengvin_mod::LogLevel;
use pengvin_mod::hooks::Memory;

use crate::natives::{NativeWorld, joaat};

/// Primary timecycle modifier index (`i32`) and strength (`f32`) slots
/// written by `SET_TIMECYCLE_MODIFIER`, `SET_TIMECYCLE_MODIFIER_STRENGTH`,
/// and `CLEAR_TIMECYCLE_MODIFIER` in 1.0.2.1.
const MODIFIER_INDEX: usize = 0xab4_bb04;
const MODIFIER_STRENGTH: usize = 0xab4_bb08;

const H_SET_TIMECYCLE_MODIFIER: u64 = 0xDF6B_189F_EBC2_F881;
const H_SET_TIMECYCLE_MODIFIER_STRENGTH: u64 = 0x3AB3_C0C8_0248_B363;
const H_GET_TIMECYCLE_MODIFIER_INDEX: u64 = 0x6C1D_4C2C_58FA_C6BD;
const H_CLEAR_TIMECYCLE_MODIFIER: u64 = 0x29CB_6E04_F1C0_B50D;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Displaced {
    index: i32,
    strength: f32,
}

#[derive(Default)]
pub(crate) struct Effect {
    active: bool,
    owned: Option<i32>,
    displaced: Option<Displaced>,
    strength: f32,
}

#[derive(Debug, PartialEq)]
enum Action {
    None,
    Apply(f32),
    Strength(f32),
    Clear(Option<Displaced>),
}

fn read_i32(memory: Memory, at: usize) -> Option<i32> {
    let mut bytes = [0; 4];
    memory.read(at, &mut bytes).then(|| i32::from_le_bytes(bytes))
}

fn read_f32(memory: Memory, at: usize) -> Option<f32> {
    let mut bytes = [0; 4];
    memory
        .read(at, &mut bytes)
        .then(|| f32::from_le_bytes(bytes))
        .filter(|v| v.is_finite())
}

impl Effect {
    fn update(&mut self, requested: f32, current: i32, current_strength: f32) -> Action {
        let active = requested > 0.0 && requested.is_finite();
        let starting = active && !self.active;
        self.active = active;

        if self.owned.is_some_and(|index| index != current) {
            self.owned = None;
        }
        if current < 0 && self.owned.is_none() {
            // The slot was cleared externally (e.g., loading or script release);
            // do not later resurrect a stale pre-transition modifier.
            self.displaced = None;
        }
        if !active {
            let displaced = self.displaced.take();
            return if self.owned.take().is_some() {
                Action::Clear(displaced)
            } else {
                Action::None
            };
        }
        if self.owned.is_none() {
            let baseline = self.displaced.is_some_and(|saved| saved.index == current);
            if starting {
                self.displaced = (current >= 0).then_some(Displaced {
                    index: current,
                    strength: if current_strength.is_finite() { current_strength } else { 1.0 },
                });
                return Action::Apply(requested);
            }
            if current < 0 || baseline {
                if baseline
                    && current_strength.is_finite()
                    && let Some(saved) = self.displaced.as_mut()
                {
                    saved.strength = current_strength;
                }
                return Action::Apply(requested);
            }
            // A mission, cutscene, interior, or screen effect installed its own modifier: yield.
            return Action::None;
        }
        if requested != self.strength {
            self.strength = requested;
            Action::Strength(requested)
        } else {
            Action::None
        }
    }

    fn applied(&mut self, index: i32, strength: f32) {
        self.owned = (index >= 0).then_some(index);
        self.strength = strength;
    }

    /// Runs on the script thread once per frame; `ready` is whether the player exists.
    pub(crate) fn tick(&mut self, natives: &NativeWorld, ready: bool) {
        let host = super::random::host();
        let requested = match host {
            Some(host) if ready => super::random::hail_strength(host.title_base()),
            _ => 0.0,
        };
        if !self.active && self.owned.is_none() && requested == 0.0 {
            return;
        }
        // Hail only ever starts once the schedule is installed, which sets the host.
        let Some(host) = host else { return };
        let (base, memory) = (host.title_base(), host.memory());
        let index = || {
            natives
                .call::<1>(H_GET_TIMECYCLE_MODIFIER_INDEX, &[])
                .map(|cells| cells[0] as i32)
        };
        let set_strength = |strength: f32| {
            natives.call_void(H_SET_TIMECYCLE_MODIFIER_STRENGTH, &[u64::from(strength.to_bits())])
        };
        let Some(current) = index() else { return };
        let current_strength = read_f32(memory, base + MODIFIER_STRENGTH).unwrap_or(1.0);
        match self.update(requested, current, current_strength) {
            Action::None => {}
            Action::Apply(strength) => {
                let hash = joaat(b"w_mod_misc_hail");
                // The transition native only queues a target: reading its index
                // immediately would claim the previous modifier as ours. Set it
                // synchronously; random weather already supplies blended strength.
                natives.call_void(H_SET_TIMECYCLE_MODIFIER, &[u64::from(hash)]);
                set_strength(strength);
                self.applied(index().unwrap_or(-1), strength);
                host.log(
                    LogLevel::Debug,
                    &format!(
                        "weather: hail precipitation applied (index {:?}, strength {strength})",
                        self.owned
                    ),
                );
            }
            Action::Strength(strength) => {
                set_strength(strength);
            }
            Action::Clear(displaced) => {
                let index_slot = base + MODIFIER_INDEX;
                let slot_verified = read_i32(memory, index_slot) == Some(current);
                natives.call_void(H_CLEAR_TIMECYCLE_MODIFIER, &[]);
                if let Some(saved) = displaced
                    && slot_verified
                    && read_i32(memory, index_slot) == Some(-1)
                    // SAFETY: the slot was just cleared to -1 by the title's own native, and
                    // the modifier written back is the one it held before Hail.
                    && unsafe { memory.write(index_slot, &saved.index.to_le_bytes()) }
                {
                    set_strength(saved.strength);
                    host.log(
                        LogLevel::Debug,
                        &format!(
                            "weather: restored displaced timecycle modifier (index {}, strength {})",
                            saved.index, saved.strength
                        ),
                    );
                } else {
                    host.log(LogLevel::Debug, "weather: hail precipitation released");
                }
            }
        }
    }
}
