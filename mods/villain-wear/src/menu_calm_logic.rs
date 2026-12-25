//! Menu calm, pure part (host-tested in dll/probe-pure). Owner run 38 (12-11): "clicking seemed to cause a fight, why
//! aren't npcs frozen?" (world_freeze is off: its 0.05 time scale stuck after close). Replacement, only while the
//! Villain Wear menu is open: ambient human peds within `RADIUS_M` of the player are calmed, and each one we calmed is
//! released on close, fault or unload. Config `menu_calm = on|off` (villain-wear-render.txt, default on).
//!
//! Calm (live part, menu_calm.rs; natives cited there): CLEAR_PED_TASKS (stops a fight or flight already running),
//! SET_BLOCKING_OF_NON_TEMPORARY_EVENTS TRUE (no new reaction to shots, bumps or the player), FREEZE_ENTITY_POSITION
//! TRUE (stands still). Release: FREEZE_ENTITY_POSITION FALSE and SET_BLOCKING_OF_NON_TEMPORARY_EVENTS FALSE, only on
//! the handles recorded here, only if the ped still exists. The cleared task is not given back: the title's ambient AI
//! picks the ped's next task itself (no native reads a task back).
//!
//! Never touched: the player, a player or the other protagonist, our own peds (preview copy, parlor ped), peds that
//! fur_hostility has tasked (it pauses and clears its own on menu open; it owns them until then), animals (furry_aggro
//! owns predators; only humans are calmed), dead peds, story characters, any ped whose population type is not a street
//! type (1..=5, the fur_hostility / Kerosene rule: mission and scene peds are left alone), peds in a vehicle (a frozen
//! driver would strand the car).

use crate::furry_aggro_logic::{config_pairs, on_off, H};

pub const SCAN_MS: u64 = 200;
/// Peds farther from the player than this are not calmed (a calmed ped that walks off stays calmed until close).
pub const RADIUS_M: f32 = 45.0;
/// At most this many calmed peds at once.
pub const MAX_CALMED: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// `menu_calm = on|off`, default on.
    pub on: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config { on: true }
    }
}

impl Config {
    pub fn parse(text: &str) -> (Config, Vec<String>) {
        let mut c = Config::default();
        let mut w = Vec::new();
        for (k, v) in config_pairs(text) {
            if k == "menu_calm" {
                on_off(&k, v, &mut c.on, &mut w);
            }
        }
        (c, w)
    }
}

/// The facts of one nearby ped (the live part reads them; defaults are the safe "leave it alone" answers).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cand {
    pub h: H,
    pub dist_m: f32,
    pub player_or_protagonist: bool,
    /// Our preview copy or parlor ped.
    pub ours: bool,
    /// fur_hostility has it tasked right now.
    pub fur_tasked: bool,
    pub human: bool,
    pub dead: bool,
    /// Population type 1..=5.
    pub street: bool,
    pub story: bool,
    pub in_vehicle: bool,
    /// Ped is actively in combat with the player (`IS_PED_IN_COMBAT`): calmed even if not pop 1..=5 or non-human.
    pub in_combat: bool,
}

impl Cand {
    /// A plain street pedestrian at `dist_m` (tests and the live part start here).
    pub fn street(h: H, dist_m: f32) -> Cand {
        Cand { h, dist_m, player_or_protagonist: false, ours: false, fur_tasked: false, human: true, dead: false, street: true, story: false, in_vehicle: false, in_combat: false }
    }

    /// Whether this ped may be calmed.
    pub fn eligible(&self) -> bool {
        (self.h.0 | self.h.1) != 0
            && self.dist_m <= RADIUS_M
            && !self.player_or_protagonist
            && !self.ours
            && !self.fur_tasked
            && !self.dead
            && !self.story
            && !self.in_vehicle
            && ((self.human && self.street) || self.in_combat)
    }
}

/// What the live part does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    /// Calm this ped (clear tasks, block events, freeze) and record it.
    Calm(H),
    /// Release this ped (unfreeze, unblock events).
    Release(H),
    /// The feature went on (menu opened) or off (`why`), with the number of peds calmed when it went off.
    On,
    Off(&'static str, usize),
}

#[derive(Debug, Default)]
pub struct Machine {
    calmed: Vec<H>,
    on: bool,
    pub disabled: bool,
}

impl Machine {
    pub fn new() -> Machine {
        Machine::default()
    }

    pub fn calmed(&self) -> &[H] {
        &self.calmed
    }

    /// One scan. `open` = the menu is open; `cands` = the nearby peds' facts (empty while closed).
    pub fn plan(&mut self, cfg: &Config, open: bool, cands: &[Cand]) -> Vec<Act> {
        if self.disabled {
            return Vec::new();
        }
        if !open || !cfg.on {
            return if self.on { self.release_all(if open { "config_off" } else { "menu_closed" }) } else { Vec::new() };
        }
        let mut acts = Vec::new();
        if !self.on {
            self.on = true;
            acts.push(Act::On);
        }
        for c in cands {
            if self.calmed.len() >= MAX_CALMED {
                break;
            }
            if c.eligible() && !self.calmed.contains(&c.h) {
                self.calmed.push(c.h);
                acts.push(Act::Calm(c.h));
            }
        }
        // a calmed ped that turned out to be ours or fur_hostility's (seen so only now) is given back at once
        for c in cands {
            if (c.ours || c.fur_tasked || c.player_or_protagonist) && self.calmed.contains(&c.h) {
                self.calmed.retain(|h| *h != c.h);
                acts.push(Act::Release(c.h));
            }
        }
        acts
    }

    /// Releases every calmed ped (close, unload). The machine stays usable.
    pub fn release_all(&mut self, why: &'static str) -> Vec<Act> {
        let n = self.calmed.len();
        let mut acts: Vec<Act> = self.calmed.drain(..).map(Act::Release).collect();
        if self.on {
            self.on = false;
            acts.push(Act::Off(why, n));
        }
        acts
    }

    /// A fault: release everything and stay off for the session.
    pub fn fault(&mut self) -> Vec<Act> {
        let acts = self.release_all("fault");
        self.disabled = true;
        acts
    }
}
