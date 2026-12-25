//! Fur hostility, pure part (host-tested in dll/probe-pure). Owner rules 12-11 (findings/DL-fur-hostility.md): while
//! the REAL player wears any item of `villain-wear-furry.tsv` (worn by Wear or by the title; never the preview copy,
//! the parlor ped or menu browsing; paused while the menu is open):
//! - ordinary NPCs, "mixed reactions": within the NPC radius (default 20 m) and in line of sight, most react (stare /
//!   insult, cower, flee), about 1 in 4 pick a fist fight, armed peds may draw and attack. Each ped is decided once (the
//!   roll is kept per handle) and acts again only after a cooldown; new reactions are spaced out so the street does not
//!   dogpile. Never children, never the other protagonist or a player, never story / mission / scene peds, never peds
//!   in a moving vehicle (a stopped one counts as parked);
//! - police, "cops harass on sight": a cop within the police radius (default 30 m) with line of sight approaches and
//!   turns hostile; the player gets one wanted star when a cop sees them and has none (never without a cop).
//!
//! The live part (fur_hostility.rs) gathers the facts per nearby ped and runs what `Machine::plan` returns. Undo: every
//! ped we tasked is recorded; `Act::Clear` (CLEAR_PED_TASKS) goes only to those, when the item comes off, the menu
//! opens, the player dies or respawns, a toggle goes off, the ped leaves the radius (+ hysteresis) or the nearby list,
//! a fault, or the DLL stops. Rolls stay recorded (decided once) until the handle has not been seen for `FORGET_MS`
//! (a recycled handle then gets a new roll).

use crate::furry_aggro_logic::{config_pairs, on_off, H};

pub const SCAN_MS: u64 = 500;
/// A tasked ped is cleared only beyond its radius + this.
pub const HYSTERESIS_M: f32 = 5.0;
/// A ped that acted acts again no sooner than this (the roll stays the same).
pub const PED_COOLDOWN_MS: u64 = 45_000;
/// Two new NPC reactions are at least this far apart (no dogpile); one new NPC reaction per scan at most.
pub const NPC_GAP_MS: u64 = 1_500;
/// Two new cop reactions are at least this far apart; one per scan at most.
pub const COP_GAP_MS: u64 = 1_000;
/// A tasked ped counts as busy (towards the caps) for this long after its task started.
pub const BUSY_MS: u64 = 20_000;
pub const MAX_BUSY_NPC: usize = 4;
pub const MAX_BUSY_COPS: usize = 3;
/// A record (roll) not seen in the nearby list for this long is forgotten (handles are recycled).
pub const FORGET_MS: u64 = 60_000;
/// After we gave a star, no new one for this long (the title owns the escalation).
pub const STAR_GAP_MS: u64 = 10_000;

/// Render-config switches (villain-wear-render.txt). The NPC / police toggles and radii are live values from the
/// Settings page (cac_core::menu_settings), filled in by `with_live`.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// `furry_hostility = on|off` (default on): master switch over NPC and police.
    pub master: bool,
    pub npc: bool,
    pub npc_radius_m: f32,
    pub police: bool,
    pub police_radius_m: f32,
    /// `furry_hostility_armed = on|off` (default on): armed peds may draw and attack (else they only stare).
    pub armed: bool,
    /// `furry_hostility_star = on|off` (default on): one wanted star when a cop sees the player.
    pub star: bool,
    /// `furry_hostility_unverified = on|off` (default off): natives with no verified layout or meaning (see the doc).
    pub unverified: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config { master: true, npc: true, npc_radius_m: 20.0, police: true, police_radius_m: 30.0, armed: true, star: true, unverified: false }
    }
}

impl Config {
    pub fn parse(text: &str) -> (Config, Vec<String>) {
        let mut c = Config::default();
        let mut w = Vec::new();
        for (k, v) in config_pairs(text) {
            let slot = match k.as_str() {
                "furry_hostility" => &mut c.master,
                "furry_hostility_armed" => &mut c.armed,
                "furry_hostility_star" => &mut c.star,
                "furry_hostility_unverified" => &mut c.unverified,
                _ => continue,
            };
            on_off(&k, v, slot, &mut w);
        }
        (c, w)
    }

    /// The Settings page's live values over this config.
    pub fn with_live(&self, v: &cac_core::menu_settings::Values) -> Config {
        use cac_core::menu_settings as ms;
        Config { npc: v.on(ms::NPC), npc_radius_m: v.get(ms::NPC_RADIUS), police: v.on(ms::POLICE), police_radius_m: v.get(ms::POLICE_RADIUS), ..self.clone() }
    }

    pub fn npc_on(&self) -> bool {
        self.master && self.npc
    }

    pub fn police_on(&self) -> bool {
        self.master && self.police
    }

    pub fn radius(&self, c: Class) -> f32 {
        match c {
            Class::Npc => self.npc_radius_m,
            Class::Cop => self.police_radius_m,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Npc,
    Cop,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reaction {
    /// Turns to face the player (the "insult / stare" share; speech is UNVERIFIED, see the doc).
    Stare,
    Cower,
    Flee,
    /// A fist fight (unarmed ped, TASK_COMBAT_PED).
    Fight,
    /// An armed ped draws and attacks (TASK_COMBAT_PED; the title picks the weapon).
    Armed,
    /// A cop approaches and turns hostile (TASK_COMBAT_PED).
    Harass,
}

impl Reaction {
    pub fn as_str(self) -> &'static str {
        match self {
            Reaction::Stare => "stare",
            Reaction::Cower => "cower",
            Reaction::Flee => "flee",
            Reaction::Fight => "fight",
            Reaction::Armed => "armed_attack",
            Reaction::Harass => "harass",
        }
    }

    pub fn is_fight(self) -> bool {
        matches!(self, Reaction::Fight | Reaction::Armed | Reaction::Harass)
    }
}

/// The ped's fixed roll 0..1000 (splitmix64 of the handle and the session seed).
pub fn roll(h: H, seed: u64) -> u32 {
    let mut z = h.0 ^ h.1.rotate_left(29) ^ seed;
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z % 1000) as u32
}

/// "Mixed reactions": 0..25 fight (2.5%), 25..550 stare, 550..700 cower, 700..1000 flee. An armed ped with
/// `armed` on attacks on 0..50 (5%); with it off an armed ped never fights (stares instead).
pub fn npc_reaction(r: u32, armed_ped: bool, armed_on: bool) -> Reaction {
    if armed_ped && armed_on && r < 50 {
        return Reaction::Armed;
    }
    match r {
        0..=24 if armed_ped => Reaction::Stare,
        0..=24 => Reaction::Fight,
        25..=549 => Reaction::Stare,
        550..=699 => Reaction::Cower,
        _ => Reaction::Flee,
    }
}

/// One nearby ped as the live scan saw it (the player himself is left out by the scan).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cand {
    pub h: H,
    pub dist_m: f32,
    /// HAS_ENTITY_CLEAR_LOS_TO_ENTITY(ped, player).
    pub los: bool,
    pub human: bool,
    pub dead: bool,
    /// A player ped (IS_PED_A_PLAYER) or the other protagonist (VI_GET_SECONDARY_PLAYER_PED).
    pub player_or_protagonist: bool,
    /// A story character (perschar index with a character hash).
    pub story: bool,
    /// Population type 1..5 (the street's own); anything else belongs to a mission or a scene.
    pub street: bool,
    /// A known child signifier (cac_core::people: child model list, child word in the model name).
    pub child: bool,
    /// In a vehicle that is not stopped.
    pub in_moving_vehicle: bool,
    pub cop: bool,
    /// Armed with a gun (IS_PED_ARMED).
    pub armed: bool,
    /// Already fighting the player (left to the title).
    pub in_combat: bool,
    /// The preview copy or the parlor ped (never ours to touch).
    pub ours: bool,
}

impl Cand {
    /// A plain adult street NPC in view (tests start from this).
    pub fn street(h: H, dist_m: f32) -> Cand {
        Cand { h, dist_m, los: true, human: true, dead: false, player_or_protagonist: false, story: false, street: true, child: false, in_moving_vehicle: false, cop: false, armed: false, in_combat: false, ours: false }
    }
}

/// Who may be touched at all (radius and line of sight are checked by the machine).
pub fn eligible(c: &Cand) -> Result<Class, &'static str> {
    if c.child {
        return Err("child");
    }
    if c.player_or_protagonist {
        return Err("player_or_protagonist");
    }
    if c.ours {
        return Err("preview_or_parlor");
    }
    if c.dead {
        return Err("dead");
    }
    if !c.human {
        return Err("not_human");
    }
    if c.story {
        return Err("story");
    }
    if !c.street {
        return Err("mission_or_scene");
    }
    if c.in_moving_vehicle {
        return Err("in_moving_vehicle");
    }
    Ok(if c.cop { Class::Cop } else { Class::Npc })
}

/// Why the feature is paused this scan (the live part decides; the machine restores on any of them).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pause {
    MenuOpen,
    PlayerDead,
    /// The player ped changed (respawn, model swap).
    Respawn,
    /// A mission started: no verified native tells this yet (findings/DL-fur-hostility.md 3); mission peds are left
    /// out one by one (population type) instead.
    #[allow(dead_code)]
    Mission,
}

impl Pause {
    pub fn as_str(self) -> &'static str {
        match self {
            Pause::MenuOpen => "menu_open",
            Pause::PlayerDead => "player_dead",
            Pause::Respawn => "respawn",
            Pause::Mission => "mission",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    ItemOff,
    Paused(Pause),
    NpcOff,
    PoliceOff,
    MasterOff,
    LeftRange,
    Gone,
    Stopped,
    Fault,
}

impl Why {
    pub fn as_str(self) -> &'static str {
        match self {
            Why::ItemOff => "item_off",
            Why::Paused(p) => p.as_str(),
            Why::NpcOff => "npc_off",
            Why::PoliceOff => "police_off",
            Why::MasterOff => "off",
            Why::LeftRange => "left_range",
            Why::Gone => "not_nearby",
            Why::Stopped => "stopped",
            Why::Fault => "fault",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    /// The feature turned on / off (log furry_hostility_on / _off with the reason).
    State(bool, &'static str),
    Task(H, Reaction),
    Clear(H, Why),
    /// A cop saw the player (log cop_spotted); the star itself is `SetWanted`.
    Spotted(H),
    SetWanted(i32),
}

/// One scan's inputs.
#[derive(Clone, Copy, Debug)]
pub struct Scan<'a> {
    pub now: u64,
    /// The real player wears a fur item (unreadable worn list = false).
    pub furry: bool,
    pub pause: Option<Pause>,
    /// GET_PLAYER_WANTED_LEVEL, None = unreadable (no star then).
    pub wanted: Option<i32>,
    pub cands: &'a [Cand],
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Rec {
    h: H,
    class: Class,
    reaction: Reaction,
    last_seen: u64,
    acted: Option<u64>,
    tasked: bool,
}

#[derive(Debug, Default)]
pub struct Machine {
    recs: Vec<Rec>,
    last_npc: Option<u64>,
    last_cop: Option<u64>,
    last_star: Option<u64>,
    active: bool,
    pub seed: u64,
    pub disabled: bool,
}

impl Machine {
    pub fn new(seed: u64) -> Machine {
        Machine { seed, ..Machine::default() }
    }

    /// The peds we tasked and have not cleared yet.
    pub fn tasked(&self) -> Vec<H> {
        self.recs.iter().filter(|r| r.tasked).map(|r| r.h).collect()
    }

    fn clear_where(&mut self, why: Why, f: impl Fn(&Rec) -> bool) -> Vec<Act> {
        let mut acts = Vec::new();
        for r in self.recs.iter_mut().filter(|r| r.tasked && f(r)) {
            r.tasked = false;
            acts.push(Act::Clear(r.h, why));
        }
        acts
    }

    /// Clear every ped we tasked (rolls and cooldowns kept).
    pub fn clear_all(&mut self, why: Why) -> Vec<Act> {
        self.clear_where(why, |_| true)
    }

    /// Any fault: off for the session, clear what we tasked.
    pub fn fault(&mut self) -> Vec<Act> {
        self.disabled = true;
        self.active = false;
        self.clear_all(Why::Fault)
    }

    fn busy(&self, class: Class, now: u64) -> usize {
        self.recs.iter().filter(|r| r.tasked && r.class == class && r.acted.is_some_and(|t| now.saturating_sub(t) < BUSY_MS)).count()
    }

    pub fn plan(&mut self, cfg: &Config, s: &Scan) -> Vec<Act> {
        if self.disabled {
            return Vec::new();
        }
        let mut acts = Vec::new();
        let any_on = cfg.npc_on() || cfg.police_on();
        let stop: Option<Why> = if !any_on {
            Some(Why::MasterOff)
        } else if !s.furry {
            Some(Why::ItemOff)
        } else {
            s.pause.map(Why::Paused)
        };
        let active = stop.is_none();
        if active != self.active {
            self.active = active;
            acts.push(Act::State(active, stop.map_or("fur_worn", |w| w.as_str())));
        }
        if let Some(why) = stop {
            acts.extend(self.clear_all(why));
            return acts;
        }
        // a toggle off undoes only its own peds
        if !cfg.npc_on() {
            acts.extend(self.clear_where(Why::NpcOff, |r| r.class == Class::Npc));
        }
        if !cfg.police_on() {
            acts.extend(self.clear_where(Why::PoliceOff, |r| r.class == Class::Cop));
        }
        let now = s.now;
        // records: seen now, tasked ones that left, forgotten ones
        for r in self.recs.iter_mut() {
            match s.cands.iter().find(|c| c.h == r.h) {
                Some(c) => {
                    r.last_seen = now;
                    if r.tasked {
                        let still = eligible(c).is_ok_and(|k| k == r.class);
                        if !still || c.dist_m > cfg.radius(r.class) + HYSTERESIS_M {
                            r.tasked = false;
                            acts.push(Act::Clear(r.h, Why::LeftRange));
                        }
                    }
                }
                None if r.tasked => {
                    r.tasked = false;
                    acts.push(Act::Clear(r.h, Why::Gone));
                }
                None => {}
            }
        }
        self.recs.retain(|r| r.tasked || now.saturating_sub(r.last_seen) < FORGET_MS);
        // who may act now: eligible, toggle on, in radius, in line of sight
        let mut seen: Vec<(&Cand, Class)> = s
            .cands
            .iter()
            .filter_map(|c| eligible(c).ok().map(|k| (c, k)))
            .filter(|(_, k)| match k {
                Class::Npc => cfg.npc_on(),
                Class::Cop => cfg.police_on(),
            })
            .filter(|(c, k)| c.los && c.dist_m.is_finite() && c.dist_m <= cfg.radius(*k))
            .collect();
        seen.sort_by(|a, b| a.0.dist_m.total_cmp(&b.0.dist_m));
        // police star: a cop sees the player and he has none
        if let Some(&(cop, _)) = seen.iter().find(|(_, k)| *k == Class::Cop) {
            if cfg.star && s.wanted == Some(0) && self.last_star.is_none_or(|t| now.saturating_sub(t) >= STAR_GAP_MS) {
                self.last_star = Some(now);
                acts.push(Act::Spotted(cop.h));
                acts.push(Act::SetWanted(1));
            }
        }
        for class in [Class::Cop, Class::Npc] {
            let (last, gap, cap) = match class {
                Class::Cop => (self.last_cop, COP_GAP_MS, MAX_BUSY_COPS),
                Class::Npc => (self.last_npc, NPC_GAP_MS, MAX_BUSY_NPC),
            };
            if last.is_some_and(|t| now.saturating_sub(t) < gap) || self.busy(class, now) >= cap {
                continue;
            }
            for &(c, _) in seen.iter().filter(|(_, k)| *k == class) {
                if c.in_combat {
                    continue; // already fighting the player: the title's
                }
                let seed = self.seed;
                let i = match self.recs.iter().position(|r| r.h == c.h) {
                    Some(i) => i,
                    None => {
                        let reaction = match class {
                            Class::Cop => Reaction::Harass,
                            Class::Npc => npc_reaction(roll(c.h, seed), c.armed, cfg.armed),
                        };
                        self.recs.push(Rec { h: c.h, class, reaction, last_seen: now, acted: None, tasked: false });
                        self.recs.len() - 1
                    }
                };
                let r = &mut self.recs[i];
                if r.class != class {
                    // a recycled handle (or a ped that changed sides): decide again
                    *r = Rec { h: c.h, class, reaction: if class == Class::Cop { Reaction::Harass } else { npc_reaction(roll(c.h, seed), c.armed, cfg.armed) }, last_seen: now, acted: None, tasked: false };
                }
                if r.tasked || r.acted.is_some_and(|t| now.saturating_sub(t) < PED_COOLDOWN_MS) {
                    continue;
                }
                r.acted = Some(now);
                r.tasked = true;
                acts.push(Act::Task(c.h, r.reaction));
                match class {
                    Class::Cop => self.last_cop = Some(now),
                    Class::Npc => self.last_npc = Some(now),
                }
                break; // one new reaction per class per scan
            }
        }
        acts
    }
}
