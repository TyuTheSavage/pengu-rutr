//! Furry aggro, pure part (host-tested in dll/probe-pure). Owner rule 12-10: while the PLAYER wears any item listed in
//! `villain-wear-furry.tsv`, predator animals within `furry_aggro_radius_m` attack the player; nothing else changes.
//! Plan: findings/CP-furry-predators.md. Live part: furry_aggro.rs.
//!
//! Trigger rule (owner change 12-10, coordinator): no periodic re-issue. A predator that comes within the radius while
//! a furry item is worn gets the title's own animal attack started ONCE, then the title's AI runs it. It is triggered
//! again only when it left the radius (+2 m hysteresis) and came back, or when its attack ended while it is still in
//! range (looked at no more often than every `RECHECK_MS`). CLEAR_PED_TASKS goes only to peds we triggered, when they
//! leave the radius + 2 m, leave the nearby list, the item comes off, the feature stops, or any fault happens.
//!
//! THIRD-PARTY: idea of the nearby scan and the charge task from Kerosene (MIT, Copyright 2026 ACDevkit and the
//! Kerosene contributors), src/game.cpp scanManaged, src/animals.cpp. No code copied. See NOTICE.md.

/// Ped handle as VISE passes it (16 bytes, two cells).
pub type H = (u64, u64);

/// Hysteresis: a triggered ped is cleared only beyond radius + this.
pub const HYSTERESIS_M: f32 = 2.0;
/// An in-range triggered ped whose attack ended is triggered again no sooner than this after the last trigger.
pub const RECHECK_MS: u64 = 3_000;
/// Most predators triggered at the same time (player safety, CP section 7).
pub const MAX_AGGRESSORS: usize = 3;
/// Scan period (CP section 3: 15 m each ~500 ms).
pub const SCAN_MS: u64 = 500;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// Static model list only (default: GET_IS_PREDATOR semantics are UNVERIFIED).
    List,
    /// GET_IS_PREDATOR only.
    Native,
    /// Either says predator.
    Either,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaskKind {
    /// TASK_COMBAT_ANIMAL_CHARGE_PED (Kerosene animals.cpp), the default.
    Charge,
    /// TASK_COMBAT_PED with no duration (the title's combat start; Kerosene engine_vicehook.cpp `fight`).
    Combat,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub on: bool,
    pub radius_m: f32,
    pub source: Source,
    pub task: TaskKind,
}

impl Default for Config {
    fn default() -> Self {
        // Off by default (Settings page "Wildlife aggro"; cac_core::menu_settings)
        Config { on: false, radius_m: 15.0, source: Source::List, task: TaskKind::Charge }
    }
}

impl Config {
    /// Keys: `furry_aggro = on|off` (default on, owner 12-11), `furry_aggro_radius_m = 15` (3..50), `furry_aggro_source =
    /// list|native|either` (default list), `furry_aggro_task = charge|combat` (default charge). `#` starts a comment.
    pub fn parse(text: &str) -> (Config, Vec<String>) {
        let mut c = Config::default();
        let mut w = Vec::new();
        for (k, v) in config_pairs(text) {
            let v = v.to_ascii_lowercase();
            match k.as_str() {
                "furry_aggro" => on_off(&k, &v, &mut c.on, &mut w),
                "furry_aggro_radius_m" => match v.parse::<f32>() {
                    Ok(r) if r.is_finite() => {
                        let cl = r.clamp(3.0, 50.0);
                        if cl != r {
                            w.push(format!("furry_aggro_radius_m = {v}: kept to {cl} (3..50)"));
                        }
                        c.radius_m = cl;
                    }
                    _ => w.push(format!("furry_aggro_radius_m = {v}: not a number; 15")),
                },
                "furry_aggro_source" => match v.as_str() {
                    "list" => c.source = Source::List,
                    "native" => c.source = Source::Native,
                    "either" => c.source = Source::Either,
                    _ => w.push(format!("furry_aggro_source = {v}: list, native or either; list")),
                },
                "furry_aggro_task" => match v.as_str() {
                    "charge" => c.task = TaskKind::Charge,
                    "combat" => c.task = TaskKind::Combat,
                    _ => w.push(format!("furry_aggro_task = {v}: charge or combat; charge")),
                },
                _ => {}
            }
        }
        (c, w)
    }
}

pub fn config_pairs<'a>(text: &'a str) -> impl Iterator<Item = (String, &'a str)> + 'a {
    text.lines().filter_map(|line| {
        let (k, v) = line.split('#').next().unwrap_or("").split_once('=')?;
        Some((k.trim().to_ascii_lowercase(), v.trim()))
    })
}

pub fn on_off(key: &str, v: &str, slot: &mut bool, w: &mut Vec<String>) {
    match v.to_ascii_lowercase().as_str() {
        "on" => *slot = true,
        "off" => *slot = false,
        v => w.push(format!("{key} = {v}: on or off; kept {}", if *slot { "on" } else { "off" })),
    }
}

/// `villain-wear-furry.tsv`: one hex item hash per line (optional 0x), `#` comments, anything after the first
/// whitespace ignored. Returns the sorted, deduplicated set and one warning per bad line.
pub fn parse_furry_list(text: &str) -> (Vec<u32>, Vec<String>) {
    let mut v = Vec::new();
    let mut w = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("").trim();
        let Some(tok) = line.split_whitespace().next() else { continue };
        let t = tok.trim_start_matches("0x").trim_start_matches("0X");
        match u32::from_str_radix(t, 16) {
            Ok(h) if h != 0 && t.len() <= 8 => v.push(h),
            _ => w.push(format!("line {}: {tok:?} is not a hex item hash", i + 1)),
        }
    }
    v.sort_unstable();
    v.dedup();
    (v, w)
}

/// Any worn item in the furry set (`set` sorted).
pub fn wearing_furry(worn: &[u32], set: &[u32]) -> bool {
    worn.iter().any(|i| set.binary_search(i).is_ok())
}

/// GET_ENTITY_COORDS return cells (x | y << 32, z | w << 32; f32 bits) to x, y, z.
pub fn coords_from_cells(r0: u64, r1: u64) -> [f32; 3] {
    [f32::from_bits(r0 as u32), f32::from_bits((r0 >> 32) as u32), f32::from_bits(r1 as u32)]
}

pub fn dist2(a: [f32; 3], b: [f32; 3]) -> f32 {
    let (dx, dy, dz) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    dx * dx + dy * dy + dz * dz
}

/// The static list holds this model key.
pub fn in_static_list(model: u64) -> bool {
    STATIC_PREDATORS.binary_search_by_key(&model, |p| p.0).is_ok()
}

pub fn static_name(model: u64) -> Option<&'static str> {
    STATIC_PREDATORS.binary_search_by_key(&model, |p| p.0).ok().map(|i| STATIC_PREDATORS[i].1)
}

/// Predator or not, and which test decided (for the log): "list", "native", "both", "none", "native_missing".
pub fn decide(source: Source, native: Option<bool>, list: bool) -> (bool, &'static str) {
    match source {
        Source::List => (list, if list { "list" } else { "none" }),
        Source::Native => match native {
            Some(n) => (n, if n { "native" } else { "none" }),
            None => (false, "native_missing"),
        },
        Source::Either => match (native == Some(true), list) {
            (true, true) => (true, "both"),
            (true, false) => (true, "native"),
            (false, true) => (true, "list"),
            (false, false) => (false, if native.is_none() { "native_missing" } else { "none" }),
        },
    }
}

/// One nearby ped as the live scan saw it this round (dead, players, non-peds are left out by the scan).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cand {
    pub h: H,
    pub human: bool,
    pub predator: bool,
    /// Squared distance to the player, m^2.
    pub dist2: f32,
    /// IS_PED_IN_COMBAT(ped, player): untriggered peds already fighting are left to the title; for triggered peds,
    /// false = the attack ended (UNVERIFIED that the charge task sets it).
    pub in_combat: bool,
    /// HAS_ENTITY_CLEAR_LOS_TO_ENTITY(ped, player) (owner 12-11: a predator reacts only in line of sight; the radius is
    /// the most distance). A triggered predator that loses sight keeps its attack (cleared only by the radius rules).
    pub los: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    Entered,
    Ended,
    LeftRange,
    Gone,
    ItemOff,
    Stopped,
    Fault,
}

impl Why {
    pub fn as_str(self) -> &'static str {
        match self {
            Why::Entered => "entered",
            Why::Ended => "task_ended_in_range",
            Why::LeftRange => "left_range",
            Why::Gone => "not_nearby",
            Why::ItemOff => "item_off",
            Why::Stopped => "stopped",
            Why::Fault => "fault",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    Trigger(H, Why),
    Clear(H, Why),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Tracked {
    h: H,
    last_trigger_ms: u64,
}

/// The peds we triggered, and the session switch (a fault turns the feature off for the session).
#[derive(Debug, Default)]
pub struct Machine {
    tracked: Vec<Tracked>,
    pub disabled: bool,
}

impl Machine {
    pub fn is_tracked(&self, h: H) -> bool {
        self.tracked.iter().any(|t| t.h == h)
    }

    /// One scan. `furry`: the player wears a furry item now. `cands`: the nearby peds (any order).
    pub fn plan(&mut self, furry: bool, cands: &[Cand], radius_m: f32, now: u64) -> Vec<Act> {
        if self.disabled {
            return Vec::new();
        }
        if !furry {
            return self.clear_all(Why::ItemOff);
        }
        let r2 = radius_m * radius_m;
        let out_r = radius_m + HYSTERESIS_M;
        let out2 = out_r * out_r;
        let mut acts = Vec::new();
        // tracked peds first: leave, keep, or trigger again when the attack ended in range
        self.tracked.retain_mut(|t| {
            let Some(c) = cands.iter().find(|c| c.h == t.h) else {
                acts.push(Act::Clear(t.h, Why::Gone));
                return false;
            };
            if c.human || c.dist2 > out2 {
                acts.push(Act::Clear(t.h, Why::LeftRange));
                return false;
            }
            if !c.in_combat && c.los && now.saturating_sub(t.last_trigger_ms) >= RECHECK_MS {
                acts.push(Act::Trigger(t.h, Why::Ended));
                t.last_trigger_ms = now;
            }
            true
        });
        // newcomers: predators within the radius, nearest first, up to the cap
        let mut new: Vec<&Cand> = cands
            .iter()
            .filter(|c| !c.human && c.predator && !c.in_combat && c.los && c.dist2 <= r2 && !self.tracked.iter().any(|t| t.h == c.h))
            .collect();
        new.sort_by(|a, b| a.dist2.total_cmp(&b.dist2));
        new.dedup_by_key(|c| c.h);
        for c in new {
            if self.tracked.len() >= MAX_AGGRESSORS {
                break;
            }
            self.tracked.push(Tracked { h: c.h, last_trigger_ms: now });
            acts.push(Act::Trigger(c.h, Why::Entered));
        }
        acts
    }

    /// Clear every ped we triggered (item off, feature stopped, DLL stopping).
    pub fn clear_all(&mut self, why: Why) -> Vec<Act> {
        self.tracked.drain(..).map(|t| Act::Clear(t.h, why)).collect()
    }

    /// Any fault: off for the session, clear what we triggered.
    pub fn fault(&mut self) -> Vec<Act> {
        self.disabled = true;
        self.clear_all(Why::Fault)
    }
}

/// Static predator list (CP section 2; owner reviews). Generated offline from catalog-models.tsv (kind animal) by
/// model name, both key forms the catalog has (the Menyoo `name||` and the plain name; UNVERIFIED which one the title's
/// GET_ENTITY_MODEL returns, so both are listed): bears, bobcats, coyotes, panthers, Bengal tiger, feral cat, foxes,
/// orca, alligators, caiman, crocodiles, Nile monitor, venomous snakes and pythons, sharks, eagles, hawks, falcon,
/// osprey, owls, caracara. Left out on purpose: dogs (owner decision pending), boar, vultures, other birds and fish.
/// Name regex: ^(crm_bear_|crm_bobcat_|crm_coyote|crm_panther_|crm_tiger_bengal|crm_cat_feral|crm_fox_|crm_whale_orca|
/// a_c_alligator_|crr_alligator_|crr_caiman_|crr_crocodile_|crr_monitor_nile|crr_snake_(coraleastern|cottonmouthflorida|
/// rattlediamondbackeastern|python)|crf_shark_|crb_eagle_|crb_hawk_|crb_falcon_|crb_osprey_|crb_owl_|crb_caracara_).
/// Sorted by key.
pub const STATIC_PREDATORS: [(u64, &str); 105] = [
    (0x0091970153e5f6f0, "crm_bear_polar_m_00||"),
    (0x00b008b15630f9f8, "crr_snake_cottonmouthflorida_m_00"),
    (0x01b1fb1389149d2a, "crr_alligator_twohead_m_00||"),
    (0x03bb33360683f90b, "crb_eagle_golden_m_00"),
    (0x05541c7a76d9c5d0, "crr_crocodile_mutated_m_00||"),
    (0x06ae53f9f9416b58, "crb_owl_barnamerican_m_00"),
    (0x06ef273f50b9abef, "crf_shark_blacktip_m_00||"),
    (0x09325be6ba0f71bd, "crb_osprey_western_m_00||"),
    (0x09df2a8fea549fc7, "crr_monitor_nile_m_00"),
    (0x0a3c24fd3a80224b, "crr_snake_pythonburmese_m_00||"),
    (0x0a96439a006436d6, "crm_bear_legendary_m_00"),
    (0x0b76e741de6fd527, "crm_fox_gray_m_00||"),
    (0x0beb4281c1e10fb8, "crm_coyote_m_00||"),
    (0x0cabc91b7f4107b6, "crb_owl_barnamerican_m_00||"),
    (0x0f7f5b04281b3486, "crr_crocodile_american_m_01||"),
    (0x124bf883a1e481bb, "crm_fox_redamerican_m_00"),
    (0x130ed8ea68ae9a7b, "crb_owl_hornedgreateastern_m_00||"),
    (0x15e27c8dd4e7b55b, "crr_crocodile_legendary_m_00"),
    (0x16baa24089f7fa03, "crr_alligator_legendary_m_00||"),
    (0x16ce78044eed2b21, "crr_alligator_twohead_m_00"),
    (0x1b875a15a0b28457, "crb_hawk_shoulderedred_m_00"),
    (0x1c0f8062993a5ce7, "crb_osprey_western_m_00"),
    (0x1f1ef3358ec2f4bc, "crm_whale_orca_m_01"),
    (0x20e511f7f9bdc9c9, "crr_snake_pythonburmese_m_01||"),
    (0x216a10dd8c7ad97a, "crm_fox_redamerican_m_00||"),
    (0x25e385dc153de6a6, "crr_crocodile_american_m_02||"),
    (0x261b04d6faf12141, "crr_crocodile_mutated_m_00"),
    (0x26417f50d0746fe7, "crm_panther_florida_m_00"),
    (0x2921491f2ac19a7b, "crb_hawk_tailedredeastern_m_00"),
    (0x2afe145e7321a866, "crm_bobcat_rareblack_m_00||"),
    (0x2b85548ff876ebac, "crr_snake_coraleastern_m_00"),
    (0x2bac3fdb15ab81a9, "crr_alligator_american_m_01"),
    (0x2ffe1f58c74e6f91, "crm_bear_polar_f_00"),
    (0x32ab66a590f10b28, "crm_whale_orca_m_00"),
    (0x39d9f37e4d5e9c2f, "crr_alligator_american_m_00||"),
    (0x3b07b997653a57c7, "crr_alligator_legendary_m_00"),
    (0x3c01cde11f3550ce, "crf_shark_blacktip_m_00"),
    (0x3cb1cac9b5a18ed3, "crm_fox_rareblack_m_00||"),
    (0x4014084a72f4f532, "crf_shark_nurse_m_00"),
    (0x417bd40508a721a1, "crb_eagle_bald_m_00"),
    (0x428ac324a19bfbba, "crb_owl_hornedgreateastern_m_00"),
    (0x453825dff573e16f, "crm_tiger_bengal_m_00||"),
    (0x45b215f3e2e37c29, "crm_fox_legendary_m_00"),
    (0x47848f158b3bcbb2, "crb_falcon_peregrineamerican_m_00"),
    (0x4c04c366313c7468, "crm_cat_feral_m_00||"),
    (0x4f1ea219daa1fd01, "crr_crocodile_american_m_00"),
    (0x540996c4036dda07, "crm_fox_gray_m_00"),
    (0x5bdb951fd578a409, "crm_coyote_legendary_m_00"),
    (0x60b6b703517ae350, "crr_caiman_spectacled_m_00"),
    (0x617dee7eadf9b4e4, "crf_shark_hammerheadgreat_m_00"),
    (0x63e8670c219e463a, "crb_caracara_crestednorthern_m_00||"),
    (0x64ef67575ac3f79a, "crm_panther_black_m_00||"),
    (0x65c45a839aede02f, "crr_snake_cottonmouthflorida_m_00||"),
    (0x6798f964ed239f96, "crr_alligator_american_m_01||"),
    (0x69e885880a0781c8, "a_c_alligator_01||"),
    (0x77cbc78bb97ee696, "crb_hawk_tailedredeastern_m_00||"),
    (0x77dc3510037dce9b, "crm_bear_blackamerican_m_00"),
    (0x7a13acd8ba6448b6, "crm_fox_legendary_m_00||"),
    (0x81c6105c16fbbc3e, "crf_shark_nurse_m_00||"),
    (0x849096680f879f41, "crf_shark_bull_m_00"),
    (0x886820b8b82c3e9e, "crr_crocodile_american_m_02"),
    (0x8af94f9727bbf1e6, "crm_panther_florida_f_00||"),
    (0x8b8078ebf77364ea, "crm_whale_orca_m_00||"),
    (0x8e8cd1ab563341da, "crb_hawk_shoulderedred_m_00||"),
    (0x8ec5f48c815d95dd, "crm_whale_orca_m_01||"),
    (0x97d9bb65f75f14af, "crr_snake_coraleastern_m_00||"),
    (0x99b5de6822173b13, "crb_eagle_bald_m_02||"),
    (0x9f0f8bc9aa7474b5, "crm_cat_feral_m_00"),
    (0xa050df459ebd7681, "crm_panther_rareblacksouthern_m_00||"),
    (0xa1ddb02bc015ef63, "crf_shark_bull_m_00||"),
    (0xa1f4ce717e83a01f, "crr_crocodile_american_m_00||"),
    (0xa2eee55de09e0892, "crr_snake_pythoninfluencer_m_00"),
    (0xa3d3fb6e90cc9ee6, "crm_panther_florida_m_00||"),
    (0xa6f3c33c25f0edd1, "crf_shark_tiger_m_00||"),
    (0xa884e47f694d6f3d, "crb_eagle_bald_m_03||"),
    (0xa8d2457fdc90b36c, "crm_bear_polar_f_00||"),
    (0xb166c3085b95981c, "crm_coyote_legendary_m_00||"),
    (0xb1b21f60e9a0f1cc, "crm_bear_legendary_m_00||"),
    (0xb312f805bc928367, "crm_bobcat_florida_m_00||"),
    (0xb610c89e73cda84d, "crb_eagle_bald_m_00||"),
    (0xb6f798137791350d, "crr_crocodile_american_m_01"),
    (0xbae75d1513eb6092, "crm_bear_blackamerican_m_00||"),
    (0xc1fca803ba80abef, "crb_falcon_peregrineamerican_m_00||"),
    (0xc6e7e49266b1ee9f, "crm_panther_black_m_00"),
    (0xcb7e79fb88843e3b, "crb_caracara_crestednorthern_m_00"),
    (0xcba36f16f60127ab, "crf_shark_tiger_m_00"),
    (0xcc163c23e5b4c53a, "crr_alligator_american_m_02"),
    (0xd724cb1854cdf215, "crr_monitor_nile_m_00||"),
    (0xd824844d21a18524, "crr_alligator_american_m_00"),
    (0xda416cd962204047, "crr_snake_rattlediamondbackeastern_m_00"),
    (0xdde5dc755e3636a3, "crr_snake_pythoninfluencer_m_00||"),
    (0xdf44df5198caf527, "crm_coyote_m_00"),
    (0xe03a9ae4d47335d7, "crm_fox_raregolden_m_00||"),
    (0xe33c86ae4646cb4e, "crm_panther_legendary_m_00"),
    (0xe70c2313beed5137, "crr_alligator_american_m_02||"),
    (0xe7f7f58dc54686d9, "crm_tiger_bengal_m_00"),
    (0xeb520e1923bb7601, "crf_shark_hammerheadgreat_m_00||"),
    (0xecfa718f45a61e8b, "crm_panther_legendary_m_00||"),
    (0xee0513f039938b16, "crr_crocodile_legendary_m_00||"),
    (0xeff69196060774fa, "crr_caiman_spectacled_m_00||"),
    (0xf5d268e5d381d898, "crr_snake_pythonburmese_m_00"),
    (0xf6b70f8b9207df96, "crb_eagle_bald_m_01||"),
    (0xfb11697a2c49439b, "crb_eagle_golden_m_00||"),
    (0xfc68e808b510f820, "crm_bobcat_florida_m_00"),
    (0xfd0c6e9fcb471dec, "crr_snake_rattlediamondbackeastern_m_00||"),
];
