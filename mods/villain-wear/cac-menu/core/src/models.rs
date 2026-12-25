//! The character model catalog: which models the title might have, by key, with names where data exists. Candidates
//! only: the title's own model map decides which of them exist in this build (a read-only run of the DLL logs that).
//!
//! Text format (`tools/gen_models.py` writes it), tab separated, `#` starts a comment:
//! `key_hex  model  display_name  kind  category  sources`
//! The key is the title's 64-bit model key (low 64 bits of MurmurHash3_x64_128 of the lowercase model name).
//! Model selection is first-class (DESIGN.md): both protagonists, any model; this catalog is the browse list.

use std::collections::HashMap;

use crate::catalog::{ParseError, Sources, MAX_ITEMS, MAX_LINE};

/// The player characters' keys (CONFIRMED: Lucia in the title; Jason by the key hash and Menyoo's list).
pub const LUCIA_KEY: u64 = 0x6b13_b6b4_3f95_9856;
pub const JASON_KEY: u64 = 0xfbf1_dae4_1545_b75d;

/// Who the player IS, as READ from the title. Separate from what the ped looks like (`model_key`): with appearance
/// replacement the ped keeps the protagonist's own model while wearing another look; with entity swap the ped model
/// itself changes (research only, unproven). The only evidenced read of "who is played" is the ped's own model key
/// equalling a lead's key. Anything else is `Unknown`: the protagonist is NEVER guessed (not from body gender, not
/// from the UI selection). `Unknown` must not block entry; it only means no protagonist-specific claim can be made.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Protagonist {
    Lucia,
    Jason,
    Unknown,
}

impl Protagonist {
    /// Evidenced read: the lead whose own key this is, else `Unknown`.
    pub fn from_model_key(key: u64) -> Protagonist {
        match key {
            LUCIA_KEY => Protagonist::Lucia,
            JASON_KEY => Protagonist::Jason,
            _ => Protagonist::Unknown,
        }
    }

    /// The lead's own model key (`None` for `Unknown`).
    pub fn key(self) -> Option<u64> {
        match self {
            Protagonist::Lucia => Some(LUCIA_KEY),
            Protagonist::Jason => Some(JASON_KEY),
            Protagonist::Unknown => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Ped,
    Animal,
    Player,
    Vehicle,
}

impl Kind {
    fn parse(s: &str) -> Option<Kind> {
        Some(match s {
            "ped" => Kind::Ped,
            "animal" => Kind::Animal,
            "player" => Kind::Player,
            "vehicle" => Kind::Vehicle,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Model {
    pub key: u64,
    /// The model's name, or empty when only the key is known.
    pub model: String,
    pub display: String,
    pub kind: Kind,
    pub category: String,
    pub sources: Sources,
}

impl Model {
    /// The name to show: the display name, else the model name, else `Model 0x....` (like an unnamed clothing item).
    pub fn shown(&self) -> String {
        if !self.display.is_empty() {
            self.display.clone()
        } else if !self.model.is_empty() {
            self.model.clone()
        } else {
            format!("Model {:#018x}", self.key)
        }
    }

    pub fn is_named(&self) -> bool {
        !self.display.is_empty() || !self.model.is_empty()
    }

    /// One of the two protagonists.
    pub fn is_protagonist(&self) -> bool {
        self.key == LUCIA_KEY || self.key == JASON_KEY
    }
}

#[derive(Debug, Default)]
pub struct ModelCatalog {
    models: Vec<Model>,
    by_key: HashMap<u64, usize>,
}

impl ModelCatalog {
    pub fn new() -> ModelCatalog {
        ModelCatalog::default()
    }

    pub fn from_tsv(text: &str) -> Result<ModelCatalog, ParseError> {
        let mut c = ModelCatalog::new();
        for (n, raw) in text.strip_prefix('\u{feff}').unwrap_or(text).lines().enumerate() {
            let line = n + 1;
            let err = |what: &'static str| ParseError { line, what };
            if raw.len() > MAX_LINE {
                return Err(err("line too long"));
            }
            let t = raw.trim_end_matches('\r');
            if t.trim().is_empty() || t.trim_start().starts_with('#') {
                continue;
            }
            let f: Vec<&str> = t.split('\t').collect();
            if f.len() < 5 {
                return Err(err("expected key, model, display name, kind, category"));
            }
            let hex = f[0].trim();
            let hex = hex.strip_prefix("0x").or_else(|| hex.strip_prefix("0X")).unwrap_or(hex);
            let key = u64::from_str_radix(hex, 16).map_err(|_| err("bad key"))?;
            let kind = Kind::parse(f[3].trim()).ok_or_else(|| err("unknown kind"))?;
            let sources = match f.get(5) {
                Some(s) => Sources::parse_list(s).ok_or_else(|| err("unknown source"))?,
                None => Sources::NONE,
            };
            if c.models.len() >= MAX_ITEMS {
                return Err(err("too many models"));
            }
            if c.by_key.contains_key(&key) {
                return Err(err("repeated key"));
            }
            c.by_key.insert(key, c.models.len());
            c.models.push(Model { key, model: f[1].trim().to_lowercase(), display: f[2].trim().to_string(), kind, category: f[4].trim().to_string(), sources });
        }
        Ok(c)
    }

    pub fn len(&self) -> usize {
        self.models.len()
    }

    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }

    pub fn get(&self, key: u64) -> Option<&Model> {
        self.by_key.get(&key).map(|&i| &self.models[i])
    }

    pub fn iter(&self) -> impl Iterator<Item = &Model> {
        self.models.iter()
    }

    /// Takes every model out for which `child` says so (owner 12-11: child models are never offered, not for Create
    /// NPC, Play as NPC or anything else). Returns how many went.
    pub fn remove_where(&mut self, child: impl Fn(&Model) -> bool) -> usize {
        let before = self.models.len();
        self.models.retain(|m| !child(m));
        self.by_key = self.models.iter().enumerate().map(|(i, m)| (m.key, i)).collect();
        before - self.models.len()
    }

    /// Files a person of the "Any person" list (`crate::people`) under `category`: a catalogued model keeps its own
    /// name and kind and takes the category (and the label when it had no display name); a missing one is added with
    /// source `people`. Returns true when added. Vehicles and animals are never refiled.
    pub fn file_person(&mut self, key: u64, model: &str, label: &str, category: &str, kind: Kind) -> bool {
        if let Some(&i) = self.by_key.get(&key) {
            let m = &mut self.models[i];
            if matches!(m.kind, Kind::Ped | Kind::Player) {
                m.category = category.to_string();
                if m.display.is_empty() {
                    m.display = label.to_string();
                }
                if m.model.is_empty() {
                    m.model = model.to_ascii_lowercase();
                }
            }
            return false;
        }
        if self.models.len() >= MAX_ITEMS {
            return false;
        }
        self.by_key.insert(key, self.models.len());
        self.models.push(Model { key, model: model.to_ascii_lowercase(), display: label.to_string(), kind, category: category.to_string(), sources: Sources::PEOPLE });
        true
    }
}

/// cs_vicki (catalog key; Vicky mod, in-title run 2026-12-07).
pub const VICKI_KEY: u64 = 0x6307_3d1e_e4a0_783a;

/// How a model is put on the player. Never conflate: they have different evidence and different risks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mechanism {
    /// The player ped keeps its own model and rig; a donor look is worn (mechanism A).
    AppearanceReplacement,
    /// The ped model itself changes (mechanism B). Kerosene's model change (model_swap.rs); at most `Likely` until a recorded run;
    /// `Experimental` for animals.
    EntitySwap,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Level {
    /// Best to worst. Blocked sorts last.
    Works,
    Likely,
    Experimental,
    Blocked,
}

/// The PROVEN table: (protagonist, target key, mechanism) tuples with a recorded successful in-title run on this
/// stack. Data, not code: add a row only with a recorded run. Today: Lucia x cs_vicki, appearance replacement.
pub const PROVEN: [(Protagonist, u64, Mechanism); 1] = [(Protagonist::Lucia, VICKI_KEY, Mechanism::AppearanceReplacement)];

/// Third-party claims only (AD tested lists, Kerosene): never Works, at most Likely. Only keys whose catalog name is
/// unambiguous are listed (the AD names boobie, brian, roxy match several catalog rows and are left out).
pub const THIRD_PARTY: [(Protagonist, u64); 4] = [
    (Protagonist::Lucia, 0x9546_0bfd_b390_7738),  // cs_mandy
    (Protagonist::Jason, 0x78b2_6fde_4636_0cd8),  // cs_cal
    (Protagonist::Jason, 0x7bec_e054_2858_499b),  // cs_drequan
    (Protagonist::Jason, 0x0520_920f_df95_1443),  // cs_raul
];

/// What is known about a target model. `None` = not measured (never guessed). Every field is a DATA fact (AF s3):
/// none is about age or sex. `marker_matches` is a body-rig fact (the gender marker equals the protagonist's), not a
/// policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModelFacts {
    /// Catalog kind; `None` = the key is not in the catalog.
    pub kind: Option<Kind>,
    /// The key resolves in this build's model map.
    pub key_resolves: Option<bool>,
    /// The record has a MetaPed (human rig with a look system).
    pub meta_ped: Option<bool>,
    /// A default look exists and passes the +0x21C consistency test.
    pub look_data: Option<bool>,
    /// The body marker equals the protagonist's.
    pub marker_matches: Option<bool>,
    /// The filed hash (+0x21C) equals the protagonist's.
    pub filed_hash_matches: Option<bool>,
    /// At least 10 of 13 shared body pieces derivable.
    pub body_pieces_ok: Option<bool>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Verdict {
    pub level: Level,
    /// One plain sentence, always set.
    pub reason: &'static str,
}

impl Verdict {
    /// Whether Apply may be enabled: Works and Likely always; Experimental only with the visible experimental toggle
    /// on; Blocked never. Apply stays disabled for anything else (including an `Unknown` protagonist that only reaches
    /// Experimental).
    pub fn allows_apply(&self, experimental_enabled: bool) -> bool {
        match self.level {
            Level::Works | Level::Likely => true,
            Level::Experimental => experimental_enabled,
            Level::Blocked => false,
        }
    }
}

/// The compatibility verdict, computed from data BEFORE anything is applied (rules: findings/AF-model-capability-map.md
/// s3). Pure.
/// 1. Blocked, data reasons only: vehicle; key does not resolve; (appearance replacement) animal/non-human or no
///    MetaPed; (appearance replacement) no look data. Never for age or sex. Modmee's adult gate is NOT adopted.
/// 2. Works only for a tuple in `PROVEN` (recorded in-title run).
/// 3. Likely: appearance replacement, protagonist known, every data fact measured and passing, and the filed hash
///    equals the protagonist's, or a third-party claim exists for this (protagonist, key), or the key is proven for the
///    other protagonist (sibling donor).
/// 4. Experimental otherwise: entity swap (always), `Unknown` protagonist, gender marker mismatch, unmeasured facts,
///    not in the catalog.
/// `Unknown` protagonist: no protagonist-specific claim exists, so never Works or Likely; Blocked still applies.
pub fn verdict_for(model_key: u64, protagonist: Protagonist, facts: &ModelFacts, mechanism: Mechanism) -> Verdict {
    let v = |level, reason| Verdict { level, reason };
    let a = mechanism == Mechanism::AppearanceReplacement;
    if facts.kind == Some(Kind::Vehicle) {
        return v(Level::Blocked, "This is a vehicle, not a character.");
    }
    if facts.key_resolves == Some(false) {
        return v(Level::Blocked, "This model does not exist in this build of the title.");
    }
    if a {
        if facts.kind == Some(Kind::Animal) {
            return v(Level::Blocked, "Animals have no wardrobe or look system to apply.");
        }
        if facts.meta_ped == Some(false) {
            return v(Level::Blocked, "This model has no human look system (no MetaPed).");
        }
        if facts.look_data == Some(false) {
            return v(Level::Blocked, "This model has no usable look data.");
        }
    }
    if !a {
        if facts.kind == Some(Kind::Animal) {
            return v(Level::Experimental, "An animal can be played but has no wardrobe; a water animal needs water.");
        }
        if matches!(facts.kind, Some(Kind::Ped) | Some(Kind::Player)) {
            return v(Level::Likely, "Become this model where you stand (Kerosene's model change); not yet run here.");
        }
        return v(Level::Experimental, "Not a known character model: the title may refuse it.");
    }
    if PROVEN.iter().any(|&(p, k, m)| p == protagonist && k == model_key && m == mechanism) {
        return v(Level::Works, "Worked in a recorded in-title run.");
    }
    if protagonist == Protagonist::Unknown {
        return v(Level::Experimental, "The playing character could not be identified, so no compatibility claim can be made.");
    }
    if facts.marker_matches == Some(false) {
        return v(Level::Experimental, "The body type differs from the playing character's (can be tried, unproven).");
    }
    let measured = facts.kind.is_some()
        && facts.key_resolves == Some(true)
        && facts.meta_ped == Some(true)
        && facts.look_data == Some(true)
        && facts.marker_matches == Some(true)
        && facts.body_pieces_ok == Some(true);
    if !measured {
        return v(Level::Experimental, "Not yet measured: this model's data has not been checked in this build.");
    }
    let sibling = PROVEN.iter().any(|&(p, k, m)| p != protagonist && p != Protagonist::Unknown && k == model_key && m == mechanism);
    let claim = THIRD_PARTY.iter().any(|&(p, k)| p == protagonist && k == model_key);
    if facts.filed_hash_matches == Some(true) || claim || sibling {
        return v(Level::Likely, "Data checks pass and similar combinations are reported to work; not yet run here.");
    }
    v(Level::Experimental, "Data checks pass but nothing shows this combination works.")
}
