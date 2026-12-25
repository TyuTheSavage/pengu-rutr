//! Ported from Modmee people_pieces.inc, people_adult.inc, people_tags.inc, wear_ui.inc (wd_extra_build) and plugin.cpp
//! (people_load, src_adult) v0.30.1 (KLVS, Z-ROX), GPL-3.0-or-later.
//!
//! The title's people, as two local text files made by `tools/gen_people.py` from Modmee's data tables:
//! - `catalog-people.tsv`: pieces worn by the title's adults that no shop sells, named after their owner ("Artim's
//!   hair"); rows `item owner_key pack gender category name [kind_by]`. They join the catalog with source `people`.
//! - `catalog-people-models.tsv`: the "Any person" list (named people and the unnamed people of events and jobs); rows
//!   `key model label sex age skin adult named`.
//!
//! ADULTS ONLY, by known child signifiers (owner policy 12-11: "if there is a known child signifier just use that and
//! assume anyone without it to be an adult"), checked here again on every read (the files are never trusted): a piece is
//! taken only when its owner has no child signifier and the piece is no child's piece, head, body, or bare body
//! layer; a person is listed only when their key is not on `CHILD_MODELS` and their name has no child word, whatever the file's
//! `adult` and height columns say. Height is never a gate (the owner changes heights). `adult_by_look` is the same
//! check on a person read in the title (with what they wear).

use std::collections::HashMap;

use crate::catalog::{Catalog, Gender, Item, ParseError, Sources, MAX_ITEMS, MAX_LINE};
use crate::models::{Kind, ModelCatalog};
use crate::minor_facts::{CHILD_ITEMS, CHILD_MODELS};
use crate::people_facts::{BARE_LAYERS, BODY_EXTRA, BODY_LOWER, BODY_UPPER, HEADS};

pub const PIECES_FILE: &str = "catalog-people.tsv";
pub const PEOPLE_FILE: &str = "catalog-people-models.tsv";
/// The model list's category of the people of the list.
pub const ANY_PERSON: &str = "Any person";
/// The category of people's pieces whose kind the offline pass could not tell.
pub const OTHER_PIECES: &str = "People's Pieces";
/// The worn-slot categories of "People's Pieces" found in the title (`item TAB category`, `#` comments), written by
/// villain-wear's slot sweep beside the DLL (owner 12-12: a piece shows under the body slot it is worn in).
pub const SLOTS_FILE: &str = "people-slots.tsv";
/// Longest shown name or category taken from the files.
pub const MAX_TEXT: usize = 80;

/// The title's model key of a model name: the low 64 bits of MurmurHash3_x64_128 (seed 0) of the lower-case name
/// (as tools/gen_models.py; checked against the keys known from the title).
pub fn model_key(name: &str) -> u64 {
    const C1: u64 = 0x87c3_7b91_1142_53d5;
    const C2: u64 = 0x4cf5_ad43_2745_937f;
    let fmix = |mut k: u64| {
        k ^= k >> 33;
        k = k.wrapping_mul(0xff51_afd7_ed55_8ccd);
        k ^= k >> 33;
        k = k.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        k ^ (k >> 33)
    };
    let data = name.to_ascii_lowercase().into_bytes();
    let (mut h1, mut h2) = (0u64, 0u64);
    let blocks = data.len() / 16;
    for i in 0..blocks {
        let k1 = u64::from_le_bytes(data[i * 16..i * 16 + 8].try_into().unwrap());
        let k2 = u64::from_le_bytes(data[i * 16 + 8..i * 16 + 16].try_into().unwrap());
        h1 ^= k1.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
        h1 = h1.rotate_left(27).wrapping_add(h2).wrapping_mul(5).wrapping_add(0x52dc_e729);
        h2 ^= k2.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
        h2 = h2.rotate_left(31).wrapping_add(h1).wrapping_mul(5).wrapping_add(0x3849_5ab5);
    }
    let tail = &data[blocks * 16..];
    let (mut k1, mut k2) = (0u64, 0u64);
    for (i, b) in tail.iter().enumerate() {
        if i < 8 {
            k1 ^= u64::from(*b) << (i * 8);
        } else {
            k2 ^= u64::from(*b) << ((i - 8) * 8);
        }
    }
    if tail.len() > 8 {
        h2 ^= k2.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
    }
    if !tail.is_empty() {
        h1 ^= k1.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
    }
    let n = data.len() as u64;
    h1 ^= n;
    h2 ^= n;
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    h1 = fmix(h1);
    h2 = fmix(h2);
    h1.wrapping_add(h2)
}

pub fn is_child_model(key: u64) -> bool {
    CHILD_MODELS.binary_search(&key).is_ok()
}

/// Owner policy 12-11: anyone without a known child signifier is an adult. A model key counts as adult when it is
/// known (not 0) and not on the child list; the name rule (`child_name`) and the child pieces are checked where the
/// name and the worn pieces are known (`child_signifier`). Height is never a gate (the owner changes heights).
pub fn is_adult_model(key: u64) -> bool {
    key != 0 && !is_child_model(key)
}

/// Words of a model name the title uses for children (owner 12-11): one whole word of the name (split on `_` and
/// digits), so "kidnap" / "kidnp" (kidnap mission roles), "sugarbaby" and "promotergirl" are not matched.
pub const CHILD_WORDS: [&str; 12] = ["kid", "kids", "toddler", "baby", "babies", "child", "children", "infant", "teen", "teens", "teenager", "cousin"];

/// The model name carries a child word (`CHILD_WORDS`).
pub fn child_name(name: &str) -> bool {
    name.to_ascii_lowercase().split(|c: char| !c.is_ascii_alphabetic()).any(|w| CHILD_WORDS.contains(&w))
}

/// The first known child signifier of a person, or None (= an adult): the child model list (Modmee people_adult.inc
/// CHILD_MODELS, from the title's head part names; includes the Tomas family the owner named), a child word in the
/// model name, or a worn child piece (Z-ROX CHILD_ITEMS).
pub fn child_signifier(model: u64, name: &str, worn: &[u32]) -> Option<&'static str> {
    if is_child_model(model) {
        return Some("the title's data names this person a child");
    }
    if child_name(name) {
        return Some("the model's name names a child");
    }
    if worn.iter().any(|i| is_child_item(*i)) {
        return Some("wears something from a child's wardrobe");
    }
    None
}

pub fn is_child_item(id: u32) -> bool {
    CHILD_ITEMS.binary_search(&id).is_ok()
}

/// A head, a body piece, or a bare body layer: never offered as a wardrobe piece.
pub fn is_head_or_body(id: u32) -> bool {
    [&HEADS[..], &BODY_UPPER[..], &BODY_LOWER[..], &BODY_EXTRA[..], &BARE_LAYERS[..]].iter().any(|t| t.binary_search(&id).is_ok())
}

/// Whose a person's piece is, and the variant the person wears it in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Owner {
    pub model: u64,
    pub pack: u32,
}

/// Rows of `catalog-people.tsv` left out, by reason.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Skipped {
    /// Owner not on the adult list, or on the child list.
    pub not_adult: usize,
    /// A child's piece, head, body, or bare body layer.
    pub body_or_child: usize,
    /// Already in the catalog (the shops' own name wins).
    pub in_catalog: usize,
    /// An add-on category, or empty.
    pub bad_category: usize,
}

/// The people's pieces read: whose each is.
#[derive(Debug, Default)]
pub struct PeoplePieces {
    owners: HashMap<u32, Owner>,
    pub skipped: Skipped,
    /// "People's Pieces" rows (kind unknown offline) left out for want of a worn-slot category: item and gender, for
    /// the in-title slot sweep (villain-wear people_slots, `SLOTS_FILE`). Adults' pieces only, none in the catalog.
    pub unsorted: Vec<(u32, Gender)>,
    /// "People's Pieces" rows added under the category `SLOTS_FILE` gives them.
    pub slotted: usize,
}

impl PeoplePieces {
    pub fn len(&self) -> usize {
        self.owners.len()
    }
}

fn clean(s: &str) -> String {
    s.chars().filter(|c| !c.is_control()).take(MAX_TEXT).collect::<String>().trim().to_string()
}

fn hex32(s: &str) -> Option<u32> {
    let s = s.trim();
    (s.len() <= 8).then(|| u32::from_str_radix(s, 16).ok()).flatten()
}

fn hex64(s: &str) -> Option<u64> {
    let s = s.trim();
    (s.len() <= 16).then(|| u64::from_str_radix(s, 16).ok()).flatten()
}

/// Reads `SLOTS_FILE` text: item (hex) TAB category. Bad lines, empty or add-on categories are left out; the last row of
/// an item wins.
pub fn parse_slots(text: &str) -> HashMap<u32, String> {
    let mut out = HashMap::new();
    for line in text.lines() {
        let t = line.trim_end_matches('\r');
        if t.starts_with('#') || out.len() >= MAX_ITEMS {
            continue;
        }
        let mut f = t.split('\t');
        let (Some(id), Some(cat)) = (f.next().and_then(hex32), f.next().map(clean)) else { continue };
        if id != 0 && !cat.is_empty() && cat != OTHER_PIECES && !crate::addon::is_addon_category(&cat) {
            out.insert(id, cat);
        }
    }
    out
}

/// `load_pieces`, with "People's Pieces" rows that `slots` (`parse_slots`) knows added under their worn-slot category;
/// the others stay left out (owner 12-12: no "People's Pieces" category) and are listed in `unsorted`.
pub fn load_pieces_slotted(text: &str, slots: &HashMap<u32, String>, catalog: &mut Catalog) -> Result<PeoplePieces, ParseError> {
    let mut rows = Vec::new();
    for (n, raw) in text.strip_prefix('\u{feff}').unwrap_or(text).lines().enumerate() {
        let line = n + 1;
        let err = |what: &'static str| ParseError { line, what };
        if raw.len() > MAX_LINE {
            return Err(err("line too long"));
        }
        let t = raw.trim_end_matches('\r');
        if t.trim().is_empty() || t.starts_with('#') {
            continue;
        }
        if rows.len() >= MAX_ITEMS {
            return Err(err("too many items"));
        }
        let f: Vec<&str> = t.split('\t').collect();
        if f.len() < 6 {
            return Err(err("expected item, owner, pack, gender, category, name"));
        }
        let id = hex32(f[0]).ok_or(err("bad item hash"))?;
        let model = hex64(f[1]).ok_or(err("bad owner key"))?;
        let pack = hex32(f[2]).ok_or(err("bad pack"))?;
        let gender = match f[3].trim() {
            "F" => Gender::Female,
            "M" => Gender::Male,
            "U" => Gender::Any,
            _ => return Err(err("bad gender")),
        };
        rows.push((id, model, pack, gender, clean(f[4]), clean(f[5])));
    }
    let mut out = PeoplePieces::default();
    for (id, model, pack, gender, mut category, name) in rows {
        let other = category == OTHER_PIECES;
        if other {
            if let Some(c) = slots.get(&id) {
                category = c.clone();
            }
        }
        if !is_adult_model(model) {
            out.skipped.not_adult += 1;
        } else if id == 0 || is_child_item(id) || is_head_or_body(id) {
            out.skipped.body_or_child += 1;
        // owner 12-12: no "People's Pieces" category; pieces whose kind is unknown are left out
        } else if category.is_empty() || category == OTHER_PIECES || crate::addon::is_addon_category(&category) {
            out.skipped.bad_category += 1;
            if category == OTHER_PIECES && catalog.get(id).is_none() {
                out.unsorted.push((id, gender));
            }
        } else if catalog.get(id).is_some() || out.owners.contains_key(&id) {
            out.skipped.in_catalog += 1;
        } else {
            catalog.add(Item { id, gender, category, name, variant: None, sources: Sources::PEOPLE });
            out.owners.insert(id, Owner { model, pack });
            out.slotted += usize::from(other);
        }
    }
    out.unsorted.sort_unstable_by_key(|u| u.0);
    out.unsorted.dedup_by_key(|u| u.0);
    Ok(out)
}

/// One person of the "Any person" list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Person {
    pub key: u64,
    pub model: String,
    pub label: String,
    /// `Some(true)` a woman, `Some(false)` a man, `None` not known.
    pub female: Option<bool>,
    /// 1 young adult, 2 middle-aged, 3 older, 0 not known (Modmee people_tags).
    pub age: u8,
    /// Skin type of the head part 1..6 (cau lat afr asi mea sas), 0 not known.
    pub skin: u8,
    /// A named story person (cs_...), else an unnamed person of an event or a job.
    pub named: bool,
}

/// The "Any person" list: adults only.
#[derive(Debug, Default)]
pub struct PeopleList {
    people: Vec<Person>,
    /// People who need the in-title head check (`adult_by_look`) before they can be listed.
    pub waiting: usize,
    /// Rows refused: a child model, or a repeated key.
    pub refused: usize,
}

impl PeopleList {
    /// Everyone of the file without a known child signifier (child model list, child word in the name); the file's
    /// `adult` and height columns are only information (owner 12-11: height is never a gate).
    pub fn from_tsv(text: &str) -> Result<PeopleList, ParseError> {
        let mut l = PeopleList::default();
        let mut seen = std::collections::HashSet::new();
        for (n, raw) in text.strip_prefix('\u{feff}').unwrap_or(text).lines().enumerate() {
            let line = n + 1;
            let err = |what: &'static str| ParseError { line, what };
            if raw.len() > MAX_LINE {
                return Err(err("line too long"));
            }
            let t = raw.trim_end_matches('\r');
            if t.trim().is_empty() || t.starts_with('#') {
                continue;
            }
            if l.people.len() + l.waiting + l.refused >= MAX_ITEMS {
                return Err(err("too many people"));
            }
            let f: Vec<&str> = t.split('\t').collect();
            if f.len() < 7 {
                return Err(err("expected key, model, label, sex, age, skin, adult"));
            }
            let key = hex64(f[0]).ok_or(err("bad key"))?;
            let model = f[1].trim().to_ascii_lowercase();
            if model.is_empty() || model.len() > 64 || !model.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                return Err(err("bad model name"));
            }
            let female = match f[3].trim() {
                "F" => Some(true),
                "M" => Some(false),
                "U" => None,
                _ => return Err(err("bad sex")),
            };
            let age: u8 = f[4].trim().parse().ok().filter(|a| *a <= 3).ok_or(err("bad age"))?;
            let skin: u8 = f[5].trim().parse().ok().filter(|s| *s <= 6).ok_or(err("bad skin"))?;
            if !is_adult_model(key) || child_name(&model) || !seen.insert(key) {
                l.refused += 1;
                continue;
            }
            let label = clean(f[2]);
            let label = if label.is_empty() { model.clone() } else { label };
            let named = f.get(7).map_or(model.starts_with("cs_"), |w| w.trim() == "named");
            l.people.push(Person { key, model, label, female, age, skin, named });
        }
        Ok(l)
    }

    pub fn len(&self) -> usize {
        self.people.len()
    }

    pub fn iter(&self) -> impl Iterator<Item = &Person> {
        self.people.iter()
    }

    pub fn get(&self, key: u64) -> Option<&Person> {
        self.people.iter().find(|p| p.key == key)
    }

    /// Files every listed person under `ANY_PERSON` in the model catalog with their label (added when missing).
    /// Returns how many were added.
    pub fn apply(&self, models: &mut ModelCatalog) -> usize {
        self.people.iter().filter(|p| models.file_person(p.key, &p.model, &p.label, ANY_PERSON, Kind::Ped)).count()
    }
}
