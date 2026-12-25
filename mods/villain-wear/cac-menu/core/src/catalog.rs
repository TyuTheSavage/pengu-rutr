//! The catalog of wearable items, loaded from a plain tab-separated text so the core needs no
//! JSON library. One item per line, `#` starts a comment:
//!
//! `item(hex)  gender(M|F|U)  category  name  variant(optional)  sources(optional, comma list)`
//!
//! `sources` is provenance: which catalog an item came from (`kerosene`, `menyoo`). An id found in
//! several sources keeps the first source's text and gains the other sources' tags.
//!
//! `tools/gen_catalog.py` makes this text from Menyoo's names.json (and, later, Kerosene's catalog).
//! The catalog is one source of options, not the boundary of the creator: other sources add items
//! through `Catalog::from_tsv` + `Catalog::merge`.

use std::collections::{HashMap, HashSet};

use crate::basemesh::BaseTable;
use crate::styles::StyleTable;

/// Limits that keep a hostile or broken file from exhausting memory or time inside the title process.
pub const MAX_ITEMS: usize = 200_000;
pub const MAX_LINE: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Gender {
    Male,
    Female,
    Any,
}

impl Gender {
    fn parse(s: &str) -> Option<Gender> {
        match s {
            "M" => Some(Gender::Male),
            "F" => Some(Gender::Female),
            "U" => Some(Gender::Any),
            _ => None,
        }
    }

    /// Whether an item of this gender can be shown for a body of `body` (`Any` fits both ways).
    pub fn fits(self, body: Gender) -> bool {
        self == Gender::Any || body == Gender::Any || self == body
    }
}

/// Where an item's identifier was seen, as a set.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sources(u8);

impl Sources {
    pub const NONE: Sources = Sources(0);
    pub const KEROSENE: Sources = Sources(1);
    pub const MENYOO: Sources = Sources(2);
    /// Pieces worn by the title's people that no shop sells (catalog-people.tsv, `crate::people`).
    pub const PEOPLE: Sources = Sources(4);
    /// Unlocked makeup/nails/grillz kits from ExtendedShops v1.1.2 (GPL-3.0).
    pub const EXTENDEDSHOPS: Sources = Sources(8);
    pub const MODMEE: Sources = Sources(16);

    pub fn has(self, other: Sources) -> bool {
        self.0 & other.0 == other.0 && other.0 != 0
    }

    pub fn union(self, other: Sources) -> Sources {
        Sources(self.0 | other.0)
    }

    pub(crate) fn parse_list(list: &str) -> Option<Sources> {
        Self::parse(list)
    }

    fn parse(list: &str) -> Option<Sources> {
        let mut s = Sources::NONE;
        for name in list.split(',').map(str::trim).filter(|n| !n.is_empty()) {
            s = s.union(match name {
                "kerosene" => Sources::KEROSENE,
                "menyoo" => Sources::MENYOO,
                "people" => Sources::PEOPLE,
                "extendedshops" | "extendedshops-1.1.2" | "extendedshops-gpl-b8a3078" => Sources::EXTENDEDSHOPS,
                "modmee" => Sources::MODMEE,
                "wear" => Sources::KEROSENE,
                _ => return None,
            });
        }
        Some(s)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Item {
    pub id: u32,
    pub gender: Gender,
    pub category: String,
    pub name: String,
    /// Colour or variant label; every colour is its own item id in the title.
    pub variant: Option<String>,
    pub sources: Sources,
}

impl Item {
    /// `name (variant)`, or `Item 0000ABCD` when unnamed.
    pub fn display(&self) -> String {
        let base = if self.name.is_empty() { format!("Item {:08X}", self.id) } else { self.name.clone() };
        match &self.variant {
            Some(v) if !v.is_empty() => format!("{base} ({v})"),
            _ => base,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct ParseError {
    pub line: usize,
    pub what: &'static str,
}

#[derive(Default, Debug)]
pub struct Catalog {
    items: Vec<Item>,
    by_id: HashMap<u32, usize>,
    /// Ids that appeared more than once inside one loaded text (a data problem, unlike a merge).
    duplicates: Vec<u32>,
    /// Base-item grouping hints (`catalog-basemesh.tsv`); empty = group by name. Never changes an item or its id.
    bases: BaseTable,
    /// Wear styles per item (`villain-wear-styles.tsv`, findings/CS-wear-styles.md); empty = no style row.
    styles: StyleTable,
    /// Tattoo item -> the title's tattoo place (metaped +0x18, catalog-tattoo-zones.tsv `grp=`); names: `crate::tattoo_places`.
    tattoo_places: HashMap<u32, u32>,
}

impl Catalog {
    pub fn new() -> Catalog {
        Catalog::default()
    }

    pub fn from_tsv(text: &str) -> Result<Catalog, ParseError> {
        fn is_bracelet_name(n: &str) -> bool {
            let n = n.to_ascii_lowercase();
            ["bracelet", "bangle", "bead", "cuff", "charm"].iter().any(|w| n.contains(w)) && !n.contains("watch")
        }
        let mut c = Catalog::new();
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        for (n, line) in text.lines().enumerate() {
            let line = line.trim_end_matches('\r');
            if line.len() > MAX_LINE {
                return Err(ParseError { line: n + 1, what: "line too long" });
            }
            if line.trim().is_empty() || line.starts_with('#') {
                continue;
            }
            if c.items.len() >= MAX_ITEMS {
                return Err(ParseError { line: n + 1, what: "too many items" });
            }
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() < 4 {
                return Err(ParseError { line: n + 1, what: "fewer than 4 fields" });
            }
            let id = u32::from_str_radix(f[0].trim_start_matches("0x").trim_start_matches("0X"), 16)
                .map_err(|_| ParseError { line: n + 1, what: "bad item hash" })?;
            let gender = Gender::parse(f[1]).ok_or(ParseError { line: n + 1, what: "bad gender" })?;
            let sources = match f.get(5) {
                Some(list) => Sources::parse(list).ok_or(ParseError { line: n + 1, what: "bad source" })?,
                None => Sources::NONE,
            };
            let (name, variant) = design_first(&game_markup(f[3]), &game_markup(f.get(4).copied().unwrap_or("")));
            // men's "Bras & Bikini Tops" are base-layer tops (owner 12-10 run 12: Jason's "Eris Elite Long Sleeve Top"
            // sat there, so T-shirt previews never replaced it): filed with the T-shirts
            let category = if f[2] == "Bras & Bikini Tops" && gender == Gender::Male {
                "T-Shirts & Tops".to_string()
            } else if f[2] == "Watches" && is_bracelet_name(&name) {
                // owner 12-12: "A lot of the watches are actually bracelets" (bead, bangle and bracelet sets filed
                // under the title's watch slot)
                "Bracelets".to_string()
            } else {
                f[2].to_string()
            };
            let item = Item { id, gender, category, name, variant, sources };
            if !c.add(item) {
                c.duplicates.push(id);
            }
        }
        Ok(c)
    }

    /// Adds an item. An id already present keeps its text (first source wins) and gains the new
    /// item's sources; returns false then.
    pub fn add(&mut self, item: Item) -> bool {
        if let Some(&i) = self.by_id.get(&item.id) {
            self.items[i].sources = self.items[i].sources.union(item.sources);
            // one source saying "unisex" and the other naming a body: the named body wins (run 12: Beachy Waves was U in
            // kerosene, F in menyoo, and showed on Jason)
            if self.items[i].gender == Gender::Any && item.gender != Gender::Any {
                self.items[i].gender = item.gender;
                if item.gender == Gender::Male && self.items[i].category == "Bras & Bikini Tops" {
                    self.items[i].category = "T-Shirts & Tops".to_string();
                }
            }
            return false;
        }
        self.by_id.insert(item.id, self.items.len());
        self.items.push(item);
        true
    }

    /// Makes the listed items unisex (owner 12-11: the fur items show for both bodies); returns how many were changed.
    pub fn set_unisex(&mut self, ids: &[u32]) -> usize {
        let mut n = 0;
        for id in ids {
            if let Some(&i) = self.by_id.get(id) {
                if self.items[i].gender != Gender::Any {
                    self.items[i].gender = Gender::Any;
                    n += 1;
                }
            }
        }
        n
    }

    /// Moves an item to another category (e.g. add-on items, `crate::addon::add_to_catalog`); false when the id is not here.
    pub fn set_category(&mut self, id: u32, category: &str) -> bool {
        match self.by_id.get(&id) {
            Some(&i) => {
                self.items[i].category = category.to_string();
                true
            }
            None => false,
        }
    }

    /// Adds every item of `other` whose id is not yet here (ids already here gain its sources);
    /// returns how many were added.
    pub fn merge(&mut self, other: Catalog) -> usize {
        let mut added = 0;
        for item in other.items {
            if self.add(item) {
                added += 1;
            }
        }
        added
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Attaches the base-item grouping hints (replacing any earlier table). Items and ids are unchanged.
    pub fn set_bases(&mut self, bases: BaseTable) {
        self.bases = bases;
    }

    /// Attaches the wear styles (replacing any earlier table). Items and ids are unchanged.
    pub fn set_styles(&mut self, styles: StyleTable) {
        self.styles = styles;
    }

    /// The wear styles; empty when no `villain-wear-styles.tsv` was loaded.
    pub fn styles(&self) -> &StyleTable {
        &self.styles
    }

    /// The base-item grouping hints; empty when no `catalog-basemesh.tsv` was loaded.
    /// Body areas of tattoos from catalog-tattoo-zones.tsv (tools/gen_tattoo_zones.py, findings/BZ section 6: rows
    /// `item zone conf evidence`). A "Tattoos" item with a known area gets the category "<Area> Tattoos" ("Left Arm
    /// Tattoos"); unknown or unlisted ones stay "Tattoos". Returns how many items were placed.
    pub fn set_tattoo_zones(&mut self, text: &str) -> usize {
        let mut n = 0;
        for line in text.lines() {
            let mut f = line.split('\t');
            let (Some(id), Some(zone)) = (f.next(), f.next()) else { continue };
            if id.starts_with('#') {
                continue;
            }
            let Ok(id) = u32::from_str_radix(id.trim(), 16) else { continue };
            // the place (Modmee ui1.inc: one place holds one tattoo; its name groups the cards), wherever the area is known
            let grp = line.split_whitespace().find_map(|w| w.strip_prefix("grp=")).and_then(|h| u32::from_str_radix(h, 16).ok());
            if let Some(grp) = grp {
                if self.by_id.contains_key(&id) {
                    self.tattoo_places.insert(id, grp);
                }
            }
            let Some(label) = tattoo_zone_label(zone.trim()).or_else(|| grp.and_then(tattoo_place_zone_label)) else { continue };
            if let Some(&i) = self.by_id.get(&id) {
                if self.items[i].category == "Tattoos" {
                    self.items[i].category = format!("{label} Tattoos");
                    n += 1;
                }
            }
        }
        n
    }

    /// The title's tattoo place of a tattoo item (from `set_tattoo_zones`), `None` when not known.
    pub fn tattoo_place(&self, id: u32) -> Option<u32> {
        self.tattoo_places.get(&id).copied()
    }

    /// The owner's own names (`item TAB category TAB name`, `#` comments): the item takes that name, and the category
    /// when one is given, over the catalogs' (a numbered Menyoo "Mask #102" becomes "Furry Mask"). Returns how many.
    pub fn set_owner_names(&mut self, text: &str) -> usize {
        let mut n = 0;
        for line in text.lines() {
            if line.starts_with('#') {
                continue;
            }
            let mut f = line.split('\t');
            let (Some(id), Some(cat), Some(name)) = (f.next(), f.next(), f.next()) else { continue };
            let (Ok(id), name) = (u32::from_str_radix(id.trim(), 16), name.trim()) else { continue };
            if name.is_empty() {
                continue;
            }
            if let Some(&i) = self.by_id.get(&id) {
                self.items[i].name = name.to_string();
                if !cat.trim().is_empty() {
                    self.items[i].category = cat.trim().to_string();
                }
                n += 1;
            } else if !cat.trim().is_empty() && id != 0 && !crate::people::is_child_item(id) && !crate::addon::is_addon_category(cat.trim()) && self.items.len() < MAX_ITEMS {
                // an item the owner found in the title that no catalog lists (the furry list, 12-11): added with the
                // category given (never a child's piece, never an add-on category)
                self.add(Item { id, gender: Gender::Any, category: cat.trim().chars().take(80).collect(), name: name.chars().take(80).collect(), variant: None, sources: Sources::NONE });
                n += 1;
            }
        }
        n
    }

    pub fn bases(&self) -> &BaseTable {
        &self.bases
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Every item id, in catalog order.
    pub fn iter_ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.items.iter().map(|i| i.id)
    }

    /// Ids repeated inside one loaded text.
    pub fn duplicates(&self) -> &[u32] {
        &self.duplicates
    }

    pub fn get(&self, id: u32) -> Option<&Item> {
        self.by_id.get(&id).map(|&i| &self.items[i])
    }

    /// Category names in first-seen order, each once.
    pub fn categories(&self) -> Vec<&str> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for i in &self.items {
            if seen.insert(i.category.as_str()) {
                out.push(i.category.as_str());
            }
        }
        out
    }

    /// Items filtered by category (None = all), body gender (None = all) and a case-insensitive
    /// query that must appear in the display name; every whitespace-separated word must match.
    pub fn search<'a>(&'a self, category: Option<&str>, body: Option<Gender>, query: &str) -> Vec<&'a Item> {
        let words: Vec<String> = query.split_whitespace().map(|w| w.to_lowercase()).collect();
        self.items
            .iter()
            .filter(|i| category.is_none_or(|c| i.category == c))
            .filter(|i| body.is_none_or(|b| i.gender.fits(b)))
            .filter(|i| {
                let shown = i.display().to_lowercase();
                words.iter().all(|w| shown.contains(w.as_str()))
            })
            .collect()
    }
}

/// Name and variation of a row. The tattoo rows name the style ("Outline", "Shaded", "Colored") and put the design
/// ("Alligator") where the variation goes: the design is the garment, the style its variation (owner 2026-12-10).
fn design_first(name: &str, variant: &str) -> (String, Option<String>) {
    const STYLES: [&str; 4] = ["outline", "shaded", "colored", "coloured"];
    let v = variant.trim();
    if !v.is_empty() && STYLES.contains(&name.trim().to_ascii_lowercase().as_str()) {
        return (v.to_string(), Some(name.trim().to_string()));
    }
    (name.to_string(), (!variant.is_empty()).then(|| variant.to_string()))
}

pub fn shared_place(cat: &str) -> &str {
    cat
}

/// The shown name of a tattoo zone of catalog-tattoo-zones.tsv; `None` for unknown or unlisted zones.
pub fn tattoo_zone_label(zone: &str) -> Option<&'static str> {
    Some(match zone {
        "left_arm" => "Left Arm",
        "right_arm" => "Right Arm",
        "torso" => "Torso",
        "back" => "Back",
        "left_leg" => "Left Leg",
        "right_leg" => "Right Leg",
        "back_left_leg" => "Back of Left Leg",
        "back_right_leg" => "Back of Right Leg",
        "neck" => "Neck",
        "head_or_neck" => "Face", // owner 12-12: was "Head & Neck"
        _ => return None,
    })
}

/// Fallback body-area label from `tattoo_places::PLACES` source word when `catalog-tattoo-zones.tsv` has `unknown`.
pub fn tattoo_place_zone_label(place: u32) -> Option<&'static str> {
    let src = crate::tattoo_places::PLACES.binary_search_by_key(&place, |p| p.0).ok().map(|i| crate::tattoo_places::PLACES[i].2)?;
    let has = |w: &str| src.contains(w);
    if has("neck") {
        Some("Neck")
    } else if has("face") || has("head") || has("ear") || has("cheekbone") || has("forehead") || has("brow") || has("temple") {
        Some("Face")
    } else if has("back") || has("butt") {
        Some("Back")
    } else if has("arm") || has("wrist") || has("hand") || has("shoulder") || has("elbow") || has("fingers") || has("thumb") {
        if has("rt") { Some("Right Arm") } else if has("lt") { Some("Left Arm") } else { None }
    } else if has("leg") || has("ankle") || has("knee") || has("feet") {
        match (has("lt"), has("rt"), has("bck")) {
            (true, _, true) => Some("Back of Left Leg"),
            (true, _, false) => Some("Left Leg"),
            (_, true, true) => Some("Back of Right Leg"),
            (_, true, false) => Some("Right Leg"),
            _ => None,
        }
    } else if has("chest") || has("stomach") || has("torso") || has("ribs") || has("collar") || has("hip") || has("body") {
        Some("Torso")
    } else {
        None
    }
}

/// The title's text markup left in some catalog names (owner 12-10 run 12: "90~case_lower~s~case_end~ Beachy Waves"):
/// `~case_lower~X~case_end~` becomes `x`, `~case_upper~X~case_end~` becomes `X` upper-cased; any other `~tag~` is dropped.
pub fn game_markup(s: &str) -> String {
    if !s.contains('~') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut mode: Option<bool> = None; // Some(true) upper, Some(false) lower
    let mut rest = s;
    while let Some(i) = rest.find('~') {
        let (head, tail) = rest.split_at(i);
        out.push_str(&match mode {
            Some(true) => head.to_uppercase(),
            Some(false) => head.to_lowercase(),
            None => head.to_string(),
        });
        let tail = &tail[1..];
        match tail.find('~') {
            Some(j) => {
                match &tail[..j] {
                    "case_lower" => mode = Some(false),
                    "case_upper" => mode = Some(true),
                    "case_end" => mode = None,
                    _ => {}
                }
                rest = &tail[j + 1..];
            }
            None => {
                out.push('~');
                rest = tail;
            }
        }
    }
    out.push_str(rest);
    out
}
