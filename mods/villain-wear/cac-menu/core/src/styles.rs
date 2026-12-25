//! Wear styles: the second half of an outfit pair (findings/CS-wear-styles.md). The title's outfit collection holds
//! `(item, variant)` pairs; the variant selects which drawable of the item's metaped record is drawn: a T-shirt tucked
//! or untucked or with rolled sleeves, a jacket open or closed, a hood up or down, a cap's second cut, a shoe's shaft
//! height. Variant 0x44E21C90 (`DEFAULT_PACK`) is the record's first element. Hair has a hidden-mesh variant
//! (`HAT_HAIR_VAR`, drawable `scextrahiddenpoly...`) that the title uses for hair under a hat.
//!
//! Loaded from `villain-wear-styles.tsv` beside the DLL (a copy of findings/CS-styles/item-variants.tsv). Plain
//! tab-separated text, `#` starts a comment line:
//!
//! `item(8 hex)  var(8 hex)  label(joaat dictionary word, may be empty; INFERRED)  drawable name(PROVEN)  source record`
//!
//! Only what can be drawn differently is offered: variants that map to the same drawable as an earlier one of the same
//! item are one style (the first is kept, the default variant first), hidden-mesh variants are never offered. Labels
//! come from the drawable name's cut tokens that differ between the item's styles (`tu` Tucked, `o` Open, `hu` Hood
//! up, `roll` Rolled sleeves, ...), then the joaat label column, then a neutral "Style N".

use std::collections::{HashMap, HashSet};

use crate::catalog::{ParseError, MAX_ITEMS, MAX_LINE};
use crate::outfit::DEFAULT_PACK;

/// Hair (and beard) under headwear: drawable `scextrahiddenpoly_fr1_001_regular_ws00_full` (findings/CS-wear-styles.md).
pub const HAT_HAIR_VAR: u32 = 0x612d_31ea;
/// Most styles one item offers (the rest are dropped; the largest records have 10 drawables).
pub const MAX_STYLES: usize = 16;
/// Longest drawable name kept.
pub const MAX_DRAWABLE: usize = 256;
/// Catalog categories of headwear that hides the hair (the hair goes to `HAT_HAIR_VAR` while one is worn).
pub const HAIR_HIDING_CATEGORIES: [&str; 2] = ["Hats & Caps", "Helmets"];
/// Full-head fur/mascot masks that hide hair (`HAT_HAIR_VAR`) even though half-face masks in "Masks" do not: head-cover
/// meshes (`masksnovelty_*_059/060_hc_*`) and the Animal head masks. Face-cover masks (`masksnovelty_*_048_fc_*`, the
/// Rabbit masks) keep the hair (owner 12-13: "the front face masks can keep her hair").
pub const HAIR_HIDING_ITEMS: [u32; 9] = [
    0xf253_ef95, 0xc698_79c5, 0xed18_ae9d, 0x5e56_9f2f, 0xb6f2_da7a,
    0x86d1_eaad, 0xef7e_b545, 0x73a6_2cb1, 0xe97f_e5f6,
];
/// Catalog categories of hair that has a hat variant.
pub const HAIR_CATEGORIES: [&str; 1] = ["Hairstyles"];

/// One wear style of an item.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Style {
    /// The variant for the outfit pair.
    pub var: u32,
    /// Readable label ("Tucked, long", "Open", "Hood up", "Style 2").
    pub label: String,
    /// The drawable the variant selects (proven name).
    pub drawable: String,
    /// Other variants of the item that select the same drawable (they mean this style).
    pub same: Vec<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct StyleTable {
    /// Items with two or more styles to offer, in table order (default first).
    styles: HashMap<u32, Vec<Style>>,
    /// Items with no element for the default variant (`DEFAULT_PACK`): the first variant the table lists for them
    /// (DO-fur-on-lucia.md: novelty shoes 7c92e429 / 37d14207 list only low_fh / mid_fh / calf variants, and a pair
    /// with the default variant is accepted but never worn, on Jason and Lucia alike).
    first_var: HashMap<u32, u32>,
    /// Items that have the hidden hat variant.
    hat_hair: HashSet<u32>,
    rows: usize,
    skipped: usize,
}

struct Raw {
    var: u32,
    label: String,
    drawable: String,
}

fn hex32(s: &str) -> Option<u32> {
    let s = s.trim();
    let s = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s);
    if s.is_empty() || s.len() > 8 {
        return None;
    }
    u32::from_str_radix(s, 16).ok()
}

impl StyleTable {
    pub fn new() -> StyleTable {
        StyleTable::default()
    }

    /// Parses the table. A bad item or variant hash, a missing field, an over-long line or too many rows is an error
    /// (nothing is loaded); an over-long or control-character drawable name is skipped and counted.
    pub fn from_tsv(text: &str) -> Result<StyleTable, ParseError> {
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        let mut order: Vec<u32> = Vec::new();
        let mut raw: HashMap<u32, Vec<Raw>> = HashMap::new();
        let mut t = StyleTable::new();
        for (n, line) in text.lines().enumerate() {
            let line = line.trim_end_matches('\r');
            if line.len() > MAX_LINE {
                return Err(ParseError { line: n + 1, what: "line too long" });
            }
            if line.trim().is_empty() || line.starts_with('#') {
                continue;
            }
            t.rows += 1;
            if t.rows > MAX_ITEMS {
                return Err(ParseError { line: n + 1, what: "too many rows" });
            }
            let f: Vec<&str> = line.splitn(6, '\t').collect();
            if f.len() < 4 {
                return Err(ParseError { line: n + 1, what: "fewer than 4 fields" });
            }
            let item = hex32(f[0]).ok_or(ParseError { line: n + 1, what: "bad item hash" })?;
            let var = hex32(f[1]).ok_or(ParseError { line: n + 1, what: "bad variant hash" })?;
            let drawable = f[3].trim().to_ascii_lowercase();
            let label = f[2].trim().to_ascii_lowercase();
            if drawable.is_empty() || drawable.len() > MAX_DRAWABLE || drawable.chars().any(|c| c.is_control()) || label.len() > MAX_DRAWABLE || label.chars().any(|c| c.is_control()) {
                t.skipped += 1;
                continue;
            }
            if var == HAT_HAIR_VAR {
                t.hat_hair.insert(item);
            }
            let list = raw.entry(item).or_insert_with(|| {
                order.push(item);
                Vec::new()
            });
            if list.iter().any(|r| r.var == var) {
                continue; // a repeated pair: the first row wins
            }
            if list.len() < 4 * MAX_STYLES {
                list.push(Raw { var, label, drawable });
            }
        }
        for item in order {
            let mut list = raw.remove(&item).unwrap_or_default();
            if !list.is_empty() && !list.iter().any(|r| r.var == DEFAULT_PACK) {
                if let Some(r) = list.iter().find(|r| r.var != HAT_HAIR_VAR && !is_hidden_drawable(&r.drawable)) {
                    t.first_var.insert(item, r.var);
                }
            }
            // the default variant first (it is what a pair without a chosen style draws)
            if let Some(i) = list.iter().position(|r| r.var == DEFAULT_PACK) {
                let d = list.remove(i);
                list.insert(0, d);
            }
            let mut shown: Vec<Style> = Vec::new();
            for r in list {
                if is_hidden_drawable(&r.drawable) {
                    continue;
                }
                if let Some(s) = shown.iter_mut().find(|s| s.drawable == r.drawable) {
                    s.same.push(r.var);
                    continue;
                }
                if shown.len() < MAX_STYLES {
                    shown.push(Style { var: r.var, label: r.label, drawable: r.drawable, same: Vec::new() });
                }
            }
            if shown.len() < 2 {
                continue;
            }
            let drawables: Vec<&str> = shown.iter().map(|s| s.drawable.as_str()).collect();
            let joaat: Vec<&str> = shown.iter().map(|s| s.label.as_str()).collect();
            let labels = style_labels(&drawables, &joaat);
            for (s, l) in shown.iter_mut().zip(labels) {
                s.label = l;
            }
            t.styles.insert(item, shown);
        }
        Ok(t)
    }

    /// The item's styles when it has two or more to offer (else empty).
    pub fn styles(&self, item: u32) -> &[Style] {
        self.styles.get(&item).map_or(&[], |v| v.as_slice())
    }

    /// The variant to send instead of the default one for an item whose record has no default element (None: the
    /// item has one, or the table does not list the item).
    pub fn no_default_var(&self, item: u32) -> Option<u32> {
        self.first_var.get(&item).copied()
    }

    /// The item has the hidden hat variant (`HAT_HAIR_VAR`).
    pub fn has_hat_hair(&self, item: u32) -> bool {
        self.hat_hair.contains(&item)
    }

    /// Which of the item's styles a pair's variant draws: 0 or the default variant = the first style; a variant
    /// that maps to the same drawable as a style = that style. None: the item offers no styles, or the variant is not
    /// one of them (the hat variant, or one this table does not list).
    pub fn style_index(&self, item: u32, var: u32) -> Option<usize> {
        let s = self.styles(item);
        if s.is_empty() {
            return None;
        }
        if var == 0 || var == DEFAULT_PACK {
            return Some(s.iter().position(|x| x.var == DEFAULT_PACK || x.same.contains(&DEFAULT_PACK)).unwrap_or(0));
        }
        s.iter().position(|x| x.var == var || x.same.contains(&var))
    }

    /// The item offers `var` as a style (or as a variant of the same drawable as one).
    pub fn offers(&self, item: u32, var: u32) -> bool {
        self.style_index(item, var).is_some()
    }

    /// Items with two or more styles.
    pub fn len(&self) -> usize {
        self.styles.len()
    }

    pub fn is_empty(&self) -> bool {
        self.styles.is_empty() && self.hat_hair.is_empty()
    }

    /// Data rows read (comments and blank lines not counted).
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Rows skipped (bad drawable or label text).
    pub fn skipped(&self) -> usize {
        self.skipped
    }
}

/// A hidden-mesh drawable (hair under a hat): never offered as a style.
pub fn is_hidden_drawable(d: &str) -> bool {
    d.starts_with("scextrahiddenpoly")
}

/// The cut tokens of a drawable name and its garment word: the tokens after `fr1_NNN` / `mr1_NNN` (the garment word
/// is the token before them), e.g. `tshirtcrewneck_fr1_000_slim_cc_tu_long_full` -> ("tshirtcrewneck", [slim, cc, tu,
/// long, full]). Without that marker every token is a cut token and the garment is the first.
pub fn cut_tokens(drawable: &str) -> (String, Vec<String>) {
    let t: Vec<&str> = drawable.split('_').filter(|x| !x.is_empty()).collect();
    let marker = t.windows(2).position(|w| {
        let a = w[0].as_bytes();
        a.len() >= 3 && (a[0] == b'f' || a[0] == b'm') && a[1] == b'r' && a[2..].iter().all(u8::is_ascii_digit) && !w[1].is_empty() && w[1].bytes().all(|b| b.is_ascii_digit())
    });
    match marker {
        Some(i) => (if i > 0 { t[i - 1].to_string() } else { String::new() }, t[i + 2..].iter().map(|s| s.to_string()).collect()),
        None => (t.first().map(|s| s.to_string()).unwrap_or_default(), t.iter().map(|s| s.to_string()).collect()),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Top,
    Bottom,
    Feet,
    Other,
}

fn kind_of(garment: &str) -> Kind {
    const FEET: [&str; 10] = ["shoe", "boot", "sneaker", "sandal", "heel", "flipflop", "sock", "loafer", "slipper", "trainer"];
    const BOTTOM: [&str; 7] = ["pants", "jeans", "shorts", "skirt", "trouser", "legging", "jogger"];
    const TOP: [&str; 19] = ["shirt", "hoodie", "jacket", "coat", "blazer", "tanktop", "top", "polo", "sweater", "cardigan", "jumper", "vest", "gilet", "parka", "dress", "bodysuit", "blouse", "crop", "sweat"];
    if FEET.iter().any(|w| garment.contains(w)) {
        Kind::Feet
    } else if BOTTOM.iter().any(|w| garment.contains(w)) {
        Kind::Bottom
    } else if TOP.iter().any(|w| garment.contains(w)) {
        Kind::Top
    } else {
        Kind::Other
    }
}

/// The word for one cut token of a drawable name; None = a token with no known meaning (fit, collar code, cut
/// number `ws01`, `alt_00`).
fn token_word(tok: &str, kind: Kind) -> Option<&'static str> {
    Some(match (tok, kind) {
        ("tu", _) => "tucked",
        ("un", _) => "untucked",
        ("ht", _) => "half tucked",
        ("o", _) => "open",
        ("c", _) => "closed",
        ("hu", _) => "hood up",
        ("hd", _) => "hood down",
        ("roll", Kind::Top) => "rolled sleeves",
        ("roll", _) => "rolled up",
        ("tied", _) => "tied",
        ("tieup", _) => "tied up",
        ("long", Kind::Top) => "long",
        ("long", _) => "full length",
        ("mid", Kind::Feet) => "mid height",
        ("mid", _) => "mid length",
        ("short", _) => "short",
        ("low", Kind::Feet) => "low",
        ("calf", _) => "calf height",
        ("high", Kind::Feet) => "high",
        ("ankle", _) => "ankle",
        ("knee", _) => "knee high",
        ("cropped", _) => "cropped",
        ("raised", _) => "raised",
        ("up", _) => "up",
        ("down", _) => "down",
        _ => return None,
    })
}

/// Words of the joaat label column (INFERRED dictionary matches): `tucked_long_tshirt` -> tucked, long.
fn label_words(label: &str) -> Vec<&'static str> {
    let mut out: Vec<&'static str> = Vec::new();
    for w in label.split('_') {
        let word = match w {
            "open" => "open",
            "closed" => "closed",
            "tucked" => "tucked",
            "untucked" => "untucked",
            "hoodup" => "hood up",
            "hooddown" => "hood down",
            "rolled" => "rolled",
            "raised" => "raised",
            "down" => "down",
            "up" => "up",
            "tieup" => "tied up",
            "long" => "long",
            "short" => "short",
            "mid" => "mid length",
            "pulled" => "pulled",
            _ => continue,
        };
        if !out.contains(&word) {
            out.push(word);
        }
    }
    out
}

fn sentence(words: &[&str]) -> String {
    let s = words.join(", ");
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => s,
    }
}

/// Labels for one item's styles (`drawables` in table order, default first; `joaat` the label column, may be
/// empty). Each label names what differs between the styles: the drawable's cut tokens that are not shared by all of
/// them, in name order, else the label column's words, else "Style N" (N = its place, from 1). Labels are unique: a
/// repeated one becomes "Style N".
pub fn style_labels(drawables: &[&str], joaat: &[&str]) -> Vec<String> {
    let cut: Vec<(String, Vec<String>)> = drawables.iter().map(|d| cut_tokens(d)).collect();
    let common: Vec<&String> = cut.first().map(|(_, t)| t.iter().filter(|x| cut.iter().all(|(_, o)| o.contains(x))).collect()).unwrap_or_default();
    let mut out: Vec<String> = Vec::with_capacity(drawables.len());
    for (i, (garment, toks)) in cut.iter().enumerate() {
        let kind = kind_of(garment);
        let mut words: Vec<&str> = Vec::new();
        for t in toks.iter().filter(|t| !common.contains(t)) {
            if let Some(w) = token_word(t, kind) {
                if !words.contains(&w) {
                    words.push(w);
                }
            }
        }
        if words.is_empty() {
            words = label_words(joaat.get(i).copied().unwrap_or(""));
        }
        let label = if words.is_empty() { format!("Style {}", i + 1) } else { sentence(&words) };
        out.push(label);
    }
    for i in 1..out.len() {
        if out[..i].contains(&out[i]) {
            out[i] = format!("Style {}", i + 1);
        }
    }
    out
}

/// The `(item, variant)` choices the headwear of a look makes for its hair (owner 12-11: "hats are worn but hidden": the
/// full hair was drawn over the hat). With a hair-hiding hat or helmet in `look`, every hair item there that has the
/// hat variant gets `HAT_HAIR_VAR`; without one, none does. Returns (headwear on, hair items with the hat variant).
pub fn hat_hair(look: &[u32], cat: &mut dyn FnMut(u32) -> Option<String>, has_hat_hair: &dyn Fn(u32) -> bool) -> (bool, Vec<u32>) {
    let mut hat = false;
    let mut hair = Vec::new();
    for &i in look {
        if HAIR_HIDING_ITEMS.contains(&i) {
            hat = true;
            continue;
        }
        match cat(i) {
            Some(c) if HAIR_HIDING_CATEGORIES.contains(&c.as_str()) => hat = true,
            Some(c) if HAIR_CATEGORIES.contains(&c.as_str()) && has_hat_hair(i) => {
                if !hair.contains(&i) {
                    hair.push(i);
                }
            }
            _ => {}
        }
    }
    (hat, hair)
}
