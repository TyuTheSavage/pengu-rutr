//! The catalog as the browser shows it: one card per base item, with its colours and patterns as variations (in the
//! game each variation is its own item id, and every variation here keeps its exact catalog item id; nothing merges
//! ids), grouped into three areas.
//!
//! Grouping (UI-SPEC 4): items group by (category, name, body) as the baseline. The catalog's base table
//! (`catalog-basemesh.tsv`, `cac_core::BaseTable`) refines that when it is loaded: `mesh` rows may join name groups that
//! share one base mesh into one card (across names), `split` rows move an item out of its name group into its base
//! group, `name` rows and items without a row keep the name grouping. Menyoo numbered names ("Bob Hairstyle #01") are
//! never merged. Groups never cross a category or a body.

use std::collections::HashMap;

use cac_core::{is_numbered_name, BaseEvidence, Catalog, Gender, VariantKind};

use crate::canvas::Color;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Area {
    Clothing,
    Hair,
    Makeup,
    Headwear,
    Accessories,
    Tattoos,
    /// External add-on tab categories (`cac_core::addon`).
    Addon,
    /// The Fur tab: items by id (villain-wear-furry.tsv), never by category (`area_of` never says Fur).
    Fur,
}

const HAIR: [&str; 4] = ["Hairstyles", "Hair Color", "Facial Hair", "Facial Hair & Brow Color"];
const MAKEUP: [&str; 11] = [
    "Lipstick",
    "Eyeshadow",
    "Eyeliner",
    "Blush",
    "Brows",
    "Eyebrows",
    "Lashes",
    "Makeup",
    "Fingernails",
    "Toenails",
    "Nails",
];
const HEADWEAR: [&str; 2] = ["Hats & Caps", "Helmets"];
const ACCESSORIES: [&str; 11] = [
    "Masks",
    "Glasses",
    "Piercings & Earrings",
    "Necklaces & Chains",
    "Bracelets",
    "Watches",
    "Rings",
    "Grills",
    "Headphones & Earbuds",
    "Gloves",
    "Bags",
];

/// A piece named after its hash ("Head wrap C487E4B1"): found by a sweep, never named or checked on a body (owner
/// 12-16: such a head wrap floated over short hair). Random leaves these out; they stay pickable by hand.
pub fn auto_named(name: &str) -> bool {
    name.rsplit_once(' ').is_some_and(|(_, h)| h.len() == 8 && h.bytes().all(|b| b.is_ascii_digit() || (b'A'..=b'F').contains(&b)))
}

pub fn area_of(category: &str) -> Area {
    if HAIR.contains(&category) {
        Area::Hair
    } else if MAKEUP.contains(&category) {
        Area::Makeup
    } else if HEADWEAR.contains(&category) {
        Area::Headwear
    } else if ACCESSORIES.contains(&category) {
        Area::Accessories
    } else if category == "Tattoos" || category.ends_with(" Tattoos") {
        Area::Tattoos
    } else if cac_core::addon::is_addon_category(category) {
        Area::Addon
    } else {
        Area::Clothing
    }
}

/// The chip a card is listed under (owner 2026-12-10): bras, bikini tops and bikini bottoms share one "Bras & Bikinis"
/// chip; the leggings and tights of the title's "Bikini Bottoms & Leggings" go to "Leggings", its briefs to "Underwear".
/// Chips with fewer than `MIN_CHIP_CARDS` cards are folded into "Other" by the menu.
pub fn chip_of(category: &str, name: &str) -> String {
    let n = name.to_ascii_lowercase();
    match category {
        "Bras & Bikini Tops" => BRAS_BIKINIS.into(),
        "Bikini Bottoms & Leggings" if n.contains("bikini") || n.contains("thong") => BRAS_BIKINIS.into(),
        "Bikini Bottoms & Leggings" if n.contains("brief") => "Underwear".into(),
        "Bikini Bottoms & Leggings" => "Leggings".into(),
        "Nails" => "Fingernails".into(),
        "Eyebrows" => "Brows".into(),
        "Other (grooming)" => OTHER_CHIP.into(),
        // tattoos: one chip per body area (catalog-tattoo-zones.tsv, owner parlor calibration 12-10); unplaced: Other
        "Tattoos" => OTHER_CHIP.into(),
        c if c.ends_with(" Tattoos") => c.trim_end_matches(" Tattoos").into(),
        // External add-on tab: chip label registered for this category
        c if cac_core::addon::chip_for_category(c).is_some() => cac_core::addon::chip_for_category(c).unwrap_or_default(),
        c => c.into(),
    }
}
/// A card's chip on the tab of `area`: `chip_of`, but on the Fur tab individual onesies/suits go under "Suits"
/// while full fursuit preset outfits stay under "Outfits".
pub fn area_chip(area: Area, category: &str, name: &str) -> String {
    if area == Area::Fur && FUR_OUTFIT_CATEGORIES.contains(&category) {
        return FUR_SUITS_CHIP.into();
    }
    chip_of(category, name)
}
pub const FUR_OUTFITS_CHIP: &str = "Outfits";
pub const FUR_SUITS_CHIP: &str = "Suits";
const FUR_OUTFIT_CATEGORIES: [&str; 6] = ["Outfits & Uniforms", "Animal Suits", "Full Suits", "Coveralls & Unitards", "Bodysuits & Swimsuits", "Dresses & Jumpsuits"];
pub const BRAS_BIKINIS: &str = "Bras & Bikinis";
pub const OTHER_CHIP: &str = "Other";
/// A chip needs this many cards (in the tab, as filtered) to stand on its own (owner 2026-12-10: "less than 3 go in Other").
pub const MIN_CHIP_CARDS: usize = 3;

/// Whether a card is known non-body-wearable (kept visible in catalog with a note, never previewed/committed/captured).
pub fn is_unwearable_card(m: &Model) -> bool {
    m.category == "Bags" && m.name.starts_with("Duffel Bag")
}

/// Whether a card is an outfit card of the Outfits chip (cac_core::outfits).
pub fn is_outfit_category(category: &str) -> bool {
    category == cac_core::outfits::CATEGORY
}

/// The Outfits chip's cards (owner 12-10, findings/CR-outfits.md): one per whole outfit, in the title's order, each
/// with the outfit's id as its only variation; while the outfits are read, or when none can be, one placeholder card
/// that is never tried on or kept.
pub fn outfit_models(v: &cac_core::outfits::View) -> Vec<Model> {
    use cac_core::outfits::{View, PLACEHOLDER};
    let card = |id: u32, name: &str, sub: &str, note: &str| Model {
        name: name.to_string(),
        category: cac_core::outfits::CATEGORY.to_string(),
        gender: Gender::Any,
        items: vec![id],
        variants: vec![sub.to_string()],
        kinds: vec![None],
        hay: vec![format!("{} {} outfit {}", name, sub, note).to_lowercase()],
        base: None,
        unnamed: false,
        note: Some(note.to_string()),
        group: None,
    };
    match v {
        View::Reading => vec![card(PLACEHOLDER, "Reading outfits", "", "Looking up this character's outfits")],
        View::Unavailable(why) => vec![card(PLACEHOLDER, "Outfits not available", "", why)],
        View::Ready(cards) => cards.iter().map(|c| card(c.id, &c.title, &c.subtitle, &c.meta)).collect(),
    }
}

/// Categories drawn as colour swatches (the title offers these colours only as named items; no wheel).
pub fn is_swatch_category(category: &str) -> bool {
    matches!(category, "Hair Color" | "Facial Hair & Brow Color")
}

#[derive(Clone, Debug)]
pub struct Model {
    pub name: String,
    pub category: String,
    pub gender: Gender,
    /// Catalog item ids, one per variation: the solid colours, then the patterns, each in catalog order. Exact ids:
    /// what is tried on, worn and saved.
    pub items: Vec<u32>,
    /// Same length as `items`: the variation label (the colour or pattern; for an item of another name joined by its
    /// base, that name too), or empty.
    pub variants: Vec<String>,
    /// Same length as `items`: solid or pattern as the base table says, `None` = guess from the label.
    pub kinds: Vec<Option<VariantKind>>,
    /// Same length as `items`: lower-case search text of each variation (item name, category, label).
    pub hay: Vec<String>,
    /// The base key when the base table joined or split this group, else `None` (a plain name group).
    pub base: Option<String>,
    pub unnamed: bool,
    /// The card's own second line instead of the variation count (outfit cards: "37 pieces", or why none is listed).
    pub note: Option<String>,
    /// The group the card stands in inside its chip, by rank (tattoos: the title's tattoo place and its own name, Modmee
    /// ui1.inc; `None` = no group, listed after the grouped cards).
    pub group: Option<(u32, String)>,
}

impl Model {
    /// The first variation whose search text holds every word, if any.
    pub fn variant_matching(&self, words: &[String]) -> Option<usize> {
        self.hay.iter().position(|h| words.iter().all(|w| h.contains(w.as_str())))
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum Node {
    Name(String, String, u8),
    Base(String, String, u8),
}

fn gender_key(g: Gender) -> u8 {
    match g {
        Gender::Male => 0,
        Gender::Female => 1,
        Gender::Any => 2,
    }
}

const COLOUR_WORDS: &[&str] = &[
    "black", "white", "grey", "gray", "brown", "blue", "navy", "red", "green", "olive", "khaki", "pink", "purple",
    "orange", "yellow", "beige", "cream", "tan", "teal", "silver", "gold", "maroon", "burgundy", "lilac", "lime",
];

/// A Menyoo numbered name split into (leading colour word or "", the noun phrase, the number):
/// "Black Sneakers Shoes #01" gives ("Black", "Sneakers Shoes", "01"), "Boots #36" gives ("", "Boots", "36").
pub fn split_numbered(name: &str) -> Option<(String, String, String)> {
    if !is_numbered_name(name) {
        return None;
    }
    let t = name.trim_end();
    let i = t.rfind('#')?;
    let num = t[i + 1..].to_string();
    let head = t[..i].trim_end();
    let (colour, noun) = match head.split_once(' ') {
        Some((c, rest)) if COLOUR_WORDS.contains(&c.to_lowercase().as_str()) => (c.to_string(), rest.trim().to_string()),
        _ => (String::new(), head.to_string()),
    };
    // "Sneakers Shoes" reads as "Sneakers"
    let noun = match noun.rsplit_once(' ') {
        Some((first, "Shoes")) => first.to_string(),
        _ => noun,
    };
    if noun.is_empty() {
        return None;
    }
    Some((colour, noun, num))
}

/// An unnumbered name led by a colour word, split into (colour, the rest): "Red Lace Underwear" gives ("Red",
/// "Lace Underwear"). The rest must keep a word (a bare "Black" is no garment).
pub fn colour_led(name: &str) -> Option<(String, String)> {
    if is_numbered_name(name) {
        return None;
    }
    let (c, rest) = name.trim().split_once(' ')?;
    let rest = rest.trim();
    (COLOUR_WORDS.contains(&c.to_lowercase().as_str()) && !rest.is_empty()).then(|| (c.to_string(), rest.to_string()))
}

/// The garment a numbered or colour-led name is (its noun phrase without the colour), for the merge by noun.
fn noun_of(name: &str) -> Option<String> {
    split_numbered(name).map(|(_, n, _)| n).or_else(|| colour_led(name).map(|(_, n)| n))
}

/// Bare footwear type nouns (no model/style qualifier): never merged by colour-led name alone without mesh evidence,
/// and treated as Menyoo placeholders behind real shoe names (`EK` M07).
fn is_generic_shoe_noun(noun: &str) -> bool {
    matches!(
        noun.to_ascii_lowercase().as_str(),
        "shoe" | "shoes"
            | "boot" | "boots"
            | "sneaker" | "sneakers" | "sneakers shoes"
            | "sandal" | "sandals"
            | "slide" | "slides"
            | "heel" | "heels"
            | "stiletto" | "stilettos"
            | "loafer" | "loafers"
            | "flat" | "flats"
            | "oxford" | "oxfords"
            | "brogue" | "brogues"
            | "runner" | "runners"
            | "trainer" | "trainers"
            | "slip-on" | "slip-ons"
            | "flip flop" | "flip flops"
            | "slipper" | "slippers"
            | "espadrille" | "espadrilles"
            | "high top" | "high tops"
            | "low top" | "low tops"
            | "clog" | "clogs"
            | "mule" | "mules"
            | "pump" | "pumps"
            | "wedge" | "wedges"
            | "paw" | "paws"
    )
}

/// Whether a name is a placeholder (Menyoo `#NN`, or in Shoes a bare colour-led generic footwear noun such as
/// "Purple Shoes" / "Grey Boots") that a real garment name beats.
fn is_placeholder_name(category: &str, name: &str) -> bool {
    is_numbered_name(name)
        || (category == "Shoes" && colour_led(name).is_some_and(|(_, noun)| is_generic_shoe_noun(&noun)))
}

/// The base key used to group items into cards. For `Shoes`, an exact 64-bit PSIN drawable mesh key (`m<16hex>.<cut>`)
/// groups by its exact mesh hash (`m<16hex>`) so clothing cut suffixes (`.shoe` vs `.sneaker`, `.high` vs `.top-high`,
/// `.flop` vs `.flop-skinny`, `.boot` vs `.boot-zip`, `.sandal` vs `.sandal-strap`, `.360` vs `.runner`, `.trainer` vs
/// `.sneaker`, `.low-rise` vs `.sneaker`, `.stiletto-strap` vs `.shoe`) never split identical 3D shoe models (`EK` M07).
/// Legacy parent-hash keys and non-shoe categories keep their full base key.
fn base_group_key<'a>(category: &str, base: &'a str) -> &'a str {
    if category == "Shoes" {
        if let Some((prefix, _)) = base.split_once('.') {
            if prefix.len() == 17 && prefix.starts_with('m') && prefix[1..].bytes().all(|b| b.is_ascii_hexdigit()) {
                return prefix;
            }
        }
    }
    base
}

/// Shape key for grid ordering inside a category: folds hyphenated footwear cut variants (`boot-high`, `boot-zip`,
/// `boot-biker` -> `boot`; `sandal-strap` -> `sandal`; `stiletto-strap` -> `stiletto`; `flop-skinny` -> `flop`) so
/// same-family shoes sit together.
fn shape_of(m: &Model) -> Option<String> {
    let (_, cut) = m.base.as_deref()?.split_once('.')?;
    if m.category == "Shoes" {
        for fam in ["boot", "stiletto", "sandal", "flop"] {
            if cut == fam || cut.starts_with(&format!("{fam}-")) {
                return Some(fam.to_string());
            }
        }
    }
    Some(cut.to_string())
}

pub fn build(catalog: &Catalog) -> Vec<Model> {
    let bases = catalog.bases();
    let items = catalog.search(None, None, "");
    // hairstyles are named for the style, the colour is the variation (owner 12-10: "named after the style, not the
    // color. Group them by their meshes"): "Lilac-Brown 90s Beachy Waves" is "90s Beachy Waves" in Lilac-Brown
    let shown_name = |i: &cac_core::Item| if i.name.is_empty() { format!("Item {:08X}", i.id) } else { style_split(&i.category, &i.name).0 };
    // the base row of an item. A numbered Menyoo name ("Brown Boots #06") joins only on game mesh evidence (the exact
    // parent record and cut): its name rows say nothing, but its mesh is as real as any (owner, 2026-12-10: "group them
    // by exact meshes")
    let row_of = |i: &cac_core::Item| {
        if i.category == "Grills" {
            return None;
        }
        bases.get(i.id).filter(|r| !is_numbered_name(&i.name) || r.evidence != BaseEvidence::Name)
    };
    // pass 1: the bases each name group's mesh rows point at (in first-seen order)
    let mut mesh_of: HashMap<Node, Vec<String>> = HashMap::new();
    for it in &items {
        if let Some(r) = row_of(it).filter(|r| r.evidence == BaseEvidence::Mesh) {
            let key = Node::Name(it.category.clone(), shown_name(it), gender_key(it.gender));
            let gk = base_group_key(&it.category, &r.base);
            let list = mesh_of.entry(key).or_default();
            if !list.iter().any(|x| x == gk) {
                list.push(gk.to_string());
            }
        }
    }
    // pass 2: each item's card. A name group whose mesh rows agree on one base joins it whole; when they disagree only
    // the items with a row move (nothing chains from one base to another).
    let mut index: HashMap<Node, usize> = HashMap::new();
    let mut out: Vec<Model> = Vec::new();
    let mut names: Vec<Vec<String>> = Vec::new();
    let mut all_names: Vec<Vec<String>> = Vec::new();
    for it in &items {
        let g = gender_key(it.gender);
        let name = shown_name(it);
        let name_node = Node::Name(it.category.clone(), name.clone(), g);
        let row = row_of(it);
        let node = match row.map(|r| r.evidence) {
            Some(BaseEvidence::Split) => Node::Base(it.category.clone(), base_group_key(&it.category, &row.unwrap().base).to_string(), g),
            Some(BaseEvidence::Mesh) if mesh_of.get(&name_node).is_some_and(|l| l.len() > 1) => {
                Node::Base(it.category.clone(), base_group_key(&it.category, &row.unwrap().base).to_string(), g)
            }
            _ => match mesh_of.get(&name_node) {
                Some(l) if l.len() == 1 => Node::Base(it.category.clone(), l[0].clone(), g),
                _ => name_node,
            },
        };
        let base = match &node {
            Node::Base(_, b, _) => Some(row.map_or_else(|| b.clone(), |r| r.base.clone())),
            Node::Name(..) => None,
        };
        let i = *index.entry(node).or_insert_with(|| {
            out.push(Model {
                name: name.clone(),
                category: it.category.clone(),
                gender: it.gender,
                items: vec![],
                variants: vec![],
                kinds: vec![],
                hay: vec![],
                base,
                unnamed: true,
                note: None,
                group: None,
            });
            names.push(vec![]);
            all_names.push(vec![]);
            out.len() - 1
        });
        let m = &mut out[i];
        if let (Some(existing), Some(r)) = (&m.base, row) {
            if !existing.contains('.') && r.base.contains('.') {
                m.base = Some(r.base.clone());
            }
        }
        m.items.push(it.id);
        m.variants.push(it.variant.clone().filter(|v| !v.is_empty()).or_else(|| style_split(&it.category, &it.name).1).unwrap_or_default());
        m.kinds.push(row.and_then(|r| r.kind));
        m.hay.push(format!("{} {} {}", name, it.category, it.variant.as_deref().unwrap_or("")).to_lowercase());
        m.unnamed &= it.name.is_empty();
        all_names[i].push(name.clone());
        names[i].push(name);
    }
    // cards of numbered Menyoo names only, with the same noun, are one garment (owner 2026-12-10: "Casual Tank Top 01,
    // 02, 08 ... 16 are all the same item with no apparent difference"): merged across meshes, first card keeps its place
    // Colour-led names join them the same way, when no mesh row grouped them (owner 2026-12-10: underwear "named after
    // colors" stood beside the card that has those colours): "Red Lace Underwear" and "Khaki Lace Underwear" are one
    // "Lace Underwear" card with Red and Khaki
    let mut by_noun: HashMap<(String, String, u8), usize> = HashMap::new();
    let mut gone = vec![false; out.len()];
    for i in 0..out.len() {
        if out[i].base.is_some() && !names[i].iter().all(|n| is_numbered_name(n)) {
            continue;
        }
        let Some(noun) = noun_of(&names[i][0]) else { continue };
        if !names[i].iter().all(|n| noun_of(n).is_some_and(|k| k.eq_ignore_ascii_case(&noun))) {
            continue;
        }
        // never merge items with different base meshes across any category (owner 12-12: hairstyles, masks, shoes, and
        // clothing were improperly grouped across different meshes), and never merge generic numbered placeholder names
        // ("Hairstyle #27", "Shoes #25", "Mask #23") that lack mesh evidence
        let all_numbered = names[i].iter().all(|n| is_numbered_name(n));
        let mesh_key = match &out[i].base {
            Some(b) => base_group_key(&out[i].category, b),
            None if all_numbered => continue,
            None if out[i].category == "Shoes" && is_generic_shoe_noun(&noun) => continue,
            None => "",
        };
        let key = (format!("{}|{}", out[i].category, mesh_key), noun.to_ascii_lowercase(), gender_key(out[i].gender));
        match by_noun.get(&key) {
            None => {
                by_noun.insert(key, i);
            }
            Some(&j) => {
                let m = std::mem::take(&mut out[i].items);
                out[j].items.extend(m);
                let v = std::mem::take(&mut out[i].variants);
                out[j].variants.extend(v);
                let k = std::mem::take(&mut out[i].kinds);
                out[j].kinds.extend(k);
                let h = std::mem::take(&mut out[i].hay);
                out[j].hay.extend(h);
                out[j].base = None;
                let n = std::mem::take(&mut names[i]);
                names[j].extend(n);
                let a = std::mem::take(&mut all_names[i]);
                all_names[j].extend(a);
                gone[i] = true;
            }
        }
    }
    let keep: Vec<bool> = gone.iter().map(|g| !g).collect();
    let mut it_keep = keep.iter();
    out.retain(|_| *it_keep.next().unwrap());
    let mut it_keep = keep.iter();
    names.retain(|_| *it_keep.next().unwrap());
    let mut it_keep = keep.iter();
    all_names.retain(|_| *it_keep.next().unwrap());
    // a card of several names takes the most common one (the first seen on a tie); the other names go into the labels
    for (m, ns) in out.iter_mut().zip(names) {
        if ns.iter().all(|n| *n == ns[0]) {
            continue;
        }
        // a real name beats a placeholder name (Menyoo #NN, or bare colour-led generic shoe) whatever the counts
        let any_real = ns.iter().any(|n| !is_placeholder_name(&m.category, n));
        let mut best = (0usize, 0usize);
        for (k, n) in ns.iter().enumerate() {
            if any_real && is_placeholder_name(&m.category, n) {
                continue;
            }
            let c = ns.iter().filter(|x| *x == n).count();
            if c > best.0 {
                best = (c, k);
            }
        }
        m.name = ns[best.1].clone();
        for (v, n) in m.variants.iter_mut().zip(&ns) {
            if *n != m.name {
                *v = if v.is_empty() { n.clone() } else { format!("{v}, {n}") };
            }
        }
    }
    // a card that took colour-led names is called by their garment, each of those variations by its colour
    for (m, ns) in out.iter_mut().zip(&all_names) {
        if ns.len() < 2 || !ns.iter().any(|n| colour_led(n).is_some()) {
            continue;
        }
        let Some(noun) = noun_of(&ns[0]) else { continue };
        if !ns.iter().all(|n| noun_of(n).is_some_and(|k| k.eq_ignore_ascii_case(&noun))) {
            continue;
        }
        m.name = noun;
        for (v, n) in m.variants.iter_mut().zip(ns) {
            if let Some((colour, _)) = colour_led(n) {
                *v = colour;
            }
        }
    }
    // Menyoo numbered names are placeholders ("Black Boots #16"): inside a card their label is the colour word and
    // number ("Black 16"); a card of numbered names only is called by its noun and a running number per category
    // ("Boots 3"), so the grid reads like the wardrobe instead of a list of ids
    let mut unnumbered: HashMap<u32, String> = HashMap::new();
    for (m, ns) in out.iter_mut().zip(&all_names) {
        // the noun the card is known by: its first numbered name's, unless it has a real name
        let card_noun = split_numbered(&m.name).map(|(_, noun, _)| noun).or_else(|| ns.iter().any(|x| noun_of(x).is_some_and(|k| k == m.name)).then(|| m.name.clone()));
        for (v, n) in m.variants.iter_mut().zip(ns) {
            if let Some((colour, noun, num)) = split_numbered(n) {
                // a numbered piece whose noun differs from the card's says so ("Work Boots 03" on a tactical card)
                let head = match &card_noun {
                    // a real-named card: the colour, or the noun when there is no colour ("Boots 56")
                    None if colour.is_empty() => noun,
                    None => colour,
                    Some(c) if *c == noun => colour,
                    Some(_) if colour.is_empty() => noun,
                    Some(_) => format!("{colour} {noun}"),
                };
                let label = if head.is_empty() { format!("#{num}") } else { format!("{head} {num}") };
                // a numbered label the name pass turned into "<variant>, <name>" or "<name>": replace it whole
                if v.is_empty() || v == n || v.ends_with(&format!(", {n}")) {
                    *v = label;
                }
            }
        }
        // a single numbered piece keeps its own name and number (nothing to group, and the number stays findable)
        if ns.len() == 1 {
            if split_numbered(&ns[0]).is_some() {
                m.variants[0] = String::new();
            }
            continue;
        }
        if ns.iter().all(|n| split_numbered(n).is_some()) {
            if let Some((_, noun, _)) = split_numbered(&ns[0]) {
                unnumbered.insert(m.items[0], noun);
            }
        } else if m.category == "Shoes" && ns.iter().all(|n| is_placeholder_name(&m.category, n)) {
            if let Some(noun) = noun_of(&ns[0]) {
                unnumbered.insert(m.items[0], noun);
            }
        }
    }
    // colours first, then patterns (each in catalog order): the card's chips and the variation strip show the two
    // kinds as two runs, and the pad walks them in the same order
    for m in &mut out {
        let pattern: Vec<bool> = (0..m.items.len()).map(|i| is_pattern_variation(&m.variants[i], m.kinds[i], i)).collect();
        if pattern.windows(2).all(|w| w[0] <= w[1]) {
            continue;
        }
        let mut order: Vec<usize> = (0..m.items.len()).collect();
        order.sort_by_key(|&i| pattern[i]);
        m.items = order.iter().map(|&i| m.items[i]).collect();
        m.variants = order.iter().map(|&i| m.variants[i].clone()).collect();
        m.kinds = order.iter().map(|&i| m.kinds[i]).collect();
        m.hay = order.iter().map(|&i| m.hay[i].clone()).collect();
    }
    // like the title's wardrobe, cards of one shape sit together inside a category (boots with boots, slides with
    // slides): the shape is the mesh cut key after the parent record ("c764970d.boot"). Otherwise catalog order;
    // cards with no mesh keep their order after the shaped ones
    let first_cat: HashMap<String, usize> = out.iter().enumerate().rev().map(|(i, m)| (m.category.clone(), i)).collect();
    let mut shape_rank: HashMap<(String, String), usize> = HashMap::new();
    for (i, m) in out.iter().enumerate() {
        if let Some(c) = shape_of(m) {
            shape_rank.entry((m.category.clone(), c)).or_insert(i);
        }
    }
    let keys: Vec<(usize, usize, usize)> = out
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let k = shape_of(m).and_then(|c| shape_rank.get(&(m.category.clone(), c)).copied());
            (first_cat[&m.category], k.unwrap_or(usize::MAX), i)
        })
        .collect();
    let mut order: Vec<usize> = (0..out.len()).collect();
    order.sort_by_key(|&i| keys[i]);
    let mut slots: Vec<Option<Model>> = out.into_iter().map(Some).collect();
    let mut out: Vec<Model> = order.into_iter().map(|i| slots[i].take().unwrap()).collect();
    // numbered-only cards are named in grid order: noun and a running number per category and body
    let mut running: HashMap<(String, String, u8), usize> = HashMap::new();
    for m in &mut out {
        if let Some(noun) = m.items.iter().find_map(|id| unnumbered.get(id)) {
            let k = running.entry((m.category.clone(), noun.clone(), gender_key(m.gender))).or_insert(0);
            *k += 1;
            m.name = format!("{noun} {k}");
        }
    }
    // colour variations in palette order (owner 12-10: "anything with color swatches should be palette coded when
    // possible"): known colours by neutral/hue then lightness, unknown labels and patterns keep their order after them
    for m in &mut out {
        one_per_style(m);
        palette_order(m);
    }
    // owner 12-10 run 12: colours are their own category again (folding every dye into every style made 320+
    // variations per card and the strips stopped opening); live recolour is the colour editor
    // owner 12-14: the 200 Menyoo "Duffel Bag #NNN" items have drawable_mesh=0 and slot 0x9ee0c21a (prop/phone skins)
    // in packs.rpf PSIN; neither Lucia nor Jason draws them. Never hide or remove: label unavailable on this body.
    for m in &mut out {
        if m.category == "Bags" && m.name.starts_with("Duffel Bag") && m.note.is_none() {
            m.note = Some("Unavailable on this body (prop/phone skin)".into());
        }
    }
    tattoo_groups(catalog, &mut out);
    out
}

/// Tattoo cards stand under the title's place they take (Modmee ui1.inc su_wd_cards: one place holds one tattoo; owner
/// 12-11: "if we can't stack them we should group them"): the place's own name (`cac_core::tattoo_places`, 83 of 109
/// named) as the card's group, ranked by name; a place with no name, or none known, is not grouped. The place name is
/// also searchable ("chest left").
pub fn tattoo_groups(catalog: &Catalog, models: &mut [Model]) {
    let mut named: Vec<&str> = cac_core::tattoo_places::PLACES.iter().map(|p| p.1).collect();
    named.sort_unstable();
    for m in models.iter_mut().filter(|m| area_of(&m.category) == Area::Tattoos) {
        let place = m.items.iter().find_map(|i| catalog.tattoo_place(*i));
        if let Some(n) = place.and_then(cac_core::tattoo_places::name) {
            let rank = named.binary_search(&n).map_or(u32::MAX, |r| r as u32);
            m.group = Some((rank, n.to_string()));
            let low = n.to_lowercase().replace(',', "");
            for h in &mut m.hay {
                h.push(' ');
                h.push_str(&low);
            }
        }
    }
}

/// The None and Default cards (Modmee ui2, cac_core::wardrobe_reset) of every chip of `models`: one pair per chip that
/// a category names on its own (not "Other", the outfits or the add-on tab), the None card only where a body can go
/// without the kind. `who` names the Default card's owner ("Lucia"), `default_known`: the title's default outfit is
/// known (else Default is the character's own). Cards whose id the catalog uses are left out.
pub fn reset_cards(models: &[Model], catalog: &Catalog, who: &str, default_known: bool) -> Vec<Model> {
    use cac_core::wardrobe_reset::{card_id, card_line, none_allowed, Card};
    let mut chips: Vec<(String, String)> = Vec::new();
    for m in models {
        if m.note.is_some() || is_outfit_category(&m.category) || area_of(&m.category) == Area::Addon {
            continue;
        }
        let chip = chip_of(&m.category, &m.name);
        if chip == OTHER_CHIP || chips.iter().any(|(c, _)| *c == chip) {
            continue;
        }
        // the card files under the same chip with its own name ("None" is no bikini: leggings' chip)
        if [Card::Random, Card::None, Card::Default].iter().all(|c| chip_of(&m.category, c.title()) == chip) {
            chips.push((chip, m.category.clone()));
        }
    }
    let mut out = Vec::new();
    for (k, (chip, category)) in chips.iter().enumerate() {
        for card in [Card::Random, Card::None, Card::Default] {
            if card == Card::None && !none_allowed(chip) {
                continue;
            }
            let Some(id) = card_id(k, card).filter(|id| catalog.get(*id).is_none()) else { continue };
            let kind = if category.ends_with(" Tattoos") { category.as_str() } else { chip.as_str() };
            let line = card_line(card, kind, who, default_known);
            out.push(Model {
                name: card.title().to_string(),
                category: category.clone(),
                gender: Gender::Any,
                items: vec![id],
                variants: vec![String::new()],
                kinds: vec![None],
                hay: vec![format!("{} {}", card.title(), line).to_lowercase()],
                base: None,
                unnamed: false,
                note: Some(line),
                group: None,
            });
        }
    }
    out
}

/// Whether a card is a Random / None / Default card.
pub fn is_reset_card(m: &Model) -> bool {
    m.items.first().is_some_and(|i| cac_core::wardrobe_reset::is_card(*i))
}


impl Model {
    /// How many of the variations (the first ones, see `build`) are solid colours; the rest are patterns.
    pub fn solid_count(&self) -> usize {
        (0..self.items.len()).take_while(|&i| !is_pattern_variation(&self.variants[i], self.kinds[i], i)).count()
    }
}

/// Whether a variation is listed among the patterns (strip section, order, count): a pattern swatch, except a
/// two-tone split, which is a combination of colours and counts with them (as `variation_summary` says).
pub fn is_pattern_variation(label: &str, kind: Option<VariantKind>, index: usize) -> bool {
    matches!(swatch_of(label, kind, index), Swatch::Pattern(p, ..) if p != Pattern::TwoTone)
}

// Item imagery (a card picture and a swatch per exact item id) lives in `crate::thumbs::Atlas`, loaded beside the
// DLL and handed to `App::set_thumbs`; without it the card draws its category glyph and the procedural chips below.

// ---- variation chips

/// A procedural placeholder pattern (never a photo): what a pattern chip draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pattern {
    Stripes,
    Check,
    Camo,
    /// Leopard, cheetah, cow: spots and rosettes.
    Spots,
    /// Tiger, zebra: bold broken stripes.
    TigerStripes,
    /// Snake, crocodile: scales.
    Scales,
    /// Floral prints: a flower.
    Floral,
    /// Paisley: teardrops.
    Paisley,
    /// Flames: tongues of flame.
    Flames,
    /// Polka dots and ditsy prints: small dots.
    Dots,
    /// Graphic, logo and other prints: a star motif.
    Print,
    /// Two colours ("Black & White"): a split chip.
    TwoTone,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Swatch {
    Solid(Color),
    Pattern(Pattern, Color, Color),
    /// No colour or pattern word: a neutral chip with these initials (never a made-up colour).
    Unknown(String),
}

impl Swatch {
    pub fn is_pattern(&self) -> bool {
        matches!(self, Swatch::Pattern(..))
    }
}

const COLOURS: [(&str, u32); 82] = [
    ("black", 0x1B1B1E),
    ("white", 0xEDEDED),
    ("ivory", 0xEFE9DA),
    ("cream", 0xEFE4C8),
    ("bone", 0xE3DAC5),
    ("grey", 0x8B8E94),
    ("gray", 0x8B8E94),
    ("charcoal", 0x3A3D42),
    ("anthracite", 0x3A3D42),
    ("graphite", 0x45484E),
    ("slate", 0x5A6470),
    ("steel", 0x7D8691),
    ("silver", 0xB8BCC4),
    ("gold", 0xC9A24A),
    ("golden", 0xC9A24A),
    ("yellow", 0xE3C84A),
    ("mustard", 0xC9A227),
    ("lemon", 0xEDE06A),
    ("orange", 0xE08A3C),
    ("coral", 0xE9765E),
    ("peach", 0xF2B38F),
    ("salmon", 0xE8907A),
    ("red", 0xC8423F),
    ("crimson", 0xA3222F),
    ("scarlet", 0xC8302A),
    ("cherry", 0xB0243A),
    ("burgundy", 0x7A2434),
    ("maroon", 0x7A2434),
    ("wine", 0x6E1F2E),
    ("oxblood", 0x5E1C22),
    ("pink", 0xE08AA8),
    ("rose", 0xD88A9A),
    ("blush", 0xE7B3B5),
    ("fuchsia", 0xC8378F),
    ("magenta", 0xB83A9A),
    ("purple", 0x7B4FA8),
    ("violet", 0x7B4FA8),
    ("lavender", 0xA895C9),
    ("lilac", 0xB9A2D0),
    ("plum", 0x6A3A5E),
    ("mauve", 0x9E7A8E),
    ("navy", 0x23325C),
    ("blue", 0x3E6FC4),
    ("indigo", 0x34407A),
    ("cobalt", 0x2F55B0),
    ("denim", 0x39578A),
    ("bleach", 0xA9BCD0),
    ("cyan", 0x45B8C8),
    ("turquoise", 0x3DB5AE),
    ("aquamarine", 0x5FC9B5),
    ("aqua", 0x5FC9C5),
    ("teal", 0x2F9A97),
    ("mint", 0x9AD6B4),
    ("green", 0x4FA35D),
    ("emerald", 0x2E8B57),
    ("lime", 0x9BC34A),
    ("olive", 0x6B7237),
    ("sage", 0x9AA884),
    ("forest", 0x2F5D3A),
    ("khaki", 0xA89B6A),
    ("brown", 0x7A5232),
    ("chocolate", 0x4E3427),
    ("coffee", 0x5A3E2B),
    ("caramel", 0xB07A43),
    ("camel", 0xC19A6B),
    ("tan", 0xC2A27A),
    ("beige", 0xD6C4A4),
    ("sand", 0xC8B48E),
    ("sandstone", 0xC2A57E),
    ("almond", 0xD8C3A0),
    ("taupe", 0x8B7D6B),
    ("stone", 0x9A9488),
    ("earthy", 0x7A6A4A),
    ("rust", 0xA3502A),
    ("copper", 0xB87333),
    ("bronze", 0x8C6A3A),
    ("blonde", 0xD9BE82),
    ("ginger", 0xB5532F),
    ("auburn", 0x8A3E24),
    ("platinum", 0xE3E1DA),
    ("chrome", 0xC4C8CE),
    ("pearl", 0xE8E4DA),
];

const LIGHTER: [&str; 6] = ["light", "pale", "baby", "pastel", "soft", "faded"];
const DARKER: [&str; 4] = ["dark", "deep", "midnight", "rich"];

/// The alphanumeric words of an already lower-cased text, borrowed from it.
fn words(lower: &str) -> Vec<&str> {
    lower.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect()
}

fn mix_all(cs: &[Color]) -> Color {
    let n = cs.len() as u32;
    let sum = |f: fn(&Color) -> u8| (cs.iter().map(|c| f(c) as u32).sum::<u32>() / n) as u8;
    Color { r: sum(|c| c.r), g: sum(|c| c.g), b: sum(|c| c.b), a: 255 }
}

/// The colour named by the colour words of a phrase ("Midnight Blue", "Earthy Green"), with light / dark modifiers;
/// `None` when it names no colour.
pub fn colour_word(phrase: &str) -> Option<Color> {
    let lower = phrase.to_lowercase();
    let ws = words(&lower);
    let found: Vec<Color> = ws.iter().filter_map(|w| COLOURS.iter().find(|(k, _)| k == w).map(|(_, h)| Color::rgb(*h))).collect();
    if found.is_empty() {
        return None;
    }
    let mut c = mix_all(&found);
    if ws.iter().any(|w| LIGHTER.contains(w)) {
        c = c.mix(Color::rgb(0xFFFFFF), 0.35);
    }
    if ws.iter().any(|w| DARKER.contains(w)) {
        c = c.mix(Color::rgb(0x000000), 0.35);
    }
    Some(c)
}

/// A colour for a colour word in a variant label ("Bright Green" -> green); unknown labels get a quiet
/// grey-blue derived from the text, so two different labels stay distinguishable. (Used for the hair colour tiles;
/// the variation chips use `swatch_of`, which never invents a colour.)
pub fn colour_of(label: &str) -> Color {
    if let Some(c) = colour_word(label) {
        return c;
    }
    let l = label.to_lowercase();
    let mut h: u32 = 2166136261;
    for b in l.bytes() {
        h = (h ^ b as u32).wrapping_mul(16777619);
    }
    let tone = [0x6C7A8C, 0x7C6C8C, 0x6C8C80, 0x8C7C6C, 0x8C6C74, 0x6C7C8C];
    Color::rgb(tone[(h % 6) as usize])
}

/// The pattern a label names, if any (word based; checked in this order, so "Tiger Camo" is camo and "Leopard Print"
/// is spots, not a generic print).
pub fn pattern_word(label: &str) -> Option<Pattern> {
    let lower = label.to_lowercase();
    let ws = words(&lower);
    let has = |keys: &[&str]| ws.iter().any(|w| keys.iter().any(|k| if k.len() <= 4 { w == k } else { w.contains(k) }));
    if has(&["camo", "camouflage"]) {
        Some(Pattern::Camo)
    } else if has(&["plaid", "check", "checks", "checked", "checkered", "checkerboard", "tartan", "gingham", "houndstooth", "argyle", "buffalo"]) {
        Some(Pattern::Check)
    } else if has(&["stripe", "striped", "stripy", "pinstripe", "banded"]) {
        Some(Pattern::Stripes)
    } else if has(&["leopard", "cheetah", "jaguar", "ocelot", "cow", "dalmatian", "giraffe", "spotted"]) {
        Some(Pattern::Spots)
    } else if has(&["tiger", "tigers", "zebra"]) {
        Some(Pattern::TigerStripes)
    } else if has(&["snake", "snakeskin", "python", "croc", "crocodile", "alligator", "lizard", "reptile"]) {
        Some(Pattern::Scales)
    } else if has(&["floral", "flower", "flowers", "hibiscus", "blossom"]) {
        Some(Pattern::Floral)
    } else if has(&["paisley"]) {
        Some(Pattern::Paisley)
    } else if has(&["flame", "flames", "fire"]) {
        Some(Pattern::Flames)
    } else if has(&["polka", "dot", "dots", "dotted", "ditsy", "spot", "spots"]) {
        Some(Pattern::Dots)
    } else if has(&[
        "print", "printed", "prints", "graphic", "floral", "flower", "flowers", "paisley", "flame", "flames", "logo", "ditsy", "tiedye",
        "dye", "crochet", "embroidered", "sequin", "sequined", "polka", "dot", "dots", "dotted", "star", "stars", "tropical", "hawaiian",
        "aztec", "tribal", "abstract", "splatter", "pattern", "patterned", "emblem", "monogram",
    ]) {
        Some(Pattern::Print)
    } else {
        None
    }
}

fn default_colours(p: Pattern, label: &str) -> (Color, Color) {
    let l = label.to_lowercase();
    match p {
        Pattern::Camo => (Color::rgb(0x6B7237), Color::rgb(0x4A3B2A)),
        Pattern::Spots if l.contains("cow") || l.contains("dalmatian") => (Color::rgb(0xEDEDED), Color::rgb(0x1B1B1E)),
        Pattern::Spots => (Color::rgb(0xC9A066), Color::rgb(0x3A2A1C)),
        Pattern::TigerStripes if l.contains("zebra") => (Color::rgb(0xEDEDED), Color::rgb(0x1B1B1E)),
        Pattern::TigerStripes => (Color::rgb(0xD9822B), Color::rgb(0x1B1B1E)),
        Pattern::Scales => (Color::rgb(0x8A8C6E), Color::rgb(0x3E4033)),
        Pattern::Flames => (Color::rgb(0x1B1B1E), Color::rgb(0xE0702C)),
        _ => (Color::rgb(0x5A6470), Color::rgb(0xC9CED6)),
    }
}

/// Initials for a neutral chip: the first letters of the first two words, or the variation's number when unlabelled.
pub fn initials(label: &str, index: usize) -> String {
    let s: String = label.split(|c: char| !c.is_alphanumeric()).filter_map(|w| w.chars().next()).take(2).flat_map(|c| c.to_uppercase()).collect();
    if s.is_empty() {
        (index + 1).to_string()
    } else {
        s
    }
}

/// What the chip for a variation shows. `kind` (from the base table) overrides guessing from the label: a solid is never
/// drawn as a pattern and a pattern never as a solid. Unknown labels get a neutral chip with initials.
/// A chip with the title's own swatch colour for the item (`thumbs::Atlas::colour`, from `catalog-assets.tsv`): a solid
/// or a label that names no colour becomes that colour; a pattern keeps its procedural drawing with the title colour as
/// its ground (the second colour stays unless it is too close to the ground, then it contrasts with it).
pub fn with_game_colour(sw: Swatch, game: Color) -> Swatch {
    match sw {
        Swatch::Solid(_) | Swatch::Unknown(_) => Swatch::Solid(game),
        Swatch::Pattern(p, _, b) => {
            let d = (game.r as i32 - b.r as i32).abs() + (game.g as i32 - b.g as i32).abs() + (game.b as i32 - b.b as i32).abs();
            Swatch::Pattern(p, game, if d < 90 { contrast(game) } else { b })
        }
    }
}

/// Words of a variation's name part that say nothing about a print: garment nouns and plain-edition words.
const PLAIN_NAME_WORDS: [&str; 44] = [
    "tank", "top", "tee", "t-shirt", "shirt", "tshirt", "crop", "neck", "scoop", "crew", "v-neck", "henley", "basic", "plain", "classic",
    "sleeveless", "long", "short", "sleeve", "cami", "camisole", "blouse", "vest", "the", "jacket", "coat", "hoodie", "sweater",
    "sweatshirt", "pants", "jeans", "trousers", "shorts", "skirt", "dress", "boots", "shoes", "sneakers", "hat", "cap", "beanie",
    "leather", "denim", "suede",
];

/// "Bright Green, 247 Big Chug Tank": a colour, then the name of a graphic. True when the part after the comma names
/// something besides garment words and colours (owner 2026-12-10: graphic tanks were listed among the colours).
fn names_a_graphic(label: &str) -> bool {
    let Some((_, rest)) = label.split_once(',') else { return false };
    let words: Vec<String> = rest
        .split(|c: char| c.is_whitespace() || c == '&' || c == '/')
        .filter(|w| !w.is_empty() && !w.starts_with('#'))
        .map(str::to_ascii_lowercase)
        .filter(|w| !PLAIN_NAME_WORDS.contains(&w.as_str()) && colour_word(w).is_none())
        .collect();
    // one style word ("Biker Jacket") is another cut's name; a graphic has a title ("247 Big Chug", "Island Dreams")
    // or says it is one
    words.len() >= 2 || words.iter().any(|w| matches!(w.as_str(), "graphic" | "logo" | "emblem" | "print" | "printed"))
}

/// `swatch_of` answers by label and kind alone (the index only names an unlabelled chip), and the menu asks for the
/// same few thousand labels on every frame: the answers are kept, per kind, and dropped wholesale past `SWATCH_MEMO_MAX`.
const SWATCH_MEMO_MAX: usize = 8192;
type SwatchMemo = [std::collections::HashMap<String, Swatch>; 3];
thread_local! {
    static SWATCHES: std::cell::RefCell<SwatchMemo> = std::cell::RefCell::new(Default::default());
}

pub fn swatch_of(label: &str, kind: Option<VariantKind>, index: usize) -> Swatch {
    let slot = match kind {
        None => 0,
        Some(VariantKind::Solid) => 1,
        Some(VariantKind::Pattern) => 2,
    };
    let hit = SWATCHES.with(|m| m.borrow()[slot].get(label).cloned());
    match hit {
        // the neutral chip's initials name the index of an unlabelled variation
        Some(Swatch::Unknown(_)) => Swatch::Unknown(initials(label, index)),
        Some(sw) => sw,
        None => {
            let sw = swatch_uncached(label, kind, index);
            SWATCHES.with(|m| {
                let mut m = m.borrow_mut();
                if m.iter().map(|t| t.len()).sum::<usize>() >= SWATCH_MEMO_MAX {
                    m.iter_mut().for_each(|t| t.clear());
                }
                m[slot].insert(label.to_string(), sw.clone());
            });
            sw
        }
    }
}

fn swatch_uncached(label: &str, kind: Option<VariantKind>, index: usize) -> Swatch {
    if kind != Some(VariantKind::Solid) && names_a_graphic(label) && pattern_word(label).is_none() {
        let c = label.split_once(',').and_then(|(c, _)| colour_word(c));
        return match c {
            Some(c) => Swatch::Pattern(Pattern::Print, c, contrast(c)),
            None => Swatch::Pattern(Pattern::Print, Color::rgb(0x5A6470), Color::rgb(0xC9CED6)),
        };
    }
    // two colours joined by "&" or "/" (both sides naming a colour) are a two-tone split
    let parts: Vec<&str> = label.split(['&', '/']).map(str::trim).filter(|p| !p.is_empty()).collect();
    let part_colours: Vec<Option<Color>> = parts.iter().map(|p| colour_word(p)).collect();
    let first = part_colours.iter().flatten().next().copied();
    let second = part_colours.iter().flatten().nth(1).copied();
    let pattern = pattern_word(label);
    match (kind, pattern) {
        (Some(VariantKind::Solid), _) => return first.map_or_else(|| Swatch::Unknown(initials(label, index)), Swatch::Solid),
        (_, Some(p)) => {
            let (d1, d2) = default_colours(p, label);
            let c1 = first.unwrap_or(d1);
            let c2 = second.unwrap_or(if first.is_some() && second.is_none() && !matches!(p, Pattern::Camo | Pattern::Spots | Pattern::TigerStripes | Pattern::Scales) {
                contrast(c1)
            } else {
                d2
            });
            return Swatch::Pattern(p, c1, c2);
        }
        _ => {}
    }
    if let (Some(a), Some(b)) = (first, second) {
        if parts.len() >= 2 && part_colours.iter().filter(|c| c.is_some()).count() >= 2 {
            return Swatch::Pattern(Pattern::TwoTone, a, b);
        }
    }
    match (kind, first) {
        (Some(VariantKind::Pattern), Some(c)) => Swatch::Pattern(Pattern::Print, c, contrast(c)),
        (Some(VariantKind::Pattern), None) => Swatch::Pattern(Pattern::Print, Color::rgb(0x5A6470), Color::rgb(0xC9CED6)),
        (_, Some(c)) => Swatch::Solid(c),
        (_, None) => Swatch::Unknown(initials(label, index)),
    }
}

/// A second colour that reads against `c` (lighter for dark colours, darker for light ones).
fn contrast(c: Color) -> Color {
    let lum = 0.299 * c.r as f32 + 0.587 * c.g as f32 + 0.114 * c.b as f32;
    if lum < 110.0 {
        c.mix(Color::rgb(0xFFFFFF), 0.6)
    } else {
        c.mix(Color::rgb(0x000000), 0.55)
    }
}

/// The variation count of a card in words: "12 colours", "3 patterns", "4 colours, 2 patterns", "5 styles" (labels that
/// name neither), "7 variations" (a mix with such labels); empty for a single variation.
pub fn variation_summary(m: &Model) -> String {
    let n = m.items.len();
    if n < 2 {
        return String::new();
    }
    let (mut solid, mut pattern, mut other) = (0, 0, 0);
    for (v, label) in m.variants.iter().enumerate() {
        match swatch_of(label, m.kinds[v], v) {
            Swatch::Solid(_) => solid += 1,
            Swatch::Pattern(Pattern::TwoTone, ..) => solid += 1,
            Swatch::Pattern(..) => pattern += 1,
            Swatch::Unknown(_) => other += 1,
        }
    }
    let word = |k: usize, one: &str, many: &str| format!("{k} {}", if k == 1 { one } else { many });
    match (solid, pattern, other) {
        (s, 0, 0) => word(s, "colour", "colours"),
        (0, p, 0) => word(p, "pattern", "patterns"),
        (s, p, 0) => format!("{}, {}", word(s, "colour", "colours"), word(p, "pattern", "patterns")),
        (0, 0, o) => word(o, "style", "styles"),
        _ => word(n, "variation", "variations"),
    }
}

/// The palette a hair or brow colour belongs to, by its name, and where in it: (family, darkness 0..9, name). Families:
/// black, browns, reds and coppers, blondes, greys and whites, then fantasy colours (pink, purple, blue, green), then
/// two-tone (ombre, balayage, highlights, tips). Unmatched names sort last.
pub fn palette_key(name: &str) -> (u8, u8, String) {
    let n = name.to_lowercase();
    let has = |w: &[&str]| w.iter().any(|x| n.contains(x));
    let family = if has(&["ombr", "balayage", "highlight", "tips", "two-tone", "split", "&", "-blonde", "streak"]) && has(&["-", "&", "ombr", "balayage", "highlight", "tips", "streak"]) && !has(&["jet black"]) {
        9
    } else if has(&["pink", "rose", "magenta", "fuchsia"]) {
        5
    } else if has(&["purple", "violet", "lilac", "lavender", "plum"]) {
        6
    } else if has(&["blue", "teal", "turquoise", "aqua", "navy"]) {
        7
    } else if has(&["green", "mint", "emerald", "lime"]) {
        8
    } else if has(&["blonde", "blond", "golden", "honey", "sandy", "champagne", "butter", "strawberry"]) {
        3
    } else if has(&["grey", "gray", "silver", "white", "platinum", "salt"]) {
        4
    } else if has(&["red", "copper", "auburn", "ginger", "burgundy", "cherry", "mahogany", "rust"]) {
        2
    } else if has(&["brown", "brunette", "chestnut", "chocolate", "mocha", "caramel", "hazel", "espresso", "walnut", "chestnut"]) {
        1
    } else if has(&["black", "raven", "jet", "onyx"]) {
        0
    } else {
        10
    };
    let dark = if has(&["jet", "darkest", "black"]) {
        9
    } else if has(&["dark", "deep", "rich"]) {
        7
    } else if has(&["medium", "warm", "natural"]) {
        5
    } else if has(&["light", "pale", "pastel", "soft", "bright", "vivid", "intense"]) {
        2
    } else {
        4
    };
    (family, dark, n)
}

/// Where a variation label sits in palette order: neutrals (black to white) first, then hues around the wheel, each
/// light to dark; labels without a known colour after them, patterns last; ties keep catalog order.
fn palette_rank(label: &str, kind: Option<VariantKind>, idx: usize) -> (u8, u16, u16, usize) {
    if is_pattern_variation(label, kind, idx) {
        return (3, 0, 0, idx);
    }
    let Some(c) = colour_word(label) else { return (2, 0, 0, idx) };
    let (r, g, b) = (c.r as f32 / 255.0, c.g as f32 / 255.0, c.b as f32 / 255.0);
    let (mx, mn) = (r.max(g).max(b), r.min(g).min(b));
    let l = (mx + mn) / 2.0;
    let d = mx - mn;
    let sat = if d == 0.0 { 0.0 } else { d / (1.0 - (2.0 * l - 1.0).abs()).max(1e-3) };
    let lum = (l * 1000.0) as u16;
    if sat < 0.12 {
        return (0, 0, lum, idx);
    }
    let h = if mx == r { ((g - b) / d).rem_euclid(6.0) } else if mx == g { (b - r) / d + 2.0 } else { (r - g) / d + 4.0 } * 60.0;
    (1, (h / 15.0) as u16, 1000 - lum, idx)
}

fn palette_order(m: &mut Model) {
    if m.items.len() < 2 {
        return;
    }
    let mut order: Vec<usize> = (0..m.items.len()).collect();
    order.sort_by_key(|&i| {
        let prio = if matches!(m.items[i], 0xf253_ef95 | 0xc698_79c5) { 0u8 } else { 1u8 };
        (prio, palette_rank(&m.variants[i], m.kinds[i], i))
    });
    if order.iter().enumerate().all(|(a, &b)| a == b) {
        return;
    }
    m.items = order.iter().map(|&i| m.items[i]).collect();
    m.variants = order.iter().map(|&i| m.variants[i].clone()).collect();
    m.kinds = order.iter().map(|&i| m.kinds[i]).collect();
    m.hay = order.iter().map(|&i| m.hay[i].clone()).collect();
}

/// For hair categories: (style name, leading colour) of an item name, e.g. "Light Blonde Wavy Spikes" ->
/// ("Wavy Spikes", Some("Light Blonde")). Other categories, or a name that is only colour: unchanged, None.
pub fn style_split(category: &str, name: &str) -> (String, Option<String>) {
    if !matches!(category, "Hairstyles" | "Facial Hair") {
        return (name.to_string(), None);
    }
    const SHADES: [&str; 22] = [
        "light", "dark", "deep", "pale", "warm", "cool", "intense", "vivid", "soft", "bright", "golden", "ash", "strawberry",
        "rose", "platinum", "dirty", "honey", "jet", "natural", "faint", "pastel", "neon",
    ];
    let words: Vec<&str> = name.split_whitespace().collect();
    let mut n = 0;
    for w in &words {
        let lw = w.to_lowercase();
        let colourish = lw.split(['-', '/', '&']).filter(|p| !p.is_empty()).all(|p| SHADES.contains(&p) || colour_word(p).is_some());
        if colourish || lw == "&" || lw == "and" {
            n += 1;
        } else {
            break;
        }
    }
    if n == 0 || n >= words.len() {
        return (name.to_string(), None);
    }
    (words[n..].join(" "), Some(words[..n].join(" ")))
}

/// Hair colours are their own options (owner 12-10: "we really only need one style for each mesh unless it changes how
/// the colors are drawn or the hairstyle itself"): a hair card keeps one plain-colour item (the unlabelled one, else
/// the first) plus every variation that draws colour differently (ombre, highlights, tips, balayage, streaks, two-tone,
/// patterns). Different meshes (length, cut) are different cards already.
fn one_per_style(m: &mut Model) {
    if !matches!(m.category.as_str(), "Hairstyles" | "Facial Hair") || m.items.len() < 2 {
        return;
    }
    let drawn_differently = |i: usize| {
        let l = m.variants[i].to_lowercase();
        ["ombr", "highlight", "tips", "balayage", "streak", "two-tone", "split", "dip", "frost", "root", "fade"].iter().any(|w| l.contains(w))
            || l.contains('&')
            || m.kinds[i] == Some(VariantKind::Pattern)
    };
    let plain = (0..m.items.len()).find(|&i| m.variants[i].is_empty()).or_else(|| (0..m.items.len()).find(|&i| !drawn_differently(i)));
    // only labels that are a colour are colour copies; any other label (another name, a numbered Menyoo item) stays
    let keep: Vec<usize> = (0..m.items.len()).filter(|&i| Some(i) == plain || !is_colour_label(&m.variants[i]) || drawn_differently(i)).collect();
    if keep.len() == m.items.len() || keep.is_empty() {
        return;
    }
    m.items = keep.iter().map(|&i| m.items[i]).collect();
    m.variants = keep.iter().map(|&i| m.variants[i].clone()).collect();
    m.kinds = keep.iter().map(|&i| m.kinds[i]).collect();
    m.hay = keep.iter().map(|&i| m.hay[i].clone()).collect();
}

/// A label made only of colour words and shades ("Light Blonde", "Lilac-Brown"); empty is not.
pub fn is_colour_label(label: &str) -> bool {
    let words: Vec<&str> = label.split_whitespace().collect();
    !words.is_empty() && style_split("Hairstyles", &format!("{label} x")).1.is_some_and(|c| c.split_whitespace().count() == words.len())
}
