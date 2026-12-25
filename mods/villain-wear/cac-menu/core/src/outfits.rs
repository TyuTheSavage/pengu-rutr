//! The Outfits category (owner 12-10: "I'd also like an 'outfits' category, that has entire outfits in it"):
//! whole outfits for the edited body, research in findings/CR-outfits.md.
//!
//! Sources (CR section 1):
//! - A: the model's own looks ("kit list"), in the title's order, read live by the DLL with the title's own look routine
//!   and composer (method first shipped by the protagonist-swap mod, Sweet-Victory, GPL-3.0-or-later; Kerosene's
//!   "Look N" rows, ACDevkit, MIT). B (`_GET_KIT_ENTRIES_FOR_MODEL`) is the same list and is not read separately.
//! - C: the story (persistent character) outfit of Jason or Lucia, when the title has one stored (VISE natives, MIT).
//! D (situational outfits) is not enumerable and E (catalog "Outfits & Uniforms") stays a catalog category.
//!
//! An outfit is not a title item: like synthetic add-on presets it gets an id no catalog or metaped record uses
//! (`ID_BASE` .. `ID_END`, checked against both catalogs 12-10), which the takeover turns into the outfit's pieces
//! (`probe_logic::outfit_look` in the DLL). The id never reaches the title.
//!
//! Names: the title has no display names for looks (CR: none in the text files), so a card is "Outfit N" with N the
//! title's own 0-based order (protag-swap's "Outfit" row and Kerosene's "Look N" count the same way), and its subtitle
//! lists the top pieces by name.

use crate::catalog::Catalog;
use crate::models::{JASON_KEY, LUCIA_KEY};
use crate::outfit::DEFAULT_PACK;

/// The category (a chip of the Clothing tab) the outfit cards are listed under.
pub const CATEGORY: &str = "Outfits";
/// First and last id of the outfit range. Looks are `ID_BASE + index`, story outfits `ID_STORY + n`.
pub const ID_BASE: u32 = 0xfffd_0000;
pub const ID_STORY: u32 = 0xfffd_0800;
pub const ID_END: u32 = 0xfffd_0fff;
/// The card shown when no outfit can be listed ("Outfits not available", "Reading outfits"): never previewed or kept.
pub const PLACEHOLDER: u32 = ID_END;
/// Most looks read per model (protag-swap reads up to 128; its README counts 9 to 45 per character).
pub const MAX_LOOKS: usize = 128;
/// Most pieces one look holds as the title's composer reports it (protag-swap refuses more than 128).
pub const MAX_PIECES: usize = 128;
/// Most story outfits listed.
pub const MAX_STORY: usize = 4;

pub fn is_outfit(id: u32) -> bool {
    (ID_BASE..=ID_END).contains(&id)
}

pub fn is_placeholder(id: u32) -> bool {
    id == PLACEHOLDER
}

/// The id of the model's look number `index` (None past `MAX_LOOKS`).
pub fn look_id(index: usize) -> Option<u32> {
    (index < MAX_LOOKS).then(|| ID_BASE + index as u32)
}

/// The id of story outfit number `n` (None past `MAX_STORY`).
pub fn story_id(n: usize) -> Option<u32> {
    (n < MAX_STORY).then(|| ID_STORY + n as u32)
}

/// The persistent-character hash of a protagonist model (`PERSCHAR` natives); None for any other model.
pub fn character_of(model: u64) -> Option<u32> {
    match model {
        JASON_KEY => Some(CHAR_JASON),
        LUCIA_KEY => Some(CHAR_LUCIA),
        _ => None,
    }
}
/// Persistent-character hashes (Kerosene wardrobe.cpp; also dll/src/player_wear_logic.rs).
pub const CHAR_JASON: u32 = 0x072B_3FF4;
pub const CHAR_LUCIA: u32 = 0xD058_819F;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// The model's look number `index` (0-based, game order); `look_id`/`filed` are the look key's first 8 bytes.
    Look { index: u16, look_id: u32, filed: u32 },
    /// A persistent character's stored story outfit (`_GET_PERSCHAR_OUTFIT`).
    Story { character: u32, outfit: u32 },
}

/// One whole outfit: its (item, variant) pairs as the title lists them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub id: u32,
    pub source: Source,
    pub pieces: Vec<(u32, u32)>,
    /// A real name, when one is known (none for this build so far).
    pub name: Option<String>,
}

impl Entry {
    /// "Outfit N" (game order), "Story outfit", or the real name.
    pub fn title(&self) -> String {
        if let Some(n) = self.name.as_deref().filter(|n| !n.trim().is_empty()) {
            return n.trim().to_string();
        }
        match self.source {
            Source::Look { index, .. } => format!("Outfit {index}"),
            Source::Story { .. } => "Story outfit".to_string(),
        }
    }

    /// The pieces as (item, variant) with the default variant where the title gave 0 (the Vicky mod's live dress did
    /// the same: variant 0 means the default 0x44E21C90).
    pub fn pairs(&self) -> Vec<(u32, u32)> {
        self.pieces.iter().filter(|(i, _)| *i != 0).map(|&(i, v)| (i, if v == 0 { DEFAULT_PACK } else { v })).collect()
    }

    pub fn items(&self) -> Vec<u32> {
        let mut v: Vec<u32> = Vec::with_capacity(self.pieces.len());
        for (i, _) in &self.pieces {
            if *i != 0 && !v.contains(i) {
                v.push(*i);
            }
        }
        v
    }
}

/// How far the DLL got with the edited body's outfits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Status {
    /// Nothing read yet (menu not opened, the player's model not known yet).
    NotRead,
    /// Being read (a few looks per script tick).
    Reading,
    Ready,
    /// Reading failed or cannot work in this session; the reason is shown under the placeholder card.
    Unavailable(String),
}

/// The edited body's outfits (the DLL writes it on the script thread, the menu and the takeover read it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Table {
    /// The model key the entries belong to (0 = none).
    pub model: u64,
    pub status: Status,
    pub entries: Vec<Entry>,
}

impl Table {
    pub const fn new() -> Table {
        Table { model: 0, status: Status::NotRead, entries: Vec::new() }
    }

    pub fn get(&self, id: u32) -> Option<&Entry> {
        self.entries.iter().find(|e| e.id == id)
    }
}

impl Default for Table {
    fn default() -> Table {
        Table::new()
    }
}

/// One outfit card as the menu shows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Card {
    pub id: u32,
    pub title: String,
    /// The top pieces by name ("Biker Jacket, Cargo Pants, Work Boots"), or how many pieces when none is named.
    pub subtitle: String,
    /// "37 pieces" (or the reason, on the placeholder).
    pub meta: String,
}

/// What the Outfits category shows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum View {
    /// Not read yet: the category shows one placeholder card ("Reading outfits").
    Reading,
    Ready(Vec<Card>),
    /// The placeholder card "Outfits not available" with the reason.
    Unavailable(String),
}

/// Categories whose pieces name an outfit best, most telling first: full-body pieces, outer layers, tops, bottoms,
/// shoes, headwear. Pieces in any other category (hair, body, jewellery, tattoos) are not named in the subtitle.
pub const TOP_CATEGORIES: [&str; 22] = [
    "Outfits & Uniforms",
    "Coveralls & Unitards",
    "Dresses & Jumpsuits",
    "Bodysuits & Swimsuits",
    "Jackets & Coats",
    "Hoodies",
    "Sweatshirts",
    "Vests & Gilets",
    "Body Armor",
    "Shirts",
    "T-Shirts & Tops",
    "Bras & Bikini Tops",
    "Pants",
    "Shorts",
    "Skirts",
    "Leggings",
    "Bikini Bottoms & Leggings",
    "Shoes",
    "Hats & Caps",
    "Helmets",
    "Masks",
    "Glasses",
];

/// How many pieces the subtitle names.
pub const SUBTITLE_PIECES: usize = 3;

/// The subtitle: up to `SUBTITLE_PIECES` named pieces in `TOP_CATEGORIES` order (repeated names once), else
/// "N pieces".
pub fn subtitle(items: &[u32], catalog: &Catalog) -> String {
    let mut named: Vec<(usize, usize, String)> = Vec::new();
    for (pos, i) in items.iter().enumerate() {
        let Some(it) = catalog.get(*i) else { continue };
        let Some(rank) = TOP_CATEGORIES.iter().position(|c| *c == it.category) else { continue };
        let name = it.name.trim();
        if name.is_empty() || named.iter().any(|(_, _, n)| n == name) {
            continue;
        }
        named.push((rank, pos, name.to_string()));
    }
    named.sort();
    if named.is_empty() {
        return pieces_text(items.len());
    }
    named.into_iter().take(SUBTITLE_PIECES).map(|(_, _, n)| n).collect::<Vec<_>>().join(", ")
}

pub fn pieces_text(n: usize) -> String {
    if n == 1 { "1 piece".to_string() } else { format!("{n} pieces") }
}

/// The menu's view of a table (`model` = the edited character's model key as the menu knows it; a table of another
/// model is not shown). Looks with no pieces are left out; none left = Unavailable.
pub fn view(t: &Table, model: u64, catalog: &Catalog) -> View {
    if model != 0 && t.model != 0 && t.model != model {
        return View::Reading;
    }
    match &t.status {
        Status::NotRead | Status::Reading => View::Reading,
        Status::Unavailable(why) => View::Unavailable(why.clone()),
        Status::Ready => {
            let cards: Vec<Card> = t
                .entries
                .iter()
                .filter(|e| !e.items().is_empty())
                .map(|e| {
                    let items = e.items();
                    Card { id: e.id, title: e.title(), subtitle: subtitle(&items, catalog), meta: pieces_text(items.len()) }
                })
                .collect();
            if cards.is_empty() {
                View::Unavailable("no outfits found for this character".into())
            } else {
                View::Ready(cards)
            }
        }
    }
}

/// Lucia's own body parts: bodypart components of her wardrobe that cs_vicki's has not (the protagonist-swap mod's
/// list, wears.rs `LUCIA_BODY`, Sweet-Victory, GPL-3.0-or-later; also dll/src/wears_logic.rs).
#[rustfmt::skip]
pub const LUCIA_BODY: [u32; 28] = [
    0x0156_dbab, 0x06be_d6f8, 0x07d2_7af3, 0x144e_6ee3, 0x1c2a_333b, 0x1da9_07af, 0x202c_c73f, 0x343c_3d48,
    0x4086_335a, 0x492e_ee75, 0x4940_0ca6, 0x5ba5_864b, 0x5ca5_6403, 0x5f68_91a8, 0x6675_a3a8, 0x998d_7603,
    0x9b09_8d4e, 0xa4ee_28a8, 0xabc6_37da, 0xb669_3d58, 0xc4a5_0ff5, 0xc692_bc3f, 0xcd0b_9b15, 0xdc18_0dce,
    0xdd50_0b66, 0xdde9_3772, 0xf058_5a87, 0xf4bb_0664,
];

/// The outfit's pieces that may go over the edited body, in their order. While that body wears another character's look
/// through our own appearance swap (`over_appearance`: dll appearance.rs, owner 12-11 "Lucia's skin is actually
/// Vicki's"), the outfit's own Lucia body parts are left out, so the look's body, head and skin stay and only the
/// clothes change. Without an appearance the outfit goes on whole (Lucia in her own body).
/// History: written for protag-swap (run 38, r18g), which replaced every composed outfit of Lucia's holding one of
/// `LUCIA_BODY` with the character's own look 0, and guessed "another body" from a base without Lucia's body parts.
/// Protag-swap is removed (owner 12-11); the appearance swap now says so itself instead of the guess.
pub fn over_body(over_appearance: bool, outfit: &[u32]) -> Vec<u32> {
    outfit.iter().copied().filter(|i| !over_appearance || !LUCIA_BODY.contains(i)).collect()
}

/// The DLL's look counting rule (protag-swap wears.rs `take`): look `index` belongs to the model while the look key is
/// filed under the model's own hash and its id is not the first look's again. `first` = look 0's id.
pub fn look_belongs(index: usize, look_id: u32, filed: u32, model_filed: u32, first: u32) -> bool {
    model_filed != 0 && filed == model_filed && index < MAX_LOOKS && !(index > 0 && look_id == first)
}
