//! Ported from Modmee cat_reset.inc and wear_ui.inc (ui2 None / Default cards) v0.30.1 (KLVS, Z-ROX), GPL-3.0-or-later.
//!
//! The first two cards of every wardrobe kind: None (everything of the kind comes off; not offered for hair, hair
//! colour, beard colour and eyebrows: a body always has them) and Default (the kind as it was: Lucia's or Jason's pieces
//! of that kind in the title's default outfit when the host knows it, else the character's own from when the menu
//! opened; a person of the world: their own). Keyboard: Del = None, Home = Default; both are one Undo step.
//! A "kind" here is whatever the menu groups by (the wardrobe chip); the menu hands in how to tell a piece's kind.

use crate::appearance::Appearance;
use crate::outfit::{Outfit, Piece};

/// The card ids: `ID_BASE + 3 * kind + (0 None, 1 Default, 2 Random)`, never a catalog item (the menu checks) and below the outfit
/// cards (`crate::outfits::ID_BASE`).
pub const ID_BASE: u32 = 0xfffc_0000;
pub const ID_END: u32 = 0xfffc_ffff;
/// Most kinds that get cards.
pub const MAX_KINDS: usize = ((ID_END - ID_BASE + 1) / 3) as usize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Card {
    None,
    Default,
    /// One piece of the kind, picked at random from the cards the menu shows (the menu picks; nothing here).
    Random,
}

impl Card {
    pub fn title(self) -> &'static str {
        match self {
            Card::None => "None",
            Card::Default => "Default",
            Card::Random => "Random",
        }
    }
}

pub fn card_id(kind: usize, card: Card) -> Option<u32> {
    (kind < MAX_KINDS).then(|| ID_BASE + 3 * kind as u32 + card as u32)
}

pub fn is_card(id: u32) -> bool {
    (ID_BASE..=ID_END).contains(&id)
}

/// The kind index and card of a card id.
pub fn decode(id: u32) -> Option<(usize, Card)> {
    let n = id.checked_sub(ID_BASE)?;
    let card = match n % 3 {
        0 => Card::None,
        1 => Card::Default,
        _ => Card::Random,
    };
    (is_card(id) && ((n / 3) as usize) < MAX_KINDS).then_some(((n / 3) as usize, card))
}

/// Kinds a body always has: no None card (Modmee wd_can_none; owner 12-11: hairstyle, hair colour, beard colour, brows).
pub const NO_NONE: [&str; 4] = ["Hairstyles", "Hair Color", "Facial Hair & Brow Color", "Eyebrows"];

/// Random: which of `len` cards to wear (`seed`: any changing number, e.g. the clock). None when there is nothing.
pub fn random_index(len: usize, seed: u64) -> Option<usize> {
    // splitmix64: one step is enough to spread a clock reading over the range
    let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (len > 0).then(|| ((z ^ (z >> 31)) % len as u64) as usize)
}

pub fn none_allowed(kind: &str) -> bool {
    !NO_NONE.contains(&kind)
}

/// The card's second line: "All hats off" / "Lucia's original" / "Their own".
pub fn card_line(card: Card, kind: &str, who: &str, default_known: bool) -> String {
    match card {
        Card::None => format!("All {} off", kind.to_lowercase()),
        Card::Default if default_known => format!("{who}'s original"),
        Card::Default => format!("{who}'s own"),
        Card::Random => "Surprise me".to_string(),
    }
}

/// What a card does to the worn look.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Change {
    pub remove: Vec<Piece>,
    pub add: Vec<Piece>,
}

impl Change {
    pub fn is_empty(&self) -> bool {
        self.remove.is_empty() && self.add.is_empty()
    }

    /// The look with the change made (the rest of the look is kept as it is).
    pub fn apply(&self, look: &Appearance) -> Appearance {
        let mut out = look.clone();
        let kept = look.outfit.pieces().iter().copied().filter(|p| !self.remove.contains(p));
        out.outfit = Outfit::from_pieces(kept.chain(self.add.iter().copied()));
        out
    }
}

/// None: every worn piece of `kind` comes off. `kind_of` tells a piece's kind (None: not known, left alone).
pub fn none(worn: &[Piece], kind_of: impl Fn(u32) -> Option<String>, kind: &str) -> Change {
    Change { remove: worn.iter().copied().filter(|p| kind_of(p.item).as_deref() == Some(kind)).collect(), add: Vec::new() }
}

/// Default: the worn pieces of `kind` come off and `source`'s pieces of that kind go on (`source` = the title's default
/// outfit, else the character's own from when the menu opened). Nothing changes when they are on already; the hair
/// kinds with nothing of theirs in `source` are left as they are (Modmee: hair is never taken off by Default).
pub fn default(worn: &[Piece], source: &[Piece], kind_of: impl Fn(u32) -> Option<String>, kind: &str) -> Change {
    let mine = |p: &&Piece| kind_of(p.item).as_deref() == Some(kind);
    let now: Vec<Piece> = worn.iter().filter(mine).copied().collect();
    let want: Vec<Piece> = source.iter().filter(mine).copied().collect();
    if want.is_empty() && !none_allowed(kind) {
        return Change::default();
    }
    let same = now.len() == want.len() && now.iter().all(|p| want.contains(p));
    if same {
        return Change::default();
    }
    Change { remove: now.into_iter().filter(|p| !want.contains(p)).collect(), add: want.into_iter().filter(|p| !worn.contains(p)).collect() }
}
