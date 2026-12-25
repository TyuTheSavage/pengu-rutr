//! Pieces that show nudity when worn without anything under them (`villain-wear-bare.tsv`, made from the card pictures;
//! owner 12-17): a cropped or open top that leaves the nipples bare does not count as covering the chest, a bottom
//! that leaves the genitals or buttocks bare does not count as covering the hips. The modesty guard puts underwear
//! under them at once and Random never picks them. Without NSFWear only (the callers check).
//!
//! Lines: `item<TAB>body<TAB>variation<TAB>region`, `#` starts a comment; region is `chest` or `hips`. The body and
//! variation columns are kept for the record: a piece listed for either body or any variation counts everywhere.

use std::collections::HashMap;
use std::sync::OnceLock;

/// The shipped list.
pub const TEXT: &str = include_str!("../../../data/villain-wear-bare.tsv");

/// Bare areas of a piece: (chest, hips).
pub type Bare = HashMap<u32, (bool, bool)>;

/// Parses the list; unreadable lines are skipped.
pub fn parse(text: &str) -> Bare {
    let mut out = Bare::new();
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        let mut cols = line.split('\t');
        let id = cols.next().unwrap_or("").trim();
        let Ok(item) = u32::from_str_radix(id.strip_prefix("0x").unwrap_or(id), 16) else { continue };
        let region = cols.nth(2).unwrap_or("").trim();
        let e = out.entry(item).or_default();
        match region {
            "chest" => e.0 = true,
            "hips" => e.1 = true,
            _ => {}
        }
    }
    out.retain(|_, (c, h)| *c || *h);
    out
}

fn list() -> &'static Bare {
    static LIST: OnceLock<Bare> = OnceLock::new();
    LIST.get_or_init(|| parse(TEXT))
}

/// The areas `item` leaves bare: (chest, hips).
pub fn of(item: u32) -> (bool, bool) {
    list().get(&item).copied().unwrap_or_default()
}

/// Whether `item` shows nudity anywhere.
pub fn shows_nudity(item: u32) -> bool {
    list().contains_key(&item)
}
