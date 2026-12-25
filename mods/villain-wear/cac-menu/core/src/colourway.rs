//! Per-character colourways of zone-tinted Fur items (findings/DR-fur-suits.md section 2, findings/DX-colour-zones-live.md).
//! A zone-mapped item's metaped record names a palette (+0x1c) and three rows of it (+0x20..+0x22). Writing those
//! bytes on the item's own record recolours every ped wearing it (rejected for real use). Instead the DLL adds one
//! hidden CHILD item per colourway (parent = the card's item, or its fr1 twin on Lucia; own palette and rows; no
//! elements) and dresses that child on the chosen lead only. This module is the pure part: the colourway value, the
//! per-lead book (what the Fur tab picked for Jason and for Lucia), its file lines, and the picker's snap from a
//! swatch or wheel colour to rows.
//!
//! Persistence: `colourway <lead> <item> <palette> <r0> <r1> <r2>` lines (hex), lead = `jason` | `lucia`, one file
//! beside the DLL (`FILE`). Lines that do not parse are counted and skipped, never fatal.

use crate::fur_palette::{PaletteTable, Pick};
use crate::Gender;
use std::collections::BTreeMap;

pub const FILE: &str = "villain-wear-colourways.txt";
/// Most colourways one book keeps (both leads together); a hostile file cannot grow it past this.
pub const MAX_ENTRIES: usize = 512;

/// A zone colour set: the palette (record +0x1c) and the three rows (record +0x20..+0x22).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Colourway {
    pub palette: u32,
    pub rows: [u8; 3],
}

impl Colourway {
    /// The u32 at record +0x20 with rows 0..2 replaced and byte 3 kept from `orig`.
    pub fn tint_value(&self, orig: u32) -> u32 {
        let o = orig.to_le_bytes();
        u32::from_le_bytes([self.rows[0], self.rows[1], self.rows[2], o[3]])
    }

    pub fn decoded(&self) -> String {
        format!("{:08x}:{:02x}{:02x}{:02x}", self.palette, self.rows[0], self.rows[1], self.rows[2])
    }
}

/// The story lead a colourway belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Lead {
    Jason,
    Lucia,
}

impl Lead {
    pub fn of_body(g: Gender) -> Option<Lead> {
        match g {
            Gender::Male => Some(Lead::Jason),
            Gender::Female => Some(Lead::Lucia),
            Gender::Any => None,
        }
    }

    pub fn token(self) -> &'static str {
        match self {
            Lead::Jason => "jason",
            Lead::Lucia => "lucia",
        }
    }

    pub fn parse(s: &str) -> Option<Lead> {
        match s.trim().to_ascii_lowercase().as_str() {
            "jason" => Some(Lead::Jason),
            "lucia" => Some(Lead::Lucia),
            _ => None,
        }
    }
}

/// What the Fur tab picked: (lead, card item) -> colourway. One card stays one card; the colourway is per lead.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ColourwayBook {
    map: BTreeMap<(Lead, u32), Colourway>,
}

impl ColourwayBook {
    pub fn new() -> ColourwayBook {
        ColourwayBook::default()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn get(&self, lead: Lead, item: u32) -> Option<Colourway> {
        self.map.get(&(lead, item)).copied()
    }

    /// Sets (Some) or clears (None) one lead's colourway of one card. Returns whether anything changed. A new entry
    /// past `MAX_ENTRIES` is refused (false).
    pub fn set(&mut self, lead: Lead, item: u32, cw: Option<Colourway>) -> bool {
        match cw {
            None => self.map.remove(&(lead, item)).is_some(),
            Some(c) => {
                if self.map.get(&(lead, item)) == Some(&c) {
                    return false;
                }
                if !self.map.contains_key(&(lead, item)) && self.map.len() >= MAX_ENTRIES {
                    return false;
                }
                self.map.insert((lead, item), c);
                true
            }
        }
    }

    /// Every entry of one lead, card item order.
    pub fn of_lead(&self, lead: Lead) -> Vec<(u32, Colourway)> {
        self.map.iter().filter(|((l, _), _)| *l == lead).map(|((_, i), c)| (*i, *c)).collect()
    }

    pub fn entries(&self) -> impl Iterator<Item = (Lead, u32, Colourway)> + '_ {
        self.map.iter().map(|((l, i), c)| (*l, *i, *c))
    }

    pub fn to_lines(&self) -> String {
        let mut s = String::from("; Villain Wear colourways: colourway <lead> <item> <palette> <row0> <row1> <row2> (hex)\n");
        for ((l, i), c) in &self.map {
            s.push_str(&format!("colourway {} {:08x} {:08x} {:02x} {:02x} {:02x}\n", l.token(), i, c.palette, c.rows[0], c.rows[1], c.rows[2]));
        }
        s
    }

    /// Reads `to_lines` output (other lines are ignored; malformed `colourway` lines counted).
    pub fn from_lines(text: &str) -> (ColourwayBook, usize) {
        let mut b = ColourwayBook::new();
        let mut bad = 0;
        for line in text.lines() {
            let line = line.trim();
            let Some(rest) = line.strip_prefix("colourway ") else { continue };
            let f: Vec<&str> = rest.split_whitespace().collect();
            let hx32 = |s: &str| u32::from_str_radix(s, 16).ok();
            let hx8 = |s: &str| u8::from_str_radix(s, 16).ok();
            let parsed = (f.len() == 6).then(|| {
                Some((Lead::parse(f[0])?, hx32(f[1])?, Colourway { palette: hx32(f[2])?, rows: [hx8(f[3])?, hx8(f[4])?, hx8(f[5])?] }))
            });
            match parsed.flatten() {
                Some((l, i, c)) if c.palette != 0 && b.set(l, i, Some(c)) => {}
                Some((l, i, c)) if b.get(l, i) == Some(c) => {}
                _ => bad += 1,
            }
        }
        (b, bad)
    }
}

/// The picker: zone `zone` (0..2) of `current` set to the swatch row `row`. None for a zone out of range.
pub fn pick_row(current: Colourway, zone: u8, row: u8) -> Option<Colourway> {
    if zone > 2 {
        return None;
    }
    let mut c = current;
    c.rows[zone as usize] = row;
    Some(c)
}

/// The picker's wheel: a free colour snapped to the nearest row of the current palette (the record route takes rows
/// only). None when the palette is not in the table or the zone is out of range.
pub fn pick_colour(table: &PaletteTable, current: Colourway, zone: u8, rgb: [u8; 3]) -> Option<Colourway> {
    match table.resolve(current.palette, [rgb[0], rgb[1], rgb[2], 0xff], false)? {
        Pick::Row { row, .. } => pick_row(current, zone, row),
        Pick::Free(_) => None,
    }
}

/// The colourway a card starts from in the picker: the lead's saved one, else the palette that really lists the item
/// (`palette_owned_by_item`, no default-palette fallback: baked items get None) with the item's own tint bytes.
/// Zone order (findings/EF-furry-colourways.md bug C5): the palette file's `@zones` line gives (Z0, Z1, Z2) in
/// record order; only without one does it fall back to the `items` column, which is ascending row order.
pub fn start_for(table: &PaletteTable, book: &ColourwayBook, lead: Lead, item: u32) -> Option<Colourway> {
    if let Some(c) = book.get(lead, item) {
        return Some(c);
    }
    let p = table.palette_owned_by_item(item)?;
    if let Some(z) = table.item_zones(item) {
        // a 0xff byte (Zone 1/2 switched off, NOT_A_ROW) shows as Zone 0's row: that is what the title draws there
        let fix = |b: u8| if b == crate::fur_palette::NOT_A_ROW { z[0] } else { b };
        if z[0] != crate::fur_palette::NOT_A_ROW {
            return Some(Colourway { palette: p.hash, rows: [z[0], fix(z[1]), fix(z[2])] });
        }
    }
    let rows: Vec<u8> = p.rows.iter().filter(|r| r.items.contains(&item)).map(|r| r.row).collect();
    // the file lists which rows an item uses, not which zone: a single listed row fills all three zones, two rows
    // fill zones 0 and 1 (zone 2 takes the first), as DD section 12 decoded the suits (ground, R, B).
    let r = |k: usize| rows.get(k).or(rows.first()).copied().unwrap_or(0);
    Some(Colourway { palette: p.hash, rows: [r(0), r(1), r(2)] })
}
