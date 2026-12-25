//! The title's tint palettes for the Fur tab's zone colours (findings/DD-fur-materials.md section 12). A zone-mapped
//! item's metaped record names a palette (+0x1c = joaat of the palette's name) and three rows of it (+0x20..+0x22,
//! the tint bytes). `villain-wear-fur-palette.tsv` (built from the user's own files by
//! `tools/furmat/tint_palettes.py --menu`, never shipped) lists every row of the palettes the tab offers:
//! `palette  hash  row  mid  dark  light  family  name  items`, colours as `rrggbb`, `items` = comma-separated item
//! ids whose record uses the row. This module reads it, groups the rows by colour family for the picker, and snaps a
//! free colour from the wheel to the nearest row when the target has no free-RGB route.
//!
//! Optional `@zones  item  b0  b1  b2` lines (hex) give an item's tint bytes in record order (+0x20 = Zone 0 =
//! plain area, +0x21 = Zone 1 = red layer, +0x22 = Zone 2 = blue layer). The `items` column cannot carry that order
//! (it only says which rows an item uses), so without these lines the picker's start for a multi-row item is a guess
//! (findings/EF-furry-colourways.md bug C5).

use std::collections::BTreeMap;

/// Palette used when an item names none (suits and tails use it: DI-sources-refresh section 4).
pub const DEFAULT_PALETTE: &str = "ped_tint_garment_vibrant";

/// Hair tint palette (256 rows) used by the Hair tab's "Any colour" swatch deck.
pub const HAIR_PALETTE: &str = "ped_tint_hair";

/// Row 0xff is `NOT_A_ROW` (modkit proved it renders the raw untinted zone mask on Zone 0 and disables Zone 1/2).
pub const NOT_A_ROW: u8 = 0xff;

/// Colour family display order (neutrals, natural browns, then hues around the rainbow).
pub const FAMILY_ORDER: [&str; 12] = ["black", "grey", "white", "brown", "red", "copper", "golden", "green", "teal", "blue", "purple", "pink"];

/// One row of a palette.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Swatch {
    /// The tint byte (record +0x20..+0x22 value).
    pub row: u8,
    /// Colour at the zone maps' usual shade (green about 115), the colour the picker shows.
    pub mid: [u8; 3],
    pub dark: [u8; 3],
    pub light: [u8; 3],
    pub family: String,
    /// Display name, made unique inside its palette ("Grey", "Grey 2").
    pub label: String,
    /// Hash of the palette this row belongs to (record +0x1c), so a deck mixing palettes can tell rows apart.
    pub palette: u32,
    /// Items whose record uses this row (can be empty).
    pub items: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Palette {
    pub name: String,
    /// joaat of the lower-case name = record +0x1c.
    pub hash: u32,
    pub rows: Vec<Swatch>,
}

/// A colour choice for a zone: a free colour, or a palette row (the only form the record route can write).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pick {
    Free([u8; 4]),
    Row { palette: u32, row: u8, shown: [u8; 3] },
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PaletteTable {
    palettes: Vec<Palette>,
    /// `@zones` lines: item -> tint bytes (Z0, Z1, Z2) in record order.
    zones: BTreeMap<u32, [u8; 3]>,
}

fn rgb(s: &str) -> Option<[u8; 3]> {
    if s.len() != 6 {
        return None;
    }
    let v = u32::from_str_radix(s, 16).ok()?;
    Some([(v >> 16) as u8, (v >> 8) as u8, v as u8])
}

fn srgb_to_lin(u: u8) -> f32 {
    let x = u as f32 / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

/// Bjorn Ottosson's OKLab (L in 0..1, a/b roughly -0.4..0.4) for perceptual shade sorting and nearest-row snapping.
pub fn srgb_to_oklab(c: [u8; 3]) -> [f32; 3] {
    let (r, g, b) = (srgb_to_lin(c[0]), srgb_to_lin(c[1]), srgb_to_lin(c[2]));
    let l = (0.412_221_47 * r + 0.536_332_54 * g + 0.051_445_99 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_55 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_84 * g + 0.629_978_7 * b).cbrt();
    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

/// Squared perceptual OKLab distance (`deltaE_ok^2`, monotonic with `deltaE_ok`).
/// OKLab distance under which two deck swatches count as the same colour (`PaletteTable::deck`).
pub const DECK_DEDUP_DELTA: f32 = 0.04;

pub fn oklab_dist2(a: [u8; 3], b: [u8; 3]) -> f32 {
    let x = srgb_to_oklab(a);
    let y = srgb_to_oklab(b);
    let (dl, da, db) = (x[0] - y[0], x[1] - y[1], x[2] - y[2]);
    dl * dl + da * da + db * db
}

/// The one deck section's label.
pub const DECK_LABEL: &str = "Colours";
/// OKLab chroma below this reads as a grey (white, greys, black first in the deck).
const DECK_GREY_CHROMA: f32 = 0.03;

/// The deck's order (owner 12-12: "organize the swatches by hue and saturation/brightness"): greys and near-blacks light
/// to dark, then the colours by hue from red through orange, yellow, green, blue and purple to pink (OKLab hue, red at
/// the start) in 12 steps of 30 degrees; within a hue the vivid shades, then the medium, then the muted
/// (`DECK_CHROMA_TIERS`), each light to dark.
pub fn deck_order(c: [u8; 3]) -> (u8, u16, u8, std::cmp::Reverse<u32>) {
    let lab = srgb_to_oklab(c);
    let l = (lab[0].clamp(0.0, 1.0) * 10_000.0).round() as u32;
    let chroma = (lab[1] * lab[1] + lab[2] * lab[2]).sqrt();
    if chroma < DECK_GREY_CHROMA || lab[0] < DECK_BLACK_L {
        return (0, 0, 0, std::cmp::Reverse(l));
    }
    // OKLab red sits near 20 degrees: start the wheel just below it so pinks end the deck
    let hue = (lab[2].atan2(lab[1]).to_degrees() - 10.0).rem_euclid(360.0);
    let tier = DECK_CHROMA_TIERS.iter().position(|t| chroma >= *t).unwrap_or(DECK_CHROMA_TIERS.len()) as u8;
    (1, (hue / 30.0) as u16, tier, std::cmp::Reverse(l))
}

/// OKLab chroma at or above each: vivid, then medium; below the last, muted.
const DECK_CHROMA_TIERS: [f32; 2] = [0.13, 0.07];
/// OKLab lightness below this reads as black whatever its tint (with the greys).
const DECK_BLACK_L: f32 = 0.22;

fn oklab_sort_key(c: [u8; 3]) -> (std::cmp::Reverse<u32>, std::cmp::Reverse<u32>, u16) {
    let lab = srgb_to_oklab(c);
    let l = (lab[0].clamp(0.0, 1.0) * 10_000.0).round() as u32;
    let chroma = ((lab[1] * lab[1] + lab[2] * lab[2]).sqrt() * 10_000.0).round() as u32;
    let hue = (lab[2].atan2(lab[1]).to_degrees().rem_euclid(360.0) * 10.0).round() as u16;
    (std::cmp::Reverse(l), std::cmp::Reverse(chroma), hue)
}

impl PaletteTable {
    /// Reads the file; returns the table and the line numbers that did not parse. Palettes keep file order.
    pub fn parse(text: &str) -> (PaletteTable, Vec<usize>) {
        let mut t = PaletteTable::default();
        let mut bad = Vec::new();
        for (n, line) in text.lines().enumerate() {
            if line.trim().is_empty() || line.starts_with('#') {
                continue;
            }
            let f: Vec<&str> = line.split('\t').collect();
            if f.first().map(|x| x.trim()) == Some("@zones") {
                let z = (|| {
                    let item = u32::from_str_radix(f.get(1)?.trim(), 16).ok()?;
                    let b = |k: usize| f.get(k).and_then(|x| u8::from_str_radix(x.trim(), 16).ok());
                    Some((item, [b(2)?, b(3)?, b(4)?]))
                })();
                match z {
                    Some((item, rows)) => {
                        t.zones.insert(item, rows);
                    }
                    None => bad.push(n + 1),
                }
                continue;
            }
            let row = (|| {
                let name = f.first()?.trim();
                let hash = u32::from_str_radix(f.get(1)?.trim(), 16).ok()?;
                let row = u8::from_str_radix(f.get(2)?.trim(), 16).ok()?;
                let items = f.get(8).map_or_else(Vec::new, |s| s.split(',').filter_map(|x| u32::from_str_radix(x.trim(), 16).ok()).collect());
                let s = Swatch {
                    row,
                    mid: rgb(f.get(3)?.trim())?,
                    dark: rgb(f.get(4)?.trim())?,
                    light: rgb(f.get(5)?.trim())?,
                    family: f.get(6)?.trim().to_string(),
                    label: f.get(7)?.trim().to_string(),
                    items,
                    palette: hash,
                };
                (!name.is_empty() && !s.family.is_empty() && !s.label.is_empty()).then(|| (name.to_string(), hash, s))
            })();
            let Some((name, hash, s)) = row else {
                bad.push(n + 1);
                continue;
            };
            if s.row == NOT_A_ROW {
                continue;
            }
            let at = match t.palettes.iter().position(|p| p.hash == hash) {
                Some(i) => i,
                None => {
                    t.palettes.push(Palette { name, hash, rows: Vec::new() });
                    t.palettes.len() - 1
                }
            };
            let p = &mut t.palettes[at];
            if !p.rows.iter().any(|r| r.row == s.row) {
                p.rows.push(s);
            }
        }
        for p in &mut t.palettes {
            let mut seen: BTreeMap<String, u32> = BTreeMap::new();
            for r in &mut p.rows {
                let c = seen.entry(r.label.clone()).or_insert(0);
                *c += 1;
                if *c > 1 {
                    r.label = format!("{} {}", r.label, c);
                }
            }
        }
        (t, bad)
    }

    pub fn is_empty(&self) -> bool {
        self.palettes.is_empty()
    }

    pub fn palettes(&self) -> &[Palette] {
        &self.palettes
    }

    pub fn by_hash(&self, hash: u32) -> Option<&Palette> {
        self.palettes.iter().find(|p| p.hash == hash)
    }

    /// Exact swatch for `(palette, row)` in this table (None for `NOT_A_ROW` or unknown palette/row).
    pub fn row(&self, palette: u32, row: u8) -> Option<&Swatch> {
        if row == NOT_A_ROW {
            return None;
        }
        self.by_hash(palette)?.rows.iter().find(|r| r.row == row)
    }

    pub fn by_name(&self, name: &str) -> Option<&Palette> {
        self.palettes.iter().find(|p| p.name == name)
    }

    /// The title's hair tint palette (`ped_tint_hair`), when loaded.
    pub fn hair_palette(&self) -> Option<&Palette> {
        self.by_name(HAIR_PALETTE)
    }

    /// The palette that explicitly lists `item` in one of its rows (no fallback to `DEFAULT_PALETTE`).
    /// Baked items (`+0x1c = 0xfcef23e3`) are absent from all tint palettes, so this returns None for them.
    pub fn palette_owned_by_item(&self, item: u32) -> Option<&Palette> {
        self.palettes.iter().find(|p| p.rows.iter().any(|r| r.items.contains(&item)))
    }

    /// An item's tint bytes (Z0, Z1, Z2) in record order, when the file has an `@zones` line for it.
    pub fn item_zones(&self, item: u32) -> Option<[u8; 3]> {
        self.zones.get(&item).copied()
    }

    /// Every palette except `ped_tint_hair` (the garment and generic palettes), in file order.
    pub fn garment_palettes(&self) -> impl Iterator<Item = &Palette> {
        self.palettes.iter().filter(|p| p.name != HAIR_PALETTE)
    }

    /// The swatch deck both colour pickers (Hair "Any colour" and the Fur zone picker) show (owner 12-11): first one
    /// section per garment palette (file order, titled by `palette_title`, its rows in that palette's own
    /// family-then-shade order from `groups`), then `ped_tint_hair` by colour family in `FAMILY_ORDER`.
    /// Section labels are unique (palette titles are capitalised, family names are lower case).
    ///
    /// Duplicates are left out (owner 12-11: 1530 swatches, many the same colour, "distracting"): walking the deck in
    /// that order, a swatch whose colour lies within `DECK_DEDUP_DELTA` (OKLab distance) of one already shown is
    /// dropped, so the first palette that has a colour keeps it. With the real file this leaves about 230 swatches.
    /// Display only: the Fur picker still maps a pick to the item's own palette row (`App::pick_zone_swatch`).
    pub fn deck(&self) -> Vec<(String, Vec<&Swatch>)> {
        let mut out: Vec<(String, Vec<&Swatch>)> = Vec::new();
        let mut shown: Vec<[u8; 3]> = Vec::new();
        let max2 = DECK_DEDUP_DELTA * DECK_DEDUP_DELTA;
        fn keep<'a>(rows: Vec<&'a Swatch>, shown: &mut Vec<[u8; 3]>, max2: f32) -> Vec<&'a Swatch> {
            rows.into_iter()
                .filter(|s| {
                    let new = shown.iter().all(|c| oklab_dist2(*c, s.mid) >= max2);
                    if new {
                        shown.push(s.mid);
                    }
                    new
                })
                .collect()
        }
        // owner 12-12: no palette or family sections, one deck in rainbow order (deck_order)
        let mut all: Vec<&Swatch> = Vec::new();
        for p in self.garment_palettes() {
            all.extend(keep(self.groups(p).into_iter().flat_map(|(_, v)| v).collect(), &mut shown, max2));
        }
        if let Some(hp) = self.hair_palette() {
            for (_, rows) in self.groups(hp) {
                all.extend(keep(rows, &mut shown, max2));
            }
        }
        all.sort_by_key(|s| deck_order(s.mid));
        if !all.is_empty() {
            out.push((DECK_LABEL.to_string(), all));
        }
        out
    }

    /// The Hair tab's deck: only the title's hair colours (`ped_tint_hair`, the rows the salon's hair colours are
    /// drawn from), near duplicates dropped, in rainbow order; no garment palettes (owner 12-17).
    pub fn hair_deck(&self) -> Vec<(String, Vec<&Swatch>)> {
        let max2 = DECK_DEDUP_DELTA * DECK_DEDUP_DELTA;
        let mut shown: Vec<[u8; 3]> = Vec::new();
        let mut all: Vec<&Swatch> = Vec::new();
        if let Some(hp) = self.hair_palette() {
            for (_, rows) in self.groups(hp) {
                for s in rows {
                    if shown.iter().all(|c| oklab_dist2(*c, s.mid) >= max2) {
                        shown.push(s.mid);
                        all.push(s);
                    }
                }
            }
        }
        all.sort_by_key(|s| deck_order(s.mid));
        if all.is_empty() {
            return Vec::new();
        }
        vec![(DECK_LABEL.to_string(), all)]
    }

    /// Resolves `(palette, row)` to its kept swatch in `deck`: exact match when kept, or the nearest kept deck swatch
    /// in OKLab (`oklab_dist2`) when deduped out by `DECK_DEDUP_DELTA`.
    pub fn deck_swatch_in<'a>(&self, deck: &[(String, Vec<&'a Swatch>)], palette: u32, row: u8) -> Option<&'a Swatch> {
        if row == NOT_A_ROW {
            return None;
        }
        for (_, swatches) in deck {
            if let Some(s) = swatches.iter().find(|s| s.palette == palette && s.row == row) {
                return Some(*s);
            }
        }
        let src = self.row(palette, row)?;
        deck.iter()
            .flat_map(|(_, swatches)| swatches.iter().copied())
            .min_by(|a, b| {
                oklab_dist2(a.mid, src.mid)
                    .total_cmp(&oklab_dist2(b.mid, src.mid))
                    .then_with(|| a.palette.cmp(&b.palette))
                    .then_with(|| a.row.cmp(&b.row))
            })
    }

    /// The picker's organisation: the palette's rows grouped by colour family (`FAMILY_ORDER`, unknown families
    /// last), each group light to dark by OKLab lightness L with chroma and hue tiebreak so adjacent swatches
    /// blend cleanly like a paint deck. Row 0xff (`NOT_A_ROW`) and empty groups are left out.
    pub fn groups<'a>(&self, p: &'a Palette) -> Vec<(String, Vec<&'a Swatch>)> {
        let rank = |f: &str| FAMILY_ORDER.iter().position(|x| *x == f).unwrap_or(FAMILY_ORDER.len());
        let mut by: BTreeMap<(usize, String), Vec<&Swatch>> = BTreeMap::new();
        for r in &p.rows {
            if r.row == NOT_A_ROW {
                continue;
            }
            by.entry((rank(&r.family), r.family.clone())).or_default().push(r);
        }
        by.into_iter()
            .map(|((_, f), mut v)| {
                v.sort_by_key(|s| (oklab_sort_key(s.mid), s.row));
                (f, v)
            })
            .collect()
    }

    /// The row of `p` whose mid colour is perceptually nearest to `c` in OKLab (`deltaE_ok`, ties: lower row).
    /// Never returns `NOT_A_ROW` (0xff).
    pub fn nearest<'a>(&self, p: &'a Palette, c: [u8; 3]) -> Option<&'a Swatch> {
        let target = srgb_to_oklab(c);
        p.rows.iter().filter(|r| r.row != NOT_A_ROW).min_by(|a, b| {
            let d = |m: [u8; 3]| {
                let x = srgb_to_oklab(m);
                let (dl, da, db) = (x[0] - target[0], x[1] - target[1], x[2] - target[2]);
                dl * dl + da * da + db * db
            };
            d(a.mid).total_cmp(&d(b.mid)).then_with(|| a.row.cmp(&b.row))
        })
    }

    /// What a wheel colour becomes for a target: itself when the target takes free RGB, else the nearest row of
    /// `palette` (None when the palette is unknown or empty).
    pub fn resolve(&self, palette: u32, c: [u8; 4], free_rgb: bool) -> Option<Pick> {
        if free_rgb {
            return Some(Pick::Free(c));
        }
        let p = self.by_hash(palette)?;
        let r = self.nearest(p, [c[0], c[1], c[2]])?;
        Some(Pick::Row { palette, row: r.row, shown: r.mid })
    }
}
