//! Per-part RGB material overrides (`data.rpf` map 19, param `0xf574261b` / `0x587b7f6d`) for the 8-part ID-map fur
//! masks (`c69879c5` Fox `060`, `f253ef95` Cat `059`), plus Fox and Cat whole-suit presets.
//!
//! Unlike the 3-zone UNORM tint masks (`86d1eaad`), `c69879c5` and `f253ef95` keep sub-material 7 (`0x12776349`, painted
//! eyes) untouched while sub-materials `0..6` (`0x8ef4face`) accept independent full-RGB overrides.

use std::collections::BTreeMap;

use crate::colourway::{Colourway, ColourwayBook, Lead};
use crate::fur_palette::PaletteTable;

/// File beside the DLL storing per-part RGB material overrides.
pub const MAT_FILE: &str = "villain-wear-mat-colours.txt";

/// Param hash for the per-sub-material main diffuse colour in map-19 material overrides.
pub const PARAM_PART_COLOUR: u32 = 0xf574_261b;
/// Param hash for the per-sub-material shade colour in map-19 material overrides.
pub const PARAM_PART_SHADE: u32 = 0x587b_7f6d;

/// One editable sub-material part of a map-19 ID-map item.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatPart {
    pub part: u8,
    pub label: &'static str,
    pub default_rgb: [u8; 3],
    pub default_shade: [u8; 3],
}

/// Static data.rpf map-19 specification for one recolourable ID-map item.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatSpec {
    pub item: u32,
    pub mat_key: u32,
    pub label: &'static str,
    /// Exact 8 sub-material shader IDs at slot `+0x10..+0x30` (used to verify live memory before writing).
    pub shaders: [u32; 8],
    /// Exact colour entry count at slot `+0x80`.
    pub colour_count: u32,
    pub parts: &'static [MatPart],
}

/// Fox / Mascot 060 (`c69879c5`, `mat = 0x893dc5f7`, ID map `0_3:5539`): 7 editable parts; part 7 (eyes) stays painted.
pub const FOX_PARTS: &[MatPart] = &[
    MatPart { part: 0, label: "Main Fur", default_rgb: [0xbc, 0x4a, 0x00], default_shade: [0xa8, 0x3c, 0x00] },
    MatPart { part: 1, label: "Cheeks & Brows", default_rgb: [0xbc, 0x4a, 0x00], default_shade: [0xa8, 0x3c, 0x00] },
    MatPart { part: 2, label: "Muzzle & Ruff", default_rgb: [0xd7, 0xd7, 0xd7], default_shade: [0x90, 0x90, 0x90] },
    MatPart { part: 3, label: "Nose Tip", default_rgb: [0x22, 0x1a, 0x15], default_shade: [0x23, 0x15, 0x06] },
    MatPart { part: 4, label: "Inner Ears", default_rgb: [0xac, 0xa8, 0x7c], default_shade: [0x5a, 0x52, 0x33] },
    MatPart { part: 5, label: "Eye Rims", default_rgb: [0x23, 0x23, 0x23], default_shade: [0x32, 0x32, 0x32] },
    MatPart { part: 6, label: "Tongue", default_rgb: [0x7b, 0x0c, 0x0c], default_shade: [0x24, 0x09, 0x06] },
];

/// Cat 059 (`f253ef95`, `mat = 0xb12fbfd1`, ID map `1_3:894`): 7 editable parts; part 7 (eyes/iris) stays painted.
pub const CAT_PARTS: &[MatPart] = &[
    MatPart { part: 0, label: "Main Fur", default_rgb: [0x5b, 0x43, 0x26], default_shade: [0x5b, 0x43, 0x26] },
    MatPart { part: 1, label: "Cheeks", default_rgb: [0x56, 0x42, 0x24], default_shade: [0x50, 0x22, 0x1b] },
    MatPart { part: 2, label: "Muzzle", default_rgb: [0x9f, 0x78, 0x5c], default_shade: [0x50, 0x22, 0x1b] },
    MatPart { part: 3, label: "Nose Tip", default_rgb: [0x6d, 0x39, 0x23], default_shade: [0x50, 0x22, 0x1b] },
    MatPart { part: 4, label: "Inner Ears", default_rgb: [0x68, 0x30, 0x1b], default_shade: [0x6c, 0x33, 0x1c] },
    MatPart { part: 5, label: "Eye Rims", default_rgb: [0x28, 0x28, 0x28], default_shade: [0x32, 0x32, 0x32] },
    MatPart { part: 6, label: "Eye Outer", default_rgb: [0x80, 0x65, 0x3c], default_shade: [0x50, 0x22, 0x1b] },
];

pub const SPECS: &[MatSpec] = &[
    MatSpec {
        item: 0xc698_79c5,
        mat_key: 0x893d_c5f7,
        label: "Fox Mascot Mask",
        shaders: [0x8ef4_face, 0x8ef4_face, 0xe61a_cf75, 0x8ef4_face, 0x8ef4_face, 0x8ef4_face, 0x8ef4_face, 0x1277_6349],
        colour_count: 44,
        parts: FOX_PARTS,
    },
    MatSpec {
        item: 0xf253_ef95,
        mat_key: 0xb12f_bfd1,
        label: "Cat Mascot Mask",
        shaders: [0x8ef4_face, 0x8ef4_face, 0x8ef4_face, 0x8ef4_face, 0x8ef4_face, 0x8ef4_face, 0x8ef4_face, 0x1277_6349],
        colour_count: 40,
        parts: CAT_PARTS,
    },
];

pub fn spec_of(item: u32) -> Option<&'static MatSpec> {
    SPECS.iter().find(|s| s.item == item)
}

pub const TEX_EYE_PART: u8 = 20;
/// Book part id storing the swappable painted-eye style (`[style_u8, 0, 0]`: 1=Star, 2=Heart, 3=Round).
pub const TEX_EYE_STYLE_PART: u8 = 21;

/// True when `item` supports interchangeable stamped eye styles (Fox, M7 Fox, M9 Cat, M6 GS, Mask 4).
pub fn supports_eye_style(item: u32) -> bool {
    matches!(item, 0xc698_79c5 | 0x86d1_eaad | 0xe97f_e5f6 | 0x73a6_2cb1 | 0xb6f2_da7a)
}

/// Default eye style id for `item` when no explicit `TEX_EYE_STYLE_PART` is saved.
pub fn default_eye_style(item: u32) -> u8 {
    match item {
        0xe97f_e5f6 => 2, // M9 Cat -> Heart
        0xb6f2_da7a => 3, // Mask 4 -> Round
        _ => 1,           // Fox / M7 Fox / M6 GS -> Star
    }
}

/// Texture-drawn parts of one mask (see [`TEX_ZONE_PARTS`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TexSpec {
    pub item: u32,
    pub parts: &'static [MatPart],
}

const fn tex_part(part: u8, label: &'static str, rgb: [u8; 3]) -> MatPart {
    MatPart { part, label, default_rgb: rgb, default_shade: rgb }
}

/// Default colours are the medians of each region on the title's textures (display only: nothing is drawn until a
/// colour is set). M7's texture is a zone map, so its zones have no painted colour to show.
pub const TEX_SPECS: &[TexSpec] = &[
    TexSpec {
        item: 0xb6f2_da7a,
        parts: &[
            tex_part(16, "Main Fur", [0x25, 0x25, 0x25]),
            tex_part(18, "Trim", [0x13, 0x13, 0x13]),
            tex_part(TEX_EYE_PART, "Eyes", [0x9f, 0x6e, 0x08]),
        ],
    },
    TexSpec {
        item: 0x73a6_2cb1,
        parts: &[
            tex_part(16, "Main Fur", [0x40, 0x39, 0x2e]),
            tex_part(17, "Accent", [0xa8, 0x85, 0x4c]),
            tex_part(18, "Trim", [0x28, 0x24, 0x1f]),
            tex_part(TEX_EYE_PART, "Eyes", [0x54, 0x37, 0x20]),
        ],
    },
    TexSpec {
        item: 0x86d1_eaad,
        parts: &[
            tex_part(16, "Main Fur", [0x80, 0x80, 0x80]),
            tex_part(17, "Accent", [0x80, 0x80, 0x80]),
            tex_part(18, "Trim", [0x80, 0x80, 0x80]),
            tex_part(TEX_EYE_PART, "Eyes", [0x5a, 0x38, 0x1e]),
        ],
    },
    TexSpec {
        item: 0xe97f_e5f6,
        parts: &[
            tex_part(16, "Main Fur", [0x9b, 0x7b, 0x52]),
            tex_part(17, "Cheeks", [0x8a, 0x6a, 0x42]),
            tex_part(18, "Muzzle", [0xd2, 0xc2, 0xa8]),
            tex_part(TEX_EYE_PART, "Eyes", [0x75, 0x96, 0xb5]),
        ],
    },
    TexSpec {
        item: 0xc698_79c5,
        parts: &[tex_part(TEX_EYE_PART, "Eyes", [0x9f, 0x6e, 0x08])],
    },
];

pub fn tex_spec_of(item: u32) -> Option<&'static TexSpec> {
    TEX_SPECS.iter().find(|s| s.item == item)
}

/// Every part the Fur colour panel edits on `item`: map-19 parts first, then texture-drawn ones.
pub fn edit_parts(item: u32) -> impl Iterator<Item = &'static MatPart> {
    let map19 = spec_of(item).map_or(&[][..], |s| s.parts);
    let tex = tex_spec_of(item).map_or(&[][..], |s| s.parts);
    map19.iter().chain(tex)
}

/// True when the Fur colour panel edits `item` by free RGB parts (map 19, texture, or both).
pub fn editable(item: u32) -> bool {
    edit_parts(item).next().is_some()
}

/// Darkened shade colour (65% brightness) for `PARAM_PART_SHADE` when a part is given a custom RGB.
pub fn shade_for(rgb: [u8; 3]) -> [u8; 3] {
    [
        ((u16::from(rgb[0]) * 65) / 100) as u8,
        ((u16::from(rgb[1]) * 65) / 100) as u8,
        ((u16::from(rgb[2]) * 65) / 100) as u8,
    ]
}

/// Whole-suit fur preset: links a mask (per-part RGB) with matching body, gloves, shoes, and tail (3-zone tint).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FurSuitPreset {
    pub id: u32,
    pub name: &'static str,
    pub mask: u32,
    pub zone_items: &'static [u32],
    /// Mask parts synced with suit Zone 0 (Main), Zone 1 (Accent), and Zone 2 (Trim).
    pub mask_z0_parts: &'static [u8],
    pub mask_z1_parts: &'static [u8],
    pub mask_z2_parts: &'static [u8],
}

/// Synthetic preset IDs inside `cac_core::outfits::ID_BASE..=ID_END` (below `PLACEHOLDER`, above `ID_STORY`)
/// so the wardrobe takeover equips all pieces of the suit automatically via `outfit_pairs`.
pub const PRESET_FOX: u32 = 0xfffd_0f01;
pub const PRESET_CAT: u32 = 0xfffd_0f02;
pub const PRESET_WOLF: u32 = 0xfffd_0f03;
pub const PRESET_SHEPHERD: u32 = 0xfffd_0f04;

pub const SUIT_PRESETS: &[FurSuitPreset] = &[
    FurSuitPreset {
        id: PRESET_FOX,
        name: "Fox Suit (Full Set)",
        mask: 0xc698_79c5,
        // Orange/Chase Fox suit, gloves (31e1a092, pack 2571), clean female-fitted fluffy paw shoes (a839d1ac, pack 2571), tail
        zone_items: &[0x4084_05aa, 0x31e1_a092, 0xa839_d1ac, 0x7fe3_98da],
        mask_z0_parts: &[0, 1], // Main Fur + Cheeks & Brows
        mask_z1_parts: &[2, 4], // Muzzle & Ruff + Inner Ears
        mask_z2_parts: &[3, 5], // Nose Tip + Eye Rims
    },
    FurSuitPreset {
        id: PRESET_CAT,
        name: "Cat Suit (Full Set)",
        mask: 0xf253_ef95,
        // Gold/tan Cat bodysuit, matching gold/tan Cat gloves (d33c31b3), Cat paws (a839d1ac), tail (all pack 2571)
        zone_items: &[0x1a63_cd8e, 0xd33c_31b3, 0xa839_d1ac, 0x5424_b945],
        mask_z0_parts: &[0, 1], // Main Fur + Cheeks
        mask_z1_parts: &[2, 4], // Muzzle + Inner Ears
        mask_z2_parts: &[3, 5], // Nose Tip + Eye Rims
    },
    FurSuitPreset {
        id: PRESET_WOLF,
        name: "Wolf Suit (Full Set)",
        mask: 0xed18_ae9d,
        // Wolf mask (ed18ae9d, pack 3850) + tintable suit (6df7e091), gloves (31e1a092, pack 2571), clean fluffy paws (a839d1ac, pack 2571), tail (918a3c27)
        zone_items: &[0x6df7_e091, 0x31e1_a092, 0xa839_d1ac, 0x918a_3c27],
        mask_z0_parts: &[],
        mask_z1_parts: &[],
        mask_z2_parts: &[],
    },
    FurSuitPreset {
        id: PRESET_SHEPHERD,
        name: "German Shepherd Suit (Full Set)",
        mask: 0x73a6_2cb1,
        // Painted German Shepherd mask (73a62cb1) + tintable suit (6df7e091), gloves (31e1a092, pack 2571), clean fluffy paws (a839d1ac, pack 2571), tail (918a3c27)
        zone_items: &[0x6df7_e091, 0x31e1_a092, 0xa839_d1ac, 0x918a_3c27],
        // texture-drawn zones (TEX_ZONE_PARTS)
        mask_z0_parts: &[16],
        mask_z1_parts: &[17],
        mask_z2_parts: &[18],
    },
];

pub fn preset_of(id: u32) -> Option<&'static FurSuitPreset> {
    SUIT_PRESETS.iter().find(|p| p.id == id)
}

/// All `(item, DEFAULT_PACK)` pairs of a Fox/Cat whole-suit preset (mask + body + gloves + shoes + tail).
pub fn preset_pairs(id: u32) -> Option<Vec<(u32, u32)>> {
    let p = preset_of(id)?;
    let mut out = Vec::with_capacity(1 + p.zone_items.len());
    out.push((p.mask, crate::outfit::DEFAULT_PACK));
    for &it in p.zone_items {
        out.push((it, crate::outfit::DEFAULT_PACK));
    }
    Some(out)
}

pub fn preset_for_mask(mask: u32) -> Option<&'static FurSuitPreset> {
    SUIT_PRESETS.iter().find(|p| p.mask == mask)
}

/// Saved per-part RGB overrides: `(item, part) -> [r, g, b]`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MatOverrideBook {
    entries: BTreeMap<(u32, u8), [u8; 3]>,
}

impl MatOverrideBook {
    pub fn get(&self, item: u32, part: u8) -> Option<[u8; 3]> {
        self.entries.get(&(item, part)).copied()
    }

    pub fn effective_rgb(&self, item: u32, part: u8) -> Option<[u8; 3]> {
        if let Some(rgb) = self.get(item, part) {
            return Some(rgb);
        }
        edit_parts(item).find(|p| p.part == part).map(|p| p.default_rgb)
    }

    pub fn has_any(&self, item: u32) -> bool {
        self.entries.keys().any(|(i, _)| *i == item)
    }

    /// Sets or clears one part's RGB override. Returns true if the book changed.
    pub fn set(&mut self, item: u32, part: u8, rgb: Option<[u8; 3]>) -> bool {
        let valid_style = part == TEX_EYE_STYLE_PART && supports_eye_style(item);
        if !valid_style && !edit_parts(item).any(|p| p.part == part) {
            return false;
        }
        match rgb {
            Some(c) => self.entries.insert((item, part), c) != Some(c),
            None => self.entries.remove(&(item, part)).is_some(),
        }
    }

    /// Selected swappable eye style id for `item` (1=Star, 2=Heart, 3=Round).
    pub fn eye_style(&self, item: u32) -> u8 {
        self.get(item, TEX_EYE_STYLE_PART)
            .map(|rgb| rgb[0])
            .filter(|v| (1..=3).contains(v))
            .unwrap_or_else(|| default_eye_style(item))
    }

    /// Sets the swappable eye style id for `item` (1=Star, 2=Heart, 3=Round).
    pub fn set_eye_style(&mut self, item: u32, style: u8) -> bool {
        if !supports_eye_style(item) || !(1..=3).contains(&style) {
            return false;
        }
        self.set(item, TEX_EYE_STYLE_PART, Some([style, 0, 0]))
    }

    /// Clears all custom part overrides for `item`. Returns true if any were removed.
    pub fn clear_item(&mut self, item: u32) -> bool {
        let before = self.entries.len();
        self.entries.retain(|(i, _), _| *i != item);
        self.entries.len() != before
    }

    pub fn entries(&self) -> impl Iterator<Item = (u32, u8, [u8; 3])> + '_ {
        self.entries.iter().map(|(&(i, p), &c)| (i, p, c))
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn to_file_text(&self) -> String {
        let mut out = String::from("# Villain Wear per-part RGB material overrides (c69879c5 Fox, f253ef95 Cat)\n# parts 16..18 (zones) and 20 (eyes) are drawn into the mask texture (Cat, Fox, 4, M6, M7)\n# format: mat <item_hex> <part_u8> <rrggbb>\n");
        for (item, part, [r, g, b]) in self.entries() {
            out.push_str(&format!("mat {item:08x} {part} {r:02x}{g:02x}{b:02x}\n"));
        }
        out
    }

    pub fn from_file_text(text: &str) -> Self {
        let mut book = Self::default();
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let f: Vec<&str> = line.split_whitespace().collect();
            if f.len() != 4 || f[0] != "mat" {
                continue;
            }
            let Ok(item) = u32::from_str_radix(f[1].trim_start_matches("0x"), 16) else { continue };
            let Ok(part) = f[2].parse::<u8>() else { continue };
            if f[3].len() != 6 {
                continue;
            }
            let (Ok(r), Ok(g), Ok(b)) = (
                u8::from_str_radix(&f[3][0..2], 16),
                u8::from_str_radix(&f[3][2..4], 16),
                u8::from_str_radix(&f[3][4..6], 16),
            ) else {
                continue;
            };
            book.set(item, part, Some([r, g, b]));
        }
        book
    }
}

/// Applies one RGB colour to a whole fur suit preset zone (`zone`: 0 = Main, 1 = Accent, 2 = Trim):
/// - Updates the mask's corresponding ID-map part(s) with the exact free RGB in `mat_book`.
/// - Snaps the RGB to the nearest `ped_tint_garment_vibrant` palette row and updates that zone on every
///   zone-tinted piece (`body`, `gloves`, `shoes`, `tail`) in `cw_book` for `lead`.
pub fn apply_suit_zone_rgb(
    palette: &PaletteTable,
    cw_book: &mut ColourwayBook,
    mat_book: &mut MatOverrideBook,
    lead: Lead,
    preset: &FurSuitPreset,
    zone: usize,
    rgb: [u8; 3],
) -> bool {
    let mut changed = false;
    let parts = match zone {
        0 => preset.mask_z0_parts,
        1 => preset.mask_z1_parts,
        2 => preset.mask_z2_parts,
        _ => return false,
    };
    for &p in parts {
        changed |= mat_book.set(preset.mask, p, Some(rgb));
    }
    let default_pal = palette.by_hash(0x1a5e_6fbf_u32); // ped_tint_garment_vibrant
    // If the preset's mask is 3-zone palette-tinted (e.g. Wolf 5e569f2f), sync its zone too.
    let mask_zone_iter = palette.palette_owned_by_item(preset.mask).is_some().then_some(preset.mask);
    for item in mask_zone_iter.into_iter().chain(preset.zone_items.iter().copied()) {
        let Some(pal) = palette.palette_owned_by_item(item).or(default_pal) else { continue };
        let Some(nearest) = palette.nearest(pal, rgb) else { continue };
        let mut cw = cw_book.get(lead, item).unwrap_or_else(|| {
            let rows = palette.item_zones(item).unwrap_or([0, 0, 0]);
            Colourway { palette: pal.hash, rows }
        });
        cw.palette = pal.hash;
        if cw.rows[zone] != nearest.row {
            cw.rows[zone] = nearest.row;
            changed |= cw_book.set(lead, item, Some(cw));
        }
    }
    changed
}
