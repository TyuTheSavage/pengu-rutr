//! Inter bitmap font atlas (`font.bin`) baked at 1080p, 1440p, and 2160p scales
//! so glyphs copy texel-for-pixel.
//!
//! `font.bin` is a copy of PengVIn's HUD font (`crates/pengvin-canvas/src/font.bin`; see
//! THIRD-PARTY.md for where it comes from and its license), kept here so the mod builds from its
//! own folder alone and can move out of PengVIn's repository. The two may drift apart; this one
//! changes only when the menu wants it to.

use std::collections::HashMap;
use std::sync::LazyLock;

const FILE: &[u8] = include_bytes!("font.bin");
const HEADER: usize = 12;
const SCALE_RECORD: usize = 24;
const GLYPH_RECORD: usize = 16;

/// Style IDs in `font.bin`, in order.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(dead_code)]
pub(crate) enum Font {
    Label,
    Value,
    Caps,
    Figure,
    Display,
}

#[derive(Clone, Copy, Default, Debug)]
pub(crate) struct Glyph {
    /// Top-left texel in the atlas.
    pub x: u16,
    pub y: u16,
    pub w: u8,
    pub h: u8,
    /// Bitmap corner from the pen position on the baseline; `top` is negative above it.
    pub left: i8,
    pub top: i16,
    /// Pen advance in 1/64 pixel, a whole number of pixels.
    pub advance_64: i32,
}

pub(crate) struct Atlas {
    /// 1000: one UI unit is one pixel.
    pub scale_milli: u32,
    pub width: u32,
    pub coverage: &'static [u8],
    glyphs: HashMap<(u8, char), Glyph>,
}

impl Atlas {
    /// Glyph of `c` in `font`; missing characters fall back to `'?'`, then `' '`.
    pub(crate) fn glyph(&self, font: Font, c: char) -> Glyph {
        let style = font as u8;
        [c, '?', ' ']
            .into_iter()
            .find_map(|c| self.glyphs.get(&(style, c)))
            .copied()
            .unwrap_or_default()
    }
}

fn u16_at(at: usize) -> u16 {
    u16::from_le_bytes([FILE[at], FILE[at + 1]])
}

fn u32_at(at: usize) -> u32 {
    u32::from_le_bytes([FILE[at], FILE[at + 1], FILE[at + 2], FILE[at + 3]])
}

fn parse() -> Vec<Atlas> {
    assert_eq!(
        (&FILE[..4], u32_at(4)),
        (&b"PHUD"[..], 1),
        "font.bin is not a HUD font"
    );
    (0..u32_at(8) as usize)
        .map(|s| {
            let record = HEADER + SCALE_RECORD * s;
            let [scale_milli, width, height, atlas_at, glyph_at, count] =
                std::array::from_fn(|i| u32_at(record + 4 * i));
            let glyphs = (0..count as usize)
                .map(|i| {
                    let g = glyph_at as usize + GLYPH_RECORD * i;
                    let c = char::from_u32(u32::from(u16_at(g + 6))).unwrap_or('?');
                    let glyph = Glyph {
                        w: FILE[g + 1],
                        h: FILE[g + 2],
                        left: FILE[g + 3] as i8,
                        top: u16_at(g + 4) as i16,
                        x: u16_at(g + 8),
                        y: u16_at(g + 10),
                        // Whole pixels: glyphs are baked at whole-pixel origins, so a fractional
                        // pen opens uneven gaps between letters.
                        advance_64: (u32_at(g + 12) as i32 + 32) & !63,
                    };
                    ((FILE[g], c), glyph)
                })
                .collect();
            let coverage =
                &FILE[atlas_at as usize..atlas_at as usize + (width * height) as usize];
            Atlas {
                scale_milli,
                width,
                coverage,
                glyphs,
            }
        })
        .collect()
}

pub(crate) fn atlases() -> &'static [Atlas] {
    static ATLASES: LazyLock<Vec<Atlas>> = LazyLock::new(parse);
    &ATLASES
}

/// Largest scale at which a layout made for 1080 rows fits inside `rows` (with rounding for 1440p).
pub(crate) fn atlas_for_rows(rows: u32) -> &'static Atlas {
    atlases()
        .iter()
        .rfind(|a| u64::from(rows) * 1000 + 999 >= u64::from(a.scale_milli) * 1080)
        .unwrap_or(&atlases()[0])
}
