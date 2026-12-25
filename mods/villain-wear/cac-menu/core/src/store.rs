//! Named looks ("slots") in one versioned text file.
//!
//! ```text
//! cac-outfits 3
//! slot<TAB>Beach day
//! model<TAB>cs_vicki
//! height<TAB>171.5
//! size<TAB>1.05
//! slider<TAB>0000002a 0.75
//! face<TAB>eye_s 0.08
//! eye<TAB>2e6cc8
//! haircol<TAB>0 1 200 80 60 0 45 70 85 0
//! colourway<TAB>6df7e091 1a5e6fbf 39 06 00
//! mat<TAB>c69879c5 0 bc4a00
//! 9d40f390 44e21c90
//! ```
//!
//! A `slot` line starts a slot. Inside it `model`, `height`, `size`, `slider`, `face`, `eye`,
//! `haircol`, `colourway` and `mat` lines are optional, and every other line is a piece, `item pack`
//! in hex. Version 1 and 2 files still read. A file of a newer version than `VERSION` is refused,
//! never half-read, so an old build cannot damage slots a newer one wrote. `;` lines are comments.

use crate::appearance::{Appearance, MAX_FACE_SLIDERS, MAX_HAIR_COL, MAX_MAT_OVERRIDES};
use crate::colourway::{Colourway, MAX_ENTRIES as MAX_COLOURWAYS};
use crate::outfit::{Outfit, Piece, MAX_PIECES};

pub const VERSION: u32 = 3;
/// Limits that keep a hostile or broken file from exhausting memory or time inside the title process.
pub const MAX_SLOTS: usize = 1000;
pub const MAX_LINE: usize = 1024;
const MAGIC: &str = "cac-outfits";

#[derive(Debug, PartialEq, Eq)]
pub enum StoreError {
    /// No `cac-outfits N` first line.
    NotAnOutfitFile,
    /// File version is newer than this build reads.
    UnsupportedVersion(u32),
    /// Malformed line (1-based).
    BadLine(usize),
    /// A slot name used twice.
    DuplicateSlot(String),
    /// A line longer than `MAX_LINE`, more than `MAX_SLOTS` slots, or more pieces or sliders in one
    /// slot than the limits allow (1-based line).
    TooLarge(usize),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SlotBook {
    slots: Vec<(String, Appearance)>,
}

/// Names are one line without tabs; control characters become spaces, ends are trimmed.
fn clean(name: &str) -> String {
    name.chars().map(|c| if c.is_control() { ' ' } else { c }).collect::<String>().trim().to_string()
}

fn parse_hex_u32(s: &str) -> Option<u32> {
    (!s.is_empty() && s.len() <= 8 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| u32::from_str_radix(s, 16).ok())
        .flatten()
}

fn parse_hex_u8(s: &str) -> Option<u8> {
    (!s.is_empty() && s.len() <= 2 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .then(|| u8::from_str_radix(s, 16).ok())
        .flatten()
}

fn parse_rgb_hex(s: &str) -> Option<[u8; 3]> {
    if s.len() != 6 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    Some([
        u8::from_str_radix(&s[0..2], 16).ok()?,
        u8::from_str_radix(&s[2..4], 16).ok()?,
        u8::from_str_radix(&s[4..6], 16).ok()?,
    ])
}

impl SlotBook {
    pub fn new() -> SlotBook {
        SlotBook::default()
    }

    pub fn entries(&self) -> &[(String, Appearance)] {
        &self.slots
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub fn get(&self, name: &str) -> Option<&Appearance> {
        let name = clean(name);
        self.slots.iter().find(|(n, _)| *n == name).map(|(_, a)| a)
    }

    /// Saves under `name`, replacing a slot of that name in place. False when the name is empty.
    /// The model name is cleaned the same way as slot names.
    pub fn set(&mut self, name: &str, mut look: Appearance) -> bool {
        let name = clean(name);
        if name.is_empty()
            || look.outfit.len() > MAX_PIECES
            || look.face_sliders.len() > MAX_FACE_SLIDERS
            || look.hair_col.len() > MAX_HAIR_COL
            || look.colourways.len() > MAX_COLOURWAYS
            || look.mat_overrides.len() > MAX_MAT_OVERRIDES
        {
            return false;
        }
        if self.slots.len() >= MAX_SLOTS && !self.slots.iter().any(|(n, _)| *n == name) {
            return false;
        }
        look.model = look.model.map(|m| clean(&m)).filter(|m| !m.is_empty());
        look.body_size = look.body_size.filter(|s| s.is_finite() && *s > 0.0);
        let mut clean_face: Vec<(String, f32)> = Vec::with_capacity(look.face_sliders.len());
        for (k, v) in look.face_sliders {
            let k = clean(&k);
            if !k.is_empty() && !k.chars().any(char::is_whitespace) && v.is_finite() {
                if let Some(slot) = clean_face.iter_mut().find(|(ek, _)| *ek == k) {
                    slot.1 = v;
                } else {
                    clean_face.push((k, v));
                }
            }
        }
        look.face_sliders = clean_face;
        look.hair_col = look.hair_col.into_iter().map(|h| clean(&h)).filter(|h| !h.is_empty()).collect();
        let mut clean_cw: Vec<(u32, Colourway)> = Vec::with_capacity(look.colourways.len());
        for (item, cw) in look.colourways {
            if cw.palette == 0 {
                continue;
            }
            if let Some(slot) = clean_cw.iter_mut().find(|(i, _)| *i == item) {
                slot.1 = cw;
            } else {
                clean_cw.push((item, cw));
            }
        }
        look.colourways = clean_cw;
        let mut clean_mat: Vec<(u32, u8, [u8; 3])> = Vec::with_capacity(look.mat_overrides.len());
        for (item, part, rgb) in look.mat_overrides {
            if let Some(slot) = clean_mat.iter_mut().find(|(i, p, _)| *i == item && *p == part) {
                slot.2 = rgb;
            } else {
                clean_mat.push((item, part, rgb));
            }
        }
        look.mat_overrides = clean_mat;
        match self.slots.iter_mut().find(|(n, _)| *n == name) {
            Some(slot) => slot.1 = look,
            None => self.slots.push((name, look)),
        }
        true
    }

    pub fn serialize(&self) -> String {
        let mut out = format!("{MAGIC} {VERSION}\n");
        for (name, look) in &self.slots {
            out.push_str(&format!("slot\t{name}\n"));
            if let Some(m) = &look.model {
                out.push_str(&format!("model\t{m}\n"));
            }
            if let Some(h) = look.height_cm {
                out.push_str(&format!("height\t{h}\n"));
            }
            if let Some(s) = look.body_size {
                if s.is_finite() && s > 0.0 {
                    out.push_str(&format!("size\t{s}\n"));
                }
            }
            for (id, v) in look.sliders() {
                out.push_str(&format!("slider\t{id:08x} {v}\n"));
            }
            for (k, v) in &look.face_sliders {
                out.push_str(&format!("face\t{k} {v}\n"));
            }
            if let Some([r, g, b]) = look.eye_rgb {
                out.push_str(&format!("eye\t{r:02x}{g:02x}{b:02x}\n"));
            }
            for hc in &look.hair_col {
                out.push_str(&format!("haircol\t{hc}\n"));
            }
            for (item, cw) in &look.colourways {
                out.push_str(&format!("colourway\t{item:08x} {:08x} {:02x} {:02x} {:02x}\n", cw.palette, cw.rows[0], cw.rows[1], cw.rows[2]));
            }
            for (item, part, [r, g, b]) in &look.mat_overrides {
                out.push_str(&format!("mat\t{item:08x} {part} {r:02x}{g:02x}{b:02x}\n"));
            }
            for p in look.outfit.pieces() {
                out.push_str(&format!("{:08x} {:08x}\n", p.item, p.pack));
            }
        }
        out
    }

    pub fn parse(text: &str) -> Result<SlotBook, StoreError> {
        let mut lines = text.lines().enumerate().map(|(n, l)| (n + 1, l.trim_end_matches('\r')))
            .filter(|(_, l)| !l.trim().is_empty() && !l.starts_with(';'));
        let (_, head) = lines.next().ok_or(StoreError::NotAnOutfitFile)?;
        let version = head
            .strip_prefix(MAGIC)
            .and_then(|r| r.trim().parse::<u32>().ok())
            .ok_or(StoreError::NotAnOutfitFile)?;
        if version > VERSION {
            return Err(StoreError::UnsupportedVersion(version));
        }
        let mut book = SlotBook::new();
        // Name, the look built so far, and its pieces (the outfit is built once at the end).
        let mut current: Option<(String, Appearance, Vec<Piece>)> = None;
        let finish = |book: &mut SlotBook, slot: Option<(String, Appearance, Vec<Piece>)>| -> Result<(), StoreError> {
            if let Some((name, mut look, pieces)) = slot {
                if book.slots.iter().any(|(n, _)| *n == name) {
                    return Err(StoreError::DuplicateSlot(name));
                }
                look.outfit = Outfit::from_pieces(pieces);
                book.slots.push((name, look));
            }
            Ok(())
        };
        for (n, line) in lines {
            if line.len() > MAX_LINE {
                return Err(StoreError::TooLarge(n));
            }
            if let Some(name) = line.strip_prefix("slot\t") {
                finish(&mut book, current.take())?;
                if book.slots.len() >= MAX_SLOTS {
                    return Err(StoreError::TooLarge(n));
                }
                let name = clean(name);
                if name.is_empty() {
                    return Err(StoreError::BadLine(n));
                }
                current = Some((name, Appearance::new(), Vec::new()));
                continue;
            }
            let (_, look, pieces) = current.as_mut().ok_or(StoreError::BadLine(n))?;
            if version >= 2 {
                if let Some(m) = line.strip_prefix("model\t") {
                    let m = clean(m);
                    if m.is_empty() || look.model.is_some() {
                        return Err(StoreError::BadLine(n));
                    }
                    look.model = Some(m);
                    continue;
                }
                if let Some(h) = line.strip_prefix("height\t") {
                    let ok = look.height_cm.is_none() && h.trim().parse::<f32>().is_ok_and(|h| look.set_height(h));
                    if !ok {
                        return Err(StoreError::BadLine(n));
                    }
                    continue;
                }
                if let Some(s) = line.strip_prefix("slider\t") {
                    let mut it = s.split_whitespace();
                    let id = it.next().and_then(|x| u32::from_str_radix(x, 16).ok());
                    let value = it.next().and_then(|x| x.parse::<f32>().ok());
                    if look.sliders().len() >= crate::appearance::MAX_SLIDERS {
                        return Err(StoreError::TooLarge(n));
                    }
                    match (id, value, it.next()) {
                        (Some(id), Some(v), None) if look.slider(id).is_none() && look.set_slider(id, v) => {}
                        _ => return Err(StoreError::BadLine(n)),
                    }
                    continue;
                }
            }
            if version >= 3 {
                if let Some(s) = line.strip_prefix("size\t") {
                    let ok = look.body_size.is_none() && s.trim().parse::<f32>().is_ok_and(|v| look.set_body_size(v));
                    if !ok {
                        return Err(StoreError::BadLine(n));
                    }
                    continue;
                }
                if let Some(f) = line.strip_prefix("face\t") {
                    if look.face_sliders.len() >= MAX_FACE_SLIDERS {
                        return Err(StoreError::TooLarge(n));
                    }
                    let mut it = f.split_whitespace();
                    let key = it.next();
                    let value = it.next().and_then(|x| x.parse::<f32>().ok());
                    match (key, value, it.next()) {
                        (Some(k), Some(v), None)
                            if v.is_finite()
                                && !k.chars().any(char::is_control)
                                && !look.face_sliders.iter().any(|(ek, _)| ek == k) =>
                        {
                            look.face_sliders.push((k.to_string(), v));
                        }
                        _ => return Err(StoreError::BadLine(n)),
                    }
                    continue;
                }
                if let Some(e) = line.strip_prefix("eye\t") {
                    if look.eye_rgb.is_some() {
                        return Err(StoreError::BadLine(n));
                    }
                    let Some(rgb) = parse_rgb_hex(e.trim()) else {
                        return Err(StoreError::BadLine(n));
                    };
                    look.eye_rgb = Some(rgb);
                    continue;
                }
                if let Some(hc) = line.strip_prefix("haircol\t") {
                    if look.hair_col.len() >= MAX_HAIR_COL {
                        return Err(StoreError::TooLarge(n));
                    }
                    let hc = clean(hc);
                    if hc.is_empty() {
                        return Err(StoreError::BadLine(n));
                    }
                    look.hair_col.push(hc);
                    continue;
                }
                if let Some(c) = line.strip_prefix("colourway\t") {
                    if look.colourways.len() >= MAX_COLOURWAYS {
                        return Err(StoreError::TooLarge(n));
                    }
                    let mut it = c.split_whitespace();
                    let item = it.next().and_then(parse_hex_u32);
                    let pal = it.next().and_then(parse_hex_u32);
                    let r0 = it.next().and_then(parse_hex_u8);
                    let r1 = it.next().and_then(parse_hex_u8);
                    let r2 = it.next().and_then(parse_hex_u8);
                    match (item, pal, r0, r1, r2, it.next()) {
                        (Some(item), Some(pal), Some(r0), Some(r1), Some(r2), None)
                            if pal != 0 && !look.colourways.iter().any(|(i, _)| *i == item) =>
                        {
                            look.colourways.push((item, Colourway { palette: pal, rows: [r0, r1, r2] }));
                        }
                        _ => return Err(StoreError::BadLine(n)),
                    }
                    continue;
                }
                if let Some(m) = line.strip_prefix("mat\t") {
                    if look.mat_overrides.len() >= MAX_MAT_OVERRIDES {
                        return Err(StoreError::TooLarge(n));
                    }
                    let mut it = m.split_whitespace();
                    let item = it.next().and_then(parse_hex_u32);
                    let part = it.next().and_then(|x| (!x.starts_with('+')).then(|| x.parse::<u8>().ok()).flatten());
                    let rgb = it.next().and_then(parse_rgb_hex);
                    match (item, part, rgb, it.next()) {
                        (Some(item), Some(part), Some(rgb), None)
                            if !look.mat_overrides.iter().any(|(i, p, _)| *i == item && *p == part) =>
                        {
                            look.mat_overrides.push((item, part, rgb));
                        }
                        _ => return Err(StoreError::BadLine(n)),
                    }
                    continue;
                }
            }
            let mut it = line.split_whitespace().map(|x| u32::from_str_radix(x, 16));
            match (it.next(), it.next(), it.next()) {
                (Some(Ok(item)), Some(Ok(pack)), None) => {
                    if pieces.len() >= MAX_PIECES {
                        return Err(StoreError::TooLarge(n));
                    }
                    pieces.push(Piece { item, pack });
                }
                _ => return Err(StoreError::BadLine(n)),
            }
        }
        finish(&mut book, current)?;
        Ok(book)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn look(items: &[u32]) -> Appearance {
        let mut a = Appearance::new();
        a.outfit = Outfit::from_pieces(items.iter().map(|&i| Piece::new(i)));
        a
    }

    fn full() -> Appearance {
        let mut a = look(&[0x9d40f390, 0xc84d8134]);
        a.outfit = Outfit::from_pieces([Piece::new(1), Piece { item: 5, pack: 0xdead_beef }]);
        a.model = Some("cs_vicki".into());
        assert!(a.set_height(171.5));
        assert!(a.set_slider(0x2a, 0.75));
        assert!(a.set_slider(0x10, -0.1));
        a
    }

    #[test]
    fn names_and_models_are_cleaned_so_files_stay_parsable() {
        let mut b = SlotBook::new();
        let mut a = look(&[1]);
        a.model = Some("bad\tmodel\nname".into());
        b.set("bad\tname\nwith lines", a);
        let back = SlotBook::parse(&b.serialize()).unwrap();
        assert_eq!(back, b);
        assert_eq!(back.get("bad name with lines").unwrap().model.as_deref(), Some("bad model name"));
    }

    #[test]
    fn version_1_files_still_read() {
        let b = SlotBook::parse("cac-outfits 1\nslot\told\n0000000a 0000000b\n").unwrap();
        assert_eq!(b.get("old").unwrap().outfit.pieces(), &[Piece { item: 0xa, pack: 0xb }]);
        assert_eq!(b.get("old").unwrap().model, None);
        // v2 keywords are not special in a v1 file: they are malformed pieces.
        assert_eq!(SlotBook::parse("cac-outfits 1\nslot\tx\nmodel\ty\n"), Err(StoreError::BadLine(3)));
    }

    #[test]
    fn v3_round_trip_keeps_all_extended_fields() {
        let mut a = full();
        assert!(a.set_body_size(1.075));
        a.face_sliders = vec![("eye_s".into(), 0.08), ("head_w".into(), -0.05)];
        a.eye_rgb = Some([0x2e, 0x6c, 0xc8]);
        a.hair_col = vec![
            "0 1 200 80 60 0 45 70 85 0".into(),
            "1 1 30 90 50 1 15 60 70 25".into(),
        ];
        a.colourways = vec![
            (0x6df7_e091, Colourway { palette: 0x1a5e_6fbf, rows: [0x39, 0x06, 0x00] }),
            (0x4084_05aa, Colourway { palette: 0x1a5e_6fbf, rows: [0xe9, 0x00, 0x64] }),
        ];
        a.mat_overrides = vec![
            (0xc698_79c5, 0, [0xbc, 0x4a, 0x00]),
            (0xc698_79c5, 20, [0x11, 0x22, 0x33]),
        ];
        let mut b = SlotBook::new();
        assert!(b.set("Full v3", a.clone()));
        let text = b.serialize();
        assert!(text.starts_with("cac-outfits 3\n"));
        assert!(text.contains("size\t1.075\n"));
        assert!(text.contains("face\teye_s 0.08\n"));
        assert!(text.contains("eye\t2e6cc8\n"));
        assert!(text.contains("haircol\t0 1 200 80 60 0 45 70 85 0\n"));
        assert!(text.contains("colourway\t6df7e091 1a5e6fbf 39 06 00\n"));
        assert!(text.contains("mat\tc69879c5 0 bc4a00\n"));
        let back = SlotBook::parse(&text).unwrap();
        assert_eq!(back, b);
        assert_eq!(back.get("Full v3"), Some(&a));
        assert_eq!(back.entries().len(), 1);
    }

    #[test]
    fn version_2_files_still_read_and_reject_v3_keywords() {
        let v2 = "cac-outfits 2\nslot\told\nmodel\tcs_vicki\nheight\t170.5\nslider\t0000002a 0.5\n0000000a 0000000b\n";
        let b = SlotBook::parse(v2).unwrap();
        let old = b.get("old").unwrap();
        assert_eq!(old.model.as_deref(), Some("cs_vicki"));
        assert_eq!(old.height_cm, Some(170.5));
        assert_eq!(old.sliders(), &[(0x2a, 0.5)]);
        assert_eq!(old.outfit.pieces(), &[Piece { item: 0xa, pack: 0xb }]);
        for line in [
            "size\t1.05",
            "face\teye_s 0.1",
            "eye\t2e6cc8",
            "haircol\t0 1 200 80 60",
            "colourway\t6df7e091 1a5e6fbf 39 06 00",
            "mat\tc69879c5 0 bc4a00",
        ] {
            let text = format!("cac-outfits 2\nslot\tx\n{line}\n");
            assert_eq!(SlotBook::parse(&text), Err(StoreError::BadLine(3)), "{line}");
        }
    }
}
