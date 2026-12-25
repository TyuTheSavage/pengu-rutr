//! Item imagery for the clothing browser (UI-SPEC 4, "Imagery"): typed pictures and variation swatches per exact
//! catalog item id, baked offline by `tools/thumbs/bake.py` into two local files that are never shipped:
//!
//! - `thumbs-atlas.bin`: `b"VWTHUMB1"`, then little-endian u32 `card_px`, `card_count`, `swatch_px`, `swatch_count`,
//!   then `card_count` cells of `card_px * card_px * 4` bytes and `swatch_count` cells of `swatch_px * swatch_px * 4`
//!   bytes (RGBA, straight alpha, row-major). The length must match the header exactly.
//! - `thumbs-index.tsv`: `item(8 hex) TAB card(cell or -) TAB swatch(cell or -) TAB colour(RRGGBBAA or -) TAB
//!   card_type TAB swatch_type TAB card_src TAB card_sha256 TAB card_from(8 hex or -)` then provenance columns the UI
//!   does not read; `#` comment lines. A row whose first field is `cat:<category>` names that category's art (a card
//!   cell): a grey game icon for the whole category, drawn like a glyph, never as a picture of an item.
//!
//! Format 2 (`VWTHUMB2`, `tools/thumbs/FORMAT.md`) is read too: card cells are `card_w x card_h` (about 4:5), a third
//! pool of square pattern cells (`pattern_px`, one pattern texture at a scale where the motif reads, seamless when the
//! index says `tile`) and 19 index columns, among them `card_verified`, `card_render`, `pattern`, `swatch_verified` and `colour_verified`. Format 1
//! (square card cells, no pattern cells) keeps loading. A format 2 row is checked against the baker's guarantees:
//! 19 fields, `card_verified` exactly when there is a card, `swatch_verified` exactly when there is a swatch or pattern
//! cell, `colour_verified` exactly when there is a colour (a colour the baker marks `no` contradicts its label and is
//! dropped: the chip and medallion use the label colour), `card_render` exactly for a garment render, `pattern` only
//! with a pattern-texture swatch, nothing shared except a garment icon or a mesh-only render (and then unverified).
//!
//! Every image has one of five types ([`ImageKind`]) and each type has one presentation:
//! - garment render (`garment-render`, card cells, format 2): the garment drawn from its real mesh (with its material:
//!   `mesh-material`, or without: `mesh-only`), the card's plate picture. A mesh-only render may be shared like an icon.
//! - garment icon (`garment-icon`, card cells): a picture of the garment itself, the card's plate picture. The only
//!   other type that may belong to another item: the baker shares it inside verified mesh/split base groups only and
//!   names the source item in `card_from`.
//! - print artwork (`print-artwork`, card or swatch cells): the variation's own print, a fabric panel on the plate and
//!   a fabric crop in chips. A row whose print comes from another item is refused.
//! - pattern texture (`pattern-texture`, swatch cells): the variation's own fabric pattern, the medallion and chip fill.
//! - solid colour (`colour` column): the exact game colour, the medallion and chip fill when there is no swatch cell.
//!
//! An index without the type columns (baked before 2026-12-09) is refused as a whole: re-bake it.
//! Both files are hostile input: sizes, counts, cell numbers and line lengths are bounded, every error names the line,
//! and a bad file loads nothing (the browser keeps its category glyphs and procedural chips). Lookups are by exact
//! item id only; nothing is guessed from names and nothing is borrowed from another variation here.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::Path;
use std::sync::{Arc, Mutex};

use crate::canvas::Color;

pub const MAGIC: &[u8; 8] = b"VWTHUMB1";
/// Format 2: rectangular card cells and a pattern cell pool (`tools/thumbs/FORMAT.md`).
pub const MAGIC2: &[u8; 8] = b"VWTHUMB2";
/// Format 3: format 2 with the card cells stored as QOI images, decoded lazily (`Atlas::card_cell`).
pub const MAGIC3: &[u8; 8] = b"VWTHUMB3";
/// Decoded card cells kept (an LRU; about 8 MB at 80x100).
pub const CARD_CACHE: usize = 256;
/// Index columns a format 2 item row must have.
pub const COLUMNS2: usize = 19;
/// Largest atlas file accepted (the baker refuses to write a bigger one).
pub const MAX_ATLAS_BYTES: usize = 128 * 1024 * 1024;
/// Largest index file accepted.
pub const MAX_INDEX_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_CELLS: u32 = 65_536;
pub const MAX_ROWS: usize = 200_000;
pub const MAX_LINE: usize = 4096;
pub const MIN_PX: u32 = 8;
pub const MAX_PX: u32 = 256;
/// Longest category name in a `cat:` row, in bytes.
pub const MAX_CATEGORY: usize = 128;
pub const ATLAS_FILE: &str = "thumbs-atlas.bin";
pub const INDEX_FILE: &str = "thumbs-index.tsv";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AtlasError {
    /// 0 for the atlas file, else the index line (1-based).
    pub line: usize,
    pub what: &'static str,
}

/// A borrowed RGBA picture (straight alpha, row-major, `w * h * 4` bytes).
#[derive(Clone, Copy, Debug)]
pub struct ImageRef<'a> {
    pub w: u32,
    pub h: u32,
    pub rgba: &'a [u8],
}

/// An owned RGBA card picture (shared pixels: a decoded cell comes from the cache).
#[derive(Clone, Debug)]
pub struct CardImg {
    pub w: u32,
    pub h: u32,
    pub rgba: Arc<[u8]>,
}

impl CardImg {
    pub fn view(&self) -> ImageRef<'_> {
        ImageRef { w: self.w, h: self.h, rgba: &self.rgba }
    }
}

/// Lazily decoded card cells (format 3), least recently used out first. A cell that fails to decode is remembered
/// (logged once) and draws nothing.
#[derive(Default)]
struct Cache(Mutex<CacheInner>);
#[derive(Default)]
struct CacheInner {
    map: HashMap<u32, Arc<[u8]>>,
    order: VecDeque<u32>,
    bad: HashSet<u32>,
    decodes: u64,
}
impl Clone for Cache {
    fn clone(&self) -> Cache {
        Cache::default()
    }
}
impl std::fmt::Debug for Cache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Cache")
    }
}

#[derive(Clone, Debug, Default)]
pub struct Atlas {
    card_w: u32,
    card_h: u32,
    swatch_px: u32,
    pattern_px: u32,
    /// Formats 1 and 2: the raw card cells. Format 3: empty.
    cards: Vec<Arc<[u8]>>,
    /// Format 3: (offset into `blobs`, length) per card cell, and the QOI blobs.
    table: Vec<(usize, usize)>,
    blobs: Vec<u8>,
    cache: Cache,
    swatches: Vec<u8>,
    patterns: Vec<u8>,
    card_count: u32,
    swatch_count: u32,
    pattern_count: u32,
    format2: bool,
    format3: bool,
    index: HashMap<u32, Entry>,
    /// `has_renders` answer, computed once when the index is parsed.
    has_renders: bool,
    categories: HashMap<String, u32>,
}

/// The four image types (UI-SPEC 4, "Imagery"), each with its own presentation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageKind {
    /// The garment drawn from its real mesh (format 2): with its material, or mesh-only (then see `Picture::mesh_only`).
    GarmentRender,
    /// The garment itself: the card's plate picture. May be shared inside a verified mesh/split base.
    GarmentIcon,
    /// The variation's own print: a fabric panel on the plate, a fabric crop in chips. Never shared.
    PrintArtwork,
    /// The variation's own fabric pattern: the medallion and chip fill. Never shared.
    PatternTexture,
    /// The variation's exact game colour: the medallion and chip fill without a swatch cell.
    SolidColour,
}

impl ImageKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ImageKind::GarmentRender => "garment-render",
            ImageKind::GarmentIcon => "garment-icon",
            ImageKind::PrintArtwork => "print-artwork",
            ImageKind::PatternTexture => "pattern-texture",
            ImageKind::SolidColour => "solid-colour",
        }
    }
    pub fn parse(s: &str) -> Option<ImageKind> {
        [ImageKind::GarmentRender, ImageKind::GarmentIcon, ImageKind::PrintArtwork, ImageKind::PatternTexture, ImageKind::SolidColour].into_iter().find(|k| k.as_str() == s)
    }
}

/// A typed picture of one item. `shared_from` is the item a shared garment icon came from (never set for another type).
#[derive(Clone, Debug)]
pub struct Picture {
    pub img: CardImg,
    pub kind: ImageKind,
    pub shared_from: Option<u32>,
    /// The index vouches for this picture (the item's own picture from a verified source). `false` for a shared
    /// picture, an unverified render, and anything format 1 shared: the plate marks it as an approximation.
    pub verified: bool,
    /// A garment render without the item's material (a shape only: its colour or print is not shown by it).
    pub mesh_only: bool,
    /// The baker flagged this render as suspect (`card_suspect`); the reason is `Atlas::suspect_reason`. Only a
    /// suspect render gets the "approx." tag. `verified` is unaffected: a render that is not suspect is not verified.
    pub suspect: bool,
    /// An untinted second layer (`card_sock`, column 20: the sock of a mesh-only shoe render), same size and fit as
    /// `img`; drawn over it after the shape tint, so the sock keeps its own colour. Only on a mesh-only render.
    pub sock: Option<CardImg>,
    /// A head capture taken with the close hair-card camera (`capture_cache::head_framed`): the head already fills the
    /// card, so the browser draws it as it is (no head window zoom, which was for the older, wider head cards).
    pub head_framed: bool,
}

/// A variation's own pattern texture at reading scale (format 2). `tile`: one whole seamless period, so it may be
/// repeated edge to edge; else a window that must be clipped, never repeated.
#[derive(Clone, Copy, Debug)]
pub struct PatternRef<'a> {
    pub img: ImageRef<'a>,
    pub tile: bool,
}

/// What a card's plate shows for its shown variation.
#[derive(Clone, Debug)]
pub enum Plate<'a> {
    /// The garment icon or render (own, or shared inside a verified base) is fitted, aspect kept, in the plate's
    /// picture square.
    Icon(Picture),
    /// The variation's own print fills the plate as a fabric panel, with its exact chip as a badge.
    Print(Picture),
    /// The variation's own pattern texture fills the plate (no garment picture of its own to show).
    Pattern(PatternRef<'a>),
    /// No picture: a medallion filled with the variation's exact chip (pattern texture, print crop, colour or label).
    Medallion,
}

#[derive(Clone, Debug)]
struct Entry {
    card: Option<(u32, ImageKind)>,
    swatch: Option<(u32, ImageKind)>,
    colour: Option<Color>,
    shared_from: Option<u32>,
    verified: bool,
    mesh_only: bool,
    pattern: Option<(u32, bool)>,
    swatch_verified: bool,
    colour_dropped: bool,
    /// `card_suspect` (column 19, garment renders only): why the baker doubts this render.
    suspect: Option<Box<str>>,
    /// `card_sock` (column 20, mesh-only garment renders only): the card cell of the untinted sock layer.
    sock: Option<u32>,
}

const LEGACY: &str = "untyped index (baked before image types): re-bake it";

fn err(line: usize, what: &'static str) -> AtlasError {
    AtlasError { line, what }
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

impl Atlas {
    /// Parses the atlas bytes and the index text. Every cell number the index names must exist.
    pub fn parse(bin: &[u8], index: &str) -> Result<Atlas, AtlasError> {
        if bin.len() > MAX_ATLAS_BYTES {
            return Err(err(0, "atlas too big"));
        }
        if index.len() > MAX_INDEX_BYTES {
            return Err(err(0, "index too big"));
        }
        if bin.len() < 24 || (&bin[..8] != MAGIC && &bin[..8] != MAGIC2 && &bin[..8] != MAGIC3) {
            return Err(err(0, "not a thumbs atlas"));
        }
        let format3 = &bin[..8] == MAGIC3;
        let format2 = format3 || &bin[..8] == MAGIC2;
        let ok = |v: u32| (MIN_PX..=MAX_PX).contains(&v);
        let (card_w, card_h, card_count, swatch_px, swatch_count, pattern_px, pattern_count, head) = if format2 {
            if bin.len() < 36 {
                return Err(err(0, "not a thumbs atlas"));
            }
            (u32_at(bin, 8), u32_at(bin, 12), u32_at(bin, 16), u32_at(bin, 20), u32_at(bin, 24), u32_at(bin, 28), u32_at(bin, 32), 36usize)
        } else {
            (u32_at(bin, 8), u32_at(bin, 8), u32_at(bin, 12), u32_at(bin, 16), u32_at(bin, 20), MIN_PX, 0, 24usize)
        };
        if !ok(card_w) || !ok(card_h) || !ok(swatch_px) || !ok(pattern_px) {
            return Err(err(0, "cell size out of range"));
        }
        if card_count > MAX_CELLS || swatch_count > MAX_CELLS || pattern_count > MAX_CELLS {
            return Err(err(0, "too many cells"));
        }
        let section = |w: u32, h: u32, n: u32| (w as usize * h as usize * 4).checked_mul(n as usize).ok_or(err(0, "size overflow"));
        let swatch_bytes = section(swatch_px, swatch_px, swatch_count)?;
        let pattern_bytes = section(pattern_px, pattern_px, pattern_count)?;
        let mut a = Atlas {
            card_w,
            card_h,
            swatch_px,
            pattern_px,
            card_count,
            swatch_count,
            pattern_count,
            format2,
            format3,
            ..Atlas::default()
        };
        if format3 {
            // head, the card table, the swatch and pattern cells, then the QOI blobs
            let table_end = (card_count as usize * 8).checked_add(head).ok_or(err(0, "size overflow"))?;
            let blobs_at = table_end.checked_add(swatch_bytes).and_then(|n| n.checked_add(pattern_bytes)).ok_or(err(0, "size overflow"))?;
            if blobs_at > bin.len() {
                return Err(err(0, "atlas length does not match its header"));
            }
            for k in 0..card_count as usize {
                let (off, len) = (u32_at(bin, head + k * 8) as usize, u32_at(bin, head + k * 8 + 4) as usize);
                let end = off.checked_add(len).ok_or(err(0, "card cell outside the file"))?;
                if off < blobs_at || end > bin.len() || len < QOI_MIN {
                    return Err(err(0, "card cell outside the file"));
                }
                a.table.push((off - blobs_at, len));
            }
            a.swatches = bin[table_end..table_end + swatch_bytes].to_vec();
            a.patterns = bin[table_end + swatch_bytes..blobs_at].to_vec();
            a.blobs = bin[blobs_at..].to_vec();
        } else {
            let card_bytes = section(card_w, card_h, card_count)?;
            let total = card_bytes.checked_add(swatch_bytes).and_then(|n| n.checked_add(pattern_bytes)).and_then(|n| n.checked_add(head)).ok_or(err(0, "size overflow"))?;
            if total != bin.len() {
                return Err(err(0, "atlas length does not match its header"));
            }
            let n = (card_w * card_h * 4) as usize;
            a.cards = (0..card_count as usize).map(|c| Arc::from(&bin[head + c * n..head + (c + 1) * n])).collect();
            a.swatches = bin[head + card_bytes..head + card_bytes + swatch_bytes].to_vec();
            a.patterns = bin[head + card_bytes + swatch_bytes..].to_vec();
        }
        let index = index.strip_prefix('\u{feff}').unwrap_or(index);
        let mut rows = 0usize;
        for (n, line) in index.lines().enumerate() {
            let line = line.trim_end_matches('\r');
            if line.len() > MAX_LINE {
                return Err(err(n + 1, "line too long"));
            }
            if line.trim().is_empty() || line.starts_with('#') {
                continue;
            }
            rows += 1;
            if rows > MAX_ROWS {
                return Err(err(n + 1, "too many rows"));
            }
            let f: Vec<&str> = line.splitn(COLUMNS2 + 2, '\t').collect();
            if f.len() < 3 {
                return Err(err(n + 1, "fewer than 3 fields"));
            }
            let cell = |s: &str, count: u32| -> Result<Option<u32>, AtlasError> {
                let s = s.trim();
                if s == "-" || s.is_empty() {
                    return Ok(None);
                }
                if s.len() > 6 || !s.bytes().all(|c| c.is_ascii_digit()) {
                    return Err(err(n + 1, "bad cell number"));
                }
                let v: u32 = s.parse().map_err(|_| err(n + 1, "bad cell number"))?;
                if v >= count {
                    return Err(err(n + 1, "cell number past the atlas"));
                }
                Ok(Some(v))
            };
            if let Some(name) = f[0].strip_prefix("cat:") {
                let name = name.trim();
                if name.is_empty() || name.len() > MAX_CATEGORY || name.chars().any(|c| c.is_control()) {
                    return Err(err(n + 1, "bad category name"));
                }
                let Some(c) = cell(f[1], card_count)? else { return Err(err(n + 1, "category row without a card cell")) };
                a.categories.entry(name.to_string()).or_insert(c);
                continue;
            }
            let item_hash = |s: &str| -> Result<u32, AtlasError> {
                let hex = s.trim();
                let hex = hex.strip_prefix("0x").or_else(|| hex.strip_prefix("0X")).unwrap_or(hex);
                if hex.is_empty() || hex.len() > 8 || !hex.bytes().all(|c| c.is_ascii_hexdigit()) {
                    return Err(err(n + 1, "bad item hash"));
                }
                u32::from_str_radix(hex, 16).map_err(|_| err(n + 1, "bad item hash"))
            };
            let id = item_hash(f[0])?;
            let card = cell(f[1], card_count)?;
            let swatch = cell(f[2], swatch_count)?;
            let colour = match f.get(3).map(|s| s.trim()).unwrap_or("-") {
                "-" | "" => None,
                s if s.len() == 8 && s.bytes().all(|c| c.is_ascii_hexdigit()) => {
                    let v = u32::from_str_radix(s, 16).map_err(|_| err(n + 1, "bad colour"))?;
                    // drawn opaque: a chip is a colour sample, not a see-through layer
                    Some(Color::rgb(v >> 8))
                }
                _ => return Err(err(n + 1, "bad colour")),
            };
            // the type of each cell: required for every cell, refused where it would mean the wrong presentation. A value
            // that is no image type at all is an index from before image types (provenance text in this column)
            let kind = |k: usize, present: bool, allowed: &[ImageKind]| -> Result<Option<ImageKind>, AtlasError> {
                let s = f.get(k).map(|s| s.trim()).unwrap_or("");
                match (present, s) {
                    (false, "" | "-") => Ok(None),
                    (false, _) => Err(err(n + 1, if ImageKind::parse(s).is_some() { "image type without a cell" } else { LEGACY })),
                    (true, "" | "-") => Err(err(n + 1, "cell without an image type")),
                    (true, s) => match ImageKind::parse(s) {
                        Some(t) if allowed.contains(&t) => Ok(Some(t)),
                        Some(_) => Err(err(n + 1, "image type not allowed for this cell")),
                        None => Err(err(n + 1, LEGACY)),
                    },
                }
            };
            if format2 && f.len() < COLUMNS2 {
                return Err(err(n + 1, "fewer than 19 fields"));
            }
            let card_allowed: &[ImageKind] = if format2 { &[ImageKind::GarmentRender, ImageKind::GarmentIcon, ImageKind::PrintArtwork] } else { &[ImageKind::GarmentIcon, ImageKind::PrintArtwork] };
            let card_kind = kind(4, card.is_some(), card_allowed)?;
            let swatch_kind = kind(5, swatch.is_some(), &[ImageKind::PatternTexture, ImageKind::PrintArtwork])?;
            let from = match f.get(8).map(|s| s.trim()).unwrap_or("-") {
                "-" | "" => None,
                s => Some(item_hash(s)?),
            };
            let shared_from = from.filter(|&f| f != id);
            let (mut verified, mut mesh_only, mut pattern) = (shared_from.is_none(), false, None);
            let (mut swatch_verified, mut colour, mut colour_dropped, mut suspect) = (true, colour, false, None);
            let mut sock = None;
            if format2 {
                let word = |k: usize| f[k].trim();
                verified = match (card.is_some(), word(12)) {
                    (true, "yes") => true,
                    (true, "no") => false,
                    (false, "-" | "") => false,
                    _ => return Err(err(n + 1, "bad card_verified")),
                };
                mesh_only = match (card_kind == Some(ImageKind::GarmentRender), word(13)) {
                    (true, "mesh-material") => false,
                    (true, "mesh-only") => true,
                    (false, "-" | "") => false,
                    _ => return Err(err(n + 1, "bad card_render")),
                };
                swatch_verified = match (swatch.is_some() || !matches!(f[14].trim(), "-" | ""), word(17)) {
                    (true, "yes") => true,
                    (true, "no") => false,
                    (false, "-" | "") => true,
                    _ => return Err(err(n + 1, "bad swatch_verified")),
                };
                match (colour.is_some(), word(18)) {
                    (true, "yes") | (false, "-" | "") => {}
                    (true, "no") => {
                        // the stored colour contradicts the variation's label: not drawn, the label colour is used
                        colour = None;
                        colour_dropped = true;
                    }
                    _ => return Err(err(n + 1, "bad colour_verified")),
                }
                // column 19 (optional: a 19-column index is valid): the reason a garment render is suspect, or `-`
                match f.get(19).map(|s| s.trim()).unwrap_or("-") {
                    "" | "-" => {}
                    why if card_kind == Some(ImageKind::GarmentRender) && !why.chars().any(|c| c.is_control()) => suspect = Some(why.into()),
                    _ => return Err(err(n + 1, "bad card_suspect")),
                }
                // column 20 (optional: 19- and 20-column indexes are valid): the card cell of the untinted sock layer, or `-`
                match f.get(20).map(|s| s.trim()).unwrap_or("-") {
                    "" | "-" => {}
                    _ if !(card_kind == Some(ImageKind::GarmentRender) && mesh_only) => return Err(err(n + 1, "card_sock only on a mesh-only render")),
                    _ => sock = Some(cell(f[20], card_count)?.ok_or(err(n + 1, "bad cell number"))?),
                }
                if shared_from.is_some() && verified {
                    return Err(err(n + 1, "a shared picture cannot be verified"));
                }
                match word(14) {
                    "-" | "" => {}
                    _ => {
                        let c = cell(f[14], pattern_count)?.ok_or(err(n + 1, "bad cell number"))?;
                        if swatch_kind != Some(ImageKind::PatternTexture) {
                            return Err(err(n + 1, "pattern cell without a pattern texture"));
                        }
                        let tile = match word(15).split_whitespace().nth(1) {
                            Some("tile") => true,
                            Some("crop") => false,
                            _ => return Err(err(n + 1, "bad pattern source")),
                        };
                        pattern = Some((c, tile));
                    }
                }
            }
            let may_share = match card_kind {
                Some(ImageKind::GarmentIcon) => true,
                Some(ImageKind::GarmentRender) => mesh_only,
                _ => false,
            };
            if shared_from.is_some() && !may_share {
                // only a garment icon (or, format 2, a mesh-only render) may come from another item; a print, a
                // pattern or a render with its material always belongs to the variation
                return Err(err(n + 1, if format2 { "only a garment icon or a mesh-only render may come from another item" } else { "only a garment icon may come from another item" }));
            }
            // first row wins, like the catalog
            a.index.entry(id).or_insert(Entry { card: card.zip(card_kind), swatch: swatch.zip(swatch_kind), colour, shared_from, verified, mesh_only, pattern, swatch_verified, colour_dropped, suspect, sock });
        }
        a.has_renders = a.index.values().any(|e| matches!(e.card, Some((_, ImageKind::GarmentRender))));
        Ok(a)
    }

    /// Reads `thumbs-atlas.bin` and `thumbs-index.tsv` from `dir` (read-only, size-checked before reading).
    pub fn load_dir(dir: &Path) -> Result<Atlas, String> {
        let read = |name: &str, max: usize| -> Result<Vec<u8>, String> {
            let path = dir.join(name);
            let len = std::fs::metadata(&path).map_err(|e| format!("{name}: {e}"))?.len();
            if len > max as u64 {
                return Err(format!("{name}: {len} bytes is over the {max} byte limit"));
            }
            std::fs::read(&path).map_err(|e| format!("{name}: {e}"))
        };
        let bin = read(ATLAS_FILE, MAX_ATLAS_BYTES)?;
        let idx = read(INDEX_FILE, MAX_INDEX_BYTES)?;
        let idx = String::from_utf8(idx).map_err(|_| format!("{INDEX_FILE}: not UTF-8"))?;
        Atlas::parse(&bin, &idx).map_err(|e| if e.line == 0 { format!("{ATLAS_FILE}: {}", e.what) } else { format!("{INDEX_FILE} line {}: {}", e.line, e.what) })
    }

    /// The atlas is format 2 (rectangular card cells, pattern cells).
    pub fn is_format2(&self) -> bool {
        self.format2
    }
    /// Items with a row in the index.
    pub fn len(&self) -> usize {
        self.index.len()
    }
    /// No item rows and no category art.
    pub fn is_empty(&self) -> bool {
        self.index.is_empty() && self.categories.is_empty()
    }
    pub fn cell_counts(&self) -> (u32, u32) {
        (self.card_count, self.swatch_count)
    }

    /// The card picture of exactly this item (garment icon or its print), if the atlas has one.
    pub fn card(&self, item: u32) -> Option<CardImg> {
        self.picture(item).map(|p| p.img)
    }

    /// The typed card picture of exactly this item: its garment icon (own, or shared by the baker inside a verified
    /// mesh/split base: `shared_from`) or its own print artwork.
    pub fn picture(&self, item: u32) -> Option<Picture> {
        let e = self.index.get(&item)?;
        let (c, kind) = e.card?;
        Some(Picture { head_framed: false, img: self.card_cell(c)?, kind, shared_from: e.shared_from, verified: e.verified && e.shared_from.is_none(), mesh_only: e.mesh_only, suspect: e.suspect.is_some(), sock: e.sock.and_then(|k| self.card_cell(k)) })
    }

    /// Card cell `c`: a raw cell (formats 1, 2) or the lazily decoded QOI blob (format 3, through the LRU cache).
    /// `None` for a blob that does not decode (logged once; the card then draws nothing for it).
    fn card_cell(&self, c: u32) -> Option<CardImg> {
        let (w, h) = (self.card_w, self.card_h);
        if !self.format3 {
            return Some(CardImg { w, h, rgba: self.cards.get(c as usize)?.clone() });
        }
        let &(off, len) = self.table.get(c as usize)?;
        let mut cache = self.cache.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(px) = cache.map.get(&c) {
            let px = px.clone();
            if let Some(i) = cache.order.iter().position(|&x| x == c) {
                cache.order.remove(i);
            }
            cache.order.push_back(c);
            return Some(CardImg { w, h, rgba: px });
        }
        if cache.bad.contains(&c) {
            return None;
        }
        match qoi_decode(&self.blobs[off..off + len], w, h) {
            Ok(px) => {
                let px: Arc<[u8]> = Arc::from(px);
                cache.decodes += 1;
                cache.map.insert(c, px.clone());
                cache.order.push_back(c);
                while cache.order.len() > CARD_CACHE {
                    if let Some(old) = cache.order.pop_front() {
                        cache.map.remove(&old);
                    }
                }
                Some(CardImg { w, h, rgba: px })
            }
            Err(e) => {
                eprintln!("thumbs: card cell {c} does not decode ({e}): drawn without a picture");
                cache.bad.insert(c);
                None
            }
        }
    }

    /// Why the baker flagged this item's garment render as suspect (`card_suspect`), if it did.
    pub fn suspect_reason(&self, item: u32) -> Option<&str> {
        self.index.get(&item)?.suspect.as_deref()
    }

    /// The atlas holds garment renders (any row with a `garment-render` card): the browser then says so.
    pub fn has_renders(&self) -> bool {
        self.has_renders
    }

    /// How many card cells were decoded so far (format 3; tests and timing).
    pub fn decode_count(&self) -> u64 {
        self.cache.0.lock().unwrap_or_else(|e| e.into_inner()).decodes
    }

    /// Cells in the decoded-cell cache right now.
    pub fn cached_cells(&self) -> usize {
        self.cache.0.lock().unwrap_or_else(|e| e.into_inner()).map.len()
    }

    /// The atlas is format 3 (QOI card cells, decoded lazily).
    pub fn is_format3(&self) -> bool {
        self.format3
    }

    /// The title's swatch colour for exactly this item (opaque), if the index has one.
    pub fn colour(&self, item: u32) -> Option<Color> {
        self.index.get(&item)?.colour
    }

    /// The index vouches for this item's swatch and pattern cells (`swatch_verified`); `false`: laid on graphite or
    /// otherwise approximate. Format 1 and an item without such cells: `true` (nothing to doubt).
    pub fn swatch_verified(&self, item: u32) -> bool {
        self.index.get(&item).is_none_or(|e| e.swatch_verified)
    }

    /// The baker marked this item's stored colour `colour_verified no` (it contradicts its label): `colour` returns
    /// `None` for it and the label colour is drawn.
    pub fn colour_dropped(&self, item: u32) -> bool {
        self.index.get(&item).is_some_and(|e| e.colour_dropped)
    }

    /// The category's art (a white mask of a grey game icon, to be tinted like a glyph), if any. It stands for the
    /// category and is never shown as a picture of an item.
    pub fn category(&self, name: &str) -> Option<CardImg> {
        self.categories.get(name).and_then(|&c| self.card_cell(c))
    }

    /// Categories with art.
    pub fn category_count(&self) -> usize {
        self.categories.len()
    }

    /// The swatch cell (a round crop of the item's own pattern texture or print, alpha-masked to a disc) of exactly
    /// this item, if any.
    pub fn swatch(&self, item: u32) -> Option<ImageRef<'_>> {
        let (c, _) = self.index.get(&item)?.swatch?;
        let n = (self.swatch_px * self.swatch_px * 4) as usize;
        let c = c as usize;
        Some(ImageRef { w: self.swatch_px, h: self.swatch_px, rgba: &self.swatches[c * n..(c + 1) * n] })
    }

    /// The pattern cell of exactly this item (format 2): its own pattern texture at reading scale, opaque and square.
    pub fn pattern(&self, item: u32) -> Option<PatternRef<'_>> {
        let (c, tile) = self.index.get(&item)?.pattern?;
        let n = (self.pattern_px * self.pattern_px * 4) as usize;
        let c = c as usize;
        Some(PatternRef { img: ImageRef { w: self.pattern_px, h: self.pattern_px, rgba: &self.patterns[c * n..(c + 1) * n] }, tile })
    }

    /// Cell counts: cards, swatches, patterns.
    pub fn cell_counts3(&self) -> (u32, u32, u32) {
        (self.card_count, self.swatch_count, self.pattern_count)
    }

    /// What exactly this item's chip shows: its swatch cell's type (pattern texture or print artwork), else
    /// `SolidColour` when the index has its colour; `None`: the label-guessed chip.
    pub fn chip_kind(&self, item: u32) -> Option<ImageKind> {
        let e = self.index.get(&item)?;
        e.swatch.map(|(_, k)| k).or(e.colour.map(|_| ImageKind::SolidColour))
    }

    /// The card picture for the shown variation: exactly that item's own typed picture, never another variation's.
    /// A picture the baker shared from another item (`shared_from`: a garment icon or a mesh-only render) is shown only
    /// when the source item is on this very card (`items`) AND the card has a verified base (`verified_base`: its
    /// model has a mesh/split base); a name-only group shares nothing. `None`: no picture for this variation.
    pub fn card_for(&self, items: &[u32], shown: usize, verified_base: bool) -> Option<Picture> {
        let p = self.picture(*items.get(shown)?)?;
        match p.shared_from {
            None => Some(p),
            Some(from) if verified_base && (p.kind == ImageKind::GarmentIcon || (p.kind == ImageKind::GarmentRender && p.mesh_only)) && items.contains(&from) => Some(p),
            Some(_) => None,
        }
    }

    /// What the plate shows for the shown variation (see [`Plate`]): its picture; else its own pattern cell; else a
    /// medallion.
    pub fn plate_for<'a>(&'a self, items: &[u32], shown: usize, verified_base: bool) -> Plate<'a> {
        match self.card_for(items, shown, verified_base) {
            Some(p) if p.kind == ImageKind::PrintArtwork => Plate::Print(p),
            Some(p) => Plate::Icon(p),
            None => match items.get(shown).and_then(|&i| self.pattern(i)) {
                Some(pt) => Plate::Pattern(pt),
                None => Plate::Medallion,
            },
        }
    }
}

/// Builds an atlas file in memory (tests and tools): `cards` and `swatches` are whole cells of the given sizes.
pub fn encode(card_px: u32, cards: &[Vec<u8>], swatch_px: u32, swatches: &[Vec<u8>]) -> Vec<u8> {
    let mut b = MAGIC.to_vec();
    for v in [card_px, cards.len() as u32, swatch_px, swatches.len() as u32] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    for c in cards.iter().chain(swatches) {
        b.extend_from_slice(c);
    }
    b
}

/// Builds a format 2 atlas file in memory (tests and tools).
pub fn encode2(card_w: u32, card_h: u32, cards: &[Vec<u8>], swatch_px: u32, swatches: &[Vec<u8>], pattern_px: u32, patterns: &[Vec<u8>]) -> Vec<u8> {
    let mut b = MAGIC2.to_vec();
    for v in [card_w, card_h, cards.len() as u32, swatch_px, swatches.len() as u32, pattern_px, patterns.len() as u32] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    for c in cards.iter().chain(swatches).chain(patterns) {
        b.extend_from_slice(c);
    }
    b
}

/// Smallest valid QOI blob: header, no pixels, end marker.
const QOI_MIN: usize = 14 + 8;

/// A strict QOI decoder (RGBA, 4 channels): the header (`qoif`, big-endian width and height that must equal `w` and
/// `h`, channels 4, colorspace 0 or 1), every op bounds-checked, exactly `w * h` pixels and then exactly the 8-byte
/// end marker. Returns straight RGBA bytes. Never panics.
pub fn qoi_decode(b: &[u8], w: u32, h: u32) -> Result<Vec<u8>, &'static str> {
    if b.len() < QOI_MIN || &b[..4] != b"qoif" {
        return Err("not a QOI image");
    }
    let be = |at: usize| u32::from_be_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
    if be(4) != w || be(8) != h {
        return Err("QOI size differs from the cell size");
    }
    if b[12] != 4 || b[13] > 1 {
        return Err("QOI channels or colorspace not supported");
    }
    let total = (w as usize).checked_mul(h as usize).ok_or("QOI size overflow")?;
    let end = b.len() - 8;
    if b[end..] != [0, 0, 0, 0, 0, 0, 0, 1] {
        return Err("QOI end marker missing");
    }
    // one data byte yields at most 62 pixels: a size the data cannot fill is refused before anything is allocated
    if total > (end - 14).saturating_mul(62) {
        return Err("QOI data ends early");
    }
    let mut out = Vec::with_capacity(total * 4);
    let mut index = [[0u8; 4]; 64];
    let mut px = [0u8, 0, 0, 255];
    let mut pos = 14;
    let mut n = 0usize;
    let hash = |p: [u8; 4]| (p[0] as usize * 3 + p[1] as usize * 5 + p[2] as usize * 7 + p[3] as usize * 11) % 64;
    while n < total {
        let Some(&op) = b[..end].get(pos) else { return Err("QOI data ends early") };
        pos += 1;
        let mut run = 1usize;
        match op {
            0xFE => {
                let Some(c) = b[..end].get(pos..pos + 3) else { return Err("QOI data ends early") };
                px = [c[0], c[1], c[2], px[3]];
                pos += 3;
            }
            0xFF => {
                let Some(c) = b[..end].get(pos..pos + 4) else { return Err("QOI data ends early") };
                px = [c[0], c[1], c[2], c[3]];
                pos += 4;
            }
            _ => match op >> 6 {
                0 => px = index[(op & 63) as usize],
                1 => {
                    px[0] = px[0].wrapping_add(((op >> 4) & 3).wrapping_sub(2));
                    px[1] = px[1].wrapping_add(((op >> 2) & 3).wrapping_sub(2));
                    px[2] = px[2].wrapping_add((op & 3).wrapping_sub(2));
                }
                2 => {
                    let Some(&b2) = b[..end].get(pos) else { return Err("QOI data ends early") };
                    pos += 1;
                    let dg = (op & 63).wrapping_sub(32);
                    px[0] = px[0].wrapping_add(dg.wrapping_sub(8).wrapping_add(b2 >> 4));
                    px[1] = px[1].wrapping_add(dg);
                    px[2] = px[2].wrapping_add(dg.wrapping_sub(8).wrapping_add(b2 & 15));
                }
                _ => run = (op & 63) as usize + 1,
            },
        }
        if run > total - n {
            return Err("QOI has more pixels than the cell");
        }
        index[hash(px)] = px;
        for _ in 0..run {
            out.extend_from_slice(&px);
        }
        n += run;
    }
    if pos != end {
        return Err("QOI has data after the last pixel");
    }
    Ok(out)
}

/// A QOI encoder (tests and tools): straight RGBA `w * h * 4` bytes in, a standard QOI image out.
pub fn qoi_encode(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    let mut o = b"qoif".to_vec();
    o.extend_from_slice(&w.to_be_bytes());
    o.extend_from_slice(&h.to_be_bytes());
    o.extend_from_slice(&[4, 0]);
    let mut index = [[0u8; 4]; 64];
    let mut prev = [0u8, 0, 0, 255];
    let mut run = 0u8;
    let n = rgba.len() / 4;
    for i in 0..n {
        let p = [rgba[i * 4], rgba[i * 4 + 1], rgba[i * 4 + 2], rgba[i * 4 + 3]];
        if p == prev {
            run += 1;
            if run == 62 || i == n - 1 {
                o.push(0xC0 | (run - 1));
                run = 0;
            }
            continue;
        }
        if run > 0 {
            o.push(0xC0 | (run - 1));
            run = 0;
        }
        let k = (p[0] as usize * 3 + p[1] as usize * 5 + p[2] as usize * 7 + p[3] as usize * 11) % 64;
        if index[k] == p {
            o.push(k as u8);
        } else {
            index[k] = p;
            if p[3] == prev[3] {
                let (dr, dg, db) = (p[0].wrapping_sub(prev[0]) as i8, p[1].wrapping_sub(prev[1]) as i8, p[2].wrapping_sub(prev[2]) as i8);
                let (drg, dbg) = (dr.wrapping_sub(dg), db.wrapping_sub(dg));
                if (-2..=1).contains(&dr) && (-2..=1).contains(&dg) && (-2..=1).contains(&db) {
                    o.push(0x40 | ((dr + 2) as u8) << 4 | ((dg + 2) as u8) << 2 | (db + 2) as u8);
                } else if (-32..=31).contains(&dg) && (-8..=7).contains(&drg) && (-8..=7).contains(&dbg) {
                    o.push(0x80 | (dg + 32) as u8);
                    o.push(((drg + 8) as u8) << 4 | (dbg + 8) as u8);
                } else {
                    o.extend_from_slice(&[0xFE, p[0], p[1], p[2]]);
                }
            } else {
                o.extend_from_slice(&[0xFF, p[0], p[1], p[2], p[3]]);
            }
        }
        prev = p;
    }
    o.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 1]);
    o
}

/// Builds a format 3 atlas file in memory (tests and tools): `cards` are whole raw RGBA cells (`card_w * card_h * 4`),
/// stored as QOI; swatches and patterns are raw.
pub fn encode3(card_w: u32, card_h: u32, cards: &[Vec<u8>], swatch_px: u32, swatches: &[Vec<u8>], pattern_px: u32, patterns: &[Vec<u8>]) -> Vec<u8> {
    let blobs: Vec<Vec<u8>> = cards.iter().map(|c| qoi_encode(card_w, card_h, c)).collect();
    encode3_blobs(card_w, card_h, &blobs, swatch_px, swatches, pattern_px, patterns)
}

/// Like [`encode3`] with the card blobs given as they are (to test bad ones).
pub fn encode3_blobs(card_w: u32, card_h: u32, blobs: &[Vec<u8>], swatch_px: u32, swatches: &[Vec<u8>], pattern_px: u32, patterns: &[Vec<u8>]) -> Vec<u8> {
    let mut b = MAGIC3.to_vec();
    for v in [card_w, card_h, blobs.len() as u32, swatch_px, swatches.len() as u32, pattern_px, patterns.len() as u32] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    let fixed: usize = 36 + blobs.len() * 8 + swatches.iter().chain(patterns).map(|c| c.len()).sum::<usize>();
    let mut at = fixed;
    for c in blobs {
        b.extend_from_slice(&(at as u32).to_le_bytes());
        b.extend_from_slice(&(c.len() as u32).to_le_bytes());
        at += c.len();
    }
    for c in swatches.iter().chain(patterns) {
        b.extend_from_slice(c);
    }
    for c in blobs {
        b.extend_from_slice(c);
    }
    b
}
