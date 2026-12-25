//! Live per-piece RGB garment dyeing: pure parameter-block builder, route classifier,
//! persistence format, and UI/DLL shared state.
//!
//! Adapted from Modmee Character Editor v0.37.1 (`garment_rgb.hpp`, `garment_rgb.inc`,
//! GPL-3.0-or-later, <https://github.com/Modmee/modmee-character-editor>).
//! Villain Wear — Copyright (c) 2026 Villain (Villain-GH), GPL-3.0-or-later.

use std::sync::{Mutex, MutexGuard};

/// Shader parameter key for `tiletint` read by the `0xf00`-byte material block builder (`+0x4d36f0`).
pub const TILE_KEY: u32 = 0xf574_261b;
/// Entries written on the `Forced` / `Bare` routes: 8 sub-materials x 4 tile colour entries.
pub const FORCED_SLOTS: usize = 32;
pub const MAX_PARAMS: usize = 512;
pub const PRESET_SIZE: usize = 0x1d8;
pub const TABLE_SIZE: usize = 0x100;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Parameter {
    pub key: u32,
    pub value: u32,
    pub layer: u8,
    pub part: u8,
    pub reserved: u16,
}

const _: () = assert!(std::mem::size_of::<Parameter>() == 12);

/// Dye route for a worn garment piece.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Route {
    /// Piece has a material preset with at least one live (alpha > 0) `tiletint` entry.
    #[default]
    Layered = 0,
    /// Piece has a material preset without a live `tiletint` entry; we inject 32 tile entries in a private copy.
    Forced = 1,
    /// Piece has no material preset at all; we build a private bare (or donor-borrowed) preset + 32 tile entries.
    Bare = 2,
}

impl Route {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Route::Layered),
            1 => Some(Route::Forced),
            2 => Some(Route::Bare),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Route::Layered => "Layered",
            Route::Forced => "Forced",
            Route::Bare => "Bare",
        }
    }
}

/// Swaps R and B channels between `0x00RRGGBB` and `0x00BBGGRR` (parameter value layout).
#[inline]
pub const fn unpack_rgb(v: u32) -> u32 {
    ((v & 0xff) << 16) | (v & 0xff00) | ((v >> 16) & 0xff)
}

#[inline]
pub const fn rgb_to_u32(rgb: [u8; 3]) -> u32 {
    ((rgb[0] as u32) << 16) | ((rgb[1] as u32) << 8) | (rgb[2] as u32)
}

#[inline]
pub const fn u32_to_rgb(v: u32) -> [u8; 3] {
    [((v >> 16) & 0xff) as u8, ((v >> 8) & 0xff) as u8, (v & 0xff) as u8]
}

/// True for a `tiletint` parameter with non-zero strength byte in a valid layer/part slot.
#[inline]
pub fn usable(p: &Parameter) -> bool {
    p.key == TILE_KEY && (p.value >> 24) != 0 && (p.layer <= 3 || p.layer == 255) && (p.part < 8 || p.part == 255)
}

/// True for any `tiletint` parameter in a valid layer/part slot regardless of strength byte.
#[inline]
pub fn tile_slot(p: &Parameter) -> bool {
    p.key == TILE_KEY && (p.layer <= 3 || p.layer == 255) && (p.part < 8 || p.part == 255)
}

/// Returns the starting RGB (`0x00RRGGBB`) for a piece, or `None` if uncolourable on `route`.
pub fn base_colour(params: &[Parameter], route: Route) -> Option<u32> {
    if let Some(p) = params.iter().find(|p| usable(p)) {
        return Some(unpack_rgb(p.value));
    }
    if route != Route::Forced && route != Route::Bare {
        return None;
    }
    match params.iter().find(|p| tile_slot(p)) {
        Some(p) => Some(unpack_rgb(p.value)),
        None => Some(0x808080),
    }
}

/// Builds the forced/bare parameter list: preserves all non-`tiletint` entries in ascending key order
/// and inserts 32 `tiletint` entries (`part 0..8` x `layer 0..4`) at `TILE_KEY`'s sorted position.
/// Returns `None` if the resulting list would exceed `MAX_PARAMS` (512).
pub fn with_block(input: &[Parameter], rgb: u32) -> Option<Vec<Parameter>> {
    if rgb > 0x00ff_ffff {
        return None;
    }
    let mut out = Vec::with_capacity(input.len() + FORCED_SLOTS);
    let mut at = 0usize;
    while at < input.len() && input[at].key < TILE_KEY {
        out.push(input[at]);
        at += 1;
    }
    let val = 0xff00_0000 | unpack_rgb(rgb);
    for part in 0..8u8 {
        for layer in 0..4u8 {
            out.push(Parameter { key: TILE_KEY, value: val, layer, part, reserved: 0 });
        }
    }
    for &p in &input[at..] {
        if p.key != TILE_KEY {
            out.push(p);
        }
    }
    (out.len() <= MAX_PARAMS).then_some(out)
}

/// Private copy of a garment's preset, parameter table, and parameter list passed to `+0x4d36f0`.
/// Never modifies the title's original preset or shared renderer allocations.
#[repr(C, align(16))]
pub struct PresetCopy {
    pub preset: [u8; PRESET_SIZE],
    pub table: [u8; TABLE_SIZE],
    pub params: Vec<Parameter>,
}

impl Default for PresetCopy {
    fn default() -> Self {
        Self { preset: [0u8; PRESET_SIZE], table: [0u8; TABLE_SIZE], params: Vec::new() }
    }
}

impl PresetCopy {
    /// Prepares a `Layered` or `Forced` private preset copy from raw preset & table bytes.
    pub fn prepare_preset(
        &mut self,
        route: Route,
        src_preset: &[u8; PRESET_SIZE],
        src_table: &[u8; TABLE_SIZE],
        orig_table_ptr: u64,
        orig_colours_ptr: u64,
        orig_flags: u32,
        orig_params: &[Parameter],
        rgb: u32,
    ) -> bool {
        if rgb > 0x00ff_ffff || orig_params.len() > MAX_PARAMS {
            return false;
        }
        let forced = route == Route::Forced;
        if !forced && orig_params.is_empty() {
            return false;
        }
        // Verify preset/table header pointers match snapshot
        let p_table = u64::from_le_bytes(src_preset[8..16].try_into().unwrap());
        let t_flags = u32::from_le_bytes(src_table[4..8].try_into().unwrap());
        let t_size = u32::from_le_bytes(src_table[0x7c..0x80].try_into().unwrap()) as usize;
        let t_colours = u64::from_le_bytes(src_table[0x80..0x88].try_into().unwrap());
        if p_table != orig_table_ptr || t_flags != orig_flags || t_size != orig_params.len() || t_colours != orig_colours_ptr {
            return false;
        }
        self.preset = *src_preset;
        self.table = *src_table;
        if forced {
            let Some(out) = with_block(orig_params, rgb) else { return false };
            self.params = out;
            let sz = self.params.len() as u32;
            self.table[0x7c..0x80].copy_from_slice(&sz.to_le_bytes());
        } else {
            self.params = orig_params.to_vec();
            let mut found = false;
            for p in &mut self.params {
                if usable(p) {
                    p.value = (p.value & 0xff00_0000) | unpack_rgb(rgb);
                    found = true;
                }
            }
            if !found {
                return false;
            }
        }
        self.rebind_pointers();
        true
    }

    /// Prepares a `Bare` private preset copy (zeroed or borrowed from a donor preset).
    pub fn prepare_bare(
        &mut self,
        donor: Option<(&[u8; PRESET_SIZE], &[u8; TABLE_SIZE], &[Parameter])>,
        rgb: u32,
    ) -> bool {
        if rgb > 0x00ff_ffff {
            return false;
        }
        self.preset.fill(0);
        self.table.fill(0);
        let donor_params: &[Parameter] = if let Some((dp, dt, dparams)) = donor {
            self.preset = *dp;
            self.table = *dt;
            dparams
        } else {
            &[]
        };
        let Some(out) = with_block(donor_params, rgb) else { return false };
        self.params = out;
        let sz = self.params.len() as u32;
        self.table[0x7c..0x80].copy_from_slice(&sz.to_le_bytes());
        self.rebind_pointers();
        true
    }

    /// Re-points `preset+8 -> &self.table` and `table+0x80 -> self.params.as_ptr()`.
    /// Must be called after `self` is in its final memory address before passing `preset_ptr()` to the title.
    pub fn rebind_pointers(&mut self) {
        let tbl_ptr = self.table.as_ptr() as usize as u64;
        let par_ptr = self.params.as_ptr() as usize as u64;
        self.preset[8..16].copy_from_slice(&tbl_ptr.to_le_bytes());
        self.table[0x80..0x88].copy_from_slice(&par_ptr.to_le_bytes());
    }

    pub fn preset_ptr(&self) -> usize {
        self.preset.as_ptr() as usize
    }
}

// ----------------------------------------------------------------------------------------------- persistence

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedDye {
    pub model: u64,
    pub item: u32,
    pub place: u32,
    pub flags: u32,
    pub route: Route,
    pub rgb: [u8; 3],
}

pub fn format_saved(entries: &[SavedDye]) -> String {
    let mut out = String::from("# Villain Wear garment dye colours\n# format: dye <model_hex> <item_hex> <place_hex> <flags_hex> <route> <rrggbb>\n");
    for e in entries {
        out.push_str(&format!(
            "dye {:016x} {:08x} {:08x} {:08x} {} {:02x}{:02x}{:02x}\n",
            e.model, e.item, e.place, e.flags, e.route as u8, e.rgb[0], e.rgb[1], e.rgb[2]
        ));
    }
    out
}

pub fn parse_saved(text: &str) -> Vec<SavedDye> {
    let mut out = Vec::new();
    for line in text.lines() {
        let parts: Vec<&str> = line.split('#').next().unwrap_or("").split_whitespace().collect();
        let [tag, m_s, it_s, pl_s, fl_s, rt_s, rgb_s] = parts[..] else { continue };
        if tag != "dye" || rgb_s.len() != 6 {
            continue;
        }
        let (Ok(model), Ok(item), Ok(place), Ok(flags), Ok(rt_u), Ok(rgb_u)) = (
            u64::from_str_radix(m_s, 16),
            u32::from_str_radix(it_s, 16),
            u32::from_str_radix(pl_s, 16),
            u32::from_str_radix(fl_s, 16),
            rt_s.parse::<u8>(),
            u32::from_str_radix(rgb_s, 16),
        ) else {
            continue;
        };
        let Some(route) = Route::from_u8(rt_u) else { continue };
        if model == 0 || item == 0 || item == u32::MAX {
            continue;
        }
        let entry = SavedDye { model, item, place, flags, route, rgb: u32_to_rgb(rgb_u) };
        out.retain(|e: &SavedDye| !(e.model == model && e.item == item && e.place == place && e.flags == flags && e.route == route));
        out.push(entry);
    }
    out
}

// ----------------------------------------------------------------------------------------------- shared UI/DLL state

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WornPieceInfo {
    pub slot: u32,
    pub item: u32,
    pub place: u32,
    pub label: String,
    pub route: Route,
    pub base_rgb: [u8; 3],
    pub dyed_rgb: Option<[u8; 3]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DyeAction {
    Set { slot: u32, item: u32, rgb: [u8; 3] },
    /// On the preview copy only, saved when the look is worn (Random's dyes, owner 12-17: they were saved at once).
    Try { slot: u32, item: u32, rgb: [u8; 3] },
    Restore { slot: u32, item: u32 },
    RestoreAll,
}

#[derive(Clone, Debug, Default)]
pub struct GarmentDyeShared {
    pub enabled: bool,
    pub pieces: Vec<WornPieceInfo>,
    pub selected: usize,
    pub rev: u64,
    pub pending: Option<DyeAction>,
    /// The tried dyes: Some(true) saves them (Wear), Some(false) drops them (not worn).
    pub trials: Option<bool>,
}

static SHARED: Mutex<GarmentDyeShared> = Mutex::new(GarmentDyeShared {
    enabled: false,
    pieces: Vec::new(),
    selected: 0,
    rev: 0,
    pending: None,
    trials: None,
});

pub fn lock() -> MutexGuard<'static, GarmentDyeShared> {
    SHARED.lock().unwrap_or_else(|e| e.into_inner())
}

/// UI: requests dyeing the selected piece to `rgb`.
pub fn ui_set_selected(rgb: [u8; 3]) -> bool {
    let mut g = lock();
    if !g.enabled || g.pieces.is_empty() {
        return false;
    }
    let idx = g.selected.min(g.pieces.len() - 1);
    let p = &mut g.pieces[idx];
    p.dyed_rgb = Some(rgb);
    let (slot, item) = (p.slot, p.item);
    g.pending = Some(DyeAction::Set { slot, item, rgb });
    g.rev += 1;
    true
}

/// UI: restores the selected piece to its stock colour.
pub fn ui_restore_selected() -> bool {
    let mut g = lock();
    if !g.enabled || g.pieces.is_empty() {
        return false;
    }
    let idx = g.selected.min(g.pieces.len() - 1);
    let p = &mut g.pieces[idx];
    p.dyed_rgb = None;
    let (slot, item) = (p.slot, p.item);
    g.pending = Some(DyeAction::Restore { slot, item });
    g.rev += 1;
    true
}

/// Quick garment dye swatches (name, RGB).
pub const PRESETS: [(&str, [u8; 3]); 12] = [
    ("Jet Black", [0x14, 0x14, 0x16]),
    ("Pure White", [0xee, 0xee, 0xf2]),
    ("Crimson", [0xc8, 0x1e, 0x28]),
    ("Hot Pink", [0xe8, 0x38, 0x98]),
    ("Sunset Orange", [0xe8, 0x6c, 0x18]),
    ("Gold", [0xdc, 0xb0, 0x24]),
    ("Emerald", [0x1e, 0x9c, 0x58]),
    ("Teal", [0x18, 0x98, 0xa8]),
    ("Royal Blue", [0x24, 0x54, 0xd8]),
    ("Violet", [0x78, 0x32, 0xc8]),
    ("Tan", [0xb8, 0x96, 0x6c]),
    ("Olive", [0x58, 0x68, 0x38]),
];
