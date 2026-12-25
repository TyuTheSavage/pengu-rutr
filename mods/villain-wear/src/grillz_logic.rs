//! Custom colored grillz + unwearable template grillz fix, pure logic.
//!
//! Clean-room Rust implementation using verified GTA VI 1.0.2.1 kit store & grillz material sets
//! (with female/male material-set & palette constants from `iMex6K/ExtendedShops` v1.1.2, GPL-3.0).
//!
//! - Template grillz (`0x3B367C8F` fr1_001, `0x9CB0EAB2` mr1_001) ship with non-empty `+0x60`
//!   choice lists and unset `0xFFFFFF` tint bytes, making them invisible/unwearable. Patching
//!   clears the 16-byte choice list at `part + 0x60`, copies the 24-byte material set (`+0x10`)
//!   and 4-byte palette name (`+0x40`) from real grillz (`0x5E8B3D38` / `0x11E6C54D`), zeroes
//!   `record + 0x54`, and sets `record + 0x1C = 0x2071BB12` + valid 3-byte tint at `record + 0x20`.
//! - Cross-body grillz draw black when using the other body's material set; `material_set_valid`
//!   and `fallback_material_set` enforce a valid set for the target grill model.
//! - Custom grillz tint (`+0x20` 3-byte RGB override) can be set via config (`grillz_tint = RRGGBB`)
//!   or live from UI/controls (`grillz::set_custom_tint`).

/// Kit store 0 global RVA (`0x30` B per store: `+0x10` records `0x58` B, `+0x18` groups, `+0x20` Swiss groups `0xD0` B).
pub const RVA_KIT_STORES: usize = 0x0AB5_66C0;
pub const REC_STRIDE: usize = 0x58;
pub const PART_STRIDE: usize = 0xB8;
pub const SWISS_GROUP_STRIDE: usize = 0xD0;

/// Record offsets.
pub const REC_ELEM_COUNT_OFF: usize = 0x0C;
pub const REC_ELEM_PTR_OFF: usize = 0x10;
pub const REC_TINT_FIELD_OFF: usize = 0x1C;
pub const REC_TINT_OFF: usize = 0x20;
pub const REC_EXTRA_ZERO_OFF: usize = 0x54;

/// 184-byte part offsets.
pub const PART_MODEL_OFF: usize = 0x08;
pub const PART_MAT_SET_OFF: usize = 0x10; // 24 bytes (3 x u64)
pub const PART_PALETTE_OFF: usize = 0x40; // 4 bytes (u32)
pub const PART_CHOICE_LIST_OFF: usize = 0x60; // 16 bytes

/// Unwearable template grillz kits and their real donor kits.
pub const TEMPLATE_GRILL_F: u32 = 0x3B36_7C8F; // teethaccsgrills_fr1_001
pub const TEMPLATE_GRILL_M: u32 = 0x9CB0_EAB2; // teethaccsgrills_mr1_001
pub const DONOR_GRILL_F: u32 = 0x5E8B_3D38;
pub const DONOR_GRILL_M: u32 = 0x11E6_C54D;

static TINT_REV: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn tint_revision() -> u64 {
    TINT_REV.load(std::sync::atomic::Ordering::Acquire)
}

pub fn bump_tint_revision() {
    TINT_REV.fetch_add(1, std::sync::atomic::Ordering::Release);
}

pub fn is_recolorable_grill(item: u32) -> bool {
    matches!(item, TEMPLATE_GRILL_F | TEMPLATE_GRILL_M | DONOR_GRILL_F | DONOR_GRILL_M)
}

pub const GRILL_MODEL_F: u64 = 0x9B29_D574_E588_E437;
pub const GRILL_MODEL_M: u64 = 0x2767_914A_D41E_AA07;

pub const GRILL_TINT_FIELD: u32 = 0x2071_BB12;
pub const UNSET_TINT_MASK: u32 = 0x00FF_FFFF;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrillLookSpec {
    pub template_kit: u32,
    pub donor_kit: u32,
    pub model: u64,
    pub real_set: [u64; 3],
    pub palette: u32,
    pub default_tint: u32,
}

pub const GRILL_SPECS: [GrillLookSpec; 2] = [
    GrillLookSpec {
        template_kit: TEMPLATE_GRILL_F,
        donor_kit: DONOR_GRILL_F,
        model: GRILL_MODEL_F,
        real_set: [0xDB74_B933_26BE_AF3F, 0xA78A_ABBD_B5A0_E71C, 0x0DD8_0127_9524_C8B5],
        palette: 0xC318_70ED,
        default_tint: 0x003B_1D3B,
    },
    GrillLookSpec {
        template_kit: TEMPLATE_GRILL_M,
        donor_kit: DONOR_GRILL_M,
        model: GRILL_MODEL_M,
        real_set: [0x010B_EF70_1CBA_F3B7, 0xA529_55A3_D3F2_EC50, 0x9C4A_156D_17A1_BE32],
        palette: 0xD23C_8F39,
        default_tint: 0x003F_1D3B,
    },
];

pub const VALID_FEMALE_SETS: [u64; 3] = [
    0xDB74_B933_26BE_AF3F,
    0x6EB9_DCFF_A44D_73E3,
    0xD228_8F45_8AC8_C7E2,
];
pub const VALID_MALE_SETS: [u64; 2] = [
    0x010B_EF70_1CBA_F3B7,
    0xD228_8F45_8AC8_C7E2,
];

/// Returns `true` if `material_hash` (first u64 of the 24-byte material set) renders properly on `model`.
pub fn material_set_valid(model: u64, material_hash: u64) -> bool {
    match model {
        GRILL_MODEL_F => VALID_FEMALE_SETS.contains(&material_hash),
        GRILL_MODEL_M => VALID_MALE_SETS.contains(&material_hash),
        _ => true,
    }
}

/// Packs an RGB triple into the 3-byte tint word stored at `record + 0x20`.
pub fn pack_tint_rgb(rgb: [u8; 3]) -> u32 {
    u32::from(rgb[0]) | (u32::from(rgb[1]) << 8) | (u32::from(rgb[2]) << 16)
}

pub fn unpack_tint_rgb(word: u32) -> [u8; 3] {
    [(word & 0xFF) as u8, ((word >> 8) & 0xFF) as u8, ((word >> 16) & 0xFF) as u8]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GrillzConfig {
    pub fix_templates: bool,
    pub custom_tint: Option<[u8; 3]>,
}

impl Default for GrillzConfig {
    fn default() -> Self {
        Self { fix_templates: true, custom_tint: None }
    }
}

pub fn parse_hex_rgb(s: &str) -> Option<[u8; 3]> {
    let s = s.trim().trim_start_matches('#').trim_start_matches("0x").trim_start_matches("0X");
    if s.len() != 6 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let r = u8::from_str_radix(&s[0..2], 16).ok()?;
    let g = u8::from_str_radix(&s[2..4], 16).ok()?;
    let b = u8::from_str_radix(&s[4..6], 16).ok()?;
    Some([r, g, b])
}

pub fn parse_config(cfg_text: &str) -> (GrillzConfig, Vec<String>) {
    let mut cfg = GrillzConfig::default();
    let mut warns = Vec::new();
    for raw in cfg_text.lines() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let Some((k, v)) = trimmed.split_once('=') else { continue };
        let key = k.trim().to_ascii_lowercase();
        let val = v.trim().split(" #").next().unwrap_or("").trim();
        match key.as_str() {
            "grillz_fix" => match val.to_ascii_lowercase().as_str() {
                "" | "on" | "true" | "1" => cfg.fix_templates = true,
                "off" | "false" | "0" => cfg.fix_templates = false,
                other => warns.push(format!("grillz_fix = {other}: not on|off; on")),
            },
            "grillz_tint" => match val.to_ascii_lowercase().as_str() {
                "" | "off" | "none" => cfg.custom_tint = None,
                _ => match parse_hex_rgb(val) {
                    Some(rgb) => cfg.custom_tint = Some(rgb),
                    None => warns.push(format!("grillz_tint = {val}: expected RRGGBB or off")),
                },
            },
            _ => {}
        }
    }
    (cfg, warns)
}

/// Scans Swiss-table groups (`0xD0` B each: 16 control bytes + 16 slots of `{u32 hash, u32 record_idx, u32}`)
/// and returns the record index for `target_key`.
pub fn find_in_swiss_groups(groups: &[u8], target_key: u32) -> Option<u32> {
    let n_groups = groups.len() / SWISS_GROUP_STRIDE;
    for gi in 0..n_groups {
        let grp = &groups[gi * SWISS_GROUP_STRIDE..(gi + 1) * SWISS_GROUP_STRIDE];
        for i in 0..16 {
            if grp[i] & 0x80 != 0 {
                continue;
            }
            let off = 0x10 + i * 12;
            let h = u32::from_le_bytes(grp[off..off + 4].try_into().ok()?);
            if h == target_key {
                let idx = u32::from_le_bytes(grp[off + 4..off + 8].try_into().ok()?);
                return Some(idx);
            }
        }
    }
    None
}

/// Computes the patched record tint fields `(tint_field, tint_word, zero_54)` for a template or custom-tinted grill.
pub fn resolve_record_tint(
    current_tint: u32,
    spec_default_tint: u32,
    custom_tint: Option<[u8; 3]>,
) -> Option<(u32, u32)> {
    if let Some(rgb) = custom_tint {
        return Some((GRILL_TINT_FIELD, pack_tint_rgb(rgb)));
    }
    if (current_tint & UNSET_TINT_MASK) == UNSET_TINT_MASK {
        return Some((GRILL_TINT_FIELD, spec_default_tint));
    }
    None
}
