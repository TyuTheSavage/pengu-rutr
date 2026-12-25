//! Fur-mask texture colours: zone colours for M6 (`73a62cb1`), M7 (`86d1eaad`), M9 (`e97fe5f6`)
//! and "4" (`b6f2da7a`), and an eye colour for those and Cat (`f253ef95`) / Fox (`c69879c5`),
//! drawn into the masks' diffuse textures via PengVIn ABI v1.1 `host.gpu_ext().tex_*`.
//!
//! The colours live in the same book as the map-19 part colours (`villain-wear-mat-colours.txt`,
//! `MatOverrideBook`), under part ids the map-19 worker never writes: [`PART_ZONES`] (Main, Accent, Trim) and
//! [`PART_EYE`]. On unless `texture_override = off` in villain-wear-render.txt.

/// Swappable painted-eye style stamped into a mask's eye UV box (matches PengVIn host ABI `u8`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EyeStyle {
    #[default]
    Default = 0,
    Star = 1,
    Heart = 2,
    Round = 3,
}

impl EyeStyle {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Star,
            2 => Self::Heart,
            3 => Self::Round,
            _ => Self::Default,
        }
    }
}

/// Static 1.0.2.1 fur-mask texture definition (item ID, texture name hash, label, default eye stamp).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaskDef {
    pub item: u32,
    pub name_hash: u64,
    pub label: &'static str,
    pub default_stamp: Option<EyeStyle>,
}

/// The 6 supported fur masks (exact 1.0.2.1 item IDs, name hashes, labels, and default stamps).
pub const MASKS: [MaskDef; 6] = [
    MaskDef {
        item: 0xf253_ef95,
        name_hash: 0x535c_c4de_b6bb_ec59,
        label: "Cat",
        default_stamp: None,
    },
    MaskDef {
        item: 0xc698_79c5,
        name_hash: 0xe2d4_03b6_9a71_23dd,
        label: "Fox",
        default_stamp: None,
    },
    MaskDef {
        item: 0xb6f2_da7a,
        name_hash: 0x43c1_bfcb_eefc_5ec2,
        label: "4",
        default_stamp: None,
    },
    MaskDef {
        item: 0x73a6_2cb1,
        name_hash: 0xfac2_2274_869d_3941,
        label: "M6",
        default_stamp: None,
    },
    MaskDef {
        item: 0x86d1_eaad,
        name_hash: 0x13ae_82af_e572_136a,
        label: "M7",
        default_stamp: Some(EyeStyle::Star),
    },
    MaskDef {
        item: 0xe97f_e5f6,
        name_hash: 0x2e67_9672_2388_9f9d,
        label: "M9",
        default_stamp: Some(EyeStyle::Heart),
    },
];

/// Called once per overlay frame.
pub fn tick() {}

/// Book part ids of the texture zones Main, Accent, Trim (map-19 parts are 0..=7).
pub const PART_ZONES: [u8; 3] = [16, 17, 18];
/// Book part id of the painted-eye colour.
pub const PART_EYE: u8 = 20;
/// Book part id of the swappable eye style (`[style_u8, 0, 0]`: 0=Default, 1=Star, 2=Heart, 3=Round).
pub const PART_EYE_STYLE: u8 = 21;

/// Reads `texture_override = on|off` (default off) and sets PengVIn's switch. Call before the title streams
/// textures (install).
pub fn configure(cfg_text: &str) {
    // on unless the config says `texture_override = off`: iris colours always work; a lead with no chosen colour keeps
    // the model's own eyes
    let on = crate::probe_logic::config_value(cfg_text, "texture_override").is_none_or(|v| !v.trim().eq_ignore_ascii_case("off"));
    if let Some(host) = crate::host() {
        host.gpu_ext().tex_set_enabled(on);
    }
    if on {
        crate::log("texture_override: on (fur mask zones and eye colours drawn into their textures)");
    }
}

/// One mask's zone colours and eye colour from a book lookup.
/// Fox (`c69879c5`) maps its parts 0..=2 (Main Fur, Cheeks & Brows, Muzzle & Ruff) into `5723.dds` so the solid mask
/// skin matches its strands; all other masks use texture zone parts 16..=18.
pub fn colours_of(get: impl Fn(u32, u8) -> Option<[u8; 3]>, item: u32) -> ([Option<[u8; 3]>; 3], Option<[u8; 3]>) {
    let parts = if item == 0xc698_79c5 { [0, 1, 2] } else { PART_ZONES };
    (parts.map(|p| get(item, p)), get(item, PART_EYE))
}

/// Hands every mask's colours and eye style in `get` to the texture override; changed ones are re-staged off the frame
/// thread. Gives the masks whose colours changed.
pub fn apply(get: impl Fn(u32, u8) -> Option<[u8; 3]>) -> usize {
    let Some(host) = crate::host() else {
        return 0;
    };
    let gpu = host.gpu_ext();
    if !gpu.tex_enabled() {
        return 0;
    }
    let mut changed = 0;
    for m in &MASKS {
        let (zones, eye) = colours_of(&get, m.item);
        let style = get(m.item, PART_EYE_STYLE)
            .map(|rgb| EyeStyle::from_u8(rgb[0]))
            .unwrap_or_else(|| m.default_stamp.unwrap_or(EyeStyle::Default));
        if gpu.tex_set_mask_colours_styled(m.name_hash, zones, eye, style as u8) {
            changed += 1;
            crate::log(&format!(
                "texture_override: {} ({:08x}) zones={zones:?} eye={eye:?} style={style:?}",
                m.label, m.item
            ));
        }
    }
    changed
}
