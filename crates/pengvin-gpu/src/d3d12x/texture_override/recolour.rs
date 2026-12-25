//! The masks a recolour knows and the rules that recolour their texels.
//!
//! Every mask diffuse is a 1024x1024 BC1 chain of 9 levels (measured on the title's unpacked
//! files). Each level is recoloured from its own original texels, so the title's own mips are
//! kept rather than built again.
//!
//! Zone rules:
//! - `NativeMap` (M7 `86d1eaad`, BC1_UNORM): the texture is a zone map. R is zone 1 (Accent), B is
//!   zone 2 (Trim), the rest is zone 0 (Main); G carries the shading (about 114 everywhere on flat
//!   fur). A texel becomes `sum(w_i * colour_i) * G / 114`, with `w1 = R / 255`, `w2 = B / 255`,
//!   `w0 = 1 - w1 - w2`; a zone with no colour keeps its texel.
//! - `Bands` (M6 `73a62cb1`, "4" `b6f2da7a`, painted): zones by luminance `Y` (Rec. 601, on the
//!   sRGB values). Kept as painted: red parts (`R > G + 40` and saturation above 0.3: tongue,
//!   gums, inner ears) and bright texels (`Y >= accent_max`: teeth, sclera). Then `Y < dark_max`
//!   is zone 2 (Trim: nose, dark lines), `Y < main_max` zone 0 (Main fur), the rest zone 1
//!   (Accent: tan markings on M6, goggle lenses on "4") when its saturation reaches
//!   `accent_min_sat`. A zone texel becomes `colour * Y / zone_ref`, where `zone_ref` is the
//!   zone's mean `Y` on level 0, so the zone's average comes out as the picked colour and the
//!   painted shading stays. Inside the eye's part-7 UV box only zone 0 applies.
//! - `None` (Cat, Fox): their zones are map-19 material colours (villain-wear `mat_override`);
//!   only the eye is drawn here.
//!
//! Eye rule: inside the iris ellipse (measured per mask on level 0; fades out from 0.95 to 1.08
//! of its radius) a texel takes `eye * Y / eye_ref` weighted by its saturation (0 below 0.12, 1
//! from 0.30, 0 where its brightest channel is under 24). Whites (sclera, highlights) and the
//! black pupil and outline have no saturation, so they keep their paint. Inside the ellipse no
//! zone colour applies.

/// Swappable painted-eye style stamped into a mask's eye UV box (`part_box`).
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

/// Per-zone colours (Main, Accent, Trim), eye colour, optional eye-style stamp, and custom BC7 patch generation; `None` keeps paint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Colours {
    pub zones: [Option<[u8; 3]>; 3],
    pub eye: Option<[u8; 3]>,
    pub eye_style: EyeStyle,
    pub custom_gen: u64,
}

impl Colours {
    pub fn is_empty(&self) -> bool {
        self.zones.iter().all(Option::is_none)
            && self.eye.is_none()
            && self.eye_style == EyeStyle::Default
            && self.custom_gen == 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Zones {
    None,
    NativeMap,
    /// Fox (`c69879c5`, `5723.dds`): orange face/cheeks (1), outer orange fur (0), white muzzle/chin/neck (2).
    Fox,
    /// M9 (`e97fe5f6`, `1_3:1142` black placeholder): paints 3 Cat zones from embedded 128x128 Cat zone+shade map.
    CatMap,
    Bands {
        dark_max: f32,
        main_max: f32,
        accent_max: f32,
        accent_min_sat: f32,
        refs: [f32; 3],
    },
}

/// An iris ellipse in UV (0..1 across the texture, v down) and the iris's mean `Y`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Eye {
    pub centre: [f32; 2],
    pub radii: [f32; 2],
    pub reference: f32,
    /// The part-7 UV box (u0, u1, v0, v1): inside it only zone 0 takes a colour, so the
    /// eyeball's rim and its grey edges keep their paint.
    pub part_box: [f32; 4],
}

/// What a texture is and so which rule and block format recolour it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A fur mask's BC1 diffuse: zones and a painted eye.
    FurMask,
    /// A character eye's BC7 diffuse: alpha is a soft iris mask; only [`Colours::eye`] applies.
    OwnEye,
    /// A runtime-registered custom BC7 diffuse patched by an external callback.
    CustomBc7,
}

impl Kind {
    /// Bytes per 4x4 block.
    pub fn block_bytes(self) -> usize {
        match self {
            Kind::FurMask => super::bc1::BLOCK,
            Kind::OwnEye | Kind::CustomBc7 => super::bc7::BLOCK,
        }
    }

    /// Whether `dxgi` has this kind's block layout: BC1 70..=72, BC7 97..=99 (typeless, UNORM,
    /// UNORM_SRGB).
    pub fn takes(self, dxgi: u32) -> bool {
        match self {
            Kind::FurMask => (70..=72).contains(&dxgi),
            Kind::OwnEye | Kind::CustomBc7 => (97..=99).contains(&dxgi),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mask {
    pub item: u32,
    pub name_hash: u64,
    pub label: &'static str,
    pub kind: Kind,
    /// The DXGI format the texture has (71 BC1_UNORM, 72 BC1_UNORM_SRGB, 99 BC7_UNORM_SRGB).
    pub dxgi: u32,
    pub zones: Zones,
    pub eye: Option<Eye>,
    /// Eye style stamped when `Colours::eye_style == EyeStyle::Default` (for masks with no painted eye: M7, M9).
    pub default_stamp: Option<EyeStyle>,
}

const EYE_060: [f32; 2] = [0.947, 0.755];
const EYE_060_RADII: [f32; 2] = [0.052, 0.078];
const BOX_060: [f32; 4] = [0.799, 0.999, 0.651, 0.858];

const EYE_059: [f32; 2] = [0.7837, 0.1021];
const EYE_059_RADII: [f32; 2] = [0.050, 0.070];
const BOX_059: [f32; 4] = [0.614, 0.859, 0.0, 0.202];

const STAMP_SIZE: usize = 256;
const STAMP_STAR: &[u8] = include_bytes!("stamps/eye_star.rgba");
const STAMP_HEART: &[u8] = include_bytes!("stamps/eye_heart.rgba");
const STAMP_ROUND: &[u8] = include_bytes!("stamps/eye_round.rgba");
const CAT_M9_ZMAP_SIZE: usize = 128;
const CAT_M9_ZMAP: &[u8] = include_bytes!("stamps/cat_m9_zmap.rgb");
const FOX_M7_ZMAP_SIZE: usize = 128;
const FOX_M7_ZMAP: &[u8] = include_bytes!("stamps/fox_m7_zmap.rgb");

/// The masks (item id, texture name hash: HANDOFF-20261213 s3, resolved against the ttdb files).
pub const MASKS: [Mask; 6] = [
    Mask {
        item: 0xf253_ef95,
        name_hash: 0x535c_c4de_b6bb_ec59,
        label: "Cat",
        kind: Kind::FurMask,
        dxgi: 72,
        zones: Zones::None,
        eye: Some(Eye { centre: EYE_059, radii: EYE_059_RADII, reference: 132.9, part_box: BOX_059 }),
        default_stamp: None,
    },
    Mask {
        item: 0xc698_79c5,
        name_hash: 0xe2d4_03b6_9a71_23dd,
        label: "Fox",
        kind: Kind::FurMask,
        dxgi: 72,
        zones: Zones::Fox,
        eye: Some(Eye { centre: EYE_060, radii: EYE_060_RADII, reference: 83.1, part_box: BOX_060 }),
        default_stamp: None,
    },
    Mask {
        item: 0xb6f2_da7a,
        name_hash: 0x43c1_bfcb_eefc_5ec2,
        label: "4",
        kind: Kind::FurMask,
        dxgi: 72,
        zones: Zones::Bands {
            dark_max: 34.0,
            main_max: 68.0,
            accent_max: 120.0,
            accent_min_sat: 0.0,
            refs: [37.1, 79.2, 19.4],
        },
        eye: Some(Eye { centre: EYE_060, radii: EYE_060_RADII, reference: 128.4, part_box: BOX_060 }),
        default_stamp: None,
    },
    Mask {
        item: 0x73a6_2cb1,
        name_hash: 0xfac2_2274_869d_3941,
        label: "M6",
        kind: Kind::FurMask,
        dxgi: 72,
        zones: Zones::Bands {
            dark_max: 45.0,
            main_max: 85.0,
            accent_max: 240.0,
            accent_min_sat: 0.07,
            refs: [57.9, 136.8, 36.4],
        },
        eye: Some(Eye { centre: EYE_060, radii: EYE_060_RADII, reference: 78.4, part_box: BOX_060 }),
        default_stamp: None,
    },
    // M7's texture is a 3-zone map with no painted eye; stamps Star/Heart/Round live into BOX_060.
    Mask {
        item: 0x86d1_eaad,
        name_hash: 0x13ae_82af_e572_136a,
        label: "M7",
        kind: Kind::FurMask,
        dxgi: 71,
        zones: Zones::NativeMap,
        eye: Some(Eye { centre: EYE_060, radii: EYE_060_RADII, reference: 83.1, part_box: BOX_060 }),
        default_stamp: Some(EyeStyle::Star),
    },
    // M9 (Cat 059 base) uses black placeholder 1_3:1142; paints 3 Cat zones + Star/Heart/Round eyes live.
    Mask {
        item: 0xe97f_e5f6,
        name_hash: 0x2e67_9672_2388_9f9d,
        label: "M9",
        kind: Kind::FurMask,
        dxgi: 71,
        zones: Zones::CatMap,
        eye: Some(Eye { centre: EYE_059, radii: EYE_059_RADII, reference: 132.9, part_box: BOX_059 }),
        default_stamp: Some(EyeStyle::Heart),
    },
];

const fn own_eye(item: u32, name_hash: u64, label: &'static str) -> Mask {
    Mask { item, name_hash, label, kind: Kind::OwnEye, dxgi: 99, zones: Zones::None, eye: None, default_stamp: None }
}

/// The leads' eye textures (findings EY-eye-rgb s1.1; name hashes read from the ttdb headers).
/// 0_3:1766 (Lucia, item 9b098d4e via dde93772) and 1_3:884 (Jason, 90355d25 via cb3b9d2c) are
/// also the default eye of about 700 NPC heads. 1_3:4821 is used only by eye item e2a58b99 and no
/// drawable default: the texture a lead's eye element is to be pointed at so that only the lead
/// changes colour.
pub const EYES: [Mask; 3] = [
    own_eye(0x9b09_8d4e, 0x4294_53b7_a2eb_9980, "Lucia eyes (0_3:1766, shared)"),
    own_eye(0x9035_5d25, 0x242b_967b_64e4_e425, "Jason eyes (1_3:884, shared)"),
    own_eye(0xe2a5_8b99, 0xbee1_8885_7a5f_bf11, "lead eyes (1_3:4821)"),
];

/// A fur mask by its texture name.
pub fn mask_of_name(name_hash: u64) -> Option<&'static Mask> {
    MASKS.iter().find(|m| m.name_hash == name_hash)
}

/// Any built-in texture the override knows (a fur mask or an eye) by name.
pub fn target_of_name(name_hash: u64) -> Option<&'static Mask> {
    MASKS.iter().chain(&EYES).find(|m| m.name_hash == name_hash)
}

pub fn mask_of_item(item: u32) -> Option<&'static Mask> {
    MASKS.iter().find(|m| m.item == item)
}

fn luma(c: [f32; 3]) -> f32 {
    0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
}

fn saturation(c: [f32; 3]) -> f32 {
    let hi = c[0].max(c[1]).max(c[2]);
    let lo = c[0].min(c[1]).min(c[2]);
    if hi <= 0.0 { 0.0 } else { (hi - lo) / hi }
}

fn ramp(x: f32, from: f32, to: f32) -> f32 {
    ((x - from) / (to - from)).clamp(0.0, 1.0)
}

fn scaled(rgb: [u8; 3], by: f32) -> [f32; 3] {
    rgb.map(|v| (f32::from(v) * by).clamp(0.0, 255.0))
}

fn mix(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t)
}

fn eye_weight(eye: &Eye, u: f32, v: f32) -> f32 {
    let du = (u - eye.centre[0]) / eye.radii[0];
    let dv = (v - eye.centre[1]) / eye.radii[1];
    if du.abs() >= 1.08 || dv.abs() >= 1.08 {
        return 0.0;
    }
    1.0 - ramp((du * du + dv * dv).sqrt(), 0.95, 1.08)
}

fn in_box(b: &[f32; 4], u: f32, v: f32) -> bool {
    (b[0]..b[1]).contains(&u) && (b[2]..b[3]).contains(&v)
}

fn zone_colour(zones: &Zones, colours: &Colours, c: [f32; 3], u: f32, v: f32, boxed: bool) -> Option<[f32; 3]> {
    match *zones {
        Zones::None => None,
        Zones::Fox => {
            if boxed {
                return None;
            }
            let y = luma(c);
            let sat = saturation(c);
            // Keep red/pink tongue & gums (`v <= 0.80`), dark nose tip (`u 0.39..=0.61, v 0.70..=0.85`), and black eyelashes (`y < 20`).
            let nose_tip = (0.39..=0.61).contains(&u) && (0.70..=0.85).contains(&v) && y < 65.0;
            if (c[0] > c[1] + 40.0 && c[1] < c[2] + 25.0 && sat > 0.3) || nose_tip || y < 20.0 {
                return None;
            }
            // Use M7's exact UV zone map (`R` = Muzzle & Ruff [zone 2], `B` = Cheeks & Brows [zone 1], else Main Fur [zone 0]).
            let sx = ((u * FOX_M7_ZMAP_SIZE as f32) as usize).min(FOX_M7_ZMAP_SIZE - 1);
            let sy = ((v * FOX_M7_ZMAP_SIZE as f32) as usize).min(FOX_M7_ZMAP_SIZE - 1);
            let off = (sy * FOX_M7_ZMAP_SIZE + sx) * 3;
            let w_muzzle = f32::from(FOX_M7_ZMAP[off]) / 255.0;
            let w_cheeks = f32::from(FOX_M7_ZMAP[off + 2]) / 255.0;
            let sum = w_muzzle + w_cheeks;
            let (w_muzzle, w_cheeks) = if sum > 1.0 { (w_muzzle / sum, w_cheeks / sum) } else { (w_muzzle, w_cheeks) };
            let w_main = 1.0 - w_muzzle - w_cheeks;
            let z = if w_muzzle >= w_cheeks && w_muzzle >= w_main {
                2
            } else if w_cheeks >= w_main {
                1
            } else {
                0
            };
            let ref_y = if z == 2 { 185.0 } else { 145.0 };
            colours.zones[z].map(|rgb| scaled(rgb, y / ref_y))
        }
        Zones::CatMap => {
            if boxed {
                return None;
            }
            let sx = ((u * CAT_M9_ZMAP_SIZE as f32) as usize).min(CAT_M9_ZMAP_SIZE - 1);
            let sy = ((v * CAT_M9_ZMAP_SIZE as f32) as usize).min(CAT_M9_ZMAP_SIZE - 1);
            let off = (sy * CAT_M9_ZMAP_SIZE + sx) * 3;
            let zc = [
                f32::from(CAT_M9_ZMAP[off]),
                f32::from(CAT_M9_ZMAP[off + 1]),
                f32::from(CAT_M9_ZMAP[off + 2]),
            ];
            let w1 = zc[0] / 255.0;
            let w2 = zc[2] / 255.0;
            let sum = w1 + w2;
            let (w1, w2) = if sum > 1.0 { (w1 / sum, w2 / sum) } else { (w1, w2) };
            let w0 = 1.0 - w1 - w2;
            let shade = zc[1] / 114.0;
            // Default warm Cat fur palette when a zone has no user colour yet so M9 never renders solid black.
            let defaults = [[0x9b, 0x7b, 0x52], [0x8a, 0x6a, 0x42], [0xd2, 0xc2, 0xa8]];
            let mut out = [0f32; 3];
            for (i, w) in [w0, w1, w2].into_iter().enumerate() {
                let rgb = colours.zones[i].unwrap_or(defaults[i]);
                let part = scaled(rgb, shade);
                for k in 0..3 {
                    out[k] += w * part[k];
                }
            }
            Some(out)
        }
        Zones::NativeMap => {
            let w1 = c[0] / 255.0;
            let w2 = c[2] / 255.0;
            let sum = w1 + w2;
            let (w1, w2) = if sum > 1.0 { (w1 / sum, w2 / sum) } else { (w1, w2) };
            let w0 = 1.0 - w1 - w2;
            let shade = c[1] / 114.0;
            // Default Fox palette when a zone isn't picked yet so M7 never shows raw green/orange/blue zone-map pixels.
            let defaults = [[0xbc, 0x4a, 0x00], [0xd7, 0xd7, 0xd7], [0x22, 0x1a, 0x15]];
            let mut out = [0f32; 3];
            for (i, w) in [w0, w1, w2].into_iter().enumerate() {
                let rgb = colours.zones[i].unwrap_or(defaults[i]);
                let part = scaled(rgb, shade);
                for k in 0..3 {
                    out[k] += w * part[k];
                }
            }
            Some(out)
        }
        Zones::Bands { dark_max, main_max, accent_max, accent_min_sat, refs } => {
            let y = luma(c);
            let sat = saturation(c);
            let is_gs = (main_max - 85.0).abs() < 0.5;
            let is_m4 = (main_max - 68.0).abs() < 0.5;
            // GS (`73a62cb1`): map pink inner ears (`v > 0.80`) and nose triangle (`u 0.39..=0.61, v 0.71..=0.85`)
            // directly to Trim (zone 2), while keeping tongue/gums (`v <= 0.80`) untouched.
            if is_gs && !boxed {
                if v > 0.80 && c[0] > c[1] + 15.0 && c[1] < c[2] + 28.0 && sat > 0.16 {
                    return colours.zones[2].map(|rgb| scaled(rgb, y / 115.0));
                }
                if (0.39..=0.61).contains(&u) && (0.71..=0.85).contains(&v) && y < 65.0 {
                    return colours.zones[2].map(|rgb| scaled(rgb, (y / refs[2]).max(0.45)));
                }
            }
            // Keep pink/red tongue & gums (`G < B + 25`), without skipping warm tan fur (`G >> B`).
            if (c[0] > c[1] + 40.0 && c[1] < c[2] + 25.0 && sat > 0.3) || y >= accent_max {
                return None;
            }
            // Mask 4 (`b6f2da7a`, main_max == 68.0): full wrap-around ear-tip Trim (`v > 0.78`, dark_max = 34)
            // while keeping face dark_max at 21 so mouth/cheek shadow creases stay Main Fur.
            let dm = if is_m4 && v <= 0.78 { 21.0 } else { dark_max };
            let col_of = |zone: usize| -> [f32; 3] {
                if boxed && zone != 0 {
                    return c;
                }
                let scale = if is_m4 && zone == 2 && v > 0.78 {
                    (y / refs[zone]).max(0.55)
                } else {
                    y / refs[zone]
                };
                colours.zones[zone].map_or(c, |rgb| scaled(rgb, scale))
            };
            // Soft luminance blend ramps across zone cutoffs to eliminate 4x4 BC1 hard-step pixelation on nose/ears.
            const DM_HALF: f32 = 3.5;
            const MM_HALF: f32 = 4.5;
            let out = if y < dm - DM_HALF {
                col_of(2)
            } else if y < dm + DM_HALF {
                let t = ramp(y, dm - DM_HALF, dm + DM_HALF);
                mix(col_of(2), col_of(0), t)
            } else if y < main_max - MM_HALF {
                col_of(0)
            } else if y < main_max + MM_HALF {
                let hi = if sat >= accent_min_sat { col_of(1) } else { c };
                let t = ramp(y, main_max - MM_HALF, main_max + MM_HALF);
                mix(col_of(0), hi, t)
            } else if sat >= accent_min_sat {
                col_of(1)
            } else {
                return None;
            };
            (out != c).then_some(out)
        }
    }
}

fn sample_eye_stamp(style: EyeStyle, su: f32, sv: f32, is_cat_uv: bool) -> Option<([f32; 3], f32, f32)> {
    let data = match style {
        EyeStyle::Star => STAMP_STAR,
        EyeStyle::Heart => STAMP_HEART,
        EyeStyle::Round => STAMP_ROUND,
        EyeStyle::Default => return None,
    };
    // All 3 256x256 stamps are aligned to BOX_060 (centre 0.740, 0.502).
    // For Cat BOX_059 UV (centre 0.693, 0.505, tilted ~-22 deg), map into BOX_060 stamp space.
    let (tu, tv) = if is_cat_uv {
        let dx = su - 0.693;
        let dy = sv - 0.505;
        let cos_a = 0.925f32;
        let sin_a = 0.381f32;
        let rx = (dx * cos_a - dy * sin_a) * (0.232 / 0.215);
        let ry = (dx * sin_a + dy * cos_a) * (0.335 / 0.355);
        (0.740 + rx, 0.502 + ry)
    } else {
        (su, sv)
    };
    if !(0.0..1.0).contains(&tu) || !(0.0..1.0).contains(&tv) {
        return None;
    }
    let fx_all = tu * (STAMP_SIZE - 1) as f32;
    let fy_all = tv * (STAMP_SIZE - 1) as f32;
    let x0 = (fx_all.floor() as usize).min(STAMP_SIZE - 1);
    let y0 = (fy_all.floor() as usize).min(STAMP_SIZE - 1);
    let x1 = (x0 + 1).min(STAMP_SIZE - 1);
    let y1 = (y0 + 1).min(STAMP_SIZE - 1);
    let o00 = (y0 * STAMP_SIZE + x0) * 4;
    let o10 = (y0 * STAMP_SIZE + x1) * 4;
    let o01 = (y1 * STAMP_SIZE + x0) * 4;
    let o11 = (y1 * STAMP_SIZE + x1) * 4;
    if data[o00 + 3] == 0 && data[o10 + 3] == 0 && data[o01 + 3] == 0 && data[o11 + 3] == 0 {
        return None;
    }
    let fx = fx_all - x0 as f32;
    let fy = fy_all - y0 as f32;
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    let rgb = std::array::from_fn(|k| {
        f32::from(data[o00 + k]) * w00
            + f32::from(data[o10 + k]) * w10
            + f32::from(data[o01 + k]) * w01
            + f32::from(data[o11 + k]) * w11
    });
    let du = (tu - 0.740) / 0.245;
    let dv = (tv - 0.502) / 0.355;
    let iw = if du.abs() >= 1.08 || dv.abs() >= 1.08 {
        0.0
    } else {
        1.0 - ramp((du * du + dv * dv).sqrt(), 0.95, 1.08)
    };
    Some((rgb, iw, 127.4))
}

/// Recolours rows `y0..y0 + h` of one level's texels in place (`rgba` holds those rows, `w`
/// texels each: whole blocks). `uv_w` x `uv_h` is the level's own size, which UV positions are
/// measured against.
#[allow(clippy::too_many_arguments)]
pub fn recolour(
    mask: &Mask,
    colours: &Colours,
    rgba: &mut [[u8; 4]],
    w: usize,
    h: usize,
    y0: usize,
    uv_w: usize,
    uv_h: usize,
) {
    if (colours.is_empty()
        && mask.default_stamp.is_none()
        && !matches!(mask.zones, Zones::CatMap | Zones::NativeMap))
        || rgba.len() < w * h
    {
        return;
    }
    let stamp_style = match colours.eye_style {
        EyeStyle::Default => mask.default_stamp,
        s => Some(s),
    };
    let zones_on = mask.zones != Zones::None
        && (matches!(mask.zones, Zones::CatMap | Zones::NativeMap) || colours.zones.iter().any(Option::is_some));
    let eye = mask.eye.zip(colours.eye);
    let (uv_w, uv_h) = (uv_w.max(1) as f32, uv_h.max(1) as f32);
    for y in 0..h {
        let v = ((y0 + y) as f32 + 0.5) / uv_h;
        let near_box = mask.eye.is_some_and(|e| (e.part_box[2]..e.part_box[3]).contains(&v));
        let near_eye = mask.eye.is_some_and(|e| ((v - e.centre[1]) / e.radii[1]).abs() < 1.08);
        if !zones_on && (eye.is_none() || !near_eye) && (stamp_style.is_none() || !near_box) {
            continue;
        }
        for x in 0..w {
            let px = &mut rgba[y * w + x];
            let orig = [f32::from(px[0]), f32::from(px[1]), f32::from(px[2])];
            let u = (x as f32 + 0.5) / uv_w;
            let boxed = mask.eye.is_some_and(|e| in_box(&e.part_box, u, v));
            let stamped = if let (Some(style), Some(e)) = (stamp_style, mask.eye)
                && boxed
            {
                let su = (u - e.part_box[0]) / (e.part_box[1] - e.part_box[0]);
                let sv = (v - e.part_box[2]) / (e.part_box[3] - e.part_box[2]);
                let is_cat_uv = mask.item == 0xe97f_e5f6 || mask.item == 0xf253_ef95;
                sample_eye_stamp(style, su, sv, is_cat_uv)
            } else {
                None
            };
            let (c, in_eye, eye_ref) = if let Some((srgb, iw, sref)) = stamped {
                (srgb, iw, sref)
            } else {
                let iw = match mask.eye {
                    Some(e) if near_eye => eye_weight(&e, u, v),
                    _ => 0.0,
                };
                (orig, iw, mask.eye.map_or(100.0, |e| e.reference))
            };
            let mut out = c;
            if stamped.is_none()
                && zones_on
                && in_eye < 1.0
                && let Some(z) = zone_colour(&mask.zones, colours, c, u, v, boxed)
            {
                out = mix(z, c, in_eye);
            }
            if let Some(rgb) = colours.eye
                && mask.eye.is_some()
                && in_eye > 0.0
            {
                let hi = c[0].max(c[1]).max(c[2]);
                let weight = in_eye * ramp(saturation(c), 0.08, 0.22) * f32::from(u8::from(hi >= 24.0));
                if weight > 0.0 {
                    out = mix(out, scaled(rgb, luma(c) / eye_ref), weight);
                }
            }
            if out != orig {
                for k in 0..3 {
                    let v = if mask.dxgi == 71 {
                        // BC1_UNORM (linear): convert sRGB output to linear so M7 & M9 never look washed out.
                        (out[k] / 255.0).clamp(0.0, 1.0).powf(2.2) * 255.0
                    } else {
                        out[k]
                    };
                    px[k] = (v + 0.5).clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
}

/// The own-eye rule: a texel's weight is its alpha (the iris mask), held off the pupil (`Y` under
/// 0.40 of the iris mean, full from 0.65; measured: pupils 0.18..0.39, iris rings 0.6 and up) and
/// off bright, grey highlights. A weighted texel moves toward
/// `colour * Y / iris_Y`, `iris_Y` being the alpha-weighted mean `Y` of the iris on this level, so
/// the iris's average comes out as the picked colour and its painted detail stays. Alpha and
/// every texel with alpha 0 (the white, the skin around) keep their values.
pub fn recolour_own_eye(rgba: &mut [[u8; 4]], colour: [u8; 3]) {
    let (mut sum, mut weight) = (0.0f64, 0.0f64);
    for p in rgba.iter().filter(|p| p[3] > 0) {
        let a = f64::from(p[3]) / 255.0;
        sum += a * f64::from(luma(rgb_of(p)));
        weight += a;
    }
    if weight < 1.0 {
        return;
    }
    let iris_y = (sum / weight).max(1.0) as f32;
    for p in rgba.iter_mut().filter(|p| p[3] > 0) {
        let c = rgb_of(p);
        let y = luma(c);
        let highlight = ramp(y, 200.0, 240.0) * (1.0 - ramp(saturation(c), 0.10, 0.25));
        let w = f32::from(p[3]) / 255.0 * ramp(y / iris_y, 0.40, 0.65) * (1.0 - highlight);
        if w <= 0.0 {
            continue;
        }
        let out = mix(c, scaled(colour, y / iris_y), w);
        for k in 0..3 {
            p[k] = out[k].round().clamp(0.0, 255.0) as u8;
        }
    }
}

fn rgb_of(p: &[u8; 4]) -> [f32; 3] {
    [f32::from(p[0]), f32::from(p[1]), f32::from(p[2])]
}
