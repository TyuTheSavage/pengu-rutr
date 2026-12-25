//! Fur strand colour zones, the title-free part (cac-menu findings/EM-fur-strand-zones.md, owner ledger B46).
//!
//! The Fur tab's "Zones" picker recolours an item's mesh (metaped tint rows, or the map-19 part colours of the Fox and
//! Cat masks). Fur strands (masks, tails, paws, bodysuits) take their colour from the title's strand hair colour sets
//! instead: the hair object names a set at +0x1F0, the set names four ramps, and the title copies the four ramps' 16
//! colours into four rows, one per strand kind (0x76A5C0; Modmee 0.31.16 calls them strand groups 1..4). Each groom
//! mixes the four kinds in its own proportions (INFERRED from the fur-capture strand blocks: a cumulative byte table,
//! `[64, 128, 191, 255]` for an even mix, `[22, 246, 251, 255]` on the Wolf mask's first groom).
//!
//! So a strand "zone" is a strand kind, not a place: one ramp per zone, and each zone shows on the share of strands of
//! the kinds that ramp colours. This module decides which ramp takes which zone's colour, turns the picker's zone
//! colours into four ramps of a set of ours, names those sets, and words the probe line. `hair_colour.rs` enters the
//! sets in the title's tables and names them on the strands, guarded like the rest of any colour.
//!
//! Ramp/set node images come from `cac_body_pure::haircol` (port of Modmee haircol.inc, KLVS and Z-ROX,
//! GPL-3.0-or-later).

use cac_body_pure::haircol as hc;

/// Zones of the Fur tab picker ("Main fur", "Markings", "Belly and limbs"; suit presets: Main, Accent, Trim).
pub const ZONES: usize = 3;
/// One colour per zone; `None`: the zone has no colour of its own.
pub type ZoneRgb = [Option<[u8; 3]>; ZONES];

/// Config `strand_zones = on|off` (default on): the Fur tab zone colours also go on the item's fur strands.
pub fn parse_config(text: &str) -> bool {
    !crate::probe_logic::config_value(text, "strand_zones").is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "off" | "0" | "no" | "false"))
}

/// Most zone sets of ours entered per session (each is 4 ramps + 1 set in the title's tables, never taken out).
pub const ZONE_SETS_MAX: usize = 32;

/// Kind mixes read from the 12-12 fur captures (strand block header word 3, the item's first fur groom at LOD0).
/// INFERRED meaning (see module doc). Items not listed are taken as `EVEN_MIX`.
pub const KNOWN_MIX: &[(u32, [u8; 4])] = &[
    // Wolf mask: groom h0 (677 strands). Its other grooms: h1 [120,241,243,255], h4 [21,230,251,255].
    (0xed18_ae9d, [22, 246, 251, 255]),
];

/// Ramp -> zone for an even (or unknown) mix: Main fur on every kind. With an even mix the four kinds are interleaved
/// strand by strand, so a second zone colour would only speckle the whole fur (the Fox/Cat orange and white zones are
/// painted in the strand texture, OVERNIGHT-20261212.md item 4); the Main fur colour goes on all strands instead.
pub const DEFAULT_MAP: [u8; 4] = [0, 0, 0, 0];

pub fn mix_of(parent: u32) -> Option<[u8; 4]> {
    KNOWN_MIX.iter().find(|(i, _)| *i == parent).map(|(_, m)| *m)
}

/// Each kind's share out of 256 from the cumulative table; `None` when the table does not rise to 255.
pub fn shares(mix: [u8; 4]) -> Option<[u16; 4]> {
    if mix[3] != 255 || mix.windows(2).any(|w| w[1] < w[0]) {
        return None;
    }
    let mut out = [0u16; 4];
    let mut prev = -1i32;
    for (k, &c) in mix.iter().enumerate() {
        out[k] = (c as i32 - prev) as u16;
        prev = c as i32;
    }
    Some(out)
}

/// Which zone each of the four ramps takes. An uneven mix: the kind most strands have is Main fur, the next one
/// Markings, the rest Belly and limbs. Even or unreadable: `DEFAULT_MAP`.
pub fn ramp_zone_map(mix: Option<[u8; 4]>) -> [u8; 4] {
    let Some(s) = mix.and_then(shares) else { return DEFAULT_MAP };
    if s.iter().all(|x| (56..=72).contains(x)) {
        return DEFAULT_MAP;
    }
    let mut order = [0usize, 1, 2, 3];
    order.sort_by(|a, b| s[*b].cmp(&s[*a]).then(a.cmp(b)));
    let mut map = [2u8; 4];
    map[order[0]] = 0;
    map[order[1]] = 1;
    map
}

/// True for masks whose per-strand `hdr[3]` ramp-selector tables are patched spatially by `mesh_patch`
/// (Cat/Fox: Ramp 0 = Main Fur, Ramp 1 = Cheeks/Dark, Ramp 2 = Muzzle & Ruff;
/// German Shepherd M6 `73a62cb1`: Ramp 0 = Main Fur, Ramp 1 = Accent/Tan, Ramp 2 = Trim/Dark).
pub fn has_spatial_strands(parent: u32) -> bool {
    matches!(parent, 0xf253_ef95 | 0xc698_79c5 | 0x73a6_2cb1 | 0x86d1_eaad | 0xe97f_e5f6)
}

/// Which zone each of the four ramps takes, accounting for spatial strand patches on Cat/Fox masks.
pub fn ramp_zone_map_for(parent: u32, mix: Option<[u8; 4]>) -> [u8; 4] {
    if has_spatial_strands(parent) {
        [0, 1, 2, 0]
    } else {
        ramp_zone_map(mix)
    }
}

/// The three zone colours, a zone without its own colour taking Main fur's. `None` when Main fur has none either
/// (nothing of ours: the strands keep the title's set).
pub fn fill_zones(z: ZoneRgb) -> Option<[[u8; 3]; ZONES]> {
    let main = z[0].or(z[1]).or(z[2])?;
    Some([z[0].unwrap_or(main), z[1].unwrap_or(main), z[2].unwrap_or(main)])
}

/// Like `fill_zones`, except masks with spatial per-strand zones keep unedited zones at `#FFFFFF` (neutral multiply)
/// so changing Main Fur never colours white ruff/cheeks and changing Muzzle/Cheeks never colours Main Fur.
pub fn fill_zones_for(parent: u32, z: ZoneRgb) -> Option<[[u8; 3]; ZONES]> {
    if z.iter().all(Option::is_none) {
        return None;
    }
    if has_spatial_strands(parent) {
        Some(z.map(|c| c.unwrap_or([255, 255, 255])))
    } else {
        fill_zones(z)
    }
}

/// The colour of each of the four ramps.
pub fn ramp_rgbs(map: [u8; 4], zones: [[u8; 3]; ZONES]) -> [[u8; 3]; 4] {
    map.map(|z| zones[(z as usize).min(ZONES - 1)])
}

/// No per-channel distortion: send exact picked RGB to the strand shader (same as Wolf/suits).
pub fn albedo_of(_parent: u32) -> Option<[f32; 3]> {
    None
}

/// `rgb` divided by the strand albedo (when known), scaled back into 0..1 by its largest channel.
/// Channel floor (0.42) prevents Fox/Cat white muzzle/cheek strands from blowing out to neon cyan on cool dyes.
pub fn compensate(albedo: Option<[f32; 3]>, [r, g, b]: [u8; 3]) -> [f32; 3] {
    let base = albedo.unwrap_or([1.0; 3]).map(|x| x.max(0.42));
    let c = [(r as f32 / 255.0) / base[0], (g as f32 / 255.0) / base[1], (b as f32 / 255.0) / base[2]];
    let mx = c[0].max(c[1]).max(c[2]);
    if mx > 1.0 {
        c.map(|x| x / mx)
    } else {
        c
    }
}

pub fn rgb_to_haircol_with_lift(albedo: Option<[f32; 3]>, rgb: [u8; 3], bright_lift: bool) -> hc::HairCol {
    let [rf, gf, bf] = compensate(albedo, rgb);
    let mx = rf.max(gf).max(bf);
    let mn = rf.min(gf).min(bf);
    let d = mx - mn;
    let h = if d < 1e-6 {
        0.0
    } else if (mx - rf).abs() < 1e-6 {
        60.0 * (((gf - bf) / d).rem_euclid(6.0))
    } else if (mx - gf).abs() < 1e-6 {
        60.0 * ((bf - rf) / d + 2.0)
    } else {
        60.0 * ((rf - gf) / d + 4.0)
    };
    let s = if mx < 1e-6 { 0.0 } else { d / mx };
    let gamma = if bright_lift { 0.32 } else { 0.5 };
    hc::HairCol {
        on: true,
        h: (h.round() as i32).rem_euclid(360),
        s: (s * 100.0).round() as i32,
        v: (mx.powf(gamma) * 100.0).round().clamp(6.0, 100.0) as i32,
        streak: 0,
        ..hc::HairCol::default()
    }
}

pub fn rgb_to_haircol_tipped_for(parent: u32, albedo: Option<[f32; 3]>, rgb: [u8; 3], tip: Option<[u8; 3]>) -> hc::HairCol {
    let lift = has_spatial_strands(parent);
    let mut hc = rgb_to_haircol_with_lift(albedo, rgb, lift);
    // Fox's outer cheek/ear/tuft strands sit over dark orange fur whose blue channel crushes dark dyes to black;
    // lift value further on Fox (`c69879c5`) so blues stay clearly blue on the outer strands.
    if parent == 0xc698_79c5 && hc.s >= 30 && hc.v > 10 {
        let vf = (hc.v as f32 / 100.0).powf(0.55);
        hc.v = (vf * 100.0).round().clamp(18.0, 100.0) as i32;
    }
    if let Some(t) = tip.filter(|&t| t != rgb) {
        let thc = rgb_to_haircol_with_lift(albedo, t, lift);
        hc.tip = true;
        hc.th = thc.h;
        hc.ts = thc.s;
        hc.tv = thc.v;
    }
    hc
}

/// Even-mix masks (Fox/Cat) share one global ramp set across the whole head, so Markings/Muzzle (zone 1)
/// stays on the mesh part only and never tints all fur strands.
pub fn even_tip_rgb(_map: [u8; 4], _zones: [[u8; 3]; ZONES]) -> Option<[u8; 3]> {
    None
}

/// Our set for an item's strands on one ped kind (0 the preview copy, 1 the played one) and its four ramps. Entered
/// once, never taken out, recoloured in place (like `hc::names`).
pub fn zone_names(parent: u32, slot: u8) -> hc::Names {
    let j = cac_body_pure::face::joaat;
    hc::Names {
        ramps: [0, 1, 2, 3].map(|r| j(&format!("villainwear_strandzone_{slot}_{parent:08x}_r{r}"))),
        set: j(&format!("villainwear_strandzone_{slot}_{parent:08x}")),
    }
}

/// Everything one zone colouring writes: four ramp nodes (ramp r baked from `cols[r]`) and the set node. With all
/// four colours equal this is byte for byte what `hc::colour_images` makes for that colour.
pub fn zone_images(n: &hc::Names, cols: &[hc::HairCol; 4], curve: &[u8; hc::CURVE_LEN]) -> ([[u8; hc::RAMP_NODE]; 4], [u8; hc::SET_NODE]) {
    let mut ramps = [[0u8; hc::RAMP_NODE]; 4];
    let mut avg = [0u32; 4];
    for r in 0..4 {
        let st = hc::stops(&cols[r]);
        let (img, a) = hc::ramp_node_image(n.ramps[r], &st[r], curve);
        ramps[r] = img;
        avg[r] = a;
    }
    (ramps, hc::set_node_image(n, hc::set_avg(&avg)))
}

/// Where an item's zone colours come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// Map-19 part colours of a Fox/Cat mask (`mat_override`): the part each zone follows (Main, Accent, Trim).
    MatParts { mask: u32, parts: [Option<u8>; ZONES] },
    /// The lead's colourway (palette + three rows) of this item: the worn colourway child's own, else the book's.
    Colourway { item: u32 },
}

impl Source {
    pub fn word(&self) -> String {
        match self {
            Source::MatParts { mask, .. } => format!("mat:{mask:08x}"),
            Source::Colourway { item } => format!("colourway:{item:08x}"),
        }
    }
}

/// The source of a worn (parent) item's strand zone colours.
/// - A mask with map-19 parts: Main fur follows part 0, Markings and Belly and limbs the first part of the suit
///   preset's Accent and Trim lists (Fox and Cat: Muzzle 2 and Nose tip 3).
/// - A suit preset's mask without parts (Wolf ed18ae9d, German Shepherd 73a62cb1): the suit's colourway (the preset's
///   first zone item), so the mask's strands follow what the suit's Zones picker set.
/// - Anything else: its own colourway.
pub fn source_of(parent: u32) -> Source {
    use cac_core::mat_override as mo;
    let preset = mo::preset_for_mask(parent);
    if mo::spec_of(parent).is_some() {
        // Fox/Cat masks have per-strand spatial zones patched into hdr[3]: Part 0 (Main Fur), Part 1 (Cheeks/Dark), Part 2 (Muzzle & Ruff).
        return Source::MatParts { mask: parent, parts: [Some(0), Some(1), Some(2)] };
    }
    // German Shepherd (M6), Custom Fox (M7), Custom Cat (M9), Mask 4: zones drawn into the mask texture (parts 16..18), strands follow them.
    if let Some(p) = preset.filter(|p| p.mask_z0_parts.first() == Some(&16)) {
        let first = |z: &[u8]| z.first().copied();
        return Source::MatParts { mask: parent, parts: [first(p.mask_z0_parts), first(p.mask_z1_parts), first(p.mask_z2_parts)] };
    }
    if mo::tex_spec_of(parent).is_some_and(|s| s.parts.iter().any(|p| p.part == 16)) {
        return Source::MatParts { mask: parent, parts: [Some(16), Some(17), Some(18)] };
    }
    if let Some(p) = preset.filter(|p| p.mask_z0_parts.is_empty()) {
        if let Some(&suit) = p.zone_items.first() {
            return Source::Colourway { item: suit };
        }
    }
    Source::Colourway { item: parent }
}

/// Zone colours of a source. `custom(mask, part)`: the owner's own part colour; `default(mask, part)`: the part's
/// colour when it has none, used for Main fur only (a custom Markings with a default Main fur dyes Main fur its
/// default colour; Markings and Trim without a colour of their own follow Main fur, so a Main-fur-only change does not
/// mix the default nose colour into the fur).
/// `colourway(item)`: the three rows of the lead's colourway of `item`, as colours.
pub fn zone_rgbs(
    src: Source,
    custom: impl Fn(u32, u8) -> Option<[u8; 3]>,
    default: impl Fn(u32, u8) -> Option<[u8; 3]>,
    colourway: impl Fn(u32) -> Option<ZoneRgb>,
) -> ZoneRgb {
    match src {
        Source::MatParts { mask, parts } => {
            let own: ZoneRgb = parts.map(|p| p.and_then(|p| custom(mask, p)));
            if own.iter().all(Option::is_none) {
                return [None; ZONES];
            }
            if has_spatial_strands(mask) {
                return own;
            }
            // a zone without a colour of its own follows Main fur (fill_zones); Main fur without one keeps its default
            let mut out = own;
            if out[0].is_none() {
                out[0] = parts[0].and_then(|p| default(mask, p));
            }
            out
        }
        Source::Colourway { item } => colourway(item).unwrap_or([None; ZONES]),
    }
}

/// A colourway's three rows as their palette's colours (the picker's swatch colour, the zone maps' usual shade).
pub fn colourway_rgbs(pal: &cac_core::fur_palette::PaletteTable, cw: &cac_core::colourway::Colourway) -> ZoneRgb {
    let Some(p) = pal.by_hash(cw.palette) else { return [None; ZONES] };
    cw.rows.map(|row| p.rows.iter().find(|s| s.row == row).map(|s| s.mid))
}

/// A worn item that is one of our colourway children: its parent and colourway (`add_items_logic::LIVE_COLOURWAYS`).
pub fn parent_of(item: u32, live: &[(u32, u32, cac_core::colourway::Colourway)]) -> (u32, Option<cac_core::colourway::Colourway>) {
    live.iter().find(|(id, _, _)| *id == item).map_or((item, None), |(_, parent, cw)| (*parent, Some(*cw)))
}

fn hex3(c: [u8; 3]) -> String {
    format!("{:02x}{:02x}{:02x}", c[0], c[1], c[2])
}

/// The probe line of one zone colouring (`ev=hair_colour_strand_zones`), so one live run can tell which zone colour
/// went on which ramp of which item's strands.
#[allow(clippy::too_many_arguments)]
pub fn zone_note(who: &str, item: u32, parent: u32, src: &Source, set: u32, map: [u8; 4], zones: &ZoneRgb, ramps: &[[u8; 3]; 4], handles: usize, wrote: usize, ok: bool) -> String {
    let z: Vec<String> = zones.iter().map(|c| c.map_or("-".into(), hex3)).collect();
    let r: Vec<String> = ramps.iter().map(|c| hex3(*c)).collect();
    format!(
        "ped={who} item={item:08x} parent={parent:08x} src={} set={set:08x} map={map:?} zones=[{}] ramps=[{}] handles={handles} wrote={wrote} ok={ok}",
        src.word(),
        z.join(","),
        r.join(",")
    )
}

/// Spatial strand zones of the Fox/Cat masks, the per-strand `hdr[3]` selector tables (`mesh_patch`).
///
/// The shipped tables were baked once per groom block by looking up each strand's root UV (`hdr[2]`) in the mask
/// texture. A groom is not one chart: the Cat's second groom has its UVs in a 0.04 wide column (so its zone follows the
/// strand's height only, 71% Cheeks), the Fox head groom has root UVs up to u=1.99 and on the u seam, and the two Fox
/// grooms overlap on the neck/cheeks with different classes. Where grooms overlap each strand then disagrees with the
/// strands beside it (green strands in the red ruff, orange among green on the cheeks). `reconcile_zones` makes the
/// zone a function of where the strand root is: strands whose UV lookup cannot be trusted take the zone of the nearby
/// trusted strands of the sibling grooms, special zones of a sibling win over Main fur, and Cheeks under the Muzzle
/// (the chin underside) are Main fur.
pub const ZONE_MAIN: u8 = 0;
pub const ZONE_CHEEKS: u8 = 1;
pub const ZONE_MUZZLE: u8 = 2;
/// Root distance (drawable units, metres) within which strands of two grooms count as neighbours (strand spacing is ~9 mm).
pub const NEIGHBOUR_M: f32 = 0.02;
/// A groom with less than this share of Main fur is not a plausible zone map (Main fur is the majority zone).
pub const MAIN_SHARE_MIN: f32 = 0.5;

/// Zone of each strand from a `hdr[3]` table (`[c0, c1, c2, 0xff]` per strand): `[255,..]` ramp 0, `[0,255,..]` ramp 1,
/// `[0,0,255,..]` ramp 2, anything else (ramp 3) Main fur, like `ramp_zone_map_for`.
pub fn zones_from_mix(mix: &[u8]) -> Vec<u8> {
    mix.chunks_exact(4).map(|w| if w[0] >= 128 { ZONE_MAIN } else if w[1] >= 128 { ZONE_CHEEKS } else if w[2] >= 128 { ZONE_MUZZLE } else { ZONE_MAIN }).collect()
}

/// The `hdr[3]` table of zones (the inverse of `zones_from_mix` up to ramp 3).
pub fn mix_from_zones(zones: &[u8]) -> Vec<u8> {
    zones
        .iter()
        .flat_map(|z| match z {
            &ZONE_CHEEKS => [0, 255, 255, 255],
            &ZONE_MUZZLE => [0, 0, 255, 255],
            _ => [255, 255, 255, 255],
        })
        .collect()
}

/// Root positions of a strand payload (f16 x, y, z, u16 per point; `points` per strand), the first point of each.
pub fn roots_of(payload: &[u8], points: usize) -> Vec<[f32; 3]> {
    let stride = points * 8;
    if stride == 0 {
        return Vec::new();
    }
    let h = |b: &[u8], o: usize| crate::mesh_patch_logic::f16_to_f32(u16::from_le_bytes([b[o], b[o + 1]]));
    payload.chunks_exact(stride).map(|s| [h(s, 0), h(s, 2), h(s, 4)]).collect()
}

/// Whether a root UV is a usable lookup into the mask chart: inside the unit square and off the u seam.
pub fn uv_usable(u: f32, v: f32) -> bool {
    u.is_finite() && v.is_finite() && (0.02..=0.98).contains(&u) && (0.0..=1.0).contains(&v)
}

fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn main_share(zones: &[u8]) -> f32 {
    if zones.is_empty() {
        return 0.0;
    }
    zones.iter().filter(|&&z| z == ZONE_MAIN).count() as f32 / zones.len() as f32
}

/// Cheeks strands under the Muzzle (lower than every Muzzle strand and inside its sideways span) are the chin ruff,
/// Main fur. Needs at least three Muzzle strands to know where the Muzzle is.
pub fn cheeks_under_muzzle_to_main(roots: &[[f32; 3]], zones: &mut [u8]) {
    let muzzle: Vec<[f32; 3]> = roots.iter().zip(zones.iter()).filter(|&(_, &z)| z == ZONE_MUZZLE).map(|(r, _)| *r).collect();
    if muzzle.len() < 3 {
        return;
    }
    let zmin = muzzle.iter().map(|r| r[2]).fold(f32::MAX, f32::min);
    let xmax = muzzle.iter().map(|r| r[0].abs()).fold(0.0, f32::max);
    for (r, z) in roots.iter().zip(zones.iter_mut()) {
        if *z == ZONE_CHEEKS && r[2] < zmin && r[0].abs() <= xmax {
            *z = ZONE_MAIN;
        }
    }
}

/// One groom of the same item and LOD: strand roots and zones.
pub struct Groom<'a> {
    pub roots: &'a [[f32; 3]],
    pub zones: &'a [u8],
}

/// Like [`reconcile_zones`], but skips the Fox/Cat-specific `cheeks_under_muzzle_to_main` rule on German Shepherd
/// (`0x73a6_2cb1`), where zone 1 is tan Accent and zone 2 is dark Trim.
pub fn reconcile_zones_for(item: u32, roots: &[[f32; 3]], zones: &[u8], uv_ok: Option<&[bool]>, sibs: &[Groom]) -> Vec<u8> {
    let n = roots.len().min(zones.len());
    let mut own: Vec<u8> = zones[..n].to_vec();
    let chin_fix = item != 0x73a6_2cb1;
    if chin_fix {
        cheeks_under_muzzle_to_main(&roots[..n], &mut own);
    }
    // sibling zone maps: only plausible ones (Main fur the majority), under-muzzle rule applied on Fox/Cat
    let sib_zones: Vec<Vec<u8>> = sibs
        .iter()
        .map(|g| {
            let m = g.roots.len().min(g.zones.len());
            let mut z = g.zones[..m].to_vec();
            if chin_fix {
                cheeks_under_muzzle_to_main(&g.roots[..m], &mut z);
            }
            z
        })
        .collect();
    let plausible: Vec<usize> = (0..sibs.len()).filter(|&k| main_share(&sib_zones[k]) >= MAIN_SHARE_MIN).collect();
    let own_plausible = main_share(&own) >= MAIN_SHARE_MIN;
    let votes = |p: [f32; 3]| -> ([f32; 3], usize) {
        let mut v = [0.0f32; 3];
        let mut cnt = 0;
        for &k in &plausible {
            for (r, &z) in sibs[k].roots.iter().zip(sib_zones[k].iter()) {
                let d = dist(p, *r);
                if d <= NEIGHBOUR_M {
                    v[(z as usize).min(2)] += 1.0 - d / (2.0 * NEIGHBOUR_M);
                    cnt += 1;
                }
            }
        }
        (v, cnt)
    };
    let argmax = |v: [f32; 3]| (0..3).fold(0, |b, i| if v[i] > v[b] { i } else { b }) as u8;
    for i in 0..n {
        let usable = own_plausible && uv_ok.map_or(true, |u| u.get(i).copied().unwrap_or(true));
        let (v, cnt) = votes(roots[i]);
        if !usable {
            // lookup not trustworthy: the zone of the trusted strands around it, else Main fur
            own[i] = if cnt > 0 { argmax(v) } else { ZONE_MAIN };
        } else if own[i] == ZONE_MAIN && cnt >= 2 {
            let total: f32 = v.iter().sum();
            let s = argmax(v);
            if s != ZONE_MAIN && v[s as usize] >= total * 2.0 / 3.0 {
                own[i] = s;
            }
        }
    }
    own
}
