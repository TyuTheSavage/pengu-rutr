//! The parlor copy (owner 12-11, option A): a separate Mandy (cs_mandy) stands in for Lucia while tattoos are shown
//! (the live Tattoos tab and the card capture's tattoo block). Pure logic, host-tested in probe-pure: the config key,
//! Mandy's own look made clean (her tattoos, clothes, hair and underwear off; her bikini look's swimwear on, owner
//! addition 12-11 "the Mandy model with her bikini outfit", else the parlor's up-do and underwear), the
//! title's fit answers for Lucia's tattoo items on Mandy's body (summary, plan, report), the height rule and the choice
//! of stand-in. The title side: `preview_copy` (spawn, park, delete), `parlor` (frame thread), `probe_live`.
//!
//! Owner text: "Use Mandy as the separate tattoo-display model. Verify that Lucia's tattoo items fit Mandy's body,
//! remove Mandy's own tattoos before each capture, and use the clean underwear and up-do setup. Store the resulting
//! cards in Lucia's tattoo catalog so they appear when editing Lucia. If the tattoos genuinely cannot fit Mandy, fall
//! back to the clean Lucia model and report which items failed. Do not silently switch to option B."

use crate::probe_logic::{is_tattoo_category, PARLOR_BRA, PARLOR_BRIEF_F, PARLOR_UPDO, TATTOO_STRIP_ALL};

/// cs_mandy's model key (vise::game::model_hash64("cs_mandy"), findings/AC2).
pub const MANDY_MODEL: u64 = 0x9546_0bfd_b390_7738;
/// Mandy's own 2 stock arm tattoos (observed in parlor_bikini_spawned; 0xbdee046e is right wrist `tattoowristrt`
/// 0xb3024c9f, 0xa28df068 is right forearm `tattooarmlwrrt` 0x7fea21f5). Makeup slots (lipstick 0x9f7ce58f,
/// eyeshadow 0x8cbffd53, blush 0x83973cba) are NOT tattoos and are kept. Sorted.
pub const MANDY_OWN_TATTOOS: [u32; 2] = [0xa28d_f068, 0xbdee_046e];
/// Mandy's bikini pieces from her look 1 (owner's current parlor look, 12-13).
pub const MANDY_BIKINI: [u32; 2] = [0x191c_995c, 0x662d_9bf7];
/// Owner's chosen parlor hairstyle (Bun & Asymmetrical Side Fringe, tied up off the neck) and shoes (Ankle Strap
/// Stilettos, Light Pink Leather) from Mandy's current parlor look (12-13).
pub const MANDY_PARLOR_HAIR: u32 = 0x07f3_877b;
pub const MANDY_PARLOR_SHOES: u32 = 0xe4e0_ac2d;

pub fn is_mandy_tattoo(item: u32) -> bool {
    MANDY_OWN_TATTOOS.binary_search(&item).is_ok()
}

/// Who shows tattoos (`parlor_model = mandy|lucia`, default mandy).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParlorModel {
    Mandy,
    Lucia,
}

/// `parlor_model` from villain-wear-render.txt: (model, warning). The last line with the key wins; `#` starts a comment.
pub fn parse_model(text: &str) -> (ParlorModel, Option<String>) {
    match crate::probe_logic::config_value(text, "parlor_model").map(str::to_ascii_lowercase).as_deref() {
        None | Some("mandy") => (ParlorModel::Mandy, None),
        Some("lucia") => (ParlorModel::Lucia, None),
        Some(other) => (ParlorModel::Mandy, Some(format!("parlor_model = {other:?}: mandy or lucia; mandy used"))),
    }
}

/// The worn slots (item def +0x54) that hold a tattoo: Menyoo names.json `tattoos[].cat_hash` (140 places, joaat of the
/// place word, e.g. 0x0d1f1b4d = "tattoobackfull") together with catalog-tattoo-zones.tsv `grp=` (109, all among them).
/// A worn slot's def +0x54 equals Menyoo's cat_hash for every wardrobe item seen in our worn logs (16 of 16, 12-11);
/// for tattoos that is INFERRED (no tattoo was in those logs). Sorted.
pub const TATTOO_SLOTS: [u32; 137] = [
    0x006f_abe3, 0x012a_53de, 0x04d1_72f6, 0x082c_ae2b, 0x089b_9d09, 0x0c40_1bc2, 0x0d1f_1b4d, 0x0d9b_4bc4, 0x0fe6_2d1b, 0x1292_6679,
    0x1309_0c0c, 0x1509_eaff, 0x1527_e13c, 0x16af_092e, 0x17c0_9418, 0x17ca_fac2, 0x18c9_3acd, 0x1f1e_163b, 0x1f58_90a9, 0x2423_5ca1,
    0x256a_3a62, 0x25c3_fbe2, 0x2828_6d14, 0x2b32_474f, 0x2e3f_f261, 0x2eed_ce35, 0x2efc_9cdc, 0x302a_6ad5, 0x375c_d11a, 0x37ad_e687,
    0x399a_9c28, 0x399f_b475, 0x3a34_4dd0, 0x3e31_b83c, 0x4052_0ccd, 0x413d_a039, 0x4214_a25d, 0x4226_6c96, 0x44eb_5200, 0x47a5_d9db,
    0x4a15_1301, 0x4ac1_b72a, 0x4c32_8051, 0x4f5c_ffdc, 0x5093_45d4, 0x50c9_6f0a, 0x51e0_0d73, 0x533a_38d4, 0x5798_9f8a, 0x5939_ffe0,
    0x5969_339c, 0x5a52_cdb7, 0x5c4a_dac3, 0x5cfb_929b, 0x60b5_31c3, 0x63e6_86b7, 0x6594_d21d, 0x65cd_c12b, 0x66df_db06, 0x67c2_24c3,
    0x68a2_bd50, 0x6905_7228, 0x69da_bb8b, 0x6b39_70a2, 0x7054_a1bb, 0x70c9_9fc5, 0x75eb_5122, 0x764d_8a26, 0x766e_f65a, 0x7892_5e45,
    0x7bb4_3cd5, 0x7fea_21f5, 0x8111_acbd, 0x822a_4d8c, 0x86cc_072b, 0x8cf6_10fc, 0x8ec4_f0aa, 0x9410_e79c,
    0x97d5_8b97, 0x980c_20e1, 0x99ad_9136, 0x9ab1_c4de, 0x9f28_e232, 0xa34e_73fa, 0xa478_2c36, 0xa87a_2e0f, 0xaa69_96b4,
    0xab86_a011, 0xabb2_213b, 0xad66_6f11, 0xaef4_908b, 0xb0ea_2a38, 0xb249_c93b, 0xb28d_1f1a, 0xb302_4c9f, 0xb3a9_19f8, 0xb933_9a05,
    0xb9aa_0034, 0xba50_9595, 0xbba3_35b4, 0xbef4_a1e0, 0xc671_acaf, 0xc795_0f0f, 0xcdd2_0c03, 0xd069_da5a, 0xd249_82fd, 0xd37f_7931,
    0xd53a_cc89, 0xd5b7_625f, 0xd5cf_893b, 0xd75a_045f, 0xd775_abe6, 0xdb28_20cb, 0xdbd8_d6c2, 0xe0bb_7418, 0xe125_1173, 0xe232_c2d2,
    0xe3a1_7fe7, 0xe534_fd0f, 0xe85f_0996, 0xe8e4_417b, 0xe9e4_a2eb, 0xeb40_99ee, 0xeb63_6bb7, 0xebd5_70e3, 0xec45_046e, 0xed13_b364,
    0xf13c_c158, 0xf1ba_7686, 0xf3a5_6b84, 0xf4a6_aca1, 0xf969_c61b, 0xfc7d_53d9, 0xfcc0_c531, 0xfd51_ee81, 0xfd86_6d63, 0xfde1_c3b3,
];

/// Worn slots of clothing, hair and underwear (Menyoo names.json `wardrobe_items[].cat_hash`): every wardrobe slot but
/// hair colour, beard, moustache and stubble. Mandy's own pieces in these slots come off for the parlor: clothes,
/// shoes, bags, glasses, hats, masks, watches, gloves, her hairstyle (the parlor's up-do instead) and her underwear
/// (the parlor's clean underwear instead). Sorted.
pub const CLOTHING_SLOTS: [u32; 25] = [
    0x1b3e_549c, // shirts
    0x1d4c_528a, // pants
    0x37ae_0be7, // dress
    0x3f50_f104, // tanktops
    0x485e_e834, // jackets
    0x690f_fee0, // sweatshirts
    0x70d4_be6a, // jackets
    0x7505_ef42, // masks
    0x768b_c00a, // underwear
    0x777e_c6ef, // shoes
    0x7fe8_4e9e, // watches
    0x864b_03ae, // hair
    0x8fbe_d3b0, // bags
    0x9173_11a8, // shorts
    0x9925_c067, // hats
    0x9ee0_c21a, // bags
    0xa0d2_7180, // bags
    0xa0e3_ab7f, // skirts
    0xa997_270c, // underwear
    0xb717_4333, // tshirts
    0xb82d_0dba, // jackets
    0xd49a_5421, // shades
    0xd7c6_badd, // shoes
    0xe067_789f, // dress
    0xeabe_0032, // gloves
];

pub fn is_tattoo_slot(cat: u32) -> bool {
    TATTOO_SLOTS.binary_search(&cat).is_ok()
}

pub fn is_clothing_slot(cat: u32) -> bool {
    CLOTHING_SLOTS.binary_search(&cat).is_ok()
}

/// Mandy's own look made clean for the parlor (`own_base`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OwnBase {
    /// What she keeps (head, body, skin, eyes, brows, hair colour, anything not known as clothing or a tattoo), then
    /// her bikini (`Swim`) with her tied-up hair or the parlor's up-do, else the parlor's up-do, bra and briefs.
    /// Sorted, no repeats.
    pub keep: Vec<u32>,
    /// What she keeps of her own worn list (head, eyes, body, skin, ...): `keep` without the parlor's and the bikini's
    /// pieces. A built look that loses one of these is not applied (`protected_refused`). Sorted, no repeats.
    pub body: Vec<u32>,
    /// Her own tattoos (by the worn slot or the catalog's category): never in a parlor look.
    pub tattoos: Vec<u32>,
    /// Her clothes, shoes, accessories, hairstyle and underwear as she was made.
    pub clothes: Vec<u32>,
    /// Kept items whose slot is not a known one and that the catalog does not know (for the live check's log).
    pub unknown: Vec<(u32, u32)>,
}

/// Splits Mandy's worn list (item, worn slot) into what the parlor keeps and what comes off: a tattoo by its slot
/// (`TATTOO_SLOTS`) or the catalog (`is_tattoo_category`); clothing by its slot (`is_clothing_slot`) or a catalog
/// category the parlor strips (`TATTOO_STRIP_ALL`, hairstyles, underwear, bras). Then her bikini look's swimwear goes
/// on (owner 12-11: "the Mandy model with her bikini outfit") with her own hair when it is tied up, else the up-do;
/// without a bikini look the parlor's clean underwear and up-do (owner: "the clean underwear and up-do setup").
pub fn own_base(worn: &[(u32, u32)], swim: Option<&Swim>, cat: &mut dyn FnMut(u32) -> Option<String>) -> OwnBase {
    let mut o = OwnBase::default();
    let mut hair_color = Vec::new();
    for &(item, slot) in worn {
        let c = cat(item);
        let cs = c.as_deref().unwrap_or("");
        if is_tattoo_slot(slot) || is_tattoo_category(cs) || is_mandy_tattoo(item) {
            o.tattoos.push(item);
        } else if is_clothing_slot(slot) || TATTOO_STRIP_ALL.contains(&cs) || matches!(cs, "Hairstyles" | "Underwear" | "Bras & Bikini Tops") {
            o.clothes.push(item);
        } else {
            if c.is_none() {
                o.unknown.push((item, slot));
            }
            if cs == "Hair Color" {
                hair_color.push(item);
            }
            o.keep.push(item);
        }
    }
    // Hair Color stays in `keep` as Mandy's default, but is NOT protected in `body` so `display_base` can forward
    // the preview character's Hair Color item without triggering `protected_refused`.
    o.body = o.keep.iter().copied().filter(|i| !hair_color.contains(i)).collect();
    match swim {
        Some(s) => {
            o.keep.extend(s.top.iter().chain(&s.bottom).chain(&s.one).map(|p| p.0));
            o.keep.push(s.hair.filter(|h| h.2).map_or(MANDY_PARLOR_HAIR, |h| h.0));
            o.keep.push(MANDY_PARLOR_SHOES);
        }
        None => o.keep.extend([PARLOR_UPDO, PARLOR_BRA, PARLOR_BRIEF_F]),
    }
    for v in [&mut o.keep, &mut o.body, &mut o.tattoos, &mut o.clothes] {
        v.sort_unstable();
        v.dedup();
    }
    o.unknown.sort_unstable();
    o.unknown.dedup();
    o
}

// ------------------------------------------------------------------ Mandy's bikini look (owner 12-11)

/// What a piece of one of Mandy's looks is, for finding her bikini look (`classify`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PieceKind {
    Top,
    Bottom,
    /// A one-piece, or swimwear / underwear whose part is not known (it is treated as covering chest and hips).
    One,
    /// A hairstyle; `tied`: tied up off the neck (a bun, a knot, an up-do).
    Hair { tied: bool },
    /// Clothing over the body (tops, bottoms, dresses, jackets): such a look is not a bikini look.
    Covering,
    Other,
}

/// Worn slots of underwear (Menyoo "underwear", two cat hashes): swimwear of unknown part.
pub const UNDERWEAR_SLOTS: [u32; 2] = [0x768b_c00a, 0xa997_270c];
/// The hairstyle slot (Menyoo "hair").
pub const HAIR_SLOT: u32 = 0x864b_03ae;
/// Slots of clothing over the body (tshirts, tanktops, shirts, jackets, sweatshirts, pants, shorts, skirts, dresses).
pub const COVERING_SLOTS: [u32; 12] = [0xb717_4333, 0x3f50_f104, 0x1b3e_549c, 0xb82d_0dba, 0x70d4_be6a, 0x485e_e834, 0x690f_fee0, 0x1d4c_528a, 0x9173_11a8, 0xa0e3_ab7f, 0xe067_789f, 0x37ae_0be7];
const COVERING_CATS: [&str; 14] = [
    "T-Shirts & Tops",
    "Shirts",
    "Hoodies",
    "Sweatshirts",
    "Jackets & Coats",
    "Vests & Gilets",
    "Body Armor",
    "Dresses & Jumpsuits",
    "Coveralls & Unitards",
    "Outfits & Uniforms",
    "Pants",
    "Shorts",
    "Skirts",
    "Leggings",
];

/// A hairstyle name that is tied up off the neck.
pub fn tied_hair(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    ["bun", "knot", "updo", "up-do", "up do", "chignon", "topknot"].iter().any(|w| n.contains(w))
}

/// A piece by the catalog's category and name when known, else by its worn slot (item def +0x54 through the title's
/// item lookup).
pub fn classify(cat: Option<&str>, name: Option<&str>, slot: Option<u32>) -> PieceKind {
    // "People's Pieces" says nothing of where a piece is worn: the slot decides, as for a piece no catalog knows
    let cat = cat.filter(|c| *c != crate::probe_logic::PEOPLES_PIECES);
    let n = name.unwrap_or("").to_ascii_lowercase();
    let c = cat.unwrap_or("");
    if c == "Hairstyles" || (cat.is_none() && slot == Some(HAIR_SLOT)) {
        return PieceKind::Hair { tied: tied_hair(&n) };
    }
    if c == "Bras & Bikini Tops" || n.contains("bikini top") {
        return PieceKind::Top;
    }
    if c == "Bikini Bottoms & Leggings" || n.contains("bikini bottom") || n.contains("swim brief") {
        return PieceKind::Bottom;
    }
    if c == "Bodysuits & Swimsuits" || n.contains("swimsuit") || n.contains("monokini") || n.contains("bikini") {
        return PieceKind::One;
    }
    if c == "Underwear" {
        return match crate::probe_logic::underwear_part(&n) {
            Some("Bras & Bikini Tops") => PieceKind::Top,
            Some(_) => PieceKind::One,
            None => PieceKind::Bottom,
        };
    }
    if COVERING_CATS.contains(&c) {
        return PieceKind::Covering;
    }
    if cat.is_none() {
        if let Some(sl) = slot {
            if UNDERWEAR_SLOTS.contains(&sl) {
                return PieceKind::One;
            }
            if COVERING_SLOTS.contains(&sl) {
                return PieceKind::Covering;
            }
        }
    }
    PieceKind::Other
}

/// A piece's worn slot: the MetaPed table's (`table`), else the slot a worn list pairs it with (`worn`, item and
/// slot), else one learned this session (`learned`, people_slots). Zero slots are no slot.
pub fn piece_slot(table: Option<u32>, item: u32, worn: &[(u32, u32)], learned: impl Fn(u32) -> Option<u32>) -> Option<u32> {
    table
        .filter(|s| *s != 0)
        .or_else(|| worn.iter().find(|(i, s)| *i == item && *s != 0).map(|(_, s)| *s))
        .or_else(|| learned(item).filter(|s| *s != 0))
}

/// Mandy's bikini look: the look's index (game order) and its swimwear and hair, with their variants; `hair` =
/// (item, variant, tied up).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Swim {
    pub index: u16,
    pub top: Vec<(u32, u32)>,
    pub bottom: Vec<(u32, u32)>,
    pub one: Vec<(u32, u32)>,
    pub hair: Option<(u32, u32, bool)>,
}

impl Swim {
    /// The variants the parlor posts with these pieces (the hair's only when it is kept).
    pub fn vars(&self) -> Vec<(u32, u32)> {
        let mut v: Vec<(u32, u32)> = self.top.iter().chain(&self.bottom).chain(&self.one).copied().collect();
        v.extend(self.hair.filter(|h| h.2).map(|h| (h.0, h.1)));
        v
    }
}

/// The bikini look among Mandy's looks (index, (item, variant) pairs): a look with swimwear and no clothing over the
/// body; the one with the most swimwear pieces, the first of those in the title order. None = no such look.
pub fn pick_bikini(looks: &[(u16, Vec<(u32, u32)>)], kind: &mut dyn FnMut(u32) -> PieceKind) -> Option<Swim> {
    let mut best: Option<(usize, Swim)> = None;
    for (index, pairs) in looks {
        let mut s = Swim { index: *index, ..Swim::default() };
        let mut covering = false;
        for &(item, var) in pairs {
            match kind(item) {
                PieceKind::Top => s.top.push((item, var)),
                PieceKind::Bottom => s.bottom.push((item, var)),
                PieceKind::One => s.one.push((item, var)),
                PieceKind::Hair { tied } => s.hair = Some((item, var, tied)),
                PieceKind::Covering => covering = true,
                PieceKind::Other => {}
            }
        }
        let n = s.top.len() + s.bottom.len() + s.one.len();
        if n == 0 || covering {
            continue;
        }
        if best.as_ref().is_none_or(|(b, _)| n > *b) {
            best = Some((n, s));
        }
    }
    best.map(|(_, s)| s)
}

/// Which bikini parts hide a tattoo, by its place word (core tattoo_places source, e.g. "tattoochestlt"), else its
/// category: (top, bottom, one-piece).
pub fn covered_parts(place: Option<&str>, category: Option<&str>) -> (bool, bool, bool) {
    let has = |ws: &[&str]| place.is_some_and(|p| ws.iter().any(|w| p.contains(w)));
    let top = has(&["chest", "breast", "sternum", "cleav"]);
    let bottom = has(&["pelvis", "groin", "hip", "butt", "crotch"]);
    let torso = has(&["stomach", "torso", "ribs", "back", "belly", "navel", "waist", "abdo"])
        || (place.is_none() && category.is_some_and(|c| c == "Torso Tattoos" || c == "Back Tattoos"));
    (top, bottom, top || bottom || torso)
}

/// One shown look on the parlor copy: its base (`display_base`) with the preview on top; the capture's tattoo block
/// (`clear_tattoos`) takes every other tattoo off. A bikini piece over the preview's place comes off for this look
/// only (owner 12-11: "strip just that bikini piece for that tattoo"), and the parlor's bra or briefs go on only when
/// nothing else covers the chest or the hips then ("so the card is never bare").
pub fn mandy_look(display: &[u32], preview: Option<u32>, clear_tattoos: bool, stand: &crate::probe_logic::ParlorStand, place: Option<&str>, cat: &mut dyn FnMut(u32) -> Option<String>) -> crate::probe_logic::Composed {
    let mut c = crate::probe_logic::Composed { look: display.to_vec(), replaced: Vec::new(), stripped: Vec::new() };
    if clear_tattoos {
        let (keep, off): (Vec<u32>, Vec<u32>) = c.look.iter().partition(|&&i| Some(i) == preview || (!is_mandy_tattoo(i) && !cat(i).is_some_and(|k| is_tattoo_category(&k))));
        c.look = keep;
        c.stripped.extend(off);
    }
    // only a tattoo is previewed on her: a pick left from another tab (run 38, 12-11: a mask pick went on Mandy in
    // the Tattoos tab, "it also isn't removing mask") is not put on
    let preview = preview.filter(|&p| {
        let t = cat(p).as_deref().is_some_and(is_tattoo_category);
        if !t {
            c.stripped.push(p);
        }
        t
    });
    if let Some(p) = preview {
        c.look.push(p);
        let pc = cat(p);
        if pc.as_deref().is_some_and(is_tattoo_category) {
            let (top, bottom, one) = covered_parts(place, pc.as_deref());
            let off: Vec<u32> = c.look.iter().copied().filter(|i| (top && stand.top.contains(i)) || (bottom && stand.bottom.contains(i)) || (one && stand.one.contains(i))).collect();
            if !off.is_empty() {
                c.look.retain(|i| !off.contains(i));
                c.stripped.extend(off);
                let any = |v: &[u32]| c.look.iter().any(|i| v.contains(i));
                let upper = any(&stand.top) || any(&stand.one) || c.look.contains(&PARLOR_BRA);
                let lower = any(&stand.bottom) || any(&stand.one) || c.look.contains(&PARLOR_BRIEF_F);
                if !upper {
                    c.look.push(PARLOR_BRA);
                }
                if !lower {
                    c.look.push(PARLOR_BRIEF_F);
                }
            }
            // Drop parlor heels for ankle/foot tattoos so the strap never hides the ink
            if place.is_some_and(|pl| pl.contains("ankle") || pl.contains("feet")) && c.look.contains(&MANDY_PARLOR_SHOES) {
                c.look.retain(|&i| i != MANDY_PARLOR_SHOES);
                c.stripped.push(MANDY_PARLOR_SHOES);
            }
            // Swap loose hair to tied-up parlor bun (keeping custom hair tint) for ear, neck, and upper-back tattoos
            // so hair never drapes over the ink (owner 12-14).
            if place.is_some_and(|pl| pl.contains("ear") || pl.contains("neck") || pl.contains("backupr"))
                || pc.as_deref() == Some("Neck Tattoos")
            {
                swap_to_updo(&mut c, cat);
            }
        }
    } else if crate::probe_logic::capture_updo_on() {
        // Base shot of an ear, neck, or upper-back tattoo group: match the item shot's tied-up bun so base/item diff
        // isolates only the tattoo ink.
        swap_to_updo(&mut c, cat);
    }
    c.look.sort_unstable();
    c.look.dedup();
    c.stripped.sort_unstable();
    c.stripped.dedup();
    c
}

fn swap_to_updo(c: &mut crate::probe_logic::Composed, cat: &mut dyn FnMut(u32) -> Option<String>) {
    let mut dropped = Vec::new();
    c.look.retain(|&i| {
        let is_hair = i != MANDY_PARLOR_HAIR && cat(i).as_deref() == Some("Hairstyles");
        if is_hair {
            dropped.push(i);
        }
        !is_hair
    });
    if !dropped.is_empty() || !c.look.contains(&MANDY_PARLOR_HAIR) {
        c.stripped.extend(dropped);
        c.look.push(MANDY_PARLOR_HAIR);
    }
}

/// The look the parlor copy wears as its base: Mandy's clean own look plus the preview character's tattoos,
/// current hairstyle, and Hair Color item (owner 12-14: keep Mandy's preview hairstyle and hair color on the
/// tattoo parlor copy; none of the preview's clothes or body pieces). Sorted, no repeats.
pub fn display_base(own: &[u32], lucia_base: &[u32], cat: &mut dyn FnMut(u32) -> Option<String>) -> Vec<u32> {
    let mut v = own.to_vec();
    let mut user_hair = Vec::new();
    let mut user_hair_color = Vec::new();
    for &i in lucia_base {
        if let Some(c) = cat(i) {
            if is_tattoo_category(&c) {
                v.push(i);
            } else if c == "Hairstyles" {
                user_hair.push(i);
            } else if c == "Hair Color" {
                user_hair_color.push(i);
            }
        }
    }
    if !user_hair.is_empty() {
        v.retain(|&i| i != MANDY_PARLOR_HAIR && i != PARLOR_UPDO && cat(i).as_deref() != Some("Hairstyles"));
        v.extend(user_hair);
    }
    if !user_hair_color.is_empty() {
        v.retain(|&i| cat(i).as_deref() != Some("Hair Color"));
        v.extend(user_hair_color);
    }
    v.sort_unstable();
    v.dedup();
    v
}

/// Lookups per frame-thread tick of the fit check (as `FitTable`).
pub const SWEEP_PER_TICK: usize = 400;

/// The title's fit answer for each of Lucia's tattoo items on Mandy's body (owner: "verify that Lucia's tattoo items
/// fit Mandy's body"): asked a slice per tick through the takeover's fit lookup (metaped type lookup, `takeover_misfit`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FitSweep {
    pub items: Vec<u32>,
    cursor: usize,
    pub fits: Vec<u32>,
    pub refused: Vec<u32>,
    /// No answer (the lookup is not available): neither fits nor refused.
    pub unknown: Vec<u32>,
    pub mtype: u8,
}

impl FitSweep {
    pub fn new(mut items: Vec<u32>, mtype: u8) -> FitSweep {
        items.sort_unstable();
        items.dedup();
        FitSweep { items, mtype, ..FitSweep::default() }
    }

    pub fn done(&self) -> bool {
        self.cursor >= self.items.len()
    }

    /// Asks the next `per` items. Err = a lookup faulted (the sweep stops; the plan says so).
    pub fn step(&mut self, per: usize, fit: &mut dyn FnMut(u8, u32) -> Result<Option<bool>, ()>) -> Result<(), ()> {
        let end = (self.cursor + per.max(1)).min(self.items.len());
        for k in self.cursor..end {
            let i = self.items[k];
            match fit(self.mtype, i)? {
                Some(true) => self.fits.push(i),
                Some(false) => self.refused.push(i),
                None => self.unknown.push(i),
            }
            self.cursor = k + 1;
        }
        Ok(())
    }
}

/// Where the tattoo cards are shown (`plan`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Plan {
    /// On Mandy, except `refused` (shown on the clean Lucia copy instead and reported).
    Mandy { refused: Vec<u32> },
    /// The whole block on the clean Lucia copy, with the reason (reported, never silent).
    AllLucia { why: String },
}

/// "Nearly all refuse" (owner): this share of the tattoo items or more refused on Mandy moves the whole block to Lucia.
pub const ALL_LUCIA_SHARE: f32 = 0.9;

/// The plan from a finished sweep (`faulted`: a lookup faulted on the way). Unknown answers for most items mean the fit
/// could not be verified: Lucia (owner: verify, else fall back and report).
pub fn plan(s: &FitSweep, faulted: bool) -> Plan {
    let n = s.items.len();
    if faulted {
        return Plan::AllLucia { why: "the fit lookup faulted".into() };
    }
    if n == 0 {
        return Plan::Mandy { refused: Vec::new() };
    }
    if s.unknown.len() * 2 > n {
        return Plan::AllLucia { why: format!("the fit lookup gave no answer for {} of {n} items", s.unknown.len()) };
    }
    if s.refused.len() as f32 >= n as f32 * ALL_LUCIA_SHARE {
        return Plan::AllLucia { why: format!("{} of {n} tattoo items do not fit Mandy", s.refused.len()) };
    }
    let mut refused = s.refused.clone();
    refused.sort_unstable();
    Plan::Mandy { refused }
}

/// The summary line's fields (`parlor_fit`): counts and the first refused ids.
pub fn summary(s: &FitSweep, p: &Plan) -> Vec<(&'static str, String)> {
    let ids = |v: &[u32]| if v.is_empty() { "-".to_string() } else { v.iter().take(24).map(|i| format!("{i:08x}")).collect::<Vec<_>>().join(",") };
    vec![
        ("mtype", s.mtype.to_string()),
        ("items", s.items.len().to_string()),
        ("fits", s.fits.len().to_string()),
        ("refused", s.refused.len().to_string()),
        ("unknown", s.unknown.len().to_string()),
        ("refused_ids", ids(&s.refused)),
        ("plan", match p {
            Plan::Mandy { .. } => "mandy".into(),
            Plan::AllLucia { .. } => "all_lucia".into(),
        }),
        ("why", match p {
            Plan::Mandy { refused } if refused.is_empty() => "every_item_fits".into(),
            Plan::Mandy { .. } => "refused_items_on_lucia".into(),
            Plan::AllLucia { why } => why.replace(' ', "_"),
        }),
    ]
}

/// The report beside the DLL (villain-wear-parlor-fit.md, copied into findings/DG-mandy-parlor.md by the live run):
/// the plan, the counts and every refused item with its name and category.
pub fn report(s: &FitSweep, p: &Plan, lucia_mtype: Option<u8>, height: Option<(f32, f32)>, name: &dyn Fn(u32) -> (String, String)) -> String {
    let mut t = String::from("# Mandy parlor: fit of Lucia's tattoo items on Mandy (written by the DLL)\n\n");
    t.push_str(&format!("- Mandy metaped type {}, Lucia's {}\n", s.mtype, lucia_mtype.map_or("not read".into(), |m| m.to_string())));
    if let Some((m, l)) = height {
        let (r, ok) = height_check(m, l);
        t.push_str(&format!("- size factor Mandy {m:.3}, Lucia {l:.3}: {:.0} percent of Lucia ({})\n", r * 100.0, if ok { "passes the 90 percent rule" } else { "FAILS the 90 percent rule" }));
    }
    t.push_str(&format!("- tattoo items {}: fit {}, refused {}, no answer {}\n", s.items.len(), s.fits.len(), s.refused.len(), s.unknown.len()));
    match p {
        Plan::Mandy { refused } if refused.is_empty() => t.push_str("- plan: every tattoo card on Mandy\n"),
        Plan::Mandy { refused } => t.push_str(&format!("- plan: tattoo cards on Mandy; {} refused items on the clean Lucia copy (listed below)\n", refused.len())),
        Plan::AllLucia { why } => t.push_str(&format!("- plan: the WHOLE tattoo block on the clean Lucia copy ({why})\n")),
    }
    if !s.refused.is_empty() {
        t.push_str("\n| item | name | category |\n|---|---|---|\n");
        for &i in &s.refused {
            let (n, c) = name(i);
            t.push_str(&format!("| {i:08x} | {} | {} |\n", n.replace('|', "/"), c.replace('|', "/")));
        }
    }
    t
}

/// Owner's adult rule (core `height`): Mandy must be at least 90 percent of Lucia's size. (ratio, passes), from both
/// size factors (model data +0x1CC) as read live.
pub fn height_check(mandy: f32, lucia: f32) -> (f32, bool) {
    if !(mandy.is_finite() && lucia.is_finite()) || lucia <= 0.0 {
        return (0.0, false);
    }
    let r = mandy / lucia;
    (r, r >= cac_core::height::ADULT_RATIO)
}

/// The facts that choose the stand-in for this takeover tick (`choose`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Choose {
    /// `parlor_model = mandy`.
    pub mandy: bool,
    /// The edited copy is Lucia (the played lead or the other lead).
    pub lucia_target: bool,
    /// Parlor mode (the Tattoos tab or the capture's tattoo block).
    pub parlor_on: bool,
    /// The card capture's tattoo block runs (`PARLOR_CAPTURE`). Owner 12-11 (run 37): "It should apply whatever
    /// character we're using, but for the captures of tattoos I want the mandy model in her story bikini outfit": the
    /// live Tattoos tab always shows the edited character's own copy; Mandy stands in only for tattoo cards.
    pub capture: bool,
    /// The parlor copy stands, is found in memory and its clean look is known.
    pub ready: bool,
    /// The parlor copy cannot be used this session (spawn, height, dressing).
    pub failed: bool,
    /// The fit check finished (`plan` known).
    pub checked: bool,
    /// The plan moved the whole block to Lucia.
    pub all_lucia: bool,
    /// The capture's current group is one of Mandy's refused items (`LUCIA_BIT` in its view code).
    pub capture_on_lucia: bool,
    /// The current pick is an item Mandy refused.
    pub pick_refused: bool,
    /// The takeover holds Lucia's look book (so Keep, Undo and Wear stay Lucia's while Mandy shows).
    pub book: bool,
}

/// Ok = the takeover dresses the parlor copy this tick; Err(why) = the Lucia copy (why, for the log).
pub fn choose(c: &Choose) -> Result<(), &'static str> {
    if !c.mandy {
        return Err("parlor_model_lucia");
    }
    if !c.lucia_target {
        return Err("not_editing_lucia");
    }
    if !c.parlor_on {
        return Err("parlor_off");
    }
    if !c.capture {
        return Err("live_browsing");
    }
    if c.failed {
        return Err("parlor_copy_failed");
    }
    if !c.ready {
        return Err("parlor_copy_not_ready");
    }
    if !c.checked {
        return Err("fit_not_checked");
    }
    if c.all_lucia {
        return Err("plan_all_lucia");
    }
    if c.capture_on_lucia {
        return Err("capture_refused_group");
    }
    if c.pick_refused {
        return Err("pick_refused_by_mandy");
    }
    if !c.book {
        return Err("no_look_book");
    }
    Ok(())
}

/// The parlor copy is made (unseen, beside the lead copy) only while it can be needed: Mandy wanted, not failed, the
/// copy is Lucia and the card capture still has tattoo cards to take (`capture_wants`). Never for live browsing alone
/// (owner 12-11 run 37: the Tattoos tab shows the character being edited).
pub fn spawn_wanted(mandy: bool, failed: bool, lucia_copy: bool, capture_wants: bool) -> bool {
    mandy && !failed && lucia_copy && capture_wants
}

/// Mandy's model looks as read are usable: at least one look lists pieces. Run 37 (12-11): all 9 of cs_mandy's looks
/// came back with 0 pieces because they were read at frame 1445, before her model was requested (parlor_loading at
/// frame 1455); the composer lists a look's pieces only once the model's files are in. Such a read is tried again
/// once she stands (`LOOK_TRIES`).
pub fn looks_usable(looks: &[(u16, Vec<(u32, u32)>)]) -> bool {
    looks.iter().any(|(_, p)| !p.is_empty())
}

/// Reads of Mandy's looks before the parlor gives up on them (then her spawned look, then the plain underwear).
pub const LOOK_TRIES: u8 = 3;

/// Her bikini when no model look is readable: her look as spawned (worn items with their slots), when it is swimwear
/// with nothing over it (`pick_bikini` on it as look `SPAWNED_LOOK`). Variants: none given (the dressing takes her own
/// from her captured pairs).
pub const SPAWNED_LOOK: u16 = u16::MAX;

pub fn spawned_bikini(worn: &[(u32, u32)], kind: &mut dyn FnMut(u32) -> PieceKind) -> Option<Swim> {
    let pairs: Vec<(u32, u32)> = worn.iter().map(|&(i, _)| (i, 0)).collect();
    pick_bikini(&[(SPAWNED_LOOK, pairs)], kind)
}

/// Her own pieces a built look must not lose (run 37, 12-11, "head became invisible"): every kept piece of her worn
/// list (head, eyes, body, skin) that is not the parlor's or her bikini's. From the second tattoo preview on the title's
/// INSERT_OUTFIT_COLLECTION_ITEM refused 0x9342c964 (eyes slot 0xea24b45e), 0x9a933fc0 and 0xda41b1ae (a head, Z-ROX
/// HEADS) in every look (coll_built refused=3, takeover_coll_worn missing those 3), so she was dressed without a head;
/// after that apply her own worn list had 29 pieces (head gone for good). The refused ones among `protect` (None =
/// nothing protected was refused).
pub fn protected_refused(refused: &[u32], protect: &[u32]) -> Option<Vec<u32>> {
    let v: Vec<u32> = refused.iter().copied().filter(|i| protect.contains(i)).collect();
    (!v.is_empty()).then_some(v)
}

/// The capture's tattoo jobs wait while this is true: Mandy is wanted but not decided yet (the copy is coming or the
/// fit check runs). Never when the parlor copy failed (the block runs on Lucia and the report says why).
pub fn pending(mandy: bool, lucia_target: bool, failed: bool, checked: bool) -> bool {
    mandy && lucia_target && !failed && !checked
}
