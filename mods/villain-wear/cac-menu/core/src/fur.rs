//! Fur / mascot items (owner 12-11: "Make the fur items unisex"): every item of `villain-wear-furry.tsv` is offered on
//! both bodies, whatever the item's rig. Most of them exist only for the male rig (garment_*novelty_mr1_*,
//! costumeanimal_mr1_*); where the title also has the female-rig piece of the same design, the two are TWINS: the menu
//! shows them as one card (same name) and the takeover uses the twin when the title says the picked one does not fit the
//! body (`crossfit`).
//!
//! Twins (agent B 12-11, title data read only: metaped records of packs.rpf and its 0DRP pack tables, drawable names via
//! tools/meshrender, colour bytes via tools/furmat; findings/DC-furry-items.md): same mesh number on the other rig and
//! the same tint bytes and zone texture (PROVEN equal bytes), or (onesie) the same material override key (INFERRED).

/// (male-rig item, female-rig item).
pub const TWINS: [(u32, u32); 5] = [
    (0x54a6_0902, 0x4b7b_1777), // masksnovelty 048 (rabbit mesh), plain: tint 00 00 00, zone 1_3:4363
    (0x5255_520e, 0x7462_9077), // masksnovelty 048, tint 76 67 62
    (0x6926_7fb0, 0xe708_f5c2), // masksnovelty 048, tint ee 06 ee
    (0xa044_6deb, 0xd1ce_4b4d), // masksnovelty 048, tint 52 06 51
    (0x696f_8cd4, 0xad37_e894), // costumeanimal 000 onesie, material 228ee579 (INFERRED: tints 06 06 06 vs 00 00 00)
];

/// The other rig's piece of the same design.
pub fn twin(item: u32) -> Option<u32> {
    TWINS.iter().find_map(|&(m, f)| if m == item { Some(f) } else if f == item { Some(m) } else { None })
}

/// The piece of a twin pair made for this body's rig (owner 12-12: a female body got the male-rig mesh, the unisex
/// list made the title's fit check pass so the misfit twin swap never ran). `female`: the body is female.
/// None = keep `item` (no twin, or it is already the body's rig).
pub fn rig_twin(item: u32, female: bool) -> Option<u32> {
    TWINS.iter().find_map(|&(m, f)| if female && m == item { Some(f) } else if !female && f == item { Some(m) } else { None })
}

/// What the takeover does with a fur pick the title says does not fit the body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CrossFit {
    /// Not a fur item: refused as before.
    Refuse,
    /// The twin fits: show it instead.
    UseTwin(u32),
    /// No fitting twin: put it on anyway (the title may still refuse it; logged).
    Apply,
}

/// `is_fur`: the item is on the fur list; `twin_fits`: the title's fit answer for its twin (None: no twin, or no answer).
pub fn crossfit(item: u32, is_fur: bool, twin_fits: Option<bool>) -> CrossFit {
    if !is_fur {
        return CrossFit::Refuse;
    }
    match (twin(item), twin_fits) {
        (Some(t), Some(true)) => CrossFit::UseTwin(t),
        _ => CrossFit::Apply,
    }
}

/// Items findings/DK-black-materials/affected-items.tsv found drawn (near) jet black on their cards (63, sorted): the
/// item's colour composite missed at dressing (DK s0, INFERRED strong).
pub const BLACK_PRONE: [u32; 63] = [0x07ad_e72b, 0x09e2_13de, 0x161f_e7d1, 0x249d_1f28, 0x2987_5780, 0x310c_2f19, 0x324d_2df4, 0x363c_f0eb, 0x378f_d267, 0x452f_8ed0, 0x45b8_d964, 0x45d4_3ef2, 0x483a_60f4, 0x548d_e38c, 0x56c9_e924, 0x588c_7d01, 0x5eef_f974, 0x5fbc_5b9f, 0x5ff8_b2d8, 0x6438_2d50, 0x6976_bd84, 0x6d69_ba21, 0x6d9c_24f7, 0x6f44_e2fa, 0x70ab_c40c, 0x7d1e_b0ba, 0x81cf_aede, 0x8480_7af7, 0x854e_5478, 0x89c8_b24a, 0x8ab7_40ad, 0x8c9a_28f1, 0x8e3d_6460, 0x8f8e_0874, 0x94ee_c470, 0x9aeb_0236, 0x9fa6_4231, 0xa660_c309, 0xacea_802e, 0xb20e_9fb0, 0xb466_16cc, 0xb577_082f, 0xb642_0735, 0xb665_51d9, 0xc0de_f5cb, 0xc41b_0ca9, 0xc9b9_744d, 0xc9db_2102, 0xcd41_88b1, 0xce38_38d5, 0xcef0_c91b, 0xd2a9_a9c6, 0xd40d_69f7, 0xd6d7_f89b, 0xdf52_69a6, 0xe39c_feba, 0xe556_cf37, 0xe832_a1b2, 0xf68d_a49f, 0xf92f_9309, 0xfbf9_0a01, 0xfe83_4c66, 0xfee2_a9d6];

/// After this long on the copy, a fur or black-prone pick is dressed once more (DK s5 fix 2: a second apply, with all
/// assets resident, builds the colour composite a race missed). Once per preview: bounded.
pub const COLOUR_REAPPLY_MS: u64 = 1_000;

/// The pick gets its one colour re-apply now: a fur item or a black-prone one, worn (`!gone`), shown for
/// `COLOUR_REAPPLY_MS`, and not yet re-applied in this preview (`done`).
pub fn colour_reapply_due(item: u32, is_fur: bool, gone: bool, shown_ms: u64, done: bool) -> bool {
    !done && !gone && shown_ms >= COLOUR_REAPPLY_MS && (is_fur || BLACK_PRONE.binary_search(&item).is_ok())
}
