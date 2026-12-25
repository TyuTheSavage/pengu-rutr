//! Fingernails + toenails simultaneous wear and feet-camera routing (clean-room Rust).
//!
//! Separates nail replacement by sub-category (`NailKind::Fingernails` vs `NailKind::Toenails`),
//! matching how makeup sub-categories coexist so equipping fingernails (`0xB7F3ECA1`) never strips
//! toenails and vice versa. Also routes toenail/pedicure browsing to the `Feet` camera framing
//! (`SKEL_L_Foot` `0x3EC3BB37` / `SKEL_R_Foot` `0xAFCE3373`, bone tags 14201 / 52301).

/// Engine slot hashes for fingernails (primary, alt, proxy).
pub const FINGERNAIL_SLOTS: [u32; 3] = [0xB7F3_ECA1, 0xC97C_0C01, 0x2F85_56CD];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NailKind {
    Fingernails,
    Toenails,
}

impl NailKind {
}

/// Classifies a nail item from its engine slot hash (when known), catalog category, and item name.
pub fn classify_nail(slot: Option<u32>, category: &str, name: &str) -> Option<NailKind> {
    let cat_l = category.to_ascii_lowercase();
    let name_l = name.to_ascii_lowercase();

    if cat_l == "toenails"
        || cat_l == "pedicure"
        || name_l.contains("toenail")
        || name_l.contains("toe nail")
        || name_l.contains("pedicure")
        || name_l.contains("foot_nail")
        || name_l.contains("toes_")
    {
        return Some(NailKind::Toenails);
    }
    if slot.is_some_and(|s| FINGERNAIL_SLOTS.contains(&s)) {
        return Some(NailKind::Fingernails);
    }
    if cat_l == "nails" || cat_l == "fingernails" || cat_l == "manicure" {
        return Some(NailKind::Fingernails);
    }
    None
}

/// Returns `true` when browsing `(category, item_name)` should use the `Feet` camera framing.
pub fn wants_feet_camera(category: &str, item_name: &str) -> bool {
    let cat_l = category.to_ascii_lowercase();
    if matches!(cat_l.as_str(), "shoes" | "socks" | "feet" | "toenails" | "pedicure") {
        return true;
    }
    classify_nail(None, category, item_name) == Some(NailKind::Toenails)
}
