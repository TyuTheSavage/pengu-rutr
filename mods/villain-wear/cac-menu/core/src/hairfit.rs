//! Hairstyles and the head they are made for (Modmee 0.31.19 hairfit.inc / hairwear.inc, Modmee; built on Z-ROX
//! research, credit "KLVS and Z-ROX", GPL-3.0-or-later). Facts from the title's 1.0.2.1 wardrobe and drawable tables:
//! each style's base drawable rig (1 = women's fr1, 2 = men's mr1), whether a hat state exists on that rig, and its cut
//! family (the base drawable's cut before the rig suffix). A rig tag is not proof of a fit on every sculpted head.
//!
//! [`rig_twin`]: a style worn on the other body is swapped for the same cut made for that body, only where Modmee
//! checked the pair in the title (owner 12-13: "take what you can from Modmee"; their 0.31.17 Mullet fit).

/// Pairs checked in the title: (men's rig style, the women's rig style of the same cut).
/// Platinum Undercut Mullet floats on a female head; Choppy Mullet is its fitted cut (Modmee hairwear.inc).
pub const CHECKED: [(u32, u32); 1] = [(0x30d3_1103, 0x5063_c02a)];

/// The style to put on `female` (true) or male in place of `item`: the checked same-cut style of that body's rig.
pub fn rig_twin(item: u32, female: bool) -> Option<u32> {
    CHECKED.iter().find_map(|&(men, women)| match (female, item) {
        (true, i) if i == men => Some(women),
        _ => None,
    })
}
