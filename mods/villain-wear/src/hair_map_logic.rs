//! Painted strand colour maps, the pure part: one colour per strand group and segment of a colour set.
//!
//! Ported from Modmee Character Editor 0.31.16 `haircol.inc` / `haircol_game.inc` (KLVS and Z-ROX,
//! GPL-3.0-or-later; credit "KLVS and Z-ROX"): `HcMapColours`, `HcPick`, `hc_strand`, `hc_palette` (mapped part),
//! `hc_paint`, `hc_ramp_image(exact)`, and the isolation check of `hc_check_snapshot`. Reimplemented in Rust from what
//! that code does; nothing here touches the title.
//!
//! A set's four ramps are four strand groups (Modmee: "All hair or a strand group, then Full length, Roots, Upper,
//! Lower or Tips. The effect depends on which groups the hairstyle uses"). A map holds the 16 root-to-tip colours of
//! each group as the title draws them; the four anchors are colours 0, 5, 10 and 15 (Roots, Upper, Lower, Tips).
//! Painting an anchor re-mixes only the colours next to it, so the other groups and the other end of the strand keep
//! their own (even non-linear) colours. `strand_zones_logic` uses the group side (one zone per group); the Hair tab
//! panel can use both once its file format carries a map (cac-menu findings/EM-fur-strand-zones.md, open item).

use cac_body_pure::haircol as hc;

/// The rendered colours of a set: `[group][root .. tip]`, packed like the title's (`hc::pack`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MapColours {
    pub px: [[u32; 16]; 4],
}

impl Default for MapColours {
    fn default() -> Self {
        MapColours { px: [[0; 16]; 4] }
    }
}

/// What a paint touches: group 0 = all groups, 1..=4 one group (ramp group-1); part 0 = full length,
/// 1..=4 Roots / Upper / Lower / Tips (anchor colour 5 * (part-1)).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pick {
    pub group: u8,
    pub part: u8,
}

pub fn unpack(p: u32) -> [f32; 3] {
    [0, 1, 2].map(|ch| ((p >> (8 * ch)) & 255) as f32 / 255.0)
}

/// Modmee `hc_paint` on a map: `rgb` onto the picked groups and segment. Full length fills the row; an anchor is
/// set and only the colours within 4 of it re-mixed from the row's four anchors (the title's mixing, `hc::bake_ramp`).
/// `Pick::default()` (all hair, full length) fills every row.
pub fn paint(map: &mut MapColours, pick: Pick, rgb: [f32; 3]) -> bool {
    if pick.group > 4 || pick.part > 4 {
        return false;
    }
    let packed = hc::pack(rgb);
    for r in 0..4 {
        if pick.group != 0 && pick.group as usize != r + 1 {
            continue;
        }
        let row = &mut map.px[r];
        if pick.part == 0 {
            *row = [packed; 16];
            continue;
        }
        let i = pick.part as usize - 1;
        let mut st = [[0f32; 3]; 4];
        for (a, s) in st.iter_mut().enumerate() {
            *s = unpack(row[5 * a]);
        }
        st[i] = rgb;
        let (baked, _) = hc::bake_ramp(&st);
        let lo = (5 * i).saturating_sub(4);
        let hi = (5 * i + 4).min(15);
        row[lo..=hi].copy_from_slice(&baked[lo..=hi]);
        row[5 * i] = packed;
    }
    true
}

/// Modmee `hc_check_snapshot`, the pure half: on a copy of a live map, paints each group's each anchor and counts
/// the edits that changed only that anchor's neighbourhood. Returns (distinct rows, isolated edits of 16).
pub fn isolation_check(base: &MapColours) -> (usize, usize) {
    let mut distinct = 0;
    let mut passed = 0;
    let magenta = hc::rgb(300, 100, 100);
    for r in 0..4 {
        distinct += (0..r).all(|k| base.px[r] != base.px[k]) as usize;
        for i in 0..4 {
            let mut t = *base;
            paint(&mut t, Pick { group: r as u8 + 1, part: i as u8 + 1 }, magenta);
            let mut ok = t.px[r][i * 5] == hc::pack(magenta);
            for k in 0..4 {
                for j in 0..16 {
                    if k != r || (j as i32 - (i * 5) as i32).abs() >= 5 {
                        ok &= base.px[k][j] == t.px[k][j];
                    }
                }
            }
            passed += ok as usize;
        }
    }
    (distinct, passed)
}
