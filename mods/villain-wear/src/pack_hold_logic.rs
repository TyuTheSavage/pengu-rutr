//! Pack hold, the pure part (findings/DW-pack-hold-build.md; findings/DQ-unloaded-packs.md s7-8, route A).
//!
//! A pack-only item (the 15 fur ids of villain-wear-unavailable.tsv, the 199 pack-only People's Pieces) is known to
//! the title only while the "0DRP" pack holding its record is merged, and that pack is its OWNER MODEL's wardrobe (model
//! record +0x21C, DQ s8.1). INSERT_OUTFIT_COLLECTION_ITEM, the fit lookup and BuildItemKey never load packs (DQ s7.1);
//! a request for the owner's look does (run 38, cs_raul: pack 1861 read, our builds accepted his piece, refused again
//! ~1 min after nothing held it). So while such an item is previewed, kept or worn, the owner's look stays asked for.
//!
//! Here: the config key, the item -> owner table (`villain-wear-pack-owners.tsv`), which unavailable ids the menu still
//! hides, and the per-owner hold machine with Modmee's timings (creator.inc `hold_outfit`, wear.inc retry policy; KLVS
//! and Z-ROX, GPL-3.0-or-later; facts only): wait up to 9 s for an owner, re-ask after 15 s, drop 30 s after the last
//! use, back off 1, 2, 4, 8, 16 min after a refusal. The look request (Kerosene looks.cpp, ACDevkit, MIT: re-asked each
//! second) goes first; the model + outfit request with its explicit release (Modmee) is added when the look request has
//! not brought the items in after `LOOK_FALLBACK_MS`. No I/O here: `dll/src/pack_hold.rs` is the title side.
//! Host-tested by dll/probe-pure.

use std::collections::HashMap;

use crate::probe_logic::config_value;

pub const KEY: &str = "pack_hold";
/// The table beside the DLL (repo copy at the cac-menu root, made by tools/gen_pack_owners.py).
pub const FILE: &str = "villain-wear-pack-owners.tsv";

/// `pack_hold = off|on` (default ON for owner testing; anything else is on, with a warning).
pub fn parse_mode(cfg_text: &str) -> (bool, Option<String>) {
    match config_value(cfg_text, KEY).map(|v| v.to_ascii_lowercase()) {
        None => (true, None),
        Some(v) => match v.as_str() {
            "on" | "" => (true, None),
            "off" => (false, None),
            _ => (true, Some(format!("{KEY} = {v}: not off|on; on"))),
        },
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Owner {
    pub key: u64,
    pub name: String,
}

/// item -> owner model.
pub type Owners = HashMap<u32, Owner>;

fn hex(s: &str) -> &str {
    let s = s.trim();
    s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s)
}

/// `item<TAB>owner_key<TAB>owner_model<TAB>source`, `#` comments: (table, numbers of unreadable lines).
pub fn parse_owners(text: &str) -> (Owners, Vec<usize>) {
    let mut out = Owners::new();
    let mut bad = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.split('#').next().unwrap_or("");
        if line.trim().is_empty() {
            continue;
        }
        let mut cols = line.split('\t');
        let item = hex(cols.next().unwrap_or(""));
        let key = hex(cols.next().unwrap_or(""));
        let name = cols.next().unwrap_or("").trim().to_string();
        match (u32::from_str_radix(item, 16), u64::from_str_radix(key, 16)) {
            (Ok(i), Ok(k)) if i != 0 && k != 0 && item.len() <= 8 && key.len() <= 16 => {
                out.insert(i, Owner { key: k, name });
            }
            _ => bad.push(n + 1),
        }
    }
    (out, bad)
}

/// The unavailable ids the menu still hides: with the hold on, only those whose owner is not known.
pub fn still_unavailable(unavailable: impl IntoIterator<Item = u32>, owners: &Owners, on: bool) -> Vec<u32> {
    let mut v: Vec<u32> = unavailable.into_iter().filter(|i| !on || !owners.contains_key(i)).collect();
    v.sort_unstable();
    v
}

// ---------------------------------------------------------------------------------------------------- timings

/// The look request alone gets this long; then the model + outfit request is added (Kerosene: looks in ~0.5 s).
pub const LOOK_FALLBACK_MS: u64 = 4_000;
/// The look request is asked again this often while the items are not in (Kerosene: each second).
pub const LOOK_REASK_MS: u64 = 1_000;
/// Asked, not in for this long: asked again (Modmee). While in, the look request is renewed this often too.
pub const REASK_MS: u64 = 15_000;
/// Let go this long after the last use (Modmee).
pub const DROP_MS: u64 = 30_000;
/// Resident but the items still unknown for this long: the pack does not hold them (wrong owner), refused.
pub const MERGE_GRACE_MS: u64 = 3_000;
/// Model re-asks before a refusal ("not resident").
pub const REASKS: u32 = 2;

/// cs_mandy's own pieces that only her wardrobe pack adds to the item table (packs.rpf pack 1767, her wardrobe
/// 0xd7c0cdff = joaat("cs_mandy"); none in the base tables). 12-13 trace (findings/DG-mandy-parlor.md): 250-500 ms after
/// her parlor copy's first apply the first 8 left the table while worn and INSERT refused them; the last 4 were refused
/// in earlier sessions. Held for the parlor copy under her own model key (`parlor_logic::MANDY_MODEL`).
pub const MANDY_PACK_ITEMS: [u32; 12] = [
    0x2d33_8191, 0x5d78_8b10, 0x806b_7d17, 0x8ee4_1e40, 0x9342_c964, 0xd7ec_ebfc, 0xda41_b1ae, 0xec48_7e52, // trace 12-13
    0x0a2d_00a2, 0x9a93_3fc0, 0xbcb9_eef9, 0xf239_9373, // refused 12-12 / 12-13 01:00
];
/// How long the parlor copy waits for her pack before it is made without it (logged as unprotected).
pub const MANDY_WAIT_MS: u64 = 12_000;

/// The parlor copy's pack, as the copy's lifecycle asks for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParlorPack {
    /// Every piece of `MANDY_PACK_ITEMS` is known: make the copy.
    In,
    /// Asked (or about to be): wait.
    Loading,
    /// No hold will come (feature off, routines differ, refused, not in within `MANDY_WAIT_MS`): made without it.
    Unprotected(&'static str),
}

/// The parlor pack's state from the hold (`None`: not asked yet).
pub fn parlor_pack(hold: Option<&Hold>, now: u64) -> ParlorPack {
    match hold.map(|h| h.phase) {
        Some(Phase::In { .. }) => ParlorPack::In,
        Some(Phase::Asked { since, .. }) if now.saturating_sub(since) >= MANDY_WAIT_MS => ParlorPack::Unprotected("her pack not in after 12 s"),
        Some(Phase::Backoff { .. }) => ParlorPack::Unprotected("her pack refused (back-off)"),
        _ => ParlorPack::Loading,
    }
}

/// The back-off after the `n`th refusal (0-based): 1, 2, 4, 8, 16 min, then 16 min.
pub fn backoff_ms(n: u32) -> u64 {
    60_000 << n.min(4)
}

// ---------------------------------------------------------------------------------------------------- machine

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// DEFAULT_LOOK -> RequestMetaPedAsset (Kerosene).
    Look,
    /// PED_OUTFIT_LIST -> PED_OUTFIT_ID -> MODEL_REQUEST, released explicitly (Modmee).
    Model,
}

impl Route {
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Idle,
    /// First asked at `since`; last look ask `look_at`; the model route asked at `model_at` (None: not yet), `reasks`
    /// model re-asks; `resident_at`: the look or model first reported resident with the items still unknown.
    Asked { since: u64, look_at: u64, model_at: Option<u64>, reasks: u32, resident_at: Option<u64> },
    /// The items are known since `since`; the look request last renewed at `look_at`.
    In { since: u64, look_at: u64 },
    /// Refused: not asked again before `until`.
    Backoff { until: u64 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hold {
    pub phase: Phase,
    pub last_want: u64,
    /// Refusals in a row (the back-off grows with them; reset when the items come in).
    pub refusals: u32,
    /// Items wanted since the hold began (checked for "known"), at most `MAX_WANTED`.
    pub wanted: Vec<u32>,
    /// The model route's request is held (released on drop / refusal).
    pub model_held: bool,
}

const MAX_WANTED: usize = 16;

/// What the title side does or logs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Act {
    /// Ask for the owner (`again`: a renewal of a request already made on that route).
    Ask { owner: u64, item: u32, route: Route, again: bool },
    /// The owner's items came in, `ms` after the first ask.
    Resident { owner: u64, ms: u64 },
    /// Let go of the owner (the model route's request, if held; the look request is no longer renewed).
    Release { owner: u64, why: &'static str },
    /// Refused; not asked again for `backoff_ms`.
    Refused { owner: u64, why: String, backoff_ms: u64 },
}

/// What the title side saw for an owner this tick.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Seen {
    /// The look (IsMetaPedAssetResident) or the model + outfit (loaded) is resident.
    pub resident: bool,
    /// Every wanted item is known to the item table (0x65FB0 != 0).
    pub known: bool,
}

/// The owner's state as the menu shows it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shown {
    None,
    Loading,
    Ready,
    Failed,
}

#[derive(Default, Debug)]
pub struct Table {
    pub holds: HashMap<u64, Hold>,
}

impl Table {
    /// The item is used now (card hovered or previewed, kept, worn on the copy or the player).
    pub fn want(&mut self, owner: u64, item: u32, now: u64) -> Vec<Act> {
        let h = self.holds.entry(owner).or_insert(Hold { phase: Phase::Idle, last_want: now, refusals: 0, wanted: Vec::new(), model_held: false });
        h.last_want = now;
        if !h.wanted.contains(&item) && h.wanted.len() < MAX_WANTED {
            h.wanted.push(item);
        }
        let ask = match h.phase {
            Phase::Idle => true,
            Phase::Backoff { until } => now >= until,
            _ => false,
        };
        if !ask {
            return Vec::new();
        }
        h.phase = Phase::Asked { since: now, look_at: now, model_at: None, reasks: 0, resident_at: None };
        vec![Act::Ask { owner, item, route: Route::Look, again: false }]
    }

    /// Refuses `owner` now (a request could not be made, or the items did not come): back-off and release.
    pub fn refuse(&mut self, owner: u64, why: &str, now: u64) -> Vec<Act> {
        let Some(h) = self.holds.get_mut(&owner) else { return Vec::new() };
        Self::refuse_hold(owner, h, why, now)
    }

    fn refuse_hold(owner: u64, h: &mut Hold, why: &str, now: u64) -> Vec<Act> {
        let b = backoff_ms(h.refusals);
        h.refusals = h.refusals.saturating_add(1);
        h.phase = Phase::Backoff { until: now + b };
        h.model_held = false;
        vec![Act::Refused { owner, why: why.to_string(), backoff_ms: b }, Act::Release { owner, why: "refused" }]
    }

    /// The model route's request was made (held until released).
    pub fn model_asked(&mut self, owner: u64) {
        if let Some(h) = self.holds.get_mut(&owner) {
            h.model_held = true;
        }
    }

    /// One step for every owner. `seen(owner, wanted items)` reads the title.
    pub fn tick(&mut self, now: u64, mut seen: impl FnMut(u64, &[u32]) -> Seen) -> Vec<Act> {
        let mut acts = Vec::new();
        let mut owners: Vec<u64> = self.holds.keys().copied().collect();
        owners.sort_unstable();
        for owner in owners {
            let h = self.holds.get_mut(&owner).expect("listed");
            let item = h.wanted.first().copied().unwrap_or(0);
            match h.phase {
                Phase::Idle => {}
                Phase::Backoff { until } => {
                    if now >= until && now.saturating_sub(h.last_want) >= DROP_MS {
                        h.phase = Phase::Idle;
                        h.wanted.clear();
                    }
                }
                Phase::Asked { .. } | Phase::In { .. } if now.saturating_sub(h.last_want) >= DROP_MS => {
                    h.phase = Phase::Idle;
                    h.wanted.clear();
                    h.model_held = false;
                    acts.push(Act::Release { owner, why: "unused" });
                }
                Phase::Asked { since, look_at, model_at, reasks, resident_at } => {
                    let s = seen(owner, &h.wanted);
                    if s.known {
                        h.phase = Phase::In { since: now, look_at };
                        h.refusals = 0;
                        acts.push(Act::Resident { owner, ms: now.saturating_sub(since) });
                        continue;
                    }
                    if s.resident {
                        let at = resident_at.unwrap_or(now);
                        if now.saturating_sub(at) >= MERGE_GRACE_MS {
                            acts.extend(Self::refuse_hold(owner, h, "resident, items still unknown (not in this owner's pack)", now));
                            continue;
                        }
                        h.phase = Phase::Asked { since, look_at, model_at, reasks, resident_at: Some(at) };
                        continue;
                    }
                    let mut look_at = look_at;
                    if now.saturating_sub(look_at) >= LOOK_REASK_MS {
                        look_at = now;
                        acts.push(Act::Ask { owner, item, route: Route::Look, again: true });
                    }
                    let (mut model_at, mut reasks) = (model_at, reasks);
                    match model_at {
                        None if now.saturating_sub(since) >= LOOK_FALLBACK_MS => {
                            model_at = Some(now);
                            acts.push(Act::Ask { owner, item, route: Route::Model, again: false });
                        }
                        Some(at) if now.saturating_sub(at) >= REASK_MS => {
                            if reasks >= REASKS {
                                acts.extend(Self::refuse_hold(owner, h, "not resident after re-asks", now));
                                continue;
                            }
                            reasks += 1;
                            model_at = Some(now);
                            acts.push(Act::Ask { owner, item, route: Route::Model, again: true });
                        }
                        _ => {}
                    }
                    h.phase = Phase::Asked { since, look_at, model_at, reasks, resident_at: None };
                }
                Phase::In { since, look_at } => {
                    let s = seen(owner, &h.wanted);
                    if !s.known {
                        // let go by the title (or a new item of the owner is not in): asked anew
                        h.phase = Phase::Asked { since: now, look_at: now, model_at: h.model_held.then_some(now), reasks: 0, resident_at: None };
                        acts.push(Act::Ask { owner, item, route: Route::Look, again: true });
                        continue;
                    }
                    if now.saturating_sub(look_at) >= REASK_MS {
                        h.phase = Phase::In { since, look_at: now };
                        acts.push(Act::Ask { owner, item, route: Route::Look, again: true });
                    }
                }
            }
        }
        acts
    }

    /// Lets go of `owner` now (its user is done: the parlor copy finished): one `Release` when a request is held, then
    /// idle; a back-off stays (its request was released with the refusal). Nothing for an owner not held.
    pub fn finish(&mut self, owner: u64, why: &'static str) -> Vec<Act> {
        let Some(h) = self.holds.get_mut(&owner) else { return Vec::new() };
        let mut acts = Vec::new();
        if matches!(h.phase, Phase::Asked { .. } | Phase::In { .. }) || h.model_held {
            acts.push(Act::Release { owner, why });
        }
        if !matches!(h.phase, Phase::Backoff { .. }) {
            h.phase = Phase::Idle;
        }
        h.model_held = false;
        h.wanted.clear();
        acts
    }

    /// Lets go of every held owner (DLL unload, feature off).
    pub fn release_all(&mut self, why: &'static str) -> Vec<Act> {
        let mut acts = Vec::new();
        let mut owners: Vec<u64> = self.holds.keys().copied().collect();
        owners.sort_unstable();
        for owner in owners {
            let h = self.holds.get_mut(&owner).expect("listed");
            if matches!(h.phase, Phase::Asked { .. } | Phase::In { .. }) || h.model_held {
                acts.push(Act::Release { owner, why });
            }
            h.phase = Phase::Idle;
            h.model_held = false;
            h.wanted.clear();
        }
        acts
    }

    pub fn shown(&self, owner: u64) -> Shown {
        match self.holds.get(&owner).map(|h| h.phase) {
            Some(Phase::Asked { .. }) => Shown::Loading,
            Some(Phase::In { .. }) => Shown::Ready,
            Some(Phase::Backoff { .. }) => Shown::Failed,
            _ => Shown::None,
        }
    }

    /// The menu's item lists: (loading, failed), sorted.
    pub fn ui_lists(&self, owners: &Owners) -> (Vec<u32>, Vec<u32>) {
        let (mut loading, mut failed) = (Vec::new(), Vec::new());
        for (item, o) in owners {
            match self.shown(o.key) {
                Shown::Loading => loading.push(*item),
                Shown::Failed => failed.push(*item),
                _ => {}
            }
        }
        loading.sort_unstable();
        failed.sort_unstable();
        (loading, failed)
    }
}
