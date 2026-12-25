//! Who the menu edits (owner 12-11): the played lead ("Me"), the other lead (the Jason / Lucia edit swap), the
//! nearest person in the world, or a person we create in front of the player. Pure rules only (no title calls), so the
//! host tests in `dll/probe-pure` cover them; the title side is `target.rs` and `preview_copy.rs`.
//!
//! Sources (findings/CQ-character-switch.md): VI_GET_SECONDARY_PLAYER_PED = _GET_PARTNER_PED 0xDA47D31E9BE29968
//! (Kerosene sdk natives.h, MIT); the partner resolve and its "no fallback to the played ped" rule (CQ D3, D8 step 0);
//! the refusals for taking a person over (Kerosene game.cpp npcRefused, MIT: story characters, the dead, animals,
//! anyone in a vehicle, population types outside 1..5 unless we made the ped).

/// A script entity handle: two cells, as VISE returns it.
pub type H = (u64, u64);

/// Jason's and Lucia's model keys (probe_logic::body_of_model) and persistent-character hashes (player_wear_logic).
pub const JASON_MODEL: u64 = 0xfbf1_dae4_1545_b75d;
pub const LUCIA_MODEL: u64 = 0x6b13_b6b4_3f95_9856;
pub const CHAR_JASON: u32 = 0x072B_3FF4;
pub const CHAR_LUCIA: u32 = 0xD058_819F;

/// The nearest person is looked for within this radius (Kerosene's nearby scan uses 10 m).
pub const NEAREST_RADIUS_M: f32 = 10.0;
/// A created person stands this far in front of the player, facing them (Kerosene spawnBeside: 3 m).
pub const SPAWN_AHEAD_M: f32 = 2.5;
/// At most this many entries are read from the title's nearby list (Kerosene scanManaged refuses more than 512).
pub const NEARBY_MAX: u64 = 512;
/// The population types of the street's own people (Kerosene: 1..5; type 8 crashed the title when taken over).
pub const POP_STREET: std::ops::RangeInclusive<u32> = 1..=5;

/// What the menu edits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The played lead (a preview copy of them stands in their place).
    Me,
    /// The other lead (a preview copy of their model stands in the player's place; Wear goes to their real ped).
    Partner,
    /// The nearest person in the world (dressed directly, never deleted).
    Nearest,
    /// A person of this model created in front of the player (deleted when the menu closes unless kept).
    Create(u64),
    /// A person of this model standing in the player's place, the player hidden (Random character, a model picked in
    /// the menu): Wear makes the player this person, closing without Wear deletes it and leaves the player as they were.
    Stand(u64),
}

impl Kind {
    pub fn is_npc(self) -> bool {
        matches!(self, Kind::Nearest | Kind::Create(_) | Kind::Stand(_))
    }
    /// The model a made person has (Create, Stand).
    pub fn made_model(self) -> Option<u64> {
        match self {
            Kind::Create(k) | Kind::Stand(k) => Some(k),
            _ => None,
        }
    }
    /// The played character is hidden while this stand-in is shown in their place.
    pub fn hides_player(self) -> bool {
        matches!(self, Kind::Me | Kind::Partner | Kind::Stand(_))
    }
    /// A preview copy is spawned and dressed (the leads); a person is dressed directly otherwise.
    pub fn uses_copy(self) -> bool {
        !self.is_npc()
    }
    pub fn tag(self) -> &'static str {
        match self {
            Kind::Me => "me",
            Kind::Partner => "partner",
            Kind::Nearest => "nearest",
            Kind::Create(_) => "create",
            Kind::Stand(_) => "stand",
        }
    }
}

/// The lead of a model key / character hash: Some(true) Jason, Some(false) Lucia, None neither.
pub fn male_of_model(model: u64) -> Option<bool> {
    match model {
        JASON_MODEL => Some(true),
        LUCIA_MODEL => Some(false),
        _ => None,
    }
}

pub fn male_of_char(ch: u32) -> Option<bool> {
    match ch {
        CHAR_JASON => Some(true),
        CHAR_LUCIA => Some(false),
        _ => None,
    }
}

pub fn lead_name(male: bool) -> &'static str {
    if male { "Jason" } else { "Lucia" }
}

/// What the title said about the two leads (all read on the script thread; `None` = a native refused).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PartnerFacts {
    pub player: H,
    pub player_model: u64,
    pub player_char: Option<u32>,
    /// VI_GET_SECONDARY_PLAYER_PED; `None` when refused or the null handle.
    pub partner: Option<H>,
    pub partner_exists: bool,
    pub partner_model: u64,
    pub partner_char: Option<u32>,
    /// _GET_PERSCHAR_PED_INDEX(VI_GET_PERSISTENT_CHARACTER(partner hash)); `None` = not asked or refused.
    pub perschar_ped: Option<H>,
}

/// The other lead, resolved and checked.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Partner {
    pub ped: H,
    pub model: u64,
    pub male: bool,
}

/// CQ D8 step 0: the other lead's own ped, never the played ped (Kerosene storyPed falls back to the played ped when
/// the chosen lead is absent; a copy of that would edit the WRONG character). Err: a plain reason for the menu.
pub fn check_partner(f: &PartnerFacts) -> Result<Partner, &'static str> {
    let Some(p) = f.partner.filter(|p| (p.0 | p.1) != 0) else { return Err("the other lead is not in the world right now") };
    if !f.partner_exists {
        return Err("the other lead is not in the world right now");
    }
    if p == f.player {
        return Err("the title named the played character as the other lead");
    }
    let Some(male) = male_of_model(f.partner_model) else { return Err("the other lead's model is not Jason's or Lucia's") };
    // the played lead: by model, else by character hash (a played NPC has neither)
    let me_male = male_of_model(f.player_model).or_else(|| f.player_char.and_then(male_of_char));
    match me_male {
        Some(m) if m == male => return Err("the other lead has the played lead's model"),
        Some(_) => {}
        None => return Err("you are not playing Jason or Lucia right now"),
    }
    if let Some(ch) = f.partner_char.filter(|c| *c != 0) {
        if male_of_char(ch) != Some(male) {
            return Err("the other lead's character does not match its model");
        }
    }
    if let Some(pc) = f.perschar_ped.filter(|h| (h.0 | h.1) != 0) {
        if pc != p {
            return Err("the title's story character is a different ped");
        }
    }
    Ok(Partner { ped: p, model: f.partner_model, male })
}

/// The partner's inventory may be written: its own id, never the played character's (CQ D7: stop if equal or -1).
pub fn partner_inventory_ok(partner_inv: i32, player_inv: i32) -> Result<(), &'static str> {
    if partner_inv < 0 {
        return Err("the other lead has no inventory right now");
    }
    if partner_inv == player_inv {
        return Err("the other lead's inventory is the played character's");
    }
    Ok(())
}

/// One person near the player as the script thread read it (`None`: the native refused).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PedFacts {
    pub h: H,
    pub dist_m: f32,
    pub is_ped: Option<bool>,
    pub is_player: Option<bool>,
    pub human: Option<bool>,
    pub dead: Option<bool>,
    pub in_vehicle: Option<bool>,
    /// A persistent story character (perschar index valid with a character hash).
    pub story: bool,
    pub pop: Option<u32>,
    /// A ped this menu created.
    pub ours: bool,
    /// The ped's model key (0 = not read): a child model is never taken (owner 12-11).
    pub model: u64,
}

/// Peds the menu must never take as a target.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Exclude {
    pub player: H,
    pub partner: Option<H>,
    pub copy: Option<H>,
    /// The story character hidden while an NPC is played (model_swap).
    pub original: Option<H>,
}

/// Why `p` cannot be dressed (or played as, `play`), None: it can. Unknown answers refuse.
pub fn refuse_ped(p: &PedFacts, ex: &Exclude, radius_m: f32) -> Option<&'static str> {
    let same = |o: Option<H>| o.is_some_and(|o| (o.0 | o.1) != 0 && o == p.h);
    if (p.h.0 | p.h.1) == 0 {
        return Some("no ped");
    }
    if p.h == ex.player || p.is_player != Some(false) {
        return Some("that is you");
    }
    if same(ex.partner) || same(ex.original) {
        return Some("a lead");
    }
    if same(ex.copy) {
        return Some("the preview copy");
    }
    if p.is_ped != Some(true) {
        return Some("not a ped");
    }
    if p.story {
        return Some("a story character");
    }
    // owner 12-11: a known child is never dressed, played or kept (cac_core::people child model list)
    if cac_core::people::is_child_model(p.model) {
        return Some("a child");
    }
    if p.human != Some(true) {
        return Some("not a person");
    }
    if p.dead != Some(false) {
        return Some("dead or dying");
    }
    if p.in_vehicle != Some(false) {
        return Some("in a vehicle");
    }
    if !p.ours && !p.pop.is_some_and(|t| POP_STREET.contains(&t)) {
        return Some("part of a scene the title runs");
    }
    if !p.dist_m.is_finite() || p.dist_m > radius_m {
        return Some("too far");
    }
    None
}

/// The nearest person that may be dressed. Err: why nobody was taken (the most common refusal, or nobody near).
pub fn pick_nearest(cands: &[PedFacts], ex: &Exclude, radius_m: f32) -> Result<usize, String> {
    let mut best: Option<(usize, f32)> = None;
    let mut why: Vec<(&'static str, usize)> = Vec::new();
    for (i, p) in cands.iter().enumerate() {
        match refuse_ped(p, ex, radius_m) {
            None => {
                if best.is_none_or(|(_, d)| p.dist_m < d) {
                    best = Some((i, p.dist_m));
                }
            }
            Some(w) => match why.iter_mut().find(|(k, _)| *k == w) {
                Some(e) => e.1 += 1,
                None => why.push((w, 1)),
            },
        }
    }
    if let Some((i, _)) = best {
        return Ok(i);
    }
    why.retain(|(w, _)| *w != "that is you" && *w != "too far");
    match why.iter().max_by_key(|(_, n)| *n) {
        Some((w, n)) => Err(format!("nobody to dress within {radius_m:.0} m ({n} skipped: {w})")),
        None => Err(format!("nobody within {radius_m:.0} m")),
    }
}

/// A position from GET_ENTITY_COORDS cells (x | y << 32, z | w << 32).
pub fn pos_of(c: [u64; 2]) -> [f32; 3] {
    [f32::from_bits(c[0] as u32), f32::from_bits((c[0] >> 32) as u32), f32::from_bits(c[1] as u32)]
}

/// The cells of a position (w = 0).
pub fn cells_of(p: [f32; 3]) -> [u64; 2] {
    [u64::from(p[0].to_bits()) | (u64::from(p[1].to_bits()) << 32), u64::from(p[2].to_bits())]
}

pub fn dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// The player's facing on the ground plane from where a point straight ahead lies (GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS
/// (player, 0, 1, 0), Kerosene's way). None: no usable direction.
pub fn forward_from(at: [f32; 3], ahead: [f32; 3]) -> Option<[f32; 2]> {
    let (dx, dy) = (ahead[0] - at[0], ahead[1] - at[1]);
    let l = (dx * dx + dy * dy).sqrt();
    (l.is_finite() && l > 1e-3).then(|| [dx / l, dy / l])
}

/// Where a created person stands: `ahead_m` in front, a metre lower (the title sets a new ped down a metre above the
/// place asked for: preview_copy, Modmee creator.inc).
pub fn spawn_spot(at: [f32; 3], fwd: [f32; 2], ahead_m: f32) -> [f32; 3] {
    [at[0] + fwd[0] * ahead_m, at[1] + fwd[1] * ahead_m, at[2] - 1.0]
}

/// The heading (radians, the unit GET_ENTITY_HEADING returns in this build per preview_copy) that turns a ped by half a
/// turn from `heading`: the created person faces the player (Kerosene spawnBeside: heading + pi).
pub fn facing_back(heading: f32) -> f32 {
    let h = heading + std::f32::consts::PI;
    if h > std::f32::consts::PI { h - 2.0 * std::f32::consts::PI } else { h }
}

/// What happens to the target when the menu lets go of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Release {
    /// The preview copy (ours) is deleted and the player shown again.
    DeleteCopy,
    /// A person we created and the owner did not keep: deleted.
    Delete,
    /// A person of the world, or one we created and the owner kept: unfrozen and left where it stands. Never deleted.
    LetGo,
}

pub fn release_of(kind: Kind, kept: bool) -> Release {
    match kind {
        Kind::Me | Kind::Partner => Release::DeleteCopy,
        Kind::Create(_) | Kind::Stand(_) if !kept => Release::Delete,
        Kind::Create(_) | Kind::Stand(_) | Kind::Nearest => Release::LetGo,
    }
}

/// What a closing menu does with a lead's preview copy (owner 12-11: keep it alive between opens): parked (hidden,
/// frozen, no collision, its dressed look kept) unless keep-alive is off or the DLL is unloading. People are never
/// parked (`release_of` decides for them).
pub fn park_on_close(kind: Kind, keep_alive: bool, unloading: bool) -> bool {
    kind.uses_copy() && keep_alive && !unloading
}

/// What is true of a parked copy when the menu opens again (read by preview_copy.rs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParkedFacts {
    pub exists: bool,
    /// The played ped's handle is the one the copy was made for (a model swap or a Jason / Lucia switch changes it).
    pub same_player: bool,
    /// The target asked now is the parked copy's kind.
    pub same_kind: bool,
    /// The model the copy would be made of now (the player's, or the other lead's) is the parked copy's model.
    pub same_model: bool,
    /// The copy's handle still finds the same CPed* (not a recycled slot).
    pub same_ptr: bool,
    /// Partner copies: the other lead's real ped (the base look's source) is the one it was made with.
    pub same_source: bool,
    /// The player plays another character (model swap): a copy of the lead is not wanted.
    pub playing_other: bool,
}

/// A parked copy is used again, or why it is recreated (it is deleted first when its script runs).
pub fn reuse_parked(f: &ParkedFacts) -> Result<(), &'static str> {
    if !f.exists {
        return Err("gone");
    }
    if !f.same_ptr {
        return Err("handle_reused");
    }
    if f.playing_other {
        return Err("playing_other_character");
    }
    if !f.same_player {
        return Err("player_changed");
    }
    if !f.same_kind {
        return Err("other_target");
    }
    if !f.same_model {
        return Err("model_changed");
    }
    if !f.same_source {
        return Err("source_changed");
    }
    Ok(())
}

/// A ped may be deleted by us: one we created, not kept, and not the played ped.
pub fn may_delete(ours: bool, kept: bool, h: H, player: Option<H>) -> bool {
    ours && !kept && (h.0 | h.1) != 0 && player != Some(h)
}

/// The entries of the title's managed ped list (Kerosene scanManaged): `count` handles of two cells each from +0x28.
/// None when the count is not plausible.
pub fn list_handles(count: u64, raw: &[u64]) -> Option<Vec<H>> {
    if count > NEARBY_MAX || raw.len() < count as usize * 2 {
        return None;
    }
    Some(raw.chunks_exact(2).take(count as usize).map(|c| (c[0], c[1])).filter(|h| (h.0 | h.1) != 0).collect())
}

/// The key the menu's per-character looks are kept under (Takeover look book): the lead's model; 0 = none (people of
/// the world and created people start from what they wear each time).
pub fn look_key(kind: Kind, model: u64) -> u64 {
    match kind {
        Kind::Me | Kind::Partner if male_of_model(model).is_some() => model,
        _ => 0,
    }
}

// ------------------------------------------------------------------ the copy holds no weapon (owner 12-11 run 37: "it
// looks like I've got my gun out in the menu")
//
// Sources: WEAPON::SET_CURRENT_PED_WEAPON 0xAB6883F352096D4D `h,u32,b,i32,b,b,i32->` (VISE docs/natives-verified-1.0.2.1.md,
// Kerosene sdk natives.h `SET_CURRENT_PED_WEAPON(ped, hash, equipNow, int, bool, bool, int)`, called by Kerosene weapons.cpp as
// `(p, w, TRUE, 0, FALSE, FALSE, 0)`); WEAPON::GET_CURRENT_PED_WEAPON 0x465FE2ABC5781BB4 `h,u64,i32,b->b` (VISE verified;
// Kerosene weapons.cpp currentWeapon reads the hash from cell 0 of a 16-byte out buffer). Unarmed is 0x5595784F (Kerosene
// weapons_default.inc / data/weapons.txt, vi-natives GetCurrentPedWeapon.md "0x5595784F (unarmed) when nothing is drawn").
// VISE docs/architecture/gta6-scarlett-ecs-reference.md says 0xA2719263 for the ECS slot: not used (disagrees with both
// natives sources; UNVERIFIED which the slot stores). Only the COPY is touched: no inventory call, nothing on the player.

pub const WEAPON_UNARMED: u32 = 0x5595_784F;
pub const SET_CURRENT_PED_WEAPON: u64 = 0xAB68_83F3_5209_6D4D;
pub const GET_CURRENT_PED_WEAPON: u64 = 0x465F_E2AB_C578_1BB4;

/// Only a lead's preview copy is made unarmed. A person of the world (Nearest) is given back as it was; a created
/// person is its own business.
pub fn copy_is_made_unarmed(kind: Kind) -> bool {
    matches!(kind, Kind::Me | Kind::Partner)
}

/// SET_CURRENT_PED_WEAPON(ped, WEAPON_UNARMED, equipNow = true, 0, false, false, 0): eight cells (handle = 2).
pub fn holster_args(ped: H) -> [u64; 8] {
    [ped.0, ped.1, u64::from(WEAPON_UNARMED), 1, 0, 0, 0, 0]
}

/// How often a standing copy is looked at for a drawn weapon.
pub const HOLSTER_CHECK_MS: u64 = 1_000;

/// A weapon hash read from a ped (cell 0 of the out buffer): armed unless it reads unarmed or 0 (nothing).
pub fn is_drawn(read: u32) -> bool {
    read != 0 && read != WEAPON_UNARMED
}

/// A standing copy is holstered again when it reads a drawn weapon and the last check was HOLSTER_CHECK_MS ago.
/// An unread weapon (None) is not acted on (no blind calls). `first` = right at setup or reuse: act at once.
pub fn holster_due(read: Option<u32>, now: u64, next_check: u64, first: bool) -> bool {
    (first || now >= next_check) && read.is_some_and(is_drawn)
}

/// True when a ped that finished spawning (`St::Setup`) is already stale because the menu closed, a model swap
/// started, or the user switched to another target while the spawn was in flight.
pub fn setup_stale(want: bool, current: Kind, wanted: Kind) -> bool {
    !want || current != wanted
}

/// True when `St::Showing` should unhide the player ped (`set_hidden(false)` / `ensure_player_shown`).
/// False while `model_swap` owns hiding the original lead (`playing_other` or `swap_busy`).
pub fn showing_should_unhide(playing_other: bool, swap_busy: bool) -> bool {
    !playing_other && !swap_busy
}
