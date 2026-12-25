//! Model change: become another character model where you stand (owner 2026-12-10: "type in 'Raul' and replace Jason
//! with Raul"). Kerosene's method (MIT, findings/CB-model-swap-spec.md, game.cpp + asplayer.cpp) + Modmee 0.31.19
//! safety hardening (GPL-3.0-or-later, bodyswap.inc):
//! - request the model (64-bit key) up to 8 s, then create a ped of it 0.5 m above the player through the async create
//!   (`preview_copy::spawn_begin`, the same pinned-task path the preview copy uses);
//! - show it (async peds arrive invisible), mission entity, capture player combat/health/weapon/faction state, then
//!   CHANGE_PLAYER_PED (0x0AB768C90340657C, fresh = !borrowed) and wait up to 1.5 s for PLAYER_PED_ID to be the new ped;
//! - transfer player combat capabilities (`asplayer.cpp`: brawling style, 16 attribute ranks, `health_sp_player`, max/cur
//!   HP, relationship group/default, interaction personality, clear combat-blocker flags 25/131/197/724, carry weapons +
//!   equip fists); borrowed NPCs have their original stats saved and restored on `let_go()`;
//! - the story character is never deleted: hidden (saving `GET_ENTITY_CAN_BE_DAMAGED`), frozen, no collision, invincible,
//!   and moved 25 m under the player once a second; an earlier swapped-in ped is deleted on its creator script thread (or
//!   queued into `ORPHANS` until that thread ticks);
//! - Switch back is staged (`BackPrep` -> 300 ms `BackWait` -> `BackAwait`) so `SET_ENTITY_COORDS` and
//!   `CHANGE_PLAYER_PED` NEVER execute on the same frame; `ours` is deleted/released BEFORE seating `orig` into a vehicle
//!   (and borrowed NPCs use a 1.5 m offset + `fresh = false`); HP ratio is carried back onto `orig`; if `orig` was dropped,
//!   `PERSCHAR` recovery revives/spawns the original story character (`0x072B3FF4` Jason / `0xD058819F` Lucia);
//! - pre-swap & live safety guards block/auto-revert on save-load, cutscene, fade, switch, arrest, phone (edge-latched),
//!   and death (backoff-latched). SET_PLAYER_MODEL is inert in free roam and is never used.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::Mutex;

use crate::preview_copy::{
    ent_bool, exists, handle_args, now_ms, pin_async_task, player, spawn_begin,
    spawn_poll, task_token_for, Polled, Spawn, Task, H,
};
use crate::target_logic::{male_of_char, male_of_model, CHAR_JASON, CHAR_LUCIA};
use crate::vise_link::invoke;

use crate::nat;

const LOAD_MS: u64 = 8_000;
const NO_SCRIPT_MS: u64 = 10_000;
const SWITCH_TIMEOUT_MS: u64 = 10_000;
const CONTROL_MS: u64 = 1_500;
const BACK_PREP_WAIT_MS: u64 = 100;
const BACK_TIMEOUT_MS: u64 = 4_500;
const RECOVER_REVIVE_MS: u64 = 200;
const RECOVER_SPAWN_MS: u64 = 5_000;
const RECOVER_DESPAWN_MS: u64 = 2_000;
const RESHOW_MS: u64 = 2_000;
const FOLLOW_MS: u64 = 1_000;
const DEAD_MS: u64 = 2_500;
const DEAD_BACKOFF_MS: u64 = 10_000;
const ORPHAN_MAX_MS: u64 = 60_000;
const ORPHAN_MAX_TRIES: u32 = 500;
const OWNER_THREAD_STALE_MS: u64 = 3_000;
const MINUS_ONE: u64 = 0xBF80_0000; // -1.0f

// Kerosene asplayer.cpp constants
const PLAYER_HEALTH_CONFIG: u32 = 0xBACA_8EF9; // joaat("health_sp_player")
const BLOCKERS: [u64; 4] = [25, 131, 197, 724];
const ATTR_RANKS: [u64; 16] = [0, 1, 2, 3, 19, 20, 24, 25, 26, 27, 29, 30, 31, 32, 33, 35];
const VEHICLE_TASK_TYPE_HASH: u64 = 0xB160_382E_3F59_FF92; // Kerosene spawn.cpp:25/223
const GIVE_COUNT_1: u64 = 1 | (0xFFFF_FFFFu64 << 32);
const GIVE_REASON_DEFAULT: u64 = 0xE4DF_46D5u64 << 32; // joaat("default")
const WEAPON_UNARMED: u32 = 0x5595_784F;

// Modmee bodyswap.inc:63-66 character-switch inputs (rising edge triggers SwitchBack)
/// How long a character-switch press waits for the menu to open before it counts (see the auto-reverts).
const SWITCH_CONFIRM_MS: u64 = 400;

const SWITCH_INPUTS: [u32; 4] = [
    0xF72F_6DE8, // joaat("input_show_switch_character")
    0x970E_ED9E, // joaat("input_switch_character")
    0x4CB3_BBDF, // joaat("input_switch_character_alt")
    0x972F_8D1E, // joaat("input_character_wheel")
];

// Kerosene weapons_default.inc (288 non-unarmed hashes from data.rpf, filtered once via IS_WEAPON_VALID)
const WEAPON_TABLE: &[u32] = &[
    0x7D031916, 0xD733B1A7, 0x92F5E3A1, 0x3CCE9A46, 0xFF62BC03, 0x88DF12FD, 0x48E84F9C, 0xECD5BD09,
    0x3053EF4E, 0x9CC2B16E, 0x2107ACB4, 0x01A40E9B, 0x6D5E5545, 0x2677C539, 0x3C4658E4, 0xA92F0EF8,
    0xC9112B30, 0x592042F5, 0x3E023216, 0x7B7A2465, 0xD20C3144, 0xD1882243, 0x78F78BAD, 0x534C170A,
    0xA856495A, 0x61C6EF2D, 0x2AC4081F, 0x9C7767FE, 0xCECD88AB, 0xA8E92E55, 0xA13BCF8E, 0xB935906B,
    0xE9203A47, 0xDBF16A2E, 0x886950EC, 0xB6617F6E, 0x5EA6E528, 0x185AE7B8, 0x29E48687, 0x665A20B5,
    0x304358ED, 0x433E022D, 0x9B1C613C, 0x848F20FB, 0x74C2BED3, 0x901E5FDC, 0xE9578D10, 0x318E1251,
    0xA50E7DA7, 0xCD64ED9F, 0xBB05E17E, 0x8D6185FC, 0xA6023444, 0xB4CEB6BD, 0x98E79C22, 0x3BB4EDF6,
    0x573FE73A, 0xF59F9D17, 0xD5B28DE0, 0x92B24A47, 0x0EF7F5B4, 0xF591E1D5, 0x4969611C, 0xB2051B12,
    0x0A1A9ED3, 0x5C8D3FBB, 0xF83634D3, 0xDE4AFAD0, 0x88996B66, 0xC92DC245, 0x23046C43, 0xC911BFE8,
    0x7351511C, 0x820C695B, 0xD39BACD9, 0xCC393D09, 0x3B209582, 0xF8633A63, 0x7115D13A, 0xEC26DA4A,
    0x9BADFC50, 0xB4465A0D, 0xD5CBE3C6, 0x6B44EFE1, 0x2F756162, 0x63701876, 0x79ED8F18, 0x298D4E30,
    0x54BE4720, 0x63900E61, 0x98FD64C0, 0xBB98E9A9, 0xB77A8708, 0x9A4E3D8B, 0xE41ED6A6, 0xF6850EB5,
    0xF6F083A9, 0x2F824957, 0x06A216BD, 0x29EB8AE0, 0x1F1A340C, 0xCCCA787D, 0x82ACE2D4, 0xE2256499,
    0xEBA4BBDE, 0x300AEA9F, 0x322939ED, 0x73C0E6BD, 0x13A8DC79, 0xF238661C, 0xC24E18BF, 0x900714B7,
    0xBC1A27DB, 0xA2FB1CAE, 0x3AA9EF96, 0x2E40179C, 0xDA8C5BF2, 0xB46F4EFE, 0xBA57F42A, 0x362C337E,
    0x7A06F871, 0xA4C51AAE, 0x90617EE6, 0x218CBD7D, 0x1E83BCDB, 0x0208AC5F, 0x1D1EABBB, 0x2B14D923,
    0x6D3C24F6, 0x74FBF8D2, 0x7C9988A1, 0x8A47693C, 0xF2FB85F4, 0x57B99612, 0x29A36C83, 0xFA94B2A7,
    0x57F8C9B6, 0x86F4CC1D, 0xC9B42369, 0x1FEF3CBD, 0xE62BE403, 0xC46868A4, 0xB0942FB7, 0xE685E32F,
    0x796A1F2A, 0xEF095C0C, 0x8FC7EF8A, 0x3058D715, 0x4CAA58EA, 0x3FE3E5E2, 0xBD56DB74, 0x9DCF0EA2,
    0x9A605B86, 0x1CDD313E, 0xACBF3E81, 0xCF339C0D, 0x6B992EEE, 0xD9B59571, 0xC85C8AB8, 0xA4C79BDE,
    0xE1697765, 0x83E01A9B, 0x247975D7, 0x5875B5DC, 0x58A6DAA2, 0xA3A53E1C, 0x857A5CD9, 0x6A3089E9,
    0xC856ABDF, 0x01B42DD9, 0xFE23E55B, 0x62315124, 0x5DD5E66D, 0x331E81BD, 0x55230E04, 0x9232EFAB,
    0xFE4F1686, 0x260E29A8, 0xA1A410AF, 0x731A673B, 0xAFA633BB, 0xED6E6008, 0xAA6E1BAB, 0x91565D94,
    0xEAF37D56, 0x72E7B75C, 0x49C9C264, 0x5CDDCF5F, 0x49B20F3C, 0x6EE185AC, 0xDD26FA33, 0xD17E2826,
    0x34AF1DB6, 0x72D1DA9D, 0xD993F28B, 0x9BFBEA47, 0x5B5C4885, 0x517AB3F0, 0x0CFB4649, 0xBD7738E4,
    0xE8200B5D, 0x2EDAFB4B, 0x2ADA4BA0, 0xDC972F17, 0x7F0243FE, 0xBA5C92A6, 0x25DCBACC, 0x015ED820,
    0xF802B279, 0x2874E26D, 0x0D8D730A, 0xFFE8A461, 0xBCE93FE3, 0x062A5E7F, 0xBCD8E602, 0x7B06C824,
    0xF0322204, 0x9FCAD864, 0x61608186, 0x42A2194A, 0x457BFA09, 0xE1FD32E0, 0xA96D4140, 0x0905EDB5,
    0xA0F6D6A7, 0xD8C4E146, 0x47DA1DB2, 0xD75ABF0B, 0xC79AFBE5, 0x5BCC9B46, 0x4ACFC529, 0xE33BF980,
    0xFB1F3128, 0xF8F8C23C, 0x3A7F4DE1, 0xCF54BB17, 0xF6A49C8C, 0x07CF1F5A, 0x3DB03763, 0xC4E9D4ED,
    0x862CAD44, 0x027DF103, 0x369B15FB, 0xF31CA13A, 0xC5377222, 0x44B3E022, 0xD25BA34B, 0x1EA1A5F8,
    0x3A06D479, 0x9FEF19BC, 0x40A09237, 0x25EAE03C, 0x632318EC, 0xA17B7528, 0x3DEF9F33, 0x3AE85D33,
    0x0E1E5FB9, 0x8B79A666, 0xD61F5F2D, 0x7B806ACE, 0xC64CC482, 0x7DA48F3F, 0xAC7C117B, 0x4BEF5D10,
    0x7074FFEF, 0x24784CF6, 0x8A545EC9, 0xC35C9BF1, 0xF52B6B10, 0xB371B958, 0x9B877501, 0xEDDA1BF8,
    0x243A8090, 0x7537DA1A, 0x2B9F448B, 0xF30B0622, 0x83B39584, 0x48281305, 0x2E304DF6, 0x241C85A2,
    0x77080F3E, 0x5694B416, 0x40C2BFB8, 0x4F9E6ACE, 0x535741A4, 0x6531E559, 0xE39FFE2C, 0x817F229B,
];

/// Config `model_swap = on` (default off).
pub static ENABLED: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Ask {
    Become(u64),
    /// Play as a person already in the world (`owner`: the script program that touches it; `ours`: the menu made it).
    BecomePed { ped: H, owner: usize, ours: bool },
    SwitchBack,
}

static ASK: Mutex<Option<Ask>> = Mutex::new(None);
/// Answers for the overlay: (was a switch back, succeeded, plain sentence).
static DONE: Mutex<Vec<(bool, bool, String)>> = Mutex::new(Vec::new());

pub fn ask(a: Ask) {
    {
        let mut slot = ASK.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() && !busy() {
            *slot = Some(a);
            return;
        }
    }
    note("busy", "refused: the previous model is still loading");
    answer(matches!(a, Ask::SwitchBack), false, "Still loading the previous model; wait for it to finish.");
}

pub fn take_answers() -> Vec<(bool, bool, String)> {
    DONE.lock().map(|mut d| std::mem::take(&mut *d)).unwrap_or_default()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RecoverStage {
    ReviveWait,
    SpawnWait,
    DespawnWait,
    RespawnWait,
}

#[derive(Debug, PartialEq)]
enum St {
    Idle,
    /// Waiting for the preview copy to go away, then for the model.
    Loading { key: u64, since: u64 },
    Spawning { key: u64, sp: Spawn },
    /// `borrowed`: a person of the world (or one the menu made): control moves with fresh = FALSE, never deleted.
    Switch { key: u64, np: H, borrowed: bool, since: u64 },
    Await { np: H, since: u64, borrowed: bool },
    /// Staged SwitchBack phase 1: unhide, clear tasks, teleport (or recover via PERSCHAR if dropped).
    BackPrep { since: u64, kill: bool },
    /// Staged SwitchBack phase 2: wait 300 ms after teleport before calling CHANGE_PLAYER_PED.
    BackWait { since: u64, ready_at: u64, kill: bool },
    /// Staged SwitchBack phase 3: wait for control to land on `orig`, delete/release `ours`, then seat in vehicle.
    BackAwait { since: u64, kill: bool },
    /// Non-blocking PERSCHAR recovery when `s.original` was dropped by the title.
    Recover { since: u64, pc: H, char_hash: u32, stage: RecoverStage, stage_since: u64, kill: bool },
}

/// Ped stats captured for Kerosene `asplayer` transfer / borrowed-NPC restore.
#[derive(Clone, Copy, Default)]
struct OwnStats {
    group: u32,
    home: u32,
    personality: u32,
    brawl: u32,
    max_health: i32,
    ranks: [i32; 16],
    blocked: [bool; 4],
}

#[derive(Clone, Default)]
struct CombatSnap {
    valid: bool,
    own: OwnStats,
    health: i32,
    weapons: Vec<u32>,
}

struct OrphanPed {
    h: H,
    owner: usize,
    thread: usize,
    since: u64,
    tries: u32,
}

struct PendingWeapon {
    ped: H,
    weapon: u32,
    task: Task,
}

type At = ([u64; 2], u32, H, i64);

const NOWHERE: At = ([0; 2], 0, (0, 0), -2);

struct Swap {
    st: St,
    /// The switch back running for a cutscene: the played person is kept, hidden, to be played again after it.
    cut_park: bool,
    /// The person played before a cutscene, hidden and frozen until it ends (0,0 none), and when it was last waited on.
    parked: H,
    parked_at: u64,
    parked_borrowed: bool,
    /// The script program every touch comes from (0 before the first spawn).
    owner: usize,
    owner_thread: usize,
    /// Last `now_ms()` we saw `owner_thread` run.
    owner_thread_seen: u64,
    /// The story character, hidden while another ped is played.
    original: H,
    /// The original story character's `PersChar` hash (`CHAR_JASON` / `CHAR_LUCIA`).
    original_char: u32,
    /// `GET_ENTITY_CAN_BE_DAMAGED(orig)` saved before `hide(orig, true)`.
    orig_can_damage: Option<bool>,
    /// The ped of ours being played (0,0 when the story character is played).
    ours: H,
    model: u64,
    /// Where the played ped stood when the change began: (pos cells, heading bits, vehicle, seat).
    at: At,
    show_until: u64,
    next_follow: u64,
    dead_since: u64,
    dead_backoff_until: u64,
    phone_acted: bool,
    switch_btn_was: bool,
    /// The played ped `ours` is borrowed (never deleted).
    borrowed: bool,
    /// Health captured from `ours` at SwitchBack start so HP ratio carries back to `orig`.
    back_hp: i32,
    back_max_hp: i32,
    /// Pending `asplayer` snapshot captured before `take_control` on forward swap.
    pending_combat: Option<CombatSnap>,
    /// Saved original stats of borrowed NPCs so `let_go()` restores them cleanly.
    borrowed_own: Vec<(H, OwnStats)>,
    /// ms when the current change was asked (swap_asked -> swap_done timing).
    t0: u64,
}

impl Swap {
    const fn empty() -> Self {
        Self {
            st: St::Idle,
            cut_park: false,
            parked: (0, 0),
            parked_at: 0,
            parked_borrowed: false,
            owner: 0,
            owner_thread: 0,
            owner_thread_seen: 0,
            original: (0, 0),
            original_char: 0,
            orig_can_damage: None,
            ours: (0, 0),
            model: 0,
            at: NOWHERE,
            show_until: 0,
            next_follow: 0,
            dead_since: 0,
            dead_backoff_until: 0,
            phone_acted: false,
            switch_btn_was: true,
            borrowed: false,
            back_hp: 0,
            back_max_hp: 0,
            pending_combat: None,
            borrowed_own: Vec::new(),
            t0: 0,
        }
    }
}

static STATE: Mutex<Swap> = Mutex::new(Swap::empty());
static ORPHANS: Mutex<Vec<OrphanPed>> = Mutex::new(Vec::new());
static PENDING_WEAPONS: Mutex<Vec<PendingWeapon>> = Mutex::new(Vec::new());
static VALID_WEAPONS: Mutex<Option<Vec<u32>>> = Mutex::new(None);

#[derive(Clone, Copy)]
struct Active {
    owner: (usize, usize),
    busy: bool,
    played: Option<(H, u32, u64)>,
}

static ACTIVE: arc_swap::ArcSwapOption<Active> = arc_swap::ArcSwapOption::const_empty();

fn publish(s: &Swap) {
    let busy = s.st != St::Idle;
    let played = (s.ours != (0, 0)).then_some((s.original, s.original_char, s.model));
    ACTIVE.store((busy || played.is_some()).then(|| std::sync::Arc::new(Active {
        owner: (s.owner, s.owner_thread), busy, played,
    })));
}

pub fn busy() -> bool {
    ACTIVE.load().as_ref().is_some_and(|s| s.busy)
}

fn played() -> Option<(H, u32, u64)> {
    ACTIVE.load().as_ref()?.played
}

pub fn playing_other() -> bool {
    played().is_some()
}

pub fn original_lead() -> Option<cac_core::Gender> {
    Some(if male_of_char(played()?.1)? { cac_core::Gender::Male } else { cac_core::Gender::Female })
}

pub(crate) fn script_owner(copy: usize) -> (usize, usize) {
    match ACTIVE.load().as_deref() {
        Some(s) if s.owner.0 != 0 && (s.busy || copy == 0) => s.owner,
        _ => (copy, 0),
    }
}

pub(crate) fn original() -> Option<H> {
    played().map(|p| p.0).filter(|h| *h != (0, 0))
}

/// The edited model can't wear player clothing: the menu's stand-in while it is open (a character tried on, a
/// person), else the played model.
pub fn foreign_catalog() -> bool {
    match crate::target::status().model {
        0 => played().is_some_and(|p| !takes_player_catalog(p.2)),
        m => !takes_player_catalog(m),
    }
}

/// Only the two leads' rigs (player_story000_00 / _01) wear the player catalog; every story or ambient model has its
/// own look book (findings/AF-model-capability-map.md; Raul 0x520920fdf951443 logged missing_ids on every item).
pub fn takes_player_catalog(model: u64) -> bool {
    male_of_model(model).is_some()
}

pub fn on_save_load() {
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if let St::Loading { key, .. } | St::Spawning { key, .. } | St::Switch { key, .. } = s.st {
        unneeded(key);
    }
    ORPHANS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    PENDING_WEAPONS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    let mut slot = ASK.lock().unwrap_or_else(|e| e.into_inner());
    *slot = None;
    *s = Swap::empty();
    ACTIVE.store(None);
}

fn unneeded(key: u64) {
    if key != 0 {
        let _ = invoke(nat::SET_MODEL_AS_NO_LONGER_NEEDED, &[key]);
    }
}

fn note(what: &str, detail: &str) {
    crate::probe_live::emit_ext(&format!("swap_{what}"), &[("detail", detail.to_string())]);
}

fn note_with(what: &str, detail: impl FnOnce() -> String) {
    crate::probe_live::emit_lazy("swap_", what, detail);
}

fn answer(back: bool, ok: bool, msg: &str) {
    note(if ok { "done" } else { "failed" }, msg);
    if let Ok(mut d) = DONE.lock() {
        d.push((back, ok, msg.to_string()));
    }
}

fn b(r: Option<[u64; crate::vise_link::MAX_RETURNS]>) -> bool {
    r.is_some_and(|r| r[0] & 0xFF != 0)
}

fn model_of(h: H) -> u64 {
    invoke(nat::GET_ENTITY_MODEL, &handle_args(h)).map_or(0, |r| r[0])
}

fn char_of(h: H) -> u32 {
    invoke(nat::GET_PERSCHAR_INDEX_FROM_PED_INDEX, &handle_args(h))
        .filter(|r| (r[0] | r[1]) != 0)
        .and_then(|pc| invoke(nat::GET_PERSCHAR_INFO_HASH, &[pc[0], pc[1]]))
        .map_or(0, |r| r[0] as u32)
}

fn player_char() -> u32 {
    invoke(nat::VI_GET_PLAYER_CHARACTER_HASH, &[0]).map_or(0, |r| r[0] as u32)
}

fn lead_char(ch: u32, model: u64) -> u32 {
    match male_of_char(ch).or_else(|| male_of_model(model)).or_else(|| male_of_char(player_char())) {
        Some(true) => CHAR_JASON,
        Some(false) => CHAR_LUCIA,
        None => ch,
    }
}

fn snapshot(h: H) -> Option<At> {
    let pos = invoke(nat::GET_ENTITY_COORDS, &[h.0, h.1, 0])?;
    let heading = invoke(nat::GET_ENTITY_HEADING, &handle_args(h)).map_or(0, |r| r[0] as u32);
    let veh = invoke(nat::GET_VEHICLE_PED_IS_USING, &[h.0, h.1, 0]).map_or((0, 0), |r| (r[0], r[1]));
    let mut seat = -2i64;
    if exists(veh) {
        for s in -1i64..=15 {
            let r = invoke(nat::GET_PED_IN_VEHICLE_SEAT, &[veh.0, veh.1, s as i32 as u32 as u64]);
            if r.is_some_and(|r| (r[0], r[1]) == h) {
                seat = s;
                break;
            }
        }
    }
    Some(([pos[0], pos[1]], heading, veh, seat))
}

fn standing(s: &Swap, me: H) -> Option<At> {
    let at = snapshot(me)?;
    Some(if s.borrowed { beside(me, at) } else { at })
}

fn beside(h: H, at: At) -> At {
    let off = crate::target_logic::cells_of([1.5, 0.0, 0.0]);
    let pos = invoke(nat::GET_OFFSET_FROM_ENTITY_IN_WORLD_COORDS, &[h.0, h.1, off[0], off[1]])
        .map(|r| [r[0], r[1]])
        .unwrap_or(at.0);
    (pos, at.1, (0, 0), -2)
}

fn clear_tasks_now(p: H) {
    if exists(p) {
        let _ = invoke(nat::CLEAR_PED_TASKS_IMMEDIATELY, &[p.0, p.1, 0, 0]);
    }
}

/// Hide `p` (saving `GET_ENTITY_CAN_BE_DAMAGED` on first hide) or restore it fully (including `SET_ENTITY_CAN_BE_DAMAGED`,
/// `RESET_ENTITY_ALPHA`, and `CLEAR_PED_TASKS_IMMEDIATELY`, per Modmee `bodyswap.inc:200-234`).
fn hide_orig(s: &mut Swap, p: H, on: bool, restore_collision: bool) {
    if !exists(p) {
        return;
    }
    if on {
        if s.orig_can_damage.is_none() {
            s.orig_can_damage = Some(b(invoke(nat::GET_ENTITY_CAN_BE_DAMAGED, &handle_args(p))));
        }
        stow(p);
        ent_bool(nat::SET_ENTITY_INVINCIBLE, p, true);
    } else {
        unhide(p, restore_collision, s.orig_can_damage.take().unwrap_or(true));
        clear_tasks_now(p);
    }
}

fn stow(p: H) {
    ent_bool(nat::SET_ENTITY_VISIBLE, p, false);
    let _ = invoke(nat::SET_ENTITY_COLLISION, &[p.0, p.1, 0, 0, 0]);
    ent_bool(nat::FREEZE_ENTITY_POSITION, p, true);
}

fn unhide(p: H, collision: bool, can_damage: bool) {
    ent_bool(nat::SET_ENTITY_VISIBLE, p, true);
    let _ = invoke(nat::RESET_ENTITY_ALPHA, &handle_args(p));
    if collision {
        let _ = invoke(nat::SET_ENTITY_COLLISION, &[p.0, p.1, 1, 1, 0]);
    }
    ent_bool(nat::FREEZE_ENTITY_POSITION, p, false);
    ent_bool(nat::SET_ENTITY_INVINCIBLE, p, false);
    ent_bool(nat::SET_ENTITY_CAN_BE_DAMAGED, p, can_damage);
}

fn teleport_only(p: H, pos: [u64; 2], heading: u32) {
    let _ = invoke(nat::SET_ENTITY_COORDS, &[p.0, p.1, pos[0], drop_one_metre(pos[1]), 0, 0, 0, 0, MINUS_ONE]);
    let _ = invoke(nat::SET_ENTITY_HEADING, &[p.0, p.1, u64::from(heading)]);
}

fn place(p: H, at: At) {
    let (pos, heading, veh, seat) = at;
    if seat >= -1 && exists(veh) {
        let _ = invoke(nat::SET_PED_INTO_VEHICLE, &[p.0, p.1, veh.0, veh.1, seat as i32 as u32 as u64]);
    } else {
        teleport_only(p, pos, heading);
    }
}

/// CHANGE_PLAYER_PED (0x0AB768C90340657C); `fresh` TRUE for a ped we made, FALSE for one already in the world.
fn take_control(p: H, fresh: bool) {
    let idx = player_index();
    let _ = crate::guard::guarded(|| invoke(nat::CHANGE_PLAYER_PED, &[idx, p.0, p.1, fresh as u64, 0, 0]));
}

fn player_index() -> u64 {
    invoke(nat::GET_PLAYER_INDEX, &[]).map_or(0, |r| r[0] & 0xFFFF_FFFF)
}

fn health(p: H) -> i32 {
    invoke(nat::GET_ENTITY_HEALTH, &handle_args(p)).map_or(0, |r| r[0] as u32 as i32)
}

fn max_health(p: H) -> i32 {
    invoke(nat::GET_ENTITY_MAX_HEALTH, &[p.0, p.1, 0]).map_or(0, |r| r[0] as u32 as i32)
}

fn set_health(p: H, hp: i32) {
    let _ = invoke(nat::SET_ENTITY_HEALTH, &[p.0, p.1, hp as u32 as u64, 0, 0, 0, 0]);
}

fn set_max_health(p: H, hp: i32) {
    let _ = invoke(nat::SET_ENTITY_MAX_HEALTH, &[p.0, p.1, hp as u32 as u64]);
}

// ------------------------------------------------------------------------------------------ asplayer (Kerosene)

fn read_own_stats(p: H) -> OwnStats {
    let mut o = OwnStats::default();
    o.group = invoke(nat::GET_PED_RELATIONSHIP_GROUP_HASH, &handle_args(p)).map_or(0, |r| r[0] as u32);
    o.home = invoke(nat::GET_PED_RELATIONSHIP_GROUP_DEFAULT_HASH, &handle_args(p)).map_or(0, |r| r[0] as u32);
    o.personality = invoke(nat::GET_PED_INTERACTION_PERSONALITY, &handle_args(p)).map_or(0, |r| r[0] as u32);
    o.brawl = invoke(nat::GET_PED_BRAWLING_STYLE, &handle_args(p)).map_or(0, |r| r[0] as u32);
    o.max_health = max_health(p);
    for (i, &attr) in ATTR_RANKS.iter().enumerate() {
        o.ranks[i] = invoke(nat::GET_ATTRIBUTE_RANK, &[p.0, p.1, attr]).map_or(0, |r| r[0] as u32 as i32);
    }
    for (i, &flag) in BLOCKERS.iter().enumerate() {
        o.blocked[i] = b(invoke(nat::GET_PED_CONFIG_FLAG, &[p.0, p.1, flag]));
    }
    o
}

fn current_weapon_of(p: H) -> u32 {
    #[repr(align(16))]
    struct Out([u64; 2]);
    let mut out = Out([0, 0]);
    let ok = b(invoke(nat::GET_CURRENT_PED_WEAPON, &[p.0, p.1, std::ptr::addr_of_mut!(out.0) as u64, 0, 0]));
    if ok { out.0[0] as u32 } else { 0 }
}

fn carried_weapons(p: H) -> Vec<u32> {
    let mut out = Vec::new();
    let mut push = |w: u32| {
        if w != 0 && w != WEAPON_UNARMED && !out.contains(&w) {
            out.push(w);
        }
    };
    push(current_weapon_of(p));
    if let Some(r) = invoke(nat::GET_BEST_PED_WEAPON, &[p.0, p.1, 0, 1]) {
        push(r[0] as u32);
    }
    let valid: Vec<u32> = {
        let mut g = VALID_WEAPONS.lock().unwrap_or_else(|e| e.into_inner());
        g.get_or_insert_with(|| {
            WEAPON_TABLE
                .iter()
                .copied()
                .filter(|&w| b(invoke(nat::IS_WEAPON_VALID, &[u64::from(w)])))
                .collect()
        })
        .clone()
    };
    for w in valid {
        if b(invoke(nat::IS_PED_CARRYING_WEAPON, &[p.0, p.1, u64::from(w)])) {
            push(w);
        }
    }
    out
}

fn capture_combat(you: H) -> CombatSnap {
    if !exists(you) {
        return CombatSnap::default();
    }
    let own = read_own_stats(you);
    CombatSnap { valid: true, own, health: health(you), weapons: carried_weapons(you) }
}

fn keep_borrowed_own(s: &mut Swap, p: H) {
    if !exists(p) || s.borrowed_own.iter().any(|(h, _)| *h == p) {
        return;
    }
    let own = read_own_stats(p);
    if s.borrowed_own.len() >= 16 {
        s.borrowed_own.remove(0);
    }
    s.borrowed_own.push((p, own));
}

fn fill_ammo(p: H, w: u32) {
    let ammo = invoke(nat::GET_PED_AMMO_TYPE_FROM_WEAPON, &[p.0, p.1, u64::from(w)]).map_or(0, |r| r[0] as u32);
    if ammo == 0 {
        return;
    }
    #[repr(align(16))]
    struct Mx([u64; 2]);
    let mut mx = Mx([0, 0]);
    let _ = invoke(nat::GET_MAX_AMMO, &[p.0, p.1, std::ptr::addr_of_mut!(mx.0) as u64, u64::from(w)]);
    let cap = (mx.0[0] as u32 as i32).max(1);
    let cap = if cap <= 1 { 9999 } else { cap };
    let _ = invoke(nat::SET_PED_AMMO_BY_TYPE, &[p.0, p.1, u64::from(ammo), cap as u32 as u64, 0]);
}

fn equip_fists(p: H) {
    let fists = invoke(nat::GET_DEFAULT_UNARMED_WEAPON_HASH, &handle_args(p))
        .map(|r| r[0] as u32)
        .filter(|&h| h != 0)
        .unwrap_or(WEAPON_UNARMED);
    let _ = invoke(nat::SET_CURRENT_PED_WEAPON, &[p.0, p.1, u64::from(fists), 1, 0, 0, 0, 0]);
}

fn start_weapon_give(p: H, w: u32) {
    if b(invoke(nat::IS_PED_CARRYING_WEAPON, &[p.0, p.1, u64::from(w)])) {
        fill_ammo(p, w);
        return;
    }
    let Some(prog) = crate::vise_link::script().map(|s| s.program) else { return };
    let token = task_token_for(prog, VEHICLE_TASK_TYPE_HASH);
    if token == 0 {
        return;
    }
    if PENDING_WEAPONS.lock().unwrap_or_else(|e| e.into_inner()).len() >= 32 {
        return;
    }
    let args = [p.0, p.1, 0, 0, u64::from(w), GIVE_COUNT_1, GIVE_REASON_DEFAULT, 0, 0, u64::from(token)];
    let Some(r) = invoke(nat::GIVE_ITEM_TO_PED_ASYNC, &args) else { return };
    if let Some(task) = pin_async_task(r[0] as usize) {
        PENDING_WEAPONS.lock().unwrap_or_else(|e| e.into_inner()).push(PendingWeapon { ped: p, weapon: w, task });
    }
}

fn poll_pending_weapons(now: u64) {
    let mut q = PENDING_WEAPONS.lock().unwrap_or_else(|e| e.into_inner());
    let mut i = 0;
    while i < q.len() {
        let Some(ok) = q[i].task.weapon_ready(now) else {
            i += 1;
            continue;
        };
        let item = q.swap_remove(i);
        if ok && exists(item.ped) {
            fill_ammo(item.ped, item.weapon);
            if player() == Some(item.ped) {
                equip_fists(item.ped);
            }
        }
    }
}

fn apply_combat(s: &mut Swap, np: H, snap: &CombatSnap, borrowed: bool) {
    if !snap.valid || !exists(np) || player() != Some(np) {
        return;
    }
    let before = if borrowed {
        s.borrowed_own
            .iter()
            .find(|(h, _)| *h == np)
            .map(|(_, o)| *o)
            .unwrap_or_else(|| {
                let o = read_own_stats(np);
                s.borrowed_own.push((np, o));
                o
            })
    } else {
        read_own_stats(np)
    };
    let animal = !b(invoke(nat::IS_PED_HUMAN, &handle_args(np)));
    set_identity(np, &snap.own, !animal);
    for (i, &attr) in ATTR_RANKS.iter().enumerate() {
        let want = snap.own.ranks[i];
        if want > 0 && want != before.ranks[i] {
            let _ = invoke(nat::SET_ATTRIBUTE_BASE_RANK, &[np.0, np.1, attr, want as u32 as u64]);
        }
    }
    if !animal {
        let _ = invoke(nat::SET_PED_HEALTH_CONFIG, &[np.0, np.1, u64::from(PLAYER_HEALTH_CONFIG)]);
    }
    for (i, &flag) in BLOCKERS.iter().enumerate() {
        if before.blocked[i] {
            let _ = invoke(nat::SET_PED_CONFIG_FLAG, &[np.0, np.1, flag, 0]);
        }
    }
    let mut max_h = before.max_health;
    if snap.own.max_health > max_h {
        set_max_health(np, snap.own.max_health);
        max_h = snap.own.max_health;
    }
    if snap.health > 0 && max_h > 0 {
        set_health(np, snap.health.max(health(np)).min(max_h));
    }
    if !animal {
        for &w in &snap.weapons {
            start_weapon_give(np, w);
        }
        equip_fists(np);
    }
    note(
        "asplayer",
        &format!(
            "ped={:#x}:{:#x} borrowed={borrowed} animal={animal} brawl={:#x} max_hp={} weapons={}",
            np.0, np.1, snap.own.brawl, max_h, snap.weapons.len()
        ),
    );
}

fn set_identity(p: H, o: &OwnStats, brawl: bool) {
    if o.group != 0 {
        let _ = invoke(nat::SET_PED_RELATIONSHIP_GROUP_HASH, &[p.0, p.1, u64::from(o.group)]);
    }
    if o.home != 0 {
        let _ = invoke(nat::SET_PED_RELATIONSHIP_GROUP_DEFAULT_HASH, &[p.0, p.1, u64::from(o.home)]);
    }
    if o.personality != 0 {
        let _ = invoke(nat::SET_PED_INTERACTION_PERSONALITY, &[p.0, p.1, u64::from(o.personality)]);
    }
    if brawl && o.brawl != 0 {
        let _ = invoke(nat::SET_PED_BRAWLING_STYLE, &[p.0, p.1, u64::from(o.brawl)]);
    }
}

/// A borrowed ped control left: restore its saved stats (`asplayer::release`), then back to the world. Never deleted.
fn let_go(s: &mut Swap, p: H) {
    let saved = s.borrowed_own.iter().position(|(h, _)| *h == p).map(|i| s.borrowed_own.remove(i).1);
    if !exists(p) || player() == Some(p) {
        return;
    }
    if let Some(o) = saved {
        set_identity(p, &o, true);
        for (i, &attr) in ATTR_RANKS.iter().enumerate() {
            if o.ranks[i] > 0 {
                let _ = invoke(nat::SET_ATTRIBUTE_BASE_RANK, &[p.0, p.1, attr, o.ranks[i] as u32 as u64]);
            }
        }
        for (i, &flag) in BLOCKERS.iter().enumerate() {
            if o.blocked[i] {
                let _ = invoke(nat::SET_PED_CONFIG_FLAG, &[p.0, p.1, flag, 1]);
            }
        }
        if o.max_health > 0 {
            if max_health(p) != o.max_health {
                set_max_health(p, o.max_health);
            }
            if health(p) > o.max_health {
                set_health(p, o.max_health);
            }
        }
    }
    unhide(p, true, true);
    note_with("borrowed_released", || format!("{:#x}:{:#x} stays in the world", p.0, p.1));
}

// ------------------------------------------------------------------------------------------ delete & orphan queue

/// Never the played ped (Kerosene deleteEntity refuses that too). Returns true if the entity is gone.
fn delete_now(p: H) -> bool {
    if !exists(p) {
        return true;
    }
    if player() == Some(p) {
        return false;
    }
    let _ = invoke(nat::SET_ENTITY_AS_MISSION_ENTITY, &[p.0, p.1, 1, 1]);
    #[repr(align(16))]
    struct A([u64; 2]);
    let mut a = A([p.0, p.1]);
    let _ = invoke(nat::DELETE_PED, &[std::ptr::addr_of_mut!(a.0) as u64]);
    if exists(p) {
        let mut a = A([p.0, p.1]);
        let _ = invoke(nat::DELETE_ENTITY, &[std::ptr::addr_of_mut!(a.0) as u64]);
    }
    !exists(p)
}

fn queue_orphan(h: H, owner: usize, thread: usize, now: u64, tries: u32) {
    if (h.0 | h.1) == 0 || !exists(h) {
        return;
    }
    // Hide, freeze, disable collision while waiting for creator thread
    stow(h);
    if let Ok(mut q) = ORPHANS.lock() {
        if !q.iter().any(|o| o.h == h) && q.len() < 32 {
            q.push(OrphanPed { h, owner, thread, since: now, tries });
        }
    }
}

/// Delete `p` if running on its creator script thread; otherwise hide it and queue for creator-thread deletion.
fn delete_or_orphan(s: &Swap, p: H, cur_prog: Option<usize>, cur_thread: usize, now: u64) {
    if (p.0 | p.1) == 0 || !exists(p) || player() == Some(p) {
        return;
    }
    let in_creator = (s.owner == 0 || cur_prog == Some(s.owner))
        && (s.owner_thread == 0 || cur_thread == s.owner_thread);
    if in_creator && delete_now(p) {
        return;
    }
    queue_orphan(p, s.owner, s.owner_thread, now, u32::from(in_creator));
    note(
        "orphan_queued",
        &format!("ped={:#x}:{:#x} owner={:#x} thread={:#x} cur_thread={:#x}", p.0, p.1, s.owner, s.owner_thread, cur_thread),
    );
}

pub(crate) fn drain_orphans(program: usize, cur_thread: usize) {
    let cur_prog = Some(program);
    let now = now_ms();
    crate::preview_copy::collect_spawns(|h, task| {
        let owner = cur_prog == Some(task.owner) && cur_thread == task.thread;
        if player() != Some(h) && !(owner && delete_now(h)) {
            queue_orphan(h, task.owner, task.thread, now, u32::from(owner));
        }
        note_with("orphan_spawn_cleaned", || format!("ped={:#x}:{:#x}", h.0, h.1));
    });
    if let Ok(mut q) = ORPHANS.lock() {
        let mut i = 0;
        while i < q.len() {
            let h = q[i].h;
            if !exists(h) {
                q.swap_remove(i);
                continue;
            }
            if player() == Some(h) {
                i += 1;
                continue;
            }
            let in_creator = (q[i].owner == 0 || cur_prog == Some(q[i].owner))
                && (q[i].thread == 0 || cur_thread == q[i].thread);
            if in_creator {
                if delete_now(h) {
                    note_with("orphan_deleted", || format!("ped={:#x}:{:#x} tries={}", h.0, h.1, q[i].tries + 1));
                    q.swap_remove(i);
                    continue;
                }
                q[i].tries = q[i].tries.saturating_add(1);
            }
            if now.saturating_sub(q[i].since) > ORPHAN_MAX_MS || q[i].tries >= ORPHAN_MAX_TRIES {
                note_with("orphan_dropped", || format!("ped={:#x}:{:#x} tries={}", h.0, h.1, q[i].tries));
                q.swap_remove(i);
                continue;
            }
            i += 1;
        }
    }
}

// ------------------------------------------------------------------------------------------ pure helpers & guards

/// Scales `body_hp / body_max` onto `orig_max` (Modmee `bodyswap.inc:1053`), clamped to `[1, orig_max]`.
pub(crate) fn hp_ratio_restore(body_hp: i32, body_max: i32, orig_max: i32) -> Option<i32> {
    if body_hp <= 0 || body_max <= 0 || orig_max <= 0 {
        return None;
    }
    let scaled = ((f64::from(body_hp) * f64::from(orig_max)) / f64::from(body_max)).round() as i64;
    Some(scaled.clamp(1, i64::from(orig_max)) as i32)
}

/// Phone Guard edge latch: returns true only on the rising edge when the phone opens, preventing infinite re-triggers
/// if `SwitchBack` fails while the phone remains up.
pub(crate) fn phone_guard_step(acted: &mut bool, phone_up: bool) -> bool {
    if phone_up {
        if !*acted {
            *acted = true;
            return true;
        }
        false
    } else {
        *acted = false;
        false
    }
}

/// Death Guard backoff latch: triggers once after being dead for `DEAD_MS`, then backs off for `DEAD_BACKOFF_MS` so
/// a failed `SwitchBack` while dead never infinite-loops.
pub(crate) fn death_guard_step(dead_since: &mut u64, backoff_until: &mut u64, dead: bool, now: u64) -> bool {
    if !dead {
        *dead_since = 0;
        *backoff_until = 0;
        return false;
    }
    if now < *backoff_until {
        return false;
    }
    if *dead_since == 0 {
        *dead_since = now;
        return false;
    }
    if now.saturating_sub(*dead_since) > DEAD_MS {
        *dead_since = 0;
        *backoff_until = now.saturating_add(DEAD_BACKOFF_MS);
        return true;
    }
    false
}

/// Character-switch button rising edge detector (Modmee `bodyswap.inc:282-290`).
pub(crate) fn switch_edge_step(was: &mut bool, now_pressed: bool) -> bool {
    let edge = now_pressed && !*was;
    *was = now_pressed;
    edge
}

/// Timeout checks that must run BEFORE `!in_owner` script-thread gates (fixes P0-1 & P2-2).
pub(crate) fn loading_timed_out(since: u64, now: u64) -> bool {
    now.saturating_sub(since) >= LOAD_MS + NO_SCRIPT_MS
}

pub(crate) fn switch_timed_out(since: u64, now: u64) -> bool {
    now.saturating_sub(since) > SWITCH_TIMEOUT_MS
}

pub(crate) fn await_timed_out(since: u64, now: u64) -> bool {
    now.saturating_sub(since) > CONTROL_MS
}

pub(crate) fn back_timed_out(since: u64, now: u64) -> bool {
    now.saturating_sub(since) > BACK_TIMEOUT_MS
}

pub(crate) fn back_prep_ready(ready_at: u64, now: u64) -> bool {
    now >= ready_at
}

/// Why a forward swap (or live swap) is blocked right now.
fn swap_blocked(me: H, forward: bool) -> Option<&'static str> {
    let base = crate::preview_copy::base();
    if crate::vise_link::save_loading(base) {
        return Some("save_loading");
    }
    if b(invoke(nat::GET_IS_LOADING_SCREEN_ACTIVE, &[])) {
        return Some("loading_screen");
    }
    if b(invoke(nat::IS_SCREEN_FADED_OUT, &[])) || b(invoke(nat::IS_SCREEN_FADING_OUT, &[])) {
        return Some("screen_faded");
    }
    if b(invoke(nat::IS_CUTSCENE_PLAYING, &[])) {
        return Some("cutscene");
    }
    if b(invoke(nat::IS_PLAYER_SWITCH_IN_PROGRESS, &[])) || b(invoke(nat::CHARACTER_SWAP_ACTIVE, &[])) {
        return Some("player_switch");
    }
    if b(invoke(nat::IS_PLAYER_BEING_ARRESTED, &[player_index(), 1])) {
        return Some("arrest");
    }
    if forward {
        if b(invoke(nat::IS_SAVE_IN_PROGRESS, &[])) || b(invoke(nat::IS_AUTOSAVE_QUEUED, &[])) {
            return Some("save_in_progress");
        }
        if b(invoke(nat::IS_PED_DEAD_OR_DYING, &[me.0, me.1, 1])) || b(invoke(nat::IS_ENTITY_DEAD, &handle_args(me))) {
            return Some("dead");
        }
        if b(invoke(nat::IS_PED_RAGDOLL, &handle_args(me))) {
            return Some("ragdoll");
        }
    }
    None
}

/// SET_ENTITY_COORDS puts a ped 1 m above the given z (preview_copy park reuse and parlor_place subtract 1.0 too): the
/// z cell of a GET_ENTITY_COORDS result, 1 m lower, so the ped lands exactly where the played one stood (run 38: +1 m pop).
fn drop_one_metre(z_cell: u64) -> u64 {
    let z = f32::from_bits(z_cell as u32) - 1.0;
    (z_cell & !0xFFFF_FFFF) | u64::from(z.to_bits())
}

fn add_half_metre(pos: [u64; 2]) -> [u64; 2] {
    let z = f32::from_bits(pos[1] as u32) + 0.5;
    [pos[0], (pos[1] & !0xFFFF_FFFF) | u64::from(z.to_bits())]
}

// ------------------------------------------------------------------------------------------ PERSCHAR recovery

fn perschar_candidates(s: &Swap) -> Vec<u32> {
    let mut out = Vec::new();
    let mut add = |h: u32| {
        if h != 0 && !out.contains(&h) {
            out.push(h);
        }
    };
    add(s.original_char);
    let pchar = player_char();
    if male_of_char(pchar).is_some() {
        add(pchar);
    }
    add(CHAR_JASON);
    add(CHAR_LUCIA);
    out
}

fn perschar_ped_if_alive(pc: H, ours: H) -> Option<H> {
    let p = invoke(nat::GET_PERSCHAR_PED_INDEX, &[pc.0, pc.1]).map(|r| (r[0], r[1]))?;
    (exists(p) && p != ours && !b(invoke(nat::IS_ENTITY_DEAD, &handle_args(p)))).then_some(p)
}

/// Tries to find an immediately live story ped from `PERSCHAR`, or starts non-blocking `St::Recover` (revive/spawn).
fn start_perschar_recovery(s: &mut Swap, now: u64, kill: bool) -> Result<Option<H>, &'static str> {
    for hash in perschar_candidates(s) {
        let Some(pc) = invoke(nat::GET_PERSISTENT_CHARACTER, &[u64::from(hash)])
            .map(|r| (r[0], r[1]))
            .filter(|h| (h.0 | h.1) != 0)
        else {
            continue;
        };
        if !b(invoke(nat::IS_PERSISTENT_CHARACTER_VALID, &[pc.0, pc.1])) {
            continue;
        }
        if let Some(p) = perschar_ped_if_alive(pc, s.ours) {
            s.original = p;
            s.original_char = hash;
            note_with("perschar_recovered", || format!("char={hash:#x} ped={:#x}:{:#x} immediate=true", p.0, p.1));
            return Ok(Some(p));
        }
        if b(invoke(nat::IS_PERSISTENT_CHARACTER_DEAD, &[pc.0, pc.1])) {
            let _ = invoke(nat::REVIVE_PERSCHAR, &[pc.0, pc.1]);
            s.st = St::Recover { since: now, pc, char_hash: hash, stage: RecoverStage::ReviveWait, stage_since: now, kill };
            note_with("perschar_revive", || format!("char={hash:#x}"));
            return Ok(None);
        }
        let _ = invoke(nat::FORCE_SPAWN_PERSCHAR, &[pc.0, pc.1]);
        s.st = St::Recover { since: now, pc, char_hash: hash, stage: RecoverStage::SpawnWait, stage_since: now, kill };
        note_with("perschar_spawn", || format!("char={hash:#x}"));
        return Ok(None);
    }
    Err("Your story character is gone (the title dropped it and PERSCHAR recovery found no valid character).")
}

/// The person played before a cutscene, played again once it is over and the screen is up for 1.5 s. True: asked.
fn resume_after_cutscene(s: &mut Swap, now: u64) -> bool {
    const SETTLE_MS: u64 = 1_500;
    let p = s.parked;
    if !exists(p) {
        s.parked = (0, 0);
        note("parked_gone", "the person kept through the cutscene is gone");
        return false;
    }
    if b(invoke(nat::IS_CUTSCENE_PLAYING, &[])) || b(invoke(nat::IS_SCREEN_FADING_OUT, &[])) || b(invoke(nat::IS_SCREEN_FADED_OUT, &[])) {
        s.parked_at = now;
        return false;
    }
    if now.saturating_sub(s.parked_at) < SETTLE_MS {
        return false;
    }
    let Some(me) = player() else { return false };
    if swap_blocked(me, true).is_some() {
        s.parked_at = now;
        return false;
    }
    let Some(at) = snapshot(me) else { return false };
    s.parked = (0, 0);
    let _ = invoke(nat::SET_ENTITY_COLLISION, &[p.0, p.1, 1, 1, 0]);
    ent_bool(nat::FREEZE_ENTITY_POSITION, p, false);
    s.at = at;
    s.t0 = now;
    s.pending_combat = Some(capture_combat(me));
    s.st = St::Switch { key: 0, np: p, borrowed: s.parked_borrowed, since: now };
    publish(s);
    note_with("resumed_after_cutscene", || format!("ped={:#x}:{:#x}", p.0, p.1));
    true
}

fn begin_back(s: &mut Swap, now: u64, kill: bool) {
    s.st = St::BackPrep { since: now, kill };
    publish(s);
}

fn ask_back(s: &mut Swap, me: H, now: u64) {
    match swap_blocked(me, false) {
        Some(why) => refuse(true, why),
        None => begin_back(s, now, false),
    }
}

fn refuse(back: bool, why: &str) {
    let what = if back { "switch back" } else { "change character" };
    answer(back, false, &format!("Cannot {what} right now ({}).", why.replace('_', " ")));
}

fn adopt(s: &mut Swap, owner: usize, thread: usize, now: u64) {
    if s.owner == 0 {
        s.owner = owner;
        s.owner_thread = thread;
        s.owner_thread_seen = now;
    }
    publish(s);
}

fn notify_after_switch_back(restored_char: u32, orig: H) {
    let model = if exists(orig) { model_of(orig) } else { 0 };
    if let Some(male) = male_of_char(restored_char) {
        if crate::PROTAG_SWAP_LOADED.load(Relaxed) {
            crate::pswap::wears::redress(usize::from(male));
        }
    }
    crate::appearance::nudge();
    if model != 0 {
        model_changed(model);
    }
}

fn model_changed(model: u64) {
    crate::eye_colour::on_player_model_changed(model);
    crate::addon_host::panels_on_player_model_changed(model);
}

fn release_ours(s: &mut Swap, cur_prog: Option<usize>, cur_thread: usize, now: u64) {
    let ours = s.ours;
    if s.borrowed {
        let_go(s, ours);
    } else {
        delete_or_orphan(s, ours, cur_prog, cur_thread, now);
    }
}

fn forget(s: &mut Swap) {
    s.ours = (0, 0);
    s.original = (0, 0);
    s.original_char = 0;
    s.orig_can_damage = None;
    s.borrowed = false;
    s.back_hp = 0;
    s.back_max_hp = 0;
    s.phone_acted = false;
    s.dead_since = 0;
    s.dead_backoff_until = 0;
    s.pending_combat = None;
    if s.st == St::Idle { publish(s); }
}

fn give_up(s: &mut Swap, msg: &str) {
    s.at = NOWHERE;
    s.st = St::Idle;
    publish(s);
    answer(true, false, msg);
}

fn finish_back(s: &mut Swap, cur_prog: Option<usize>, cur_thread: usize, now: u64, kill: bool) {
    let orig = s.original;
    let ours = s.ours;
    let was_borrowed = s.borrowed;
    let veh = s.at.2;
    let seat = s.at.3;
    let back_hp = s.back_hp;
    let back_max_hp = s.back_max_hp;
    let restored = s.original_char;

    // 1. Clear tasks on orig first so it is immediately under player control.
    clear_tasks_now(orig);

    // 2. Delete or release `ours` BEFORE seating `orig` into any vehicle (vacates the seat); for a cutscene it is kept
    // hidden, frozen and without collision, and played again once the cutscene is over
    let park = std::mem::take(&mut s.cut_park) && exists(ours);
    if park {
        stow(ours);
        s.parked = ours;
        s.parked_at = now;
        s.parked_borrowed = was_borrowed;
        note_with("parked_for_cutscene", || format!("ped={:#x}:{:#x}", ours.0, ours.1));
    } else if ours != (0, 0) {
        release_ours(s, cur_prog, cur_thread, now);
    }

    // 3. Restore visibility, collision, can_be_damaged, alpha on orig.
    hide_orig(s, orig, false, true);

    // 4. Seat into vehicle only when !was_borrowed and seat >= -1 and vehicle still exists.
    if !was_borrowed && seat >= -1 && exists(veh) {
        let _ = invoke(nat::SET_PED_INTO_VEHICLE, &[orig.0, orig.1, veh.0, veh.1, seat as i32 as u32 as u64]);
    }

    // 5. Carry health back onto orig (Modmee HP ratio or death transfer).
    if exists(orig) {
        if kill {
            set_health(orig, 0);
        } else if let Some(hp) = hp_ratio_restore(back_hp, back_max_hp, max_health(orig)) {
            set_health(orig, hp);
        }
    }

    s.at = NOWHERE;
    forget(s);
    s.st = St::Idle;
    publish(s);
    notify_after_switch_back(restored, orig);
    answer(true, true, "Back to your own character.");
}

// ------------------------------------------------------------------------------------------ tick & state machine

fn phase(st: &St) -> (std::mem::Discriminant<St>, Option<RecoverStage>) {
    (std::mem::discriminant(st), if let St::Recover { stage, .. } = st { Some(*stage) } else { None })
}

pub fn tick() {
    if !ENABLED.load(Relaxed) {
        return;
    }
    let now = now_ms();
    let Some(script) = crate::vise_link::script() else { return };
    let cur_prog = Some(script.program);
    let cur_thread = script.thread;
    poll_pending_weapons(now);

    let Ok(mut s) = STATE.try_lock() else { return };
    if s.owner_thread != 0 && cur_thread == s.owner_thread {
        s.owner_thread_seen = now;
    }
    // no timers between immediate steps: a state that finishes its work hands over in the same tick
    // (BackPrep -> BackWait deliberately waits 300 ms so teleport and CHANGE_PLAYER_PED never share a frame).
    for _ in 0..4 {
        let before = phase(&s.st);
        step(&mut s, cur_prog, cur_thread, now);
        if phase(&s.st) == before {
            break;
        }
    }
}

fn in_owner_thread(s: &Swap, cur_prog: Option<usize>, cur_thread: usize, now: u64) -> bool {
    if s.owner == 0 {
        return true;
    }
    if cur_prog != Some(s.owner) {
        return false;
    }
    if s.owner_thread == 0 || cur_thread == s.owner_thread {
        return true;
    }
    // Fallback if the exact creator thread stopped running for > 3 s
    now.saturating_sub(s.owner_thread_seen) > OWNER_THREAD_STALE_MS
}

fn start(s: &mut Swap, cur: Option<usize>, cur_thread: usize, now: u64, a: Ask) {
    let Some(me) = player() else {
        answer(matches!(a, Ask::SwitchBack), false, "No player character right now.");
        return;
    };
    match a {
        Ask::BecomePed { ped, owner, ours } => {
            if let Some(why) = swap_blocked(me, true) {
                refuse(false, why);
                return;
            }
            if player() == Some(ped) || !exists(ped) {
                answer(false, false, "That person is not there any more.");
                return;
            }
            // a ped the menu made is touched only from the script that made it (preview_copy notes)
            if ours && s.owner != 0 && owner != 0 && s.owner != owner {
                answer(false, false, "This NPC was made by another game script; play as a model from Models instead.");
                return;
            }
            adopt(s, if owner != 0 { owner } else { cur.unwrap_or(0) }, cur_thread, now);
            let Some(at) = standing(s, me) else {
                answer(false, false, "Your position is unknown right now.");
                return;
            };
            s.at = at;
            s.t0 = now;
            keep_borrowed_own(s, ped);
            s.pending_combat = Some(capture_combat(me));
            s.st = St::Switch { key: 0, np: ped, borrowed: true, since: now };
            note_with("asked_ped", || format!("ped={:#x}:{:#x} ours={ours} program={:#x}", ped.0, ped.1, s.owner));
        }
        Ask::SwitchBack => {
            crate::pswap::settings::next_body(None); // back to the lead (or another character chosen): nothing kept for the next load
            if s.ours == (0, 0) {
                answer(true, false, "Already your own character.");
                return;
            }
            ask_back(s, me, now);
        }
        Ask::Become(key) => {
            if model_of(me) == key {
                answer(false, true, "Already this model.");
                return;
            }
            if s.ours != (0, 0) && exists(s.original) && model_of(s.original) == key {
                ask_back(s, me, now);
                return;
            }
            if let Some(why) = swap_blocked(me, true) {
                refuse(false, why);
                return;
            }
            if !b(invoke(nat::IS_MODEL_A_PED, &[key])) {
                answer(false, false, "Not a character model in this game build.");
                return;
            }
            let _ = invoke(nat::REQUEST_MODEL, &[key, 0]);
            s.t0 = now;
            s.st = St::Loading { key, since: now };
            note_with("asked", || format!("model={key:#x} preloaded={}", b(invoke(nat::HAS_MODEL_LOADED, &[key]))));
        }
    }
}

fn step(s: &mut Swap, cur: Option<usize>, cur_thread: usize, now: u64) {
    let in_owner = in_owner_thread(s, cur, cur_thread, now);
    match s.st {
        St::Idle => {
            if in_owner && s.owner != 0 {
                follow(s, cur, cur_thread, now);
                if s.st != St::Idle {
                    return;
                }
                if s.parked != (0, 0) && resume_after_cutscene(s, now) {
                    return;
                }
            }
            let Some(a) = *ASK.lock().unwrap_or_else(|e| e.into_inner()) else { return };
            start(s, cur, cur_thread, now, a);
            publish(s);
            *ASK.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
        St::Loading { key, since } => {
            // Check timeout FIRST before !in_owner and before player()/snapshot() early returns (P0-1, P2-2).
            if loading_timed_out(since, now) {
                fail(s, key, "No game script could make the character here; try again elsewhere.");
                return;
            }
            let loaded = b(invoke(nat::HAS_MODEL_LOADED, &[key]));
            if !loaded && now.saturating_sub(since) < LOAD_MS {
                let _ = invoke(nat::REQUEST_MODEL, &[key, 0]);
                return;
            }
            if !in_owner {
                return;
            }
            let Some(me) = player() else { return };
            let Some(at) = standing(s, me) else { return };
            match spawn_begin(key, add_half_metre(at.0), at.1) {
                Ok(None) => {}
                Ok(Some(sp)) => {
                    adopt(s, sp.owner(), cur_thread, now);
                    s.at = at;
                    s.st = St::Spawning { key, sp };
                    note_with("spawning", || format!("loaded={loaded} program={:#x} thread={:#x}", s.owner, cur_thread));
                }
                Err(e) => fail(s, key, &format!("The title refused to make the character ({e}).")),
            }
        }
        St::Spawning { key, ref mut sp } => match spawn_poll(sp, now) {
            Polled::Wait => {}
            Polled::Done(np) => {
                if let Some(me) = player() {
                    s.pending_combat = Some(capture_combat(me));
                }
                s.st = St::Switch { key, np, borrowed: false, since: now };
            }
            Polled::Failed(e) => {
                fail(s, key, &format!("The title did not make the character ({e})."));
            }
        },
        St::Switch { key, np, borrowed, since } => {
            // Check timeout BEFORE !in_owner (P0-1).
            if switch_timed_out(since, now) {
                if !borrowed {
                    delete_or_orphan(s, np, cur, cur_thread, now);
                }
                fail(s, key, "The script thread was unavailable for the character switch.");
                return;
            }
            if !in_owner {
                return;
            }
            unneeded(key);
            if !exists(np) {
                return fail(s, 0, "The new character vanished before the switch.");
            }
            ent_bool(nat::SET_ENTITY_VISIBLE, np, true);
            if !borrowed {
                let _ = invoke(nat::SET_ENTITY_AS_MISSION_ENTITY, &[np.0, np.1, 1, 1]);
            }
            if s.ours == (0, 0) {
                let orig = player().unwrap_or((0, 0));
                s.original = orig;
                s.original_char = lead_char(char_of(orig), model_of(orig));
            }
            if s.pending_combat.is_none() {
                if let Some(me) = player().filter(|m| *m != np) {
                    s.pending_combat = Some(capture_combat(me));
                }
            }
            // Clear tasks on current ped if not in a vehicle (run 38 crouched cover fix).
            if let Some(me) = player().filter(|m| *m != np) {
                if !exists(invoke(nat::GET_VEHICLE_PED_IS_USING, &[me.0, me.1, 0]).map_or((0, 0), |r| (r[0], r[1]))) {
                    let _ = invoke(nat::CLEAR_PED_TASKS, &[me.0, me.1, 0]);
                }
            }
            take_control(np, !borrowed);
            s.st = St::Await { np, since: now, borrowed };
        }
        St::Await { np, since, borrowed } => {
            // Check timeout BEFORE !in_owner (P0-1).
            if await_timed_out(since, now) {
                if !borrowed {
                    delete_or_orphan(s, np, cur, cur_thread, now);
                }
                if s.ours == (0, 0) {
                    forget(s);
                }
                s.pending_combat = None;
                fail(s, 0, "The title did not hand control to the new character.");
                return;
            }
            if !in_owner {
                return;
            }
            if player() != Some(np) {
                return;
            }
            let was_borrowed = s.borrowed;
            if s.ours != (0, 0) {
                release_ours(s, cur, cur_thread, now);
            }
            let orig = s.original;
            hide_orig(s, orig, true, false);
            if was_borrowed {
                teleport_only(np, s.at.0, s.at.1);
            } else {
                place(np, s.at);
            }
            ent_bool(nat::SET_ENTITY_VISIBLE, np, true);
            if let Some(snap) = s.pending_combat.take() {
                apply_combat(s, np, &snap, borrowed);
            } else if !borrowed {
                let max = max_health(np);
                if max > 0 {
                    set_health(np, max);
                }
            }
            s.ours = np;
            s.borrowed = borrowed;
            s.model = model_of(np);
            s.show_until = now + RESHOW_MS;
            s.next_follow = now + FOLLOW_MS;
            s.dead_since = 0;
            s.dead_backoff_until = 0;
            s.phone_acted = false;
            s.switch_btn_was = true;
            s.st = St::Idle;
            publish(s);
            model_changed(s.model);
            note_with("timing", || format!("asked_to_done_ms={}", now.saturating_sub(s.t0)));
            answer(
                false,
                true,
                if borrowed {
                    "You are playing as this NPC. Switch back from the Character screen."
                } else {
                    "Changed."
                },
            );
        }
        St::BackPrep { since, kill } => {
            if back_timed_out(since, now) {
                abort_back(s, "The script thread was unavailable to switch back.");
                return;
            }
            if !in_owner {
                return;
            }
            let orig = s.original;
            let ours = s.ours;
            if exists(orig) && player() == Some(orig) {
                finish_back(s, cur, cur_thread, now, kill);
                return;
            }
            if !exists(orig) || b(invoke(nat::IS_ENTITY_DEAD, &handle_args(orig))) {
                match start_perschar_recovery(s, now, kill) {
                    Ok(Some(_)) => {} // s.original updated; continue below
                    Ok(None) => return, // entered St::Recover
                    Err(msg) => {
                        // Never stay permanently wedged if both orig and ours are gone!
                        if !exists(ours) {
                            forget(s);
                        }
                        give_up(s, msg);
                        return;
                    }
                }
            }
            let orig = s.original;
            if exists(ours) {
                s.back_hp = health(ours);
                s.back_max_hp = max_health(ours);
            }
            let mut at = snapshot(ours).or_else(|| player().and_then(snapshot)).unwrap_or(s.at);
            if s.borrowed {
                // 1.5 m offset from borrowed NPC to prevent capsule overlap; never pull orig into NPC's vehicle seat.
                let anchor = if exists(ours) { ours } else { player().unwrap_or(ours) };
                at = beside(anchor, at);
            }
            let into_veh = !s.borrowed && at.3 >= -1 && exists(at.2);
            // Unhide and clear tasks; keep collision off if we are about to seat into a vehicle after deleting `ours`.
            hide_orig(s, orig, false, !into_veh);
            // Teleport ONLY in BackPrep — CHANGE_PLAYER_PED runs 300 ms later in BackWait (P0-6).
            teleport_only(orig, at.0, at.1);
            s.at = at;
            s.st = St::BackWait { since, ready_at: now + BACK_PREP_WAIT_MS, kill };
        }
        St::BackWait { since, ready_at, kill } => {
            if back_timed_out(since, now) {
                abort_back(s, "The title did not hand control back.");
                return;
            }
            if !back_prep_ready(ready_at, now) {
                return;
            }
            if !in_owner {
                return;
            }
            let orig = s.original;
            if !exists(orig) {
                s.st = St::BackPrep { since, kill };
                return;
            }
            if player() == Some(orig) {
                finish_back(s, cur, cur_thread, now, kill);
                return;
            }
            // fresh = !s.borrowed (P0-6: FALSE when returning from a borrowed NPC, TRUE from created ped)
            take_control(orig, !s.borrowed);
            s.st = St::BackAwait { since: now, kill };
        }
        St::BackAwait { since, kill } => {
            if now.saturating_sub(since) > CONTROL_MS + 500 {
                abort_back(s, "The title did not hand control back.");
                return;
            }
            if !in_owner {
                return;
            }
            let orig = s.original;
            if player() == Some(orig) {
                finish_back(s, cur, cur_thread, now, kill);
                return;
            }
            if !exists(orig) {
                s.st = St::BackPrep { since: now, kill };
            }
        }
        St::Recover { since, pc, char_hash, stage, stage_since, kill } => {
            if !in_owner {
                if now.saturating_sub(since) > RECOVER_SPAWN_MS * 2 + RECOVER_DESPAWN_MS {
                    abort_back(s, "Could not recover your story character (script thread unavailable).");
                }
                return;
            }
            if let Some(p) = perschar_ped_if_alive(pc, s.ours) {
                s.original = p;
                s.original_char = char_hash;
                note_with("perschar_recovered", || format!("char={char_hash:#x} ped={:#x}:{:#x} stage={stage:?}", p.0, p.1));
                s.st = St::BackPrep { since: now, kill };
                return;
            }
            match stage {
                RecoverStage::ReviveWait => {
                    if now.saturating_sub(stage_since) >= RECOVER_REVIVE_MS {
                        let _ = invoke(nat::FORCE_SPAWN_PERSCHAR, &[pc.0, pc.1]);
                        s.st = St::Recover { since, pc, char_hash, stage: RecoverStage::SpawnWait, stage_since: now, kill };
                    }
                }
                RecoverStage::SpawnWait => {
                    if now.saturating_sub(stage_since) >= RECOVER_SPAWN_MS {
                        let _ = invoke(nat::FORCE_DESPAWN_PERSCHAR, &[pc.0, pc.1]);
                        s.st = St::Recover { since, pc, char_hash, stage: RecoverStage::DespawnWait, stage_since: now, kill };
                    }
                }
                RecoverStage::DespawnWait => {
                    let cur_p = invoke(nat::GET_PERSCHAR_PED_INDEX, &[pc.0, pc.1]).map_or((0, 0), |r| (r[0], r[1]));
                    if !exists(cur_p) || now.saturating_sub(stage_since) >= RECOVER_DESPAWN_MS {
                        let _ = invoke(nat::FORCE_SPAWN_PERSCHAR, &[pc.0, pc.1]);
                        s.st = St::Recover { since, pc, char_hash, stage: RecoverStage::RespawnWait, stage_since: now, kill };
                    }
                }
                RecoverStage::RespawnWait => {
                    if now.saturating_sub(stage_since) >= RECOVER_SPAWN_MS {
                        if !exists(s.ours) {
                            forget(s);
                        }
                        give_up(s, "The title would not bring your story character back right now.");
                    }
                }
            }
        }
    }
}

fn abort_back(s: &mut Swap, msg: &str) {
    let orig = s.original;
    if exists(orig) && player() != Some(orig) {
        hide_orig(s, orig, true, false);
    }
    give_up(s, msg);
}

fn fail(s: &mut Swap, key: u64, msg: &str) {
    unneeded(key);
    s.st = St::Idle;
    publish(s);
    answer(false, false, msg);
}

/// While another ped is played: re-show it for 2 s, keep the story character hidden 25 m below, auto-revert on
/// cutscene/fade/arrest/character-switch/phone/death, and release cleanly if the title took control back.
fn follow(s: &mut Swap, cur: Option<usize>, cur_thread: usize, now: u64) {
    if s.ours == (0, 0) {
        return;
    }
    let me = player();
    if me == Some(s.original) {
        let (orig, restored) = (s.original, s.original_char);
        hide_orig(s, orig, false, true);
        release_ours(s, cur, cur_thread, now);
        forget(s);
        notify_after_switch_back(restored, orig);
        note("released", "the title gave control back to the story character");
        return;
    }
    let Some(me) = me else { return };
    if me != s.ours {
        // External ped replacement (save-load, mission, another mod): unhide orig, release/delete ours, never wedge!
        let orig = s.original;
        hide_orig(s, orig, false, true);
        release_ours(s, cur, cur_thread, now);
        forget(s);
        model_changed(model_of(me));
        note("released", "control moved to another ped externally; cleared swap state");
        return;
    }
    if now < s.show_until && !b(invoke(nat::IS_ENTITY_VISIBLE, &handle_args(me))) {
        ent_bool(nat::SET_ENTITY_VISIBLE, me, true);
    }
    // Live safety auto-reverts (cutscene, fade-out, arrest, character-switch button edge)
    if b(invoke(nat::IS_CUTSCENE_PLAYING, &[])) {
        // the cutscene needs the story character; the person played is kept and played again after it (owner 12-16)
        s.cut_park = true;
        begin_back(s, now, false);
        note("auto_revert", "cutscene started");
        return;
    }
    if b(invoke(nat::IS_SCREEN_FADING_OUT, &[])) {
        // a mission's fade usually leads into a cutscene: the person played is kept for after it as well
        s.cut_park = true;
        begin_back(s, now, false);
        note("auto_revert", "screen fading out");
        return;
    }
    if b(invoke(nat::IS_PLAYER_BEING_ARRESTED, &[player_index(), 1])) {
        begin_back(s, now, false);
        note("auto_revert", "player being arrested");
        return;
    }
    let switch_pressed = SWITCH_INPUTS.iter().any(|&act| b(invoke(nat::IS_CONTROL_PRESSED, &[0, u64::from(act)])));
    // the menu's open combo (LB+Down) presses the switch input too (owner 12-16: reopening Wear gave back the own
    // character): a press counts only if the menu stays shut for SWITCH_CONFIRM_MS after it
    static SWITCH_AT: AtomicU64 = AtomicU64::new(0);
    let menu = crate::preview_copy::WANT.load(Relaxed);
    if switch_edge_step(&mut s.switch_btn_was, switch_pressed) && !menu {
        SWITCH_AT.store(now.max(1), Relaxed);
    }
    let at = SWITCH_AT.load(Relaxed);
    if at != 0 && menu {
        SWITCH_AT.store(0, Relaxed);
    } else if at != 0 && now.saturating_sub(at) >= SWITCH_CONFIRM_MS {
        SWITCH_AT.store(0, Relaxed);
        begin_back(s, now, false);
        note("auto_revert", "character switch input pressed");
        return;
    }
    // Kerosene #41 phone-contacts crash guard with rising-edge latch (P1-4)
    let phone_up = b(invoke(nat::IS_RUNNING_MOBILE_PHONE, &[me.0, me.1, 0]));
    if phone_guard_step(&mut s.phone_acted, phone_up) {
        begin_back(s, now, false);
        note("phone_guard", "switching back to story character while phone is up (Kerosene #41 crash guard)");
        return;
    }
    // Death guard with backoff latch (P1-4)
    let dead = b(invoke(nat::IS_ENTITY_DEAD, &handle_args(me))) || b(invoke(nat::IS_PED_DEAD_OR_DYING, &[me.0, me.1, 1]));
    if death_guard_step(&mut s.dead_since, &mut s.dead_backoff_until, dead, now) {
        begin_back(s, now, true);
        note("dead", "switching back so the death flow does not lock");
        return;
    }
    if now >= s.next_follow && exists(s.original) {
        s.next_follow = now + FOLLOW_MS;
        if let Some(p) = invoke(nat::GET_ENTITY_COORDS, &[me.0, me.1, 0]) {
            let z = f32::from_bits(p[1] as u32) - 25.0;
            let cell = (p[1] & !0xFFFF_FFFF) | u64::from(z.to_bits());
            let o = s.original;
            let _ = invoke(nat::SET_ENTITY_COORDS_NO_OFFSET, &[o.0, o.1, p[0], cell, 1, 1, 0, MINUS_ONE]);
        }
        if b(invoke(nat::IS_ENTITY_VISIBLE, &handle_args(s.original))) {
            let orig = s.original;
            hide_orig(s, orig, true, false);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phone_guard_fires_once_per_open_and_resets_on_close() {
        let mut acted = false;
        assert!(!phone_guard_step(&mut acted, false));
        assert!(phone_guard_step(&mut acted, true), "first tick phone is up triggers");
        assert!(!phone_guard_step(&mut acted, true), "staying up does not infinite-loop");
        assert!(!phone_guard_step(&mut acted, true));
        assert!(!phone_guard_step(&mut acted, false), "lowering phone resets latch");
        assert!(phone_guard_step(&mut acted, true), "next open triggers again");
    }
}
