//! Do not disturb while the menu is open or a card-capture photo session runs (owner 12-11). Pure logic and config:
//! `dnd_logic.rs`. Script thread only (VISE tick); every native runs inside `guard::guarded`; a fault turns the feature
//! off for the session (`phone_fault`). Log lines `phone_*` (probe log and villain-wear.log).
//!
//! What is verified and what is inferred (findings/DB-audit.md, "Do not disturb"):
//! * No native or script flag that blocks or defers incoming calls, texts or notifications was found in VISE 0.4.0
//!   (natives catalog, game_ui, re-deep docs), vi-natives a8b3491, Kerosene 0.10.2, Modmee 0.30.1, Menyoo 4.0.1 or the
//!   VODKA phone_focus mod (which only re-focuses the depth of field during calls). So calls are declined, not blocked.
//! * Reads (no game change): MOBILE::_GET_MOBILE_PHONE_STATE_FOR_PED 0xA0567FFC02A30D36 (Ped -> int; vi-natives
//!   rage.tools exe-behaviour: phone task state or phone component state, else -1), MOBILE::_IS_PED_MOBILE_PHONE_ACTIVE
//!   0x7030AF245D52AA90 (Ped -> BOOL, adjudicated), HUD::_IS_UI_MESSAGE_QUEUE_EMPTY 0x3F6D1CC3BE72B720 (-> BOOL,
//!   exe-ghidra-medium, VISE re-shards hud-ui-camera). Signatures from those docs; values never seen in a live run.
//! * (Removed 12-11: live r18e showed it answers the ringing call.) The decline was MOBILE::_SET_MOBILE_PHONE_STATE_FOR_PED 0xC0E4642E65478112 (Ped, int; vi-natives rage.tools evidence, VISE re-deep pass2 rates the name HIGH:
//!   "state -1 clears"). INFERRED: that -1 puts a ringing phone away and that the story re-tries a missed call later.
//!   UNVERIFIED in the title; `menu_block_calls = off` turns it off.
//! * Texts and notifications: no native that holds them off or defers them is known (HUD::_STOP_ALL_HUD_MESSAGES_OF_TYPE
//!   is rated low and its type numbers are unknown, so it is NOT called: it could drop mission text). Instead the
//!   title's HUD is switched off while the menu is open: HUD::_SET_HUD_ENABLED 0xE51744387071BD00 (`b->`, VISE
//!   natives-verified-1.0.2.1.md: writes the global HUD flag byte at image +0x9E24F68; VISE cookbook uses it with
//!   `true` to restore). The byte is read first: a HUD that was already off is left alone and never switched on by us.
//!   INFERRED: that the flag hides the feed, help text and texts' pop-ups (it is the HUD-wide flag); a notice whose
//!   time runs out while hidden is not shown again (not deferred). Texts stay in the phone's thread list. The queue
//!   is also watched and counted (`phone_notice_seen`). The ring and message sounds are not muted (no native known).

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use crate::dnd_logic as l;
use crate::vise_link::invoke;

const PLAYER_PED_ID: u64 = 0x6471_F11F_F69D_8A77; // as preview_copy.rs
const GET_MOBILE_PHONE_STATE_FOR_PED: u64 = 0xA056_7FFC_02A3_0D36; // (Ped) -> int
const IS_PED_MOBILE_PHONE_ACTIVE: u64 = 0x7030_AF24_5D52_AA90; // (Ped) -> BOOL
const IS_UI_MESSAGE_QUEUE_EMPTY: u64 = 0x3F6D_1CC3_BE72_B720; // () -> BOOL
const SET_HUD_ENABLED: u64 = 0xE517_4438_7071_BD00; // (BOOL)
/// The byte SET_HUD_ENABLED writes (1.0.2.1 image offset; lib.rs only sets the title base for that build).
const HUD_FLAG_RVA: usize = 0x9E2_4F68;
/// Reads at most this often (the phone rings for seconds; no need for every tick).
const POLL_MS: u64 = 250;

static CFG: OnceLock<l::Config> = OnceLock::new();
static DISABLED: AtomicBool = AtomicBool::new(false);

struct St {
    m: l::Dnd,
    last_ms: u64,
    diag_ms: u64,
    /// Ringing / call rejection for this episode (None while do-not-disturb is off), and when the last try's effect is
    /// logged (`phone_reject_effect`).
    rej: Option<l::Reject>,
    effect_at: Option<(u64, l::Try)>,
    /// Conversation ids in the title's list when this episode began (never stopped by us).
    conv_start: Vec<u32>,
}
static ST: Mutex<St> = Mutex::new(St { m: l::Dnd::new(), last_ms: 0, diag_ms: 0, rej: None, effect_at: None, conv_start: Vec::new() });
/// The title's conversation manager (VERIFIED from the title's own lookup 0x142AA6C00 / 0x144C07C40 in
/// game_scarlett_master.exe 1.0.2.1): a pointer at image +0xAB739C0; in it, the conversation count (i32) at +0xB78 and
/// pointers to the conversations from +0xA58 (8 bytes each, 36 slots before the count); in a conversation, its id (the
/// one the AUDIO natives take) at +0x188, its state at +0x19C (8 and 9 = ended) and the owning script thread at +0x1C4.
const CONV_MGR_RVA: usize = 0xAB7_39C0;
const CONV_LIST: usize = 0xA58;
const CONV_COUNT: usize = 0xB78;
const CONV_SLOTS: usize = (CONV_COUNT - CONV_LIST) / 8;
const SET_CONTROL_VALUE_NEXT_FRAME: u64 = 0x045C_4FA1_175D_A798; // (int group, Hash control, float) -> BOOL
const STOP_SCRIPTED_CONVERSATION: u64 = 0xACBA_A145_2862_1104; // (int id, BOOL afterLine, BOOL delay) -> int
const INPUT_CELLPHONE_CANCEL_HASH: u64 = 0x43D3_B373;
const INPUT_CELLPHONE_CANCEL_INDEX: u64 = 375;
/// The diagnostic faulted: it stays off for the session (do-not-disturb itself carries on).
static DIAG_OFF: AtomicBool = AtomicBool::new(false);
/// `phone_diag` once a second.
const DIAG_MS: u64 = 1_000;
/// The seven depth-of-field focus copies VODKA's phone_focus mod watches (tree-vodka-055 larp-loader/src/phone_focus.rs,
/// title image offsets; about 0.7 m with the phone up and ringing, 0.12 at the face). Read only.
const FOCUS_COPIES: [usize; 7] = [0x919_9b00, 0x919_9c00, 0x91a_b950, 0x91a_ba50, 0xa02_cfb4, 0xa94_d8e4, 0xa94_d994];

struct Fault(&'static str, String);

fn call(name: &'static str, hash: u64, args: &[u64]) -> Result<Option<[u64; 4]>, Fault> {
    match crate::guard::guarded(|| invoke(hash, args)) {
        Ok(r) => Ok(r),
        Err(f) => Err(Fault(name, format!("fault {:#x} at {:#x}", f.code, f.address))),
    }
}

fn log(ev: &str, detail: String) {
    crate::log(&format!("{ev}: {detail}"));
    crate::probe_live::emit_ext(ev, &[("detail", detail)]);
}

/// Main thread at load (lib.rs).
pub fn configure(cfg_text: &str) {
    let (cfg, warnings) = l::Config::parse(cfg_text);
    for w in warnings {
        crate::log(&format!("phone_dnd: {w}"));
    }
    crate::log(&format!(
        "phone_dnd: calls {}, notifications {} while the menu is open or a photo session runs (config menu_do_not_disturb / menu_block_calls / menu_block_notifications = on|off, default on)",
        if cfg.calls { "declined (UNVERIFIED)" } else { "off" },
        if cfg.notices { "watched (no hold-off native known)" } else { "off" }
    ));
    let _ = CFG.set(cfg);
}

/// Script thread (VISE tick). `menu_open`: the studio is showing.
pub fn tick(menu_open: bool) {
    let Some(cfg) = CFG.get().copied() else { return };
    if DISABLED.load(Relaxed) {
        return;
    }
    let Ok(mut st) = ST.try_lock() else { return };
    let active = l::wanted(cfg, menu_open, crate::world_freeze::SESSION.load(Relaxed));
    let now = crate::preview_copy::now_ms();
    if active && st.m.on() && now.saturating_sub(st.last_ms) < POLL_MS {
        return;
    }
    st.last_ms = now;
    let r = (|| -> Result<(), Fault> {
        let mut o = l::Obs::default();
        let mut me = None;
        if active {
            if let Some(p) = call("PLAYER_PED_ID", PLAYER_PED_ID, &[])?.map(|r| (r[0], r[1])).filter(|h| (h.0 | h.1) != 0) {
                me = Some(p);
                o.phone_state = call("_GET_MOBILE_PHONE_STATE_FOR_PED", GET_MOBILE_PHONE_STATE_FOR_PED, &[p.0, p.1])?.map(|r| r[0] as u32 as i32);
                o.phone_active = call("_IS_PED_MOBILE_PHONE_ACTIVE", IS_PED_MOBILE_PHONE_ACTIVE, &[p.0, p.1])?.map(|r| r[0] as u8 != 0);
            }
            if cfg.notices {
                let base = crate::preview_copy::base();
                o.hud_enabled = (base != 0).then(|| crate::mem::u8(base + HUD_FLAG_RVA)).flatten().filter(|b| *b <= 1).map(|b| b != 0);
                o.queue_empty = call("_IS_UI_MESSAGE_QUEUE_EMPTY", IS_UI_MESSAGE_QUEUE_EMPTY, &[])?.map(|r| r[0] as u8 != 0);
            }
        }
        // ringing (focus copies at ~0.7) and calls (a conversation): rejected while do-not-disturb holds calls
        if active && cfg.calls {
            let (focus, conv) = ring_reads()?;
            if st.rej.is_none() {
                st.conv_start = conv_list().unwrap_or_default().iter().map(|e| e.0).collect();
                st.rej = Some(l::Reject::begin(focus, conv));
                log("phone_reject_armed", format!("focus={} conv={}", focus.map_or("?".into(), |f| format!("{f:.2}")), conv.map_or("?", |c| if c { "1" } else { "0" })));
            }
            if let Some((at, t)) = st.effect_at {
                if now >= at {
                    st.effect_at = None;
                    log("phone_reject_effect", format!("after {t:?}: focus={} conv={}", focus.map_or("?".into(), |f| format!("{f:.2}")), conv.map_or("?", |c| if c { "1" } else { "0" })));
                }
            }
            let (t, lines) = st.rej.as_mut().unwrap().step(focus, conv, now);
            for (ev, d) in lines {
                log(ev, d);
            }
            if let Some(t) = t {
                let ret = match t {
                    l::Try::CancelByHash | l::Try::CancelByIndex => {
                        let c = if t == l::Try::CancelByHash { INPUT_CELLPHONE_CANCEL_HASH } else { INPUT_CELLPHONE_CANCEL_INDEX };
                        call("SET_CONTROL_VALUE_NEXT_FRAME", SET_CONTROL_VALUE_NEXT_FRAME, &[0, c, u64::from(1.0f32.to_bits())])?
                    }
                    l::Try::StopConv(id) => call("STOP_SCRIPTED_CONVERSATION", STOP_SCRIPTED_CONVERSATION, &[id as i64 as u64, 0, 0])?,
                    l::Try::StopListed => {
                        let list = conv_list();
                        let ids = l::new_conversations(&st.conv_start, list.as_deref().unwrap_or(&[]));
                        let mut said = Vec::new();
                        let mut last = None;
                        for id in &ids {
                            let r = call("STOP_SCRIPTED_CONVERSATION", STOP_SCRIPTED_CONVERSATION, &[u64::from(*id), 0, 0])?;
                            said.push(format!("{id}:{}", r.map_or("refused".into(), |r| format!("{:#x}", r[0] as u32))));
                            last = r;
                        }
                        log("phone_reject_listed", format!("list={} start={:?} stopped=[{}]", conv_text(list.as_deref()), st.conv_start, said.join(",")));
                        last
                    }
                    l::Try::PadCancel => {
                        crate::input::hooks::inject_cancel(l::PAD_CANCEL_MS);
                        Some([1, 0, 0, 0])
                    }
                };
                log("phone_reject_try", format!("{t:?} ret={}", ret.map_or("refused".into(), |r| format!("{:#x}", r[0] as u32))));
                st.effect_at = Some((now + 500, t));
            }
        } else if st.rej.is_some() {
            st.rej = None;
            st.effect_at = None;
        }
        if active && cfg.diag && !DIAG_OFF.load(Relaxed) && now.saturating_sub(st.diag_ms) >= DIAG_MS {
            st.diag_ms = now;
            if let Err(f) = diag(me, o) {
                DIAG_OFF.store(true, Relaxed);
                log("phone_diag_fault", format!("{}: {}; diagnostic off for this session", f.0, f.1));
            }
        }
        for a in st.m.tick(cfg, active, o, now) {
            match a {
                l::Act::Log(ev, d) => log(ev, d),
                l::Act::HudOff | l::Act::HudOn => {
                    let on = a == l::Act::HudOn;
                    if call("_SET_HUD_ENABLED", SET_HUD_ENABLED, &[on as u64])?.is_none() {
                        log("phone_hud_refused", format!("SET_HUD_ENABLED({on}) refused by VISE"));
                    }
                }
                l::Act::Decline => {
                    // NOT _SET_MOBILE_PHONE_STATE_FOR_PED(-1) any more: live r18e 07:25:21 and 07:25:24, each time it
                    // was set while the phone rang (state 15 / 4) the phone went to state 5 next (the call answered;
                    // owner: "it answered my phone"). The ring is rejected the same way as a call instead: the title's
                    // cancel inputs held, and the conversations that came after do-not-disturb began stopped.
                    let _ = me;
                    crate::input::hooks::inject_cancel(l::PAD_CANCEL_MS);
                    let list = conv_list();
                    let ids = l::new_conversations(&st.conv_start, list.as_deref().unwrap_or(&[]));
                    let mut said = Vec::new();
                    for id in &ids {
                        let r = call("STOP_SCRIPTED_CONVERSATION", STOP_SCRIPTED_CONVERSATION, &[u64::from(*id), 0, 0])?;
                        said.push(format!("{id}:{}", r.map_or("refused".into(), |r| format!("{:#x}", r[0] as u32))));
                    }
                    log("phone_decline_try", format!("pad_cancel=150ms stopped=[{}] list={}", said.join(","), conv_text(list.as_deref())));
                }
            }
        }
        Ok(())
    })();
    if let Err(f) = r {
        DISABLED.store(true, Relaxed);
        // a HUD we switched off goes back on (its own call is guarded too; a second fault only leaves it off)
        let hud = if st.m.hud_ours() {
            match call("_SET_HUD_ENABLED", SET_HUD_ENABLED, &[1]) {
                Ok(Some(_)) => ", HUD back on",
                _ => ", HUD NOT put back on",
            }
        } else {
            ""
        };
        log("phone_fault", format!("{}: {}; do-not-disturb off for this session{hud}", f.0, f.1));
    }
}

/// Read-only: every candidate value for "a call is ringing" in one `phone_diag` line (r18c 12-11: the phone state and
/// phone-active reads did not change through a live call). Natives by VISE name (`resolve`) where VISE knows them,
/// signatures from vi-natives a8b3491; `?` = not offered or refused. No game state is changed.
fn diag(me: Option<(u64, u64)>, o: l::Obs) -> Result<(), Fault> {
    let named = |name: &'static str, args: &[u64]| -> Result<Option<u64>, Fault> {
        match crate::vise_link::resolve(name) {
            Some(h) => Ok(call(name, h, args)?.map(|r| r[0])),
            None => Ok(None),
        }
    };
    let b = |v: Option<u64>| v.map(|x| if x as u8 != 0 { "1".to_string() } else { "0".to_string() });
    let i = |v: Option<u64>| v.map(|x| (x as u32 as i32).to_string());
    let mut vals: Vec<(&str, Option<String>)> = vec![
        ("state", o.phone_state.map(|v| v.to_string())),
        ("active", o.phone_active.map(|v| if v { "1".into() } else { "0".into() })),
        ("queue_empty", o.queue_empty.map(|v| if v { "1".into() } else { "0".into() })),
    ];
    if let Some(p) = me {
        vals.push(("phone_task", b(named("PED::IS_PED_RUNNING_MOBILE_PHONE_TASK", &[p.0, p.1, 0])?)));
        vals.push(("phone_mode", i(named("MOBILE::_GET_PLAYER_MOBILE_PHONE_MODE", &[p.0, p.1])?)));
        vals.push(("can_use_phone", b(named("MOBILE::_CAN_PED_USE_MOBILE_PHONE", &[p.0, p.1])?)));
        vals.push(("ped_in_conv", b(named("AUDIO::_IS_PED_IN_ANY_CONVERSATION", &[p.0, p.1, 0])?)));
    }
    vals.push(("conv_ongoing", b(named("AUDIO::_IS_ANY_SCRIPTED_CONVERSATION_ONGOING", &[0])?)));
    vals.push(("conv_playing", b(named("AUDIO::_IS_ANY_SCRIPTED_CONVERSATION_PLAYING", &[0])?)));
    vals.push(("conv_paused", b(named("AUDIO::_IS_ANY_SCRIPTED_CONVERSATION_PAUSED", &[0])?)));
    vals.push(("conv_stopping", b(named("AUDIO::_IS_ANY_SCRIPTED_CONVERSATION_STOPPING", &[0])?)));
    vals.push(("speech_or_conv", b(named("AUDIO::_IS_ANY_SPEECH_OR_CONVERSATION_PLAYING", &[0])?)));
    let base = crate::preview_copy::base();
    let hud = (base != 0).then(|| crate::mem::u8(base + HUD_FLAG_RVA)).flatten();
    vals.push(("hud_byte", hud.map(|v| v.to_string())));
    vals.push(("convs", Some(conv_text(conv_list().as_deref()))));
    let focus: Vec<String> = FOCUS_COPIES
        .iter()
        .map(|&at| {
            let mut f = [0u8; 4];
            if base != 0 && crate::mem::bytes(base + at, &mut f) { format!("{:.2}", f32::from_le_bytes(f)) } else { "?".into() }
        })
        .collect();
    vals.push(("focus", Some(focus.join(","))));
    crate::probe_live::emit_ext("phone_diag", &[("detail", l::diag_line(&vals))]);
    Ok(())
}

/// The focus copies' median and whether any scripted conversation is ongoing (the two values that moved in r18d).
fn ring_reads() -> Result<(Option<f32>, Option<bool>), Fault> {
    let base = crate::preview_copy::base();
    let vals: Vec<f32> = if base == 0 {
        Vec::new()
    } else {
        FOCUS_COPIES
            .iter()
            .filter_map(|&at| {
                let mut f = [0u8; 4];
                crate::mem::bytes(base + at, &mut f).then(|| f32::from_le_bytes(f))
            })
            .collect()
    };
    let conv = match crate::vise_link::resolve("AUDIO::_IS_ANY_SCRIPTED_CONVERSATION_ONGOING") {
        Some(h) => call("_IS_ANY_SCRIPTED_CONVERSATION_ONGOING", h, &[0])?.map(|r| r[0] as u8 != 0),
        None => None,
    };
    Ok((l::focus_median(&vals), conv))
}

/// The title's conversation list (read only; None when unreadable). Bounded by the slots before the count field.
fn conv_list() -> Option<Vec<l::ConvEntry>> {
    let base = crate::preview_copy::base();
    if base == 0 {
        return None;
    }
    let rd64 = |a: usize| {
        let mut b = [0u8; 8];
        crate::mem::bytes(a, &mut b).then(|| u64::from_le_bytes(b) as usize)
    };
    let rd32 = |a: usize| {
        let mut b = [0u8; 4];
        crate::mem::bytes(a, &mut b).then(|| u32::from_le_bytes(b))
    };
    let mgr = rd64(base + CONV_MGR_RVA).filter(|p| *p >= 0x10000)?;
    let n = rd32(mgr + CONV_COUNT)? as i32;
    if !(0..=CONV_SLOTS as i32).contains(&n) {
        return None;
    }
    let mut out = Vec::new();
    for i in 0..n as usize {
        let Some(c) = rd64(mgr + CONV_LIST + 8 * i).filter(|p| *p >= 0x10000) else { continue };
        if let (Some(id), Some(st), Some(owner)) = (rd32(c + 0x188), rd32(c + 0x19C), rd32(c + 0x1C4)) {
            out.push((id, st, owner));
        }
    }
    Some(out)
}

/// `id:state:owner,...` for the log; `?` unreadable, `-` empty.
fn conv_text(list: Option<&[l::ConvEntry]>) -> String {
    match list {
        None => "?".into(),
        Some([]) => "-".into(),
        Some(v) => v.iter().map(|(i, s, o)| format!("{i}:{s}:{o:x}")).collect::<Vec<_>>().join(","),
    }
}
