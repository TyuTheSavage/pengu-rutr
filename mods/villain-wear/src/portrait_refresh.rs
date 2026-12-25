//! Live character-switch wheel portrait refresh, title side.
//!
//! Adapted from `iMex6K/ExtendedShops` v1.1.2 (`src/styles/portrait_refresh.cpp`, GPL-3.0).
//! Runs on Villain Wear's script thread (`vise_link::FEATURES`), watches the player's and
//! switch partner's worn kits, and invokes `STREAMING::_STREAMING_PRESET_REQUEST(0xE5D3FEB6)` ->
//! `_STREAMING_PRESET_ARE_ASSETS_READY()` -> `_STREAMING_PRESET_RENDER_CHARACTER(...)` via
//! `vise_link::invoke` once a changed look stabilizes for 2 s.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Mutex, OnceLock};

use crate::live::ProcMem;
use crate::portrait_refresh_logic::{
    self as prl, PortraitMachine, RenderLog, SlotSample, StepAction, PORTRAIT_PRESET,
};
use crate::preview_copy::{base, now_ms, rd};
use crate::probe_logic as pl;
use crate::vise_link;

const NAT_PLAYER_PED_ID: u64 = 0x6471_F11F_F69D_8A77;
const NAT_PLAYER_INDEX: u64 = 0x26A8_372B_B81C_7A4F;
const NAT_PLAYER_CHARACTER: u64 = 0x6BB6_83FC_651C_CE47;
const NAT_PARTNER_ACTIVE: u64 = 0x1182_6210_DD98_00F0;
const NAT_PARTNER_PED: u64 = 0xDA47_D31E_9BE2_9968;
const NAT_PARTNER_CHARACTER: u64 = 0xD619_914E_19AA_62DD;
const NAT_LOADING_SCREEN: u64 = 0x6F9A_64F3_8E2B_40A7;
const NAT_PERSCHAR_NAME: u64 = 0x4565_1669_594B_90BA;
const NAT_PRESET_REQUEST: u64 = 0x50A8_8363_10CB_8585;
const NAT_PRESET_READY: u64 = 0xD63B_4184_9A13_96D8;
const NAT_PRESET_RENDER: u64 = 0x07F7_AC55_3636_FE1F;

const RVA_PED_POOL: usize = 0x0AB5_7D08;
const JASON_MODEL: u64 = 0xFBF1_DAE4_1545_B75D;
const LUCIA_MODEL: u64 = 0x6B13_B6B4_3F95_9856;

static ON: AtomicBool = AtomicBool::new(true);
static LAST_MS: AtomicU64 = AtomicU64::new(0);
static MACHINE: OnceLock<Mutex<PortraitMachine>> = OnceLock::new();

fn machine() -> &'static Mutex<PortraitMachine> {
    MACHINE.get_or_init(|| Mutex::new(PortraitMachine::default()))
}

pub fn configure(cfg_text: &str) {
    let (on, warn) = prl::parse_config(cfg_text);
    ON.store(on, Relaxed);
    if let Some(w) = warn {
        crate::log(&format!("portrait_refresh: {w}"));
    }
    crate::log(&format!("portrait_refresh: {}", if on { "on" } else { "off" }));
}

pub fn on_save_load() {
    LAST_MS.store(0, Relaxed);
    if let Ok(mut m) = machine().try_lock() {
        m.reset();
    }
}

fn ped_look_hash(b: usize, ped_ptr: usize) -> u64 {
    if b == 0 || ped_ptr < 0x1_0000 {
        return 0;
    }
    let pr = pl::read_ped(&ProcMem, b, ped_ptr);
    let Some(meta) = pr.meta else { return 0 };
    let Ok((worn, _)) = pl::read_worn(&ProcMem, meta) else { return 0 };
    let kits: Vec<u32> = worn.iter().map(|w| w.item).filter(|&i| i != 0).collect();
    prl::look_hash(&kits)
}

/// Finds the other protagonist (Jason/Lucia) in the ped pool, excluding `player_ped`.
fn find_partner_ped_ptr(b: usize, player_ped: usize) -> (usize, u64) {
    let Some(pool) = rd(b + RVA_PED_POOL) else { return (0, 0) };
    crate::preview_copy::find_in_pool(pool, player_ped, &[JASON_MODEL, LUCIA_MODEL]).unwrap_or_default()
}

struct PedInfo {
    handle: [u64; 2],
    character: u32,
    ped_ptr: usize,
}

fn ped_of(b: usize, slot: usize) -> Option<PedInfo> {
    let player_ptr = rd(b + pl::PLAYER_PED_PTR).unwrap_or(0);
    if slot == 0 {
        let ped = vise_link::invoke(NAT_PLAYER_PED_ID, &[])?;
        let idx = vise_link::invoke(NAT_PLAYER_INDEX, &[])?;
        let ch = vise_link::invoke(NAT_PLAYER_CHARACTER, &[idx[0]])?[0] as u32;
        if (ped[0] == 0 && ped[1] == 0) || ch == 0 {
            return None;
        }
        return Some(PedInfo { handle: [ped[0], ped[1]], character: ch, ped_ptr: player_ptr });
    }
    let active = vise_link::invoke(NAT_PARTNER_ACTIVE, &[]).is_some_and(|r| (r[0] & 0xFF) != 0);
    let (partner_ptr, partner_model) = find_partner_ped_ptr(b, player_ptr);
    if active {
        let ped = vise_link::invoke(NAT_PARTNER_PED, &[])?;
        let ch = vise_link::invoke(NAT_PARTNER_CHARACTER, &[])?[0] as u32;
        if (ped[0] == 0 && ped[1] == 0) || ch == 0 {
            return None;
        }
        return Some(PedInfo { handle: [ped[0], ped[1]], character: ch, ped_ptr: partner_ptr });
    }
    // Companion protagonist standing nearby without active switch partner: use partner ped handle if valid.
    if partner_ptr != 0 {
        let ch = prl::character_from_model_lo(partner_model as u32);
        if ch != 0 {
            if let Some(ped) = vise_link::invoke(NAT_PARTNER_PED, &[]) {
                if ped[0] != 0 || ped[1] != 0 {
                    return Some(PedInfo { handle: [ped[0], ped[1]], character: ch, ped_ptr: partner_ptr });
                }
            }
        }
    }
    None
}

pub fn tick() {
    if !ON.load(Relaxed) || !vise_link::attached() {
        return;
    }
    let b = base();
    if b == 0 || vise_link::save_loading(b) {
        return;
    }
    let now = now_ms();
    let prev = LAST_MS.swap(now, Relaxed);
    let dt_ms = if prev == 0 { 0 } else { now.saturating_sub(prev).min(1_000) };
    if dt_ms == 0 {
        return;
    }

    let Ok(mut m) = machine().try_lock() else { return };
    match m.advance(dt_ms) {
        Some(StepAction::None) => return,
        Some(StepAction::PollReady { timed_out }) => {
            let ready = vise_link::invoke(NAT_PRESET_READY, &[]).is_some_and(|r| (r[0] & 0xFF) != 0);
            if !ready && !timed_out {
                return;
            }
            for slot in 0..2 {
                let want_ch = m.pending.character[slot];
                if want_ch == 0 {
                    continue;
                }
                let Some(info) = ped_of(b, slot) else { continue };
                if info.character != want_ch {
                    continue;
                }
                let name = vise_link::invoke(NAT_PERSCHAR_NAME, &[u64::from(want_ch)])
                    .map(|r| r[0] as u32)
                    .unwrap_or(0);
                if name == 0 {
                    continue;
                }
                let res = vise_link::invoke(
                    NAT_PRESET_RENDER,
                    &[u64::from(name), info.handle[0], info.handle[1], 0],
                )
                .map(|r| r[0])
                .unwrap_or(0);
                match m.note_render_result(slot, res) {
                    RenderLog::Drawn { character, result, .. } => {
                        crate::log(&format!(
                            "portrait_refresh: wheel portrait of {character:08x} (name {name:08x}) redrawn -> {result:#x}"
                        ));
                    }
                    RenderLog::FirstRefusal { character, result, .. } => {
                        crate::log(&format!(
                            "portrait_refresh: wheel portrait of {character:08x} (name {name:08x}) refused (-> {result:#x}), retrying"
                        ));
                    }
                    RenderLog::GaveUp { character, tries, .. } => {
                        crate::log(&format!(
                            "portrait_refresh: wheel portrait of {character:08x} (name {name:08x}) refused {tries}x; waiting for next look change"
                        ));
                    }
                    RenderLog::QuietRefusal => {}
                }
            }
            m.finish_pending();
            return;
        }
        Some(StepAction::RequestPreset) => unreachable!(),
        None => {}
    }

    let loading = vise_link::invoke(NAT_LOADING_SCREEN, &[]).is_some_and(|r| (r[0] & 0xFF) != 0);
    // Pause stability countdown while Villain Wear menu is open or a cutscene is active.
    let paused = crate::preview_copy::WANT.load(Relaxed) || vise_link::cutscene_playing();

    let mut samples = [SlotSample { character: 0, look: 0 }; 2];
    if !loading && !paused {
        for slot in 0..2 {
            if let Some(info) = ped_of(b, slot) {
                let look = ped_look_hash(b, info.ped_ptr);
                samples[slot] = SlotSample { character: info.character, look };
            }
        }
    }

    if m.evaluate(loading, paused, samples) == StepAction::RequestPreset {
        let _ = vise_link::invoke(NAT_PRESET_REQUEST, &[u64::from(PORTRAIT_PRESET)]);
    }
}
