//! Shop camera logger (findings/DF-shop-cameras.md s7). Read-only: no hook of its own, no write, no title call except
//! the entity reads the section camera already makes. With `shop_cam_log = on` it writes, four times a second, one
//! `ev=shop_cam` line to the probe log: the title's final camera (world position, forward, up, fov, near, far, read from
//! the same block the section camera's hook uses), the player's position and heading, the camera in the player's frame
//! (right, forward, up), and the world position of the main bones. The marker key logs `ev=shop_cam_mark n=<count>`
//! with the same data, so the owner can mark "this is the nail view".
//!
//! Runs on the script thread (VISE tick). Every read is fault-guarded; a fault, or the natives refusing, turns it off.
//! A shop menu UI cannot be detected from here, so each line carries the camera's distance to the player: a shop
//! camera sits well away from the gameplay camera's usual 2 to 4 m orbit, and the marks say which view is which.

use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, Ordering::*};
use std::sync::Mutex;

use crate::preview_copy::{player, H};
use crate::shop_cam_logic as l;
use crate::vise_link::invoke;

const GET_PED_BONE_INDEX: u64 = 0x41A551CEC0BD72F7;
const GET_WORLD_POSITION_OF_ENTITY_BONE: u64 = 0xCB97E35A7D305AF1;
const GET_ENTITY_COORDS: u64 = 0x6C660BB25792A0F9;
const GET_ENTITY_HEADING: u64 = 0x91D0AAF83DCF226A;
const GET_ENTITY_MODEL: u64 = 0x6DEF_2C9A_2589_560C;
const GET_PED_NEARBY_PEDS: u64 = 0x8173_B594_DC07_0A03;
const EVERY_MS: u64 = 250;

static ON: AtomicBool = AtomicBool::new(false);
static KEY: AtomicU16 = AtomicU16::new(0);
static MARKS: AtomicU32 = AtomicU32::new(0);
static STATE: Mutex<(u64, l::Edge)> = Mutex::new((0, l::Edge::new()));

/// Whether the logger is wanted (the probe log's writer must start for it).
pub fn on() -> bool {
    ON.load(Relaxed)
}

/// Main thread at load (from probe_live::configure, before its early return).
pub fn configure(cfg_text: &str) {
    let (cfg, warns) = l::parse_config(cfg_text);
    for w in warns {
        crate::log(&format!("shop_cam_log: {w}"));
    }
    ON.store(cfg.on, Relaxed);
    KEY.store(cfg.key, Relaxed);
    if cfg.on {
        crate::log(&format!("shop_cam_log: ON (read-only), 4 Hz ev=shop_cam lines; marker key vk 0x{:02x} {}", cfg.key, if cfg.key == 0 { "(none)" } else { "(ev=shop_cam_mark)" }));
    }
}

pub(crate) fn v3(r: &[u64]) -> [f32; 3] {
    [f32::from_bits(r[0] as u32), f32::from_bits((r[0] >> 32) as u32), f32::from_bits(r[1] as u32)]
}

pub(crate) fn bone(h: H, id: u32, near: [f32; 3]) -> Option<[f32; 3]> {
    let i = invoke(GET_PED_BONE_INDEX, &[h.0, h.1, u64::from(id)])?[0] as u32 as i32;
    if i < 0 {
        return None;
    }
    let p = v3(&invoke(GET_WORLD_POSITION_OF_ENTITY_BONE, &[h.0, h.1, i as u32 as u64])?);
    (p.iter().all(|v| v.is_finite()) && l::dist(p, near) < 2.5).then_some(p)
}

fn off(why: &str) {
    ON.store(false, Relaxed);
    crate::probe_live::emit_ext("shop_cam_off", &[("why", why.to_string())]);
    crate::log(&format!("shop_cam_log: turned off ({why})"));
}

/// VISE tick (script thread).
pub fn tick() {
    if !ON.load(Relaxed) || !crate::vise_link::attached() {
        return;
    }
    let base = crate::preview_copy::base();
    if base == 0 {
        return;
    }
    let now = crate::preview_copy::now_ms();
    let key = KEY.load(Relaxed);
    let mark = key != 0 && crate::input::hooks::real_key_down(key);
    let (due, marked) = {
        let Ok(mut s) = STATE.try_lock() else { return };
        let marked = s.1.pressed(mark);
        let due = now.saturating_sub(s.0) >= EVERY_MS;
        if due {
            s.0 = now;
        }
        (due, marked)
    };
    if !due && !marked {
        return;
    }
    let r = crate::guard::guarded(|| line(base));
    match r {
        Err(_) => off("fault while reading"),
        Ok(None) => {} // nothing to read this tick (no player yet, camera block unreadable)
        Ok(Some(kv)) => {
            if marked {
                let n = MARKS.fetch_add(1, Relaxed) + 1;
                let mut mk = vec![("n", n.to_string())];
                mk.extend(kv.iter().cloned());
                crate::probe_live::emit_ext("shop_cam_mark", &mk);
            } else {
                crate::probe_live::emit_ext("shop_cam", &kv);
            }
        }
    }
}

fn line(base: usize) -> Option<Vec<(&'static str, String)>> {
    let mut raw = [0u8; 0x80];
    if !crate::mem::bytes(base + crate::probe_logic::CAM_FINAL, &mut raw) {
        return None;
    }
    let f: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let cam = l::world_cam(&f)?;
    let me = player()?;
    let (h, who) = match twin(me) {
        Some(t) => (t, "twin"),
        None => (me, "player"),
    };
    let at = v3(&invoke(GET_ENTITY_COORDS, &[h.0, h.1, 0])?);
    let heading = f32::from_bits(invoke(GET_ENTITY_HEADING, &[h.0, h.1])?[0] as u32);
    if !at.iter().all(|v| v.is_finite()) || !heading.is_finite() {
        return None;
    }
    let mut kv: Vec<(&'static str, String)> = vec![
        ("subject", who.to_string()),
        ("cam_pos", l::v3_text(cam.pos)),
        ("cam_fwd", l::v3_text(cam.fwd)),
        ("cam_up", l::v3_text(cam.up)),
        ("fov", format!("{:.2}", cam.fov)),
        ("near", format!("{:.3}", cam.near)),
        ("far", format!("{:.1}", cam.far)),
        ("ped_pos", l::v3_text(at)),
        ("ped_heading_rad", format!("{heading:.4}")),
        ("cam_dist_m", format!("{:.2}", l::dist(cam.pos, at))),
        ("cam_in_ped_frame", l::v3_text(l::to_ped_frame(cam.pos, at, heading))),
    ];
    for name in l::BONES {
        kv.push((name, l::opt_v3_text(bone(h, l::joaat(name), at))));
    }
    Some(kv)
}

/// The shop's stand-in for the player: the nearest other ped of the player's model within 12 m (owner 12-12: the tattoo
/// parlor seats a ped of its own; probe scene_twin saw it 5.5 m from the player the whole visit). Not our preview copy.
fn twin(me: H) -> Option<H> {
    let model = invoke(GET_ENTITY_MODEL, &[me.0, me.1])?[0];
    let mine = v3(&invoke(GET_ENTITY_COORDS, &[me.0, me.1, 0])?);
    let ours = crate::preview_copy::own_peds_checked()?;
    let mut buf = [0u64; 8];
    invoke(GET_PED_NEARBY_PEDS, &[me.0, me.1, buf.as_mut_ptr() as u64, 0xFFFF_FFFF])?;
    // SAFETY: our own buffer; the title wrote its first cell behind the compiler's back
    let arr = unsafe { std::ptr::read_volatile(buf.as_ptr()) } as usize;
    if arr < 0x10000 {
        return None;
    }
    let count = crate::mem::u64(arr + 0x10).filter(|c| *c <= 512)? as usize;
    let mut best: Option<(f32, H)> = None;
    for i in 0..count.min(64) {
        let (Some(a), Some(b)) = (crate::mem::u64(arr + 0x28 + i * 16), crate::mem::u64(arr + 0x30 + i * 16)) else { break };
        let h: H = (a, b);
        if (a | b) == 0 || h == me || ours.contains(&h) || invoke(GET_ENTITY_MODEL, &[a, b])?[0] != model {
            continue;
        }
        let d = l::dist(v3(&invoke(GET_ENTITY_COORDS, &[a, b, 0])?), mine);
        if d < 12.0 && best.is_none_or(|(bd, _)| d < bd) {
            best = Some((d, h));
        }
    }
    best.map(|(_, h)| h)
}
