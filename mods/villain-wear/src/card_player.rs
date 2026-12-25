//! Nail cards retaken on the player in the nail salon (`card_capture_target = player`, owner 12-17): the title side.
//! Pure logic and tests: `card_player_logic`. The capture driver (card_capture.rs) is the same as for every card; here
//! are only the pieces that differ: the salon camera check (script thread, `tick`), the player's worn list and the
//! look put on the player (UI thread, `PlayerSide`). Our camera never writes (`section_cam::GAME_CAMERA`).
//! UNVERIFIED in the title: that the final camera block shows the salon camera as in the 12-11 session (fov 14, about
//! 0.43 m from the left hand), and the whole dress path on the player (player_wear, as the menu's Wear).

use std::sync::atomic::{AtomicBool, Ordering::*};
use std::sync::Mutex;

use crate::card_player_logic as l;
use crate::preview_copy::player;

static TARGET: AtomicBool = AtomicBool::new(false);
static CAM: AtomicBool = AtomicBool::new(false);
static GATE: Mutex<(u64, l::CamGate)> = Mutex::new((0, l::CamGate::new()));
const EVERY_MS: u64 = 250;
const GET_ENTITY_COORDS: u64 = 0x6C660BB25792A0F9;

/// Main thread at load: `card_capture_target = player` was configured.
pub fn set_target(on: bool) {
    TARGET.store(on, Relaxed);
    crate::section_cam::GAME_CAMERA.store(on, Relaxed);
}

/// The salon nail camera is on now (read by the capture driver's gate).
pub fn camera_on() -> bool {
    CAM.load(Relaxed)
}

/// VISE tick (script thread): the salon camera check, four times a second.
pub fn tick() {
    if !TARGET.load(Relaxed) || !crate::vise_link::attached() {
        return;
    }
    let base = crate::preview_copy::base();
    let now = crate::preview_copy::now_ms();
    if base == 0 {
        return;
    }
    let Ok(mut g) = GATE.try_lock() else { return };
    if now.saturating_sub(g.0) < EVERY_MS {
        return;
    }
    g.0 = now;
    let matched = crate::guard::guarded(|| read(base)).ok().flatten().unwrap_or(false);
    let on = g.1.step(now, matched);
    if CAM.swap(on, Relaxed) != on {
        crate::log(&format!("card_player: salon nail camera {}", if on { "active, nail cards run" } else { "not active, nail cards paused" }));
    }
}

fn read(base: usize) -> Option<bool> {
    let mut raw = [0u8; 0x80];
    if !crate::mem::bytes(base + crate::probe_logic::CAM_FINAL, &mut raw) {
        return None;
    }
    let f: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let cam = crate::shop_cam_logic::world_cam(&f)?;
    let me = player()?;
    let at = crate::shop_cam_log::v3(&crate::vise_link::invoke(GET_ENTITY_COORDS, &[me.0, me.1, 0])?);
    let hand = crate::shop_cam_log::bone(me, crate::shop_cam_logic::joaat("skel_l_hand"), at);
    Some(l::nail_cam_matches(cam.fov, cam.pos, hand))
}

/// UI thread: the player's dress state and the pause log, kept beside the driver.
#[derive(Default)]
pub struct PlayerSide {
    dress: l::PlayerDress,
    worn: Option<Vec<u32>>,
    worn_at: u64,
}

fn is_nail(id: u32) -> bool {
    crate::card_capture::category_of(id).is_some_and(|c| l::is_nail_category(&c))
}

fn read_worn() -> Option<Vec<u32>> {
    use crate::probe_logic as pl;
    let b = crate::preview_copy::base();
    if b == 0 {
        return None;
    }
    let meta = pl::read_player(&crate::live::ProcMem, b).meta?;
    pl::read_worn(&crate::live::ProcMem, meta).ok().map(|(w, _)| pl::items_of(&w))
}

impl PlayerSide {
    pub fn pick(&mut self, item: u32) {
        self.dress.pick(item);
    }

    pub fn restore(&mut self) {
        self.dress.restore();
    }

    /// One tick: the worn list (read every 100 ms), the dress step and what it asks. Returns the driver's view of the
    /// player's dress and an item given up.
    pub fn step(&mut self, now: u64) -> (l::DressView, Option<u32>) {
        if now.saturating_sub(self.worn_at) >= 100 || self.worn.is_none() {
            self.worn_at = now;
            self.worn = read_worn();
        }
        let out = self.dress.step(now, crate::player_wear::busy(), self.worn.as_deref(), &is_nail);
        if let Some(look) = out.request {
            crate::player_wear::apply_card(look);
        }
        (out.view, out.failed)
    }
}
