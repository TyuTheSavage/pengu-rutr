//! Protagonist Swap 2.2 (alpha-2.2 + Villain Wear's `wardrobe = always` patch), built into Villain Wear (owner 12-12:
//! "take everything we need from protag-swap to make our model switching work the way it was intended"). The
//! look hooks, story-cast roster, settings file and lead-state research run unchanged from the mod's source
//! (protag-swap-vw, GPL-3.0-or-later; its LICENSE and credits apply to this module). Left
//! out: the mod's own menu (ui.rs; Villain Wear's model menu writes `protagonist-swap.ini` instead), its key
//! hiding (iat.rs), its winmm exports and DllMain. Its log lines go to villain-wear.log, prefixed "pswap: ".

#![allow(non_snake_case, static_mut_refs, clippy::all)]

pub(crate) mod roster;
pub(crate) mod settings;
pub(crate) mod wears;

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::time::Duration;

/// Data directory where `protagonist-swap.ini` lives.
pub(crate) static DATA_DIR: OnceLock<PathBuf> = OnceLock::new();
/// The hooks went in.
pub static INSTALLED: AtomicBool = AtomicBool::new(false);

/// Goes to the crate's own log (`villain-wear.log`), prefixed.
pub(crate) fn log(line: &str) {
    crate::log(&format!("pswap: {line}"));
}

/// Installs Protagonist Swap hooks synchronously before title threads start, then starts
/// the settings-reload loop thread.
pub fn start(data_dir: PathBuf, game: usize) {
    if DATA_DIR.set(data_dir).is_err() {
        return;
    }
    log(&format!("Protagonist Swap 2.2 (built into Villain Wear) started; game at 0x{game:X}"));
    if let Some(line) = settings::reload() {
        log(&line);
    }
    if wears::code_ready(game) {
        match wears::install(game) {
            Ok(()) => INSTALLED.store(true, Release),
            Err(e) => {
                log(&format!("the hooks were NOT placed, the swap stays off: {e}"));
                return;
            }
        }
    } else {
        log("the title's code did not look as this build has it: the swap stays off");
        return;
    }
    let _ = std::thread::Builder::new()
        .name("pswap-reload".to_owned())
        .spawn(move || {
            while !crate::stopping() {
                if let Some(line) = settings::reload() {
                    log(&line);
                }
                wears::body_give_back(None, true);
                for _ in 0..10 {
                    if crate::stopping() {
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
            }
        });
}
