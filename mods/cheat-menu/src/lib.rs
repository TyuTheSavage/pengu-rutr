//! PengVIn Cheat Menu native Linux mod (ABI v1.1).
//!
//! Standalone port of the F11 in-title cheat menu: world clock/weather/teleports/vehicles,
//! player wallet/save/god mode/noclip/Stats HUD/wanted/repair/heal, session world holds,
//! gamepad `D-pad Down + Y` chord navigation, and PengVIn-styled cached overlay card.

mod character;
mod font;
mod hold;
mod movement;
mod natives;
mod noclip;
mod pad;
mod paint;
mod render;
mod runtime;
mod state;
mod teleport;
mod theme;
mod training;
use pengvin_mod::vehicles;
mod wallet;
mod weather;

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use pengvin_mod::input::Pad;
use pengvin_mod::overlay::Overlay;
use pengvin_mod::{Host, LogLevel, NativeMod, Utf8, declare_mod};

use crate::pad::{MenuPoll, ModMenuPadFilter};
use crate::render::OverlayRenderer;
use crate::runtime::Runtime;
use crate::state::{HostSideEffects, MenuState, NoclipShared};

struct CheatMenuMod {
    host: Host,
    noclip: Arc<NoclipShared>,
    menu: Mutex<MenuState>,
    pad_filter: Mutex<ModMenuPadFilter>,
    runtime: Mutex<Runtime>,
    renderer: Mutex<OverlayRenderer>,
    story_saves: Arc<AtomicU64>,
    spawn_results: Arc<Mutex<VecDeque<String>>>,
    presents: Arc<AtomicU64>,
    tick_frame: Arc<AtomicU32>,
    stop: Arc<AtomicBool>,
    noclip_thread: Mutex<Option<JoinHandle<()>>>,
    event_handles: Mutex<Vec<u64>>,
}

impl CheatMenuMod {
    fn apply_side_effects(&self, effects: HostSideEffects) {
        if effects.query_hud {
            let _ = self.host.events().emit("pengvin:hud.query", "", 0);
        }
        if let Some(delta) = effects.step_hud {
            let payload = if delta >= 0 {
                format!("+{delta}")
            } else {
                format!("{delta}")
            };
            let _ = self.host.events().emit("pengvin:hud.step", &payload, 0);
        }
    }
}

impl NativeMod for CheatMenuMod {
    const HAS_OVERLAY: bool = true;
    const HAS_KEY_LISTENER: bool = true;
    const HAS_GAMEPAD_LISTENER: bool = true;

    fn init(host: Host) -> Result<Self, String> {
        let data_dir = PathBuf::from(host.data_dir());
        let noclip = Arc::new(NoclipShared::new());
        let story_saves = Arc::new(AtomicU64::new(0));
        let spawn_results = Arc::new(Mutex::new(VecDeque::new()));
        // Staged hooks are only accepted during entry, before the title's first instruction.
        weather::install(host);
        movement::install(host, Arc::clone(&noclip));
        let runtime = Runtime::new(
            data_dir.clone(),
            Arc::clone(&noclip),
            Arc::clone(&story_saves),
            Arc::clone(&spawn_results),
        );
        let mut menu = MenuState::new(Arc::clone(&noclip));
        menu.set_drive_in_menu(runtime.drive_in_menu());
        host.log(
            LogLevel::Info,
            &format!(
                "cheat-menu initialized (data_dir={}, F11 opens menu, F10 toggles noclip)",
                data_dir.display()
            ),
        );
        Ok(Self {
            host,
            menu: Mutex::new(menu),
            noclip,
            pad_filter: Mutex::new(ModMenuPadFilter::default()),
            runtime: Mutex::new(runtime),
            renderer: Mutex::new(OverlayRenderer::default()),
            story_saves,
            spawn_results,
            presents: Arc::new(AtomicU64::new(0)),
            tick_frame: Arc::new(AtomicU32::new(0)),
            stop: Arc::new(AtomicBool::new(false)),
            noclip_thread: Mutex::new(None),
            event_handles: Mutex::new(Vec::new()),
        })
    }

    fn register(&self, host: Host) -> Result<(), String> {
        let user = std::ptr::from_ref(self) as usize;
        let events = host.events();
        let mut handles = self.event_handles.lock().unwrap_or_else(|e| e.into_inner());
        for (topic, cb) in [
            ("pengvin:hud.level", on_hud_level as _),
            ("pengvin:spawn_vehicle_result", on_spawn_vehicle_result as _),
            ("pengvin:story_save_committed", on_story_save_committed as _),
        ] {
            if let Some(handle) = events.subscribe(topic, cb, user) {
                handles.push(handle);
            } else {
                host.log(
                    LogLevel::Warn,
                    &format!("cheat-menu: failed to subscribe to {topic}"),
                );
            }
        }
        drop(handles);

        // Fetch the current Stats HUD level from the host immediately.
        let _ = events.emit("pengvin:hud.query", "", 0);

        let worker = noclip::spawn(
            host,
            Arc::clone(&self.noclip),
            Arc::clone(&self.presents),
            Arc::clone(&self.tick_frame),
            Arc::clone(&self.stop),
        );
        *self.noclip_thread.lock().unwrap_or_else(|e| e.into_inner()) = worker;
        Ok(())
    }

    fn tick(&self, frame: u32, _dt: f64, player_ready: bool) {
        self.tick_frame.store(frame, Ordering::Relaxed);
        if let Ok(mut rt) = self.runtime.try_lock() {
            rt.tick(self.host, frame, player_ready, &self.menu);
        }
    }

    fn overlay(&self, surface: &Overlay) {
        self.presents.fetch_add(1, Ordering::Relaxed);
        if self.stop.load(Ordering::Acquire) {
            return;
        }
        let shown = self.menu.lock().unwrap_or_else(|e| e.into_inner()).view();
        if shown.is_none() {
            return;
        }
        self.renderer
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .draw(surface, shown);
    }

    fn on_key(&self, vk: u8, down: bool, repeats: u16, _modifiers: u8) -> bool {
        let outcome = self
            .menu
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .on_key(vk, down, repeats);
        self.apply_side_effects(outcome.effects);
        outcome.consumed
    }

    fn on_gamepad(&self, slot: u32, connected: bool, pad: &mut Pad) -> u32 {
        let (mask, effects) = {
            let mut filter = self.pad_filter.lock().unwrap_or_else(|e| e.into_inner());
            let noclip = self.noclip.noclip_on();
            let filtered = filter.apply_slot(
                slot as usize,
                connected,
                noclip,
                pad,
                Instant::now(),
                |buttons, chord| {
                    let outcome = self
                        .menu
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .poll_pad(buttons, chord);
                    let poll = MenuPoll {
                        open: outcome.open,
                        passthrough: outcome.passthrough,
                    };
                    (poll, outcome.effects)
                },
            );
            let motion = filter.noclip_input();
            self.noclip
                .set_noclip_pad(motion.forward, motion.right, motion.up, motion.fast);
            filtered
        };
        self.apply_side_effects(effects);
        mask
    }

    fn shutdown(&self) {
        self.stop.store(true, Ordering::Release);
        self.noclip.set_noclip(false);
        if let Some(handle) = self
            .noclip_thread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let _ = handle.join();
        }
        let handles: Vec<u64> = self
            .event_handles
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .drain(..)
            .collect();
        let events = self.host.events();
        for handle in handles {
            let _ = events.unsubscribe(handle);
        }
        self.host.log(LogLevel::Info, "cheat-menu shut down");
    }
}

unsafe extern "C" fn on_hud_level(user: usize, _name: Utf8, payload: Utf8) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if user == 0 {
            return;
        }
        // SAFETY: `user` is the live `CheatMenuMod` pointer registered in `NativeMod::register`.
        let m = unsafe { &*(user as *const CheatMenuMod) };
        if let Some(label) = unsafe { payload.text(256) } {
            m.menu
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .set_hud_level(label.trim());
        }
    }));
}

unsafe extern "C" fn on_spawn_vehicle_result(user: usize, _name: Utf8, payload: Utf8) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if user == 0 {
            return;
        }
        // SAFETY: `user` is the live `CheatMenuMod` pointer registered in `NativeMod::register`.
        let m = unsafe { &*(user as *const CheatMenuMod) };
        if let Some(text) = unsafe { payload.text(1024) } {
            let mut queue = m
                .spawn_results
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if queue.len() < 32 {
                queue.push_back(text.to_owned());
            }
        }
    }));
}

unsafe extern "C" fn on_story_save_committed(user: usize, _name: Utf8, _payload: Utf8) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if user == 0 {
            return;
        }
        // SAFETY: `user` is the live `CheatMenuMod` pointer registered in `NativeMod::register`.
        let m = unsafe { &*(user as *const CheatMenuMod) };
        m.story_saves.fetch_add(1, Ordering::Release);
    }));
}

declare_mod!(CheatMenuMod);
