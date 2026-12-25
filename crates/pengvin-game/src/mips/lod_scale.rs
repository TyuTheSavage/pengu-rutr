//! Level of Detail: writes the title's `advancedGraphics.lodScale`, `graphics.lod_scale` or its preset's, into its
//! settings in memory at launch and holds its runtime world LOD scale at that value. Once the pause menu's row
//! changes it, `SettingsManager::set` carries it instead.
//!
//! The title keeps its settings manager behind `g_settings_manager_holder` (+8 the manager). The manager holds four
//! copies of the settings, at +0xC98, +0x1390, +0x1A88 and +0x2180, each with `advancedGraphics` at +0x90; in it
//! `lodScale` is at +0x44 and the texture LOD scales follow (+0x4C 0.25 `Mat_High`, +0x68 2.0 `LOD`). Its parser
//! allows `lodScale` from 0.1 to 1.0 only, and the title ignores the value in `settings.xml`, so this writes it in
//! place, from the streaming tick, and logs what each copy held before.
//!
//! `CSystemSettings_Apply` (+0x2243612) copies `advancedGraphics.lodScale` to the runtime world LOD scale global at
//! +0xA15E200, which per-frame LOD evaluation (`+0x45F460`, `+0x3E571F0`) reads. Later during startup, LOD init
//! (`+0x1DF5040`) broadcasts 1.0 over +0xA15E200..+0xA15E20C, overwriting the launch value (and a saved profile load
//! applies its parser-clamped value there too). Holding +0xA15E200 on the streaming tick keeps the launch value live
//! without interfering once the pause menu or console takes over via `SettingsManager::set`.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use super::{At, get};

const HOLDER: usize = 0xAAD_3CE0;
const WORLD_SCALE: usize = 0xA15_E200;
const COPIES: [usize; 4] = [0xC98, 0x1390, 0x1A88, 0x2180];
const ADVANCED: usize = 0x90;
const WORLD_SCALE_LOG_LIMIT: u32 = 4;

struct State {
    /// The value last logged for the settings copies, so each new one is logged once.
    logged: AtomicU32,
    /// Set once a value other than the title's own was written: from then on 1.0 is written back too.
    wrote: AtomicBool,
    /// Number of runtime world LOD scale restorations logged so far.
    world_logs: AtomicU32,
}

impl State {
    const fn new() -> Self {
        Self {
            logged: AtomicU32::new(0),
            wrote: AtomicBool::new(false),
            world_logs: AtomicU32::new(0),
        }
    }
}

static STATE: State = State::new();

pub(super) fn apply(t: &At) {
    // SAFETY: the title's holder, its manager, settings copies, and runtime world LOD scale global.
    unsafe {
        apply_to(
            t.addr(HOLDER),
            t.addr(WORLD_SCALE),
            (t.launch_lod)(),
            &STATE,
        )
    };
}

/// # Safety
/// `world_scale_addr` points to a readable/writable `f32`, and `holder_addr` points to a readable pointer
/// (either null or pointing to a `SettingsManager` holder layout matching the title's).
unsafe fn apply_to(
    holder_addr: usize,
    world_scale_addr: usize,
    launch_lod: Option<f32>,
    state: &State,
) {
    // A pick goes through `SettingsManager::set` (pengvin_menu::engine), which sees it only if the copies still hold the old value.
    let Some(scale) = launch_lod else { return };
    if !scale.is_finite() || scale <= 0.0 {
        return;
    }
    if scale == 1.0 && !state.wrote.load(Ordering::Relaxed) {
        return;
    }
    // SAFETY: by the caller.
    unsafe {
        hold_world_scale(world_scale_addr, scale, state);
        let holder = get::<usize>(holder_addr);
        if holder == 0 {
            return;
        }
        let manager = get::<usize>(holder + 8);
        if manager == 0 {
            return;
        }
        let first = state.logged.swap(scale.to_bits(), Ordering::Relaxed) != scale.to_bits();
        for (i, copy) in COPIES.into_iter().enumerate() {
            let advanced = manager + copy + ADVANCED;
            let (lod, high, lod_tex) = (
                get::<f32>(advanced + 0x44),
                get::<f32>(advanced + 0x4C),
                get::<f32>(advanced + 0x68),
            );
            if first {
                tracing::info!(
                    "lod_scale: settings copy {i} held lodScale {lod}, Mat_High {high}, LOD {lod_tex}; writing {scale}"
                );
            }
            // Only a copy laid out as expected: texLodScale_Mat_High is 0.25 and texLodScale_LOD 2.0 by default.
            if high == 0.25 && lod_tex == 2.0 && lod != scale {
                ((advanced + 0x44) as *mut f32).write_unaligned(scale);
                state.wrote.store(true, Ordering::Relaxed);
            }
        }
    }
}

/// # Safety
/// `world_scale_addr` points to the title's runtime world LOD scale `f32`.
unsafe fn hold_world_scale(world_scale_addr: usize, scale: f32, state: &State) {
    let at = world_scale_addr as *mut u32;
    let want = scale.to_bits();
    // SAFETY: the title's f32 global, written at the width of CSystemSettings_Apply's vmovss store.
    let was = unsafe { at.read_volatile() };
    if was != want {
        // SAFETY: as above.
        unsafe { at.write_volatile(want) };
        state.wrote.store(true, Ordering::Relaxed);
        if state.world_logs.fetch_add(1, Ordering::Relaxed) < WORLD_SCALE_LOG_LIMIT {
            tracing::info!(
                "lod_scale: world LOD scale set to {scale} (was {})",
                f32::from_bits(was)
            );
        }
    }
}
