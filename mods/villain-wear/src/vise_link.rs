//! PengVIn ABI v1.1 script-thread host for Villain Wear.
//!
//! Registers a per-script-thread observer via `host.memory_ext().register_script_observer(...)`
//! rather than patching `SCRIPT_INTERPRET` directly (which `pengvin-loader::script_hook` owns),
//! and invokes natives directly through `host.natives().invoke(...)` using the host's live native
//! table (no external `profiles/natives.1.0.2.1.json` required).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering::*};

pub const MAX_ARGS: usize = 32;
pub const MAX_RETURNS: usize = 4;

const TLS_SCRIPT_THREAD: usize = 0x1478;
const TLS_VM_READY: usize = 0xf48;
/// The script thread's VM state (u8): 1 while it runs.
const THREAD_VM_STATE: usize = 0x10;
/// Frames the pinned script may go without running before another script with a ped task takes its place.
const PIN_STALE_FRAMES: u32 = 30;
/// `ANIMSCENE::_IS_CUTSCENE_PLAYING` (`() -> bool`), polled once per script tick.
const NAT_IS_CUTSCENE_PLAYING: u64 = 0x5729_0336_25ED_A6F2;
const RVA_PLAYER_PED: usize = 0x0AB5_6E38;

/// True while `ANIMSCENE::_IS_CUTSCENE_PLAYING` reports an active cutscene (false when detached or save-loading).
pub static CUTSCENE_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Latest cached cutscene state from the script thread.
pub fn cutscene_playing() -> bool {
    CUTSCENE_ACTIVE.load(Relaxed)
}

fn live_player_model(base: usize) -> u64 {
    if base != 0 {
        if let Some(ped) = crate::mem::u64(base + RVA_PLAYER_PED).map(|v| v as usize).filter(|v| *v >= 0x1_0000) {
            if let Some(rec) = crate::mem::u64(ped + 0x20).map(|v| v as usize).filter(|v| *v >= 0x1_0000) {
                if let Some(m) = crate::mem::u64(rec + 0x60).filter(|m| *m != 0) {
                    crate::coll_dress::set_player_model(m);
                    return m;
                }
            }
        }
    }
    crate::coll_dress::PLAYER_MODEL.load(Relaxed)
}

static BASE: AtomicUsize = AtomicUsize::new(0);
static ATTACHED: AtomicBool = AtomicBool::new(false);
static OBSERVER_HANDLE: AtomicU64 = AtomicU64::new(0);
static BUSY: AtomicBool = AtomicBool::new(false);
static LAST_FRAME: AtomicU32 = AtomicU32::new(0);
/// The script thread the features tick in, and the frame it last ran.
static PINNED: AtomicUsize = AtomicUsize::new(0);
static PINNED_FRAME: AtomicU32 = AtomicU32::new(0);
/// The frame the preview copy's / model swap's owner script last ticked the features.
static OWNER_FRAME: AtomicU32 = AtomicU32::new(0);
static WAS_SAVE_LOADING: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy)]
pub(crate) struct Script {
    pub thread: usize,
    pub program: usize,
    pub block: usize,
}

thread_local! {
    static SCRIPT: std::cell::Cell<Option<Script>> = const { std::cell::Cell::new(None) };
}

pub(crate) fn script() -> Option<Script> {
    SCRIPT.get()
}

/// True while the title has a save-load in progress (`SIG_LOAD == 1`).
pub fn save_loading(base: usize) -> bool {
    base != 0 && crate::mem::u8(base + crate::probe_logic::SIG_LOAD) == Some(1)
}

fn title_tls_block() -> Option<usize> {
    let block = crate::host()?.memory().title_tls_block();
    (block >= 0x1_0000).then_some(block)
}

/// Per-script-thread observer callback registered with `host.memory_ext().register_script_observer`.
/// Returns `true` when Villain Wear still needs to observe additional script threads this frame,
/// and `false` once Villain Wear has ticked this frame (or is inactive).
unsafe extern "C" fn on_script_thread(_user: usize, thread: usize, frame: u32) -> bool {
    std::panic::catch_unwind(|| handle_script_thread(thread, frame)).unwrap_or(false)
}

fn handle_script_thread(thread: usize, frame: u32) -> bool {
    if crate::stopping() {
        return false;
    }
    let base = BASE.load(Acquire);
    if base == 0 {
        CUTSCENE_ACTIVE.store(false, Relaxed);
        return false;
    }
    let loading = save_loading(base);
    let copy_owner = crate::preview_copy::owner_program();
    let loading_needs_run = loading && (!WAS_SAVE_LOADING.load(Acquire) || copy_owner != 0);
    if frame == 0 || (frame == LAST_FRAME.load(Relaxed) && !loading_needs_run) {
        return false;
    }
    let pinned = PINNED.load(Relaxed);
    // While a preview copy or model swap stands, its owner script is looked for on every entry;
    // otherwise wait for the pinned script thread this frame.
    if !loading
        && pinned != 0
        && pinned != thread
        && frame.wrapping_sub(PINNED_FRAME.load(Relaxed)) < PIN_STALE_FRAMES
        && crate::model_swap::script_owner(copy_owner).0 == 0
    {
        return true;
    }
    if BUSY.swap(true, Acquire) {
        return false;
    }
    struct BusyGuard;
    impl Drop for BusyGuard {
        fn drop(&mut self) {
            SCRIPT.set(None);
            BUSY.store(false, Release);
        }
    }
    let _busy = BusyGuard;

    let Some(block) = title_tls_block() else {
        return true;
    };
    if thread < 0x1_0000 || crate::mem::u8(block + TLS_VM_READY) != Some(1) {
        return true;
    }
    if crate::mem::u64(block + TLS_SCRIPT_THREAD) != Some(thread as u64)
        || crate::mem::u8(thread + THREAD_VM_STATE) != Some(1)
    {
        return true;
    }
    let Some(prog) = crate::preview_copy::program_at(base, thread) else {
        return true;
    };
    SCRIPT.set(Some(Script { block, thread, program: prog }));
    let was_loading = WAS_SAVE_LOADING.swap(loading, AcqRel);
    if loading {
        CUTSCENE_ACTIVE.store(false, Relaxed);
        if !was_loading {
            crate::log("save_load: releasing holds, copies, and hooks before teardown");
            PINNED.store(0, Relaxed);
            let _ = std::panic::catch_unwind(crate::model_swap::on_save_load);
            crate::probe_logic::reset_lead_session();
            crate::garment_rgb::on_save_load();
            let _ = std::panic::catch_unwind(crate::preview_copy::on_save_load);
            let _ = std::panic::catch_unwind(crate::appearance::on_save_load);
            let _ = std::panic::catch_unwind(crate::hair_colour::on_save_load);
            let _ = std::panic::catch_unwind(|| crate::pack_hold::on_save_load(base));
            let _ = std::panic::catch_unwind(crate::mesh_patch::on_save_load);
            let _ = std::panic::catch_unwind(crate::player_wear::forget_base);
            let _ = std::panic::catch_unwind(crate::mat_override::on_save_load);
            let _ = std::panic::catch_unwind(crate::pswap::wears::on_save_load);
            if crate::model_swap::ENABLED.load(Relaxed) && SKIP.load(Relaxed) & 1 == 0 {
                let _ = std::panic::catch_unwind(crate::pswap::settings::apply_next_body);
            }
            let _ = std::panic::catch_unwind(crate::section_cam::on_save_load);
            let _ = std::panic::catch_unwind(crate::portrait_refresh::on_save_load);
            let _ = std::panic::catch_unwind(crate::saved_looks::on_save_load);
            crate::world_freeze::CAPTURING.store(false, Relaxed);
            crate::world_freeze::SESSION.store(false, Relaxed);
            let _ = std::panic::catch_unwind(|| crate::world_freeze::tick(false));
            crate::noon::SESSION.store(false, Relaxed);
            let _ = std::panic::catch_unwind(|| crate::noon::tick(false));
            let _ = std::panic::catch_unwind(|| crate::dnd::tick(false));
            let _ = std::panic::catch_unwind(crate::menu_calm::tick);
        } else if copy_owner != 0 {
            let _ = std::panic::catch_unwind(crate::preview_copy::on_save_load);
        }
        if crate::preview_copy::owner_program() == 0 {
            LAST_FRAME.store(frame, Relaxed);
            return false;
        }
        return true;
    }
    if was_loading {
        let _ = std::panic::catch_unwind(crate::preview_copy::on_save_load_done);
    }
    // The copy's / model swap's peds and hides belong to the script that made them: touched, deleted and shown again
    // only from it. Another script ticks only when the owner has not run for PIN_STALE_FRAMES.
    let (owner, want_thread) = crate::model_swap::script_owner(crate::preview_copy::owner_program());
    if owner != 0
        && (prog != owner || (want_thread != 0 && thread != want_thread))
        && frame.wrapping_sub(OWNER_FRAME.load(Relaxed)) < PIN_STALE_FRAMES
    {
        return true;
    }
    if owner != 0 && prog == owner && (want_thread == 0 || thread == want_thread) {
        OWNER_FRAME.store(frame, Relaxed);
    } else if !crate::preview_copy::has_ped_task(prog) {
        return true;
    }
    if pinned != thread {
        PINNED.store(thread, Relaxed);
        crate::log(&format!(
            "vise_link: features tick inside script thread {thread:#x} (program {prog:#x}, ped task)"
        ));
    }
    PINNED_FRAME.store(frame, Relaxed);
    LAST_FRAME.store(frame, Relaxed);
    crate::model_swap::drain_orphans(prog, thread);
    tick();
    false
}

pub fn install_native_host(game: usize) {
    let Some(host) = crate::host() else {
        crate::log("vise_link: host unavailable; script observer stays off");
        return;
    };
    BASE.store(game, Release);
    match unsafe { host.memory_ext().register_script_observer(on_script_thread, 0) } {
        Some(handle) => {
            OBSERVER_HANDLE.store(handle, Release);
            ATTACHED.store(true, Release);
            crate::log(&format!(
                "vise_link: PengVIn ABI script observer active (handle={handle}, live host natives)"
            ));
            crate::preview_copy::note("vise_attached", "pengvin_abi_observer");
        }
        None => {
            crate::log("vise_link: register_script_observer failed; script host stays off");
        }
    }
}

pub fn shutdown() {
    ATTACHED.store(false, Release);
    let handle = OBSERVER_HANDLE.swap(0, AcqRel);
    if handle != 0 {
        if let Some(host) = crate::host() {
            host.memory_ext().unregister_script_observer(handle);
        }
    }
}

/// The script-thread features, by name, in tick order.
const FEATURES: &[(&str, fn())] = &[
    ("model_swap", crate::model_swap::tick),
    ("preview_copy", crate::preview_copy::tick),
    ("outfits", crate::outfits::tick),
    ("body_shape", crate::body_shape::tick),
    ("fitness", crate::fitness::tick_script),
    ("face_sculpt", crate::face_sculpt::tick),
    ("hair_colour", crate::hair_colour::tick),
    ("skin_tone", crate::skin_tone::tick),
    ("fur_capture", crate::fur_capture::tick),
    ("player_wear", crate::player_wear::tick),
    ("card_player", crate::card_player::tick),
    ("appearance", crate::appearance::tick),
    ("furry_aggro", crate::furry_aggro::tick),
    ("fur_hostility", crate::fur_hostility::tick),
    ("menu_calm", crate::menu_calm::tick),
    ("vehicle_gate", crate::vehicle_gate::tick),
    ("mask_vignette", crate::mask_vignette::tick),
    ("add_items", crate::add_items::tick),
    ("npc_items", crate::item_tables::tick),
    ("pack_hold", crate::pack_hold::tick),
    ("mesh_patch", crate::mesh_patch::tick),
    ("minimap_zoom", crate::minimap_zoom::tick),
    ("photo_spot", crate::photo_spot::tick),
    ("anim_wheel", crate::anim_wheel::tick),
    ("noon", || crate::noon::tick(crate::preview_copy::WANT.load(Relaxed))),
    ("world_freeze", || crate::world_freeze::tick(crate::preview_copy::WANT.load(Relaxed))),
    ("dnd", || crate::dnd::tick(crate::preview_copy::WANT.load(Relaxed))),
    ("shop_cam_log", crate::shop_cam_log::tick),
    ("native_trace", crate::native_trace::tick),
    ("section_cam", || crate::section_cam::tick(crate::preview_copy::base(), crate::preview_copy::target())),
    ("portrait_refresh", crate::portrait_refresh::tick),
    ("saved_looks", crate::saved_looks::tick),
    ("grillz", crate::grillz::tick),
    ("garment_rgb", crate::garment_rgb::tick),
    ("face_mesh", crate::face_mesh::tick),
];

/// Bit i set: FEATURES[i] is skipped (`script_host_skip = name,name` in villain-wear-render.txt).
static SKIP: AtomicU64 = AtomicU64::new(0);
static SLOW_SAID: AtomicU64 = AtomicU64::new(0);

/// Reads `script_host_skip`; `all` skips every feature (the observer alone runs).
pub fn configure_skip(cfg: &str) {
    let mut skip = 0u64;
    for line in cfg.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        let Some((k, v)) = line.split_once('=') else { continue };
        if !k.trim().eq_ignore_ascii_case("script_host_skip") {
            continue;
        }
        for name in v.split(',').map(str::trim).filter(|n| !n.is_empty()) {
            match FEATURES.iter().position(|(n, _)| n.eq_ignore_ascii_case(name)) {
                Some(i) => skip |= 1u64 << i,
                None if name.eq_ignore_ascii_case("all") => skip = u64::MAX,
                None => crate::log(&format!("vise_link: script_host_skip: no feature `{name}`")),
            }
        }
    }
    if skip != 0 {
        let names: Vec<&str> = FEATURES
            .iter()
            .enumerate()
            .filter(|(i, _)| skip & (1u64 << i) != 0)
            .map(|(_, (n, _))| *n)
            .collect();
        crate::log(&format!("vise_link: skipping {}", names.join(",")));
    }
    SKIP.store(skip, Relaxed);
}

fn tick() {
    let base = BASE.load(Acquire);
    if base != 0 && !save_loading(base) {
        let cs = invoke(NAT_IS_CUTSCENE_PLAYING, &[]).is_some_and(|r| r[0] & 1 != 0);
        CUTSCENE_ACTIVE.store(cs, Relaxed);
        let pm = live_player_model(base);
        if pm != 0 {
            let _ = std::panic::catch_unwind(|| {
                crate::eye_colour::sync_live_player(pm);
                crate::addon_host::panels_sync_live_player(pm);
            });
        }
    } else {
        CUTSCENE_ACTIVE.store(false, Relaxed);
    }
    let skip = SKIP.load(Relaxed);
    for (i, (_, feature)) in FEATURES.iter().enumerate() {
        if skip & (1u64 << i) == 0 {
            let t = std::time::Instant::now();
            let _ = std::panic::catch_unwind(*feature);
            let ms = t.elapsed().as_millis() as u32;
            if ms >= 20 && SLOW_SAID.fetch_add(1, Relaxed) < 40 {
                crate::log(&format!("vise_link: {} held the script thread {ms} ms", FEATURES[i].0));
            }
        }
    }
}

pub fn attached() -> bool {
    ATTACHED.load(Acquire)
}

pub fn invoke(hash: u64, args: &[u64]) -> Option<[u64; MAX_RETURNS]> {
    if !attached() || args.len() > MAX_ARGS {
        return None;
    }
    let host = crate::host()?;
    let mut ret = [0u64; MAX_RETURNS];
    let ok = unsafe { host.natives().invoke(hash, args, &mut ret) };
    ok.then_some(ret)
}

pub fn resolve(name: &str) -> Option<u64> {
    crate::host()?.natives().resolve(name)
}
