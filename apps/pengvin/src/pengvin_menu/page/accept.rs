use super::*;
use super::item::{PengActionItem, action_item};
use crate::pengvin_menu::sys;
use crate::revision::{BRANCH as GIT_BRANCH, COUNT as GIT_COUNT};
use pengvin_hle::{SettingsAcceptPress, SettingsAcceptTarget};
use pengvin_runtime::script_hook::{BenchmarkAvailability, benchmark_availability};
use std::ffi::CString;

pub(super) const ACT_MARK: u32 = 0x5056_a007;
pub(super) const ACT_CONTROLS: u32 = 0x5056_a008;
pub(super) const ACT_LOG_DIAG: u32 = 0x5056_a003;
pub(super) const ACT_CAPTURE: u32 = 0x5056_a006;
pub(super) const ACT_RUN_BENCHMARK: u32 = 0x5056_a005;

pub(super) const H_BENCHMARK_REASON_BASE: u32 = 0x5057_0000;

static NATIVE_ACTION: Mutex<Option<SettingsAcceptTarget>> = Mutex::new(None);
static BENCHMARK_REASONS: Mutex<Vec<CString>> = Mutex::new(Vec::new());

fn handle_action_hash(h: u32) -> bool {
    match h {
        h if save_names::is_action(h) => save_names::run_action(h),
        ACT_RUN_BENCHMARK => {
            let active = is_active();
            let pause_open = crate::pengvin_menu::menu::pause_is_open();
            if active && pause_open && matches!(benchmark_availability(), BenchmarkAvailability::Available) {
                tracing::info!(target: "pengvin_menu", active, pause_open, "Pause menu: Run benchmark selected");
                pengvin_hle::dismiss_benchmark_pause(|| {
                    is_active() || crate::pengvin_menu::menu::pause_is_open()
                });
            } else {
                tracing::warn!(target: "pengvin_menu", active, pause_open, "Pause menu: Run benchmark reached the handler but was ignored");
            }
            true
        }
        ACT_CAPTURE => {
            pengvin_gpu::light::toggle();
            true
        }
        ACT_MARK => {
            if !marker::marked() {
                marker::mark(marker::Origin::Menu);
            }
            true
        }
        ACT_CONTROLS => {
            marker::record_controls();
            true
        }
        ACT_LOG_DIAG => {
            let base = GAME_BASE.load(Ordering::Relaxed);
            let opens = PAGE_OPEN_COUNT.load(Ordering::Relaxed);
            let (unfoc, foc) = crate::pengvin_menu::icon::icon_nodes();
            let caps = gpu_caps::get();
            let (bw, bh) = crate::pengvin_menu::engine::boot_output_size();
            crate::pengvin_menu::log(&format!(
                "[PengVIn] Diagnostics: v{} ({}@{} r{}) base={base:#x} opens={opens} boot_res={bw}x{bh} gpu={:?} (pci={:04x}:{:04x} tensor_cores={} rdna={:?} dlss_models={:?}) icons=({unfoc:#x},{foc:#x}) config={} | {}",
                env!("CARGO_PKG_VERSION"),
                GIT_BRANCH,
                GIT_HASH,
                GIT_COUNT,
                caps.adapter_name,
                caps.card.vendor,
                caps.card.device,
                caps.tensor_cores,
                caps.amd_rdna,
                gpu_caps::models(),
                crate::settings::written().map_or_else(|| "none".to_owned(), |written| written.file.display().to_string()),
                config::summary()
            ));
            true
        }
        _ => mods::act(h),
    }
}

pub(super) fn dispatch(app: usize) {
    if SETTINGS_ACCEPT_APP.load(Ordering::Acquire) != app {
        return;
    }
    let native = NATIVE_ACTION.lock().ok().and_then(|mut pending| pending.take());
    let native = native.and_then(|target| {
        native_action(app, target.action).filter(|(current, _)| *current == target)
    });
    dispatch_focused_action(
        native,
        pengvin_hle::pop_settings_accept_press,
        || focused_action(app),
        handle_action_hash,
    );
    dispatch_focused_action(None, pengvin_hle::pop_settings_rename_press, || focused_save(app), save_names::rename_row);
    dispatch_focused_action(None, pengvin_hle::pop_settings_delete_press, || focused_save(app), save_names::delete_row);
    let prompts = match focused_action(app) {
        Ok((target, _)) if save_names::is_save_row(target.action) => crate::pengvin_menu::menu::PROMPTS_SAVE_ROW,
        Ok((target, _)) if target.action == save_names::ACT_SAVE_GAME => crate::pengvin_menu::menu::PROMPTS_SAVE_GAME,
        Ok((target, _)) if target.action == save_names::ACT_START => crate::pengvin_menu::menu::PROMPTS_START,
        _ => crate::pengvin_menu::menu::PROMPTS_NONE,
    };
    crate::pengvin_menu::menu::show_save_prompts(prompts, false);
}

/// The focused row when it is a save on the Saves tab: X and F rename it there.
fn focused_save(app: usize) -> Result<(SettingsAcceptTarget, u32), &'static str> {
    let focused = focused_action(app)?;
    if save_names::is_save_row(focused.0.action) { Ok(focused) } else { Err("no_save_focused") }
}

pub(super) fn capture_focused_save() -> Result<SettingsAcceptTarget, &'static str> {
    focused_save(SETTINGS_ACCEPT_APP.load(Ordering::Acquire)).map(|(target, _)| target)
}

pub(super) fn forget() {
    if let Ok(mut pending) = NATIVE_ACTION.lock() {
        pending.take();
    }
}

pub(super) fn capture_focused_action() -> Result<SettingsAcceptTarget, &'static str> {
    focused_action(SETTINGS_ACCEPT_APP.load(Ordering::Acquire)).map(|(target, _)| target)
}

fn check_action_page(app: usize) -> Result<(), &'static str> {
    if app == 0 || !is_active() || !crate::pengvin_menu::menu::pause_is_open()
        || SETTINGS_ACCEPT_APP.load(Ordering::Acquire) != app
    {
        return Err("page_detached");
    }
    if crate::pengvin_menu::menu::confirming() {
        return Err("alert_open");
    }
    if pengvin_runtime::mods::hotkey_capture_active() {
        return Err("capturing_hotkey");
    }
    if crate::pengvin_menu::menu::own_alert_open() {
        return Err("alert_open");
    }
    if sys::peek(app + SETTINGS_APP_STATE, 1).as_deref() != Some(&[SETTINGS_APP_ACTIVE])
        || !pengvin_win32::window::focused()
        || pengvin_runtime::mods::captures(0x0d)
    {
        return Err("page_inactive");
    }
    Ok(())
}

pub(super) fn queue(hash: u32) -> bool {
    let is_known = matches!(hash, ACT_RUN_BENCHMARK | ACT_LOG_DIAG | ACT_CAPTURE | ACT_MARK | ACT_CONTROLS) || mods::is_action(hash) || save_names::is_action(hash);
    if !is_known {
        return false;
    }
    let app = SETTINGS_ACCEPT_APP.load(Ordering::Acquire);
    let Some((target, _)) = native_action(app, hash) else {
        return false;
    };
    let Ok(mut pending) = NATIVE_ACTION.lock() else {
        return false;
    };
    pending.get_or_insert(target);
    true
}

fn native_action(app: usize, hash: u32) -> Option<(SettingsAcceptTarget, u32)> {
    check_action_page(app).ok()?;
    let items = ACTIVE_TAB_ITEMS.lock().ok()?;
    let tab = ACTIVE_TAB_ID.load(Ordering::Acquire);
    if tab == 0 {
        return None;
    }
    let page = PAGE_OPEN_COUNT.load(Ordering::Relaxed);
    bound_action(&items, page, tab, hash)
}

fn bound_action(
    items: &[(u32, usize, ItemKind)],
    page: u64,
    tab: u32,
    hash: u32,
) -> Option<(SettingsAcceptTarget, u32)> {
    items.iter().copied().enumerate().find_map(|(row, item)| {
        let (action, title) = read_action_row(Some(item)).ok()?;
        (action == hash).then_some((SettingsAcceptTarget { page, tab, row: row as u32, action }, title))
    })
}

fn focused_action(app: usize) -> Result<(SettingsAcceptTarget, u32), &'static str> {
    check_action_page(app)?;
    let items = ACTIVE_TAB_ITEMS.lock().map_err(|_poisoned| "rows_unreadable")?;
    let tab = ACTIVE_TAB_ID.load(Ordering::Acquire);
    if tab == 0 {
        return Err("tab_unavailable");
    }
    let row = read32(app + SETTINGS_VM + SETTINGS_VM_FOCUSED_ROW).ok_or("focus_unreadable")?;
    let (action, title) = read_action_row(items.get(row as usize).copied())?;
    let page = PAGE_OPEN_COUNT.load(Ordering::Relaxed);
    Ok((SettingsAcceptTarget { page, tab, row, action }, title))
}

fn read_action_row(item: Option<(u32, usize, ItemKind)>) -> Result<(u32, u32), &'static str> {
    let Some((_, item, ItemKind::Action)) = item else { return Err("no_action_focused") };
    let state = read32(item + std::mem::offset_of!(PengItemHeader, state)).ok_or("row_unreadable")?;
    let action = read32(item + std::mem::offset_of!(PengItemHeader, action_hash)).ok_or("row_unreadable")?;
    if state as u8 != 0 || action == 0 {
        return Err("action_unavailable");
    }
    let title = read32(item + std::mem::offset_of!(PengItemHeader, title_hash)).unwrap_or(0);
    Ok((action, title))
}

fn dispatch_focused_action(
    native: Option<(SettingsAcceptTarget, u32)>,
    mut next_press: impl FnMut() -> Option<SettingsAcceptPress>,
    mut focused_action: impl FnMut() -> Result<(SettingsAcceptTarget, u32), &'static str>,
    dispatch: impl FnOnce(u32) -> bool,
) {
    if let Some((target, title)) = native {
        let handled = dispatch(target.action);
        tracing::debug!(target: "pengvin_menu", ?target, title, handled, "Native settings action dispatched");
        return;
    }
    while let Some(SettingsAcceptPress { input, target }) = next_press() {
        let reason = match focused_action() {
            Ok((current, _)) if current.page != target.page => "page_changed",
            Ok((current, _)) if current != target => "focused_row_changed",
            Err(reason) => reason,
            Ok((_, title)) => {
                let action = target.action;
                let handled = dispatch(action);
                // The title never saw the press, so it played no click.
                if handled {
                    play_select_sound();
                }
                tracing::info!(
                    target: "pengvin_menu",
                    ?input,
                    title = format_args!("{title:#x}"),
                    action = format_args!("{action:#x}"),
                    handled,
                    "PengVIn settings action dispatched"
                );
                return;
            }
        };
        tracing::info!(target: "pengvin_menu", ?input, ?target, reason, "PengVIn settings accept dropped");
    }
}

/// The title's front-end sound player, `(frontend audio, sound, soundset, 0, 0, level)`, as its menus call it.
const FN_FRONTEND_PLAY_SOUND_RVA: usize = 0x1d28d60;
const FRONTEND_PLAY_SOUND_PROLOGUE: [u8; 6] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55];
const FRONTEND_AUDIO_RVA: usize = 0xab43450;
/// The pause menu's own A click: its select sound in its soundset, at the level its menus play it.
const MENU_SELECT_SOUND: u32 = 0x5daf_dc72;
const PAUSE_MENU_SOUNDSET: u32 = 0xa200_24d0;
const MENU_SOUND_LEVEL: f32 = 6.0;

/// Plays the click the pause menu plays on A, for a press PengVIn takes from the title.
fn play_select_sound() {
    let base = GAME_BASE.load(Ordering::Acquire);
    if base == 0 {
        return;
    }
    let target = base + FN_FRONTEND_PLAY_SOUND_RVA;
    if sys::peek(target, FRONTEND_PLAY_SOUND_PROLOGUE.len()).as_deref() != Some(FRONTEND_PLAY_SOUND_PROLOGUE.as_slice()) {
        return;
    }
    // SAFETY: the prologue matches the title's front-end sound player, called as its menus call it.
    let play: extern "win64" fn(usize, u32, u32, u32, u8, f32) -> usize = unsafe { std::mem::transmute(target) };
    play(base + FRONTEND_AUDIO_RVA, MENU_SELECT_SOUND, PAUSE_MENU_SOUNDSET, 0, 0, MENU_SOUND_LEVEL);
}

fn benchmark_reason_hash(why: String) -> u32 {
    let Ok(reason) = CString::new(why) else {
        return H_DIS_BENCHMARK;
    };
    // Keep strings allocated because the native view can retain the CText pointer.
    let mut reasons = BENCHMARK_REASONS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(index) = reasons.iter().position(|existing| existing == &reason) {
        return H_BENCHMARK_REASON_BASE + index as u32;
    }
    let Ok(index) = u16::try_from(reasons.len()) else {
        return H_DIS_BENCHMARK;
    };
    reasons.push(reason);
    H_BENCHMARK_REASON_BASE + u32::from(index)
}

pub(super) fn benchmark_reason_text(hash: u32) -> Option<*const u8> {
    let index = hash.checked_sub(H_BENCHMARK_REASON_BASE)?;
    let reasons = BENCHMARK_REASONS.lock().unwrap_or_else(|e| e.into_inner());
    reasons.get(index as usize).map(|reason| reason.as_ptr().cast())
}

pub(super) fn benchmark_item(availability: BenchmarkAvailability) -> *mut u8 {
    let (disabled_reason, reason) = match availability {
        BenchmarkAvailability::Available => (None, None),
        BenchmarkAvailability::Unavailable(why) => (Some(benchmark_reason_hash(why.clone())), Some(why)),
    };
    let item = action_item(
        H_OPT_RUN_BENCHMARK,
        disabled_reason.unwrap_or(H_DESC_RUN_BENCHMARK),
        ACT_RUN_BENCHMARK,
        disabled_reason,
    );
    let hdr = unsafe { &(*item.cast::<PengActionItem>()).hdr };
    tracing::info!(
        target: "pengvin_menu",
        available = disabled_reason.is_none(),
        reason = reason.as_deref().unwrap_or(""),
        preview = format_args!("{:#x}", hdr.preview_hash),
        action = format_args!("{:#x}", hdr.action_hash),
        disabled = format_args!("{:#x}", hdr.disabled_hash),
        state = hdr.state,
        "Pause menu: Run benchmark row built"
    );
    item
}
