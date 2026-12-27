#![allow(unsafe_code, non_snake_case)]

mod accept;
mod item;
mod mods;
mod rows;
mod tabs;
pub(super) use tabs::reconstructs_rays;

use super::config::{self, draft};
use super::gameplay_fov;
use super::gpu_caps;
use super::graphics::{self, FIRST_SID, MenuRow};
use super::hook::{hook_inline_n, hook_vtable_slot, read32};
use super::menu::restart;
use super::save_names;
use pengvin_probe::Mutex;
use std::collections::{BTreeSet, HashMap};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use crate::diagnostics::marker;
use crate::graphics_ui::{GROUPS, KEYS};
use crate::revision::{DATE as COMMIT_DATE, SHORT as GIT_HASH};

use item::{ItemKind, PengItemHeader, push_item_in_place, sync_dependent_rows_in_place};

pub use rows::override_choice_text;

const VT_SETTINGS_APP_RVA: usize = 0x61b31e0;
const SLOT_SETTINGS_ON_EXIT: usize = 12; // +0x60
const FN_SETTINGS_ON_EXIT_RVA: usize = 0x2350ec0;
const SLOT_SETTINGS_UPDATE: usize = 19; // +0x98
const FN_SETTINGS_UPDATE_RVA: usize = 0x2350ff0;
const SETTINGS_APP_STATE: usize = 0x22;
const SETTINGS_APP_ACTIVE: u8 = 2;
const SETTINGS_VM: usize = 0x80;
const SETTINGS_VM_FOCUSED_ROW: usize = 0x1b70;

/// Set in a row's second description hash, which names the same text.
const OTHER_HASH: u32 = 0x4000;

const FN_CTEXT_GET_RVA: usize = 0x375d280;
const FN_UIFLOW_TRIGGER_EVENT_RVA: usize = 0x4043390;
const FN_POPULATE_TABS_RVA: usize = 0x23a5590;
const FN_POPULATE_FOR_TAB_RVA: usize = 0x239d470;
const FN_SELECT_TAB_RVA: usize = 0x239d1b0;
// Reads the focused row's title, description and grey-out reason into the panel; the title calls it on each focus move.
const FN_REFRESH_INFO_RVA: usize = 0x239b480;
const FN_RESTORE_FOCUSED_RVA: usize = 0x23a70b0;
const FN_RESTORE_ALL_UI_RVA: usize = 0x23ad1c0;
const FN_RESTORE_TAB_UI_RVA: usize = 0x23accd0;
const FN_RESTORE_ALL_CONFIRM_RVA: usize = 0x23a6f10;
const FN_RESTORE_ALL_RVA: usize = 0x2399be0;
const FN_RESTORE_SINGLE_RVA: usize = 0x239ab60;

const FN_CLEAR_TABS_RVA: usize = 0x5999fc0;
const FN_GET_DB_MGR_RVA: usize = 0x0787a40;
const FN_RESET_TAB_IDX_RVA: usize = 0x038ab60;
const FN_ADD_TAB_RVA: usize = 0x23a5790;

const FN_FINALIZE_SECTIONS_RVA: usize = 0x239e0a0;
const FN_SET_TOTAL_ROWS_RVA: usize = 0x230f020;
const FN_NOTIFY_COUNT_RVA: usize = 0x5a0eca0;

const VT_FWUI_TEXT_RVA: usize = 0x61a2c90;

const TAB_LAYOUT_LIST: u32 = 0xe4df46d5;
const TAB_RESET_PROP_HASH: u32 = 0xb565da65;
const SETTINGS_PAGE_HEADER_HASH: u32 = 0x7021d371;

const TAB_GENERAL_ID: u32 = 0x5056_1007;
const TAB_DISPLAY_ID: u32 = 0x5056_1001;
const TAB_GRAPHICS_ID: u32 = 0x5056_1003;
const TAB_ADVANCED_ID: u32 = 0x5056_1005;
const TAB_MODS_ID: u32 = 0x5056_1006;
const TAB_INPUT_ID: u32 = 0x5056_1009;
const TAB_OVERLAYS_ID: u32 = 0x5056_100b;

// Graphics strings, each base plus an index: the group of a tab and section title, the row of a title and description.
const H_GFX_GROUP: u32 = 0x5058_0000;
const H_GFX_TITLE: u32 = 0x5059_0000;
const H_GFX_DESC: u32 = 0x505a_0000;
const H_SECTION: u32 = 0x505b_0000;
const GFX_MAX_CHOICES: u32 = 32;

const H_DESC_ABOUT_VER: u32 = 0x5056_0602;
const H_DESC_ABOUT_BUILD: u32 = 0x5056_0604;
const H_DESC_ABOUT_GPU: u32 = 0x5056_0606;
const H_DESC_ABOUT_TITLE: u32 = 0x5056_0608;

static PENGVIN_HEADER_CSTR: &[u8] = b"PENGVIN\0";

macro_rules! menu_text {
    ($($vis:vis $name:ident = $id:literal, $label:literal;)+) => {
        $($vis const $name: u32 = $id;)+

        fn built_in(hash: u32) -> Option<&'static [u8]> {
            match hash {
                $($name => Some($label.to_bytes_with_nul()),)+
                _ => tabs::text(hash),
            }
        }
    };
}

menu_text! {
    H_TAB_GENERAL = 0x5056_0002, c"GENERAL";
    H_TAB_DISPLAY = 0x5056_0001, c"DISPLAY";
    H_TAB_INPUT = 0x5056_0004, c"INPUT";
    H_TAB_GRAPHICS = 0x5056_0003, c"GRAPHICS";
    H_TAB_MODS = 0x5056_0007, c"MODS";
    H_TAB_ADVANCED = 0x5056_0005, c"DIAGNOSTICS";
    H_TAB_OVERLAYS = 0x5056_0006, c"OVERLAYS";
    pub(super) H_EXIT_TITLE = 0x5056_0801, c"EXIT GAME";
    pub(super) H_EXIT_BODY = 0x5056_0802, c"Are you sure you want to exit the game?";
    pub(super) H_EXIT_CONFIRM = 0x5056_0803, c"CONFIRM";
    pub(super) H_EXIT_CANCEL = 0x5056_0804, c"CANCEL";
    pub(super) H_RES_TITLE = 0x5056_0805, c"RESOLUTION";
    pub(super) H_RES_BODY = 0x5056_0806, c"Apply this resolution?";
    pub(super) H_RES_BODY_NEXT_LAUNCH = 0x5056_0807, c"This resolution takes effect on the next launch. Save it?";
    pub(super) H_PRESET_TITLE = 0x5056_0808, c"APPLY PRESET";
    pub(super) H_PRESET_BODY = 0x5056_0809, c"Replace all graphics settings? Distance and motion blur change when you close this menu. The rest apply on next launch.";
    pub(super) H_RESTART_TITLE = 0x5056_080a, c"RESTART REQUIRED";
    pub(super) H_RESTART_SAVE = 0x5056_080b, c"Save changes that require a restart?";
    pub(super) H_RESTART_WARNING = 0x5056_080c, c"If you restart now, you will lose all progress since your last save.";
    pub(super) H_RESTART_CONTINUE = 0x5056_080d, c"CONTINUE";
    pub(super) H_RESTART_NOW = 0x5056_080e, c"RESTART NOW";
    pub(super) H_RESTART_LATER = 0x5056_080f, c"NEXT LAUNCH";
    H_SEC_ABOUT = 0x5056_010a, c"PENGVIN";
    H_SEC_RUNTIME = 0x5056_010b, c"DIAGNOSTICS";
    H_SEC_REPORT = 0x5056_0118, c"REPORT A PROBLEM";
    H_OPT_MARK = 0x5056_0612, c"Mark This Moment";
    H_DONE_MARK = 0x5056_0613, c"Moment Marked";
    H_DESC_MARK = 0x5056_0614, c"Saves this moment for a problem report you review after playing.";
    H_OPT_CONTROLS = 0x5056_0615, c"Record Controls";
    H_END_CONTROLS = 0x5056_0616, c"Finish Recording";
    H_DESC_CONTROLS = 0x5056_0617, c"Records what your buttons do in the title for up to 60 seconds, never what you type.";
    H_SEC_BENCHMARK = 0x5056_010c, c"BENCHMARK";
    H_DIS_PERF_HUD_NO_PANEL = 0x5056_0713, c"Mini has no background.";
    H_DIS_PINNED = 0x5056_0716, c"Set by a launch option.";
    H_SEC_MODS_EMPTY = 0x5056_0116, c"MODS";
    H_OPT_MODS_EMPTY = 0x5056_0610, c"No mod settings or hotkeys registered.";
    H_DESC_MODS_EMPTY = 0x5056_0611, c"Mods can register settings and hotkeys when the title starts.";
    H_OPT_RUN_BENCHMARK = 0x5056_060b, c"Run Benchmark";
    H_DESC_RUN_BENCHMARK = 0x5056_060c, c"Plays a fixed scene and records performance.";
    H_DIS_BENCHMARK = 0x5056_070e, c"Benchmark unavailable.";
    H_OPT_ABOUT_VER = 0x5056_0601, c"PengVIn Version";
    H_OPT_ABOUT_BUILD = 0x5056_0603, c"Build";
    H_OPT_ABOUT_TITLE = 0x5056_0607, c"Console";
    H_OPT_ABOUT_GPU = 0x5056_0605, c"Graphics Device";
    H_OPT_CAPTURE = 0x5056_060d, c"Capture Performance";
    H_END_CAPTURE = 0x5056_060e, c"Finish Capture";
    H_DESC_CAPTURE = 0x5056_060f, c"Records up to 30 seconds. Shift+F3 starts or stops a capture during play.";
    H_OPT_DIAG = 0x5056_0609, c"Save Diagnostics";
    H_DESC_DIAG = 0x5056_060a, c"Writes system and settings details to pengvin-menu.log.";
    H_DIS_NEED_DLSS_ACTIVE = 0x5056_0704, c"Requires NVIDIA DLSS.";
    H_DIS_NEED_FSR = 0x5056_0705, c"Requires AMD FSR.";
    H_DIS_BUILTIN_FIXED = 0x5056_0709, c"Requires upscaling.";
    H_DIS_NR_SETUP = 0x5056_0720, c"Install DLSSNR-AMD in Graphics Components and restart.";
    H_DIS_NR_GPU = 0x5056_0721, c"Requires an AMD Radeon RX 9000 card on RADV.";
    H_DIS_NR_ORIGINAL = 0x5056_0722, c"Requires an optimized model.";
    H_DIS_NR_UPDATE = 0x5056_0723, c"Update DLSSNR-AMD in Graphics Components and restart.";
    H_DIS_FSR3_2X_ONLY = 0x5056_070b, c"This provider adds one frame per rendered frame.";
    H_DIS_UPS_OFF = 0x5056_070c, c"Requires upscaling.";
    H_DIS_NEED_NO_RECONSTRUCTION = 0x5056_0729, c"DLSS Ray Reconstruction already does this.";
    H_DIS_NEED_FSR4 = 0x5056_0718, c"Requires AMD FSR 4.";
    H_DIS_NEED_XEFG = 0x5056_0719, c"Requires Intel XeFG.";
    H_DIS_NEED_TAAU = 0x5056_071a, c"Requires Built-in TAAU.";
    H_DIS_FSR_NOT_PACED = 0x5056_071b, c"Requires 3x, or Paced FSR 2x in the PengVIn launcher.";
    H_DIS_FRAME_GEN = 0x5056_070f, c"Choose FSR, DLSS or XeSS upscaling.";
    H_DIS_UPS_ACTIVE_AA = 0x5056_070d, c"Controlled by the upscaler.";
}

/// Why a row is locked until another setting is on, naming that setting as its own row does.
macro_rules! required_settings {
    ($($name:ident = $id:literal, $key:literal, $state:literal;)+) => {
        $(const $name: u32 = $id;)+

        fn required_setting(hash: u32) -> Option<String> {
            let (key, state) = match hash {
                $($name => ($key, $state),)+
                _ => return None,
            };
            Some(format!("Requires {}{state}.", crate::settings::title(key)))
        }
    };
}

required_settings! {
    H_DIS_PERF_HUD_OFF = 0x5056_0712, "display.perf_hud", "";
    H_DIS_NEED_MBLUR = 0x5056_0708, "graphics.motion_blur", "";
    H_DIS_FG_OFF = 0x5056_070a, "display.frame_generation", "";
    H_DIS_NEED_RT = 0x5056_0724, "display.ray_tracing", "";
    H_DIS_NEED_REGENERATION = 0x5056_0725, "display.ray_regeneration", "";
    H_DIS_NEED_FULL_REFLECTIONS = 0x5056_0726, "display.full_reflections", "";
    H_DIS_NEED_REFLECTIONS = 0x5056_0727, "display.ray_traced_reflections", "";
    H_DIS_NEED_GLASS = 0x5056_0728, "display.window_glass", "";
    H_DIS_NEED_PAINT = 0x5056_0730, "display.car_paint", "";
    H_DIS_NEED_RT_CUSTOM = 0x5056_0711, "display.ray_tracing", " set to Custom";
}

/// The strings the title keeps a pointer to beyond the static table: one copy of each text, never moved or freed.
static TEXTS: Mutex<BTreeSet<&'static [u8]>> = Mutex::new(BTreeSet::new());

fn intern(text: &str) -> &'static [u8] {
    let mut texts = TEXTS.lock().unwrap_or_else(|e| e.into_inner());
    let bytes = [text.as_bytes(), b"\0"].concat();
    if let Some(&kept) = texts.get(bytes.as_slice()) {
        return kept;
    }
    let kept: &'static [u8] = Box::leak(bytes.into_boxed_slice());
    texts.insert(kept);
    kept
}

fn leak_cstr(s: String) -> &'static [u8] {
    let mut b = s.into_bytes();
    b.push(0);
    Box::leak(b.into_boxed_slice())
}

/// A graphics row's description hash: the row in the low byte, its value above, so a new value is a new hash.
fn graphics_desc(sid: u32, selected: usize) -> u32 {
    H_GFX_DESC | (selected as u32 & 0xff) << 8 | (sid - FIRST_SID)
}

/// The base of a graphics string hash and the group or row it names; none for a description of no list entry.
fn graphics_hash(hash: u32) -> Option<(u32, u32)> {
    let (base, low) = (hash & 0xffff_0000, hash & 0xffff);
    match base {
        H_GFX_DESC => (low >> 8 < GFX_MAX_CHOICES).then_some((base, low & 0xff)),
        _ => Some((base, low)),
    }
}

/// The name and the description the setting `key` declares, as the title reads text.
fn setting_words(key: &str) -> Option<[&'static [u8]; 2]> {
    static WORDS: OnceLock<HashMap<String, [&'static [u8]; 2]>> = OnceLock::new();
    let words = WORDS.get_or_init(|| {
        graphics::entries(&crate::settings::Settings::default()).into_iter().map(|entry| (entry.key, [leak_cstr(entry.title), leak_cstr(entry.help.to_owned())])).collect()
    });
    words.get(key).copied()
}

fn graphics_text(hash: u32) -> Option<&'static [u8]> {
    let (base, index) = graphics_hash(hash)?;
    let text = match base {
        H_GFX_GROUP => GROUPS.get(index as usize)?.title.to_uppercase(),
        H_GFX_TITLE => graphics::row(FIRST_SID + index)?.title,
        H_GFX_DESC => graphics::row(FIRST_SID + index)?.help,
        H_SECTION => tabs::section_title(index as usize)?,
        _ => return None,
    };
    Some(intern(&text))
}

pub(super) fn placed(key: &str) -> bool {
    tabs::settings().any(|setting| setting.keys().contains(&key))
}

fn is_graphics_sid(sid: u32) -> bool {
    (FIRST_SID..FIRST_SID + (KEYS.len() + graphics::listed().len()) as u32).contains(&sid)
}

/// The text of one of the page's own title or static description hashes.
fn own_text(hash: u32) -> Option<&'static [u8]> {
    let raw = source_text(hash)?;
    match hash & 0xffff_0000 {
        0x5056_0000 | H_GFX_GROUP | H_GFX_TITLE | H_GFX_DESC | H_SECTION | save_names::TEXT => {
            Some(zh::label(raw))
        }
        _ => Some(raw),
    }
}

mod zh;

fn source_text(hash: u32) -> Option<&'static [u8]> {
    if hash == H_DESC_MARK && let Some(key) = marker::key() {
        return Some(intern(&format!("Saves this moment for a problem report you review after playing. {key} marks during play.")));
    }
    match hash & 0xffff_0000 {
        save_names::TEXT | save_names::SAVE_TITLE | save_names::SAVE_DESC => save_names::text(hash),
        mods::H_MOD_HOTKEY_TITLE_BASE => mods::mod_hotkey_title_bytes(hash),
        mods::H_MOD_TEXT_BASE => mods::mod_text_bytes(hash),
        pengvin_runtime::phone::LABEL_BASE => pengvin_runtime::phone::label(hash),
        0x5056_0000 => gameplay_fov::text(hash).or_else(|| required_setting(hash)).map(|text| intern(&text)).or_else(|| built_in(hash)),
        _ => graphics_text(hash),
    }
}

struct AboutStrings {
    ver_desc: &'static [u8],
    build_desc: &'static [u8],
    title_desc: &'static [u8],
    gpu_desc: &'static [u8],
}

static ABOUT_STRINGS: OnceLock<AboutStrings> = OnceLock::new();

fn about_strings() -> &'static AboutStrings {
    ABOUT_STRINGS.get_or_init(|| {
        let ver_desc = leak_cstr(format!("PengVIn {}", env!("CARGO_PKG_VERSION")));
        let build_desc = leak_cstr(format!(
            "{GIT_HASH} ({COMMIT_DATE})\n{} {}",
            std::env::consts::OS,
            std::env::consts::ARCH,
        ));
        let title_desc = leak_cstr(pengvin_gpu::console::current().name().to_owned());
        let gpu_desc = leak_cstr(gpu_caps::get().adapter_name.clone());

        AboutStrings {
            ver_desc,
            build_desc,
            title_desc,
            gpu_desc,
        }
    })
}

static GAME_BASE: AtomicUsize = AtomicUsize::new(0);
static PENGVIN_PAGE_ACTIVE: AtomicBool = AtomicBool::new(false);
static SETTINGS_ACCEPT_APP: AtomicUsize = AtomicUsize::new(0);
static ACTIVE_TAB_ID: AtomicU32 = AtomicU32::new(0);
static PENDING_UI_REFRESH: AtomicBool = AtomicBool::new(false);
static PENDING_INFO_REFRESH: AtomicBool = AtomicBool::new(false);
/// Updates left until the steppers are pushed again, restarted by every new row binding; 0 when none is due.
static REPOLL_IN: AtomicU32 = AtomicU32::new(0);
// A bound row's value is labelled only once its title is read and its widget laid out: push it again, then once more.
const REPOLL_PASS_UPDATES: u32 = 4;
static PAGE_OPEN_COUNT: AtomicU64 = AtomicU64::new(0);

/// Whether the PengVIn page shows its Saves tab.
pub(super) fn on_saves_tab() -> bool {
    PENGVIN_PAGE_ACTIVE.load(Ordering::Acquire) && ACTIVE_TAB_ID.load(Ordering::Acquire) == save_names::TAB_ID
}

static ORIG_ON_EXIT: AtomicUsize = AtomicUsize::new(0);
static ORIG_UPDATE: AtomicUsize = AtomicUsize::new(0);
static ORIG_CTEXT_GET: AtomicUsize = AtomicUsize::new(0);
static ORIG_UIFLOW_TRIGGER: AtomicUsize = AtomicUsize::new(0);
/// The pause menu's flow, as it last opened Settings (which the PengVIn entry opens too).
static PAUSE_FLOW: AtomicUsize = AtomicUsize::new(0);
/// The pause menu's Settings event, and the event B sends it to close.
const PAUSE_SETTINGS_EVENT: u32 = 0x0fd0_408d;
const PAUSE_CLOSE_EVENT: u32 = 0xde14_2807;

/// Closes the pause menu as B on it does; false when the title did not take the event.
pub(super) fn close_pause_menu() -> bool {
    let flow = PAUSE_FLOW.load(Ordering::Acquire);
    let orig = ORIG_UIFLOW_TRIGGER.load(Ordering::Acquire);
    if flow < 0x10000 || orig == 0 || !super::menu::pause_is_open() {
        return false;
    }
    let trigger: extern "win64" fn(usize, u32) -> u8 = unsafe { std::mem::transmute(orig) };
    trigger(flow, PAUSE_CLOSE_EVENT) != 0
}
static ORIG_POPULATE_TABS: AtomicUsize = AtomicUsize::new(0);
static ORIG_POPULATE_FOR_TAB: AtomicUsize = AtomicUsize::new(0);
static ORIG_RESTORE_FOCUSED: AtomicUsize = AtomicUsize::new(0);
static ORIG_RESTORE_ALL_UI: AtomicUsize = AtomicUsize::new(0);
static ORIG_RESTORE_TAB_UI: AtomicUsize = AtomicUsize::new(0);
static ORIG_RESTORE_ALL_CONFIRM: AtomicUsize = AtomicUsize::new(0);
static ORIG_RESTORE_ALL: AtomicUsize = AtomicUsize::new(0);
static ORIG_RESTORE_SINGLE: AtomicUsize = AtomicUsize::new(0);

/// Indexed by `vm + 0x1b70`, the focused 0-based row index.
static ACTIVE_TAB_ITEMS: Mutex<Vec<(u32, usize, ItemKind)>> = Mutex::new(Vec::new());

pub fn is_active() -> bool {
    PENGVIN_PAGE_ACTIVE.load(Ordering::Acquire)
}

/// While a question is up, its own Back must reach the title.
fn back_asks_first() -> bool {
    if !is_active()
        || pengvin_runtime::mods::hotkey_capture_active()
        || pengvin_runtime::mods::captures(0x1b)
    {
        return false;
    }
    mods::in_mods_subview()
        || (!super::menu::confirming() && (config::output_unconfirmed() || restart::needed()))
}

pub fn enter_pengvin_page() {
    SETTINGS_ACCEPT_APP.store(0, Ordering::Release);
    let opens = PAGE_OPEN_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    draft::begin();
    graphics::reload();
    PENGVIN_PAGE_ACTIVE.store(true, Ordering::SeqCst);
    pengvin_hle::capture_settings_accept(Some(accept::capture_focused_action));
    pengvin_hle::capture_settings_rename(Some(accept::capture_focused_save));
    pengvin_hle::capture_settings_delete(Some(accept::capture_focused_save));
    pengvin_hle::capture_settings_back(Some(back_asks_first));
    super::theme::tint_background();
    super::log(&format!(
        "[PengVIn] Entering PengVIn page (open #{opens}; {})",
        config::summary()
    ));
}

pub(super) fn queue_native_action(hash: u32) -> bool {
    accept::queue(hash)
}

unsafe extern "win64" fn hk_settings_on_exit(app: usize) {
    let was_pengvin = PENGVIN_PAGE_ACTIVE.swap(false, Ordering::SeqCst);
    let restart_now = was_pengvin && restart::take_now();
    if was_pengvin {
        super::ultrawide::page_closed();
        mods::leave();
        SETTINGS_ACCEPT_APP.store(0, Ordering::Release);
        pengvin_hle::capture_settings_accept(None);
        pengvin_hle::capture_settings_rename(None);
        pengvin_hle::capture_settings_delete(None);
        super::menu::show_save_prompts(super::menu::PROMPTS_NONE, false);
        super::menu::forget_restore_all();
        save_names::forget_shown();
        pengvin_hle::capture_settings_back(None);
        config::finish_output(false);
        accept::forget();
        ACTIVE_TAB_ID.store(0, Ordering::Release);
        PENDING_UI_REFRESH.store(false, Ordering::Release);
        PENDING_INFO_REFRESH.store(false, Ordering::Release);
        REPOLL_IN.store(0, Ordering::Release);
        if let Ok(mut items) = ACTIVE_TAB_ITEMS.lock() {
            items.clear();
            items.shrink_to_fit();
        }
        rows::leave_page();
        // Reset theme tracking before `orig(app)` frees the Settings page nodes, so freed `fwuiNode` pointers are never touched.
        super::theme::on_settings_exit();
    }

    let orig: extern "win64" fn(usize) =
        unsafe { std::mem::transmute(ORIG_ON_EXIT.load(Ordering::Acquire)) };
    orig(app);

    if was_pengvin {
        draft::finish();
        let saved = config::write_back();
        if let Err(error) = restart::after_save(restart_now, saved, crate::run::restart::request) {
            super::log(&format!("menu: could not restart: {error}"));
        }
        super::log(&format!(
            "[PengVIn] Exited PengVIn page (saved_on_exit={saved}) -> stock Settings & purple background restored"
        ));
    }
}

/// Runs `edit` on row `sid`; a graphics row's new value or help is read again, the tab staying as it is.
fn edit_row<T>(sid: u32, edit: impl FnOnce() -> T) -> T {
    let shown = || is_graphics_sid(sid).then(|| graphics::row(sid)).flatten();
    let before = shown();
    let out = edit();
    if let Some((before, row)) = before.zip(shown())
        && let Ok(items) = ACTIVE_TAB_ITEMS.lock()
        && let Some(&(_, ptr, _)) = items.iter().find(|item| item.0 == sid)
        && describe_value(unsafe { &mut *(ptr as *mut PengItemHeader) }, sid, &before.help, &row)
    {
        PENDING_INFO_REFRESH.store(true, Ordering::SeqCst);
    }
    out
}

/// Points a graphics row's description at what it shows now; true when the panel has to read it again.
fn describe_value(hdr: &mut PengItemHeader, sid: u32, help_before: &str, row: &MenuRow) -> bool {
    let mut desc = graphics_desc(sid, row.selected);
    // The panel skips a hash it holds: new help under the same value takes the last one, which no list reaches.
    if row.help != help_before && desc == hdr.desc_hash {
        desc = graphics_desc(sid, GFX_MAX_CHOICES as usize - 1);
    }
    std::mem::replace(&mut hdr.desc_hash, desc) != desc
}

/// Shows every row of the open tab as the settings hold it now, after a change made outside its own widget.
pub(super) fn show_tab_in_place() {
    let snapshot: Vec<(u32, usize, ItemKind)> = ACTIVE_TAB_ITEMS.lock().map(|v| v.clone()).unwrap_or_default();
    for (sid, ptr, kind) in snapshot {
        if sid == 0 {
            continue;
        }
        if is_graphics_sid(sid)
            && let Some(row) = graphics::row(sid)
        {
            unsafe { (*(ptr as *mut PengItemHeader)).desc_hash = graphics_desc(sid, row.selected) };
        }
        unsafe { push_item_in_place(ptr, kind) };
    }
    PENDING_INFO_REFRESH.store(true, Ordering::SeqCst);
}

fn restore_focused_item(vm: usize, tag: &str) {
    if pengvin_runtime::mods::hotkey_capture_active() {
        return;
    }
    let focused_idx = read32(vm + 0x1b70).unwrap_or(0) as usize;
    let entry = ACTIVE_TAB_ITEMS
        .lock()
        .ok()
        .and_then(|v| v.get(focused_idx).copied());
    if ACTIVE_TAB_ID.load(Ordering::Acquire) == TAB_MODS_ID {
        if let Some(entry) = entry {
            mods::restore_focused(entry, tag);
        }
        return;
    }
    if let Some((sid, ptr, kind)) = entry
        && sid != 0 {
            edit_row(sid, || draft::reset_single(sid));
            unsafe { push_item_in_place(ptr, kind) };
            sync_dependent_rows_in_place();
            super::log(&format!(
                "[PengVIn] {tag} -> reset focused row[{focused_idx}] sid={sid} in-place"
            ));
            return;
        }
    super::log(&format!(
        "[PengVIn] {tag} -> row[{focused_idx}] is not a resettable PengVIn setting"
    ));
}

fn restore_current_tab_items(tag: &str) {
    if pengvin_runtime::mods::hotkey_capture_active() {
        return;
    }
    if ACTIVE_TAB_ID.load(Ordering::Acquire) == TAB_MODS_ID {
        mods::restore_all(tag);
        return;
    }
    let snapshot: Vec<(u32, usize, ItemKind)> = ACTIVE_TAB_ITEMS
        .lock()
        .map(|v| v.clone())
        .unwrap_or_default();
    let mut reset_cnt = 0usize;
    for (sid, ptr, kind) in snapshot {
        if sid != 0 {
            edit_row(sid, || draft::reset_single(sid));
            unsafe { push_item_in_place(ptr, kind) };
            reset_cnt += 1;
        }
    }
    sync_dependent_rows_in_place();
    super::log(&format!(
        "[PengVIn] {tag} -> reset {reset_cnt} setting(s) on active PengVIn tab in-place (other tabs & official GTA VI settings untouched)"
    ));
}

unsafe extern "win64" fn hk_restore_focused(vm: usize) {
    if PENGVIN_PAGE_ACTIVE.load(Ordering::Acquire) {
        restore_focused_item(vm, "RESTORE DEFAULT (X/F)");
        return;
    }
    if super::menu::pause_is_open() {
        tracing::debug!(target: "pengvin_menu", "Stock settings: restore focused callback");
    }
    let orig: extern "win64" fn(usize) =
        unsafe { std::mem::transmute(ORIG_RESTORE_FOCUSED.load(Ordering::Acquire)) };
    orig(vm);
}

unsafe extern "win64" fn hk_restore_all_ui(vm: usize) {
    if PENGVIN_PAGE_ACTIVE.load(Ordering::Acquire) {
        restore_current_tab_items("RESTORE TAB (Space/Y)");
        return;
    }
    if super::menu::pause_is_open() {
        tracing::debug!(target: "pengvin_menu", "Stock settings: restore all UI callback");
    }
    let orig: extern "win64" fn(usize) =
        unsafe { std::mem::transmute(ORIG_RESTORE_ALL_UI.load(Ordering::Acquire)) };
    orig(vm);
}

/// Restore Tab action (`0x23accd0`) -> resets ONLY settings on the current PengVIn tab!
unsafe extern "win64" fn hk_restore_tab_ui(vm: usize) {
    if PENGVIN_PAGE_ACTIVE.load(Ordering::Acquire) {
        restore_current_tab_items("RESTORE TAB");
        return;
    }
    if super::menu::pause_is_open() {
        tracing::debug!(target: "pengvin_menu", "Stock settings: restore tab UI callback");
    }
    let orig: extern "win64" fn(usize) =
        unsafe { std::mem::transmute(ORIG_RESTORE_TAB_UI.load(Ordering::Acquire)) };
    orig(vm);
}

unsafe extern "win64" fn hk_restore_all_confirm(vm: usize) {
    if PENGVIN_PAGE_ACTIVE.load(Ordering::Acquire) {
        restore_current_tab_items("RESTORE ALL CONFIRM (Space)");
        return;
    }
    let orig: extern "win64" fn(usize) =
        unsafe { std::mem::transmute(ORIG_RESTORE_ALL_CONFIRM.load(Ordering::Acquire)) };
    orig(vm);
}

unsafe extern "win64" fn hk_restore_all(vm: usize) {
    if PENGVIN_PAGE_ACTIVE.load(Ordering::Acquire) {
        restore_current_tab_items("RESTORE ALL (Tab)");
        return;
    }
    let orig: extern "win64" fn(usize) =
        unsafe { std::mem::transmute(ORIG_RESTORE_ALL.load(Ordering::Acquire)) };
    orig(vm);
}

unsafe extern "win64" fn hk_restore_single(vm: usize) {
    if PENGVIN_PAGE_ACTIVE.load(Ordering::Acquire) {
        restore_focused_item(vm, "RESTORE DEFAULT");
        return;
    }
    let orig: extern "win64" fn(usize) =
        unsafe { std::mem::transmute(ORIG_RESTORE_SINGLE.load(Ordering::Acquire)) };
    orig(vm);
}

/// Focus has no callback we hook, so this samples it four times a second while the page is open and logs only moves.
fn probe_focused_row(app: usize) {
    static LAST: Mutex<(u32, i32, Option<std::time::Instant>)> = Mutex::new((0, -1, None));
    let now = std::time::Instant::now();
    let Ok(mut last) = LAST.lock() else { return };
    if last.2.is_some_and(|at| now.duration_since(at) < std::time::Duration::from_millis(250)) {
        return;
    }
    let tab = ACTIVE_TAB_ID.load(Ordering::Relaxed);
    let Some(focus) = read32(app + SETTINGS_VM + SETTINGS_VM_FOCUSED_ROW).map(|v| v as i32) else { return };
    if last.0 == tab && last.1 == focus {
        return;
    }
    *last = (tab, focus, Some(now));
    drop(last);
    let entry = ACTIVE_TAB_ITEMS
        .lock()
        .ok()
        .and_then(|items| usize::try_from(focus).ok().and_then(|i| items.get(i).copied()));
    let (title, action) = entry.map_or((0, 0), |(_, ptr, _)| {
        (read32(ptr + 0x1c).unwrap_or(0), read32(ptr + 0x2c).unwrap_or(0))
    });
    tracing::debug!(
        target: "pengvin_menu",
        tab = format_args!("{tab:#x}"),
        focus,
        title = format_args!("{title:#x}"),
        action = format_args!("{action:#x}"),
        "Pause menu: focused row"
    );
}

static LIVE_STATE: AtomicU32 = AtomicU32::new(0);
static LIVE_TEXT: AtomicU32 = AtomicU32::new(0);

/// What the rows of the open tab are built from: a change rebuilds the tab, which puts the focus back on its first
/// row, so only what adds, removes or retitles a row is here. Run Benchmark checks again when pressed.
fn live_state() -> u32 {
    1 | ((draft::window_mode() as u32) << 1)
        | (u32::from(pengvin_gpu::light::capturing()) << 5)
        | (u32::from(marker::marked()) << 6)
        | (u32::from(marker::recording()) << 7)
        | (u32::from(pengvin_gpu::frame_generation_can_run()) << 2)
        | (u32::from(config::frame_generation()) << 3)
}

/// What the descriptions are built from (VSync's advice): a change re-reads them and keeps the focus.
fn live_text() -> u32 {
    let vsync = pengvin_gpu::vk::swapchain::vsync_advice_context();
    let fixed_hz = match vsync.refresh {
        pengvin_gpu::vk::swapchain::RefreshSupport::Fixed(Some(hz)) => hz.min(0xFFFF),
        pengvin_gpu::vk::swapchain::RefreshSupport::Fixed(None) => 0xFFFF,
        pengvin_gpu::vk::swapchain::RefreshSupport::Unknown
        | pengvin_gpu::vk::swapchain::RefreshSupport::Variable => 0,
    };
    1 | ((draft::window_mode() as u32) << 1)
        | (u32::from(pengvin_gpu::light::capturing()) << 5)
        | (u32::from(pengvin_gpu::frame_generation_can_run()) << 2)
        | (u32::from(config::frame_generation()) << 3)
        | (u32::from(draft::display_changed() || draft::picked_lod_scale()) << 4)
        | (u32::from(vsync.wayland_mailbox) << 6)
        | (fixed_hz << 7)
}

unsafe extern "win64" fn hk_settings_update(app: usize) {
    let orig: extern "win64" fn(usize) =
        unsafe { std::mem::transmute(ORIG_UPDATE.load(Ordering::Acquire)) };
    orig(app);
    save_names::run_pending();
    accept::dispatch(app);
    if PENGVIN_PAGE_ACTIVE.load(Ordering::Acquire) {
        super::menu::fit_restore_all(on_saves_tab());
        if pengvin_hle::take_settings_back_press() {
            if mods::in_mods_subview() {
                mods::show_root();
            } else {
                super::menu::on_settings_back();
            }
        }
        if tracing::enabled!(target: "pengvin_menu", tracing::Level::DEBUG) {
            probe_focused_row(app);
        }
        let live = live_state();
        let previous = LIVE_STATE.swap(live, Ordering::Relaxed);
        if previous != 0 && previous != live {
            PENDING_UI_REFRESH.store(true, Ordering::SeqCst);
        }
        let text = live_text();
        let previous = LIVE_TEXT.swap(text, Ordering::Relaxed);
        if previous != 0 && previous != text {
            PENDING_INFO_REFRESH.store(true, Ordering::SeqCst);
        }
        if ACTIVE_TAB_ID.load(Ordering::Acquire) == TAB_MODS_ID
            && pengvin_runtime::mods::live().is_some_and(|m| m.take_settings_dirty())
        {
            mods::sync_or_refresh_mods_tab();
        }
        let reread = PENDING_INFO_REFRESH.swap(false, Ordering::SeqCst);
        if save_names::REFRESH.swap(false, Ordering::SeqCst) {
            PENDING_UI_REFRESH.store(true, Ordering::SeqCst);
        }
        if PENDING_UI_REFRESH.swap(false, Ordering::SeqCst) {
            let base = GAME_BASE.load(Ordering::Relaxed);
            let select_tab: extern "win64" fn(usize) =
                unsafe { std::mem::transmute(base + FN_SELECT_TAB_RVA) };
            select_tab(app + 0x80);
            super::log("[PengVIn] Refreshed active PengVIn tab");
        } else if let Ok(left) = REPOLL_IN.try_update(Ordering::AcqRel, Ordering::Acquire, |n| n.checked_sub(1))
            && (left - 1).is_multiple_of(REPOLL_PASS_UPDATES)
        {
            unsafe { item::repoll_active_tab_steppers() };
        }
        if reread {
            swap_noted_hashes();
            let base = GAME_BASE.load(Ordering::Relaxed);
            let refresh_info: extern "win64" fn(usize) =
                unsafe { std::mem::transmute(base + FN_REFRESH_INFO_RVA) };
            refresh_info(app + SETTINGS_VM);
        }
        rows::sync_totals(true);
    }
}

/// Gives every row with a note its other description hash, since the panel skips a hash it holds.
fn swap_noted_hashes() {
    let Ok(items) = ACTIVE_TAB_ITEMS.lock() else { return };
    for &(_, ptr, _) in items.iter() {
        let hdr = unsafe { &mut *(ptr as *mut PengItemHeader) };
        let noted = |setting: &tabs::Setting| setting.note.is_some() && setting.desc.hash() == hdr.desc_hash & !OTHER_HASH;
        if tabs::settings().any(noted) {
            hdr.desc_hash ^= OTHER_HASH;
        }
    }
}

fn described(hash: u32) -> Option<*const u8> {
    let setting = tabs::settings().find(|setting| setting.desc.hash() == hash)?;
    let note = setting.note.and_then(|note| note());
    let pinned = setting.keys().iter().any(|key| config::pinned(key));
    focused_help(setting, note, pinned).map(|text| intern(&zh::translate(&text)).as_ptr())
}

fn focused_help(setting: &tabs::Setting, note: Option<String>, pinned: bool) -> Option<String> {
    use crate::graphics_ui;

    let key = *setting.keys().first()?;
    let native = own_text(setting.desc.hash())
        .and_then(|text| std::str::from_utf8(text.strip_suffix(b"\0").unwrap_or(text)).ok())
        .unwrap_or("");
    let impact = graphics::impact_help(key, native);
    let mut notes = Vec::new();
    if graphics_ui::next_launch(key) {
        notes.push(graphics_ui::NEXT_LAUNCH.to_owned());
    }
    notes.extend(note);
    if pinned {
        notes.push(graphics::PINNED_NOTE.to_owned());
    }
    help_with_notes(impact.as_deref().unwrap_or(native), &notes).or(impact)
}

/// A row's help, then its notes, one per line; `None` without notes, so the help shows as it is.
fn help_with_notes(help: &str, notes: &[String]) -> Option<String> {
    if notes.is_empty() {
        return None;
    }
    Some(std::iter::once(help).filter(|help| !help.is_empty()).chain(notes.iter().map(String::as_str)).collect::<Vec<_>>().join("\n"))
}

unsafe extern "win64" fn hk_ctext_get(ctx: usize, hash: u32, flag: u32) -> *const u8 {
    if hash & 0xffff_0000 == accept::H_BENCHMARK_REASON_BASE
        && let Some(reason) = accept::benchmark_reason_text(hash)
    {
        return reason;
    }
    let hash = if hash & (0xffff_0000 | OTHER_HASH) == 0x5056_0000 | OTHER_HASH { hash & !OTHER_HASH } else { hash };
    if (hash & 0xffff_0000) == 0x5056_0000 {
        match hash {
            H_DESC_ABOUT_VER => return about_strings().ver_desc.as_ptr(),
            H_DESC_ABOUT_BUILD => return about_strings().build_desc.as_ptr(),
            H_DESC_ABOUT_TITLE => return about_strings().title_desc.as_ptr(),
            H_DESC_ABOUT_GPU => return about_strings().gpu_desc.as_ptr(),
            _ => {
                if let Some(p) = described(hash) {
                    return p;
                }
            }
        }
    }
    if let Some(text) = own_text(hash) {
        return text.as_ptr();
    }
    if PENGVIN_PAGE_ACTIVE.load(Ordering::Acquire) && hash == SETTINGS_PAGE_HEADER_HASH {
        return PENGVIN_HEADER_CSTR.as_ptr();
    }
    let orig: extern "win64" fn(usize, u32, u32) -> *const u8 =
        unsafe { std::mem::transmute(ORIG_CTEXT_GET.load(Ordering::Acquire)) };
    orig(ctx, hash, flag)
}

unsafe extern "win64" fn hk_uiflow_trigger_event(flow: usize, event_hash: u32) -> u8 {
    if event_hash == PAUSE_SETTINGS_EVENT && super::menu::pause_is_open() {
        PAUSE_FLOW.store(flow, Ordering::Release);
    }
    let active = is_active();
    if active && accept::queue(event_hash) {
        return 1;
    }
    let orig: extern "win64" fn(usize, u32) -> u8 =
        unsafe { std::mem::transmute(ORIG_UIFLOW_TRIGGER.load(Ordering::Acquire)) };
    let result = orig(flow, event_hash);
    if active || super::menu::pause_is_open() {
        tracing::debug!(
            target: "pengvin_menu",
            flow = format_args!("{flow:#x}"),
            event = format_args!("{event_hash:#x}"),
            pengvin_page = active,
            handled = result != 0,
            "Pause menu: UIFlow::TriggerEvent"
        );
    }
    if active && config::verbose_logging() {
        super::log(&format!("[PengVIn] UIFlow::TriggerEvent(flow={flow:#x}, hash={event_hash:#x})"));
    }
    result
}

unsafe extern "win64" fn hk_populate_tabs(vm: usize) {
    if !PENGVIN_PAGE_ACTIVE.load(Ordering::Acquire) {
        let orig: extern "win64" fn(usize) =
            unsafe { std::mem::transmute(ORIG_POPULATE_TABS.load(Ordering::Acquire)) };
        orig(vm);
        return;
    }
    config::reconcile_with_gpu_caps();

    let base = GAME_BASE.load(Ordering::Relaxed);
    unsafe {
        let clear_tabs: extern "win64" fn(usize) =
            std::mem::transmute(base + FN_CLEAR_TABS_RVA);
        clear_tabs(vm + 0xed8);

        let get_db_mgr: extern "win64" fn() -> usize =
            std::mem::transmute(base + FN_GET_DB_MGR_RVA);
        let db_mgr = get_db_mgr();
        let prop_hash = TAB_RESET_PROP_HASH;
        let reset_idx: extern "win64" fn(usize, i32, usize, usize, *const u32) =
            std::mem::transmute(base + FN_RESET_TAB_IDX_RVA);
        reset_idx(vm + 0x1b6c, -1, db_mgr, vm + 0xe00, &prop_hash);

        let add_tab: extern "win64" fn(usize, *const u32, u32, u32, u32) =
            std::mem::transmute(base + FN_ADD_TAB_RVA);
        for (tab_id, title_hash) in tabs::menu_tabs(
            crate::settings::get().dev.menu_diagnostics,
            pengvin_runtime::mods::is_active(),
        ) {
            add_tab(vm, &tab_id, title_hash, title_hash, TAB_LAYOUT_LIST);
        }
    }
    super::theme::tint_background();
    if config::verbose_logging() {
        super::log("[PengVIn] Settings tabs ready");
    }
    SETTINGS_ACCEPT_APP.store(vm - SETTINGS_VM, Ordering::Release);
}

unsafe extern "win64" fn hk_populate_for_tab(items: usize, tab_id_ptr: *const u32) {
    let orig: extern "win64" fn(usize, *const u32) =
        unsafe { std::mem::transmute(ORIG_POPULATE_FOR_TAB.load(Ordering::Acquire)) };
    if !PENGVIN_PAGE_ACTIVE.load(Ordering::Acquire) {
        orig(items, tab_id_ptr);
        return;
    }
    let tab_id = if tab_id_ptr.is_null() { 0 } else { unsafe { *tab_id_ptr } };

    // Hide the tab from the input poll before native code frees its rows.
    let prev_tab = ACTIVE_TAB_ID.swap(0, Ordering::AcqRel);
    if let Ok(mut items_vec) = ACTIVE_TAB_ITEMS.lock() {
        items_vec.clear();
    }
    rows::leave_tab();
    let zero: u32 = 0;
    orig(items, &zero);
    if tab_id == 0 {
        return;
    }

    rows::enter_tab(prev_tab != tab_id);
    mods::enter_tab(prev_tab, tab_id);

    let base = GAME_BASE.load(Ordering::Relaxed);
    unsafe {
        std::ptr::write_volatile((items + 0x22c) as *mut u32, tab_id);
        LIVE_STATE.store(live_state(), Ordering::Relaxed);
        tabs::fill(base, items, tab_id);

        let finalize: extern "win64" fn(usize, *mut u32) -> u32 =
            std::mem::transmute(base + FN_FINALIZE_SECTIONS_RVA);
        let mut vis_items: u32 = 0;
        let mut total_rows = finalize(items, &mut vis_items);
        if total_rows >= 2 {
            total_rows -= 1;
        }
        let set_rows: extern "win64" fn(usize, u32) =
            std::mem::transmute(base + FN_SET_TOTAL_ROWS_RVA);
        set_rows(items, total_rows);

        let notify_cnt: extern "win64" fn(usize, u32, u32) =
            std::mem::transmute(base + FN_NOTIFY_COUNT_RVA);
        notify_cnt(items + 0x228, vis_items, 0);
    }
    ACTIVE_TAB_ID.store(tab_id, Ordering::Release);
}

/// Whether the page can display, service and finish a restart confirmation.
pub fn install(base: usize, cave_cursor: &mut usize) -> bool {
    GAME_BASE.store(base, Ordering::SeqCst);
    unsafe { item::install_vtables(base) };

    let exit = hook_vtable_slot("SettingsApp::OnExit", base + VT_SETTINGS_APP_RVA, SLOT_SETTINGS_ON_EXIT, base + FN_SETTINGS_ON_EXIT_RVA, hk_settings_on_exit as *const () as usize, &ORIG_ON_EXIT);
    let update = hook_vtable_slot("SettingsApp::Update", base + VT_SETTINGS_APP_RVA, SLOT_SETTINGS_UPDATE, base + FN_SETTINGS_UPDATE_RVA, hk_settings_update as *const () as usize, &ORIG_UPDATE);

    // On the detour chains, so a mod's own link on the title's text lookup runs before PengVIn's.
    let text = match pengvin_runtime::mods::chain_builtin_detour(
        base + FN_CTEXT_GET_RVA,
        &[0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x40],
        hk_ctext_get as *const () as usize,
        &ORIG_CTEXT_GET,
    ) {
        Ok(()) => true,
        Err(why) => {
            super::log(&format!("hook CText::Get: not chained at {:#x}: {why}", base + FN_CTEXT_GET_RVA));
            false
        }
    };
    hook_inline_n("UIFlow::TriggerEvent", base + FN_UIFLOW_TRIGGER_EVENT_RVA, &[0x56, 0x57, 0x48, 0x83, 0xec, 0x28], hk_uiflow_trigger_event as *const () as usize, &ORIG_UIFLOW_TRIGGER, cave_cursor);
    hook_inline_n("SettingsVM::PopulateTabs", base + FN_POPULATE_TABS_RVA, &[0x56, 0x57, 0x48, 0x83, 0xec, 0x58], hk_populate_tabs as *const () as usize, &ORIG_POPULATE_TABS, cave_cursor);
    hook_inline_n("SettingsItems::PopulateForTab", base + FN_POPULATE_FOR_TAB_RVA, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54], hk_populate_for_tab as *const () as usize, &ORIG_POPULATE_FOR_TAB, cave_cursor);

    // Intercepts every Restore dispatcher so PengVIn never resets the title's own settings.
    hook_inline_n("SettingsVM::RestoreFocused", base + FN_RESTORE_FOCUSED_RVA, &[0x56, 0x57, 0x48, 0x83, 0xec, 0x58], hk_restore_focused as *const () as usize, &ORIG_RESTORE_FOCUSED, cave_cursor);
    hook_inline_n("SettingsVM::RestoreAllUI", base + FN_RESTORE_ALL_UI_RVA, &[0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x30], hk_restore_all_ui as *const () as usize, &ORIG_RESTORE_ALL_UI, cave_cursor);
    hook_inline_n("SettingsVM::RestoreTabUI", base + FN_RESTORE_TAB_UI_RVA, &[0x56, 0x57, 0x48, 0x83, 0xec, 0x28], hk_restore_tab_ui as *const () as usize, &ORIG_RESTORE_TAB_UI, cave_cursor);
    hook_inline_n("SettingsVM::RestoreAllConfirm", base + FN_RESTORE_ALL_CONFIRM_RVA, &[0x56, 0x48, 0x83, 0xec, 0x50, 0x48, 0x89, 0xce], hk_restore_all_confirm as *const () as usize, &ORIG_RESTORE_ALL_CONFIRM, cave_cursor);
    hook_inline_n("SettingsVM::RestoreAllDefaults", base + FN_RESTORE_ALL_RVA, &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53], hk_restore_all as *const () as usize, &ORIG_RESTORE_ALL, cave_cursor);
    hook_inline_n("SettingsVM::RestoreSingleDefault", base + FN_RESTORE_SINGLE_RVA, &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53], hk_restore_single as *const () as usize, &ORIG_RESTORE_SINGLE, cave_cursor);
    exit && update && text
}
