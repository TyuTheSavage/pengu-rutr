//! Generic C-ABI (`version = 1`) host bridge for external Villain Wear extension mods loaded
//! from `/mods` by `pengvin-loader` (symbol `villain_wear_addon_v1`).
//!
//! Ships with zero extensions built in; when no extension mod is present, all queries return
//! safe SFW no-op defaults.

use std::ffi::{c_char, c_void, CString};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{LazyLock, Mutex, OnceLock, RwLock};

use cac_body_pure::addon_panel::{self as ap, PanelSpec, PanelValues};
use cac_core::addon::{AddonItem, AddonTab};
use cac_core::Gender;
use std::sync::atomic::AtomicU64;

pub const WEAR_ADDON_ABI_VERSION: u32 = 1;

pub const GENDER_ANY: u8 = 0;
pub const GENDER_FEMALE: u8 = 1;
pub const GENDER_MALE: u8 = 2;

pub const VIEW_NONE: u8 = 255;

pub const SKIN_ACTION_UNCHANGED: u8 = 0;
pub const SKIN_ACTION_REWRITE: u8 = 1;
pub const SKIN_ACTION_CHILD: u8 = 2;

const LUCIA_MODEL: u64 = 0x6b13_b6b4_3f95_9856;
const JASON_MODEL: u64 = 0xfbf1_dae4_1545_b75d;

/// Function signature exported by external Villain Wear extension `.so` modules.
pub type WearAddonInitFn = unsafe extern "C" fn(host: *const c_void, addon_dir: *const c_char) -> bool;

/// Borrowed UTF-8 string slice across the C ABI (not NUL-terminated).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct StrSlice {
    pub ptr: *const u8,
    pub len: usize,
}

unsafe impl Send for StrSlice {}
unsafe impl Sync for StrSlice {}

impl StrSlice {
    pub const EMPTY: Self = Self { ptr: std::ptr::null(), len: 0 };

    pub unsafe fn as_str<'a>(self) -> &'a str {
        if self.ptr.is_null() || self.len == 0 {
            return "";
        }
        let bytes = unsafe { std::slice::from_raw_parts(self.ptr, self.len) };
        std::str::from_utf8(bytes).unwrap_or("")
    }
}

pub type Bc7PatchFn = extern "C" fn(
    rgba_ptr: *mut u8,
    w: usize,
    h: usize,
    y0: usize,
    uv_w: usize,
    uv_h: usize,
    name_hash: u64,
    user_data: usize,
);

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CategoryDesc {
    pub name: StrSlice,
    pub chip_label: StrSlice,
    pub view: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ItemDesc {
    pub id: u32,
    pub gender: u8,
    pub category_index: u8,
    pub own_default: bool,
    pub is_preset: bool,
    pub name: StrSlice,
    pub variant: StrSlice,
    pub drawable: StrSlice,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SkinTextures {
    pub colour: u64,
    pub normal: u64,
    pub h4c: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SkinResolution {
    pub action: u8,
    pub force_base: bool,
    pub base: u32,
    pub var: u32,
    pub fallback_var: u32,
    pub drawable: u64,
    pub colour: u64,
    pub normal: u64,
    pub h4c: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveSkinEntry {
    pub base: u32,
    pub var: u32,
    pub drawable: u64,
    pub colour: u64,
    pub normal: u64,
    pub h4c: u64,
    pub child_id: u32,
}

pub type GateFn = extern "C" fn(
    model: u64,
    name_ptr: *const u8,
    name_len: usize,
    worn_ptr: *const u32,
    worn_len: usize,
    out_reason: *mut StrSlice,
) -> bool;

pub type IsPresetFn = extern "C" fn(id: u32) -> bool;
pub type IsProtectedItemFn = extern "C" fn(id: u32) -> bool;
pub type FitAnchorFn = extern "C" fn(id: u32) -> u32;

pub type CatLookupFn = extern "C" fn(
    ctx: *mut c_void,
    item: u32,
    out_buf: *mut u8,
    out_cap: usize,
) -> usize;

pub type PresetLookFn = extern "C" fn(
    preset: u32,
    body: u8,
    base_ptr: *const u32,
    base_len: usize,
    cat_ctx: *mut c_void,
    cat_lookup: CatLookupFn,
    out_look: *mut u32,
    out_look_cap: usize,
    out_look_len: *mut usize,
    out_stripped: *mut u32,
    out_stripped_cap: usize,
    out_stripped_len: *mut usize,
) -> bool;

pub type TabStripCatFn = extern "C" fn(cat_ptr: *const u8, cat_len: usize) -> bool;
pub type PreviewStripCatFn = extern "C" fn(
    preview_cat_ptr: *const u8,
    preview_cat_len: usize,
    worn_cat_ptr: *const u8,
    worn_cat_len: usize,
) -> bool;
pub type CategoryViewFn = extern "C" fn(cat_ptr: *const u8, cat_len: usize) -> u8;
pub type ResolveSkinItemFn = extern "C" fn(
    item: u32,
    var: u32,
    lower_skin: SkinTextures,
    upper_skin: SkinTextures,
    out: *mut SkinResolution,
) -> bool;
pub type WornSatisfiesItemFn = extern "C" fn(
    worn_ptr: *const u32,
    worn_len: usize,
    item: u32,
    live_skins_ptr: *const LiveSkinEntry,
    live_skins_len: usize,
) -> bool;
pub type HideUnderClothesFn = extern "C" fn(id: u32, has_upper: bool, has_lower: bool) -> bool;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TabDesc {
    pub tab_name: StrSlice,
    pub settings_toggle_label: StrSlice,
    pub settings_toggle_desc: StrSlice,
    pub model_browser_section: StrSlice,
    pub model_browser_button: StrSlice,
    pub categories: *const CategoryDesc,
    pub categories_len: usize,
    pub items: *const ItemDesc,
    pub items_len: usize,
    pub hidden_strip_ids: *const u32,
    pub hidden_strip_ids_len: usize,
    pub hidden_strip_cat: StrSlice,
    pub unlock_extra_anims: bool,
    pub gate: GateFn,
    pub is_preset: IsPresetFn,
    pub is_protected_item: IsProtectedItemFn,
    pub fit_anchor: FitAnchorFn,
    pub preset_look: PresetLookFn,
    pub tab_strip_cat: TabStripCatFn,
    pub preview_strip_cat: PreviewStripCatFn,
    pub category_view: CategoryViewFn,
    pub resolve_skin_item: ResolveSkinItemFn,
    pub worn_satisfies_item: WornSatisfiesItemFn,
    pub hide_under_clothes: HideUnderClothesFn,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SwatchPreset {
    pub name: StrSlice,
    pub rgb: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PanelValue {
    pub rgb: [u8; 3],
    pub sliders: [u8; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PanelTickOut {
    pub available: bool,
    pub sync_ui: bool,
    pub loaded_has_value: bool,
    pub loaded_value: PanelValue,
}

pub type PanelMenuTickFn = extern "C" fn(
    target_model: u64,
    is_female: bool,
    tex_enabled: bool,
    ui_has_value: bool,
    ui_value: PanelValue,
    ui_has_hover: bool,
    ui_hover: PanelValue,
    out: *mut PanelTickOut,
);

pub type PanelWearSaveFn = extern "C" fn(model: u64, has_value: bool, value: PanelValue);
pub type PanelMenuClosedFn = extern "C" fn(player_model: u64);
pub type PanelLiveModelChangedFn = extern "C" fn(player_model: u64, force_reset: bool);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PanelDesc {
    pub tab_name: StrSlice,
    pub chip_name: StrSlice,
    pub camera_view: u8,
    pub allow_male_opt_in: bool,
    pub default_hue: f32,
    pub default_value: PanelValue,
    pub swatch_header: StrSlice,
    pub presets: *const SwatchPreset,
    pub presets_len: usize,
    pub sliders: [StrSlice; 3],
    pub disabled_msg: StrSlice,
    pub unavailable_msg: StrSlice,
    pub active_label: StrSlice,
    pub idle_hint: StrSlice,
    pub male_gate_label: StrSlice,
    pub on_menu_tick: PanelMenuTickFn,
    pub on_wear_save: PanelWearSaveFn,
    pub on_menu_closed: PanelMenuClosedFn,
    pub on_live_model_changed: PanelLiveModelChangedFn,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct WearAddonHost {
    pub version: u32,
    pub data_dir: *const c_char,
    pub log: extern "C" fn(*const u8, usize),
    pub register_bc7: extern "C" fn(
        name_hash: u64,
        v_min: f32,
        v_max: f32,
        patch: Bc7PatchFn,
        user_data: usize,
    ),
    pub bump_bc7: extern "C" fn(name_hash: u64) -> bool,
    pub neutralize_material: extern "C" fn(mat_key: u32, shaders: *const u32, count: usize),
    pub register_tab: extern "C" fn(desc: *const TabDesc),
    pub register_panel: extern "C" fn(desc: *const PanelDesc) -> usize,
}

unsafe impl Send for WearAddonHost {}
unsafe impl Sync for WearAddonHost {}

// ------------------------------------------------------------------------------------------------ Internal state

#[derive(Clone)]
struct RegisteredTabHooks {
    hidden_strip_ids: Vec<u32>,
    hidden_strip_cat: String,
    preset_look: PresetLookFn,
    preview_strip_cat: PreviewStripCatFn,
    resolve_skin_item: ResolveSkinItemFn,
    worn_satisfies_item: WornSatisfiesItemFn,
    hide_under_clothes: HideUnderClothesFn,
}

#[derive(Clone, Copy)]
struct RegisteredPanelHooks {
    panel_idx: usize,
    camera_view: u8,
    allow_male_opt_in: bool,
    on_menu_tick: PanelMenuTickFn,
    on_wear_save: PanelWearSaveFn,
    on_menu_closed: PanelMenuClosedFn,
    on_live_model_changed: PanelLiveModelChangedFn,
}

static PENDING: LazyLock<Mutex<Vec<(PathBuf, WearAddonInitFn)>>> = LazyLock::new(|| Mutex::new(Vec::new()));
static SEEN_ADDONS: LazyLock<Mutex<std::collections::HashSet<usize>>> =
    LazyLock::new(|| Mutex::new(std::collections::HashSet::new()));
static ADDON_EVENT_HANDLE: AtomicU64 = AtomicU64::new(0);
static BARRIER_EVENT_HANDLE: AtomicU64 = AtomicU64::new(0);
static TAB_HOOKS: LazyLock<RwLock<Option<RegisteredTabHooks>>> = LazyLock::new(|| RwLock::new(None));
static PANEL_HOOKS: LazyLock<RwLock<Vec<RegisteredPanelHooks>>> = LazyLock::new(|| RwLock::new(Vec::new()));

fn gender_from_u8(g: u8) -> Gender {
    match g {
        GENDER_FEMALE => Gender::Female,
        GENDER_MALE => Gender::Male,
        _ => Gender::Any,
    }
}

fn gender_to_u8(g: Gender) -> u8 {
    match g {
        Gender::Female => GENDER_FEMALE,
        Gender::Male => GENDER_MALE,
        Gender::Any => GENDER_ANY,
    }
}

fn to_panel_values(v: PanelValue) -> PanelValues {
    PanelValues { rgb: v.rgb, s0: v.sliders[0], s1: v.sliders[1], s2: v.sliders[2] }
}

fn from_panel_values(v: PanelValues) -> PanelValue {
    PanelValue { rgb: v.rgb, sliders: [v.s0, v.s1, v.s2] }
}

fn to_skin_textures(t: Option<(u64, u64, u64)>) -> SkinTextures {
    match t {
        Some((colour, normal, h4c)) => SkinTextures { colour, normal, h4c },
        None => SkinTextures::default(),
    }
}

// ------------------------------------------------------------------------------------------------ Registration & init

/// Queues an external Villain Wear extension mod to be initialized once `villain_wear::install`
/// prepares its data directory and catalog (deduplicated by `init_fn` pointer).
pub fn register_addon(dir: PathBuf, init_fn: WearAddonInitFn) {
    let key = init_fn as usize;
    if key == 0 {
        return;
    }
    let mut seen = SEEN_ADDONS.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.insert(key) {
        return;
    }
    drop(seen);
    let mut g = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    g.push((dir, init_fn));
}

/// Unescapes a JSON string literal starting right after its opening `"` and returns
/// `(unescaped_text, rest_after_closing_quote)`.
fn parse_json_string(mut s: &str) -> Option<(String, &str)> {
    let mut out = String::new();
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some((out, chars.as_str())),
            '\\' => {
                let esc = chars.next()?;
                match esc {
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    '/' => out.push('/'),
                    'b' => out.push('\u{0008}'),
                    'f' => out.push('\u{000C}'),
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    'u' => {
                        let hex: String = chars.by_ref().take(4).collect();
                        if hex.len() != 4 {
                            return None;
                        }
                        let code = u32::from_str_radix(&hex, 16).ok()?;
                        out.push(char::from_u32(code)?);
                    }
                    _ => return None,
                }
            }
            other => out.push(other),
        }
        s = chars.as_str();
    }
    let _ = s;
    None
}

fn parse_addr(raw: &str) -> Option<usize> {
    let t = raw.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        usize::from_str_radix(hex, 16).ok().filter(|&v| v != 0)
    } else {
        usize::from_str_radix(t, 16)
            .or_else(|_| t.parse::<usize>())
            .ok()
            .filter(|&v| v != 0)
    }
}

/// Parses a `"villain_wear:register_addon"` event payload into `(init_fn_addr, addon_dir)`.
///
/// Supported JSON formats (required by the host event bus):
/// - Object (recommended): `{"init":"0x7f...","dir":"/path/to/addon"}` (or numeric `"init":12345`)
/// - String: `"0x7f...\t/path/to/addon"`
/// Also accepts raw `"0x7f...\t/path/to/addon"` for direct callers.
pub(crate) fn parse_addon_event_payload(payload: &str) -> Option<(usize, PathBuf)> {
    let trimmed = payload.trim();
    if let Some(inner) = trimmed.strip_prefix('"') {
        let (decoded, rest) = parse_json_string(inner)?;
        if !rest.trim().is_empty() {
            return None;
        }
        let (fn_str, dir_str) = decoded.split_once('\t')?;
        return Some((parse_addr(fn_str)?, PathBuf::from(dir_str.trim())));
    }
    if let Some(mut rest) = trimmed.strip_prefix('{') {
        let mut init_addr: Option<usize> = None;
        let mut dir = PathBuf::new();
        loop {
            rest = rest.trim_start();
            if let Some(after) = rest.strip_prefix('}') {
                if !after.trim().is_empty() {
                    return None;
                }
                break;
            }
            let key_inner = rest.strip_prefix('"')?;
            let (key, after_key) = parse_json_string(key_inner)?;
            rest = after_key.trim_start().strip_prefix(':')?.trim_start();
            if let Some(val_inner) = rest.strip_prefix('"') {
                let (val, after_val) = parse_json_string(val_inner)?;
                match key.as_str() {
                    "init" => init_addr = parse_addr(&val),
                    "dir" => dir = PathBuf::from(val.trim()),
                    _ => {}
                }
                rest = after_val.trim_start();
            } else {
                let end = rest
                    .find(|c: char| matches!(c, ',' | '}' | ' ' | '\t' | '\r' | '\n'))
                    .unwrap_or(rest.len());
                let token = &rest[..end];
                if key == "init" {
                    init_addr = token.parse::<usize>().ok().filter(|&v| v != 0);
                }
                rest = rest[end..].trim_start();
            }
            if let Some(after_comma) = rest.strip_prefix(',') {
                rest = after_comma;
            } else if !rest.starts_with('}') {
                return None;
            }
        }
        return Some((init_addr?, dir));
    }
    let (fn_str, dir_str) = trimmed.split_once('\t')?;
    Some((parse_addr(fn_str)?, PathBuf::from(dir_str.trim())))
}

/// Subscribes to `"villain_wear:register_addon"` and `"villain_wear:startup_barrier"` on the
/// host's cross-mod event bus, then emits `"villain_wear:ready"` and a 2-hop startup barrier so
/// add-ons finish registering regardless of load order before catalog/UI startup runs.
///
/// Recommended JSON payload for `"villain_wear:register_addon"`:
/// `{"init":"0x<hex_init_fn_ptr>","dir":"<addon_dir>"}`
pub fn subscribe_events(host: pengvin_mod::Host) {
    unsafe extern "C" fn on_addon_event(
        _user: usize,
        _name: pengvin_mod::Utf8,
        payload: pengvin_mod::Utf8,
    ) {
        let _ = std::panic::catch_unwind(|| {
            let Some(text) = (unsafe { payload.text(8192) }) else {
                return;
            };
            let Some((addr, dir)) = parse_addon_event_payload(text) else {
                return;
            };
            let init_fn: WearAddonInitFn = unsafe { std::mem::transmute(addr) };
            register_addon(dir, init_fn);
            if let Some(data_dir) = crate::data_dir() {
                init_registered_addons(data_dir);
            }
        });
    }
    unsafe extern "C" fn on_startup_barrier(
        _user: usize,
        _name: pengvin_mod::Utf8,
        payload: pengvin_mod::Utf8,
    ) {
        let _ = std::panic::catch_unwind(|| {
            let Some(text) = (unsafe { payload.text(32) }) else {
                return;
            };
            match text.trim() {
                "1" => {
                    if let Some(h) = crate::host() {
                        let _ = h.events().emit("villain_wear:startup_barrier", "2", 0);
                    }
                }
                "2" => {
                    crate::finish_startup_after_addons();
                }
                _ => {}
            }
        });
    }
    if let Some(handle) = host.events().subscribe("villain_wear:register_addon", on_addon_event, 0) {
        ADDON_EVENT_HANDLE.store(handle, std::sync::atomic::Ordering::Release);
    }
    if let Some(handle) =
        host.events().subscribe("villain_wear:startup_barrier", on_startup_barrier, 0)
    {
        BARRIER_EVENT_HANDLE.store(handle, std::sync::atomic::Ordering::Release);
    }
    let _ = host.events().emit(
        "villain_wear:ready",
        "",
        pengvin_mod::events::EVENT_EXCLUDE_SELF,
    );
    let _ = host.events().emit("villain_wear:startup_barrier", "1", 0);
}

pub fn shutdown() {
    let handle = ADDON_EVENT_HANDLE.swap(0, std::sync::atomic::Ordering::AcqRel);
    let barrier = BARRIER_EVENT_HANDLE.swap(0, std::sync::atomic::Ordering::AcqRel);
    if let Some(host) = crate::host() {
        if handle != 0 {
            host.events().unsubscribe(handle);
        }
        if barrier != 0 {
            host.events().unsubscribe(barrier);
        }
    }
}

/// Initializes all registered external extension mods. Must run before `load_catalog()`.
pub fn init_registered_addons(data_dir: &Path) {
    let pending: Vec<(PathBuf, WearAddonInitFn)> = {
        let mut g = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *g)
    };
    if pending.is_empty() {
        return;
    }

    // Add-ons keep a copy of the host table, so its `data_dir` must outlive this call.
    static DATA_DIR: OnceLock<CString> = OnceLock::new();
    let data_c = DATA_DIR
        .get_or_init(|| CString::new(data_dir.to_string_lossy().as_bytes()).unwrap_or_default());
    let host = WearAddonHost {
        version: WEAR_ADDON_ABI_VERSION,
        data_dir: data_c.as_ptr(),
        log: host_log,
        register_bc7: host_register_bc7,
        bump_bc7: host_bump_bc7,
        neutralize_material: host_neutralize_material,
        register_tab: host_register_tab,
        register_panel: host_register_panel,
    };

    for (dir, init_fn) in pending {
        let dir_s = dir.to_string_lossy();
        let Ok(dir_c) = CString::new(dir_s.as_bytes()) else {
            crate::log(&format!("addon_host: skipping extension dir with NUL byte: {dir_s}"));
            continue;
        };
        let ok = unsafe { init_fn((&host as *const WearAddonHost).cast::<c_void>(), dir_c.as_ptr()) };
        if ok {
            crate::log(&format!("addon_host: initialized extension mod from {dir_s}"));
        } else {
            crate::log(&format!("addon_host: extension mod init returned false ({dir_s})"));
        }
    }
}

// ------------------------------------------------------------------------------------------------ Host C-ABI callbacks

extern "C" fn host_log(ptr: *const u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    if let Ok(s) = std::str::from_utf8(bytes) {
        crate::log(s);
    }
}

extern "C" fn host_register_bc7(
    name_hash: u64,
    v_min: f32,
    v_max: f32,
    patch: Bc7PatchFn,
    user_data: usize,
) {
    if let Some(host) = crate::host() {
        let cb: pengvin_mod::gpu::CustomBc7PatchFn = unsafe { std::mem::transmute(patch) };
        unsafe {
            host.gpu_ext()
                .tex_register_custom_bc7(name_hash, v_min, v_max, cb, user_data);
        }
    }
}

extern "C" fn host_bump_bc7(name_hash: u64) -> bool {
    crate::host().is_some_and(|h| h.gpu_ext().tex_bump_custom_bc7(name_hash))
}

extern "C" fn host_neutralize_material(mat_key: u32, shaders: *const u32, count: usize) {
    if shaders.is_null() || count != 8 {
        return;
    }
    let slice = unsafe { std::slice::from_raw_parts(shaders, 8) };
    let mut arr = [0u32; 8];
    arr.copy_from_slice(slice);
    crate::mat_override::register_neutralize_material(mat_key, arr);
}

extern "C" fn host_cat_lookup(ctx: *mut c_void, item: u32, out_buf: *mut u8, out_cap: usize) -> usize {
    if ctx.is_null() || out_buf.is_null() || out_cap == 0 {
        return 0;
    }
    let f = unsafe { &mut *(ctx as *mut &mut dyn FnMut(u32) -> Option<String>) };
    let Some(cat) = f(item) else {
        return 0;
    };
    let n = cat.len().min(out_cap);
    unsafe { std::ptr::copy_nonoverlapping(cat.as_ptr(), out_buf, n) };
    n
}

fn call_preset_look(
    cb: PresetLookFn,
    preset: u32,
    body: Gender,
    base: &[u32],
    cat: &mut dyn FnMut(u32) -> Option<String>,
) -> Option<(Vec<u32>, Vec<u32>)> {
    let cap = base.len() + 32;
    let mut look = vec![0u32; cap];
    let mut stripped = vec![0u32; cap];
    let (mut look_n, mut strip_n) = (0usize, 0usize);
    let mut cat_ref: &mut dyn FnMut(u32) -> Option<String> = cat;
    let ok = cb(
        preset,
        gender_to_u8(body),
        base.as_ptr(),
        base.len(),
        (&mut cat_ref as *mut &mut dyn FnMut(u32) -> Option<String>).cast::<c_void>(),
        host_cat_lookup,
        look.as_mut_ptr(),
        look.len(),
        &mut look_n,
        stripped.as_mut_ptr(),
        stripped.len(),
        &mut strip_n,
    );
    if !ok {
        return None;
    }
    look.truncate(look_n.min(cap));
    stripped.truncate(strip_n.min(cap));
    Some((look, stripped))
}

extern "C" fn host_register_tab(desc_ptr: *const TabDesc) {
    if desc_ptr.is_null() {
        return;
    }
    let desc = unsafe { *desc_ptr };
    let label = unsafe { desc.tab_name.as_str() }.to_string();

    let raw_cats: &[CategoryDesc] = if !desc.categories.is_null() && desc.categories_len > 0 {
        unsafe { std::slice::from_raw_parts(desc.categories, desc.categories_len) }
    } else {
        &[]
    };
    let categories: Vec<(String, String)> = raw_cats
        .iter()
        .map(|c| {
            let name = unsafe { c.name.as_str() }.to_string();
            let chip = unsafe { c.chip_label.as_str() }.to_string();
            (name, chip)
        })
        .collect();

    let raw_items: &[ItemDesc] = if !desc.items.is_null() && desc.items_len > 0 {
        unsafe { std::slice::from_raw_parts(desc.items, desc.items_len) }
    } else {
        &[]
    };
    let items: Vec<AddonItem> = raw_items
        .iter()
        .map(|it| {
            let (cat, chip) = categories
                .get(it.category_index as usize)
                .cloned()
                .unwrap_or_else(|| (String::new(), String::new()));
            AddonItem {
                id: it.id,
                gender: gender_from_u8(it.gender),
                category: cat,
                chip,
                name: unsafe { it.name.as_str() }.to_string(),
                variant: unsafe { it.variant.as_str() }.to_string(),
            }
        })
        .collect();

    let hidden_strip_ids: Vec<u32> = if !desc.hidden_strip_ids.is_null() && desc.hidden_strip_ids_len > 0 {
        unsafe { std::slice::from_raw_parts(desc.hidden_strip_ids, desc.hidden_strip_ids_len) }.to_vec()
    } else {
        Vec::new()
    };
    let hidden_strip_cat = unsafe { desc.hidden_strip_cat.as_str() }.to_string();

    // Save item->category map for `AddonTab::preview_strip_cat(item_id, worn_cat)`
    let item_cats: Vec<(u32, String)> = items.iter().map(|i| (i.id, i.category.clone())).collect();

    {
        let mut g = TAB_HOOKS.write().unwrap_or_else(|e| e.into_inner());
        *g = Some(RegisteredTabHooks {
            hidden_strip_ids: hidden_strip_ids.clone(),
            hidden_strip_cat,
            preset_look: desc.preset_look,
            preview_strip_cat: desc.preview_strip_cat,
            resolve_skin_item: desc.resolve_skin_item,
            worn_satisfies_item: desc.worn_satisfies_item,
            hide_under_clothes: desc.hide_under_clothes,
        });
    }

    let gate_fn = desc.gate;
    let is_preset_fn = desc.is_preset;
    let is_protected_fn = desc.is_protected_item;
    let fit_anchor_fn = desc.fit_anchor;
    let preset_look_fn = desc.preset_look;
    let tab_strip_fn = desc.tab_strip_cat;
    let preview_strip_fn = desc.preview_strip_cat;
    let category_view_fn = desc.category_view;

    cac_core::addon::register(AddonTab {
        label,
        categories,
        items,
        hidden_strip_ids,
        unlock_extra_anims: desc.unlock_extra_anims,
        gate: Box::new(move |model, name, worn| {
            let mut reason = StrSlice::EMPTY;
            if gate_fn(model, name.as_ptr(), name.len(), worn.as_ptr(), worn.len(), &mut reason) {
                Ok(())
            } else {
                let s = unsafe { reason.as_str() };
                Err(if s.is_empty() { "Target unavailable for this add-on.".into() } else { s.into() })
            }
        }),
        is_preset: Box::new(move |id| is_preset_fn(id)),
        is_protected_item: Box::new(move |id| is_protected_fn(id)),
        fit_anchor: Box::new(move |id| fit_anchor_fn(id)),
        preset_look: Box::new(move |preset_id, worn, body, cat_of| {
            call_preset_look(preset_look_fn, preset_id, body, worn, cat_of).map(|(look, _)| look)
        }),
        tab_strip_cat: Box::new(move |cat| tab_strip_fn(cat.as_ptr(), cat.len())),
        preview_strip_cat: Box::new(move |item_id, worn_cat| {
            let Some((_, pcat)) = item_cats.iter().find(|(id, _)| *id == item_id) else {
                return false;
            };
            preview_strip_fn(pcat.as_ptr(), pcat.len(), worn_cat.as_ptr(), worn_cat.len())
        }),
        category_view: Box::new(move |cat| {
            let v = category_view_fn(cat.as_ptr(), cat.len());
            (v != VIEW_NONE).then_some(v)
        }),
    });
}

extern "C" fn host_register_panel(desc_ptr: *const PanelDesc) -> usize {
    if desc_ptr.is_null() {
        return usize::MAX;
    }
    let desc = unsafe { *desc_ptr };
    let chip = unsafe { desc.chip_name.as_str() }.to_string();
    let presets_raw: &[SwatchPreset] = if !desc.presets.is_null() && desc.presets_len > 0 {
        unsafe { std::slice::from_raw_parts(desc.presets, desc.presets_len) }
    } else {
        &[]
    };
    let presets: Vec<(String, [u8; 3])> = presets_raw
        .iter()
        .map(|p| (unsafe { p.name.as_str() }.to_string(), p.rgb))
        .collect();
    let opt_in_raw = unsafe { desc.male_gate_label.as_str() };
    let opt_in_label = if desc.allow_male_opt_in && !opt_in_raw.is_empty() {
        Some(opt_in_raw.to_string())
    } else {
        None
    };

    let mut hooks = PANEL_HOOKS.write().unwrap_or_else(|e| e.into_inner());
    let spec_id = 0x5657_0001u32.wrapping_add(hooks.len() as u32);
    let idx = ap::register_panel(PanelSpec {
        id: spec_id,
        chip,
        title_active: unsafe { desc.active_label.as_str() }.to_string(),
        title_prompt: unsafe { desc.idle_hint.as_str() }.to_string(),
        swatch_header: unsafe { desc.swatch_header.as_str() }.to_string(),
        presets,
        slider_labels: [
            unsafe { desc.sliders[0].as_str() }.to_string(),
            unsafe { desc.sliders[1].as_str() }.to_string(),
            unsafe { desc.sliders[2].as_str() }.to_string(),
        ],
        defaults: to_panel_values(desc.default_value),
        opt_in_label,
        cam_view: desc.camera_view,
        cam_dist: 1.0,
        cam_dz: 0.0,
    });

    hooks.push(RegisteredPanelHooks {
        panel_idx: idx,
        camera_view: desc.camera_view,
        allow_male_opt_in: desc.allow_male_opt_in,
        on_menu_tick: desc.on_menu_tick,
        on_wear_save: desc.on_wear_save,
        on_menu_closed: desc.on_menu_closed,
        on_live_model_changed: desc.on_live_model_changed,
    });
    idx
}

// ------------------------------------------------------------------------------------------------ Public host queries

pub fn is_loaded() -> bool {
    cac_core::addon::is_loaded()
}

pub fn unlock_extra_anims() -> bool {
    cac_core::addon::unlock_extra_anims()
}

pub fn hidden_strip_ids_for_cat(cat: &str) -> Vec<u32> {
    let g = TAB_HOOKS.read().unwrap_or_else(|e| e.into_inner());
    match g.as_ref() {
        Some(h) if !h.hidden_strip_cat.is_empty() && h.hidden_strip_cat == cat => h.hidden_strip_ids.clone(),
        _ => Vec::new(),
    }
}

pub fn preview_strip_cat(preview_cat: &str, worn_cat: &str) -> bool {
    // Copy the fn pointer out so the lock is not held during the external call (re-entrant register would deadlock).
    let cb = TAB_HOOKS.read().unwrap_or_else(|e| e.into_inner()).as_ref().map(|h| h.preview_strip_cat);
    match cb {
        Some(f) => f(preview_cat.as_ptr(), preview_cat.len(), worn_cat.as_ptr(), worn_cat.len()),
        None => false,
    }
}

pub fn preset_look(
    preset: u32,
    body: Gender,
    base: &[u32],
    cat: &mut dyn FnMut(u32) -> Option<String>,
) -> Option<(Vec<u32>, Vec<u32>)> {
    let cb = TAB_HOOKS.read().unwrap_or_else(|e| e.into_inner()).as_ref()?.preset_look;
    call_preset_look(cb, preset, body, base, cat)
}

pub fn hide_under_clothes(id: u32, has_upper: bool, has_lower: bool) -> bool {
    let cb = TAB_HOOKS.read().unwrap_or_else(|e| e.into_inner()).as_ref().map(|h| h.hide_under_clothes);
    match cb {
        Some(f) => f(id, has_upper, has_lower),
        None => false,
    }
}

pub fn resolve_skin_item(
    item: u32,
    var: u32,
    lower_skin: Option<(u64, u64, u64)>,
    upper_skin: Option<(u64, u64, u64)>,
) -> Option<SkinResolution> {
    let cb = TAB_HOOKS.read().unwrap_or_else(|e| e.into_inner()).as_ref()?.resolve_skin_item;
    let mut out = SkinResolution::default();
    if cb(item, var, to_skin_textures(lower_skin), to_skin_textures(upper_skin), &mut out)
        && out.action != SKIN_ACTION_UNCHANGED
    {
        Some(out)
    } else {
        None
    }
}

pub fn worn_satisfies_item(worn: &[u32], item: u32, live: &[LiveSkinEntry]) -> bool {
    let cb = TAB_HOOKS.read().unwrap_or_else(|e| e.into_inner()).as_ref().map(|h| h.worn_satisfies_item);
    match cb {
        Some(f) => f(worn.as_ptr(), worn.len(), item, live.as_ptr(), live.len()),
        None => false,
    }
}

pub fn panel_camera_view(panel_idx: usize) -> Option<u8> {
    let hooks = PANEL_HOOKS.read().unwrap_or_else(|e| e.into_inner());
    hooks
        .iter()
        .find(|h| h.panel_idx == panel_idx)
        .and_then(|h| (h.camera_view != VIEW_NONE).then_some(h.camera_view))
}

fn target_display_name(model: u64) -> String {
    match model {
        LUCIA_MODEL => "Lucia".into(),
        JASON_MODEL => "Jason".into(),
        _ => "This character".into(),
    }
}

pub fn panels_menu_tick(is_female: bool) {
    let hooks: Vec<RegisteredPanelHooks> = PANEL_HOOKS.read().unwrap_or_else(|e| e.into_inner()).clone();
    if hooks.is_empty() {
        return;
    }
    let model = crate::target::status().model;
    let tex_on = crate::host().is_some_and(|h| h.gpu_ext().tex_enabled());
    for h in hooks {
        let (ui_val, ui_hov) = {
            let g = ap::lock();
            match g.get(h.panel_idx) {
                Some(st) => (st.value, st.hover),
                None => continue,
            }
        };
        let mut out = PanelTickOut::default();
        (h.on_menu_tick)(
            model,
            is_female,
            tex_on,
            ui_val.is_some(),
            ui_val.map(from_panel_values).unwrap_or_default(),
            ui_hov.is_some(),
            ui_hov.map(from_panel_values).unwrap_or_default(),
            &mut out,
        );
        let mut g = ap::lock();
        if let Some(st) = g.get_mut(h.panel_idx) {
            st.enabled = tex_on;
            st.visible = out.available;
            st.opt_in_gated = h.allow_male_opt_in && !is_female;
            st.character = if out.available && model != 0 {
                Some(target_display_name(model))
            } else {
                None
            };
            if model == 0 {
                st.hover = None;
            }
            if out.sync_ui {
                st.value = out.loaded_has_value.then_some(to_panel_values(out.loaded_value));
                st.hover = None;
                st.loaded_rev = st.rev;
            }
        }
    }
}

pub fn panels_wear_save() {
    let hooks: Vec<RegisteredPanelHooks> = PANEL_HOOKS.read().unwrap_or_else(|e| e.into_inner()).clone();
    if hooks.is_empty() {
        return;
    }
    let model = crate::target::status().model;
    for h in hooks {
        let val = {
            let mut g = ap::lock();
            let Some(st) = g.get_mut(h.panel_idx) else { continue };
            st.hover = None;
            st.loaded_rev = st.rev;
            st.value
        };
        (h.on_wear_save)(
            model,
            val.is_some(),
            val.map(from_panel_values).unwrap_or_default(),
        );
    }
}

pub fn panels_menu_closed() {
    let hooks: Vec<RegisteredPanelHooks> = PANEL_HOOKS.read().unwrap_or_else(|e| e.into_inner()).clone();
    if hooks.is_empty() {
        return;
    }
    let player_model = crate::coll_dress::PLAYER_MODEL.load(Relaxed);
    {
        let mut g = ap::lock();
        for h in &hooks {
            if let Some(st) = g.get_mut(h.panel_idx) {
                st.hover = None;
                st.loaded_rev = st.rev;
            }
        }
    }
    for h in hooks {
        (h.on_menu_closed)(player_model);
    }
}

pub fn panels_sync_live_player(player_model: u64) {
    let tex_on = crate::host().is_some_and(|h| h.gpu_ext().tex_enabled());
    if player_model == 0 || !tex_on || crate::preview_copy::WANT.load(Relaxed) {
        return;
    }
    let hooks: Vec<RegisteredPanelHooks> = PANEL_HOOKS.read().unwrap_or_else(|e| e.into_inner()).clone();
    for h in hooks {
        (h.on_live_model_changed)(player_model, false);
    }
}

pub fn panels_on_player_model_changed(player_model: u64) {
    let tex_on = crate::host().is_some_and(|h| h.gpu_ext().tex_enabled());
    if player_model == 0 || !tex_on || crate::preview_copy::WANT.load(Relaxed) {
        return;
    }
    let hooks: Vec<RegisteredPanelHooks> = PANEL_HOOKS.read().unwrap_or_else(|e| e.into_inner()).clone();
    for h in hooks {
        (h.on_live_model_changed)(player_model, true);
    }
}
