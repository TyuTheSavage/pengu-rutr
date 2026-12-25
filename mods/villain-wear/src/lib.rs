//! Villain Wear ported natively to PengVIn (Linux + Vulkan, Native Mod ABI v1.1).
//! Author: Villain (Villain-GH) <https://github.com/Villain-GH>

#![allow(dead_code, non_snake_case, static_mut_refs, unsafe_op_in_unsafe_fn, clippy::all)]

pub const AUTHOR_CREDIT: &str = "Villain Wear by Villain (Villain-GH) <https://github.com/Villain-GH> — GPL-3.0-or-later. Any reuse or derivative must credit Villain (Villain-GH).";
#[used]
pub static AUTHOR_CREDIT_BYTES: &[u8] = b"Villain Wear by Villain (Villain-GH) <https://github.com/Villain-GH> - GPL-3.0-or-later\0";

mod hotkeys;
mod ident;
mod install_state;
mod input;
mod render;
mod frame;
mod guard;
#[allow(dead_code)]
mod hook;
mod live;
mod controls;
mod overlay;
mod probe;
mod probe_live;
#[allow(dead_code)]
mod fitting;
mod probe_logic;
mod parlor_logic;
mod parlor;
mod gate_feed;
mod wears;
mod pswap;
mod wears_logic;
mod config_audit_logic;
#[allow(dead_code)]
mod mem;
mod preview_copy;
mod anim_play;
mod anim_wheel;
mod coll_dress;
mod outfits;
mod outfits_logic;
mod player_wear;
mod player_wear_logic;
mod model_swap;
mod target;
mod target_logic;
mod section_cam;
mod card_capture;
mod card_capture_logic;
mod card_player;
mod card_player_logic;
mod owner_input_logic;
mod body_shape;
mod fitness;
mod face_sculpt;
mod hair_colour;
mod skin_tone;
mod skin_tone_logic;
mod tint_test;
mod strand_zones_logic;
#[allow(dead_code)]
mod hair_map_logic;
mod noon;
mod world_freeze;
mod world_freeze_logic;
mod dnd;
mod dnd_logic;
mod nails_cam_logic;
mod shop_cam_log;
mod shop_cam_logic;
mod native_trace;
#[allow(dead_code)]
mod native_trace_logic;
mod photo_spot;
mod appearance;
mod appearance_logic;
mod photo_spot_logic;
mod cam_frame;
mod vise_link;
mod dropped;
#[allow(dead_code)]
mod recolor_logic;
mod recolor_test;
mod fur_probe;
#[allow(dead_code)]
mod fur_probe_logic;
mod mat_override;
mod mask_texture;
mod eye_colour;
mod addon_host;
mod furry_aggro;
mod furry_aggro_logic;
mod nat;
mod ambient;
mod fur_hostility;
mod vehicle_gate;
mod vehicle_gate_logic;
mod fur_hostility_logic;
mod menu_calm;
mod menu_calm_logic;
mod mask_vignette;
mod mask_vignette_logic;
mod add_items;
#[allow(dead_code)]
mod add_items_logic;
mod pack_hold;
#[allow(dead_code)]
mod pack_hold_logic;
mod mesh_patch;
#[allow(dead_code)]
mod mesh_patch_logic;
mod fur_capture;
mod minimap_zoom;
mod vb_refresh;
mod people_slots;
mod characters;
mod saved_looks;
mod portrait_refresh_logic;
mod portrait_refresh;
mod nails_logic;
mod grillz_logic;
mod item_alias;
mod item_alias_sites;
mod item_tables;
mod item_tables_logic;
mod grillz;
mod garment_rgb;
mod face_mesh;
mod perf_throttle_logic;
mod usability_logic;
mod bug_report;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use cac_core::{BaseTable, Catalog};
use pengvin_mod::input::Pad;
use pengvin_mod::{Host, LogLevel, NativeMod};

/// The version in Cargo.toml (kept equal to mod.toml by a test): bump both for every release.
const VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), " (pengvin-abi-v1.1)");

#[used]
pub static VILLAIN_WEAR_ATTRIBUTION: &[u8] =
    b"Villain Wear - Copyright (c) 2026 Villain (https://github.com/Villain-GH) - GPL-3.0-or-later.\0";

pub(crate) static CATALOG: OnceLock<std::sync::Arc<Catalog>> = OnceLock::new();
pub(crate) static PROTAG_SWAP_LOADED: AtomicBool = AtomicBool::new(false);
pub(crate) static STORY_CAST: OnceLock<cac_core::story_cast::StoryCast> = OnceLock::new();
pub(crate) static GAME_BASE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub(crate) static HEIGHTS: std::sync::Mutex<Option<cac_core::height::HeightBook>> = std::sync::Mutex::new(None);
pub(crate) static PEOPLE_PIECES: OnceLock<cac_core::people::PeoplePieces> = OnceLock::new();

static HOST: OnceLock<Host> = OnceLock::new();
static DATA_DIR: OnceLock<PathBuf> = OnceLock::new();
static MOD_DIR: OnceLock<PathBuf> = OnceLock::new();
static ASSETS: OnceLock<PathBuf> = OnceLock::new();
static STOP: AtomicBool = AtomicBool::new(false);

pub(crate) fn host() -> Option<Host> {
    HOST.get().copied()
}

pub(crate) fn data_dir() -> Option<&'static Path> {
    DATA_DIR.get().map(PathBuf::as_path)
}

pub(crate) fn mod_dir() -> Option<&'static Path> {
    MOD_DIR.get().map(PathBuf::as_path)
}

pub(crate) fn assets_dir() -> Option<&'static PathBuf> {
    ASSETS.get()
}

pub(crate) fn stopping() -> bool {
    STOP.load(Ordering::Acquire)
}

/// Derives `<mods_root>` when `data_dir` follows the native loader layout
/// `<mods_root>/.pengvin/data/<mod-id>`.
pub(crate) fn mods_root_from_data_dir(data_dir: &Path) -> Option<&Path> {
    let data_parent = data_dir.parent()?;
    if data_parent.file_name().and_then(|n| n.to_str()) != Some("data") {
        return None;
    }
    let state_parent = data_parent.parent()?;
    if state_parent.file_name().and_then(|n| n.to_str()) != Some(".pengvin") {
        return None;
    }
    state_parent.parent().filter(|p| !p.as_os_str().is_empty())
}

/// Legacy default Villain Wear folder (`~/.local/share/PengVIn/saves/villain-wear`), honored as a
/// read-only fallback so existing drop-in asset packs keep working without moving files.
fn legacy_saves_dir() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))?;
    Some(base.join("PengVIn/saves/villain-wear"))
}

/// Resolves where the optional two-part asset pack (`villain-wear-styles.tsv` and
/// `villain-wear-meshpatch/index.tsv`) lives, requiring both parts together in one folder so
/// partial files or stray configs in `mods_root` are never picked up.
pub(crate) fn asset_root_with_legacy(
    data: &Path,
    mod_dir: Option<&Path>,
    mods: Option<&Path>,
    legacy: Option<&Path>,
) -> PathBuf {
    let complete = |dir: &Path| {
        dir.join(STYLES_FILE).is_file()
            && dir.join(mesh_patch_logic::DIR).join(mesh_patch_logic::INDEX).is_file()
    };
    if complete(data) {
        return data.to_path_buf();
    }
    if let Some(m) = mod_dir {
        if complete(m) {
            return m.to_path_buf();
        }
    }
    if let Some(mods) = mods {
        if complete(mods) {
            return mods.to_path_buf();
        }
        let pack = mods.join("villain-wear-assets");
        if complete(&pack) {
            return pack;
        }
    }
    if let Some(legacy) = legacy {
        if complete(legacy) {
            return legacy.to_path_buf();
        }
    }
    data.to_path_buf()
}

fn asset_root(data: &Path, mod_dir: Option<&Path>, mods: Option<&Path>) -> PathBuf {
    let legacy = legacy_saves_dir();
    asset_root_with_legacy(data, mod_dir, mods, legacy.as_deref())
}

/// Resolves a read-only config or override file by checking `data_dir` first, then `mod_dir`.
/// Never searches `mods_root` so stray settings in the mods folder are not imported.
pub(crate) fn resolve_read_path(
    data_dir: Option<&Path>,
    mod_dir: Option<&Path>,
    name: &str,
) -> Option<PathBuf> {
    if let Some(d) = data_dir {
        let p = d.join(name);
        if p.exists() {
            return Some(p);
        }
    }
    if let Some(m) = mod_dir {
        let p = m.join(name);
        if p.exists() {
            return Some(p);
        }
    }
    data_dir.or(mod_dir).map(|d| d.join(name))
}

/// User-writable path under `host.data_dir()`.
pub(crate) fn beside(name: &str) -> Option<PathBuf> {
    DATA_DIR.get().map(|d| d.join(name))
}

/// Read-only asset / override path: checks `host.data_dir()` first, then falls back to `host.mod_dir()`.
pub(crate) fn beside_read(name: &str) -> Option<PathBuf> {
    resolve_read_path(data_dir(), mod_dir(), name)
}

/// Reads `villain-wear-render.txt` from `data_dir` or `mod_dir`, falling back to shipped
/// `release-render.txt` or the embedded default render config.
pub(crate) fn read_render_cfg() -> String {
    if let Some(path) = beside_read("villain-wear-render.txt") {
        if let Ok(text) = std::fs::read_to_string(&path) {
            return text;
        }
    }
    if let Some(path) = beside_read("release-render.txt") {
        if let Ok(text) = std::fs::read_to_string(&path) {
            return text;
        }
    }
    DEFAULT_RENDER_CONFIG.to_owned()
}

/// Registers an external Villain Wear extension `.so` initializer.
pub fn register_addon(dir: PathBuf, init_fn: addon_host::WearAddonInitFn) {
    addon_host::register_addon(dir, init_fn);
}

pub(crate) fn catalog() -> Option<&'static std::sync::Arc<Catalog>> {
    CATALOG.get()
}

pub(crate) fn catalog_category(item: u32) -> Option<String> {
    catalog()?.get(item).map(|it| {
        if it.category == "Underwear" {
            if let Some(p) = crate::probe_logic::underwear_part(&it.name) {
                return p.to_string();
            }
        }
        it.category.clone()
    })
}

pub(crate) fn no_default_var(item: u32) -> Option<u32> {
    catalog().and_then(|c| c.styles().no_default_var(item))
}

pub(crate) fn has_hat_hair(item: u32) -> bool {
    catalog().is_some_and(|c| c.styles().has_hat_hair(item))
}

const STYLES_FILE: &str = "villain-wear-styles.tsv";
const MAX_CATALOG_BYTES: u64 = 24 * 1024 * 1024;

fn read_small(path: &Path, max: u64) -> Result<String, String> {
    let len = std::fs::metadata(path).map_err(|e| e.to_string())?.len();
    if len > max {
        return Err(format!("{len} bytes is over the {max} byte limit"));
    }
    std::fs::read_to_string(path).map_err(|e| e.to_string())
}

pub(crate) fn local_timestamp() -> String {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = dur.as_secs() as libc::time_t;
    let sub = dur.subsec_millis();
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    let ok = unsafe { !libc::localtime_r(&secs, &mut tm).is_null() };
    if ok {
        let year = tm.tm_year + 1900;
        let mon = tm.tm_mon + 1;
        let day = tm.tm_mday;
        let h = tm.tm_hour;
        let m = tm.tm_min;
        let s = tm.tm_sec;
        format!("{year:04}-{mon:02}-{day:02}T{h:02}:{m:02}:{s:02}.{sub:03}")
    } else {
        let s_day = (dur.as_secs()) % 86400;
        format!(
            "1970-01-01T{:02}:{:02}:{:02}.{sub:03}",
            s_day / 3600,
            (s_day % 3600) / 60,
            s_day % 60
        )
    }
}

/// Model menu "dress as": names the story cast id for the played lead in `protagonist-swap.ini`, which the built-in
/// Protagonist Swap (`pswap`) reads again every second.
pub(crate) fn protag_swap_dress(id: Option<&str>) -> Result<&'static str, String> {
    use std::sync::atomic::Ordering::Relaxed;
    if !PROTAG_SWAP_LOADED.load(Relaxed) {
        return Err("Protagonist Swap is not loaded".into());
    }
    let lead = match overlay::edited_lead() {
        Some(cac_core::Gender::Female) => "lucia",
        Some(cac_core::Gender::Male) => "jason",
        _ => return Err("the played lead is not known yet".into()),
    };
    let index = usize::from(lead == "jason");
    crate::pswap::settings::set_by_id(index, id.unwrap_or(lead))?;
    Ok(lead)
}

pub(crate) fn builtin_data(name: &str) -> Option<&'static str> {
    match name {
        "catalog-wear.tsv" => Some(include_str!("../data/catalog-wear.tsv")),
        "catalog-models.tsv" => Some(include_str!("../data/catalog-models.tsv")),
        "catalog-basemesh.tsv" => Some(include_str!("../data/catalog-basemesh.tsv")),
        "catalog-tattoo-zones.tsv" => Some(include_str!("../data/catalog-tattoo-zones.tsv")),
        "catalog-owner-names.tsv" => Some(include_str!("../data/catalog-owner-names.tsv")),
        "catalog-people.tsv" => Some(include_str!("../data/catalog-people.tsv")),
        "catalog-people-models.tsv" => Some(include_str!("../data/catalog-people-models.tsv")),
        "villain-wear-story-cast.tsv" => Some(include_str!("../data/villain-wear-story-cast.tsv")),
        "villain-wear-furry.tsv" => Some(include_str!("../data/villain-wear-furry.tsv")),
        "villain-wear-fur-palette.tsv" => Some(include_str!("../data/villain-wear-fur-palette.tsv")),
        "villain-wear-anims.tsv" => Some(include_str!("../data/villain-wear-anims.tsv")),
        "villain-wear-unavailable.tsv" => Some(include_str!("../data/villain-wear-unavailable.tsv")),
        "villain-wear-bare.tsv" => Some(cac_core::bare::TEXT),
        "villain-wear-pack-owners.tsv" => Some(include_str!("../data/villain-wear-pack-owners.tsv")),
        "villain-wear-heights.tsv" => Some(include_str!("../data/villain-wear-heights.tsv")),
        _ => None,
    }
}

/// Reads `name` from `data_dir`, then `mod_dir`, falling back to the embedded copy so
/// Villain Wear works out of the box with zero external files on disk.
pub(crate) fn read_data_or_builtin(name: &str, max: u64) -> Option<String> {
    let builtin = builtin_data(name);
    if let Some(path) = beside_read(name) {
        if path.exists() {
            if let Ok(text) = read_small(&path, max) {
                // a shorter copy is taken for an older shipped one (data folders keep those): the built-in is newer
                if builtin.is_none_or(|b| text.len() >= b.len()) {
                    return Some(text);
                }
                log(&format!("{name}: {} is shorter than the built-in copy, the built-in is used", path.display()));
            }
        }
    }
    if name == STYLES_FILE {
        static STYLES_ZLIB: &[u8] = include_bytes!("../data/villain-wear-styles.tsv.zlib");
        const SIZE: usize = 2_527_945;
        if let Ok(raw) = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(STYLES_ZLIB, SIZE)
            && raw.len() == SIZE
            && let Ok(text) = String::from_utf8(raw)
        {
            return Some(text);
        }
    }
    builtin_data(name).map(str::to_owned)
}

pub(crate) fn read_beside(name: &str, max: u64) -> Option<Result<String, String>> {
    if let Some(path) = beside_read(name) {
        if path.exists() {
            return Some(read_small(&path, max));
        }
    }
    builtin_data(name).map(|s| Ok(s.to_owned()))
}

pub(crate) fn write_beside_atomic(name: &str, text: &str) -> bool {
    let Some(path) = beside(name) else { return false };
    let tmp = path.with_file_name(format!("{name}.new"));
    std::fs::write(&tmp, text).is_ok() && std::fs::rename(&tmp, &path).is_ok()
}

pub(crate) fn append_beside(name: &str, lines: &[String]) {
    let Some(path) = beside(name) else { return };
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        for l in lines {
            let _ = writeln!(f, "{l}");
        }
        let _ = f.flush();
    }
}

pub(crate) fn log(line: &str) {
    if let Some(h) = host() {
        h.log(LogLevel::Info, line);
    }
    let mut text = format!("{}  {line}", local_timestamp());
    // the file is written by its own thread: a game-thread hook that logs never waits on a file open (a Windows
    // virus scan can make that milliseconds); without the thread the line is written here as before
    if let Some(tx) = LOG_TX.get_or_init(|| spawn_appender("villain-wear-log", "villain-wear.log", std::time::Duration::ZERO)) {
        match tx.send(text) {
            Ok(()) => return,
            Err(back) => text = back.0,
        }
    }
    append_beside("villain-wear.log", &[text]);
}

static LOG_TX: OnceLock<Option<std::sync::mpsc::Sender<String>>> = OnceLock::new();

fn spawn_appender(thread: &str, file: &'static str, pause: std::time::Duration) -> Option<std::sync::mpsc::Sender<String>> {
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    std::thread::Builder::new()
        .name(thread.into())
        .spawn(move || {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                while let Ok(first) = rx.recv() {
                    let mut batch = vec![first];
                    while let Ok(more) = rx.try_recv() {
                        batch.push(more);
                    }
                    append_beside(file, &batch);
                    if !pause.is_zero() {
                        std::thread::park_timeout(pause);
                    }
                }
            }));
        })
        .ok()
        .map(|_| tx)
}

pub(crate) fn heights() -> cac_core::height::HeightBook {
    let Ok(mut g) = HEIGHTS.lock() else { return cac_core::height::HeightBook::new() };
    if g.is_none() {
        let b = read_data_or_builtin(cac_core::height::FILE, 4 * 1024 * 1024)
            .map(|t| cac_core::height::HeightBook::parse(&t))
            .unwrap_or_default();
        *g = Some(b);
    }
    g.clone().unwrap_or_default()
}

pub(crate) fn add_heights(measures: &[(u64, f32)]) -> usize {
    let _ = heights();
    let Ok(mut g) = HEIGHTS.lock() else { return 0 };
    let Some(b) = g.as_mut() else { return 0 };
    let n = measures.iter().filter(|(m, f)| b.set(*m, *f)).count();
    if n > 0 {
        if let Some(path) = beside(cac_core::height::FILE) {
            let tmp = path.with_extension("tsv.tmp");
            let _ = std::fs::write(&tmp, b.serialize()).and_then(|_| std::fs::rename(&tmp, &path));
        }
    }
    n
}

fn load_catalog() -> Catalog {
    let mut all = Catalog::new();
    for name in ["catalog-wear.tsv"] {
        if let Some(text) = read_data_or_builtin(name, MAX_CATALOG_BYTES) {
            match Catalog::from_tsv(&text) {
                Ok(c) => {
                    log(&format!("{name}: {} items", c.len()));
                    all.merge(c);
                }
                Err(e) => {
                    log(&format!("{name}: PARSE ERROR line {}: {}", e.line, e.what));
                }
            }
        }
    }
    if let Some(text) = read_data_or_builtin(cac_core::people::PIECES_FILE, MAX_CATALOG_BYTES) {
        // "People's Pieces" go under the worn slot the title's sweep found (people_slots.rs); the rest stay out
        let slots = read_data_or_builtin(cac_core::people::SLOTS_FILE, MAX_CATALOG_BYTES)
            .map(|t| cac_core::people::parse_slots(&t))
            .unwrap_or_default();
        if let Ok(p) = cac_core::people::load_pieces_slotted(&text, &slots, &mut all) {
            log(&format!(
                "{}: {} pieces, {} by worn slot ({} slot rows), {} unsorted",
                cac_core::people::PIECES_FILE,
                p.len(),
                p.slotted,
                slots.len(),
                p.unsorted.len()
            ));
            let _ = PEOPLE_PIECES.set(p);
        }
    }
    if let Some(text) = read_data_or_builtin("catalog-basemesh.tsv", MAX_CATALOG_BYTES) {
        if let Ok(t) = BaseTable::from_tsv(&text) {
            all.set_bases(t);
        }
    }
    let styles_text = ASSETS
        .get()
        .and_then(|root| read_small(&root.join(STYLES_FILE), MAX_CATALOG_BYTES).ok())
        .or_else(|| read_data_or_builtin(STYLES_FILE, MAX_CATALOG_BYTES));
    if let Some(text) = styles_text {
        if let Ok(t) = cac_core::StyleTable::from_tsv(&text) {
            log(&format!("{STYLES_FILE}: {} styled items", t.len()));
            all.set_styles(t);
        }
    }
    if let Some(text) = read_data_or_builtin("catalog-tattoo-zones.tsv", MAX_CATALOG_BYTES) {
        let _ = all.set_tattoo_zones(&text);
    }
    if let Some(text) = read_data_or_builtin("catalog-owner-names.tsv", MAX_CATALOG_BYTES) {
        let _ = all.set_owner_names(&text);
    }
    let fur = crate::characters::fur_list();
    let _ = all.set_unisex(&fur);
    let _ = crate::probe_logic::FUR_ITEMS.set(fur);
    if cac_core::addon::is_loaded() {
        cac_core::addon::add_to_catalog(&mut all);
        log(&format!(
            "addon: external extension tab '{}' loaded into catalog",
            cac_core::addon::tab_label().unwrap_or_default()
        ));
    }
    log(&format!("catalog: {} items in {} categories", all.len(), all.categories().len()));
    all
}

/// True while the Wear studio owns input (the menu is open).
pub fn studio_open() -> bool {
    input::hooks::studio_open()
}

static POST_ADDON_STARTED: OnceLock<()> = OnceLock::new();
static PREBOOT_OK: AtomicBool = AtomicBool::new(false);

/// Finishes catalog, overlay, and animation startup once cross-mod add-on discovery has settled.
/// Triggered via the 2-hop `"villain_wear:startup_barrier"` event during `pengvin-loader`'s
/// post-entry init drain (before the title starts), with `tick()` as a fallback safety net.
pub(crate) fn finish_startup_after_addons() {
    if !PREBOOT_OK.load(Ordering::Acquire) {
        return;
    }
    if POST_ADDON_STARTED.set(()).is_err() {
        return;
    }
    if let Some(data_dir) = DATA_DIR.get() {
        addon_host::init_registered_addons(data_dir);
    }
    let catalog = std::sync::Arc::new(load_catalog());
    let _ = CATALOG.set(catalog.clone());
    dropped::load();
    overlay::start(catalog);
    let cfg = read_render_cfg();
    let (probe_cfg, _) = probe_logic::ProbeConfig::parse(&cfg);
    anim_play::configure(&cfg, probe_cfg.preview_copy);
}

unsafe fn install(host: Host, data_dir: PathBuf) {
    let game = host.title_base();
    let _ = ASSETS.set(asset_root(&data_dir, mod_dir(), mods_root_from_data_dir(&data_dir)));
    let _ = DATA_DIR.set(data_dir.clone());
    log(AUTHOR_CREDIT);
    log(&format!(
        "Villain Wear {VERSION} starting (data_dir={}, mod_dir={})",
        data_dir.display(),
        mod_dir().map_or_else(|| "<none>".to_owned(), |p| p.display().to_string())
    ));

    cac_ui::app::set_version(env!("CARGO_PKG_VERSION"));
    GAME_BASE.store(game, Ordering::Release);
    ensure_default_render_config(&data_dir);
    PREBOOT_OK.store(true, Ordering::Release);
    addon_host::init_registered_addons(&data_dir);

    let cfg = read_render_cfg();
    overlay::register_actions(host, &cfg);
    for (line, key) in config_audit_logic::unknown_keys(&cfg) {
        log(&format!("villain-wear-render.txt line {line}: unknown key `{key}` (typo or an older build's key); ignored"));
    }
    let frame_hook_on = wears_logic::parse_flag(&cfg, "frame_hook");

    mask_texture::configure(&cfg);
    eye_colour::configure(&cfg);
    if wears_logic::parse_flag(&cfg, "npc_items") {
        item_tables::install(game);
    }
    probe_live::configure(game, &cfg, frame_hook_on);
    card_capture::configure(&cfg);
    world_freeze::configure(&cfg);
    dnd::configure(&cfg);
    preview_copy::configure_keep(&cfg);
    parlor::configure(&cfg);
    photo_spot::configure(&cfg);
    furry_aggro::configure(&cfg);
    fur_hostility::configure(&cfg);
    menu_calm::configure(&cfg);
    let builtin_swap = parse_builtin_swap(&cfg);
    if builtin_swap {
        if let Some(dir) = DATA_DIR.get() {
            pswap::start(dir.clone(), game);
            log("look swap: Protagonist Swap 2.2 built in (protagonist-swap.ini, protagonist-swap.log)");
        }
    }
    appearance::configure(&cfg, builtin_swap, builtin_swap);
    PROTAG_SWAP_LOADED.store(builtin_swap, Ordering::Relaxed);

    if let Some(Ok(text)) = read_beside(cac_core::story_cast::FILE, 1 << 20) {
        let (c, _) = cac_core::story_cast::StoryCast::parse(&text);
        let _ = STORY_CAST.set(c);
    }

    if wears_logic::parse_flag(&cfg, "probe") {
        probe::start(game);
    }
    gate_feed::start(game, wears_logic::parse_flag(&cfg, "gate_feed"), wears_logic::parse_flag(&cfg, "studio_adapter"));

    if frame_hook_on && frame::code_ready(game) {
        match frame::install(game) {
            Ok(chained) => {
                log(&format!("frame hook placed (chained={chained})"));
                probe_live::hook_result("placed", if chained { "chained" } else { "own" });
            }
            Err(e) => {
                log(&format!("frame hook NOT placed: {e}"));
                probe_live::hook_result("not_placed", &e);
            }
        }
    }

    let script_host_off = cfg.lines().any(|line| probe_logic::config_value(line, "script_host").is_some_and(|v| v.eq_ignore_ascii_case("off")));
    if script_host_off {
        log("vise_link: script host off (script_host = off in villain-wear-render.txt)");
    } else {
        vise_link::configure_skip(&cfg);
        vise_link::install_native_host(game);
    }
}

const DEFAULT_RENDER_CONFIG: &str = include_str!("../release-render.txt");

fn ensure_default_render_config(data_dir: &std::path::Path) {
    let path = data_dir.join("villain-wear-render.txt");
    if !path.exists() {
        match std::fs::write(&path, DEFAULT_RENDER_CONFIG) {
            Ok(()) => log("created default villain-wear-render.txt from release defaults"),
            Err(e) => log(&format!("could not create default villain-wear-render.txt: {e}")),
        }
    }
}

/// Whether the built-in Protagonist Swap (`pswap`) is enabled for this session.
pub(crate) fn parse_builtin_swap(cfg: &str) -> bool {
    let mut enabled = true;
    for raw in cfg.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        let Some((k, v)) = line.split_once('=') else { continue };
        let k = k.trim();
        if !k.eq_ignore_ascii_case("look_swap") && !k.eq_ignore_ascii_case("protag_swap") {
            continue;
        }
        let v = v.trim();
        if v.eq_ignore_ascii_case("off")
            || v == "0"
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("no")
        {
            enabled = false;
        } else if v.eq_ignore_ascii_case("on")
            || v == "1"
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("yes")
        {
            enabled = true;
        }
    }
    enabled
}

// ---------------------------------------------------------------- Native Mod ABI v1.1 Entrypoint

pub struct VillainWearMod {
    host: Host,
}

impl NativeMod for VillainWearMod {
    const HAS_OVERLAY: bool = false;
    const HAS_KEY_LISTENER: bool = true;
    const HAS_MOUSE_LISTENER: bool = true;
    const HAS_GAMEPAD_LISTENER: bool = true;

    fn init(host: Host) -> Result<Self, String> {
        host.memory_ext().run_guarded(|| ()).map_err(|_| "PengVIn could not enable fault recovery for this mod.")?;
        let _ = HOST.set(host);
        let data_dir = PathBuf::from(host.data_dir());
        let mod_dir = PathBuf::from(host.mod_dir());
        if !data_dir.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(&data_dir);
            let _ = DATA_DIR.set(data_dir);
        }
        if !mod_dir.as_os_str().is_empty() {
            let _ = MOD_DIR.set(mod_dir);
        }
        Ok(Self { host })
    }

    fn register(&self, host: Host) -> Result<(), String> {
        addon_host::subscribe_events(host);
        let dir = DATA_DIR
            .get()
            .cloned()
            .unwrap_or_else(|| PathBuf::from(host.data_dir()));
        hook::set_preboot(true);
        unsafe {
            install(host, dir);
        }
        hook::set_preboot(false);
        Ok(())
    }

    fn tick(&self, _frame: u32, _dt: f64, _player_ready: bool) {
        finish_startup_after_addons();
        input::hooks::block_title_if_open();
    }

    fn on_key(&self, vk: u8, down: bool, repeats: u16, modifiers: u8) -> bool {
        input::hooks::handle_key(vk, down, repeats, modifiers)
    }

    fn on_mouse(&self, buttons: u8, dx: i32, dy: i32, wheel: i32) -> bool {
        input::hooks::handle_mouse(buttons, dx, dy, wheel)
    }

    fn on_gamepad(&self, slot: u32, connected: bool, pad: &mut Pad) -> u32 {
        input::hooks::handle_gamepad(slot, connected, pad)
    }

    fn shutdown(&self) {
        STOP.store(true, Ordering::Release);
        render::dxgi_hook::uninstall();
        card_capture::shutdown();
        vise_link::shutdown();
        addon_host::shutdown();
        mat_override::shutdown();
        // their patches of the title's memory go back before the code that made them is gone
        face_mesh::unload();
        grillz::unload();
        garment_rgb::unload();
        input::hooks::on_close();
        self.host.log(LogLevel::Info, "Villain Wear stopped");
    }
}

pengvin_mod::declare_mod!(VillainWearMod);

#[cfg(test)]
mod builtin_swap_tests {
    #[test]
    fn ensure_default_render_config_seeds_once_and_preserves_existing() {
        let dir = std::env::temp_dir().join(format!(
            "villain-wear-seed-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("villain-wear-render.txt");

        super::ensure_default_render_config(&dir);
        let seeded = std::fs::read_to_string(&file).unwrap();
        assert_eq!(seeded, super::DEFAULT_RENDER_CONFIG);
        assert_eq!(
            crate::wears_logic::parse_value(&seeded, "mode").as_deref(),
            Some("canvas")
        );

        std::fs::write(&file, "mode = off\n").unwrap();
        super::ensure_default_render_config(&dir);
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "mode = off\n");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
