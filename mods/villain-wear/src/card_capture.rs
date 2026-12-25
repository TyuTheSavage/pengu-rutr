//! Title-native card captures, the title side (findings/CI-card-capture.md). Pure logic: `card_capture_logic` (driver,
//! queue, checks); storage and the browser's lookup: `cac_ui::capture_cache`; the frame copy: `render::card_grab`.
//!
//! Off unless `card_capture = on` in villain-wear-render.txt, and it also needs `probe_scene`, `probe_takeover`,
//! `preview_copy` and `section_cam` on (the copy, its dresser and the camera). With it off, existing captures are
//! still shown (the folder is read once, nothing is written) and every hook below returns after one atomic load.
//!
//! Threads and what each does here:
//! - game frame thread (`probe_live::takeover_frame`, every scene tick, 500 ms): `takeover_seen`, `takeover_event`
//!   publish what the takeover shows on the preview copy (a few atomic stores).
//! - UI thread (overlay loop, ~120 Hz): `owner_input`, `ui_tick`, `view_override`: the driver. It writes takeover picks
//!   exactly as a hover does, so the owner's next hover simply wins; it pauses on any input.
//! - Present thread: `render::card_grab::begin/record/submitted` (one box copy per asked frame).
//! - capture worker (one thread, started only when on): maps finished copies, converts and shrinks them, and stores
//!   pictures (BC1 + deflate, pack file and index). No file I/O and no image work on the title, Present or UI threads.
//! The player is never dressed: the driver only names items for the takeover, which dresses its stand-in and stops
//! itself if that is the player, and the driver works only while the stand-in is the preview copy.

use std::collections::{BTreeSet, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use cac_core::{Catalog, Gender};
use cac_ui::capture_cache as cc;

use crate::card_capture_logic as l;
use crate::owner_input_logic as oi;
use crate::probe_logic::TPhase;

/// The driver may run (config on and its prerequisites on).
static CFG: OnceLock<l::Config> = OnceLock::new();
/// Items the title never kept on the copy for a body (`l::Action::Unwearable`), from `UNWEARABLE_FILE` and this run:
/// skipped by the capture only (the browser still shows them; owner 12-11: auto_hide stays off).
static UNWEARABLE: Mutex<BTreeSet<(u32, u64)>> = Mutex::new(BTreeSet::new());
const UNWEARABLE_FILE: &str = "villain-wear-capture-unwearable.tsv";

/// `item<TAB>body` lines (hex), `#` and bad lines skipped.
fn load_unwearable() {
    let Some(Ok(text)) = crate::read_beside(UNWEARABLE_FILE, 1024 * 1024) else { return };
    let s: BTreeSet<(u32, u64)> = text
        .lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| {
            let mut f = l.split('\t');
            let item = u32::from_str_radix(f.next()?.trim(), 16).ok()?;
            let body = u64::from_str_radix(f.next()?.trim(), 16).ok()?;
            (item != 0 && body != 0).then_some((item, body))
        })
        .collect();
    if !s.is_empty() {
        crate::log(&format!("card_capture: {} items skipped as unwearable ({UNWEARABLE_FILE})", s.len()));
    }
    if let Ok(mut g) = UNWEARABLE.lock() {
        *g = s;
    }
}

/// Every item the title never kept on `body` (the menu hides them, dressing leaves them out).
pub(crate) fn unwearable_on(body: u64) -> Vec<u32> {
    UNWEARABLE.lock().map(|g| g.iter().filter(|(_, b)| *b == body).map(|(i, _)| *i).collect()).unwrap_or_default()
}

fn append_unwearable(item: u32, body: u64) {
    let Some(path) = crate::beside(UNWEARABLE_FILE) else { return };
    use std::io::Write;
    let fresh = !path.exists();
    match std::fs::OpenOptions::new().create(true).append(true).open(&path) {
        Ok(mut f) => {
            // a hand-edited file without a final newline must not swallow this line
            if !fresh && std::fs::read(&path).is_ok_and(|b| b.last().is_some_and(|c| *c != b'\n')) {
                let _ = writeln!(f);
            }
            if fresh {
                let _ = writeln!(f, "# items the title drops from the capture copy (card capture skips them; delete a line to retry)");
            }
            let _ = writeln!(f, "{item:08x}\t{body:016x}");
            crate::log(&format!("card_capture: {item:08x} unwearable for body {body:016x}: skipped from now on"));
        }
        Err(e) => crate::log(&format!("card_capture: {UNWEARABLE_FILE} not written ({e})")),
    }
}
/// Diagnostic: `card_capture_target = partner` asks for the other lead's copy once the menu is open (capture on Jason).
static TARGET_PARTNER: AtomicBool = AtomicBool::new(false);

/// The body key `takeover_seen` gets (`l::capture_body`): the copy's own model under the partner diagnostic.
pub fn capture_body(player: Option<u64>, copy_model: u64, copy_is_ours: bool, parlor: bool) -> Option<u64> {
    l::capture_body(player, copy_model, copy_is_ours, parlor, CFG.get().is_some_and(|c| c.partner))
}
/// The section view the driver wants (255 = none: the owner's section).
static VIEW: std::sync::atomic::AtomicU16 = std::sync::atomic::AtomicU16::new(u16::MAX);

// what the takeover shows, published as one snapshot by the title thread (no torn multi-atomic reads)
#[derive(Clone)]
struct Takeover {
    beat: u64,
    copy: u64,
    parlor_copy: u64,
    body: u64,
    stopped: bool,
    tk: l::Tk,
    sig: u64,
    shown_sig: u64,
    failed: Vec<u32>,
}
static TK: Mutex<Takeover> = Mutex::new(Takeover { beat: 0, copy: 0, parlor_copy: 0, body: 0, stopped: false, tk: l::Tk { state: l::TkState::Idle, since: 0, shown: 0, worn: None }, sig: 0, shown_sig: 0, failed: Vec::new() });
/// The takeover's last word is this old at most, else it is not running.
const TK_FRESH_MS: u64 = 1_500;

/// Finished frame copies, shrunk by the worker, for the driver.
static RESULTS: Mutex<Vec<l::Grab>> = Mutex::new(Vec::new());
static WORK: Mutex<VecDeque<Write>> = Mutex::new(VecDeque::new());
static WORK_CV: Condvar = Condvar::new();
static GRAB_PARAMS: Mutex<[(u32, bool, f32, f32); 4]> = Mutex::new([(0, false, 0.0, 0.0); 4]);
static UI: Mutex<Option<UiSide>> = Mutex::new(None);

enum Write {
    Card(l::Capture),
    Unwearable(u32, u64),
}

fn write(w: Write) {
    if let Ok(mut q) = WORK.lock() {
        q.push_back(w);
        WORK_CV.notify_one();
    }
}

fn wake_worker() {
    if let Ok(_g) = WORK.lock() {
        WORK_CV.notify_one();
    }
}
/// The menu's catalog, kept whatever the order of start-up: the overlay can hand it over before `configure` switched
/// capturing on (run 10, 12-10: it did, the queue was never made and capturing silently never ran).
static CATALOG: OnceLock<Arc<Catalog>> = OnceLock::new();
static OWNER_TRACK: Mutex<oi::Tracker> = Mutex::new(oi::Tracker::new_const());

struct UiSide {
    driver: l::Driver,
    /// The takeover pick as last seen or written here; any other value means the owner picked.
    last_seen: u64,
    last_input: Option<u64>,
    /// The last pick the driver wrote.
    ours: u64,
    refused: HashSet<u32>,
    fit_version: u32,
    /// The parlor plan last applied to the queue's tattoo jobs: (version, failed), None = none yet.
    parlor_plan: Option<(u32, bool)>,
    /// Nail cards on the player in the salon (`card_capture_target = player`).
    player: crate::card_player::PlayerSide,
}

fn now_ms() -> u64 {
    static T0: OnceLock<Instant> = OnceLock::new();
    T0.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// Worker thread start (lib.rs, after `probe_live::configure`). Reads the capture folder beside the DLL and installs
/// it for the browser; with `card_capture = on` and its prerequisites, opens it for writing and starts the worker.
pub fn configure(cfg_text: &str) {
    load_unwearable();
    let (cfg, warnings) = l::Config::parse(cfg_text);
    if let Some(d) = cfg.facing_turn_deg {
        crate::log(&format!("card_capture: diagnostic facing turn {d} degrees (card_capture_facing_turn_deg)"));
    }
    for w in warnings {
        crate::log(&format!("card_capture: {w}"));
    }
    // `card_capture_dir = <folder beside the DLL>` (owner 12-13): a staging folder for a retake, so the cards in use
    // are never written; promoted by hand after the checks. A plain folder name only (no path).
    let asked = crate::probe_logic::config_value(cfg_text, "card_capture_dir");
    let name = l::staging_dir(asked);
    if asked.is_some() && name.is_none() {
        // never fall back to the cards in use when a staging folder was asked for (a retake would overwrite them)
        crate::log(&format!("card_capture: card_capture_dir = {asked:?} is no plain folder name; capture stays OFF"));
        return;
    }
    let Some(dir) = crate::beside(name.as_deref().unwrap_or(cc::DIR)) else { return };
    if let Some(n) = &name {
        crate::log(&format!("card_capture: folder {n} (card_capture_dir), not {}", cc::DIR));
    }
    crate::probe_logic::SALON_CAPTURE.store(cfg.salon, Relaxed);
    if cfg.salon {
        crate::log("card_capture: salon chair mode ON (uses shop twin ped + live salon camera)");
    }
    let (probe, _) = crate::probe_logic::ProbeConfig::parse(cfg_text);
    let req = [("probe_scene", probe.scene), ("probe_takeover", probe.takeover), ("preview_copy", probe.preview_copy || cfg.salon), ("section_cam", probe.section_cam || cfg.salon)];
    let missing: Vec<&str> = req.iter().filter(|(_, on)| !on).map(|(k, _)| *k).collect();
    let run = cfg.on && missing.is_empty();
    if cfg.on && !run {
        crate::log(&format!("card_capture: on in the config but needs {} on too; captures are only shown, none taken", missing.join(", ")));
    }
    if !run {
        // read only: show what earlier runs captured (or bundled cutout cards in data dir / external ASSETS pack)
        let mut try_dirs = vec![dir.clone()];
        if name.is_none() {
            if let Some(assets_root) = crate::assets_dir() {
                let ext = assets_root.join(cc::DIR);
                if ext != dir {
                    try_dirs.push(ext);
                }
            }
        }
        for d in &try_dirs {
            match cc::CaptureCache::load_dir(d) {
                Ok((c, ld)) if !c.is_empty() => {
                    crate::log(&format!(
                        "card_capture: {} captures + {} cutouts shown from {} ({} bad lines skipped); capturing off",
                        c.len(),
                        c.cutout_len(),
                        d.display(),
                        ld.bad
                    ));
                    cc::install(Some(Arc::new(c)));
                    return;
                }
                Ok(_) => {}
                Err(e) => crate::log(&format!("card_capture: captures not read from {}: {e}", d.display())),
            }
        }
        return;
    }
    let (store, rows, ld) = match cc::Store::open(&dir) {
        Ok(s) => s,
        Err(e) => {
            crate::log(&format!("card_capture: folder not usable, capturing off: {e}"));
            return;
        }
    };
    let cache = Arc::new(cc::CaptureCache::new(&dir, rows));
    cc::install(Some(cache.clone()));
    // full-size pictures kept beside the cards until the card pack is approved (owner 12-16)
    let full = dir.join("full");
    if let Some(host) = crate::host() {
        unsafe {
            host.gpu_ext().card_grab_set_notify(Some(wake_worker_ffi), 0);
        }
    }
    let started = std::thread::Builder::new().name("vw-card-capture".into()).spawn(move || worker(store, cache, full)).is_ok();
    if !started {
        crate::log("card_capture: worker thread not started, capturing off");
        return;
    }
    if !cfg.skip.is_empty() {
        crate::log(&format!("card_capture: skipping categories matching {:?}", cfg.skip));
    }
    if cfg.only_outfits {
        crate::log("card_capture: outfits-only mode (card_capture_only = outfits); catalog items excluded");
    } else if !cfg.only.is_empty() {
        crate::log(&format!("card_capture: diagnostic, only {} items (card_capture_only)", cfg.only.len()));
    }
    if cfg.all_variations {
        crate::log("card_capture: capturing all variations per card (card_capture_all_variations = on)");
    }
    if !cfg.retake.is_empty() {
        crate::log(&format!("card_capture: retaking {:?} (card_capture_retake)", cfg.retake));
    }
    if let Some(t) = cfg.retake_since {
        crate::log(&format!("card_capture: retake keeps pictures taken since {t} (card_capture_retake_since)"));
    }
    // `card_capture_target = player` (owner 12-17): nail cards retaken on the player in the salon (card_player.rs)
    if cfg.on_player {
        crate::card_player::set_target(true);
        crate::log("card_capture: nail cards on the player under the title's salon camera (card_capture_target = player)");
    }
    if cfg.partner {
        TARGET_PARTNER.store(true, Relaxed);
        crate::log("card_capture: diagnostic, capturing on the other lead's copy (card_capture_target = partner)");
    }
    let _ = CFG.set(cfg.clone());
    make_queue(); // the catalog may already be here
    crate::log(&format!(
        "card_capture: ON, order {:?}; {} captures in {} ({} bad lines skipped); pictures {}x{} BC1+deflate; runs while the menu is open and untouched for {} s",
        cfg.order,
        cc::installed().map_or(0, |c| c.len()),
        dir.display(),
        ld.bad,
        cc::CARD_W,
        cc::CARD_H,
        cfg.idle_ms / 1000
    ));
}

/// UI thread, once at start: the queue from the catalog (catalog order; the view from the item's category).
pub fn set_catalog(catalog: &Arc<Catalog>) {
    let _ = CATALOG.set(catalog.clone());
    crate::parlor::set_catalog(catalog);
    make_queue();
}

/// Builds the driver and its queue once both the catalog and the configuration are there (either order).
fn make_queue() {
    let Some(cfg) = CFG.get() else { return };
    let Some(catalog) = CATALOG.get() else { return };
    if UI.lock().is_ok_and(|u| u.is_some()) {
        return;
    }
    // the browser's own visibility rule (cac_ui::models::build): an item no card or card strip shows (a colour-named
    // copy of a hairstyle that one_per_style folds away, and the like) gets no picture either
    let models = cac_ui::models::build(catalog);
    let shown: HashSet<u32> = models.iter().flat_map(|m| m.items.iter().copied()).collect();
    let fur_set: HashSet<u32> = crate::characters::fur_list().into_iter().collect();
    let jobs: Vec<l::Job> = catalog
        .iter_ids()
        .filter_map(|id| catalog.get(id))
        .filter(|it| shown.contains(&it.id))
        .filter(|it| !l::skipped(&it.category, &cfg.skip))
        .filter(|it| cfg.wants(it.id, false))
        // on the player in the salon only the nail cards are taken (card_capture_target = player)
        .filter(|it| !cfg.on_player || crate::card_player_logic::is_nail_category(&it.category))
        // 12-11 owner: colour-only categories get no picture; the browser shows them as colour swatches
        // (ui/src/models.rs is_colour category), so a card per hair or brow colour was wasted capture time.
        .filter(|it| !matches!(it.category.as_str(), "Hair Color" | "Facial Hair & Brow Color"))
        .map(|it| l::Job {
            item: it.id,
            // tattoos: the place's own view and side, parlor mode, one block (owner 12-11); else the category's view
            view: if matches!(it.category.as_str(), "Nails" | "Fingernails") {
                l::nails_code()
            } else if matches!(it.category.as_str(), "Toenails" | "Pedicure") {
                l::toenails_code()
            } else if crate::probe_logic::is_tattoo_category(&it.category) {
                tattoo_code(catalog, it.id, &it.category)
            } else {
                // Underwear by its finer slot: a bra at the chest, briefs at the hips, a one-piece whole (owner 12-11);
                // Bracelets/Watches by their actual wrist side; full-torso Body Chains as Upper.
                let cat = match it.category.as_str() {
                    "Underwear" => crate::probe_logic::underwear_part(&it.name).unwrap_or("Underwear"),
                    "Piercings & Earrings" => crate::probe_logic::piercing_part(&it.name).unwrap_or("Piercings & Earrings"),
                    "Bracelets" | "Watches" => crate::probe_logic::wrist_part(it.id),
                    "Necklaces & Chains" => crate::probe_logic::necklace_part(&it.name).unwrap_or("Necklaces & Chains"),
                    c => c,
                };
                // seen from the same side as in the menu (section_cam::facing_of: bags from the back, a watch from its arm)
                l::aim_code(crate::section_cam::view_index(crate::section_cam::view_of(cat)), l::facing_quadrant(crate::section_cam::facing_of(cat)))
            },
            category: it.category.clone(),
            variation: it.variant.as_deref().and_then(cc::clean_variation),
            // Fur items are unisex on both bodies (cac_core::fur), so keep them capturable on female leads too.
            gender: if fur_set.contains(&it.id) {
                0
            } else {
                match it.gender {
                    Gender::Male => 1,
                    Gender::Female => 2,
                    Gender::Any => 0,
                }
            },
            body_override: None,
        })
        .collect();
    // one picture per card: its lead variation only (owner 12-11), unless card_capture_all_variations = on
    let cards: Vec<(&[u32], &[String])> = models.iter().map(|m| (m.items.as_slice(), m.variants.as_slice())).collect();
    let mut jobs = if cfg.all_variations { jobs } else { l::lead_jobs(jobs, &cards) };
    if !cfg.on_player && !l::skipped("Animal Suits", &cfg.skip) {
        jobs.extend(cac_core::mat_override::SUIT_PRESETS.iter().filter(|p| cfg.wants(p.id, false)).map(|p| whole_job(p.id, "Animal Suits", None)));
    }
    // the player's nail cards are always retaken (card_capture_retake_since still keeps the newer ones)
    let again: HashSet<u32> = jobs.iter().filter(|j| cfg.on_player || l::skipped(&j.category, &cfg.retake)).map(|j| j.item).collect();
    let mut queue = l::Queue::new(jobs);
    mark_taken(&mut queue, cfg, |_| true, |item| again.contains(&item));
    if !again.is_empty() {
        crate::log(&format!("card_capture: {} items to retake", again.len()));
    }
    let pick = crate::fitting::pick_word();
    if let Ok(mut u) = UI.lock() {
        if u.is_none() {
            crate::log(&format!(
                "card_capture: queue of {} cards ready ({}; {} items on cards)",
                queue.len(),
                if cfg.only_outfits { "outfits only" } else if cfg.all_variations { "all variations" } else { "one per browser card" },
                shown.len()
            ));
            *u = Some(UiSide { driver: l::Driver::new(cfg.clone(), queue), last_seen: pick, last_input: None, ours: 0, refused: HashSet::new(), fit_version: u32::MAX, parlor_plan: None, player: Default::default() });
        }
    }
}

/// UI thread: the Outfits cards of the edited model (owner 12-13: "if you can make the outfits work take captures for
/// them"). They are no catalog items, so they join the queue when the title's list is read; whole view, `Outfits`
/// category (so `card_capture_skip = Outfits` still leaves them out). Keyed under `body_key` so swapped characters
/// never collide with the lead's own outfit slots.
pub fn add_outfits(ids: &[u32], body_key: u64) {
    let Some(cfg) = CFG.get().filter(|c| !c.on_player && !l::skipped(cac_core::outfits::CATEGORY, &c.skip)) else { return };
    let Ok(mut u) = UI.lock() else { return };
    let Some(side) = u.as_mut() else { return };
    let body_override = (body_key != 0).then_some(body_key);
    let jobs: Vec<l::Job> = ids
        .iter()
        .copied()
        .filter(|id| !cac_core::outfits::is_placeholder(*id) && cfg.wants(*id, true))
        .map(|id| whole_job(id, cac_core::outfits::CATEGORY, body_override))
        .collect();
    let added = side.driver.queue.replace_outfits(jobs);
    let retake = l::skipped(cac_core::outfits::CATEGORY, &cfg.retake);
    mark_taken(&mut side.driver.queue, cfg, |k| ids.contains(&k.0) && (body_key == 0 || k.2 == body_key), |_| retake);
    if added > 0 {
        crate::log(&format!("card_capture: {added} outfit cards joined the queue (body {body_key:016x})"));
    }
}

fn whole_job(item: u32, category: &str, body_override: Option<u64>) -> l::Job {
    l::Job {
        item,
        view: l::Code::from(crate::section_cam::view_index(crate::section_cam::View::Whole)),
        category: category.to_string(),
        variation: None,
        gender: 0,
        body_override,
    }
}

fn mark_taken(queue: &mut l::Queue, cfg: &l::Config, keys: impl Fn(&l::Key) -> bool, retaken: impl Fn(u32) -> bool) {
    let Some(c) = cc::installed() else { return };
    for k in c.keys().into_iter().filter(|k| keys(k)) {
        if !retaken(k.0) || cfg.retake_since.is_some_and(|s| s > 0 && c.row(k).is_some_and(|r| r.captured >= s)) {
            queue.mark_done(k);
        }
    }
}

/// UI thread: whether this tick's input is the owner using the menu (keys, pad, buttons, wheel, typing, pointer moved).
pub fn owner_input(raw: &cac_ui::presenter::RawFrame) -> bool {
    if CFG.get().is_none_or(|cfg| cfg.ignore_input) {
        return false;
    }
    let p = &raw.pointer;
    let f = oi::Frame {
        pos: p.pos,
        keys: raw.keys.len(),
        pad: raw.pad,
        compare_held: raw.compare_held,
        click: p.click || p.right_click || p.middle_click,
        button_down: p.left_down || p.right_down || p.middle_down,
        wheel: p.wheel != 0.0,
        typed: !p.typed.is_empty(),
    };
    let Ok(mut t) = OWNER_TRACK.lock() else { return false };
    let why = t.fired(&f);
    // 12-12 unattended runs ended photo sessions with owner_input and nobody there: name the field that fired
    if t.log_due(why.is_some(), now_ms()) {
        crate::log(&format!("card_capture: owner_input fired by {} pos={:?} keys={} pad={} compare={} click={} down={} wheel={} typed={}", why.unwrap_or("?"), f.pos, f.keys, f.pad, f.compare_held, f.click, f.button_down, f.wheel, f.typed));
    }
    why.is_some()
}

/// UI thread: the driver's section view instead of the owner's, while it captures.
/// The section view the driver wants (its view code's view index), None = the owner's.
/// A tattoo's view code from its place (view, side, aim bone), used by the capture's tattoo block and by the menu while
/// a tattoo is hovered (owner 12-12: lower arm, hand and leg front/back tattoos were framed by category only).
pub fn tattoo_code(catalog: &cac_core::catalog::Catalog, item: u32, category: &str) -> l::Code {
    let src = catalog.tattoo_place(item).and_then(|p| {
        cac_core::tattoo_places::PLACES
            .binary_search_by_key(&p, |x| x.0)
            .ok()
            .map(|i| cac_core::tattoo_places::PLACES[i].2)
            .or_else(|| l::unnamed_tattoo_place(p, category))
    });
    l::tattoo_aim(src, category)
}

/// The menu's framing for a hovered tattoo: (view index, parlor azimuth rad, section_cam aim word, aim override word).
pub fn tattoo_menu_frame(catalog: &cac_core::catalog::Catalog, item: u32, category: &str) -> (u8, f32, u64, u64) {
    let c = tattoo_code(catalog, item, category);
    (l::code_view(c), l::code_facing(c), l::code_aim_word(c), code_override_word(c, 0.0))
}

fn code_override_word(code: l::Code, turn: f32) -> u64 {
    match l::code_preset(code) {
        Some(p) => crate::section_cam::pack_aim_override_ext(
            p.az_deg.to_radians() + turn,
            (p.dist > 0.0).then_some(p.dist),
            p.dz,
            p.raw_bone,
        ),
        None => 0,
    }
}

pub fn view_override() -> Option<u8> {
    let v = VIEW.load(Relaxed);
    (v != u16::MAX).then_some(l::code_view(v))
}

/// The side the driver wants the section seen from (`l::code_facing`), None = the owner's.
pub fn facing_override() -> Option<f32> {
    let v = VIEW.load(Relaxed);
    (v != u16::MAX).then(|| l::code_facing(v) + turn())
}

fn turn() -> f32 {
    CFG.get().and_then(|c| c.facing_turn_deg).map_or(0.0, f32::to_radians)
}

/// UI thread, once per tick after the menu handled its input: one driver step.
/// How soon after the owner's own input a new hover counts as theirs (ms).
const HOVER_INPUT_MS: u64 = 1_000;

static OWNER_PENDING: AtomicBool = AtomicBool::new(false);

pub fn ui_tick(menu_open: bool, owner_input: bool) {
    // on the player in the salon the title's nail camera stands in for the open menu (no studio view is opened)
    let menu_open = menu_open || crate::card_player::camera_on();
    // menu closed: the pointer place goes stale (the menu/game warps the cursor to the window centre on open)
    if !menu_open {
        if let Ok(mut t) = OWNER_TRACK.lock() {
            t.menu_closed();
        }
    }
    if !is_on() {
        crate::probe_logic::CAPTURE_UPDO.store(false, Relaxed);
        // Live browsing with card_capture = off still needs bone-aimed tattoo cameras from MENU_AIM / MENU_AIM_OVERRIDE.
        let menu_aim = if menu_open { crate::section_cam::MENU_AIM.load(Relaxed) } else { 0 };
        let menu_ovr = if menu_open { crate::section_cam::MENU_AIM_OVERRIDE.load(Relaxed) } else { 0 };
        crate::section_cam::AIM.store(menu_aim, Relaxed);
        crate::section_cam::AIM_OVERRIDE.store(menu_ovr, Relaxed);
        return;
    }
    if menu_open && TARGET_PARTNER.swap(false, Relaxed) {
        crate::target::ask(crate::target::Kind::Partner);
    }
    // latched before the lock: a tick that loses the try_lock must not drop the owner's one-shot input
    if owner_input {
        OWNER_PENDING.store(true, Relaxed);
    }
    let Ok(mut g) = UI.try_lock() else { return };
    let Some(u) = g.as_mut() else { return };
    let (snap, mut failed) = match TK.try_lock() {
        Ok(mut g) => {
            let failed = std::mem::take(&mut g.failed);
            (g.clone(), failed)
        }
        Err(_) => return,
    };
    let now = now_ms();
    let mut owner = OWNER_PENDING.swap(false, Relaxed);
    if owner {
        u.last_input = Some(now);
    }
    let cur = crate::fitting::pick_word();
    if cur != u.last_seen {
        // a hover or keep went to the takeover: the owner's, and it goes ahead of the background fill. Only when the
        // owner just touched something: a card moving under a resting pointer is no hover (12-17 unattended run:
        // each one ended the photo session).
        owner = u.last_input.is_some_and(|at| now.saturating_sub(at) <= HOVER_INPUT_MS);
        u.last_seen = cur;
        if let Some(item) = crate::fitting::picked() {
            cc::note_hovered(item);
        }
    }
    if let Some(ft) = crate::probe_logic::FIT_TABLE.get() {
        if ft.version() != u.fit_version {
            u.fit_version = ft.version();
            let fur = crate::characters::fur_list();
            let cat = CATALOG.get();
            u.refused = ft
                .refused()
                .into_iter()
                .filter(|id| {
                    let is_makeup = cat.and_then(|c| c.get(*id)).is_some_and(|it| {
                        matches!(
                            it.category.as_str(),
                            "Lipstick" | "Eyeshadow" | "Eyeliner" | "Blush" | "Brows" | "Lashes" | "Makeup" | "Fingernails" | "Toenails" | "Nails"
                        )
                    });
                    !is_makeup && fur.binary_search(id).is_err() && cac_core::mat_override::preset_of(*id).is_none()
                })
                .collect();
        }
    }
    // Pre-warm pack-2571/3850 fur items once while capturing so pack-only fur pieces & presets are resident before Pick.
    static FUR_CAP_WARMED: AtomicBool = AtomicBool::new(false);
    if menu_open && !FUR_CAP_WARMED.swap(true, Relaxed) {
        let mut items = crate::characters::fur_list();
        for p in cac_core::mat_override::SUIT_PRESETS {
            items.push(p.mask);
            items.extend_from_slice(p.zone_items);
        }
        if !items.is_empty() {
            crate::pack_hold::note_warm(items);
        }
    }
    let on_mandy = snap.copy != 0 && snap.parlor_copy == snap.copy;
    // the parlor plan (Mandy's refused tattoos, or the whole block, on the clean Lucia copy): their own group
    let (pv, plan) = crate::parlor::plan_snapshot();
    let pkey = (pv, crate::parlor::FAILED.load(Relaxed));
    if let (Some(plan), true) = (plan, u.parlor_plan != Some(pkey)) {
        u.parlor_plan = Some(pkey);
        let n = match &plan {
            crate::parlor_logic::Plan::AllLucia { .. } => u.driver.queue.retag(&|j| l::parlor_code(j.view, true)),
            crate::parlor_logic::Plan::Mandy { refused } => u.driver.queue.retag(&|j| l::parlor_code(j.view, refused.contains(&j.item))),
        };
        crate::log(&format!("card_capture: parlor plan applied to the tattoo cards ({n} moved): {plan:?}"));
    }
    let on_player = u.driver.cfg.on_player;
    let salon = crate::probe_logic::SALON_CAPTURE.load(Relaxed) || on_player;
    let fresh = now.saturating_sub(snap.beat) <= TK_FRESH_MS;
    let mut copy_ok = fresh && !snap.stopped && snap.copy != 0 && (salon || crate::target::status().copy != 0) && !crate::model_swap::busy();
    let body = if on_player && snap.body == 0 { crate::coll_dress::PLAYER_MODEL.load(Relaxed) } else { snap.body };
    let gender = crate::probe_logic::body_of_model(body);
    let (mut copy_id, mut tk) = (snap.copy, snap.tk);
    if on_player {
        // the player is the stand-in: its worn nails replace the takeover's state (card_player.rs)
        let (v, gave_up) = u.player.step(now);
        copy_id = 1;
        copy_ok = crate::card_player::camera_on() && !crate::model_swap::busy();
        failed.extend(gave_up);
        tk = l::Tk {
            state: match v.kind {
                1 => l::TkState::Requesting(v.item),
                2 => l::TkState::Showing(v.item),
                _ => l::TkState::Idle,
            },
            since: v.since,
            shown: v.since,
            worn: (v.kind == 2).then_some(true),
        };
    }
    let awaited = u.driver.awaited();
    let grab = RESULTS.try_lock().ok().and_then(|mut r| {
        let g = r.iter().position(|g| Some(g.seq) == awaited).map(|n| r.swap_remove(n));
        r.clear();
        g
    });
    let demand = cc::demand_snapshot();
    let refused = &u.refused;
    // items the title dropped from every look they were tried in are hidden in the browser: no picture for them either
    let dropped = crate::dropped::dropped_items();
    // the tattoo block waits while the Mandy parlor copy is wanted and not decided (coming, or its fit check runs)
    let parlor_wait = crate::parlor::pending_capture();
    // Lock UNWEARABLE once per tick instead of per item (queue scans thousands of items at 120 Hz).
    let actions = {
        let unw = UNWEARABLE.try_lock().ok();
        let is_unw = |i: u32| unw.as_ref().is_some_and(|s| s.contains(&(i, body)));
        // the parlor copy is made only while tattoo cards are left to take (never for live browsing alone)
        let never = |i: u32| refused.contains(&i) || dropped.contains(&i) || is_unw(i);
        crate::parlor::CAPTURE_WANTS.store(body != 0 && u.driver.queue.tattoos_left(body, gender, &never), Relaxed);
        let skip = |i: u32| never(i) || (parlor_wait && crate::parlor::is_tattoo(i));
        let inputs = l::Inputs {
            now,
            menu_open,
            owner_active: owner,
            copy: copy_ok.then_some(copy_id),
            body: (body != 0).then_some(body),
            gender,
            section_active: if on_player { crate::card_player::camera_on() } else { salon || crate::section_cam::active() },
            cam_still_since: if salon { Some(10_000) } else { crate::section_cam::still_ms().map(|ms| now.saturating_sub(ms)) },
            tk,
            failed: &failed,
            grab,
            visible: &demand.visible,
            strip: &demand.strip,
            skip: &skip,
            // the nail or standing stillness pose holds (or neither was asked for): anim_play's machine says playing, or play
            // was called unconfirmed / failed (never stalls capture if a dict is unavailable)
            pose_ready: salon
                || (!crate::anim_play::NAILS_CAPTURE.load(Relaxed) && !crate::anim_play::CAPTURE_STILL.load(Relaxed))
                || matches!(cac_core::anims::lock().status, cac_core::anims::Status::Playing | cac_core::anims::Status::Unconfirmed | cac_core::anims::Status::Failed(_)),
        };
        // the photo session (photo_spot.rs) and mesh_patch index readiness: wait until both are ready
        let hold = crate::photo_spot::hold().or_else(|| (!crate::mesh_patch::ready()).then_some("mesh_patch_loading"));
        u.driver.set_hold(hold);
        u.driver.step(&inputs)
    };
    crate::photo_spot::ui_side(u.driver.waits_for_hold() || u.driver.capturing());
    // the world freeze holds time and weather while this is true (world_freeze.rs, script thread)
    crate::world_freeze::CAPTURING.store(u.driver.capturing(), Relaxed);
    crate::section_cam::CAPTURE_CENTRED.store(u.driver.capturing() || u.driver.waits_for_hold(), Relaxed);
    // the tattoo block: the copy in parlor mode while the driver's view code says so (base and every tattoo card)
    crate::probe_logic::PARLOR_CAPTURE.store(u.driver.view_override().is_some_and(|v| v & l::PARLOR_BIT != 0), Relaxed);
    crate::probe_logic::CAPTURE_UPDO.store(u.driver.view_override().is_some_and(l::code_needs_updo), Relaxed);
    // a group of tattoos Mandy cannot show: on the clean Lucia copy
    crate::parlor::CAPTURE_ON_LUCIA.store(u.driver.view_override().is_some_and(|v| v & l::LUCIA_BIT != 0), Relaxed);
    // a tattoo's aim bone & parlor azimuth/dist override for the section camera, 0 = the view's own framing
    let (aim, ovr) = match u.driver.view_override() {
        Some(v) => (l::code_aim_word(v), code_override_word(v, turn())),
        None => (crate::section_cam::MENU_AIM.load(Relaxed), crate::section_cam::MENU_AIM_OVERRIDE.load(Relaxed)),
    };
    crate::section_cam::AIM.store(aim, Relaxed);
    crate::section_cam::AIM_OVERRIDE.store(ovr, Relaxed);
    // the Nails block: the copy holds the nail pose (anim_play) while the driver's view code says so;
    // all other capture views hold the still standing pose (Mirror Tall) so the model never sways between cards
    let nails_capture = !salon && u.driver.view_override().is_some_and(|v| v & l::NAILS_BIT != 0);
    crate::anim_play::NAILS_CAPTURE.store(nails_capture, Relaxed);
    crate::anim_play::CAPTURE_STILL.store(!salon && u.driver.capturing() && !nails_capture, Relaxed);
    for a in actions {
        match a {
            l::Action::Prefetch(_) if on_player => {}
            l::Action::Pick(item) if on_player => u.player.pick(item),
            l::Action::Clear { .. } if on_player => u.player.restore(),
            l::Action::Prefetch(item) => {
                crate::probe_logic::TAKEOVER_PREFETCH.store(item, Relaxed);
            }
            l::Action::Pick(item) => {
                crate::fitting::ask(crate::fitting::Op::Show { item, style: 0 });
                u.last_seen = crate::fitting::pick_word();
                u.ours = u.last_seen;
            }
            l::Action::Clear { only_ours } => {
                let owner = (u.ours >> 32) as u32;
                if !only_ours || owner != 0 {
                    crate::fitting::ask(crate::fitting::Op::Clear(only_ours.then_some(owner)));
                }
            }
            l::Action::View(v) => {
                VIEW.store(v.unwrap_or(u16::MAX), Relaxed);
                // Write WANT_VIEW and WANT_FACING (AIM and AIM_OVERRIDE are written above) directly before hold(true)
                // so the script thread cannot race and lock onto the previous view's facing/aim.
                if let Some(code) = v {
                    crate::section_cam::WANT_VIEW.store(l::code_view(code), Relaxed);
                    crate::section_cam::WANT_FACING.store((l::code_facing(code) + turn()).to_bits(), Relaxed);
                }
                // while the driver captures, the framing stays where it is (the copy's idle sway moved the whole
                // picture in run 12); given back with the view
                crate::section_cam::hold(v.is_some());
            }
            l::Action::ResetOrbit => crate::section_cam::orbit_reset_refacing(),
            l::Action::Reaim => crate::section_cam::hold(true),
            l::Action::Grab(seq) => {
                let (side, fov) = if salon { (0.0, 14.0) } else { crate::section_cam::lens() };
                if let Ok(mut p) = GRAB_PARAMS.lock() {
                    p[(seq as usize) & 3] = (seq, salon, side, fov);
                }
                if let Some(host) = crate::host() {
                    let rect = host.gpu_ext().card_grab_last_extent().and_then(|(fw, fh)| grab_rect(fw, fh, salon, side, fov));
                    host.gpu_ext().card_grab_request_cropped(seq, rect);
                }
            }
            l::Action::Save(mut c) => {
                // taken on Mandy: kept in Lucia's catalog (the player's body key), marked in the variation column
                if on_mandy {
                    c.job.variation = l::shown_on(c.job.variation.take(), "Mandy");
                }
                write(Write::Card(c));
            }
            l::Action::TimeScale(x) => crate::world_freeze::set_slow(x),
            l::Action::Log(s) => crate::log(&s),
            l::Action::Unwearable { item, body } => {
                if UNWEARABLE.lock().is_ok_and(|mut g| g.insert((item, body))) {
                    write(Write::Unwearable(item, body));
                }
            }
        }
    }
}

pub fn is_on() -> bool {
    CFG.get().is_some()
}

/// The catalog category of an item (None before the catalog is there or for an unknown id).
pub fn category_of(id: u32) -> Option<String> {
    CATALOG.get().and_then(|c| c.get(id)).map(|it| it.category.clone())
}

/// Game frame thread (takeover tick): what the takeover shows and on whom. `stand_in` = (ped, entity id, worn list).
pub fn takeover_seen(source: &mut crate::probe_logic::Takeover, stand_in: Option<(usize, u32, Option<&[u32]>)>, copy: usize, body: Option<u64>, parlor: bool) {
    if let Some(b) = body {
        if is_on() || cc::body() == 0 {
            cc::set_body(b); // the browser shows the capture body while capturing; otherwise overlay tracks the edited target
        }
    }
    if !is_on() {
        source.capture_skips.clear();
        return;
    }
    let now = now_ms();
    let body_v = body.unwrap_or(0);
    let copy_id = match stand_in {
        Some((ped, ent, _)) if copy != 0 && ped == copy => ((ped as u64).rotate_left(20) ^ u64::from(ent)).max(1),
        _ => 0,
    };
    let parlor_copy = if parlor { copy_id } else { 0 };
    let (kind, item, state) = match &source.phase {
        TPhase::Idle => (0u64, 0u32, l::TkState::Idle),
        TPhase::Requesting { item, .. } => (1, *item, l::TkState::Requesting(*item)),
        TPhase::Showing { item, .. } => (2, *item, l::TkState::Showing(*item)),
        TPhase::Stopped(_) => (3, 0, l::TkState::Idle),
    };
    // anything that changes the picture restarts the settle time: state, item, the copy, what it wears
    let mut sig: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |v: u64| sig = (sig ^ v).wrapping_mul(0x0100_0000_01b3);
    mix(kind);
    mix(u64::from(item));
    mix(copy_id);
    let shown_sig = (kind << 56) ^ u64::from(item).rotate_left(24) ^ copy_id;
    let worn_list = stand_in.and_then(|s| s.2);
    for i in worn_list.into_iter().flatten() {
        mix(u64::from(*i));
    }
    // the capture guard: does the copy wear the shown item (the same readback as takeover_coll_worn)? A whole look
    // (outfit or extension preset) is no worn item and counts as worn.
    let worn = match (kind, worn_list) {
        (2, _) if crate::probe_logic::is_whole_look(item) => Some(true),
        (2, Some(w)) => Some(w.contains(&item) || crate::add_items_logic::worn_has_skin_child(w, item)),
        _ => None,
    };
    if let Ok(mut g) = TK.try_lock() {
        let since = if g.sig == sig { g.tk.since } else { now };
        let shown = if g.shown_sig == shown_sig { g.tk.shown } else { now };
        let mut failed = std::mem::take(&mut g.failed);
        failed.extend(source.capture_skips.drain(..).take(32 - failed.len()));
        *g = Takeover { beat: now, copy: copy_id, parlor_copy, body: body_v, stopped: kind == 3, tk: l::Tk { state, since, shown, worn }, sig, shown_sig, failed };
    }
}

const RGBA8: u32 = 28;

fn grab_rect(w: u32, h: u32, salon: bool, side: f32, fov: f32) -> Option<[u32; 4]> {
    let b = if salon { l::salon_crop_box(w, h) } else { l::crop_box(w, h, side, fov) };
    b.map(|[l, t, r, b]| [l, t, r - l, b - t])
}

fn crop_rows(rgba: &[u8], w: u32, b: [u32; 4]) -> Vec<u8> {
    let [x, y, cw, ch] = b.map(|v| v as usize);
    let stride = w as usize * 4;
    let mut out = Vec::with_capacity(cw * ch * 4);
    for r in y..y + ch {
        out.extend_from_slice(&rgba[r * stride + x * 4..r * stride + (x + cw) * 4]);
    }
    out
}

fn shrink(seq: u32, w: u32, h: u32, gpu_crop: Option<[u32; 4]>, rgba: Vec<u8>) -> l::Grab {
    let expected = (w as usize).saturating_mul(h as usize).saturating_mul(4);
    let (crop, px) = match gpu_crop {
        Some(b) if b[2] == w && b[3] == h && rgba.len() == expected => (b, Some(rgba)),
        _ => {
            let (salon, side, fov) = GRAB_PARAMS
                .lock()
                .ok()
                .and_then(|p| p.iter().find(|e| e.0 == seq).map(|e| (e.1, e.2, e.3)))
                .unwrap_or((crate::probe_logic::SALON_CAPTURE.load(Relaxed), 0.0, 0.0));
            match grab_rect(w, h, salon, side, fov).filter(|_| rgba.len() == expected) {
                Some(b) => (b, Some(crop_rows(&rgba, w, b))),
                None => ([0, 0, 1, 1], None),
            }
        }
    };
    let (w, h) = (crop[2], crop[3]);
    // the alpha is made opaque on the kept full picture
    let full = px.map(|mut px| {
        for p in px.chunks_exact_mut(4) {
            p[3] = 255;
        }
        px
    });
    let small = |dw: u32, dh: u32| full.as_ref().and_then(|px| l::downscale(px, w, h, dw, dh)).map(|px| l::Small { w: dw, h: dh, px });
    let (img, hd) = (small(l::CARD_W, l::CARD_H), small(l::HD_W, l::HD_H));
    let full = full.filter(|_| w > 0 && h > 0).map(|px| Arc::new(l::Small { w, h, px }));
    l::Grab { seq, img, crop, hd, full }
}

/// An opaque RGB PNG of `rgba` (alpha dropped), fast deflate: the worker writes one per saved card.
fn png_rgb(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    fn crc(data: &[u8]) -> u32 {
        let mut c = !0u32;
        for &b in data {
            c ^= b as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            }
        }
        !c
    }
    fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        let c = crc(&out[start..]);
        out.extend_from_slice(&c.to_be_bytes());
    }
    let mut raw = Vec::with_capacity((w as usize * 3 + 1) * h as usize);
    for row in rgba.chunks_exact(w as usize * 4) {
        raw.push(0);
        for p in row.chunks_exact(4) {
            raw.extend_from_slice(&p[..3]);
        }
    }
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &miniz_oxide::deflate::compress_to_vec_zlib(&raw, 3));
    chunk(&mut out, b"IEND", &[]);
    out
}

fn save(store: &mut cc::Store, cache: &cc::CaptureCache, full: &Path, c: l::Capture) {
    if let Some(f) = &c.full {
        let path = full.join(format!("{:08x}-{:016x}.png", c.job.item, c.body));
        if let Err(e) = std::fs::create_dir_all(full).and_then(|_| std::fs::write(&path, png_rgb(f.w, f.h, &f.px))) {
            crate::log(&format!("card_capture: {:08x} full picture not written ({e})", c.job.item));
        }
    }
    let captured = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let n = cc::NewCapture {
        item: c.job.item,
        pack: 0,
        body: c.body,
        view: l::view_token(c.job.view).to_string(),
        variation: c.job.variation.clone(),
        crop: c.crop,
        fmt: RGBA8,
        qc: c.qc.map_or(cc::Qc::Ok, |q| cc::Qc::Suspect(q.to_string())),
        captured,
        w: c.img.w,
        h: c.img.h,
        rgba: c.img.px,
    };
    match store.put(n) {
        Ok((row, _fresh)) => cache.insert(row),
        Err(e) => crate::log(&format!("card_capture: {:08x} not stored: {e}", c.job.item)),
    }
}

unsafe extern "C" fn wake_worker_ffi(_user: usize) {
    let _ = std::panic::catch_unwind(wake_worker);
}

pub fn shutdown() {
    if let Some(host) = crate::host() {
        unsafe {
            host.gpu_ext().card_grab_set_notify(None, 0);
        }
    }
    WORK_CV.notify_all();
}

fn worker(mut store: cc::Store, cache: Arc<cc::CaptureCache>, full: PathBuf) {
    while !crate::stopping() {
        while let Some((seq, w, h, gpu_crop, rgba)) =
            crate::host().and_then(|h| h.gpu_ext().card_grab_take_cropped())
        {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| shrink(seq, w, h, gpu_crop, rgba)))
                .unwrap_or(l::Grab { seq, img: None, crop: [0, 0, 1, 1], hd: None, full: None });
            if let Ok(mut q) = RESULTS.lock() {
                if q.len() >= 4 {
                    q.remove(0);
                }
                q.push(r);
            }
        }
        if crate::stopping() {
            break;
        }
        let pending = {
            let Ok(mut q) = WORK.lock() else { return };
            let has_ready = crate::host().is_some_and(|h| h.gpu_ext().card_grab_has_ready());
            if q.is_empty() && !has_ready {
                let Ok((g, _)) = WORK_CV.wait_timeout(q, Duration::from_millis(100)) else { return };
                q = g;
            }
            q.pop_front()
        };
        let stored = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match pending {
            Some(Write::Card(c)) => save(&mut store, &cache, &full, c),
            Some(Write::Unwearable(item, body)) => append_unwearable(item, body),
            None => {}
        }));
        if stored.is_err() {
            crate::log("card_capture: storing a picture panicked; that picture is lost");
        }
    }
}
