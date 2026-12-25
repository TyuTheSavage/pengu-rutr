//! Starts the overlay pieces the player's config asks for. Nothing is installed unless
//! `villain-wear-render.txt` (beside the DLL) says so; the default is the title exactly as it was.
//!
//! ```text
//! mode = off | observe | rect | canvas      (default off)
//!   observe : DXGI hooks log what they see (spike step 1); nothing is drawn
//!   rect    : also draws one solid rectangle, no input hooks (step 2)
//! studio_ui = off | on                      (default off; only meaningful with mode = canvas)
//! anim_wheel = off | on                     (default off; needs mode = canvas; see anim_wheel.rs)
//!   on      : holding `anim_wheel_key` (default 6) or `anim_wheel_pad` (default LB + D-pad Up) with the menu closed
//!             shows the animation wheel; what is picked plays on the PLAYER.
//! anim_wheel_mode = off | standalone | game_wheel   (wins over anim_wheel; game_wheel: hold LB, RB, RB shows an
//!             Animations page in the title's own wheel, letting go of LB plays; see anim_wheel.rs)
//! ```
//! Runs on the worker thread (never under the loader lock). Every piece is optional and failing to install
//! one leaves the title untouched.

use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use cac_core::{Catalog, Gender, ModelCatalog};
use cac_input_pure::InputSink;
use cac_render::{Focus, channel};
use cac_ui::app::{App, Key};
use cac_ui::keymap;
use cac_ui::presenter::{Presenter, RawFrame};
use cac_ui::studio_host::StudioHost;
use cac_ui::text::Text;

use crate::input::hooks;
use crate::render::d3d12::Mode;
use crate::render::dxgi_hook;
use crate::{beside, beside_read, log, read_render_cfg};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Level {
    Off,
    Observe,
    Rect,
    Canvas,
}

const MODEL_FAVS_FILE: &str = "villain-wear-model-favourites.txt";

static LEVEL: OnceLock<Level> = OnceLock::new();

pub(crate) fn register_actions(host: pengvin_mod::Host, text: &str) {
    let level = match crate::wears_logic::parse_value(text, "mode").as_deref() {
        Some("observe") => Level::Observe,
        Some("rect") => Level::Rect,
        Some("canvas") => Level::Canvas,
        _ => Level::Off,
    };
    let _ = LEVEL.set(level);
    crate::anim_wheel::configure(host, text, level == Level::Canvas);
}

fn read_studio_ui() -> bool {
    crate::wears_logic::parse_studio_ui(&read_render_cfg())
}

/// `catalog-models.tsv` beside the DLL (local title data, never shipped): the model browser's list. Missing, too big or
/// unparsable: only the two leads are listed, and the log says why.
fn load_model_catalog() -> ModelCatalog {
    const MAX_BYTES: u64 = 8 * 1024 * 1024;
    let Some(text) = crate::read_data_or_builtin("catalog-models.tsv", MAX_BYTES) else {
        log("studio_ui: catalog-models.tsv not available; the model browser lists only the two leads");
        return ModelCatalog::new();
    };
    match ModelCatalog::from_tsv(&text).map_err(|e| format!("line {}: {}", e.line, e.what)) {
        Ok(mut c) => {
            log(&format!("studio_ui: catalog-models.tsv: {} models", c.len()));
            // child models are never offered (owner 12-11): the child list and the child-word rule
            let kids = c.remove_where(|m| cac_core::people::child_signifier(m.key, &m.model, &[]).is_some() || cac_core::people::child_name(&m.display));
            log(&format!("studio_ui: {kids} child models taken out of the model list"));
            add_people(&mut c);
            c
        }
        Err(e) => {
            log(&format!("studio_ui: catalog-models.tsv not usable ({e}); the model browser lists only the two leads"));
            ModelCatalog::new()
        }
    }
}

/// The Any person list as read (cac_core::people): the body gender of a person target (its sex column).
static PEOPLE: OnceLock<cac_core::people::PeopleList> = OnceLock::new();

#[derive(Clone, Copy)]
enum EditedTarget {
    Lead(Gender),
    Npc(u64),
    Played(u64),
}

/// The lead the menu edits: the other lead while it is the target (Partner), else the played one. Random character's
/// pool and Protagonist Swap's line follow it (owner 12-16: Lucia picked from Jason still rolled men).
pub(crate) fn edited_lead() -> Option<Gender> {
    let st = crate::target::status();
    match (st.kind, st.lead_male()) {
        (Some(crate::target::Kind::Partner), Some(m)) => Some(if m { Gender::Male } else { Gender::Female }),
        _ => crate::model_swap::original_lead().or_else(crate::add_items::player_body),
    }
}

/// Protagonist Swap dresses the edited lead: keep the target on it (Me or Partner).
fn keep_lead_target() {
    if !matches!(crate::target::status().kind, Some(crate::target::Kind::Me | crate::target::Kind::Partner)) {
        crate::target::ask(crate::target::Kind::Me);
    }
}

fn edited_target_model(e: EditedTarget) -> Option<u64> {
    const LUCIA_MODEL: u64 = 0x6b13_b6b4_3f95_9856;
    const JASON_MODEL: u64 = 0xfbf1_dae4_1545_b75d;
    match e {
        EditedTarget::Lead(Gender::Female) => Some(LUCIA_MODEL),
        EditedTarget::Lead(Gender::Male) => Some(JASON_MODEL),
        EditedTarget::Lead(Gender::Any) => None,
        EditedTarget::Npc(m) | EditedTarget::Played(m) => (m != 0).then_some(m),
    }
}

fn body_of_target(model: u64, name: &str, listed_female: Option<bool>) -> Option<Gender> {
    const LUCIA_MODEL: u64 = 0x6b13_b6b4_3f95_9856;
    const JASON_MODEL: u64 = 0xfbf1_dae4_1545_b75d;
    if model == LUCIA_MODEL {
        return Some(Gender::Female);
    }
    if model == JASON_MODEL {
        return Some(Gender::Male);
    }
    if let Some(f) = listed_female {
        return Some(if f { Gender::Female } else { Gender::Male });
    }
    let low = name.to_ascii_lowercase();
    if low.contains("_f_") || low.starts_with("a_f_") || low.starts_with("s_f_") || low.starts_with("g_f_") || low.starts_with("u_f_") || low.contains("_female") {
        Some(Gender::Female)
    } else if low.contains("_m_") || low.starts_with("a_m_") || low.starts_with("s_m_") || low.starts_with("g_m_") || low.starts_with("u_m_") || low.contains("_male") {
        Some(Gender::Male)
    } else {
        None
    }
}

/// The "Any person" list (catalog-people-models.tsv, cac_core::people, ported from Modmee): adults only, checked again.
fn add_people(c: &mut ModelCatalog) {
    let file = cac_core::people::PEOPLE_FILE;
    let l = PEOPLE.get();
    if l.is_some() {
        // read once (its sex column names the body gender of a person target)
        let n = l.map_or(0, |l| l.apply(c));
        return log(&format!("studio_ui: {file}: Any person list applied again ({n} new)"));
    }
    let Some(text) = crate::read_data_or_builtin(file, 2 * 1024 * 1024) else {
        return log(&format!("studio_ui: no {file} available; no Any person list"));
    };
    match cac_core::people::PeopleList::from_tsv(&text).map_err(|e| format!("line {}: {}", e.line, e.what)) {
        Ok(l) => {
            let added = l.apply(c);
            log(&format!(
                "studio_ui: {file}: {} adults under Any person ({added} new to the model list); {} waiting, {} refused (a known child signifier)",
                l.len(),
                l.waiting,
                l.refused
            ));
            let _ = PEOPLE.set(l);
        }
        Err(e) => log(&format!("studio_ui: {file} not usable ({e}); no Any person list")),
    }
}

/// `thumbs-atlas.bin` + `thumbs-index.tsv` beside the DLL (local title data baked by `tools/thumbs/bake.py`, never
/// shipped): the clothing browser's item pictures and swatches. Read once, read-only, size-checked and parsed by
/// `cac_ui::thumbs::Atlas`; missing or unusable, the browser keeps its glyphs and procedural chips and the log says why.
fn load_thumbs() -> Option<Arc<cac_ui::thumbs::Atlas>> {
    let dir = beside_read(cac_ui::thumbs::ATLAS_FILE)?.parent()?.to_path_buf();
    if !dir.join(cac_ui::thumbs::ATLAS_FILE).exists() {
        log("overlay: no thumbs-atlas.bin beside the DLL; the clothing browser shows category glyphs and drawn chips");
        return None;
    }
    match cac_ui::thumbs::Atlas::load_dir(&dir) {
        Ok(a) => {
            let (cards, swatches) = a.cell_counts();
            log(&format!("overlay: thumbs atlas: {} items, {cards} card pictures, {swatches} swatches", a.len()));
            Some(Arc::new(a))
        }
        Err(e) => {
            log(&format!("overlay: thumbs atlas not usable ({e}); the clothing browser shows category glyphs and drawn chips"));
            None
        }
    }
}

static SINK: InputSink = InputSink::new();
static STARTED: OnceLock<()> = OnceLock::new();

pub fn start(catalog: Arc<Catalog>) {
    if STARTED.set(()).is_err() {
        return;
    }
    let studio_ui = read_studio_ui();
    log(&format!("overlay: studio_ui (studio bridge in the UI thread, no Open, no write): {} (set `studio_ui = on` in villain-wear-render.txt; default off; needs mode = canvas)", if studio_ui { "ON" } else { "off" }));
    let level = LEVEL.get().copied().unwrap_or(Level::Off);
    log(&format!("overlay: mode {level:?} (set `mode = observe|rect|canvas` in villain-wear-render.txt; default off)"));
    if level == Level::Off {
        return;
    }
    let (writer, reader) = channel();
    let mode = match level {
        Level::Observe => Mode::Off,
        Level::Rect => Mode::SolidRect { x: 64, y: 64, w: 480, h: 200, rgba: [0.55, 0.10, 0.12, 0.75] },
        _ => Mode::Canvas,
    };
    match dxgi_hook::install(mode, reader) {
        Ok(report) => log(&format!("overlay: DXGI hooks: {report:?}")),
        Err(e) => {
            log(&format!("overlay: DXGI hooks NOT installed ({e}); nothing is drawn"));
            return;
        }
    }
    if level != Level::Canvas {
        return;
    }
    let focus: &'static Arc<Focus> = Box::leak(Box::new(Arc::new(Focus::new())));
    match hooks::install(&**focus, &SINK) {
        Ok(report) => log(&format!("overlay: input hooks: {report}")),
        Err(e) => {
            log(&format!("overlay: input hooks NOT installed ({e}); the studio cannot be opened"));
            return;
        }
    }
    let spawned = std::thread::Builder::new().name("villain-wear-ui".into()).spawn(move || {
        let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ui_thread(catalog, writer, focus.clone(), studio_ui)));
        if run.is_err() {
            menu_closed();
            focus.kill();
            log("overlay: the UI thread PANICKED; the studio is off for this session and the title has its input");
        }
    });
    if let Err(e) = spawned {
        log(&format!("overlay: UI thread not started ({e})"));
    }
}

/// The section camera was switched by the owner (Numpad *, L3 held) or back on as the menu closed.
fn section_cam_toggle_log(on: bool, by: &str) {
    let state = if on { "on" } else { "off" };
    log(&format!("section_cam_toggle: {state} ({by}); off shows the title's own camera"));
    crate::probe_live::emit_ext("section_cam_toggle", &[("on", state.into()), ("by", by.into())]);
}

/// The map lives in `cac_ui::keymap` (pure, host-tested); see there for the choice of the StudioFocus keys.
fn key_of(vk: u16, shift: bool) -> Option<Key> {
    keymap::key_of(vk, shift)
}

fn pad_keys(prev: u16, cur: u16, lt: (u8, u8), rt: (u8, u8)) -> Vec<Key> {
    keymap::pad_keys(prev, cur, lt, rt)
}

/// The model played when the menu opened (0: the lead's own), put back when a Random character model was not worn.
static OPEN_MODEL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Set for the frame in which a held A or held left-click raised a combine commit.
static COMBINE_NEXT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The UI thread's tick period (about 120 Hz; idle frames are skipped by the presenter).
const FRAME_MS: u64 = 8;

/// Canvas pixels per raw mouse count (the studio cursor reads WM_INPUT deltas, which skip Windows acceleration).
const POINTER_SPEED: f32 = 2.5;

fn ui_thread(catalog: Arc<Catalog>, writer: cac_render::Writer, focus: Arc<Focus>, studio_ui: bool) {
    let text = match Text::embedded() {
        Ok(t) => t,
        Err(e) => {
            log(&format!("overlay: fonts not usable ({e}); the studio cannot draw"));
            return;
        }
    };
    // the title's fit answers for every catalog item: asked on the title thread, read here for "Fits my body"
    let _ = crate::probe_logic::FIT_TABLE.set(crate::probe_logic::FitTable::new(catalog.iter_ids().collect()));
    crate::card_capture::set_catalog(&catalog);
    // Wear on the player equips and takes off only catalog pieces (the adult wardrobe)
    crate::player_wear::set_catalog(catalog.iter_ids());
    let cat_of = catalog.clone(); // the hovered tattoo's own area frames the camera (below)
    let outfit_cat = catalog.clone(); // the Outfits chip names each outfit's top pieces
    let impex_cat = catalog.clone(); // shared character files: pieces known, names written
    let backend = crate::fitting::TitleBackend::new(catalog, Box::new(crate::controls::DllControls));
    let mut app = App::new(Box::new(backend), text, Gender::Female);
    app.set_thumbs(load_thumbs());
    // the desktop cursor passes through and is the pointer (owner 2026-12-10): none of our own is drawn
    app.system_cursor = true;
    // ui_scale = auto|0.75..2.0 (owner 12-11: the UI scales with the screen; auto keeps captions >= ~10 px)
    let ui_cfg = read_render_cfg();
    match cac_ui::theme::parse_ui_scale(&ui_cfg) {
        Ok(Some(v)) => {
            app.ui_scale = v;
            app.ui_scale_auto = false;
            log(&format!("overlay: ui_scale {v:.2} (config)"));
        }
        Ok(None) => {
            app.ui_scale_auto = true;
            log("overlay: ui_scale auto (scales with the window's height; config ui_scale = auto|0.75..2.0)");
        }
        Err(w) => {
            app.ui_scale_auto = true;
            log(&format!("overlay: {w}"));
        }
    }
    let mut host = studio_ui.then(StudioHost::new);
    // the Character screen's list is a read-only local file: always loaded (owner 2026-12-10: no models listed with
    // studio_ui off)
    let models_cat = load_model_catalog();
    app.set_model_catalog(&models_cat);
    // the Fur tab (owner 12-11): the furry list's items, and the outfits that hold one of them (added as they are read)
    let fur = crate::characters::fur_list();
    app.set_fur(fur.clone());
    let fur_palettes = crate::characters::fur_palettes();
    app.set_fur_palettes(fur_palettes.clone());
    // the fur strand zones read a colourway's rows as colours (hair_colour.rs, strand_zones_logic.rs)
    crate::hair_colour::set_palettes(fur_palettes.clone());
    crate::saved_looks::set_fur_palettes(fur_palettes.clone());
    // per-lead zone colourways (findings/DX-colour-zones-live.md): the saved book, to the menu and the dress paths
    let colourways = crate::add_items::load_colourways();
    let sync_wolf_fur = |b: &cac_core::colourway::ColourwayBook, lead: Option<cac_core::colourway::Lead>| {
        crate::saved_looks::sync_wolf_fur(b, lead, Some(&fur_palettes));
    };
    sync_wolf_fur(&colourways, crate::add_items::player_body().and_then(cac_core::colourway::Lead::of_body));
    crate::add_items::set_colourways(colourways.clone());
    // per-part RGB material overrides (`c69879c5` Fox, `f253ef95` Cat)
    let mat_overrides = beside(cac_core::mat_override::MAT_FILE)
        .and_then(|p| std::fs::read_to_string(p).ok())
        .map(|s| cac_core::mat_override::MatOverrideBook::from_file_text(&s))
        .unwrap_or_default();
    if !mat_overrides.is_empty() {
        log(&format!("mat_override: loaded {} saved part overrides", mat_overrides.len()));
    }
    app.set_colourways(colourways);
    crate::mat_override::set_book(mat_overrides.clone());
    app.set_mat_overrides(mat_overrides);
    // per-lead Saved Looks beside the DLL (migrates legacy cac-outfits.txt once into Lucia)
    let (lucia_looks, jason_looks) = crate::saved_looks::load_all();
    app.set_saved_looks(Gender::Female, lucia_looks);
    app.set_saved_looks(Gender::Male, jason_looks);
    // Model tab favourites (owner 12-12): one hex model key per line
    let favs: Vec<u64> = beside(MODEL_FAVS_FILE)
        .and_then(|p| std::fs::read_to_string(p).ok())
        .map(|t| t.lines().filter_map(|l| u64::from_str_radix(l.trim().trim_start_matches("0x"), 16).ok()).collect())
        .unwrap_or_default();
    app.set_model_favourites(favs);
    // items the title does not load (owner 12-11, findings/DQ-unloaded-packs.md): hidden unless "Show unavailable"
    // with pack_hold on, those whose owner model is known are shown: the owner is held while the card is used (DW)
    // r18h (owner: "unhide all items, we have the pack unlock fix"): with pack_hold on nothing is hidden; the owner
    // table is still read here (logged once) for the hold itself. With it off, the old filter stays.
    let unavailable = crate::characters::unavailable_list();
    if crate::pack_hold_logic::parse_mode(&ui_cfg).0 {
        let _ = crate::pack_hold::owners();
        // only the pack-only rows come back with the hold: the gold-finish and duplicate rows stay hidden (owner
        // 12-17: Random kept putting on gold pieces because this list was emptied)
        let mut keep: Vec<u32> = unavailable.into_iter().filter(|(_, why)| !why.starts_with("pack ")).map(|(i, _)| i).collect();
        keep.sort_unstable();
        app.set_unavailable(keep);
    } else {
        app.set_unavailable(crate::pack_hold_logic::still_unavailable(unavailable.into_keys(), &crate::pack_hold::owners(), false));
    }
    let mut presenter = Presenter::new(app, writer, focus, (1920, 1080));
    presenter.app_mut().set_hover_dwell_ms(cac_ui::app::HOVER_DWELL_MS); // owner 12-13: 0.3 s rest before a preview
    // raw mouse counts carry no Windows pointer acceleration: 1:1 felt very slow in the title (owner, 2026-12-10)
    presenter.pointer_mut().speed = POINTER_SPEED;
    let mut fit_version = 0u32;
    let mut pack_version = 0u64;
    // the Outfits chip (findings/CR-outfits.md): rebuilt when the script thread's table changes; u32::MAX = never shown
    let mut outfits_version = u32::MAX;
    let mut last_host_pairs: Option<Option<Vec<cac_core::Piece>>> = None;
    let mut last_copy_slots: Vec<(u32, u32)> = Vec::new();
    let mut last_whose: Option<&'static str> = None;
    let mut last_outfits_ver = u32::MAX;
    let mut last_heights = 0u64;
    let mut toggle_bound = None;
    let toggle_label = crate::hotkeys::format_toggle_studio_binding()
        .unwrap_or_else(|| "F5 / RB+DPadLeft".to_owned());
    log(&format!("overlay: UI thread running ({toggle_label} opens the studio; rebindable in Settings -> PengVIn -> Mods)"));
    let (mut last, mut was_open) = (hooks::now_ms(), false);
    let (mut pad_prev, mut lt_prev, mut rt_prev) = (0u16, 0u8, 0u8);
    // held arrows / D-pad repeat and speed up (Up, Down, Left, Right)
    let mut repeat = keymap::HoldRepeat::default();
    let mut arrows_held = [false; 4];
    // A: a tap keeps (on release), a hold past A_HOLD_MS combines (once, while still held)
    let mut a_down_at: Option<u64> = None;
    let mut a_fired = false;
    // Left-click on a combinable clothing card: quick click keeps (on release), hold past A_HOLD_MS combines
    let mut mouse_hold: keymap::ClickHold<cac_ui::app::Hit> = keymap::ClickHold::default();
    // Start: a tap saves, a hold asks to Wear the look on the player (keymap::StartTapHold)
    let mut start_hold = keymap::StartTapHold::default();
    // L3: a tap is StudioFocus (on release), a hold switches the section camera off / on (keymap::TapHold)
    let mut l3_hold = keymap::TapHold::default();
    // the Wear confirm card was shown last tick; the pick sequence of the last keep (its preview is part of the base)
    let mut wear_card = false;
    let mut keeps: Vec<(u32, u32, u32)> = Vec::new();
    let mut last_stats = last;
    // what the hidden cards were last worked out for: (undrawn revision, edited body)
    let mut hidden_for = (u64::MAX, 0u64);
    // the animation wheel (owner 12-11): held key or chord with the menu closed, plays on the player
    let mut wheel = crate::anim_wheel::Driver::new();
    // the mask vignette (owner 12-11, mask_vignette.rs): first person with a mask on, menu and wheel closed
    let mut vignette = crate::mask_vignette::Driver::new();
    while !crate::stopping() {
        // pace to one tick per FRAME_MS: the sleep is what is left of the period after the last tick's work
        // (a fixed 8 ms sleep on top of a 30 ms draw cost a quarter of the frame rate, Experiment 4 finding 5)
        let spent = hooks::now_ms().saturating_sub(last);
        std::thread::sleep(Duration::from_millis(FRAME_MS.saturating_sub(spent).max(1)));
        let now = hooks::now_ms();
        let dt = now.saturating_sub(last).min(250) as u32;
        last = now;
        hooks::poll_toggle();
        if let Some(ft) = crate::probe_logic::FIT_TABLE.get() {
            if ft.version() != fit_version {
                fit_version = ft.version();
                presenter.app_mut().set_refused(ft.refused());
            }
        }
        let pv = crate::pack_hold::UI_VERSION.load(std::sync::atomic::Ordering::Acquire);
        if pv != pack_version {
            pack_version = pv;
            let (loading, failed) = crate::pack_hold::ui_lists();
            presenter.app_mut().set_pack_state(loading, failed);
        }
        let ov = crate::outfits_logic::OUTFITS_VERSION.load(std::sync::atomic::Ordering::Acquire);
        if ov != outfits_version {
            outfits_version = ov;
            let (_, t) = crate::outfits_logic::snapshot();
            // the Default cards: the body's own look 0 (the title's DEFAULT_LOOK), None while it is not read yet
            let default_look = cac_core::outfits::look_id(0).and_then(|id| t.get(id)).map(|e| e.pairs().into_iter().map(|(item, pack)| cac_core::Piece { item, pack }).collect());
            presenter.app_mut().set_default_outfit(default_look);
            // a lead in a Protagonist Swap character's look: the table is that character's (outfits::swap_of)
            let edited = {
                let tm = crate::target::status().model;
                if tm != 0 { tm } else { crate::coll_dress::PLAYER_MODEL.load(std::sync::atomic::Ordering::Relaxed) }
            };
            let model = crate::outfits_logic::swap().map_or(edited, |s| s.key);
            let v = cac_core::outfits::view(&t, model, &outfit_cat);
            crate::probe_live::emit_ext(
                "outfit_cards",
                &[
                    ("model", crate::probe_logic::hex64(t.model)),
                    ("state", match &v { cac_core::outfits::View::Reading => "reading".to_string(), cac_core::outfits::View::Ready(c) => format!("ready_{}", c.len()), cac_core::outfits::View::Unavailable(_) => "unavailable".to_string() }),
                ],
            );
            // an outfit holding a fur item is listed on the Fur tab too
            let fur_outfits: Vec<u32> = match &v {
                cac_core::outfits::View::Ready(cards) => cards
                    .iter()
                    .map(|c| c.id)
                    .filter(|id| crate::outfits_logic::outfit_pairs(*id).is_some_and(|p| p.iter().any(|(i, _)| fur.binary_search(i).is_ok())))
                    .collect(),
                _ => Vec::new(),
            };
            if !fur_outfits.is_empty() {
                log(&format!("fur tab: {} outfits of this model hold a fur item: {:08x?}", fur_outfits.len(), fur_outfits));
            }
            if let cac_core::outfits::View::Ready(cards) = &v {
                let outfit_body = if t.model != 0 { t.model } else { model };
                cac_ui::capture_cache::set_outfit_body(outfit_body);
                crate::card_capture::add_outfits(&cards.iter().map(|c| c.id).collect::<Vec<_>>(), outfit_body);
            } else if model != 0 {
                cac_ui::capture_cache::set_outfit_body(model);
            }
            presenter.app_mut().set_outfits(v);
            if !fur.is_empty() {
                presenter.app_mut().set_fur(fur.iter().copied().chain(fur_outfits).collect());
            }
        }
        // heights of the people around, INFORMATION ONLY (owner 12-11: height is never a gate): a read-only ped pool walk
        // offloaded to a background thread so the 16k pool walk never stalls the 120 Hz UI thread.
        if now.saturating_sub(last_heights) >= if was_open { 5_000 } else { 60_000 } {
            static HEIGHTS_BUSY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            last_heights = now;
            if HEIGHTS_BUSY.compare_exchange(false, true, std::sync::atomic::Ordering::AcqRel, std::sync::atomic::Ordering::Relaxed).is_ok() {
                let _ = std::thread::Builder::new().name("vw-heights".into()).spawn(|| {
                    let changed = crate::add_heights(&crate::preview_copy::pool_frames());
                    if changed > 0 {
                        log(&format!("heights: {changed} model sizes measured (information only)"));
                    }
                    HEIGHTS_BUSY.store(false, std::sync::atomic::Ordering::Release);
                });
            }
        }
        if presenter.is_open() {
            presenter.app_mut().set_pad_style(if hooks::pad_is_playstation() { cac_ui::app::PadStyle::PlayStation } else { cac_ui::app::PadStyle::Xbox });
            let bound = crate::hotkeys::toggle_studio_binding();
            if bound != toggle_bound {
                toggle_bound = bound;
                let (key, pad) = bound.map(crate::hotkeys::toggle_studio_hint).unwrap_or_default();
                presenter.app_mut().set_toggle_binding(key, pad);
            }
            presenter.app_mut().set_addon(crate::addon_host::is_loaded());
            // Random character's pool: people of the lead's own body, again when the lead or the people list changes
            {
                static POOL_FOR: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
                let lead = edited_lead();
                let stamp = match lead { Some(Gender::Female) => 1, Some(Gender::Male) => 2, _ => 0 } | if PEOPLE.get().is_some() { 4 } else { 0 };
                if stamp & 3 != 0 && POOL_FOR.swap(stamp, Relaxed) != stamp {
                    presenter.app_mut().set_random_pool(lead.map(same_body_keys).unwrap_or_default());
                }
            }
            let st = crate::target::status();
            let played = crate::coll_dress::PLAYER_MODEL.load(std::sync::atomic::Ordering::Relaxed);
            let lead = |m: bool| if m { Gender::Male } else { Gender::Female };
            let (edited, npc_body) = match st.kind {
                Some(crate::target::Kind::Nearest | crate::target::Kind::Create(_) | crate::target::Kind::Stand(_)) => {
                    let name = models_cat.get(st.npc_model()).map_or(String::new(), |m| m.model.clone());
                    let listed = PEOPLE.get().and_then(|l| l.get(st.npc_model())).and_then(|p| p.female);
                    let body = body_of_target(st.npc_model(), &name, listed);
                    (if body.is_some() { EditedTarget::Npc(st.npc_model()) } else { EditedTarget::Npc(0) }, Some(body))
                }
                // Me while another model is played: the played model's body, not the lead's (a man swapped in by Random
                // character was dressed with Lucia's bra, twin shoes and hands)
                Some(crate::target::Kind::Me) if crate::model_swap::playing_other() => (EditedTarget::Played(played), None),
                Some(crate::target::Kind::Me | crate::target::Kind::Partner) if st.lead_male().is_some() => (EditedTarget::Lead(lead(st.lead_male().unwrap_or(false))), None),
                _ => (EditedTarget::Played(played), None),
            };
            let edited_model = edited_target_model(edited);
            presenter.app_mut().set_addon_model(edited_model);
            if !crate::card_capture::is_on() {
                if let Some(m) = edited_model {
                    cac_ui::capture_cache::set_body(m);
                }
            }
            let addon_name = match edited {
                EditedTarget::Npc(m) | EditedTarget::Played(m) => models_cat.get(m).map_or(String::new(), |x| x.model.clone()),
                EditedTarget::Lead(_) => String::new(),
            };
            presenter.app_mut().set_addon_name(&addon_name);
            presenter.app_mut().set_addon_body(npc_body.flatten());
            // a lead's copy (Me, or the other lead under the partner diagnostic) is edited in its own body, not the played one's
            let lead_body = match edited {
                EditedTarget::Lead(g) => Some(g),
                _ => None,
            };
            let code = crate::probe_logic::edited_body_code(npc_body, lead_body);
            crate::probe_logic::EDITED_BODY.store(code, std::sync::atomic::Ordering::Relaxed);
            // the Fur tab's zone picker colours the edited lead only (an NPC target: none)
            let cw_lead = match edited {
                EditedTarget::Lead(g) => cac_core::colourway::Lead::of_body(g),
                EditedTarget::Played(_) => crate::add_items::player_body().and_then(cac_core::colourway::Lead::of_body),
                EditedTarget::Npc(_) => None,
            };
            presenter.app_mut().set_colourway_lead(cw_lead);
            if let Some(b) = presenter.app_mut().take_colourways() {
                sync_wolf_fur(&b, cw_lead);
                crate::add_items::save_colourways(&b);
                crate::add_items::set_colourways(b);
                crate::fitting::refresh();
            }
            if let Some(keys) = presenter.app_mut().take_model_favourites() {
                let text: String = keys.iter().map(|k| format!("{k:016x}\n")).collect();
                if !crate::write_beside_atomic(MODEL_FAVS_FILE, &text) {
                    log(&format!("model favourites: {MODEL_FAVS_FILE} not written"));
                }
            }
            if let Some(m) = presenter.app_mut().take_mat_overrides() {
                crate::mat_override::commit(&m);
            }
        }
        if presenter.is_open() && !crate::player_wear::busy() && presenter.app_mut().take_close() {
            // the close card was answered (Wear / Just exit) and any Wear taken: close as the menu key would
            presenter.close();
            menu_closed();
            was_open = false;
        }
        if !presenter.is_open() && presenter.app_mut().take_model_revert() {
            // closed without wearing a Random character: back to the model the menu was opened with
            put_back_character();
            log("model: random character not worn, switching back");
        }
        if SINK.take_toggle() {
            // the menu's key wins over a wheel on screen
            wheel.close(&mut presenter, "menu_key");
            if presenter.is_open() {
                // unworn changes: the app asks Wear / Just exit first and closes through take_close (owner 12-12)
                if presenter.app_mut().request_close() {
                    presenter.close();
                    menu_closed();
                    was_open = false;
                } else {
                    presenter.wake();
                }
            } else if !crate::vehicle_gate_logic::open_allowed(crate::vehicle_gate::effective()) {
                // owner 12-11: no menu in a vehicle (vehicle_gate.rs); no closed-menu text overlay exists, so the notice is logged
                log(&format!("menu_open_refused why={}: {}", crate::vehicle_gate_logic::WHY_REFUSED, crate::vehicle_gate_logic::NOTICE));
                crate::probe_live::emit_ext("menu_open_refused", &[("why", crate::vehicle_gate_logic::WHY_REFUSED.into())]);
            } else if presenter.open(now) {
                let played = if crate::model_swap::playing_other() { crate::coll_dress::PLAYER_MODEL.load(std::sync::atomic::Ordering::Relaxed) } else { 0 };
                OPEN_MODEL.store(played, std::sync::atomic::Ordering::Relaxed);
                // the menu lists what fits the protagonist that loaded (scene watcher; unknown keeps the last body). It
                // opens on the played lead (target Me): that lead's own Undo / saved looks come back (set_edited_lead)
                match crate::probe_logic::PLAYER_BODY.load(std::sync::atomic::Ordering::Relaxed) {
                    1 => presenter.app_mut().set_edited_lead(Gender::Male),
                    2 => presenter.app_mut().set_edited_lead(Gender::Female),
                    _ => {}
                }
                hooks::on_open();
                pad_prev = SINK.pad().buttons;
                let _ = SINK.take_sdl_presses();
            }
        }
        if presenter.is_open() && crate::vehicle_gate_logic::should_close(crate::vehicle_gate::effective()) {
            // entered a vehicle with the menu open: the normal close path
            presenter.close();
            menu_closed();
            was_open = false;
            log(&format!("menu_closed why={}", crate::vehicle_gate_logic::WHY_CLOSED));
            crate::probe_live::emit_ext("menu_closed", &[("why", crate::vehicle_gate_logic::WHY_CLOSED.into())]);
        }
        crate::preview_copy::WANT.store(presenter.is_open(), std::sync::atomic::Ordering::Relaxed);
        let mut facing = 0.0f32;
        let mut menu_aim = 0u64;
        let mut menu_ovr = 0u64;
        let view = if presenter.is_open() {
            let app = presenter.app();
            // a hovered tattoo frames by its place (bone, side), as the card capture does (owner 12-12).
            // Include unzoned "Tattoos" items (e.g. arm sleeves, shoulders with zone=unknown) so their place still aims.
            let pick_item = crate::fitting::picked();
            let pick_it = pick_item.and_then(|item| cat_of.get(item).map(|it| (item, it)));
            let is_tattoo = |c: &str| c == "Tattoos" || c.ends_with(" Tattoos");
            let placed = (app.tab == cac_ui::app::Tab::Tattoos)
                .then_some(pick_it)
                .flatten()
                .filter(|(_, it)| is_tattoo(&it.category))
                .map(|(item, it)| crate::card_capture::tattoo_menu_frame(&cat_of, item, &it.category));
            // on the Tattoos tab the tattoo tried on now frames the camera by its own area, parlor style (owner 12-10
            // run 11: "it's not properly showcasing the tattoos I'm choosing like the parlor does"); else the chip
            let hovered: Option<&str> = (app.tab == cac_ui::app::Tab::Tattoos)
                .then_some(pick_it)
                .flatten()
                .map(|(_, it)| it.category.as_str())
                .filter(|c| is_tattoo(c));
            // a hovered Underwear piece frames by its finer slot: a bra at the chest, briefs at the hips (owner 12-11);
            // Bracelets/Watches frame whichever wrist the mesh actually sits on; Body Chains frame the upper torso.
            let hovered = hovered.or_else(|| {
                let (item, it) = pick_it?;
                match (it.category.as_str(), app.current_category()) {
                    ("Underwear", Some("Underwear")) => Some(crate::probe_logic::underwear_part(&it.name).unwrap_or("Underwear")),
                    // a hovered piercing frames by its place: nose and brow pieces the face (owner 12-12)
                    ("Piercings & Earrings", Some("Piercings & Earrings" | "Accessories") | None) => crate::probe_logic::piercing_part(&it.name),
                    ("Bracelets" | "Watches", _) => Some(crate::probe_logic::wrist_part(item)),
                    ("Necklaces & Chains", _) => crate::probe_logic::necklace_part(&it.name),
                    ("Nails", _) if crate::nails_logic::wants_feet_camera(&it.category, &it.name) => Some("Toenails"),
                    _ => None,
                }
            });
            // "All" chosen (no category): the piece tried on now frames by its own category (owner 12-12: "when in
            // \"all\" camera isn't moved to proper area"); nothing tried on, the tab's own framing
            let hovered = hovered.or_else(|| {
                if app.current_category().is_some() {
                    return None;
                }
                pick_it.map(|(_, it)| it.category.as_str())
            });
            let cat = hovered.or_else(|| app.current_category());
            let v = if matches!(app.tab, cac_ui::app::Tab::Body | cac_ui::app::Tab::Skin) {
                facing = 0.0;
                crate::section_cam::View::Whole
            } else if let Some(panel_idx) = app.addon_panel_shown() {
                facing = 0.0;
                let pv = crate::addon_host::panel_camera_view(panel_idx)
                    .and_then(crate::section_cam::view_from)
                    .unwrap_or(crate::section_cam::View::Whole);
                if pv == crate::section_cam::View::Upper {
                    menu_ovr = crate::section_cam::pack_aim_override_ext(0.0, Some(0.58), -0.045, false);
                }
                pv
            } else if matches!(app.tab, cac_ui::app::Tab::Face | cac_ui::app::Tab::Eyes) || app.fur_colour_mask_only() {
                facing = 0.0;
                crate::section_cam::View::Face
            } else {
                match cat {
                    Some(c) => {
                        facing = crate::section_cam::facing_of(c);
                        crate::section_cam::view_of(c)
                    }
                    None => crate::section_cam::view_of_tab(cac_ui::app::TABS.iter().find(|t| t.0 == app.tab).map_or("", |t| t.1)),
                }
            };
            match placed {
                Some((pv, pf, pa, po)) if pv != 0 || pa != 0 || po != 0 => {
                    facing = pf;
                    menu_aim = pa;
                    menu_ovr = po;
                    pv
                }
                _ => crate::section_cam::view_index(v),
            }
        } else {
            255
        };
        crate::section_cam::MENU_AIM.store(menu_aim, std::sync::atomic::Ordering::Relaxed);
        crate::section_cam::MENU_AIM_OVERRIDE.store(menu_ovr, std::sync::atomic::Ordering::Relaxed);
        // the card capture's side while it works (a tattoo's own side, owner 12-11), else the menu's
        let facing = if presenter.is_open() { crate::card_capture::facing_override().unwrap_or(facing) } else { facing };
        crate::section_cam::WANT_FACING.store(facing.to_bits(), std::sync::atomic::Ordering::Relaxed);
        // parlor mode while the Tattoos tab is open (owner 12-11: down to underwear, a woman's hair up, once per tab)
        // the Eyes tab's colour (owner 12-13: live like the rest)
        if presenter.is_open() {
            crate::eye_colour::menu_tick();
            if crate::addon_host::is_loaded() {
                let is_female = crate::probe_logic::edited_body() == Some(cac_core::Gender::Female);
                crate::addon_host::panels_menu_tick(is_female);
            }
            crate::mask_texture::tick();
        }
        crate::probe_logic::PARLOR_TAB.store(presenter.is_open() && presenter.app().tab == cac_ui::app::Tab::Tattoos, std::sync::atomic::Ordering::Relaxed);
        // Hold all fur suit preset packs (pack 2571 for Cat/Fox/gloves/paws + pack 3850 for Wolf mask) while the Fur tab is open
        static FUR_TAB_WARM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let fur_open = presenter.is_open() && presenter.app().tab == cac_ui::app::Tab::Fur;
        if fur_open != FUR_TAB_WARM.swap(fur_open, std::sync::atomic::Ordering::Relaxed) {
            if fur_open {
                let mut items = Vec::new();
                for p in cac_core::mat_override::SUIT_PRESETS {
                    items.push(p.mask);
                    items.extend_from_slice(p.zone_items);
                }
                crate::pack_hold::note_warm(items);
            } else {
                crate::pack_hold::note_warm(std::iter::empty());
            }
        }
        // External add-on tab strip mode: strip clothing while on the add-on tab without altering base
        crate::probe_logic::ADDON_TAB.store(presenter.is_open() && presenter.app().tab == cac_ui::app::Tab::Addon, std::sync::atomic::Ordering::Relaxed);
        crate::probe_logic::MASK_HIDE_TAB.store(
            presenter.is_open()
                && crate::card_capture::view_override().is_none()
                && matches!(presenter.app().tab, cac_ui::app::Tab::Hair | cac_ui::app::Tab::Eyes | cac_ui::app::Tab::Face),
            std::sync::atomic::Ordering::Relaxed,
        );
        // the nail pose while the Nails category is open (owner 12-11: nails were hidden in a clenched fist)
        crate::anim_play::NAILS_TAB.store(presenter.is_open() && presenter.app().current_category() == Some("Nails"), std::sync::atomic::Ordering::Relaxed);
        // the makeup pose while any Makeup face sub-category is open, and the grin/teeth pose while Grills is open
        let cur_cat = presenter.app().current_category();
        crate::anim_play::MAKEUP_TAB.store(
            presenter.is_open() && matches!(cur_cat, Some("Makeup" | "Lipstick" | "Eyeshadow" | "Eyeliner" | "Blush" | "Brows" | "Lashes")),
            std::sync::atomic::Ordering::Relaxed,
        );
        crate::anim_play::GRILLZ_TAB.store(
            presenter.is_open() && matches!(cur_cat, Some("Grills" | "Grillz Color")),
            std::sync::atomic::Ordering::Relaxed,
        );
        let view = if presenter.is_open() { crate::tint_test::view_override().or_else(crate::card_capture::view_override).unwrap_or(view) } else { view };
        // the stage's centre for the section camera's sideways shift (section_cam STAGE_CX), from this frame's layout
        {
            let g = presenter.app().geo();
            if g.w > 0.0 && g.h > 0.0 {
                let cx = (g.centre.x + g.centre.w / 2.0) / g.w;
                crate::section_cam::STAGE_CX.store(cx.to_bits(), std::sync::atomic::Ordering::Relaxed);
                crate::section_cam::STAGE_ASPECT.store((g.w / g.h).to_bits(), std::sync::atomic::Ordering::Relaxed);
            }
        }
        crate::section_cam::WANT_VIEW.store(view, std::sync::atomic::Ordering::Relaxed);
        if !presenter.is_open() {
            crate::card_capture::ui_tick(false, false);
            if was_open {
                menu_closed();
                crate::probe_logic::EDITED_BODY.store(0, Relaxed);
                last_host_pairs = None;
                was_open = false;
            }
            arrows_held = [false; 4];
            a_down_at = None;
            a_fired = false;
            mouse_hold.clear();
            start_hold.clear();
            l3_hold.clear();
            if !crate::section_cam::user_on() {
                crate::section_cam::user_reset();
                section_cam_toggle_log(true, "menu_closed");
            }
            if wear_card {
                crate::probe_live::emit_ext("player_wear_cancelled", &[("why", "menu closed".into())]);
                wear_card = false;
            }
            if !crate::player_wear::busy() {
                crate::player_wear::forget_base();
            }
            // people we made and the other lead's copy go with the menu (preview_copy); the next opening starts on Me
            crate::target::reset_on_close();
            if let Ok(mut pv) = MODEL_PREVIEW.lock() {
                *pv = None; // the close already put the target back to Me
            }
            wheel.tick(&mut presenter, &SINK, now, hooks::pad_is_playstation());
            vignette.tick(&mut presenter);
            continue;
        }
        wheel.menu_open();
        vignette.tick(&mut presenter);
        was_open = true;
        hooks::block_title_if_open();
        hooks::drain_into_pointer(&SINK, presenter.pointer_mut());
        let mut keys = Vec::new();
        let search_focused = presenter.app().search_focused();
        let pending_actions = crate::hotkeys::take_pending_actions();
        if pending_actions & crate::hotkeys::ACT_SECTION_CAM != 0 {
            section_cam_toggle_log(crate::section_cam::toggle_user(), "action");
        }
        if !search_focused {
            if pending_actions & crate::hotkeys::ACT_CYCLE_FOCUS != 0 {
                keys.push(Key::StudioFocus);
            }
            if pending_actions & crate::hotkeys::ACT_SAVE_LOOK != 0 {
                keys.push(Key::Save);
            }
            if pending_actions & crate::hotkeys::ACT_WEAR_LOOK != 0 {
                keys.push(Key::Wear);
            }
        }
        while let Some(e) = SINK.pop_key() {
            let shift = hooks::shift_held(&SINK);
            if let Some(i) = [0x26u16, 0x28, 0x25, 0x27].iter().position(|&v| v == e.vk) {
                arrows_held[i] = e.down;
            }
            if e.down {
                if let Some(k) = key_of(e.vk, shift) {
                    // StudioFocus, Save, and Wear are handled by PengVIn's Hotkey Editor actions
                    // so rebinding them never double-fires on the old hardcoded keys.
                    if matches!(k, Key::StudioFocus | Key::Save | Key::Wear) {
                        continue;
                    }
                    if shift && k == Key::Accept {
                        COMBINE_NEXT.store(true, Relaxed);
                    }
                    keys.push(k);
                }
            }
        }
        hooks::poll_sdl_pad();
        let mut pad = SINK.pad();
        // a tap that began and ended between two ticks still counts once (it is down for this tick only)
        pad.buttons |= SINK.take_sdl_presses();
        keys.extend(pad_keys(pad_prev, pad.buttons, (lt_prev, pad.lt), (rt_prev, pad.rt)));
        // the D-pad with RB held is the close chord, not navigation
        let dpad = |bit: u16| pad.buttons & bit != 0 && pad.buttons & 0x200 == 0;
        keys.extend(start_hold.step(now, pad.buttons & keymap::PAD_START != 0));
        let l3 = l3_hold.step(now, pad.buttons & keymap::PAD_L3 != 0);
        if l3 == Some(keymap::TapHoldEv::Hold) {
            section_cam_toggle_log(crate::section_cam::toggle_user(), "pad");
        }
        keys.extend(keymap::l3_key(l3));
        // A: tap = Accept on release, hold = Accept that combines
        if pad.buttons & keymap::PAD_A != 0 {
            let since = *a_down_at.get_or_insert(now);
            if !a_fired && now.saturating_sub(since) >= keymap::A_HOLD_MS {
                a_fired = true;
                COMBINE_NEXT.store(true, Relaxed);
                keys.push(Key::Accept);
            }
        } else if a_down_at.take().is_some() {
            if !a_fired {
                keys.push(Key::Accept);
            }
            a_fired = false;
        }
        let held = [arrows_held[0] || dpad(0x1), arrows_held[1] || dpad(0x2), arrows_held[2] || dpad(0x4), arrows_held[3] || dpad(0x8)];
        keys.extend(repeat.step(now, held));
        let mut stick = cac_input_pure::shape::stick(pad.rx, pad.ry, cac_input_pure::shape::STICK_DEAD_ZONE);
        let mut left = cac_input_pure::shape::stick(pad.lx, pad.ly, cac_input_pure::shape::STICK_DEAD_ZONE);
        let trig = cac_input_pure::shape::zoom(pad.lt, pad.rt, cac_input_pure::shape::TRIGGER_DEAD_ZONE);
        let pad_used = pad.buttons != pad_prev || pad.lt >= 128 || pad.rt >= 128 || stick != (0.0, 0.0) || left != (0.0, 0.0);
        // owner 12-12: with the pad's selector on a colour wheel the left stick picks the hue on the outer ring and the
        // right stick moves in the inner square; R3 there swaps the sticks between the wheel and the camera (and is no
        // compare hold)
        let wheel_selected = presenter.app().wheel_selected();
        let r3_down = pad.buttons & keymap::PAD_R3 != 0;
        if wheel_selected && r3_down && pad_prev & keymap::PAD_R3 == 0 {
            presenter.app_mut().toggle_wheel_cam();
        }
        if presenter.app().wheel_sticks_on() {
            presenter.app_mut().wheel_stick(left, stick, dt as f32 / 1000.0);
            stick = (0.0, 0.0);
            left = (0.0, 0.0);
        }
        (pad_prev, lt_prev, rt_prev) = (pad.buttons, pad.lt, pad.rt);
        // while the section camera draws, the right stick turns the character/pitch, triggers zoom (RT in, LT out),
        // and the left stick moves the physical camera left/right in the world and up/down in height
        let section = crate::section_cam::active();
        if section {
            let s = dt as f32 / 1000.0;
            crate::section_cam::orbit(-stick.0 * 2.2 * s, stick.1 * 1.4 * s, (-trig * 1.6 * s).exp());
            if left.0 != 0.0 {
                crate::section_cam::orbit_cam(left.0 * 2.2 * s);
            }
            if left.1 != 0.0 {
                crate::section_cam::pan_z(left.1 * 1.1 * s);
            }
        }
        // the camera widget under the character drives the section camera while it draws (buttons, keys, drag, wheel)
        presenter.app_mut().set_section_cam(section);
        let w = presenter.app_mut().take_section_cam_input();
        if section && !w.is_empty() {
            if w.reset {
                crate::section_cam::orbit_reset();
                crate::preview_copy::note("cam_widget", "reset=true frame=None yaw_to=None");
            }
            crate::section_cam::orbit(w.dyaw, w.dpitch, w.zoom);
        }
        let mut pointer = presenter.pointer_mut().drain();
        let combinable = presenter.app().combinable_hit_at(pointer.pos);
        if pointer.click && hooks::shift_held(&SINK) {
            if let Some(hit) = combinable {
                pointer.click = false;
                let _ = mouse_hold.step(now, false, false, None);
                if presenter.app_mut().combine_hit(hit) {
                    COMBINE_NEXT.store(true, Relaxed);
                }
                presenter.wake();
            }
        } else {
            match mouse_hold.step(now, pointer.click, pointer.left_down, combinable) {
                Some(keymap::ClickHoldEv::Click) => {
                    pointer.click = true;
                }
                Some(keymap::ClickHoldEv::Combine(hit)) => {
                    pointer.click = false;
                    if presenter.app_mut().combine_hit(hit) {
                        COMBINE_NEXT.store(true, Relaxed);
                    }
                    presenter.wake();
                }
                None => {
                    pointer.click = false;
                }
            }
        }
        let compare_held = (!search_focused && crate::hotkeys::is_compare_down()) || (r3_down && !wheel_selected);
        let raw = RawFrame { pointer, keys, compare_held, pad: pad_used };
        let owner_input = crate::card_capture::owner_input(&raw);
        if let Some(h) = host.as_mut() {
            let sample = crate::gate_feed::sample();
            let rep = h.tick(presenter.app_mut(), sample.as_deref());
            for line in rep.log {
                log(&line);
            }
        }
        // items with a live other-body twin (add_items) fit both bodies in the grid
        if let Ok(l) = crate::add_items_logic::LIVE_TWINS.try_read() {
            let items: Vec<u32> = l.iter().map(|t| t.item).collect();
            presenter.app_mut().set_cross_fit(&items);
        }
        let epoch = crate::fitting::session();
        let mut refused: Vec<u32> = keeps.iter().filter(|k| k.2 != epoch).map(|k| k.1).collect();
        keeps.retain(|k| k.2 == epoch);
        for (id, seen) in crate::fitting::take_seen(|id| keeps.iter().any(|k| k.0 == id)) {
            let Some(kept) = seen.finished_keep() else { continue };
            if let Some(i) = keeps.iter().position(|k| k.0 == id) {
                let item = keeps.swap_remove(i).1;
                if !kept {
                    refused.push(item);
                }
            }
        }
        for item in refused {
            presenter.app_mut().report_wear_refused(item);
        }
        // kept items show as worn: the takeover's base look + variants (`published_pairs`), while the preview copy is up
        let copy_up = crate::target::status().copy != 0;
        let host_pairs = if copy_up { crate::player_wear::published_pairs(epoch) } else { None };
        let pairs_changed = last_host_pairs.as_ref() != Some(&host_pairs);
        let copy_slots = if copy_up { crate::player_wear::copy_worn_slots() } else { Vec::new() };
        let whose = crate::outfits_logic::swap().map(|s| s.name);
        let slots_changed = last_copy_slots != copy_slots || last_whose != whose;
        if pairs_changed || slots_changed {
            let mut merged_slots = copy_slots.clone();
            if let Some(pairs) = &host_pairs {
                for p in pairs {
                    if !merged_slots.iter().any(|(i, _)| *i == p.item) {
                        if let Some(slot) = crate::people_slots::learned_slot(p.item) {
                            merged_slots.push((p.item, slot));
                        }
                    }
                }
            }
            let app = presenter.app_mut();
            app.set_copy_drawn(copy_slots.iter().map(|(i, _)| *i));
            let labels = crate::probe_logic::worn_piece_labels(&merged_slots, whose, &|i| app.names_item(i));
            app.set_worn_labels(labels);
            if pairs_changed {
                app.set_host_worn_pairs(host_pairs.clone());
                last_host_pairs = Some(host_pairs.clone());
            }
            last_copy_slots = copy_slots;
            last_whose = whose;
        }
        // an outfit card whose look is the base shows as worn too
        if pairs_changed || last_outfits_ver != outfits_version {
            last_outfits_ver = outfits_version;
            let outfits = host_pairs
                .as_ref()
                .map(|p| {
                    let ids: Vec<u32> = p.iter().map(|x| x.item).collect();
                    crate::outfits_logic::worn_cached(&ids).0
                })
                .unwrap_or_default();
            presenter.app_mut().set_host_outfits(outfits);
        }
        // a model change in flight: the applied card reads Loading..., Apply waits
        presenter.app_mut().set_model_swap_busy(crate::model_swap::busy());
        // a swapped-in model that is not a player rig takes none of the player catalog (greyed cards)
        presenter.app_mut().set_foreign_model(crate::model_swap::foreign_catalog());
        let pressed = raw.pointer.click;
        presenter.tick(now, dt, &raw);
        if let Some((cw, mat)) = crate::saved_looks::take_ui_books() {
            presenter.app_mut().set_colourways(cw);
            presenter.app_mut().set_mat_overrides(mat);
        }
        if let Some((lead, looks)) = presenter.app_mut().take_saved_dirty() {
            crate::saved_looks::save_lead(lead, &looks);
        }
        if let Some(look) = presenter.app_mut().take_applied_look() {
            let owner = crate::player_wear::target();
            let (items, vars) = crate::saved_looks::split_look_pieces(&look);
            let lead = presenter.app().edited_body();
            let bump = crate::saved_looks::apply_live_extras(lead, &look, presenter.app_mut());
            crate::saved_looks::queue_apply_when_ready(owner, lead, None, items, vars, "saved_look", bump);
        }
        if pressed {
            // every mouse press: where it landed and what it hit (capped by the log's own budget)
            let raw = hooks::pointer_debug();
            crate::preview_copy::note("click", &format!("{}{raw}", presenter.app().hit_debug()).replace(' ', "_"));
        }
        // A / click / Enter keeps it on the copy; a held A or held left-click combines
        let combine = COMBINE_NEXT.load(Relaxed);
        for (item, style) in presenter.app_mut().take_kept_styled() {
            let epoch = crate::fitting::session();
            let id = crate::fitting::ask_in(epoch, crate::fitting::Op::Keep { item, style: style.unwrap_or(0), combine });
            if keeps.len() < 64 {
                keeps.push((id, item, epoch));
            }
        }
        // the takeover could not wear a kept piece: its WORN badge goes back with a note
        for item in crate::probe_logic::Takeover::take_wear_refused() {
            presenter.app_mut().report_wear_refused(item);
        }
        // Wear on the player: only after the confirm card's Wear (player_wear.rs does it on the script thread)
        let card = presenter.app().wear_confirm_open();
        if card && !wear_card {
            crate::probe_live::emit_ext("player_wear_confirm_shown", &[]);
        }
        let asked = presenter.app_mut().take_wear();
        if asked {
            // a character put on the Protagonist Swap way while the menu was open stays (Wear keeps it)
            if let Ok(mut t) = PSWAP_TRIAL.lock() {
                *t = None;
            }
            if let Some(crate::target::Kind::Stand(k)) = crate::target::status().kind {
                // a character tried on: Wear makes the player this person, as dressed now; one of the other body is also
                // kept for the next save-load, when Protagonist Swap builds the lead as them on their own body
                crate::target::ask_play();
                let lead = crate::model_swap::original_lead().or_else(crate::add_items::player_body);
                if let (Some(l @ (Gender::Female | Gender::Male)), Some(them)) = (lead, body_of_key(k)) {
                    if l != them && crate::PROTAG_SWAP_LOADED.load(Relaxed) {
                        crate::pswap::settings::next_body(Some((l == Gender::Female, k)));
                    }
                }
            } else if presenter.app().wear_changes_outfit() {
                presenter.app_mut().lead.wore_this_session |= crate::player_wear::request();
            } else {
                crate::player_wear::request_saves_only();
            }
        } else if wear_card && !card {
            crate::probe_live::emit_ext("player_wear_cancelled", &[("why", "cancel".into())]);
        }
        wear_card = card;
        for (text, good) in crate::player_wear::take_notes() {
            presenter.app_mut().show_notice(&text, if good { cac_ui::app::Tone::Good } else { cac_ui::app::Tone::Warn });
        }
        // who the menu edits (owner 12-11): the Character screen's selector, swap, Keep / Play as NPC (target.rs)
        target_ops(presenter.app_mut());
        // Set photo spot (Looks tab): the script thread saves the player's place for the card capture's photo session
        if presenter.app_mut().take_photo_spot() {
            crate::photo_spot::request_set();
        }
        for (text, good) in crate::photo_spot::take_notes() {
            presenter.app_mut().show_notice(&text, if good { cac_ui::app::Tone::Good } else { cac_ui::app::Tone::Warn });
        }
        COMBINE_NEXT.store(false, Relaxed); // only the commit of this frame combines
        if let Some(off) = presenter.app_mut().take_wear_hover() {
            crate::fitting::ask(crate::fitting::Op::PreviewOff(off));
        }
        for item in presenter.app_mut().take_removed() {
            crate::fitting::ask(crate::fitting::Op::Remove(item));
        }
        // None / Default cards (Modmee ui2): one base change each on the copy
        for (off, on) in presenter.app_mut().take_kind_changes() {
            crate::fitting::ask(crate::fitting::Op::KindChange(off, on));
        }
        // Looks tab: Export / Import of shared character files (files only; cac_core::impex)
        if let Some((name, look)) = presenter.app_mut().take_export() {
            let female = match presenter.app().edited_body() {
                Gender::Female => Some(true),
                Gender::Male => Some(false),
                Gender::Any => None,
            };
            match crate::characters::export(&name, &look, &impex_cat, female) {
                Ok(file) => presenter.app_mut().show_notice(&format!("Exported to {}/{file}", cac_core::impex::FOLDER), cac_ui::app::Tone::Good),
                Err(why) => {
                    log(&format!("characters: export of '{name}' failed: {why}"));
                    presenter.app_mut().show_notice(&format!("Not exported: {why}"), cac_ui::app::Tone::Warn)
                }
            }
        }
        if presenter.app_mut().take_import() {
            let (looks, notes) = crate::characters::import(&impex_cat);
            let read = looks.len();
            let added = presenter.app_mut().add_shared(looks);
            let text = match (read, notes.first()) {
                (0, Some(n)) => format!("No shared character read ({n})"),
                (0, None) => format!("No shared characters in {}", cac_core::impex::FOLDER),
                _ => format!("{read} shared characters read, {added} new{}", if notes.is_empty() { String::new() } else { format!("; {} files not read (see the log)", notes.len()) }),
            };
            presenter.app_mut().show_notice(&text, if read > 0 { cac_ui::app::Tone::Good } else { cac_ui::app::Tone::Warn });
        }
        if host.is_none() {
            model_ops(presenter.app_mut());
        }
        if presenter.app_mut().take_clean_request() {
            crate::preview_copy::CLEAN_REQUESTED.store(true, std::sync::atomic::Ordering::Release);
        }
        // undo / redo / reset (keys, pad, buttons) also step the copy's kept outfits
        for b in presenter.app_mut().take_look_actions() {
            use crate::fitting::{ask, Op};
            match b {
                cac_ui::app::Btn::Undo => _ = ask(Op::Undo),
                cac_ui::app::Btn::Redo => _ = ask(Op::Redo),
                cac_ui::app::Btn::Reset => {
                    ask(Op::Reset);
                    // a character tried and not worn goes too: back to the one of the last Wear (owner 12-16)
                    let tried = presenter.app_mut().drop_model_trial();
                    let pswap_tried = PSWAP_TRIAL.lock().is_ok_and(|t| t.is_some());
                    if tried || pswap_tried {
                        pswap_trial_closed();
                        put_back_character();
                        if !matches!(crate::target::status().kind, Some(crate::target::Kind::Me) | None) {
                            crate::target::ask(crate::target::Kind::Me);
                        }
                        log("model: Reset: back to the character of the last Wear");
                    }
                    // a Wear this session is where Reset goes back to: the player keeps what was worn (owner 12-17)
                }
                cac_ui::app::Btn::Save | cac_ui::app::Btn::Wear | cac_ui::app::Btn::Clean | cac_ui::app::Btn::RandomLook | cac_ui::app::Btn::RandomCharacter => {}
            }
        }
        // the card capture after the menu's own picks and keeps of this tick: they always win
        crate::card_capture::ui_tick(true, owner_input);
        // the body being edited (another lead, a stand-in), else the player's: its bad pieces are the ones hidden
        let edited_body = match crate::target::status().model {
            0 => crate::coll_dress::PLAYER_MODEL.load(std::sync::atomic::Ordering::Relaxed),
            m => m,
        };
        let hidden_now = (crate::probe_logic::UNDRAWN_REV.load(std::sync::atomic::Ordering::Relaxed), edited_body);
        if hidden_now != hidden_for {
            hidden_for = hidden_now;
            let mut hide = crate::dropped::dropped_items();
            if !crate::model_swap::foreign_catalog() {
                hide.extend(crate::card_capture::unwearable_on(edited_body));
                hide.extend(crate::probe_logic::undrawn_items());
            }
            presenter.app_mut().set_hidden_items(hide);
        }
        if now.saturating_sub(last_stats) >= 5000 {
            last_stats = now;
            // items the title keeps dropping from looks: their cards hide (crate::dropped)
            // plus the pieces this body never draws, and clothes the title left off a look (owner 12-16: remove them)
            let mut hide = crate::dropped::dropped_items();
            if !crate::model_swap::foreign_catalog() {
                hide.extend(crate::card_capture::unwearable_on(edited_body));
                hide.extend(crate::probe_logic::undrawn_items());
            }
            presenter.app_mut().set_hidden_items(hide);
            presenter.app_mut().set_unshown_items(crate::dropped::unshown_items());
            log(&format!("overlay: {} canvases published; input hooks: {}", presenter.published, hooks::stats_line()));
        }
    }
    if presenter.is_open() {
        presenter.close();
        menu_closed();
    }
    wheel.close(&mut presenter, "shutdown");
}

/// The Character screen's target block: the host's view in, the asks out, the answers as notices.
fn target_ops(app: &mut App) {
    use cac_ui::app::Tone;
    use cac_ui::target_select::{Choice, Current, TargetAsk, TargetView};
    use crate::target::Kind;
    let st = crate::target::status();
    let gender = |m: bool| if m { Gender::Male } else { Gender::Female };
    // the edited lead decides the body the menu lists for, and which lead's own menu state is shown
    if let (Some(Kind::Me | Kind::Partner), Some(m)) = (st.kind, st.lead_male()) {
        app.set_edited_lead(gender(m));
    }
    let edited_male = st.lead_male().unwrap_or(st.played_male.unwrap_or(true));
    let current = st.kind.map(|k| match k {
        Kind::Me => Current::Lead { male: edited_male, partner: false },
        Kind::Partner => Current::Lead { male: edited_male, partner: true },
        Kind::Nearest => Current::Nearest,
        Kind::Create(_) => Current::Created,
        Kind::Stand(_) => Current::Standing,
    });
    app.set_target_view(TargetView {
        available: crate::preview_copy::ENABLED.load(Relaxed),
        current,
        played: st.played_male.map(gender),
        npc_model: st.npc_model(),
        kept: st.kept,
        playing_npc: st.playing_other,
        busy: st.busy,
        // the other lead edited (Partner): their Protagonist Swap character, not the played lead's look (owner 12-16:
        // Restore on Lucia showed Jason's "Wear ...'s look")
        look: if st.kind == Some(Kind::Partner) { partner_look(edited_male) } else { crate::appearance::menu_state() },
    });
    for a in app.take_target_asks() {
        log(&format!("target: {a:?} asked"));
        match a {
            TargetAsk::Select(Choice::Me) => crate::target::ask(Kind::Me),
            TargetAsk::Select(Choice::Nearest) => crate::target::ask(Kind::Nearest),
            TargetAsk::Select(Choice::Create) => {} // only through its confirm (CreateNpc)
            TargetAsk::CreateNpc { key } => crate::target::ask(Kind::Create(key)),
            TargetAsk::SwapLead => crate::target::ask_swap_lead(),
            TargetAsk::KeepNpc => crate::target::ask_keep(),
            TargetAsk::PlayAsNpc => crate::target::ask_play(),
            TargetAsk::SwitchBack if crate::model_swap::ENABLED.load(Relaxed) => crate::model_swap::ask(crate::model_swap::Ask::SwitchBack),
            TargetAsk::SwitchBack => app.show_notice("Model change is off (model_swap).", Tone::Warn),
            TargetAsk::RestoreLook => _ = own_look_back(st.kind != Some(Kind::Partner), "target: restore look"),
            TargetAsk::WearLook => crate::appearance::request_wear(),
        }
    }
    for (text, good) in crate::appearance::take_notes() {
        app.show_notice(&text, if good { Tone::Good } else { Tone::Warn });
    }
    for (text, good) in crate::target::take_notes() {
        app.show_notice(&text, if good { Tone::Good } else { Tone::Warn });
    }
}

/// The model list's one-click preview (owner 12-13: "preview character models in the Model tab by simply clicking on
/// them once"; nobody knows every character by name and Apply on each is too slow): a clicked character model is made
/// in front of the player through the Create NPC target (`target::ask(Kind::Create)`: loaded, spawned, deleted when
/// another model is clicked or the menu closes unless kept). The target from before the first preview comes back
/// when the list closes, unless the owner picked another target meanwhile. Vehicles are never previewed.
static MODEL_PREVIEW: std::sync::Mutex<Option<(crate::target::Kind, u64)>> = std::sync::Mutex::new(None);

/// A character asked to stand in the player's place (Apply, Random character): the menu waits for it.
/// Protagonist Swap's settings as they were before the menu put a character on the lead (owner 12-16: the player is left
/// alone until Wear): restored when the menu closes without Wear. None: nothing tried this way.
static PSWAP_TRIAL: std::sync::Mutex<Option<crate::pswap::settings::Snapshot>> = std::sync::Mutex::new(None);

/// Set when `pswap_trial_closed` put the settings back; read once by the close-without-Wear model revert.
static PSWAP_TRIAL_PUT_BACK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The edited other lead's Protagonist Swap character for Restore Original: shown only while one is on (their own
/// look has nothing to restore).
fn partner_look(male: bool) -> Option<(bool, String)> {
    let c = crate::pswap::settings::character(usize::from(male));
    (crate::PROTAG_SWAP_LOADED.load(Relaxed) && c.key != 0).then(|| (true, c.name.to_string()))
}

/// Back to the model the menu was opened with (a character worn before stays).
fn put_back_character() {
    match OPEN_MODEL.load(std::sync::atomic::Ordering::Relaxed) {
        0 => {
            // the Protagonist Swap settings were already put back as they were at open
            if !PSWAP_TRIAL_PUT_BACK.swap(false, Relaxed) {
                _ = own_look_back(!crate::PROTAG_SWAP_LOADED.load(Relaxed), "model: switch back");
            }
            if crate::model_swap::playing_other() {
                crate::model_swap::ask(crate::model_swap::Ask::SwitchBack);
            }
        }
        m => crate::model_swap::ask(crate::model_swap::Ask::Become(m)),
    }
}

/// Keeps Protagonist Swap's settings once, before the menu's first character change on the lead.
fn pswap_trial_begin() {
    let Ok(mut t) = PSWAP_TRIAL.lock() else { return };
    if t.is_none() {
        let mut kept = crate::pswap::settings::snapshot();
        // a character of the other body on a lead's own skeleton (left by the build before the body check, 12-16:
        // Jason wore dj_sj_manager) is not put back: Reset and close give the lead their own look. One on their own
        // body (worn, then a save load) stays.
        for (lead, name, body) in [(0, "lucia", Gender::Female), (1, "jason", Gender::Male)] {
            let c = kept.leads[lead].who;
            if c.key != 0 && !kept.leads[lead].body && body_of_key(c.key).is_some_and(|b| b != body) {
                log(&format!("model: {name} wore {} of the other body on their own skeleton: not kept", c.id));
                kept.as_themself(lead);
            }
        }
        *t = Some(kept);
    }
}

fn menu_closed() {
    hooks::on_close();
    crate::eye_colour::menu_closed();
    crate::addon_host::panels_menu_closed();
    crate::fitness::menu_closed();
    pswap_trial_closed();
    crate::fitting::forget_pick();
}

/// The menu closed: a character tried on the lead and not worn goes, the lead's own setting comes back.
fn pswap_trial_closed() {
    let Some(before) = PSWAP_TRIAL.lock().ok().and_then(|mut t| t.take()) else { return };
    crate::pswap::settings::restore_snapshot(&before);
    // a lead back to themself loses the tried person's look pick too, as Restore original does (owner 12-17: Reset
    // after Random character left Hammerlady's look on Lucia)
    for (lead, tag) in [(0usize, "lucia"), (1, "jason")] {
        if crate::pswap::settings::character(lead).key == 0 {
            crate::appearance::story_dropped(tag == "lucia");
        }
    }
    crate::coll_dress::mark_player_pairs_stale();
    crate::fitting::rebase();
    PSWAP_TRIAL_PUT_BACK.store(true, Relaxed);
    log("model: not worn: the character tried on the lead goes (Protagonist Swap settings put back)");
}

/// A person's body: the people list, then Protagonist Swap's roster.
fn body_of_key(key: u64) -> Option<Gender> {
    if let Some(f) = PEOPLE.get().and_then(|l| l.get(key)).and_then(|p| p.female) {
        return Some(if f { Gender::Female } else { Gender::Male });
    }
    match crate::pswap::roster::ALL.iter().find(|c| c.2 == key).map(|c| c.3) {
        Some(b'f') => Some(Gender::Female),
        Some(b'm') => Some(Gender::Male),
        _ => None,
    }
}

/// The keys a random character is picked from: people and story characters of the lead's body.
fn same_body_keys(lead: Gender) -> Vec<u64> {
    let mut keys: Vec<u64> = PEOPLE.get().map(|l| l.iter().map(|p| p.key).collect()).unwrap_or_default();
    keys.extend(crate::pswap::roster::ALL.iter().map(|c| c.2));
    keys.retain(|k| body_of_key(*k) == Some(lead));
    keys.sort_unstable();
    keys.dedup();
    keys
}
static STAND_ASKED: std::sync::Mutex<Option<u64>> = std::sync::Mutex::new(None);

fn model_preview(app: &mut App, select: Option<u64>) {
    use crate::target::Kind;
    let Ok(mut pv) = MODEL_PREVIEW.lock() else { return };
    if let Some(key) = select {
        let is_ped = app.model_browser().entry(key).is_some_and(|e| e.class() != cac_core::model_facts::ModelClass::Vehicle);
        if !is_ped {
            return;
        }
        // a refused preview drops the target to Me (target::refuse): still the same preview session, keep its prior;
        // only a target the owner picked meanwhile (Nearest, Partner) starts a new one
        let prior = match (*pv, crate::target::wanted()) {
            (Some((prior, _)), Kind::Create(_) | Kind::Stand(_) | Kind::Me) => prior,
            // a Create target is a made person: the restore would make a second one, so the session goes back to Me
            (_, Kind::Create(_)) => Kind::Me,
            (_, w) => w,
        };
        // If the selected model is the played lead, switch preview target to Me (spawning a
        // standalone Create ped of the played lead has worn=0 and renders invisible).
        let is_own_lead = match crate::add_items::player_body() {
            Some(cac_core::Gender::Female) => key == 0x6b13_b6b4_3f95_9856,
            Some(cac_core::Gender::Male) => key == 0xfbf1_dae4_1545_b75d,
            _ => false,
        };
        if is_own_lead {
            log(&format!("model: preview {key:#x} is own lead (target Me)"));
            crate::target::ask(Kind::Me);
            *pv = Some((prior, key));
            return;
        }
        log(&format!("model: preview {key:#x} (back to {} on close)", prior.tag()));
        crate::target::ask(Kind::Stand(key));
        *pv = Some((prior, key));
        return;
    }
    if let Some((prior, shown)) = *pv {
        if !app.model_browser_open() {
            if crate::target::wanted() == Kind::Stand(shown) {
                log(&format!("model: preview {shown:#x} closed, target back to {}", prior.tag()));
                crate::target::ask(prior);
            }
            *pv = None;
        }
    }
}

/// Ends a model preview at once (Apply, Switch back, menu closed): the preview person goes, the target is Me.
fn end_model_preview() {
    let Ok(mut pv) = MODEL_PREVIEW.lock() else { return };
    if let Some((_, shown)) = pv.take() {
        if crate::target::wanted() == crate::target::Kind::Stand(shown) {
            log(&format!("model: preview {shown:#x} ended"));
            crate::target::ask(crate::target::Kind::Me);
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ApplyRoute {
    WearStory(String),
    RestoreOwnLead,
    EntitySwap(u64),
}

/// Pure routing for Model tab Apply: applying the played lead's own model key restores their own look (avoiding
/// `"Already this model."`), story cast entries dress via story look swap, and everything else uses EntitySwap.
fn apply_route(
    key: u64,
    player_body: Option<Gender>,
    cast_id: Option<String>,
    pswap_loaded: bool,
    playing_other: bool,
) -> ApplyRoute {
    let is_own_lead = matches!(
        (player_body, key),
        (Some(Gender::Female), cac_core::LUCIA_KEY) | (Some(Gender::Male), cac_core::JASON_KEY)
    );
    if is_own_lead && (pswap_loaded || playing_other) {
        return ApplyRoute::RestoreOwnLead;
    }
    if let Some(id) = cast_id {
        return ApplyRoute::WearStory(id);
    }
    if is_own_lead {
        return ApplyRoute::RestoreOwnLead;
    }
    ApplyRoute::EntitySwap(key)
}

/// The model list's Apply and Switch back (no studio bridge): a model change through `model_swap` (`model_swap = on`),
/// else answered with a plain refusal so the buttons are usable again. Answers come back on later ticks.
fn own_look_back(restore: bool, why: &str) -> Result<(), String> {
    if restore {
        crate::appearance::request_restore();
    }
    if !crate::PROTAG_SWAP_LOADED.load(Relaxed) {
        return Ok(());
    }
    let lead = crate::protag_swap_dress(None).inspect_err(|e| log(&format!("{why}: Protagonist Swap not reset: {e}")))?;
    crate::appearance::story_dropped(lead == "lucia");
    crate::coll_dress::mark_player_pairs_stale();
    crate::fitting::rebase();
    log(&format!("{why}: {lead} back to own look (Protagonist Swap)"));
    Ok(())
}

fn wear_as(app: &mut App, key: u64, who: &str, name: &str, lead: Option<Gender>, playing_other: bool) {
    use cac_ui::app::Tone;
    let pswap = crate::PROTAG_SWAP_LOADED.load(Relaxed);
    let dressed = match lead {
        _ if pswap => {
            pswap_trial_begin();
            crate::protag_swap_dress(Some(who)).inspect(|l| crate::appearance::story_picked(*l == "lucia", key, name))
        }
        Some(Gender::Female) => crate::appearance::wear_story(true, key, who),
        Some(Gender::Male) => crate::appearance::wear_story(false, key, who),
        _ => Err("the played lead is not known yet".into()),
    };
    match dressed {
        Ok(l) => {
            log(&format!("model: {key:#x} ({name}): {l} wears their look ({})", if pswap { "Protagonist Swap" } else { "own look swap" }));
            if playing_other {
                crate::model_swap::ask(crate::model_swap::Ask::SwitchBack);
            }
            if pswap {
                keep_lead_target();
            }
            if pswap && !crate::pswap::wears::dress_pending() {
                app.show_notice("Nothing changed: already wearing this.", Tone::Good);
            } else {
                app.show_notice(&format!("Loading {name}..."), Tone::Good);
            }
        }
        Err(e) => {
            log(&format!("model: {key:#x} ({name}): not dressed: {e}"));
            app.show_notice(&format!("Could not wear this character: {e}"), Tone::Bad);
        }
    }
    app.set_action_result(cac_ui::model_browser::PendingOp::Apply);
}

fn model_ops(app: &mut App) {
    use cac_ui::app::Tone;
    use cac_ui::model_browser::{BrowserAction, PendingOp};
    use cac_core::models::Mechanism;
    let on = crate::model_swap::ENABLED.load(Relaxed);
    model_preview(app, None);
    static MECH_SET: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if on && !MECH_SET.swap(true, Relaxed) {
        app.set_model_mechanism(Mechanism::EntitySwap); // Apply = "Become this model" by default
    }
    for a in app.take_browser_actions() {
        // Apply / Switch back while a preview is shown: the preview person goes first (owner picks a model to become;
        // restoring the old target afterwards could refuse a Partner target while playing another model)
        if matches!(a, BrowserAction::Apply { .. } | BrowserAction::SwitchBack) {
            end_model_preview();
        }
        // a story character is worn the Protagonist Swap way (the lead keeps its model); only NPCs change model
        let cast_id = |key: u64| crate::STORY_CAST.get().and_then(|c| c.id_of(key).map(str::to_string));
        if let BrowserAction::Apply { key, .. } = a {
            let pswap = crate::PROTAG_SWAP_LOADED.load(Relaxed);
            let playing_other = crate::model_swap::playing_other();
            // While playing another model/NPC, `PLAYER_BODY` reflects the NPC's gender; consult `original_lead` first (P1-1).
            let lead_body = edited_lead();
            // a person of the lead's own body with looks of its own is put on the lead the Protagonist Swap way (owner
            // 12-16: no spawn, the rig stays, cutscenes keep the look); anyone else is tried on in the player's place
            let same_body = lead_body.is_some() && body_of_key(key) == lead_body;
            let looks = || crate::guard::guarded(|| crate::pswap::wears::looks_of(key)).ok().flatten().map_or(0, |l| l.2);
            if pswap && same_body && cast_id(key).is_none() && lead_body != Some(Gender::Any) && looks() > 0 {
                let hex = format!("{key:#018x}");
                let name = PEOPLE.get().and_then(|l| l.get(key)).map_or(hex.clone(), |p| p.label.clone());
                wear_as(app, key, &hex, &name, lead_body, playing_other);
                continue;
            }
            match apply_route(key, lead_body, cast_id(key), pswap, playing_other) {
                ApplyRoute::WearStory(id) if on && !same_body => {
                    // tried on in the player's place like anyone else (owner 12-16: leave the player alone until Wear; a
                    // story pick dressed the real lead while the last person tried on still stood, invisible)
                    log(&format!("model: try on story cast {id} ({key:#x}) asked"));
                    crate::target::ask(crate::target::Kind::Stand(key));
                    if let Ok(mut p) = STAND_ASKED.lock() {
                        *p = Some(key);
                    }
                    continue;
                }
                ApplyRoute::WearStory(id) => {
                    wear_as(app, key, &id, &id, lead_body, playing_other);
                    continue;
                }
                ApplyRoute::RestoreOwnLead => {
                    match own_look_back(!pswap, &format!("model: {key:#x} is own lead")) {
                        Ok(()) => {
                            if playing_other {
                                crate::model_swap::ask(crate::model_swap::Ask::SwitchBack);
                            }
                            app.show_notice("Back to your own look...", Tone::Good);
                        }
                        Err(e) => app.show_notice(&format!("Could not restore your own look: {e}"), Tone::Bad),
                    }
                    app.set_action_result(PendingOp::Apply);
                    continue;
                }
                ApplyRoute::EntitySwap(_) => {}
            }
        }
        if let BrowserAction::SwitchBack = a {
            _ = own_look_back(!crate::PROTAG_SWAP_LOADED.load(Relaxed), "model: switch back");
        }
        match a {
            BrowserAction::Select(key) => {
                if crate::PROTAG_SWAP_LOADED.load(Relaxed) && cast_id(key).is_some() {
                    let lead_idx = usize::from(
                        crate::model_swap::original_lead().or_else(crate::add_items::player_body)
                            == Some(cac_core::Gender::Male),
                    );
                    crate::pswap::wears::prefetch_story(lead_idx, key);
                }
                model_preview(app, Some(key));
            }
            BrowserAction::Apply { key, mechanism: Mechanism::EntitySwap, .. } if on => {
                // tried on in the player's place; the player becomes it only on Wear (owner 12-16)
                log(&format!("model: try on {key:#x} asked"));
                crate::target::ask(crate::target::Kind::Stand(key));
                if let Ok(mut p) = STAND_ASKED.lock() {
                    *p = Some(key);
                }
            }
            BrowserAction::SwitchBack if on => {
                log("model: switch back asked");
                crate::model_swap::ask(crate::model_swap::Ask::SwitchBack);
                app.show_notice("Switching back...", Tone::Active);
            }
            BrowserAction::Apply { key, .. } => {
                log(&format!("model: Apply {key:#x} not available"));
                app.show_notice(if on { "Only \"Become this model\" is available so far." } else { "Model change is off (model_swap)." }, Tone::Warn);
                app.set_action_result(PendingOp::Apply);
            }
            BrowserAction::SwitchBack => {
                app.show_notice("Model change is off (model_swap).", Tone::Warn);
                app.set_action_result(PendingOp::SwitchBack);
            }
            _ => {}
        }
    }
    // a character tried on answers the menu once it stands dressed in the player's place, or was refused
    if let Ok(mut p) = STAND_ASKED.lock() {
        if let Some(key) = *p {
            let st = crate::target::status();
            let stands = st.kind == Some(crate::target::Kind::Stand(key)) && !st.busy;
            if stands || crate::target::wanted() != crate::target::Kind::Stand(key) {
                *p = None;
                app.set_action_result(PendingOp::Apply);
            }
        }
    }
    for (back, ok, msg) in crate::model_swap::take_answers() {
        log(&format!("model: {} {}: {msg}", if back { "switch back" } else { "become" }, if ok { "done" } else { "failed" }));
        app.show_notice(&msg, if ok { Tone::Good } else { Tone::Bad });
        app.set_action_result(if back { PendingOp::SwitchBack } else { PendingOp::Apply });
    }
}
