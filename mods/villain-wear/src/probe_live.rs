//! Garment-capture self-test probes, the title side (findings/BR-probe-build.md). Pure logic, formats and the hat machine
//! are in `probe_logic` (host-tested by dll/probe-pure). Everything here is OFF unless `probe_e0 = on` or `probe_hat = on`
//! is in villain-wear-render.txt: with both off `configure` returns before writing any file or starting any thread, and
//! the frame hook's only extra work is one atomic load (`active`).
//!
//! Runs on the frame hook thread (call site 0xB0BEE3, the thread that runs the title's frame body; findings/H, BL s1),
//! inside `guard::guarded`; each title call is guarded again by `live::LiveGame` / `lookup_call`. Memory is read only with
//! `mem::bytes` (ReadProcessMemory: an unreadable address is a failed read, never a fault).
//!
//! Files beside the DLL: `villain-wear-probe.log` (append, one `VWPROBE/1` line per event, written by a writer thread so the
//! frame thread never does file I/O for log lines), `villain-wear-probe-journal.txt` (E1 only, written atomically by a
//! temporary file and rename before the first game write and at every state change), the optional item list
//! (`probe_e0_items`, default `villain-wear-probe-items.txt`; the built-in list is used without it).

use std::cell::OnceCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::Sender;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use cac_core::gate_signals::GateSignals;
use cac_core::RawSignals;

use crate::live::{LiveGame, ProcMem, Wire};
use crate::wears::probe_calls;
use crate::probe_logic::*;
use crate::{guard, mem};

const LOG_FILE: &str = "villain-wear-probe.log";
const JOURNAL_FILE: &str = "villain-wear-probe-journal.txt";
const MAX_ITEMS_BYTES: u64 = 256 * 1024;
/// Log lines per session; one notice when reached (the probes keep running, a restore is never skipped for it).
// 12-11: fast capture (~1.5 s/card) logs ~10 lines per card; 20k ran out within a batch. 200k lines is ~40 MB.
const MAX_LINES: usize = 200_000;
/// E0: lookups per frame (spreads a round over frames: no frame does more than this many lookups).
const LOOKUPS_PER_FRAME: usize = 8;
/// The hat machine steps every this many frames (forever hold: every `WATCH_EVERY`).
const HAT_EVERY: u64 = 4;
const WATCH_EVERY: u64 = 30;
const VERSION: &str = "BR-probe-1";

static ON: AtomicBool = AtomicBool::new(false);
static STATE: Mutex<Option<Probe>> = Mutex::new(None);
static TX: OnceLock<Sender<String>> = OnceLock::new();
static SEQ: AtomicU64 = AtomicU64::new(0);
static LINES: AtomicUsize = AtomicUsize::new(0);
static FRAME: AtomicU64 = AtomicU64::new(0);
static START: OnceLock<Instant> = OnceLock::new();

/// Whether the frame hook should call `tick` (false unless a probe switch is on and its checks passed).
pub fn active() -> bool {
    ON.load(Relaxed)
}

fn now_ms() -> u64 {
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

fn timestamp() -> String {
    crate::local_timestamp()
}

/// Whether the probe log writer runs (else `emit` drops lines; recolor_test then writes to villain-wear.log).
pub(crate) fn log_running() -> bool {
    TX.get().is_some()
}

/// For other modules (preview_copy): the same as `emit`.
pub(crate) fn emit_ext(ev: &str, kv: &[(&str, String)]) {
    emit(ev, kv);
}

/// `emit_ext(&format!("{prefix}{what}"), [("detail", detail())])`, where neither string is built when the line would
/// be dropped (no writer, or the budget is spent).
pub(crate) fn emit_lazy(prefix: &str, what: &str, detail: impl FnOnce() -> String) {
    if TX.get().is_none() || LINES.load(Relaxed) > MAX_LINES {
        return;
    }
    emit(&format!("{prefix}{what}"), &[("detail", detail())]);
}

/// One `VWPROBE/1` line to the writer thread (never blocks; dropped once the budget is spent).
fn emit(ev: &str, kv: &[(&str, String)]) {
    let Some(tx) = TX.get() else { return };
    let n = LINES.fetch_add(1, Relaxed);
    if n > MAX_LINES {
        return;
    }
    let line = if n == MAX_LINES {
        format_line(SEQ.fetch_add(1, Relaxed), &timestamp(), now_ms(), FRAME.load(Relaxed), "log_limit", &[("lines", MAX_LINES.to_string())])
    } else {
        format_line(SEQ.fetch_add(1, Relaxed), &timestamp(), now_ms(), FRAME.load(Relaxed), ev, kv)
    };
    let _ = tx.send(line);
}

fn start_writer() -> bool {
    crate::spawn_appender("villain-wear-probe-log", LOG_FILE, Duration::from_millis(100)).is_some_and(|tx| TX.set(tx).is_ok())
}

fn yn(b: bool) -> String {
    if b { "yes" } else { "no" }.into()
}

fn fit_text(v: Option<bool>) -> String {
    match v {
        Some(true) => "yes".into(),
        Some(false) => "no".into(),
        None => "unknown".into(),
    }
}

/// The title's own lookup 0x65FB0(type, item), guarded. `Err` = it faulted (then it is not called again).
fn lookup_call(base: usize, mtype: u8, item: u32) -> Result<u64, guard::Fault> {
    // the prologue at this RVA was checked in `configure`; the routine only reads the per-type table
    guard::guarded(|| probe_calls::lookup(base, mtype, item))
}

fn record_fits(record: u64) -> bool {
    record > 0x1_0000
}

fn title_lookup(base: usize, lookup_ok: &mut bool, fault: &str, mtype: u8, item: u32) -> FitAnswer {
    if !*lookup_ok {
        return Ok(None);
    }
    match lookup_call(base, mtype, item) {
        Ok(v) => Ok(Some(record_fits(v))),
        Err(f) => {
            *lookup_ok = false;
            emit(fault, &[("call", "metaped_lookup_item".into()), ("code", hex32(f.code)), ("at", hex64(f.address as u64))]);
            Err(())
        }
    }
}

struct PlayerTick {
    read: PlayerRead,
    worn: Result<(Vec<WornSlot>, u32), &'static str>,
}

impl PlayerTick {
    fn slots(&self) -> Option<&Vec<WornSlot>> {
        self.worn.as_ref().ok().map(|(w, _)| w)
    }

    fn items(&self) -> Option<Vec<u32>> {
        self.slots().map(|w| items_of(w))
    }
}

struct Sight {
    base: usize,
    player: OnceCell<PlayerTick>,
    save: OnceCell<SaveSig>,
    world: OnceCell<(Option<u8>, Option<u64>)>,
}

impl Sight {
    fn new(base: usize) -> Sight {
        Sight { base, player: OnceCell::new(), save: OnceCell::new(), world: OnceCell::new() }
    }

    fn player(&self) -> &PlayerTick {
        self.player.get_or_init(|| {
            let read = read_player(&ProcMem, self.base);
            let worn = read.meta.ok_or("no_metaped").and_then(|m| read_worn(&ProcMem, m));
            PlayerTick { read, worn }
        })
    }

    fn save(&self) -> SaveSig {
        *self.save.get_or_init(|| SaveSig::read(&ProcMem, self.base))
    }

    fn world(&self) -> (Option<u8>, Option<u64>) {
        *self.world.get_or_init(|| (mem::u8(self.base + GAME_PAUSED_BYTE), mem::u64(self.base + VEHICLE_PTR)))
    }
}

struct Round {
    n: u32,
    facts: RoundFacts,
    at: usize,
    disagree: u32,
    fit_yes: [u32; 2],
    watch_present: Option<bool>,
}

struct E0 {
    next_frame: u64,
    rounds: u32,
    cur: Option<Round>,
    prev: Option<RoundFacts>,
    changed: Vec<&'static str>,
    with_player: u32,
    disagree: u32,
    type_known: bool,
    worn_ok: bool,
    hat_fit: Option<bool>,
    last_skip: Option<&'static str>,
    done: bool,
}

struct Probe {
    base: usize,
    cfg: ProbeConfig,
    items: Vec<ProbeItem>,
    frame: u64,
    lookup_ok: bool,
    signals: GateSignals,
    e0: Option<E0>,
    hat: Option<HatMachine>,
    game: LiveGame,
    journal_ok: bool,
    /// The hat to report in E0 rounds: the configured one, or the one a left journal names (E-SAVE after a restart).
    watch_item: Option<u32>,
    logged_key: Option<[u8; 12]>,
    hat_beat_ms: u64,
    hat_done_logged: bool,
    /// Frame pictures (probe_capture): capture folder (`probe_capture_dir`), when the hold began, shots taken in it.
    cap_dir: Option<std::path::PathBuf>,
    cap_hold_at: Option<u64>,
    cap_hold_shots: usize,
    /// Last save signals logged.
    sig: Option<SaveSig>,
    /// When the last `save_sig` line went out (ms since start), for the heartbeat.
    sig_logged_ms: u64,
    /// The forced autosave (probe_force_save), and its last logged wait reason.
    force: Option<ForceSave>,
    force_wait: Option<String>,
    /// The E1 gate as of the last hat step (None = clear).
    last_gate: Option<&'static str>,
    /// Ownership stage label for E0 rounds: "B2" when a left `held` journal names the hat, else "round".
    round_stage: &'static str,
    /// The read-only scene watcher (probe_scene), never finishes.
    scene: Option<Scene>,
    /// The wardrobe takeover (probe_takeover): dresses the stand-in the scene watcher finds, never the player.
    takeover: Option<Takeover>,
}

/// One same-model, non-player ped as last logged.
#[derive(Clone, PartialEq)]
struct Twin {
    ped: usize,
    pos: Option<[i32; 3]>,
    draw: bool,
    worn: Option<Vec<u32>>,
    /// Metres to the player when both positions were readable.
    dist_m: Option<f32>,
    /// Height above the player (m).
    dz_m: Option<f32>,
    /// When first seen it wore exactly the player's worn list (kept for the ped's life).
    born_copy: bool,
}

#[derive(Default)]
struct Scene {
    player_ped: usize,
    /// The takeover's last verdict, logged on change.
    verdict: Option<Result<usize, &'static str>>,
    next_ms: u64,
    beat_ms: u64,
    header_logged: bool,
    pool_refused: Option<&'static str>,
    player_worn: Option<Vec<u32>>,
    player_pos: Option<[i32; 3]>,
    twins: Vec<Twin>,
    cam: Vec<u8>,
    cam_ms: u64,
    studio_count: Option<u32>,
    studio_out: Option<u32>,
    studio_recs: Vec<[u32; 4]>,
    cap_ms: u64,
    ticks: u64,
}

/// Reads the config and, if a probe switch is on, checks everything that can be checked before the first frame.
/// Called once by the worker thread, before the frame hook is placed.
pub fn configure(base: usize, cfg_text: &str, frame_hook_on: bool) {
    let (cfg, warnings) = ProbeConfig::parse(cfg_text);
    // `recolor_test = on|off` (default off): the one live recolour test, findings/CO-live-recolor.md s5
    crate::recolor_test::configure(base, cfg_text);
    // `recolor_fur = on|off` (default off): the fur discovery probe, findings/DD-fur-materials.md s6
    crate::fur_probe::configure(base, cfg_text);
    // `add_items = off|dump|on` (default off): one card, a twin per body (findings/DP-add-items-build.md)
    crate::add_items::configure(cfg_text);
    // `pack_hold = on|off` (default on): pack-only items while their owner model is held (findings/DW-pack-hold-build.md)
    crate::pack_hold::configure(cfg_text);
    crate::portrait_refresh::configure(cfg_text);
    crate::grillz::configure(cfg_text);
    // `mesh_patch = on|off` (default on): in-memory mesh patch for cross-body retargeted geometry (findings/DZ-mesh-patch.md)
    crate::mesh_patch::configure(cfg_text);
    crate::preview_copy::ENABLED.store(cfg.preview_copy, std::sync::atomic::Ordering::Relaxed);
    crate::coll_dress::ENABLED.store(cfg.dress_collection, std::sync::atomic::Ordering::Relaxed);
    crate::probe_logic::SINGLE_DRESS.store(cfg.dress_single, std::sync::atomic::Ordering::Relaxed);
    crate::dropped::AUTO_HIDE.store(cfg.auto_hide, std::sync::atomic::Ordering::Relaxed);
    crate::model_swap::ENABLED.store(cfg.model_swap, std::sync::atomic::Ordering::Relaxed);
    crate::noon::ENABLED.store(cfg.noon, std::sync::atomic::Ordering::Relaxed);
    crate::noon::configure(cfg_text);
    crate::section_cam::ENABLED.store(cfg.section_cam && cfg.preview_copy, std::sync::atomic::Ordering::Relaxed);
    // `body_shape = on|off` (default off): body sliders, findings/CJ-body-shape.integration.patch (needs VISE like preview_copy)
    crate::body_shape::ENABLED.store(cac_body_pure::parse_config(cfg_text), std::sync::atomic::Ordering::Relaxed);
    // `face_sculpt = on|off` (default off): Face tab, bone sliders on a pose hook (findings/CZ-modmee-port.md; Modmee, KLVS and Z-ROX)
    crate::face_sculpt::ENABLED.store(cac_body_pure::face::parse_config(cfg_text), std::sync::atomic::Ordering::Relaxed);
    // `hair_colour = on|off` (default on): Hair tab any colour, Modmee's colour sets (findings/DY-hair-colour.md; KLVS and Z-ROX)
    crate::hair_colour::configure(cfg_text);
    // `skin_tone = on|off` (default on): Body tab skin tone, Modmee's skin presets (KLVS and Z-ROX)
    crate::skin_tone::ENABLED.store(cac_body_pure::skin::parse_config(cfg_text), std::sync::atomic::Ordering::Relaxed);
    crate::tint_test::configure(cfg_text);
    // `fur_capture = on|off` (default off): read-only dump of worn fur items (drawables, strands, skeleton) to fur-capture/
    crate::fur_capture::configure(cfg_text);
    // `minimap_zoom = off|on|<meters>` (default 250): keeps the minimap zoomed out via HUD::SET_RADAR_ZOOM_TO_DISTANCE
    crate::minimap_zoom::configure(cfg_text);
    // `jiggle = on|off` (default off): breast / butt bounce on the same pose hook (Modmee jiggle.inc, KLVS and Z-ROX)
    crate::face_sculpt::JIGGLE_ON.store(cac_body_pure::jiggle::parse_config(cfg_text), std::sync::atomic::Ordering::Relaxed);
    // `anims_file`, `anim_unfreeze`: configured in `finish_startup_after_addons` once add-ons settle
    // so `unlock_extra_anims` reflects any external extension mod.
    // `shop_cam_log = on|off` (default off): ev=shop_cam lines for the shop camera research (findings/DF-shop-cameras.md s7)
    crate::shop_cam_log::configure(cfg_text);
    // `native_trace = on|off` (default off): ev=native_trace lines, what game scripts call (findings/DH-native-trace.md)
    crate::native_trace::configure(cfg_text);
    if !cfg.e0 && !cfg.hat && !cfg.scene && !crate::shop_cam_log::on() && !crate::native_trace::on() {
        return; // nothing: no file, no thread, `active` stays false
    }
    let _ = START.get_or_init(Instant::now);
    let started = crate::beside(LOG_FILE).is_some() && start_writer();
    crate::log(&format!(
        "probes: probe_e0 {}, probe_hat {}; lines in {LOG_FILE} ({})",
        if cfg.e0 { "ON (read-only)" } else { "off" },
        if cfg.hat { "ON (one hat on the player, restored)" } else { "off" },
        if started { "writer running" } else { "WRITER NOT STARTED, nothing will be logged" }
    ));
    emit(
        "config",
        &[
            ("version", VERSION.into()),
            ("probe_e0", if cfg.e0 { "on" } else { "off" }.into()),
            ("probe_hat", if cfg.hat { "on" } else { "off" }.into()),
            ("frame_hook", if frame_hook_on { "on" } else { "off" }.into()),
            ("e0_every", cfg.e0_every.to_string()),
            ("e0_rounds", cfg.e0_rounds.to_string()),
            ("items_file", cfg.items_file.clone()),
            ("hat_item", cfg.hat_item.map_or("-".into(), hex32)),
            ("hat_pack", hex32(cfg.hat_pack)),
            ("hat_model", hex64(cfg.hat_model)),
            ("hat_alt_item", cfg.hat_alt_item.map_or("-".into(), hex32)),
            ("hat_alt_model", cfg.hat_alt_model.map_or("-".into(), hex64)),
            ("capture", if cfg.capture { "on" } else { "off" }.into()),
            ("scene", if cfg.scene { "on" } else { "off" }.into()),
            ("takeover", if cfg.takeover { "on" } else { "off" }.into()),
            ("settle_s", cfg.settle_s.to_string()),
            ("wait_s", cfg.wait_s.to_string()),
            ("resident_s", cfg.resident_s.to_string()),
            ("verify_s", cfg.verify_s.to_string()),
            ("hold", cfg.hold_s.map_or("forever".into(), |s| s.to_string())),
            ("grace_s", cfg.grace_s.to_string()),
            ("restore_wait_s", cfg.restore_wait_s.to_string()),
            ("request_flag", format!("0x{:x}", cfg.request_flag)),
            ("lod", format!("0x{:02x}", cfg.lod)),
            ("base", hex64(base as u64)),
        ],
    );
    for w in &warnings {
        emit("config_warning", &[("text", w.clone())]);
    }
    if !frame_hook_on {
        emit("refuse", &[("what", "all".into()), ("reason", "frame_hook_off".into())]);
        return;
    }

    let mismatch = prologue_mismatches(&mut |rva: usize, out: &mut [u8]| mem::bytes(base + rva, out));
    let bad = mismatch.iter().any(|p| !p.force_only);
    let bad_force = mismatch.iter().any(|p| p.force_only);
    let lookup_ok = !mismatch.iter().any(|p| p.rva == FN_LOOKUP);
    emit("prologues", &[("ok", yn(mismatch.is_empty())), ("mismatch", if mismatch.is_empty() { "-".into() } else { mismatch.iter().map(|p| p.name).collect::<Vec<_>>().join(",") })]);

    // the item list
    let (mut items, iw, source) = match crate::read_beside(&cfg.items_file, MAX_ITEMS_BYTES) {
        Some(Ok(t)) => {
            let (i, w) = parse_items(&t);
            (i, w, cfg.items_file.clone())
        }
        Some(Err(e)) => {
            emit("items_file", &[("file", cfg.items_file.clone()), ("used", "builtin".into()), ("why", e)]);
            (default_items(), Vec::new(), "builtin".to_string())
        }
        None => (default_items(), Vec::new(), "builtin".to_string()),
    };
    if let Some(h) = cfg.hat_item.filter(|h| !items.iter().any(|i| i.item == *h)) {
        items.insert(0, ProbeItem { item: h, gender: 'U' });
    }
    emit("items", &[("source", source), ("count", items.len().to_string()), ("warnings", iw.len().to_string())]);

    // the journal a previous run left
    let journal_ok = crate::beside(JOURNAL_FILE).is_some();
    let left = match crate::read_beside(JOURNAL_FILE, 1024 * 1024) {
        Some(Ok(t)) => Some(Journal::parse(&t)),
        Some(Err(e)) => Some(Err(format!("unreadable: {e}"))),
        None => None,
    };
    match &left {
        Some(Ok(j)) => emit("journal_found", &[("state", j.state.name().into()), ("hat", hex32(j.hat)), ("ped", hex64(j.ped)), ("snapshot_items", j.snapshot.len().to_string())]),
        Some(Err(e)) => emit("journal_found", &[("state", "unreadable".into()), ("why", e.clone())]),
        None => {}
    }
    let left_journal = left.as_ref().and_then(|l| l.as_ref().ok());

    let mut hat = None;
    if cfg.hat {
        let refuse = if cfg.hat_item.is_none() {
            Some("no_probe_hat_item".into())
        } else if bad {
            Some("prologue_mismatch".into())
        } else if !journal_ok {
            Some("no_journal_path".into())
        } else {
            journal_blocks(left.as_ref())
        };
        match (refuse, cfg.plan()) {
            (None, Some(plan)) => {
                emit("hat_armed", &[("item", hex32(plan.item)), ("pack", hex32(plan.pack)), ("effective_pack", hex32(plan.effective_pack()))]);
                hat = Some(HatMachine::new(plan));
            }
            (r, _) => emit("refuse", &[("what", "hat".into()), ("reason", r.unwrap_or_else(|| "no_plan".into()))]),
        }
    }
    let mut force = None;
    if cfg.force_save {
        if hat.is_none() {
            emit("refuse", &[("what", "force_save".into()), ("reason", "hat_not_armed".into())]);
        } else if bad_force {
            emit("refuse", &[("what", "force_save".into()), ("reason", "prologue_mismatch".into())]);
        } else {
            emit("force_save_armed", &[("delay_s", cfg.force_delay_s.to_string()), ("wait_s", cfg.force_wait_s.to_string()), ("timeout_s", cfg.force_timeout_s.to_string())]);
            force = Some(ForceSave::new(u64::from(cfg.force_delay_s) * 1000, u64::from(cfg.force_wait_s) * 1000, u64::from(cfg.force_timeout_s) * 1000));
        }
    }
    if !cfg.e0 && hat.is_none() && !cfg.scene {
        emit("idle", &[("reason", "nothing_left_to_run".into())]);
        return;
    }
    let round_stage = if cfg.hat_item.is_none() && left_journal.is_some_and(|j| j.state == JState::Held) { "B2" } else { "round" };
    let watch_item = cfg.hat_item.or(left_journal.map(|j| j.hat));
    let e0 = cfg.e0.then(|| E0 {
        next_frame: 1,
        rounds: 0,
        cur: None,
        prev: None,
        changed: Vec::new(),
        with_player: 0,
        disagree: 0,
        type_known: true,
        worn_ok: true,
        hat_fit: None,
        last_skip: None,
        done: false,
    });
    let scene_on = cfg.scene;
    let mut takeover = None;
    if cfg.takeover {
        let refuse = if !cfg.scene {
            Some("probe_scene_off")
        } else if hat.is_some() {
            Some("probe_hat_on")
        } else if bad {
            Some("prologue_mismatch")
        } else {
            None
        };
        match refuse {
            None => {
                emit("takeover_armed", &[("items", cfg.takeover_items.iter().map(|i| format!("{i:08x}")).collect::<Vec<_>>().join(",")), ("cycle_s", cfg.takeover_cycle_s.to_string()), ("radius_m", TAKEOVER_RADIUS_M.to_string())]);
                let mut t = Takeover::new(cfg.takeover_items.clone(), cfg.takeover_cycle_s, cfg.resident_s);
                t.set_catalog(Box::new(crate::catalog_category));
                t.set_hat_hair(Box::new(crate::has_hat_hair)); // villain-wear-styles.tsv (findings/CS-wear-styles.md)
                t.set_place(Box::new(crate::parlor::place_word)); // the Mandy parlor copy's bikini piece over a tattoo
                takeover = Some(t);
            }
            Some(r) => emit("refuse", &[("what", "takeover".into()), ("reason", r.into())]),
        }
    }
    let writes = hat.is_some() || takeover.is_some();
    let armed = [("e0", yn(e0.is_some())), ("hat", yn(hat.is_some())), ("scene", yn(scene_on)), ("takeover", yn(takeover.is_some()))];
    let game = LiveGame::wired(Wire { base, ped: 0, ent: 0, mtype: 0, request_flag: cfg.request_flag, lod: cfg.lod, writes });
    let probe = Probe { base, cfg, items, frame: 0, lookup_ok, signals: GateSignals::new(), e0, hat, game, journal_ok, watch_item, logged_key: None, hat_beat_ms: 0, hat_done_logged: false, cap_dir: None, cap_hold_at: None, cap_hold_shots: 0, sig: None, sig_logged_ms: 0, force, force_wait: None, last_gate: Some("not_sampled"), round_stage, scene: scene_on.then(Scene::default), takeover };
    match STATE.lock() {
        Ok(mut s) => {
            *s = Some(probe);
            ON.store(true, Relaxed);
            emit("armed", &armed);
        }
        Err(_) => emit("refuse", &[("what", "all".into()), ("reason", "state_lock_poisoned".into())]),
    }
}

/// The frame hook found `tick` faulting or panicking outside the per-call guards: the probes stop for the session.
pub fn faulted(fault: guard::Fault) {
    ON.store(false, Relaxed);
    emit("fault", &[("where", "tick".into()), ("code", hex32(fault.code)), ("at", hex64(fault.address as u64)), ("data", hex64(fault.data as u64)), ("probes", "stopped".into())]);
    crate::log(&format!("probes: FAULT {:#010x} at {:#x} in the probe tick; probes stopped for this session (see {LOG_FILE})", fault.code, fault.address));
}

/// Frames longer than this are logged as `hitch` (owner 12-13: seconds of lag after the menu closes).
const HITCH_MS: u128 = 70;

/// Frame hook thread: logs a frame that took longer than `HITCH_MS` since the one before.
fn hitch_frame() {
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    let now = std::time::Instant::now();
    let Ok(mut last) = LAST.try_lock() else { return };
    if let Some(prev) = last.replace(now) {
        let ms = now.duration_since(prev).as_millis();
        if ms > HITCH_MS {
            emit("hitch", &[("frame_ms", ms.to_string()), ("menu", crate::input::hooks::studio_open().to_string())]);
        }
    }
}

/// One frame (frame hook thread). Never waits for a lock: a busy state skips the frame.
pub fn tick() {
    hitch_frame();
    let Ok(mut guard) = STATE.try_lock() else {
        return;
    };
    let Some(p) = guard.as_mut() else { return };
    p.frame += 1;
    FRAME.store(p.frame, Relaxed);
    let sight = Sight::new(p.base);
    if p.e0.as_ref().is_some_and(|e| !e.done) {
        e0_frame(p, &sight);
    }
    if p.hat.is_some() || p.round_stage == "B2" || p.scene.is_some() {
        save_sig_frame(p, &sight);
    }
    if p.force.as_ref().is_some_and(|f| !f.done()) {
        force_frame(p, &sight);
    }
    let every = match p.hat.as_ref() {
        Some(h) if h.done() => 0,
        Some(h) if h.holding_forever() => WATCH_EVERY,
        Some(_) => HAT_EVERY,
        None => 0,
    };
    if every != 0 && p.frame % every == 0 {
        hat_frame(p, &sight);
    }
    let scene_tick = p.scene.is_some() && scene_frame(p, &sight);
    if p.takeover.is_some() && p.scene.is_some() {
        let now = now_ms();
        let fast = !scene_tick
            && takeover_fast_due(
                crate::preview_copy::WANT.load(Relaxed),
                p.takeover.as_ref().is_some_and(|t| t.collection()),
                now,
                TAKEOVER_LAST_MS.load(Relaxed),
            );
        if scene_tick || fast {
            TAKEOVER_LAST_MS.store(now, Relaxed);
            takeover_frame(p, scene_tick, &sight);
        }
    }
    let e0_over = p.e0.as_ref().is_none_or(|e| e.done) && p.scene.is_none();
    let hat_over = p.hat.as_ref().is_none_or(|h| h.done()) && p.force.as_ref().is_none_or(|f| f.done());
    if e0_over && hat_over {
        emit("finished", &[("frames", p.frame.to_string())]);
        ON.store(false, Relaxed);
    }
}

// ------------------------------------------------------------------------------------------------ E0

fn e0_frame(p: &mut Probe, sight: &Sight) {
    let base = p.base;
    let frame = p.frame;
    let every = u64::from(p.cfg.e0_every);
    let rounds_max = p.cfg.e0_rounds;
    let watch = p.watch_item;
    let Some(e) = p.e0.as_mut() else { return };
    if e.cur.is_none() {
        if frame < e.next_frame {
            return;
        }
        let pt = sight.player();
        let pr = &pt.read;
        if pr.ped == 0 {
            let why = pr.error.unwrap_or("no_player");
            if e.last_skip != Some(why) {
                emit("e0_skip", &[("reason", why.into())]);
                e.last_skip = Some(why);
            }
            e.next_frame = frame + every.min(120);
            return;
        }
        // E0 run 02 (2026-12-10): the first round read the loading screen's stand-in ped (model 0xb7b4fc806678d5d2,
        // 1 worn item) and the verdict counted the switch to the protagonist as instability; rounds start only once
        // the player is a protagonist (Lucia, Jason, or the configured hat models)
        let protagonist = pr.model_key.is_some_and(|k| {
            k == LUCIA_KEY || k == JASON_KEY || k == p.cfg.hat_model || Some(k) == p.cfg.hat_alt_model
        });
        if !protagonist {
            let why = "not_protagonist";
            if e.last_skip != Some(why) {
                emit("e0_skip", &[("reason", why.into()), ("model", opt_hex(pr.model_key))]);
                e.last_skip = Some(why);
            }
            e.next_frame = frame + every.min(120);
            return;
        }
        e.last_skip = None;
        let n = e.rounds + 1;
        let (worn, skipped, worn_err) = match &pt.worn {
            Ok((w, s)) => (Some(w), *s, "-"),
            Err(er) => (None, 0, *er),
        };
        let mut inv_head = vec![0u8; 0x40];
        let inv_ok = pr.inv.is_some_and(|i| mem::bytes(i, &mut inv_head));
        if !inv_ok {
            inv_head.clear();
        }
        let watch_present = watch.and_then(|h| worn.map(|w| w.iter().any(|s| s.item == h)));
        let (pause, vehicle) = sight.world();
        emit(
            "e0_round",
            &[
                ("round", n.to_string()),
                ("ped", hex64(pr.ped as u64)),
                ("ent", pr.ent.map_or("unreadable".into(), hex32)),
                ("draw", opt_hex(pr.draw)),
                ("record", opt_hex(pr.record.map(|r| r as u64))),
                ("model", opt_hex(pr.model_key)),
                ("marker", pr.marker.map_or("unreadable".into(), hex32)),
                ("type", pr.mtype.map_or("unknown".into(), |t| t.to_string())),
                ("meta", opt_hex(pr.meta.map(|m| m as u64))),
                ("worn_count", worn.map_or("unreadable".into(), |w| w.len().to_string())),
                ("worn_skipped", skipped.to_string()),
                ("worn_error", worn_err.into()),
                ("inv", opt_hex(pr.inv.map(|i| i as u64))),
                ("inv_count", "unavailable".into()),
                ("inv_count_why", "no_count_field_located_A-wardrobe_s3".into()),
                ("inv_head", if inv_ok { inv_head.iter().map(|b| format!("{b:02x}")).collect() } else { "unreadable".into() }),
                ("pause", pause.map_or("unreadable".into(), |b| b.to_string())),
                ("vehicle", opt_hex(vehicle)),
                ("watch_item", watch.map_or("-".into(), hex32)),
                ("watch_present", watch_present.map_or("-".into(), yn)),
                ("error", pr.error.unwrap_or("-").into()),
            ],
        );
        let items = pt.items().unwrap_or_default();
        let sig = sight.save();
        emit("save_sig", &[vec![("reason", "round".to_string()), ("round", n.to_string())], sig.fields()].concat());
        if let (Some(h), Some(inv)) = (watch, pr.inv) {
            ownership_line(inv, &items, p.round_stage, h, Some(n), watch_present);
        }
        let worn_changed = e.prev.as_ref().is_none_or(|pv| pv.worn != items);
        if let (Some(w), true) = (worn, worn_changed) {
            for s in w {
                emit("e0_worn", &[("round", n.to_string()), ("i", s.index.to_string()), ("item", hex32(s.item)), ("cat", hex32(s.cat)), ("words", item_list(&s.words))]);
            }
        }
        e.type_known &= pr.mtype.is_some();
        e.worn_ok &= worn.is_some();
        let facts = RoundFacts { ped: pr.ped, ent: pr.ent, mtype: pr.mtype, model_key: pr.model_key, meta: pr.meta, inv: pr.inv, inv_head, worn: items, fits: Vec::new() };
        e.cur = Some(Round { n, facts, at: 0, disagree: 0, fit_yes: [0, 0], watch_present });
        return;
    }
    // lookups, a few per frame
    let first_round = e.prev.is_none();
    let prev_fits = e.prev.as_ref().map(|pv| pv.fits.clone()).unwrap_or_default();
    let Some(r) = e.cur.as_mut() else { return };
    let end = (r.at + LOOKUPS_PER_FRAME).min(p.items.len());
    for it in &p.items[r.at..end] {
        let mut fits = [None, None];
        let mut detail = [String::new(), String::new()];
        for t in 0..2u8 {
            let replica = metaped_lookup(&ProcMem, base, t, it.item);
            let called = if p.lookup_ok && replica.is_ok() {
                match lookup_call(base, t, it.item) {
                    Ok(v) => Some(v),
                    Err(f) => {
                        p.lookup_ok = false;
                        emit("e0_fault", &[("call", "metaped_lookup_item".into()), ("code", hex32(f.code)), ("at", hex64(f.address as u64)), ("data", hex64(f.data as u64)), ("calls", "stopped".into())]);
                        None
                    }
                }
            } else {
                None
            };
            let rep_ptr = match replica {
                Ok(Lookup::Found(x)) => Some(x as u64),
                Ok(_) => Some(0),
                Err(_) => None,
            };
            if let (Some(c), Some(rp)) = (called, rep_ptr) {
                if c != rp {
                    r.disagree += 1;
                }
            }
            fits[t as usize] = called.map(record_fits);
            if fits[t as usize] == Some(true) {
                r.fit_yes[t as usize] += 1;
            }
            detail[t as usize] = format!(
                "{}/{}",
                called.map_or("nocall".into(), |c| if c == 0 { "0".into() } else { hex64(c) }),
                match replica {
                    Ok(Lookup::Found(x)) => hex64(x as u64),
                    Ok(Lookup::Absent) => "0".into(),
                    Ok(Lookup::NotBuilt) => "notbuilt".into(),
                    Err(er) => er.to_string(),
                }
            );
        }
        let entry = (it.item, fits[0], fits[1]);
        let changed = !first_round && prev_fits.iter().find(|f| f.0 == it.item) != Some(&entry);
        if first_round || changed {
            emit(
                "e0_fit",
                &[
                    ("round", r.n.to_string()),
                    ("item", hex32(it.item)),
                    ("gender", it.gender.to_string()),
                    ("fit0", fit_text(fits[0])),
                    ("fit1", fit_text(fits[1])),
                    ("call_replica0", detail[0].clone()),
                    ("call_replica1", detail[1].clone()),
                    ("changed", yn(changed)),
                ],
            );
        }
        r.facts.fits.push(entry);
    }
    r.at = end;
    if r.at < p.items.len() {
        return;
    }
    // round complete
    let Some(r) = e.cur.take() else { return };
    let changed = e.prev.as_ref().map(|pv| changed_facts(pv, &r.facts)).unwrap_or_default();
    for c in &changed {
        if !e.changed.contains(c) {
            e.changed.push(c);
        }
    }
    e.with_player += 1;
    e.disagree += r.disagree;
    if let (Some(h), Some(t)) = (p.cfg.hat_item, r.facts.mtype) {
        let f = r.facts.fits.iter().find(|f| f.0 == h).and_then(|f| if t == 0 { f.1 } else { f.2 });
        if f.is_some() {
            e.hat_fit = f;
        }
    }
    emit(
        "e0_stable",
        &[
            ("round", r.n.to_string()),
            ("compared_with_previous", yn(e.prev.is_some())),
            ("changed", if changed.is_empty() { "-".into() } else { changed.join(",") }),
            ("fit_yes_type0", r.fit_yes[0].to_string()),
            ("fit_yes_type1", r.fit_yes[1].to_string()),
            ("items", p.items.len().to_string()),
            ("call_replica_disagree", r.disagree.to_string()),
            ("watch_present", r.watch_present.map_or("-".into(), yn)),
        ],
    );
    e.prev = Some(r.facts);
    e.rounds = r.n;
    e.next_frame = frame + every;
    if rounds_max != 0 && e.rounds >= rounds_max {
        let (v, why) = e0_verdict(e.with_player, e.type_known, e.worn_ok, &e.changed, e.disagree, e.hat_fit);
        emit(
            "e0_done",
            &[
                ("verdict", v.into()),
                ("why", why),
                ("rounds", e.rounds.to_string()),
                ("changed_any", if e.changed.is_empty() { "-".into() } else { e.changed.join(",") }),
                ("lookup_calls", yn(p.lookup_ok)),
                ("hat_fit", fit_text(e.hat_fit)),
            ],
        );
        e.done = true;
    }
}

// ------------------------------------------------------------------------------------------------ E1

struct DllEnv<'a> {
    game: &'a mut LiveGame,
    journal_ok: bool,
    player: &'a PlayerTick,
}

impl HatEnv for DllEnv<'_> {
    fn game(&mut self) -> &mut dyn Game {
        self.game
    }
    fn write_journal(&mut self, j: &Journal) -> bool {
        self.journal_ok && crate::write_beside_atomic(JOURNAL_FILE, &j.to_text())
    }
    fn log(&mut self, ev: &str, kv: &[(&str, String)]) {
        emit(ev, kv);
    }
    fn ownership(&mut self, stage: &str, item: u32) {
        match self.player.read.inv {
            Some(inv) => ownership_line(inv, &self.player.items().unwrap_or_default(), stage, item, None, None),
            None => emit("owned", &[("stage", stage.into()), ("item", hex32(item)), ("owned", "unknown".into()), ("owned_guess", "none".into()), ("why", "inventory_unreadable".into())]),
        }
    }
}

/// `ev=owned`: the answer is always `owned=unknown` (no proven inventory layout, BR s4); the bounded memory search
/// (`probe_logic::scan_ids`) and its calibration on the worn items go beside it.
fn ownership_line(inv: usize, worn: &[u32], stage: &str, item: u32, round: Option<u32>, watch_present: Option<bool>) {
    let mut ids = vec![item];
    for w in worn {
        if *w != item && !ids.contains(w) && ids.len() < 65 {
            ids.push(*w);
        }
    }
    let scan = scan_ids(&ProcMem, inv, &ids);
    let worn_total = ids.len() - 1;
    let worn_found = scan.hits.iter().skip(1).filter(|h| **h > 0).count();
    let item_hits = scan.hits.first().copied().unwrap_or(0);
    emit(
        "owned",
        &[
            ("stage", stage.into()),
            ("round", round.map_or("-".into(), |r| r.to_string())),
            ("item", hex32(item)),
            ("owned", "unknown".into()),
            ("owned_guess", owned_guess(item_hits, worn_found, worn_total).into()),
            ("item_hits", item_hits.to_string()),
            ("calib_worn_found", format!("{worn_found}/{worn_total}")),
            ("blocks", scan.blocks.to_string()),
            ("unreadable", scan.unreadable.to_string()),
            ("inv", hex64(inv as u64)),
            ("watch_present", watch_present.map_or("-".into(), yn)),
        ],
    );
}

/// Logs the save signals when they changed since the last line.
fn save_sig_frame(p: &mut Probe, sight: &Sight) {
    let sig = sight.save();
    let now = now_ms();
    // a save in progress (state != 0) or a forced save being watched: a line at least every SIG_HEARTBEAT_MS
    let live = sig.state.is_some_and(|s| s != 0) || p.force.as_ref().is_some_and(|f| f.watching());
    let reason = if p.sig != Some(sig) {
        Some("change")
    } else if live && now.saturating_sub(p.sig_logged_ms) >= SIG_HEARTBEAT_MS {
        Some("heartbeat")
    } else {
        None
    };
    if let Some(reason) = reason {
        emit("save_sig", &[vec![("reason", reason.to_string())], sig.fields()].concat());
        p.sig = Some(sig);
        p.sig_logged_ms = now;
    }
}

/// Where 0x4B40's `[gs:0x58]` load points in the thread's TLS array: 0 if the load is the original instruction, the
/// host thunk's `index * 8` if the larp host rewrote it as `call thunk; nop4`; None if neither form is recognised.
fn game_tls_disp(base: usize) -> Option<usize> {
    let mut b = [0u8; 9];
    if !ProcMem.bytes(base + TID_READ_RVA, &mut b) {
        return None;
    }
    if b == TLS_LOAD_RAX {
        return Some(0);
    }
    if b[0] != 0xe8 || b[5..9] != NOP4 {
        return None;
    }
    let rel = i32::from_le_bytes([b[1], b[2], b[3], b[4]]) as i64;
    let target = (base + TID_READ_RVA + 5) as i64 + rel;
    let mut t = [0u8; 17];
    if target <= 0 || !ProcMem.bytes(target as usize, &mut t) {
        return None;
    }
    host_tls_thunk_disp(&t).map(|d| d as usize)
}

/// This thread's title thread id as 0x4B40 reads it ([[gs:0x58][0] + 0x1454]), through the safe readers; None if
/// unreadable or not yet assigned (0xFFFFFFFF; the probe does not assign one).
fn game_thread_id(base: usize) -> Option<u32> {
    let tls = crate::frame::teb(0x58);
    let block = mem::u64(tls as usize + game_tls_disp(base)?)?;
    match mem::u32(block as usize + GAME_TID_OFFSET)? {
        NO_GAME_TID => None,
        t => Some(t),
    }
}

/// The DLL's frame hook attempt, also in the probe log (the DLL log has the same text): `ev=frame_hook result=placed|not_placed|gave_up|site_never_ready`.
pub fn hook_result(result: &str, detail: &str) {
    // `emit` writes only when the probe writer is running (a probe switch is on), else nothing
    emit("frame_hook", &[("result", result.to_string()), ("detail", detail.to_string())]);
}

/// The one forced autosave: waits for the held hat, the gate, a free lock and clear signals, calls once, then watches.
fn force_frame(p: &mut Probe, sight: &Sight) {
    let base = p.base;
    let sig = sight.save();
    let held = p.hat.as_ref().is_some_and(|h| h.holding_forever() && matches!(h.verdict(), Some(Verdict::Held { .. })));
    // the hat machine's gate (sampled every 30 frames in the hold) plus fresh pause and vehicle reads
    let fresh = sight.world() == (Some(0), Some(0));
    let gate_clear = p.last_gate.is_none() && fresh;
    let lock = mem::u64(base + SAVE_LOCK);
    let tid = game_thread_id(base);
    let lock_free = lock == Some(LOCK_FREE) && tid.is_some();
    let Some(f) = p.force.as_mut() else { return };
    if !f.called() {
        let why = if !held {
            "hat_not_held".to_string()
        } else if !gate_clear {
            format!("gate_{}", p.last_gate.unwrap_or(if fresh { "-" } else { "paused_or_vehicle" }))
        } else if lock != Some(LOCK_FREE) {
            format!("lock_word_{}", opt_hex(lock))
        } else if tid.is_none() {
            "no_game_thread_id".to_string()
        } else if !sig.ready_for_force() {
            "save_signals_not_clear".to_string()
        } else {
            "-".to_string()
        };
        if p.force_wait.as_deref() != Some(why.as_str()) {
            emit("force_wait", &[("reason", why.clone())]);
            p.force_wait = Some(why);
        }
    }
    let (action, ev) = f.step(now_ms(), held, gate_clear, lock_free, &sig);
    let mut ev = ev;
    if action == ForceAction::Call {
        let tid = tid.unwrap_or(NO_GAME_TID);
        emit("force_save", &[vec![("step", "call".to_string()), ("lock", opt_hex(lock)), ("tid", hex32(tid))], sig.fields()].concat());
        let r = match guard::guarded(|| probe_calls::force_autosave(base, tid)) {
            Ok(c) => c,
            Err(fault) => {
                emit("force_save", &[("step", "fault".into()), ("code", hex32(fault.code)), ("at", hex64(fault.address as u64)), ("data", hex64(fault.data as u64)), ("note", "lock_may_be_held_no_further_calls".into())]);
                ForceCall::Fault
            }
        };
        match r {
            ForceCall::Ret(v) => emit("force_save", &[("step", "returned".into()), ("ret", v.to_string())]),
            ForceCall::LockBusy(w) => {
                emit("force_save", &[("step", "lock_busy".into()), ("lock", hex64(w)), ("note", "nothing_called_retry_later".into())]);
                p.force_wait = None;
            }
            ForceCall::Fault => {}
        }
        ev = f.called_result(r);
        if r == ForceCall::Fault {
            // a fault inside the lock: stop every probe call for the session
            p.lookup_ok = false;
            ON.store(false, Relaxed);
        }
    }
    if let ForceEvent::Done(result) = ev {
        emit(
            "save_done",
            &[
                ("result", result.into()),
                ("slot", sig.slot.map_or("?".into(), |x| x.to_string())),
                ("autosave", sig.autosave.map_or("?".into(), |x| x.to_string())),
                ("state", sig.state.map_or("?".into(), |x| x.to_string())),
            ],
        );
        if let (true, Some(h)) = (result == "saved", p.watch_item) {
            let pt = sight.player();
            if let Some(inv) = pt.read.inv {
                let worn = pt.items().unwrap_or_default();
                ownership_line(inv, &worn, "after_save", h, None, Some(worn.contains(&h)));
            }
        }
    }
}

fn hat_frame(p: &mut Probe, sight: &Sight) {
    let base = p.base;
    let pt = sight.player();
    let pr = &pt.read;
    let has_ped = pr.ped != 0;
    let (pause_byte, vehicle_ptr) = sight.world();
    let raw = RawSignals {
        pause_byte,
        vehicle_ptr,
        ped_ptr: (has_ped || pr.error.is_none()).then_some(pr.ped as u64),
        position: if has_ped { pos_of(pr.ped) } else { None },
    };
    let obs = p.signals.observe(raw);
    // owner 2026-12-10: the protagonist that loads varies; while the machine still waits (before its first title call
    // that changes anything), switch to the alternate hat when the player is the alternate model
    if let (Some(ai), Some(am), Some(k)) = (p.cfg.hat_alt_item, p.cfg.hat_alt_model, pr.model_key) {
        if let Some(h) = p.hat.as_mut() {
            if k == am && h.phase_name() == "wait" && h.plan.item != ai {
                let was = h.plan.item;
                h.plan.item = ai;
                emit("hat_alt", &[("model", hex64(am)), ("item", hex32(ai)), ("was", hex32(was))]);
            }
        }
    }
    let want_model = match (p.cfg.hat_alt_item, p.cfg.hat_alt_model, p.hat.as_ref()) {
        (Some(ai), Some(am), Some(h)) if h.plan.item == ai => am,
        _ => p.cfg.hat_model,
    };
    let g = GateRead {
        present: obs.gate.player_present,
        loading: obs.gate.loading,
        paused: obs.gate.paused,
        vehicle: obs.gate.in_vehicle,
        model_ok: if has_ped { pr.model_key.map(|k| k == want_model) } else { None },
        draw_ok: if has_ped { pr.draw.map(|d| d != 0) } else { None },
        meta_ok: if has_ped { Some(pr.meta.is_some()) } else { None },
    };
    let worn = pt.slots().cloned();
    let Some(h) = p.hat.as_mut() else { return };
    let item = h.plan.item;
    let fit = match (pr.mtype, p.lookup_ok) {
        // the title's own lookup, only while the machine still decides (before the first call)
        (Some(t), true) if h.phase_name() == "wait" => title_lookup(base, &mut p.lookup_ok, "hat_fault", t, item).ok().flatten(),
        (Some(_), true) => Some(true),
        _ => None,
    };
    p.last_gate = gate_block(&g);
    let sense = Sense {
        now_ms: now_ms(),
        gate: p.last_gate,
        ped: pr.ped,
        ent: pr.ent.unwrap_or(0),
        mtype: pr.mtype,
        model: pr.model_key.unwrap_or(0),
        worn,
        fit,
    };
    p.game.retarget(pr.ped, sense.ent, pr.mtype.unwrap_or(0));
    // E1 run 08 (2026-12-10): the machine logged nothing for 34 s after its gate cleared; a heartbeat every ~5 s
    // while it waits shows what it sees
    if h.phase_name() == "wait" && now_ms().saturating_sub(p.hat_beat_ms) >= 5_000 {
        p.hat_beat_ms = now_ms();
        emit("hat_wait", &[
            ("gate", sense.gate.unwrap_or("-").into()),
            ("fit", fit_text(sense.fit)),
            ("mtype", sense.mtype.map_or("unknown".into(), |t| t.to_string())),
            ("worn", sense.worn.as_ref().map_or("unreadable".into(), |w| w.len().to_string())),
            ("item", hex32(h.plan.item)),
            ("lookup_ok", yn(p.lookup_ok)),
            ("now_ms", sense.now_ms.to_string()),
        ]);
    }
    let before = h.phase_name();
    {
        let mut env = DllEnv { game: &mut p.game, journal_ok: p.journal_ok, player: pt };
        h.step(&sense, &mut env);
    }
    if p.game.last_key != p.logged_key {
        if let Some(k) = p.game.last_key {
            emit("hat_key", &[("item", hex32(item)), ("key", k.iter().map(|b| format!("{b:02x}")).collect()), ("type", pr.mtype.map_or("unknown".into(), |t| t.to_string()))]);
        }
        p.logged_key = p.game.last_key;
    }
    let after = h.phase_name();
    if after != before {
        emit("hat_phase", &[("from", before.into()), ("to", after.into())]);
    }
    if !p.hat_done_logged {
        if let Some(what) = fault_seen(h) {
            let (code, at, data) = crate::live::last_fault();
            emit("hat_fault_detail", &[("what", what), ("code", hex32(code)), ("at", hex64(at as u64)), ("data", hex64(data as u64))]);
            p.hat_done_logged = true;
        }
    }
    if p.cfg.capture {
        capture_frame_hooks(p, before, after);
    }
}

/// The `cap ... no_capture_folder` line was written (once per session).
static CAP_NO_FOLDER_SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Hold-phase picture times after the hat showed (ms): streaming and the camera both move, so several.
const CAP_HOLD_MS: [u64; 6] = [300, 1_000, 2_500, 5_000, 10_000, 20_000];

/// probe_capture: asks the larp host for a picture of the frame two presents ahead by creating `now` in its capture
/// folder (larp-gpu capture.rs `listed`; the host removes the file and saves `frame-<n>.png` at half size). Never
/// waits; a `now` not yet taken by the host is left as it is (the next picture is skipped and logged).
fn capture_now(p: &mut Probe, tag: &str) {
    if p.cap_dir.is_none() {
        match p.cfg.capture_dir.as_deref() {
            Some(d) => p.cap_dir = Some(std::path::PathBuf::from(d)),
            None => {
                // said once per session: it was 12,348 of the 111,936 probe lines 12-10/11, eating the 20,000-line
                // budget (findings/DB-audit.md)
                if !CAP_NO_FOLDER_SAID.swap(true, Relaxed) {
                    emit("cap", &[("tag", tag.into()), ("result", "no_capture_folder".into()), ("further", "not_logged".into())]);
                }
                return;
            }
        }
    }
    let Some(dir) = p.cap_dir.as_ref() else { return };
    let f = dir.join("now");
    let result = if f.exists() {
        "busy_previous_not_taken"
    } else {
        match std::fs::write(&f, b"") {
            Ok(()) => "asked",
            Err(_) => "write_failed",
        }
    };
    emit("cap", &[("tag", tag.into()), ("result", result.into()), ("now_ms", now_ms().to_string())]);
}

/// The picture schedule around the hat: `pre` as the item is requested (not shown yet), `hold_<ms>` after it shows,
/// `post` once the restore is verified.
fn capture_frame_hooks(p: &mut Probe, before: &str, after: &str) {
    if before == "wait" && after == "request" {
        capture_now(p, "pre");
    }
    if before == "verify" && after == "hold" {
        p.cap_hold_at = Some(now_ms());
        p.cap_hold_shots = 0;
    }
    if after == "done" && before != "done" {
        capture_now(p, "post");
        p.cap_hold_at = None;
    }
    if let Some(at) = p.cap_hold_at {
        if after == "hold" {
            if let Some(&due) = CAP_HOLD_MS.get(p.cap_hold_shots) {
                if now_ms().saturating_sub(at) >= due {
                    p.cap_hold_shots += 1;
                    capture_now(p, &format!("hold_{due}"));
                }
            }
        } else {
            p.cap_hold_at = None;
        }
    }
}

/// The fault reason of a finished machine (for the detail line), once.
fn fault_seen(h: &HatMachine) -> Option<String> {
    match h.verdict() {
        Some(Verdict::Fault(r)) => Some(r.clone()),
        _ => None,
    }
}

// ------------------------------------------------------------------------------------------------ scene watcher (BW, BV-E0)

/// Every this many ms: player, same-model peds, studio records. The camera block at most once per `CAM_EVERY_MS`.
const SCENE_EVERY_MS: u64 = 500;
const CAM_EVERY_MS: u64 = 1_000;
const SCENE_BEAT_MS: u64 = 10_000;
/// Same-model peds farther than this from the player are not logged (shop stand-ins are about 1.3 m away).
const TWIN_RADIUS_M: f32 = 30.0;
/// Frame pictures on scene changes (probe_capture): at most one per this many ms.
const SCENE_CAP_MS: u64 = 2_000;

fn pos_of(ped: usize) -> Option<[f32; 3]> {
    let mut raw = [0u8; 16];
    mem::bytes(ped + ENT_POS, &mut raw).then(|| unpack_sector_pos(&raw)).filter(|v| v.iter().all(|x| x.is_finite()))
}

fn dm(v: [f32; 3]) -> [i32; 3] {
    // decimetres: small enough to see a 1.3 m offset, coarse enough that idle sway does not spam
    [(v[0] * 10.0) as i32, (v[1] * 10.0) as i32, (v[2] * 10.0) as i32]
}

fn moved(a: Option<[i32; 3]>, b: Option<[i32; 3]>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => (0..3).any(|i| (a[i] - b[i]).abs() >= 5),
        (a, b) => a != b,
    }
}

fn pos_text(v: Option<[i32; 3]>) -> String {
    v.map_or("-".into(), |p| format!("{:.1},{:.1},{:.1}", p[0] as f32 / 10.0, p[1] as f32 / 10.0, p[2] as f32 / 10.0))
}

fn worn_text(w: &Option<Vec<u32>>) -> String {
    w.as_ref().map_or("unreadable".into(), |v| v.iter().map(|i| format!("{i:08x}")).collect::<Vec<_>>().join(","))
}

/// Read-only: ReadProcessMemory reads only, no title call, no write.
fn scene_frame(p: &mut Probe, sight: &Sight) -> bool {
    let ms = now_ms();
    let base = p.base;
    let cap_on = p.cfg.capture;
    let Some(sc) = p.scene.as_mut() else { return false };
    if ms < sc.next_ms {
        return false;
    }
    sc.next_ms = ms + SCENE_EVERY_MS;
    sc.ticks += 1;
    let mut want_cap: Option<&'static str> = None;

    // the player
    let pt = sight.player();
    let pr = &pt.read;
    sc.player_ped = pr.ped;
    // any played model, not only the two leads: its body marker says male or female (a swapped-in man kept Lucia's
    // body here, and with it bras, female twin shoes and hands, and female hair fits)
    if let Some(b) = pr.model_key.map(body_of_model).filter(|b| *b != 0).or_else(|| pr.mtype.map(body_of_mtype)) {
        PLAYER_BODY.store(b, Relaxed);
    }
    let ppos = (pr.ped != 0).then(|| pos_of(pr.ped)).flatten();
    let pworn = pt.items();
    let ppos_dm = ppos.map(dm);
    if pworn != sc.player_worn {
        emit("scene_player_worn", &[("ped", hex64(pr.ped as u64)), ("model", opt_hex(pr.model_key)), ("worn", worn_text(&pworn)), ("before", worn_text(&sc.player_worn))]);
        sc.player_worn = pworn;
        want_cap = Some("player_worn");
    }
    if moved(ppos_dm, sc.player_pos) {
        sc.player_pos = ppos_dm;
    }

    // same-model peds in the pool
    let mut twins = Vec::new();
    if sc.pool_refused.is_none() {
        let mut raw = [0u8; 0x38];
        let header = mem::u64(base + PED_POOL_PTR).and_then(plausible).filter(|pool| mem::bytes(*pool, &mut raw));
        if !sc.header_logged {
            sc.header_logged = true;
            emit("scene_pool_header", &[("pool", opt_hex(header.map(|x| x as u64))), ("raw", hex_bytes(&raw))]);
        }
        match (header, pool_header(&raw)) {
            (None, _) => sc.pool_refused = Some("pool_ptr_unreadable"),
            (_, None) => sc.pool_refused = Some("header_implausible"),
            (Some(_), Some(h)) => {
                let mut flags = vec![0u8; h.count as usize * 4];
                if mem::bytes(h.flags, &mut flags) {
                    for i in 0..h.count as usize {
                        let fl = u32::from_le_bytes(flags[i * 4..i * 4 + 4].try_into().unwrap());
                        if !slot_live(fl, h.mask) {
                            continue;
                        }
                        let ped = h.storage + i * h.elem as usize;
                        if ped == pr.ped {
                            continue;
                        }
                        let key = mem::u64(ped + PED_RECORD).and_then(plausible).and_then(|r| mem::u64(r + REC_MODEL_KEY));
                        if key.is_none() || key != pr.model_key {
                            continue;
                        }
                        let pos = pos_of(ped);
                        if let (Some(a), Some(b)) = (pos, ppos) {
                            if distance(a, b) > TWIN_RADIUS_M {
                                continue;
                            }
                        }
                        let tr = read_ped(&ProcMem, base, ped);
                        let worn = tr.meta.and_then(|m| read_worn(&ProcMem, m).ok()).map(|(w, _)| items_of(&w));
                        let dist_m = pos.zip(ppos).map(|(a, b)| distance(a, b));
                        let dz_m = pos.zip(ppos).map(|(a, b)| a[2] - b[2]);
                        // our own preview copy (the CPed* preview_copy published) is the stand-in whatever it wears:
                        // owner 12-12, played as Jason from a save, the copy was born in Jason's base 37 pieces while
                        // the player wore 97, so the worn-list match refused it (fur, hats, clothing all dead)
                        let ours = ped == crate::target::status().copy;
                        let born_copy = ours
                            || match sc.twins.iter().find(|o| o.ped == ped) {
                                Some(o) => o.born_copy,
                                None => same_worn(&worn, &sc.player_worn),
                            };
                        twins.push(Twin { ped, pos: pos.map(dm), draw: tr.draw.is_some_and(|d| d != 0), worn, dist_m, dz_m, born_copy });
                    }
                } else {
                    sc.pool_refused = Some("flags_unreadable");
                }
            }
        }
        if let Some(r) = sc.pool_refused {
            emit("scene_pool_refused", &[("reason", r.into())]);
        }
    }
    let changed_set = twins.iter().map(|t| t.ped).collect::<Vec<_>>() != sc.twins.iter().map(|t| t.ped).collect::<Vec<_>>();
    for t in &twins {
        let old = sc.twins.iter().find(|o| o.ped == t.ped);
        let worn_changed = old.is_none_or(|o| o.worn != t.worn);
        if worn_changed || old.is_none_or(|o| moved(o.pos, t.pos) || o.draw != t.draw) {
            let dist = match (t.pos, ppos_dm) {
                (Some(a), Some(b)) => format!("{:.2}", distance(a.map(|x| x as f32 / 10.0), b.map(|x| x as f32 / 10.0))),
                _ => "-".into(),
            };
            emit(
                "scene_twin",
                &[("ped", hex64(t.ped as u64)), ("new", yn(old.is_none())), ("born_copy", yn(t.born_copy)), ("dz_m", t.dz_m.map_or("-".into(), |z| format!("{z:.2}"))), ("pos", pos_text(t.pos)), ("player_pos", pos_text(ppos_dm)), ("dist_m", dist), ("draw", yn(t.draw)), ("worn_changed", yn(worn_changed && old.is_some())), ("worn", worn_text(&t.worn))],
            );
            if worn_changed && old.is_some() {
                want_cap = want_cap.or(Some("twin_worn"));
            }
        }
    }
    for o in sc.twins.iter().filter(|o| !twins.iter().any(|t| t.ped == o.ped)) {
        emit("scene_twin_gone", &[("ped", hex64(o.ped as u64))]);
    }
    if changed_set {
        emit("scene_twins", &[("count", twins.len().to_string()), ("player", hex64(pr.ped as u64)), ("player_pos", pos_text(ppos_dm))]);
        want_cap = want_cap.or(Some("twin_set"));
    }
    sc.twins = twins;

    // the final camera block, raw
    if ms >= sc.cam_ms {
        let mut cam = vec![0u8; CAM_BYTES];
        if mem::bytes(base + CAM_FINAL, &mut cam) && cam != sc.cam {
            sc.cam_ms = ms + CAM_EVERY_MS;
            emit("scene_cam", &[("f32", floats_text(&cam))]);
            sc.cam = cam;
        }
    }

    // studio-shot globals and the first page of records
    let count = mem::u32(base + STUDIO_COUNT);
    let out = mem::u32(base + STUDIO_OUTPUT_COUNTER);
    let mut recs = Vec::new();
    if let Some(page) = mem::u64(base + STUDIO_PAGES).and_then(plausible) {
        let mut buf = vec![0u8; STUDIO_RECORD * STUDIO_PER_PAGE];
        if mem::bytes(page, &mut buf) {
            recs = buf.chunks_exact(STUDIO_RECORD).map(studio_fields).collect();
        }
    }
    if count != sc.studio_count || out != sc.studio_out || recs != sc.studio_recs {
        let rtext = recs.iter().enumerate().filter(|(_, r)| **r != [0; 4]).map(|(i, r)| format!("{i}:{:08x}/{:x}/{:08x}/{:08x}", r[0], r[1], r[2], r[3])).collect::<Vec<_>>().join(";");
        emit("scene_studio", &[("count", count.map_or("-".into(), |c| c.to_string())), ("output_counter", out.map_or("-".into(), |c| c.to_string())), ("records", if rtext.is_empty() { "none".into() } else { rtext })]);
        if out != sc.studio_out && sc.studio_out.is_some() {
            want_cap = Some("studio_output");
        }
        sc.studio_count = count;
        sc.studio_out = out;
        sc.studio_recs = recs;
    }

    if ms >= sc.beat_ms {
        sc.beat_ms = ms + SCENE_BEAT_MS;
        emit("scene_beat", &[("ticks", sc.ticks.to_string()), ("twins", sc.twins.len().to_string()), ("player_pos", pos_text(sc.player_pos)), ("pool", sc.pool_refused.unwrap_or("ok").into())]);
    }
    let cap = want_cap.filter(|_| cap_on && ms >= sc.cap_ms);
    if cap.is_some() {
        sc.cap_ms = ms + SCENE_CAP_MS;
    }
    if let Some(tag) = cap {
        capture_now(p, tag);
    }
    true
}

/// The takeover's way to the preview copy's script (`coll_dress`): whole-outfit dressing, only for the preview copy.
struct CollLink<'a> {
    copy: usize,
    base: usize,
    cats: &'a [(u32, u32)],
}

impl DressLink for CollLink<'_> {
    fn ready(&mut self, ped: usize) -> Result<(), String> {
        if self.copy == 0 || ped != self.copy {
            return Err("not the preview copy".into());
        }
        crate::coll_dress::ready()
    }
    fn post(&mut self, seq: u32, ped: usize, look: &[u32]) {
        crate::coll_dress::post(seq, ped, look);
    }
    fn post_vars(&mut self, seq: u32, ped: usize, look: &[u32], vars: &[(u32, u32)]) {
        crate::coll_dress::post_vars(seq, ped, look, vars);
    }
    fn poll(&mut self, seq: u32) -> DressAnswer {
        crate::coll_dress::poll(seq)
    }
    /// The copy's script ran within the last second (preview_copy.rs).
    fn alive(&mut self) -> bool {
        crate::preview_copy::now_ms().saturating_sub(crate::preview_copy::OWNER_SEEN_MS.load(std::sync::atomic::Ordering::Relaxed)) < 1_000
    }
    fn prefetch(&mut self, ped: usize, look: &[u32], vars: &[(u32, u32)]) {
        if self.copy != 0 && ped == self.copy {
            crate::coll_dress::prefetch(ped, look, vars);
        }
    }
    fn dress_pairs(&mut self, look: &[u32], vars: &[(u32, u32)]) -> Option<Vec<(u32, u32)>> {
        crate::coll_dress::dress_pairs(look, vars)
    }
    /// A worn item's category from the worn lists (def+0x54); else the item record's (+0x54 of the 0x58-byte record the
    /// type table lookup finds, its +0x50 checked to be the item; INFERRED to be the same def layout, findings/B #15).
    fn category(&mut self, mtype: u8, item: u32) -> Option<u32> {
        if let Some((_, c)) = self.cats.iter().find(|(i, _)| *i == item) {
            return Some(*c);
        }
        match metaped_lookup(&ProcMem, self.base, mtype, item) {
            Ok(Lookup::Found(rec)) if ProcMem.u32(rec + DEF_ITEM) == Some(item) => ProcMem.u32(rec + DEF_CAT).filter(|c| *c != 0),
            _ => None,
        }
    }
}

/// When the takeover last stepped (scene tick or `TAKEOVER_FAST_MS` step).
static TAKEOVER_LAST_MS: AtomicU64 = AtomicU64::new(0);

/// The menu was open at the last takeover tick (the look book is dropped when it opens again).
static MENU_WAS_OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The wardrobe takeover, once per scene tick: picks the one stand-in near the player from the watcher's list, reads it
/// again (same entity, same model as the player, not the player), points the adapter at it and steps the machine.
/// `scene_tick`: a full scene tick (false: a fast step between them, which leaves the "Fits my body" table alone).
fn takeover_frame(p: &mut Probe, scene_tick: bool, sight: &Sight) {
    let base = p.base;
    let ms = now_ms();
    if p.takeover.as_ref().is_none_or(|t| t.stopped()) {
        return;
    }
    let Some(sc) = p.scene.as_ref() else { return };
    let player_ped = sc.player_ped;
    let cands: Vec<Cand> = sc.twins.iter().map(|w| Cand { ped: w.ped, dist_m: w.dist_m, dz_m: w.dz_m, draw: w.draw, born_copy: w.born_copy }).collect();
    let verdict = stand_in_verdict(&cands);
    let pt = sight.player();
    let pr = &pt.read;
    // People's Pieces by worn slot, once per body type (people_slots.rs, owner 12-12)
    if let Some(kv) = pr.mtype.and_then(|m| crate::people_slots::tick(base, m)) {
        emit("people_slots", &kv);
    }
    // and by the slots the people around wear them in (the tables above hold none of them, 12-13)
    if let Some(kv) = crate::people_slots::learn_tick(base) {
        emit("people_slots_learned", &kv);
    }
    if sc.verdict != Some(verdict) {
        emit("takeover_verdict", &[("target", match verdict { Ok(ped) => hex64(ped as u64), Err(_) => "-".into() }), ("refused", verdict.err().unwrap_or("-").into()), ("copies", cands.len().to_string())]);
        if let Some(sc) = p.scene.as_mut() {
            sc.verdict = Some(verdict);
        }
    }
    let Some(t) = p.takeover.as_mut() else { return };
    // the preview copy (menu open, anywhere) comes before any wardrobe copy; its base is the player's outfit
    let preview = crate::target::status();
    let lucia_copy = preview.copy;
    let player_slots = pt.slots().cloned();
    // the menu's target (owner 12-11, preview_copy / target.rs): the copy's base is the player's outfit, the other
    // lead's (read from their real ped) or, for a person, what it wears when first taken (None)
    use crate::target::Base;
    let target_model = preview.model;
    let base_slots = match preview.base {
        Base::Stand => None,
        Base::Partner(bp) => read_ped(&ProcMem, base, bp).meta.and_then(|m| read_worn(&ProcMem, m).ok()).map(|(w, _)| w),
        Base::Player => player_slots.clone(),
    };
    let base_worn = base_slots.as_ref().map(|w| {
        let mut items = items_of(w);
        if !matches!(preview.base, Base::Partner(_)) {
            crate::probe_logic::drop_taken_off(&mut items);
        }
        items
    });
    // the parlor copy (owner 12-11, option A: Mandy shows Lucia's tattoos while parlor mode is on): it stands in for the
    // preview copy this tick when `parlor::frame` chooses it; Keep, Undo and Wear stay on Lucia's look book
    let parlor_ped = preview.parlor;
    let lucia_read = (lucia_copy != 0).then(|| read_ped(&ProcMem, base, lucia_copy));
    let lucia_mtype = lucia_read.as_ref().and_then(|r| r.mtype);
    let parlor_pick = {
        let lookup_ok = &mut p.lookup_ok;
        let mut fit = |mtype: u8, item: u32| title_lookup(base, lookup_ok, "parlor_fault", mtype, cac_core::addon::fit_anchor(item));
        if lucia_copy != 0 {
            crate::parlor::frame(base, parlor_ped, lucia_mtype, t, scene_tick, &mut fit)
        } else {
            crate::parlor::IN_USE.store(false, std::sync::atomic::Ordering::Release);
            None
        }
    };
    let copy = parlor_pick.unwrap_or(lucia_copy);
    let is_parlor = parlor_pick.is_some();
    // each worn item's category (its slot), for a preview taking the place of the base item in its slot
    let mut cats: Vec<(u32, u32)> = player_slots.iter().flatten().chain(base_slots.iter().flatten()).map(|w| (w.item, w.cat)).collect();
    let verdict = if copy != 0 && copy != pr.ped { Ok(copy) } else { verdict };
    let lead_copy = |ped: usize| ped == copy && !is_parlor;
    let mut copy_slots: Option<Vec<(u32, u32)>> = None;
    let stand_in = verdict
        .ok()
        .filter(|ped| *ped != pr.ped && pr.ped == player_ped)
        // owner 12-12: a cap, then shades, flashed on at the title's mirror: with the preview copy on, only our own copy
        // (or the parlor stand-in) is ever dressed, never another ped of the player's model (the mirror's)
        .filter(|ped| !crate::preview_copy::ENABLED.load(std::sync::atomic::Ordering::Relaxed) || (copy != 0 && *ped == copy))
        .and_then(|ped| {
            let r = match lucia_read.as_ref().filter(|r| r.ped == ped) {
                Some(r) => r.clone(),
                None => read_ped(&ProcMem, base, ped),
            };
            // the preview copy may be another model than the player (the other lead, a person): the one it was made of
            let same_model = r.model_key.is_some()
                && (r.model_key == pr.model_key
                    || (lead_copy(ped) && target_model != 0 && r.model_key == Some(target_model))
                    || (ped == copy && is_parlor && r.model_key == Some(crate::parlor_logic::MANDY_MODEL)));
            match (same_model, r.ent, r.mtype) {
                (true, Some(ent), Some(mtype)) => {
                    let slots = r.meta.and_then(|m| read_worn(&ProcMem, m).ok()).map(|(w, _)| w);
                    cats.extend(slots.iter().flatten().map(|w| (w.item, w.cat)));
                    if lead_copy(ped) {
                        copy_slots = Some(slots.iter().flatten().map(|w| (w.item, w.cat)).collect());
                    }
                    let worn = slots.as_ref().map(|w| items_of(w));
                    Some(StandIn { ped, ent, mtype, worn, base: if lead_copy(ped) { base_worn.clone() } else { None } })
                }
                _ => None,
            }
        });
    // no stand-in: the adapter points at nothing, never at a ped that may be gone
    match stand_in.as_ref() {
        Some(s) => p.game.retarget(s.ped, s.ent, s.mtype),
        None => p.game.retarget(0, 0, 0),
    }
    let lookup_ok = &mut p.lookup_ok;
    let mut fit = |mtype: u8, item: u32| title_lookup(base, lookup_ok, "takeover_fault", mtype, cac_core::addon::fit_anchor(item));
    // the menu's "Fits my body": the title's answer for the loaded body, a slice of the catalog per tick
    if let (true, Some(ft), Some(mt)) = (scene_tick, FIT_TABLE.get(), pr.mtype) {
        if !ft.step(mt, &mut fit) {
            emit("fit_table_stopped", &[("mtype", mt.to_string())]);
        }
    }
    let due = std::mem::take(&mut t.capture_due);
    // the default cycle uses only the loaded body's items
    if p.cfg.takeover_items == DEFAULT_TAKEOVER_ITEMS {
        match pr.model_key.map(body_of_model) {
            Some(1) => t.use_items(DEFAULT_TAKEOVER_ITEMS_JASON),
            Some(2) => t.use_items(DEFAULT_TAKEOVER_ITEMS_LUCIA),
            _ => {}
        }
    }
    // the per-character look book (Jason / Lucia edit swap): its key for this stand-in; the pages are dropped when the
    // menu opens again
    let look_key = preview.key();
    t.set_look_key(look_key);
    let open = crate::preview_copy::WANT.load(Relaxed);
    if open && !MENU_WAS_OPEN.swap(true, Relaxed) {
        t.menu_opened();
    } else if !open {
        MENU_WAS_OPEN.store(false, Relaxed);
    }
    crate::probe_logic::set_copy_slots(copy_slots.unwrap_or_else(crate::player_wear::copy_worn_slots));
    if crate::fitting::take_rebase() {
        t.rebase(&mut emit);
    }
    t.bind_session(stand_in.as_ref());
    for a in crate::fitting::take_asks() {
        t.apply(a, stand_in.as_ref().and_then(|s| s.worn.as_deref()), &mut emit);
    }
    let player_model = pr.model_key.unwrap_or(0);
    crate::coll_dress::set_player_model(player_model);
    crate::eye_colour::sync_live_player(player_model);
    crate::addon_host::panels_sync_live_player(player_model);
    let copy = if copy == 0 && crate::probe_logic::SALON_CAPTURE.load(Relaxed) {
        stand_in.as_ref().map_or(0, |s| s.ped)
    } else {
        copy
    };
    let mut dress = CollLink { copy, base, cats: &cats };
    t.step(ms, pr.ped, stand_in.as_ref(), &mut fit, &mut p.game, &mut dress, &mut emit);
    let session = t.session();
    let ped = stand_in.as_ref().map_or(0, |s| s.ped);
    let look = (session != 0 && ped != 0 && !t.baseline().is_empty()).then(|| t.wear_look());
    crate::player_wear::publish(session, ped, look_key, look);
    crate::fitting::tell(&t.take_seen());
    for (item, body) in t.take_dropped() {
        crate::dropped::record(item, body);
    }
    for (item, body) in t.take_unshown() {
        crate::dropped::note_unshown(item, body);
    }
    let cap_body = crate::card_capture::capture_body(pr.model_key, target_model, stand_in.as_ref().is_some_and(|s| copy != 0 && s.ped == copy), is_parlor);
    crate::card_capture::takeover_seen(t, stand_in.as_ref().map(|s| (s.ped, s.ent, s.worn.as_deref())), copy, cap_body, is_parlor);
    if t.stopped() {
        let (code, at, data) = crate::live::last_fault();
        if code != 0 {
            emit("takeover_fault_detail", &[("code", hex32(code)), ("at", hex64(at as u64)), ("data", hex64(data as u64))]);
        }
    }
    // the picture one tick (500 ms) after the item went on, so it has streamed in
    if due && p.cfg.capture {
        capture_now(p, "takeover_shown");
    }
}
