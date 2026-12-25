//! The animation wheel (owner 12-11: "adding an animations wheel like the weapons/items wheels"), the DLL side. Pure
//! logic and its tests: `cac_core::anim_wheel`; the picture: `cac_ui::anim_wheel`.
//!
//! Config, villain-wear-render.txt (needs `mode = canvas` for the overlay and the input hooks, and VISE for the
//! natives):
//! ```text
//! anim_wheel     = on | off          (default off)
//! anim_wheel_key = 6                 (default 6; a letter, digit, F13..F24 or 0x code; off = no key)
//! anim_wheel_pad = lb+up             (default LB + D-pad Up; buttons joined by +; off = no chord)
//! ```
//! Keys and chords other tools use are refused (F1..F12, Kerosene's and ViceHook's keys, the larp host's stand-in pad
//! keys, RB + D-pad Left (ours) / Down (Menyoo) / Right, LB + RB); the default is used and the log says why.
//!
//! UI thread (`Driver`, from overlay.rs while the studio menu is closed): holding the key or the chord opens the wheel
//! (the overlay takes input like the menu does, the right stick included); the left or right stick or the mouse points
//! at a slice, letting go (or A / click / Enter) plays it, B / Esc / right click cancels, Y / Space or the centre
//! stops; D-pad Left / Right, RB, Q / E or the mouse wheel change page. A tap that opens and lets go at once keeps the
//! wheel open. While an animation plays and the wheel is closed, the real left stick and W A S D / Space are watched:
//! moving stops it (once the controls were at rest after it started).
//!
//! Script thread (`tick`, from the VISE tick): plays on the PLAYER with `cac_core::anims::Machine` (never frozen,
//! `anim_play::Game { wheel: true }`). This is the only place an animation runs on the player (the Animations tab plays
//! on the preview copy or an NPC target). Refused, and stopped while playing, in a vehicle, not on foot, in a
//! cutscene, faded out, in a player switch, dead, ragdoll, falling, in the air, in water or swimming, climbing,
//! jumping, in combat (IS_PED_IN_COMBAT, melee, shooting, aiming, free aiming), during our model change, or moving
//! faster than 2 m/s; a check that cannot be read refuses. IS_PLAYER_CONTROL_ON is not read (it reads off while our
//! menu is open). Extra entries appear only when unlocked by an external add-on (`cac_core::anim_wheel::pages`).
//!
//! `anim_wheel_mode = game_wheel` (owner 12-11: "a third wheel in the weapons/items menu"): no chord; hold LB (the
//! title's wheel on Items), RB (Weapons), RB again: our Animations page over the title's wheel, favourites first. The
//! stick points, letting go of LB plays, Y stops, holding Y adds / removes the slice's favourite, D-pad Left / Right
//! pages, RB goes on to Items. The tab is tracked from the pad (`cac_core::anim_wheel::Tracker`, from the input hooks
//! so the RB press that shows our page never reaches the title); the title wheel's open state is read from the HUD
//! screen table (`quick_select_shown`, RE of VODKA 0.5.5 mouselook.rs and VISE gta6-scarlett-ecs-reference.md s 8.3,
//! game 1.0.2.1; UNVERIFIED by us in the title). Events `wheel_game_*`, `wheel_hud`, `wheel_fav`.
//!
//! Natives (VISE docs natives-verified-1.0.2.1.md and re-shards/sweep-ped-entity-player-1.0.2.1.md, all UNVERIFIED in
//! game by us): IS_PED_IN_COMBAT 0x9959D871B7A60E03 (h, target h: none passed as 0, the "any target" meaning is
//! UNVERIFIED), IS_PED_IN_MELEE_COMBAT 0xE152AEA6B1DF64D3, IS_PED_SHOOTING 0x32F80E5ECB9E97D7, _IS_PED_AIMING
//! 0x4A3021953243129D, IS_PLAYER_FREE_AIMING 0xB41E31626C906982 (player index), IS_PED_SWIMMING 0xED6A4B3D621CD89C,
//! IS_PED_CLIMBING 0xB74019DCAC1734B0, IS_PED_JUMPING 0xFF5F4068312543A6, GET_ENTITY_SPEED 0x5ACC207E04945AEF; the
//! photo session's checks (photo_spot.rs) for the rest. Events: `anim_wheel_*` in the probe log.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering::*};
use std::sync::{Arc, Mutex, OnceLock};

use cac_core::anim_wheel::{self as aw, Config, GameEv, Mode, Outcome, Page, Sel, Wheel};
use cac_core::anims::{self, AnimHost, Clip, Entry, Machine, Phase, Unfreeze};
use cac_input_pure::{shape, InputSink};
use cac_ui::anim_wheel::{game_hints, hints, WheelView};
use cac_ui::presenter::Presenter;

use crate::anim_play::Game;
use crate::input::hooks;
use crate::preview_copy::{handle_args, now_ms, player, H};
use crate::vise_link::invoke;

use crate::nat;

/// While an animation plays (or the wheel is open): the player is checked this often.
const CHECK_EVERY_MS: u64 = 250;
/// A confirmed animation is asked whether it still plays this often (the title may end it: then it is let go).
const SEEN_EVERY_MS: u64 = 500;

static CFG: OnceLock<Config> = OnceLock::new();
/// The wheel works this session (`anim_wheel = on` and the overlay runs in canvas mode).
static ON: AtomicBool = AtomicBool::new(false);
/// UI thread to script thread: the latest ask (a later one replaces an unread one).
static REQ: Mutex<Option<Req>> = Mutex::new(None);
/// Script thread to UI thread: an animation is wanted on the player (the move watch runs).
static PLAYING: AtomicBool = AtomicBool::new(false);
/// UI thread: the wheel is on screen (the script thread reads the refusal for it).
static UI_OPEN: AtomicBool = AtomicBool::new(false);
/// Script thread to UI thread: what plays and why it may not play now.
static STATUS: Mutex<(Option<String>, Option<&'static str>)> = Mutex::new((None, None));
static ST: Mutex<St> = Mutex::new(St { m: Machine::new(Unfreeze::Never), want: None, h: None, next_check: 0, next_ui: 0, next_seen: 0, next_veh: 0 });

enum Req {
    Play(Clip, String),
    Stop(&'static str),
}

fn note(ev: &str, detail: String) {
    crate::probe_live::emit_ext(ev, &[("detail", detail)]);
}

fn ask(r: Req) {
    if let Ok(mut q) = REQ.lock() {
        *q = Some(r);
    }
}

pub fn configure(host: pengvin_mod::Host, cfg_text: &str, canvas: bool) {
    let (cfg, warnings) = Config::parse(cfg_text);
    for w in warnings {
        crate::log(&format!("anim_wheel: {w}"));
    }
    let _ = CFG.set(cfg);
    let on = cfg.on() && canvas;
    crate::hotkeys::register(host, (on && cfg.mode == Mode::Standalone).then_some(cfg));
    ON.store(on, Release);
    GAME_ON.store(on && cfg.mode == Mode::GameWheel, Release);
    let live_hint = crate::hotkeys::format_anim_wheel_binding().unwrap_or_else(|| {
        format!(
            "{} or {}",
            cfg.key.map_or("no key".into(), aw::key_name),
            if cfg.mode == Mode::GameWheel {
                "LB, RB, RB (the title's wheel)".into()
            } else {
                cfg.pad.map_or("no pad chord".into(), aw::pad_name_chord)
            }
        )
    });
    crate::log(&format!(
        "anim_wheel: {} mode={} (anim_wheel_mode = standalone|game_wheel|off, default off{}); hold {} to open; plays on the player",
        if on { "ON" } else { "off" },
        cfg.mode.name(),
        if cfg.on() && !canvas { "; needs mode = canvas" } else { "" },
        live_hint,
    ));
}

// ---------------------------------------------------------------- UI thread

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Opener {
    Key,
    Pad,
    /// The Animations page of the title's wheel (passive: the title keeps its input).
    Game,
}

struct Open {
    w: Wheel,
    by: Opener,
    pages: Vec<Page>,
    entries: Arc<Vec<Entry>>,
    note: String,
}

/// The wheel's UI-thread side. One per UI thread.
pub struct Driver {
    cfg: Config,
    open: Option<Open>,
    key_prev: bool,
    chord_gate: aw::ChordGate,
    pad_prev: u16,
    watch: aw::MoveWatch,
    shown: Option<WheelView>,
    /// Y on the title wheel's page: tap stops, hold toggles the favourite.
    y: aw::HoldTap,
    /// The HUD read worked at least once (else the pad alone tracks the tab).
    hud_ok: bool,
    hud_logged: Option<Option<bool>>,
    /// Last pointer position for standalone wheel delta tracking.
    mouse_pos: Option<(f32, f32)>,
    /// Previous mouse button mask for edge detection while standalone wheel is open.
    mouse_btn_prev: u8,
}

impl Driver {
    pub fn new() -> Driver {
        // key_prev starts "held": a key already down when the title starts does not open the wheel;
        // chord_gate starts idle, so a chord already held must be released and pressed again, first button first.
        Driver {
            cfg: CFG.get().copied().unwrap_or_default(),
            open: None,
            key_prev: true,
            chord_gate: aw::ChordGate::new(),
            pad_prev: 0,
            watch: aw::MoveWatch::default(),
            shown: None,
            y: aw::HoldTap::default(),
            hud_ok: false,
            hud_logged: None,
            mouse_pos: None,
            mouse_btn_prev: 0,
        }
    }

    /// Every UI tick while the studio menu is open: nothing of the wheel runs, and a key or chord held when the menu
    /// closes must be pressed again.
    pub fn menu_open(&mut self) {
        self.key_prev = true;
        self.chord_gate.reset();
        crate::hotkeys::take_anim_wheel_pressed();
    }

    /// The wheel goes (menu opening, input lost, a pick made).
    pub fn close(&mut self, p: &mut Presenter, why: &str) {
        let Some(o) = self.open.take() else { return };
        p.close_wheel();
        if o.by != Opener::Game {
            hooks::on_close();
            hooks::WHEEL_STICKS.store(false, Relaxed);
        }
        UI_OPEN.store(false, Relaxed);
        self.shown = None;
        self.y.clear();
        note(if o.by == Opener::Game { "wheel_game_closed" } else { "anim_wheel_closed" }, why.to_string());
    }

    fn try_open(&mut self, p: &mut Presenter, sink: &InputSink, by: Opener, now: u64, buttons: u16) {
        let (entries, favs, extra, note_text) = {
            let s = anims::lock();
            (s.entries.clone(), s.favs.clone(), s.extra, s.list_note.clone())
        };
        if !p.open_wheel(now) {
            return;
        }
        hooks::on_open();
        hooks::WHEEL_STICKS.store(true, Relaxed);
        UI_OPEN.store(true, Relaxed);
        let _ = sink.take_sdl_presses();
        if let Ok(mut s) = STATUS.lock() {
            s.1 = None; // read again for this opening (the script thread checks at once)
        }
        let pages = aw::pages(&entries, &favs, extra);
        note("anim_wheel_open", format!("by={by:?} pages={} entries={} extra={extra}", pages.len(), entries.len()));
        self.pad_prev = buttons;
        self.mouse_pos = hooks::pointer_pos();
        self.mouse_btn_prev = hooks::mouse_buttons();
        let _ = sink.drain();
        self.shown = None;
        self.open = Some(Open { w: Wheel::open(now), by, pages, entries, note: note_text });
    }

    fn view(&self, o: &Open, playstation: bool) -> WheelView {
        let page = o.pages.get(o.w.page);
        let name = |i: &usize| o.entries.get(*i).map_or(String::new(), |e| e.name.clone());
        let (playing, refusal) = STATUS.lock().map(|s| s.clone()).unwrap_or((None, None));
        WheelView {
            title: page.map_or("Dances", |p| p.group).to_string(),
            page: page.filter(|p| p.of > 1).map_or(String::new(), |p| format!("{} / {}", p.nth + 1, p.of)),
            pages: o.pages.len(),
            labels: page.map_or(vec![], |p| p.items.iter().map(name).collect()),
            sel: match o.w.sel {
                Sel::Stop => None,
                Sel::Slice(i) => Some(i),
            },
            pointer: (o.w.pointer != (0.0, 0.0)).then(|| (o.w.pointer.0 / aw::MOUSE_RADIUS * 0.92, o.w.pointer.1 / aw::MOUSE_RADIUS * 0.92)),
            playing,
            refusal: refusal.map(|r| aw::refusal_text(r).to_string()),
            empty_note: o.pages.is_empty().then(|| if o.note.is_empty() { "No favourites or dances listed (villain-wear-anims.tsv beside the DLL)".to_string() } else { o.note.clone() }),
            hints: if o.by == Opener::Game {
                game_hints(playstation)
            } else {
                let base = hints(o.by == Opener::Pad, playstation);
                match crate::hotkeys::format_anim_wheel_binding() {
                    Some(b) if !b.is_empty() && b != "Unbound" => format!("Hold {b}    {base}"),
                    _ => base,
                }
            },
            game: o.by == Opener::Game,
        }
    }

    /// Every UI tick while the studio menu is closed.
    pub fn tick(&mut self, p: &mut Presenter, sink: &InputSink, now: u64, playstation: bool) {
        if !ON.load(Relaxed) {
            return;
        }
        // the pad as SDL has it (also while the title owns input) merged with XInput
        hooks::poll_sdl_pad();
        let pad = sink.pad();
        let buttons = pad.buttons;
        if GAME_ON.load(Relaxed) && self.open.as_ref().is_none_or(|o| o.by == Opener::Game) {
            if self.game_tick(p, sink, now, playstation, &pad) {
                return;
            }
        }
        let (key, pad_mask, key_edge, chord_edge) = match crate::hotkeys::anim_wheel_binding() {
            Some((kc, pc)) => {
                let key = crate::hotkeys::is_key_chord_down(kc);
                let mask = hooks::gameinput_to_xinput(pc.buttons);
                let pressed = crate::hotkeys::take_anim_wheel_pressed();
                (key, mask, pressed && key, pressed && !key && aw::chord_holding(mask, buttons))
            }
            None => {
                let key = self.cfg.key.is_some_and(hooks::real_key_down);
                let pad = self.cfg.pad.filter(|_| self.cfg.mode == Mode::Standalone);
                let edge = pad.is_some_and(|chord| self.chord_gate.step(chord, buttons).0);
                let key_edge = key && !self.key_prev;
                self.key_prev = key;
                (key, pad.map_or(0, |chord| chord.mask), key_edge, edge)
            }
        };
        if self.open.is_none() {
            if PLAYING.load(Relaxed) {
                let left = shape::stick(pad.lx, pad.ly, shape::STICK_DEAD_ZONE);
                let keys = [b'W', b'A', b'S', b'D', 0x20].iter().any(|&k| hooks::real_key_down(u16::from(k)));
                if self.watch.step(aw::move_input(left, keys)) {
                    ask(Req::Stop("moved"));
                    self.watch.reset();
                }
            }
            if key_edge || chord_edge {
                self.try_open(p, sink, if key_edge { Opener::Key } else { Opener::Pad }, now, buttons);
            }
            self.pad_prev = buttons;
            return;
        }
        if !p.wheel_alive(now) {
            self.close(p, "input_lost");
            return;
        }
        let Some(o) = self.open.as_ref() else { return };
        let mut i = aw::In {
            hold: match o.by {
                Opener::Key => key,
                Opener::Pad => aw::chord_holding(pad_mask, buttons),
                Opener::Game => return,
            },
            ..aw::In::default()
        };
        let (l, r) = (shape::stick(pad.lx, pad.ly, shape::STICK_DEAD_ZONE), shape::stick(pad.rx, pad.ry, shape::STICK_DEAD_ZONE));
        i.stick = if l.0.hypot(l.1) >= r.0.hypot(r.1) { l } else { r };
        let (dx, dy, lmb, rmb, wheel) =
            hooks::poll_wheel_mouse(&mut self.mouse_pos, &mut self.mouse_btn_prev, sink);
        i.mouse = (dx, dy);
        i.accept |= lmb;
        i.cancel |= rmb;
        // a turn away from the user is the previous page
        i.prev |= wheel > 0;
        i.next |= wheel < 0;
        while let Some(e) = sink.pop_key() {
            if !e.down {
                continue;
            }
            match e.vk {
                0x0D => i.accept = true,
                0x1B | 0x08 => i.cancel = true,
                0x20 => i.stop = true,
                0x25 | 0x51 => i.prev = true, // Left, Q
                0x27 | 0x45 => i.next = true, // Right, E
                _ => {}
            }
        }
        while sink.pop_char().is_some() {}
        let pressed = buttons & !self.pad_prev;
        self.pad_prev = buttons;
        use aw::pad as b;
        i.accept |= pressed & b::A != 0;
        i.cancel |= pressed & b::B != 0;
        i.stop |= pressed & b::Y != 0;
        i.prev |= pressed & b::LEFT != 0;
        i.next |= pressed & (b::RIGHT | b::RB) != 0;
        let out = {
            let Some(o) = self.open.as_mut() else { return };
            o.w.step(now, &i, &o.pages)
        };
        self.finish(p, out, playstation);
    }

    /// A step's outcome: play / stop / cancel close the wheel; none redraws it when the view changed.
    fn finish(&mut self, p: &mut Presenter, out: Option<Outcome>, playstation: bool) {
        match out {
            Some(Outcome::Play(e)) => {
                let Some(entry) = self.open.as_ref().and_then(|o| o.entries.get(e).cloned()) else { return self.close(p, "stale_entry") };
                note("anim_wheel_pick", format!("name={:?} dict={:#010x} clip={:#010x}", entry.name, entry.dict, entry.clip));
                ask(Req::Play(entry.clip_ref(), entry.name.clone()));
                self.watch.reset();
                self.close(p, "play");
            }
            Some(Outcome::Stop) => {
                ask(Req::Stop("wheel"));
                self.close(p, "stop");
            }
            Some(Outcome::Cancel) => self.close(p, "cancel"),
            None => {
                let Some(o) = self.open.as_ref() else { return };
                let v = self.view(o, playstation);
                if self.shown.as_ref() != Some(&v) {
                    p.draw_wheel(&v);
                    self.shown = Some(v);
                }
            }
        }
    }
}


impl Driver {
    /// game_wheel mode, every UI tick (no standalone wheel open). True: the title wheel's page owns this tick.
    fn game_tick(&mut self, p: &mut Presenter, sink: &InputSink, now: u64, playstation: bool, pad: &cac_input_pure::xinput::PadState) -> bool {
        let lb = game_lb_held(now) || pad.buttons & aw::pad::LB != 0;
        let shown = if lb {
            let r = quick_select_shown();
            self.hud_ok |= r.is_some();
            r
        } else if self.hud_ok {
            Some(false)
        } else {
            None
        };
        if lb && self.hud_logged != Some(shown) {
            self.hud_logged = Some(shown);
            note("wheel_hud", format!("quick_select={}", shown.map_or("unread", |b| if b { "shown" } else { "hidden" })));
        }
        HUD_SHOWN.store(match shown { None => 2, Some(true) => 1, Some(false) => 0 }, Relaxed);
        for ev in game_refresh(now) {
            match ev {
                GameEv::Enter => self.game_enter(p, now),
                GameEv::Leave => self.close(p, "rb_items"),
                GameEv::Lost => self.close(p, "game_wheel_closed"),
                GameEv::Release => {
                    let out = self.open.as_mut().filter(|o| o.by == Opener::Game).map(|o| o.w.step(now, &aw::In::default(), &o.pages));
                    if let Some(out) = out {
                        note("wheel_game_release", format!("{out:?}"));
                        self.finish(p, out, playstation);
                    }
                    // a cancel (released on the centre) leaves it open: close it
                    self.close(p, "released");
                }
            }
        }
        if self.open.as_ref().is_none_or(|o| o.by != Opener::Game) {
            return false;
        }
        if !game_ours() {
            // an event was missed: our page never outlives the tracker's
            self.close(p, "not_ours");
            return true;
        }
        let buttons = pad.buttons;
        let pressed = buttons & !self.pad_prev;
        self.pad_prev = buttons;
        let (l, r) = (shape::stick(pad.lx, pad.ly, shape::STICK_DEAD_ZONE), shape::stick(pad.rx, pad.ry, shape::STICK_DEAD_ZONE));
        let mut i = aw::In { hold: true, stick: if l.0.hypot(l.1) >= r.0.hypot(r.1) { l } else { r }, ..aw::In::default() };
        i.prev |= pressed & aw::pad::LEFT != 0;
        i.next |= pressed & aw::pad::RIGHT != 0;
        match self.y.step(now, buttons & aw::pad::Y != 0) {
            Some(aw::Press::Tap) => {
                ask(Req::Stop("wheel_y"));
                note("wheel_game_stop", String::new());
            }
            Some(aw::Press::Hold) => self.game_favourite(),
            None => {}
        }
        // drain what the overlay's input queue collected (the page takes no keys or mouse)
        let _ = sink.drain();
        while sink.pop_key().is_some() {}
        while sink.pop_char().is_some() {}
        let out = {
            let Some(o) = self.open.as_mut() else { return true };
            o.w.step(now, &i, &o.pages)
        };
        self.finish(p, out, playstation);
        true
    }

    fn game_enter(&mut self, p: &mut Presenter, now: u64) {
        if self.open.is_some() {
            return;
        }
        let (entries, favs, extra, note_text) = {
            let s = anims::lock();
            (s.entries.clone(), s.favs.clone(), s.extra, s.list_note.clone())
        };
        if !p.show_wheel_passive() {
            note("wheel_game_refused", "studio_open".into());
            return;
        }
        UI_OPEN.store(true, Relaxed);
        if let Ok(mut s) = STATUS.lock() {
            s.1 = None;
        }
        let pages = aw::pages(&entries, &favs, extra);
        note("wheel_game_enter", format!("pages={} entries={} favs={} extra={extra}", pages.len(), entries.len(), favs.len()));
        self.y.clear();
        self.shown = None;
        self.open = Some(Open { w: Wheel::open_game(now), by: Opener::Game, pages, entries, note: note_text });
    }

    /// Y held on a slice: its animation in or out of the favourites (saved at once, the Animations tab sees it).
    fn game_favourite(&mut self) {
        let Some(o) = self.open.as_mut() else { return };
        let Sel::Slice(s) = o.w.sel else { return };
        let Some(&e) = o.pages.get(o.w.page).and_then(|pg| pg.items.get(s)) else { return };
        let on = anims::ui_toggle_favourite(e);
        let name = o.entries.get(e).map_or(String::new(), |x| x.name.clone());
        note("wheel_fav", format!("name={name:?} favourite={on}"));
        let (favs, extra) = {
            let st = anims::lock();
            (st.favs.clone(), st.extra)
        };
        o.pages = aw::pages(&o.entries, &favs, extra);
        o.w.page = o.w.page.min(o.pages.len().saturating_sub(1));
        o.w.sel = Sel::Stop;
        self.shown = None;
    }
}

// ---------------------------------------------------------------- the title's wheel: shared with the input hooks

/// `anim_wheel_mode = game_wheel` and the wheel is on.
static GAME_ON: AtomicBool = AtomicBool::new(false);
/// HUD_QUICK_SELECT: 0 hidden, 1 shown, 2 unread (UI thread to the hooks).
static HUD_SHOWN: AtomicU8 = AtomicU8::new(2);
/// Not in a vehicle as last read (script thread): only then does our page follow Weapons.
static ALLOWED: AtomicBool = AtomicBool::new(true);
/// What the hooks hide from the title now (XInput bits), and until when the sticks and triggers.
static HIDE_BUTTONS: AtomicU32 = AtomicU32::new(0);
static HIDE_AXES_UNTIL: AtomicU64 = AtomicU64::new(0);
static OURS: AtomicBool = AtomicBool::new(false);

struct GameShared {
    t: aw::Tracker,
    merge: aw::PadMerge,
    events: Vec<GameEv>,
}

static GAME: Mutex<Option<GameShared>> = Mutex::new(None);

fn game_step(g: &mut GameShared, now: u64) {
    let b = g.merge.get(now);
    let shown = match HUD_SHOWN.load(Relaxed) {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    };
    let i = aw::GameIn { now, lb: b & aw::pad::LB != 0, rb: b & aw::pad::RB != 0, shown, allowed: ALLOWED.load(Relaxed) };
    if let Some(ev) = g.t.step(i) {
        if g.events.len() < 8 {
            g.events.push(ev);
        }
    }
    HIDE_BUTTONS.store(u32::from(g.t.hide_buttons()), Relaxed);
    HIDE_AXES_UNTIL.store(g.t.axes_until(), Relaxed);
    OURS.store(g.t.ours(), Relaxed);
}

/// Input hooks, on every pad read the title makes: source `src` (the SDL pad pointer, or 1 for XInput) read the
/// buttons in `mask` (XInput bits) as `bits`. Only LB and RB matter; nothing happens unless game_wheel is on.
pub fn game_pad_read(src: usize, mask: u16, bits: u16) {
    let m = mask & (aw::pad::LB | aw::pad::RB);
    if m == 0 || src == 0 || !GAME_ON.load(Relaxed) {
        return;
    }
    let now = hooks::now_ms();
    let Ok(mut g) = GAME.try_lock() else { return };
    let g = g.get_or_insert_with(|| GameShared { t: aw::Tracker::default(), merge: aw::PadMerge::default(), events: Vec::new() });
    let before = g.merge.get(now) & m;
    g.merge.set(src, m, bits, now);
    if g.merge.get(now) & m != before {
        game_step(g, now);
    }
}

/// XInput buttons the title must not see now.
pub fn game_hidden_buttons() -> u16 {
    if !GAME_ON.load(Relaxed) {
        return 0;
    }
    HIDE_BUTTONS.load(Relaxed) as u16
}

/// The sticks and triggers are hidden from the title now.
pub fn game_axes_hidden() -> bool {
    GAME_ON.load(Relaxed) && hooks::now_ms() < HIDE_AXES_UNTIL.load(Relaxed)
}

fn game_lb_held(now: u64) -> bool {
    GAME.lock().ok().and_then(|g| g.as_ref().map(|g| g.merge.get(now) & aw::pad::LB != 0)).unwrap_or(false)
}

fn game_ours() -> bool {
    OURS.load(Relaxed)
}

/// UI thread: steps the tracker with what the HUD says now (and stale pads), and takes its events.
fn game_refresh(now: u64) -> Vec<GameEv> {
    let Ok(mut g) = GAME.lock() else { return vec![] };
    let Some(g) = g.as_mut() else { return vec![] };
    game_step(g, now);
    std::mem::take(&mut g.events)
}

// HUD screen table (game 1.0.2.1; VODKA 0.5.5 crates/larp-hle/src/mouselook.rs `radial_wheel_active`, VISE
// docs/architecture/gta6-scarlett-ecs-reference.md s 8.3). Read with ReadProcessMemory (a bad address fails, never
// faults). UNVERIFIED by us in the title.
mod hud {
    pub const UI_FRONTEND_ACTIVE: usize = 0x0984_8c01;
    pub const USER_PAUSE: usize = 0x0abb_e2e0;
    pub const MENU_PAUSE: usize = 0x0abb_e2e1;
    pub const SYS_PAUSE: usize = 0x0744_6278;
    pub const UI_HUD_MGR: usize = 0x0999_abd8;
    pub const HUD_STD_STATE_VFN: usize = 0x04df_8430;
    pub const QUICK_SELECT: u32 = 0x2c79_0e9c;
}

/// The title's wheel (HUD_QUICK_SELECT) shows. None: the table or the component could not be read as expected (then
/// the pad alone tracks the tab); a pause or front end reads as hidden.
fn quick_select_shown() -> Option<bool> {
    use crate::mem;
    let base = crate::preview_copy::base();
    if base == 0 {
        return None;
    }
    let ptr_ok = |a: u64| a >= 0x1_0000 && (a >> 47) == 0 && (a & 3) == 0;
    for flag in [hud::UI_FRONTEND_ACTIVE, hud::USER_PAUSE, hud::MENU_PAUSE, hud::SYS_PAUSE] {
        if mem::u8(base + flag)? != 0 {
            return Some(false);
        }
    }
    let mgr = mem::u64(base + hud::UI_HUD_MGR).filter(|&a| ptr_ok(a))?;
    let entries = mem::u64(mgr as usize + 0x20).filter(|&a| ptr_ok(a))? as usize;
    let count = mem::u16(mgr as usize + 0x28).map(usize::from).filter(|c| (1..=4096).contains(c))?;
    let (mut lo, mut hi) = (0usize, count);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let entry = entries + mid * 16;
        let h = mem::u32(entry)?;
        if h < hud::QUICK_SELECT {
            lo = mid + 1;
        } else if h > hud::QUICK_SELECT {
            hi = mid;
        } else {
            let comp = mem::u64(entry + 8).filter(|&a| ptr_ok(a))? as usize;
            let vtbl = mem::u64(comp).filter(|&a| ptr_ok(a))? as usize;
            // not the standard HUD state: another layout than the RE'd one, unread
            if mem::u64(vtbl + 0x28)? != (base + hud::HUD_STD_STATE_VFN) as u64 {
                return None;
            }
            if mem::u8(comp + 0x3a)? != 2 || mem::u16(comp + 0x38)? != 0 {
                return Some(false);
            }
            let vis = mem::u32(comp + 0x34)?;
            return Some(vis & 2 != 0 || vis & 1 == 0);
        }
    }
    // not in the table: unread (never guessed hidden)
    None
}

// ---------------------------------------------------------------- script thread

struct St {
    m: Machine,
    want: Option<(Clip, String)>,
    /// The player the machine works on.
    h: Option<H>,
    next_check: u64,
    next_ui: u64,
    next_seen: u64,
    next_veh: u64,
}

fn read_bool(hash: u64, args: &[u64]) -> Option<bool> {
    crate::guard::guarded(|| invoke(hash, args)).ok().flatten().map(|r| r[0] & 1 == 1)
}

fn checks(me: H) -> aw::Checks {
    let h = handle_args(me);
    let b = |hash, args: &[u64]| read_bool(hash, args);
    let player = crate::guard::guarded(|| invoke(nat::GET_PLAYER_INDEX, &[])).ok().flatten().map(|r| r[0] as u32 as u64);
    aw::Checks {
        in_vehicle: b(nat::IS_PED_IN_ANY_VEHICLE, &[h[0], h[1], 0, 0, 0]),
        on_foot: b(nat::IS_PED_ON_FOOT, &h),
        cutscene: b(nat::IS_CUTSCENE_PLAYING, &[]),
        faded_out: b(nat::IS_SCREEN_FADED_OUT, &[]),
        switching: b(nat::IS_PLAYER_SWITCH_IN_PROGRESS, &[]),
        dead: b(nat::IS_ENTITY_DEAD, &h),
        ragdoll: b(nat::IS_PED_RAGDOLL, &h),
        falling: b(nat::IS_PED_FALLING, &h),
        in_air: b(nat::IS_ENTITY_IN_AIR, &h),
        in_water: b(nat::IS_ENTITY_IN_WATER, &h),
        swimming: b(nat::IS_PED_SWIMMING, &h),
        climbing: b(nat::IS_PED_CLIMBING, &h),
        jumping: b(nat::IS_PED_JUMPING, &h),
        // target: no ped (two zero cells)
        in_combat: b(nat::IS_PED_IN_COMBAT, &[h[0], h[1], 0, 0]),
        melee: b(nat::IS_PED_IN_MELEE_COMBAT, &h),
        shooting: b(nat::IS_PED_SHOOTING, &h),
        aiming: b(nat::IS_PED_AIMING, &h),
        free_aiming: player.and_then(|p| b(nat::IS_PLAYER_FREE_AIMING, &[p])),
        model_busy: crate::model_swap::busy(),
    }
}

fn speed(me: H) -> Option<f32> {
    crate::guard::guarded(|| invoke(nat::GET_ENTITY_SPEED, &handle_args(me))).ok().flatten().map(|r| f32::from_bits(r[0] as u32))
}

fn publish(st: &St) {
    PLAYING.store(st.want.is_some(), Relaxed);
    if let Ok(mut s) = STATUS.lock() {
        s.0 = st.want.as_ref().map(|w| w.1.clone());
    }
}

/// Script thread (VISE tick).
pub fn tick() {
    if !ON.load(Relaxed) {
        return;
    }
    let Ok(mut st) = ST.try_lock() else { return };
    let st = &mut *st;
    let now = now_ms();
    let me = player();
    if me != st.h {
        // the player changed (model change) or is gone: the old ped is not touched, only the dictionaries go
        if st.m.phase != Phase::Idle || !st.m.held().is_empty() {
            st.m.release(false, &mut Game { h: st.h.unwrap_or((0, 0)), wheel: true });
            note("anim_wheel_released", format!("player_changed={}", me.is_some()));
        }
        st.want = None;
        st.h = me;
    }
    let req = REQ.lock().ok().and_then(|mut q| q.take());
    let Some(me) = me else {
        publish(st);
        return;
    };
    if GAME_ON.load(Relaxed) && now >= st.next_veh {
        // a vehicle tab follows Weapons in a vehicle: our page only on foot (unread: allowed)
        st.next_veh = now + CHECK_EVERY_MS;
        let h = handle_args(me);
        ALLOWED.store(read_bool(nat::IS_PED_IN_ANY_VEHICLE, &[h[0], h[1], 0, 0, 0]) != Some(true), Relaxed);
    }
    match req {
        Some(Req::Play(c, name)) => match aw::refusal(&checks(me)) {
            Some(why) => {
                note("anim_wheel_refused", format!("name={name:?} why={why}"));
                if let Ok(mut s) = STATUS.lock() {
                    s.1 = Some(why);
                }
            }
            None => {
                note("anim_wheel_play", format!("name={name:?} dict={:#010x} clip={:#010x} looped={}", c.dict, c.clip, c.looped));
                st.want = Some((c, name));
                st.next_check = now + CHECK_EVERY_MS;
                st.next_seen = now + anims::CHECK_LIMIT_MS;
            }
        },
        Some(Req::Stop(by)) => {
            if let Some((_, name)) = st.want.take() {
                note("anim_wheel_stop", format!("name={name:?} by={by}"));
            }
        }
        None => {}
    }
    let ui = UI_OPEN.load(Relaxed);
    if (st.want.is_some() && now >= st.next_check) || (ui && now >= st.next_ui) {
        st.next_check = now + CHECK_EVERY_MS;
        st.next_ui = now + CHECK_EVERY_MS;
        let c = checks(me);
        if let Ok(mut s) = STATUS.lock() {
            s.1 = aw::refusal(&c);
        }
        if st.want.is_some() {
            if let Some(why) = aw::stop_reason(&c, speed(me)) {
                if let Some((_, name)) = st.want.take() {
                    note("anim_wheel_stop", format!("name={name:?} by={why}"));
                }
            }
        }
    }
    if let Phase::Playing { c, confirmed: true, .. } = st.m.phase {
        if st.want.is_some() && now >= st.next_seen {
            st.next_seen = now + SEEN_EVERY_MS;
            if (Game { h: me, wheel: true }).is_playing(&c) == Some(false) {
                if let Some((_, name)) = st.want.take() {
                    note("anim_wheel_stop", format!("name={name:?} by=ended_by_game"));
                }
            }
        }
    }
    let want = st.want.as_ref().map(|w| w.0);
    st.m.tick(want, now, &mut Game { h: me, wheel: true });
    if let Phase::Failed { .. } = st.m.phase {
        if st.want.take().is_some() {
            // logged by the machine (anim_wheel_failed); the next tick lets go of the dictionary
            st.next_check = now;
        }
    }
    publish(st);
}
