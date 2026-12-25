//! The parlor copy, DLL side (owner 12-11, option A: "Use Mandy as the separate tattoo-display model"; addition: "the
//! Mandy model with her bikini outfit"). Pure logic and its tests: `parlor_logic` (probe-pure).
//!
//! Threads:
//! - script thread (`preview_copy`): spawns, parks, reuses and deletes the cs_mandy copy beside the preview copy, shows
//!   it while the takeover dresses it, measures the height once; `outfits` reads Mandy's model looks (`wants_looks`,
//!   `set_looks`).
//! - game frame thread (`probe_live::takeover_frame` -> `frame`): her worn list made clean (`own_base`), her bikini look
//!   chosen, the fit of Lucia's tattoo items on her body checked (`FitSweep`, then `plan`, a log line and a report
//!   file beside the DLL), and the stand-in chosen for each takeover tick (`choose`).
//! - UI thread (`card_capture`, `overlay`): the catalog's tattoos (`set_catalog`), whether the tattoo block waits
//!   (`pending_capture`), the plan for the capture queue (`plan_snapshot`).
//! Every game read here is a memory read through `ProcMem` (a failed read, never a fault); the fit lookups go through
//! the takeover's guarded lookup call. Log lines are `parlor_*`.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::*};
use std::sync::{Arc, Mutex, OnceLock};

use cac_core::Catalog;

use crate::live::ProcMem;
use crate::parlor_logic::{self as pl, FitSweep, ParlorModel, PieceKind, Plan, Swim};
use crate::probe_logic::{self as prl, FitAnswer, Mem, ParlorStand, Takeover};

/// `parlor_model = mandy` (default) or `lucia`.
pub static MANDY: AtomicBool = AtomicBool::new(true);
/// The parlor copy cannot be used this session (why: `WHY`): tattoos are shown on the clean Lucia copy.
pub static FAILED: AtomicBool = AtomicBool::new(false);
static WHY: Mutex<String> = Mutex::new(String::new());
/// The takeover dresses the parlor copy now (frame thread; read by `preview_copy` for the camera, the dressing script
/// and who is shown).
pub static IN_USE: AtomicBool = AtomicBool::new(false);
/// The capture's current group is shown on Lucia (`card_capture_logic::LUCIA_BIT` in its view code; UI thread).
pub static CAPTURE_ON_LUCIA: AtomicBool = AtomicBool::new(false);
/// The card capture still has tattoo cards to take for Lucia (UI thread, `card_capture`): only then is the parlor
/// copy made (owner 12-11 run 37: Mandy for tattoo card captures only, never for live browsing).
pub static CAPTURE_WANTS: AtomicBool = AtomicBool::new(false);
/// Bumped when the plan is decided (the capture queue retags its tattoo jobs).
pub static PLAN_VERSION: AtomicU32 = AtomicU32::new(0);

/// The catalog (names, categories, tattoo places), from the UI thread at start.
static CATALOG: OnceLock<Arc<Catalog>> = OnceLock::new();
/// The catalog's tattoo items, sorted.
static TATTOOS: OnceLock<Vec<u32>> = OnceLock::new();

/// Report file beside the DLL (the live run copies it into findings/DG-mandy-parlor.md).
pub const REPORT: &str = "villain-wear-parlor-fit.md";

#[derive(Default)]
struct State {
    /// Mandy's looks as read by `outfits` (index, pairs), or why not.
    looks: Option<Result<Vec<(u16, Vec<(u32, u32)>)>, String>>,
    /// Reads of her looks that listed no pieces (model not in yet), and when the last one came.
    look_tries: u8,
    look_at: Option<std::time::Instant>,
    /// The bikini look once decided (None inside: no bikini look, the plain underwear).
    swim: Option<Option<Swim>>,
    /// (ped, entity, the stand) of the parlor copy the clean look was made for.
    stand: Option<(usize, u32, ParlorStand)>,
    sweep: Option<FitSweep>,
    plan: Option<Plan>,
    refused: HashSet<u32>,
    height: Option<(f32, f32)>,
    lucia_mtype: Option<u8>,
    last_choice: Option<Result<(), &'static str>>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// Her own kept pieces of the current stand (`OwnBase::body`), for the dressing script's check (`protected`).
static OWN_BODY: Mutex<(usize, Vec<u32>)> = Mutex::new((0, Vec::new()));

/// Script thread (coll_dress), a look built for the parlor copy `ped`: her own head / body pieces the title refused in
/// it (None = none, or not known now). Such a look is not applied (run 37: her head went invisible).
pub fn protected(ped: usize, refused: &[u32]) -> Option<Vec<u32>> {
    let g = OWN_BODY.try_lock().ok()?;
    if g.0 != ped {
        return None;
    }
    pl::protected_refused(refused, &g.1)
}

fn emit(ev: &str, kv: &[(&str, String)]) {
    crate::probe_live::emit_ext(ev, kv);
}

/// Other threads: never wait for the frame thread (None = busy now).
fn with<R>(f: impl FnOnce(&mut State) -> R) -> Option<R> {
    let mut g = STATE.try_lock().ok()?;
    Some(f(g.get_or_insert_with(State::default)))
}

/// The frame thread: non-blocking `try_lock` so a busy lock never stalls the frame thread.
fn with_wait<R>(f: impl FnOnce(&mut State) -> R) -> Option<R> {
    let mut g = STATE.try_lock().ok()?;
    Some(f(g.get_or_insert_with(State::default)))
}

/// Main thread at load (lib.rs): `parlor_model = mandy|lucia`.
pub fn configure(cfg_text: &str) {
    let (m, w) = pl::parse_model(cfg_text);
    if let Some(w) = w {
        crate::log(&format!("parlor: {w}"));
    }
    MANDY.store(m == ParlorModel::Mandy, Relaxed);
    crate::log(&format!("parlor: tattoos shown on {}", if m == ParlorModel::Mandy { "a separate Mandy (cs_mandy) copy" } else { "the clean Lucia copy" }));
}

/// UI thread, once: the catalog's tattoo items and places.
pub fn set_catalog(catalog: &Arc<Catalog>) {
    let _ = CATALOG.set(catalog.clone());
    let mut t: Vec<u32> = catalog.iter_ids().filter(|id| catalog.get(*id).is_some_and(|it| prl::is_tattoo_category(&it.category))).collect();
    t.sort_unstable();
    let _ = TATTOOS.set(t);
}

/// A catalog tattoo item.
pub fn is_tattoo(item: u32) -> bool {
    TATTOOS.get().is_some_and(|t| t.binary_search(&item).is_ok())
}

/// A tattoo's place word ("tattoochestlt"), for the bikini piece and hair-up rule over it.
pub fn place_word(item: u32) -> Option<&'static str> {
    let cat = CATALOG.get()?;
    let p = cat.tattoo_place(item)?;
    let places = &cac_core::tattoo_places::PLACES;
    places
        .binary_search_by_key(&p, |x| x.0)
        .ok()
        .map(|i| places[i].2)
        .or_else(|| crate::card_capture_logic::unnamed_tattoo_place(p, cat.get(item).map_or("", |it| it.category.as_str())))
}

fn cat_of(item: u32) -> Option<String> {
    CATALOG.get()?.get(item).map(|it| it.category.clone())
}

fn name_of(item: u32) -> (String, String) {
    CATALOG.get().and_then(|c| c.get(item)).map_or(("(not in the catalog)".into(), "-".into()), |it| (it.display(), it.category.clone()))
}

/// The edited copy is Lucia (the played lead or the other lead) and stands.
pub fn lucia_target() -> bool {
    let preview = crate::target::status();
    preview.model == crate::target_logic::LUCIA_MODEL && preview.copy != 0
}

/// The parlor copy is given up for this session; tattoos go on the clean Lucia copy and the report says why.
pub fn fail(why: &str) {
    if FAILED.swap(true, AcqRel) {
        return;
    }
    if let Ok(mut w) = WHY.lock() {
        *w = why.to_string();
    }
    IN_USE.store(false, Release);
    emit("parlor_failed", &[("why", prl::clean(why))]);
    crate::log(&format!("parlor: the Mandy copy is not used this session ({why}); tattoos are shown on the clean Lucia copy"));
    let text = format!("# Mandy parlor: not used this session\n\n- why: {why}\n- every tattoo card is taken on the clean Lucia copy (own tattoos off, up-do, underwear)\n");
    write_report(text);
}

fn write_report(text: String) {
    // no file I/O on a title thread
    let _ = std::thread::Builder::new().name("vw-parlor-report".into()).spawn(move || {
        let ok = crate::write_beside_atomic(REPORT, &text);
        crate::log(&format!("parlor: report {REPORT} written: {ok}"));
    });
}

/// Script thread (preview_copy): both size factors as read live, once per parlor copy.
pub fn set_height(mandy: f32, lucia: f32) {
    let _ = with_wait(|s| s.height = Some((mandy, lucia)));
}

/// Script thread (outfits): Mandy's looks are wanted (the parlor is on for Lucia and they were not read yet).
/// Not before the parlor copy stands (her model in: run 37 read all 9 looks empty before it was loaded); an empty read
/// is tried again 2 s later, `LOOK_TRIES` reads at most.
pub fn wants_looks() -> bool {
    MANDY.load(Relaxed)
        && !FAILED.load(Relaxed)
        && lucia_target()
        && crate::target::status().parlor != 0
        && with(|s| s.looks.is_none() && s.look_at.is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(2))).unwrap_or(false)
}

/// Script thread (outfits): Mandy's looks, read (index, pairs), or why not.
pub fn set_looks(r: Result<Vec<(u16, Vec<(u32, u32)>)>, String>) {
    if let Ok(l) = &r {
        if !pl::looks_usable(l) {
            let tries = with_wait(|s| {
                s.look_tries = s.look_tries.saturating_add(1);
                s.look_at = Some(std::time::Instant::now());
                s.look_tries
            })
            .unwrap_or(pl::LOOK_TRIES);
            emit("parlor_looks_empty", &[("looks", l.len().to_string()), ("try", tries.to_string()), ("of", pl::LOOK_TRIES.to_string())]);
            if tries < pl::LOOK_TRIES {
                return;
            }
        }
    }
    match &r {
        Ok(l) => emit("parlor_looks", &[("looks", l.len().to_string())]),
        Err(e) => emit("parlor_looks", &[("looks", "-".into()), ("why", prl::clean(e))]),
    }
    let _ = with_wait(|s| s.looks = Some(r));
}

/// UI thread: the capture's tattoo block waits (Mandy wanted for Lucia, not decided yet).
pub fn pending_capture() -> bool {
    let checked = with(|s| s.plan.is_some()).unwrap_or(false);
    pl::pending(MANDY.load(Relaxed), lucia_target(), FAILED.load(Relaxed), checked)
}

/// UI thread: (version, plan) for the capture queue; no plan while pending, `AllLucia` once the copy failed.
pub fn plan_snapshot() -> (u32, Option<Plan>) {
    let v = PLAN_VERSION.load(Acquire);
    if FAILED.load(Relaxed) {
        let why = WHY.lock().map(|w| w.clone()).unwrap_or_default();
        return (v, Some(Plan::AllLucia { why }));
    }
    (v, with(|s| s.plan.clone()).flatten())
}

/// Frame thread, each takeover tick: makes the parlor copy's stand once, runs the fit check on scene ticks, hands the
/// stand to the takeover and chooses the stand-in. Returns the parlor copy's CPed* when the takeover dresses it now.
pub fn frame(base: usize, parlor_ped: usize, lucia_mtype: Option<u8>, t: &mut Takeover, scene_tick: bool, fit: &mut dyn FnMut(u8, u32) -> FitAnswer) -> Option<usize> {
    if let Some(why) = t.parlor_refused() {
        fail(&format!("the takeover refused it: {why}"));
    }
    let mandy = MANDY.load(Relaxed);
    let failed = FAILED.load(Relaxed);
    let chosen = with_wait(|s| {
        if s.lucia_mtype.is_none() {
            s.lucia_mtype = lucia_mtype;
        }
        let ready = parlor_ped != 0 && !failed && prepare(s, base, parlor_ped, t, scene_tick, fit);
        if !ready {
            t.set_parlor(None);
        }
        let pick = crate::fitting::picked();
        let c = pl::Choose {
            mandy,
            lucia_target: lucia_target(),
            parlor_on: prl::parlor_on(),
            ready,
            failed: FAILED.load(Relaxed),
            checked: s.plan.is_some(),
            all_lucia: matches!(s.plan, Some(Plan::AllLucia { .. })),
            capture: prl::PARLOR_CAPTURE.load(Relaxed),
            capture_on_lucia: CAPTURE_ON_LUCIA.load(Relaxed),
            pick_refused: pick.is_some_and(|i| s.refused.contains(&i)),
            book: t.parlor_book_ready(),
        };
        let r = pl::choose(&c);
        if s.last_choice != Some(r) {
            s.last_choice = Some(r);
            emit("parlor_choice", &[("on", if r.is_ok() { "mandy" } else { "lucia" }.into()), ("why", r.err().unwrap_or("-").into())]);
        }
        r.is_ok().then_some(parlor_ped)
    })
    .flatten();
    IN_USE.store(chosen.is_some(), Release);
    chosen
}

/// The stand (once per copy), the bikini look and the fit check. True = the parlor copy may stand in.
fn prepare(s: &mut State, base: usize, ped: usize, t: &mut Takeover, scene_tick: bool, fit: &mut dyn FnMut(u8, u32) -> FitAnswer) -> bool {
    let r = prl::read_ped(&ProcMem, base, ped);
    let (Some(ent), Some(mtype)) = (r.ent, r.mtype) else { return false };
    if r.model_key != Some(pl::MANDY_MODEL) {
        return false;
    }
    // her worn list as spawned carries each piece's slot (item, slot); read once per copy, not per piece
    let worn_pairs: Vec<(u32, u32)> = if s.swim.is_none() && s.looks.is_some() {
        r.meta.and_then(|m| prl::read_worn(&ProcMem, m).ok()).map(|(w, _)| w.iter().map(|w| (w.item, w.cat)).collect()).unwrap_or_default()
    } else {
        Vec::new()
    };
    crate::people_slots::observe(&worn_pairs);
    let mut kind = |item: u32| -> PieceKind {
        if pl::MANDY_BIKINI.contains(&item) {
            return PieceKind::One;
        }
        let it = CATALOG.get().and_then(|c| c.get(item));
        let table = match prl::metaped_lookup(&ProcMem, base, mtype, item) {
            Ok(prl::Lookup::Found(rec)) if ProcMem.u32(rec + prl::DEF_ITEM) == Some(item) => ProcMem.u32(rec + prl::DEF_CAT),
            _ => None,
        };
        // not in Lucia's tables (12-13: none of Mandy's pieces are): her worn list's slot, else one seen worn this session
        let slot = pl::piece_slot(table, item, &worn_pairs, crate::people_slots::learned_slot);
        pl::classify(it.map(|i| i.category.as_str()), it.map(|i| i.name.as_str()), slot)
    };
    // her bikini look: decided once her looks are read (none usable: her look as spawned when it is swimwear, else the
    // plain underwear, reported)
    if s.swim.is_none() {
        match s.looks.as_ref() {
            None => return false,
            Some(Err(why)) => {
                emit("parlor_bikini_none", &[("why", prl::clean(&format!("looks not read: {why}")))]);
                s.swim = Some(None);
            }
            Some(Ok(looks)) => {
                for (index, pairs) in looks {
                    let kinds: Vec<String> = pairs.iter().map(|(i, _)| format!("{i:08x}:{:?}", kind(*i)).replace(' ', "")).collect();
                    emit("parlor_look", &[("index", index.to_string()), ("pieces", kinds.join(","))]);
                }
                let swim = pl::pick_bikini(looks, &mut kind);
                match &swim {
                    Some(sw) => emit(
                        "parlor_bikini",
                        &[
                            ("index", sw.index.to_string()),
                            ("top", prl::item_list(&sw.top.iter().map(|p| p.0).collect::<Vec<_>>())),
                            ("bottom", prl::item_list(&sw.bottom.iter().map(|p| p.0).collect::<Vec<_>>())),
                            ("one", prl::item_list(&sw.one.iter().map(|p| p.0).collect::<Vec<_>>())),
                            ("hair", sw.hair.map_or("-".into(), |h| format!("{:08x}{}", h.0, if h.2 { ":tied_kept" } else { ":loose_updo" }))),
                        ],
                    ),
                    None => emit("parlor_bikini_none", &[("why", "no look with swimwear and nothing over it".into())]),
                }
                s.swim = Some(swim);
            }
        }
        // no model look with her bikini: her look as spawned, when that is swimwear
        if s.swim.as_ref().is_some_and(|w| w.is_none()) {
            let worn = worn_pairs.clone();
            let sw = pl::spawned_bikini(&worn, &mut kind);
            emit(
                "parlor_bikini_spawned",
                &[
                    ("worn", worn.len().to_string()),
                    ("pieces", worn.iter().map(|(i, c)| format!("{i:08x}:{c:08x}:{:?}", kind(*i))).collect::<Vec<_>>().join(",")),
                    ("bikini", if sw.is_some() { "her_spawned_look" } else { "none;_parlor_bra_and_briefs" }.into()),
                ],
            );
            s.swim = Some(sw);
        }
    }
    // her clean look, once per copy, from her worn list as she stands before any parlor look (a parked copy keeps it)
    if s.stand.as_ref().is_none_or(|(p, e, _)| (*p, *e) != (ped, ent)) {
        let Some(slots) = r.meta.and_then(|m| prl::read_worn(&ProcMem, m).ok()).map(|(w, _)| w) else { return false };
        let pairs: Vec<(u32, u32)> = slots.iter().map(|w| (w.item, w.cat)).collect();
        let swim = s.swim.clone().flatten();
        let o = pl::own_base(&pairs, swim.as_ref(), &mut cat_of);
        if let Ok(mut g) = OWN_BODY.try_lock() {
            *g = (ped, o.body.clone());
        }
        let unknown: Vec<String> = o.unknown.iter().take(16).map(|(i, c)| format!("{i:08x}:{c:08x}")).collect();
        emit(
            "parlor_own",
            &[
                ("worn", pairs.len().to_string()),
                ("keep", o.keep.len().to_string()),
                ("own_tattoos", prl::item_list(&o.tattoos)),
                ("clothes", prl::item_list(&o.clothes)),
                ("body", o.body.len().to_string()),
                ("unknown_kept", if unknown.is_empty() { "-".into() } else { unknown.join(",") }),
                ("bikini", swim.as_ref().map_or("none".into(), |sw| sw.index.to_string())),
            ],
        );
        let stand = ParlorStand {
            ped,
            ent,
            base: o.keep,
            own_tattoos: o.tattoos,
            vars: swim.as_ref().map(|sw| sw.vars()).unwrap_or_default(),
            top: swim.as_ref().map(|sw| sw.top.iter().map(|p| p.0).collect()).unwrap_or_default(),
            bottom: swim.as_ref().map(|sw| sw.bottom.iter().map(|p| p.0).collect()).unwrap_or_default(),
            one: swim.as_ref().map(|sw| sw.one.iter().map(|p| p.0).collect()).unwrap_or_default(),
        };
        s.stand = Some((ped, ent, stand));
    }
    // the fit of Lucia's tattoo items on Mandy's body: a slice per scene tick, then the plan (once per session)
    if s.plan.is_none() {
        let sw = s.sweep.get_or_insert_with(|| {
            let items = TATTOOS.get().cloned().unwrap_or_default();
            emit("parlor_fit_start", &[("items", items.len().to_string()), ("mtype", mtype.to_string())]);
            FitSweep::new(items, mtype)
        });
        let mut faulted = false;
        if scene_tick && !sw.done() && sw.step(pl::SWEEP_PER_TICK, fit).is_err() {
            faulted = true;
        }
        if sw.done() || faulted {
            let p = pl::plan(sw, faulted);
            let mut kv = pl::summary(sw, &p);
            kv.push(("lucia_mtype", s.lucia_mtype.map_or("-".into(), |m| m.to_string())));
            emit("parlor_fit", &kv);
            crate::log(&format!("parlor: fit of {} tattoo items on Mandy: fit {}, refused {}, no answer {}; {}", sw.items.len(), sw.fits.len(), sw.refused.len(), sw.unknown.len(), match &p {
                Plan::Mandy { refused } if refused.is_empty() => "all on Mandy".to_string(),
                Plan::Mandy { refused } => format!("{} refused items on the clean Lucia copy", refused.len()),
                Plan::AllLucia { why } => format!("the whole block on the clean Lucia copy ({why})"),
            }));
            let mut text = pl::report(sw, &p, s.lucia_mtype, s.height, &name_of);
            match s.swim.as_ref() {
                Some(Some(b)) => text.push_str(&format!("- bikini look: index {} (top {}, bottom {}, one-piece {}, hair {})\n", b.index, b.top.len(), b.bottom.len(), b.one.len(), b.hair.map_or("none".into(), |h| if h.2 { "hers, tied up".into() } else { "loose: the up-do".to_string() }))),
                _ => text.push_str("- bikini look: NONE found; the parlor bra and briefs are used\n"),
            }
            write_report(text);
            if let Plan::Mandy { refused } = &p {
                s.refused = refused.iter().copied().collect();
            }
            s.plan = Some(p);
            PLAN_VERSION.fetch_add(1, AcqRel);
        }
    }
    if let Some((_, _, st)) = s.stand.as_ref() {
        t.set_parlor(Some(st.clone()));
    }
    true
}
