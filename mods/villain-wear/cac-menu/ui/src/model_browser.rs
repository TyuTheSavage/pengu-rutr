//! The model browser (UI-SPEC 9, 10): both protagonists and any catalogued model candidate, each with a visible
//! verdict (Works / Likely / Experimental / Blocked) and its one-sentence reason, the mechanism selector, the
//! experimental toggle, Apply, Switch back, and the three separate appearance states (Committed, Displayed, Actual).
//!
//! It is a widget over plain data, like `studio_panel`: it holds no world handle and NEVER calls the world. Every
//! click or key that means something pushes a `BrowserAction` onto a queue the host drains and decides on. Facts come
//! from `cac_core::model_facts` (local static data only), so an unmeasured model is Experimental at best, never
//! Works or Likely; Works is only the PROVEN row. Vehicles are never selectable (an optional Blocked group lists
//! them). Wired into `App` (`App::set_model_browser_open`, entry on the Character screen; UI-SPEC 9, 10): `App` drains
//! this queue, applies the Experimental confirm and hands the rest to the host; it never calls the world.

use std::collections::{HashMap, VecDeque};

use cac_core::model_facts::{derive, DerivedFacts, ModelClass};
use cac_core::models::{Level, Mechanism, ModelCatalog, Protagonist, Verdict, JASON_KEY, LUCIA_KEY};

use crate::app::Key;
use crate::canvas::{Color, Rect};
use crate::gfx::{Align, Gfx};
use crate::nav::Spots;
use crate::text::Weight;
use crate::theme::*;

/// What the browser asks the host to do. Nothing happens until the host acts on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BrowserAction {
    Select(u64),
    SetMechanism(Mechanism),
    /// Apply the selected model by the chosen mechanism (only ever queued when the verdict allows it).
    Apply { key: u64, mechanism: Mechanism, protagonist: Protagonist },
    /// Restore the current protagonist's own model and the look from before the first change.
    SwitchBack,
    Close,
}

/// A host operation the browser asked for that has no answer yet. While one is in flight its button is disabled, so a
/// double click (even across the host's drain of the queue) queues ONE action. The host answers with
/// `App::set_action_result`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PendingOp {
    Apply,
    SwitchBack,
}

/// Keyboard and pad. `Next` / `Prev` jump between controls (pad shoulders), skipping through the list in one step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BrowserKey {
    Up,
    Down,
    Left,
    Right,
    PageUp,
    PageDown,
    Next,
    Prev,
    Accept,
    Back,
    /// Star / unstar the model under the cursor (Y on the pad).
    Favourite,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KindFilter {
    All,
    Story,
    Ambient,
    Animal,
    Other,
    /// The "Any person" list (cac_core::people, ported from Modmee): adults of the title's people list.
    People,
    /// Models the owner starred (owner 12-12; kept in villain-wear-model-favourites.txt by the host).
    Favourites,
}

impl KindFilter {
    pub const ALL: [KindFilter; 7] = [KindFilter::All, KindFilter::Story, KindFilter::Ambient, KindFilter::Animal, KindFilter::Other, KindFilter::People, KindFilter::Favourites];
    pub fn label(self) -> &'static str {
        match self {
            KindFilter::All => "All",
            KindFilter::Story => "Story",
            KindFilter::Ambient => "Ambient",
            KindFilter::Animal => "Animals",
            KindFilter::Other => "Other",
            KindFilter::People => "Any person",
            KindFilter::Favourites => "Favourites",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LevelFilter {
    All,
    Only(Level),
}

impl LevelFilter {
    pub const ALL: [LevelFilter; 5] =
        [LevelFilter::All, LevelFilter::Only(Level::Works), LevelFilter::Only(Level::Likely), LevelFilter::Only(Level::Experimental), LevelFilter::Only(Level::Blocked)];
    pub fn label(self) -> &'static str {
        match self {
            LevelFilter::All => "Any verdict",
            LevelFilter::Only(l) => level_label(l),
        }
    }
}

pub fn level_label(l: Level) -> &'static str {
    match l {
        Level::Works => "Works",
        Level::Likely => "Likely",
        Level::Experimental => "Experimental",
        Level::Blocked => "Blocked",
    }
}

pub fn level_colour(l: Level) -> Color {
    match l {
        Level::Works => SUCCESS,
        Level::Likely => CHAMPAGNE,
        Level::Experimental => WARNING,
        Level::Blocked => DANGER,
    }
}

pub fn mechanism_label(m: Mechanism) -> &'static str {
    match m {
        Mechanism::AppearanceReplacement => "Appearance replacement",
        Mechanism::EntitySwap => "Become this model",
    }
}

/// A focusable control, in keyboard order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Search,
    Kind(KindFilter),
    Level(LevelFilter),
    ShowUnnamed,
    ShowVehicles,
    /// The list; the cursor row is `ModelBrowser::cursor`.
    Row,
    SwitchBack,
    Mechanism(Mechanism),
    Apply,
    Entry(usize),
    Star(usize),
}

/// One of the three appearance states, as the host describes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AppearanceLine {
    /// `None` = the protagonist's own (original) model.
    pub model: Option<u64>,
    pub pieces: usize,
}

/// The three SEPARATE appearance states. The host fills each from its own source; the browser never copies one into
/// another. `actual` is `None` until something was read back from the title.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AppearanceStateView {
    /// Saved (committed) look.
    pub committed: Option<AppearanceLine>,
    /// The preview on screen (displayed).
    pub displayed: Option<AppearanceLine>,
    /// Read back from the title.
    pub actual: Option<AppearanceLine>,
}

/// What the host tells the browser each frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelBrowserView {
    /// Who is played, as READ (never guessed).
    pub protagonist: Protagonist,
    pub state: AppearanceStateView,
}

impl Default for ModelBrowserView {
    fn default() -> Self {
        ModelBrowserView { protagonist: Protagonist::Unknown, state: AppearanceStateView::default() }
    }
}

pub const NOT_READ_BACK: &str = "not read back";
pub const NOTHING_SAVED: &str = "nothing saved";
pub const NO_PREVIEW: &str = "no preview";

#[derive(Clone, Debug)]
pub struct BrowserEntry {
    pub key: u64,
    pub name: String,
    pub category: String,
    pub named: bool,
    pub facts: DerivedFacts,
    /// Lowercased "shown model category", the same haystack as `ModelCatalog::search`.
    hay: String,
}

impl BrowserEntry {
    pub fn class(&self) -> ModelClass {
        self.facts.class_or_other()
    }
    /// Vehicles are listed (optionally) but can never be selected.
    pub fn selectable(&self) -> bool {
        self.class() != ModelClass::Vehicle
    }
}

/// Apply gating on a verdict alone: Works and Likely always; Experimental only with the toggle; Blocked never.
/// The error is the plain sentence shown beside the disabled button.
pub fn gate_reason(v: Verdict, experimental: bool) -> Result<(), &'static str> {
    if v.allows_apply(experimental) {
        Ok(())
    } else if v.level == Level::Experimental {
        Err("Experimental: turn on \"Allow experimental\" to apply this.")
    } else {
        Err(v.reason)
    }
}

const PADI: f32 = 16.0;
const GAP: f32 = 10.0;
const FIELD_H: f32 = 52.0;
const CHIP_H: f32 = 40.0;
pub const ROW_H: f32 = 64.0;
const STRIP_H: f32 = 112.0;
const BTN_H: f32 = 56.0;
const MECH_H: f32 = 48.0;
const STATE_ROW_H: f32 = 56.0;
const CHIP_FONT: f32 = 18.0;
pub const WIDE_MIN: f32 = 1000.0;
pub const WIDE_MIN_H: f32 = 720.0;
const QUERY_MAX: usize = 48;
const QUEUE_MAX: usize = 64;

#[derive(Clone, Debug, Default)]
pub struct BrowserLayout {
    pub area: Rect,
    pub wide: bool,
    pub search: Rect,
    pub kinds: Vec<(KindFilter, Rect)>,
    pub levels: Vec<(LevelFilter, Rect)>,
    pub show_unnamed: Rect,
    pub show_vehicles: Rect,
    pub list: Rect,
    /// Visible rows: (index into the filtered list, rect). Rows may be partly outside `list` (clipped when drawn).
    pub rows: Vec<(usize, Rect)>,
    pub strip: Rect,
    pub title: Rect,
    pub switch_back: Rect,
    pub card: Rect,
    pub mech_label: Rect,
    pub mechs: Vec<(Mechanism, Rect)>,
    pub apply: Rect,
    pub apply_note: Rect,
    pub state_header: Rect,
    pub state_rows: [Rect; 3],
    pub state_note: Rect,
    pub content_h: f32,
    pub max_list_scroll: f32,
}

impl BrowserLayout {
    pub fn spots(&self, cursor: usize) -> Spots<Target> {
        let mut s = Spots::default();
        for &(i, r) in &self.rows {
            s.push(Target::Star(i), star_rect(r).intersect(&self.list));
            s.push(Target::Entry(i), r.intersect(&self.list));
        }
        s.push(Target::Search, self.search);
        s.0.extend(self.kinds.iter().map(|&(k, r)| (Target::Kind(k), r)));
        s.0.extend(self.levels.iter().map(|&(k, r)| (Target::Level(k), r)));
        s.push(Target::ShowUnnamed, self.show_unnamed);
        s.push(Target::ShowVehicles, self.show_vehicles);
        s.push(Target::Row, self.rows.iter().find(|(i, _)| *i == cursor).map_or(self.list, |(_, r)| *r));
        s.push(Target::SwitchBack, self.switch_back);
        s.0.extend(self.mechs.iter().map(|&(m, r)| (Target::Mechanism(m), r)));
        s.push(Target::Apply, self.apply);
        s
    }

    /// Every control rect (not the list rows), for overlap and containment checks.
    pub fn controls(&self) -> Vec<Rect> {
        let mut v = vec![self.search, self.show_unnamed, self.show_vehicles, self.list, self.strip, self.switch_back, self.card, self.apply];
        v.extend(self.kinds.iter().map(|c| c.1));
        v.extend(self.levels.iter().map(|c| c.1));
        v.extend(self.mechs.iter().map(|c| c.1));
        v
    }
}

fn tw(g: Option<&Gfx<'_>>, s: &str, size: f32, w: Weight) -> f32 {
    g.map_or_else(|| s.chars().count() as f32 * size * 0.6, |g| g.text_w(s, size, w))
}

fn nlines(g: Option<&Gfx<'_>>, s: &str, w: f32, size: f32, max: usize) -> usize {
    g.map_or_else(|| ((s.chars().count() as f32 * size * 0.6 / w.max(1.0)).ceil() as usize).clamp(1, max), |g| g.wrapped_lines(s, w.max(1.0), size, Weight::Regular, max)).max(1)
}

/// Left-to-right flow with wrapping; returns the rects and the bottom y.
fn flow(ws: &[f32], x: f32, y: f32, w: f32, h: f32, gap: f32) -> (Vec<Rect>, f32) {
    let (mut cx, mut cy) = (x, y);
    let mut out = Vec::with_capacity(ws.len());
    for &wd in ws {
        let wd = wd.min(w).max(1.0);
        if cx > x && cx + wd > x + w {
            cx = x;
            cy += h + gap;
        }
        out.push(Rect::new(cx, cy, wd, h));
        cx += wd + gap;
    }
    (out, if ws.is_empty() { y } else { cy + h })
}

/// The widget state.
pub struct ModelBrowser {
    /// See `set_random_pool`.
    random_pool: Vec<u64>,
    /// The last character Random character took: not taken again straight away (a repeat looks like a dead press).
    last_random: Option<u64>,
    entries: Vec<BrowserEntry>,
    by_key: HashMap<u64, usize>,
    view: ModelBrowserView,
    kind: KindFilter,
    level: LevelFilter,
    show_unnamed: bool,
    favs: std::collections::BTreeSet<u64>,
    favs_dirty: bool,
    show_vehicles: bool,
    query: String,
    /// The query's words, lowercased once per `set_query` (the filter runs for every entry on every keystroke).
    words: Vec<String>,
    mechanism: Mechanism,
    selected: Option<u64>,
    /// Entry indexes passing the filters, in list order.
    visible: Vec<usize>,
    focus: Target,
    cursor: usize,
    pub list_scroll: f32,
    pub page_scroll: f32,
    /// Scroll the focused control into view on the next draw (set by keys; a wheel scroll must not be undone).
    reveal: bool,
    queue: VecDeque<BrowserAction>,
    /// Apply / Switch back that went to the host and have not been answered yet (see `PendingOp`).
    pending_apply: bool,
    pending_switch: bool,
    /// The host is still changing the model (`set_swap_busy`): the applied card reads Loading..., Apply waits.
    swap_busy: bool,
    /// The model the last Apply asked for (the card that shows Loading... while the swap runs).
    applying_key: Option<u64>,
    /// Vehicles in the catalog (counted once; the entries never change after `new`).
    vehicles: usize,
}

impl ModelBrowser {
    /// Entries: Lucia, Jason, then the catalogued models (named story, ambient, animal, other; unnamed after; vehicles
    /// last). The two leads are always present, catalogued or not.
    pub fn new(catalog: &ModelCatalog) -> ModelBrowser {
        let mk = |key: u64, fallback: &str| {
            let (name, category, named) = match catalog.get(key) {
                Some(m) => (m.shown(), m.category.clone(), m.is_named()),
                None => (fallback.to_string(), "player".to_string(), true),
            };
            let hay = format!("{} {} {}", name, catalog.get(key).map_or("", |m| m.model.as_str()), category).to_lowercase();
            BrowserEntry { key, name, category, named, facts: derive(catalog, key), hay }
        };
        let mut entries = vec![mk(LUCIA_KEY, "Lucia"), mk(JASON_KEY, "Jason")];
        let mut rest: Vec<BrowserEntry> = catalog.iter().filter(|m| !m.is_protagonist()).map(|m| mk(m.key, "")).collect();
        rest.sort_by_cached_key(|e| {
            let c = e.class();
            (c == ModelClass::Vehicle, !e.named, c, e.name.to_lowercase(), e.key)
        });
        entries.extend(rest);
        let by_key = entries.iter().enumerate().map(|(i, e)| (e.key, i)).collect();
        let vehicles = entries.iter().filter(|e| e.class() == ModelClass::Vehicle).count();
        let mut b = ModelBrowser {
            random_pool: Vec::new(),
            last_random: None,
            entries,
            by_key,
            view: ModelBrowserView::default(),
            kind: KindFilter::All,
            level: LevelFilter::All,
            show_unnamed: false,
            favs: Default::default(),
            favs_dirty: false,
            show_vehicles: false,
            query: String::new(),
            words: Vec::new(),
            mechanism: Mechanism::AppearanceReplacement,
            selected: None,
            visible: Vec::new(),
            focus: Target::Search,
            cursor: 0,
            list_scroll: 0.0,
            page_scroll: 0.0,
            reveal: true,
            queue: VecDeque::new(),
            pending_apply: false,
            pending_switch: false,
            swap_busy: false,
            applying_key: None,
            vehicles,
        };
        b.refresh();
        b
    }

    // ---- state -----------------------------------------------------------------------------------------------

    pub fn entries(&self) -> &[BrowserEntry] {
        &self.entries
    }
    pub fn entry(&self, key: u64) -> Option<&BrowserEntry> {
        self.by_key.get(&key).map(|&i| &self.entries[i])
    }
    /// The filtered list.
    pub fn visible(&self) -> Vec<&BrowserEntry> {
        self.visible.iter().map(|&i| &self.entries[i]).collect()
    }
    pub fn visible_len(&self) -> usize {
        self.visible.len()
    }
    /// The owner's starred models (host loads them from its file at start).
    pub fn set_favourites(&mut self, keys: impl IntoIterator<Item = u64>) {
        self.favs = keys.into_iter().collect();
        self.refresh();
    }

    /// The starred models when they changed since the last take (the host saves them).
    pub fn take_favourites(&mut self) -> Option<Vec<u64>> {
        std::mem::take(&mut self.favs_dirty).then(|| self.favs.iter().copied().collect())
    }

    pub fn toggle_favourite(&mut self, key: u64) {
        if !self.favs.remove(&key) {
            self.favs.insert(key);
        }
        self.favs_dirty = true;
        // a star moves the model to (or out of) the top; the cursor stays on it
        self.refresh();
    }

    pub fn view(&self) -> &ModelBrowserView {
        &self.view
    }
    pub fn kind_filter(&self) -> KindFilter {
        self.kind
    }
    pub fn level_filter(&self) -> LevelFilter {
        self.level
    }
    pub fn query(&self) -> &str {
        &self.query
    }
    pub fn mechanism(&self) -> Mechanism {
        self.mechanism
    }
    pub fn selected(&self) -> Option<u64> {
        self.selected
    }
    pub fn focus(&self) -> Target {
        self.focus
    }
    pub fn cursor(&self) -> usize {
        self.cursor
    }
    pub fn shows_unnamed(&self) -> bool {
        self.show_unnamed
    }
    pub fn shows_vehicles(&self) -> bool {
        self.show_vehicles
    }
    /// Vehicles in the catalog (never characters), hidden unless listed as a Blocked group.
    pub fn vehicle_count(&self) -> usize {
        self.vehicles
    }

    /// The host sets this every frame (who is played, and the three appearance states).
    pub fn set_view(&mut self, v: ModelBrowserView) {
        let proto = self.view.protagonist != v.protagonist;
        self.view = v;
        if proto {
            self.refresh();
        }
    }

    /// The verdict of an entry for the current protagonist and mechanism.
    pub fn verdict_of(&self, e: &BrowserEntry) -> Verdict {
        e.facts.verdict(self.view.protagonist, self.mechanism)
    }

    pub fn selected_verdict(&self) -> Option<Verdict> {
        self.selected.and_then(|k| self.entry(k)).map(|e| self.verdict_of(e))
    }

    fn passes(&self, e: &BrowserEntry) -> bool {
        let class = e.class();
        if class == ModelClass::Vehicle {
            if !self.show_vehicles || !matches!(self.kind, KindFilter::All | KindFilter::Other) {
                return false;
            }
        } else {
            let k = match self.kind {
                KindFilter::All => true,
                KindFilter::Story => matches!(class, ModelClass::Story | ModelClass::Protagonist),
                KindFilter::Ambient => class == ModelClass::Ambient,
                KindFilter::Animal => class == ModelClass::Animal,
                KindFilter::Other => class == ModelClass::Unclassified,
                KindFilter::People => e.category == cac_core::people::ANY_PERSON,
                KindFilter::Favourites => self.favs.contains(&e.key),
            };
            if !k {
                return false;
            }
        }
        if !self.show_unnamed && !e.named {
            return false;
        }
        if let LevelFilter::Only(l) = self.level {
            if self.verdict_of(e).level != l {
                return false;
            }
        }
        self.words.iter().all(|w| e.hay.contains(w.as_str()))
    }

    fn refresh(&mut self) {
        let keep = self.visible.get(self.cursor).copied();
        self.visible = (0..self.entries.len()).filter(|&i| self.passes(&self.entries[i])).collect();
        // owner 12-13: starred models head the list (each part keeps the list order)
        self.visible.sort_by_key(|&i| !self.favs.contains(&self.entries[i].key));
        self.cursor = keep.and_then(|k| self.visible.iter().position(|&i| i == k)).unwrap_or(0).min(self.visible.len().saturating_sub(1));
        if self.visible.is_empty() && self.focus == Target::Row {
            self.focus = Target::Search;
        }
        self.list_scroll = self.list_scroll.max(0.0);
    }

    /// A changed filter: the list starts at its top again (the cursor already falls to row 0 when its model is gone).
    fn filter_refresh(&mut self) {
        self.refresh();
        self.list_scroll = 0.0;
    }

    pub fn set_query(&mut self, q: &str) {
        self.query = q.chars().filter(|c| !c.is_control()).take(QUERY_MAX).collect();
        self.words = self.query.split_whitespace().map(str::to_lowercase).collect();
        self.filter_refresh();
    }
    pub fn set_kind_filter(&mut self, k: KindFilter) {
        self.kind = k;
        self.filter_refresh();
    }
    pub fn set_level_filter(&mut self, l: LevelFilter) {
        self.level = l;
        self.filter_refresh();
    }
    pub fn set_show_unnamed(&mut self, on: bool) {
        self.show_unnamed = on;
        self.filter_refresh();
    }
    pub fn set_show_vehicles(&mut self, on: bool) {
        self.show_vehicles = on;
        self.filter_refresh();
    }

    /// Puts the keyboard focus on the search field (the `/` key). Typed text reaches the query only while it has it.
    pub fn focus_search(&mut self) {
        self.focus = Target::Search;
        self.reveal = true;
    }

    /// Typed text goes to the search field only while it has focus.
    pub fn type_text(&mut self, s: &str) {
        if self.focus != Target::Search {
            return;
        }
        let mut q = self.query.clone();
        q.extend(s.chars().filter(|c| !c.is_control()));
        self.set_query(&q);
    }
    pub fn backspace(&mut self) {
        if self.focus == Target::Search && self.query.pop().is_some() {
            let q = self.query.clone();
            self.set_query(&q);
        }
    }

    // ---- appearance state texts --------------------------------------------------------------------------------

    fn line_text(&self, l: &AppearanceLine) -> String {
        let who = match l.model {
            None => match self.view.protagonist {
                Protagonist::Unknown => "Original model".to_string(),
                p => format!("Original ({})", self.entry(p.key().unwrap_or(0)).map_or("lead", |e| e.name.as_str())),
            },
            Some(k) => self.entry(k).map_or_else(|| format!("Model {k:#018x}"), |e| e.name.clone()),
        };
        format!("{who}, {} piece{}", l.pieces, if l.pieces == 1 { "" } else { "s" })
    }

    /// [Committed, Displayed, Actual] texts. Each comes only from its own field; Actual is "not read back" whenever
    /// the host has no read-back, whatever the other two hold.
    pub fn state_texts(&self) -> [String; 3] {
        let s = &self.view.state;
        [
            s.committed.as_ref().map_or(NOTHING_SAVED.to_string(), |l| self.line_text(l)),
            s.displayed.as_ref().map_or(NO_PREVIEW.to_string(), |l| self.line_text(l)),
            s.actual.as_ref().map_or(NOT_READ_BACK.to_string(), |l| self.line_text(l)),
        ]
    }

    fn state_note(&self) -> &'static str {
        let s = &self.view.state;
        match (s.actual, s.displayed) {
            (Some(a), Some(d)) if a != d => "Actual differs from displayed.",
            (None, _) => "Actual is shown only after the title is read back; it is never copied from the other two.",
            _ => "Actual is what the title reported on the last read back.",
        }
    }

    // ---- gating ----------------------------------------------------------------------------------------------

    /// Whether Apply is enabled now: the model to apply, or the plain reason it is not.
    /// Random character: selects a random model the current character may become without a confirm (Works or Likely)
    /// and returns its Apply. None when there is none.
    /// The keys a random pick may take (sorted); empty = any.
    pub fn set_random_pool(&mut self, mut keys: Vec<u64>) {
        keys.sort_unstable();
        self.random_pool = keys;
    }

    pub fn select_random(&mut self, seed: u64) -> Option<BrowserAction> {
        let own = self.view.protagonist.key();
        let mut pool: Vec<u64> = self
            .entries
            .iter()
            .filter(|e| e.selectable() && Some(e.key) != own && gate_reason(self.verdict_of(e), false).is_ok())
            // the host's pool: people of the lead's own body (owner 12-16: same-body random character); empty = any
            .filter(|e| self.random_pool.is_empty() || self.random_pool.binary_search(&e.key).is_ok())
            .map(|e| e.key)
            .collect();
        if pool.len() > 1 {
            pool.retain(|k| Some(*k) != self.last_random);
        }
        let k = pool[cac_core::wardrobe_reset::random_index(pool.len(), seed)?];
        self.last_random = Some(k);
        self.selected = Some(k);
        let (key, mechanism) = self.apply_state().ok()?;
        Some(BrowserAction::Apply { key, mechanism, protagonist: self.view.protagonist })
    }

    pub fn apply_state(&self) -> Result<(u64, Mechanism), String> {
        let Some(k) = self.selected else { return Err("Choose a model from the list first.".into()) };
        let Some(e) = self.entry(k) else { return Err("Choose a model from the list first.".into()) };
        if self.swap_busy {
            return Err("Still loading the previous model...".into());
        }
        if !e.selectable() {
            return Err("A vehicle is not a character.".into());
        }
        if Some(k) == self.view.protagonist.key() {
            return Err("This is the current character's own model. Use Switch back to restore it.".into());
        }
        gate_reason(self.verdict_of(e), true).map_err(|s| s.to_string())?;
        Ok((k, self.mechanism))
    }

    pub fn can_switch_back(&self) -> bool {
        self.view.protagonist != Protagonist::Unknown
    }

    /// An Apply / Switch back went to the host and was not answered yet (its button is disabled meanwhile).
    pub fn pending(&self, op: PendingOp) -> bool {
        match op {
            PendingOp::Apply => self.pending_apply,
            PendingOp::SwitchBack => self.pending_switch,
        }
    }
    /// The App marks an operation in flight when it hands it to the host.
    pub fn set_pending(&mut self, op: PendingOp, on: bool) {
        match op {
            PendingOp::Apply => self.pending_apply = on,
            PendingOp::SwitchBack => self.pending_switch = on,
        }
    }
    /// The host's model change is in flight (its BUSY flag): the applied model's card shows Loading... and Apply is
    /// greyed for every model until it ends.
    pub fn set_swap_busy(&mut self, on: bool) {
        self.swap_busy = on;
        if !on {
            self.applying_key = None;
        }
    }

    pub fn swap_busy(&self) -> bool {
        self.swap_busy
    }

    /// The row of model `key` reads Loading... (the swap runs for the model the last Apply asked for).
    pub fn is_loading(&self, key: u64) -> bool {
        self.swap_busy && self.applying_key == Some(key)
    }

    /// The host answered (done or refused): every button is usable again.
    pub fn clear_pending(&mut self) {
        self.pending_apply = false;
        self.pending_switch = false;
    }

    fn switch_back_label(&self) -> String {
        match self.view.protagonist {
            Protagonist::Lucia => "Switch back to Lucia (original)".into(),
            Protagonist::Jason => "Switch back to Jason (original)".into(),
            Protagonist::Unknown => "Switch back to original".into(),
        }
    }

    // ---- actions ---------------------------------------------------------------------------------------------

    fn push(&mut self, a: BrowserAction) {
        if self.queue.len() >= QUEUE_MAX || (matches!(a, BrowserAction::Apply { .. } | BrowserAction::SwitchBack) && self.queue.contains(&a)) {
            return;
        }
        self.queue.push_back(a);
    }

    /// Takes every queued action, oldest first.
    pub fn drain_actions(&mut self) -> Vec<BrowserAction> {
        self.queue.drain(..).collect()
    }
    pub fn pending_actions(&self) -> usize {
        self.queue.len()
    }

    fn select_row(&mut self, vis: usize) {
        self.cursor = vis;
        if let Some(&i) = self.visible.get(vis) {
            let e = &self.entries[i];
            if e.selectable() {
                let k = e.key;
                self.selected = Some(k);
                self.push(BrowserAction::Select(k));
            }
        }
    }

    pub fn set_mechanism(&mut self, m: Mechanism) {
        if self.mechanism != m {
            self.mechanism = m;
            self.push(BrowserAction::SetMechanism(m));
            self.refresh();
        }
    }

    fn do_apply(&mut self) {
        if self.pending_apply {
            return;
        }
        if let Ok((key, mechanism)) = self.apply_state() {
            let protagonist = self.view.protagonist;
            self.applying_key = Some(key);
            self.push(BrowserAction::Apply { key, mechanism, protagonist });
        }
    }

    fn activate(&mut self, t: Target) {
        match t {
            Target::Search => {
                if !self.visible.is_empty() {
                    self.focus = Target::Row;
                }
            }
            Target::Kind(k) => self.set_kind_filter(k),
            Target::Level(l) => self.set_level_filter(l),
            Target::ShowUnnamed => self.set_show_unnamed(!self.show_unnamed),
            Target::ShowVehicles => self.set_show_vehicles(!self.show_vehicles),
            Target::Row => self.select_row(self.cursor),
            Target::SwitchBack => {
                if self.can_switch_back() && !self.pending_switch {
                    self.push(BrowserAction::SwitchBack);
                }
            }
            Target::Mechanism(m) => self.set_mechanism(m),
            Target::Apply => self.do_apply(),
            Target::Entry(i) => {
                self.focus = Target::Row;
                self.select_row(i);
            }
            Target::Star(i) => {
                if let Some(&e) = self.visible.get(i) {
                    let key = self.entries[e].key;
                    self.toggle_favourite(key);
                }
            }
        }
    }

    // ---- focus -----------------------------------------------------------------------------------------------

    /// Focus order. The list is one stop (the cursor moves inside it) and exists only with rows.
    pub fn targets(&self) -> Vec<Target> {
        let mut v = vec![Target::Search];
        v.extend(KindFilter::ALL.iter().map(|&k| Target::Kind(k)));
        v.extend(LevelFilter::ALL.iter().map(|&k| Target::Level(k)));
        v.push(Target::ShowUnnamed);
        v.push(Target::ShowVehicles);
        if !self.visible.is_empty() {
            v.push(Target::Row);
        }
        v.push(Target::SwitchBack);
        v.push(Target::Mechanism(Mechanism::AppearanceReplacement));
        v.push(Target::Mechanism(Mechanism::EntitySwap));
        v.push(Target::Apply);
        v
    }

    fn step(&mut self, d: isize) {
        let t = self.targets();
        let i = t.iter().position(|x| *x == self.focus).unwrap_or(0) as isize;
        self.focus = t[(i + d).clamp(0, t.len() as isize - 1) as usize];
    }

    /// Keyboard and controller.
    pub fn key(&mut self, k: BrowserKey) {
        self.reveal = true;
        if !self.targets().contains(&self.focus) {
            self.focus = Target::Search;
        }
        let n = self.visible.len();
        match k {
            BrowserKey::Up | BrowserKey::Down => {
                let d: isize = if k == BrowserKey::Down { 1 } else { -1 };
                if self.focus == Target::Row {
                    let c = self.cursor as isize + d;
                    if c >= 0 && (c as usize) < n {
                        self.cursor = c as usize;
                    } else {
                        self.step(d);
                    }
                } else {
                    self.step(d);
                }
            }
            BrowserKey::PageUp | BrowserKey::PageDown => {
                if self.focus == Target::Row {
                    let d = if k == BrowserKey::PageDown { 6isize } else { -6 };
                    self.cursor = (self.cursor as isize + d).clamp(0, n as isize - 1) as usize;
                } else {
                    self.step(if k == BrowserKey::PageDown { 1 } else { -1 });
                }
            }
            BrowserKey::Left | BrowserKey::Prev => self.step(-1),
            BrowserKey::Right | BrowserKey::Next => self.step(1),
            BrowserKey::Favourite => {
                if let Some(&i) = self.visible.get(self.cursor) {
                    let key = self.entries[i].key;
                    self.toggle_favourite(key);
                }
            }
            BrowserKey::Accept => self.activate(self.focus),
            BrowserKey::Back => {
                if self.focus == Target::Search && !self.query.is_empty() {
                    self.set_query("");
                } else {
                    self.push(BrowserAction::Close);
                }
            }
        }
    }

    /// Arrows and the d-pad by where things are on screen (owner 2026-12-10: "Up should have context to where current
    /// selection is"): the nearest control in that direction, the list rows first move the cursor inside the list.
    /// Without a layout it falls back to `key`.
    pub fn key_spatial(&mut self, k: BrowserKey, l: &BrowserLayout) {
        let key = match k {
            BrowserKey::Up => Key::Up,
            BrowserKey::Down => Key::Down,
            BrowserKey::Left => Key::Left,
            BrowserKey::Right => Key::Right,
            _ => return self.key(k),
        };
        self.reveal = true;
        let targets = self.targets();
        if !targets.contains(&self.focus) {
            self.focus = Target::Search;
        }
        let n = self.visible.len();
        if self.focus == Target::Row && matches!(key, Key::Up | Key::Down) {
            let c = self.cursor as isize + if key == Key::Down { 1 } else { -1 };
            if c >= 0 && (c as usize) < n {
                self.cursor = c as usize;
                return;
            }
        }
        let spots = l.spots(self.cursor).only(|t| targets.contains(&t));
        if !spots.has(self.focus) {
            return self.key(k);
        }
        if let Some(t) = spots.toward(self.focus, key, true, 3.0) {
            self.focus = t;
            if t == Target::Row && n > 0 {
                self.cursor = self.cursor.min(n - 1);
            }
        }
    }

    pub fn press(&mut self, t: Target) {
        if !matches!(t, Target::Entry(_) | Target::Star(_)) {
            self.focus = t;
        }
        // a click in the search box only focuses it (typing follows); Accept on it is what moves to the list
        if t != Target::Search {
            self.activate(t);
        }
    }

    /// Wheel: over the list it scrolls the list, elsewhere the page.
    pub fn scroll_by(&mut self, l: &BrowserLayout, x: f32, y: f32, dy: f32) {
        // `f32::clamp` passes NaN through, which would leave no row visible: a non-finite delta is ignored
        if !dy.is_finite() {
            return;
        }
        if l.list.contains(x, y) {
            self.list_scroll = (self.list_scroll + dy).clamp(0.0, l.max_list_scroll);
        } else {
            self.page_scroll = (self.page_scroll + dy).max(0.0);
        }
    }

    // ---- layout ----------------------------------------------------------------------------------------------

    fn toggle_label(&self, t: Target) -> String {
        match t {
            Target::ShowUnnamed => format!("Unnamed: {}", if self.show_unnamed { "shown" } else { "hidden" }),
            _ => {
                if self.show_vehicles {
                    format!("Vehicles listed (not selectable, {})", self.vehicle_count())
                } else {
                    format!("Vehicles hidden ({})", self.vehicle_count())
                }
            }
        }
    }

    fn card_reason(&self) -> (String, Option<Verdict>) {
        match self.selected.and_then(|k| self.entry(k)) {
            Some(e) => {
                let v = self.verdict_of(e);
                (v.reason.to_string(), Some(v))
            }
            None => ("Choose a model from the list.".to_string(), None),
        }
    }

    pub fn layout(&self, g: Option<&Gfx<'_>>, area: Rect) -> BrowserLayout {
        let wide = area.w >= WIDE_MIN && area.h >= WIDE_MIN_H;
        let mut l = BrowserLayout { area, wide, ..BrowserLayout::default() };
        let (lx, lw, rx, rw);
        if wide {
            let total = (area.w - 2.0 * PADI).min(2000.0);
            let lw_ = ((total - GAP) * 0.55).min(1100.0);
            let rw_ = (total - GAP - lw_).min(900.0);
            let x0 = area.x + (area.w - (lw_ + GAP + rw_)) / 2.0;
            (lx, lw, rx, rw) = (x0, lw_, x0 + lw_ + GAP, rw_);
        } else {
            let w = (area.w - 2.0 * PADI).max(40.0);
            (lx, lw, rx, rw) = (area.x + PADI, w, area.x + PADI, w);
        }
        let off_left = if wide { 0.0 } else { -self.page_scroll };
        let off_right = -self.page_scroll;
        let mut y = area.y + PADI + off_left;
        if !wide {
            // narrow: who is played and Switch back come first, so Switch back is on screen at the top
            l.title = Rect::new(rx, y, rw, 34.0);
            y += 34.0 + GAP;
            l.switch_back = Rect::new(rx, y, rw, BTN_H);
            y += BTN_H + GAP;
        }
        l.search = Rect::new(lx, y, lw, FIELD_H);
        y += FIELD_H + GAP;
        let w_of = |g: Option<&Gfx<'_>>, s: &str| tw(g, s, CHIP_FONT, Weight::Semibold) + 28.0;
        let ws: Vec<f32> = KindFilter::ALL.iter().map(|k| w_of(g, k.label())).collect();
        let (rects, end) = flow(&ws, lx, y, lw, CHIP_H, 8.0);
        l.kinds = KindFilter::ALL.iter().copied().zip(rects).collect();
        y = end + GAP;
        let ws: Vec<f32> = LevelFilter::ALL.iter().map(|k| w_of(g, k.label())).collect();
        let (rects, end) = flow(&ws, lx, y, lw, CHIP_H, 8.0);
        l.levels = LevelFilter::ALL.iter().copied().zip(rects).collect();
        y = end + GAP;
        let ws = [w_of(g, &self.toggle_label(Target::ShowUnnamed)), w_of(g, &self.toggle_label(Target::ShowVehicles))];
        let (rects, end) = flow(&ws, lx, y, lw, CHIP_H, 8.0);
        (l.show_unnamed, l.show_vehicles) = (rects[0], rects[1]);
        y = end + GAP;
        let list_h = if wide { (area.bottom() - PADI - STRIP_H - GAP - y).max(ROW_H * 2.0) } else { ROW_H * 6.0 };
        l.list = Rect::new(lx, y, lw, list_h);
        l.max_list_scroll = (self.visible.len() as f32 * ROW_H + 8.0 - list_h).max(0.0);
        let scroll = self.list_scroll.clamp(0.0, l.max_list_scroll);
        let first = (scroll / ROW_H).floor() as usize;
        let count = (list_h / ROW_H).ceil() as usize + 1;
        for i in first..(first + count).min(self.visible.len()) {
            let r = Rect::new(lx + 6.0, y + 4.0 + i as f32 * ROW_H - scroll, lw - 24.0, ROW_H - 4.0);
            if r.bottom() > l.list.y && r.y < l.list.bottom() {
                l.rows.push((i, r));
            }
        }
        y += list_h + GAP;
        l.strip = Rect::new(lx, y, lw, STRIP_H);
        let left_end = y + STRIP_H;
        // detail column
        let mut y = if wide { area.y + PADI + off_right } else { left_end + GAP };
        let top = if wide { area.y + off_right } else { area.y + off_left };
        if wide {
            l.title = Rect::new(rx, y, rw, 34.0);
            y += 34.0 + GAP;
            l.switch_back = Rect::new(rx, y, rw, BTN_H);
            y += BTN_H + GAP;
        }
        let (reason, _) = self.card_reason();
        let n = nlines(g, &reason, rw - 2.0 * PADI, T_BODY, 3);
        let card_h = 12.0 + 34.0 + 24.0 + 8.0 + 32.0 + 8.0 + n as f32 * T_BODY * 1.3 + 12.0;
        l.card = Rect::new(rx, y, rw, card_h);
        y += card_h + GAP;
        l.mech_label = Rect::new(rx, y, rw, 22.0);
        y += 22.0 + 4.0;
        let ws: Vec<f32> = [Mechanism::AppearanceReplacement, Mechanism::EntitySwap].iter().map(|&m| tw(g, mechanism_label(m), T_BODY, Weight::Semibold) + 32.0).collect();
        let (rects, end) = flow(&ws, rx, y, rw, MECH_H, 8.0);
        l.mechs = [Mechanism::AppearanceReplacement, Mechanism::EntitySwap].into_iter().zip(rects).collect();
        y = end + GAP;
        l.apply = Rect::new(rx, y, rw, BTN_H);
        y += BTN_H + 6.0;
        let note = self.apply_note();
        let n = nlines(g, &note, rw, T_CAPTION, 3);
        let nh = n as f32 * T_CAPTION * 1.3;
        l.apply_note = Rect::new(rx, y, rw, nh);
        y += nh + GAP + 8.0;
        l.state_header = Rect::new(rx, y, rw, 26.0);
        y += 26.0 + 4.0;
        for i in 0..3 {
            l.state_rows[i] = Rect::new(rx, y, rw, STATE_ROW_H);
            y += STATE_ROW_H + 6.0;
        }
        let n = nlines(g, self.state_note(), rw, T_CAPTION, 2);
        let nh = n as f32 * T_CAPTION * 1.3;
        l.state_note = Rect::new(rx, y, rw, nh);
        y += nh;
        l.content_h = (y - top + PADI).max(if wide { 0.0 } else { (left_end - area.y - off_left) + PADI });
        l
    }

    /// The sentence beside the Apply button (why it is disabled, or that it is ready).
    pub fn apply_note(&self) -> String {
        if self.swap_busy {
            return "Still loading the previous model...".to_string();
        }
        if self.pending_apply {
            return "Waiting for the title to answer the last Apply.".to_string();
        }
        match self.apply_state() {
            Ok(_) => "Ready. Apply will ask the title to change your look; nothing is applied until you press it.".to_string(),
            Err(e) => e,
        }
    }

    // ---- drawing ---------------------------------------------------------------------------------------------

    /// Draws the browser into `area` and returns its layout (for `click` and `scroll_by`).
    pub fn draw(&mut self, g: &mut Gfx, area: Rect, hover: Option<Target>, pad: bool) -> BrowserLayout {
        // one layout per draw: `content_h` and `max_list_scroll` do not depend on the scroll offsets, so the first
        // layout gives the limits and is reused unless a scroll offset really moved
        let mut l = self.layout(Some(&*g), area);
        let max = (l.content_h - area.h).max(0.0);
        let before = self.page_scroll;
        self.page_scroll = self.page_scroll.clamp(0.0, max);
        if self.page_scroll != before {
            l = self.layout(Some(&*g), area);
        }
        let list_before = self.list_scroll;
        self.list_scroll = self.list_scroll.clamp(0.0, l.max_list_scroll);
        // keep the cursor row and the focused control on screen
        let reveal = std::mem::take(&mut self.reveal);
        if reveal && self.focus == Target::Row && !self.visible.is_empty() {
            let top = self.cursor as f32 * ROW_H;
            let (lo, hi) = (self.list_scroll, self.list_scroll + l.list.h - ROW_H - 4.0);
            if top < lo {
                self.list_scroll = top;
            } else if top > hi {
                self.list_scroll = top - (l.list.h - ROW_H - 4.0);
            }
            self.list_scroll = self.list_scroll.clamp(0.0, l.max_list_scroll);
        }
        let page_target = !matches!(self.focus, Target::Search | Target::Kind(_) | Target::Level(_) | Target::ShowUnnamed | Target::ShowVehicles | Target::Row) || !l.wide;
        if page_target && reveal {
            if let Some(r) = l.spots(self.cursor).rect(self.focus) {
                let (top, bot) = (area.y + 8.0, area.bottom() - 8.0);
                let d = if r.y < top { r.y - top } else if r.bottom() > bot { r.bottom() - bot } else { 0.0 };
                if d != 0.0 {
                    self.page_scroll = (self.page_scroll + d).clamp(0.0, max);
                }
            }
        }
        if self.page_scroll != before || self.list_scroll != list_before {
            l = self.layout(Some(&*g), area);
        }
        g.clip(area);
        self.draw_all(g, &l, hover, pad);
        g.unclip();
        l
    }

    fn draw_all(&self, g: &mut Gfx, l: &BrowserLayout, hover: Option<Target>, pad: bool) {
        let hov = |t: Target| hover == Some(t);
        let ring = |t: Target| pad && self.focus == t;
        // search
        g.rrect(l.search, RADIUS, SLATE);
        let focused = self.focus == Target::Search;
        if ring(Target::Search) {
            g.stroke(l.search, RADIUS, 3.0, CHAMPAGNE);
        }
        let inner = Rect::new(l.search.x + 16.0, l.search.y, l.search.w - 32.0, l.search.h);
        if self.query.is_empty() {
            g.text_in("Search models by name or category", inner, T_BODY, Weight::Regular, MIST_DIM, Align::Left);
        } else {
            let t = if focused { format!("{}|", self.query) } else { self.query.clone() };
            g.text_in(&t, inner, T_BODY, Weight::Regular, IVORY, Align::Left);
        }
        // chips and toggles
        for (k, r) in &l.kinds {
            self.chip_button(g, *r, k.label(), self.kind == *k, ring(Target::Kind(*k)), hov(Target::Kind(*k)));
        }
        for (k, r) in &l.levels {
            self.chip_button(g, *r, k.label(), self.level == *k, ring(Target::Level(*k)), hov(Target::Level(*k)));
        }
        self.chip_button(g, l.show_unnamed, &self.toggle_label(Target::ShowUnnamed), self.show_unnamed, ring(Target::ShowUnnamed), hov(Target::ShowUnnamed));
        self.chip_button(g, l.show_vehicles, &self.toggle_label(Target::ShowVehicles), self.show_vehicles, ring(Target::ShowVehicles), hov(Target::ShowVehicles));
        // list
        g.rrect(l.list, RADIUS, SLATE.faded(0.6));
        g.clip(l.list.intersect(&l.area));
        if self.visible.is_empty() {
            g.text_in("No models match these filters.", Rect::new(l.list.x + 16.0, l.list.y + 8.0, l.list.w - 32.0, 44.0), T_BODY, Weight::Regular, MIST_DIM, Align::Left);
        }
        for (i, r) in &l.rows {
            let e = &self.entries[self.visible[*i]];
            let sel = self.selected == Some(e.key);
            let cur = *i == self.cursor;
            g.rrect(*r, RADIUS - 2.0, if sel { SLATE_HI } else if hov(Target::Entry(*i)) || hov(Target::Star(*i)) { STEEL } else { SLATE });
            if sel {
                g.rrect(Rect::new(r.x, r.y + 6.0, 5.0, r.h - 12.0), 2.0, CHAMPAGNE);
            }
            if cur && ring(Target::Row) {
                g.stroke(*r, RADIUS - 2.0, 3.0, CHAMPAGNE);
            }
            let v = self.verdict_of(e);
            let chip = Rect::new(r.right() - 138.0, r.y + (r.h - 32.0) / 2.0, 126.0, 32.0);
            let dim = !e.selectable();
            let st = star_rect(*r);
            crate::anims_panel::draw_star(g, st.x + st.w / 2.0, st.y + st.h / 2.0, 14.0, self.favs.contains(&e.key));
            let chip = Rect::new(chip.x, chip.y, chip.w, chip.h);
            let tx = r.x + 16.0;
            let wtxt = (st.x - tx - 10.0).max(1.0);
            g.text_in(&e.name, Rect::new(tx, r.y + 6.0, wtxt, 28.0), T_BODY, Weight::Semibold, if dim { MIST_DIM } else { IVORY }, Align::Left);
            let sub = format!("{} | {}", e.class().label(), if e.named { e.category.clone() } else { format!("key {:#x}", e.key) });
            g.text_in(&sub, Rect::new(tx, r.y + 34.0, wtxt, 22.0), T_CAPTION, Weight::Regular, MIST_DIM, Align::Left);
            if self.is_loading(e.key) {
                g.rrect(chip, 16.0, CHAMPAGNE.faded(0.22));
                g.text_in("Loading...", chip, T_CAPTION, Weight::Semibold, CHAMPAGNE_HI, Align::Center);
            } else {
                draw_chip(g, chip, v.level);
            }
        }
        g.clip(l.area);
        if l.max_list_scroll > 0.0 {
            let frac = (l.list.h / (l.list.h + l.max_list_scroll)).clamp(0.05, 1.0);
            let th = (l.list.h - 16.0) * frac;
            let ty = l.list.y + 8.0 + (l.list.h - 16.0 - th) * (self.list_scroll / l.max_list_scroll).clamp(0.0, 1.0);
            g.rrect(Rect::new(l.list.right() - 10.0, ty, 5.0, th), 2.5, STEEL_HI);
        }
        // focused-row strip: always shows the cursor row's verdict and one-sentence reason
        g.rrect(l.strip, RADIUS, SLATE);
        let s_in = l.strip.inset(PADI);
        match self.visible.get(self.cursor).map(|&i| &self.entries[i]) {
            None => g.text_in("No row is focused.", s_in, T_BODY, Weight::Regular, MIST_DIM, Align::Left),
            Some(e) => {
                let v = self.verdict_of(e);
                let chip = Rect::new(s_in.right() - 126.0, s_in.y, 126.0, 32.0);
                g.text_in(&e.name, Rect::new(s_in.x, s_in.y, (chip.x - s_in.x - 10.0).max(1.0), 32.0), T_BODY, Weight::Semibold, IVORY, Align::Left);
                draw_chip(g, chip, v.level);
                let reason = if e.selectable() { v.reason.to_string() } else { format!("{} It cannot be selected.", v.reason) };
                g.paragraph(&reason, Rect::new(s_in.x, s_in.y + 38.0, s_in.w, 44.0), T_CAPTION, Weight::Regular, MIST, 2);
            }
        }
        // detail column
        let who = match self.view.protagonist {
            Protagonist::Lucia => "Playing as Lucia",
            Protagonist::Jason => "Playing as Jason",
            Protagonist::Unknown => "Playing character not identified",
        };
        g.text_in(who, l.title, T_SECTION, Weight::Semibold, IVORY, Align::Left);
        let can = self.can_switch_back() && !self.pending_switch;
        draw_button(g, l.switch_back, &self.switch_back_label(), can, ring(Target::SwitchBack), hov(Target::SwitchBack));
        // selected card
        g.rrect(l.card, RADIUS, SLATE);
        let c_in = Rect::new(l.card.x + PADI, l.card.y + 12.0, l.card.w - 2.0 * PADI, l.card.h - 24.0);
        let (reason, verdict) = self.card_reason();
        match self.selected.and_then(|k| self.entry(k)) {
            Some(e) => {
                g.text_in(&e.name, Rect::new(c_in.x, c_in.y, c_in.w, 34.0), T_SECTION, Weight::Semibold, IVORY, Align::Left);
                let sub = format!("{} | {} | {}", e.class().label(), e.category, e.facts.class.confidence.label());
                g.text_in(&sub, Rect::new(c_in.x, c_in.y + 34.0, c_in.w, 24.0), T_CAPTION, Weight::Regular, MIST_DIM, Align::Left);
            }
            None => g.text_in("No model selected", Rect::new(c_in.x, c_in.y, c_in.w, 34.0), T_SECTION, Weight::Semibold, MIST_DIM, Align::Left),
        }
        if let Some(v) = verdict {
            draw_chip(g, Rect::new(c_in.x, c_in.y + 66.0, 126.0, 32.0), v.level);
            let mech = mechanism_label(self.mechanism);
            g.text_in(mech, Rect::new(c_in.x + 138.0, c_in.y + 66.0, (c_in.w - 138.0).max(1.0), 32.0), T_CAPTION, Weight::Regular, MIST_DIM, Align::Left);
        }
        g.paragraph(&reason, Rect::new(c_in.x, c_in.y + 106.0, c_in.w, c_in.h - 106.0), T_BODY, Weight::Regular, MIST, 3);
        // mechanism
        g.text_in("MECHANISM", l.mech_label, T_CAPTION - 2.0, Weight::Semibold, MIST_DIM, Align::Left);
        for (m, r) in &l.mechs {
            self.chip_button(g, *r, mechanism_label(*m), self.mechanism == *m, ring(Target::Mechanism(*m)), hov(Target::Mechanism(*m)));
        }
        // apply
        let ok = self.apply_state().is_ok() && !self.pending_apply;
        draw_button(g, l.apply, "Apply", ok, ring(Target::Apply), hov(Target::Apply));
        g.paragraph(&self.apply_note(), l.apply_note, T_CAPTION, Weight::Regular, if ok { MIST } else { MIST_DIM }, 3);
        // appearance states
        g.text_in("APPEARANCE STATE", l.state_header, T_CAPTION - 2.0, Weight::Semibold, MIST_DIM, Align::Left);
        let texts = self.state_texts();
        let caps = ["COMMITTED (saved)", "DISPLAYED (preview)", "ACTUAL (read back)"];
        let known = [self.view.state.committed.is_some(), self.view.state.displayed.is_some(), self.view.state.actual.is_some()];
        let differs = matches!((self.view.state.actual, self.view.state.displayed), (Some(a), Some(d)) if a != d);
        for i in 0..3 {
            let r = l.state_rows[i];
            g.rrect(r, RADIUS, if i == 2 && differs { DANGER.faded(0.16) } else { SLATE });
            if i == 2 && differs {
                g.stroke(r, RADIUS, 2.0, DANGER);
            }
            g.text_in(caps[i], Rect::new(r.x + 14.0, r.y + 6.0, r.w - 28.0, 20.0), T_CAPTION - 2.0, Weight::Semibold, MIST_DIM, Align::Left);
            let c = if !known[i] { MIST_DIM } else if i == 2 { if differs { DANGER } else { SUCCESS } } else { IVORY };
            g.text_in(&texts[i], Rect::new(r.x + 14.0, r.y + 26.0, r.w - 28.0, 26.0), T_BODY, Weight::Semibold, c, Align::Left);
        }
        g.paragraph(self.state_note(), l.state_note, T_CAPTION, Weight::Regular, MIST_DIM, 2);
    }

    fn chip_button(&self, g: &mut Gfx, r: Rect, label: &str, active: bool, ring: bool, hover: bool) {
        g.rrect(r, r.h / 2.0, if active { CHAMPAGNE.faded(0.28) } else if hover { STEEL_HI } else { STEEL });
        if active {
            g.stroke(r, r.h / 2.0, 2.0, CHAMPAGNE);
        }
        if ring {
            g.stroke(r.inset(-3.0), r.h / 2.0 + 3.0, 3.0, CHAMPAGNE);
        }
        g.text_in(label, r, CHIP_FONT, Weight::Semibold, if active { IVORY } else { MIST }, Align::Center);
    }
}

fn draw_chip(g: &mut Gfx, r: Rect, l: Level) {
    let c = level_colour(l);
    g.rrect(r, r.h / 2.0, c.faded(0.2));
    g.stroke(r, r.h / 2.0, 1.5, c);
    g.text_in(level_label(l), r, T_CAPTION, Weight::Semibold, c, Align::Center);
}

fn draw_button(g: &mut Gfx, r: Rect, text: &str, enabled: bool, ring: bool, hover: bool) {
    let (fill, fg) = if !enabled { (STEEL, MIST_DIM) } else if hover { (STEEL_HI.mix(CHAMPAGNE, 0.2), IVORY) } else { (STEEL_HI, IVORY) };
    g.rrect(r, RADIUS, fill);
    if ring {
        g.stroke(r, RADIUS, 3.0, CHAMPAGNE);
    }
    g.text_in(text, r, T_BODY, Weight::Semibold, fg, Align::Center);
}

/// The star of a list row: just left of its level chip.
fn star_rect(r: Rect) -> Rect {
    Rect::new(r.right() - 138.0 - 40.0, r.y + (r.h - 32.0) / 2.0, 32.0, 32.0)
}
