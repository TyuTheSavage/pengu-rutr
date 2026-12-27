//! The player's names for story saves, shown in place of the title's labels on its Load rows.
//!
//! A row is a node whose grandchildren are its texts: the label with its progress ("Gone Fishing (3%)"),
//! the date ("11/25/26") and the time ("22:40"). The title applies the label first, so a name is put on
//! the label again once the row's date and time are known. The saves themselves never change.

use std::collections::{BTreeSet, HashMap};
use std::ffi::CString;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use pengvin_hle::modules::xgamesave::{self, Playthrough, StorySave};

use super::hook::read64;

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Label,
    Date,
    Time,
}

fn kind(s: &str) -> Option<Kind> {
    let b = s.as_bytes();
    let digits = |r: &[usize]| r.iter().all(|&i| b.get(i).is_some_and(u8::is_ascii_digit));
    if s.ends_with("%)") && s.contains(" (") {
        Some(Kind::Label)
    } else if b.len() == 8 && b[2] == b'/' && b[5] == b'/' && digits(&[0, 1, 3, 4, 6, 7]) {
        Some(Kind::Date)
    } else if b.len() == 5 && b[2] == b':' && digits(&[0, 1, 3, 4]) {
        Some(Kind::Time)
    } else {
        None
    }
}

#[derive(Default)]
struct Row {
    /// The label's node, `disp` and `dirty`, and the text the title gave it.
    label: Option<(usize, usize, u32, String)>,
    date: Option<String>,
    time: Option<String>,
}

struct State {
    /// This Pause menu's rows, by node: the next menu's are new nodes.
    rows: HashMap<usize, Row>,
    /// The Pause menu the rows are from, as [`super::menu::pause_opens`] counts them.
    opens: u64,
    saves: Vec<StorySave>,
    read: Option<Instant>,
    /// Every text handed to the title stays alive: it keeps the pointer. One per text, however often it is shown.
    texts: HashMap<String, CString>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// Local `MM/DD/YY` and `HH:MM` of `saved`.
fn local(saved: i64) -> Option<(String, u32, u32)> {
    let t = saved as libc::time_t;
    let mut tm: libc::tm = unsafe { std::mem::zeroed() };
    // SAFETY: both pointers are to locals.
    if unsafe { libc::localtime_r(&t, &mut tm) }.is_null() {
        return None;
    }
    let date = format!("{:02}/{:02}/{:02}", tm.tm_mon + 1, tm.tm_mday, tm.tm_year % 100);
    Some((date, tm.tm_hour as u32, tm.tm_min as u32))
}

/// The player's name for the save shown as `label`, `date`, `time`, with the title's progress kept.
fn named(saves: &[StorySave], label: &str, date: &str, time: &str) -> Option<String> {
    let (base, progress) = label.rsplit_once(" (")?;
    let hour: u32 = time.get(..2)?.parse().ok()?;
    let minute: u32 = time.get(3..)?.parse().ok()?;
    saves.iter().find_map(|s| {
        let (d, h, m) = local(s.saved)?;
        // The title may show the hour on a 12-hour clock.
        let same = s.label == base && d == date && m == minute && h % 12 == hour % 12;
        same.then(|| s.name.as_ref().map(|n| format!("{n} ({progress}")))?
    })
}

fn text_ptr(state: &mut State, s: &str) -> usize {
    state
        .texts
        .entry(s.to_owned())
        .or_insert_with(|| CString::new(s.replace('\0', "")).unwrap_or_default())
        .as_ptr() as usize
}

/// Called for each text the title applies while the Pause menu is open. Returns the text to draw in place
/// of `text` (a label), and a label to apply again after it (when a date or time completes a row).
pub(super) fn on_text(node: usize, disp: usize, s: &str, dirty: u32) -> (Option<usize>, Option<(usize, usize, usize, u32)>) {
    let Some(kind) = kind(s) else {
        return (None, None);
    };
    let Some(row_node) = read64(node + 0x70).and_then(|p| read64(p + 0x70)).filter(|&r| r >= 0x10000) else {
        return (None, None);
    };
    let Ok(mut guard) = STATE.lock() else {
        return (None, None);
    };
    let state = guard.get_or_insert_with(|| State { rows: HashMap::new(), opens: 0, saves: Vec::new(), read: None, texts: HashMap::new() });
    let opens = super::menu::pause_opens();
    if state.opens != opens {
        state.rows.clear();
        state.opens = opens;
    }
    if state.read.is_none_or(|t| t.elapsed() > Duration::from_secs(2)) {
        state.saves = xgamesave::story_saves();
        state.read = Some(Instant::now());
    }
    let row = state.rows.entry(row_node).or_default();
    match kind {
        Kind::Label => row.label = Some((node, disp, dirty, s.to_owned())),
        Kind::Date => row.date = Some(s.to_owned()),
        Kind::Time => row.time = Some(s.to_owned()),
    }
    let (Some((lnode, ldisp, ldirty, label)), Some(date), Some(time)) = (row.label.clone(), row.date.clone(), row.time.clone()) else {
        return (None, None);
    };
    let shown = named(&state.saves, &label, &date, &time);
    match kind {
        Kind::Label => (shown.map(|n| text_ptr(state, &n)), None),
        // The label went first: put the right text on it now, the title's own when no name matches.
        _ => {
            let text = shown.unwrap_or(label);
            let ptr = text_ptr(state, &text);
            (None, Some((lnode, ldisp, ptr, ldirty)))
        }
    }
}

// The Saves tab: which playthrough the title uses, the page of its saves the title's menus show, and the saves.

pub(super) const TAB_ID: u32 = 0x5056_100d;
pub(super) const SID_PLAYTHROUGH: u32 = 90;

pub(super) const TEXT: u32 = 0x5064_0000;
pub(super) const H_TAB: u32 = TEXT | 0x01;
pub(super) const H_SEC_PLAYTHROUGH: u32 = TEXT | 0x02;
pub(super) const H_SEC_SAVES: u32 = TEXT | 0x03;
pub(super) const H_PICK: u32 = TEXT | 0x04;
pub(super) const H_PICK_DESC: u32 = TEXT | 0x05;
pub(super) const H_NEW: u32 = TEXT | 0x06;
pub(super) const H_NEW_DESC: u32 = TEXT | 0x07;
pub(super) const H_RENAME: u32 = TEXT | 0x08;
pub(super) const H_RENAME_DESC: u32 = TEXT | 0x09;
pub(super) const H_EMPTY: u32 = TEXT | 0x0a;
pub(super) const H_EMPTY_DESC: u32 = TEXT | 0x0b;
pub(super) const H_LOAD_TITLE: u32 = TEXT | 0x0c;
pub(super) const H_LOAD_BODY: u32 = TEXT | 0x0d;
pub(super) const H_YES: u32 = TEXT | 0x0e;
pub(super) const H_NO: u32 = TEXT | 0x0f;
pub(super) const H_SAVE_GAME: u32 = TEXT | 0x10;
pub(super) const H_SAVE_GAME_DESC: u32 = TEXT | 0x11;
pub(super) const H_DELETE_TITLE: u32 = TEXT | 0x12;
pub(super) const H_DELETE_BODY: u32 = TEXT | 0x13;
pub(super) const H_START: u32 = TEXT | 0x14;
pub(super) const H_START_DESC: u32 = TEXT | 0x15;
pub(super) const H_START_TITLE: u32 = TEXT | 0x16;
pub(super) const H_START_BODY: u32 = TEXT | 0x17;

const STATIC: [(u32, &str); 23] = [
    (H_TAB, "SAVES"),
    (H_SEC_PLAYTHROUGH, "PLAYTHROUGH"),
    (H_SEC_SAVES, "SAVES"),
    (H_PICK, "Playthrough"),
    (H_PICK_DESC, "Choose a playthrough to see its saves."),
    (H_NEW, "New Playthrough"),
    (H_NEW_DESC, "Makes a new, empty playthrough."),
    (H_RENAME, "Rename Playthrough"),
    (H_RENAME_DESC, "Renames this playthrough."),
    (H_EMPTY, "No saves yet"),
    (H_EMPTY_DESC, "Use Start Playthrough to begin its story here."),
    (H_LOAD_TITLE, "LOAD SAVE"),
    (H_LOAD_BODY, "Load this save? Progress since your last save is lost."),
    (H_YES, "YES"),
    (H_NO, "NO"),
    (H_SAVE_GAME, "Save Game"),
    (H_SAVE_GAME_DESC, "Saves your current progress to a new slot. A save made during a mission loads from its start."),
    (H_DELETE_TITLE, "DELETE SAVE"),
    (H_DELETE_BODY, "Delete this save?"),
    (H_START, "Start Playthrough"),
    (H_START_DESC, "Starts the story from the beginning in this playthrough."),
    (H_START_TITLE, "START PLAYTHROUGH"),
    (H_START_BODY, "Start the story from the beginning? Progress since your last save is lost."),
];

/// A save row's title and description: a range each, then a generation (a new list is new text to the title), then
/// the row.
pub(super) const SAVE_TITLE: u32 = 0x5061_0000;
pub(super) const SAVE_DESC: u32 = 0x5062_0000;
const ROW_BITS: u32 = 12;

pub(super) const ACT_NEW: u32 = 0x5064_e001;
pub(super) const ACT_RENAME: u32 = 0x5064_e002;
pub(super) const ACT_SAVE_GAME: u32 = 0x5064_e003;
pub(super) const ACT_START: u32 = 0x5064_e004;
const ACT_NAME_SAVE: u32 = 0x5064_f000;

/// Set when the tab's rows are out of date; the menu's update reads it.
pub(super) static REFRESH: AtomicBool = AtomicBool::new(false);
static ASKING: AtomicBool = AtomicBool::new(false);
static GENERATION: AtomicU32 = AtomicU32::new(0);

struct Tab {
    saves: Vec<StorySave>,
    playthroughs: Vec<Playthrough>,
    /// The playthrough whose saves are listed.
    shown: usize,
}

/// The playthrough the Playthrough row shows, by its index; -1 for the one the title saves to. Looking at another
/// changes only what the tab lists: the title saves to a playthrough once one of its saves is loaded or its story is
/// started.
static SHOWN: AtomicI32 = AtomicI32::new(-1);

fn active_of(list: &[Playthrough]) -> usize {
    list.iter().position(|p| p.active).unwrap_or(0)
}

fn shown_of(list: &[Playthrough]) -> usize {
    usize::try_from(SHOWN.load(Ordering::SeqCst)).ok().filter(|&i| i < list.len()).unwrap_or_else(|| active_of(list))
}

fn show(index: usize) {
    SHOWN.store(i32::try_from(index).unwrap_or(-1), Ordering::SeqCst);
}

/// Settings closed: the tab opens on the playthrough the title saves to again.
pub(super) fn forget_shown() {
    SHOWN.store(-1, Ordering::SeqCst);
}

static TAB: Mutex<Option<Tab>> = Mutex::new(None);
static INTERNED: Mutex<BTreeSet<&'static [u8]>> = Mutex::new(BTreeSet::new());

fn intern(text: &str) -> &'static [u8] {
    let mut texts = INTERNED.lock().unwrap_or_else(|e| e.into_inner());
    let bytes = [text.replace('\0', "").as_bytes(), b"\0"].concat();
    if let Some(&kept) = texts.get(bytes.as_slice()) {
        return kept;
    }
    let kept: &'static [u8] = Box::leak(bytes.into_boxed_slice());
    texts.insert(kept);
    kept
}

/// The rows the tab is built from, read again each time it is.
pub(super) struct Rows {
    pub saves: Vec<(u32, u32, u32)>,
    pub playthroughs: usize,
    pub shown: i32,
    /// The shown playthrough has no saves, so its story can be started without replacing one.
    pub startable: bool,
}

pub(super) fn rows() -> Rows {
    let generation = GENERATION.fetch_add(1, Ordering::Relaxed).wrapping_add(1) & 0xf;
    let playthroughs = xgamesave::playthroughs_list();
    let shown = shown_of(&playthroughs);
    let saves = xgamesave::story_saves_of(shown);
    let rows = Rows {
        saves: (0..saves.len().min(1 << ROW_BITS) as u32)
            .map(|i| {
                let at = generation << ROW_BITS | i;
                (SAVE_TITLE | at, SAVE_DESC | at, ACT_NAME_SAVE | i)
            })
            .collect(),
        playthroughs: playthroughs.len(),
        shown: shown as i32,
        startable: saves.is_empty(),
    };
    *TAB.lock().unwrap_or_else(|e| e.into_inner()) = Some(Tab { saves, playthroughs, shown });
    rows
}

fn saved_text(saved: i64) -> String {
    local(saved).map_or_else(String::new, |(date, h, m)| format!("{date} {h:02}:{m:02}"))
}

/// A save's line under its name: the title's label when it has a name, then when it was saved.
fn detail(save: &StorySave) -> String {
    if pengvin_core::hud::menu_zh_cn() {
        let time = saved_text(save.saved);
        return if save.name.is_some() {
            format!("{}，保存于 {time}", save.label)
        } else {
            format!("保存于 {time}")
        };
    }
    match &save.name {
        Some(_) => format!("{}, saved {}", save.label, saved_text(save.saved)),
        None => format!("Saved {}", saved_text(save.saved)),
    }
}

/// The text of one of the tab's own hashes.
pub(super) fn text(hash: u32) -> Option<&'static [u8]> {
    if hash & 0xffff_0000 == TEXT {
        return STATIC.iter().find(|&&(h, _)| h == hash).map(|&(_, text)| intern(text));
    }
    let row = (hash & ((1 << ROW_BITS) - 1)) as usize;
    let tab = TAB.lock().unwrap_or_else(|e| e.into_inner());
    let save = tab.as_ref()?.saves.get(row)?;
    let text = match hash & 0xffff_0000 {
        SAVE_TITLE => save.name.clone().unwrap_or_else(|| save.label.clone()),
        SAVE_DESC => format!("{}.", detail(save)),
        _ => return None,
    };
    Some(intern(&text))
}

/// The playthrough picker's label at `index` (0-based).
pub(super) fn playthrough_label(index: usize) -> Option<&'static [u8]> {
    let tab = TAB.lock().unwrap_or_else(|e| e.into_inner());
    tab.as_ref()?.playthroughs.get(index).map(|p| intern(&p.name))
}

pub(super) fn shown_index() -> i32 {
    shown_of(&xgamesave::playthroughs_list()) as i32
}

/// The Playthrough row lists another playthrough's saves; the title keeps saving where it did.
pub(super) fn pick(index: i32) {
    let Ok(index) = usize::try_from(index) else { return };
    show(index);
    super::log(&format!("[PengVIn] Saves tab: showing playthrough #{index}"));
    REFRESH.store(true, Ordering::SeqCst);
}

pub(super) fn is_action(hash: u32) -> bool {
    matches!(hash, ACT_NEW | ACT_RENAME | ACT_SAVE_GAME | ACT_START) || hash & !((1 << ROW_BITS) - 1) == ACT_NAME_SAVE
}

/// A story save: its playthrough's index, its page and its slot.
type Key = (usize, u32, String);

/// What YES on an open alert does: load or delete a save, or start the story in a playthrough with no saves.
#[derive(Clone, Debug)]
enum Intent {
    Load(Key),
    Delete(Key),
    StartStory(usize),
}

/// The save on the tab's row `row`.
fn key_of(row: usize) -> Option<Key> {
    let tab = TAB.lock().unwrap_or_else(|e| e.into_inner());
    let tab = tab.as_ref()?;
    tab.saves.get(row).map(|s| (tab.shown, s.page, s.slot.clone()))
}

/// What the open alert asks about.
static LOADING: Mutex<Option<Intent>> = Mutex::new(None);

fn save_row(hash: u32) -> Option<usize> {
    (hash & !((1 << ROW_BITS) - 1) == ACT_NAME_SAVE).then_some((hash & ((1 << ROW_BITS) - 1)) as usize)
}

/// Accept on a row: a save asks to be loaded, Save Game saves at once, the others ask for a name.
pub(super) fn run_action(hash: u32) -> bool {
    if hash == ACT_SAVE_GAME {
        *PENDING_SAVE.lock().unwrap_or_else(|e| e.into_inner()) = true;
        return true;
    }
    if hash == ACT_START {
        let empty = TAB.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|t| t.saves.is_empty().then_some(t.shown));
        if story_starting() {
            return true;
        }
        if let Some(index) = empty {
            *LOADING.lock().unwrap_or_else(|e| e.into_inner()) = Some(Intent::StartStory(index));
            super::menu::push_load_confirm_modal(H_START_TITLE, H_START_BODY, H_YES, H_NO);
        }
        return true;
    }
    let Some(row) = save_row(hash) else {
        return ask(hash);
    };
    if let Some(key) = key_of(row) {
        *LOADING.lock().unwrap_or_else(|e| e.into_inner()) = Some(Intent::Load(key));
        super::menu::push_load_confirm_modal(H_LOAD_TITLE, H_LOAD_BODY, H_YES, H_NO);
    }
    true
}

/// Y or Delete on a save row asks to delete it.
pub(super) fn delete_row(hash: u32) -> bool {
    let Some(row) = save_row(hash) else { return false };
    if let Some(key) = key_of(row) {
        *LOADING.lock().unwrap_or_else(|e| e.into_inner()) = Some(Intent::Delete(key));
        super::menu::push_load_confirm_modal(H_DELETE_TITLE, H_DELETE_BODY, H_YES, H_NO);
    }
    true
}

pub(super) fn is_save_row(hash: u32) -> bool {
    save_row(hash).is_some()
}

/// X or F on a save row names it.
pub(super) fn rename_row(hash: u32) -> bool {
    cfg!(feature = "launcher") && save_row(hash).is_some() && ask(hash)
}

/// The Load, Delete or Start Playthrough alert's answer.
pub(super) fn answer_load(confirmed: bool) {
    let asked = LOADING.lock().unwrap_or_else(|e| e.into_inner()).take();
    if confirmed {
        *CONFIRMED.lock().unwrap_or_else(|e| e.into_inner()) = asked;
    }
}

/// A confirmed alert waits for the settings page's next update, out of the alert's own handling.
static CONFIRMED: Mutex<Option<Intent>> = Mutex::new(None);
/// The story saves made when Start Playthrough last started a story, or `u64::MAX`: until the new story's first save,
/// the story is still starting.
static STARTED_AT: AtomicU64 = AtomicU64::new(u64::MAX);

/// A story started by Start Playthrough has not been saved yet: the title refuses a second start while one runs.
fn story_starting() -> bool {
    starting(STARTED_AT.load(Ordering::SeqCst), xgamesave::story_saves_made())
}

/// A story started when `made` story saves had been made (`u64::MAX` for none started) is still starting when `now`
/// have been.
fn starting(made: u64, now: u64) -> bool {
    made != u64::MAX && now == made
}

/// Saves go to the playthrough at `index` from now on, as a load or a story started there needs.
fn save_to(index: usize) -> bool {
    match xgamesave::switch_playthrough(index) {
        Ok(()) => true,
        Err(e) => {
            super::log(&format!("[PengVIn] Saves tab: playthrough #{index} cannot be saved to: {e}"));
            false
        }
    }
}
/// Save Game was chosen: the save starts on the settings page's next update.
static PENDING_SAVE: Mutex<bool> = Mutex::new(false);

/// Shows `page` in the title's menus and gives the title's index of `slot`, ready to load.
fn ready(page: u32, slot: &str) -> Option<u32> {
    let index = slot_index(slot)?;
    // The autosave shows on every page.
    if index < xgamesave::PAGE_SLOTS && let Err(e) = xgamesave::switch_page(page) {
        super::log(&format!("[PengVIn] Saves tab: page {page} cannot be shown: {e}"));
        return None;
    }
    Some(index)
}

/// The settings page's update: runs a confirmed alert, and moves a Save Game on.
pub(super) fn run_pending() {
    if std::mem::take(&mut *PENDING_SAVE.lock().unwrap_or_else(|e| e.into_inner())) {
        save_game();
    }
    step_save();
    let Some(intent) = CONFIRMED.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    let before = active_of(&xgamesave::playthroughs_list());
    let (playthrough, page, slot) = match intent {
        Intent::Load(key) => key,
        Intent::Delete((playthrough, page, slot)) => {
            let done = xgamesave::delete_save(playthrough, page, &slot);
            super::log(&format!("[PengVIn] Saves tab: delete of playthrough #{playthrough} page {page} {slot}: {done:?}"));
            REFRESH.store(true, Ordering::SeqCst);
            return;
        }
        Intent::StartStory(playthrough) => {
            // The title refuses a second start while the first runs, and shows its own error.
            if story_starting() || !save_to(playthrough) {
                return;
            }
            // The menu closes first, as B closes it: left open, it stays over the story's loading screen.
            let closed = super::page::close_pause_menu();
            let started = closed && super::menu::start_new_story();
            if started {
                STARTED_AT.store(xgamesave::story_saves_made(), Ordering::SeqCst);
                super::menu::show_save_prompts(super::menu::PROMPTS_NONE, false);
                // Its opening shows as made, even with movies skipped.
                pengvin_hle::play_opening_movies();
            } else {
                save_to(before);
            }
            super::log(&format!("[PengVIn] Saves tab: story from the beginning in playthrough #{playthrough} closed_menu={closed} started={started}"));
            return;
        }
    };
    if !save_to(playthrough) {
        return;
    }
    let index = ready(page, &slot);
    let started = index.is_some_and(super::menu::load_story_slot);
    if !started && playthrough != before {
        save_to(before);
    }
    super::log(&format!("[PengVIn] Saves tab: load of playthrough #{playthrough} page {page} {slot} (index {index:?}) started={started}"));
}

/// Save Game: has the title save into a slot no save uses, on the last page or a new one.
fn save_game() {
    if super::menu::story_save_at().is_some() {
        return;
    }
    // The save goes to the playthrough being played: the tab lists that one again to show it.
    forget_shown();
    let last = xgamesave::pages().1;
    let slot = match xgamesave::switch_page(last).map(|()| xgamesave::free_slot()) {
        Ok(Some(slot)) => Ok(slot),
        Ok(None) => xgamesave::new_page().map(|_| "SARC0000".to_owned()),
        Err(e) => Err(e),
    };
    let index = slot.as_deref().ok().and_then(slot_index);
    let started = index.is_some_and(super::menu::start_story_save);
    super::log(&format!("[PengVIn] Saves tab: save to {slot:?} on page {} started={started}", xgamesave::pages().0));
}

/// Moves a Save Game on by one frame, and lists the save once the title has written it.
fn step_save() {
    let at = super::menu::story_save_at();
    let Some(written) = super::menu::step_story_save() else {
        return;
    };
    super::log(&format!("[PengVIn] Saves tab: save {} (last step {at:?})", if written { "written" } else { "failed" }));
    REFRESH.store(true, Ordering::SeqCst);
}

/// The slot the boot screen's picker chose, for the title's first load: -1 when none.
static BOOT_SLOT: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(-1);

/// The boot screen's SAVES: a picker of every playthrough and its saves. The one picked becomes the active
/// playthrough, and the title starts from it instead of the newest save.
#[cfg(feature = "launcher")]
pub(super) fn pick_at_boot() {
    if ASKING.swap(true, Ordering::SeqCst) {
        return;
    }
    let listing = boot_listing();
    std::thread::spawn(move || {
        let answer = crate::gui::ask::open_dialog(&["pick-save"], &listing);
        if let Some((playthrough, key)) = answer.as_deref().and_then(|a| a.split_once('\t')) {
            let switched = playthrough.parse().map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e)).and_then(xgamesave::switch_playthrough);
            let key = key.trim().split_once(':').and_then(|(page, slot)| Some((page.parse::<u32>().ok()?, slot)));
            let index = switched.as_ref().ok().and(key).and_then(|(page, slot)| ready(page, slot));
            if switched.is_ok() && let Some(index) = index {
                BOOT_SLOT.store(index as i32, Ordering::SeqCst);
                // Continue past the boot screen once the title has its window back: a press before that is lost.
                if focus_returns(Duration::from_secs(5)) {
                    pengvin_hle::press_landing_accept();
                } else {
                    super::log("[PengVIn] Boot screen: the title's window is not back yet; Enter starts from the pick");
                }
            }
            super::log(&format!("[PengVIn] Boot screen picked playthrough {playthrough} save {key:?}: switched={switched:?} slot={index:?}"));
        }
        ASKING.store(false, Ordering::SeqCst);
    });
}

/// Whether the title's window has the focus back within `wait`.
#[cfg(feature = "launcher")]
fn focus_returns(wait: Duration) -> bool {
    let until = Instant::now() + wait;
    loop {
        if pengvin_win32::window::focused() {
            return true;
        }
        if Instant::now() >= until {
            return false;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// The slot picked on the boot screen, while the launch has not loaded it yet.
pub(super) fn boot_slot() -> Option<u32> {
    u32::try_from(BOOT_SLOT.load(Ordering::SeqCst)).ok()
}

/// The slot picked on the boot screen, once: the launch's last load takes it.
pub(super) fn take_boot_slot() -> Option<u32> {
    u32::try_from(BOOT_SLOT.swap(-1, Ordering::SeqCst)).ok()
}

/// Every playthrough and its story saves, as `pengvin pick-save` reads them; a save's key is `<page>:<slot>`.
#[cfg(feature = "launcher")]
fn boot_listing() -> String {
    let clean = |s: &str| s.replace(['\t', '\n', '\r'], " ");
    let mut out = if pengvin_linux::input::switch_labels() { String::new() } else { "B\tposition\n".to_owned() };
    for (i, p) in xgamesave::playthroughs_list().iter().enumerate() {
        out += &format!("{}\t{}\n", if p.active { "A" } else { "P" }, clean(&p.name));
        for save in xgamesave::story_saves_of(i) {
            let title = save.name.as_deref().unwrap_or(&save.label);
            out += &format!("S\t{i}\t{}:{}\t{}\t{}\n", save.page, save.slot, clean(title), clean(&detail(&save)));
        }
    }
    out
}

/// `SARC0003` is the title's story slot 3.
fn slot_index(slot: &str) -> Option<u32> {
    slot.strip_prefix("SARC")?.parse().ok().filter(|n| *n <= 15)
}

/// Asks for a name in the text entry window, off the title's thread, and applies it.
fn ask(hash: u32) -> bool {
    if !is_action(hash) {
        return false;
    }
    if ASKING.swap(true, Ordering::SeqCst) {
        return true;
    }
    let (heading, description, default, key, shown) = {
        let tab = TAB.lock().unwrap_or_else(|e| e.into_inner());
        let Some(tab) = tab.as_ref() else {
            ASKING.store(false, Ordering::SeqCst);
            return true;
        };
        let asked = match hash {
            ACT_NEW => ("New Playthrough", "Its saves are kept apart from the others.", String::new(), None),
            ACT_RENAME => {
                let current = tab.playthroughs.get(tab.shown).map_or_else(String::new, |p| p.name.clone());
                ("Rename Playthrough", "", current, None)
            }
            _ => {
                let Some(save) = tab.saves.get((hash & ((1 << ROW_BITS) - 1)) as usize) else {
                    ASKING.store(false, Ordering::SeqCst);
                    return true;
                };
                let key = (tab.shown, save.page, save.slot.clone());
                ("Name This Save", "Leave it empty to show the title's own name.", save.name.clone().unwrap_or_default(), Some(key))
            }
        };
        (asked.0, asked.1, asked.2, asked.3, tab.shown)
    };
    let (heading, description) = if pengvin_core::hud::menu_zh_cn() {
        match hash {
            ACT_NEW => ("新建周目", "此周目的存档与其他周目分开保存。"),
            ACT_RENAME => ("重命名周目", ""),
            _ => ("命名存档", "留空则显示游戏原有的存档名称。"),
        }
    } else {
        (heading, description)
    };
    let asked = pengvin_hle::settings::TextEntry {
        heading: heading.to_owned(),
        description: description.to_owned(),
        default,
        max: 64,
    };
    std::thread::spawn(move || {
        let answer = (pengvin_hle::settings::settings().text_entry)(&asked);
        // A playthrough made or renamed is the one shown after.
        let done = match (answer, hash, key) {
            (None, ..) => Ok(()),
            (Some(name), ACT_NEW, _) => xgamesave::new_playthrough(&name).map(show),
            (Some(name), ACT_RENAME, _) => xgamesave::rename_playthrough(shown, &name).map(show),
            (Some(name), _, Some((playthrough, page, slot))) => xgamesave::name_save(playthrough, page, &slot, &name),
            _ => Ok(()),
        };
        if let Err(e) = done {
            super::log(&format!("[PengVIn] Saves tab: {heading} failed: {e}"));
        }
        ASKING.store(false, Ordering::SeqCst);
        REFRESH.store(true, Ordering::SeqCst);
    });
    true
}
