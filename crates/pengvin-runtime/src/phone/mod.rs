//! Apps on the title's phone: tiles on its home grid after the title's own, a name in its pill
//! while one has the focus, the tap that opens one, and the phone's screen and presses while it is
//! open. The player's folders hold apps of both, and what is past the grid's room is on further
//! rows. The title 1.0.2.1 only. The phone is left alone until an app is added or the player's
//! changes are kept from an earlier run; any fault ends all of it for the session and the title goes
//! on.

mod apps;
mod backgrounds;
mod desk;
mod draw;
mod files;
mod folder;
mod grid;
mod landing;
mod layout;
mod open;
mod penguins;
mod picture;
mod places;
mod screen;
mod scroll;
mod state;
mod title;
mod wall;

pub use apps::{
    Does, Face, Kind, Listed, Listing, add_app, app_of, change_app, listed, mark_app, remove_app,
};
pub use open::{ACCEPT, BACK, DOWN, FIRST, LEFT, RIGHT, SECOND, UP, Why};
pub use picture::{Icon, MAX_SIDE as ICON_MAX_SIDE};
pub use screen::SIZE as SCREEN;

use std::cell::RefCell;
use std::ops::BitOr;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard, OnceLock};
use std::thread::{self, ThreadId};
use std::time::Instant;

use desk::{Wanted, desk};
use folder::{Folder, On, Target, work_soon};
use layout::Tile;
use open::{Apps, News, Source};
use pengvin_mod::input as keys;
use places::{Place, Setup, View};
use state::{
    EDIT_ID, EXIT, Event, FOCUS, Home, Loan, Made, Phone, Pill, Reaction, SELECT, Take, is_window,
};
use title::{Fault, Title};

/// The text hashes of the apps' names; the title has no text of its own in this range.
pub const LABEL_BASE: u32 = 0x5065_0000;

const REGISTER: u64 = 0xA6F1_6282_0AC1_73A1;
const UNREGISTER: u64 = 0x74EC_2C52_5D39_9F5C;
const CLEARED: u64 = 0xE8F9_2156_D811_AA3F;
const FIELD_CHANGED: u64 = 0x635B_9DBE_C306_DF1D;
const TEXT_CREATED: u64 = 0x2383_CE86_E9D5_2467;
const PEEK: u64 = 0x0D80_86C8_6FDC_8EFC;
const POP: u64 = 0x0B71_37C6_7175_DC96;

/// The phone's event channel.
const CHANNEL: u32 = 0xC44A_10D7;
/// The name the title registers a call's screen under.
const CALL_SCREEN: u32 = 0xDD43_96C6;
/// The texts the script makes as it ends a fill of the grid.
const FILL_END_TEXTS: [u32; 3] = [0xCC80_8DDD, 0xB779_D600, 0xA785_3678];

static PHONE: Mutex<Option<Phone>> = Mutex::new(None);
static LABELS: Mutex<Vec<&'static [u8]>> = Mutex::new(Vec::new());
static FOLDER: LazyLock<Arc<Folder>> = LazyLock::new(Arc::default);
/// Whether the title's pictures can be PengVIn's, once asked.
static PICTURES: OnceLock<bool> = OnceLock::new();
static BASE: AtomicUsize = AtomicUsize::new(0);
static WATCHING: AtomicBool = AtomicBool::new(false);
static ENDED: AtomicBool = AtomicBool::new(false);
/// Whether the title may be running: the phone's hooks go in before that or not at all.
static SEALED: AtomicBool = AtomicBool::new(false);
/// The app that draws itself over the home and is not done yet, 0 for none.
static OVER: AtomicU32 = AtomicU32::new(0);
/// The app a mod asked to have opened, 0 for none.
static TO_OPEN: AtomicU32 = AtomicU32::new(0);
static OPEN: LazyLock<Mutex<Apps>> = LazyLock::new(Mutex::default);
/// Whether an open app holds presses, or still does until they are let go.
static HOLDS: AtomicBool = AtomicBool::new(false);
/// Whether there is something to tell the apps.
static WAITING: AtomicBool = AtomicBool::new(false);
/// The app that is being told something, and the thread that tells it.
static TELLING: (Mutex<Option<(u32, ThreadId)>>, Condvar) = (Mutex::new(None), Condvar::new());
/// Whether the grid is not as the player arranged it yet.
static CHANGED: AtomicBool = AtomicBool::new(false);
/// When the script last read the home's queue with the home free to be changed, in milliseconds
/// since [`STARTED`] and one; 0 while it is not.
static HOME_UP: AtomicU64 = AtomicU64::new(0);
static STARTED: LazyLock<Instant> = LazyLock::new(Instant::now);
/// The home is gone when its queue was not read for this long: a few frames, however slow.
const HOME_GONE: u64 = 150;

/// The presses the home takes from the title while it is up.
static HOME_TAKES: AtomicU8 = AtomicU8::new(0);
/// The tiles in a row of the grid.
const COLUMNS: usize = 4;
const ROWS: usize = 4;

/// A record of the event queue.
type Record = [u8; 24];
/// The records of the last focus of any tile and the last tap of one of PengVIn's: an app of the
/// title's opens from that by two such.
static RECORDS: Mutex<[Record; 2]> = Mutex::new([[0; 24]; 2]);

/// The pad's buttons, keys and mouse buttons an open app gets, as presses.
const PAD: [(u32, u8); 8] = [
    (keys::PAD_DPAD_UP, UP),
    (keys::PAD_DPAD_DOWN, DOWN),
    (keys::PAD_DPAD_LEFT, LEFT),
    (keys::PAD_DPAD_RIGHT, RIGHT),
    (keys::PAD_A, ACCEPT),
    (keys::PAD_B, BACK),
    (keys::PAD_X, FIRST),
    (keys::PAD_Y, SECOND),
];
const KEYS: [(u8, u8); 13] = [
    (keys::VK_UP, UP),
    (keys::VK_DOWN, DOWN),
    (keys::VK_LEFT, LEFT),
    (keys::VK_RIGHT, RIGHT),
    (b'W', UP),
    (b'S', DOWN),
    (b'A', LEFT),
    (b'D', RIGHT),
    (keys::VK_RETURN, ACCEPT),
    (keys::VK_BACK, BACK),
    (keys::VK_ESCAPE, BACK),
    (keys::VK_SPACE, FIRST),
    (keys::VK_TAB, SECOND),
];
/// Those of [`KEYS`] the player walks and drives with, as with a pad's left stick.
const WALKING: [u8; 4] = *b"WASD";
/// Whether the player does with an app open too.
static WALKS_IN_APPS: AtomicBool = AtomicBool::new(true);

pub fn walks_in_apps() -> bool {
    WALKS_IN_APPS.load(Ordering::Relaxed)
}

pub fn set_walks_in_apps(on: bool) {
    WALKS_IN_APPS.store(on, Ordering::Relaxed);
}

const MODIFIERS: [u8; 9] = [
    keys::VK_SHIFT,
    keys::VK_LSHIFT,
    keys::VK_RSHIFT,
    keys::VK_CONTROL,
    keys::VK_LCONTROL,
    keys::VK_RCONTROL,
    keys::VK_MENU,
    keys::VK_LMENU,
    keys::VK_RMENU,
];
const MOUSE: [(u8, u8); 2] = [
    (keys::MOUSE_LEFT as u8, ACCEPT),
    (keys::MOUSE_RIGHT as u8, BACK),
];

/// An app on the phone. Its calls come on the title's script thread and must return at once.
pub trait App: Send + Sync {
    /// The player chose its tile, before anything comes of that: also while it is locked, and for one
    /// that opens an app of the title's.
    fn chosen(&self) {}
    /// The player opened it: the phone's screen is dark until it [`paint`]s.
    fn opened(&self);
    /// One of [`UP`] to [`SECOND`] was pressed; `again` when a held arrow repeats. Whether the app
    /// used it: a [`BACK`] it did not use closes it.
    fn press(&self, press: u8, again: bool) -> bool;
    /// The mouse wheel turned by `notches`, up is positive.
    fn wheel(&self, _notches: i32) {}
    /// It is no longer on the screen.
    fn closed(&self, _why: Why) {}
}

thread_local! {
    /// What a peek or text call gave before the native ran: its arguments, the record and the
    /// result cell. Its return can land on its first argument.
    static BEFORE: RefCell<Vec<(usize, [u64; 3], u64)>> = const { RefCell::new(Vec::new()) };
}

/// Asks the player for a text: a heading, a line under it, the text there is and the most
/// characters. It waits for the answer.
pub type Ask = fn(&str, &str, &str, u32) -> Option<String>;

static ASK: OnceLock<Ask> = OnceLock::new();
static ASKING: AtomicBool = AtomicBool::new(false);

/// The player is being asked, one text at a time, until this is dropped.
struct Asking;

impl Asking {
    fn start() -> Option<Self> {
        (!ASKING.swap(true, Ordering::AcqRel)).then(|| Self)
    }
}

impl Drop for Asking {
    fn drop(&mut self) {
        ASKING.store(false, Ordering::Release);
    }
}

/// How the player is asked for a text.
pub fn ask_with(ask: Ask) {
    let _ = ASK.set(ask);
}

/// The lock of the title's texts, 0 while they are not known.
static TEXTS: AtomicUsize = AtomicUsize::new(0);

/// The phone's locks are the standard ones, unlike those of `route`, which the profiling build times.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title's text of `hash`, in the title's language.
fn text_of(hash: u32) -> Option<String> {
    let lock = TEXTS.load(Ordering::Acquire);
    let t = title().filter(|_| lock != 0 && hash != 0)?;
    t.text(lock, hash).unwrap_or_else(|Fault(why)| {
        tracing::warn!(why, "phone: the names of the title's apps are not read");
        TEXTS.store(0, Ordering::Release);
        None
    })
}

/// Shows what the player changed: the windows now, the grid once the home is free.
fn show_changes() {
    {
        let desk = desk();
        for folder in &desk.places().folders {
            let id = state::folder_id(folder.number);
            if name_of(id) != folder.name()
                && let Some(label) = new_label(folder.name())
            {
                with(|p| p.change(id, label, false));
            }
        }
        // Under the desk's lock: another thread's older windows never cover these.
        FOLDER.set(desk.windows(), desk.places().phone.clone());
    }
    CHANGED.store(true, Ordering::Release);
    work_soon();
}

/// Changes how folder `number` is set up, and keeps it.
fn set_up(number: u32, change: impl FnOnce(&mut Setup)) {
    desk().change(|places| {
        if let Some(folder) = places.folder_mut(number) {
            change(&mut folder.setup);
        }
    });
    show_changes();
}

/// Puts the player's picture behind the home screen, or the title's own again.
fn set_phone(picture: Option<(String, View)>) {
    wall::choose(picture.clone());
    desk().change(|places| places.phone = picture);
    show_changes();
}

/// The name of `app` and where it can go.
fn targets(app: Tile) -> Option<(String, Vec<Target>)> {
    let desk = desk();
    Some((desk.entry(app)?.name, desk.targets(app)))
}

/// Moves `app` to `to`; where it is then, or none when it has no room there.
fn put(app: Tile, to: Place) -> Option<Place> {
    let place = desk().put(app, to)?;
    show_changes();
    Some(place)
}

fn new_look() -> penguins::Look {
    desk().places().new_look()
}

/// Puts `app` in a new folder that is set up as `setup`, if there is room for one.
fn create_folder(app: Tile, setup: Setup) {
    if let Some(Place::Folder(number)) = put(app, Place::NewFolder) {
        set_up(number, |now| *now = setup);
    }
}

fn remove_folder(number: u32) {
    desk().remove_folder(number);
    show_changes();
}

/// Writes the places when they changed since they were kept.
fn save() {
    let unsaved = desk().unsaved();
    if let Some((file, text)) = unsaved
        && let Err(why) = crate::mods::packages::write_file_atomic(&file, text.as_bytes())
    {
        tracing::warn!(%why, "phone: the places are not saved");
        desk().not_saved();
    }
}

/// Asks the player for the name of folder `number`.
fn rename_folder(number: u32) {
    let Some(&ask) = ASK.get() else { return };
    let Some(now) = FOLDER.name(number) else {
        return;
    };
    let Some(asking) = Asking::start() else {
        return;
    };
    let asked = std::thread::Builder::new()
        .name("phone-name".into())
        .spawn(move || {
            let _asking = asking;
            let usual = places::USUAL_NAME;
            let hint = format!("Leave it empty to show {usual}.");
            if let Some(name) = ask("Name This Folder", &hint, &now, folder::MOST_NAME) {
                let name: String = name.chars().filter(|c| !c.is_control()).collect();
                let name = name.trim();
                let name = (!name.is_empty() && name != usual).then(|| name.to_owned());
                FOLDER.set_up(number, |setup| setup.name = name);
            }
        });
    if let Err(why) = asked {
        tracing::warn!(%why, "phone: the folder's name cannot be asked for");
    }
}

fn phone() -> MutexGuard<'static, Option<Phone>> {
    lock(&PHONE)
}

fn with<R>(f: impl FnOnce(&mut Phone) -> R) -> Option<R> {
    phone().as_mut().map(f)
}

fn open_apps<R>(f: impl FnOnce(&mut Apps) -> R) -> R {
    let mut apps = lock(&OPEN);
    let r = f(&mut apps);
    HOLDS.store(apps.holds(), Ordering::Release);
    WAITING.store(apps.waiting(), Ordering::Release);
    r
}

/// The hash of a text of the apps'; none once there are more than hashes.
fn new_label(text: &str) -> Option<u32> {
    let mut labels = lock(&LABELS);
    let text: Vec<u8> = text.bytes().filter(|&b| b != 0).chain([0]).collect();
    let at = labels.iter().position(|l| **l == *text).or_else(|| {
        if labels.len() > usize::from(u16::MAX) {
            return None;
        }
        labels.push(Box::leak(text.into_boxed_slice()));
        Some(labels.len() - 1)
    });
    at.map(|at| LABEL_BASE + at as u32)
}

/// The number of the first of the folders' looks.
const FOLDER_LOOKS: u32 = 0x5046_0000;

/// Whether apps can be added: until the title runs, and then if the phone is watched.
fn takes_apps() -> bool {
    let late = SEALED.load(Ordering::Acquire) && !WATCHING.load(Ordering::Acquire);
    !late && !ENDED.load(Ordering::Acquire)
}

/// Makes the phone ready for apps that are added while the title runs; whether it takes any. Before
/// the title starts.
pub fn prepare() -> bool {
    if !takes_apps() {
        return false;
    }
    phone().get_or_insert_with(Phone::new);
    watch();
    takes_apps()
}

/// The title is about to run.
pub(crate) fn seal() {
    SEALED.store(true, Ordering::Release);
    if WATCHING.load(Ordering::Acquire) && !ENDED.load(Ordering::Acquire) {
        lands();
    }
}

/// Has app `id` opened as if the player chose it, once the script is at it; false when the home is
/// not free, or the app is locked, one of the title's or not there.
pub fn open_app(id: u32) -> bool {
    let opens = matches!(apps::does(id), Some((Does::Opens | Does::Overlays, false)));
    let opens = opens && doing().free;
    if opens {
        TO_OPEN.store(id, Ordering::Release);
    }
    opens
}

/// Closes app `id`, or takes it that it is done over the home; false when it is not open.
pub fn close_app(id: u32) -> bool {
    let over = OVER.compare_exchange(id, 0, Ordering::AcqRel, Ordering::Acquire);
    if over.is_ok() {
        return true;
    }
    let closed = open_apps(|o| (o.app() == Some(id)).then(|| o.close(Why::Back)));
    if closed == Some(true) {
        screen::hide();
    }
    closed.is_some()
}

/// What the phone is doing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Doing {
    /// The home screen is up, maybe under an app.
    pub home: bool,
    /// The home screen takes the player's input.
    pub free: bool,
    /// The tile that has the focus, by its id and its place on the grid.
    pub selected: Option<(u32, u32)>,
    /// The app of PengVIn's that is open, or the window.
    pub open: Option<u32>,
}

pub fn doing() -> Doing {
    let at = with(|p| (p.home().at != 0, p.selected().zip(p.slot())));
    let (home, selected) = at.unwrap_or_default();
    let over = Some(OVER.load(Ordering::Acquire)).filter(|&id| id != 0);
    let open = open_now().or(over);
    Doing {
        home,
        free: home && home_up() && open.is_none(),
        selected,
        open,
    }
}

/// Shows `rgba`, [`SCREEN`]'s rows packed, on the phone while app `id` is open; false otherwise.
pub fn paint(id: u32, rgba: &[u8]) -> bool {
    screen::paint(id, rgba)
}

/// Whether [`pad`], [`keyboard`] and [`mouse`] have presses to keep from the title: two loads
/// while the phone is away.
pub fn holds() -> bool {
    HOLDS.load(Ordering::Acquire) || home_up()
}

/// Whether the player can change the home screen now.
fn home_up() -> bool {
    let seen = HOME_UP.load(Ordering::Acquire);
    seen != 0 && now_ms().saturating_sub(seen) < HOME_GONE
}

fn now_ms() -> u64 {
    STARTED.elapsed().as_millis() as u64 + 1
}

/// The presses the home takes from the title now.
fn home_takes() -> u8 {
    match home_up() {
        true => HOME_TAKES.load(Ordering::Acquire),
        false => 0,
    }
}

/// The home is free to be changed, or no longer.
fn set_home_up(up: bool) {
    if !up {
        HOME_UP.store(0, Ordering::Release);
        return;
    }
    if !home_up() {
        open_apps(Apps::anew);
    }
    HOME_UP.store(now_ms(), Ordering::Release);
}

fn presses<T: Copy>(map: &[(T, u8)], down: impl Fn(T) -> bool) -> u8 {
    map.iter()
        .filter(|&&(input, _)| down(input))
        .fold(0, |all, &(_, press)| all | press)
}

/// The inputs of `map` that make any of `hidden`.
fn inputs<T: Copy + Default + BitOr<Output = T>>(map: &[(T, u8)], hidden: u8) -> T {
    let made = map.iter().filter(|&&(_, press)| hidden & press != 0);
    made.fold(T::default(), |all, &(input, _)| all | input)
}

/// The arrow a stick at `x`, `y` stands for, which was `was`: it lets go nearer the middle than it
/// presses.
fn leaning(was: u8, [x, y]: [f32; 2]) -> u8 {
    let (arrow, far) = match (x.abs() > y.abs(), x > 0.0, y > 0.0) {
        (true, true, _) => (RIGHT, x),
        (true, false, _) => (LEFT, -x),
        (false, _, true) => (UP, y),
        (false, _, false) => (DOWN, -y),
    };
    let least = if arrow == was { 0.3 } else { 0.5 };
    if far > least { arrow } else { 0 }
}

/// Whether [`WALKING`] and a pad's left stick are the title's now; on the home they always are.
fn walks() -> bool {
    walks_in_apps() || open_now().is_none()
}

/// The pad's `buttons` held now and its left `stick`: the buttons the title must not see, and
/// whether it must not see the stick.
pub fn pad(buttons: u32, stick: [f32; 2]) -> (u32, bool) {
    static LEANT: AtomicU8 = AtomicU8::new(0);
    let walks = walks();
    let leant = if walks {
        0
    } else {
        leaning(LEANT.load(Ordering::Relaxed), stick)
    };
    LEANT.store(leant, Ordering::Relaxed);
    let down = presses(&PAD, |b| buttons & b != 0) | leant;
    let (now, home) = (Instant::now(), home_takes());
    let (hidden, closed) = open_apps(|o| {
        let closed = o.app().is_some() && {
            let route = rico::keyboard_events::capture();
            o.menu(route.menu && !route.phone) || o.check(now)
        };
        (o.poll(Source::Pad, down, now, home), closed)
    });
    if closed {
        screen::hide();
    }
    (inputs(&PAD, hidden), !walks)
}

/// Takes from `held`, the keys down now, those the title must not see.
pub fn keyboard(held: &mut Vec<u8>) {
    let walks = walks();
    let ours = |vk: u8| !(walks && WALKING.contains(&vk));
    let down = presses(&KEYS, |vk| ours(vk) && held.contains(&vk));
    // Tab with one of these is the desktop's or an overlay's.
    let home = match held.iter().any(|vk| MODIFIERS.contains(vk)) {
        true => home_takes() & !SECOND,
        false => home_takes(),
    };
    let hidden = open_apps(|o| o.poll(Source::Keys, down, Instant::now(), home));
    held.retain(|vk| {
        !KEYS
            .iter()
            .any(|(key, press)| key == vk && ours(*key) && hidden & press != 0)
    });
}

/// The mouse's `buttons` held and the `wheel`'s notches: what the title may see of them.
pub fn mouse(buttons: u8, wheel: i32) -> (u8, i32) {
    let down = presses(&MOUSE, |b| buttons & b != 0);
    let (hidden, turned) = open_apps(|o| {
        let hidden = o.poll(Source::Mouse, down, Instant::now(), 0);
        (hidden, o.wheel(wheel))
    });
    (
        buttons & !inputs(&MOUSE, hidden),
        if turned { 0 } else { wheel },
    )
}

/// The home where it is now, while the title has it; on a thread of its scripts.
fn home() -> Option<Home> {
    let last = with(|p| p.home()).filter(|home| home.at != 0)?;
    let found = title()?.find(last).map_err(|why| faulted(Err(why)));
    let at = found.ok().flatten()?;
    with(|p| p.moved(at))
}

/// The key of the title's own picture behind the home screen; on the script thread.
fn title_background() -> Option<u64> {
    wall::title_key(title()?, home()?)
}

/// The app or window that is open.
fn open_now() -> Option<u32> {
    open_apps(|o| o.app())
}

fn is_open(id: u32) -> bool {
    open_now() == Some(id)
}

/// Opens app `id` from the folder that is open, which Back returns to if it takes the screen; on the
/// script thread.
fn enter(id: u32) {
    let Some((does, false)) = apps::does(id) else {
        return;
    };
    open_apps(|o| o.chosen(id));
    match does {
        Does::Opens => {
            open_apps(|o| o.enter(id));
        }
        Does::Overlays => {
            close(Why::Back);
            OVER.store(id, Ordering::Release);
        }
        Does::Title(app) => open_title(app),
    }
}

/// The player chose app or folder `id` on the home, with none open; on the script thread.
fn choose(id: u32) {
    if is_window(id) {
        launch(id, On::Nothing);
        return;
    }
    let Some((does, locked)) = apps::does(id) else {
        return;
    };
    open_apps(|o| o.chosen(id));
    match does {
        _ if locked => {}
        Does::Opens => launch(id, On::Nothing),
        Does::Overlays => OVER.store(id, Ordering::Release),
        Does::Title(app) => {
            with(|p| p.lend(app, Some(id)));
        }
    }
}

/// Nothing is over the home any more, nor about to be.
fn uncover() {
    OVER.store(0, Ordering::Release);
    TO_OPEN.store(0, Ordering::Release);
}

/// Has the title open its app `id`, which is in the folder that is open; on the script thread.
fn open_title(id: u32) {
    if with(|p| p.lend(id, None)) == Some(true) {
        close(Why::Back);
    }
}

/// Closes the open app, if any.
fn close(why: Why) {
    if open_apps(|o| o.close(why)) {
        screen::hide();
    }
}

/// While an app is told something.
struct Telling;

impl Telling {
    fn app(id: u32) -> Self {
        *lock(&TELLING.0) = Some((id, thread::current().id()));
        Self
    }
}

impl Drop for Telling {
    fn drop(&mut self) {
        *lock(&TELLING.0) = None;
        TELLING.1.notify_all();
    }
}

/// Returns once app `id`, gone from the apps, is told nothing any more; at once on the thread that
/// tells it.
fn wait_told(id: u32) {
    let telling = lock(&TELLING.0);
    let here = thread::current().id();
    let told = |t: &mut Option<(u32, ThreadId)>| t.is_some_and(|(app, by)| app == id && by != here);
    drop(
        TELLING
            .1
            .wait_while(telling, told)
            .unwrap_or_else(|e| e.into_inner()),
    );
}

/// Tells the apps what happened since the last time, on the script thread.
pub(crate) fn deliver() {
    loop {
        // Back from its first page, or the folder it was on went.
        if open_now().is_some_and(is_window) && FOLDER.left() {
            close(Why::Back);
        }
        if !WAITING.load(Ordering::Acquire) {
            return;
        }
        let Some((id, news)) = open_apps(Apps::next) else {
            return;
        };
        // Before the app is looked up: one that goes from now on is waited for in `wait_told`.
        let _telling = Telling::app(id);
        let app = if is_window(id) {
            Some(FOLDER.clone() as Arc<dyn App>)
        } else {
            apps::told(id)
        };
        let Some(app) = app else { continue };
        match news {
            News::Chosen => app.chosen(),
            News::Opened => {
                tracing::debug!(app = name_of(id), "phone: an app opened");
                screen::started();
                app.opened();
                // One that painted nothing must not show the picture before it; a window is about
                // to paint.
                if !screen::painted() && !is_window(id) {
                    screen::darken(id);
                }
            }
            News::Press { press, again } => {
                if !app.press(press, again) && press == BACK {
                    close(Why::Back);
                }
            }
            News::Wheel(notches) => app.wheel(notches),
            News::Closed(why) => {
                tracing::debug!(app = name_of(id), ?why, "phone: an app closed");
                app.closed(why);
            }
        }
    }
}

/// The text of an app's name hash, ending in its NUL.
pub fn label(hash: u32) -> Option<&'static [u8]> {
    let index = hash.checked_sub(LABEL_BASE)? as usize;
    lock(&LABELS).get(index).copied()
}

fn name_of(id: u32) -> String {
    let hash = with(|p| p.app(id).map(|a| a.label)).flatten();
    let text = hash.and_then(label).unwrap_or(b"\0");
    String::from_utf8_lossy(text.strip_suffix(b"\0").unwrap_or(text)).into_owned()
}

/// Whether the mods folder `mods` has what the player changed on the phone.
pub(crate) fn kept_in(mods: &Path) -> bool {
    places::path(mods).is_file()
}

/// Makes the phone ready for apps in the title mapped at `base`, whose folder is `title`; what the
/// phone keeps is in the mods folder `mods`. Its hooks go in with the first app. Before the title
/// starts.
pub(crate) fn start(base: usize, title: &Path, mods: &Path) {
    backgrounds::start(title);
    files::start(mods);
    let (changed, picture) = {
        let mut desk = desk();
        desk.keep_in(mods);
        (desk.places().changed(), desk.places().phone.clone())
    };
    wall::choose(picture);
    BASE.store(base, Ordering::Release);
    match (Title { base }).text_lock() {
        Some(lock) => TEXTS.store(lock, Ordering::Release),
        None => tracing::warn!("phone: the title's texts are not as known"),
    }
    if changed {
        phone().get_or_insert_with(Phone::new);
    }
    if phone().is_some() {
        watch();
    }
}

fn end(why: &str) {
    if !ENDED.swap(true, Ordering::AcqRel) {
        tracing::warn!(why, "phone: apps are off for this session");
    }
    *phone() = None;
    away();
}

/// The home is gone, and what was over it.
fn away() {
    desk().set_grid(None);
    set_home_up(false);
    uncover();
    scroll::hide();
    close(Why::Away);
}

/// The phone's natives cannot be watched after all.
pub(crate) fn unwatched() {
    end("the title's phone natives cannot be watched");
}

/// Watches the phone's natives, once, when the title is known and an app is there.
fn watch() {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 || ENDED.load(Ordering::Acquire) || WATCHING.swap(true, Ordering::AcqRel) {
        return;
    }
    if let Err(why) = (Title { base }).known(&title::FUNCTIONS) {
        return end(&why);
    }
    pictures(base);
    if SEALED.load(Ordering::Acquire) {
        lands();
    }
    use crate::mods::native_watch::watch_builtin as w;
    let watched = [
        w(REGISTER, None, Some(registered)),
        w(UNREGISTER, Some(unregisters), Some(unregistered)),
        w(CLEARED, None, Some(cleared)),
        w(FIELD_CHANGED, None, Some(field_changed)),
        w(TEXT_CREATED, Some(before), Some(text_created)),
        w(PEEK, Some(before), Some(peeked)),
        w(POP, Some(popping), None),
    ];
    if watched.contains(&0) {
        unwatched();
    } else {
        tracing::info!("phone: apps ready");
        show_changes();
    }
}

/// Has the focus go on to the right tile as the rows move, once every mod has loaded.
fn lands() {
    if let Err(why) = landing::install(BASE.load(Ordering::Acquire)) {
        tracing::warn!(why, "phone: rows that move put the focus on the first app");
    }
}

/// Hooks the title's pictures, once; apps keep stock icons when it cannot.
fn pictures(base: usize) -> bool {
    *PICTURES.get_or_init(|| {
        picture::install(base)
            .inspect_err(|why| tracing::warn!(why, "phone: apps show stock icons"))
            .is_ok()
    })
}

/// The key of picture `number`, made now of `icon` if it is not yet; one the title refused is not
/// tried again.
fn picture_of(
    t: Title,
    number: u32,
    icon: impl FnOnce() -> Option<Arc<Icon>>,
) -> Result<Option<u64>, Fault> {
    static REFUSED: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    let refused = || lock(&REFUSED);
    if let Some(key) = picture::key_of(number) {
        return Ok(Some(key));
    }
    if !pictures(t.base) || refused().contains(&number) {
        return Ok(None);
    }
    let Some(icon) = icon() else { return Ok(None) };
    let made = picture::make(t, number, &icon)?;
    Ok(made
        .inspect_err(|why| {
            refused().push(number);
            tracing::warn!(why, "phone: a tile shows a stock icon");
        })
        .ok())
}

/// Makes the grid of `home` show what the player wants there. In one built anew the focus goes to the
/// place `land`, else to the tile that has it, or the one now in its place.
fn arrange(t: Title, home: Home, land: Option<usize>) -> Result<(), Fault> {
    CHANGED.store(false, Ordering::Release);
    let wanted = desk().wanted();
    let Some(Wanted { mut board, tiles }) = wanted else {
        return Ok(());
    };
    let Some(template) = board.template() else {
        return Ok(());
    };
    let label = |id| with(|p| p.app(id)).flatten().map_or(0, |a| a.label);
    let mut cells = Vec::with_capacity(tiles.len());
    for (tile, folder) in tiles {
        let (id, icon, dot) = match (tile, folder) {
            (Tile::Folder(number), Some((look, dot))) => {
                let picture = FOLDER_LOOKS + look.number();
                let icon = picture_of(t, picture, || Some(Arc::new(look.icon())))?;
                (state::folder_id(number), icon, dot)
            }
            (Tile::App(id), _) => (id, apps::icon(t, id)?, apps::marked(id)),
            (Tile::Title(id), _) => {
                cells.push((id, None));
                continue;
            }
            (Tile::Folder(number), None) => {
                cells.push((state::folder_id(number), None));
                continue;
            }
        };
        cells.push((id, Some(template.made(id, label(id), icon, dot))));
    }
    let (id, slot) = with(|p| (p.selected(), p.slot())).unwrap_or_default();
    let slot = slot.unwrap_or(0) as usize;
    let land = land.unwrap_or_else(|| {
        let there = cells.iter().position(|&(cell, _)| Some(cell) == id);
        there.unwrap_or(slot).min(cells.len().saturating_sub(1))
    });
    let done = t.arrange(home, &mut board, &cells, land)?;
    let ids = board.ids();
    let anew = !matches!(done, Ok(false));
    let lands = if landing::ready() { land } else { 0 };
    with(|p| p.shows(&ids, anew.then_some(lands)));
    tracing::debug!(tiles = ids.len(), anew, land, "phone: the grid is arranged");
    if let Err(why) = done {
        tracing::warn!(
            why,
            "phone: the grid stays as it is until the phone comes up again"
        );
    }
    desk().arranged(board, done.is_ok());
    Ok(())
}

/// The script filled the grid of `home`: PengVIn's tiles go on it.
fn filled(t: Title, home: Home) -> Result<(), Fault> {
    let Some(mut board) = t.board(home) else {
        tracing::warn!("phone: the grid is not as known; no apps on it");
        return Ok(());
    };
    if let Err(why) = t.make_spares(home, &mut board)? {
        tracing::warn!(why, "phone: the grid takes fewer tiles");
    }
    let names = board.title.iter().map(|cell| text_of(cell.label()));
    let names = names.map(|name| name.unwrap_or_else(|| "App".into()));
    let names = names.collect();
    desk().set_grid(Some((board, names)));
    show_changes();
    arrange(t, home, None)
}

/// The marks of the title's apps in folders, which the script changes past a fill: a folder shows
/// theirs.
fn read_marks(t: Title, home: Home) {
    let inside = desk().inside();
    let mut changed = false;
    for (slot, id, was) in inside {
        if let Some(dot) = t.dot(home, slot, id).filter(|&dot| dot != was) {
            desk().set_dot(slot, dot);
            changed = true;
        }
    }
    if changed {
        CHANGED.store(true, Ordering::Release);
    }
}

fn title() -> Option<Title> {
    let base = BASE.load(Ordering::Acquire);
    (base != 0 && !ENDED.load(Ordering::Acquire)).then_some(Title { base })
}

/// The native's first `N` arguments.
///
/// # Safety
/// `args` holds `argc` cells.
unsafe fn args<const N: usize>(args: *const u64, argc: u32) -> Option<[u64; N]> {
    if args.is_null() || (argc as usize) < N {
        return None;
    }
    // SAFETY: the caller's promise.
    Some(std::array::from_fn(|i| unsafe { args.add(i).read() }))
}

fn faulted(result: Result<(), Fault>) {
    if let Err(Fault(what)) = result {
        end(what);
    }
}

unsafe extern "C" fn before(_: usize, _: u64, a: *const u64, argc: u32, results: *mut u64) -> bool {
    // SAFETY: the native's cells, as the watch lends them.
    if let Some(cells) = unsafe { args::<3>(a, argc) }
        .or_else(|| unsafe { args::<2>(a, argc) }.map(|[x, y]| [x, y, 0]))
    {
        BEFORE.with_borrow_mut(|b| {
            // A call another watch skipped never reaches its post: the oldest goes.
            if b.len() >= 16 {
                b.remove(0);
            }
            b.push((a as usize, cells, results as u64));
        });
    }
    false
}

/// What [`before`] kept for the call whose cells are at `a`; a call whose post never ran is dropped.
fn kept(a: *const u64) -> Option<([u64; 3], u64)> {
    BEFORE.with_borrow_mut(|b| {
        let at = b.iter().rposition(|&(cells, ..)| cells == a as usize)?;
        let (_, cells, results) = b[at];
        b.truncate(at);
        Some((cells, results))
    })
}

unsafe extern "C" fn registered(_: usize, _: u64, a: *const u64, argc: u32, _: *const u64) {
    // SAFETY: as in `before`.
    let Some([name, object]) = (unsafe { args::<2>(a, argc) }) else {
        return;
    };
    let call = name as u32 == CALL_SCREEN;
    if call {
        close(Why::Call);
        deliver();
    }
    let Some(at) = Title::home_of(name as u32, object) else {
        with(|p| p.put_up(call));
        return;
    };
    let number = match title().map_or(Ok(0), Title::home_number) {
        Ok(number) => number,
        Err(why) => return faulted(Err(why)),
    };
    let home = Home { at, number };
    if with(|p| p.registered(home)) == Some(true) {
        away();
        deliver();
    }
    if let Some(t) = title() {
        faulted(wall::show(t, home));
    }
}

/// The script is about to let go of an object: the last time the home can be found, whose place
/// [`unregistered`] goes by.
unsafe extern "C" fn unregisters(_: usize, _: u64, _: *const u64, _: u32, _: *mut u64) -> bool {
    home();
    false
}

unsafe extern "C" fn unregistered(_: usize, _: u64, a: *const u64, argc: u32, _: *const u64) {
    // SAFETY: as in `before`.
    if let Some([object]) = unsafe { args::<1>(a, argc) }
        && with(|p| p.unregistered(object)) == Some(true)
    {
        away();
        deliver();
    }
}

unsafe extern "C" fn cleared(_: usize, _: u64, a: *const u64, argc: u32, _: *const u64) {
    // SAFETY: as in `before`.
    let (Some([field]), Some(t), Some(home)) = (unsafe { args::<1>(a, argc) }, title(), home())
    else {
        return;
    };
    let Some(focus) = with(|p| p.cleared(field)).flatten() else {
        return;
    };
    desk().set_grid(None);
    if let Some(focus) = focus {
        faulted(t.restore(home, focus));
    }
}

unsafe extern "C" fn field_changed(_: usize, _: u64, a: *const u64, argc: u32, _: *const u64) {
    // SAFETY: as in `before`.
    let (Some([field]), Some(t), Some(home)) = (unsafe { args::<1>(a, argc) }, title(), home())
    else {
        return;
    };
    if field == home.at + title::BACKGROUND {
        return faulted(wall::show(t, home));
    }
    let which = with(|p| p.focus().and_then(|_| Title::pill_field(home.at, field)));
    let Some(which) = which.flatten() else {
        return;
    };
    let Some(value) = t.pill_value(home, which) else {
        return;
    };
    if let Some(Some(shown)) = with(|p| p.script_wrote(which, value)) {
        faulted(t.write_pill(home, which, shown));
    }
}

unsafe extern "C" fn text_created(_: usize, _: u64, a: *const u64, _: u32, _: *const u64) {
    let Some((cells, _)) = kept(a) else { return };
    if !cells.iter().any(|&c| FILL_END_TEXTS.contains(&(c as u32))) {
        return;
    }
    let (Some(t), Some(home)) = (title(), home()) else {
        return;
    };
    if with(|p| p.filled()) == Some(true) {
        faulted(filled(t, home));
    } else {
        read_marks(t, home);
    }
}

unsafe extern "C" fn peeked(_: usize, _: u64, a: *const u64, _: u32, _: *const u64) {
    let Some(([channel, record, _], results)) = kept(a) else {
        return;
    };
    if channel as u32 != CHANNEL || record == 0 || results == 0 {
        return;
    }
    event_read(record, results);
    deliver();
}

/// The script takes the event it read off the queue: one PengVIn made is not on it.
unsafe extern "C" fn popping(
    _: usize,
    _: u64,
    a: *const u64,
    argc: u32,
    results: *mut u64,
) -> bool {
    // SAFETY: as in `before`.
    let channel = unsafe { args::<1>(a, argc) };
    let ours = channel.is_some_and(|[c]| c as u32 == CHANNEL) && with(|p| p.popped()) == Some(true);
    if ours && !results.is_null() {
        title::write(results as u64, 1u64);
    }
    ours
}

fn event_read(record: u64, results: u64) {
    let (Some(t), Some(home)) = (title(), home()) else {
        return;
    };
    let inputs = title::read::<u8>(home.at + title::INPUTS) == Some(1);
    match title::read::<u64>(results) {
        Some(0) => {
            // What is over the home has the player's input.
            let inputs = inputs && with(|p| p.covered()) == Some(false);
            return faulted(queue_empty(t, home, inputs, (record, results)));
        }
        Some(1) => {}
        _ => return,
    }
    let Some(raw) = title::read::<Record>(record) else {
        return;
    };
    let word = |at: usize| u32::from_le_bytes(std::array::from_fn(|i| raw[at + i]));
    let event = Event {
        kind: word(0),
        index: word(4),
        param: word(8),
    };
    let open = open_now().is_some();
    let read = with(|p| (p.event(record, event, inputs, open), p.covered()));
    let Some((r, false)) = read else {
        // It is of the app that is over the home.
        return;
    };
    // An app that draws itself keeps the player's input from the home: this is the home's again.
    if event.kind == FOCUS || event.param == EXIT {
        uncover();
    }
    if event.kind == FOCUS {
        records()[0] = raw;
    } else if event.kind == SELECT && r.launched.is_some() {
        records()[1] = raw;
    }
    faulted(react(t, home, record, r));
}

/// The record of the tile `id` at `slot` taking the focus.
fn focus_record(slot: u32, id: u32) -> Record {
    let mut raw = records()[0];
    for (at, word) in [FOCUS, slot, id].into_iter().enumerate() {
        raw[at * 4..][..4].copy_from_slice(&word.to_le_bytes());
    }
    raw
}

fn records() -> MutexGuard<'static, [Record; 2]> {
    lock(&RECORDS)
}

/// The script read all events: what PengVIn does each frame of the home, and may give it an event
/// in the queue's place at `cells`, the record and the result.
fn queue_empty(t: Title, home: Home, inputs: bool, cells: (u64, u64)) -> Result<(), Fault> {
    if let Some(pill) = with(|p| p.queue_empty()).flatten() {
        t.show(home, pill)?;
    }
    if wall::changed() {
        wall::show(t, home)?;
    }
    if landing::landed() {
        with(|p| p.landed());
    }
    if let Some(made) = with(|p| p.make(inputs)).flatten() {
        lend(t, home, made, cells)?;
    }
    if let Some(take) = with(|p| p.missed(inputs)).flatten() {
        focus(t, home, take)?;
    }
    let open = open_now().is_some();
    if open && open_apps(|o| o.frame(Instant::now())) {
        screen::hide();
    }
    let still = inputs && with(|p| p.lending()) == Some(false);
    let free = still && !open && OVER.load(Ordering::Acquire) == 0;
    if free && CHANGED.load(Ordering::Acquire) {
        arrange(t, home, None)?;
    }
    let rows = desk().rows();
    if inputs {
        scroll::show(rows);
    } else {
        scroll::hide();
    }
    let slot = with(|p| p.slot()).flatten().map(|slot| slot as usize);
    let past = slot.map_or(0, |slot| scroll::past(slot, rows));
    HOME_TAKES.store(SECOND | past, Ordering::Release);
    let lands = with(|p| p.lands()) == Some(true);
    open_apps(|o| o.lands(lands));
    set_home_up(free);
    let to_open = TO_OPEN.swap(0, Ordering::AcqRel);
    if free && to_open != 0 {
        choose(to_open);
    } else if free {
        let asked = open_apps(Apps::asked);
        if asked & SECOND != 0 {
            edit(t, home);
        } else if let Some(slot) = slot.filter(|_| asked & past != 0) {
            let land = desk().scroll(asked & past, slot);
            if land.is_some() {
                arrange(t, home, land)?;
            }
        }
    }
    Ok(())
}

/// The tile the player selected on `home`: PengVIn's that has the focus, else the title's that the
/// home names. The first focus comes before the home takes input, so events do not always tell.
fn selected(t: Title, home: Home) -> Option<Tile> {
    let (ours, last, lands) = with(|p| (p.focus().map(|f| f.app), p.selected(), p.lands()))?;
    if lands {
        return desk().tile(last?);
    }
    if let Some(id) = ours {
        return desk().tile(id);
    }
    let label = t.pill(home).map_or(0, Pill::label);
    let name = text_of(label);
    let desk = desk();
    let named = desk.named(label, name.as_deref(), last);
    let found = named.or_else(|| desk.tile(last?));
    if found.is_none() {
        tracing::warn!(
            label = format_args!("{label:#x}"),
            name,
            last,
            grid = desk.wanted().is_some(),
            "phone: the selected app is not known"
        );
    }
    found
}

/// Opens the window that changes the home screen, on the selected tile.
fn edit(t: Title, home: Home) {
    let on = match selected(t, home) {
        Some(Tile::Folder(number)) => On::Folder(number),
        Some(app) => desk()
            .entry(app)
            .map_or(On::Nothing, |e| On::App(app, e.name)),
        None => On::Nothing,
    };
    launch(EDIT_ID, on);
}

/// Opens app `id`, or window `id` on `on`, unless one is open.
fn launch(id: u32, on: On) {
    if open_apps(|o| o.open(id, Instant::now())) {
        if is_window(id) {
            FOLDER.enter(id, on);
        }
        screen::show();
    }
}

/// Gives the script what `made` says: a step of one of the title's apps opening from a folder, or
/// the focus the title did not tell of.
fn lend(t: Title, home: Home, made: Made, (record, results): (u64, u64)) -> Result<(), Fault> {
    let raw = match made {
        Made::Focus(Loan { tile, app, slot }, restore) => {
            // Read again, the tile has the app's id already.
            let changed = t.change_id(home, slot, tile, app);
            if let Some(focus) = restore {
                t.restore(home, focus)?;
                if !changed {
                    with(|p| p.settle());
                    return Ok(());
                }
            }
            focus_record(slot, app)
        }
        Made::First { slot, id, restore } => {
            if let Some(focus) = restore {
                t.restore(home, focus)?;
            }
            focus_record(slot, id)
        }
        Made::Lost(focus) => return t.restore(home, focus),
        Made::Launch => records()[1],
        Made::Over { loan, take, opened } => {
            t.change_id(home, loan.slot, loan.app, loan.tile);
            if !opened {
                tracing::warn!(
                    app = format_args!("{:#x}", loan.app),
                    "phone: the title did not open its app from a tile of ours"
                );
            }
            if let Some(take) = take {
                focus(t, home, take)?;
            }
            return Ok(());
        }
    };
    if title::write(record, raw) {
        title::write(results, 1u64);
    }
    Ok(())
}

/// Shows the name of the tile of PengVIn's that took the focus; false when the pill is not there.
fn focus(t: Title, home: Home, take: Take) -> Result<bool, Fault> {
    let Some(kept) = t.pill(home) else {
        return Ok(false);
    };
    let Some(focus) = with(|p| p.focused(take, kept)) else {
        return Ok(false);
    };
    t.show(home, focus.shown)?;
    Ok(true)
}

fn react(t: Title, home: Home, record: u64, r: Reaction) -> Result<(), Fault> {
    let mut consume = r.consume;
    if let Some(loan) = r.settle {
        t.change_id(home, loan.slot, loan.app, loan.tile);
    }
    if let Some(focus) = r.restore {
        t.restore(home, focus)?;
    }
    if let Some(take) = r.take {
        consume |= focus(t, home, take)?;
    }
    if consume {
        // The script's default branch still pops the record from its queue.
        title::write(record, 0u32);
    }
    if r.back {
        open_apps(|o| o.press(BACK));
    }
    if let Some(id) = r.launched {
        match open_now() {
            Some(_) => open_apps(|o| o.press(ACCEPT)),
            None => choose(id),
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests;
