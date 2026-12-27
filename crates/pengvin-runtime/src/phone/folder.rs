//! PengVIn's windows on the phone: a folder with its apps and the pages that set it up, and the
//! one that changes the home screen. One app draws them all; which is open is what differs.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use super::backgrounds::{self, Behind};
use super::draw;
use super::hint::Hints;
use super::layout::Tile;
use super::lock;
use super::penguins::{COLORS, Look, PENGUINS};
use super::places::{Background, Place, Setup, USUAL_NAME, View};
use super::shape::{SIDE, Shape, UPRIGHT};
use super::side::{self, Home};
use super::state::{FOLDERS, SIDE_ID, folder_number};
use super::{ACCEPT, App, BACK, DOWN, FIRST, Icon, LEFT, RIGHT, SECOND, UP, Why, files};

/// The longest name.
pub(super) const MOST_NAME: u32 = 24;
/// The icon page's colors and penguins across.
pub(super) const SWATCHES: usize = 6;
pub(super) const BIRDS: usize = 4;

/// The settings' rows.
const NAME_ROW: usize = 0;
const ICON_ROW: usize = 1;
const BACKGROUND_ROW: usize = 2;
/// Makes the folder when it is new, else takes it away.
const LAST_ROW: usize = 3;

/// The number of the folder the player is making, which no other has.
pub(super) const NEW: u32 = FOLDERS;

/// How far a press moves a picture, in percent of the way, and zooms it, in percent.
const STEP: i32 = 5;
const ZOOM: i32 = 20;
/// The windows kept drawn without what is in them, and the folders that are made ready.
const MOST_KEPT: usize = 6;
const READY: usize = 3;

/// The picture of an app in a folder.
#[derive(Clone)]
pub(super) enum Picture {
    None,
    Own(Arc<Icon>),
    /// The title's, by its key.
    Title(u64),
}

/// An app in a folder.
#[derive(Clone)]
pub(super) struct Entry {
    pub app: Tile,
    pub name: String,
    pub icon: Picture,
    /// Whether it can be opened now.
    pub enabled: bool,
}

impl Entry {
    /// What choosing it does. A mod's app hears of that also while it is locked.
    fn chosen(&self) -> Act {
        let heard = self.enabled || matches!(self.app, Tile::App(_));
        if heard {
            Act::Open(self.app)
        } else {
            Act::Nothing
        }
    }
}

/// What is selected in a grid, and the first row that shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Spot {
    pub at: usize,
    pub top: usize,
}

impl Spot {
    /// `press` among `count` things in `columns`, `rows` rows of which show at once.
    pub(super) fn moved(self, press: u8, count: usize, columns: usize, rows: usize) -> Self {
        let last = count.saturating_sub(1);
        let row = self.at / columns;
        let at = match press {
            LEFT => self.at.saturating_sub(1),
            RIGHT => self.at + 1,
            UP if row > 0 => self.at - columns,
            // The last row can be short: down goes to its end.
            DOWN if row < last / columns => self.at + columns,
            _ => self.at,
        }
        .min(last);
        let row = at / columns;
        Self {
            at,
            top: self.top.clamp((row + 1).saturating_sub(rows), row),
        }
    }
}

/// `press` from `at` on the icon page: rows of colors, then wider ones of penguins.
fn moved_on_icons(at: usize, press: u8) -> usize {
    let colors = COLORS.len();
    let last = colors + PENGUINS.len() - 1;
    // The nearest of `to` columns to column `column` of `from`.
    let across = |column: usize, from: usize, to: usize| (2 * column + 1) * to / (2 * from);
    match press {
        LEFT => at.saturating_sub(1),
        RIGHT => (at + 1).min(last),
        UP if at < colors => at.checked_sub(SWATCHES).unwrap_or(at),
        UP if at < colors + BIRDS => colors - SWATCHES + across(at - colors, BIRDS, SWATCHES),
        UP => at - BIRDS,
        DOWN if at + SWATCHES < colors => at + SWATCHES,
        DOWN if at < colors => colors + across(at % SWATCHES, SWATCHES, BIRDS),
        DOWN if at + BIRDS <= last => at + BIRDS,
        _ => at,
    }
}

/// `press` from row `at` of `count`.
fn moved_on_rows(at: usize, press: u8, count: usize) -> usize {
    match press {
        UP | LEFT => at.saturating_sub(1),
        DOWN | RIGHT => (at + 1).min(count.saturating_sub(1)),
        _ => at,
    }
}

/// What a background is behind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Of {
    Folder(u32),
    /// The phone's home screen.
    Phone,
}

/// Whether an app can go to a place, or is there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum State {
    Free,
    Here,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Target {
    pub place: Place,
    pub name: String,
    pub state: State,
}

/// The tile the window that changes the home screen was opened on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum On {
    Nothing,
    App(Tile, String),
    Folder(u32),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Page {
    /// The home screen of the phone on its side, under every other page there.
    Side,
    /// A folder's apps.
    Apps(u32),
    Settings {
        folder: u32,
        row: usize,
    },
    /// What is selected: a color, or past them a penguin.
    Icon {
        folder: u32,
        at: usize,
    },
    Backgrounds {
        of: Of,
        spot: Spot,
    },
    /// Which part of the background shows.
    Position {
        of: Of,
        background: Background,
        view: View,
    },
    /// Where an app goes.
    Move {
        app: Tile,
        name: String,
        targets: Vec<Target>,
        at: usize,
    },
    /// What to do on the home screen.
    Home {
        on: On,
        row: usize,
    },
}

impl Page {
    fn folder(&self) -> Option<u32> {
        match *self {
            Page::Apps(folder)
            | Page::Settings { folder, .. }
            | Page::Icon { folder, .. }
            | Page::Backgrounds {
                of: Of::Folder(folder),
                ..
            }
            | Page::Position {
                of: Of::Folder(folder),
                ..
            }
            | Page::Home {
                on: On::Folder(folder),
                ..
            } => Some(folder),
            _ => None,
        }
    }
}

/// What a press asks for beyond the picture.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Act {
    Nothing,
    Open(Tile),
    /// The title's own list of its reminders.
    Remind,
    Rename(u32),
    Wear(u32, Look),
    /// The player's pictures may have changed.
    Look,
    Choose(Of, Background, View),
    /// Asks where the app is to go.
    Ask(Tile),
    Put(Tile, Place),
    /// Asks how a new folder for the app is to be.
    Start(Tile),
    Create(Tile, Setup),
    Remove(u32),
}

/// A folder as its window shows it.
#[derive(Clone)]
pub(super) struct Window {
    pub number: u32,
    pub name: String,
    pub setup: Setup,
    pub entries: Vec<Entry>,
    /// The app selected, kept from one opening to the next.
    pub spot: Spot,
    /// The settings button is selected rather than an app.
    pub gear: bool,
}

impl Window {
    pub(super) fn new(number: u32, name: String, setup: Setup, entries: Vec<Entry>) -> Self {
        Self {
            number,
            name,
            setup,
            entries,
            spot: Spot::default(),
            gear: false,
        }
    }
}

#[derive(Clone, Default)]
pub(super) struct Inside {
    pub folders: Vec<Window>,
    /// The folder the player is making and the app it is for: there is none until it is created.
    new: Option<(Tile, Window)>,
    /// The page that shows is the last; Back goes to the one before.
    pages: Vec<Page>,
    /// The title's backgrounds and the player's pictures, by their names.
    pub titles: Vec<String>,
    pub files: Vec<String>,
    /// The key of the title's own picture on the phone's home screen, and the player's over it.
    pub title: Option<u64>,
    pub phone: Option<(String, View)>,
    /// The phone is on its side.
    pub side: bool,
    pub home: Home,
}

impl Inside {
    pub(super) fn shape(&self) -> &'static Shape {
        if self.side { &SIDE } else { &UPRIGHT }
    }

    /// Whether the page that shows has the whole screen, the phone's background on it.
    pub(super) fn whole(&self) -> bool {
        matches!(self.page(), Some(Page::Position { of: Of::Phone, .. }))
    }

    pub(super) fn page(&self) -> Option<&Page> {
        self.pages.last()
    }

    pub(super) fn folder(&self, number: u32) -> Option<&Window> {
        let new = self.new.iter().map(|(_, folder)| folder);
        self.folders.iter().chain(new).find(|f| f.number == number)
    }

    /// Background `at` of the page that has them: what there is without a picture, then the
    /// player's pictures and the title's. The phone's own Settings offer the title's for it.
    pub(super) fn background(&self, of: Of, at: usize) -> Option<Background> {
        let first: &[Background] = match of {
            Of::Folder(_) => &[Background::Plain, Background::Phone],
            Of::Phone => &[Background::Phone],
        };
        if let Some(background) = first.get(at) {
            return Some(background.clone());
        }
        let at = at - first.len();
        if let Some(name) = self.files.get(at) {
            return Some(Background::File(name.clone()));
        }
        let titles = self.titles.get(at - self.files.len());
        let title = titles.filter(|_| of != Of::Phone);
        title.map(|name| Background::Title(name.clone()))
    }

    pub(super) fn backgrounds(&self, of: Of) -> usize {
        match of {
            Of::Folder(_) => 2 + self.files.len() + self.titles.len(),
            Of::Phone => 1 + self.files.len(),
        }
    }

    /// The background there is, and the part of it that shows.
    pub(super) fn chosen(&self, of: Of) -> (Background, View) {
        match of {
            Of::Folder(number) => {
                let setup = self.folder(number).map(|f| &f.setup);
                setup.map_or_else(Default::default, |s| (s.background.clone(), s.view))
            }
            Of::Phone => self
                .phone
                .clone()
                .map_or_else(Default::default, |(name, view)| {
                    (Background::File(name), view)
                }),
        }
    }

    /// Where the picture of `background` is, if it has one.
    pub(super) fn behind(&self, background: &Background) -> Option<Behind> {
        match background {
            Background::Plain => None,
            Background::Phone => match &self.phone {
                Some((name, _)) => Some(Behind::File(name.clone())),
                None => self.title.filter(|&key| key != 0).map(Behind::Title),
            },
            Background::Title(name) => Some(Behind::Title(backgrounds::key_of(name))),
            Background::File(name) => Some(Behind::File(name.clone())),
        }
    }

    /// What is behind the page that shows, and whether it is the whole screen rather than a window.
    fn ground(&self) -> Ground {
        let page = self.page();
        // The home screen's own pages are plain, whatever they were opened on.
        let folder = page.filter(|p| !matches!(p, Page::Home { .. }));
        let folder = folder.and_then(Page::folder);
        let of = |background: &Background, view: View| {
            self.behind(background).map(|behind| (behind, view))
        };
        match page {
            Some(Page::Position {
                background, view, ..
            }) => Ground {
                picture: of(background, *view),
                whole: self.whole(),
                side: self.side,
            },
            _ => Ground {
                picture: folder.and_then(|number| {
                    let (background, view) = self.chosen(Of::Folder(number));
                    of(&background, view)
                }),
                whole: false,
                side: self.side,
            },
        }
    }

    /// What is behind the home screen on its side.
    fn wall(&self) -> Ground {
        if self.whole() {
            return self.ground();
        }
        let view = self.phone.as_ref().map(|(_, view)| *view);
        let behind = self.behind(&Background::Phone);
        Ground {
            picture: behind.map(|behind| (behind, view.unwrap_or_default())),
            whole: true,
            side: true,
        }
    }

    fn back(&mut self) {
        if let Some(Page::Settings { folder: NEW, .. }) = self.pages.pop() {
            self.new = None;
        }
    }

    /// The player sets up a folder for `app`, which has the icon `icon` at first.
    fn start(&mut self, app: Tile, icon: Look) {
        let setup = Setup {
            icon,
            ..Setup::default()
        };
        self.new = Some((app, Window::new(NEW, USUAL_NAME.into(), setup, Vec::new())));
        self.pages.push(Page::Settings {
            folder: NEW,
            row: NAME_ROW,
        });
    }

    fn open_backgrounds(&mut self, of: Of) -> Act {
        let spot = self.spot_of(of);
        self.pages.push(Page::Backgrounds { of, spot });
        Act::Look
    }

    /// Where the background there is comes among those to choose from.
    fn spot_of(&self, of: Of) -> Spot {
        let (now, _) = self.chosen(of);
        let count = self.backgrounds(of);
        let at = (0..count).find(|&i| self.background(of, i).as_ref() == Some(&now));
        let spot = Spot {
            at: at.unwrap_or(0),
            top: 0,
        };
        let shape = self.shape();
        spot.moved(0, count, shape.columns, shape.picture_rows)
    }

    /// The player's pictures are `files` now: a page that offers them starts over.
    fn set_files(&mut self, files: Vec<String>) {
        if self.files == files {
            return;
        }
        self.files = files;
        if let Some(&Page::Backgrounds { of, .. }) = self.page() {
            let now = self.spot_of(of);
            if let Some(Page::Backgrounds { spot, .. }) = self.pages.last_mut() {
                *spot = now;
            }
        }
    }

    fn press(&mut self, press: u8) -> Act {
        let Some(page) = self.pages.last_mut() else {
            return Act::Nothing;
        };
        if press == BACK {
            // The title's own home has Back there.
            if *page != Page::Side {
                self.back();
            }
            return Act::Nothing;
        }
        match page {
            Page::Side => return self.press_side(press),
            Page::Apps(folder) => {
                let folder = *folder;
                return self.press_apps(folder, press);
            }
            Page::Settings { folder, row } => {
                let folder = *folder;
                if press != ACCEPT {
                    *row = moved_on_rows(*row, press, LAST_ROW + 1);
                    return Act::Nothing;
                }
                match *row {
                    NAME_ROW => return Act::Rename(folder),
                    ICON_ROW => {
                        let look = self.folder(folder).map(|f| f.setup.icon);
                        let at = COLORS.len() + look.unwrap_or_default().penguin;
                        self.pages.push(Page::Icon { folder, at });
                    }
                    BACKGROUND_ROW => return self.open_backgrounds(Of::Folder(folder)),
                    _ if folder == NEW => {
                        let new = self.new.as_ref();
                        return new.map_or(Act::Nothing, |(app, folder)| {
                            Act::Create(*app, folder.setup.clone())
                        });
                    }
                    _ => return Act::Remove(folder),
                }
            }
            Page::Icon { folder, at } => {
                if press != ACCEPT {
                    *at = moved_on_icons(*at, press);
                    return Act::Nothing;
                }
                let (folder, at) = (*folder, *at);
                let mut look = self
                    .folder(folder)
                    .map_or(Look::default(), |f| f.setup.icon);
                match at.checked_sub(COLORS.len()) {
                    Some(penguin) => look.penguin = penguin,
                    None => look.color = at,
                }
                return Act::Wear(folder, look);
            }
            Page::Backgrounds { of, spot } => {
                let (of, now) = (*of, *spot);
                if press != ACCEPT {
                    let (shape, count) = (self.shape(), self.backgrounds(of));
                    let moved = now.moved(press, count, shape.columns, shape.picture_rows);
                    if let Some(Page::Backgrounds { spot, .. }) = self.pages.last_mut() {
                        *spot = moved;
                    }
                    return Act::Nothing;
                }
                let Some(background) = self.background(of, now.at) else {
                    return Act::Nothing;
                };
                let (had, view) = self.chosen(of);
                let plain = match of {
                    Of::Folder(_) => Background::Plain,
                    Of::Phone => Background::Phone,
                };
                if background == plain {
                    self.back();
                    return Act::Choose(of, background, View::default());
                }
                self.pages.push(Page::Position {
                    of,
                    view: if had == background {
                        view
                    } else {
                        View::default()
                    },
                    background,
                });
            }
            Page::Position {
                of,
                background,
                view,
            } => {
                let (x, y, zoom) = match press {
                    LEFT => (-STEP, 0, 0),
                    RIGHT => (STEP, 0, 0),
                    UP => (0, -STEP, 0),
                    DOWN => (0, STEP, 0),
                    FIRST => (0, 0, -ZOOM),
                    SECOND => (0, 0, ZOOM),
                    ACCEPT => {
                        let act = Act::Choose(*of, background.clone(), *view);
                        // Past the page it was chosen on too.
                        self.back();
                        self.back();
                        return act;
                    }
                    _ => return Act::Nothing,
                };
                *view = view.moved(x, y, zoom);
            }
            Page::Move {
                app, targets, at, ..
            } => {
                if press != ACCEPT {
                    *at = moved_on_rows(*at, press, targets.len());
                    return Act::Nothing;
                }
                let target = targets.get(*at).filter(|t| t.state == State::Free);
                return target.map_or(Act::Nothing, |t| match t.place {
                    Place::NewFolder => Act::Start(*app),
                    place => Act::Put(*app, place),
                });
            }
            Page::Home { on, row } => {
                let rows = if *on == On::Nothing { 1 } else { 2 };
                if press != ACCEPT {
                    *row = moved_on_rows(*row, press, rows);
                    return Act::Nothing;
                }
                if *row + 1 == rows {
                    return self.open_backgrounds(Of::Phone);
                }
                match *on {
                    On::App(app, _) => return Act::Ask(app),
                    On::Folder(folder) => self.pages.push(Page::Settings { folder, row: 0 }),
                    On::Nothing => {}
                }
            }
        }
        Act::Nothing
    }

    fn press_side(&mut self, press: u8) -> Act {
        let item = self.home.selected();
        let app = item.map(|i| i.entry.app);
        match press {
            ACCEPT if self.home.bar => return Act::Remind,
            ACCEPT => match app {
                Some(Tile::Folder(number)) => self.pages.push(Page::Apps(number)),
                _ => return item.map_or(Act::Nothing, |i| i.entry.chosen()),
            },
            SECOND => {
                let on = match item.map(|i| &i.entry) {
                    Some(entry) => match entry.app {
                        Tile::Folder(number) => On::Folder(number),
                        app => On::App(app, entry.name.clone()),
                    },
                    None => On::Nothing,
                };
                self.pages.push(Page::Home { on, row: 0 });
            }
            FIRST => {}
            _ => self.home.moved(press),
        }
        Act::Nothing
    }

    fn press_apps(&mut self, number: u32, press: u8) -> Act {
        let shape = self.shape();
        let mut folders = self.folders.iter_mut();
        let Some(folder) = folders.find(|f| f.number == number) else {
            return Act::Nothing;
        };
        let app = folder.entries.get(folder.spot.at);
        match press {
            ACCEPT if folder.gear => self.pages.push(Page::Settings {
                folder: number,
                row: NAME_ROW,
            }),
            ACCEPT => {
                return app.map_or(Act::Nothing, Entry::chosen);
            }
            SECOND if !folder.gear => return app.map_or(Act::Nothing, |e| Act::Ask(e.app)),
            FIRST | SECOND => {}
            DOWN | RIGHT if folder.gear => folder.gear = false,
            // The button is over the first row, and before the first app.
            UP if folder.spot.at < shape.columns => folder.gear = true,
            LEFT if folder.spot.at == 0 => folder.gear = true,
            _ if folder.gear => {}
            _ => {
                let count = folder.entries.len();
                folder.spot = folder
                    .spot
                    .moved(press, count, shape.columns, shape.app_rows);
            }
        }
        Act::Nothing
    }

    /// The folders are these from now on. The app last chosen in each stays selected, if it is
    /// still there, and pages of folders that went go.
    fn set_folders(&mut self, folders: Vec<Window>) {
        let shape = self.shape();
        let old = std::mem::replace(&mut self.folders, folders);
        for folder in &mut self.folders {
            if let Some(old) = old.iter().find(|f| f.number == folder.number) {
                let count = folder.entries.len();
                folder.spot = old.spot.moved(0, count, shape.columns, shape.app_rows);
                folder.gear = old.gear;
            }
        }
        let mut pages = std::mem::take(&mut self.pages);
        pages.retain(|p| p.folder().is_none_or(|n| self.folder(n).is_some()));
        self.pages = pages;
    }

    /// The player chose where an app goes: it went there, or is no more.
    fn answered(&mut self) {
        self.new = None;
        self.pages.retain(|p| {
            let asked = matches!(p, Page::Move { .. } | Page::Home { .. });
            !asked && p.folder() != Some(NEW)
        });
    }
}

/// What a page is drawn on.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Ground {
    picture: Option<(Behind, View)>,
    whole: bool,
    side: bool,
}

/// The windows, as an app.
#[derive(Default)]
pub(super) struct Folder {
    inside: Mutex<Inside>,
    /// The id it was opened by: a folder's, or the home screen's window.
    door: Mutex<Option<u32>>,
    /// What pages were drawn on lately, the latest last.
    grounds: Mutex<Vec<(Ground, Arc<Vec<u8>>)>>,
    /// The player's pictures are to be looked for again.
    look: AtomicBool,
}

impl Folder {
    fn inside(&self) -> MutexGuard<'_, Inside> {
        lock(&self.inside)
    }

    fn door(&self) -> Option<u32> {
        *lock(&self.door)
    }

    /// The folders there are, and the player's picture on the phone.
    pub(super) fn set(&self, folders: Vec<Window>, phone: Option<(String, View)>) {
        let mut inside = self.inside();
        inside.set_folders(folders);
        inside.phone = phone;
    }

    /// The name of folder `number`.
    pub(super) fn name(&self, number: u32) -> Option<String> {
        self.inside().folder(number).map(|f| f.name.clone())
    }

    /// Changes how folder `number` is set up.
    pub(super) fn set_up(&self, number: u32, change: impl FnOnce(&mut Setup)) {
        if number != NEW {
            return super::set_up(number, change);
        }
        if let Some((_, folder)) = &mut self.inside().new {
            change(&mut folder.setup);
            folder.name = folder.setup.name().to_owned();
        }
        work_soon();
    }

    /// The window `id` is about to open: on a folder, or on the home screen with tile `on`.
    pub(super) fn enter(&self, id: u32, on: On) {
        let page = match folder_number(id) {
            Some(number) => Page::Apps(number),
            None if id == SIDE_ID => Page::Side,
            None => Page::Home { on, row: 0 },
        };
        let mut inside = self.inside();
        inside.side = id == SIDE_ID;
        inside.pages = vec![page];
        drop(inside);
        *lock(&self.door) = Some(id);
    }

    /// The tiles of the home, `selected` the one selected on the title's own when it comes up on its
    /// side.
    pub(super) fn set_home(&self, items: Vec<side::Item>, selected: Option<Tile>) {
        let mut inside = self.inside();
        inside.home.set(items);
        if let Some(tile) = selected {
            inside.home.select(tile);
        }
    }

    /// What the bar of the home on its side says; whether that changed.
    pub(super) fn set_status(&self, status: side::Status) -> bool {
        let mut inside = self.inside();
        let changed = inside.home.status != status;
        if changed {
            inside.home.bar &= status.reminders != 0;
            inside.home.status = status;
        }
        changed
    }

    /// The hints at the foot of the home on its side; whether they changed.
    pub(super) fn set_hints(&self, hints: Hints) -> bool {
        let mut inside = self.inside();
        std::mem::replace(&mut inside.home.hints, hints) != hints
    }

    /// Selects the reminders on the home on its side, if there are any.
    pub(super) fn select_reminders(&self) {
        let home = &mut self.inside().home;
        home.bar = home.status.reminders != 0;
    }

    /// Whether the home on its side shows with nothing over it: Back is the title's then.
    pub(super) fn at_home(&self) -> bool {
        matches!(self.inside().page(), Some(Page::Side))
    }

    /// The tile selected on the home on its side, and its place.
    pub(super) fn selected(&self) -> Option<(Tile, usize)> {
        let inside = self.inside();
        let item = inside.home.selected();
        item.map(|i| (i.entry.app, inside.home.spot.at))
    }

    /// The presses the page that shows on the phone's side has no use for.
    pub(super) fn leaves(&self) -> u8 {
        match self.inside().page() {
            Some(Page::Side) => BACK | FIRST,
            Some(Page::Position { .. }) => 0,
            _ => FIRST,
        }
    }

    /// Whether no page is left to show.
    pub(super) fn left(&self) -> bool {
        self.inside().pages.is_empty()
    }

    /// Paints it when it is open; else only makes ready what takes long.
    pub(super) fn paint(&self) {
        if self.look.swap(false, Ordering::AcqRel) {
            self.look_for_files();
        }
        if let Some(shelf) = backgrounds::shelf() {
            let mut inside = self.inside();
            if inside.titles.is_empty() {
                inside.titles.clone_from(&shelf.names);
            }
            // The one the phone has can be one the title has no number for.
            let other = inside.title.and_then(|key| shelf.other(key));
            if let Some(other) = other.filter(|name| !inside.titles.contains(name)) {
                inside.titles.push(other);
            }
        }
        let open = || self.door().is_some_and(super::is_open);
        if !open() {
            let now = self.inside().clone();
            for folder in now.folders.iter().take(READY) {
                let (background, view) = now.chosen(Of::Folder(folder.number));
                self.ground(&Ground {
                    picture: now.behind(&background).map(|behind| (behind, view)),
                    whole: false,
                    side: now.side,
                });
                draw::ready(folder);
            }
            return;
        }
        while let Some(id) = self.door().filter(|_| open()) {
            let now = self.inside().clone();
            if now.pages.is_empty() {
                return;
            }
            super::paint(id, &self.drawn(&now));
            // Small backgrounds are made one by one, each shown as it comes.
            let Some(missing) = missing(&now) else { return };
            backgrounds::make_small(&missing, now.shape().picture);
        }
    }

    /// The picture of the page that shows.
    pub(super) fn drawn(&self, now: &Inside) -> Vec<u8> {
        if !now.side {
            return draw::page(&self.ground(&now.ground()), now);
        }
        let wall = self.ground(&now.wall());
        let over = !now.whole() && now.page() != Some(&Page::Side);
        let ground = over.then(|| self.ground(&now.ground()));
        draw::page_on_side(&wall, ground.as_ref().map(|g| g.as_slice()), now)
    }

    fn ground(&self, of: &Ground) -> Arc<Vec<u8>> {
        let find = |kept: &[(Ground, Arc<Vec<u8>>)]| {
            let found = kept.iter().find(|(ground, _)| ground == of);
            found.map(|(_, made)| made.clone())
        };
        let mut kept = lock(&self.grounds);
        if let Some(made) = find(&kept) {
            return made;
        }
        let shape = if of.side { &SIDE } else { &UPRIGHT };
        let size = match of.whole {
            true => shape.pixels(),
            false => shape.window_pixels(),
        };
        let picture = of.picture.as_ref().and_then(|(behind, view)| {
            let source = backgrounds::source(behind)?;
            Some(match behind {
                // Made for the screen upright, whose pixels are wider than they are high.
                Behind::Title(_) if of.side => backgrounds::cover_on_side(&source, size, *view),
                _ => backgrounds::backdrop(&source, size, *view),
            })
        });
        let made = Arc::new(if of.whole {
            draw::whole(shape, picture)
        } else {
            draw::window(shape, picture.as_ref())
        });
        if kept.len() >= MOST_KEPT {
            kept.remove(0);
        }
        kept.push((of.clone(), made.clone()));
        made
    }

    fn look_for_files(&self) {
        backgrounds::forget_files();
        lock(&self.grounds).retain(|(of, _)| !matches!(of.picture, Some((Behind::File(_), _))));
        let files = files::list();
        self.inside().set_files(files);
    }
}

/// A small background the page shows that is not made yet.
fn missing(now: &Inside) -> Option<Behind> {
    let Some(&Page::Backgrounds { of, spot }) = now.page() else {
        return None;
    };
    let shape = now.shape();
    let first = spot.top * shape.columns;
    let shown = first..first + shape.picture_rows * shape.columns;
    let shown = shown.filter_map(|at| now.background(of, at));
    shown
        .filter(|b| matches!(b, Background::Title(_) | Background::File(_)))
        .filter_map(|b| now.behind(&b))
        .find(|behind| backgrounds::small(behind, shape.picture).is_none())
}

/// Does what takes too long for the script thread: writing the places, reading and drawing
/// pictures.
static WORKER: LazyLock<Option<SyncSender<()>>> = LazyLock::new(|| {
    let (ask, asked) = sync_channel(1);
    let work = move || {
        for () in asked {
            // It reads files of the player's: whatever one does, the phone goes on.
            let done = std::panic::catch_unwind(|| {
                super::save();
                super::FOLDER.paint();
                super::wall::prepare();
            });
            if done.is_err() {
                tracing::warn!("phone: a window was not drawn");
            }
        }
    };
    std::thread::Builder::new()
        .name("phone-folder".into())
        .spawn(work)
        .inspect_err(|why| tracing::warn!(%why, "phone: windows cannot be drawn"))
        .ok()
        .map(|_| ask)
});

/// Has the worker look at everything again.
pub(super) fn work_soon() {
    // One that is asked for already will see this change too.
    if let Some(worker) = WORKER.as_ref() {
        let _ = worker.try_send(());
    }
}

impl App for Folder {
    fn opened(&self) {
        // The player may have changed it since the grid was filled.
        if let Some(title) = super::title_background() {
            self.inside().title = Some(title);
        }
        work_soon();
    }

    fn press(&self, press: u8, _: bool) -> bool {
        let act = self.inside().press(press);
        match act {
            Act::Nothing => {}
            Act::Open(Tile::App(id)) => {
                super::enter(id);
                return true;
            }
            Act::Open(Tile::Title(id)) => {
                super::open_title(id);
                return true;
            }
            Act::Open(Tile::Folder(_)) => {}
            Act::Remind => {
                super::open_reminders();
                return true;
            }
            Act::Rename(folder) => super::rename_folder(folder),
            Act::Wear(folder, look) => self.set_up(folder, |setup| setup.icon = look),
            Act::Look => self.look.store(true, Ordering::Release),
            Act::Choose(Of::Folder(folder), background, view) => {
                self.set_up(folder, |setup| {
                    (setup.background, setup.view) = (background, view);
                });
            }
            Act::Choose(Of::Phone, background, view) => super::set_phone(match background {
                Background::File(name) => Some((name, view)),
                _ => None,
            }),
            Act::Ask(app) => {
                if let Some((name, targets)) = super::targets(app) {
                    let at = targets.iter().position(|t| t.state == State::Free);
                    self.inside().pages.push(Page::Move {
                        app,
                        name,
                        at: at.unwrap_or(0),
                        targets,
                    });
                }
            }
            Act::Put(app, to) => {
                super::put(app, to);
                self.inside().answered();
            }
            Act::Start(app) => {
                let icon = super::new_look();
                self.inside().start(app, icon);
            }
            Act::Create(app, setup) => {
                super::create_folder(app, setup);
                self.inside().answered();
            }
            Act::Remove(folder) => super::remove_folder(folder),
        }
        work_soon();
        true
    }

    fn wheel(&self, notches: i32) {
        let (up, down) = match self.inside().page() {
            Some(Page::Position { .. }) => (SECOND, FIRST),
            _ => (LEFT, RIGHT),
        };
        let press = if notches > 0 { up } else { down };
        for _ in 0..notches.unsigned_abs().min(8) {
            self.inside().press(press);
        }
        work_soon();
    }

    fn closed(&self, _: Why) {
        let mut inside = self.inside();
        inside.pages.clear();
        inside.new = None;
        inside.side = false;
        for folder in &mut inside.folders {
            folder.gear = false;
        }
    }
}
