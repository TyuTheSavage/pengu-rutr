//! What is where on the phone: PengVIn's apps, the title's, the folders and the grid they are on.
//! Any thread changes it; the script thread shows it on the title's grid.

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use super::COLUMNS;
use super::folder::{Entry, Picture, State, Target, Window};
use super::grid::{Board, Cell};
use super::layout::{Apps, Layout, Tile};
use super::lock;
use super::open::{DOWN, RIGHT, UP};
use super::penguins::Look;
use super::places::{self, Place, Places};
use super::side::Item;
use super::state::folder_id;

#[derive(Default)]
pub(super) struct Desk {
    /// PengVIn's apps by their ids, and their keys.
    own: Vec<(u32, String)>,
    places: Places,
    /// Where the places are kept, once known, and whether they changed since they were.
    file: Option<PathBuf>,
    unsaved: bool,
    grid: Option<Grid>,
    /// The title's words for an app that cannot be opened.
    pub locked: String,
}

/// The phone's grid while its home is up.
struct Grid {
    board: Board,
    /// The names of the title's tiles.
    names: Vec<String>,
    layout: Layout,
    /// The row of the home that is the grid's first, and the tiles that show.
    top: usize,
    shown: Range<usize>,
    /// It cannot be changed until the title fills it again.
    stuck: bool,
}

impl Grid {
    /// The tiles that show.
    fn tiles(&self) -> &[Tile] {
        &self.layout.tiles[self.shown.clone()]
    }
}

/// What of the home shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Rows {
    pub tiles: usize,
    /// Whether there are more before them, and after.
    pub above: bool,
    pub below: bool,
}

/// What the grid is to show, for the script thread to make.
pub(super) struct Wanted {
    pub board: Board,
    /// The tiles, each with its folder's look and whether it has a mark.
    pub tiles: Vec<(Tile, Option<(Look, bool)>)>,
}

pub(super) fn desk() -> MutexGuard<'static, Desk> {
    static DESK: LazyLock<Mutex<Desk>> = LazyLock::new(Mutex::default);
    lock(&DESK)
}

impl Desk {
    pub(super) fn places(&self) -> &Places {
        &self.places
    }

    /// The id of the app that has `key`.
    pub(super) fn id_of(&self, key: &str) -> Option<u32> {
        self.own.iter().find(|(_, k)| k == key).map(|&(id, _)| id)
    }

    pub(super) fn add(&mut self, id: u32, key: &str) {
        self.own.push((id, key.to_owned()));
        self.unsaved |= self.places.take(key);
        self.lay();
    }

    /// App `id` is no more; its place waits for it.
    pub(super) fn remove(&mut self, id: u32) {
        self.own.retain(|&(own, _)| own != id);
        self.lay();
    }

    /// Every tile there is, the home's in order and then each folder's; the number of the folder it
    /// is in, and whether it shows.
    pub(super) fn all(&self) -> Vec<(Tile, Option<u32>, bool)> {
        let Some(grid) = &self.grid else {
            return Vec::new();
        };
        let home = grid.layout.tiles.iter().enumerate();
        let home = home.map(|(at, &tile)| (tile, None, grid.shown.contains(&at)));
        let folders = grid.layout.folders.iter();
        let inside = folders.flat_map(|(number, apps)| {
            let number = *number;
            apps.iter().map(move |&tile| (tile, Some(number), false))
        });
        home.chain(inside).collect()
    }

    /// What the title made for its app `tile`.
    pub(super) fn cell(&self, tile: Tile) -> Option<Cell> {
        let Tile::Title(title) = tile else {
            return None;
        };
        let mut cells = self.grid.as_ref()?.board.title.iter();
        cells.find(|c| c.id() == title).copied()
    }

    /// Takes the places kept in the mods folder `mods`.
    pub(super) fn keep_in(&mut self, mods: &Path) {
        let file = places::path(mods);
        let kept = match std::fs::read_to_string(&file) {
            Ok(text) => self
                .places
                .remember(&text)
                .map_err(|why| why.to_string())
                .map(|new| self.unsaved = new),
            Err(why) if why.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(why) => Err(why.to_string()),
        };
        match kept {
            Ok(()) => self.file = Some(file),
            // One that cannot be read is the player's to mend: it is not written over.
            Err(why) => tracing::warn!(
                why,
                "phone: the saved places cannot be read; changes last until the title closes"
            ),
        }
    }

    /// The file to write and its text, when the places changed.
    pub(super) fn unsaved(&mut self) -> Option<(PathBuf, String)> {
        let file = self.file.clone().filter(|_| self.unsaved)?;
        self.unsaved = false;
        let text = self.places.text();
        let text = text.inspect_err(|why| tracing::warn!(%why, "phone: the places are not saved"));
        Some((file, text.ok()?))
    }

    /// The file was not written: the next change writes this one too.
    pub(super) fn not_saved(&mut self) {
        self.unsaved = true;
    }

    pub(super) fn change(&mut self, change: impl FnOnce(&mut Places)) {
        change(&mut self.places);
        self.unsaved = true;
        self.lay();
    }

    fn apps<'a>(&'a self, title: &'a [(u32, bool)], grid: &Grid) -> Apps<'a> {
        Apps {
            title,
            own: &self.own,
            objects: grid.board.slots.len(),
        }
    }

    fn title(grid: &Grid) -> Vec<(u32, bool)> {
        let cells = grid.board.title.iter();
        cells.map(|cell| (cell.id(), cell.enabled())).collect()
    }

    /// The home came up with the grid `board`, its tiles named `names`; or went.
    pub(super) fn set_grid(&mut self, grid: Option<(Board, Vec<String>)>) {
        self.grid = grid.map(|(board, names)| Grid {
            board,
            names,
            layout: Layout::default(),
            top: 0,
            shown: 0..0,
            stuck: false,
        });
        self.lay();
    }

    /// The grid is as `board` says now; when not `all` of it was done, it stays so.
    pub(super) fn arranged(&mut self, board: Board, all: bool) {
        if let Some(grid) = &mut self.grid {
            grid.board = board;
            grid.stuck = !all;
        }
    }

    fn lay(&mut self) {
        let Some(grid) = &self.grid else { return };
        let layout = self.apps(&Self::title(grid), grid).lay(&self.places);
        if let Some(grid) = &mut self.grid {
            grid.layout = layout;
        }
        self.look(None);
    }

    /// Has the grid show the rows it does, as far as there are, or those nearest with `tile`.
    fn look(&mut self, tile: Option<Tile>) {
        let Some(grid) = &self.grid else { return };
        let title = Self::title(grid);
        let (apps, tiles) = (self.apps(&title, grid), &grid.layout.tiles);
        let top = apps.top(tiles, grid.top, tile);
        let shown = apps.shown(tiles, top);
        if let Some(grid) = &mut self.grid {
            (grid.top, grid.shown) = (top, shown);
        }
    }

    /// What of the home shows; nothing while that cannot be changed.
    pub(super) fn rows(&self) -> Rows {
        let grid = self.grid.as_ref().filter(|g| !g.stuck);
        grid.map_or(Rows::default(), |grid| Rows {
            tiles: grid.shown.len(),
            above: grid.shown.start > 0,
            below: grid.shown.end < grid.layout.tiles.len(),
        })
    }

    /// Has the grid show `tile`; its place there.
    pub(super) fn show(&mut self, tile: Tile) -> Option<usize> {
        self.look(Some(tile));
        let mut tiles = self.grid.as_ref()?.tiles().iter();
        tiles.position(|&t| t == tile)
    }

    /// Shows one more row under the ones that show, or over them, for the arrows `asked`. The answer
    /// is where the focus goes from `slot`: up or down a row, to the last tile when that row is too
    /// short, or to the tile before or after.
    pub(super) fn scroll(&mut self, asked: u8, slot: usize) -> Option<usize> {
        let rows = self.rows();
        let down = asked & DOWN != 0 || asked & (UP | RIGHT) == RIGHT;
        let by = if asked & (UP | DOWN) != 0 { COLUMNS } else { 1 };
        let grid = self.grid.as_mut()?;
        let was = grid.shown.start + slot;
        let to = if down && rows.below {
            grid.top += 1;
            was + by
        } else if !down && rows.above {
            grid.top -= 1;
            was.saturating_sub(by)
        } else {
            return None;
        };
        self.look(None);
        let shown = &self.grid.as_ref()?.shown;
        let slot = to.saturating_sub(shown.start);
        Some(slot.min(shown.len().saturating_sub(1)))
    }

    /// The objects of the title's apps that do not show: where they are in the grid's storage, the
    /// ids of the tiles they show or last did, and whether those had a mark.
    pub(super) fn inside(&self) -> Vec<(usize, u32, bool)> {
        let Some(Grid { board, .. }) = &self.grid else {
            return Vec::new();
        };
        let slots = board.slots.iter().enumerate();
        slots
            .filter(|(at, slot)| {
                let other = |t: usize| slot.cell.id() != board.title[t].id();
                slot.title.is_some_and(|t| *at >= board.shown || other(t))
            })
            .map(|(at, slot)| (at, slot.cell.id(), slot.cell.dot()))
            .collect()
    }

    /// The same of the title's apps that show.
    pub(super) fn outside(&self) -> Vec<(usize, u32, bool)> {
        let Some(Grid { board, .. }) = &self.grid else {
            return Vec::new();
        };
        let slots = board.slots.iter().take(board.shown).enumerate();
        slots
            .filter(|(_, slot)| {
                let own = |t: usize| slot.cell.id() == board.title[t].id();
                slot.title.is_some_and(own)
            })
            .map(|(at, slot)| (at, slot.cell.id(), slot.cell.dot()))
            .collect()
    }

    /// The script changed the mark of the object at `at`: that of the app it was made for, whatever
    /// tile it shows.
    pub(super) fn set_dot(&mut self, at: usize, dot: bool) {
        if let Some(Grid { board, .. }) = &mut self.grid
            && let Some(slot) = board.slots.get_mut(at)
        {
            slot.cell.set_dot(dot);
            if let Some(title) = slot.title {
                board.title[title].set_dot(dot);
            }
        }
    }

    /// None while there is no grid that can be changed.
    pub(super) fn wanted(&self) -> Option<Wanted> {
        let grid = self.grid.as_ref().filter(|g| !g.stuck)?;
        let tiles = grid.tiles().iter().map(|&tile| {
            let Tile::Folder(number) = tile else {
                return (tile, None);
            };
            let look = self.places.folder(number).map(|f| f.setup.icon);
            (tile, Some((look.unwrap_or_default(), self.marked(tile))))
        });
        Some(Wanted {
            tiles: tiles.collect(),
            board: grid.board.clone(),
        })
    }

    /// The tile of id `id` that shows.
    pub(super) fn tile(&self, id: u32) -> Option<Tile> {
        let tiles = self.grid.as_ref()?.tiles().iter();
        tiles.copied().find(|&tile| match tile {
            Tile::Title(t) | Tile::App(t) => t == id,
            Tile::Folder(number) => folder_id(number) == id,
        })
    }

    /// The title's app the home names, when it shows: by its text `label`, or by its `name` when the
    /// title names it by another text. Of several, `last` if it is one.
    pub(super) fn named(&self, label: u32, name: Option<&str>, last: Option<u32>) -> Option<Tile> {
        let grid = self.grid.as_ref()?;
        let cells = grid.board.title.iter().zip(&grid.names);
        let on = |id| grid.tiles().contains(&Tile::Title(id));
        let cells = cells.filter(|(cell, _)| on(cell.id()));
        let find = |fits: &dyn Fn(&Cell, &str) -> bool| {
            let mut found = cells.clone().filter(|(cell, name)| fits(cell, name));
            let first = found.clone().next()?.0.id();
            let last = found.find(|(cell, _)| Some(cell.id()) == last);
            Some(Tile::Title(last.map_or(first, |(cell, _)| cell.id())))
        };
        find(&|cell, _| label != 0 && cell.label() == label)
            .or_else(|| find(&|_, known| Some(known) == name))
    }

    /// The app `app` as a folder shows it.
    pub(super) fn entry(&self, app: Tile) -> Option<Entry> {
        match app {
            Tile::Title(id) => {
                let grid = self.grid.as_ref()?;
                let at = grid.board.title.iter().position(|c| c.id() == id)?;
                let cell = grid.board.title[at];
                Some(Entry {
                    app,
                    name: grid.names[at].clone(),
                    icon: Picture::Title(cell.icon()),
                    enabled: cell.enabled(),
                })
            }
            Tile::App(id) => Some(Entry {
                app,
                name: super::name_of(id),
                icon: super::apps::face(id),
                enabled: super::apps::does(id).is_some_and(|(_, locked)| !locked),
            }),
            Tile::Folder(_) => None,
        }
    }

    /// Every tile of the home, for the phone on its side.
    pub(super) fn items(&self) -> Vec<Item> {
        let tiles = self.grid.iter().flat_map(|g| &g.layout.tiles);
        let item = |&tile: &Tile| {
            let entry = match tile {
                Tile::Folder(number) => {
                    let folder = self.places.folder(number)?;
                    Entry {
                        app: tile,
                        name: folder.name().to_owned(),
                        icon: Picture::Own(Arc::new(folder.setup.icon.icon())),
                        enabled: true,
                    }
                }
                _ => self.entry(tile)?,
            };
            let locked = matches!(tile, Tile::App(_)) && !entry.enabled && !self.locked.is_empty();
            let says = locked.then(|| self.locked.clone());
            let mark = self.marked(tile);
            Some(Item { entry, says, mark })
        };
        tiles.filter_map(item).collect()
    }

    /// Whether `tile` has the mark of something new, or an app in it does.
    fn marked(&self, tile: Tile) -> bool {
        match tile {
            Tile::App(id) => super::apps::marked(id),
            Tile::Title(_) => self.cell(tile).is_some_and(|c| c.dot()),
            Tile::Folder(number) => {
                let mut folders = self.grid.iter().flat_map(|g| &g.layout.folders);
                let inside = folders.find(|(n, _)| *n == number);
                inside.is_some_and(|(_, apps)| apps.iter().any(|&app| self.marked(app)))
            }
        }
    }

    /// The folders on the grid as their windows show them.
    pub(super) fn windows(&self) -> Vec<Window> {
        let folders = self.grid.iter().flat_map(|g| &g.layout.folders);
        folders
            .filter_map(|(number, apps)| {
                let folder = self.places.folder(*number)?;
                let entries = apps.iter().filter_map(|&app| self.entry(app)).collect();
                let name = folder.name().to_owned();
                Some(Window::new(*number, name, folder.setup.clone(), entries))
            })
            .collect()
    }

    /// Where `app` is and could go.
    pub(super) fn targets(&self, app: Tile) -> Vec<Target> {
        let Some(grid) = &self.grid else {
            return Vec::new();
        };
        let here = grid.layout.place(app);
        let folders = grid.layout.folders.iter().filter_map(|&(number, _)| {
            let name = self.places.folder(number)?.name();
            Some((Place::Folder(number), name.to_owned()))
        });
        [(Place::Home, "Home Screen".to_owned())]
            .into_iter()
            .chain(folders)
            .chain([(Place::NewFolder, "New Folder".to_owned())])
            .map(|(place, name)| Target {
                place,
                name,
                state: if here == Some(place) {
                    State::Here
                } else {
                    State::Free
                },
            })
            .collect()
    }

    /// Moves `app` to `to`; where it is then, or none when it did not move. The app or its new
    /// folder shows then.
    pub(super) fn put(&mut self, app: Tile, to: Place) -> Option<Place> {
        let grid = self.grid.as_ref()?;
        let title = Self::title(grid);
        let new = self.apps(&title, grid).moved(&self.places, app, to)?;
        self.change(|places| *places = new);
        let place = self.grid.as_ref()?.layout.place(app)?;
        let shown = match place {
            Place::Folder(number) if to == Place::NewFolder => Some(Tile::Folder(number)),
            Place::Home => Some(app),
            _ => None,
        };
        self.look(shown);
        Some(place)
    }

    /// Takes folder `number` away, its apps back on the home.
    pub(super) fn remove_folder(&mut self, number: u32) {
        self.change(|places| *places = places.without(number));
    }
}
