//! Where every app of the phone goes: on the home, or in which folder; and which of the home's rows
//! are on the grid.

use std::ops::Range;

use super::places::{Place, Places};
use super::{COLUMNS, ROWS};

/// A tile of the grid, or an app in a folder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Tile {
    /// One of the title's own apps, by its id.
    Title(u32),
    /// One of PengVIn's, by its id.
    App(u32),
    /// A folder, by its number.
    Folder(u32),
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct Layout {
    /// The home's tiles, in order.
    pub tiles: Vec<Tile>,
    /// The folders on it and the apps in each, in order.
    pub folders: Vec<(u32, Vec<Tile>)>,
}

/// The apps there are.
#[derive(Clone, Copy, Debug)]
pub(super) struct Apps<'a> {
    /// The title's, in its order, and whether each can be opened.
    pub title: &'a [(u32, bool)],
    /// PengVIn's and their keys.
    pub own: &'a [(u32, String)],
    /// The objects there are for the tiles of the grid.
    pub objects: usize,
}

/// The key the places know the title's app `id` by.
pub(super) fn title_key(id: u32) -> String {
    format!("{TITLE}{id:08x}")
}

const TITLE: &str = "title:";

pub(super) fn is_title_key(key: &str) -> bool {
    key.starts_with(TITLE)
}

impl Apps<'_> {
    pub(super) fn key(&self, tile: Tile) -> Option<String> {
        match tile {
            Tile::Title(id) => Some(title_key(id)),
            Tile::App(id) => self.own.iter().find(|a| a.0 == id).map(|a| a.1.clone()),
            Tile::Folder(_) => None,
        }
    }

    /// The title's apps stay first on the home, then come the player's folders, then PengVIn's.
    pub(super) fn lay(&self, places: &Places) -> Layout {
        let mut own: Vec<&(u32, String)> = self.own.iter().collect();
        own.sort_by_key(|(_, key)| places.rank(key));
        let title = self.title.iter();
        let mut title: Vec<(String, Tile)> = title
            .map(|&(id, _)| (title_key(id), Tile::Title(id)))
            .collect();
        let mut own: Vec<(String, Tile)> = own
            .into_iter()
            .map(|(id, key)| (key.clone(), Tile::App(*id)))
            .collect();
        let mut folders = Vec::new();
        for folder in &places.folders {
            let mut inside = Vec::new();
            for key in &folder.apps {
                for left in [&mut title, &mut own] {
                    if let Some(at) = left.iter().position(|(k, _)| k == key) {
                        inside.push(left.remove(at).1);
                    }
                }
            }
            if !inside.is_empty() {
                folders.push((folder.number, inside));
            }
        }
        let loose = |left: Vec<(String, Tile)>| left.into_iter().map(|(_, tile)| tile);
        let tiles = loose(title)
            .chain(folders.iter().map(|&(number, _)| Tile::Folder(number)))
            .chain(loose(own));
        Layout {
            tiles: tiles.collect(),
            folders,
        }
    }

    /// Which of `tiles` the grid shows when row `top` is its first. The object of a title's app that
    /// cannot be opened stays faded whatever it shows, so it is for that app alone.
    pub(super) fn shown(&self, tiles: &[Tile], top: usize) -> Range<usize> {
        let faded =
            |tile: &Tile| matches!(tile, Tile::Title(id) if self.title.contains(&(*id, false)));
        let all = self.title.iter().filter(|(_, enabled)| !enabled).count();
        let mut left = self.objects.saturating_sub(all);
        let from = (top * COLUMNS).min(tiles.len());
        let fit = tiles[from..]
            .iter()
            .take(ROWS * COLUMNS)
            .take_while(|tile| {
                let own = usize::from(!faded(tile));
                let fits = own <= left;
                left -= own.min(left);
                fits
            });
        from..from + fit.count()
    }

    /// The row to be the grid's first for it to show `tile`, if any, and else rows from `top` on: the
    /// nearest to it, with no more room under the last tile than there must be.
    pub(super) fn top(&self, tiles: &[Tile], top: usize, tile: Option<Tile>) -> usize {
        let last = (0..).find(|&top| self.shown(tiles, top).end == tiles.len());
        let top = top.min(last.unwrap_or(0));
        let Some(at) = tile.and_then(|tile| tiles.iter().position(|&t| t == tile)) else {
            return top;
        };
        let row = at / COLUMNS;
        let mut tops = top.min(row)..row;
        tops.find(|&top| self.shown(tiles, top).contains(&at))
            .unwrap_or(row)
    }

    /// `places` with `app` moved to `to`; none when it is there or cannot go there.
    pub(super) fn moved(&self, places: &Places, app: Tile, to: Place) -> Option<Places> {
        if self.lay(places).place(app)? == to {
            return None;
        }
        places.moved(&self.key(app)?, to)
    }
}

impl Layout {
    /// Where `app` is.
    pub(super) fn place(&self, app: Tile) -> Option<Place> {
        if self.tiles.contains(&app) {
            return Some(Place::Home);
        }
        let mut folders = self.folders.iter();
        folders
            .find(|(_, inside)| inside.contains(&app))
            .map(|&(number, _)| Place::Folder(number))
    }
}
