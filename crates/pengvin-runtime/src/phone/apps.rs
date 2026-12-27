//! The apps mods and PengVIn put on the phone: what each shows, and what choosing it does. Any
//! thread adds, changes and removes them.

use std::collections::HashSet;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard};

use super::folder::Picture;
use super::layout::Tile;
use super::lock;
use super::state::SIDE_ID;
use super::title::{Fault, Title};
use super::{App, Icon, desk, picture, state};

/// The number of the first of their icons.
const FIRST_ICON: u32 = 0x5048_0000;
/// The most icons no app has any more: the title keeps every one, and an app can change its own as
/// often as it likes.
const MOST_LEFT: usize = 128;

/// What an app's tile shows and does.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Listing {
    pub name: String,
    pub face: Face,
    /// It cannot be opened now, and says so.
    pub locked: bool,
    /// The mark of something new.
    pub mark: bool,
    /// The phone is on its side while it is open.
    pub landscape: bool,
    /// The player can turn the phone while it is open.
    pub rotates: bool,
    pub does: Does,
}

/// An app's icon.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Face {
    /// One of the title's.
    #[default]
    Stock,
    Own(Icon),
    /// A picture that is in the title's store already, by its key; and as an icon for where PengVIn
    /// draws it, which finds only the title's own by the key.
    Title(u64, Option<Icon>),
}

/// What an app does once chosen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Does {
    /// It has the phone's screen and the presses.
    #[default]
    Opens,
    /// It draws and reads its input itself; the home waits until it is done.
    Overlays,
    /// It opens the title's app of this id.
    Title(u32),
}

struct Own {
    id: u32,
    app: Arc<dyn App>,
    face: Shown,
    locked: bool,
    mark: bool,
    /// Whether it asks for the phone on its side.
    asks: bool,
    /// Whether the phone is on its side for it.
    landscape: bool,
    rotates: bool,
    does: Does,
}

#[derive(Clone)]
pub(super) enum Shown {
    Stock,
    /// The icon of this place among [`ICONS`].
    Own(usize),
    Title(u64, Option<Arc<Icon>>),
}

impl Shown {
    /// The place of its icon among [`ICONS`], when it has one there.
    fn own(&self) -> Option<usize> {
        match self {
            Shown::Own(at) => Some(*at),
            _ => None,
        }
    }
}

static APPS: Mutex<Vec<Own>> = Mutex::new(Vec::new());
static ICONS: Mutex<Vec<Arc<Icon>>> = Mutex::new(Vec::new());

fn apps() -> MutexGuard<'static, Vec<Own>> {
    lock(&APPS)
}

fn icons() -> MutexGuard<'static, Vec<Arc<Icon>>> {
    lock(&ICONS)
}

fn of<R>(id: u32, f: impl FnOnce(&mut Own) -> R) -> Option<R> {
    apps().iter_mut().find(|a| a.id == id).map(f)
}

/// Keeps `face` for the title; none when its sizes do not hold together or the apps left too many
/// behind.
pub(super) fn keep(face: Face) -> Option<Shown> {
    let icon = match face {
        Face::Stock => return Some(Shown::Stock),
        Face::Title(_, Some(icon)) if !icon.valid() => return None,
        Face::Title(key, icon) => return Some(Shown::Title(key, icon.map(Arc::new))),
        Face::Own(icon) => icon,
    };
    let used: HashSet<usize> = apps().iter().filter_map(|a| a.face.own()).collect();
    let mut icons = icons();
    let at = icons.iter().position(|i| **i == icon).or_else(|| {
        if !icon.valid() || icons.len() - used.len() >= MOST_LEFT {
            return None;
        }
        icons.push(Arc::new(icon));
        Some(icons.len() - 1)
    });
    at.map(Shown::Own)
}

/// Adds `app` to the phone as `listing` says; its id, or none when the phone takes none, `key` is
/// another app's or the icon cannot be shown. `key` is the app's own from run to run: its place is
/// kept by it. Once the title runs only [`super::prepare`] or an earlier app makes room for it.
pub fn add_app(key: &str, listing: Listing, app: Arc<dyn App>) -> Option<u32> {
    // Before its icon is kept: that is for the rest of the run.
    if !super::takes_apps() || desk::desk().id_of(key).is_some() {
        return None;
    }
    let face = keep(listing.face)?;
    let label = super::new_label(&listing.name)?;
    let id = {
        let mut desk = desk::desk();
        if desk.id_of(key).is_some() {
            return None;
        }
        let id = {
            let mut phone = super::phone();
            let phone = phone.get_or_insert_with(state::Phone::new);
            let id = phone.add(label);
            phone.change(id, label, listing.locked);
            id
        };
        apps().push(Own {
            id,
            app,
            face,
            locked: listing.locked,
            mark: listing.mark,
            asks: listing.landscape,
            landscape: listing.landscape,
            rotates: listing.rotates,
            does: listing.does,
        });
        desk.add(id, key);
        id
    };
    super::watch();
    if super::ENDED.load(Ordering::Acquire) {
        remove_app(id);
        return None;
    }
    super::show_changes();
    Some(id)
}

/// Makes app `id` what `listing` says, and `app` the one that is told; false when it is not there or
/// the icon cannot be shown.
pub fn change_app(id: u32, listing: Listing, app: Arc<dyn App>) -> bool {
    let Some((face, label)) = keep(listing.face).zip(super::new_label(&listing.name)) else {
        return false;
    };
    let changed = of(id, |own| {
        own.app = app;
        own.face = face;
        (own.locked, own.mark) = (listing.locked, listing.mark);
        (own.asks, own.rotates) = (listing.landscape, listing.rotates);
        // One the player can turn stays as they have it until it opens again.
        if !own.rotates {
            own.landscape = own.asks;
        }
        own.does = listing.does;
    });
    if changed.is_none() {
        return false;
    }
    super::with(|p| p.change(id, label, listing.locked));
    super::show_changes();
    true
}

/// Locks app `id` or not, and gives it the mark of something new or not.
pub fn mark_app(id: u32, locked: bool, mark: bool) -> bool {
    let was = of(id, |own| {
        let was = (own.locked, own.mark);
        (own.locked, own.mark) = (locked, mark);
        was
    });
    let Some(was) = was else { return false };
    if was != (locked, mark) {
        super::with(|p| {
            let label = p.app(id).map(|a| a.label);
            label.map(|label| p.change(id, label, locked))
        });
        super::show_changes();
    }
    true
}

/// Takes app `id` off the phone, closed if it was open. It is told of nothing once this returns,
/// unless one of its own calls is what removes it.
pub fn remove_app(id: u32) -> bool {
    let gone = {
        let mut apps = apps();
        let at = apps.iter().position(|a| a.id == id);
        at.map(|at| apps.remove(at))
    };
    if gone.is_none() {
        return false;
    }
    super::close_app(id);
    super::with(|p| p.remove(id));
    desk::desk().remove(id);
    super::show_changes();
    super::wait_told(id);
    true
}

/// Forgets every app and what the player changed, for a test.
#[cfg(test)]
pub(super) fn forget() {
    apps().clear();
    icons().clear();
    *desk::desk() = desk::Desk::default();
}

/// The app that has `key`.
pub fn app_of(key: &str) -> Option<u32> {
    desk::desk().id_of(key)
}

pub(super) fn told(id: u32) -> Option<Arc<dyn App>> {
    of(id, |own| Arc::clone(&own.app))
}

/// What app `id` does when it is chosen, and whether it is locked.
pub(super) fn does(id: u32) -> Option<(Does, bool)> {
    of(id, |own| (own.does, own.locked))
}

pub(super) fn marked(id: u32) -> bool {
    of(id, |own| own.mark) == Some(true)
}

/// The icon of app `id` as a folder shows it.
pub(super) fn face(id: u32) -> Picture {
    match of(id, |own| own.face.clone()) {
        Some(Shown::Own(at)) => icons()
            .get(at)
            .map_or(Picture::None, |i| Picture::Own(i.clone())),
        Some(Shown::Title(_, Some(icon))) => Picture::Own(icon),
        Some(Shown::Title(key, None)) => Picture::Title(key),
        Some(Shown::Stock) | None => Picture::None,
    }
}

/// Whether the phone is on its side while app `id` is open.
pub(super) fn landscape(id: u32) -> bool {
    id == SIDE_ID || of(id, |own| own.landscape) == Some(true)
}

/// Whether the player can turn the phone while app `id` is open.
pub(super) fn rotates(id: u32) -> bool {
    id == SIDE_ID || of(id, |own| own.rotates) == Some(true)
}

/// App `id` opens the way round it asks for, or, if the player can turn it, the way they hold the
/// phone, on its `side` or not; whether that is on its side when it last was the other way round.
pub(super) fn opens(id: u32, side: bool) -> Option<bool> {
    let open = |own: &mut Own| {
        let landscape = own.asks || own.rotates && side;
        let was = std::mem::replace(&mut own.landscape, landscape);
        (was != landscape).then_some(landscape)
    };
    of(id, open).flatten()
}

/// Has the phone the other way round while app `id` is open; whether that is on its side. None when
/// it is not the player's to turn any more.
pub(super) fn rotate(id: u32) -> Option<bool> {
    let turn = |own: &mut Own| {
        own.landscape ^= own.rotates;
        own.rotates.then_some(own.landscape)
    };
    of(id, turn).flatten()
}

/// Whether app `id` has a layout for the phone on its side. The title's own all do.
fn has_landscape(id: u32) -> bool {
    let has = |own: &mut Own| own.asks || own.rotates || matches!(own.does, Does::Title(_));
    of(id, has) == Some(true)
}

/// The key of the icon of app `id`, made now if it is not yet; none for a stock one.
pub(super) fn icon(t: Title, id: u32) -> Result<Option<u64>, Fault> {
    of(id, |own| own.face.clone()).map_or(Ok(None), |face| key(t, &face))
}

/// The key of the picture `face` is, made now if it is not yet; none for a stock one.
pub(super) fn key(t: Title, face: &Shown) -> Result<Option<u64>, Fault> {
    match *face {
        Shown::Title(key, _) => Ok(Some(key)),
        Shown::Own(at) => super::picture_of(t, FIRST_ICON + at as u32, || {
            icons().get(at).map(Arc::clone)
        }),
        Shown::Stock => Ok(None),
    }
}

/// A tile of the phone as [`listed`] tells of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Listed {
    pub id: u32,
    pub name: String,
    /// The hash of its name, 0 when it has none.
    pub label: u32,
    /// The key of its picture in the title's store, 0 when it has none yet.
    pub icon: u64,
    /// The id of the folder it is in.
    pub folder: Option<u32>,
    pub kind: Kind,
    /// Whether it can be opened now.
    pub enabled: bool,
    pub mark: bool,
    /// Whether it is on one of the rows that show.
    pub shown: bool,
    /// Whether it has a layout for the phone on its side.
    pub landscape: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Title,
    App,
    Folder,
}

/// What is on the phone while its home is up: the home's tiles in order, then what is in each
/// folder.
pub fn listed() -> Vec<Listed> {
    let desk = desk::desk();
    let list = |(tile, folder, shown): (Tile, Option<u32>, bool)| {
        let (id, kind) = match tile {
            Tile::Title(id) => (id, Kind::Title),
            Tile::App(id) => (id, Kind::App),
            Tile::Folder(number) => (state::folder_id(number), Kind::Folder),
        };
        let cell = desk.cell(tile);
        let entry = desk.entry(tile);
        let own = super::with(|p| p.app(id).map(|a| a.label)).flatten();
        Listed {
            id,
            label: cell.map(|c| c.label()).or(own).unwrap_or(0),
            icon: match entry.as_ref().map(|e| &e.icon) {
                Some(Picture::Title(key)) => *key,
                _ => made(id).unwrap_or(0),
            },
            enabled: entry.as_ref().is_none_or(|e| e.enabled),
            name: entry.map_or_else(|| super::name_of(id), |e| e.name),
            folder: folder.map(state::folder_id),
            kind,
            mark: cell.map_or_else(|| marked(id), |c| c.dot()),
            shown,
            landscape: kind != Kind::App || has_landscape(id),
        }
    };
    desk.all().into_iter().map(list).collect()
}

/// The key of the icon of app `id`, when the title has it.
fn made(id: u32) -> Option<u64> {
    match of(id, |own| own.face.clone())? {
        Shown::Own(at) => picture::key_of(FIRST_ICON + at as u32),
        Shown::Title(key, _) => Some(key),
        Shown::Stock => None,
    }
}
