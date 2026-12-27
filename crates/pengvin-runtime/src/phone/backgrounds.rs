//! The pictures that can be behind a folder or the phone's home screen: the title's own, read from
//! its store of UI pictures, and the player's.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use image::imageops::{self, FilterType};
use image::{ImageBuffer, Rgba, RgbaImage};
use pengvin_formats::ttpf::{self, Store};

use super::draw::GROUND;
use super::lock;
use super::places::View;
use super::{Icon, files};

/// Where the store is in the title's folder.
const STORE: [&str; 4] = ["data", "ttdb", "ui", "ttdb_ui.ttpf"];
/// The title numbers them from 1.
const MOST: u32 = 99;

static FOLDER: OnceLock<PathBuf> = OnceLock::new();
static SHELF: OnceLock<Option<Shelf>> = OnceLock::new();

/// The most small pictures kept: a few pages of them.
const MOST_SMALL: usize = 48;

/// The title's backgrounds.
pub(super) struct Shelf {
    store: Store<File>,
    pub names: Vec<String>,
}

/// A picture, wherever it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Behind {
    /// The title's, by its key.
    Title(u64),
    /// The player's, by its file.
    File(String),
}

/// The title's folder is `title`.
pub(super) fn start(title: &Path) {
    let _ = FOLDER.set(title.to_owned());
}

/// The title's backgrounds, found at the first call since [`start`]; none before it, or when the
/// store cannot be read.
pub(super) fn shelf() -> Option<&'static Shelf> {
    shelf_of(&FOLDER, &SHELF)
}

fn shelf_of<'a>(
    folder: &OnceLock<PathBuf>,
    shelf: &'a OnceLock<Option<Shelf>>,
) -> Option<&'a Shelf> {
    // The folder is first drawn as apps are added, which can be before the title's is known.
    let title = folder.get()?;
    let find = || {
        let found = Shelf::open(title);
        match &found {
            Ok(shelf) => {
                tracing::info!(count = shelf.names.len(), "phone: backgrounds found");
            }
            Err(why) => tracing::warn!(why, "phone: the title's backgrounds are not there"),
        }
        found.ok()
    };
    shelf.get_or_init(find).as_ref()
}

/// The file at `parts` in `folder`, whatever the case of its names.
fn file_in(folder: &Path, parts: &[&str]) -> Option<PathBuf> {
    parts.iter().try_fold(folder.to_owned(), |at, part| {
        let exact = at.join(part);
        if exact.exists() {
            return Some(exact);
        }
        let mut entries = std::fs::read_dir(&at).ok()?.flatten();
        entries
            .find(|e| e.file_name().eq_ignore_ascii_case(part))
            .map(|e| e.path())
    })
}

impl Shelf {
    fn open(title: &Path) -> Result<Self, String> {
        let path = file_in(title, &STORE).ok_or("no such file")?;
        let file = File::open(path).map_err(|why| why.to_string())?;
        let store = Store::open(file).map_err(|why| why.to_string())?;
        let names = (1..=MOST)
            .map(|n| format!("phone_home_background_{n:02}"))
            .filter(|name| store.reads(ttpf::name_hash(name)))
            .collect();
        Ok(Self { store, names })
    }

    /// The name to keep the picture of `key` by when it can be a background but is not among
    /// [`Shelf::names`]: the title has at least one that is not numbered like them.
    pub(super) fn other(&self, key: u64) -> Option<String> {
        let (width, height) = self.store.size(key)?;
        let known = self.names.iter().any(|name| key_of(name) == key);
        let fits = height >= 512 && height > width && self.store.reads(key);
        (!known && fits).then(|| format!("{key:#x}"))
    }

    fn picture(&self, key: u64) -> Result<Icon, ttpf::Error> {
        self.store.picture(key).map(|p| Icon {
            width: p.width,
            height: p.height,
            rgba: p.rgba,
        })
    }
}

/// The key of the title's picture `name`, which is the key itself for one that has no name.
pub(super) fn key_of(name: &str) -> u64 {
    let key = name.strip_prefix("0x");
    let key = key.and_then(|key| u64::from_str_radix(key, 16).ok());
    key.unwrap_or_else(|| ttpf::name_hash(name))
}

/// The whole picture, read now; the last one read is kept.
pub(super) fn source(behind: &Behind) -> Option<Arc<Icon>> {
    let mut last = lock(&LAST);
    if let Some((_, picture)) = last.as_ref().filter(|(of, _)| of == behind) {
        return picture.clone();
    }
    *last = None;
    let picture = match behind {
        Behind::Title(key) => title(*key),
        Behind::File(name) => files::picture(name),
    };
    let picture = picture.map(Arc::new);
    *last = Some((behind.clone(), picture.clone()));
    picture
}

/// The title's picture of `key`.
pub(super) fn title(key: u64) -> Option<Icon> {
    let warn = |why: &ttpf::Error| {
        tracing::warn!(key = format_args!("{key:#x}"), %why, "phone: a picture of the title's cannot be shown");
    };
    shelf()?.picture(key).inspect_err(warn).ok()
}

type Made = (Behind, Option<Arc<Icon>>);
type Small = (Behind, (u32, u32), Option<Arc<Icon>>);
/// The last picture read whole, and the small ones, the latest last.
static LAST: Mutex<Option<Made>> = Mutex::new(None);
static SMALL: Mutex<Vec<Small>> = Mutex::new(Vec::new());

/// The small picture of `behind` in `size`; `None` while [`make_small`] has not made it.
pub(super) fn small(behind: &Behind, size: (u32, u32)) -> Option<Option<Arc<Icon>>> {
    let small = lock(&SMALL);
    let found = small.iter().find(|(of, s, _)| of == behind && *s == size);
    found.map(|(.., icon)| icon.clone())
}

pub(super) fn make_small(behind: &Behind, size: (u32, u32)) {
    let made = source(behind).map(|p| Arc::new(backdrop(&p, size, View::default())));
    let mut small = lock(&SMALL);
    if small.len() >= MOST_SMALL {
        small.remove(0);
    }
    small.push((behind.clone(), size, made));
}

/// Forgets the player's files, which can have changed.
pub(super) fn forget_files() {
    let file = |of: &Behind| matches!(of, Behind::File(_));
    let mut small = lock(&SMALL);
    small.retain(|(of, ..)| !file(of));
    drop(small);
    let mut last = lock(&LAST);
    last.take_if(|(of, _)| file(of));
}

/// The part `view` of `picture`, scaled to fill `size`; zoomed out past its sides, all of it with
/// nothing round it.
pub(super) fn cover(picture: &Icon, size: (u32, u32), view: View) -> Icon {
    let (width, height) = size;
    let from = (picture.width, picture.height);
    let mut made = RgbaImage::new(width, height);
    let whole = ImageBuffer::<Rgba<u8>, &[u8]>::from_raw(from.0, from.1, &picture.rgba);
    if let Some(whole) = whole {
        let part =
            |side: u32, by: u32, over: u32| u64::from(side) * u64::from(by) / u64::from(over);
        // Of a side of the picture and of the place: how much is seen, from where, and how large.
        // The most of the picture that has the shape of `size` is what no zoom shows.
        let fit = |side: u32, most: u64, place: u32, at: u8| {
            let zoom = u64::from(view.zoom.max(View::LEAST));
            let wanted = u64::from(side).min(most).max(1) * 100 / zoom;
            let wanted = wanted.max(1);
            let seen = wanted.min(side.into()) as u32;
            let large = (u64::from(place) * u64::from(seen) / wanted).max(1) as u32;
            let from = part(side - seen, at.into(), 100) as u32;
            (seen, from, large, part(place - large, at.into(), 100))
        };
        let (seen_x, x, large_x, left) = fit(from.0, part(from.1, width, height), width, view.x);
        let (seen_y, y, large_y, top) = fit(from.1, part(from.0, height, width), height, view.y);
        let cut = imageops::crop_imm(&whole, x, y, seen_x, seen_y);
        let scaled = imageops::resize(&*cut, large_x, large_y, FilterType::Triangle);
        imageops::replace(&mut made, &scaled, left as i64, top as i64);
    }
    Icon {
        width,
        height,
        rgba: made.into_raw(),
    }
}

/// The same with the color of the picture's edge where there is nothing of it.
pub(super) fn backdrop(picture: &Icon, size: (u32, u32), view: View) -> Icon {
    let ground = edge(picture);
    let mut made = cover(picture, size, view);
    for [rgb @ .., a] in made.rgba.as_chunks_mut::<4>().0 {
        let over = u32::from(std::mem::replace(a, 255));
        for (c, ground) in rgb.iter_mut().zip(ground) {
            *c = ((u32::from(*c) * over + u32::from(ground) * (255 - over)) / 255) as u8;
        }
    }
    made
}

/// The color the edge of `picture` has on the whole, the windows' own when it is mostly clear.
fn edge(picture: &Icon) -> [u8; 3] {
    let (width, height) = (picture.width as usize, picture.height as usize);
    let (mut sum, mut all, mut count) = ([0u64; 3], 0, 0);
    for (i, &[r, g, b, a]) in picture.rgba.as_chunks::<4>().0.iter().enumerate() {
        let (x, y) = (i % width, i / width);
        if x == 0 || y == 0 || x + 1 == width || y + 1 == height {
            for (sum, c) in sum.iter_mut().zip([r, g, b]) {
                *sum += u64::from(c) * u64::from(a);
            }
            all += u64::from(a);
            count += 255;
        }
    }
    if all * 2 <= count {
        return GROUND;
    }
    sum.map(|sum| (sum / all) as u8)
}

/// [`cover`] for one of the title's in the picture of a phone on its side: a pixel of the title's is
/// wider than it is high.
pub(super) fn cover_on_side(picture: &Icon, size: (u32, u32), view: View) -> Icon {
    const WIDER: f32 = (78.4 / 512.0) / (137.4 / 1024.0);
    let (width, height) = size;
    let tall = (height as f32 * WIDER).round() as u32;
    let cut = cover(picture, (width, tall), view);
    let cut = ImageBuffer::<Rgba<u8>, _>::from_raw(width, tall, cut.rgba);
    let rgba = cut.map_or_else(Vec::new, |cut| {
        imageops::resize(&cut, width, height, FilterType::Triangle).into_raw()
    });
    Icon {
        width,
        height,
        rgba,
    }
}
