//! The photo that is open, with the phone on its side. The title has two pictures of each photo, a
//! square one and one of the whole screen, and its gallery shows the square: the other one takes its
//! place there as soon as the title has loaded it.

use std::sync::Mutex;

use super::super::lock;
use super::title::{self, Fault, Title};
use crate::mods::natives;

/// An image: the picture it shows, which is in a dictionary under a name.
pub(super) const IMAGE: usize = 0x619_DBA0;
const DICTIONARY: u64 = 0x188;
const NAME: u64 = 0x190;
/// One of an image's values changed: (the image, the value's name).
pub(super) const CHANGED: usize = 0x22C_A4F0;
static NAME_CHANGED: u32 = 0x5AAE_9029;

/// The title's list of the pictures it has of photos: how many, and for each the photo's number and
/// what it is.
const COUNT: usize = 0x78C_DB80;
const LIST: usize = 0x78C_CE70;
/// Finds one in it.
pub(super) const FIND: usize = 0x28B_E600;
pub(super) const FIND_BYTES: [u8; 23] = [
    0x8B, 0x05, 0x7A, 0xF5, 0x00, 0x05, 0x48, 0x85, 0xC0, 0x74, 0x3F, 0x45, 0x84, 0xC0, 0x74, 0x1E,
    0x4C, 0x8D, 0x05, 0x59, 0xE8, 0x00, 0x05,
];
const ROOM: u32 = 128;
const IS_SQUARE: u32 = 0x800;

/// The title's natives for them: (the photo's number, whether the square one).
const PICTURE_OF: u64 = 0x0DD9_4444_C5DC_A0B1;
const LOAD: u64 = 0x38CD_AD58_BEC8_05F2;
const LOADING: u64 = 0x3A44_BF3B_9E82_47F2;
const LET_GO: u64 = 0xC009_4294_0C16_01B1;

/// The dictionary of a picture, and its name in there.
type Picture = (u64, u32);

/// The photo that is open.
#[derive(Clone, Copy)]
struct Photo {
    square: Picture,
    /// Its number and its wide picture, if it has one: the title was asked to load that.
    wide: Option<(u32, Picture)>,
}

/// What the title has of photos.
trait Photos {
    fn numbers(&self) -> Vec<u32>;
    fn picture(&self, photo: u32, square: bool) -> Option<Picture>;
    /// Has the title load the wide picture of a `photo`, until it is let go.
    fn load(&self, photo: u32);
    fn loaded(&self, photo: u32) -> bool;
    fn let_go(&self, photo: u32);
}

static OPEN: Mutex<Option<Photo>> = Mutex::new(None);

/// The gallery shows the photo in `image`, or none: wide for a phone on its `side`. On the script
/// thread, each frame.
pub(super) fn show(t: Title, image: Option<u64>, side: bool) -> Result<(), Fault> {
    let shown = image.and_then(|at| title::read(at + DICTIONARY).zip(title::read(at + NAME)));
    let next = next(&mut lock(&OPEN), shown, side, &t);
    let Some((image, (dictionary, name))) = image.zip(next) else {
        return Ok(());
    };
    t.lock()?;
    let written = title::write(image + DICTIONARY, dictionary) && title::write(image + NAME, name);
    let changed = match written {
        true => t.changed(CHANGED, image, (&raw const NAME_CHANGED) as u64),
        false => Ok(()),
    };
    t.unlock()?;
    changed
}

/// The picture to show in place of the one that is `shown`, if another; `open` is the photo it was
/// of, and is of from now on.
fn next(
    open: &mut Option<Photo>,
    shown: Option<Picture>,
    side: bool,
    photos: &impl Photos,
) -> Option<Picture> {
    let Some(shown) = shown.filter(|_| side) else {
        // The phone is upright again, or the photo is closed.
        let photo = open.take()?;
        let (number, wide) = photo.wide?;
        photos.let_go(number);
        return (shown == Some(wide)).then_some(photo.square);
    };
    let was = open.and_then(|photo| photo.wide);
    if was.is_some_and(|(_, wide)| shown == wide) {
        return None;
    }
    if open.is_some_and(|photo| shown == photo.square) {
        return was.and_then(|(number, wide)| photos.loaded(number).then_some(wide));
    }
    *open = Some(find(shown, photos));
    if let Some((number, _)) = was {
        photos.let_go(number);
    }
    None
}

/// The photo with the `square` picture.
fn find(square: Picture, photos: &impl Photos) -> Photo {
    let numbers = photos.numbers().into_iter();
    let wide = numbers
        .filter(|&number| photos.picture(number, true) == Some(square))
        .find_map(|number| Some((number, photos.picture(number, false)?)));
    if let Some((number, _)) = wide {
        photos.load(number);
    }
    Photo { square, wide }
}

impl Photos for Title {
    fn numbers(&self) -> Vec<u32> {
        let at = |rva: usize| (self.base + rva) as u64;
        let count = title::read::<u32>(at(COUNT)).filter(|&count| count <= ROOM);
        (0..count.unwrap_or(0))
            .filter_map(|i| title::read::<[u32; 2]>(at(LIST) + 8 * u64::from(i)))
            .filter(|[_, is]| is & IS_SQUARE != 0)
            .map(|[number, _]| number)
            .collect()
    }

    fn picture(&self, photo: u32, square: bool) -> Option<Picture> {
        let [dictionary, name] = native(PICTURE_OF, photo, square)?;
        Some((dictionary, name as u32))
    }

    fn load(&self, photo: u32) {
        native(LOAD, photo, false);
    }

    fn loaded(&self, photo: u32) -> bool {
        native(LOADING, photo, false).is_some_and(|[left, _]| left as u32 == 0)
    }

    fn let_go(&self, photo: u32) {
        native(LET_GO, photo, false);
    }
}

fn native(hash: u64, photo: u32, square: bool) -> Option<[u64; 2]> {
    natives::call(hash, &[photo.into(), square.into()]).map(|[a, b, ..]| [a, b])
}
