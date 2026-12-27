//! What changes in the pages of the title's phone apps when the phone is on its side, but for the
//! width, which the title gives them itself. Found in the title 1.0.2.1's own layout.

use super::{ASKED, GOES, MARGINS, MOST};
use crate::phone::title;

/// The way from a page down to an element: which one of those it holds, each time.
pub(super) type Way = &'static [u8];
/// All of them, as the rows of a list.
pub(super) const EACH: u8 = 0xFF;
/// What changes in a page: the ways to its elements, and what each gets.
pub(super) type Sets = [(Way, Set)];

/// The size of the pages on the phone's side.
const W: f32 = super::DESIGN[1];
const H: f32 = super::DESIGN[0];
/// No limit, and as much as it needs.
const NONE: f32 = -1.0;
const AUTO: f32 = 0.0;

/// Where an element goes in more room than it needs: at its start, in its middle, at its end, or
/// over all of it.
const START: u32 = 0;
const MIDDLE: u32 = 1;
const END: u32 = 2;
const FILL: u32 = 3;

/// A value of an element, on an upright phone and on one on its side.
#[derive(Clone, Copy, Debug)]
pub(super) enum Set {
    /// Left, top, right, bottom.
    Margins([[f32; 4]; 2]),
    /// Its size at most.
    Most([[f32; 2]; 2]),
    /// Its size.
    Asked([[f32; 2]; 2]),
    /// Where it goes, across and down.
    Goes([[u32; 2]; 2]),
    /// How much of a rectangle's color covers what is behind, in percent.
    Filled([u8; 2]),
}

use Set::{Asked, Filled, Goes, Margins, Most};

/// What a rectangle is painted with, the color in that, and how much of it covers.
const PAINT: u64 = 0x170;
const COLOR: u64 = 0x8;
const COVERS: u64 = 0xC;

fn covers(at: u64) -> Option<u64> {
    let color = title::read::<u64>(at + PAINT).and_then(|fill| title::read::<u64>(fill + COLOR))?;
    Some(color + COVERS)
}

impl Set {
    /// Whether the element `at` has the value for a phone on its `side`, or upright.
    pub(super) fn is(self, at: u64, side: bool) -> bool {
        let i = usize::from(side);
        match self {
            Margins(to) => title::read(at + MARGINS) == Some(to[i]),
            Most(to) => title::read(at + MOST) == Some(to[i]),
            Asked(to) => title::read(at + ASKED) == Some(to[i]),
            Goes(to) => title::read(at + GOES) == Some(to[i]),
            Filled(to) => covers(at).and_then(title::read) == Some(to[i]),
        }
    }

    /// Gives it that value; under the lock of the title's interface.
    pub(super) fn write(self, at: u64, side: bool) -> bool {
        let i = usize::from(side);
        match self {
            Margins(to) => title::write(at + MARGINS, to[i]),
            Most(to) => title::write(at + MOST, to[i]),
            Asked(to) => title::write(at + ASKED, to[i]),
            Goes(to) => title::write(at + GOES, to[i]),
            Filled(to) => covers(at).is_some_and(|at| title::write(at, to[i])),
        }
    }
}

pub(super) const NO_MARGINS: [f32; 4] = [0.0; 4];
/// The heading of a list starts where the rows do: a text narrower than its room goes in its middle.
const HEADING: Set = Most([[800.0, NONE], [W, NONE]]);
/// The shade behind a sheet covers the screen.
const SHADE: Set = Asked([[864.0, W], [W, W]]);

/// PengVIn's own home on its side covers this one: the wallpaper alone is left of it, as large as
/// there, for when an app goes before that is back.
const HOME: &Sets = &[
    (&[2, 1], Margins([NO_MARGINS, [0.0, OVER, 0.0, OVER]])),
    (&[2, 2], GONE),
    (&[2, 3], GONE),
    (
        &[2, 4],
        Margins([[64.0, 0.0, 64.0, 0.0], [64.0, 2.0 * W, 64.0, -2.0 * W]]),
    ),
    (&[2, 5], GONE),
];
/// What is not to be seen of an upright picture as wide as the screen, above and below.
const OVER: f32 = (H - W * W / H) / 2.0;
const GONE: Set = Margins([NO_MARGINS, [0.0, 2.0 * W, 0.0, -2.0 * W]]);

const PHONE: &Sets = &[(&[0, 2, 0, EACH, 0], HEADING), (&[0, 3, 0], SHADE)];

const CONTACTS: &Sets = &[
    (&[0, 2, 0, EACH, 0], HEADING),
    // The letters.
    (&[0, 5], Asked([[864.0, 96.0], [W, 96.0]])),
    (&[0, 6, 0], SHADE),
];

const OPTIONS: &Sets = &[(&[0, 0], SHADE)];

const REMINDERS: &Sets = &[(&[0, 5, 0, EACH], Asked([[800.0, AUTO], [1472.0, AUTO]]))];

const RYDEME: &Sets = &[(&[2, 0, EACH], Asked([[784.0, AUTO], [1456.0, AUTO]]))];

/// The card on the left, what to do with it on the right.
const ACCOUNT: &Sets = &[
    (
        &[1, 2],
        Margins([[40.0, 40.0, 40.0, 0.0], [40.0, 40.0, 776.0, 0.0]]),
    ),
    (&[1, 3], Margins([NO_MARGINS, [800.0, 0.0, 0.0, 0.0]])),
    (&[1, 3], Goes([[FILL, END], [FILL, FILL]])),
];

/// As in [`ACCOUNT`]; the buttons were in a row of their own below.
const AMOUNT: &Sets = &[
    // The bar beside what scrolls.
    (
        &[1, 0],
        Margins([[0.0, 40.0, 0.0, 40.0], [0.0, 40.0, 736.0, 40.0]]),
    ),
    (&[1, 1], Margins([[40.0; 4], [40.0, 40.0, 776.0, 40.0]])),
    (&[1, 3], BUTTONS),
];
/// Up from that row to the top.
const BUTTONS: Set = Margins([NO_MARGINS, [800.0, -736.0, 0.0, 0.0]]);

/// As in [`AMOUNT`]: the mascot and the goal on the left.
const SAVINGS: &Sets = &[
    (&[1, 1, 0], GOAL),
    (&[1, 1, 1], GOAL),
    // The mascot is of one size: what is empty round it goes.
    (
        &[1, 1, 1, 0, 0],
        Margins([[16.0, 0.0, 16.0, 0.0], [16.0, -66.0, 16.0, -58.0]]),
    ),
    (
        &[1, 1, 1, 0, 1, 1],
        Margins([[32.0, 48.0, 32.0, 48.0], [32.0, 36.0, 32.0, 36.0]]),
    ),
    (&[1, 1, 2], BUTTONS),
];
const GOAL: Set = Margins([NO_MARGINS, [0.0, 0.0, 768.0, -40.0]]);

/// Less room is left free under the list: the player's own part shows with the first workout.
const FITNESS: &Sets = &[(
    &[1, 0],
    Margins([[0.0, 0.0, 0.0, 160.0], [0.0, 0.0, 0.0, 40.0]]),
)];

/// All of it on one screen: the days and the sun beside the temperature, the hours below.
const WEATHER: &Sets = &[
    // The light part ends where the hours begin.
    (&[0, 2, 1], Margins([NO_MARGINS, [0.0, 0.0, 0.0, 30.0]])),
    // The picture of the sky.
    (
        &[0, 2, 4],
        Margins([[0.0, 0.0, 8.0, 0.0], [0.0, 0.0, 740.0, 0.0]]),
    ),
    (&[0, 2, 5], Most([[768.0, NONE], [W, NONE]])),
    (&[0, 2, 6], Margins([INSET, [20.0, -70.0, 20.0, 70.0]])),
    (&[0, 2, 7], BESIDE),
    (&[0, 2, 8], BESIDE),
    (&[0, 2, 9], BESIDE),
];
const INSET: [f32; 4] = [20.0, 0.0, 20.0, 0.0];
const BESIDE: Set = Margins([INSET, [760.0, -798.0, 20.0, 798.0]]);

/// A post fits the screen, its words beside its picture, in each of the three tabs.
const FEED: &Sets = &[
    (&[2, 0, 0, 0, EACH], POST),
    (&[2, 0, 0, 0, EACH, 0], PICTURE),
    (&[2, 0, 0, 0, EACH, 0], PICTURE_GOES),
    (&[2, 0, 0, 0, EACH, 0], PICTURE_ROW),
    (&[2, 0, 0, 0, EACH, 1], WORDS),
    (&[2, 1, 0, 0, EACH], POST),
    (&[2, 1, 0, 0, EACH, 0], PICTURE),
    (&[2, 1, 0, 0, EACH, 0], PICTURE_GOES),
    (&[2, 1, 0, 0, EACH, 0], PICTURE_ROW),
    (&[2, 1, 0, 0, EACH, 1], WORDS),
    (&[2, 2, 1, 0, 0, EACH], POST),
    (&[2, 2, 1, 0, 0, EACH, 0], PICTURE),
    (&[2, 2, 1, 0, 0, EACH, 0], PICTURE_GOES),
    (&[2, 2, 1, 0, 0, EACH, 0], PICTURE_ROW),
    (&[2, 2, 1, 0, 0, EACH, 1], WORDS),
];
const POST: Set = Asked([[864.0, 1312.0], [W, 640.0]]);
const PICTURE: Set = Asked([[864.0; 2], [640.0; 2]]);
const PICTURE_GOES: Set = Goes([[MIDDLE, START], [START, START]]);
/// The words' row is 448 below it: it starts beside the picture.
const PICTURE_ROW: Set = Margins([NO_MARGINS, [0.0, 0.0, 0.0, -448.0]]);
const WORDS: Set = Margins([NO_MARGINS, [640.0, -192.0, 0.0, 0.0]]);

const NEWS: &Sets = &[
    (&[1, 1], Goes([[MIDDLE, FILL], [FILL, FILL]])),
    (&[1, 1, 0], Goes([[MIDDLE, START], [FILL, START]])),
    (&[1, 1, 0, EACH], Asked([[768.0, 264.0], [1456.0, 264.0]])),
    // Who wrote it.
    (&[1, 1, 0, EACH, 2, 1], Most([[402.0, NONE], [W, NONE]])),
];

/// The picture on the left, the headline and who published it on the right, the text below them.
const ARTICLE: &Sets = &[
    (&[1, 2, 0], Asked([[768.0, AUTO], [1440.0, AUTO]])),
    (
        &[1, 2, 0, 0],
        Margins([NO_MARGINS, [520.0, 0.0, 0.0, -352.0]]),
    ),
    (&[1, 2, 0, 1, 0], Most([[768.0; 2], [480.0; 2]])),
    (&[1, 2, 0, 1, 0], Goes([[FILL, START], [START, START]])),
    // Its publisher's row ends where the picture does.
    (
        &[1, 2, 0, 1, 0],
        Margins([NO_MARGINS, [0.0, 0.0, 0.0, -96.0]]),
    ),
    (
        &[1, 2, 0, 1, 1],
        Margins([NO_MARGINS, [520.0, 0.0, 0.0, 0.0]]),
    ),
];

/// An album fits the screen, its name beside its picture.
const ALBUMS: &Sets = &[
    (&[1, 0, 0, EACH], Asked([[800.0, 920.0], [1472.0, 744.0]])),
    (
        &[1, 0, 0, EACH, 2],
        Asked([[784.0, 904.0], [1456.0, 728.0]]),
    ),
    (
        &[1, 0, 0, EACH, 2],
        Goes([[MIDDLE, MIDDLE], [MIDDLE, START]]),
    ),
    (
        &[1, 0, 0, EACH, 2],
        Margins([NO_MARGINS, [0.0, 8.0, 0.0, 0.0]]),
    ),
    (
        &[1, 0, 0, EACH, 2, 0],
        Margins([NO_MARGINS, [0.0, 0.0, 0.0, 72.0]]),
    ),
    (&[1, 0, 0, EACH, 2, 1], COVER),
    (&[1, 0, 0, EACH, 2, 2], COVER),
    (&[1, 0, 0, EACH, 2, 3], COVER),
    (
        &[1, 0, 0, EACH, 2, 4],
        Margins([NO_MARGINS, [744.0, -420.0, 0.0, 420.0]]),
    ),
];
const COVER: Set = Margins([NO_MARGINS, [0.0, 0.0, 728.0, 56.0]]);

/// Four pictures in a row.
const ALBUM: &Sets = &[
    (&[1, 2, 0, EACH], Asked([[384.0; 2], [355.0; 2]])),
    (&[1, 2, 0, EACH, 1], Asked([[368.0; 2], [339.0; 2]])),
];

/// The wide picture fills the screen, which is a little higher; its number is over it, beside the
/// button.
const PHOTO: &Sets = &[
    (&[1], Margins([NO_MARGINS, [-6.0, 0.0, -6.0, 0.0]])),
    (&[3, 1], Goes([[MIDDLE, FILL], [END, FILL]])),
    (&[3, 1], Margins([NO_MARGINS, [0.0, 0.0, -16.0, 0.0]])),
    (&[3, 1, 0], Filled([0, 100])),
];

/// The question before a photo goes, as wide as the sheet it is asked from.
const QUESTION: &Sets = &[(&[0, 1], Most([[NONE; 2], [864.0, NONE]]))];

/// Five pictures in a row, each to be seen in full.
const WALLPAPERS: &Sets = &[
    (&[1, 0, 1], Asked([[776.0, AUTO], [1472.0, AUTO]])),
    (&[1, 0, 1, 0, EACH], Asked([[376.0, 656.0], [281.0, 487.0]])),
];

/// What changes in the page with the `name`, the first half of its id.
pub(super) fn changes(name: u32) -> &'static Sets {
    match name {
        super::HOME => HOME,
        0x14EA_8852 => PHONE,
        0x3D00_F793 => CONTACTS,
        0x07D1_BE75 => OPTIONS,
        0xE348_8CBF => REMINDERS,
        0x5E12_D073 => RYDEME,
        0xE974_85B3 => ACCOUNT,
        0x5B4F_0E3F => AMOUNT,
        0x6077_AF84 => SAVINGS,
        0x20F9_B846 => FITNESS,
        0x5AA2_157B => WEATHER,
        0x19DE_C0C6 => FEED,
        0xC978_CB5D => NEWS,
        0xECE9_00EE => ARTICLE,
        0x1817_E2C9 => ALBUMS,
        0x6638_3305 => ALBUM,
        super::PHOTO => PHOTO,
        0x6416_B8F4 => QUESTION,
        super::WALLPAPERS => WALLPAPERS,
        _ => &[],
    }
}
