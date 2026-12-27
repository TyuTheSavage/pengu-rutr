//! The title's own screens on the phone on its side. They are pages of its interface, and one element
//! over them all fits the screen they are made for, of [`DESIGN`], to the phone's. With the width and
//! height of that screen swapped, the title itself lays each page out for a wide one, and the element
//! is turned to match: nothing of theirs is drawn here. What a page has at a fixed size, or below
//! another part, gets its wide values from [`wide`]. The title 1.0.2.1 only; without it they stay
//! upright on the turned phone.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::title::{self, Code, Fault, Title};
use wide::{Set, Sets, changes};

pub(super) mod camera;
mod photo;
mod wide;

/// The second half of the ids of all that is on the phone, and the first of its home's page.
const PHONE: u32 = 0xC44A_10D7;
const HOME: u32 = 0x5A3B_8CC8;
/// The first half of the id of the page with one photo of the gallery, and the way to that there.
const PHOTO: u32 = 0x8115_BEB9;
const PHOTO_IN_IT: wide::Way = &[1];
/// That of the page with the title's own backgrounds, in its settings.
pub(super) const WALLPAPERS: u32 = 0x1E10_B047;
/// The page of the app that names what the player looks at, over the whole screen.
const IDENTIFY: u64 = 0x3E94_443F_85F4_84DE;
/// The first half of the ids of the screen the pages are laid out for, and of what fits it.
const LAID: u32 = 0x84E2_EE52;
const FITS: u32 = 0x9681_A2F0;
/// How far over a page they are at most.
const OVER: usize = 8;

/// An element: what it is in, its id, its margins (left, top, right, bottom), its size at most and as
/// asked for, where it goes in more room than it needs, how much larger it is drawn, how it is turned,
/// in degrees, and how many elements it holds, before where they are.
const PARENT: u64 = 0x70;
const ID: u64 = 0x80;
const MARGINS: u64 = 0x30;
const MOST: u64 = 0x40;
const ASKED: u64 = 0x48;
const GOES: u64 = 0x60;
const SCALE: u64 = 0x110;
const TURNED: u64 = 0x128;
const HOLDS: u64 = 0x16C;
/// More elements than any holds, and deeper than any page goes.
const TOO_MANY: u32 = 1024;
const DEEP: usize = 24;
/// The functions of the class of a text, and of what scrolls.
pub(super) const TEXT: usize = 0x61A_2C90;
pub(super) const SCROLLS: usize = 0x631_1FE0;
/// The way from what scrolls to what it was scrolled to last: where its steps are, and how many.
pub(super) const SHOWS: u64 = 0x2A8;

/// The size the title lays the pages out for, and the phone's screen in pixels.
const DESIGN: [f32; 2] = [864.0, 1536.0];
const SCREEN: [f32; 2] = [super::SCREEN.0 as f32, super::SCREEN.1 as f32];

/// An element's place and size are to be worked out again, with all in it: (the element).
pub(super) const LAY_OUT: usize = 0xCD_CEB0;
/// It is to be drawn anew: (the element, what changed).
pub(super) const DRAW: usize = 0x76_C100;
/// It is to be scrolled to where the way in it leads, as soon as it is laid out: (what scrolls, the
/// way, whether it moves there).
pub(super) const SHOW: usize = 0x2A3_F3B0;
/// Its scale and how it is turned changed.
const SCALE_AND_TURN: u64 = 0x2 | 0x8;
/// So did what a rectangle is painted with.
const PAINTED: u64 = 0x200;
/// A text is to be broken into lines again.
const LINES: u64 = 0x600;
const KNOWN: [Code; 5] = [
    (
        "layout of its interface",
        LAY_OUT,
        &[
            0x56, 0x48, 0x83, 0xEC, 0x20, 0x48, 0x89, 0xCE, 0x48, 0x8B, 0x49, 0x70, 0xBA, 0, 0x0A,
            0, 0,
        ],
    ),
    (
        "drawing of its interface",
        DRAW,
        &[
            0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20, 0x8B, 0x81, 0x4C, 0x01, 0, 0, 0x48, 0x89,
            0xCE, 0x89, 0xD7,
        ],
    ),
    (
        "scrolling of its interface",
        SHOW,
        &[
            0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x44, 0x89,
            0xC3, 0x49, 0x89, 0xD6, 0x48, 0x89, 0xCE,
        ],
    ),
    (
        "pictures of its interface",
        photo::CHANGED,
        &[
            0x56, 0x48, 0x83, 0xEC, 0x30, 0x8B, 0x02, 0x48, 0x89, 0xCE, 0x3D, 0x29, 0x90, 0xAE,
            0x5A,
        ],
    ),
    ("list of photos", photo::FIND, &photo::FIND_BYTES),
];

static READY: AtomicBool = AtomicBool::new(false);
/// [`LAID`] and [`FITS`], 0 before the phone had a page.
static LAYS: AtomicU64 = AtomicU64::new(0);
static FIT: AtomicU64 = AtomicU64::new(0);
/// Whether the pages are laid out for the phone on its side, and whether they were since the start.
static WIDE: AtomicBool = AtomicBool::new(false);
static EVER: AtomicBool = AtomicBool::new(false);

/// Checks what the pages are laid out with; before the title starts.
pub(super) fn install(base: usize) -> Result<(), String> {
    (Title { base }).known(&KNOWN)?;
    READY.store(true, Ordering::Release);
    Ok(())
}

/// How the element that fits the pages is drawn on a phone on its side, or on an upright one.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Fit {
    design: [f32; 2],
    scale: [f32; 2],
    margins: [f32; 4],
    turned: f32,
}

impl Fit {
    const UPRIGHT: Self = Self {
        design: DESIGN,
        scale: [1.0; 2],
        margins: [0.0; 4],
        turned: 0.0,
    };

    /// The element stretches the screen to the phone's, then is turned about its own middle, at half
    /// its stretched size: what it is scaled by takes that back, as the pixels are not square, and
    /// its margins put the corner where the turned screen begins.
    fn wide() -> Self {
        let design = [DESIGN[1], DESIGN[0]];
        let pixels = [SCREEN[1] / design[0], SCREEN[0] / design[1]];
        let scale = [0, 1].map(|i| pixels[i] * design[i] / SCREEN[i]);
        let [x, y] = [0, 1].map(|i| SCREEN[i] * pixels[i] / 2.0);
        let (right, down) = (SCREEN[0] - (x + y), x - y);
        Self {
            design,
            scale,
            margins: [right, down, -right, -down],
            turned: 90.0,
        }
    }

    fn of(wide: bool) -> Self {
        if wide { Self::wide() } else { Self::UPRIGHT }
    }
}

/// The title shows `page` with the `id`. Whether it is on the phone, if it is one of its phone apps',
/// which is over the phone's home from now on.
pub(super) fn page(page: u64, id: u64) -> Option<bool> {
    let [name, of] = halves(id);
    if id == camera::PAGE {
        camera::opens(page);
    }
    if of != PHONE {
        return (id == IDENTIFY).then_some(false);
    }
    find(page);
    if WIDE.load(Ordering::Acquire) {
        // The title has not laid it out yet: it is wide from its first picture on.
        let _ = put(page, changes(name), true, &mut |_, _| Ok(()));
    }
    (name != HOME).then_some(true)
}

/// Whether the pages are laid out for the phone on its side.
pub(super) fn wide() -> bool {
    WIDE.load(Ordering::Acquire)
}

/// Whether the home is the only page on the phone.
pub(super) fn alone() -> bool {
    let (mut home, mut other) = (false, false);
    up(&mut |page| {
        match is(page, HOME) {
            true => home = true,
            false => other = true,
        }
        false
    });
    home && !other
}

/// Whether the player can choose one of the title's own backgrounds now.
pub(super) fn wallpapers() -> bool {
    up(&mut |page| is(page, WALLPAPERS))
}

/// Whether `found` says so of a page on the phone; it is asked until it does.
fn up(found: &mut dyn FnMut(u64) -> bool) -> bool {
    let laid = LAYS.load(Ordering::Acquire);
    laid != 0 && is(laid, LAID) && any(laid, &[wide::EACH, wide::EACH], found)
}

fn halves(id: u64) -> [u32; 2] {
    [(id >> 32) as u32, id as u32]
}

/// Remembers the elements over `page`, which the title keeps from one time the phone is out to the
/// next.
fn find(page: u64) {
    let up = |&at: &u64| title::read::<u64>(at + PARENT).filter(|&over| over != 0);
    let over: Vec<u64> = std::iter::successors(Some(page), up).take(OVER).collect();
    let named = |name| over.iter().copied().find(|&at| is(at, name)).unwrap_or(0);
    let (lays, fit) = (named(LAID), named(FITS));
    if lays != 0 && fit != 0 {
        FIT.store(fit, Ordering::Release);
        LAYS.store(lays, Ordering::Release);
    }
}

/// Whether the element `at` has the `name`.
fn is(at: u64, name: u32) -> bool {
    title::read::<u64>(at + ID).map(halves) == Some([name, PHONE])
}

/// Lays the title's pages out for a phone on its `side`, or an upright one; on the script thread,
/// each frame, as the title sets values of its own again: of all as the phone comes out, of a row
/// when it shows another thing.
pub(super) fn lay(t: Title, side: bool) -> Result<(), Fault> {
    let (lays, fit) = (LAYS.load(Ordering::Acquire), FIT.load(Ordering::Acquire));
    let used = side || EVER.load(Ordering::Acquire);
    if !used || !READY.load(Ordering::Acquire) {
        return Ok(());
    }
    if lays == 0 {
        return photo::show(t, None, side);
    }
    let to = Fit::of(side);
    let asked = title::read::<[f32; 2]>(lays + ASKED);
    let turns = asked != Some(to.design) || title::read(fit + MARGINS) != Some(to.margins);
    if turns {
        let there = is(lays, LAID) && is(fit, FITS);
        let known = [false, true].map(|wide| Some(Fit::of(wide).design));
        if !there || !known.contains(&asked) {
            // It lets go of them now and then, and makes others, which are upright.
            if there {
                tracing::warn!(
                    "phone: the title's screens are not as known; they stay as they are"
                );
            }
            LAYS.store(0, Ordering::Release);
            WIDE.store(false, Ordering::Release);
            return Ok(());
        }
        WIDE.store(side, Ordering::Release);
        EVER.fetch_or(side, Ordering::AcqRel);
        tracing::debug!(side, "phone: the title's screens are laid out");
    }
    let mut other = false;
    let mut open = None;
    pages(lays, &mut |page, sets| {
        other |= any_other(page, sets, side);
        if is(page, PHOTO) {
            any(page, PHOTO_IN_IT, &mut |at| {
                open = Some(at);
                true
            });
        }
        Ok(())
    })?;
    if turns || other {
        t.lock()?;
        let laid = lay_out(t, [lays, fit], side, turns);
        t.unlock()?;
        laid?;
    }
    let image = Some((t.base + photo::IMAGE) as u64);
    let open = open.filter(|&at| title::read(at) == image);
    photo::show(t, open, side)
}

/// Whether an element of `page` has its value for a phone held the other way than on its `side`, or
/// upright.
fn any_other(page: u64, sets: &Sets, side: bool) -> bool {
    sets.iter()
        .any(|(way, set)| any(page, way, &mut |at| set.is(at, !side)))
}

/// The same under the lock of the title's interface; `turns` when the screen the pages are laid out
/// for is another from now on.
fn lay_out(t: Title, [lays, fit]: [u64; 2], side: bool, turns: bool) -> Result<(), Fault> {
    if turns {
        let to = Fit::of(side);
        let fits = title::write(lays + ASKED, to.design)
            && title::write(fit + MARGINS, to.margins)
            && title::write(fit + SCALE, to.scale)
            && title::write(fit + TURNED, to.turned);
        if !fits {
            return Ok(());
        }
        for element in [lays, fit] {
            t.changed(LAY_OUT, element, 0)?;
        }
        t.changed(DRAW, fit, SCALE_AND_TURN)?;
    }
    pages(lays, &mut |page, sets| {
        let mut changed = false;
        put(page, sets, side, &mut |at, set| {
            changed = true;
            if let Set::Filled(_) = set {
                return t.changed(DRAW, at, PAINTED);
            }
            t.changed(LAY_OUT, at, 0)?;
            // Every text in it is broken into lines for the room it has now.
            of_class(at, (t.base + TEXT) as u64, DEEP, &mut |text| {
                t.changed(DRAW, text, LINES)
            })
        })?;
        // The title fills this one after it comes up, and goes to the first at its upright size.
        let filled = changed && is(page, WALLPAPERS);
        if !turns && !filled {
            return Ok(());
        }
        // How far it is scrolled is in pixels, which are of another size now.
        of_class(page, (t.base + SCROLLS) as u64, DEEP, &mut |scrolls| {
            if title::read::<u64>(scrolls + SHOWS + 8).unwrap_or(0) == 0 {
                return Ok(());
            }
            t.changed(LAY_OUT, scrolls, 0)?;
            t.changed(SHOW, scrolls, scrolls + SHOWS)
        })
    })
}

/// Has `does` do what it does to each element in the one `at`, and to that, of the `class`.
fn of_class(
    at: u64,
    class: u64,
    deep: usize,
    does: &mut dyn FnMut(u64) -> Result<(), Fault>,
) -> Result<(), Fault> {
    if title::read(at) == Some(class) {
        does(at)?;
    }
    let mut done = Ok(());
    if deep > 0 {
        any(at, &[wide::EACH], &mut |held| {
            done = of_class(held, class, deep - 1, does);
            done.is_err()
        });
    }
    done
}

/// The pages that are up now, over each other, in what is `laid` out, with what changes in each.
fn pages(laid: u64, does: &mut dyn FnMut(u64, &Sets) -> Result<(), Fault>) -> Result<(), Fault> {
    let mut done = Ok(());
    any(laid, &[wide::EACH, wide::EACH], &mut |page| {
        if let Some([name, PHONE]) = title::read(page + ID).map(halves) {
            done = does(page, changes(name));
        }
        done.is_err()
    });
    done
}

/// Gives the elements of `page` their values for the phone on its `side`, or upright, and says which
/// changed and in what. One with neither of its two values is not as known, and stays.
fn put(
    page: u64,
    sets: &Sets,
    side: bool,
    changed: &mut dyn FnMut(u64, &Set) -> Result<(), Fault>,
) -> Result<(), Fault> {
    let mut done = Ok(());
    for (way, set) in sets {
        any(page, way, &mut |at| {
            if set.is(at, !side) && set.write(at, side) {
                done = changed(at, set);
            }
            done.is_err()
        });
        if done.is_err() {
            break;
        }
    }
    done
}

/// Whether `found` says so of an element on the `way` down from the one `at`; it is asked until it
/// does.
fn any(at: u64, way: &[u8], found: &mut dyn FnMut(u64) -> bool) -> bool {
    let Some((&step, way)) = way.split_first() else {
        return found(at);
    };
    let Some([count, low, high]) = title::read::<[u32; 3]>(at + HOLDS) else {
        return false;
    };
    let held = u64::from(high) << 32 | u64::from(low);
    if count > TOO_MANY {
        return false;
    }
    let steps = if step == wide::EACH {
        0..count
    } else {
        let step = u32::from(step);
        step..count.min(step + 1)
    };
    steps
        .filter_map(|step| title::read::<u64>(held + 8 * u64::from(step)))
        .filter(|&at| at != 0)
        .any(|at| any(at, way, found))
}
