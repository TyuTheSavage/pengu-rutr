//! The title's camera with the phone on its side. The title takes a square out of the middle of the
//! screen and blurs what is beside it, and saves each photo twice: the square, and all of the screen.
//! On its side the phone takes the second one: all of the screen stays clear, and what the camera
//! draws round its picture goes round that. The title 1.0.2.1 only; without it the camera's picture
//! stays a square.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::wide::Set::{self, Asked, Margins};
use super::wide::{EACH, NO_MARGINS, Way};
use super::{ID, LAY_OUT, PARENT, any, any_other, put};
use crate::phone::now_ms;
use crate::phone::title::{self, Code, Fault, Title};

/// The camera's page, over the whole screen.
pub(in crate::phone) const PAGE: u64 = 0xAFA0_7EA7_85F4_84DE;
/// The size an element was laid out with.
const SIZE: u64 = 0xB0;

/// Where the title asks for the width over the height of what an effect leaves clear, and what
/// answers: (the number of a format).
const FORMAT_CALL: usize = 0x290_EF12;
const FORMAT_CALL_BYTES: [u8; 5] = [0xE8, 0x99, 0xFF, 0xFF, 0xFF];
pub(crate) const FORMAT: usize = 0x290_EEB0;
const KNOWN: [Code; 2] = [
    (
        "format of its camera's picture",
        FORMAT,
        &[
            0x83, 0xF9, 0x05, 0x77, 0x0F, 0x89, 0xC8, 0x48, 0x8D, 0x15, 0xEE, 0x1F, 0x9F, 0x03,
        ],
    ),
    (
        "blur of its camera",
        FORMAT_CALL - 0x0D,
        &[
            0xC5, 0xFA, 0x10, 0x46, 0x08, 0xC5, 0xFA, 0x11, 0x47, 0x04, 0x8B, 0x4E, 0x04,
        ],
    ),
];
/// The number of the square, as the camera has it.
const SQUARE: u32 = 2;
/// The square in the title's interface, and the screen that is laid out for.
const SIDE: f32 = 2160.0;
const SCREEN: [f32; 2] = [3840.0, SIDE];
/// How long the picture stays wide after the camera, while the title takes its effect away, in
/// milliseconds.
const GOES: u64 = 1000;

static HOOKED: AtomicBool = AtomicBool::new(false);
/// Whether the player has the phone on its side.
static WIDE: AtomicBool = AtomicBool::new(false);
/// The camera's page, as the title opened it last; 0 before the first time.
static AT: AtomicU64 = AtomicU64::new(0);
/// Until when the camera's picture is wide, as [`now_ms`] says.
pub(in crate::phone) static UNTIL: AtomicU64 = AtomicU64::new(0);
/// The size of the screen the page was made for last, as the bits of its two numbers.
static MADE_FOR: AtomicU64 = AtomicU64::new(0);

/// Hooks where the title asks for the format; before the title starts.
pub(in crate::phone) fn install(base: usize) -> Result<(), String> {
    (Title { base }).known(&KNOWN)?;
    let hook = format as *const () as usize;
    // SAFETY: a direct call in the title's code, checked by its bytes, which nothing runs yet.
    unsafe { pengvin_loader::detour::call_site(base + FORMAT_CALL, &FORMAT_CALL_BYTES, hook) }
        .map_err(|why| why.to_string())?;
    HOOKED.store(true, Ordering::Release);
    Ok(())
}

/// The title asks for the format of a `number`; that of its camera is the screen's now and then.
pub(crate) extern "win64" fn format(number: u32) -> f32 {
    if number == SQUARE && now_ms() < UNTIL.load(Ordering::Acquire) {
        let [across, down] = size(MADE_FOR.load(Ordering::Acquire));
        return across / down;
    }
    let base = crate::phone::BASE.load(Ordering::Acquire);
    // SAFETY: the title's own function, checked by its bytes.
    let original: extern "win64" fn(u32) -> f32 = unsafe { std::mem::transmute(base + FORMAT) };
    original(number)
}

/// The title shows the camera's `page`, which it has not laid out yet.
pub(super) fn opens(page: u64) {
    AT.store(page, Ordering::Release);
    if HOOKED.load(Ordering::Acquire) {
        let side = WIDE.load(Ordering::Acquire);
        let _ = make(page, screen(page), side, &mut |_, _| Ok(()));
        takes(side);
    }
}

/// Has the camera take a wide picture for a phone on its `side`, or a square one; on the script
/// thread, each frame.
pub(in crate::phone) fn hold(t: Title, side: bool) -> Result<(), Fault> {
    if !HOOKED.load(Ordering::Acquire) {
        return Ok(());
    }
    WIDE.store(side, Ordering::Release);
    let page = AT.load(Ordering::Acquire);
    let over = || title::read::<u64>(page + PARENT);
    let held = |over| any(over, &[EACH], &mut |at| at == page);
    if title::read(page + ID) != Some(PAGE) || !over().is_some_and(held) {
        return Ok(());
    }
    takes(side);
    let screen = screen(page);
    if MADE_FOR.load(Ordering::Acquire) == bits(screen) && !any_other(page, &sets(screen), side) {
        return Ok(());
    }
    t.lock()?;
    let made = make(page, screen, side, &mut |at, _| t.changed(LAY_OUT, at, 0));
    t.unlock()?;
    made
}

/// The camera is up and takes a wide picture, or a square one; its page was made before.
fn takes(wide: bool) {
    let until = if wide { now_ms() + GOES } else { 0 };
    UNTIL.store(until, Ordering::Release);
}

/// Has the marks on the camera's `page` go round all of the `screen`, or round the square.
fn make(
    page: u64,
    screen: [f32; 2],
    side: bool,
    changed: &mut dyn FnMut(u64, &Set) -> Result<(), Fault>,
) -> Result<(), Fault> {
    let was = MADE_FOR.swap(bits(screen), Ordering::AcqRel);
    if was != 0 && was != bits(screen) {
        // The title's screen has another size than it had: from the square on they are as known.
        put(page, &sets(size(was)), false, changed)?;
    }
    put(page, &sets(screen), side, changed)
}

fn bits([across, down]: [f32; 2]) -> u64 {
    u64::from(across.to_bits()) << 32 | u64::from(down.to_bits())
}

fn size(bits: u64) -> [f32; 2] {
    [(bits >> 32) as u32, bits as u32].map(f32::from_bits)
}

/// The size of the screen the camera's `page` is over, in the title's interface.
fn screen(page: u64) -> [f32; 2] {
    let over = title::read::<u64>(page + PARENT);
    over.and_then(|over| title::read(over + SIZE))
        .filter(|size: &[f32; 2]| size.iter().all(|side| *side > 0.0))
        .unwrap_or(SCREEN)
}

/// What changes in the camera's page for a picture of all of the `screen`: the marks in its corners,
/// the grid and the focus go round it, and the shades beside the square end where it does.
fn sets(screen: [f32; 2]) -> [(Way, Set); 3] {
    let more = (screen[0] - SIDE) / 2.0;
    [
        (&[0, 1], Asked([[SIDE; 2], screen])),
        (&[0, 0], Margins([NO_MARGINS, [0.0, 0.0, more, 0.0]])),
        (&[0, 2], Margins([NO_MARGINS, [more, 0.0, 0.0, 0.0]])),
    ]
}
