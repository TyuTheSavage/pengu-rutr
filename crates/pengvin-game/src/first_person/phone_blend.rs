//! The phone put away in first person eases the view back as it eased in.
//!
//! What the title does (retail build, image offsets): the first-person camera's settings (the lens
//! of its view, how far it pitches, its near clip among them) are bindings, each the top of
//! a stack of layers (`+0x24` counts them, `+0x28` holds them; +0x4f58e00 reads the top). A layer
//! entry blends its value over the one below by the weight of a blend node (the entry's `+8`), and
//! the binding's update (+0x4f58e40, from the camera's +0x420c2aa) drops an entry whose node is off
//! (`+0x50` bit 0 clear) at a weight of 0. The phone taken out in first person pushes a layer of its
//! own on those bindings: a narrower view (vertical 54 to 51 degrees, the lens `+0x3640` from 23.5 to
//! 25.2), pitch held within ±1.2 in place of ±1.57, all by one node.
//!
//! That node is a pair (vtable +0x65b6a90, made by +0xc70a80, which only the factory's call at
//! +0xc70a5f calls): on, its weight is its way in's (`+0x98`), off its way out's (`+0xa0`), two timed
//! nodes (vtable +0x65b72e0) made from the definitions at its definition's `+0x50` and `+0x58` (the
//! pair's definition `+8`, of the class +0x66415e0). A timed node's definition (class +0x6641680)
//! has its time on `+0x34`, its time off `+0x38` (milliseconds) and its curve `+0x3c`; on, its
//! weight goes to 1 over the time on along the curve; off, to 0 over the time off (+0x5210c70). The
//! phone's pair (its definition's `+8` 0x0d02c77e) has a way in of 800 ms on curve 0x15 and a way
//! out of 0 and 0: put away, the weight is 0 at the next update, the layer is dropped and the view
//! is back in one frame (54.0 degrees from 51.0, seen in play), where it took 0.8 s to narrow.
//!
//! So the factory's call goes to [`built`]: the title's constructor as it was, then, for the
//! phone's pair whose way out is still none (both times 0, the timed class), its way out's
//! definition gets the way in's time on as its time off and the way in's curve. The definitions are
//! the title's data, kept for the session: the first pair made writes it, the later ones find it
//! done. The way out then takes the weight to 0 over the time and along the curve that took it to
//! 1, and every setting of the layer goes back with it.
//!
//! Before anything is written: the factory around the call, the constructor's start and its reads
//! of the two definitions, the timed node's update (its reads of the three fields) and the pair's
//! way out (the child it takes off). The definitions' classes and fields are read before their
//! write, which is of the two fields only, where they are still 0.

use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering::Relaxed;

use super::{DetourError, Patched, failed, fnv};

/// The factory's call of the pair's constructor (image offset, bytes).
pub(super) const SITE: usize = 0xc7_0a5f;
const CALL: [u8; 5] = [0xe8, 0x1c, 0x00, 0x00, 0x00];
/// The constructor: (node, what it is made from).
const BUILD: usize = 0xc7_0a80;
type Build = unsafe extern "win64" fn(usize, usize) -> usize;

/// Classes (image offsets): the pair node, the pair's definition, a timed node's definition.
const PAIR: usize = 0x65b_6a90;
const PAIR_DEF: usize = 0x664_15e0;
const TIMED_DEF: usize = 0x664_1680;
/// The phone's pair: its definition's `+8`.
const PHONE: u32 = 0x0d02_c77e;

/// A node's definition; a pair definition's ways in and out.
const DEF: usize = 0x8;
const NAME: usize = 0x8;
const WAY_IN: usize = 0x50;
const WAY_OUT: usize = 0x58;
/// A timed definition's time on and time off (milliseconds), its curve after them.
const ON: usize = 0x34;
const OFF: usize = 0x38;

static TITLE_BUILD: AtomicUsize = AtomicUsize::new(0);
static BASE: AtomicUsize = AtomicUsize::new(0);

/// A timed definition's fields: time on, time off, curve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Timed {
    on: u32,
    off: u32,
    curve: u32,
}

impl Timed {
    fn from(bytes: [u8; 12]) -> Self {
        let word =
            |i: usize| u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
        Self {
            on: word(0),
            off: word(4),
            curve: word(8),
        }
    }
}

/// The time off and curve the way out gets: the way in's, where the way out is none (0 and 0) and
/// the way in takes time.
fn way_back(way_in: Timed, way_out: Timed) -> Option<[u32; 2]> {
    (way_out.on == 0 && way_out.off == 0 && way_in.on > 0).then_some([way_in.on, way_in.curve])
}

fn read<const N: usize>(at: usize) -> Option<[u8; N]> {
    let mut bytes = [0; N];
    pengvin_loader::title_read::read(at as u64, &mut bytes).then_some(bytes)
}

fn qword(at: usize) -> Option<usize> {
    read(at).map(usize::from_le_bytes)
}

/// Where `node` is the phone's pair whose way out is none: gives its way out the way in's time and
/// curve. The written time, else none (another node, done before, or a field not as expected).
fn ease(base: usize, node: usize) -> Option<u32> {
    if qword(node)? != base + PAIR {
        return None;
    }
    let def = qword(node + DEF)?;
    if qword(def)? != base + PAIR_DEF || u32::from_le_bytes(read(def + NAME)?) != PHONE {
        return None;
    }
    let (way_in, way_out) = (qword(def + WAY_IN)?, qword(def + WAY_OUT)?);
    if qword(way_in)? != base + TIMED_DEF || qword(way_out)? != base + TIMED_DEF {
        return None;
    }
    let [time, curve] = way_back(
        Timed::from(read(way_in + ON)?),
        Timed::from(read(way_out + ON)?),
    )?;
    let mut bytes = [0; 8];
    bytes[..4].copy_from_slice(&time.to_le_bytes());
    bytes[4..].copy_from_slice(&curve.to_le_bytes());
    pengvin_loader::title_read::write(way_out + OFF, &bytes).then_some(time)
}

unsafe extern "win64" fn built(node: usize, from: usize) -> usize {
    // SAFETY: set to the checked constructor before the call was patched.
    let title = unsafe { std::mem::transmute::<usize, Build>(TITLE_BUILD.load(Relaxed)) };
    // SAFETY: the title's own call and arguments.
    let made = unsafe { title(node, from) };
    if let Some(time) = ease(BASE.load(Relaxed), node) {
        tracing::info!(
            ms = time,
            "first person: the phone put away eases the view back as it eased in"
        );
    }
    made
}

/// # Safety
/// As [`super::apply_asked`].
pub(super) unsafe fn apply(base: usize, size: usize) -> Result<Patched, DetourError> {
    let regions = [
        (0xc7_0a39, 0x35, 0x92d3_0b26_fcb5_0ddc), // the factory, its call of the constructor
        (BUILD, 0x2c, 0x9950_b508_128f_f47b),     // the constructor's start, the pair's class
        (0xc7_0ac7, 0x5e, 0xd39c_f26d_791b_6322), // its reads of the ways in and out
        (0x521_0c70, 0x89, 0xf347_b7c3_db38_370b), // the timed node's update: time on, off, curve
        (0x521_1490, 0x36, 0x5036_c3a2_143f_e525), // the pair off takes its way out
    ];
    for (at, len, hash) in regions {
        if at + len > size {
            return Ok(Patched::Failed("outside the image"));
        }
        // SAFETY: inside the mapped image (checked above).
        if fnv(unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) }) != hash {
            return Ok(Patched::Differs);
        }
    }
    BASE.store(base, Relaxed);
    TITLE_BUILD.store(base + BUILD, Relaxed);
    // SAFETY: the direct call, its arguments and its target were checked above.
    if let Err(e) =
        unsafe { pengvin_loader::detour::call_site(base + SITE, &CALL, built as *const () as usize) }
    {
        return failed(e);
    }
    Ok(Patched::Done)
}
