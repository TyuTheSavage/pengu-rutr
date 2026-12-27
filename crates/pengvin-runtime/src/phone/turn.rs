//! The phone on its side in the player's hand. The title puts a held object where the hand's bone is,
//! by way of the bone of the object's own that it is held by: that one, asked for the phone, is
//! answered as if the phone were turned about the middle of its screen. Nothing of the title's is
//! written, so an upright phone is as the title has it. The title 1.0.2.1 only; without it the phone
//! stays upright.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use super::now_ms;
use super::title::{Code, Fault, Title};
use crate::mods::natives;

/// Where an object is held, in its own space: (out, the object, how its bones are read) whether it is.
const HELD_AT: usize = 0x4FA_A640;
const HELD_AT_BYTES: [u8; 19] = [
    0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x70, 0x48, 0x89, 0xCE, 0x8B, 0x8A, 0x9C,
    0, 0, 0,
];
/// Gives the object a script's handle names.
const OBJECT: usize = 0x7B_A630;
const KNOWN: [Code; 1] = [(
    "object of a handle",
    OBJECT,
    &[
        0x56, 0x48, 0x83, 0xEC, 0x20, 0xE8, 0x96, 0xCC, 0xC7, 0xFF, 0x48, 0x85, 0xC0,
    ],
)];

/// Whether a body leans, sits or does the like at a place for it: (the body).
const IN_SCENARIO: u64 = 0x7F07_AEBC_A854_B5CF;
const PLAYER_PED_ID: u64 = 0x6471_F11F_F69D_8A77;
const IN_HANDS: [u64; 2] = [0x562E_4C2A_72A2_0A2F, 0xECDA_45FE_2912_BC38];
const MODEL_OF: u64 = 0x6DEF_2C9A_2589_560C;
const PHONE_MODEL: u64 = 0xC9C4_698B_3094_82AE;

/// How long the phone takes to turn, in milliseconds.
const TIME: u64 = 280;
/// The middle of the phone's screen on its model, in meters: x is to the right, z up.
const MIDDLE: [f32; 2] = [-0.0034, 0.0115];
/// Where the turned phone goes, to the right, back and up, in a hand that stays as it is for an upright
/// one: its long side rests in the hand, and the thumb lies beside the screen and not on it.
const ON_HAND: [f32; 3] = [-0.03, 0.0, 0.02];

/// A bone's or an object's place: its three axes, then where it is.
pub(super) type Place = [[f32; 4]; 4];
type HeldAt = extern "win64" fn(*mut Place, usize, u8) -> u8;

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
/// The phone in the hand, 0 while it is upright.
static PHONE: AtomicUsize = AtomicUsize::new(0);
/// When it began to turn, and in the lowest bit whether on its side; 0 before it ever did.
static TURN: AtomicU64 = AtomicU64::new(0);
/// Since when the phone to be turned is not in the hand, 0 while it is.
static MISSED: AtomicU64 = AtomicU64::new(0);
/// After how long that is a fault, in milliseconds: the title takes its time to take the phone out for a
/// player who leans.
const MISSED_LONG: u64 = 10_000;
/// Whether the player's body stays where it is, so that the keys to walk do nothing for it.
static STAYS: AtomicBool = AtomicBool::new(false);

/// Hooks where the title asks how an object is held; before the title starts.
pub(super) fn install(base: usize) -> Result<(), String> {
    (Title { base }).known(&KNOWN)?;
    let held_at = held_at as *const () as usize;
    crate::mods::chain_builtin_detour(base + HELD_AT, &HELD_AT_BYTES, held_at, &ORIGINAL)
}

/// Whether the player's body cannot walk while the phone is out: it leans or sits.
pub(super) fn stays() -> bool {
    STAYS.load(Ordering::Acquire)
}

/// How much of `turn` is done at `now`, from 0 to 1.
fn done(turn: u64, now: u64) -> f32 {
    (now.saturating_sub(turn >> 1) as f32 / TIME as f32).min(1.0)
}

/// How far the phone is on its side at `now`: 0 upright, 1 all the way.
fn share(turn: u64, now: u64) -> f32 {
    if turn == 0 {
        return 0.0;
    }
    let done = done(turn, now);
    let on = if turn & 1 != 0 { done } else { 1.0 - done };
    on * on * (3.0 - 2.0 * on)
}

/// How far the phone is on its side now.
pub(super) fn now() -> f32 {
    share(TURN.load(Ordering::Acquire), now_ms())
}

/// The turn that goes on from `turn` at `now` to the `side` or upright.
fn towards(turn: u64, side: bool, now: u64) -> u64 {
    if (turn & 1 != 0) == side {
        return turn;
    }
    let left = if turn == 0 {
        0.0
    } else {
        1.0 - done(turn, now)
    };
    now.saturating_sub((left * TIME as f32) as u64) << 1 | u64::from(side)
}

/// Whether the phone is on its side or on its way there.
pub(super) fn wanted() -> bool {
    TURN.load(Ordering::Acquire) & 1 != 0
}

/// Has the phone turn to its `side`, or upright again.
pub(super) fn want(side: bool) {
    let now = now_ms();
    TURN.update(Ordering::AcqRel, Ordering::Acquire, |turn| {
        towards(turn, side, now)
    });
}

/// The phone is put away, upright.
pub(super) fn away() {
    want(false);
    STAYS.store(false, Ordering::Release);
    MISSED.store(0, Ordering::Relaxed);
}

/// A frame of the home's script, with the open app on its `side` or not.
pub(super) fn frame(t: Title, side: bool) -> Result<(), Fault> {
    if ORIGINAL.load(Ordering::Acquire) == 0 {
        want(side);
        return super::grip::hold(t, None);
    }
    let held = held();
    let phone = held.map_or(Ok(0), |(_, phone)| t.object(OBJECT, phone))?;
    // One that comes out turns once it is in the hand.
    want(side && (phone != 0 || now() > 0.0));
    let turned = side || now() > 0.0;
    let ped = held.map(|(ped, _)| ped).filter(|_| phone != 0);
    let stays = ped.and_then(|ped| native(IN_SCENARIO, &ped));
    let stays = stays.is_some_and(|[stays, _]| stays & 0xFF != 0);
    STAYS.store(stays, Ordering::Release);
    let body = ped.map(|ped| t.object(OBJECT, ped)).transpose()?;
    super::grip::hold(t, body)?;
    if body.is_some() && !stays {
        pengvin_game::first_person::phone_in_hand();
        if pengvin_game::first_person::with_phone() {
            rico::turn::free_pitch();
        }
    }
    if turned && phone == 0 {
        missed();
    } else {
        MISSED.store(0, Ordering::Relaxed);
    }
    let turns = if turned { phone as usize } else { 0 };
    if PHONE.swap(turns, Ordering::AcqRel) == 0 && turns != 0 {
        tracing::debug!("phone: the phone turns in the hand");
    }
    Ok(())
}

/// The phone to be turned is not in the hand: says so, once, when that takes too long.
fn missed() {
    let now = now_ms();
    let was = MISSED.compare_exchange(0, now, Ordering::Relaxed, Ordering::Relaxed);
    if now.saturating_sub(was.err().unwrap_or(now)) > MISSED_LONG {
        MISSED.store(u64::MAX, Ordering::Relaxed);
        tracing::warn!("phone: the phone in the hand is not found; it stays upright");
    }
}

/// The handles of the player's body and of the phone in its hand.
fn held() -> Option<([u64; 2], [u64; 2])> {
    let ped = native(PLAYER_PED_ID, &[])?;
    let model = native(PHONE_MODEL, &ped)?[0] as u32;
    let held = IN_HANDS.iter().filter_map(|&hand| native(hand, &ped));
    let phone = held
        .filter(|held| held[0] != 0 && model != 0)
        .find(|held| native(MODEL_OF, held).is_some_and(|[of, _]| of as u32 == model))?;
    Some((ped, phone))
}

/// What the native `hash` answers for `args`: a handle, or a value first.
fn native(hash: u64, args: &[u64]) -> Option<[u64; 2]> {
    natives::call(hash, args).map(|[a, b, ..]| [a, b])
}

/// `place` in the space of the phone, when that is turned by `share` and goes as far as `to`.
fn turned(place: Place, share: f32, to: [f32; 3]) -> Place {
    let (sin, cos) = (share * std::f32::consts::FRAC_PI_2).sin_cos();
    let back = |[x, y, z, w]: [f32; 4]| [cos * x + sin * z, y, cos * z - sin * x, w];
    let [a, b, c, [x, y, z, w]] = place;
    let from = [
        x - MIDDLE[0] - to[0] * share,
        y - to[1] * share,
        z - MIDDLE[1] - to[2] * share,
        w,
    ];
    let [x, y, z, w] = back(from);
    [
        back(a),
        back(b),
        back(c),
        [x + MIDDLE[0], y, z + MIDDLE[1], w],
    ]
}

extern "win64" fn held_at(out: *mut Place, object: usize, how: u8) -> u8 {
    // SAFETY: the title's own function, as the chain left it.
    let original: HeldAt = unsafe { std::mem::transmute(ORIGINAL.load(Ordering::Acquire)) };
    let held = original(out, object, how);
    if held == 0 || object != PHONE.load(Ordering::Acquire) {
        return held;
    }
    // SAFETY: the title's function just wrote it.
    let at = unsafe { out.read_unaligned() };
    let at = match super::grip::held(at) {
        Some((at, share, to)) => turned(at, share, to),
        None => turned(at, now(), ON_HAND),
    };
    // SAFETY: as above.
    unsafe { out.write_unaligned(at) };
    held
}
