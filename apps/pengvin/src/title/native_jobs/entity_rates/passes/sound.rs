use super::super::same;
use super::{BASE, Turn, at};
use pengvin_loader::replace::{Call, ReplaceError, patch_group, replace_all};
use std::ptr::NonNull;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

static PACE: Turn = Turn::new(1);

const GAME_CLOCK: usize = 0xabb_ef40;
const GAME_STEP: usize = 0xabb_ef4c;
const GAME_MILLISECONDS: usize = 0xabb_ef50;
const GAME_RATE: usize = 0xabb_ef54;
const REAL_STEP: usize = 0xa94_3794;

const SCRIPT_SOUNDS: usize = 0xaa4_e820;
const SCRIPT_SOUND_SIZE: usize = 0xa0;
const SCRIPT_SOUND_COUNT: usize = 100;
const SCRIPT_SOUND_NAME: usize = 0x10;
const SCRIPT_SOUND_ASKED: usize = 0x89;
const SCRIPT_SOUND_ASKED_AT: usize = 0x90;
const SCRIPT_SOUND_STARTS_WITHIN: u32 = 1000;
const SCRIPT_SET_SOUNDS: usize = 0xaa5_2808;
const SCRIPT_SET_SOUND_SIZE: usize = 0x80;
const SCRIPT_SET_SOUND_COUNT: usize = 16;
const SCRIPT_SET_SOUND_VOICE: usize = 0x28;
const SCRIPT_SET_SOUND_ASKED: usize = 0x79;
const SCRIPT_SET_SOUND_STOPPED: usize = 0x7b;
const SCRIPT_ITEMS: usize = 0xaa5_3888;
const SCRIPT_ITEM_SIZE: usize = 0x60;
const SCRIPT_ITEM_COUNT: usize = 32;
const SCRIPT_ITEM_ASKED: std::ops::RangeInclusive<usize> = 0x31..=0x36;
const SCRIPT_ITEM_ACTIVE: usize = 0x38;
const SCRIPT_ITEM_ASSET: usize = 0x18;
const SCRIPT_ASSET_KIND: usize = 0x28;
const SCRIPT_ASSET_MIX: u32 = 6;

const STEP: usize = 0;
const MILLISECONDS: usize = 4;
const RATE: usize = 8;
const UNPAUSED: usize = 12;
const TURN: usize = 16;

#[repr(C)]
#[derive(Default)]
struct Clock {
    step: AtomicU32,
    milliseconds: AtomicU32,
    rate: AtomicU32,
    unpaused: AtomicU32,
    turn: AtomicU32,
    missed: AtomicU32,
}

const _: () = {
    assert!(std::mem::offset_of!(Clock, milliseconds) == MILLISECONDS);
    assert!(std::mem::offset_of!(Clock, rate) == RATE);
    assert!(std::mem::offset_of!(Clock, unpaused) == UNPAUSED);
    assert!(std::mem::offset_of!(Clock, turn) == TURN);
};

struct Title {
    clock: usize,
    start: unsafe extern "win64" fn(),
    direct: unsafe extern "win64" fn(u32),
    state: unsafe extern "win64" fn(*mut f32),
    playing: unsafe extern "win64" fn(*const u8) -> bool,
    signals: [unsafe extern "win64" fn(*mut u8); 3],
}

static SOUND_TITLE: OnceLock<Title> = OnceLock::new();
static OWN_CLOCK: AtomicBool = AtomicBool::new(false);
static RUNNING: AtomicBool = AtomicBool::new(true);
static OWED: [AtomicU32; 3] = [const { AtomicU32::new(0) }; 3];

fn clock(title: &Title) -> &'static Clock {
    unsafe { &*(title.clock as *const Clock) }
}

fn owe() {
    let [step, milliseconds, unpaused] = &OWED;
    let add = |owed: &AtomicU32, more: f32| {
        let owed_now = f32::from_bits(owed.load(Ordering::Relaxed));
        owed.store((owed_now + more).to_bits(), Ordering::Relaxed);
    };
    unsafe {
        add(step, at(GAME_STEP));
        add(unpaused, at(REAL_STEP));
        milliseconds.fetch_add(at(GAME_MILLISECONDS), Ordering::Relaxed);
    }
}

fn pay(clock: &Clock) {
    let [step, milliseconds, unpaused] =
        std::array::from_fn(|i| OWED[i].swap(0, Ordering::Relaxed));
    let whole = f32::from_bits(step);
    let (now, rate) = unsafe { (at::<f32>(GAME_STEP), at::<f32>(GAME_RATE)) };
    let rate = if whole > 0.0 { 1.0 / whole } else { rate };
    clock.step.store(step, Ordering::Relaxed);
    clock.milliseconds.store(milliseconds, Ordering::Relaxed);
    clock.rate.store(rate.to_bits(), Ordering::Relaxed);
    clock.unpaused.store(unpaused, Ordering::Relaxed);
    clock.turn.fetch_add(1, Ordering::Relaxed);
    clock
        .missed
        .store((whole - now).max(0.0).to_bits(), Ordering::Release);
}

unsafe fn script_sound_busy(title: &Title) -> bool {
    let now = unsafe { at::<u32>(GAME_CLOCK) };
    let set = |at_byte| unsafe { at::<u8>(at_byte) == 1 };
    let banked = |sound| unsafe {
        let sound = SCRIPT_SOUNDS + sound * SCRIPT_SOUND_SIZE;
        let asked_at = at::<u32>(sound + SCRIPT_SOUND_ASKED_AT);
        at::<u32>(sound + SCRIPT_SOUND_NAME) != 0
            && (set(sound + SCRIPT_SOUND_ASKED)
                || asked_at != 0 && now.wrapping_sub(asked_at) < SCRIPT_SOUND_STARTS_WITHIN
                || (title.playing)((BASE.get().unwrap() + sound) as *const u8))
    };
    let from_set = |sound| unsafe {
        let sound = SCRIPT_SET_SOUNDS + sound * SCRIPT_SET_SOUND_SIZE;
        at::<usize>(sound + SCRIPT_SET_SOUND_VOICE) != 0
            || set(sound + SCRIPT_SET_SOUND_ASKED)
            || set(sound + SCRIPT_SET_SOUND_STOPPED)
    };
    let sounds = |item| unsafe {
        let asset = at::<*const u8>(item + SCRIPT_ITEM_ASSET);
        !asset.is_null()
            && asset.add(SCRIPT_ASSET_KIND).cast::<u32>().read_volatile() != SCRIPT_ASSET_MIX
    };
    let item = |item| {
        let item = SCRIPT_ITEMS + item * SCRIPT_ITEM_SIZE;
        SCRIPT_ITEM_ASKED.into_iter().any(|asked| set(item + asked))
            || set(item + SCRIPT_ITEM_ACTIVE) && sounds(item)
    };
    (0..SCRIPT_SOUND_COUNT).any(banked)
        || (0..SCRIPT_SET_SOUND_COUNT).any(from_set)
        || (0..SCRIPT_ITEM_COUNT).any(item)
}

unsafe extern "win64" fn start() {
    let title = SOUND_TITLE.get().unwrap();
    owe();
    let ran = unsafe {
        PACE.due() | (at::<f32>(GAME_STEP) <= 0.0)
            || !OWN_CLOCK.load(Ordering::Relaxed)
            || script_sound_busy(title)
    };
    RUNNING.store(ran, Ordering::Release);
    if ran {
        pay(clock(title));
        unsafe { (title.start)() };
    }
}

unsafe extern "win64" fn direct(whole: u32) {
    let title = SOUND_TITLE.get().unwrap();
    owe();
    pay(clock(title));
    unsafe { (title.direct)(whole) };
}

unsafe extern "win64" fn signal<const S: usize>(pass: *mut u8) {
    if RUNNING.load(Ordering::Acquire) {
        unsafe { (SOUND_TITLE.get().unwrap().signals[S])(pass) };
    }
}

unsafe extern "win64" fn state(machine: *mut f32) {
    let title = SOUND_TITLE.get().unwrap();
    let missed = f32::from_bits(clock(title).missed.swap(0, Ordering::AcqRel));
    unsafe {
        for time in [machine.add(2), machine.add(3)] {
            time.write_unaligned(time.read_unaligned() + missed);
        }
        (title.state)(machine);
    }
}

type Reads = (usize, usize, &'static [u32]);

const READS: [Reads; 6] = [
    (
        0xabb_ef4c,
        STEP,
        &[
            0x21_9c01, 0x31_d5f4, 0x35_8efc, 0x35_ae8a, 0x36_22de, 0x5d_b73c, 0x60_5e25, 0x60_61bc,
            0x60_6356, 0x60_6804, 0x63_6943, 0x63_6995, 0x63_69e7, 0x63_6a39, 0x63_6ac5, 0x63_6af9,
            0x63_6b31, 0x63_6b69, 0x6b_a2ee, 0x9a_de5a, 0xac_6206, 0xac_62b5, 0xac_6447, 0xb4_3acd,
            0xbf_10a5, 0xd8_7ed1, 0xe4_460e, 0xe4_4673, 0xe4_47b6, 0xf2_5dda, 0x105_030e,
            0x105_0475, 0x115_896f, 0x11d_3e5e, 0x243_4d81, 0x243_54b0, 0x243_54f5, 0x243_7336,
            0x243_7574, 0x43e_0085, 0x43e_034a, 0x487_7378, 0x4f1_a564, 0x4f1_a62d, 0x4f1_a71c,
            0x51d_4694, 0x524_bd33, 0x524_bd7a, 0x527_bb33, 0x52c_bb7f, 0x55a_bfb9, 0x55a_bfe8,
            0x55a_c02d,
        ],
    ),
    (
        0xabb_ef50,
        MILLISECONDS,
        &[
            0x35_bc6d, 0x4c_b588, 0x6b_a0f4, 0xac_6040, 0xad_936d, 0xad_940d, 0xad_94ae, 0xad_94db,
            0x11d_3fef, 0x52c_bbb1, 0x546_ae39, 0x54c_28c0,
        ],
    ),
    (
        0xabb_ef54,
        RATE,
        &[0x63_5d1c, 0xb4_2a61, 0x212_1e86, 0x506_ace4],
    ),
    (0xa94_3794, UNPAUSED, &[0xad_85b5]),
    (
        0xa94_378c,
        TURN,
        &[0x31_8345, 0xc9_d225, 0x486_f4e5, 0x51d_4889],
    ),
    (0xabb_ef44, TURN, &[0x540_4812, 0x540_4d41]),
];
const HALF_MINUTE: (usize, u32) = (0xabb_ef44, 0x484_ee86);

unsafe fn own_clock(base: usize, clock: usize) -> Option<Vec<(usize, [u8; 4])>> {
    let aim = |read: usize, after: usize, from: usize, to: usize| {
        let read = base + read;
        let now = unsafe { (read as *const i32).read_unaligned() };
        let end = read + 4 + after;
        let to = i32::try_from(to as i64 - end as i64).ok()?;
        (end.wrapping_add_signed(now as isize) == from).then(|| (read, to.to_le_bytes()))
    };
    let mut reads: Vec<_> = READS
        .iter()
        .flat_map(|&(from, field, reads)| {
            reads
                .iter()
                .map(move |&read| aim(read as usize, 0, base + from, clock + field))
        })
        .collect::<Option<_>>()?;
    let (from, read) = HALF_MINUTE;
    reads.push(aim(read as usize, 4, base + from, clock + TURN)?);
    Some(reads)
}

pub(super) unsafe fn install(base: usize) -> Result<(), ReplaceError> {
    let same = |start, end, expected| unsafe { same(base, start, end, expected) };
    let known = same(
        0x6e_3ba0,
        0x6e_3be5,
        "3e88149c85a432fbc8502ac45d8898474478d048441d83455a1e107824fb29f0",
    ) && same(
        0x274_1fe0,
        0x274_2007,
        "2286b0773bf046cc9c48c7400df54994f1a9e4c16c44e35506ab7a9f1c263143",
    ) && same(
        0x274_2010,
        0x274_2036,
        "4cf4408479dcbf1068ff160fed4b4c1b9a9457665377ce97f7bf0f5cc20b93d0",
    ) && same(
        0x47_bac0,
        0x47_baec,
        "4cb17cc004adb9590e5b9b4a8a1599ba4affff910ef4795992e5d1571a9e1a81",
    ) && same(
        0x54_7b00,
        0x54_7b15,
        "d168197ca1cb38dbff9f9baefd865dc656f8e7edc436d67b407a94a9c5d3f92b",
    ) && same(
        0x67_ec50,
        0x67_ec7a,
        "77a3b919e67859f7f7e125b4039c44004d18b16588467d2c93b425f3142a2a7f",
    ) && same(
        0x274_2050,
        0x274_2066,
        "5bfca02b5fdb3be3c7195b7a06cfedd86f767e8e216ad4b0ca863efb7dbbac15",
    ) && same(
        0x586_25c0,
        0x586_261f,
        "2c2cc43569bfd7187213a2761cf171309e3ade9ee091b1bad35d250381a41e4a",
    );
    let clock = known
        .then(|| {
            let sites = base + 0x21_9c01..base + 0x55a_c02d;
            pengvin_linux::mem::near(sites, size_of::<Clock>()).ok()
        })
        .flatten()
        .map(NonNull::cast::<Clock>);
    let Some((clock, reads)) = clock.and_then(|clock| {
        unsafe { clock.write(Clock::default()) };
        let at = clock.as_ptr() as usize;
        Some((at, unsafe { own_clock(base, at) }?))
    }) else {
        tracing::warn!("sound pass: keeping the title's own");
        return Ok(());
    };
    let title = unsafe {
        Title {
            clock,
            start: std::mem::transmute::<usize, unsafe extern "win64" fn()>(base + 0x274_1fe0),
            direct: std::mem::transmute::<usize, unsafe extern "win64" fn(u32)>(base + 0x242_fbf0),
            state: std::mem::transmute::<usize, unsafe extern "win64" fn(*mut f32)>(
                base + 0x53e_bea0,
            ),
            playing: std::mem::transmute::<usize, unsafe extern "win64" fn(*const u8) -> bool>(
                base + 0x586_25c0,
            ),
            signals: [0x54_7b00, 0x274_2050, 0x67_ec50].map(|at| {
                std::mem::transmute::<usize, unsafe extern "win64" fn(*mut u8)>(base + at)
            }),
        }
    };
    if SOUND_TITLE.set(title).is_err() {
        return Ok(());
    }
    let call = |name, at, expected, with| Call {
        name,
        at: base + at,
        expected,
        with,
    };
    let calls = [
        call(
            "sound_pass",
            0x21d_0444,
            [0xe8, 0x97, 0x1b, 0x57, 0x00],
            start as *const () as usize,
        ),
        call(
            "sound_pass_direct",
            0x1d2_9081,
            [0xe8, 0x6a, 0x6b, 0x70, 0x00],
            direct as *const () as usize,
        ),
        call(
            "sound_pass_state",
            0xb4_3ddc,
            [0xe8, 0xbf, 0x80, 0x8a, 0x04],
            state as *const () as usize,
        ),
        call(
            "sound_pass_scene",
            0x54_7aeb,
            [0xe8, 0x10, 0x00, 0x00, 0x00],
            signal::<0> as *const () as usize,
        ),
        call(
            "sound_pass_drawn",
            0x3d7_70eb,
            [0xe8, 0x60, 0xaf, 0x9c, 0xfe],
            signal::<1> as *const () as usize,
        ),
        call(
            "sound_pass_last",
            0x67_ec3b,
            [0xe8, 0x10, 0x00, 0x00, 0x00],
            signal::<2> as *const () as usize,
        ),
    ];
    let placed = unsafe { replace_all(&[], &calls) }
        .map(drop)
        .and_then(|()| {
            let reads = reads.iter().map(|(read, to)| (*read, to.as_slice()));
            unsafe { patch_group("sound clock", reads) }
        });
    match placed {
        Ok(()) => {
            OWN_CLOCK.store(true, Ordering::Relaxed);
            Ok(())
        }
        Err(error @ ReplaceError::NotPutBack { .. }) => Err(error),
        Err(error) => {
            tracing::warn!(%error, "sound pass: keeping the title's own");
            Ok(())
        }
    }
}
