//! No fade to black where a camera comes up in first person: the phone taken out, for one.
//!
//! What the title does (retail build, image offsets): its switch between the normal view and
//! first person plays an effect that takes the screen to black for a few frames and brings it
//! back (+0x420f3e0 into first person, +0x420f460 out of it: the effect `+0x190` of the camera
//! settings `+0x270` of the cameras' manager, +0x99fece8, which +0x5073c10 returns and
//! +0x1bbd8fc hands to the switch). Its first-person cameras play that effect too as they come
//! up: an object of the camera's (vtable +0x65b95d0, its base's +0x65c0020) plays the effect of
//! its description (`+0x48`; the effect `+0x10`, with `+0x14`, `+0x20` and a weight of
//! +0x4238930's) through the title's "play an effect" (+0xb2cb00, which queues it), each update
//! from its start (`+0x70`, the title's update count +0xabbef44) for the description's `+0x24`
//! updates (+0x4238a40, the object in `rsi`). Where the view switches the two come together,
//! one fade. In first person the phone brings up a camera of its own and the view stays as it
//! is: the camera's fade plays alone, the screen black for a few frames with nothing switched
//! (every phone taken out in first person, seen in play).
//!
//! So the object's call of "play an effect" (+0x4238a7d, with the write of its fifth argument
//! before it) goes to [`play`], through a stub that adds the object: the call as the title makes
//! it, unless the effect is the switch's and the camera started `HELD` updates or more after the
//! view's own first person began. The view's own: not the first person the title puts the view in
//! while the phone is out in the normal view (the phone's request `+0xd6`, the phone up `+0xd7`
//! and `+0xed`), which is the title's as it was. The toggle's query ([`super::toggle_pressed`])
//! notes where that first person begins, once an update, with the update count it reads; it
//! forgets it where the view is anything else. The cameras that come up with a switch start within
//! a few updates of it (the phone's in the normal view in the same update, first person's own two
//! updates after View's step into it, seen in play): their fade stays, and so does every switch's.
//!
//! A phone taken out in the normal view brings first person with it and takes it away again
//! ([`super::phone_view`]), and nothing of that fades: while [`hush`] has it so, the cameras that
//! come up play no switch's effect, and neither do the switches themselves (their two calls of
//! "play an effect", +0x420f421 and +0x420f4ab, go to [`switch_play`]).
//!
//! Before anything is written: the object's function from its start to the end of the call (its
//! update count and the call's target with it), the first bytes of "play an effect", the
//! manager's getter, the switch's read of its effect and the call that hands it the manager.

use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicU64, AtomicUsize};

use crate::frame_rate::Patched;
use pengvin_loader::detour::DetourError;

/// The camera's object playing its effect (image offset), and its bytes from there to the end of
/// the call of "play an effect".
const EFFECT: usize = 0x423_8a40;
const EFFECT_BYTES: [u8; 0x42] = [
    0x56, 0x57, 0x53, // push rsi, rdi, rbx
    0x48, 0x83, 0xec, 0x30, // sub rsp, 0x30
    0x8b, 0x3d, 0xf7, 0x64, 0x98, 0x06, // mov edi, [+0xabbef44]: the update count
    0x48, 0x89, 0xce, // mov rsi, rcx: the object
    0x2b, 0x79, 0x70, // sub edi, [rcx+0x70]: updates since its start
    0x48, 0x8b, 0x49, 0x48, // mov rcx, [rcx+0x48]: its description
    0x8b, 0x59, 0x24, // mov ebx, [rcx+0x24]: for how many
    0x39, 0xdf, // cmp edi, ebx
    0x77, 0x28, // ja +0x4238a86: past them, no effect
    0x48, 0x89, 0xf1, // mov rcx, rsi
    0xe8, 0xca, 0xfe, 0xff, 0xff, // call +0x4238930: the weight
    0x48, 0x8b, 0x46, 0x48, // mov rax, [rsi+0x48]
    0xc5, 0xf8, 0x28, 0xd8, // vmovaps xmm3, xmm0: the weight, fourth
    0x44, 0x8b, 0x40, 0x20, // mov r8d, [rax+0x20]: third
    0x8b, 0x48, 0x10, // mov ecx, [rax+0x10]: the effect, first
    0x8b, 0x50, 0x14, // mov edx, [rax+0x14]: second
    0xc6, 0x44, 0x24, 0x20, 0x00, // mov byte [rsp+0x20], 0: fifth
    0xe8, 0x7e, 0x40, 0x8f, 0xfc, // call +0xb2cb00: play an effect
];
/// What the stub goes over: the fifth argument's write and the call.
const CALL: usize = 0x38;
/// The update count's field in the bytes (`mov edi`'s displacement), and the count.
const COUNT_FIELD: usize = 9;
const COUNT: usize = 0xabb_ef44;

/// The title's "play an effect" (effect, two more, weight, a flag) and its first bytes.
const PLAY: usize = 0xb2_cb00;
const PLAY_HEAD: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54];

/// The cameras' manager: the title's getter (image offset, bytes), which returns the global.
const GETTER: usize = 0x507_3c10;
const GETTER_BYTES: [u8; 8] = [0x48, 0x8b, 0x05, 0xd1, 0xb0, 0x98, 0x04, 0xc3]; // mov rax, [+0x99fece8]; ret
pub(super) const MANAGER: usize = 0x99f_ece8;
/// The switch into first person, to its read of the effect: the settings `+0x270` of what it gets
/// (`rcx`), the effect `+0x190` of those.
const SWITCH: usize = 0x420_f3e0;
const SWITCH_BYTES: [u8; 0x3a] = [
    0x56, 0x53, // push rsi, rbx
    0x48, 0x83, 0xec, 0x28, // sub rsp, 0x28
    0x80, 0xb9, 0xf7, 0x0b, 0x00, 0x00, 0x01, // cmp byte [rcx+0xbf7], 1
    0x75, 0x3c, // jne
    0x44, 0x0a, 0x81, 0xfb, 0x0b, 0x00, 0x00, // or r8b, [rcx+0xbfb]
    0x75, 0x33, // jne
    0x48, 0x8b, 0x81, 0x70, 0x02, 0x00, 0x00, // mov rax, [rcx+0x270]: the settings
    0xc5, 0xfa, 0x10, 0x1d, 0xd1, 0x7a, 0xdb, 0x01, // vmovss xmm3, [+0x5fc6ed8]
    0x89, 0xd3, // mov ebx, edx
    0x48, 0x89, 0xce, // mov rsi, rcx
    0xba, 0x11, 0x00, 0x00, 0x00, // mov edx, 0x11
    0x45, 0x31, 0xc0, // xor r8d, r8d
    0x8b, 0x80, 0x90, 0x01, 0x00, 0x00, // mov eax, [rax+0x190]: the effect
];
const SETTINGS: usize = 0x270;
const SWITCH_EFFECT: usize = 0x190;
/// The call that hands the switch the manager (image offset, bytes).
const HANDED: usize = 0x1bb_d8fc;
const HANDED_BYTES: [u8; 0x12] = [
    0xe8, 0x0f, 0x63, 0x4b, 0x03, // call +0x5073c10: the manager
    0x48, 0x89, 0xc1, // mov rcx, rax
    0x31, 0xd2, // xor edx, edx
    0x45, 0x31, 0xc0, // xor r8d, r8d
    0xe8, 0xd2, 0x1a, 0x65, 0x02, // call +0x420f3e0: the switch
];

/// The object's fields: its start (the update count then).
const START: usize = 0x70;

/// How many updates first person of the view's own has been on where a camera that comes up
/// fades no more: past the few in which the cameras of a switch come up.
const HELD: u32 = 30;

/// The two switches' calls of "play an effect" with the switch's effect (image offsets, bytes).
pub(super) const SWITCHES: [(usize, [u8; 5]); 2] = [
    (0x420_f421, [0xe8, 0xda, 0xd6, 0x91, 0xfc]), // into first person
    (0x420_f4ab, [0xe8, 0x50, 0xd6, 0x91, 0xfc]), // out of it
];

/// The update counts from and to which nothing of a switch fades: `NONE` from, never; `NONE` to,
/// until told.
static HUSHED: [AtomicU64; 2] = [AtomicU64::new(NONE), AtomicU64::new(NONE)];

/// `SINCE` with no first person of the view's own.
const NONE: u64 = u64::MAX;
/// The update count where the toggle's query first saw first person of the view's own (`NONE`:
/// not the view's now).
static SINCE: AtomicU64 = AtomicU64::new(NONE);
/// Where the update count is: set when the call is patched, 0 before.
static COUNT_AT: AtomicUsize = AtomicUsize::new(0);
/// The title's "play an effect" and its manager global, set before the call is patched.
static TITLE_PLAY: AtomicUsize = AtomicUsize::new(0);
static MANAGER_AT: AtomicUsize = AtomicUsize::new(0);
/// How many fades left out are logged.
const LOGGED: u64 = 4;
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);

type Play = unsafe extern "win64" fn(u32, u32, u32, f32, u8);

/// Where first person of the view's own began (`was`) after an update in which the toggle's
/// query sees it (`own`) or not, at the update count `now`.
fn since(was: Option<u32>, own: bool, now: u32) -> Option<u32> {
    own.then(|| was.unwrap_or(now))
}

/// Whether a camera's play of `effect` is left out: the switch's effect (`switch`; none: no
/// settings), its camera started (`start`) `HELD` updates or more after first person of the
/// view's own began (`since`; none: not the view's). Update counts, which wrap.
fn left_out(effect: u32, switch: Option<u32>, since: Option<u32>, start: u32) -> bool {
    switch == Some(effect)
        && since.is_some_and(|since| start.wrapping_sub(since).cast_signed() >= HELD.cast_signed())
}

/// From the toggle's query, once an update: whether the view is in first person of its own, the
/// phone's aside. Nothing before the call is patched.
pub(super) fn note(own: bool) {
    let at = COUNT_AT.load(Relaxed);
    if at == 0 {
        return;
    }
    // SAFETY: the title's update count, a global of its mapped image.
    let now = unsafe { std::ptr::read_volatile(at as *const u32) };
    let was = SINCE.load(Relaxed);
    let was = (was != NONE).then_some(was as u32);
    SINCE.store(since(was, own, now).map_or(NONE, u64::from), Relaxed);
}

/// The title's update count; none before the call is patched.
fn count() -> Option<u32> {
    let at = COUNT_AT.load(Relaxed);
    // SAFETY: the title's update count, a global of its mapped image.
    (at != 0).then(|| unsafe { std::ptr::read_volatile(at as *const u32) })
}

/// From now on no switch between the views fades, nor a camera that comes up; or that ends, with
/// the cameras of the switch there is now.
pub(super) fn hush(on: bool) {
    let Some(now) = count() else { return };
    let [from, to] = &HUSHED;
    if on {
        from.store(u64::from(now), Relaxed);
        to.store(NONE, Relaxed);
    } else {
        to.store(u64::from(now.wrapping_add(HELD)), Relaxed);
    }
}

/// Whether what starts at the update count `start` is hushed, `from` and `to` as in [`HUSHED`].
fn hushed(start: u32, from: u64, to: u64) -> bool {
    let after = |than: u64| start.wrapping_sub(than as u32).cast_signed();
    from != NONE && after(from) >= 0 && (to == NONE || after(to) < 0)
}

fn hushed_now(start: u32) -> bool {
    hushed(start, HUSHED[0].load(Relaxed), HUSHED[1].load(Relaxed))
}

/// Where the two switches' calls go: the effect as the title plays it, unless hushed.
unsafe extern "win64" fn switch_play(effect: u32, second: u32, third: u32, weight: f32, fifth: u8) {
    if count().is_some_and(hushed_now) {
        tracing::info!("first person: the phone's switch of the view does not fade");
        return;
    }
    // SAFETY: the title's own call and arguments; its function, set before the calls were patched.
    unsafe {
        std::mem::transmute::<usize, Play>(TITLE_PLAY.load(Relaxed))(
            effect, second, third, weight, fifth,
        )
    };
}

/// Has the switches call [`switch_play`] in place of "play an effect"; after [`apply`] is done.
///
/// # Safety
/// The image at `base` is the one [`apply`] checked, stays mapped and no thread runs its code yet.
pub(super) unsafe fn apply_switches(base: usize) -> Result<Patched, DetourError> {
    let mut jump = [0u8; 12];
    jump[..2].copy_from_slice(&[0x48, 0xb8]); // mov rax, the hook
    jump[2..10].copy_from_slice(&(switch_play as *const () as u64).to_le_bytes());
    jump[10..].copy_from_slice(&[0xff, 0xe0]); // jmp rax
    for (at, call) in SWITCHES {
        // SAFETY: the title's call, compared before it is written; the stub goes on in a hook of the
        // called function's signature, which returns behind the call; nothing runs yet.
        if let Err(error) = unsafe { pengvin_loader::detour::call_stub(base + at, &call, &jump) } {
            return super::failed(error);
        }
    }
    Ok(Patched::Done)
}

/// The effect the switch plays: the manager's settings' (none where either is not there yet).
///
/// # Safety
/// `manager` is where the title keeps its cameras' manager, as [`GETTER`] reads it.
unsafe fn switch_effect(manager: usize) -> Option<u32> {
    // SAFETY: the caller's promise; the manager's settings, and their effect, as the switch reads
    // them.
    unsafe {
        let manager = std::ptr::read(manager as *const usize);
        let settings = if manager == 0 {
            0
        } else {
            std::ptr::read((manager + SETTINGS) as *const usize)
        };
        (settings != 0).then(|| std::ptr::read((settings + SWITCH_EFFECT) as *const u32))
    }
}

/// Where the stub goes: the camera's object `object` plays `effect` (the rest the title's
/// arguments), unless [`left_out`].
unsafe extern "win64" fn play(
    effect: u32,
    second: u32,
    third: u32,
    weight: f32,
    fifth: u8,
    object: usize,
) {
    let since = SINCE.load(Relaxed);
    let since = (since != NONE).then_some(since as u32);
    // SAFETY: the title's call and object; its function and manager global, set before the call
    // was patched.
    unsafe {
        play_with(
            TITLE_PLAY.load(Relaxed),
            MANAGER_AT.load(Relaxed),
            since,
            (effect, second, third, weight, fifth),
            object,
        );
    }
}

/// [`play`] with "play an effect" (`title`), where the manager is kept (`manager`) and where first
/// person of the view's own began (`since`); whether the effect was left out.
///
/// # Safety
/// `title` is the title's "play an effect" or a function of its signature, `manager` where the
/// title keeps its cameras' manager, `object` a camera's object (its start at `+0x70`).
unsafe fn play_with(
    title: usize,
    manager: usize,
    since: Option<u32>,
    args: (u32, u32, u32, f32, u8),
    object: usize,
) -> bool {
    let (effect, second, third, weight, fifth) = args;
    // SAFETY: the caller's promise: the object's start, the manager's settings.
    let (start, switch) = unsafe {
        (
            std::ptr::read((object + START) as *const u32),
            switch_effect(manager),
        )
    };
    if left_out(effect, switch, since, start) || switch == Some(effect) && hushed_now(start) {
        if LEFT_OUT.fetch_add(1, Relaxed) < LOGGED {
            tracing::info!(
                effect = format_args!("{effect:#x}"),
                object = format_args!("{object:#x}"),
                start,
                since,
                "first person: a camera that comes up plays the switch's fade, left out"
            );
        }
        return true;
    }
    // SAFETY: the caller's promise, with the call's own arguments.
    unsafe { std::mem::transmute::<usize, Play>(title)(effect, second, third, weight, fifth) };
    false
}

/// Why the title's bytes are not the ones expected, if not: the object's function (whose update
/// count and call must be `COUNT` and `PLAY`), "play an effect"'s head, the getter (of
/// `MANAGER`), the switch's read and the call that hands it the manager (to `GETTER`, then
/// `SWITCH`).
fn check(
    effect: &[u8],
    play: &[u8],
    getter: &[u8],
    switch: &[u8],
    handed: &[u8],
) -> Result<(), &'static str> {
    let rel = |bytes: &[u8], at: usize| {
        i32::from_le_bytes(bytes[at..at + 4].try_into().expect("four bytes"))
    };
    let aims = |from: usize, rel: i32| from.wrapping_add_signed(rel as isize);
    if effect != EFFECT_BYTES {
        return Err("the camera's playing of its effect");
    }
    if aims(EFFECT + COUNT_FIELD + 4, rel(effect, COUNT_FIELD)) != COUNT {
        return Err("the update count");
    }
    if aims(EFFECT + effect.len(), rel(effect, effect.len() - 4)) != PLAY {
        return Err("the call's target");
    }
    if play != PLAY_HEAD {
        return Err("play an effect");
    }
    if getter != GETTER_BYTES || aims(GETTER + 7, rel(getter, 3)) != MANAGER {
        return Err("the cameras' manager");
    }
    if switch != SWITCH_BYTES {
        return Err("the switch's effect");
    }
    if handed != HANDED_BYTES
        || aims(HANDED + 5, rel(handed, 1)) != GETTER
        || aims(HANDED + 18, rel(handed, 14)) != SWITCH
    {
        return Err("the switch's manager");
    }
    Ok(())
}

/// The code the call goes to (over the fifth argument's write and the call): the title's fifth
/// argument, the object (`rsi`) as a sixth, then `hook`.
fn stub(hook: usize) -> [u8; 31] {
    let mut code = [0u8; 31];
    code[..14].copy_from_slice(&[
        0x48, 0x83, 0xec, 0x38, // sub rsp, 0x38
        0xc6, 0x44, 0x24, 0x20, 0x00, // mov byte [rsp+0x20], 0
        0x48, 0x89, 0x74, 0x24, 0x28, // mov [rsp+0x28], rsi
    ]);
    code[14..16].copy_from_slice(&[0x48, 0xb8]); // mov rax, hook
    code[16..24].copy_from_slice(&(hook as u64).to_le_bytes());
    code[24..].copy_from_slice(&[
        0xff, 0xd0, // call rax
        0x48, 0x83, 0xc4, 0x38, // add rsp, 0x38
        0xc3, // ret
    ]);
    code
}

/// Where the patch goes (image offset).
pub(super) const SITE: usize = EFFECT + CALL;

/// Has the camera's object call [`play`] in place of "play an effect".
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its code yet.
pub(super) unsafe fn apply(base: usize, size: usize) -> Result<Patched, DetourError> {
    let regions = [
        (EFFECT, EFFECT_BYTES.len()),
        (PLAY, PLAY_HEAD.len()),
        (GETTER, GETTER_BYTES.len()),
        (SWITCH, SWITCH_BYTES.len()),
        (HANDED, HANDED_BYTES.len()),
    ];
    if regions.iter().any(|&(at, len)| at + len > size) || COUNT + 4 > size || MANAGER + 8 > size {
        return Ok(Patched::Failed("outside the image"));
    }
    // SAFETY: inside the mapped image (checked above).
    let [effect, play_head, getter, switch, handed] = regions
        .map(|(at, len)| unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) });
    if let Err(what) = check(effect, play_head, getter, switch, handed) {
        tracing::warn!(what, "first person: the cameras' fade differs");
        return Ok(Patched::Differs);
    }
    TITLE_PLAY.store(base + PLAY, Relaxed);
    MANAGER_AT.store(base + MANAGER, Relaxed);
    // SAFETY: the title's two instructions, whose bytes were just checked (no branch enters them:
    // the function's one branch before them goes past them); the stub writes the fifth argument as
    // they did and calls a hook of the call's signature with one more; nothing runs yet.
    let done = unsafe {
        pengvin_loader::detour::call_stub(
            base + SITE,
            &EFFECT_BYTES[CALL..],
            &stub(play as *const () as usize),
        )
    };
    match done {
        Ok(()) => {
            COUNT_AT.store(base + COUNT, Relaxed);
            Ok(Patched::Done)
        }
        Err(error) => super::failed(error),
    }
}
