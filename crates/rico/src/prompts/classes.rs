//! The title's `getDefinition` native (+0x58f2af0, Series 1.0.2.1) passes the name to a lookup (+0x58f2b90: `(domain, vm, result, text, length)`), wrapped here.

use pengvin_probe::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate::keyboard_events as events;

/// The lookup by name and its first 14 bytes (`push rsi; push rdi; push rbx; sub rsp, 0x60;
/// mov eax, [rsp+0xa0]`, all position independent).
const LOOKUP: usize = 0x58f_2b90;
const LOOKUP_HEAD: [u8; 14] = [
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x60, 0x8b, 0x84, 0x24, 0xa0, 0x00, 0x00, 0x00,
];

const CLASS_PREFIX: &[u8] = b"input_icons.Main_Button_";

const LEFT_STICK: [i32; 9] = [12, 13, 14, 15, 17, 18, 19, 20, 58];

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);

type Lookup = unsafe extern "win64" fn(usize, usize, usize, *const u8, usize) -> usize;

/// The title's pictures of the two triggers.
const TRIGGERS: [i32; 2] = [35, 37];

/// Whether `number` is a trigger's prompt: its picture, or the cap of a mouse button that is its
/// key (`caps`; -1: not drawn).
fn is_trigger(number: i32, caps: [i32; 2]) -> bool {
    TRIGGERS.contains(&number) || (number >= 0 && caps.contains(&number))
}

fn lock<T>(mutex: &Mutex<T>) -> pengvin_probe::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|p| p.into_inner())
}

fn shown_as(number: i32) -> i32 {
    if let Some(picture) = super::pressed_picture(number) {
        return super::controller_picture(picture)
            .or_else(|| super::control_scheme_picture(picture))
            .unwrap_or(picture);
    }
    if let Some(picture) = super::controller_picture(number).or_else(|| super::control_scheme_picture(number)) {
        return picture;
    }
    if is_trigger(number, [-1; 2]) && events::typing_screen_up() {
        events::note_trigger_prompt();
        if let Some(typing) = super::typing_picture() {
            return typing;
        }
    }
    if matches!(number, 27 | 28)
        && let Some(cap) = super::lock_on_cap()
    {
        return cap;
    }
    if LEFT_STICK.contains(&number) && minigame_lately() {
        let w = super::icon_number_for(0x57 << 16 | 0x30ff, 0, 0);
        if w >= 0 {
            return w;
        }
    }
    // A stick axis's picture in a vehicle (W/S, A/D art): the keys whose stick lines hold that axis
    // there (the forklift's forks on Shift / Ctrl), when two keys do.
    if let Some(code) = axis_picture_source(number)
        && let Some(cap) = super::vehicle_stick_cap(code, None, events::vehicle_stick_keys(code))
    {
        return cap;
    }
    if let Some((code, a, b)) = super::pad_source_of_picture(number) {
        // No key does it here: "?", so a missing binding shows.
        return super::live_key_cap(code, a, b).unwrap_or_else(|| match super::unbound_cap() {
            Some(unbound) => {
                super::log_unbound("class", number, code, a, b);
                unbound
            }
            None => number,
        });
    }
    number
}

/// The left stick's axis a whole-axis picture shows: 18 its Y (W/S), 19 its X (A/D).
fn axis_picture_source(number: i32) -> Option<u32> {
    match number {
        18 => Some(0x3011),
        19 => Some(0x3010),
        _ => None,
    }
}

/// A minigame's prompts fade out after it ends: its left-stick pictures keep its key this long.
const MINIGAME_FADE: Duration = Duration::from_millis(1500);

/// Whether a minigame is on, or ended less than [`MINIGAME_FADE`] ago.
fn minigame_lately() -> bool {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    let mut last = lock(&LAST);
    if events::minigame_now() {
        *last = Some(Instant::now());
        return true;
    }
    last.is_some_and(|t| t.elapsed() < MINIGAME_FADE)
}

/// Cached for 100 ms per picture and device, as every icon asks every frame.
fn live_shown(number: i32) -> i32 {
    static KEPT: Mutex<Vec<(i32, u8, Instant, i32)>> = Mutex::new(Vec::new());
    // The typing test's letters change with every key: not kept. A trigger's prompt is its
    // picture, or the cap of the mouse button that is its key.
    let mouse = |token| super::cap(token).unwrap_or(-1);
    if events::typing_screen_up() && is_trigger(number, [mouse("<RMB>"), mouse("<LMB>")]) {
        // The test is on only while this prompt is drawn: the screen's actions outlast it.
        events::note_trigger_prompt();
        if events::typing_on()
            && let Some(typing) = super::typing_picture()
        {
            return typing;
        }
    }
    // Opening the control scheme changes this picture without changing devices.
    // Resolve it before the per-device cache so a key never sticks on the diagram.
    if let Some(axis) = u32::try_from(number).ok().and_then(super::axis_pad_picture) {
        return super::controller_picture(axis)
            .or_else(|| super::control_scheme_picture(axis))
            .unwrap_or(number);
    }
    let pad = match (events::pad_first(), events::playstation(), events::nintendo(), events::steam()) {
        (false, ..) => 0u8,
        (true, true, ..) => 2,
        (true, false, true, _) => 3,
        (true, false, false, true) => 4,
        (true, false, false, false) => 1,
    };
    // The cache is keyed by picture and device, not by action. Never reuse
    // quick equip's Tab for pickup, or cache the pickup key for the next LB.
    if pad == 0 && [0x3008, 0x300b].into_iter().any(|button| super::title_icon(button, 0, 0) == Some(number))
        && super::control_scheme_picture(number).is_none()
        && let Some(cap) = events::interaction_picture_key(number as u32).and_then(super::key_cap_for_vk)
    {
        return cap;
    }
    let now = Instant::now();
    let fresh = |&&(n, p, at, _): &&(i32, u8, Instant, i32)| n == number && p == pad && now.duration_since(at).as_millis() < 100;
    if let Some(&(.., shown)) = lock(&KEPT).iter().find(fresh) {
        return shown;
    }
    let shown = match u32::try_from(number) {
        Ok(cap) if super::is_key_cap(cap) => super::controller_picture_for_cap(cap).unwrap_or(number),
        _ => shown_as(number),
    };
    let mut kept = lock(&KEPT);
    kept.retain(|&(n, _, at, _)| n != number && now.duration_since(at).as_secs() < 5);
    kept.push((number, pad, now, shown));
    shown
}

fn live_answer(name: &[u8]) -> Option<&'static [u8]> {
    let asked = name.strip_prefix(b"rico:")?;
    let split = asked.windows(2).position(|w| w == b"::")?;
    let mut dotted = asked[..split].to_vec();
    dotted.push(b'.');
    dotted.extend_from_slice(&asked[split + 2..]);
    let (at, number) = icon_number(&dotted)?;
    let picture = u32::try_from(number).ok()?.checked_sub(super::LIVE_BASE)?;
    events::note_prompt_picture(picture);
    let shown = live_shown(i32::try_from(picture).ok()?);
    events::note_shown_picture(picture, shown);
    Some(name_for(&dotted[..at], super::built_as(shown)))
}

fn icon_number(name: &[u8]) -> Option<(usize, i32)> {
    let at = name
        .windows(CLASS_PREFIX.len())
        .rposition(|w| w == CLASS_PREFIX)?
        + CLASS_PREFIX.len();
    let digits = std::str::from_utf8(&name[at..]).ok()?;
    Some((at, digits.parse().ok()?))
}

fn name_for(prefix: &[u8], number: i32) -> &'static [u8] {
    static NAMES: Mutex<Vec<(Vec<u8>, &'static [u8])>> = Mutex::new(Vec::new());
    let mut name = prefix.to_vec();
    name.extend_from_slice(number.to_string().as_bytes());
    let mut names = lock(&NAMES);
    if let Some((_, kept)) = names.iter().find(|(n, _)| *n == name) {
        return kept;
    }
    let mut text = name.clone();
    text.push(0);
    let kept: &'static [u8] = Box::leak(text.into_boxed_slice());
    names.push((name, kept));
    kept
}

fn listening() -> bool {
    crate::settings::settings().rico.listen
}

fn answer(name: &[u8]) -> Option<&'static [u8]> {
    if let Some(answer) = live_answer(name) {
        if cfg!(feature = "diagnostics") || listening() {
            static SEEN: Mutex<Vec<(Vec<u8>, &'static [u8])>> = Mutex::new(Vec::new());
            static SAID: AtomicUsize = AtomicUsize::new(0);
            let mut seen = lock(&SEEN);
            let known = seen.iter().position(|(n, _)| n.as_slice() == name);
            let changed = known.is_none_or(|i| !std::ptr::eq(seen[i].1, answer));
            match known {
                Some(i) => seen[i].1 = answer,
                None if seen.len() < 4000 => seen.push((name.to_vec(), answer)),
                None => {}
            }
            drop(seen);
            if changed && (listening() || SAID.fetch_add(1, Ordering::Relaxed) < 40) {
                tracing::info!(asked = %String::from_utf8_lossy(name), shown = %String::from_utf8_lossy(&answer[..answer.len() - 1]), pad = events::pad_first(), "prompts: live icon");
            }
        }
        return Some(answer);
    }
    let (at, number) = icon_number(name)?;
    if u32::try_from(number).is_ok_and(super::is_live) {
        events::note_prompt_picture(number as u32);
        return Some(name_for(&name[..at], number + super::LIVE_BASE as i32));
    }
    // (Without a live icon for it, the turned right stick is asked here: review of #1905.)
    if let Ok(n) = u32::try_from(number) {
        events::note_prompt_picture(n);
    }
    let shown = shown_as(number);
    if listening() {
        static SEEN: Mutex<Vec<(i32, i32, bool)>> = Mutex::new(Vec::new());
        let minigame = events::minigame_now();
        let mut seen = lock(&SEEN);
        if !seen.contains(&(number, shown, minigame)) && seen.len() < 2000 {
            seen.push((number, shown, minigame));
            let hotwire = events::hotwire_flags().map(|f| format!("{f:x}")).join(",");
            tracing::info!(name = %String::from_utf8_lossy(name), number, shown, minigame, hotwire, "prompts: icon class");
        }
    }
    (shown != number).then(|| name_for(&name[..at], shown))
}

unsafe extern "win64" fn lookup(
    domain: usize,
    vm: usize,
    result: usize,
    text: *const u8,
    len: usize,
) -> usize {
    let len = len & 0xffff_ffff;
    let (mut text, mut len) = (text, len);
    // SAFETY: the name's characters, as the title's lookup is about to read them.
    if !text.is_null() && len < 256 && let Some(answer) = answer(unsafe { std::slice::from_raw_parts(text, len) }) {
        (text, len) = (answer.as_ptr(), answer.len() - 1);
    }
    // SAFETY: the trampoline runs the displaced head and goes on in the title's lookup, with the
    // name or ours in its place.
    unsafe {
        std::mem::transmute::<usize, Lookup>(ORIGINAL.load(Ordering::Relaxed))(
            domain, vm, result, text, len,
        )
    }
}

/// # Safety
/// Before any title thread runs; `base` is the mapped image.
pub(super) unsafe fn install(base: usize) -> bool {
    // SAFETY: per the caller.
    let placed =
        unsafe { crate::hooks::trampoline(base + LOOKUP, &LOOKUP_HEAD, lookup as Lookup as usize) };
    if let Some(original) = placed {
        ORIGINAL.store(original, Ordering::Relaxed);
    }
    placed.is_some()
}
