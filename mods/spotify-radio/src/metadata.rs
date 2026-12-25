// SPDX-License-Identifier: GPL-3.0-or-later
// Layout-refresh contracts from MetadataPreview.h / MetadataUiPass.h.
use crate::{
    LIFETIME, SERVICES, Services,
    backend::{Info, now, radio_on},
    title::HOOK_GATE,
};
use pengvin_mod::{Install, Regs};
use std::{
    cell::{Cell, RefCell},
    sync::Mutex,
};
const MEDIA: u32 = 0xf73ec61a;
const SONG: u32 = 0x9809dd82;
const ARTIST: u32 = 0x9cd9cb41;
const TEXT: u32 = 0xb5a7cd47;
const RAW: u32 = 0x6844ca32;
#[derive(Default, Clone, Copy)]
pub struct Hints {
    pub station: u32,
    pub prompt: u32,
    pub volume: u32,
    pub style_off: u32,
    pub label_at: u64,
    pub prompt_at: u64,
}
#[derive(Default)]
struct Ui {
    on_foot: bool,
    powered: bool,
    info: Info,
    hints: Hints,
}
static UI: Mutex<Ui> = Mutex::new(Ui {
    on_foot: false,
    powered: false,
    info: Info {
        size: 0,
        abi: 0,
        title: [0; 512],
        artist: [0; 512],
        status: [0; 256],
        captured: 0,
        rendered: 0,
        underruns: 0,
        overruns: 0,
        routed: 0,
        playing: 0,
        artwork_revision: 0,
    },
    hints: Hints {
        station: 0,
        prompt: 0,
        volume: 0,
        style_off: 0,
        label_at: 0,
        prompt_at: 0,
    },
});
thread_local! { static SETTING:Cell<bool>=const {Cell::new(false)}; }
struct WrittenText {
    context: usize,
    slots: usize,
    index: usize,
    widget: usize,
    original: Vec<u8>,
    value: Vec<u8>,
}
thread_local! {
    static WRITTEN: RefCell<[Option<WrittenText>; 3]> = const { RefCell::new([None, None, None]) };
}
unsafe extern "C" {
    fn sr_portable_prompt(text: *const u8) -> u32;
}
pub fn set_on_foot(on_foot: bool) {
    let mut ui = UI.lock().unwrap_or_else(|e| e.into_inner());
    ui.on_foot = on_foot;
    if !on_foot {
        ui.hints = Hints::default();
    }
}
pub fn hints() -> Hints {
    UI.lock().unwrap_or_else(|e| e.into_inner()).hints
}
pub fn publish(info: Option<Info>, flags: u32) {
    let mut ui = UI.lock().unwrap_or_else(|e| e.into_inner());
    ui.powered = radio_on(flags);
    if let Some(info) = info {
        ui.info = info;
    }
}
pub fn validate(s: &Services) -> bool {
    [
        (
            0x530d5e0,
            &[0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x8b][..],
        ),
        (
            0x530d3f2,
            &[0x48, 0x89, 0xf1, 0xe8, 0xe6, 0x01, 0x00, 0x00][..],
        ),
        (
            0x530d61d,
            &[
                0x48, 0x8b, 0x86, 0xe8, 0x12, 0x00, 0x00, 0x48, 0x8b, 0x0c, 0xf8,
            ][..],
        ),
        (
            0x22b8850,
            &[
                0x56, 0x48, 0x83, 0xec, 0x30, 0x8b, 0x02, 0x3d, 0x31, 0xca, 0x44, 0x68,
            ][..],
        ),
        (
            0xb84d20,
            &[
                0x56, 0x48, 0x83, 0xec, 0x20, 0x48, 0x89, 0xce, 0xe8, 0x23, 0x03, 0, 0,
            ][..],
        ),
    ]
    .iter()
    .all(|(r, b)| s.matches(*r, b))
        && s.ptr(s.host.base + 0x61a2c90 + 0x168) == Some(s.host.base + 0x22b8850)
}
pub fn stage(s: &Services, install: &mut Install) -> bool {
    // Seven bytes are whole, position-independent instructions: push rsi/rdi/rbx; sub rsp,32.
    unsafe {
        install.entry(
            s.host.base + 0x530d5e0,
            &[0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20],
            layout,
            Some(&HOOK_GATE),
        ) && install.entry(
            s.host.base + 0x22b8850,
            &[0x56, 0x48, 0x83, 0xec, 0x30],
            observe_update,
            Some(&HOOK_GATE),
        )
    }
}
fn text(s: &Services, widget: usize) -> Option<Vec<u8>> {
    let p = s.u64(widget + 0x190)? as usize;
    if p == 0 {
        return Some(vec![0]);
    }
    let mut out = Vec::new();
    for i in 0..512 {
        let b = s.u8(p + i)?;
        out.push(b);
        if b == 0 {
            return Some(out);
        }
    }
    None
}
fn name(s: &Services, widget: usize) -> Option<u32> {
    if s.ptr(widget)? != s.host.base + 0x61a2c90 || s.u32(widget + 0x80)? != 0x2c790e9c {
        return None;
    }
    s.u32(widget + 0x134)
}
fn ours(text: &[u8]) -> bool {
    text.strip_suffix(&[0]).is_some_and(|t| {
        t.eq_ignore_ascii_case(b"Spotify") || t.eq_ignore_ascii_case(b"Spotify Radio")
    })
}
fn registry(s: &Services, context: usize) -> Option<(usize, usize)> {
    let count = s.u32(context + 0x12e4)? as usize;
    if count == 0 || count > 4096 {
        return None;
    }
    Some((s.ptr(context + 0x12e8)?, count))
}
fn live(s: &Services, context: usize, index: usize, expected: u32) -> Option<usize> {
    let (slots, count) = registry(s, context)?;
    if index >= count {
        return None;
    }
    let widget = s.ptr(slots + index * 8)?;
    (name(s, widget)? == expected && s.u32(widget + 0x130)? as usize == index).then_some(widget)
}
fn bounded(value: &[u8]) -> Vec<u8> {
    let end = value.iter().position(|b| *b == 0).unwrap_or(value.len());
    let mut end = end.min(191);
    while end > 0 && end < value.len() && value[end] & 0xc0 == 0x80 {
        end -= 1
    }
    let mut v = value[..end].to_vec();
    v.push(0);
    v
}
fn owned(s: &Services, context: usize, label: usize) -> bool {
    crate::wheel::selected(s, context).unwrap_or_else(|| {
        live(s, context, label, MEDIA)
            .and_then(|w| text(s, w))
            .is_some_and(|v| ours(&v))
    })
}
fn bind(
    s: &Services,
    context: usize,
    label: usize,
    index: usize,
    expected: u32,
    value: &[u8],
) -> Option<()> {
    if !owned(s, context, label) {
        return None;
    }
    let widget = live(s, context, index, expected)?;
    let original = text(s, widget)?;
    if original.as_slice() == value {
        return Some(());
    }
    s.call(0x22b8850, &[widget as u64, &TEXT as *const _ as u64])?;
    if live(s, context, index, expected)? != widget || !owned(s, context, label) {
        return None;
    }
    s.call(0xb84d20, &[widget as u64, value.as_ptr() as u64])?;
    if live(s, context, index, expected)? != widget {
        return None;
    }
    if let Some(field) = [MEDIA, SONG, ARTIST].iter().position(|n| *n == expected) {
        let (slots, _) = registry(s, context)?;
        WRITTEN.with(|written| {
            let mut written = written.borrow_mut();
            let original = match written[field].take() {
                Some(previous)
                    if previous.context == context
                        && previous.slots == slots
                        && previous.index == index
                        && previous.widget == widget
                        && previous.value == original =>
                {
                    previous.original
                }
                _ => original,
            };
            written[field] = Some(WrittenText {
                context,
                slots,
                index,
                widget,
                original,
                value: value.to_vec(),
            });
        });
    }
    s.call(0x22b8850, &[widget as u64, &RAW as *const _ as u64])?;
    Some(())
}
fn clear_written(s: &Services, context: usize, label: usize) {
    let written = WRITTEN.with(|w| std::mem::take(&mut *w.borrow_mut()));
    for (entry, expected) in written.into_iter().zip([MEDIA, SONG, ARTIST]) {
        let Some(entry) = entry else { continue };
        // The title can leave track fields untouched while its radio is off.
        // Remove only our last value in the same live field, never newer native
        // metadata or a replacement widget. Restore the native station label
        // (usually "OFF"); discard Spotify's track data rather than restoring
        // an old song belonging to another station. OFF is shared native state,
        // not track data: the title may reuse it without rewriting the field.
        if entry.context != context
            || registry(s, context).map(|r| r.0) != Some(entry.slots)
            || live(s, context, entry.index, expected) != Some(entry.widget)
            || text(s, entry.widget).as_deref() != Some(entry.value.as_slice())
            || owned(s, context, label)
            || (expected == SONG && entry.value == b"OFF\0")
        {
            continue;
        }
        let value = if expected == MEDIA {
            entry.original.as_slice()
        } else {
            b" \0"
        };
        if s.call(0xb84d20, &[entry.widget as u64, value.as_ptr() as u64])
            .is_some()
            && live(s, context, entry.index, expected) == Some(entry.widget)
        {
            let _ = s.call(0x22b8850, &[entry.widget as u64, &RAW as *const _ as u64]);
        }
    }
}
fn refresh(s: &Services, context: usize) -> Option<()> {
    let (slots, count) = registry(s, context)?;
    let (info, powered) = {
        let ui = UI.try_lock().ok()?;
        (ui.info.clone(), ui.powered)
    };
    let Some(fields) = crate::wheel::fields(s, context, slots, count) else {
        return Some(());
    };
    let mut hint = Hints::default();
    let now = now() / 1_000_000;
    // Only prompt widgets need a scan; radio text indices are cached and revalidated.
    if UI.try_lock().ok()?.on_foot {
        for index in 0..count {
            let Some(widget) = s.ptr(slots + index * 8) else {
                continue;
            };
            if name(s, widget).is_none() {
                continue;
            }
            if let Some(value) = text(s, widget) {
                let p = unsafe { sr_portable_prompt(value.as_ptr()) };
                if p & 255 != 0 {
                    hint.prompt = p & 255;
                    hint.prompt_at = now;
                }
                if p >> 8 != 0 {
                    hint.volume = p >> 8;
                }
            }
        }
    }
    crate::wheel::update(s, context);
    let label = fields[0]?;
    let preview = owned(s, context, label);
    hint.station = if preview { 1 } else { 2 };
    hint.label_at = if hint.station == 1 { now } else { 0 };
    if let Some(song) = fields[1] {
        hint.style_off = u32::from(s.u32(live(s, context, song, SONG)? + 0x12c)? == 0x44fe7615)
    }
    {
        let mut ui = UI.try_lock().ok()?;
        if ui.hints.station == hint.station {
            if hint.volume == 0 {
                hint.volume = ui.hints.volume
            }
            if hint.prompt == 0 {
                hint.prompt = ui.hints.prompt;
                hint.prompt_at = ui.hints.prompt_at
            }
        }
        if ui.on_foot {
            ui.hints = hint;
        }
    }
    if !preview {
        clear_written(s, context, label);
        return Some(());
    }
    // The powered-off wheel uses a generic native label even over Spotify.
    // Its original value is restored along with the track fields on detune.
    bind(s, context, label, label, MEDIA, b"Spotify\0")?;
    let song = fields[1]?;
    let mut title = if powered {
        bounded(&info.title)
    } else {
        b"OFF\0".to_vec()
    };
    // The silent station template collapses its separate artist row.
    // Keep both values in the visible track row.
    if powered && info.artist[0] != 0 {
        title.pop();
        if !title.is_empty() {
            title.extend_from_slice(b" - ");
        }
        title.extend_from_slice(&bounded(&info.artist));
        title = bounded(&title);
    }
    let title = if title == [0] { b" \0".to_vec() } else { title };
    bind(s, context, label, song, SONG, &title)?;
    if let Some(artist) = fields[2] {
        bind(s, context, label, artist, ARTIST, b" \0")?;
    }
    Some(())
}
// Incoming action labels can be transient and disappear in the original updater.
// Observe before it runs, using the same widget contracts as the layout pass.
unsafe extern "win64" fn observe_update(regs: *mut Regs) {
    let _ = std::panic::catch_unwind(|| {
        let Ok(_lifetime) = LIFETIME.try_read() else {
            return;
        };
        if HOOK_GATE.load(std::sync::atomic::Ordering::Acquire) == 0 || SETTING.with(|v| v.get()) {
            return;
        }
        let Some(s) = SERVICES.get() else { return };
        let widget = unsafe { (*regs).rcx as usize };
        let property = unsafe { (*regs).rdx as usize };
        if !matches!(s.u32(property), Some(TEXT | RAW)) {
            return;
        }
        let Some(n) = name(s, widget) else { return };
        let Some(value) = text(s, widget) else { return };
        let Ok(mut ui) = UI.try_lock() else { return };
        if !ui.on_foot {
            return;
        }
        let now = now() / 1_000_000;
        if n == MEDIA {
            let station = if ours(&value) { 1 } else { 2 };
            if ui.hints.station != station {
                ui.hints = Hints::default();
            }
            ui.hints.station = station;
            ui.hints.label_at = if station == 1 { now } else { 0 };
        } else if n != SONG && n != ARTIST && ui.hints.station == 1 {
            let p = unsafe { sr_portable_prompt(value.as_ptr()) };
            if p & 255 != 0 {
                ui.hints.prompt = p & 255;
                ui.hints.prompt_at = now;
            }
            if p >> 8 != 0 {
                ui.hints.volume = p >> 8;
            }
        }
    });
}
unsafe extern "win64" fn layout(regs: *mut Regs) {
    let _ = std::panic::catch_unwind(|| {
        let Ok(_lifetime) = LIFETIME.try_read() else {
            return;
        };
        if HOOK_GATE.load(std::sync::atomic::Ordering::Acquire) == 0
            || SETTING.with(|v| v.replace(true))
        {
            return;
        }
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                SETTING.with(|v| v.set(false));
            }
        }
        let _reset = Reset;
        if let Some(s) = SERVICES.get() {
            let _ = refresh(s, unsafe { (*regs).rcx as usize });
        }
    });
}
