use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};

pub const BINDING: (&str, &str) = ("PARTIAL_PRESS", "Insert");
pub(super) const KEY: u32 = 0x2D;

const STEP: u8 = 5;
const LOWEST: u8 = 5;
const START: u8 = 50;

pub(super) const MOVE: usize = 0;
const TRIGGERS: [(u32, &str); 2] = [(0x300c, "Right trigger"), (0x3009, "Left trigger")];

static ON: AtomicBool = AtomicBool::new(false);
static LEVELS: [AtomicU8; 3] = [const { AtomicU8::new(START) }; 3];
static SELECTED: AtomicUsize = AtomicUsize::new(MOVE);

pub struct Row {
    pub label: &'static str,
    pub percent: u8,
    pub held: bool,
}

pub struct View {
    pub rows: Vec<Row>,
    pub selected: Option<usize>,
}

pub(crate) fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

pub(super) fn toggle() -> bool {
    let on = !ON.fetch_xor(true, Ordering::Relaxed);
    tracing::info!(target: "keyboard_events", on, levels = ?[0, 1, 2].map(percent), "partial press");
    on
}

pub(super) fn part(source: u32) -> usize {
    TRIGGERS.iter().position(|&(trigger, _)| trigger == source).map_or(MOVE, |index| index + 1)
}

pub(super) fn percent(part: usize) -> u8 {
    LEVELS[part].load(Ordering::Relaxed)
}

pub(super) fn scale(part: usize) -> f32 {
    if on() { f32::from(percent(part)) / 100.0 } else { 1.0 }
}

pub(super) fn select(part: usize) {
    SELECTED.store(part, Ordering::Relaxed);
}

fn stepped(percent: u8, notches: i32) -> u8 {
    let moved = i32::from(percent) + notches.clamp(-100, 100) * i32::from(STEP);
    moved.clamp(i32::from(LOWEST), 100) as u8
}

pub fn scroll(notches: i32) -> bool {
    if notches == 0 || !on() {
        return false;
    }
    let part = SELECTED.load(Ordering::Relaxed);
    let was = percent(part);
    let now = stepped(was, notches);
    LEVELS[part].store(now, Ordering::Relaxed);
    if now != was {
        tracing::info!(target: "keyboard_events", part, percent = now, "partial press level");
    }
    true
}

fn label(source: u32, fallback: &'static str) -> &'static str {
    let Some(vk) = super::home_key(&super::profile().homes, source, true) else {
        return fallback;
    };
    match vk {
        0x7c => "Left click",
        0x7d => "Right click",
        0x7e => "Middle click",
        0x7f => "Mouse 4",
        0x80 => "Mouse 5",
        _ => super::key_token(vk).unwrap_or(fallback),
    }
}

pub fn view() -> Option<View> {
    if super::eases_triggers(super::capture()) {
        if super::pad_first() {
            return None;
        }
        let row = |(source, name)| {
            let level = super::drill::level(source);
            Row { label: label(source, name), percent: (level * 100.0).round() as u8, held: level > 0.0 }
        };
        return Some(View { rows: TRIGGERS.into_iter().rev().map(row).collect(), selected: None });
    }
    if !on() {
        return None;
    }
    let mut held = [false; 3];
    for h in super::HELD.lock().unwrap_or_else(|p| p.into_inner()).iter().filter(|h| h.axis) {
        held[h.part()] = true;
    }
    let [(right, right_name), (left, left_name)] = TRIGGERS;
    Some(View {
        rows: vec![
            Row { label: "Move", percent: percent(MOVE), held: held[MOVE] },
            Row { label: label(right, right_name), percent: percent(1), held: held[1] },
            Row { label: label(left, left_name), percent: percent(2), held: held[2] },
        ],
        selected: Some(SELECTED.load(Ordering::Relaxed)),
    })
}
