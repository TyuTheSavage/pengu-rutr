//! The Controls section draws each controller with a line from every bound button to what it does, and the keyboard
//! with each key tinted by how many of the title's actions it has.

use std::fmt::Write;

use pengvin_gui::locale::en;
use pengvin_gui::{Callout, ControlsLayout, KeyCap};
use rico::keyboard_events::{DEFAULT_KEY_BINDS, bindings};
use serde_json::Value;

use super::view::{model, s};

const ANCHORS: &str = include_str!("../../../../crates/pengvin-gui/assets/controllers/anchors.json");

/// In the order of the section's device picker; the keyboard is last.
pub const DEVICES: [&str; 6] = ["xbox", "dualsense", "ds4", "switch-pro", "steam-controller", "keyboard"];

/// Room beside a controller for its labels, in drawing units.
const SIDE: f32 = 260.0;
/// The least distance between two labels.
const ROW: f32 = 34.0;
/// Rebinding a key shows this many of its actions.
pub const SLOTS: usize = 4;

struct Mark {
    label: String,
    x: f32,
    y: f32,
}

fn point(device: &Value, id: &str) -> Option<(f32, f32)> {
    let at = device.get(id)?.as_array()?;
    Some((at.first()?.as_f64()? as f32, at.get(1)?.as_f64()? as f32))
}

/// The launcher's own controls: what each button does in PengVIn's menus.
fn pad_marks(device: &Value) -> Vec<Mark> {
    // A pad without a d-pad moves with its left trackpad.
    let ends: Vec<_> = ["dpad-up", "dpad-down", "dpad-left", "dpad-right"].iter().filter_map(|id| point(device, id)).collect();
    let dpad = if ends.len() == 4 {
        Some((ends.iter().map(|p| p.0).sum::<f32>() / 4.0, ends.iter().map(|p| p.1).sum::<f32>() / 4.0))
    } else {
        point(device, "lpad")
    };
    [("a", en("Select")), ("b", en("Back")), ("lb", en("Previous tab")), ("rb", en("Next tab")), ("ls", en("Move"))]
        .into_iter()
        .filter_map(|(id, label)| point(device, id).map(|(x, y)| Mark { label: label.to_owned(), x, y }))
        .chain(dpad.map(|(x, y)| Mark { label: en("Move").to_owned(), x, y }))
        .collect()
}

/// The anchor of a key as the title's key bindings name it.
fn key_id(key: &str) -> String {
    let named = match key {
        "Shift" => "lshift",
        "Ctrl" => "lctrl",
        "Alt" => "lalt",
        "RightShift" => "rshift",
        "RightCtrl" => "rctrl",
        "RightAlt" => "ralt",
        "CapsLock" => "caps",
        "Insert" => "ins",
        "Delete" => "del",
        "PageUp" => "pgup",
        "PageDown" => "pgdn",
        "ArrowUp" => "up",
        "ArrowDown" => "down",
        "ArrowLeft" => "left",
        "ArrowRight" => "right",
        "LeftBracket" => "lbracket",
        "RightBracket" => "rbracket",
        "Backquote" => "grave",
        _ => "",
    };
    let id = if !named.is_empty() {
        named.to_owned()
    } else if let Some(n) = key.strip_prefix("Numpad") {
        format!("num{n}")
    } else {
        key.to_ascii_lowercase()
    };
    format!("key-{id}")
}

/// Spreads positions so neighbours keep `gap` apart, inside `low..=high`, moving each as little as it can.
fn spread(wanted: &[f32], gap: f32, low: f32, high: f32) -> Vec<f32> {
    let mut at: Vec<f32> = Vec::with_capacity(wanted.len());
    for &w in wanted {
        let floor = at.last().map_or(low, |last| last + gap);
        at.push(w.max(floor));
    }
    // What ran past the end pushes back towards the start.
    let mut ceiling = high;
    for place in at.iter_mut().rev() {
        *place = place.min(ceiling);
        ceiling = *place - gap;
    }
    at
}

fn pad_layout(marks: Vec<Mark>, width: f32, height: f32) -> ControlsLayout {
    let mut lines = String::new();
    let mut callouts = Vec::new();
    for right in [false, true] {
        let mut side: Vec<_> = marks.iter().filter(|m| (m.x >= width / 2.0) == right).collect();
        side.sort_by(|a, b| a.y.total_cmp(&b.y));
        let ys = spread(&side.iter().map(|m| m.y).collect::<Vec<_>>(), ROW, ROW / 2.0, height - ROW / 2.0);
        for (mark, y) in side.into_iter().zip(ys) {
            let (x, end, text) = if right { (SIDE + mark.x, SIDE + width + 12.0, SIDE + width + 20.0) } else { (SIDE + mark.x, SIDE - 12.0, SIDE - 20.0) };
            let elbow = if right { (SIDE + width - 30.0).max(x) } else { (SIDE + 30.0).min(x) };
            let _ = write!(lines, "M {x} {} L {elbow} {y} L {end} {y} ", mark.y);
            callouts.push(Callout { label: s(&mark.label), x: text, y, align: if right { 0 } else { 2 }, dot_x: x, dot_y: mark.y });
        }
    }
    ControlsLayout {
        width: width + SIDE * 2.0,
        height,
        glyph_x: SIDE,
        glyph_y: 0.0,
        glyph_width: width,
        glyph_height: height,
        lines: s(lines),
        callouts: model(callouts),
    }
}

/// Every device's drawing, in the order of [`DEVICES`]. The keyboard has no labels: its keys are drawn by [`keycaps`].
pub fn layouts() -> Vec<ControlsLayout> {
    let anchors: Value = serde_json::from_str(ANCHORS).unwrap_or_default();
    DEVICES
        .iter()
        .map(|name| {
            let device = &anchors[*name];
            let (width, height) = point(device, "view").unwrap_or((800.0, 520.0));
            if *name == "keyboard" {
                return ControlsLayout { width, height, glyph_width: width, glyph_height: height, ..Default::default() };
            }
            pad_layout(pad_marks(device), width, height)
        })
        .collect()
}

/// Every action a key can take, the best-known first, as the rebind lists offer them.
pub fn actions(text: &str, common: &[&str]) -> Vec<String> {
    let mut all: Vec<String> = [DEFAULT_KEY_BINDS, text]
        .iter()
        .filter_map(|text| bindings(text).ok())
        .flatten()
        .filter(|b| !b.action.starts_with("0x"))
        .map(|b| b.action.to_owned())
        .collect();
    all.sort_by_key(|action| (common.iter().position(|c| c == action).unwrap_or(common.len()), action.clone()));
    all.dedup();
    all
}

/// The actions on `key` that rebinding it can change, in the file's order: the ones without a condition.
pub fn on_key(text: &str, key: &str) -> Vec<String> {
    bindings(text)
        .unwrap_or_default()
        .iter()
        .filter(|b| b.qualifier.is_empty() && b.key.eq_ignore_ascii_case(key))
        .map(|b| b.action.to_owned())
        .collect()
}

/// The keyboard's keys, each with what it is bound to. `names` are the key names the bindings file takes.
pub fn keycaps(text: &str, names: &str, actions: &[String], readable: impl Fn(&str) -> String) -> Vec<KeyCap> {
    let anchors: Value = serde_json::from_str(ANCHORS).unwrap_or_default();
    let device = &anchors["keyboard"];
    let rows = bindings(text).unwrap_or_default();
    let Some(ids) = device.as_object() else { return Vec::new() };
    ids.keys()
        .filter(|id| id.starts_with("key-"))
        .filter_map(|id| {
            let (x, y) = point(device, id)?;
            let (w, h) = point(&device["size"], id).unwrap_or((40.0, 40.0));
            let name = names.split_whitespace().find(|name| key_id(name) == *id).unwrap_or_default();
            let bound: Vec<_> = rows.iter().filter(|b| !name.is_empty() && b.key.eq_ignore_ascii_case(name)).map(|b| readable(b.action)).collect();
            let editable = if name.is_empty() { Vec::new() } else { on_key(text, name) };
            let chosen = (0..SLOTS)
                .map(|slot| editable.get(slot).and_then(|action| actions.iter().position(|a| a == action)).map_or(0, |at| at as i32 + 1))
                .collect();
            Some(KeyCap {
                id: s(id),
                name: s(name),
                x: x - w / 2.0,
                y: y - h / 2.0,
                width: w,
                height: h,
                count: bound.len() as i32,
                summary: s(bound.join(" · ")),
                chosen: model(chosen),
                more: editable.len().saturating_sub(SLOTS) as i32,
            })
        })
        .collect()
}
