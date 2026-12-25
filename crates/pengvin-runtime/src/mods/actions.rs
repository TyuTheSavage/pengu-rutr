//! Host-managed hotkey action registry, chord formatting/parsing, cross-mod conflict
//! detection, input-edge arbitration, and `.pengvin/hotkeys.toml` persistence.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use pengvin_mod::actions::{ActionDesc, ActionFn, ActionId, KeyChord, PadChord};
use pengvin_mod::input::{
    MOD_ALT, MOD_CTRL, MOD_SHIFT, PAD_A, PAD_ALL_BUTTONS, PAD_B, PAD_DPAD_DOWN, PAD_DPAD_LEFT,
    PAD_DPAD_RIGHT, PAD_DPAD_UP, PAD_LEFT_SHOULDER, PAD_LEFT_THUMB, PAD_MENU, PAD_RIGHT_SHOULDER,
    PAD_RIGHT_THUMB, PAD_VIEW, PAD_X, PAD_Y, VK_0, VK_9, VK_A, VK_ADD, VK_BACK, VK_CAPITAL,
    VK_CONTROL, VK_DECIMAL, VK_DELETE, VK_DIVIDE, VK_DOWN, VK_END, VK_ESCAPE, VK_F1, VK_F12,
    VK_HOME, VK_INSERT, VK_LCONTROL, VK_LEFT, VK_LMENU, VK_LSHIFT, VK_MENU, VK_MULTIPLY, VK_NEXT,
    VK_NUMPAD0, VK_NUMPAD9, VK_OEM_1, VK_OEM_2, VK_OEM_3, VK_OEM_4, VK_OEM_5, VK_OEM_6, VK_OEM_7,
    VK_OEM_COMMA, VK_OEM_MINUS, VK_OEM_PERIOD, VK_OEM_PLUS, VK_PAUSE, VK_PRIOR, VK_RCONTROL,
    VK_RETURN, VK_RIGHT, VK_RMENU, VK_RSHIFT, VK_SHIFT, VK_SPACE, VK_SUBTRACT, VK_TAB, VK_UP, VK_Z,
};
use serde::{Deserialize, Serialize};

use super::packages::write_file_atomic;

const MOD_MASK: u8 = MOD_CTRL | MOD_SHIFT | MOD_ALT;
const MAX_ID_BYTES: usize = 128;
const MAX_LABEL_BYTES: usize = 256;
const MAX_DESC_BYTES: usize = 1024;

/// Snapshot of a registered mod action for the native Settings UI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RegisteredAction {
    pub id: ActionId,
    pub mod_id: String,
    pub action_id: String,
    pub label: String,
    pub description: String,
    pub default_key: KeyChord,
    pub default_pad: PadChord,
    pub key: KeyChord,
    pub pad: PadChord,
    pub consume: bool,
}

pub(super) enum Rebind {
    Key(KeyChord),
    Pad(PadChord),
    Clear,
}

#[derive(Clone)]
struct ActionEntry {
    info: RegisteredAction,
    callback: Option<ActionFn>,
    user: usize,
    pad_gate: PadGate,
}

impl ActionEntry {
    fn trigger(&self, pending: &mut Vec<PendingAction>) -> bool {
        if let Some(callback) = self.callback {
            pending.push(PendingAction { id: self.info.id, callback, user: self.user });
        }
        self.info.consume
    }
}

/// Progress of a multi-button pad chord toward firing (see [`step_pad_gate`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum PadGate {
    #[default]
    Idle,
    /// The first button is held without the rest.
    Armed,
    /// Fired; the rest must be released (first still held) to fire again.
    Active,
}

#[derive(Clone, Copy)]
struct PendingAction {
    id: ActionId,
    callback: ActionFn,
    user: usize,
}

#[derive(Default, Serialize, Deserialize)]
struct HotkeysFile {
    #[serde(default)]
    actions: BTreeMap<String, SavedChord>,
}

#[derive(Default, Clone, Serialize, Deserialize)]
struct SavedChord {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pad: Option<String>,
}

struct ActionState {
    hotkeys_path: PathBuf,
    sealed: bool,
    next_id: ActionId,
    saved_actions: BTreeMap<String, SavedChord>,
    entries: Vec<ActionEntry>,
    prev_pad_buttons: u32,
    held_consumed_pad: u32,
    pending: Vec<PendingAction>,
}

/// Host-managed hotkey registry, conflict detector, and script-thread action queue.
///
/// Holds no process-global state; every instance is isolated to its `root` directory.
pub(crate) struct ActionRegistry {
    state: Mutex<ActionState>,
}

impl ActionRegistry {
    /// Creates a registry backed by `<root>/.pengvin/hotkeys.toml`.
    pub(crate) fn new(root: &Path) -> Self {
        let hotkeys_path = root.join(".pengvin").join("hotkeys.toml");
        let loaded = load_hotkeys_file(&hotkeys_path);

        Self {
            state: Mutex::new(ActionState {
                hotkeys_path,
                sealed: false,
                next_id: 1,
                saved_actions: loaded.actions,
                entries: Vec::new(),
                prev_pad_buttons: 0,
                held_consumed_pad: 0,
                pending: Vec::new(),
            }),
        }
    }

    /// Seals registration after mod initialization completes. Later [`Self::register`] calls return `0`.
    pub(crate) fn seal_registration(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.sealed = true;
    }

    /// Registers a named action for `mod_id` during `pengvin_mod_entry`.
    ///
    /// Returns `0` if registration is sealed, `desc` is invalid, or `(mod_id, desc.id)` already exists.
    ///
    /// # Safety
    /// All [`pengvin_mod::Utf8`] pointers inside `desc` must be readable for the duration of this call.
    pub(crate) unsafe fn register(&self, mod_id: &str, desc: &ActionDesc) -> ActionId {
        if mod_id.is_empty() || (desc.size as usize) < size_of::<ActionDesc>() {
            return 0;
        }
        // SAFETY: caller guarantees `desc`'s UTF-8 slices are readable synchronously.
        let Some(action_id) = (unsafe { desc.id.text(MAX_ID_BYTES) }) else {
            return 0;
        };
        if action_id.trim().is_empty() {
            return 0;
        }
        // SAFETY: caller guarantees `desc`'s UTF-8 slices are readable synchronously.
        let Some(label_raw) = (unsafe { desc.label.text(MAX_LABEL_BYTES) }) else {
            return 0;
        };
        // SAFETY: caller guarantees `desc`'s UTF-8 slices are readable synchronously.
        let Some(description) = (unsafe { desc.description.text(MAX_DESC_BYTES) }) else {
            return 0;
        };
        let label = if label_raw.trim().is_empty() {
            action_id
        } else {
            label_raw
        };

        let default_key = normalize_key_chord(desc.default_key);
        let default_pad = normalize_pad_chord(desc.default_pad);

        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.sealed {
            return 0;
        }
        if state
            .entries
            .iter()
            .any(|e| e.info.mod_id == mod_id && e.info.action_id == action_id)
        {
            return 0;
        }
        let Some(id) = state.next_id.checked_add(0).filter(|&n| n != 0) else {
            return 0;
        };
        let Some(next) = id.checked_add(1) else {
            return 0;
        };
        state.next_id = next;

        let storage_key = action_storage_key(mod_id, action_id);
        let saved = state.saved_actions.get(&storage_key).cloned();

        let key = saved
            .as_ref()
            .and_then(|s| s.key.as_deref())
            .and_then(|text| match Self::parse_key(text) {
                Some(chord) => Some(chord),
                None => {
                    tracing::warn!(
                        action = %storage_key,
                        chord = %text,
                        "mods: invalid key override in hotkeys.toml; using default"
                    );
                    None
                }
            })
            .unwrap_or(default_key);

        let pad = saved
            .as_ref()
            .and_then(|s| s.pad.as_deref())
            .and_then(|text| match Self::parse_pad(text) {
                Some(chord) => Some(chord),
                None => {
                    tracing::warn!(
                        action = %storage_key,
                        chord = %text,
                        "mods: invalid pad override in hotkeys.toml; using default"
                    );
                    None
                }
            })
            .unwrap_or(default_pad);

        state.entries.push(ActionEntry {
            info: RegisteredAction {
                id,
                mod_id: mod_id.to_owned(),
                action_id: action_id.to_owned(),
                label: label.to_owned(),
                description: description.to_owned(),
                default_key,
                default_pad,
                key,
                pad,
                consume: desc.consume,
            },
            callback: desc.callback,
            user: desc.user,
            pad_gate: PadGate::Idle,
        });

        id
    }

    /// Removes all actions registered by `mod_id` (used when `pengvin_mod_entry` fails).
    pub(crate) fn rollback_mod(&self, mod_id: &str) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut removed_ids = Vec::new();
        state.entries.retain(|entry| {
            if entry.info.mod_id == mod_id {
                removed_ids.push(entry.info.id);
                false
            } else {
                true
            }
        });
        if !removed_ids.is_empty() {
            state.pending.retain(|item| !removed_ids.contains(&item.id));
        }
    }

    /// Returns whether `action_id` refers to a currently registered action.
    pub(crate) fn exists(&self, action_id: ActionId) -> bool {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.entries.iter().any(|e| e.info.id == action_id)
    }

    pub(super) fn rebind(&self, action_id: ActionId, change: Rebind) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = state.entries.iter_mut().find(|e| e.info.id == action_id) else {
            return false;
        };
        let info = &mut entry.info;
        match change {
            Rebind::Key(key) => info.key = normalize_key_chord(key),
            Rebind::Pad(pad) => {
                info.pad = normalize_pad_chord(pad);
                entry.pad_gate = PadGate::Idle;
            }
            Rebind::Clear => {
                info.key = KeyChord::UNBOUND;
                info.pad = PadChord::UNBOUND;
                entry.pad_gate = PadGate::Idle;
            }
        }
        let key = action_storage_key(&info.mod_id, &info.action_id);
        let saved = SavedChord {
            key: Some(Self::format_key(info.key)),
            pad: Some(Self::format_pad(info.pad)),
        };
        state.saved_actions.insert(key, saved);
        persist_hotkeys(&state);
        true
    }

    /// Restores a single registered action to its default chords and persists atomically.
    pub(crate) fn reset_action(&self, action_id: ActionId) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(entry) = state.entries.iter_mut().find(|e| e.info.id == action_id) else {
            return false;
        };
        entry.info.key = entry.info.default_key;
        entry.info.pad = entry.info.default_pad;
        entry.pad_gate = PadGate::Idle;
        let storage_key = action_storage_key(&entry.info.mod_id, &entry.info.action_id);
        state.saved_actions.remove(&storage_key);
        persist_hotkeys(&state);
        true
    }

    /// Restores every registered action to its default chords and persists atomically.
    pub(crate) fn reset_defaults(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        for entry in &mut state.entries {
            entry.info.key = entry.info.default_key;
            entry.info.pad = entry.info.default_pad;
            entry.pad_gate = PadGate::Idle;
        }
        state.saved_actions.clear();
        persist_hotkeys(&state);
    }

    pub(super) fn rows(
        entries: &[RegisteredAction],
        capturing: Option<ActionId>,
    ) -> HashMap<String, Vec<super::ModHotkeyRow>> {
        let mut keys = HashMap::<_, Vec<_>>::new();
        let mut pads = HashMap::<_, Vec<_>>::new();
        for a in entries {
            if a.key.is_bound() {
                keys.entry(a.key).or_default().push(a);
            }
            if a.pad.is_bound() {
                pads.entry(a.pad).or_default().push(a);
            }
        }
        let mut rows = HashMap::<_, Vec<_>>::new();
        for a in entries {
            let clashes = |other: &&RegisteredAction| {
                (a.id != other.id).then(|| display_action_name(other))
            };
            let mut conflicts: Vec<_> = keys.get(&a.key).into_iter().flatten().filter_map(clashes).collect();
            for clash in pads.get(&a.pad).into_iter().flatten().filter_map(clashes) {
                if !conflicts.contains(&clash) {
                    conflicts.push(clash);
                }
            }
            let (key_display, pad_display, combined_display) = Self::labels(a.key, a.pad);
            rows.entry(a.mod_id.clone()).or_default().push(super::ModHotkeyRow {
                id: a.id,
                action_id: a.action_id.clone(),
                label: a.label.clone(),
                description: a.description.clone(),
                key_display,
                pad_display,
                combined_display,
                conflicts,
                capturing: capturing == Some(a.id),
            });
        }
        rows
    }

    /// Returns a point-in-time snapshot of all registered actions.
    pub(crate) fn snapshot(&self) -> Vec<RegisteredAction> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.entries.iter().map(|e| e.info.clone()).collect()
    }

    /// Returns whether the bound keyboard or gamepad chord for `id` is currently held down.
    pub(crate) fn is_action_down(&self, id: ActionId, input: &super::input::InputState) -> bool {
        let Some((key, pad)) = self.get_binding(id) else {
            return false;
        };
        let key_down = key.is_bound()
            && input.is_key_down(key.vk)
            && (input.modifiers() & MOD_MASK) == key.modifiers;
        let pad_down = pad.is_bound()
            && (0..super::input::MAX_PAD_SLOTS).any(|slot| {
                input
                    .pad_state(slot)
                    .is_some_and(|p| (p.buttons & pad.buttons) == pad.buttons)
            });
        key_down || pad_down
    }

    /// Returns the current `(KeyChord, PadChord)` bound to `id`, or `None` if unknown.
    pub(crate) fn get_binding(&self, id: ActionId) -> Option<(KeyChord, PadChord)> {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state
            .entries
            .iter()
            .find(|e| e.info.id == id)
            .map(|e| (e.info.key, e.info.pad))
    }

    /// Formats the combined human-readable binding for `id` (e.g. `"F5 / RB+DPadLeft"` or `"Unbound"`).
    pub(crate) fn format_binding(&self, id: ActionId) -> Option<String> {
        self.get_binding(id).map(|(key, pad)| Self::labels(key, pad).2)
    }

    fn labels(key: KeyChord, pad: PadChord) -> (String, String, String) {
        let k = Self::format_key(key);
        let p = Self::format_pad(pad);
        let combined = match (key.is_bound(), pad.is_bound()) {
            (true, true) => format!("{k} / {p}"),
            (false, true) => p.clone(),
            _ => k.clone(),
        };
        (k, p, combined)
    }

    pub(super) fn press(&self, chord: KeyChord, owner: Option<&str>) -> bool {
        if !chord.is_bound() {
            return false;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let ActionState { entries, pending, .. } = &mut *state;
        let mut consumed = false;
        for entry in entries {
            if entry.info.key == chord && owner.is_none_or(|id| entry.info.mod_id == id) {
                consumed |= entry.trigger(pending);
            }
        }
        consumed
    }

    /// Processes a polled gamepad button mask and returns the bitmask of buttons consumed from
    /// the title.
    ///
    /// A single-button chord fires on its press edge. A multi-button chord is ordered: it fires
    /// when its first button (see [`pad_chord_first`]) was held before the rest and the rest
    /// complete the chord. When `focus_owner` is `Some(mod_id)`, only actions owned by that mod
    /// fire. Consumed buttons remain masked until released.
    pub(crate) fn on_pad_state(
        &self,
        buttons: u32,
        suppressed: bool,
        focus_owner: Option<&str>,
    ) -> u32 {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let state = &mut *guard;
        let buttons = buttons & PAD_ALL_BUTTONS;

        // Automatically release consumption for any button no longer held.
        state.held_consumed_pad &= buttons;

        let pressed = buttons & !state.prev_pad_buttons;
        state.prev_pad_buttons = buttons;

        for entry in &mut state.entries {
            // Gates follow the pad even while their action may not fire, so order is never lost.
            let triggered = step_pad_gate(&mut entry.pad_gate, entry.info.pad, buttons, pressed);
            if !triggered
                || suppressed
                || focus_owner.is_some_and(|owner| entry.info.mod_id != owner)
            {
                continue;
            }
            if entry.trigger(&mut state.pending) {
                state.held_consumed_pad |= entry.info.pad.buttons;
            }
        }

        state.held_consumed_pad & buttons
    }

    /// Clears tracked held keys and gamepad buttons (e.g., when the title window loses OS focus).
    pub(crate) fn clear_held(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.prev_pad_buttons = 0;
        state.held_consumed_pad = 0;
        for entry in &mut state.entries {
            entry.pad_gate = PadGate::Idle;
        }
    }

    /// Invokes all queued action callbacks on the script tick thread with all internal locks dropped.
    pub(crate) fn drain_pending(&self) {
        let pending = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut state.pending)
        };
        for item in pending {
            // SAFETY: callback and user pointer were registered by a live mod and stay valid until shutdown.
            unsafe { (item.callback)(item.user, item.id) };
        }
    }

    /// Formats a [`KeyChord`] into a stable human-readable string (e.g. `F8`, `Ctrl+Shift+G`, `Unbound`).
    pub(crate) fn format_key(chord: KeyChord) -> String {
        let chord = normalize_key_chord(chord);
        if !chord.is_bound() {
            return "Unbound".to_owned();
        }
        let mut parts: Vec<String> = Vec::with_capacity(4);
        if (chord.modifiers & MOD_CTRL) != 0 {
            parts.push("Ctrl".to_owned());
        }
        if (chord.modifiers & MOD_SHIFT) != 0 {
            parts.push("Shift".to_owned());
        }
        if (chord.modifiers & MOD_ALT) != 0 {
            parts.push("Alt".to_owned());
        }
        parts.push(format_vk(chord.vk));
        parts.join("+")
    }

    /// Parses a [`KeyChord`] from a string produced by [`Self::format_key`] (case-insensitive).
    pub(crate) fn parse_key(text: &str) -> Option<KeyChord> {
        let trimmed = text.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case("unbound")
            || trimmed.eq_ignore_ascii_case("none")
        {
            return Some(KeyChord::UNBOUND);
        }

        let mut modifiers = 0u8;
        let mut vk: Option<u8> = None;

        for raw_token in trimmed.split('+') {
            let token = raw_token.trim();
            if token.is_empty() {
                return None;
            }
            if token.eq_ignore_ascii_case("ctrl") || token.eq_ignore_ascii_case("control") {
                if (modifiers & MOD_CTRL) != 0 {
                    return None;
                }
                modifiers |= MOD_CTRL;
                continue;
            }
            if token.eq_ignore_ascii_case("shift") {
                if (modifiers & MOD_SHIFT) != 0 {
                    return None;
                }
                modifiers |= MOD_SHIFT;
                continue;
            }
            if token.eq_ignore_ascii_case("alt") {
                if (modifiers & MOD_ALT) != 0 {
                    return None;
                }
                modifiers |= MOD_ALT;
                continue;
            }
            if vk.is_some() {
                return None;
            }
            let parsed_vk = parse_vk(token)?;
            if is_modifier_vk(parsed_vk) {
                return None;
            }
            vk = Some(parsed_vk);
        }

        let vk = vk?;
        Some(KeyChord::new(vk, modifiers))
    }

    /// Formats a [`PadChord`] into a stable human-readable string (e.g. `View+LB+RB`, `Unbound`),
    /// listing the button that must be held first first.
    pub(crate) fn format_pad(chord: PadChord) -> String {
        let buttons = chord.buttons & PAD_ALL_BUTTONS;
        if buttons == 0 {
            return "Unbound".to_owned();
        }
        let mut parts = Vec::new();
        for &(bit, name) in PAD_BUTTON_NAMES {
            if (buttons & bit) != 0 {
                parts.push(name);
            }
        }
        parts.join("+")
    }

    /// Parses a [`PadChord`] from a string produced by [`Self::format_pad`] (case-insensitive).
    pub(crate) fn parse_pad(text: &str) -> Option<PadChord> {
        let trimmed = text.trim();
        if trimmed.is_empty()
            || trimmed.eq_ignore_ascii_case("unbound")
            || trimmed.eq_ignore_ascii_case("none")
        {
            return Some(PadChord::UNBOUND);
        }

        let mut buttons = 0u32;
        for raw_token in trimmed.split('+') {
            let token = raw_token.trim();
            if token.is_empty() {
                return None;
            }
            let bit = parse_pad_button(token)?;
            buttons |= bit;
        }

        (buttons != 0).then_some(PadChord::new(buttons))
    }
}

/// Chord order: XInput bit order with the D-pad last, so a chord's first entry is the button held
/// before the rest (the D-pad is the tap that completes a chord), as Villain Wear's `bound_chord`.
const PAD_BUTTON_NAMES: &[(u32, &str)] = &[
    (PAD_MENU, "Menu"),
    (PAD_VIEW, "View"),
    (PAD_LEFT_THUMB, "LS"),
    (PAD_RIGHT_THUMB, "RS"),
    (PAD_LEFT_SHOULDER, "LB"),
    (PAD_RIGHT_SHOULDER, "RB"),
    (PAD_A, "A"),
    (PAD_B, "B"),
    (PAD_X, "X"),
    (PAD_Y, "Y"),
    (PAD_DPAD_UP, "DPadUp"),
    (PAD_DPAD_DOWN, "DPadDown"),
    (PAD_DPAD_LEFT, "DPadLeft"),
    (PAD_DPAD_RIGHT, "DPadRight"),
];

fn normalize_key_chord(chord: KeyChord) -> KeyChord {
    if is_modifier_vk(chord.vk) {
        KeyChord::UNBOUND
    } else {
        chord.normalized()
    }
}

fn normalize_pad_chord(chord: PadChord) -> PadChord {
    PadChord::new(chord.buttons & PAD_ALL_BUTTONS)
}

pub(crate) fn is_modifier_vk(vk: u8) -> bool {
    matches!(
        vk,
        VK_SHIFT
            | VK_CONTROL
            | VK_MENU
            | VK_LSHIFT
            | VK_RSHIFT
            | VK_LCONTROL
            | VK_RCONTROL
            | VK_LMENU
            | VK_RMENU
    )
}

/// The button of `buttons` that must be held before the rest: its first in [`PAD_BUTTON_NAMES`].
fn pad_chord_first(buttons: u32) -> u32 {
    PAD_BUTTON_NAMES
        .iter()
        .map(|&(bit, _)| bit)
        .find(|&bit| buttons & bit != 0)
        .unwrap_or(0)
}

/// Advances `gate` by one pad sample and returns whether `chord` fires on it.
///
/// A multi-button chord arms when its first button is held without the rest, fires when the rest
/// complete it while the first stays held, and resets when the first is released. Holding the
/// rest first (D-pad Left for the radio, then RB) never fires `RB+DPadLeft`.
fn step_pad_gate(gate: &mut PadGate, chord: PadChord, buttons: u32, pressed: u32) -> bool {
    let first = pad_chord_first(chord.buttons);
    let rest = chord.buttons & !first;
    if rest == 0 {
        *gate = PadGate::Idle;
        return first != 0 && buttons & first != 0 && pressed & first != 0;
    }
    let rest_held = buttons & rest;
    let (next, fire) = match *gate {
        _ if buttons & first == 0 => (PadGate::Idle, false),
        PadGate::Idle if rest_held == 0 => (PadGate::Armed, false),
        PadGate::Idle => (PadGate::Idle, false),
        PadGate::Armed if rest_held == rest => (PadGate::Active, true),
        PadGate::Armed => (PadGate::Armed, false),
        PadGate::Active if rest_held == 0 => (PadGate::Armed, false),
        PadGate::Active => (PadGate::Active, false),
    };
    *gate = next;
    fire
}

fn action_storage_key(mod_id: &str, action_id: &str) -> String {
    format!("{mod_id}:{action_id}")
}

fn display_action_name(action: &RegisteredAction) -> String {
    format!("{} — {}", action.mod_id, action.label)
}

fn load_hotkeys_file(path: &Path) -> HotkeysFile {
    let raw = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return HotkeysFile::default(),
        Err(why) => {
            tracing::warn!(path = %path.display(), %why, "mods: could not read hotkeys.toml; using defaults");
            return HotkeysFile::default();
        }
    };
    match toml::from_str::<HotkeysFile>(&raw) {
        Ok(file) => file,
        Err(why) => {
            tracing::warn!(path = %path.display(), %why, "mods: malformed hotkeys.toml; using defaults");
            HotkeysFile::default()
        }
    }
}

fn persist_hotkeys(state: &ActionState) {
    let file = HotkeysFile {
        actions: state.saved_actions.clone(),
    };
    match toml::to_string_pretty(&file) {
        Ok(serialized) => {
            if let Err(why) = write_file_atomic(&state.hotkeys_path, serialized.as_bytes()) {
                tracing::warn!(
                    path = %state.hotkeys_path.display(),
                    %why,
                    "mods: failed writing hotkeys.toml"
                );
            }
        }
        Err(why) => {
            tracing::warn!(%why, "mods: failed serializing hotkeys.toml");
        }
    }
}

fn format_vk(vk: u8) -> String {
    match vk {
        VK_0..=VK_9 => (vk as char).to_string(),
        VK_A..=VK_Z => (vk as char).to_string(),
        VK_F1..=VK_F12 => format!("F{}", vk - VK_F1 + 1),
        VK_NUMPAD0..=VK_NUMPAD9 => format!("Numpad{}", vk - VK_NUMPAD0),
        VK_BACK => "Backspace".to_owned(),
        VK_TAB => "Tab".to_owned(),
        VK_RETURN => "Enter".to_owned(),
        VK_PAUSE => "Pause".to_owned(),
        VK_CAPITAL => "CapsLock".to_owned(),
        VK_ESCAPE => "Esc".to_owned(),
        VK_SPACE => "Space".to_owned(),
        VK_PRIOR => "PageUp".to_owned(),
        VK_NEXT => "PageDown".to_owned(),
        VK_END => "End".to_owned(),
        VK_HOME => "Home".to_owned(),
        VK_LEFT => "Left".to_owned(),
        VK_UP => "Up".to_owned(),
        VK_RIGHT => "Right".to_owned(),
        VK_DOWN => "Down".to_owned(),
        VK_INSERT => "Insert".to_owned(),
        VK_DELETE => "Delete".to_owned(),
        VK_MULTIPLY => "NumpadMul".to_owned(),
        VK_ADD => "NumpadAdd".to_owned(),
        VK_SUBTRACT => "NumpadSub".to_owned(),
        VK_DECIMAL => "NumpadDec".to_owned(),
        VK_DIVIDE => "NumpadDiv".to_owned(),
        VK_OEM_1 => "Semicolon".to_owned(),
        VK_OEM_PLUS => "Equals".to_owned(),
        VK_OEM_COMMA => "Comma".to_owned(),
        VK_OEM_MINUS => "Minus".to_owned(),
        VK_OEM_PERIOD => "Period".to_owned(),
        VK_OEM_2 => "Slash".to_owned(),
        VK_OEM_3 => "Grave".to_owned(),
        VK_OEM_4 => "LeftBracket".to_owned(),
        VK_OEM_5 => "Backslash".to_owned(),
        VK_OEM_6 => "RightBracket".to_owned(),
        VK_OEM_7 => "Quote".to_owned(),
        other => format!("VK_0x{other:02X}"),
    }
}

fn parse_vk(token: &str) -> Option<u8> {
    let bytes = token.as_bytes();
    if bytes.len() == 1 {
        let ch = bytes[0].to_ascii_uppercase();
        if ch.is_ascii_digit() || ch.is_ascii_uppercase() {
            return Some(ch);
        }
    }

    if let Some(rest) = token.strip_prefix('F').or_else(|| token.strip_prefix('f'))
        && let Ok(num) = rest.parse::<u8>()
        && (1..=12).contains(&num)
    {
        return Some(VK_F1 + (num - 1));
    }

    let upper = token.to_ascii_uppercase();
    if let Some(rest) = upper.strip_prefix("NUMPAD")
        && rest.len() == 1
        && rest.as_bytes()[0].is_ascii_digit()
    {
        return Some(VK_NUMPAD0 + (rest.as_bytes()[0] - b'0'));
    }

    match upper.as_str() {
        "BACKSPACE" | "BACK" => Some(VK_BACK),
        "TAB" => Some(VK_TAB),
        "ENTER" | "RETURN" => Some(VK_RETURN),
        "PAUSE" => Some(VK_PAUSE),
        "CAPSLOCK" | "CAPS" => Some(VK_CAPITAL),
        "ESC" | "ESCAPE" => Some(VK_ESCAPE),
        "SPACE" => Some(VK_SPACE),
        "PAGEUP" | "PGUP" => Some(VK_PRIOR),
        "PAGEDOWN" | "PGDN" => Some(VK_NEXT),
        "END" => Some(VK_END),
        "HOME" => Some(VK_HOME),
        "LEFT" => Some(VK_LEFT),
        "UP" => Some(VK_UP),
        "RIGHT" => Some(VK_RIGHT),
        "DOWN" => Some(VK_DOWN),
        "INSERT" | "INS" => Some(VK_INSERT),
        "DELETE" | "DEL" => Some(VK_DELETE),
        "NUMPADMUL" => Some(VK_MULTIPLY),
        "NUMPADADD" => Some(VK_ADD),
        "NUMPADSUB" => Some(VK_SUBTRACT),
        "NUMPADDEC" => Some(VK_DECIMAL),
        "NUMPADDIV" => Some(VK_DIVIDE),
        "SEMICOLON" => Some(VK_OEM_1),
        "EQUALS" => Some(VK_OEM_PLUS),
        "COMMA" => Some(VK_OEM_COMMA),
        "MINUS" => Some(VK_OEM_MINUS),
        "PERIOD" => Some(VK_OEM_PERIOD),
        "SLASH" => Some(VK_OEM_2),
        "GRAVE" | "TILDE" => Some(VK_OEM_3),
        "LEFTBRACKET" => Some(VK_OEM_4),
        "BACKSLASH" => Some(VK_OEM_5),
        "RIGHTBRACKET" => Some(VK_OEM_6),
        "QUOTE" => Some(VK_OEM_7),
        _ => {
            let hex = upper
                .strip_prefix("VK_0X")
                .or_else(|| upper.strip_prefix("0X"))?;
            let val = u8::from_str_radix(hex, 16).ok()?;
            (val != 0).then_some(val)
        }
    }
}

fn parse_pad_button(token: &str) -> Option<u32> {
    match token.to_ascii_uppercase().as_str() {
        "LB" | "L1" | "LEFTSHOULDER" => Some(PAD_LEFT_SHOULDER),
        "RB" | "R1" | "RIGHTSHOULDER" => Some(PAD_RIGHT_SHOULDER),
        "VIEW" | "BACK" | "SELECT" => Some(PAD_VIEW),
        "MENU" | "START" => Some(PAD_MENU),
        "A" => Some(PAD_A),
        "B" => Some(PAD_B),
        "X" => Some(PAD_X),
        "Y" => Some(PAD_Y),
        "DPADUP" | "UP" => Some(PAD_DPAD_UP),
        "DPADDOWN" | "DOWN" => Some(PAD_DPAD_DOWN),
        "DPADLEFT" | "LEFT" => Some(PAD_DPAD_LEFT),
        "DPADRIGHT" | "RIGHT" => Some(PAD_DPAD_RIGHT),
        "LS" | "L3" | "LEFTTHUMB" => Some(PAD_LEFT_THUMB),
        "RS" | "R3" | "RIGHTTHUMB" => Some(PAD_RIGHT_THUMB),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use pengvin_mod::Utf8;
    use pengvin_mod::input::VK_F5;

    use super::*;

    fn make_desc(
        id: &str,
        label: &str,
        default_key: KeyChord,
        default_pad: PadChord,
        consume: bool,
        callback: Option<ActionFn>,
        user: usize,
    ) -> ActionDesc {
        ActionDesc {
            size: size_of::<ActionDesc>() as u32,
            id: Utf8::new(id),
            label: Utf8::new(label),
            description: Utf8::new("Test action."),
            default_key,
            consume,
            default_pad,
            callback,
            user,
        }
    }

    unsafe extern "C" fn reentrant_callback(user: usize, _id: ActionId) {
        let (registry, count) = unsafe { &*(user as *const (&ActionRegistry, AtomicUsize)) };
        let _ = registry.snapshot();
        count.fetch_add(1, Ordering::Relaxed);
    }

    #[test]
    fn drain_pending_releases_internal_lock_before_invoking_callbacks() {
        let tmp = tempfile::tempdir().unwrap();
        let reg = ActionRegistry::new(tmp.path());
        let ctx = (&reg, AtomicUsize::new(0));
        let desc = make_desc(
            "reentrant",
            "Reentrant",
            KeyChord::key(VK_F5),
            PadChord::UNBOUND,
            true,
            Some(reentrant_callback),
            &raw const ctx as usize,
        );
        assert_ne!(unsafe { reg.register("mod-a", &desc) }, 0);
        reg.seal_registration();

        reg.press(KeyChord::new(VK_F5, 0), None);
        reg.drain_pending();
        assert_eq!(ctx.1.load(Ordering::Relaxed), 1);
    }
}
