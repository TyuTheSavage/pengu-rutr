//! Native key events edit a line or enqueue a bind. Only the title thread dispatches it.
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use serde_json::Value;

use crate::console::Reply;

const GRAVE: u8 = 0xc0;
const ESC: u8 = 0x1b;
const MAX_LINE: usize = 512;
const MAX_HISTORY: usize = 64;
const MAX_OUTPUT: usize = 256;
const PAGE: usize = 4;

static CONSOLE: OnceLock<Console> = OnceLock::new();

struct Console {
    overlay: bool,
    binds: BTreeMap<u8, String>,
    open: AtomicBool,
    editor: Mutex<Editor>,
}

pub fn bind_key(name: &str) -> Option<u8> {
    let name = name.trim().to_ascii_uppercase();
    match name.as_bytes() {
        [key] if key.is_ascii_alphanumeric() => Some(*key),
        [b'F', n @ b'1'..=b'9'] => Some(0x70 + (n - b'1')),
        [b'F', b'1', n @ b'0'..=b'2'] => Some(0x79 + (n - b'0')),
        _ => None,
    }
}

pub fn install(description: Value, overlay: bool, binds: Vec<(String, String)>) {
    if overlay || !binds.is_empty() {
        CONSOLE.get_or_init(|| Console {
            overlay,
            binds: binds
                .into_iter()
                .filter_map(|(key, line)| Some((bind_key(&key)?, line)))
                .collect(),
            open: AtomicBool::new(false),
            editor: Mutex::new(Editor {
                description,
                ..Editor::default()
            }),
        });
    }
}

/// Mods can register after the initial registry snapshot.
pub fn registered(command: Value) {
    if let Some(c) = CONSOLE.get().filter(|c| c.overlay) {
        let mut editor = c.editor();
        if let Some(commands) = editor.description["commands"].as_array_mut()
            && !commands.iter().any(|c| c["name"] == command["name"])
        {
            commands.push(command);
            editor.complete();
        }
    }
}

/// Keep the same keys out of both the title's keyboard snapshot and GetAsyncKeyState.
pub fn captures(vk: u8) -> bool {
    CONSOLE.get().is_some_and(|c| c.captures(vk))
}

/// Called on a fresh press. The host drops held keys when this closes the console.
pub fn press(vk: u8, text: impl FnOnce() -> Option<char>, drop_held: impl FnOnce()) {
    if let Some(c) = CONSOLE.get() {
        c.press(vk, text, drop_held);
    }
}

impl Console {
    fn captures(&self, vk: u8) -> bool {
        self.open.load(Ordering::Acquire)
            || (self.overlay && vk == GRAVE)
            || self.binds.contains_key(&vk)
    }

    fn editor(&self) -> std::sync::MutexGuard<'_, Editor> {
        self.editor.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn press(&self, vk: u8, text: impl FnOnce() -> Option<char>, drop_held: impl FnOnce()) {
        let open = self.open.load(Ordering::Acquire);
        if (self.overlay && vk == GRAVE) || (open && vk == ESC) {
            if open {
                drop_held();
            }
            self.open.store(!open, Ordering::Release);
            return;
        }
        if open {
            // X11 layout lookup takes a round trip. Navigation never needs it.
            let ch = match vk {
                0x20 | 0x30..=0x39 | 0x41..=0x5a | 0x60..=0x6f | 0xba..=0xe2 => text(),
                _ => None,
            };
            self.editor().edit(vk, ch);
        } else if let Some(line) = self.binds.get(&vk) {
            self.editor().enqueue(line.clone());
        }
    }
}

pub fn take_command() -> Option<String> {
    CONSOLE.get()?.editor.try_lock().ok()?.pending.pop_front()
}

pub fn reply(reply: Reply) {
    if let Some(c) = CONSOLE.get().filter(|c| c.overlay) {
        c.editor().reply(reply);
    }
}

pub struct View {
    pub line: String,
    pub cursor: usize,
    pub matches: Vec<(String, String)>,
    pub output: Vec<(String, bool)>,
    pub scroll: usize,
}

pub fn view() -> Option<View> {
    let c = CONSOLE.get().filter(|c| c.open.load(Ordering::Acquire))?;
    Some(c.editor().view())
}

#[derive(Default)]
struct Editor {
    description: Value,
    pending: VecDeque<String>,
    history: VecDeque<String>,
    recalled: Option<usize>,
    draft: String,
    output: VecDeque<(String, bool)>,
    scroll: usize,
    // The HUD atlas supports printable ASCII, so cursor offsets are byte boundaries.
    line: String,
    cursor: usize,
    matches: Vec<(String, String)>,
    selected: Option<usize>,
}

impl Editor {
    fn view(&self) -> View {
        let selected = self.selected.unwrap_or(0);
        View {
            line: self.line.clone(),
            cursor: self.cursor,
            matches: self
                .matches
                .iter()
                .skip(selected)
                .take(4)
                .cloned()
                .collect(),
            output: self
                .output
                .iter()
                .rev()
                .skip(self.scroll)
                .take(8)
                .cloned()
                .collect(),
            scroll: self.scroll,
        }
    }

    fn print(&mut self, line: &str, error: bool) {
        // Long JSON values and mod replies should remain accessible via Page Up.
        let mut chars = line.chars().peekable();
        loop {
            if self.output.len() == MAX_OUTPUT {
                self.output.pop_front();
            }
            self.output
                .push_back((chars.by_ref().take(56).collect(), error));
            if chars.peek().is_none() {
                break;
            }
        }
        self.scroll = 0;
    }

    fn reply(&mut self, reply: Reply) {
        if let Some(error) = reply.error {
            self.print(&format!("{}: {}", error.code, error.message), true);
        } else if let Some(value) = reply.result {
            let mut output = Vec::new();
            crate::console::plain(&mut output, &value).expect("writing to a Vec");
            for line in String::from_utf8_lossy(&output).lines() {
                self.print(line, false);
            }
        }
    }

    fn enqueue(&mut self, line: String) -> bool {
        if self.pending.len() == MAX_HISTORY {
            self.print("Command queue full", true);
            return false;
        }
        self.print(&format!("> {line}"), false);
        self.pending.push_back(line);
        true
    }

    fn recall(&mut self, older: bool) {
        let pos = self.recalled.unwrap_or(self.history.len());
        if older && pos > 0 {
            if self.recalled.is_none() {
                self.draft = std::mem::take(&mut self.line);
            }
            self.recalled = Some(pos - 1);
            self.line.clone_from(&self.history[pos - 1]);
        } else if !older && self.recalled.is_some() {
            self.recalled = (pos + 1 < self.history.len()).then_some(pos + 1);
            self.line = self.recalled.map_or_else(
                || std::mem::take(&mut self.draft),
                |i| self.history[i].clone(),
            );
        }
        self.cursor = self.line.len();
    }

    fn edit(&mut self, vk: u8, ch: Option<char>) {
        match vk {
            0x0d => {
                let command = self.line.trim().to_owned();
                if command.is_empty() || !self.enqueue(command.clone()) {
                    return;
                }
                if self.history.back() != Some(&command) {
                    if self.history.len() == MAX_HISTORY {
                        self.history.pop_front();
                    }
                    self.history.push_back(command);
                }
                self.line.clear();
                self.cursor = 0;
                self.recalled = None;
            }
            0x08 if self.cursor > 0 => {
                self.cursor -= 1;
                self.line.remove(self.cursor);
            }
            0x2e if self.cursor < self.line.len() => {
                self.line.remove(self.cursor);
            }
            0x24 => self.cursor = 0,
            0x23 => self.cursor = self.line.len(),
            0x25 => self.cursor = self.cursor.saturating_sub(1),
            0x27 => self.cursor = (self.cursor + 1).min(self.line.len()),
            0x26 | 0x28 => self.recall(vk == 0x26),
            0x21 => {
                self.scroll = (self.scroll + PAGE).min(self.output.len().saturating_sub(1));
                return;
            }
            0x22 => {
                self.scroll = self.scroll.saturating_sub(PAGE);
                return;
            }
            0x09 if !self.matches.is_empty() => {
                let index = self.selected.map_or(0, |i| (i + 1) % self.matches.len());
                let replacement = &self.matches[index].0;
                let start = self.line.rfind(' ').map_or(0, |i| i + 1);
                if start + replacement.len() <= MAX_LINE && replacement.is_ascii() {
                    self.line.replace_range(start.., replacement);
                    self.cursor = self.line.len();
                    if self.matches.len() == 1 {
                        self.complete();
                    } else {
                        self.selected = Some(index);
                    }
                }
                return;
            }
            _ => {
                let Some(ch) = ch.filter(|c| c.is_ascii_graphic() || *c == ' ') else {
                    return;
                };
                if self.line.len() >= MAX_LINE {
                    return;
                }
                self.line.insert(self.cursor, ch);
                self.cursor += 1;
            }
        }
        self.complete();
    }

    fn complete(&mut self) {
        self.selected = None;
        self.matches = completions(&self.description, &self.line);
    }
}

fn completions(description: &Value, line: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let Some(commands) = description["commands"].as_array() else {
        return out;
    };
    let line = line.trim_start();
    let (command, args) = line.split_once(' ').unwrap_or((line, ""));
    for entry in commands {
        let name = entry["name"].as_str().unwrap_or_default();
        let alias = entry["alias"].as_str().unwrap_or_default();
        let help = entry["help"].as_str().unwrap_or_default();
        if !line.contains(' ') {
            if !command.is_empty() {
                if alias.starts_with(command) {
                    out.push((alias.into(), help.into()));
                } else if name.starts_with(command) {
                    out.push((name.into(), help.into()));
                }
            }
            continue;
        }
        if command != name && command != alias {
            continue;
        }
        let token = args.rsplit(' ').next().unwrap_or_default();
        for arg in entry["arguments"].as_array().into_iter().flatten() {
            let kind = arg["type"].as_str().unwrap_or_default();
            if kind == "flag" {
                if let Some(flag) = arg["name"].as_str().filter(|flag| flag.starts_with(token)) {
                    out.push((flag.into(), help.into()));
                }
            } else if let Some(values) = arg["values"].as_array() {
                for value in values
                    .iter()
                    .filter_map(Value::as_str)
                    .filter(|v| v.starts_with(token))
                {
                    out.push((value.into(), help.into()));
                }
            } else if arg["values"] == "settings" {
                let Some(settings) = description["settings"].as_object() else {
                    continue;
                };
                for (key, spec) in settings {
                    let hint = spec["help"].as_str().unwrap_or_default();
                    let assignment = kind == "assignment";
                    if assignment && token.strip_prefix(key).is_some_and(|s| s.starts_with('=')) {
                        for value in spec["values"].as_array().into_iter().flatten() {
                            let value = value
                                .as_str()
                                .map(str::to_owned)
                                .unwrap_or_else(|| value.to_string());
                            let candidate = format!("{key}={value}");
                            if candidate.starts_with(token) {
                                out.push((candidate, hint.into()));
                            }
                        }
                    } else if key.starts_with(token) {
                        let suffix = if assignment { "=" } else { "" };
                        out.push((format!("{key}{suffix}"), hint.into()));
                    }
                }
            }
        }
    }
    out
}
