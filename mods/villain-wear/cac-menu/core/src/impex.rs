//! Ported from Modmee impex_fmt.h and impex.inc v0.30.1 (KLVS, Z-ROX), GPL-3.0-or-later: a character as one text file
//! to share (export from the Looks tab, import the files of the shared folder as look cards). Our own format, the same
//! rules as theirs: a first line with the format and its version (a newer one is refused, said so), a header, `---`,
//! then the look. The file is never trusted: only known lines are read, unknown pieces are skipped and named, anything
//! malformed or too big is refused with the reason, and adults only (a child's model or piece refuses the file).
//!
//! ```text
//! villain-wear character 1
//! name Beach day
//! who lucia                  lucia | jason | person
//! sex female                 female | male (shown only)
//! ---
//! model cs_vicki             optional: the model the look sits on
//! height 171.5               optional
//! slider 0000002a 0.75       body slider: game morph id, value
//! piece 9d40f390 44e21c90 Sunset Tee   item, variant, its name (names a skipped piece in the log)
//! ```

use crate::appearance::Appearance;
use crate::outfit::{Outfit, Piece, MAX_PIECES};

pub const MAGIC: &str = "villain-wear character";
pub const VERSION: u32 = 1;
/// The shared folder beside our data (one file per character).
pub const FOLDER: &str = "villain-wear-characters";
/// A character file is a few KB; anything bigger is not one.
pub const MAX_BYTES: usize = 256 * 1024;
pub const MAX_LINE: usize = 1024;
pub const MAX_LINES: usize = 4000;
/// Most files the import lists.
pub const MAX_FILES: usize = 200;
const MAX_NAME: usize = 80;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Who {
    Lucia,
    Jason,
    Person,
}

impl Who {
    fn word(self) -> &'static str {
        match self {
            Who::Lucia => "lucia",
            Who::Jason => "jason",
            Who::Person => "person",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Character {
    pub name: String,
    pub who: Who,
    /// `Some(true)` female, `Some(false)` male, `None` not said.
    pub female: Option<bool>,
    pub look: Appearance,
}

/// A file read: the character, the pieces this game does not have (skipped, "Name (1a2b3c4d)" or "1a2b3c4d"), and how
/// many lines were not read (unknown or malformed).
#[derive(Clone, Debug, PartialEq)]
pub struct Imported {
    pub character: Character,
    pub skipped: Vec<String>,
    pub dropped: usize,
}

/// Shown text: printable characters only, at most `max`, trimmed.
pub fn clean_text(s: &str, max: usize) -> String {
    s.chars().filter(|c| !c.is_control()).take(max).collect::<String>().trim().to_string()
}

/// A file name for a character: letters, digits, space - _ ( ) only, no dots at all (nothing like "..\" can come of
/// it), no device names, never empty; with ".txt".
pub fn file_name(name: &str) -> String {
    let mut o: String = name.chars().take(60).map(|c| if c.is_ascii_alphanumeric() || matches!(c, ' ' | '-' | '_' | '(' | ')') { c } else { '_' }).collect();
    o = o.trim_matches(|c| c == ' ' || c == '_').to_string();
    const DEV: [&str; 22] = [
        "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    ];
    if DEV.contains(&o.to_ascii_uppercase().as_str()) {
        o.insert(0, '_');
    }
    if o.is_empty() {
        o = "character".to_string();
    }
    format!("{o}.txt")
}

/// The whole file as text. `name_of` names a piece (written after it, for the reader's log).
pub fn export(c: &Character, name_of: impl Fn(u32) -> Option<String>) -> String {
    let mut t = format!("{MAGIC} {VERSION}\nname {}\nwho {}\n", clean_text(&c.name, MAX_NAME), c.who.word());
    if let Some(f) = c.female {
        t.push_str(if f { "sex female\n" } else { "sex male\n" });
    }
    t.push_str("---\n");
    if let Some(m) = &c.look.model {
        t.push_str(&format!("model {}\n", clean_text(m, 64)));
    }
    if let Some(h) = c.look.height_cm {
        t.push_str(&format!("height {h}\n"));
    }
    for (id, v) in c.look.sliders() {
        t.push_str(&format!("slider {id:08x} {v}\n"));
    }
    for p in c.look.outfit.pieces() {
        match name_of(p.item).map(|n| clean_text(&n, MAX_NAME)).filter(|n| !n.is_empty()) {
            Some(n) => t.push_str(&format!("piece {:08x} {:08x} {n}\n", p.item, p.pack)),
            None => t.push_str(&format!("piece {:08x} {:08x}\n", p.item, p.pack)),
        }
    }
    t
}

fn hex32(s: &str) -> Option<u32> {
    (!s.is_empty() && s.len() <= 8).then(|| u32::from_str_radix(s, 16).ok()).flatten()
}

/// Reads a character file. `known`: a piece this game has (the catalog, or what the title was seen wearing). Err: why
/// it is not read, in plain words.
pub fn import(text: &str, known: impl Fn(u32) -> bool) -> Result<Imported, String> {
    if text.len() > MAX_BYTES {
        return Err("too big to be a character file".into());
    }
    if text.contains('\0') {
        return Err("not a text file".into());
    }
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() > MAX_LINES {
        return Err("too many lines".into());
    }
    if lines.iter().any(|l| l.len() > MAX_LINE) {
        return Err("a line is too long".into());
    }
    let mut it = lines.iter().map(|l| l.trim()).skip_while(|l| l.is_empty());
    let first = it.next().ok_or("empty")?;
    let version = first
        .strip_prefix(MAGIC)
        .and_then(|r| r.strip_prefix(' '))
        .and_then(|v| v.trim().parse::<u32>().ok())
        .ok_or("not a Villain Wear character file (no 'villain-wear character' first line)")?;
    if version == 0 {
        return Err("not a Villain Wear character file (version 0)".into());
    }
    if version > VERSION {
        return Err(format!("made by a newer Villain Wear (format {version}; this one reads {VERSION})"));
    }
    let (mut name, mut who, mut female, mut dropped) = (String::new(), None, None, 0usize);
    let mut ended = false;
    for l in it.by_ref() {
        if l == "---" {
            ended = true;
            break;
        }
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let (k, v) = l.split_once(' ').map_or((l, ""), |(k, v)| (k, v.trim()));
        match k {
            "name" => name = clean_text(v, MAX_NAME),
            "who" => {
                who = match v {
                    "lucia" => Some(Who::Lucia),
                    "jason" => Some(Who::Jason),
                    "person" => Some(Who::Person),
                    _ => return Err(format!("of a kind this Villain Wear does not know ('{}')", clean_text(v, 20))),
                }
            }
            "sex" => female = matches!(v, "female").then_some(true).or(matches!(v, "male").then_some(false)),
            _ => dropped += 1,
        }
    }
    if !ended {
        return Err("no '---' line after the header".into());
    }
    let who = who.ok_or("does not say whose it is (no 'who' line)")?;
    let mut look = Appearance::new();
    let mut pieces = Vec::new();
    let mut skipped = Vec::new();
    for l in it {
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let w: Vec<&str> = l.splitn(4, ' ').collect();
        match w[0] {
            "model" if w.len() >= 2 => {
                let m = w[1].to_ascii_lowercase();
                if m.len() > 64 || !m.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                    return Err("its model line is not a model name".into());
                }
                // adults only (owner 12-11): any known child signifier refuses the file
                if let Some(why) = crate::people::child_signifier(crate::people::model_key(&m), &m, &[]) {
                    return Err(format!("adults only: {why}"));
                }
                look.model = Some(m);
            }
            "height" if w.len() >= 2 => match w[1].parse::<f32>() {
                Ok(h) if (50.0..=300.0).contains(&h) => {
                    look.set_height(h);
                }
                _ => dropped += 1,
            },
            "slider" if w.len() >= 3 => match (hex32(w[1]), w[2].parse::<f32>()) {
                (Some(id), Ok(v)) if v.is_finite() && v.abs() <= 100.0 => {
                    if !look.set_slider(id, v) {
                        dropped += 1;
                    }
                }
                _ => dropped += 1,
            },
            "piece" if w.len() >= 3 => match (hex32(w[1]), hex32(w[2])) {
                (Some(item), Some(pack)) if item != 0 => {
                    if crate::people::is_child_item(item) {
                        return Err("adults only: it holds a child's piece".into());
                    }
                    if !known(item) {
                        let n = w.get(3).map(|n| clean_text(n, MAX_NAME)).unwrap_or_default();
                        if skipped.len() < 200 {
                            skipped.push(if n.is_empty() { format!("{item:08x}") } else { format!("{n} ({item:08x})") });
                        }
                    } else if pieces.len() >= MAX_PIECES {
                        return Err("more pieces than a look can hold".into());
                    } else {
                        pieces.push(Piece { item, pack: if pack == 0 { crate::outfit::DEFAULT_PACK } else { pack } });
                    }
                }
                _ => dropped += 1,
            },
            _ => dropped += 1,
        }
    }
    look.outfit = Outfit::from_pieces(pieces);
    if name.is_empty() {
        name = if who == Who::Person { "A person".into() } else { "A character".into() };
    }
    Ok(Imported { character: Character { name, who, female, look }, skipped, dropped })
}
