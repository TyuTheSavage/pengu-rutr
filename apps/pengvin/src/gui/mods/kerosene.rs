//! Kerosene's own settings on the Mods page: its banner, its language and the keys that open its
//! menu. They live in `settings.ini` in the folder the host gives Kerosene. An edit rewrites the
//! one setting it changes, read the way Kerosene reads the file, and keeps every other byte.
//! The names and rules are Kerosene's (its port in the community mods, `kerosene/upstream/src`:
//! i18n.cpp, settings.cpp, ui.cpp). The row is for any build that carries Kerosene's metadata,
//! the community package and a `Kerosene.so` PengVIn built before Kerosene moved there.
use std::collections::HashMap;
use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use anyhow::{Context, Result, ensure};
use pengvin_gui::KeroseneSettings;
use pengvin_gui::slint::Image;
use pengvin_runtime::mods;
use tempfile::NamedTempFile;

use super::library::{self, Metadata};
use super::{Activity, App, open, s, view};

/// The `.pengvin.mod` metadata a Kerosene build carries (the port's `port/kerosene.cpp`).
const NAME: &str = "Kerosene";
const AUTHOR: &str = "ACDevkit";
const SETTINGS: &str = "settings.ini";
const BANNER: &str = "banner.png";
const MAX_SETTINGS: u64 = 4 << 20;
const MAX_BANNER: u64 = 8 << 20;
const BOM: &[u8] = b"\xEF\xBB\xBF";

/// Kerosene's languages (i18n.cpp, kLanguages): the code settings.ini keeps, and the name in the
/// language itself. English needs no locale file.
const LANGUAGES: [(&str, &str); 8] = [
    ("en-US", "English (US)"),
    ("zh-CN", "简体中文"),
    ("fr-FR", "Français"),
    ("de-DE", "Deutsch"),
    ("es-MX", "Español (Latinoamérica)"),
    ("pt-BR", "Português (Brasil)"),
    ("ru-RU", "Русский"),
    ("tr-TR", "Türkçe"),
];

/// The keys Kerosene takes for a hotkey (ui.cpp, kKeyNames) by their settings.ini names and
/// virtual-key codes, less F1, F2, F3 and F11, which it leaves to PengVIn, and F5,
/// Villain Wear's (reservedKey).
static KEYS: LazyLock<Vec<(String, u8)>> = LazyLock::new(|| {
    let function = (1..=12u8).filter(|n| ![1, 2, 3, 5, 11].contains(n)).map(|n| (format!("F{n}"), 0x6F + n));
    let named = [
        ("Insert", 0x2D), ("Delete", 0x2E), ("Home", 0x24), ("End", 0x23), ("Page Up", 0x21),
        ("Page Down", 0x22), ("Scroll Lock", 0x91), ("Pause", 0x13), ("Num *", 0x6A), ("Num /", 0x6F),
        ("Num -", 0x6D), ("Num +", 0x6B), ("Num 9", 0x69), ("Num .", 0x6E),
    ];
    // Not W, A, S or D: they walk and drive.
    let letters = (b'B'..=b'Z').filter(|c| !b"DSW".contains(c));
    let marks = [(";", 0xBA), ("'", 0xDE), (",", 0xBC), (".", 0xBE), ("/", 0xBF), ("[", 0xDB), ("]", 0xDD), ("=", 0xBB)];
    function
        .chain(named.map(|(name, vk)| (name.to_owned(), vk)))
        .chain(letters.chain(b'0'..=b'9').map(|c| (char::from(c).to_string(), c)))
        .chain(marks.map(|(name, vk)| (name.to_owned(), vk)))
        .collect()
});

/// The menu's key under PengVIn (ui.cpp, kAutoPengVIn) when settings.ini names none it can use.
const MENU_AUTO: u8 = 0x73;
/// The keys the automatic one moves to, in order, when another hotkey has it (ui.cpp, kSpare).
const SPARE: [u8; 19] = [
    0x74, 0x73, 0x7B, 0x7A, 0x77, 0x72, 0x75, 0x78, 0x76, 0x79, 0x70, 0x71, 0x24, 0x23, 0x21, 0x22, 0x2E, 0x13, 0x91,
];
/// The other hotkeys (ui.cpp, kHotkeyIni). Reload Plugins keeps its key in ViceHook, but its pad
/// pair in settings.ini.
const OTHERS: [&str; 11] = [
    "clean", "ghost", "noclip", "first_person", "waypoint", "undo_teleport", "auto_drive", "vehicle_jump",
    "restore_character", "spooner", "reload_plugins",
];

/// The pad buttons a pair is made of (ui.cpp, kPadButtons), by their settings.ini names.
pub(super) const BUTTONS: [&str; 16] =
    ["LB", "RB", "LT", "RT", "LS", "RS", "View", "Menu", "A", "B", "X", "Y", "Up", "Down", "Left", "Right"];
/// RB + d-pad up (ui.cpp, kMenuPadAuto).
const PAD_AUTO: [usize; 2] = [1, 12];
/// RB + d-pad right, ViceMenu's, and left, Villain Wear's, which Kerosene never takes (reservedPad).
const PAD_RESERVED: [[usize; 2]; 2] = [[1, 15], [1, 14]];
/// The d-pad. Kerosene reads a pair of its directions, but opposite ones can't be pressed together,
/// and the others are pressed by a thumb that slips.
const PAD_DIRECTIONS: std::ops::Range<usize> = 12..16;

/// Kerosene's settings for its row on the page.
pub(super) struct Settings {
    folder: PathBuf,
    file: bool,
    languages: Vec<&'static str>,
    language: usize,
    keys: Vec<&'static str>,
    key: usize,
    pad: [usize; 2],
}

/// A file named in the folder the page lists is Kerosene's build, by the API and metadata it carries.
pub(super) fn is_kerosene(label: &str, meta: &Metadata) -> bool {
    label == "PengVIn Native" && carries_kerosene(meta)
}

pub(super) fn carries_kerosene(meta: &Metadata) -> bool {
    meta.name == NAME && meta.author == AUTHOR
}

/// Kerosene's folder for the library `file` (as listed, maybe switched off) in `root`: `Kerosene/`
/// beside the folder the host gives that library, whatever the library's name.
fn folder(root: &Path, file: &str) -> Option<PathBuf> {
    let given = mods::data_dir(root, &root.join(file.strip_suffix(".disabled").unwrap_or(file)))?;
    Some(given.parent()?.join(NAME))
}

/// Kerosene's settings, if `file` in `root` is Kerosene and its settings.ini can be read.
pub(super) fn find(root: &Path, file: &str, label: &str, meta: &Metadata) -> Option<Settings> {
    if !is_kerosene(label, meta) {
        return None;
    }
    let folder = folder(root, file)?;
    let text = read(&folder).ok()?;
    let (languages, language) = languages(&folder, &text);
    let (keys, key) = menu_keys(&text);
    Some(Settings {
        file: folder.join(SETTINGS).is_file(),
        languages: languages.into_iter().map(|(_, name)| name).collect(),
        language,
        keys: keys.iter().map(|&i| KEYS[i].0.as_str()).collect(),
        key: keys.iter().position(|&i| i == key).unwrap_or(0),
        pad: menu_pad(&text).0,
        folder,
    })
}

impl Settings {
    pub(super) fn row(self) -> KeroseneSettings {
        let index = |i: usize| i32::try_from(i).unwrap_or(-1);
        KeroseneSettings {
            banner: banner(&self.folder),
            file: self.file,
            languages: view::strings(self.languages),
            language: index(self.language),
            keys: view::strings(self.keys),
            key: index(self.key),
            first: index(self.pad[0]),
            second: index(self.pad[1]),
        }
    }
}

/// Kerosene's banner, or nothing to show if it is missing, too big, not a PNG or does not decode.
fn banner(folder: &Path) -> Image {
    let file = folder.join(BANNER);
    let fits = fs::metadata(&file).is_ok_and(|info| info.is_file() && info.len() <= MAX_BANNER);
    let png = || {
        let mut signature = [0; 8];
        fs::File::open(&file).and_then(|mut f| f.read_exact(&mut signature)).is_ok_and(|()| signature == *b"\x89PNG\r\n\x1a\n")
    };
    (fits && png()).then(|| Image::load_from_path(&file).ok()).flatten().unwrap_or_default()
}

/// settings.ini, or nothing while Kerosene has not written one.
fn read(folder: &Path) -> io::Result<Vec<u8>> {
    let file = match fs::File::open(folder.join(SETTINGS)) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        file => file?,
    };
    let mut text = Vec::new();
    file.take(MAX_SETTINGS + 1).read_to_end(&mut text)?;
    if text.len() as u64 > MAX_SETTINGS {
        return Err(io::Error::other("settings.ini is too big"));
    }
    Ok(text)
}

/// Writes settings.ini under a temporary name in its folder, then renames it into place.
fn write(folder: &Path, text: &[u8]) -> Result<()> {
    // As the host makes it: a local folder, not a link to another.
    let data_dir = folder.parent().context("Kerosene's data folder")?;
    let state_dir = data_dir.parent().context("PengVIn's state folder")?;
    for dir in [state_dir, data_dir, folder] {
        match fs::create_dir(dir) {
            Err(error) if error.kind() != io::ErrorKind::AlreadyExists => return Err(error).context(dir.display().to_string()),
            _ => ensure!(dir.symlink_metadata()?.is_dir(), "{} is not a folder", dir.display()),
        }
    }
    let file = folder.join(SETTINGS);
    let mut tmp = NamedTempFile::new_in(folder)?;
    tmp.write_all(text)?;
    if let Ok(info) = fs::metadata(&file) {
        tmp.as_file().set_permissions(info.permissions())?;
    }
    tmp.as_file().sync_all()?;
    tmp.persist(&file)?;
    Ok(())
}

fn trim(text: &[u8]) -> &[u8] {
    let blank = |c: &u8| b" \t\r\n".contains(c);
    let start = text.iter().position(|c| !blank(c)).unwrap_or(text.len());
    let end = text.iter().rposition(|c| !blank(c)).map_or(start, |end| end + 1);
    &text[start..end]
}

/// A line as Kerosene's Ini::load reads it: its key and value, trimmed. Kerosene skips comments
/// and section headers; here their keys start with #, ; or [, so they never name a setting.
fn setting(line: &[u8]) -> Option<(&[u8], &[u8])> {
    let line = trim(line);
    let eq = line.iter().position(|&c| c == b'=')?;
    Some((trim(&line[..eq]), trim(&line[eq + 1..])))
}

/// Every setting in the file: without a BOM at its start, and the last line of a key winning.
fn settings(text: &[u8]) -> HashMap<&[u8], &[u8]> {
    text.strip_prefix(BOM).unwrap_or(text).split(|&c| c == b'\n').filter_map(setting).collect()
}

fn value<'a>(text: &'a [u8], key: &str) -> Option<&'a [u8]> {
    settings(text).get(key.as_bytes()).copied()
}

/// `text` with every line of `key` set to `value`, or with `key=value` added at the end. Nothing
/// else changes: not the BOM, the line endings, comments, spacing or other settings.
fn with_value(text: &[u8], key: &str, value: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(text.len() + key.len() + value.len() + 3);
    let mut found = false;
    for (n, line) in text.split_inclusive(|&c| c == b'\n').enumerate() {
        let read = if n == 0 { line.strip_prefix(BOM).unwrap_or(line) } else { line };
        if setting(read).is_none_or(|(name, _)| name != key.as_bytes()) {
            out.extend_from_slice(line);
            continue;
        }
        let eq = line.iter().position(|&c| c == b'=').expect("a setting has =");
        let start = eq + 1 + line[eq + 1..].iter().take_while(|c| b" \t".contains(c)).count();
        let ending: &[u8] = if line.ends_with(b"\r\n") { b"\r\n" } else if line.ends_with(b"\n") { b"\n" } else { b"" };
        out.extend_from_slice(&line[..start]);
        out.extend_from_slice(value.as_bytes());
        out.extend_from_slice(ending);
        found = true;
    }
    if !found {
        let newline: &[u8] = if text.windows(2).any(|pair| pair == b"\r\n") { b"\r\n" } else { b"\n" };
        if !out.is_empty() && !out.ends_with(b"\n") {
            out.extend_from_slice(newline);
        }
        out.extend_from_slice(format!("{key}={value}").as_bytes());
        out.extend_from_slice(newline);
    }
    out
}

/// The languages Kerosene can show from its folder: English, and those whose locale file is there.
fn languages(folder: &Path, text: &[u8]) -> (Vec<(&'static str, &'static str)>, usize) {
    let locales = folder.join("locales");
    let languages: Vec<_> = LANGUAGES
        .into_iter()
        .filter(|(code, _)| *code == "en-US" || locales.join(format!("{code}.ini")).is_file())
        .collect();
    let chosen = value(text, "language");
    let shown = languages.iter().position(|(code, _)| Some(code.as_bytes()) == chosen).unwrap_or(0);
    (languages, shown)
}

/// A key as Kerosene reads one (keyFromName): its name in any case, or its code as 0x...
fn key(name: &[u8]) -> Option<usize> {
    let name = String::from_utf8_lossy(trim(name)).to_lowercase();
    if let Some(hex) = name.strip_prefix("0x") {
        let vk = u8::from_str_radix(hex, 16).ok()?;
        return KEYS.iter().position(|k| k.1 == vk);
    }
    KEYS.iter().position(|k| k.0.to_lowercase() == name)
}

/// A key binding's key, with or without Ctrl, Alt and Shift (keybinds.cpp, parseKey).
fn binding_key(field: &[u8]) -> Option<usize> {
    let mut rest = trim(field);
    'strip: loop {
        for prefix in [&b"ctrl+"[..], b"alt+", b"shift+"] {
            if rest.len() > prefix.len() && rest[..prefix.len()].eq_ignore_ascii_case(prefix) {
                rest = &rest[prefix.len()..];
                continue 'strip;
            }
        }
        return key(rest);
    }
}

/// The key binding lines' fields: key, then pad pair from the six-field form on (keybinds.cpp, load).
fn bindings<'a>(all: &HashMap<&'a [u8], &'a [u8]>) -> impl Iterator<Item = Vec<&'a [u8]>> {
    all.iter()
        .filter(|(name, _)| name.starts_with(b"keybind."))
        .map(|(_, value)| value.split(|&c| c == b'|').collect::<Vec<_>>())
        .filter(|fields| fields.len() >= 5)
}

/// The keys the menu can take, as indices into KEYS, and the one it has: the key settings.ini names,
/// or the automatic one. Like Kerosene's own picker, the list leaves out a key another hotkey has or
/// a key binding uses.
fn menu_keys(text: &[u8]) -> (Vec<usize>, usize) {
    let all = settings(text);
    let others: Vec<usize> = OTHERS[..10]
        .iter()
        .filter_map(|name| all.get(format!("{name}_key").as_bytes()).and_then(|v| key(v)))
        .collect();
    let bound = bindings(&all).filter_map(|fields| binding_key(fields[0]));
    let taken: Vec<usize> = others.iter().copied().chain(bound).collect();
    let free = |vk: u8| KEYS.iter().position(|k| k.1 == vk).filter(|i| !others.contains(i));
    let current = all
        .get(b"menu_key".as_slice())
        .and_then(|v| key(v))
        .or_else(|| free(MENU_AUTO).or_else(|| SPARE.into_iter().find_map(free)))
        .unwrap_or_default();
    let offered = (0..KEYS.len()).filter(|i| *i == current || !taken.contains(i)).collect();
    (offered, current)
}

/// A pad pair as Kerosene reads one (padComboFromName): two different buttons joined by +.
fn pair(text: &[u8]) -> Option<[usize; 2]> {
    let text = String::from_utf8_lossy(trim(text)).to_lowercase();
    let mut found = Vec::new();
    for part in text.split('+') {
        let button = BUTTONS.iter().position(|b| b.to_lowercase() == part.trim_matches([' ', '\t', '\r', '\n']))?;
        if found.contains(&button) {
            return None;
        }
        found.push(button);
    }
    found.try_into().ok()
}

fn same(a: [usize; 2], b: [usize; 2]) -> bool {
    a == b || a == [b[1], b[0]]
}

fn reserved(p: [usize; 2]) -> bool {
    PAD_RESERVED.iter().any(|r| same(p, *r))
}

/// The menu's pad pair, and those another hotkey or a key binding has.
fn menu_pad(text: &[u8]) -> ([usize; 2], Vec<[usize; 2]>) {
    let all = settings(text);
    let mut taken: Vec<[usize; 2]> = OTHERS
        .iter()
        .filter_map(|name| all.get(format!("{name}_pad").as_bytes()).and_then(|v| pair(v)))
        .filter(|p| !reserved(*p))
        .collect();
    taken.extend(bindings(&all).filter(|fields| fields.len() >= 6).filter_map(|fields| pair(fields[1])));
    let current = all
        .get(b"menu_pad".as_slice())
        .and_then(|v| pair(v))
        .filter(|p| !reserved(*p))
        .unwrap_or(PAD_AUTO);
    (current, taken)
}

/// The pair after `button` is picked for one of its two places: kept if Kerosene takes it for the
/// menu, else with the other place moved to the button this one had, or to the first that fits.
fn pick(pad: [usize; 2], place: usize, button: usize, taken: &[[usize; 2]]) -> Option<[usize; 2]> {
    let fits = |p: [usize; 2]| {
        p[0] != p[1]
            && !reserved(p)
            && !p.iter().all(|button| PAD_DIRECTIONS.contains(button))
            && !taken.iter().any(|t| same(p, *t))
    };
    let other = 1 - place;
    let mut next = pad;
    next[place] = button;
    [pad[other], pad[place]].into_iter().chain(0..BUTTONS.len()).find_map(|partner| {
        next[other] = partner;
        fits(next).then_some(next)
    })
}

/// settings.ini with `language` set to the language named `name`, if Kerosene's folder has it.
/// The language already shown changes nothing.
fn set_language(folder: &Path, text: &[u8], name: &str) -> Result<Vec<u8>> {
    let (languages, shown) = languages(folder, text);
    let index = languages.iter().position(|(_, n)| *n == name).context("This language is not in Kerosene's folder.")?;
    Ok(if index == shown { text.to_vec() } else { with_value(text, "language", languages[index].0) })
}

/// settings.ini with `menu_key` set to the key named `name`, if the menu can take it. The key
/// already shown changes nothing.
fn set_menu_key(text: &[u8], name: &str) -> Result<Vec<u8>> {
    let (offered, current) = menu_keys(text);
    let index = offered.into_iter().find(|&i| KEYS[i].0 == name).context("Kerosene can't open its menu with this key.")?;
    Ok(if index == current { text.to_vec() } else { with_value(text, "menu_key", &KEYS[index].0) })
}

/// settings.ini with `button` in one place of `menu_pad`. The pair already shown changes nothing.
fn set_menu_pad(text: &[u8], place: usize, button: &str) -> Result<Vec<u8>> {
    let button = BUTTONS.iter().position(|b| *b == button).context("Not a pad button.")?;
    ensure!(place < 2, "A pair has two buttons.");
    let (pad, taken) = menu_pad(text);
    let next = pick(pad, place, button, &taken).context("Kerosene can't open its menu with this pair.")?;
    Ok(if next == pad { text.to_vec() } else { with_value(text, "menu_pad", &format!("{}+{}", BUTTONS[next[0]], BUTTONS[next[1]])) })
}

impl App {
    /// Rewrite Kerosene's settings.ini for the row `file`, once the title is closed and while the
    /// file is still Kerosene.
    fn edit_kerosene(&self, file: &str, edit: impl FnOnce(&Path, &[u8]) -> Result<Vec<u8>>) {
        let Some(root) = self.mods.borrow().root.clone() else { return };
        if self.state.borrow().activity != Activity::Idle {
            return self.fill_mods(None);
        }
        let result = (|| {
            let (label, meta) = library::inspect_file(&root, file)?;
            ensure!(is_kerosene(label, &meta), "The mod list changed, so refresh it.");
            let folder = folder(&root, file).context("Kerosene's folder")?;
            let text = read(&folder)?;
            let changed = edit(&folder, &text)?;
            if changed != text {
                write(&folder, &changed)?;
            }
            Ok(())
        })();
        self.app().set_message(s(result.err().map(|why: anyhow::Error| format!("{why:#}")).unwrap_or_default()));
        self.fill_mods(Some(file.to_owned()));
    }

    pub(super) fn wire_kerosene(self: &std::rc::Rc<Self>) {
        let ui = self.mods_ui();
        ui.set_buttons(view::strings(BUTTONS));
        let me = self.clone();
        ui.on_set_language(move |file, name| me.edit_kerosene(&file, |folder, text| set_language(folder, text, &name)));
        let me = self.clone();
        ui.on_set_menu_key(move |file, name| me.edit_kerosene(&file, |_, text| set_menu_key(text, &name)));
        let me = self.clone();
        ui.on_set_menu_pad(move |file, place, button| {
            let place = usize::try_from(place).unwrap_or(usize::MAX);
            me.edit_kerosene(&file, |_, text| set_menu_pad(text, place, &button));
        });
        let me = self.clone();
        ui.on_open_settings(move |file| {
            let Some(root) = me.mods.borrow().root.clone() else { return };
            if let Some(folder) = folder(&root, &file) {
                open(&folder.join(SETTINGS).to_string_lossy());
            }
        });
    }
}

#[cfg(test)]
pub(super) mod tests;
