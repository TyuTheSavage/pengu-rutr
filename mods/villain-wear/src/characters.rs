//! Shared character files and the Fur tab's list (Looks tab Export / Import; rail tab Fur). Files only, nothing of the
//! game: the format and every check are in `cac_core::impex` (ported from Modmee impex_fmt.h / impex.inc v0.30.1, KLVS,
//! Z-ROX, GPL-3.0-or-later). The folder is `villain-wear-characters` beside the DLL. Every step is logged; a file that
//! cannot be read is skipped with its reason, a write never replaces an existing file.

use std::path::PathBuf;

use cac_core::impex::{self, Character, Who};
use cac_core::{Appearance, Catalog};

use crate::{beside, log};

fn folder() -> Option<PathBuf> {
    beside(impex::FOLDER)
}

/// Writes one character file; returns the file name or why not.
pub fn export(name: &str, look: &Appearance, catalog: &Catalog, female: Option<bool>) -> Result<String, String> {
    let dir = folder().ok_or("no folder beside the DLL")?;
    std::fs::create_dir_all(&dir).map_err(|e| format!("cannot make {}: {e}", impex::FOLDER))?;
    let base = impex::file_name(name);
    let stem = base.trim_end_matches(".txt").to_string();
    let path = (0..100)
        .map(|n| if n == 0 { dir.join(&base) } else { dir.join(format!("{stem} {}.txt", n + 1)) })
        .find(|p| !p.exists())
        .ok_or("too many files of that name")?;
    let who = match female {
        Some(true) => Who::Lucia,
        Some(false) => Who::Jason,
        None => Who::Person,
    };
    let c = Character { name: name.to_string(), who, female, look: look.clone() };
    let text = impex::export(&c, |i| catalog.get(i).map(|it| it.display()));
    // create_new: never replaces a file someone put there in the meantime
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(&path).map_err(|e| format!("cannot write: {e}"))?;
    std::io::Write::write_all(&mut f, text.as_bytes()).map_err(|e| format!("cannot write: {e}"))?;
    let file = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    log(&format!("characters: exported '{name}' ({} pieces) to {}/{file}", look.outfit.len(), impex::FOLDER));
    Ok(file)
}

/// Reads every `.txt` of the folder (at most `impex::MAX_FILES`, each at most `impex::MAX_BYTES`); the good ones as
/// (name, look), and one line per file for the log / notice.
pub fn import(catalog: &Catalog) -> (Vec<(String, Appearance)>, Vec<String>) {
    let mut out = Vec::new();
    let mut notes = Vec::new();
    let Some(dir) = folder() else { return (out, vec!["no folder beside the DLL".into()]) };
    let Ok(rd) = std::fs::read_dir(&dir) else {
        log(&format!("characters: no {} folder yet; nothing to import", impex::FOLDER));
        return (out, vec![format!("No shared characters yet (put files in {})", impex::FOLDER)]);
    };
    let mut files: Vec<PathBuf> = rd.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("txt"))).collect();
    files.sort();
    for p in files.into_iter().take(impex::MAX_FILES) {
        let file = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let text = match std::fs::metadata(&p) {
            Ok(m) if !m.is_file() || m.len() > impex::MAX_BYTES as u64 => Err("too big to be a character file".to_string()),
            Ok(_) => std::fs::read(&p).map_err(|e| e.to_string()).and_then(|b| String::from_utf8(b).map_err(|_| "not UTF-8 text".to_string())),
            Err(e) => Err(e.to_string()),
        };
        match text.and_then(|t| impex::import(&t, |i| catalog.get(i).is_some())) {
            Ok(r) => {
                log(&format!(
                    "characters: {file}: '{}' read, {} pieces, {} unknown pieces skipped{}{}, {} lines not read",
                    r.character.name,
                    r.character.look.outfit.len(),
                    r.skipped.len(),
                    if r.skipped.is_empty() { "" } else { ": " },
                    r.skipped.join(", "),
                    r.dropped
                ));
                out.push((r.character.name, r.character.look));
            }
            Err(why) => {
                log(&format!("characters: {file}: not read ({why})"));
                notes.push(format!("{file}: {why}"));
            }
        }
    }
    (out, notes)
}

/// The title's tint palettes for the Fur tab's zone colours: villain-wear-fur-palette.tsv beside the DLL (built
/// locally by tools/furmat/tint_palettes.py --menu from the user's own files). Missing or unreadable: empty table.
pub fn fur_palettes() -> cac_core::fur_palette::PaletteTable {
    const FILE: &str = "villain-wear-fur-palette.tsv";
    let Some(text) = crate::read_data_or_builtin(FILE, 1024 * 1024) else { return Default::default() };
    let (t, bad) = cac_core::fur_palette::PaletteTable::parse(&text);
    log(&format!("fur tab: {} palettes from {FILE}{}", t.palettes().len(), if bad.is_empty() { String::new() } else { format!("; unreadable lines {bad:?}") }));
    t
}

/// The Fur tab's items: villain-wear-furry.tsv beside the DLL (the furry aggro list), sorted. Missing: empty (no tab).
pub fn fur_list() -> Vec<u32> {
    let Some(text) = crate::read_data_or_builtin(crate::furry_aggro::LIST_FILE, 1024 * 1024) else { return Vec::new() };
    let (v, warn) = crate::furry_aggro_logic::parse_furry_list(&text);
    log(&format!("fur tab: {} items from {}{}", v.len(), crate::furry_aggro::LIST_FILE, if warn.is_empty() { String::new() } else { format!("; {}", warn.join("; ")) }));
    v
}

/// Items the title does not load by default: villain-wear-unavailable.tsv beside the DLL (findings/DQ-unloaded-packs.md).
/// Missing: none (every card shown and previewable as before).
pub fn unavailable_list() -> cac_core::unavailable::Unavailable {
    let file = cac_core::unavailable::FILE;
    let Some(text) = crate::read_data_or_builtin(file, 1024 * 1024) else { return Default::default() };
    let (t, bad) = cac_core::unavailable::parse(&text);
    let mut ids: Vec<u32> = t.keys().copied().collect();
    ids.sort_unstable();
    log(&format!(
        "unavailable: {} items the title does not load, hidden unless \"Show unavailable\", never previewed, from {file}: {ids:08x?}{}",
        t.len(),
        if bad.is_empty() { String::new() } else { format!("; unreadable lines {bad:?}") }
    ));
    t
}
