//! The languages of the launcher and the installer. Their text is written in English; each
//! `translations/<code>.po` file adds a language, and a message it leaves out shows in English.
//!
//! The windows show text through the `Locale` global: `Locale.t("…")` around text in Slint, and `en("…")` around
//! English that Rust hands to a window, which shows it through `Locale.t` too. A value goes in a message through a
//! `{placeholder}` and `Locale.fill`, never by joining pieces, so a translation can put it where its grammar wants.

use std::collections::HashMap;
use std::sync::OnceLock;

// CATALOGS: each translation's code and text, as the build script finds them in translations/.
include!(concat!(env!("OUT_DIR"), "/catalogs.rs"));

/// The context of the entry whose translation is the language's own name, as the language menu shows it.
const NAME: &str = "language name";

/// Marks English text that Rust hands to a window, which shows it translated, so the template test finds it.
pub const fn en(text: &'static str) -> &'static str {
    text
}

pub struct Language {
    /// As the file is named: `pt_BR`; `en` for English.
    pub code: &'static str,
    /// In the language itself: `Português (Brasil)`.
    pub name: String,
    messages: HashMap<String, String>,
}

impl Language {
    /// The code as a title bar shows it: `PT-BR`.
    pub fn short(&self) -> String {
        self.code.replace('_', "-").to_uppercase()
    }

    pub fn translate(&self, source: &str) -> String {
        self.messages.get(source).cloned().unwrap_or_else(|| source.into())
    }
}

/// English, which needs no file, and then the bundled translations in the order of their codes.
pub fn languages() -> &'static [Language] {
    static LANGUAGES: OnceLock<Vec<Language>> = OnceLock::new();
    LANGUAGES.get_or_init(|| {
        let mut list = vec![Language { code: "en", name: "English".into(), messages: HashMap::new() }];
        for &(code, text) in CATALOGS {
            let mut name = String::new();
            let mut messages = HashMap::new();
            for entry in entries(text) {
                match entry.context.as_deref() {
                    _ if entry.text.is_empty() || entry.fuzzy => {}
                    Some(NAME) => name = entry.text,
                    Some(_) => {}
                    None => _ = messages.insert(entry.source, entry.text),
                }
            }
            list.push(Language { code, name: if name.is_empty() { code.into() } else { name }, messages });
        }
        list
    })
}

/// `source` in the language `code`; in English when the language or the message is missing.
pub fn lookup(code: &str, source: &str) -> String {
    languages().iter().find(|language| language.code == code).map_or_else(|| source.into(), |language| language.translate(source))
}

/// The language the desktop asks for, from the environment.
pub fn system() -> &'static Language {
    &languages()[pick(languages(), &wanted(|name| std::env::var(name).ok()))]
}

/// The language picked by its code, as a preference keeps it; the desktop's when empty or no longer bundled.
pub fn chosen(code: &str) -> &'static Language {
    languages().iter().find(|language| !code.is_empty() && language.code == code).unwrap_or_else(system)
}

/// Puts `value` in place of `{name}`, or of the only placeholder when `name` is empty.
pub fn fill(text: &str, name: &str, value: &str) -> String {
    let span = if name.is_empty() {
        text.find('{').and_then(|start| text[start..].find('}').map(|end| (start, start + end + 1)))
    } else {
        let mark = format!("{{{name}}}");
        text.find(&mark).map(|start| (start, start + mark.len()))
    };
    match span {
        Some((start, end)) => format!("{}{value}{}", &text[..start], &text[end..]),
        None => text.into(),
    }
}

/// The languages the desktop asks for, most wanted first, as gettext reads them: `LANGUAGE` lists them in order, and
/// `LC_ALL`, `LC_MESSAGES` or `LANG` names the one in effect. The C locale asks for English.
pub fn wanted(get: impl Fn(&str) -> Option<String>) -> Vec<String> {
    let effective = ["LC_ALL", "LC_MESSAGES", "LANG"].into_iter().filter_map(&get).find(|value| !value.trim().is_empty());
    let tag = |value: &str| value.trim().split(['.', '@']).next().unwrap_or("").replace('-', "_");
    if effective.as_deref().map(tag).is_some_and(|tag| tag == "C" || tag == "POSIX") {
        return vec!["en".into()];
    }
    let mut list = Vec::new();
    for value in get("LANGUAGE").unwrap_or_default().split(':').map(str::to_owned).chain(effective) {
        let tag = tag(&value);
        let valid = !tag.is_empty() && tag.len() <= 32 && tag.split('_').all(|part| !part.is_empty() && part.bytes().all(|b| b.is_ascii_alphanumeric()));
        if valid && !list.contains(&tag) {
            list.push(tag);
        }
    }
    list
}

/// The language to show: the first wanted one that is bundled, by its full code and then by its language alone, so
/// `pt_PT` finds `pt_BR`. English otherwise.
pub fn pick(languages: &[Language], wanted: &[String]) -> usize {
    let base = |code: &str| code.split('_').next().unwrap_or("").to_ascii_lowercase();
    wanted
        .iter()
        .find_map(|tag| {
            languages.iter().position(|language| language.code.eq_ignore_ascii_case(tag))
                .or_else(|| languages.iter().position(|language| base(language.code) == base(tag)))
        })
        .unwrap_or(0)
}

pub struct Entry {
    pub context: Option<String>,
    pub source: String,
    pub text: String,
    pub fuzzy: bool,
}

/// The entries of a gettext `.po` file, header left out.
pub fn entries(po: &str) -> Vec<Entry> {
    #[derive(PartialEq)]
    enum Field { None, Context, Source, Text }
    let mut list = Vec::new();
    let (mut context, mut source, mut text, mut fuzzy, mut field) = (None::<String>, None::<String>, String::new(), false, Field::None);
    let mut finish = |context: &mut Option<String>, source: &mut Option<String>, text: &mut String, fuzzy: &mut bool| {
        if let Some(source) = source.take().filter(|source| !source.is_empty()) {
            list.push(Entry { context: context.take(), source, text: std::mem::take(text), fuzzy: *fuzzy });
        }
        *context = None;
        text.clear();
        *fuzzy = false;
    };
    for line in po.lines().map(str::trim) {
        let (keyword, rest) = line.split_once(' ').unwrap_or((line, ""));
        if line.starts_with("#,") && line.contains("fuzzy") {
            if source.is_some() { finish(&mut context, &mut source, &mut text, &mut fuzzy); }
            fuzzy = true;
        } else if line.starts_with('"') {
            let part = unquote(line);
            match field {
                Field::Context => context.get_or_insert_default().push_str(&part),
                Field::Source => source.get_or_insert_default().push_str(&part),
                Field::Text => text.push_str(&part),
                Field::None => {}
            }
        } else if keyword == "msgctxt" {
            if source.is_some() { finish(&mut context, &mut source, &mut text, &mut fuzzy); }
            context = Some(unquote(rest));
            field = Field::Context;
        } else if keyword == "msgid" {
            if source.is_some() { finish(&mut context, &mut source, &mut text, &mut fuzzy); }
            source = Some(unquote(rest));
            field = Field::Source;
        } else if keyword == "msgstr" {
            text = unquote(rest);
            field = Field::Text;
        } else if line.is_empty() || line.starts_with('#') {
            field = Field::None;
        }
    }
    finish(&mut context, &mut source, &mut text, &mut fuzzy);
    list
}

fn unquote(quoted: &str) -> String {
    let inner = quoted.trim().strip_prefix('"').and_then(|s| s.strip_suffix('"')).unwrap_or("");
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some(other) => out.push(other),
            None => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    fn root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    fn template_path() -> PathBuf {
        root().join("crates/pengvin-gui/translations/pengvin.pot")
    }

    /// Every file under `dir` with the extension `ext`, in a stable order.
    fn files(dir: &Path, ext: &str, found: &mut Vec<PathBuf>) {
        let mut entries: Vec<_> = std::fs::read_dir(dir).unwrap().map(|entry| entry.unwrap().path()).collect();
        entries.sort();
        for path in entries {
            if path.is_dir() {
                files(&path, ext, found);
            } else if path.extension().is_some_and(|e| e == ext) {
                found.push(path);
            }
        }
    }

    /// The quoted text that starts where `from` begins.
    fn quoted(from: &str) -> String {
        let mut out = String::new();
        let mut chars = from.chars();
        while let Some(c) = chars.next() {
            match c {
                '"' => break,
                '\\' => out.extend(chars.next()),
                c => out.push(c),
            }
        }
        out
    }

    /// `text` with the inside of its strings and its comments blanked, byte for byte: a pattern found in it is code,
    /// and each string keeps its quotes where `text` has them.
    fn code(text: &str) -> String {
        let bytes = text.as_bytes();
        let mut out = bytes.to_vec();
        let blank = |out: &mut [u8], from: usize, to: usize| {
            for byte in &mut out[from..to.min(bytes.len())] {
                if *byte != b'\n' {
                    *byte = b' ';
                }
            }
        };
        let word = |at: usize| at > 0 && (bytes[at - 1].is_ascii_alphanumeric() || bytes[at - 1] == b'_');
        let mut i = 0;
        while i < bytes.len() {
            let rest = &bytes[i..];
            if rest.starts_with(b"//") {
                let end = rest.iter().position(|&b| b == b'\n').map_or(bytes.len(), |n| i + n);
                blank(&mut out, i, end);
                i = end;
            } else if rest.starts_with(b"/*") {
                let end = text[i + 2..].find("*/").map_or(bytes.len(), |n| i + n + 4);
                blank(&mut out, i, end);
                i = end;
            } else if rest[0] == b'\'' && rest.get(1) == Some(&b'\\') {
                // An escaped character, such as '\'' or '\u{22}'.
                let end = text.get(i + 3..).and_then(|rest| rest.find('\'')).map_or(bytes.len(), |n| i + 3 + n);
                blank(&mut out, i + 1, end);
                i = end + 1;
            } else if rest[0] == b'\'' && rest.get(2) == Some(&b'\'') {
                blank(&mut out, i + 1, i + 2);
                i += 3;
            } else if rest[0] == b'r' && (!word(i) || (bytes[i - 1] == b'b' && !word(i - 1)))
                && rest[1..].iter().find(|&&b| b != b'#') == Some(&b'"')
            {
                let hashes = rest[1..].iter().take_while(|&&b| b == b'#').count();
                let close = format!("\"{}", "#".repeat(hashes));
                let open = i + 1 + hashes;
                let end = text[open + 1..].find(&close).map_or(bytes.len(), |n| open + 1 + n);
                blank(&mut out, open + 1, end);
                i = end + close.len();
            } else if rest[0] == b'"' {
                let mut end = i + 1;
                while end < bytes.len() && bytes[end] != b'"' {
                    end += if bytes[end] == b'\\' { 2 } else { 1 };
                }
                blank(&mut out, i + 1, end);
                i = end + 1;
            } else {
                i += 1;
            }
        }
        String::from_utf8(out).expect("only whole characters are blanked")
    }

    /// Where the bracket at `open` closes in `code`.
    fn close(code: &str, open: usize) -> usize {
        let mut depth = 0;
        for (at, byte) in code.bytes().enumerate().skip(open) {
            match byte {
                b'(' | b'[' | b'{' => depth += 1,
                b')' | b']' | b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return at;
                    }
                }
                _ => {}
            }
        }
        code.len()
    }

    /// The pieces of `code[from..to]` between the `separator`s that are outside brackets.
    fn pieces(code: &str, from: usize, to: usize, separator: u8) -> Vec<(usize, usize)> {
        let (mut list, mut start, mut depth) = (Vec::new(), from, 0);
        for (at, byte) in code.bytes().enumerate().take(to).skip(from) {
            match byte {
                b'(' | b'[' | b'{' => depth += 1,
                b')' | b']' | b'}' => depth -= 1,
                _ if byte == separator && depth == 0 => {
                    list.push((start, at));
                    start = at + 1;
                }
                _ => {}
            }
        }
        list.push((start, to));
        list
    }

    /// Where each string in `code[from..to]` opens.
    fn strings(code: &str, from: usize, to: usize) -> Vec<usize> {
        code[from..to].match_indices('"').map(|(at, _)| from + at).step_by(2).collect()
    }

    /// What is inside the brackets of each use of the macro `name` in `code`.
    fn uses(code: &str, name: &str) -> Vec<(usize, usize)> {
        let mark = format!("{name}!");
        code.match_indices(&mark)
            .filter(|(at, _)| !code[..*at].ends_with(|c: char| c.is_alphanumeric() || c == '_'))
            .filter_map(|(at, _)| {
                let after = &code[at + mark.len()..];
                let open = at + mark.len() + after.len() - after.trim_start().len();
                matches!(code.as_bytes().get(open), Some(b'(' | b'[' | b'{')).then(|| (open + 1, close(code, open)))
            })
            .collect()
    }

    /// A setting's title when it gives none, as `pengvin_core::config::title` makes it from the field's name.
    fn title(name: &str) -> String {
        let spaced = name.replace('_', " ");
        let mut letters = spaced.chars();
        letters.next().map(|first| first.to_uppercase().chain(letters).collect()).unwrap_or_default()
    }

    /// The text the Settings page shows from the settings' declarations in `text`, each with where it starts: the
    /// titles and help lines of `section!`, its groups and the titles its fields take from their names, the labels
    /// of `choices!` and of the macros made on it, the title and help line closing each `graphics!` row, and the
    /// group and section names of the `rows!` and `groups!` tables that lay the page out.
    fn settings_text(text: &str, code: &str) -> Vec<(usize, String)> {
        let literal = |at: usize| quoted(&text[at + 1..]);
        let mut found = Vec::new();
        for mark in ["#[title = \"", "#[help = \""] {
            found.extend(code.match_indices(mark).map(|(at, _)| (at, literal(at + mark.len() - 1))));
        }
        for (from, to) in uses(code, "section") {
            let Some(at) = code[from..to].find("struct ").map(|at| from + at + "struct ".len()) else { continue };
            let Some(open) = code[at..to].find('{').map(|n| at + n) else { continue };
            match code[at..open].find(" as \"") {
                Some(n) => found.push((at, literal(at + n + 4))),
                None => found.push((at, code[at..].chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect())),
            }
            let mut blocks = vec![(open, close(code, open))];
            let after = blocks[0].1 + 1;
            if code[after..to].trim_start().starts_with("maps") && let Some(n) = code[after..to].find('{') {
                blocks.push((after + n, close(code, after + n)));
            }
            for (open, end) in blocks {
                for (start, end) in pieces(code, open + 1, end, b',') {
                    let (mut at, mut titled) = (start, false);
                    loop {
                        at += code[at..end].len() - code[at..end].trim_start().len();
                        if !code[at..end].starts_with("#[") {
                            break;
                        }
                        titled |= code[at..end].starts_with("#[title");
                        at = close(code, at + 1) + 1;
                    }
                    let mut field = &code[at..end];
                    if let Some(after) = field.strip_prefix("pub").filter(|after| !after.starts_with(|c: char| c.is_alphanumeric() || c == '_')) {
                        field = after.trim_start();
                        if field.starts_with('(') {
                            field = field[field.find(')').map_or(0, |n| n + 1)..].trim_start();
                        }
                    }
                    let name: String = field.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
                    if !titled && !name.is_empty() && field[name.len()..].trim_start().starts_with(':') {
                        found.push((at, title(&name)));
                    }
                }
            }
        }
        for name in ["choices", "picked", "menu_choice"] {
            for (from, to) in uses(code, name) {
                for (at, _) in code[from..to].match_indices("=>") {
                    let after = &code[from + at + 2..];
                    let open = from + at + 2 + after.len() - after.trim_start().len();
                    if code[open..].starts_with('"') {
                        found.push((open, literal(open)));
                    }
                }
            }
        }
        for (from, to) in uses(code, "graphics") {
            for (start, end) in pieces(code, from, to, b';') {
                let strings = strings(code, start, end);
                found.extend(strings.iter().skip(strings.len().saturating_sub(2)).map(|&at| (at, literal(at))));
            }
        }
        for name in ["rows", "groups"] {
            for (from, to) in uses(code, name) {
                for at in strings(code, from, to) {
                    let end = at + 1 + code[at + 1..].find('"').unwrap_or(0);
                    if code[end + 1..].trim_start().starts_with([':', '{']) {
                        found.push((at, literal(at)));
                    }
                }
            }
        }
        // A number reads the same in every language.
        found.retain(|(_, text)| text.chars().any(char::is_alphabetic));
        found
    }

    /// Where the text starts in each call of `name` on a quoted text, which may stand on the next line.
    fn calls<'a>(code: &'a str, name: &'a str) -> impl Iterator<Item = usize> + 'a {
        code.match_indices(name).filter_map(move |(at, _)| {
            let inside = code[at + name.len()..].strip_prefix('(')?.trim_start();
            let whole = !code[..at].ends_with(|c: char| c.is_alphanumeric() || c == '_');
            (whole && inside.starts_with('"')).then(|| code.len() - inside.len() + 1)
        })
    }

    /// The English text the windows can show, each with the file it first appears in: `Locale.t("…")` in the Slint
    /// files; `en("…")` in the Rust that fills them and the settings the Settings page lists, which every crate can
    /// declare; and the messages the installer's setup.sh reports.
    fn messages() -> Vec<(String, String)> {
        let root = root();
        let mut found: Vec<(String, String)> = Vec::new();
        let mut add = |text: String, path: &Path| {
            if !found.iter().any(|(known, _)| *known == text) {
                found.push((text, path.strip_prefix(&root).unwrap_or(path).display().to_string()));
            }
        };
        let mut slint = Vec::new();
        files(&root.join("crates/pengvin-gui/ui"), "slint", &mut slint);
        files(&root.join("apps/pengvin-installer"), "slint", &mut slint);
        for path in &slint {
            let text = std::fs::read_to_string(path).unwrap();
            for at in calls(&text, "Locale.t") {
                add(quoted(&text[at..]), path);
            }
        }
        let mut rust: Vec<PathBuf> = Vec::new();
        for dir in ["apps/pengvin/src", "apps/pengvin-installer/src", "crates/pengvin-gui/src", "crates"] {
            let mut more = Vec::new();
            files(&root.join(dir), "rs", &mut more);
            more.retain(|path| !rust.contains(path));
            rust.extend(more);
        }
        for path in &rust {
            let text = std::fs::read_to_string(path).unwrap();
            let code = code(&text);
            let mut found = settings_text(&text, &code);
            found.extend(calls(&code, "en").map(|at| (at, quoted(&text[at..]))));
            found.sort_by_key(|(at, _)| *at);
            for (_, text) in found {
                add(text, path);
            }
        }
        let path = root.join("apps/pengvin-installer/setup.sh");
        let setup = std::fs::read_to_string(&path).unwrap();
        for mark in ["fail ", "report warning ", "report packages ", "report rust-ready "] {
            for (at, _) in setup.match_indices(mark) {
                let rest = &setup[at + mark.len()..];
                assert!(!rest.starts_with('"'), "setup.sh: {mark}{}: write the message in single quotes, a value after it", &rest[..rest.find('\n').unwrap_or(rest.len())]);
                if let Some(rest) = rest.strip_prefix('\'') {
                    add(rest[..rest.find('\'').unwrap()].to_owned(), &path);
                }
            }
        }
        found
    }

    fn quote(text: &str) -> String {
        format!("\"{}\"", text.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n").replace('\t', "\\t"))
    }

    /// The template as the sources have it.
    fn template() -> String {
        let mut pot = String::from(concat!(
            "# Translations of PengVIn's launcher and installer.\n",
            "#\n",
            "# To add a language, copy this file to <code>.po in this folder, with the language's code as the desktop\n",
            "# names it (es, fr, de, zh_CN), and fill in each msgstr. The launcher and the installer offer every .po file\n",
            "# here in their language menus, by the name you give \"English\" under the \"language name\" context. A message\n",
            "# left empty shows in English. Keep each {placeholder} as it is: a value goes in its place.\n",
            "#\n",
            "# When the English changes, bring a translation up to date with Poedit's \"Update from POT file\" or\n",
            "# msgmerge --update <code>.po pengvin.pot. A message no longer used is ignored.\n",
            "#\n",
            "# The sources make this file: cargo test -p pengvin-gui -- --ignored update_template\n",
            "msgid \"\"\n",
            "msgstr \"\"\n",
            "\"Project-Id-Version: pengvin\\n\"\n",
            "\"MIME-Version: 1.0\\n\"\n",
            "\"Content-Type: text/plain; charset=UTF-8\\n\"\n",
            "\"Content-Transfer-Encoding: 8bit\\n\"\n",
            "\n",
            "#. The language's own name, as the language menus show it: \"Español\", \"Português (Brasil)\".\n",
            "msgctxt \"language name\"\n",
            "msgid \"English\"\n",
            "msgstr \"\"\n",
        ));
        for (text, file) in messages() {
            pot += &format!("\n#: {file}\nmsgid {}\nmsgstr \"\"\n", quote(&text));
        }
        pot
    }

    /// Writes the template from the sources, after text in a window changed.
    #[test]
    #[ignore = "writes translations/pengvin.pot"]
    fn update_template() {
        std::fs::write(template_path(), template()).unwrap();
    }
}
