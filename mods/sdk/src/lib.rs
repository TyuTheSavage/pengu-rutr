//! The pengvin-mod tool: C++ projects that build into native mods the mod host starts
//! (`pengvin_mod_entry`, ABI v1, see `crates/pengvin-mod`).
//!
//! A project is a folder named after the mod, with no manifest:
//! - `src/`: every `.cpp`, `.cc` and `.cxx` file under it is compiled; `src/` and
//!   `src/original/` are include folders.
//! - `reference/`: files `port` keeps for reading only.
//! - `build/<name>.so`: the library. `build/include/` holds the headers it was built with.
//!
//! The host loads `<name>.so` placed loose in the mods folder as the mod `<name>`, with
//! `<name>.ini` beside it, its log in `.pengvin/logs/<name>.log` and `.pengvin/data/<name>/` as
//! its data folder, so the folder name is the mod's name.

use std::ffi::OsString;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail, ensure};
use object::elf;
use object::read::elf::ElfFile64;
use object::{Architecture, LittleEndian, Object, ObjectKind, ObjectSymbol};

/// The C view of the mod ABI, checked against the Rust types in `crates/pengvin-mod`.
pub const HEADER: &str = include_str!("../../../crates/pengvin-mod/include/pengvin_mod.h");
/// The C++ helpers and the `PENGVIN_SCRIPT` / `PENGVIN_TICK` entry points.
pub const HELPERS: &str = include_str!("../include/pengvin_mod.hpp");

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Kind {
    /// A loop on the script thread that yields with `pengvin::wait` (`PENGVIN_SCRIPT`).
    Script,
    /// A function called on the script thread every given number of milliseconds
    /// (`PENGVIN_TICK`).
    Tick,
}

impl Kind {
    fn template(self) -> &'static str {
        match self {
            Kind::Script => include_str!("../templates/script.cpp"),
            Kind::Tick => include_str!("../templates/tick.cpp"),
        }
    }
}

/// A line of C or C++ source that needs porting by hand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hint {
    /// Relative to the scanned folder.
    pub file: PathBuf,
    /// 1-based.
    pub line: usize,
    pub word: String,
    pub hint: &'static str,
}

impl fmt::Display for Hint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (file, line, word, hint) = (self.file.display(), self.line, &self.word, self.hint);
        write!(f, "{file}:{line}  {word}  {hint}")
    }
}

/// Words that mark Windows or Script Hook code, a trailing `*` matching any word they begin.
const RULES: &[(&[&str], &str)] = &[
    (
        &["DllMain", "DLL_PROCESS_ATTACH", "DLL_PROCESS_DETACH"],
        "The host calls pengvin_mod_entry instead: start from PENGVIN_SCRIPT or PENGVIN_TICK. \
         A mod is never unloaded.",
    ),
    (
        &[
            "scriptRegister",
            "scriptRegisterAdditionalThread",
            "scriptUnregister",
        ],
        "PENGVIN_SCRIPT starts the entry as a script on the script thread.",
    ),
    (
        &["WAIT", "Sleep"],
        "In a script, yield with pengvin::wait(ms).",
    ),
    (
        &["CreateThread", "_beginthreadex", "TerminateThread"],
        "Call the title only from a script or the tick function; other threads may log, \
         play audio and send events.",
    ),
    (
        &["nativeInit", "nativePush64", "nativeCall", "nativeExists"],
        "Look natives up with pengvin::native(\"NAMESPACE::NAME\") and call them with \
         pengvin::invoke from a script or the tick function.",
    ),
    (
        &[
            "drawRect",
            "drawText",
            "drawSprite",
            "createTexture",
            "showNotification",
        ],
        "Draw with pengvin::rect and pengvin::text on every frame and toast with \
         pengvin::notify; images go through an overlay callback of your own pengvin_mod_entry.",
    ),
    (
        &[
            "GetAsyncKeyState",
            "GetKeyState",
            "XInputGetState",
            "keyboardHandlerRegister",
            "keyboardHandlerUnregister",
            "getPadState",
            "SetWindowLongPtr*",
            "SetWindowsHookEx*",
        ],
        "Poll keys and pads with pengvin::host->input (is_key_down, pad_state), or register \
         actions or on_key in your own pengvin_mod_entry.",
    ),
    (
        &["Direct3D*", "D3D*", "IDXGISwapChain", "ImGui"],
        "The title's swap chain is out of reach: draw with pengvin::rect and pengvin::text or \
         an overlay callback.",
    ),
    (
        &[
            "LoadLibrary*",
            "GetProcAddress",
            "GetModuleHandle*",
            "VirtualProtect",
            "VirtualAlloc",
            "ReadProcessMemory",
            "WriteProcessMemory",
            "__try",
            "__except",
            "__asm",
        ],
        "Review by hand: stage patches and hooks through host->hooks in your own \
         pengvin_mod_entry, read and write title memory with pengvin::host->memory.",
    ),
    (
        &[
            "GetPrivateProfile*",
            "WritePrivateProfile*",
            "SHGetFolderPath*",
            "SHGetKnownFolderPath",
        ],
        "Read settings from pengvin::ini_path, the ini beside the library, and keep files \
         under pengvin::host->data_dir.",
    ),
    (
        &["__declspec", "__stdcall", "__cdecl", "__fastcall"],
        "Linux has one calling convention: drop it. Call a title function through \
         pengvin::host->memory.call_win64.",
    ),
];

const CPP: &[&str] = &["cpp", "cc", "cxx"];
const SOURCE: &[&str] = &[
    "cpp", "cc", "cxx", "c", "h", "hpp", "hxx", "inl", "ipp", "inc",
];
/// Build output and tooling folders a port never copies.
const SKIP: &[&str] = &[
    "build",
    "out",
    "bin",
    "obj",
    "debug",
    "release",
    "x64",
    "node_modules",
    "target",
    "cmakefiles",
];
/// Windows-only translation units `port` keeps under `reference/`.
const WINDOWS_ONLY: &[&str] = &["dllmain", "pch", "stdafx"];

fn extension_in(path: &Path, list: &[&str]) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| list.contains(&e.to_ascii_lowercase().as_str()))
}

/// The mod's name: the project folder's name, which becomes the library's file stem.
pub fn project_name(project: &Path) -> Result<&str> {
    let name = project
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default();
    let mut chars = name.chars();
    ensure!(
        name.len() <= 48
            && chars.next().is_some_and(|c| c.is_ascii_alphabetic())
            && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'),
        "name the project folder like MyMod: 1 to 48 ASCII letters, digits, _ or -, \
         starting with a letter"
    );
    Ok(name)
}

fn identifier(word: &str) -> bool {
    let mut chars = word.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Creates `project` (which must not exist) with `src/`, and removes it again if `fill` fails.
fn create(project: &Path, fill: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
    fs::create_dir(project).with_context(|| format!("creating {}", project.display()))?;
    let filled = fs::create_dir(project.join("src"))
        .map_err(anyhow::Error::from)
        .and_then(|()| fill(project))
        .and_then(|()| Ok(fs::write(project.join(".gitignore"), "/build/\n")?));
    if filled.is_err() {
        let _ = fs::remove_dir_all(project);
    }
    filled
}

/// A new project from the template of `kind`.
pub fn new(project: &Path, kind: Kind) -> Result<()> {
    let main = kind.template().replace("@NAME@", project_name(project)?);
    create(project, |dir| {
        Ok(fs::write(dir.join("src/main.cpp"), main)?)
    })
}

/// C and C++ files under `folder`, relative to it and sorted. Hidden entries, symbolic links
/// and build output folders are left out.
fn source_files(folder: &Path) -> Result<Vec<PathBuf>> {
    fn walk(root: &Path, rel: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
        let mut entries = fs::read_dir(root.join(rel))?.collect::<Result<Vec<_>, _>>()?;
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let name = entry.file_name();
            let kind = entry.file_type()?;
            let path = rel.join(&name);
            if name.to_string_lossy().starts_with('.') || kind.is_symlink() {
                continue;
            }
            if kind.is_dir() {
                let lower = name.to_string_lossy().to_ascii_lowercase();
                if !SKIP.contains(&lower.as_str()) {
                    walk(root, &path, out)?;
                }
            } else if kind.is_file() && extension_in(&path, SOURCE) {
                out.push(path);
            }
        }
        Ok(())
    }
    ensure!(
        folder.is_dir(),
        "{} is not a source folder",
        folder.display()
    );
    let mut files = Vec::new();
    walk(folder, Path::new(""), &mut files)?;
    Ok(files)
}

fn scan(folder: &Path, rel: &Path, hints: &mut Vec<Hint>) -> Result<()> {
    let text = fs::read(folder.join(rel))?;
    for (index, line) in String::from_utf8_lossy(&text).lines().enumerate() {
        let mut seen = Vec::new();
        let words = line.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'));
        for word in words {
            if word.is_empty() || seen.contains(&word) {
                continue;
            }
            let rule = RULES.iter().find(|(patterns, _)| {
                patterns.iter().any(|p| match p.strip_suffix('*') {
                    Some(prefix) => word.starts_with(prefix),
                    None => word == *p,
                })
            });
            if let Some((_, hint)) = rule {
                seen.push(word);
                hints.push(Hint {
                    file: rel.to_path_buf(),
                    line: index + 1,
                    word: word.to_owned(),
                    hint,
                });
            }
        }
    }
    Ok(())
}

/// The lines of the C and C++ sources under `folder` that need porting by hand. A text scan:
/// matches in comments count too.
pub fn audit(folder: &Path) -> Result<Vec<Hint>> {
    let files = source_files(folder)?;
    ensure!(
        !files.is_empty(),
        "no C or C++ sources under {}",
        folder.display()
    );
    let mut hints = Vec::new();
    for rel in &files {
        scan(folder, rel, &mut hints)?;
    }
    Ok(hints)
}

/// What `port` did.
#[derive(Debug)]
pub struct Port {
    /// Files copied to `src/original/`, relative to the original folder.
    pub copied: Vec<PathBuf>,
    /// Files copied to `reference/` only.
    pub reference: Vec<PathBuf>,
    pub hints: Vec<Hint>,
}

/// A new project from an existing C++ mod: its sources are copied to `src/original/` (the
/// original is only read), Windows-only entry files to `reference/`, and `src/main.cpp`
/// starts `entry` as a script, or calls it every `interval` milliseconds as a tick.
/// `PORTING.txt` lists what to review.
pub fn port(
    original: &Path,
    project: &Path,
    kind: Kind,
    entry: Option<&str>,
    interval: Option<u32>,
) -> Result<Port> {
    project_name(project)?;
    ensure!(
        kind == Kind::Tick || interval.is_none(),
        "--interval goes with --kind tick"
    );
    let interval = interval.unwrap_or(0);
    ensure!(interval <= 60_000, "the interval is 0 to 60000 ms");
    let entry = entry.unwrap_or(match kind {
        Kind::Script => "ScriptMain",
        Kind::Tick => "OnTick",
    });
    ensure!(
        identifier(entry),
        "--entry names a global C++ function, like ScriptMain"
    );
    let original = original
        .canonicalize()
        .with_context(|| format!("reading {}", original.display()))?;
    let parent = match project.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.canonicalize()?,
        _ => std::env::current_dir()?,
    };
    let target = parent.join(project.file_name().context("a project folder")?);
    ensure!(
        !target.starts_with(&original) && !original.starts_with(&target),
        "create the project outside the original source folder"
    );
    let files = source_files(&original)?;
    let windows_only = |rel: &Path| {
        extension_in(rel, &["cpp", "cc", "cxx", "c"])
            && rel.file_stem().is_some_and(|s| {
                WINDOWS_ONLY.contains(&s.to_string_lossy().to_lowercase().as_str())
            })
    };
    let (reference, copied): (Vec<PathBuf>, Vec<PathBuf>) =
        files.into_iter().partition(|rel| windows_only(rel));
    ensure!(
        copied.iter().any(|rel| extension_in(rel, CPP)),
        "no portable .cpp, .cc or .cxx files under {}: start with `new` and add your code",
        original.display()
    );
    let mut hints = Vec::new();
    for rel in reference.iter().chain(&copied) {
        scan(&original, rel, &mut hints)?;
    }
    hints.sort_by(|a, b| (&a.file, a.line).cmp(&(&b.file, b.line)));

    let main = match kind {
        Kind::Script => format!(
            "// SPDX-License-Identifier: MIT-0\n\
             // Starts the original's loop as a script. It must call pengvin::wait once per\n\
             // iteration, where it called WAIT.\n\
             #include <pengvin_mod.hpp>\n\nvoid {entry}();\n\nPENGVIN_SCRIPT({entry})\n"
        ),
        Kind::Tick => format!(
            "// SPDX-License-Identifier: MIT-0\n\
             // Calls the original's {entry} on the script thread every {interval} ms \
             (0: every frame).\n\
             #include <pengvin_mod.hpp>\n\nvoid {entry}();\n\n\
             static uint32_t pengvin_port_tick() {{\n    {entry}();\n    return {interval};\n}}\n\n\
             PENGVIN_TICK(pengvin_port_tick)\n"
        ),
    };
    let mut report = format!(
        "Port of {}\n\n\
         src/original/ holds copies of its sources. Every .cpp, .cc and .cxx file under src/ is\n\
         compiled: move what should not be built (Windows UI, tools, tests) to reference/.\n\
         src/main.cpp starts void {entry}(); keep it a global function the original defines.\n\
         Build with: pengvin-mod build {}\n\n",
        original.display(),
        project.display(),
    );
    for rel in &reference {
        report += &format!("{}  kept in reference/, not compiled\n", rel.display());
    }
    for rel in copied.iter().filter(|rel| extension_in(rel, &["c"])) {
        report += &format!(
            "{}  C source, not compiled: rename it to .cpp to build it\n",
            rel.display()
        );
    }
    report += "\nLines to review (a text scan: matches in comments count too):\n";
    for hint in &hints {
        report += &format!("{hint}\n");
    }

    create(project, |dir| {
        for (folder, files) in [("src/original", &copied), ("reference", &reference)] {
            for rel in files {
                let to = dir.join(folder).join(rel);
                fs::create_dir_all(to.parent().context("a parent folder")?)?;
                fs::copy(original.join(rel), &to)?;
            }
        }
        fs::write(dir.join("src/main.cpp"), main)?;
        Ok(fs::write(dir.join("PORTING.txt"), report)?)
    })?;
    Ok(Port {
        copied,
        reference,
        hints,
    })
}

fn is_clang(cxx: &str) -> Result<bool> {
    let out = Command::new(cxx)
        .args(["-dM", "-E", "-x", "c++", "/dev/null"])
        .output()
        .with_context(|| format!("running {cxx}"))?;
    ensure!(out.status.success(), "{cxx} is not a working C++ compiler");
    Ok(String::from_utf8_lossy(&out.stdout).contains("__clang__"))
}

/// Compiles the project with `cxx` (GCC or Clang) into `build/<name>.so` and checks it. On
/// failure the error holds the compiler's messages.
/// `flags` go to the compiler after the sources, so they may name libraries.
pub fn build(project: &Path, cxx: &str, flags: &[OsString]) -> Result<Built> {
    // `.` and `..` hold no name until they are resolved.
    let project = match project.file_name() {
        Some(_) => project.to_path_buf(),
        None => project
            .canonicalize()
            .with_context(|| format!("opening {}", project.display()))?,
    };
    let name = project_name(&project)?;
    let src = project.join("src");
    let sources = source_files(&src)?
        .into_iter()
        .filter(|rel| extension_in(rel, CPP))
        .map(|rel| src.join(rel))
        .collect::<Vec<_>>();
    ensure!(
        !sources.is_empty(),
        "no .cpp, .cc or .cxx files under {}",
        src.display()
    );
    let out = project.join("build");
    ensure!(!out.is_symlink(), "build/ must be a folder of the project");
    let include = out.join("include");
    fs::create_dir_all(&include)?;
    fs::write(include.join("pengvin_mod.h"), HEADER)?;
    fs::write(include.join("pengvin_mod.hpp"), HELPERS)?;

    let library = out.join(format!("{name}.so"));
    let partial = out.join(format!(".{name}.so.partial"));
    let mut cc = Command::new(cxx);
    // Hidden by default: only the entry point is exported, and no symbol of one mod binds to
    // another's. A GNU unique symbol would share a variable between mods; Clang emits none.
    cc.args(["-std=c++17", "-O2", "-fPIC", "-shared"])
        .args(["-fvisibility=hidden", "-fvisibility-inlines-hidden"]);
    if !is_clang(cxx)? {
        cc.arg("-fno-gnu-unique");
    }
    // Every symbol resolves when linking, as the host's RTLD_NOW will need.
    cc.args(["-Wl,-z,defs", "-Wl,-z,now", "-Wl,-z,relro"])
        .arg("-I")
        .arg(&include)
        .arg("-I")
        .arg(&src)
        .arg("-I")
        .arg(src.join("original"))
        .args(&sources)
        .args(flags)
        .arg("-o")
        .arg(&partial);
    let out = cc.output().with_context(|| format!("running {cxx}"))?;
    let diagnostics = String::from_utf8_lossy(&out.stderr).into_owned();
    ensure!(
        out.status.success(),
        "{cxx} could not build {name}:\n{diagnostics}"
    );
    if let Err(refusal) = check(&partial) {
        let _ = fs::remove_file(&partial);
        bail!("{name}: {refusal}");
    }
    fs::rename(&partial, &library)?;
    Ok(Built {
        library,
        diagnostics,
    })
}

/// A library `build` wrote.
#[derive(Debug)]
pub struct Built {
    pub library: PathBuf,
    /// The compiler's warnings.
    pub diagnostics: String,
}

/// The entry point a library offers the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Api {
    /// `pengvin_mod_entry`, ABI v1. The host prefers it when a legacy entry is exported too.
    Native,
    /// `pengvin_mod_v2`, `pengvin_mod_v1` or `villain_wear_addon_v1` alone, started through the
    /// host's compatibility shim.
    Legacy(&'static str),
}

/// Why the host would not start a library, or should not.
#[derive(Debug, PartialEq, Eq)]
pub enum Refusal {
    Unreadable(String),
    /// Not an x86-64 ELF64 shared object.
    NotSharedObject,
    /// Exports no entry point the host knows.
    NoEntry,
    /// Exports only `pengvin_mod_load_v1`, an entry the host no longer starts.
    OldEntry(&'static str),
    /// The entry point is exported but is not a function.
    EntryNotFunction(&'static str),
    /// GNU unique symbols, which the loader shares between libraries: two mods would share
    /// these variables, and the library could never be unloaded.
    UniqueSymbols(Vec<String>),
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::Unreadable(why) => write!(f, "cannot read it: {why}"),
            Refusal::NotSharedObject => write!(f, "not a Linux x86-64 shared library"),
            Refusal::NoEntry => write!(
                f,
                "does not export pengvin_mod_entry: use PENGVIN_SCRIPT or PENGVIN_TICK, or \
                 define it with PENGVIN_MOD_EXPORT"
            ),
            Refusal::OldEntry(name) => write!(
                f,
                "exports only {name}, which the host no longer starts: rebuild it with \
                 PENGVIN_SCRIPT or PENGVIN_TICK"
            ),
            Refusal::EntryNotFunction(name) => write!(f, "{name} is exported but not a function"),
            Refusal::UniqueSymbols(names) => write!(
                f,
                "has GNU unique symbols, which mods would share: {}. Build with \
                 -fno-gnu-unique or hidden visibility",
                names.join(", ")
            ),
        }
    }
}

impl std::error::Error for Refusal {}

/// Which entry point the host would call in the library at `path`, read without loading it.
pub fn check(path: &Path) -> Result<Api, Refusal> {
    let data = fs::read(path).map_err(|e| Refusal::Unreadable(e.to_string()))?;
    let file =
        ElfFile64::<LittleEndian>::parse(&*data).map_err(|_not_elf| Refusal::NotSharedObject)?;
    if file.architecture() != Architecture::X86_64 || file.kind() != ObjectKind::Dynamic {
        return Err(Refusal::NotSharedObject);
    }
    // What dlsym finds: .dynsym, which holds no hidden symbol.
    let exported = |name: &str| {
        file.dynamic_symbols()
            .find(|s| !s.is_undefined() && s.name() == Ok(name))
    };
    let api = [
        ("pengvin_mod_entry", Api::Native),
        ("pengvin_mod_v2", Api::Legacy("pengvin_mod_v2")),
        ("pengvin_mod_v1", Api::Legacy("pengvin_mod_v1")),
        (
            "villain_wear_addon_v1",
            Api::Legacy("villain_wear_addon_v1"),
        ),
    ]
    .into_iter()
    .find_map(|(name, api)| exported(name).map(|symbol| (name, api, symbol)));
    let Some((name, api, symbol)) = api else {
        let old = Some("pengvin_mod_load_v1").filter(|name| exported(name).is_some());
        return Err(old.map_or(Refusal::NoEntry, Refusal::OldEntry));
    };
    if symbol.elf_symbol().st_type() != elf::STT_FUNC {
        return Err(Refusal::EntryNotFunction(name));
    }
    let unique = file
        .dynamic_symbols()
        .filter(|s| !s.is_undefined() && s.elf_symbol().st_bind() == elf::STB_GNU_UNIQUE)
        .map(|s| s.name().unwrap_or("?").to_owned())
        .collect::<Vec<_>>();
    if !unique.is_empty() {
        return Err(Refusal::UniqueSymbols(unique));
    }
    Ok(api)
}
