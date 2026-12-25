use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const THREADS: usize = 12;
pub const FRAMES: usize = 48;
pub const OTHER_FRAMES: usize = 16;
const SIGNED: usize = 6;
const LABEL: usize = 200;
const MOD_NAME: usize = 80;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    PengvinCrash,
    TitleException,
    Panic,
    ModFailure,
    ShutdownFailure,
    CpuHang,
    GpuHang,
    OutOfMemory,
    #[default]
    Requested,
    Interrupted,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    #[default]
    Unknown,
    Startup,
    Running,
    Shutdown,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    #[default]
    None,
    Signal,
    TitleException,
    Panic,
    TitleWatchdog,
    Supervisor,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Operation {
    #[default]
    None,
    Read,
    Write,
    Execute,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Target {
    #[default]
    None,
    Null,
    Unmapped,
    Module,
    Stack,
    Heap,
    Anonymous,
    Shared,
    Kernel,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
    Pengvin,
    Title,
    Mod,
    Driver,
    Library,
    Generated,
    #[default]
    Unknown,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Crash {
    pub kind: Kind,
    pub signature: String,
    pub stage: Stage,
    pub source: Source,
    pub exception: Option<Exception>,
    pub subsystem: String,
    pub build_id: String,
    pub threads: Vec<Thread>,
    pub modules: Vec<Module>,
    pub memory: Option<Memory>,
    pub related: Vec<String>,
    pub mod_faults: u32,
    pub capture: Capture,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Exception {
    pub name: String,
    pub code: u32,
    pub detail: i32,
    pub operation: Operation,
    pub target: Target,
    pub target_module: String,
    pub place: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Thread {
    pub name: String,
    pub crashed: bool,
    pub state: String,
    pub frames: Vec<Frame>,
    pub end: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Frame {
    pub module: String,
    pub origin: Origin,
    pub offset: u64,
    pub function: String,
    pub function_offset: u32,
    pub line: String,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Module {
    pub name: String,
    pub origin: Origin,
    pub build_id: String,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Memory {
    pub resident_mib: u32,
    pub anonymous_mib: u32,
    pub shared_mib: u32,
    pub swap_mib: u32,
    pub pressure_centi: u32,
    pub oom_kills: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Capture {
    pub live: bool,
    pub threads: u16,
    pub answered: u16,
    pub walked: u16,
    pub minidump: bool,
    pub millis: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Evidence {
    pub source: Source,
    pub stage: Stage,
    pub origin: Origin,
    pub gpu_wait: bool,
    pub gpu: bool,
    pub oom: bool,
    pub requested: bool,
    pub code: Option<i32>,
    pub signal: Option<i32>,
}

pub fn classify(evidence: &Evidence) -> Kind {
    const ASKED: [i32; 3] = [1, 2, 15];
    if evidence.gpu {
        return Kind::GpuHang;
    }
    match evidence.source {
        Source::TitleWatchdog | Source::Supervisor if evidence.gpu_wait => Kind::GpuHang,
        Source::TitleWatchdog => Kind::CpuHang,
        Source::Supervisor | Source::None if evidence.oom => Kind::OutOfMemory,
        Source::Supervisor if evidence.stage == Stage::Shutdown => Kind::ShutdownFailure,
        Source::Supervisor => Kind::CpuHang,
        Source::Signal | Source::TitleException | Source::Panic
            if evidence.stage == Stage::Shutdown =>
        {
            Kind::ShutdownFailure
        }
        Source::Signal | Source::TitleException | Source::Panic
            if evidence.origin == Origin::Mod =>
        {
            Kind::ModFailure
        }
        Source::Panic => Kind::Panic,
        Source::TitleException => Kind::TitleException,
        Source::Signal if evidence.origin == Origin::Title => Kind::TitleException,
        Source::Signal => Kind::PengvinCrash,
        Source::None if evidence.requested || evidence.code == Some(0) => Kind::Requested,
        Source::None
            if evidence
                .signal
                .is_some_and(|signal| ASKED.contains(&signal)) =>
        {
            Kind::Requested
        }
        Source::None if evidence.stage == Stage::Shutdown && evidence.code.is_some() => {
            Kind::ShutdownFailure
        }
        Source::None => Kind::Interrupted,
    }
}

pub fn signal_name(signal: i32) -> &'static str {
    match signal {
        4 => "SIGILL",
        5 => "SIGTRAP",
        6 => "SIGABRT",
        7 => "SIGBUS",
        8 => "SIGFPE",
        9 => "SIGKILL",
        11 => "SIGSEGV",
        15 => "SIGTERM",
        _ => "signal",
    }
}

pub fn status_name(code: u32) -> &'static str {
    match code {
        0x8000_0003 => "EXCEPTION_BREAKPOINT",
        0xc000_0005 => "EXCEPTION_ACCESS_VIOLATION",
        0xc000_0006 => "EXCEPTION_IN_PAGE_ERROR",
        0xc000_001d => "EXCEPTION_ILLEGAL_INSTRUCTION",
        0xc000_0094 => "EXCEPTION_INT_DIVIDE_BY_ZERO",
        0xc000_0096 => "EXCEPTION_PRIV_INSTRUCTION",
        0xc000_00fd => "EXCEPTION_STACK_OVERFLOW",
        0xc000_0374 => "STATUS_HEAP_CORRUPTION",
        0xc000_0409 => "STATUS_STACK_BUFFER_OVERRUN",
        0xe06d_7363 => "C++ exception",
        _ => "exception",
    }
}

fn plain(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || b"_./+-".contains(&byte)
}

pub fn label(text: &str) -> String {
    let fits = !text.is_empty()
        && text.len() <= LABEL
        && text.bytes().all(|byte| (b' '..=b'~').contains(&byte));
    if fits { text.to_owned() } else { String::new() }
}

pub fn function(name: &str) -> String {
    let whole = label(name);
    if !whole.is_empty() || name.is_empty() {
        return whole;
    }
    let short = generic(name);
    let cut = short
        .char_indices()
        .nth(LABEL)
        .map_or(short.len(), |(at, _)| at);
    label(&short[..cut])
}

pub fn reason(text: &str) -> String {
    let mut out = String::new();
    for word in text.split_whitespace() {
        let word = word.rsplit('/').next().unwrap_or_default();
        let word: String = word.chars().filter(|c| c.is_ascii_graphic()).collect();
        if word.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&word);
    }
    out.truncate(LABEL);
    out
}

pub fn mod_name(text: &str) -> String {
    let mut out = String::new();
    for c in text.trim().chars().filter(|c| !c.is_control()) {
        if out.len() + c.len_utf8() > MOD_NAME {
            break;
        }
        out.push(c);
    }
    out
}

pub fn file_name(path: &str) -> String {
    let name = path.rsplit('/').next().unwrap_or(path);
    let fits = !name.is_empty() && name.len() <= 80 && name.bytes().all(plain);
    if fits { name.to_owned() } else { String::new() }
}

fn past<'a>(path: &'a str, marker: &str, skipped: usize) -> Option<&'a str> {
    let mut rest = path.split_once(marker)?.1;
    for _ in 0..skipped {
        rest = rest.split_once('/')?.1;
    }
    Some(rest)
}

pub fn source_line(place: &str) -> String {
    let (path, line) = match place.rsplit_once(':') {
        Some((path, line))
            if !line.is_empty() && line.bytes().all(|byte| byte.is_ascii_digit()) =>
        {
            (path, line)
        }
        _ => (place, ""),
    };
    let ours = |path: &str| {
        let inside = path
            .split_once("crates/")
            .or_else(|| path.split_once("apps/"))
            .map_or(path, |(_, rest)| rest);
        let member = inside.split('/').next().unwrap_or_default();
        (member.starts_with("pengvin") || member == "rico").then(|| inside.to_owned())
    };
    let path = if let Some(rest) = past(path, "/rustc/", 1) {
        Some(format!("rust/{rest}"))
    } else if let Some(rest) = past(path, "/registry/src/", 1) {
        Some(rest.to_owned())
    } else if let Some(rest) = past(path, "/git/checkouts/", 0) {
        Some(rest.to_owned())
    } else {
        ours(path)
    };
    let Some(path) = path.filter(|path| {
        path.len() <= 160
            && path.bytes().all(plain)
            && !path.starts_with('/')
            && !path.split('/').any(|part| part == "..")
    }) else {
        return String::new();
    };
    if line.is_empty() {
        path
    } else {
        format!("{path}:{line}")
    }
}

pub fn generic(function: &str) -> String {
    let mut out = String::with_capacity(function.len());
    let mut dropped = 0usize;
    let mut before = '\0';
    for c in function.chars() {
        match c {
            '<' if dropped > 0 || before.is_alphanumeric() || before == '_' || before == ':' => {
                if dropped == 0 && out.ends_with("::") {
                    out.truncate(out.len() - 2);
                }
                dropped += 1;
            }
            '>' if dropped > 0 && before != '-' => dropped -= 1,
            _ if dropped > 0 => {}
            c if c.is_ascii_digit() && out.ends_with("closure#") => {}
            c => out.push(c),
        }
        before = c;
    }
    out
}

pub fn noise(function: &str) -> bool {
    const PREFIXES: [&str; 22] = [
        "core::panicking",
        "std::panicking",
        "std::panic::",
        "std::sys::backtrace",
        "std::rt::",
        "std::process::abort",
        "core::result::unwrap_failed",
        "core::option::expect_failed",
        "core::option::unwrap_failed",
        "core::ops::function",
        "alloc::boxed::",
        "rust_begin_unwind",
        "rust_panic",
        "__rust",
        "__GI_",
        "__pthread_kill",
        "pthread_kill",
        "__restore_rt",
        "pengvin_linux::crash",
        "pengvin_linux::fault",
        "pengvin_loader::crash",
        "pengvin_loader::seh::report",
    ];
    const NAMES: [&str; 5] = ["abort", "raise", "gsignal", "syscall", "__assert_fail"];
    let function = function.trim_start_matches('<');
    PREFIXES.iter().any(|prefix| function.starts_with(prefix)) || NAMES.contains(&function)
}

fn signed(kind: Kind, frame: &Frame) -> String {
    match (frame.function.is_empty(), frame.origin) {
        (true, Origin::Mod) if kind != Kind::ModFailure => "mod".to_owned(),
        (false, _) => format!("{}!{}", frame.module, generic(&frame.function)),
        (true, Origin::Title) => format!(
            "{}+{:x}",
            frame.module,
            frame.offset.wrapping_sub(u64::from(frame.function_offset))
        ),
        (true, _) => frame.module.clone(),
    }
}

pub fn significant(frames: &[Frame]) -> impl Iterator<Item = &Frame> {
    frames.iter().filter(|frame| !noise(&frame.function))
}

pub fn culprit(frames: &[Frame]) -> Option<&Frame> {
    significant(frames)
        .find(|frame| frame.origin != Origin::Unknown)
        .or_else(|| significant(frames).next())
        .or(frames.first())
}

pub fn subsystem(frames: &[Frame]) -> String {
    let Some(frame) = culprit(frames) else {
        return String::new();
    };
    let krate = frame
        .function
        .trim_start_matches('<')
        .split("::")
        .next()
        .unwrap_or_default();
    match frame.origin {
        Origin::Pengvin if krate.starts_with("pengvin") || krate == "rico" => krate.to_owned(),
        Origin::Pengvin => "pengvin".to_owned(),
        Origin::Title => "title".to_owned(),
        Origin::Mod => "mod".to_owned(),
        Origin::Driver => "driver".to_owned(),
        Origin::Library | Origin::Generated | Origin::Unknown => frame.module.clone(),
    }
}

pub fn signature(kind: Kind, exception: &str, frames: &[Frame]) -> String {
    let mut text = format!("{kind:?}|{exception}");
    for frame in significant(frames).take(SIGNED) {
        text.push('|');
        text.push_str(&signed(kind, frame));
    }
    if let (Kind::ModFailure, [site]) = (kind, frames)
        && site.origin == Origin::Mod
        && site.function.is_empty()
    {
        text.push_str(&format!("+{:x}", site.offset));
    }
    let hash = text.bytes().fold(0xcbf2_9ce4_8422_2325u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    format!("{hash:016x}")
}
