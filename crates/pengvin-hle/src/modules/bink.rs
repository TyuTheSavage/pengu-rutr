//! Skipping the title's Bink movies (`title.skip_bink`): finish one-shot movies and advance loops without decoding.
//! Wrappers take the movie first and at most three integer or pointer arguments, so all four argument registers pass on unchanged.
//! Wraps imports bound by the loader, not exports looked up with `GetProcAddress`.

use std::collections::HashMap;
use std::ffi::{CStr, c_char};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::OnceLock;
use pengvin_probe::Mutex;

use pengvin_loader::{ImportResolver, Provenance, Resolution};
use pengvin_pe::ImportSymbol;

mod planes;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum SkipBink {
    Off,
    #[default]
    Intro,
    NotLooping,
    All,
}

pengvin_core::choices!(SkipBink {
    SkipBink::Off => "Play All Videos",
    SkipBink::Intro => "Skip Intro",
    SkipBink::NotLooping => "Skip Non-Looping Videos",
    SkipBink::All => "Skip All Videos",
});

fn asked_mode() -> SkipBink {
    crate::settings::settings().skip_bink
}

#[repr(C)]
struct Movie {
    width: u32,
    height: u32,
    frames: u32,
    frame_num: u32,
    last_frame_num: u32,
    frame_rate: u32,
    frame_rate_div: u32,
    read_error: u32,
    open_flags: u32,
}
const _: () = assert!(std::mem::offset_of!(Movie, open_flags) == 0x20);

const WILL_LOOP: u32 = 0x80;
const BINK_FROM_MEMORY: u32 = 0x0400_0000;

const INTRO: (u32, u32, u32) = (3840, 2160, 450);
const TENEBRAE_LUX_OPENING: (u32, u32, u32) = (2560, 1440, 2177);

/// Directories under `*/movies/<dir>/` that carry phone screens, cutscene screens, mission/CCTV
/// screens, arcade minigames, or HUD effects and must keep playing even when skipping videos.
const PROTECTED_DIRS: &[&[u8]] = &[
    b"snapmatic",
    b"text_messages",
    b"cutscene_exclusive",
    b"design_content_exclusive",
    b"cctv",
    b"misc",
    b"arcadegames",
    b"ffx",
];

/// Descriptor passed as the `name` argument to `BinkOpenWithOptions` once the title installs its
/// own OS file callbacks (`+0x442ea70`, `+0x199ef20`, `+0x1946480`).
#[repr(C)]
struct TitleOpenInfo {
    folder: *const c_char,
    index: u32,
    _pad: u32,
    full_path: *const c_char,
    movie: usize,
}
const _: () = assert!(std::mem::offset_of!(TitleOpenInfo, full_path) == 0x10);

const NAMES: [&str; 12] = [
    "BinkClose",
    "BinkWait",
    "BinkShouldSkip",
    "BinkDoFrame",
    "BinkDoFrameAsync",
    "BinkDoFrameAsyncMulti",
    "BinkDoFrameAsyncWait",
    "BinkNextFrame",
    "BinkGoto",
    "BinkOpen",
    "BinkOpenWithOptions",
    "BinkSetOSFileCallbacks",
];
const CLOSE: usize = 0;
const NEXT_FRAME: usize = 7;
const GOTO: usize = 8;
const OPEN: usize = 9;
const OPEN_WITH_OPTIONS: usize = 10;
const SET_OS_FILE_CALLBACKS: usize = 11;

type Export = extern "win64" fn(*mut Movie, usize, usize, usize) -> usize;

const WRAPPERS: [Export; 12] = [
    close,
    wait,
    should_skip,
    do_frame,
    do_frame_async,
    do_frame_async_multi,
    do_frame_async_wait,
    next_frame,
    goto,
    open,
    open_with_options,
    set_os_file_callbacks,
];

static ORIGINALS: [AtomicUsize; 12] = [const { AtomicUsize::new(0) }; 12];
static MODE: AtomicU8 = AtomicU8::new(SkipBink::Off as u8);
static HAS_OS_FILE_CALLBACKS: AtomicBool = AtomicBool::new(false);
static MOVIES: Mutex<Option<HashMap<usize, MovieState>>> = Mutex::new(None);
/// A new playthrough's opening: the movies it opens play, skipped or not, until its first story save.
static OPENING: AtomicBool = AtomicBool::new(false);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OpenSource {
    /// Opened from disk under one of `PROTECTED_DIRS`.
    Protected,
    /// Opened from an in-memory buffer (`BINK_FROM_MEMORY`): used by the startup intro, HUD/UI
    /// effects, and preloaded interactive/phone clips.
    Memory,
    /// Opened from disk outside `PROTECTED_DIRS` (TV broadcasts, set dressing, credits, stinger).
    Disk,
}

#[derive(Debug, Default, PartialEq, Eq)]
struct MovieState {
    open: Option<OpenSource>,
    path: Option<Box<str>>,
    skip: Option<bool>,
}

/// The title starts a new playthrough: its opening movies play until the first story save.
pub fn play_opening_movies() {
    if begin_opening(&OPENING, MODE.load(Ordering::Relaxed)) {
        tracing::info!("a new playthrough: its movies play until the first story save");
    }
}

/// A story save was written: movies are skipped again as asked.
pub(crate) fn story_saved() {
    if end_opening(&OPENING) {
        tracing::info!("the first story save: movies are skipped again");
    }
}

pub fn wrap(dll: &str, name: &str, address: usize) -> usize {
    static ASKED: OnceLock<SkipBink> = OnceLock::new();
    let mode = *ASKED.get_or_init(|| {
        let mode = asked_mode();
        if mode != SkipBink::Off {
            tracing::info!(?mode, "Bink movies are skipped");
        }
        mode
    });
    planes::wrap(dll, name, wrap_with(mode, dll, name, address))
}

fn wrap_with(mode: SkipBink, dll: &str, name: &str, address: usize) -> usize {
    let is_bink = dll
        .get(..4)
        .is_some_and(|start| start.eq_ignore_ascii_case("bink"));
    if mode == SkipBink::Off || !is_bink || address == 0 {
        return address;
    }
    let Some(i) = NAMES.iter().position(|&n| n == name) else {
        return address;
    };
    let first = ORIGINALS[i].compare_exchange(0, address, Ordering::AcqRel, Ordering::Acquire);
    if first.is_err_and(|bound| bound != address) {
        tracing::warn!(dll, name, "a second Bink DLL: its movies are not skipped");
        return address;
    }
    MODE.store(mode as u8, Ordering::Relaxed);
    WRAPPERS[i] as usize
}

fn forward(i: usize, movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    let address = ORIGINALS[i].load(Ordering::Acquire);
    // SAFETY: only a wrapper calls this, and a wrapper is only bound once
    // its original is stored; every wrapped export has this shape (see the
    // module comment).
    let original: Export = unsafe { std::mem::transmute::<usize, Export>(address) };
    original(movie, a, b, c)
}

fn movies() -> pengvin_probe::MutexGuard<'static, Option<HashMap<usize, MovieState>>> {
    MOVIES.lock().unwrap_or_else(|e| e.into_inner())
}

fn classify_path_bytes(path: &[u8]) -> OpenSource {
    let mut parts = path
        .split(|&b| b == b'/' || b == b'\\')
        .filter(|segment| !segment.is_empty());
    while let Some(segment) = parts.next() {
        if segment.eq_ignore_ascii_case(b"movies") {
            if let Some(category) = parts.next()
                && PROTECTED_DIRS
                    .iter()
                    .any(|dir| category.eq_ignore_ascii_case(dir))
            {
                return OpenSource::Protected;
            }
            return OpenSource::Disk;
        }
    }
    OpenSource::Disk
}

/// Classifies a Bink open call from its `name` argument and `flags`.
///
/// # Safety
/// When `flags & BINK_FROM_MEMORY == 0` and `name_or_info` is non-null:
/// - if `os_callbacks` is true, `name_or_info` must point to a valid `TitleOpenInfo` whose
///   `full_path` (when non-null) is a NUL-terminated C string;
/// - otherwise, `name_or_info` must point to a NUL-terminated C string.
unsafe fn classify_open(
    name_or_info: usize,
    flags: u32,
    os_callbacks: bool,
) -> (OpenSource, Option<Box<str>>) {
    if flags & BINK_FROM_MEMORY != 0 {
        return (OpenSource::Memory, None);
    }
    if name_or_info == 0 {
        return (OpenSource::Disk, None);
    }
    let path_ptr = if os_callbacks {
        // SAFETY: caller contract above; the title's OS file open callback reads `full_path` at +0x10.
        unsafe { (*(name_or_info as *const TitleOpenInfo)).full_path }
    } else {
        name_or_info as *const c_char
    };
    if path_ptr.is_null() {
        return (OpenSource::Disk, None);
    }
    // SAFETY: valid NUL-terminated C string per caller contract.
    let bytes = unsafe { CStr::from_ptr(path_ptr).to_bytes() };
    let path = String::from_utf8_lossy(bytes).into_owned().into_boxed_str();
    (classify_path_bytes(bytes), Some(path))
}

fn record_open_in(
    movies: &mut Option<HashMap<usize, MovieState>>,
    movie: usize,
    source: OpenSource,
    path: Option<Box<str>>,
) {
    movies.get_or_insert_with(HashMap::new).insert(
        movie,
        MovieState {
            open: Some(source),
            path,
            skip: None,
        },
    );
}

fn should_skip_movie(
    width: u32,
    height: u32,
    frames: u32,
    looping: bool,
    source: Option<OpenSource>,
    asked: Asked,
) -> bool {
    let shape = (width, height, frames);
    if asked.opening {
        return false;
    }
    if asked.mode == SkipBink::Intro as u8 {
        return !looping && shape == INTRO;
    }
    if frames == 0 {
        return false;
    }
    let asked_for = !looping || asked.mode == SkipBink::All as u8;
    if !asked_for {
        return false;
    }
    if !looping && shape == INTRO {
        return true;
    }
    if shape == TENEBRAE_LUX_OPENING || width < height {
        return false;
    }
    !matches!(source, Some(OpenSource::Protected | OpenSource::Memory))
}

impl Movie {
    // The title holds its movie lock while catching up to a requested frame
    // (+0x2ef1dc, +0x442fa20). A loop pinned to its end can never reach frame 1.
    // BinkSetWillLoop updates open_flags at runtime, even after the skip decision.
    fn skip_frame(&mut self, export: usize, arg: usize) {
        let frame = if self.open_flags & WILL_LOOP == 0 {
            self.frames
        } else {
            match export {
                NEXT_FRAME if self.frame_num >= self.frames => 1,
                NEXT_FRAME => self.frame_num + 1,
                GOTO => (arg as u32).clamp(1, self.frames),
                _ => self.frame_num.clamp(1, self.frames),
            }
        };
        self.frame_num = frame;
        self.last_frame_num = frame;
    }
}

/// Sets `opening` unless `mode` plays every movie anyway: whether it was not set before.
fn begin_opening(opening: &AtomicBool, mode: u8) -> bool {
    mode != SkipBink::Off as u8 && !opening.swap(true, Ordering::Relaxed)
}

/// Clears `opening`: whether it was set.
fn end_opening(opening: &AtomicBool) -> bool {
    opening.swap(false, Ordering::Relaxed)
}

/// What a movie's skip is decided from as it opens: the setting, and whether a new playthrough's opening plays.
#[derive(Clone, Copy)]
struct Asked {
    mode: u8,
    opening: bool,
}

impl Asked {
    fn now() -> Self {
        Self {
            mode: MODE.load(Ordering::Relaxed),
            opening: OPENING.load(Ordering::Relaxed),
        }
    }
}

/// Whether `movie` is skipped, decided once, on the first call that asks.
fn decide(
    movies: &mut Option<HashMap<usize, MovieState>>,
    movie: *mut Movie,
    asked: Asked,
) -> bool {
    let state = movies
        .get_or_insert_with(HashMap::new)
        .entry(movie as usize)
        .or_default();
    if let Some(skip) = state.skip {
        return skip;
    }
    // SAFETY: the title passes the handle the DLL opened; it points at
    // the movie structure, which starts with `Movie`.
    let m = unsafe { &*movie };
    let looping = m.open_flags & WILL_LOOP != 0;
    let skip = should_skip_movie(m.width, m.height, m.frames, looping, state.open, asked);
    tracing::info!(
        width = m.width,
        height = m.height,
        frames = m.frames,
        looping,
        opening = asked.opening,
        source = ?state.open,
        path = state.path.as_deref(),
        skip,
        "Bink movie"
    );
    state.skip = Some(skip);
    skip
}

fn skipped(movie: *mut Movie, export: usize, arg: usize) -> bool {
    if movie.is_null() {
        return false;
    }
    let mut movies = movies();
    let skip = decide(&mut movies, movie, Asked::now());
    if skip {
        // SAFETY: the open movie is valid as above. The wrappers serialize
        // frame updates under the movies lock and bypass the decoder.
        unsafe { (*movie).skip_frame(export, arg) };
    }
    skip
}

extern "win64" fn set_os_file_callbacks(
    open_cb: *mut Movie,
    close_cb: usize,
    read_cb: usize,
    seek_cb: usize,
) -> usize {
    // Bink2Scarlett.dll (+0x4a60) takes four register arguments and falls back to its built-in
    // OS file callbacks if any of the four is null.
    HAS_OS_FILE_CALLBACKS.store(
        !open_cb.is_null() && close_cb != 0 && read_cb != 0 && seek_cb != 0,
        Ordering::Release,
    );
    forward(SET_OS_FILE_CALLBACKS, open_cb, close_cb, read_cb, seek_cb)
}

extern "win64" fn open(name: *mut Movie, flags: usize, b: usize, c: usize) -> usize {
    // The title only imports BinkOpenWithOptions; treat plain BinkOpen as taking a C path string.
    // SAFETY: `name` and `flags` come directly from the caller's `BinkOpen` call.
    let (source, path) = unsafe { classify_open(name as usize, flags as u32, false) };
    let result = forward(OPEN, name, flags, b, c);
    if result != 0 {
        record_open_in(&mut movies(), result, source, path);
    }
    result
}

extern "win64" fn open_with_options(
    name_or_info: *mut Movie,
    options: usize,
    flags: usize,
    c: usize,
) -> usize {
    // SAFETY: `name_or_info` and `flags` come directly from the caller's `BinkOpenWithOptions` call.
    let (source, path) = unsafe {
        classify_open(
            name_or_info as usize,
            flags as u32,
            HAS_OS_FILE_CALLBACKS.load(Ordering::Acquire),
        )
    };
    let result = forward(OPEN_WITH_OPTIONS, name_or_info, options, flags, c);
    if result != 0 {
        record_open_in(&mut movies(), result, source, path);
    }
    result
}

extern "win64" fn close(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
    if let Some(movies) = movies().as_mut() {
        movies.remove(&(movie as usize));
    }
    forward(CLOSE, movie, a, b, c)
}

/// Whether an open movie will be skipped, decided now if no call has asked yet.
fn will_skip(movie: *mut Movie) -> bool {
    MODE.load(Ordering::Relaxed) != SkipBink::Off as u8
        && !movie.is_null()
        && decide(&mut movies(), movie, Asked::now())
}

fn skips(movie: *mut Movie) -> bool {
    // The wrapped decode has already recorded the decision.
    MODE.load(Ordering::Relaxed) != SkipBink::Off as u8
        && movies()
            .as_ref()
            .is_some_and(|m| m.get(&(movie as usize)).and_then(|s| s.skip) == Some(true))
}

macro_rules! wrapper {
    ($name:ident, $i:expr, $skipped:expr) => {
        extern "win64" fn $name(movie: *mut Movie, a: usize, b: usize, c: usize) -> usize {
            if skipped(movie, $i, a) {
                return $skipped;
            }
            forward($i, movie, a, b, c)
        }
    };
}

// A skipped movie: no waiting, nothing to skip, decoding done at once.
wrapper!(wait, 1, 0);
wrapper!(should_skip, 2, 0);
wrapper!(do_frame, 3, 0);
wrapper!(do_frame_async, 4, 1);
wrapper!(do_frame_async_multi, 5, 1);
wrapper!(do_frame_async_wait, 6, 1);
wrapper!(next_frame, NEXT_FRAME, 0);
wrapper!(goto, GOTO, 0);

pub struct SkipMovies<'a> {
    pub inner: &'a dyn ImportResolver,
}

impl ImportResolver for SkipMovies<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        match (self.inner.resolve(dll, symbol), symbol) {
            (
                Resolution::Found {
                    address,
                    provenance: Provenance::Title,
                },
                ImportSymbol::Name { name, .. },
            ) => Resolution::Found {
                address: wrap(dll, name, address),
                provenance: Provenance::Title,
            },
            (found, _) => found,
        }
    }
}
