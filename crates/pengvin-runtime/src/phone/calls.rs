//! Calls to and from the player that mods make, on the title's own call screen. The call manager of
//! the title's phone script is asked for one as a mission asks: it rings, waits its turn behind the
//! title's own, answers and hangs up by itself. The recorded conversation it needs is one only
//! PengVIn answers for, so nothing is looked for and the line stays open until one side hangs up.

use std::cell::Cell;
use std::collections::VecDeque;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, TryLockError};
use std::time::{Duration, Instant};

use super::apps::{self, Face, Shown};
use super::lock;
use super::title::{CLASS_TYPE, Code, Fault, OLD, SCRIPT_CALL, Title, YOUNG, read, write};

/// The most calls at once: one on the phone and the others waiting.
const MOST: usize = 8;

/// The phone's script: its hash, the size of its code, and its functions this uses, by their places.
const PHONE: u32 = 0x17CA_1D94;
const PHONE_CODE: u32 = 0x2E_DE2D;
const RING: u32 = 0x1E_F2FE;
const DIAL: u32 = 0x1E_F333;
const TAKE_BACK: u32 = 0x2B_29EB;
const PLACES: [(u32, [u8; 16]); 3] = [
    (
        RING,
        [
            0x37, 0xAB, 0x1F, 0x3E, 0x5D, 0x85, 0xDD, 0x0B, 0xDD, 0x0B, 0xE8, 0x21, 0xE0, 0xBB,
            0xE8, 0x21,
        ],
    ),
    (
        DIAL,
        [
            0x37, 0xAB, 0x6F, 0x3E, 0x5D, 0x85, 0x1A, 0x90, 0xE8, 0x21, 0xE0, 0x00, 0xE8, 0x21,
            0x11, 0x5E,
        ],
    ),
    (
        TAKE_BACK,
        [
            0x37, 0xAB, 0x25, 0x03, 0x8B, 0x85, 0xC6, 0x06, 0xD5, 0x5D, 0x2A, 0x24, 0x94, 0xA7,
            0xB6, 0x03,
        ],
    ),
];
/// The manager's own functions, which change its calls: it is left alone while one of them runs.
const BUSY: [Range<u32>; 4] = [
    0x1E_EF65..0x1E_F634,
    0x8_3C82..0x8_3DFE,
    0x9_B713..0x9_BCA9,
    0x2A_9C14..0x2B_2E6E,
];
/// The script's types of the call manager, of what runs its calls one by one, and of a call.
const MANAGER: u64 = 2388;
const RUNNER: u64 = 2020;
const CALL: u64 = 2014;
const TYPE_SIZE: u64 = 0x88;

/// A script's thread, its frames and its program.
const TLS_THREAD: u64 = 0x1478;
const THREAD_STATE: u64 = 0x10;
const THREAD_FRAME: u64 = 0x48;
const FRAME_SIZE: u64 = 0x38;
const PROGRAM_HASH: u64 = 0x10;
const PROGRAM_TYPES: u64 = 0x30;
const PROGRAM_CODE: u64 = 0xE8;
const PROGRAM_CODE_SIZE: u64 = 0xF8;

const MANAGER_RUNNER: u64 = 0x8;
const RUNNER_CALL: u64 = 0x18;
/// The calls that wait: how many places of the list were ever used, and for each a number that is
/// negative while it is free, and the call.
const MANAGER_WAITING: u64 = 0x18;
const WAITING_PLACES: u64 = 0x10;
const WAITING_USED: u64 = 0x18;
const PLACE_SIZE: u64 = 0x18;
const PLACE_NUMBER: u64 = 0x28;
const PLACE_CALL: u64 = 0x38;
const CALL_ID: u64 = 0x8;
const CALL_TALK: u64 = 0x14;
const CALL_FLAGS: u64 = 0x40;
/// The phone began to ring or dial.
const STARTED: u32 = 1;
/// The call was answered.
const ANSWERED: u32 = 2;
/// The player declined it or hung up.
const BY_PLAYER: u32 = 8;

/// The conversation only PengVIn answers for, and who its calls are from: nobody the title knows.
const TALK: u32 = 0x5045_4E47;
const NOBODY: u32 = 0x5045_4E48;
/// The name the title gives somebody it does not know.
const UNKNOWN: u32 = 0xC71_08C0;
/// The picture it gives them.
const NO_PICTURE: u64 = 0x2B1E_7A73_8B07_F219;

/// The classes of the call screen in the player's hand and of the banner of a call, and their fields.
const SCREEN_CLASS: u32 = 0x15D1_7818;
const SCREEN_PICTURE: u64 = 0x48;
const BANNER_CLASS: u32 = 0x4C7E_4923;
const BANNER_NAME: u64 = 0x14;
const BANNER_PICTURE: u64 = 0x38;

/// Natives the phone's script calls all the time, whether the phone is out or not.
const OFTEN: [u64; 3] = [0x582C_0998_B098_1713, 0x6471_F11F_F69D_8A77, super::PEEK];
/// The natives a conversation is played with, and what is said of [`TALK`].
const TALKS: [(u64, Says); 18] = [
    (0x4249_21CA_6157_4C02, Says::Yes),
    (0x2CD6_6CE7_1C05_64AB, Says::Yes),
    (0xBBC6_A918_6A26_0B43, Says::No),
    (0x0CC9_F90A_76D4_9547, Says::No),
    (0x0D0F_4AF9_CC1C_3939, Says::No),
    (0xE356_E823_39B1_1C92, Says::No),
    (0xB953_E92F_0DCD_3D3A, Says::No),
    (0x8588_98C8_20F2_AB41, Says::Yes),
    (0x8B83_97A4_EF56_FD70, Says::Yes),
    (0xD099_E30A_E133_8986, Says::Talking),
    (0xF5F5_E198_0FE3_A8F1, Says::Talking),
    (0x282A_FA82_276A_FB26, Says::Talking),
    (0x5BFC_B726_2F8C_F3E0, Says::No),
    (0x2623_5DCA_888C_4321, Says::No),
    (0x859E_14FF_699C_0194, Says::No),
    (0xACBA_A145_2862_1104, Says::Yes),
    (0xCADB_D4B8_10AE_DBD1, Says::No),
    (0xBA72_CB32_0281_6A36, Says::No),
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Says {
    No,
    Yes,
    /// Whether the line is open.
    Talking,
}

/// How often the calls are looked at, in milliseconds, and the script searched for its manager.
const EVERY: u64 = 30;
const SEARCH_EVERY: u64 = 1000;
const SEARCHES: u32 = 5;
/// How long the title lets the phone ring, in milliseconds: about 17 seconds. When it ends that, it
/// marks the call as it does when the player declines it.
const RINGS: u64 = 16_000;
/// The most time between two looks that counts as ringing: the scripts stand still in a pause.
const LOOK: u64 = 1000;
/// How long a call can be in neither of the title's places before it is over, in milliseconds: with
/// another save the title forgets the calls that wait, and counts from 1 again. One look adds a
/// quarter at most, however long the scripts stood still.
const LOST: u64 = 1000;
/// How long after a call the title can still show who it was with.
const ENDED_SHOWS: Duration = Duration::from_secs(8);

/// What the title's function that runs a script's function is told to run.
#[repr(C)]
struct Function {
    place: u32,
    zero: u32,
    program: u64,
}

const FUNCTIONS: [Code; 1] = [(
    "script call",
    SCRIPT_CALL,
    &[
        0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x30, 0x48,
        0x8B, 0x41, 0x08, 0x48, 0x89,
    ],
)];

/// What became of a call. All but the first two are its end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum News {
    /// The phone rings, or dials.
    Rings,
    /// It was answered.
    Answered,
    /// The player hung up.
    HungUp,
    /// The player declined it.
    Declined,
    /// Nobody answered.
    Missed,
    /// The mod or the title ended it.
    Over,
    /// The title takes no calls from mods.
    Refused,
}

/// Who hears of a call. On the title's script thread, and must return at once.
pub trait Caller: Send + Sync {
    fn news(&self, id: u32, news: News);
}

/// A call as a mod asks for it.
#[derive(Clone, Debug, Default)]
pub struct Asked {
    pub name: String,
    pub face: Face,
    /// The player's phone dials instead of ringing.
    pub dials: bool,
}

struct Line {
    id: u32,
    label: u32,
    face: Shown,
    dials: bool,
    caller: Arc<dyn Caller>,
    /// Its mod hangs up.
    ends: bool,
    /// The title's id of it, once it has it.
    title: Option<u32>,
    /// Its flags when it was last on the phone.
    seen: Option<u32>,
    /// How long it rang, in milliseconds.
    rang: u64,
    /// How long the title has not known it, in milliseconds.
    lost: u64,
}

/// A call that is over: the title's id of it, its label and picture, and when it ended.
#[derive(Clone, Copy)]
struct Ended {
    title: Option<u32>,
    label: u32,
    picture: Option<u64>,
    when: Instant,
}

#[derive(Default)]
struct Calls {
    lines: VecDeque<Line>,
    last: u32,
    /// The key of the picture of the first line.
    picture: Option<u64>,
    /// The last call, which the title still shows for a moment.
    ended: Option<Ended>,
    searches: u32,
    searched: u64,
}

static CALLS: Mutex<Calls> = Mutex::new(Calls {
    lines: VecDeque::new(),
    last: 0,
    picture: None,
    ended: None,
    searches: 0,
    searched: 0,
});
/// Whether there is a call to look after.
static ANY: AtomicBool = AtomicBool::new(false);
/// Whether one is on the phone: how it ends can be seen for a few milliseconds only.
static ON: AtomicBool = AtomicBool::new(false);
/// Whether the title can show a mod's call, or one that just ended.
static NAMES: AtomicBool = AtomicBool::new(false);
/// Whether the line of the call on the phone is open.
static TALKING: AtomicBool = AtomicBool::new(false);
/// When the calls were last looked at, in milliseconds since [`super::STARTED`].
static LOOKED: AtomicU64 = AtomicU64::new(0);
/// The phone's program that was found to be as known, and its call manager.
static PROGRAM: AtomicU64 = AtomicU64::new(0);
static KEEPER: AtomicU64 = AtomicU64::new(0);
static READY: OnceLock<bool> = OnceLock::new();

fn calls() -> MutexGuard<'static, Calls> {
    lock(&CALLS)
}

/// Watches the natives calls need, once. Only the few players whose mods call pay for that.
fn ready(t: Title) -> bool {
    use crate::mods::native_watch::watch_builtin as w;
    *READY.get_or_init(|| {
        if let Err(why) = t.known(&FUNCTIONS) {
            tracing::warn!(why, "phone: no calls from mods");
            return false;
        }
        let talks = TALKS
            .iter()
            .map(|&(native, _)| w(native, Some(asked), None));
        let often = OFTEN.iter().map(|&native| w(native, Some(often), None));
        let watched = talks.chain(often).all(|watch| watch != 0);
        if !watched {
            tracing::warn!("phone: no calls from mods: the title's natives cannot be watched");
        }
        watched
    })
}

/// Has the phone ring or dial, after the calls there are; the call's id, or none when the phone
/// takes none. Any thread.
pub fn call(asked: Asked, caller: Arc<dyn Caller>) -> Option<u32> {
    let watching = super::WATCHING.load(Ordering::Acquire);
    let t = super::title().filter(|_| watching)?;
    ready(t).then(|| queue(asked, caller))?
}

fn queue(asked: Asked, caller: Arc<dyn Caller>) -> Option<u32> {
    let full = |calls: &Calls| calls.lines.len() >= MOST;
    // Before its picture is kept: that is one of a few in this run.
    if full(&calls()) {
        return None;
    }
    let face = apps::keep(round(asked.face)?)?;
    let label = super::new_label(&asked.name)?;
    let mut calls = calls();
    if full(&calls) {
        return None;
    }
    calls.last = calls.last.checked_add(1)?;
    let id = calls.last;
    calls.lines.push_back(Line {
        id,
        label,
        face,
        dials: asked.dials,
        caller,
        ends: false,
        title: None,
        seen: None,
        rang: 0,
        lost: 0,
    });
    ANY.store(true, Ordering::Release);
    Some(id)
}

/// The title's pictures of people are round, and its call screen draws a ring around them.
fn round(face: Face) -> Option<Face> {
    let Face::Own(mut icon) = face else {
        return Some(face);
    };
    if !icon.valid() {
        return None;
    }
    let (width, height) = (icon.width as usize, icon.height as usize);
    let edge = width.min(height) as f32 / 2.0;
    // From the middle, 1 at the edge.
    let off = |at: usize, side: usize| (at as f32 + 0.5) * 2.0 / side as f32 - 1.0;
    for (i, pixel) in icon.rgba.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let out = off(i % width, width).hypot(off(i / width, height));
        let inside = ((1.0 - out) * edge + 0.5).clamp(0.0, 1.0);
        pixel[3] = (f32::from(pixel[3]) * inside).round() as u8;
    }
    Some(Face::Own(icon))
}

/// Hangs up call `id`; its caller hears when it is over. False when it is over or ends already.
pub fn end_call(id: u32) -> bool {
    let mut calls = calls();
    let line = calls.lines.iter_mut().find(|l| l.id == id);
    line.is_some_and(|line| !std::mem::replace(&mut line.ends, true))
}

/// Hangs up call `id`, whose caller hears of nothing from now on.
pub fn drop_call(id: u32) {
    struct Nobody;
    impl Caller for Nobody {
        fn news(&self, _: u32, _: News) {}
    }
    let mut calls = calls();
    if let Some(line) = calls.lines.iter_mut().find(|l| l.id == id) {
        line.ends = true;
        line.caller = Arc::new(Nobody);
    }
}

thread_local! {
    /// Whether this thread looks after the calls now.
    static LOOKS: Cell<bool> = const { Cell::new(false) };
}

/// Holds [`LOOKS`] while it lives: the script's functions and who hears of a call can call the
/// natives that bring a look.
struct Look;

impl Look {
    fn begin() -> Option<Self> {
        (!LOOKS.replace(true)).then_some(Self)
    }
}

impl Drop for Look {
    fn drop(&mut self) {
        LOOKS.set(false);
    }
}

/// A native the phone's script calls all the time is about to run.
unsafe extern "C" fn often(_: usize, _: u64, _: *const u64, _: u32, _: *mut u64) -> bool {
    if !ANY.load(Ordering::Acquire) {
        return false;
    }
    let now = super::STARTED.elapsed().as_millis() as u64;
    let looked = LOOKED.load(Ordering::Relaxed);
    if now.saturating_sub(looked) < EVERY && !ON.load(Ordering::Acquire) {
        return false;
    }
    let Some(_look) = Look::begin() else {
        return false;
    };
    let block = pengvin_loader::title_tls_block();
    let thread = block.and_then(|block| read::<u64>(block as u64 + TLS_THREAD));
    if let Some((t, thread)) = super::title().zip(thread) {
        super::faulted(turn(t, thread, now));
    }
    false
}

/// The title asks something of a conversation: of [`TALK`] it is told here.
unsafe extern "C" fn asked(
    _: usize,
    native: u64,
    a: *const u64,
    argc: u32,
    results: *mut u64,
) -> bool {
    // SAFETY: the native's cells, as the watch lends them.
    if unsafe { super::args::<1>(a, argc) }.is_none_or(|[talk]| talk as u32 != TALK) {
        return false;
    }
    let Some(&(_, says)) = TALKS.iter().find(|&&(of, _)| of == native) else {
        return false;
    };
    let says = match says {
        Says::No => false,
        Says::Yes => true,
        Says::Talking => TALKING.load(Ordering::Acquire),
    };
    if !results.is_null() {
        write(results as u64, u64::from(says));
    }
    true
}

/// The phone's program when it runs now on `thread`, away from its call manager.
fn program(thread: u64) -> Option<u64> {
    let mut frame = read::<u64>(thread + THREAD_FRAME)?;
    let mut phone = None;
    for depth in 0..32 {
        let program = read::<u64>(frame + 8).unwrap_or(0);
        let hash = read::<u32>(program + PROGRAM_HASH).unwrap_or(0);
        let code = read::<u64>(program + PROGRAM_CODE).unwrap_or(0);
        let size = read::<u32>(program + PROGRAM_CODE_SIZE).unwrap_or(0);
        // Below the first frame is nothing, perhaps not even memory.
        let Some(at) = read::<u64>(frame) else { break };
        let place = at.wrapping_sub(code);
        if hash == 0 || place > size.into() {
            break;
        }
        if hash == PHONE {
            if BUSY.iter().any(|busy| busy.contains(&(place as u32))) {
                return None;
            }
            if depth == 0 {
                phone = Some(program);
            }
        }
        // Its callers matter only to the phone's own.
        phone?;
        let Some(caller) = frame.checked_sub(FRAME_SIZE) else {
            break;
        };
        frame = caller;
    }
    phone
}

/// Whether `program` is the phone whose places are used here.
fn is_known(program: u64) -> bool {
    let code = read::<u64>(program + PROGRAM_CODE).unwrap_or(0);
    read::<u32>(program + PROGRAM_CODE_SIZE) == Some(PHONE_CODE)
        && PLACES
            .iter()
            .all(|&(place, start)| read::<[u8; 16]>(code + u64::from(place)) == Some(start))
}

fn is_a(program: u64, kind: u64, object: u64) -> bool {
    let types = read::<u64>(program + PROGRAM_TYPES);
    object != 0 && read(object) == types.map(|types| types + kind * TYPE_SIZE)
}

fn is_manager(program: u64, at: u64) -> bool {
    let runner = read::<u64>(at + MANAGER_RUNNER).filter(|_| is_a(program, MANAGER, at));
    runner.is_some_and(|runner| is_a(program, RUNNER, runner))
}

/// Looks through the scripts' objects for the call manager. They are all of whole words.
fn search(t: Title, program: u64) -> Option<u64> {
    const BLOCK: usize = 0x1_0000;
    let kind = read::<u64>(program + PROGRAM_TYPES)? + MANAGER * TYPE_SIZE;
    let mut block = vec![0; BLOCK];
    for (heap, size) in [(OLD, 0x100_0000), (YOUNG, 0x20_0000)] {
        let start = read::<u64>((t.base + heap) as u64).filter(|&start| start != 0)?;
        for at in (start..start + size).step_by(BLOCK) {
            if !pengvin_loader::title_read::read(at, &mut block) {
                continue;
            }
            let words = block.as_chunks::<8>().0.iter().enumerate();
            let found = words
                .filter(|(_, word)| **word == kind.to_le_bytes())
                .map(|(i, _)| at + i as u64 * 8)
                .find(|&at| is_manager(program, at));
            if found.is_some() {
                return found;
            }
        }
    }
    None
}

/// Runs the script function at `place` on its own thread, in a native a script calls, before that
/// runs: what the function puts on the script's stack is above the native's arguments and gone after.
fn run(
    t: Title,
    thread: u64,
    program: u64,
    place: u32,
    args: &[u64],
) -> Result<Option<u64>, Fault> {
    const RUNS: u8 = 1;
    const DONE: u8 = 2;
    let function = Function {
        place,
        zero: 0,
        program,
    };
    let mut result = 0u64;
    let Some(before) = read::<u8>(thread + THREAD_STATE) else {
        return Ok(None);
    };
    write(thread + THREAD_STATE, RUNS);
    let ran = t.run_script(
        thread,
        (&raw const function) as u64,
        args,
        (&raw mut result) as u64,
    );
    let done = read::<u8>(thread + THREAD_STATE) == Some(DONE);
    write(thread + THREAD_STATE, before);
    ran.map(|()| done.then_some(result))
}

/// The title's id of `call` when a mod made it.
fn id_of(program: u64, call: u64) -> Option<u32> {
    let ours = is_a(program, CALL, call) && read(call + CALL_TALK) == Some(TALK);
    ours.then(|| read(call + CALL_ID))?
}

/// The call the phone is at: its id when a mod made it, and its flags.
fn current(program: u64, manager: u64) -> Option<(Option<u32>, u32)> {
    let runner = read::<u64>(manager + MANAGER_RUNNER)?;
    let call = read::<u64>(runner + RUNNER_CALL)?;
    let known = is_a(program, CALL, call);
    known.then_some((id_of(program, call), read(call + CALL_FLAGS)?))
}

/// Whether the mod's call `title` waits for the phone.
fn waits(program: u64, manager: u64, title: u32) -> bool {
    let list = read::<u64>(manager + MANAGER_WAITING).unwrap_or(0);
    let used = read::<u32>(list + WAITING_USED).unwrap_or(0).min(64);
    let Some(places) = read::<u64>(list + WAITING_PLACES) else {
        return false;
    };
    (0..used.into()).any(|i| {
        let place = places + i * PLACE_SIZE;
        read::<i32>(place + PLACE_NUMBER).is_some_and(|number| number >= 0)
            && read(place + PLACE_CALL).and_then(|call| id_of(program, call)) == Some(title)
    })
}

/// How a call ended that was last seen with `flags` and rang for `rang` milliseconds.
fn end_of(flags: u32, rang: u64, dials: bool, ends: bool) -> News {
    let by_player = flags & BY_PLAYER != 0;
    if by_player && (dials || flags & ANSWERED != 0) {
        return News::HungUp;
    }
    let rang_out = rang >= RINGS && flags & (STARTED | ANSWERED) == STARTED && !dials && !ends;
    match (rang_out, by_player) {
        (true, _) => News::Missed,
        (_, true) => News::Declined,
        _ => News::Over,
    }
}

/// What to do for the first line.
enum Step {
    Make { dials: bool, face: Shown },
    TakeBack(u32),
    Over(News),
}

/// Looks after the calls, on the script's `thread`.
fn turn(t: Title, thread: u64, now: u64) -> Result<(), Fault> {
    let Some(program) = program(thread) else {
        return Ok(());
    };
    let since = now.saturating_sub(LOOKED.swap(now, Ordering::Relaxed));
    let mut calls = match CALLS.try_lock() {
        Ok(calls) => calls,
        Err(TryLockError::Poisoned(e)) => e.into_inner(),
        Err(TryLockError::WouldBlock) => return Ok(()),
    };
    let given_up = given_up(&mut calls);
    if !given_up.is_empty() {
        drop(calls);
        for line in given_up {
            tell(&*line.caller, line.id, News::Over);
        }
        return Ok(());
    }
    if PROGRAM.load(Ordering::Acquire) != program {
        if !is_known(program) {
            tracing::warn!("phone: no calls from mods: the title's phone is not as known");
            drop(calls);
            refuse_all();
            return Ok(());
        }
        PROGRAM.store(program, Ordering::Release);
        KEEPER.store(0, Ordering::Release);
    }
    let mut manager = KEEPER.load(Ordering::Acquire);
    // The collector moves what the scripts hold.
    if !is_manager(program, manager) {
        if calls.searches > 0 && now < calls.searched + SEARCH_EVERY {
            return Ok(());
        }
        manager = search(t, program).unwrap_or(0);
        KEEPER.store(manager, Ordering::Release);
        (calls.searches, calls.searched) = (calls.searches + 1, now);
        if manager == 0 {
            let last = calls.searches >= SEARCHES;
            drop(calls);
            if last {
                tracing::warn!("phone: the title's call manager was not found");
                refuse_all();
            }
            return Ok(());
        }
        calls.searches = 0;
    }
    let Some(line) = calls.lines.front_mut() else {
        return Ok(());
    };
    let on = current(program, manager).filter(|&(id, _)| id.is_some() && id == line.title);
    let mut new = 0;
    let step = match (line.title, on) {
        (None, _) => Some(Step::Make {
            dials: line.dials,
            face: line.face.clone(),
        }),
        (Some(title), Some((_, flags))) => {
            new = flags & !line.seen.replace(flags).unwrap_or(0);
            ON.store(true, Ordering::Release);
            let answered = flags & ANSWERED != 0;
            if flags & STARTED != 0 {
                line.rang += since.min(LOOK);
            }
            if line.ends && answered {
                // The conversation is over, and the title hangs up as after any.
                TALKING.store(false, Ordering::Release);
            }
            (line.ends && !answered).then_some(Step::TakeBack(title))
        }
        // Not its turn yet.
        (Some(title), None) if line.seen.is_none() => {
            // Only a call that is there is taken back: its id can be another's after a load.
            if waits(program, manager, title) {
                line.lost = 0;
                line.ends.then_some(Step::TakeBack(title))
            } else {
                line.lost += since.min(LOST / 4);
                (line.lost >= LOST).then_some(Step::Over(News::Over))
            }
        }
        (Some(_), None) => {
            let flags = line.seen.unwrap_or(0);
            Some(Step::Over(end_of(flags, line.rang, line.dials, line.ends)))
        }
    };
    let (id, caller) = (line.id, Arc::clone(&line.caller));
    // Who hears of a call can make or end others, which takes the lock.
    drop(calls);
    for (flag, news) in [(STARTED, News::Rings), (ANSWERED, News::Answered)] {
        if new & flag != 0 {
            tell(&*caller, id, news);
        }
    }
    match step {
        None => Ok(()),
        Some(Step::Over(news)) => {
            over(id);
            tell(&*caller, id, news);
            Ok(())
        }
        Some(Step::TakeBack(title)) => {
            // What the caller did with its news can have moved it: then the next look does this.
            if !is_manager(program, manager) {
                return Ok(());
            }
            if run(t, thread, program, TAKE_BACK, &[manager, title.into()])?.is_none() {
                // The title still has it. Tried again, but not at every native.
                ON.store(false, Ordering::Release);
                return Ok(());
            }
            over(id);
            tell(&*caller, id, News::Over);
            Ok(())
        }
        Some(Step::Make { dials, face }) => {
            let picture = apps::key(t, &face)?;
            if !is_manager(program, manager) {
                return Ok(());
            }
            let who = [TALK.into(), 0, NOBODY.into(), 0, 0, 0, 0, 0];
            let mut args = vec![manager];
            // Whether the player chose to dial: what the title waits for then is its own.
            args.extend(dials.then_some(0));
            args.extend(who);
            TALKING.store(true, Ordering::Release);
            let made = run(t, thread, program, if dials { DIAL } else { RING }, &args)?;
            let mut calls = self::calls();
            let Some(line) = calls.lines.front_mut().filter(|l| l.id == id) else {
                // Refused meanwhile. Without a line the title ends what it made.
                TALKING.store(false, Ordering::Release);
                return Ok(());
            };
            if let Some(title) = made {
                line.title = Some(title as u32);
                calls.picture = picture;
                NAMES.store(true, Ordering::Release);
                return Ok(());
            }
            drop(calls);
            over(id);
            tell(&*caller, id, News::Refused);
            Ok(())
        }
    }
}

/// Takes out the calls whose mod hung up before the title had them, wherever they wait.
fn given_up(calls: &mut Calls) -> Vec<Line> {
    let gone = |line: &Line| line.ends && line.title.is_none();
    if !calls.lines.iter().any(gone) {
        return Vec::new();
    }
    let (gone, stay) = std::mem::take(&mut calls.lines)
        .into_iter()
        .partition::<Vec<_>, _>(gone);
    calls.lines = stay.into();
    ANY.store(!calls.lines.is_empty(), Ordering::Release);
    gone
}

fn tell(caller: &dyn Caller, id: u32, news: News) {
    tracing::debug!(id, ?news, "phone: a mod's call");
    caller.news(id, news);
}

/// Call `id` is no more.
fn over(id: u32) {
    let mut calls = calls();
    let Some(at) = calls.lines.iter().position(|l| l.id == id) else {
        return;
    };
    let line = calls.lines.remove(at);
    let picture = calls.picture.take();
    // One that never was on the phone is not shown.
    if let Some(line) = line.filter(|line| line.seen.is_some()) {
        calls.ended = Some(Ended {
            title: line.title,
            label: line.label,
            picture,
            when: Instant::now(),
        });
    }
    TALKING.store(false, Ordering::Release);
    ON.store(false, Ordering::Release);
    ANY.store(!calls.lines.is_empty(), Ordering::Release);
}

/// Ends every call: the title takes none.
pub(super) fn refuse_all() {
    let lines = std::mem::take(&mut calls().lines);
    for on in [&ANY, &ON, &TALKING] {
        on.store(false, Ordering::Release);
    }
    for line in lines {
        tell(&*line.caller, line.id, News::Refused);
    }
}

/// The label and the picture of the mod's call that is on the phone or was a moment ago.
fn shown() -> Option<(u32, Option<u64>)> {
    if !NAMES.load(Ordering::Acquire) {
        return None;
    }
    let (program, manager) = (
        PROGRAM.load(Ordering::Acquire),
        KEEPER.load(Ordering::Acquire),
    );
    let known = is_manager(program, manager);
    let on = known.then(|| current(program, manager)).flatten();
    let mut calls = calls();
    if let Some(line) = calls.lines.front() {
        let ours = match known {
            true => on.is_some_and(|(id, _)| id.is_some() && id == line.title),
            // The collector has just moved it: the call was seen there.
            false => line.seen.is_some(),
        };
        if ours {
            return Some((line.label, calls.picture));
        }
    }
    let ended = calls.ended.filter(|e| e.when.elapsed() < ENDED_SHOWS);
    if ended.is_none() && calls.lines.is_empty() {
        calls.ended = None;
        NAMES.store(false, Ordering::Release);
    }
    // Not once another call is on the phone.
    let ended = ended.filter(|e| on.is_none_or(|(id, _)| id.is_some() && id == e.title));
    ended.map(|e| (e.label, e.picture))
}

/// The title makes a text, whose arguments are at `a`, the label second: the name of nobody it knows
/// becomes that of the mod's caller. The call screen keeps the text as an object of the scripts', so
/// it is made with the name rather than changed.
pub(super) fn text_made(a: *const u64, argc: u32) {
    let at = a as u64 + 8;
    if NAMES.load(Ordering::Acquire)
        && argc >= 2
        && read::<u32>(at) == Some(UNKNOWN)
        && let Some((label, _)) = shown()
    {
        write(at, label);
    }
}

/// The script wrote `field` and is about to tell the title: where a call is shown, what stands for
/// nobody the title knows becomes the mod's. The object is known by its class, since the collector
/// moves it.
pub(super) fn field_written(field: u64) {
    if !NAMES.load(Ordering::Acquire) {
        return;
    }
    let is_in = |class: u32, offset: u64| {
        let of = read::<u64>(field.wrapping_sub(offset)).unwrap_or(0);
        read::<u32>(of + CLASS_TYPE) == Some(class)
    };
    if read::<u64>(field) == Some(NO_PICTURE) {
        let shows = is_in(BANNER_CLASS, BANNER_PICTURE) || is_in(SCREEN_CLASS, SCREEN_PICTURE);
        if let Some((_, Some(key))) = shown().filter(|_| shows) {
            write(field, key);
        }
    } else if read::<u32>(field) == Some(UNKNOWN)
        && is_in(BANNER_CLASS, BANNER_NAME)
        && let Some((label, _)) = shown()
    {
        write(field, label);
    }
}
