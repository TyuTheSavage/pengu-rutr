//! "A lead wears": a lead (Lucia or Jason) stays who they are (model, animations, phone, story
//! state) and is dressed in another character's look. Ported from the Vicky mod's
//! `playermodel.rs` (alpha 3.2), the part the released mod uses, and widened from "Lucia wears
//! cs_vicki" to either lead and any character of `settings::roster`. Game build 1.0.2.1;
//! addresses are offsets from the image's base (RVAs from the preferred base 0x140000000).
//!
//! Wherever a ped of a lead's model is dressed (`+0x2778520` dresses one that exists,
//! `+0xdc3fb0` builds one dressed), the appearance handed over is replaced by the other
//! character's look. The look's files are asked for with `+0x5bafa20`, again in every session.
//! A change of the character, of the look, or of the mod on/off asks the title to dress the
//! player at once through `+0x19e4e60`; that happens on the title's own thread, in the
//! every-frame hook.
//!
//! The wardrobe switch of each lead lets the title's own composed outfits through, but never
//! one with no body in it (the guard in `worn`). Lucia's only, as in the Vicky mod: AUTO (an
//! outfit with her own body is replaced), and the way back when the mod is off (a composed
//! outfit that holds none of her own body is replaced by her own default look). For Jason
//! nothing is done when he wears no character.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};

use super::settings::{self, Wardrobe};
use crate::hook::{self, Patch, Regs};
use crate::mem;

fn say(text: std::fmt::Arguments) {
    super::log(&text.to_string());
}

/// Where the title keeps its models: a key-to-number map and the models' records.
const MAP_COUNT: usize = 0x076d_5cd4;
const MAP_BUCKETS: usize = 0x076d_5cd8;
const IN_USE: usize = 0x076d_5cc0;
const RECORDS: usize = 0x076d_5c98;
const STRIDE: usize = 0x076d_5ca0;
const BUCKET: usize = 0x58;
const NO_MODEL: u32 = 0x3f_ffff;

const LOCAL_PLAYER: usize = 0x0ab5_6e38;
/// The make-the-player routine: `push rsi; push rdi; push rbx; sub rsp, 0x1c0`.
const CREATE_PLAYER: usize = 0x0267_38d0;
const CREATE_PLAYER_PROLOGUE: [u8; 10] = [0x56, 0x57, 0x53, 0x48, 0x81, 0xEC, 0xC0, 0x01, 0x00, 0x00];
const APPLY_OUTFIT: usize = 0x0277_8520;
const APPLY_OUTFIT_PROLOGUE: [u8; 19] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xEC, 0x08, 0x01, 0x00, 0x00];
const BUILD_PED: usize = 0x00dc_3fb0;
const BUILD_PED_PROLOGUE: [u8; 14] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x60];
/// The call of the dress routine in the title's wrapper `+0x19e4e60`.
const WRAPPER_DRESS_SITE: usize = 0x019e_4ec8;
/// The title's every-frame removal of peds: `call +0xc4ce10` at `+0x21f1fe4`.
const EVERY_FRAME_SITE: usize = 0x021f_1fe4;
const EVERY_FRAME_TARGET: usize = 0x00c4_ce10;
const DEFAULT_LOOK: usize = 0x05b5_6080;
const REQUEST_METAPED_ASSET: usize = 0x007a_0e80;
const IS_RESIDENT: usize = 0x019e_4dd0;
const OUTFIT_REQUEST: usize = 0x0279_93d0;
const OWNER_SCRIPT: i32 = 6;
const OUTFIT_RECORD_OF: usize = 0x0277_8940;
const DRESS: usize = 0x019e_4e60;
const DRESS_RETRY_TICKS: usize = 300;
/// Where a model record keeps the hash its outfits are filed under.
const RECORD_WARDROBE: usize = 0x21c;
/// A character has at most this many looks, as far as is looked.
const MOST_LOOKS: usize = 128;

/// Vicki, and her base skin: one look more than the title gives her (number 15, after her 0 to
/// 14), made of her last look without its clothes and without her lipstick layer. The Vicky
/// mod's Darner builds had it in the place of look 14 by a rule on her outfit file as it was
/// read (alpha 1 to 3.2); a DLL cannot sit there, and the user wants look 14 left as the title
/// has it. So the look is put together by the title's own composer, as its wardrobe makes one.
/// The four: the bottoms `5981b546` and `54451fcd`, the mesh shrug `11a1bdcf`, the heels
/// `b9871841`. NOT `4ddc4266`: the Darner builds' rule switched it off too ("her lipstick
/// layer", for a pale patch on the upper lip), and test 1 of 2026-12-06 left it out: the
/// skin detail colour layer was gone with it (the user; look 14 with the
/// piece, on the same CNF 1.2.0, has the colour and clean lips). It is the colour layer of
/// those places as well as of the lips, as the first reading of 2026-12-02 had it ("the
/// chest's surface"), and the version the user chose then (test E) kept it.
const VICKI_KEY: u64 = 0x6307_3d1e_e4a0_783a;
const BASE_SKIN_OFF: [u32; 4] = [0x5981_b546, 0x5445_1fcd, 0x11a1_bdcf, 0xb987_1841];

const LEAD_EYE: [u32; 2] = [0x9b09_8d4e, 0x9035_5d25];

/// Lucia's own body parts (bodypart components of her wardrobe that cs_vicki's has not).
#[rustfmt::skip]
const LUCIA_BODY: [u32; 28] = [
    0x0156_dbab, 0x06be_d6f8, 0x07d2_7af3, 0x144e_6ee3, 0x1c2a_333b, 0x1da9_07af, 0x202c_c73f, 0x343c_3d48,
    0x4086_335a, 0x492e_ee75, 0x4940_0ca6, 0x5ba5_864b, 0x5ca5_6403, 0x5f68_91a8, 0x6675_a3a8, 0x998d_7603,
    0x9b09_8d4e, 0xa4ee_28a8, 0xabc6_37da, 0xb669_3d58, 0xc4a5_0ff5, 0xc692_bc3f, 0xcd0b_9b15, 0xdc18_0dce,
    0xdd50_0b66, 0xdde9_3772, 0xf058_5a87, 0xf4bb_0664,
];

static BASE: AtomicUsize = AtomicUsize::new(0);
static WEARS_SAID: AtomicU64 = AtomicU64::new(0);

/// When each lead's character was last retried after "no looks of its own" (ms since the first call).
static NO_LOOKS_RETRY: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// This thread has a title thread block (`GS:` base set), so game code may run on it.
/// Cached per thread (a thread's TLS/GS base never changes from non-game to game once created; rechecked only if 0).
fn on_game_thread() -> bool {
    thread_local! {
        static CACHED: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
    }
    CACHED.with(|c| {
        let v = c.get();
        if v == 1 {
            return true;
        }
        const ARCH_GET_GS: libc::c_int = 0x1004;
        let mut base: u64 = 0;
        // SAFETY: reads this thread's own GS base into a local.
        let ok = unsafe { libc::syscall(libc::SYS_arch_prctl, ARCH_GET_GS, &mut base as *mut u64) } == 0;
        if ok && base != 0 {
            c.set(1);
            true
        } else {
            false
        }
    })
}

fn retry_due(lead: usize) -> bool {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let now = T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64 + 1;
    let last = NO_LOOKS_RETRY[lead.min(1)].load(Relaxed);
    if last != 0 && now.saturating_sub(last) < 2000 {
        return false;
    }
    NO_LOOKS_RETRY[lead.min(1)].store(now, Relaxed);
    true
}
static WEARS_LAST: Mutex<Option<((u64, [u8; 12], u8, u32), std::time::Instant)>> = Mutex::new(None);
static WEARS_SKIPPED: AtomicU64 = AtomicU64::new(0);
const WEARS_RUN: std::time::Duration = std::time::Duration::from_millis(1000);
/// The title insisting on an outfit of its own (`Lead::insists`): for each lead, the outfits
/// (by filed hash) replaced lately, each with when it was last asked for and how many times in
/// a row.
static INSIST: Mutex<[Vec<(u32, std::time::Instant, u32)>; 2]> = Mutex::new([Vec::new(), Vec::new()]);
/// Asked for again within this long, a replaced outfit counts as asked for in a row.
const INSIST_GAP: std::time::Duration = std::time::Duration::from_millis(5000);
/// This many times in a row and the title is taken to insist. Our own games asked for the same
/// outfit three times in a row at most (logs of 2026-12-06 and 07); the reported one never stopped.
const INSIST_TIMES: u32 = 6;
/// Whether an insisted request is answered "done" without the call (test 2). Off: see
/// `dress_called`.
const INSIST_DONE: bool = false;
/// A look's pieces: {component, wardrobe} pairs.
type Pieces = Vec<(u32, u32)>;
/// The pieces of the looks read this session, by look id and filed hash. Emptied when a
/// session starts.
static PIECES_SEEN: Mutex<Vec<((u32, u32), Option<Pieces>)>> = Mutex::new(Vec::new());
/// The title's outfits the guard has replaced this session (id, filed), each said once.
static GUARDED: Mutex<Vec<(u32, u32)>> = Mutex::new(Vec::new());
/// Set while our own code runs on the title's thread in the every-frame hook.
static IN_TICK: AtomicBool = AtomicBool::new(false);
static TICKS: AtomicU64 = AtomicU64::new(0);

/// How it stands with the character a lead is to wear, for the menu.
pub const NOT_YET: usize = 0;
pub const READY: usize = 1;
pub const NO_LOOKS: usize = 2;
pub const NOT_FOUND: usize = 3;

/// One of the two leads, and what is known of the character they wear.
pub struct Lead {
    index: usize,
    name: &'static str,
    /// The lead's own model: its record and number, and its own default look (16 bytes of
    /// ours); 0 until the title's model map has it.
    record: AtomicUsize,
    number: AtomicUsize,
    own_look: AtomicUsize,
    /// The 16 bytes of ours that hold the other character's look, handed to the title.
    look: AtomicUsize,
    /// The character those bytes are of (its model key; 0: none taken yet), the hash its looks
    /// are filed under, how many looks it has, and how it stands ([`READY`], ...).
    other: AtomicU64,
    /// That character's own model (number and record), for "swap places": peds of it are
    /// dressed as the lead. `NO_MODEL` and 0 while no character is taken.
    other_number: AtomicUsize,
    other_record: AtomicUsize,
    /// Cleared when a session starts: the lead's own look's files are then asked for again
    /// for the character's model.
    stand_in_asked: AtomicBool,
    /// Cleared when a session starts: "body: theirs" then asks for the look's files again.
    body_asked: AtomicBool,
    filed: AtomicUsize,
    looks: AtomicUsize,
    status: AtomicUsize,
    busy: AtomicBool,
    /// Cleared when a session starts: the look's files are then asked for again.
    loaded: AtomicBool,
    /// The pieces of the look the lead wears now (the other character's body and clothes), for
    /// the guard against outfits with no body. Empty: not known.
    wearing_pieces: Mutex<Pieces>,
    /// The base skin (see [`BASE_SKIN_OFF`]): the composer's state the look lives in (0: none
    /// yet), the 16 bytes of ours that hold the character's last look (its files are the base
    /// skin's), whether the base skin is what the lead wears now, whether it has been made in
    /// this session, whether the state is of a session before, and whether the player is still
    /// to be dressed in it.
    skin_state: AtomicUsize,
    skin_files: AtomicUsize,
    skin_worn: AtomicBool,
    skin_made: AtomicBool,
    skin_stale: AtomicBool,
    /// Remaining ticks to retry dressing the player after `put_on()` or `take_off()`.
    dress_retry: AtomicUsize,
    /// True once `is_resident` has been observed during the active retry cycle (so the first resident tick dresses immediately).
    retry_seen_res: AtomicBool,
    /// True when the pending retry is for the lead's own default look (`take_off`), false for the swapped look (`put_on`).
    retry_own: AtomicBool,
    /// What the every-frame hook last acted on: the character's key, the look, whether off.
    seen: Mutex<Option<(u64, usize, bool)>>,
}

impl Lead {
    const fn new(index: usize, name: &'static str) -> Lead {
        Lead {
            index,
            name,
            record: AtomicUsize::new(0),
            number: AtomicUsize::new(NO_MODEL as usize),
            own_look: AtomicUsize::new(0),
            look: AtomicUsize::new(0),
            other: AtomicU64::new(0),
            other_number: AtomicUsize::new(NO_MODEL as usize),
            other_record: AtomicUsize::new(0),
            stand_in_asked: AtomicBool::new(false),
            body_asked: AtomicBool::new(false),
            filed: AtomicUsize::new(0),
            looks: AtomicUsize::new(0),
            status: AtomicUsize::new(NOT_YET),
            busy: AtomicBool::new(false),
            loaded: AtomicBool::new(true),
            wearing_pieces: Mutex::new(Vec::new()),
            skin_state: AtomicUsize::new(0),
            skin_files: AtomicUsize::new(0),
            skin_worn: AtomicBool::new(false),
            skin_made: AtomicBool::new(false),
            skin_stale: AtomicBool::new(false),
            dress_retry: AtomicUsize::new(0),
            retry_seen_res: AtomicBool::new(false),
            retry_own: AtomicBool::new(false),
            seen: Mutex::new(None),
        }
    }
}

static LEADS: [Lead; settings::LEADS] = [Lead::new(0, "Lucia"), Lead::new(1, "Jason")];

/// Villain Wear 12-13: put lead `index`'s chosen look on again at the next tick, even with its number unchanged (an
/// Outfits card of the look already chosen, worn over a custom combination).
static REDRESS: [AtomicBool; settings::LEADS] = [const { AtomicBool::new(false) }; settings::LEADS];
/// Story-cast model key queued by the Models browser preview so `tick()` pre-streams its look files before Apply.
static PREFETCH_KEY: [AtomicU64; settings::LEADS] = [const { AtomicU64::new(0) }; settings::LEADS];

/// A lead's character, look or mod-off setting has changed and the tick has not dressed it yet, or a dress is still
/// being retried. Villain Wear's preview waits while this holds before it reads the player's new outfit; a pick of
/// what is already worn changes nothing, so it does not wait.
pub fn dress_pending() -> bool {
    LEADS.iter().any(|lead| {
        lead.dress_retry.load(Relaxed) > 0
            || lead.seen.try_lock().map_or(true, |seen| seen.is_some_and(|before| before != wanted(lead)))
    })
}

/// What the tick dresses lead `lead` for: (character key, look, as the title has them).
fn wanted(lead: &Lead) -> (u64, usize, bool) {
    let cfg = settings::current();
    let s = &cfg.menu.leads[lead.index];
    (s.who.key, s.look, cfg.menu.restore || s.who.key == 0)
}

pub fn prefetch_story(lead: usize, key: u64) {
    if let Some(slot) = PREFETCH_KEY.get(lead) {
        slot.store(key, Relaxed);
    }
}

pub fn redress(index: usize) {
    if let Some(r) = REDRESS.get(index) {
        r.store(true, Relaxed);
    }
}

/// Whether lead `index` (0 Lucia, 1 Jason) wears another character's look through Protagonist Swap now.
pub fn lead_wears_other(index: usize) -> bool {
    LEADS.get(index).is_some_and(Lead::wearing)
}

/// How many looks the mod adds to those of the character a lead is to wear: Vicki's base skin.
pub fn extra_looks(lead: usize) -> usize {
    usize::from(settings::character(lead).key == VICKI_KEY && crate::addon_host::is_loaded())
}

fn at(rva: usize) -> usize {
    BASE.load(Relaxed) + rva
}

fn put(slot: &AtomicUsize, look: &[u8; 16]) -> usize {
    let ours = match slot.load(Relaxed) {
        0 => {
            let fresh: &'static mut [u8; 16] = Box::leak(Box::new([0u8; 16]));
            slot.store(fresh.as_ptr() as usize, Relaxed);
            fresh.as_ptr() as usize
        }
        there => there,
    };
    // SAFETY: the 16 bytes of ours for this lead's look, written on the title's own thread.
    unsafe { std::ptr::copy_nonoverlapping(look.as_ptr(), ours as *mut u8, 12) };
    ours
}

#[derive(Clone, Copy)]
struct Model {
    number: u32,
    record: usize,
}

fn record_of(number: u32) -> Option<usize> {
    if number == NO_MODEL {
        return None;
    }
    let in_use = mem::u64(at(IN_USE))? as usize;
    if mem::u8(in_use + (number >> 3) as usize)? >> (number & 7) & 1 == 0 {
        return None;
    }
    let records = mem::u64(at(RECORDS))? as usize;
    let stride = mem::u32(at(STRIDE))? as usize;
    if records == 0 {
        return None;
    }
    let record = mem::u64(records + number as usize * stride)? as usize;
    (record != 0).then_some(record)
}

/// The model's looks: the hash they are filed under, and how many there are, numbers from 0 for as long as the
/// look is filed under the model's own hash and is not the first one again.
fn own_looks(m: &Model) -> (u32, usize) {
    let filed = mem::u32(m.record + RECORD_WARDROBE).unwrap_or(0);
    let mut count = 0;
    let mut first = 0u32;
    while filed != 0 && count < MOST_LOOKS {
        let (look, under) = look_of(m.number, count);
        let id = u32::from_le_bytes([look[0], look[1], look[2], look[3]]);
        if under != filed || (count > 0 && id == first) {
            break;
        }
        if count == 0 {
            first = id;
        }
        count += 1;
    }
    (filed, count)
}

/// Whether a lead could wear the model of `key` this way: (model number, filed hash, looks). None: not a model.
/// Read only, on the title's thread.
pub fn looks_of(key: u64) -> Option<(u32, u32, usize)> {
    let m = lookup(key)?;
    let (filed, count) = own_looks(&m);
    Some((m.number, filed, count))
}

/// The model of `key`, the way the title's own lookup goes through its map.
fn lookup(key: u64) -> Option<Model> {
    let buckets = u64::from(mem::u32(at(MAP_COUNT))?);
    if key == 0 || buckets == 0 {
        return None;
    }
    let bucket = at(MAP_BUCKETS) + (key % buckets) as usize * BUCKET;
    let entries = (mem::u32(bucket + 4)? as usize).min(1 << 20);
    let (keys, numbers) = (mem::u64(bucket + 8)? as usize, mem::u64(bucket + 0x18)? as usize);
    let i = (0..entries).find(|&i| mem::u64(keys + i * 8) == Some(key))?;
    let number = mem::u32(numbers + i * 4)? & NO_MODEL;
    Some(Model { number, record: record_of(number)? })
}

fn local_player() -> u64 {
    mem::u64(at(LOCAL_PLAYER)).unwrap_or(0)
}

type DefaultLook = unsafe extern "win64" fn(*mut u8, u32, u32);
type OutfitRecordOf = unsafe extern "win64" fn(*const u8) -> u64;
type Dress = unsafe extern "win64" fn(u64, *const u8, u8, u64, *const u8, *const u8) -> u8;

/// The title's routines this calls, on its own threads, with the arguments its own code gives them.
fn default_look() -> DefaultLook {
    unsafe { std::mem::transmute(at(DEFAULT_LOOK)) }
}

/// A model's look of that number, as the title's routine fills it (12 bytes of the 16), and the
/// hash it is filed under.
fn look_of(number: u32, index: usize) -> ([u8; 16], u32) {
    let mut look = [0u8; 16];
    // SAFETY: the title's routine that fills a model's default appearance, 16 bytes of ours.
    unsafe { default_look()(look.as_mut_ptr(), number, index as u32) };
    (look, u32::from_le_bytes([look[4], look[5], look[6], look[7]]))
}

/// Non-blocking outfit file request (`OUTFIT_REQUEST`, `+0x27993d0`). Safe inside the `APPLY_OUTFIT` hook:
/// unlike `LOAD_LOOK` (`+0x5bafa20`), it never calls blocking `0x59634c0(0x1f)` which trips `int3` at `+0x9d9c1f`
/// when the global streaming scratch buffer lock `[+0x764b400]+0xc` is already held (e.g. item-wheel mask removal).
fn request_look_async(state: u32) {
    type OutfitRequest = unsafe extern "win64" fn(u32, i32, *const u64, *const u64) -> bool;
    let (done, failed) = ([0u64; 4], [0u64; 4]);
    unsafe {
        let f: OutfitRequest = std::mem::transmute(at(OUTFIT_REQUEST));
        let _ = crate::guard::guarded(|| f(state, OWNER_SCRIPT, done.as_ptr(), failed.as_ptr()));
    }
}

#[repr(C, align(16))]
struct Align16<const N: usize>([u8; N]);

fn key_of(look: usize) -> Option<Align16<16>> {
    if look < 0x1_0000 || !ready() {
        return None;
    }
    let mut key = Align16([0u8; 16]);
    mem::bytes(look, &mut key.0[..12]).then_some(key)
}

/// Non-blocking, fault-guarded look asset request (`RequestMetaPedAsset`, `+0x007a_0e80`).
/// Replaces blocking `LOAD_LOOK` (`+0x05ba_fa20`), which trips `int3` (`0x80000003`) when the streaming scratch buffer
/// lock is held.
fn ask_files(look: usize) {
    let Some(key) = key_of(look) else { return };
    let mut out = Align16([0u8; 32]);
    let pos = Align16([0u8; 16]);
    let (done, failed) = (Align16([0u8; 32]), Align16([0u8; 32]));
    type RequestMetaPedAsset = unsafe extern "win64" fn(*mut u8, *const u8, u32, *const u8, *const u8, *const u8);
    // SAFETY: RequestMetaPedAsset with aligned local key, zeroed position and delegate blocks; fault-guarded.
    let f: RequestMetaPedAsset = unsafe { std::mem::transmute(at(REQUEST_METAPED_ASSET)) };
    let _ = crate::guard::guarded(|| unsafe {
        f(out.0.as_mut_ptr(), key.0.as_ptr(), 0, pos.0.as_ptr(), done.0.as_ptr(), failed.0.as_ptr());
    });
}

/// Whether the look's files are currently resident (`IsResident`, `+0x019e_4dd0`), fault-guarded.
fn is_resident(look: usize) -> bool {
    let Some(key) = key_of(look) else { return false };
    type IsResident = unsafe extern "win64" fn(*const u8) -> u8;
    // SAFETY: IsResident reading our aligned copy of the 12-byte look key; fault-guarded.
    let f: IsResident = unsafe { std::mem::transmute(at(IS_RESIDENT)) };
    crate::guard::guarded(|| unsafe { f(key.0.as_ptr()) }).is_ok_and(|r| r != 0)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RetryAction {
    Wait,
    ReAsk,
    Dress,
    Done,
}

/// Decides what the every-frame dress retry does given remaining ticks `left`, residency of the target look,
/// and whether residency had already been seen on an earlier retry tick.
/// The first tick a look becomes resident always dresses immediately; subsequent retries throttle to every 5 ticks.
fn retry_action(left: usize, resident: bool, first_resident: bool) -> RetryAction {
    if left == 0 {
        RetryAction::Done
    } else if resident {
        if first_resident || left == DRESS_RETRY_TICKS - 1 || left % 5 == 0 {
            RetryAction::Dress
        } else {
            RetryAction::Wait
        }
    } else if left % 30 == 0 {
        RetryAction::ReAsk
    } else if left % 10 == 0 {
        RetryAction::Dress
    } else {
        RetryAction::Wait
    }
}

impl Lead {
    /// The lead's own model, once the title's model map has it: its record, its number, and
    /// its own default look.
    fn known(&self) -> bool {
        if self.record.load(Relaxed) != 0 {
            return true;
        }
        let Some(own) = lookup(settings::LEAD_KEYS[self.index]) else {
            return false;
        };
        if self.busy.swap(true, Relaxed) {
            return false;
        }
        if self.record.load(Relaxed) == 0 {
            let look: &'static mut [u8; 16] = Box::leak(Box::new(look_of(own.number, 0).0));
            self.own_look.store(look.as_ptr() as usize, Relaxed);
            self.number.store(own.number as usize, Relaxed);
            self.record.store(own.record, Relaxed);
        }
        self.busy.store(false, Relaxed);
        true
    }

    /// Whether the lead is to wear another character now, and that character's look is taken.
    fn wearing(&self) -> bool {
        let key = settings::character(self.index).key;
        // owner 12-13 crash (Apply Vicki; the 2 s retry): `known` and `take` call game code, which needs the title's
        // thread block (GS base); other threads only read the last answer
        if !on_game_thread() {
            return self.record.load(Relaxed) != 0 && self.taken(key);
        }
        if key == 0 || settings::restore() || !self.known() {
            return false;
        }
        if self.other.load(Relaxed) == key {
            // owner 12-13 (spawned as Lucia, not Mandy): a character whose looks were not loaded yet when first taken
            // ("has no looks of its own") is taken again every 2 s instead of being given up for the session
            if self.status.load(Relaxed) != NO_LOOKS || !retry_due(self.index) {
                return self.status.load(Relaxed) == READY;
            }
        }
        if self.busy.swap(true, Relaxed) {
            return false;
        }
        let taken = self.take(key);
        self.busy.store(false, Relaxed);
        taken
    }

    fn taken(&self, key: u64) -> bool {
        key != 0 && !settings::restore() && self.other.load(Relaxed) == key && self.status.load(Relaxed) == READY
    }

    /// Takes the character of `key`: counts its looks, takes the one asked for into our 16
    /// bytes, and has the title load that look's files for the lead's model.
    fn take(&self, key: u64) -> bool {
        let who = settings::character(self.index).name;
        self.other_number.store(NO_MODEL as usize, Relaxed);
        self.other_record.store(0, Relaxed);
        let Some(other) = lookup(key) else {
            self.looks.store(0, Relaxed);
            self.status.store(NOT_FOUND, Relaxed);
            self.other.store(key, Relaxed);
            say(format_args!("{} wears: {who} (key {key:#018x}) is not among the title's models: left as the title has them", self.name));
            return false;
        };
        let (filed, count) = own_looks(&other);
        if count == 0 {
            let again = self.other.load(Relaxed) == key && self.status.load(Relaxed) == NO_LOOKS;
            self.looks.store(0, Relaxed);
            self.status.store(NO_LOOKS, Relaxed);
            self.other.store(key, Relaxed);
            if !again { say(format_args!(
                "{} wears: {who} (model {}) has no looks of its own (filed under {filed:#010x}): cannot be worn, left as the title has them (tried again every 2 s)",
                self.name, other.number
            )); }
            return false;
        }
        let (index, new, skin, _) = self.choose(other.number, count, filed);
        self.wear(&new, skin);
        self.filed.store(filed as usize, Relaxed);
        self.looks.store(count, Relaxed);
        // `loaded` is left as it is: the files are asked for again when the lead's ped is
        // built this session, as the built-in mod and alpha 4.0 did.
        self.other_number.store(other.number as usize, Relaxed);
        self.other_record.store(other.record, Relaxed);
        self.stand_in_asked.store(false, Relaxed);
        self.status.store(READY, Relaxed);
        self.other.store(key, Relaxed);
        say(format_args!(
            "{} wears: peds of {}'s model {} (record {:#x}) are dressed as {who} in {:02x?} (model {}, look {index} of {count}); its files were asked for",
            self.name,
            self.name,
            self.number.load(Relaxed),
            self.record.load(Relaxed),
            &new[..12],
            other.number
        ));
        true
    }

    /// Asks the title to dress the player (if a ped of this lead's model) in `look` at once.
    fn dress_player(&self, look: usize, what: &str) -> bool {
        if look < 0x1_0000 {
            return false;
        }
        let player = local_player();
        let model = mem::u64(player as usize + 0x20);
        let theirs = self.body_theirs() && model == Some(self.other_record.load(Relaxed) as u64);
        if player == 0 || (model != Some(self.record.load(Relaxed) as u64) && !theirs) {
            if crate::model_swap::busy() || crate::model_swap::playing_other() {
                return false;
            }
            say(format_args!("  the player is not {} now: it shows when the title next dresses them", self.name));
            return true;
        }
        // SAFETY: two of the title's routines with the arguments its own code gives them.
        let (record_of, dress): (OutfitRecordOf, Dress) = unsafe { (std::mem::transmute(at(OUTFIT_RECORD_OF)), std::mem::transmute(at(DRESS))) };
        // SAFETY: as above, on the title's own thread, fault-guarded.
        let Ok(record) = crate::guard::guarded(|| unsafe { record_of(look as *const u8) } as usize) else {
            say(format_args!("  outfit record lookup of {what} faulted: will retry"));
            return false;
        };
        let Some(token) = mem::u64(record + 0x3d8).filter(|_| record >= 0x1_0000) else {
            say(format_args!("  the outfit record of {what} was not found: it shows when the title next dresses them"));
            return false;
        };
        let (b0, b1) = (Align16([0u8; 32]), Align16([0u8; 32]));
        // SAFETY: as above; the blocks are ours, 16-byte aligned and empty, fault-guarded.
        let Ok(done) = crate::guard::guarded(|| unsafe { dress(player, look as *const u8, 2, token, b0.0.as_ptr(), b1.0.as_ptr()) }) else {
            say(format_args!("  dressing the player's ped at {player:#x} in {what} faulted: will retry"));
            return false;
        };
        say(format_args!("  the title was asked to dress the player's ped at {player:#x} in {what}: {}", if done != 0 { "taken" } else { "refused" }));
        if done != 0 && crate::preview_copy::WANT.load(Relaxed) {
            crate::coll_dress::mark_player_pairs_stale();
            crate::fitting::rebase();
        }
        done != 0
    }

    /// After a change of the character or of the look, or the mod turned on: the look asked
    /// for is taken into the same 16 bytes, its files asked for, and the player dressed in it.
    fn put_on(&self) {
        if !self.wearing() {
            return;
        }
        let Some(other) = lookup(self.other.load(Relaxed)) else {
            return;
        };
        let filed = self.filed.load(Relaxed) as u32;
        let (index, new, skin, under) = self.choose(other.number, self.looks.load(Relaxed).max(1), filed);
        if under != filed {
            say(format_args!("{} wears: {} has no look {index}: the look stays as it is", self.name, settings::character(self.index).name));
            return;
        }
        let look = self.wear(&new, skin);
        say(format_args!(
            "{} wears: the look is now {:02x?} ({}, look {index}{})",
            self.name,
            &new[..12],
            settings::character(self.index).name,
            if skin { ", the base skin" } else { "" }
        ));
        // Assets are requested asynchronously, so retry in `tick()` until resident and taken.
        self.dress_now(look, if skin { "the base skin" } else { "the other look" }, false);
    }

    fn dress_now(&self, look: usize, what: &str, own: bool) {
        let dressed = is_resident(look) && self.dress_player(look, what);
        self.retry_own.store(own, Relaxed);
        self.retry_seen_res.store(false, Relaxed);
        self.dress_retry.store(if dressed { 0 } else { DRESS_RETRY_TICKS }, Relaxed);
    }

    fn choose(&self, number: u32, count: usize, filed: u32) -> (usize, [u8; 16], bool, u32) {
        // The look asked for: one of the character's own, or the one the mod adds after them
        // (Vicki's base skin); if that cannot be made, her last look.
        let asked = settings::look(self.index).min(count - 1 + extra_looks(self.index));
        if asked == count {
            if let Some(made) = self.base_skin(number, count, filed) {
                return (count, made, true, filed);
            }
        }
        let index = asked.min(count - 1);
        let (new, under) = look_of(number, index);
        (index, new, false, under)
    }

    fn wear(&self, new: &[u8; 16], skin: bool) -> usize {
        let look = put(&self.look, new);
        self.skin_worn.store(skin, Relaxed);
        if !skin {
            ask_files(look);
            self.note_pieces(look);
        }
        look
    }

    /// The look whose files the worn look needs: itself, or for the base skin the character's
    /// last look (the base skin is that look with pieces left out).
    fn files_look(&self) -> usize {
        if self.skin_worn.load(Relaxed) { self.skin_files.load(Relaxed) } else { self.look.load(Relaxed) }
    }

    /// Vicki's base skin (see [`BASE_SKIN_OFF`]): her last look's pieces without the five, put
    /// together by the title's composer in a state of ours, which the look lives in until it is
    /// made again. `None`: it could not be made now.
    fn base_skin(&self, number: u32, count: usize, filed: u32) -> Option<[u8; 16]> {
        let who = settings::character(self.index).name;
        let (last, _) = look_of(number, count - 1);
        let files = put(&self.skin_files, &last);
        ask_files(files);
        let Some(whole) = look_pieces(files as u64).filter(|p| !p.is_empty()) else {
            say(format_args!("{} wears: {who}'s base skin: the pieces of look {} could not be read: not made", self.name, count - 1));
            return None;
        };
        let pieces: Pieces = whole.iter().filter(|p| !BASE_SKIN_OFF.contains(&p.0)).copied().collect();
        let c = composer();
        let stale = self.skin_stale.swap(false, Relaxed);
        let mut made = None;
        // SAFETY: on the title's own thread, under the title's lock for its composer, with a state
        // that is ours; every call including lock/unlock is fault-guarded.
        let _ = c.locked(|| {
            let _ = crate::guard::guarded(|| unsafe {
                let mut state = self.skin_state.load(Relaxed) as u32;
                if state != 0 && stale {
                    // The state of the session before is given back first.
                    c.drop_state(state);
                    state = 0;
                    self.skin_state.store(0, Relaxed);
                }
                if state == 0 {
                    state = c.new_state().unwrap_or(0);
                    self.skin_state.store(state as usize, Relaxed);
                }
                if state != 0 {
                    made = c.make_look(state, &pieces, filed ^ 0x5a5a_0015);
                }
            });
        });
        say(format_args!(
            "{} wears: {who}'s base skin: look {} has {} pieces, {} left out, {} put together: {}",
            self.name,
            count - 1,
            whole.len(),
            whole.len() - pieces.len(),
            pieces.len(),
            match made {
                Some(out) => format!("the look made is {:02x?}", &out[..12]),
                None => "no look came of it".to_string(),
            }
        ));
        let made = made?;
        if let Ok(mut held) = self.wearing_pieces.try_lock() {
            *held = pieces;
        }
        self.skin_made.store(true, Relaxed);
        Some(made)
    }

    /// In a new session the base skin's look is gone with the session before: made again at
    /// the first request to dress or build a ped, into the same 16 bytes.
    fn skin_again(&self) {
        if !self.skin_worn.load(Relaxed) || self.skin_made.load(Relaxed) {
            return;
        }
        let key = settings::character(self.index).key;
        if !self.taken(key) {
            return;
        }
        let Some(other) = lookup(key) else {
            return;
        };
        // Tried once a session: if it cannot be made, the look of the session before stays in
        // the 16 bytes and the guard decides.
        self.skin_made.store(true, Relaxed);
        if let Some(made) = self.base_skin(other.number, self.looks.load(Relaxed).max(1), self.filed.load(Relaxed) as u32) {
            put(&self.look, &made);
        }
    }

    /// The lead as the title has them again, at once: dressed in their own default look.
    fn take_off(&self) {
        let own = self.own_look.load(Relaxed);
        if !self.known() || own == 0 {
            return;
        }
        ask_files(own);
        self.dress_now(own, "their own default look", true);
    }

    /// Has the title load the look's files for the lead's model if this session has not yet.
    fn files_this_session(&self, look: u64) {
        if self.loaded.swap(true, Relaxed) || look == 0 {
            return;
        }
        let files = if look as usize == self.look.load(Relaxed) { self.files_look() } else { look as usize };
        ask_files(files);
        say(format_args!("{} wears: a new session: the look's files were asked for again", self.name));
    }

    /// The look to put on in place of `appearance`, if any.
    fn worn(&self, appearance: u64) -> Option<u64> {
        self.worn_under(appearance, settings::wardrobe(self.index))
    }

    /// How many times in a row the title has now asked for the outfit at `appearance`, which is
    /// about to be replaced because the wardrobe is OFF; 0 for a request that does not count.
    /// From `INSIST_TIMES` on the title is taken to insist (`dress_called` then answers "done").
    ///
    /// Reported 2026-12-07 (alpha 1.4 on another build of the runtime, Lucia as Vicki, wardrobe
    /// OFF, some way into the story): the title asked to dress the lead in an outfit it had put
    /// together itself about twice a second without end, 2,802 times in half an hour, one outfit
    /// every 460 ms or two in turn. Each was answered with the look picked in F5, so the lead was
    /// dressed anew twice a second: a constant flicker. With the wardrobe ON the same outfit was
    /// left alone and the title stopped asking after a few more. So the title asks again for as
    /// long as the lead does not wear what it asked for; why it does so there and not in our own
    /// games is not known.
    ///
    /// Only an outfit the wardrobe ON would leave alone counts: one with a body to show that is
    /// not Lucia's own. Such an outfit asked for `INSIST_TIMES` times, each within `INSIST_GAP`
    /// of the time before and each replaced, is the title insisting.
    ///
    /// Test 1 (2026-12-07) switched the wardrobe ON at that point: the flicker stopped 9 times of
    /// 9, and the lead then wore the title's outfit, which was the look picked in F5 with one to
    /// three pieces exchanged, one of them the same every time (c3a087dc:69b66474, "back to
    /// orange bikini"): the title puts one clothing piece onto whatever the lead wears and asks
    /// until the lead wears it.
    fn insisted(&self, appearance: u64) -> u32 {
        if !self.wearing() || settings::wardrobe(self.index) != Wardrobe::Off || !mem::u8(appearance as usize + 8).is_some_and(|k| k & 0xf == 3) {
            return 0;
        }
        let Some(filed) = mem::u32(appearance as usize + 4) else {
            return 0;
        };
        // What the menu's ON is for this lead.
        let on = if self.index == 0 { Wardrobe::Auto } else { Wardrobe::On };
        if self.worn_under(appearance, on).is_some() {
            return 0;
        }
        let now = std::time::Instant::now();
        let Ok(mut all) = INSIST.try_lock() else {
            return 0;
        };
        let seen = &mut all[self.index];
        seen.retain(|(_, when, _)| now.duration_since(*when) < INSIST_GAP);
        match seen.iter_mut().find(|(f, _, _)| *f == filed) {
            Some(entry) => {
                entry.1 = now;
                entry.2 = entry.2.saturating_add(1);
                entry.2
            }
            None => {
                if seen.len() < 16 {
                    seen.push((filed, now, 1));
                }
                1
            }
        }
    }

    /// What the outfit at `appearance` has that the worn look has not, and the other way round:
    /// for the log, when the title insists on it.
    fn against_worn(&self, appearance: u64) -> String {
        let text = |list: Vec<&(u32, u32)>| list.iter().map(|(c, w)| format!("{c:08x}:{w:08x}")).collect::<Vec<_>>().join(" ");
        match (look_pieces(appearance), look_pieces(self.look.load(Relaxed) as u64)) {
            (Some(theirs), Some(ours)) => format!(
                "it has, and the outfit picked in F5 has not: [{}]; the outfit picked in F5 has, and it has not: [{}]",
                text(theirs.iter().filter(|p| !ours.contains(p)).collect()),
                text(ours.iter().filter(|p| !theirs.contains(p)).collect())
            ),
            _ => "its pieces could not be read".to_string(),
        }
    }

    /// `worn` with the wardrobe as `mode`.
    fn worn_under(&self, appearance: u64, mode: Wardrobe) -> Option<u64> {
        if appearance < 0x1_0000 {
            return None;
        }
        let filed = mem::u32(appearance as usize + 4)?;
        let composed = mem::u8(appearance as usize + 8).is_some_and(|k| k & 0xf == 3);
        if !self.wearing() {
            // The way back. Lucia's: a composed outfit that holds none of her own body (made
            // while she wore another character) is replaced by her own default look.
            //
            // Only once the lead has played as someone else (`settings::swapped`). Until then
            // nothing is read and nothing replaced: the title also makes outfits of Lucia's own
            // with only her head in them (20 of the 39 pieces of the whole one in the report of
            // 2026-12-06), and those hold none of the body parts either. And never one whose
            // pieces are all part of an outfit of hers seen this session with her body in it.
            //
            // Jason's (since alpha 1.4): he had none, and a save made while he played as Raul,
            // loaded with Jason as himself, showed him invisible (2026-12-06: the outfit on
            // record no longer fits him). There is no list of his body parts, so the outfit is
            // weighed against his own default look.
            let own = self.own_look.load(Relaxed) as u64;
            if !composed || own == 0 || !settings::swapped(self.index) {
                return None;
            }
            let pieces = look_pieces(appearance)?;
            if self.index == 0 {
                if lucias_body(&pieces) || part_of_hers(&pieces) {
                    return None;
                }
                return Some(own);
            }
            // Seen 2026-12-06 on the save itself: the outfit the title puts together for Jason
            // as himself after he played as Raul holds 13 pieces, 7 of the 37 of his own default
            // look: his hair and clothes with no body under them. The same guard as for a worn
            // look: under two thirds of his own look's pieces, and his own default look is put
            // on in its place.
            let whole = look_pieces(own)?;
            let held = whole.iter().filter(|p| pieces.contains(p)).count();
            let bodiless = !whole.is_empty() && held * 3 < whole.len() * 2;
            if let Some(id) = first_time(appearance, filed) {
                say(format_args!(
                    "{} wears: the title's outfit id {id:#010x} filed {filed:#010x} ({} pieces) holds {held} of his own default look's {}: {}",
                    self.name,
                    pieces.len(),
                    whole.len(),
                    if bodiless { "no body in it, his own default look is put on in its place" } else { "left as it is" }
                ));
            }
            return bodiless.then_some(own);
        }
        // The worn look itself, asked for again (the title copies a ped's look to another ped,
        // and the base skin is a composed look of our own): never replaced.
        let ours = self.look.load(Relaxed);
        if ours != 0 && mem::u64(appearance as usize).is_some() && mem::u64(appearance as usize) == mem::u64(ours) {
            return None;
        }
        // Test 12: an outfit of the title's with exactly the pieces of the look the lead wears is
        // that look, put together by the title itself (a state finished with only its base):
        // left as it is, also with the wardrobe OFF.
        // Test 16: "exactly" was one piece too strict. For looks 13 and 14 the title's own
        // outfit held every piece of the worn look and one more, 18cd978d, which the title adds
        // by itself (it goes with the heels b9871841: their neighbour in the outfit's records)
        // and which the look as the wardrobe file lists it does not name. So: every piece of
        // the worn look, and at most four more.
        //
        // Test 17: back to "exactly". The one more piece was Lucia's own tank top (18cd978d,
        // tanktops/garment in our table of her wardrobe): the title covers a bare chest by
        // itself, and with "at most four more" allowed, looks 13, 14 and the base skin came out
        // dressed. Such pieces are now kept out of the state as it is put together
        // (`piece_added`, `KEPT_STATE`), so the title's outfit is the worn look to the piece.
        if composed && mode == Wardrobe::Off && self.same_as_worn(appearance) {
            return None;
        }
        if composed {
            if mode != Wardrobe::Off {
                let pieces = look_pieces(appearance);
                // Lucia's own body in it: put together from nothing for Lucia herself.
                let hers = self.index == 0 && pieces.as_ref().is_some_and(|p| lucias_body(p));
                // The guard: an outfit of the title's that holds neither Lucia's own body nor
                // at least half of the pieces of the look the lead wears has no body to show
                // (seen 2026-12-05: 20 to 23 pieces, drawn as floating clothes). It is not let
                // through; the worn look is put on in its place.
                let (held, of) = pieces.as_ref().map_or((0, 0), |p| self.of_worn(p));
                // Two thirds since alpha 1.1 (0.6.2 had three quarters, 0.5.1 a half). Every
                // outfit seen without a body held 60% of the worn look's pieces or fewer (21 of
                // Vicki's 35, 15 of Raul's 26), every whole one 77% or more (27 of 35, with the
                // save's clothes in place of some of hers): two thirds leaves room both ways.
                // With the files asked for early (`ready_early`) the title should no longer
                // hand such an outfit over at a load at all; this stays for what is left.
                // Villain Wear (owner 12-12 r19b): the owner's own saved outfit over the look (Villain Wear's
                // villain-wear-appearance.txt) is whole even below two thirds of the look: let through, so it goes on
                // as the title dresses the lead and no default look shows first.
                let owners = pieces.as_ref().is_some_and(|p| owners_outfit(self.index, p));
                let bodiless = pieces.is_some() && of > 0 && !hers && !owners && held * 3 < of * 2;
                let through = owners || match mode {
                    Wardrobe::On => !bodiless,
                    _ => !hers && !bodiless,
                };
                if through {
                    return None;
                }
                if bodiless {
                    if let Some(id) = first_time(appearance, filed) {
                        say(format_args!(
                            "{} wears: the title's outfit id {id:#010x} filed {filed:#010x} holds no body ({held} of the worn look's {of} pieces): the worn look is put on in its place",
                            self.name
                        ));
                    }
                }
            }
        }
        // A look of kind 1 is one piece the title adds on top of what the ped wears, not an
        // outfit: its id and filed hash are the piece's component and variant (read on
        // 2026-12-06: c23382aa:79928467 and ee2e4ae4:79928467 while a stash bag was carried,
        // asked for some ten times a second; b991af9e:44e21c90 after a grenade, 2026-12-02).
        // It is left to the title. Every version up to alpha 1.1 put the whole worn look in its
        // place: the bag's straps did not show, and a lead in an outfit of the title's wardrobe
        // was back in the character's plain look and hair ("picking up a bag or using
        // parachute/body armour causes the clothes to change back", reported 2026-12-06).
        if mem::u8(appearance as usize + 8).is_some_and(|k| k & 0xf == 1) {
            if let Some(id) = first_time(appearance, filed) {
                say(format_args!("{} wears: a piece the title adds by itself ({id:08x}:{filed:08x}, a look of kind 1) is left to the title", self.name));
            }
            return None;
        }
        (filed as usize != self.filed.load(Relaxed)).then(|| self.look.load(Relaxed) as u64)
    }

    /// EXPERIMENTAL (alpha 1.5), "body: theirs": whether this lead is to be built from the
    /// character's own model, skeleton and all, where otherwise the lead keeps their own model
    /// and wears the character's look. Asked for the other kind (a man for Lucia, a woman for
    /// Jason): on the lead's own skeleton such a look has stretched hands (2026-12-07). What it
    /// costs is not known yet; expected: the title's wardrobe does not fit (every outfit it
    /// puts together is replaced by the look picked), and what the title does by the lead's
    /// model may not happen. Takes effect when the ped is next built (a load). No side effects.
    fn body_theirs(&self) -> bool {
        let cfg = settings::current();
        let s = &cfg.menu.leads[self.index];
        let key = s.who.key;
        s.body
            // Never the other lead's model: a ped of it is that lead's.
            && !settings::LEAD_KEYS.contains(&key)
            && self.taken(key)
            && self.other_number.load(Relaxed) != NO_MODEL as usize
    }

    /// "Body: theirs": the look to put on a ped of the character's model in place of
    /// `appearance`: the look picked, unless what is asked for is that look, one of the
    /// character's own ordinary looks (the title's own ped of that character keeps its looks),
    /// or a single piece the title adds.
    fn body_worn(&self, appearance: u64) -> Option<u64> {
        let look = self.look.load(Relaxed) as u64;
        if look == 0 || appearance < 0x1_0000 {
            return None;
        }
        if mem::u64(appearance as usize) == mem::u64(look as usize) {
            return None;
        }
        let kind = mem::u8(appearance as usize + 8)? & 0xf;
        let filed = mem::u32(appearance as usize + 4)?;
        if kind == 1 || (kind == 4 && filed as usize == self.filed.load(Relaxed)) {
            return None;
        }
        // Test 26 (2026-12-09): a story script that re-dresses the lead over and over (the pendant
        // loop) made the lead flicker with Body: Theirs, with the wardrobe on or off: this path
        // replaced every outfit. Now as on the lead's own body: with the wardrobe on, the title's
        // composed outfits go on; with it off, an outfit the title composed that already is the
        // picked look piece for piece (what test 18's fit at the merge makes of it) is left alone.
        // Test 29: the wardrobe setting is not followed here any more: the title's own wardrobe
        // outfits are made of the lead's clothing, which does not fit another model (the user saw
        // Jason on Raul's body invisible with the wardrobe on, 2026-12-09). On a character's own
        // body the lead always wears the character's outfits; only the no-flicker rule stays.
        if kind == 3 && self.same_as_worn(appearance) {
            return None;
        }
        Some(look)
    }

    /// "Body: theirs": has the title load the look's files for the character's own model, once
    /// a session.
    fn body_files(&self) {
        if self.body_asked.swap(true, Relaxed) {
            return;
        }
        ask_files(self.files_look());
        say(format_args!(
            "{} wears: body: theirs (experimental): the look's files were asked for, for {}'s own model {}",
            self.name,
            settings::character(self.index).name,
            self.other_number.load(Relaxed)
        ));
    }
    /// "Swap places" (alpha 1.3): whether peds of the character this lead plays as are to be
    /// shown as the lead. No side effects: the character is taken elsewhere. Seen working on
    /// 2026-12-06 for Vicki (chapter 2) and Mandy (chapter 1), also while Jason was played:
    /// the title built and dressed the character's ped in one of its ordinary looks, and with
    /// the lead's own default look in its place the ped showed as Lucia.
    fn played(&self) -> bool {
        let cfg = settings::current();
        let s = &cfg.menu.leads[self.index];
        cfg.places && !s.body && self.taken(s.who.key)
    }

    /// "Swap places": the look to put on a ped of the character this lead plays as, in place of
    /// `appearance`: the lead's own default look. Only one of a model's ordinary looks (kind 4)
    /// is replaced, and never the lead's own look again; an outfit the title composed (kind 3)
    /// and a single piece it adds (kind 1) are left as they are.
    fn stand_in(&self, appearance: u64) -> Option<u64> {
        let own = self.own_look.load(Relaxed) as u64;
        if own == 0 || appearance < 0x1_0000 {
            return None;
        }
        if mem::u8(appearance as usize + 8)? & 0xf != 4 || mem::u32(appearance as usize + 4)? == mem::u32(own as usize + 4)? {
            return None;
        }
        Some(own)
    }

    /// "Swap places": has the title load the lead's own look's files for the character's model,
    /// once a session.
    fn stand_in_files(&self) {
        let (number, own) = (self.other_number.load(Relaxed), self.own_look.load(Relaxed));
        if number == NO_MODEL as usize || own == 0 || self.stand_in_asked.swap(true, Relaxed) {
            return;
        }
        ask_files(own);
        say(format_args!(
            "swap places: {}'s own look's files were asked for, for {}'s model {number}",
            self.name,
            settings::character(self.index).name
        ));
    }

    fn same_as_worn(&self, appearance: u64) -> bool {
        look_pieces(appearance).is_some_and(|pieces| {
            let (held, of) = self.of_worn(&pieces);
            of > 0 && held == of && pieces.len() == of
        })
    }

    /// How many pieces of the look the lead wears `pieces` holds, and how many that look has.
    fn of_worn(&self, pieces: &[(u32, u32)]) -> (usize, usize) {
        match self.wearing_pieces.try_lock() {
            Ok(worn) => (worn.iter().filter(|p| pieces.contains(p)).count(), worn.len()),
            Err(_) => (0, 0),
        }
    }

    /// Reads the pieces of the look the lead now wears, for the guard, and writes them down.
    fn note_pieces(&self, look: usize) {
        let pieces = look_pieces(look as u64).unwrap_or_default();
        if let Ok(mut held) = self.wearing_pieces.try_lock() {
            *held = pieces;
        }
    }
}
/// The lead whose model record is `record`, if the title's map has that lead yet.
fn lead_of_record(record: u64) -> Option<&'static Lead> {
    LEADS.iter().find(|l| l.known() && l.record.load(Relaxed) as u64 == record)
}

static PLACES_SAID: AtomicU64 = AtomicU64::new(0);

/// "Swap places": a ped of the character a lead plays as is dressed (`ped` its address) or built
/// (`ped` 0): the appearance in `rdx` is replaced by the lead's own default look where
/// [`Lead::stand_in`] says so. Every request is written down, the first 3000 of a run.
fn swap_in(lead: &Lead, regs: &mut Regs, what: &str, ped: u64) {
    let appearance = regs.rdx;
    let stand_in = lead.stand_in(appearance);
    if stand_in.is_some() {
        lead.stand_in_files();
    }
    if PLACES_SAID.fetch_add(1, Relaxed) < 3000 {
        let who = settings::character(lead.index).name;
        if appearance < 0x1_0000 {
            say(format_args!("swap places: a ped of {who}'s model is {what} with no look given: left as it is (ped {ped:#x})"));
        } else {
            say(format_args!(
                "swap places: a ped of {who}'s model is {what} {} (look id {:#010x} filed {:#010x} kind {:#010x}; ped {ped:#x}; asked from game+{:#x})",
                if stand_in.is_some() { format!("as {}, in {}'s own default look", lead.name, lead.name) } else { "in a look left as it is".to_string() },
                mem::u32(appearance as usize).unwrap_or(0),
                mem::u32(appearance as usize + 4).unwrap_or(0),
                mem::u32(appearance as usize + 8).unwrap_or(0),
                regs.ret.wrapping_sub(BASE.load(Relaxed) as u64)
            ));
        }
    }
    if let Some(own) = stand_in {
        regs.rdx = own;
    }
}

/// Whether `pieces` hold one of Lucia's own body parts.
fn lucias_body(pieces: &[(u32, u32)]) -> bool {
    pieces.iter().any(|(component, _)| LUCIA_BODY.contains(component))
}

/// Whether every one of `pieces` is in an outfit read this session that holds Lucia's own body:
/// a part of her own outfit (her head alone, for one), not an outfit made as someone else.
fn part_of_hers(pieces: &[(u32, u32)]) -> bool {
    let Ok(seen) = PIECES_SEEN.try_lock() else {
        return false;
    };
    seen.iter().any(|(_, whole)| whole.as_ref().is_some_and(|w| lucias_body(w) && pieces.iter().all(|p| w.contains(p))))
}

fn first_time(appearance: u64, filed: u32) -> Option<u32> {
    let id = mem::u32(appearance as usize).unwrap_or(0);
    let mut said = GUARDED.try_lock().ok()?;
    (!said.contains(&(id, filed)) && said.len() < 4096).then(|| {
        said.push((id, filed));
        id
    })
}

/// A look's pieces as text for the log: `component:wardrobe` in hex.
fn shown(pieces: &[(u32, u32)]) -> String {
    pieces.iter().map(|(c, w)| format!("{c:08x}:{w:08x}")).collect::<Vec<_>>().join(" ")
}

/// Whether the title's image is located (every routine below is at an offset from it).
pub(crate) fn ready() -> bool {
    BASE.load(Relaxed) != 0
}

/// The title's image for the look calls below, without any hook (Villain Wear's Outfits reader with the built-in swap
/// off or its hooks refused: `install` alone sets it otherwise). Only the hooks use BASE besides these calls, and they
/// run only once placed.
pub(crate) fn locate(base: usize) {
    if base != 0 {
        let _ = BASE.compare_exchange(0, base, Relaxed, Relaxed);
    }
}

/// [`look_of`], fault-guarded: the 16 bytes of a model's look `index` (Villain Wear's Outfits reader).
pub(crate) fn look_key(number: u32, index: usize) -> Result<[u8; 16], String> {
    if !ready() {
        return Err("the title is not located yet".into());
    }
    crate::guard::guarded(|| look_of(number, index).0).map_err(|f| format!("DEFAULT_LOOK code {:#010x} at {:#x}", f.code, f.address))
}

/// The pieces of the 16-byte look at `asked`, through the title's composer under its lock (a state of our own,
/// emptied, the look added, its entry read: the count at `+0x4c`, the pairs behind `+0x50`; emptied and given back).
/// Each call is fault-guarded and the lock is always left once taken (Villain Wear 12-13: the one copy of these calls,
/// for this mod's dressing and Villain Wear's Outfits reader alike). Ok(None): no state free or no entry; Err: a call
/// faulted.
pub(crate) fn compose(asked: *const u8) -> Result<Option<Pieces>, String> {
    if !ready() {
        return Err("the title is not located yet".into());
    }
    let c = composer();
    let text = |what: &str, f: crate::guard::Fault| format!("{what} code {:#010x} at {:#x}", f.code, f.address);
    // SAFETY (every call): the lock is taken and left as the title's composing routine does, the state is ours until
    // given back; each call guarded on its own.
    c.locked(|| match crate::guard::guarded(|| unsafe { c.new_state() }) {
        Err(f) => Err(text("alloc", f)),
        Ok(Some(state)) => {
            let entry = crate::guard::guarded(|| unsafe {
                (c.clear)(state);
                (c.add_look)(state, asked, 0, 0);
                (c.entry_of)(state) as usize
            });
            // the state goes back even after a composer fault (a slot never given back is lost for the session)
            let out = match entry {
                Err(f) => Err(text("composer", f)),
                Ok(e) if e >= 0x1_0000 => Ok(entry_pieces(e, 128)),
                Ok(_) => Ok(None),
            };
            match crate::guard::guarded(|| unsafe { c.drop_state(state) }) {
                Err(f) if out.is_ok() => Err(text("release", f)),
                _ => out,
            }
        }
        Ok(None) => Ok(None),
    })
    .unwrap_or_else(|f| Err(text("lock", f)))
}

fn entry_pieces(entry: usize, most: u32) -> Option<Pieces> {
    let count = mem::u32(entry + 0x4c).filter(|n| *n <= most)?;
    let pairs = mem::u64(entry + 0x50)? as usize;
    (0..count as usize).map(|i| Some((mem::u32(pairs + i * 8)?, mem::u32(pairs + i * 8 + 4)?))).collect()
}

/// The pieces of the look at `asked` ({component, wardrobe} pairs), opened with the title's own
/// composer under its lock: a state of our own, emptied, the look added, its entry read (the
/// count at `+0x4c`, the pairs behind `+0x50`), the state emptied and given back. Kept for the
/// session by look id and filed hash, and written to the log the first time. `None`: the look
/// could not be read.
fn look_pieces(asked: u64) -> Option<Pieces> {
    let (Some(id), Some(filed)) = (mem::u32(asked as usize), mem::u32(asked as usize + 4)) else {
        return None;
    };
    if let Ok(seen) = PIECES_SEEN.try_lock() {
        if let Some((_, pieces)) = seen.iter().find(|s| s.0 == (id, filed)) {
            return pieces.clone();
        }
    }
    let pieces = match compose(asked as *const u8) {
        Ok(p) => p,
        Err(why) => {
            say(format_args!("pieces of look id {id:#010x} filed {filed:#010x}: a title call faulted ({why})"));
            None
        }
    };
    say(format_args!(
        "pieces of look id {id:#010x} filed {filed:#010x} kind {:#010x}: {}",
        mem::u32(asked as usize + 8).unwrap_or(0),
        match &pieces {
            Some(p) => format!("{} (Lucia's own body among them: {}): {}", p.len(), lucias_body(p), shown(p)),
            None => "could not be read".to_string(),
        }
    ));
    if should_cache_pieces(&pieces) {
        if let Ok(mut seen) = PIECES_SEEN.try_lock() {
            if seen.len() < 4096 {
                seen.push(((id, filed), pieces.clone()));
            }
        }
    }
    pieces
}

fn should_cache_pieces(pieces: &Option<Pieces>) -> bool {
    pieces.as_ref().is_some_and(|p| !p.is_empty())
}
/// The title's composer, as the base skin calls it (addresses read on 2026-12-02 and 03; the
/// test builds 0.5.3 to 0.5.6 made looks with it): a state is given (`alloc`) and given back
/// (`release`), emptied (`clear`), has one piece added (`add`); its entry (`entry_of`: the
/// look's 12 bytes at `+0`, the count of pieces at `+0x4c`, the pairs behind `+0x50`) is
/// recomputed (`recompute`) and made into a look (`make`). All under the title's lock for it.
struct Composer {
    alloc: unsafe extern "win64" fn(*mut u32, *mut u8, u8),
    release: unsafe extern "win64" fn(u32),
    clear: unsafe extern "win64" fn(u32),
    add: unsafe extern "win64" fn(*const u32, u32, u8, u8) -> u8,
    add_look: unsafe extern "win64" fn(u32, *const u8, u8, u32) -> u8,
    entry_of: unsafe extern "win64" fn(u32) -> u64,
    recompute: unsafe extern "win64" fn(u64),
    make: unsafe extern "win64" fn(*mut u8, u64, u8, *const u8, *const u8, *const u8),
    lock: unsafe extern "win64" fn(usize),
    unlock: unsafe extern "win64" fn(usize),
    the_lock: usize,
}

fn composer() -> Composer {
    // SAFETY: the title's routines named above, each with the signature read for it.
    unsafe {
        Composer {
            alloc: std::mem::transmute(at(0x01ad_8d40)),
            release: std::mem::transmute(at(0x01ad_8a70)),
            clear: std::mem::transmute(at(0x0277_50b0)),
            add: std::mem::transmute(at(ADD_PIECE)),
            add_look: std::mem::transmute(at(0x0277_5560)),
            entry_of: std::mem::transmute(at(0x0277_2490)),
            recompute: std::mem::transmute(at(0x0277_43b0)),
            make: std::mem::transmute(at(REQUEST_METAPED_ASSET)),
            lock: std::mem::transmute(at(0x0000_4b40)),
            unlock: std::mem::transmute(at(0x04d9_dab0)),
            the_lock: at(0x0789_5ab8),
        }
    }
}

impl Composer {
    fn locked<R>(&self, f: impl FnOnce() -> R) -> Result<R, crate::guard::Fault> {
        crate::guard::guarded(|| unsafe { (self.lock)(self.the_lock) })?;
        let out = f();
        let _ = crate::guard::guarded(|| unsafe { (self.unlock)(self.the_lock) });
        Ok(out)
    }

    unsafe fn new_state(&self) -> Option<u32> {
        let (mut state, mut reused) = (0u32, 0u8);
        unsafe { (self.alloc)(&mut state, &mut reused, 1) };
        (state != 0 && state != u32::MAX).then_some(state)
    }

    unsafe fn drop_state(&self, state: u32) {
        unsafe {
            (self.clear)(state);
            (self.release)(state);
        }
    }

    unsafe fn make_look(&self, state: u32, pieces: &[(u32, u32)], filed: u32) -> Option<[u8; 16]> {
        unsafe {
            (self.clear)(state);
            for piece in pieces {
                let pair = [piece.0, piece.1];
                (self.add)(pair.as_ptr(), state, 0, 0);
            }
            let entry = (self.entry_of)(state) as usize;
            if entry < 0x1_0000 || mem::u32(entry + 4).is_none() {
                return None;
            }
            if mem::u32(entry + 4) == Some(0) {
                ((entry + 4) as *mut u32).write_unaligned(filed);
            }
            (self.recompute)(entry as u64);
            let mut out = Align16([0u8; 16]);
            let (place, blocks) = (Align16([0u8; 16]), [[0u8; 32]; 2]);
            (self.make)(out.0.as_mut_ptr(), entry as u64, 1, place.0.as_ptr(), blocks[0].as_ptr(), blocks[1].as_ptr());
            (out.0[..8] != [0u8; 8]).then_some(out.0)
        }
    }
}

fn wears_said(lead: &Lead, what: &str, appearance: u64, ped: u64, asker: u64) {
    let n = WEARS_SAID.fetch_add(1, Relaxed);
    if n >= 20_000 {
        return;
    }
    say(format_args!(
        "{} wears: {what} (look id {:#010x} filed {:#010x} kind {:#010x}; ped {ped:#x}; asked from game+{:#x}; time {})",
        lead.name,
        mem::u32(appearance as usize).unwrap_or(0),
        mem::u32(appearance as usize + 4).unwrap_or(0),
        mem::u32(appearance as usize + 8).unwrap_or(0),
        asker.wrapping_sub(BASE.load(Relaxed) as u64),
        n + 1
    ));
}

/// The characters the leads wear are taken, and their looks' files asked for, at the first
/// request to dress or build ANY ped, not only one of a lead's own model. The built-in mod and
/// alpha 4.0 did so (their `wears_ready` ran before the ped was looked at); 0.5.0 to alpha 1.0
/// took a character when the lead's own ped was first built, and the title then put the save's
/// outfit together half a second later from a look not loaded yet: 13, then 20 of Vicki's 35
/// pieces, no body, the wardrobe's things lost (own tests of 2026-12-05: the same save gave 37
/// pieces under the built-in mod and alpha 4.0, 22 under alpha 1.0).
fn ready_early() {
    if settings::restore() {
        return;
    }
    for lead in &LEADS {
        let key = settings::character(lead.index).key;
        // Only once both models are in the title's map: `take` gives a character up for good
        // when it is not found.
        if key != 0 && lead.other.load(Relaxed) != key && lead.known() && lookup(key).is_some() {
            let _ = lead.wearing();
        }
        lead.skin_again();
    }
}

/// Any active or parked Villain Wear preview/parlor copy (`preview_copy::is_any_copy`): a clone of the lead, so it
/// has the lead's model, but Wear dresses it item by item; swapping those dresses for the played character's whole look
/// took every picked item off again (owner 12-13: every capture card failed item_not_worn).
fn is_preview_copy(ped: u64) -> bool {
    crate::preview_copy::is_our_ped(ped as usize)
}

/// Entry of the routine that dresses a ped that exists: `rcx` the ped, `rdx` the appearance.
unsafe extern "win64" fn outfit_entered(regs: *mut Regs) {
    if loading() {
        return;
    }
    let regs = unsafe { &mut *regs };
    if regs.rcx < 0x1_0000 {
        return;
    }
    ready_early();
    if is_preview_copy(regs.rcx) {
        return;
    }
    let record = mem::u64(regs.rcx as usize + 0x20);
    let Some(lead) = record.and_then(lead_of_record) else {
        // "Body: theirs": a ped of the character's own model, which the lead is built from.
        if let Some(lead) = record.and_then(|r| LEADS.iter().find(|l| l.body_theirs() && r != 0 && l.other_record.load(Relaxed) as u64 == r)) {
            if let Some(look) = lead.body_worn(regs.rdx) {
                lead.body_files();
                wears_said(lead, "body: theirs: dressed in the look picked", regs.rdx, regs.rcx, regs.ret);
                regs.rdx = look;
            }
            return;
        }
        // "Swap places": a ped of the character a lead plays as.
        if let Some(lead) = record.and_then(|r| LEADS.iter().find(|l| l.played() && r != 0 && l.other_record.load(Relaxed) as u64 == r)) {
            let ped = regs.rcx;
            swap_in(lead, regs, "dressed", ped);
        }
        return;
    };
    let wearing = lead.wearing();
    if !crate::player_wear::busy() {
        match lead.worn(regs.rdx) {
            Some(look) => {
                lead.files_this_session(look);
                wears_said(lead, if wearing { "dressed in the other look" } else { "dressed in their own default look" }, regs.rdx, regs.rcx, regs.ret);
                regs.rdx = look;
            }
            None if wearing => wears_said(lead, "dressed in a look left as it is", regs.rdx, regs.rcx, regs.ret),
            None => {}
        }
    } else if wearing {
        wears_said(lead, "dressed by Wear (left as it is)", regs.rdx, regs.rcx, regs.ret);
    }
    // Cutscene eyes (owner 12-13) + Lead-scope player eyes: swap the vanilla eye item for the private eye child
    // on cutscene clones of the player's model AND on the local player whenever Protagonist Swap is dressing them
    // or Lead-scope eye colour is active. Preview copy is already skipped above; partner lead is never dyed.
    if player_of(lead).is_some_and(|lp| regs.rcx != lp || wearing || lead_eyes()) {
        let ped = regs.rcx;
        eye_in(lead, regs, || format!("ped {ped:#x} of {}'s model is dressed", lead.name));
    }
}

fn loading() -> bool {
    crate::vise_link::save_loading(BASE.load(Relaxed))
}

fn lead_eyes() -> bool {
    !crate::eye_colour::is_global_scope() && crate::add_items::EYE_ON.load(Relaxed)
}

fn player_of(lead: &Lead) -> Option<u64> {
    let (lp, record) = (local_player(), lead.record.load(Relaxed) as u64);
    (lp >= 0x1_0000 && record >= 0x1_0000 && mem::u64(lp as usize + 0x20) == Some(record)).then_some(lp)
}

fn eye_in(lead: &Lead, regs: &mut Regs, who: impl FnOnce() -> String) {
    let Some(look) = eye_look(lead, regs.rdx) else { return };
    if EYE_LOOK_SAID.fetch_add(1, Relaxed) < 40 {
        say(format_args!(
            "eye colour: {} in look {:#010x} filed {:#010x} with the eye child in it (instead of look {:#010x})",
            who(),
            mem::u32(look as usize).unwrap_or(0),
            mem::u32(look as usize + 4).unwrap_or(0),
            mem::u32(regs.rdx as usize).unwrap_or(0)
        ));
    }
    regs.rdx = look;
}

/// Looks made for the cutscene eye: the asked look's (id, filed), the state of ours the made look lives in (0: the look
/// holds no eye item, nothing was made) and the 16 bytes of the made look.
static EYE_LOOKS: Mutex<Vec<((u32, u32), u32, usize)>> = Mutex::new(Vec::new());
static EYE_LOOK_SAID: AtomicU64 = AtomicU64::new(0);
/// States of ours kept for made looks at most; the oldest is given back first.
const EYE_LOOKS_MAX: usize = 6;

/// Releases every composer state held in `EYE_LOOKS` and `LEADS[*].skin_state` under the title's composer lock
/// (fault-guarded), zeros `dress_retry`, and clears per-session hook trackers before save-load teardown.
pub fn on_save_load() {
    KEPT_STATE.store(0, Relaxed);
    let mut states: Vec<u32> = {
        let mut made = EYE_LOOKS.lock().unwrap_or_else(|e| e.into_inner());
        let out = made.iter().filter_map(|&(_, st, _)| (st != 0).then_some(st)).collect();
        made.clear();
        out
    };
    for lead in &LEADS {
        lead.dress_retry.store(0, Relaxed);
        lead.skin_made.store(false, Relaxed);
        lead.skin_stale.store(true, Relaxed);
        let st = lead.skin_state.swap(0, Relaxed) as u32;
        if st != 0 {
            states.push(st);
        }
    }
    if states.is_empty() || BASE.load(Relaxed) == 0 {
        return;
    }
    let c = composer();
    // SAFETY: releases our own composer states under the title's composer lock, fault-guarded.
    let _ = c.locked(|| {
        for st in states {
            let _ = crate::guard::guarded(|| unsafe { c.drop_state(st) });
        }
    });
}

/// Drops cached `EYE_LOOKS` misses (`state == 0`) so looks checked before `EYE_SWAP` was populated are retried.
pub fn clear_eye_look_misses() {
    EYE_LOOKS.lock().unwrap_or_else(|e| e.into_inner()).retain(|e| e.1 != 0);
}

pub(crate) fn item_is_eye(base: usize, item: u32) -> bool {
    if crate::add_items_logic::is_eye_child(item) || LEAD_EYE.contains(&item) {
        return true;
    }
    if base == 0 {
        return false;
    }
    match crate::probe_logic::metaped_lookup(
        &crate::live::ProcMem,
        base,
        crate::add_items_logic::ITEM_TYPE,
        item,
    ) {
        Ok(crate::probe_logic::Lookup::Found(r)) => {
            mem::u32(r + 0x18) == Some(crate::add_items_logic::EYE_CATEGORY)
        }
        _ => false,
    }
}

fn fallback_eye_for(lead: &Lead, base: usize) -> u32 {
    if lead.wearing() {
        if let Ok(wp) = lead.wearing_pieces.try_lock() {
            if let Some(&(id, _)) = wp.iter().find(|&&(id, _)| item_is_eye(base, id)) {
                return id;
            }
        }
        let lp = lead.look.load(Relaxed);
        if lp >= 0x1_0000 {
            if let Some(pieces) = look_pieces(lp as u64) {
                if let Some(&(id, _)) = pieces.iter().find(|&&(id, _)| item_is_eye(base, id)) {
                    return id;
                }
            }
        }
    }
    LEAD_EYE[lead.index]
}

/// While the player's eye colour is on (or when a saved look is missing its eye item because a previous save
/// dropped a runtime-only `0xfffb00c0+` eye child): returns a composed look with the restored/swapped eye item
/// made in a state of ours as the base skin is (the title's own states are never changed). Kept per look.
fn eye_look(lead: &Lead, asked: u64) -> Option<u64> {
    let base = BASE.load(Relaxed);
    if crate::vise_link::save_loading(base) {
        return None;
    }
    if asked < 0x1_0000 {
        return None;
    }
    let eye_on = crate::add_items::EYE_ON.load(Relaxed);
    let key = (mem::u32(asked as usize)?, mem::u32(asked as usize + 4)?);
    {
        let Ok(made) = EYE_LOOKS.try_lock() else {
            return None;
        };
        if let Some(m) = made.iter().find(|m| m.0 == key) {
            return (m.1 != 0).then_some(m.2 as u64);
        }
    }
    let whole = look_pieces(asked).filter(|p| !p.is_empty())?;
    let mut pieces: Pieces = if eye_on {
        whole.iter().map(|p| (crate::add_items::eye_swap(p.0).unwrap_or(p.0), p.1)).collect()
    } else {
        whole.clone()
    };
    if whole.len() >= 15 && !whole.iter().any(|&(id, _)| item_is_eye(base, id)) {
        let raw_eye = fallback_eye_for(lead, base);
        let eff_eye = if eye_on {
            crate::add_items::eye_swap(raw_eye).unwrap_or(raw_eye)
        } else {
            raw_eye
        };
        pieces.push((eff_eye, crate::add_items_logic::DEFAULT_VAR));
        say(format_args!(
            "{}: restored missing eye 0x{:08x} onto look {:08x} (save dropped synthetic eye child)",
            lead.name, eff_eye, key.0
        ));
    }
    if pieces == whole {
        if let Ok(mut made) = EYE_LOOKS.try_lock() {
            made.push((key, 0, 0));
        }
        return None;
    }
    let c = composer();
    let mut out = None;
    let mut state_used = 0u32;
    // the oldest made look gives its state back when the kept ones are as many as allowed
    let evicted = EYE_LOOKS.try_lock().ok().and_then(|mut m| if m.iter().filter(|e| e.1 != 0).count() >= EYE_LOOKS_MAX { m.iter().position(|e| e.1 != 0).map(|i| m.remove(i)) } else { None });
    // SAFETY: as `base_skin`: the title's thread, the composer's lock, a state of ours; every call including
    // lock/unlock is fault-guarded.
    let _ = c.locked(|| {
        let _ = crate::guard::guarded(|| unsafe {
            if let Some((_, st, _)) = evicted {
                c.drop_state(st);
            }
            if let Some(fresh) = c.new_state() {
                state_used = fresh;
                out = c.make_look(fresh, &pieces, key.1 ^ 0x5a5a_0016);
                if out.is_none() {
                    c.drop_state(fresh);
                    state_used = 0;
                }
            }
        });
    });
    say(format_args!("eye colour: look {:#010x} filed {:#010x}: {} pieces, eye child put in: {}", key.0, key.1, pieces.len(), match out { Some(look) => format!("made {:02x?}", &look[..12]), None => "no look came of it".to_string() }));
    let ptr = out.map(|look| Box::leak(Box::new(Align16(look))).0.as_ptr() as usize);
    if let Ok(mut made) = EYE_LOOKS.try_lock() {
        // a failed make is not tried again for this look
        made.push((key, if ptr.is_some() { state_used } else { 0 }, ptr.unwrap_or(0)));
    }
    let ptr = ptr?;
    request_look_async(state_used);
    Some(ptr as u64)
}

/// The composer's "add a piece" (`rcx` -> {component, variant}, `edx` the state's handle).
const ADD_PIECE: usize = 0x01d8_e120;
const ADD_PIECE_PROLOGUE: [u8; 16] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28];
/// Test 17: the state the title is putting together for a lead whose outfit the mod has just
/// set to the look picked in F5 (`states_merged`): the handle in the low half, the lead's index
/// plus one above it; 0 for none. While a piece is added to that state that the worn look
/// does not hold (the title's own cover for a bare chest, a piece linked to another), the add
/// is given `NEUTRAL` in its place: a piece the look does hold, which changes nothing.
static KEPT_STATE: AtomicU64 = AtomicU64::new(0);
static NEUTRAL: [std::sync::atomic::AtomicU32; 2] = [std::sync::atomic::AtomicU32::new(0), std::sync::atomic::AtomicU32::new(0)];
static KEPT_OUT_SAID: AtomicU64 = AtomicU64::new(0);

unsafe extern "win64" fn piece_added(regs: *mut Regs) {
    if loading() {
        return;
    }
    let regs = unsafe { &mut *regs };
    let from = regs.ret.wrapping_sub(BASE.load(Relaxed) as u64);
    let piece = (mem::u32(regs.rcx as usize).unwrap_or(0), mem::u32(regs.rcx as usize + 4).unwrap_or(0));
    // Test 17: a piece for the guarded state that the worn look does not hold is kept out.
    let guarded = KEPT_STATE.load(Relaxed);
    if guarded != 0 && regs.rdx as u32 == guarded as u32 && NEUTRAL[0].load(Relaxed) != 0 {
        let lead = &LEADS[((guarded >> 32) as usize).saturating_sub(1).min(LEADS.len() - 1)];
        let held = lead.wearing_pieces.try_lock().map(|worn| worn.contains(&piece)).unwrap_or(true);
        if !held {
            if KEPT_OUT_SAID.fetch_add(1, Relaxed) < 60 {
                say(format_args!(
                    "{} wears: the title adds {:08x}:{:08x} by itself to the outfit it is putting together (state {:#x}, from game+{from:#x}); the look picked in F5 does not hold it and the wardrobe is OFF: kept out",
                    lead.name, piece.0, piece.1, regs.rdx as u32
                ));
            }
            regs.rcx = NEUTRAL.as_ptr() as u64;
            return;
        }
    }
}

/// TEST 12 (2026-12-07 night): the title's "finish a state" (`game+0x2773c10`: `ecx` the state's
/// handle, `rdx` a list of 32-bit ids, `r8` a list of 12-byte records, both with the count at
/// `+4` and the pointer at `+8`). Read from the code the same evening: a script makes a state,
/// adds its few items, FINISHES it (this routine adds the base pieces and composes; after it
/// the state cannot be changed: `CLEAR_STATE` only empties a state whose `+0x7c` is still 0),
/// then dresses the ped from it (`game+0x27782f0`). The 12-byte records are taken to be looks
/// (id, filed, kind): the base the items are laid over.
///
/// And the fix tried here: for a lead who plays as a character with the wardrobe OFF, a state
/// whose base is the look that lead wears (the very look picked in F5, or one with the same
/// pieces) has the script's items taken out before it is finished. The title then composes
/// and puts on its own state, which is the look picked in F5: nothing is refused and nothing
/// answered falsely. `Lead::worn` leaves such an outfit alone (same pieces as the worn look).
const FINISH_STATE: usize = 0x0277_3c10;
const FINISH_STATE_PROLOGUE: [u8; 19] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xEC, 0xA8, 0x00, 0x00, 0x00];

fn listed(list: u64) -> Vec<u32> {
    let count = mem::u32(list as usize + 4).unwrap_or(0).min(8) as usize;
    let ids = mem::u64(list as usize + 8).unwrap_or(0) as usize;
    (0..count).filter_map(|i| mem::u32(ids + i * 4)).collect()
}

unsafe extern "win64" fn state_finished(regs: *mut Regs) {
    if loading() {
        return;
    }
    let regs = unsafe { &*regs };
    // Test 18: with look 14 loaded, the reported save's script dresses the lead through this
    // routine as well as through the merge (the ids are states: seen [0x150046, 0x70047]), and
    // Lucia's tank top came in here. The listed states get the same treatment as there.
    fit_states(regs.rcx as u32, regs.ret, &listed(regs.rdx), "finish");
}

/// TEST 13 (2026-12-07 night). Test 12 showed the fight in the reported save does not go
/// through "finish a state" at all: every 0.4 s a script makes an item state holding ONE piece
/// (Lucia's pendant, c3a087dc:69b66474), has `game+0x27a4e60` put a new state together from
/// a list of states (`rdx`: the count at `+4`, the handles behind `+8`), and dresses Lucia
/// from the new one. Read from the code: `0x27a50f0` empties the new state and copies every
/// listed state's pieces into it, the first one as it is (the base: what the ped has on), the
/// others as items laid over it.
///
/// Here, before the title does so: if the base state holds exactly the pieces of the look a
/// lead wears as a character with the wardrobe OFF, the other listed states are emptied
/// (`CLEAR_STATE`, which the title allows on a state not yet composed). The new state then
/// comes out as the look picked in F5, and the title puts on its own state. Written down, 300
/// times a session at most.
const MERGE_STATES: usize = 0x027a_4e60;
static MERGES_SAID: AtomicU64 = AtomicU64::new(0);

unsafe extern "win64" fn states_merged(regs: *mut Regs) {
    if loading() {
        return;
    }
    let regs = unsafe { &*regs };
    fit_states(regs.rcx as u32, regs.ret, &listed(regs.rdx), "merge");
}
/// The states the title is about to put the state `new` together from (`ids`: the first is the
/// base, the others are laid over it), made to give the look a lead wears with the wardrobe
/// OFF; see `states_merged`. `what` names the routine in the log, `ret` its caller.
fn fit_states(new: u32, ret: u64, ids: &[u32], what: &str) {
    if ids.is_empty() {
        return;
    }
    let c = composer();
    let items_of = |id: u32| -> Pieces {
        // SAFETY: the title's own getter for a state's entry, under the title's lock for its composer.
        let entry = c.locked(|| crate::guard::guarded(|| unsafe { (c.entry_of)(id) } as usize)).ok().and_then(Result::ok).unwrap_or(0);
        if entry < 0x1_0000 { Vec::new() } else { entry_pieces(entry, 255).unwrap_or_default() }
    };
    let base = items_of(ids[0]);
    let said = MERGES_SAID.fetch_add(1, Relaxed) < 300;
    if said {
        let others: Vec<String> = ids[1..].iter().map(|id| format!("{id:#x} [{}]", shown(&items_of(*id)))).collect();
        say(format_args!(
            "{what}: state {new:#x} is put together (asked from game+{:#x}) from the base {:#x} ({} pieces) and {} more: {}",
            ret.wrapping_sub(BASE.load(Relaxed) as u64),
            ids[0],
            base.len(),
            ids.len() - 1,
            others.join(", ")
        ));
    }
    if settings::restore() || base.is_empty() {
        return;
    }
    // Where the worn look's pieces go that the base lacks: the first state laid over it, or
    // the base itself when it is the only one.
    let over = *ids.get(1).unwrap_or(&ids[0]);
    // Test 14: test 13 never acted. The base in the reported save is one fixed state of 28
    // pieces (the body: all of them pieces of the worn look), and the other state holds the
    // clothes she has on plus what the script added (Lucia's pendant where Vicki's was). So:
    // when every piece of the base is a piece of the look a lead wears with the wardrobe OFF,
    // the other states are emptied and the first of them is given the worn look's remaining
    // pieces. Base and items together are then the look picked in F5, piece for piece.
    for lead in &LEADS {
        if !lead.known() || !lead.wearing() || (settings::wardrobe(lead.index) != Wardrobe::Off && !lead.body_theirs()) {
            continue;
        }
        let worn: Pieces = lead.wearing_pieces.try_lock().map(|p| p.clone()).unwrap_or_default();
        // Test 15: test 14 held for the look the save was loaded in and no other: the base is
        // the body AND hair of that look (after look 1 was picked it still held look 0's bun
        // 49ac91c5 and 4ddc4266, which look 1 has not), so it was no longer part of the worn
        // look. Now: a base of which two thirds or more are pieces of the worn look is this
        // lead's. If it is not part of the worn look, the base state itself is emptied and
        // given the whole worn look (the title lets a state that is not composed be changed);
        // the other states are emptied; the first of them gets what the base then still lacks.
        let held = base.iter().filter(|p| worn.contains(p)).count();
        if worn.is_empty() || held * 3 < base.len() * 2 {
            continue;
        }
        let before: Vec<usize> = ids[1..].iter().map(|id| items_of(*id).len()).collect();
        let stale = held != base.len();
        // Test 17: from here until the next such state, pieces the title adds to the new state
        // by itself are kept to those of the worn look (`piece_added`).
        NEUTRAL[0].store(worn[0].0, Relaxed);
        NEUTRAL[1].store(worn[0].1, Relaxed);
        KEPT_STATE.store(u64::from(new) | ((lead.index as u64 + 1) << 32), Relaxed);
        // SAFETY: the title's own routines to empty a state and to add a piece to it, as the
        // base skin uses them; each takes the composer's lock itself. A state already composed
        // is left as it is by both (seen in the counts written below).
        let base_now = unsafe {
            if stale {
                (c.clear)(ids[0]);
                for piece in &worn {
                    let pair = [piece.0, piece.1];
                    (c.add)(pair.as_ptr(), ids[0], 0, 0);
                }
            }
            for id in &ids[1..] {
                (c.clear)(*id);
            }
            let base_now = items_of(ids[0]);
            for piece in worn.iter().filter(|p| !base_now.contains(p)) {
                let pair = [piece.0, piece.1];
                (c.add)(pair.as_ptr(), over, 0, 0);
            }
            base_now
        };
        if said {
            let after = items_of(over);
            let odd: Pieces = base_now.iter().filter(|p| !worn.contains(p)).copied().collect();
            say(format_args!(
                "{} wears: the wardrobe is OFF and this is their body ({held} of the base's {} pieces are the worn look's){}: the base {:#x} now holds {} pieces ({} of them not the worn look's: {}); state {:#x} held {:?} items and now holds {}: {}",
                lead.name,
                base.len(),
                if stale { "; the base was of another look and is given the worn one" } else { "" },
                ids[0],
                base_now.len(),
                odd.len(),
                shown(&odd),
                over,
                before,
                after.len(),
                shown(&after)
            ));
        }
        break;
    }
}

/// Before the dress call in the title's wrapper: a repeat of the last replaced request for the
/// same ped within a second is answered "done" (`rax` = 1) and left out.
unsafe extern "win64" fn dress_called(regs: *mut Regs) {
    let regs = unsafe { &mut *regs };
    regs.rax = 0;
    if loading() {
        return;
    }
    if regs.rcx < 0x1_0000 || is_preview_copy(regs.rcx) {
        return;
    }
    let Some(lead) = mem::u64(regs.rcx as usize + 0x20).and_then(lead_of_record) else {
        return;
    };
    if lead.worn(regs.rdx).is_none() {
        return;
    }
    let mut look = [0u8; 12];
    if !mem::bytes(regs.rdx as usize, &mut look) {
        return;
    }
    let asked = (regs.rcx, look, regs.r8 as u8, regs.r9 as u32);
    let now = std::time::Instant::now();
    let Ok(mut last) = WEARS_LAST.try_lock() else {
        return;
    };
    // Never an outfit the title put together itself (kind 3: the wardrobe's, a shop's, a
    // save's). The filter was made for a look of kind 1 asked for 14 times a second without
    // end (after a grenade, 2026-12-02). Answered "done" without the call, the title waits for
    // an outfit that never comes: on 2026-12-05 one such answer in the wardrobe (as Mandy,
    // 22:36:22) was followed by a load that never finished, and the same answer given on
    // purpose in 0.5.6 left the quick menu dead.
    let composed = look[8] & 0xf == 3;
    // Test 2 (2026-12-07): the one case in which an outfit of kind 3 is answered "done" after
    // all. The title has asked for this very outfit `INSIST_TIMES` times in a row and was given
    // the look picked in F5 each time (`Lead::insisted`): the lead wears that look already, and
    // dressing them in it once more is only the flicker. The title goes on asking; nothing is
    // dressed. Six in a row is twice the most our own games have asked (3), so the wardrobe's
    // and the menus' requests, where a "done" without the call did harm, stay as they are.
    //
    // WITHDRAWN the same evening (`INSIST_DONE` false). It held the look and ended the asking,
    // here and in the reporter's game; but with it he could load no save but the autosave, on
    // two builds of the runtime: a loading screen without end. The load waits for the outfit it
    // asked for, as on 2026-12-05. The count and the log line stay; the request is dressed.
    if composed {
        let times = lead.insisted(regs.rdx);
        if times >= INSIST_TIMES && !INSIST_DONE {
            if times == INSIST_TIMES {
                say(format_args!(
                    "{} wears: the title asked {times} times in a row for an outfit of its own (filed {:#010x}) and was given the outfit picked in F5 each time (only noted: it is dressed again each time); {}",
                    lead.name,
                    u32::from_le_bytes([look[4], look[5], look[6], look[7]]),
                    lead.against_worn(regs.rdx)
                ));
            }
        } else if times >= INSIST_TIMES {
            regs.rax = 1;
            if times == INSIST_TIMES {
                say(format_args!(
                    "{} wears: the title asked {times} times in a row for an outfit of its own (filed {:#010x}) and was given the outfit picked in F5 each time: from now on this request is answered \"done\" and nobody is dressed again; {}",
                    lead.name,
                    u32::from_le_bytes([look[4], look[5], look[6], look[7]]),
                    lead.against_worn(regs.rdx)
                ));
            } else if times % 200 == 0 {
                say(format_args!("{} wears: the title still asks for that outfit (filed {:#010x}): {times} times in a row so far, answered \"done\"", lead.name, u32::from_le_bytes([look[4], look[5], look[6], look[7]])));
            }
            return;
        }
    }
    if let Some((before, when)) = last.as_ref() {
        if !composed && *before == asked && now.duration_since(*when) < WEARS_RUN {
            regs.rax = 1;
            let n = WEARS_SKIPPED.fetch_add(1, Relaxed) + 1;
            if n == 1 || n % 1000 == 0 {
                say(format_args!("{} wears: a repeat of the last request for the same ped was left out ({n} so far)", lead.name));
            }
        }
    }
    *last = Some((asked, now));
}

/// TEST 22 (2026-12-08), "body: theirs" with the lead's own identity and a choice of moves.
/// A lead built from a character's own model had no voice or subtitles, no punches or kicks
/// and an odd health bar (the user, 2026-12-07). A lead tried here, from notes the user was
/// given by someone building on this mod (not yet seen in a run of ours): the title reads two
/// words of a model's record only while it builds a ped of it, `+0x174` (who this is: the hash
/// of `player_lucia` / `player_jason` for a lead; it is also the key the title files a lead's
/// outfits under) and `+0x25c` (the brawling style). So, just before the title builds the lead
/// from the character's model, the lead's own identity and the moves chosen (the lead's own,
/// the other lead's, or the character's) are written into the character's record, and the
/// character's own two words are put back a few seconds later (`body_give_back`, from the
/// mod's own thread), so the title's own peds of that character stay as they were.
const RECORD_IDENTITY: usize = 0x174;
const RECORD_BRAWL: usize = 0x25c;
/// The identity each lead's own record must hold: checked before anything is written.
const LEAD_IDENTITY: [u32; 2] = [crate::target_logic::CHAR_LUCIA, crate::target_logic::CHAR_JASON];
/// Test 24: was 3 s. The user saw (2026-12-09) the lead switched TO after a load come up with a red
/// health bar and no voice, while the lead played at the load was right: the title reads the record
/// again when a lead becomes the player, long after 3 s. So the words stay lent while the lead is
/// built from that model; they go back when the lead is built otherwise (`build_entered`).
const LENT_FOR: std::time::Duration = std::time::Duration::from_secs(60 * 60 * 24 * 365);

/// A character's record with a lead's words in it: the record, the character's own two words
/// (to be put back), and when they were replaced.
struct Lent {
    record: usize,
    identity: u32,
    brawl: u32,
    /// Test 25: the further words lent (`lend_extra` in the ini): each offset with the
    /// character's own word, to be put back.
    extra: Vec<(usize, u32)>,
    when: std::time::Instant,
}

fn write_u32(address: usize, value: u32) -> bool {
    mem::write_bytes(address, &value.to_le_bytes())
}

fn brawl_of(record: usize) -> Option<u32> {
    (record >= 0x1_0000).then(|| mem::u32(record + RECORD_BRAWL)).flatten()
}

/// Puts back everything `l` lent.
fn give_back_words(l: &Lent) -> bool {
    let mut done = write_u32(l.record + RECORD_IDENTITY, l.identity) && write_u32(l.record + RECORD_BRAWL, l.brawl);
    for (off, v) in &l.extra {
        done &= write_u32(l.record + off, *v);
    }
    done
}

/// Per lead: what that lead has lent to a character's record and not yet taken back.
static LENT: Mutex<[Option<Lent>; 2]> = Mutex::new([None, None]);
/// Set where a body is lent, so the once-a-second give-back skips the lock while nothing is lent.
static ANY_LENT: AtomicBool = AtomicBool::new(false);

/// The lead is about to be built from the character's own model: see above.
fn body_lend(lead: &Lead) {
    let (own, other) = (lead.record.load(Relaxed), lead.other_record.load(Relaxed));
    if own < 0x1_0000 || other < 0x1_0000 || own == other {
        return;
    }
    let Ok(mut lent) = LENT.try_lock() else { return };
    // What this lead lent before goes back first (a load right after a load).
    if let Some(l) = lent[lead.index].take() {
        give_back_words(&l);
    }
    let (Some(own_identity), Some(own_brawl)) = (mem::u32(own + RECORD_IDENTITY), mem::u32(own + RECORD_BRAWL)) else { return };
    // The character's own words: as the other lead kept them, if that lead has lent to the same
    // record and not taken back yet; else as they stand.
    let kept = lent[1 - lead.index].as_ref().filter(|l| l.record == other).map(|l| (l.identity, l.brawl));
    let Some((their_identity, their_brawl)) = kept.or_else(|| Some((mem::u32(other + RECORD_IDENTITY)?, mem::u32(other + RECORD_BRAWL)?))) else { return };
    if own_identity != LEAD_IDENTITY[lead.index] {
        say(format_args!(
            "{}: body: theirs: nothing lent: the lead's record holds {own_identity:08x} at +0x174, not {:08x} (another game build?)",
            lead.name,
            LEAD_IDENTITY[lead.index]
        ));
        return;
    }
    let (brawl, whose) = match settings::current().moves[lead.index] {
        1 => match brawl_of(LEADS[1 - lead.index].record.load(Relaxed)) {
            Some(b) => (b, "the other lead's"),
            None => (own_brawl, "the lead's own (the other lead's model is not known yet)"),
        },
        2 => (their_brawl, "the character's own"),
        _ => (own_brawl, "the lead's own"),
    };
    // RESEARCH (test 23): where the lead's record and the character's differ, before anything
    // is written: the words an ordinary character's model does not share with a lead's.
    let differ: Vec<String> = (0..0x2a0)
        .step_by(4)
        .filter_map(|off| {
            let (a, b) = (mem::u32(own + off)?, mem::u32(other + off)?);
            (a != b).then(|| format!("+{off:#x} {a:08x}/{b:08x}"))
        })
        .collect();
    let _ = differ;
    let done = write_u32(other + RECORD_IDENTITY, own_identity) && write_u32(other + RECORD_BRAWL, brawl);
    say(format_args!(
        "{}: body: theirs: the character's record gets the lead's identity {own_identity:08x} (was {their_identity:08x}) and the moves {brawl:08x}, {whose} (was {their_brawl:08x}; the lead's own {own_brawl:08x}): {}",
        lead.name,
        if done { "written, kept while the lead is built from that model" } else { "COULD NOT BE WRITTEN" }
    ));
    // TEST 25: the further words the ini names (`lend_extra`), from the lead's record too.
    let other_kept: Vec<(usize, u32)> = lent[1 - lead.index].as_ref().filter(|l| l.record == other).map(|l| l.extra.clone()).unwrap_or_default();
    let mut extra = Vec::new();
    let mut said = Vec::new();
    for &off in &settings::current().extra {
        if off == RECORD_IDENTITY || off == RECORD_BRAWL || off >= 0x2a0 || off % 4 != 0 {
            continue;
        }
        let Some(mine) = mem::u32(own + off) else { continue };
        let theirs = other_kept.iter().find(|e| e.0 == off).map(|e| e.1).or_else(|| mem::u32(other + off));
        let Some(theirs) = theirs else { continue };
        if write_u32(other + off, mine) {
            extra.push((off, theirs));
            said.push(format!("+{off:#x} {theirs:08x}->{mine:08x}"));
        }
    }
    say(format_args!("{}: body: theirs: test 25: {} further words lent: {}", lead.name, said.len(), if said.is_empty() { "none (lend_extra is empty)".to_string() } else { said.join(" ") }));
    ANY_LENT.store(true, Relaxed);
    lent[lead.index] = Some(Lent { record: other, identity: their_identity, brawl: their_brawl, extra, when: std::time::Instant::now() });
}

/// Puts a character's own two words back into its record: for `lead` only, or for both;
/// with `only_due`, only what was lent `LENT_FOR` ago or longer. Touches memory and the log
/// only (it is called from the mod's own thread too, where no title routine may be run).
pub fn body_give_back(lead: Option<usize>, only_due: bool) {
    if !ANY_LENT.load(Relaxed) {
        return;
    }
    let Ok(mut lent) = LENT.try_lock() else { return };
    for (index, slot) in lent.iter_mut().enumerate() {
        if lead.is_some_and(|l| l != index) || !slot.as_ref().is_some_and(|l| !only_due || l.when.elapsed() >= LENT_FOR) {
            continue;
        }
        if let Some(l) = slot.take() {
            let done = give_back_words(&l);
            say(format_args!(
                "{}: body: theirs: the character's own identity {:08x}, moves {:08x} and {} further words are back in its record{}",
                LEADS[index].name,
                l.identity,
                l.brawl,
                l.extra.len(),
                if done { "" } else { " (COULD NOT BE WRITTEN)" }
            ));
        }
    }
    if lent.iter().all(Option::is_none) {
        ANY_LENT.store(false, Relaxed);
    }
}

/// Alpha 2.1: the Moves choice on a lead's OWN body too (Jason fighting like Lucia, and the other
/// way round, with the wardrobe still working). The lead's own record gets the chosen brawling
/// style just before the lead is built; the original is kept and written back when the choice
/// is the lead's own again or the lead is built from a character's model.
static OWN_MOVES: Mutex<[Option<u32>; 2]> = Mutex::new([None, None]);

fn own_moves(lead: &Lead, active: bool) {
    let own = lead.record.load(Relaxed);
    if own < 0x1_0000 {
        return;
    }
    let Ok(mut kept) = OWN_MOVES.try_lock() else { return };
    let original = |i: usize, kept: &[Option<u32>; 2]| -> Option<u32> {
        kept[i].or_else(|| brawl_of(LEADS[i].record.load(Relaxed)))
    };
    let Some(mine) = original(lead.index, &kept) else { return };
    let want = if !active {
        mine
    } else {
        match settings::current().moves[lead.index] {
            1 => original(1 - lead.index, &kept).unwrap_or(mine),
            2 if settings::character(lead.index).key != 0 => brawl_of(lead.other_record.load(Relaxed)).unwrap_or(mine),
            _ => mine,
        }
    };
    if want == mine {
        if kept[lead.index].take().is_some() {
            write_u32(own + RECORD_BRAWL, mine);
            say(format_args!("{}: moves: their own again", lead.name));
        }
        return;
    }
    kept[lead.index] = Some(mine);
    if write_u32(own + RECORD_BRAWL, want) {
        say(format_args!("{}: moves: {want:08x} on their own body (their own {mine:08x})", lead.name));
    }
}

/// Entry of the routine that builds a ped dressed: `ecx` the model number, `rdx` the appearance.
unsafe extern "win64" fn build_entered(regs: *mut Regs) {
    if loading() {
        return;
    }
    let regs = unsafe { &mut *regs };
    ready_early();
    let number = (regs.rcx as u32 & NO_MODEL) as usize;
    let Some(lead) = LEADS.iter().find(|l| l.known() && l.number.load(Relaxed) == number) else {
        // "Swap places": a ped of the character a lead plays as.
        if let Some(lead) = LEADS.iter().find(|l| l.played() && number != NO_MODEL as usize && l.other_number.load(Relaxed) == number) {
            swap_in(lead, regs, "built", 0);
        }
        return;
    };
    let wearing = lead.wearing();
    let theirs = wearing && lead.body_theirs();
    if !theirs {
        // Built as themselves, or in a look on their own model: nothing of theirs stays lent.
        body_give_back(Some(lead.index), false);
    }
    own_moves(lead, !theirs && !settings::restore());
    if theirs {
        // "Body: theirs": the model's number is the character's, the look the one picked.
        let (other, look) = (lead.other_number.load(Relaxed) as u64, lead.look.load(Relaxed) as u64);
        lead.body_files();
        body_lend(lead);
        wears_said(lead, "body: theirs (experimental): built from the character's own model, in the look picked", regs.rdx, 0, regs.ret);
        regs.rcx = (regs.rcx & !u64::from(NO_MODEL)) | other;
        if look != 0 {
            regs.rdx = look;
        }
        return;
    }
    if let Some(look) = lead.worn(regs.rdx) {
        lead.files_this_session(look);
        wears_said(lead, if wearing { "built in the other look" } else { "built in their own default look" }, regs.rdx, 0, regs.ret);
        regs.rdx = look;
    }
    // Cutscene / build-time eyes (matching `outfit_entered`): swap the vanilla eye item for the private eye child
    // on built lead/clone peds matching the local player's model whenever Lead-scope eye colour is active.
    if player_of(lead).is_some() && lead_eyes() {
        eye_in(lead, regs, || format!("built {} ped", lead.name));
    }
}

/// Entry of the make-the-player routine (a session starts): the looks' files are asked for anew.
unsafe extern "win64" fn create_entered(_regs: *mut Regs) {
    if IN_TICK.load(Relaxed) {
        return;
    }
    MERGES_SAID.store(0, Relaxed);
    KEPT_OUT_SAID.store(0, Relaxed);
    // Release composer states made for the cutscene eye before clearing.
    on_save_load();
    for lead in &LEADS {
        // Asked for at once, and again when the lead's ped is built (`files_this_session`):
        // the title puts the save's outfit together from what is loaded by then.
        if lead.wearing() {
            ask_files(lead.files_look());
            say(format_args!("{} wears: a session starts: the look's files are asked for", lead.name));
        } else if settings::swapped(lead.index) && !settings::restore() && lead.known() && lead.own_look.load(Relaxed) != 0 {
            // A lead who is themselves again after playing as someone else: their own look's
            // files, asked for as early as a worn look's are, so that the title has them when it
            // puts the save's outfit together.
            ask_files(lead.own_look.load(Relaxed));
            say(format_args!("{} is themselves again: a session starts: their own look's files are asked for", lead.name));
        }
        lead.loaded.store(false, Relaxed);
        // The base skin's look went with the session before: made again at the first request.
        lead.skin_made.store(false, Relaxed);
        lead.skin_stale.store(true, Relaxed);
        // "Swap places": the lead's own look for the character's model, asked for at once too.
        lead.stand_in_asked.store(false, Relaxed);
        lead.body_asked.store(false, Relaxed);
        if lead.body_theirs() {
            lead.body_files();
        }
        if lead.played() {
            lead.stand_in_files();
        }
    }
    if let Ok(mut last) = WEARS_LAST.try_lock() {
        *last = None;
    }
    if let Ok(mut seen) = PIECES_SEEN.try_lock() {
        seen.clear();
    }
    if let Ok(mut said) = GUARDED.try_lock() {
        said.clear();
    }
}

/// Before the title's every-frame removal of peds, on its own thread: acts on a change of a
/// lead's character or look, or of the mod on/off.
unsafe extern "win64" fn tick(_regs: *mut Regs) {
    tick_now();
}

/// Runs one Protagonist Swap tick on the title's frame thread (safe to call from `frame.rs`
/// every frame so story-cast swaps apply immediately instead of waiting for a ped removal).
pub(crate) fn tick_now() {
    let base = BASE.load(Relaxed);
    if base == 0 || crate::vise_link::save_loading(base) {
        return;
    }
    if TICKS.fetch_add(1, Relaxed) == 0 {
        say(format_args!("the every-frame hook runs"));
    }
    if IN_TICK.swap(true, Relaxed) {
        return;
    }
    let in_cutscene = crate::vise_link::cutscene_playing();
    for lead in &LEADS {
        let pf_key = PREFETCH_KEY[lead.index].swap(0, Relaxed);
        if pf_key != 0 && !in_cutscene && lead.known() {
            if let Some(other) = lookup(pf_key) {
                let (look, count) = look_of(other.number, 0);
                if count > 0 && !is_resident(look.as_ptr() as usize) {
                    ask_files(look.as_ptr() as usize);
                }
            }
        }
        // Retry dressing any look (story look, base skin, or own look) until resident and taken, or up to 300 ticks.
        // Paused during cutscenes so retry budget is preserved and resumes cleanly once the cutscene ends.
        let left = lead.dress_retry.load(Relaxed);
        if left > 0 && !in_cutscene {
            let next = left - 1;
            lead.dress_retry.store(next, Relaxed);
            let own = lead.retry_own.load(Relaxed);
            let (target_look, files_look, what) = if own {
                let o = lead.own_look.load(Relaxed);
                (o, o, "their own default look, again")
            } else {
                (
                    lead.look.load(Relaxed),
                    lead.files_look(),
                    if lead.skin_worn.load(Relaxed) { "the base skin, again" } else { "the other look, again" },
                )
            };
            if target_look == 0 {
                lead.dress_retry.store(0, Relaxed);
            } else {
                let res = is_resident(target_look);
                let first_res = res && !lead.retry_seen_res.swap(true, Relaxed);
                match retry_action(next, res, first_res) {
                    RetryAction::Dress => {
                        if lead.dress_player(target_look, what) {
                            lead.dress_retry.store(0, Relaxed);
                        }
                    }
                    RetryAction::ReAsk => {
                        ask_files(files_look);
                    }
                    RetryAction::Wait | RetryAction::Done => {}
                }
            }
        }
        let key = settings::character(lead.index).key;
        // Villain Wear asked for the look again (its Outfits card of the look already set, `redress`)
        if !in_cutscene && REDRESS[lead.index].swap(false, Relaxed) && !settings::restore() && key != 0 && lead.wearing() {
            say(format_args!("{} puts on {} look {} again (Villain Wear)", lead.name, settings::character(lead.index).name, settings::look(lead.index)));
            lead.put_on();
        }
        let now = wanted(lead);
        let before = {
            let Ok(mut seen) = lead.seen.try_lock() else { continue };
            seen.replace(now)
        };
        // What the run started with is no change.
        let Some(before) = before else { continue };
        if before == now {
            continue;
        }
        let who = settings::character(lead.index).name;
        if now.2 {
            if !before.2 {
                say(format_args!("{} is now as the title has them ({})", lead.name, if settings::restore() { "the mod is OFF" } else { "no character chosen" }));
                lead.take_off();
            }
        } else {
            say(format_args!("{} now plays as {who}, look {}", lead.name, now.1));
            if lead.wearing() {
                lead.put_on();
            } else {
                // The character cannot be worn: not left in the one before.
                lead.take_off();
            }
        }
    }
    IN_TICK.store(false, Relaxed);
}

/// Places the hooks, all at once with the title's other threads held.
pub fn install(base: usize) -> Result<(), String> {
    BASE.store(base, Relaxed);
    let mut patches: Vec<Patch> = vec![
        hook::hook_entry(base + APPLY_OUTFIT, &APPLY_OUTFIT_PROLOGUE, outfit_entered, "dress hook")?,
        hook::hook_entry(base + BUILD_PED, &BUILD_PED_PROLOGUE, build_entered, "build hook")?,
        // The call site is checked against the routine's address, so it is made before the
        // entry above is written (the call's bytes do not change).
        hook::redirect_call(base + WRAPPER_DRESS_SITE, base + APPLY_OUTFIT, dress_called, true, "repeat filter")?,
        hook::hook_entry(base + CREATE_PLAYER, &CREATE_PLAYER_PROLOGUE, create_entered, "session hook")?,
        hook::redirect_call(base + EVERY_FRAME_SITE, base + EVERY_FRAME_TARGET, tick, false, "every-frame hook")?,
    ];
    // The composer's "add a piece" (keeps the title's own additions out of a state fitted to the worn look). Left out if the bytes differ.
    match hook::hook_entry(base + ADD_PIECE, &ADD_PIECE_PROLOGUE, piece_added, "add-a-piece hook") {
        Ok(patch) => patches.push(patch),
        Err(why) => say(format_args!("the hook on add-a-piece was not placed: {why}")),
    }
    // TEST 12: the finish of a state.
    match hook::hook_entry(base + FINISH_STATE, &FINISH_STATE_PROLOGUE, state_finished, "test 12: finish-a-state") {
        Ok(patch) => patches.push(patch),
        Err(why) => say(format_args!("test 12: the hook on finish-a-state was not placed: {why}")),
    }
    // TEST 13: a state put together from a base and item states (same first bytes as the finish).
    match hook::hook_entry(base + MERGE_STATES, &FINISH_STATE_PROLOGUE, states_merged, "test 13: merge-states") {
        Ok(patch) => patches.push(patch),
        Err(why) => say(format_args!("test 13: the hook on merge-states was not placed: {why}")),
    }
    hook::write_live(&patches).map_err(|e| e.to_string())?;
    say(format_args!("{} hooks placed (dress, build, repeat filter, session, every frame, add-a-piece, finish-a-state, merge-states)", patches.len()));
    Ok(())
}

/// Whether the bytes at every hook's place are as this title build has them (the runtime may
/// still be setting the code up right after the image appears).
pub fn code_ready(base: usize) -> bool {
    let check = |rva: usize, bytes: &[u8]| {
        let mut b = vec![0u8; bytes.len()];
        mem::bytes(base + rva, &mut b) && b == bytes
    };
    let call = |site: usize, target: usize| {
        let mut b = [0u8; 5];
        mem::bytes(base + site, &mut b) && hook::is_call_to(&b, base + site, base + target)
    };
    check(APPLY_OUTFIT, &APPLY_OUTFIT_PROLOGUE)
        && check(BUILD_PED, &BUILD_PED_PROLOGUE)
        && check(CREATE_PLAYER, &CREATE_PLAYER_PROLOGUE)
        && call(WRAPPER_DRESS_SITE, APPLY_OUTFIT)
        && call(EVERY_FRAME_SITE, EVERY_FRAME_TARGET)
}

/// Villain Wear: per lead, the items of the owner's saved outfit over the worn look (set from appearance.rs).
pub static OWNERS_OUTFIT: std::sync::Mutex<[Vec<u32>; 2]> = std::sync::Mutex::new([Vec::new(), Vec::new()]);

/// The title's outfit `pieces` is the owner's saved outfit: nine in ten of its items are in it.
fn owners_outfit(lead: usize, pieces: &[(u32, u32)]) -> bool {
    let Ok(o) = OWNERS_OUTFIT.try_lock() else { return false };
    let Some(mine) = o.get(lead).filter(|m| !m.is_empty()) else { return false };
    let held = mine.iter().filter(|i| pieces.iter().any(|p| p.0 == **i)).count();
    held * 10 >= mine.len() * 9
}
