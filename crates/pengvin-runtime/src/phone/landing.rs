//! Which tile the title puts the focus on once the grid's view was built anew. Its view asks for the
//! grid's first tile then: the answer becomes the one wanted, and the arrows go on from there. The
//! title 1.0.2.1 only; without it the focus lands on the first tile.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use super::now_ms;
use super::title::{Title, read, write};

/// Picks the tile of a panel that takes the focus.
pub(super) const PICK: usize = 0x232_F000;
const PICK_BYTES: [u8; 15] = [
    0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x40, 0x89, 0xCD, 0x4C, 0x89, 0xC1,
];
/// Where a view built anew has a tile picked and gives it the focus, and what the pick returns to.
const RESET: usize = 0x57C_EFA7;
const RESET_BYTES: [u8; 49] = [
    0x88, 0x5C, 0x24, 0x28, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0, 0x4D, 0x89, 0xE0, 0xE8, 0x45, 0,
    0xB6, 0xFC, 0x41, 0x8B, 0x44, 0x24, 0x0C, 0x45, 0x8B, 0x4C, 0x24, 0x08, 0x4D, 0x8B, 0x04, 0x24,
    0x4C, 0x89, 0xF9, 0x4C, 0x89, 0xF2, 0x89, 0x44, 0x24, 0x20, 0xE8, 0x08, 0xC7, 0xB3, 0xFC,
];
pub(super) const RESET_PICKED: usize = 0x57C_EFBB;
/// The class of the panel the phone's tiles are in.
pub(super) const GRID_PANEL: usize = 0x631_B7F0;

/// A tile's panel, and a panel's tiles.
pub(super) const TILE_PANEL: u64 = 0x70;
pub(super) const PANEL_COUNT: u64 = 0x16C;
pub(super) const PANEL_TILES: u64 = 0x170;

/// How long a grid built anew may take to ask: it does within a few frames.
const WAIT: u64 = 1000;
/// How long it may ask again, for as long as it is not all built.
const AGAIN: u64 = 150;

static BASE: AtomicUsize = AtomicUsize::new(0);
static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
/// The place wanted and how many tiles there are, above [`SET`]; 0 while none is.
static WANTED: AtomicU64 = AtomicU64::new(0);
static UNTIL: AtomicU64 = AtomicU64::new(0);
static LANDED: AtomicBool = AtomicBool::new(false);
const SET: u64 = 1 << 63;

/// What the pick answers.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Pick {
    pub tile: u64,
    pub index: i32,
    pub index_b: i32,
    pub position: i32,
    pub position_b: i32,
}

/// Hooks the title's pick; before the title starts, and after the mods have: a hook of theirs in front
/// of this one would be who asks.
pub(super) fn install(base: usize) -> Result<(), String> {
    (Title { base }).known(&[("focus reset", RESET, &RESET_BYTES)])?;
    BASE.store(base, Ordering::Release);
    let entry = entry as *const () as usize;
    crate::mods::chain_builtin_detour(base + PICK, &PICK_BYTES, entry, &ORIGINAL)
}

/// Has the hook go on to `original` in the title of a test's own at `base`.
#[cfg(test)]
pub(super) fn pretend(base: usize, original: usize) {
    BASE.store(base, Ordering::Release);
    ORIGINAL.store(original, Ordering::Release);
}

/// Whether the focus can be put on any tile.
pub(super) fn ready() -> bool {
    ORIGINAL.load(Ordering::Acquire) != 0
}

/// The grid is about to be built anew with `count` tiles: the focus goes to the one at `slot`.
pub(super) fn want(slot: usize, count: usize) {
    LANDED.store(false, Ordering::Relaxed);
    UNTIL.store(now_ms() + WAIT, Ordering::Relaxed);
    WANTED.store(SET | (count as u64) << 16 | slot as u64, Ordering::Release);
}

/// Whether the focus went to the tile wanted last.
pub(super) fn landed() -> bool {
    LANDED.load(Ordering::Acquire)
}

/// The pick's place in the title: tells [`picked`] who asks. With no tile wanted it leaves the call to
/// the hooks behind it as the title made it: they can tell who asks too.
#[unsafe(naked)]
unsafe extern "win64" fn entry() {
    core::arch::naked_asm!(
        "cmp qword ptr [rip + {wanted}], 0",
        "jne 2f",
        "jmp qword ptr [rip + {original}]",
        "2:",
        "sub rsp, 0x48",
        "mov rax, [rsp + 0x70]",
        "mov [rsp + 0x20], rax",
        "mov rax, [rsp + 0x78]",
        "mov [rsp + 0x28], rax",
        "mov rax, [rsp + 0x48]",
        "mov [rsp + 0x30], rax",
        "call {picked}",
        "add rsp, 0x48",
        "ret",
        wanted = sym WANTED,
        original = sym ORIGINAL,
        picked = sym picked,
    )
}

/// The title asks for the tile of `panel` that takes the focus, from `from`; the answer is in `out`.
pub(super) unsafe extern "win64" fn picked(
    skip: u32,
    option: u32,
    out: *mut Pick,
    panel: usize,
    mode: u32,
    flag: u8,
    from: usize,
) -> usize {
    // SAFETY: the title's own function, as the chain left it.
    let original: extern "win64" fn(u32, u32, *mut Pick, usize, u32, u8) -> usize =
        unsafe { std::mem::transmute(ORIGINAL.load(Ordering::Acquire)) };
    let answer = original(skip, option, out, panel, mode, flag);
    let wanted = WANTED.load(Ordering::Acquire);
    if wanted != 0 && from == BASE.load(Ordering::Acquire) + RESET_PICKED {
        land(out as u64, wanted, now_ms());
    }
    answer
}

/// Makes the pick at `out` the tile `wanted`, when it is the first of the phone's grid.
fn land(out: u64, wanted: u64, now: u64) -> Option<()> {
    let (slot, count) = (wanted & 0xFFFF, wanted >> 16 & 0xFFFF);
    if now > UNTIL.load(Ordering::Relaxed) {
        let _ = WANTED.compare_exchange(wanted, 0, Ordering::AcqRel, Ordering::Relaxed);
        return None;
    }
    let pick = read::<Pick>(out)?;
    let first = pick.tile != 0 && (pick.index, pick.position, pick.position_b) == (0, 0, -1);
    let panel = read::<u64>(pick.tile + TILE_PANEL).filter(|&p| first && p != 0)?;
    let class = (BASE.load(Ordering::Acquire) + GRID_PANEL) as u64;
    let grid = read::<u64>(panel)? == class && read::<u32>(panel + PANEL_COUNT)? as u64 == count;
    let tiles = read::<u64>(panel + PANEL_TILES).filter(|&t| grid && t != 0)?;
    let tile = read::<u64>(tiles + slot * 8).filter(|&t| t != 0 && slot < count)?;
    if read::<u64>(tiles)? != pick.tile || read::<u64>(tile + TILE_PANEL)? != panel {
        return None;
    }
    let landed = Pick {
        tile,
        index: slot as i32,
        position: slot as i32,
        ..pick
    };
    if !write(out, landed) {
        return None;
    }
    UNTIL.fetch_min(now + AGAIN, Ordering::Relaxed);
    LANDED.store(true, Ordering::Release);
    Some(())
}
