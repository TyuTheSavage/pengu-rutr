//! The title's heap for per-instance shader constants: a lock-free bitmap allocator (title+0xf9f00) over 18 MiB
//! of 16-byte units that every shader of a drawable takes its constant buffers from as the drawable streams in,
//! and that every bound buffer is copied in again on its next write.
//!
//! When no run of free units is left the title's own code does not fail: it marks the whole heap used with one
//! locked write a unit, returns the 16 bytes before the heap as the block, and no caller checks. A far camera
//! with a narrow field of view empties the heap here, and the run ends in freezes of seconds, then the title's
//! trap at +0x3e42d40 or a device loss (#2737).
//!
//! Here the two places where the allocator finds no room call into PengVIn first, which gives the block from an
//! overflow of its own. The title's free has no check of what it is handed, so its entry sends every block
//! outside the heap here too. The title's heap and all it does while it has room are untouched.
//!
//! Where the overflow lies is not free. The title hands the card a block as a 32-bit offset into one buffer it
//! makes at boot over its graphics regions (region 3 and the two arenas, +0x1e86440), and a shader's load past
//! that buffer's end reads zeros: constants in memory anywhere else draw their objects black. So the title's
//! one reservation for those regions is made [`TAIL`] (256 MiB) larger, which the buffer follows by itself, and the
//! overflow takes that tail 4 MiB at a time, with the calls the title maps its own arenas with. The tail costs
//! address space only until a chunk of it is asked for.
//!
//! The heap's free count is logged, since nothing else shows how near a run comes: its lowest once a minute with
//! what the overflow holds, and where both stand at a device loss.

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate::frame_rate::Patched;
use pengvin_loader::near::{absolute_jump, emit_near_stub};
use crate::resolution::{Site, matches, write};

/// The allocator after its second pass over the bitmap found no run: `mov r8d, -1; mov r14d, r15d`, falling
/// into the claim of a run. rcx is where the block goes, rdx the units asked.
const NO_RUN: Site = Site {
    at: 0xfa018,
    what: "the constant heap's allocator finding no run",
    bytes: &[0x41, 0xb8, 0xff, 0xff, 0xff, 0xff, 0x45, 0x89, 0xfe],
};

/// The allocator finding every word of the bitmap zero: `mov r14d, -1; jmp +0x14`, which goes on to read far
/// outside the bitmap.
const ALL_USED: Site = Site {
    at: 0xf9fe9,
    what: "the constant heap's allocator finding no free unit",
    bytes: &[0x41, 0xbe, 0xff, 0xff, 0xff, 0xff, 0xeb, 0x14],
};

/// `jmp` from [`ALL_USED`] to [`NO_RUN`].
const TO_NO_RUN: [u8; 2] = [0xeb, 0x2d];

/// The allocator's end: `mov [rcx], rax; mov qword [rcx+8], 0`, then its pops and `ret`. rax is the block.
const GIVEN: Site = Site {
    at: 0xfa09a,
    what: "the constant heap's allocator handing a block out",
    bytes: &[0x48, 0x89, 0x01, 0x48, 0xc7, 0x41, 0x08, 0x00, 0x00, 0x00, 0x00],
};

/// The free's first instruction, `lea rax, [rdx+r8-1]`: rcx is the block, rdx its bytes, r8 16. The flush of
/// the deferred frees calls it and the deferring one jumps to it; nothing else sets the bitmap's bits.
const FREE: Site = Site { at: 0x4fb0330, what: "the constant heap's free", bytes: &[0x4a, 0x8d, 0x44, 0x02, 0xff] };

/// The title's imports of `XMemVirtualAlloc`, `XMemAllocatePhysicalPages` and `XMemMapPhysicalPages`.
const VIRTUAL_ALLOC: Site = Site {
    at: 0x5f3fcc0,
    what: "the title's call of XMemVirtualAlloc",
    bytes: &[0xff, 0x25, 0x92, 0x3d, 0x85, 0x00],
};
const ALLOCATE_PAGES: Site = Site {
    at: 0x5f3fcd0,
    what: "the title's call of XMemAllocatePhysicalPages",
    bytes: &[0xff, 0x25, 0x3a, 0x3d, 0x85, 0x00],
};
const MAP_PAGES: Site = Site {
    at: 0x5f3fce0,
    what: "the title's call of XMemMapPhysicalPages",
    bytes: &[0xff, 0x25, 0x5a, 0x3d, 0x85, 0x00],
};

/// In +0x1e86440, from the sum of the five sizes to the call that reserves one placeholder for them. The sum
/// (rsi) is then the placeholder's size, and with the first two regions taken off it the width of the buffer
/// the card reads constants through, and nothing else: the pages asked and mapped come from the five sizes.
const RESERVE: Site = Site {
    at: 0x1e8645f,
    what: "the size of the title's reservation for its graphics regions",
    bytes: &[
        0x4b, 0x8d, 0x34, 0x08, 0x4d, 0x89, 0xcd, 0x4d, 0x89, 0xc4, 0x49, 0x89, 0xce, 0x48, 0x89, 0x55, 0x10, 0x48,
        0x01, 0xfe, 0x48, 0x03, 0xb5, 0x80, 0x00, 0x00, 0x00, 0x48, 0x83, 0xec, 0x30, 0x41, 0xb9, 0x07, 0x00, 0x00,
        0x00, 0x31, 0xc9, 0x48, 0x89, 0xf2, 0x41, 0xb8, 0x00, 0x20, 0x04, 0x00, 0xc7, 0x44, 0x24, 0x20, 0x01, 0x00,
        0x00, 0x00, 0x45, 0x31, 0xff,
    ],
};

/// The same in as many bytes with `tail` added to the sum: `lea rsi, [r8+r9+tail]` for the `lea` without it,
/// paid for by a pushed fifth argument and `lea r9d, [rcx+7]`.
fn reserve_code(tail: u32) -> Vec<u8> {
    let mut code = vec![0x4b, 0x8d, 0xb4, 0x08];
    code.extend(tail.to_le_bytes());
    code.extend(&RESERVE.bytes[4..27]);
    code.extend([0x48, 0x83, 0xec, 0x08, 0x6a, 0x01, 0x48, 0x83, 0xec, 0x20, 0x31, 0xc9, 0x44, 0x8d, 0x49, 0x07]);
    code.extend(&RESERVE.bytes[39..48]);
    code.extend(&RESERVE.bytes[56..]);
    code
}

/// What the reservation gains after its last arena, for the overflow: 256 MiB of addresses, 14 times the
/// title's heap. The reservation lies under 4 GiB, where about 0.9 GiB was held without the tail on the Console
/// preset at 1920x1080 and on the PS5 Pro preset at a native 3840x2160; what a long session, a Series S or
/// plugins' code hold there was not measured, so the tail takes little of it. The buffer's width is a 32-bit
/// count of bytes, so the regions and the tail stay under 4 GiB together.
const TAIL: usize = 256 << 20;

/// The allocator's own words, from the title's base: the heap's first byte with its size in the eight bytes
/// after it, the bitmap (a set bit is a free unit of 16 bytes), its length in 32-bit words, the units it stands
/// for, and the byte the title sets once all of it is made.
const HEAP: usize = 0x760e158;
const BITMAP: usize = 0x760e170;
const WORDS: usize = 0x760e178;
const UNITS: usize = 0x760e17c;
const MADE: usize = 0x760e1e0;

/// The base the title takes a block's address from to hand the card a 32-bit offset (+0x4da8e10): region 3's
/// first byte, where the buffer starts. Then the last arena's first byte, and the sizes of region 3 and of the
/// two arenas.
const CARD_BASE: usize = 0x75df140;
const LAST_ARENA: usize = 0x75df150;
const SIZES: [usize; 3] = [0x75df168, 0x75df170, 0x75df178];

/// More words than a heap under 2 GiB has (the allocator's offsets are signed 32-bit): a count above it is not
/// the allocator's.
const MOST_WORDS: u32 = 1 << 22;

const UNIT: usize = 16;
/// What the overflow asks for at a time.
pub(crate) const CHUNK: usize = 4 << 20;
/// The title's memory pages, which it asks for and maps by the number.
const PAGE: usize = 64 << 10;

/// What the title asks of `XMemVirtualAlloc` for the heap's own arena, a part of the placeholder: 64 KiB pages
/// in place of the placeholder, as the graphics heap, read and written by the title (write-combined) and the card.
const ARENA_KIND: u32 = 0x2040_6000;
const GRAPHICS_HEAP: u64 = 0x27;
const ARENA_PROTECTION: u32 = 0x2404;
/// The flags the title asks its regions' physical pages with.
const PAGE_FLAGS: u64 = 0x280;

/// One piece of the overflow's memory: a bit for each unit of 16 bytes, set while the unit is free, as in the
/// title's own bitmap, since the title may free a block in parts or several as one.
#[derive(Debug)]
struct Chunk {
    at: usize,
    units: usize,
    free: Vec<u64>,
    /// Where the last search ended: the next one starts here, as the title's does.
    next: usize,
}

impl Chunk {
    fn new(at: usize, bytes: usize) -> Self {
        let units = bytes / UNIT;
        let mut free = vec![u64::MAX; units.div_ceil(64)];
        if let (Some(last), rest @ 1..) = (free.last_mut(), units % 64) {
            *last = (1 << rest) - 1;
        }
        Self { at, units, free, next: 0 }
    }

    fn is_free(&self, unit: usize) -> bool {
        self.free[unit / 64] >> (unit % 64) & 1 != 0
    }

    /// The first run of `need` free units at or after `from` and before `to`.
    fn run(&self, need: usize, from: usize, to: usize) -> Option<usize> {
        let (mut start, mut unit) = (from, from);
        while unit < to {
            if unit % 64 == 0 && unit == start && self.free[unit / 64] == 0 {
                unit += 64;
                start = unit;
            } else if self.is_free(unit) {
                unit += 1;
                if unit - start == need {
                    return Some(start);
                }
            } else {
                unit += 1;
                start = unit;
            }
        }
        None
    }

    fn give(&mut self, need: usize) -> Option<usize> {
        let first = self.run(need, self.next, self.units).or_else(|| self.run(need, 0, self.units.min(self.next + need)))?;
        for unit in first..first + need {
            self.free[unit / 64] &= !(1 << (unit % 64));
        }
        self.next = first + need;
        Some(self.at + first * UNIT)
    }

    fn holds(&self, at: usize) -> bool {
        (self.at..self.at + self.units * UNIT).contains(&at)
    }

    /// Frees `units` from `at`; how many of them were in use.
    fn take_back(&mut self, at: usize, units: usize) -> usize {
        let first = (at - self.at) / UNIT;
        let mut were_used = 0;
        for unit in first..(first + units).min(self.units) {
            were_used += usize::from(!self.is_free(unit));
            self.free[unit / 64] |= 1 << (unit % 64);
        }
        were_used
    }
}

/// Blocks given where the title's heap had no room.
#[derive(Debug, Default)]
struct Overflow {
    chunks: Vec<Chunk>,
    used: usize,
}

impl Overflow {
    /// A block of `units`, from `more` (a chunk's address and bytes) when what is held has no run for it.
    fn give(&mut self, units: usize, more: impl FnOnce() -> Option<(usize, usize)>) -> Option<usize> {
        if units == 0 {
            return None;
        }
        let at = match self.chunks.iter_mut().rev().find_map(|chunk| chunk.give(units)) {
            Some(at) => at,
            None => {
                let (at, bytes) = more()?;
                let mut chunk = Chunk::new(at, bytes);
                let at = chunk.give(units)?;
                self.chunks.push(chunk);
                at
            }
        };
        self.used += units * UNIT;
        Some(at)
    }

    /// Takes `units` from `at` back; false for an address no chunk holds.
    fn take_back(&mut self, at: usize, units: usize) -> bool {
        let Some(chunk) = self.chunks.iter_mut().find(|chunk| chunk.holds(at)) else {
            return false;
        };
        self.used -= chunk.take_back(at, units) * UNIT;
        true
    }

    fn held(&self) -> usize {
        self.chunks.iter().map(|chunk| chunk.units * UNIT).sum()
    }
}

static BASE: AtomicUsize = AtomicUsize::new(0);
static OVERFLOW: Mutex<Overflow> = Mutex::new(Overflow { chunks: Vec::new(), used: 0 });
static OVERFLOW_HELD: AtomicU64 = AtomicU64::new(0);
static OVERFLOW_USED: AtomicU64 = AtomicU64::new(0);
static OVERFLOW_MOST: AtomicU64 = AtomicU64::new(0);
static STRANGERS: AtomicU64 = AtomicU64::new(0);
static LOWEST: AtomicU32 = AtomicU32::new(u32::MAX);

fn overflow() -> std::sync::MutexGuard<'static, Overflow> {
    OVERFLOW.lock().unwrap_or_else(|e| e.into_inner())
}

fn count(overflow: &Overflow) {
    let used = overflow.used as u64;
    OVERFLOW_HELD.store(overflow.held() as u64, Ordering::Relaxed);
    OVERFLOW_USED.store(used, Ordering::Relaxed);
    OVERFLOW_MOST.fetch_max(used, Ordering::Relaxed);
}

/// Whether the title can hand the card `len` bytes at `at` as a 32-bit offset from `card_base`.
fn in_reach(card_base: usize, at: usize, len: usize) -> bool {
    at >= card_base && at - card_base + len <= 1 << 32
}

/// Where the tail starts, from the title's own record of its regions: the last arena's end, which is also the
/// end of the three sizes counted from the buffer's start. `None` while they do not say the same.
fn tail_start(card_base: usize, last_arena: usize, sizes: [usize; 3]) -> Option<usize> {
    let end = last_arena.checked_add(sizes[2])?;
    (card_base != 0 && card_base.checked_add(sizes.iter().sum())? == end && end.is_multiple_of(PAGE)).then_some(end)
}

static TAKEN: Mutex<usize> = Mutex::new(0);
static PLACED: AtomicBool = AtomicBool::new(false);

pub(crate) fn tail() -> Option<(usize, usize)> {
    PLACED.load(Ordering::Acquire).then(|| chunk(BASE.load(Ordering::Acquire)))?
}

/// The next chunk of the tail, asked for and mapped the way the title does its own arenas.
fn chunk(base: usize) -> Option<(usize, usize)> {
    let mut held = TAKEN.lock().unwrap_or_else(|e| e.into_inner());
    let taken = *held;
    let word = |at: usize| {
        // SAFETY: a global of the title's image, written at its boot.
        unsafe { ((base + at) as *const usize).read_volatile() }
    };
    let card_base = word(CARD_BASE);
    let Some(start) = tail_start(card_base, word(LAST_ARENA), SIZES.map(word)) else {
        tracing::error!("constant heap: the title's regions are not where the overflow's tail was reserved after");
        return None;
    };
    // The title makes its regions once, at boot: an overflow whose chunks lie after other regions than these
    // holds addresses that are no longer the tail's.
    static TAIL_AT: AtomicUsize = AtomicUsize::new(0);
    if let Err(first) = TAIL_AT.compare_exchange(0, start, Ordering::AcqRel, Ordering::Acquire)
        && first != start
    {
        tracing::error!(
            first = format_args!("{first:#x}"),
            now = format_args!("{start:#x}"),
            "constant heap: the title made its graphics regions again, elsewhere than the overflow's tail"
        );
        return None;
    }
    let at = start + taken;
    if taken + CHUNK > TAIL || !in_reach(card_base, at, CHUNK) {
        tracing::error!(taken_mb = taken >> 20, "constant heap: the overflow's tail is spent");
        return None;
    }
    // SAFETY: the title's import thunks, checked at `install`, called with what the title passes them for an
    // arena: a part of its placeholder, pages for it, and the pages mapped there.
    let (part, pages_for, map): (
        extern "win64" fn(*mut c_void, usize, u32, u64, u32) -> *mut c_void,
        extern "win64" fn(u64, *mut usize, *mut usize) -> i32,
        extern "win64" fn(*mut c_void, usize, *const usize) -> *mut c_void,
    ) = unsafe {
        (
            std::mem::transmute::<usize, extern "win64" fn(*mut c_void, usize, u32, u64, u32) -> *mut c_void>(base + VIRTUAL_ALLOC.at),
            std::mem::transmute::<usize, extern "win64" fn(u64, *mut usize, *mut usize) -> i32>(base + ALLOCATE_PAGES.at),
            std::mem::transmute::<usize, extern "win64" fn(*mut c_void, usize, *const usize) -> *mut c_void>(base + MAP_PAGES.at),
        )
    };
    if part(at as *mut c_void, CHUNK, ARENA_KIND, GRAPHICS_HEAP, ARENA_PROTECTION) as usize != at {
        tracing::error!(at = format_args!("{at:#x}"), "constant heap: the overflow's part of the reservation was refused");
        return None;
    }
    let mut pages = vec![0usize; CHUNK / PAGE];
    let mut given = pages.len();
    if pages_for(PAGE_FLAGS, &mut given, pages.as_mut_ptr()) == 0 || given != pages.len() {
        tracing::error!("constant heap: no memory for the overflow");
        return None;
    }
    if map(at as *mut c_void, pages.len(), pages.as_ptr()).is_null() {
        tracing::error!(at = format_args!("{at:#x}"), "constant heap: the overflow's memory could not be mapped");
        return None;
    }
    *held += CHUNK;
    Some((at, CHUNK))
}

/// Called by the title's allocator where it found no room: the block's address.
extern "win64" fn give(units: u64) -> u64 {
    let base = BASE.load(Ordering::Acquire);
    let mut overflow = overflow();
    let chunks = overflow.chunks.len();
    let Some(at) = overflow.give(units as usize, || chunk(base)) else {
        // No block is worse than no title: every caller writes through what it gets.
        tracing::error!(units, held_mb = overflow.held() >> 20, "constant heap: the title's heap is full and the overflow has no memory");
        panic!("the title's constant heap is full and its overflow got no memory for {units} units");
    };
    count(&overflow);
    if overflow.chunks.len() != chunks {
        tracing::info!(
            units,
            held_mb = overflow.held() >> 20,
            "constant heap: the title's heap had no room, the overflow grows"
        );
    }
    at as u64
}

/// Called by the title's free for a block outside its heap.
extern "win64" fn take_back(at: u64, bytes: u64) {
    let mut overflow = overflow();
    if overflow.take_back(at as usize, (bytes as usize).div_ceil(UNIT)) {
        count(&overflow);
    } else if STRANGERS.fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::error!(
            at = format_args!("{at:#x}"),
            bytes,
            "constant heap: the title frees a block that is neither its heap's nor the overflow's; left alone"
        );
    }
}

/// From [`NO_RUN`]: the units go to `give`, the block to the allocator's end. The allocator's seven pushes left
/// the stack aligned, so the saved rcx and 0x28 keep it so.
fn give_stub(give: usize, given: usize) -> Vec<u8> {
    let mut code = vec![0x51, 0x48, 0x83, 0xec, 0x28, 0x48, 0x89, 0xd1, 0x48, 0xb8];
    code.extend((give as u64).to_le_bytes());
    code.extend([0xff, 0xd0, 0x48, 0x83, 0xc4, 0x28, 0x59]);
    code.extend(absolute_jump(given));
    code
}

/// From [`FREE`]: a block inside the heap (`block - base < size`, unsigned) goes on in the title's free; any
/// other goes to `take_back`, and the free returns.
fn free_stub(heap: usize, take_back: usize, free_on: usize) -> Vec<u8> {
    let mut code = vec![0x49, 0xba];
    code.extend((heap as u64).to_le_bytes());
    code.extend([0x48, 0x89, 0xc8, 0x49, 0x2b, 0x02, 0x49, 0x3b, 0x42, 0x08]);
    let inside: Vec<u8> = FREE.bytes.iter().copied().chain(absolute_jump(free_on)).collect();
    code.extend([0x73, inside.len() as u8]);
    code.extend(inside);
    code.extend([0x48, 0x83, 0xec, 0x28, 0x48, 0xb8]);
    code.extend((take_back as u64).to_le_bytes());
    code.extend([0xff, 0xd0, 0x48, 0x83, 0xc4, 0x28, 0xc3]);
    code
}

unsafe fn hook(base: usize, size: usize) -> Result<(), String> {
    let refused = |site: &Site, found: Patched| format!("{} at title+{:#x}: {found:?}", site.what, site.at);
    for site in [&RESERVE, &NO_RUN, &ALL_USED, &GIVEN, &FREE, &VIRTUAL_ALLOC, &ALLOCATE_PAGES, &MAP_PAGES] {
        // SAFETY: the caller's promise.
        let found = unsafe { matches(base, size, site) };
        if found != Patched::Done {
            return Err(refused(site, found));
        }
    }
    let free_on = base + FREE.at + FREE.bytes.len();
    let take_back = take_back as *const () as usize;
    // SAFETY: the caller's promise.
    let to_free = unsafe { emit_near_stub("the constant heap's free", base + FREE.at, |_| Some(free_stub(base + HEAP, take_back, free_on))) }
        .ok_or("no stub in reach of the title's free")?;
    let give = give as *const () as usize;
    // SAFETY: the caller's promise.
    let to_give = unsafe { emit_near_stub("the constant heap's overflow", base + NO_RUN.at, |_| Some(give_stub(give, base + GIVEN.at))) }
        .ok_or("no stub in reach of the title's allocator")?;
    let mut no_run = to_give.to_vec();
    no_run.resize(NO_RUN.bytes.len(), 0x90);
    let reserve = reserve_code(TAIL as u32);
    // The free first: no block of the overflow exists before the allocator can give one.
    for (site, code) in [(&RESERVE, &reserve[..]), (&FREE, &to_free[..]), (&NO_RUN, &no_run[..]), (&ALL_USED, &TO_NO_RUN[..])] {
        // SAFETY: the caller's promise.
        match unsafe { write(base, size, site, code) } {
            Patched::Done => {}
            left => return Err(refused(site, left)),
        }
    }
    Ok(())
}

/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its code yet.
pub unsafe fn install(base: usize, size: usize) {
    BASE.store(base, Ordering::Release);
    // SAFETY: the caller's promise.
    match unsafe { hook(base, size) } {
        Ok(()) => {
            PLACED.store(true, Ordering::Release);
            println!("constant heap: a request the title's heap has no room for is given from an overflow");
        }
        Err(why) => println!("constant heap: the title's own end when it is full stays: {why}"),
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Free {
    pub free: u32,
    pub units: u32,
}

fn free_in(bitmap: &[AtomicU32]) -> u32 {
    bitmap.iter().map(|word| word.load(Ordering::Relaxed).count_ones()).sum()
}

/// The heap's free units now, once the title has made it.
pub fn free() -> Option<Free> {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 {
        return None;
    }
    // SAFETY: the title's own globals, inside its image, which stays mapped; the title writes them once, before
    // it sets `MADE`.
    let (made, bitmap, words, units) = unsafe {
        (
            ((base + MADE) as *const u8).read_volatile(),
            ((base + BITMAP) as *const usize).read_volatile(),
            ((base + WORDS) as *const u32).read_volatile(),
            ((base + UNITS) as *const u32).read_volatile(),
        )
    };
    if made == 0 || bitmap == 0 || words == 0 || words > MOST_WORDS {
        return None;
    }
    // SAFETY: the bitmap is `words` 32-bit words of the title's general heap, made once and never given back;
    // the title changes its bits with locked instructions, which is what an atomic read sits beside.
    let bitmap = unsafe { std::slice::from_raw_parts(bitmap as *const AtomicU32, words as usize) };
    Some(Free { free: free_in(bitmap), units })
}

const EVERY: Duration = Duration::from_millis(250);
const TOLD_EVERY: Duration = Duration::from_secs(60);

/// Starts the thread that samples the heap four times a second and logs its lowest once a minute.
pub fn watch() {
    let spawned = std::thread::Builder::new().name("pengvin-constant-heap".into()).spawn(|| {
        let mut lowest: Option<Free> = None;
        let mut since = Instant::now();
        loop {
            std::thread::sleep(EVERY);
            let Some(now) = free() else {
                continue;
            };
            LOWEST.fetch_min(now.free, Ordering::Relaxed);
            if lowest.is_none_or(|lowest| now.free < lowest.free) {
                lowest = Some(now);
            }
            if since.elapsed() >= TOLD_EVERY {
                since = Instant::now();
                if let Some(lowest) = lowest.take() {
                    tracing::info!(
                        free = lowest.free,
                        units = lowest.units,
                        overflow_used_kb = OVERFLOW_USED.load(Ordering::Relaxed) >> 10,
                        overflow_most_kb = OVERFLOW_MOST.load(Ordering::Relaxed) >> 10,
                        overflow_held_mb = OVERFLOW_HELD.load(Ordering::Relaxed) >> 20,
                        "constant heap: its lowest in the last minute"
                    );
                }
            }
        }
    });
    if let Err(why) = spawned {
        tracing::warn!(%why, "constant heap: the thread that samples it could not start");
    }
}

/// For the device-loss report: where the heap and its overflow stand, and the lowest any sample saw.
pub fn at_device_loss() {
    let overflow_used_kb = OVERFLOW_USED.load(Ordering::Relaxed) >> 10;
    let overflow_most_kb = OVERFLOW_MOST.load(Ordering::Relaxed) >> 10;
    match free() {
        Some(now) => {
            let lowest = LOWEST.load(Ordering::Relaxed).min(now.free);
            tracing::error!(
                free = now.free,
                units = now.units,
                lowest,
                overflow_used_kb,
                overflow_most_kb,
                "device fault: the title's constant heap"
            );
        }
        None => tracing::error!("device fault: the title's constant heap is not made yet"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHUNK_AT: usize = 0x1000_0000;

    #[test]
    fn the_overflow_gives_blocks_apart_and_takes_them_back_unit_by_unit() {
        let mut overflow = Overflow::default();
        let mut asked = 0;
        let mut more = || {
            asked += 1;
            Some((CHUNK_AT * asked, 4 * UNIT))
        };
        let a = overflow.give(2, &mut more).unwrap();
        let b = overflow.give(2, &mut more).unwrap();
        assert_eq!((a, b), (CHUNK_AT, CHUNK_AT + 2 * UNIT), "one after the other in the chunk");
        // The chunk is spent: three units come from a second one.
        assert_eq!(overflow.give(3, &mut more), Some(2 * CHUNK_AT));
        assert_eq!((overflow.held(), overflow.used), (8 * UNIT, 7 * UNIT));

        // The title frees as its own bitmap lets it: a part of one block, then two blocks' units as one.
        assert!(overflow.take_back(a + UNIT, 1));
        assert_eq!(overflow.used, 6 * UNIT);
        assert_eq!(overflow.give(1, &mut more), Some(2 * CHUNK_AT + 3 * UNIT), "the newest chunk's last unit first");
        assert_eq!(overflow.give(1, &mut more), Some(a + UNIT), "the freed unit, and not its used neighbours");
        assert!(overflow.take_back(a, 4));
        assert_eq!(overflow.give(4, &mut more), Some(a), "both blocks' room as one run");
        // A unit freed twice is counted once.
        assert!(overflow.take_back(2 * CHUNK_AT, 3));
        assert!(overflow.take_back(2 * CHUNK_AT, 3));
        assert_eq!(overflow.used, 5 * UNIT);
        drop(more);
        assert_eq!(asked, 2, "no chunk asked while one has room");
    }

    #[test]
    #[ignore = "title: needs the title's game_scarlett_master.exe in config.toml's game"]
    fn every_site_checks_out_on_the_title() {
        let image = crate::graphics_settings::title_image().expect("game in config.toml holds the title's exe");
        for site in [&RESERVE, &NO_RUN, &ALL_USED, &GIVEN, &FREE, &VIRTUAL_ALLOC, &ALLOCATE_PAGES, &MAP_PAGES] {
            // SAFETY: a buffer holding the image.
            assert_eq!(unsafe { matches(image.as_ptr() as usize, image.len(), site) }, Patched::Done, "{}", site.what);
        }
    }
}
