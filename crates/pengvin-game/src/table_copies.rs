use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering, fence};

use pengvin_linux::sys::process_barrier;
use pengvin_probe::{Mutex, MutexGuard};

struct Site {
    at: usize,
    store: usize,
    bytes: &'static [u8],
    base: u8,
    index: u8,
    source: u8,
}

const RAX: u8 = 0;
const RCX: u8 = 1;
const RSP: u8 = 4;
const RSI: u8 = 6;
const RDI: u8 = 7;
const R8: u8 = 8;
const R9: u8 = 9;
const R10: u8 = 10;

const SITES: [Site; 6] = [
    Site {
        at: 0x4d9f055,
        store: 4,
        bytes: &[
            0xc5, 0xfc, 0x10, 0x00, 0xc5, 0xfc, 0x11, 0x04, 0x31, 0x0f, 0xb6, 0x47, 0x0b, 0x39,
            0xc5,
        ],
        base: RCX,
        index: RSI,
        source: RAX,
    },
    Site {
        at: 0x4d9f113,
        store: 4,
        bytes: &[
            0xc5, 0xfc, 0x10, 0x00, 0xc5, 0xfc, 0x11, 0x04, 0x31, 0x0f, 0xb6, 0x47, 0x0f, 0x41,
            0x39, 0xc5,
        ],
        base: RCX,
        index: RSI,
        source: RAX,
    },
    Site {
        at: 0x4d9f1a3,
        store: 5,
        bytes: &[
            0xc4, 0xc1, 0x7c, 0x10, 0x02, 0xc4, 0xc1, 0x7c, 0x11, 0x04, 0x31, 0x44, 0x0f, 0xb6,
            0x4f, 0x0d, 0x44, 0x39, 0xc8,
        ],
        base: R9,
        index: RSI,
        source: R10,
    },
    Site {
        at: 0x4eec964,
        store: 4,
        bytes: &[
            0xc5, 0xfc, 0x10, 0x00, 0xc4, 0x81, 0x7c, 0x11, 0x04, 0x01, 0x0f, 0xb6, 0x42, 0x0b,
            0x39, 0xc5,
        ],
        base: R9,
        index: R8,
        source: RAX,
    },
    Site {
        at: 0x4eeca0e,
        store: 4,
        bytes: &[
            0xc5, 0xfc, 0x10, 0x06, 0xc4, 0xa1, 0x7c, 0x11, 0x04, 0x07, 0x0f, 0xb6, 0x72, 0x0d,
            0x39, 0xf0,
        ],
        base: RDI,
        index: R8,
        source: RSI,
    },
    Site {
        at: 0x4eeca89,
        store: 4,
        bytes: &[
            0xc5, 0xfc, 0x10, 0x00, 0xc4, 0x81, 0x7c, 0x11, 0x04, 0x02, 0x0f, 0xb6, 0x42, 0x0f,
            0x41, 0x39, 0xc6,
        ],
        base: R10,
        index: R8,
        source: RAX,
    },
];

const LANE_RECORDS: usize = 1 << 16;
const LANE_MASK: usize = LANE_RECORDS - 1;
const DESTINATIONS: usize = LANE_RECORDS * 2;
const DEST_MASK: usize = DESTINATIONS - 1;
const LANE_PUBLISHED: usize = 0;
const LANE_CLAIMED: usize = 8;
const LANE_OWNER: usize = 16;
const LANE_SHARED: usize = 24;
const LANE_LOCK: usize = 32;
const LANE_INDEX: usize = 40;
const LANE_SOURCE: usize = 48;
const LANE_DESTINATION: usize = 56;
const LANE_LINE: usize = 64;
const LANE_DSTS: usize = LANE_LINE;
const LANE_WORDS: usize = LANE_DSTS + 8 * DESTINATIONS;
const LANE_BYTES: usize = (LANE_WORDS + 32 * LANE_RECORDS).next_multiple_of(4096);
const MAX_LANES: usize = 1024;
const SHARED_LANE: usize = 0;
const BATCHED: u64 = 1;
const BATCH_SPINS: u32 = 1 << 14;
pub(crate) const TEB_LANE: usize = 0x1ff8;
const DRAIN_CHUNK: u64 = 1024;
const INITIAL_CAP: usize = 16_384;
/// Low-bit tag on `LANE_DSTS` entries written by `OwnLane::copy` when `plain_by_sign()` is active
/// and dword 3 has bit 31 clear (CBV, buffer, or null view). Descriptor slots are 32-byte aligned,
/// so bit 0 is always free and lets `CompactDrain` route the slot straight to `plain` without
/// writing or reading the 32-byte `LANE_WORDS` entry across cores.
const PLAIN_TAG: u64 = 1;

const _: () = assert!(LANE_WORDS.is_multiple_of(32) && 4096usize.is_multiple_of(LANE_LINE));
const _: () = assert!(4096 - LANE_LINE + LANE_WORDS + 32 * LANE_RECORDS <= LANE_BYTES);
const _: () = assert!(TEB_LANE + 8 <= 0x2000 && LANE_DESTINATION + 8 <= LANE_DSTS);

fn store_len(site: &Site) -> usize {
    if site.bytes[site.store] == 0xc5 { 5 } else { 6 }
}

fn lea_rcx(base: u8, index: u8) -> Option<[u8; 4]> {
    if base & 7 == 5 || base == RSP || index == RSP {
        return None;
    }
    let rex = 0x48 | (index >> 3) << 1 | base >> 3;
    Some([rex, 0x8d, 0x0c, (index & 7) << 3 | (base & 7)])
}

#[derive(Clone, Copy)]
enum Label {
    Publish,
    Fence,
    Check,
    Claim,
    Done,
    Unlock,
    Shared,
    Spin,
    Pause,
    GateSpin,
}

const SLOT_LAST: u8 = 31;
const PAGE_MASK: u64 = pengvin_linux::mem::PAGE as u64 - 1;

#[repr(align(64))]
struct CopyGate {
    fenced: AtomicBool,
    slot: AtomicU64,
}

static COPY_GATE: CopyGate = CopyGate { fenced: AtomicBool::new(false), slot: AtomicU64::new(0) };
static ASYMMETRIC: AtomicU8 = AtomicU8::new(0);
static REWRITE_BATCHES: Mutex<usize> = Mutex::new(0);

#[inline(always)]
fn asymmetric() -> bool {
    match ASYMMETRIC.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => init_asymmetric(),
    }
}

#[cold]
#[inline(never)]
extern "win64" fn init_asymmetric() -> bool {
    let ok = process_barrier();
    ASYMMETRIC.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
    ok
}

const JZ: &[u8] = &[0x0f, 0x84];
const JNE: &[u8] = &[0x0f, 0x85];
const JMP: &[u8] = &[0xe9];

#[derive(Default)]
struct Code {
    bytes: Vec<u8>,
    labels: [Option<usize>; 10],
    jumps: Vec<(usize, Label)>,
}

impl Code {
    fn put(&mut self, bytes: &[u8]) {
        self.bytes.extend_from_slice(bytes);
    }

    fn put_u32(&mut self, value: usize) -> Option<()> {
        self.put(&u32::try_from(value).ok()?.to_le_bytes());
        Some(())
    }

    fn mark(&mut self, label: Label) {
        self.labels[label as usize] = Some(self.bytes.len());
    }

    fn jump(&mut self, op: &[u8], to: Label) {
        self.put(op);
        self.jumps.push((self.bytes.len(), to));
        self.put(&[0; 4]);
    }

    fn back_to(&mut self, stub: usize, to: usize) -> Option<()> {
        let rel = i32::try_from(to as i64 - (stub + self.bytes.len() + 5) as i64).ok()?;
        self.put(JMP);
        self.put(&rel.to_le_bytes());
        Some(())
    }

    fn finish(mut self) -> Option<Vec<u8>> {
        for (at, to) in std::mem::take(&mut self.jumps) {
            let target = self.labels[to as usize]?;
            let rel = i32::try_from(target as i64 - (at + 4) as i64).ok()?;
            self.bytes[at..at + 4].copy_from_slice(&rel.to_le_bytes());
        }
        Some(self.bytes)
    }
}

fn stub_code(site: &Site, at: usize, stub: usize, shared: usize) -> Option<Vec<u8>> {
    if [site.base, site.index].contains(&RSP) || !matches!(site.source, RAX | R10 | RSI) {
        return None;
    }
    let len = site.store + store_len(site);
    let disp8 = |field: usize| u8::try_from(field).ok();
    let mut c = Code::default();
    c.put(&[0x50, 0x51, 0x52]);
    c.put(&lea_rcx(site.base, site.index)?);
    c.put(&[0x65, 0x48, 0x8b, 0x14, 0x25]);
    c.put_u32(TEB_LANE)?;
    c.put(&[0x48, 0x85, 0xd2]);
    c.jump(JZ, Label::Shared);
    c.put(&[0x64, 0x48, 0x8b, 0x04, 0x25, 0, 0, 0, 0]);
    c.put(&[0x48, 0x3b, 0x42, disp8(LANE_OWNER)?]);
    c.jump(JNE, Label::Shared);
    c.mark(Label::Publish);
    if site.source == RAX {
        c.put(&[0x48, 0x8b, 0x44, 0x24, 0x10]);
    }
    c.put(&[0x48 | ((site.source >> 3) << 2), 0x89, 0x42 | ((site.source & 7) << 3), disp8(LANE_SOURCE)?]);
    if asymmetric() {
        c.put(&[0x48, 0x89, 0x4a, disp8(LANE_DESTINATION)?]);
        c.put(&[0xa0]);
        c.put(&(&raw const COPY_GATE.fenced as u64).to_le_bytes());
        c.put(&[0x84, 0xc0]);
        c.jump(JNE, Label::Fence);
    } else {
        c.jump(JMP, Label::Fence);
    }
    c.mark(Label::Claim);
    c.put(&[0x48, 0xff, 0x42, disp8(LANE_CLAIMED)?]);
    c.put(&[0x52]);
    c.put(&[0x48, 0x8b, 0x44, 0x24, 0x18]);
    c.put(&[0x48, 0x8b, 0x4c, 0x24, 0x10]);
    c.put(&[0x48, 0x8b, 0x54, 0x24, 0x08]);
    c.put(&site.bytes[..len]);
    c.put(&[0x48, 0x8b, 0x14, 0x24]);
    c.put(&[0x48, 0x8b, 0x4a, disp8(LANE_DESTINATION)?]);
    c.put(&[0x48, 0x8b, 0x42, disp8(LANE_PUBLISHED)?]);
    c.put(&[0x25]);
    c.put_u32(DEST_MASK)?;
    c.put(&[0x48, 0x89, 0x8c, 0xc2]);
    c.put_u32(LANE_DSTS)?;
    c.put(&[0x25]);
    c.put_u32(LANE_MASK)?;
    c.put(&[0xc1, 0xe0, 0x05]);
    c.put(&[0xc5, 0xfc, 0x11, 0x84, 0x02]);
    c.put_u32(LANE_WORDS)?;
    c.put(&[0x48, 0xff, 0x42, disp8(LANE_PUBLISHED)?]);
    c.put(&[0x48, 0xc7, 0x42, disp8(LANE_DESTINATION)?, 0, 0, 0, 0]);
    c.put(&[0x80, 0x7a, disp8(LANE_SHARED)?, 0]);
    c.jump(JNE, Label::Unlock);
    c.mark(Label::Done);
    c.put(&[0x5a, 0x5a, 0x59, 0x58]);
    c.back_to(stub, at + len)?;
    c.mark(Label::Unlock);
    c.put(&[0xc7, 0x42, disp8(LANE_LOCK)?, 0, 0, 0, 0]);
    c.jump(JMP, Label::Done);
    c.mark(Label::Shared);
    c.put(&[0x48, 0xba]);
    c.put(&(shared as u64).to_le_bytes());
    c.mark(Label::Spin);
    c.put(&[0x83, 0x7a, disp8(LANE_LOCK)?, 0]);
    c.jump(JNE, Label::Pause);
    c.put(&[0xb8, 1, 0, 0, 0]);
    c.put(&[0x87, 0x42, disp8(LANE_LOCK)?]);
    c.put(&[0x85, 0xc0]);
    c.jump(JZ, Label::Publish);
    c.mark(Label::Pause);
    c.put(&[0xf3, 0x90]);
    c.jump(JMP, Label::Spin);
    c.mark(Label::Fence);
    c.put(&[0x48, 0x87, 0x4a, disp8(LANE_DESTINATION)?]);
    c.mark(Label::Check);
    c.put(&[0x48, 0xa1]);
    c.put(&(&raw const COPY_GATE.slot as u64).to_le_bytes());
    c.put(&[0x48, 0x85, 0xc0]);
    c.jump(JZ, Label::Claim);
    c.put(&[0x48, 0x83, 0xe8, SLOT_LAST]);
    for slot in [LANE_SOURCE, LANE_DESTINATION] {
        c.put(&[0x48, 0x8b, 0x4a, disp8(slot)?]);
        c.put(&[0x48, 0x29, 0xc1, 0x81, 0xe1]);
        c.put_u32(PAGE_MASK as usize)?;
        c.put(&[0x83, 0xf9, 2 * SLOT_LAST]);
        c.jump(&[0x0f, 0x86], Label::GateSpin);
    }
    c.jump(JMP, Label::Claim);
    c.mark(Label::GateSpin);
    c.put(&[0xf3, 0x90]);
    c.jump(JMP, Label::Check);
    c.finish()
}

fn rewrite_order() -> MutexGuard<'static, usize> {
    REWRITE_BATCHES.lock().unwrap_or_else(|e| e.into_inner())
}

fn end_rewrites(batches: usize) {
    if batches == 0 && COPY_GATE.fenced.load(Ordering::Relaxed) {
        COPY_GATE.fenced.store(false, Ordering::Release);
    }
}

pub fn with_rewrite_batch(rewrite: &mut dyn FnMut()) {
    struct Batch;

    impl Drop for Batch {
        fn drop(&mut self) {
            let mut batches = rewrite_order();
            *batches -= 1;
            end_rewrites(*batches);
        }
    }

    *rewrite_order() += 1;
    let _batch = Batch;
    rewrite();
}

struct SlotGuard {
    batches: MutexGuard<'static, usize>,
}

impl Drop for SlotGuard {
    fn drop(&mut self) {
        COPY_GATE.slot.store(0, Ordering::Release);
        end_rewrites(*self.batches);
    }
}

#[inline]
fn overlaps_page_offset(slot: u64, address: u64) -> bool {
    let first = slot.wrapping_sub(u64::from(SLOT_LAST));
    address.wrapping_sub(first) & PAGE_MASK <= u64::from(2 * SLOT_LAST)
}

fn close_in(lanes: &Lanes, at: u64) -> Option<SlotGuard> {
    if at == 0 || at & PAGE_MASK > PAGE_MASK - u64::from(SLOT_LAST) {
        return None;
    }
    let gate = SlotGuard { batches: rewrite_order() };
    if asymmetric() && !COPY_GATE.fenced.load(Ordering::Relaxed) {
        COPY_GATE.fenced.store(true, Ordering::Release);
        if !process_barrier() {
            COPY_GATE.fenced.store(false, Ordering::Release);
            return None;
        }
    }
    COPY_GATE.slot.store(at, Ordering::SeqCst);
    for l in 0..lanes.made() {
        let lane = lanes.lane(l);
        let mut dst = field(lane, LANE_DESTINATION).load(Ordering::Acquire);
        let mut spins = 0;
        while dst == BATCHED {
            spins += 1;
            if spins > BATCH_SPINS {
                return None;
            }
            std::hint::spin_loop();
            dst = field(lane, LANE_DESTINATION).load(Ordering::Acquire);
        }
        if dst != 0 && (overlaps_page_offset(at, dst) || overlaps_page_offset(at, field(lane, LANE_SOURCE).load(Ordering::Relaxed))) {
            return None;
        }
    }
    Some(gate)
}

pub fn try_rewrite(at: u64, write: &mut dyn FnMut() -> Option<bool>) -> Option<bool> {
    let _gate = close_in(&LANES, at)?;
    write()
}

pub struct OwnLane(usize);

#[allow(clippy::missing_safety_doc)]
impl OwnLane {
    #[inline]
    pub unsafe fn get() -> Option<Self> {
        let lane: usize;
        unsafe {
            std::arch::asm!("mov {}, gs:[{}]", out(reg) lane, const TEB_LANE, options(nostack, readonly, preserves_flags));
        }
        (lane != 0 && field(lane, LANE_OWNER).load(Ordering::Relaxed) == this_thread()).then_some(Self(lane))
    }

    #[inline(always)]
    fn enter(&self, sources: &[usize], slots: &[usize]) {
        let batch = field(self.0, LANE_DESTINATION);
        if asymmetric() {
            batch.store(BATCHED, Ordering::Relaxed);
            std::sync::atomic::compiler_fence(Ordering::SeqCst);
            if !COPY_GATE.fenced.load(Ordering::Relaxed) {
                return;
            }
        }
        self.enter_fenced(sources.as_ptr(), slots.as_ptr(), sources.len().min(slots.len()));
    }

    #[cold]
    #[inline(never)]
    extern "win64" fn enter_fenced(&self, sources: *const usize, slots: *const usize, count: usize) {
        let [sources, slots] = [sources, slots].map(|at| unsafe { std::slice::from_raw_parts(at, count) });
        let batch = field(self.0, LANE_DESTINATION);
        loop {
            batch.swap(BATCHED, Ordering::SeqCst);
            let closed = COPY_GATE.slot.load(Ordering::SeqCst);
            if closed == 0 || !sources.iter().chain(slots).any(|&at| overlaps_page_offset(closed, at as u64)) {
                return;
            }
            batch.store(0, Ordering::Release);
            while COPY_GATE.slot.load(Ordering::Relaxed) == closed {
                std::hint::spin_loop();
            }
        }
    }

    #[inline(always)]
    pub unsafe fn copy(&self, sources: &[usize], slots: &[usize]) {
        let count = sources.len().min(slots.len());
        unsafe { Self::copy_win64(self.0, sources.as_ptr(), slots.as_ptr(), count) };
    }

    #[inline(never)]
    #[target_feature(enable = "avx2")]
    pub unsafe extern "win64" fn copy_win64(
        lane: usize,
        sources: *const usize,
        slots: *const usize,
        count: usize,
    ) {
        let sources = unsafe { std::slice::from_raw_parts(sources, count) };
        let slots = unsafe { std::slice::from_raw_parts(slots, count) };
        unsafe { Self(lane).copy_with(sources, slots, PLAIN_BY_SIGN_READY.load(Ordering::Relaxed)) };
    }

    #[inline(always)]
    pub fn raw(&self) -> usize {
        self.0
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn copy_with(&self, sources: &[usize], slots: &[usize], apart: bool) {
        use std::arch::x86_64::{
            __m256i, _mm256_castsi256_ps, _mm256_loadu_si256, _mm256_movemask_ps,
            _mm256_storeu_si256,
        };

        let count = sources.len().min(slots.len());
        self.enter(sources, slots);
        let claimed = field(self.0, LANE_CLAIMED);
        claimed.store(claimed.load(Ordering::Relaxed) + count as u64, Ordering::Relaxed);
        std::sync::atomic::compiler_fence(Ordering::SeqCst);
        let published = field(self.0, LANE_PUBLISHED);
        let first = published.load(Ordering::Relaxed);
        let dsts_base = (self.0 + LANE_DSTS) as *mut u64;
        let words_base = (self.0 + LANE_WORDS) as *mut u8;
        for (i, (&source, &slot)) in sources.iter().zip(slots).enumerate() {
            let index = first as usize + i;
            unsafe {
                let words = _mm256_loadu_si256(source as *const __m256i);
                _mm256_storeu_si256(slot as *mut __m256i, words);
                let is_plain = apart
                    && (slot & 1) == 0
                    && (_mm256_movemask_ps(_mm256_castsi256_ps(words)) & 8) == 0;
                AtomicU64::from_ptr(dsts_base.add(index & DEST_MASK))
                    .store((slot as u64) | u64::from(is_plain), Ordering::Relaxed);
                if !is_plain {
                    _mm256_storeu_si256(
                        words_base.add(32 * (index & LANE_MASK)).cast::<__m256i>(),
                        words,
                    );
                }
            }
        }
        published.store(first + count as u64, Ordering::Release);
        field(self.0, LANE_DESTINATION).store(0, Ordering::Release);
    }
}

pub type CompactCopy = (u64, [u32; 8]);

pub type CompactSink = fn(&[CompactCopy], &[u64], u64, u64, u64, &[u64]);

static PLAIN_BY_SIGN: OnceLock<fn() -> bool> = OnceLock::new();
/// Cached snapshot of `plain_by_sign()` refreshed on every `CompactDrain::drain_batch_observed`
/// so `OwnLane::copy` checks a single relaxed atomic instead of an indirect `OnceLock` callback.
static PLAIN_BY_SIGN_READY: AtomicBool = AtomicBool::new(false);

pub fn set_plain_by_sign(sure: fn() -> bool) {
    let _ = PLAIN_BY_SIGN.set(sure);
    PLAIN_BY_SIGN_READY.store(sure(), Ordering::Relaxed);
}

fn plain_by_sign() -> bool {
    let apart = PLAIN_BY_SIGN.get().is_some_and(|sure| sure());
    PLAIN_BY_SIGN_READY.store(apart, Ordering::Relaxed);
    apart
}

pub(crate) struct Lanes {
    at: [AtomicUsize; MAX_LANES],
    made: AtomicUsize,
    free: pengvin_probe::Mutex<Vec<usize>>,
}

static LANES: Lanes = Lanes::new();

#[inline]
fn field(lane: usize, at: usize) -> &'static AtomicU64 {
    unsafe { &*((lane + at) as *const AtomicU64) }
}

fn lane_offset(index: usize) -> usize {
    index * LANE_LINE % 4096
}

fn map_lane(index: usize) -> Option<usize> {
    let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
    let at = unsafe {
        libc::mmap(std::ptr::null_mut(), LANE_BYTES, libc::PROT_READ | libc::PROT_WRITE, flags, -1, 0)
    };
    (at != libc::MAP_FAILED).then(|| at as usize + lane_offset(index))
}

fn this_thread() -> u64 {
    let at: u64;
    unsafe { std::arch::asm!("mov {}, fs:[0]", out(reg) at, options(nostack, readonly, preserves_flags)) };
    at
}

impl Lanes {
    const fn new() -> Self {
        Self {
            at: [const { AtomicUsize::new(0) }; MAX_LANES],
            made: AtomicUsize::new(0),
            free: pengvin_probe::Mutex::new(Vec::new()),
        }
    }

    #[inline]
    fn made(&self) -> usize {
        self.made.load(Ordering::Acquire)
    }

    #[inline]
    fn lane(&self, index: usize) -> usize {
        self.at[index].load(Ordering::Acquire)
    }

    fn make(&self, index: usize) -> Option<usize> {
        let lane = map_lane(index)?;
        field(lane, LANE_INDEX).store(index as u64, Ordering::Relaxed);
        if index == SHARED_LANE {
            field(lane, LANE_SHARED).store(1, Ordering::Relaxed);
        }
        self.at[index].store(lane, Ordering::Release);
        self.made.store(index + 1, Ordering::Release);
        Some(lane)
    }

    fn shared_in(&self, _free: &mut Vec<usize>) -> Option<usize> {
        if self.made() == 0 {
            return self.make(SHARED_LANE);
        }
        Some(self.lane(SHARED_LANE))
    }

    fn shared(&self) -> Option<usize> {
        self.shared_in(&mut self.free.lock().unwrap_or_else(|e| e.into_inner()))
    }

    fn take(&self, teb: usize, owner: u64) {
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        if self.shared_in(&mut free).is_none() {
            return;
        }
        let lane = match free.pop() {
            Some(index) => self.lane(index),
            None => {
                let made = self.made();
                let Some(lane) = (made < MAX_LANES).then(|| self.make(made)).flatten() else {
                    static TOLD: std::sync::Once = std::sync::Once::new();
                    TOLD.call_once(|| {
                        tracing::warn!(lanes = made, "table copies: no lane left for a thread; its copies take the shared one")
                    });
                    return;
                };
                lane
            }
        };
        field(lane, LANE_OWNER).store(owner, Ordering::Release);
        unsafe { ((teb + TEB_LANE) as *mut usize).write(lane) };
    }

    fn give(&self, teb: usize) {
        let lane = unsafe { ((teb + TEB_LANE) as *mut usize).replace(0) };
        if lane == 0 {
            return;
        }
        field(lane, LANE_OWNER).store(0, Ordering::Release);
        let index = field(lane, LANE_INDEX).load(Ordering::Relaxed) as usize;
        self.free.lock().unwrap_or_else(|e| e.into_inner()).push(index);
    }

    fn issued(&self) -> u64 {
        (0..self.made())
            .map(|l| field(self.lane(l), LANE_CLAIMED).load(Ordering::SeqCst))
            .sum()
    }
}

impl Drop for Lanes {
    fn drop(&mut self) {
        for l in 0..self.made() {
            let base = self.lane(l) - lane_offset(l);
            unsafe { libc::munmap(base as *mut libc::c_void, LANE_BYTES) };
        }
    }
}

pub fn lane_taken(teb: usize) {
    LANES.take(teb, this_thread());
}

pub fn lane_given(teb: usize) {
    LANES.give(teb);
}

pub fn issued() -> u64 {
    LANES.issued()
}

/// # Safety
/// `base..base+size` is the title's image, which stays mapped, and no title code runs while its
/// stores are rewritten.
pub unsafe fn watch(
    base: usize,
    size: usize,
    sink: CompactSink,
    begin_epoch: fn() -> u64,
) -> Result<bool, &'static str> {
    use crate::frame_rate::Patched;

    let Some(shared) = LANES.shared() else {
        return Err("Not enough memory to track texture changes.");
    };
    let mut hooked = 0;
    for site in &SITES {
        let compared = crate::resolution::Site {
            at: site.at,
            what: "a table writer",
            bytes: site.bytes,
        };
        let found = unsafe { crate::resolution::matches(base, size, &compared) };
        let at = base + site.at;
        let done = if found != Patched::Done {
            found
        } else {
            match unsafe {
                pengvin_loader::near::emit_near_stub("a table write noted", at, |stub| stub_code(site, at, stub, shared))
            } {
                None => Patched::Failed("no stub within reach"),
                Some(jump) => {
                    let mut code = jump.to_vec();
                    let len = site.store + store_len(site);
                    code.resize(len, 0x90);
                    let store = crate::resolution::Site {
                        at: site.at,
                        what: "a table copy",
                        bytes: &site.bytes[..len],
                    };
                    unsafe { crate::resolution::write(base, size, &store, &code) }
                }
            }
        };
        if done == Patched::Done {
            hooked += 1;
        } else {
            tracing::warn!(
                site = format_args!("{:#x}", site.at + site.store),
                ?done,
                "table copies: a table writer is left alone"
            );
        }
    }
    tracing::info!(
        hooked,
        of = SITES.len(),
        "table copies: the title's table writers hand what they copy to the slot map"
    );
    if hooked != SITES.len() {
        return Err("Could not track texture changes in this build of the title.");
    }
    *DRAIN.lock().unwrap_or_else(|e| e.into_inner()) = Some(Box::new(CompactDrain::new(&LANES, sink, begin_epoch)));
    let worker =
        pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Io, "table copies", 0, || {
            pin_worker();
            let mut pace = DrainPace::Idle;
            loop {
                match pace {
                    DrainPace::Immediate => std::thread::yield_now(),
                    DrainPace::Short => {
                        std::thread::park_timeout(std::time::Duration::from_micros(250));
                    }
                    DrainPace::Idle => {
                        std::thread::park_timeout(std::time::Duration::from_millis(4));
                    }
                }
                pace = drain_background_paced();
                if let Some(scan) = SCAN_AHEAD.get() {
                    scan();
                }
            }
        });
    if let Err(why) = worker {
        tracing::warn!(%why, "no table copy reader");
        return Ok(false);
    }
    Ok(true)
}

static WORKER_PIN: AtomicUsize = AtomicUsize::new(0);

pub fn set_worker_pin(pin: fn()) {
    WORKER_PIN.store(pin as usize, Ordering::Relaxed);
}

fn pin_worker() {
    let pin = WORKER_PIN.load(Ordering::Relaxed);
    if pin != 0 {
        // SAFETY: only `set_worker_pin` stores here, and only a `fn()`.
        let pin = unsafe { std::mem::transmute::<usize, fn()>(pin) };
        pin();
    }
}

struct CompactDrain<'a> {
    lanes: &'a Lanes,
    advanced: Box<[(usize, u64); MAX_LANES]>,
    /// Each lane's `claimed` as the previous drain read it once it had read every lane's
    /// `published`: a record below it was claimed before then, and is a straggler when it comes
    /// only now.
    prev_claimed: Box<[u64; MAX_LANES]>,
    claimed: Box<[u64; MAX_LANES]>,
    taken: Box<[u64; MAX_LANES]>,
    sink: CompactSink,
    begin_epoch: fn() -> u64,
    records: Vec<CompactCopy>,
    plain: Vec<u64>,
    stragglers: Vec<u64>,
    prev_epoch: u64,
}

struct Drained {
    lost: u64,
    unmapped: u64,
    next: u64,
    epoch: u64,
}

static DRAIN: pengvin_probe::Mutex<Option<Box<CompactDrain<'static>>>> = pengvin_probe::Mutex::new(None);
static POOL_SCAN_LOCK: pengvin_probe::Mutex<()> = pengvin_probe::Mutex::new(());
static POOL_SCAN: [AtomicU64; MAX_LANES] = [const { AtomicU64::new(0) }; MAX_LANES];

pub fn scan_pool_writes(
    pool_start: u64,
    pool_bytes: u64,
    mark_slot: fn(u64),
    mark_all: fn(),
) {
    if pool_start == 0 || pool_bytes == 0 {
        return;
    }
    let made = LANES.made();
    let any_new = (0..made).any(|l| {
        field(LANES.lane(l), LANE_PUBLISHED).load(Ordering::Acquire) != POOL_SCAN[l].load(Ordering::Acquire)
    });
    if !any_new {
        return;
    }
    let _guard = POOL_SCAN_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    scan_lanes_for_pool(&LANES, &POOL_SCAN, pool_start, pool_bytes, mark_slot, mark_all);
}

#[inline]
fn record_dst_raw(lane: usize, index: u64) -> u64 {
    field(lane, LANE_DSTS + 8 * (index as usize & DEST_MASK)).load(Ordering::Relaxed)
}

#[inline]
fn record_dst(lane: usize, index: u64) -> u64 {
    record_dst_raw(lane, index) & !PLAIN_TAG
}

#[inline]
fn record_words(lane: usize, index: u64) -> [u32; 8] {
    let k = index as usize & LANE_MASK;
    unsafe { ((lane + LANE_WORDS + 32 * k) as *const [u32; 8]).read_volatile() }
}

#[inline]
fn first_whole(lane: usize, from: u64, capacity: usize) -> u64 {
    fence(Ordering::Acquire);
    let claimed = field(lane, LANE_CLAIMED).load(Ordering::Relaxed);
    from.max(claimed.saturating_sub(capacity as u64))
}

fn scan_lanes_for_pool(
    lanes: &Lanes,
    cursors: &[AtomicU64; MAX_LANES],
    pool_start: u64,
    pool_bytes: u64,
    mark_slot: fn(u64),
    mark_all: fn(),
) {
    for (l, cursor) in cursors.iter().enumerate().take(lanes.made()) {
        scan_lane_for_pool(lanes.lane(l), cursor, pool_start, pool_bytes, mark_slot, mark_all);
    }
}

fn scan_lane_for_pool(
    lane: usize,
    cursor: &AtomicU64,
    pool_start: u64,
    pool_bytes: u64,
    mark_slot: fn(u64),
    mark_all: fn(),
) {
    let published = field(lane, LANE_PUBLISHED).load(Ordering::Acquire);
    let mut next = cursor.load(Ordering::Relaxed);
    if published == next {
        return;
    }
    let mut dsts = [0u64; DRAIN_CHUNK as usize];
    let mut lost = published - next > DESTINATIONS as u64;
    next = next.max(published.saturating_sub(DESTINATIONS as u64));
    let mut marked = u64::MAX;
    while next < published {
        let end = published.min(next + DRAIN_CHUNK);
        for i in next..end {
            dsts[(i - next) as usize] = record_dst(lane, i);
        }
        let whole = first_whole(lane, next, DESTINATIONS);
        lost |= whole > next;
        for i in whole..end {
            let dst = dsts[(i - next) as usize];
            let off = dst.wrapping_sub(pool_start);
            if off < pool_bytes && (off >> 11 != marked || off & 31 != 0) {
                mark_slot(dst);
                marked = off >> 11;
            }
        }
        next = end;
    }
    if lost {
        mark_all();
    }
    // Release store after all `mark_slot` / `mark_all` calls so the lock-free fast path never
    // returns before every scanned record's dirty bit is visible.
    cursor.store(next, Ordering::Release);
}

static SCAN_AHEAD: OnceLock<fn()> = OnceLock::new();

pub fn set_scan_ahead(scan: fn()) {
    let _ = SCAN_AHEAD.set(scan);
}

pub fn scan_pool_writes_ahead(pool_start: u64, pool_bytes: u64, mark_slot: fn(u64), mark_all: fn()) {
    if pool_start == 0 || pool_bytes == 0 {
        return;
    }
    for (l, cursor) in POOL_SCAN.iter().enumerate().take(LANES.made()) {
        let lane = LANES.lane(l);
        if field(lane, LANE_PUBLISHED).load(Ordering::Acquire) == cursor.load(Ordering::Acquire) {
            continue;
        }
        let Ok(_guard) = POOL_SCAN_LOCK.try_lock() else {
            return;
        };
        scan_lane_for_pool(lane, cursor, pool_start, pool_bytes, mark_slot, mark_all);
    }
}

fn recover(lane: usize, from: u64, to: u64, reread: &mut Vec<u64>) -> u64 {
    if to - from <= LANE_RECORDS as u64 {
        let start = reread.len();
        reread.extend((from..to).map(|i| record_dst(lane, i)));
        if first_whole(lane, from, DESTINATIONS) == from {
            return 0;
        }
        reread.truncate(start);
    }
    to - from
}

impl<'a> CompactDrain<'a> {
    fn new(lanes: &'a Lanes, sink: CompactSink, begin_epoch: fn() -> u64) -> Self {
        Self {
            lanes,
            advanced: Box::new([(0, 0); MAX_LANES]),
            prev_claimed: Box::new([0; MAX_LANES]),
            claimed: Box::new([0; MAX_LANES]),
            taken: Box::new([0; MAX_LANES]),
            sink,
            begin_epoch,
            records: Vec::with_capacity(INITIAL_CAP),
            plain: Vec::with_capacity(INITIAL_CAP),
            stragglers: Vec::new(),
            prev_epoch: 0,
        }
    }

    fn drain_batch(&mut self) -> Drained {
        self.drain_batch_observed(|_| {})
    }

    // `before_count` runs before each lane's counter is read, so a test can place a writer between two reads.
    fn drain_batch_observed(&mut self, mut before_count: impl FnMut(usize)) -> Drained {
        self.drain_batch_with(plain_by_sign(), &mut before_count)
    }

    fn drain_batch_with(&mut self, apart: bool, mut before_count: impl FnMut(usize)) -> Drained {
        let epoch = (self.begin_epoch)();
        let made = self.lanes.made();
        let mut advanced = 0;
        let mut total = 0;
        for l in 0..made {
            before_count(l);
            let taken = field(self.lanes.lane(l), LANE_PUBLISHED).load(Ordering::SeqCst);
            total += taken;
            if taken != self.taken[l] {
                self.advanced[advanced] = (l, self.taken[l]);
                advanced += 1;
                self.taken[l] = taken;
            }
        }
        // Claims read once all lanes were: a record claimed below this second reading may predate one this drain takes, so the next drain hands it over as a straggler.
        let made = self.lanes.made();
        for l in 0..made {
            self.claimed[l] = field(self.lanes.lane(l), LANE_CLAIMED).load(Ordering::SeqCst);
        }
        let mut lost = 0u64;
        let mut unmapped = 0;
        for k in 0..advanced {
            let (l, mut next) = self.advanced[k];
            let taken = self.taken[l];
            let lane = self.lanes.lane(l);
            if taken - next > LANE_RECORDS as u64 {
                let first = taken - LANE_RECORDS as u64;
                lost += first - next;
                unmapped += recover(lane, next, first, &mut self.stragglers);
                next = first;
            }
            let late = self.prev_claimed[l];
            while next < taken {
                let end = taken.min(next + DRAIN_CHUNK);
                let start = self.records.len();
                let plain_start = self.plain.len();
                if apart {
                    let mut tags = [0u8; DRAIN_CHUNK as usize];
                    for (offset, i) in (next..end).enumerate() {
                        let raw = record_dst_raw(lane, i);
                        let dst = raw & !PLAIN_TAG;
                        if raw & PLAIN_TAG != 0 {
                            self.plain.push(dst);
                            tags[offset] = 1;
                        } else {
                            let words = record_words(lane, i);
                            if words[3] >> 31 == 0 {
                                self.plain.push(dst);
                                tags[offset] = 1;
                            } else {
                                self.records.push((dst, words));
                            }
                        }
                    }
                    let whole = first_whole(lane, next, LANE_RECORDS);
                    if whole > next {
                        let gone = (whole.min(end) - next) as usize;
                        let gone_plain = tags[..gone].iter().map(|&t| usize::from(t)).sum::<usize>();
                        let gone_rec = gone - gone_plain;
                        self.plain.drain(plain_start..plain_start + gone_plain);
                        self.records.drain(start..start + gone_rec);
                        lost += gone as u64;
                        unmapped += recover(lane, next, whole.min(end), &mut self.stragglers);
                    }
                    if whole < late.min(end) {
                        let skip = (whole - next) as usize;
                        let want = (late.min(end) - whole) as usize;
                        let mut pi = plain_start;
                        let mut ri = start;
                        for &t in &tags[skip..skip + want] {
                            if t != 0 {
                                self.stragglers.push(self.plain[pi]);
                                pi += 1;
                            } else {
                                self.stragglers.push(self.records[ri].0);
                                ri += 1;
                            }
                        }
                    }
                } else {
                    let mut tagged_fallback = Vec::new();
                    for i in next..end {
                        let raw = record_dst_raw(lane, i);
                        let dst = raw & !PLAIN_TAG;
                        if raw & PLAIN_TAG != 0 {
                            // `OwnLane::copy` skipped `LANE_WORDS` under `plain_by_sign`; if it ever
                            // flipped off mid-flight, force a reread via `stragglers` instead of
                            // consuming stale ring words.
                            self.records.push((dst, [0; 8]));
                            tagged_fallback.push(i);
                        } else {
                            self.records.push((dst, record_words(lane, i)));
                        }
                    }
                    let whole = first_whole(lane, next, LANE_RECORDS);
                    if whole > next {
                        let gone = (whole.min(end) - next) as usize;
                        self.records.drain(start..start + gone);
                        lost += gone as u64;
                        unmapped += recover(lane, next, whole.min(end), &mut self.stragglers);
                    }
                    for i in whole..late.min(end) {
                        self.stragglers.push(self.records[start + (i - whole) as usize].0);
                    }
                    for i in tagged_fallback {
                        if i >= whole {
                            self.stragglers.push(self.records[start + (i - whole) as usize].0);
                        }
                    }
                }
                next = end;
            }
        }
        std::mem::swap(&mut self.prev_claimed, &mut self.claimed);
        Drained { lost, unmapped, next: total, epoch }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DrainPace {
    /// A lane overflowed or saw a heavy burst: drain again without waiting.
    Immediate,
    /// Records came, or a claim was still in flight: re-check soon without spinning.
    Short,
    /// Normal cadence (1 ms).
    Idle,
}

fn drain_with_guard(mut guard: MutexGuard<'static, Option<Box<CompactDrain<'static>>>>) -> DrainPace {
    let Some(d) = guard.as_mut() else {
        return DrainPace::Idle;
    };
    let Drained { lost, unmapped, next, epoch } = d.drain_batch();
    let count = d.records.len() + d.plain.len();
    if count != 0 || lost != 0 {
        (d.sink)(&d.records, &d.plain, unmapped, next, d.prev_epoch, &d.stragglers);
        d.records.clear();
        d.plain.clear();
        d.stragglers.clear();
    }
    d.prev_epoch = if unmapped == 0 { epoch } else { 0 };
    if lost != 0 || count >= LANE_RECORDS / 4 {
        DrainPace::Immediate
    } else {
        DrainPace::Idle
    }
}

fn drain_background_paced() -> DrainPace {
    let guard = match DRAIN.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return DrainPace::Short,
    };
    drain_with_guard(guard)
}

fn drain_now_paced() -> DrainPace {
    drain_with_guard(DRAIN.lock().unwrap_or_else(|e| e.into_inner()))
}

pub fn drain_now() {
    let _ = drain_now_paced();
}

/// A stand-in for a title thread and its table writer, for tests here and in the crates that write
/// the slots the title copies into.
#[cfg(any(test, feature = "testing"))]
pub mod testing {
    use super::*;

    pub(super) const TEB_WORDS: usize = 0x2000 / 8;

    pub(super) fn set_gs(base: usize) {
        const ARCH_SET_GS: libc::c_int = 0x1001;
        // SAFETY: the test thread's own `GS:`, which nothing else of it uses on Linux.
        let done = unsafe { libc::syscall(libc::SYS_arch_prctl, ARCH_SET_GS, base) };
        assert_eq!(done, 0, "{}", std::io::Error::last_os_error());
    }

    fn mov_reg_reg(code: &mut Vec<u8>, dst: u8, src: u8) {
        let rex = 0x48 | ((src >> 3) << 2) | (dst >> 3);
        let modrm = 0xc0 | ((src & 7) << 3) | (dst & 7);
        code.extend([rex, 0x89, modrm]);
    }

    pub(super) fn build_trampoline(
        site: &Site,
        stub_fn: impl FnOnce(usize, usize) -> Option<Vec<u8>>,
    ) -> extern "win64" fn(usize, usize, usize) {
        const R11: u8 = 11;
        const R12: u8 = 12;
        const R13: u8 = 13;
        let mut page = vec![0xccu8; 4096];
        let len = site.store + store_len(site);
        let stub_off = 256usize;
        let ret_off = 768usize;
        let fake_at = ret_off - len;

        let stub = stub_fn(fake_at, stub_off).expect("stub_code returned None");
        assert!(stub_off + stub.len() <= fake_at);

        let mut entry = vec![
            0x53, 0x55, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57,
        ];
        mov_reg_reg(&mut entry, R11, RCX);
        mov_reg_reg(&mut entry, R12, 2);
        mov_reg_reg(&mut entry, R13, R8);
        mov_reg_reg(&mut entry, site.base, R11);
        mov_reg_reg(&mut entry, site.index, R12);
        mov_reg_reg(&mut entry, site.source, R13);
        let jmp_rel = (stub_off as i64 - (entry.len() as i64 + 5)) as i32;
        entry.push(0xe9);
        entry.extend(jmp_rel.to_le_bytes());
        assert!(entry.len() <= stub_off);

        // Return epilogue at ret_off: restore non-volatile regs and return.
        let epilogue = [
            0x41, 0x5f, 0x41, 0x5e, 0x41, 0x5d, 0x41, 0x5c, 0x5f, 0x5e, 0x5d, 0x5b, 0xc3,
        ];

        page[..entry.len()].copy_from_slice(&entry);
        page[stub_off..stub_off + stub.len()].copy_from_slice(&stub);
        page[ret_off..ret_off + epilogue.len()].copy_from_slice(&epilogue);
        let code = pengvin_linux::mem::code(&page).unwrap().as_ptr();
        // SAFETY: the entry above is win64 code taking three registers.
        unsafe { std::mem::transmute(code) }
    }

    /// The calling thread as a title thread with a lane of its own, and the first table writer's
    /// stub as the title runs it. The lane is given back when this is dropped, on the same thread.
    pub struct TitleCopier {
        teb: Box<[u64; TEB_WORDS]>,
        call: extern "win64" fn(usize, usize, usize),
    }

    impl TitleCopier {
        pub fn enter() -> Self {
            let mut teb = Box::new([0u64; TEB_WORDS]);
            teb[0x48 / 8] = u64::from(pengvin_linux::thread::tid());
            let at = teb.as_mut_ptr() as usize;
            LANES.take(at, this_thread());
            set_gs(at);
            let shared = LANES.shared().expect("a shared lane");
            let site = &SITES[0];
            let call = build_trampoline(site, |at, stub| stub_code(site, at, stub, shared));
            Self { teb, call }
        }

        /// Copies the eight words at `src` to `dst` as the title's table writer does.
        ///
        /// # Safety
        /// `src` is readable and `dst` writable for 32 bytes.
        pub unsafe fn copy(&self, dst: *mut [u32; 8], src: *const [u32; 8]) {
            (self.call)(dst as usize, 0, src as usize);
        }
    }

    impl Drop for TitleCopier {
        fn drop(&mut self) {
            set_gs(0);
            LANES.give(self.teb.as_mut_ptr() as usize);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::testing::{TEB_WORDS, build_trampoline, set_gs};
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    struct TitleThread<'a> {
        teb: Box<[u64; TEB_WORDS]>,
        lanes: &'a Lanes,
    }

    impl<'a> TitleThread<'a> {
        fn enter(lanes: &'a Lanes) -> Self {
            let mut teb = Box::new([0u64; TEB_WORDS]);
            teb[0x48 / 8] = u64::from(pengvin_linux::thread::tid());
            lanes.take(teb.as_ptr() as usize, this_thread());
            set_gs(teb.as_ptr() as usize);
            Self { teb, lanes }
        }

        fn at(&self) -> usize {
            self.teb.as_ptr() as usize
        }

        fn lane(&self) -> usize {
            self.teb[TEB_LANE / 8] as usize
        }

        fn current(&self) {
            set_gs(self.at());
        }
    }

    impl Drop for TitleThread<'_> {
        fn drop(&mut self) {
            set_gs(0);
            self.lanes.give(self.at());
        }
    }

    fn copier(lanes: &Lanes, site: &Site) -> extern "win64" fn(usize, usize, usize) {
        let shared = lanes.shared().expect("a shared lane");
        build_trampoline(site, |at, stub| stub_code(site, at, stub, shared))
    }

    fn in_flight(drain: &CompactDrain) -> bool {
        (0..drain.lanes.made()).any(|l| drain.prev_claimed[l] != drain.taken[l])
    }

    fn noop_compact_sink(_: &[CompactCopy], _: &[u64], _: u64, _: u64, _: u64, _: &[u64]) {}

    fn noop_begin_epoch() -> u64 {
        1
    }

    fn published(lane: usize) -> u64 {
        field(lane, LANE_PUBLISHED).load(Ordering::SeqCst)
    }

    fn claimed(lane: usize) -> &'static AtomicU64 {
        field(lane, LANE_CLAIMED)
    }

    #[test]
    fn compact_all_six_sites_copy_and_record_accurately() {
        let lanes = Box::new(Lanes::new());
        let thread = TitleThread::enter(&lanes);
        let mut drain = CompactDrain::new(&lanes, noop_compact_sink, noop_begin_epoch);
        let mut dsts = vec![[0u32; 8]; SITES.len()];
        let srcs: Vec<[u32; 8]> = (0..SITES.len())
            .map(|i| std::array::from_fn(|w| 0x2000_0000 + (i as u32) * 16 + w as u32))
            .collect();

        for (num, site) in SITES.iter().enumerate() {
            let call = copier(&lanes, site);
            let base = dsts.as_mut_ptr() as usize;
            let index = num * 32;
            let src = &srcs[num] as *const [u32; 8] as usize;
            call(base, index, src);
            assert_eq!(dsts[num], srcs[num], "compact site {num} payload mismatch");
        }

        let drained = drain.drain_batch();
        assert_eq!(drained.lost, 0);
        assert!(!in_flight(&drain));
        assert_eq!(drained.next, SITES.len() as u64);
        assert_eq!(lanes.issued(), SITES.len() as u64);
        assert_eq!(published(thread.lane()), SITES.len() as u64, "the thread's own lane took every copy");
        assert_eq!(published(lanes.lane(SHARED_LANE)), 0);
        assert_eq!(drain.records.len(), SITES.len());
        for (num, &(got_dst, got_words)) in drain.records.iter().enumerate() {
            let expected_dst = (dsts.as_ptr() as usize + num * 32) as u64;
            assert_eq!(got_dst, expected_dst);
            assert_eq!(got_words, srcs[num], "compact site {num} lane words mismatch");
        }
    }

    #[test]
    fn compact_ring_concurrent_race_writes_zero_wrong_slots() {
        const THREADS: usize = 6;
        const ITERS: usize = 200_000;
        let lanes = Box::new(Lanes::new());
        let lanes: &Lanes = &lanes;
        let call = copier(lanes, &SITES[0]);
        let call_addr = call as usize;
        let done = AtomicBool::new(false);
        let ready = &std::sync::Barrier::new(THREADS + 1);
        let (final_next, records, lost) = std::thread::scope(|s| {
            let reader = s.spawn(|| {
                let mut drain = CompactDrain::new(lanes, noop_compact_sink, noop_begin_epoch);
                let (mut records, mut lost) = (0u64, 0u64);
                ready.wait();
                loop {
                    let finished = done.load(Ordering::Acquire);
                    let drained = drain.drain_batch();
                    assert!(drained.next <= lanes.issued(), "drained exceeded issued");
                    records += drain.records.len() as u64;
                    lost += drained.lost;
                    drain.records.clear();
                    drain.stragglers.clear();
                    if finished {
                        assert!(!in_flight(&drain), "a claim is left after all writers joined");
                        return (drained.next, records, lost);
                    }
                    std::thread::yield_now();
                }
            });
            let writers: Vec<_> = (0..THREADS)
                .map(|tid| {
                    s.spawn(move || {
                        let _teb = TitleThread::enter(lanes);
                        ready.wait();
                        let f: extern "win64" fn(usize, usize, usize) =
                            unsafe { std::mem::transmute(call_addr) };
                        let src = [0xB000_0000u32 + tid as u32; 8];
                        let mut dst = vec![[0u32; 8]; 64];
                        let base = dst.as_mut_ptr() as usize;
                        let src_ptr = &src as *const [u32; 8] as usize;
                        for i in 0..ITERS {
                            f(base, (i & 63) * 32, src_ptr);
                        }
                        for (k, d) in dst.iter().enumerate() {
                            assert_eq!(*d, src, "compact thread {tid} slot {k} corrupted");
                        }
                    })
                })
                .collect();
            for w in writers {
                w.join().unwrap();
            }
            done.store(true, Ordering::Release);
            reader.join().unwrap()
        });
        assert_eq!(lanes.issued(), (THREADS * ITERS) as u64);
        assert_eq!(final_next, lanes.issued());
        assert_eq!(records + lost, final_next);
        let own = (1..lanes.made()).filter(|&l| published(lanes.lane(l)) > 0).count();
        assert_eq!(own, THREADS, "every writer had a lane of its own");
        assert_eq!(published(lanes.lane(SHARED_LANE)), 0);
    }

    #[test]
    fn compact_ring_wrap_and_behind_on_one_shard_still_drains_others() {
        let lanes = Box::new(Lanes::new());
        let first = TitleThread::enter(&lanes);
        let call = copier(&lanes, &SITES[0]);
        let src = [77u32; 8];
        let mut dst = [0u32; 8];
        let total = LANE_RECORDS + 29;
        for _ in 0..total {
            call(&mut dst as *mut [u32; 8] as usize, 0, &src as *const [u32; 8] as usize);
        }
        let mut drain = CompactDrain::new(&lanes, noop_compact_sink, noop_begin_epoch);
        let drained = drain.drain_batch();
        assert_eq!((drained.lost, drained.unmapped), (29, 0));
        assert_eq!(drain.stragglers, vec![dst.as_ptr() as u64; 29]);
        assert!(!in_flight(&drain));
        assert_eq!(drain.records.len(), LANE_RECORDS);
        assert_eq!(drained.next, total as u64);
        drain.records.clear();

        claimed(first.lane()).fetch_add(1, Ordering::AcqRel);
        let second = TitleThread::enter(&lanes);
        let other = [0x1111_2222u32; 8];
        call(&mut dst as *mut [u32; 8] as usize, 0, &other as *const [u32; 8] as usize);
        let drained = drain.drain_batch();
        assert_eq!(drained.lost, 0);
        assert!(in_flight(&drain), "the first lane's claim is in flight");
        assert_eq!(drained.next, total as u64 + 1);
        assert_eq!(drain.records, vec![(&dst as *const [u32; 8] as u64, other)]);
        assert!(drained.next < lanes.issued());
        drop(second);
        first.current();
    }

    #[test]
    fn a_copy_that_meets_the_closed_gate_stores_only_once_it_opens() {
        let lanes = Box::new(Lanes::new());
        let lanes: &Lanes = &lanes;
        lanes.shared().expect("a shared lane");
        let call = copier(lanes, &SITES[0]) as usize;
        let src = [0x6a7e_0000u32, 1, 2, 3, 4, 5, 6, 7];
        #[repr(align(32))]
        struct Slot([u32; 8]);
        let mut dest = Slot([0u32; 8]);
        let slot = &mut dest.0;
        let at = &raw mut *slot as usize;
        let (lane_of, returned) = (AtomicU64::new(0), AtomicBool::new(false));
        std::thread::scope(|s| {
            let gate = close_in(lanes, at as u64).unwrap();
            s.spawn(|| {
                let thread = TitleThread::enter(lanes);
                lane_of.store(thread.lane() as u64, Ordering::Release);
                let f: extern "win64" fn(usize, usize, usize) = unsafe { std::mem::transmute(call) };
                f(at, 0, &raw const src as usize);
                returned.store(true, Ordering::Release);
            });
            let start = std::time::Instant::now();
            loop {
                let lane = lane_of.load(Ordering::Acquire) as usize;
                if lane != 0 && field(lane, LANE_DESTINATION).load(Ordering::Acquire) == at as u64 {
                    break;
                }
                assert!(!returned.load(Ordering::Acquire) && start.elapsed().as_secs() < 5);
                std::thread::yield_now();
            }
            let lane = lane_of.load(Ordering::Acquire) as usize;
            assert!(!returned.load(Ordering::Acquire), "the copy went through the closed gate");
            // SAFETY: the test's own slot, which only the stub writes.
            assert_eq!(unsafe { (at as *const [u32; 8]).read_volatile() }, [0; 8], "stored while the gate was closed");
            assert_eq!((claimed(lane).load(Ordering::SeqCst), published(lane)), (0, 0), "a waiting copy holds no claim");
            drop(gate);
        });
        assert!(returned.load(Ordering::Acquire));
        assert_eq!(*slot, src);
        let mut drain = CompactDrain::new(lanes, noop_compact_sink, noop_begin_epoch);
        let drained = drain.drain_batch();
        assert_eq!((drained.lost, drained.next, in_flight(&drain)), (0, 1, false));
        assert_eq!(drain.records, vec![(at as u64, src)]);
    }

    #[test]
    fn an_active_copy_refuses_rewrites_of_either_page_offset() {
        let lanes = Box::new(Lanes::new());
        let thread = TitleThread::enter(&lanes);
        let lane = thread.lane();
        field(lane, LANE_SOURCE).store(0x20a0, Ordering::Relaxed);
        field(lane, LANE_DESTINATION).store(0x1000, Ordering::SeqCst);
        for at in [0x1000, 0x20a0, 0x30a0] {
            assert!(close_in(&lanes, at).is_none());
            assert!(close_in(&lanes, at + 31).is_none());
            assert!(close_in(&lanes, at - 32).is_some());
        }
        field(lane, LANE_DESTINATION).store(0, Ordering::Release);
        assert!(close_in(&lanes, 0x1000).is_some());
    }
}

#[cfg(test)]
mod pool_scan_tests {
    use super::*;
    use pengvin_probe::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_LOCK: Mutex<()> = Mutex::new(());
    static MARKED_SLOTS: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    static MARK_ALL_COUNT: AtomicU64 = AtomicU64::new(0);

    fn rec_slot(slot: u64) {
        MARKED_SLOTS.lock().unwrap().push(slot);
    }

    fn rec_all() {
        MARK_ALL_COUNT.fetch_add(1, Ordering::Relaxed);
    }

    fn reset_rec() {
        MARKED_SLOTS.lock().unwrap().clear();
        MARK_ALL_COUNT.store(0, Ordering::Relaxed);
    }

    #[test]
    fn compact_pool_scan_filters_pool_and_handles_lapped_ring() {
        let _lock = TEST_LOCK.lock().unwrap();
        reset_rec();
        let lanes = Box::new(Lanes::new());
        for l in 0..4 {
            lanes.make(l).expect("a lane");
        }
        let cursors: [AtomicU64; MAX_LANES] = std::array::from_fn(|_| AtomicU64::new(0));
        let pool_start = 0x1_0000_0000u64;
        let pool_bytes = 10 << 20;

        let write_rec = |l: usize, idx: u64, dst: u64| {
            let lane = lanes.lane(l);
            let k = idx as usize & DEST_MASK;
            unsafe { ((lane + LANE_DSTS + 8 * k) as *mut u64).write_volatile(dst) };
            field(lane, LANE_CLAIMED).store(idx + 1, Ordering::Release);
            field(lane, LANE_PUBLISHED).store(idx + 1, Ordering::Release);
        };

        write_rec(0, 0, pool_start + 64);
        write_rec(0, 1, pool_start + pool_bytes);
        write_rec(0, 2, pool_start + pool_bytes - 32);
        write_rec(3, 0, pool_start - 32);
        write_rec(3, 1, pool_start + 4096);

        scan_lanes_for_pool(&lanes, &cursors, pool_start, pool_bytes, rec_slot, rec_all);
        assert_eq!(MARK_ALL_COUNT.load(Ordering::Relaxed), 0);
        assert_eq!(
            *MARKED_SLOTS.lock().unwrap(),
            vec![pool_start + 64, pool_start + pool_bytes - 32, pool_start + 4096]
        );
        assert_eq!(cursors[0].load(Ordering::Acquire), 3);
        assert_eq!(cursors[3].load(Ordering::Acquire), 2);

        reset_rec();
        scan_lanes_for_pool(&lanes, &cursors, pool_start, pool_bytes, rec_slot, rec_all);
        assert!(MARKED_SLOTS.lock().unwrap().is_empty());
        assert_eq!(MARK_ALL_COUNT.load(Ordering::Relaxed), 0);

        reset_rec();
        let lapped = DESTINATIONS as u64 + 10;
        for idx in 10..lapped {
            write_rec(1, idx, pool_start + 8192);
        }
        scan_lanes_for_pool(&lanes, &cursors, pool_start, pool_bytes, rec_slot, rec_all);
        assert_eq!(MARK_ALL_COUNT.load(Ordering::Relaxed), 1, "a lapped lane marks the whole pool");
        assert_eq!(cursors[1].load(Ordering::Acquire), lapped);
        assert!(MARKED_SLOTS.lock().unwrap().iter().all(|&s| s == pool_start + 8192));
    }

    #[test]
    fn plain_tag_skips_lane_words_and_strips_tag_on_drain_and_pool_scan() {
        let _lock = TEST_LOCK.lock().unwrap();
        reset_rec();
        let lanes = Box::new(Lanes::new());
        let lane = lanes.make(0).expect("a lane");
        let pool_start = 0x2_0000_0000u64;
        let pool_bytes = 4 << 20;
        let poison = [0xFFFF_FFFFu32; 8];
        let image_words = [1, 2, 3, 0x8000_0004, 5, 6, 7, 8];
        let plain_words = [1, 2, 3, 0x0000_0004, 5, 6, 7, 8];
        // Pre-fill LANE_WORDS with bit 31 set so any erroneous read of LANE_WORDS for a
        // PLAIN_TAG entry would misclassify it as an image record.
        for idx in 0..4usize {
            unsafe { ((lane + LANE_WORDS + 32 * idx) as *mut [u32; 8]).write_volatile(poison) };
        }
        // 0: tagged plain (no LANE_WORDS written), 1: untagged image, 2: untagged plain (asm stub), 3: tagged plain
        let d0 = pool_start + 64;
        let d1 = pool_start + 96;
        let d2 = pool_start + 128;
        let d3 = pool_start + 160;
        field(lane, LANE_DSTS + 8 * 0).store(d0 | PLAIN_TAG, Ordering::Relaxed);
        field(lane, LANE_DSTS + 8 * 1).store(d1, Ordering::Relaxed);
        unsafe { ((lane + LANE_WORDS + 32 * 1) as *mut [u32; 8]).write_volatile(image_words) };
        field(lane, LANE_DSTS + 8 * 2).store(d2, Ordering::Relaxed);
        unsafe { ((lane + LANE_WORDS + 32 * 2) as *mut [u32; 8]).write_volatile(plain_words) };
        field(lane, LANE_DSTS + 8 * 3).store(d3 | PLAIN_TAG, Ordering::Relaxed);
        field(lane, LANE_CLAIMED).store(4, Ordering::Release);
        field(lane, LANE_PUBLISHED).store(4, Ordering::Release);

        // Pool scan strips PLAIN_TAG cleanly.
        let cursors: [AtomicU64; MAX_LANES] = std::array::from_fn(|_| AtomicU64::new(0));
        scan_lanes_for_pool(&lanes, &cursors, pool_start, pool_bytes, rec_slot, rec_all);
        assert_eq!(*MARKED_SLOTS.lock().unwrap(), vec![d0]);

        // CompactDrain with `apart = true` routes d0, d2, d3 to `plain` without reading poison words at 0 and 3.
        fn noop_sink(_: &[CompactCopy], _: &[u64], _: u64, _: u64, _: u64, _: &[u64]) {}
        fn noop_epoch() -> u64 { 1 }
        let mut drain = CompactDrain::new(&lanes, noop_sink, noop_epoch);
        let drained = drain.drain_batch_with(true, |_| {});
        assert_eq!((drained.lost, drained.next), (0, 4));
        assert_eq!(drain.plain, vec![d0, d2, d3]);
        assert_eq!(drain.records, vec![(d1, image_words)]);

        // End-to-end AVX2 `OwnLane::copy_with(..., true)` test: plain slot skips LANE_WORDS
        // (leaving poison intact), while image slot writes LANE_WORDS and leaves bit 0 clear.
        if is_x86_feature_detected!("avx2") {
            let lane2 = lanes.make(1).expect("a second lane");
            for idx in 0..2usize {
                unsafe { ((lane2 + LANE_WORDS + 32 * idx) as *mut [u32; 8]).write_volatile(poison) };
            }
            #[repr(align(32))]
            struct Aligned([[u32; 8]; 2]);
            let srcs = Aligned([plain_words, image_words]);
            let mut dsts = Aligned([[0u32; 8]; 2]);
            let src_ptrs = [&srcs.0[0] as *const [u32; 8] as usize, &srcs.0[1] as *const [u32; 8] as usize];
            let dst_ptrs = [&mut dsts.0[0] as *mut [u32; 8] as usize, &mut dsts.0[1] as *mut [u32; 8] as usize];
            unsafe { OwnLane(lane2).copy_with(&src_ptrs, &dst_ptrs, true) };
            assert_eq!(dsts.0[0], plain_words);
            assert_eq!(dsts.0[1], image_words);
            assert_eq!(record_dst_raw(lane2, 0), dst_ptrs[0] as u64 | PLAIN_TAG);
            assert_eq!(record_dst_raw(lane2, 1), dst_ptrs[1] as u64);
            assert_eq!(record_words(lane2, 0), poison, "plain copy must not touch LANE_WORDS");
            assert_eq!(record_words(lane2, 1), image_words, "image copy must write LANE_WORDS");
            drain.plain.clear();
            drain.records.clear();
            let drained2 = drain.drain_batch_with(true, |_| {});
            assert_eq!(drained2.lost, 0);
            assert_eq!(drain.plain, vec![dst_ptrs[0] as u64]);
            assert_eq!(drain.records, vec![(dst_ptrs[1] as u64, image_words)]);
        }
    }
}
