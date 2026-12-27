#[cfg(target_feature = "avx2")]
use std::arch::x86_64::{
    __m256i, _MM_HINT_NTA, _mm_prefetch, _mm_sfence, _mm256_loadu_si256, _mm256_stream_si256,
};
#[cfg(not(target_feature = "avx2"))]
use std::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_sfence, _mm_stream_si128};
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering, fence};
use std::time::{Duration, Instant};

use pengvin_core::cuts::Cut;
use pengvin_core::switch::Switch;
use pengvin_probe::{Condvar, Mutex};

use super::{
    GRAIN, K64, Origin, State, Um, gpu_only_keep_cpu_intact, lock, map_gpu_only_keep_cpu, restore_gpu_identity,
    views_over,
};
use crate::footprint::Site;

const MIB: usize = 1 << 20;
const BYTES: usize = 100 * MIB;
const SKINS: usize = 43 * MIB + 512 * 1024;
const SKIN_BUFFER: usize = 10 * MIB + 128;
const KEPT: usize = SKINS + 3 * SKIN_BUFFER + 16;
const TABLES: usize = 84 * MIB + 512 * 1024;
const STRIPE_SHIFT: usize = 14;
const STRIPE_BYTES: usize = 1 << STRIPE_SHIFT;
const LOCKS: usize = 256;
const LINE: usize = 64;

#[repr(align(64))]
struct StripeLock(AtomicBool);

const _: () = assert!(SKINS.is_multiple_of(K64) && TABLES.is_multiple_of(K64) && KEPT <= TABLES);

pengvin_core::switch!(CARD_CONSTANTS = "dev.gpu.card_constants", Always, Live,
    "Keeps the constants the title writes each frame in the card's own memory, not in RAM read over PCIe.");
pengvin_core::switch!(CARD_SKINS = "dev.gpu.card_skins", Always, Live,
    "Keeps the title's skinning matrices in the card's own memory, not in RAM read over PCIe.");
pengvin_core::switch!(CARD_SCENE_TABLES = "dev.gpu.card_scene_tables", Always, Live,
    "Keeps the title's tables of the scene in the card's own memory, not in RAM read over PCIe.");

pub type Live = fn(usize, usize, &mut dyn FnMut(usize, usize)) -> bool;

struct Part {
    cut: Cut,
    name: &'static str,
    switch: &'static Switch,
    range: Range<usize>,
    shown: AtomicBool,
}

static PARTS: [Part; 3] = [
    Part::new(60, "constants-arena", &CARD_CONSTANTS, 0..SKINS),
    Part::new(61, "constants-skins", &CARD_SKINS, SKINS..TABLES),
    Part::new(62, "constants-tables", &CARD_SCENE_TABLES, TABLES..BYTES),
];
static AT: AtomicUsize = AtomicUsize::new(0);
static CARD: AtomicUsize = AtomicUsize::new(0);
static LIVE: OnceLock<Live> = OnceLock::new();
static SKINS_TOLD: AtomicBool = AtomicBool::new(false);
static SWEPT: AtomicUsize = AtomicUsize::new(0);
static HELD: [StripeLock; LOCKS] = [const { StripeLock(AtomicBool::new(false)) }; LOCKS];
static TWIN: Mutex<Option<Twin>> = Mutex::new(None);
static REFUSED: AtomicBool = AtomicBool::new(false);
static TOLD: AtomicBool = AtomicBool::new(false);
static TURN: Mutex<bool> = Mutex::new(false);
static TURNED: Condvar = Condvar::new();

impl Part {
    const fn new(bit: u32, name: &'static str, switch: &'static Switch, range: Range<usize>) -> Self {
        Self { cut: Cut::new(bit), name, switch, range, shown: AtomicBool::new(false) }
    }

    fn wanted(&self) -> bool {
        self.switch.on() && self.cut.on() && (self.range.start != SKINS || SKINS_TOLD.load(Ordering::Acquire))
    }

    fn turned(&self) -> bool {
        self.wanted() == self.shown.load(Ordering::Relaxed)
    }
}

struct Twin {
    memory: u64,
    at: usize,
    lead: usize,
}

struct Stripe(&'static AtomicBool);

impl Stripe {
    #[inline(always)]
    fn take(index: usize) -> Self {
        let held = &HELD[index & (LOCKS - 1)].0;
        let mut tries = 0u32;
        while held
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            while held.load(Ordering::Relaxed) {
                tries += 1;
                if tries.is_multiple_of(256) {
                    std::thread::yield_now();
                } else {
                    std::hint::spin_loop();
                }
            }
        }
        Self(held)
    }
}

impl Drop for Stripe {
    #[inline(always)]
    fn drop(&mut self) {
        unsafe { _mm_sfence() };
        self.0.store(false, Ordering::Release);
    }
}

unsafe fn stream(from: *const u8, to: *mut u8, len: usize) {
    unsafe {
        let head = to.align_offset(LINE).min(len);
        let body = (len - head) / LINE * LINE;
        if head != 0 {
            std::ptr::copy_nonoverlapping(from, to, head);
        }
        #[cfg(target_feature = "avx2")]
        {
            const CHUNK: usize = LINE * 4;
            const PREFETCH_AHEAD: usize = CHUNK * 2;
            let wide = body / CHUNK * CHUNK;
            let end_wide = head + wide;
            let mut at = head;
            while at < end_wide {
                if at + PREFETCH_AHEAD < end_wide {
                    let ahead = from.add(at + PREFETCH_AHEAD).cast::<i8>();
                    _mm_prefetch::<_MM_HINT_NTA>(ahead);
                    _mm_prefetch::<_MM_HINT_NTA>(ahead.add(LINE));
                    _mm_prefetch::<_MM_HINT_NTA>(ahead.add(LINE * 2));
                    _mm_prefetch::<_MM_HINT_NTA>(ahead.add(LINE * 3));
                }
                let src = from.add(at).cast::<__m256i>();
                let dst = to.add(at).cast::<__m256i>();
                let v0 = _mm256_loadu_si256(src);
                let v1 = _mm256_loadu_si256(src.add(1));
                let v2 = _mm256_loadu_si256(src.add(2));
                let v3 = _mm256_loadu_si256(src.add(3));
                let v4 = _mm256_loadu_si256(src.add(4));
                let v5 = _mm256_loadu_si256(src.add(5));
                let v6 = _mm256_loadu_si256(src.add(6));
                let v7 = _mm256_loadu_si256(src.add(7));
                _mm256_stream_si256(dst, v0);
                _mm256_stream_si256(dst.add(1), v1);
                _mm256_stream_si256(dst.add(2), v2);
                _mm256_stream_si256(dst.add(3), v3);
                _mm256_stream_si256(dst.add(4), v4);
                _mm256_stream_si256(dst.add(5), v5);
                _mm256_stream_si256(dst.add(6), v6);
                _mm256_stream_si256(dst.add(7), v7);
                at += CHUNK;
            }
            let end_body = head + body;
            while at < end_body {
                let src = from.add(at).cast::<__m256i>();
                let dst = to.add(at).cast::<__m256i>();
                let a = _mm256_loadu_si256(src);
                let b = _mm256_loadu_si256(src.add(1));
                _mm256_stream_si256(dst, a);
                _mm256_stream_si256(dst.add(1), b);
                at += LINE;
            }
        }
        #[cfg(not(target_feature = "avx2"))]
        for at in (head..head + body).step_by(LINE) {
            let line = from.add(at).cast::<__m128i>();
            let parts = [0, 1, 2, 3].map(|i| _mm_loadu_si128(line.add(i)));
            for (i, part) in parts.into_iter().enumerate() {
                _mm_stream_si128(to.add(at).cast::<__m128i>().add(i), part);
            }
        }
        let done = head + body;
        let tail = len - done;
        if tail != 0 {
            std::ptr::copy_nonoverlapping(from.add(done), to.add(done), tail);
        }
    }
}

fn pieces(range: Range<usize>) -> impl Iterator<Item = Range<usize>> {
    let end = range.end;
    let mut from = range.start;
    std::iter::from_fn(move || {
        let to = ((from / STRIPE_BYTES + 1) * STRIPE_BYTES).min(end);
        (from < to).then(|| std::mem::replace(&mut from, to)..to)
    })
}

fn send(base: usize, piece: Range<usize>) {
    let card = CARD.load(Ordering::Relaxed);
    let _stripe = Stripe::take(piece.start >> STRIPE_SHIFT);
    unsafe { stream((base + piece.start) as *const u8, (card + piece.start) as *mut u8, piece.len()) };
}

fn send_live(base: usize, at: usize, len: usize) -> bool {
    let Some(live) = LIVE.get().filter(|_| at >= base + TABLES && at + len <= base + BYTES) else {
        return false;
    };
    live(at, len, &mut |from, to| {
        if from < to {
            let lines = (from - base) / LINE * LINE..(to - base).next_multiple_of(LINE);
            pieces(lines).for_each(|piece| send(base, piece));
        }
    })
}

pub fn offered() -> bool {
    crate::vk::VkContext::global().is_ok_and(|ctx| ctx.driver_id != crate::vk::ffi::VK_DRIVER_ID_NVIDIA_PROPRIETARY)
}

pub(super) fn on_nvk() -> bool {
    crate::vk::VkContext::global().is_ok_and(|ctx| ctx.driver_id == crate::vk::ffi::VK_DRIVER_ID_MESA_NVK)
}

pub fn told() {
    TOLD.store(offered(), Ordering::Release);
}

pub fn set_live(live: Live) {
    let _ = LIVE.set(live);
}

pub fn skins_told() {
    SKINS_TOLD.store(true, Ordering::Release);
}

fn swept() -> Range<usize> {
    match SWEPT.load(Ordering::SeqCst) {
        0 => 0..0,
        at => at..at + SKIN_BUFFER,
    }
}

pub fn skin_streamed(at: usize, len: usize) {
    fence(Ordering::SeqCst);
    if swept().contains(&at) {
        written(at, len);
    }
}

pub(super) fn written(at: usize, len: usize) {
    if !TOLD.load(Ordering::Relaxed) {
        return;
    }
    let mut base = AT.load(Ordering::Acquire);
    if base == 0 {
        fence(Ordering::SeqCst);
        base = AT.load(Ordering::Acquire);
        if base == 0 {
            return;
        }
    }
    let (from, to) = (at.max(base), at.saturating_add(len).min(base + BYTES));
    if from >= to {
        return;
    }
    let range = from - base..to - base;
    if (SKINS..KEPT).contains(&range.start) && !swept().contains(&at) {
        SWEPT.store(at, Ordering::SeqCst);
    }
    pengvin_probe::tally!("title parameters: bytes told to the card", range.len());
    if !send_live(base, from, range.len()) {
        pieces(range).for_each(|piece| send(base, piece));
    }
    if !PARTS.iter().all(Part::turned) {
        *lock(&TURN) = true;
        TURNED.notify_one();
    }
}

pub(super) fn pause(period: Duration) {
    let until = Instant::now() + period;
    let mut turn = lock(&TURN);
    loop {
        if std::mem::take(&mut *turn) {
            drop(turn);
            let mut held = lock(&TWIN);
            if held.as_ref().is_some_and(|twin| !twin.turn()) {
                *held = None;
            }
            drop(held);
            turn = lock(&TURN);
        }
        let left = until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return;
        }
        turn = TURNED.wait_timeout(turn, left).unwrap_or_else(|e| e.into_inner()).0;
    }
}

fn shown(state: &State, at: usize, len: usize) -> bool {
    let mut next = at;
    for (from, to, id, _) in views_over(&state.views, at, at + len) {
        if from > next || !matches!(state.pools.get(id as usize), Some(Some(_))) {
            return false;
        }
        next = to;
    }
    next == at + len
}

impl Twin {
    fn make(um: &Um, at: usize) -> Option<Self> {
        if !TOLD.load(Ordering::Acquire)
            || REFUSED.load(Ordering::Relaxed)
            || !um.provider.shows_device_memory
            || !shown(&um.state(), at, BYTES)
        {
            return None;
        }
        let lead = at % GRAIN as usize;
        let bytes = (lead + BYTES).next_multiple_of(GRAIN as usize);
        if !um.ctx.device_local_fits(um.vram_mapped?, bytes as u64) {
            return None;
        }
        let (memory, cpu) = um.card_memory(bytes as u64, Origin::Ours, Site::UmPool)?;
        PARTS.iter().for_each(|part| part.cut.register(part.name));
        CARD.store(cpu + lead, Ordering::Release);
        AT.store(at, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        let began = Instant::now();
        pieces(0..BYTES).for_each(|piece| send(at, piece));
        let twin = Self { memory, at, lead };
        if !twin.turn() {
            return None;
        }
        tracing::info!(
            at = format_args!("{at:#x}"),
            mb = bytes >> 20,
            shown = ?PARTS.each_ref().map(|part| part.shown.load(Ordering::Relaxed)),
            us = began.elapsed().as_micros(),
            "title parameters: the card reads them from its own memory"
        );
        Some(twin)
    }

    fn show(&self, range: &Range<usize>) -> bool {
        map_gpu_only_keep_cpu(self.memory, (self.lead + range.start) as u64, range.len(), self.at + range.start)
    }

    fn hide(&self, range: &Range<usize>) {
        restore_gpu_identity(self.at + range.start, range.len());
    }

    fn turn(&self) -> bool {
        PARTS.iter().filter(|part| !part.turned()).all(|part| {
            let on = part.wanted();
            if !on {
                self.hide(&part.range);
            } else if !self.show(&part.range) {
                self.leave();
                return false;
            }
            part.shown.store(on, Ordering::Relaxed);
            true
        })
    }

    fn whole(&self) -> bool {
        PARTS
            .iter()
            .filter(|part| part.shown.load(Ordering::Relaxed))
            .all(|part| gpu_only_keep_cpu_intact(self.at + part.range.start) == Some(true))
    }

    fn leave(&self) {
        REFUSED.store(true, Ordering::Relaxed);
        PARTS.iter().for_each(|part| self.hide(&part.range));
        AT.store(0, Ordering::SeqCst);
        tracing::warn!(at = format_args!("{:#x}", self.at), "title parameters: the card reads them from RAM again");
    }
}

pub(super) fn keep(um: &Um, base: Option<usize>) -> bool {
    let mut held = lock(&TWIN);
    if let Some(twin) = held.as_ref() {
        if base == Some(twin.at) && twin.whole() {
            if twin.turn() {
                return PARTS[0].shown.load(Ordering::Relaxed);
            }
        } else {
            twin.leave();
        }
        *held = None;
        return false;
    }
    let Some(base) = base.filter(|_| PARTS.iter().any(Part::wanted)) else {
        return false;
    };
    *held = Twin::make(um, base);
    held.is_some() && PARTS[0].shown.load(Ordering::Relaxed)
}
