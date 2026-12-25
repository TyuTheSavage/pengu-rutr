//! Not emulated: SHAPE rate conversion, EQ, filters and flowgraph mixing; voices that need them stay silent.
#![allow(non_snake_case)]

use std::alloc::Layout;
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock, RwLockReadGuard};
use pengvin_probe::{Mutex, MutexGuard};
use std::time::Instant;

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

pub mod capture;
pub mod census;
mod repeats;
pub mod rtkit;
pub mod sink;
pub mod speakers;
pub mod wasapi;
pub mod xaudio2;

use self::wasapi::{E_FAIL, E_OUTOFMEMORY};

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

struct Block {
    size: usize,
    apu: u32,
    layout: Layout,
}

struct Heap {
    blocks: BTreeMap<usize, Block>,
    by_apu: BTreeMap<u32, usize>,
    free: BTreeMap<u32, u32>,
    created: bool,
}

static HEAP: RwLock<Heap> = RwLock::new(Heap {
    blocks: BTreeMap::new(),
    by_apu: BTreeMap::new(),
    free: BTreeMap::new(),
    created: false,
});

fn heap_read() -> RwLockReadGuard<'static, Heap> {
    HEAP.read().unwrap_or_else(|e| e.into_inner())
}

fn heap_write() -> std::sync::RwLockWriteGuard<'static, Heap> {
    HEAP.write().unwrap_or_else(|e| e.into_inner())
}

/// Device addresses start above 0, which means "none" to titles.
const APU_BASE: u32 = 0x0001_0000;

impl Heap {
    fn create(&mut self) -> bool {
        if self.created {
            return false;
        }
        self.created = true;
        self.free.insert(APU_BASE, u32::MAX);
        true
    }

    fn take(&mut self, size: u32, align: u32) -> Option<u32> {
        self.create();
        let (start, end, apu) = self.free.iter().find_map(|(&start, &end)| {
            let apu = start.checked_next_multiple_of(align)?;
            (apu.checked_add(size)? <= end).then_some((start, end, apu))
        })?;
        self.free.remove(&start);
        if start < apu {
            self.free.insert(start, apu);
        }
        if apu + size < end {
            self.free.insert(apu + size, end);
        }
        Some(apu)
    }

    fn give_back(&mut self, mut start: u32, mut end: u32) {
        if let Some((&before, &before_end)) = self.free.range(..start).next_back()
            && before_end == start
        {
            self.free.remove(&before);
            start = before;
        }
        if let Some(after_end) = self.free.remove(&end) {
            end = after_end;
        }
        self.free.insert(start, end);
    }
}

fn heap_alloc(size: usize, align: usize) -> Option<(*mut u8, u32)> {
    let layout = Layout::from_size_align(size.max(1), align.max(16)).ok()?;
    let mut heap = heap_write();
    let apu = heap.take(u32::try_from(layout.size()).ok()?, align as u32)?;
    // SAFETY: non-zero size.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
    if ptr.is_null() {
        heap.give_back(apu, apu + layout.size() as u32);
        return None;
    }
    heap.blocks
        .insert(ptr as usize, Block { size, apu, layout });
    heap.by_apu.insert(apu, ptr as usize);
    if size >= 32 << 20 {
        tracing::info!(mb = size >> 20, at = ?ptr, "audio memory for the title from our allocator");
    }
    Some((ptr, apu))
}

fn heap_free(ptr: *mut u8) {
    let mut heap = heap_write();
    let Some(block) = heap.blocks.remove(&(ptr as usize)) else {
        return;
    };
    heap.by_apu.remove(&block.apu);
    heap.give_back(block.apu, block.apu + block.layout.size() as u32);
    drop(heap);
    // SAFETY: allocated by `heap_alloc` with this layout.
    unsafe { std::alloc::dealloc(ptr, block.layout) };
}

// shortcut: the cached and non-cached heap sizes are not enforced as limits.
pub(crate) extern "win64" fn ApuCreateHeap(cached: u32, _non_cached: u32) -> HRESULT {
    const ALREADY_ALLOCATED: HRESULT = 0x8ACA_0001_u32 as i32;
    if cached == 0 {
        return E_INVALIDARG;
    }
    if !heap_write().create() {
        return ALREADY_ALLOCATED;
    }
    S_OK
}

pub(crate) extern "win64" fn ApuMapApuAddress(apu: u32) -> *mut c_void {
    heap_unmap(apu).map_or(std::ptr::null_mut(), |p| p.cast())
}

fn heap_map(ptr: usize) -> u32 {
    let heap = heap_read();
    match heap.blocks.range(..=ptr).next_back() {
        Some((&start, block)) if ptr < start + block.size.max(1) => {
            block.apu + (ptr - start) as u32
        }
        _ => 0,
    }
}

fn heap_unmap(apu: u32) -> Option<*mut u8> {
    heap_ptr(&heap_read(), apu, 1)
}

fn heap_ptr(heap: &Heap, apu: u32, len: usize) -> Option<*mut u8> {
    let (&start, &host) = heap.by_apu.range(..=apu).next_back()?;
    let offset = (apu - start) as usize;
    offset
        .checked_add(len)
        .is_some_and(|end| end <= heap.blocks[&host].size)
        .then_some((host + offset) as *mut u8)
}

fn heap_slice(heap: &Heap, apu: u32, len: usize) -> Option<&[u8]> {
    let ptr = heap_ptr(heap, apu, len)?;
    // SAFETY: inside a live heap block, which the title and the audio
    // hardware share like on the console. Holding `heap` prevents `heap_free`
    // and excludes `heap_bytes` writers.
    Some(unsafe { std::slice::from_raw_parts(ptr.cast_const(), len) })
}

fn heap_bytes(heap: &mut Heap, apu: u32, len: usize) -> Option<&mut [u8]> {
    let ptr = heap_ptr(heap, apu, len)?;
    // SAFETY: inside a live heap block, which the title and the audio
    // hardware share like on the console. Holding `&mut Heap` prevents
    // `heap_free` and excludes all other `heap_slice`/`heap_bytes` borrows.
    Some(unsafe { std::slice::from_raw_parts_mut(ptr, len) })
}

pub(crate) extern "win64" fn ApuAlloc(
    out: *mut *mut c_void,
    apu: *mut u32,
    size: u32,
    align: u32,
    _flags: u32,
) -> HRESULT {
    if out.is_null() || size == 0 || align < 4 || !align.is_power_of_two() {
        return E_INVALIDARG;
    }
    let Some((ptr, address)) = heap_alloc(size as usize, align as usize) else {
        return E_OUTOFMEMORY;
    };
    // SAFETY: checked non-null; optional out parameter checked below.
    unsafe {
        out.write(ptr.cast());
        if !apu.is_null() {
            apu.write(address);
        }
    }
    S_OK
}

pub(crate) extern "win64" fn ApuFree(ptr: *mut c_void) {
    heap_free(ptr.cast());
}

pub(crate) extern "win64" fn ApuMapVirtualAddress(ptr: *const c_void) -> u32 {
    heap_map(ptr as usize)
}

pub(crate) extern "win64" fn ApuIsVirtualAddressValid(ptr: *const c_void, align: u32) -> bool {
    let apu = heap_map(ptr as usize);
    apu != 0 && (align == 0 || apu.is_multiple_of(align))
}

#[repr(C, packed)]
pub(crate) struct ShapeContexts {
    counts: [u32; 6],
    arrays: [*mut c_void; 6],
    apu: [u32; 6],
}

/// Sizes from the C_ASSERTs in GXDK `shape{src,eqcomp,filtvol,dma,xma,pcm}context.h`.
const CONTEXT_BYTES: [usize; 6] = [32, 160, 32, 16, 64, 32];

static CONTEXTS: Mutex<Option<[usize; 6]>> = Mutex::new(None);

pub(crate) extern "win64" fn AcpHalAllocateShapeContexts(contexts: *mut ShapeContexts) -> HRESULT {
    if contexts.is_null() {
        return E_INVALIDARG;
    }
    let mut allocated = lock(&CONTEXTS);
    if allocated.is_some() {
        return E_FAIL;
    }
    // SAFETY: the title passes its request; packed fields are copied out.
    let counts = unsafe { std::ptr::addr_of!((*contexts).counts).read_unaligned() };
    let reserved = std::array::from_fn::<_, 6, _>(|i| counts[i] as usize * CONTEXT_BYTES[i]);
    tracing::info!(
        src = counts[0], eq_comp = counts[1], filt_vol = counts[2], dma = counts[3], xma = counts[4], pcm = counts[5],
        reserved_src = reserved[0], reserved_eq_comp = reserved[1], reserved_filt_vol = reserved[2], reserved_dma = reserved[3], reserved_xma = reserved[4], reserved_pcm = reserved[5],
        "audio: shape context allocation sizes"
    );
    let mut arrays: [*mut c_void; 6] = [std::ptr::null_mut(); 6];
    let mut addresses = [0u32; 6];
    for i in 0..6 {
        if counts[i] == 0 {
            continue;
        }
        let Some((ptr, apu)) = heap_alloc(counts[i] as usize * CONTEXT_BYTES[i], 256) else {
            arrays.iter().for_each(|&p| heap_free(p.cast()));
            return E_OUTOFMEMORY;
        };
        (arrays[i], addresses[i]) = (ptr.cast(), apu);
    }
    // SAFETY: as above.
    unsafe {
        std::ptr::addr_of_mut!((*contexts).arrays).write_unaligned(arrays);
        std::ptr::addr_of_mut!((*contexts).apu).write_unaligned(addresses);
    }
    *allocated = Some(arrays.map(|p| p as usize));
    let mut xma = XMA.write().unwrap_or_else(|e| e.into_inner());
    xma.array = arrays[4] as usize;
    xma.voices = (0..counts[4]).map(|_| Mutex::new(None)).collect();
    xma.left = (0..counts[4]).map(|_| Mutex::new(None)).collect();
    xma.active = (0..(counts[4] as usize).div_ceil(64))
        .map(|_| AtomicU64::new(0))
        .collect();
    S_OK
}

pub(crate) extern "win64" fn AcpHalReleaseShapeContexts() -> HRESULT {
    match lock(&CONTEXTS).take() {
        Some(arrays) => {
            *XMA.write().unwrap_or_else(|e| e.into_inner()) = Xma::EMPTY;
            arrays.iter().for_each(|&p| heap_free(p as *mut u8));
            S_OK
        }
        None => E_FAIL,
    }
}

// An XMA context (16 words in the shared context array) names up to two
// input buffers of 2 KiB packets, a ring of 256-byte output blocks the
// hardware fills with 16-bit PCM, and the read offset the title advances
// by command. Words and bit fields, as titles write them:
// 0: input 0 size in packets (0-11), loop count (12-19, 255 forever),
//    valid inputs (20-21), output size in blocks (22-26), write block
//    (27-31, hardware);
// 1: input 1 size (0-11), loop end subframe (12-13), loop start subframes
//    to skip (17-19), subframes to skip at the start (24-26), sample rate
//    (27-28: 24, 32, 44.1, 48 kHz), stereo (29), output writable (31);
// 2: read position in bits (0-25), error status (26-30), error (31);
// 3: loop start in bits (0-25); 4: loop end in bits (0-25), current input
//    (31); 5, 6: input addresses; 7: output address; 8: overlap buffer;
//    9: read block (0-4).
// Titles read back only the write block, "writable" and the read block,
// and take whatever lies between read and write.
// The overlap buffer is how a stream goes on from one context to the next: the title clears it
// for a stream's first context, and when a context's input is used up copies it to the context
// it enables for the input that follows.
// shortcut: the buffer holds a mark of ours naming the enabling whose decoder state it stands
// for, not the hardware's samples; clearing it and copying it between contexts work as there.

use pengvin_formats::xma;

const ENABLE_XMA: u32 = 5;
const ENABLE_XMAS: u32 = 6;
const DISABLE_XMA: u32 = 7;
const DISABLE_XMAS: u32 = 8;
const ADVANCE_XMA_READ: u32 = 18;

const BLOCK_BYTES: usize = 256;
const SAMPLES_PER_BLOCK: usize = BLOCK_BYTES / 2;
const INPUT_INVALID: u32 = 4;

/// The start of an overlap buffer one of our decoders stands behind: this word, the context, and
/// the enabling of it (8 bytes).
const OVERLAP_MARK: u32 = 0x5058_4f56;
const OVERLAP_MARK_BYTES: usize = 16;

struct Voice {
    stood: Option<std::sync::Arc<repeats::Stood>>,
    form: Option<(usize, u32)>,
    /// This enabling, as the context's overlap buffer names it.
    enabling: u64,
    /// What the decoder starts from: the overlap of the context whose stream this one goes on.
    carried: Option<xma::Overlap>,
    /// The decoder's overlap when the input ran out, which flushing it cleared.
    last: Option<xma::Overlap>,
    pcm: Vec<i16>,
    consumed: usize,
    skip: usize,
    ended: bool,
}

impl Voice {
    fn finished(&self) -> bool {
        self.ended && self.pcm.len() == self.consumed
    }

    /// Where the stream stands for a context that goes on with it.
    fn overlap(&self) -> Option<xma::Overlap> {
        self.last
            .clone()
            .or_else(|| self.stood.as_ref().map(|stood| stood.overlap()))
            .or_else(|| self.carried.clone())
    }
}

struct Xma {
    array: usize,
    /// One per context, `Some` while enabled; each has its own lock so one voice's command never waits on another's decode.
    voices: Vec<Mutex<Option<Voice>>>,
    /// One per context: the enabling last disabled there, and the overlap it left.
    left: Vec<Mutex<Option<(u64, xma::Overlap)>>>,
    /// Bitset of enabled voice indices so `pump` skips disabled voices without locking every slot.
    active: Vec<AtomicU64>,
}

impl Xma {
    const EMPTY: Xma = Xma {
        array: 0,
        voices: Vec::new(),
        left: Vec::new(),
        active: Vec::new(),
    };
}

/// Written only when the context arrays are allocated or released.
static XMA: RwLock<Xma> = RwLock::new(Xma::EMPTY);

fn xma() -> RwLockReadGuard<'static, Xma> {
    XMA.read().unwrap_or_else(|e| e.into_inner())
}

#[derive(Clone, Copy)]
struct Context(*mut u32);

impl Context {
    fn get(self, word: usize) -> u32 {
        // SAFETY: inside the context array; the title reads and writes it
        // concurrently, like the hardware's.
        unsafe { self.0.add(word).read_volatile() }
    }

    fn set(self, word: usize, value: u32) {
        // SAFETY: as above.
        unsafe { self.0.add(word).write_volatile(value) }
    }

    fn field(self, word: usize, shift: u32, bits: u32) -> u32 {
        (self.get(word) >> shift) & ((1 << bits) - 1)
    }

    fn set_field(self, word: usize, shift: u32, bits: u32, value: u32) {
        let mask = ((1u32 << bits) - 1) << shift;
        self.set(word, (self.get(word) & !mask) | ((value << shift) & mask));
    }

    fn rate(self) -> usize {
        [24_000, 32_000, 44_100, 48_000][self.field(1, 27, 2) as usize]
    }

    fn channels(self) -> usize {
        1 + self.field(1, 29, 1) as usize
    }
}

impl Xma {
    fn context(&self, index: u32) -> Option<Context> {
        ((index as usize) < self.voices.len() && self.array != 0)
            .then(|| Context((self.array + index as usize * 64) as *mut u32))
    }

    /// The decoder state the context's overlap buffer stands for; none when the title cleared
    /// the buffer (a stream's start) or the enabling it names is no longer kept.
    fn carried(&self, context: Context) -> Option<xma::Overlap> {
        let mut mark = [0u8; OVERLAP_MARK_BYTES];
        mark.copy_from_slice(heap_slice(&heap_read(), context.get(8), OVERLAP_MARK_BYTES)?);
        let (word, enabling) = mark.split_at(8);
        if word[..4] != OVERLAP_MARK.to_le_bytes() {
            return None;
        }
        let from = u32::from_le_bytes(word[4..].try_into().ok()?) as usize;
        let enabling = u64::from_le_bytes(enabling.try_into().ok()?);
        // Disabling moves the state from the one to the other under this lock: it is in one of them.
        let voice = lock(self.voices.get(from)?);
        if let Some(voice) = voice.as_ref().filter(|voice| voice.enabling == enabling) {
            return voice.overlap();
        }
        let left = lock(&self.left[from]);
        left.as_ref().filter(|(of, _)| *of == enabling).map(|(_, overlap)| overlap.clone())
    }

    fn enable(&self, index: u32) {
        static ENABLINGS: AtomicU64 = AtomicU64::new(1);
        let Some(context) = self.context(index) else {
            return;
        };
        let carried = self.carried(context);
        let mut slot = lock(&self.voices[index as usize]);
        context.set_field(2, 26, 6, 0);
        tracing::debug!(
            index,
            continues = carried.is_some(),
            words = ?(0..10).map(|w| format!("{:08x}", context.get(w))).collect::<Vec<_>>(),
            "XMA voice enabled"
        );
        let enabling = ENABLINGS.fetch_add(1, Ordering::Relaxed);
        if let Some(mark) = heap_bytes(&mut heap_write(), context.get(8), OVERLAP_MARK_BYTES) {
            mark[..4].copy_from_slice(&OVERLAP_MARK.to_le_bytes());
            mark[4..8].copy_from_slice(&index.to_le_bytes());
            mark[8..].copy_from_slice(&enabling.to_le_bytes());
        }
        *slot = Some(Voice {
            stood: None,
            form: None,
            enabling,
            carried,
            last: None,
            pcm: Vec::with_capacity(8192),
            consumed: 0,
            skip: context.field(1, 24, 3) as usize * xma::SUBFRAME_SAMPLES,
            ended: false,
        });
        let idx = index as usize;
        if let Some(word) = self.active.get(idx / 64) {
            word.fetch_or(1u64 << (idx % 64), Ordering::Release);
        }
        drop(slot);
        wake_decoder();
    }

    fn disable(&self, index: u32) {
        let Some(context) = self.context(index) else {
            return;
        };
        let mut slot = lock(&self.voices[index as usize]);
        let idx = index as usize;
        if let Some(word) = self.active.get(idx / 64) {
            word.fetch_and(!(1u64 << (idx % 64)), Ordering::Release);
        }
        let Some(voice) = slot.take() else {
            return;
        };
        *lock(&self.left[index as usize]) = voice.overlap().map(|overlap| (voice.enabling, overlap));
        drop(slot);
        tracing::debug!(
            index,
            read_bit = context.field(2, 0, 26),
            input_bits = context.field(0, 0, 12) * xma::PACKET_BYTES as u32 * 8,
            "XMA voice disabled"
        );
    }

    fn advance_read(&self, index: u32, blocks: u32) {
        let Some(context) = self.context(index) else {
            return;
        };
        // The decoder writes the same words.
        let mut slot = lock(&self.voices[index as usize]);
        let size = context.field(0, 22, 5).max(1);
        // The count is the title's: reduced first, so the sum stays small.
        let read = (context.field(9, 0, 5) + blocks % size) % size;
        context.set_field(9, 0, 5, read);
        if blocks > 0 {
            context.set_field(1, 31, 1, 1);
            if let Some(voice) = slot.as_mut()
                && voice.pcm.len() - voice.consumed >= SAMPLES_PER_BLOCK
                && let Ok(mut heap) = HEAP.try_write()
            {
                refill(context, voice, &mut heap);
            }
        }
        drop(slot);
        wake_decoder();
    }

    fn pump(&self, frame_buf: &mut Vec<u8>) -> bool {
        let _pass = pengvin_probe::span!("xma: a decoding pass");
        let mut playing = false;
        for (word_idx, word) in self.active.iter().enumerate() {
            let mut bits = word.load(Ordering::Acquire);
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let index = (word_idx * 64 + bit) as u32;
                let Some(context) = self.context(index) else {
                    continue;
                };
                // Release the per-voice lock between decoded frames so title commands
                // (`advance_read`, `disable`) never wait behind a multi-frame catchup burst.
                let mut empty = 0usize;
                loop {
                    let mut guard = lock(&self.voices[index as usize]);
                    let Some(voice) = guard.as_mut() else {
                        break;
                    };
                    let step = pump_step(context, voice, frame_buf, &mut empty);
                    let active = !voice.finished();
                    drop(guard);
                    playing |= active;
                    if !step {
                        break;
                    }
                }
            }
        }
        playing
    }
}

/// Runs one refill-and-decode step on `voice`, returning `true` when another step is still needed
/// to satisfy a writable output ring.
fn pump_step(
    context: Context,
    voice: &mut Voice,
    frame_buf: &mut Vec<u8>,
    empty: &mut usize,
) -> bool {
    if context.field(0, 22, 5) == 0 || voice.finished() {
        return false;
    }
    const LEAD_MS: usize = 100;
    let frames = (context.rate() * LEAD_MS).div_ceil(1000 * xma::FRAME_SAMPLES);
    let target = frames * xma::FRAME_SAMPLES * context.channels();
    if voice.pcm.len() - voice.consumed >= SAMPLES_PER_BLOCK
        && context.field(1, 31, 1) == 1
        && !refill(context, voice, &mut heap_write())
    {
        return false;
    }
    if voice.ended {
        return false;
    }
    let ahead = context.field(1, 31, 1) == 0;
    let ready = voice.pcm.len() - voice.consumed;
    if ahead && (voice.stood.is_none() || ready >= target || context.field(0, 20, 2) == 0) {
        return false;
    }
    if voice.consumed >= target || ready == 0 {
        voice.pcm.drain(..voice.consumed);
        voice.consumed = 0;
    }
    if !decode(context, voice, frame_buf) || ahead {
        return false;
    }
    if voice.pcm.len() - voice.consumed == ready {
        *empty += 1;
        if *empty >= 16 {
            return false;
        }
    } else {
        *empty = 0;
    }
    // Deliver any newly decoded samples before yielding the lock.
    if voice.pcm.len() - voice.consumed >= SAMPLES_PER_BLOCK
        && context.field(1, 31, 1) == 1
        && !refill(context, voice, &mut heap_write())
    {
        return false;
    }
    !voice.ended && context.field(1, 31, 1) == 1
}

fn refill(context: Context, voice: &mut Voice, heap: &mut Heap) -> bool {
    let size = context.field(0, 22, 5);
    if size == 0 {
        return false;
    }
    while voice.pcm.len() - voice.consumed >= SAMPLES_PER_BLOCK && context.field(1, 31, 1) == 1 {
        // The write block is the title's: taken modulo the ring before the first write.
        let write = context.field(0, 27, 5) % size;
        let Some(address) = context
            .get(7)
            .checked_add(write.saturating_mul(BLOCK_BYTES as u32))
        else {
            return false;
        };
        let Some(out) = heap_bytes(heap, address, BLOCK_BYTES) else {
            return false;
        };
        let pending = &voice.pcm[voice.consumed..];
        for (pair, &sample) in out.as_chunks_mut::<2>().0.iter_mut().zip(pending) {
            *pair = sample.to_le_bytes();
        }
        voice.consumed += SAMPLES_PER_BLOCK;
        let write = (write + 1) % size;
        context.set_field(0, 27, 5, write);
        // The read block is the title's: taken modulo the ring, else one past the end is never met and a looping stream
        // keeps filling forever (holding the voice's lock).
        if write == context.field(9, 0, 5) % size {
            context.set_field(1, 31, 1, 0);
        }
    }
    true
}

fn decode(context: Context, voice: &mut Voice, frame_buf: &mut Vec<u8>) -> bool {
    if voice.ended {
        return false;
    }
    let channels = context.channels();
    let mut current = context.field(4, 31, 1);
    let valid = context.field(0, 20, 2);
    if valid & (1 << current) == 0 {
        if valid & (1 << (1 - current)) == 0 {
            repeats::flush(voice);
            voice.ended = true;
            context.set_field(2, 26, 5, INPUT_INVALID);
            context.set_field(2, 31, 1, 1);
            return !voice.pcm.is_empty();
        }
        current = 1 - current;
        context.set_field(4, 31, 1, current);
        context.set_field(2, 0, 26, 0);
    }
    let (address, packets) = match current {
        0 => (context.get(5), context.field(0, 0, 12)),
        _ => (context.get(6), context.field(1, 0, 12)),
    };
    let heap = heap_read();
    let Some(data) = heap_slice(&heap, address & !0x7ff, packets as usize * xma::PACKET_BYTES) else {
        context.set_field(0, 20 + current, 1, 0);
        return true;
    };
    let mut at = context.field(2, 0, 26) as usize;
    if at < 32 {
        at = 32 + xma::packet(data, 0).map_or(0, |p| p.first_frame_bit as usize);
    }
    let Some(frame) = xma::read_frame_into(data, at, frame_buf) else {
        context.set_field(0, 20 + current, 1, 0);
        return true;
    };
    drop(heap);
    let start = voice.pcm.len();
    if let Err(e) = repeats::frame(voice, channels, context.rate() as u32, frame_buf, frame.bits) {
        tracing::debug!(
            at,
            bits = frame.bits,
            head = ?&frame_buf[..frame_buf.len().min(8)],
            %e,
            "XMA frame did not decode"
        );
    }
    let pcm = &mut voice.pcm;
    let mut next = frame.next.unwrap_or(0);
    let loops = context.field(0, 12, 8);
    let loop_end = context.field(4, 0, 26) as usize;
    let ends_loop = loop_end != 0
        && (frame.start == loop_end
            || (frame.start < loop_end && frame.next.is_none_or(|n| loop_end < n)));
    let looping = loops > 0 && ends_loop;
    if looping {
        let keep = (context.field(1, 12, 2) as usize + 1) * xma::SUBFRAME_SAMPLES * channels;
        pcm.truncate(start + keep);
        next = context.field(3, 0, 26) as usize;
        if loops != 255 {
            context.set_field(0, 12, 8, loops - 1);
        }
    }
    // What is still to skip is this frame's (the stream's first, or a
    // loop's first when it is its last too).
    let skip = (voice.skip * channels).min(pcm.len() - start);
    voice.skip -= skip / channels;
    pcm.drain(start..start + skip);
    if looping {
        // The loop's own skip is of its first frame, decoded next: not of
        // this one, its last.
        voice.skip = context.field(1, 17, 3) as usize * xma::SUBFRAME_SAMPLES;
    }
    if next == 0 {
        context.set_field(0, 20 + current, 1, 0);
    }
    context.set_field(2, 0, 26, next as u32);
    true
}

fn wake_decoder() {
    static DECODER: OnceLock<std::thread::Thread> = OnceLock::new();
    DECODER
        .get_or_init(|| {
            pengvin_linux::thread::spawn(
                pengvin_linux::thread::Class::Audio,
                "pengvin XMA decoder",
                0,
                || {
                    pengvin_gpu::topology::pin_background_worker();
                    pengvin_linux::thread::prefer_latency();
                    let mut frame_buf = Vec::with_capacity(xma::PACKET_BYTES);
                    loop {
                        if xma().pump(&mut frame_buf) {
                            std::thread::park_timeout(std::time::Duration::from_millis(2));
                        } else {
                            std::thread::park();
                        }
                    }
                },
            )
            .map_or_else(|_| std::thread::current(), |h| h.thread().clone())
        })
        .unpark();
}

fn xma_command(command: u32, word: impl Fn(usize) -> Option<u32>) -> bool {
    let xma = xma();
    match command {
        ENABLE_XMA => xma.enable(word(0).unwrap_or(u32::MAX)),
        DISABLE_XMA => xma.disable(word(0).unwrap_or(u32::MAX)),
        ENABLE_XMAS | DISABLE_XMAS => {
            for i in 0..xma.voices.len() as u32 {
                if word(i as usize / 32).unwrap_or(0) & (1 << (i % 32)) != 0 {
                    match command {
                        ENABLE_XMAS => xma.enable(i),
                        _ => xma.disable(i),
                    }
                }
            }
        }
        ADVANCE_XMA_READ => xma.advance_read(word(0).unwrap_or(u32::MAX), word(1).unwrap_or(0)),
        _ => return false,
    }
    true
}

const LOAD_FLOWGRAPH: u32 = 1;
const REGISTER_MESSAGES: u32 = 2;
const UNREGISTER_MESSAGES: u32 = 3;

const FLOWGRAPH_COMPLETED: u32 = 0x02;
const COMMAND_COMPLETED: u32 = 0x10;
const DISCONNECTED: u32 = 0x80;

/// Audio frames of 128 samples at 48 kHz.
const FRAMES_PER_SECOND: u64 = 375;

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Message {
    kind: u32,
    dropped: u32,
    usec: u32,
    data: [u8; 16],
}

struct State {
    connected: bool,
    mask: u32,
    messages: VecDeque<Message>,
    capacity: usize,
    dropped: u32,
    since: Instant,
}

impl State {
    fn usec(&self) -> u64 {
        self.since.elapsed().as_micros() as u64
    }

    fn frame(&self) -> u32 {
        (self.usec() * FRAMES_PER_SECOND / 1_000_000) as u32
    }

    /// A full queue drops the message and counts it in the next one that fits.
    fn post(&mut self, kind: u32, data: &[u8]) {
        if self.mask & kind == 0 {
            return;
        }
        if self.messages.len() >= self.capacity {
            self.dropped = self.dropped.saturating_add(1);
            tracing::debug!(kind, dropped = self.dropped, "coprocessor message dropped");
            return;
        }
        let mut message = Message {
            kind,
            dropped: std::mem::take(&mut self.dropped),
            usec: self.usec() as u32,
            data: [0; 16],
        };
        message.data[..data.len()].copy_from_slice(data);
        self.messages.push_back(message);
    }
}

#[repr(C)]
pub(crate) struct Acp {
    vtable: &'static AcpMethods,
    state: Mutex<State>,
}

#[repr(C)]
struct AcpMethods {
    connect: extern "win64" fn(*mut Acp, u32, u32) -> HRESULT,
    disconnect: extern "win64" fn(*mut Acp) -> HRESULT,
    submit: extern "win64" fn(*mut Acp, u32, u64, u32, *const c_void, u32) -> HRESULT,
    pop_message: extern "win64" fn(*mut Acp, *mut Message) -> bool,
    message_count: extern "win64" fn(*mut Acp) -> u32,
    release: extern "win64" fn(*mut Acp),
}

static ACP_METHODS: AcpMethods = AcpMethods {
    connect,
    disconnect,
    submit,
    pop_message,
    message_count,
    release,
};

fn state(this: *mut Acp) -> MutexGuard<'static, State> {
    // SAFETY: title code calls methods on the object `AcpHalCreate` made,
    // which lives until `release`.
    lock(unsafe { &(*this).state })
}

extern "win64" fn connect(this: *mut Acp, commands: u32, messages: u32) -> HRESULT {
    if commands == 0 {
        return E_INVALIDARG;
    }
    let mut state = state(this);
    state.connected = true;
    state.capacity = messages as usize;
    S_OK
}

extern "win64" fn disconnect(this: *mut Acp) -> HRESULT {
    let mut state = state(this);
    if !state.connected {
        return E_FAIL;
    }
    state.post(DISCONNECTED, &[]);
    state.connected = false;
    S_OK
}

extern "win64" fn submit(
    this: *mut Acp,
    command: u32,
    id: u64,
    _frame: u32,
    data: *const c_void,
    notification: u32,
) -> HRESULT {
    static SEEN: AtomicU64 = AtomicU64::new(0);
    if command < 64
        && SEEN.load(Ordering::Relaxed) & 1 << command == 0
        && SEEN.fetch_or(1 << command, Ordering::Relaxed) & 1 << command == 0
    {
        tracing::info!(command, "first coprocessor command of this kind");
    }
    let mut state = state(this);
    let word = |at: usize| -> Option<u32> {
        // SAFETY: the command's data starts with these u32 fields.
        (!data.is_null()).then(|| unsafe { data.cast::<u32>().add(at).read_unaligned() })
    };
    let done = match command {
        REGISTER_MESSAGES => {
            state.mask |= word(0).unwrap_or(0);
            true
        }
        UNREGISTER_MESSAGES => {
            state.mask &= !word(0).unwrap_or(0);
            true
        }
        LOAD_FLOWGRAPH => {
            let flowgraph = word(1).unwrap_or(0);
            state.post(FLOWGRAPH_COMPLETED, &flowgraph.to_le_bytes());
            false
        }
        _ if xma_command(command, word) => true,
        // shortcut: context updates and the other SHAPE units' commands are acknowledged, not carried out.
        _ => false,
    };
    census::shape(command, done);
    if id != 0 {
        let mut done = [0u8; 16];
        done[..4].copy_from_slice(&command.to_le_bytes());
        done[4..12].copy_from_slice(&id.to_le_bytes());
        done[12..].copy_from_slice(&state.frame().to_le_bytes());
        state.post(COMMAND_COMPLETED, &done);
    }
    if notification != 0 {
        // Hold `heap_read()` across the write so concurrent `ApuFree` cannot deallocate
        // the backing block mid-write, validate full 4-byte bounds, and write bytewise so
        // unaligned notification addresses do not trigger UB.
        let heap = heap_read();
        if let Some(word) = heap_ptr(&heap, notification, std::mem::size_of::<u32>()) {
            let bytes = 1u32.to_le_bytes();
            let dst = word.cast::<AtomicU8>();
            // SAFETY: `heap` pins at least 4 live bytes at `word`; `AtomicU8` has alignment 1.
            unsafe {
                (*dst.add(1)).store(bytes[1], Ordering::Relaxed);
                (*dst.add(2)).store(bytes[2], Ordering::Relaxed);
                (*dst.add(3)).store(bytes[3], Ordering::Relaxed);
                (*dst.add(0)).store(bytes[0], Ordering::Release);
            }
        }
    }
    S_OK
}

extern "win64" fn pop_message(this: *mut Acp, out: *mut Message) -> bool {
    let Some(message) = state(this).messages.pop_front() else {
        return false;
    };
    if !out.is_null() {
        // SAFETY: the title passes room for one message.
        unsafe { out.write_unaligned(message) };
    }
    true
}

extern "win64" fn message_count(this: *mut Acp) -> u32 {
    state(this).messages.len() as u32
}

extern "win64" fn release(this: *mut Acp) {
    // SAFETY: made by `AcpHalCreate` with `Box::into_raw`; released once.
    drop(unsafe { Box::from_raw(this) });
}

pub(crate) extern "win64" fn AcpHalCreate(out: *mut *mut Acp) -> HRESULT {
    if out.is_null() {
        return E_INVALIDARG;
    }
    let acp = Box::new(Acp {
        vtable: &ACP_METHODS,
        state: Mutex::new(State {
            connected: false,
            mask: 0,
            messages: VecDeque::new(),
            capacity: 0,
            dropped: 0,
            since: Instant::now(),
        }),
    });
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(acp)) };
    S_OK
}

pub(crate) fn module() -> HleModule {
    wasapi::register();
    xaudio2::register();
    HleModule {
        name: "audio",
        dlls: &["acphal.dll"],
        exports: vec![
            hle_export!(AcpHalAllocateShapeContexts),
            hle_export!(AcpHalReleaseShapeContexts),
            hle_export!(AcpHalCreate),
            hle_export!(ApuAlloc),
            hle_export!(ApuCreateHeap),
            hle_export!(ApuFree),
            hle_export!(ApuIsVirtualAddressValid),
            hle_export!(ApuMapApuAddress),
            hle_export!(ApuMapVirtualAddress),
        ],
    }
}
