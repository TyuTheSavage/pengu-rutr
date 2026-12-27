#![allow(clippy::undocumented_unsafe_blocks)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ptr::{null_mut, with_exposed_provenance_mut};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicIsize, AtomicPtr, AtomicU64, AtomicUsize, Ordering};

const CHUNK: usize = 1 << 20;
const CHUNKS: usize = 1 << 15;
const WARM_CHUNKS: isize = 192;
const GRAIN: usize = 16;
const SMALL_LOG2: usize = 10;
const SMALL: usize = 1 << SMALL_LOG2;
const LARGEST_LOG2: usize = 18;
const LARGEST: usize = 1 << LARGEST_LOG2;
const SMALL_ROOMS: usize = SMALL / GRAIN;
const ROOMS: usize = SMALL_ROOMS + 4 * (LARGEST_LOG2 - SMALL_LOG2);

#[repr(C, align(64))]
struct Chunk {
    owner: AtomicPtr<Region>,
    next: *mut Chunk,
    live: isize,
    balance: AtomicIsize,
}

struct Region {
    chunks: *mut Chunk,
    next: *mut u8,
    end: usize,
    free: [*mut u8; ROOMS],
}

struct Pool([AtomicU64; CHUNKS / 64]);

static BASE: AtomicUsize = AtomicUsize::new(0);
static WARM: Pool = Pool([const { AtomicU64::new(0) }; CHUNKS / 64]);
static WARM_COUNT: AtomicIsize = AtomicIsize::new(0);
static COLD: Pool = Pool([const { AtomicU64::new(u64::MAX) }; CHUNKS / 64]);

thread_local! {
    static HERE: Cell<*mut Region> = const { Cell::new(null_mut()) };
    static ON: Cell<bool> = const { Cell::new(false) };
}

impl Pool {
    fn take(&self) -> Option<usize> {
        self.0.iter().enumerate().find_map(|(at, word)| {
            let mut bits = word.load(Ordering::Relaxed);
            while bits != 0 {
                let bit = bits & bits.wrapping_neg();
                bits = word.fetch_and(!bit, Ordering::Acquire);
                if bits & bit != 0 {
                    return Some(at * 64 + bit.trailing_zeros() as usize);
                }
            }
            None
        })
    }

    fn put(&self, chunk: usize) {
        self.0[chunk / 64].fetch_or(1 << (chunk % 64), Ordering::Release);
    }
}

fn warm() -> Option<usize> {
    if WARM_COUNT.load(Ordering::Relaxed) <= 0 {
        return None;
    }
    let chunk = WARM.take()?;
    WARM_COUNT.fetch_sub(1, Ordering::Relaxed);
    Some(chunk)
}

fn cool(chunk: usize) {
    let at = BASE.load(Ordering::Relaxed) + chunk * CHUNK;
    unsafe { libc::madvise(with_exposed_provenance_mut(at), CHUNK, libc::MADV_DONTNEED) };
    COLD.put(chunk);
}

fn give(chunk: *mut Chunk) {
    let chunk = (chunk.addr() - BASE.load(Ordering::Relaxed)) / CHUNK;
    if WARM_COUNT.fetch_add(1, Ordering::Relaxed) < WARM_CHUNKS {
        WARM.put(chunk);
    } else {
        WARM_COUNT.fetch_sub(1, Ordering::Relaxed);
        cool(chunk);
    }
}

fn take() -> Option<*mut Chunk> {
    let chunk = warm().or_else(|| COLD.take())?;
    let chunk = with_exposed_provenance_mut::<Chunk>(BASE.load(Ordering::Relaxed) + chunk * CHUNK);
    unsafe {
        chunk.write(Chunk {
            owner: AtomicPtr::new(null_mut()),
            next: null_mut(),
            live: 0,
            balance: AtomicIsize::new(0),
        });
    }
    Some(chunk)
}

fn chunk_of(ptr: *mut u8) -> *mut Chunk {
    ptr.map_addr(|at| at & !(CHUNK - 1)).cast()
}

fn ours(ptr: *mut u8) -> bool {
    let base = BASE.load(Ordering::Relaxed);
    base != 0 && ptr.addr().wrapping_sub(base) < CHUNK * CHUNKS
}

fn room_for(layout: Layout) -> Option<usize> {
    let size = layout.size();
    if layout.align() > GRAIN || size > LARGEST {
        return None;
    }
    if size <= SMALL {
        return Some(size.saturating_sub(1) / GRAIN);
    }
    let top = (size - 1).ilog2() as usize;
    let part = (size - 1 - (1 << top)) >> (top - 2);
    Some(SMALL_ROOMS + (top - SMALL_LOG2) * 4 + part)
}

fn room_size(room: usize) -> usize {
    if room < SMALL_ROOMS {
        return (room + 1) * GRAIN;
    }
    let (top, part) = ((room - SMALL_ROOMS) / 4 + SMALL_LOG2, (room - SMALL_ROOMS) % 4);
    (1 << top) + ((part + 1) << (top - 2))
}

fn alloc(layout: Layout) -> Option<*mut u8> {
    if !ON.get() {
        return None;
    }
    let room = room_for(layout)?;
    let region = unsafe { &mut *HERE.get() };
    let mut ptr = region.free[room];
    if ptr.is_null() {
        let size = room_size(room);
        if region.end - region.next.addr() < size {
            let chunk = take()?;
            unsafe {
                (*chunk).owner = AtomicPtr::new(region);
                (*chunk).next = region.chunks;
                region.next = chunk.add(1).cast();
            }
            region.chunks = chunk;
            region.end = chunk.addr() + CHUNK;
        }
        ptr = region.next;
        region.next = unsafe { ptr.add(size) };
    } else {
        region.free[room] = unsafe { ptr.cast::<*mut u8>().read() };
    }
    unsafe { (*chunk_of(ptr)).live += 1 };
    Some(ptr)
}

fn free(ptr: *mut u8, layout: Layout) {
    let chunk = chunk_of(ptr);
    let here = HERE.get();
    unsafe {
        if !here.is_null() && (&raw const (*chunk).owner).as_ref_unchecked().load(Ordering::Relaxed) == here {
            let room = room_for(layout).unwrap_unchecked();
            ptr.cast::<*mut u8>().write((*here).free[room]);
            (*here).free[room] = ptr;
            (*chunk).live -= 1;
        } else if (&raw const (*chunk).balance).as_ref_unchecked().fetch_sub(1, Ordering::AcqRel) == 1 {
            give(chunk);
        }
    }
}

pub struct Regions;

unsafe impl GlobalAlloc for Regions {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        alloc(layout).unwrap_or_else(|| unsafe { System.alloc(layout) })
    }

    #[inline]
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if ours(ptr) {
            free(ptr, layout);
        } else {
            unsafe { System.dealloc(ptr, layout) };
        }
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        match alloc(layout) {
            Some(ptr) => {
                unsafe { ptr.write_bytes(0, layout.size()) };
                ptr
            }
            None => unsafe { System.alloc_zeroed(layout) },
        }
    }

    #[inline]
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if !ours(ptr) {
            return unsafe { System.realloc(ptr, layout, size) };
        }
        let new = unsafe { Layout::from_size_align_unchecked(size, layout.align()) };
        if room_for(layout) == room_for(new) {
            return ptr;
        }
        let to = unsafe { self.alloc(new) };
        if !to.is_null() {
            unsafe { ptr.copy_to_nonoverlapping(to, layout.size().min(size)) };
            free(ptr, layout);
        }
        to
    }
}

fn reserve() -> bool {
    static RESERVED: OnceLock<bool> = OnceLock::new();
    *RESERVED.get_or_init(|| {
        let at = unsafe {
            libc::mmap(
                null_mut(),
                CHUNK * (CHUNKS + 1),
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        };
        if at == libc::MAP_FAILED {
            return false;
        }
        BASE.store(at.expose_provenance().next_multiple_of(CHUNK), Ordering::Release);
        true
    })
}

struct Lease;

impl Lease {
    fn begin() -> Option<Self> {
        if !HERE.get().is_null() || !reserve() {
            return None;
        }
        let chunk = take()?;
        let region = unsafe { chunk.add(1).cast::<Region>() };
        unsafe {
            region.write(Region {
                chunks: chunk,
                next: region.add(1).cast::<u8>().map_addr(|at| at.next_multiple_of(GRAIN)),
                end: chunk.addr() + CHUNK,
                free: [null_mut(); ROOMS],
            });
            (*chunk).owner = AtomicPtr::new(region);
        }
        HERE.set(region);
        ON.set(true);
        Some(Self)
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        ON.set(false);
        let mut chunk = unsafe { (*HERE.replace(null_mut())).chunks };
        while !chunk.is_null() {
            let (next, live) = unsafe { ((*chunk).next, (*chunk).live) };
            let left = unsafe {
                (&raw const (*chunk).owner).as_ref_unchecked().store(null_mut(), Ordering::Relaxed);
                (&raw const (*chunk).balance).as_ref_unchecked().fetch_add(live, Ordering::AcqRel) + live
            };
            if left == 0 {
                give(chunk);
            }
            chunk = next;
        }
    }
}

pub fn scope<T>(f: impl FnOnce() -> T) -> T {
    let _lease = Lease::begin();
    f()
}

pub fn trim() {
    while let Some(chunk) = warm() {
        cool(chunk);
    }
}
