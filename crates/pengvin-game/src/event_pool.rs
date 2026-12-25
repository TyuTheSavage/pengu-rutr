//! Retail `1.0.2.1` fix for the title's 64-bit bitmask pool allocators (`+0x55D_43A0` and
//! `+0x0AD_5DB0`).
//!
//! The title's batch-job event pool (`+0x9FE_5BC0`, 40 auto-reset `HANDLE` slots tracked by the
//! 64-bit free bitmask at `+0x9FE_5F00`) allocates slots at `+0x55D_43A0` using a 32-bit mask
//! rotation (`mov edx, 0xfffffffe; rol edx, cl; movsxd rdx, edx; and rdx, rax`) and without
//! checking for an empty mask:
//!
//! 1. **Bit-31 upper-half wipe:** when slot 31 is allocated, `rol(0xfffffffe, 31) == 0x7fffffff`
//!    (sign bit 0), so `movsxd` zero-extends the upper 32 bits and `and rdx, rax` clears bits
//!    `32..39`, permanently leaking those 8 event handles and shrinking the 40-slot pool to 32.
//! 2. **Bit-32..39 non-clearing:** if any bit `>= 32` is ever the lowest set bit, the 32-bit
//!    rotate leaves bits `32..63` set after `movsxd`, so the slot bit is never cleared and
//!    concurrent batch jobs alias the same event handle.
//! 3. **Empty-mask OOB return:** once the mask hits `0`, `tzcnt rax` yields `64` and
//!    `lock cmpxchg` succeeds (`0 == 0`), returning `&events[64]` (`+0x9FE_5DC0`, holding
//!    `0xffffffff_00000000` instead of a valid `HANDLE`). `WaitForSingleObject` then fails
//!    immediately with `WAIT_FAILED`, letting the owner destroy its stack-allocated batch job
//!    (`fn = 0`) and free slot `64 & 63 = 0` while worker tasks are still queued, causing a null
//!    function-pointer call (`SIGSEGV` at `rip=0`) in the worker thunk at `+0x489_6390`.
//!
//! The companion 16-slot lock pool allocator (`+0x0AD_5DB0`, mask `+0x9FE_5F08`, table
//! `+0x9FE_5D00`, stride `0x20`) is instantiated from the same template and shares the empty-mask
//! OOB bug. Both leaf allocators are replaced with 64-bit CAS allocation that waits cleanly if all
//! slots are temporarily in use.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Retail `1.0.2.1` batch-job event pool allocator (`+0x55D_43A0`, 48 bytes).
pub const EVENT_ALLOC_RVA: usize = 0x55D_43A0;
pub const EVENT_MASK_RVA: usize = 0x9FE_5F00;
pub const EVENT_TABLE_RVA: usize = 0x9FE_5BC0;
pub const EVENT_STRIDE: usize = 8;
pub const EVENT_CAPACITY: u32 = 40;

#[rustfmt::skip]
pub const EVENT_ALLOC_BYTES: [u8; 48] = [
    0x48, 0x8B, 0x05, 0x59, 0x1B, 0xA1, 0x04, // mov rax, [rip+0x4a11b59] (+0x9fe5f00)
    0xF3, 0x48, 0x0F, 0xBC, 0xC8,             // tzcnt rcx, rax
    0xBA, 0xFE, 0xFF, 0xFF, 0xFF,             // mov edx, 0xfffffffe
    0xD3, 0xC2,                               // rol edx, cl
    0x48, 0x63, 0xD2,                         // movsxd rdx, edx
    0x48, 0x21, 0xC2,                         // and rdx, rax
    0xF0, 0x48, 0x0F, 0xB1, 0x15, 0x3E, 0x1B, 0xA1, 0x04, // lock cmpxchg [rip+0x4a11b3e], rdx
    0x75, 0xE3,                               // jne -0x1d (tzcnt)
    0x48, 0x8D, 0x05, 0xF5, 0x17, 0xA1, 0x04, // lea rax, [rip+0x4a117f5] (+0x9fe5bc0)
    0x48, 0x8D, 0x04, 0xC8,                   // lea rax, [rax+rcx*8]
    0xC3,                                     // ret
];

/// Retail `1.0.2.1` companion 16-slot lock pool allocator (`+0x0AD_5DB0`, 55 bytes).
pub const LOCK_ALLOC_RVA: usize = 0x0AD_5DB0;
pub const LOCK_MASK_RVA: usize = 0x9FE_5F08;
pub const LOCK_TABLE_RVA: usize = 0x9FE_5D00;
pub const LOCK_STRIDE: usize = 0x20;
pub const LOCK_CAPACITY: u32 = 16;

#[rustfmt::skip]
pub const LOCK_ALLOC_BYTES: [u8; 55] = [
    0x48, 0x8B, 0x05, 0x51, 0x01, 0x51, 0x09, // mov rax, [rip+0x9510151] (+0x9fe5f08)
    0xF3, 0x48, 0x0F, 0xBC, 0xC8,             // tzcnt rcx, rax
    0xBA, 0xFE, 0xFF, 0xFF, 0xFF,             // mov edx, 0xfffffffe
    0xD3, 0xC2,                               // rol edx, cl
    0x48, 0x63, 0xD2,                         // movsxd rdx, edx
    0x48, 0x21, 0xC2,                         // and rdx, rax
    0xF0, 0x48, 0x0F, 0xB1, 0x15, 0x36, 0x01, 0x51, 0x09, // lock cmpxchg [rip+0x9510136], rdx
    0x75, 0xE3,                               // jne -0x1d (tzcnt)
    0xC1, 0xE1, 0x05,                         // shl ecx, 5
    0x48, 0x8D, 0x05, 0xE2, 0xFD, 0x50, 0x09, // lea rax, [rip+0x950fde2] (+0x9fe5bc0)
    0x48, 0x8D, 0x84, 0x01, 0x40, 0x01, 0x00, 0x00, // lea rax, [rcx+rax+0x140] (+0x9fe5d00)
    0xC3,                                     // ret
];

static EVENT_MASK: AtomicUsize = AtomicUsize::new(0);
static EVENT_TABLE: AtomicUsize = AtomicUsize::new(0);
static LOCK_MASK: AtomicUsize = AtomicUsize::new(0);
static LOCK_TABLE: AtomicUsize = AtomicUsize::new(0);

/// Claims the lowest free bit in `0..capacity` from `mask` using 64-bit arithmetic and returns
/// `table + idx * stride`. Waits cleanly if all valid bits are temporarily zero.
pub(crate) fn alloc_slot(mask: &AtomicU64, table: usize, stride: usize, capacity: u32) -> usize {
    debug_assert!(capacity > 0 && capacity < 64);
    let valid_bits = (1u64 << capacity) - 1;
    let mut spins = 0u32;
    loop {
        let cur = mask.load(Ordering::Acquire);
        let available = cur & valid_bits;
        if available == 0 {
            spins = spins.wrapping_add(1);
            if spins < 64 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
            continue;
        }
        let idx = available.trailing_zeros();
        let next = cur & !(1u64 << idx);
        if mask
            .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            return table + (idx as usize) * stride;
        }
    }
}

extern "win64" fn alloc_event_slot() -> usize {
    let mask_ptr = EVENT_MASK.load(Ordering::Relaxed) as *const AtomicU64;
    let table = EVENT_TABLE.load(Ordering::Relaxed);
    // SAFETY: `install` stores valid pointers into the mapped title `.data` section before
    // patching `+0x55D_43A0`, and the image stays mapped for the lifetime of the process.
    let mask = unsafe { &*mask_ptr };
    alloc_slot(mask, table, EVENT_STRIDE, EVENT_CAPACITY)
}

extern "win64" fn alloc_lock_slot() -> usize {
    let mask_ptr = LOCK_MASK.load(Ordering::Relaxed) as *const AtomicU64;
    let table = LOCK_TABLE.load(Ordering::Relaxed);
    // SAFETY: `install` stores valid pointers into the mapped title `.data` section before
    // patching `+0x0AD_5DB0`, and the image stays mapped for the lifetime of the process.
    let mask = unsafe { &*mask_ptr };
    alloc_slot(mask, table, LOCK_STRIDE, LOCK_CAPACITY)
}

fn within_image(size: usize, rva: usize, len: usize) -> bool {
    rva.checked_add(len).is_some_and(|end| end <= size)
}

unsafe fn install_one(
    name: &'static str,
    base: usize,
    size: usize,
    alloc_rva: usize,
    expected: &[u8],
    mask_rva: usize,
    table_rva: usize,
    stride: usize,
    capacity: u32,
    mask_slot: &AtomicUsize,
    table_slot: &AtomicUsize,
    hook: extern "win64" fn() -> usize,
) {
    let table_bytes = (capacity as usize) * stride;
    if !within_image(size, alloc_rva, expected.len())
        || !within_image(size, mask_rva, size_of::<u64>())
        || !within_image(size, table_rva, table_bytes)
    {
        tracing::warn!(
            name,
            rva = format_args!("{alloc_rva:#x}"),
            image_size = format_args!("{size:#x}"),
            "event pool: allocator not replaced, RVA outside image"
        );
        return;
    }
    mask_slot.store(base + mask_rva, Ordering::Relaxed);
    table_slot.store(base + table_rva, Ordering::Relaxed);
    // SAFETY: bounds checked above, exact retail bytes verified by `replace`, and no title thread
    // runs yet per caller contract.
    match unsafe {
        pengvin_loader::replace::replace(name, base + alloc_rva, expected, hook as *const () as usize)
    } {
        Ok(_) => tracing::info!(
            name,
            rva = format_args!("{alloc_rva:#x}"),
            capacity,
            "event pool: replaced 64-bit bitmask slot allocator"
        ),
        Err(error) => tracing::warn!(
            name,
            rva = format_args!("{alloc_rva:#x}"),
            %error,
            "event pool: allocator not replaced, keeping retail code"
        ),
    }
}

/// Replaces the title's 64-bit bitmask event/lock pool allocators with 64-bit safe versions.
///
/// # Safety
/// `base..base + size` must be the mapped title image, stay mapped for the rest of the process,
/// and no title thread may be executing yet.
pub unsafe fn install(base: usize, size: usize) {
    // SAFETY: forwarded from caller; each helper checks bounds and exact bytes before writing.
    unsafe {
        install_one(
            "batch_event_pool_alloc",
            base,
            size,
            EVENT_ALLOC_RVA,
            &EVENT_ALLOC_BYTES,
            EVENT_MASK_RVA,
            EVENT_TABLE_RVA,
            EVENT_STRIDE,
            EVENT_CAPACITY,
            &EVENT_MASK,
            &EVENT_TABLE,
            alloc_event_slot,
        );
        install_one(
            "batch_lock_pool_alloc",
            base,
            size,
            LOCK_ALLOC_RVA,
            &LOCK_ALLOC_BYTES,
            LOCK_MASK_RVA,
            LOCK_TABLE_RVA,
            LOCK_STRIDE,
            LOCK_CAPACITY,
            &LOCK_MASK,
            &LOCK_TABLE,
            alloc_lock_slot,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};

    #[test]
    fn alloc_slot_preserves_upper_bits_across_bit_31_and_clears_high_slots() {
        const TABLE: usize = 0x1000_0000;
        let cases = [
            (
                "bit 0 leaves bits 1..39 intact",
                (1u64 << 40) - 1,
                0usize,
                ((1u64 << 40) - 1) & !(1u64 << 0),
            ),
            (
                "bit 31 preserves bits 32..39 instead of zero-extending",
                0x0000_00FF_8000_0000u64,
                31usize,
                0x0000_00FF_0000_0000u64,
            ),
            (
                "bit 32 clears bit 32 exclusively",
                0x0000_00FF_0000_0000u64,
                32usize,
                0x0000_00FE_0000_0000u64,
            ),
            (
                "bit 39 clears final valid slot",
                1u64 << 39,
                39usize,
                0u64,
            ),
            (
                "stray bits past capacity are ignored while clearing lowest valid bit",
                (1u64 << 45) | (1u64 << 33),
                33usize,
                1u64 << 45,
            ),
        ];

        for (name, initial_mask, want_idx, want_remaining) in cases {
            let mask = AtomicU64::new(initial_mask);
            let got = alloc_slot(&mask, TABLE, EVENT_STRIDE, EVENT_CAPACITY);
            assert_eq!(got, TABLE + want_idx * EVENT_STRIDE, "{name}");
            assert_eq!(mask.load(Ordering::Relaxed), want_remaining, "{name}");
        }
    }

    #[test]
    fn alloc_slot_waits_when_exhausted_instead_of_returning_oob_slot_64() {
        const TABLE: usize = 0x3000_0000;
        let mask = Arc::new(AtomicU64::new(0));
        let entered = Arc::new(Barrier::new(2));
        let waiter_mask = Arc::clone(&mask);
        let waiter_entered = Arc::clone(&entered);

        let handle = std::thread::spawn(move || {
            waiter_entered.wait();
            alloc_slot(&waiter_mask, TABLE, EVENT_STRIDE, EVENT_CAPACITY)
        });

        entered.wait();
        // Free a high slot (>= 32) using the same 64-bit OR release rule as retail +0x503_0CD0.
        mask.fetch_or(1u64 << 35, Ordering::Release);

        let ptr = handle.join().unwrap();
        assert_eq!(ptr, TABLE + 35 * EVENT_STRIDE);
        assert_eq!(mask.load(Ordering::Acquire), 0);
    }
}
