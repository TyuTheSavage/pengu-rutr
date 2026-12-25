//! The title's memory by address: reads that are safe for any address, and writes that are safe
//! because they reach only pages the table says are the title's.
//! Signal-safe: every function here is lock-free and allocates nothing (the title bit is one
//! atomic load per 64 pages, the copies are the guarded asm), so a signal handler may call them.

use std::fmt;

pub use crate::mem::{Unmapped, read as read_into};
use crate::{fault, mem};

/// A type every bit pattern of its size is a valid value of: no padding, no pointers or
/// references, no `bool`, `char` or enum. What may be read from, or written to, title memory.
///
/// # Safety
/// Every byte of a value is initialised (no padding), and any bytes of the type's size are a
/// valid value.
pub unsafe trait Bits: Copy + 'static {
    fn as_bytes(&self) -> &[u8] {
        // SAFETY: `Bits` has no padding, so all `size_of::<Self>()` bytes of `self` are
        // initialised, and they are borrowed as long as `self` is.
        unsafe { std::slice::from_raw_parts((self as *const Self).cast(), size_of::<Self>()) }
    }

    fn as_bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as in `as_bytes`, borrowed exclusively; any bytes written through it leave a
        // valid value, since every bit pattern of a `Bits` type is one.
        unsafe { std::slice::from_raw_parts_mut((self as *mut Self).cast(), size_of::<Self>()) }
    }
}

macro_rules! numbers_are_bits {
    ($($t:ty),*) => {
        // SAFETY: primitive numbers: no padding, every bit pattern a value.
        $(unsafe impl Bits for $t {})*
    };
}
numbers_are_bits!(
    u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize, f32, f64
);

// SAFETY: an array has no padding between elements of a type without any, and each element may
// be any bits.
unsafe impl<T: Bits, const N: usize> Bits for [T; N] {}

pub fn read<T: Bits>(at: usize) -> Option<T> {
    // SAFETY: all-zero bytes are a valid `T`, as every bit pattern is.
    let mut value: T = unsafe { std::mem::zeroed() };
    read_into(at, value.as_bytes_mut()).ok()?;
    Some(value)
}

/// A write [`write`] or [`write_bytes`] refused: some page of the range is not the title's, or a
/// page could not be written (unmapped or read-only since).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refused {
    pub at: usize,
}

impl fmt::Display for Refused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:#x} is not the title's writable memory", self.at)
    }
}

impl std::error::Error for Refused {}

pub fn write<T: Bits>(at: usize, value: T) -> Result<(), Refused> {
    write_bytes(at, value.as_bytes())
}

pub fn write_bytes(at: usize, bytes: &[u8]) -> Result<(), Refused> {
    if bytes.is_empty() {
        return Ok(());
    }
    if !mem::title(at, bytes.len()) {
        return Err(Refused { at });
    }
    // SAFETY: every page of the range is the title's, where no Rust object lives.
    unsafe { write_unchecked(at, bytes) }
}

/// Writes `bytes` at `at` through the guard, with no check of who owns the pages: refused only
/// where a page is unmapped or read-only. A write into a page watched for writes marks it dirty.
///
/// # Safety
/// `at..at + bytes.len()` holds no Rust object and no bytes a live reference covers: the title's
/// memory outside [`mem::SPACE`] (its heap, its stacks), or pages no reference of ours reaches.
pub unsafe fn write_unchecked(at: usize, bytes: &[u8]) -> Result<(), Refused> {
    // SAFETY: the caller's contract is `fault::write`'s.
    if unsafe { fault::write(at, bytes) } {
        Ok(())
    } else {
        Err(Refused { at })
    }
}

/// # Safety
/// As [`write_unchecked`]'s, for the 32 bytes at `at`.
pub unsafe fn swap_unchecked(at: usize, old: &[u8; 32], new: &[u8; 32]) -> Result<bool, Refused> {
    unsafe { fault::swap(at, old, new) }.ok_or(Refused { at })
}
