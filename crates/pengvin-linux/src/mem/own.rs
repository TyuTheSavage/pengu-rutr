//! Copies of our own memory that stop at the first byte they cannot copy instead of faulting.
//!
//! The kernel's copy (`process_vm_readv`) refuses the card driver's mappings
//! (`VM_PFNMAP | VM_IO`), which much of the title's memory is. Where it stops, the mapping's access
//! decides: a page that has it is copied through the guard, so that only a page that goes away
//! meanwhile can fault.

use std::ffi::{c_int, c_void};

use super::PAGE;
use crate::{fault, sys};

/// The end of what may be copied through the guard from `at` on, up to `end`.
fn allowed(at: usize, end: usize, access: c_int) -> Option<usize> {
    match super::queried_from(at) {
        Ok(Some(mapping)) if mapping.range.start <= at => {
            (mapping.prot & access != 0).then(|| mapping.range.end.min(end))
        }
        Ok(_) => None,
        // A kernel that does not answer for one mapping: the guard alone decides.
        Err(_) => Some(end),
    }
}

/// Copies `len` bytes from `at` on with `kernel`, and with `guarded` a page at a time what that
/// refuses: each is told where it starts and how many bytes. Says how many were copied.
fn copy(
    at: usize,
    len: usize,
    access: c_int,
    mut kernel: impl FnMut(usize, usize) -> usize,
    mut guarded: impl FnMut(usize, usize) -> bool,
) -> usize {
    let Some(end) = at.checked_add(len) else {
        return 0;
    };
    let mut next = at;
    while next < end {
        next += kernel(next, end - next);
        if next >= end {
            break;
        }
        let Some(until) = allowed(next, end, access) else {
            break;
        };
        while next < until {
            let n = (PAGE - next % PAGE).min(until - next);
            if !guarded(next, n) {
                return next - at;
            }
            next += n;
        }
    }
    next - at
}

/// Copies our own memory at `at` into `into`, up to the first page that is not readable. Says how
/// many bytes it copied.
pub fn copy_from(at: usize, into: &mut [u8]) -> usize {
    let len = into.len();
    let into = std::cell::RefCell::new(into);
    copy(
        at,
        len,
        libc::PROT_READ,
        |from, n| {
            let into = &mut into.borrow_mut()[from - at..][..n];
            loop {
                match sys::read_own(from, into) {
                    Err(error) if error.raw_os_error() == Some(libc::EINTR) => {}
                    read => break read.unwrap_or(0),
                }
            }
        },
        |from, n| fault::read(from, &mut into.borrow_mut()[from - at..][..n]),
    )
}

/// Copies `bytes` to our own memory at `at`, up to the first page that is not writable. Says how
/// many bytes it copied.
///
/// # Safety
/// What is there holds no Rust object, nor bytes any live reference covers.
pub unsafe fn copy_to(at: usize, bytes: &[u8]) -> usize {
    copy(
        at,
        bytes.len(),
        libc::PROT_WRITE,
        |to, n| {
            let from = &bytes[to - at..][..n];
            let local = libc::iovec {
                iov_base: from.as_ptr().cast_mut().cast(),
                iov_len: n,
            };
            let remote = libc::iovec {
                iov_base: to as *mut c_void,
                iov_len: n,
            };
            loop {
                // SAFETY: the kernel reads `from` and checks the remote side, which the caller
                // vouches for.
                let wrote =
                    unsafe { libc::process_vm_writev(libc::getpid(), &local, 1, &remote, 1, 0) };
                if wrote >= 0 {
                    break wrote as usize;
                }
                if std::io::Error::last_os_error().raw_os_error() != Some(libc::EINTR) {
                    break 0;
                }
            }
        },
        // SAFETY: the caller's promise.
        |to, n| unsafe { fault::write(to, &bytes[to - at..][..n]) },
    )
}
