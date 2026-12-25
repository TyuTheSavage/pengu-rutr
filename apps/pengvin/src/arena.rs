use std::sync::atomic::{AtomicUsize, Ordering};

use pengvin_game::hooks::Bvh;
use pengvin_loader::replace::{Call, ReplaceError, replace_all};

static BACKING: AtomicUsize = AtomicUsize::new(0);
static FREE: AtomicUsize = AtomicUsize::new(0);

fn backing_with(size: usize, original: usize, note: impl FnOnce(u64, u64)) -> usize {
    // SAFETY: `original` is the title's allocation function, or a stand-in with its signature.
    let alloc = unsafe { std::mem::transmute::<usize, extern "win64" fn(usize) -> usize>(original) };
    let block = alloc(size);
    note(block as u64, size as u64);
    block
}

fn free_with(block: usize, original: usize, note: impl FnOnce(u64)) -> usize {
    // The note comes first: the title's free has not run when `note` is told.
    note(block as u64);
    // SAFETY: as in [`backing_with`], for the title's free.
    let free = unsafe { std::mem::transmute::<usize, extern "win64" fn(usize) -> usize>(original) };
    free(block)
}

extern "win64" fn backing(size: usize) -> usize {
    backing_with(size, BACKING.load(Ordering::Relaxed), pengvin_gpu::host_rt::note_backing)
}

extern "win64" fn free(block: usize) -> usize {
    free_with(block, FREE.load(Ordering::Relaxed), pengvin_gpu::host_rt::note_free)
}

fn call_sites(bvh: &Bvh) -> [(&'static str, pengvin_game::hooks::CallSite, usize); 3] {
    [
        ("bvh.backing_call", bvh.backing_call, 0),
        ("bvh.free_call", bvh.free_call, 1),
        ("bvh.teardown_call", bvh.teardown_call, 1),
    ]
}

/// # Safety
/// `base` is the mapped retail image, whose bytes `bvh` was checked against
/// (`pengvin_game::hooks::for_build`), and no title thread has run yet.
pub unsafe fn place(base: usize, bvh: &Bvh) -> Result<(), ReplaceError> {
    BACKING.store(base + bvh.backing.rva, Ordering::Relaxed);
    FREE.store(base + bvh.free.rva, Ordering::Relaxed);
    let wrappers = [backing as *const () as usize, free as *const () as usize];
    let calls = call_sites(bvh).map(|(name, site, wrapper)| Call {
        name,
        at: base + site.rva,
        expected: *site.bytes,
        with: wrappers[wrapper],
    });
    // SAFETY: as this function's contract; the wrappers have the signatures of the functions
    // the calls named and live for the process.
    unsafe { replace_all(&[], &calls) }.map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "win64" fn alloc(size: usize) -> usize {
        size * 2
    }

    extern "win64" fn release(block: usize) -> usize {
        block + 1
    }

    #[test]
    fn the_wrappers_of_the_calls_pass_the_title_its_arguments() {
        BACKING.store(alloc as *const () as usize, Ordering::Relaxed);
        FREE.store(release as *const () as usize, Ordering::Relaxed);
        let call = backing as *const () as usize;
        // SAFETY: ours, with the title function's signature.
        let block = unsafe { std::mem::transmute::<usize, extern "win64" fn(usize) -> usize>(call) }(0x800);
        assert_eq!(block, 0x1000);
        let call = free as *const () as usize;
        // SAFETY: as above.
        let left = unsafe { std::mem::transmute::<usize, extern "win64" fn(usize) -> usize>(call) }(0x10);
        assert_eq!(left, 0x11);
    }
}
