//! `experiments.slot2_demand`: the title's pool-2 GPU heap only reserved, and backed by the card
//! chunk by chunk (`pengvin_hle::slot2`).

use pengvin_game::hooks::Slot2;
use pengvin_loader::replace::{Call, Entry, ReplaceError, replace_all};

/// The five allocator functions replaced whole, and the heap's and the pipeline cache's calls
/// rewritten: all or none.
fn plan(base: usize, s: &Slot2) -> ([Entry<'static>; 5], [Call<'static>; 2]) {
    use pengvin_hle::slot2;
    let entry = |name, f: pengvin_game::hooks::Function, with: usize| Entry {
        name,
        at: base + f.rva,
        expected: f.entry,
        with,
    };
    let call = |name, c: pengvin_game::hooks::CallSite, with: usize| Call {
        name,
        at: base + c.rva,
        expected: *c.bytes,
        with,
    };
    (
        [
            entry(
                "slot2.alloc_low",
                s.alloc_low,
                slot2::alloc_low as *const () as usize,
            ),
            entry("slot2.free", s.free, slot2::free as *const () as usize),
            entry(
                "slot2.get_size",
                s.get_size,
                slot2::get_size as *const () as usize,
            ),
            entry(
                "slot2.largest_free",
                s.largest_free,
                slot2::largest_free as *const () as usize,
            ),
            entry(
                "slot2.alloc_high",
                s.alloc_high,
                slot2::alloc_high as *const () as usize,
            ),
        ],
        [
            call(
                "slot2.heap_call",
                s.heap_call,
                slot2::reserve_heap as *const () as usize,
            ),
            call(
                "slot2.pipeline_cache_call",
                s.pipeline_cache_call,
                slot2::pipeline_cache_alloc as *const () as usize,
            ),
        ],
    )
}

/// # Safety
/// `base` is the mapped retail image, whose bytes `s` was checked against
/// (`pengvin_game::hooks::for_build`), and no title thread has run yet.
pub unsafe fn place(base: usize, s: &Slot2) -> Result<(), ReplaceError> {
    pengvin_hle::slot2::set_alloc_pool2(base + s.pipeline_cache_call.target());
    let (entries, calls) = plan(base, s);
    // SAFETY: as this function's contract; each stand-in has the signature of what it replaces
    // and lives for the process.
    unsafe { replace_all(&entries, &calls) }?;
    pengvin_hle::slot2::tell_every_5s();
    Ok(())
}
