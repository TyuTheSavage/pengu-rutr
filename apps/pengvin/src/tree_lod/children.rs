//! Some class-12 parents delegate a single tree to a class-4 actor.
//! Class 4 is also used for unrelated props. Require the title's actual
//! child link, tree vtable, imposter metadata and a bounded instance row.
use super::{AtomicUsize, GROUP_VTABLE, Ordering, TYPES, tree_model};

pub(super) static MARK: AtomicUsize = AtomicUsize::new(0);

/// SAFETY: actor is live for this activation job or coverage update.
/// The parent and its resource are borrowed only during the call.
pub(super) unsafe fn linked(actor: usize, class: usize, types: usize) -> Option<(usize, u16)> {
    unsafe {
        if actor == 0 || class == 0 || *((actor + 0x30) as *const u8) != 4 {
            return None;
        }
        let parent = ((actor + 0x80) as *const usize).read_unaligned();
        let slot = ((actor + 0x92) as *const i16).read_unaligned();
        if slot < 0 || parent == 0 || *((parent + 0x30) as *const u8) != 12 {
            return None;
        }
        let slot = slot as u16;
        tree_model(parent, class, types)?;
        let count = ((parent + 0x13c) as *const u32).read_unaligned();
        let resource = ((parent + 0x110) as *const usize).read_unaligned();
        if u32::from(slot) >= count || resource == 0 {
            return None;
        }
        let n = ((resource + 0x98) as *const u16).read_unaligned();
        let base = ((resource + 0x90) as *const usize).read_unaligned();
        if slot >= n || base == 0 {
            return None;
        }
        Some((base.checked_add(usize::from(slot) * 64)?, slot))
    }
}

// 4e69e11 calls the marker after the title computes visibility. Forward
// the unmodified state, then capture the alpha that produced the bit.
type Marker = extern "win64" fn(usize, usize, usize, u32, u8);
pub(super) extern "win64" fn mark(actor: usize, state: usize, job: usize, index: u32, flag: u8) {
    // SAFETY: verified direct call to 4e69e70. Its caller owns the actor
    // and parent throughout this synchronous frame-state walk.
    unsafe {
        let original = std::mem::transmute::<usize, Marker>(MARK.load(Ordering::Acquire));
        original(actor, state, job, index, flag);
        if super::current_multiplier() <= super::DEFAULT {
            return;
        }
        if *((actor + 0x30) as *const u8) != 4 || *((actor + 0x95) as *const u8) & 1 == 0 {
            return;
        }
        let alpha = *((actor + 0x90) as *const u8);
        if alpha == 0 {
            return;
        }
        let types = (TYPES.load(Ordering::Relaxed) as *const usize).read_unaligned();
        let Some((row, slot)) = linked(actor, GROUP_VTABLE.load(Ordering::Relaxed), types) else {
            return;
        };
        let xyz = [12, 28, 44].map(|i| ((row + i) as *const f32).read_unaligned());
        pengvin_gpu::d3d12x::tree_child_alpha(xyz, slot, alpha);
    }
}
