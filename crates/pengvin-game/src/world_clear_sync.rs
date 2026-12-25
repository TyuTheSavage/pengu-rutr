//! Synchronizes the title's ambient-entry pool (`0xA04_EC10`, retail `1.0.2.1`) against concurrent
//! world clears (`0x2E1_FE80` -> `0x1D0_E940` -> `0x1D0_EA20` -> `0x158_0F60` / `0x4A6_CD00`).
//!
//! **What goes wrong.** Two independent defects combine whenever a world-clear request is queued in
//! `0x7F4_B644` (for example on `START_PLAYER_TELEPORT`, which enqueues a request via `0x1DC_89C0`
//! from `0x1C2_D43F`):
//!
//! 1. **Premature slot publication in `0xE5_0F40` (`AllocateAndConstruct` for pool `0xA04_EC10`).**
//!    After popping a slot from the pool's lock-free freelist (`lock cmpxchg [rcx+0x20]`), `0xE5_0F92`
//!    immediately ORs `pool->active_mask` (`0x1FFFF`) into `pool->flags[slot]` — *before* `0x4C_030`
//!    demand-commits the slot's 64 KiB page (which maps a recycled, unzeroed physical page from the
//!    shared physical page pool via `0x221_6940`), *before* the `0xCB0`-byte constructor `0xE5_1050`
//!    runs (zeroing `[elem+0xC38..+0xC48]` at `0xE5_1112`), and *before* `0xE5_0FF0..0xE5_1040`
//!    populates `[elem+0xC38]` (`&g_delete_flags[slot]`), `[elem+0xC40]`, `[elem+0xC28]`,
//!    `[elem+0xC30]`, and `[elem+0xA80]`. Any concurrent scanner of pool `0xA04_EC10` that sees
//!    `pool->flags[slot]` active in that window reads a stale or null pointer from `[elem+0xC38]`
//!    and faults in `0x43_B750` (`mov byte ptr [rcx], dl`).
//!
//! 2. **Missing DAG edge in `0x2E1_D060`.** The simulation DAG registers both the spawner node
//!    (`0x2E1_D9D9`, hash `0xC787_07F7`, `0x2E1_FE10` -> `0x4A6_D570` -> `0xE5_0F40`) and the
//!    world-clear node (`0x2E1_DD2E`, hash `0xC470_AB33`, `0x2E1_FE80` -> `0x1D0_E940` ->
//!    `0x1D0_EA20`) as root nodes with zero prerequisites, even though downstream nodes (`0x4FE_66F0`
//!    and `0x5_B600`) wait for both and `0x5_B610` explicitly checks `[elem+0xC38]` to skip newly
//!    spawned entries marked for deletion by the clear pass. Because neither waits for the other,
//!    they run concurrently on worker threads: `0x158_0F60` reads `[elem+0xC38]` mid-construction
//!    (or races with `0xE5_0FF7` clearing the delete byte), and when `[req+0x6] == 1`, `0x4A6_CD00`
//!    can destroy and free slots while `0x4A6_D570` is allocating them.
//!
//! **What this does.**
//! - NOPs the premature 11-byte active-bit publish at `0xE5_0F92..0xE5_0F9D`, and replaces the
//!   tail `call 0x4EA_3F00` at `0xE5_1040` with a stub that performs the original store
//!   `mov [rcx], rdx` and then publishes `pool->flags[slot]` with `lock or` (full release barrier)
//!   once page commit, construction, and pointer initialization have all completed.
//! - Hooks `call 0x12E_C1F0` (`CurrentNode`) immediately after Node 18 is created at `0x2E1_DD38`
//!   to call `0x190_2FD0` (`AddDependency`) with Node 13 (saved in the builder frame at `[rsp+0x50]`
//!   by `0x2E1_DB5F`), ordering the world-clear node strictly after the spawner node.
//!
//! Every retail anchor site is verified before any byte is written.

use pengvin_loader::{detour, near::absolute_jump};

use crate::frame_rate::Patched;
use crate::resolution::{Site, matches};

/// Global pointer to the `0xCB0`-byte element pool (`fwBasePool`, hash `0xBAA4_3C6B`).
const POOL_GLOBAL_RVA: usize = 0xA04_EC10;
/// `AddDependency(prereq_node, flag)`: adds `rcx` as a prerequisite of the builder's current node.
const ADD_DEPENDENCY_RVA: usize = 0x190_2FD0;
/// `CurrentNode()`: returns the node at the top of the DAG builder stack.
const CURRENT_NODE_RVA: usize = 0x12E_C1F0;

/// Context in `0xE5_0F40` around the premature active-bit store:
/// `lock cmpxchg [rcx+0x20], r11; jne -0x30; lock inc [rcx+0x10];`
/// `mov eax, [rcx+0x30]; mov r8, [rcx+0x28]; or [r8+4*r9], eax;`
/// `mov rdi, [rcx]; test rdi, rdi; je ...`
const ALLOC_CONTEXT: Site = Site {
    at: 0xE5_0F86,
    what: "ambient pool allocator's freelist pop and premature active-flag store",
    bytes: &[
        0xF0, 0x4C, 0x0F, 0xB1, 0x59, 0x20, 0x75, 0xD0, 0xF0, 0xFF, 0x41, 0x10, 0x8B, 0x41, 0x30,
        0x4C, 0x8B, 0x41, 0x28, 0x43, 0x09, 0x04, 0x88, 0x48, 0x8B, 0x39, 0x48, 0x85, 0xFF, 0x0F,
    ],
};
/// The 11-byte premature publish inside [`ALLOC_CONTEXT`] (`mov eax, [rcx+0x30]; mov r8, [rcx+0x28]; or [r8+4*r9], eax`).
const ALLOC_PREMATURE_RVA: usize = 0xE5_0F92;
const ALLOC_PREMATURE_BYTES: [u8; 11] = [
    0x8B, 0x41, 0x30, 0x4C, 0x8B, 0x41, 0x28, 0x43, 0x09, 0x04, 0x88,
];

/// Tail of `0xE5_0F40` from `mov edx, eax` (slot index zero-extended into `rdx`) through
/// `call 0x4EA_3F00` and the epilogue.
const ALLOC_TAIL_CONTEXT: Site = Site {
    at: 0xE5_1011,
    what: "ambient pool allocator's pointer setup and tail store call",
    bytes: &[
        0x89, 0xC2, 0x48, 0x8B, 0x0D, 0xBE, 0x92, 0x30, 0x09, 0x48, 0x89, 0xD0, 0x48, 0xC1, 0xE0,
        0x04, 0x48, 0x01, 0xC1, 0x48, 0x89, 0x8F, 0x28, 0x0C, 0x00, 0x00, 0x48, 0x8D, 0x8F, 0x80,
        0x0A, 0x00, 0x00, 0x48, 0x03, 0x05, 0xAF, 0x92, 0x30, 0x09, 0x48, 0x89, 0x87, 0x30, 0x0C,
        0x00, 0x00, 0xE8, 0xBB, 0x2E, 0x05, 0x04, 0x48, 0x89, 0xF8, 0x48, 0x83, 0xC4, 0x28, 0x5F,
        0x5E, 0xC3,
    ],
};
/// `call 0x4EA_3F00` inside [`ALLOC_TAIL_CONTEXT`].
const ALLOC_PUBLISH_CALL_RVA: usize = 0xE5_1040;
const ALLOC_PUBLISH_CALL_BYTES: [u8; 5] = [0xE8, 0xBB, 0x2E, 0x05, 0x04];

/// `0x4EA_3F00`: `mov qword ptr [rcx], rdx; ret`.
const STORE_A80_FN: Site = Site {
    at: 0x4EA_3F00,
    what: "ambient pool entry +0xa80 slot-index store helper",
    bytes: &[0x48, 0x89, 0x11, 0xC3],
};

/// `0x2E1_DB5F` in `0x2E1_D060`: saves Node 13 (`0xC787_07F7`, spawner) at `[rsp+0x50]`.
const DAG_NODE13_SAVE: Site = Site {
    at: 0x2E1_DB5F,
    what: "simulation DAG builder's spill of the ambient spawner node at [rsp+0x50]",
    bytes: &[0x4C, 0x89, 0x64, 0x24, 0x50, 0xE8, 0x67, 0x54, 0xAE, 0xFE],
};
/// Caller frame offset where `0x2E1_D060` keeps Node 13 across Node 18's creation.
const CALLER_NODE13_RSP_OFFSET: u32 = 0x50;

/// `0x2E1_DCFB..0x2E1_DD40` in `0x2E1_D060`: creates Node 18 (`0xC470_AB33`, world clear),
/// stores it at `[rsp+0x30]`, and calls `CurrentNode()` (`0x12E_C1F0`) at `0x2E1_DD38`.
const DAG_NODE18_CONTEXT: Site = Site {
    at: 0x2E1_DCFB,
    what: "simulation DAG builder's world-clear node registration",
    bytes: &[
        0x48, 0x8D, 0x05, 0x7E, 0x21, 0x00, 0x00, 0xBA, 0x33, 0xAB, 0x70, 0xC4, 0x45, 0x31, 0xC0,
        0x4C, 0x89, 0x35, 0x07, 0x89, 0xE1, 0x04, 0x4C, 0x89, 0x29, 0x48, 0x89, 0x41, 0x08, 0x48,
        0x8D, 0x05, 0x61, 0x66, 0x1E, 0xFD, 0x48, 0x89, 0x41, 0x10, 0x48, 0x8D, 0x05, 0x56, 0x66,
        0x1E, 0xFD, 0x48, 0x89, 0x41, 0x18, 0xE8, 0x5D, 0x88, 0xE6, 0xFE, 0x48, 0x89, 0x44, 0x24,
        0x30, 0xE8, 0xB3, 0xE4, 0x4C, 0xFE, 0x4C, 0x8B, 0xB0,
    ],
};
/// `call 0x12E_C1F0` inside [`DAG_NODE18_CONTEXT`].
const DAG_NODE18_CURRENT_CALL_RVA: usize = 0x2E1_DD38;
const DAG_NODE18_CURRENT_CALL_BYTES: [u8; 5] = [0xE8, 0xB3, 0xE4, 0x4C, 0xFE];

/// Prologue of `0x190_2FD0` (`AddDependency(prereq_node, flag)`).
const ADD_DEPENDENCY_FN: Site = Site {
    at: ADD_DEPENDENCY_RVA,
    what: "DAG AddDependency helper",
    bytes: &[
        0x56, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x85, 0xC9, 0x74, 0x28, 0x89, 0xD3, 0x48, 0x89,
        0xCE,
    ],
};

/// Prologue of `0x12E_C1F0` (`CurrentNode()`).
const CURRENT_NODE_FN: Site = Site {
    at: CURRENT_NODE_RVA,
    what: "DAG CurrentNode helper",
    bytes: &[
        0x48, 0x83, 0xEC, 0x28, 0xE8, 0x17, 0x00, 0x00, 0x00, 0x8B, 0x48, 0x3C, 0x48, 0x8B, 0x40,
        0x40,
    ],
};

const ALL_SITES: [&Site; 7] = [
    &ALLOC_CONTEXT,
    &ALLOC_TAIL_CONTEXT,
    &STORE_A80_FN,
    &DAG_NODE13_SAVE,
    &DAG_NODE18_CONTEXT,
    &ADD_DEPENDENCY_FN,
    &CURRENT_NODE_FN,
];

/// Emits the replacement stub called from `0xE5_1040` (`rcx = elem + 0xA80`, `rdx = slot_index`):
/// performs `mov [rcx], rdx` (the original `0x4EA_3F00` store), then atomically ORs
/// `pool->active_mask` into `pool->flags[rdx]` with full release ordering (`lock or`).
fn publish_slot_stub(pool_global: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(30);
    // mov qword ptr [rcx], rdx
    code.extend_from_slice(&[0x48, 0x89, 0x11]);
    // mov rax, imm64 (pool_global)
    code.extend_from_slice(&[0x48, 0xB8]);
    code.extend_from_slice(&(pool_global as u64).to_le_bytes());
    // mov rax, qword ptr [rax]               ; pool = *pool_global
    code.extend_from_slice(&[0x48, 0x8B, 0x00]);
    // mov r8d, dword ptr [rax + 0x30]        ; active_mask = pool->active_mask
    code.extend_from_slice(&[0x44, 0x8B, 0x40, 0x30]);
    // mov rax, qword ptr [rax + 0x28]        ; flags = pool->flags
    code.extend_from_slice(&[0x48, 0x8B, 0x40, 0x28]);
    // lock or dword ptr [rax + 4*rdx], r8d   ; release-publish slot active
    code.extend_from_slice(&[0xF0, 0x44, 0x09, 0x04, 0x90]);
    // ret
    code.push(0xC3);
    code
}

/// Emits the stub called from `0x2E1_DD38` (replacing `call CurrentNode`):
/// reads the spilled spawner node from `[caller_rsp + CALLER_NODE13_RSP_OFFSET]`, calls
/// `AddDependency(node13, 1)` to order Node 18 after Node 13, and tail-jumps to `CurrentNode()`.
fn dag_dependency_stub(add_dependency: usize, current_node: usize) -> Vec<u8> {
    // `call stub` pushes 8 bytes; `sub rsp, 0x28` restores 16-byte alignment and reserves Win64
    // shadow space, shifting the caller's frame by 0x30 bytes.
    const FRAME_SHIFT: u32 = 8 + 0x28;
    let node13_disp = CALLER_NODE13_RSP_OFFSET + FRAME_SHIFT;

    let mut code = Vec::with_capacity(47);
    // sub rsp, 0x28
    code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
    // mov rcx, qword ptr [rsp + node13_disp]
    code.extend_from_slice(&[0x48, 0x8B, 0x8C, 0x24]);
    code.extend_from_slice(&node13_disp.to_le_bytes());
    // mov edx, 1
    code.extend_from_slice(&[0xBA, 0x01, 0x00, 0x00, 0x00]);
    // mov rax, imm64 (add_dependency)
    code.extend_from_slice(&[0x48, 0xB8]);
    code.extend_from_slice(&(add_dependency as u64).to_le_bytes());
    // call rax
    code.extend_from_slice(&[0xFF, 0xD0]);
    // add rsp, 0x28
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28]);
    // jmp [rip+0]; imm64 (current_node)
    code.extend_from_slice(&absolute_jump(current_node));
    code
}

/// Verifies all retail anchor sites against the mapped image at `base..base + size`.
///
/// # Safety
/// `base..base + size` is readable mapped memory.
unsafe fn verify_sites(base: usize, size: usize) -> bool {
    if POOL_GLOBAL_RVA + 8 > size {
        tracing::warn!("world clear sync: pool global lies outside the image; skipped");
        return false;
    }
    for site in ALL_SITES {
        // SAFETY: forwarded from caller.
        if unsafe { matches(base, size, site) } != Patched::Done {
            tracing::warn!(
                what = site.what,
                at = %format_args!("+{:#x}", site.at),
                "world clear sync: title bytes were not recognized (another build?)"
            );
            return false;
        }
    }
    true
}

fn wrote_bytes(error: &detour::DetourError) -> bool {
    matches!(error, detour::DetourError::Write(_, patch) if patch.written)
}

/// Core installation logic, parameterized over patch primitives so rollback on post-write
/// `reprotect` failures can be verified deterministically in unit tests.
///
/// # Safety
/// Same as [`install`].
unsafe fn install_with(
    base: usize,
    size: usize,
    mut call_stub: impl FnMut(usize, &[u8], &[u8]) -> Result<(), detour::DetourError>,
    mut patch: impl FnMut(usize, &[u8], &[u8]) -> Result<(), detour::DetourError>,
    mut restore: impl FnMut(usize, &[u8]) -> Result<(), detour::DetourError>,
) -> bool {
    // SAFETY: forwarded from caller.
    if !unsafe { verify_sites(base, size) } {
        return false;
    }

    let publish_stub = publish_slot_stub(base + POOL_GLOBAL_RVA);
    let dag_stub = dag_dependency_stub(base + ADD_DEPENDENCY_RVA, base + CURRENT_NODE_RVA);

    // Install both call stubs first so a near-memory allocation failure leaves the original
    // premature active-bit store untouched. If any step fails after writing bytes (e.g. page
    // reprotection fails), restore every site that may have been modified so the pool never loses
    // both early and late slot publication.
    if let Err(error) = call_stub(
        base + ALLOC_PUBLISH_CALL_RVA,
        &ALLOC_PUBLISH_CALL_BYTES,
        &publish_stub,
    ) {
        if wrote_bytes(&error) {
            let _ = restore(base + ALLOC_PUBLISH_CALL_RVA, &ALLOC_PUBLISH_CALL_BYTES);
        }
        tracing::warn!(?error, "world clear sync: could not install deferred pool publication stub");
        return false;
    }

    if let Err(error) = call_stub(
        base + DAG_NODE18_CURRENT_CALL_RVA,
        &DAG_NODE18_CURRENT_CALL_BYTES,
        &dag_stub,
    ) {
        if wrote_bytes(&error) {
            let _ = restore(
                base + DAG_NODE18_CURRENT_CALL_RVA,
                &DAG_NODE18_CURRENT_CALL_BYTES,
            );
        }
        let _ = restore(base + ALLOC_PUBLISH_CALL_RVA, &ALLOC_PUBLISH_CALL_BYTES);
        tracing::warn!(?error, "world clear sync: could not order world-clear node after ambient spawner");
        return false;
    }

    if let Err(error) = patch(base + ALLOC_PREMATURE_RVA, &ALLOC_PREMATURE_BYTES, &[0x90; 11]) {
        if wrote_bytes(&error) {
            let _ = restore(base + ALLOC_PREMATURE_RVA, &ALLOC_PREMATURE_BYTES);
        }
        let _ = restore(
            base + DAG_NODE18_CURRENT_CALL_RVA,
            &DAG_NODE18_CURRENT_CALL_BYTES,
        );
        let _ = restore(base + ALLOC_PUBLISH_CALL_RVA, &ALLOC_PUBLISH_CALL_BYTES);
        tracing::warn!(?error, "world clear sync: could not remove premature pool active-bit store");
        return false;
    }

    tracing::info!("world clear sync: deferred ambient pool publication and ordered world-clear DAG node");
    true
}

/// Installs both the deferred pool-slot publication fix (`0xE5_0F40`) and the missing simulation
/// DAG dependency (`0x2E1_D060`: Node 13 -> Node 18). Returns `true` when installed.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped for the process and no title thread executes
/// these bytes yet.
pub unsafe fn install(base: usize, size: usize) -> bool {
    // SAFETY: forwarded from caller; every target site is verified inside `install_with` before
    // any write occurs, and no title thread executes these bytes yet.
    unsafe {
        install_with(
            base,
            size,
            |target, old, stub| detour::call_stub(target, old, stub),
            |target, old, new| detour::patch(target, old, new),
            |target, original| detour::restore_bytes(target, original),
        )
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    use super::*;

    #[repr(C)]
    struct SyntheticPool {
        storage: usize,
        stride: u32,
        capacity: u32,
        used: u32,
        pad14: u32,
        page_refs: usize,
        head: u64,
        flags: *mut u32,
        active_mask: u32,
    }

    #[test]
    fn publish_slot_stub_stores_slot_and_sets_only_target_active_bits() {
        let mut flags = [0x0002_0001u32, 0x0004_03BC, 0x0006_03BD, 0x0008_03BE];
        let mut pool = SyntheticPool {
            storage: 0,
            stride: 0xCB0,
            capacity: flags.len() as u32,
            used: 1,
            pad14: 0,
            page_refs: 0,
            head: 0,
            flags: flags.as_mut_ptr(),
            active_mask: 0x0001_FFFF,
        };
        let mut pool_global: *mut SyntheticPool = &mut pool;
        let stub_bytes = publish_slot_stub((&mut pool_global as *mut *mut SyntheticPool) as usize);
        let mapped = pengvin_linux::mem::code(&stub_bytes).expect("executable stub page");
        // SAFETY: `publish_slot_stub` follows Win64 ABI `(rcx: *mut u64, rdx: u64)`.
        let stub_fn: unsafe extern "win64" fn(*mut u64, u64) =
            unsafe { std::mem::transmute(mapped.as_ptr()) };

        let cases = [
            ("first_slot", 0u64, 0x0002_0001u32, 0x0003_FFFFu32),
            ("middle_slot", 1u64, 0x0004_03BCu32, 0x0005_FFFFu32),
            ("last_slot", 3u64, 0x0008_03BEu32, 0x0009_FFFFu32),
        ];

        for (name, slot, before, expected_after) in cases {
            flags = [0x0002_0001, 0x0004_03BC, 0x0006_03BD, 0x0008_03BE];
            assert_eq!(flags[slot as usize], before, "precondition {name}");
            let mut field_a80 = u64::MAX;

            // SAFETY: valid pointers and in-bounds slot index.
            unsafe { stub_fn(&mut field_a80, slot) };

            assert_eq!(field_a80, slot, "{name}: +0xa80 must receive slot index");
            assert_eq!(flags[slot as usize], expected_after, "{name}: target slot must become active while keeping generation bits");
            assert_eq!((!flags[slot as usize]) & pool.active_mask, 0, "{name}: scanner active test must pass");
            for (i, &word) in flags.iter().enumerate() {
                if i != slot as usize {
                    assert_ne!((!word) & pool.active_mask, 0, "{name}: neighbor slot {i} must remain free");
                }
            }
        }
    }

    static RECORDED_PREREQ: AtomicU64 = AtomicU64::new(0);
    static RECORDED_FLAG: AtomicU64 = AtomicU64::new(0);
    static RECORDED_CALL_ORDER: AtomicUsize = AtomicUsize::new(0);
    static ADD_DEP_ORDER: AtomicUsize = AtomicUsize::new(0);
    static CURRENT_NODE_ORDER: AtomicUsize = AtomicUsize::new(0);
    static ADD_DEP_ENTRY_RSP: AtomicUsize = AtomicUsize::new(0);
    static CURRENT_NODE_ENTRY_RSP: AtomicUsize = AtomicUsize::new(0);

    const NODE13_SENTINEL: u64 = 0x1122_3344_5566_7788;
    const NODE18_SENTINEL: u64 = 0x8877_6655_4433_2211;

    #[unsafe(naked)]
    unsafe extern "win64" fn fake_add_dependency(_prereq: u64, _flag: u64) {
        core::arch::naked_asm!(
            "mov r8, rsp",
            "jmp {inner}",
            inner = sym fake_add_dependency_inner,
        );
    }

    unsafe extern "win64" fn fake_add_dependency_inner(prereq: u64, flag: u64, entry_rsp: usize) {
        ADD_DEP_ENTRY_RSP.store(entry_rsp, Ordering::SeqCst);
        RECORDED_PREREQ.store(prereq, Ordering::SeqCst);
        RECORDED_FLAG.store(flag, Ordering::SeqCst);
        let step = RECORDED_CALL_ORDER.fetch_add(1, Ordering::SeqCst) + 1;
        ADD_DEP_ORDER.store(step, Ordering::SeqCst);
    }

    #[unsafe(naked)]
    unsafe extern "win64" fn fake_current_node() -> u64 {
        core::arch::naked_asm!(
            "mov rcx, rsp",
            "jmp {inner}",
            inner = sym fake_current_node_inner,
        );
    }

    unsafe extern "win64" fn fake_current_node_inner(entry_rsp: usize) -> u64 {
        CURRENT_NODE_ENTRY_RSP.store(entry_rsp, Ordering::SeqCst);
        let step = RECORDED_CALL_ORDER.fetch_add(1, Ordering::SeqCst) + 1;
        CURRENT_NODE_ORDER.store(step, Ordering::SeqCst);
        NODE18_SENTINEL
    }

    #[test]
    fn dag_dependency_stub_passes_spilled_node13_and_tail_calls_current_node() {
        RECORDED_PREREQ.store(0, Ordering::SeqCst);
        RECORDED_FLAG.store(0, Ordering::SeqCst);
        RECORDED_CALL_ORDER.store(0, Ordering::SeqCst);
        ADD_DEP_ORDER.store(0, Ordering::SeqCst);
        CURRENT_NODE_ORDER.store(0, Ordering::SeqCst);
        ADD_DEP_ENTRY_RSP.store(0, Ordering::SeqCst);
        CURRENT_NODE_ENTRY_RSP.store(0, Ordering::SeqCst);

        let stub_bytes = dag_dependency_stub(
            fake_add_dependency as *const () as usize,
            fake_current_node as *const () as usize,
        );
        let stub_page = pengvin_linux::mem::code(&stub_bytes).expect("executable dag stub");

        // Build a synthetic caller frame mirroring `0x2E1_D060`:
        //   sub rsp, 0x78                 ; 16-byte aligned frame (8 return addr + 0x78 = 0x80)
        //   mov [rsp + 0x50], rcx         ; spill Node 13 at retail offset +0x50 (independent of prod const)
        //   mov rax, imm64 (stub_page)
        //   call rax                      ; mimics `call 0x12E_C1F0` at +0x2E1_DD38
        //   add rsp, 0x78
        //   ret
        let mut caller = Vec::new();
        caller.extend_from_slice(&[0x48, 0x83, 0xEC, 0x78]);
        caller.extend_from_slice(&[0x48, 0x89, 0x4C, 0x24, 0x50]);
        caller.extend_from_slice(&[0x48, 0xB8]);
        caller.extend_from_slice(&(stub_page.as_ptr() as u64).to_le_bytes());
        caller.extend_from_slice(&[0xFF, 0xD0]);
        caller.extend_from_slice(&[0x48, 0x83, 0xC4, 0x78, 0xC3]);

        let caller_page = pengvin_linux::mem::code(&caller).expect("executable caller frame");
        // SAFETY: valid Win64 caller frame invoking `dag_dependency_stub`.
        let run: unsafe extern "win64" fn(u64) -> u64 =
            unsafe { std::mem::transmute(caller_page.as_ptr()) };

        let got = unsafe { run(NODE13_SENTINEL) };

        assert_eq!(got, NODE18_SENTINEL, "stub must return CurrentNode()'s result");
        assert_eq!(RECORDED_PREREQ.load(Ordering::SeqCst), NODE13_SENTINEL, "AddDependency must receive Node 13 from [caller_rsp+0x50]");
        assert_eq!(RECORDED_FLAG.load(Ordering::SeqCst), 1, "AddDependency must receive flag=1");
        assert_eq!(ADD_DEP_ORDER.load(Ordering::SeqCst), 1, "AddDependency must run first");
        assert_eq!(CURRENT_NODE_ORDER.load(Ordering::SeqCst), 2, "CurrentNode must run second");
        assert_eq!(ADD_DEP_ENTRY_RSP.load(Ordering::SeqCst) % 16, 8, "Win64 call entry must be 8 mod 16");
        assert_eq!(CURRENT_NODE_ENTRY_RSP.load(Ordering::SeqCst) % 16, 8, "Win64 tail-call entry must be 8 mod 16");
    }
}
