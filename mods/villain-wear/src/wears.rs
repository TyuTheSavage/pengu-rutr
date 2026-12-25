//! Calls into game functions for the garment-capture self-test probes (the Vicky look hooks that used to live here are
//! gone: the built-in Protagonist Swap, `pswap`, dresses the leads).

/// The title routines the garment-capture self-test probes call (findings/BR-probe-build.md; `live::LiveGame` wired and
/// `probe_live`). They sit here because this file is the DLL's one place for calls into game functions (source audit in
/// wears-pure `hardened_audit`). Contract for every caller: the routine's prologue was checked against
/// `probe_logic::PROLOGUES` for this `base` (`probe_live::configure` refuses otherwise), the call runs on the frame hook
/// thread inside `guard::guarded`, and pointers passed are the caller's own buffers. Nothing here is reached unless
/// `probe_e0` or `probe_hat` is on.
pub mod probe_calls {
    use crate::probe_logic::{lock_taken, ForceCall, FN_AUTOSAVE, FN_BUILD_KEY, FN_EQUIP, FN_LOCK_LEAVE, FN_LOOKUP, FN_REMOVE, FN_REQUEST, FN_RESIDENT, LOCK_COUNT_OFFSET, LOCK_FREE, SAVE_LOCK};

    #[repr(C, align(32))]
    struct Block32([u8; 32]);
    #[repr(C, align(16))]
    struct Pos16([u8; 16]);

    /// metaped_lookup_item 0x65FB0(type, item) -> item record or 0 (pure table lookup).
    pub fn lookup(base: usize, mtype: u8, item: u32) -> u64 {
        // SAFETY: see the module contract.
        unsafe {
            let f: unsafe extern "win64" fn(u8, u32) -> u64 = std::mem::transmute(base + FN_LOOKUP);
            f(mtype, item)
        }
    }

    /// BuildItemKey 0x1A67930(key, item, metaped type, pack): writes only the 12-byte key (zeroed when refused).
    pub fn build_key(base: usize, key: &mut [u8; 12], item: u32, mtype: u32, pack: u32) {
        // SAFETY: see the module contract; `key` is 12 bytes of ours.
        unsafe {
            let f: unsafe extern "win64" fn(*mut u8, u32, u32, u32) -> *mut u8 = std::mem::transmute(base + FN_BUILD_KEY);
            f(key.as_mut_ptr(), item, mtype, pack);
        }
    }

    /// RequestMetaPedAsset 0x7A0E80(out, key, flag, pos, delegate, delegate): zeroed 16-aligned pos and zeroed 32-byte
    /// delegate blocks (never null, A-wardrobe s2).
    pub fn request(base: usize, key: &[u8; 12], flag: u32) {
        let mut out = Block32([0; 32]);
        let pos = Pos16([0; 16]);
        let (a, b) = (Block32([0; 32]), Block32([0; 32]));
        // SAFETY: see the module contract; all blocks are ours and live across the call.
        unsafe {
            let f: unsafe extern "win64" fn(*mut u8, *const u8, u32, *const u8, *const u8, *const u8) = std::mem::transmute(base + FN_REQUEST);
            f(out.0.as_mut_ptr(), key.as_ptr(), flag, pos.0.as_ptr(), a.0.as_ptr(), b.0.as_ptr());
        }
    }

    /// IsResident 0x19E4DD0(key) -> nonzero when the item's files are loaded.
    pub fn resident(base: usize, key: &[u8; 12]) -> u8 {
        // SAFETY: see the module contract.
        unsafe {
            let f: unsafe extern "win64" fn(*const u8) -> u8 = std::mem::transmute(base + FN_RESIDENT);
            f(key.as_ptr())
        }
    }

    /// DirectEquipItem 0x19E4E60(ped, key, mode, null list, delegate, delegate) -> 0 when refused. Mode 1 = additive.
    pub fn equip(base: usize, ped: usize, key: &[u8; 12], mode: u8) -> u8 {
        let (a, b) = (Block32([0; 32]), Block32([0; 32]));
        // SAFETY: see the module contract; `ped` is the live player CPed the caller just re-read.
        unsafe {
            let f: unsafe extern "win64" fn(usize, *const u8, u8, *const u8, *const u8, *const u8) -> u8 = std::mem::transmute(base + FN_EQUIP);
            f(ped, key.as_ptr(), mode, std::ptr::null(), a.0.as_ptr(), b.0.as_ptr())
        }
    }

    /// RemoveMetaPedItem 0x19E50C0(entity id, item, hide).
    pub fn remove(base: usize, ent: u32, item: u32, hide: u32) {
        // SAFETY: see the module contract.
        unsafe {
            let f: unsafe extern "win64" fn(u32, u32, u32) = std::mem::transmute(base + FN_REMOVE);
            f(ent, item, hide);
        }
    }

    /// The autosave native's own sequence (handler 0x4461180, findings/BP s3) with a bounded lock enter: take lock
    /// 0xAAD44E0 by one `lock cmpxchg` from LOCK_FREE to (tid << 32) | 1 and set its count to 1 (what 0x4B40 does on a
    /// free lock, findings/BR s9), or give up at once with the word found; never 0x4B40 itself, which can block. Then
    /// 0x44817F0() -> bool (starts the autosave task or refuses), then the title's own leave 0x4D9DAB0(0xAAD44E0).
    /// `tid` = this thread's title thread id; the caller checked the lock is 8-aligned and readable.
    pub fn force_autosave(base: usize, tid: u32) -> ForceCall {
        use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed}};
        let lock = base + SAVE_LOCK;
        // SAFETY: see the module contract; the lock object is the title's global the native passes, 8-aligned.
        unsafe {
            let word = AtomicU64::from_ptr(lock as *mut u64);
            if let Err(found) = word.compare_exchange(LOCK_FREE, lock_taken(tid), Acquire, Relaxed) {
                return ForceCall::LockBusy(found);
            }
            AtomicU32::from_ptr((lock + LOCK_COUNT_OFFSET) as *mut u32).store(1, Relaxed);
            let request: unsafe extern "win64" fn() -> u8 = std::mem::transmute(base + FN_AUTOSAVE);
            let leave: unsafe extern "win64" fn(usize) = std::mem::transmute(base + FN_LOCK_LEAVE);
            let r = request();
            leave(lock);
            ForceCall::Ret(r)
        }
    }
}
