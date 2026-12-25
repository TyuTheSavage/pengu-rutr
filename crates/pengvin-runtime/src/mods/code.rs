//! ABI v1.6 code near the title: blocks a mod builds code in, within rel32 reach of the whole
//! title image; patches written with every other title thread stopped; and function tables for
//! the code in the blocks. Blocks stay mapped when the mod closes (patched code may still jump
//! there); its function tables go.

use std::ffi::c_void;
use std::ops::Range;
use std::sync::Mutex;

use pengvin_linux::mem::{self, Access};
use pengvin_loader::RuntimeFunction;
use pengvin_mod::code::{
    CODE_BUSY, CODE_FAILED, CODE_INVALID, CODE_MISMATCH, CODE_OK, CODE_PATCH_MAX, CodeApi, CodePatch,
};
use pengvin_win32::thread::{Patch, Refused};

const PAGE_READWRITE: u32 = 0x04;
const PAGE_EXECUTE_READ: u32 = 0x20;
const PAGE_EXECUTE_READWRITE: u32 = 0x40;
/// The most patches one call takes.
const MAX_PATCHES: usize = 1024;

#[derive(Default)]
struct State {
    blocks: Vec<Range<usize>>,
    /// Each added function table: the entries' address (its key) and every range an unwind reads
    /// through it (the block its code is in, the entries, each entry's unwind data).
    tables: Vec<(usize, Vec<Range<usize>>)>,
    /// The mod closed: no new block or table, even from a call that began before.
    closed: bool,
}

impl State {
    fn in_block(&self, range: &Range<usize>) -> bool {
        self.block_of(range).is_some()
    }

    /// The block holding all of `range`.
    fn block_of(&self, range: &Range<usize>) -> Option<Range<usize>> {
        self.blocks.iter().find(|block| block.start <= range.start && range.end <= block.end).cloned()
    }
}

/// Bytes of an `UNWIND_INFO`'s fixed head, the least an unwind reads at an entry's `unwind`.
const UNWIND_HEAD: usize = 4;

fn overlaps(a: &Range<usize>, b: &Range<usize>) -> bool {
    a.start < b.end && b.start < a.end
}

/// One mod's blocks and function tables.
pub(super) struct Code {
    image: Range<usize>,
    state: Mutex<State>,
}

impl Code {
    pub(super) fn new(base: usize, size: usize) -> Self {
        Self {
            image: base..base.saturating_add(size),
            state: Mutex::default(),
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Zeroed whole pages within rel32 reach of every byte of the image; 0 when refused.
    pub(super) fn alloc(&self, len: usize, access: u32) -> usize {
        let access = match access {
            PAGE_READWRITE => Access::ReadWrite,
            PAGE_EXECUTE_READWRITE => Access::ReadWriteExecute,
            _ => return 0,
        };
        if len == 0 || self.image.is_empty() {
            return 0;
        }
        let mut state = self.state();
        if state.closed {
            return 0;
        }
        let Ok(at) = mem::near(self.image.clone(), len) else {
            return 0;
        };
        let Some(len) = len.checked_next_multiple_of(mem::PAGE) else {
            mem::unmap_near(at);
            return 0;
        };
        let base = at.as_ptr() as usize;
        if access != Access::ReadWrite && mem::protect(base, len, access).is_err() {
            mem::unmap_near(at);
            return 0;
        }
        state.blocks.push(base..base + len);
        base
    }

    /// The pages holding `addr..addr + len`, all inside one of the blocks, get `access`.
    pub(super) fn protect(&self, addr: usize, len: usize, access: u32) -> bool {
        let access = match access {
            PAGE_READWRITE => Access::ReadWrite,
            PAGE_EXECUTE_READ => Access::ReadExecute,
            PAGE_EXECUTE_READWRITE => Access::ReadWriteExecute,
            _ => return false,
        };
        let Some(end) = addr.checked_add(len).and_then(|end| end.checked_next_multiple_of(mem::PAGE)) else {
            return false;
        };
        let pages = addr & !(mem::PAGE - 1)..end;
        let state = self.state();
        len != 0 && state.in_block(&pages) && mem::protect(pages.start, pages.len(), access).is_ok()
    }

    /// Gives back the block at `base`, and drops every function table an unwind would read in it:
    /// its code, its entries or their unwind data.
    pub(super) fn free(&self, base: usize) -> bool {
        let mut state = self.state();
        let Some(at) = state.blocks.iter().position(|block| block.start == base) else {
            return false;
        };
        let block = state.blocks[at].clone();
        state.tables.retain(|(key, reads)| {
            let over = reads.iter().any(|read| overlaps(read, &block));
            if over {
                pengvin_loader::delete_function_table(*key as *const RuntimeFunction);
            }
            !over
        });
        if mem::release(base).is_err() {
            return false;
        }
        state.blocks.swap_remove(at);
        true
    }

    /// `count` patches laid out as `pengvin_code_patch_t`, each in the image or one block, written
    /// with every other title thread stopped; a `CODE_*`.
    ///
    /// # Safety
    /// `patches` is null or names `count` patches of the size its first one gives, whose pointers
    /// name `len` bytes each.
    pub(super) unsafe fn patch(&self, patches: *const CodePatch, count: usize, attempts: u32) -> u32 {
        if patches.is_null() || count == 0 || count > MAX_PATCHES {
            return CODE_INVALID;
        }
        // SAFETY: the caller's contract; only the size is read before it is known to cover the rest.
        let stride = unsafe { (&raw const (*patches).size).read_unaligned() };
        if stride < CodePatch::SIZE_V1_6 {
            return CODE_INVALID;
        }
        let state = self.state();
        let mut wanted = Vec::with_capacity(count);
        for i in 0..count {
            // SAFETY: as above: patch `i` starts `i * stride` bytes in, and is at least v1.6's size.
            let p = unsafe { patches.byte_add(i * stride as usize).read_unaligned() };
            let len = p.len as usize;
            let Some(end) = p.addr.checked_add(len) else {
                return CODE_INVALID;
            };
            let site = p.addr..end;
            let inside = (self.image.start <= site.start && site.end <= self.image.end) || state.in_block(&site);
            if p.size != stride || !(1..=CODE_PATCH_MAX as usize).contains(&len) || p.bytes.is_null() || !inside {
                return CODE_INVALID;
            }
            // SAFETY: the caller lends `len` bytes at each non-null pointer for the call.
            let (bytes, expected) = unsafe {
                (
                    std::slice::from_raw_parts(p.bytes, len),
                    (!p.expected.is_null()).then(|| std::slice::from_raw_parts(p.expected, len)),
                )
            };
            wanted.push((Patch { at: p.addr, expected, bytes }, p.out_previous));
        }
        let list: Vec<Patch<'_>> = wanted.iter().map(|(patch, _)| *patch).collect();
        // SAFETY: every site is in the title's image or this mod's own block: the mod's to rewrite.
        // The state stays held, so no block is given back meanwhile.
        match unsafe { pengvin_win32::thread::patch_paused(&list, attempts) } {
            Ok(previous) => {
                for ((_, out), held) in wanted.iter().zip(previous) {
                    if !out.is_null() {
                        // SAFETY: the caller lends `len` writable bytes at a non-null out_previous.
                        unsafe { std::ptr::copy_nonoverlapping(held.as_ptr(), *out, held.len()) };
                    }
                }
                CODE_OK
            }
            Err(Refused::Invalid) => CODE_INVALID,
            Err(Refused::Mismatch) => CODE_MISMATCH,
            Err(Refused::Busy) => CODE_BUSY,
            Err(Refused::Failed) => CODE_FAILED,
        }
    }

    /// `RtlAddFunctionTable` for entries whose code is inside one block.
    ///
    /// # Safety
    /// `functions` is null or names `count` entries; they and their unwind data stay in place
    /// until deleted.
    pub(super) unsafe fn add_table(&self, functions: *const c_void, count: u32, base: u64) -> bool {
        let functions = functions.cast::<RuntimeFunction>();
        let Some(bytes) = (count as usize).checked_mul(size_of::<RuntimeFunction>()) else {
            return false;
        };
        if functions.is_null()
            || !functions.is_aligned()
            || count == 0
            || !pengvin_loader::title_read::is_readable(functions as usize, bytes)
        {
            return false;
        }
        // SAFETY: `count` readable, aligned entries (checked above).
        let entries = unsafe { std::slice::from_raw_parts(functions, count as usize) };
        let base = base as usize;
        let key = functions as usize;
        let mut state = self.state();
        let mut code_block: Option<Range<usize>> = None;
        let mut reads = vec![key..key + bytes];
        for entry in entries {
            let code = base.checked_add(entry.begin as usize).zip(base.checked_add(entry.end as usize));
            let Some((start, end)) = code.filter(|(start, end)| start < end) else {
                return false;
            };
            // Every entry's code in the same block, so the table goes with that block.
            match (state.block_of(&(start..end)), &code_block) {
                (Some(block), None) => code_block = Some(block),
                (Some(block), Some(first)) if block == *first => {}
                _ => return false,
            }
            let Some(unwind) = base.checked_add(entry.unwind as usize) else {
                return false;
            };
            reads.push(unwind..unwind.saturating_add(UNWIND_HEAD));
        }
        let Some(code_block) = code_block else {
            return false;
        };
        reads.push(code_block);
        if state.closed || state.tables.iter().any(|(k, _)| *k == key) {
            return false;
        }
        // SAFETY: the caller's contract.
        if !unsafe { pengvin_loader::add_function_table(functions, count, base as u64) } {
            return false;
        }
        state.tables.push((key, reads));
        true
    }

    /// `RtlDeleteFunctionTable` for a table this mod added.
    pub(super) fn delete_table(&self, functions: *const c_void) -> bool {
        let mut state = self.state();
        let Some(at) = state.tables.iter().position(|(key, _)| *key == functions as usize) else {
            return false;
        };
        let (key, _) = state.tables.swap_remove(at);
        pengvin_loader::delete_function_table(key as *const RuntimeFunction)
    }

    /// The mod closed: its function tables go.
    pub(super) fn close(&self) {
        let mut state = self.state();
        state.closed = true;
        for (key, _) in std::mem::take(&mut state.tables) {
            pengvin_loader::delete_function_table(key as *const RuntimeFunction);
        }
    }
}

// --- FFI (ctx is the mod's `ModContext`) ---

fn with<R>(ctx: usize, refused: R, f: impl FnOnce(&Code) -> R) -> R {
    // SAFETY: `ctx` is the pinned `ModContext` the host API was built for.
    match unsafe { super::mod_ctx(ctx) } {
        Some(c) if !c.calls.closed() => f(&c.code),
        _ => refused,
    }
}

unsafe extern "C" fn near_alloc_ffi(ctx: usize, len: usize, access: u32) -> usize {
    with(ctx, 0, |code| code.alloc(len, access))
}

unsafe extern "C" fn near_protect_ffi(ctx: usize, addr: usize, len: usize, access: u32) -> bool {
    with(ctx, false, |code| code.protect(addr, len, access))
}

unsafe extern "C" fn near_free_ffi(ctx: usize, addr: usize) -> bool {
    with(ctx, false, |code| code.free(addr))
}

unsafe extern "C" fn patch_paused_ffi(ctx: usize, patches: *const CodePatch, count: usize, attempts: u32) -> u32 {
    // SAFETY: the mod lends the patches for the call.
    with(ctx, CODE_INVALID, |code| unsafe { code.patch(patches, count, attempts) })
}

unsafe extern "C" fn add_function_table_ffi(ctx: usize, functions: *const c_void, count: u32, base: u64) -> bool {
    // SAFETY: the mod keeps its entries in place until it deletes them.
    with(ctx, false, |code| unsafe { code.add_table(functions, count, base) })
}

unsafe extern "C" fn delete_function_table_ffi(ctx: usize, functions: *const c_void) -> bool {
    with(ctx, false, |code| code.delete_table(functions))
}

pub(super) fn api(ctx: usize) -> CodeApi {
    CodeApi {
        ctx,
        near_alloc: near_alloc_ffi,
        near_protect: near_protect_ffi,
        near_free: near_free_ffi,
        patch_paused: patch_paused_ffi,
        add_function_table: add_function_table_ffi,
        delete_function_table: delete_function_table_ffi,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pengvin_linux::mem::{Mapping, page_size};

    /// A stand-in for the title's image: 16 readable pages.
    fn image() -> (Mapping, Code) {
        let pages = Mapping::anonymous(16 * page_size(), Access::Read).unwrap();
        let code = Code::new(pages.addr(), 16 * page_size());
        (pages, code)
    }

    fn patch(at: usize, expected: Option<&[u8]>, bytes: &[u8], out: Option<&mut [u8]>) -> CodePatch {
        CodePatch {
            size: CodePatch::SIZE_V1_6,
            len: bytes.len() as u32,
            addr: at,
            expected: expected.map_or(std::ptr::null(), <[u8]>::as_ptr),
            bytes: bytes.as_ptr(),
            out_previous: out.map_or(std::ptr::null_mut(), <[u8]>::as_mut_ptr),
        }
    }

    #[test]
    fn patches_land_only_in_the_image_or_the_mods_blocks() {
        let (_pages, code) = image();
        let block = code.alloc(page_size(), PAGE_READWRITE);
        // SAFETY: the block is ours and writable.
        unsafe { std::ptr::copy_nonoverlapping([1u8, 2, 3, 4].as_ptr(), block as *mut u8, 4) };
        assert!(code.protect(block, 4, PAGE_EXECUTE_READ));
        let other = Mapping::anonymous(page_size(), Access::ReadWrite).unwrap();
        let wide = [0u8; CODE_PATCH_MAX as usize + 1];

        let cases = [
            ("not a block", patch(other.addr(), None, &[9], None)),
            ("past the block", patch(block + page_size() - 1, None, &[9, 9], None)),
            ("too long", patch(block, None, &wide, None)),
            ("empty", patch(block, None, &[], None)),
            ("too small", CodePatch { size: CodePatch::SIZE_V1_6 - 8, ..patch(block, None, &[9], None) }),
            ("no bytes", CodePatch { bytes: std::ptr::null(), ..patch(block, None, &[9], None) }),
        ];
        for (name, p) in cases {
            // SAFETY: one patch whose pointers live for the call.
            assert_eq!(unsafe { code.patch(&p, 1, 1) }, CODE_INVALID, "{name}");
        }
        // SAFETY: no patches.
        assert_eq!(unsafe { code.patch(std::ptr::null(), 1, 1) }, CODE_INVALID);
        assert_eq!(unsafe { code.patch(&patch(block, None, &[9], None), 0, 1) }, CODE_INVALID);
        assert_eq!(first_four(block), [1, 2, 3, 4], "nothing written");

        let mismatched = patch(block, Some(&[4, 3]), &[9, 9], None);
        // SAFETY: as above.
        assert_eq!(unsafe { code.patch(&mismatched, 1, 1) }, CODE_MISMATCH);
        let mut previous = [0u8; 2];
        let both = [
            patch(block + 1, Some(&[2, 3]), &[7, 7], Some(&mut previous)),
            patch(code.image.start, None, &[5], None),
        ];
        // SAFETY: as above.
        assert_eq!(unsafe { code.patch(both.as_ptr(), 2, 1) }, CODE_OK);
        assert_eq!(previous, [2, 3]);
        assert_eq!(first_four(block), [1, 7, 7, 4]);
        // SAFETY: the image stand-in stays readable.
        assert_eq!(unsafe { *(code.image.start as *const u8) }, 5);
    }

    fn first_four(at: usize) -> [u8; 4] {
        // SAFETY: the test's readable block.
        unsafe { (at as *const [u8; 4]).read() }
    }
}
