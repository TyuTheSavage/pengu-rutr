//! PengVIn ABI v1.1 call-site and entry hooks for Villain Wear (`extern "win64"` thunks).

#![allow(dead_code)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Regs {
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub rax: u64,
    pub flags: u64,
    pub ret: u64,
}

pub type Before = unsafe extern "win64" fn(*mut Regs);
pub type After = unsafe extern "win64" fn(usize);
pub type AfterTagged = unsafe extern "win64" fn(usize, usize, u64);

static PAGES: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
/// True while executing inside `NativeMod::register()` (pre-boot staging phase).
static IN_PREBOOT: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_preboot(active: bool) {
    IN_PREBOOT.store(active, Ordering::Release);
}

pub fn is_call_to(code: &[u8], site: usize, target: usize) -> bool {
    code.len() >= 5
        && code[0] == 0xE8
        && (site as i64 + 5 + i64::from(i32::from_le_bytes([code[1], code[2], code[3], code[4]]))) as usize == target
}

pub fn is_our_code(addr: usize) -> bool {
    let g = PAGES.lock().unwrap_or_else(|e| e.into_inner());
    g.iter().any(|&(lo, hi)| addr >= lo && addr < hi)
}

fn before_thunk(before: usize, replaced: &[u8], resume: usize, skippable: bool) -> Vec<u8> {
    thunk(before, replaced, resume, skippable, false)
}

fn thunk(before: usize, replaced: &[u8], resume: usize, skippable: bool, aligned: bool) -> Vec<u8> {
    let mut c = vec![0x9C, 0x50, 0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53];
    c.extend([0x48, 0x81, 0xEC, 0x88, 0, 0, 0]); // sub rsp, 0x88
    for x in 0..6u8 {
        c.extend([0xF3, 0x0F, 0x7F, 0x44 | (x << 3), 0x24, 0x20 + 0x10 * x]);
    }
    c.extend([0x48, 0x8D, 0x8C, 0x24, 0x88, 0, 0, 0]); // lea rcx, [rsp+0x88]
    if aligned {
        c.extend([0x48, 0x89, 0xE0]); // mov rax, rsp
        c.extend([0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
        c.extend([0x48, 0x83, 0xEC, 0x30]); // sub rsp, 0x30
        c.extend([0x48, 0x89, 0x44, 0x24, 0x28]); // mov [rsp+0x28], rax
    }
    c.extend([0x48, 0xB8]);
    c.extend((before as u64).to_le_bytes());
    c.extend([0xFF, 0xD0]); // call rax (win64 ABI)
    if aligned {
        c.extend([0x48, 0x8B, 0x64, 0x24, 0x28]); // mov rsp, [rsp+0x28]
    }
    for x in 0..6u8 {
        c.extend([0xF3, 0x0F, 0x6F, 0x44 | (x << 3), 0x24, 0x20 + 0x10 * x]);
    }
    c.extend([0x48, 0x81, 0xC4, 0x88, 0, 0, 0]); // add rsp, 0x88
    c.extend([0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58, 0x5A, 0x59, 0x58, 0x9D]);
    if skippable {
        // `before` sets `regs.rax = 0` to continue to the target, or non-zero to skip and return `rax`.
        c.extend([0x48, 0x85, 0xC0, 0x74, 0x01, 0xC3]); // test rax, rax; jz +1; ret
    }
    c.extend(replaced);
    c.extend([0xFF, 0x25, 0, 0, 0, 0]);
    c.extend((resume as u64).to_le_bytes());
    c
}

pub fn place(near_to: usize, code: &[u8]) -> Result<usize, String> {
    alloc_sealed(near_to, code)
}

fn alloc_sealed(_near_to: usize, code: &[u8]) -> Result<usize, String> {
    if code.len() > 4096 {
        return Err("hook thunk too large".to_owned());
    }
    let host = crate::host().ok_or_else(|| "host unavailable for alloc_near_stub".to_owned())?;
    let addr = unsafe { host.hooks().alloc_near_stub(code) }
        .ok_or_else(|| "hooks::alloc_near_stub failed".to_owned())?;
    PAGES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push((addr, addr + code.len().max(4096)));
    Ok(addr)
}

fn rel32(from_end: usize, to: usize) -> Result<[u8; 4], String> {
    let rel = to as i64 - from_end as i64;
    i32::try_from(rel)
        .map(i32::to_le_bytes)
        .map_err(|_| "hook thunk out of rel32 reach".to_owned())
}

#[derive(Clone, Debug)]
pub struct Patch {
    pub at: usize,
    pub expected: Vec<u8>,
    pub new: Vec<u8>,
    pub what: &'static str,
}

pub fn redirect_call(
    site: usize,
    target: usize,
    before: Before,
    skippable: bool,
    what: &'static str,
) -> Result<Patch, String> {
    let mut found = [0u8; 5];
    if !crate::mem::bytes(site, &mut found) {
        return Err(format!("{what}: unreadable at {site:#x}"));
    }
    if !is_call_to(&found, site, target) {
        return Err(format!("{what}: bytes at {site:#x} are {found:02x?}, not call {target:#x}"));
    }
    let thunk = alloc_sealed(site, &before_thunk(before as usize, &[], target, skippable))?;
    let mut new = vec![0xE8];
    new.extend(rel32(site + 5, thunk)?);
    Ok(Patch { at: site, expected: found.to_vec(), new, what })
}

pub fn hook_entry(
    entry: usize,
    prologue: &[u8],
    before: Before,
    what: &'static str,
) -> Result<Patch, String> {
    if prologue.len() < 5 {
        return Err(format!("{what}: prologue < 5 bytes"));
    }
    let mut found = vec![0u8; prologue.len()];
    if !crate::mem::bytes(entry, &mut found) {
        return Err(format!("{what}: unreadable at {entry:#x}"));
    }
    if found != prologue {
        return Err(format!("{what}: bytes at {entry:#x} differ"));
    }
    let thunk = alloc_sealed(entry, &before_thunk(before as usize, prologue, entry + prologue.len(), false))?;
    let mut new = vec![0xE9];
    new.extend(rel32(entry + 5, thunk)?);
    new.resize(prologue.len(), 0x90);
    Ok(Patch { at: entry, expected: found, new, what })
}

pub fn after_stub(_page: usize, after: usize, replaced: &[u8], resume: usize) -> Vec<u8> {
    let mut head = Vec::with_capacity(128);
    head.extend([0x48, 0x83, 0xEC, 0x28]); // sub rsp, 0x28
    head.extend([0x48, 0x89, 0x4C, 0x24, 0x20]); // mov [rsp+0x20], rcx
    let call_pos = head.len();
    head.extend([0xE8, 0, 0, 0, 0]);
    head.extend([0x50]); // push rax
    head.extend([0x48, 0x83, 0xEC, 0x28]); // sub rsp, 0x28
    head.extend([0x48, 0x8B, 0x4C, 0x24, 0x50]); // mov rcx, [rsp+0x50] (saved original rcx)
    head.extend([0x48, 0xB8]);
    head.extend((after as u64).to_le_bytes());
    head.extend([0xFF, 0xD0]); // call after(orig_rcx)
    head.extend([0x48, 0x83, 0xC4, 0x28]); // add rsp, 0x28
    head.extend([0x58]); // pop rax
    head.extend([0x48, 0x83, 0xC4, 0x28]); // add rsp, 0x28
    head.extend([0xC3]); // ret
    let orig_pos = head.len();
    let rel = (orig_pos as i32) - ((call_pos + 5) as i32);
    head[call_pos + 1..call_pos + 5].copy_from_slice(&rel.to_le_bytes());
    head.extend(replaced);
    head.extend([0xFF, 0x25, 0, 0, 0, 0]);
    head.extend((resume as u64).to_le_bytes());
    head
}

pub fn hook_entry_after(
    entry: usize,
    prologue: &[u8],
    after: After,
    what: &'static str,
) -> Result<Patch, String> {
    if prologue.len() < 5 {
        return Err(format!("{what}: prologue < 5 bytes"));
    }
    let mut found = vec![0u8; prologue.len()];
    if !crate::mem::bytes(entry, &mut found) {
        return Err(format!("{what}: unreadable at {entry:#x}"));
    }
    if found != prologue {
        return Err(format!("{what}: bytes at {entry:#x} differ"));
    }
    let code = after_stub(0, after as usize, prologue, entry + prologue.len());
    let thunk = alloc_sealed(entry, &code)?;
    let mut new = vec![0xE9];
    new.extend(rel32(entry + 5, thunk)?);
    new.resize(prologue.len(), 0x90);
    Ok(Patch { at: entry, expected: found, new, what })
}

pub fn hook_entry_after_tagged(
    entry: usize,
    prologue: &[u8],
    after: AfterTagged,
    tag: u64,
    what: &'static str,
) -> Result<Patch, String> {
    if prologue.len() < 5 {
        return Err(format!("{what}: prologue < 5 bytes"));
    }
    let mut found = vec![0u8; prologue.len()];
    if !crate::mem::bytes(entry, &mut found) {
        return Err(format!("{what}: unreadable at {entry:#x}"));
    }
    if found != prologue {
        return Err(format!("{what}: bytes at {entry:#x} differ"));
    }
    let mut head = Vec::new();
    head.extend([0x48, 0x83, 0xEC, 0x28]); // sub rsp, 0x28
    head.extend([0x48, 0x89, 0x4C, 0x24, 0x20]); // mov [rsp+0x20], rcx
    let call_pos = head.len();
    head.extend([0xE8, 0, 0, 0, 0]); // call orig
    head.extend([0x50]); // push rax
    head.extend([0x48, 0x83, 0xEC, 0x28]); // sub rsp, 0x28
    head.extend([0x48, 0x8B, 0x4C, 0x24, 0x50]); // mov rcx, [rsp+0x50] (orig rcx)
    head.extend([0x48, 0x8B, 0x54, 0x24, 0x28]); // mov rdx, [rsp+0x28] (rax)
    head.extend([0x49, 0xB8]);
    head.extend(tag.to_le_bytes()); // mov r8, tag
    head.extend([0x48, 0xB8]);
    head.extend((after as usize as u64).to_le_bytes());
    head.extend([0xFF, 0xD0]); // call after(orig_rcx, rax, tag)
    head.extend([0x48, 0x83, 0xC4, 0x28]); // add rsp, 0x28
    head.extend([0x58]); // pop rax
    head.extend([0x48, 0x83, 0xC4, 0x28]); // add rsp, 0x28
    head.extend([0xC3]); // ret
    let orig_pos = head.len();
    let rel = (orig_pos as i32) - ((call_pos + 5) as i32);
    head[call_pos + 1..call_pos + 5].copy_from_slice(&rel.to_le_bytes());
    head.extend(prologue);
    head.extend([0xFF, 0x25, 0, 0, 0, 0]);
    head.extend(((entry + prologue.len()) as u64).to_le_bytes());
    let thunk = alloc_sealed(entry, &head)?;
    let mut new = vec![0xE9];
    new.extend(rel32(entry + 5, thunk)?);
    new.resize(prologue.len(), 0x90);
    Ok(Patch { at: entry, expected: found, new, what })
}

/// Around a native handler `fn(ctx)`: `swap(ctx, tag)` before it, `restore(ctx, saved)` after it with what `swap`
/// returned. The handler runs from a copy of its whole-instruction `prologue`.
pub type Swap = unsafe extern "win64" fn(usize, u64) -> u64;
pub type Restore = unsafe extern "win64" fn(usize, u64);

pub fn around_stub(swap: usize, restore: usize, tag: u64, replaced: &[u8], resume: usize) -> Vec<u8> {
    let mut h = Vec::with_capacity(128);
    h.extend([0x53, 0x56]); // push rbx; push rsi (entered with rsp 8 mod 16: still 8 mod 16)
    h.extend([0x48, 0x83, 0xEC, 0x28]); // sub rsp, 0x28 (shadow space; rsp 16-aligned for the calls)
    h.extend([0x48, 0x89, 0xCB]); // mov rbx, rcx (ctx)
    h.extend([0x48, 0xBA]);
    h.extend(tag.to_le_bytes()); // mov rdx, tag
    h.extend([0x48, 0xB8]);
    h.extend((swap as u64).to_le_bytes());
    h.extend([0xFF, 0xD0]); // call swap(ctx, tag)
    h.extend([0x48, 0x89, 0xC6]); // mov rsi, rax (saved)
    h.extend([0x48, 0x89, 0xD9]); // mov rcx, rbx
    let call_pos = h.len();
    h.extend([0xE8, 0, 0, 0, 0]); // call the handler
    h.extend([0x48, 0x89, 0xD9]); // mov rcx, rbx
    h.extend([0x48, 0x89, 0xF2]); // mov rdx, rsi
    h.extend([0x48, 0x89, 0xC3]); // mov rbx, rax (its return value)
    h.extend([0x48, 0xB8]);
    h.extend((restore as u64).to_le_bytes());
    h.extend([0xFF, 0xD0]); // call restore(ctx, saved)
    h.extend([0x48, 0x89, 0xD8]); // mov rax, rbx
    h.extend([0x48, 0x83, 0xC4, 0x28]); // add rsp, 0x28
    h.extend([0x5E, 0x5B, 0xC3]); // pop rsi; pop rbx; ret
    let orig_pos = h.len();
    let rel = (orig_pos as i32) - ((call_pos + 5) as i32);
    h[call_pos + 1..call_pos + 5].copy_from_slice(&rel.to_le_bytes());
    h.extend(replaced);
    h.extend([0xFF, 0x25, 0, 0, 0, 0]);
    h.extend((resume as u64).to_le_bytes());
    h
}

pub fn hook_entry_around(entry: usize, prologue: &[u8], swap: Swap, restore: Restore, tag: u64, what: &'static str) -> Result<Patch, String> {
    if prologue.len() < 5 {
        return Err(format!("{what}: prologue < 5 bytes"));
    }
    let mut found = vec![0u8; prologue.len()];
    if !crate::mem::bytes(entry, &mut found) {
        return Err(format!("{what}: unreadable at {entry:#x}"));
    }
    if found != prologue {
        return Err(format!("{what}: bytes at {entry:#x} differ"));
    }
    let code = around_stub(swap as usize, restore as usize, tag, prologue, entry + prologue.len());
    let thunk = alloc_sealed(entry, &code)?;
    let mut new = vec![0xE9];
    new.extend(rel32(entry + 5, thunk)?);
    new.resize(prologue.len(), 0x90);
    Ok(Patch { at: entry, expected: found, new, what })
}

pub fn undo(p: &Patch) -> Patch {
    Patch { at: p.at, expected: p.new.clone(), new: p.expected.clone(), what: p.what }
}

#[derive(Debug, Clone)]
pub enum WriteOk {
    Wrote { suspended: usize },
}

#[derive(Debug, Clone)]
pub struct WriteFail {
    pub reason: String,
    pub wrote: usize,
    pub total: usize,
    pub modified: bool,
}

impl std::fmt::Display for WriteFail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({}/{})", self.reason, self.wrote, self.total)
    }
}

pub fn outcome_of(r: Result<WriteOk, WriteFail>) -> crate::install_state::Outcome {
    match r {
        Ok(_) => crate::install_state::Outcome::Clean,
        Err(f) if !f.modified => crate::install_state::Outcome::FailedBefore(f.reason),
        Err(f) => crate::install_state::Outcome::FailedModified(f.reason),
    }
}

pub fn write_live(patches: &[Patch]) -> Result<WriteOk, WriteFail> {
    let Some(host) = crate::host() else {
        return Err(WriteFail {
            reason: "host unavailable".to_owned(),
            wrote: 0,
            total: patches.len(),
            modified: false,
        });
    };
    let preboot = IN_PREBOOT.load(Ordering::Acquire);
    for (i, p) in patches.iter().enumerate() {
        let mut cur = vec![0u8; p.expected.len()];
        if !crate::mem::bytes(p.at, &mut cur) || cur != p.expected {
            return Err(WriteFail {
                reason: format!("{}: bytes mismatch at {:#x}", p.what, p.at),
                wrote: i,
                total: patches.len(),
                modified: i > 0,
            });
        }
        let ok = if preboot {
            unsafe { host.hooks().stage_patch(p.at, &p.expected, &p.new) }
        } else {
            unsafe { host.memory_ext().patch_live(p.at, Some(&p.expected), &p.new) }
        };
        if !ok {
            return Err(WriteFail {
                reason: format!(
                    "{}: {} failed at {:#x}",
                    p.what,
                    if preboot { "stage_patch" } else { "patch_live" },
                    p.at
                ),
                wrote: i,
                total: patches.len(),
                modified: i > 0,
            });
        }
    }
    Ok(WriteOk::Wrote { suspended: 0 })
}

#[cfg(test)]
mod thunk_tests {
    use super::*;

    #[test]
    fn skippable_before_thunk_emits_test_jz_ret_before_resume() {
        let plain = before_thunk(0x1122_3344_5566_7788, &[], 0xAABB_CCDD_EEFF_0011, false);
        let skip = before_thunk(0x1122_3344_5566_7788, &[], 0xAABB_CCDD_EEFF_0011, true);
        assert_eq!(skip.len(), plain.len() + 6);
        let at = plain.len() - 14;
        assert_eq!(plain[at - 1], 0x9D); // popfq
        assert_eq!(&skip[at..at + 6], &[0x48, 0x85, 0xC0, 0x74, 0x01, 0xC3]);
        assert_eq!(&skip[at + 6..], &plain[at..]);
    }
}
