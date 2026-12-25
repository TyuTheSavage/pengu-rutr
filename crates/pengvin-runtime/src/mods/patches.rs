//! Unified pre-boot code patches/hooks and runtime detours for ABI v1 native mods.
//!
//! All hook callbacks use the Linux System V ABI (`pengvin_mod::hooks::HookCallback`),
//! bridged internally from the Win64 title trampoline frame (`0x190`-byte [`Regs`]).
//! Every staged edit and runtime detour tracks its owning `mod_id` so cross-mod address
//! collisions are recorded cleanly and failed mods can be rolled back without affecting
//! earlier mods.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fmt;
use std::mem::{align_of, offset_of};
use std::ops::Range;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Mutex, OnceLock};

use anyhow::{Result, anyhow};
use pengvin_mod::hooks::{HookCallback, Regs};

use pengvin_loader::near;
use pengvin_loader::prologue::{MAX_LEN as MAX_ENTRY_PROLOGUE, Prologue};

pub(crate) use super::packages::HookCollision;

const MIN_VALID_ADDR: usize = 0x1_0000;

const _: () = {
    assert!(size_of::<Regs>() == 0x190);
    assert!(offset_of!(Regs, xmm) == 0x000);
    assert!(offset_of!(Regs, rsp) == 0x100);
    assert!(offset_of!(Regs, r15) == 0x108);
    assert!(offset_of!(Regs, rax) == 0x178);
    assert!(offset_of!(Regs, flags) == 0x180);
    assert!(offset_of!(Regs, ret) == 0x188);
};

static APPLIED_TRAMPOLINES: OnceLock<Mutex<HashMap<usize, usize>>> = OnceLock::new();
static RUNTIME_HOOKS: OnceLock<RuntimeHooks> = OnceLock::new();

fn applied_trampolines() -> &'static Mutex<HashMap<usize, usize>> {
    APPLIED_TRAMPOLINES.get_or_init(|| Mutex::new(HashMap::new()))
}

fn runtime_hooks() -> &'static RuntimeHooks {
    RUNTIME_HOOKS.get_or_init(RuntimeHooks::new)
}

/// Returns the callable original-prologue trampoline address for `addr`, if either a staged
/// entry hook (post-[`Changes::apply`]) or an active runtime detour is installed there.
pub(crate) fn trampoline_for(addr: usize) -> Option<usize> {
    if let Some(trampoline) = runtime_hooks().trampoline(addr) {
        return Some(trampoline);
    }
    applied_trampolines()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&addr)
        .copied()
}

/// Allocates a read-execute Win64 stub within ±2 GiB of `[base, base + size)`.
pub(crate) fn alloc_near_stub(base: usize, size: usize, code: &[u8]) -> Option<usize> {
    if code.is_empty() {
        return None;
    }
    let end = base.checked_add(size)?;
    near::place_near_reaching("native mod stub", base..end, code)
}

struct HookEntry {
    before: Option<HookCallback>,
    after: Option<HookCallback>,
    user: usize,
    gate: *const u64,
    skippable: bool,
    owner: String,
}

impl HookEntry {
    fn is_enabled(&self) -> bool {
        self.gate.is_null() || {
            // SAFETY: non-null gates are validated aligned and live for the process.
            unsafe { (*self.gate.cast::<AtomicU64>()).load(Ordering::Acquire) != 0 }
        }
    }
}

#[derive(PartialEq, Eq)]
enum SiteKind {
    Entry { prologue: Prologue },
    Call { target: usize },
}

enum EditKind {
    Patch {
        owner: String,
        replacement: Vec<u8>,
    },
    Hook {
        kind: SiteKind,
        hooks: Vec<HookEntry>,
    },
}

struct Edit {
    at: Range<usize>,
    expected: Vec<u8>,
    kind: EditKind,
}

impl Edit {
    fn conflicting_owner(&self, requester: &str) -> &str {
        match &self.kind {
            EditKind::Patch { owner, .. } => owner.as_str(),
            EditKind::Hook { hooks, .. } => hooks
                .iter()
                .find(|h| !h.owner.is_empty() && h.owner != requester)
                .or_else(|| hooks.first())
                .map_or("", |h| h.owner.as_str()),
        }
    }
}

/// Pre-boot batch of staged patches and entry/call hooks with per-mod ownership, rollback,
/// and cross-mod collision recording.
pub(crate) struct Changes {
    image: Range<usize>,
    current_mod: String,
    edits: Vec<Edit>,
    collisions: Vec<HookCollision>,
}

impl Changes {
    pub(crate) fn new(base: usize, size: u32) -> Self {
        Self {
            image: base..base + size as usize,
            current_mod: String::new(),
            edits: Vec::new(),
            collisions: Vec::new(),
        }
    }

    /// Sets the active mod identifier that will own subsequent staged patches and hooks.
    pub(crate) fn begin_mod(&mut self, mod_id: &str) {
        self.current_mod.clear();
        self.current_mod.push_str(mod_id);
    }

    /// Returns whether `mod_id` is the mod currently executing `pengvin_mod_entry`.
    pub(crate) fn is_current_mod(&self, mod_id: &str) -> bool {
        !mod_id.is_empty() && self.current_mod == mod_id
    }

    /// Removes every staged patch, hook entry, and recorded collision belonging to `mod_id`,
    /// preserving earlier mods' edits (including hooks chained at shared sites).
    pub(crate) fn rollback_mod(&mut self, mod_id: &str) {
        self.edits.retain_mut(|edit| match &mut edit.kind {
            EditKind::Patch { owner, .. } => owner != mod_id,
            EditKind::Hook { hooks, .. } => {
                hooks.retain(|h| h.owner != mod_id);
                !hooks.is_empty()
            }
        });
        self.collisions
            .retain(|c| c.requester != mod_id && c.owner != mod_id);
    }

    /// Returns all cross-mod hook/patch collisions recorded during staging.
    pub(crate) fn collisions(&self) -> &[HookCollision] {
        &self.collisions
    }

    /// Stages a raw byte patch at `addr` verifying that the idle title image currently holds `expected`.
    pub(crate) fn stage_patch(&mut self, addr: usize, expected: &[u8], new: &[u8]) -> bool {
        if expected.is_empty() || expected.len() != new.len() {
            return false;
        }
        let Some(end) = addr.checked_add(expected.len()) else {
            return false;
        };
        if addr < self.image.start || end > self.image.end {
            return false;
        }
        if let Some(existing) = self
            .edits
            .iter()
            .find(|e| addr < e.at.end && e.at.start < end)
        {
            let owner = existing.conflicting_owner(&self.current_mod).to_owned();
            self.record_collision(addr, &owner, "patch");
            return false;
        }
        if !matches_title(addr, expected) {
            return false;
        }
        self.edits.push(Edit {
            at: addr..end,
            expected: expected.to_vec(),
            kind: EditKind::Patch {
                owner: self.current_mod.clone(),
                replacement: new.to_vec(),
            },
        });
        true
    }

    /// Stages a pre-boot entry hook at `addr` with a relocatable `expected` prologue.
    pub(crate) fn stage_entry(
        &mut self,
        addr: usize,
        expected: &[u8],
        before: Option<HookCallback>,
        after: Option<HookCallback>,
        user: usize,
        gate: *const u64,
    ) -> bool {
        if !(5..=MAX_ENTRY_PROLOGUE).contains(&expected.len()) {
            return false;
        }
        let Some(prologue) = Prologue::decode(addr, expected) else {
            return false;
        };
        let entry = HookEntry {
            before,
            after,
            user,
            gate,
            skippable: false,
            owner: self.current_mod.clone(),
        };
        self.stage_hook(addr, expected, SiteKind::Entry { prologue }, entry)
    }

    /// Stages a pre-boot direct-call hook at `site` targeting `target`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn stage_call(
        &mut self,
        site: usize,
        target: usize,
        before: Option<HookCallback>,
        after: Option<HookCallback>,
        user: usize,
        gate: *const u64,
        skippable: bool,
    ) -> bool {
        if target == 0 || !self.image.contains(&site) || !self.image.contains(&target) {
            return false;
        }
        let Some(mut call_bytes) = near::jump(site, target) else {
            return false;
        };
        call_bytes[0] = 0xE8;
        let entry = HookEntry {
            before,
            after,
            user,
            gate,
            skippable,
            owner: self.current_mod.clone(),
        };
        self.stage_hook(site, &call_bytes, SiteKind::Call { target }, entry)
    }

    fn stage_hook(
        &mut self,
        address: usize,
        expected: &[u8],
        site_kind: SiteKind,
        entry: HookEntry,
    ) -> bool {
        if entry.before.is_none() && entry.after.is_none() {
            return false;
        }
        if entry.skippable && entry.before.is_none() {
            return false;
        }
        if !entry.gate.is_null() && !(entry.gate as usize).is_multiple_of(align_of::<AtomicU64>()) {
            return false;
        }

        let Some(end) = address.checked_add(expected.len()) else {
            return false;
        };
        if address < self.image.start || end > self.image.end {
            return false;
        }
        let range = address..end;
        if let Some(pos) = self.edits.iter().position(|e| e.at == range) {
            let can_chain = match &self.edits[pos].kind {
                EditKind::Hook { kind, .. } => {
                    *kind == site_kind && self.edits[pos].expected == expected
                }
                EditKind::Patch { .. } => false,
            };
            if can_chain {
                if let EditKind::Hook { hooks, .. } = &mut self.edits[pos].kind {
                    hooks.push(entry);
                }
                return true;
            }
            let owner = self.edits[pos]
                .conflicting_owner(&self.current_mod)
                .to_owned();
            self.record_collision(address, &owner, "hook");
            return false;
        }
        if let Some(existing) = self
            .edits
            .iter()
            .find(|e| address < e.at.end && e.at.start < end)
        {
            let owner = existing.conflicting_owner(&self.current_mod).to_owned();
            self.record_collision(address, &owner, "hook");
            return false;
        }
        if !matches_title(address, expected) {
            return false;
        }
        self.edits.push(Edit {
            at: range,
            expected: expected.to_vec(),
            kind: EditKind::Hook {
                kind: site_kind,
                hooks: vec![entry],
            },
        });
        true
    }

    fn record_collision(&mut self, address: usize, owner: &str, kind: &'static str) {
        if owner.is_empty() || self.current_mod.is_empty() || owner == self.current_mod {
            return;
        }
        let collision = HookCollision {
            address,
            owner: owner.to_owned(),
            requester: self.current_mod.clone(),
            kind,
        };
        tracing::warn!(
            address = format_args!("{address:#x}"),
            owner = %collision.owner,
            requester = %collision.requester,
            kind,
            "mods: staged hook/patch collision rejected"
        );
        if !self.collisions.contains(&collision) {
            self.collisions.push(collision);
        }
    }

    /// # Safety
    /// The title image is still idle. Stop the launch if even one write fails.
    pub(crate) unsafe fn apply(self) -> Result<()> {
        let mut prepared = Vec::with_capacity(self.edits.len());
        let mut allocated_sites = Vec::new();
        let mut trampolines_to_publish = Vec::new();
        for edit in self.edits {
            let replacement = match edit.kind {
                EditKind::Patch { replacement, .. } => replacement,
                EditKind::Hook { kind, hooks } => {
                    let Some((bytes, site, trampoline)) =
                        build_site(&edit.at, &edit.expected, kind, hooks)
                    else {
                        for ptr in allocated_sites {
                            // SAFETY: no patch was applied yet, so nothing can reach these sites.
                            unsafe { drop(Box::from_raw(ptr)) };
                        }
                        return Err(anyhow!(
                            "could not emit near hook stub for {:#x}",
                            edit.at.start
                        ));
                    };
                    allocated_sites.push(site);
                    if let Some(trampoline_addr) = trampoline {
                        trampolines_to_publish.push((edit.at.start, trampoline_addr));
                    }
                    bytes
                }
            };
            prepared.push((edit.at.start, edit.expected, replacement));
        }
        if !trampolines_to_publish.is_empty() {
            let mut registry = applied_trampolines()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            for (target, trampoline_addr) in trampolines_to_publish {
                registry.insert(target, trampoline_addr);
            }
        }
        for (at, expected, replacement) in prepared {
            // SAFETY: staging checked this range and prepared valid replacement code.
            unsafe { pengvin_loader::detour::patch(at, &expected, &replacement) }?;
        }
        Ok(())
    }
}

fn matches_title(address: usize, expected: &[u8]) -> bool {
    let mut found = vec![0; expected.len()];
    pengvin_loader::title_read::read(address as u64, &mut found) && found == expected
}

struct Site {
    hooks: Vec<HookEntry>,
    after_stub: AtomicUsize,
}

#[derive(Clone, Copy)]
struct ReturnFrame {
    ret: u64,
    after_mask: u64,
}

thread_local! {
    static SHADOW_RET: RefCell<Vec<ReturnFrame>> = const { RefCell::new(Vec::new()) };
}

unsafe extern "win64" fn dispatch_before(site: *const Site, regs: *mut Regs) -> u64 {
    // SAFETY: `site` is a pinned `Site` allocated by `build_site`; `regs` points to the
    // current thread's `0x190`-byte `Regs` frame on the title stack.
    let site = unsafe { &*site };
    let mut after_mask = 0u64;
    let mut any_extra_after = false;
    for (idx, hook) in site.hooks.iter().enumerate() {
        if !hook.is_enabled() {
            continue;
        }
        if let Some(before) = hook.before {
            // SAFETY: System V ABI bridge from Win64 stub into `HookCallback(user, regs)`.
            unsafe { before(hook.user, regs) };
            if hook.skippable && unsafe { (*regs).rax } != 0 {
                return 1;
            }
        }
        if hook.after.is_some() && hook.is_enabled() {
            if idx < 64 {
                after_mask |= 1u64 << idx;
            } else {
                any_extra_after = true;
            }
        }
    }
    if after_mask != 0 || any_extra_after {
        let after_stub = site.after_stub.load(Ordering::Acquire);
        debug_assert_ne!(after_stub, 0);
        // SAFETY: `regs` is valid and unaliased on this thread's stack.
        let orig_ret = unsafe { (*regs).ret };
        if SHADOW_RET
            .try_with(|stack| {
                stack.borrow_mut().push(ReturnFrame {
                    ret: orig_ret,
                    after_mask,
                });
            })
            .is_ok()
        {
            // SAFETY: replacing `[entry_rsp]` in-place preserves `RSP` and all stack arguments.
            unsafe { (*regs).ret = after_stub as u64 };
        }
    }
    0
}

unsafe extern "win64" fn dispatch_after(site: *const Site, regs: *mut Regs) {
    // SAFETY: `site` is a pinned `Site`; `regs` is this thread's saved `Regs` frame.
    let site = unsafe { &*site };
    let frame = SHADOW_RET
        .with(|stack| stack.borrow_mut().pop())
        .expect("hook shadow return stack underflow");
    // SAFETY: expose the real return address to `after` callbacks and allow overrides.
    unsafe { (*regs).ret = frame.ret };
    for (idx, hook) in site.hooks.iter().enumerate().rev() {
        let Some(after) = hook.after else {
            continue;
        };
        let active = if idx < 64 {
            (frame.after_mask & (1u64 << idx)) != 0
        } else {
            hook.is_enabled()
        };
        if active {
            // SAFETY: System V ABI bridge from Win64 stub into `HookCallback(user, regs)`.
            unsafe { after(hook.user, regs) };
        }
    }
}

fn build_site(
    at: &Range<usize>,
    expected: &[u8],
    kind: SiteKind,
    hooks: Vec<HookEntry>,
) -> Option<(Vec<u8>, *mut Site, Option<usize>)> {
    let (prologue, resume, opcode, reach) = match &kind {
        SiteKind::Entry { prologue } => (Some(prologue), at.end, 0xE9, prologue.reach.clone()),
        SiteKind::Call { target } => (None, *target, 0xE8, at.clone()),
    };

    let site = Box::into_raw(Box::new(Site {
        hooks,
        after_stub: AtomicUsize::new(0),
    }));
    let trampoline = Cell::new(0usize);
    let jump = near::emit_near_stub_reaching("native mod", at.start, reach, |stub_base| {
        let (code, trampoline_addr) = emit_thunk(stub_base, site, prologue, resume)?;
        trampoline.set(trampoline_addr);
        Some(code)
    });
    let Some(jump) = jump else {
        // SAFETY: stub emission failed and unmapped its page; nothing holds `site`.
        unsafe { drop(Box::from_raw(site)) };
        return None;
    };
    let mut patch = jump.to_vec();
    patch[0] = opcode;
    patch.resize(expected.len(), 0x90);
    let trampoline_opt = prologue.map(|_| trampoline.get()).filter(|&a| a != 0);
    Some((patch, site, trampoline_opt))
}

const PUSH_GPRS: &[u8] = &[
    0x9C, // pushfq          -> 0x180 (flags)
    0x50, // push rax        -> 0x178 (rax)
    0x51, // push rcx        -> 0x170 (rcx)
    0x52, // push rdx        -> 0x168 (rdx)
    0x41, 0x50, // push r8   -> 0x160 (r8)
    0x41, 0x51, // push r9   -> 0x158 (r9)
    0x41, 0x52, // push r10  -> 0x150 (r10)
    0x41, 0x53, // push r11  -> 0x148 (r11)
    0x53, // push rbx        -> 0x140 (rbx)
    0x56, // push rsi        -> 0x138 (rsi)
    0x57, // push rdi        -> 0x130 (rdi)
    0x55, // push rbp        -> 0x128 (rbp)
    0x41, 0x54, // push r12  -> 0x120 (r12)
    0x41, 0x55, // push r13  -> 0x118 (r13)
    0x41, 0x56, // push r14  -> 0x110 (r14)
    0x41, 0x57, // push r15  -> 0x108 (r15)
];

const POP_GPRS: &[u8] = &[
    0x41, 0x5F, // pop r15   <- 0x108
    0x41, 0x5E, // pop r14   <- 0x110
    0x41, 0x5D, // pop r13   <- 0x118
    0x41, 0x5C, // pop r12   <- 0x120
    0x5D, // pop rbp         <- 0x128
    0x5F, // pop rdi         <- 0x130
    0x5E, // pop rsi         <- 0x138
    0x5B, // pop rbx         <- 0x140
    0x41, 0x5B, // pop r11   <- 0x148
    0x41, 0x5A, // pop r10   <- 0x150
    0x41, 0x59, // pop r9    <- 0x158
    0x41, 0x58, // pop r8    <- 0x160
    0x5A, // pop rdx         <- 0x168
    0x59, // pop rcx         <- 0x170
    0x58, // pop rax         <- 0x178
    0x9D, // popfq           <- 0x180
];

fn emit_xmm_op(c: &mut Vec<u8>, opcode_second: u8) {
    for x in 0..16u8 {
        if x >= 8 {
            c.push(0x44); // REX.R
        }
        c.extend([0x0F, opcode_second]);
        let reg_bits = (x & 7) << 3;
        let disp = (x as u32) * 0x10;
        if disp < 0x80 {
            c.extend([0x44 | reg_bits, 0x24, disp as u8]);
        } else {
            c.extend([0x84 | reg_bits, 0x24]);
            c.extend(disp.to_le_bytes());
        }
    }
}

fn emit_save_regs(c: &mut Vec<u8>) {
    c.extend_from_slice(PUSH_GPRS);
    c.extend([0x48, 0x8D, 0x84, 0x24, 0x80, 0, 0, 0]); // lea rax, [rsp + 0x80]
    c.push(0x50); // push rax -> 0x100 (rsp)
    c.extend([0x48, 0x81, 0xEC, 0x00, 0x01, 0, 0]); // sub rsp, 0x100
    emit_xmm_op(c, 0x11); // movups [rsp + 0x10*N], xmmN
}

fn emit_restore_regs(c: &mut Vec<u8>) {
    emit_xmm_op(c, 0x10); // movups xmmN, [rsp + 0x10*N]
    c.extend([0x48, 0x81, 0xC4, 0x08, 0x01, 0, 0]); // add rsp, 0x108 (skips xmm + rsp)
    c.extend_from_slice(POP_GPRS);
}

fn emit_dispatch_call(c: &mut Vec<u8>, site_ptr: usize, helper: usize) {
    c.extend([0x48, 0x89, 0xE5]); // mov rbp, rsp
    c.extend([0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
    c.extend([0x48, 0x83, 0xEC, 0x20]); // sub rsp, 0x20 (Win64 shadow space)
    c.extend([0x48, 0xB9]);
    c.extend((site_ptr as u64).to_le_bytes()); // movabs rcx, site_ptr
    c.extend([0x48, 0x89, 0xEA]); // mov rdx, rbp (regs: *mut Regs)
    c.extend([0x48, 0xB8]);
    c.extend((helper as u64).to_le_bytes()); // movabs rax, helper
    c.extend([0xFF, 0xD0]); // call rax
    c.extend([0x48, 0x89, 0xEC]); // mov rsp, rbp
}

fn emit_thunk(
    stub_base: usize,
    site: *mut Site,
    prologue: Option<&Prologue>,
    resume: usize,
) -> Option<(Vec<u8>, usize)> {
    // SAFETY: `site` was just allocated by `build_site` and is only read/updated via shared access.
    let site_ref = unsafe { &*site };
    let hooks = &site_ref.hooks;
    let any_skippable = hooks.iter().any(|h| h.skippable);
    let any_after = hooks.iter().any(|h| h.after.is_some());
    let all_gated =
        !hooks.is_empty() && hooks.len() <= 16 && hooks.iter().all(|h| !h.gate.is_null());

    let mut c = Vec::with_capacity(1024);
    let mut active_jumps = Vec::new();
    let mut bypass_jump = None;

    if all_gated {
        c.extend([0x50, 0x9C]); // push rax; pushfq
        for hook in hooks {
            c.extend([0x48, 0xB8]);
            c.extend((hook.gate as u64).to_le_bytes()); // movabs rax, gate
            c.extend([0x48, 0x83, 0x38, 0x00]); // cmp qword ptr [rax], 0
            c.extend([0x0F, 0x85, 0, 0, 0, 0]); // jne .Lactive
            active_jumps.push(c.len());
        }
        c.extend([0x9D, 0x58]); // popfq; pop rax
        c.extend([0xE9, 0, 0, 0, 0]); // jmp .Ltail
        bypass_jump = Some(c.len());

        let active_pos = c.len();
        for jne_end in active_jumps {
            let rel = i32::try_from(active_pos - jne_end).ok()?;
            c[jne_end - 4..jne_end].copy_from_slice(&rel.to_le_bytes());
        }
        c.extend([0x9D, 0x58]); // popfq; pop rax
    }

    emit_save_regs(&mut c);
    emit_dispatch_call(&mut c, site as usize, dispatch_before as *const () as usize);

    let mut skip_jump = None;
    if any_skippable {
        c.extend([0x48, 0x85, 0xC0]); // test rax, rax
        c.extend([0x0F, 0x85, 0, 0, 0, 0]); // jnz .Lskip_restore
        skip_jump = Some(c.len());
    }

    emit_restore_regs(&mut c);

    let tail_pos = c.len();
    if let Some(jmp_end) = bypass_jump {
        let rel = i32::try_from(tail_pos - jmp_end).ok()?;
        c[jmp_end - 4..jmp_end].copy_from_slice(&rel.to_le_bytes());
    }

    let trampoline_addr = stub_base.checked_add(c.len())?;
    if let Some(plan) = prologue {
        plan.emit(stub_base, &mut c)?;
    }
    c.extend(near::absolute_jump(resume));

    if let Some(jnz_end) = skip_jump {
        let skip_pos = c.len();
        let rel = i32::try_from(skip_pos - jnz_end).ok()?;
        c[jnz_end - 4..jnz_end].copy_from_slice(&rel.to_le_bytes());
        emit_restore_regs(&mut c);
        c.push(0xC3); // ret
    }

    if any_after {
        let after_pos = c.len();
        let after_addr = stub_base.checked_add(after_pos)?;
        site_ref.after_stub.store(after_addr, Ordering::Release);
        c.extend([0x6A, 0x00]); // push 0 (return slot at [entry_rsp])
        emit_save_regs(&mut c);
        emit_dispatch_call(&mut c, site as usize, dispatch_after as *const () as usize);
        emit_restore_regs(&mut c);
        c.push(0xC3); // ret
    }

    Some((c, trampoline_addr))
}

// ---------------------------------------------------------------------------
// Runtime dynamic detours
// ---------------------------------------------------------------------------

/// The owner of PengVIn's own links: no mod id holds a `/`, so no mod can remove or turn them off.
pub(crate) const BUILTIN_OWNER: &str = "PengVIn/built-in";

/// Error returned when [`install_runtime_detour`] rejects a detour request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RuntimeDetourError {
    Collision(HookCollision),
    Invalid(&'static str),
    /// `expected` is not what the function starts with.
    BytesDiffer,
    /// The first instructions cannot be moved.
    Unsupported,
    /// No memory within reach of the target.
    NoMemory,
    /// The function's bytes could not be written now.
    Busy,
    /// Another hook of this mod covers the bytes.
    Taken,
    /// No such link or detour of this mod.
    NotFound,
}

impl RuntimeDetourError {
    /// The `PENGVIN_HOOK_*` answer for this refusal.
    pub(crate) fn status(&self) -> u32 {
        use pengvin_mod::detours as hook;
        match self {
            Self::Invalid(_) => hook::HOOK_INVALID,
            Self::BytesDiffer => hook::HOOK_BYTES_DIFFER,
            Self::Unsupported => hook::HOOK_UNSUPPORTED,
            Self::NoMemory => hook::HOOK_NO_MEMORY,
            Self::Busy => hook::HOOK_BUSY,
            Self::Collision(_) | Self::Taken => hook::HOOK_TAKEN,
            Self::NotFound => hook::HOOK_NOT_FOUND,
        }
    }
}

impl fmt::Display for RuntimeDetourError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Collision(col) => write!(
                f,
                "runtime detour collision at {:#x}: owned by '{}', requested by '{}'",
                col.address, col.owner, col.requester
            ),
            Self::Invalid(msg) => f.write_str(msg),
            Self::BytesDiffer => f.write_str("target bytes do not match expected prologue"),
            Self::Unsupported => f.write_str("prologue cannot be relocated"),
            Self::NoMemory => f.write_str("no memory within reach of the target"),
            Self::Busy => f.write_str("failed to patch target code"),
            Self::Taken => f.write_str("target overlaps another hook of this mod"),
            Self::NotFound => f.write_str("no such detour of this mod"),
        }
    }
}

impl std::error::Error for RuntimeDetourError {}

/// A detour that holds a function alone (`install_detour`).
#[derive(Clone, Debug, PartialEq, Eq)]
struct RuntimeDetour {
    owner: String,
    target: usize,
    trampoline: usize,
    original_bytes: Vec<u8>,
    /// The jump written over `original_bytes`.
    patch_bytes: Vec<u8>,
    /// Off: the function's own bytes are back until it is turned on again.
    enabled: bool,
}

/// A function that chained detours share. Its jump lands on a head that jumps through
/// `head_slot` to the newest link's entry, or to `trampoline` (the moved first instructions)
/// when no link is left. Every change is one aligned store into a slot of a writable data page.
#[derive(Debug)]
struct Chain {
    target: usize,
    original_bytes: Vec<u8>,
    patch_bytes: Vec<u8>,
    trampoline: usize,
    head_slot: usize,
    /// Newest first.
    links: Vec<Link>,
    /// Unlinked links: their originals still lead down the chain.
    retired: Vec<Link>,
}

/// One detour in a [`Chain`]. Its block is never freed.
#[derive(Debug)]
struct Link {
    handle: u64,
    owner: String,
    /// `jmp [detour_slot]`: where the link before it (or the head) jumps.
    entry: usize,
    /// `jmp [next_slot]`: the original this link's detour calls.
    original: usize,
    detour: usize,
    detour_slot: usize,
    next_slot: usize,
}

enum Entry {
    Exclusive(RuntimeDetour),
    Chain(Chain),
}

impl Entry {
    fn bytes(&self) -> Range<usize> {
        let (target, len) = match self {
            Entry::Exclusive(d) => (d.target, d.original_bytes.len()),
            Entry::Chain(c) => (c.target, c.original_bytes.len()),
        };
        target..target.saturating_add(len)
    }

    /// The mod a request from `mod_id` collides with; `mod_id` itself when it holds a link.
    fn owner_for<'a>(&'a self, mod_id: &'a str) -> &'a str {
        match self {
            Entry::Exclusive(d) => &d.owner,
            Entry::Chain(c) if c.links.iter().any(|l| l.owner == mod_id) => mod_id,
            Entry::Chain(c) => c.links.last().map_or("", |l| l.owner.as_str()),
        }
    }
}

impl Chain {
    /// Whether `expected` is what the function starts with: the saved bytes, then its own.
    fn starts_with(&self, expected: &[u8]) -> bool {
        let saved = self.original_bytes.len().min(expected.len());
        expected[..saved] == self.original_bytes[..saved]
            && (expected.len() == saved || matches_title(self.target + saved, &expected[saved..]))
    }
}

/// A slot of a chain block's data page, which the block's jumps read.
fn slot(at: usize) -> &'static AtomicUsize {
    // SAFETY: chain data pages are never freed and stay writable; their slots are 8-aligned.
    unsafe { AtomicUsize::from_ptr(at as *mut usize) }
}

/// `jmp [rip + disp32]` at `at`, through the slot at `slot`.
fn jump_through(at: usize, slot: usize) -> Option<[u8; 6]> {
    let rel = i32::try_from(slot as i64 - (at as i64 + 6)).ok()?;
    let [a, b, c, d] = rel.to_le_bytes();
    Some([0xFF, 0x25, a, b, c, d])
}

/// Whether code can run at `at`, as the table or else the kernel has it.
fn executable(at: usize) -> bool {
    use pengvin_linux::mem::{Access, State};
    let runs = |access| matches!(access, Access::ReadExecute | Access::ReadWriteExecute);
    match pengvin_linux::mem::query(at) {
        Some(info) => info.state == State::Committed && runs(info.access),
        None => pengvin_linux::mem::kernel_access(at).is_some_and(runs),
    }
}

/// Thread-safe registry of dynamically installed runtime function detours with per-mod
/// ownership and cross-mod collision tracking.
pub(crate) struct RuntimeHooks {
    active: Mutex<HashMap<usize, Entry>>,
    collisions: Mutex<Vec<HookCollision>>,
    next_handle: AtomicU64,
}

impl RuntimeHooks {
    pub(crate) fn new() -> Self {
        Self {
            active: Mutex::new(HashMap::new()),
            collisions: Mutex::new(Vec::new()),
            next_handle: AtomicU64::new(1),
        }
    }

    fn check_overlap(
        &self,
        active: &HashMap<usize, Entry>,
        mod_id: &str,
        target: usize,
        end: usize,
    ) -> std::result::Result<(), RuntimeDetourError> {
        let Some(existing) = active.values().find(|existing| {
            let bytes = existing.bytes();
            target < bytes.end && bytes.start < end
        }) else {
            return Ok(());
        };
        let owner = existing.owner_for(mod_id);
        if !owner.is_empty() && !mod_id.is_empty() && owner != mod_id {
            let collision = HookCollision {
                address: target,
                owner: owner.to_owned(),
                requester: mod_id.to_owned(),
                kind: "detour",
            };
            tracing::warn!(
                address = format_args!("{target:#x}"),
                owner = %collision.owner,
                requester = %collision.requester,
                "mods: runtime detour collision rejected"
            );
            let mut log = self.collisions.lock().unwrap_or_else(|e| e.into_inner());
            if !log.contains(&collision) {
                log.push(collision.clone());
            }
            return Err(RuntimeDetourError::Collision(collision));
        }
        Err(RuntimeDetourError::Invalid(
            "target overlaps an active runtime detour",
        ))
    }

    /// `original`, if given, holds the trampoline before the jump at `target` goes live, so that
    /// a thread entering `detour` at once can call it. It is `0` again if the jump is not placed.
    pub(crate) fn install(
        &self,
        mod_id: &str,
        target: usize,
        expected: Option<&[u8]>,
        detour: usize,
        original: Option<&AtomicUsize>,
    ) -> std::result::Result<usize, RuntimeDetourError> {
        if target < MIN_VALID_ADDR || detour < MIN_VALID_ADDR {
            return Err(RuntimeDetourError::Invalid(
                "invalid target or detour address",
            ));
        }
        let expected = expected.filter(|slice| !slice.is_empty());
        if let Some(exp) = expected
            && !(5..=MAX_ENTRY_PROLOGUE).contains(&exp.len())
        {
            return Err(RuntimeDetourError::Invalid("invalid prologue length"));
        }

        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());

        // Check for an existing detour before comparing expected bytes, because an active
        // detour has already overwritten the leading bytes at `target`.
        let probe_len = expected.map_or(5, <[u8]>::len);
        let probe_end = target
            .checked_add(probe_len)
            .ok_or(RuntimeDetourError::Invalid("target range overflow"))?;
        self.check_overlap(&active, mod_id, target, probe_end)?;

        let (original_bytes, prologue) = match expected {
            Some(exp) => {
                if !matches_title(target, exp) {
                    return Err(RuntimeDetourError::Invalid(
                        "target bytes do not match expected prologue",
                    ));
                }
                (exp.to_vec(), Prologue::decode(target,exp).ok_or(RuntimeDetourError::Invalid("prologue cannot be relocated"))?)
            }
            None => Prologue::read(target).map_err(RuntimeDetourError::Invalid)?,
        };

        let len = original_bytes.len();
        let end = target
            .checked_add(len)
            .ok_or(RuntimeDetourError::Invalid("target range overflow"))?;
        self.check_overlap(&active, mod_id, target, end)?;

        let reach = prologue.reach.clone();
        let trampoline = Cell::new(0usize);
        let jump = near::emit_near_stub_reaching("runtime detour", target, reach, |stub_base| {
            let mut c = Vec::with_capacity(128);
            // Relay at stub_base + 0: jmp [rip+0]; dq detour (14 bytes)
            c.extend_from_slice(&near::absolute_jump(detour));
            let tramp_addr = stub_base.checked_add(c.len())?;
            prologue.emit(stub_base, &mut c)?;
            c.extend_from_slice(&near::absolute_jump(end));
            trampoline.set(tramp_addr);
            Some(c)
        })
        .ok_or(RuntimeDetourError::Invalid(
            "could not allocate near runtime detour stub",
        ))?;

        let mut patch_bytes = jump.to_vec();
        patch_bytes.resize(len, 0x90);
        let tramp_addr = trampoline.get();
        if let Some(original) = original {
            original.store(tramp_addr, Ordering::SeqCst);
        }
        // SAFETY: `target..end` is verified readable code; `patch_code_atomic` temporarily opens
        // RWX, writes the leading jump atomically, flushes ordering, and restores RX.
        if unsafe { patch_code_atomic(target, &patch_bytes) }.is_err() {
            if let Some(original) = original {
                original.store(0, Ordering::SeqCst);
            }
            return Err(RuntimeDetourError::Invalid("failed to patch target code"));
        }

        active.insert(
            target,
            Entry::Exclusive(RuntimeDetour {
                owner: mod_id.to_owned(),
                target,
                trampoline: tramp_addr,
                original_bytes,
                patch_bytes,
                enabled: true,
            }),
        );
        Ok(tramp_addr)
    }

    pub(crate) fn remove(&self, mod_id: &str, target: usize) -> bool {
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        let Some(Entry::Exclusive(existing)) = active.get(&target) else {
            return false;
        };
        if existing.owner != mod_id {
            return false;
        }
        let Some(record) = active.remove(&target) else {
            return false;
        };
        let Entry::Exclusive(detour) = &record else {
            unreachable!("checked above");
        };
        // SAFETY: restoring the exact bytes originally displaced at `target`.
        if unsafe { patch_code_atomic(target, &detour.original_bytes) }.is_err() {
            active.insert(target, record);
            return false;
        }
        true
    }

    /// Unlinks every link of `mod_id` and removes its `install_detour` detours.
    pub(crate) fn remove_all_for_mod(&self, mod_id: &str) -> usize {
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        let targets: Vec<usize> = active
            .values()
            .filter_map(|e| match e {
                Entry::Exclusive(d) if d.owner == mod_id => Some(d.target),
                _ => None,
            })
            .collect();
        let mut removed = 0;
        for target in targets {
            if let Some(record) = active.remove(&target) {
                let Entry::Exclusive(detour) = &record else {
                    unreachable!("collected above");
                };
                // SAFETY: restoring the exact bytes originally displaced at `target`.
                if unsafe { patch_code_atomic(target, &detour.original_bytes) }.is_ok() {
                    removed += 1;
                } else {
                    active.insert(target, record);
                }
            }
        }
        while let Some((target, at)) = Self::find_link(&active, |l| l.owner == mod_id) {
            Self::unlink(&mut active, target, at);
            removed += 1;
        }
        removed
    }

    pub(crate) fn trampoline(&self, target: usize) -> Option<usize> {
        self.active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&target)
            .map(|e| match e {
                Entry::Exclusive(d) => d.trampoline,
                Entry::Chain(c) => c.trampoline,
            })
    }

    /// Turns `mod_id`'s `install_detour` detour on `target` off (the function's own bytes come
    /// back) or on (its jump is written again).
    pub(crate) fn set_target_enabled(
        &self,
        mod_id: &str,
        target: usize,
        enabled: bool,
    ) -> std::result::Result<(), RuntimeDetourError> {
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        let Some(Entry::Exclusive(detour)) = active.get_mut(&target) else {
            return Err(RuntimeDetourError::NotFound);
        };
        if detour.owner != mod_id {
            return Err(RuntimeDetourError::NotFound);
        }
        if detour.enabled == enabled {
            return Ok(());
        }
        let bytes = if enabled { &detour.patch_bytes } else { &detour.original_bytes };
        // SAFETY: `target` holds either of the two byte runs this record wrote or saved there.
        unsafe { patch_code_atomic(target, bytes) }.map_err(|error| {
            tracing::warn!(%error, target = format_args!("{target:#x}"), "mods: a detour could not be turned on or off");
            RuntimeDetourError::Busy
        })?;
        detour.enabled = enabled;
        Ok(())
    }

    /// Links `detour` in front of the detours chained on `target`, chaining it first if no one
    /// has. Answers the link's handle and its original, which `original` holds before the link
    /// goes live.
    pub(crate) fn install_chained(
        &self,
        mod_id: &str,
        target: usize,
        expected: Option<&[u8]>,
        detour: usize,
        original: Option<&AtomicUsize>,
    ) -> std::result::Result<(u64, usize), RuntimeDetourError> {
        use RuntimeDetourError as E;
        if target < MIN_VALID_ADDR
            || detour < MIN_VALID_ADDR
            || !executable(target)
            || !executable(detour)
        {
            return Err(E::Invalid("target or detour is not code"));
        }
        let expected = expected.filter(|slice| !slice.is_empty());
        if let Some(exp) = expected
            && !(5..=MAX_ENTRY_PROLOGUE).contains(&exp.len())
        {
            return Err(E::Invalid("invalid prologue length"));
        }

        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());

        if let Some(Entry::Chain(chain)) = active.get_mut(&target) {
            // The jump covers the function's first bytes: compare against the saved ones.
            if let Some(exp) = expected
                && !chain.starts_with(exp)
            {
                return Err(E::BytesDiffer);
            }
            let next = slot(chain.head_slot).load(Ordering::Acquire);
            let link = self.link(mod_id, target, detour, next)?;
            if let Some(original) = original {
                original.store(link.original, Ordering::SeqCst);
            }
            slot(chain.head_slot).store(link.entry, Ordering::Release);
            let made = (link.handle, link.original);
            chain.links.insert(0, link);
            return Ok(made);
        }

        let taken = |error| match error {
            E::Invalid(_) => E::Taken,
            other => other,
        };
        let probe_len = expected.map_or(5, <[u8]>::len);
        let probe_end = target
            .checked_add(probe_len)
            .ok_or(E::Invalid("target range overflow"))?;
        self.check_overlap(&active, mod_id, target, probe_end)
            .map_err(taken)?;

        let (original_bytes, prologue) = match expected {
            Some(exp) => {
                if !matches_title(target, exp) {
                    return Err(E::BytesDiffer);
                }
                (exp.to_vec(), Prologue::decode(target, exp).ok_or(E::Unsupported)?)
            }
            None => Prologue::read(target).map_err(|_why| E::Unsupported)?,
        };
        // A thread inside a moved call's callee would return into the jump.
        if prologue.calls() {
            return Err(E::Unsupported);
        }
        let len = original_bytes.len();
        let end = target
            .checked_add(len)
            .ok_or(E::Invalid("target range overflow"))?;
        self.check_overlap(&active, mod_id, target, end)
            .map_err(taken)?;

        // Head: `jmp [head_slot]`, then the moved first instructions and a jump back.
        let mut trampoline = 0;
        let (head, head_slot) =
            near::emit_near_with_data("detour chain", target, prologue.reach.clone(), |code, data| {
                let mut c = jump_through(code, data)?.to_vec();
                c.resize(8, 0xCC);
                trampoline = code + c.len();
                prologue.emit(code, &mut c)?;
                c.extend_from_slice(&near::absolute_jump(end));
                Some(c)
            })
            .ok_or(E::NoMemory)?;
        let mut patch_bytes = near::jump(target, head).ok_or(E::NoMemory)?.to_vec();
        patch_bytes.resize(len, 0x90);
        slot(head_slot).store(trampoline, Ordering::Release);

        let link = self.link(mod_id, target, detour, trampoline)?;
        if let Some(original) = original {
            original.store(link.original, Ordering::SeqCst);
        }
        slot(head_slot).store(link.entry, Ordering::Release);
        // SAFETY: `target..end` is verified readable code; `patch_code_atomic` temporarily opens
        // RWX, writes the leading jump atomically, flushes ordering, and restores RX.
        if unsafe { patch_code_atomic(target, &patch_bytes) }.is_err() {
            if let Some(original) = original {
                original.store(0, Ordering::SeqCst);
            }
            return Err(E::Busy);
        }
        let made = (link.handle, link.original);
        active.insert(
            target,
            Entry::Chain(Chain {
                target,
                original_bytes,
                patch_bytes,
                trampoline,
                head_slot,
                links: vec![link],
                retired: Vec::new(),
            }),
        );
        Ok(made)
    }

    /// A new link's block: `entry` jumps to `detour`, `original` to `next`.
    fn link(
        &self,
        mod_id: &str,
        target: usize,
        detour: usize,
        next: usize,
    ) -> std::result::Result<Link, RuntimeDetourError> {
        let (entry, data) =
            near::emit_near_with_data("detour chain link", target, target..target + 5, |code, data| {
                let mut c = jump_through(code, data)?.to_vec();
                c.resize(8, 0xCC);
                c.extend_from_slice(&jump_through(code + 8, data + 8)?);
                Some(c)
            })
            .ok_or(RuntimeDetourError::NoMemory)?;
        let link = Link {
            handle: self.next_handle.fetch_add(1, Ordering::Relaxed),
            owner: mod_id.to_owned(),
            entry,
            original: entry + 8,
            detour,
            detour_slot: data,
            next_slot: data + 8,
        };
        slot(link.detour_slot).store(detour, Ordering::Release);
        slot(link.next_slot).store(next, Ordering::Release);
        Ok(link)
    }

    /// The chain and place of the first live link that `pick` accepts.
    fn find_link(
        active: &HashMap<usize, Entry>,
        pick: impl Fn(&Link) -> bool,
    ) -> Option<(usize, usize)> {
        active.iter().find_map(|(&target, entry)| match entry {
            Entry::Chain(chain) => chain.links.iter().position(&pick).map(|at| (target, at)),
            Entry::Exclusive(_) => None,
        })
    }

    /// Takes the link at `at` out of `target`'s chain: every slot that jumps to its entry jumps
    /// where its original does. With the last link gone the function's own bytes come back,
    /// unless something else has written over the chain's jump since.
    fn unlink(active: &mut HashMap<usize, Entry>, target: usize, at: usize) {
        let Some(Entry::Chain(chain)) = active.get_mut(&target) else {
            return;
        };
        let link = chain.links.remove(at);
        let next = slot(link.next_slot).load(Ordering::Acquire);
        let slots = chain
            .links
            .iter()
            .chain(&chain.retired)
            .map(|l| l.next_slot)
            .chain([chain.head_slot]);
        for jump in slots {
            let _ = slot(jump).compare_exchange(link.entry, next, Ordering::AcqRel, Ordering::Relaxed);
        }
        chain.retired.push(link);
        if !chain.links.is_empty() {
            return;
        }
        let ours = matches_title(target, &chain.patch_bytes);
        // SAFETY: the chain's jump is still at `target`; these are the bytes it displaced.
        if ours && unsafe { patch_code_atomic(target, &chain.original_bytes) }.is_err() {
            tracing::warn!(
                target = format_args!("{target:#x}"),
                "mods: a detour chain's function could not be restored; calls go straight to it"
            );
            return;
        }
        active.remove(&target);
    }

    /// Unlinks `mod_id`'s link `handle`.
    pub(crate) fn remove_link(
        &self,
        mod_id: &str,
        handle: u64,
    ) -> std::result::Result<(), RuntimeDetourError> {
        let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        let (target, at) =
            Self::find_link(&active, |l| l.handle == handle && l.owner == mod_id)
                .ok_or(RuntimeDetourError::NotFound)?;
        Self::unlink(&mut active, target, at);
        Ok(())
    }

    /// Off: calls through `mod_id`'s link `handle` go straight on down the chain.
    pub(crate) fn set_link_enabled(
        &self,
        mod_id: &str,
        handle: u64,
        enabled: bool,
    ) -> std::result::Result<(), RuntimeDetourError> {
        let active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        let (target, at) =
            Self::find_link(&active, |l| l.handle == handle && l.owner == mod_id)
                .ok_or(RuntimeDetourError::NotFound)?;
        let Some(Entry::Chain(chain)) = active.get(&target) else {
            unreachable!("found above");
        };
        let link = &chain.links[at];
        let to = if enabled { link.detour } else { link.original };
        slot(link.detour_slot).store(to, Ordering::Release);
        Ok(())
    }

    pub(crate) fn collisions(&self) -> Vec<HookCollision> {
        self.collisions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    pub(crate) fn clear_collisions(&self) {
        self.collisions
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }
}

impl Default for RuntimeHooks {
    fn default() -> Self {
        Self::new()
    }
}

/// Installs a runtime detour owned by `mod_id` at `target` jumping to `detour`.
///
/// Passing `None` or `Some(&[])` for `expected` auto-decodes the leading >= 5 instruction bytes.
/// Returns the callable original-prologue trampoline on success, or a structured collision/error;
/// `original` is as in [`RuntimeHooks::install`].
pub(crate) fn install_runtime_detour(
    mod_id: &str,
    target: usize,
    expected: Option<&[u8]>,
    detour: usize,
    original: Option<&AtomicUsize>,
) -> std::result::Result<usize, RuntimeDetourError> {
    runtime_hooks().install(mod_id, target, expected, detour, original)
}

/// Removes a runtime detour at `target` if and only if it is owned by `mod_id`.
pub(crate) fn remove_runtime_detour(mod_id: &str, target: usize) -> bool {
    runtime_hooks().remove(mod_id, target)
}

/// [`RuntimeHooks::install_chained`] on the process's detours.
pub(crate) fn install_chained_detour(
    mod_id: &str,
    target: usize,
    expected: Option<&[u8]>,
    detour: usize,
    original: Option<&AtomicUsize>,
) -> std::result::Result<u64, RuntimeDetourError> {
    runtime_hooks()
        .install_chained(mod_id, target, expected, detour, original)
        .map(|(handle, _)| handle)
}

/// [`RuntimeHooks::remove_link`] on the process's detours.
pub(crate) fn remove_chained_detour(
    mod_id: &str,
    handle: u64,
) -> std::result::Result<(), RuntimeDetourError> {
    runtime_hooks().remove_link(mod_id, handle)
}

/// [`RuntimeHooks::set_link_enabled`] on the process's detours.
pub(crate) fn set_chained_detour_enabled(
    mod_id: &str,
    handle: u64,
    enabled: bool,
) -> std::result::Result<(), RuntimeDetourError> {
    runtime_hooks().set_link_enabled(mod_id, handle, enabled)
}

/// [`RuntimeHooks::set_target_enabled`] on the process's detours.
pub(crate) fn set_runtime_detour_enabled(
    mod_id: &str,
    target: usize,
    enabled: bool,
) -> std::result::Result<(), RuntimeDetourError> {
    runtime_hooks().set_target_enabled(mod_id, target, enabled)
}

/// Removes every runtime detour owned by `mod_id`, restoring original bytes.
pub(crate) fn remove_all_for_mod(mod_id: &str) -> usize {
    runtime_hooks().remove_all_for_mod(mod_id)
}

/// Returns a snapshot of all cross-mod collisions recorded by runtime detour installs.
pub(crate) fn runtime_collisions() -> Vec<HookCollision> {
    runtime_hooks().collisions()
}

/// Clears recorded runtime detour collisions (called on session reset).
#[allow(dead_code)]
pub(crate) fn clear_runtime_collisions() {
    runtime_hooks().clear_collisions();
}

/// Temporarily switches the page protection to RWX via `pengvin_linux::mem::patch_reporting`,
/// writes `new_bytes` with an atomic 8-byte store for the leading jump bytes, serializes
/// instruction fetch, and restores the original RX protection.
///
/// # Safety
/// `target..target + new_bytes.len()` must be mapped code with `new_bytes.len() >= 5`.
unsafe fn patch_code_atomic(target: usize, new_bytes: &[u8]) -> std::io::Result<()> {
    let page = pengvin_linux::mem::page_size();
    let len = new_bytes.len();
    // SAFETY: `patch_reporting` opens RWX (preserving EXEC so concurrent threads on the same page
    // never fault) and restores the previous mapping permissions afterwards.
    unsafe {
        pengvin_linux::mem::patch_reporting(target, len, |entry| {
            let ptr = entry.as_mut_ptr();
            if len > 8 {
                entry[8..].copy_from_slice(&new_bytes[8..]);
                fence(Ordering::SeqCst);
            }
            let can_write_qword = (target & (page - 1)) + 8 <= page;
            if len >= 8 {
                let word = u64::from_le_bytes(new_bytes[..8].try_into().expect("8 bytes"));
                // Single 8-byte store updates the 5-byte jmp + trailing bytes together.
                ptr.cast::<u64>().write_unaligned(word);
            } else if can_write_qword {
                let mut merged = ptr.cast::<u64>().read_unaligned().to_le_bytes();
                merged[..len].copy_from_slice(new_bytes);
                ptr.cast::<u64>()
                    .write_unaligned(u64::from_le_bytes(merged));
            } else {
                entry.copy_from_slice(new_bytes);
            }
            fence(Ordering::SeqCst);
        })
    }
    .map_err(|e| e.source)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changes_are_deferred_reject_bounds_and_record_cross_mod_patch_collisions() {
        let code = pengvin_linux::mem::code(&[0x90; 8]).unwrap();
        let base = code.as_ptr() as usize;
        let mut batch = Changes::new(base, 8);
        batch.begin_mod("alpha");
        assert!(batch.stage_patch(base + 2, &[0x90; 2], &[0xCC; 2]));

        // Out-of-bounds, overflow, wrong expected bytes, and same-mod overlap are rejected without
        // recording a cross-mod collision.
        for (at, bytes) in [
            (base - 1, [0x90; 2]),
            (base + 7, [0x90; 2]),
            (usize::MAX, [0x90; 2]),
            (base + 1, [0x90; 2]),
            (base + 3, [0x90; 2]),
            (base + 4, [0xCC; 2]),
        ] {
            assert!(!batch.stage_patch(at, &bytes, &[0xCC; 2]));
        }
        assert!(batch.collisions().is_empty());

        // Another mod overlapping `alpha`'s staged bytes records a structured collision.
        batch.begin_mod("beta");
        assert!(!batch.stage_patch(base + 1, &[0x90; 2], &[0xCC; 2]));
        assert_eq!(
            batch.collisions(),
            &[HookCollision {
                address: base + 1,
                owner: "alpha".to_owned(),
                requester: "beta".to_owned(),
                kind: "patch",
            }]
        );

        // Non-overlapping bytes succeed and remain deferred until `apply`.
        assert!(batch.stage_patch(base + 4, &[0x90; 2], &[0xCC; 2]));
        // SAFETY: private, idle test code page.
        unsafe {
            assert_eq!(code.as_ptr().cast::<[u8; 8]>().read(), [0x90; 8]);
            batch.apply().unwrap();
            assert_eq!(
                code.as_ptr().cast::<[u8; 8]>().read(),
                [0x90, 0x90, 0xCC, 0xCC, 0xCC, 0xCC, 0x90, 0x90]
            );
        }
    }

    #[test]
    fn an_entry_rejects_truncated_internal_branch_indirect_or_returning_prologues() {
        unsafe extern "C" fn noop(_: usize, _: *mut Regs) {}
        let rejected: &[(&str, &[u8])] = &[
            ("truncated sub rsp, imm32", &[0x48, 0x81, 0xEC, 0x08, 0x01]),
            (
                "internal jz into displaced prologue",
                &[0x74, 0x01, 0x90, 0x90, 0x90],
            ),
            (
                "internal jmp into displaced prologue",
                &[0xEB, 0x01, 0x90, 0x90, 0x90],
            ),
            ("unsupported jrcxz branch", &[0xE3, 0x10, 0x90, 0x90, 0x90]),
            ("RIP-relative indirect call", &[0xFF, 0x15, 0, 0, 0, 0]),
            ("RIP-relative indirect jmp", &[0xFF, 0x25, 0, 0, 0, 0]),
            (
                "near return inside prologue",
                &[0xC3, 0x90, 0x90, 0x90, 0x90],
            ),
            ("too long (>32 bytes)", &[0x90; 33]),
        ];
        for (name, code) in rejected {
            let base = code.as_ptr() as usize;
            let mut batch = Changes::new(base, code.len() as u32);
            batch.begin_mod("alpha");
            assert!(
                !batch.stage_entry(base, code, Some(noop), None, 0, std::ptr::null()),
                "entry accepted {name}"
            );
        }
    }

    #[test]
    fn rip_relative_entry_prologue_is_relocated_and_after_mutates_return_rax() {
        let page = pengvin_linux::mem::page_size();
        let disp = i32::try_from(page as isize - 6).unwrap();
        let [d0, d1, d2, d3] = disp.to_le_bytes();
        // mov eax, [rip + disp32] (6 bytes); add eax, ecx; ret
        let code = [0x8B, 0x05, d0, d1, d2, d3, 0x01, 0xC8, 0xC3];
        let (code_ptr, data_ptr) = pengvin_linux::mem::code_with_data(&code, 4).unwrap();
        let base = code_ptr.as_ptr() as usize;
        let slot = data_ptr.as_ptr().cast::<u32>();
        // SAFETY: `code_with_data` allocated a writable data page adjacent to `code_ptr`.
        unsafe { slot.write(100) };

        unsafe extern "C" fn before(user: usize, regs: *mut Regs) {
            // SAFETY: saved `Regs` frame on the test thread stack.
            unsafe { (*regs).rcx += user as u64 };
        }
        unsafe extern "C" fn after(user: usize, regs: *mut Regs) {
            // SAFETY: as above.
            unsafe { (*regs).rax *= (user / 3) as u64 };
        }

        let mut batch = Changes::new(base, (page + 4) as u32);
        batch.begin_mod("alpha");
        assert!(batch.stage_entry(
            base,
            &code[..6],
            Some(before),
            Some(after),
            10,
            std::ptr::null()
        ));
        // SAFETY: 6-byte RIP-relative load is one whole sequential instruction in an idle image.
        let run = unsafe {
            batch.apply().unwrap();
            std::mem::transmute::<usize, extern "win64" fn(u32) -> u32>(base)
        };

        // 10 / 3 = 3 -> (100 + (23 + 10)) * 3 = 399
        assert_eq!(run(23), 399);
        // SAFETY: exclusive test data page.
        unsafe { slot.write(200) };
        // (200 + (2 + 10)) * 3 = 636
        assert_eq!(run(2), 636);
    }

    #[test]
    fn call_after_hook_preserves_stack_arguments_and_mutates_xmm0() {
        let image = [
            0x48, 0x83, 0xEC, 0x38, // 0..4:   sub rsp, 0x38
            0x8B, 0x44, 0x24, 0x60, // 4..8:   mov eax, [rsp + 0x60] (5th arg)
            0x89, 0x44, 0x24, 0x20, // 8..12:  mov [rsp + 0x20], eax (outgoing 5th arg)
            0xE8, 0x05, 0x00, 0x00, 0x00, // 12..17: call +5 (target = 22)
            0x48, 0x83, 0xC4, 0x38, // 17..21: add rsp, 0x38
            0xC3, // 21..22: ret
            0xF3, 0x0F, 0x58, 0x44, 0x24, 0x28, // 22..28: addss xmm0, [rsp + 0x28]
            0xC3, // 28..29: ret
        ];
        let base = pengvin_linux::mem::code(&image).unwrap().as_ptr() as usize;
        let mut batch = Changes::new(base, image.len() as u32);
        batch.begin_mod("alpha");

        unsafe extern "C" fn before(_user: usize, regs: *mut Regs) {
            // SAFETY: `regs` is the active frame; `[regs.rsp + 0x28]` is the outgoing 5th argument.
            let regs = unsafe { &mut *regs };
            let fifth = unsafe {
                (regs.rsp as *const u8)
                    .add(0x28)
                    .cast::<f32>()
                    .read_unaligned()
            };
            assert_eq!(fifth, 4.25);
            regs.set_xmm_f32(0, regs.xmm_f32(0) + 0.5);
        }
        unsafe extern "C" fn after(_user: usize, regs: *mut Regs) {
            // SAFETY: `regs` holds callee return registers, including `xmm0`.
            let regs = unsafe { &mut *regs };
            regs.set_xmm_f32(0, regs.xmm_f32(0) * 2.0);
        }

        assert!(batch.stage_call(
            base + 12,
            base + 22,
            Some(before),
            Some(after),
            0,
            std::ptr::null(),
            false
        ));
        // SAFETY: `base + 12` is a direct Win64 call to `base + 22` in an idle private page.
        let run = unsafe {
            batch.apply().unwrap();
            std::mem::transmute::<usize, extern "win64" fn(f32, f32, f32, f32, f32) -> f32>(base)
        };
        assert_eq!(run(1.5, 0.0, 0.0, 0.0, 4.25), 12.5);
    }

    #[test]
    fn regs_preserves_and_mutates_callee_saved_gprs_and_high_xmms_across_system_v_bridge() {
        let mut code = Vec::new();
        code.extend([0x41, 0x54]); // push r12
        code.extend([0x41, 0x57]); // push r15
        code.push(0x53); // push rbx
        code.extend([0x48, 0x83, 0xEC, 0x30]); // sub rsp, 0x30
        code.extend([0x44, 0x0F, 0x11, 0x7C, 0x24, 0x20]); // movups [rsp + 0x20], xmm15
        code.extend([0x48, 0x89, 0xCB]); // mov rbx, rcx
        code.extend([0x49, 0xBC]);
        code.extend(0x1111_2222_3333_4444u64.to_le_bytes()); // movabs r12, ...
        code.extend([0x49, 0xBF]);
        code.extend(0x5555_6666_7777_8888u64.to_le_bytes()); // movabs r15, ...
        code.extend([0x44, 0x0F, 0x10, 0x3B]); // movups xmm15, [rbx]
        let call_off = code.len();
        code.extend([0xE8, 0, 0, 0, 0]); // call inner
        code.extend([0x44, 0x0F, 0x11, 0x3B]); // movups [rbx], xmm15
        code.extend([0x4C, 0x89, 0xE0]); // mov rax, r12
        code.extend([0x4C, 0x01, 0xF8]); // add rax, r15
        code.extend([0x44, 0x0F, 0x10, 0x7C, 0x24, 0x20]); // movups xmm15, [rsp + 0x20]
        code.extend([0x48, 0x83, 0xC4, 0x30]); // add rsp, 0x30
        code.push(0x5B); // pop rbx
        code.extend([0x41, 0x5F]); // pop r15
        code.extend([0x41, 0x5C]); // pop r12
        code.push(0xC3); // ret
        let inner_off = code.len();
        code.extend([0x90, 0x90, 0x90, 0x90, 0x90, 0xC3]); // nop * 5; ret
        let rel = (inner_off as i32) - ((call_off + 5) as i32);
        code[call_off + 1..call_off + 5].copy_from_slice(&rel.to_le_bytes());

        let base = pengvin_linux::mem::code(&code).unwrap().as_ptr() as usize;
        let mut batch = Changes::new(base, code.len() as u32);
        batch.begin_mod("alpha");

        unsafe extern "C" fn inspect_and_mutate(user: usize, regs: *mut Regs) {
            assert_eq!(user, 0xCAFE_BABE);
            // SAFETY: `regs` points to the thunk's saved `Regs` frame.
            let regs = unsafe { &mut *regs };
            assert_eq!(regs.r12, 0x1111_2222_3333_4444);
            assert_eq!(regs.r15, 0x5555_6666_7777_8888);
            let want_lo = u64::from_le_bytes([1, 2, 3, 4, 5, 6, 7, 8]);
            let want_hi = u64::from_le_bytes([9, 10, 11, 12, 13, 14, 15, 16]);
            assert_eq!(regs.xmm[15], [want_lo, want_hi]);
            regs.r12 = 10;
            regs.r15 = 32;
            regs.xmm[15] = [0xAAAA_AAAA_AAAA_AAAA, 0xAAAA_AAAA_AAAA_AAAA];
        }

        assert!(batch.stage_entry(
            base + inner_off,
            &[0x90; 5],
            Some(inspect_and_mutate),
            None,
            0xCAFE_BABE,
            std::ptr::null(),
        ));
        // SAFETY: `inner_off` starts with 5 NOPs in an idle private code page.
        let run = unsafe {
            batch.apply().unwrap();
            std::mem::transmute::<usize, extern "win64" fn(*mut [u8; 16]) -> u64>(base)
        };

        let mut xmm_buf = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        assert_eq!(run(&mut xmm_buf), 42);
        assert_eq!(xmm_buf, [0xAA; 16]);
    }

    #[test]
    fn prologue_relocates_short_jcc_jmp_call_and_prologues_longer_than_19_bytes() {
        let mut code = vec![0x90u8; 80];
        // Func A
        code[0..4].copy_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
        code[4..6].copy_from_slice(&[0x85, 0xC9]);
        code[6..8].copy_from_slice(&[0x74, (32 - 8) as u8]); // jz -> 32
        let call_rel = (48i32) - 13i32;
        code[8] = 0xE8;
        code[9..13].copy_from_slice(&call_rel.to_le_bytes());
        code[24..32].copy_from_slice(&[0x83, 0xC0, 0x64, 0x48, 0x83, 0xC4, 0x28, 0xC3]);
        // .zero at 32
        code[32..42].copy_from_slice(&[0xB8, 0x09, 0x03, 0x00, 0x00, 0x48, 0x83, 0xC4, 0x28, 0xC3]);
        // helper at 48
        code[48..53].copy_from_slice(&[0x8D, 0x44, 0x09, 0x01, 0xC3]);
        // Func B at 64
        code[64..69].copy_from_slice(&[0xEB, 0x05, 0x90, 0x90, 0x90]);
        code[69..71].copy_from_slice(&[0x0F, 0x0B]);
        code[71..77].copy_from_slice(&[0x89, 0xC8, 0x83, 0xC0, 0x05, 0xC3]);

        let base = pengvin_linux::mem::code(&code).unwrap().as_ptr() as usize;
        let mut batch = Changes::new(base, code.len() as u32);
        batch.begin_mod("alpha");

        unsafe extern "C" fn bump_arg(_user: usize, regs: *mut Regs) {
            // SAFETY: saved `Regs` frame.
            let regs = unsafe { &mut *regs };
            if regs.rcx != 0 {
                regs.rcx += 1;
            }
        }

        assert!(batch.stage_entry(base, &code[..24], Some(bump_arg), None, 0, std::ptr::null()));
        assert!(batch.stage_entry(
            base + 64,
            &code[64..69],
            Some(bump_arg),
            None,
            0,
            std::ptr::null()
        ));
        // SAFETY: private idle code page.
        unsafe { batch.apply().unwrap() };

        // SAFETY: valid Win64 functions on our private code page.
        let func_a = unsafe { std::mem::transmute::<usize, extern "win64" fn(u32) -> u32>(base) };
        let func_b =
            unsafe { std::mem::transmute::<usize, extern "win64" fn(u32) -> u32>(base + 64) };

        assert_eq!(func_a(0), 777);
        assert_eq!(func_a(5), 113);
        assert_eq!(func_b(10), 16);
    }

    /// `lea eax, [rcx + rdx]; nop; nop; ret`
    const ADD: [u8; 6] = [0x8D, 0x04, 0x11, 0x90, 0x90, 0xC3];

    /// A fresh copy of [`ADD`] on its own code page: its address and the function.
    fn add_fn() -> (usize, extern "win64" fn(u32, u32) -> u32) {
        let at = pengvin_linux::mem::code(&ADD).unwrap().as_ptr() as usize;
        // SAFETY: a Win64 `fn(u32, u32) -> u32` on an RX page that lives for the process.
        (at, unsafe { std::mem::transmute::<usize, extern "win64" fn(u32, u32) -> u32>(at) })
    }

    /// Calls the original whose address `slot` holds.
    fn via(slot: &AtomicUsize, a: u32, b: u32) -> u32 {
        // SAFETY: the slot holds an original a detour install wrote, a Win64 add function.
        let f = unsafe {
            std::mem::transmute::<usize, extern "win64" fn(u32, u32) -> u32>(
                slot.load(Ordering::Acquire),
            )
        };
        f(a, b)
    }

    fn bytes_at(at: usize) -> [u8; 6] {
        // SAFETY: a readable test code page.
        unsafe { (at as *const [u8; 6]).read() }
    }

    #[test]
    fn chained_detours_run_newest_first_and_unlinking_any_keeps_every_original_working() {
        static A: AtomicUsize = AtomicUsize::new(0);
        static B: AtomicUsize = AtomicUsize::new(0);
        static C: AtomicUsize = AtomicUsize::new(0);
        extern "win64" fn plus_100(a: u32, b: u32) -> u32 {
            via(&A, a, b) + 100
        }
        extern "win64" fn times_10(a: u32, b: u32) -> u32 {
            via(&B, a, b) * 10
        }
        extern "win64" fn plus_1000(a: u32, b: u32) -> u32 {
            via(&C, a, b) + 1000
        }
        let (target, call) = add_fn();
        let hooks = RuntimeHooks::new();
        let install = |owner, detour: usize, slot| {
            hooks
                .install_chained(owner, target, None, detour, Some(slot))
                .unwrap()
                .0
        };

        let a = install("mod-a", plus_100 as *const () as usize, &A);
        assert_eq!(call(2, 5), 107);
        let b = install("mod-b", times_10 as *const () as usize, &B);
        // B runs first and its original is A, whose original is the function.
        assert_eq!(call(2, 5), 1070);
        assert_eq!(via(&A, 2, 5), 7);
        assert_eq!(via(&B, 2, 5), 107);
        let trampoline = hooks.trampoline(target).unwrap();
        assert_eq!(via(&AtomicUsize::new(trampoline), 2, 5), 7);
        let c = install("mod-c", plus_1000 as *const () as usize, &C);
        assert_eq!(call(2, 5), 2070);

        // Unlinking the middle link keeps the chain, and its original still runs what was below.
        hooks.remove_link("mod-b", b).unwrap();
        assert_eq!(call(2, 5), 1107);
        assert_eq!(via(&B, 2, 5), 107);
        assert_eq!(via(&C, 2, 5), 107);

        // Unlinking what a removed link's original led to moves that original on as well.
        hooks.remove_link("mod-a", a).unwrap();
        assert_eq!(call(2, 5), 1007);
        assert_eq!(via(&B, 2, 5), 7);
        assert_eq!(via(&A, 2, 5), 7);

        // The last link brings back the function's exact bytes.
        hooks.remove_link("mod-c", c).unwrap();
        assert_eq!(call(2, 5), 7);
        assert_eq!(bytes_at(target), ADD);
        assert_eq!(hooks.trampoline(target), None);
        for slot in [&A, &B, &C] {
            assert_eq!(via(slot, 2, 5), 7, "originals stay callable");
        }
        assert_eq!(
            hooks.remove_link("mod-c", c),
            Err(RuntimeDetourError::NotFound)
        );
    }
}
