//! Bounds and null guards for the attachment break-transfer skeleton bone lookup
//! (`+0x131_A310` -> `+0x4DA_1090`), retail build `1.0.2.1`.
//!
//! **What goes wrong.** Composite skeletons (`crSkeleton`) store up to 48 `crSkeletonData*` chunk
//! pointers inline at `[skeleton + 0x18 .. +0x198)`, the active chunk count `m_NumChunks` at
//! `[skeleton + 0x14]`, and the total bone count `m_NumBones` at `[skeleton + 0x1D4]`.
//!
//! When an entity splits or breaks into a pair `(entity_A, entity_B)` queued at `+0x918_86C0`,
//! worker task `+0x131_A300 -> +0x131_A310` transfers active attachments (`+0xA22_6BF0`, stride
//! `0x290`) from `entity_A` to `entity_B` by mapping each attachment's stored `bone_index`
//! (`[item + 0x10]`) to a bone ID via `entity_A->GetSkeleton()` (`vtable[+0xA8]`) and
//! `+0x4DA_1090` (`crSkeleton::GetBoneData`), then looking up that bone ID on `entity_B`'s
//! skeleton via `+0x06E_840`. Unlike attachment creation (`+0x39D_78A8..+0x39D_78B2`) and the
//! sibling break-transfer pass (`+0x39D_9718..+0x39D_9728`), `+0x131_A310` checks only
//! `bone_index != -1` and `entity_A->HasSkeleton()` (`vtable[+0x288]`) before calling
//! `+0x4DA_1090`, omitting checks for `skeleton_A != NULL`, `0 <= bone_index < [skeleton_A +
//! 0x1D4]`, re-resolved `entity_A`/`entity_B` non-null, and `skeleton_B != NULL`.
//!
//! When `entity_A`'s `crSkeleton` later rebuilds in `+0x328_660` with fewer chunks (`new < old`),
//! `+0x329_329..+0x329_35C` releases each dropped `crSkeletonData*` in `chunks[new..old]` without
//! clearing the slot at `[skeleton + 0x18 + 8*i]`. Because `+0x4DA_1090` never bounds its chunk
//! loop against `[skeleton + 0x14]`, a `bone_index` left stale by the shrink walks past
//! `chunks[m_NumChunks - 1]` onto a dropped slot; once that chunk's refcount hits zero and its
//! heap memory is freed and reused, `+0x4DA_10D5` (`movzx ecx, word ptr [rcx + rdx + 0x4E]`)
//! faults with `SEH 0xC0000005`.
//!
//! **What this does.** Verifies the retail bytes of all sites in `+0x131_A310` and installs three
//! near stubs:
//! 1. At `+0x131_A8B8`: skips cleanly to `+0x131_AB2A` if either re-resolved `entity_A` (`rcx`)
//!    or `entity_B` (`[rsp + 0x80]`) is null.
//! 2. At `+0x131_A8EB`: replaces the unguarded `+0x4DA_1090` call with a bounded lookup that
//!    checks `skeleton_A != NULL`, `0 <= bone_index < [skeleton_A + 0x1D4]`, and
//!    `0 < [skeleton_A + 0x14] <= 48`, walks `chunks[0..m_NumChunks]` with null checks on each
//!    chunk and its bone array (`+0x28`), reads `bone_data->m_BoneId` (`+0x1C`) into `ecx` and
//!    continues at `+0x131_A902`, or skips cleanly to `+0x131_AB2A` on any out-of-range/null case.
//! 3. At `+0x131_A930`: skips cleanly to `+0x131_AB2A` if `entity_B->GetSkeleton()` returned null
//!    before calling `+0x06E_840`.

use pengvin_loader::{detour, near::absolute_jump};

/// Inline `crSkeletonData*` pointer capacity in `crSkeleton` (`+0x18 .. +0x198`).
const MAX_SKELETON_CHUNKS: u8 = 48;

// --- 1. Re-resolved entity null guard (`+0x131_A8B8`) ------------------------------------------

/// `mov rax, qword ptr [rsp + 0x68]; mov qword ptr [rsp + 0x78], rcx` (displaced by stub 1).
const ENTITY_GUARD_AT: usize = 0x131_A8B8;
const ENTITY_GUARD: [u8; 10] = [0x48, 0x8B, 0x44, 0x24, 0x68, 0x48, 0x89, 0x4C, 0x24, 0x78];

/// `mov ebp, [rax + 0x10]; mov rax, [rcx]; call [rax + 0x288]`.
const ENTITY_CONT_AT: usize = 0x131_A8C2;
const ENTITY_CONT: [u8; 12] = [
    0x8B, 0x68, 0x10, 0x48, 0x8B, 0x01, 0xFF, 0x90, 0x88, 0x02, 0x00, 0x00,
];

// --- 2. Bounded `skeleton_A` bone lookup (`+0x131_A8EB`) ---------------------------------------

/// `mov rcx, [rsp + 0x78]; mov rax, [rcx]; call [rax + 0xA8]` (`entity_A->GetSkeleton()`).
const SKEL_A_CALL_AT: usize = 0x131_A8DD;
const SKEL_A_CALL: [u8; 14] = [
    0x48, 0x8B, 0x4C, 0x24, 0x78, 0x48, 0x8B, 0x01, 0xFF, 0x90, 0xA8, 0x00, 0x00, 0x00,
];

/// `mov edx, [rsp + 0x74]; mov rcx, rax; lea r8, [rsp + 0xA0]; call +0x4DA_1090;`
/// `mov ecx, [rax + 0x1C]` (displaced by stub 2).
const BONE_LOOKUP_AT: usize = 0x131_A8EB;
const BONE_LOOKUP: [u8; 23] = [
    0x8B, 0x54, 0x24, 0x74, 0x48, 0x89, 0xC1, 0x4C, 0x8D, 0x84, 0x24, 0xA0, 0x00, 0x00, 0x00, 0xE8,
    0x91, 0x67, 0xA8, 0x03, 0x8B, 0x48, 0x1C,
];

/// `mov [rsp + 0x78], ecx; mov rcx, [rsp + 0x80]`.
const BONE_CONT_AT: usize = 0x131_A902;
const BONE_CONT: [u8; 12] = [
    0x89, 0x4C, 0x24, 0x78, 0x48, 0x8B, 0x8C, 0x24, 0x80, 0x00, 0x00, 0x00,
];

// --- 3. Target `skeleton_B` null guard (`+0x131_A930`) -----------------------------------------

/// `mov rax, [rcx]; call [rax + 0xA8]` (`entity_B->GetSkeleton()`).
const SKEL_B_CALL_AT: usize = 0x131_A927;
const SKEL_B_CALL: [u8; 9] = [0x48, 0x8B, 0x01, 0xFF, 0x90, 0xA8, 0x00, 0x00, 0x00];

/// `mov r8d, [rsp + 0x78]; mov rcx, rax` (displaced by stub 3).
const SKEL_B_GUARD_AT: usize = 0x131_A930;
const SKEL_B_GUARD: [u8; 8] = [0x44, 0x8B, 0x44, 0x24, 0x78, 0x48, 0x89, 0xC1];

/// `lea rdx, [rsp + 0xA0]; call +0x06E_840`.
const SKEL_B_CONT_AT: usize = 0x131_A938;
const SKEL_B_CONT: [u8; 13] = [
    0x48, 0x8D, 0x94, 0x24, 0xA0, 0x00, 0x00, 0x00, 0xE8, 0xFB, 0x3E, 0xD5, 0xFE,
];

/// Component-loop skip continuation: `mov rbp, [rsp + 0x88]; inc edi; jmp +0x131_A769`.
const SKIP_TARGET_AT: usize = 0x131_AB2A;
const SKIP_TARGET: [u8; 15] = [
    0x48, 0x8B, 0xAC, 0x24, 0x88, 0x00, 0x00, 0x00, 0xFF, 0xC7, 0xE9, 0x30, 0xFC, 0xFF, 0xFF,
];

const ANCHORS: [(usize, &[u8]); 9] = [
    (ENTITY_GUARD_AT, &ENTITY_GUARD),
    (ENTITY_CONT_AT, &ENTITY_CONT),
    (SKEL_A_CALL_AT, &SKEL_A_CALL),
    (BONE_LOOKUP_AT, &BONE_LOOKUP),
    (BONE_CONT_AT, &BONE_CONT),
    (SKEL_B_CALL_AT, &SKEL_B_CALL),
    (SKEL_B_GUARD_AT, &SKEL_B_GUARD),
    (SKEL_B_CONT_AT, &SKEL_B_CONT),
    (SKIP_TARGET_AT, &SKIP_TARGET),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Placed,
    Differs,
    Failed(&'static str),
}

fn patch_rel8(code: &mut [u8], pos: usize, target: usize) {
    let rel = target as isize - (pos + 1) as isize;
    code[pos] = i8::try_from(rel).expect("rel8 in range") as u8;
}

/// Guards `+0x131_A8B8`: skips cleanly if either `entity_A` (`rcx`) or `entity_B` (`[rsp + 0x80]`)
/// resolved to null.
fn entity_guard_stub(base: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(64);
    // test rcx, rcx; je skip
    code.extend_from_slice(&[0x48, 0x85, 0xC9, 0x74, 0x00]);
    let je_entity_a = code.len() - 1;
    // cmp qword ptr [rsp + 0x80], 0; je skip
    code.extend_from_slice(&[
        0x48, 0x83, 0xBC, 0x24, 0x80, 0x00, 0x00, 0x00, 0x00, 0x74, 0x00,
    ]);
    let je_entity_b = code.len() - 1;
    // Displaced: mov rax, [rsp + 0x68]; mov [rsp + 0x78], rcx
    code.extend_from_slice(&ENTITY_GUARD);
    code.extend_from_slice(&absolute_jump(base.wrapping_add(ENTITY_CONT_AT)));
    let skip = code.len();
    code.extend_from_slice(&absolute_jump(base.wrapping_add(SKIP_TARGET_AT)));
    patch_rel8(&mut code, je_entity_a, skip);
    patch_rel8(&mut code, je_entity_b, skip);
    code
}

/// Guards `+0x131_A8EB..+0x131_A902`: verifies `skeleton_A != NULL`, `0 <= bone_index <
/// m_NumBones`, and `0 < m_NumChunks <= 48`, walks `chunks[0..m_NumChunks]` with null checks on
/// each chunk and its `m_Bones` array, loads `bone_data->m_BoneId` into `ecx`, and continues at
/// `+0x131_A902` (or skips to `+0x131_AB2A` on any out-of-range or null entry).
fn bone_lookup_guard_stub(base: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(144);
    let mut skips = Vec::with_capacity(8);

    // test rax, rax; je skip
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x74, 0x00]);
    skips.push(code.len() - 1);
    // mov edx, dword ptr [rsp + 0x74] (bone_index)
    code.extend_from_slice(&[0x8B, 0x54, 0x24, 0x74]);
    // mov r9d, dword ptr [rax + 0x1D4] (m_NumBones); test r9d, r9d; jle skip
    code.extend_from_slice(&[
        0x44, 0x8B, 0x88, 0xD4, 0x01, 0x00, 0x00, 0x45, 0x85, 0xC9, 0x7E, 0x00,
    ]);
    skips.push(code.len() - 1);
    // cmp edx, r9d; jae skip (rejects negative bone_index and bone_index >= m_NumBones)
    code.extend_from_slice(&[0x44, 0x39, 0xCA, 0x73, 0x00]);
    skips.push(code.len() - 1);
    // mov r10d, dword ptr [rax + 0x14] (m_NumChunks); test r10d, r10d; jle skip
    code.extend_from_slice(&[0x44, 0x8B, 0x50, 0x14, 0x45, 0x85, 0xD2, 0x7E, 0x00]);
    skips.push(code.len() - 1);
    // cmp r10d, MAX_SKELETON_CHUNKS; ja skip
    code.extend_from_slice(&[0x41, 0x83, 0xFA, MAX_SKELETON_CHUNKS, 0x77, 0x00]);
    skips.push(code.len() - 1);
    // xor r9d, r9d (chunk index = 0)
    code.extend_from_slice(&[0x45, 0x31, 0xC9]);

    let chunk_loop = code.len();
    // mov r11, qword ptr [rax + 8*r9 + 0x18]; test r11, r11; je skip
    code.extend_from_slice(&[0x4E, 0x8B, 0x5C, 0xC8, 0x18, 0x4D, 0x85, 0xDB, 0x74, 0x00]);
    skips.push(code.len() - 1);
    // movzx ecx, word ptr [r11 + 0x6C]; cmp edx, ecx; jb found
    code.extend_from_slice(&[0x41, 0x0F, 0xB7, 0x4B, 0x6C, 0x39, 0xCA, 0x72, 0x00]);
    let jb_found = code.len() - 1;
    // sub edx, ecx; inc r9d; cmp r9d, r10d; jb chunk_loop
    code.extend_from_slice(&[0x29, 0xCA, 0x41, 0xFF, 0xC1, 0x45, 0x39, 0xD1, 0x72, 0x00]);
    let jb_loop = code.len() - 1;
    // jmp skip (exhausted m_NumChunks)
    code.extend_from_slice(&[0xEB, 0x00]);
    skips.push(code.len() - 1);

    let found = code.len();
    // mov rcx, qword ptr [r11 + 0x28]; test rcx, rcx; je skip
    code.extend_from_slice(&[0x49, 0x8B, 0x4B, 0x28, 0x48, 0x85, 0xC9, 0x74, 0x00]);
    skips.push(code.len() - 1);
    // movsxd rdx, edx; lea rdx, [rdx + 4*rdx]; shl rdx, 4; mov ecx, dword ptr [rcx + rdx + 0x1C]
    code.extend_from_slice(&[
        0x48, 0x63, 0xD2, 0x48, 0x8D, 0x14, 0x92, 0x48, 0xC1, 0xE2, 0x04, 0x8B, 0x4C, 0x11, 0x1C,
    ]);
    code.extend_from_slice(&absolute_jump(base.wrapping_add(BONE_CONT_AT)));

    let skip = code.len();
    code.extend_from_slice(&absolute_jump(base.wrapping_add(SKIP_TARGET_AT)));

    patch_rel8(&mut code, jb_found, found);
    patch_rel8(&mut code, jb_loop, chunk_loop);
    for pos in skips {
        patch_rel8(&mut code, pos, skip);
    }
    code
}

/// Guards `+0x131_A930`: skips cleanly if `entity_B->GetSkeleton()` returned null before calling
/// `+0x06E_840`.
fn target_skeleton_guard_stub(base: usize) -> Vec<u8> {
    let mut code = Vec::with_capacity(48);
    // test rax, rax; je skip
    code.extend_from_slice(&[0x48, 0x85, 0xC0, 0x74, 0x00]);
    let je_null = code.len() - 1;
    // Displaced: mov r8d, [rsp + 0x78]; mov rcx, rax
    code.extend_from_slice(&SKEL_B_GUARD);
    code.extend_from_slice(&absolute_jump(base.wrapping_add(SKEL_B_CONT_AT)));
    let skip = code.len();
    code.extend_from_slice(&absolute_jump(base.wrapping_add(SKIP_TARGET_AT)));
    patch_rel8(&mut code, je_null, skip);
    code
}

/// # Safety
/// Every anchor in `ANCHORS` lies inside mapped, idle code at `base.wrapping_add(rva)`.
unsafe fn verify_and_patch(base: usize) -> Outcome {
    for &(rva, expected) in &ANCHORS {
        // SAFETY: caller verified bounds into the mapped image.
        let found = unsafe {
            std::slice::from_raw_parts(base.wrapping_add(rva) as *const u8, expected.len())
        };
        if found != expected {
            return Outcome::Differs;
        }
    }
    let sites: [(usize, &[u8], Vec<u8>, &'static str); 3] = [
        (
            ENTITY_GUARD_AT,
            &ENTITY_GUARD,
            entity_guard_stub(base),
            "the attachment entity null guard stub could not be placed",
        ),
        (
            BONE_LOOKUP_AT,
            &BONE_LOOKUP,
            bone_lookup_guard_stub(base),
            "the bounded skeleton bone lookup stub could not be placed",
        ),
        (
            SKEL_B_GUARD_AT,
            &SKEL_B_GUARD,
            target_skeleton_guard_stub(base),
            "the target skeleton null guard stub could not be placed",
        ),
    ];
    let mut placed = 0usize;
    for &(rva, displaced, ref stub, reason) in &sites {
        // SAFETY: exact retail sequences verified above; no branch targets mid-sequence;
        // every stub preserves all live callee-saved registers and jumps only to verified
        // continuations.
        if let Err(error) = unsafe { detour::jump_stub(base.wrapping_add(rva), displaced, stub) } {
            tracing::warn!(%error, rva = format_args!("{rva:#x}"), "skeleton bone lookup: could not place stub, rolling back");
            for &(prev_rva, prev_bytes, _, _) in sites[..placed].iter().rev() {
                // SAFETY: reverting idle sites placed earlier in this call.
                let _ = unsafe { detour::restore_bytes(base.wrapping_add(prev_rva), prev_bytes) };
            }
            return Outcome::Failed(reason);
        }
        placed += 1;
    }
    Outcome::Placed
}

/// Guards attachment break-transfer skeleton bone lookups against stale out-of-range bone indices
/// and null entities or skeletons.
///
/// # Safety
/// `base..base + size` must be the mapped title image, stay mapped for the rest of the process,
/// and no title thread may be executing yet.
pub unsafe fn install(base: usize, size: usize) -> Outcome {
    let fits = ANCHORS
        .iter()
        .all(|&(rva, bytes)| rva.checked_add(bytes.len()).is_some_and(|end| end <= size));
    if !fits {
        tracing::warn!(
            image_size = format_args!("{size:#x}"),
            "skeleton bone lookup: guards not placed, RVA outside image"
        );
        return Outcome::Differs;
    }
    // SAFETY: all anchor RVAs verified within `0..size` above.
    let outcome = unsafe { verify_and_patch(base) };
    match outcome {
        Outcome::Placed => {
            tracing::info!("skeleton bone lookup: attachment bone-lookup guards placed")
        }
        other => tracing::warn!(?other, "skeleton bone lookup: guards left unplaced"),
    }
    outcome
}
