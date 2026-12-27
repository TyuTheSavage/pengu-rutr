//! CS613 blends at the selected mesh end before deciding to discard the mesh.
//! Covered lanes still follow the linked child's actual alpha.
use super::lower::LoweringCtx;
use super::ops::*;

pub const CHILD_CULL: u32 = 0x0d9e_b586;
pub const CHILD_SLOTS: u32 = 65536;
pub const CHILD_PROBES: u32 = 6;
pub const CHILD_HASH: [u32; 4] = [0x9e37_79b9, 0x85eb_ca6b, 0xc2b2_ae35, 0x27d4_eb2d];
pub(crate) const ROOT: usize = 0x21c;
pub(crate) const KEY: [u8; 4] = [7, 11, 15, 0];
pub(crate) const PRIMARY: usize = 0x34d0;
pub(crate) const COVERED: usize = 0x3658;
// Immediately after the near ramp and before the far fade and the
// branch that removes the mesh when billboard weight reaches one.
pub(crate) const RAMP: usize = 0x37ec;
pub(crate) const WEIGHT: usize = 0x3830;
pub(crate) const SECONDARY: usize = 0x70f0;
pub(crate) const ENTRY_BYTES: u32 = 20;

pub fn child_cull(id: u32, code: &[u8]) -> bool {
    id == CHILD_CULL
        && code.len() == 37184
        && code[PRIMARY..PRIMARY + 4] == 0x7c06_0280u32.to_le_bytes()
        && code[SECONDARY..SECONDARY + 4] == 0x7d24_0680u32.to_le_bytes()
        && code[ROOT..ROOT + 4] == 0x1e04_2102u32.to_le_bytes()
        && code[COVERED..COVERED + 4] == 0x7d24_0c80u32.to_le_bytes()
        && code[RAMP..RAMP + 4] == 0x100c_1106u32.to_le_bytes()
        && code[WEIGHT..WEIGHT + 4] == 0xd401_000cu32.to_le_bytes()
}

pub(super) fn fade(ctx: &mut LoweringCtx<'_>) {
    match ctx.at as usize {
        // After the primary level is snapped, before the weight test.
        // s18 is the last local slot. s101 is the raw second width.
        PRIMARY => {
            let last = ctx.read_sgpr(18);
            let width = ctx.read_sgpr(101);
            let current = ctx.read_vgpr(3);
            let extended = super::tree::extended(ctx);
            let b = &mut ctx.b;
            let uint = b.ty_u32();
            let boolean = b.ty_bool();
            let zero = b.const_u32(0);
            let one = b.const_u32(1);
            let tag = b.const_u32((-0.0f32).to_bits());
            let marked = b.emit_res(OP_I_EQUAL, boolean, &[width, tag]);
            let multiple = b.emit_res(OP_U_GREATER_THAN, boolean, &[last, one]);
            let direct = b.emit_res(OP_LOGICAL_AND, boolean, &[marked, multiple]);
            let direct = b.emit_res(OP_LOGICAL_AND, boolean, &[direct, extended]);
            let coarse = b.emit_res(OP_I_NOT_EQUAL, boolean, &[current, zero]);
            let redirect = b.emit_res(OP_LOGICAL_AND, boolean, &[direct, coarse]);
            let primary = b.emit_res(OP_SELECT, uint, &[redirect, last, current]);
            let dst = *ctx.child_secondary.get_or_insert_with(|| b.local_var_init(uint, zero));
            let slot = b.emit_res(OP_SELECT, uint, &[direct, last, zero]);
            b.store(dst, slot);
            ctx.write_vgpr(3, primary);
        }
        // The secondary dispatch switches on the source slot and writes
        // source + 1. Route only the complement of LOD0 to the final mesh.
        SECONDARY => {
            let Some(dst) = ctx.child_secondary else { return };
            let current = ctx.read_vgpr(3);
            let b = &mut ctx.b;
            let uint = b.ty_u32();
            let boolean = b.ty_bool();
            let zero = b.const_u32(0);
            let one = b.const_u32(1);
            let last = b.load(uint, dst);
            let direct = b.emit_res(OP_I_NOT_EQUAL, boolean, &[last, zero]);
            let first = b.emit_res(OP_I_EQUAL, boolean, &[current, zero]);
            let redirect = b.emit_res(OP_LOGICAL_AND, boolean, &[direct, first]);
            let source = b.emit_res(OP_I_SUB, uint, &[last, one]);
            let source = b.emit_res(OP_SELECT, uint, &[redirect, source, current]);
            ctx.write_vgpr(3, source);
        }
        ROOT => {
            let values = KEY.map(|i| ctx.read_vgpr(i));
            let b = &mut ctx.b;
            let uint = b.ty_u32();
            let zero = b.const_u32(0);
            let slots = *ctx
                .child_root
                .get_or_insert_with(|| std::array::from_fn(|_| b.local_var_init(uint, zero)));
            for (dst, val) in slots.into_iter().zip(values.into_iter().chain([zero])) {
                b.store(dst, val);
            }
        }
        COVERED => {
            let Some(vars) = ctx.child_root else { return };
            // Save before cmpx removes covered lanes. Some batches skip this
            // instruction entirely, leaving the initialized zero in place.
            let bit = ctx.read_vgpr(6);
            let active = ctx.exec_active();
            let b = &mut ctx.b;
            let uint = b.ty_u32();
            let zero = b.const_u32(0);
            let val = b.emit_res(OP_SELECT, uint, &[active, bit, zero]);
            b.store(vars[4], val);
        }
        WEIGHT | RAMP => {
            let Some(vars) = ctx.child_root else { return };
            let ramp = ctx.at as usize == RAMP;
            let reg = if ramp { 8 } else { 6 };
            let original = ctx.read_vgpr(reg);
            let squared = ramp.then(|| ctx.read_vgpr(11));
            let extended = super::tree::extended(ctx);
            let active = ctx.exec_active();
            let b = &mut ctx.b;
            let uint = b.ty_u32();
            let wide = b.ty_u64();
            let boolean = b.ty_bool();
            let zero = b.const_u32(0);
            let one = b.const_u32(1);
            let pc = b.push_constants_var();
            b.add_interface_var(pc);
            let ptr = b.ty_ptr(SC_PUSH_CONSTANT, uint);
            let [lo, hi] = [2, 3].map(|i| {
                let index = b.const_u32(super::TREE_FADE_WORD + i);
                let at = b.access_chain(ptr, pc, &[zero, index]);
                b.load(uint, at)
            });
            let has = b.emit_res(OP_BITWISE_OR, uint, &[lo, hi]);
            let has = b.emit_res(OP_I_NOT_EQUAL, boolean, &[has, zero]);
            // The near ramp runs for batches without a mask and for
            // set bits after exec is inverted. A clear bit uses the title's
            // separate far-only fallback. Only the later alpha override
            // requires an explicit linked-child coverage bit.
            let mut enabled = b.emit_res(OP_LOGICAL_AND, boolean, &[has, active]);
            enabled = b.emit_res(OP_LOGICAL_AND, boolean, &[enabled, extended]);
            if !ramp {
                let covered = b.load(uint, vars[4]);
                let covered = b.emit_res(OP_I_EQUAL, boolean, &[covered, one]);
                enabled = b.emit_res(OP_LOGICAL_AND, boolean, &[enabled, covered]);
            }
            let read = b.alloc_id();
            let end = b.alloc_id();
            let before = b.current_label();
            b.selection_merge(end);
            b.branch_cond(enabled, read, end);
            b.label(read);
            let key = [0, 1, 2, 3].map(|i| b.load(uint, vars[i]));
            let mut hash = zero;
            for (v, c) in key.into_iter().zip(CHILD_HASH) {
                let c = b.const_u32(c);
                let term = b.emit_res(OP_I_MUL, uint, &[v, c]);
                hash = b.emit_res(OP_BITWISE_XOR, uint, &[hash, term]);
            }
            let shift = b.const_u32(CHILD_SLOTS.leading_zeros() + 1);
            let first = b.emit_res(OP_SHIFT_RIGHT_LOGICAL, uint, &[hash, shift]);
            let step = b.emit_res(OP_BITWISE_OR, uint, &[hash, one]);
            let mask = b.const_u32(CHILD_SLOTS - 1);
            let stride = b.const_u32(ENTRY_BYTES);
            let eight = b.const_u32(8);
            let byte = b.const_u32(255);
            let base = ctx.pack_u64(lo, hi);
            let payload = super::tree::first_match(ctx, CHILD_PROBES, |ctx, i| {
                let b = &mut ctx.b;
                let i = b.const_u32(i);
                let delta = b.emit_res(OP_I_MUL, uint, &[step, i]);
                let index = b.emit_res(OP_I_ADD, uint, &[first, delta]);
                let index = b.emit_res(OP_BITWISE_AND, uint, &[index, mask]);
                let offset = b.emit_res(OP_I_MUL, uint, &[index, stride]);
                let offset = b.emit_res(OP_U_CONVERT, wide, &[offset]);
                let entry = b.emit_res(OP_I_ADD, wide, &[base, offset]);
                let mut hit = b.const_bool(true);
                let mut tag = zero;
                for (j, v) in key.into_iter().enumerate() {
                    let b = &mut ctx.b;
                    let delta = b.const_u64((j * 4) as u64);
                    let addr = b.emit_res(OP_I_ADD, wide, &[entry, delta]);
                    let raw = ctx.phys_load_u32(addr);
                    let b = &mut ctx.b;
                    let field = if j == 3 {
                        tag = raw;
                        b.emit_res(OP_SHIFT_RIGHT_LOGICAL, uint, &[raw, eight])
                    } else {
                        raw
                    };
                    let same = b.emit_res(OP_I_EQUAL, boolean, &[field, v]);
                    hit = b.emit_res(OP_LOGICAL_AND, boolean, &[hit, same]);
                }
                // Slot zero can hold either coverage or a cutoff alone.
                let delta = ctx.b.const_u64(16);
                let addr = ctx.b.emit_res(OP_I_ADD, wide, &[entry, delta]);
                let cutoff = ctx.phys_load_u32(addr);
                let b = &mut ctx.b;
                let occupied = b.emit_res(OP_BITWISE_OR, uint, &[tag, cutoff]);
                let empty = b.emit_res(OP_I_EQUAL, boolean, &[occupied, zero]);
                let value = if ramp {
                    cutoff
                } else {
                    b.emit_res(OP_BITWISE_AND, uint, &[tag, byte])
                };
                (hit, empty, value)
            });
            let b = &mut ctx.b;
            let float = b.ty_f32();
            let found = b.emit_res(OP_I_NOT_EQUAL, boolean, &[payload, zero]);
            let weight = if let Some(squared) = squared {
                let d2 = b.bitcast(float, squared);
                let d = b.glsl(float, GLSL_SQRT, &[d2]);
                let cutoff = b.bitcast(float, payload);
                let width = b.const_f32(super::tree::SPAN);
                let start = b.emit_res(OP_F_SUB, float, &[cutoff, width]);
                let delta = b.emit_res(OP_F_SUB, float, &[d, start]);
                let t = b.emit_res(OP_F_DIV, float, &[delta, width]);
                let lo = b.const_f32(0.);
                let hi = b.const_f32(1.);
                b.glsl(float, GLSL_F_CLAMP, &[t, lo, hi])
            } else {
                let inv = b.emit_res(OP_I_SUB, uint, &[byte, payload]);
                let inv = b.emit_res(OP_CONVERT_U_TO_F, float, &[inv]);
                let full = b.const_f32(255.);
                b.emit_res(OP_F_DIV, float, &[inv, full])
            };
            let bits = b.bitcast(uint, weight);
            let result = b.emit_res(OP_SELECT, uint, &[found, bits, original]);
            let from = b.current_label();
            b.branch(end);
            b.label(end);
            let merged = b.phi(uint, &[(original, before), (result, from)]);
            ctx.write_vgpr(reg, merged);
        }
        _ => {}
    }
}
