//! The packed tree culler uses a separate near test from the drawable LODs.
//! Keep its visibility, far fade and texture feedback intact. Only change
//! the dither byte handed to the billboard draw.
use super::lower::LoweringCtx;
use super::ops::*;

// One selected root generates up to eight keys around quantization edges.
// Dense forest at 5x exhausted 2^18 entries. Budget eight cells per
// child slot without increasing the number of GPU reads per lookup.
pub const PACKED_SLOTS: u32 = 1 << 19;
pub const PACKED_PROBES: u32 = 8;
pub const TREE_CULL: u32 = 0xb17d_add4;
pub const TREE_FADE_WORD: u32 = 50;
const _: () = assert!(TREE_FADE_WORD > super::SUN_BIAS_WORD + 1 && TREE_FADE_WORD + 3 < 64);

pub(crate) const ROOT: usize = 0x30c;
pub(crate) const NEAR: usize = 0x65c;
pub(crate) const DISTANCE: usize = 0x346c;
pub(crate) const PACK: usize = 0x35a0;

pub(crate) const KEY: [(u8, f32, f32, u32); 3] =
    [(2, 10., 131072., 0x9e37_79b9), (4, 10., 131072., 0x85eb_ca6b), (5, 20., 32768., 0xc2b2_ae35)];
pub(crate) const KEY_MOST: f32 = 262144.;
pub(crate) const SPAN: f32 = 20.;

pub fn tree_cull(id: u32, code: &[u8]) -> bool {
    id == TREE_CULL
        && code.len() == 19904
        && code[NEAR..NEAR + 4] == 0x1020_2110u32.to_le_bytes()
        && code[DISTANCE..DISTANCE + 4] == 0x560e_1034u32.to_le_bytes()
        && code[PACK..PACK + 4] == 0x7e0a_0ef9u32.to_le_bytes()
}

// The CPU fills the first free probe, including when relocating a key,
// and never deletes from a published table. A miss at an empty slot is
// therefore final. Return the payload on a full match, even if it is zero.
// Each lane skips the rest of the loads without leaving the outer shader.
pub(super) fn first_match(
    ctx: &mut LoweringCtx<'_>,
    count: u32,
    mut probe: impl FnMut(&mut LoweringCtx<'_>, u32) -> (u32, u32, u32),
) -> u32 {
    let uint = ctx.b.ty_u32();
    let boolean = ctx.b.ty_bool();
    let zero = ctx.b.const_u32(0);
    let mut exits = Vec::with_capacity(count as usize);
    let mut result = zero;
    for i in 0..count {
        let (hit, empty, value) = probe(ctx, i);
        let b = &mut ctx.b;
        result = b.emit_res(OP_SELECT, uint, &[hit, value, zero]);
        if i + 1 < count {
            let done = b.emit_res(OP_LOGICAL_OR, boolean, &[hit, empty]);
            let merge = b.alloc_id();
            let next = b.alloc_id();
            exits.push((merge, result, b.current_label()));
            b.selection_merge_lanes(merge);
            b.branch_cond(done, merge, next);
            b.label(next);
        }
    }
    let b = &mut ctx.b;
    for (merge, value, from) in exits.into_iter().rev() {
        let last = b.current_label();
        b.branch(merge);
        b.label(merge);
        result = b.phi(uint, &[(value, from), (result, last)]);
    }
    result
}

// Both cullers can outlive a live slider change. At stock distance even
// an authored negative zero must keep its original meaning.
pub(super) fn extended(ctx: &mut LoweringCtx<'_>) -> u32 {
    let b = &mut ctx.b;
    let uint = b.ty_u32();
    let float = b.ty_f32();
    let boolean = b.ty_bool();
    let zero = b.const_u32(0);
    let pc = b.push_constants_var();
    b.add_interface_var(pc);
    let ptr = b.ty_ptr(SC_PUSH_CONSTANT, uint);
    let word = b.const_u32(TREE_FADE_WORD);
    let at = b.access_chain(ptr, pc, &[zero, word]);
    let bits = b.load(uint, at);
    let scale = b.bitcast(float, bits);
    let one = b.const_f32(1.);
    b.emit_res(OP_F_ORD_GREATER_THAN, boolean, &[scale, one])
}

// Read the immutable list upload only when present. Check the full XYZ
// fingerprint at each probe, never just the bucket index.
fn selected(ctx: &mut LoweringCtx<'_>, var: u32) -> u32 {
    let extended = extended(ctx);
    let b = &mut ctx.b;
    let uint = b.ty_u32();
    let wide = b.ty_u64();
    let boolean = b.ty_bool();
    let zero = b.const_u32(0);
    let pc = b.push_constants_var();
    b.add_interface_var(pc);
    let ptr = b.ty_ptr(SC_PUSH_CONSTANT, uint);
    let [lo, hi] = [TREE_FADE_WORD + 2, TREE_FADE_WORD + 3].map(|index| {
        let word = b.const_u32(index);
        let at = b.access_chain(ptr, pc, &[zero, word]);
        b.load(uint, at)
    });
    let present = b.emit_res(OP_BITWISE_OR, uint, &[lo, hi]);
    let valid = b.emit_res(OP_I_NOT_EQUAL, boolean, &[present, zero]);
    let valid = b.emit_res(OP_LOGICAL_AND, boolean, &[valid, extended]);
    let read = b.alloc_id();
    let end = b.alloc_id();
    let before = b.current_label();

    b.selection_merge(end);
    b.branch_cond(valid, read, end);
    b.label(read);
    let key = b.load(uint, var);
    let shift = b.const_u32(PACKED_SLOTS.leading_zeros() + 1);
    let mut slot = b.emit_res(OP_SHIFT_RIGHT_LOGICAL, uint, &[key, shift]);
    let one = b.const_u32(1);
    let step = b.emit_res(OP_BITWISE_OR, uint, &[key, one]);
    let mask = b.const_u32(PACKED_SLOTS - 1);
    let base = ctx.pack_u64(lo, hi);
    let cutoff = first_match(ctx, PACKED_PROBES, |ctx, _| {
        let b = &mut ctx.b;
        let stride = b.const_u32(8);
        let offset = b.emit_res(OP_I_MUL, uint, &[slot, stride]);
        let offset = b.emit_res(OP_U_CONVERT, wide, &[offset]);
        let addr = b.emit_res(OP_I_ADD, wide, &[base, offset]);
        let found = ctx.phys_load_u32(addr);
        let b = &mut ctx.b;
        let equal = b.emit_res(OP_I_EQUAL, boolean, &[key, found]);
        let delta = b.const_u64(4);
        let at = b.emit_res(OP_I_ADD, wide, &[addr, delta]);
        let value = ctx.phys_load_u32(at);
        let b = &mut ctx.b;
        let empty = b.emit_res(OP_I_EQUAL, boolean, &[found, zero]);
        let next = b.emit_res(OP_I_ADD, uint, &[slot, step]);
        slot = b.emit_res(OP_BITWISE_AND, uint, &[next, mask]);
        (equal, empty, value)
    });
    let b = &mut ctx.b;
    let nonzero = b.emit_res(OP_I_NOT_EQUAL, boolean, &[key, zero]);
    let hit = b.emit_res(OP_SELECT, uint, &[nonzero, cutoff, zero]);
    let from = b.current_label();
    b.branch(end);
    b.label(end);
    b.phi(uint, &[(zero, before), (hit, from)])
}

pub(super) fn fade(ctx: &mut LoweringCtx<'_>) {
    match ctx.at as usize {
        ROOT => {
            // Match tree_visibility before the bounds offset is applied.
            let xyz = KEY.map(|(reg, scale, bias, factor)| (ctx.read_vgpr(reg), scale, bias, factor));
            let b = &mut ctx.b;
            let uint = b.ty_u32();
            let float = b.ty_f32();
            let zero = b.const_u32(0);
            let hi = b.const_f32(KEY_MOST);
            let lo = b.const_f32(0.);
            let [x, y, z] = xyz.map(|(v, scale, bias, factor)| {
                let v = b.bitcast(float, v);
                let scale = b.const_f32(scale);
                let bias = b.const_f32(bias);
                let factor = b.const_u32(factor);
                let v = b.emit_res(OP_F_MUL, float, &[v, scale]);
                let v = b.emit_res(OP_F_ADD, float, &[v, bias]);
                let v = b.glsl(float, GLSL_F_CLAMP, &[v, lo, hi]);
                let v = b.emit_res(OP_CONVERT_F_TO_U, uint, &[v]);
                b.emit_res(OP_I_MUL, uint, &[v, factor])
            });
            let xy = b.emit_res(OP_BITWISE_XOR, uint, &[x, y]);
            let key = b.emit_res(OP_BITWISE_XOR, uint, &[xy, z]);
            let var = *ctx
                .tree_key
                .get_or_insert_with(|| b.local_var_init(uint, zero));
            b.store(var, key);
        }
        NEAR => {
            // Match before the near reject. Preserve early feedback, including
            // when the live view is zoomed farther than the fixed mesh end.
            let Some(root) = ctx.tree_key else { return };
            let cutoff = selected(ctx, root);
            let old = ctx.read_vgpr(16);
            let b = &mut ctx.b;
            let uint = b.ty_u32();
            let zero = b.const_u32(0);
            let var = *ctx
                .tree_near
                .get_or_insert_with(|| b.local_var_init(uint, zero));
            b.store(var, cutoff);
            let float = b.ty_f32();
            let boolean = b.ty_bool();
            let hit = b.emit_res(OP_I_NOT_EQUAL, boolean, &[cutoff, zero]);
            let end = b.bitcast(float, cutoff);
            let span = b.const_f32(SPAN);
            let start = b.emit_res(OP_F_SUB, float, &[end, span]);
            let stock = b.bitcast(float, old);
            let near = b.glsl(float, GLSL_F_MIN, &[start, stock]);
            let bits = b.bitcast(uint, near);
            let result = b.emit_res(OP_SELECT, uint, &[hit, bits, old]);
            ctx.write_vgpr(16, result);
        }
        DISTANCE => {
            let Some(var) = ctx.tree_near else { return };
            let distance = ctx.read_vgpr(21);
            let b = &mut ctx.b;
            let uint = b.ty_u32();
            let float = b.ty_f32();
            let boolean = b.ty_bool();
            let zero = b.const_u32(0);
            let cutoff = b.load(uint, var);
            let enabled = b.emit_res(OP_I_NOT_EQUAL, boolean, &[cutoff, zero]);
            let end = b.bitcast(float, cutoff);
            let distance = b.bitcast(float, distance);
            let span = b.const_f32(SPAN);
            let f0 = b.const_f32(0.);
            let f1 = b.const_f32(1.);
            let remaining = b.emit_res(OP_F_SUB, float, &[end, distance]);
            let ramp = b.emit_res(OP_F_DIV, float, &[remaining, span]);
            let t = b.glsl(float, GLSL_F_CLAMP, &[ramp, f0, f1]);
            let square = b.emit_res(OP_F_MUL, float, &[t, t]);
            let twice = b.emit_res(OP_F_ADD, float, &[t, t]);
            let three = b.const_f32(3.0);
            let slope = b.emit_res(OP_F_SUB, float, &[three, twice]);
            let fade = b.emit_res(OP_F_MUL, float, &[square, slope]);
            let scaled = b.const_f32(255.0);
            let value = b.emit_res(OP_F_MUL, float, &[fade, scaled]);
            let bits = b.bitcast(uint, value);
            let result = b.emit_res(OP_SELECT, uint, &[enabled, bits, zero]);
            b.store(var, result);
        }
        PACK => {
            // The pixel shader uses 1 - byte/255. Never undo a stronger
            // fade already applied by the title, or touch the other bytes.
            if ctx.tree_key.is_none() {
                return;
            }
            let Some(var) = ctx.tree_near else { return };
            let original = ctx.read_vgpr(5);
            let extended = extended(ctx);
            let b = &mut ctx.b;
            let uint = b.ty_u32();
            let float = b.ty_f32();
            let boolean = b.ty_bool();
            let bits = b.load(uint, var);
            let near = b.bitcast(float, bits);
            let stock = b.bitcast(float, original);
            let stronger = b.emit_res(OP_F_ORD_GREATER_THAN, boolean, &[near, stock]);
            let stronger = b.emit_res(OP_LOGICAL_AND, boolean, &[stronger, extended]);
            let value = b.emit_res(OP_SELECT, uint, &[stronger, bits, original]);
            ctx.write_vgpr(5, value);
        }
        _ => {}
    }
}
