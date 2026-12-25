use super::builder::Builder;
use super::ops::*;

/// Dynamic `f32` bit patterns passed in the probe's input buffer so the host driver cannot
/// constant-fold away arithmetic flush-to-zero behavior.
pub const FTZ_PROBE_INPUTS: [u32; 17] = [
    0x0000_0001, //  0: +denorm (smallest positive subnormal)
    0x8000_0001, //  1: -denorm (smallest negative subnormal)
    0x007f_ffff, //  2: +max_denorm (largest positive subnormal)
    0x0080_0000, //  3: +min_norm (2^-126)
    0x8080_0000, //  4: -min_norm (-2^-126)
    0x0080_0001, //  5: +min_norm + 1 ulp
    0x0000_0000, //  6: +0.0
    0x8000_0000, //  7: -0.0
    0x3f80_0000, //  8: +1.0
    0x3f00_0000, //  9: +0.5
    0x7f80_0000, // 10: +Inf
    0x7f00_0000, // 11: 2^127
    0x7e96_7699, // 12: 1e38
    0xc2fe_0000, // 13: -127.0
    0x0000_0001, // 14: dynamic uniform bool flag (non-zero -> true)
    0x3f7f_ffff, // 15: +1.0 - 2^-24 (pre-rounding underflow boundary with min_norm)
    0xbf7f_ffff, // 16: -(1.0 - 2^-24)
];

pub const FTZ_PROBE_OUTPUTS: usize = 30;
pub const FTZ_PROBE_WORDS: usize = FTZ_PROBE_INPUTS.len() + FTZ_PROBE_OUTPUTS;

const CASE_NAMES: [&str; FTZ_PROBE_OUTPUTS] = [
    "add(+denorm, +0.0) == +0.0",
    "add(-denorm, -0.0) == -0.0",
    "add(+max_denorm, +max_denorm) == +0.0",
    "sub(min_norm+1ulp, min_norm) == +0.0",
    "mul(+denorm, dyn +1.0) == +0.0",
    "mul(-denorm, dyn +1.0) == -0.0",
    "mul(+denorm, +Inf) is NaN",
    "mul(min_norm, 0.5) == +0.0",
    "mul(-min_norm, 0.5) == -0.0",
    "fma(+denorm, 1e38, +0.0) == +0.0",
    "fma(min_norm, 0.5, +0.0) == +0.0",
    "fma(min_norm, 0.5, min_norm) == 1.5*min_norm",
    "mad(min_norm, 0.5, min_norm) == min_norm",
    "eq(+denorm, +0.0) == 1",
    "gt(+denorm, +0.0) == 0",
    "lt(-denorm, +0.0) == 0",
    "eq(+denorm, -denorm) == 1",
    "sqrt(+denorm) == +0.0",
    "rsq(+denorm) == +Inf",
    "div(+1.0, +max_denorm) == +Inf",
    "div(+1.0, 2^127) == +0.0",
    "exp2(-127.0) == +0.0",
    "ldexp(min_norm, -1) == +0.0",
    "ldexp(+max_denorm, 10) == +0.0",
    "mul(+denorm, select(u, lit +1.0, lit +2.0)) == +0.0",
    "add(+denorm, select(u, lit +0.0, lit +2.0)) == +0.0",
    "mul(1-2^-24, min_norm) == +0.0 (pre-rounding FTZ)",
    "mul(-(1-2^-24), min_norm) == -0.0 (pre-rounding FTZ)",
    "fma(1-2^-24, min_norm, +0.0) == +0.0 (pre-rounding FTZ)",
    "mad(1-2^-24, min_norm, min_norm) == min_norm (pre-rounding FTZ)",
];

/// Emits a 1-invocation compute shader (no `DenormFlushToZero` execution mode) that takes a 64-bit
/// `PhysicalStorageBuffer` base address in a 2-word (8-byte) push constant block `pc[0..2]`, loads
/// `FTZ_PROBE_INPUTS` from words `0..FTZ_PROBE_INPUTS.len()`, and stores the `FTZ_PROBE_OUTPUTS`
/// arithmetic/comparison probe results into words `FTZ_PROBE_INPUTS.len()..FTZ_PROBE_WORDS`.
pub fn ftz_probe_spirv() -> Vec<u32> {
    let mut b = Builder::new(EXEC_MODEL_GL_COMPUTE, "main");
    b.add_execution_mode(EXEC_MODE_LOCAL_SIZE, &[1, 1, 1]);

    let u32_ty = b.ty_u32();
    let i32_ty = b.ty_i32();
    let u64_ty = b.ty_u64();
    let f32_ty = b.ty_f32();
    let bool_ty = b.ty_bool();

    // Declare a 2-word (8-byte) push constant block matching the probe's 8-byte pipeline layout
    // range (VUID-VkComputePipelineCreateInfo-layout-10069).
    let pc_var = b.push_constants_var_len(2);
    b.add_interface_var(pc_var);
    let pc_ptr_ty = b.ty_ptr(SC_PUSH_CONSTANT, u32_ty);
    let blk_ty = b.ty_phys_buf_block(u32_ty, 4);
    let blk_ptr_ty = b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, blk_ty);
    let elem_ptr_ty = b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, u32_ty);

    let entry = b.alloc_id();

    let c0 = b.const_u32(0);
    let c1 = b.const_u32(1);
    let p_lo = b.access_chain(pc_ptr_ty, pc_var, &[c0, c0]);
    let p_hi = b.access_chain(pc_ptr_ty, pc_var, &[c0, c1]);
    let lo = b.load(u32_ty, p_lo);
    let hi = b.load(u32_ty, p_hi);
    let lo64 = b.emit_res(OP_U_CONVERT, u64_ty, &[lo]);
    let hi64 = b.emit_res(OP_U_CONVERT, u64_ty, &[hi]);
    let c32 = b.const_u32(32);
    let hi_sh = b.emit_res(OP_SHIFT_LEFT_LOGICAL, u64_ty, &[hi64, c32]);
    let base = b.emit_res(OP_BITWISE_OR, u64_ty, &[lo64, hi_sh]);

    let load_u = |b: &mut Builder, idx: usize| -> u32 {
        let off = b.const_u64((idx * 4) as u64);
        let addr = b.emit_res(OP_I_ADD, u64_ty, &[base, off]);
        let blk_ptr = b.emit_res(OP_CONVERT_U_TO_PTR, blk_ptr_ty, &[addr]);
        let ptr = b.access_chain(elem_ptr_ty, blk_ptr, &[c0]);
        b.load_aligned(u32_ty, ptr, 4)
    };
    let load_f = |b: &mut Builder, idx: usize| -> u32 {
        let bits = load_u(b, idx);
        b.bitcast(f32_ty, bits)
    };

    let p_den = load_f(&mut b, 0);
    let n_den = load_f(&mut b, 1);
    let max_den = load_f(&mut b, 2);
    let p_min = load_f(&mut b, 3);
    let n_min = load_f(&mut b, 4);
    let min_p1 = load_f(&mut b, 5);
    let p_zero = load_f(&mut b, 6);
    let n_zero = load_f(&mut b, 7);
    let p_one = load_f(&mut b, 8);
    let half = load_f(&mut b, 9);
    let p_inf = load_f(&mut b, 10);
    let p_2e127 = load_f(&mut b, 11);
    let big = load_f(&mut b, 12);
    let n_127 = load_f(&mut b, 13);
    let u_flag_word = load_u(&mut b, 14);
    let u_flag = b.emit_res(OP_I_NOT_EQUAL, bool_ty, &[u_flag_word, c0]);
    let p_below1 = load_f(&mut b, 15);
    let n_below1 = load_f(&mut b, 16);

    let out0 = b.emit_res(OP_F_ADD, f32_ty, &[p_den, p_zero]);
    let out1 = b.emit_res(OP_F_ADD, f32_ty, &[n_den, n_zero]);
    let out2 = b.emit_res(OP_F_ADD, f32_ty, &[max_den, max_den]);
    let out3 = b.emit_res(OP_F_SUB, f32_ty, &[min_p1, p_min]);
    let out4 = b.emit_res(OP_F_MUL, f32_ty, &[p_den, p_one]);
    let out5 = b.emit_res(OP_F_MUL, f32_ty, &[n_den, p_one]);
    let out6 = b.emit_res(OP_F_MUL, f32_ty, &[p_den, p_inf]);
    let out7 = b.emit_res(OP_F_MUL, f32_ty, &[p_min, half]);
    let out8 = b.emit_res(OP_F_MUL, f32_ty, &[n_min, half]);
    let out9 = b.glsl(f32_ty, GLSL_FMA, &[p_den, big, p_zero]);
    let out10 = b.glsl(f32_ty, GLSL_FMA, &[p_min, half, p_zero]);
    let out11 = b.glsl(f32_ty, GLSL_FMA, &[p_min, half, p_min]);
    let mad_prod = b.emit_res(OP_F_MUL, f32_ty, &[p_min, half]);
    let out12 = b.emit_res(OP_F_ADD, f32_ty, &[mad_prod, p_min]);

    let b13 = b.emit_res(OP_F_ORD_EQUAL, bool_ty, &[p_den, p_zero]);
    let b14 = b.emit_res(OP_F_ORD_GREATER_THAN, bool_ty, &[p_den, p_zero]);
    let b15 = b.emit_res(OP_F_ORD_LESS_THAN, bool_ty, &[n_den, p_zero]);
    let b16 = b.emit_res(OP_F_ORD_EQUAL, bool_ty, &[p_den, n_den]);
    let out13 = b.select(u32_ty, b13, c1, c0);
    let out14 = b.select(u32_ty, b14, c1, c0);
    let out15 = b.select(u32_ty, b15, c1, c0);
    let out16 = b.select(u32_ty, b16, c1, c0);

    let out17 = b.glsl(f32_ty, GLSL_SQRT, &[p_den]);
    let out18 = b.glsl(f32_ty, GLSL_INVERSE_SQRT, &[p_den]);
    let out19 = b.emit_res(OP_F_DIV, f32_ty, &[p_one, max_den]);
    let out20 = b.emit_res(OP_F_DIV, f32_ty, &[p_one, p_2e127]);
    let out21 = b.glsl(f32_ty, GLSL_EXP2, &[n_127]);
    let neg1 = b.const_i32(-1);
    let pos10 = b.const_i32(10);
    let out22 = b.glsl(f32_ty, GLSL_LDEXP, &[p_min, neg1]);
    let out23 = b.glsl(f32_ty, GLSL_LDEXP, &[max_den, pos10]);
    let lit_0 = b.const_f32(0.0);
    let lit_1 = b.const_f32(1.0);
    let lit_2 = b.const_f32(2.0);
    let sel_1_or_2 = b.select(f32_ty, u_flag, lit_1, lit_2);
    let sel_0_or_2 = b.select(f32_ty, u_flag, lit_0, lit_2);
    let out24 = b.emit_res(OP_F_MUL, f32_ty, &[p_den, sel_1_or_2]);
    let out25 = b.emit_res(OP_F_ADD, f32_ty, &[p_den, sel_0_or_2]);
    let out26 = b.emit_res(OP_F_MUL, f32_ty, &[p_below1, p_min]);
    let out27 = b.emit_res(OP_F_MUL, f32_ty, &[n_below1, p_min]);
    let out28 = b.glsl(f32_ty, GLSL_FMA, &[p_below1, p_min, p_zero]);
    let mad_pre = b.emit_res(OP_F_MUL, f32_ty, &[p_below1, p_min]);
    let out29 = b.emit_res(OP_F_ADD, f32_ty, &[mad_pre, p_min]);

    let results_u32 = [
        b.bitcast(u32_ty, out0),
        b.bitcast(u32_ty, out1),
        b.bitcast(u32_ty, out2),
        b.bitcast(u32_ty, out3),
        b.bitcast(u32_ty, out4),
        b.bitcast(u32_ty, out5),
        b.bitcast(u32_ty, out6),
        b.bitcast(u32_ty, out7),
        b.bitcast(u32_ty, out8),
        b.bitcast(u32_ty, out9),
        b.bitcast(u32_ty, out10),
        b.bitcast(u32_ty, out11),
        b.bitcast(u32_ty, out12),
        out13,
        out14,
        out15,
        out16,
        b.bitcast(u32_ty, out17),
        b.bitcast(u32_ty, out18),
        b.bitcast(u32_ty, out19),
        b.bitcast(u32_ty, out20),
        b.bitcast(u32_ty, out21),
        b.bitcast(u32_ty, out22),
        b.bitcast(u32_ty, out23),
        b.bitcast(u32_ty, out24),
        b.bitcast(u32_ty, out25),
        b.bitcast(u32_ty, out26),
        b.bitcast(u32_ty, out27),
        b.bitcast(u32_ty, out28),
        b.bitcast(u32_ty, out29),
    ];
    let _ = i32_ty;

    for (i, &val) in results_u32.iter().enumerate() {
        let word_idx = FTZ_PROBE_INPUTS.len() + i;
        let off = b.const_u64((word_idx * 4) as u64);
        let addr = b.emit_res(OP_I_ADD, u64_ty, &[base, off]);
        let blk_ptr = b.emit_res(OP_CONVERT_U_TO_PTR, blk_ptr_ty, &[addr]);
        let ptr = b.access_chain(elem_ptr_ty, blk_ptr, &[c0]);
        b.store_aligned(ptr, val, 4);
    }

    b.emit(OP_RETURN, &[]);
    b.finish(entry)
}

pub fn ftz_probe_failures(outputs: &[u32]) -> Vec<(&'static str, u32)> {
    if outputs.len() < FTZ_PROBE_OUTPUTS {
        return vec![("truncated probe output", outputs.len() as u32)];
    }
    let checks: [(usize, fn(u32) -> bool); FTZ_PROBE_OUTPUTS] = [
        (0, |x| x == 0x0000_0000),
        (1, |x| x == 0x8000_0000),
        (2, |x| x == 0x0000_0000),
        (3, |x| x == 0x0000_0000),
        (4, |x| x == 0x0000_0000),
        (5, |x| x == 0x8000_0000),
        (6, |x| (x & 0x7fff_ffff) > 0x7f80_0000),
        (7, |x| x == 0x0000_0000),
        (8, |x| x == 0x8000_0000),
        (9, |x| x == 0x0000_0000),
        (10, |x| x == 0x0000_0000),
        (11, |x| x == 0x00c0_0000),
        (12, |x| x == 0x0080_0000),
        (13, |x| x == 1),
        (14, |x| x == 0),
        (15, |x| x == 0),
        (16, |x| x == 1),
        (17, |x| x == 0x0000_0000),
        (18, |x| x == 0x7f80_0000),
        (19, |x| x == 0x7f80_0000),
        (20, |x| x == 0x0000_0000),
        (21, |x| x == 0x0000_0000),
        (22, |x| x == 0x0000_0000),
        (23, |x| x == 0x0000_0000),
        (24, |x| x == 0x0000_0000),
        (25, |x| x == 0x0000_0000),
        (26, |x| x == 0x0000_0000),
        (27, |x| x == 0x8000_0000),
        (28, |x| x == 0x0000_0000),
        (29, |x| x == 0x0080_0000),
    ];
    let mut bad = Vec::new();
    for (idx, ok) in checks {
        if !ok(outputs[idx]) {
            bad.push((CASE_NAMES[idx], outputs[idx]));
        }
    }
    bad
}
