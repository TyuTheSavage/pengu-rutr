use std::collections::HashMap;

use crate::harness::asm::{Arg, Mods, assemble, program};
use crate::harness::instructions::{Reference, Runs, Start};

use super::super::ops::*;
use super::super::{DenormIndependence, ShaderOptions, Target, translate_gfx10_to_spirv};
use super::{asm, assert_spirv_valid, eval_spirv_lane0, spirv_insts, v_mov, words_to_bytes};

const IN: u64 = 0x1000_0000;
const OUT: u64 = 0x2000_0000;

/// The RTX 4060 Ti's facts (driver 620.85.02): no `DenormFlushToZero` for f32.
pub(super) fn nvidia() -> Target {
    Target {
        flushes_f32_denormals: false,
        keeps_f32_denormals: false,
        denorm_independence: DenormIndependence::All,
        nvidia_shapes: true,
        turns: false,
        log2: false,
        ..Target::default()
    }
}

fn op(name: &str, srcs: usize, mods: Mods) -> Vec<u32> {
    let sources: Vec<Arg> = (1..=srcs as u8).map(Arg::V).collect();
    assemble(name, Some(Arg::V(0)), &sources, mods).unwrap()
}

fn module(inputs: &[u32], first: u8, ops: &[Vec<u32>], loaded: bool, target: Target) -> Vec<u32> {
    module_in(inputs, first, ops, loaded, target, false)
}

fn module_in(inputs: &[u32], first: u8, ops: &[Vec<u32>], loaded: bool, target: Target, wave64: bool) -> Vec<u32> {
    let words = unvalidated_module_in(inputs, first, ops, loaded, target, wave64);
    assert_spirv_valid(&words_to_bytes(&words));
    words
}

fn unvalidated_module_in(inputs: &[u32], first: u8, ops: &[Vec<u32>], loaded: bool, target: Target, wave64: bool) -> Vec<u32> {
    let mut insns = Vec::new();
    if loaded {
        insns.extend([v_mov(6, IN as u32), v_mov(7, (IN >> 32) as u32)]);
        for k in 0..inputs.len() as u32 {
            // global_load_dword v[first + k], v[6:7], off offset:4k
            insns.push(vec![0xdc30_8000 | (4 * k), (u32::from(first) + k) << 24 | 0x7d << 16 | 6]);
        }
    } else {
        insns.extend(inputs.iter().enumerate().map(|(k, &x)| v_mov(first + k as u8, x)));
    }
    insns.extend(ops.iter().cloned());
    insns.extend([v_mov(6, OUT as u32), v_mov(7, (OUT >> 32) as u32)]);
    // global_store_dword v[6:7], v0, off
    insns.push(vec![0xdc70_8000, 0x007d_0006]);
    let lanes = if wave64 { 64 } else { 32 };
    let opts = ShaderOptions { wave64, workgroup_size: [lanes, 1, 1], target, ..ShaderOptions::default() };
    translate_gfx10_to_spirv(&program(&insns), &opts).unwrap().words
}

fn memory(inputs: &[u32]) -> HashMap<u64, u32> {
    inputs.iter().enumerate().map(|(k, &x)| (IN + 4 * k as u64, x)).collect()
}

fn stored(words: &[u32], inputs: &[u32]) -> u32 {
    let mut mem = memory(inputs);
    eval_spirv_lane0(words, &mut mem);
    mem[&OUT]
}

fn model(inputs: &[u32], first: u8, ops: &[Vec<u32>]) -> u32 {
    let v = inputs.iter().enumerate().map(|(k, &x)| (first + k as u8, [x; 64])).collect();
    Reference.run(&program(ops), &Start { v, ..Start::default() }).unwrap().v[0][0]
}

pub(super) fn agrees(what: &str, inputs: &[u32], first: u8, ops: &[Vec<u32>], target: Target) {
    let want = model(inputs, first, ops);
    for loaded in [true, false] {
        let got = stored(&module(inputs, first, ops, loaded, target), inputs);
        assert_same(what, inputs, loaded, got, want);
    }
}

fn same(got: u32, want: u32) -> bool {
    got == want || f32::from_bits(got).is_nan() && f32::from_bits(want).is_nan()
}

fn assert_same(what: &str, inputs: &[u32], loaded: bool, got: u32, want: u32) {
    assert!(same(got, want), "{what} {inputs:08x?} (loaded {loaded}): translated {got:#010x}, interpreter {want:#010x}");
}

fn declares_flush(words: &[u32]) -> bool {
    let insts = spirv_insts(words);
    let mode = insts.iter().any(|&(op, a)| op == OP_EXECUTION_MODE && a[1] == EXEC_MODE_DENORM_FLUSH_TO_ZERO && a[2] == 32);
    let cap = insts.iter().any(|&(op, a)| op == OP_CAPABILITY && a[0] == CAP_DENORM_FLUSH_TO_ZERO);
    assert_eq!(mode, cap, "the mode and its capability go together");
    mode
}

type Row = (String, Vec<u32>, u8, Vec<Vec<u32>>, Target);

fn single(name: &str, inputs: &[u32], srcs: usize, mods: Mods) -> Row {
    (name.to_string(), inputs.to_vec(), 1, vec![op(name, srcs, mods)], nvidia())
}

fn sourced(name: &str, inputs: [u32; 3]) -> Row {
    let (inputs, first, code) = three_sources(name, inputs);
    (name.to_string(), inputs, first, vec![code], nvidia())
}

#[test]
fn the_card_rows_with_denormals_follow_the_interpreter_on_a_host_that_cannot_flush() {
    let cases: &[(&str, &[u32])] = &[
        // No +0 against -0 after the flush: which of the two a host's min or max gives is its own.
        ("v_min_f32", &[0x0000_0001, 0x3f80_0000]),
        ("v_max_f32", &[0x807f_ffff, 0xbf80_0000]),
        ("v_min3_f32", &[0x0000_0001, 0x3f80_0000, 0x4000_0000]),
        ("v_max3_f32", &[0x807f_ffff, 0xbf80_0000, 0xc000_0000]),
        ("v_med3_f32", &[0xbf80_0000, 0x3eff_ffff, 0x0040_0000]),
        ("v_floor_f32", &[0x807f_ffff]),
        ("v_ceil_f32", &[0x0000_0001]),
        ("v_fract_f32", &[0x807f_ffff]),
        ("v_mul_f32", &[0x1e80_0000, 0x2000_0000]),
        ("v_add_f32", &[0x0040_0000, 0x8000_0000]),
        ("v_add_f32", &[0x0080_0001, 0x8080_0000]),
        ("v_sub_f32", &[0x0080_0001, 0x0080_0000]),
        ("v_subrev_f32", &[0x0080_0000, 0x0080_0001]),
        ("v_fma_f32", &[0x3fc0_0000, 0x0080_0000, 0x8080_0000]),
        ("v_cvt_flr_i32_f32", &[0x8000_0001]),
        ("v_mov_b32", &[0x0000_0001]),
    ];
    assert!(!declares_flush(&module(cases[0].1, 1, &[op(cases[0].0, 2, Mods::default())], true, nvidia())));
    let plain = Mods::default();
    let omod = |omod: u8| Mods { omod, ..Mods::default() };
    let v = Arg::V;
    let mut rows: Vec<Row> = cases.iter().map(|&(name, inputs)| single(name, inputs, inputs.len(), plain)).collect();
    rows.push((
        "v_cmp_eq_f32".to_string(),
        vec![0x8000_0001, 0x0000_0000],
        1,
        vec![
            asm("v_cmp_eq_f32", None, &[v(1), v(2)]),
            asm("v_cndmask_b32", Some(v(0)), &[Arg::Code(128), Arg::Code(129), Arg::S(106)]),
        ],
        nvidia(),
    ));
    for x in [
        0x3f7f_ffff, 0x3f80_0001, 0x3f7f_0000, 0x3f80_1000, 0x3f80_0000,
        0x3f35_04f3, 0x3f35_04f4, 0x3fb5_04f3, 0x3fb5_04f4,
        0x3f00_0000, 0x4000_0000, 0x4002_1186, 0x4049_0fdb, 0x0080_0000, 0x7f7f_ffff, 0x2f80_0123,
        0x0000_0001, 0x807f_ffff, 0x0000_0000, 0x8000_0000, 0xbf80_0000, 0xff80_0000, 0x7f80_0000, 0x7fc0_0000,
    ] {
        rows.push(single("v_log_f32", &[x], 1, plain));
    }
    for (name, inputs) in [
        ("ds_min_f32", [0x0000_0001, 0x3f80_0000, 0]),
        ("ds_min_f32", [0x3f80_0000, 0x0000_0001, 0]),
        ("ds_max_f32", [0x807f_ffff, 0xbf80_0000, 0]),
        ("ds_max_f32", [0xbf80_0000, 0x807f_ffff, 0]),
    ] {
        let ops = vec![
            asm("ds_write_b32", None, &[v(3), v(1)]),
            asm(name, None, &[v(3), v(2)]),
            asm("ds_read_b32", Some(v(0)), &[v(3)]),
        ];
        rows.push((name.to_string(), inputs.to_vec(), 1, ops, nvidia()));
    }
    for inputs in [
        [0x007f_ffff, 0x8000_0001, 0],
        [0x3f80_0000, 0x4000_0000, 0x0000_0001],
        [0x4000_0000, 0x3f80_0000, 0x0000_0001],
        [0xbf80_0000, 0xc000_0000, 0x8000_0001],
        [0x0000_0003, 0x8000_0002, 0x0000_0001],
        [0x0000_0001, 0x0000_0001, 0x8000_0002],
        [0x0000_0003, 0x3f80_0000, 0x0000_0000],
    ] {
        for name in ["v_cubeid_f32", "v_cubesc_f32", "v_cubetc_f32", "v_cubema_f32"] {
            rows.push(single(name, &inputs, 3, plain));
        }
    }
    for name in ["v_cubesc_f32", "v_cubetc_f32"] {
        rows.push(single(name, &[0x0000_0003, 0x3f80_0000, 0x0000_0000], 3, omod(1)));
    }
    for inputs in [[0x007f_ffff, 0x0080_0000, 0x3f80_0000], [0x0080_0000, 0x1e80_0000, 0x2000_0000]] {
        for name in ["v_mac_f32", "v_fmac_f32"] {
            rows.push((name.to_string(), inputs.to_vec(), 0, vec![op(name, 2, plain)], nvidia()));
        }
    }
    for name in ["v_mad_f32", "v_fma_f32"] {
        rows.push(single(name, &[0x1e80_0000, 0x2000_0000, 0x0080_0000], 3, plain));
    }
    for (inputs, mods) in [
        ([0x0080_0000, 0x3f00_0000], Mods { omod: 1, ..Mods::default() }),
        ([0x0080_0000, 0x3f80_0000], Mods { omod: 3, ..Mods::default() }),
        ([0x9e80_0000, 0x2000_0000], Mods { clamp: true, ..Mods::default() }),
        ([0x0040_0000, 0x3f80_0000], Mods { abs: 1, neg: 2, ..Mods::default() }),
        // abs before neg on one source: -|a| * -b is positive and rounds to FLT_MIN from below.
        ([0xbf7f_ffff, 0x0080_0000], Mods { abs: 1, neg: 3, ..Mods::default() }),
        ([0x00ff_ffff, 0x3f80_0000], Mods { omod: 3, ..Mods::default() }),
        ([0x80ff_ffff, 0x3f80_0000], Mods { omod: 3, ..Mods::default() }),
        ([0x0100_0000, 0x3f80_0000], Mods { omod: 3, ..Mods::default() }),
    ] {
        rows.push(single("v_mul_f32", &inputs, 2, mods));
    }
    for k in 1..=3 {
        for name in ["v_min_f32", "v_max_f32", "v_add_f32"] {
            rows.push(single(name, &[0x807f_ffff, 0x8000_0000], 2, omod(k)));
        }
    }
    let mix = asm("v_fma_mix_f32", Some(v(0)), &[v(1), v(2), v(3)]);
    for inputs in [[1, 0x7f7f_ffff, 0], [0x9e80_0000, 0x2000_0000, 0]] {
        rows.push(("v_fma_mix_f32".to_string(), inputs.to_vec(), 1, vec![mix.clone()], nvidia()));
    }
    let mods = Mods { clamp: true, opsel_hi: 0b110, opsel: 0b100, ..Mods::default() };
    let mix = assemble("v_fma_mix_f32", Some(v(0)), &[v(1), v(2), v(2)], mods).unwrap();
    rows.push(("v_fma_mix_f32".to_string(), vec![0x8000_0000, 0x8000_3c00], 1, vec![mix], Target { partial_hw_f32_flush: true, ..nvidia() }));
    for input in [0x8080_0000, 0x7fc0_1234, 0x7f80_0000] {
        for target in [nvidia(), Target::default()] {
            rows.push(("v_fract_f32".to_string(), vec![input], 1, vec![op("v_fract_f32", 1, plain)], target));
        }
    }
    rows.push((
        "a flush in one arm".to_string(),
        vec![0x0000_0001],
        1,
        vec![vec![0xbf06_8000], vec![0xbf85_0001], asm("v_add_f32", Some(v(2)), &[v(1), v(1)]), asm("v_mul_f32", Some(v(0)), &[v(1), v(1)])],
        nvidia(),
    ));
    for inputs in [
        [0x3f7f_ffff, 0x0080_0000],
        [0xbf7f_ffff, 0x0080_0000],
        [0x3f80_0000, 0x0080_0000],
        [0x0000_0000, 0x0080_0000],
        [0x8000_0000, 0x7f80_0000],
        [0x7fc0_0000, 0x0080_0000],
        [0x7f80_0000, 0x0080_0000],
        [0x3f40_0000, 0x00c0_0000],
        [0x3ec0_0000, 0x00c0_0000],
        // A denormal factor flushes first: unflushed, 2^-127 * 2 is exactly FLT_MIN.
        [0x0040_0000, 0x4000_0000],
    ] {
        // The legacy form's abs of a NaN is the host's.
        let names: &[&str] = if inputs[0] == 0x7fc0_0000 { &["v_mul_f32"] } else { &["v_mul_f32", "v_mul_legacy_f32"] };
        for &name in names {
            rows.push(single(name, &inputs, 2, plain));
        }
    }
    for (name, srcs, inputs) in [("v_mul_f32", 2, &[0x3f7f_ffff, 0x0080_0000][..]), ("v_fma_f32", 3, &[0x3f7f_ffff, 0x0080_0000, 0][..])] {
        let ops = vec![
            asm("v_add_f32", Some(v(4)), &[v(2), v(2)]),
            op(name, srcs, plain),
            asm("v_add_f32", Some(v(0)), &[v(0), v(4)]),
        ];
        rows.push((format!("{name} then v_add_f32"), inputs.to_vec(), 1, ops, nvidia()));
    }
    for inputs in [
        [0xbf7f_ffff, 0x0080_0000, 0],
        [0x3f7f_ffff, 0x0080_0000, 0x8000_0000],
        [0x3f7f_ffff, 0x0080_0000, 0x0080_0000],
        [0x3f40_0000, 0x00c0_0000, 0],
        [0x3ec0_0000, 0x00c0_0000, 0x0080_0000],
        // -0 + -0 is the only sum that is -0: it shows the product settled to -0.
        [0xbf7f_ffff, 0x0080_0000, 0x8000_0000],
    ] {
        for name in ["v_mad_f32", "v_mac_f32", "v_madmk_f32", "v_madak_f32"] {
            rows.push(sourced(name, inputs));
        }
    }
    for inputs in [
        [0x3f7f_ffff, 0x0080_0000, 0],
        [0xbf7f_ffff, 0x0080_0000, 0x8000_0000],
        [0xb3a0_0000, 0x0100_0000, 0x0080_0001],
        [0x3f80_0000, 0x0080_0000, 0],
        // Below FLT_MIN by 2^-252, which the interpreter's double rounds away.
        [0x0080_0000, 0x0080_0000, 0x8080_0000],
        // Non-zero FastTwoSum `err` term (large |c| canceling near -FLT_MIN).
        [0x3f80_0001, 0x00ff_ffff, 0x8080_0001],
        // c = +-FLT_MIN with scaled product within half an f32 ulp of -+2^-52 (locks `c_is_four`).
        [0x927f_ffff, 0x1280_0001, 0x0080_0000],
        [0x127f_ffff, 0x1280_0001, 0x8080_0000],
        // Zero factor paired with 2^127 (`!ok`, must not leak poison through `OpSelect`).
        [0x7f00_0000, 0x0000_0000, 0x0080_0000],
    ] {
        for name in ["v_fma_f32", "v_fmac_f32", "v_fmamk_f32", "v_fmaak_f32", "v_fma_mix_f32", "v_mad_legacy_f32", "v_mac_legacy_f32"] {
            rows.push(sourced(name, inputs));
        }
    }
    for inputs in [
        [0x3fff_ffff, -127i32 as u32],
        [0xbfff_ffff, -127i32 as u32],
        [0x3f80_0000, -126i32 as u32],
        [0x3f80_0000, 0x8000_0000],
        [0x7f80_0000, 0x8000_0000],
        [0x0080_0000, 5],
    ] {
        rows.push(single("v_ldexp_f32", &inputs, 2, plain));
    }
    for input in [0x7e80_0001, 0xfe80_0001, 0x7f7f_ffff] {
        for name in ["v_rcp_f32", "v_rcp_iflag_f32"] {
            rows.push(single(name, &[input], 1, plain));
        }
    }
    for (what, inputs, first, ops, target) in &rows {
        agrees(what, inputs, *first, ops, *target);
    }
}

fn three_sources(name: &str, [a, b, c]: [u32; 3]) -> (Vec<u32>, u8, Vec<u32>) {
    let mut code = op(name, if name.contains("mac") || name.contains("mk") || name.contains("ak") { 2 } else { 3 }, Mods::default());
    match name {
        _ if name.contains("mac") => (vec![c, a, b], 0, code),
        _ if name.contains("mk") => {
            code.push(b);
            (vec![a, c], 1, code)
        }
        _ if name.contains("ak") => {
            code.push(c);
            (vec![a, b], 1, code)
        }
        _ => (vec![a, b, c], 1, code),
    }
}

#[test]
fn turns_sin_and_cos_stay_subnormal_free_across_small_exponents() {
    for name in ["v_sin_f32", "v_cos_f32"] {
        let code = [op(name, 1, Mods::default())];
        let words = module(&[0], 1, &code, true, nvidia());
        let mut samples = vec![
            0x0000_0000u32,
            0x8000_0000,
            0x0080_0000,
            0x00ff_ffff,
            0x1cf9_abe0,
            0x2500_0000,
            0x31ff_ffff,
            0x3200_0000,
            0x3200_0001,
            // Near rounding midpoints, even the first Horner correction changes the last bit.
            0x3dff_e336,
            0x3dfe_e097,
            0x3dff_f949,
            0x3e80_0000, // 0.25
            0x3e7f_ffff,
            0x3e80_0001,
            0x3f00_0000, // 0.5
        ];
        // Sweep every biased exponent 1..=130 across positive/negative and varied mantissas.
        for exp in 1u32..=130 {
            for mant in [0x0000_0000u32, 0x0000_0001, 0x003a_5c7e, 0x007f_ffff] {
                let bits = (exp << 23) | mant;
                samples.push(bits);
                samples.push(bits | 0x8000_0000);
            }
        }
        for bits in samples {
            let got = stored(&words, &[bits]);
            let want = model(&[bits], 1, &code);
            assert_eq!(got, want, "{name}({bits:#010x}): got {got:#010x}, want {want:#010x}");
        }
    }
}
