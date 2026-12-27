use pengvin_shader::harness::asm::{DWORD, Mods, Sdwa};
use pengvin_shader::native::PS_INPUT_FP16;
use pengvin_shader::spirv::{HashedPixelReads, MeshTopology};
use pengvin_shader::{ResourceType, RootType, ShaderOptions, ShaderStage, UsedResource};

use crate::asm::*;

pub struct Program {
    pub name: String,
    pub code: Vec<u8>,
    pub options: ShaderOptions,
    pub used: Vec<UsedResource>,
}

fn bound(kind: ResourceType, user_data: u8, table_offset_dwords: u32, dwords: u8, stride: u32) -> UsedResource {
    UsedResource { kind, root: RootType::Table, table_offset_dwords, lower_bound: table_offset_dwords, stride, dwords, user_data, slot: 0 }
}

fn tables(constant: bool) -> Vec<UsedResource> {
    vec![
        bound(ResourceType::Srv, TABLE, 0, 8, 0),
        bound(ResourceType::Sampler, TABLE, 8, 4, 0),
        if constant { bound(ResourceType::Cbv, TABLE + 2, 16, 4, 0) } else { bound(ResourceType::Srv, TABLE + 2, 16, 4, 64) },
        bound(ResourceType::Uav, TABLE + 2, 20, 4, 64),
    ]
}

const FLOATS: [&[&str]; 3] = [
    &[
        "v_fract_f32", "v_trunc_f32", "v_ceil_f32", "v_rndne_f32", "v_floor_f32", "v_exp_f32", "v_log_f32", "v_rcp_f32", "v_rsq_f32", "v_sqrt_f32",
        "v_sin_f32", "v_cos_f32", "v_frexp_exp_i32_f32", "v_frexp_mant_f32",
    ],
    &[
        "v_add_f32", "v_sub_f32", "v_subrev_f32", "v_mul_f32", "v_mul_legacy_f32", "v_min_f32", "v_max_f32", "v_mac_f32", "v_fmac_f32", "v_ldexp_f32",
    ],
    &[
        "v_mad_f32", "v_fma_f32", "v_min3_f32", "v_max3_f32", "v_med3_f32", "v_cubeid_f32", "v_cubesc_f32", "v_cubetc_f32", "v_cubema_f32",
        "v_div_fixup_f32",
    ],
];

const INTEGERS: [&[&str]; 3] = [
    &["v_not_b32", "v_bfrev_b32", "v_ffbh_u32", "v_ffbh_i32", "v_ffbl_b32"],
    &[
        "v_add_nc_u32", "v_sub_nc_u32", "v_subrev_nc_u32", "v_min_i32", "v_max_i32", "v_min_u32", "v_max_u32", "v_lshrrev_b32", "v_ashrrev_i32",
        "v_lshlrev_b32", "v_and_b32", "v_or_b32", "v_xor_b32", "v_xnor_b32", "v_mul_i32_i24", "v_mul_hi_i32_i24", "v_mul_u32_u24", "v_mul_hi_u32_u24",
        "v_mul_lo_u32", "v_mul_hi_u32", "v_mul_hi_i32", "v_bfm_b32", "v_bcnt_u32_b32",
    ],
    &[
        "v_bfe_u32", "v_bfe_i32", "v_bfi_b32", "v_alignbit_b32", "v_alignbyte_b32", "v_min3_i32", "v_max3_u32", "v_med3_i32", "v_med3_u32", "v_sad_u8",
        "v_sad_u32", "v_msad_u8", "v_mad_i32_i24", "v_mad_u32_u24", "v_xor3_b32", "v_xad_u32", "v_lshl_add_u32", "v_add_lshl_u32", "v_add3_u32",
        "v_lshl_or_b32", "v_and_or_b32", "v_or3_b32", "v_perm_b32", "v_lerp_u8", "v_mad_u32_u16", "v_mad_i32_i16",
    ],
];

const HALVES: [&[&str]; 3] = [
    &[
        "v_rcp_f16", "v_sqrt_f16", "v_rsq_f16", "v_log_f16", "v_exp_f16", "v_frexp_mant_f16", "v_floor_f16", "v_ceil_f16", "v_trunc_f16", "v_rndne_f16",
        "v_fract_f16", "v_cvt_f16_u16", "v_cvt_f16_i16", "v_cvt_u16_f16", "v_cvt_i16_f16",
    ],
    &[
        "v_add_f16", "v_sub_f16", "v_mul_f16", "v_max_f16", "v_min_f16", "v_fmac_f16", "v_add_nc_u16", "v_sub_nc_u16", "v_mul_lo_u16", "v_lshlrev_b16",
        "v_lshrrev_b16", "v_ashrrev_i16", "v_max_u16", "v_min_i16", "v_pack_b32_f16",
    ],
    &["v_fma_f16", "v_min3_f16", "v_max3_f16", "v_med3_f16", "v_mad_u16", "v_mad_i16"],
];

const PACKED: [&[&str]; 3] = [
    &[],
    &[
        "v_pk_add_f16", "v_pk_mul_f16", "v_pk_min_f16", "v_pk_max_f16", "v_pk_add_u16", "v_pk_sub_i16", "v_pk_mul_lo_u16", "v_pk_lshlrev_b16",
        "v_pk_lshrrev_b16", "v_pk_ashrrev_i16", "v_pk_max_i16", "v_pk_min_u16",
    ],
    &["v_pk_fma_f16", "v_pk_mad_i16", "v_pk_mad_u16", "v_fma_mix_f32", "v_fma_mixlo_f16", "v_fma_mixhi_f16"],
];

const CONVERSIONS: [&[&str]; 3] = [
    &[
        "v_cvt_f32_i32", "v_cvt_f32_u32", "v_cvt_u32_f32", "v_cvt_i32_f32", "v_cvt_f16_f32", "v_cvt_f32_f16", "v_cvt_rpi_i32_f32", "v_cvt_flr_i32_f32",
        "v_cvt_off_f32_i4", "v_cvt_f32_ubyte0", "v_cvt_f32_ubyte1", "v_cvt_f32_ubyte2", "v_cvt_f32_ubyte3",
    ],
    &["v_cvt_pkrtz_f16_f32", "v_cvt_pknorm_i16_f32", "v_cvt_pknorm_u16_f32", "v_cvt_pk_u16_u32", "v_cvt_pk_i16_i32"],
    &["v_cvt_pk_u8_f32"],
];

fn arithmetic(a: &mut Asm, sets: &[&[&str]; 3]) {
    a.inputs();
    a.op("v_mov_b32", Some(V(RESULT)), &[V(LOADED.start)]);
    for (names, count) in sets.iter().zip(1..) {
        for (k, name) in names.iter().enumerate() {
            let src: Vec<Arg> = (0..count).map(|n| V(LOADED.start + ((k + 5 * n) % LOADED.len()) as u8)).collect();
            a.op(name, Some(V(RESULT)), &src);
            a.fold(RESULT, 1);
        }
    }
    a.store(FOLD, 0);
}

fn wide_integers(a: &mut Asm) {
    a.inputs();
    for name in ["v_lshlrev_b64", "v_lshrrev_b64", "v_ashrrev_i64"] {
        a.op(name, Some(V(RESULT)), &[V(4), V(6)]);
        a.fold(RESULT, 2);
    }
    a.carry("v_mad_u64_u32", V(RESULT), 40, &[V(4), V(5), V(8)]);
    a.fold(RESULT, 2);
    a.carry("v_add_co_u32", V(RESULT), 106, &[V(6), V(8)]);
    a.op("v_add_co_ci_u32", Some(V(RESULT + 1)), &[V(7), V(9)]);
    a.fold(RESULT, 2);
    a.carry("v_sub_co_u32", V(RESULT), 106, &[V(6), V(8)]);
    a.op("v_sub_co_ci_u32", Some(V(RESULT + 1)), &[V(7), V(9)]);
    a.fold(RESULT, 2);
    a.store(FOLD, 0);
}

fn doubles(a: &mut Asm) {
    a.inputs();
    for name in ["v_cvt_f64_f32", "v_cvt_f64_i32", "v_cvt_f64_u32"] {
        a.op(name, Some(V(RESULT)), &[V(4)]);
        a.fold(RESULT, 2);
    }
    for name in ["v_add_f64", "v_mul_f64", "v_min_f64", "v_max_f64"] {
        a.op(name, Some(V(RESULT)), &[V(6), V(8)]);
        a.fold(RESULT, 2);
    }
    a.op("v_fma_f64", Some(V(RESULT)), &[V(6), V(8), V(10)]);
    a.fold(RESULT, 2);
    for name in ["v_cvt_f32_f64", "v_cvt_i32_f64", "v_cvt_u32_f64"] {
        a.op(name, Some(V(RESULT)), &[V(12)]);
        a.fold(RESULT, 1);
    }
    a.store(FOLD, 0);
}

fn modifiers(a: &mut Asm) {
    a.inputs();
    let each = [
        Mods { neg: 1, ..Mods::default() },
        Mods { abs: 2, ..Mods::default() },
        Mods { clamp: true, ..Mods::default() },
        Mods { omod: 1, ..Mods::default() },
        Mods { neg: 3, abs: 3, clamp: true, omod: 3, ..Mods::default() },
    ];
    for mods in each {
        a.with("v_add_f32", Some(V(RESULT)), &[V(4), V(5)], mods);
        a.fold(RESULT, 1);
        a.with("v_fma_f32", Some(V(RESULT)), &[V(6), V(7), V(8)], mods);
        a.fold(RESULT, 1);
        a.with("v_mul_f16", Some(V(RESULT)), &[V(9), V(10)], Mods { opsel: 9, ..mods });
        a.fold(RESULT, 1);
    }
    a.with("v_fma_mix_f32", Some(V(RESULT)), &[V(4), V(5), V(6)], Mods { neg: 4, opsel: 1, opsel_hi: 3, ..Mods::default() });
    a.fold(RESULT, 1);
    a.with("v_pk_add_f16", Some(V(RESULT)), &[V(4), V(5)], Mods { neg: 1, opsel: 2, opsel_hi: 1, clamp: true, ..Mods::default() });
    a.fold(RESULT, 1);
    a.op("v_mul_f32", Some(V(RESULT)), &[Lit(0x3E99_999A), V(4)]);
    a.fold(RESULT, 1);
    a.op("v_fma_f32", Some(V(RESULT)), &[V(4), Lit(0x3F37_1759), Code(242)]);
    a.fold(RESULT, 1);
    a.store(FOLD, 0);
}

fn selections(a: &mut Asm) {
    a.inputs();
    let whole = Sdwa { dst_sel: DWORD, sel: [DWORD; 2], ..Sdwa::default() };
    let each = [
        Sdwa { sel: [0, 5], ..whole },
        Sdwa { sel: [3, 1], sext: [true, false], ..whole },
        Sdwa { dst_sel: 5, dst_unused: 2, sel: [4, DWORD], ..whole },
        Sdwa { dst_sel: 1, dst_unused: 0, sel: [2, 4], ..whole },
    ];
    for sdwa in each {
        a.op("v_mov_b32", Some(V(RESULT)), &[V(12)]);
        a.sdwa("v_add_nc_u32", Some(V(RESULT)), &[V(4), V(5)], sdwa);
        a.fold(RESULT, 1);
        a.sdwa("v_mov_b32", Some(V(RESULT)), &[V(6)], sdwa);
        a.fold(RESULT, 1);
        a.sdwa("v_and_b32", Some(V(RESULT)), &[V(7), V(8)], sdwa);
        a.fold(RESULT, 1);
    }
    a.sdwa("v_mul_f16", Some(V(RESULT)), &[V(4), V(5)], Sdwa { sel: [5, 4], neg: [true, false], abs: [false, true], ..whole });
    a.fold(RESULT, 1);
    a.scalar_load("s_buffer_load_dwordx2", 48, INPUT, 8);
    a.wait();
    for name in ["v_add_nc_u32", "v_lshrrev_b32"] {
        a.sdwa(name, Some(V(RESULT)), &[S(48), V(5)], Sdwa { sel: [DWORD, 1], ..whole });
        a.fold(RESULT, 1);
        a.sdwa_scalar(name, V(RESULT), V(6), 49, Sdwa { sel: [2, DWORD], ..whole });
        a.fold(RESULT, 1);
    }
    a.store(FOLD, 0);
}

fn division(a: &mut Asm) {
    a.inputs();
    a.carry("v_div_scale_f32", V(16), 106, &[V(4), V(5), V(4)]);
    a.carry("v_div_scale_f32", V(17), 40, &[V(5), V(5), V(4)]);
    a.op("v_rcp_f32", Some(V(18)), &[V(17)]);
    a.with("v_fma_f32", Some(V(19)), &[V(17), V(18), Code(242)], Mods { neg: 1, ..Mods::default() });
    a.op("v_fma_f32", Some(V(18)), &[V(19), V(18), V(18)]);
    a.op("v_mul_f32", Some(V(20)), &[V(16), V(18)]);
    a.with("v_fma_f32", Some(V(21)), &[V(17), V(20), V(16)], Mods { neg: 1, ..Mods::default() });
    a.op("v_div_fmas_f32", Some(V(21)), &[V(21), V(18), V(20)]);
    a.op("v_div_fixup_f32", Some(V(16)), &[V(21), V(5), V(4)]);
    a.store(16, 0);
}

fn rounding(a: &mut Asm) {
    a.inputs();
    for mode in [12, 0, 15] {
        a.sopp("s_round_mode", mode);
        a.op("v_cvt_f16_f32", Some(V(RESULT)), &[V(4)]);
        a.fold(RESULT, 1);
        a.op("v_mul_f16", Some(V(RESULT)), &[V(5), V(6)]);
        a.fold(RESULT, 1);
        a.op("v_add_f32", Some(V(RESULT)), &[V(7), V(8)]);
        a.fold(RESULT, 1);
    }
    a.store(FOLD, 0);
}

fn comparisons(a: &mut Asm) {
    a.inputs();
    a.mask("s_mov", S(40), &[ZERO]);
    let names = [
        "v_cmp_lt_f32", "v_cmp_eq_f32", "v_cmp_nge_f32", "v_cmp_o_f32", "v_cmp_neq_f32", "v_cmp_class_f32", "v_cmp_lt_i32", "v_cmp_ge_i32", "v_cmp_ne_u32",
        "v_cmp_gt_u32", "v_cmp_lt_f16", "v_cmp_nlt_f16", "v_cmp_gt_i16", "v_cmp_le_u16", "v_cmp_eq_u64", "v_cmp_lt_i64", "v_cmp_gt_f64",
    ];
    for (k, name) in names.into_iter().enumerate() {
        let (x, y) = (LOADED.start + (k % 5) as u8, LOADED.start + 6 + (k % 4) as u8);
        a.op(name, None, &[V(x), V(y)]);
        a.mask("s_xor", S(40), &[S(40), VCC]);
    }
    a.with("v_cmp_gt_f32", Some(S(42)), &[V(4), V(5)], Mods { neg: 1, abs: 2, ..Mods::default() });
    a.mask("s_andn2", S(40), &[S(40), S(42)]);
    a.op("v_cndmask_b32", Some(V(RESULT)), &[V(6), V(7), S(40)]);
    a.store(RESULT, 0);
    a.op("v_cndmask_b32", Some(V(RESULT)), &[ZERO, ONE, S(42)]);
    a.store(RESULT, 4);
}

fn scalars(a: &mut Asm) {
    a.tables();
    a.scalar_load("s_buffer_load_dwordx8", 48, INPUT, 0);
    a.wait();
    a.op("s_mov_b64", Some(S(60)), &[ZERO]);
    let narrow = [
        "s_add_u32", "s_addc_u32", "s_sub_u32", "s_subb_u32", "s_add_i32", "s_min_i32", "s_max_u32", "s_and_b32", "s_orn2_b32", "s_nand_b32", "s_lshl_b32",
        "s_lshr_b32", "s_ashr_i32", "s_bfm_b32", "s_mul_i32", "s_mul_hi_u32", "s_mul_hi_i32", "s_bfe_u32", "s_bfe_i32", "s_absdiff_i32", "s_lshl2_add_u32",
        "s_pack_ll_b32_b16", "s_pack_lh_b32_b16", "s_pack_hh_b32_b16", "s_cselect_b32",
    ];
    for (k, name) in narrow.into_iter().enumerate() {
        a.op(name, Some(S(56)), &[S(48 + (k % 7) as u8), S(48 + (k * 3 % 8) as u8)]);
        a.op("s_xor_b32", Some(S(60)), &[S(60), S(56)]);
    }
    for name in ["s_and_b64", "s_or_b64", "s_xnor_b64", "s_lshl_b64", "s_lshr_b64", "s_ashr_i64", "s_bfe_u64", "s_bfe_i64", "s_cselect_b64"] {
        a.op(name, Some(S(56)), &[S(48), S(50)]);
        a.op("s_xor_b64", Some(S(60)), &[S(60), S(56)]);
    }
    for name in [
        "s_not_b32", "s_brev_b32", "s_bcnt1_i32_b32", "s_ff1_i32_b32", "s_flbit_i32_b32", "s_flbit_i32", "s_sext_i32_i8", "s_sext_i32_i16", "s_abs_i32",
        "s_bcnt1_i32_b64", "s_ff1_i32_b64",
    ] {
        a.op(name, Some(S(56)), &[S(52)]);
        a.op("s_xor_b32", Some(S(60)), &[S(60), S(56)]);
    }
    for name in ["s_cmp_eq_i32", "s_cmp_gt_i32", "s_cmp_lt_u32", "s_bitcmp1_b32", "s_cmp_lg_u64"] {
        a.op(name, None, &[S(48), S(50)]);
        a.op("s_cselect_b32", Some(S(56)), &[S(53), S(54)]);
        a.op("s_xor_b32", Some(S(60)), &[S(60), S(56)]);
    }
    a.op("s_movk_i32", Some(S(56)), &[Code(0x8123)]);
    a.op("s_xor_b32", Some(S(60)), &[S(60), S(56)]);
    a.op("s_xor_b32", Some(S(60)), &[S(60), S(61)]);
    a.op("v_mov_b32", Some(V(RESULT)), &[S(60)]);
    a.store(RESULT, 0);
}

fn branches(a: &mut Asm) {
    a.inputs();
    a.mask("s_mov", S(40), &[EXEC]);
    a.op("v_mov_b32", Some(V(RESULT)), &[V(4)]);
    a.op("v_cmp_lt_f32", None, &[V(4), V(5)]);
    a.mask("s_and_saveexec", S(42), &[VCC]);
    a.jump("s_cbranch_execz", "else");
    a.buffer("buffer_load_dword", RESULT, 6, INPUT, OFFEN);
    a.wait();
    a.op("v_cmp_gt_u32", None, &[V(7), V(8)]);
    a.mask("s_and_saveexec", S(44), &[VCC]);
    a.op("v_mul_f32", Some(V(RESULT)), &[V(RESULT), V(9)]);
    a.mask("s_or", EXEC, &[EXEC, S(44)]);
    a.label("else");
    a.mask("s_andn2_saveexec", S(42), &[S(42)]);
    a.jump("s_cbranch_execz", "end");
    a.op("v_add_f32", Some(V(RESULT)), &[V(10), V(11)]);
    a.store(RESULT, 8);
    a.label("end");
    a.mask("s_mov", EXEC, &[S(40)]);
    a.store(RESULT, 0);
}

fn chosen_constants(a: &mut Asm) {
    a.inputs();
    a.scalar_load("s_buffer_load_dwordx2", 48, INPUT, 32);
    a.wait();
    for (reg, value) in [(16, 3), (17, 40), (18, 7)] {
        a.op("v_mov_b32", Some(V(reg)), &[Lit(value)]);
    }
    a.op("s_cmp_eq_u32", None, &[S(48), ZERO]);
    a.jump("s_cbranch_scc1", "outside");
    a.op("v_mov_b32", Some(V(16)), &[Lit(5)]);
    a.op("v_mov_b32", Some(V(17)), &[Lit(41)]);
    a.op("s_cmp_eq_u32", None, &[S(49), ZERO]);
    a.jump("s_cbranch_scc1", "outside");
    a.op("v_mov_b32", Some(V(18)), &[Lit(9)]);
    a.label("outside");
    for (reg, offset) in [(16, 0), (17, 4), (18, 8)] {
        a.store(reg, offset);
    }
}

fn loops(a: &mut Asm) {
    a.inputs();
    a.mask("s_mov", S(40), &[EXEC]);
    a.op("v_mov_b32", Some(V(16)), &[ZERO]);
    a.op("v_and_b32", Some(V(17)), &[Code(143), V(4)]);
    a.op("v_mov_b32", Some(V(18)), &[ZERO]);
    a.label("again");
    a.op("v_cmpx_lt_u32", None, &[V(16), V(17)]);
    a.jump("s_cbranch_execz", "left");
    a.op("v_lshlrev_b32", Some(V(19)), &[Code(130), V(16)]);
    a.buffer("buffer_load_dword", 20, 19, INPUT, OFFEN);
    a.wait();
    a.op("v_add_f32", Some(V(18)), &[V(18), V(20)]);
    a.op("v_cmpx_gt_f32", None, &[V(5), V(18)]);
    a.jump("s_cbranch_execz", "left");
    a.op("v_add_nc_u32", Some(V(16)), &[ONE, V(16)]);
    a.jump("s_branch", "again");
    a.label("left");
    a.mask("s_mov", EXEC, &[S(40)]);
    a.store(18, 0);
    a.store(16, 4);
}

fn uniform_branches(a: &mut Asm) {
    a.inputs();
    a.scalar_load("s_buffer_load_dwordx4", 48, INPUT, 32);
    a.wait();
    a.op("s_mov_b32", Some(S(52)), &[ZERO]);
    a.label("again");
    a.op("s_cmp_eq_u32", None, &[S(48), ZERO]);
    a.jump("s_cbranch_scc1", "first");
    a.op("s_cmp_lt_i32", None, &[S(49), Code(132)]);
    a.jump("s_cbranch_scc0", "second");
    a.op("v_add_f32", Some(V(4)), &[V(4), V(5)]);
    a.jump("s_branch", "next");
    a.label("first");
    a.op("v_mul_f32", Some(V(4)), &[V(4), V(6)]);
    a.jump("s_branch", "next");
    a.label("second");
    a.op("v_max_f32", Some(V(4)), &[V(4), V(7)]);
    a.label("next");
    a.op("s_addk_i32", Some(S(52)), &[Code(1)]);
    a.op("s_cmp_lt_u32", None, &[S(52), S(50)]);
    a.jump("s_cbranch_scc1", "again");
    a.store(4, 0);
}

fn waterfall(a: &mut Asm) {
    a.inputs();
    a.op("v_and_b32", Some(V(16)), &[Code(143), V(4)]);
    a.mask("s_mov", S(40), &[EXEC]);
    a.label("again");
    a.op("v_readfirstlane_b32", Some(S(50)), &[V(16)]);
    a.op("v_cmp_eq_u32", None, &[S(50), V(16)]);
    a.mask("s_and_saveexec", S(42), &[VCC]);
    a.op("s_lshl_b32", Some(S(51)), &[S(50), Code(133)]);
    a.scalar_load_at("s_load_dwordx8", VIEW, TABLE + 4, 51);
    a.wait();
    a.image("image_load", 17, 5, FLAT);
    a.wait();
    a.mask("s_andn2_wrexec", S(42), &[S(42)]);
    a.jump("s_cbranch_scc1", "again");
    a.mask("s_mov", EXEC, &[S(40)]);
    a.fold(17, 4);
    a.store(FOLD, 0);
}

fn constants(a: &mut Asm) {
    a.inputs();
    a.scalar_load("s_buffer_load_dword", 48, INPUT, 4);
    a.scalar_load("s_buffer_load_dwordx2", 50, INPUT, 8);
    a.scalar_load("s_buffer_load_dwordx4", 52, INPUT, 16);
    a.scalar_load("s_buffer_load_dwordx8", 56, INPUT, 32);
    a.scalar_load_at("s_buffer_load_dwordx4", 64, INPUT, 48);
    a.wait();
    a.op("s_and_b32", Some(S(68)), &[S(49), Code(188)]);
    for reg in [48, 50, 51, 52, 55, 56, 63, 64, 67, 68] {
        a.op("v_add_nc_u32", Some(V(FOLD)), &[S(reg), V(FOLD)]);
    }
    a.store(FOLD, 0);
}

fn buffers(a: &mut Asm) {
    a.inputs();
    for name in ["buffer_load_ubyte", "buffer_load_sbyte", "buffer_load_ushort", "buffer_load_sshort", "buffer_load_dword"] {
        a.buffer(name, RESULT, 4, INPUT, OFFEN | 4);
        a.wait();
        a.fold(RESULT, 1);
    }
    for (name, count) in [("buffer_load_dwordx2", 2), ("buffer_load_dwordx3", 3), ("buffer_load_dwordx4", 4)] {
        a.buffer(name, RESULT, 6, INPUT, IDXEN | OFFEN | 16);
        a.wait();
        a.fold(RESULT, count);
    }
    for name in ["buffer_load_ubyte_d16", "buffer_load_short_d16_hi", "buffer_load_sbyte_d16"] {
        a.buffer(name, RESULT, 0, INPUT, IDXEN | 12);
        a.wait();
        a.fold(RESULT, 1);
    }
    a.buffer("buffer_store_byte", 8, 5, OUTPUT, OFFEN);
    a.buffer("buffer_store_short", 9, 5, OUTPUT, OFFEN | 2);
    a.buffer("buffer_store_dwordx3", 9, 0, OUTPUT, IDXEN | 16);
    a.buffer("buffer_store_dwordx4", 8, 6, OUTPUT, IDXEN | OFFEN | GLC);
    a.store(FOLD, 0);
}

fn formats(a: &mut Asm) {
    a.inputs();
    for (name, count) in
        [("buffer_load_format_x", 1), ("buffer_load_format_xy", 2), ("buffer_load_format_xyz", 3), ("buffer_load_format_xyzw", 4), ("buffer_load_format_d16_xyzw", 2)]
    {
        a.buffer(name, RESULT, 4, INPUT, IDXEN | 8);
        a.wait();
        a.fold(RESULT, count);
    }
    for format in [13, 22, 29, 56, 64, 71, 74, 77] {
        a.typed("tbuffer_load_format_xyzw", format, RESULT, 5, INPUT, IDXEN);
        a.wait();
        a.fold(RESULT, 4);
    }
    a.buffer("buffer_store_format_xyzw", 8, 0, OUTPUT, IDXEN);
    a.typed("tbuffer_store_format_xy", 29, 8, 6, OUTPUT, IDXEN);
    a.store(FOLD, 0);
}

fn buffer_atomics(a: &mut Asm) {
    a.inputs();
    for name in [
        "buffer_atomic_swap", "buffer_atomic_add", "buffer_atomic_sub", "buffer_atomic_smin", "buffer_atomic_umax", "buffer_atomic_and", "buffer_atomic_or",
        "buffer_atomic_xor", "buffer_atomic_cmpswap",
    ] {
        a.op("v_mov_b32", Some(V(RESULT)), &[V(8)]);
        a.op("v_mov_b32", Some(V(RESULT + 1)), &[V(9)]);
        a.buffer(name, RESULT, 4, OUTPUT, OFFEN | GLC);
        a.wait();
        a.fold(RESULT, 1);
        a.buffer(name, 8, 0, OUTPUT, IDXEN | 4);
    }
    a.buffer("buffer_atomic_add_x2", 8, 0, OUTPUT, IDXEN | 8);
    a.store(FOLD, 0);
}

fn global_memory(a: &mut Asm) {
    a.inputs();
    for (name, count) in [
        ("global_load_ubyte", 1),
        ("global_load_sshort", 1),
        ("global_load_dword", 1),
        ("global_load_dwordx2", 2),
        ("global_load_dwordx3", 3),
        ("global_load_dwordx4", 4),
        ("global_load_short_d16_hi", 1),
    ] {
        a.global(name, RESULT, 4, 0, None, 16);
        a.wait();
        a.fold(RESULT, count);
        a.global(name, RESULT, 6, 0, Some(TABLE + 4), 8);
        a.wait();
        a.fold(RESULT, count);
    }
    a.global("global_store_byte", 0, 4, 8, None, 0);
    a.global("global_store_dwordx4", 0, 4, 8, None, 32);
    a.global("global_atomic_add", RESULT, 4, 8, None, 1 << 16 | 64);
    a.wait();
    a.fold(RESULT, 1);
    a.global("global_atomic_umax", 0, 6, 8, Some(TABLE + 4), 4);
    a.store(FOLD, 0);
}

fn group_memory(a: &mut Asm) {
    a.inputs();
    a.op("s_mov_b32", Some(M0), &[ALL]);
    a.op("v_lshlrev_b32", Some(V(24)), &[Code(132), V(0)]);
    a.group("ds_write_b32", 0, 24, [4, 0], 0);
    a.group("ds_write2_b32", 0, 24, [5, 6], 2 << 8 | 1);
    a.group("ds_write_b64", 0, 24, [8, 0], 1024);
    a.group("ds_write_b8", 0, 24, [7, 0], 12);
    a.group("ds_write_b16", 0, 24, [7, 0], 14);
    a.wait();
    a.sopp("s_barrier", 0);
    a.op("v_xor_b32", Some(V(24)), &[Code(144), V(24)]);
    for (name, count, offset) in [
        ("ds_read_b32", 1, 0),
        ("ds_read2_b32", 2, 2 << 8 | 1),
        ("ds_read2st64_b32", 2, 4 << 8),
        ("ds_read_b64", 2, 1024),
        ("ds_read_u8", 1, 12),
        ("ds_read_i16", 1, 14),
        ("ds_read_u16_d16_hi", 1, 14),
    ] {
        a.group(name, RESULT, 24, [0, 0], offset);
        a.wait();
        a.fold(RESULT, count);
    }
    a.store(FOLD, 0);
}

fn group_atomics(a: &mut Asm) {
    a.inputs();
    a.op("s_mov_b32", Some(M0), &[ALL]);
    a.op("v_and_b32", Some(V(24)), &[Code(188), V(4)]);
    for name in ["ds_add_u32", "ds_or_b32", "ds_min_i32", "ds_max_u32", "ds_max_f32"] {
        a.group(name, 0, 24, [5, 0], 0);
    }
    for name in ["ds_add_rtn_u32", "ds_sub_rtn_u32", "ds_and_rtn_b32", "ds_xor_rtn_b32", "ds_min_rtn_u32", "ds_wrxchg_rtn_b32", "ds_cmpst_rtn_b32"] {
        a.group(name, RESULT, 24, [6, 7], 4);
        a.wait();
        a.fold(RESULT, 1);
    }
    a.store(FOLD, 0);
}

fn counters(a: &mut Asm) {
    a.inputs();
    a.op("s_mov_b32", Some(M0), &[Lit(4)]);
    a.group("ds_append", RESULT, 0, [0, 0], 0);
    a.wait();
    a.fold(RESULT, 1);
    a.group("ds_consume", RESULT, 0, [0, 0], 4);
    a.wait();
    a.fold(RESULT, 1);
    a.store(FOLD, 0);
}

fn lanes(a: &mut Asm) {
    a.inputs();
    a.op("v_mbcnt_lo_u32_b32", Some(V(16)), &[ALL, ZERO]);
    a.op("v_mbcnt_hi_u32_b32", Some(V(16)), &[ALL, V(16)]);
    a.fold(16, 1);
    a.op("v_cmp_lt_u32", None, &[V(4), V(5)]);
    a.op("v_mbcnt_lo_u32_b32", Some(V(16)), &[VCC, ZERO]);
    a.fold(16, 1);
    a.op("v_readlane_b32", Some(S(48)), &[V(6), Code(133)]);
    a.op("v_readfirstlane_b32", Some(S(49)), &[V(7)]);
    a.op("s_add_u32", Some(S(48)), &[S(48), S(49)]);
    a.op("v_writelane_b32", Some(V(8)), &[S(48), Code(131)]);
    a.fold(8, 1);
    for offset in [0x801B, 0x8000 | 0b1110_0100, 0x03FF, 0x041F] {
        a.group("ds_swizzle_b32", 16, 9, [0, 0], offset);
        a.wait();
        a.fold(16, 1);
    }
    a.op("v_and_b32", Some(V(24)), &[Code(159), V(10)]);
    a.op("v_lshlrev_b32", Some(V(24)), &[Code(130), V(24)]);
    for name in ["ds_permute_b32", "ds_bpermute_b32"] {
        a.group(name, 16, 24, [11, 0], 0);
        a.wait();
        a.fold(16, 1);
    }
    a.op("v_permlane16_b32", Some(V(16)), &[V(12), S(48), S(49)]);
    a.fold(16, 1);
    a.op("v_permlanex16_b32", Some(V(16)), &[V(12), ALL, ALL]);
    a.fold(16, 1);
    for control in [0b0001_1011, 0x101, 0x111, 0x121] {
        a.dpp("v_add_f32", 16, [13, 14], control);
        a.fold(16, 1);
    }
    a.store(FOLD, 0);
}

fn samples(a: &mut Asm) {
    a.inputs();
    a.op("s_mov_b32", Some(M0), &[ZERO]);
    for name in [
        "image_sample", "image_sample_l", "image_sample_b", "image_sample_lz", "image_sample_d", "image_sample_c", "image_sample_c_l", "image_sample_c_lz",
        "image_sample_o", "image_sample_l_o", "image_sample_c_lz_o",
    ] {
        a.image(name, RESULT, 4, Shape { dmask: if name.contains("_c") { 1 } else { 15 }, ..FLAT });
        a.wait();
        a.fold(RESULT, if name.contains("_c") { 1 } else { 4 });
    }
    a.store(FOLD, 0);
}

fn sample_shapes(a: &mut Asm) {
    a.inputs();
    for dim in 0..6 {
        a.image("image_sample_l", RESULT, 4, Shape { dim, dmask: 7, ..FLAT });
        a.wait();
        a.fold(RESULT, 3);
    }
    for shape in [Shape { a16: true, ..FLAT }, Shape { d16: true, ..FLAT }, Shape { a16: true, d16: true, dim: 5, ..FLAT }] {
        a.image("image_sample_l", RESULT, 4, shape);
        a.wait();
        a.fold(RESULT, 2);
    }
    a.store(FOLD, 0);
}

fn gathers(a: &mut Asm) {
    a.inputs();
    for name in ["image_gather4", "image_gather4_lz", "image_gather4_l", "image_gather4_c_lz", "image_gather4_lz_o"] {
        for dmask in [1, 4] {
            a.image(name, RESULT, 4, Shape { dmask, ..FLAT });
            a.wait();
            a.fold(RESULT, 4);
        }
    }
    a.store(FOLD, 0);
}

fn images(a: &mut Asm) {
    a.inputs();
    for dim in [0, 1, 2, 4, 5] {
        a.image("image_load", RESULT, 4, Shape { dim, ..FLAT });
        a.wait();
        a.fold(RESULT, 4);
        a.image("image_store", 8, 4, Shape { dim, ..FLAT });
    }
    for dim in [6, 7] {
        a.image("image_load", RESULT, 4, Shape { dim, ..FLAT });
        a.wait();
        a.fold(RESULT, 4);
    }
    a.image("image_load_mip", RESULT, 4, FLAT);
    a.wait();
    a.fold(RESULT, 4);
    a.image("image_store_mip", 8, 4, Shape { dmask: 3, ..FLAT });
    a.image("image_get_resinfo", RESULT, 4, FLAT);
    a.wait();
    a.fold(RESULT, 4);
    a.store(FOLD, 0);
}

fn image_atomics(a: &mut Asm) {
    a.inputs();
    for name in ["image_atomic_add", "image_atomic_umin", "image_atomic_smax", "image_atomic_or", "image_atomic_swap"] {
        a.op("v_mov_b32", Some(V(RESULT)), &[V(8)]);
        a.image(name, RESULT, 4, Shape { dmask: 1, glc: true, ..FLAT });
        a.wait();
        a.fold(RESULT, 1);
        a.image(name, 8, 4, Shape { dmask: 1, dim: 5, ..FLAT });
    }
    a.store(FOLD, 0);
}

fn ray_node(a: &mut Asm, name: &str) {
    a.inputs();
    a.image(name, RESULT, 4, Shape { dim: 0, r128: true, ..FLAT });
    a.wait();
    a.fold(RESULT, 4);
    a.store(FOLD, 0);
}

fn shared_registers(a: &mut Asm) {
    a.inputs();
    a.op("v_mov_b32", Some(V(50)), &[V(4)]);
    a.op("s_mov_b64", Some(S(40)), &[EXEC]);
    a.op("s_mov_b32", Some(S(126)), &[ZERO]);
    a.op("v_add_nc_u32", Some(V(50)), &[V(5), V(50)]);
    a.op("s_mov_b64", Some(EXEC), &[S(40)]);
    a.store(50, 0);
}

type Body = fn(&mut Asm);

const COMPUTE: [(&str, Body); 31] = [
    ("floats", |a| arithmetic(a, &FLOATS)),
    ("integers", |a| arithmetic(a, &INTEGERS)),
    ("halves", |a| arithmetic(a, &HALVES)),
    ("packed halves", |a| arithmetic(a, &PACKED)),
    ("conversions", |a| arithmetic(a, &CONVERSIONS)),
    ("64-bit integers", wide_integers),
    ("doubles", doubles),
    ("modifiers and literals", modifiers),
    ("byte and half selections", selections),
    ("division", division),
    ("rounding", rounding),
    ("comparisons", comparisons),
    ("scalars", scalars),
    ("branches", branches),
    ("constants chosen by a branch", chosen_constants),
    ("loops", loops),
    ("uniform branches", uniform_branches),
    ("waterfall", waterfall),
    ("constants", constants),
    ("buffers", buffers),
    ("buffer formats", formats),
    ("buffer atomics", buffer_atomics),
    ("global memory", global_memory),
    ("group memory", group_memory),
    ("group atomics", group_atomics),
    ("counters", counters),
    ("lanes", lanes),
    ("image loads and stores", images),
    ("image atomics", image_atomics),
    ("ray nodes", |a| ray_node(a, "image_bvh_intersect_ray")),
    ("ray nodes, 64-bit", |a| ray_node(a, "image_bvh64_intersect_ray")),
];

const SAMPLED: [(&str, Body); 3] = [("samples", samples), ("sample shapes", sample_shapes), ("gathers", gathers)];

fn interpolated(a: &mut Asm, attributes: u32) {
    for attribute in 0..attributes {
        for channel in 0..4 {
            a.interpolate((8 + 4 * attribute + channel) as u8, attribute, channel);
        }
    }
}

fn opaque(a: &mut Asm) {
    a.mask("s_mov", S(40), &[EXEC]);
    a.op("s_mov_b32", Some(M0), &[S(16)]);
    a.texture();
    a.mask("s_wqm", EXEC, &[EXEC]);
    interpolated(a, 2);
    a.image("image_sample", 20, 8, FLAT);
    a.wait();
    a.mask("s_and", EXEC, &[EXEC, S(40)]);
    a.op("v_mul_f32", Some(V(20)), &[V(20), V(12)]);
    a.op("v_mul_f32", Some(V(21)), &[V(21), V(13)]);
    a.op("v_cvt_pkrtz_f16_f32", Some(V(24)), &[V(20), V(21)]);
    a.op("v_cvt_pkrtz_f16_f32", Some(V(25)), &[V(22), V(23)]);
    a.export(0, EXPORT_HALVES | 15, [24, 25, 0, 0]);
    a.export(1, 15, [12, 13, 14, 15]);
    a.export(2, EXPORT_LAST | 3, [8, 9, 0, 0]);
}

fn cut_out(a: &mut Asm) {
    a.op("s_mov_b32", Some(M0), &[S(16)]);
    a.texture();
    a.mask("s_mov", S(40), &[EXEC]);
    a.mask("s_wqm", EXEC, &[EXEC]);
    interpolated(a, 1);
    a.image("image_sample", 20, 8, FLAT);
    a.wait();
    a.mask("s_and", EXEC, &[EXEC, S(40)]);
    a.op("v_cmpx_gt_f32", None, &[V(23), V(10)]);
    a.jump("s_cbranch_execz", "gone");
    a.op("v_subrev_f32", Some(V(20)), &[V(11), V(20)]);
    a.export(0, EXPORT_LAST | 15, [20, 21, 22, 23]);
    a.sopp("s_endpgm", 0);
    a.label("gone");
    a.export(9, EXPORT_LAST, [0; 4]);
}

fn depth_and_position(a: &mut Asm) {
    a.op("s_mov_b32", Some(M0), &[S(16)]);
    a.op("v_mul_f32", Some(V(8)), &[V(2), V(4)]);
    a.op("v_add_f32", Some(V(9)), &[V(3), V(5)]);
    a.flat(10, 0, 1);
    a.interpolate(11, 0, 0);
    a.export(0, 15, [8, 9, 10, 11]);
    a.export(8, EXPORT_LAST | 1, [9, 0, 0, 0]);
}

fn half_attributes(a: &mut Asm) {
    a.op("s_mov_b32", Some(M0), &[S(16)]);
    for (reg, channel) in [(2u32, 0u32), (3, 1), (4, 2), (5, 3)] {
        a.raw(&[0xD742_0000 | reg, 0x0202_0000 | channel << 6]);
        a.raw(&[0xD75A_0000 | reg, 0x0402_0200 | reg << 18 | channel << 6]);
    }
    a.op("v_pack_b32_f16", Some(V(2)), &[V(2), V(3)]);
    a.op("v_pack_b32_f16", Some(V(4)), &[V(4), V(5)]);
    a.export(0, EXPORT_LAST | EXPORT_HALVES | 15, [2, 4, 0, 0]);
}

fn pixel_stores(a: &mut Asm) {
    a.op("s_mov_b32", Some(M0), &[S(16)]);
    a.views();
    interpolated(a, 1);
    a.op("v_cvt_u32_f32", Some(V(2)), &[V(8)]);
    a.buffer("buffer_store_dword", 9, 2, OUTPUT, IDXEN);
    a.op("v_cmpx_lt_f32", None, &[ZERO, V(10)]);
    a.export(0, EXPORT_LAST | 15, [8, 9, 10, 11]);
}

struct Pixel {
    name: &'static str,
    body: Body,
    inputs: u32,
    attributes: u32,
    colors: u32,
    mask: u32,
    depth: u32,
    control: u32,
    halves: bool,
}

const PIXEL: [Pixel; 6] = [
    Pixel { name: "opaque pixels", body: opaque, inputs: 2, attributes: 2, colors: 0x444, mask: 0xFFF, depth: 0, control: 0x10, halves: false },
    Pixel { name: "cut-out pixels", body: cut_out, inputs: 2, attributes: 1, colors: 0x4, mask: 0xF, depth: 0, control: 0x50, halves: false },
    Pixel { name: "depth and position", body: depth_and_position, inputs: 0xF02, attributes: 1, colors: 0x9, mask: 0xF, depth: 1, control: 1, halves: false },
    Pixel { name: "half attributes", body: half_attributes, inputs: 2, attributes: 1, colors: 0x4, mask: 0xF, depth: 0, control: 0x10, halves: true },
    Pixel { name: "pixel stores", body: pixel_stores, inputs: 2, attributes: 1, colors: 0x4, mask: 0xF, depth: 0, control: 0x40, halves: false },
    Pixel { name: "pixel stores, no depth register", body: pixel_stores, inputs: 2, attributes: 1, colors: 0x4, mask: 0xF, depth: 0, control: 0, halves: false },
];

fn streams(user_data: u8) -> Vec<UsedResource> {
    vec![bound(ResourceType::Srv, user_data, 0, 4, 20)]
}

fn vertices(a: &mut Asm) {
    a.table(TABLE + 8, &[("s_load_dwordx4", INPUT, 0)]);
    a.scalar_load("s_buffer_load_dwordx8", 48, TABLE + 12, 0);
    a.wait();
    a.buffer("buffer_load_format_xyz", 4, 0, INPUT, IDXEN);
    a.buffer("buffer_load_format_xy", 8, 0, INPUT, IDXEN | 12);
    a.wait();
    for (k, at) in (12..16).zip([48, 49, 50, 51]) {
        a.op("v_mul_f32", Some(V(k)), &[S(at), V(4)]);
        a.op("v_fma_f32", Some(V(k)), &[S(at + 4), V(5), V(k)]);
        a.op("v_fmac_f32", Some(V(k)), &[S(at), V(6)]);
    }
}

fn mesh(a: &mut Asm) {
    exports(a, false);
}

fn clipped_mesh(a: &mut Asm) {
    exports(a, true);
}

fn exports(a: &mut Asm, clips: bool) {
    a.op("s_mov_b32", Some(M0), &[Lit(20 << 12 | 24)]);
    a.sopp("s_sendmsg", 9);
    a.mask("s_mov", S(40), &[EXEC]);
    vertices(a);
    a.op("v_cmpx_gt_u32", None, &[Code(152), V(0)]);
    a.jump("s_cbranch_execz", "primitives");
    a.export(12, if clips { 15 } else { EXPORT_DONE | 15 }, [12, 13, 14, 15]);
    if clips {
        a.op("s_cmp_eq_u32", None, &[S(48), ZERO]);
        a.jump("s_cbranch_scc1", "clip");
        a.op("v_mul_f32", Some(V(4)), &[V(4), V(5)]);
        a.label("clip");
        a.export(13, EXPORT_DONE | 3, [4, 5, 0, 0]);
    }
    a.export(32, 15, [4, 5, 6, 12]);
    a.export(33, 3, [8, 9, 0, 0]);
    a.label("primitives");
    a.mask("s_mov", EXEC, &[S(40)]);
    a.op("v_cmpx_gt_u32", None, &[Code(148), V(0)]);
    a.jump("s_cbranch_execz", "end");
    a.op("v_add_nc_u32", Some(V(17)), &[ONE, V(0)]);
    a.op("v_add_nc_u32", Some(V(18)), &[Code(130), V(0)]);
    a.op("v_lshl_or_b32", Some(V(17)), &[V(17), Code(138), V(0)]);
    a.op("v_lshl_or_b32", Some(V(17)), &[V(18), Code(148), V(17)]);
    a.export(20, EXPORT_DONE | 1, [17, 0, 0, 0]);
    a.label("end");
}

fn vertex(a: &mut Asm) {
    vertices(a);
    a.export(12, EXPORT_DONE | 15, [12, 13, 14, 15]);
    a.export(32, 15, [4, 5, 6, 12]);
    a.export(33, 3, [8, 9, 0, 0]);
}

fn task(a: &mut Asm) {
    a.op("s_mov_b32", Some(M0), &[ALL]);
    a.op("v_lshlrev_b32", Some(V(1)), &[Code(130), V(0)]);
    a.op("v_cmp_gt_u32", None, &[Code(144), V(0)]);
    a.mask("s_and_saveexec", S(40), &[VCC]);
    a.group("ds_write_b32", 0, 1, [0, 0], 0);
    a.mask("s_mov", EXEC, &[S(40)]);
    a.wait();
}

fn compute(name: &str, body: Body, wave64: bool) -> Program {
    let threads = if name.starts_with("sample") || name == "gathers" { [8, 8, 1] } else { [64, 1, 1] };
    let options = ShaderOptions {
        wave64,
        workgroup_size: threads,
        vgprs: 40,
        lds_bytes: 4096,
        user_sgpr_count: 16,
        compute_rsrc2: 16 << 1 | 7 << 7 | 2 << 11,
        ..ShaderOptions::default()
    };
    program(name, body, tables(matches!(name, "scalars" | "uniform branches" | "constants")), options)
}

fn program(name: &str, body: Body, used: Vec<UsedResource>, options: ShaderOptions) -> Program {
    let mut asm = Asm::new(options.wave64);
    body(&mut asm);
    Program { name: format!("{name}, wave{}", if options.wave64 { 64 } else { 32 }), code: asm.finish(), options, used }
}

pub fn all() -> Vec<Program> {
    let mut programs = Vec::new();
    for wave64 in [false, true] {
        programs.extend(COMPUTE.iter().chain(&SAMPLED).map(|&(name, body)| compute(name, body, wave64)));
        programs.extend(PIXEL.iter().map(|p| {
            program(p.name, p.body, tables(false), ShaderOptions {
                stage: ShaderStage::Pixel,
                wave64,
                vgprs: 40,
                ps_input_addr: p.inputs,
                ps_in_control: p.attributes,
                ps_input_cntl: (0..p.attributes).map(|k| k | if p.halves { PS_INPUT_FP16 } else { 0 }).collect(),
                ps_col_format: p.colors,
                ps_shader_mask: p.mask,
                ps_z_format: p.depth,
                db_shader_control: p.control,
                ..ShaderOptions::default()
            })
        }));
        let threads = if wave64 { 64 } else { 32 };
        let meshes: [(&str, Body, u32, Option<[u64; 4]>); 3] =
            [("mesh", mesh, 4, None), ("mesh with clip distances", clipped_mesh, 0, None), ("mesh read in part", clipped_mesh, 0x44, Some([1, 0, 0, 0]))];
        for (name, body, positions, reads) in meshes {
            programs.push(program(name, body, streams(0), ShaderOptions {
                stage: ShaderStage::Mesh,
                wave64,
                vgprs: 40,
                workgroup_size: [threads, 1, 1],
                vs_pos_format: positions,
                pixel_reads: HashedPixelReads(reads),
                mesh_max_vertices: 64,
                mesh_max_primitives: 64,
                mesh_topology: MeshTopology::Triangles,
                ngg_es_verts: threads,
                ..ShaderOptions::default()
            }));
        }
        programs.push(program("vertices", vertex, streams(8), ShaderOptions { stage: ShaderStage::Vertex, wave64, vgprs: 40, ..ShaderOptions::default() }));
        programs.push(program("task", task, Vec::new(), ShaderOptions {
            stage: ShaderStage::Amplification,
            wave64,
            vgprs: 40,
            workgroup_size: [32, 1, 1],
            payload_bytes: 64,
            ..ShaderOptions::default()
        }));
    }
    programs.push(compute("registers shared by both halves", shared_registers, true));
    programs
}
