use crate::spirv::ops::*;
use crate::spirv::tests::spirv_ops;
use crate::spirv::{RayNodes, ShaderOptions, Target, translate_gfx10_to_spirv};

fn spirv_val(words: &[u32]) -> Result<(), String> {
    use crate::spirv::tests::{validate_spirv, words_to_bytes};
    validate_spirv(&words_to_bytes(words), "vulkan1.4")
}

fn spirv_opcodes(words: &[u32]) -> Vec<u32> {
    spirv_ops(words).map(|(op, _)| op).collect()
}

struct Gfx10Asm {
    words: Vec<u32>,
}

impl Gfx10Asm {
    fn new() -> Self {
        Self { words: Vec::new() }
    }

    fn pos(&self) -> usize {
        self.words.len()
    }

    fn bytes(&self) -> Vec<u8> {
        self.words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn push(&mut self, w: u32) {
        self.words.push(w);
    }

    fn sop2(&mut self, op: u32, sdst: u32, ssrc0: u32, ssrc1: u32, lit: Option<u32>) {
        self.push(0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0);
        if let Some(l) = lit {
            self.push(l);
        }
    }

    fn sop1(&mut self, op: u32, sdst: u32, ssrc0: u32, lit: Option<u32>) {
        self.push(0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0);
        if let Some(l) = lit {
            self.push(l);
        }
    }

    fn sopp(&mut self, op: u32, imm: i16) -> usize {
        let at = self.pos();
        self.push(0xBF80_0000 | (op << 16) | (imm as u16 as u32));
        at
    }

    fn patch_branch(&mut self, at: usize, target_word: usize) {
        let delta = (target_word as isize) - ((at + 1) as isize);
        let imm = i16::try_from(delta).expect("branch offset fits i16") as u16 as u32;
        self.words[at] = (self.words[at] & 0xFFFF_0000) | imm;
    }

    fn vop1(&mut self, op: u32, vdst: u32, src0: u32, lit: Option<u32>) {
        self.push(0x7E00_0000 | (vdst << 17) | (op << 9) | src0);
        if let Some(l) = lit {
            self.push(l);
        }
    }

    fn vop2(&mut self, op: u32, vdst: u32, src0: u32, vsrc1: u32, lit: Option<u32>) {
        self.push((op << 25) | (vdst << 17) | (vsrc1 << 9) | src0);
        if let Some(l) = lit {
            self.push(l);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn vop3(&mut self, op: u32, dst: u32, sdst: u32, src0: u32, src1: u32, src2: u32, neg: u32) {
        self.push(0xD400_0000 | (op << 16) | (sdst << 8) | dst);
        self.push((neg << 29) | (src2 << 18) | (src1 << 9) | src0);
    }

    #[allow(clippy::too_many_arguments)]
    fn vop3_lit(&mut self, op: u32, dst: u32, sdst: u32, src0: u32, src1: u32, src2: u32, lit: u32) {
        self.vop3(op, dst, sdst, src0, src1, src2, 0);
        self.push(lit);
    }

    fn global_load(&mut self, op: u32, vdst: u32, vaddr: u32, saddr: u32, off: u32) {
        self.push(0xDC00_8000 | (op << 18) | (off & 0xFFF));
        self.push((vdst << 24) | (saddr << 16) | vaddr);
    }

    fn global_store(&mut self, op: u32, vaddr: u32, vdata: u32, saddr: u32, off: u32) {
        self.push(0xDC00_8000 | (op << 18) | (off & 0xFFF));
        self.push((saddr << 16) | (vdata << 8) | vaddr);
    }

    fn bvh64(&mut self, vdst: u32, vaddr: u32, srsrc: u32) {
        let op = 0xE7u32;
        self.push(0xF000_0000 | ((op & 0x7F) << 18) | (0xF << 8) | ((op >> 7) & 1));
        self.push(((srsrc >> 2) << 16) | (vdst << 8) | vaddr);
    }
}

const fn vreg(n: u32) -> u32 {
    256 + n
}
const fn iconst(n: u32) -> u32 {
    128 + n
}

enum Accept {
    Closest,
    Callback { wave64: bool, body: fn(&mut Gfx10Asm) },
}

fn walk_inputs(zeroed: &[u32]) -> Gfx10Asm {
    let mut a = Gfx10Asm::new();
    a.sop2(0x21, 6, 2, iconst(8), None);
    a.sop2(0x0E, 8, 2, 0xFF, Some(0xFFFF_FF00));
    a.sop2(0x0E, 9, 3, 0xFF, Some(0x0000_FFFF));
    a.vop2(0x1A, 1, iconst(8), 0, None);
    a.global_load(0x0E, 2, 1, 0, 0);
    a.global_load(0x0E, 6, 1, 0, 16);
    for &v in zeroed {
        a.vop1(0x01, v, iconst(0), None);
    }
    a
}

fn walk(a: &mut Gfx10Asm, tlas_srsrc: u32, shr8_s: u32, [hit_inst_v, hit_tri_v]: [u32; 2], accept: Accept) {
    let zero = iconst(0);
    for (v, src) in [(20, shr8_s), (21, shr8_s + 1), (22, iconst(1)), (23, vreg(8)), (hit_inst_v, zero), (hit_tri_v, zero), (26, zero), (27, zero)] {
        a.vop1(0x01, v, src, None);
    }
    a.vop1(0x01, 28, 0xFF, Some(0xFF));
    a.vop1(0x01, 35, 0xFF, Some(0xFE));
    for v in [29, 30, 31] {
        a.vop1(0x01, v, zero, None);
    }
    for k in 0..6 {
        a.vop1(0x01, 13 + k, vreg(2 + k), None);
    }
    a.vop1(0x01, 19, zero, None);

    let hdr = a.pos();
    a.vop3(0x2FF, 10, 0, iconst(5), vreg(20), 0, 0);
    a.vop3(0x30F, 10, 106, vreg(10), vreg(22), 0, 0);
    a.vop1(0x01, 12, vreg(23), None);
    a.bvh64(40, 10, tlas_srsrc);

    a.vop2(0x16, 44, iconst(3), 22, None);
    a.vop3(0x0C2, 10, 0, iconst(6), vreg(44), 0, 0);
    a.vop3(0x101, 30, 0, vreg(30), vreg(22), 10, 0);
    a.vop3(0x101, 31, 0, vreg(22), vreg(31), 10, 0);
    a.global_load(0x0E, 46, 10, 0x7D, 0);
    a.vop3(0x101, 20, 0, vreg(20), vreg(47), 10, 0);
    a.vop3(0x101, 21, 0, vreg(21), vreg(48), 10, 0);
    a.vop1(0x01, 22, vreg(40), None);

    a.vop2(0x1B, 50, 0xFF, 46, Some(0xFF00_0000));
    a.vop2(0x09, 51, iconst(0), 46, None);
    a.vop3(0x371, 52, 0, vreg(51), iconst(3), iconst(0), 0);
    a.vop2(0x1A, 53, iconst(2), 52, None);
    a.vop3(0x14A, 29, 0, iconst(60), vreg(53), vreg(29), 0);

    a.vop1(0x2A, 54, vreg(41), None);
    a.vop2(0x08, 55, vreg(54), 40, None);
    a.vop3(0x149, 56, 0, vreg(29), iconst(2), iconst(2), 0);
    a.vop3(0x004, 12, 0, iconst(0), vreg(55), 0, 0);
    a.vop3(0x001, 14, 0, vreg(55), vreg(23), 0, 0);
    a.vop2(0x08, 57, vreg(54), 42, None);
    a.vop2(0x08, 58, vreg(54), 43, None);
    a.vop3(0x001, 16, 0, iconst(0), vreg(54), 0, 0);
    a.vop3_lit(0x101, 59, 0, 0xFF, vreg(35), 16, 0xFF);
    a.vop2(0x1D, 60, vreg(59), 56, None);

    match accept {
        Accept::Closest => {
            for (v, src) in [(23, 55), (hit_inst_v, 30), (hit_tri_v, 31), (26, 57), (27, 58), (28, 60)] {
                a.vop1(0x01, v, vreg(src), None);
            }
        }
        Accept::Callback { wave64, body } => {
            a.sop1(if wave64 { 0x04 } else { 0x03 }, 18, 126, None);
            a.vop3(0x0D5, 126, 0, iconst(1), vreg(46), 0, 0);
            let skip = a.sopp(0x08, 0);
            body(a);
            let after = a.pos();
            a.patch_branch(skip, after);
            a.sop2(if wave64 { 0x11 } else { 0x10 }, 126, 126, 18, None);
        }
    }
    let latch = a.sopp(0x09, 0);
    a.patch_branch(latch, hdr);
}

fn commit_where(a: &mut Gfx10Asm, mask: u32) {
    for (v, src) in [(23, 55), (24, 30), (25, 31), (26, 57), (27, 58), (28, 60)] {
        a.vop3(0x101, v, 0, vreg(v), vreg(src), mask, 0);
    }
}

fn commit_above_0_3(a: &mut Gfx10Asm) {
    a.vop2(0x25, 32, iconst(1), 32, None);
    a.vop3_lit(0x006, 20, 0, vreg(57), 0xFF, 0, 0.3f32.to_bits());
    commit_where(a, 20);
}

fn build_synthetic_bvh64_shader(with_callback: bool, wave64: bool) -> Vec<u8> {
    let mut a = walk_inputs(&[32, 33, 34]);
    let accept = if with_callback { Accept::Callback { wave64, body: commit_above_0_3 } } else { Accept::Closest };
    walk(&mut a, 2, 6, [24, 25], accept);

    instance_address(&mut a, 24, MASKED_TLAS);
    for (op, dst, offset) in [(0x0C, 70, 48), (0x0C, 71, 52), (0x0C, 72, 112), (0x0E, 76, 0), (0x0E, 80, 16), (0x0E, 84, 32), (0x0C, 73, 60)] {
        a.global_load(op, dst, 64, 0x7D, offset);
    }
    triangle_address(&mut a);
    a.global_load(0x0C, 74, 68, 0x7D, 48);
    a.global_load(0x0C, 75, 68, 0x7D, 52);
    for k in 0..3 {
        let at = 100 + 3 * k;
        a.vop2(0x0B, at, iconst(12), 24 + k, None);
        a.vop2(0x25, at + 1, vreg(68), at, None);
        a.vop1(0x01, at + 2, vreg(69), None);
        a.global_load(0x0F, 88 + 3 * k, at + 1, 0x7D, 0);
    }
    a.vop2(0x04, 97, vreg(91), 88, None);
    a.vop2(0x04, 98, vreg(94), 88, None);
    a.vop3(0x141, 99, 0, vreg(97), vreg(98), vreg(98), 4);

    let stored = [24, 23, 26, 27, 28, 70, 71, 72].into_iter().chain(76..=87).chain([74, 75]).chain(88..=96).chain([32]);
    for (k, v) in (0..).zip(stored) {
        a.global_store(0x1C, 1, v, 0, 32 + k * 4);
    }
    a.sopp(0x01, 0);
    a.bytes()
}

fn structures_compute_options() -> ShaderOptions {
    ShaderOptions {
        stage: crate::spirv::ShaderStage::Compute,
        wave64: false,
        vgprs: 112,
        user_sgpr_count: 6,
        workgroup_size: [32, 1, 1],
        target: Target {
            ray_nodes: RayNodes::Structures,
            ..Target::default()
        },
        ..ShaderOptions::default()
    }
}

#[test]
fn synthetic_bvh64_opaque_lifts_all_attr_landmines_and_respects_flags() {
    let code = build_synthetic_bvh64_shader(false, false);
    let mut opts = structures_compute_options();
    let compiled = translate_gfx10_to_spirv(&code, &opts).expect("translate lifted opaque bvh64");
    assert!(
        !compiled.uses_bvh64,
        "lifted query must not emit software bvh64 fallback"
    );
    let ops = spirv_opcodes(&compiled.words);
    for (name, op) in [
        ("OpConvertUToAccelerationStructureKHR", OP_CONVERT_U_TO_ACCELERATION_STRUCTURE_KHR),
        ("OpRayQueryInitializeKHR", OP_RAY_QUERY_INITIALIZE_KHR),
        ("OpRayQueryProceedKHR", OP_RAY_QUERY_PROCEED_KHR),
        ("OpRayQueryGetIntersectionTypeKHR", OP_RAY_QUERY_GET_INTERSECTION_TYPE_KHR),
        ("OpRayQueryGetIntersectionTKHR", OP_RAY_QUERY_GET_INTERSECTION_T_KHR),
        ("OpRayQueryGetIntersectionBarycentricsKHR", OP_RAY_QUERY_GET_INTERSECTION_BARYCENTRICS_KHR),
        ("OpRayQueryGetIntersectionFrontFaceKHR", OP_RAY_QUERY_GET_INTERSECTION_FRONT_FACE_KHR),
        ("OpRayQueryGetIntersectionInstanceCustomIndexKHR (6019)", OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_CUSTOM_INDEX_KHR),
        ("OpRayQueryGetIntersectionInstanceIdKHR (6020)", OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_ID_KHR),
        ("OpRayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR (6021)", OP_RAY_QUERY_GET_INTERSECTION_INSTANCE_SBT_OFFSET_KHR),
        ("OpRayQueryGetIntersectionGeometryIndexKHR", OP_RAY_QUERY_GET_INTERSECTION_GEOMETRY_INDEX_KHR),
        ("OpRayQueryGetIntersectionPrimitiveIndexKHR", OP_RAY_QUERY_GET_INTERSECTION_PRIMITIVE_INDEX_KHR),
        ("OpRayQueryGetIntersectionObjectToWorldKHR", OP_RAY_QUERY_GET_INTERSECTION_OBJECT_TO_WORLD_KHR),
        ("OpRayQueryGetIntersectionTriangleVertexPositionsKHR", OP_RAY_QUERY_GET_INTERSECTION_TRIANGLE_VERTEX_POSITIONS_KHR),
    ] {
        assert!(ops.contains(&op), "expected {name} ({op}) in lifted SPIR-V");
    }
    spirv_val(&compiled.words).expect("lifted opaque bvh64 must pass spirv-val");

    let mut unloaded = opts.clone();
    unloaded.rq_null_tlas_counter = Some(0);
    let off = translate_gfx10_to_spirv(&code, &unloaded).expect("translate unloaded ray query");
    assert!(
        !spirv_opcodes(&off.words).contains(&OP_ATOMIC_I_ADD),
        "unloaded ray query must not emit null-TLAS atomic counter"
    );
    spirv_val(&off.words).expect("unloaded ray query SPIR-V must pass spirv-val");

    unloaded.target.lane_ir = true;
    let off_lane = crate::lane::translate(&code, &unloaded).expect("translate unloaded lane ray query");
    assert!(
        !spirv_opcodes(&off_lane.words).contains(&OP_ATOMIC_I_ADD),
        "unloaded lane ray query must not emit null-TLAS atomic counter"
    );
    spirv_val(&off_lane.words).expect("unloaded lane ray query SPIR-V must pass spirv-val");

    opts.target.ray_nodes = RayNodes::Native;
    let native = translate_gfx10_to_spirv(&code, &opts).expect("translate native bvh64");
    assert!(native.uses_bvh64, "RayNodes::Native must keep native bvh64 path");
    assert!(
        !spirv_opcodes(&native.words).contains(&OP_RAY_QUERY_INITIALIZE_KHR),
        "RayNodes::Native must not emit RayQueryKHR"
    );
}

#[test]
fn fspx_shipped_bvh64_idioms_lift_and_validate() {
    let mut a = Gfx10Asm::new();

    a.sop2(0x21, 6, 2, iconst(8), None); // s_lshr_b64 s[6:7], s[2:3], 8
    a.sop2(0x25, 10, iconst(40), iconst(8), None); // s_bfm_b64 s[10:11], 40, 8 (mask ~0xff)
    a.sop2(0x0F, 12, 2, 10, None); // s_and_b64 s[12:13], s[2:3], s[10:11]
    a.sop1(0x04, 8, 12, None); // s_mov_b64 s[8:9], s[12:13]

    a.vop2(0x1A, 1, iconst(8), 0, None);
    a.global_load(0x0E, 2, 1, 0, 0);
    a.global_load(0x0E, 6, 1, 0, 16);

    a.vop1(0x01, 20, 6, None);
    a.vop1(0x01, 21, 7, None);
    a.vop1(0x01, 22, iconst(1), None);
    a.vop1(0x01, 23, vreg(8), None);
    a.vop1(0x01, 24, iconst(0), None); // hit_tri
    a.vop1(0x01, 25, iconst(0), None); // hit_inst
    a.vop1(0x01, 26, iconst(0), None); // hit_u
    a.vop1(0x01, 27, iconst(0), None); // hit_v
    a.vop1(0x01, 29, iconst(0), None); // flags
    a.vop1(0x01, 30, iconst(0), None); // cur_tri
    a.vop1(0x01, 31, iconst(0), None); // cur_inst

    a.vop1(0x01, 13, vreg(2), None);
    a.vop1(0x01, 14, vreg(3), None);
    a.vop1(0x01, 15, vreg(4), None);
    a.vop1(0x01, 16, vreg(5), None);
    a.vop1(0x01, 17, vreg(6), None);
    a.vop1(0x01, 18, vreg(7), None);
    a.vop1(0x01, 19, iconst(0), None);

    let hdr = a.pos();
    a.vop3(0x2FF, 10, 0, iconst(5), vreg(20), 0, 0);
    a.vop3(0x30F, 10, 106, vreg(10), vreg(22), 0, 0);
    a.vop1(0x01, 12, vreg(23), None);
    a.bvh64(40, 10, 2);

    a.vop2(0x16, 44, iconst(3), 22, None);
    a.vop3(0x082, 10, 0, iconst(6), vreg(44), 0, 0); // v_cmp_eq_i32 s10, 6, v44
    a.vop3(0x101, 30, 0, vreg(30), vreg(22), 10, 0);
    a.vop3(0x101, 31, 0, vreg(22), vreg(31), 10, 0);
    a.global_load(0x0E, 60, 10, 0x7D, 76);
    a.global_load(0x0E, 64, 10, 0x7D, 92);
    a.global_load(0x0E, 46, 10, 0x7D, 0);
    a.vop3(0x101, 20, 0, vreg(20), vreg(47), 10, 0);
    a.vop3(0x101, 21, 0, vreg(21), vreg(48), 10, 0);
    a.vop1(0x01, 22, vreg(40), None);

    a.vop2(0x1B, 50, 0xFF, 46, Some(0xFF00_0000));
    a.vop3(0x14A, 29, 0, iconst(60), iconst(44), vreg(29), 0);

    a.vop1(0x2A, 54, vreg(41), None);
    a.vop2(0x08, 55, vreg(54), 40, None);
    a.vop2(0x08, 48, vreg(54), 42, None); // cand_u = inv_d * u_num
    a.vop2(0x08, 49, vreg(54), 43, None); // cand_v = inv_d * v_num
    a.vop3(0x149, 56, 0, vreg(29), iconst(2), iconst(2), 0);
    a.vop3(0x004, 12, 0, iconst(0), vreg(55), 0, 0);
    a.vop3(0x001, 14, 0, vreg(55), vreg(23), 0, 0);
    a.vop1(0x01, 23, vreg(55), None);
    a.vop1(0x01, 24, vreg(30), None);
    a.vop1(0x01, 25, vreg(31), None);
    a.vop3(0x300, 26, 0, iconst(0), vreg(48), 0, 0); // v_lshrrev_b64 v[26:27], 0, v[48:49]
    let latch = a.sopp(0x09, 0);
    a.patch_branch(latch, hdr);

    a.vop2(0x16, 56, iconst(3), 24, None); // v_lshrrev_b32 v56, 3, v24 (hit_inst >> 3)
    a.vop1(0x01, 57, iconst(0), None);
    a.vop3(0x2FF, 56, 0, iconst(6), vreg(56), 0, 0); // v_lshlrev_b64 v[56:57], 6, v[56:57]
    a.vop3(0x30F, 56, 106, 8, vreg(56), 0, 0); // v_add_co_u32 v56, vcc, s8, v56
    a.vop1(0x01, 57, 9, None); // v_mov_b32 v57, s9
    a.global_load(0x0F, 58, 56, 0x7D, 0); // global_load_dwordx3 v[58:60], v[56:57], off

    a.global_store(0x1C, 1, 23, 0, 32);
    a.global_store(0x1C, 1, 26, 0, 36);
    a.global_store(0x1C, 1, 27, 0, 40);
    a.global_store(0x1C, 1, 58, 0, 44);
    a.sopp(0x01, 0);

    let code = a.bytes();

    let opts = ShaderOptions { vgprs: 72, ..structures_compute_options() };
    let compiled = translate_gfx10_to_spirv(&code, &opts).expect("translate fspx bvh64 idioms");
    assert!(
        !compiled.uses_bvh64,
        "lifted FSPX bvh64 query must not fall back to SW bvh64"
    );
    spirv_val(&compiled.words).expect("FSPX bvh64 idioms SPIR-V must pass spirv-val");
}

const MASKED_TLAS: [u32; 2] = [8, 9];

fn instance_address(a: &mut Gfx10Asm, hit_inst_v: u32, [tlas_lo, tlas_hi]: [u32; 2]) {
    a.vop2(0x16, 62, iconst(3), hit_inst_v, None);
    a.vop1(0x01, 63, iconst(0), None);
    a.vop3(0x2FF, 62, 0, iconst(6), vreg(62), 0, 0);
    a.vop3(0x30F, 64, 106, tlas_lo, vreg(62), 0, 0);
    a.vop1(0x01, 65, tlas_hi, None);
}

fn triangle_address(a: &mut Gfx10Asm) {
    a.vop1(0x01, 74, iconst(0), None);
    a.vop3(0x2FF, 66, 0, iconst(8), vreg(73), 0, 0);
    a.vop2(0x16, 68, iconst(3), 25, None);
    a.vop1(0x01, 69, iconst(0), None);
    a.vop3(0x2FF, 68, 0, iconst(6), vreg(68), 0, 0);
    a.vop3(0x30F, 68, 106, vreg(66), vreg(68), 0, 0);
    a.vop1(0x01, 69, vreg(67), None);
}
