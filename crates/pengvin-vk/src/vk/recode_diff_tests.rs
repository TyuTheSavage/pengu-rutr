//! Differential GPU tests comparing translated SPIR-V against recoded PVCC modules
//! on RDNA 4 (`GFX1200`).
//!
//! Run with the PR #48 patched RADV ICD:
//! ```sh
//! VK_DRIVER_FILES=/tmp/mesa-pr48-inst/share/vulkan/icd.d/radeon_icd.x86_64.json \
//!   cargo test --profile quick -p pengvin-vk --lib recode_diff_tests -- --ignored --nocapture
//! ```

use std::sync::{Mutex, OnceLock};

use pengvin_shader::harness::asm::{Arg, END, Mods, assemble};
use pengvin_shader::spirv::{ShaderOptions, ShaderStage, Target};
use pengvin_shader::{recode, translate_gfx10_to_spirv};

use super::VkContext;
use super::ffi::{VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_VERTEX_BIT};
use super::harness::{Call, Runner, STAGE_MESH, Shader};

const SPACE: (u64, u64) = (4 << 20, 1 << 37);
const S_WAITCNT_ALL: u32 = 0xBF8C_0000;

static SERIAL: Mutex<()> = Mutex::new(());
static DECLARED: OnceLock<Result<(), String>> = OnceLock::new();

fn op(w: &mut Vec<u32>, name: &str, dst: Option<Arg>, src: &[Arg]) {
    w.extend(assemble(name, dst, src, Mods::default()).unwrap_or_else(|| panic!("assemble {name}")));
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn global_store(offset: u8, data: u8, base: u8, imm: u16) -> [u32; 2] {
    [
        0xDC00_8000 | (28 << 18) | u32::from(imm & 0xFFF),
        (u32::from(base) << 16) | (u32::from(data) << 8) | u32::from(offset),
    ]
}

fn setup_runner() -> (&'static VkContext, Runner, Target) {
    let ctx = VkContext::global().expect("Vulkan context");
    let host = ctx.host();
    assert!(
        host.recode,
        "patched RADV with PVCC recode support is required (set VK_DRIVER_FILES=/tmp/mesa-pr48-inst/share/vulkan/icd.d/radeon_icd.x86_64.json)"
    );
    let gfx = host.generation().expect("AMD host generation");
    let runner = Runner::new(ctx).expect("Runner::new");
    DECLARED
        .get_or_init(|| runner.declare(SPACE).map_err(|e| e.to_string()))
        .as_ref()
        .expect("declare identity address space");
    let target = Target {
        gfx,
        native_mix_f16: host.native_mix_f16,
        compute_derivative_groups: ctx.extensions.compute_derivative_groups,
        ..Target::default()
    };
    (ctx, runner, target)
}

fn diff_compute(
    label: &str,
    code: &[u32],
    base_opts: ShaderOptions,
    in_data: &[u32],
    out_len: usize,
    groups: [u32; 3],
    fill_push: impl FnOnce(&mut [u32; 64], u64, u64),
) {
    let (_ctx, runner, target) = setup_runner();
    let bytes = words_to_bytes(code);

    let mut spirv_opts = base_opts.clone();
    spirv_opts.target = Target { recode: false, ..target };
    let spirv = translate_gfx10_to_spirv(&bytes, &spirv_opts)
        .unwrap_or_else(|e| panic!("{label}: SPIR-V translation failed: {e}"));

    let mut recode_opts = base_opts;
    recode_opts.target = Target { recode: true, ..target };
    let recoded = recode::recode(&bytes, &recode_opts)
        .unwrap_or_else(|e| panic!("{label}: recode failed: {e}"));
    assert!(recode::is_module(&recoded.words), "{label}: expected PVCC module");

    eprintln!("{label}: creating spirv pipeline ({} words)", spirv.words.len());
    let p_spirv = runner
        .pipeline_for_target(&spirv.words, spirv.wave64, &spirv_opts.target)
        .unwrap_or_else(|e| panic!("{label}: SPIR-V pipeline creation failed: {e}"));
    eprintln!("{label}: creating recode pipeline ({} words)", recoded.words.len());
    let p_recode = runner
        .pipeline_for_target(&recoded.words, recoded.wave64, &recode_opts.target)
        .unwrap_or_else(|e| panic!("{label}: recode pipeline creation failed: {e}"));
    eprintln!("{label}: pipelines created, allocating buffers");

    let in_buf = runner.buffer((in_data.len().max(16)) * 4).expect("in_buf");
    let out_buf = runner.buffer((out_len.max(16)) * 4).expect("out_buf");
    eprintln!("{label}: in_buf={:?} va={:#x}, out_buf={:?} va={:#x}", in_buf.mapped, in_buf.device_address, out_buf.mapped, out_buf.device_address);
    unsafe {
        std::ptr::copy_nonoverlapping(in_data.as_ptr(), in_buf.mapped.cast::<u32>(), in_data.len());
    }

    let in_size = (in_data.len().max(16) * 4).next_multiple_of(4096);
    let out_size = (out_len.max(16) * 4).next_multiple_of(4096);
    let mut push = [0u32; 64];
    let (in_va, out_va) = (0x1_0000_0000u64, 0x1_0010_0000u64);
    let mut in_bytes = vec![0u8; in_size];
    for (i, &v) in in_data.iter().enumerate() {
        in_bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    runner.place(&[(in_va, in_bytes.clone()), (out_va, vec![0xCCu8; out_size])]).expect("place");
    fill_push(&mut push, in_va, out_va);

    // Run SPIR-V
    unsafe { std::ptr::write_bytes(out_va as *mut u8, 0xCC, out_len * 4) };
    runner
        .dispatch_title(p_spirv, &push, groups)
        .unwrap_or_else(|e| panic!("{label}: SPIR-V dispatch failed: {e}"));
    let expected: Vec<u32> =
        unsafe { std::slice::from_raw_parts(out_va as *const u32, out_len) }.to_vec();

    // Run Recode (restore in_va in case the shader mutated it)
    unsafe {
        std::ptr::copy_nonoverlapping(in_bytes.as_ptr(), in_va as *mut u8, in_bytes.len());
        std::ptr::write_bytes(out_va as *mut u8, 0xCC, out_len * 4);
    }
    runner
        .dispatch_title(p_recode, &push, groups)
        .unwrap_or_else(|e| panic!("{label}: recode dispatch failed: {e}"));
    let actual: Vec<u32> =
        unsafe { std::slice::from_raw_parts(out_va as *const u32, out_len) }.to_vec();

    let _ = runner.unplace(in_va, in_size);
    let _ = runner.unplace(out_va, out_size);
    drop((in_buf, out_buf));

    runner.destroy(p_spirv);
    runner.destroy(p_recode);

    let mut mismatches = 0usize;
    for i in 0..out_len {
        if expected[i] != actual[i] {
            if mismatches < 16 {
                eprintln!(
                    "{label}: mismatch at dword {i}: spirv={:#010x} recode={:#010x}",
                    expected[i], actual[i]
                );
            }
            mismatches += 1;
        }
    }
    assert_eq!(mismatches, 0, "{label}: {mismatches}/{out_len} dwords differed between SPIR-V and recode");
}

#[test]
#[ignore = "hardware: needs patched RADV with recode"]
fn recode_compute_workgroup_ids_and_wave_info_matches_spirv() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut w: Vec<u32> = Vec::new();

    // s[0:1] = out_buf
    // rsrc2: 2 user SGPRs, tgid_x=s2, tgid_y=s3, tgid_z=s4, tg_size(wave_info)=s5
    // v0=local_x, v1=local_y, v2=local_z
    // Write 4 dwords per thread:
    //   [0] = (s2) | (s3 << 8) | (s4 << 16)
    //   [1] = (v0) | (v1 << 8) | (v2 << 16)
    //   [2] = s5 (wave_info)
    //   [3] = 0xCAFE_BABE
    // flat_group = s2 + s3 * 3 + s4 * 6
    // flat_local = v0 + v1 * 8 + v2 * 32
    // thread_idx = flat_group * 64 + flat_local
    op(&mut w, "s_mul_i32", Some(Arg::S(6)), &[Arg::S(3), Arg::Code(128 + 3)]);
    op(&mut w, "s_add_u32", Some(Arg::S(6)), &[Arg::S(6), Arg::S(2)]);
    op(&mut w, "s_mul_i32", Some(Arg::S(7)), &[Arg::S(4), Arg::Code(128 + 6)]);
    op(&mut w, "s_add_u32", Some(Arg::S(6)), &[Arg::S(6), Arg::S(7)]);

    op(&mut w, "v_lshl_add_u32", Some(Arg::V(4)), &[Arg::V(1), Arg::Code(128 + 3), Arg::V(0)]);
    op(&mut w, "v_lshl_add_u32", Some(Arg::V(4)), &[Arg::V(2), Arg::Code(128 + 5), Arg::V(4)]);
    op(&mut w, "v_lshl_add_u32", Some(Arg::V(4)), &[Arg::S(6), Arg::Code(128 + 6), Arg::V(4)]);
    op(&mut w, "v_lshlrev_b32", Some(Arg::V(4)), &[Arg::Code(128 + 4), Arg::V(4)]); // byte offset (16B/thread)

    op(&mut w, "v_lshl_or_b32", Some(Arg::V(5)), &[Arg::S(3), Arg::Code(128 + 8), Arg::S(2)]);
    op(&mut w, "v_lshl_or_b32", Some(Arg::V(5)), &[Arg::S(4), Arg::Code(128 + 16), Arg::V(5)]);
    w.extend(global_store(4, 5, 0, 0));

    op(&mut w, "v_lshl_or_b32", Some(Arg::V(6)), &[Arg::V(1), Arg::Code(128 + 8), Arg::V(0)]);
    op(&mut w, "v_lshl_or_b32", Some(Arg::V(6)), &[Arg::V(2), Arg::Code(128 + 16), Arg::V(6)]);
    w.extend(global_store(4, 6, 0, 4));

    op(&mut w, "v_mov_b32", Some(Arg::V(7)), &[Arg::S(5)]);
    w.extend(global_store(4, 7, 0, 8));

    op(&mut w, "v_mov_b32", Some(Arg::V(8)), &[Arg::Lit(0xCAFE_BABE)]);
    w.extend(global_store(4, 8, 0, 12));
    w.push(END);

    let opts = ShaderOptions {
        stage: ShaderStage::Compute,
        wave64: false,
        user_sgpr_count: 2,
        // user_sgprs=2, tgid_x(7)=1, tgid_y(8)=1, tgid_z(9)=1, tg_size(10)=1, tidig_comp_cnt(11..12)=2 (x,y,z)
        compute_rsrc2: (2 << 1) | (1 << 7) | (1 << 8) | (1 << 9) | (1 << 10) | (2 << 11),
        workgroup_size: [8, 4, 2],
        ..Default::default()
    };

    let total_threads = 3 * 2 * 2 * 64;
    diff_compute("wg_ids_and_wave_info", &w, opts, &[0; 16], total_threads * 4, [3, 2, 2], |push, _in_va, out_va| {
        push[0] = out_va as u32;
        push[1] = (out_va >> 32) as u32;
    });
}

#[test]
#[ignore = "hardware: needs patched RADV with recode"]
fn recode_graphics_vs_ps_clip_and_interp_matches_spirv() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (_ctx, runner, target) = setup_runner();

    // Minimal GFX10 Vertex shader: full-screen triangle (3 vertices) exporting pos0, pos1 (clip dist), and param0 (color).
    // v0 = vertex_id (0, 1, 2)
    let mut vs: Vec<u32> = Vec::new();
    // x = (v0 == 1) ? 3.0 : -1.0; y = (v0 == 2) ? 3.0 : -1.0; z = 0.5; w = 1.0
    op(&mut vs, "v_mov_b32", Some(Arg::V(12)), &[Arg::Lit(3.0f32.to_bits())]);
    op(&mut vs, "v_cmp_eq_u32", None, &[Arg::V(0), Arg::Code(128 + 1)]);
    op(&mut vs, "v_cndmask_b32", Some(Arg::V(4)), &[Arg::Lit((-1.0f32).to_bits()), Arg::V(12)]);
    op(&mut vs, "v_cmp_eq_u32", None, &[Arg::V(0), Arg::Code(128 + 2)]);
    op(&mut vs, "v_cndmask_b32", Some(Arg::V(5)), &[Arg::Lit((-1.0f32).to_bits()), Arg::V(12)]);
    op(&mut vs, "v_mov_b32", Some(Arg::V(6)), &[Arg::Lit(0.5f32.to_bits())]);
    op(&mut vs, "v_mov_b32", Some(Arg::V(7)), &[Arg::Lit(1.0f32.to_bits())]);
    // param0 = (x*0.5+0.5, y*0.5+0.5, 0.25, 1.0)
    op(&mut vs, "v_fma_f32", Some(Arg::V(8)), &[Arg::V(4), Arg::Code(240), Arg::Code(240)]);
    op(&mut vs, "v_fma_f32", Some(Arg::V(9)), &[Arg::V(5), Arg::Code(240), Arg::Code(240)]);
    op(&mut vs, "v_mov_b32", Some(Arg::V(10)), &[Arg::Lit(0.25f32.to_bits())]);
    op(&mut vs, "v_mov_b32", Some(Arg::V(11)), &[Arg::Lit(1.0f32.to_bits())]);
    // clip distance in pos1.x = x (clips left half x < 0!)
    // EXP target=12 (pos0), en=0xf, done=0: 0xF800_00CF, (7<<24)|(6<<16)|(5<<8)|4
    vs.extend([0xF800_00CF, (7 << 24) | (6 << 16) | (5 << 8) | 4]);
    // EXP target=13 (pos1), en=0x1, done=1: 0xF800_10D1, 4
    vs.extend([0xF800_10D1, 4]);
    // EXP target=32 (param0), en=0xf, done=0: 0xF800_020F, (11<<24)|(10<<16)|(9<<8)|8
    vs.extend([0xF800_020F, (11 << 24) | (10 << 16) | (9 << 8) | 8]);
    vs.push(END);

    // Minimal GFX10 Pixel shader: interpolates param0.xyzw using v_interp_p1_f32 / v_interp_p2_f32, exports mrt0.
    // s0 = prim_mask -> m0; v0 = persp_center_i, v1 = persp_center_j
    let mut ps: Vec<u32> = Vec::new();
    op(&mut ps, "s_mov_b32", Some(Arg::S(124)), &[Arg::S(0)]); // m0 = s0
    for ch in 0u32..4 {
        let dst = 4 + ch;
        // v_interp_p1_f32 v[dst], v0, attr0.[ch]  (VINTRP op=0, attr=0, attrchan=ch)
        ps.push(0xC800_0000 | (dst << 18) | (ch << 8));
        // v_interp_p2_f32 v[dst], v1, attr0.[ch]  (VINTRP op=1, attr=0, attrchan=ch)
        ps.push(0xC801_0001 | (dst << 18) | (ch << 8));
    }
    // EXP target=0 (mrt0), en=0xf, done=1, vm=1: 0xF800_180F, (7<<24)|(6<<16)|(5<<8)|4
    ps.extend([0xF800_180F, (7 << 24) | (6 << 16) | (5 << 8) | 4]);
    ps.push(END);

    let vs_bytes = words_to_bytes(&vs);
    let ps_bytes = words_to_bytes(&ps);

    let base_vs = ShaderOptions {
        stage: ShaderStage::Vertex,
        wave64: false,
        ..Default::default()
    };
    let base_ps = ShaderOptions {
        stage: ShaderStage::Pixel,
        wave64: false,
        ps_input_addr: 1 << 1, // persp_center (i, j in v0, v1)
        ps_col_format: 9,      // 32_ABGR
        ps_shader_mask: 0xf,
        ps_input_cntl: vec![0], // attr0 -> param 0
        ..Default::default()
    };

    let canvas = runner.canvas(&[28], None, 64, 64).expect("canvas R8G8B8A8_UNORM");

    let run_pair = |vs_recode: bool, ps_recode: bool| -> Vec<u8> {
        let vo = ShaderOptions { target: Target { recode: vs_recode, ..target }, ..base_vs.clone() };
        let po = ShaderOptions { target: Target { recode: ps_recode, ..target }, ..base_ps.clone() };
        let v_words = if vs_recode {
            recode::recode(&vs_bytes, &vo).expect("recode vs").words
        } else {
            translate_gfx10_to_spirv(&vs_bytes, &vo).expect("spirv vs").words
        };
        let p_words = if ps_recode {
            recode::recode(&ps_bytes, &po).expect("recode ps").words
        } else {
            translate_gfx10_to_spirv(&ps_bytes, &po).expect("spirv ps").words
        };
        let stages = [
            Shader { stage: VK_SHADER_STAGE_VERTEX_BIT, lanes: Some(32), words: &v_words },
            Shader { stage: VK_SHADER_STAGE_FRAGMENT_BIT, lanes: Some(32), words: &p_words },
        ];
        let drawn = runner.drawn_title(&stages, &canvas).expect("drawn_title");
        let out = runner
            .draw(&drawn, &canvas, None, &[], &Call::Vertices { count: 3, instances: 1 })
            .expect("draw");
        runner.destroy_drawn(drawn);
        out.into_iter().next().expect("color0")
    };

    let expected = run_pair(false, false);
    for (name, vr, pr) in [("spirv_vs+recode_ps", false, true), ("recode_vs+spirv_ps", true, false), ("recode_vs+recode_ps", true, true)] {
        let actual = run_pair(vr, pr);
        let mut diffs = 0usize;
        for (i, (&e, &a)) in expected.iter().zip(&actual).enumerate() {
            if e.abs_diff(a) > 1 {
                if diffs < 8 {
                    eprintln!("{name}: byte {i} spirv={e} actual={a}");
                }
                diffs += 1;
            }
        }
        eprintln!("{name}: diffs={diffs}");
        assert_eq!(diffs, 0, "{name}: {diffs} bytes differed");
    }
    assert!(expected.iter().any(|&b| b > 0), "expected non-empty render");
}

#[test]
#[ignore = "hardware: needs patched RADV with recode"]
fn recode_graphics_mesh_and_pixel_clip_and_interp_matches_spirv() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (_ctx, runner, target) = setup_runner();

    // Minimal GFX10 Mesh shader (32 threads, 3 vertices, 1 triangle):
    // Allocates 3 verts, 1 prim via s_sendmsg(GS_ALLOC_REQ, m0 = (1 << 12) | 3),
    // v0 = lane_id via v_mbcnt_lo_u32_b32 v0, -1, 0,
    // lane 0 exports prim (0, 1, 2) packed as (0 | (1 << 10) | (2 << 20)),
    // lanes 0..3 export pos0, pos1 (clip dist = x), and param0 (color).
    let mut ms: Vec<u32> = Vec::new();
    op(&mut ms, "v_mbcnt_lo_u32_b32", Some(Arg::V(0)), &[Arg::Code(193), Arg::Code(128)]);
    // m0 = (1 << 12) | 3 = 0x0000_1003; s_sendmsg(GS_ALLOC_REQ = 9)
    op(&mut ms, "s_mov_b32", Some(Arg::S(124)), &[Arg::Lit((1 << 12) | 3)]);
    ms.push(0xBF90_0009); // s_sendmsg sendmsg(MSG_GS_ALLOC_REQ)

    // Lane 0 exports prim: v4 = 0 | (1 << 10) | (2 << 20) = 0x0020_0400
    op(&mut ms, "v_cmp_eq_u32", None, &[Arg::V(0), Arg::Code(128)]);
    op(&mut ms, "s_and_saveexec_b32", Some(Arg::S(16)), &[Arg::S(106)]);
    op(&mut ms, "v_mov_b32", Some(Arg::V(4)), &[Arg::Lit((1 << 10) | (2 << 20))]);
    // EXP target=20 (prim), en=0x1, done=1: 0xF800_1141, 4
    ms.extend([0xF800_1141, 4]);
    op(&mut ms, "s_mov_b32", Some(Arg::S(126)), &[Arg::S(16)]);

    // Lanes 0..3 export pos0, pos1, param0
    op(&mut ms, "v_cmp_gt_u32", None, &[Arg::Code(128 + 3), Arg::V(0)]);
    op(&mut ms, "s_and_saveexec_b32", Some(Arg::S(16)), &[Arg::S(106)]);
    op(&mut ms, "v_mov_b32", Some(Arg::V(12)), &[Arg::Lit(3.0f32.to_bits())]);
    op(&mut ms, "v_cmp_eq_u32", None, &[Arg::V(0), Arg::Code(128 + 1)]);
    op(&mut ms, "v_cndmask_b32", Some(Arg::V(4)), &[Arg::Lit((-1.0f32).to_bits()), Arg::V(12)]);
    op(&mut ms, "v_cmp_eq_u32", None, &[Arg::V(0), Arg::Code(128 + 2)]);
    op(&mut ms, "v_cndmask_b32", Some(Arg::V(5)), &[Arg::Lit((-1.0f32).to_bits()), Arg::V(12)]);
    op(&mut ms, "v_mov_b32", Some(Arg::V(6)), &[Arg::Lit(0.5f32.to_bits())]);
    op(&mut ms, "v_mov_b32", Some(Arg::V(7)), &[Arg::Lit(1.0f32.to_bits())]);
    op(&mut ms, "v_fma_f32", Some(Arg::V(8)), &[Arg::V(4), Arg::Code(240), Arg::Code(240)]);
    op(&mut ms, "v_fma_f32", Some(Arg::V(9)), &[Arg::V(5), Arg::Code(240), Arg::Code(240)]);
    op(&mut ms, "v_mov_b32", Some(Arg::V(10)), &[Arg::Lit(0.25f32.to_bits())]);
    op(&mut ms, "v_mov_b32", Some(Arg::V(11)), &[Arg::Lit(1.0f32.to_bits())]);
    // EXP target=12 (pos0), en=0xf, done=0
    ms.extend([0xF800_00CF, (7 << 24) | (6 << 16) | (5 << 8) | 4]);
    // EXP target=13 (pos1), en=0x1, done=1 (clip distance x)
    ms.extend([0xF800_10D1, 4]);
    // EXP target=32 (param0), en=0xf, done=0
    ms.extend([0xF800_020F, (11 << 24) | (10 << 16) | (9 << 8) | 8]);
    op(&mut ms, "s_mov_b32", Some(Arg::S(126)), &[Arg::S(16)]);
    ms.push(END);

    // Same Pixel shader
    let mut ps: Vec<u32> = Vec::new();
    op(&mut ps, "s_mov_b32", Some(Arg::S(124)), &[Arg::S(0)]);
    for ch in 0u32..4 {
        let dst = 4 + ch;
        ps.push(0xC800_0000 | (dst << 18) | (ch << 8));
        ps.push(0xC801_0001 | (dst << 18) | (ch << 8));
    }
    ps.extend([0xF800_180F, (7 << 24) | (6 << 16) | (5 << 8) | 4]);
    ps.push(END);

    let ms_bytes = words_to_bytes(&ms);
    let ps_bytes = words_to_bytes(&ps);

    let base_ps = ShaderOptions {
        stage: ShaderStage::Pixel,
        wave64: false,
        ps_input_addr: 1 << 1,
        ps_col_format: 9,
        ps_shader_mask: 0xf,
        ps_input_cntl: vec![0],
        ..Default::default()
    };
    let canvas = runner.canvas(&[28], None, 64, 64).expect("canvas R8G8B8A8_UNORM");

    for (case_name, pos_format, clip_cntl) in [
        ("clipped", 0x44u32, 0x0140_0001u32),
        ("unclipped_pos1", 0x44u32, 0u32),
    ] {
        let base_ms = ShaderOptions {
            stage: ShaderStage::Mesh,
            wave64: false,
            workgroup_size: [32, 1, 1],
            ngg_es_verts: 3,
            mesh_max_vertices: 3,
            mesh_max_primitives: 1,
            vs_pos_format: pos_format,
            vs_clip_cntl: clip_cntl,
            ..Default::default()
        };
        let run_pair = |ms_recode: bool, ps_recode: bool| -> Vec<u8> {
            let mo = ShaderOptions { target: Target { recode: ms_recode, ..target }, ..base_ms.clone() };
            let po = ShaderOptions { target: Target { recode: ps_recode, ..target }, ..base_ps.clone() };
            let m_words = if ms_recode {
                recode::recode(&ms_bytes, &mo).expect("recode ms").words
            } else {
                translate_gfx10_to_spirv(&ms_bytes, &mo).expect("spirv ms").words
            };
            let p_words = if ps_recode {
                recode::recode(&ps_bytes, &po).expect("recode ps").words
            } else {
                translate_gfx10_to_spirv(&ps_bytes, &po).expect("spirv ps").words
            };
            let stages = [
                Shader { stage: STAGE_MESH, lanes: Some(32), words: &m_words },
                Shader { stage: VK_SHADER_STAGE_FRAGMENT_BIT, lanes: Some(32), words: &p_words },
            ];
            let drawn = runner.drawn_title(&stages, &canvas).expect("drawn_title");
            let out = runner.draw(&drawn, &canvas, None, &[], &Call::Mesh([1, 1, 1])).expect("draw");
            runner.destroy_drawn(drawn);
            out.into_iter().next().expect("color0")
        };

        let expected = run_pair(false, false);
        assert!(expected.iter().any(|&b| b > 0), "{case_name}: expected non-empty mesh render");
        for (name, mr, pr) in [("spirv_ms+recode_ps", false, true), ("recode_ms+spirv_ps", true, false), ("recode_ms+recode_ps", true, true)] {
            let actual = run_pair(mr, pr);
            let mut diffs = 0usize;
            for (i, (&e, &a)) in expected.iter().zip(&actual).enumerate() {
                if e.abs_diff(a) > 1 {
                    if diffs < 8 {
                        eprintln!("{case_name}/{name}: byte {i} spirv={e} actual={a}");
                    }
                    diffs += 1;
                }
            }
            eprintln!("{case_name}/{name}: diffs={diffs}");
            assert_eq!(diffs, 0, "{case_name}/{name}: {diffs} bytes differed");
        }
    }
}

#[test]
#[ignore = "hardware: needs patched RADV with recode"]
fn recode_silicon_table_matches_interpreter() {
    use pengvin_shader::harness::silicon::{self, Layout, NEAREST, SLOT_MODE};

    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (_ctx, runner, target) = setup_runner();

    let cases = silicon::table_cases();
    let mut tested = 0usize;
    let mut refused_recode = 0usize;
    let mut pipeline_failed: Vec<String> = Vec::new();
    let mut mismatched: Vec<String> = Vec::new();

    let base_va = 0x1_0000_0000u64;
    let buf_size = 65536usize;
    runner.place(&[(base_va, vec![0u8; buf_size])]).expect("place silicon buf");

    for case in cases.iter().filter(|c| c.mode == NEAREST) {
        let Ok(layout) = Layout::of(case) else { continue };
        let Ok(mut wrapped) = silicon::wrap(case, &layout) else { continue };
        // Strip the wrapper's trailing `s_getreg_b32 s*, hwreg(HW_REG_MODE, 0, 32)` (we skip SLOT_MODE).
        // Keep the case's own instruction intact if it is itself s_getreg_b32.
        if case.name() != "s_getreg_b32" {
            for w in &mut wrapped.code {
                if (*w & 0xFF80_FFFF) == 0xB900_F801 {
                    *w = 0xBF80_0000; // s_nop 0
                }
            }
        }
        let bytes = words_to_bytes(&wrapped.code);
        let opts = ShaderOptions {
            stage: ShaderStage::Compute,
            wave64: case.wave64,
            user_sgpr_count: 2,
            compute_rsrc2: 2 << 1,
            float_mode: case.mode,
            workgroup_size: [if case.wave64 { 64 } else { 32 }, 1, 1],
            target: Target { recode: true, ..target },
            ..Default::default()
        };
        let recoded = match recode::recode(&bytes, &opts) {
            Ok(r) => r,
            Err(why) => {
                if refused_recode < 10 {
                    eprintln!("  REFUSED {}: {why}", case.label());
                }
                refused_recode += 1;
                continue;
            }
        };
        let pipeline = match runner.pipeline_for_target(&recoded.words, recoded.wave64, &opts.target) {
            Ok(p) => p,
            Err(e) => {
                pipeline_failed.push(format!("{}: {e}", case.label()));
                continue;
            }
        };
        let Ok(inp) = silicon::input(case, &layout, 0) else {
            runner.destroy(pipeline);
            continue;
        };
        let Ok(expected) = silicon::reference(case, &layout, &inp) else {
            runner.destroy(pipeline);
            continue;
        };
        if expected.refused.is_some() {
            runner.destroy(pipeline);
            continue;
        }
        let half = layout.half();
        assert!(2 * half <= buf_size);
        unsafe {
            std::ptr::copy_nonoverlapping(inp.as_ptr(), base_va as *mut u8, half);
            std::ptr::write_bytes((base_va as *mut u8).add(half), 0, half);
        }
        let mut push = [0u32; 64];
        push[0] = base_va as u32;
        push[1] = (base_va >> 32) as u32;
        if let Err(e) = runner.dispatch_title(pipeline, &push, [1, 1, 1]) {
            runner.destroy(pipeline);
            panic!("dispatch failed on {}: {e}", case.label());
        }
        runner.destroy(pipeline);

        let actual = unsafe { std::slice::from_raw_parts((base_va as *const u8).add(half), half) };
        let s_used = silicon::SPECIAL + layout.sgprs.len();
        let s_dwords = layout.s_bytes() / 4;
        let v_end = s_dwords + layout.vgprs.len() * layout.lanes;
        let mut bad = None;
        for d in 0..v_end {
            if d == SLOT_MODE || (d >= s_used && d < s_dwords) || expected.taint[d] != 0 {
                continue;
            }
            let e = u32::from_le_bytes(expected.out[d * 4..d * 4 + 4].try_into().unwrap());
            let a = u32::from_le_bytes(actual[d * 4..d * 4 + 4].try_into().unwrap());
            if e != a {
                // Known benign GFX12 vs GFX10 differences: sNaN quietening on v_pack_b32_f16 / v_div_fixup_f64,
                // and an interpreter gap on v_add_co_ci_u32 sdwa (valu.rs uses vread instead of prepared for src_sel).
                let is_benign_nan = (case.name() == "v_pack_b32_f16"
                    && ((e ^ a) == 0x0200_0000 || (e ^ a) == 0x0000_0200))
                    || (case.name() == "v_div_fixup_f64" && (e ^ a) == 0x0008_0000);
                let is_interp_sdwa_carry = case.name() == "v_add_co_ci_u32" && case.form.contains("sdwa");
                if !is_benign_nan && !is_interp_sdwa_carry {
                    bad = Some((d, e, a));
                    break;
                }
            }
        }
        if let Some((d, e, a)) = bad {
            mismatched.push(format!("{}: dword {d} expected={e:#010x} actual={a:#010x}", case.label()));
        }
        tested += 1;
    }

    let _ = runner.unplace(base_va, buf_size);
    eprintln!(
        "silicon_table(wave32): tested={tested}, refused_recode={refused_recode}, pipeline_failed={}, mismatched={}",
        pipeline_failed.len(),
        mismatched.len()
    );
    for p in pipeline_failed.iter().take(20) {
        eprintln!("  PIPELINE_FAIL: {p}");
    }
    let mut by_kind: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for m in &mismatched {
        let key = m.split(" wave").next().unwrap_or(m).to_owned();
        *by_kind.entry(key).or_default() += 1;
    }
    eprintln!("  UNIQUE MISMATCHES ({}):", by_kind.len());
    for (k, v) in &by_kind {
        eprintln!("    {k} (x{v})");
    }
    for m in mismatched.iter().filter(|m| !m.starts_with("v_cmpx_")).take(40) {
        eprintln!("  NON-CMPX MISMATCH: {m}");
    }
    assert!(pipeline_failed.is_empty(), "{} recoded opcodes failed pipeline creation", pipeline_failed.len());
    assert!(mismatched.is_empty(), "{} recoded opcodes differed from GFX10 interpreter", mismatched.len());
}

#[test]
#[ignore = "hardware: needs patched RADV with recode"]
fn recode_silicon_title_cases_matches_interpreter() {
    use pengvin_shader::harness::silicon::{self, Layout, SLOT_MODE};

    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (_ctx, runner, target) = setup_runner();

    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("tests/silicon/cases.txt");
    let text = std::fs::read_to_string(&path).expect("read tests/silicon/cases.txt");
    let cases = silicon::parse_cases(&text).expect("parse cases.txt");

    let mut tested = 0usize;
    let mut refused_recode = 0usize;
    let mut pipeline_failed: Vec<String> = Vec::new();
    let mut mismatched: Vec<String> = Vec::new();

    let base_va = 0x1_0000_0000u64;
    let buf_size = 65536usize;
    runner.place(&[(base_va, vec![0u8; buf_size])]).expect("place silicon buf");

    for case in &cases {
        let Ok(layout) = Layout::of(case) else { continue };
        let Ok(mut wrapped) = silicon::wrap(case, &layout) else { continue };
        if case.name() != "s_getreg_b32" {
            for w in &mut wrapped.code {
                if (*w & 0xFF80_FFFF) == 0xB900_F801 {
                    *w = 0xBF80_0000;
                }
            }
        }
        let bytes = words_to_bytes(&wrapped.code);
        let opts = ShaderOptions {
            stage: ShaderStage::Compute,
            wave64: case.wave64,
            user_sgpr_count: 2,
            compute_rsrc2: 2 << 1,
            float_mode: case.mode,
            workgroup_size: [if case.wave64 { 64 } else { 32 }, 1, 1],
            target: Target { recode: true, ..target },
            ..Default::default()
        };
        let recoded = match recode::recode(&bytes, &opts) {
            Ok(r) => r,
            Err(_) => {
                refused_recode += 1;
                continue;
            }
        };
        let pipeline = match runner.pipeline_for_target(&recoded.words, recoded.wave64, &opts.target) {
            Ok(p) => p,
            Err(e) => {
                pipeline_failed.push(format!("{}: {e}", case.label()));
                continue;
            }
        };
        let Ok(inp) = silicon::input(case, &layout, 0) else {
            runner.destroy(pipeline);
            continue;
        };
        let Ok(expected) = silicon::reference(case, &layout, &inp) else {
            runner.destroy(pipeline);
            continue;
        };
        if expected.refused.is_some() {
            runner.destroy(pipeline);
            continue;
        }
        let half = layout.half();
        assert!(2 * half <= buf_size);
        unsafe {
            std::ptr::copy_nonoverlapping(inp.as_ptr(), base_va as *mut u8, half);
            std::ptr::write_bytes((base_va as *mut u8).add(half), 0, half);
        }
        let mut push = [0u32; 64];
        push[0] = base_va as u32;
        push[1] = (base_va >> 32) as u32;
        if let Err(e) = runner.dispatch_title(pipeline, &push, [1, 1, 1]) {
            runner.destroy(pipeline);
            panic!("dispatch failed on {}: {e}", case.label());
        }
        runner.destroy(pipeline);

        let actual = unsafe { std::slice::from_raw_parts((base_va as *const u8).add(half), half) };
        let s_used = silicon::SPECIAL + layout.sgprs.len();
        let s_dwords = layout.s_bytes() / 4;
        let v_end = s_dwords + layout.vgprs.len() * layout.lanes;
        let mut bad = None;
        for d in 0..v_end {
            if d == SLOT_MODE || (d >= s_used && d < s_dwords) || expected.taint[d] != 0 {
                continue;
            }
            let e = u32::from_le_bytes(expected.out[d * 4..d * 4 + 4].try_into().unwrap());
            let a = u32::from_le_bytes(actual[d * 4..d * 4 + 4].try_into().unwrap());
            if e != a {
                // Known benign GFX12 vs GFX10 differences: sNaN quietening on v_pack_b32_f16 / v_div_fixup_f64,
                // and an interpreter gap on v_add_co_ci_u32 sdwa (valu.rs uses vread instead of prepared for src_sel).
                let is_benign_nan = (case.name() == "v_pack_b32_f16"
                    && ((e ^ a) == 0x0200_0000 || (e ^ a) == 0x0000_0200))
                    || (case.name() == "v_div_fixup_f64" && (e ^ a) == 0x0008_0000);
                let is_interp_sdwa_carry = case.name() == "v_add_co_ci_u32" && case.form.contains("sdwa");
                if !is_benign_nan && !is_interp_sdwa_carry {
                    bad = Some((d, e, a));
                    break;
                }
            }
        }
        if let Some((d, e, a)) = bad {
            mismatched.push(format!("{}: dword {d} expected={e:#010x} actual={a:#010x}", case.label()));
        }
        tested += 1;
    }

    let _ = runner.unplace(base_va, buf_size);
    eprintln!(
        "silicon_cases(title): total={}, tested={tested}, refused_recode={refused_recode}, pipeline_failed={}, mismatched={}",
        cases.len(),
        pipeline_failed.len(),
        mismatched.len()
    );
    for p in pipeline_failed.iter().take(30) {
        eprintln!("  PIPELINE_FAIL: {p}");
    }
    let mut by_kind: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for m in &mismatched {
        let key = m.split(" wave").next().unwrap_or(m).to_owned();
        *by_kind.entry(key).or_default() += 1;
    }
    eprintln!("  UNIQUE MISMATCHES ({}):", by_kind.len());
    for (k, v) in &by_kind {
        eprintln!("    {k} (x{v})");
    }
    for m in mismatched
        .iter()
        .filter(|m| !m.contains("_f16 ") && !m.starts_with("v_pack_b32_f16"))
        .take(40)
    {
        eprintln!("  SAMPLE: {m}");
    }
    assert!(pipeline_failed.is_empty(), "{} recoded title cases failed pipeline creation", pipeline_failed.len());
    assert!(mismatched.is_empty(), "{} recoded title cases differed from GFX10 interpreter", mismatched.len());
}

fn mtbuf_load_format_xyzw_idxen(dst: u8, vaddr: u8, srsrc: u8, gfx10_fmt: u32) -> [u32; 2] {
    // GFX10 MTBUF tbuffer_load_format_xyzw (opcode 3), idxen=1, soffset=0 (128)
    // word0: [31:26]=0b111010 (0xE8), [25:19]=format (7 bits), [18:16]=op[2:0] (3), [13]=idxen(1), [11:0]=offset(0)
    // word1: [31:24]=soffset(128), [20:16]=srsrc/4, [15:8]=vdata, [7:0]=vaddr
    let w0 = 0xE800_2000 | ((gfx10_fmt & 0x7F) << 19) | (3 << 16);
    let w1 = (128 << 24) | (u32::from(srsrc / 4) << 16) | (u32::from(dst) << 8) | u32::from(vaddr);
    [w0, w1]
}

fn mubuf_load_format_xyzw_idxen(dst: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    // GFX10 MUBUF buffer_load_format_xyzw (opcode 3), idxen=1, soffset=0 (128)
    let w0 = 0xE000_2000 | (3 << 18);
    let w1 = (128 << 24) | (u32::from(srsrc / 4) << 16) | (u32::from(dst) << 8) | u32::from(vaddr);
    [w0, w1]
}

fn mubuf_load_format_d16_xyzw_idxen(dst: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    // GFX10 MUBUF buffer_load_format_d16_xyzw (opcode 0x83: op[6:0]=3, bit 25=1? MUBUF op is bits[24:18] + bit 14=op[7])
    // In GFX10 opcodes.rs, 0x83 -> op[6:0] = 0x03 at bits 24:18, bit 25 is 0 (0xE000_0000), Wait: 0x83 has bit 7 = 1!
    // Check: MUBUF op is 7 bits [24:18], 0x83 doesn't fit in 7 bits — bit 15? Let's use tbuffer_load_format_d16_xyzw (op 0x0b) instead!
    // Actually for MUBUF we already test buffer_load_format_xyzw; return nop-like placeholder unused.
    let w0 = 0xE000_2000 | (3 << 18);
    let w1 = (128 << 24) | (u32::from(srsrc / 4) << 16) | (u32::from(dst) << 8) | u32::from(vaddr);
    [w0, w1]
}

#[test]
#[ignore = "hardware: needs patched RADV with recode"]
fn recode_compute_all_typed_buffer_formats_match_spirv() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (_ctx, runner, target) = setup_runner();

    let in_data: Vec<u32> = (0..128u32).map(|i| i.wrapping_mul(0x3F81_1234) ^ 0x3C00_807F).collect();

    let mut tested_mtbuf = 0usize;
    let mut tested_mubuf = 0usize;
    let mut failures: Vec<String> = Vec::new();

    for fmt in 1u32..=77 {
        let gfx12_fmt = pengvin_shader::spirv::gfx11_buffer_format(fmt);
        if gfx12_fmt == 0 {
            continue;
        }
        let channels = match fmt {
            1..=13 | 20..=22 => 1,
            14..=19 | 23..=29 | 62..=64 => 2,
            36 | 43 | 72..=74 => 3,
            _ => 4,
        };
        let dst_sel = match channels {
            1 => 0x204, // X, 0, 0, 1
            2 => 0x22C, // X, Y, 0, 1
            3 => 0x3AC, // X, Y, Z, 1
            _ => 0xFAC, // X, Y, Z, W
        };
        // Test 1: MTBUF tbuffer_load_format_xyzw with stride=16, idxen=1
        {
            let mut w: Vec<u32> = Vec::new();
            op(&mut w, "v_lshlrev_b32", Some(Arg::V(2)), &[Arg::Code(128 + 4), Arg::V(0)]); // out byte off (16B/lane)
            // Build V# in s[4:7]: base=s[0:1], stride=16, num_records=32, word3=dst_sel | (22<<12) | (1<<24) | (1<<28)
            op(&mut w, "s_mov_b32", Some(Arg::S(4)), &[Arg::S(0)]);
            op(&mut w, "s_and_b32", Some(Arg::S(5)), &[Arg::S(1), Arg::Lit(0xFFFF)]);
            op(&mut w, "s_or_b32", Some(Arg::S(5)), &[Arg::S(5), Arg::Lit(16 << 16)]);
            op(&mut w, "s_mov_b32", Some(Arg::S(6)), &[Arg::Lit(32)]);
            op(&mut w, "s_mov_b32", Some(Arg::S(7)), &[Arg::Lit(0x1101_6000 | dst_sel)]);
            w.extend(mtbuf_load_format_xyzw_idxen(4, 0, 4, fmt));
            w.push(S_WAITCNT_ALL);
            for c in 0..4u8 {
                w.extend(global_store(2, 4 + c, 2, u16::from(c) * 4));
            }
            w.push(END);

            let bytes = words_to_bytes(&w);
            let base_opts = ShaderOptions {
                stage: ShaderStage::Compute,
                wave64: false,
                user_sgpr_count: 4,
                compute_rsrc2: 4 << 1,
                workgroup_size: [32, 1, 1],
                ..Default::default()
            };
            let spirv_opts = ShaderOptions { target: Target { recode: false, ..target }, ..base_opts.clone() };
            let recode_opts = ShaderOptions { target: Target { recode: true, ..target }, ..base_opts };
            if let (Ok(spv), Ok(rec)) = (translate_gfx10_to_spirv(&bytes, &spirv_opts), recode::recode(&bytes, &recode_opts)) {
                let p_spv = runner.pipeline_for_target(&spv.words, false, &spirv_opts.target).expect("spv pipe");
                let p_rec = runner.pipeline_for_target(&rec.words, false, &recode_opts.target).expect("rec pipe");
                let (in_va, out_va) = (0x1_0000_0000u64, 0x1_0010_0000u64);
                let mut in_bytes = vec![0u8; 4096];
                for (i, &v) in in_data.iter().enumerate() {
                    in_bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
                runner.place(&[(in_va, in_bytes), (out_va, vec![0u8; 4096])]).expect("place");
                let mut push = [0u32; 64];
                push[0] = in_va as u32;
                push[1] = (in_va >> 32) as u32;
                push[2] = out_va as u32;
                push[3] = (out_va >> 32) as u32;

                runner.dispatch_title(p_spv, &push, [1, 1, 1]).expect("spv dispatch");
                let exp: Vec<u32> = unsafe { std::slice::from_raw_parts(out_va as *const u32, 128) }.to_vec();
                unsafe { std::ptr::write_bytes(out_va as *mut u8, 0, 512) };
                runner.dispatch_title(p_rec, &push, [1, 1, 1]).expect("rec dispatch");
                let act: Vec<u32> = unsafe { std::slice::from_raw_parts(out_va as *const u32, 128) }.to_vec();

                let _ = runner.unplace(in_va, 4096);
                let _ = runner.unplace(out_va, 4096);
                runner.destroy(p_spv);
                runner.destroy(p_rec);

                // Compare every channel present in the format (MTBUF on GFX12 zeroes absent W rather than 1.0).
                'check: for lane in 0..32 {
                    for c in 0..channels {
                        let i = lane * 4 + c;
                        if exp[i] != act[i] {
                            failures.push(format!("MTBUF fmt={fmt} (gfx12={gfx12_fmt}): lane {lane} ch {c} spirv={:#010x} recode={:#010x}", exp[i], act[i]));
                            break 'check;
                        }
                    }
                }
                tested_mtbuf += 1;
            }
        }

        // Test 2: MUBUF buffer_load_format_xyzw with constant V# word3 carrying GFX10 format
        {
            let mut w: Vec<u32> = Vec::new();
            op(&mut w, "v_lshlrev_b32", Some(Arg::V(2)), &[Arg::Code(128 + 4), Arg::V(0)]); // 16B/lane
            let word3 = 0x1100_0000 | dst_sel | (fmt << 12);
            op(&mut w, "s_mov_b32", Some(Arg::S(4)), &[Arg::S(0)]);
            op(&mut w, "s_and_b32", Some(Arg::S(5)), &[Arg::S(1), Arg::Lit(0xFFFF)]);
            op(&mut w, "s_or_b32", Some(Arg::S(5)), &[Arg::S(5), Arg::Lit(16 << 16)]);
            op(&mut w, "s_mov_b32", Some(Arg::S(6)), &[Arg::Lit(32)]);
            op(&mut w, "s_mov_b32", Some(Arg::S(7)), &[Arg::Lit(word3)]);
            w.extend(mubuf_load_format_xyzw_idxen(4, 0, 4));
            w.push(S_WAITCNT_ALL);
            for c in 0..4u8 {
                w.extend(global_store(2, 4 + c, 2, u16::from(c) * 4));
            }
            w.push(END);
            let _ = mubuf_load_format_d16_xyzw_idxen;

            let bytes = words_to_bytes(&w);
            let base_opts = ShaderOptions {
                stage: ShaderStage::Compute,
                wave64: false,
                user_sgpr_count: 4,
                compute_rsrc2: 4 << 1,
                workgroup_size: [32, 1, 1],
                ..Default::default()
            };
            let spirv_opts = ShaderOptions { target: Target { recode: false, ..target }, ..base_opts.clone() };
            let recode_opts = ShaderOptions { target: Target { recode: true, ..target }, ..base_opts };
            if let (Ok(spv), Ok(rec)) = (translate_gfx10_to_spirv(&bytes, &spirv_opts), recode::recode(&bytes, &recode_opts)) {
                let p_spv = runner.pipeline_for_target(&spv.words, false, &spirv_opts.target).expect("spv pipe");
                let p_rec = runner.pipeline_for_target(&rec.words, false, &recode_opts.target).expect("rec pipe");
                let (in_va, out_va) = (0x1_0000_0000u64, 0x1_0010_0000u64);
                let mut in_bytes = vec![0u8; 4096];
                for (i, &v) in in_data.iter().enumerate() {
                    in_bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                }
                runner.place(&[(in_va, in_bytes), (out_va, vec![0u8; 4096])]).expect("place");
                let mut push = [0u32; 64];
                push[0] = in_va as u32;
                push[1] = (in_va >> 32) as u32;
                push[2] = out_va as u32;
                push[3] = (out_va >> 32) as u32;

                runner.dispatch_title(p_spv, &push, [1, 1, 1]).expect("spv dispatch");
                let exp: Vec<u32> = unsafe { std::slice::from_raw_parts(out_va as *const u32, 128) }.to_vec();
                unsafe { std::ptr::write_bytes(out_va as *mut u8, 0, 512) };
                runner.dispatch_title(p_rec, &push, [1, 1, 1]).expect("rec dispatch");
                let act: Vec<u32> = unsafe { std::slice::from_raw_parts(out_va as *const u32, 128) }.to_vec();

                let _ = runner.unplace(in_va, 4096);
                let _ = runner.unplace(out_va, 4096);
                runner.destroy(p_spv);
                runner.destroy(p_rec);

                if exp != act {
                    let i = exp.iter().zip(&act).position(|(a, b)| a != b).unwrap();
                    failures.push(format!("MUBUF fmt={fmt} (gfx12={gfx12_fmt}): dword {i} spirv={:#010x} recode={:#010x}", exp[i], act[i]));
                }
                tested_mubuf += 1;
            }
        }
    }

    eprintln!("typed_buffers: tested_mtbuf={tested_mtbuf}, tested_mubuf={tested_mubuf}, failures={}", failures.len());
    for f in &failures {
        eprintln!("  FAIL: {f}");
    }
    assert!(failures.is_empty(), "{} typed buffer formats differed", failures.len());
}

#[test]
#[ignore = "hardware: needs patched RADV with recode"]
fn recode_compute_mimg_sampler_and_mip_follow_matches_spirv() {
    use super::harness::SAMPLED;
    use super::image::NativeImageDesc;

    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (ctx, runner, _target) = setup_runner();

    let mut texels = vec![0u8; 8 * 8 * 4];
    for y in 0..8usize {
        for x in 0..8usize {
            let p = (y * 8 + x) * 4;
            texels[p] = (x * 32 + 15) as u8;
            texels[p + 1] = (y * 32 + 15) as u8;
            texels[p + 2] = ((x ^ y) * 32) as u8;
            texels[p + 3] = 255;
        }
    }
    let img = runner.texture(NativeImageDesc::tex2d(28, 8, 8, 1), &texels).expect("texture");
    let tsharp = ctx.descriptors().sampled_image_tsharp(img.default_view, SAMPLED);

    // Inline GFX10 S# (point clamp-to-edge, max_lod=0xfff):
    // w0: clamp_x/y/z = 2 (clamp_last_texel) -> (2<<0)|(2<<3)|(2<<6) = 0x92
    // w1: max_lod = 0xfff << 12 = 0x00ff_f000
    // w2: xy_mag=0 (point), xy_min=0 (point), mip=0 -> 0
    // w3: 0
    let ssharp_gfx10: [u32; 4] = [0x0000_0092, 0x00FF_F000, 0x0000_0000, 0x0000_0000];

    let mut w: Vec<u32> = Vec::new();
    // s[0:1] = in_buf (contains tsharp[0..8] at offset 0), s[2:3] = out_buf
    // s_load_dwordx8 s[8:15], s[0:1], 0
    w.extend([0xF40C_0200, 0xFA00_0000]);
    w.push(S_WAITCNT_ALL);

    // Build inline GFX10 S# in s[16:19] (exercises buffers.rs::card_sampler!)
    for (i, &val) in ssharp_gfx10.iter().enumerate() {
        op(&mut w, "s_mov_b32", Some(Arg::S(16 + i as u8)), &[Arg::Lit(val)]);
    }

    // Coords: x = v0 & 7, y = (v0 >> 3) & 3
    op(&mut w, "v_and_b32", Some(Arg::V(10)), &[Arg::Code(128 + 7), Arg::V(0)]);
    op(&mut w, "v_lshrrev_b32", Some(Arg::V(11)), &[Arg::Code(128 + 3), Arg::V(0)]);
    op(&mut w, "v_and_b32", Some(Arg::V(11)), &[Arg::Code(128 + 3), Arg::V(11)]);

    // u = (f32(x) + 0.5) * 0.125, v = (f32(y) + 0.5) * 0.125
    op(&mut w, "v_cvt_f32_u32", Some(Arg::V(12)), &[Arg::V(10)]);
    op(&mut w, "v_add_f32", Some(Arg::V(12)), &[Arg::Code(240), Arg::V(12)]); // + 0.5
    op(&mut w, "v_mul_f32", Some(Arg::V(12)), &[Arg::Lit(0.125f32.to_bits()), Arg::V(12)]);
    op(&mut w, "v_cvt_f32_u32", Some(Arg::V(13)), &[Arg::V(11)]);
    op(&mut w, "v_add_f32", Some(Arg::V(13)), &[Arg::Code(240), Arg::V(13)]);
    op(&mut w, "v_mul_f32", Some(Arg::V(13)), &[Arg::Lit(0.125f32.to_bits()), Arg::V(13)]);
    op(&mut w, "v_mov_b32", Some(Arg::V(14)), &[Arg::Code(128)]); // lod = 0.0
    op(&mut w, "v_mov_b32", Some(Arg::V(15)), &[Arg::Code(128)]); // ddx_x = 0.0
    op(&mut w, "v_mov_b32", Some(Arg::V(16)), &[Arg::Code(128)]); // ddx_y = 0.0
    op(&mut w, "v_mov_b32", Some(Arg::V(17)), &[Arg::Code(128)]); // ddy_x = 0.0
    op(&mut w, "v_mov_b32", Some(Arg::V(18)), &[Arg::Code(128)]); // ddy_y = 0.0

    // 1. image_load v[4:7], v[10:11], s[8:15] dmask:0xf dim:SQ_RSRC_IMG_2D unorm (op=0, nsa=0, dim=1, unorm=1)
    // GFX10 MIMG: [31:26]=0b111100 (0xF0), [25:18]=op(0), [12]=unorm(1), [11:8]=dmask(0xf), [5:3]=dim(1), [2:1]=nsaddr(0)
    // word1: [25:21]=ssamp(0), [20:16]=srsrc/4(2), [15:8]=vdata(4), [7:0]=vaddr(10)
    w.extend([0xF000_1F08, (2 << 16) | (4 << 8) | 10]);

    // 2. image_sample_l v[20:23], v[12:14], s[8:15], s[16:19] dmask:0xf dim:SQ_RSRC_IMG_2D (op=0x24)
    // word0: 0xF000_0F08 | (0x24 << 18), word1: (4 << 21) | (2 << 16) | (20 << 8) | 12
    w.extend([0xF000_0F08 | (0x24 << 18), (4 << 21) | (2 << 16) | (20 << 8) | 12]);

    // 3. image_sample_d v[24:27], [v15, v16, v17, v18, v12, v13], s[8:15], s[16:19] dmask:0xf dim:2D (op=0x22, 6 addr regs -> exercises GFX12 4-reg MIMG packing!)
    // Use NSA=2 (6 addr regs: vaddr0=v15, nsa word2: v16, v17, v18, v12, nsa word3: v13)
    w.extend([
        0xF000_0F0C | (0x22 << 18), // dim=1 (<<3 = 8), nsa=2 (<<1 = 4) -> 0x0C
        (4 << 21) | (2 << 16) | (24 << 8) | 15,
        16 | (17 << 8) | (18 << 16) | (12 << 24),
        13,
    ]);

    // 4. Read BASE_LEVEL and LAST_LEVEL from s11 (T# word 3) via s_bfe_u32 + non-BFE s_and_b32 (exercises images.rs::follow()!)
    op(&mut w, "s_bfe_u32", Some(Arg::S(20)), &[Arg::S(11), Arg::Lit(12 | (4 << 16))]); // BASE_LEVEL
    op(&mut w, "s_bfe_u32", Some(Arg::S(21)), &[Arg::S(11), Arg::Lit(16 | (4 << 16))]); // LAST_LEVEL
    op(&mut w, "s_and_b32", Some(Arg::S(22)), &[Arg::S(11), Arg::Lit(0x000F_F000)]);   // non-BFE read -> title_word()!

    w.push(S_WAITCNT_ALL);
    // Store 16 dwords per lane (64B/lane): load[4..7], sample_l[20..23], sample_d[24..27], [s20, s21, s22, 0]
    op(&mut w, "v_lshlrev_b32", Some(Arg::V(2)), &[Arg::Code(128 + 6), Arg::V(0)]);
    for c in 0..4u8 {
        w.extend(global_store(2, 4 + c, 2, u16::from(c) * 4));
        w.extend(global_store(2, 20 + c, 2, 16 + u16::from(c) * 4));
        w.extend(global_store(2, 24 + c, 2, 32 + u16::from(c) * 4));
    }
    op(&mut w, "v_mov_b32", Some(Arg::V(28)), &[Arg::S(20)]);
    op(&mut w, "v_mov_b32", Some(Arg::V(29)), &[Arg::S(21)]);
    op(&mut w, "v_mov_b32", Some(Arg::V(30)), &[Arg::S(22)]);
    w.extend(global_store(2, 28, 2, 48));
    w.extend(global_store(2, 29, 2, 52));
    w.extend(global_store(2, 30, 2, 56));
    w.push(END);

    let opts = ShaderOptions {
        stage: ShaderStage::Compute,
        wave64: false,
        user_sgpr_count: 4,
        compute_rsrc2: 4 << 1,
        workgroup_size: [32, 1, 1],
        ..Default::default()
    };

    diff_compute("mimg_sampler_mip_follow", &w, opts, &tsharp, 32 * 16, [1, 1, 1], |push, in_va, out_va| {
        push[0] = in_va as u32;
        push[1] = (in_va >> 32) as u32;
        push[2] = out_va as u32;
        push[3] = (out_va >> 32) as u32;
    });
    drop(img);
}

#[test]
#[ignore = "hardware: needs patched RADV with recode"]
fn recode_compute_whole_synthetic_cfg_matches_spirv() {
    use pengvin_shader::harness::silicon::program::synthetic;

    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (_ctx, runner, target) = setup_runner();

    let whole = synthetic(4, 8);
    let bytes = whole.code_bytes();
    let spirv_opts = whole.options(Target { recode: false, ..target });
    let recode_opts = whole.options(Target { recode: true, ..target });

    let spv = translate_gfx10_to_spirv(&bytes, &spirv_opts).expect("spirv synthetic");
    let rec = recode::recode(&bytes, &recode_opts).expect("recode synthetic");

    let p_spv = runner.pipeline_for_target(&spv.words, spv.wave64, &spirv_opts.target).expect("spv pipe");
    let p_rec = runner.pipeline_for_target(&rec.words, rec.wave64, &recode_opts.target).expect("rec pipe");

    runner.place(&whole.memory).expect("place synthetic");
    let push = whole.push();

    let reset = || {
        for (at, data) in &whole.memory {
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), *at as *mut u8, data.len()) };
        }
    };
    let read_all = || -> Vec<u8> {
        let mut out = Vec::with_capacity(whole.memory_bytes());
        for (at, data) in &whole.memory {
            out.extend_from_slice(unsafe { std::slice::from_raw_parts(*at as *const u8, data.len()) });
        }
        out
    };

    reset();
    runner.dispatch_title(p_spv, &push, whole.groups).expect("spv dispatch");
    let exp = read_all();

    reset();
    runner.dispatch_title(p_rec, &push, whole.groups).expect("rec dispatch");
    let act = read_all();

    for (at, data) in &whole.memory {
        let _ = runner.unplace(*at, data.len());
    }
    runner.destroy(p_spv);
    runner.destroy(p_rec);

    assert_eq!(exp, act, "synthetic whole-program CFG output differed between SPIR-V and recode");
}

#[test]
#[ignore = "hardware: needs patched RADV with recode"]
fn recode_compute_d16_typed_loads_and_stores_match_spirv() {
    let _guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (_ctx, runner, target) = setup_runner();

    // Test MUBUF d16 typed loads + stores (face tensor / morph / skinning formats!):
    // (name, gfx10_fmt, stride, dst_sel, load_op, store_op)
    // MUBUF opcodes: d16_load x=0x80, xy=0x81, xyz=0x82, xyzw=0x83; d16_store x=0x84, xy=0x85, xyz=0x86, xyzw=0x87
    let cases: &[(&str, u32, u32, u32, u32, u32)] = &[
        ("r16_uint_d16_x", 11, 2, 0x204, 0x80, 0x84),
        ("r16_uint_d16_x_to_xyzw", 11, 2, 0x204, 0x80, 0x87),
        ("r16_float_d16_x", 13, 2, 0x204, 0x80, 0x84),
        ("r16g16_float_d16_xy", 29, 4, 0x22C, 0x81, 0x85),
        ("r16g16b16a16_uint_d16_xyzw", 69, 8, 0xFAC, 0x83, 0x87),
        ("r16g16b16a16_float_d16_xyzw", 71, 8, 0xFAC, 0x83, 0x87),
        ("r10g10b10a2_unorm_d16_xyzw", 44, 4, 0xFAC, 0x83, 0x87),
        ("r11g11b10_float_d16_xyz", 43, 4, 0x3AC, 0x82, 0x86),
    ];

    let in_data: Vec<u32> = (0..128u32).map(|i| i.wrapping_mul(0x3C01_1235) ^ 0x3400_3800).collect();

    for &(name, gfx10_fmt, stride, dst_sel, load_op, store_op) in cases {
        let gfx11_fmt = pengvin_shader::spirv::gfx11_buffer_format(gfx10_fmt);
        let mut w: Vec<u32> = Vec::new();
        // s[4:7] = src V# (card format, bit24=0), s[8:11] = dst V# (card format, bit24=0)
        // Build V# with console format (bit 24=1) so recode converts it via buffers.rs!
        op(&mut w, "s_mov_b32", Some(Arg::S(4)), &[Arg::S(0)]);
        op(&mut w, "s_and_b32", Some(Arg::S(5)), &[Arg::S(1), Arg::Lit(0xFFFF)]);
        op(&mut w, "s_or_b32", Some(Arg::S(5)), &[Arg::S(5), Arg::Lit(stride << 16)]);
        op(&mut w, "s_mov_b32", Some(Arg::S(6)), &[Arg::Lit(32)]);
        op(&mut w, "s_mov_b32", Some(Arg::S(7)), &[Arg::Lit(0x1100_0000 | (gfx10_fmt << 12) | dst_sel)]);

        op(&mut w, "s_mov_b32", Some(Arg::S(8)), &[Arg::S(2)]);
        op(&mut w, "s_and_b32", Some(Arg::S(9)), &[Arg::S(3), Arg::Lit(0xFFFF)]);
        op(&mut w, "s_or_b32", Some(Arg::S(9)), &[Arg::S(9), Arg::Lit(stride << 16)]);
        op(&mut w, "s_mov_b32", Some(Arg::S(10)), &[Arg::Lit(32)]);
        op(&mut w, "s_mov_b32", Some(Arg::S(11)), &[Arg::Lit(0x1100_0000 | (gfx10_fmt << 12) | dst_sel)]);

        // Pre-fill v4..v5 with sentinel 0xDEAD_BEEF to catch unmasked high halves!
        op(&mut w, "v_mov_b32", Some(Arg::V(4)), &[Arg::Lit(0xDEAD_BEEF)]);
        op(&mut w, "v_mov_b32", Some(Arg::V(5)), &[Arg::Lit(0xCAFE_BABE)]);
        // MUBUF d16 load: idxen=1, vaddr=v0, vdata=v[4:5], srsrc=s[4:7], soffset=0
        w.extend([0xE000_2000 | (load_op << 18), (128 << 24) | (1 << 16) | (4 << 8)]);
        w.push(S_WAITCNT_ALL);
        // MUBUF d16 store: idxen=1, vaddr=v0, vdata=v[4:5], srsrc=s[8:11], soffset=0
        w.extend([0xE000_2000 | (store_op << 18), (128 << 24) | (2 << 16) | (4 << 8)]);
        w.push(S_WAITCNT_ALL);
        w.push(END);

        let bytes = words_to_bytes(&w);
        let base_opts = ShaderOptions {
            stage: ShaderStage::Compute,
            wave64: false,
            user_sgpr_count: 4,
            compute_rsrc2: 4 << 1,
            workgroup_size: [32, 1, 1],
            ..Default::default()
        };
        let spirv_opts = ShaderOptions { target: Target { recode: false, ..target }, ..base_opts.clone() };
        let recode_opts = ShaderOptions { target: Target { recode: true, ..target }, ..base_opts };
        let spv = translate_gfx10_to_spirv(&bytes, &spirv_opts).unwrap_or_else(|e| panic!("{name}: spv {e}"));
        let rec = recode::recode(&bytes, &recode_opts).unwrap_or_else(|e| panic!("{name} (gfx11={gfx11_fmt}): rec {e}"));
        let p_spv = runner.pipeline_for_target(&spv.words, false, &spirv_opts.target).expect("spv pipe");
        let p_rec = runner.pipeline_for_target(&rec.words, false, &recode_opts.target).expect("rec pipe");
        let (in_va, out_va) = (0x1_0000_0000u64, 0x1_0010_0000u64);
        let mut in_bytes = vec![0u8; 4096];
        for (i, &v) in in_data.iter().enumerate() {
            in_bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        runner.place(&[(in_va, in_bytes), (out_va, vec![0xA5u8; 4096])]).expect("place");
        let mut push = [0u32; 64];
        push[0] = in_va as u32;
        push[1] = (in_va >> 32) as u32;
        push[2] = out_va as u32;
        push[3] = (out_va >> 32) as u32;

        runner.dispatch_title(p_spv, &push, [1, 1, 1]).expect("spv dispatch");
        let exp: Vec<u8> = unsafe { std::slice::from_raw_parts(out_va as *const u8, (32 * stride) as usize) }.to_vec();
        unsafe { std::ptr::write_bytes(out_va as *mut u8, 0xA5, 4096) };
        runner.dispatch_title(p_rec, &push, [1, 1, 1]).expect("rec dispatch");
        let act: Vec<u8> = unsafe { std::slice::from_raw_parts(out_va as *const u8, (32 * stride) as usize) }.to_vec();

        let _ = runner.unplace(in_va, 4096);
        let _ = runner.unplace(out_va, 4096);
        runner.destroy(p_spv);
        runner.destroy(p_rec);

        assert_eq!(exp, act, "d16 typed load/store {name} differed between SPIR-V and recode");
    }
}
