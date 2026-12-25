//! GFX10.3 (RDNA 2) native S13 replay: the native module against the direct
//! translation (fast shaders off) on identical synthetic inputs. Run with
//! TITLE_DIR --expect-selected; add --candidate-first to reverse creation order,
//! --parity-only to skip the paired GPU timings.
#[path = "support/export.rs"]
mod export;
#[path = "../src/d3d12x/native/s13.rs"]
mod matcher;
use export::spv;
use pengvin_gpu::d3d12x::{encode_typed_buffer_vsharp, precompile, shipped};
use pengvin_gpu::vk::{VkContext, ffi::VkPipeline, harness::Runner};
use pengvin_shader::{
    HostGfx, ShaderOptions, fspx_compute_slices, spirv::table_cbv_resources,
    translate_gfx10_to_spirv,
};
use std::error::Error;
use std::path::Path;

const SHIPPED_ROOTS: &[u8] = include_bytes!("../../../first-uses/native-roots.bin");
// Identity VA of the arena. Push words and table pointers are 32-bit, so it stays below 4 GiB.
const BASE: u64 = 0x2000_0000;
const ARENA_MAX: usize = 16 << 20;
const GUARD: u32 = 0xdead_beef;
const BLOCKS: usize = 128;

// Host image of the arena: `base` is its VA, so the GPU and the host share addresses.
struct Arena {
    base: u64,
    buf: Vec<u8>,
    cursor: usize,
}

impl Arena {
    fn new(base: u64, size: usize) -> Self {
        Self {
            base,
            buf: vec![0; size],
            cursor: 0x1000,
        }
    }

    fn alloc(&mut self, bytes: usize, align: usize) -> u64 {
        let mask = align.max(16) - 1;
        self.cursor = (self.cursor + mask) & !mask;
        let at = self.cursor;
        self.cursor += bytes;
        assert!(self.cursor <= self.buf.len(), "arena overflow");
        self.base + at as u64
    }

    fn write_u32(&mut self, va: u64, val: u32) {
        let off = (va - self.base) as usize;
        self.buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    fn write_f32(&mut self, va: u64, val: f32) {
        self.write_u32(va, val.to_bits());
    }

    fn write_u32s(&mut self, va: u64, vals: &[u32]) {
        for (i, &v) in vals.iter().enumerate() {
            self.write_u32(va + (i * 4) as u64, v);
        }
    }

    fn write_f32s(&mut self, va: u64, vals: &[f32]) {
        for (i, &v) in vals.iter().enumerate() {
            self.write_f32(va + (i * 4) as u64, v);
        }
    }
}

// The title's structured-buffer V#: base, stride, records, and word 3 as the title sets it.
// Local copy: the crate's encoder is crate-private.
fn structured(va: u64, records: u32, stride: u32) -> [u32; 4] {
    [
        va as u32,
        ((va >> 32) as u32 & 0xFFFF) | ((stride & 0x3FFF) << 16),
        records,
        0xFAC | (20 << 12) | (1 << 24) | (1 << 28),
    ]
}

struct Scenario {
    arena: Vec<u8>,
    push: [u32; 64],
    groups: [u32; 3],
    out_pos: u64,
    out_pos_dwords: usize,
    out_uav: u64,
    out_uav_dwords: usize,
    written_pos: Vec<bool>,
    written_uav: Vec<bool>,
}

// mode: 0 = mixed batches (raw and quantized positions, all three normal/tangent packings, rigid, 4-bone
// and 8-bone, bitset remap, local matrix, deform active/inactive/bad corner, velocity on and off);
// 1 = rigid; 2 = 4-bone skinned; 3 = active hexahedral deform; 4 = subnormal and FMA-underflow torture.
fn build(verts: u32, mode: u32) -> Scenario {
    let raw_bytes = (8 * 1024 * 1024).max((verts as usize) * 192 + 512 * 1024);
    let arena_bytes = (raw_bytes + 65_535) & !65_535;
    let mut a = Arena::new(BASE, arena_bytes);

    let table0_va = a.alloc(0x400, 64);
    let table1_va = a.alloc(0x200, 64);
    let bindless_va = a.alloc(0x1000, 64);

    // Bone palette: 32 bones (current 0..15, prev 16..31), stride 48 bytes.
    let palette_va = a.alloc(32 * 48, 64);
    for b in 0..32u32 {
        let ang = (b as f32) * 0.23 + 0.15;
        let (s, c) = ang.sin_cos();
        let tx = (b as f32) * 0.12 - 0.5;
        let ty = (b as f32) * -0.07 + 0.3;
        let tz = (b as f32) * 0.05 + 0.1;
        let row0 = [c, -s, 0.0, tx];
        let row1 = [s, c, 0.0, ty];
        let row2 = [0.0, 0.0, 1.0, tz];
        let off = palette_va + (b as u64) * 48;
        a.write_f32s(off, &row0);
        a.write_f32s(off + 16, &row1);
        a.write_f32s(off + 32, &row2);
    }
    if mode == 4 {
        // Bones exercising FP32 denormals, min/max/clamp, and pre-rounding FMA underflow.
        let pos_sub = f32::from_bits(0x0000_0001);
        let neg_sub = f32::from_bits(0x8000_0001);
        let max_sub = f32::from_bits(0x007f_ffff);
        let neg_max_sub = f32::from_bits(0x807f_ffff);
        let flt_min = f32::from_bits(0x0080_0000);
        let just_under_one = f32::from_bits(0x3f7f_ffff);
        let neg_just_under_one = f32::from_bits(0xbf7f_ffff);
        let write_bone = |a: &mut Arena, b: u32, r0: [f32; 4], r1: [f32; 4], r2: [f32; 4]| {
            let off = palette_va + (b as u64) * 48;
            a.write_f32s(off, &r0);
            a.write_f32s(off + 16, &r1);
            a.write_f32s(off + 32, &r2);
        };
        // Bone 1 / 17: pure identity (passes subnormal inputs through fma(1.0, x, 0.0)).
        write_bone(
            &mut a,
            1,
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        );
        write_bone(
            &mut a,
            17,
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        );
        // Bone 2 / 18: r0_nonzero, and cur/prev_diag_min must flush subnormal minima to 0.0 under FTZ.
        write_bone(
            &mut a,
            2,
            [1.0, 0.0, 0.0, 5.0],
            [0.0, pos_sub, 0.0, 3.0],
            [0.0, 0.0, neg_sub, 2.0],
        );
        write_bone(
            &mut a,
            18,
            [1.0, 0.0, 0.0, 4.0],
            [0.0, max_sub, 0.0, 2.0],
            [0.0, 0.0, neg_sub, 1.0],
        );
        // Bone 3 / 19: pre-rounding FMA underflow boundary.
        write_bone(
            &mut a,
            3,
            [just_under_one, 0.0, 0.0, 0.0],
            [0.0, neg_just_under_one, 0.0, -0.0],
            [0.0, 0.0, just_under_one, flt_min],
        );
        write_bone(
            &mut a,
            19,
            [just_under_one, 0.0, 0.0, 0.0],
            [0.0, neg_just_under_one, 0.0, 0.0],
            [0.0, 0.0, just_under_one, 0.0],
        );
        // Bone 4 / 20: tiny diagonal, so the squared length is subnormal and inversesqrt(0.0) under FTZ.
        write_bone(
            &mut a,
            4,
            [1e-22, 0.0, 0.0, pos_sub],
            [0.0, 1e-22, 0.0, max_sub],
            [0.0, 0.0, 1e-22, neg_max_sub],
        );
        write_bone(
            &mut a,
            20,
            [1e-22, 0.0, 0.0, 0.0],
            [0.0, 1e-22, 0.0, 0.0],
            [0.0, 0.0, 1e-22, 0.0],
        );
        // Bone 5 / 21: identity with a subnormal translation delta (subnormal velocity).
        write_bone(
            &mut a,
            5,
            [1.0, 0.0, 0.0, pos_sub],
            [0.0, 1.0, 0.0, max_sub],
            [0.0, 0.0, 1.0, neg_max_sub],
        );
        write_bone(
            &mut a,
            21,
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        );
    }

    // ByteAddressBuffer: bitset remap at offset 0..256, local/deform/rigid matrices at 256 and 512.
    let byte_buf_va = a.alloc(1024, 64);
    // Bitset remap at offset 0: 16-bit mask 0x00ff (bits 0..7 set), base rank 1 -> maps 0..7 -> 2..9.
    a.write_u32(byte_buf_va, 0x0001_00ff);
    a.write_u32(byte_buf_va + 4, 0x0009_00ff);
    for (slot_off, sentinels) in [(256u64, false), (512u64, true)] {
        let base = byte_buf_va + slot_off;
        // L0..L3 (0..63): slight rotation and translation.
        a.write_f32s(base, &[0.98, 0.199, 0.0, 0.0]);
        a.write_f32s(base + 16, &[-0.199, 0.98, 0.0, 0.0]);
        a.write_f32s(base + 32, &[0.0, 0.0, 1.0, 0.0]);
        a.write_f32s(base + 48, &[0.25, -0.15, 0.4, 0.0]);
        // def_m0..def_m2 (64..111).
        a.write_f32s(base + 64, &[1.02, 0.03, -0.02, 0.0]);
        a.write_f32s(base + 80, &[-0.03, 0.99, 0.04, 0.0]);
        a.write_f32s(base + 96, &[0.02, -0.04, 1.01, 0.0]);
        // R (128..175): rigid velocity matrix; the low bits of R.r0.x and R.r0.y are sentinels.
        let r00 = if sentinels {
            1.0f32.to_bits() | 1
        } else {
            1.0f32.to_bits() & !1
        };
        let r01 = if sentinels {
            0.01f32.to_bits() | 1
        } else {
            0.01f32.to_bits() & !1
        };
        a.write_u32s(base + 128, &[r00, r01, 0.0f32.to_bits(), 0.1f32.to_bits()]);
        a.write_f32s(base + 144, &[-0.01, 1.0, 0.0, -0.05]);
        a.write_f32s(base + 160, &[0.0, 0.0, 1.0, 0.02]);
    }
    if mode == 4 {
        let pos_sub = f32::from_bits(0x0000_0001);
        let max_sub = f32::from_bits(0x007f_ffff);
        let neg_sub = f32::from_bits(0x8000_0001);
        let just_under_one = f32::from_bits(0x3f7f_ffff);
        // Local/deform block at +256: FMA-boundary local matrix and subnormal deform scale.
        let base = byte_buf_va + 256;
        a.write_f32s(base, &[just_under_one, 0.0, 0.0, 0.0]);
        a.write_f32s(base + 16, &[0.0, 1.0, 0.0, 0.0]);
        a.write_f32s(base + 32, &[0.0, 0.0, just_under_one, 0.0]);
        a.write_f32s(base + 48, &[pos_sub, max_sub, neg_sub, 0.0]);
        a.write_f32s(base + 64, &[just_under_one, 0.0, 0.0, 0.0]);
        a.write_f32s(base + 80, &[0.0, just_under_one, 0.0, 0.0]);
        a.write_f32s(base + 96, &[0.0, 0.0, just_under_one, 0.0]);
    }

    // Entity table: entity 0 -> deformer_idx 0 in the high 16 bits of +0x24.
    let ent_va = a.alloc(96, 64);
    a.write_u32(ent_va + 0x24, 0x0000_0000);
    // Deformer table: deformer 0 -> cp_base 0 at +0x604, lut_base 0 at +0x60c.
    let def_tbl_va = a.alloc(0x640, 64);
    a.write_u32(def_tbl_va + 0x604, 0);
    a.write_u32(def_tbl_va + 0x60c, 0);

    // Deform LUT typed buffer, R32G32B32A32_UINT: elem 0 hdr (cell_count 2); elem 1 offsets (rest 4,
    // cell 2); elems 2-3 the two cells' corner indices (corner 8 is bad0 = 0xffffffff in cell 1's
    // list); elems 4-11 the rest cube corners as f32 bits.
    let lut_va = a.alloc(32 * 16, 64);
    a.write_u32s(lut_va, &[0, 0, 0, 2]);
    a.write_u32s(lut_va + 16, &[4, 2, 0, 0]);
    a.write_u32s(
        lut_va + 32,
        &[1 << 16, 2 | (3 << 16), 4 | (5 << 16), 6 | (7 << 16)],
    );
    a.write_u32s(
        lut_va + 48,
        &[8 | (1 << 16), 2 | (3 << 16), 4 | (5 << 16), 6 | (7 << 16)],
    );
    for k in 0..8u32 {
        let x = if (k & 2) != 0 { 1.0f32 } else { 0.0 };
        let y = if (k & 4) != 0 { 1.0f32 } else { 0.0 };
        let z = if (k & 1) != 0 { 1.0f32 } else { 0.0 };
        a.write_f32s(lut_va + ((4 + k) as u64) * 16, &[x, y, z, 0.0]);
    }

    // Deform control-point displacements, R32G32B32A32_FLOAT.
    let cp_va = a.alloc(16 * 16, 64);
    for k in 0..8u32 {
        let dx = 0.05 * ((k as f32) - 3.0);
        let dy = 0.04 * (((k & 3) as f32) - 1.5);
        let dz = -0.03 * (((k >> 1) as f32) - 1.5);
        a.write_f32s(cp_va + (k as u64) * 16, &[dx, dy, dz, 1.0]);
    }
    // Corner 8 triggers bad0 (`d0_u.x == 0xffffffff`).
    a.write_u32s(cp_va + 8 * 16, &[0xffff_ffff, 0, 0, 0]);
    if mode == 4 {
        let pos_sub = f32::from_bits(0x0000_0001);
        let max_sub = f32::from_bits(0x007f_ffff);
        let neg_sub = f32::from_bits(0x8000_0001);
        let flt_min = f32::from_bits(0x0080_0000);
        for k in 0..8u32 {
            let d = match k & 3 {
                0 => [pos_sub, neg_sub, max_sub, 1.0],
                1 => [flt_min, -flt_min, pos_sub, 1.0],
                2 => [max_sub, flt_min, neg_sub, 1.0],
                _ => [0.0, pos_sub, flt_min, 1.0],
            };
            a.write_f32s(cp_va + (k as u64) * 16, &d);
        }
    }

    // World and previous-world matrices, 128 bytes per object.
    let world_va = a.alloc(256, 64);
    if mode == 4 {
        let pos_sub = f32::from_bits(0x0000_0001);
        let max_sub = f32::from_bits(0x007f_ffff);
        let neg_sub = f32::from_bits(0x8000_0001);
        // Identity world; previous world shifted by a subnormal delta.
        a.write_f32s(world_va, &[1.0, 0.0, 0.0, 0.0]);
        a.write_f32s(world_va + 16, &[0.0, 1.0, 0.0, 0.0]);
        a.write_f32s(world_va + 32, &[0.0, 0.0, 1.0, 0.0]);
        a.write_f32s(world_va + 48, &[0.0, 0.0, 0.0, 0.0]);
        a.write_f32s(world_va + 64, &[1.0, 0.0, 0.0, 0.0]);
        a.write_f32s(world_va + 80, &[0.0, 1.0, 0.0, 0.0]);
        a.write_f32s(world_va + 96, &[0.0, 0.0, 1.0, 0.0]);
        a.write_f32s(world_va + 112, &[pos_sub, max_sub, neg_sub, 0.0]);
    } else {
        a.write_f32s(world_va, &[1.0, 0.02, -0.01, 0.0]);
        a.write_f32s(world_va + 16, &[-0.02, 1.0, 0.03, 0.0]);
        a.write_f32s(world_va + 32, &[0.01, -0.03, 1.0, 0.0]);
        a.write_f32s(world_va + 48, &[10.5, -4.25, 2.75, 0.0]);
        a.write_f32s(world_va + 64, &[1.0, 0.015, -0.01, 0.0]);
        a.write_f32s(world_va + 80, &[-0.015, 1.0, 0.025, 0.0]);
        a.write_f32s(world_va + 96, &[0.01, -0.025, 1.0, 0.0]);
        a.write_f32s(world_va + 112, &[10.35, -4.20, 2.70, 0.0]);
    }

    // Output buffers, pre-filled with the guard so unwritten words are checked.
    let total_verts = verts.max(128) as usize;
    let out_pos_dwords = total_verts * 4 * 3;
    let out_uav_dwords = total_verts * 4;
    let out_pos_va = a.alloc(out_pos_dwords * 4 + 64, 64);
    let out_uav_va = a.alloc(out_uav_dwords * 4 + 64, 64);
    for i in 0..out_pos_dwords {
        a.write_u32(out_pos_va + (i * 4) as u64, GUARD);
    }
    for i in 0..out_uav_dwords {
        a.write_u32(out_uav_va + (i * 4) as u64, GUARD);
    }

    // Each vertex stream at its declared stride, so every batch reads its own records
    // (`local_vert = gid - start_vert`).
    let align16 = |x: usize| (x + 15) & !15;
    let pos_raw_off = 0x100usize;
    let pos_quant_off = align16(pos_raw_off + total_verts * 12);
    let nrm_off = align16(pos_quant_off + total_verts * 8);
    let tan_off = align16(nrm_off + total_verts * 4);
    let wgt1_off = align16(tan_off + total_verts * 4);
    let wgt2_off = align16(wgt1_off + total_verts * 4);
    let idx1_u8_off = align16(wgt2_off + total_verts * 4);
    let idx1_u16_off = align16(idx1_u8_off + total_verts * 4);
    let idx1_u32_off = align16(idx1_u16_off + total_verts * 2);
    let idx2_u8_off = align16(idx1_u32_off + total_verts * 16);
    let deform_off = align16(idx2_u8_off + total_verts * 4);
    let vb_bytes = align16(deform_off + total_verts * 8);
    let vb_va = a.alloc(vb_bytes, 64);

    // Header +0x60: bias and axis_mode 0; +0x70: scale.
    a.write_f32s(vb_va + 0x60, &[-1.25, -0.75, -0.5]);
    a.write_u32(vb_va + 0x6c, 0);
    a.write_f32s(vb_va + 0x70, &[1e-5, 1e-5, 2e-5, 0.0]);

    for v in 0..total_verts {
        let vf = v as f32;
        let raw_pos = if mode == 4 {
            match v & 7 {
                0 => [
                    f32::from_bits(0x0000_0001),
                    f32::from_bits(0x8000_0001),
                    f32::from_bits(0x007f_ffff),
                ],
                1 => [
                    f32::from_bits(0x0080_0000),
                    f32::from_bits(0x0080_0000),
                    f32::from_bits(0x0080_0000),
                ],
                2 => [
                    f32::from_bits(0x8080_0000),
                    f32::from_bits(0x0080_0001),
                    f32::from_bits(0x0040_0000),
                ],
                3 => [1e-22, -1e-22, f32::from_bits(0x0000_0001)],
                4 => [
                    f32::from_bits(0x807f_ffff),
                    f32::from_bits(0x0000_0001),
                    0.0,
                ],
                5 => [
                    f32::from_bits(0x0080_0000),
                    f32::from_bits(0x8080_0000),
                    f32::from_bits(0x0080_0000),
                ],
                6 => [0.5, -0.25, f32::from_bits(0x0000_0001)],
                _ => [
                    f32::from_bits(0x0000_0002),
                    f32::from_bits(0x0000_0003),
                    f32::from_bits(0x8000_0002),
                ],
            }
        } else {
            [
                (vf * 0.031).sin(),
                (vf * 0.017).cos(),
                (vf * 0.013).sin() * 0.5,
            ]
        };
        a.write_f32s(vb_va + (pos_raw_off + v * 12) as u64, &raw_pos);
        let q0 = ((v as u32 * 131 + 17) & 0x00ff_ffff) << 8 | ((v as u32 * 29) & 0xff);
        let q1 = ((v as u32 * 73 + 5) & 0xffff) | (((v as u32 * 193 + 11) & 0xffff) << 16);
        a.write_u32s(vb_va + (pos_quant_off + v * 8) as u64, &[q0, q1]);

        let packed_oct_angle = 0x8000_0000u32
            | (if (v & 1) != 0 { 0x4000_0000 } else { 0 })
            | (((v as u32 * 37 + 123) & 0x3ff) << 20)
            | (((v as u32 * 53 + 211) & 0x3ff) << 10)
            | ((v as u32 * 71 + 401) & 0x3ff);
        let packed_oct8_7 = (if (v & 1) != 0 { 0x4000_0000 } else { 0 })
            | (((v as u32 * 17 + 41) & 0x7f) << 23)
            | (((v as u32 * 23 + 19) & 0x7f) << 16)
            | (((v as u32 * 31 + 87) & 0xff) << 8)
            | ((v as u32 * 43 + 111) & 0xff);
        let sep_n = (((v as u32 * 29 + 500) & 0x3ff) << 20)
            | (((v as u32 * 41 + 300) & 0x3ff) << 10)
            | ((v as u32 * 59 + 700) & 0x3ff);
        let sep_t = (if (v & 1) != 0 { 0x8000_0000 } else { 0 })
            | (((v as u32 * 19 + 400) & 0x3ff) << 20)
            | (((v as u32 * 61 + 600) & 0x3ff) << 10)
            | ((v as u32 * 83 + 200) & 0x3ff);
        let n_word = if mode == 0 && (32..48).contains(&v) {
            packed_oct8_7
        } else if mode == 0 && (48..64).contains(&v) {
            sep_n
        } else {
            packed_oct_angle
        };
        a.write_u32(vb_va + (nrm_off + v * 4) as u64, n_word);
        a.write_u32(vb_va + (tan_off + v * 4) as u64, sep_t);
        a.write_u32(vb_va + (wgt1_off + v * 4) as u64, 0x10_20_40_8f); // 143+64+32+16 = 255
        a.write_u32(vb_va + (wgt2_off + v * 4) as u64, 0x05_0a_14_1e);
        a.write_u32(
            vb_va + (idx1_u8_off + v * 4) as u64,
            if mode == 4 && v >= 96 {
                // Bone 2 (subnormal diagonal, min/max FTZ) and bone 3 (FMA boundary).
                let b = if (v & 1) == 0 { 2u32 } else { 3u32 };
                b | (b << 8) | (b << 16) | (b << 24)
            } else if mode == 4 {
                let b = ((v as u32) % 5) + 1;
                b | (((b % 5) + 1) << 8) | ((((b + 1) % 5) + 1) << 16) | ((((b + 2) % 5) + 1) << 24)
            } else {
                ((v as u32 & 3) + 1) | (((v as u32 & 3) + 2) << 8) | (3 << 16) | (4 << 24)
            },
        );
        // u16 bone indices (stride 2): pairs packed into aligned dwords.
        if v % 2 == 0 {
            let lo = ((v as u32 & 3) + 1) & 0xffff;
            let hi = (((v as u32 + 1) & 3) + 1) & 0xffff;
            a.write_u32(vb_va + (idx1_u16_off + v * 2) as u64, lo | (hi << 16));
        }
        a.write_u32s(vb_va + (idx1_u32_off + v * 16) as u64, &[1, 2, 3, 4]);
        a.write_u32(
            vb_va + (idx2_u8_off + v * 4) as u64,
            ((v as u32 & 3) + 5) | (((v as u32 & 3) + 6) << 8) | (7 << 16) | (8 << 24),
        );
        let cell = if mode == 0 && v == 95 {
            1u32
        } else if mode == 0 && v == 94 {
            0xffff
        } else {
            0u32
        };
        let dv = ((v as u32 * 997 + 12345) & 0xffff) << 16 | cell;
        let duw =
            ((v as u32 * 1301 + 22222) & 0xffff) | (((v as u32 * 709 + 33333) & 0xffff) << 16);
        a.write_u32s(vb_va + (deform_off + v * 8) as u64, &[dv, duw]);
    }

    // Batches, 176 bytes each.
    let batch_va = a.alloc(16 * 176, 64);
    let mut written_pos = vec![false; out_pos_dwords];
    let mut written_uav = vec![false; out_uav_dwords];
    let mut write_batch = |a: &mut Arena,
                           idx: u32,
                           start_v: u32,
                           count_v: u32,
                           quantized_pos: bool,
                           separate_tan: bool,
                           idx_mode: u32, // 0 = constant (2), 1 = u8 (stride 4), 2 = u16 (stride 2), 3 = u32x4 (stride 16)
                           has_8_bones: bool,
                           is_rigid: bool,
                           remap_off: u32,
                           has_deform: bool,
                           mat_off: u32,
                           out_base: u32,
                           out_stride: u32| {
        let off = batch_va + (idx as u64) * 176;
        let sv = start_v as usize;
        let (p_off, p_stride) = if quantized_pos {
            ((pos_quant_off + sv * 8) as u32, 8u32)
        } else {
            ((pos_raw_off + sv * 12) as u32, 12u32)
        };
        let (t_off, t_stride) = if separate_tan {
            ((tan_off + sv * 4) as u32, 4u32)
        } else {
            (0u32, 0u32)
        };
        let (i_off, i_stride) = match idx_mode {
            0 => (2u32, 0u32),
            2 => ((idx1_u16_off + sv * 2) as u32, 2u32),
            3 => ((idx1_u32_off + sv * 16) as u32, 16u32),
            _ => ((idx1_u8_off + sv * 4) as u32, 4u32),
        };
        let (i2_off, i2_stride) = if has_8_bones {
            ((idx2_u8_off + sv * 4) as u32, 4u32)
        } else {
            (0u32, 0u32)
        };
        // b0: pos_off, pos_stride, nrm_off, nrm_stride.
        a.write_u32s(off, &[p_off, p_stride, (nrm_off + sv * 4) as u32, 4]);
        // b1: tan_off, tan_stride, idx_off, idx_stride.
        a.write_u32s(off + 16, &[t_off, t_stride, i_off, i_stride]);
        // b2: wgt1_off, wgt1_stride, idx2_off, idx2_stride.
        a.write_u32s(
            off + 32,
            &[(wgt1_off + sv * 4) as u32, 4, i2_off, i2_stride],
        );
        // b3: wgt2_off, wgt2_stride, bone_base, out_info (bindless slot 1 = out_uav).
        let out_info = (out_stride << 24) | 1u32;
        a.write_u32s(off + 48, &[(wgt2_off + sv * 4) as u32, 4, 0, out_info]);
        // start_vert, vert_count, vb_srv_idx 0, out_base.
        a.write_u32s(off + 64, &[start_v, count_v, 0, out_base]);
        let (d_off, d_stride) = if has_deform {
            ((deform_off + sv * 8) as f32, 8.0f32)
        } else {
            (0.0f32, 0.0f32)
        };
        a.write_f32s(off + 88, &[d_off, d_stride]);
        if remap_off == u32::MAX {
            a.write_f32(off + 96, f32::from_bits(0x4f80_0000)); // 2^32 saturates v_cvt_u32_f32 to 0xffffffff
        } else {
            a.write_f32(off + 96, remap_off as f32);
        }
        a.write_f32(off + 100, if is_rigid { 1.0 } else { 0.0 });
        a.write_f32(off + 116, 0.0);
        a.write_u32(off + 124, mat_off);
        // world_idx 0, prev_bone_base 16.
        a.write_f32s(off + 168, &[0.0, 16.0]);

        for g in start_v..(start_v + count_v) {
            let oi = (out_base & 0x00ff_ffff) + g;
            for c in 0..3 {
                written_pos[(oi * 3 + c) as usize] = true;
            }
            let ue = (oi * out_stride) as usize;
            written_uav[ue] = true;
            if out_info > 0x01ff_ffff {
                written_uav[ue + 1] = true;
            }
        }
    };

    let batch_count = match mode {
        0 => {
            // Batch 0 (verts 0..16): rigid 1-bone (stride 4), raw pos, oct+angle N/T, velocity on, no matrix.
            write_batch(
                &mut a,
                0,
                0,
                16,
                false,
                false,
                1,
                false,
                true,
                u32::MAX,
                false,
                u32::MAX,
                0,
                2,
            );
            // Batch 1 (verts 16..32): 4-bone, quantized pos, oct+angle N/T, remap on, velocity on, matrix 256.
            write_batch(
                &mut a, 1, 16, 16, true, false, 1, false, false, 0, false, 256, 0, 2,
            );
            // Batch 2 (verts 32..48): 8-bone (u8x4 + u8x4), raw pos, oct8+7 N/T, velocity off, matrix 256.
            write_batch(
                &mut a,
                2,
                32,
                16,
                false,
                false,
                1,
                true,
                false,
                u32::MAX,
                false,
                256,
                256,
                1,
            );
            // Batch 3 (verts 48..64): 4-bone (u32x4 indices), separate 10-10-10-2 N/T, velocity on, no matrix.
            write_batch(
                &mut a,
                3,
                48,
                16,
                false,
                true,
                3,
                false,
                false,
                u32::MAX,
                false,
                u32::MAX,
                0,
                2,
            );
            // Batch 4 (verts 64..96): active hexahedral deform, matrix 256, velocity on (cell -1 and bad0).
            write_batch(
                &mut a,
                4,
                64,
                32,
                false,
                false,
                1,
                false,
                false,
                u32::MAX,
                true,
                256,
                0,
                2,
            );
            // Batch 5 (verts 96..112): active hexahedral deform, matrix 512 (sentinels on), velocity on.
            write_batch(
                &mut a,
                5,
                96,
                16,
                false,
                false,
                1,
                false,
                false,
                u32::MAX,
                true,
                512,
                0,
                2,
            );
            // Batch 6 (verts 112..120): rigid 1-bone with constant bone index.
            write_batch(
                &mut a,
                6,
                112,
                8,
                false,
                false,
                0,
                false,
                true,
                u32::MAX,
                false,
                u32::MAX,
                0,
                2,
            );
            // Batch 7 (verts 120..124): rigid 1-bone with u16 indices, leaving 124..127 unmatched.
            write_batch(
                &mut a,
                7,
                120,
                4,
                false,
                false,
                2,
                false,
                true,
                u32::MAX,
                false,
                u32::MAX,
                0,
                2,
            );
            8u32
        }
        1 => {
            write_batch(
                &mut a,
                0,
                0,
                verts,
                false,
                false,
                1,
                false,
                true,
                u32::MAX,
                false,
                u32::MAX,
                0,
                2,
            );
            1u32
        }
        2 => {
            write_batch(
                &mut a,
                0,
                0,
                verts,
                false,
                false,
                1,
                false,
                false,
                u32::MAX,
                false,
                256,
                0,
                2,
            );
            1u32
        }
        3 => {
            write_batch(
                &mut a,
                0,
                0,
                verts,
                false,
                false,
                1,
                false,
                false,
                u32::MAX,
                true,
                256,
                0,
                2,
            );
            1u32
        }
        _ => {
            write_batch(
                &mut a,
                0,
                0,
                32,
                false,
                false,
                1,
                false,
                true,
                u32::MAX,
                false,
                u32::MAX,
                0,
                2,
            );
            write_batch(
                &mut a,
                1,
                32,
                32,
                false,
                false,
                1,
                false,
                false,
                u32::MAX,
                false,
                256,
                0,
                2,
            );
            write_batch(
                &mut a,
                2,
                64,
                32,
                false,
                false,
                1,
                false,
                false,
                u32::MAX,
                true,
                256,
                0,
                2,
            );
            write_batch(
                &mut a,
                3,
                96,
                28,
                false,
                false,
                1,
                false,
                true,
                u32::MAX,
                false,
                256,
                0,
                2,
            );
            4u32
        }
    };

    // Table 0 (root slot 4).
    a.write_u32s(table0_va + 0x020, &structured(palette_va, 32, 48));
    // R32G32B32A32_UINT = 3.
    a.write_u32s(
        table0_va + 0x160,
        &encode_typed_buffer_vsharp(lut_va, 32, 16, 3, 0x1688),
    );
    a.write_u32s(table0_va + 0x1c0, &structured(batch_va, 16, 176));
    // R32G32B32A32_FLOAT = 2.
    a.write_u32s(
        table0_va + 0x260,
        &encode_typed_buffer_vsharp(cp_va, 16, 16, 2, 0x1688),
    );
    a.write_u32s(table0_va + 0x280, &structured(def_tbl_va, 1, 0x62c));
    a.write_u32s(table0_va + 0x2e0, &structured(byte_buf_va, 1024, 1));
    a.write_u32s(table0_va + 0x300, &structured(ent_va, 2, 48));

    // Table 1 (root slot 5).
    a.write_u32s(table1_va + 0x040, &structured(world_va, 4, 64));
    a.write_u32s(
        table1_va + 0x0e0,
        &structured(out_pos_va, (total_verts * 4) as u32, 12),
    );

    // Bindless table (root slot 10), 32-byte slots: vertex buffer, then the output UAV.
    a.write_u32s(bindless_va, &structured(vb_va, vb_bytes as u32, 1));
    // R32_UINT = 42.
    a.write_u32s(
        bindless_va + 32,
        &encode_typed_buffer_vsharp(out_uav_va, (total_verts * 4) as u32, 4, 42, 0x1688),
    );

    let mut push = [0u32; 64];
    push[4] = table0_va as u32;
    push[5] = table1_va as u32;
    push[6] = 0; // batch_start
    push[7] = batch_count;
    push[9] = 0; // entity_idx
    push[10] = bindless_va as u32;

    Scenario {
        arena: a.buf,
        push,
        groups: [verts.div_ceil(32), 1, 1],
        out_pos: out_pos_va,
        out_pos_dwords,
        out_uav: out_uav_va,
        out_uav_dwords,
        written_pos,
        written_uav,
    }
}

struct Case {
    label: String,
    verts: u32,
    mode: u32,
    no_batches: bool,
}

// Empty, single vertex, the 32- and 64-lane boundaries, the mixed scene, and the subnormal/FMA scene. Each arm must match
// bit for bit, and every word outside the expected writes must still hold the guard.
fn cases() -> Vec<Case> {
    let mut v = vec![
        Case {
            label: "mixed_128".into(),
            verts: 128,
            mode: 0,
            no_batches: false,
        },
        Case {
            label: "subnormal_fma_128".into(),
            verts: 128,
            mode: 4,
            no_batches: false,
        },
        Case {
            label: "empty_no_batches".into(),
            verts: 128,
            mode: 0,
            no_batches: true,
        },
        Case {
            label: "single_vertex".into(),
            verts: 1,
            mode: 1,
            no_batches: false,
        },
    ];
    for count in [31u32, 32, 33, 63, 64, 65, 4096, 65_536] {
        for (mode, kind) in [(1, "rigid"), (2, "skin4"), (3, "deform")] {
            v.push(Case {
                label: format!("{kind}_{count}"),
                verts: count,
                mode,
                no_batches: false,
            });
        }
    }
    v
}

fn upload(s: &Scenario) {
    unsafe {
        std::ptr::copy_nonoverlapping(s.arena.as_ptr(), BASE as usize as *mut u8, s.arena.len())
    };
}

fn read(va: u64, dwords: usize) -> Vec<u32> {
    unsafe { std::slice::from_raw_parts(va as usize as *const u32, dwords) }.to_vec()
}

// Uploads the scene, runs one dispatch, and returns (positions, normal/tangent/velocity words).
fn run(
    runner: &Runner,
    pipe: VkPipeline,
    s: &Scenario,
) -> Result<(Vec<u32>, Vec<u32>), Box<dyn Error>> {
    upload(s);
    runner.dispatch_title(pipe, &s.push, s.groups)?;
    Ok((
        read(s.out_pos, s.out_pos_dwords),
        read(s.out_uav, s.out_uav_dwords),
    ))
}

// Microseconds for one dispatch, from GPU timestamps.
fn time_us(runner: &Runner, pipe: VkPipeline, s: &Scenario) -> Result<f64, Box<dyn Error>> {
    Ok(runner.time_title(pipe, &s.push, s.groups, 0, 1)?[0] * 1e-3)
}

// Panics on a guard violation or a missing write in either arm; returns (written, guards, differing words).
fn tally(label: &str, expect: &[bool], control: &[u32], native: &[u32]) -> (usize, usize, usize) {
    let (mut written, mut guards, mut diffs) = (0, 0, 0);
    for (i, ((&c, &n), &want)) in control.iter().zip(native).zip(expect).enumerate() {
        if want {
            written += 1;
            assert!(
                c != GUARD && n != GUARD,
                "{label}: word {i} unwritten (translator {c:#010x}, native {n:#010x})"
            );
        } else {
            guards += 1;
            assert!(
                c == GUARD && n == GUARD,
                "{label}: guard word {i} clobbered (translator {c:#010x}, native {n:#010x})"
            );
        }
        if c != n {
            if diffs < 8 {
                eprintln!("{label}: word {i}: translator {c:#010x} native {n:#010x}");
            }
            diffs += 1;
        }
    }
    (written, guards, diffs)
}

fn quantile(v: &[f64], q: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let pos = (s.len() - 1) as f64 * q;
    let (lo, up) = (pos.floor() as usize, pos.ceil() as usize);
    s[lo] + (s[up] - s[lo]) * (pos - lo as f64)
}

fn main() -> Result<(), Box<dyn Error>> {
    const USAGE: &str =
        "usage: s13 TITLE_DIR [--parity-only] [--candidate-first] [--expect-selected]";
    let mut title = None;
    let (mut parity_only, mut candidate_first, mut expect_selected) = (false, false, false);
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--parity-only" => parity_only = true,
            "--candidate-first" => candidate_first = true,
            "--expect-selected" => expect_selected = true,
            _ if title.is_none() => title = Some(arg),
            _ => return Err(format!("unexpected argument: {arg} ({USAGE})").into()),
        }
    }
    let title = title.ok_or(USAGE)?;
    let title_dir = Path::new(&title);

    let db = shipped::Shipped::open(title_dir)?;
    let ctx = VkContext::global()?;
    let target = ctx.host().shader_target().ok_or("no host target")?;
    println!(
        "Device: {} | target={target:?} | ts_period={}ns",
        ctx.device_name, ctx.properties.limits.timestamp_period
    );
    println!(
        "RDNA 2 target: gfx={:?} native_lanes={} declares_f32_flush={} fast_shaders={}",
        target.gfx,
        target.native_lanes(),
        target.declares_f32_flush(),
        target.fast_shaders
    );
    assert!(
        target.gfx == HostGfx::Gfx10_3 && target.native_lanes() && target.fast_shaders,
        "requires GFX10.3 (RDNA 2) with native lanes and fast shaders"
    );

    // The title's S13 is the one 13,056-byte compute program the matcher accepts here.
    let mut hits = Vec::new();
    for index in 0..db.compute_count() {
        let e = db.compute(index)?;
        if e.code.len() != 13_056 {
            continue;
        }
        let flags = export::root_flags(SHIPPED_ROOTS, e.source(), &format!("compute:{index}"))?;
        let prog = fspx_compute_slices(e.packet, e.hash, e.code, e.meta, flags)?;
        let opts = ShaderOptions {
            target,
            table_cbvs: table_cbv_resources(&prog.used).into(),
            ..ShaderOptions::from_native(&prog)
        };
        let patched = prog.patched_code();
        if matcher::matches(&patched, &opts) {
            hits.push((index, patched, opts));
        }
    }
    if hits.len() != 1 {
        return Err(format!(
            "{} compute programs accepted by the matcher, expected 1",
            hits.len()
        )
        .into());
    }
    let (index, patched, opts) = hits.remove(0);
    println!(
        "compute:{index} code_bytes={} sha256={}",
        patched.len(),
        spv::sha256(&patched)
    );

    precompile::translate_for(target);
    let mut direct = target;
    direct.fast_shaders = false;
    let control = translate_gfx10_to_spirv(
        &patched,
        &ShaderOptions {
            target: direct,
            ..opts.clone()
        },
    )?
    .words;
    let fast = translate_gfx10_to_spirv(&patched, &opts)?.words;
    println!(
        "translator sha256: fast_shaders=off {} | fast_shaders=on {} | identical={}",
        spv::sha256(&spv::bytes(&control)),
        spv::sha256(&spv::bytes(&fast)),
        control == fast
    );

    let variant = if target.declares_f32_flush() {
        "identity.ftz"
    } else {
        "identity"
    };
    let bytes: &[u8] = if target.declares_f32_flush() {
        include_bytes!(concat!(env!("OUT_DIR"), "/s13_gfx103.identity.ftz.spv"))
    } else {
        include_bytes!(concat!(env!("OUT_DIR"), "/s13_gfx103.identity.spv"))
    };
    let candidate = spv::words(bytes);
    println!(
        "candidate s13_gfx103.{variant}: {} words, sha256={}",
        candidate.len(),
        spv::sha256(bytes)
    );

    let mut selected = Vec::new();
    let skipped =
        precompile::translation_requests_asked(title_dir, &[], &[index], |named, _, tr| {
            println!(
                "production request {index}: {} native={:?}",
                named.what, named.native
            );
            selected = tr().1;
        })?;
    assert!(
        skipped.is_empty() && !selected.is_empty(),
        "compute:{index} not translated: {skipped:?}"
    );
    let expected = if expect_selected { &candidate } else { &fast };
    assert!(selected == *expected, "unexpected production selection");
    println!("production_selected_candidate={}", selected == candidate);

    let runner = Runner::new(ctx)?;
    runner.declare((4 << 20, 1 << 37))?;
    runner.place(&[(BASE, vec![0u8; ARENA_MAX])])?;
    let create = |words: &[u32]| runner.pipeline_for_target(words, false, &target);
    let (ctl, nat) = if candidate_first {
        let nat = create(&candidate)?;
        (create(&control)?, nat)
    } else {
        let ctl = create(&control)?;
        (ctl, create(&candidate)?)
    };
    println!(
        "creation_order={}",
        if candidate_first {
            "candidate-first"
        } else {
            "translator-first"
        }
    );

    let (mut cases_run, mut words, mut diffs) = (0usize, 0usize, 0usize);
    for case in cases() {
        let mut s = build(case.verts, case.mode);
        if case.no_batches {
            s.push[7] = 0;
            s.written_pos.fill(false);
            s.written_uav.fill(false);
        }
        let (c_pos, c_uav) = run(&runner, ctl, &s)?;
        let (n_pos, n_uav) = run(&runner, nat, &s)?;
        let (wp, gp, dp) = tally(&case.label, &s.written_pos, &c_pos, &n_pos);
        let (wu, gu, du) = tally(&case.label, &s.written_uav, &c_uav, &n_uav);
        println!(
            "{:<20} pos written {wp:>4} guards {gp:>6} diff {dp} | uav written {wu:>4} guards {gu:>6} diff {du}",
            case.label
        );
        cases_run += 1;
        words += c_pos.len() + c_uav.len();
        diffs += dp + du;
    }
    println!(
        "parity: {cases_run} cases, {words} output words compared, {diffs} differing output words"
    );
    assert!(diffs == 0, "{diffs} differing output words");

    if !parity_only {
        println!(
            "timing: {BLOCKS} alternating blocks per shape, translator (old) vs native (new); A/A = translator vs a second translator pipeline; floor = p95 of |A/A - 1|"
        );
        let ctl2 = create(&control)?;
        for (name, mode) in [("rigid_64k", 1u32), ("skin4_64k", 2), ("deform_64k", 3)] {
            let s = &build(65_536, mode);
            upload(s);
            for _ in 0..16 {
                time_us(&runner, ctl, s)?;
                time_us(&runner, nat, s)?;
                time_us(&runner, ctl2, s)?;
            }
            let (mut old, mut new, mut ratio, mut floor) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for block in 0..BLOCKS {
                let (t_old, t_new) = if block % 2 == 0 {
                    let a = time_us(&runner, ctl, s)?;
                    (a, time_us(&runner, nat, s)?)
                } else {
                    let b = time_us(&runner, nat, s)?;
                    (time_us(&runner, ctl, s)?, b)
                };
                let (aa1, aa2) = if block % 2 == 0 {
                    let a = time_us(&runner, ctl, s)?;
                    (a, time_us(&runner, ctl2, s)?)
                } else {
                    let b = time_us(&runner, ctl2, s)?;
                    (time_us(&runner, ctl, s)?, b)
                };
                old.push(t_old);
                new.push(t_new);
                ratio.push((t_new / t_old - 1.0) * 100.0);
                floor.push(((aa2 / aa1) - 1.0).abs() * 100.0);
            }
            let (q25, med, q75) = (
                quantile(&ratio, 0.25),
                quantile(&ratio, 0.5),
                quantile(&ratio, 0.75),
            );
            let (floor_med, floor_p95) = (quantile(&floor, 0.5), quantile(&floor, 0.95));
            let verdict = if med < -floor_p95 {
                "native faster beyond A/A p95"
            } else if med > floor_p95 {
                "native slower beyond A/A p95"
            } else {
                "within A/A floor"
            };
            println!(
                "{name:<11} translator={:9.3}us native={:9.3}us | paired native/translator {med:+7.2}% IQR[{q25:+.2}, {q75:+.2}] | A/A |d| median {floor_med:.2}% p95 {floor_p95:.2}% | {verdict}",
                quantile(&old, 0.5),
                quantile(&new, 0.5),
            );
        }
        runner.destroy(ctl2);
    }
    runner.destroy(ctl);
    runner.destroy(nat);
    Ok(())
}
