//! S01 pixel replay on RX 7900 XTX with the translated mesh fixed.
//! Adapted from s01_vehicle_replay.rs at ace5d284358623e82e81d94b10910447ece901c5.
//! All geometry, material and texture inputs are procedural. No title route claim.
//! Usage: s01_pixel_replay --stock-dir DIR --candidate-dir DIR [--parity-only]
//!        [--coverage high|mixed|small] [--reverse] [--skinned]
//! Four arms are two independently created copies each of stock and candidate.

#[path = "s01_fixture/gpu.rs"]
mod gpu;
use gpu::{ARGUMENTS, Commands, Draw, FORMATS, Pipeline, Queries, SPACE_BASE, Targets, build_pipeline, production};
use std::path::PathBuf;

use pengvin_gpu::vk::descriptors::SamplerDesc;
use pengvin_gpu::vk::ffi::*;
use pengvin_gpu::vk::harness::{Runner, SAMPLED};
use pengvin_gpu::vk::{NativeImage, NativeImageDesc, VkContext};
use sha2::{Digest, Sha256};

// Sub-regions inside identity-mapped 32-bit GPU space:
const SCENE_TABLE: u64 = SPACE_BASE; // 16 KiB descriptor table
const MODEL_TABLE: u64 = SPACE_BASE + 0x0000_4000; // 16 KiB descriptor table
const UNIFORM_TABLE: u64 = SPACE_BASE + 0x0000_8000; // 16 KiB descriptor table
const TSHARP_HEAP: u64 = SPACE_BASE + 0x0001_0000; // 64 KiB (2048 T#)
const SSHARP_HEAP: u64 = SPACE_BASE + 0x0002_0000; // 16 KiB (1024 S#)

const BUF_BASE: u64 = SPACE_BASE + 0x0010_0000;
const BUF_STRIDE: u64 = 0x0020_0000;

// Buffer slots (each 2 MiB):
const B_GEOMETRY: usize = 0; // scene +0x0a0 (bones)
const B_S1C0: usize = 1; // scene +0x1c0
const B_S520: usize = 2; // scene +0x520
const B_S540: usize = 3; // scene +0x540
const B_S5C0: usize = 4; // scene +0x5c0
const B_UV_XFORM: usize = 5; // scene +0x600
const B_S640: usize = 6; // scene +0x640
const B_S6E0: usize = 7; // scene +0x6e0
const B_VARIANTS: usize = 8; // scene +0xa00
const B_PART_BIAS: usize = 9; // scene +0xaa0
const B_MATERIAL: usize = 10; // scene +0xac0 (materials + bone remap)
const B_OBJECTS: usize = 11; // scene +0xb20
const B_INSTANCE: usize = 12; // model +0x000
const B_M040: usize = 13; // model +0x040
const B_M060: usize = 14; // model +0x060 (detail)
const B_MESHLET: usize = 15; // model +0x0a0
const B_M0C0: usize = 16; // model +0x0c0 (screen dims)
const B_WORLD: usize = 17; // model +0x0e0
const B_PARTS: usize = 18; // model +0x100
const B_VIEW: usize = 19; // model +0x120
const B_FLAGS: usize = 20; // model +0x140 (s49 flags!)
const B_UNIFORMS: usize = 21; // uniform +0x000
const B_STREAMS: usize = 22; // vertex streams (root.p[11..12])
const B_INDEX_BUF: usize = 23; // meshlet index buffer (drawMode bit 28)
const NUM_BUFS: usize = 24;

fn buf_addr(slot: usize) -> u64 {
    BUF_BASE + slot as u64 * BUF_STRIDE
}

fn write_u32(addr: u64, off: usize, val: u32) {
    unsafe {
        ((addr as usize + off) as *mut u32).write(val);
    }
}

fn write_f32(addr: u64, off: usize, val: f32) {
    write_u32(addr, off, val.to_bits());
}

fn write_words(addr: u64, off: usize, words: &[u32]) {
    for (i, &word) in words.iter().enumerate() {
        write_u32(addr, off + i * 4, word);
    }
}

fn write_vsharp(table: u64, off: usize, base: u64, num_records: u32, stride: u32) {
    let w0 = base as u32;
    let w1 = ((base >> 32) as u32 & 0xffff) | ((stride & 0x3fff) << 16);
    let w2 = num_records;
    let w3 = 0x3101_6facu32; // GFX10.3 raw32
    write_words(table, off, &[w0, w1, w2, w3]);
}

fn texel_bytes(seed: u32, count_rgba: usize) -> Vec<u8> {
    let mut s = 0x85eb_ca6bu32.wrapping_mul(seed + 1) | 1;
    let mut out = Vec::with_capacity(count_rgba * 4);
    for i in 0..count_rgba {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        // Ensure nice varied non-zero/non-saturating colors + gradients
        let r = (((s) & 0xff) as u8).wrapping_add((i & 0x3f) as u8);
        let g = (((s >> 8) & 0xff) as u8).wrapping_add(((i >> 5) & 0x3f) as u8);
        let b = ((s >> 16) & 0xff) as u8;
        let a = (((s >> 24) & 0x7f) as u8).saturating_add(0x40);
        out.extend_from_slice(&[r, g, b, a]);
    }
    out
}

fn mip_chain_rgba(side: u32, layers: u32) -> usize {
    let mut sum = 0usize;
    let mut w = side;
    while w > 0 {
        sum += (w * w * layers) as usize;
        w >>= 1;
    }
    sum
}

#[derive(Clone, Copy)]
enum Layout {
    Spread,
    OneTile,
    Tiny,
    Slivers(u32, u32),
}

#[derive(Clone, Copy)]
struct Geometry {
    mode: u32,
    layout: Layout,
    groups: u32,
    triangles: u32,
}

const GRID: Geometry = Geometry {
    mode: 0,
    groups: 1,
    triangles: 128,
    layout: Layout::Spread,
};

fn prepare_indices(shape: Geometry) {
    if shape.mode == 0 {
        return;
    }
    // For this permutation root[15] names the shared heap. Word 13 uses
    // bits 0..9 for the slot and 10..26 for the start in units of 16.
    let slot = shape.mode & 1023;
    let first = (shape.mode >> 6) & 0x1f_fff0;
    let buf = buf_addr(B_INDEX_BUF);
    let records = 524288;
    assert_eq!(shape.mode >> 27, 2);
    assert_eq!(slot, 150);
    assert!(first >= shape.groups && first + shape.groups <= records);
    assert!(u64::from(records) * 4 <= BUF_STRIDE);
    let words = [
        buf as u32,
        ((buf >> 32) as u32 & 0xffff) | (4 << 16),
        records,
        0x1101_4204,
    ];
    write_words(TSHARP_HEAP, 32 * slot as usize, &words);
    for g in 0..shape.groups {
        write_u32(buf, 4 * g as usize, 0);
        write_u32(buf, 4 * (first + g) as usize, 2 * shape.groups - 1 - g);
    }
}

// One 8 by 8 tile per meshlet. Spread the triangles evenly over groups.
// Use separate descriptors, triangles, indices and vertex data for each.
fn build_meshlet_grid(
    shape: Geometry,
    bounds: [f32; 4],
    uv_mode_f32: bool,
    rotated_frame: bool,
    skinned: bool,
) {
    let [x0, y0, x1, y1] = bounds;
    let (cols, rows) = (8u32, 8u32);
    let Geometry {
        groups,
        triangles,
        layout,
        mode,
    } = shape;
    let single_tile = matches!(layout, Layout::OneTile);
    assert!((1..=220).contains(&groups) && (groups..=groups * 128).contains(&triangles));
    let across = if single_tile {
        1
    } else {
        (groups as f32).sqrt().ceil() as u32
    };
    let down = if single_tile {
        1
    } else {
        groups.div_ceil(across)
    };
    let per_group = (cols + 1) * (rows + 1);
    let total_vertices = per_group * groups;
    let mesh = buf_addr(B_MESHLET);
    write_u32(ARGUMENTS, 0, groups);
    // Keep the first half degenerate for indexed cases. Either using
    // the group directly or ignoring the index offset must draw nothing.
    let count = if mode == 0 { groups } else { 2 * groups };
    for i in 0..4 * (count - groups) as usize {
        write_u32(mesh, 12 + i * 4, 0);
    }
    write_u32(mesh, 0, count | 0x6000_0000); // constant skin slot 0
    write_u32(mesh, 4, triangles);
    write_u32(mesh, 8, 0);
    let base = 12 + 16 * count as usize;
    let mut first = 0;
    for group in 0..groups {
        let n = if single_tile && group == 0 {
            128
        } else {
            let reserved = u32::from(single_tile);
            let remaining = triangles - 128 * reserved;
            let slots = groups - reserved;
            remaining / slots + u32::from(group - reserved < remaining % slots)
        };
        assert!((1..=128).contains(&n));
        let physical = if mode == 0 { group } else { count - 1 - group };
        let at = 12 + physical as usize * 16;
        let last_cell = (n - 1) / 2;
        let vertices = (last_cell / cols) * (cols + 1) + last_cell % cols + cols + 3;
        let start = group * per_group;
        assert!(vertices <= per_group && start <= u16::MAX as u32 && first <= u16::MAX as u32);
        write_u32(mesh, at, (vertices - 1) | ((n - 1) << 7));
        write_u32(mesh, at + 4, start | (first << 16));
        write_u32(mesh, at + 8, 0);
        write_u32(mesh, at + 12, 0);
        for j in 0..n {
            let cell = j / 2;
            let v00 = (cell / cols) * (cols + 1) + cell % cols;
            let v10 = v00 + 1;
            let v01 = v00 + cols + 1;
            let v11 = v01 + 1;
            let (second, third) = if j % 2 == 0 { (v10, v11) } else { (v11, v01) };
            write_u32(
                mesh,
                base + 4 * (first + j) as usize,
                v00 | (second << 7) | (third << 14),
            );
        }
        first += n;
    }
    assert_eq!(first, triangles, "emitted primitive count");
    let indices = base + 4 * triangles as usize;
    for v in (0..total_vertices).step_by(2) {
        let next = (v + 1).min(total_vertices - 1);
        write_u32(mesh, indices + 2 * v as usize, v | (next << 16));
    }

    // Populate vertex streams buffer (B_STREAMS):
    // Stream header dwords at offsets 0..128:
    //   stream(v, at, idx): ((d >> 7) & 0x1fffffc) + idx * ((d >> 3) & 60)
    //   encode_stream(byte_off, stride_bytes, fmt_low4): (byte_off << 7) | ((stride_bytes << 3) & (60 << 3)) | fmt_low4
    let st = buf_addr(B_STREAMS);
    let enc_stream = |byte_off: u32, stride: u32, fmt: u32| -> u32 {
        assert!((byte_off & 3) == 0 && (stride & 3) == 0 && stride <= 60);
        (byte_off << 7) | (stride << 3) | (fmt & 15)
    };
    let stride = (total_vertices * 8).next_multiple_of(4096);
    let [
        pos_off,
        col0_off,
        frame_off,
        uv0_off,
        uv1_off,
        skin_off,
        dir_off,
        col1_off,
        col2_off,
        uv2_off,
        uv3_off,
        bw_off,
    ] = std::array::from_fn(|i| 0x1000 + stride * i as u32);
    assert!(u64::from(bw_off + stride) <= BUF_STRIDE);

    write_u32(st, 0, enc_stream(pos_off, 8, 0));
    write_u32(st, 4, enc_stream(col0_off, 4, 6)); // format 6 -> unorm8x4
    write_u32(st, 8, enc_stream(frame_off, 4, 0));
    let uv_fmt = if uv_mode_f32 { 2 } else { 0 };
    let uv_stride = if uv_mode_f32 { 8 } else { 4 };
    write_u32(st, 12, enc_stream(uv0_off, uv_stride, uv_fmt));
    write_u32(st, 16, enc_stream(uv1_off, uv_stride, uv_fmt));
    write_u32(st, 24, enc_stream(bw_off, 4, if skinned { 6 } else { 0 }));
    write_u32(st, 32, enc_stream(skin_off, 4, 5)); // format 5 -> uint8x4 bone indices
    write_u32(st, 44, enc_stream(dir_off, 4, 0));
    write_u32(st, 48, enc_stream(col1_off, 4, 0));
    write_u32(st, 52, enc_stream(col2_off, 4, 0));
    write_u32(st, 56, enc_stream(uv2_off, uv_stride, uv_fmt));
    write_u32(st, 60, enc_stream(uv3_off, uv_stride, uv_fmt));

    // Quantization bias (at +96) and scale (at +112):
    // pos = quantized * scale + bias; bias.w = axis (2 = xyz)
    write_f32(st, 96, x0);
    write_f32(st, 100, y0);
    write_f32(st, 104, 0.25);
    write_u32(st, 108, 2); // axis = 2 (no swizzle)
    write_f32(st, 112, (x1 - x0) / (1000.0 * across as f32));
    write_f32(st, 116, (y1 - y0) / (1000.0 * down as f32));
    write_f32(st, 120, 0.0001);
    write_f32(st, 124, 1.0); // UV scale for snorm16x2

    for group in 0..groups {
        for local in 0..per_group {
            let r = local / (cols + 1);
            let c = local % (cols + 1);
            let v = (group * per_group + local) as usize;
            let u_norm = c as f32 / cols as f32;
            let v_norm = r as f32 / rows as f32;
            let (qx, qy) = match layout {
                Layout::Slivers(step, phase) => {
                    // In these cases the bounds span half a pixel. Every
                    // vertex is between two neighboring diagonals of sample
                    // centers. A triangle's bounding box can still cover one.
                    let x = c * step + phase;
                    let y = x + 500 + 40 * r;
                    (
                        (x + 18000 * (group % 8)) * across,
                        (y + 4000 * (group / 8)) * down,
                    )
                }
                Layout::OneTile => {
                    let offset = if group == 0 { 0 } else { 64000 };
                    (offset + c * 125, r * 125)
                }
                Layout::Spread | Layout::Tiny => (
                    (group % across) * 1000 + c * 125,
                    (group / across) * 1000 + r * 125,
                ),
            };
            let qz = (r * 13 + c * 7) % 100;
            // Pack quantized pos: qx = a >> 8, qy = ((b & 0xffff) << 8) | (a & 0xff), qz = b >> 16
            let a = (qx << 8) | (qy & 0xff);
            let b = ((qy >> 8) & 0xffff) | (qz << 16);
            write_u32(st, pos_off as usize + v * 8, a);
            write_u32(st, pos_off as usize + v * 8 + 4, b);

            // Colors: layer in col0.a, secondary in col1.a (vary across vertices so paint tags diverge!)
            let layer = ((v * 3 + 1) % 8) as u32;
            let secondary = ((v * 5 + 2) % 8) as u32;
            let cr = (40 + (v * 17) % 180) as u32;
            let cg = (50 + (v * 29) % 170) as u32;
            let cb = (60 + (v * 43) % 160) as u32;
            write_u32(
                st,
                col0_off as usize + v * 4,
                cr | (cg << 8) | (cb << 16) | (layer << 24),
            );
            write_u32(
                st,
                col1_off as usize + v * 4,
                ((cr ^ 0x55) & 0xff)
                    | (((cg ^ 0x33) & 0xff) << 8)
                    | (((cb ^ 0x77) & 0xff) << 16)
                    | (secondary << 24),
            );
            write_u32(
                st,
                col2_off as usize + v * 4,
                ((cr + 30) & 0xff)
                    | (((cg + 60) & 0xff) << 8)
                    | (((cb + 90) & 0xff) << 16)
                    | (0xff << 24),
            );

            // Frame (normal + tangent): vary smoothly across surface
            let code = if rotated_frame {
                let nx = (350 + (c * 40)) & 1023;
                let ny = (400 + (r * 35)) & 1023;
                let ang = ((v * 73) & 1023) as u32;
                let hand = ((v & 1) as u32) << 30;
                (1u32 << 31) | hand | (ang << 20) | (ny << 10) | nx
            } else {
                let nx = (90 + c * 10) & 255;
                let ny = (100 + r * 9) & 255;
                let tx = (50 + c * 7) & 127;
                let ty = (40 + r * 8) & 127;
                let hand = ((v & 1) as u32) << 30;
                hand | (ty << 23) | (tx << 16) | (ny << 8) | nx
            };
            write_u32(st, frame_off as usize + v * 4, code);

            // Direction (unorm1010102)
            let dx = (600 + (c * 30)) & 1023;
            let dy = (500 + (r * 25)) & 1023;
            let dz = 800u32.wrapping_sub(v as u32 * 3) & 1023;
            write_u32(st, dir_off as usize + v * 4, dx | (dy << 10) | (dz << 20));

            // UVs
            let write_uv = |base_off: u32, u: f32, vv: f32| {
                if uv_mode_f32 {
                    write_f32(st, base_off as usize + v * 8, u);
                    write_f32(st, base_off as usize + v * 8 + 4, vv);
                } else {
                    let su = (u.clamp(-1.0, 1.0) * 32767.0) as i16 as u16 as u32;
                    let sv = (vv.clamp(-1.0, 1.0) * 32767.0) as i16 as u16 as u32;
                    write_u32(st, base_off as usize + v * 4, su | (sv << 16));
                }
            };
            write_u32(st, bw_off as usize + v * 4, 0x0000_00ff); // bone 0 weight = 1.0
            if skinned {
                write_u32(st, skin_off as usize + v * 4, 0x0100_0100);
            }
            write_uv(uv0_off, u_norm * 2.0 - 0.5, v_norm * 2.0 - 0.5);
            write_uv(uv1_off, u_norm * 1.5 + 0.1, v_norm * 1.5 + 0.2);
            write_uv(uv2_off, u_norm * 3.0, v_norm * 3.0);
            write_uv(uv3_off, u_norm * 0.8 + 0.1, v_norm * 0.8 + 0.1);
        }
    }
    if skinned {
        patch_skin_weights(shape, false);
    }
}

// Exercise one through four influences with the handoff's normalized weights.
// The separate one-bone control must change GPU output before any timing.
fn patch_skin_weights(shape: Geometry, one_bone: bool) {
    let st = buf_addr(B_STREAMS);
    let descriptor = unsafe { std::ptr::read((st + 24) as *const u32) };
    assert_eq!(descriptor & 15, 6, "skinned weights require unorm8x4");
    let base = ((descriptor >> 7) & 0x1fffffc) as usize;
    let stride = ((descriptor >> 3) & 60) as usize;
    let weights = [
        [255, 0, 0, 0],
        [85, 170, 0, 0],
        [85, 85, 85, 0],
        [63, 64, 64, 64],
    ];
    for vertex in 0..(shape.groups * 9 * 9) as usize {
        let mode = if one_bone { 0 } else { (vertex / 2) % 4 };
        write_u32(
            st,
            base + vertex * stride,
            u32::from_le_bytes(weights[mode]),
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn populate_scene_buffers(
    t_2d_count: u32,
    t_arr_base: u32,
    t_arr_count: u32,
    s49_flags: u32,
    s63_val: f32,
    width: u32,
    height: u32,
    use_uv_xform: bool,
) {
    // 1. Fill all buffers with deterministic gentle floats/indices first so no uninitialized reads happen
    let mut rng = 0x1234_5678u32;
    let mut next_u32 = || -> u32 {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        rng
    };
    for slot in 0..NUM_BUFS {
        if slot == B_MESHLET || slot == B_STREAMS {
            continue;
        }
        let base = buf_addr(slot);
        // Zero first 16 KiB, then populate structured data
        unsafe { std::ptr::write_bytes(base as *mut u8, 0, 32768) };
        for i in 0..4096 {
            let r = next_u32();
            // Gentle float in [0.1, 0.9]
            let f = 0.1 + ((r & 0xffff) as f32 / 65535.0) * 0.8;
            write_f32(base, i * 4, f);
        }
    }

    // 2. Identity bones at B_GEOMETRY (bone 0 and bone 1, 48 bytes each)
    let geo = buf_addr(B_GEOMETRY);
    for bone in 0..16 {
        let o = bone * 48;
        let shift = (bone as f32) * 0.005;
        let rows: [[f32; 4]; 3] = [
            [1.0, 0.0, 0.0, shift],
            [0.0, 1.0, 0.0, -shift],
            [0.0, 0.0, 1.0, 0.0],
        ];
        for (ri, row) in rows.iter().enumerate() {
            for (ci, &val) in row.iter().enumerate() {
                write_f32(geo, o + ri * 16 + ci * 4, val);
            }
        }
    }

    // 3. Instance at B_INSTANCE: bone base 0 (off 48), prev bone base 1 (off 52), map = 0xffffffff (off 116)
    let inst = buf_addr(B_INSTANCE);
    write_u32(inst, 48, 0);
    write_u32(inst, 52, 1);
    write_u32(inst, 116, 0xffff_ffff);

    // 4. Model object index at B_M040 (+20 = 0), detail table at B_M060
    let m040 = buf_addr(B_M040);
    write_u32(m040, 20, 0); // object index 0

    let m060 = buf_addr(B_M060);
    for sec in 0..64u32 {
        // detail at 16*sec + 12: low byte = id1 (1..8), high byte = id2 (1..8)
        let d = ((sec % 7) + 1) | ((((sec * 3) % 7) + 1) << 8);
        write_u32(m060, (sec * 16 + 12) as usize, d);
    }

    // 5. Screen dims at B_M0C0 (+68 = width, +72 = height)
    let m0c0 = buf_addr(B_M0C0);
    write_f32(m0c0, 68, width as f32);
    write_f32(m0c0, 72, height as f32);

    // 6. World matrix (at B_WORLD +0) and prev world matrix (+64): identity + small motion
    let world = buf_addr(B_WORLD);
    let write_mat4 = |base: u64, off: usize, m: [[f32; 4]; 4]| {
        for (c, col) in m.iter().enumerate() {
            for (r, &v) in col.iter().enumerate() {
                write_f32(base, off + c * 16 + r * 4, v);
            }
        }
    };
    let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    let mut moved = identity;
    moved[3] = [0.02, -0.01, 0.0, 1.0];
    write_mat4(world, 0, identity);
    write_mat4(world, 64, moved);

    // 7. ViewProj (+352) and PrevViewProj (+416) at B_VIEW: identity clip space
    let view = buf_addr(B_VIEW);
    write_mat4(view, 352, identity);
    write_mat4(view, 416, identity);

    // 8. Parts table at B_PARTS: layer -> part index (0..7), +1024 = part base 0
    let parts = buf_addr(B_PARTS);
    for layer in 0..256u32 {
        write_u32(parts, (layer * 4) as usize, layer % 8);
    }
    write_u32(parts, 1024, 0);

    // 9. Objects at B_OBJECTS (48 bytes per object): style=0 (off 36 >> 16), transform=0 (off 4 >> 16)
    let objs = buf_addr(B_OBJECTS);
    write_u32(objs, 4, 0);
    write_u32(objs, 36, 0);

    // 10. Variants at B_VARIANTS (style 0): +876..908 hidden mask = 0, +944 mode = 3, +712/+720 array slice indices
    let vars = buf_addr(B_VARIANTS);
    for w in 0..8 {
        write_u32(vars, 876 + w * 4, 0);
    }
    write_u32(vars, 944, 3);
    write_u32(vars, 712, 1); // 2D_ARRAY slice index
    write_u32(vars, 720, 2); // 2D_ARRAY slice index
    write_u32(vars, 480, 1);

    // 11. UV transforms at B_UV_XFORM
    let uvx = buf_addr(B_UV_XFORM);
    write_f32(uvx, 0, 1.0);
    write_f32(uvx, 4, 0.1);
    write_f32(uvx, 8, 0.05);
    write_f32(uvx, 48, 0.05);
    write_f32(uvx, 52, 1.0);
    write_f32(uvx, 56, 0.02);

    // 12. Uniforms at B_UNIFORMS:
    // +8..+20 = s60..s63 (s63 == 1.0 selects UV0 vs UV1)
    let unif = buf_addr(B_UNIFORMS);
    write_f32(unif, 8, 0.5);
    write_f32(unif, 12, 0.5);
    write_f32(unif, 16, 0.5);
    write_f32(unif, 20, s63_val);
    // +176 = mapping (y >= 0 enables UV transform)
    write_f32(unif, 176, 0.0);
    write_f32(unif, 180, if use_uv_xform { 0.0 } else { -1.0 });
    write_f32(unif, 184, 1.0);
    write_f32(unif, 188, 1.0);
    write_f32(unif, 0x154, 1.0); // slice override

    // 13. Feature flags at B_FLAGS (+0 = s49)
    let flags = buf_addr(B_FLAGS);
    write_u32(flags, 0, s49_flags);

    // 14. Material table at B_MATERIAL (offset 0..256):
    // Set exact 2D (0..t_2d_count-1) vs 2D_ARRAY (t_arr_base..t_arr_base+t_arr_count-1) indices!
    let mat = buf_addr(B_MATERIAL);
    for d in 0..64u32 {
        write_u32(mat, (d * 4) as usize, d % t_2d_count);
    }
    // 2D_ARRAY slots at s14+12 (+0, +4, +12, +20) => dwords 3, 4, 6, 8:
    write_u32(mat, 12, t_arr_base + (0 % t_arr_count)); // s64
    write_u32(mat, 16, t_arr_base + (1 % t_arr_count)); // s65
    write_u32(mat, 24, t_arr_base + (2 % t_arr_count)); // s67 / +24u
    write_u32(mat, 32, t_arr_base + (3 % t_arr_count)); // s69

    // 15. Bindless per-part / detail tables (B_PART_BIAS, B_S1C0, B_S520, B_S540, B_S5C0, B_S640, B_S6E0):
    // Make every entry contain valid small 2D texture indices (1..t_2d_count-1) varying per entry
    // so divergent waterfall loops load MULTIPLE distinct valid 2D T#s within a single wave!
    for &slot in &[B_PART_BIAS, B_S1C0, B_S520, B_S540, B_S5C0, B_S640, B_S6E0] {
        let base = buf_addr(slot);
        for d in 0..1024u32 {
            // Mix small valid texture indices (1..t_2d_count-1) and small packed halves
            let idx = 1 + (d % (t_2d_count - 1));
            // Keep lower 16 bits and upper 16 bits valid small indices where bitfieldExtract is used
            if slot == B_S5C0 || slot == B_S520 || slot == B_S540 {
                write_u32(
                    base,
                    (d * 4) as usize,
                    idx | (((idx + 1) % t_2d_count) << 16),
                );
            }
        }
    }
    // In B_PART_BIAS (stride 100 bytes per part) and B_S6E0 / B_S640: keep texture index fields in 1..t_2d_count-1!
    for part in 0..32usize {
        let p = buf_addr(B_PART_BIAS);
        let o = part * 100;
        for f in 0..25usize {
            let idx = 1 + ((part * 3 + f) as u32 % (t_2d_count - 1));
            // Offsets 4, 8, 12, 40, 48, 56 often carry texture indices or packed masks
            if matches!(f, 0 | 1 | 2 | 3 | 10 | 12 | 14) {
                write_u32(p, o + f * 4, idx | (((idx + 2) % t_2d_count) << 16));
            }
        }
    }
    // B_S640 & B_S6E0: ensure offset +40 and every 4-dword record has small valid 2D T# indices (1..t_2d_count-1)
    for &slot in &[B_S640, B_S6E0, B_S1C0] {
        let base = buf_addr(slot);
        for d in 0..2048u32 {
            let idx = 1 + (d % (t_2d_count - 1));
            write_u32(base, (d * 4) as usize, idx);
        }
    }
}

const MARK: u8 = 0xa5;

impl Commands {
    fn draw(
        &self,
        cmd: VkCommandBuffer,
        targets: &Targets,
        pipeline: &Pipeline,
        push: &[u32; 64],
        mask: u8,
        draws: u32,
    ) {
        let call = Draw {
            pipeline,
            area: targets.area(),
            push: *push,
            mask,
            draws,
        };
        self.render(cmd, targets, 1., 0, [call]);
    }
}

const ARM: [&str; 4] = ["stock0", "candidate0", "stock1", "candidate1"];
const PLANES: [&str; 8] = ["RT0", "RT1", "RT2", "RT3", "RT4", "RT5", "D32", "S8"];

fn plane(data: &[u8], i: usize) -> &[u8] {
    let pixels = data.len() / 29;
    &data[i * 4 * pixels..((i + 1) * 4).min(29) * pixels]
}

// Use the same pipeline, mask, single indirect command and attachments for
// readback and timing. A passing depth test writes MARK to stencil.
fn verify(
    cmds: &Commands,
    targets: &Targets,
    arms: &[Pipeline; 4],
    push: &[u32; 64],
    name: &str,
    masks: &[u8],
    timed: Option<&Work>,
) -> [u8; 32] {
    assert_eq!(masks.first(), Some(&15), "the full quad is the reference");
    let ctx = cmds.ctx;
    let w = targets.width as usize;
    let pixels = w * targets.height as usize;
    let size = pixels * 29; // six RGBA8 or RG16, D32, S8
    let bytes = size * arms.len();
    let back = cmds.readback.at_least(bytes as u64).unwrap();
    let mut full = vec![];
    let mut at_one = None;
    let mut digest = Sha256::new();
    let draws = masks
        .iter()
        .map(|&m| (m, 1))
        .chain(timed.map(|w| (w.mask, w.draws)));
    for (mask, repeat) in draws {
        ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
            for (i, arm) in arms.iter().enumerate() {
                targets.transition(ctx, cmd, false);
                cmds.draw(cmd, targets, arm, push, mask, repeat);
                targets.copy(ctx, cmd, back.buffer, (i * size) as u64);
            }
            Ok(())
        })
        .unwrap();
        let data = unsafe { std::slice::from_raw_parts(back.mapped, bytes) };
        let reference = &data[..size];
        digest.update(reference);
        for (i, other) in data.chunks_exact(size).enumerate().skip(1) {
            if reference != other {
                for (p, label) in PLANES.iter().enumerate() {
                    let a = plane(reference, p);
                    let b = plane(other, p);
                    if let Some(at) = a.iter().zip(b).position(|(a, b)| a != b) {
                        let px = if p == 7 { at } else { at / 4 };
                        let count = a.iter().zip(b).filter(|(a, b)| a != b).count();
                        eprintln!(
                            "DIFF {name} mask={mask:x} {} {label} {count} bytes, first at ({},{}) {:02x} vs {:02x}",
                            ARM[i],
                            px % w,
                            px / w,
                            a[at],
                            b[at]
                        );
                    }
                }
                panic!("parity failed");
            }
        }
        if timed.is_some_and(|w| w.mask == mask) {
            if repeat == 1 {
                at_one = Some(reference.to_vec());
            } else {
                assert!(
                    at_one.as_deref() == Some(reference),
                    "{name} repeated draws changed the image"
                );
                println!("REPEATED {name} mask={mask:x} count={repeat} bytes={size}");
                continue;
            }
        }
        let stencil = plane(reference, 7);
        let covered = stencil.iter().filter(|&&b| b == MARK).count();
        let depth = plane(reference, 6);
        if mask == 15 {
            full = reference.to_vec();
            if timed.is_some_and(Work::zero_pixels) {
                assert_eq!(covered, 0, "{name} unexpected coverage");
            } else {
                if timed.is_some_and(|w| matches!(w.shape.layout, Layout::OneTile)) {
                    assert_eq!(covered, 48, "{name} expected a single 8 by 6 tile");
                }
                assert!(covered > 0, "{name} no samples passed");
                assert!(
                    plane(reference, 0).iter().any(|&b| b != 0),
                    "{name} no color"
                );
            }
        }
        let all = plane(&full, 7);
        for (i, &value) in stencil.iter().enumerate() {
            let bit = ((i % w) & 1) + 2 * ((i / w) & 1);
            let expected = if mask & (1 << bit) != 0 { all[i] } else { 0 };
            assert!(
                value == MARK || value == 0,
                "{name} unexpected stencil {value} at {i}"
            );
            if value == 0 {
                for j in 0..6 {
                    assert_eq!(
                        plane(reference, j)[4 * i..4 * i + 4],
                        [0u8; 4],
                        "{name} RT{j} outside coverage at {i}"
                    );
                }
            }
            assert_eq!(value, expected, "{name} pixel {i} mask={mask:x}");
            assert_eq!(
                depth[4 * i..4 * i + 4] != 1.0f32.to_le_bytes(),
                value == MARK,
                "{name} depth/stencil disagree at {i}"
            );
        }
        if mask == 1 {
            let changed: [usize; 8] = std::array::from_fn(|i| {
                plane(&full, i)
                    .iter()
                    .zip(plane(reference, i))
                    .filter(|(a, b)| a != b)
                    .count()
            });
            assert!(
                changed[7] > 0 && changed[6] > 0 && changed[5] > 0 && changed[0] > 0 && covered > 0,
                "{name} ignored mask"
            );
            println!("CONTROL {name} ignored_mask_bytes={changed:?}");
        }
        println!(
            "EXACT {name} mask={mask:x} pixels={covered} bytes={size} sha256={:x} rt5={:x}",
            Sha256::digest(reference),
            Sha256::digest(plane(reference, 5))
        );
    }
    digest.finalize().into()
}

// ABBA and BAAB have distinct opening arms. Within one round, every pair
// gets both orders. Rotate the first pair and the first order across rounds.
const PAIRS: [(usize, usize); 9] = [
    (0, 0),
    (0, 1),
    (0, 2),
    (0, 3),
    (3, 3),
    (1, 3),
    (2, 3),
    (1, 1),
    (2, 2),
];
const ROUNDS: usize = 8;
const BLOCKS: usize = 16;

impl Work {
    fn zero_pixels(&self) -> bool {
        matches!(self.shape.layout, Layout::Slivers(..) | Layout::Tiny)
    }
}

fn times(
    cmds: &Commands,
    targets: &Targets,
    arms: &[Pipeline; 4],
    push: &[u32; 64],
    work: &Work,
    reverse: bool,
) {
    let ctx = cmds.ctx;
    let bits = ctx.timestamp_bits(ctx.graphics_queue().family());
    assert!((1..=64).contains(&bits) && ctx.properties.limits.timestamp_period > 0.);
    let valid = u64::MAX >> (64 - bits);
    let count = (2 * ROUNDS * PAIRS.len() * 8) as u32;
    let pool = Queries::new(ctx, VK_QUERY_TYPE_TIMESTAMP, count, 0).unwrap();
    let mut ticks = vec![0u64; count as usize];
    let mut order = Vec::with_capacity((count / 8) as usize);
    for block in 0..=BLOCKS {
        order.clear();
        for r in 0..ROUNDS {
            for j in 0..PAIRS.len() {
                let id = (block + r + j) % PAIRS.len();
                let (a, b) = PAIRS[if reverse { PAIRS.len() - 1 - id } else { id }];
                for side in 0..2 {
                    let ba = (r + j + side + block + usize::from(reverse)) % 2 != 0;
                    order.push((a, b, ba, if ba { [b, a, a, b] } else { [a, b, b, a] }));
                }
            }
        }
        ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
            pool.reset(cmd);
            for (i, &arm) in order.iter().flat_map(|(_, _, _, items)| items).enumerate() {
                targets.transition(ctx, cmd, false);
                let stamp = |q| unsafe {
                    (ctx.dev.cmd_write_timestamp2)(
                        cmd,
                        VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                        pool.pool,
                        q,
                    )
                };
                stamp(2 * i as u32);
                cmds.draw(cmd, targets, &arms[arm], push, work.mask, work.draws);
                stamp(2 * i as u32 + 1);
            }
            Ok(())
        })
        .unwrap();
        pool.read(&mut ticks, 8).unwrap();
        // Discard the first full block. Keep each consecutive quartet intact.
        for (&(a, b, ba, _), row) in order.iter().zip(ticks.as_chunks::<8>().0) {
            let delta: [u64; 4] =
                std::array::from_fn(|i| row[2 * i + 1].wrapping_sub(row[2 * i]) & valid);
            assert!(
                delta.iter().all(|&d| d != 0 && d <= valid / 2),
                "invalid stamp pair {row:?}"
            );
            if block > 0 {
                println!(
                    "TICKS {} {} {} {} {} {} {} {} {} {} {}",
                    work.name,
                    work.draws,
                    block,
                    ARM[a],
                    ARM[b],
                    if ba { "BAAB" } else { "ABBA" },
                    ctx.properties.limits.timestamp_period,
                    delta[0],
                    delta[1],
                    delta[2],
                    delta[3]
                );
            }
        }
    }
}

struct Work {
    shape: Geometry,
    name: &'static str,
    w: u32,
    h: u32,
    radius: f32,
    mask: u8,
    material: u32,
    draws: u32,
}

// Statistics queries stay outside the timestamp command buffers.
fn stats(
    cmds: &Commands,
    targets: &Targets,
    arms: &[Pipeline; 4],
    push: &[u32; 64],
    mask: u8,
) -> [[u64; 4]; 4] {
    type Begin = unsafe extern "system" fn(VkCommandBuffer, VkQueryPool, u32, u32);
    type End = unsafe extern "system" fn(VkCommandBuffer, VkQueryPool, u32);
    let ctx = cmds.ctx;
    let get = ctx.inst.get_device_proc_addr;
    let begin: Begin = unsafe { load_device_fn(get, ctx.device, c"vkCmdBeginQuery") }.unwrap();
    let end: End = unsafe { load_device_fn(get, ctx.device, c"vkCmdEndQuery") }.unwrap();
    // In bit order: clipper inputs, clipper outputs, fragment invocations
    // and mesh shader invocations.
    const PIPELINE_STATISTICS: u32 = 1;
    const CLIP_IN: u32 = 0x20;
    const CLIP_OUT: u32 = 0x40;
    const PS_INVOCATIONS: u32 = 0x80;
    const MS_INVOCATIONS: u32 = 0x1000;
    let statistics = CLIP_IN | CLIP_OUT | PS_INVOCATIONS | MS_INVOCATIONS;
    let pool = Queries::new(ctx, PIPELINE_STATISTICS, 4, statistics).unwrap();
    ctx.submit_one_shot(ctx.graphics_queue(), |cmd| {
        pool.reset(cmd);
        for (i, arm) in arms.iter().enumerate() {
            targets.transition(ctx, cmd, false);
            unsafe { begin(cmd, pool.pool, i as u32, 0) };
            cmds.draw(cmd, targets, arm, push, mask, 1);
            unsafe { end(cmd, pool.pool, i as u32) };
        }
        Ok(())
    })
    .unwrap();
    let mut result = [[0u64; 4]; 4];
    pool.read(result.as_flattened_mut(), 32).unwrap();
    result
}

fn census(cmds: &Commands, targets: &Targets, arms: &[Pipeline; 4], push: &[u32; 64], work: &Work) {
    let result = stats(cmds, targets, arms, push, work.mask);
    for (arm, [tri, clipped, pixels, mesh]) in ARM.into_iter().zip(result) {
        println!(
            "COUNTERS {} {arm} tri={tri} clipped={clipped} ps={pixels} ms={mesh}",
            work.name
        );
        assert_eq!(mesh, 128 * u64::from(work.shape.groups), "mesh invocations");
        assert_eq!(
            tri,
            u64::from(work.shape.triangles),
            "primitives at clipper"
        );
        assert_eq!(pixels == 0, work.zero_pixels(), "unexpected pixel work");
        if matches!(work.shape.layout, Layout::Slivers(..)) {
            assert_ne!(clipped, 0, "slivers must reach the clipper");
        }
        // On GFX11 the tiny1 stock draw reaches the clipper (8 primitives)
        // while invoking no pixels. GFX12's zero clipper
        // count is not a portable expectation. The full counter tuple must
        // match the shipping arm below, including this clipper count.
        if matches!(work.shape.layout, Layout::OneTile) {
            assert_eq!(pixels, 48, "unmatched pixel work");
        }
        assert_eq!(
            [tri, clipped, pixels, mesh],
            result[0],
            "unequal work across arms"
        );
    }
    if work.shape.mode == 0 {
        return;
    }
    for mode in [0, work.shape.mode & 0x1000_03ff] {
        let mut wrong = *push;
        wrong[13] = mode;
        for [tri, _, pixels, mesh] in stats(cmds, targets, arms, &wrong, work.mask) {
            assert_eq!(mesh, 128 * u64::from(work.shape.groups), "mesh invocations");
            assert_eq!(
                tri,
                u64::from(work.shape.groups),
                "expected one degenerate triangle per meshlet"
            );
            assert_eq!(pixels, 0, "index control must not shade");
        }
        println!("INDEX_CONTROL {} mode={mode:08x} ps=0", work.name);
    }
}

// Each group count, primitive total and push word comes from the same
// S01 draw in a downtown spin. The index values, geometry and footprint
// are synthetic. In the tile cases only group zero is inside the viewport.
// Slivers(step, phase) varies the diagonal strip to approximate the
// observed clipper counts without hitting any pixel centers. Tiny also
// shades no pixels; its clipper count is compared with the shipping arm.
// Both keep the full quad mask enabled.
fn multi_meshlet() -> Vec<Work> {
    use Layout::*;
    [
        ("g1", 1, 72, 0x100a_4096, Spread, 6., 128),
        ("tile5", 5, 469, 0x1007_3496, OneTile, 8., 64),
        ("tile34", 34, 4268, 0x1007_0096, OneTile, 8., 64),
        ("tile127", 127, 15458, 0x1006_9896, OneTile, 8., 64),
        ("g5", 5, 469, 0x1007_3496, Spread, 9., 64),
        ("g34", 34, 4268, 0x1007_0096, Spread, 7., 64),
        ("g127", 127, 15458, 0x1006_9896, Spread, 50., 16),
        ("sub1", 1, 8, 0x100a_1896, Slivers(500, 0), 0.5, 128),
        ("sub2", 2, 114, 0x100a_9c96, Slivers(875, 1250), 0.5, 128),
        ("sub5", 5, 467, 0x1005_d496, Slivers(625, 1250), 0.5, 64),
        ("sub34", 34, 3813, 0x1008_3496, Slivers(800, 0), 0.5, 64),
        ("tiny1", 1, 8, 0x100a_d096, Tiny, 0.5, 128),
        // Two-pixel cells cover both quad rows for the partial-mask witness.
        ("tiny1_covered", 1, 8, 0x100a_d096, Spread, 16., 128),
        ("tiny5", 5, 467, 0x1009_8896, Tiny, 0.5, 64),
        ("tiny5_covered", 5, 467, 0x1009_8896, Spread, 16., 64),
    ]
    .map(
        |(name, groups, triangles, mode, layout, side, draws)| Work {
            name,
            w: 256,
            h: 256,
            radius: side / 256.,
            mask: 15,
            material: 0x15554,
            draws,
            shape: Geometry {
                groups,
                triangles,
                layout,
                mode,
            },
        },
    )
    .into()
}

fn main() {
    let mut args = std::env::args_os().skip(1);
    let mut stock_dir = None;
    let mut candidate_dir = None;
    let mut reverse = false;
    let mut parity_only = false;
    let mut skinned = false;
    let mut multi = false;
    let mut coverage = None;
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--stock-dir") => {
                stock_dir = Some(PathBuf::from(args.next().expect("missing stock directory")));
            }
            Some("--candidate-dir") => {
                candidate_dir = Some(PathBuf::from(
                    args.next().expect("missing candidate directory"),
                ));
            }
            Some("--multi-meshlet") => multi = true,
            Some("--coverage") => {
                let value = args.next().expect("missing coverage");
                assert!(matches!(value.to_str(), Some("high" | "mixed" | "small")));
                coverage = Some(value);
            }
            Some("--reverse") => reverse = true,
            Some("--parity-only") => parity_only = true,
            Some("--skinned") => skinned = true,
            Some("-h" | "--help") => {
                eprintln!(
                    "Usage: s01_pixel_replay --stock-dir <DIR> --candidate-dir <DIR> [--parity-only] [--coverage high|mixed|small] [--reverse] [--skinned] [--multi-meshlet]"
                );
                return;
            }
            _ => panic!("unknown argument {arg:?}"),
        }
    }
    let stock_dir = stock_dir.expect("pass --stock-dir");
    let candidate_dir = candidate_dir.expect("pass --candidate-dir");
    assert!(
        !(skinned && multi),
        "skinned audit uses the five coverage cases"
    );
    let formats =
        std::fs::read(stock_dir.join("guest.targets.bin")).expect("recorded attachment formats");
    assert_eq!(formats[16..22], FORMATS.map(|f| f as u8));
    assert_eq!(formats[36], 20, "D32/S8");
    assert_eq!(
        formats,
        std::fs::read(candidate_dir.join("guest.targets.bin")).expect("candidate target metadata"),
        "target metadata must stay unchanged across pixel arms"
    );
    println!("SKINNING enabled={skinned}");
    let ctx = VkContext::global().expect("Vulkan context");
    let runner = Runner::new(ctx).expect("Runner::new");
    runner.declare((4 << 20, 1 << 37)).expect("declare identity space");
    let host = ctx.host();
    println!(
        "GPU: {:?} (native_mix_f16={})",
        ctx.device_name, host.native_mix_f16
    );

    // Build both arms from the runtime's staged programs. A dump contains
    // raw blobs, before user layout, target formats and output liveness.
    pengvin_gpu::host_rt::probe();
    let target = pengvin_gpu::d3d12x::precompile::translation_target();
    println!("Translation target {target:?}");
    assert_eq!(target.gfx, pengvin_shader::HostGfx::Gfx11);
    assert!(
        target.native_lanes() && !target.quad_mask_word,
        "requires native lanes and hardware quad masking"
    );
    let ms_tr = production(&stock_dir, "ms");
    let ms_nat_words = production(&candidate_dir, "ms");
    let ps_tr = production(&stock_dir, "ps");
    let ps_nat_words = production(&candidate_dir, "ps");
    assert_eq!(
        ms_tr, ms_nat_words,
        "the production translated mesh must stay unchanged"
    );
    println!(
        "SPIR-V words: ms_tr={} ms_nat={} ps_tr={} ps_nat={}",
        ms_tr.len(),
        ms_nat_words.len(),
        ps_tr.len(),
        ps_nat_words.len()
    );

    for (stage, words) in [
        ("translator mesh", &ms_tr),
        ("translator pixel", &ps_tr),
        ("candidate mesh", &ms_nat_words),
        ("candidate pixel", &ps_nat_words),
    ] {
        println!("{stage} sha256={}", gpu::sha256(words));
    }

    let commands = Commands::new(ctx).expect("mesh and hardware quad masking");
    let small = Targets::new(ctx, 256, 256);
    let compile = |ms: &[u32], ps: &[u32]| {
        build_pipeline(ctx, &small, ms, ps, VK_COMPARE_OP_ALWAYS, u32::from(MARK)).unwrap()
    };
    let mut created: [(usize, Pipeline); 4] = std::array::from_fn(|step| {
        let index = if reverse { 3 - step } else { step };
        let pixel = if index % 2 == 0 {
            &ps_tr
        } else {
            &ps_nat_words
        };
        (index, compile(&ms_tr, pixel))
    });
    created.sort_unstable_by_key(|&(index, _)| index);
    let arms = created.map(|(_, pipeline)| pipeline);
    println!("CREATION reverse={reverse} arms={ARM:?}");
    // Include the device counters used by the translator in the identity map.
    let mut placements: Vec<(u64, Vec<u8>)> = vec![
        (ARGUMENTS, vec![0u8; 0x4000]),
        (SCENE_TABLE, vec![0u8; 0x4000]),
        (MODEL_TABLE, vec![0u8; 0x4000]),
        (UNIFORM_TABLE, vec![0u8; 0x4000]),
        (TSHARP_HEAP, vec![0u8; 0x1_0000]),
        (SSHARP_HEAP, vec![0u8; 0x4000]),
    ];
    for slot in 0..NUM_BUFS {
        placements.push((buf_addr(slot), vec![0u8; BUF_STRIDE as usize]));
    }
    // GFX11 exports do not enable the GFX12-only card-miss counters.
    runner.place(&placements).expect("place identity memory");

    for i in 0..3 {
        write_u32(ARGUMENTS, 4 * i, 1);
    }
    // Wire V# descriptors into sceneTable, modelTable, uniformTable
    let scene = [0x0a0, 0x1c0, 0x520, 0x540, 0x5c0, 0x600, 0x640, 0x6e0, 0xa00, 0xaa0, 0xac0, 0xb20];
    let model = [0x000, 0x040, 0x060, 0x0a0, 0x0c0, 0x0e0, 0x100, 0x120, 0x140];
    let tables = (scene.map(|at| (SCENE_TABLE, at)).into_iter())
        .chain(model.map(|at| (MODEL_TABLE, at)))
        .chain([(UNIFORM_TABLE, 0)]);
    for (slot, (table, at)) in tables.enumerate() {
        write_vsharp(table, at, buf_addr(slot), BUF_STRIDE as u32 / 4, 4);
    }
    // Create 16 2D textures (indices 0..16) and 8 2D_ARRAY textures (indices 16..24)
    let mut textures: Vec<NativeImage> = Vec::new();
    let t_2d_count = 16u32;
    let t_arr_base = 16u32;
    let t_arr_count = 8u32;
    for k in 0..t_2d_count {
        let fmt = if k % 4 == 0 { 29 } else { 28 }; // mix sRGB & UNORM
        let data = texel_bytes(k + 10, mip_chain_rgba(32, 1));
        let img = runner
            .texture(NativeImageDesc::tex2d(fmt, 32, 32, 6), &data)
            .expect("tex2d");
        let tsharp = ctx
            .descriptors()
            .sampled_image_tsharp(img.default_view, SAMPLED);
        write_words(TSHARP_HEAP, (k as usize) * 32, &tsharp);
        textures.push(img);
    }
    for k in 0..t_arr_count {
        let data = texel_bytes(k + 100, mip_chain_rgba(16, 4));
        let img = runner
            .texture(NativeImageDesc::tex2d_array(28, 16, 16, 4, 5), &data)
            .expect("tex2d_array");
        let tsharp = ctx
            .descriptors()
            .sampled_image_tsharp(img.default_view, SAMPLED);
        let idx = (t_arr_base + k) as usize;
        write_words(TSHARP_HEAP, idx * 32, &tsharp);
        textures.push(img);
    }
    // Mirror valid 2D T#s into indices 24..512 just in case any random table lookup hits higher index
    for idx in 24..512usize {
        let src_off = (idx % t_2d_count as usize) * 32;
        for w_i in 0..8 {
            let w = unsafe { ((TSHARP_HEAP as usize + src_off + w_i * 4) as *const u32).read() };
            write_u32(TSHARP_HEAP, idx * 32 + w_i * 4, w);
        }
    }

    // Create 4 real RADV samplers at +0x400, +0x430, +0x470, +0x4b0
    let linear = SamplerDesc::default();
    let s_descs = [
        (0x400usize, linear),
        (0x430, SamplerDesc { address_u: 2, address_v: 2, address_w: 2, ..linear }),
        (0x470, SamplerDesc { mag_filter: 0, min_filter: 0, mipmap_mode: 0, ..linear }),
        (0x4b0, SamplerDesc { address_u: 1, address_v: 1, address_w: 1, ..linear }),
    ];
    let mut samplers = Vec::new();
    for (off, desc) in s_descs {
        let (samp, ssharp) = ctx.descriptors().sampler_ssharp(&desc).expect("ssharp");
        write_words(SSHARP_HEAP, off, &ssharp);
        samplers.push(samp);
    }

    let make_push = |draw_mode: u32, mat_off: u32| -> [u32; 64] {
        let mut p = [0u32; 64];
        p[8] = SCENE_TABLE as u32;
        p[9] = MODEL_TABLE as u32;
        p[10] = UNIFORM_TABLE as u32;
        p[11] = buf_addr(B_STREAMS) as u32;
        p[12] = (buf_addr(B_STREAMS) >> 32) as u32;
        p[13] = draw_mode;
        p[14] = mat_off;
        p[15] = TSHARP_HEAP as u32;
        p[16] = SSHARP_HEAP as u32;
        p
    };

    const FEATURES: [u32; 11] = [4, 6, 7, 8, 9, 10, 12, 13, 14, 16, 17];
    let full = [-1.0, -1.0, 1.0, 1.0];
    let plain = |name: String, s49: u32| (name, s49, 1.0, true, true, false, full);
    let mut cases = vec![plain("s49=0x3ffff (ALL OFF)".into(), 0x3_ffff)];
    cases.extend([2].into_iter().chain(FEATURES).map(|b| {
        plain(format!("only bit {b:>2} ON ({:#07x})", 0x3_ffff ^ 1 << b), 0x3_ffff ^ 1 << b)
    }));
    cases.push(plain("s49=0x00004 (all except bit 2)".into(), 4));
    cases.extend(FEATURES.map(|b| plain(format!("0x00004 | bit {b} OFF"), 4 | 1 << b)));
    cases.push(plain("s49=0x00000 (ALL ON)".into(), 0));
    cases.push(("s49=0x00000 (altUV+snorm+nonrot+uvxf)".into(), 0, 0.0, false, false, true, full));
    cases.push(("partial-wave edge tris (ALL ON)".into(), 0, 1.0, true, true, false, [-0.73, -0.41, 0.69, 0.83]));
    let all_masks: Vec<u8> = (0..16).rev().collect();

    if !multi {
        println!("\n=== BIT-FOR-BIT PARITY SUITE (256x256, 6 MRTs + D32/S8) ===");
        for (name, s49, s63, uv_f32, rot_frame, uv_xform, bounds) in &cases {
            build_meshlet_grid(GRID, *bounds, *uv_f32, *rot_frame, skinned);
            populate_scene_buffers(t_2d_count, t_arr_base, t_arr_count, *s49, *s63, 256, 256, *uv_xform);
            verify(&commands, &small, &arms, &make_push(0, 0), name, &all_masks, None);
        }
        println!("PARITY {} scenes x 16 masks", cases.len());
    }
    // Keep material, geometry and meshlet count fixed while changing coverage.
    // Always pass depth so every repeated indirect draw runs the pixel work.
    let mut work = if multi {
        multi_meshlet()
    } else {
        [
            ("tiny", 256, 256, 0.03125, 15, 0x15554, 128),
            ("small", 256, 256, 0.15, 15, 0x15554, 64),
            ("medium", 256, 256, 1., 15, 0x15554, 16),
            ("half", 256, 256, 1., 9, 0x15554, 16),
            ("large", 2288, 960, 1., 15, 0x15554, 2),
            ("large_all", 2288, 960, 1., 15, 0, 2),
        ]
        .map(|(name, w, h, radius, mask, material, draws)| Work { shape: GRID, name, w, h, radius, mask, material, draws })
        .into()
    };
    if let Some(coverage) = coverage.as_ref() {
        assert!(
            !multi,
            "pixel coverage and meshlet census are separate modes"
        );
        let names: &[&str] = match coverage.to_str().unwrap() {
            "high" => &["large", "large_all"],
            "mixed" => &["medium", "half"],
            "small" => &["small"],
            _ => unreachable!(),
        };
        work.retain(|w| names.contains(&w.name));
        assert!(!work.is_empty());
    }
    if reverse {
        work.reverse();
    }
    let large = (!multi).then(|| Targets::new(ctx, 2288, 960));
    let inputs = |scene: &Work| {
        let r = scene.radius;
        let ry = if matches!(scene.shape.layout, Layout::OneTile) { r * 0.75 } else { r };
        build_meshlet_grid(scene.shape, [-r, -ry, r, ry], true, true, skinned);
        populate_scene_buffers(t_2d_count, t_arr_base, t_arr_count, scene.material, 1., scene.w, scene.h, false);
        let target = if scene.w == small.width { &small } else { large.as_ref().unwrap() };
        assert_eq!((target.width, target.height), (scene.w, scene.h));
        prepare_indices(scene.shape);
        (target, make_push(scene.shape.mode, 0))
    };
    for scene in &work {
        let (targets, push) = inputs(scene);
        let masks = if scene.zero_pixels() {
            vec![15]
        } else if multi {
            all_masks.clone()
        } else if scene.mask == 15 {
            vec![15, 1]
        } else {
            vec![15, 1, scene.mask]
        };
        census(&commands, targets, &arms, &push, scene);
        let run = |name: &str| verify(&commands, targets, &arms, &push, name, &masks, Some(scene));
        let original = run(scene.name);
        if skinned {
            patch_skin_weights(scene.shape, true);
            let control = run(&format!("{}-one-bone", scene.name));
            assert_ne!(original, control, "skin weights must affect GPU output");
            patch_skin_weights(scene.shape, false);
            assert_eq!(original, run(scene.name), "skin control must restore exact output");
            println!("SKIN_CONTROL {} changed=true restored=true", scene.name);
        }
    }
    if !parity_only {
        for scene in &work {
            let (targets, push) = inputs(scene);
            let frozen_inputs = || {
                let mut digest = Sha256::new();
                for (address, bytes) in &placements {
                    digest.update(address.to_le_bytes());
                    digest.update((bytes.len() as u64).to_le_bytes());
                    digest.update(unsafe {
                        std::slice::from_raw_parts(*address as *const u8, bytes.len())
                    });
                }
                <[u8; 32]>::from(digest.finalize())
            };
            let frozen = frozen_inputs();
            let masks = if scene.mask == 15 { vec![15] } else { vec![15, scene.mask] };
            let run = || verify(&commands, targets, &arms, &push, scene.name, &masks, Some(scene));
            let before = run();
            times(&commands, targets, &arms, &push, scene, reverse);
            assert_eq!(before, run(), "outputs changed across timing: {}", scene.name);
            assert_eq!(frozen, frozen_inputs(), "input arena changed: {}", scene.name);
            println!("TIMING_PARITY {} exact=true input_unchanged=true", scene.name);
        }
    }
    drop(arms);
    for sampler in samplers {
        unsafe { (ctx.dev.destroy_sampler)(ctx.device, sampler, std::ptr::null()) };
    }
}
