// Offline S09 replay adapted from #2542; all fixture inputs are generated here.
use pengvin_gpu::d3d12x::shipped;
#[path = "support/card.rs"]
mod card;
#[path = "support/spirv.rs"]
mod spv;

use std::cell::{RefCell, RefMut};
use std::path::PathBuf;
use std::process::ExitCode;

use pengvin_gpu::d3d12x::encode_typed_buffer_vsharp;
use pengvin_gpu::vk::ffi::*;
use pengvin_gpu::vk::harness::Runner;
use pengvin_gpu::vk::{VkContext, VkError};
use pengvin_shader::gfx10::exec::{EXEC, Host, Machine, Program, Wave};
use pengvin_shader::gfx10::{Fields, Instruction, Operand};
use pengvin_shader::spirv::Addresses;
use pengvin_shader::spirv::{program_id, translate_gfx10_to_spirv};
use pengvin_shader::{ShaderOptions, fspx_compute_slices};

const TARGET_PROGRAM_ID: u32 = 0x4af3_d052;
const ROOT_FLAGS_S09: u32 = 0x400;
const ARENA_BYTES: usize = 32 << 20;
const IDENTITY_BASE: u32 = 0x1000_0000;
const SENTINEL_BYTE: u8 = 0xA5;
const BATCH_BYTES: u32 = 0xb0;
const SUBNORMAL_BATCH0: &str = "subnormal FTZ Batch 0 (mul/fma/settleFusedMin/vel)";
const BATCH_MIXES: [(u32, u32); 3] = [(896, 16), (1492, 23), (2011, 32)];

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R8G8B8A8_UINT: u32 = 30;
const DXGI_FORMAT_R16G16_FLOAT: u32 = 34;
const DXGI_FORMAT_R16G16_UINT: u32 = 36;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_R32_SINT: u32 = 43;
const DXGI_FORMAT_R16_UINT: u32 = 57;
const DXGI_FORMAT_R8_UINT: u32 = 62;
const MAPPING_IDENTITY: u32 = 0x688;
const MAPPING_SEL_Y: u32 = 0x689;
const IDENTITY_3X4: [[f32; 4]; 3] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
];

// Arena-relative layout constants (fit cleanly inside ARENA_BYTES).
const OFF_S4: u32 = 0x0000_0000;
const OFF_S5: u32 = 0x0000_0800;
const OFF_HEAP: u32 = 0x0000_1000;
const OFF_BUF000: u32 = 0x0000_2000;
const OFF_BONES: u32 = 0x0000_3000;
const OFF_BATCHES: u32 = 0x0000_8000;
const OFF_VIS_MASKS: u32 = 0x0000_A000;
const OFF_BUF2E0: u32 = 0x0000_C000;
const OFF_PED_COMP: u32 = 0x0001_2000;
const OFF_OBJ: u32 = 0x0001_3000;
const OFF_DQ_PREV: u32 = 0x0001_4000;
const OFF_DQ_CURR: u32 = 0x0001_8000;
const OFF_ORIGIN: u32 = 0x0001_C000;
const OFF_VBUF0: u32 = 0x0002_0000;
const OFF_VBUF1: u32 = 0x0002_8000;
const OFF_MORPH: u32 = 0x0003_8000;
const OFF_DELTA_UNCOMP: u32 = 0x0004_0000;
const OFF_DELTA_COMP: u32 = 0x0004_8000;
const OFF_REMAP_R32: u32 = 0x0005_0000;
const OFF_REMAP_R16: u32 = 0x0005_4000;
const OFF_REMAP_R8: u32 = 0x0005_8000;
const OFF_REMAP_BENCH: u32 = 0x0006_0000;
const OFF_VBUF_BENCH: u32 = 0x0008_0000;
const OFF_OUT_POS: u32 = 0x00C0_0000;
const OFF_OUT_UAV0: u32 = 0x00F0_0000;
const OFF_OUT_UAV1: u32 = 0x0110_0000;
const OFF_OUT_UAV2: u32 = 0x0120_0000;

struct Cli {
    game: PathBuf,
    trace_interp: bool,
    parity_only: bool,
    reverse_create: bool,
    modules: Modules,
}

#[derive(Default)]
struct Modules {
    stock: Option<PathBuf>,
    expected: Option<PathBuf>,
    candidate: Option<PathBuf>,
}

fn parse_cli() -> Cli {
    let mut cli = Cli {
        game: PathBuf::from(".."),
        trace_interp: false,
        parity_only: false,
        reverse_create: false,
        modules: Modules::default(),
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut path = |what: &str| {
            PathBuf::from(
                args.next()
                    .unwrap_or_else(|| panic!("{arg} needs a {what}")),
            )
        };
        match arg.as_str() {
            "--game" => cli.game = path("directory"),
            "--reverse-create" => cli.reverse_create = true,
            "--stock-module" => cli.modules.stock = Some(path("file")),
            "--expected-module" => cli.modules.expected = Some(path("file")),
            "--module" => cli.modules.candidate = Some(path("file")),
            "--trace-interp" => cli.trace_interp = true,
            "--parity-only" => cli.parity_only = true,
            "--help" | "-h" => {
                println!(
                    "Usage: ped_skinning_parity [--game DIR] [--stock-module FILE] [--expected-module FILE] [--module FILE] [--trace-interp] [--parity-only] [--reverse-create]"
                );
                std::process::exit(0);
            }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }
    cli
}

fn load_s09(cli: &Cli) -> Result<(Vec<u8>, ShaderOptions), String> {
    let db = shipped::Shipped::open(&cli.game)?;
    for k in 0..db.compute_count() {
        let entry = db.compute(k)?;
        if program_id(entry.code) != TARGET_PROGRAM_ID {
            continue;
        }
        let prog = fspx_compute_slices(
            entry.packet,
            entry.hash,
            entry.code,
            entry.meta,
            Some(ROOT_FLAGS_S09),
        )
        .map_err(|e| format!("fspx_compute_slices entry {k}: {e}"))?;
        let opts = ShaderOptions {
            table_cbvs: pengvin_shader::spirv::table_cbv_resources(&prog.used).into(),
            ..ShaderOptions::from_native(&prog)
        };
        return Ok((prog.code, opts));
    }
    Err(format!(
        "program {TARGET_PROGRAM_ID:08x} not found in {}/shaders.rpf",
        cli.game.display()
    ))
}

fn f32_to_f16(x: f32) -> u16 {
    pengvin_shader::gfx10::exec::num::f32_to_f16(x, false)
}

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

fn raw_vsharp(va: u64, bytes: u32) -> [u32; 4] {
    [
        va as u32,
        (va >> 32) as u32 & 0xFFFF,
        bytes,
        0xFAC | (20 << 12) | (1 << 24) | (3 << 28),
    ]
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RemapFormat {
    R32Uint,
    R16Uint,
    R8Uint,
    R32Sint,
    R16G16UintSelY,
}

impl RemapFormat {
    fn name(self) -> &'static str {
        match self {
            Self::R32Uint => "R32_UINT",
            Self::R16Uint => "R16_UINT",
            Self::R8Uint => "R8_UINT",
            Self::R32Sint => "R32_SINT(fb)",
            Self::R16G16UintSelY => "R16G16U.y(fb)",
        }
    }

    fn vsharp(self, va: u64, num_records: u32) -> [u32; 4] {
        let (stride, dxgi, mapping) = match self {
            Self::R32Uint => (4, DXGI_FORMAT_R32_UINT, MAPPING_IDENTITY),
            Self::R16Uint => (2, DXGI_FORMAT_R16_UINT, MAPPING_IDENTITY),
            Self::R8Uint => (1, DXGI_FORMAT_R8_UINT, MAPPING_IDENTITY),
            Self::R32Sint => (4, DXGI_FORMAT_R32_SINT, MAPPING_IDENTITY),
            Self::R16G16UintSelY => (4, DXGI_FORMAT_R16G16_UINT, MAPPING_SEL_Y),
        };
        encode_typed_buffer_vsharp(va, num_records, stride, dxgi, mapping)
    }

    fn write_table(self, arena: &Arena, off: u32, count: u32, modulus: u32) {
        for i in 0..count {
            let val = (i * 3 + 1) % modulus;
            match self {
                Self::R32Uint | Self::R32Sint => arena.write_u32(off + i * 4, val),
                Self::R16Uint => arena.write_bytes(off + i * 2, &(val as u16).to_le_bytes()),
                Self::R8Uint => arena.write_bytes(off + i, &[val as u8]),
                Self::R16G16UintSelY => {
                    let word = 0xBEEFu32 | (val << 16);
                    arena.write_u32(off + i * 4, word);
                }
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum UavFormat {
    R32Uint,
    R16Uint,
    R8G8B8A8Unorm,
    R8G8B8A8Uint,
    R16G16Float,
}

const UAV_FORMATS: [UavFormat; 5] = [
    UavFormat::R32Uint,
    UavFormat::R16Uint,
    UavFormat::R8G8B8A8Unorm,
    UavFormat::R8G8B8A8Uint,
    UavFormat::R16G16Float,
];

const REMAP_PAIRS: [(RemapFormat, UavFormat); 9] = [
    (RemapFormat::R32Uint, UavFormat::R32Uint),
    (RemapFormat::R16Uint, UavFormat::R32Uint),
    (RemapFormat::R8Uint, UavFormat::R32Uint),
    (RemapFormat::R32Sint, UavFormat::R32Uint),
    (RemapFormat::R16G16UintSelY, UavFormat::R32Uint),
    (RemapFormat::R16Uint, UavFormat::R16Uint),
    (RemapFormat::R16Uint, UavFormat::R8G8B8A8Unorm),
    (RemapFormat::R16Uint, UavFormat::R8G8B8A8Uint),
    (RemapFormat::R16Uint, UavFormat::R16G16Float),
];

impl UavFormat {
    fn name(self) -> &'static str {
        match self {
            Self::R32Uint => "R32_UINT",
            Self::R16Uint => "R16_UINT",
            Self::R8G8B8A8Unorm => "R8G8B8A8_UNORM",
            Self::R8G8B8A8Uint => "R8G8B8A8_UINT",
            Self::R16G16Float => "R16G16_FLOAT",
        }
    }

    fn elem_bytes(self) -> u32 {
        match self {
            Self::R16Uint => 2,
            Self::R32Uint | Self::R8G8B8A8Unorm | Self::R8G8B8A8Uint | Self::R16G16Float => 4,
        }
    }

    fn vsharp(self, va: u64, num_records: u32) -> [u32; 4] {
        let dxgi = match self {
            Self::R32Uint => DXGI_FORMAT_R32_UINT,
            Self::R16Uint => DXGI_FORMAT_R16_UINT,
            Self::R8G8B8A8Unorm => DXGI_FORMAT_R8G8B8A8_UNORM,
            Self::R8G8B8A8Uint => DXGI_FORMAT_R8G8B8A8_UINT,
            Self::R16G16Float => DXGI_FORMAT_R16G16_FLOAT,
        };
        encode_typed_buffer_vsharp(va, num_records, self.elem_bytes(), dxgi, MAPPING_IDENTITY)
    }
}

enum Arena {
    Cpu(RefCell<Vec<u8>>),
    Identity(Runner),
}

impl Arena {
    fn new_cpu() -> Self {
        Self::Cpu(RefCell::new(vec![0u8; ARENA_BYTES]))
    }

    fn new_identity(ctx: &'static VkContext) -> Result<Self, VkError> {
        let runs = [(u64::from(IDENTITY_BASE), vec![0u8; ARENA_BYTES])];
        Ok(Self::Identity(card::identity(ctx, &runs)?))
    }

    fn runner(&self) -> &Runner {
        match self {
            Self::Cpu(_) => unreachable!("CPU arena has no Vulkan runner"),
            Self::Identity(runner) => runner,
        }
    }

    fn cpu(&self) -> RefMut<'_, Vec<u8>> {
        match self {
            Self::Cpu(buf) => buf.borrow_mut(),
            Self::Identity(_) => unreachable!("the interpreter replays the CPU arena"),
        }
    }

    fn va(&self, off: u32) -> u64 {
        u64::from(IDENTITY_BASE) + u64::from(off)
    }

    fn with_bytes_mut<R>(&self, off: u32, len: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
        assert!(off as usize + len <= ARENA_BYTES);
        match self {
            Self::Cpu(buf) => f(&mut buf.borrow_mut()[off as usize..off as usize + len]),
            Self::Identity(_) => {
                f(unsafe { std::slice::from_raw_parts_mut(self.va(off) as *mut u8, len) })
            }
        }
    }

    fn clear_zero(&self) {
        self.fill_byte(0, ARENA_BYTES, 0);
    }

    fn fill_byte(&self, off: u32, len: usize, val: u8) {
        self.with_bytes_mut(off, len, |bytes| bytes.fill(val));
    }

    fn write_bytes(&self, off: u32, bytes: &[u8]) {
        self.with_bytes_mut(off, bytes.len(), |to| to.copy_from_slice(bytes));
    }

    fn write_u32(&self, off: u32, val: u32) {
        self.write_u32s(off, &[val]);
    }

    fn read_u32(&self, off: u32) -> u32 {
        u32::from_le_bytes(self.read_bytes(off, 4).try_into().unwrap())
    }

    fn write_f32(&self, off: u32, val: f32) {
        self.write_u32(off, val.to_bits());
    }

    fn write_u32s(&self, off: u32, vals: &[u32]) {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.write_bytes(off, &bytes);
    }

    fn write_f32s(&self, off: u32, vals: &[f32]) {
        let bits: Vec<u32> = vals.iter().map(|v| v.to_bits()).collect();
        self.write_u32s(off, &bits);
    }

    fn read_bytes(&self, off: u32, len: usize) -> Vec<u8> {
        self.with_bytes(off, len, <[u8]>::to_vec)
    }

    fn with_bytes<R>(&self, off: u32, len: usize, f: impl FnOnce(&[u8]) -> R) -> R {
        assert!(off as usize + len <= ARENA_BYTES);
        match self {
            Self::Cpu(buf) => f(&buf.borrow()[off as usize..off as usize + len]),
            Self::Identity(_) => {
                f(unsafe { std::slice::from_raw_parts(self.va(off) as *const u8, len) })
            }
        }
    }
}

#[derive(Clone, Copy)]
struct BatchSpec {
    pos_off: u32,
    pos_stride: u32,
    norm_off: u32,
    norm_stride: u32,
    tan_off: u32,
    tan_stride: u32,
    bi0_off: u32,
    bi0_stride: u32,
    bw0_off: u32,
    bw0_stride: u32,
    bi1_off: u32,
    bi1_stride: u32,
    bw1_off: u32,
    bw1_stride: u32,
    mat_base: u32,
    uav_heap_idx: u32,
    out_stride: u32,
    start_vtx: u32,
    vtx_count: u32,
    v4_heap_idx: u32,
    out_base_vtx: u32,
    morph_enable: f32,
    ped_vis_idx: f32,
    slot_a: f32,
    slot_b: f32,
    w96: u32,
    w100: u32,
    dq_enable: f32,
    dq_off: f32,
    curr_remap: f32,
    bone_base: f32,
    prev_remap: f32,
    w124: u32,
    morph_heap_idx: f32,
    morph_info_off: f32,
    delta_heap_idx: f32,
    obj_idx: f32,
    prev_bone_base: f32,
}

impl Default for BatchSpec {
    fn default() -> Self {
        Self {
            pos_off: 0,
            pos_stride: 12,
            norm_off: 0,
            norm_stride: 4,
            tan_off: 0,
            tan_stride: 0,
            bi0_off: 0,
            bi0_stride: 0,
            bw0_off: 0,
            bw0_stride: 4,
            bi1_off: 0,
            bi1_stride: 0,
            bw1_off: 0,
            bw1_stride: 0,
            mat_base: 0,
            uav_heap_idx: 1,
            out_stride: 2,
            start_vtx: 0,
            vtx_count: 0,
            v4_heap_idx: 5,
            out_base_vtx: 0,
            morph_enable: 0.0,
            ped_vis_idx: -1.0,
            slot_a: -1.0,
            slot_b: -1.0,
            w96: 0x4f80_0000, // >= 2^32 -> f2uSat == 0xffffffff (no sparse bone remap)
            w100: 0,
            dq_enable: 0.0,
            dq_off: 0.0,
            curr_remap: f32::from_bits(0x4f80_0000),
            bone_base: 0.0,
            prev_remap: f32::from_bits(0x4f80_0000),
            w124: 0,
            morph_heap_idx: 0.0,
            morph_info_off: 0.0,
            delta_heap_idx: 0.0,
            obj_idx: 0.0,
            prev_bone_base: 0.0,
        }
    }
}

impl BatchSpec {
    fn remapped(self, ped: f32, slots: [f32; 2], vis_off: u32, prev_remap: f32, heap: f32) -> Self {
        Self {
            ped_vis_idx: ped,
            slot_a: slots[0],
            slot_b: slots[1],
            w96: (vis_off as f32).to_bits(),
            w100: 4.0f32.to_bits(),
            curr_remap: 0.0,
            prev_remap,
            w124: heap.to_bits(),
            ..self
        }
    }

    fn words(&self) -> [u32; 44] {
        let mut words = [0; 44];
        words[..35].copy_from_slice(&[
            self.pos_off,
            self.pos_stride,
            self.norm_off,
            self.norm_stride,
            self.tan_off,
            self.tan_stride,
            self.bi0_off,
            self.bi0_stride,
            self.bw0_off,
            self.bw0_stride,
            self.bi1_off,
            self.bi1_stride,
            self.bw1_off,
            self.bw1_stride,
            self.mat_base,
            (self.out_stride << 24) | (self.uav_heap_idx & 0x00ff_ffff),
            self.start_vtx,
            self.vtx_count,
            self.v4_heap_idx,
            self.out_base_vtx & 0x00ff_ffff,
            self.morph_enable.to_bits(),
            self.ped_vis_idx.to_bits(),
            self.slot_a.to_bits(),
            self.slot_b.to_bits(),
            self.w96,
            self.w100,
            self.dq_enable.to_bits(),
            self.dq_off.to_bits(),
            self.curr_remap.to_bits(),
            self.bone_base.to_bits(),
            self.prev_remap.to_bits(),
            self.w124,
            self.morph_heap_idx.to_bits(),
            self.morph_info_off.to_bits(),
            self.delta_heap_idx.to_bits(),
        ]);
        words[42] = self.obj_idx.to_bits();
        words[43] = self.prev_bone_base.to_bits();
        words
    }
}

fn write_batches(arena: &Arena, batches: &[BatchSpec]) {
    for (idx, batch) in batches.iter().enumerate() {
        arena.write_u32s(OFF_BATCHES + idx as u32 * BATCH_BYTES, &batch.words());
    }
}

fn write_heap_slot(arena: &Arena, idx: u32, vsharp: [u32; 4]) {
    arena.write_u32s(OFF_HEAP + idx * 32, &vsharp);
}

fn s09_push(arena: &Arena, first_batch: u32, batch_count: u32, s8: u32, s9: u32) -> [u32; 64] {
    let mut p = [0u32; 64];
    p[4] = arena.va(OFF_S4) as u32;
    p[5] = arena.va(OFF_S5) as u32;
    p[6] = first_batch;
    p[7] = batch_count;
    p[8] = s8;
    p[9] = s9;
    p[10] = arena.va(OFF_HEAP) as u32;
    p
}

fn outputs(verts: u32, uav: UavFormat, guard: u32) -> [(u32, usize); 2] {
    [
        (OFF_OUT_POS - guard, (verts * 12 + 64 + guard) as usize),
        (
            OFF_OUT_UAV0 - guard,
            (verts * 2 * uav.elem_bytes() + 64 + guard) as usize,
        ),
    ]
}

fn streams<const N: usize>(arena: &Arena, verts: u32, strides: [u32; N]) -> [u32; N] {
    let mut end = 0;
    let offsets = strides.map(|stride| {
        let at = end;
        end += verts * stride;
        at
    });
    assert!(OFF_VBUF_BENCH + end <= OFF_OUT_POS);
    write_heap_slot(arena, 5, raw_vsharp(arena.va(OFF_VBUF_BENCH), end));
    offsets
}

fn pack_pos64(x_bits: u32, y_bits: u32, z_bits: u32, axis_code: u32) -> [u32; 2] {
    // Fits inverse of unpackPos64: x=bits[0..21), y=bits[21..42), z=bits[42..62), axis=bits[62..64).
    let w: u64 = u64::from(x_bits & 0x1f_ffff)
        | (u64::from(y_bits & 0x1f_ffff) << 21)
        | (u64::from(z_bits & 0xf_ffff) << 42)
        | (u64::from(axis_code & 3) << 62);
    [w as u32, (w >> 32) as u32]
}

fn pack_snorm_10_10_10_2(x: f32, y: f32, z: f32, w2: u32) -> u32 {
    let q = |v: f32| -> u32 {
        let i = ((v * 511.5).round() as i32).clamp(-512, 511);
        (i + 512) as u32 & 0x3ff
    };
    q(x) | (q(y) << 10) | (q(z) << 20) | ((w2 & 3) << 30)
}

fn oct_encode(v: [f32; 3]) -> (f32, f32) {
    let l1 = v[0].abs() + v[1].abs() + v[2].abs();
    let inv = if l1 > 0.0 { 1.0 / l1 } else { 0.0 };
    let mut ox = v[0] * inv;
    let mut oy = v[1] * inv;
    if v[2] < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
        let fx = (1.0 - oy.abs()) * sx;
        let fy = (1.0 - ox.abs()) * sy;
        ox = fx;
        oy = fy;
    }
    (ox, oy)
}

fn pack_frame_format_a(nx: f32, ny: f32, nz: f32, angle_10: u32, handed_neg: u32) -> u32 {
    let (ox, oy) = oct_encode([nx, ny, nz]);
    let q10 = |v: f32| -> u32 { (((v * 0.5 + 0.5) * 1023.0).round() as i32).clamp(0, 1023) as u32 };
    0x8000_0000 | ((handed_neg & 1) << 30) | ((angle_10 & 0x3ff) << 20) | (q10(oy) << 10) | q10(ox)
}

fn pack_frame_format_b(nx: f32, ny: f32, nz: f32, twist: u32, handed_neg: u32) -> u32 {
    let n_len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-20);
    let n = [nx / n_len, ny / n_len, nz / n_len];
    let up = if n[2].abs() < 0.9 {
        [0.0f32, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let bx = [
        up[1] * n[2] - up[2] * n[1],
        up[2] * n[0] - up[0] * n[2],
        up[0] * n[1] - up[1] * n[0],
    ];
    let b_len = (bx[0] * bx[0] + bx[1] * bx[1] + bx[2] * bx[2])
        .sqrt()
        .max(1e-20);
    let u = [bx[0] / b_len, bx[1] / b_len, bx[2] / b_len];
    let v = [
        n[1] * u[2] - n[2] * u[1],
        n[2] * u[0] - n[0] * u[2],
        n[0] * u[1] - n[1] * u[0],
    ];
    let ang = (twist as f32) * (std::f32::consts::TAU / 16.0);
    let (s, c) = ang.sin_cos();
    let t = [
        u[0] * c + v[0] * s,
        u[1] * c + v[1] * s,
        u[2] * c + v[2] * s,
    ];
    let (nox, noy) = oct_encode(n);
    let (tox, toy) = oct_encode(t);
    let q = |val: f32, maxv: u32| -> u32 {
        (((val * 0.5 + 0.5) * maxv as f32).round() as i32).clamp(0, maxv as i32) as u32
    };
    ((handed_neg & 1) << 30)
        | (q(toy, 127) << 23)
        | (q(tox, 127) << 16)
        | (q(noy, 255) << 8)
        | q(nox, 255)
}

fn write_mat3x4(arena: &Arena, off: u32, rows: [[f32; 4]; 3]) {
    arena.write_f32s(off, rows.as_flattened());
}

fn write_dq(arena: &Arena, off: u32, r: [f32; 4], d: [f32; 4]) {
    let words: [u32; 4] =
        std::array::from_fn(|k| u32::from(f32_to_f16(r[k])) | (u32::from(f32_to_f16(d[k])) << 16));
    arena.write_u32s(off, &words);
}

struct Scene {
    ranges: &'static [(u32, usize)],
    cases: Vec<(&'static str, [u32; 64], u32)>,
}

fn setup_base_tables(arena: &Arena, out_pos_bytes: u32, uav0: UavFormat, uav0_elems: u32) {
    assert!(OFF_OUT_POS + out_pos_bytes <= OFF_OUT_UAV0);
    assert!(OFF_OUT_UAV0 + uav0_elems * uav0.elem_bytes() + 64 <= OFF_OUT_UAV1);
    arena.clear_zero();
    let va = |off: u32| arena.va(off);

    // Note: buf000 holds pedVisSlot at offset (comp>>16)*0x1a0 + 160; give it OFF_BUF000.
    for (table, off, bytes) in [
        // s4 tables
        (OFF_S4 + 0x000, OFF_BUF000, 0x1000),
        (OFF_S4 + 0x020, OFF_BONES, 0x5000),
        (OFF_S4 + 0x1c0, OFF_BATCHES, 0x2000),
        (OFF_S4 + 0x1e0, OFF_VIS_MASKS, 0x2000),
        (OFF_S4 + 0x2e0, OFF_BUF2E0, 0x6000),
        (OFF_S4 + 0x300, OFF_PED_COMP, 0x1000),
        // s5 tables
        (OFF_S5 + 0x040, OFF_OBJ, 0x1000),
        (OFF_S5 + 0x060, OFF_DQ_PREV, 0x4000),
        (OFF_S5 + 0x080, OFF_DQ_CURR, 0x4000),
        (OFF_S5 + 0x0e0, OFF_OUT_POS, out_pos_bytes),
        (OFF_S5 + 0x100, OFF_ORIGIN, 0x0100),
    ] {
        arena.write_u32s(table, &raw_vsharp(va(off), bytes));
    }

    // Descriptor heap s10
    for (slot, vsharp) in [
        (1, uav0.vsharp(va(OFF_OUT_UAV0), uav0_elems)),
        (2, UavFormat::R32Uint.vsharp(va(OFF_OUT_UAV1), 4096)),
        (3, UavFormat::R8G8B8A8Unorm.vsharp(va(OFF_OUT_UAV2), 4096)),
        (4, raw_vsharp(va(OFF_VBUF0), 0x8000)),
        (5, raw_vsharp(va(OFF_VBUF1), 0x10000)),
        (6, raw_vsharp(va(OFF_MORPH), 0x4000)),
        (7, raw_vsharp(va(OFF_DELTA_UNCOMP), 0x4000)),
        (8, RemapFormat::R32Uint.vsharp(va(OFF_REMAP_R32), 4096)),
        (9, RemapFormat::R16Uint.vsharp(va(OFF_REMAP_R16), 4096)),
        (10, RemapFormat::R8Uint.vsharp(va(OFF_REMAP_R8), 4096)),
        (11, raw_vsharp(va(OFF_DELTA_COMP), 0x4000)),
    ] {
        write_heap_slot(arena, slot, vsharp);
    }
}

fn write_ped_visibility(arena: &Arena) {
    // Ped visibility slot setup for pedIdx=2 (compWord = 1 << 16, pedVisSlot = 1, slotA=2, slotB=3).
    arena.write_u32(OFF_PED_COMP + 2 * 48 + 28, 1 << 16);
    arena.write_u32(OFF_BUF000 + 1 * 0x1a0 + 160, 1);
    // For maskIdA=17 -> mAm1=16, wi=0, bit 17 -> bit (17+31)&31 = 16 in visMaskA[0]
    // Each ped visibility block is 0x140 dwords = 0x500 bytes ((pedVisSlot * 0x140 + idx4) << 2).
    // Let's set bits for id=17 (hitA) in maskA and id=25 (hitB) in maskB.
    arena.write_u32(
        OFF_VIS_MASKS + 1 * 0x500 + (2 << 5),
        1u32 << ((17 + 31) & 31),
    );
    arena.write_u32(
        OFF_VIS_MASKS + 1 * 0x500 + ((3 << 5) + 0x280),
        1u32 << ((25 + 31) & 31),
    );
}

fn populate_comprehensive_scene(arena: &Arena) -> Scene {
    setup_base_tables(arena, 0x0020_0000, UavFormat::R32Uint, 65536);

    // Populate bone matrices 0..63 with non-trivial rotated+translated affine matrices.
    for b in 0..64u32 {
        let a = (b as f32) * 0.17 + 0.1;
        let (s, c) = a.sin_cos();
        let sc = 1.0 + 0.01 * (b as f32);
        write_mat3x4(
            arena,
            OFF_BONES + b * 48,
            [
                [c * sc, -s * 0.9, 0.05, 0.25 * (b as f32)],
                [s * 0.9, c * sc, -0.07, -0.15 * (b as f32)],
                [-0.04, 0.08, sc, 0.05 * (b as f32)],
            ],
        );
    }

    // Object matrices (current + previous world transforms) at OFF_OBJ (128 bytes per obj).
    for obj in 0..4u32 {
        let base = OFF_OBJ + obj * 128;
        let dx = (obj as f32) * 0.5 + 1.25;
        write_mat3x4(
            arena,
            base,
            [
                [1.0, 0.02, -0.01, dx],
                [-0.02, 1.0, 0.03, -0.4],
                [0.01, -0.03, 1.0, 2.0],
            ],
        );
        arena.write_f32s(base + 48, &[0.0, 0.0, 0.0, 1.0]);
        write_mat3x4(
            arena,
            base + 64,
            [
                [0.99, 0.01, 0.0, dx - 0.15],
                [-0.01, 0.99, 0.02, -0.25],
                [0.0, -0.02, 0.99, 1.85],
            ],
        );
        arena.write_f32s(base + 112, &[0.0, 0.0, 0.0, 1.0]);
    }

    // World origin for Stage 10.
    arena.write_f32s(OFF_ORIGIN, &[1.0, -2.0, 0.5, 0.0]);

    write_ped_visibility(arena);

    // Dual-quat tables (OFF_DQ_CURR, OFF_DQ_PREV). Keep unit-length quaternions + opposite hemisphere case.
    for q in 0..32u32 {
        let sign = if q % 3 == 1 { -1.0f32 } else { 1.0f32 };
        let th = 0.25 * (q as f32 + 1.0);
        let (s, c) = th.sin_cos();
        write_dq(
            arena,
            OFF_DQ_CURR + q * 16,
            [0.0, s * sign * 0.6, s * sign * 0.8, c * sign],
            [0.05 * sign, -0.02 * sign, 0.03 * sign, 0.01 * sign],
        );
        write_dq(
            arena,
            OFF_DQ_PREV + q * 16,
            [s * sign * 0.5, 0.0, s * sign * 0.866, c * sign],
            [-0.03 * sign, 0.04 * sign, 0.01 * sign, -0.02 * sign],
        );
    }
    // DQ mask table rows at OFF_DQ_CURR + (100 << 4).
    for r in 0..32u32 {
        arena.write_u32s(OFF_DQ_CURR + ((100 + r) << 4), &[0xc080_4020; 4]);
    }

    // Typed remap tables: R32 (OFF_REMAP_R32), R16 (OFF_REMAP_R16), R8 (OFF_REMAP_R8).
    RemapFormat::R32Uint.write_table(arena, OFF_REMAP_R32, 128, 32);
    RemapFormat::R16Uint.write_table(arena, OFF_REMAP_R16, 128, 32);
    RemapFormat::R8Uint.write_table(arena, OFF_REMAP_R8, 128, 32);

    // Aux metadata buffer OFF_BUF2E0:
    // 1) morphInfoOff0 (offset 0x0000): morphWord3 != 0
    arena.write_u32s(OFF_BUF2E0, &[0x0000_0000, 0x0000_0400, 0, 1]);
    // 2) morphInfoOff1 (offset 0x0040): morphWord3 == 0 (disables morph0, triggers deltaMorph even without badIdx)
    arena.write_u32s(OFF_BUF2E0 + 0x0040, &[0x0000_0000, 0x0000_0400, 0, 0]);
    // Morph buffer OFF_MORPH: mBias vec4 (0..16), mScale vec3 (16..28), rawMP[] @28, rawMN[] @1024
    arena.write_f32s(OFF_MORPH, &[-1.0, -0.5, -2.0, 0.0, 2.0, 3.0, 4.0]);
    for mi in 0..32u32 {
        let mp = pack_pos64(
            mi * 7000 + 12345,
            mi * 5000 + 54321,
            mi * 4000 + 11111,
            mi % 3,
        );
        arena.write_u32s(OFF_MORPH + 28 + mi * 8, &mp);
        let mn = pack_snorm_10_10_10_2(0.3, -0.7, 0.64, 3);
        arena.write_u32(OFF_MORPH + 0x400 + mi * 4, mn);
    }

    // Uncompressed delta morph buffer OFF_DELTA_UNCOMP (dHdrU.x = 0)
    arena.write_u32s(OFF_DELTA_UNCOMP, &[0, 0, 0, 0]);
    for di in 0..32u32 {
        arena.write_f32s(
            OFF_DELTA_UNCOMP + 32 + di * 12,
            &[0.125 * (di as f32 + 1.0), -0.0625, 0.25],
        );
    }
    // Compressed delta morph buffer OFF_DELTA_COMP (dHdrU.x = 1)
    arena.write_u32s(
        OFF_DELTA_COMP,
        &[
            1,
            (-0.5f32).to_bits(),
            0.25f32.to_bits(),
            (-0.75f32).to_bits(),
        ],
    );
    arena.write_f32s(OFF_DELTA_COMP + 16, &[1.5, 2.5, 3.5]);
    for di in 0..32u32 {
        let dp = pack_pos64(
            10000 + di * 2000,
            20000 + di * 1500,
            30000 + di * 1000,
            di % 3,
        );
        arena.write_u32s(OFF_DELTA_COMP + 32 + di * 8, &dp);
    }

    // Sparse bone remap bitmasks at OFF_BUF2E0 + 0x0200 (covering bone indices 0..63)
    for w in 0..16u32 {
        let bits = 0b1010_0101_1101_0011u32;
        let pop_before = w * 9;
        arena.write_u32(OFF_BUF2E0 + 0x0200 + w * 4, (pop_before << 16) | bits);
    }

    // DQ metadata 0 (dqMeta4.x == 0 table mask + bulge enabled) at OFF_BUF2E0 + 0x0400
    arena.write_u32s(OFF_BUF2E0 + 0x0400, &[4, 8, 12, 16]); // dqMeta0: dqSlots
    arena.write_f32s(OFF_BUF2E0 + 0x0410, &[200.0, 220.0, 240.0, 255.0]); // dqMeta1 (scaled by 1/255)
    arena.write_u32s(OFF_BUF2E0 + 0x0420, &[96, 92, 88, 84]); // dqMeta2 (baseRow + dqSlot == 100)
    arena.write_u32s(OFF_BUF2E0 + 0x0440, &[0, 1, 0.35f32.to_bits()]); // dqMeta4: x=0 (table), y=1 (bulge), z=scale

    // DQ metadata 1 (dqMeta4.x != 0 factor mask, bulge=0) at OFF_BUF2E0 + 0x0480
    arena.write_u32s(OFF_BUF2E0 + 0x0480, &[2, 6, 10, 14]);
    arena.write_f32s(OFF_BUF2E0 + 0x0490, &[0.85, 0.75, 0.65, 0.55]);
    arena.write_u32s(OFF_BUF2E0 + 0x04c0, &[1, 0, 0.25f32.to_bits()]);

    // Extra 3x4 transform at OFF_BUF2E0 + 0x0600
    write_mat3x4(
        arena,
        OFF_BUF2E0 + 0x0600,
        [
            [1.05, -0.04, 0.02, 0.5],
            [0.04, 0.98, -0.03, -0.2],
            [-0.02, 0.03, 1.02, 0.1],
        ],
    );

    // Stage 10 deform zones at OFF_BUF2E0 + 0x0800 (dz1.y - dz1.x > 0, active) and +0x0900 (thickness <= 0)
    let write_dz = |off: u32, dz1_x: f32, dz1_y: f32, limit_dist: f32| {
        arena.write_f32s(off, &[1.8, 0.25, -0.15, 0.45]); // dz0
        arena.write_f32s(off + 16, &[dz1_x, dz1_y, 3.0, 2.2]); // dz1
        arena.write_f32s(off + 32, &[0.1, 0.4, 0.6, 0.25]); // dz2
        arena.write_f32s(off + 48, &[0.3, -0.5, 0.2, 1.1]); // dz3
        arena.write_f32s(off + 64, &[-0.2, 0.4, -0.3, 0.8]); // dz4
        arena.write_f32(off + 80, limit_dist);
    };
    write_dz(OFF_BUF2E0 + 0x0800, 0.2, 2.5, 0.01); // active deformation zone
    write_dz(OFF_BUF2E0 + 0x0900, 2.5, 0.2, 0.5); // thickness <= 0 -> zeros basePos

    // -------------------------------------------------------------------------
    // Populate SoA vertex streams in VBUF0 (Batches 0..1) and VBUF1 (Batches 2..7)
    // -------------------------------------------------------------------------
    // Reserve OFF_VBUF0 + 0x60..0x80 exclusively for quantized-position bias + scale!
    arena.write_f32s(OFF_VBUF0 + 0x0060, &[-2.0, -2.0, -2.0, 0.0, 4.0, 4.0, 4.0]);

    // Batch 0 (13 verts, OFF_VBUF0 + 0x0100..): unskinned float3 (stride 12) + packed frame A/B (stride 4)
    for i in 0..13u32 {
        let x = 0.25 * (i as f32) - 1.5;
        let y = 0.1 * ((i * 3) as f32) - 0.5;
        let z = -0.3 + 0.05 * (i as f32);
        arena.write_f32s(OFF_VBUF0 + 0x0100 + i * 12, &[x, y, z]);
        let frame = if i % 2 == 0 {
            pack_frame_format_a(0.6, -0.8, 0.0, (i * 73 + 17) & 0x3ff, 1)
        } else {
            pack_frame_format_b(-0.3, 0.7, 0.64, 5, (i / 2) % 2)
        };
        arena.write_u32(OFF_VBUF0 + 0x0200 + i * 4, frame);
    }

    // Batch 1 (19 verts, OFF_VBUF0 + 0x0300..): shares wave 0 with Batch 0!
    // Quantized pos (stride 8) + 10-10-10-2 N/T (stride 4) + 4-bone u8 (stride 4) + bw0 (stride 4)
    for i in 0..19u32 {
        let pos = pack_pos64(12000 + i * 9000, 24000 + i * 7000, 36000 + i * 5000, i % 3);
        let n10 = pack_snorm_10_10_10_2(0.0, 0.6, 0.8, 1);
        let t10 = pack_snorm_10_10_10_2(1.0, 0.0, 0.0, if i % 2 == 0 { 1 } else { 0 });
        let bi_u8 = (i % 8) | (((i + 1) % 8) << 8) | (((i + 2) % 8) << 16) | (((i + 3) % 8) << 24);
        let bw_u8 = 0x1020_408fu32;
        arena.write_u32s(OFF_VBUF0 + 0x0300 + i * 8, &pos);
        arena.write_u32(OFF_VBUF0 + 0x0400 + i * 4, n10);
        arena.write_u32(OFF_VBUF0 + 0x0480 + i * 4, t10);
        arena.write_u32(OFF_VBUF0 + 0x0500 + i * 4, bi_u8);
        arena.write_u32(OFF_VBUF0 + 0x0580 + i * 4, bw_u8);
    }

    // Batch 2 (32 verts, OFF_VBUF1 + 0x0000..): culling + R32 remap + 8-bone u16 (stride 8) + prev + vel
    for i in 0..32u32 {
        arena.write_f32s(
            OFF_VBUF1 + i * 12,
            &[0.4 + 0.05 * i as f32, -0.3 + 0.02 * i as f32, 0.9],
        );
        arena.write_u32(
            OFF_VBUF1 + 0x0200 + i * 4,
            pack_frame_format_a(
                0.0,
                1.0,
                0.0,
                (i * 41 + 9) & 0x3ff,
                if i % 2 == 0 { 1 } else { 0 },
            ),
        );
        let bi0_lo = (i % 16) | (((i + 2) % 16) << 16);
        let bi0_hi = ((i + 4) % 16) | (((i + 6) % 16) << 16);
        let bi1_lo = ((i + 8) % 16) | (((i + 10) % 16) << 16);
        let bi1_hi = ((i + 12) % 16) | (((i + 14) % 16) << 16);
        arena.write_u32s(OFF_VBUF1 + 0x0300 + i * 8, &[bi0_lo, bi0_hi]);
        arena.write_u32(OFF_VBUF1 + 0x0400 + i * 4, 0x2020_4080);
        arena.write_u32s(OFF_VBUF1 + 0x0500 + i * 8, &[bi1_lo, bi1_hi]);
        arena.write_u32(OFF_VBUF1 + 0x0600 + i * 4, 0x1010_2020);
        let vis_a = if i == 5 { 17u32 } else { 1u32 };
        let vis_b = if i == 11 { 25u32 } else { 2u32 };
        arena.write_u32(OFF_VBUF1 + 0x0700 + i * 4, vis_a | (vis_b << 8));
    }

    // Batch 3 (32 verts, OFF_VBUF1 + 0x1000..): u32 bi0 (stride 16) covering morph0 (0..9), delta uncomp (10..19), m54 (20..31)
    for i in 0..32u32 {
        arena.write_f32s(OFF_VBUF1 + 0x1000 + i * 12, &[0.1 * i as f32, 0.5, -0.25]);
        arena.write_u32(
            OFF_VBUF1 + 0x1200 + i * 4,
            pack_frame_format_b(0.5, 0.5, 0.707, 3, i % 2),
        );
        let (bi0_0, bi0_1, bi0_2, bi0_3) = if i < 10 {
            (
                0x0001_0001,
                ((i + 1) << 16) | 0x0002,
                0x0001_0003,
                0xb600_0004,
            )
        } else if i < 20 {
            (
                0x0002_0001,
                0x0000_ffff,
                ((i - 10 + 1) << 16) | 0x0003,
                0xb600_0004,
            )
        } else {
            let half_dx = u32::from(f32_to_f16(0.25)) << 12;
            let half_dy = u32::from(f32_to_f16(-0.125)) << 12;
            let half_dz = u32::from(f32_to_f16(0.5)) << 12;
            let m54_idx = i - 20;
            (
                half_dx | 0x0001,
                half_dy | 0x0002,
                half_dz | ((m54_idx >> 12) << 28) | 0x0003,
                0x5400_0004 | ((m54_idx & 0xfff) << 12),
            )
        };
        arena.write_u32s(OFF_VBUF1 + 0x1300 + i * 16, &[bi0_0, bi0_1, bi0_2, bi0_3]);
        arena.write_u32(OFF_VBUF1 + 0x1500 + i * 4, 0x1020_4090);
    }

    // Batch 4 (32 verts, OFF_VBUF1 + 0x2000..): compressed deltaMorph (morphWord3 == 0) + R16_UINT remap
    for i in 0..32u32 {
        arena.write_f32s(OFF_VBUF1 + 0x2000 + i * 12, &[0.3, -0.4, 0.2]);
        arena.write_u32(
            OFF_VBUF1 + 0x2200 + i * 4,
            pack_frame_format_a(-0.5, 0.5, 0.707, (i * 59 + 3) & 0x3ff, 1),
        );
        arena.write_u32s(
            OFF_VBUF1 + 0x2300 + i * 16,
            &[
                0x0001_0001,
                0x0002_0002,
                ((i + 1) << 16) | 0x0003,
                0xb600_0004,
            ],
        );
        arena.write_u32(OFF_VBUF1 + 0x2500 + i * 4, 0x0000_00ff);
        arena.write_u32(OFF_VBUF1 + 0x2600 + i * 4, 0);
    }

    // Batch 5 (32 verts, OFF_VBUF1 + 0x3000..): sparse remap + Stage 12 DQ + bulge + prev DQ
    for i in 0..32u32 {
        arena.write_f32s(
            OFF_VBUF1 + 0x3000 + i * 12,
            &[0.5 + 0.02 * i as f32, 0.7, -0.3],
        );
        arena.write_u32(
            OFF_VBUF1 + 0x3200 + i * 4,
            pack_frame_format_b(0.0, 0.8, 0.6, 2, i % 2),
        );
        let slot_sel_p1 = (i % 4) + 1;
        let b0 = ((1 + (i % 6)) << 20) | (0x80 << 12) | ((i * 2) % 32);
        let b1 = ((2 + (i % 6)) << 20) | (0x50 << 12) | ((i * 2 + 1) % 32);
        let b2 = ((3 + (i % 6)) << 20) | (0x2f << 12) | ((i * 2 + 2) % 32);
        let b3 = 0xb200_0000 | (slot_sel_p1 << 20) | (0x40 << 12) | ((i * 2 + 3) % 32);
        arena.write_u32s(OFF_VBUF1 + 0x3300 + i * 16, &[b0, b1, b2, b3]);
        arena.write_u32(OFF_VBUF1 + 0x3500 + i * 4, 0x2030_406f);
    }

    // Batch 6 (32 verts, OFF_VBUF1 + 0x4000..): Stage 10 deform zone (varying pos [-2..2] across planeA) + Stage 13 extra transform
    for i in 0..32u32 {
        let t = (i as f32) / 31.0 * 4.0 - 2.0;
        arena.write_f32s(
            OFF_VBUF1 + 0x4000 + i * 12,
            &[t, 0.9 - 0.5 * t, -0.4 + 0.3 * t],
        );
        arena.write_u32(
            OFF_VBUF1 + 0x4200 + i * 4,
            pack_frame_format_a(0.8, 0.6, 0.0, (i * 31 + 11) & 0x3ff, 0),
        );
        let slot_sel_p1 = (i % 4) + 1;
        arena.write_u32s(
            OFF_VBUF1 + 0x4300 + i * 16,
            &[
                (1 << 20) | (0x60 << 12) | 0,
                (2 << 20) | (0x40 << 12) | 1,
                (3 << 20) | (0x20 << 12) | 2,
                0xb200_0003 | (slot_sel_p1 << 20) | ((i * 3) << 12),
            ],
        );
        arena.write_u32(OFF_VBUF1 + 0x4500 + i * 4, 0x0000_00ff);
    }

    // Batch 7 (15 verts, OFF_VBUF1 + 0x5000..): 4-bone u8 (stride 4) + R8_UINT remap + trailing lanes
    for i in 0..15u32 {
        arena.write_f32s(OFF_VBUF1 + 0x5000 + i * 12, &[0.15 * i as f32, -0.6, 0.8]);
        arena.write_u32(
            OFF_VBUF1 + 0x5200 + i * 4,
            pack_frame_format_b(-0.6, 0.0, 0.8, 7, i % 2),
        );
        let bi_u8 = (i % 8) | (((i + 1) % 8) << 8) | (((i + 2) % 8) << 16) | (((i + 3) % 8) << 24);
        arena.write_u32(OFF_VBUF1 + 0x5300 + i * 4, bi_u8);
        arena.write_u32(OFF_VBUF1 + 0x5400 + i * 4, 0x1030_506fu32);
        arena.write_u32(OFF_VBUF1 + 0x5500 + i * 4, 0);
    }

    write_batches(
        arena,
        &[
            // Batch 0: 13 verts unskinned float3 + packed frame A/B, outStride=2 -> uavHeapIdx=1
            BatchSpec {
                pos_off: 0x0100,
                norm_off: 0x0200,
                vtx_count: 13,
                v4_heap_idx: 4,
                ..Default::default()
            },
            // Batch 1: 19 verts (shares wave 0 with Batch 0!), quantized pos + 10-10-10-2 N/T + 4-bone u8 -> uavHeapIdx=2
            BatchSpec {
                pos_off: 0x0300,
                pos_stride: 8,
                norm_off: 0x0400,
                tan_off: 0x0480,
                tan_stride: 4,
                bi0_off: 0x0500,
                bi0_stride: 4,
                bw0_off: 0x0580,
                uav_heap_idx: 2,
                out_stride: 1,
                start_vtx: 13,
                vtx_count: 19,
                v4_heap_idx: 4,
                out_base_vtx: 100,
                ..Default::default()
            },
            // Batch 2: 32 verts, culling + R32_UINT remap + 8-bone u16 + prev + velocity -> uavHeapIdx=1
            // remapHeapIdx = 8 (R32_UINT)
            BatchSpec {
                norm_off: 0x0200,
                bi0_off: 0x0300,
                bi0_stride: 8,
                bw0_off: 0x0400,
                bi1_off: 0x0500,
                bi1_stride: 8,
                bw1_off: 0x0600,
                bw1_stride: 4,
                start_vtx: 32,
                vtx_count: 32,
                out_base_vtx: 200,
                obj_idx: 1.0,
                prev_bone_base: 4.0,
                ..Default::default()
            }
            .remapped(2.0, [2.0, 3.0], 0x0700, 64.0, 8.0),
            // Batch 3: 32 verts morph0 + deltaMorph uncomp + m54 -> uavHeapIdx=2
            BatchSpec {
                pos_off: 0x1000,
                norm_off: 0x1200,
                bi0_off: 0x1300,
                bi0_stride: 16,
                bw0_off: 0x1500,
                uav_heap_idx: 2,
                out_stride: 1,
                start_vtx: 64,
                vtx_count: 32,
                out_base_vtx: 300,
                morph_enable: 1.0,
                morph_heap_idx: 6.0,
                delta_heap_idx: 7.0,
                ..Default::default()
            },
            // Batch 4: 32 verts compressed deltaMorph (morphWord3==0) + R16_UINT remap (slot 9) -> uavHeapIdx=1
            // w100 = 4.0 triggers Stage 3 remap setup without culling
            BatchSpec {
                pos_off: 0x2000,
                norm_off: 0x2200,
                bi0_off: 0x2300,
                bi0_stride: 16,
                bw0_off: 0x2500,
                start_vtx: 96,
                vtx_count: 32,
                out_base_vtx: 400,
                morph_heap_idx: 6.0,
                morph_info_off: 0x0040 as f32,
                delta_heap_idx: 11.0,
                obj_idx: 2.0,
                ..Default::default()
            }
            .remapped(2.0, [20.0, 20.0], 0x2600, 16.0, 9.0),
            // Batch 5: 32 verts sparse remap (boneRemapOff = 0x200) + DQ table mask + bulge + prevDQ -> uavHeapIdx=1
            BatchSpec {
                pos_off: 0x3000,
                norm_off: 0x3200,
                bi0_off: 0x3300,
                bi0_stride: 16,
                bw0_off: 0x3500,
                start_vtx: 128,
                vtx_count: 32,
                out_base_vtx: 500,
                w96: (0x0200u32 as f32).to_bits(),
                dq_enable: 1.0,
                dq_off: 0x0400 as f32,
                obj_idx: 3.0,
                ..Default::default()
            },
            // Batch 6: 32 verts Stage 10 deform (with s8=2, s9=0x0800) + Stage 13 extra transform (when s9=-1) + DQ vertex mask
            BatchSpec {
                pos_off: 0x4000,
                norm_off: 0x4200,
                bi0_off: 0x4300,
                bi0_stride: 16,
                bw0_off: 0x4500,
                uav_heap_idx: 3, // R8G8B8A8_UNORM UAV
                out_stride: 1,
                start_vtx: 160,
                vtx_count: 32,
                out_base_vtx: 600,
                w124: 0x0600, // extraOff for Stage 10 / 13
                dq_enable: 1.0,
                dq_off: 0x0480 as f32,
                ..Default::default()
            },
            // Batch 7: 15 trailing verts with R8_UINT remap (slot 10) for Stage 14 + non-32-aligned dispatch!
            BatchSpec {
                pos_off: 0x5000,
                norm_off: 0x5200,
                bi0_off: 0x5300,
                bi0_stride: 4,
                bw0_off: 0x5400,
                start_vtx: 192,
                vtx_count: 15,
                out_base_vtx: 700,
                ..Default::default()
            }
            .remapped(2.0, [20.0, 20.0], 0x5500, 32.0, 10.0),
        ],
    );

    Scene {
        ranges: &[
            (OFF_OUT_POS, 0x4000),
            (OFF_OUT_UAV0, 0x4000),
            (OFF_OUT_UAV1, 0x2000),
            (OFF_OUT_UAV2, 0x2000),
        ],
        cases: vec![
            (
                "batchCount=0 early return",
                s09_push(arena, 0, 0, 0, 0xffff_ffff),
                1,
            ),
            (
                "firstBatch=2 batchCount=1 s8=2 (single-batch culling)",
                s09_push(arena, 2, 1, 2, 0x0800),
                2,
            ),
            (
                "all 8 batches s8=2 s9=deform_active (207 verts -> 7 waves)",
                s09_push(arena, 0, 8, 2, 0x0800),
                207u32.div_ceil(32),
            ),
            (
                "firstBatch=6 batchCount=1 s8=2 s9=deform_zero_thickness",
                s09_push(arena, 6, 1, 2, 0x0900),
                6,
            ),
            (
                "firstBatch=6 batchCount=1 s8=2 s9=-1 (Stage 13 extra transform)",
                s09_push(arena, 6, 1, 2, 0xffff_ffff),
                6,
            ),
        ],
    }
}

fn diff_slice(
    label: &str,
    name: &str,
    range_off: u32,
    ref_bytes: &[u8],
    nat_bytes: &[u8],
) -> Option<String> {
    if ref_bytes == nat_bytes {
        return None;
    }
    let idx = ref_bytes
        .iter()
        .zip(nat_bytes.iter())
        .position(|(a, b)| a != b)
        .unwrap();
    let dw = (idx / 4) * 4;
    let r32 = word(ref_bytes, dw);
    let n32 = word(nat_bytes, dw);
    let lo_dw = (dw / 4).saturating_sub(1);
    let hi_dw = (dw / 4 + 3).min(ref_bytes.len() / 4);
    let fmt = |buf: &[u8]| -> String {
        (lo_dw..hi_dw)
            .map(|d| format!("{:#010x}", word(buf, d * 4)))
            .collect::<Vec<_>>()
            .join(" ")
    };
    Some(format!(
        "[{label}] {name}: mismatch at arena+{:#x} (byte +{idx}, dword {:#x}): ref={r32:#010x} ({}) nat={n32:#010x} ({}) | window[{lo_dw}..{hi_dw}] ref=[{}] nat=[{}]",
        range_off + idx as u32,
        range_off + dw as u32,
        f32::from_bits(r32),
        f32::from_bits(n32),
        fmt(ref_bytes),
        fmt(nat_bytes),
    ))
}

fn verify_cull_sentinels(
    label: &str,
    name: &str,
    out_pos: &[u8],
    out_uav0: &[u8],
) -> Result<(), String> {
    let sentinel = u32::from_le_bytes([SENTINEL_BYTE; 4]);
    for (lane, out_vtx) in [(5u32, 237usize), (11u32, 243usize)] {
        for c in 0..3usize {
            let v = word(out_pos, out_vtx * 12 + c * 4);
            if v != 0 {
                return Err(format!(
                    "[{label}] {name}: culled Batch 2 lane {lane} OUT_POS[{out_vtx}][{c}]={v:#010x} != 0"
                ));
            }
        }
        let uav_idx = out_vtx * 2;
        let w0 = word(out_uav0, uav_idx * 4);
        let w1 = word(out_uav0, (uav_idx + 1) * 4);
        if w0 != 0 || w1 != sentinel {
            return Err(format!(
                "[{label}] {name}: culled Batch 2 lane {lane} OUT_UAV0[{uav_idx}..+2]=[{w0:#010x}, {w1:#010x}], expected [0x00000000, {sentinel:#010x}]"
            ));
        }
    }
    Ok(())
}

fn registry_variant_words(modules: &Modules) -> Vec<u32> {
    let custom = modules
        .candidate
        .as_ref()
        .map(|path| std::fs::read(path).expect("read diagnostic module"));
    let bytes: &[u8] = custom.as_deref().unwrap_or(include_bytes!(concat!(
        env!("OUT_DIR"),
        "/ped_skinning_gfx11.identity.ftz.spv"
    )));
    if let Some(path) = &modules.expected {
        assert_eq!(
            bytes,
            std::fs::read(path).expect("read production candidate module")
        );
    }
    println!("Candidate SHA-256: {}", spv::sha256(bytes));
    spv::words(bytes)
}

fn production_stock_words(
    code: &[u8],
    opts: &ShaderOptions,
    modules: &Modules,
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let compiled = translate_gfx10_to_spirv(code, opts)?;
    let path = modules
        .stock
        .as_ref()
        .ok_or("--stock-module must name the control's production export")?;
    let export = std::fs::read(path)?;
    if export != spv::bytes(&compiled.words) {
        return Err(
            "replay stock differs from the production export; do not time this pair".into(),
        );
    }
    println!("Production stock SHA-256: {}", spv::sha256(&export));
    Ok(compiled.words)
}

fn populate_subnormal_ftz_scene(arena: &Arena) -> Scene {
    setup_base_tables(arena, 0x0020_0000, UavFormat::R32Uint, 65536);

    // Object 0: identity cw, pw translated by (+FLT_MIN + 1 ULP, +FLT_MIN, +1e-40)
    // so Stage 15 velocity hits subnormal fSub cancellation and subnormal input flush.
    write_mat3x4(arena, OFF_OBJ, IDENTITY_3X4);
    write_mat3x4(
        arena,
        OFF_OBJ + 64,
        [
            [1.0, 0.0, 0.0, f32::from_bits(0x0080_0001)],
            [0.0, 1.0, 0.0, f32::from_bits(0x0080_0000)],
            [0.0, 0.0, 1.0, f32::from_bits(0x0000_0047)],
        ],
    );

    // World origin for Stage 10 deform zone on Batch 1.
    arena.write_f32s(OFF_ORIGIN, &[0.0, 0.0, 0.0, 0.0]);

    let write_bone_bits = |idx: u32, rows: [[u32; 4]; 3]| {
        arena.write_u32s(OFF_BONES + idx * 48, rows.as_flattened());
    };
    const Z: u32 = 0x0000_0000;
    const NZ: u32 = 0x8000_0000;
    const ONE: u32 = 0x3f80_0000;
    const FLT_MIN: u32 = 0x0080_0000;
    const NEG_FLT_MIN: u32 = 0x8080_0000;

    // Bone 0 (v0): huge scales multiplying subnormal basePos -> +0.0 after input flush.
    write_bone_bits(
        0,
        [
            [1.0e30f32.to_bits(), Z, Z, Z],
            [Z, 1.0e30f32.to_bits(), Z, Z],
            [Z, Z, 2.0f32.powi(40).to_bits(), Z],
        ],
    );
    // Bone 1 (v1): settleProd boundary with bw0 = 1 (w0 = 1/255 = 0x3b80_8081).
    // 0x047e_ffff * (1/255) < FLT_MIN (rounds up in f32 to FLT_MIN -> must settle to 0).
    // 0x047f_0000 * (1/255) > FLT_MIN (stays FLT_MIN -> * 2^120 = 2^-6 = 0x3c80_0000).
    // 0x0400_0000 * (1/255) is subnormal -> must flush to 0.
    write_bone_bits(
        1,
        [
            [0x047e_ffff, Z, Z, Z],
            [Z, 0x047f_0000, Z, Z],
            [Z, Z, 0x0400_0000, Z],
        ],
    );
    // Bone 2 (v2): fFma subnormal outputs (+2^-128 -> +0.0, -2^-128 -> -0.0).
    write_bone_bits(
        2,
        [
            [0x1f80_0000, Z, Z, Z],
            [Z, 0x9f80_0000, Z, Z],
            [Z, Z, 0x1f80_0000, NZ],
        ],
    );
    // Bone 3 (v3): settleFusedMin 3a (x -> +0.0), 3c (y: 53-bit RNE tie -> +FLT_MIN on software/interp), 3b (z -> -0.0).
    write_bone_bits(
        3,
        [
            [0x9780_0000, Z, Z, FLT_MIN],
            [Z, 0x9280_0000, Z, FLT_MIN],
            [Z, Z, 0x1780_0000, NEG_FLT_MIN],
        ],
    );
    // Bone 4 (v4): settleFusedMin 3d (1 ULP past tie -> +0.0), 3e (c=0 rounding to FLT_MIN -> +0.0), 3f (2^-125 cancel -> +0.0).
    write_bone_bits(
        4,
        [
            [0x9280_0001, Z, Z, FLT_MIN],
            [Z, 0x1fff_ffff, Z, Z],
            [Z, Z, 0x1fff_ffff, 0x0100_0000],
        ],
    );
    // Bone 5 (v5): denormals.rs settleFusedMin boundary rows.
    write_bone_bits(
        5,
        [
            [0x1280_0001, Z, Z, FLT_MIN],
            [Z, 0x00ff_ffff, Z, 0x8080_0001],
            [Z, Z, 0x1280_0001, NEG_FLT_MIN],
        ],
    );
    // Bone 6 (v6): Stage 15 velocity cancellation (+FLT_MIN vs +FLT_MIN + 1 ULP, +0.0 vs +1e-40).
    write_bone_bits(
        6,
        [
            [ONE, Z, Z, FLT_MIN],
            [Z, ONE, Z, 0x0080_0001],
            [Z, Z, ONE, Z],
        ],
    );
    // Bone 7 (Batch 1 vertices): identity.
    write_bone_bits(7, [[ONE, Z, Z, Z], [Z, ONE, Z, Z], [Z, Z, ONE, Z]]);

    // Stage 10 deform zone at OFF_BUF2E0 + 0x0a00 with subnormal dz0.x = 2^-127 and dz1.w = 2^-127 (exercises rcpF32(subnormal)).
    arena.write_u32s(
        OFF_BUF2E0 + 0x0a00,
        &[
            0x0040_0000,
            0.25f32.to_bits(),
            (-0.15f32).to_bits(),
            0.45f32.to_bits(),
        ],
    );
    arena.write_u32s(
        OFF_BUF2E0 + 0x0a10,
        &[
            0.2f32.to_bits(),
            2.5f32.to_bits(),
            3.0f32.to_bits(),
            0x0040_0000,
        ],
    );
    arena.write_f32s(OFF_BUF2E0 + 0x0a20, &[0.1, 0.4, 0.6, 0.25]);
    arena.write_f32s(OFF_BUF2E0 + 0x0a30, &[0.3, -0.5, 0.2, 1.1]);
    arena.write_f32s(OFF_BUF2E0 + 0x0a40, &[-0.2, 0.4, -0.3, 0.8]);
    arena.write_f32(OFF_BUF2E0 + 0x0a50, 0.01);

    // Stage 13 extra transform at OFF_BUF2E0 + 0x0b00 with raw subnormal weights/addends loaded from memory.
    arena.write_u32s(
        OFF_BUF2E0 + 0x0b00,
        &[0x0000_0047, 0x8000_0047, 2.0f32.powi(40).to_bits()],
    );
    arena.write_u32s(
        OFF_BUF2E0 + 0x0b10,
        &[1.0e30f32.to_bits(), 2.0f32.powi(40).to_bits(), 0x8000_0047],
    );
    arena.write_u32s(
        OFF_BUF2E0 + 0x0b20,
        &[0x0040_0000, 1.0e30f32.to_bits(), 1.0e30f32.to_bits()],
    );
    arena.write_u32s(
        OFF_BUF2E0 + 0x0b30,
        &[0x0000_0047, 0x8000_0047, 0x0040_0000],
    );

    // Identity 3x4 extra transform at OFF_BUF2E0 + 0x0c00 for Batch 1 Stage 10 deform.
    arena.write_f32s(OFF_BUF2E0 + 0x0c00, &[1.0, 0.0, 0.0]);
    arena.write_f32s(OFF_BUF2E0 + 0x0c10, &[0.0, 1.0, 0.0]);
    arena.write_f32s(OFF_BUF2E0 + 0x0c20, &[0.0, 0.0, 1.0]);
    arena.write_f32s(OFF_BUF2E0 + 0x0c30, &[0.0, 0.0, 0.0]);

    // Batch 0 vertices (7 verts in OFF_VBUF0 + 0x0100..): raw f32 positions, packed frame, u8 bi0, bw0.
    let v0_7_pos: [[u32; 3]; 7] = [
        [0x0000_0047, 0x8000_0047, 0x0040_0000], // v0: subnormal inputs to fFma
        [0x7b80_0000, 0x7b80_0000, 0x7b80_0000], // v1: 2^120 * settleProd boundary
        [0x1f80_0000, 0x1f80_0000, 0x9f80_0000], // v2: subnormal outputs -> +0.0 / -0.0
        [0x1780_0000, 0x1280_0000, 0x1780_0000], // v3: settleFusedMin 3a/3c/3b
        [0x1280_0000, 0x2000_0000, 0xa000_0001], // v4: settleFusedMin 3d/3e/3f
        [0x927f_ffff, 0x3f80_0001, 0x127f_ffff], // v5: settleFusedMin denormals.rs cases
        [Z, Z, Z],                               // v6: Stage 15 velocity cancellation
    ];
    for (i, pos) in v0_7_pos.iter().enumerate() {
        let idx = i as u32;
        arena.write_u32s(OFF_VBUF0 + 0x0100 + idx * 12, pos);
        arena.write_u32(
            OFF_VBUF0 + 0x0200 + idx * 4,
            pack_frame_format_a(0.0, 0.6, 0.8, (idx * 97 + 13) & 0x3ff, 1),
        );
        arena.write_u32(OFF_VBUF0 + 0x0300 + idx * 4, idx);
        let bw = if idx == 1 { 0x0000_0001 } else { 0x0000_00ff };
        arena.write_u32(OFF_VBUF0 + 0x0400 + idx * 4, bw);
    }

    // Batch 1 vertices (4 verts at OFF_VBUF1 + 0x0000..): exercises Stage 3/10/12 comparison gates on subnormals + rcpF32(subnormal).
    for i in 0..4u32 {
        arena.write_f32s(OFF_VBUF1 + i * 12, &[0.5 + 0.25 * (i as f32), -0.4, 0.8]);
        arena.write_u32(
            OFF_VBUF1 + 0x0100 + i * 4,
            pack_frame_format_a(0.6, 0.0, 0.8, (i * 123 + 7) & 0x3ff, 0),
        );
        // Tag 0xb200_0000 in bi0.w would enter DQ if batch104.x (+1e-40) wasn't flushed to 0!
        arena.write_u32s(OFF_VBUF1 + 0x0200 + i * 16, &[7, 7, 7, 0xb200_0007]);
        arena.write_u32(OFF_VBUF1 + 0x0400 + i * 4, 0x0000_00ff);
        arena.write_u32(OFF_VBUF1 + 0x0500 + i * 4, 0);
    }

    write_batches(
        arena,
        &[
            BatchSpec {
                pos_off: 0x0100,
                norm_off: 0x0200,
                bi0_off: 0x0300,
                bi0_stride: 4,
                bw0_off: 0x0400,
                vtx_count: 7,
                v4_heap_idx: 4,
                w124: 0x0b00,
                ..Default::default()
            },
            BatchSpec {
                norm_off: 0x0100,
                bi0_off: 0x0200,
                bi0_stride: 16,
                bw0_off: 0x0400,
                start_vtx: 7,
                vtx_count: 4,
                out_base_vtx: 20,
                // Stage 3 gate `fLe(0.0, -1e-40)` -> true, then `fNeq(0.0, +1e-40)` -> false (no cull).
                ped_vis_idx: f32::from_bits(0x8000_0047),
                w96: (0x0500u32 as f32).to_bits(),
                w100: 0x0000_0047,
                // Stage 12 gate `fLt(0.0, +1e-40)` -> false (skips DQ despite 0xb2000007 tag).
                dq_enable: f32::from_bits(0x0000_0047),
                w124: 0x0c00,
                ..Default::default()
            },
        ],
    );

    Scene {
        ranges: &[(OFF_OUT_POS, 0x0400), (OFF_OUT_UAV0, 0x0400)],
        cases: vec![
            (SUBNORMAL_BATCH0, s09_push(arena, 0, 1, 0, 0xffff_ffff), 1),
            (
                "subnormal FTZ Batch 0 Stage 13 (raw FMA/mul addends & factors)",
                s09_push(arena, 0, 1, 2, 0xffff_ffff),
                1,
            ),
            (
                "subnormal FTZ Batch 1 (Stage 3/12 cmp gates + Stage 10 rcp subnormal)",
                s09_push(arena, 1, 1, 2, 0x0a00),
                1,
            ),
        ],
    }
}

fn verify_subnormal_batch0_bits(label: &str, out_pos: &[u8], ftz: bool) -> Result<(), String> {
    let v1_x = if ftz { 0x3c80_0000 } else { 0x0000_0000 };
    let common: [(usize, [u32; 3], &str); 3] = [
        (
            0,
            [0x0000_0000, 0x0000_0000, 0x0000_0000],
            "subnormal basePos inputs",
        ),
        (1, [v1_x, 0x3c80_0000, 0x0000_0000], "settleProd boundary"),
        (
            2,
            [0x0000_0000, 0x8000_0000, 0x8000_0000],
            "subnormal FMA outputs",
        ),
    ];
    let sw_ftz: [(usize, [u32; 3], &str); 3] = [
        (
            3,
            [0x0000_0000, 0x0080_0000, 0x8000_0000],
            "settleFusedMin 3a/3c(tie)/3b",
        ),
        (
            4,
            [0x0000_0000, 0x0000_0000, 0x0000_0000],
            "settleFusedMin 3d/3e/3f",
        ),
        (
            5,
            [0x0000_0000, 0x0000_0000, 0x8000_0000],
            "settleFusedMin denormals.rs",
        ),
    ];
    let checks = common
        .iter()
        .chain((!ftz).then_some(sw_ftz.iter()).into_iter().flatten());
    for &(v, want, desc) in checks {
        let got: [u32; 3] = std::array::from_fn(|c| word(out_pos, v * 12 + c * 4));
        if got != want {
            return Err(format!(
                "[{label}] subnormal OUT_POS[{v}] ({desc}) = [{:#010x}, {:#010x}, {:#010x}], want [{:#010x}, {:#010x}, {:#010x}]",
                got[0], got[1], got[2], want[0], want[1], want[2],
            ));
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Pipes<'a> {
    arena: &'a Arena,
    reference: VkPipeline,
    candidate: VkPipeline,
}

impl Pipes<'_> {
    fn check(
        &self,
        label: &str,
        name: &str,
        push: &[u32; 64],
        groups: u32,
        ranges: &[(u32, usize)],
    ) -> Result<(), String> {
        let mut snaps = Vec::new();
        for (pipe, which) in [(self.reference, "ref"), (self.candidate, "nat")] {
            for &(off, len) in ranges {
                self.arena.fill_byte(off, len, SENTINEL_BYTE);
            }
            self.arena
                .runner()
                .dispatch_title(pipe, push, [groups, 1, 1])
                .map_err(|e| format!("[{label}] {which} dispatch {name}: {e}"))?;
            snaps.push(
                ranges
                    .iter()
                    .map(|&(off, len)| self.arena.read_bytes(off, len))
                    .collect::<Vec<_>>(),
            );
        }
        for ((&(off, _), ref_bytes), nat_bytes) in ranges.iter().zip(&snaps[0]).zip(&snaps[1]) {
            if let Some(msg) = diff_slice(label, name, off, ref_bytes, nat_bytes) {
                return Err(msg);
            }
        }
        Ok(())
    }
}

fn verify_suite(pipes: Pipes, label: &str, scene: &Scene, ftz: bool) -> Result<(), String> {
    let arena = pipes.arena;
    let range = |at: u32| *scene.ranges.iter().find(|r| r.0 == at).unwrap();
    for (name, push, groups) in &scene.cases {
        pipes.check(label, name, push, *groups, scene.ranges)?;
        if *name == SUBNORMAL_BATCH0 {
            let (off, len) = range(OFF_OUT_POS);
            arena.with_bytes(off, len, |pos| {
                verify_subnormal_batch0_bits(label, pos, ftz)
            })?;
        }
        if push[6] <= 2 && push[6] + push[7] > 2 {
            let (pos_off, pos_len) = range(OFF_OUT_POS);
            let (uav_off, uav_len) = range(OFF_OUT_UAV0);
            arena.with_bytes(pos_off, pos_len, |pos| {
                arena.with_bytes(uav_off, uav_len, |uav0| {
                    verify_cull_sentinels(label, name, pos, uav0)
                })
            })?;
        }
    }
    println!(
        "[PASS] {label}: {} dispatches, 0 mismatched bytes",
        scene.cases.len()
    );
    Ok(())
}

struct IsaStats {
    code_bytes: u32,
    vgprs: u32,
    sgprs: u32,
    spilled_vgprs: u32,
    spilled_sgprs: u32,
    scratch_per_wave: u32,
}

fn inspect_radv_isa(
    ctx: &'static VkContext,
    words: &[u32],
    set_layouts: &[VkDescriptorSetLayout],
) -> Option<IsaStats> {
    let create = ctx.dev.create_shaders_ext?;
    let destroy = ctx.dev.destroy_shader_ext?;
    let get_bin = ctx.dev.get_shader_binary_data_ext?;
    let rss = ctx.subgroup(VK_SHADER_STAGE_COMPUTE_BIT, 32);
    let push_range = VkPushConstantRange {
        stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
        offset: 0,
        size: 256,
    };
    let info = VkShaderCreateInfoEXT {
        sType: VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT,
        pNext: rss
            .as_ref()
            .map_or(std::ptr::null(), |r| (&raw const *r).cast()),
        flags: if rss.is_some() {
            VK_SHADER_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT
        } else {
            0
        },
        stage: VK_SHADER_STAGE_COMPUTE_BIT,
        nextStage: 0,
        codeType: VK_SHADER_CODE_TYPE_SPIRV_EXT,
        codeSize: words.len() * 4,
        pCode: words.as_ptr().cast(),
        pName: c"main".as_ptr().cast(),
        setLayoutCount: set_layouts.len() as u32,
        pSetLayouts: if set_layouts.is_empty() {
            std::ptr::null()
        } else {
            set_layouts.as_ptr()
        },
        pushConstantRangeCount: 1,
        pPushConstantRanges: &push_range,
        pSpecializationInfo: std::ptr::null(),
    };
    let mut shader = VK_NULL_HANDLE;
    let res = unsafe { create(ctx.device, 1, &info, std::ptr::null(), &mut shader) };
    if res != VK_SUCCESS || shader == VK_NULL_HANDLE {
        return None;
    }
    let mut size = 0usize;
    let r1 = unsafe { get_bin(ctx.device, shader, &mut size, std::ptr::null_mut()) };
    let mut blob = vec![0u8; size];
    let r2 = if r1 == VK_SUCCESS && size > 68 {
        unsafe { get_bin(ctx.device, shader, &mut size, blob.as_mut_ptr().cast()) }
    } else {
        r1
    };
    unsafe { destroy(ctx.device, shader, std::ptr::null()) };
    if r2 != VK_SUCCESS || size < 704 || word(&blob, 20) != 1 {
        return None;
    }
    let at = |o: usize| word(&blob, 60 + o);
    Some(IsaStats {
        sgprs: at(4),
        vgprs: at(8),
        spilled_sgprs: at(16),
        spilled_vgprs: at(20),
        scratch_per_wave: at(40),
        code_bytes: at(640),
    })
}

fn populate_skin_tables(arena: &Arena) {
    for b in 0..32u32 {
        let a = (b as f32) * 0.11 + 0.2;
        let (s, c) = a.sin_cos();
        write_mat3x4(
            arena,
            OFF_BONES + b * 48,
            [
                [c, -s, 0.03, 0.1 + 0.02 * (b as f32)],
                [s, c, -0.02, -0.2],
                [-0.03, 0.02, 1.0, 0.05],
            ],
        );
    }
    write_mat3x4(
        arena,
        OFF_OBJ,
        [
            [1.0, 0.01, 0.0, 1.0],
            [-0.01, 1.0, 0.02, -0.3],
            [0.0, -0.02, 1.0, 0.5],
        ],
    );
    write_mat3x4(
        arena,
        OFF_OBJ + 64,
        [
            [0.99, 0.02, 0.0, 0.85],
            [-0.02, 0.99, 0.01, -0.15],
            [0.0, -0.01, 0.99, 0.45],
        ],
    );
    for q in 0..16u32 {
        write_dq(
            arena,
            OFF_DQ_CURR + q * 16,
            [0.0, 0.2588, 0.0, 0.9659],
            [0.02, -0.01, 0.0, 0.0],
        );
        write_dq(
            arena,
            OFF_DQ_PREV + q * 16,
            [0.0, 0.1305, 0.0, 0.9914],
            [0.01, 0.0, 0.01, 0.0],
        );
    }
    arena.write_u32s(OFF_BUF2E0 + 0x0400, &[0, 4, 8, 12]);
    arena.write_f32s(OFF_BUF2E0 + 0x0410, &[0.75, 0.75, 0.75, 0.75]);
    arena.write_u32s(OFF_BUF2E0 + 0x0440, &[1, 1, 0.25f32.to_bits()]);
    write_ped_visibility(arena);
}

fn pack_mixed_frame(i: u32) -> u32 {
    let th = (i as f32) * 0.41;
    let nx = th.cos() * 0.8;
    let ny = th.sin() * 0.8;
    let nz = if i % 3 == 0 { -0.6 } else { 0.6 };
    let handed_neg = (i / 2) % 2;
    if i % 2 == 0 {
        pack_frame_format_a(nx, ny, nz, (i * 37 + 19) & 0x3ff, handed_neg)
    } else {
        pack_frame_format_b(nx, ny, nz, i % 16, handed_neg)
    }
}

fn populate_unremapped(arena: &Arena) {
    // Batch 0: 32 verts unremapped 4-bone + velocity -> OFF_VBUF1 + 0x0000
    for i in 0..32u32 {
        arena.write_f32s(
            OFF_VBUF1 + i * 12,
            &[
                0.25 + 0.03 * (i as f32),
                -0.4 + 0.02 * (i as f32),
                0.7 - 0.01 * (i as f32),
            ],
        );
        arena.write_u32(OFF_VBUF1 + 0x0200 + i * 4, pack_mixed_frame(i));
        let bi = (i % 8) | (((i + 1) % 8) << 8) | (((i + 2) % 8) << 16) | (((i + 3) % 8) << 24);
        arena.write_u32(OFF_VBUF1 + 0x0300 + i * 4, bi);
        let bw = if i == 3 { 0x0000_00ff } else { 0x2030_406f };
        arena.write_u32(OFF_VBUF1 + 0x0400 + i * 4, bw);
    }
    // Batch 1: 32 verts unskinned -> OFF_VBUF1 + 0x1000
    for i in 0..32u32 {
        arena.write_f32s(
            OFF_VBUF1 + 0x1000 + i * 12,
            &[-0.3 + 0.02 * (i as f32), 0.5, 0.2 + 0.03 * (i as f32)],
        );
        arena.write_u32(OFF_VBUF1 + 0x1200 + i * 4, pack_mixed_frame(i + 32));
    }

    write_batches(
        arena,
        &[
            BatchSpec {
                norm_off: 0x0200,
                bi0_off: 0x0300,
                bi0_stride: 4,
                bw0_off: 0x0400,
                vtx_count: 32,
                ..Default::default()
            },
            BatchSpec {
                pos_off: 0x1000,
                norm_off: 0x1200,
                start_vtx: 32,
                vtx_count: 32,
                ..Default::default()
            },
        ],
    );
}

fn populate_remapped(arena: &Arena, remap_fmt: RemapFormat) {
    // 64-entry remap table: currRemap=0, prevRemap=32; v7 uses bone 40 (40+32=72 >= 64 OOB).
    remap_fmt.write_table(arena, OFF_REMAP_BENCH, 64, 32);
    write_heap_slot(arena, 8, remap_fmt.vsharp(arena.va(OFF_REMAP_BENCH), 64));

    // Batch 0: 32 verts remapped 4-bone + prev + culling (lanes 5 & 11 culled) + v7 OOB prevRemap
    for i in 0..32u32 {
        arena.write_f32s(
            OFF_VBUF1 + i * 12,
            &[0.35 + 0.02 * (i as f32), -0.25 + 0.01 * (i as f32), 0.85],
        );
        arena.write_u32(OFF_VBUF1 + 0x0200 + i * 4, pack_mixed_frame(i));
        let bi = if i == 7 {
            40u32 | (1u32 << 8) | (40u32 << 16) | (2u32 << 24)
        } else {
            (i % 16) | (((i + 1) % 16) << 8) | (((i + 2) % 16) << 16) | (((i + 3) % 16) << 24)
        };
        arena.write_u32(OFF_VBUF1 + 0x0300 + i * 4, bi);
        let bw = if i == 3 { 0x0000_00ff } else { 0x2030_406f };
        arena.write_u32(OFF_VBUF1 + 0x0400 + i * 4, bw);
        let vis_a = if i == 5 { 17u32 } else { 1u32 };
        let vis_b = if i == 11 { 25u32 } else { 2u32 };
        arena.write_u32(OFF_VBUF1 + 0x0500 + i * 4, vis_a | (vis_b << 8));
    }

    // Batch 1: 32 verts remapped 8-bone + DQ + bulge + prev + vel
    for i in 0..32u32 {
        arena.write_f32s(
            OFF_VBUF1 + 0x1000 + i * 12,
            &[0.4 + 0.02 * (i as f32), 0.35 - 0.01 * (i as f32), -0.5],
        );
        arena.write_u32(OFF_VBUF1 + 0x1200 + i * 4, pack_mixed_frame(i + 32));
        arena.write_u32s(
            OFF_VBUF1 + 0x1300 + i * 16,
            &[
                (1 << 20) | (0x80 << 12) | (i % 16),
                (2 << 20) | (0x40 << 12) | ((i + 1) % 16),
                (3 << 20) | (0x40 << 12) | ((i + 2) % 16),
                0xb214_0000 | ((i + 3) % 16),
            ],
        );
        arena.write_u32(OFF_VBUF1 + 0x1500 + i * 4, 0x2020_4080);
        let bi1 = ((i + 4) % 16)
            | (((i + 5) % 16) << 8)
            | (((i + 6) % 16) << 16)
            | (((i + 7) % 16) << 24);
        arena.write_u32(OFF_VBUF1 + 0x1600 + i * 4, bi1);
        arena.write_u32(OFF_VBUF1 + 0x1700 + i * 4, 0x1010_2040);
        arena.write_u32(OFF_VBUF1 + 0x1800 + i * 4, 0);
    }

    write_batches(
        arena,
        &[
            BatchSpec {
                norm_off: 0x0200,
                bi0_off: 0x0300,
                bi0_stride: 4,
                bw0_off: 0x0400,
                vtx_count: 32,
                ..Default::default()
            }
            .remapped(2.0, [2.0, 3.0], 0x0500, 32.0, 8.0),
            BatchSpec {
                pos_off: 0x1000,
                norm_off: 0x1200,
                bi0_off: 0x1300,
                bi0_stride: 16,
                bw0_off: 0x1500,
                bi1_off: 0x1600,
                bi1_stride: 4,
                bw1_off: 0x1700,
                bw1_stride: 4,
                start_vtx: 32,
                vtx_count: 32,
                dq_enable: 1.0,
                dq_off: 0x0400 as f32,
                ..Default::default()
            }
            .remapped(2.0, [20.0, 20.0], 0x1800, 32.0, 8.0),
        ],
    );
}

fn verify_formats(
    pipes: Pipes,
    label: &str,
    pairs: &[(Option<RemapFormat>, UavFormat)],
) -> Result<(), String> {
    let arena = pipes.arena;
    for &(remap_fmt, uav_fmt) in pairs {
        // Set num_records=126 on a 64*2=128 output stream so v63 exercises OOB UAV store clamping.
        setup_base_tables(arena, 0x0020_0000, uav_fmt, 126);
        populate_skin_tables(arena);
        let name = match remap_fmt {
            None => {
                populate_unremapped(arena);
                format!("unremapped UAV={}", uav_fmt.name())
            }
            Some(remap_fmt) => {
                populate_remapped(arena, remap_fmt);
                format!("remapped remap={} UAV={}", remap_fmt.name(), uav_fmt.name())
            }
        };
        let push = s09_push(arena, 0, 2, 0, 0xffff_ffff);
        pipes.check(label, &name, &push, 2, &outputs(64, uav_fmt, 0))?;
    }
    Ok(())
}

fn verify_angle_sweep(pipes: Pipes, label: &str) -> Result<(), String> {
    const VERTS: u32 = 65_536;
    let arena = pipes.arena;
    setup_base_tables(arena, VERTS * 12, UavFormat::R32Uint, VERTS * 2);
    populate_skin_tables(arena);
    let [pos_off, norm_off, bi0_off, bw0_off] = streams(arena, VERTS, [12, 4, 4, 4]);

    for v in 0..VERTS {
        let k = v >> 10;
        let x = (71 * v + 37 * k + 401) & 1023;
        let y = (53 * v + 73 * k + 211) & 1023;
        let packed = 0x8000_0000 | ((k & 1) << 30) | ((v & 1023) << 20) | (y << 10) | x;
        let d = (v & 7) as f32 * 0.05;
        arena.write_f32s(
            OFF_VBUF_BENCH + pos_off + v * 12,
            &[0.5 + d, 0.25 - d, -0.75 + d],
        );
        arena.write_u32(OFF_VBUF_BENCH + norm_off + v * 4, packed);
        let bi =
            (v % 16) | (((v + 3) % 16) << 8) | (((v + 7) % 16) << 16) | (((v + 11) % 16) << 24);
        arena.write_u32(OFF_VBUF_BENCH + bi0_off + v * 4, bi);
        arena.write_u32(OFF_VBUF_BENCH + bw0_off + v * 4, 0x2030_406f);
    }

    write_batches(
        arena,
        &[BatchSpec {
            pos_off,
            norm_off,
            bi0_off,
            bi0_stride: 4,
            bw0_off,
            vtx_count: VERTS,
            ..Default::default()
        }],
    );

    pipes.check(
        label,
        "1,024-angle sweep",
        &s09_push(arena, 0, 1, 0, 0xffff_ffff),
        VERTS / 32,
        &outputs(VERTS, UavFormat::R32Uint, 0),
    )?;
    println!(
        "[PASS] {label} + 1,024-angle sweep: {VERTS} verts (1024 angles x 64 normals/signs), 0 mismatched bytes"
    );
    Ok(())
}

fn paired_bench(pipes: Pipes, label: &str, push: &[u32; 64], groups: u32) -> Result<(), VkError> {
    let runner = pipes.arena.runner();
    // Warm both pipelines for two seconds before collecting rotating, paired
    // A/A/B rounds. Each sample is a separate completed submission.
    let start = std::time::Instant::now();
    while start.elapsed().as_secs_f64() < 2.0 {
        for pipe in [pipes.reference, pipes.candidate] {
            runner.time_title(pipe, push, [groups, 1, 1], 0, 16)?;
        }
    }
    let mut deltas = Vec::new();
    let mut noise = Vec::new();
    for round in 0..48 {
        let order = if round % 2 == 0 {
            [0, 1, 2, 2, 1, 0]
        } else {
            [2, 1, 0, 0, 1, 2]
        };
        let mut samples = [Vec::new(), Vec::new(), Vec::new()];
        for which in order {
            let pipe = if which == 2 {
                pipes.candidate
            } else {
                pipes.reference
            };
            samples[which].extend(runner.time_title(pipe, push, [groups, 1, 1], 0, 1)?);
        }
        let [a0, a1, b] = samples.map(|arm| card::median(arm) / 1000.0);
        let a = (a0 + a1) * 0.5;
        deltas.push((b - a) / a * 100.0);
        noise.push(((a1 - a0) / a0 * 100.0).abs());
        println!(
            "TRIPLE,{label},{round},{},{a0:.6},{a1:.6},{b:.6}",
            if round % 2 == 0 { "AABBAA" } else { "BAAAAB" }
        );
    }
    println!(
        "{label}: paired candidate median={:+.3}%, median absolute A/A={:.3}%",
        card::median(deltas),
        card::median(noise)
    );
    Ok(())
}

struct TraceHost<'a> {
    label: &'a str,
    wg: u32,
    mem: &'a [u8],
}

impl TraceHost<'_> {
    fn watch_tag(addr: u64) -> Option<String> {
        let off = addr.checked_sub(u64::from(IDENTITY_BASE))?;
        let off = u32::try_from(off).ok()?;
        let pos_lo = OFF_OUT_POS + 236 * 12;
        let pos_hi = OFF_OUT_POS + 245 * 12;
        if (pos_lo..pos_hi).contains(&off) {
            let rel = off - OFF_OUT_POS;
            return Some(format!("OUT_POS[v{} +{}]", rel / 12, rel % 12));
        }
        let uav_lo = OFF_OUT_UAV0 + 472 * 4;
        let uav_hi = OFF_OUT_UAV0 + 490 * 4;
        if (uav_lo..uav_hi).contains(&off) {
            let rel = off - OFF_OUT_UAV0;
            return Some(format!("OUT_UAV0[w{} +{}]", rel / 4, rel % 4));
        }
        None
    }
}

impl Host for TraceHost<'_> {
    fn read(&mut self, addr: u64, out: &mut [u8]) -> bool {
        let Some(off) = addr.checked_sub(u64::from(IDENTITY_BASE)) else {
            return false;
        };
        let Ok(start) = usize::try_from(off) else {
            return false;
        };
        let Some(end) = start.checked_add(out.len()) else {
            return false;
        };
        if end > self.mem.len() {
            return false;
        }
        out.copy_from_slice(&self.mem[start..end]);
        true
    }

    fn looks_ahead(&self) -> bool {
        true
    }

    fn ahead(&mut self, inst: &Instruction, fields: &Fields, wave: &Wave) {
        let Fields::Buffer {
            data: Some(Operand::Vector { reg: dreg, dwords }),
            addr: Operand::Vector { reg: areg, .. },
            rsrc: Operand::Scalar { code: rsrc, .. },
            soffset,
            offset,
            offen,
            idxen,
            lds: false,
            ..
        } = *fields
        else {
            return;
        };
        let Some(name) = inst.name() else {
            return;
        };
        if !name.contains("_store_") {
            return;
        }
        let s0 = wave.s[usize::from(rsrc)];
        let s1 = wave.s[usize::from(rsrc) + 1];
        let s2 = wave.s[usize::from(rsrc) + 2];
        let s3 = wave.s[usize::from(rsrc) + 3];
        let va = u64::from(s0) | (u64::from(s1 & 0xffff) << 32);
        let stride = (s1 >> 16) & 0x3fff;
        let add_tid = (s3 >> 23) & 1 != 0;
        let soff = match soffset {
            Operand::Scalar { code, .. } if usize::from(code) < 128 => wave.s[usize::from(code)],
            Operand::Literal(x) => x,
            Operand::Const(c) if (128..=192).contains(&c) => u32::from(c) - 128,
            _ => 0,
        };
        let exec = wave.s[usize::from(EXEC)];
        for lane in 0..32usize {
            if (exec >> lane) & 1 == 0 {
                continue;
            }
            let (vindex, voffset) = match (idxen, offen) {
                (true, true) => (
                    wave.v[usize::from(areg)][lane],
                    wave.v[usize::from(areg.wrapping_add(1))][lane],
                ),
                (true, false) => (wave.v[usize::from(areg)][lane], 0),
                (false, true) => (0, wave.v[usize::from(areg)][lane]),
                (false, false) => (0, 0),
            };
            let eff_idx = if add_tid {
                vindex.wrapping_add(lane as u32)
            } else {
                vindex
            };
            let local_off = voffset.wrapping_add(u32::from(offset));
            let byte_off = local_off.wrapping_add(soff);
            let at = va
                .wrapping_add(u64::from(eff_idx) * u64::from(stride))
                .wrapping_add(u64::from(byte_off));
            if let Some(tag) = Self::watch_tag(at) {
                let vals: Vec<String> = (0..dwords.max(1).min(4))
                    .map(|k| format!("{:#010x}", wave.v[usize::from(dreg.wrapping_add(k))][lane]))
                    .collect();
                println!(
                    "  STORE [{}] wg={} pc={:#06x} {} lane={} exec={:#010x} desc_base={:#010x} stride={} rec={} w3={:#010x} idx={} off={} at=arena+{:#x} ({}) data=[{}]",
                    self.label,
                    self.wg,
                    inst.offset,
                    name,
                    lane,
                    exec,
                    va.saturating_sub(u64::from(IDENTITY_BASE)),
                    stride,
                    s2,
                    s3,
                    eff_idx,
                    byte_off,
                    at.saturating_sub(u64::from(IDENTITY_BASE)),
                    tag,
                    vals.join(" ")
                );
            }
        }
    }
}

fn interpret(
    mem: &mut [u8],
    code: &[u8],
    opts: &ShaderOptions,
    label: &str,
    push: &[u32; 64],
    groups_x: u32,
) -> Result<(), Box<dyn std::error::Error>> {
    let prog = Program::new(code, opts.wave64)?
        .starting(opts.float_mode)
        .with_vgprs(opts.vgprs);
    for wg in 0..groups_x {
        let mut wave = Wave::new(opts.lds_bytes as usize);
        wave.s[0..11].copy_from_slice(&push[0..11]);
        wave.s[11] = wg;
        wave.s[usize::from(EXEC)] = u32::MAX;
        for lane in 0..32usize {
            wave.v[0][lane] = lane as u32;
        }
        let writes = {
            let mut host = TraceHost { label, wg, mem };
            let mut machine = Machine::new(&prog, wave, &mut host);
            machine
                .run()
                .map_err(|e| format!("interpreter trap in {label} wg {wg}: {e}"))?;
            machine.fx.writes
        };
        for (addr, (byte, _, _)) in writes {
            if let Some(off) = addr.checked_sub(u64::from(IDENTITY_BASE))
                && let Ok(idx) = usize::try_from(off)
                && idx < mem.len()
            {
                mem[idx] = byte;
            }
        }
    }
    Ok(())
}

fn trace_interp_case(
    arena: &Arena,
    code: &[u8],
    opts: &ShaderOptions,
    label: &str,
    first_batch: u32,
    batch_count: u32,
    groups_x: u32,
) -> Result<(), Box<dyn std::error::Error>> {
    let scene = populate_comprehensive_scene(arena);
    for &(off, len) in scene.ranges {
        arena.fill_byte(off, len, SENTINEL_BYTE);
    }
    println!(
        "\n=== Interp trace: {label} (firstBatch={first_batch}, batchCount={batch_count}, groups_x={groups_x}) ==="
    );
    let mut mem = arena.cpu();
    let push = s09_push(arena, first_batch, batch_count, 2, 0x0800);
    interpret(&mut mem, code, opts, label, &push, groups_x)?;
    let read_u32 = |off: u32| word(&mem, off as usize);
    println!(
        "  Final OUT_POS[237]: [{:#010x}, {:#010x}, {:#010x}] | OUT_POS[243]: [{:#010x}, {:#010x}, {:#010x}]",
        read_u32(OFF_OUT_POS + 237 * 12),
        read_u32(OFF_OUT_POS + 237 * 12 + 4),
        read_u32(OFF_OUT_POS + 237 * 12 + 8),
        read_u32(OFF_OUT_POS + 243 * 12),
        read_u32(OFF_OUT_POS + 243 * 12 + 4),
        read_u32(OFF_OUT_POS + 243 * 12 + 8),
    );
    let uav_words: Vec<String> = (474..=488)
        .map(|w| format!("{w}={:#010x}", read_u32(OFF_OUT_UAV0 + w * 4)))
        .collect();
    println!("  Final OUT_UAV0[474..488]: {}", uav_words.join(" "));
    Ok(())
}

fn trace_interp_subnormal_case(
    arena: &Arena,
    code: &[u8],
    opts: &ShaderOptions,
) -> Result<(), Box<dyn std::error::Error>> {
    let scene = populate_subnormal_ftz_scene(arena);
    let (name, push, groups_x) = &scene.cases[0];
    for &(off, len) in scene.ranges {
        arena.fill_byte(off, len, SENTINEL_BYTE);
    }
    let mut mem = arena.cpu();
    interpret(
        &mut mem,
        code,
        opts,
        "subnormal FTZ Batch 0",
        push,
        *groups_x,
    )?;
    println!("\n=== Interp trace: {name} ===");
    for v in 0..7usize {
        let off = OFF_OUT_POS as usize + v * 12;
        println!(
            "  OUT_POS[{v}] = [{:#010x}, {:#010x}, {:#010x}]",
            word(&mem, off),
            word(&mem, off + 4),
            word(&mem, off + 8),
        );
    }
    verify_subnormal_batch0_bits(
        "CPU GFX10 interp",
        &mem[OFF_OUT_POS as usize..OFF_OUT_POS as usize + 0x0400],
        false,
    )?;
    Ok(())
}

fn verify_target_suites(pipes: Pipes, label: &str, ftz: bool) -> Result<(), String> {
    verify_suite(
        pipes,
        label,
        &populate_comprehensive_scene(pipes.arena),
        ftz,
    )?;
    verify_suite(
        pipes,
        &format!("{label} + subnormal FTZ"),
        &populate_subnormal_ftz_scene(pipes.arena),
        ftz,
    )?;

    verify_formats(pipes, label, &UAV_FORMATS.map(|uav| (None, uav)))?;
    println!(
        "[PASS] {label} + unremapped formats: {} UAV formats (R32_UINT, R16_UINT, R8G8B8A8_UNORM, R8G8B8A8_UINT, R16G16_FLOAT), 0 mismatched bytes",
        UAV_FORMATS.len()
    );
    verify_formats(
        pipes,
        label,
        &REMAP_PAIRS.map(|(remap, uav)| (Some(remap), uav)),
    )?;
    println!(
        "[PASS] {label} + remapped formats: {} (remap, UAV) pairs (R32/R16/R8/R32SINT/R16G16U.y x UAV formats), 0 mismatched bytes",
        REMAP_PAIRS.len()
    );
    verify_angle_sweep(pipes, label)?;

    verify_batch_mix(pipes)?;
    verify_batch_layouts(pipes)?;
    verify_raw_boundaries(pipes)?;
    verify_split_wave_heaps(pipes)
}

fn setup_batch_mix(
    arena: &Arena,
    groups: u32,
    batches: u32,
    equal_remaps: bool,
    dq: bool,
) -> [u32; 64] {
    let verts = groups * 32;
    let remap_fmt = RemapFormat::R16Uint;
    setup_base_tables(arena, verts * 12, UavFormat::R32Uint, verts * 2);
    populate_skin_tables(arena);
    remap_fmt.write_table(arena, OFF_REMAP_BENCH, 64, 32);
    write_heap_slot(arena, 8, remap_fmt.vsharp(arena.va(OFF_REMAP_BENCH), 64));

    let [
        pos_off,
        norm_off,
        bi0_off,
        bw0_off,
        bi1_off,
        bw1_off,
        vis_off,
    ] = streams(arena, verts, [12, 4, 16, 4, 4, 4, 4]);
    assert_eq!((vis_off as f32) as u32, vis_off);
    for i in 0..verts {
        let d = (i & 7) as f32 * 0.05;
        arena.write_f32s(
            OFF_VBUF_BENCH + pos_off + i * 12,
            &[0.5 + d, 0.25 - d, -0.75 + d],
        );
        arena.write_u32(OFF_VBUF_BENCH + norm_off + i * 4, pack_mixed_frame(i));
        arena.write_u32s(
            OFF_VBUF_BENCH + bi0_off + i * 16,
            &[
                (1 << 20) | (0x80 << 12) | 0,
                (2 << 20) | (0x40 << 12) | 1,
                (3 << 20) | (0x40 << 12) | 2,
                0xb214_0003,
            ],
        );
        arena.write_u32(OFF_VBUF_BENCH + bw0_off + i * 4, 0x2020_4080);
        arena.write_u32(OFF_VBUF_BENCH + bi1_off + i * 4, 0x0405_0607);
        arena.write_u32(OFF_VBUF_BENCH + bw1_off + i * 4, 0x1010_2040);
        arena.write_u32(OFF_VBUF_BENCH + vis_off + i * 4, 0);
    }
    let template = BatchSpec {
        pos_off,
        norm_off,
        bi0_off,
        bi0_stride: 16,
        bw0_off,
        bi1_off,
        bi1_stride: 4,
        bw1_off,
        bw1_stride: 4,
        vtx_count: verts,
        dq_enable: 1.0,
        dq_off: 0x0400 as f32,
        ..Default::default()
    }
    .remapped(1.0, [20.0, 20.0], vis_off, 32.0, 8.0)
    .words();

    // Use distinct previous-pose matrices even when the remap table is shared.
    for i in 0..32 {
        let mut matrix: [u8; 48] =
            arena.with_bytes(OFF_BONES + i * 48, 48, |b| b.try_into().unwrap());
        let x = f32::from_le_bytes(matrix[12..16].try_into().unwrap()) - 0.375;
        matrix[12..16].copy_from_slice(&x.to_le_bytes());
        arena.write_bytes(OFF_BONES + (i + 32) * 48, &matrix);
    }
    // The unequal-remap control must contain different values, not just different offsets.
    for i in 0..32u32 {
        arena.write_bytes(
            OFF_REMAP_BENCH + (32 + i) * 2,
            &(((i * 5 + 7) % 32) as u16).to_le_bytes(),
        );
    }
    for batch in 0..batches {
        let start = verts * batch / batches;
        let end = verts * (batch + 1) / batches;
        let mut words = template;
        for field in [0usize, 2, 4, 6, 8, 10, 12] {
            words[field] += start * words[field + 1];
        }
        words[16] = start;
        words[17] = end - start;
        words[24] =
            (f32::from_bits(words[24]) + start as f32 * f32::from_bits(words[25])).to_bits();
        words[26] = if dq { 1.0f32.to_bits() } else { 0 };
        words[30] = if equal_remaps { 0 } else { 32.0f32.to_bits() };
        words[43] = 32.0f32.to_bits();
        arena.write_u32s(OFF_BATCHES + batch * BATCH_BYTES, &words);
    }
    s09_push(arena, 0, batches, 0, 0xffff_ffff)
}

fn verify_raw_boundaries(pipes: Pipes) -> Result<(), String> {
    let limits = [
        0u32, 1, 3, 4, 7, 8, 11, 12, 15, 16, 31, 32, 47, 48, 49, 63, 64, 95, 96, 100, 191, 192, 193,
    ];
    for table in [OFF_S4 + 0x020, OFF_S5 + 0x0e0] {
        for limit in limits {
            let push = setup_batch_mix(pipes.arena, 7, 3, true, true);
            pipes.arena.write_u32(table + 8, limit);
            pipes.check(
                "raw boundaries",
                &format!("table={table:x} bytes={limit}"),
                &push,
                7,
                &outputs(224, UavFormat::R32Uint, 64),
            )?;
        }
    }
    println!(
        "[PASS] raw boundaries: {} partial bone-palette/output byte limits, streams and guards exact",
        limits.len() * 2
    );
    Ok(())
}

fn verify_batch_layouts(pipes: Pipes) -> Result<(), String> {
    let arena = pipes.arena;
    let layouts: &[(&str, [(u32, u32); 3], u32, u32)] = &[
        ("overlap", [(0, 80), (32, 96), (128, 32)], 0, 3),
        ("reverse overlap", [(128, 32), (32, 96), (0, 80)], 0, 3),
        ("gaps", [(0, 13), (32, 19), (100, 80)], 0, 3),
        ("empty records", [(0, 0), (0, 32), (32, 0)], 0, 3),
        ("nonzero first", [(0, 80), (32, 96), (128, 32)], 1, 2),
        ("no matching lane", [(224, 12), (250, 8), (300, 4)], 0, 3),
    ];
    for (name, layout, first, count) in layouts {
        setup_batch_mix(arena, 7, 3, true, true);
        arena.write_u32s(
            OFF_S5 + 0x0e0,
            &raw_vsharp(arena.va(OFF_OUT_POS), 1024 * 12),
        );
        write_heap_slot(
            arena,
            1,
            UavFormat::R32Uint.vsharp(arena.va(OFF_OUT_UAV0), 2048),
        );
        for (i, (start, count)) in layout.iter().enumerate() {
            let record = OFF_BATCHES + i as u32 * BATCH_BYTES;
            arena.write_u32(record + 64, *start);
            arena.write_u32(record + 68, *count);
            // Disjoint output ranges expose a later-hit write even if its values match.
            arena.write_u32(record + 76, i as u32 * 256);
        }
        pipes.check(
            "batch layouts",
            name,
            &s09_push(arena, *first, *count, 0, 0xffff_ffff),
            7,
            &outputs(1024, UavFormat::R32Uint, 64),
        )?;
    }
    println!(
        "[PASS] batch layouts: {} overlap/gap/empty/first-hit cases, streams and guards exact",
        layouts.len()
    );
    Ok(())
}

fn verify_split_wave_heaps(pipes: Pipes) -> Result<(), String> {
    let arena = pipes.arena;
    const OFF_VBUF_COPY: u32 = 0x0140_0000;
    const VBUF_SLOT: u32 = 5;
    const UAV_SLOT: u32 = 1;
    let verts = 7 * 32u32;
    let uav_elems = verts * 2;
    // Batches start at vertices 0, 74 and 149: waves 64..95 and 128..159 hold two batches each.
    let push = setup_batch_mix(arena, 7, 3, true, true);
    let vbuf_bytes = arena.read_u32(OFF_HEAP + VBUF_SLOT * 32 + 8);
    let base = arena.read_bytes(OFF_VBUF_BENCH, vbuf_bytes as usize);
    for (batch, uav_off) in [(1u32, OFF_OUT_UAV1), (2, OFF_OUT_UAV2)] {
        let copy = OFF_VBUF_COPY + batch * 0x10_0000;
        arena.write_bytes(copy, &base);
        // Distinct positions (the first stream, vec3 f32) so a wrong V# shows in the output.
        let pos: Vec<f32> = base[..(verts * 12) as usize]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()) * 1.5 + 0.25 * batch as f32)
            .collect();
        arena.write_f32s(copy, &pos);
        let vbuf_slot = 20 + batch;
        let uav_slot = 30 + batch;
        write_heap_slot(arena, vbuf_slot, raw_vsharp(arena.va(copy), vbuf_bytes));
        write_heap_slot(
            arena,
            uav_slot,
            UavFormat::R32Uint.vsharp(arena.va(uav_off), uav_elems),
        );
        let header = OFF_BATCHES + batch * BATCH_BYTES;
        let w48 = arena.read_u32(header + 60);
        assert_eq!(w48 & 0x00ff_ffff, UAV_SLOT);
        arena.write_u32(header + 60, (w48 & 0xff00_0000) | uav_slot);
        assert_eq!(arena.read_u32(header + 72), VBUF_SLOT);
        arena.write_u32(header + 72, vbuf_slot);
    }
    pipes.check(
        "split-wave heaps",
        "3 batches, own vbuf/UAV slots",
        &push,
        7,
        &[
            (OFF_OUT_POS - 64, (verts * 12 + 128) as usize),
            (OFF_OUT_UAV0 - 64, (uav_elems * 4 + 128) as usize),
            (OFF_OUT_UAV1 - 64, (uav_elems * 4 + 128) as usize),
            (OFF_OUT_UAV2 - 64, (uav_elems * 4 + 128) as usize),
        ],
    )?;
    println!("[PASS] split-wave heaps: waves across batches with distinct heap V#s, streams and guards exact");
    Ok(())
}

fn verify_batch_mix(pipes: Pipes) -> Result<(), String> {
    let arena = pipes.arena;
    let mut cases = 0;
    for (groups, batches) in BATCH_MIXES {
        for equal in [true, false] {
            for dq in [true, false] {
                let push = setup_batch_mix(arena, groups, batches, equal, dq);
                pipes.check(
                    "batch mix",
                    &format!("{groups} groups/{batches} batches equal={equal} DQ={dq}"),
                    &push,
                    groups,
                    &outputs(groups * 32, UavFormat::R32Uint, 64),
                )?;
                cases += 1;
            }
        }
    }
    for bits in [
        0u32, 0x80000000, 0x7fc12345, 0xffc54321, 0x7f800000, 0xff800000,
    ] {
        let push = setup_batch_mix(arena, 7, 3, true, false);
        // Positive positions and identity skin matrices let an all-negative-zero
        // current world transform reach velocity as -0, with a +0 previous transform.
        for bone in 0..64 {
            write_mat3x4(arena, OFF_BONES + bone * 48, IDENTITY_3X4);
        }
        for vertex in 0..224 {
            arena.write_f32s(OFF_VBUF_BENCH + vertex * 12, &[1.0; 3]);
        }
        arena.write_f32s(OFF_OBJ, &[0.0; 32]);
        if bits == 0x80000000 {
            arena.write_u32s(OFF_OBJ, &[bits; 16]);
        }
        for offset in [48u32, 52, 56] {
            arena.write_u32(OFF_OBJ + offset, bits);
        }
        pipes.check(
            "velocity controls",
            &format!("world translation {bits:08x}"),
            &push,
            7,
            &outputs(224, UavFormat::R32Uint, 64),
        )?;
        if bits & 0x7fffffff == 0 || (bits & 0x7fffffff) > 0x7f800000 {
            let expected = if bits & 0x7fffffff == 0 {
                0u32
            } else {
                0x40201
            };
            arena.with_bytes(OFF_OUT_UAV0, 224 * 8, |output| {
                for (vertex, record) in output.chunks_exact(8).enumerate() {
                    let velocity = word(record, 4);
                    if velocity != expected {
                        return Err(format!(
                            "velocity control {bits:08x}, vertex {vertex}: {velocity:08x}, expected {expected:08x}"
                        ));
                    }
                }
                Ok(())
            })?;
        }
        cases += 1;
    }
    println!(
        "[PASS] batch/velocity controls: {cases} dispatches; both output streams and guards exact"
    );
    Ok(())
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let cli = parse_cli();
    if !cli.parity_only && !cli.trace_interp && cli.modules.expected.is_none() {
        return Err(
            "timing requires --expected-module from the production candidate export".into(),
        );
    }
    let (code, base_opts) = load_s09(&cli)?;

    if cli.trace_interp {
        let arena_cpu = Arena::new_cpu();
        trace_interp_case(
            &arena_cpu,
            &code,
            &base_opts,
            "mixed-wave (batches 0..8)",
            0,
            8,
            7,
        )?;
        trace_interp_case(
            &arena_cpu,
            &code,
            &base_opts,
            "single-batch (batch 2 only)",
            2,
            1,
            2,
        )?;
        trace_interp_subnormal_case(&arena_cpu, &code, &base_opts)?;
        return Ok(());
    }

    let ctx = VkContext::global()?;
    println!("Device: {}", ctx.device_name);

    let target = ctx
        .host()
        .shader_target()
        .ok_or("host shader target unavailable")?;
    if target.addresses != Addresses::Identity || !target.declares_f32_flush() {
        return Err("this replay requires the GFX11 Identity/FTZ host target".into());
    }
    let opts = ShaderOptions {
        target,
        ..base_opts
    };
    let ref_words = production_stock_words(&code, &opts, &cli.modules)?;
    let nat_words = registry_variant_words(&cli.modules);
    if let (Some(r), Some(n)) = (
        inspect_radv_isa(ctx, &ref_words, &[]),
        inspect_radv_isa(ctx, &nat_words, &[]),
    ) {
        let isa = |s: IsaStats| {
            format!(
                "vgprs={}, sgprs={}, code={}B, spill_v={}, spill_s={}, scratch={}",
                s.vgprs,
                s.sgprs,
                s.code_bytes,
                s.spilled_vgprs,
                s.spilled_sgprs,
                s.scratch_per_wave
            )
        };
        println!("RADV ISA: ref({}) vs nat({})", isa(r), isa(n));
    }
    // Suite A: Host Identity registry (ftz=true)
    let arena = Arena::new_identity(ctx)?;
    let create = |words: &[u32]| arena.runner().pipeline_for_target(words, false, &target);
    let (reference, candidate) = if cli.reverse_create {
        let candidate = create(&nat_words)?;
        (create(&ref_words)?, candidate)
    } else {
        let reference = create(&ref_words)?;
        (reference, create(&nat_words)?)
    };
    let pipes = Pipes {
        arena: &arena,
        reference,
        candidate,
    };
    let failed = verify_target_suites(
        pipes,
        "Suite A (AMD Identity registry, ftz=true)",
        target.declares_f32_flush(),
    )
    .inspect_err(|e| eprintln!("FAIL: {e}"))
    .is_err();

    if !cli.parity_only && !failed {
        println!(
            "Isolated batch proxy; reverse pipeline creation={}",
            cli.reverse_create
        );
        for (groups, batches) in BATCH_MIXES {
            let push = setup_batch_mix(&arena, groups, batches, true, true);
            paired_bench(pipes, &format!("{groups}x{batches}"), &push, groups)?;
        }
    }

    arena.runner().destroy(reference);
    arena.runner().destroy(candidate);
    if failed {
        return Err("1 suite(s) failed".into());
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ERROR: {e}");
            ExitCode::FAILURE
        }
    }
}
