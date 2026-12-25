//! The mixed-precision FMAs on the card against the interpreter, on the patched RADV.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use pengvin_shader::harness::asm::{Arg, Mods, assemble};
use pengvin_shader::harness::silicon::program::{KNOWN, STEPS, UNKNOWN, UNTOUCHED, Whole, rsrc1};
use pengvin_shader::native::FLOAT_MODE;
use pengvin_shader::{Target, translate_gfx10_to_spirv};

use super::harness::Runner;
use super::VkContext;

const SPACE: (u64, u64) = (4 << 20, 1 << 37);
const SLOT: u64 = 1 << 32;
const PAGE: usize = 4096;
const PRESET: u32 = 0xA5A5_C3C3;
const S_WAITCNT_ALL: u32 = 0xBF8C_0000;

static SERIAL: Mutex<()> = Mutex::new(());
static SLOTS: AtomicU64 = AtomicU64::new(0);
static DECLARED: OnceLock<Result<(), String>> = OnceLock::new();

/// (opsel, opsel_hi, neg, abs, clamp)
type Variant = (u8, u8, u8, u8, bool);
const VARIANTS: &[Variant] = &[
    (0, 0, 0, 0, false),
    (0, 7, 0, 0, false),
    (7, 7, 0, 0, false),
    (5, 7, 0, 0, false),
    (2, 6, 0, 0, false),
    (0, 1, 0, 0, false),
    (4, 4, 0, 0, false),
    (0, 7, 5, 0, false),
    (0, 0, 2, 1, false),
    (7, 7, 0, 7, false),
    (3, 7, 7, 3, false),
    (0, 0, 4, 6, false),
    (0, 0, 0, 0, true),
    (0, 7, 0, 0, true),
    (7, 7, 2, 0, true),
    (0, 0, 1, 0, true),
];
const OPS: [&str; 3] = ["v_fma_mixlo_f16", "v_fma_mixhi_f16", "v_fma_mix_f32"];
const K: usize = OPS.len() * VARIANTS.len();

fn s_load_x8(dst: u8, base: u8, offset: u32) -> [u32; 2] {
    [0xF400_0000 | 3 << 18 | u32::from(dst) << 6 | u32::from(base / 2), 0x7D << 25 | offset]
}
fn global_load(dst: u8, offset: u8, base: u8) -> [u32; 2] {
    [0xDC00_8000 | 12 << 18, u32::from(dst) << 24 | u32::from(base) << 16 | u32::from(offset)]
}
fn global_store(offset: u8, data: u8, base: u8, imm: u16) -> [u32; 2] {
    [0xDC00_8000 | 28 << 18 | u32::from(imm & 0xFFF), u32::from(base) << 16 | u32::from(data) << 8 | u32::from(offset)]
}

fn code() -> Vec<u32> {
    let mut w: Vec<u32> = Vec::new();
    // s[0:1] table; s[4:5] a, s[6:7] b, s[8:9] c, s[10:11] out. v1 lane, v2 byte offset, v7 out offset.
    let none = Mods::default();
    w.extend(s_load_x8(4, 0, 0));
    let mut op = |name: &str, dst: Option<Arg>, src: &[Arg], mods: Mods| {
        w.extend(assemble(name, dst, src, mods).unwrap_or_else(|| panic!("cannot assemble {name}")));
    };
    op("v_lshl_add_u32", Some(Arg::V(1)), &[Arg::S(2), Arg::Code(128 + 6), Arg::V(0)], none);
    op("v_lshlrev_b32", Some(Arg::V(2)), &[Arg::Code(128 + 2), Arg::V(1)], none);
    op("v_mul_lo_u32", Some(Arg::V(7)), &[Arg::Lit(K as u32 * 4), Arg::V(1)], none);
    w.push(S_WAITCNT_ALL);
    w.extend(global_load(3, 2, 4));
    w.extend(global_load(4, 2, 6));
    w.extend(global_load(5, 2, 8));
    w.push(S_WAITCNT_ALL);
    let mut k = 0u16;
    for name in OPS {
        for &(opsel, opsel_hi, neg, abs, clamp) in VARIANTS {
            w.extend(assemble("v_mov_b32", Some(Arg::V(6)), &[Arg::Lit(PRESET)], none).unwrap());
            let mods = Mods { neg, abs, clamp, omod: 0, opsel, opsel_hi };
            w.extend(assemble(name, Some(Arg::V(6)), &[Arg::V(3), Arg::V(4), Arg::V(5)], mods).unwrap_or_else(|| panic!("cannot assemble {name}")));
            w.extend(global_store(7, 6, 10, k * 4));
            k += 1;
        }
    }
    w.push(pengvin_shader::harness::asm::END);
    w
}

fn pages(bytes: usize) -> usize {
    bytes.next_multiple_of(PAGE)
}

fn edge_triples() -> Vec<[u32; 3]> {
    let h: [u16; 19] = [
        0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x3C00, 0xBC00, 0x3555, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0x7D01, 0xFE01, 0x0200, 0x3800, 0x4000,
    ];
    let f: [u32; 34] = [
        0, 0x8000_0000, 1, 0x8000_0001, 0x007F_FFFF, 0x0080_0000, 0x807F_FFFF, 0x3F80_0000, 0xBF80_0000, 0x7F7F_FFFF, 0xFF7F_FFFF, 0x7F80_0000, 0xFF80_0000,
        0x7FC0_0000, 0x7FA0_0001, 0xFFC1_2345, 0x3380_0000, 0x3300_0000, 0x3300_0001, 0x337F_FFFF, 0x387F_C000, 0x3880_0000, 0x477F_E000, 0x477F_F000,
        0x477F_EFFF, 0x3F80_1000, 0x3F80_3000, 0x3F80_1001, 0x3EAA_AAAB, 0x3F00_0000, 0x4000_0000, 0x7F00_0000, 0x3380_0001, 0x3880_0001,
    ];
    let mut e: Vec<u32> = f.to_vec();
    for i in 0..h.len() {
        e.push(u32::from(h[(i * 7 + 3) % h.len()]) << 16 | u32::from(h[i]));
        e.push(u32::from(h[i]) << 16 | u32::from(h[i]));
    }
    let mut out = Vec::new();
    for &a in &e {
        for &b in &e {
            for &c in &e {
                out.push([a, b, c]);
            }
        }
    }
    out
}

fn is_nan16(h: u32) -> bool {
    h & 0x7FFF > 0x7C00
}

fn describe(variant: usize) -> String {
    let (opsel, opsel_hi, neg, abs, clamp) = VARIANTS[variant % VARIANTS.len()];
    format!("{} opsel={opsel:03b} opsel_hi={opsel_hi:03b} neg={neg:03b} abs={abs:03b} clamp={clamp}", OPS[variant / VARIANTS.len()])
}

struct Report {
    checked: u64,
    mismatches: u64,
    by_variant: Vec<u64>,
    examples: Vec<String>,
}

fn run(native: bool, triples: &[[u32; 3]]) -> Result<Report, String> {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = VkContext::global().map_err(|e| format!("Vulkan: {e}"))?;
    let runner = Runner::new(ctx).map_err(|e| format!("harness runner: {e}"))?;
    DECLARED.get_or_init(|| runner.declare(SPACE).map_err(|e| e.to_string())).clone()?;
    let lanes = triples.len().next_multiple_of(64);
    let base = 0x10_0000_0000 + SLOTS.fetch_add(1, Ordering::SeqCst) * SLOT;
    let (a_at, b_at, c_at) = (base + PAGE as u64, base + (PAGE + pages(lanes * 4)) as u64, base + (PAGE + 2 * pages(lanes * 4)) as u64);
    let out_at = base + (PAGE + 3 * pages(lanes * 4)) as u64;
    let mut table = vec![0u8; PAGE];
    for (k, v) in [a_at, b_at, c_at, out_at].iter().flat_map(|x| [*x as u32, (*x >> 32) as u32]).enumerate() {
        table[4 * k..4 * k + 4].copy_from_slice(&v.to_le_bytes());
    }
    let column = |i: usize| -> Vec<u8> {
        let mut v = vec![0u8; pages(lanes * 4)];
        for (l, t) in triples.iter().enumerate() {
            v[4 * l..4 * l + 4].copy_from_slice(&t[i].to_le_bytes());
        }
        v
    };
    let rsrc2 = 2 << 1 | 1 << 7;
    let w = Whole {
        name: "native-mix".into(),
        wave64: false,
        vgprs: 8,
        float_mode: FLOAT_MODE,
        rsrc1: rsrc1(8, FLOAT_MODE, false, rsrc2),
        rsrc2,
        threads: [64, 1, 1],
        groups: [(lanes / 64) as u32, 1, 1],
        user: vec![base as u32, (base >> 32) as u32],
        code: code(),
        memory: vec![(base, table), (a_at, column(0)), (b_at, column(1)), (c_at, column(2)), (out_at, vec![0; pages(lanes * K * 4)])],
    };
    if let Some(why) = w.refusals().first() {
        return Err(format!("fixture refused: {why}"));
    }
    let mut target = ctx.host().base_target();
    target.native_mix_f16 = native;
    let compiled = translate_gfx10_to_spirv(&w.code_bytes(), &w.options(target)).map_err(|e| format!("translation: {e}"))?;
    let spirv = translate_gfx10_to_spirv(&w.code_bytes(), &w.options(Target { nir: false, ..target })).map_err(|e| format!("translation: {e}"))?;
    let bytes: Vec<u8> = spirv.words.iter().flat_map(|x| x.to_le_bytes()).collect();
    let imported = bytes.windows(8).any(|x| x == b"RADV.alu");
    if imported != native {
        return Err(format!("the SPIR-V {} the RADV.alu import with native_mix_f16={native}: the test would not exercise the path it names", if imported { "has" } else { "lacks" }));
    }
    let expected = w.expect(STEPS)?;
    runner.place(&w.memory).map_err(|e| format!("place: {e}"))?;
    let pipeline = runner.pipeline_for_target(&compiled.words, w.wave64, &target).map_err(|e| format!("pipeline: {e}"))?;
    runner.dispatch_title(pipeline, &w.push(), w.groups).map_err(|e| format!("dispatch: {e}"))?;
    runner.destroy(pipeline);

    // The out run is the last one; its offset in `expected.after` is the sum of the runs before it.
    let skip: usize = w.memory[..4].iter().map(|r| r.1.len()).sum();
    let mut r = Report { checked: 0, mismatches: 0, by_variant: vec![0; K], examples: Vec::new() };
    for (lane, t) in triples.iter().enumerate() {
        for k in 0..K {
            let at = (lane * K + k) * 4;
            // SAFETY: the dispatch is done; the run is identity-mapped host memory.
            let hw = unsafe { std::ptr::read((out_at as *const u8).add(at).cast::<u32>()) };
            let interp = u32::from_le_bytes(expected.after[skip + at..skip + at + 4].try_into().unwrap());
            let masks = &expected.mask[skip + at..skip + at + 4];
            r.checked += 1;
            let ok = if masks.iter().all(|&m| m == KNOWN) {
                // A single just under the smallest normal rounds up to it on the card and is flushed by the interpreter.
                let rounded_up = k / VARIANTS.len() == 2 && hw == interp | 0x0080_0000 && interp & 0x7FFF_FFFF == 0;
                hw == interp || rounded_up
            } else if masks.contains(&UNKNOWN) && masks.iter().all(|&m| m != UNTOUCHED) {
                // The interpreter does not claim a NaN payload: what is written must be a NaN, the rest preserved.
                match k / VARIANTS.len() {
                    0 => is_nan16(hw & 0xFFFF) && hw >> 16 == PRESET >> 16,
                    1 => is_nan16(hw >> 16) && hw & 0xFFFF == PRESET & 0xFFFF,
                    _ => f32::from_bits(hw).is_nan(),
                }
            } else {
                false
            };
            if !ok {
                r.mismatches += 1;
                r.by_variant[k] += 1;
                if r.by_variant[k] <= 3 && r.examples.len() < 60 {
                    r.examples.push(format!(
                        "[{}] a={:#010x} b={:#010x} c={:#010x}: hw={hw:#010x} interp={interp:#010x} masks={masks:?}",
                        describe(k),
                        t[0],
                        t[1],
                        t[2]
                    ));
                }
            }
        }
    }
    Ok(r)
}

fn judge(label: &str, native: bool, triples: Vec<[u32; 3]>) {
    let r = run(native, &triples).unwrap_or_else(|e| panic!("{label}: {e}"));
    let mut details = String::new();
    for (k, n) in r.by_variant.iter().enumerate().filter(|(_, n)| **n > 0) {
        details.push_str(&format!("\n  {n} mismatches in {}", describe(k)));
    }
    for e in &r.examples {
        details.push_str(&format!("\n  {e}"));
    }
    assert_eq!(r.mismatches, 0, "{label}: native_mix_f16={native}: {} of {} lane results differ from the interpreter:{details}", r.mismatches, r.checked);
}

#[test]
#[ignore = "hardware: needs the patched RADV"]
fn native_mix_f16_on_matches_the_interpreter_on_edge_vectors() {
    judge("edge", true, edge_triples());
}
