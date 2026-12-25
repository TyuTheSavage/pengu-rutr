//! GFX10.3 (RDNA 2) native radix scatter replay: the native module against the
//! direct translation (fast shaders off) on identical synthetic key buffers.
//! Run with TITLE_DIR --expect-selected --parity-only; add --candidate-first to
//! reverse creation order. Omit --parity-only for paired GPU timings.
//! Keys with equal high bytes have no defined order (their slots come from
//! atomics), so bucket offsets and the histogram must match exactly while bucket
//! contents are compared as multisets.
#[path = "support/export.rs"]
mod export;
#[path = "../src/d3d12x/native/radix_scatter.rs"]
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

// Arena in words. Descriptors: source at 0, destination at 8, counter at 16.
const CAP: usize = 16384;
const COUNTER: usize = 64;
const SRC: usize = 256;
const DST: usize = SRC + CAP;
const WORDS: usize = DST + CAP;
const BASE: u32 = 0x2000_0000;
const SENTINEL: u32 = 0xcccc_cccc;
const BLOCKS: usize = 128;

const COUNTS: [usize; 16] = [
    0, 1, 2, 31, 32, 33, 255, 256, 257, 511, 512, 513, 4095, 4096, 4097, CAP,
];
const PATTERNS: [Pattern; 6] = [
    Pattern::Uniform,
    Pattern::Zero,
    Pattern::Max,
    Pattern::Edges,
    Pattern::Cycle,
    Pattern::Skew,
];
// (ADD_TID on source, ADD_TID on counter, counter index)
const VARIANTS: [(bool, bool, usize); 4] = [
    (false, false, 0),
    (true, false, 7),
    (false, true, 0),
    (true, true, 7),
];
const SHAPES: [(&str, usize, Pattern); 5] = [
    ("full_uniform", CAP, Pattern::Uniform),
    ("full_skew", CAP, Pattern::Skew),
    ("mid_uniform_4096", 4096, Pattern::Uniform),
    ("sparse_256", 256, Pattern::Uniform),
    ("tiny_33", 33, Pattern::Uniform),
];

#[derive(Clone, Copy, Debug)]
enum Pattern {
    Uniform,
    Zero,
    Max,
    Edges,
    Cycle,
    Skew,
}

fn make_keys(pattern: Pattern) -> Vec<u32> {
    let mut s = 0x2545_f491u32;
    (0..CAP)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let high = match pattern {
                Pattern::Uniform => s >> 24,
                Pattern::Zero => 0,
                Pattern::Max => 0xff,
                Pattern::Edges => [0x00, 0x01, 0x7f, 0x80, 0xfe, 0xff][i % 6],
                Pattern::Cycle => (i % 256) as u32,
                Pattern::Skew if s % 10 < 9 => 0x42,
                Pattern::Skew => s >> 24,
            };
            high << 24 | (s & 0x00ff_ffff)
        })
        .collect()
}

fn va(word: usize) -> u64 {
    u64::from(BASE) + 4 * word as u64
}

// Typed R32_UINT view (DXGI 42); add_tid sets ADD_TID_ENABLE in word 3.
fn view(word: usize, records: usize, add_tid: bool) -> [u32; 4] {
    let mut d = encode_typed_buffer_vsharp(va(word), records as u32, 4, 42, 0x1688);
    d[3] |= u32::from(add_tid) << 23;
    d
}

fn arena(keys: &[u32], count: usize, (src_tid, cnt_tid, word6): (bool, bool, usize)) -> Vec<u32> {
    let mut m = vec![SENTINEL; WORDS];
    m[0..4].copy_from_slice(&view(SRC, CAP, src_tid));
    m[8..12].copy_from_slice(&view(DST, CAP, false));
    // With ADD_TID every lane reads counter[word6 + lane]; all must hold the count.
    let lanes = if cnt_tid { 32 } else { 1 };
    m[16..20].copy_from_slice(&view(COUNTER, word6 + lanes, cnt_tid));
    m[COUNTER + word6..COUNTER + word6 + lanes].fill(count as u32);
    m[SRC..DST].copy_from_slice(keys);
    m
}

fn push(word6: usize) -> [u32; 64] {
    let mut p = [0u32; 64];
    p[5] = BASE;
    p[6] = word6 as u32;
    p
}

fn hi(w: u32) -> u32 {
    w >> 24
}

fn sort_buckets(v: &mut [u32]) {
    let mut s = 0;
    while s < v.len() {
        let b = hi(v[s]);
        let end = s + v[s..].iter().take_while(|&&w| hi(w) == b).count();
        v[s..end].sort_unstable();
        s = end;
    }
}

struct Stats {
    order_native: usize,
    order_rerun: usize,
    reference: bool,
}

// Panics unless both arms agree on the histogram and offsets, hold the input keys
// as bucket multisets, and touch nothing outside the destination.
fn compare(
    label: &str,
    input: &[u32],
    keys: &[u32],
    count: usize,
    src_tid: bool,
    control: &[u32],
    native: &[u32],
    rerun: &[u32],
) -> Stats {
    for (arm, out) in [
        ("translator", control),
        ("native", native),
        ("rerun", rerun),
    ] {
        assert!(
            out[..DST] == input[..DST],
            "{label}: {arm} wrote outside the destination"
        );
        assert!(
            out[DST + count..DST + CAP].iter().all(|&w| w == SENTINEL),
            "{label}: {arm} wrote past its keys"
        );
        assert!(
            out[DST..DST + count]
                .windows(2)
                .all(|p| hi(p[0]) <= hi(p[1])),
            "{label}: {arm} buckets out of order"
        );
    }
    let (dc, dn) = (&control[DST..DST + count], &native[DST..DST + count]);
    assert!(
        dc.iter().map(|&w| hi(w)).eq(dn.iter().map(|&w| hi(w))),
        "{label}: histogram or bucket offsets differ"
    );
    let (mut sc, mut sn) = (dc.to_vec(), dn.to_vec());
    sort_buckets(&mut sc);
    sort_buckets(&mut sn);
    assert!(sc == sn, "{label}: bucket contents differ");
    // Source reads with ADD_TID go to keys[i + lane]; skip when they would leave the buffer.
    let reference = !src_tid || count + 31 <= CAP;
    if reference {
        let mut expect: Vec<u32> = (0..count)
            .map(|i| keys[if src_tid { i + (i & 31) } else { i }])
            .collect();
        expect.sort_unstable();
        assert!(
            sc == expect,
            "{label}: bucket contents differ from the input keys"
        );
    }
    let differing = |a: &[u32], b: &[u32]| a.iter().zip(b).filter(|(x, y)| x != y).count();
    Stats {
        order_native: differing(dc, dn),
        order_rerun: differing(dc, &rerun[DST..DST + count]),
        reference,
    }
}

fn run(
    runner: &Runner,
    pipe: VkPipeline,
    push: &[u32; 64],
    mapped: *mut u32,
    input: &[u32],
) -> Result<Vec<u32>, Box<dyn Error>> {
    unsafe { mapped.copy_from_nonoverlapping(input.as_ptr(), input.len()) };
    runner.dispatch_title(pipe, push, [1, 1, 1])?;
    let mut out = vec![0; input.len()];
    unsafe { mapped.copy_to_nonoverlapping(out.as_mut_ptr(), out.len()) };
    Ok(out)
}

// Microseconds for one dispatch, from GPU timestamps.
fn time(
    runner: &Runner,
    pipe: VkPipeline,
    push: &[u32; 64],
    mapped: *mut u32,
    input: &[u32],
) -> Result<f64, Box<dyn Error>> {
    unsafe { mapped.copy_from_nonoverlapping(input.as_ptr(), input.len()) };
    Ok(runner.time_title(pipe, push, [1, 1, 1], 0, 1)?[0] * 1e-3)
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
        "usage: radix_scatter TITLE_DIR [--parity-only] [--candidate-first] [--expect-selected]";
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

    // The title's radix scatter is the one 896-byte compute program the matcher accepts here.
    let mut hits = Vec::new();
    for index in 0..db.compute_count() {
        let e = db.compute(index)?;
        if e.code.len() != 896 {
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
        "ftz"
    } else {
        "identity"
    };
    let bytes: &[u8] = if target.declares_f32_flush() {
        include_bytes!(concat!(
            env!("OUT_DIR"),
            "/radix_scatter_gfx103.identity.ftz.spv"
        ))
    } else {
        include_bytes!(concat!(
            env!("OUT_DIR"),
            "/radix_scatter_gfx103.identity.spv"
        ))
    };
    let candidate = spv::words(bytes);
    println!(
        "candidate radix_scatter_gfx103.{variant}: {} words, sha256={}",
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
    runner.place(&[(
        u64::from(BASE),
        vec![0u8; (WORDS * 4).next_multiple_of(65536)],
    )])?;
    let mapped = BASE as usize as *mut u32;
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

    let key_sets: Vec<Vec<u32>> = PATTERNS.iter().map(|&p| make_keys(p)).collect();
    let (mut cases, mut reference_checked) = (0, 0);
    for count in COUNTS {
        let (mut n, mut order_native, mut order_rerun) = (0, 0, 0);
        for (pattern, keys) in PATTERNS.iter().zip(&key_sets) {
            for variant in VARIANTS {
                let input = arena(keys, count, variant);
                let p = push(variant.2);
                let control_out = run(&runner, ctl, &p, mapped, &input)?;
                let native_out = run(&runner, nat, &p, mapped, &input)?;
                let rerun_out = run(&runner, ctl, &p, mapped, &input)?;
                let label = format!(
                    "count={count} pattern={pattern:?} add_tid(src,cnt)=({},{}) word6={}",
                    variant.0, variant.1, variant.2
                );
                let s = compare(
                    &label,
                    &input,
                    keys,
                    count,
                    variant.0,
                    &control_out,
                    &native_out,
                    &rerun_out,
                );
                n += 1;
                order_native += s.order_native;
                order_rerun += s.order_rerun;
                reference_checked += usize::from(s.reference);
            }
        }
        cases += n;
        println!(
            "count={count:>5}: {n:>2} cases pass | order-only diffs native vs translator {order_native}, translator vs rerun {order_rerun}"
        );
    }
    println!(
        "parity: {cases} cases; histogram/offsets exact and bucket multisets equal in all; input-key reference checked in {reference_checked}"
    );

    println!(
        "order: equal high bytes race on atomic slots, so buckets compare as multisets; histogram and offsets compare exactly"
    );

    if !parity_only {
        println!(
            "timing: {BLOCKS} alternating blocks per shape, translator (old) vs native (new); A/A = translator vs a second translator pipeline; floor = p95 of |A/A - 1|"
        );
        let ctl2 = create(&control)?;
        for (name, count, pattern) in SHAPES {
            let input = arena(&make_keys(pattern), count, (false, false, 0));
            let p = push(0);
            for _ in 0..16 {
                time(&runner, ctl, &p, mapped, &input)?;
                time(&runner, nat, &p, mapped, &input)?;
                time(&runner, ctl2, &p, mapped, &input)?;
            }
            let (mut old, mut new, mut ratio, mut floor) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for block in 0..BLOCKS {
                let (t_old, t_new) = if block % 2 == 0 {
                    let a = time(&runner, ctl, &p, mapped, &input)?;
                    (a, time(&runner, nat, &p, mapped, &input)?)
                } else {
                    let b = time(&runner, nat, &p, mapped, &input)?;
                    (time(&runner, ctl, &p, mapped, &input)?, b)
                };
                let (aa1, aa2) = if block % 2 == 0 {
                    let a = time(&runner, ctl, &p, mapped, &input)?;
                    (a, time(&runner, ctl2, &p, mapped, &input)?)
                } else {
                    let b = time(&runner, ctl2, &p, mapped, &input)?;
                    (time(&runner, ctl, &p, mapped, &input)?, b)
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
                "{name:<18} n={count:<5} translator={:9.3}us native={:9.3}us | paired native/translator {med:+7.2}% IQR[{q25:+.2}, {q75:+.2}] | A/A |d| median {floor_med:.2}% p95 {floor_p95:.2}% | {verdict}",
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
