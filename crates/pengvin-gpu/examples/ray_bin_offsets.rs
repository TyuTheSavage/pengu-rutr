//! GFX10.3, GFX11, GFX12 and paired NVIDIA ray-bin offsets replay.
//! Compare the selected native module with the direct translation.
//! Run with TITLE_DIR --expect-selected --parity-only; add --candidate-first
//! to reverse creation order.
//! Omit --parity-only for synthetic GPU timings.
//! On GFX12, --compare-serial measures the selected kernel against the old native kernel instead.
//! --expect-selected also verifies the production callback.
//! --fallback-off and --fallback-software-buffers check translated fallback in
//! separate processes because the backend translation target is fixed once.
#[path = "../src/d3d12x/native/ray_bin_offsets.rs"]
mod matcher;

#[path = "rebased/arena.rs"]
mod arena;
#[path = "support/export.rs"]
mod export;
use export::spv;
use pengvin_gpu::d3d12x::shipped;

use pengvin_gpu::{
    d3d12x::{encode_typed_buffer_vsharp, precompile},
    vk::{VkContext, VkError, ffi::*, harness::Runner},
};
use pengvin_shader::{
    Addresses, Descriptors, HostGfx, ShaderOptions, Target, Wave64, fspx_compute_slices,
    spirv::table_cbv_resources, translate_gfx10_to_spirv,
};
use std::path::Path;

const SHIPPED_ROOTS: &[u8] = include_bytes!("../../../first-uses/native-roots.bin");

const CONSTANTS: usize = 64;
const COUNTER: usize = 256;
const COUNTS: usize = 512;
const OFFSETS: usize = 2048;
const JOBS: usize = 3584;
const SENTINEL: u32 = 0xcccc_cccc;
const ARENA: usize = 128 * 1024;
const TILE_COUNTS: [usize; 22] = [
    0, 1, 2, 15, 16, 17, 31, 32, 33, 34, 47, 48, 49, 63, 64, 65, 95, 96, 97, 127, 128, 129,
];

const CONSUMER_TILES: usize = 6;
const CONSUMER_PAGE: usize = 4 * 32768;
const CONSUMER_TABLE: usize = ARENA / 4;
const CONSUMER_AUX: usize = CONSUMER_TABLE + 64;
const CONSUMER_PROBES: usize = CONSUMER_AUX + 64;
const CONSUMER_CLASSES: usize = CONSUMER_PROBES + 32;
const CONSUMER_COORDS: usize = CONSUMER_CLASSES + CONSUMER_TILES * 128 + 16;
const CONSUMER_BYTES: usize =
    ((CONSUMER_COORDS + CONSUMER_TILES * CONSUMER_PAGE + 16) * 4).next_multiple_of(65536);

fn ptr(base: u32, i: usize) -> u32 {
    base + 4 * i as u32
}

fn typed(base: u32, at: usize, len: usize) -> [u32; 4] {
    encode_typed_buffer_vsharp(ptr(base, at).into(), len as u32, 4, 42, 0x1688)
}

fn fixture(base: u32, tiles: usize, case: usize) -> Vec<u32> {
    let mut m = vec![SENTINEL; ARENA / 4];
    m[..4].copy_from_slice(&typed(base, COUNTS, tiles * 8));
    m[8..12].copy_from_slice(&typed(
        base,
        JOBS,
        if case == 11 && tiles <= 64 { 9 } else { 4096 },
    ));
    m[16..20].copy_from_slice(&[ptr(base, COUNTER), 0, 4, 0x3101_4fac]);
    m[24..28].copy_from_slice(&typed(base, OFFSETS, tiles * 8));
    m[32..36].copy_from_slice(&[ptr(base, CONSTANTS), 0x10_0000, 32, 0x2_403c]);
    m[CONSTANTS + 36] = tiles as u32;
    m[CONSTANTS + 37] = 1;
    m[CONSTANTS + 125] = if case == 12 { 4095 } else { 1 };
    m[COUNTER] = 7;

    for i in 0..tiles * 8 {
        let lane = i / 8 % 64;
        m[COUNTS + i] = match case {
            0 => 0,
            1 => 1,
            2 => 32,
            3 => 33,
            4..=8 if !matches!(lane, 31 | 32) => 0,
            9 if lane != 63 => 0,
            10 => {
                if i == 0 {
                    32768
                } else {
                    0
                }
            }
            _ => [0, 1, 31, 32, 33, 63, 64, 65][(i % 8 + i / 8 + case) % 8],
        };
    }
    if case >= 14 {
        m[10] = 24624;
        m[18] = 32;
        m[34] = 34;
        m[CONSTANTS + 36] = 3;
        m[CONSTANTS + 37] = 2;
        m[CONSTANTS + 125] = 4;
        m[COUNTER] = if case == 14 { 0 } else { 7 };
        fill_bins(&mut m, 6, case);
    }
    if case == 13 && tiles != 0 {
        m[2] -= 3;
        m[26] -= 1;
    }
    m
}

fn fill_bins(m: &mut [u32], tiles: usize, case: usize) {
    for tile in 0..tiles {
        let at = COUNTS + tile * 8;
        let bins = &mut m[at..at + 8];
        match case {
            14 => bins.fill(16384),
            15 => {
                bins.fill(0);
                bins[tile % 8] = 131072;
            }
            16 => bins.copy_from_slice(&[0, 1, 31, 32, 33, 1023, 2049, 127903]),
            17 => bins.copy_from_slice(&[991, 992, 993, 2015, 2016, 2017, 2048, 2049]),
            18 => bins.copy_from_slice(&[0, 1, 31, 32, 33, 63, 64, 65]),
            19 if tile == 0 => bins[0] = 32768,
            19 | 20 => (),
            21 => bins[7] = 131072,
            _ => unreachable!(),
        }
    }
}

fn check(mut expected: Vec<u32>, actual: &[u32], tiles: usize) {
    let mut groups = Vec::new();
    for start in (0..tiles).step_by(64) {
        let mut bins: [Vec<u32>; 8] = Default::default();
        for tile in start..tiles.min(start + 64) {
            let page = (tile as u32 * expected[CONSTANTS + 125]) << 15;
            let mut offset = 0;
            for (bin, jobs) in bins.iter_mut().enumerate() {
                let i = tile * 8 + bin;
                if i < expected[26] as usize {
                    expected[OFFSETS + i] = offset;
                }
                if i < expected[2] as usize {
                    let rays = expected[COUNTS + i];
                    for j in (0..rays).step_by(32) {
                        let ray = (page + offset + j) & 0x07ff_ffff;
                        jobs.push(ray | ((rays - j).min(32) << 27));
                    }
                    offset += rays;
                }
            }
        }
        groups.push(bins.into_iter().filter(|v| !v.is_empty()).peekable());
    }
    let mut next = expected[COUNTER] as usize;
    while groups.iter_mut().any(|g| g.peek().is_some()) {
        let mut possible = groups.iter_mut().filter_map(|g| {
            let job = *g.peek()?.first()?;
            (next >= expected[10] as usize || actual[JOBS + next] == job).then_some(g)
        });
        let group = possible
            .next()
            .unwrap_or_else(|| panic!("no group can emit job {next} ({:#x})", actual[JOBS + next]));
        assert!(possible.next().is_none(), "ambiguous fixture at job {next}");
        for job in group.next().unwrap() {
            if next < expected[10] as usize {
                expected[JOBS + next] = job;
            }
            next += 1;
        }
    }
    expected[COUNTER] = next as u32;
    if let Some(i) = expected.iter().zip(actual).position(|(a, b)| a != b) {
        panic!(
            "word {i}: expected {:#x}, got {:#x}",
            expected[i], actual[i]
        );
    }
}

fn diff_count(a: &[u32], b: &[u32]) -> (usize, Option<(usize, u32, u32)>) {
    let mut n = 0usize;
    let mut first = None;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        if x != y {
            if first.is_none() {
                first = Some((i, x, y));
            }
            n += 1;
        }
    }
    (n, first)
}

fn run(
    runner: &Runner,
    set: Option<VkDescriptorSet>,
    pipe: VkPipeline,
    push: &[u32; 64],
    groups: [u32; 3],
    mapped: *mut u32,
    data: &mut [u32],
) {
    unsafe {
        mapped.copy_from_nonoverlapping(data.as_ptr(), data.len());
    }
    match set {
        Some(set) => runner.dispatch_title_readback(pipe, push, groups, set),
        None => runner.dispatch_title(pipe, push, groups),
    }
    .unwrap();
    unsafe {
        mapped.copy_to_nonoverlapping(data.as_mut_ptr(), data.len());
    }
}

fn exercise_consumer(
    base: u32,
    dense: bool,
    mut dispatch: impl FnMut(bool, &[u32; 64], u32, &mut [u32]),
) {
    let ptr = |i: usize| ptr(base, i);
    let typed = |at, len| typed(base, at, len);
    let mut buffer = fixture(base, CONSUMER_TILES, 14);
    buffer.resize(CONSUMER_BYTES / 4, SENTINEL);
    buffer[CONSTANTS + 18] = 16;
    let mut coords: [Vec<u32>; CONSUMER_TILES * 8] = std::array::from_fn(|_| Vec::new());
    for tile in 0..CONSUMER_TILES {
        let x = tile % 3 * 256 + 5;
        let y = tile / 3 * 256 + 9;
        buffer[CONSUMER_PROBES + 3 * tile] = (x | (y << 13)) as u32;
        buffer[CONSUMER_PROBES + 3 * tile + 1] = 1.0f32.to_bits();
        for ray in 0..128 {
            let bin = if dense {
                match ray {
                    0..=64 => 1,
                    65..=95 => 3,
                    96..=126 => 6,
                    _ => 7,
                }
            } else if ray % 16 == tile {
                ray / 16
            } else {
                buffer[CONSUMER_CLASSES + tile * 128 + ray] = u32::MAX;
                continue;
            };
            buffer[CONSUMER_CLASSES + tile * 128 + ray] = (bin as u32) << 26;
            coords[tile * 8 + bin].push((tile | ray << 16) as u32);
        }
    }
    for (i, bin) in coords.iter().enumerate() {
        buffer[COUNTS + i] = bin.len() as u32;
    }
    let mut push = [0; 64];
    push[5] = base;
    let input = buffer.clone();
    dispatch(false, &push, 1, &mut buffer);
    check(input, &buffer, CONSUMER_TILES);

    buffer[COUNTS..COUNTS + CONSUMER_TILES * 8].fill(0);
    buffer[CONSUMER_TABLE..CONSUMER_TABLE + 4].copy_from_slice(&typed(OFFSETS, CONSUMER_TILES * 8));
    buffer[CONSUMER_TABLE + 16..CONSUMER_TABLE + 20].copy_from_slice(&[
        ptr(CONSUMER_PROBES),
        12 << 16,
        CONSUMER_TILES as u32,
        0x1101_4fac,
    ]);
    buffer[CONSUMER_TABLE + 24..CONSUMER_TABLE + 28]
        .copy_from_slice(&typed(CONSUMER_COORDS, CONSUMER_TILES * CONSUMER_PAGE));
    buffer[CONSUMER_TABLE + 32..CONSUMER_TABLE + 36]
        .copy_from_slice(&typed(COUNTS, CONSUMER_TILES * 8));
    buffer[CONSUMER_TABLE + 48..CONSUMER_TABLE + 52].copy_from_slice(&[
        ptr(CONSTANTS),
        16 << 16,
        34,
        0x0002_403c,
    ]);
    buffer[CONSUMER_AUX + 56..CONSUMER_AUX + 60]
        .copy_from_slice(&typed(CONSUMER_CLASSES, CONSUMER_TILES * 128));
    push[4] = ptr(CONSUMER_AUX);
    push[5] = ptr(CONSUMER_TABLE);
    let mut expected = buffer.clone();
    dispatch(true, &push, (CONSUMER_TILES * 4) as u32, &mut buffer);

    for (i, mut bin) in coords.into_iter().enumerate() {
        let start = CONSUMER_COORDS + (i / 8) * CONSUMER_PAGE + expected[OFFSETS + i] as usize;
        expected[COUNTS + i] = bin.len() as u32;
        for j in start..start + bin.len() {
            let at = bin.iter().position(|v| *v == buffer[j]).unwrap_or_else(|| {
                panic!(
                    "unexpected packed coordinate {:#x} at word {j} in bin {i}",
                    buffer[j]
                )
            });
            expected[j] = bin.swap_remove(at);
        }
    }
    if let Some(i) = expected.iter().zip(&buffer).position(|(a, b)| a != b) {
        panic!(
            "consumer at word {i}: expected {:#x}, got {:#x}",
            expected[i], buffer[i]
        );
    }
    println!(
        "  consumer dense={dense}: {} ordered jobs, all coordinates and counts exact",
        buffer[COUNTER]
    );
}

fn median_p95(mut vals: Vec<f64>) -> (f64, f64) {
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    let median = if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    };
    let idx = (((n as f64) - 1.0) * 0.95).round() as usize;
    (median, vals[idx.min(n - 1)])
}

const TIMING_SHAPES: [(&str, usize); 5] = [
    ("dense_uniform_16384", 14usize),
    ("dense_diag_131072", 15usize),
    ("dense_skewed_127903", 16usize),
    ("dense_moderate_2049", 17usize),
    ("light_3x2_sparse", 18usize),
];

// Runner::time_title cannot bind the rebased arena at set 0.
fn time_rebased(
    ctx: &VkContext,
    memory: &arena::Arena,
    push: &[u32; 64],
    candidate: VkPipeline,
    control: VkPipeline,
) -> Result<(), VkError> {
    let queue = ctx.compute_queue();
    let bits = ctx.timestamp_bits(queue.family());
    assert!(bits > 0, "compute timestamps unavailable");
    let mask = u64::MAX >> (64 - bits);
    let range = VkPushConstantRange {
        stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
        offset: 0,
        size: 256,
    };
    let layout = ctx.pipeline_layout(&[memory.layout], &[range])?;
    let info = VkQueryPoolCreateInfo {
        sType: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        queryType: VK_QUERY_TYPE_TIMESTAMP,
        queryCount: 2,
        pipelineStatistics: 0,
    };
    let mut pool = VK_NULL_HANDLE;
    let dev = &ctx.dev;
    VkError::check("vkCreateQueryPool", unsafe {
        (dev.create_query_pool)(ctx.device, &info, std::ptr::null(), &mut pool)
    })?;
    let sample = |pipe, input: &[u32]| -> Result<f64, VkError> {
        unsafe {
            let mapped = memory.mapped().add(push[5] as usize).cast::<u32>();
            mapped.copy_from_nonoverlapping(input.as_ptr(), input.len());
        }
        ctx.submit_one_shot(queue, |cmd| {
            unsafe {
                (dev.cmd_reset_query_pool)(cmd, pool, 0, 2);
                (dev.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                (dev.cmd_bind_descriptor_sets)(
                    cmd,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    layout.raw,
                    0,
                    1,
                    &memory.set,
                    0,
                    std::ptr::null(),
                );
                (dev.cmd_push_constants)(
                    cmd,
                    layout.raw,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    256,
                    push.as_ptr().cast(),
                );
                (dev.cmd_write_timestamp2)(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool, 0);
                (dev.cmd_dispatch)(cmd, 1, 1, 1);
                (dev.cmd_write_timestamp2)(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, pool, 1);
            }
            Ok(())
        })?;
        let mut ts = [0u64; 2];
        VkError::check("vkGetQueryPoolResults", unsafe {
            (dev.get_query_pool_results)(
                ctx.device,
                pool,
                0,
                2,
                16,
                ts.as_mut_ptr().cast(),
                8,
                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
            )
        })?;
        Ok((ts[1].wrapping_sub(ts[0]) & mask) as f64
            * f64::from(ctx.properties.limits.timestamp_period)
            * 1e-3)
    };
    let result = TIMING_SHAPES.into_iter().try_for_each(|(shape, case)| {
        let input = fixture(push[5], 6, case);
        let mut samples = [Vec::new(), Vec::new()];
        for i in 0..72 {
            for (times, pipe) in samples.iter_mut().zip([candidate, control]) {
                let us = sample(pipe, &input)?;
                if i >= 8 {
                    times.push(us);
                }
            }
        }
        let [(native, native_tail), (translated, translated_tail)] = samples.map(median_p95);
        println!(
            "{shape}: native={native:.3}us (p95={native_tail:.3}) translated={translated:.3}us (p95={translated_tail:.3})"
        );
        Ok(())
    });
    unsafe { (dev.destroy_query_pool)(ctx.device, pool, std::ptr::null()) };
    result
}

fn compare_serial(
    runner: &Runner,
    candidate: VkPipeline,
    serial: VkPipeline,
    push: &[u32; 64],
    mapped: *mut u32,
) {
    let base = push[5];
    let dispatch = |pipe, input: &[u32]| {
        let mut out = input.to_vec();
        run(runner, None, pipe, push, [1, 1, 1], mapped, &mut out);
        out
    };
    let shapes = [
        "uniform",
        "diagonal",
        "skewed",
        "moderate",
        "sparse",
        "populated",
        "empty",
        "all_in_one_bin",
    ];
    let mut pairs = 0;
    for tiles in [1, 6, 8, 15, 24, 32, 54, 60, 64] {
        for (case, distribution) in shapes.iter().enumerate() {
            // Reserve enough room for four pages per tile plus partial jobs and guards.
            let mut input = fixture(base, tiles, 0);
            let jobs = 4096 * tiles + 512;
            input.resize(JOBS + jobs + 16, SENTINEL);
            assert!(4 * input.len() <= CONSUMER_BYTES);
            input[10] = jobs as u32;
            input[18] = 32;
            input[34] = 34;
            input[CONSTANTS + 125] = 4;
            fill_bins(&mut input, tiles, case + 14);

            let measure = |pipe| {
                let out = dispatch(pipe, &input);
                check(input.clone(), &out, tiles);
                let time = || {
                    unsafe {
                        mapped.copy_from_nonoverlapping(input.as_ptr(), input.len());
                    }
                    runner.time_title(pipe, push, [1, 1, 1], 0, 1).unwrap()[0] * 1e-3
                };
                for _ in 0..16 {
                    time();
                }
                let (median, tail) = median_p95((0..128).map(|_| time()).collect());
                (out, median, tail)
            };
            let (new, after, tail) = measure(candidate);
            let (old, before, previous_tail) = measure(serial);
            assert_eq!(diff_count(&new, &old).0, 0, "{tiles} {distribution}");
            println!("{tiles},{distribution},{before:.3},{after:.3},{previous_tail:.3},{tail:.3}");
            pairs += 1;
        }
    }
    // A short counter makes different bins write the same job slots.
    for bytes in 0..4 {
        for tiles in [1, 6, 36, 64] {
            let mut input = fixture(base, tiles, 3);
            input[18] = bytes;
            let new = dispatch(candidate, &input);
            let old = dispatch(serial, &input);
            assert_eq!(diff_count(&new, &old).0, 0, "counter {bytes} tiles {tiles}");
        }
    }
    println!("PASS {pairs} serial pairs and 16 short counter checks");
}

fn verify_matcher(code: &[u8], opts: &ShaderOptions) {
    use pengvin_shader::{ResourceType, RootType};
    assert!(matcher::matches(code, opts));
    let mutations: &[(&str, fn(&mut ShaderOptions))] = &[
        ("architecture", |o| {
            o.target.nvidia_shapes = !o.target.nvidia_shapes
        }),
        ("descriptors", |o| {
            o.target.descriptors = match o.target.descriptors {
                Descriptors::Raw => Descriptors::Indexed,
                Descriptors::Indexed => Descriptors::Raw,
            }
        }),
        ("addresses", |o| {
            o.target.addresses = match o.target.addresses {
                Addresses::Identity => Addresses::Rebased,
                Addresses::Rebased | Addresses::Direct => Addresses::Identity,
            }
        }),
        ("wave implementation", |o| {
            o.target.wave64 = match o.target.wave64 {
                Wave64::Native => Wave64::Paired,
                Wave64::Paired => Wave64::Native,
            }
        }),
        ("wave width", |o| o.wave64 = false),
        ("workgroup", |o| o.workgroup_size[0] = 32),
        ("VGPRs", |o| o.vgprs += 1),
        ("float mode", |o| o.float_mode ^= 1),
        ("resource register", |o| o.compute_rsrc2 ^= 1),
        ("SGPR count", |o| o.user_sgpr_count += 1),
        ("SGPR base", |o| o.user_sgpr_base += 1),
        ("LDS", |o| o.lds_bytes = 4),
        ("scratch", |o| o.scratch_bytes = 4),
        ("vertex extents", |o| o.vertex_buffer_extents.0 = true),
        ("missing CBV", |o| o.table_cbvs = vec![].into()),
    ];
    for (label, mutate) in mutations {
        let mut changed = opts.clone();
        mutate(&mut changed);
        assert!(!matcher::matches(code, &changed), "accepted {label}");
    }
    if !opts.target.nvidia_shapes {
        let mut changed = opts.clone();
        changed.target.gfx = HostGfx::Gfx11;
        changed.target.gfx11_native_buffers = false;
        assert!(
            !matcher::matches(code, &changed),
            "accepted without native buffers"
        );
    }
    for field in 0..8 {
        let mut changed = opts.clone();
        let mut grid = opts.table_cbvs.0[0];
        match field {
            0 => grid.kind = ResourceType::Srv,
            1 => grid.root = RootType::Descriptor,
            2 => grid.table_offset_dwords += 1,
            3 => grid.lower_bound += 1,
            4 => grid.stride += 1,
            5 => grid.dwords += 1,
            6 => grid.user_data += 1,
            7 => grid.slot += 1,
            _ => unreachable!(),
        }
        changed.table_cbvs = vec![grid].into();
        assert!(
            !matcher::matches(code, &changed),
            "accepted CBV field {field}"
        );
    }
    let mut changed = code.to_vec();
    changed[0] ^= 1;
    assert!(!matcher::matches(&changed, opts));
    assert!(!matcher::matches(&code[..code.len() - 1], opts));
    println!(
        "matcher: real program accepted; ABI/target mutations, changed code and length rejected"
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const USAGE: &str = "usage: ray_bin_offsets TITLE_DIR [--parity-only | --compare-serial] \
        [--candidate-first] [--expect-selected | --fallback-off | --fallback-software-buffers]";
    let args = std::env::args().skip(1);
    let mut title_dir_str: Option<String> = None;
    let mut serial = false;
    let mut parity_only = false;
    let mut candidate_first = false;
    let mut expect_selected = false;
    let mut fallback: Option<(&str, fn(&mut Target))> = None;
    for arg in args {
        match arg.as_str() {
            "--compare-serial" => {
                serial = true;
                expect_selected = true;
                candidate_first = true;
            }
            "--parity-only" => parity_only = true,
            "--candidate-first" => candidate_first = true,
            "--expect-selected" => expect_selected = true,
            "--fallback-off" => fallback = Some(("fast shaders off", |t| t.fast_shaders = false)),
            "--fallback-software-buffers" => {
                fallback = Some(("native buffers unavailable", |t| {
                    t.gfx11_native_buffers = false
                }))
            }
            _ if title_dir_str.is_none() => title_dir_str = Some(arg),
            _ => return Err(format!("unexpected argument: {arg} ({USAGE})").into()),
        }
    }
    let title_dir_str = title_dir_str.ok_or(USAGE)?;
    let title_dir = Path::new(&title_dir_str);

    let db = shipped::Shipped::open(title_dir)?;
    let e = db.compute(473)?;
    let code_sha = spv::sha256(e.code);
    println!("compute:473 code_bytes={} sha256={code_sha}", e.code.len());

    let flags = export::root_flags(SHIPPED_ROOTS, e.source(), "compute:473")?;
    let prog = fspx_compute_slices(e.packet, e.hash, e.code, e.meta, flags)?;
    let patched = prog.patched_code();
    let base_opts = ShaderOptions::from_native(&prog);
    println!(
        "compute:473 root_flags={flags:?} patched_len={} patched_sha256={} wave64={} vgprs={} float_mode={:#x} rsrc2={:#x} user_sgprs={} lds={} workgroup={:?} table_cbvs={:?}",
        patched.len(),
        spv::sha256(&patched),
        prog.wave64,
        prog.vgprs,
        prog.float_mode,
        base_opts.compute_rsrc2,
        base_opts.user_sgpr_count,
        base_opts.lds_bytes,
        base_opts.workgroup_size,
        table_cbv_resources(&prog.used)
    );

    let ctx = VkContext::global()?;
    let mut target = ctx.host().shader_target().ok_or("no host target")?;
    println!(
        "Device: {} | target={target:?} | ts_period={}ns",
        ctx.device_name, ctx.properties.limits.timestamp_period
    );
    let nvidia = target.nvidia_shapes;
    assert!(
        (nvidia
            && target.addresses == Addresses::Rebased
            && target.descriptors == Descriptors::Indexed
            && target.wave64 == Wave64::Paired)
            || (!nvidia
                && target.native_lanes()
                && (target.gfx == HostGfx::Gfx10_3
                    || target.gfx == HostGfx::Gfx12
                    || target.gfx == HostGfx::Gfx11 && target.gfx11_native_buffers)),
        "requires GFX10.3, GFX11 or GFX12 with native buffers, or paired NVIDIA"
    );
    if serial && (nvidia || target.gfx != HostGfx::Gfx12 || fallback.is_some() || parity_only) {
        return Err("--compare-serial requires GFX12 without fallback or parity-only".into());
    }
    if let Some((label, disable)) = fallback {
        if label == "native buffers unavailable" && (nvidia || target.gfx != HostGfx::Gfx11) {
            return Err("software buffers apply to GFX11".into());
        }
        disable(&mut target);
    }
    precompile::translate_for(target);

    let opts = ShaderOptions {
        target,
        table_cbvs: table_cbv_resources(&prog.used).into(),
        ..base_opts
    };
    if fallback.is_none() {
        verify_matcher(&patched, &opts);
    }
    assert_eq!(pengvin_shader::spirv::program_id(&patched), 0xdfd3007e);
    let mut sibling_indices = Vec::new();
    for index in 0..db.compute_count() {
        let entry = db.compute(index)?;
        if pengvin_shader::spirv::program_id(entry.code) == 0x0a129c54 {
            assert!(!matcher::matches(entry.code, &opts));
            sibling_indices.push(index);
        }
    }
    assert!(
        !sibling_indices.is_empty(),
        "same-name sibling missing from catalogue"
    );
    println!("sibling 0a129c54 rejected at compute indices {sibling_indices:?}");
    let control = translate_gfx10_to_spirv(&patched, &opts)?.words;

    let original = include_bytes!(concat!(
        env!("OUT_DIR"),
        "/ray_bin_offsets.identity.native.spv"
    ));
    let bytes: &[u8] = if nvidia {
        include_bytes!(concat!(
            env!("OUT_DIR"),
            "/ray_bin_offsets_nvidia.rebased.paired.spv"
        ))
    } else if target.gfx == HostGfx::Gfx12 {
        include_bytes!(concat!(
            env!("OUT_DIR"),
            "/ray_bin_offsets_gfx12.identity.native.spv"
        ))
    } else if target.gfx == HostGfx::Gfx10_3 {
        include_bytes!(concat!(
            env!("OUT_DIR"),
            "/ray_bin_offsets_gfx103.identity.native.spv"
        ))
    } else {
        original
    };
    let candidate = spv::words(bytes);
    let request = |index: usize| -> Result<Vec<u32>, Box<dyn std::error::Error>> {
        let mut words = Vec::new();
        let skipped =
            precompile::translation_requests_asked(title_dir, &[], &[index], |named, _, tr| {
                println!(
                    "Production request {index}: {} program={:?}",
                    named.what, named.native
                );
                words = tr().1;
            })?;
        assert!(
            skipped.is_empty() && !words.is_empty(),
            "{index} export failed: {skipped:?}"
        );
        Ok(words)
    };
    let selected = request(473)?;

    assert_eq!(
        &selected,
        if expect_selected && fallback.is_none() {
            &candidate
        } else {
            &control
        },
        "unexpected production selection"
    );
    println!("production_selected_candidate={}", selected == candidate);

    let skipped_siblings = precompile::translation_requests_asked(
        title_dir,
        &[],
        &sibling_indices,
        |named, _, tr| {
            assert_ne!(tr().1, candidate, "sibling selected S27 module");
            println!("sibling fallback: {}", named.what);
        },
    )?;
    assert!(skipped_siblings.is_empty(), "{skipped_siblings:?}");
    if let Some((label, _)) = fallback {
        assert_ne!(selected, candidate);
        println!("production fallback verified against direct translation: {label}");
        return Ok(());
    }

    let consumer_spv = request(502)?;
    println!(
        "control  (direct translator): {} words, sha256={}",
        control.len(),
        spv::sha256(&spv::bytes(&control))
    );
    println!(
        "candidate (native module)  : {} words, sha256={}",
        candidate.len(),
        spv::sha256(&spv::bytes(&candidate))
    );
    assert_ne!(control, candidate, "ERROR: candidate equals control (A/A)!");

    let base: u32 = if nvidia { 0x1_0000 } else { 0x2000_0000 };
    let memory = if nvidia {
        Some(arena::Arena::new(
            ctx,
            &[],
            u64::from(base) + CONSUMER_BYTES as u64,
            VK_SHADER_STAGE_COMPUTE_BIT,
            &[],
        )?)
    } else {
        None
    };
    let set = memory.as_ref().map(|m| m.set);
    let (runner, mapped) = if let Some(m) = &memory {
        let runner = Runner::with_set_layouts(ctx, &[m.layout])?;
        (runner, unsafe {
            m.mapped().add(base as usize).cast::<u32>()
        })
    } else {
        let runner = Runner::new(ctx)?;
        runner.declare((4 << 20, 1 << 37))?;
        runner.place(&[(u64::from(base), vec![0; CONSUMER_BYTES])])?;
        (runner, base as *mut u32)
    };
    let mut push = [0u32; 64];
    push[5] = base;

    println!(
        "creation_order={}",
        if candidate_first {
            "candidate-first"
        } else {
            "translator-first"
        }
    );
    let create = |words: &[u32], wave64| runner.pipeline_for_target(words, wave64, &target);
    if serial {
        let baseline = spv::words(original);
        assert_ne!(candidate, baseline);
        let new = create(&candidate, true)?;
        let old = create(&baseline, true)?;
        println!("baseline kernel {}", spv::sha256(original));
        println!("tiles,shape,old_median_us,new_median_us,old_p95_us,new_p95_us");
        compare_serial(&runner, new, old, &push, mapped);
        runner.destroy(new);
        runner.destroy(old);
        return Ok(());
    }
    let (pipe_a, pipe_b) = if candidate_first {
        let b = create(&candidate, true)?;
        (create(&control, true)?, b)
    } else {
        let a = create(&control, true)?;
        (a, create(&candidate, true)?)
    };
    let pipe_consumer = create(&consumer_spv, false)?;
    let both = |input: &[u32], tiles: usize| {
        [pipe_a, pipe_b].map(|pipe| {
            let mut out = input.to_vec();
            run(
                &runner,
                set,
                pipe,
                &push,
                [tiles as u32 / 64 + 1, 1, 1],
                mapped,
                &mut out,
            );
            out
        })
    };

    // 1) All three 8/7/9 typed descriptor checks from #2535 comments 7707342337 / 7709294987 / 7709825676
    println!("\n=== 1. Typed descriptor 8/7/9 checks (full 128 KiB arena) ===");
    let mut saved_879: Vec<[Vec<u32>; 2]> = Vec::new();
    for (word, want_cnt) in [
        (0x1101_4204u32, 8u32),
        (0x1101_4200u32, 7u32),
        (0x3101_4204u32, 9u32),
    ] {
        let mut input = fixture(base, 1, 0);
        input[2] = 4;
        input[3] = word;
        input[COUNTS + 1] = 1;
        input[COUNTS + 4] = 1;
        let [out_a, out_b] = both(&input, 1);
        let (diffs, first) = diff_count(&out_a, &out_b);
        println!(
            "  w3={word:#010x}: counter A={}/B={} (want {want_cnt}), offsets[5]={}/{}, jobs[7]={:#x}/{:#x}, jobs[8]={:#x}/{:#x}, diffs={diffs} {first:?}",
            out_a[COUNTER],
            out_b[COUNTER],
            out_a[OFFSETS + 5],
            out_b[OFFSETS + 5],
            out_a[JOBS + 7],
            out_b[JOBS + 7],
            out_a[JOBS + 8],
            out_b[JOBS + 8],
        );
        assert_eq!(out_a[COUNTER], want_cnt, "translator counter mismatch");
        assert_eq!(out_b[COUNTER], want_cnt, "candidate counter mismatch");
        assert_eq!(diffs, 0, "8/7/9 arena mismatch for {word:#010x}");
        saved_879.push([out_a, out_b]);
    }
    // Negative controls on comparator + 8/7/9 sensitivity (includes descriptor word input[3])
    let (d_zero, _) = diff_count(&saved_879[0][0], &saved_879[1][0]);
    let (d_mode3, _) = diff_count(&saved_879[0][0], &saved_879[2][0]);
    let mut perturbed = saved_879[0][1].clone();
    perturbed[JOBS + 7] ^= 1;
    let (d_flip, _) = diff_count(&saved_879[0][0], &perturbed);
    println!(
        "  negative controls: mode1_X vs mode1_zero={d_zero} dwords (8 output + 1 desc), mode1_X vs mode3_X={d_mode3} dwords (5 output + 1 desc), 1-bit flip={d_flip} dwords"
    );
    assert_eq!(d_zero, 9);
    assert_eq!(d_mode3, 6);
    assert_eq!(d_flip, 1);

    // 2) Extended typed descriptor matrix: component mapping, ADD_TID_ENABLE, OOB modes, alignment, formats
    println!("\n=== 2. Extended typed descriptor matrix ===");
    let w3 = |mode: u32, fmt: u32, sel: u32| (mode << 28) | (1 << 24) | (fmt << 12) | 0x200 | sel;
    let tid = w3(1, 20, 4) | (1 << 23);
    let ext_cases: &[(&str, usize, u32, u32, u32, u32)] = &[
        // Component selectors on R32_UINT (fmt=20, 1-ch) with partial bounds (d.z=4) so both IB and OOB lanes run
        ("r32u_sel0_zero", 2, 0, 4, 4, w3(1, 20, 0)),
        ("r32u_sel1_const1_ib_oob", 2, 0, 4, 4, w3(1, 20, 1)),
        ("r32u_sel4_x", 2, 0, 4, 4, w3(1, 20, 4)),
        ("r32u_sel5_missing_y", 2, 0, 4, 4, w3(1, 20, 5)),
        ("r32u_sel6_missing_z", 2, 0, 4, 4, w3(1, 20, 6)),
        ("r32u_sel7_fillW_ib_oob", 2, 0, 4, 4, w3(1, 20, 7)),
        // ADD_TID_ENABLE (bit 23 = 1) across 1, 6, 33, 64 tiles
        ("add_tid_1tile", 1, 0, 4, 64, tid),
        ("add_tid_6tiles", 6, 0, 4, 64, tid),
        ("add_tid_33tiles_oob_cut", 33, 0, 4, 200, tid),
        ("add_tid_64tiles", 64, 0, 4, 512, tid),
        // OOB modes 0, 1, 2, 3 edge cases
        ("mode0_stride2_lt_4_disabled", 2, 0, 2, 16, w3(0, 20, 4)),
        ("mode0_stride4_enabled", 2, 0, 4, 5, w3(0, 20, 4)),
        ("mode1_rec0_disabled", 2, 0, 4, 0, w3(1, 20, 4)),
        ("mode2_rec0_disabled", 2, 0, 4, 0, w3(2, 20, 4)),
        ("mode2_rec1_unindexed", 2, 0, 4, 1, w3(2, 20, 4)),
        ("mode3_rec3_lt_4_disabled", 2, 0, 4, 3, w3(3, 20, 4)),
        ("mode3_rec4_unindexed", 2, 0, 4, 4, w3(3, 20, 4)),
        // Alignment, base bias, stride 0
        ("align_base_plus4_ok", 2, 4, 4, 10, w3(1, 20, 4)),
        ("align_base_plus2_misaligned_4b", 2, 2, 4, 10, w3(1, 20, 4)),
        ("align_stride2_misaligned_4b", 2, 0, 2, 10, w3(1, 20, 4)),
        ("stride0_repeat", 2, 4, 0, 10, w3(1, 20, 4)),
        // Invalid formats (0, 78, 127) with sel=1, 4, 7
        ("fmt0_sel4", 2, 0, 4, 16, w3(1, 0, 4)),
        ("fmt0_sel1", 2, 0, 4, 16, w3(1, 0, 1)),
        ("fmt0_sel7", 2, 0, 4, 16, w3(1, 0, 7)),
        ("fmt78_sel4", 2, 0, 4, 16, w3(1, 78, 4)),
        ("fmt127_sel7", 2, 0, 4, 16, w3(1, 127, 7)),
        // Valid multi-size / multi-channel / GFX10-only formats
        ("fmt5_r8u_stride1", 2, 0, 1, 12, w3(1, 5, 4)),
        ("fmt5_r8u_base_plus1", 2, 1, 1, 12, w3(1, 5, 4)),
        ("fmt11_r16u_stride2", 2, 0, 2, 12, w3(1, 11, 4)),
        ("fmt11_r16u_base_plus2", 2, 2, 2, 12, w3(1, 11, 4)),
        (
            "fmt11_r16u_base_plus1_misaligned",
            2,
            1,
            2,
            12,
            w3(1, 11, 4),
        ),
        ("fmt27_r16g16u_sel4_x", 2, 0, 4, 10, w3(1, 27, 4)),
        ("fmt27_r16g16u_sel5_y", 2, 0, 4, 10, w3(1, 27, 5)),
        ("fmt27_r16g16u_sel6_missing_z", 2, 0, 4, 10, w3(1, 27, 6)),
        ("fmt27_r16g16u_sel7_fillW", 2, 0, 4, 10, w3(1, 27, 7)),
        // GFX10-only integer formats (34 = 11_11_10_UINT 3-ch, 41 = 10_11_11_UINT 3-ch) + 48 (2_10_10_10_UINT 4-ch) + 62 (R32G32_UINT 2-ch)
        ("fmt34_gfx10only_3ch_sel4_x", 2, 0, 4, 10, w3(1, 34, 4)),
        ("fmt34_gfx10only_3ch_sel6_z", 2, 0, 4, 10, w3(1, 34, 6)),
        ("fmt34_gfx10only_3ch_sel7_fillW", 2, 0, 4, 10, w3(1, 34, 7)),
        ("fmt41_gfx10only_3ch_sel5_y", 2, 0, 4, 10, w3(1, 41, 5)),
        ("fmt41_gfx10only_3ch_sel7_fillW", 2, 0, 4, 10, w3(1, 41, 7)),
        ("fmt48_2_10_10_10u_4ch_sel7_w", 2, 0, 4, 10, w3(1, 48, 7)),
        ("fmt62_r32g32u_sel5_y", 2, 0, 8, 10, w3(1, 62, 5)),
        ("fmt62_r32g32u_sel7_fillW", 2, 0, 8, 10, w3(1, 62, 7)),
    ];
    // The rebased software path uses aligned R32_UINT loads. The raw path also
    // exercises the RADV format table and its rejection of misaligned views.
    let cases = ext_cases.iter().filter(|&&(_, _, bias, stride, _, word3)| {
        let disabled = (word3 >> 28) & 3 == 0 && stride < 4;
        !nvidia || (word3 >> 12) & 0x7f == 20 && (disabled || bias % 4 == 0 && stride % 4 == 0)
    });
    let mut checked = 0;
    for &(name, tiles, bias, stride, num_rec, word3) in cases {
        let mut input = fixture(base, tiles, 13);
        input[0] = ptr(base, COUNTS) + bias;
        input[1] = (stride & 0x3fff) << 16;
        input[2] = num_rec;
        input[3] = word3;
        // Put small nonzero values across COUNTS so all formats/lanes exercise distinct data
        for i in 0..512 {
            input[COUNTS + i] = if nvidia {
                [0, 1, 2, 3, 5, 31, 32, 33][i % 8]
            } else {
                [0, 1, 2, 3, 5, 0x0002_0001, 0x0102_0003, 33][i % 8]
            };
        }
        if matches!((word3 >> 12) & 0x7f, 34 | 41 | 48) {
            for i in 0..64 {
                input[COUNTS + i] = if i % 2 == 0 { 0x0040_0801 } else { 0x0080_1002 };
            }
        }
        let [out_a, out_b] = both(&input, tiles);
        let (diffs, first) = diff_count(&out_a, &out_b);
        if diffs != 0 {
            panic!(
                "EXT FAIL {name}: diffs={diffs}, first={first:?}, counter A={}/B={}",
                out_a[COUNTER], out_b[COUNTER]
            );
        }
        checked += 1;
    }
    println!("  extended typed descriptor matrix: {checked} exact (0 differing dwords)");

    // 3) All 312 regular fixtures (22 tile counts * 14 cases + 4 dense 3x2 shapes)
    println!("\n=== 3. Regular 312 fixtures (model + direct A vs B for single-group) ===");
    let boundaries = TILE_COUNTS
        .into_iter()
        .flat_map(|n| (0..14).map(move |case| (n, case)));
    let dense = (14..18).map(|case| (6, case));
    let mut total_312 = 0usize;
    let mut direct_single_group = 0usize;
    for (n, case) in boundaries.chain(dense) {
        let input = fixture(base, n, case);
        let [out_a, out_b] = both(&input, n);
        check(input.clone(), &out_a, n);
        check(input, &out_b, n);
        if n <= 64 {
            let (diffs, first) = diff_count(&out_a, &out_b);
            assert_eq!(
                diffs, 0,
                "single-group A vs B mismatch tiles={n} case={case}: {first:?}"
            );
            direct_single_group += 1;
        }
        total_312 += 1;
    }
    println!(
        "  regular fixtures: {total_312}/312 passed model on both arms ({direct_single_group} single-group direct A==B exact)"
    );

    if nvidia {
        // Lanes 0 and 31 own jobs in both halves. Cross the 32-job shuffle
        // stride and clip the last store without clipping its reservation.
        let mut input = fixture(base, 64, 0);
        for (tile, rays) in [(0, 1025), (31, 31), (32, 2049), (63, 33)] {
            input[COUNTS + tile * 8 + 7] = rays;
        }
        input[10] = 107;
        let [control, candidate] = both(&input, 64);
        check(input.clone(), &control, 64);
        check(input, &candidate, 64);

        // A short counter makes the upper half reuse job zero in the next bin.
        let mut input = fixture(base, 33, 0);
        input[18] = 3;
        input[COUNTS] = 33;
        input[COUNTS + 32 * 8 + 1] = 1;
        let [control, candidate] = both(&input, 33);
        assert_eq!(control[COUNTER], input[COUNTER]);
        assert_eq!(control[JOBS], (32 << 15) | (1 << 27));
        assert_eq!(diff_count(&control, &candidate).0, 0, "short counter");

        // The low address still points at a nonempty grid, but the CBV is outside the arena.
        let mut input = fixture(base, 1, 1);
        input[33] |= 1;
        for out in both(&input, 1) {
            assert_eq!(diff_count(&input, &out).0, 0, "grid outside the arena");
        }

        // Scaling this CBV's record count in 32 bits would hide the grid.
        let mut input = fixture(base, 33, 1);
        input[34] = 1 << 28;
        for out in both(&input, 33) {
            check(input.clone(), &out, 33);
        }
    }

    // 4) Both consumer chains on BOTH control and candidate
    println!("\n=== 4. Consumer chains (60c14790 GenerateRayBins, sparse + dense) ===");
    for (label, pipe) in [("translator", pipe_a), ("candidate", pipe_b)] {
        println!("  arm={label}:");
        for dense_mode in [false, true] {
            exercise_consumer(base, dense_mode, |next, args, x, data| {
                let active = if next { pipe_consumer } else { pipe };
                run(&runner, set, active, args, [x, 1, 1], mapped, data);
            });
        }
    }

    if parity_only {
        println!("\n(--parity-only: skipping Section 5 GPU timing)");
    } else if let Some(memory) = &memory {
        time_rebased(ctx, memory, &push, pipe_b, pipe_a)?;
    } else {
        // 5) Paired interleaved ABBA / BAAB + A/A GPU timing on GFX11
        println!(
            "\n=== 5. Paired interleaved ABBA/BAAB + A/A GPU timing (single dispatch, fresh reset) ==="
        );
        let blocks_per_order = 32usize;
        let mut total_dense_wins = 0usize;
        let mut total_dense_pairs = 0usize;
        let mut max_abs_aa_pct = 0.0f64;

        for (shape_name, case) in TIMING_SHAPES {
            let input = fixture(base, 6, case);
            let time = |pipe| {
                unsafe {
                    mapped.copy_from_nonoverlapping(input.as_ptr(), input.len());
                }
                runner.time_title(pipe, &push, [1, 1, 1], 0, 1).unwrap()[0] * 1e-3 // us
            };
            // Warm up both pipelines
            for _ in 0..8 {
                time(pipe_a);
                time(pipe_b);
            }
            for start in 0..2 {
                let mut orders = ["ABBA", "BAAB", "AAAA"];
                orders.swap(0, start);
                for ord_name in orders {
                    let mut a_meds = Vec::with_capacity(blocks_per_order);
                    let mut b_meds = Vec::with_capacity(blocks_per_order);
                    let mut wins = 0usize;
                    for block in 0..blocks_per_order {
                        let t: Vec<f64> = ord_name
                            .bytes()
                            .map(|arm| time(if arm == b'B' { pipe_b } else { pipe_a }))
                            .collect();
                        println!(
                            "sample,{shape_name},{start},{ord_name},{block},{:.6},{:.6},{:.6},{:.6}",
                            t[0], t[1], t[2], t[3]
                        );
                        let outer = 0.5 * (t[0] + t[3]);
                        let inner = 0.5 * (t[1] + t[2]);
                        let (ta, tb) = if ord_name.starts_with('B') {
                            (inner, outer)
                        } else {
                            (outer, inner)
                        };
                        a_meds.push(ta);
                        b_meds.push(tb);
                        wins += usize::from(tb < ta);
                    }
                    let (ma, pa95) = median_p95(a_meds);
                    let (mb, pb95) = median_p95(b_meds);
                    let pct = (mb / ma - 1.0) * 100.0;
                    if ord_name == "AAAA" {
                        max_abs_aa_pct = max_abs_aa_pct.max(pct.abs());
                        println!(
                            "  {shape_name:<20} start={start} AAAA: outer={ma:7.3}us inner={mb:7.3}us delta={pct:+6.2}%"
                        );
                    } else {
                        if case < 18 {
                            total_dense_wins += wins;
                            total_dense_pairs += blocks_per_order;
                        }
                        println!(
                            "  {shape_name:<20} start={start} {ord_name}: A={ma:7.3}us (p95={pa95:7.3}) B={mb:7.3}us (p95={pb95:7.3}) delta={pct:+6.2}% wins={wins}/{blocks_per_order}"
                        );
                    }
                }
            }
        }
        println!(
            "\nSUMMARY: dense_wins={total_dense_wins}/{total_dense_pairs}, max_abs_AA_median={max_abs_aa_pct:.2}%"
        );
    }

    runner.destroy(pipe_a);
    runner.destroy(pipe_b);
    runner.destroy(pipe_consumer);
    Ok(())
}
