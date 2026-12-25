use std::process::ExitCode;
use std::time::Instant;

#[path = "rebased/arena.rs"]
mod arena;
#[path = "intersect/memory.rs"]
mod memory;
use memory::{Memory, Regions};
#[path = "support/bvh.rs"]
mod bvh;
use bvh::{Boxes, MISS, RAY_IO, TITLE, box16, box32, code, triangles};
#[path = "support/card.rs"]
mod card;

use pengvin_gpu::vk::ffi::*;
use pengvin_gpu::vk::harness::{Held, Runner, Seen};
use pengvin_gpu::vk::{VkBufferAlloc, VkContext, VkError};
use pengvin_shader::gfx10::exec::Program;
use pengvin_shader::harness::asm::{Arg, END, Mods, assemble};
use pengvin_shader::harness::dispatch::{self, PAGE, Shadow};
use pengvin_shader::native::ComputeIo;
use pengvin_shader::{HostGfx, RayNodes, ShaderOptions, Target, translate_gfx10_to_spirv};

const USAGE: &str = "intersect [--every] [--lowered] [GROUP...]
  intersect --host-rt [--rays N] [--iters N] [--warmup N] [--every] [--only-cpu]
  image_bvh64_intersect_ray and image_bvh_intersect_ray on this card, the console's code through
  our translation, against the interpreter's model of the instruction: hand-made nodes in the
  console's layout (box32, box16, triangles of each kind, instance and user kinds), rays that hit
  and miss, with the descriptor as the title writes it and as our translation hands it to this
  card; then the stack the title's traversals keep in LDS (ds_write_b32 pushes, ds_wrxchg_rtn_b32
  pops), group \"stack\"; every group whose name holds one of GROUP, all without; --every shows
  each ray's words and not only the first that differ; --lowered translates the intersection as
  RayNodes::Lowered (#755 U13), in SPIR-V with no RADV.bvh64, as for a card that cannot read the
  nodes; it also runs on a TitleMemory::Rebased host, whose driver maps no memory at chosen
  addresses: the nodes and rays are then in an arena the translation rebases its addresses into.
  --host-rt exercises pengvin_gpu::host_rt::HostRtEngine end-to-end (prebuild, indexed R16/R32
  BLAS + aligned/unaligned 3x4 transforms, Quant24+Meshlet+flip-winding decode, ALLOW_UPDATE ->
  PERFORM_UPDATE refit, ALLOW_COMPACTION -> COMPACT + CLONE copy, REHYDRATE, and multi-instance
  TLAS remap) against the CPU GFX10 interpreter and RADV bvh64 on identical geometry and rays.

intersect --walk [--triangles N] [--rays N] [--diff-rays N] [--iters N] [--warmup N] [--every] [--only-cpu] [--no-ray-query] [--lowered] [--loop-boxes] [--float-order]
  build one deterministic triangle scene and compare full closest-hit traversal across:
    (a) the CPU GFX10 interpreter walking console BVH4 nodes,
    (b) the same GFX10 walk translated to RADV bvh64 on the card, and
    (c) a VK_KHR_ray_query compute walk over a host BLAS/TLAS built from the same triangles;
  reports per-ray agreement, the first differing ray (or all with --every), and ns/ray for each";

const NODES: u64 = 0x10_0000_0000;
const RAYS: u64 = 0x10_0100_0000;
const OUT: u64 = 0x10_0200_0000;
const BYTES: usize = 64 << 10;
const STACK_IO: ComputeIo = ComputeIo { rsrc2: 12 << 1 | 8 << 15, threads: [64, 1, 1] };
/// A slab's plane, an inverse direction and their product rounded toward zero, a step below the
/// product rounded to nearest: with that as `tmax` the lowering hits only where the card's `Fma`
/// is fused (`ray_nodes.rs`).
const STEPS: [(u32, u32, u32); 2] = [(0x3f80_0001, 0x3fc0_0000, 0x3fc0_0001), (0x3f80_0800, 0x3f80_0c00, 0x3f80_1400)];

struct Rng(u32);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    fn within(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * ((self.next() >> 8) as f32 / 16_777_216.0)
    }
}

#[derive(Clone, Copy)]
struct Ray {
    tmax: f32,
    origin: [f32; 3],
    dir: [f32; 3],
}

fn scene() -> Vec<u8> {
    let mut nodes = vec![0u8; BYTES];
    let cube = |x: f32, y: f32| ([x, y - 1.0, -1.0], [x + 1.0, y + 1.0, 1.0]);
    let apart: Boxes = [
        (0x2000_0305, cube(6.0, 0.0).0, cube(6.0, 0.0).1),
        (0x4000_0100, cube(2.0, 0.0).0, cube(2.0, 0.0).1),
        (0x8000_0406, cube(8.0, 0.0).0, cube(8.0, 0.0).1),
        (0x0000_0204, cube(4.0, 0.0).0, cube(4.0, 0.0).1),
    ];
    let odd: Boxes = [
        (0x1000_0505, cube(4.0, 0.0).0, cube(4.0, 0.0).1),
        (0x0000_0600, [f32::NAN, -1.0, -1.0], [3.0, 1.0, 1.0]),
        (MISS, cube(1.0, 0.0).0, cube(1.0, 0.0).1),
        (0xe000_0707, cube(4.0, 0.0).0, cube(4.0, 0.0).1),
    ];
    let nested: Boxes = [
        (0x0000_0805, [-8.0, -8.0, -8.0], [8.0, 8.0, 8.0]),
        (0x0000_0905, [-4.0, -4.0, -4.0], [4.0, 4.0, 4.0]),
        (0x0000_0a05, [-2.0, -2.0, -2.0], [2.0, 2.0, 2.0]),
        (0x0000_0b05, [1.0, 1.0, 1.0], [1.5, 1.5, 1.5]),
    ];
    let hollow: Boxes = [
        (0x0000_0c05, [f32::NAN; 3], [f32::NAN; 3]),
        (0x0000_0d05, [2.0, -1.0, f32::NAN], [3.0, 1.0, 1.0]),
        (0x0000_0e05, [2.0, -1.0, -1.0], [3.0, f32::NAN, 1.0]),
        (0x0000_0f05, [3.0, 1.0, 1.0], [2.0, -1.0, -1.0]),
    ];
    box32(&mut nodes, 0x500, &hollow);
    box16(&mut nodes, 0x580, &hollow);
    let open: Boxes = [
        (0x0000_1005, [f32::NAN; 3], [3.0, 1.0, 1.0]),
        (0x0000_1105, [2.0, -1.0, -1.0], [f32::NAN; 3]),
        (0x0000_1205, [f32::NAN, f32::NAN, -1.0], [3.0, 1.0, 1.0]),
        (0x0000_1305, [2.0, -1.0, -1.0], [3.0, f32::NAN, f32::NAN]),
    ];
    box32(&mut nodes, 0x5c0, &open);
    let shuffled: Boxes = [
        (0x0000_1405, [-2.0, -2.0, -2.0], [2.0, 2.0, 2.0]),
        (0x0000_1505, [-8.0, -8.0, -8.0], [8.0, 8.0, 8.0]),
        (0x0000_1605, [1.0, 1.0, 1.0], [1.5, 1.5, 1.5]),
        (0x0000_1705, [-4.0, -4.0, -4.0], [4.0, 4.0, 4.0]),
    ];
    box32(&mut nodes, 0x640, &shuffled);
    for pattern in 0..16usize {
        let tied: Boxes = std::array::from_fn(|i| {
            let (low, high) = if pattern >> i & 1 == 1 { cube(4.0, 0.0) } else { cube(4.0, 100.0) };
            (0x0000_2005 + ((pattern as u32) << 8) + ((i as u32) << 4), low, high)
        });
        box32(&mut nodes, 0x800 + 0x80 * pattern, &tied);
    }
    for (k, (plane, _, _)) in STEPS.into_iter().enumerate() {
        let open = ([f32::from_bits(plane), -1e30, -1e30], [1e30; 3]);
        let alone: Boxes = std::array::from_fn(|i| (if i == 0 { 0x0000_3005 + ((k as u32) << 8) } else { MISS }, open.0, open.1));
        box32(&mut nodes, 0x1000 + 0x80 * k, &alone);
    }
    box32(&mut nodes, 0x000, &apart);
    box32(&mut nodes, 0x080, &odd);
    box32(&mut nodes, 0x100, &nested);
    box16(&mut nodes, 0x180, &apart);
    box16(&mut nodes, 0x1c0, &odd);
    box16(&mut nodes, 0x200, &nested);
    let corners = [[3.0, -1.0, -1.0], [3.0, 1.0, -1.0], [3.0, 0.0, 1.0], [4.0, 2.0, 1.5], [2.5, -2.0, 1.5]];
    triangles(&mut nodes, 0x240, &corners, 0x0909_0909);
    for axis in 0..3 {
        let turned = corners.map(|p| -> [f32; 3] { std::array::from_fn(|c| p[(c + 3 - axis) % 3]) });
        triangles(&mut nodes, 0x700 + 0x40 * axis, &turned, 0x09);
    }
    for (k, id) in [0x04u32, 0x06, 0x02, 0x01, 0x08, 0x0f, 0x00, 0x89].into_iter().enumerate() {
        triangles(&mut nodes, 0x280 + 0x40 * k, &corners, id);
    }
    nodes
}

fn rays(rng: &mut Rng, count: usize, toward: [f32; 3], spread: f32) -> Vec<Ray> {
    let limits = [1000.0, 1000.0, -1.0, 3.5, 0.5, f32::INFINITY, 0.0, 7.25];
    (0..count)
        .map(|k| {
            let origin = if k % 8 == 7 { [rng.within(-1.0, 9.0), rng.within(-1.5, 1.5), rng.within(-1.5, 1.5)] } else { [rng.within(-3.0, 0.0), rng.within(-2.5, 2.5), rng.within(-2.5, 2.5)] };
            let aim = [toward[0] + rng.within(-spread, spread), toward[1] + rng.within(-spread, spread), toward[2] + rng.within(-spread, spread)];
            let mut dir = match k % 16 {
                3 => [1.0, 0.0, 0.0],
                5 => [-1.0, 0.0, 0.0],
                9 => [0.0, 1.0, 0.0],
                11 => [0.5, 0.0, 0.5],
                _ => [aim[0] - origin[0], aim[1] - origin[1], aim[2] - origin[2]],
            };
            if k % 32 == 13 {
                dir = dir.map(|x| -x);
            }
            let origin = if k % 16 == 3 { [origin[0], (origin[1] * 2.0).round() / 2.0, (origin[2] * 2.0).round() / 2.0] } else { origin };
            Ray { tmax: limits[k / 3 % limits.len()], origin, dir }
        })
        .collect()
}

struct Group {
    name: String,
    wide: bool,
    masked: bool,
    pointer: u32,
    rays: Vec<Ray>,
    floats: bool,
}

fn groups() -> Vec<Group> {
    let mut rng = Rng(0x2545_f491);
    let mut out = Vec::new();
    let mut add = |name: &str, pointer: u32, rays: Vec<Ray>, floats: bool| {
        for (wide, masked) in [(true, false), (true, true), (false, true)] {
            let instruction = if wide { "bvh64" } else { "bvh" };
            let descriptor = if masked { "as translated for this card" } else { "as the title writes it" };
            out.push(Group { name: format!("{name}, {instruction}, descriptor {descriptor}"), wide, masked, pointer, rays: rays.clone(), floats });
        }
    };
    for (name, at) in [("box32 apart", 0x000u32), ("box32 inactive, invalid and equal children", 0x080), ("box32 nested", 0x100)] {
        add(name, at >> 3 | 5, rays(&mut rng, 256, [9.0, 0.0, 0.0], 3.0), false);
    }
    for (name, at) in [("box16 apart", 0x180u32), ("box16 inactive, invalid and equal children", 0x1c0), ("box16 nested", 0x200)] {
        add(name, at >> 3 | 4, rays(&mut rng, 256, [9.0, 0.0, 0.0], 3.0), false);
    }
    add("box32 with NaN and inverted corners", 0x500 >> 3 | 5, rays(&mut rng, 256, [9.0, 0.0, 0.0], 3.0), false);
    add("box16 with NaN and inverted corners", 0x580 >> 3 | 4, rays(&mut rng, 256, [9.0, 0.0, 0.0], 3.0), false);
    add("box32 with NaN corners on one side", 0x5c0 >> 3 | 5, rays(&mut rng, 256, [9.0, 0.0, 0.0], 3.0), false);
    add("box32 nested in another order", 0x640 >> 3 | 5, rays(&mut rng, 256, [9.0, 0.0, 0.0], 3.0), false);
    for pattern in 1..16u32 {
        let through: Vec<Ray> = (0..8).map(|k| Ray { tmax: 1000.0, origin: [-1.0 - k as f32, 0.25, 0.25], dir: if k % 2 == 0 { [1.0, 0.0, 0.0] } else { [2.0, 0.03125, 0.0] } }).collect();
        add(&format!("box32 equal distances, children {pattern:04b}"), (0x800 + 0x80 * pattern) >> 3 | 5, through, false);
    }
    for axis in 0..3usize {
        let turned = |p: [f32; 3]| -> [f32; 3] { std::array::from_fn(|c| p[(c + 3 - axis) % 3]) };
        let mut edges = Vec::new();
        for point in [[0.0, -1.0], [0.5, 0.0], [-0.5, 0.0], [-1.0, -1.0], [1.0, -1.0], [0.0, 1.0], [0.0, 0.0], [0.25, -0.5]] {
            for (from, dir) in [(0.0, [1.0, 0.0, 0.0]), (8.0, [-1.0, 0.0, 0.0]), (1.0, [2.0, 0.0, 0.0])] {
                edges.push(Ray { tmax: 1000.0, origin: turned([from, point[0], point[1]]), dir: turned(dir) });
            }
            for (from, dir) in [([1.0, -1.0, -0.5], [2.0, 1.0, 0.5]), ([5.0, -1.0, 0.5], [-2.0, 1.0, -0.5]), ([1.0, 1.0, 0.5], [2.0, -1.0, -0.5]), ([5.0, 1.0, -0.5], [-2.0, -1.0, 0.5])] {
                edges.push(Ray { tmax: 1000.0, origin: turned([from[0], point[0] + from[1], point[1] + from[2]]), dir: turned(dir) });
            }
        }
        add(&format!("triangle across axis {axis} on its edges and corners"), (0x700 + 0x40 * axis as u32) >> 3, edges, true);
    }
    for kind in 0..4u32 {
        add(&format!("triangle kind {kind}"), 0x240 >> 3 | kind, rays(&mut rng, 256, [3.0, 0.0, 0.0], 2.5), true);
    }
    for (k, id) in [0x04u32, 0x06, 0x02, 0x01, 0x08, 0x0f, 0x00, 0x89].into_iter().enumerate() {
        add(&format!("triangle kind 0 with id {id:#04x}"), (0x280 + 0x40 * k as u32) >> 3, rays(&mut rng, 64, [3.0, 0.0, 0.0], 1.0), true);
    }
    for (k, (plane, inv, product)) in STEPS.into_iter().enumerate() {
        let dir = [1.0 / f32::from_bits(inv), 1.0, 1.0];
        let at_and_under = [product, product - 1].map(|tmax| Ray { tmax: f32::from_bits(tmax), origin: [0.0; 3], dir });
        add(&format!("box32 slab product {plane:#x} * {inv:#x} a step under its nearest"), (0x1000 + 0x80 * k as u32) >> 3 | 5, at_and_under.to_vec(), false);
    }
    add("instance kind over a box32", 6, rays(&mut rng, 64, [9.0, 0.0, 0.0], 3.0), false);
    add("user kind over a box32", 7, rays(&mut rng, 64, [9.0, 0.0, 0.0], 3.0), false);
    add("instance kind over a triangle", 0x240 >> 3 | 6, rays(&mut rng, 64, [3.0, 0.0, 0.0], 2.5), false);
    add("user kind over a triangle", 0x240 >> 3 | 7, rays(&mut rng, 64, [3.0, 0.0, 0.0], 2.5), false);
    out
}

fn record(group: &Group, ray: &Ray, nodes: u64) -> [u32; 16] {
    let inv = ray.dir.map(|x| 1.0 / x);
    let mut words = Vec::with_capacity(16);
    if group.wide {
        let pointer = (nodes >> 3) + u64::from(group.pointer);
        words.extend([pointer as u32, (pointer >> 32) as u32]);
    } else {
        words.push(group.pointer);
    }
    words.push(ray.tmax.to_bits());
    words.extend(ray.origin.iter().chain(&ray.dir).chain(&inv).map(|x| x.to_bits()));
    words.resize(16, 0);
    words.try_into().unwrap()
}

fn ray_input(group: &Group, rays: &[Ray], nodes: u64, input: &mut [u32]) {
    // All 64 lanes execute the intersection. Padding with zero would make bvh64 read node 0.
    let last = rays.last().expect("a nonempty ray batch");
    for (lane, words) in input.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        words.copy_from_slice(&record(group, rays.get(lane).unwrap_or(last), nodes));
    }
}

fn io_push(regions: Regions) -> [u32; 64] {
    let mut push = [0u32; 64];
    card::address(&mut push, 0, regions.rays);
    card::address(&mut push, 2, regions.out);
    push
}

fn ray_push(group: &Group, regions: Regions) -> [u32; 64] {
    let mut push = io_push(regions);
    push[8..12].copy_from_slice(&TITLE);
    if !group.wide {
        push[8] = (regions.nodes >> 8) as u32;
        push[9] |= (regions.nodes >> 40) as u32;
    }
    push
}

fn stack() -> Vec<u8> {
    let shift = |to: u8, by: u16| assemble("v_lshlrev_b32", Some(Arg::V(to)), &[Arg::Code(128 + by), Arg::V(0)], Mods::default()).expect("v_lshlrev_b32");
    let copy = |to: u8, from: Arg| assemble("v_mov_b32", Some(Arg::V(to)), &[from], Mods::default()).expect("v_mov_b32");
    let write = |data: u32, offset: u32| vec![0xd834_0000 | offset, data << 8 | 1];
    let swap = |to: u32, addr: u32, data: u32, offset: u32| vec![0xd8b4_0000 | offset, to << 24 | data << 8 | addr];
    let read = |to: u32, offset: u32| vec![0xd8d8_0000 | offset, to << 24 | 1];
    let store = |from: u32, offset: u32| vec![0xdc78_8000 | offset, 2 << 16 | from << 8 | 2];
    [
        shift(1, 6),
        shift(2, 5),
        vec![0xdc38_8000, 4 << 24 | 1],
        write(4, 0),
        write(5, 4),
        write(6, 8),
        copy(8, Arg::Code(193)),
        swap(9, 1, 8, 4),
        swap(10, 1, 7, 4),
        swap(11, 1, 8, 4),
        read(12, 8),
        copy(13, Arg::V(1)),
        swap(13, 13, 8, 0),
        read(14, 0),
        read(15, 4),
        read(16, 8),
        store(9, 0),
        store(13, 16),
        vec![END],
    ]
    .iter()
    .flatten()
    .flat_map(|w| w.to_le_bytes())
    .collect()
}

fn shader_options(io: ComputeIo, target: Target) -> ShaderOptions {
    card::compute(io, true, 32, target)
}

fn stacked(runner: &Runner, target: Target, memory: &mut Memory) -> bool {
    let regions = memory.regions();
    let code = stack();
    let program = Program::new(&code, true).expect("the stack program decodes");
    let names: Vec<&str> = program.insts.iter().filter_map(|i| i.name()).collect();
    assert!(["ds_write_b32", "ds_wrxchg_rtn_b32", "ds_read_b32", "global_store_dwordx4"].iter().all(|n| names.contains(n)), "{names:?}");
    let io = STACK_IO;
    let options = shader_options(io, target);
    let compiled = translate_gfx10_to_spirv(&code, &options).expect("the stack program translates");
    let pipeline = runner
        .pipeline_for_target(&compiled.words, true, &options.target)
        .expect("the stack program builds");
    let push = io_push(regions);
    let mut rng = Rng(0x1234_5677);
    let input = memory.input();
    for (k, word) in input.iter_mut().enumerate() {
        *word = if k % 5 == 0 { u32::MAX } else { rng.next() };
    }
    memory.output().fill(0x5a5a_5a5a);
    let ran = both(runner, memory, &program, &io, pipeline, &push, 64 * 8);
    runner.destroy(pipeline);
    let (model, output) = match ran {
        Ok(ran) => ran,
        Err(trap) => {
            println!("stack: the interpreter stopped: {trap}");
            return false;
        }
    };
    let wrong: Vec<usize> = (0..64 * 8).filter(|&k| model[k] != output[k]).collect();
    println!("stack (three pushes, exchanges with -1 and a value, one whose result takes the address register): 64 lanes, {} of 512 words the same", 512 - wrong.len());
    for &k in wrong.iter().take(6) {
        println!("  lane {} word {}: the model {:08x}, the card {:08x}", k / 8, k % 8, model[k], output[k]);
    }
    wrong.is_empty()
}

fn both(runner: &Runner, memory: &mut Memory, program: &Program, io: &ComputeIo, pipeline: VkPipeline, push: &[u32; 64], words: usize) -> Result<(Vec<u32>, Vec<u32>), String> {
    let out = memory.regions().out;
    let mut shadow = Shadow::new(|addr, bytes| memory.read(addr, bytes));
    let ran = dispatch::Dispatch::new(program, io, push).run([1, 1, 1], &mut shadow, 1 << 16);
    if let Some(stuck) = &ran.stuck {
        return Err(stuck.trap.to_string());
    }
    let written = shadow.written.get(&out).expect("the interpreter stored its results");
    let model = written.bytes[..4 * words].as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    memory.dispatch(runner, pipeline, push);
    Ok((model, memory.output()[..words].to_vec()))
}

fn quotients(words: [u32; 4]) -> Option<[f32; 3]> {
    let [t, det, i, j] = words.map(f32::from_bits);
    (t / det).is_finite().then(|| [t / det, i / det, j / det])
}

fn near(a: f32, b: f32) -> bool {
    a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-4 * a.abs().max(b.abs()).max(1.0)
}

fn main() -> ExitCode {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    if args.iter().any(|a| a == "--host-rt") {
        return if host_rt_check::run(&args) { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }
    if args.iter().any(|a| a == "--walk") {
        return if walk::run(&walk::parse_args(&args, false)) { ExitCode::SUCCESS } else { ExitCode::FAILURE };
    }
    let every = args.iter().any(|a| a == "--every");
    let lowered = args.iter().any(|a| a == "--lowered");
    args.retain(|a| a != "--every" && a != "--lowered");
    if args.iter().any(|a| a.starts_with('-')) {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    let ctx = VkContext::global().expect("Vulkan");
    let host = ctx.host().generation().unwrap_or(HostGfx::Gfx12);
    let rebased = lowered && !ctx.host().provider.shows_device_memory;
    let target = if rebased {
        let target = ctx
            .host()
            .shader_target()
            .expect("a compute target for this host");
        Target {
            addresses: pengvin_shader::Addresses::Rebased,
            descriptors: pengvin_shader::Descriptors::Indexed,
            ray_nodes: RayNodes::Lowered,
            ..target
        }
    } else {
        ctx.host().shader_facts.target(host)
    };
    let (mut memory, runner) = Memory::new(ctx, rebased);
    let regions = memory.regions();
    let nodes = if lowered { "lowered" } else { "read by the card" };
    if rebased {
        println!(
            "{}: {:?}, {:?}, {:?}",
            ctx.device_name, target.addresses, target.descriptors, target.wave64
        );
    }
    println!("this card is {:?}, ray nodes {nodes}; the title's descriptor is {TITLE:08x?}", target.gfx);

    let (mut same, mut differ) = (0, 0);
    for group in groups().iter().filter(|g| args.is_empty() || args.iter().any(|a| g.name.contains(a.as_str()))) {
        let code = code(group.wide);
        let program = Program::new(&code, true).expect("the test program decodes");
        let expected = if group.wide { "image_bvh64_intersect_ray" } else { "image_bvh_intersect_ray" };
        assert!(program.insts.iter().any(|i| i.name() == Some(expected)) && program.insts.iter().any(|i| i.name() == Some("global_store_dwordx4")));
        // GFX11 passes the BVH descriptor through for the native raw control.
        let options = shader_options(RAY_IO, Target {
            gfx: if lowered || group.masked { target.gfx } else { HostGfx::Gfx11 },
            ray_nodes: if lowered { RayNodes::Lowered } else { RayNodes::Native },
            rtz_f32: ctx.host().base_target().rtz_f32,
            ..target
        });
        let compiled = translate_gfx10_to_spirv(&code, &options).expect("the test program translates");
        let pipeline = runner.pipeline_for_target(&compiled.words, true, &options.target).expect("the test program builds");
        let push = ray_push(group, regions);

        let (mut equal, mut verdicts, mut close, mut lines) = (0, 0, 0, Vec::new());
        for (batch, chunk) in group.rays.chunks(64).enumerate() {
            let input = memory.input();
            ray_input(group, chunk, regions.nodes, input);
            memory.output()[..64 * 4].fill(0x5a5a_5a5a);
            let (model, output) = match both(&runner, &mut memory, &program, &RAY_IO, pipeline, &push, PAGE.min(64 * 16) / 4) {
                Ok(ran) => ran,
                Err(trap) => {
                    println!("{}: the interpreter stopped: {trap}", group.name);
                    differ += 1;
                    break;
                }
            };
            for (k, ray) in chunk.iter().enumerate() {
                let ours: [u32; 4] = model[4 * k..4 * k + 4].try_into().unwrap();
                let card: [u32; 4] = output[4 * k..4 * k + 4].try_into().unwrap();
                let bits = ours == card;
                let (verdict, values) = if group.floats {
                    match (quotients(ours), quotients(card)) {
                        (Some(a), Some(b)) => (true, (0..3).all(|c| near(a[c], b[c])) && (ours[1] >> 31) == (card[1] >> 31)),
                        (None, None) => (true, true),
                        _ => (false, false),
                    }
                } else {
                    (ours.map(|w| w == MISS) == card.map(|w| w == MISS), bits)
                };
                equal += usize::from(bits);
                verdicts += usize::from(verdict);
                close += usize::from(values);
                if every || !(bits || group.floats && values) && lines.len() < 4 {
                    lines.push(format!(
                        "  ray {}: tmax {} from {:?} along {:?}: the model {ours:08x?}, the card {card:08x?}",
                        batch * 64 + k,
                        ray.tmax,
                        ray.origin,
                        ray.dir
                    ));
                }
            }
        }
        runner.destroy(pipeline);
        let total = group.rays.len();
        let agrees = if group.floats { close == total } else { equal == total };
        if group.floats {
            println!("{}: {total} rays, {verdicts} with the same hit or miss, {close} with the same distance and barycentrics to 1e-4, {equal} the same bits", group.name);
        } else {
            println!("{}: {total} rays, {equal} with the same four words, {verdicts} with the same children hit", group.name);
        }
        for line in lines {
            println!("{line}");
        }
        if agrees { same += 1 } else { differ += 1 }
    }
    if args.is_empty() || args.iter().any(|a| a == "stack") {
        if stacked(&runner, target, &mut memory) { same += 1 } else { differ += 1 }
    }
    println!("{same} groups agree, {differ} differ");
    // Returned, not exited with, so that the memory's handles are destroyed on a difference too.
    if differ > 0 { ExitCode::FAILURE } else { ExitCode::SUCCESS }
}


mod walk {
    use super::*;

    /// 32 GiB-aligned base inside `(4 MiB, 128 GiB)` so `(WALK_NODES >> 3) as u32 == 0` and
    /// every 64-bit node pointer is simply `(WALK_NODES >> 35) << 32 | rel_ptr`.
    pub const WALK_NODES: u64 = 0x18_0000_0000;
    pub const WALK_RAYS: u64 = 0x18_2000_0000;
    pub const WALK_OUT: u64 = 0x18_4000_0000;
    const _: () = assert!((WALK_NODES >> 3) as u32 == 0);

    /// 14 user SGPRs (`s[0..14]`), `tgid_x` in `s14`, 16 KiB LDS (64 stack slots × 64 lanes × 4 B).
    pub const WALK_IO: ComputeIo = ComputeIo { rsrc2: (14 << 1) | (1 << 7) | (32 << 15), threads: [64, 1, 1] };
    const STACK_SLOTS: usize = 64;
    const TRI_ID_UV: u32 = 0x09; // barycentric weights: (v1, v2) matching Vulkan ray-query (u, v)

    pub struct Config {
        pub triangles: usize,
        pub rays: usize,
        pub diff_rays: usize,
        pub iters: u32,
        pub warmup: u32,
        pub every: bool,
        pub only_cpu: bool,
        pub no_ray_query: bool,
        pub lowered: bool,
        pub loop_boxes: bool,
        pub float_order: bool,
    }

    pub fn parse_args(args: &[String], host_rt: bool) -> Config {
        let mut cfg = Config {
            triangles: 1024,
            rays: 4096,
            diff_rays: 0,
            iters: if host_rt { 10 } else { 20 },
            warmup: if host_rt { 2 } else { 4 },
            every: false,
            only_cpu: false,
            no_ray_query: false,
            lowered: false,
            loop_boxes: false,
            float_order: false,
        };
        let mut diff_rays: Option<usize> = None;
        let mut i = 0;
        let take_usize = |args: &[String], i: &mut usize, flag: &str| -> usize {
            *i += 1;
            args.get(*i).and_then(|v| v.parse().ok()).unwrap_or_else(|| {
                eprintln!("{flag} requires an integer\n{USAGE}");
                std::process::exit(2);
            })
        };
        let shared = ["--host-rt", "--every", "--only-cpu", "--rays", "--iters", "--warmup"];
        while i < args.len() {
            match args[i].as_str() {
                other if host_rt && !shared.contains(&other) => {
                    eprintln!("unknown option {other}\n{USAGE}");
                    std::process::exit(2);
                }
                "--walk" | "--host-rt" => {}
                "--every" => cfg.every = true,
                "--only-cpu" => cfg.only_cpu = true,
                "--no-ray-query" => cfg.no_ray_query = true,
                "--lowered" => cfg.lowered = true,
                "--loop-boxes" => cfg.loop_boxes = true,
                "--float-order" => cfg.float_order = true,
                "--triangles" => cfg.triangles = take_usize(args, &mut i, "--triangles").max(1),
                "--rays" => cfg.rays = take_usize(args, &mut i, "--rays").max(1),
                "--diff-rays" => diff_rays = Some(take_usize(args, &mut i, "--diff-rays").max(1)),
                "--iters" => cfg.iters = take_usize(args, &mut i, "--iters").max(1) as u32,
                "--warmup" => cfg.warmup = take_usize(args, &mut i, "--warmup") as u32,
                other => {
                    eprintln!("unknown option {other}\n{USAGE}");
                    std::process::exit(2);
                }
            }
            i += 1;
        }
        cfg.diff_rays = diff_rays.unwrap_or_else(|| cfg.rays.min(4096)).min(cfg.rays);
        cfg
    }

    #[derive(Clone, Copy, Debug)]
    pub struct Aabb {
        pub min: [f32; 3],
        pub max: [f32; 3],
    }

    impl Aabb {
        fn empty() -> Self {
            Self { min: [f32::INFINITY; 3], max: [f32::NEG_INFINITY; 3] }
        }

        fn expand_point(&mut self, p: [f32; 3]) {
            for c in 0..3 {
                self.min[c] = self.min[c].min(p[c]);
                self.max[c] = self.max[c].max(p[c]);
            }
        }

        fn expand(&mut self, other: &Self) {
            self.expand_point(other.min);
            self.expand_point(other.max);
        }

        fn of_tri(tri: &[[f32; 3]; 3]) -> Self {
            let mut b = Self::empty();
            for &p in tri {
                b.expand_point(p);
            }
            b
        }

        fn centroid(&self) -> [f32; 3] {
            [0.5 * (self.min[0] + self.max[0]), 0.5 * (self.min[1] + self.max[1]), 0.5 * (self.min[2] + self.max[2])]
        }
    }

    pub struct ConsoleBvh4 {
        pub bytes: Vec<u8>,
        pub root_ptr: u32,
        pub internal_nodes: usize,
        pub max_depth: usize,
    }

    pub fn build_triangles(count: usize) -> Vec<[[f32; 3]; 3]> {
        let mut rng = Rng(0x6540_2026);
        let mut tris = Vec::with_capacity(count);
        for k in 0..count {
            let cx = rng.within(-5.5, 5.5);
            let cy = rng.within(-5.5, 5.5);
            let cz = rng.within(-5.5, 5.5);
            let scale = rng.within(0.9, 2.4);
            let ax = rng.within(-1.0, 1.0);
            let ay = rng.within(-1.0, 1.0);
            let az = rng.within(-1.0, 1.0);
            let len = (ax * ax + ay * ay + az * az).sqrt().max(1e-3);
            let t1 = [ax / len * scale, ay / len * scale, az / len * scale];
            let ref_up = if (ax / len).abs() < 0.7 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            let cr = [
                t1[1] * ref_up[2] - t1[2] * ref_up[1],
                t1[2] * ref_up[0] - t1[0] * ref_up[2],
                t1[0] * ref_up[1] - t1[1] * ref_up[0],
            ];
            let clen = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt().max(1e-3);
            let scale2 = scale * (0.6 + 0.4 * ((k % 5) as f32 / 4.0));
            let t2 = [cr[0] / clen * scale2, cr[1] / clen * scale2, cr[2] / clen * scale2];
            let v0 = [cx, cy, cz];
            let v1 = [cx + t1[0], cy + t1[1], cz + t1[2]];
            let v2 = [cx + t2[0], cy + t2[1], cz + t2[2]];
            tris.push([v0, v1, v2]);
        }
        tris
    }

    pub fn on_face(face: usize, u: f32, v: f32) -> [f32; 3] {
        match face {
            0 => [-9.0, u, v],
            1 => [9.0, u, v],
            2 => [u, -9.0, v],
            3 => [u, 9.0, v],
            4 => [u, v, -9.0],
            _ => [u, v, 9.0],
        }
    }

    pub fn build_rays(count: usize) -> Vec<Ray> {
        let mut rng = Rng(0x9e37_79b9);
        let tmaxes = [100.0f32, 1000.0, 12.0, 6.5, 3.0, 50.0, 1000.0, 16.0];
        (0..count)
            .map(|k| {
                let (origin, dir) = if k % 2 == 0 {
                    let u = rng.within(-6.0, 6.0);
                    let v = rng.within(-6.0, 6.0);
                    let origin = on_face((k / 64) % 6, u, v);
                    let aim = [rng.within(-4.5, 4.5), rng.within(-4.5, 4.5), rng.within(-4.5, 4.5)];
                    let d = [aim[0] - origin[0], aim[1] - origin[1], aim[2] - origin[2]];
                    let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
                    (origin, [d[0] / n, d[1] / n, d[2] / n])
                } else {
                    let origin = [rng.within(-5.5, 5.5), rng.within(-5.5, 5.5), rng.within(-5.5, 5.5)];
                    let mut d = [rng.within(-1.0, 1.0), rng.within(-1.0, 1.0), rng.within(-1.0, 1.0)];
                    if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < 1e-4 {
                        d = [1.0, 0.25, -0.5];
                    }
                    let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    (origin, [d[0] / n, d[1] / n, d[2] / n])
                };
                Ray { tmax: tmaxes[k % tmaxes.len()], origin, dir }
            })
            .collect()
    }

    pub fn build_bvh4(tris: &[[[f32; 3]; 3]]) -> ConsoleBvh4 {
        assert!(!tris.is_empty());
        let leaf_bytes = tris.len() * 64;
        let boxes_base = (leaf_bytes + 127) & !127;
        let mut bytes = vec![0u8; boxes_base];
        let mut tri_aabbs = Vec::with_capacity(tris.len());
        let mut tri_centroids = Vec::with_capacity(tris.len());
        for (k, tri) in tris.iter().enumerate() {
            let corners = [tri[0], tri[1], tri[2], [0.0; 3], [0.0; 3]];
            triangles(&mut bytes, k * 64, &corners, TRI_ID_UV);
            let aabb = Aabb::of_tri(tri);
            tri_centroids.push(aabb.centroid());
            tri_aabbs.push(aabb);
        }

        fn split_half<'a>(ids: &'a mut [u32], centroids: &[[f32; 3]]) -> (&'a mut [u32], &'a mut [u32]) {
            let mut bounds = Aabb::empty();
            for &id in ids.iter() {
                bounds.expand_point(centroids[id as usize]);
            }
            let ext = [bounds.max[0] - bounds.min[0], bounds.max[1] - bounds.min[1], bounds.max[2] - bounds.min[2]];
            let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
                0
            } else if ext[1] >= ext[2] {
                1
            } else {
                2
            };
            let mid = ids.len() / 2;
            ids.select_nth_unstable_by(mid, |&a, &b| {
                centroids[a as usize][axis].total_cmp(&centroids[b as usize][axis])
            });
            ids.split_at_mut(mid)
        }

        fn build_node(
            ids: &mut [u32],
            aabbs: &[Aabb],
            centroids: &[[f32; 3]],
            bytes: &mut Vec<u8>,
            internal_nodes: &mut usize,
        ) -> (u32, Aabb, usize) {
            let mut children: [(u32, Aabb); 4] = [(MISS, Aabb { min: [0.0; 3], max: [0.0; 3] }); 4];
            let mut max_child_depth = 0usize;
            if ids.len() <= 4 {
                for (slot, &id) in ids.iter().enumerate() {
                    children[slot] = (id << 3, aabbs[id as usize]);
                }
                max_child_depth = 1;
            } else {
                let (left, right) = split_half(ids, centroids);
                let mut groups: Vec<&mut [u32]> = Vec::with_capacity(4);
                for half in [left, right] {
                    if half.len() >= 2 {
                        let (a, b) = split_half(half, centroids);
                        groups.push(a);
                        groups.push(b);
                    } else {
                        groups.push(half);
                    }
                }
                for (slot, group) in groups.into_iter().enumerate() {
                    if group.len() == 1 {
                        let id = group[0];
                        children[slot] = (id << 3, aabbs[id as usize]);
                        max_child_depth = max_child_depth.max(1);
                    } else {
                        let (ptr, aabb, depth) = build_node(group, aabbs, centroids, bytes, internal_nodes);
                        children[slot] = (ptr, aabb);
                        max_child_depth = max_child_depth.max(depth);
                    }
                }
            }
            let at = bytes.len();
            assert_eq!(at % 128, 0);
            bytes.resize(at + 128, 0);
            let mut total = Aabb::empty();
            let packed: Boxes = std::array::from_fn(|i| {
                let (ptr, aabb) = children[i];
                if ptr != MISS {
                    total.expand(&aabb);
                }
                (ptr, aabb.min, aabb.max)
            });
            box32(bytes, at, &packed);
            *internal_nodes += 1;
            (((at >> 3) as u32) | 5, total, max_child_depth + 1)
        }

        let mut ids: Vec<u32> = (0..tris.len() as u32).collect();
        let mut internal_nodes = 0usize;
        let (root_ptr, _, max_depth) = build_node(&mut ids, &tri_aabbs, &tri_centroids, &mut bytes, &mut internal_nodes);
        assert!(3 * max_depth + 2 <= STACK_SLOTS, "BVH4 depth {max_depth} exceeds LDS stack capacity {STACK_SLOTS}");
        ConsoleBvh4 { bytes, root_ptr, internal_nodes, max_depth }
    }

    /// 64-byte ray record shared by both the GFX10 walk (`[ox,oy,oz,tmax, dx,dy,dz,0, ix,iy,iz,0, 0,0,0,0]`)
    /// and the `VK_KHR_ray_query` shader (which reads words 0..7 and ignores `inv_dir`).
    pub fn pack_rays(rays: &[Ray]) -> Vec<u32> {
        let mut out = vec![0u32; rays.len() * 16];
        for (k, ray) in rays.iter().enumerate() {
            let inv = ray.dir.map(|x| 1.0 / x);
            let dst = &mut out[k * 16..k * 16 + 16];
            dst[0] = ray.origin[0].to_bits();
            dst[1] = ray.origin[1].to_bits();
            dst[2] = ray.origin[2].to_bits();
            dst[3] = ray.tmax.to_bits();
            dst[4] = ray.dir[0].to_bits();
            dst[5] = ray.dir[1].to_bits();
            dst[6] = ray.dir[2].to_bits();
            dst[8] = inv[0].to_bits();
            dst[9] = inv[1].to_bits();
            dst[10] = inv[2].to_bits();
        }
        out
    }

    pub fn walk_push(bvh: &ConsoleBvh4, ray_count: u32) -> [u32; 64] {
        let mut push = [0u32; 64];
        card::address(&mut push, 0, WALK_RAYS);
        card::address(&mut push, 2, WALK_OUT);
        push[4] = bvh.root_ptr;
        push[5] = (WALK_NODES >> 35) as u32;
        push[6] = ray_count;
        push[8..12].copy_from_slice(&TITLE);
        push
    }

    fn groups(rays: usize) -> [u32; 3] {
        [rays.div_ceil(64) as u32, 1, 1]
    }

    struct Asm {
        words: Vec<u32>,
        labels: Vec<Option<usize>>,
        fixups: Vec<(usize, usize)>,
    }

    impl Asm {
        fn new() -> Self {
            Self { words: Vec::new(), labels: Vec::new(), fixups: Vec::new() }
        }

        fn label(&mut self) -> usize {
            let id = self.labels.len();
            self.labels.push(None);
            id
        }

        fn bind(&mut self, label: usize) {
            assert!(self.labels[label].is_none());
            self.labels[label] = Some(self.words.len());
        }

        fn raw(&mut self, words: &[u32]) {
            self.words.extend_from_slice(words);
        }

        fn op(&mut self, name: &str, dst: Option<Arg>, src: &[Arg]) {
            let encoded = assemble(name, dst, src, Mods::default())
                .unwrap_or_else(|| panic!("failed to assemble {name} {dst:?} {src:?}"));
            self.words.extend(encoded);
        }

        fn branch(&mut self, sopp_hi: u32, label: usize) {
            let at = self.words.len();
            self.words.push(sopp_hi);
            self.fixups.push((at, label));
        }

        fn finish(mut self) -> Vec<u8> {
            for (at, label) in self.fixups {
                let target = self.labels[label].expect("unbound label");
                let rel = (target as isize) - (at as isize + 1);
                let imm = i16::try_from(rel).expect("branch offset fits in simm16") as u16;
                self.words[at] |= u32::from(imm);
            }
            self.words.push(END);
            self.words.into_iter().flat_map(u32::to_le_bytes).collect()
        }
    }

    const S_BRANCH: u32 = 0xBF82_0000;
    const S_CBRANCH_EXECZ: u32 = 0xBF88_0000;
    const EXEC: u8 = 126;
    const VCC: u8 = 106;

    pub fn walk_code() -> Vec<u8> {
        let mut a = Asm::new();
        let l_exit = a.label();
        let l_loop = a.label();
        let l_done = a.label();
        let l_not_box = a.label();
        let l_skip3 = a.label();
        let l_skip2 = a.label();
        let l_skip1 = a.label();
        let l_not_tri = a.label();
        let l_skip_hit = a.label();
        let l_no_pop = a.label();

        // v25 = lane << 2 (base LDS byte slot for this lane); v2 = global_id = (s14 << 6) + v0
        a.op("v_lshlrev_b32", Some(Arg::V(25)), &[Arg::Code(128 + 2), Arg::V(0)]);
        a.op("v_lshl_add_u32", Some(Arg::V(2)), &[Arg::S(14), Arg::Code(128 + 6), Arg::V(0)]);
        a.op("v_cmp_lt_u32", None, &[Arg::V(2), Arg::S(6)]);
        a.op("s_and_b64", Some(Arg::S(EXEC)), &[Arg::S(EXEC), Arg::S(VCC)]);
        a.branch(S_CBRANCH_EXECZ, l_exit);
        a.op("s_mov_b64", Some(Arg::S(16)), &[Arg::S(EXEC)]);

        // global_load_dwordx4 v[7:10], v1, s[0:1] offset:0  -> v7=ox, v8=oy, v9=oz, v10=tmax
        a.op("v_lshlrev_b32", Some(Arg::V(1)), &[Arg::Code(128 + 6), Arg::V(2)]);
        a.raw(&[0xdc38_8000, (16 << 24) | 1]); // v16..19 = [ox, oy, oz, tmax]
        a.op("v_mov_b32", Some(Arg::V(7)), &[Arg::V(16)]);
        a.op("v_mov_b32", Some(Arg::V(8)), &[Arg::V(17)]);
        a.op("v_mov_b32", Some(Arg::V(9)), &[Arg::V(18)]);
        a.op("v_mov_b32", Some(Arg::V(6)), &[Arg::V(19)]);
        a.raw(&[0xdc38_8000 | 16, (10 << 24) | 1]); // v10..13 = [dx, dy, dz, 0]
        a.raw(&[0xdc38_8000 | 32, (13 << 24) | 1]); // v13..16 = [ix, iy, iz, 0]

        a.op("v_mov_b32", Some(Arg::V(26)), &[Arg::Lit(MISS)]);
        a.op("v_mov_b32", Some(Arg::V(30)), &[Arg::Lit(256)]);
        a.op("v_mov_b32", Some(Arg::V(31)), &[Arg::Code(128)]);

        a.op("v_mov_b32", Some(Arg::V(20)), &[Arg::V(26)]);
        a.op("v_mov_b32", Some(Arg::V(21)), &[Arg::V(6)]);
        a.op("v_mov_b32", Some(Arg::V(22)), &[Arg::V(31)]);
        a.op("v_mov_b32", Some(Arg::V(23)), &[Arg::V(31)]);

        a.raw(&[0xd834_0000, (26 << 8) | 25]); // ds_write_b32 v25, v26
        a.op("v_add_nc_u32", Some(Arg::V(24)), &[Arg::V(25), Arg::V(30)]);

        a.op("v_mov_b32", Some(Arg::V(4)), &[Arg::S(4)]);
        a.op("v_mov_b32", Some(Arg::V(5)), &[Arg::S(5)]);

        a.bind(l_loop);
        a.op("v_cmp_ne_u32", None, &[Arg::V(4), Arg::V(26)]);
        a.op("s_and_b64", Some(Arg::S(EXEC)), &[Arg::S(EXEC), Arg::S(VCC)]);
        a.branch(S_CBRANCH_EXECZ, l_done);

        // image_bvh64_intersect_ray v[16:19], v[4:15], s[8:11]
        a.raw(&[0xf19c_8f01, (2 << 16) | (16 << 8) | 4]);

        a.op("v_and_b32", Some(Arg::V(27)), &[Arg::Code(128 + 7), Arg::V(4)]);
        a.op("v_cmp_eq_u32", Some(Arg::S(18)), &[Arg::Code(128 + 5), Arg::V(27)]);

        a.op("s_and_saveexec_b64", Some(Arg::S(20)), &[Arg::S(18)]);
        a.branch(S_CBRANCH_EXECZ, l_not_box);
        for (child_reg, skip_lbl) in [(19u8, l_skip3), (18u8, l_skip2), (17u8, l_skip1)] {
            a.op("v_cmp_ne_u32", None, &[Arg::V(child_reg), Arg::V(26)]);
            a.op("s_and_saveexec_b64", Some(Arg::S(22)), &[Arg::S(VCC)]);
            a.branch(S_CBRANCH_EXECZ, skip_lbl);
            a.raw(&[0xd834_0000, (u32::from(child_reg) << 8) | 24]); // ds_write_b32 v24, v_child
            a.op("v_add_nc_u32", Some(Arg::V(24)), &[Arg::V(24), Arg::V(30)]);
            a.bind(skip_lbl);
            a.op("s_mov_b64", Some(Arg::S(EXEC)), &[Arg::S(22)]);
        }
        a.op("v_mov_b32", Some(Arg::V(4)), &[Arg::V(16)]);
        a.bind(l_not_box);
        a.op("s_mov_b64", Some(Arg::S(EXEC)), &[Arg::S(20)]);

        a.op("s_andn2_b64", Some(Arg::S(EXEC)), &[Arg::S(20), Arg::S(18)]);
        a.branch(S_CBRANCH_EXECZ, l_not_tri);
        a.op("v_rcp_f32", Some(Arg::V(28)), &[Arg::V(17)]);
        a.op("v_mul_f32", Some(Arg::V(29)), &[Arg::V(16), Arg::V(28)]);
        a.op("v_cmp_ge_f32", Some(Arg::S(22)), &[Arg::V(29), Arg::V(31)]);
        a.op("v_cmp_lt_f32", None, &[Arg::V(29), Arg::V(6)]);
        a.op("s_and_b64", Some(Arg::S(VCC)), &[Arg::S(VCC), Arg::S(22)]);
        a.op("s_and_saveexec_b64", Some(Arg::S(22)), &[Arg::S(VCC)]);
        a.branch(S_CBRANCH_EXECZ, l_skip_hit);
        a.op("v_mov_b32", Some(Arg::V(6)), &[Arg::V(29)]);
        a.op("v_lshrrev_b32", Some(Arg::V(20)), &[Arg::Code(128 + 3), Arg::V(4)]);
        a.op("v_mov_b32", Some(Arg::V(21)), &[Arg::V(29)]);
        a.op("v_mul_f32", Some(Arg::V(22)), &[Arg::V(18), Arg::V(28)]);
        a.op("v_mul_f32", Some(Arg::V(23)), &[Arg::V(19), Arg::V(28)]);
        a.bind(l_skip_hit);
        a.op("s_mov_b64", Some(Arg::S(EXEC)), &[Arg::S(22)]);
        a.op("v_mov_b32", Some(Arg::V(4)), &[Arg::V(26)]);
        a.bind(l_not_tri);
        a.op("s_mov_b64", Some(Arg::S(EXEC)), &[Arg::S(20)]);

        a.op("v_cmp_eq_u32", None, &[Arg::V(4), Arg::V(26)]);
        a.op("s_and_saveexec_b64", Some(Arg::S(20)), &[Arg::S(VCC)]);
        a.branch(S_CBRANCH_EXECZ, l_no_pop);
        a.op("v_sub_nc_u32", Some(Arg::V(24)), &[Arg::V(24), Arg::V(30)]);
        a.raw(&[0xd8d8_0000, (4 << 24) | 24]); // ds_read_b32 v4, v24
        a.bind(l_no_pop);
        a.op("s_mov_b64", Some(Arg::S(EXEC)), &[Arg::S(20)]);

        a.branch(S_BRANCH, l_loop);

        a.bind(l_done);
        a.op("s_mov_b64", Some(Arg::S(EXEC)), &[Arg::S(16)]);
        a.op("v_lshlrev_b32", Some(Arg::V(1)), &[Arg::Code(128 + 4), Arg::V(2)]);
        a.raw(&[0xdc78_8000, (2 << 16) | (20 << 8) | 1]); // global_store_dwordx4 v1, v[20:23], s[2:3]

        a.bind(l_exit);
        a.finish()
    }

    pub fn ray_query_spirv(instanced: bool) -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0500, 0, if instanced { 86 } else { 84 }, 0];
        let mut op = |code: u32, args: &[u32]| {
            w.push((((args.len() + 1) as u32) << 16) | code);
            w.extend_from_slice(args);
        };
        let str_words = |s: &str| -> Vec<u32> {
            let mut b = s.as_bytes().to_vec();
            b.push(0);
            while !b.len().is_multiple_of(4) {
                b.push(0);
            }
            b.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
        };

        op(17, &[1]); // OpCapability Shader
        op(17, &[4472]); // OpCapability RayQueryKHR
        op(10, &str_words("SPV_KHR_ray_query")); // OpExtension
        op(14, &[0, 1]); // OpMemoryModel Logical GLSL450

        let mut ep = vec![5, 40];
        ep.extend(str_words("main"));
        ep.extend([13, 25, 21, 29]);
        op(15, &ep);
        op(16, &[40, 17, 64, 1, 1]); // OpExecutionMode LocalSize 64 1 1

        op(71, &[13, 11, 28]); // %gl_gid BuiltIn GlobalInvocationId
        op(72, &[17, 0, 35, 0]); // RayRec.a Offset 0
        op(72, &[17, 1, 35, 16]); // RayRec.b Offset 16
        op(72, &[17, 2, 35, 32]); // RayRec.c Offset 32
        op(72, &[17, 3, 35, 48]); // RayRec.d Offset 48
        op(71, &[18, 6, 64]); // RuntimeArray<RayRec> ArrayStride 64
        op(71, &[19, 2]); // RaysBlock Block
        op(72, &[19, 0, 35, 0]); // RaysBlock.rays Offset 0
        op(72, &[19, 0, 24]); // RaysBlock.rays NonWritable
        op(71, &[21, 24]); // %rays NonWritable
        op(71, &[21, 34, 0]); // %rays DescriptorSet 0
        op(71, &[21, 33, 1]); // %rays Binding 1
        op(71, &[25, 34, 0]); // %tlas DescriptorSet 0
        op(71, &[25, 33, 0]); // %tlas Binding 0
        op(71, &[26, 6, 16]); // RuntimeArray<uvec4> ArrayStride 16
        op(71, &[27, 2]); // OutBlock Block
        op(72, &[27, 0, 35, 0]); // OutBlock.out Offset 0
        op(72, &[27, 0, 25]); // OutBlock.out NonReadable
        op(71, &[29, 25]); // %out NonReadable
        op(71, &[29, 34, 0]); // %out DescriptorSet 0
        op(71, &[29, 33, 2]); // %out Binding 2

        op(19, &[1]); // %1 = void
        op(33, &[2, 1]); // %2 = fn() -> void
        op(20, &[3]); // %3 = bool
        op(21, &[4, 32, 0]); // %4 = u32
        op(21, &[5, 32, 1]); // %5 = i32
        op(22, &[6, 32]); // %6 = f32
        op(23, &[7, 6, 2]); // %7 = vec2<f32>
        op(23, &[8, 6, 3]); // %8 = vec3<f32>
        op(23, &[9, 4, 3]); // %9 = uvec3
        op(23, &[10, 4, 4]); // %10 = uvec4

        op(32, &[11, 1, 9]); // %11 = ptr Input uvec3
        op(32, &[12, 1, 4]); // %12 = ptr Input u32
        op(59, &[11, 13, 1]); // %13 = var Input uvec3

        op(30, &[17, 10, 10, 10, 10]); // %17 = RayRec
        op(29, &[18, 17]); // %18 = RuntimeArray<RayRec>
        op(30, &[19, 18]); // %19 = RaysBlock
        op(32, &[20, 12, 19]); // %20 = ptr StorageBuffer RaysBlock
        op(59, &[20, 21, 12]); // %21 = var StorageBuffer RaysBlock
        op(32, &[22, 12, 10]); // %22 = ptr StorageBuffer uvec4

        op(5341, &[23]); // %23 = OpTypeAccelerationStructureKHR
        op(32, &[24, 0, 23]); // %24 = ptr UniformConstant AS
        op(59, &[24, 25, 0]); // %25 = var UniformConstant AS

        op(29, &[26, 10]); // %26 = RuntimeArray<uvec4>
        op(30, &[27, 26]); // %27 = OutBlock
        op(32, &[28, 12, 27]); // %28 = ptr StorageBuffer OutBlock
        op(59, &[28, 29, 12]); // %29 = var StorageBuffer OutBlock

        op(4472, &[30]); // %30 = OpTypeRayQueryKHR
        op(32, &[31, 7, 30]); // %31 = ptr Function RayQueryKHR

        op(43, &[4, 32, 0]); // %32 = u32 0
        op(43, &[4, 33, 1]); // %33 = u32 1 (RayFlagsOpaqueKHR, CommittedTriangle)
        op(43, &[4, 34, 0xFF]); // %34 = u32 0xFF (cull mask)
        op(43, &[4, 35, MISS]); // %35 = u32 0xFFFF_FFFF
        op(43, &[5, 36, 0]); // %36 = i32 0
        op(43, &[5, 37, 1]); // %37 = i32 1 (Committed intersection scope)
        op(43, &[6, 38, 0]); // %38 = f32 0.0 (tmin)

        op(54, &[1, 40, 0, 2]);
        op(248, &[41]); // %41 = entry label
        op(59, &[31, 42, 7]); // %42 = var Function RayQueryKHR

        op(65, &[12, 43, 13, 32]); // %43 = &gl_gid.x
        op(61, &[4, 44, 43]); // %44 = gid
        op(68, &[4, 45, 21, 0]); // %45 = OpArrayLength %rays 0
        op(174, &[3, 46, 44, 45]); // %46 = gid >= len
        op(247, &[48, 0]); // OpSelectionMerge %48 None
        op(250, &[46, 47, 48]); // OpBranchConditional %46 %47 %48
        op(248, &[47]); // %47 = early return
        op(253, &[]); // OpReturn

        op(248, &[48]); // %48 = in-bounds
        op(65, &[22, 49, 21, 36, 44, 36]); // &rays[gid].a
        op(61, &[10, 50, 49]); // %50 = a (uvec4)
        op(65, &[22, 51, 21, 36, 44, 37]); // &rays[gid].b
        op(61, &[10, 52, 51]); // %52 = b (uvec4)

        op(79, &[9, 53, 50, 50, 0, 1, 2]); // %53 = a.xyz (uvec3)
        op(124, &[8, 54, 53]); // %54 = origin (vec3)
        op(81, &[4, 55, 50, 3]); // %55 = a.w (tmax_bits)
        op(124, &[6, 56, 55]); // %56 = tmax (f32)
        op(79, &[9, 57, 52, 52, 0, 1, 2]); // %57 = b.xyz (uvec3)
        op(124, &[8, 58, 57]); // %58 = dir (vec3)

        op(61, &[23, 59, 25]); // %59 = load tlas
        op(4473, &[42, 59, 33, 34, 54, 38, 58, 56]);
        op(249, &[60]); // OpBranch %60 (loop header)

        op(248, &[60]); // %60 = loop header
        op(246, &[63, 62, 0]); // OpLoopMerge %63 %62 None
        op(249, &[61]); // OpBranch %61
        op(248, &[61]); // %61 = body
        op(4477, &[3, 64, 42]); // %64 = OpRayQueryProceedKHR %rq
        op(250, &[64, 62, 63]); // if proceed -> continue(%62), else merge(%63)
        op(248, &[62]); // %62 = continue
        op(249, &[60]); // OpBranch %60

        op(248, &[63]); // %63 = after loop
        op(80, &[10, 65, 35, 55, 32, 32]); // %65 = miss result
        op(4479, &[4, 66, 42, 37]); // %66 = OpRayQueryGetIntersectionTypeKHR %rq Committed
        op(170, &[3, 67, 66, 33]); // %67 = hitType == 1 (CommittedTriangle)
        op(247, &[69, 0]); // OpSelectionMerge %69 None
        op(250, &[67, 68, 69]); // if hit -> %68, else %69

        op(248, &[68]); // %68 = hit block
        op(6023, &[4, 70, 42, 37]); // %70 = prim_id (u32)
        if instanced {
            op(6019, &[4, 81, 42, 37]); // %81 = instance custom index
            op(128, &[4, 82, 81, 70]); // %82 = custom index + prim_id
        }
        op(6018, &[6, 71, 42, 37]); // %71 = t (f32)
        op(124, &[4, 72, 71]); // %72 = t_bits
        op(6024, &[7, 73, 42, 37]); // %73 = bary (vec2)
        op(81, &[6, 74, 73, 0]); // %74 = bary.x
        op(124, &[4, 75, 74]); // %75 = u_bits
        op(81, &[6, 76, 73, 1]); // %76 = bary.y
        op(124, &[4, 77, 76]); // %77 = v_bits
        op(80, &[10, 78, if instanced { 82 } else { 70 }, 72, 75, 77]); // %78 = hit uvec4
        op(249, &[69]); // OpBranch %69

        op(248, &[69]); // %69 = merge
        op(245, &[10, 79, 65, 63, 78, 68]); // %79 = OpPhi (%65 from %63, %78 from %68)
        op(65, &[22, 80, 29, 36, 44]); // %80 = &out[gid]
        op(62, &[80, 79]); // OpStore %80 %79
        op(253, &[]); // OpReturn
        op(56, &[]); // OpFunctionEnd
        w
    }

    pub fn interpret(bvh: &ConsoleBvh4, rays: &[Ray], limit: u64) -> Result<(Vec<[u32; 4]>, f64), String> {
        let code = walk_code();
        let program = Program::new(&code, true).expect("walk program decodes");
        let round_page = |n: usize| (n.max(1) + PAGE - 1) & !(PAGE - 1);
        let mut nodes_bytes = bvh.bytes.clone();
        nodes_bytes.resize(round_page(nodes_bytes.len()), 0);
        let packed = pack_rays(rays);
        let mut ray_bytes: Vec<u8> = packed.iter().flat_map(|w| w.to_le_bytes()).collect();
        ray_bytes.resize(round_page(ray_bytes.len()), 0);
        let out_bytes = round_page(rays.len() * 16);
        let push = walk_push(bvh, rays.len() as u32);

        let started = Instant::now();
        let mut shadow = Shadow::new(|addr, dst: &mut [u8]| {
            if addr >= WALK_NODES && addr + dst.len() as u64 <= WALK_NODES + nodes_bytes.len() as u64 {
                let off = (addr - WALK_NODES) as usize;
                dst.copy_from_slice(&nodes_bytes[off..off + dst.len()]);
                true
            } else if addr >= WALK_RAYS && addr + dst.len() as u64 <= WALK_RAYS + ray_bytes.len() as u64 {
                let off = (addr - WALK_RAYS) as usize;
                dst.copy_from_slice(&ray_bytes[off..off + dst.len()]);
                true
            } else if addr >= WALK_OUT && addr + dst.len() as u64 <= WALK_OUT + out_bytes as u64 {
                dst.fill(0);
                true
            } else {
                false
            }
        });
        let ran = dispatch::Dispatch::new(&program, &WALK_IO, &push).run(groups(rays.len()), &mut shadow, limit);
        let elapsed_ns = started.elapsed().as_secs_f64() * 1e9;
        if let Some(stuck) = &ran.stuck {
            return Err(format!("interpreter trapped: {}", stuck.trap));
        }
        if ran.late {
            return Err("interpreter hit instruction limit".into());
        }
        let mut results = Vec::with_capacity(rays.len());
        for k in 0..rays.len() {
            let addr = WALK_OUT + (k as u64) * 16;
            let page = addr & !(PAGE as u64 - 1);
            let off = (addr - page) as usize;
            let written = shadow.written.get(&page).ok_or_else(|| format!("missing output page for ray {k}"))?;
            let words: [u32; 4] = std::array::from_fn(|w| {
                u32::from_le_bytes(written.bytes[off + 4 * w..off + 4 * w + 4].try_into().unwrap())
            });
            results.push(words);
        }
        Ok((results, elapsed_ns / rays.len() as f64))
    }

    pub fn place(ctx: &'static VkContext, bvh: &ConsoleBvh4, words: &[u32]) -> Runner {
        let round_page = |mut bytes: Vec<u8>, n: usize| {
            bytes.resize((n.max(1) + 0xffff) & !0xffff, 0);
            bytes
        };
        let rays: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let n = rays.len();
        let runs = [
            (WALK_NODES, round_page(bvh.bytes.clone(), bvh.bytes.len())),
            (WALK_RAYS, round_page(rays, n)),
            (WALK_OUT, round_page(Vec::new(), n / 4)),
        ];
        card::identity(ctx, &runs).expect(card::MAPPED)
    }

    pub fn on_card(runner: &Runner, options: &ShaderOptions, bvh: &ConsoleBvh4, rays: usize, warmup: u32, iters: u32) -> (Vec<[u32; 4]>, Vec<f64>) {
        let compiled = translate_gfx10_to_spirv(&walk_code(), options).expect("walk program translates");
        let pipeline = runner.pipeline(&compiled.words, true).expect("bvh64 walk pipeline");
        let push = walk_push(bvh, rays as u32);
        let out = unsafe { std::slice::from_raw_parts_mut(WALK_OUT as *mut u32, rays * 4) };
        out.fill(0x5a5a_5a5a);
        runner.dispatch_title(pipeline, &push, groups(rays)).expect("bvh64 walk dispatch");
        let results = out.as_chunks::<4>().0.to_vec();
        let times = runner.time_title(pipeline, &push, groups(rays), warmup, iters).expect("bvh64 walk timing");
        runner.destroy(pipeline);
        (results, times)
    }

    pub fn ray_query(runner: &Runner, tlas: VkAccelerationStructureKHR, words: &[u32], warmup: u32, iters: u32, instanced: bool) -> (Vec<[u32; 4]>, Vec<f64>) {
        let rays = words.len() / 16;
        let input = runner.buffer(rays * 64).expect("rq ray buffer");
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), input.mapped, rays * 64) };
        let output = runner.buffer(rays * 16).expect("rq output buffer");
        unsafe { std::ptr::write_bytes(output.mapped, 0x5a, rays * 16) };
        let seen = [
            Seen { binding: 0, held: Held::AccelerationStructure(tlas) },
            Seen { binding: 1, held: Held::Storage(&input) },
            Seen { binding: 2, held: Held::Storage(&output) },
        ];
        let pipeline = runner.native(&ray_query_spirv(instanced), 64, &seen).expect("ray_query pipeline");
        runner.dispatch_native(&pipeline, &seen, groups(rays)).expect("ray_query dispatch");
        let results = unsafe { std::slice::from_raw_parts(output.mapped.cast::<[u32; 4]>(), rays) }.to_vec();
        let times = runner.time_native(&pipeline, &seen, groups(rays), warmup, iters).expect("ray_query timing");
        runner.destroy_native(pipeline);
        (results, times)
    }

    pub struct Diff {
        pub total: usize,
        pub hits_a: usize,
        pub hits_b: usize,
        pub hit_miss_agree: usize,
        pub prim_agree: usize,
        pub shared_hits: usize,
        pub close_agree: usize,
        pub exact_bits: usize,
        pub max_dt: f32,
        pub max_duv: f32,
        pub wrong: Vec<usize>,
    }

    pub fn diff(a: &[[u32; 4]], b: &[[u32; 4]]) -> Diff {
        assert_eq!(a.len(), b.len());
        let mut s = Diff {
            total: a.len(),
            hits_a: 0,
            hits_b: 0,
            hit_miss_agree: 0,
            prim_agree: 0,
            shared_hits: 0,
            close_agree: 0,
            exact_bits: 0,
            max_dt: 0.0,
            max_duv: 0.0,
            wrong: Vec::new(),
        };
        for (k, (&wa, &wb)) in a.iter().zip(b).enumerate() {
            let ha = wa[0] != MISS;
            let hb = wb[0] != MISS;
            s.hits_a += usize::from(ha);
            s.hits_b += usize::from(hb);
            s.hit_miss_agree += usize::from(ha == hb);
            s.exact_bits += usize::from(wa == wb);
            let close = match (ha, hb) {
                (false, false) => true,
                (true, true) => {
                    s.shared_hits += 1;
                    let prim_same = wa[0] == wb[0];
                    s.prim_agree += usize::from(prim_same);
                    let (ta, tb) = (f32::from_bits(wa[1]), f32::from_bits(wb[1]));
                    let (ua, ub) = (f32::from_bits(wa[2]), f32::from_bits(wb[2]));
                    let (va, vb) = (f32::from_bits(wa[3]), f32::from_bits(wb[3]));
                    if prim_same {
                        s.max_dt = s.max_dt.max((ta - tb).abs());
                        s.max_duv = s.max_duv.max((ua - ub).abs()).max((va - vb).abs());
                    }
                    prim_same && near(ta, tb) && near(ua, ub) && near(va, vb)
                }
                _ => false,
            };
            s.close_agree += usize::from(close);
            if !close {
                s.wrong.push(k);
            }
        }
        s
    }

    pub fn print_diff(names: [&str; 2], a: &[[u32; 4]], b: &[[u32; 4]], rays: &[Ray], every: bool) -> bool {
        let d = diff(a, b);
        let [name_a, name_b] = names;
        println!(
            "diff {name_a} vs {name_b}: {}/{} hit/miss agree ({} differ; hits {} vs {}), {}/{} shared-hit prim agree, {}/{} close to 1e-4 ({} differ, max |dt|={:.2e}, max |duv|={:.2e}), {}/{} exact bits",
            d.hit_miss_agree,
            d.total,
            d.total - d.hit_miss_agree,
            d.hits_a,
            d.hits_b,
            d.prim_agree,
            d.shared_hits,
            d.close_agree,
            d.total,
            d.total - d.close_agree,
            d.max_dt,
            d.max_duv,
            d.exact_bits,
            d.total,
        );
        let fmt_hit = |w: [u32; 4]| -> String {
            if w[0] == MISS {
                format!("miss (tmax={:.4}, raw={w:08x?})", f32::from_bits(w[1]))
            } else {
                format!(
                    "hit prim={} t={:.6} uv=({:.5}, {:.5}) raw={w:08x?}",
                    w[0],
                    f32::from_bits(w[1]),
                    f32::from_bits(w[2]),
                    f32::from_bits(w[3])
                )
            }
        };
        let shown: Vec<usize> = if every { (0..d.total).collect() } else { d.wrong.iter().copied().take(5).collect() };
        for k in shown {
            let r = &rays[k];
            println!(
                "  ray {k}: tmax={} origin={:?} dir={:?}\n    {name_a}: {}\n    {name_b}: {}",
                r.tmax,
                r.origin,
                r.dir,
                fmt_hit(a[k]),
                fmt_hit(b[k]),
            );
        }
        d.close_agree == d.total
    }

    struct TimingStats {
        min_ns_per_ray: f64,
        median_ns_per_ray: f64,
        mean_ns_per_ray: f64,
        median_ms: f64,
    }

    fn summarize_timing(mut samples_ns: Vec<f64>, rays: usize) -> TimingStats {
        samples_ns.sort_by(f64::total_cmp);
        let n = samples_ns.len();
        let min = samples_ns[0];
        let median = if n % 2 == 1 { samples_ns[n / 2] } else { 0.5 * (samples_ns[n / 2 - 1] + samples_ns[n / 2]) };
        let mean = samples_ns.iter().sum::<f64>() / n as f64;
        let r = rays as f64;
        TimingStats {
            min_ns_per_ray: min / r,
            median_ns_per_ray: median / r,
            mean_ns_per_ray: mean / r,
            median_ms: median / 1e6,
        }
    }

    use pengvin_gpu::host_rt::pool::{AsSlabPool, OwnedAs, create_as_in_pool};

    struct HostAccel {
        tlas: OwnedAs,
        _blas: OwnedAs,
    }

    fn build_as(
        ctx: &'static VkContext,
        pool: &AsSlabPool,
        kind: u32,
        geometry: &VkAccelerationStructureGeometryKHR,
        count: u32,
    ) -> Result<OwnedAs, VkError> {
        let missing = |name: &str| VkError::Unsupported(name.into());
        let get_sizes = ctx
            .dev
            .get_acceleration_structure_build_sizes_khr
            .ok_or_else(|| missing("vkGetAccelerationStructureBuildSizesKHR"))?;
        let cmd_build = ctx.dev.cmd_build_acceleration_structures_khr.ok_or_else(|| missing("vkCmdBuildAccelerationStructuresKHR"))?;
        let scratch_align = ctx.scratch_alignment;

        let mut build = VkAccelerationStructureBuildGeometryInfoKHR {
            sType: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
            pNext: std::ptr::null(),
            r#type: kind,
            flags: VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
            mode: VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
            srcAccelerationStructure: VK_NULL_HANDLE,
            dstAccelerationStructure: VK_NULL_HANDLE,
            geometryCount: 1,
            pGeometries: geometry,
            ppGeometries: std::ptr::null(),
            scratchData: VkDeviceOrHostAddressKHR { deviceAddress: 0 },
        };
        let mut sizes = VkAccelerationStructureBuildSizesInfoKHR {
            sType: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
            pNext: std::ptr::null_mut(),
            accelerationStructureSize: 0,
            updateScratchSize: 0,
            buildScratchSize: 0,
        };
        unsafe { get_sizes(ctx.device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &build, &count, &mut sizes) };
        let accel = create_as_in_pool(ctx, pool, kind, sizes.accelerationStructureSize).map_err(VkError::Unsupported)?;
        let scratch = ctx.create_buffer(
            sizes.buildScratchSize.max(256) + scratch_align,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            true,
        )?;
        build.dstAccelerationStructure = accel.handle;
        build.scratchData = VkDeviceOrHostAddressKHR {
            deviceAddress: (scratch.device_address + scratch_align - 1) & !(scratch_align - 1),
        };
        let range = VkAccelerationStructureBuildRangeInfoKHR {
            primitiveCount: count,
            primitiveOffset: 0,
            firstVertex: 0,
            transformOffset: 0,
        };
        let range_ptr: *const VkAccelerationStructureBuildRangeInfoKHR = &range;
        let barrier = VkMemoryBarrier2::between(
            (VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR),
            (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR),
        );
        ctx.submit_one_shot(ctx.compute_queue(), |cmd| {
            unsafe {
                cmd_build(cmd, 1, &build, &range_ptr);
                ctx.barriers(cmd, &[barrier], &[], &[]);
            }
            Ok(())
        })?;
        Ok(accel)
    }

    impl HostAccel {
        fn build(ctx: &'static VkContext, tris: &[[[f32; 3]; 3]]) -> Result<Self, VkError> {
            let pool = AsSlabPool::new(ctx);
            let verts: Vec<f32> = tris.iter().flatten().flatten().copied().collect();
            let vertex_buf = ctx.create_buffer(
                (verts.len() as u64 * 4).max(64),
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                true,
            )?;
            unsafe { std::ptr::copy_nonoverlapping(verts.as_ptr().cast::<u8>(), vertex_buf.mapped, verts.len() * 4) };
            let blas_geom = VkAccelerationStructureGeometryKHR {
                sType: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
                pNext: std::ptr::null(),
                geometryType: VK_GEOMETRY_TYPE_TRIANGLES_KHR,
                geometry: VkAccelerationStructureGeometryDataKHR {
                    triangles: VkAccelerationStructureGeometryTrianglesDataKHR {
                        sType: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
                        pNext: std::ptr::null(),
                        vertexFormat: VK_FORMAT_R32G32B32_SFLOAT,
                        vertexData: VkDeviceOrHostAddressConstKHR { deviceAddress: vertex_buf.device_address },
                        vertexStride: 12,
                        maxVertex: (tris.len() * 3 - 1) as u32,
                        indexType: VK_INDEX_TYPE_NONE_KHR,
                        indexData: VkDeviceOrHostAddressConstKHR { deviceAddress: 0 },
                        transformData: VkDeviceOrHostAddressConstKHR { deviceAddress: 0 },
                    },
                },
                flags: VK_GEOMETRY_OPAQUE_BIT_KHR,
            };
            let blas = build_as(ctx, &pool, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, &blas_geom, tris.len() as u32)?;
            let instance_buf = ctx.create_buffer(
                size_of::<VkAccelerationStructureInstanceKHR>() as u64,
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                true,
            )?;
            let inst = VkAccelerationStructureInstanceKHR {
                transform: VkTransformMatrixKHR {
                    matrix: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
                },
                instanceCustomIndexAndMask: 0xFF << 24,
                instanceShaderBindingTableRecordOffsetAndFlags: 0,
                accelerationStructureReference: blas.bda,
            };
            unsafe { std::ptr::write(instance_buf.mapped.cast::<VkAccelerationStructureInstanceKHR>(), inst) };
            let tlas_geom = VkAccelerationStructureGeometryKHR {
                sType: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
                pNext: std::ptr::null(),
                geometryType: VK_GEOMETRY_TYPE_INSTANCES_KHR,
                geometry: VkAccelerationStructureGeometryDataKHR {
                    instances: VkAccelerationStructureGeometryInstancesDataKHR {
                        sType: VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                        pNext: std::ptr::null(),
                        arrayOfPointers: VK_FALSE,
                        data: VkDeviceOrHostAddressConstKHR { deviceAddress: instance_buf.device_address },
                    },
                },
                flags: VK_GEOMETRY_OPAQUE_BIT_KHR,
            };
            let tlas = build_as(ctx, &pool, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, &tlas_geom, 1)?;
            Ok(Self { tlas, _blas: blas })
        }
    }

    pub fn run(cfg: &Config) -> bool {
        let tris = build_triangles(cfg.triangles);
        let bvh = build_bvh4(&tris);
        let rays = build_rays(cfg.rays);
        println!(
            "walk scene: {} triangles, {} BVH4 box32 nodes (depth {}, {} KiB), {} rays (interpreter diff over {} rays), {} timed iters (+{} warmup)",
            tris.len(),
            bvh.internal_nodes,
            bvh.max_depth,
            bvh.bytes.len().div_ceil(1024),
            rays.len(),
            cfg.diff_rays,
            cfg.iters,
            cfg.warmup,
        );

        let (interp_out, interp_ns_per_ray) = interpret(&bvh, &rays[..cfg.diff_rays], 1 << 20).expect("interpreter walk");
        let interp_hits = interp_out.iter().filter(|w| w[0] != MISS).count();
        println!(
            "  (a) interpreter: {} rays, {} hits, {:.1} ns/ray (CPU wall)",
            cfg.diff_rays, interp_hits, interp_ns_per_ray
        );

        if cfg.only_cpu {
            let options = shader_options(WALK_IO, Target { gfx: HostGfx::Gfx10_3, ..Target::default() });
            let compiled = translate_gfx10_to_spirv(&walk_code(), &options).expect("walk program translates");
            println!(
                "offline check ok: bvh64 SPIR-V {} words, ray_query SPIR-V {} words (no Vulkan opened)",
                compiled.words.len(),
                ray_query_spirv(false).len()
            );
            return true;
        }

        let ctx = VkContext::global().expect("Vulkan");
        let host = ctx.host().generation().unwrap_or(HostGfx::Gfx12);
        let words = pack_rays(&rays);
        let runner = place(ctx, &bvh, &words);
        println!(
            "device: {} ({host:?}), timestamp_period={:.2} ns, VK_KHR_acceleration_structure={}, VK_KHR_ray_query={}",
            ctx.device_name, ctx.properties.limits.timestamp_period, ctx.extensions.acceleration_structure, ctx.extensions.ray_query
        );

        let options = shader_options(WALK_IO, Target {
            ray_nodes: if cfg.lowered { RayNodes::Lowered } else { RayNodes::Native },
            rdna1_box_unroll: !cfg.loop_boxes,
            rdna1_box_keys: !cfg.float_order,
            rtz_f32: ctx.host().base_target().rtz_f32,
            ..ctx.host().shader_facts.target(host)
        });
        if cfg.lowered && host == HostGfx::Gfx10_1 {
            println!("RDNA1: RTZ {}, unrolled {}, integer keys {}", options.target.rtz_f32,
                options.target.rdna1_box_unroll, options.target.rdna1_box_keys);
        }
        let (bvh_out, bvh_times) = on_card(&runner, &options, &bvh, rays.len(), cfg.warmup, cfg.iters);
        let bvh_stats = summarize_timing(bvh_times, rays.len());
        let ok = print_diff(["interpreter", "bvh64"], &interp_out, &bvh_out[..cfg.diff_rays], &rays, cfg.every);

        let mut rq_stats: Option<TimingStats> = None;
        let mut rq_hits: Option<usize> = None;
        if cfg.no_ray_query {
            println!("  (c) ray_query: skipped (--no-ray-query)");
        } else if !ctx.extensions.acceleration_structure || !ctx.extensions.ray_query {
            println!(
                "  (c) ray_query: unavailable on {} (acceleration_structure={}, ray_query={})",
                ctx.device_name, ctx.extensions.acceleration_structure, ctx.extensions.ray_query
            );
        } else {
            let accel = HostAccel::build(ctx, &tris).expect("build host BLAS/TLAS");
            let (rq_out, rq_times) = ray_query(&runner, accel.tlas.handle, &words, cfg.warmup, cfg.iters, false);
            drop(accel);
            rq_hits = Some(rq_out.iter().filter(|w| w[0] != MISS).count());
            rq_stats = Some(summarize_timing(rq_times, rays.len()));
            print_diff(["interpreter", "ray_query"], &interp_out, &rq_out[..cfg.diff_rays], &rays, cfg.every);
            print_diff(["bvh64", "ray_query"], &bvh_out, &rq_out, &rays, cfg.every);
            // Report any hit/miss divergence loudly, but only fail exit status if interpreter vs bvh64 disagrees
            // (ray_query may have known f32 box/edge tie deltas on grazing rays, which are measured here).
        }

        let bvh_hits = bvh_out.iter().filter(|w| w[0] != MISS).count();
        println!("\n| path | rays | hits | median ns/ray | min ns/ray | mean ns/ray | median ms |");
        println!("|---|---:|---:|---:|---:|---:|---:|");
        println!(
            "| interpreter (CPU) | {} | {} | {:.2} | - | {:.2} | {:.3} |",
            cfg.diff_rays,
            interp_hits,
            interp_ns_per_ray,
            interp_ns_per_ray,
            interp_ns_per_ray * cfg.diff_rays as f64 / 1e6,
        );
        println!(
            "| bvh64 (GPU) | {} | {} | {:.3} | {:.3} | {:.3} | {:.4} |",
            rays.len(),
            bvh_hits,
            bvh_stats.median_ns_per_ray,
            bvh_stats.min_ns_per_ray,
            bvh_stats.mean_ns_per_ray,
            bvh_stats.median_ms,
        );
        if let (Some(stats), Some(hits)) = (rq_stats, rq_hits) {
            println!(
                "| ray_query (GPU) | {} | {} | {:.3} | {:.3} | {:.3} | {:.4} |",
                rays.len(),
                hits,
                stats.median_ns_per_ray,
                stats.min_ns_per_ray,
                stats.mean_ns_per_ray,
                stats.median_ms,
            );
            println!(
                "ratio bvh64 / ray_query (median): {:.2}x ({:.3} vs {:.3} ns/ray)",
                bvh_stats.median_ns_per_ray / stats.median_ns_per_ray.max(1e-9),
                bvh_stats.median_ns_per_ray,
                stats.median_ns_per_ray,
            );
        }
        ok
    }
}

mod host_rt_check {
    use super::walk::*;
    use super::*;
    use pengvin_gpu::host_rt::{
        D3D12_AS_TYPE_BOTTOM_LEVEL, D3D12_AS_TYPE_TOP_LEVEL, D3D12_BUILD_FLAG_PERFORM_UPDATE,
        D3D12_COPY_MODE_CLONE, D3D12_COPY_MODE_COMPACT, D3D12_POSTBUILD_COMPACTED_SIZE,
        HostRtEngine, MESHLET_FLIP_WINDING_BIT, OwnedBuild, OwnedGeometry, ROCKSTAR_MESHLET_IFMT,
        ROCKSTAR_QUANT24_VFMT, XboxBuildInputs,
    };

    type Xfm = [[f32; 4]; 3];
    type Grid = (Vec<[f32; 3]>, Vec<[u32; 3]>);

    const BLAS0_XFM: Xfm = [[0.8, -0.6, 0.0, 0.25], [0.6, 0.8, 0.0, -0.15], [0.0, 0.0, 1.0, 0.1]];
    const BLAS1_XFM: Xfm = [[1.0, 0.0, 0.0, -0.3], [0.0, 0.7, -0.7, 0.2], [0.0, 0.7, 0.7, -0.1]];
    const INSTANCES: [Xfm; 7] = [
        [[1.0, 0.0, 0.0, -3.5], [0.0, 1.0, 0.0, -2.5], [0.0, 0.0, 1.0, 0.0]],
        [[1.0, 0.0, 0.0, 3.2], [0.0, 1.0, 0.0, -2.2], [0.0, 0.0, 1.0, 0.5]],
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -2.5]],
        [[1.0, 0.0, 0.0, -3.0], [0.0, 1.0, 0.0, 2.8], [0.0, 0.0, 1.0, 1.0]],
        [[1.0, 0.0, 0.0, 3.0], [0.0, 1.0, 0.0, 2.6], [0.0, 0.0, 1.0, -1.0]],
        [[0.0, -1.0, 0.0, 0.2], [1.0, 0.0, 0.0, 3.2], [0.0, 0.0, 1.0, 2.5]],
        [[1.0, 0.0, 0.0, 0.0], [0.0, 0.8, -0.6, -3.0], [0.0, 0.6, 0.8, 2.2]],
    ];

    fn apply_xfm(m: &Xfm, p: [f32; 3]) -> [f32; 3] {
        [
            m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
            m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
            m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
        ]
    }

    fn make_grid_mesh(cols: usize, rows: usize, scale: f32) -> Grid {
        let mut verts = Vec::with_capacity((cols + 1) * (rows + 1));
        for r in 0..=rows {
            for c in 0..=cols {
                let u = (c as f32 / cols as f32) * 2.0 - 1.0;
                let v = (r as f32 / rows as f32) * 2.0 - 1.0;
                let z = 0.25 * (u * 2.0).sin() * (v * 2.0).cos();
                verts.push([u * scale, v * scale, z * scale]);
            }
        }
        let mut tris = Vec::with_capacity(cols * rows * 2);
        for r in 0..rows {
            for c in 0..cols {
                let i0 = (r * (cols + 1) + c) as u32;
                let i1 = i0 + 1;
                let i2 = i0 + (cols + 1) as u32;
                let i3 = i2 + 1;
                tris.push([i0, i1, i2]);
                tris.push([i1, i3, i2]);
            }
        }
        (verts, tris)
    }

    fn encode_quant24(verts: &[[f32; 3]]) -> (Vec<u8>, Vec<[f32; 3]>) {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for v in verts {
            for c in 0..3 {
                min[c] = min[c].min(v[c]);
                max[c] = max[c].max(v[c]);
            }
        }
        let limit = [65_535.0, 16_777_215.0, 16_777_215.0];
        let step: [f32; 3] = std::array::from_fn(|c| (max[c] - min[c]).max(1e-6) / limit[c]);
        let mut bytes = Vec::with_capacity(32 + verts.len() * 8);
        for field in [min, step] {
            bytes.extend(field.into_iter().rev().flat_map(f32::to_le_bytes));
            bytes.extend([0; 4]);
        }
        let mut snapped = Vec::with_capacity(verts.len());
        for v in verts {
            let q: [u32; 3] = std::array::from_fn(|c| ((v[c] - min[c]) / step[c]).round().clamp(0.0, limit[c]) as u32);
            snapped.push(std::array::from_fn(|c| q[c] as f32 * step[c] + min[c]));
            let [x, y, z] = q;
            bytes.extend_from_slice(&((z << 8) | (y & 0xff)).to_le_bytes());
            bytes.extend_from_slice(&((x << 16) | (y >> 8)).to_le_bytes());
        }
        (bytes, snapped)
    }

    fn encode_meshlet_ib(tris: &[[u32; 3]], vcount: usize) -> Vec<u8> {
        assert!(vcount <= 128);
        let mut out = Vec::new();
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(tris.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&[0u8; 16]);
        for &[i0, i1, i2] in tris {
            let packed = (i0 & 0x7F) | ((i1 & 0x7F) << 7) | ((i2 & 0x7F) << 14);
            out.extend_from_slice(&packed.to_le_bytes());
        }
        for v in 0..vcount {
            out.extend_from_slice(&(v as u16).to_le_bytes());
        }
        out
    }

    fn corners(verts: &[[f32; 3]], tris: &[[u32; 3]], f: impl Fn([f32; 3]) -> [f32; 3]) -> Vec<[[f32; 3]; 3]> {
        tris.iter().map(|t| t.map(|i| f(verts[i as usize]))).collect()
    }

    fn short(tris: &[[u32; 3]]) -> Vec<u16> {
        tris.iter().flat_map(|t| t.map(|i| i as u16)).collect()
    }

    struct Scene {
        grids: [Grid; 6],
        moved: Vec<[f32; 3]>,
        quant24: Vec<u8>,
        meshlets: Vec<u8>,
        bases: Vec<u32>,
        world: Vec<[[f32; 3]; 3]>,
    }

    impl Scene {
        fn build() -> Self {
            let grids = [(6, 6, 1.4), (5, 5, 1.3), (6, 6, 1.5), (5, 5, 1.2), (6, 5, 1.2), (5, 5, 1.3)]
                .map(|(cols, rows, scale)| make_grid_mesh(cols, rows, scale));
            let moved: Vec<[f32; 3]> = grids[3].0.iter().map(|p| [p[0] * 1.15, p[1] + 0.35, p[2] - 0.2]).collect();
            let (raw, tris) = &grids[2];
            let (quant24, snapped) = encode_quant24(raw);
            let meshlets = encode_meshlet_ib(tris, raw.len());
            let flipped: Vec<_> = tris.iter().map(|&[a, b, c]| [c, b, a]).collect();
            let local = [
                corners(&grids[0].0, &grids[0].1, |p| apply_xfm(&BLAS0_XFM, p)),
                corners(&grids[1].0, &grids[1].1, |p| apply_xfm(&BLAS1_XFM, p)),
                corners(&snapped, &flipped, |p| p),
                corners(&moved, &grids[3].1, |p| p),
                corners(&grids[4].0, &grids[4].1, |p| p),
                corners(&grids[4].0, &grids[4].1, |p| p),
                corners(&grids[5].0, &grids[5].1, |p| p),
            ];
            let (mut world, mut bases) = (Vec::new(), Vec::new());
            for (tris, xfm) in local.iter().zip(&INSTANCES) {
                bases.push(world.len() as u32);
                world.extend(tris.iter().map(|t| t.map(|p| apply_xfm(xfm, p))));
            }
            Self { grids, moved, quant24, meshlets, bases, world }
        }
    }

    fn rays(count: usize) -> Vec<Ray> {
        let mut rng = Rng(0x9e37_79b9);
        let tmaxes = [100.0f32, 1000.0, 12.0, 6.5, 50.0, 1000.0, 16.0, 25.0];
        (0..count)
            .map(|k| {
                let u = rng.within(-5.5, 5.5);
                let v = rng.within(-5.5, 5.5);
                let origin = on_face((k / 16) % 6, u, v);
                let aim = if k % 4 != 3 {
                    let m = INSTANCES[k % INSTANCES.len()];
                    [
                        m[0][3] + rng.within(-0.85, 0.85),
                        m[1][3] + rng.within(-0.85, 0.85),
                        m[2][3] + rng.within(-0.85, 0.85),
                    ]
                } else {
                    [rng.within(-5.5, 5.5), rng.within(-5.5, 5.5), rng.within(-5.5, 5.5)]
                };
                let d = [aim[0] - origin[0], aim[1] - origin[1], aim[2] - origin[2]];
                let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt().max(1e-6);
                Ray { tmax: tmaxes[k % tmaxes.len()], origin, dir: [d[0] / n, d[1] / n, d[2] / n] }
            })
            .collect()
    }

    fn upload(ctx: &'static VkContext, bytes: &[u8]) -> Result<VkBufferAlloc, VkError> {
        let alloc = ctx.create_buffer(
            (bytes.len() as u64).max(64),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            true,
        )?;
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), alloc.mapped, bytes.len()) };
        Ok(alloc)
    }

    fn to_bytes<T: Copy>(slice: &[T]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
    }

    const VA_B0: u64 = 0x1_0000_0000;
    const VA_B1: u64 = 0x1_0001_0000;
    const VA_B2: u64 = 0x1_0002_0000;
    const VA_B3: u64 = 0x1_0003_0000;
    const VA_B4_SRC: u64 = 0x1_0004_0000;
    const VA_B4_COMPACT: u64 = 0x1_0005_0000;
    const VA_B4_CLONE: u64 = 0x1_0006_0000;
    const VA_B5_REHYDRATE: u64 = 0x1_0007_0000;
    const VA_TLAS: u64 = 0x1_0010_0000;

    pub fn run(args: &[String]) -> bool {
        let cfg = parse_args(args, true);
        let scene = Scene::build();
        let bvh = build_bvh4(&scene.world);
        let rays = rays(cfg.rays);
        println!(
            "host-rt scene: {} world triangles across 7 instances, {} console box32 nodes (depth {}), {} rays",
            scene.world.len(),
            bvh.internal_nodes,
            bvh.max_depth,
            rays.len()
        );

        let (interp_out, _) = interpret(&bvh, &rays, 1 << 24).expect("interpreter walk");
        if cfg.only_cpu {
            let hits = interp_out.iter().filter(|r| r[0] != MISS).count();
            println!("interpreter: {hits}/{} hits", rays.len());
            return true;
        }

        let ctx = VkContext::global().expect("Vulkan");
        assert!(
            ctx.extensions.acceleration_structure && ctx.extensions.ray_query,
            "GPU lacks VK_KHR_acceleration_structure / VK_KHR_ray_query"
        );
        let host = ctx.host().generation().unwrap_or(HostGfx::Gfx12);
        let words = pack_rays(&rays);
        let runner = place(ctx, &bvh, &words);
        let options = shader_options(WALK_IO, ctx.host().shader_facts.target(host));
        let (bvh64_out, bvh64_ns) = on_card(&runner, &options, &bvh, rays.len(), cfg.warmup, cfg.iters);

        let mut engine = HostRtEngine::new(ctx).expect("HostRtEngine");
        let mut bufs: Vec<VkBufferAlloc> = Vec::new();
        let mut up = |bytes: &[u8]| {
            let alloc = upload(ctx, bytes).unwrap();
            let at = alloc.device_address;
            bufs.push(alloc);
            at
        };
        let [g0, g1, g2, g3, g4, g5] = &scene.grids;
        let mut padded = vec![0u8; 4];
        padded.extend_from_slice(to_bytes(&BLAS1_XFM));
        let (b0_vb, b0_ib, b0_xfm) = (up(to_bytes(&g0.0)), up(to_bytes(&short(&g0.1))), up(to_bytes(&BLAS0_XFM)));
        let (b1_vb, b1_ib, b1_xfm) = (up(to_bytes(&g1.0)), up(to_bytes(&g1.1)), up(&padded));
        let (b2_vb, b2_ib) = (up(&scene.quant24), up(&scene.meshlets));
        let (b3_vb_init, b3_vb_upd, b3_ib) = (up(to_bytes(&g3.0)), up(to_bytes(&scene.moved)), up(to_bytes(&short(&g3.1))));
        let (b4_vb, b4_ib) = (up(to_bytes(&g4.0)), up(to_bytes(&short(&g4.1))));
        let (b5_vb, b5_ib) = (up(to_bytes(&g5.0)), up(to_bytes(&short(&g5.1))));

        let geometry = |transform3x4: u64, index_format: u32, vertex_format: u32, grid: &Grid, index_buffer: u64, vertex_buffer: u64, vertex_stride: u64| {
            OwnedGeometry::Triangles {
                flags: 1,
                transform3x4,
                index_format,
                vertex_format,
                index_count: grid.1.len() as u32 * 3,
                vertex_count: grid.0.len() as u32,
                index_buffer,
                vertex_buffer,
                vertex_stride,
            }
        };
        let r16 = |grid: &Grid, ib: u64, vb: u64| geometry(0, 57, 6, grid, ib, vb, 12);
        let build = |dest_va: u64, source_va: u64, flags: u32, geometries: Vec<OwnedGeometry>| OwnedBuild {
            dest_va,
            source_va,
            scratch_va: 0,
            is_tlas: false,
            is_rehydrate: false,
            flags,
            num_descs: 1,
            instance_descs_va: 0,
            geometries,
            postbuild: Vec::new(),
        };

        let b0_geom = geometry(b0_xfm, 57, 6, g0, b0_ib, b0_vb, 12);
        let prebuild_blas = engine
            .prebuild_info(
                &XboxBuildInputs { kind: D3D12_AS_TYPE_BOTTOM_LEVEL, flags: 4, num_descs: 1, descs_layout: 0, descs: 0 },
                std::slice::from_ref(&b0_geom),
            )
            .expect("prebuild_info BLAS");
        assert!(prebuild_blas.result_data_max_size >= 256);

        let batch1 = vec![
            build(VA_B0, 0, 4, vec![b0_geom]),
            build(VA_B1, 0, 4, vec![geometry(b1_xfm + 4, 42, 6, g1, b1_ib, b1_vb, 12)]),
            build(VA_B2, 0, 4, vec![geometry(
                0,
                ROCKSTAR_MESHLET_IFMT,
                ROCKSTAR_QUANT24_VFMT,
                g2,
                b2_ib,
                b2_vb + 32,
                8 | MESHLET_FLIP_WINDING_BIT,
            )]),
            build(VA_B3, 0, 1 | 4, vec![r16(g3, b3_ib, b3_vb_init)]),
            OwnedBuild { postbuild: vec![(0, D3D12_POSTBUILD_COMPACTED_SIZE)], ..build(VA_B4_SRC, 0, 2 | 4, vec![r16(g4, b4_ib, b4_vb)]) },
            OwnedBuild { is_rehydrate: true, ..build(VA_B5_REHYDRATE, 0, 4, vec![r16(g5, b5_ib, b5_vb)]) },
        ];

        let mut held1 = None;
        ctx.submit_one_shot(ctx.compute_queue(), |cmd| {
            let (_, pinned) = engine.record_build_batch(cmd, &batch1).map_err(VkError::Unsupported)?;
            held1 = Some(pinned);
            Ok(())
        })
        .expect("HostRtEngine batch 1");
        drop(held1);

        let update_b3 = build(VA_B3, VA_B3, 1 | 4 | D3D12_BUILD_FLAG_PERFORM_UPDATE, vec![r16(g3, b3_ib, b3_vb_upd)]);
        let instances: Vec<VkAccelerationStructureInstanceKHR> =
            [VA_B0, VA_B1, VA_B2, VA_B3, VA_B4_COMPACT, VA_B4_CLONE, VA_B5_REHYDRATE]
                .into_iter()
                .zip(INSTANCES)
                .zip(&scene.bases)
                .map(|((console_va, matrix), &base)| VkAccelerationStructureInstanceKHR {
                    transform: VkTransformMatrixKHR { matrix },
                    instanceCustomIndexAndMask: (base & 0x00FF_FFFF) | (0xFF << 24),
                    instanceShaderBindingTableRecordOffsetAndFlags: 0,
                    accelerationStructureReference: console_va,
                })
                .collect();
        let inst_buf = up(to_bytes(&instances));
        let tlas_build = OwnedBuild {
            is_tlas: true,
            num_descs: instances.len() as u32,
            instance_descs_va: inst_buf,
            ..build(VA_TLAS, 0, 4, Vec::new())
        };
        let _ = engine
            .prebuild_info(
                &XboxBuildInputs {
                    kind: D3D12_AS_TYPE_TOP_LEVEL,
                    flags: 4,
                    num_descs: instances.len() as u32,
                    descs_layout: 0,
                    descs: inst_buf,
                },
                &[],
            )
            .expect("prebuild_info TLAS");

        let mut held2 = pengvin_gpu::host_rt::pool::PinnedResources::default();
        ctx.submit_one_shot(ctx.compute_queue(), |cmd| {
            let (_, p_upd) = engine.record_build(cmd, &update_b3).map_err(VkError::Unsupported)?;
            held2.extend(p_upd);
            let (_, p_cmp) = engine
                .record_copy(cmd, VA_B4_COMPACT, VA_B4_SRC, D3D12_COPY_MODE_COMPACT)
                .map_err(VkError::Unsupported)?;
            held2.extend(p_cmp);
            let (_, p_cln) = engine
                .record_copy(cmd, VA_B4_CLONE, VA_B4_SRC, D3D12_COPY_MODE_CLONE)
                .map_err(VkError::Unsupported)?;
            held2.extend(p_cln);
            let (_, p_tl) = engine.record_build(cmd, &tlas_build).map_err(VkError::Unsupported)?;
            held2.extend(p_tl);
            Ok(())
        })
        .expect("HostRtEngine update/copy/tlas");
        drop(held2);

        let tlas = engine.lookup_tlas(VA_TLAS).expect("host TLAS registered");
        let (rq_out, rq_ns) = ray_query(&runner, tlas.handle, &words, cfg.warmup, cfg.iters, true);

        let stats = engine.stats();
        println!(
            "HostRtEngine stats: prebuild={} blas={} updates={} rehydrates={} tlas={} copies={} quant24={} meshlet={} xfm_copies={} failures={}",
            stats.prebuild_calls,
            stats.blas_builds,
            stats.blas_updates,
            stats.blas_rehydrates,
            stats.tlas_builds,
            stats.copies,
            stats.quant24_dispatches,
            stats.meshlet_dispatches,
            stats.transform_copies,
            stats.failures
        );
        let c = stats.compact_blas;
        println!(
            "HostRtEngine BLAS compaction: requests={} shrunk={} kept={} (not_allowed={} size_unknown={} not_smaller={}) pre={}B post={}B saved={}B; compact sources still live={}B; live AS={}B",
            c.requests,
            c.shrunk,
            c.kept(),
            c.not_allowed,
            c.size_unknown,
            c.not_smaller,
            c.src_bytes,
            c.dst_bytes,
            c.saved_bytes(),
            stats.compact_src_live_bytes,
            stats.live_as_bytes
        );

        let ok1 = print_diff(["interpreter", "bvh64"], &interp_out, &bvh64_out, &rays, cfg.every);
        let ok2 = print_diff(["interpreter", "host_rt"], &interp_out, &rq_out, &rays, cfg.every);
        let ok3 = print_diff(["bvh64", "host_rt"], &bvh64_out, &rq_out, &rays, cfg.every);
        let median = |mut v: Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v.get(v.len() / 2).copied().unwrap_or(0.0)
        };
        let bvh_med = median(bvh64_ns);
        let rq_med = median(rq_ns);
        println!(
            "timing (median over {} iters): bvh64={:.3} ms ({:.2} ns/ray), host_rt={:.3} ms ({:.2} ns/ray)",
            cfg.iters,
            bvh_med / 1e6,
            bvh_med / rays.len() as f64,
            rq_med / 1e6,
            rq_med / rays.len() as f64
        );

        ok1 && ok2 && ok3 && stats.failures == 0
    }
}
