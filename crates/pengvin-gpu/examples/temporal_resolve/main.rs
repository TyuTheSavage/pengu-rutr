//! RDNA 2/3/4 replay of screen probe temporal resolve (S22).
//! Run on patched RADV with a local copy of the title.
//! `cargo run --release -p pengvin-gpu --example temporal_resolve -- GAME_DIR`
//! Add `--random 2048` for the larger sweep, `--mip 1` for nonzero
//! input mip levels, or `--time` for isolated synthetic timings.
//! `--random 4096 --edges` biases the sweep toward rejection and packing boundaries.
//! By default the reference uses fast shaders off. For independent exports,
//! supply `--stock-module` from a translator checkout with the same GI correction.
//! Timing also requires `--expected-module` from the production
//! candidate export. Both are checked against the production callback and
//! the normal build's raw-descriptor FTZ module before dispatch.
//! Repeat timings with --candidate-first to reverse pipeline creation order.

mod fixtures;
mod images;
mod probes;
mod replay;

use images::Host;
use pengvin_gpu::{
    d3d12x::precompile,
    vk::{
        NativeImage, VkContext,
        ffi::{VK_IMAGE_LAYOUT_GENERAL, VkPipeline},
        harness::Runner,
    },
};
use pengvin_shader::{HostGfx, Target};
use replay::{Arena, words as module};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

const BASE: u64 = 0x2000_0000;
const CANDIDATE: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/temporal_resolve.identity.ftz.spv"
));
const CANDIDATE_GFX103: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/temporal_resolve_gfx103.identity.ftz.spv"
));
const CANDIDATE_GFX11: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/temporal_resolve_gfx11.identity.ftz.spv"
));

impl Arena for Runner {
    const INDEXED: bool = false;
    type Slots = Host;
    fn runner(&self) -> &Runner {
        self
    }
    fn slots(&self) -> Host {
        Host
    }
    fn submit(&self, pipe: VkPipeline, d: &[u32], _: &Host, groups: [u32; 3]) -> bool {
        assert!(std::mem::size_of_val(d) <= 65536);
        // SAFETY: place mapped these bytes at BASE. Both dispatch and
        // readback are synchronous, and the inputs remain alive.
        unsafe {
            std::ptr::copy_nonoverlapping(d.as_ptr(), BASE as *mut u32, d.len());
        }
        self.dispatch_title(pipe, &replay::push(), groups).unwrap();
        let after = unsafe { std::slice::from_raw_parts(BASE as *const u32, d.len()) };
        after == d
    }
    fn mip_view(&self, _: &mut Host, incident: &NativeImage, base: u32) -> [u32; 8] {
        let mut desc = self
            .context()
            .sampled_image_tsharp(incident.default_view, VK_IMAGE_LAYOUT_GENERAL);
        assert_eq!(desc[3] >> 16 & 15, 4, "last mip must remain four");
        desc[3] = (desc[3] & !(15 << 12)) | (base << 12);
        desc
    }
    fn sample(&self, pipe: VkPipeline, groups: [u32; 3], name: &str, warm: bool) -> Vec<f64> {
        let push = replay::push();
        if warm {
            self.time_title(pipe, &push, groups, 8, 384).unwrap();
            return Vec::new();
        }
        // The empty fixture is short enough for submission gaps to disturb clocks.
        // Keep both arms busy longer before and during its timestamp sample.
        let (warmup, samples) = replay::dispatch_counts(name);
        let mut ns = self
            .time_title(pipe, &push, groups, warmup, samples)
            .unwrap();
        ns.sort_by(f64::total_cmp);
        vec![ns[ns.len() / 2] / 1000., ns[ns.len() * 95 / 100] / 1000.]
    }
}

#[derive(Default)]
struct Modules {
    stock: Option<PathBuf>,
    expected: Option<PathBuf>,
    candidate: Option<PathBuf>,
}

fn programs(game: &Path, target: Target, timing: bool, modules: &Modules) -> [Vec<u32>; 2] {
    assert!(
        (target.gfx == HostGfx::Gfx12
            || target.gfx == HostGfx::Gfx10_3
            || (target.gfx == HostGfx::Gfx11 && target.gfx11_native_buffers))
            && target.native_lanes()
            && target.f2i_sat
            && target.declares_f32_flush(),
        "requires a qualified raw-descriptor target with native buffers, conversions and FP32 flush"
    );
    // Exercise the production fallback on this device when no independent
    // stock export was supplied. Timing still requires both exports.
    precompile::translate_for(Target {
        fast_shaders: target.fast_shaders && (timing || modules.stock.is_some()),
        ..target
    });
    let mut reference = Vec::new();
    let skipped =
        precompile::translation_requests_asked(game, &[], &[523], |named, _, translate| {
            let (size, wave64, hash) = named.native.unwrap();
            assert_eq!((size, wave64), (7552, false));
            assert_eq!(
                blake3::Hash::from_bytes(hash).to_hex().as_str(),
                "bc0365110da83ec361d7b1c52dc57730b9129755bf95a36ef67ca44517374a7b",
                "unexpected pipeline program"
            );
            reference = translate().1;
        })
        .unwrap();
    assert!(!reference.is_empty(), "{skipped:?}");
    let built = module(match target.gfx {
        HostGfx::Gfx10_3 => CANDIDATE_GFX103,
        HostGfx::Gfx11 => CANDIDATE_GFX11,
        _ => CANDIDATE,
    });
    let selected = reference == built;
    println!("production callback selected candidate: {selected}");
    if let Some(path) = &modules.stock {
        let stock = module(&std::fs::read(path).unwrap());
        if !selected {
            assert_eq!(reference, stock, "production stock module changed");
        }
        reference = stock;
    } else {
        assert!(
            !selected,
            "provide --stock-module from the independent control checkout"
        );
    }
    if let Some(path) = &modules.expected {
        assert_eq!(
            built,
            module(&std::fs::read(path).unwrap()),
            "candidate differs from its production export"
        );
    }
    if timing {
        assert!(selected, "timing requires actual registry selection");
        assert!(modules.stock.is_some(), "timing requires --stock-module");
        assert!(
            modules.expected.is_some(),
            "timing requires --expected-module"
        );
    }
    let candidate = if let Some(path) = &modules.candidate {
        assert!(
            !timing,
            "module overrides are only for parity and mutation controls"
        );
        module(&std::fs::read(path).unwrap())
    } else {
        built
    };
    assert!(reference != candidate, "translator required for comparison");
    [reference, candidate]
}

fn main() {
    let mut args = std::env::args_os().skip(1);
    let root = args
        .next()
        .expect("GAME_DIR [--random N] [--edges] [--mip N] [--time] [--stock-module FILE] [--expected-module FILE] [--module FILE]");
    let mut count = 32;
    let mut mip = 0;
    let mut timing = false;
    let mut edges = false;
    let mut stock_mip_witness = false;
    let mut compare_mip_witness = false;
    let mut descriptor_witnesses = false;
    let mut candidate_first = false;
    let mut large = false;
    let mut fixture = None;
    let mut modules = Modules::default();
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--random") => count = args.next().unwrap().to_str().unwrap().parse().unwrap(),
            Some("--mip") => mip = args.next().unwrap().to_str().unwrap().parse().unwrap(),
            Some("--time") => timing = true,
            Some("--edges") => edges = true,
            Some("--stock-mip-witness") => stock_mip_witness = true,
            Some("--mip-witness") => compare_mip_witness = true,
            Some("--descriptor-witnesses") => descriptor_witnesses = true,
            Some("--candidate-first") => candidate_first = true,
            Some("--large") => large = true,
            Some("--case") => fixture = Some(args.next().unwrap().into_string().unwrap()),
            Some("--stock-module") => modules.stock = Some(args.next().unwrap().into()),
            Some("--expected-module") => modules.expected = Some(args.next().unwrap().into()),
            Some("--module") => modules.candidate = Some(args.next().unwrap().into()),
            _ => panic!("unknown argument {arg:?}"),
        }
    }
    assert!(mip <= 3 && count <= 65536);
    assert!(
        !timing || (mip == 0 && !edges),
        "timings use the fixed mip zero inputs"
    );
    let ctx = VkContext::global().unwrap();
    let target = ctx.host().shader_target().unwrap();
    println!("{} {target:?}", ctx.device_name);
    let runner = Runner::new(ctx).unwrap();
    runner.declare((4 << 20, 1 << 37)).unwrap();
    runner.place(&[(BASE, vec![0; 65536])]).unwrap();
    let shaders = programs(Path::new(&root), target, timing, &modules);
    if stock_mip_witness {
        assert!(!timing && matches!(target.gfx, HostGfx::Gfx10_3 | HostGfx::Gfx11));
        let words = &shaders[0];
        let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        println!("production stock SHA-256 {:x}", Sha256::digest(&bytes));
        let pipe = runner.pipeline_for_target(words, false, &target).unwrap();
        replay::mip_witness(&runner, pipe, "stock");
        runner.destroy(pipe);
        return;
    }
    let mut pipelines = [0; 2];
    let order = if candidate_first { [1, 0] } else { [0, 1] };
    println!("pipeline creation order: {order:?}");
    for i in order {
        let name = ["translator", "candidate"][i];
        let words = &shaders[i];
        let bytes = words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>();
        println!("{name} SHA-256 {:x}", Sha256::digest(&bytes));
        pipelines[i] = runner.pipeline_for_target(words, false, &target).unwrap();
    }
    if compare_mip_witness {
        assert!(
            !timing && matches!(target.gfx, HostGfx::Gfx10_3 | HostGfx::Gfx11),
            "mip witness uses GFX10.3/GFX11 descriptor fields"
        );
        let reference = replay::mip_witness(&runner, pipelines[0], "stock");
        let candidate = replay::mip_witness(&runner, pipelines[1], "candidate");
        replay::same("both mip states", &reference, &candidate);
        for p in pipelines {
            runner.destroy(p);
        }
        return;
    }
    if descriptor_witnesses {
        assert!(!timing);
        probes::descriptors(&runner, pipelines);
        for p in pipelines {
            runner.destroy(p);
        }
        return;
    }
    let mut cases = if timing || large {
        fixtures::timed()
    } else {
        fixtures::cases(count, edges)
    };
    if let Some(name) = fixture {
        cases.retain(|case| case.name == name);
        assert!(!cases.is_empty(), "unknown fixture {name}");
    }
    let mut compared = 0usize;
    for (i, &case) in cases.iter().enumerate() {
        compared += replay::compare(&runner, pipelines, case, i, mip, timing)
            .iter()
            .map(Vec::len)
            .sum::<usize>();
    }
    for p in pipelines {
        runner.destroy(p);
    }
    println!(
        "{} cases matched, {compared} bytes, input mip {mip}",
        cases.len()
    );
}
