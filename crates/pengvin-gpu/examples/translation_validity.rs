use std::collections::{BTreeMap, BTreeSet};

use pengvin_probe::Mutex;
use pengvin_shader::Target;
use pengvin_shader::spirv::{Descriptors, RayNodes};

#[path = "support/cli.rs"]
mod cli;
#[path = "support/spirv.rs"]
mod spv;

const OP_EXT_INST_IMPORT: u32 = 11;
const OP_FUNCTION: u32 = 54;

fn imports(words: &[u32]) -> Vec<String> {
    spv::instructions(words)
        .take_while(|&(op, _)| op != OP_FUNCTION)
        .filter(|&(op, inst)| op == OP_EXT_INST_IMPORT && inst.len() >= 2)
        .map(|(_, inst)| {
            let bytes = spv::bytes(&inst[2..]);
            let name = bytes.split(|&b| b == 0).next().unwrap_or_default();
            String::from_utf8_lossy(name).into_owned()
        })
        .collect()
}

fn has(target: &Target, name: &str) -> bool {
    match name {
        "GLSL.std.450" => true,
        "RADV.raw_desc" => target.descriptors == Descriptors::Raw,
        "RADV.bvh64" => target.ray_nodes == RayNodes::Native,
        "RADV.alu" => target.turns || target.native_mix_f16,
        _ => false,
    }
}

#[derive(Default)]
struct Found {
    valid: usize,
    radv: usize,
    failed: Vec<(String, String)>,
    sets: BTreeMap<String, usize>,
}

fn main() {
    let (game, named) = cli::corpus("translation_validity GAME_DIR [--target native|nvidia]");
    cli::or_exit(spv::validator(), 2);
    if let Some(named) = named {
        pengvin_gpu::d3d12x::precompile::translate_for(named);
    }
    let target = pengvin_gpu::d3d12x::precompile::translation_target();
    let started = std::time::Instant::now();
    let found = Mutex::new(Found::default());
    let mut digests: BTreeMap<[u8; 32], blake3::Hash> = BTreeMap::new();
    let mut refused: BTreeSet<[u8; 32]> = BTreeSet::new();
    let mut requests = 0usize;
    let check = |(key, words): ([u8; 32], Vec<u32>)| {
        let sets = imports(&words);
        let lacked = sets.iter().find(|set| !has(&target, set));
        let radv = sets.iter().any(|set| set.starts_with("RADV."));
        let reason = match lacked {
            Some(set) => Some(format!("imports {set}, which the target's host lacks")),
            None if radv => None,
            None => spv::validate(&spv::bytes(&words)).err(),
        };
        let mut found = found.lock().unwrap();
        for set in sets {
            *found.sets.entry(set).or_default() += 1;
        }
        match reason {
            Some(reason) => found.failed.push((cli::hex(&key), reason)),
            None if radv => found.radv += 1,
            None => found.valid += 1,
        }
    };
    let jobs = spv::validating(check, |send| {
        pengvin_gpu::d3d12x::precompile::translation_requests(game.as_ref(), false, |_, key, translate| {
            requests += 1;
            if digests.contains_key(&key) || refused.contains(&key) {
                return;
            }
            let (_, words) = translate();
            if words.is_empty() {
                refused.insert(key);
                return;
            }
            digests.insert(key, blake3::hash(&spv::bytes(&words)));
            send.send((key, words)).expect("a validating thread");
        })
    });
    let jobs = cli::or_exit(jobs, 2);
    let mut found = found.into_inner().unwrap();
    found.failed.sort();
    for (key, reason) in &found.failed {
        println!("{key} {reason}");
    }
    for key in &refused {
        println!("{} refused by the translator", cli::hex(key));
    }
    let mut all = blake3::Hasher::new();
    for (key, module) in &digests {
        all.update(key);
        all.update(module.as_bytes());
    }
    eprintln!("{target:?}");
    eprintln!(
        "{jobs} jobs, {requests} stage requests, {} distinct modules, {} refused: {} valid, {} left to the driver with a set of RADV's, {} failed ({:.0} s)",
        digests.len(),
        refused.len(),
        found.valid,
        found.radv,
        found.failed.len(),
        started.elapsed().as_secs_f64()
    );
    for (set, modules) in &found.sets {
        eprintln!("{modules} import {set}");
    }
    eprintln!("digest {}", all.finalize().to_hex());
    if digests.is_empty() {
        eprintln!("no modules translated (check GAME_DIR and paths.cache)");
    }
    if !found.failed.is_empty() || !refused.is_empty() || digests.is_empty() {
        std::process::exit(1);
    }
}
