//! Measure a compute module from `translation_dump --target nvidia`. Requires `spirv-val`.
//!
//! __GL_SHADER_DISK_CACHE=0 cargo run -p pengvin-gpu --example measure_object -- compute-42-12345.spv

use pengvin_core::paths::Place;
use pengvin_gpu::settings::{self, Settings};

#[path = "support/cli.rs"]
mod cli;
#[path = "support/spirv.rs"]
mod spv;

fn read_compute() -> Result<Vec<u32>, String> {
    let mut args = std::env::args_os().skip(1);
    let (Some(path), None) = (args.next(), args.next()) else {
        return Err("usage: measure_object COMPUTE.spv".into());
    };
    let words = spv::read(&path)?;
    spv::validate(&spv::bytes(&words)).map_err(|e| format!("{path:?}: SPIR-V validation failed: {e}"))?;
    // OpEntryPoint GLCompute %id "main"
    let main = spv::instructions(&words)
        .any(|(op, inst)| op == 15 && matches!(inst, [_, 5, _, name, 0, ..] if name.to_le_bytes() == *b"main"));
    if !main {
        return Err(format!("{path:?}: expected a compute entry point named main"));
    }
    Ok(words)
}

fn run() -> Result<(), String> {
    let words = read_compute()?;
    // The indexed descriptor backend opens its literal sampler file during initialization.
    let private = tempfile::tempdir().map_err(|e| format!("temporary cache: {e}"))?;
    settings::install(Settings {
        cache: Place::new(private.path()),
        ..Settings::for_tools()
    });
    pengvin_gpu::d3d12x::measure_compute_object(&words)
}

fn main() {
    cli::or_exit(run(), 1);
}
