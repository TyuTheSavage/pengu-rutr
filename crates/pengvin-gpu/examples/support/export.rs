#![allow(dead_code)]

use std::path::{Path, PathBuf};

use pengvin_gpu::{d3d12x::shipped::Shipped, vk::VkContext};
use pengvin_shader::{NativeProgram, ShaderOptions, fspx_compute_slices, translate_gfx10_to_spirv};

#[path = "spirv.rs"]
pub mod spv;

pub use spv::bytes;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub struct Program {
    pub example: &'static str,
    pub label: &'static str,
    pub index: usize,
    pub bytes: usize,
    pub sha256: &'static str,
}

pub struct Exported {
    pub program: NativeProgram,
    pub options: ShaderOptions,
    pub out: PathBuf,
}

pub fn root_flags(roots: &[u8], source: [u8; 32], label: &str) -> std::result::Result<Option<u32>, String> {
    let rows = roots.strip_prefix(b"PVROOT01").ok_or("native-roots magic")?;
    let root = rows.as_chunks::<37>().0.iter().find(|r| r[..32] == source).ok_or(format!("{label} root flags missing"))?;
    Ok((root[32] != 0).then(|| u32::from_le_bytes(root[33..37].try_into().unwrap())))
}

pub fn host_target(ctx: &'static VkContext, base: ShaderOptions) -> Result<ShaderOptions> {
    let target = ctx.host().shader_target().ok_or("host shader target unavailable")?;
    pengvin_gpu::d3d12x::precompile::translate_for(target);
    Ok(ShaderOptions { target, ..base })
}

pub fn export(p: Program, options: impl FnOnce(&'static VkContext, ShaderOptions) -> Result<ShaderOptions>) -> Result<Exported> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 3 {
        return Err(format!("usage: {} TITLE_DIR NATIVE_ROOTS OUT_DIR", p.example).into());
    }
    let game = Path::new(&args[0]);
    let db = Shipped::open(game)?;
    let e = db.compute(p.index)?;
    let digest = spv::sha256(e.code);
    if e.code.len() != p.bytes || digest != p.sha256 {
        return Err(format!("compute {} is not the expected {} program", p.index, p.label).into());
    }
    let flags = root_flags(&std::fs::read(&args[1])?, e.source(), p.label)?;
    let program = fspx_compute_slices(e.packet, e.hash, e.code, e.meta, flags)?;
    let ctx = VkContext::global()?;
    let options = options(ctx, ShaderOptions {
        table_cbvs: pengvin_shader::spirv::table_cbv_resources(&program.used).into(),
        ..ShaderOptions::from_native(&program)
    })?;
    println!("Device: {}\nProgram SHA256: {digest}\nRoot flags: {flags:?}\nOptions: {options:?}", ctx.device_name);
    let compiled = translate_gfx10_to_spirv(&program.code, &options)?;
    if !compiled.literal_samplers.is_empty() {
        return Err("raw replay requires literal sampler specialization".into());
    }
    let out = PathBuf::from(&args[2]);
    std::fs::create_dir_all(&out)?;
    std::fs::write(out.join("stock.spv"), bytes(&compiled.words))?;
    std::fs::write(out.join("program.bin"), &program.code)?;
    let mut production = Vec::new();
    let skipped = pengvin_gpu::d3d12x::precompile::translation_requests_asked(game, &[], &[p.index], |named, _, translate| {
        println!("Production request: {}", named.what);
        production = translate().1;
    })?;
    if !skipped.is_empty() || production.is_empty() {
        return Err(format!("production export failed: {skipped:?}").into());
    }
    let written = bytes(&production);
    println!("Production SHA256: {}; equals direct stock: {}", spv::sha256(&written), production == compiled.words);
    std::fs::write(out.join("production.spv"), written)?;
    Ok(Exported { program, options, out })
}
