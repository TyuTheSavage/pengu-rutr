//! Export the shipped V08-UV translation for an offline raw-descriptor replay.
#[path = "support/export.rs"]
mod export;

use pengvin_shader::spirv::{ComputeProbe, Probe, ProbeGroup, ProbeReg};
use pengvin_shader::{ShaderOptions, translate_gfx10_to_spirv};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let program = export::Program {
        example: "v08_uv_export",
        label: "V08-UV",
        index: 2082,
        bytes: 53_184,
        sha256: "b03241d4e967b890ad759cde213e043a79563fe66b4be2b4c51a8b4b8095120f",
    };
    let exported = export::export(program, |_, base| {
        if !pengvin_gpu::host_rt::probe() {
            return Err("host structural ray tracing is unavailable".into());
        }
        let target = pengvin_gpu::d3d12x::precompile::translation_target();
        if target.gfx != pengvin_shader::HostGfx::Gfx11
            || !target.gfx11_native_buffers
            || target.ray_nodes != pengvin_shader::RayNodes::Structures
        {
            return Err(format!("unexpected production target: {target:?}").into());
        }
        // Match backend::shader_options for this reflection program.
        Ok(ShaderOptions {
            target,
            rq_null_tlas_counter: Some((1 << 37) - (20 << 20)),
            rq_part_off: Some(((1 << 37) - (20 << 20) + 64, 1)),
            ..base
        })
    })?;
    let (code, out) = (&exported.program.code, &exported.out);
    let mut disassembly = String::new();
    for inst in pengvin_shader::gfx10::decode(code)? {
        let fields = inst.fields(exported.program.wave64);
        disassembly.push_str(&format!("{:05x} {} {fields:?}\n", inst.offset, inst.name().unwrap_or("unknown")));
    }
    std::fs::write(out.join("program-isa.txt"), disassembly)?;
    // Diagnostic only: observe the stock program's first scaled SNORM UV pair.
    // The connected replay reserves this unused arena region for the probe ring.
    use ProbeReg::{Scalar as S, Vector as V};
    let probes: [(&str, u32, &[ProbeReg]); 5] = [
        ("stock-uv-probe.spv", 0x14a8, &[S(68), S(69), S(70), S(71), V(60), V(61), V(55), S(126)]),
        ("stock-near-uv-probe.spv", 0x7744, &[S(76), S(77), S(78), S(79), V(62), V(63), V(43), S(126)]),
        ("stock-near-alpha-probe.spv", 0x7960, &[V(65), S(106), S(126), V(43), V(52)]),
        ("stock-coord-probe.spv", 0x1598, &[V(60), V(61), S(126)]),
        ("stock-alpha-probe.spv", 0x16c0, &[V(60), S(52), S(126), V(53)]),
    ];
    for (name, after, regs) in probes {
        let regs = std::array::from_fn(|i| regs.get(i).copied());
        let probe = Probe::Compute(ComputeProbe { ring: 0x40600000, after, group: ProbeGroup::X(4), regs });
        let options = ShaderOptions { probe: Some(probe), ..exported.options.clone() };
        let probed = translate_gfx10_to_spirv(code, &options)?;
        std::fs::write(out.join(name), export::bytes(&probed.words))?;
    }
    Ok(())
}
