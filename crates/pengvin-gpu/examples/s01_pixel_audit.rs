//! Export the current production S01 or S12 pair for a GFX11 pixel-only audit.
use pengvin_gpu::d3d12x::shipped;

use pengvin_shader::native::{GraphicsPieces, primitive_stage};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if !(2..=3).contains(&args.len()) {
        return Err("usage: s01_pixel_audit TITLE_DIR OUT_DIR [s01|s12]".into());
    }
    let (graphics, expected_mesh) = match args.get(2).map(String::as_str).unwrap_or("s01") {
        "s01" => (17990, 0xdaabbc9b),
        "s12" => (17987, 0x852595d3),
        _ => return Err("expected s01 or s12".into()),
    };
    let out = Path::new(&args[1]);
    fs::create_dir_all(out)?;
    let db = shipped::Shipped::open(Path::new(&args[0]))?;
    let mut indices = Vec::new();
    let mut found = std::collections::BTreeSet::new();
    let mut inventory = String::from(
        "graphics\tmesh_program\tmesh_sha256\tbytes\theader_sha256\ttargets_sha256\twave64\tvgprs\tfloat_mode\tthreads\tuser_sgprs\tlds_bytes\tmax_vertices\tmax_primitives\tpixel_source_hash\tsource\tlane_reads\n",
    );
    for k in [graphics] {
        let Ok(g) = db.graphics(k) else { continue };
        let Some((code, meta)) = g.primitive else {
            continue;
        };
        let Ok(p) = primitive_stage(g.header, GraphicsPieces { code, meta }) else {
            continue;
        };
        // The code bank may contain bytes beyond this stage. Production uses
        // the exact byte length declared by its metadata.
        let code = p.code.as_slice();
        let id = pengvin_shader::spirv::program_id(code);
        if id != expected_mesh {
            continue;
        }
        let dir = out.join(k.to_string());
        fs::create_dir_all(&dir)?;
        // Guest artifacts remain local. Publish only owned diagnostics and results.
        fs::write(dir.join("guest.mesh.bin"), code)?;
        fs::write(dir.join("guest.header.bin"), g.header)?;
        fs::write(dir.join("guest.meta.bin"), meta)?;
        fs::write(dir.join("guest.targets.bin"), g.targets)?;
        if let Some((pixel, metadata)) = g.pixel {
            let bytes = u32::from_le_bytes(metadata[8..12].try_into()?) as usize * 4;
            if bytes == 0 || bytes > pixel.len() {
                return Err("invalid pixel program byte length".into());
            }
            if pengvin_shader::spirv::program_id(&pixel[..bytes]) != 0x64160f58 {
                return Err("expected the shared livery-off pixel program".into());
            }
            fs::write(dir.join("guest.pixel.bin"), &pixel[..bytes])?;
            println!(
                "graphics={k} pixel_program={:08x} pixel_code_sha256={:x}",
                pengvin_shader::spirv::program_id(&pixel[..bytes]),
                Sha256::digest(&pixel[..bytes])
            );
        }
        let instructions = pengvin_shader::gfx10::decode(code)?;
        let mut listing = String::new();
        let mut reads = Vec::new();
        for inst in &instructions {
            listing.push_str(&format!("{:05x} {}\n", inst.offset, inst.text(p.wave64)));
            if matches!(inst.name(), Some("v_readfirstlane_b32" | "v_readlane_b32")) {
                reads.push(format!("{:05x}\t{}", inst.offset, inst.text(p.wave64)));
            }
        }
        fs::write(dir.join("guest-listing.txt"), listing)?;
        fs::write(dir.join("lane-reads.tsv"), reads.join("\n") + "\n")?;
        inventory.push_str(&format!(
            "{k}\t{id:08x}\t{:x}\t{}\t{:x}\t{:x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            Sha256::digest(code),
            code.len(),
            Sha256::digest(g.header),
            Sha256::digest(g.targets),
            p.wave64,
            p.vgprs,
            p.float_mode,
            p.threads,
            p.user_sgprs,
            p.lds_bytes,
            p.max_vertices,
            p.max_primitives,
            g.pixel
                .and_then(|(_, meta)| shipped::source_hash(meta))
                .map(|hash| hash.iter().map(|b| format!("{b:02x}")).collect::<String>())
                .unwrap_or_default(),
            g.source()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>(),
            reads.len()
        ));
        found.insert(id);
        indices.push(k);
    }
    if found != [expected_mesh].into_iter().collect() {
        return Err("the expected vehicle mesh is absent".into());
    }
    fs::write(out.join("inventory.tsv"), inventory)?;
    let ctx = pengvin_gpu::vk::VkContext::global()?;
    let target = pengvin_gpu::d3d12x::precompile::translation_target();
    if target.gfx != pengvin_shader::HostGfx::Gfx11 {
        return Err("expected production GFX11 target".into());
    }
    println!("Device: {}\nTarget: {target:?}", ctx.device_name);
    for k in indices {
        let dir = out.join(k.to_string());
        let skipped = pengvin_gpu::d3d12x::precompile::translation_requests_asked(
            Path::new(&args[0]),
            &[k],
            &[],
            |named, _, translate| {
                let words = translate().1;
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                fs::write(dir.join(format!("production-{}.spv", named.stage)), &bytes)
                    .expect("save production export");
                println!(
                    "graphics={k} stage={} words={} sha256={:x}",
                    named.stage,
                    words.len(),
                    Sha256::digest(&bytes)
                );
            },
        );
        let skipped = skipped?;
        if !skipped.is_empty() {
            return Err(format!("graphics {k} skipped: {skipped:?}").into());
        }
    }
    Ok(())
}
