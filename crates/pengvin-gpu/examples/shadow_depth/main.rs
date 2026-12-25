use pengvin_gpu::vk::{VkContext, host};
use pengvin_shader::{
    Addresses, HostGfx, ShaderOptions, ShaderStage, Target,
    native::{GraphicsPieces, PrimitiveStage, primitive_stage},
    spirv::{self, MESH_ROW_COUNT, MESH_ROW_PREFIX, MESH_ROW_WORDS, MeshTopology, mesh_row},
};
use std::{env, error::Error, fs, path::Path};

#[path = "../rebased/arena.rs"]
mod arena;
mod gpu;
mod scene;
use pengvin_gpu::d3d12x::shipped;
#[path = "../support/spirv.rs"]
mod spv;
mod workloads;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    S02,
    S11,
    S17,
}

fn reference(dir: &Path, stage: Stage) -> Result<PrimitiveStage> {
    let (id, users, vgprs) = match stage {
        Stage::S02 => (0x8b3f970e, 17, 48),
        Stage::S11 => (0x088678ea, 17, 48),
        Stage::S17 => (0xf9253b39, 14, 16),
    };
    let matches = |p: &PrimitiveStage| {
        spirv::program_id(&p.code) == id
            && p.wave64
            && p.threads == 128
            && p.user_sgprs == users
            && p.vgprs == vgprs
            && p.lds_bytes == 512
            && p.float_mode == 0xc0
            && p.max_vertices == 128
            && p.max_primitives == 128
            && p.es_verts > 0
            && p.topology == 2
    };
    if dir.join("shaders.rpf").is_file() {
        let db = shipped::Shipped::open(dir)?;
        for k in 0..db.graphics_count() {
            let Ok(g) = db.graphics(k) else { continue };
            let Some((code, meta)) = g.primitive else {
                continue;
            };
            if g.pixel.is_none()
                && !g.other_stages
                && let Ok(p) = primitive_stage(g.header, GraphicsPieces { code, meta })
                && matches(&p)
            {
                println!("source graphics={k}");
                return Ok(p);
            }
        }
    } else {
        let piece = |i| -> Result<Vec<u8>> {
            let short = format!("w{i}");
            let mut files = fs::read_dir(dir)?.flatten().filter(|e| {
                let name = e.file_name();
                let name = name.to_string_lossy();
                name == short || name.starts_with(&format!("{short}_")) && name.ends_with(".bin")
            });
            let f = files
                .next()
                .ok_or_else(|| format!("missing {short} or shaders.rpf"))?;
            if files.next().is_some() {
                return Err(format!("ambiguous {short}").into());
            }
            Ok(fs::read(f.path())?)
        };
        let p = primitive_stage(
            &piece(1)?,
            GraphicsPieces {
                code: &piece(13)?,
                meta: &piece(15)?,
            },
        )?;
        if matches(&p) {
            return Ok(p);
        }
    }
    Err(format!("no matching {id:08x} depth-only stage").into())
}

fn translate(p: &PrimitiveStage, target: Target, rows: bool) -> Result<Option<Vec<u32>>> {
    let opts = ShaderOptions {
        stage: ShaderStage::Mesh,
        target,
        wave64: p.wave64,
        vgprs: p.vgprs,
        float_mode: p.float_mode,
        workgroup_size: [p.threads, 1, 1],
        user_sgpr_count: p.user_sgprs,
        lds_bytes: p.lds_bytes,
        vs_clip_cntl: p.clip_cntl,
        vs_pos_format: p.pos_format,
        mesh_max_vertices: p.max_vertices,
        mesh_max_primitives: p.max_primitives,
        mesh_topology: MeshTopology::Triangles,
        ngg_es_verts: p.es_verts,
        mesh_rows: rows,
        card_formats: if target.gfx == HostGfx::Gfx12 {
            spirv::CARD_FORMATS_GFX12
        } else {
            [0; 2]
        },
        ..Default::default()
    };
    if rows && !spirv::mesh_grid_supported(&p.code, &opts) {
        if target.addresses == Addresses::Rebased {
            println!("reference rows unsupported on this target: batches compare singles");
            return Ok(None);
        }
        return Err("reference mesh rows unsupported".into());
    }
    let compiled = spirv::translate_gfx10_to_spirv(&p.code, &opts)?;
    println!(
        "reference rows={rows} words={} lds_dwords={} raw={} sha256={}",
        compiled.words.len(),
        compiled.lds_dwords,
        compiled.uses_raw_desc,
        spv::sha256(&compiled.as_bytes())
    );
    Ok(Some(compiled.words))
}

fn candidate(name: &str) -> Result<Vec<u32>> {
    let bytes = fs::read(name)?;
    let (words, tail) = bytes.as_chunks::<4>();
    let words: Vec<_> = words.iter().copied().map(u32::from_le_bytes).collect();
    if !tail.is_empty() || words.first() != Some(&0x07230203) {
        return Err(format!("invalid SPIR-V: {name}").into());
    }
    println!(
        "candidate {name} words={} sha256={}",
        words.len(),
        spv::sha256(&bytes)
    );
    Ok(words)
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let [mode, stage, dir, paths @ ..] = args.as_slice() else {
        return Err(
            "expected offline|gpu|time s02|s11|s17 TITLE_OR_PSO_DIR [DIRECT.spv [ROWS.spv]]".into(),
        );
    };
    if paths.len() > 2 || !matches!(mode.as_str(), "offline" | "gpu" | "time") {
        return Err("expected offline|gpu|time and at most two candidate shaders".into());
    }
    let shader = match stage.as_str() {
        "s02" => Stage::S02,
        "s11" => Stage::S11,
        "s17" => Stage::S17,
        _ => return Err("expected s02, s11 or s17".into()),
    };
    let p = reference(Path::new(dir), shader)?;
    let candidates = paths
        .iter()
        .map(|name| candidate(name))
        .collect::<Result<Vec<_>>>()?;
    // `time` runs the `gpu` parity checks, then times what passed.
    let ctx = if mode != "offline" {
        Some(VkContext::global()?)
    } else {
        None
    };
    let target = if let Some(ctx) = ctx {
        ctx.host().shader_target().ok_or("no translation target")?
    } else {
        Target {
            gfx: HostGfx::Gfx12,
            ..Default::default()
        }
    };
    // GFX10.3 and GFX12 run the title at its own addresses with native 64-lane waves. NVIDIA runs it rebased
    // into an arena, with indexed descriptors and the translator's 64-lane waves: S02's Rebased module.
    let rebased = target.addresses == Addresses::Rebased;
    let native_amd = matches!(target.gfx, HostGfx::Gfx10_3 | HostGfx::Gfx12)
        && target.native_lanes()
        && target.declares_f32_flush();
    if !native_amd && !(rebased && target.nvidia_shapes) {
        return Err(
            "expected native gfx10.3/gfx12 with denorm flush, or a rebased NVIDIA target".into(),
        );
    }
    println!("{}", host::describe_target(&target));
    let base = if rebased {
        scene::REBASED_BASE
    } else {
        scene::BASE
    };
    let data = scene::build(shader, base);
    // Keep the original synthetic scene and depth digests comparable across runs.
    let split = (scene::NO_POINTS * workloads::STRIDE as usize).min(data.len());
    println!(
        "{stage} synthetic base={base:#x} bytes={split} sha256={}",
        spv::sha256(&data[..split])
    );
    if split < data.len() {
        println!("{stage} no-points sha256={}", spv::sha256(&data[split..]));
    }
    let direct = translate(&p, target, false)?.ok_or("no direct reference")?;
    let translator = (direct, translate(&p, target, true)?);
    workloads::validate(&p, base, &data, &workloads::Cases::build(base, shader, 0))?;
    gpu::check_comparison()?;
    if let Some(ctx) = ctx {
        gpu::run(
            ctx,
            &target,
            base,
            shader,
            data,
            translator,
            candidates,
            mode == "time",
        )?;
    } else {
        println!("offline only; no GPU draws or candidate execution");
    }
    Ok(())
}
