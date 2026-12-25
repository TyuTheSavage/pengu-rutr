use std::collections::BTreeSet;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::native::{header, primitive_header};
use crate::{ShaderOptions, ShaderStage};

pub fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

fn u16_at(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(at..at + 2)?.try_into().ok()?))
}

pub fn piece(dir: &Path, word: usize) -> Option<Vec<u8>> {
    let prefix = format!("w{word}_");
    std::fs::read_dir(dir).ok()?.flatten().find_map(|e| {
        let name = e.file_name().into_string().ok()?;
        name.starts_with(&prefix)
            .then(|| std::fs::read(e.path()).ok())
            .flatten()
    })
}

pub fn trim_code(code: Vec<u8>, meta: &[u8]) -> Vec<u8> {
    if let Some(dwords) = u32_at(meta, 8) {
        let len = (dwords as usize) * 4;
        if len > 0 && len <= code.len() {
            return code[..len].to_vec();
        }
    }
    code
}

pub fn psos(dump: impl AsRef<Path>) -> io::Result<Vec<PathBuf>> {
    let mut dirs: Vec<PathBuf> =
        std::fs::read_dir(dump)?.flatten().map(|e| e.path()).filter(|p| p.is_dir()).collect();
    dirs.sort();
    Ok(dirs)
}

pub fn distinct<'a, K: Ord + 'a>(
    psos: &'a [PathBuf],
    key: impl Fn(&Stage) -> K + 'a,
) -> impl Iterator<Item = Stage> + 'a {
    let mut seen = BTreeSet::new();
    psos.iter().flat_map(|dir| stages(dir)).filter(move |stage| seen.insert(key(stage)))
}

pub fn programs(psos: &[PathBuf]) -> impl Iterator<Item = Stage> + '_ {
    distinct(psos, |stage| crate::spirv::program_id(&stage.code))
}

pub fn each_parallel(psos: &[PathBuf], threads: usize, work: impl Fn(&Path) + Sync) {
    let cursor = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                while let Some(dir) = psos.get(cursor.fetch_add(1, Ordering::Relaxed)) {
                    work(dir);
                }
            });
        }
    });
}

pub fn render_state(dir: &Path) -> Option<crate::native::RenderState> {
    let header = piece(dir, 1)?;
    crate::native::render_state(&header, piece(dir, 13).is_some()).ok()
}

pub fn used_resources(dir: &Path, label: &str) -> Vec<crate::native::UsedResource> {
    let pso_name = dir.file_name().map(|s| s.to_string_lossy()).unwrap_or_default();
    if pso_name.starts_with("218_") && label == "cs" {
        return piece(dir, 7)
            .map(|meta| crate::native::fspx_used(&meta, false))
            .unwrap_or_default();
    }
    if pso_name.starts_with("1c8_") {
        let word = match label {
            "ps" => 7,
            "vs" => 11,
            "prim" => 15,
            _ => return Vec::new(),
        };
        return piece(dir, word)
            .map(|meta| crate::native::fspx_used(&meta, true))
            .unwrap_or_default();
    }
    Vec::new()
}

pub struct Stage {
    pub pso: String,
    pub label: &'static str,
    pub code: Vec<u8>,
    pub options: ShaderOptions,
}

pub fn stages(dir: &Path) -> Vec<Stage> {
    stages_reporting(dir, &mut |_| {})
}

pub fn stages_reporting(dir: &Path, refused: &mut dyn FnMut(String)) -> Vec<Stage> {
    let pso_name = dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut jobs = Vec::new();

    if pso_name.starts_with("218_") {
        let Some(packet) = piece(dir, 1) else {
            return jobs;
        };
        let Some(code_raw) = piece(dir, 5) else {
            return jobs;
        };
        let Some(meta) = piece(dir, 7) else {
            return jobs;
        };
        let code = trim_code(code_raw, &meta);
        let wave64 = u16_at(&packet, 0x12).is_none_or(|f| (f & 0x10) == 0);
        let rsrc1 = u32_at(&packet, 0x14).unwrap_or(0);
        let rsrc2 = u32_at(&packet, 0x18).unwrap_or(0);
        let granules = (rsrc1 & 0x3F) + 1;
        let vgprs = (granules * if wave64 { 4 } else { 8 }).min(256) as u16;
        let tx = u16_at(&packet, 0x0C).unwrap_or(64).max(1) as u32;
        let ty = u16_at(&packet, 0x0E).unwrap_or(1).max(1) as u32;
        let tz = u16_at(&packet, 0x10).unwrap_or(1).max(1) as u32;
        let lds_bytes = ((rsrc2 >> 15) & 0x1FF) * 512;
        let user_sgprs = ((rsrc2 >> 1) & 0x1F) as u8;

        let options = ShaderOptions {
            stage: ShaderStage::Compute,
            wave64,
            vgprs,
            float_mode: crate::native::float_mode(rsrc1),
            workgroup_size: [tx, ty, tz],
            lds_bytes,
            user_sgpr_count: user_sgprs,
            compute_rsrc2: rsrc2,
            ..ShaderOptions::default()
        };
        jobs.push(Stage {
            pso: pso_name,
            label: "cs",
            code,
            options,
        });
    } else if pso_name.starts_with("1c8_") {
        let hdr = piece(dir, 1).unwrap_or_default();
        let has_prim = piece(dir, 13).is_some();
        let mut read: Option<(Vec<u32>, u32, Vec<(u8, u8)>)> = None;
        if let (Some(code_raw), Some(meta)) = (piece(dir, 5), piece(dir, 7)) {
            let code = trim_code(code_raw, &meta);
            let (in_addr_off, in_ctrl_off, z_fmt_off, db_ctrl_off, col_fmt_off, sh_mask_off) =
                if has_prim {
                    (
                        primitive_header::PS_INPUT_ADDR,
                        primitive_header::PS_IN_CONTROL,
                        primitive_header::Z_FORMAT,
                        primitive_header::DB_SHADER_CONTROL,
                        primitive_header::COL_FORMAT,
                        header::SHADER_MASK + primitive_header::STATE_SHIFT,
                    )
                } else {
                    (
                        header::PS_INPUT_ADDR,
                        header::PS_IN_CONTROL,
                        header::Z_FORMAT,
                        header::DB_SHADER_CONTROL,
                        header::COL_FORMAT,
                        header::SHADER_MASK,
                    )
                };
            let ps_in_ctrl = u32_at(&hdr, in_ctrl_off).unwrap_or(0);
            let wave64 = (ps_in_ctrl & header::PS_W32) == 0;
            let cntl_at = if has_prim { primitive_header::PS_INPUT_CNTL } else { header::PS_INPUT_CNTL };
            let cntl: Vec<u32> = (0..(ps_in_ctrl & 0x3f) as usize)
                .map(|k| u32_at(&hdr, cntl_at + 4 * k).unwrap_or(0))
                .collect();
            if let Err(e) = crate::native::interpolation_matches(&code, &cntl, ps_in_ctrl, wave64) {
                refused(format!("{pso_name} ps refused: {e}"));
            }
            let rsrc1 = u32_at(&hdr, header::PS_RSRC1).unwrap_or(0);
            let granules = (rsrc1 & 0x3F) + 1;
            let vgprs = (granules * if wave64 { 4 } else { 8 }).min(256) as u16;
            let shift = if has_prim {
                primitive_header::STATE_SHIFT
            } else {
                0
            };
            let mut options = ShaderOptions {
                stage: ShaderStage::Pixel,
                wave64,
                vgprs,
                float_mode: crate::native::float_mode(rsrc1),
                ps_input_addr: u32_at(&hdr, in_addr_off).unwrap_or(0),
                ps_in_control: ps_in_ctrl,
                ps_col_format: u32_at(&hdr, col_fmt_off).unwrap_or(0),
                ps_shader_mask: u32_at(&hdr, sh_mask_off).unwrap_or(0),
                ps_z_format: u32_at(&hdr, z_fmt_off).unwrap_or(0),
                db_shader_control: u32_at(&hdr, db_ctrl_off).unwrap_or(0),
                ps_per_sample: u32_at(&hdr, header::PA_SC_MODE_CNTL_1 + shift)
                    .is_some_and(|m| m & header::PS_ITER_SAMPLE != 0),
                ps_input_cntl: cntl.clone(),
                user_sgpr_count: (u32_at(&hdr, if has_prim { primitive_header::PS_RSRC2 } else { header::PS_RSRC2 })
                    .unwrap_or(16 << 1)
                    >> 1
                    & 0x1f) as u8,
                ..ShaderOptions::default()
            };
            let splits = crate::spirv::pixel_splits(&code, &cntl, ps_in_ctrl, &options);
            options.ps_input_splits = splits.clone();
            read = Some((cntl, ps_in_ctrl, splits));
            jobs.push(Stage {
                pso: pso_name.clone(),
                label: "ps",
                code,
                options,
            });
        }
        if let (Some(code_raw), Some(meta)) = (piece(dir, 9), piece(dir, 11)) {
            let code = trim_code(code_raw, &meta);
            let rsrc1 = u32_at(&hdr, header::VS_RSRC1).unwrap_or(0);
            let granules = (rsrc1 & 0x3F) + 1;
            let vgprs = (granules * 4).min(256) as u16;
            let mut options = ShaderOptions {
                stage: ShaderStage::Vertex,
                wave64: true,
                vgprs,
                float_mode: crate::native::float_mode(rsrc1),
                vs_pos_format: u32_at(&hdr, header::POS_FORMAT).unwrap_or(0),
                vs_clip_cntl: u32_at(&hdr, header::CLIP_CNTL).unwrap_or(0),
                ..ShaderOptions::default()
            };
            if let Some((cntl, ctrl, splits)) = &read {
                crate::spirv::read_by_pixel(&mut options, cntl, *ctrl, u32_at(&hdr, header::VS_OUT_CONFIG).unwrap_or(0), splits);
            }
            jobs.push(Stage {
                pso: pso_name.clone(),
                label: "vs",
                code,
                options,
            });
        }

        if let (Some(code_raw), Some(meta)) = (piece(dir, 13), piece(dir, 15)) {
            match crate::native::primitive_stage(&hdr, crate::native::GraphicsPieces { code: &code_raw, meta: &meta }) {
                Ok(p) => {
                    let mut options = ShaderOptions {
                        stage: ShaderStage::Mesh,
                        wave64: p.wave64,
                        vgprs: p.vgprs,
                        float_mode: p.float_mode,
                        workgroup_size: [p.threads, 1, 1],
                        lds_bytes: p.lds_bytes,
                        user_sgpr_count: p.user_sgprs,
                        mesh_max_vertices: p.max_vertices,
                        mesh_max_primitives: p.max_primitives,
                        mesh_topology: match p.topology {
                            0 => crate::spirv::MeshTopology::Points,
                            1 => crate::spirv::MeshTopology::Lines,
                            _ => crate::spirv::MeshTopology::Triangles,
                        },
                        ngg_es_verts: p.es_verts,
                        vs_pos_format: p.pos_format,
                        vs_clip_cntl: p.clip_cntl,
                        ..ShaderOptions::default()
                    };
                    if let Some((cntl, ctrl, splits)) = &read {
                        crate::spirv::read_by_pixel(
                            &mut options,
                            cntl,
                            *ctrl,
                            u32_at(&hdr, primitive_header::VS_OUT_CONFIG).unwrap_or(0),
                            splits,
                        );
                    }
                    jobs.push(Stage {
                        pso: pso_name,
                        label: "prim",
                        code: p.code,
                        options,
                    });
                }
                Err(e) => refused(format!("{pso_name} prim refused: {e}")),
            }
        }
    } else if pso_name.starts_with("2b0_") {
        let mut pieces: Vec<_> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).collect();
        pieces.sort();
        for path in pieces {
            let Ok(bytes) = std::fs::read(&path) else { continue };
            let Ok(container) = crate::Container::parse(&bytes) else { continue };
            let Some(part) = crate::selected_native_part(&container) else { continue };
            for p in crate::native_programs(part.data).unwrap_or_default() {
                let label = match p.stage {
                    crate::HwStage::Ps => "ps",
                    crate::HwStage::Cs => "cs",
                    crate::HwStage::Ms => "prim",
                    _ => "vs",
                };
                jobs.push(Stage { pso: pso_name.clone(), label, options: ShaderOptions::from_native(&p), code: p.patched_code() });
            }
        }
    }

    jobs
}
