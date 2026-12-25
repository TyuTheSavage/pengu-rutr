//! `pengvin upscaler-replay`: offline deterministic A/B comparison of upscaler backends
//! (`bilinear`, `dlss:m`, `dlss:k`, `dlss:l`, `dlss:j`, `dlss:e`, `dlss:f`) on identical
//! captured `.pvup` pre-upscale HDR frames.

use std::path::PathBuf;

use anyhow::{Result, bail};
use clap::Parser;
use pengvin_gpu::external::capture::{FileHeader, Reader};
use pengvin_gpu::external::replay::{UpscalerReport, UpscalerSpec, run_backend};
use pengvin_gpu::vk::context::VkContext;

use crate::replay::Export;

#[derive(Parser, Debug)]
pub struct Args {
    /// Path to a `.pvup` capture file recorded with `--capture-upscaler` or `--set dev.upscaler_capture=<file>`.
    pub capture: PathBuf,
    /// Comma-separated list of upscalers to compare (e.g. `bilinear,dlss:m,dlss:k`).
    #[arg(long, default_value = "bilinear,dlss:m")]
    pub backends: String,
    /// Output directory for `report.json`, sample PNGs, diff heatmaps, and optional MP4 videos.
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Encode per-backend MP4 videos and a side-by-side comparison video (requires `ffmpeg`).
    #[arg(long)]
    pub video: bool,
    /// Output FPS for exported comparison videos.
    #[arg(long, default_value_t = 30.0)]
    pub fps: f64,
}

fn print_summary(header: &FileHeader, reports: &[(UpscalerReport, Option<f64>)]) {
    println!(
        "\nUpscaler Replay Summary ({}x{} -> {}x{}, {} captured frames):",
        header.render_size[0],
        header.render_size[1],
        header.output_size[0],
        header.output_size[1],
        header.frame_count
    );
    println!(
        "{:<16} | {:>9} | {:>9} | {:>9} | {:>9} | {:>10} | {:>8} | {:>7} | {:>8} | {:>8}",
        "Backend", "Init (ms)", "GPU mean", "GPU p50", "GPU p99", "Ref PSNR", "Ref SSIM", "VMAF", "Ref MAE", "Temp MAE"
    );
    println!("{}", "-".repeat(120));
    for (r, vmaf) in reports {
        let psnr = r.ref_psnr_db.map_or_else(|| "—".into(), |v| format!("{v:.2} dB"));
        let ssim = r.ref_ssim.map_or_else(|| "—".into(), |v| format!("{v:.4}"));
        let vmaf_s = vmaf.map_or_else(|| "—".into(), |v| format!("{v:.2}"));
        let mae = r.ref_mae.map_or_else(|| "—".into(), |v| format!("{v:.2}"));
        let tmae = r.temporal_mae.map_or_else(|| "—".into(), |v| format!("{v:.2}"));
        println!(
            "{:<16} | {:>9.1} | {:>7.2} ms | {:>7.2} ms | {:>7.2} ms | {:>10} | {:>8} | {:>7} | {:>8} | {:>8}",
            r.spec.display_name(),
            r.init_ms,
            r.gpu_ms_mean,
            r.gpu_ms_p50,
            r.gpu_ms_p99,
            psnr,
            ssim,
            vmaf_s,
            mae,
            tmae
        );
    }
}

pub fn run(args: Args) -> Result<()> {
    let specs: Vec<UpscalerSpec> = args
        .backends
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| UpscalerSpec::parse(s).map_err(anyhow::Error::msg))
        .collect::<Result<_>>()?;
    if specs.is_empty() {
        bail!("--backends must list at least one upscaler (e.g. bilinear,dlss:m)");
    }

    let (header, frames) = Reader::read_all(&args.capture).map_err(anyhow::Error::msg)?;
    if frames.is_empty() {
        bail!("capture {} has 0 frames", args.capture.display());
    }
    println!(
        "Loaded {} frames ({}x{} -> {}x{}) from {}",
        frames.len(),
        header.render_size[0],
        header.render_size[1],
        header.output_size[0],
        header.output_size[1],
        args.capture.display()
    );

    let resolved = crate::settings::resolve(None, None, &[]).map_err(|e| anyhow::anyhow!("{e}"))?;
    let dlss_dir = resolved.settings.paths.dlss();
    let dlss_path = dlss_dir.is_dir().then_some(dlss_dir.as_path());

    let ctx = VkContext::global().map_err(|e| anyhow::anyhow!("VkContext::global: {e}"))?;
    let out_dir = args
        .out
        .clone()
        .unwrap_or_else(|| args.capture.with_extension("upscaler-replay"));
    let mut export = Export::new(&out_dir, header.output_size, args.video, Some(frames.len() / 2))?;
    let fps = args.fps.max(1.0);
    let mut reference = export.video("reference", fps)?;
    let mut reports = Vec::new();
    for (index, &spec) in specs.iter().enumerate() {
        println!("Replaying {} ...", spec.display_name());
        let label = spec.label();
        let mut video = export.video(&label, fps)?;
        let report = run_backend(ctx, &header, &frames, spec, dlss_path, |step| {
            video.frame(step.output_rgba)?;
            if index == 0 {
                reference.frame(step.reference_rgba)?;
            }
            let real = ("reference", step.reference_rgba);
            export.sample(step.step, 0, &label, step.output_rgba, Some(real))?;
            Ok(())
        })
        .map_err(anyhow::Error::msg)?;
        reports.push((report, video.score(Some(&mut reference))?));
    }

    print_summary(&header, &reports);

    let json_reports: Vec<_> = reports
        .iter()
        .map(|(r, vmaf)| {
            serde_json::json!({
                "backend": r.spec.label(),
                "display_name": r.spec.display_name(),
                "init_ms": r.init_ms,
                "frames_evaluated": r.frames_evaluated,
                "gpu_ms_mean": r.gpu_ms_mean,
                "gpu_ms_p50": r.gpu_ms_p50,
                "gpu_ms_p95": r.gpu_ms_p95,
                "gpu_ms_p99": r.gpu_ms_p99,
                "ref_psnr_db": r.ref_psnr_db,
                "ref_ssim": r.ref_ssim,
                "ref_vmaf": vmaf,
                "ref_mae": r.ref_mae,
                "temporal_mae": r.temporal_mae,
            })
        })
        .collect();
    let report_path = out_dir.join("report.json");
    std::fs::write(
        &report_path,
        serde_json::to_string_pretty(&serde_json::json!({
            "capture": args.capture,
            "render_size": header.render_size,
            "output_size": header.output_size,
            "frame_count": header.frame_count,
            "backends": json_reports,
        }))?,
    )?;
    println!("\nReport written to {}", report_path.display());
    Ok(())
}
