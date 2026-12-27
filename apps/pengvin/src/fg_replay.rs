//! `pengvin fg-replay`: offline deterministic A/B comparison of Vulkan frame generation backends
//! (Intel XeFG, NVIDIA DLSS-G Full/Lite) on identical captured `.pvfg` gameplay frames.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use clap::Parser;
use pengvin_gpu::settings::Settings as GpuSettings;
use pengvin_gpu::vk::context::VkContext;
use pengvin_gpu::vk::dlssg::capture::{CapturedFrame, FileHeader, Reader};
use pengvin_gpu::vk::dlssg::replay::{BackendReport, BackendSpec, run_backend};
use pengvin_gpu::vk::dlssg::{self, Mode, Shown};

use crate::replay::Export;
use crate::run::driver::{Driver, FrameGenerationKernels, gpus};
use crate::run::plan::nvxrt_env;
use crate::run::spec::driver_variable;
use crate::settings::Settings;

#[derive(Parser, Debug)]
pub struct Args {
    /// Path to a `.pvfg` capture file recorded with `--set dev.fg_capture=<file>`.
    pub capture: PathBuf,
    /// Comma-separated list of backends to compare (e.g. `xefg:2,dlssg:2,dlssg-lite:2,dlssg:3`).
    #[arg(long, default_value = "xefg:2,dlssg:2")]
    pub backends: String,
    /// Use every Nth input frame. Set N to the multiplier to compare against the skipped frames.
    #[arg(long, default_value_t = 1)]
    pub stride: usize,
    /// Compare a rectangle against held-out frames at each phase (stride must match the multiplier).
    #[arg(long, value_name = "X,Y,WIDTH,HEIGHT")]
    pub region: Option<String>,
    /// Output directory for `report.json`, sample PNGs, and optional MP4 comparison videos.
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Encode per-backend MP4 videos and a side-by-side comparison video (requires `ffmpeg`).
    #[arg(long)]
    pub video: bool,
    /// Native capture frame rate (FPS) used to compute real-time playback speed when the `.pvfg`
    /// header has no recorded duration (defaults to 30.0 FPS).
    #[arg(long)]
    pub source_fps: Option<f64>,
    /// Playback speed multiplier for exported videos (`1.0` = real-time, `0.5` = 2x slow-motion).
    #[arg(long, default_value_t = 1.0)]
    pub speed: f64,
    /// Optional explicit output FPS override for exported comparison videos.
    #[arg(long)]
    pub fps: Option<f64>,
}

fn replay_vulkan(
    settings: &Settings,
    driver: &Driver,
    dlssg_modes: &[Mode],
    inherited: impl Iterator<Item = (OsString, OsString)>,
) -> Result<(GpuSettings, BTreeMap<String, Option<OsString>>)> {
    if let Some(problem) = driver.problem(settings) {
        bail!(problem);
    }
    let mut gpu = GpuSettings::for_tools();
    gpu.card = settings.driver.gpu;
    let mut env = BTreeMap::new();
    let mut layer_path = None;
    for (key, value) in inherited {
        if key == "VK_ADD_LAYER_PATH" {
            layer_path = Some(value);
        } else if let Some(key) = key.to_str().filter(|key| driver_variable(key)) {
            env.insert(key.to_owned(), None);
        }
    }
    let folder = settings.paths.dlssg();
    if !dlssg_modes.is_empty() && folder.is_dir() {
        let use_nvxrt = driver.frame_generation_kernels(settings, &gpus()) == FrameGenerationKernels::Nvxrt;
        let layer = folder.join(dlssg::LAYER_FOLDER);
        if use_nvxrt && layer.is_dir() {
            let mut paths = vec![layer];
            if let Some(prev) = layer_path {
                paths.extend(std::env::split_paths(&prev));
            }
            if let Ok(joined) = std::env::join_paths(paths) {
                env.insert("VK_ADD_LAYER_PATH".to_owned(), Some(joined));
            }
            env.extend(nvxrt_env(settings).into_iter().map(|(key, value)| (key, Some(value.into()))));
        }
        gpu.dlssg = Some(dlssg::Asked { use_nvxrt, mode: Mode::Full, shown: Shown::new(6).unwrap(), folder });
    }
    for (key, value) in driver.env(settings) {
        env.insert(key, Some(value.into()));
    }
    if gpu.dlssg.as_ref().is_some_and(|asked| asked.use_nvxrt) {
        env.remove("NVK_EXPERIMENTAL");
    }
    Ok((gpu, env))
}

fn build_side_by_side_video(out_dir: &Path, a: &BackendSpec, b: &BackendSpec, fps: f64) -> Result<PathBuf> {
    let mp4_a = out_dir.join(format!("{}.mp4", a.label()));
    let mp4_b = out_dir.join(format!("{}.mp4", b.label()));
    let out = out_dir.join(format!("compare_{}_vs_{}.mp4", a.label(), b.label()));
    let fps_str = format!("{fps:.3}");
    let filter = format!(
        "[0:v]drawbox=x=12:y=12:w=260:h=44:color=black@0.65:t=fill,drawtext=text='{}':x=24:y=22:fontsize=26:fontcolor=white[va];\
         [1:v]drawbox=x=12:y=12:w=260:h=44:color=black@0.65:t=fill,drawtext=text='{}':x=24:y=22:fontsize=26:fontcolor=white[vb];\
         [va][vb]hstack=inputs=2[v]",
        a.display_name(),
        b.display_name()
    );
    let status = Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-i"])
        .arg(&mp4_a)
        .arg("-i")
        .arg(&mp4_b)
        .args([
            "-filter_complex",
            &filter,
            "-map",
            "[v]",
            "-r",
            &fps_str,
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "14",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(&out)
        .status()
        .context("failed to run ffmpeg for side-by-side comparison")?;
    if !status.success() {
        // Fallback without drawtext if ffmpeg lacks libfreetype.
        let status2 = Command::new("ffmpeg")
            .args(["-y", "-loglevel", "error", "-i"])
            .arg(&mp4_a)
            .arg("-i")
            .arg(&mp4_b)
            .args(["-filter_complex", "[0:v][1:v]hstack=inputs=2[v]", "-map", "[v]", "-c:v", "libx264", "-preset", "fast", "-crf", "14", "-pix_fmt", "yuv420p"])
            .arg(&out)
            .status()
            .context("failed to run ffmpeg hstack fallback")?;
        if !status2.success() {
            bail!("ffmpeg hstack exited with {status2}");
        }
    }
    Ok(out)
}

fn print_summary(header: &FileHeader, stride: usize, reports: &[(BackendReport, Option<f64>)]) {
    println!(
        "\nFG Replay Summary ({}x{}, render {}x{}, {} captured frames, stride {}):",
        header.width, header.height, header.depth_size[0], header.depth_size[1], header.frame_count, stride
    );
    println!(
        "{:<14} | {:>9} | {:>9} | {:>9} | {:>9} | {:>9} | {:>10} | {:>8} | {:>7} | {:>8}",
        "Backend", "Init (ms)", "GPU mean", "GPU p50", "GPU p95", "GPU p99", "GT PSNR", "GT SSIM", "VMAF", "GT MAE"
    );
    println!("{}", "-".repeat(115));
    for (r, vmaf) in reports {
        let psnr = r.gt_psnr_db.map_or_else(|| "—".into(), |v| format!("{v:.2} dB"));
        let ssim = r.gt_ssim.map_or_else(|| "—".into(), |v| format!("{v:.4}"));
        let vmaf_s = vmaf.map_or_else(|| "—".into(), |v| format!("{v:.2}"));
        let mae = r.gt_mae.map_or_else(|| "—".into(), |v| format!("{v:.2}"));
        println!(
            "{:<14} | {:>9.1} | {:>7.2} ms | {:>7.2} ms | {:>7.2} ms | {:>7.2} ms | {:>10} | {:>8} | {:>7} | {:>8}",
            r.spec.display_name(),
            r.init_ms,
            r.gpu_ms_mean,
            r.gpu_ms_p50,
            r.gpu_ms_p95,
            r.gpu_ms_p99,
            psnr,
            ssim,
            vmaf_s,
            mae
        );
    }
}

#[derive(Clone, Copy, Debug)]
struct Region {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
}

impl Region {
    fn parse(value: &str, width: u32, height: u32) -> Result<Self> {
        let coords = value.split(',').map(|s| s.trim().parse::<usize>()).collect::<Result<Vec<_>, _>>()?;
        let [x, y, w, h] = coords[..] else { bail!("--region expects X,Y,WIDTH,HEIGHT") };
        if w == 0 || h == 0 || x.saturating_add(w) > width as usize || y.saturating_add(h) > height as usize {
            bail!("--region must be nonempty and inside {width}x{height}");
        }
        Ok(Self { x, y, width: w, height: h })
    }

    fn mae(self, width: u32, a: &[u8], b: &[u8]) -> f64 {
        let mut sum = 0u64;
        for y in self.y..self.y + self.height {
            let start = 4 * (y * width as usize + self.x);
            for i in (start..start + self.width * 4).step_by(4) {
                for c in 0..3 {
                    sum += u64::from(a[i + c].abs_diff(b[i + c]));
                }
            }
        }
        sum as f64 / (self.width * self.height * 3) as f64
    }
}

fn visual_output(
    header: &FileHeader,
    frames: &[CapturedFrame],
    stride: usize,
    video: bool,
) -> (Option<usize>, bool) {
    if !dlssg::replay::supports_sdr_output(header) {
        eprintln!("Replay images and quality metrics require an SDR RGBA8 capture. Continuing with GPU timings.");
        return (None, false);
    }
    let sample_step = dlssg::replay::sample_step(frames, stride);
    if sample_step.is_none() {
        eprintln!("No continuous frame interval at this stride. Continuing replay without sample PNGs.");
    }
    // A stride-one video includes the real frames even when every pair resets.
    (sample_step, video && (stride == 1 || sample_step.is_some()))
}

pub fn run(args: Args) -> Result<()> {
    let specs: Vec<BackendSpec> = args
        .backends
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| BackendSpec::parse(s).map_err(anyhow::Error::msg))
        .collect::<Result<_>>()?;
    if specs.is_empty() {
        bail!("--backends must list at least one backend (e.g. xefg:2,dlssg:2)");
    }

    let (header, frames) = Reader::read_all(&args.capture).map_err(anyhow::Error::msg)?;
    if frames.len() < 3 {
        bail!("capture {} has only {} frames (need at least 3)", args.capture.display(), frames.len());
    }
    println!(
        "Loaded {} frames ({}x{}, depth {}x{}, motion {}x{}) from {}",
        frames.len(),
        header.width,
        header.height,
        header.depth_size[0],
        header.depth_size[1],
        header.motion_size[0],
        header.motion_size[1],
        args.capture.display()
    );

    let region = args.region.as_deref().map(|r| Region::parse(r, header.width, header.height)).transpose()?;
    if region.is_some() && specs.iter().any(|spec| spec.multiplier != args.stride) {
        bail!("--region requires --stride equal to each backend's multiplier");
    }
    if region.is_some() && !dlssg::replay::supports_sdr_output(&header) {
        bail!("Region metrics require an SDR RGBA8 capture. Use dev.fg_capture_sample for live HDR previews.");
    }
    let resolved = crate::settings::resolve(None, None, &[]).map_err(|e| anyhow::anyhow!("{e}"))?;
    let settings = &resolved.settings;

    let need_xefg = specs.iter().any(|s| s.mode == Mode::Xefg);
    let dlssg_modes: Vec<Mode> = specs.iter().map(|s| s.mode).filter(|m| matches!(m, Mode::Full | Mode::Lite)).collect();
    let need_apex = specs.iter().any(|s| s.mode == Mode::Apex);

    let xefg_dir = settings.paths.xefg();
    let apex_dir = settings.paths.apex_nr();

    let driver = Driver::choose(settings, &gpus());
    let (mut gpu, env) = replay_vulkan(settings, &driver, &dlssg_modes, std::env::vars_os())?;
    for (key, value) in env {
        // SAFETY: replay defers the log writer and has not started Vulkan or worker threads.
        unsafe {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
    }
    crate::logging::start_writer();
    if need_xefg && xefg_dir.is_dir() {
        gpu.xefg = Some(dlssg::xefg::Asked { folder: xefg_dir.clone(), enabled: false, shown: Shown::new(6).unwrap() });
    }
    if need_apex && apex_dir.is_dir() {
        gpu.apex_nr = Some(dlssg::Asked { use_nvxrt: false, mode: Mode::Apex, shown: Shown::new(6).unwrap(), folder: apex_dir.clone() });
    }
    pengvin_gpu::settings::install(gpu);

    // Initialize minimal Windows TEB/PEB when loading Windows PE FG DLLs (XeFG / Apex NR).
    let _teb = if need_xefg || need_apex {
        // SAFETY: no PE images loaded yet; initializes process PEB and main thread TEB.
        unsafe { pengvin_loader::teb_peb::set_up_standalone()? };
        let marker = 0usize;
        let sp = (&raw const marker) as usize;
        Some(pengvin_loader::teb_peb::TebPeb::enter(sp.saturating_sub(4 * 1024 * 1024), sp + 64 * 1024)?)
    } else {
        None
    };

    if need_xefg || need_apex {
        // Windows FG DLLs dynamically import MSVC runtime DLLs; preload them from the title folder if available.
        if let Some(game_dir) = &settings.game {
            let resolver = pengvin_hle::HleResolver::new(pengvin_hle::HostPolicy::none());
            for runtime_dll in ["vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll"] {
                if game_dir.as_ref().join(runtime_dll).is_file() {
                    let _ = unsafe {
                        pengvin_loader::load_late(runtime_dll, game_dir.as_ref(), &|_| false, &resolver, false)
                    };
                }
            }
        }
    }
    if need_xefg {
        pengvin_hle::modules::fidelityfx::xess::attach_fg(&xefg_dir).map_err(anyhow::Error::msg)?;
    }
    if need_apex {
        pengvin_hle::modules::fidelityfx::apex::attach(&apex_dir).map_err(anyhow::Error::msg)?;
    }

    let ctx = VkContext::global().map_err(|e| anyhow::anyhow!("VkContext::global: {e}"))?;
    let out_dir = args.out.clone().unwrap_or_else(|| args.capture.with_extension("replay"));
    let (sample_step, write_video) = visual_output(&header, &frames, args.stride, args.video);
    let mut region_errors = Vec::new();
    let mut export = Export::new(&out_dir, [header.width, header.height], write_video, sample_step)?;
    let mut reports = Vec::new();

    let source_fps = args
        .source_fps
        .or_else(|| header.captured_fps())
        .unwrap_or(30.0)
        .max(1.0);
    let speed = args.speed.max(0.05);
    let backend_fps = |spec: BackendSpec| -> f64 {
        if let Some(explicit) = args.fps {
            return explicit.max(1.0);
        }
        let frames_per_step = if args.stride == 1 {
            spec.multiplier as f64
        } else {
            (spec.multiplier - 1) as f64
        };
        ((source_fps / args.stride.max(1) as f64) * frames_per_step * speed).max(1.0)
    };

    for &spec in &specs {
        let vid_fps = backend_fps(spec);
        if write_video {
            println!("Replaying {} (video {:.2} fps, speed {:.2}x) ...", spec.display_name(), vid_fps, speed);
        } else {
            println!("Replaying {} ...", spec.display_name());
        }
        let label = spec.label();
        let paired = sample_step.is_some() && args.stride == spec.multiplier && args.stride >= 2;
        let mut video = (write_video || paired).then(|| export.video(&label, vid_fps)).transpose()?;
        let mut reference = paired
            .then(|| export.video(&format!("ground_truth_{}x", spec.multiplier), vid_fps))
            .transpose()?;
        let mut sampled = false;
        let report = run_backend(ctx, &header, &frames, spec, args.stride, |step| {
            if let Some(video) = &mut video {
                if let Some(reference) = &mut reference {
                    for (frame, real) in step.generated_rgba.iter().zip(step.ground_truth_rgba) {
                        video.frame(frame)?;
                        reference.frame(real)?;
                    }
                } else {
                    for frame in step.generated_rgba {
                        video.frame(frame)?;
                    }
                    if args.stride == 1 {
                        video.frame(step.real_rgba)?;
                    }
                }
            }
            for (index, pixels) in step.generated_rgba.iter().enumerate() {
                let reference = step.ground_truth_rgba.get(index).copied();
                if let (Some(region), Some(gt)) = (region, reference) {
                    let source = &frames[step.capture_index - args.stride + 1 + index];
                    region_errors.push(serde_json::json!({
                        "backend": label, "step": step.step, "phase": index + 1,
                        "reference_frame": source.meta.title_frame,
                        "mae": region.mae(header.width, pixels, gt),
                    }));
                }
                sampled |= Some(step.step) == sample_step;
                export.sample(step.step, index, &label, pixels, reference.map(|gt| ("ground_truth", gt)))?;
            }
            Ok(())
        })
        .map_err(anyhow::Error::msg)?;
        if let Some(sample_step) = sample_step && !sampled {
            eprintln!("{label} generated no sample at step {sample_step}.");
        }
        let vmaf = match video {
            Some(video) => video.score(reference.as_mut())?,
            None => None,
        };
        reports.push((report, vmaf));
    }

    print_summary(&header, args.stride, &reports);

    let json_reports: Vec<_> = reports
        .iter()
        .map(|(r, vmaf)| {
            serde_json::json!({
                "backend": r.spec.label(),
                "display_name": r.spec.display_name(),
                "multiplier": r.spec.multiplier,
                "init_ms": r.init_ms,
                "frames_evaluated": r.frames_evaluated,
                "generated_frames": r.generated_frames,
                "gpu_ms_mean": r.gpu_ms_mean,
                "gpu_ms_p50": r.gpu_ms_p50,
                "gpu_ms_p95": r.gpu_ms_p95,
                "gpu_ms_p99": r.gpu_ms_p99,
                "gt_psnr_db": r.gt_psnr_db,
                "gt_ssim": r.gt_ssim,
                "gt_vmaf": vmaf,
                "gt_mae": r.gt_mae,
                "gt_samples": r.gt_samples,
            })
        })
        .collect();
    let report_path = out_dir.join("report.json");
    std::fs::write(
        &report_path,
        serde_json::to_string_pretty(&serde_json::json!({
            "capture": args.capture,
            "width": header.width,
            "height": header.height,
            "depth_size": header.depth_size,
            "motion_size": header.motion_size,
            "frame_count": header.frame_count,
            "stride": args.stride,
            "sample_step": sample_step,
            "sample_directory": export.frames.as_deref().and_then(Path::file_name).and_then(|name| name.to_str()),
            "backends": json_reports,
            "region": args.region,
            "region_errors": region_errors,
        }))?,
    )?;
    println!("\nReport written to {}", report_path.display());

    if write_video && specs.len() >= 2 {
        let cmp_fps = backend_fps(specs[0]).max(backend_fps(specs[1]));
        let cmp = build_side_by_side_video(&out_dir, &specs[0], &specs[1], cmp_fps)?;
        println!("Side-by-side video: {} ({:.2} fps)", cmp.display(), cmp_fps);
    }

    Ok(())
}
