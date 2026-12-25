//! `pengvin benchmark matrix`: runs a deterministic matrix of `(upscaler[:model] x quality x fg)`
//! benchmarks, optionally captures `.pvfg` on the benchmark route and runs `fg-replay` per
//! multiplier (for exact ground-truth PSNR/SSIM/VMAF/MAE at both 2x and 3x), and writes a
//! consolidated comparison table (`matrix-report.json` + `matrix-report.csv`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail};
use clap::Args;
use serde::Serialize;
use serde_json::Value;

#[derive(Args, Debug)]
pub(crate) struct MatrixArgs {
    /// Comma-separated upscalers to test (e.g. `xess,fsr4:auto,fsr4:lite,dlss:m,off`).
    #[arg(long, default_value = "fsr4:auto,xess,dlss:m")]
    pub upscalers: String,
    /// Comma-separated upscaler qualities (e.g. `native,quality,balanced,performance`).
    #[arg(long, default_value = "quality")]
    pub qualities: String,
    /// Comma-separated FG modes (e.g. `off,fsr,xefg:2,xefg:3,apex:2,apex:3,dlssg-lite:2,dlssg:2`).
    #[arg(long, default_value = "off,xefg:2,dlssg-lite:2,dlssg:2")]
    pub fgs: String,
    /// Output directory for individual benchmark JSONs, consolidated report, and optional replay.
    #[arg(long)]
    pub out: PathBuf,
    /// Optional profile name passed to each `pengvin benchmark` invocation.
    #[arg(long)]
    pub profile: Option<String>,
    /// Optional manual route file passed to each `pengvin benchmark` invocation.
    #[arg(long)]
    pub route: Option<PathBuf>,
    /// Run one discarded warmup pass before the matrix to ensure a warm shader cache.
    #[arg(long)]
    pub warmup: bool,
    /// Also capture `.pvfg` on the benchmark route and run offline `fg-replay` across Vulkan FG backends.
    #[arg(long)]
    pub capture_fg: bool,
    /// Number of real frames to capture when `--capture-fg` is set.
    #[arg(long, default_value_t = 120)]
    pub capture_fg_frames: u32,
    /// Also encode MP4 comparison videos during `fg-replay`.
    #[arg(long)]
    pub video: bool,
    /// Optional path to an `upscaler-visual-report.json` (from `scripts/compare-upscalers.py` or `upscaler-replay`)
    /// to include upscaler visual quality (PSNR/SSIM/VMAF/MAE) in the table and deterministic rankings.
    #[arg(long, value_name = "FILE")]
    pub visual_report: Option<PathBuf>,
}

#[derive(Clone, Debug)]
struct UpscalerEntry {
    name: String,
    model: Option<String>,
}

impl UpscalerEntry {
    fn parse(text: &str) -> Self {
        match text.split_once(':') {
            Some((name, model)) if !model.is_empty() => Self {
                name: name.to_ascii_lowercase(),
                model: Some(model.to_ascii_lowercase()),
            },
            _ => Self {
                name: text.to_ascii_lowercase(),
                model: None,
            },
        }
    }

    fn label(&self) -> String {
        match &self.model {
            Some(m) => format!("{}-{m}", self.name),
            None => self.name.clone(),
        }
    }

    fn matches(&self, observed: Option<&str>, quality: &str) -> bool {
        let Some(observed) = observed else { return false };
        if matches!(self.name.as_str(), "off" | "title") {
            return observed == self.name;
        }
        let Some((backend, applied)) = observed.split_once(':') else { return false };
        if !applied.eq_ignore_ascii_case(quality) {
            return false;
        }
        if self.name == "dlss" {
            return backend.strip_prefix("dlss_") == Some(self.model.as_deref().unwrap_or("m"));
        }
        backend == self.name
    }

    fn apply_args(&self, cmd: &mut Command, quality: &str) {
        cmd.args(["--set", &format!("display.upscaler={}", self.name)]);
        if self.name != "off" {
            cmd.args(["--set", &format!("display.upscaler_quality={quality}")]);
        }
        match self.name.as_str() {
            "fsr4" => {
                let model = self.model.as_deref().unwrap_or("auto");
                cmd.args(["--set", &format!("display.fsr4_model={model}")]);
            }
            "dlss" => {
                let model = self.model.as_deref().unwrap_or("m");
                cmd.args(["--set", "display.ray_reconstruction=off"]);
                cmd.args(["--set", &format!("display.dlss_preset={model}")]);
            }
            _ => {}
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum FgMode {
    Off,
    Fsr,
    Xefg(u32),
    DlssgLite(u32),
    DlssgFull(u32),
    Apex(u32),
}

impl FgMode {
    fn parse(text: &str) -> Result<Self> {
        let (kind, mult_str) = text.split_once(':').unwrap_or((text, "2"));
        let mult: u32 = mult_str
            .parse()
            .with_context(|| format!("invalid FG multiplier in '{text}'"))?;
        if !(2..=6).contains(&mult) {
            bail!("frame multiplier must be 2 to 6, got {mult}");
        }
        match kind.to_ascii_lowercase().as_str() {
            "fsr" | "fsr3" | "fsr4" | "amd" if mult != 2 => bail!("FSR supports 2x only"),
            "off" | "none" => Ok(Self::Off),
            "fsr" | "fsr3" | "fsr4" | "amd" => Ok(Self::Fsr),
            "xefg" => Ok(Self::Xefg(mult)),
            "dlssg-lite" | "lite" => Ok(Self::DlssgLite(mult)),
            "dlssg" | "dlssg-full" | "full" => Ok(Self::DlssgFull(mult)),
            "apex" | "apex-nr" | "anr" => Ok(Self::Apex(mult)),
            other => bail!("unknown FG mode '{other}' (expected off, fsr, xefg[:N], dlssg-lite[:N], dlssg[:N], apex[:N])"),
        }
    }

    fn label(&self) -> String {
        match self {
            Self::Off => "off".into(),
            Self::Fsr => "fsr".into(),
            Self::Xefg(n) => format!("xefg_{n}x"),
            Self::DlssgLite(n) => format!("dlssg-lite_{n}x"),
            Self::DlssgFull(n) => format!("dlssg_{n}x"),
            Self::Apex(n) => format!("apex-nr_{n}x"),
        }
    }

    fn replay_spec(&self) -> Option<(u32, String)> {
        match *self {
            Self::Xefg(n) => Some((n, format!("xefg:{n}"))),
            Self::DlssgLite(n) => Some((n, format!("dlssg-lite:{n}"))),
            Self::DlssgFull(n) => Some((n, format!("dlssg:{n}"))),
            Self::Apex(n) => Some((n, format!("apex:{n}"))),
            Self::Off | Self::Fsr => None,
        }
    }

    fn apply_args(&self, cmd: &mut Command) {
        if *self != Self::Off {
            cmd.arg("--allow-fg");
        }
        let (mode, shown) = match *self {
            Self::Off => ("off", 2),
            Self::Fsr => ("fsr", 2),
            Self::Xefg(n) => ("xefg", n),
            Self::DlssgLite(n) => ("lite", n),
            Self::DlssgFull(n) => ("full", n),
            Self::Apex(n) => ("apex_nr", n),
        };
        cmd.args(["--set", &format!("display.frame_generation={mode}")]);
        cmd.args(["--set", &format!("display.frame_generation_frames={shown}")]);
    }
}

#[derive(Clone, Debug, Serialize)]
struct ReplayMetrics {
    gpu_ms_mean: f64,
    gpu_ms_p50: f64,
    gpu_ms_p95: f64,
    gpu_ms_p99: f64,
    gt_psnr_db: Option<f64>,
    gt_ssim: Option<f64>,
    gt_vmaf: Option<f64>,
    gt_mae: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
struct UpscalerVisualMetrics {
    psnr_db: Option<f64>,
    ssim: Option<f64>,
    vmaf: Option<f64>,
    mae: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
struct MatrixRow {
    label: String,
    upscaler: String,
    observed_upscaler: Option<String>,
    quality: String,
    fg: String,
    status: String,
    render_extent_px: Option<[u64; 2]>,
    output_extent_px: Option<[u64; 2]>,
    base_fps: Option<f64>,
    base_1pct_low: Option<f64>,
    base_0_1pct_low: Option<f64>,
    base_median_ms: Option<f64>,
    base_p99_ms: Option<f64>,
    base_max_ms: Option<f64>,
    shown_fps: Option<f64>,
    shown_1pct_low: Option<f64>,
    shown_0_1pct_low: Option<f64>,
    shown_median_ms: Option<f64>,
    shown_p99_ms: Option<f64>,
    shown_max_ms: Option<f64>,
    pacing_jitter_ms: Option<f64>,
    pacing_p95_delta_ms: Option<f64>,
    generated_frames: Option<u64>,
    cpu_busy_avg_ms: Option<f64>,
    gpu_busy_avg_ms: Option<f64>,
    gfx_busy_avg_ms: Option<f64>,
    composition_gpu_avg_ms: Option<f64>,
    stutter_count: Option<u64>,
    peak_ram_mb: Option<f64>,
    peak_vram_mb: Option<f64>,
    fg_replay_gpu_mean_ms: Option<f64>,
    fg_replay_gpu_p50_ms: Option<f64>,
    fg_replay_gpu_p95_ms: Option<f64>,
    fg_replay_gpu_p99_ms: Option<f64>,
    fg_gt_psnr_db: Option<f64>,
    fg_gt_ssim: Option<f64>,
    fg_gt_vmaf: Option<f64>,
    fg_gt_mae: Option<f64>,
    upscaler_psnr_db: Option<f64>,
    upscaler_ssim: Option<f64>,
    upscaler_vmaf: Option<f64>,
    upscaler_mae: Option<f64>,
    composite_score: Option<f64>,
    pareto_optimal: bool,
    export_path: PathBuf,
}

#[derive(Clone, Debug, Serialize)]
struct MatrixRankings {
    formula: &'static str,
    best_overall: Option<String>,
    best_fps: Option<String>,
    best_pacing_stability: Option<String>,
    best_base_upscaler: Option<String>,
    best_upscaler_visual_quality: Option<String>,
    best_fg_visual_quality: Option<String>,
    best_fg_efficiency: Option<String>,
    pareto_frontier: Vec<String>,
}

fn split_csv(text: &str) -> Vec<String> {
    text.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

fn parse_export(path: &Path) -> Option<Value> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

fn number(v: Option<&Value>, path: &str) -> Option<f64> {
    v?.pointer(path)?.as_f64()
}

fn count(v: Option<&Value>, path: &str) -> Option<u64> {
    v?.pointer(path)?.as_u64()
}

fn extent(v: Option<&Value>, path: &str) -> Option<[u64; 2]> {
    let arr = v?.pointer(path)?.as_array()?;
    Some([arr.first()?.as_u64()?, arr.get(1)?.as_u64()?])
}

fn measured_segment(v: &Value) -> Option<&Value> {
    v.pointer("/diagnosis/segments")?
        .as_array()?
        .iter()
        .find(|seg| seg.get("segment").and_then(Value::as_str) == Some("measured"))
}

fn load_upscaler_visual_metrics(path: &Path) -> BTreeMap<String, UpscalerVisualMetrics> {
    let mut map = BTreeMap::new();
    let Some(val) = parse_export(path) else {
        return map;
    };
    // Supports either `scripts/compare-upscalers.py` (top-level array) or `upscaler-replay` (`backends` array).
    let entries = val
        .as_array()
        .or_else(|| val.get("backends").and_then(|b| b.as_array()));
    let Some(entries) = entries else {
        return map;
    };
    for e in entries {
        let Some(raw_key) = e
            .get("upscaler")
            .or_else(|| e.get("backend"))
            .and_then(|s| s.as_str())
        else {
            continue;
        };
        let norm_key = raw_key.to_ascii_lowercase().replace('_', "-");
        map.insert(
            norm_key,
            UpscalerVisualMetrics {
                psnr_db: e
                    .get("psnr_db")
                    .or_else(|| e.get("ref_psnr_db"))
                    .and_then(|x| x.as_f64()),
                ssim: e
                    .get("ssim")
                    .or_else(|| e.get("ref_ssim"))
                    .and_then(|x| x.as_f64()),
                vmaf: e
                    .get("vmaf")
                    .or_else(|| e.get("ref_vmaf"))
                    .and_then(|x| x.as_f64()),
                mae: e
                    .get("mae")
                    .or_else(|| e.get("ref_mae"))
                    .and_then(|x| x.as_f64()),
            },
        );
    }
    map
}

fn load_fg_replay_metrics(report_path: &Path, map: &mut BTreeMap<String, ReplayMetrics>) {
    let Some(val) = parse_export(report_path) else {
        return;
    };
    let Some(backends) = val.get("backends").and_then(|b| b.as_array()) else {
        return;
    };
    for b in backends {
        let Some(name) = b.get("backend").and_then(|s| s.as_str()) else {
            continue;
        };
        map.insert(
            name.to_owned(),
            ReplayMetrics {
                gpu_ms_mean: b.get("gpu_ms_mean").and_then(|x| x.as_f64()).unwrap_or(0.0),
                gpu_ms_p50: b.get("gpu_ms_p50").and_then(|x| x.as_f64()).unwrap_or(0.0),
                gpu_ms_p95: b.get("gpu_ms_p95").and_then(|x| x.as_f64()).unwrap_or(0.0),
                gpu_ms_p99: b.get("gpu_ms_p99").and_then(|x| x.as_f64()).unwrap_or(0.0),
                gt_psnr_db: b.get("gt_psnr_db").and_then(|x| x.as_f64()),
                gt_ssim: b.get("gt_ssim").and_then(|x| x.as_f64()),
                gt_vmaf: b.get("gt_vmaf").and_then(|x| x.as_f64()),
                gt_mae: b.get("gt_mae").and_then(|x| x.as_f64()),
            },
        );
    }
}

fn complete(report: &Value, fg: bool) -> bool {
    let export = Some(report);
    number(export, "/statistics/mean_fps").is_some()
        && report.pointer("/evidence/provenance/frame_generation").and_then(Value::as_bool) == Some(fg)
        && (!fg
            || (number(export, "/shown/mean_fps").is_some()
                && count(export, "/shown/generated_frames").unwrap_or(0) != 0))
}

pub(crate) fn run(args: &MatrixArgs) -> Result<()> {
    let exe = std::env::current_exe().context("resolving current pengvin binary")?;
    let upscalers: Vec<UpscalerEntry> = split_csv(&args.upscalers)
        .iter()
        .map(|s| UpscalerEntry::parse(s))
        .collect();
    let qualities = split_csv(&args.qualities);
    let fgs: Vec<FgMode> = split_csv(&args.fgs)
        .iter()
        .map(|s| FgMode::parse(s))
        .collect::<Result<_>>()?;
    if upscalers.is_empty() || qualities.is_empty() || fgs.is_empty() {
        bail!("--upscalers, --qualities, and --fgs must each contain at least one entry");
    }

    for name in args.upscalers.split(',').chain(args.qualities.split(',')) {
        if !name.trim().chars().all(|c| c.is_ascii_alphanumeric() || "_:-".contains(c)) {
            bail!("invalid preset name: {name}");
        }
    }
    for entry in &upscalers {
        match (entry.name.as_str(), entry.model.as_deref()) {
            ("dlss", None | Some("e" | "f" | "j" | "k" | "l" | "m"))
            | ("fsr4", None | Some("auto" | "fp8" | "int8" | "int8_rdna2" | "lite"))
            | ("fsr3" | "xess" | "off" | "title", None) => {}
            _ => bail!("unknown upscaler or model: {}", entry.label()),
        }
    }
    std::fs::create_dir_all(&args.out)
        .with_context(|| format!("creating {}", args.out.display()))?;

    let run = tempfile::tempdir_in(&args.out)?;
    let base_cmd = || {
        let mut cmd = Command::new(&exe);
        cmd.arg("benchmark");
        cmd.args(["--set", "display.fullscreen=true"]);
        if let Some(profile) = &args.profile {
            cmd.args(["--profile", profile]);
        }
        if let Some(route) = &args.route {
            cmd.arg("--route").arg(route);
        }
        cmd
    };

    if args.warmup {
        println!("[matrix] Running discarded warmup pass for shader cache...");
        let warmup_json = args.out.join("_warmup.json");
        let mut cmd = base_cmd();
        cmd.arg("--export").arg(&warmup_json);
        let _ = cmd.status();
    }

    let mut replay_map = BTreeMap::new();
    if args.capture_fg {
        let mut by_mult: BTreeMap<u32, Vec<String>> = BTreeMap::new();
        for fg in &fgs {
            if let Some((mult, spec)) = fg.replay_spec() {
                by_mult.entry(mult).or_default().push(spec);
            }
        }
        if !by_mult.is_empty() {
            let source = upscalers.iter().find(|u| !matches!(u.name.as_str(), "title" | "off"))
                .context("frame capture requires an external upscaler")?;
            let pvfg_path = run.path().join("route.pvfg");
            println!(
                "[matrix] Capturing {} real frames along benchmark route -> {}",
                args.capture_fg_frames,
                pvfg_path.display()
            );
            let capture_json = run.path().join("_capture.json");
            let mut cap_cmd = base_cmd();
            cap_cmd
                .arg("--capture-fg")
                .arg(&pvfg_path)
                .args(["--capture-fg-frames", &args.capture_fg_frames.to_string()])
                .arg("--export")
                .arg(&capture_json);
            source.apply_args(&mut cap_cmd, &qualities[0]);
            fgs.iter()
                .find(|f| f.replay_spec().is_some())
                .unwrap()
                .apply_args(&mut cap_cmd);
            let cap_status = cap_cmd.status().context("running benchmark FG capture pass")?;
            if cap_status.success()
                && parse_export(&capture_json).is_some_and(|v| {
                    complete(&v, true)
                        && source.matches(v.pointer("/evidence/provenance/upscaler").and_then(serde_json::Value::as_str), &qualities[0])
                })
                && std::fs::metadata(&pvfg_path).is_ok_and(|m| m.len() > 64)
            {
                std::fs::rename(&capture_json, args.out.join("_capture.json"))?;
                let captured = args.out.join("route.pvfg");
                std::fs::rename(&pvfg_path, &captured)?;
                for (mult, specs) in by_mult {
                    let replay_out = args.out.join(format!("fg-replay-{mult}x"));
                    println!(
                        "[matrix] Running deterministic offline fg-replay (stride={mult}, backends={})...",
                        specs.join(",")
                    );
                    let mut rep_cmd = Command::new(&exe);
                    rep_cmd
                        .arg("fg-replay")
                        .arg(&captured)
                        .args(["--backends", &specs.join(",")])
                        .args(["--stride", &mult.to_string()])
                        .arg("--out")
                        .arg(&replay_out);
                    if args.video {
                        rep_cmd.arg("--video");
                    }
                    let rep_status = rep_cmd.status().context("running offline fg-replay")?;
                    if rep_status.success() {
                        load_fg_replay_metrics(&replay_out.join("report.json"), &mut replay_map);
                    }
                }
            }
        }
    }

    let visual_map = args
        .visual_report
        .as_deref()
        .map(load_upscaler_visual_metrics)
        .unwrap_or_default();

    let mut rows = Vec::new();
    let total = upscalers.len() * qualities.len() * fgs.len();
    let mut idx = 0usize;

    for upscaler in &upscalers {
        for quality in &qualities {
            if upscaler.name == "off" && quality != &qualities[0] {
                continue;
            }
            for fg in &fgs {
                idx += 1;
                let q_label = if upscaler.name == "off" { "native" } else { quality.as_str() };
                let label = format!("{}_{q_label}_{}", upscaler.label(), fg.label());
                let export_path = args.out.join(format!("{label}.json"));
                println!("[matrix {idx}/{total}] Running {label} ...");

                let mut cmd = base_cmd();
                upscaler.apply_args(&mut cmd, quality);
                fg.apply_args(&mut cmd);
                let current = run.path().join(format!("{idx}.json"));
                cmd.arg("--export").arg(&current);

                let status_res = cmd.status();
                let parsed = parse_export(&current);
                if parsed.is_some() {
                    std::fs::rename(&current, &export_path)?;
                }
                let export = parsed.as_ref();
                let observed_upscaler = export
                    .and_then(|v| v.pointer("/evidence/provenance/upscaler")?.as_str())
                    .map(ToOwned::to_owned);
                let ok = status_res.is_ok_and(|s| s.success())
                    && export.is_some_and(|v| complete(v, *fg != FgMode::Off));
                let measured = export.and_then(measured_segment);
                let replay = replay_map.get(&fg.label());
                let vis_key_full = format!("{}-{q_label}", upscaler.label());
                let visual = visual_map
                    .get(&vis_key_full)
                    .or_else(|| (qualities.len() == 1).then(|| visual_map.get(&upscaler.label())).flatten());

                rows.push(MatrixRow {
                    label,
                    upscaler: upscaler.label(),
                    quality: q_label.to_owned(),
                    fg: fg.label(),
                    status: if !ok {
                        "failed".into()
                    } else if !upscaler.matches(observed_upscaler.as_deref(), q_label) {
                        "upscaler_mismatch".into()
                    } else {
                        "ok".into()
                    },
                    observed_upscaler,
                    render_extent_px: extent(export, "/evidence/provenance/render_extent_px"),
                    output_extent_px: extent(export, "/evidence/provenance/output_extent_px"),
                    base_fps: number(export, "/statistics/mean_fps"),
                    base_1pct_low: number(export, "/statistics/low_1_percent_fps"),
                    base_0_1pct_low: number(export, "/statistics/low_0_1_percent_fps"),
                    base_median_ms: number(export, "/statistics/median_frame_ms"),
                    base_p99_ms: number(export, "/statistics/p99_frame_ms"),
                    base_max_ms: number(export, "/statistics/max_frame_ms"),
                    shown_fps: number(export, "/shown/mean_fps"),
                    shown_1pct_low: number(export, "/shown/low_1_percent_fps"),
                    shown_0_1pct_low: number(export, "/shown/low_0_1_percent_fps"),
                    shown_median_ms: number(export, "/shown/median_frame_ms"),
                    shown_p99_ms: number(export, "/shown/p99_frame_ms"),
                    shown_max_ms: number(export, "/shown/max_frame_ms"),
                    pacing_jitter_ms: number(export, "/shown/pacing_jitter_ms"),
                    pacing_p95_delta_ms: number(export, "/shown/pacing_p95_delta_ms"),
                    generated_frames: count(export, "/shown/generated_frames"),
                    cpu_busy_avg_ms: number(measured, "/timing/cpu_busy_ns/avg").map(|ns| ns / 1_000_000.0),
                    gpu_busy_avg_ms: number(measured, "/timing/gpu_busy_ns/avg").map(|ns| ns / 1_000_000.0),
                    gfx_busy_avg_ms: number(measured, "/timing/gfx_busy_ns/avg").map(|ns| ns / 1_000_000.0),
                    composition_gpu_avg_ms: number(measured, "/timing/composition_gpu_span_ns/avg")
                        .map(|ns| ns / 1_000_000.0),
                    stutter_count: count(measured, "/stutter_count"),
                    peak_ram_mb: count(export, "/statistics/sampled_peak_ram_bytes")
                        .map(|b| b as f64 / (1024.0 * 1024.0)),
                    peak_vram_mb: count(export, "/statistics/sampled_peak_vram_bytes")
                        .map(|b| b as f64 / (1024.0 * 1024.0)),
                    fg_replay_gpu_mean_ms: replay.map(|r| r.gpu_ms_mean),
                    fg_replay_gpu_p50_ms: replay.map(|r| r.gpu_ms_p50),
                    fg_replay_gpu_p95_ms: replay.map(|r| r.gpu_ms_p95),
                    fg_replay_gpu_p99_ms: replay.map(|r| r.gpu_ms_p99),
                    fg_gt_psnr_db: replay.and_then(|r| r.gt_psnr_db),
                    fg_gt_ssim: replay.and_then(|r| r.gt_ssim),
                    fg_gt_vmaf: replay.and_then(|r| r.gt_vmaf),
                    fg_gt_mae: replay.and_then(|r| r.gt_mae),
                    upscaler_psnr_db: visual.and_then(|v| v.psnr_db),
                    upscaler_ssim: visual.and_then(|v| v.ssim),
                    upscaler_vmaf: visual.and_then(|v| v.vmaf),
                    upscaler_mae: visual.and_then(|v| v.mae),
                    composite_score: None,
                    pareto_optimal: false,
                    export_path,
                });
            }
        }
    }

    let rankings = compute_rankings(&mut rows);
    print_table(&rows, &rankings);
    write_outputs(&args.out, &rows, &rankings)?;
    Ok(())
}

fn eff_fps(r: &MatrixRow) -> Option<f64> {
    if r.fg == "off" { r.base_fps } else { r.shown_fps }
}

fn eff_1pct(r: &MatrixRow) -> Option<f64> {
    if r.fg == "off" { r.base_1pct_low } else { r.shown_1pct_low }
}

fn upscaler_quality_norm(r: &MatrixRow) -> Option<f64> {
    if r.upscaler == "off" {
        return Some(1.0);
    }
    if let Some(vmaf) = r.upscaler_vmaf {
        return Some((vmaf / 100.0).clamp(0.0, 1.0));
    }
    if let Some(ssim) = r.upscaler_ssim {
        return Some(ssim.clamp(0.0, 1.0));
    }
    if let Some(psnr) = r.upscaler_psnr_db {
        return Some(((psnr - 20.0) / 25.0).clamp(0.0, 1.0));
    }
    None
}

fn fg_quality_norm(r: &MatrixRow) -> Option<f64> {
    if r.fg == "off" {
        return Some(1.0);
    }
    r.fg_gt_vmaf.map(|v| v / 100.0)
        .or(r.fg_gt_ssim)
        .or_else(|| r.fg_gt_psnr_db.map(|v| (v - 20.0) / 30.0))
        .map(|q| q.clamp(0.0, 1.0))
}

fn eff_quality(r: &MatrixRow) -> Option<f64> {
    Some(upscaler_quality_norm(r)? * fg_quality_norm(r)?)
}

fn compute_rankings(rows: &mut [MatrixRow]) -> MatrixRankings {
    for row in rows.iter_mut() {
        row.composite_score = None;
        row.pareto_optimal = false;
    }
    let measured: Vec<usize> = rows
        .iter()
        .enumerate()
        .filter(|(_, r)| r.status == "ok" && eff_fps(r).is_some())
        .map(|(i, _)| i)
        .collect();

    let ok_indices: Vec<_> = measured.iter().copied().filter(|&i| {
        eff_quality(&rows[i]).is_some() && eff_1pct(&rows[i]).is_some()
    }).collect();
    let min_max = |vals: &[f64]| -> (f64, f64) {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &v in vals {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        (lo, hi)
    };
    let norm = |v: f64, (lo, hi): (f64, f64)| -> f64 {
        if (hi - lo).abs() < 1e-9 {
            1.0
        } else {
            ((v - lo) / (hi - lo)).clamp(0.0, 1.0)
        }
    };

    let scored: Vec<_> = ok_indices.iter().copied().filter(|&i| {
        rows[i].pacing_jitter_ms.is_some() && rows[i].stutter_count.is_some()
    }).collect();
    let fps_vals: Vec<f64> = scored.iter().filter_map(|&i| eff_fps(&rows[i])).collect();
    let low_vals: Vec<f64> = scored
        .iter()
        .filter_map(|&i| eff_1pct(&rows[i]))
        .collect();
    let pace_vals: Vec<f64> = scored
        .iter()
        .map(|&i| {
            rows[i].pacing_jitter_ms.unwrap_or(0.0)
                + rows[i].stutter_count.unwrap_or(0) as f64 * 2.0
        })
        .collect();

    let fps_mm = min_max(&fps_vals);
    let low_mm = min_max(&low_vals);
    let pace_mm = min_max(&pace_vals);

    for (pos, &i) in scored.iter().enumerate() {
        let nf = norm(fps_vals[pos], fps_mm);
        let nl = norm(low_vals[pos], low_mm);
        let np = if pace_mm.0 == pace_mm.1 { 1.0 } else { 1.0 - norm(pace_vals[pos], pace_mm) };
        let Some(nq) = eff_quality(&rows[i]) else { continue };
        rows[i].composite_score = Some(100.0 * (0.35 * nf + 0.25 * nl + 0.15 * np + 0.25 * nq));
    }

    // Pareto frontier over (eff_fps, eff_1pct, eff_quality): higher is better on all 3 axes.
    let mut pareto_frontier = Vec::new();
    for &i in &ok_indices {
        let fa = eff_fps(&rows[i]).unwrap_or(0.0);
        let la = eff_1pct(&rows[i]).unwrap_or(fa);
        let qa = eff_quality(&rows[i]);
        let dominated = ok_indices.iter().any(|&j| {
            if i == j {
                return false;
            }
            let fb = eff_fps(&rows[j]).unwrap_or(0.0);
            let lb = eff_1pct(&rows[j]).unwrap_or(fb);
            let qb = eff_quality(&rows[j]);
            fb >= fa && lb >= la && qb >= qa && (fb > fa || lb > la || qb > qa)
        });
        rows[i].pareto_optimal = !dominated;
        if !dominated {
            pareto_frontier.push(rows[i].label.clone());
        }
    }

    let best_by = |pred: &dyn Fn(&MatrixRow) -> bool, key: &dyn Fn(&MatrixRow) -> Option<f64>| -> Option<String> {
        measured
            .iter()
            .filter(|&&i| pred(&rows[i]))
            .filter_map(|&i| key(&rows[i]).map(|k| (i, k)))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| rows[i].label.clone())
    };

    MatrixRankings {
        formula: "score = 35% eff_fps + 25% eff_1pct_low + 15% pacing_smoothness + 25% visual_quality (upscaler_q * fg_q via VMAF/SSIM)",
        best_overall: best_by(&|_| true, &|r| r.composite_score),
        best_fps: best_by(&|_| true, &eff_fps),
        best_pacing_stability: best_by(&|_| true, &|r| {
            let low = eff_1pct(r)?;
            let jitter = r.pacing_jitter_ms?;
            Some(low / (1.0 + jitter))
        }),
        best_base_upscaler: best_by(&|r| r.fg == "off", &|r| {
            let fps = r.base_fps?;
            let low = r.base_1pct_low?;
            Some(fps * 0.6 + low * 0.4)
        }),
        best_upscaler_visual_quality: best_by(&|r| r.upscaler != "off", &upscaler_quality_norm),
        best_fg_visual_quality: best_by(&|r| r.fg != "off", &fg_quality_norm),
        best_fg_efficiency: best_by(&|r| r.fg != "off", &|r| {
            let ms = r.fg_replay_gpu_mean_ms.filter(|&m| m > 0.0)?;
            Some(eff_quality(r)? / ms)
        }),
        pareto_frontier,
    }
}

fn fmt_opt(v: Option<f64>, decimals: usize) -> String {
    v.map_or_else(|| "—".into(), |x| format!("{x:.decimals$}"))
}

fn print_table(rows: &[MatrixRow], rankings: &MatrixRankings) {
    println!("\nBenchmark Matrix Summary:");
    println!(
        "{:<28} | {:>7} | {:>7} | {:>8} | {:>7} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>5} | {:>6}",
        "Config", "BaseFPS", "Base1%", "ShownFPS", "Shown1%", "Jitter", "GPU ms", "UpVMAF", "FG ms", "FGSSIM", "FGVMAF", "Score", "Pareto"
    );
    println!("{}", "-".repeat(144));
    for r in rows {
        println!(
            "{:<28} | {:>7} | {:>7} | {:>8} | {:>7} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>6} | {:>5} | {:>6}",
            r.label,
            fmt_opt(r.base_fps, 1),
            fmt_opt(r.base_1pct_low, 1),
            fmt_opt(r.shown_fps, 1),
            fmt_opt(r.shown_1pct_low, 1),
            fmt_opt(r.pacing_jitter_ms, 2),
            fmt_opt(r.gpu_busy_avg_ms, 2),
            fmt_opt(r.upscaler_vmaf, 1),
            fmt_opt(r.fg_replay_gpu_mean_ms, 2),
            fmt_opt(r.fg_gt_ssim, 4),
            fmt_opt(r.fg_gt_vmaf, 1),
            fmt_opt(r.composite_score, 1),
            if r.pareto_optimal { "YES" } else { "" },
        );
    }
    println!("\nDeterministic Winners ({}):", rankings.formula);
    let show = |name: &str, val: &Option<String>| {
        println!("  {:<26} {}", name, val.as_deref().unwrap_or("—"));
    };
    show("Best Overall (Score):", &rankings.best_overall);
    show("Best Effective FPS:", &rankings.best_fps);
    show("Best Pacing/Stability:", &rankings.best_pacing_stability);
    show("Best Base Upscaler:", &rankings.best_base_upscaler);
    show("Best Upscaler Quality:", &rankings.best_upscaler_visual_quality);
    show("Best FG Visual Quality:", &rankings.best_fg_visual_quality);
    show("Best FG Efficiency:", &rankings.best_fg_efficiency);
    println!("  {:<26} {}", "Pareto Frontier:", rankings.pareto_frontier.join(", "));
}

const CSV_COLUMNS: [&str; 42] = [
    "label", "upscaler", "observed_upscaler", "quality", "fg", "status", "composite_score", "pareto_optimal",
    "base_fps", "base_1pct_low", "base_0_1pct_low", "base_median_ms", "base_p99_ms", "base_max_ms",
    "shown_fps", "shown_1pct_low", "shown_0_1pct_low", "shown_median_ms", "shown_p99_ms", "shown_max_ms",
    "pacing_jitter_ms", "pacing_p95_delta_ms", "generated_frames", "cpu_busy_avg_ms", "gpu_busy_avg_ms",
    "gfx_busy_avg_ms", "composition_gpu_avg_ms", "stutter_count", "peak_ram_mb", "peak_vram_mb",
    "upscaler_psnr_db", "upscaler_ssim", "upscaler_vmaf", "upscaler_mae", "fg_replay_gpu_mean_ms",
    "fg_replay_gpu_p50_ms", "fg_replay_gpu_p95_ms", "fg_replay_gpu_p99_ms", "fg_gt_psnr_db", "fg_gt_ssim",
    "fg_gt_vmaf", "fg_gt_mae",
];

fn csv_cell(value: &Value) -> String {
    match value {
        Value::Null => String::new(),
        Value::String(text) => text.clone(),
        Value::Number(number) if number.is_f64() => format!("{:.4}", number.as_f64().unwrap_or_default()),
        other => other.to_string(),
    }
}

fn write_outputs(out_dir: &Path, rows: &[MatrixRow], rankings: &MatrixRankings) -> Result<()> {
    let rows = serde_json::to_value(rows)?;
    let json_path = out_dir.join("matrix-report.json");
    let doc = serde_json::json!({
        "rankings": rankings,
        "rows": rows,
    });
    std::fs::write(&json_path, serde_json::to_string_pretty(&doc)?)
        .with_context(|| format!("writing {}", json_path.display()))?;

    let csv_path = out_dir.join("matrix-report.csv");
    let mut csv = CSV_COLUMNS.join(",") + "\n";
    for row in rows.as_array().into_iter().flatten() {
        csv.push_str(&CSV_COLUMNS.map(|column| csv_cell(&row[column])).join(","));
        csv.push('\n');
    }
    std::fs::write(&csv_path, csv).with_context(|| format!("writing {}", csv_path.display()))?;
    println!("\nMatrix reports written to:\n  {}\n  {}", json_path.display(), csv_path.display());
    Ok(())
}
