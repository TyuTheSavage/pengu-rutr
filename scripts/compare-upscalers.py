#!/usr/bin/env python3
"""
Deterministic upscaler visual quality + benchmark comparison helper.

Runs:
  1. Optional `pengvin benchmark matrix` passes for the requested upscalers/FGs.
  2. Deterministic frozen/empty scene PNG captures (`display.upscaler=off` native
     reference vs each upscaler preset) with automatic retry & alignment verification.
  3. Computes PSNR, SSIM, VMAF (via ffmpeg), MAE, optional subpixel/pixel shift
     compensation, amplified error heatmaps, and a 2x2 comparison grid.
"""

import argparse
import glob
import json
import re
import shutil
import subprocess
from pathlib import Path

DEFAULT_BIN = Path(__file__).resolve().parent.parent / "target" / "release" / "pengvin"

FROZEN_SCENE = """# Deterministic frozen scene for pixel-aligned upscaler comparison
go busydowntown -652.87 -182.82 2.39 -
clock 12:00
weather am_sunny
empty on
player hide
wait 4
freeze on
wait 1
shot downtown
"""


def run_cmd(cmd, check=False):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run(cmd, check=check)


def load_png_rgb(path: Path):
    """Decodes PNG into raw RGB24 bytes + (width, height) using ffmpeg."""
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "csv=s=x:p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    w, h = map(int, probe.stdout.strip().split("x"))
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    ).stdout
    return w, h, raw


def ffmpeg_metrics(dist: Path, ref: Path, dx: int = 0, dy: int = 0, size=(1920, 1080)):
    """Computes PSNR, SSIM, and VMAF via ffmpeg, optionally shifting `dist` by `(dx, dy)`."""
    psnr = ssim = vmaf = None
    if dx == 0 and dy == 0:
        filt_ssim = "[0:v][1:v]ssim"
        filt_psnr = "[0:v][1:v]psnr"
        filt_vmaf = "libvmaf"
    else:
        x1, y1 = max(0, dx), max(0, dy)
        x2, y2 = max(0, -dx), max(0, -dy)
        w, h = size[0] - abs(dx), size[1] - abs(dy)
        prefix = f"[0:v]crop={w}:{h}:{x1}:{y1}[a];[1:v]crop={w}:{h}:{x2}:{y2}[b];"
        filt_ssim = prefix + "[a][b]ssim"
        filt_psnr = prefix + "[a][b]psnr"
        filt_vmaf = prefix + "[a][b]libvmaf"

    rs = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(dist), "-i", str(ref), "-lavfi", filt_ssim, "-f", "null", "-"],
        capture_output=True, text=True,
    )
    m = re.search(r"All:([0-9.]+)", rs.stderr)
    if m:
        ssim = float(m.group(1))

    rp = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(dist), "-i", str(ref), "-lavfi", filt_psnr, "-f", "null", "-"],
        capture_output=True, text=True,
    )
    m = re.search(r"average:([0-9.]+|inf)", rp.stderr)
    if m:
        psnr = 99.0 if m.group(1) == "inf" else float(m.group(1))

    rv = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(dist), "-i", str(ref), "-lavfi", filt_vmaf, "-f", "null", "-"],
        capture_output=True, text=True,
    )
    mv = re.search(r"VMAF score:\s*([0-9.]+)", rv.stderr)
    if mv:
        vmaf = float(mv.group(1))
    return psnr, ssim, vmaf


def find_best_shift(dist: Path, ref: Path, size=(1920, 1080), radius: int = 2):
    best = (0.0, 0, 0)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            _, ssim, _ = ffmpeg_metrics(dist, ref, dx=dx, dy=dy, size=size)
            if ssim is not None and ssim > best[0]:
                best = (ssim, dx, dy)
    return best


def mae_and_heatmap(dist: Path, ref: Path, heatmap_out: Path):
    w, h, a = load_png_rgb(dist)
    w2, h2, b = load_png_rgb(ref)
    if (w, h) != (w2, h2):
        return None, (w, h)
    n = w * h
    total_abs = 0
    hm = bytearray(n * 3)
    for i in range(n):
        idx = i * 3
        dr = abs(a[idx] - b[idx])
        dg = abs(a[idx + 1] - b[idx + 1])
        db = abs(a[idx + 2] - b[idx + 2])
        total_abs += dr + dg + db
        t = min(1.0, ((dr + dg + db) / 3.0) * 8.0 / 255.0)
        if t < 0.33:
            k = t / 0.33
            r, g, bl = 0.0, 0.0, k
        elif t < 0.66:
            k = (t - 0.33) / 0.33
            r, g, bl = k, 0.0, 1.0 - k
        else:
            k = (t - 0.66) / 0.34
            r, g, bl = 1.0, k, 0.0
        hm[idx] = int(r * 255)
        hm[idx + 1] = int(g * 255)
        hm[idx + 2] = int(bl * 255)
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{w}x{h}", "-i", "-", "-frames:v", "1", str(heatmap_out)],
        input=bytes(hm), check=True,
    )
    return total_abs / (n * 3.0), (w, h)


def capture_scene(bin_path: str, label: str, scene_file: Path, out_dir: Path, extra_sets: list[str],
                  align_ref: Path | None = None, retries: int = 2):
    dest = out_dir / f"shot_{label}.png"
    if dest.is_file() and dest.stat().st_size > 100_000:
        if align_ref is None:
            print(f"[reuse] Using existing {dest}")
            return dest
        _, ssim, _ = ffmpeg_metrics(dest, align_ref)
        if ssim is not None and ssim > 0.55:
            print(f"[reuse] Using existing {dest} (ssim vs ref={ssim:.3f})")
            return dest

    for attempt in range(1, retries + 2):
        shots_root = out_dir / "raw_shots" / f"{label}_try{attempt}"
        shots_root.mkdir(parents=True, exist_ok=True)
        cmd = [
            bin_path, "run",
            "--scene", str(scene_file),
            "--set", f"dev.script.shots={shots_root}",
            "--set", "display.fullscreen=true",
            "--set", "display.frame_generation=off",
        ]
        for s in extra_sets:
            cmd.extend(["--set", s])
        run_cmd(cmd)
        found = sorted(glob.glob(str(shots_root / "**" / "downtown.png"), recursive=True))
        if not found:
            print(f"[warn] Attempt {attempt} produced no downtown.png for {label}")
            continue
        candidate = Path(found[-1])
        if align_ref is not None:
            _, ssim, _ = ffmpeg_metrics(candidate, align_ref)
            if ssim is None or ssim <= 0.55:
                print(f"[warn] Attempt {attempt} for {label} did not align with reference (ssim={ssim}); retrying")
                continue
        shutil.copy2(candidate, dest)
        return dest
    return None


def main():
    parser = argparse.ArgumentParser(description="Deterministic upscaler visual quality & benchmark suite")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--bin", default=str(DEFAULT_BIN if DEFAULT_BIN.is_file() else "pengvin"),
                        help="Path to pengvin binary")
    parser.add_argument("--upscalers", default="xess", help="Upscalers for benchmark matrix")
    parser.add_argument("--qualities", default="quality", help="Qualities for benchmark matrix")
    parser.add_argument("--fgs", default="off,xefg:2,apex:2", help="FG modes for benchmark matrix")
    parser.add_argument("--skip-bench", action="store_true", help="Skip benchmark matrix runs")
    args = parser.parse_args()

    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    print("\n=== [1/2] Capturing Deterministic Frozen Scene Shots (Native vs FSR4 Auto vs FSR4 Lite vs XeSS) ===", flush=True)
    scene_file = out / "frozen_downtown.txt"
    scene_file.write_text(FROZEN_SCENE)

    configs = [
        ("native", ["display.upscaler=off"]),
        ("fsr4_auto_quality", ["display.upscaler=fsr4", "display.fsr4_model=auto", "display.upscaler_quality=quality"]),
        ("fsr4_lite_quality", ["display.upscaler=fsr4", "display.fsr4_model=lite", "display.upscaler_quality=quality"]),
        ("xess_quality", ["display.upscaler=xess", "display.upscaler_quality=quality"]),
    ]

    shots = {}
    ref = capture_scene(args.bin, configs[0][0], scene_file, out, configs[0][1])
    shots["native"] = ref
    for label, sets in configs[1:]:
        shots[label] = capture_scene(args.bin, label, scene_file, out, sets, align_ref=ref)

    results = []
    if ref and ref.is_file():
        print("\nUpscaler Visual Quality vs Native (frozen downtown scene):")
        print(f"{'Upscaler':<22} | {'PSNR (dB)':>10} | {'SSIM':>8} | {'VMAF':>8} | {'MAE':>8} | {'Aligned (dx,dy)'}")
        print("-" * 88)
        for label, _ in configs[1:]:
            shot = shots.get(label)
            if not shot or not shot.is_file():
                continue
            psnr, ssim, vmaf = ffmpeg_metrics(shot, ref)
            hm_path = out / f"heatmap_{label}_vs_native.png"
            mae, size = mae_and_heatmap(shot, ref, hm_path)
            aligned = None
            if ssim is not None and ssim < 0.90:
                best_s, dx, dy = find_best_shift(shot, ref, size=size)
                if (dx != 0 or dy != 0) and best_s > ssim + 0.01:
                    ap, as_, av = ffmpeg_metrics(shot, ref, dx=dx, dy=dy, size=size)
                    aligned = {"dx": dx, "dy": dy, "psnr_db": ap, "ssim": as_, "vmaf": av}
            results.append({
                "upscaler": label,
                "shot": str(shot),
                "heatmap": str(hm_path),
                "psnr_db": psnr,
                "ssim": ssim,
                "vmaf": vmaf,
                "mae": mae,
                "shift_aligned": aligned,
            })
            fmt = lambda v, d: f"{v:.{d}f}" if v is not None else "—"
            al_str = (
                f"({aligned['dx']},{aligned['dy']}) SSIM={fmt(aligned['ssim'], 4)} VMAF={fmt(aligned['vmaf'], 1)}"
                if aligned else "—"
            )
            print(f"{label:<22} | {fmt(psnr, 2):>10} | {fmt(ssim, 4):>8} | {fmt(vmaf, 2):>8} | {fmt(mae, 2):>8} | {al_str}")

        if all(shots.get(k) for k, _ in configs):
            grid_out = out / "compare_2x2_upscalers.png"
            subprocess.run([
                "ffmpeg", "-y", "-v", "error",
                "-i", str(shots["native"]),
                "-i", str(shots["fsr4_auto_quality"]),
                "-i", str(shots["fsr4_lite_quality"]),
                "-i", str(shots["xess_quality"]),
                "-filter_complex",
                "[0:v][1:v]hstack=inputs=2[top];[2:v][3:v]hstack=inputs=2[bot];[top][bot]vstack=inputs=2[out]",
                "-map", "[out]", "-frames:v", "1", str(grid_out),
            ])
            print(f"\n2x2 comparison grid: {grid_out}")

    report_path = out / "upscaler-visual-report.json"
    report_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Visual report written to: {report_path}")

    if not args.skip_bench:
        print("\n=== [2/2] Running Benchmark Matrix (with upscaler visual report attached) ===", flush=True)
        run_cmd([
            args.bin, "benchmark", "matrix",
            "--upscalers", args.upscalers,
            "--qualities", args.qualities,
            "--fgs", args.fgs,
            "--visual-report", str(report_path),
            "--out", str(out / "matrix"),
        ])


if __name__ == "__main__":
    main()
