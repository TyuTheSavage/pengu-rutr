//! A profile's settings as a file of its own, to keep or to give to someone else. What belongs to one computer
//! (folders, the card, the monitor) is in no such file, and reading one leaves it alone.

use std::collections::BTreeMap;
use std::path::Path;

use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use libdeflater::{CompressionLvl, Compressor, Decompressor};
use pengvin_core::config::{Entry, Origins, Section, Shape, Source};
use pengvin_game::graphics_settings::{Graphics, Preset};
use pengvin_game::resolution::{Fsr4Preset, Output, Upscaler};
use toml::Value;

use super::retired::{self, Part};
use super::{FrameGeneration, RayTracing, Resolved, Settings, TextureDetail, default_preset, layout, parsed};
use crate::benchmark::provenance;

/// The key that marks a file as an export: every other key it holds is a setting.
const MARK: &str = "settings";
const KEY_BINDS: &str = "input.key_binds";
const PRESET: &str = "graphics.preset";
const CONSOLE: &str = "title.console";
const LARGEST: u64 = 1_048_576;
const SHARE_PREFIX: &str = "PV1:";
const MAX_SHARE_TOKEN: usize = 32 * 1024;
const MAX_SHARE_BYTES: usize = 64 * 1024;

/// A setting a file can carry: one the Settings page lists, that is not of this computer.
fn movable(entry: &Entry) -> bool {
    let own = entry.shape == Shape::Path || entry.key == "display.monitor" || entry.key.starts_with("driver.");
    layout::find(&entry.key).is_some() && !entry.diagnostic && !own
}

/// Key bindings kept in a file of their own: a folder of this computer, like every other path.
fn binds_file(entry: &Entry) -> bool {
    entry.key == KEY_BINDS && entry.value.as_ref().and_then(Value::as_str).is_some_and(|text| text != "built-in")
}

/// The settings the open profile changes, its own and the ones it inherits. The graphics preset and the key bindings
/// are offered even at their defaults: the first depends on the console, and a file without the second leaves the
/// reader's own.
pub fn exported(resolved: &Resolved) -> Vec<(String, Value)> {
    resolved
        .entries()
        .into_iter()
        .filter(|entry| movable(entry) && !binds_file(entry))
        .filter(|entry| entry.source != Source::Default || matches!(entry.key.as_str(), PRESET | KEY_BINDS))
        .filter_map(|entry| Some((entry.key, entry.value?)))
        .collect()
}

/// A file holding `values`, some or all of [`exported`].
pub fn export(values: &[(String, Value)]) -> Result<String, String> {
    let mut table = toml::Table::new();
    for (key, value) in values {
        Part::set(&mut table, key, value.clone());
    }
    let body = toml::to_string(&table).map_err(|error| error.to_string())?;
    Ok(format!("{MARK} = \"pengvin\"\n\n{body}"))
}

#[derive(Debug, PartialEq)]
pub struct Change {
    pub key: String,
    /// None removes the key: the setting goes back to its default.
    pub value: Option<Value>,
    /// The file sets it; otherwise it is a setting the file leaves at its default.
    pub given: bool,
}

#[derive(Debug, PartialEq)]
pub struct Import {
    /// Every setting a file can carry, as the file has it.
    pub changes: Vec<Change>,
    /// How many settings of the file this build does not have.
    pub unknown: usize,
    /// The settings whose value in the file this build refuses.
    pub refused: Vec<String>,
}

pub fn read(file: &Path) -> Result<String, String> {
    let meta = file.metadata().map_err(|error| format!("Couldn’t open the file: {error}"))?;
    if !meta.is_file() || meta.len() > LARGEST {
        return Err("Choose a settings file up to 1 MB.".to_owned());
    }
    std::fs::read_to_string(file).map_err(|error| format!("Couldn’t read the file: {error}"))
}

fn leaves(table: &toml::Table) -> usize {
    table.values().map(|value| value.as_table().map_or(1, leaves)).sum()
}

/// What `text` changes in the open profile of `resolved`. A whole config.toml reads too, by its top part.
pub fn import(text: &str, resolved: &Resolved) -> Result<Import, String> {
    let mut table: toml::Table = text.parse().map_err(|error: toml::de::Error| format!("This isn’t a settings file: {}", error.message()))?;
    let mark = table.remove(MARK);
    table.remove("profile");
    retired::fold_config(&mut table);

    let mut defaults = Settings::default();
    defaults.apply_gpu_defaults(&Origins::default(), resolved.settings.driver.gpu);
    let preset = Part::get(&table, PRESET).and_then(|value| value.try_into::<Preset>().ok()).unwrap_or_else(|| {
        let console = Part::get(&table, CONSOLE).and_then(|value| value.try_into().ok());
        default_preset(console.unwrap_or(resolved.settings.title.console), resolved.settings.driver.gpu)
    });
    defaults.graphics = Graphics { preset, ..Graphics::preset_values(preset) };
    let mut entries = Vec::new();
    defaults.entries("", &Origins::default(), &mut entries);

    let (_, inherited) = resolved.inherited();
    let (mut changes, mut refused, mut found) = (Vec::new(), Vec::new(), false);
    for entry in &entries {
        let given = Part::get(&table, &entry.key);
        Part::remove(&mut table, &entry.key);
        if !movable(entry) {
            continue;
        }
        let (value, given) = match given {
            Some(value) => {
                found = true;
                let Ok(value) = parsed(&entry.key, &value.to_string()) else {
                    refused.push(entry.title.clone());
                    continue;
                };
                if binds_file(&Entry { value: Some(value.clone()), ..entry.clone() }) {
                    continue;
                }
                (Some(value), true)
            }
            None if entry.key == KEY_BINDS => continue,
            // A profile that only drops the key would take the base file's value instead of the default.
            None if *inherited.of(&entry.key) != Source::Default => (entry.value.clone(), false),
            None => (None, false),
        };
        changes.push(Change { key: entry.key.clone(), value, given });
    }
    if mark.is_none() && !found {
        return Err("This file has no settings to import.".to_owned());
    }
    Ok(Import { changes, unknown: if mark.is_some() { leaves(&table) } else { 0 }, refused })
}

/// Groups pre-selected when sharing a config as text: visual, display, and system settings.
pub fn default_share_group(group: &str) -> bool {
    matches!(group, "Display" | "Graphics" | "System")
}

fn is_url_safe_b64(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_')
}

/// Encodes `values` into a compact, single-line `PV1:...` string suitable for chat.
pub fn encode_share(values: &[(String, Value)]) -> Result<String, String> {
    let mut table = toml::Table::new();
    for (key, value) in values {
        Part::set(&mut table, key, value.clone());
    }
    let raw = toml::to_string(&table).map_err(|error| error.to_string())?;
    let mut compressor = Compressor::new(CompressionLvl::best());
    let mut compressed = vec![0u8; compressor.zlib_compress_bound(raw.len())];
    let size = compressor
        .zlib_compress(raw.as_bytes(), &mut compressed)
        .map_err(|error| format!("Couldn’t compress settings: {error}"))?;
    compressed.truncate(size);
    Ok(format!("{SHARE_PREFIX}{}", URL_SAFE_NO_PAD.encode(&compressed)))
}

/// Finds the first `PV1:...` token inside pasted text (including full Fluxer/Markdown posts).
pub fn extract_share_token(text: &str) -> Option<&str> {
    let mut rest = text;
    while let Some(at) = rest.find(SHARE_PREFIX) {
        let candidate = &rest[at..];
        let payload = &candidate[SHARE_PREFIX.len()..];
        let end = payload.bytes().take_while(|&b| is_url_safe_b64(b)).count();
        if end > 0 {
            return Some(&candidate[..SHARE_PREFIX.len() + end]);
        }
        rest = payload;
    }
    None
}

/// True when `text` contains a newer `PV<n>:` token that this build does not understand.
fn has_future_share_version(text: &str) -> bool {
    let mut rest = text;
    while let Some(at) = rest.find("PV") {
        let after = &rest[at + 2..];
        let digits = after.bytes().take_while(u8::is_ascii_digit).count();
        if digits > 0
            && after.as_bytes().get(digits) == Some(&b':')
            && &after[..digits] != "1"
            && after.as_bytes().get(digits + 1).is_some_and(|&b| is_url_safe_b64(b))
        {
            return true;
        }
        rest = after;
    }
    false
}

/// Decodes a pasted chat message, `PV1:...` code, or raw TOML into text for [`import`].
pub fn decode_share(text: &str) -> Result<String, String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err("Paste a config code to import.".to_owned());
    }
    if let Some(token) = extract_share_token(trimmed) {
        if token.len() > MAX_SHARE_TOKEN {
            return Err("This config code is too large to import.".to_owned());
        }
        let compressed = URL_SAFE_NO_PAD
            .decode(&token[SHARE_PREFIX.len()..])
            .map_err(|_error| "This config code is incomplete or damaged.".to_owned())?;
        let mut out = vec![0u8; MAX_SHARE_BYTES];
        let size = match Decompressor::new().zlib_decompress(&compressed, &mut out) {
            Ok(size) => size,
            Err(libdeflater::DecompressionError::InsufficientSpace) => {
                return Err("This config code is too large to import.".to_owned());
            }
            Err(_) => return Err("This config code is incomplete or damaged.".to_owned()),
        };
        out.truncate(size);
        let body = String::from_utf8(out).map_err(|_error| "This config code is incomplete or damaged.".to_owned())?;
        return Ok(format!("{MARK} = \"pengvin\"\n\n{body}"));
    }
    if has_future_share_version(trimmed) {
        return Err("This config code needs a newer version of PengVIn.".to_owned());
    }
    if trimmed.parse::<toml::Table>().is_ok() {
        return Ok(trimmed.to_owned());
    }
    Err("No PengVIn config code found in the pasted text.".to_owned())
}

const SUMMARY_KEYS: &[&str] = &[
    "display.output",
    "graphics.preset",
    "title.console",
    "display.upscaler",
    "display.upscaler_quality",
    "display.render_scale",
    "display.frame_generation",
    "display.frame_generation_frames",
    "display.ray_tracing",
    "display.ray_traced_reflections",
    "display.ray_traced_lighting",
    "display.ray_traced_shadows",
    "display.ray_regeneration",
    "display.ray_reconstruction",
    "display.neural_rendering",
    "display.texture_detail",
    "display.hdr",
];

fn preset_short(preset: Preset) -> &'static str {
    match preset {
        Preset::Handheld => "Handheld",
        Preset::SeriesS => "Series S",
        Preset::SeriesX => "Series X",
        Preset::Ps5 => "PS5",
        Preset::Ps5Pro => "PS5 Pro",
    }
}

fn quality_short(quality: Fsr4Preset) -> &'static str {
    match quality {
        Fsr4Preset::NativeAA => "Native AA",
        Fsr4Preset::UltraQuality => "Ultra Quality",
        Fsr4Preset::Quality => "Quality",
        Fsr4Preset::Balanced => "Balanced",
        Fsr4Preset::Performance => "Performance",
        Fsr4Preset::UltraPerformance => "Ultra Perf",
    }
}

/// Short, high-impact summary of the picked settings for chat sharing (resolution, preset,
/// upscaler, frame generation, ray tracing, neural rendering, textures, HDR).
pub fn summarize_share(picked: &[(String, Value)], settings: &Settings, monitor_size: Option<(u32, u32)>) -> String {
    let map: BTreeMap<&str, &Value> = picked.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let get = |key: &str| map.get(key).copied();
    let mut parts: Vec<String> = Vec::new();

    let output = get("display.output")
        .and_then(|v| v.clone().try_into::<Output>().ok())
        .or(settings.display.output);
    let resolution = match output {
        Some(Output::Size(w, h)) => Some(format!("{w}×{h}")),
        Some(Output::Monitor) | None => monitor_size.map(|(w, h)| format!("{w}×{h}")),
    };
    if let Some(res) = resolution {
        parts.push(res);
    }

    let preset = get(PRESET)
        .and_then(|v| v.clone().try_into::<Preset>().ok())
        .unwrap_or(settings.graphics.preset);
    parts.push(preset_short(preset).to_owned());

    let upscaler = get("display.upscaler")
        .and_then(|v| v.clone().try_into::<Upscaler>().ok())
        .unwrap_or(settings.display.upscaler);
    let quality = get("display.upscaler_quality")
        .and_then(|v| v.clone().try_into::<Fsr4Preset>().ok())
        .unwrap_or(settings.display.upscaler_quality);
    let render_scale = get("display.render_scale")
        .and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)))
        .or_else(|| settings.display.render_scale.map(|s| f64::from(s.get())));
    let upscaler_label = match upscaler {
        Upscaler::Fsr4 => format!("FSR 4 {}", quality_short(quality)),
        Upscaler::Fsr3 => format!("FSR 3.1 {}", quality_short(quality)),
        Upscaler::Dlss => format!("DLSS {}", quality_short(quality)),
        Upscaler::Xess => format!("XeSS {}", quality_short(quality)),
        Upscaler::Off => "Native".to_owned(),
        Upscaler::Title => match render_scale {
            Some(scale) => format!("TAAU {}%", (scale * 100.0).round() as u32),
            None => "Title TAAU".to_owned(),
        },
    };
    parts.push(upscaler_label);

    let fg = get("display.frame_generation")
        .and_then(|v| v.clone().try_into::<FrameGeneration>().ok())
        .unwrap_or(settings.display.frame_generation);
    if fg != FrameGeneration::Off {
        let frames = get("display.frame_generation_frames")
            .and_then(|v| v.as_integer())
            .and_then(|n| u32::try_from(n).ok())
            .unwrap_or_else(|| settings.display.frame_generation_frames.get());
        let base = match fg {
            FrameGeneration::Off => "",
            FrameGeneration::Fsr => "FSR FG",
            FrameGeneration::Lite => "DLSS FG Lite",
            FrameGeneration::Full => "DLSS FG",
            FrameGeneration::Xefg => "XeFG",
            FrameGeneration::ApexNr => "Apex NR",
        };
        if matches!(fg, FrameGeneration::Fsr | FrameGeneration::Lite | FrameGeneration::Full) && frames >= 2 {
            parts.push(format!("{base} {frames}×"));
        } else {
            parts.push(base.to_owned());
        }
    }

    let rt = get("display.ray_tracing")
        .and_then(|v| v.clone().try_into::<RayTracing>().ok())
        .unwrap_or(settings.display.ray_tracing);
    let rt_refl = get("display.ray_traced_reflections")
        .and_then(Value::as_bool)
        .unwrap_or(settings.display.ray_traced_reflections);
    let rt_gi = get("display.ray_traced_lighting")
        .and_then(Value::as_bool)
        .unwrap_or(settings.display.ray_traced_lighting);
    let rt_shadows = get("display.ray_traced_shadows")
        .and_then(Value::as_bool)
        .unwrap_or(settings.display.ray_traced_shadows);
    let rt_label = match rt.with_parts([rt_refl, rt_gi, rt_shadows]) {
        RayTracing::On => "RT On",
        RayTracing::Minimal => "RT Minimal",
        RayTracing::Custom => "RT Custom",
    };
    parts.push(rt_label.to_owned());

    let ray_regen = get("display.ray_regeneration")
        .and_then(Value::as_bool)
        .unwrap_or(settings.display.ray_regeneration);
    if ray_regen {
        parts.push("Ray Regen".to_owned());
    }
    let ray_recon = match get("display.ray_reconstruction") {
        Some(v) => v.as_str().is_some_and(|s| s != "off"),
        None => settings.display.ray_reconstruction.active().is_some(),
    };
    if ray_recon {
        parts.push("Ray Recon".to_owned());
    }

    let neural = get("display.neural_rendering")
        .and_then(Value::as_bool)
        .unwrap_or(settings.display.neural_rendering);
    if neural {
        parts.push("DLSSNR".to_owned());
    }

    let tex = get("display.texture_detail")
        .and_then(|v| v.clone().try_into::<TextureDetail>().ok())
        .unwrap_or(settings.display.texture_detail);
    match tex {
        TextureDetail::Full => {}
        TextureDetail::Half => parts.push("Textures 50%".to_owned()),
        TextureDetail::Quarter => parts.push("Textures 25%".to_owned()),
    }

    let hdr = get("display.hdr")
        .and_then(Value::as_bool)
        .unwrap_or(settings.display.hdr);
    if hdr {
        parts.push("HDR".to_owned());
    }

    let extra = picked.iter().filter(|(k, _)| !SUMMARY_KEYS.contains(&k.as_str())).count();
    let joined = parts.join(" · ");
    if extra > 0 {
        format!("{joined} (+{extra} more)")
    } else {
        joined
    }
}

/// Formats the final Fluxer-ready copy-paste message from optional summary, optional hardware, and the `PV1:...` code.
pub fn format_share_post(summary: Option<&str>, hardware: Option<&str>, token: &str) -> String {
    let summary = summary.map(str::trim).filter(|s| !s.is_empty());
    let hardware = hardware.map(str::trim).filter(|s| !s.is_empty());
    if summary.is_none() && hardware.is_none() {
        return token.to_owned();
    }
    let mut lines = Vec::new();
    if let Some(summary) = summary {
        lines.push(format!("**PengVIn Config** — {summary}"));
    }
    if let Some(hardware) = hardware {
        lines.push(format!("**Hardware:** {hardware}"));
    }
    lines.push(format!("`{token}`"));
    lines.join("\n")
}

fn clean_cpu_label(raw: &str) -> String {
    let mut name = raw.replace("(R)", "").replace("(TM)", "");
    for prefix in ["AMD ", "Intel "] {
        if let Some(stripped) = name.strip_prefix(prefix) {
            name = stripped.to_owned();
            break;
        }
    }
    if let Some(without_proc) = name.strip_suffix(" Processor") {
        let trimmed = without_proc.trim_end();
        if let Some(without_core) = trimmed.strip_suffix("-Core") {
            let before_count = without_core.trim_end_matches(|c: char| c.is_ascii_digit()).trim_end();
            if !before_count.is_empty() {
                name = before_count.to_owned();
            }
        } else {
            name = trimmed.to_owned();
        }
    }
    name.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn ram_gib(meminfo: &str) -> Option<u32> {
    let kib = meminfo.lines().find_map(|line| {
        line.strip_prefix("MemTotal:")?
            .split_whitespace()
            .next()?
            .parse::<u64>()
            .ok()
    })?;
    if kib == 0 {
        return None;
    }
    let gib = if kib >= (4 << 20) {
        kib.div_ceil(4 << 20) * 4
    } else {
        kib.div_ceil(1 << 20)
    };
    u32::try_from(gib).ok()
}

/// Formats detected GPU, CPU, and RAM into a concise single-line hardware string.
pub fn format_hardware(gpu: Option<&str>, cpuinfo: &str, meminfo: &str) -> String {
    let mut parts = Vec::new();
    if let Some(gpu) = gpu.map(str::trim).filter(|s| !s.is_empty()) {
        parts.push(gpu.to_owned());
    }
    if let Some(cpu) = provenance::processor(cpuinfo).map(|name| clean_cpu_label(&name)).filter(|s| !s.is_empty()) {
        parts.push(cpu);
    }
    if let Some(gib) = ram_gib(meminfo) {
        parts.push(format!("{gib} GB RAM"));
    }
    parts.join(" · ")
}

/// Reads local `/proc/cpuinfo` and `/proc/meminfo` with the selected GPU label.
pub fn detect_hardware(gpu: Option<&str>) -> String {
    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let meminfo = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    format_hardware(gpu, &cpuinfo, &meminfo)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::{resolve, write_all};

    fn open(text: &str, profile: Option<&str>) -> (tempfile::TempDir, Resolved) {
        let folder = tempfile::tempdir().unwrap();
        let file = folder.path().join("config.toml");
        std::fs::write(&file, text).unwrap();
        let resolved = resolve(Some(&file), profile, &[]).unwrap();
        (folder, resolved)
    }

    fn apply(text: &str, onto: &Resolved) -> Resolved {
        let import = import(text, onto).unwrap();
        let changes: Vec<_> = import.changes.iter().map(|change| (change.key.as_str(), change.value.as_ref())).collect();
        write_all(&onto.file, onto.profile.as_deref(), &changes).unwrap();
        resolve(Some(&onto.file), onto.profile.as_deref(), &[]).unwrap()
    }

    #[test]
    fn share_string_round_trips_settings_and_stays_compact() {
        let (_src, source) = open(
            "game = '/mine'\n[paths]\nsaves = '/mine/saves'\n\
             [display]\nupscaler = 'fsr4'\nframe_interval = 16.667\nmonitor = 'DP-1'\n\
             [graphics]\npreset = 'ps5_pro'\nlod_scale = 1.35\n[driver]\nvulkan = 'radv'\n\
             [audio]\nmute = true\n",
            None,
        );
        let picked: Vec<_> = exported(&source)
            .into_iter()
            .filter(|(key, _)| layout::find(key).is_some_and(|(row, _)| default_share_group(row.group)))
            .collect();
        let token = encode_share(&picked).unwrap();
        assert!(token.starts_with(SHARE_PREFIX), "{token}");
        assert!(token.len() < 300, "token should stay compact for chat: {} chars", token.len());

        let decoded = decode_share(&token).unwrap();
        let (_dst, before) = open("", None);
        let after = apply(&decoded, &before);
        assert_eq!(after.settings.display.upscaler, Upscaler::Fsr4);
        assert_eq!(after.settings.graphics.preset, Preset::Ps5Pro);
        assert_eq!(after.settings.graphics.lod_scale, Some(1.35));
    }

    #[test]
    fn decode_share_extracts_tokens_from_chat_and_rejects_bad_inputs() {
        let token = encode_share(&[
            ("display.upscaler".into(), Value::String("fsr4".into())),
            ("display.hdr".into(), Value::Boolean(true)),
        ])
        .unwrap();
        let mut tampered = token.clone().into_bytes();
        let last = tampered.len() - 1;
        tampered[last] = if tampered[last] == b'A' { b'B' } else { b'A' };
        let tampered = String::from_utf8(tampered).unwrap();

        let oversized_raw = vec![b' '; MAX_SHARE_BYTES + 1024];
        let mut comp = Compressor::new(CompressionLvl::best());
        let mut buf = vec![0u8; comp.zlib_compress_bound(oversized_raw.len())];
        let n = comp.zlib_compress(&oversized_raw, &mut buf).unwrap();
        let bomb = format!("{SHARE_PREFIX}{}", URL_SAFE_NO_PAD.encode(&buf[..n]));

        let cases = [
            ("bare token", token.clone(), true),
            (
                "fluxer markdown post",
                format!("**PengVIn Config** — 2560×1440 · PS5 Pro\n**Hardware:** RX 9070 XT\n`{token}`"),
                true,
            ),
            ("fenced code block with prose", format!("try this:\n```\n{token}\n```\nthanks!"), true),
            ("empty PV1 prefix before real token", format!("paste a PV1: code like `{token}`"), true),
            ("raw toml fallback", "[display]\nhdr = true\n".to_owned(), true),
            ("empty", "   ".to_owned(), false),
            ("random chat text", "hey check out my config".to_owned(), false),
            ("truncated token", token[..12].to_owned(), false),
            ("tampered checksum", tampered, false),
            ("future version", "PV2:eJxLSSxJBAAC2AE7".to_owned(), false),
            ("decompression bomb", bomb, false),
        ];
        for (name, input, want_ok) in cases {
            let res = decode_share(&input);
            assert_eq!(res.is_ok(), want_ok, "case {name}: {res:?}");
        }
    }

    #[test]
    fn share_summary_highlights_major_settings_and_omits_fps_cap() {
        let (_folder, resolved) = open(
            "[display]\nupscaler = 'fsr4'\nupscaler_quality = 'balanced'\nframe_generation = 'fsr'\n\
             frame_generation_frames = 3\nframe_interval = 16.667\nray_tracing = 'minimal'\n\
             neural_rendering = true\ntexture_detail = 'half'\nhdr = true\nvignette = false\n\
             [graphics]\npreset = 'ps5_pro'\n",
            None,
        );
        let picked: Vec<_> = exported(&resolved)
            .into_iter()
            .filter(|(key, _)| layout::find(key).is_some_and(|(row, _)| default_share_group(row.group)))
            .collect();
        let summary = summarize_share(&picked, &resolved.settings, Some((3440, 1440)));

        assert!(summary.contains("3440×1440"), "monitor resolution fallback: {summary}");
        assert!(summary.contains("PS5 Pro"), "{summary}");
        assert!(summary.contains("FSR 4 Balanced"), "{summary}");
        assert!(summary.contains("FSR FG 3×"), "{summary}");
        assert!(summary.contains("RT Minimal"), "{summary}");
        assert!(summary.contains("DLSSNR"), "{summary}");
        assert!(summary.contains("Textures 50%"), "{summary}");
        assert!(summary.contains("HDR"), "{summary}");
        assert!(!summary.contains("16.667") && !summary.contains("60 FPS"), "fps cap omitted: {summary}");
        assert!(summary.contains("(+2 more)"), "frame_interval + vignette counted as extra: {summary}");

        let mut with_output = picked;
        with_output.push(("display.output".into(), Value::String("2560x1440".into())));
        let explicit = summarize_share(&with_output, &resolved.settings, Some((3440, 1440)));
        assert!(explicit.starts_with("2560×1440 · "), "{explicit}");
    }

    #[test]
    fn format_share_post_switches_between_markdown_and_bare_token() {
        let cases = [
            (
                "summary and hardware",
                Some("2560×1440 · PS5 Pro"),
                Some("RX 9070 XT · 32 GB RAM"),
                "**PengVIn Config** — 2560×1440 · PS5 Pro\n**Hardware:** RX 9070 XT · 32 GB RAM\n`PV1:abc`",
            ),
            ("summary only", Some("2560×1440 · PS5 Pro"), None, "**PengVIn Config** — 2560×1440 · PS5 Pro\n`PV1:abc`"),
            ("hardware only", None, Some("RX 9070 XT"), "**Hardware:** RX 9070 XT\n`PV1:abc`"),
            ("neither", None, Some("   "), "PV1:abc"),
        ];
        for (name, summary, hardware, want) in cases {
            assert_eq!(format_share_post(summary, hardware, "PV1:abc"), want, "case {name}");
        }
    }

    #[test]
    fn format_hardware_cleans_detected_cpu_gpu_and_ram() {
        let cpuinfo = "processor\t: 0\nmodel name\t: AMD Ryzen 7 9800X3D 8-Core Processor\n";
        let meminfo = "MemTotal:       32651200 kB\n";
        assert_eq!(
            format_hardware(Some("RX 9070 XT"), cpuinfo, meminfo),
            "RX 9070 XT · Ryzen 7 9800X3D · 32 GB RAM"
        );
        let intel = "processor\t: 0\nmodel name\t: Intel(R) Core(TM) i7-14700K CPU @ 3.40GHz\n";
        assert_eq!(
            format_hardware(Some("RTX 4080"), intel, "MemTotal: 65536000 kB\n"),
            "RTX 4080 · Core i7-14700K CPU · 64 GB RAM"
        );
    }
}
