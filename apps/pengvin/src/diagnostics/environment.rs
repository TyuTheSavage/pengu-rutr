use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};

use pengvin_core::config::Source;
use pengvin_core::diagnostics::{Baseline, Environment, Mod, Payload, crash::mod_name, perf::Performance};
use pengvin_core::switch;
use pengvin_gpu::vk::context::Adapter;
use pengvin_gpu::vk::host::{MenuFacts, Rdna};
use pengvin_runtime::mods::DiscoveredMod;
use serde::{Deserialize, Serialize};

use super::storage;
use crate::benchmark::provenance;
use crate::run::driver::{Driver, Gpu, NVIDIA};
use crate::run::{Session, bus::Bus, channel::Message, nouveau};
use crate::settings::switch_host;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Runtime {
    Mark(super::marker::Mark),
    ShaderCache(bool),
    RamInL2(bool),
    Device {
        vendor: u32,
        device: u32,
        model: String,
        driver: String,
        integrated: bool,
        vram_mib: u64,
        wayland: Option<bool>,
    },
    Display {
        output: [u32; 2],
        render: [u32; 2],
        upscaler: String,
        generated: bool,
    },
}

static ENABLED: AtomicBool = AtomicBool::new(false);

pub(super) fn install() {
    ENABLED.store(true, Ordering::Release);
    pengvin_gpu::vk::observe_device(device);
    pengvin_gpu::vk::on_ram_in_l2(|kept| {
        if let Some(channel) = crate::CHANNEL.get() {
            channel.send(&Message::Diagnostic(Runtime::RamInL2(kept)));
        }
    });
    pengvin_gpu::d3d12x::on_shader_object_cache_opened(|cache| {
        if let Some(channel) = crate::CHANNEL.get() {
            channel.send(&Message::Diagnostic(Runtime::ShaderCache(cache.listed > 0)));
        }
    });
}

fn device(adapter: &Adapter, driver: String) {
    if let Some(channel) = crate::CHANNEL.get() {
        channel.send(&Message::Diagnostic(Runtime::Device {
            vendor: adapter.vendor,
            device: adapter.device,
            model: adapter.name.clone(),
            driver,
            integrated: adapter.integrated,
            vram_mib: adapter.local_vram_mib,
            wayland: pengvin_win32::window::connected_to_wayland(),
        }));
    }
}

pub fn display(output: [u32; 2], render: [u32; 2], upscaler: &str, generated: bool) {
    if ENABLED.load(Ordering::Acquire)
        && let Some(channel) = crate::CHANNEL.get()
    {
        channel.send(&Message::Diagnostic(Runtime::Display {
            output,
            render,
            upscaler: upscaler.to_owned(),
            generated,
        }));
    }
}

fn label(value: impl Serialize) -> Option<String> {
    serde_json::to_value(value)
        .ok()?
        .as_str()
        .map(str::to_owned)
}

fn architecture(vendor: u32, device: u32) -> Option<String> {
    let name = match MenuFacts::resolve(vendor, device, "").rdna {
        Rdna::Rdna2 => "rdna2",
        Rdna::Rdna3 => "rdna3",
        Rdna::Rdna4 => "rdna4",
        Rdna::None if vendor == NVIDIA => match device {
            0x1e00..=0x1fff | 0x2180..=0x21ff => "turing",
            0x20b0..=0x20ff | 0x2200..=0x25ff => "ampere",
            0x2600..=0x28ff => "ada",
            0x2b00..=0x2fff => "blackwell",
            _ => return None,
        },
        Rdna::None => return None,
    };
    Some(name.into())
}

fn topology(info: &str) -> (u16, u16) {
    let mut cores = BTreeSet::new();
    let mut threads = 0u16;
    for processor in info.split("\n\n") {
        let field = |name: &str| {
            processor
                .lines()
                .filter_map(|s| s.split_once(':'))
                .find_map(|(k, v)| (k.trim() == name).then_some(v.trim()))
        };
        if field("processor").is_some() {
            threads = threads.saturating_add(1);
            if let Some(id) = field("core id") {
                cores.insert((field("physical id"), id));
            }
        }
    }
    (cores.len() as u16, threads)
}

fn ram() -> u32 {
    let info = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let kib = info
        .lines()
        .find_map(|line| {
            line.strip_prefix("MemTotal:")?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
        })
        .unwrap_or_default();
    (kib.div_ceil(4 << 20) * 4) as u32
}

pub(super) fn initial(session: &Session) -> Environment {
    let plan = &session.plan;
    let settings = &plan.settings;
    let mut env = system(settings, &plan.driver);
    env.memory_limit_mib = plan.scope.then_some(plan.memory_max_mib);
    env.mods = Some(mods(settings).len().min(u16::MAX as usize) as u16);
    env.nouveau = nouveau(settings, &plan.driver);
    env.test_settings = test_settings(session);
    env
}

fn test_settings(session: &Session) -> Vec<String> {
    let settings = &session.plan.settings;
    let host = switch_host(settings, &session.plan.driver);
    let mut changed: Vec<String> = switch::all()
        .into_iter()
        .filter_map(|switch| {
            let on = *settings.dev.gpu.get(switch.name())?;
            (on != switch.starts().on(host)).then(|| format!("{}={on}", switch.key()))
        })
        .collect();
    if !matches!(session.resolved.origins.of("dev.compute_lanes"), Source::Default) {
        changed.push(format!("dev.compute_lanes={}", settings.dev.compute_lanes));
    }
    changed
}

fn nouveau(settings: &crate::settings::Settings, driver: &Driver) -> Option<String> {
    let gpus = crate::run::driver::gpus();
    let module = match nouveau::of(driver.selected_gpu(settings, &gpus)?) {
        nouveau::Module::Patched => "current",
        nouveau::Module::Older => "older",
        nouveau::Module::Standard => "standard",
        _ => return None,
    };
    Some(module.into())
}

pub(super) fn mods(settings: &crate::settings::Settings) -> Vec<DiscoveredMod> {
    let Some(path) = &settings.title.mods else {
        return Vec::new();
    };
    let plan = pengvin_runtime::mods::discover_packages(path);
    plan.load_order
        .iter()
        .map(|&index| plan.all[index].clone())
        .collect()
}

pub(super) fn shared(found: &DiscoveredMod) -> Mod {
    let name = mod_name(found.name());
    Mod {
        name: if name.is_empty() {
            "mod".to_owned()
        } else {
            name
        },
        version: mod_name(&found.version),
    }
}

#[cfg(feature = "launcher")]
pub fn manual(
    settings: &crate::settings::Settings,
    driver: &Driver,
    adapter: Option<&Adapter>,
) -> Environment {
    let mut env = system(settings, driver);
    if let Some(adapter) = adapter {
        env.gpu = provenance::adapter(&adapter.name);
        env.vendor = Some(adapter.vendor);
        env.device = Some(adapter.device);
        env.gpu_arch = architecture(adapter.vendor, adapter.device);
        env.integrated = Some(adapter.integrated);
        env.vram_mib = u32::try_from(adapter.local_vram_mib).ok();
    }
    if let Some(pengvin_game::resolution::Output::Size(w, h)) = settings.display.output {
        env.output = Some([w, h]);
    }
    env.upscaler = label(settings.display.upscaler);
    env
}

fn system(settings: &crate::settings::Settings, driver: &Driver) -> Environment {
    let display = &settings.display;
    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let (cores, threads) = topology(&cpuinfo);
    let kernel = std::fs::read_to_string("/proc/sys/kernel/osrelease")
        .ok()
        .map(|s| {
            s.chars()
                .take_while(|c| c.is_ascii_digit() || *c == '.')
                .take(24)
                .collect()
        });
    let revision = crate::revision::COMMIT;
    let revision = if revision.len() == 40 && revision.bytes().all(|b| b.is_ascii_hexdigit()) {
        revision
    } else {
        "unknown"
    };
    #[cfg(feature = "launcher")]
    let channel = crate::install::installed()
        .filter(|i| revision.starts_with(&i.commit))
        .and_then(|i| label(i.channel));
    #[cfg(not(feature = "launcher"))]
    let channel: Option<String> = None;
    let build = if cfg!(feature = "profiling") {
        "profiling"
    } else if cfg!(feature = "diagnostics") {
        "diagnostics"
    } else if cfg!(debug_assertions) {
        "debug"
    } else {
        "optimized"
    };
    Environment {
        revision: revision.into(),
        version: env!("CARGO_PKG_VERSION").into(),
        channel: channel.unwrap_or_else(|| "source".into()),
        build: build.into(),
        dirty: crate::revision::DIRTY,
        cpu: provenance::processor(&cpuinfo),
        architecture: std::env::consts::ARCH.into(),
        cores,
        threads,
        ram_gib: ram(),
        kernel,
        driver: Some(driver.label(settings).into()),
        window_system: label(display.window_system),
        vsync: display.vsync,
        hdr: Some(display.hdr),
        frame_generation: label(display.frame_generation),
        ray_tracing: label(display.ray_tracing),
        preset: label(settings.graphics.preset),
        ..Default::default()
    }
}

pub(super) fn observe(env: &mut Environment, message: &Message, cards: &[Gpu]) {
    match message {
        Message::Diagnostic(Runtime::Device {
            vendor,
            device,
            model,
            driver,
            integrated,
            vram_mib,
            wayland,
        }) => {
            let report = provenance::DeviceReport {
                vendor: *vendor,
                device: *device,
                name: format!("{vendor:04x}:{device:04x}"),
            };
            env.gpu = provenance::adapter(model).or_else(|| provenance::reported_gpu(&report));
            env.vendor = Some(*vendor);
            env.device = Some(*device);
            env.gpu_arch = architecture(*vendor, *device);
            env.integrated = Some(*integrated);
            env.vram_mib = u32::try_from(*vram_mib).ok();
            env.driver = Some(driver.clone());
            if let Some(card) = cards
                .iter()
                .find(|c| c.vendor == *vendor && c.device_id() == Some(*device))
                && let Some(bus) = Bus::of(std::slice::from_ref(card))
            {
                env.rebar = bus.rebar();
                env.pcie_lanes = bus.lanes;
            }
            if let Some(wayland) = wayland {
                env.window_system = Some(if *wayland { "wayland" } else { "x11" }.into());
            }
        }
        Message::Diagnostic(Runtime::Display {
            output,
            render,
            upscaler,
            generated,
        }) => {
            env.output = Some(*output);
            env.render = Some(*render);
            env.upscaler = (upscaler.len() <= 64
                && upscaler
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b".-_ :".contains(&b)))
            .then(|| upscaler.clone());
            if !generated {
                env.frame_generation = Some("off".into());
            }
        }
        Message::Diagnostic(Runtime::ShaderCache(warm)) => env.shader_cache = Some(*warm),
        Message::Diagnostic(Runtime::RamInL2(kept)) => env.ram_in_l2 = Some(*kept),
        _ => (),
    }
}

fn comparable(perf: &Performance) -> bool {
    let play = &perf.gameplay;
    play.secs >= 300
        && !perf
            .incidents
            .iter()
            .any(|i| i.kind == pengvin_core::diagnostics::perf::IncidentKind::End)
        && !play.settings_changed
        && perf.settings.is_some()
        && perf.changes.is_empty()
        && perf.changes_dropped == 0
        && perf.losses.frames == 0
        && perf.losses.gaps == 0
}

fn balanced(old: &Performance, new: &Performance) -> bool {
    let a = &old.gameplay;
    let b = &new.gameplay;
    if a.secs.abs_diff(b.secs) > a.secs.min(b.secs) / 2 {
        return false;
    }
    let similar_rate = |x: u32, y: u32| {
        let x = f64::from(x) * 60.0 / f64::from(a.secs);
        let y = f64::from(y) * 60.0 / f64::from(b.secs);
        (x - y).abs() <= (0.25 * x.min(y)).max(1.0)
    };
    similar_rate(a.compiles, b.compiles) && similar_rate(a.links, b.links)
}

fn same_budget(a: Option<u64>, b: Option<u64>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => a.abs_diff(b) <= (a.min(b) / 20).min(1024),
        _ => false,
    }
}

pub(super) fn previous(env: &Environment, current: &Performance) -> Option<Baseline> {
    if !comparable(current)
        || env.dirty != Some(false)
        || env.revision == "unknown"
        || env.device.is_none()
        || env.output.is_none()
        || env.mods != Some(0)
        || env.shader_cache == Some(false)
    {
        return None;
    }
    let db = storage::open().ok()?;
    let prefs = storage::prefs(&db).ok()?;
    if !prefs.allows("performance") {
        return None;
    }
    let mut stmt=db.prepare("SELECT body FROM reports WHERE kind='performance' AND target=?1 AND status NOT IN ('deleting','recording','failed') ORDER BY created DESC,rowid DESC").ok()?;
    let mut rows = stmt.query([storage::CHANNEL]).ok()?;
    while let Some(row) = rows.next().ok()? {
        let bytes: Vec<u8> = row.get(0).ok()?;
        let Ok(body) = storage::decode(&bytes) else {
            continue;
        };
        let (Some(mut old), Payload::Performance(perf)) = (body.environment, body.payload) else {
            continue;
        };
        if old.revision == env.revision {
            if perf.previous.is_some() {
                return None;
            }
            continue;
        }
        if !perf.complete || !comparable(&perf.current) || perf.current.settings != current.settings
        {
            continue;
        }
        let revision = std::mem::replace(&mut old.revision, env.revision.clone());
        old.version.clone_from(&env.version);
        if !same_budget(old.memory_limit_mib, env.memory_limit_mib) {
            continue;
        }
        old.memory_limit_mib = env.memory_limit_mib;
        let play = &perf.current.gameplay;
        if &old == env && balanced(&perf.current, current) {
            return Some(Baseline {
                revision,
                gameplay_secs: play.secs,
                fps: play.frames.fps,
                low_1: play.frames.low_1,
                low_01: play.frames.low_01,
                hitches: play.hitches.count,
            });
        }
    }
    None
}
