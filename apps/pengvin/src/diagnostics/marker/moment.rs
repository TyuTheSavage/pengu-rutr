use std::time::Duration;

use base64::prelude::{BASE64_STANDARD, Engine};
use pengvin_hle::modules::audio::{sink, speakers};
use rico::keyboard_events::controls;
use serde::Serialize;

use super::Mark;
use crate::pengvin_menu::{self, config, gpu_caps};

const SKY_MOST: Duration = Duration::from_secs(1);

#[derive(Serialize)]
pub(super) struct Moment<'a> {
    mark: &'a Mark,
    version: &'static str,
    build: &'static str,
    graphics: Option<Graphics>,
    skip_bink: Option<pengvin_hle::settings::SkipBink>,
    controls: Controls,
    audio: Audio,
    mods: usize,
}

#[derive(Serialize)]
pub(super) struct Sky {
    air: Vec<u32>,
    light: Vec<u32>,
    view_tables: Vec<Table>,
    main_tables: Vec<Table>,
}

#[derive(Serialize)]
struct Table {
    size: [u32; 2],
    format: u32,
    texels: String,
}

#[derive(Serialize)]
struct Audio {
    output: Option<Output>,
    speakers: Option<Speakers>,
    sinks: Vec<Sink>,
}

#[derive(Serialize)]
struct Output {
    channels: u16,
}

#[derive(Serialize)]
struct Speakers {
    channels: u16,
    mask: u32,
}

#[derive(Serialize)]
struct Graphics {
    output: [u32; 2],
    upscaler: &'static str,
    quality: &'static str,
    frame_generation: bool,
    settings: String,
}

#[derive(Serialize)]
struct Controls {
    recording: bool,
    #[serde(flatten)]
    now: controls::Snapshot,
}

#[derive(Serialize)]
struct Sink {
    source: &'static str,
    backend: String,
    sample_rate: u32,
    channels: u16,
    format: String,
    period_frames: u32,
    buffer_frames: u32,
    running: bool,
    volume: f32,
    muted: bool,
    queued_frames: u32,
    frames_written: u64,
    frames_played: u64,
    underruns: u64,
}

#[derive(Serialize)]
pub(super) struct Mod {
    id: String,
    name: String,
    version: Option<String>,
}

pub(super) fn read<'a>(mark: &'a Mark, mods: &[Mod]) -> Moment<'a> {
    Moment {
        mark,
        version: env!("CARGO_PKG_VERSION"),
        build: crate::revision::SHORT,
        graphics: graphics(),
        skip_bink: pengvin_hle::settings::try_settings().map(|s| s.skip_bink),
        controls: Controls {
            recording: controls::recording(),
            now: controls::snapshot(),
        },
        audio: Audio {
            output: speakers::output().map(|output| Output {
                channels: output.channels,
            }),
            speakers: speakers::decided().map(|layout| Speakers {
                channels: layout.channels,
                mask: layout.mask,
            }),
            sinks: sink::live().into_iter().map(audio).collect(),
        },
        mods: mods.len(),
    }
}

pub(super) fn mods() -> Vec<Mod> {
    pengvin_runtime::mods::loaded_mods()
        .into_iter()
        .map(|loaded| Mod {
            id: loaded.id,
            name: loaded.name,
            version: loaded.version,
        })
        .collect()
}

pub(super) fn sky() -> Option<Sky> {
    let read = pengvin_gpu::d3d12x::sky::read(SKY_MOST)?;
    let tables = |tables: Vec<_>| tables.into_iter().filter_map(table).collect();
    Some(Sky {
        air: read.air,
        light: read.light,
        view_tables: tables(read.view_tables),
        main_tables: tables(read.main_tables),
    })
}

fn table(read: pengvin_gpu::d3d12x::sky::Table) -> Option<Table> {
    let packed = zstd::bulk::compress(&read.texels, 3).ok()?;
    Some(Table {
        size: read.size,
        format: read.format,
        texels: BASE64_STANDARD.encode(packed),
    })
}

fn graphics() -> Option<Graphics> {
    let boot = pengvin_menu::boot_state()?;
    Some(Graphics {
        output: [boot.rx, boot.ry],
        upscaler: gpu_caps::name(gpu_caps::upscaler(boot.upscaler)),
        quality: config::upscaler_quality_name(config::upscaler_quality()),
        frame_generation: config::frame_generation(),
        settings: config::summary(),
    })
}

fn audio(live: sink::LiveSink) -> Sink {
    Sink {
        source: live.source,
        backend: format!("{:?}", live.stats.backend),
        sample_rate: live.spec.sample_rate,
        channels: live.spec.channels,
        format: format!("{:?}", live.spec.format),
        period_frames: live.spec.period_frames,
        buffer_frames: live.spec.buffer_frames,
        running: live.running,
        volume: live.volume,
        muted: live.muted,
        queued_frames: live.stats.padding_frames,
        frames_written: live.stats.frames_written,
        frames_played: live.stats.frames_played,
        underruns: live.stats.underruns,
    }
}
