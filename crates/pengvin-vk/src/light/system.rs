use std::fs;

use super::System;

use super::{HDR, OUTPUT, Relaxed};
use crate::d3d12x::{accounts, discard_zero};
use crate::{pacing, upscaler, vk};

#[derive(Default)]
pub(super) struct Sampler {
    cpu: accounts::CpuSampler,
}

fn label(runs: upscaler::Runs) -> String {
    format!("{} {}", runs.name, runs.note)
        .trim()
        .chars()
        .take(96)
        .collect()
}

impl Sampler {
    pub(super) fn read(&mut self) -> System {
        let pager = crate::console_side::pager();
        let output = OUTPUT.load(Relaxed);
        let ((w, h), _) = discard_zero::sizes();
        use crate::settings::FrameStart;
        let mut sample = System {
            console: crate::console::current().name().to_owned(),
            affinity: format!("{:?}", crate::topology::plan().affinity),
            rss_mib: accounts::process_rss().total.map(accounts::mb),
            disk_read_bytes: fs::read_to_string("/proc/self/io").ok().and_then(|text| {
                text.lines()
                    .find_map(|line| line.strip_prefix("read_bytes:")?.trim().parse().ok())
            }),
            memory_stall_percent: fs::read_to_string("/proc/pressure/memory").ok().and_then(
                |text| {
                    text.strip_prefix("some avg10=")?
                        .split_whitespace()
                        .next()?
                        .parse()
                        .ok()
                },
            ),
            pager_mib: accounts::mb(pager.slab_bytes),
            pager_upload_bytes: pager.uploaded_bytes,
            pager_cpu_bytes: pager.placed_cpu_bytes,
            pager_budget_skips: pager.budget_skips,
            output: [(output >> 32) as u32, output as u32],
            render: [w, h],
            hdr: HDR.load(Relaxed),
            overlay: format!("{:?}", crate::frame::hud().level),
            vsync: vk::swapchain::synced_present(),
            interval_us: pacing::policy().interval() / 1000,
            frame_start: match pacing::frame_start_running() {
                FrameStart::Off => "Off",
                FrameStart::GpuTimed if vk::anti_lag::pacer_active() => "GPU-Timed",
                FrameStart::GpuWait if vk::anti_lag::pacer_active() => "GPU Wait",
                FrameStart::AntiLag => "Anti-Lag 2",
                FrameStart::Reflex => "Reflex",
                FrameStart::PresentTimed | FrameStart::GpuTimed | FrameStart::GpuWait => "Present-timed",
            }
            .to_owned(),
            upscaler: upscaler::runs().map(label),
            frame_generation: crate::frame_generation_running()
                .then(upscaler::frame_generation)
                .flatten()
                .map(label),
            ..System::default()
        };
        if let Some(cpu) = self.cpu.read() {
            sample.cpu_percent = Some(cpu.process_percent);
            sample.busiest_threads = cpu
                .threads
                .iter()
                .map(|t| (t.class.to_owned(), t.percent))
                .collect();
        }
        if let Some((heap, bytes)) = crate::console_side::texture_heap() {
            sample.texture_used_mib = Some(accounts::mb(heap.used_bytes + heap.own_bytes));
            sample.texture_empty_mib = Some(accounts::mb(heap.empty_bytes));
            sample.texture_fragmented_mib = Some(accounts::mb(
                heap.block_bytes
                    .saturating_sub(heap.used_bytes + heap.empty_bytes),
            ));
            sample.stream_buffers_mib = Some(accounts::mb(bytes));
        }
        let Some(ctx) = crate::console_side::context() else {
            return sample;
        };
        if super::allocations_enabled()
            && pengvin_core::measurement::instruments::inputs()
                .is_some_and(|i| i.metrics.iter().any(|key| key.starts_with("arena.")))
            && let Some(arena) = ctx.title_provider().ok().and_then(|p| p.arena())
        {
            let page = arena.page();
            let parts = arena.footprint();
            let stale = parts.held.iter().filter(|(_, s)| *s).count() as u64;
            for (key, n) in [
                ("arena.allocated", parts.chunks),
                ("arena.mapped", parts.held.len() as u64 - stale),
                ("arena.stale", stale),
                ("arena.free", parts.free),
                ("arena.leaving", parts.leaving),
                ("arena.pooled", parts.pooled),
            ] {
                if let Some(m) = pengvin_core::measurement::metric(key) {
                    m.record((n * page) as f64 / 1048576.);
                }
            }
        }
        sample.gpu = ctx.device_name.clone();
        sample.driver_id = Some(ctx.driver_id);
        sample.driver_version = Some(ctx.properties.driver_version);
        sample.device_budget = accounts::device_budget();
        sample.vram_budget_percent = sample.device_budget.map(|(used, budget)| 100.0 * used as f64 / budget as f64);
        if super::ALLOCATIONS.load(Relaxed) {
            sample.owners = Some(accounts::allocation_sample());
            sample.swap_bytes = fs::read_to_string("/proc/self/status").ok().and_then(|text| {
                text.lines().find_map(|line| line.strip_prefix("VmSwap:")?.split_whitespace().next()?.parse::<u64>().ok()?.checked_mul(1024))
            });
        }
        let Some(pdev) = ctx.host().pci_pdev.as_deref() else {
            return sample;
        };
        let (process, _, _, card, _) = accounts::kernel_now();
        if card.vram_total != 0 || card.gtt_total != 0 {
            sample.vram_mib = Some(accounts::mb(card.vram_used));
            sample.vram_free_mib = Some(accounts::mb(card.vram_total.saturating_sub(card.vram_used)));
            sample.gtt_mib = Some(accounts::mb(card.gtt_used));
        }
        if process.clients != 0 {
            sample.process_vram_mib = Some(accounts::mb(process.vram));
            sample.process_gtt_mib = Some(accounts::mb(process.gtt));
            sample.evicted_mib = process.evicted_vram.map(accounts::mb);
        }
        if let Some(s) = accounts::sensors(pdev) {
            sample.gpu_percent = s.busy;
            sample.gpu_mhz = s.mhz;
            sample.gpu_watts = s.microwatts.map(|uw| uw / 1_000_000);
            sample.gpu_celsius = s.celsius;
        }
        sample
    }
}
