mod amd;
mod memory;
mod nvidia;

use std::path::Path;

use pengvin_core::gpu::NVIDIA;
use pengvin_core::diagnostics::gpu::{
    Amd, Attribution, Client, Finding, GpuFault, Memory, Nvidia, Resources, Title,
};

use crate::run::bus::Bus;
use crate::run::channel::Message;
use crate::run::driver::Gpu;
use crate::run::record::{self, KernelReport};

pub struct Evidence<'a> {
    pub said: &'a [Message],
    pub kernel_log: Option<&'a Path>,
    pub log: Option<&'a Path>,
    pub kernel: &'a KernelReport,
    pub dump: Option<&'a Path>,
    pub title_pid: Option<u32>,
    pub gpus: &'a [Gpu],
    pub bus: Option<&'a Bus>,
}

fn after<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    line.split_once(key).map(|(_, rest)| rest)
}

fn number(text: &str) -> Option<u64> {
    let text = text.trim_start();
    let (digits, radix) = match text.strip_prefix("0x") {
        Some(hex) => (hex, 16),
        None => (text, 10),
    };
    let end = digits
        .find(|digit: char| !digit.is_digit(radix))
        .unwrap_or(digits.len());
    u64::from_str_radix(&digits[..end], radix).ok()
}

fn attribution(pid: Option<u32>, title: Option<u32>) -> Attribution {
    match (pid, title) {
        (Some(pid), Some(title)) if pid == title => Attribution::Title,
        (Some(_), Some(_)) => Attribution::OtherProcess,
        _ => Attribution::Unattributed,
    }
}

fn ours(attribution: Attribution) -> bool {
    attribution != Attribution::OtherProcess
}

fn concerns_title(amd: &Amd) -> bool {
    amd.page_faults > 0
        || amd
            .ring_timeouts
            .iter()
            .any(|timeout| ours(timeout.attribution))
        || !amd.resets.is_empty()
        || amd.submissions_refused > 0
        || amd.wedged
        || amd.bus_lost
        || amd.scheduler_unresponsive
        || amd.vram_lost
        || amd.coredump.is_some_and(|dump| ours(dump.attribution))
}

fn access(resources: &Resources) -> Finding {
    let overlaps = &resources.overlaps;
    if overlaps
        .iter()
        .any(|overlap| !overlap.owner.container() && !overlap.state.released())
    {
        Finding::LiveResourceAccess
    } else if overlaps.iter().any(|overlap| overlap.state.released()) {
        Finding::FreedResourceAccess
    } else if !overlaps.is_empty() {
        Finding::LiveResourceAccess
    } else if resources.unchecked.is_empty() {
        Finding::UnownedAddressAccess
    } else {
        Finding::PageFault
    }
}

fn finding(fault: &GpuFault, refused_last: bool) -> Finding {
    let card = fault.memory.card;
    let amd = fault.amd.as_ref();
    let xid = |number: u32| {
        fault
            .nvidia
            .as_ref()
            .is_some_and(|nvidia| nvidia.xids.iter().any(|xid| xid.number == number))
    };
    if refused_last || card.is_some_and(|card| card.ram_side_full) {
        return if fault.memory.rebar == Some(false) || card.is_some_and(|card| card.card_unreached)
        {
            Finding::SubmissionRefusedRebarOff
        } else {
            Finding::SubmissionRefused
        };
    }
    if amd.is_some_and(|amd| amd.bus_lost) || xid(nvidia::FELL_OFF_BUS) {
        return Finding::FellOffBus;
    }
    if let Some(resources) = &fault.resources {
        return access(resources);
    }
    if amd.is_some_and(|amd| amd.page_faults > 0)
        || fault
            .nvidia
            .as_ref()
            .is_some_and(|nvidia| nvidia.xids.iter().any(nvidia::page_fault))
    {
        return Finding::PageFault;
    }
    if amd.is_some_and(|amd| {
        amd.ring_timeouts
            .iter()
            .any(|timeout| ours(timeout.attribution))
    }) {
        return Finding::RingTimeout;
    }
    if fault
        .nvidia
        .as_ref()
        .is_some_and(|nvidia| nvidia.xids.iter().any(|xid| xid.fatal))
    {
        return Finding::DriverError;
    }
    if amd.is_some_and(|amd| !amd.resets.is_empty() || amd.wedged || amd.vram_lost) {
        return Finding::Reset;
    }
    Finding::Unknown
}

fn assemble(
    title: Option<&Title>,
    device_lost: bool,
    amd::Scan {
        amd, refused_last, ..
    }: amd::Scan,
    nvidia: Nvidia,
    memory: Memory,
) -> GpuFault {
    let mut fault = GpuFault {
        finding: Finding::Unknown,
        device_lost,
        title_finished: title.is_some_and(|title| title.finished),
        vulkan: title.map(|title| title.vulkan.clone()),
        amd: concerns_title(&amd).then_some(amd),
        nvidia: (!nvidia.xids.is_empty()).then_some(nvidia),
        memory,
        execution: title.and_then(|title| title.execution.clone()),
        shaders: title.map(|title| title.shaders.clone()).unwrap_or_default(),
        resources: title.and_then(|title| title.resources.clone()),
    };
    let placed_read = fault.amd.as_ref().is_some_and(|amd| {
        amd.page_fault.is_some_and(|page| {
            page.attribution == Attribution::Title
                && !page.write
                && match page.client {
                    Client::ShaderData => amd.page_faults == 1 && !page.more_faults,
                    Client::TextureCache => true,
                    _ => false,
                }
        })
    });
    if let Some(vulkan) = &mut fault.vulkan
        && (!placed_read || vulkan.addresses_reported != 1)
    {
        for address in &mut vulkan.addresses {
            address.rewrite = None;
        }
    }
    fault.finding = finding(&fault, refused_last);
    fault
}

#[derive(Default)]
pub struct Collected {
    pub fault: Option<GpuFault>,
    pub title_oom_killed: bool,
    pub stood: Vec<String>,
}

pub fn collect(evidence: &Evidence<'_>) -> Collected {
    let title = evidence
        .said
        .iter()
        .rev()
        .find_map(|message| match message {
            Message::GpuFault { title } => Some(title.as_ref()),
            _ => None,
        })
        .filter(|title| **title != Title::default());
    let device_lost = evidence
        .said
        .iter()
        .any(|message| matches!(message, Message::DeviceLost { .. }));
    let kernel = evidence
        .kernel_log
        .and_then(|path| std::fs::read(path).ok());
    let kernel = kernel.as_deref().map(String::from_utf8_lossy);
    let cards = record::gpu_pci_slots(evidence.gpus);
    let mut amd = kernel
        .as_deref()
        .map(|text| amd::scan(text, evidence.title_pid, &cards))
        .unwrap_or_default();
    let dump = evidence.dump.and_then(|path| std::fs::read(path).ok());
    let dump = dump.as_deref().map(String::from_utf8_lossy);
    amd.amd.coredump = dump
        .as_deref()
        .map(|text| amd::coredump(text, evidence.title_pid));
    let mut stood = dump.as_deref().map(amd::stood).unwrap_or_default();
    stood.extend(amd.reached.take());
    let nvidia = nvidia::facts(&evidence.kernel.xids, evidence.title_pid);
    let on_nvidia = evidence.gpus.iter().any(|gpu| gpu.vendor == NVIDIA);
    if on_nvidia && (device_lost || !nvidia.xids.is_empty()) {
        stood.extend(nvidia::wrote(kernel.as_deref(), !nvidia.xids.is_empty()));
        stood.extend(evidence.log.map(nvidia::nvk_said).unwrap_or_default());
        stood.extend(nvidia::iommu(evidence.gpus));
    }
    if on_nvidia {
        stood.extend(evidence.log.map(nvidia::turned_down).unwrap_or_default());
    }
    stood.extend(evidence.log.map(nvidia::oversized).unwrap_or_default());
    let memory = memory::facts(
        title.and_then(|title| title.memory),
        evidence.bus.and_then(Bus::rebar),
        kernel.as_deref(),
        evidence.title_pid,
    );
    let report =
        title.is_some() || device_lost || concerns_title(&amd.amd) || !nvidia.xids.is_empty();
    Collected {
        title_oom_killed: memory.title_oom_killed,
        stood,
        fault: report.then(|| assemble(title, device_lost, amd, nvidia, memory)),
    }
}
