mod stood;

use std::collections::HashSet;

use pengvin_core::diagnostics::gpu::{
    Amd, Attribution, Client, Coredump, Hub, KERNEL_EVENTS, PageFault, Reset, ResetScope, Ring,
    RingTimeout,
};

use pengvin_linux::mem::SPACE;

use super::{after, attribution, number};
use crate::run::record;

pub(super) use stood::stood;

struct Fault {
    hub: Hub,
    attribution: Attribution,
    page: Option<u64>,
    decoded: Option<PageFault>,
}

enum Subject {
    None,
    Fault,
    Timeout,
}

fn ring(name: &str) -> Ring {
    let name = name.trim();
    let starts = |prefixes: &[&str]| prefixes.iter().any(|prefix| name.starts_with(prefix));
    if starts(&["gfx"]) {
        Ring::Graphics
    } else if starts(&["comp"]) {
        Ring::Compute
    } else if starts(&["sdma"]) {
        Ring::Dma
    } else if starts(&["vcn", "uvd", "vce", "jpeg"]) {
        Ring::Video
    } else if starts(&["mes", "kiq"]) {
        Ring::Scheduler
    } else {
        Ring::Other
    }
}

fn client(name: &str) -> Client {
    match name.trim() {
        "CB/DB" | "CB" | "DB" => Client::ColorDepth,
        "GE1" | "GE2" | "IA" | "WD" => Client::Geometry,
        "CPF" => Client::CommandFetch,
        "CPC" => Client::CommandCompute,
        "CPG" => Client::CommandGraphics,
        "RLC" => Client::PowerController,
        "TCP" => Client::TextureCache,
        "SQC (inst)" => Client::ShaderInstructions,
        "SQC (data)" => Client::ShaderData,
        "SQG" => Client::ShaderQueue,
        "PA" => Client::PrimitiveAssembly,
        "VMC" => Client::MemoryController,
        name if name.starts_with("SDMA") => Client::Dma,
        name if ["VCN", "JPEG", "UVD", "VCE"]
            .iter()
            .any(|prefix| name.starts_with(prefix)) =>
        {
            Client::Video
        }
        _ => Client::Unknown,
    }
}

fn process(line: &str) -> Option<u32> {
    let pid = number(after(after(line, "rocess ")?, " pid ")?)?;
    u32::try_from(pid).ok()
}

fn settle(
    amd: &mut Amd,
    pages: &mut HashSet<u64>,
    reached: &mut Option<(u64, bool)>,
    fault: Option<Fault>,
) {
    let Some(fault) = fault else {
        return;
    };
    if fault.attribution == Attribution::OtherProcess {
        amd.page_faults_elsewhere = amd.page_faults_elsewhere.saturating_add(1);
        return;
    }
    amd.page_faults = amd.page_faults.saturating_add(1);
    if let Some(page) = fault.page {
        pages.insert(page);
        if fault.attribution == Attribution::Title {
            reached.get_or_insert((page, fault.decoded.is_some_and(|decoded| decoded.write)));
        }
    }
    if amd.page_fault.is_none()
        && let Some(decoded) = fault.decoded
    {
        amd.page_fault = Some(PageFault {
            attribution: fault.attribution,
            ..decoded
        });
    }
}

fn ring_reset(amd: &mut Amd, ring: Ring, succeeded: Option<bool>) {
    let open = |reset: &&mut Reset| {
        reset.scope == ResetScope::Ring && reset.ring == Some(ring) && reset.succeeded.is_none()
    };
    if succeeded.is_some()
        && let Some(reset) = amd.resets.iter_mut().rev().find(open)
    {
        reset.succeeded = succeeded;
    } else if amd.resets.len() < KERNEL_EVENTS {
        amd.resets.push(Reset {
            scope: ResetScope::Ring,
            ring: Some(ring),
            succeeded,
        });
    }
}

fn gpu_reset(amd: &mut Amd, succeeded: Option<bool>) {
    if succeeded.is_some()
        && let Some(reset) = amd
            .resets
            .iter_mut()
            .rev()
            .find(|reset| reset.scope == ResetScope::Gpu)
    {
        reset.succeeded = reset.succeeded.or(succeeded);
    } else if amd.resets.len() < KERNEL_EVENTS {
        amd.resets.push(Reset {
            scope: ResetScope::Gpu,
            ring: None,
            succeeded,
        });
    }
}

#[derive(Default)]
pub(super) struct Scan {
    pub amd: Amd,
    pub refused_last: bool,
    pub reached: Option<String>,
}

const NULL_PAGES: u64 = 1 << 16;
const DRIVER: u64 = 1 << 47;

fn place(page: u64) -> &'static str {
    if page < NULL_PAGES {
        "a null pointer"
    } else if SPACE.contains(&(page as usize)) {
        "the title's memory"
    } else if page >= DRIVER {
        "the driver's half"
    } else {
        "outside the title's memory"
    }
}

pub(super) fn scan(text: &str, title: Option<u32>, cards: &[String]) -> Scan {
    let mut amd = Amd::default();
    let mut refused_last = false;
    let mut pages = HashSet::new();
    let mut reached = None;
    let mut fault: Option<Fault> = None;
    let mut subject = Subject::None;
    for line in text.lines() {
        if !line.contains("amdgpu") || !record::amdgpu_line_applies(line, cards) {
            continue;
        }
        if let Some(decoded) = fault.as_mut().and_then(|fault| fault.decoded.as_mut())
            && detail(line, decoded)
        {
            continue;
        }
        if let Some((head, _)) = line.split_once("page fault (src_id") {
            settle(&mut amd, &mut pages, &mut reached, fault.take());
            let hub = if head.contains("gfxhub") {
                Hub::Graphics
            } else if head.contains("mmhub") {
                Hub::Multimedia
            } else {
                Hub::Other
            };
            fault = Some(Fault {
                hub,
                attribution: attribution(process(line), title),
                page: None,
                decoded: None,
            });
            subject = Subject::Fault;
        } else if let Some(pid) = process(line) {
            match subject {
                Subject::Fault => {
                    if let Some(fault) = &mut fault {
                        fault.attribution = attribution(Some(pid), title);
                    }
                }
                Subject::Timeout => {
                    if let Some(timeout) = amd.ring_timeouts.last_mut() {
                        timeout.attribution = attribution(Some(pid), title);
                    }
                }
                Subject::None => {}
            }
        } else if let Some(rest) = after(line, "in page starting at address ") {
            if let Some(fault) = &mut fault {
                fault.page = number(rest);
            }
        } else if line.contains("PROTECTION_FAULT_STATUS:") {
            if let Some(fault) = &mut fault {
                fault.decoded = Some(PageFault {
                    hub: fault.hub,
                    ..PageFault::default()
                });
            }
        } else if let Some((name, tail)) =
            after(line, "ring ").and_then(|rest| rest.split_once(" timeout"))
            && !name.contains(' ')
        {
            let soft_recovered = tail.contains("soft recovered");
            refused_last &= soft_recovered;
            let pending = after(tail, "emitted seq=")
                .and_then(number)
                .zip(after(tail, "signaled seq=").and_then(number))
                .map(|(emitted, signaled)| {
                    emitted.saturating_sub(signaled).min(u64::from(u32::MAX)) as u32
                });
            if amd.ring_timeouts.len() < KERNEL_EVENTS {
                amd.ring_timeouts.push(RingTimeout {
                    ring: ring(name),
                    attribution: Attribution::Unattributed,
                    pending,
                    soft_recovered,
                });
                subject = if soft_recovered {
                    Subject::None
                } else {
                    Subject::Timeout
                };
            } else {
                subject = Subject::None;
            }
        } else if let Some(name) =
            after(line, "Starting ").and_then(|rest| rest.trim_end().strip_suffix(" ring reset"))
        {
            ring_reset(&mut amd, ring(name), None);
        } else if let Some((name, result)) =
            after(line, ": Ring ").and_then(|rest| rest.split_once(" reset "))
        {
            let succeeded = if result.starts_with("succe") {
                Some(true)
            } else if result.starts_with("fail") {
                Some(false)
            } else {
                None
            };
            if succeeded.is_some() {
                ring_reset(&mut amd, ring(name), succeeded);
            }
        } else if line.contains("GPU reset begin") {
            refused_last = false;
            gpu_reset(&mut amd, None);
        } else if line.contains("GPU reset(") && line.contains("succeeded") {
            gpu_reset(&mut amd, Some(true));
        } else if let Some(code) = after(line, "GPU reset end with ret = ") {
            gpu_reset(&mut amd, Some(code.trim() == "0"));
        } else if line.contains("GPU Recovery Failed") || line.contains("GPU recovery failed") {
            gpu_reset(&mut amd, Some(false));
        } else if line.contains("device wedged") {
            amd.wedged = true;
        } else if line.contains("device lost from bus") {
            amd.bus_lost = true;
        } else if line.contains("MES") && line.contains("failed to respond") {
            amd.scheduler_unresponsive = true;
        } else if line.contains("VRAM is lost") {
            amd.vram_lost = true;
        } else if line.contains("Not enough memory for command submission") {
            amd.submissions_refused = amd.submissions_refused.saturating_add(1);
            refused_last = true;
        }
    }
    settle(&mut amd, &mut pages, &mut reached, fault);
    amd.pages = pages.len().min(u32::MAX as usize) as u32;
    let reached = reached.map(|(page, write)| {
        let verb = if write { "writing" } else { "reading" };
        format!("GPU fault {verb} {page:#x}: {}", place(page))
    });
    Scan {
        amd,
        refused_last,
        reached,
    }
}

fn detail(line: &str, decoded: &mut PageFault) -> bool {
    let value = |key: &str| after(line, key).and_then(number);
    if let Some(name) = after(line, "client ID: ") {
        decoded.client = client(name.rsplit_once(" (0x").map_or(name, |(name, _)| name));
    } else if let Some(more) = value("MORE_FAULTS: ") {
        decoded.more_faults = more != 0;
    } else if let Some(walker) = value("WALKER_ERROR: ") {
        decoded.walker_error = walker.min(u64::from(u8::MAX)) as u8;
    } else if let Some(permission) = value("PERMISSION_FAULTS: ") {
        decoded.permission_faults = permission.min(u64::from(u8::MAX)) as u8;
    } else if let Some(mapping) = value("MAPPING_ERROR: ") {
        decoded.mapping_error = mapping != 0;
    } else if let Some(write) = value("RW: ") {
        decoded.write = write != 0;
    } else {
        return false;
    }
    true
}

pub(super) fn coredump(text: &str, title: Option<u32>) -> Coredump {
    let mut dump = Coredump::default();
    let mut vmid = None;
    let mut fault_hub = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("vmid:") {
            vmid = number(rest);
        } else if let Some(rest) = line.strip_prefix("process_name:") {
            let pid = after(rest, "TGID: ")
                .or_else(|| after(rest, "PID: "))
                .and_then(number);
            dump.attribution = attribution(pid.and_then(|pid| u32::try_from(pid).ok()), title);
        } else if let Some(name) = after(line, "Ring Name: ") {
            dump.ring = Some(ring(name));
        } else if let Some(hub) = line.strip_suffix(" Page fault observed") {
            fault_hub = Some(hub);
        } else if let Some(status) = line
            .strip_prefix("Protection fault status register: ")
            .and_then(number)
            && let Some(hub) = fault_hub.take()
        {
            let fault_vmid = (status >> 20) & 0xf;
            let mismatch = hub == "[gfxhub]"
                && matches!(dump.ring, Some(Ring::Graphics | Ring::Compute))
                && fault_vmid != 0
                && vmid.is_some_and(|job| job != 0 && job != fault_vmid);
            dump.page_fault = status != 0 && !mismatch;
        } else if line.contains("VRAM is lost") {
            dump.vram_lost = true;
        }
    }
    dump
}
