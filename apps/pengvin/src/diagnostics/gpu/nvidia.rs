use std::path::Path;

use pengvin_core::diagnostics::crash;
use pengvin_core::diagnostics::gpu::{Attribution, KERNEL_EVENTS, Nvidia, Xid};
use pengvin_core::gpu::NVIDIA;

use crate::run::driver::Gpu;
use crate::run::record;

pub(super) const FELL_OFF_BUS: u32 = 79;
const SHADER_EXCEPTION: u32 = 13;
const MMU_FAULT: u32 = 31;
const NO_FAULT_LEFT: &str = "UNRECOGNIZED_FAULT";

const DETAIL_BYTES: usize = 200;
const DRIVER_LINES: usize = 6;
const REFUSALS: usize = 6;

pub(super) fn page_fault(xid: &Xid) -> bool {
    let said = |what: &str| xid.detail.as_deref().is_some_and(|detail| detail.contains(what));
    match xid.number {
        MMU_FAULT => !said(NO_FAULT_LEFT),
        SHADER_EXCEPTION => said("MMU Fault"),
        _ => false,
    }
}

fn without_stale_address(error: &str) -> String {
    match error.split_once(" faulted @ ").and_then(|(who, rest)| Some((who, rest.split_once(". ")?.1))) {
        Some((who, kind)) if kind.contains(NO_FAULT_LEFT) => format!("{who}. {kind}"),
        _ => error.to_owned(),
    }
}

fn detail(xid: &record::Xid) -> Option<String> {
    let mut said = match (xid.error.as_deref().map(without_stale_address), &xid.info) {
        (Some(error), Some(info)) => format!("{error}, Info {info}"),
        (Some(error), None) => error,
        (None, Some(info)) => format!("Info {info}"),
        (None, None) => return None,
    };
    said.truncate(said.floor_char_boundary(DETAIL_BYTES));
    Some(said)
}

fn driver_line(line: &str) -> Option<&str> {
    let said = match line.split_once("nouveau ") {
        Some((_, rest)) => rest.split_once(": ")?.1,
        None => line.split_once("NVRM: ")?.1,
    };
    Some(said.trim()).filter(|said| !said.is_empty())
}

pub(super) fn nvk_said(log: &Path) -> Vec<String> {
    let Ok(log) = std::fs::read(log) else {
        return Vec::new();
    };
    let log = String::from_utf8_lossy(&log);
    let after = |said: &'static str| log.lines().filter_map(move |line| Some(line.split_once(said)?.1.trim()));
    let mut told = Vec::new();
    if let Some(why) = after("NVK: the kernel refused submitted work: ").next_back() {
        told.push(format!("The kernel refused the last work sent to the card: {}", crash::reason(why)));
    }
    told.extend(
        after("NVK: lost work: ")
            .take(DRIVER_LINES)
            .map(|said| format!("NVK read the lost work back: {}", crash::reason(said))),
    );
    if log.contains("NVK: a command buffer was given back before the card ended it") {
        told.push("A command buffer was given back before the card ended it".into());
    }
    told
}

pub(super) fn iommu(gpus: &[Gpu]) -> Option<String> {
    let card = gpus.iter().find(|gpu| gpu.vendor == NVIDIA)?;
    Some(match std::fs::read_to_string(card.sysfs.join("iommu_group/type")) {
        Ok(kind) => format!("The card reads the PC's memory through an IOMMU set to {}", crash::reason(kind.trim())),
        Err(_) => "The card reads the PC's memory without an IOMMU".into(),
    })
}

pub(super) fn turned_down(log: &Path) -> Vec<String> {
    let Ok(log) = std::fs::read(log) else {
        return Vec::new();
    };
    String::from_utf8_lossy(&log)
        .lines()
        .filter_map(|line| {
            let (what, said) = match line.split_once("first refusal at ") {
                Some((_, said)) => ("refused at", said),
                None => ("ran out of", line.split_once("NVK: ran out of ")?.1),
            };
            Some(format!("The graphics driver {what} {}", crash::reason(said)))
        })
        .take(REFUSALS)
        .collect()
}

pub(super) fn oversized(log: &Path) -> Vec<String> {
    let Ok(log) = std::fs::read(log) else {
        return Vec::new();
    };
    String::from_utf8_lossy(&log)
        .lines()
        .filter_map(|line| match line.split_once("the title asked for ") {
            Some((_, said)) if said.contains(" workgroups of program ") => {
                Some(format!("The title asked for {}", crash::reason(said)))
            }
            _ => {
                let said = line.split_once("NVK: skipped a dispatch of ")?.1;
                Some(format!("The graphics driver skipped a dispatch of {}", crash::reason(said)))
            }
        })
        .take(REFUSALS)
        .collect()
}

pub(super) fn wrote(kernel: Option<&str>, numbered: bool) -> Option<String> {
    let Some(kernel) = kernel else {
        return (!numbered).then(|| "The kernel log couldn't be read, so the reason the card stopped is missing".into());
    };
    let mut said: Vec<&str> = Vec::new();
    for line in kernel.lines().rev().filter_map(driver_line) {
        if said.len() == DRIVER_LINES {
            break;
        }
        if !said.contains(&line) {
            said.push(line);
        }
    }
    if said.is_empty() {
        return (!numbered).then(|| "The kernel log was read, and the graphics driver wrote nothing in it".into());
    }
    said.reverse();
    let said: Vec<String> = said.into_iter().map(crash::reason).collect();
    let number = if numbered { "" } else { "The kernel log gives no error number. " };
    Some(format!("{number}The graphics driver wrote: {}", said.join("; ")))
}

pub(super) fn facts(xids: &[record::Xid], title: Option<u32>) -> Nvidia {
    let fact = |xid: &record::Xid| Xid {
        number: xid.number,
        attribution: match (xid.pid, title) {
            (Some(pid), Some(title)) if pid == title => Attribution::Title,
            _ => Attribution::Unattributed,
        },
        gpu_wide: xid.gpu_wide(),
        fatal: xid.is_fatal(),
        channel: xid
            .channel
            .as_deref()
            .and_then(|channel| u32::from_str_radix(channel.trim_start_matches("0x"), 16).ok()),
        detail: detail(xid),
    };
    Nvidia {
        xids: xids.iter().take(KERNEL_EVENTS).map(fact).collect(),
    }
}
