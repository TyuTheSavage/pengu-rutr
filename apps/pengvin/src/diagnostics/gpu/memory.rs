use pengvin_core::diagnostics::gpu::{CardMemory, Memory, Pressure};

use super::{after, number};

pub(super) fn pressure(text: &str) -> Option<Pressure> {
    let permille = |kind: &str, key: &str| {
        let line = text.lines().find(|line| line.starts_with(kind))?;
        let percent: f64 = line
            .split_whitespace()
            .find_map(|word| word.strip_prefix(key))?
            .parse()
            .ok()?;
        Some((percent * 10.0).round().clamp(0.0, 1000.0) as u16)
    };
    Some(Pressure {
        some_avg10_permille: permille("some", "avg10=")?,
        some_avg60_permille: permille("some", "avg60=")?,
        full_avg10_permille: permille("full", "avg10=")?,
        full_avg60_permille: permille("full", "avg60=")?,
    })
}

pub(super) fn facts(
    card: Option<CardMemory>,
    rebar: Option<bool>,
    kernel: Option<&str>,
    title: Option<u32>,
) -> Memory {
    let mut memory = Memory {
        card,
        rebar,
        pressure: std::fs::read_to_string("/proc/pressure/memory")
            .ok()
            .as_deref()
            .and_then(pressure),
        ..Memory::default()
    };
    for line in kernel.unwrap_or_default().lines() {
        let Some(killed) = after(line, "ut of memory: Killed process ") else {
            continue;
        };
        memory.oom_kills = memory.oom_kills.saturating_add(1);
        if title.is_some() && number(killed) == title.map(u64::from) {
            memory.title_oom_killed = true;
        }
    }
    memory
}
