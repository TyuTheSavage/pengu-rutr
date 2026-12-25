use std::fs;

use pengvin_core::diagnostics::perf::Memory;
use pengvin_core::diagnostics::perf::shared::{GAUGES, Gauge};

const MIB: u64 = 1 << 20;

#[derive(Default)]
pub struct Sampler {
    pid: Option<u32>,
    faults: Option<u64>,
    cpu: Option<(u64, u64)>,
    ticks: u64,
}

fn field<'a>(text: &'a str, name: &str) -> Option<&'a str> {
    text.lines()
        .find_map(|line| line.strip_prefix(name)?.split_whitespace().next())
}

fn kib(text: &str, name: &str) -> Option<u32> {
    Some((field(text, name)?.parse::<u64>().ok()? / 1024).min(u64::from(u32::MAX)) as u32)
}

fn stall(path: &str) -> Option<f32> {
    let text = fs::read_to_string(path).ok()?;
    text.strip_prefix("some avg10=")?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

fn mib(bytes: u64) -> u32 {
    (bytes / MIB).min(u64::from(u32::MAX)) as u32
}

impl Sampler {
    pub fn watch(&mut self, pid: u32) {
        *self = Self {
            pid: Some(pid),
            ticks: unsafe { libc::sysconf(libc::_SC_CLK_TCK) }.max(1) as u64,
            ..Self::default()
        };
    }

    pub fn read(&mut self, at: u32, now_ns: u64, gauges: Option<[u64; GAUGES]>) -> Memory {
        let mut memory = Memory {
            at,
            stall_percent: stall("/proc/pressure/memory"),
            io_stall_percent: stall("/proc/pressure/io"),
            available_mib: fs::read_to_string("/proc/meminfo")
                .ok()
                .and_then(|text| kib(&text, "MemAvailable:")),
            ..Memory::default()
        };
        if let Some(pid) = self.pid {
            if let Ok(status) = fs::read_to_string(format!("/proc/{pid}/status")) {
                memory.rss_mib = kib(&status, "VmRSS:");
                memory.swap_mib = kib(&status, "VmSwap:");
            }
            if let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat"))
                && let Some((_, rest)) = stat.rsplit_once(") ")
            {
                let mut fields = rest.split_whitespace();
                let faults = fields.nth(9).and_then(|value| value.parse::<u64>().ok());
                let user = fields.nth(1).and_then(|value| value.parse::<u64>().ok());
                let system = fields.next().and_then(|value| value.parse::<u64>().ok());
                if let Some(faults) = faults {
                    memory.major_faults = self.faults.replace(faults).map(|before| {
                        faults.saturating_sub(before).min(u64::from(u32::MAX)) as u32
                    });
                }
                if let (Some(user), Some(system)) = (user, system) {
                    let spent = user + system;
                    if let Some((before, then_ns)) = self.cpu.replace((spent, now_ns))
                        && now_ns > then_ns
                    {
                        let seconds = (now_ns - then_ns) as f64 * 1e-9;
                        let used = spent.saturating_sub(before) as f64 / self.ticks as f64;
                        memory.cpu_percent = Some((used / seconds * 1000.0).round() as f32 / 10.0);
                    }
                }
            }
        }
        if let Some(gauges) = gauges {
            let gauge = |which: Gauge| gauges[which as usize];
            if gauge(Gauge::VramTotal) != 0 {
                memory.vram_mib = Some(mib(gauge(Gauge::VramUsed)));
                memory.vram_total_mib = Some(mib(gauge(Gauge::VramTotal)));
                memory.evicted_mib = Some(mib(gauge(Gauge::Evicted)));
            }
            if gauge(Gauge::GttTotal) != 0 {
                memory.gtt_mib = Some(mib(gauge(Gauge::GttUsed)));
                memory.gtt_total_mib = Some(mib(gauge(Gauge::GttTotal)));
            }
            memory.pager_mib = Some(mib(gauge(Gauge::PagerBytes)));
            memory.pager_skips = Some(gauge(Gauge::PagerSkips).min(u64::from(u32::MAX)) as u32);
        }
        memory
    }
}
