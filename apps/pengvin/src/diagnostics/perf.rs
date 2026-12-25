mod aggregate;
mod incidents;
mod system;
mod trend;

use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};

use pengvin_core::diagnostics::perf::shared::{self, Gauge, Record, Shared};
use pengvin_core::diagnostics::perf::{Incident, Performance, Progress, Stall, Subsystem};

use aggregate::Aggregate;
use pengvin_core::diagnostics::perf::Phase;

const SECOND: u64 = 1_000_000_000;
const MILLISECOND: u64 = 1_000_000;
const STALL_NS: u64 = 5 * SECOND;
const HANG_NS: u64 = 30 * SECOND;
const SAMPLE_NS: u64 = SECOND;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hang {
    pub gpu: bool,
    pub ms: u32,
}

pub fn attach(fd: RawFd) -> io::Result<()> {
    let fd = unsafe { OwnedFd::from_raw_fd(fd) };
    pengvin_core::diagnostics::perf::title::attach(fd)
}

pub struct Collector {
    shared: Shared,
    origin_ns: u64,
    next: u64,
    records: Vec<Record>,
    aggregate: Aggregate,
    sampler: system::Sampler,
    sampled_ns: u64,
    settings: u64,
    marks: u64,
    progress: [(u64, u64); Subsystem::ALL.len()],
    stall: Option<Stall>,
    frame_ns: u64,
    checked_ns: u64,
    focused_idle_ns: u64,
    hung: bool,
}

impl Collector {
    pub fn create() -> io::Result<Self> {
        let shared = Shared::create()?;
        let origin_ns = shared::now_ns();
        Ok(Self {
            shared,
            origin_ns,
            next: 0,
            records: Vec::new(),
            aggregate: Aggregate::new(origin_ns),
            sampler: system::Sampler::default(),
            sampled_ns: origin_ns,
            settings: 0,
            marks: 0,
            progress: [(0, origin_ns); Subsystem::ALL.len()],
            stall: None,
            frame_ns: origin_ns,
            checked_ns: origin_ns,
            focused_idle_ns: 0,
            hung: false,
        })
    }

    pub fn fd(&self) -> RawFd {
        self.shared.fd().as_raw_fd()
    }

    pub fn watch(&mut self, pid: u32) {
        self.sampler.watch(pid);
    }

    pub fn first_frame_ms(&self) -> Option<u32> {
        self.aggregate.first_frame_ms()
    }

    pub fn first_gameplay_ms(&self) -> Option<u32> {
        self.aggregate.first_gameplay_ms()
    }

    pub fn refresh_hz(&self) -> Option<u32> {
        let mhz = self.shared.gauge(Gauge::RefreshMhz);
        (mhz != 0).then(|| ((mhz + 500) / 1000) as u32)
    }

    pub fn marks(&self) -> u32 {
        self.aggregate.marks()
    }

    pub fn marked(&self) -> Option<Incident> {
        self.aggregate.marked()
    }

    pub fn stall(&self) -> Option<&Stall> {
        self.stall.as_ref()
    }

    pub fn summary(&self) -> Performance {
        let mut performance = self.aggregate.summary();
        if let Some(stall) = &self.stall {
            performance.stalls.push(stall.clone());
        }
        performance
    }

    pub fn finish(mut self, abnormal: bool) -> Performance {
        if let Some(stall) = self.stall.take() {
            self.aggregate.stalled(stall);
        }
        self.aggregate.finish(self.checked_ns, abnormal);
        self.aggregate.summary()
    }

    pub fn poll(&mut self) -> Option<Hang> {
        let now_ns = self.collect();
        self.aggregate.tick(now_ns);
        self.watch_stall(now_ns)
    }

    pub fn drain(&mut self) {
        let now_ns = self.collect();
        self.aggregate.tick(now_ns);
        self.resumed();
        self.checked_ns = now_ns;
    }

    fn collect(&mut self) -> u64 {
        let (marks, marked_ns) = self.shared.marks();
        self.records.clear();
        let lost = self.shared.drain(&mut self.next, &mut self.records);
        let now_ns = shared::now_ns();
        if let Some((generation, settings)) = self.shared.settings()
            && generation != self.settings
        {
            self.settings = generation;
            self.aggregate.publish(settings);
        }
        if lost != 0 {
            self.aggregate.lost(lost);
        }
        if let Some(gauges) = self.shared.gauges() {
            self.aggregate.gauges(
                gauges[Gauge::Draws as usize],
                gauges[Gauge::Frames as usize],
            );
        }
        for index in 0..self.records.len() {
            self.aggregate.frame(self.records[index]);
        }
        if marks != self.marks {
            self.marks = marks;
            self.aggregate.mark(marked_ns.clamp(self.origin_ns, now_ns));
        }
        for subsystem in Subsystem::ALL {
            let (count, _) = self.shared.progress(subsystem);
            let slot = &mut self.progress[subsystem as usize];
            if slot.0 != count {
                *slot = (count, now_ns);
            }
        }
        let since = now_ns.saturating_sub(self.sampled_ns);
        if since >= SAMPLE_NS {
            for _ in 1..(since / SAMPLE_NS).min(60) {
                self.aggregate.missed_sample();
            }
            self.sampled_ns = now_ns;
            let at = (now_ns.saturating_sub(self.origin_ns) / SECOND) as u32;
            let memory = self.sampler.read(at, now_ns, self.shared.gauges());
            self.aggregate.sample(memory);
        }
        now_ns
    }

    fn resumed(&mut self) -> Option<(u64, u8)> {
        let (last_ns, flags) = self.aggregate.last_frame()?;
        if last_ns != self.frame_ns {
            self.frame_ns = last_ns;
            self.checked_ns = last_ns;
            self.focused_idle_ns = 0;
            self.hung = false;
            if let Some(mut stall) = self.stall.take() {
                stall.recovered = true;
                self.aggregate.stalled(stall);
            }
        }
        Some((last_ns, flags))
    }

    fn watch_stall(&mut self, now_ns: u64) -> Option<Hang> {
        let (last_ns, frame) = self.resumed()?;
        let (_, script_ns) = self.progress[Subsystem::Script as usize];
        let flags = self.shared.current(frame, script_ns > last_ns);
        let focused = flags & shared::UNFOCUSED == 0;
        let passed_ns = now_ns.saturating_sub(self.checked_ns);
        self.checked_ns = now_ns;
        if focused {
            self.focused_idle_ns += passed_ns;
        }
        if self.focused_idle_ns < STALL_NS {
            return None;
        }
        let ms = |ns: u64| (ns / MILLISECOND).min(u64::from(u32::MAX)) as u32;
        let idle_ns = now_ns.saturating_sub(last_ns);
        if !focused {
            if let Some(stall) = &mut self.stall {
                stall.ms = ms(idle_ns);
            }
            return None;
        }
        let progress: Vec<Progress> = Subsystem::ALL
            .into_iter()
            .map(|subsystem| {
                let (count, waiting) = self.shared.progress(subsystem);
                let (_, moved_ns) = self.progress[subsystem as usize];
                Progress {
                    subsystem,
                    count,
                    idle_ms: (count != 0).then(|| ms(now_ns.saturating_sub(moved_ns))),
                    waiting,
                }
            })
            .collect();
        let gpu = progress
            .iter()
            .any(|progress| progress.waiting && progress.subsystem.waits_on_gpu());
        let phase = shared::phase(flags);
        self.stall = Some(Stall {
            at_ms: ms(last_ns.saturating_sub(self.origin_ns)),
            ms: ms(idle_ns),
            phase,
            gpu,
            recovered: false,
            progress,
        });
        if self.focused_idle_ns >= HANG_NS
            && !self.hung
            && !matches!(phase, Phase::Loading | Phase::Menu | Phase::Startup)
        {
            self.hung = true;
            return Some(Hang {
                gpu,
                ms: ms(idle_ns),
            });
        }
        None
    }
}
