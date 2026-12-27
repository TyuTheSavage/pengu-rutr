use std::fmt;
use std::io;
use std::sync::{Mutex, OnceLock};

use pengvin_linux::cpu::{self, CpuSet, Placement, Why};
use pengvin_linux::thread::Class;

pub const SIM_WORKERS: u32 = 8;
pub const RENDER_WORKERS: u32 = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Affinity {
    #[default]
    Split,
    All,
}

pengvin_core::choices!(Affinity {
    Affinity::Split => "Split",
    Affinity::All => "All Cores",
});

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plan {
    pub affinity: Affinity,
    pub why: Why,
    pub sim: Option<CpuSet>,
    pub sim_workers: Option<[CpuSet; SIM_WORKERS as usize]>,
    pub render: Option<CpuSet>,
    pub render_workers: Option<[CpuSet; RENDER_WORKERS as usize]>,
    pub feed: Option<CpuSet>,
    pub workers: Option<CpuSet>,
}

impl Plan {
    pub fn from(affinity: Affinity, placement: &Placement) -> Plan {
        let sides = matches!(placement.why, Why::Domains { .. } | Why::Domain(_));
        let sim = sides.then_some(placement.sim);
        let workers = placement.partitioned().then_some(placement.workers);
        let apart = matches!(placement.why, Why::Domains { .. });
        let (sim, render, feed, workers) = match affinity {
            Affinity::Split => {
                let render = sides.then_some(placement.render);
                (sim, render, if apart { render } else { workers }, workers)
            }
            Affinity::All => (None, None, None, None),
        };
        Plan {
            affinity,
            why: placement.why,
            sim,
            sim_workers: None,
            render,
            render_workers: None,
            feed,
            workers,
        }
    }

    fn give_each_worker_a_core(&mut self, host: &cpu::Topology) {
        let (Why::Domains { .. }, Some(sim), Some(render)) = (self.why, self.sim, self.render) else {
            return;
        };
        let Ok(sim) = host.cores(&sim).try_into() else {
            return;
        };
        self.sim_workers = Some(sim);
        self.render_workers = host.cores(&render).first_chunk().copied();
    }

    /// Every worker may use its whole side of the processor, not one core.
    fn free_workers(&mut self) {
        if let (Some(side), Some(workers)) = (self.sim, &mut self.sim_workers) {
            workers.fill(side);
        }
        if let (Some(side), Some(workers)) = (self.render, &mut self.render_workers) {
            workers.fill(side);
        }
    }

    fn split_small_caches(&mut self, host: &cpu::Topology, placement: &Placement) {
        if self.affinity != Affinity::Split || self.why != Why::TooSmall || host.l3.len() < 4 {
            return;
        }
        let all = placement.all();
        let width = host.l3[0].cpus.len();
        if all != host.online() || width < cpu::MIN_TITLE_CPUS / 2 {
            return;
        }
        let mut seen = CpuSet::new();
        for domain in &host.l3 {
            let set = domain.cpus;
            if set.len() != width || !seen.and(&set).is_empty() {
                return;
            }
            for cpu in host.cpus.iter().filter(|cpu| set.contains(cpu.id)) {
                if cpu.kind != cpu::Kind::Only || !cpu.siblings.without(&set).is_empty() {
                    return;
                }
            }
            seen = seen.or(&set);
        }
        if seen != all {
            return;
        }
        let groups = [host.l3[0].cpus, host.l3[1].cpus];
        let sim = groups[0].or(&groups[1]);
        self.sim_workers = Some(std::array::from_fn(|i| groups[i * groups.len() / SIM_WORKERS as usize]));
        self.sim = Some(sim);
        self.render = Some(all.without(&sim));
    }

    pub fn shares_render_workers(&self) -> bool {
        self.sim_workers.is_some() && self.render_workers.is_some()
    }

    pub fn ours(&self, class: Option<Class>) -> Option<CpuSet> {
        match class {
            Some(Class::Present) => self.feed,
            _ => self.workers,
        }
    }
}

impl fmt::Display for Plan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let cpus = |set: Option<CpuSet>| set.map_or_else(|| "unpinned".to_string(), |set| set.to_string());
        let each = |cores: Option<&[CpuSet]>, side: Option<CpuSet>| {
            cores.map_or_else(String::new, |cores| {
                if cores.iter().all(|&cpus| Some(cpus) == side) {
                    return " (each worker on all of them)".to_string();
                }
                let cores: Vec<_> = cores.iter().map(CpuSet::to_string).collect();
                format!(" (one worker on each of {})", cores.join(" "))
            })
        };
        write!(
            f,
            "{:?} ({:?}): the title's simulation {}{}, its render workers {}{}, our feed {}, our workers {}",
            self.affinity,
            self.why,
            cpus(self.sim),
            each(self.sim_workers.as_ref().map(|cores| &cores[..]), self.sim),
            cpus(self.render),
            each(self.render_workers.as_ref().map(|cores| &cores[..]), self.render),
            cpus(self.feed),
            cpus(self.workers),
        )
    }
}

/// scx_lavd can keep a thread that may use only one core waiting for half a second while a busy
/// thread has that core (sched-ext/scx issue 3879), and a low priority of the busy one does not
/// help (issue 4024). Its name in the kernel has its version behind it.
fn starves_tied_threads(scheduler: &str) -> bool {
    scheduler.trim().split('_').next() == Some("lavd")
}

/// Made once: a scheduler that is started or stopped later counts at the next launch.
pub fn plan() -> &'static Plan {
    static PLAN: OnceLock<Plan> = OnceLock::new();
    PLAN.get_or_init(|| {
        let (host, placement) = cpu::host();
        let scheduler = std::fs::read_to_string("/sys/kernel/sched_ext/root/ops").ok();
        let scheduler = scheduler.as_deref().map(str::trim);
        let mut plan = Plan::from(crate::settings::settings().affinity, placement);
        plan.give_each_worker_a_core(host);
        if let Some(scheduler) = scheduler.filter(|name| starves_tied_threads(name)) {
            plan.free_workers();
            if matches!(plan.why, Why::Domains { .. }) && plan.sim_workers.is_some() {
                tracing::info!(
                    scheduler,
                    "this CPU scheduler can keep threads tied to one core waiting: the title's workers are not tied"
                );
            }
        }
        plan.split_small_caches(host, placement);
        plan
    })
}

static WORKERS: Mutex<Vec<(i32, &'static CpuSet)>> = Mutex::new(Vec::new());

pub fn pin_title_worker(core: &'static CpuSet) -> io::Result<()> {
    let tid = pengvin_linux::sys::tid() as i32;
    let mut workers = WORKERS.lock().unwrap_or_else(|e| e.into_inner());
    match workers.iter_mut().find(|(worker, _)| *worker == tid) {
        Some((_, cpus)) => *cpus = core,
        None => workers.push((tid, core)),
    }
    cpu::pin_current(core)
}

pub fn pin_title_thread(tid: i32, side: &CpuSet) -> io::Result<()> {
    let tid = if tid == 0 { pengvin_linux::sys::tid() as i32 } else { tid };
    let workers = WORKERS.lock().unwrap_or_else(|e| e.into_inner());
    let core = workers.iter().find(|(worker, core)| *worker == tid && core.without(side).is_empty());
    cpu::pin(tid, core.map_or(side, |(_, core)| core))
}

pub fn pin_title_driver() -> io::Result<()> {
    plan().sim.as_ref().map_or(Ok(()), cpu::pin_current)
}

pub fn pin_free_thread(tid: i32, side: &CpuSet) -> io::Result<()> {
    let workers = WORKERS.lock().unwrap_or_else(|e| e.into_inner());
    if workers.iter().any(|(worker, _)| *worker == tid) {
        return Ok(());
    }
    cpu::pin(tid, side)
}

pub fn worker_cpus() -> Option<CpuSet> {
    plan().workers
}

pub fn pin_background_worker() {
    let Some(cpus) = plan().ours(pengvin_linux::thread::current_class()) else {
        return;
    };
    if let Err(e) = cpu::pin_current(&cpus) {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(error = %e, %cpus, "a thread of ours could not be pinned to its CPUs"));
    }
}
