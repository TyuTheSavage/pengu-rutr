use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
const LEAST_STREAM: u64 = 2 * GIB;
const LEAST_PINCHED: u64 = 3 * GIB / 2;
const CPU_CHUNKS_MOST: u64 = 2 * GIB;
/// Discrete AMD cards whose GTT cap is at most this (16 and 24 GB machines, where Linux caps GTT
/// at half of RAM) keep the CPU's streamed chunks in plain RAM so they do not fill the GTT.
const TIGHT_GTT: u64 = 12 * GIB;
const SLACK: u64 = 128 * MIB;
const REGROW: u64 = 32 * MIB;
const CALM_ROOM: u64 = 512 * MIB;
const CALM_FOR: Duration = Duration::from_secs(1);
const NEED_FOR: Duration = Duration::from_secs(60);
const LOOK_EVERY: Duration = Duration::from_millis(100);
const LOOK_EVERY_SHORT: Duration = Duration::from_millis(25);
const LOOK_AT_LIMIT_EVERY: Duration = Duration::from_secs(1);
const OUT_OF_MEMORY_EXIT: i32 = 4;
const TELL_EVERY: Duration = Duration::from_secs(2);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Machine {
    pub ram: u64,
    pub carve_out: u64,
    pub gtt: u64,
    pub integrated: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Reading {
    pub available: u64,
    pub gtt_used: u64,
}

impl Reading {
    fn tighter_by(self, bytes: u64) -> Self {
        Self { available: self.available.saturating_sub(bytes), gtt_used: self.gtt_used.saturating_add(bytes) }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Stream {
    pub backed: u64,
    pub title_budget: u64,
    pub needed: u64,
}

impl Machine {
    pub(crate) fn tight_gtt(self) -> bool {
        self.integrated || (self.gtt != 0 && self.gtt <= TIGHT_GTT)
    }

    pub(crate) fn stop_floor(self) -> u64 {
        (self.ram / 40).max(384 * MIB)
    }

    pub(crate) fn shrink_floor(self) -> u64 {
        self.stop_floor() + (self.ram / 16).max(768 * MIB)
    }

    fn gtt_margin(self) -> u64 {
        (self.gtt / 16).max(GIB).min(self.gtt / 4)
    }

    pub(crate) fn stream_budget(self, title: u64) -> u64 {
        if !self.integrated {
            return title;
        }
        let card_side = (self.carve_out + self.gtt).saturating_sub(self.gtt_margin());
        let ram_side = self.carve_out + self.ram - self.ram / 4;
        (card_side.min(ram_side) / 4).clamp(LEAST_STREAM.min(title), title)
    }

    fn deficit(self, now: Reading) -> u64 {
        let ram = self.shrink_floor().saturating_sub(now.available);
        let gtt = self.gtt_margin().saturating_sub(self.gtt.saturating_sub(now.gtt_used));
        ram.max(gtt)
    }

    fn pinched(self, now: Reading, before: bool) -> bool {
        let part = if before { 2 } else { 4 };
        now.available < self.stop_floor() + (self.shrink_floor() - self.stop_floor()) / part
            || self.gtt.saturating_sub(now.gtt_used) < self.gtt_margin() / part
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Step {
    Hold(Option<u64>),
    Stop,
}

#[derive(Debug)]
pub(crate) struct Guard {
    machine: Machine,
    target: Option<u64>,
    low_before: bool,
    pinched: bool,
    calm_since: Option<Instant>,
    need: Option<(u64, Instant)>,
}

impl Guard {
    pub(crate) fn new(machine: Machine) -> Self {
        Self { machine, target: None, low_before: false, pinched: false, calm_since: None, need: None }
    }

    pub(crate) fn step(&mut self, now: Reading, stream: Option<Stream>, at: Instant) -> Step {
        let low = self.machine.integrated && now.available < self.machine.stop_floor();
        if low && self.low_before {
            return Step::Stop;
        }
        self.low_before = low;
        let Some(stream) = stream else {
            return Step::Hold(None);
        };
        if stream.needed != 0 {
            self.need = Some((stream.needed, at));
        }
        self.need = self.need.filter(|&(_, asked)| at.duration_since(asked) < NEED_FOR);
        let needed = self.need.map_or(0, |(bytes, _)| bytes);
        let most = self.machine.stream_budget(stream.title_budget).max(needed);
        self.pinched = self.machine.pinched(now, self.pinched);
        let least = if self.pinched { LEAST_PINCHED } else { LEAST_STREAM }.min(most).max(needed);
        let target = self.target.get_or_insert(most);
        let deficit = self.machine.deficit(now);
        if deficit > 0 {
            self.calm_since = None;
            let kept = stream.backed.saturating_sub(deficit + SLACK) / 5 * 4;
            *target = (*target).min(kept).max(least);
        } else if self.machine.deficit(now.tighter_by(CALM_ROOM)) == 0 {
            let since = *self.calm_since.get_or_insert(at);
            if at.duration_since(since) >= CALM_FOR {
                *target = target.saturating_add(REGROW).min(most);
            }
        } else {
            self.calm_since = None;
        }
        *target = (*target).clamp(least, most);
        Step::Hold(Some(*target))
    }

    fn short(&self, now: Reading) -> bool {
        self.machine.deficit(now) > 0
    }
}

/// The RAM the title was given for a card that shares it.
pub(crate) static SHARING_MIB: AtomicU64 = AtomicU64::new(0);

/// Gives that RAM back where the card has a copy of the title's memory after all. Once the device is made.
pub(crate) fn settle_limit() {
    let given = SHARING_MIB.swap(0, Ordering::Relaxed);
    if given != 0 && !pengvin_gpu::um::shared() {
        match pengvin_linux::mem::lower_limit(given * MIB) {
            Ok(()) => tracing::info!(given, "shared memory: the card has its own copy, so the title gets less RAM (MiB)"),
            Err(why) => tracing::warn!(%why, given, "shared memory: the title keeps the RAM meant for a card that shares it (MiB)"),
        }
    }
}

struct Shared {
    machine: Machine,
    card: PathBuf,
}

static SHARED: OnceLock<Shared> = OnceLock::new();
static RAM_SHORT: AtomicBool = AtomicBool::new(false);
static GTT_SHORT: AtomicBool = AtomicBool::new(false);

pub(crate) fn machine() -> Option<Machine> {
    SHARED.get().map(|shared| shared.machine)
}

pub(crate) fn ram_short() -> bool {
    RAM_SHORT.load(Ordering::Relaxed)
}

pub(crate) fn gtt_short() -> bool {
    GTT_SHORT.load(Ordering::Relaxed)
}

pub(crate) fn meminfo_mib(field: &str) -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .unwrap_or_default()
        .lines()
        .find_map(|line| line.strip_prefix(field)?.strip_prefix(':'))
        .and_then(|rest| rest.split_whitespace().next()?.parse::<u64>().ok())
        .unwrap_or(0)
        / 1024
}

fn shares_ram(gpus: &[pengvin_core::gpu::Gpu], wanted: Option<pengvin_gpu::settings::Card>) -> bool {
    let mut candidates = gpus
        .iter()
        .filter(|gpu| wanted.is_none_or(|card| gpu.vendor == card.vendor && gpu.device_id() == Some(card.device)))
        .peekable();
    candidates.peek().is_some()
        && candidates.all(|gpu| {
            gpu.sysfs.file_name().and_then(|slot| slot.to_str()).and_then(pengvin_linux::drm::amdgpu_shares_ram_at_pci) == Some(true)
        })
}

fn tight_gtt_amd(gpus: &[pengvin_core::gpu::Gpu], wanted: Option<pengvin_gpu::settings::Card>) -> bool {
    gpus.iter()
        .filter(|gpu| {
            gpu.vendor == pengvin_core::gpu::AMD
                && wanted.is_none_or(|card| gpu.vendor == card.vendor && gpu.device_id() == Some(card.device))
        })
        .any(|gpu| sysfs_bytes(&gpu.sysfs, "mem_info_gtt_total").is_some_and(|gtt| gtt != 0 && gtt <= TIGHT_GTT))
}

pub(crate) fn cpu_chunks_mib(
    gpus: &[pengvin_core::gpu::Gpu],
    wanted: Option<pengvin_gpu::settings::Card>,
    radv: bool,
) -> u64 {
    if shares_ram(gpus, wanted) || (radv && tight_gtt_amd(gpus, wanted)) {
        CPU_CHUNKS_MOST / MIB
    } else {
        0
    }
}

pub(crate) fn step_room_mib(gpus: &[pengvin_core::gpu::Gpu], wanted: Option<pengvin_gpu::settings::Card>, available_mib: u64) -> u64 {
    if shares_ram(gpus, wanted) { meminfo_mib("MemTotal") } else { available_mib }
}

fn sysfs_bytes(dir: &Path, name: &str) -> Option<u64> {
    std::fs::read_to_string(dir.join(name)).ok()?.trim().parse().ok()
}

fn card_dir(adapter: &pengvin_gpu::vk::context::Adapter) -> Option<PathBuf> {
    pengvin_core::gpu::gpus()
        .into_iter()
        .filter(|gpu| gpu.vendor == adapter.vendor && gpu.device_id() == Some(adapter.device))
        .map(|gpu| gpu.sysfs)
        .find(|dir| dir.join("mem_info_gtt_total").exists())
}

fn read_now(card: &Path) -> Option<Reading> {
    let available = meminfo_mib("MemAvailable") * MIB;
    let gtt_used = sysfs_bytes(card, "mem_info_gtt_used")?;
    (available != 0).then_some(Reading { available, gtt_used })
}

pub(crate) fn start(adapter: &pengvin_gpu::vk::context::Adapter) {
    let Some(card) = card_dir(adapter) else {
        if adapter.integrated {
            tracing::warn!(
                vendor = %format_args!("{:#06x}", adapter.vendor),
                device = %format_args!("{:#06x}", adapter.device),
                "shared memory: the integrated GPU's memory counts are not readable; the title is not held to the machine's memory"
            );
        }
        return;
    };
    let machine = Machine {
        ram: meminfo_mib("MemTotal") * MIB,
        carve_out: sysfs_bytes(&card, "mem_info_vram_total").unwrap_or(0),
        gtt: sysfs_bytes(&card, "mem_info_gtt_total").unwrap_or(0),
        integrated: adapter.integrated,
    };
    if machine.ram == 0 || machine.gtt == 0 || read_now(&card).is_none() {
        tracing::warn!(?machine, "shared memory: the machine's memory counts are not readable; the title is not held to them");
        return;
    }
    if SHARED.set(Shared { machine, card }).is_err() {
        return;
    }
    if machine.integrated {
        tracing::info!(
            ram_mib = machine.ram / MIB,
            carve_out_mib = machine.carve_out / MIB,
            gtt_mib = machine.gtt / MIB,
            shrink_below_mib = machine.shrink_floor() / MIB,
            stop_below_mib = machine.stop_floor() / MIB,
            "shared memory: the GPU uses the machine's RAM; the title's streaming shrinks when free RAM or the GPU's share runs low, and the title ends before the RAM runs out"
        );
    } else {
        tracing::info!(
            ram_mib = machine.ram / MIB,
            vram_mib = machine.carve_out / MIB,
            gtt_mib = machine.gtt / MIB,
            gtt_margin_mib = machine.gtt_margin() / MIB,
            shrink_below_mib = machine.shrink_floor() / MIB,
            tight_gtt = machine.tight_gtt(),
            "shared memory: the title's streaming shrinks when free RAM or the kernel's RAM side for the card runs low"
        );
    }
    let spawned = std::thread::Builder::new().name("pengvin-memory-guard".into()).spawn(guard);
    if let Err(why) = spawned {
        tracing::warn!(%why, "shared memory: the memory guard's thread could not start");
    }
}

fn guard() {
    let Some(shared) = SHARED.get() else { return };
    let mut guard = Guard::new(shared.machine);
    let mut told: Option<(bool, u64, Instant)> = None;
    let mut limit: Option<(u64, Instant)> = None;
    let mut held = false;
    loop {
        let Some(now) = read_now(&shared.card) else {
            std::thread::sleep(LOOK_EVERY);
            continue;
        };
        let stream = crate::stream_pager::startup::stream();
        let short = guard.short(now);
        let at = Instant::now();
        if limit.is_none_or(|(_, looked)| at.duration_since(looked) >= LOOK_AT_LIMIT_EVERY) {
            limit = Some((pengvin_linux::mem::available() as u64, at));
        }
        let near_limit = limit.is_some_and(|(room, _)| room < shared.machine.stop_floor());
        let gtt_short = shared.machine.gtt.saturating_sub(now.gtt_used) < shared.machine.gtt_margin();
        RAM_SHORT.store(near_limit || now.available < shared.machine.shrink_floor(), Ordering::Relaxed);
        GTT_SHORT.store(gtt_short, Ordering::Relaxed);
        match guard.step(now, stream, at) {
            Step::Stop => stop(shared.machine, now, stream),
            Step::Hold(Some(target)) => {
                let limited = stream.is_some_and(|s| target < s.title_budget);
                if held || limited || short {
                    crate::stream_pager::startup::hold_stream(target);
                    held = limited;
                }
                let tell = told.is_none_or(|(was_short, was_target, when)| {
                    (short != was_short && at.duration_since(when) >= TELL_EVERY) || target < was_target / 4 * 3
                });
                if tell && (short || told.is_some()) {
                    tracing::warn!(
                        short,
                        stream_budget_mib = target / MIB,
                        backed_mib = stream.map_or(0, |s| s.backed / MIB),
                        available_mib = now.available / MIB,
                        gtt_used_mib = now.gtt_used / MIB,
                        gtt_mib = shared.machine.gtt / MIB,
                        "shared memory: {}",
                        if short { "RAM or the GPU's share is short; the title's streaming is held lower" } else { "room again; the title's streaming may grow back" }
                    );
                    told = Some((short, target, at));
                }
            }
            Step::Hold(None) => {}
        }
        std::thread::sleep(if short { LOOK_EVERY_SHORT } else { LOOK_EVERY });
    }
}

fn stop(machine: Machine, now: Reading, stream: Option<Stream>) -> ! {
    let title_anon_mib = std::fs::read_to_string("/proc/self/status")
        .unwrap_or_default()
        .lines()
        .find_map(|line| line.strip_prefix("RssAnon:")?.split_whitespace().next()?.parse::<u64>().ok())
        .map_or(-1, |kib| (kib >> 10) as i64);
    tracing::error!(
        available_mib = now.available / MIB,
        stop_below_mib = machine.stop_floor() / MIB,
        ram_mib = machine.ram / MIB,
        carve_out_mib = machine.carve_out / MIB,
        gtt_used_mib = now.gtt_used / MIB,
        gtt_mib = machine.gtt / MIB,
        title_anon_mib,
        stream_backed_mib = stream.map_or(-1, |s| (s.backed / MIB) as i64),
        code = OUT_OF_MEMORY_EXIT,
        "shared memory: the machine is about to run out of RAM; the title ends now, before the system does"
    );
    if let Some(channel) = crate::CHANNEL.get() {
        channel.send(&crate::run::channel::Message::OutOfMemory {
            available_mib: now.available / MIB,
            ram_mib: (machine.ram + machine.carve_out) / MIB,
        });
    }
    pengvin_linux::sys::exit_now(OUT_OF_MEMORY_EXIT)
}
