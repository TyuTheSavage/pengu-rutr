mod locks;
mod minidump;
mod modules;
mod process;
mod queues;
mod title;
mod walk;

use std::collections::HashMap;
use std::fmt::Write;
use std::os::fd::RawFd;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use pengvin_core::diagnostics::crash::{
    self as safe, Capture, Crash, Evidence, Exception, FRAMES, Frame, Kind, Memory, Module,
    OTHER_FRAMES, Operation, Origin, Source, Stage, THREADS, Target, Thread,
};
use pengvin_core::diagnostics::perf::Stall;
use pengvin_linux::clock;
use pengvin_linux::crash::external::{self, EVENTS, Host, Panicked, Reported, Watchdog};
use pengvin_linux::thread::collect::{Syscall, syscall_name};

use modules::{Code, File, Modules};
use process::{Region, Seen, Snapshot};

const TITLE_FRAMES: usize = 4;
const PATIENCE: Duration = Duration::from_secs(3);
const RELATED_WITHIN: Duration = Duration::from_secs(5);
const STALLED_WITHIN: Duration = Duration::from_secs(60);
const STOPS: usize = 3;
const STOP_THREADS: usize = 5;
const STOP_LINE: usize = 200;
const SAMPLE_EVERY: Duration = Duration::from_secs(1);
const MAIN_THREAD: &str = "title main";

pub struct Options {
    pub exe: PathBuf,
    pub title_dir: PathBuf,
    pub providers: Vec<PathBuf>,
    pub mods: Option<PathBuf>,
    pub mod_names: Option<HashMap<String, String>>,
    pub dumps: Option<PathBuf>,
    pub fast_simulation: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Ended {
    pub code: Option<i32>,
    pub signal: Option<i32>,
    pub requested: bool,
    pub gpu: bool,
    pub oom: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub kind: Kind,
    pub crash: Option<Crash>,
    pub minidump: Option<PathBuf>,
    pub detail: String,
}

#[derive(Clone, Copy)]
enum Lead<'a> {
    Hang(bool),
    Event(usize, &'a Reported),
    Panic(&'a Panicked),
}

struct Captured {
    event: Option<Reported>,
    panic: Option<Panicked>,
    gpu: bool,
    stage: external::Stage,
    snapshot: Snapshot,
    found: locks::Found,
    modules: Modules,
    notes: Vec<String>,
    minidump: Option<PathBuf>,
    at: Instant,
    when: Duration,
}

#[derive(Default)]
struct State {
    pid: i32,
    born: Option<u64>,
    seen: u32,
    handled: [bool; EVENTS],
    maps: Option<String>,
    settled: bool,
    scoped: bool,
    limits: Option<std::fs::File>,
    oom_kills: u32,
    sampled: Option<Instant>,
    alive: Option<Duration>,
    primary: Option<Captured>,
    hang: Option<Captured>,
    overdue: Option<Captured>,
    related: Vec<String>,
    stops: Vec<Vec<String>>,
}

pub struct Collector {
    host: Host,
    options: Options,
    state: Mutex<State>,
}

struct Placed {
    pc: u64,
    lookup: u64,
    frame: Frame,
}

struct Walked {
    frames: Vec<Placed>,
    end: &'static str,
}

fn forget(captured: Captured) {
    if let Some(path) = captured.minidump {
        let _ = std::fs::remove_file(path);
    }
}

fn named(event: &Reported) -> String {
    match event.source {
        external::Source::Signal => safe::signal_name(event.signal).to_owned(),
        external::Source::Exception => safe::status_name(event.code).to_owned(),
        external::Source::Panic => "panic".to_owned(),
    }
}

fn remembered(panic: &Panicked) -> String {
    match safe::source_line(&panic.place) {
        place if place.is_empty() => "panic".to_owned(),
        place => format!("panic at {place}"),
    }
}

fn aborted(host: &Host, event: &Reported) -> Option<Panicked> {
    let abort = event.source == external::Source::Signal && event.signal == libc::SIGABRT;
    let led = |panic: &Panicked| {
        panic.tid == event.tid && panic.at <= event.at && event.at - panic.at <= RELATED_WITHIN
    };
    host.panics().into_iter().filter(|_| abort).find(led)
}

fn closes(primary: &Captured, event: &Reported) -> bool {
    event.source == external::Source::Signal
        && event.signal == libc::SIGABRT
        && primary.event.as_ref().is_some_and(|before| {
            before.source == external::Source::Exception && before.tid == event.tid
        })
}

fn staged(stage: external::Stage) -> Stage {
    match stage {
        external::Stage::Starting => Stage::Startup,
        external::Stage::Running => Stage::Running,
        external::Stage::Exiting
        | external::Stage::Suspending
        | external::Stage::SavePending
        | external::Stage::RelaunchFailed
        | external::Stage::Interrupted => Stage::Shutdown,
    }
}

fn source_of(captured: &Captured) -> Source {
    match (&captured.event, &captured.panic) {
        (_, Some(_)) => Source::Panic,
        (Some(event), None) => sourced(event),
        (None, None) => Source::Supervisor,
    }
}

fn sourced(event: &Reported) -> Source {
    match event.source {
        _ if event.watchdog != Watchdog::None => Source::TitleWatchdog,
        external::Source::Signal => Source::Signal,
        external::Source::Exception => Source::TitleException,
        external::Source::Panic => Source::Panic,
    }
}

fn field(text: &str, key: &str) -> u32 {
    let value = text
        .lines()
        .find_map(|line| line.strip_prefix(key)?.strip_prefix(':'));
    value
        .and_then(|value| value.split_whitespace().next()?.parse::<u64>().ok())
        .map_or(0, |kib| (kib >> 10).min(u64::from(u32::MAX)) as u32)
}

fn memory(snapshot: &Snapshot, oom_kills: u32) -> Memory {
    let some = snapshot
        .pressure
        .lines()
        .find_map(|line| line.strip_prefix("some avg10="));
    let pressure = some
        .and_then(|rest| rest.split_whitespace().next()?.parse::<f64>().ok())
        .unwrap_or(0.0);
    Memory {
        resident_mib: field(&snapshot.status, "VmRSS"),
        anonymous_mib: field(&snapshot.status, "RssAnon"),
        shared_mib: field(&snapshot.status, "RssShmem"),
        swap_mib: field(&snapshot.status, "VmSwap"),
        pressure_centi: (pressure * 100.0).round() as u32,
        oom_kills,
    }
}

fn nearby_mapping(
    regions: &[Region],
    address: u64,
    operation: external::Operation,
) -> Option<String> {
    let space = pengvin_linux::mem::SPACE;
    let high = address & !(space.end as u64 - 1);
    let low = address ^ high;
    if !high.is_power_of_two() || !space.contains(&(low as usize)) || process::within(regions, address).is_some() {
        return None;
    }
    let region = process::within(regions, low)?;
    let access = match operation {
        external::Operation::Read if region.read => "readable",
        external::Operation::Write if region.write => "writable",
        _ => return None,
    };
    Some(format!("Clearing bit {} reaches a {access} mapping in title space", high.trailing_zeros()))
}

fn target(regions: &[Region], modules: &Modules, event: &Reported) -> (Target, String) {
    if event.operation == external::Operation::None {
        return (Target::None, String::new());
    }
    owner(regions, modules, event.address)
}

fn owner(regions: &[Region], modules: &Modules, at: u64) -> (Target, String) {
    if at < 0x1_0000 {
        return (Target::Null, String::new());
    }
    if at >= 0xff00_0000_0000_0000 {
        return (Target::Kernel, String::new());
    }
    let Some(region) = process::within(regions, at) else {
        return (Target::Unmapped, String::new());
    };
    match region.path.as_str() {
        "[stack]" => (Target::Stack, String::new()),
        "[heap]" => (Target::Heap, String::new()),
        path if region.shared || path.starts_with("/memfd:") => (Target::Shared, String::new()),
        "" => (Target::Anonymous, String::new()),
        path => {
            let owner = modules
                .at(at)
                .or_else(|| modules.all().iter().find(|module| module.path == path));
            (
                Target::Module,
                owner.map(|module| module.name.clone()).unwrap_or_default(),
            )
        }
    }
}

fn exception(
    regions: &[Region],
    modules: &Modules,
    event: &Reported,
    panic: Option<&Panicked>,
) -> Exception {
    let (target, target_module) = target(regions, modules, event);
    let operation = match event.operation {
        external::Operation::None => Operation::None,
        external::Operation::Read => Operation::Read,
        external::Operation::Write => Operation::Write,
        external::Operation::Execute => Operation::Execute,
    };
    let (code, detail) = match event.source {
        external::Source::Signal => (event.signal as u32, event.si_code),
        external::Source::Exception => (event.code, 0),
        external::Source::Panic => (0, 0),
    };
    Exception {
        name: panic.map_or_else(|| named(event), |_| "panic".to_owned()),
        code,
        detail,
        operation,
        target,
        target_module,
        place: panic
            .map(|panic| safe::source_line(&panic.place))
            .unwrap_or_default(),
    }
}

fn waiting(thread: &Seen) -> String {
    match thread.blocked {
        _ if thread.crashed => "crashed".to_owned(),
        Some(Syscall::Running) => "running".to_owned(),
        Some(Syscall::Blocked { nr: Some(nr), .. }) => {
            syscall_name(nr).unwrap_or("syscall").to_owned()
        }
        Some(Syscall::Blocked { nr: None, .. }) => "blocked".to_owned(),
        None => String::new(),
    }
}

fn placed(modules: &Modules, pc: u64, first: bool) -> Placed {
    let lookup = if first { pc } else { pc.wrapping_sub(1) };
    let Some(module) = modules.at(lookup) else {
        return Placed {
            pc,
            lookup,
            frame: Frame {
                module: "unmapped".to_owned(),
                ..Frame::default()
            },
        };
    };
    let offset = module.offset(pc);
    let (function, start) = match &module.code {
        _ if module.origin == Origin::Mod => (String::new(), offset),
        Code::Elf { file, .. } => file
            .symbols()
            .and_then(|symbols| symbols.find(module.offset(lookup)))
            .map(|(start, name)| (safe::function(&name), start))
            .unwrap_or((String::new(), offset)),
        Code::Title(frames) => (
            String::new(),
            frames
                .function(lookup)
                .map_or(offset, |(begin, _)| u64::from(begin)),
        ),
        Code::Other => (String::new(), offset),
    };
    let function_offset = offset.saturating_sub(start).min(u64::from(u32::MAX)) as u32;
    Placed {
        pc,
        lookup,
        frame: Frame {
            module: module.name.clone(),
            origin: module.origin,
            offset,
            function,
            function_offset,
            line: String::new(),
        },
    }
}

fn traced(modules: &Modules, thread: &Seen) -> Option<walk::Walked> {
    let registers = thread.registers?;
    let base = registers.rsp();
    let stack = |at: u64| {
        let from = usize::try_from(at.checked_sub(base)?).ok()?;
        let word = thread.stack.get(from..from.checked_add(8)?)?;
        Some(u64::from_le_bytes(word.try_into().ok()?))
    };
    Some(walk::walk(modules, registers, &stack))
}

fn walked(modules: &Modules, thread: &Seen) -> Walked {
    let Some(found) = traced(modules, thread) else {
        return Walked {
            frames: Vec::new(),
            end: "no registers",
        };
    };
    let frames = found
        .frames
        .iter()
        .enumerate()
        .map(|(index, registers)| placed(modules, registers.rip, index == 0))
        .collect();
    Walked {
        frames,
        end: found.end,
    }
}

fn raised(modules: &Modules, snapshot: &Snapshot, panic: &Panicked) -> Option<(i32, Walked)> {
    let thread = snapshot
        .threads
        .iter()
        .find(|thread| thread.tid == panic.tid)?;
    let then = Seen {
        registers: panic.registers,
        stack: panic.stack.clone(),
        ..thread.clone()
    };
    let walked = walked(modules, &then);
    (walked.frames.len() > 1).then_some((panic.tid, walked))
}

fn lines(modules: &Modules, threads: &mut [Walked]) {
    let Some((module, file)) = modules.pengvin().and_then(|module| match &module.code {
        Code::Elf { file, .. } => Some((module, file)),
        Code::Title(_) | Code::Other => None,
    }) else {
        return;
    };
    let ours = |placed: &Placed| module.start <= placed.lookup && placed.lookup < module.end;
    let wanted: Vec<u64> = threads
        .iter()
        .flat_map(|thread| &thread.frames)
        .filter(|placed| ours(placed))
        .map(|placed| module.offset(placed.lookup))
        .collect();
    if wanted.is_empty() {
        return;
    }
    let found = pengvin_profile::lines::lines(file.data, &wanted);
    for placed in threads
        .iter_mut()
        .flat_map(|thread| &mut thread.frames)
        .filter(|placed| ours(placed))
    {
        if let Some(line) = found.get(&module.offset(placed.lookup)) {
            placed.frame.line = safe::source_line(line);
        }
    }
}

fn order(snapshot: &Snapshot) -> Vec<usize> {
    let mut order: Vec<usize> = (0..snapshot.threads.len()).collect();
    order.sort_by_key(|&index| {
        let thread = &snapshot.threads[index];
        (
            !thread.crashed,
            thread.name != MAIN_THREAD,
            thread.registers.is_none(),
            thread.tid,
        )
    });
    order
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Hang {
    Cpu,
    Gpu,
}

const IDLE_CALLS: [&str; 13] = [
    "futex",
    "read",
    "poll",
    "ppoll",
    "select",
    "pselect6",
    "epoll_wait",
    "epoll_pwait",
    "nanosleep",
    "clock_nanosleep",
    "rt_sigtimedwait",
    "io_uring_enter",
    "wait4",
];

const SCRIPT_WORK: [&str; 3] = ["script_hook::script_tick", "script_hook::Natives", "mods::fibers"];

fn scripted(walk: &Walked) -> bool {
    let ticking = |placed: &Placed| {
        placed.frame.origin == Origin::Pengvin
            && SCRIPT_WORK.iter().any(|work| placed.frame.function.contains(work))
    };
    let foreign =
        |placed: &Placed| matches!(placed.frame.origin, Origin::Mod | Origin::Generated);
    let title = walk
        .frames
        .iter()
        .position(|placed| placed.frame.origin == Origin::Title);
    walk.frames.iter().any(ticking)
        || title.is_some_and(|at| walk.frames[at..].iter().any(foreign))
}

fn awaits_sender(walk: &Walked) -> bool {
    walk.frames.iter().any(|placed| {
        placed.frame.origin == Origin::Pengvin
            && placed.frame.function.contains("sender::hand_and_wait")
    })
}

fn selected(
    snapshot: &Snapshot,
    modules: &Modules,
    hang: Option<Hang>,
    found: &locks::Found,
) -> (Vec<usize>, Vec<Walked>) {
    let wanted = |index: usize| {
        let place = found.wanted.iter().position(|&wanted| wanted == index);
        place.unwrap_or(usize::MAX)
    };
    let mut candidates = order(snapshot);
    let crowded = candidates.len() > THREADS;
    let mut ahead: Vec<Option<Walked>> = snapshot.threads.iter().map(|_| None).collect();
    if crowded {
        for &index in &candidates {
            ahead[index] = Some(walked(modules, &snapshot.threads[index]));
        }
        let activity = |thread: &Seen| match thread.blocked {
            Some(Syscall::Blocked { nr: Some(nr), .. }) if syscall_name(nr).is_some_and(|name| !IDLE_CALLS.contains(&name)) => 0,
            Some(Syscall::Running) => 1,
            _ => 2,
        };
        let compiler = candidates
            .iter()
            .copied()
            .filter(|&i| snapshot.threads[i].name == "pengvin-compile")
            .min_by_key(|&i| {
                let thread = &snapshot.threads[i];
                (thread.registers.is_none(), activity(thread))
            });
        let sending = ahead.iter().flatten().any(awaits_sender);
        let (service, compiling, working) = match hang {
            Some(Hang::Gpu) => (1, 2, 3),
            Some(Hang::Cpu) if found.polls || sending => (1, 2, 3),
            Some(Hang::Cpu) => (6, 1, 2),
            None => (6, 5, 1),
        };
        candidates[1..].sort_by_key(|&index| {
            let thread = &snapshot.threads[index];
            let walk = ahead[index].as_ref();
            let group = match thread.name.as_str() {
                _ if walk.is_some_and(scripted) => 0,
                "pengvin-drain" | "pengvin-fences" | "pengvin-retire" | "pengvin-send" | "pengvin-shown" => service,
                _ if Some(index) == compiler => compiling,
                "title thread" | "pengvin-compile" => working + activity(thread),
                _ => 8,
            };
            (
                thread.name != MAIN_THREAD,
                wanted(index),
                thread.registers.is_none(),
                group,
                std::cmp::Reverse(walk.map_or(0, |walk| walk.frames.len())),
            )
        });
    }
    let mut seen = std::collections::HashSet::new();
    let mut repeated = Vec::new();
    let mut chosen = Vec::new();
    for index in candidates {
        let thread = &snapshot.threads[index];
        let walk = ahead[index]
            .take()
            .unwrap_or_else(|| walked(modules, thread));
        if crowded && matches!(thread.name.as_str(), "title thread" | "pengvin-compile") {
            let calls: Vec<_> = walk
                .frames
                .iter()
                .take(OTHER_FRAMES)
                .skip(usize::from(walk.frames.len() > 1))
                .map(|p| p.pc.saturating_sub(u64::from(p.frame.function_offset)))
                .collect();
            if !seen.insert((&thread.name, calls)) && wanted(index) == usize::MAX {
                if repeated.len() < THREADS {
                    repeated.push((index, walk));
                }
                continue;
            }
        }
        chosen.push((index, walk));
        if chosen.len() == THREADS {
            break;
        }
    }
    chosen.into_iter().chain(repeated).take(THREADS).unzip()
}

fn told(captured: &Captured, crash: &Crash, threads: &[(usize, Walked)]) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{:?} {} during {:?}, pid {}",
        crash.kind, crash.signature, crash.stage, captured.snapshot.pid
    );
    if let Some(event) = &captured.event {
        let _ = writeln!(
            out,
            "{} code {:#x} detail {} {:?} address {:#x} thread {}",
            named(event),
            event.code.max(event.signal as u32),
            event.si_code,
            event.operation,
            event.address,
            event.tid
        );
    }
    if let Some(panic) = &captured.panic {
        let _ = writeln!(out, "{} on thread {}", remembered(panic), panic.tid);
    }
    for line in captured.found.lines.iter().chain(&captured.notes) {
        let _ = writeln!(out, "{line}");
    }
    for (index, walked) in threads {
        let thread = &captured.snapshot.threads[*index];
        let _ = writeln!(
            out,
            "thread {} \"{}\" {}",
            thread.tid,
            thread.name,
            captured.found.state(*index, waiting(thread))
        );
        if let Some(registers) = thread.registers.filter(|_| thread.crashed) {
            let _ = writeln!(out, "  rip {:#x} gpr {:x?}", registers.rip, registers.gpr);
        }
        for (depth, placed) in walked.frames.iter().enumerate() {
            let frame = &placed.frame;
            let _ = writeln!(
                out,
                "  #{depth:<3}{:#018x} {}+{:#x} {} {}",
                placed.pc, frame.module, frame.offset, frame.function, frame.line
            );
        }
        if !walked.end.is_empty() {
            let _ = writeln!(out, "  {}", walked.end);
        }
    }
    out
}

fn stop_line(head: &str, frames: &[Placed]) -> String {
    let mut line = head.to_owned();
    for Placed { frame, .. } in frames {
        let step = match frame.origin {
            Origin::Title => format!(" +{:#x}", frame.offset),
            Origin::Pengvin => match frame.function.rsplit("::").find(|part| !part.starts_with('{')) {
                Some(name) if !name.is_empty() => format!(" {name}"),
                _ => continue,
            },
            Origin::Mod => " mod".to_owned(),
            _ => continue,
        };
        if line.len() + step.len() > STOP_LINE {
            break;
        }
        line.push_str(&step);
    }
    line
}

impl Collector {
    pub fn prepare(options: Options) -> std::io::Result<Self> {
        Ok(Self {
            host: Host::create(PATIENCE)?,
            options,
            state: Mutex::default(),
        })
    }

    pub fn fd(&self) -> RawFd {
        self.host.fd()
    }

    pub fn observe_startup(&self) {
        self.host.observe_startup();
    }

    pub fn first_frame_ms(&self) -> Option<u32> {
        self.host.first_frame_ms()
    }

    pub fn attach(&self, pid: i32) {
        let mut state = self.state();
        state.pid = pid;
        state.born = process::born(pid);
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn pid(&self, state: &State) -> i32 {
        self.host.title().unwrap_or(state.pid)
    }

    fn sample(&self, state: &mut State) {
        let pid = self.pid(state);
        if pid == 0 {
            return;
        }
        let alive = process::alive(pid, state.born);
        if alive {
            state.alive = Some(clock::monotonic());
        }
        let due = state
            .sampled
            .is_none_or(|sampled| sampled.elapsed() >= SAMPLE_EVERY);
        let started = self.host.stage() != external::Stage::Starting;
        let installed = self.host.title().is_some();
        if alive && installed && !state.settled && (started || due) {
            state.maps = process::maps(pid).or(state.maps.take());
            state.settled = started;
        }
        if state.settled && !state.scoped {
            state.scoped = true;
            let group = std::fs::read_to_string(format!("/proc/{pid}/cgroup")).unwrap_or_default();
            let scope = group
                .lines()
                .find_map(|line| line.strip_prefix("0::"))
                .filter(|path| path.contains("pengvin-title-"));
            state.limits = scope.and_then(|path| {
                std::fs::File::open(format!("/sys/fs/cgroup{path}/memory.events")).ok()
            });
        }
        if !due {
            return;
        }
        state.sampled = Some(Instant::now());
        let mut text = [0u8; 512];
        let read = state
            .limits
            .as_ref()
            .and_then(|file| file.read_at(&mut text, 0).ok())
            .unwrap_or(0);
        let kills = String::from_utf8_lossy(&text[..read])
            .lines()
            .find_map(|line| line.strip_prefix("oom_kill ")?.trim().parse::<u32>().ok());
        state.oom_kills = state.oom_kills.max(kills.unwrap_or(0));
    }

    fn capture(&self, state: &State, lead: Lead<'_>, running: bool) -> Captured {
        let host = &self.host;
        let pid = self.pid(state);
        let live = running && process::alive(pid, state.born);
        let (mut event, mut panic, when) = match lead {
            Lead::Hang(_) => (None, None, clock::monotonic()),
            Lead::Event(_, event) => (Some(event.clone()), None, event.at),
            Lead::Panic(panic) => (Some(panic.reported()), Some(panic.clone()), panic.at),
        };
        let saved = || match lead {
            Lead::Hang(_) => None,
            Lead::Event(index, _) => host.stack(index),
            Lead::Panic(panic) => panic
                .registers
                .map(|registers| (registers.rsp(), panic.stack.clone())),
        };
        let kept = state.maps.as_deref();
        let mut snapshot = process::capture(host, pid, live, event.as_ref(), saved, kept);
        if let Lead::Panic(panic) = lead {
            let unnamed = |thread: &&mut Seen| thread.tid == panic.tid && thread.name.is_empty();
            if let Some(thread) = snapshot.threads.iter_mut().find(unnamed) {
                thread.name.clone_from(&panic.name);
            }
        }
        let regions = process::regions(&snapshot.maps);
        if let Some(event) = &mut event {
            pengvin_loader::resolve_exception_access(event, |pc| {
                if live && process::within(&regions, pc).is_some_and(|r| r.execute) {
                    process::read(pid, pc, 15)
                } else {
                    Vec::new()
                }
            });
        }
        let modules = Modules::load(&regions, &snapshot.images, pid, &self.options);
        let frozen = match lead {
            Lead::Hang(_) => true,
            Lead::Event(_, event) => event.watchdog != Watchdog::None,
            Lead::Panic(_) => false,
        };
        let found = if live && frozen {
            locks::find(host, &snapshot, &modules)
        } else {
            locks::Found::default()
        };
        let crashed = snapshot
            .threads
            .first()
            .filter(|thread| live && thread.crashed);
        let notes = crashed
            .and_then(|thread| {
                let frames = traced(&modules, thread)?.frames;
                let title = title::Title::of(pid, &modules, &regions, &frames, host, when)?;
                let reached = event
                    .as_ref()
                    .filter(|event| event.operation != external::Operation::None)
                    .map(|event| event.address);
                Some(title.notes(host.mod_archives(), reached))
            })
            .unwrap_or_default();
        if let Lead::Event(index, event) = lead {
            host.serve(index);
            panic = aborted(host, event);
        }
        let stage = event
            .as_ref()
            .map_or_else(|| host.stage(), |event| event.stage);
        let minidump = self
            .options
            .dumps
            .as_deref()
            .filter(|_| super::dumps_allowed())
            .and_then(|folder| {
                minidump::write(folder, &snapshot, &regions, &modules, event.as_ref()).ok()
            });
        Captured {
            event,
            panic,
            gpu: matches!(lead, Lead::Hang(true)),
            stage,
            snapshot,
            found,
            modules,
            notes,
            minidump,
            at: Instant::now(),
            when,
        }
    }

    fn unwound(&self, state: &State, ended: &Ended) -> Option<Captured> {
        let explained = ended.requested || ended.gpu || ended.oom || state.oom_kills > 0;
        let failed =
            ended.code.is_some_and(|code| code != 0) || ended.signal == Some(libc::SIGABRT);
        if explained || !failed {
            return None;
        }
        let panics = self.host.panics();
        let last = panics.last()?;
        let gone = state.alive.unwrap_or_default();
        let fatal = |panic: &&Panicked| {
            panic.tid == last.tid && gone.saturating_sub(panic.at) <= RELATED_WITHIN
        };
        let panic = panics.iter().find(fatal)?;
        Some(self.capture(state, Lead::Panic(panic), false))
    }

    fn bystander(
        &self,
        cause: Option<&Panicked>,
        when: Duration,
        before: Duration,
    ) -> Option<String> {
        let near = |panic: &Panicked| {
            cause.is_none_or(|cause| cause.tid != panic.tid)
                && when.saturating_sub(panic.at) <= before
                && panic.at.saturating_sub(when) <= RELATED_WITHIN
        };
        let panics = self.host.panics();
        panics
            .iter()
            .rev()
            .find(|panic| near(panic))
            .map(remembered)
    }

    pub fn interrupted(&self, code: i32) -> Option<bool> {
        let stage = self.host.stage();
        if staged(stage) != Stage::Shutdown {
            return None;
        }
        Some(stage == external::Stage::Interrupted && matches!(code, 130 | 143))
    }

    pub fn exiting(&self) -> bool {
        staged(self.host.stage()) == Stage::Shutdown
    }

    fn drain(&self, state: &mut State, running: bool) -> bool {
        let mut captured = false;
        for index in 0..self.host.claimed() {
            let Some(event) = self.host.event(index).filter(|_| !state.handled[index]) else {
                continue;
            };
            state.handled[index] = true;
            if state
                .primary
                .as_ref()
                .is_some_and(|primary| primary.at.elapsed() < RELATED_WITHIN || closes(primary, &event))
            {
                state.related.push(named(&event));
                self.host.serve(index);
                continue;
            }
            let taken = self.capture(state, Lead::Event(index, &event), running);
            if let Some(before) = state.primary.replace(taken) {
                state.related.extend(before.event.as_ref().map(named));
                forget(before);
            }
            captured = true;
        }
        captured
    }

    pub fn serve(&self, wait: Duration) -> bool {
        let seen = self.state().seen;
        let published = self.host.wait(seen, wait);
        let mut state = self.state();
        state.seen = published;
        self.sample(&mut state);
        self.drain(&mut state, true)
    }

    pub fn hang(&self, gpu: bool) -> bool {
        let mut state = self.state();
        let pid = self.pid(&state);
        if state.primary.is_some() || pid == 0 || !process::alive(pid, state.born) {
            return false;
        }
        let taken = self.capture(&state, Lead::Hang(gpu), true);
        if let Some(before) = state.hang.replace(taken) {
            forget(before);
        }
        true
    }

    pub fn overdue(&self, stalled: Option<bool>) {
        if !self.host.overdue() {
            return;
        }
        let mut state = self.state();
        if state.primary.is_none() && state.hang.is_none() && state.overdue.is_none() {
            let mut taken = self.capture(&state, Lead::Hang(stalled.unwrap_or(false)), true);
            if stalled.is_some() {
                taken.stage = external::Stage::Running;
            }
            state.overdue = Some(taken);
        }
        drop(state);
        self.host.answer_overdue();
    }

    pub fn stopped(&self, stall: &Stall) -> bool {
        let mut state = self.state();
        let pid = self.pid(&state);
        if state.stops.len() == STOPS || state.primary.is_some() || !process::alive(pid, state.born) {
            return false;
        }
        let taken = self.capture(&state, Lead::Hang(stall.gpu), true);
        let (order, walks) = selected(&taken.snapshot, &taken.modules, Some(Hang::Cpu), &taken.found);
        let threads = order.into_iter().zip(&walks).take(STOP_THREADS).map(|(index, walk)| {
            let thread = &taken.snapshot.threads[index];
            stop_line(&format!("{} {} {}:", thread.name, thread.tid, waiting(thread)), &walk.frames)
        });
        let head = format!(
            "no frame for {} s in {:?}, {} s into the session",
            stall.ms / 1000,
            stall.phase,
            stall.at_ms / 1000
        );
        let lines: Vec<String> = std::iter::once(head)
            .chain(taken.found.lines.iter().cloned())
            .chain(threads)
            .collect();
        for line in &lines {
            tracing::warn!("{line}");
        }
        state.stops.push(lines);
        forget(taken);
        true
    }

    pub fn resumed(&self, after: Duration) {
        let line = format!("frames came back {} s after they stopped", after.as_secs());
        tracing::warn!("{line}");
        if let Some(stop) = self.state().stops.last_mut() {
            stop.push(line);
        }
    }

    pub fn stops(&self) -> Vec<String> {
        self.state().stops.concat()
    }

    pub fn recovered(&self) {
        if let Some(hang) = self.state().hang.take() {
            forget(hang);
        }
    }

    fn related(&self, state: &State) -> Vec<String> {
        let fast = self.options.fast_simulation;
        let setting = fast.then(|| "Fast Simulation".to_owned());
        state.related.iter().cloned().chain(setting).collect()
    }

    fn build_id(&self) -> String {
        File::of(&self.options.exe)
            .map(|file| {
                file.build_id()
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect()
            })
            .unwrap_or_default()
    }

    fn analysed(&self, captured: &Captured, state: &State, ended: &Ended) -> (Crash, String) {
        let snapshot = &captured.snapshot;
        let modules = &captured.modules;
        let regions = process::regions(&snapshot.maps);
        let source = source_of(captured);
        let gpu_wait = captured.gpu
            || captured
                .event
                .as_ref()
                .is_some_and(|event| event.watchdog == Watchdog::GpuWait);
        let hang = matches!(source, Source::Supervisor | Source::TitleWatchdog)
            .then_some(if gpu_wait || ended.gpu { Hang::Gpu } else { Hang::Cpu });
        let (order, mut walks) = selected(snapshot, modules, hang, &captured.found);
        let aborted = captured
            .event
            .as_ref()
            .is_some_and(|event| event.source == external::Source::Signal);
        let raised = captured
            .panic
            .as_ref()
            .filter(|_| aborted)
            .and_then(|panic| raised(modules, snapshot, panic));
        if let Some((tid, walked)) = raised
            && let Some(at) = order
                .iter()
                .position(|&index| snapshot.threads[index].tid == tid)
        {
            walks[at] = walked;
        }
        lines(modules, &mut walks);
        let kept: Vec<(usize, Walked)> = order.into_iter().zip(walks).collect();
        let first: Vec<Frame> = kept
            .first()
            .map(|(_, walked)| {
                walked
                    .frames
                    .iter()
                    .map(|placed| placed.frame.clone())
                    .collect()
            })
            .unwrap_or_default();
        let origin = safe::culprit(&first).map_or(Origin::Unknown, |frame| frame.origin);
        let stage = staged(captured.stage);
        let kind = safe::classify(&Evidence {
            source,
            stage,
            origin,
            gpu_wait,
            gpu: ended.gpu,
            oom: ended.oom || state.oom_kills > 0,
            requested: ended.requested,
            code: ended.code,
            signal: ended.signal,
        });
        let exception = captured
            .event
            .as_ref()
            .map(|event| exception(&regions, modules, event, captured.panic.as_ref()));
        let shown: Vec<Thread> = kept
            .iter()
            .enumerate()
            .map(|(position, (index, walked))| {
                let thread = &snapshot.threads[*index];
                let most = if position == 0 { FRAMES } else { OTHER_FRAMES };
                Thread {
                    name: safe::label(&thread.name),
                    crashed: thread.crashed,
                    state: captured.found.state(*index, waiting(thread)),
                    frames: walked
                        .frames
                        .iter()
                        .take(most)
                        .chain(
                            walked
                                .frames
                                .iter()
                                .skip(most)
                                .filter(|placed| placed.frame.origin == Origin::Title)
                                .take(TITLE_FRAMES),
                        )
                        .map(|placed| placed.frame.clone())
                        .collect(),
                    end: if walked.frames.len() > most {
                        "cut".to_owned()
                    } else {
                        walked.end.to_owned()
                    },
                }
            })
            .collect();
        let mut listed: Vec<Module> = Vec::new();
        for placed in kept.iter().flat_map(|(_, walked)| &walked.frames) {
            let Some(module) = modules
                .at(placed.lookup)
                .filter(|module| !listed.iter().any(|known| known.name == module.name))
            else {
                continue;
            };
            listed.push(Module {
                name: module.name.clone(),
                origin: module.origin,
                build_id: if module.origin == Origin::Mod {
                    String::new()
                } else {
                    module.build_id()
                },
            });
        }
        let before = if captured.event.is_some() {
            RELATED_WITHIN
        } else {
            STALLED_WITHIN
        };
        let mut related = self.related(state);
        related.extend(self.bystander(captured.panic.as_ref(), captured.when, before));
        related.extend(captured.event.as_ref().and_then(|event| {
            nearby_mapping(&regions, event.address, event.operation)
        }));
        related.extend(captured.found.lines.iter().cloned());
        related.extend(captured.notes.iter().cloned());
        let crash = Crash {
            kind,
            signature: safe::signature(
                kind,
                exception
                    .as_ref()
                    .map_or("hang", |exception| exception.name.as_str()),
                &first,
            ),
            stage,
            source,
            exception,
            subsystem: safe::subsystem(&first),
            build_id: modules
                .pengvin()
                .map(modules::Module::build_id)
                .filter(|id| !id.is_empty())
                .unwrap_or_else(|| self.build_id()),
            threads: shown,
            modules: listed,
            memory: Some(memory(snapshot, state.oom_kills)),
            related,
            mod_faults: self.host.mod_faults(),
            capture: Capture {
                live: snapshot.live,
                threads: snapshot.threads.len().min(usize::from(u16::MAX)) as u16,
                answered: snapshot.answered.min(usize::from(u16::MAX)) as u16,
                walked: kept
                    .iter()
                    .filter(|(_, walked)| walked.frames.len() > 1)
                    .count() as u16,
                minidump: captured.minidump.is_some(),
                millis: snapshot.millis,
            },
        };
        let detail = told(captured, &crash, &kept);
        (crash, detail)
    }

    pub fn finish(&self, ended: &Ended) -> Report {
        let mut state = self.state();
        self.sample(&mut state);
        self.drain(&mut state, false);
        let captured = state.primary.take().or_else(|| state.hang.take());
        let captured = captured.or_else(|| self.unwound(&state, ended));
        let closed = ended.requested || ended.code == Some(0);
        let captured = match state.overdue.take() {
            Some(overdue) if captured.is_none() && !closed => Some(overdue),
            overdue => {
                overdue.into_iter().for_each(forget);
                captured
            }
        };
        if let Some(captured) = captured {
            for line in &captured.found.lines {
                tracing::warn!("The title stood still, {line}");
            }
            let (crash, detail) = self.analysed(&captured, &state, ended);
            return Report {
                kind: crash.kind,
                crash: Some(crash),
                minidump: captured.minidump,
                detail,
            };
        }
        let oom = ended.oom || state.oom_kills > 0;
        let stage = self
            .host
            .title()
            .map_or(Stage::Unknown, |_| staged(self.host.stage()));
        let kind = safe::classify(&Evidence {
            stage,
            gpu: ended.gpu,
            oom,
            requested: ended.requested,
            code: ended.code,
            signal: ended.signal,
            ..Evidence::default()
        });
        let mod_faults = self.host.mod_faults();
        if kind == Kind::Requested && mod_faults == 0 {
            return Report {
                kind,
                ..Report::default()
            };
        }
        let memory = Memory {
            oom_kills: state.oom_kills,
            ..Memory::default()
        };
        let subsystem = match (kind, self.host.stage()) {
            (Kind::ShutdownFailure, external::Stage::Suspending) => "suspend",
            (Kind::ShutdownFailure, external::Stage::SavePending) => "save",
            (Kind::ShutdownFailure, external::Stage::RelaunchFailed) => "relaunch",
            _ => "",
        };
        let signature = safe::signature(kind, "", &[]);
        let mut related = self.related(&state);
        related.extend(self.bystander(None, state.alive.unwrap_or_default(), RELATED_WITHIN));
        let crash = Crash {
            kind,
            signature,
            stage,
            subsystem: subsystem.to_owned(),
            build_id: self.build_id(),
            memory: Some(memory),
            mod_faults,
            related,
            ..Crash::default()
        };
        Report {
            kind,
            crash: Some(crash),
            minidump: None,
            detail: String::new(),
        }
    }
}
