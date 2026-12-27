use std::cmp::Reverse;
use std::collections::HashMap;

use pengvin_core::diagnostics::crash::{self as safe, Frame, Origin};
use pengvin_linux::crash::external::Host;
use pengvin_linux::thread::collect::Syscall;
use pengvin_profile::unwind::{RSP, Registers};

use super::modules::{Code, Modules};
use super::process::{self, Seen, Snapshot};
use super::{MAIN_THREAD, placed, queues, traced};
use crate::run::plan::GAME_EXE;

const RBX: usize = 3;
const RBP: usize = 5;
const RSI: usize = 6;
const RDI: usize = 7;
const KEPT: [usize; 8] = [RBX, RBP, RSI, RDI, 12, 13, 14, 15];

const LOCKS: usize = 6;
const WANTED: usize = 7;
const SIGHTINGS: usize = 3;
const LOWEST: u64 = 0x1_0000;
const OBJECT: u64 = 0x1000;
const FUNCTION: usize = 40;
const LINE: usize = 200;

const THREAD_ENTRY: u64 = 0x221_5ea0;
const SECTION_TAKES: [u64; 3] = [0x4b40, 0x1_9ba0, 0xa7_c340];
const SECTION_FREE: u32 = u32::MAX;

#[derive(Clone, Copy)]
enum Role {
    Semaphore,
    Section,
    Jobs(u64),
    Fence,
}

struct Site {
    function: u64,
    at: u64,
    code: &'static [u8],
    role: Role,
}

const SITES: [Site; 7] = [
    Site {
        function: 0x6180,
        at: 0x618e,
        code: &[0x4c, 0x89, 0xc6, 0x48, 0x89, 0xcb],
        role: Role::Semaphore,
    },
    Site {
        function: 0xa7_c340,
        at: 0xa7_c3e0,
        code: &[0x49, 0x89, 0xcd, 0x48, 0x89, 0xf9],
        role: Role::Section,
    },
    Site {
        function: 0x509_8940,
        at: 0x509_897e,
        code: &[0x48, 0x8b, 0x41, 0x50, 0x48, 0x89, 0xce],
        role: Role::Jobs(0x48),
    },
    Site {
        function: 0x5d_f600,
        at: 0x5d_f62c,
        code: &[
            0x48, 0x01, 0xc6, 0xb9, 0x00, 0x00, 0x00, 0x80, 0xf0, 0x0f, 0xc1, 0x0e,
        ],
        role: Role::Jobs(0),
    },
    Site {
        function: 0x55a_f8e0,
        at: 0x55a_f91a,
        code: &[0x48, 0x89, 0xce, 0xf0, 0x0f, 0xc1, 0x41, 0x10],
        role: Role::Jobs(0x10),
    },
    Site {
        function: 0x69_8360,
        at: 0x69_8374,
        code: &[
            0x48, 0x89, 0xce, 0xf0, 0x0f, 0xc1, 0x81, 0xd0, 0x09, 0x00, 0x00,
        ],
        role: Role::Jobs(0x9d0),
    },
    Site {
        function: 0x4fb_0ad0,
        at: 0x4fb_0ae0,
        code: &[
            0x48, 0x8b, 0x01, 0x44, 0x89, 0xcb, 0x4d, 0x89, 0xc7, 0x48, 0x89, 0xd6,
        ],
        role: Role::Fence,
    },
];

struct Step {
    registers: Registers,
    frame: Frame,
}

impl Step {
    fn start(&self) -> u64 {
        self.frame
            .offset
            .saturating_sub(u64::from(self.frame.function_offset))
    }

    fn title(&self) -> Option<u64> {
        (self.frame.module == GAME_EXE).then(|| self.start())
    }

    fn told(&self) -> String {
        let frame = &self.frame;
        if self.title().is_some() {
            return format!("title+{:#x}", frame.offset);
        }
        if frame.function.is_empty() {
            return format!("{}+{:#x}", frame.module, frame.offset);
        }
        let name = safe::generic(&frame.function);
        name.get(name.len().saturating_sub(FUNCTION)..)
            .unwrap_or_default()
            .to_owned()
    }
}

struct Trace {
    steps: Vec<Step>,
    whole: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Section,
    Windows,
    Slim,
    Mutex,
    ReadWrite,
    Once,
    Semaphore,
    Jobs,
}

impl Kind {
    fn label(self) -> &'static str {
        match self {
            Self::Semaphore => "semaphore",
            Self::Jobs => "jobs",
            _ => "lock",
        }
    }

    fn told(self) -> &'static str {
        match self {
            Self::Section => "a critical section of the title",
            Self::Windows => "a Windows critical section",
            Self::Slim => "a slim lock",
            Self::Mutex => "a mutex of PengVIn's",
            Self::ReadWrite => "a read-write lock of PengVIn's",
            Self::Once => "a value one thread of PengVIn's makes",
            Self::Semaphore => "a semaphore of the title",
            Self::Jobs => "jobs of the title",
        }
    }
}

struct Asked {
    kind: Kind,
    word: u64,
    object: u64,
    by: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Owner {
    Thread(usize),
    Ended(u32),
    Nobody,
    Unknown,
}

struct Lock {
    kind: Kind,
    word: u64,
    names: Vec<(u64, bool)>,
    askers: Vec<(String, u64)>,
    waiters: Vec<usize>,
    owner: Owner,
    detail: String,
    seen: Vec<Sighting>,
}

impl Lock {
    fn owners(&self) -> Vec<usize> {
        match self.owner {
            Owner::Thread(thread) => vec![thread],
            Owner::Ended(_) | Owner::Nobody => Vec::new(),
            Owner::Unknown => self.seen.iter().map(|sighting| sighting.thread).collect(),
        }
    }
}

struct Sighting {
    thread: usize,
    depth: usize,
    exact: bool,
    same: bool,
    live: bool,
}

impl Sighting {
    fn rank(&self) -> (bool, bool, bool) {
        (!self.exact, !self.same, !self.live)
    }
}

#[derive(Default)]
pub struct Found {
    pub lines: Vec<String>,
    pub wanted: Vec<usize>,
    pub polls: bool,
    notes: HashMap<usize, Vec<String>>,
}

impl Found {
    pub fn state(&self, thread: usize, waiting: String) -> String {
        let notes = self.notes.get(&thread).into_iter().flatten();
        let mut told = waiting;
        for note in notes {
            let longer = if told.is_empty() { note.clone() } else { format!("{told}, {note}") };
            if !safe::label(&longer).is_empty() {
                told = longer;
            }
        }
        told
    }

    fn note(&mut self, thread: usize, text: String) {
        self.notes.entry(thread).or_default().push(text);
    }

    fn want(&mut self, thread: usize) {
        if self.wanted.len() < WANTED && !self.wanted.contains(&thread) {
            self.wanted.push(thread);
        }
    }
}

fn known(modules: &Modules, step: &Step) -> Option<Role> {
    let function = step.title()?;
    let site = SITES.iter().find(|site| site.function == function)?;
    let module = modules.at(step.registers.rip.wrapping_sub(1))?;
    let Code::Title(frames) = &module.code else {
        return None;
    };
    frames
        .instruction(module.start + site.at)?
        .starts_with(site.code)
        .then_some(site.role)
}

fn trace(modules: &Modules, thread: &Seen) -> Trace {
    let Some(found) = traced(modules, thread) else {
        return Trace {
            steps: Vec::new(),
            whole: false,
        };
    };
    let steps = found
        .frames
        .iter()
        .enumerate()
        .map(|(index, &registers)| Step {
            registers,
            frame: placed(modules, registers.rip, index == 0).frame,
        })
        .collect();
    Trace {
        steps,
        whole: found.end.is_empty(),
    }
}

fn ours(thread: &Seen, steps: &[Step]) -> Option<Asked> {
    let asleep = matches!(thread.blocked, Some(Syscall::Blocked { nr: Some(nr), .. }) if nr == libc::SYS_futex as u64);
    if !asleep {
        return None;
    }
    let at = steps.iter().position(|step| {
        step.frame.origin == Origin::Pengvin && !step.frame.function.contains("futex::wait")
    })?;
    let near = |step: &Step| matches!(step.frame.origin, Origin::Library | Origin::Pengvin);
    if !steps[..at].iter().all(near) {
        return None;
    }
    let function = steps[at].frame.function.as_str();
    let futex = steps[0].registers.gpr[RDI];
    let (kind, word) = if function.contains("EnterCriticalSection") {
        (Kind::Windows, futex.saturating_sub(24))
    } else if function.contains("AcquireSRWLock") {
        (Kind::Slim, futex & !7)
    } else if function.contains("Mutex>::lock_contended") {
        (Kind::Mutex, futex)
    } else if function.contains("futex::RwLock>::") {
        (Kind::ReadWrite, futex)
    } else if function.contains("futex::Once>::") {
        (Kind::Once, futex)
    } else {
        return None;
    };
    Some(Asked {
        kind,
        word,
        object: word,
        by: at + 1,
    })
}

fn asked(modules: &Modules, thread: &Seen, steps: &[Step]) -> Option<Asked> {
    if let Some(asked) = ours(thread, steps) {
        return Some(asked);
    }
    let first = steps.iter().position(|step| step.title().is_some())?;
    let title = |at: usize| steps.get(at).and_then(Step::title);
    for at in first..steps.len().min(first + 4) {
        let Some(role) = known(modules, &steps[at]) else {
            continue;
        };
        let registers = &steps[at].registers;
        return match role {
            Role::Semaphore => {
                let word = registers.gpr[RBX];
                let section = steps
                    .get(at + 1)
                    .is_some_and(|step| matches!(known(modules, step), Some(Role::Section)));
                if section {
                    let takes = (at + 1..steps.len())
                        .take_while(|&at| {
                            title(at).is_some_and(|start| SECTION_TAKES.contains(&start))
                        })
                        .count();
                    let word = word.saturating_sub(8);
                    return Some(Asked {
                        kind: Kind::Section,
                        word,
                        object: word,
                        by: at + 1 + takes,
                    });
                }
                let idle = title(at + 2) == Some(THREAD_ENTRY);
                (!idle).then_some(Asked {
                    kind: Kind::Semaphore,
                    word,
                    object: word,
                    by: at + 1,
                })
            }
            Role::Jobs(offset) => {
                let object = registers.gpr[RSI];
                Some(Asked {
                    kind: Kind::Jobs,
                    word: object.wrapping_add(offset),
                    object,
                    by: at + 1,
                })
            }
            Role::Section | Role::Fence => None,
        };
    }
    None
}

fn read(pid: i32, at: u64) -> Option<u64> {
    let bytes = process::read(pid, at, 8);
    Some(u64::from_le_bytes(bytes.try_into().ok()?))
}

fn owned(pid: i32, kind: Kind, word: u64, threads: &[Seen]) -> (Owner, String) {
    let high = |value: u64| (value >> 32) as u32;
    let by = |tid: u32, depth: u32| {
        let thread = threads.iter().position(|thread| thread.tid as u32 == tid);
        let owner = thread.map_or(Owner::Ended(tid), Owner::Thread);
        (owner, format!("{depth} deep"))
    };
    let state = |at: u64| read(pid, word.wrapping_add(at));
    let known = match kind {
        Kind::Section => state(0).map(|owner| match high(owner) {
            SECTION_FREE => (Owner::Nobody, String::new()),
            tid => by(tid, state(16).unwrap_or_default() as u32),
        }),
        Kind::Windows => state(16).map(|owner| match owner as u32 {
            0 => (Owner::Nobody, String::new()),
            tid => by(tid, high(state(8).unwrap_or_default())),
        }),
        Kind::Semaphore => {
            state(0).map(|count| (Owner::Unknown, format!("count {}", high(count) as i32)))
        }
        Kind::Jobs => state(0).map(|left| {
            (
                Owner::Unknown,
                format!("{} left", left as u32 & 0x7fff_ffff),
            )
        }),
        Kind::Slim | Kind::Mutex | Kind::ReadWrite | Kind::Once => None,
    };
    known.unwrap_or((Owner::Unknown, String::new()))
}

fn names(asked: &Asked, steps: &[Step]) -> Vec<(u64, bool)> {
    let mut names = vec![(asked.word, true)];
    if asked.object != asked.word && asked.object >= LOWEST {
        names.push((asked.object, true));
    }
    if let Some(step) = steps.get(asked.by) {
        for value in KEPT.map(|register| step.registers.gpr[register]) {
            let around = value >= LOWEST && value < asked.word && asked.word - value <= OBJECT;
            if around && !names.iter().any(|&(known, _)| known == value) {
                names.push((value, false));
            }
        }
    }
    names
}

fn gathered(
    modules: &Modules,
    pid: i32,
    threads: &[Seen],
    traces: &[Trace],
) -> (Vec<Lock>, Vec<Option<usize>>) {
    let mut locks: Vec<Lock> = Vec::new();
    let mut waits = vec![None; threads.len()];
    let mut order: Vec<usize> = (0..threads.len()).collect();
    order.sort_by_key(|&thread| threads[thread].name != MAIN_THREAD);
    for thread in order {
        let steps = &traces[thread].steps;
        let Some(asked) =
            asked(modules, &threads[thread], steps).filter(|asked| asked.word >= LOWEST)
        else {
            continue;
        };
        let same = |lock: &Lock| lock.kind == asked.kind && lock.word == asked.word;
        let index = locks.iter().position(same).unwrap_or_else(|| {
            let (owner, detail) = owned(pid, asked.kind, asked.word, threads);
            locks.push(Lock {
                kind: asked.kind,
                word: asked.word,
                names: Vec::new(),
                askers: Vec::new(),
                waiters: Vec::new(),
                owner,
                detail,
                seen: Vec::new(),
            });
            locks.len() - 1
        });
        let lock = &mut locks[index];
        for name in names(&asked, steps) {
            if !lock.names.contains(&name) {
                lock.names.push(name);
            }
        }
        if let Some(step) = steps.get(asked.by) {
            lock.askers.push((step.frame.module.clone(), step.start()));
        }
        lock.waiters.push(thread);
        waits[thread] = Some(index);
    }
    (locks, waits)
}

fn sighted(threads: &[Seen], traces: &[Trace], locks: &mut [Lock]) {
    let mut targets: HashMap<u64, Vec<(usize, bool)>> = HashMap::new();
    for (index, lock) in locks
        .iter()
        .enumerate()
        .filter(|(_, lock)| lock.owner == Owner::Unknown)
    {
        for &(value, exact) in &lock.names {
            targets.entry(value).or_default().push((index, exact));
        }
    }
    if targets.is_empty() {
        return;
    }
    let mut note = |thread: usize, value: u64, depth: usize, live: bool| {
        for &(index, exact) in targets.get(&value).into_iter().flatten() {
            let lock = &mut locks[index];
            let Some(step) = traces[thread].steps.get(depth) else {
                continue;
            };
            if lock.waiters.contains(&thread) {
                continue;
            }
            let same = lock
                .askers
                .iter()
                .any(|(module, start)| *module == step.frame.module && *start == step.start());
            let sighting = Sighting {
                thread,
                depth,
                exact,
                same,
                live,
            };
            match lock.seen.last_mut().filter(|last| last.thread == thread) {
                Some(last) if last.rank() <= sighting.rank() => {}
                Some(last) => *last = sighting,
                None => lock.seen.push(sighting),
            }
        }
    };
    for (thread, Trace { steps, whole }) in traces.iter().enumerate() {
        let (Some(first), Some(last)) = (steps.first(), steps.last()) else {
            continue;
        };
        for (depth, step) in steps.iter().enumerate() {
            for register in KEPT {
                note(thread, step.registers.gpr[register], depth, true);
            }
        }
        let base = first.registers.gpr[RSP];
        let end = if *whole {
            last.registers.gpr[RSP]
        } else {
            u64::MAX
        };
        for (at, word) in (base..end)
            .step_by(8)
            .zip(threads[thread].stack.chunks_exact(8))
        {
            let value = u64::from_le_bytes(word.try_into().unwrap_or_default());
            if targets.contains_key(&value) {
                let depth = steps.partition_point(|step| step.registers.gpr[RSP] <= at);
                note(thread, value, depth.saturating_sub(1), false);
            }
        }
    }
    for lock in locks.iter_mut() {
        let best = lock
            .seen
            .iter()
            .map(|sighting| (!sighting.exact, !sighting.same))
            .min();
        lock.seen
            .retain(|sighting| Some((!sighting.exact, !sighting.same)) == best);
        lock.seen.sort_by_key(|sighting| {
            let running = threads[sighting.thread].blocked == Some(Syscall::Running);
            (!sighting.live, !running)
        });
    }
}

fn ordered(
    threads: &[Seen],
    traces: &[Trace],
    locks: &[Lock],
    waits: &[Option<usize>],
) -> Vec<usize> {
    let title = |thread: &usize| {
        traces[*thread]
            .steps
            .iter()
            .any(|step| step.frame.origin == Origin::Title)
    };
    let mut roots: Vec<usize> = (0..locks.len())
        .filter(|&index| locks[index].waiters.iter().any(title))
        .collect();
    roots.sort_by_key(|&index| {
        let waiters = &locks[index].waiters;
        let main = waiters
            .iter()
            .any(|&thread| threads[thread].name == MAIN_THREAD);
        (!main, Reverse(waiters.len()))
    });
    let mut order = Vec::new();
    for root in roots {
        let mut open = vec![root];
        while let Some(index) = open.pop() {
            if order.contains(&index) {
                continue;
            }
            order.push(index);
            open.extend(
                locks[index]
                    .owners()
                    .into_iter()
                    .rev()
                    .filter_map(|thread| waits[thread]),
            );
        }
    }
    order.truncate(LOCKS);
    order
}

fn told(
    modules: &Modules,
    threads: &[Seen],
    traces: &[Trace],
    lock: &Lock,
    number: usize,
) -> String {
    let mut text = format!("{} {number}: {}", lock.kind.label(), lock.kind.told());
    if let Some(module) = modules.at(lock.word) {
        let name = if module.name == GAME_EXE {
            "title"
        } else {
            module.name.as_str()
        };
        text.push_str(&format!(" at {name}+{:#x}", module.offset(lock.word)));
    }
    if !lock.detail.is_empty() {
        text.push_str(&format!(", {}", lock.detail));
    }
    if let Some(&first) = lock.waiters.first() {
        text.push_str(&format!(", thread {} waits", threads[first].tid));
        let asker = traces[first].steps.iter().find(|step| {
            lock.askers.first().is_some_and(|(module, start)| {
                *module == step.frame.module && *start == step.start()
            })
        });
        if let Some(step) = asker {
            text.push_str(&format!(" in {}", step.told()));
        }
        if lock.waiters.len() > 1 {
            text.push_str(&format!(" and {} more", lock.waiters.len() - 1));
        }
    }
    match lock.owner {
        Owner::Thread(thread) => {
            text.push_str(&format!(", held by thread {}", threads[thread].tid))
        }
        Owner::Ended(tid) => text.push_str(&format!(", held by thread {tid}, which has ended")),
        Owner::Nobody => text.push_str(", held by nobody"),
        Owner::Unknown => match lock.seen.first() {
            None => text.push_str(", no other thread has its address"),
            Some(best) => {
                text.push_str(&format!(
                    ", thread {} has its address",
                    threads[best.thread].tid
                ));
                if let Some(step) = traces[best.thread].steps.get(best.depth) {
                    text.push_str(&format!(" in {}", step.told()));
                }
                if lock.seen.len() > 1 {
                    text.push_str(&format!(" and {} more", lock.seen.len() - 1));
                }
            }
        },
    }
    text
}

fn wrapped(text: &str) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for part in text.split(", ").filter(|part| !part.is_empty()) {
        match lines.last_mut().filter(|line| line.len() + 2 + part.len() <= LINE) {
            Some(line) => {
                line.push_str(", ");
                line.push_str(part);
            }
            None => lines.push(part.chars().take(LINE).collect()),
        }
    }
    lines
}

fn polls(host: &Host, modules: &Modules, traces: &[Trace], found: &mut Found) {
    let polled = host.polled();
    for (thread, trace) in traces.iter().enumerate() {
        let fence = trace
            .steps
            .iter()
            .find(|step| matches!(known(modules, step), Some(Role::Fence)));
        let Some(step) = fence else {
            continue;
        };
        let (address, target) = (step.registers.gpr[RDI], step.registers.gpr[RSI]);
        let state = polled.filter(|polled| polled.address == address && polled.target == target);
        let unsent = state.and_then(|polled| host.unsent(&polled)).unwrap_or_default();
        found.lines.extend(wrapped(&unsent));
        found.note(
            thread,
            match state {
                Some(polled) => format!(
                    "waits for the card to reach {target}: it is at {}, and {} was sent to it",
                    polled.value, polled.submitted
                ),
                None => format!("waits for the card to reach {target}"),
            },
        );
        found.polls = true;
        found.want(thread);
    }
}

fn waited(host: &Host, threads: &[Seen], found: &mut Found) {
    let mut waits = host.waits();
    waits.retain(|wait| wait.since.as_secs() > 0);
    waits.sort_by_key(|wait| Reverse(wait.since));
    for (index, wait) in waits.iter().enumerate() {
        let Some(thread) = threads.iter().position(|thread| thread.tid == wait.tid) else {
            continue;
        };
        let programs: Vec<String> = wait
            .programs
            .iter()
            .filter(|&&program| program != 0)
            .map(|program| format!("{program:08x}"))
            .collect();
        let what = if programs.is_empty() {
            "memory from the driver".to_owned()
        } else {
            format!("shader {}", programs.join(" "))
        };
        found.note(thread, format!("{} s on {what}", wait.since.as_secs()));
        if index == 0 {
            found.want(thread);
        }
    }
}

pub fn find(host: &Host, snapshot: &Snapshot, modules: &Modules) -> Found {
    let threads = &snapshot.threads;
    let traces: Vec<Trace> = threads
        .iter()
        .map(|thread| trace(modules, thread))
        .collect();
    let (mut locks, waits) = gathered(modules, snapshot.pid, threads, &traces);
    sighted(threads, &traces, &mut locks);
    let mut found = Found::default();
    let mut jobs = false;
    polls(host, modules, &traces, &mut found);
    for (number, index) in ordered(threads, &traces, &locks, &waits)
        .into_iter()
        .enumerate()
    {
        let lock = &locks[index];
        jobs |= lock.kind == Kind::Jobs;
        let number = number + 1;
        let name = format!("{} {number}", lock.kind.label());
        let line = told(modules, threads, &traces, lock, number);
        found.lines.push(line.chars().take(LINE).collect());
        let holds = if matches!(lock.owner, Owner::Thread(_)) {
            format!("holds {name}")
        } else {
            format!("has the address of {name}")
        };
        for thread in lock.owners().into_iter().take(SIGHTINGS) {
            found.note(thread, holds.clone());
            found.want(thread);
        }
        for &thread in &lock.waiters {
            found.note(thread, format!("waits for {name}"));
        }
        if let Some(&first) = lock.waiters.first() {
            found.want(first);
        }
    }
    if jobs {
        found.lines.extend(queues::told(snapshot.pid, modules).unwrap_or_default());
    }
    waited(host, threads, &mut found);
    found
}
