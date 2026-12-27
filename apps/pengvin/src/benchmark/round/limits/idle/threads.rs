use std::fs::File;
use std::io::Read as _;
use std::os::fd::{FromRawFd as _, OwnedFd};

use serde::{Deserialize, Serialize};

const COUNTED: usize = 32;
const TOLD: usize = 8;
const CYCLES: u64 = 0;
const INSTRUCTIONS: u64 = 1;
const USER_ONLY: u64 = 1 << 5 | 1 << 6;
const CLOSE_ON_EXEC: libc::c_ulong = 8;

#[repr(C)]
#[derive(Default)]
struct Asked {
    kind: u32,
    size: u32,
    config: u64,
    period: u64,
    sample: u64,
    format: u64,
    flags: u64,
    wakeup: u32,
    breakpoint: u32,
    extra: u64,
}

struct Counter(File);

#[derive(Clone, Copy)]
struct Ran {
    ran_ns: u64,
    queued_ns: u64,
}

struct One {
    id: i32,
    ran: Ran,
    counters: Option<[(Counter, u64); 2]>,
}

pub(super) struct Before(Vec<One>);

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Thread {
    pub name: String,
    pub ran_ns: u64,
    pub queued_ns: u64,
    pub cycles: Option<u64>,
    pub instructions: Option<u64>,
}

impl Counter {
    fn open(thread: i32, config: u64) -> Option<Self> {
        let asked = Asked { size: size_of::<Asked>() as u32, config, flags: USER_ONLY, ..Asked::default() };
        let fd = unsafe { libc::syscall(libc::SYS_perf_event_open, &asked, thread, -1, -1, CLOSE_ON_EXEC) };
        let fd = i32::try_from(fd).ok().filter(|&fd| fd >= 0)?;
        Some(Self(unsafe { OwnedFd::from_raw_fd(fd) }.into()))
    }

    fn read(&self) -> Option<u64> {
        let mut value = [0; 8];
        (&self.0).read_exact(&mut value).ok()?;
        Some(u64::from_ne_bytes(value))
    }
}

fn ran(thread: i32) -> Option<Ran> {
    let text = std::fs::read_to_string(format!("/proc/self/task/{thread}/schedstat")).ok()?;
    let mut words = text.split_whitespace().map(str::parse);
    Some(Ran { ran_ns: words.next()?.ok()?, queued_ns: words.next()?.ok()? })
}

impl Before {
    pub(super) fn now() -> Option<Self> {
        let mut all: Vec<One> = std::fs::read_dir("/proc/self/task").ok()?.flatten()
            .filter_map(|thread| thread.file_name().to_str()?.parse().ok())
            .filter_map(|id| Some(One { id, ran: ran(id)?, counters: None }))
            .collect();
        all.sort_unstable_by_key(|one| std::cmp::Reverse(one.ran.ran_ns));
        for one in all.iter_mut().take(COUNTED) {
            one.counters = [CYCLES, INSTRUCTIONS].map(|config| {
                let counter = Counter::open(one.id, config)?;
                let from = counter.read()?;
                Some((counter, from))
            }).into_iter().collect::<Option<Vec<_>>>().and_then(|both| both.try_into().ok());
        }
        for one in &mut all {
            one.ran = ran(one.id).unwrap_or(one.ran);
        }
        Some(Self(all))
    }

    pub(super) fn busiest(self) -> Vec<Thread> {
        let mut out: Vec<(One, Ran)> = self.0.into_iter().filter_map(|one| {
            let now = ran(one.id)?;
            let since = Ran {
                ran_ns: now.ran_ns.checked_sub(one.ran.ran_ns)?,
                queued_ns: now.queued_ns.saturating_sub(one.ran.queued_ns),
            };
            Some((one, since))
        }).collect();
        out.sort_unstable_by_key(|(_, since)| std::cmp::Reverse(since.ran_ns));
        out.truncate(TOLD);
        out.into_iter().map(|(one, Ran { ran_ns, queued_ns })| {
            let name = std::fs::read_to_string(format!("/proc/self/task/{}/comm", one.id)).unwrap_or_default();
            let counted = one.counters.as_ref().map(|both| both.each_ref().map(|(counter, from)| counter.read().and_then(|now| now.checked_sub(*from))));
            let [cycles, instructions] = counted.unwrap_or_default();
            Thread { name: name.trim().to_owned(), ran_ns, queued_ns, cycles, instructions }
        }).collect()
    }
}

impl Thread {
    pub(super) fn rate(&self) -> Option<f64> {
        let cycles = self.cycles.filter(|&cycles| cycles != 0)?;
        Some(self.instructions? as f64 / cycles as f64)
    }
}
