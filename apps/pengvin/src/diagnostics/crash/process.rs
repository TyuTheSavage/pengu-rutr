use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use pengvin_linux::crash::external::{Host, Reported};
use pengvin_linux::thread::collect::{Registers, Syscall, parse_syscall};

const PAGE: u64 = 4096;
const CRASHED_STACK: u64 = 256 << 10;
const OTHER_STACK: u64 = 64 << 10;
const ALL_STACKS: u64 = 24 << 20;
const CODE: u64 = 128;
const ANSWER_WITHIN: Duration = Duration::from_millis(150);

#[derive(Clone, Debug, Default)]
pub struct Region {
    pub start: u64,
    pub end: u64,
    pub read: bool,
    pub write: bool,
    pub execute: bool,
    pub shared: bool,
    pub offset: u64,
    pub path: String,
}

pub fn regions(maps: &str) -> Vec<Region> {
    let region = |line: &str| {
        let mut fields = line.splitn(6, ' ');
        let (range, perms, offset) = (fields.next()?, fields.next()?.as_bytes(), fields.next()?);
        let path = fields
            .nth(2)
            .unwrap_or_default()
            .trim()
            .trim_end_matches(" (deleted)");
        let (start, end) = range.split_once('-')?;
        Some(Region {
            start: u64::from_str_radix(start, 16).ok()?,
            end: u64::from_str_radix(end, 16).ok()?,
            read: perms.first() == Some(&b'r'),
            write: perms.get(1) == Some(&b'w'),
            execute: perms.get(2) == Some(&b'x'),
            shared: perms.get(3) == Some(&b's'),
            offset: u64::from_str_radix(offset, 16).ok()?,
            path: path.to_owned(),
        })
    };
    maps.lines().filter_map(region).collect()
}

pub fn within(regions: &[Region], at: u64) -> Option<&Region> {
    let found = regions
        .partition_point(|region| region.start <= at)
        .checked_sub(1)?;
    regions.get(found).filter(|region| at < region.end)
}

fn file(pid: i32, name: &str) -> Option<String> {
    std::fs::read_to_string(format!("/proc/{pid}/{name}")).ok()
}

pub fn maps(pid: i32) -> Option<String> {
    file(pid, "maps").filter(|maps| !maps.is_empty())
}

fn stat(pid: i32) -> Option<(String, u64)> {
    let stat = file(pid, "stat")?;
    let mut fields = stat.rsplit_once(')')?.1.split_whitespace();
    let state = fields.next()?.to_owned();
    Some((state, fields.nth(18)?.parse().ok()?))
}

pub fn born(pid: i32) -> Option<u64> {
    stat(pid).map(|(_, born)| born)
}

pub fn alive(pid: i32, born: Option<u64>) -> bool {
    stat(pid).is_some_and(|(state, started)| {
        state != "Z" && state != "X" && born.is_none_or(|born| born == started)
    })
}

fn tasks(pid: i32) -> Vec<i32> {
    let mut tids: Vec<i32> = std::fs::read_dir(format!("/proc/{pid}/task"))
        .into_iter()
        .flatten()
        .filter_map(|entry| entry.ok()?.file_name().to_str()?.parse().ok())
        .collect();
    tids.sort_unstable();
    tids
}

pub fn read(pid: i32, from: u64, len: u64) -> Vec<u8> {
    let mut out = vec![0u8; len as usize];
    let mut remote = Vec::new();
    let (mut at, end) = (from, from.saturating_add(len));
    while at < end {
        let next = (at / PAGE + 1).saturating_mul(PAGE).min(end);
        remote.push(libc::iovec {
            iov_base: at as *mut libc::c_void,
            iov_len: (next - at) as usize,
        });
        at = next;
    }
    let mut done = 0usize;
    for batch in remote.chunks(libc::UIO_MAXIOV as usize) {
        let asked: usize = batch.iter().map(|part| part.iov_len).sum();
        let local = libc::iovec {
            iov_base: out[done..].as_mut_ptr().cast(),
            iov_len: asked,
        };
        let got = unsafe {
            libc::process_vm_readv(
                pid,
                &local,
                1,
                batch.as_ptr(),
                batch.len() as libc::c_ulong,
                0,
            )
        };
        done += got.max(0) as usize;
        if got < 0 || got as usize != asked {
            break;
        }
    }
    out.truncate(done);
    out
}

pub struct Memory(File);

impl Memory {
    pub fn of(pid: i32) -> Option<Self> {
        File::open(format!("/proc/{pid}/mem")).ok().map(Self)
    }

    fn bytes<const N: usize>(&self, at: u64, offset: u64) -> Option<[u8; N]> {
        let mut bytes = [0u8; N];
        self.0
            .read_exact_at(&mut bytes, at.wrapping_add(offset))
            .ok()?;
        Some(bytes)
    }

    pub fn u32(&self, at: u64, offset: u64) -> Option<u32> {
        self.bytes(at, offset).map(u32::from_le_bytes)
    }

    pub fn u64(&self, at: u64, offset: u64) -> Option<u64> {
        self.bytes(at, offset).map(u64::from_le_bytes)
    }
}

#[derive(Clone, Debug)]
pub struct Seen {
    pub tid: i32,
    pub name: String,
    pub registers: Option<Registers>,
    pub flags: u64,
    pub blocked: Option<Syscall>,
    pub stack: Vec<u8>,
    pub crashed: bool,
}

#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    pub pid: i32,
    pub at: u64,
    pub live: bool,
    pub millis: u32,
    pub maps: String,
    pub status: String,
    pub pressure: String,
    pub threads: Vec<Seen>,
    pub answered: usize,
    pub images: Vec<(u64, PathBuf)>,
    pub code: Option<(u64, Vec<u8>)>,
}

fn stack(pid: i32, regions: &[Region], from: u64, most: u64) -> Vec<u8> {
    let end = within(regions, from).map_or(from.saturating_add(PAGE), |region| region.end);
    read(pid, from, end.saturating_sub(from).min(most))
}

pub fn capture(
    host: &Host,
    pid: i32,
    live: bool,
    event: Option<&Reported>,
    saved: impl FnOnce() -> Option<(u64, Vec<u8>)>,
    kept: Option<&str>,
) -> Snapshot {
    let started = Instant::now();
    let crashed = event.map(|event| event.tid);
    let given = event.and_then(|event| event.registers.map(|registers| (event.tid, registers)));
    let tids = if live { tasks(pid) } else { Vec::new() };
    let asked: Vec<i32> = tids
        .iter()
        .copied()
        .filter(|&tid| given.is_none_or(|(crashed, _)| crashed != tid))
        .collect();
    let waits: Vec<Option<Syscall>> = tids
        .iter()
        .map(|&tid| {
            file(pid, &format!("task/{tid}/syscall"))
                .filter(|_| crashed != Some(tid))
                .and_then(|text| parse_syscall(&text))
        })
        .collect();
    let answers = if live {
        host.snapshot(&asked, ANSWER_WITHIN)
    } else {
        Vec::new()
    };
    let maps = live
        .then_some(pid)
        .and_then(maps)
        .or_else(|| kept.map(str::to_owned))
        .unwrap_or_default();
    let regions = regions(&maps);
    let others = OTHER_STACK.min(ALL_STACKS / tids.len().max(1) as u64);
    let mut threads: Vec<Seen> = tids
        .iter()
        .zip(waits)
        .map(|(&tid, blocked)| {
            let own = given
                .filter(|&(crashed, _)| crashed == tid)
                .map(|(_, registers)| registers);
            let answered = answers
                .iter()
                .find(|(answered, _)| *answered == tid)
                .map(|&(_, registers)| registers);
            let partial = match blocked {
                Some(Syscall::Blocked { sp, pc, .. }) => {
                    let mut registers = Registers {
                        rip: pc,
                        ..Registers::default()
                    };
                    registers.gpr[4] = sp;
                    Some(registers)
                }
                _ => None,
            };
            let registers = own.or(answered).or(partial);
            let most = if crashed == Some(tid) {
                CRASHED_STACK
            } else {
                others
            };
            Seen {
                tid,
                name: file(pid, &format!("task/{tid}/comm"))
                    .unwrap_or_default()
                    .trim_end()
                    .to_owned(),
                registers,
                flags: event
                    .filter(|_| own.is_some())
                    .map_or(0, |event| event.flags),
                blocked,
                stack: registers
                    .map(|registers| stack(pid, &regions, registers.rsp(), most))
                    .unwrap_or_default(),
                crashed: crashed == Some(tid),
            }
        })
        .collect();
    let code = given
        .filter(|_| live)
        .map(|(_, registers)| registers.rip.saturating_sub(CODE))
        .map(|from| (from, read(pid, from, CODE * 2)))
        .filter(|(_, bytes)| !bytes.is_empty());
    let status = live
        .then_some(pid)
        .and_then(|pid| file(pid, "status"))
        .unwrap_or_default();
    host.release();
    if let Some(event) = event {
        let position = threads.iter().position(|thread| thread.tid == event.tid);
        let lacking = position.is_none_or(|at| threads[at].stack.is_empty());
        if let (true, Some(registers)) = (lacking, event.registers) {
            let skipped = |base: u64| {
                registers
                    .rsp()
                    .checked_sub(base)
                    .filter(|&skipped| skipped < 16)
                    .map(|skipped| skipped as usize)
            };
            let saved = saved()
                .and_then(|(base, bytes)| Some(bytes.get(skipped(base)?..)?.to_vec()))
                .unwrap_or_default();
            match position {
                Some(at) => threads[at].stack = saved,
                None => threads.push(Seen {
                    tid: event.tid,
                    name: String::new(),
                    registers: Some(registers),
                    flags: event.flags,
                    blocked: None,
                    stack: saved,
                    crashed: true,
                }),
            }
        } else if position.is_none() {
            threads.push(Seen {
                tid: event.tid,
                name: String::new(),
                registers: None,
                flags: 0,
                blocked: None,
                stack: Vec::new(),
                crashed: true,
            });
        }
    }
    threads.sort_by_key(|thread| !thread.crashed);
    Snapshot {
        pid,
        at: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
        live,
        millis: started.elapsed().as_millis().min(u128::from(u32::MAX)) as u32,
        maps,
        status,
        pressure: std::fs::read_to_string("/proc/pressure/memory").unwrap_or_default(),
        answered: answers.len(),
        threads,
        images: host.images(),
        code,
    }
}
