use super::modules::{Code, Modules};
use super::process::Memory;
use crate::run::plan::GAME_EXE;

const SITE: u64 = 0x221_c248;
const SITE_CODE: [u8; 7] = [0x4c, 0x8d, 0x3d, 0xb1, 0x3a, 0xfa, 0x04];
const QUEUES: u64 = 0x71b_fd00;
const SHARED: u64 = 2;

const QUEUE: u64 = 0x40;
const RINGS: u64 = 0x8;
const WORKERS: u64 = 0x14;
const HIGHEST: u64 = 0x18;
const WEIGHT: u64 = 0x1c;
const SOURCE: u64 = 0x30;

const PRIORITIES: u32 = 16;
const RING: u64 = 0x6008;
const HEAD: u64 = 0x4;
const JOBS: u64 = 0x2008;
const SLOTS: u32 = 2048;

const CREW: u32 = 16;
const WORKER: u64 = 0x40;
const ACTIVE: u64 = 0x10;
const AWAKE: u32 = 1;
const CALLED: u32 = 2;

pub fn told(pid: i32, modules: &Modules) -> Option<Vec<String>> {
    let (base, end, image) = modules.all().iter().find_map(|module| match &module.code {
        Code::Title(image) if module.name == GAME_EXE => Some((module.start, module.end, image)),
        _ => None,
    })?;
    image
        .instruction(base + SITE)?
        .starts_with(&SITE_CODE)
        .then_some(())?;
    let memory = Memory::of(pid)?;
    (0..SHARED)
        .map(|index| queue(&memory, base, end, index))
        .collect()
}

fn queue(memory: &Memory, base: u64, end: u64, index: u64) -> Option<String> {
    let first = base + QUEUES;
    let at = first + index * QUEUE;
    let rings = memory.u64(at, RINGS)?;
    let mut ready = 0;
    let mut next = None;
    for priority in (0..=memory.u32(at, HIGHEST)?.min(PRIORITIES)).rev() {
        let ring = rings + u64::from(priority) * RING;
        let head = memory.u32(ring, HEAD)?;
        let count = memory.u32(ring, 0)?.wrapping_sub(head);
        if count == 0 || count > SLOTS {
            continue;
        }
        ready += count;
        next = next.or_else(|| {
            let job = memory.u64(ring, JOBS + 8 * u64::from(head % SLOTS))?;
            memory.u64(job, 0).filter(|run| (base..end).contains(run))
        });
    }
    let crew = memory.u64(at, 0)?;
    let count = memory.u32(at, WORKERS)?.min(CREW);
    let awake = (0..u64::from(count))
        .filter_map(|lane| memory.u32(crew + lane * WORKER, ACTIVE))
        .filter(|state| matches!(*state, AWAKE | CALLED))
        .count();
    let mut text = format!("queue {index}: {ready} jobs ready");
    if let Some(run) = next {
        text.push_str(&format!(", next title+{:#x}", run - base));
    }
    text.push_str(&format!(
        ", weight {}, {awake} of {count} workers awake",
        memory.u32(at, WEIGHT)?
    ));
    if let Some(source) = memory.u64(at, SOURCE)?.checked_sub(first) {
        text.push_str(&format!(", helps queue {}", source / QUEUE));
    }
    Some(text)
}
