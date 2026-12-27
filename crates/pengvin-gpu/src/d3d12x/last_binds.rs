//! A fetch fault (`SQC (inst)`) names no work; these are the candidates.

use std::cmp::Reverse;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, TryLockError, Weak};

use pengvin_core::diagnostics::gpu::{BINDS, Bind};
use pengvin_probe::Mutex;

const SLOTS: usize = 16;
const CLOSES: usize = 4;
const OLDEST: usize = BINDS / 2;
const RECORDING: u64 = u64::MAX;
const GRAPHICS: u32 = 1 << 31;

#[derive(Default)]
struct Slot {
    position: AtomicUsize,
    at: AtomicU64,
    ids: [AtomicU64; 2],
}

#[derive(Default)]
pub(crate) struct Binds {
    slots: [Slot; SLOTS],
    next: AtomicUsize,
    recording: AtomicU64,
    closes: [[AtomicU64; 2]; CLOSES],
}

static LISTS: Mutex<Vec<Weak<Binds>>> = Mutex::new(Vec::new());

impl Binds {
    pub(crate) fn kept() -> Arc<Self> {
        let binds = Arc::new(Self::default());
        let mut lists = LISTS.lock().unwrap_or_else(|e| e.into_inner());
        if lists.len().is_power_of_two() {
            lists.retain(|l| l.strong_count() > 0);
        }
        lists.push(Arc::downgrade(&binds));
        binds
    }

    pub(crate) fn began(&self) {
        self.recording.store(self.recording.load(Relaxed) + 1, Relaxed);
    }

    pub(crate) fn bound(&self, graphics: bool, draws: u64, ids: [u32; 4]) {
        let n = self.next.load(Relaxed);
        let slot = &self.slots[n % SLOTS];
        slot.position.store(n, Relaxed);
        let side = if graphics { u64::from(GRAPHICS) } else { 0 };
        slot.at.store(self.recording.load(Relaxed) << 32 | side | draws.min(u64::from(GRAPHICS - 1)), Release);
        slot.ids[0].store(u64::from(ids[0]) | u64::from(ids[1]) << 32, Release);
        slot.ids[1].store(u64::from(ids[2]) | u64::from(ids[3]) << 32, Release);
        self.next.store(n + 1, Release);
    }

    pub(crate) fn closed(&self, seq: u64) {
        let recording = self.recording.load(Relaxed);
        let close = &self.closes[recording as usize % CLOSES];
        close[0].store(RECORDING, Relaxed);
        close[1].store(seq, Release);
        close[0].store(recording, Release);
    }

    fn close_of(&self, recording: u64) -> Option<u64> {
        let close = &self.closes[recording as usize % CLOSES];
        if close[0].load(Acquire) == recording {
            let seq = close[1].load(Acquire);
            return (close[0].load(Acquire) == recording).then_some(seq);
        }
        (recording == self.recording.load(Relaxed)).then_some(RECORDING)
    }

    fn recent(&self, list: usize, out: &mut Vec<Recent>) {
        let end = self.next.load(Acquire);
        for back in 0..end.min(SLOTS) {
            let position = end - 1 - back;
            let s = &self.slots[position % SLOTS];
            let at = s.at.load(Acquire);
            let (a, b) = (s.ids[0].load(Acquire), s.ids[1].load(Acquire));
            if s.position.load(Relaxed) != position {
                break;
            }
            let Some(closed) = self.close_of(at >> 32) else {
                continue;
            };
            out.push(Recent {
                closed,
                list,
                back,
                graphics: at as u32 & GRAPHICS != 0,
                draws: at as u32 & (GRAPHICS - 1),
                ids: [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32],
            });
        }
    }
}

struct Recent {
    closed: u64,
    list: usize,
    back: usize,
    graphics: bool,
    draws: u32,
    ids: [u32; 4],
}

pub(crate) fn at_crash() -> Option<String> {
    if let Some(stood) = super::stood::at_crash() {
        return Some(stood);
    }
    let lists = match LISTS.try_lock() {
        Ok(lists) => lists,
        Err(TryLockError::Poisoned(e)) => e.into_inner(),
        Err(TryLockError::WouldBlock) => return Some("the recent stage object binds are held by a thread, not listed".into()),
    };
    let unfinished = super::sync::unconfirmed_closes();
    summary(&told(newest(lists.iter().filter_map(Weak::upgrade).collect()), &unfinished), &unfinished)
}

pub(crate) fn tell(what: &str, why: &str) -> Vec<Bind> {
    if let Some(stood) = super::stood::tell(what, why) {
        return stood;
    }
    let lists = LISTS.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(Weak::upgrade).collect();
    let unfinished = super::sync::unconfirmed_closes();
    let binds = told(newest(lists), &unfinished);
    if let Some(text) = summary(&binds, &unfinished) {
        tracing::error!(why, "{what}: {text}");
    }
    binds
        .iter()
        .take(BINDS)
        .map(|b| Bind {
            graphics: b.graphics,
            list: b.list.min(usize::from(u16::MAX)) as u16,
            recording: b.closed == RECORDING,
            unconfirmed_lanes: unfinished.get(&b.closed).copied(),
            draws: b.draws,
            programs: b.ids,
        })
        .collect()
}

pub(super) fn waiting() -> Vec<u32> {
    let lists = match LISTS.try_lock() {
        Ok(lists) => lists,
        Err(TryLockError::Poisoned(e)) => e.into_inner(),
        Err(TryLockError::WouldBlock) => return Vec::new(),
    };
    let unfinished = super::sync::unconfirmed_closes();
    let mut ids: Vec<u32> = told(newest(lists.iter().filter_map(Weak::upgrade).collect()), &unfinished)
        .iter()
        .take_while(|bind| unfinished.contains_key(&bind.closed))
        .take(OLDEST)
        .flat_map(|bind| bind.ids)
        .filter(|&id| id != 0)
        .collect();
    ids.dedup();
    ids
}

fn newest(lists: Vec<Arc<Binds>>) -> Vec<Recent> {
    let mut binds = Vec::new();
    for (list, held) in lists.into_iter().enumerate() {
        held.recent(list, &mut binds);
    }
    binds.sort_unstable_by(|a, b| b.closed.cmp(&a.closed).then(a.list.cmp(&b.list)).then(a.back.cmp(&b.back)));
    binds
}

fn told(binds: Vec<Recent>, unfinished: &HashMap<u64, u16>) -> Vec<Recent> {
    let (waiting, mut rest): (Vec<_>, Vec<_>) =
        binds.into_iter().partition(|b| unfinished.contains_key(&b.closed));
    rest.sort_by_key(|b| b.closed == RECORDING);
    let mut taken = HashMap::<u16, usize>::new();
    let mut oldest: Vec<(usize, Recent)> = waiting
        .into_iter()
        .rev()
        .map(|b| {
            let turn = taken.entry(unfinished[&b.closed]).or_default();
            *turn += 1;
            (*turn, b)
        })
        .collect();
    oldest.sort_by_key(|(turn, _)| *turn);
    let mut newest = oldest.split_off(oldest.len().min(OLDEST));
    oldest.sort_by_key(|(_, b)| b.closed);
    newest.sort_by_key(|(_, b)| (Reverse(b.closed), b.list, b.back));
    oldest.into_iter().chain(newest).map(|(_, b)| b).chain(rest).collect()
}

fn summary(binds: &[Recent], unfinished: &HashMap<u64, u16>) -> Option<String> {
    if binds.is_empty() {
        return None;
    }
    let mut text = String::new();
    for b in binds.iter().take(BINDS) {
        let ids: Vec<String> = b.ids.iter().filter(|i| **i != 0).map(|i| format!("{i:08x}")).collect();
        let closed = if b.closed == RECORDING {
            "recording".to_owned()
        } else if let Some(mask) = unfinished.get(&b.closed) {
            format!("submitted {}, completion unknown on lane mask {mask:#x}", b.closed)
        } else {
            format!("closed {}", b.closed)
        };
        text.push_str(&format!(
            "\n  {} in list {} ({closed}) after {} of its draws: programs {}",
            if b.graphics { "graphics" } else { "compute " },
            b.list,
            b.draws,
            ids.join("/")
        ));
    }
    Some(format!(
        "showing {} of {} recent stage object binds:{text}",
        binds.len().min(BINDS),
        binds.len()
    ))
}
