use std::cell::Cell;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::time::Duration;

use super::{Kind, MAX_OBJECTS, Waitable, thread_id};
use crate::clock;

const SLOTS: usize = 512;

/// One thread's wait. `seq` is odd while the waiter writes it, so a dump never reads half of it.
struct Slot {
    tid: AtomicU32,
    seq: AtomicU32,
    /// Monotonic nanoseconds at the first sleep, plus 1; 0 while the thread sleeps in no wait.
    since: AtomicU64,
    all: AtomicBool,
    alertable: AtomicBool,
    count: AtomicU32,
    names: [AtomicU64; MAX_OBJECTS],
    kinds: [AtomicU8; MAX_OBJECTS],
    words: [AtomicU64; MAX_OBJECTS],
}

impl Slot {
    const fn new() -> Self {
        Self {
            tid: AtomicU32::new(0),
            seq: AtomicU32::new(0),
            since: AtomicU64::new(0),
            all: AtomicBool::new(false),
            alertable: AtomicBool::new(false),
            count: AtomicU32::new(0),
            names: [const { AtomicU64::new(0) }; MAX_OBJECTS],
            kinds: [const { AtomicU8::new(0) }; MAX_OBJECTS],
            words: [const { AtomicU64::new(0) }; MAX_OBJECTS],
        }
    }
}

static TABLE: [Slot; SLOTS] = [const { Slot::new() }; SLOTS];
static UNSHOWN: AtomicU64 = AtomicU64::new(0);

struct Claim(Cell<Option<usize>>);

impl Drop for Claim {
    fn drop(&mut self) {
        if let Some(i) = self.0.get() {
            TABLE[i].since.store(0, Ordering::Release);
            TABLE[i].tid.store(0, Ordering::Release);
        }
    }
}

thread_local! {
    static MINE: Claim = const { Claim(Cell::new(None)) };
}

fn slot() -> Option<&'static Slot> {
    MINE.try_with(|claim| {
        if claim.0.get().is_none() {
            let me = thread_id();
            claim.0.set(TABLE.iter().position(|s| {
                s.tid
                    .compare_exchange(0, me, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            }));
        }
        claim.0.get().map(|i| &TABLE[i])
    })
    .ok()
    .flatten()
}

pub(super) struct Asleep(Option<&'static Slot>);

impl Drop for Asleep {
    fn drop(&mut self) {
        if let Some(s) = self.0 {
            s.since.store(0, Ordering::Release);
        }
    }
}

pub(super) fn enter(
    objects: &[&dyn Waitable],
    names: &[u64],
    all: bool,
    alertable: bool,
) -> Asleep {
    let Some(s) = slot() else {
        UNSHOWN.fetch_add(1, Ordering::Relaxed);
        return Asleep(None);
    };
    let seq = s.seq.load(Ordering::Relaxed);
    s.seq.store(seq.wrapping_add(1), Ordering::Relaxed);
    std::sync::atomic::fence(Ordering::Release);
    s.all.store(all, Ordering::Relaxed);
    s.alertable.store(alertable, Ordering::Relaxed);
    s.count.store(objects.len() as u32, Ordering::Relaxed);
    for (i, o) in objects.iter().enumerate() {
        s.names[i].store(names.get(i).copied().unwrap_or(0), Ordering::Relaxed);
        s.kinds[i].store(o.kind() as u8, Ordering::Relaxed);
        s.words[i].store(o.word().as_ptr() as u64, Ordering::Relaxed);
    }
    s.since
        .store(clock::monotonic().as_nanos() as u64 + 1, Ordering::Relaxed);
    s.seq.store(seq.wrapping_add(2), Ordering::Release);
    Asleep(Some(s))
}

pub fn pass_wakes_before_suspend(tid: u32) {
    let Some(slot) = TABLE.iter().find(|s| s.tid.load(Ordering::Acquire) == tid) else {
        return;
    };
    if slot.since.load(Ordering::Acquire) == 0 || slot.seq.load(Ordering::Acquire) & 1 != 0 {
        return;
    }
    for word in slot.words.iter().take(slot.count.load(Ordering::Relaxed) as usize) {
        crate::futex::wake_at(word.load(Ordering::Relaxed) as *const u32, 1);
    }
}

pub fn standing(longer_than: Duration) -> Vec<String> {
    let now = clock::monotonic().as_nanos() as u64;
    let mut found = Vec::new();
    for s in &TABLE {
        let tid = s.tid.load(Ordering::Acquire);
        if tid == 0 {
            continue;
        }
        let read = || {
            let before = s.seq.load(Ordering::Acquire);
            if before % 2 == 1 {
                return None;
            }
            let since = s.since.load(Ordering::Acquire);
            let count = (s.count.load(Ordering::Relaxed) as usize).min(MAX_OBJECTS);
            let mut line = String::new();
            for i in 0..count {
                let kind = Kind::from_u8(s.kinds[i].load(Ordering::Relaxed));
                let name = s.names[i].load(Ordering::Relaxed);
                let word = s.words[i].load(Ordering::Relaxed);
                let _ = write!(
                    line,
                    "{}{} {name:#x} (word {word:#x})",
                    if i == 0 { "" } else { ", " },
                    kind.name()
                );
            }
            let all = s.all.load(Ordering::Relaxed);
            let alertable = s.alertable.load(Ordering::Relaxed);
            // The relaxed reads above are ordered before the check of `seq` that keeps them.
            std::sync::atomic::fence(Ordering::Acquire);
            (s.seq.load(Ordering::Acquire) == before).then_some((since, all, alertable, line))
        };
        let Some((since, all, alertable, objects)) = (0..4).find_map(|_| read()) else {
            continue;
        };
        if since == 0 {
            continue;
        }
        let asleep = now.saturating_sub(since - 1);
        if asleep < longer_than.as_nanos() as u64 {
            continue;
        }
        found.push((
            asleep,
            format!(
                "tid {tid} asleep {:.1} s on {} of [{objects}]{}",
                asleep as f64 / 1e9,
                if all { "all" } else { "any" },
                if alertable { ", alertable" } else { "" },
            ),
        ));
    }
    found.sort_by_key(|f| std::cmp::Reverse(f.0));
    let mut lines: Vec<String> = found.into_iter().map(|(_, line)| line).collect();
    lines.push(format!(
        "{} waits not in the table (no slot)",
        UNSHOWN.load(Ordering::Relaxed)
    ));
    lines
}
