use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use crate::clock;
use crate::crash::external::{self, Waiting};
use crate::thread::{Class, current_class};

static WAITING: AtomicUsize = AtomicUsize::new(0);
static MOVED_NS: AtomicU64 = AtomicU64::new(0);

fn now_ns() -> u64 {
    clock::monotonic().as_nanos() as u64
}

pub struct TitleWait {
    _shown: Option<Waiting>,
}

pub fn begin(programs: impl FnOnce() -> [u32; 4]) -> Option<TitleWait> {
    let title = matches!(current_class(), Some(Class::Title { .. } | Class::TitleRecording));
    title.then(|| {
        if WAITING.fetch_add(1, Ordering::AcqRel) == 0 {
            MOVED_NS.store(now_ns(), Ordering::Release);
        }
        TitleWait {
            _shown: external::waiting(programs()),
        }
    })
}

impl Drop for TitleWait {
    fn drop(&mut self) {
        MOVED_NS.store(now_ns(), Ordering::Release);
        WAITING.fetch_sub(1, Ordering::AcqRel);
    }
}

pub fn standing() -> Option<Duration> {
    if WAITING.load(Ordering::Acquire) == 0 {
        return None;
    }
    let moved = MOVED_NS.load(Ordering::Acquire);
    Some(Duration::from_nanos(now_ns().saturating_sub(moved)))
}
