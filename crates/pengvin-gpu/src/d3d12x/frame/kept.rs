use std::hash::Hasher;
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use super::super::slot_map::{FastHasher, FastMap};
use super::fuse;
use super::graph::Shape;
use super::schedule::Planned;

const MOST: usize = 2048;
const FRESH: u64 = 512;

struct Kept {
    shape: Box<[u64]>,
    soft: bool,
    plan: Arc<Planned>,
    until: u64,
    landed: Option<u64>,
}

impl Kept {
    fn holds(&self, now: u64) -> bool {
        now < self.until && self.landed.is_none_or(|landed| landed == fuse::landed())
    }
}

static KEPT: LazyLock<Mutex<FastMap<u64, Kept>>> = LazyLock::new(Default::default);

fn held() -> MutexGuard<'static, FastMap<u64, Kept>> {
    KEPT.lock().unwrap_or_else(|e| e.into_inner())
}

fn print(shape: &Shape) -> u64 {
    let mut hash = FastHasher::<16>::default();
    shape.words.iter().for_each(|&word| hash.write_u64(word));
    hash.write_u64(shape.soft.into());
    hash.finish()
}

pub(super) fn find(shape: &Shape, now: u64) -> Option<Arc<Planned>> {
    let held = held();
    let kept = held.get(&print(shape)).filter(|kept| kept.holds(now) && kept.soft == shape.soft && *kept.shape == *shape.words)?;
    Some(Arc::clone(&kept.plan))
}

pub(super) fn keep(shape: &Shape, plan: Arc<Planned>, now: u64, landed: Option<u64>) {
    let at = print(shape);
    let mut held = held();
    if held.len() >= MOST {
        held.retain(|_, kept| kept.holds(now));
    }
    if held.len() < MOST || held.contains_key(&at) {
        held.insert(at, Kept { shape: shape.words.as_slice().into(), soft: shape.soft, plan, until: now + FRESH + at % 64, landed });
    }
}
