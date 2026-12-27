use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::resource::ConsoleLinearLayout;

const TARGETS: usize = 32;
const LIMIT: usize = 65536;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static STAGING: Mutex<Vec<Target>> = Mutex::new(Vec::new());

#[derive(Clone, Copy, PartialEq, Eq)]
struct Id {
    image: u64,
    va: u64,
    width: u32,
    height: u32,
    stride: u64,
    element: u32,
}

struct Target {
    id: Id,
    bytes: Vec<u8>,
}

#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Comparison {
    pub key: String,
    pub targets: usize,
    pub matched: usize,
    pub stable: usize,
    pub changed: usize,
    pub first: Option<Difference>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Difference {
    pub va: u64,
    pub offset: u64,
    pub xy: [u64; 2],
    pub size: [u32; 2],
    pub before: u8,
    pub changed: u8,
}

pub struct Window;

#[derive(Default)]
pub struct History {
    before: Vec<Target>,
    changed: Option<(String, Vec<Target>)>,
}

#[inline]
pub(super) fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

pub(super) fn record(va: u64, image: u64, layout: ConsoleLinearLayout, src: &[u8]) {
    let id = Id {
        va, image, stride: layout.pitch_bytes, element: layout.element_bytes, width: layout.width, height: layout.height,
    };
    let mut staging = STAGING.lock().unwrap_or_else(|e| e.into_inner());
    if !active() || staging.len() >= TARGETS || staging.iter().any(|target| target.id == id) {
        return;
    }
    let row = id.width as usize * id.element as usize;
    if row == 0 || row > id.stride as usize {
        return;
    }
    let mut bytes = Vec::with_capacity(LIMIT.min(src.len()));
    for line in src.chunks(id.stride as usize).take(id.height as usize) {
        let count = row.min(LIMIT - bytes.len());
        if count == 0 || line.len() < count {
            break;
        }
        bytes.extend_from_slice(&line[..count]);
    }
    staging.push(Target { id, bytes });
}

pub fn begin() -> Window {
    STAGING.lock().unwrap_or_else(|e| e.into_inner()).clear();
    ACTIVE.store(true, Ordering::Release);
    Window
}

impl Drop for Window {
    fn drop(&mut self) {
        ACTIVE.store(false, Ordering::Release);
        STAGING.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

impl Window {
    pub fn finish(self, history: &mut History, flipped: Option<&str>) -> Option<Comparison> {
        ACTIVE.store(false, Ordering::Release);
        let now = std::mem::take(&mut *STAGING.lock().unwrap_or_else(|e| e.into_inner()));
        if let Some(key) = flipped {
            history.changed = Some((key.to_owned(), now));
            return None;
        }
        let before = std::mem::replace(&mut history.before, now);
        let (key, changed) = history.changed.take()?;
        let mut comparison = Comparison { key, targets: changed.len(), ..Comparison::default() };
        for b in changed {
            let id = b.id;
            let Some(a) = before.iter().find(|a| a.id == id) else { continue };
            let Some(c) = history.before.iter().find(|c| c.id == id) else { continue };
            comparison.matched += 1;
            for (at, ((&expected, &value), &restored)) in a.bytes.iter().zip(&b.bytes).zip(&c.bytes).enumerate() {
                if expected != restored {
                    continue;
                }
                comparison.stable += 1;
                if value == expected {
                    continue;
                }
                comparison.changed += 1;
                comparison.first.get_or_insert_with(|| {
                    let width = u64::from(id.width) * u64::from(id.element);
                    let (x, y) = (at as u64 % width, at as u64 / width);
                    Difference {
                        va: id.va, offset: y * id.stride + x, xy: [x / u64::from(id.element), y], size: [id.width, id.height],
                        before: expected, changed: value,
                    }
                });
            }
        }
        Some(comparison)
    }
}
