use std::collections::HashMap;
use std::sync::{Arc, PoisonError, RwLock};

const LIMIT: usize = 128 << 20;

#[derive(Default)]
struct Entries {
    packed: HashMap<[u8; 32], (Arc<[u8]>, usize)>,
    bytes: usize,
    full: bool,
}

#[derive(Default)]
pub(super) struct Kept(RwLock<Entries>);

impl Kept {
    pub(super) fn keep(&self, content: &[u8; 32], raw: &[u8]) -> Option<usize> {
        let packed: Arc<[u8]> = zstd::bulk::compress(raw, 1).ok()?.into();
        let mut entries = self.0.write().unwrap_or_else(PoisonError::into_inner);
        let size = packed.len();
        if entries.bytes + size > LIMIT {
            entries.full = true;
            return None;
        }
        entries.bytes += size;
        if let Some((old, _)) = entries.packed.insert(*content, (packed, raw.len())) {
            entries.bytes -= old.len();
        }
        Some(size)
    }

    pub(super) fn full(&self) -> bool {
        self.0.read().unwrap_or_else(PoisonError::into_inner).full
    }

    pub(super) fn get(&self, content: &[u8; 32]) -> Option<Vec<u8>> {
        let (packed, len) = self.0.read().unwrap_or_else(PoisonError::into_inner).packed.get(content)?.clone();
        zstd::bulk::decompress(&packed, len).ok()
    }

    pub(super) fn has(&self, content: &[u8; 32]) -> bool {
        self.0.read().unwrap_or_else(PoisonError::into_inner).packed.contains_key(content)
    }

    pub(super) fn forget(&self, content: &[u8; 32]) {
        if !self.has(content) {
            return;
        }
        let mut entries = self.0.write().unwrap_or_else(PoisonError::into_inner);
        if let Some((old, _)) = entries.packed.remove(content) {
            entries.bytes -= old.len();
        }
    }
}
