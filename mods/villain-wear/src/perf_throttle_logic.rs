//! Performance throttling & script-thread time-budget helpers (clean-room Rust).
//!
//! 1. `BurstThrottle`: caps NPC outfit streaming requests to `MAX_BURST` (3) per `WINDOW_MS` (250 ms),
//!    prioritizing hovered/previewed items first so tab switches never hitch the script thread
//!    (timing constants from `iMex6K/ExtendedShops` v1.1.2 `npc_outfits.cpp`, GPL-3.0).
//! 2. `RegionCache`: caches resolved memory region bounds `(lo, hi)` so repeated pointer checks in
//!    the same allocation avoid redundant `VirtualQuery` / VMA binary searches.

/// Maximum outfit load requests dispatched within one `WINDOW_MS` burst window.
pub const MAX_BURST: usize = 3;
/// Burst throttle window duration (ms).
pub const WINDOW_MS: u64 = 250;
/// Script-thread time budget for `mesh_patch` incremental model/block walks (microseconds).
pub const MESH_PATCH_BUDGET_US: u128 = 2_000;

#[derive(Clone, Debug, Default)]
pub struct BurstThrottle {
    window_start_ms: u64,
    used_in_window: usize,
}

impl BurstThrottle {
    /// Returns `true` and consumes 1 slot if another outfit request is allowed at `now_ms`.
    pub fn try_take(&mut self, now_ms: u64) -> bool {
        if self.window_start_ms == 0 || now_ms.saturating_sub(self.window_start_ms) >= WINDOW_MS {
            self.window_start_ms = now_ms;
            self.used_in_window = 0;
        }
        if self.used_in_window < MAX_BURST {
            self.used_in_window += 1;
            true
        } else {
            false
        }
    }
}

/// Orders wanted items so hovered/previewed items are always requested ahead of warm/look items,
/// deduplicating while preserving priority order.
pub fn prioritize_wants(hover: &[u32], look: &[u32], warm: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(hover.len() + look.len() + warm.len());
    for &item in hover.iter().chain(look.iter()).chain(warm.iter()) {
        if item != 0 && !out.contains(&item) {
            out.push(item);
        }
    }
    out
}

/// Small bounded cache of `(lo, hi)` memory region bounds to avoid repeated VMA/VirtualQuery lookups.
#[derive(Clone, Debug, Default)]
pub struct RegionCache {
    pub entries: Vec<(usize, usize)>,
}

const MAX_REGION_CACHE: usize = 128;

impl RegionCache {
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Looks up `addr` in cached regions first, calling `resolve` on a miss and caching the result.
    pub fn get_or_resolve<F>(&mut self, addr: usize, resolve: F) -> Option<(usize, usize)>
    where
        F: FnOnce(usize) -> Option<(usize, usize)>,
    {
        if let Some(&r) = self.entries.iter().find(|&&(lo, hi)| addr >= lo && addr < hi) {
            return Some(r);
        }
        let r = resolve(addr)?;
        if self.entries.len() >= MAX_REGION_CACHE {
            self.entries.remove(0);
        }
        self.entries.push(r);
        Some(r)
    }
}
