//! Power-of-two blocks aligned to their own size, carved out of cells; each pool keeps one emptied cell for the next carve and gives back the others.

use std::collections::BTreeMap;

use super::PAGE;
use pengvin_gpu::um::CELL;

const MIN_CLASS: u32 = 5;
/// Half a cell: a bigger block takes cells of its own.
const MAX_CLASS: u32 = CELL.trailing_zeros() - 1;

pub(super) fn class(size: usize, total: usize) -> Option<u32> {
    (size < PAGE && total <= 1 << MAX_CLASS).then(|| total.next_power_of_two().trailing_zeros().max(MIN_CLASS))
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct Stats {
    pub(super) allocs: u64,
    pub(super) frees: u64,
    pub(super) live: u64,
    pub(super) peak_live: u64,
    pub(super) cells_taken: u64,
    pub(super) cells_returned: u64,
    pub(super) cells_live: u64,
    pub(super) cells_peak: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct NotOut;

pub(super) struct Pool {
    free: [Vec<usize>; (MAX_CLASS + 1) as usize],
    out: BTreeMap<usize, u32>,
    /// Live block count per `CELL`-aligned cell base.
    live: BTreeMap<usize, usize>,
    next: usize,
    end: usize,
    spare: Option<usize>,
    stats: Stats,
}

impl Pool {
    pub(super) const fn new() -> Pool {
        Pool {
            free: [const { Vec::new() }; (MAX_CLASS + 1) as usize],
            out: BTreeMap::new(),
            live: BTreeMap::new(),
            next: 0,
            end: 0,
            spare: None,
            stats: Stats {
                allocs: 0,
                frees: 0,
                live: 0,
                peak_live: 0,
                cells_taken: 0,
                cells_returned: 0,
                cells_live: 0,
                cells_peak: 0,
            },
        }
    }

    pub(super) fn take(&mut self, class: u32, cell: impl FnOnce() -> Option<usize>) -> Option<usize> {
        let at = if let Some(at) = self.free[class as usize].pop() {
            let base = at & !(CELL - 1);
            *self.live.entry(base).or_default() += 1;
            at
        } else {
            let len = 1usize << class;
            let mut at = self.next.next_multiple_of(len);
            if at.checked_add(len).is_none_or(|end| end > self.end) {
                at = match self.spare.take() {
                    Some(spare) => spare,
                    None => {
                        let new = cell()?;
                        self.stats.cells_taken += 1;
                        new
                    }
                };
                debug_assert_eq!(at % CELL, 0);
                self.end = at + CELL;
            }
            self.next = at + len;
            let base = at & !(CELL - 1);
            *self.live.entry(base).or_default() += 1;
            self.stats.cells_live = self.mapped();
            self.stats.cells_peak = self.stats.cells_peak.max(self.stats.cells_live);
            at
        };
        self.out.insert(at, class);
        self.stats.allocs += 1;
        self.stats.live += 1;
        self.stats.peak_live = self.stats.peak_live.max(self.stats.live);
        Some(at)
    }

    fn mapped(&self) -> u64 {
        (self.live.len() + usize::from(self.spare.is_some())) as u64
    }

    /// Returns a block, or the base of a cell to give back (no live blocks left while a spare is kept); anything but a block that is out changes nothing, or a cell under blocks in use would be given back.
    pub(super) fn give(&mut self, class: u32, at: usize) -> Result<Option<usize>, NotOut> {
        if self.out.get(&at) != Some(&class) {
            return Err(NotOut);
        }
        self.out.remove(&at);
        let base = at & !(CELL - 1);
        let count = self.live.get_mut(&base).expect("a block that is out has its cell");
        *count -= 1;
        self.stats.frees += 1;
        self.stats.live -= 1;
        if *count == 0 {
            self.live.remove(&base);
            for list in &mut self.free {
                list.retain(|&addr| addr & !(CELL - 1) != base);
            }
            if self.end == base + CELL {
                self.next = 0;
                self.end = 0;
            }
            if self.spare.is_none() {
                self.spare = Some(base);
                return Ok(None);
            }
            self.stats.cells_returned += 1;
            self.stats.cells_live = self.mapped();
            Ok(Some(base))
        } else {
            self.free[class as usize].push(at);
            Ok(None)
        }
    }

    pub(super) fn stats(&self) -> Stats {
        self.stats
    }
}
