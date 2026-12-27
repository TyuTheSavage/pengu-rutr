use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

use smallvec::SmallVec;

use super::super::bound::{Access, memory_of};
use super::super::reach::Table;
use crate::vk::ffi::pass::Units;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::d3d12x) struct Use {
    pub start: u64,
    pub end: u64,
    pub units: Units,
    pub write: bool,
    pub whole: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::d3d12x) struct Slot {
    pub at: u64,
    pub words: [u8; 32],
    pub write: bool,
}

#[derive(Clone)]
pub(in crate::d3d12x) struct Rows {
    pub base: u64,
    pub of: Arc<Table>,
    pub words: Arc<[[u8; 32]]>,
}

impl Rows {
    pub(in crate::d3d12x) fn at(&self) -> impl Iterator<Item = u64> + '_ {
        self.of.slots().iter().map(|&slot| self.base + u64::from(slot))
    }

    pub(in crate::d3d12x) fn slots(&self) -> impl Iterator<Item = Slot> + '_ {
        self.at().zip(self.of.written()).zip(self.words.iter()).map(|((at, write), &words)| Slot { at, words, write })
    }

    pub(in crate::d3d12x) fn span(&self) -> (u64, u64) {
        let (first, last) = (self.of.slots().first().copied().unwrap_or(0), self.of.slots().last().copied().unwrap_or(0));
        (self.base + u64::from(first), self.base + u64::from(last) + 32)
    }
}

pub(in crate::d3d12x) const STRUCTURES: (u64, u64) = (16, 32);

const NEAR: u64 = 256;
const LATELY: usize = 6;
const SHARED: usize = 16;
const WIDEST: u64 = 1 << 30;
const MOST: usize = 192;
const WORDS: usize = 1 << 14;
const TERM: u32 = 512;

static MADE: [[AtomicU64; WORDS]; 2] = [const { [const { AtomicU64::new(0) }; WORDS] }; 2];
static TERMS: AtomicU32 = AtomicU32::new(0);

fn place(page: u64) -> (usize, u64) {
    let hash = page.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 44;
    ((hash >> 6) as usize & (WORDS - 1), 1 << (hash & 63))
}

fn term() -> usize {
    let now = crate::frame::current() as u32 / TERM;
    let held = TERMS.load(Relaxed);
    if held != now && TERMS.compare_exchange(held, now, Relaxed, Relaxed).is_ok() {
        for word in &MADE[now as usize & 1] {
            word.store(0, Relaxed);
        }
    }
    now as usize & 1
}

fn note_made(start: u64, end: u64) {
    let made = &MADE[term()];
    for page in (start >> 16..end.div_ceil(1 << 16)).take(2 * WORDS) {
        let (word, bit) = place(page);
        if made[word].load(Relaxed) & bit == 0 {
            made[word].fetch_or(bit, Relaxed);
        }
    }
}

pub(in crate::d3d12x) fn made_lately(at: u64) -> bool {
    let (word, bit) = place(at >> 16);
    MADE.iter().any(|made| made[word].load(Relaxed) & bit != 0)
}

#[derive(Clone, Default)]
pub(in crate::d3d12x) struct Uses {
    pub spans: SmallVec<[Use; 8]>,
    pub tables: SmallVec<[Rows; 1]>,
    pub slots: SmallVec<[Slot; 1]>,
    pub unnamed_constants: Units,
    pub unnamed_reads: Units,
    pub unnamed_writes: Units,
    pub kept: bool,
    pub ticket: u32,
}

#[derive(Default)]
pub(in crate::d3d12x) struct Told {
    pub words: Vec<(u64, u32)>,
    pub by: Vec<(u32, u32)>,
}

impl Uses {
    pub(in crate::d3d12x) fn add(&mut self, start: u64, bytes: u64, units: Units, write: bool) {
        let end = start.saturating_add(bytes);
        if start >= end {
            return;
        }
        if write {
            note_made(start, end);
        }
        let near = if write { 0 } else { NEAR };
        let held = self.spans.iter_mut().rev().take(LATELY).find(|held| {
            held.write == write && !held.whole && held.units == units
                && start <= held.end.saturating_add(near) && held.start <= end.saturating_add(near)
        });
        match held {
            Some(held) => (held.start, held.end) = (held.start.min(start), held.end.max(end)),
            None => self.spans.push(Use { start, end, units, write, whole: false }),
        }
    }

    pub(in crate::d3d12x) fn structures(&mut self, units: Units, write: bool) {
        let (start, end) = STRUCTURES;
        self.add(start, end - start, units, write);
    }

    pub(in crate::d3d12x) fn constants(&mut self, units: Units) {
        self.unnamed_constants = self.unnamed_constants.with(units);
    }

    pub(in crate::d3d12x) fn row(&mut self, words: [u8; 32], units: Units, write: bool) -> Option<()> {
        let access = memory_of(&words)?;
        if let Some((start, bytes)) = access.span {
            if bytes > WIDEST {
                return None;
            }
            self.add(start, bytes, units, write);
        }
        Some(())
    }

    pub(in crate::d3d12x) fn settle(&mut self) {
        if self.spans.len() <= MOST {
            return;
        }
        let (mut reads, writes): (Vec<Use>, Vec<Use>) = self.spans.drain(..).partition(|held| !held.write);
        self.spans.extend(writes);
        reads.sort_unstable_by_key(|held| (held.units.0, held.start));
        let mut near = 64 << 10;
        while reads.len() > MOST && near <= WIDEST {
            reads.dedup_by(|next, held| {
                let joins = next.units == held.units && next.start <= held.end.saturating_add(near);
                if joins {
                    held.end = held.end.max(next.end);
                }
                joins
            });
            near *= 8;
        }
        if reads.len() > 2 * MOST {
            let units = reads.iter().fold(Units::NONE, |all, held| all.with(held.units));
            self.unnamed_reads = self.unnamed_reads.with(units);
            return;
        }
        self.spans.extend(reads);
    }

    pub(in crate::d3d12x) fn named(&self) -> impl Iterator<Item = (Slot, Access)> + '_ {
        self.tables.iter().flat_map(Rows::slots).chain(self.slots.iter().copied()).filter_map(|slot| {
            let access = memory_of(&slot.words)?;
            access.span.is_none_or(|(_, bytes)| bytes <= WIDEST).then_some((slot, access))
        })
    }

    pub(in crate::d3d12x) fn without_rows(&self) -> Self {
        Self { spans: self.spans.clone(), tables: SmallVec::new(), slots: SmallVec::new(), ..*self }
    }

    pub(in crate::d3d12x) fn units(&self) -> Units {
        let unnamed = self.unnamed_constants.with(self.unnamed_reads).with(self.unnamed_writes);
        self.spans.iter().fold(unnamed, |all, held| all.with(held.units))
    }

    pub(in crate::d3d12x) fn drop_read(&mut self, start: u64, bytes: u64, units: Units) -> bool {
        let read = Use { start, end: start.saturating_add(bytes), units, write: false, whole: false };
        let at = self.spans.iter().rposition(|held| *held == read);
        at.map(|at| self.spans.swap_remove(at)).is_some()
    }

    pub(in crate::d3d12x) fn cover(&mut self, start: u64, bytes: u64, units: Units) {
        let end = start.saturating_add(bytes);
        if start < end {
            note_made(start, end);
            self.spans.push(Use { start, end, units, write: true, whole: true });
        }
    }

    pub(in crate::d3d12x) fn slot(&mut self, at: u64, words: [u8; 32], units: Units, write: bool) -> Option<()> {
        self.row(words, units, write)?;
        self.slots.push(Slot { at, words, write });
        Some(())
    }

    pub(in crate::d3d12x) fn take_in(&mut self, other: Self) {
        for span in other.spans {
            if span.whole {
                self.spans.push(span);
            } else if !self.spans.iter().take(SHARED).any(|held| *held == span) {
                self.add(span.start, span.end - span.start, span.units, span.write);
            }
        }
        self.tables.extend(other.tables);
        self.slots.extend(other.slots);
        self.unnamed_constants = self.unnamed_constants.with(other.unnamed_constants);
        self.unnamed_reads = self.unnamed_reads.with(other.unnamed_reads);
        self.unnamed_writes = self.unnamed_writes.with(other.unnamed_writes);
    }

    pub(in crate::d3d12x) fn unnamed(&mut self, units: Units, write: bool) {
        let held = if write { &mut self.unnamed_writes } else { &mut self.unnamed_reads };
        *held = held.with(units);
    }
}
