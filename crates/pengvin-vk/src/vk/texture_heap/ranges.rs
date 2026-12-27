use std::collections::{BTreeMap, BTreeSet};

pub const BLOCK: u64 = 16 << 20;

pub const SMALL_MOST: u64 = 128 << 10;

/// Small streamed textures get blocks of their own: mixed with large ones, their churn leaves free gaps no large texture fits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Class {
    Small,
    Large,
}

impl Class {
    pub const fn of(size: u64) -> Self {
        if size <= SMALL_MOST {
            Self::Small
        } else {
            Self::Large
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Key {
    pub memory_type: u32,
    pub class: Class,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    pub block: usize,
    pub offset: u64,
    pub size: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    Placed(Place),
    NewBlock(Key),
    Own,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub blocks: u64,
    pub small_blocks: u64,
    pub block_bytes: u64,
    pub used_bytes: u64,
    pub empty_bytes: u64,
    pub reclaimable_bytes: u64,
    pub trimmed_bytes: u64,
    pub largest_free: u64,
    pub own: u64,
    pub own_bytes: u64,
    pub spilled_blocks: u64,
    pub spilled_block_bytes: u64,
    pub spilled_used_bytes: u64,
    pub spilled_empty_bytes: u64,
    pub spilled_trimmed_bytes: u64,
    pub spilled_own: u64,
    pub spilled_own_bytes: u64,
}

struct Gap {
    start: u64,
    len: u64,
    at: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Load {
    pub block: usize,
    pub class: Class,
    pub used: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Among {
    First,
    Fullest,
    Held,
}

struct Block {
    key: Key,
    spilled: bool,
    retired: bool,
    draining: bool,
    used: u64,
    by_offset: BTreeMap<u64, u64>,
    by_size: BTreeSet<(u64, u64)>,
}

impl Block {
    fn new(key: Key, size: u64, spilled: bool) -> Self {
        let mut block = Self {
            key,
            spilled,
            retired: false,
            draining: false,
            used: 0,
            by_offset: BTreeMap::new(),
            by_size: BTreeSet::new(),
        };
        block.insert(0, size);
        block
    }

    fn insert(&mut self, start: u64, len: u64) {
        self.by_offset.insert(start, len);
        self.by_size.insert((len, start));
    }

    fn remove(&mut self, start: u64, len: u64) {
        self.by_offset.remove(&start);
        self.by_size.remove(&(len, start));
    }

    fn gap(&self, size: u64, align: u64) -> Option<Gap> {
        self.by_size.range((size, 0)..).find_map(|&(len, start)| {
            let at = start.next_multiple_of(align);
            (at + size <= start + len).then_some(Gap { start, len, at })
        })
    }

    fn take(&mut self, size: u64, align: u64) -> Option<u64> {
        let gap = self.gap(size, align)?;
        Some(self.occupy(gap, size))
    }

    fn occupy(&mut self, gap: Gap, size: u64) -> u64 {
        let Gap { start, len, at } = gap;
        self.remove(start, len);
        if at > start {
            self.insert(start, at - start);
        }
        let end = at + size;
        if end < start + len {
            self.insert(end, start + len - end);
        }
        self.used += size;
        at
    }
}

pub struct Ranges {
    block: u64,
    blocks: Vec<Block>,
    spilled_blocks: u64,
    trimmed_bytes: u64,
    spilled_trimmed_bytes: u64,
    own: u64,
    own_bytes: u64,
    spilled_own: u64,
    spilled_own_bytes: u64,
}

impl Ranges {
    pub fn new(block: u64) -> Self {
        Self {
            block,
            blocks: Vec::new(),
            spilled_blocks: 0,
            trimmed_bytes: 0,
            spilled_trimmed_bytes: 0,
            own: 0,
            own_bytes: 0,
            spilled_own: 0,
            spilled_own_bytes: 0,
        }
    }

    pub fn block_size(&self) -> u64 {
        self.block
    }

    pub fn blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn is_empty(&self, block: usize) -> bool {
        self.blocks[block].used == 0
    }

    pub(super) fn is_spilled(&self, block: usize) -> bool {
        self.blocks[block].spilled
    }

    pub fn empty_blocks(&self) -> usize {
        self.empty().count()
    }

    pub(super) fn empty(&self) -> impl Iterator<Item = (usize, Key)> {
        self.blocks
            .iter()
            .enumerate()
            .filter_map(|(i, b)| (!b.retired && b.used == 0).then_some((i, b.key)))
    }

    pub(super) fn spilled_blocks(&self) -> u64 {
        self.spilled_blocks
    }

    pub(super) fn empty_spilled(&self) -> impl Iterator<Item = usize> + '_ {
        self.blocks
            .iter()
            .enumerate()
            .filter_map(|(i, b)| (!b.retired && b.spilled && b.used == 0).then_some(i))
    }

    pub fn retire(&mut self, block: usize) {
        let b = &mut self.blocks[block];
        assert!(!b.retired, "block {block} is retired already");
        assert_eq!(b.used, 0, "block {block} holds ranges");
        b.retired = true;
        if b.spilled {
            self.spilled_blocks -= 1;
            self.spilled_trimmed_bytes += self.block;
        } else {
            self.trimmed_bytes += self.block;
        }
    }

    pub fn fit(&mut self, memory_type: u32, size: u64, align: u64) -> Fit {
        self.place(memory_type, size, align, Among::First)
    }

    pub(super) fn pack(&mut self, memory_type: u32, size: u64, align: u64) -> Fit {
        self.place(memory_type, size, align, Among::Fullest)
    }

    pub(super) fn pack_held(&mut self, memory_type: u32, size: u64, align: u64) -> Option<Place> {
        match self.place(memory_type, size, align, Among::Held) {
            Fit::Placed(place) => Some(place),
            Fit::NewBlock(_) | Fit::Own => None,
        }
    }

    pub(super) fn drain(&mut self, block: usize, on: bool) {
        self.blocks[block].draining = on;
    }

    pub(super) fn loads(&self) -> impl Iterator<Item = Load> + '_ {
        self.blocks.iter().enumerate().filter_map(|(block, b)| {
            (!b.retired && !b.spilled && !b.draining && b.used != 0).then_some(Load { block, class: b.key.class, used: b.used })
        })
    }

    pub(super) fn pack_any_class(
        &mut self,
        memory_type: u32,
        size: u64,
        align: u64,
    ) -> Option<Place> {
        self.blocks.iter_mut().enumerate().find_map(|(block, b)| {
            if b.retired || b.draining || b.key.memory_type != memory_type {
                return None;
            }
            let offset = b.take(size, align.max(1))?;
            Some(Place {
                block,
                offset,
                size,
            })
        })
    }

    fn place(&mut self, memory_type: u32, size: u64, align: u64, among: Among) -> Fit {
        let pack = among != Among::First;
        if size > self.block {
            return Fit::Own;
        }
        let key = Key {
            memory_type,
            class: Class::of(size),
        };
        let align = align.max(1);
        let mut best = None;
        let mut fullest = 0;
        for (block, b) in self.blocks.iter().enumerate() {
            if b.retired || b.draining || b.key.memory_type != memory_type || self.block - b.used < size {
                continue;
            }
            if among == Among::Held && b.used == 0 {
                continue;
            }
            if b.key.class != key.class && !(pack && b.used == 0) {
                continue;
            }
            if best.is_some() && b.used <= fullest {
                continue;
            }
            if let Some(gap) = b.gap(size, align) {
                best = Some((block, gap));
                fullest = b.used;
                if !pack || fullest + size == self.block {
                    break;
                }
            }
        }
        let Some((block, gap)) = best else {
            return Fit::NewBlock(key);
        };
        let b = &mut self.blocks[block];
        b.key = key;
        let offset = b.occupy(gap, size);
        Fit::Placed(Place { block, offset, size })
    }

    pub fn add_block(&mut self, key: Key) -> usize {
        self.add_block_with_spill(key, false)
    }

    pub fn add_block_with_spill(&mut self, key: Key, spilled: bool) -> usize {
        let block = Block::new(key, self.block, spilled);
        self.spilled_blocks += u64::from(spilled);
        if let Some(at) = self.blocks.iter().position(|b| b.retired) {
            self.blocks[at] = block;
            return at;
        }
        self.blocks.push(block);
        self.blocks.len() - 1
    }

    pub fn take_in(&mut self, block: usize, size: u64, align: u64) -> Option<Place> {
        let offset = self.blocks[block].take(size, align.max(1))?;
        Some(Place {
            block,
            offset,
            size,
        })
    }

    pub fn give(&mut self, place: Place) {
        let end = place.offset + place.size;
        assert!(end <= self.block, "{place:?} reaches past its block");
        let b = &mut self.blocks[place.block];
        let (mut start, mut len) = (place.offset, place.size);
        if let Some((&before, &before_len)) = b.by_offset.range(..place.offset).next_back() {
            assert!(
                before + before_len <= place.offset,
                "{place:?} is free already"
            );
            if before + before_len == place.offset {
                b.remove(before, before_len);
                start = before;
                len += before_len;
            }
        }
        if let Some((&after, &after_len)) = b.by_offset.range(place.offset..).next() {
            assert!(end <= after, "{place:?} is free already");
            if after == end {
                b.remove(after, after_len);
                len += after_len;
            }
        }
        b.insert(start, len);
        b.used -= place.size;
    }

    pub fn own(&mut self, size: u64) {
        self.own += 1;
        self.own_bytes += size;
    }

    pub fn own_gone(&mut self, size: u64) {
        self.own -= 1;
        self.own_bytes -= size;
    }

    pub fn own_spilled(&mut self, size: u64) {
        self.spilled_own += 1;
        self.spilled_own_bytes += size;
    }

    pub fn own_spilled_gone(&mut self, size: u64) {
        self.spilled_own -= 1;
        self.spilled_own_bytes -= size;
    }

    pub fn stats(&self) -> Stats {
        let card = || self.blocks.iter().filter(|b| !b.retired && !b.spilled);
        let spilled = || self.blocks.iter().filter(|b| !b.retired && b.spilled);
        let blocks = card().count() as u64;
        let small_blocks = card().filter(|b| b.key.class == Class::Small).count();
        let spilled_blocks = self.spilled_blocks();
        Stats {
            blocks,
            small_blocks: small_blocks as u64,
            block_bytes: blocks * self.block,
            used_bytes: card().map(|b| b.used).sum(),
            empty_bytes: card().filter(|b| b.used == 0).count() as u64 * self.block,
            reclaimable_bytes: 0,
            trimmed_bytes: self.trimmed_bytes,
            largest_free: card()
                .filter_map(|b| b.by_size.last().map(|&(len, _)| len))
                .max()
                .unwrap_or(0),
            own: self.own,
            own_bytes: self.own_bytes,
            spilled_blocks,
            spilled_block_bytes: spilled_blocks * self.block,
            spilled_used_bytes: spilled().map(|b| b.used).sum(),
            spilled_empty_bytes: spilled().filter(|b| b.used == 0).count() as u64 * self.block,
            spilled_trimmed_bytes: self.spilled_trimmed_bytes,
            spilled_own: self.spilled_own,
            spilled_own_bytes: self.spilled_own_bytes,
        }
    }

    #[cfg(test)]
    fn free_ranges(&self, block: usize) -> Vec<(u64, u64)> {
        self.blocks[block]
            .by_offset
            .iter()
            .map(|(&s, &l)| (s, l))
            .collect()
    }

    #[cfg(test)]
    fn key(&self, block: usize) -> Key {
        self.blocks[block].key
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KIB: u64 = 1 << 10;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn has_room(r: &Ranges, key: Key, size: u64, align: u64) -> bool {
        (0..r.blocks()).filter(|&b| r.key(b) == key).any(|b| {
            r.free_ranges(b)
                .iter()
                .any(|&(s, l)| s.next_multiple_of(align) + size <= s + l)
        })
    }

    fn check_tiling(r: &Ranges, live: &[(Place, u32)]) {
        for block in 0..r.blocks() {
            let mut pieces: Vec<(u64, u64, bool)> = r
                .free_ranges(block)
                .into_iter()
                .map(|(s, l)| (s, l, true))
                .collect();
            pieces.extend(
                live.iter()
                    .filter(|(p, _)| p.block == block)
                    .map(|(p, _)| (p.offset, p.size, false)),
            );
            pieces.sort_unstable();
            let mut at = 0;
            let mut free_before = false;
            for (start, len, free) in pieces {
                assert!(
                    start >= at,
                    "block {block}: {start:#x} overlaps what ends at {at:#x}"
                );
                assert_eq!(
                    start, at,
                    "block {block}: {at:#x}..{start:#x} is neither free nor taken"
                );
                assert!(
                    !(free && free_before),
                    "block {block}: free ranges touch at {start:#x}"
                );
                free_before = free;
                at = start + len;
            }
            assert_eq!(at, r.block_size(), "block {block} ends at {at:#x}");
        }
    }

    fn random_sequence(seed: u64, block: u64, steps: usize) {
        let mut rng = Rng(seed);
        let mut r = Ranges::new(block);
        let mut live: Vec<(Place, u32)> = Vec::new();
        let mut own: Vec<u64> = Vec::new();
        let mut blocks_before = 0;
        let (mut new_blocks, mut owned) = (0, 0);
        for step in 0..steps {
            let grow = live.len() < 8 || rng.below(100) < 55;
            if grow {
                let size =
                    (256u64 << rng.below(block.trailing_zeros() as u64 - 6)) + rng.below(4 * KIB);
                let align = 256u64 << rng.below(9);
                let memory_type = [1, 1, 1, 4][rng.below(4) as usize];
                let key = Key {
                    memory_type,
                    class: Class::of(size),
                };
                let room = has_room(&r, key, size, align);
                match r.fit(memory_type, size, align) {
                    Fit::Placed(place) => {
                        assert!(room, "step {step}: placed where the model sees no room");
                        assert_eq!(r.key(place.block), key);
                        assert_eq!(place.offset % align, 0, "step {step}: {place:?} at {align}");
                        assert!(place.offset + size <= block);
                        live.push((place, memory_type));
                    }
                    Fit::NewBlock(asked) => {
                        assert!(
                            !room,
                            "step {step}: a new block asked while one of {key:?} had room"
                        );
                        assert_eq!(asked, key);
                        let b = r.add_block(asked);
                        let place = r.take_in(b, size, align).expect("a new block holds it");
                        assert_eq!(place.offset, 0);
                        live.push((place, memory_type));
                        new_blocks += 1;
                    }
                    Fit::Own => {
                        assert!(size > block);
                        r.own(size);
                        own.push(size);
                        owned += 1;
                    }
                }
            } else if !own.is_empty() && rng.below(10) == 0 {
                let size = own.swap_remove(rng.below(own.len() as u64) as usize);
                r.own_gone(size);
            } else {
                let (place, _) = live.swap_remove(rng.below(live.len() as u64) as usize);
                r.give(place);
            }
            let stats = r.stats();
            assert!(
                stats.blocks >= blocks_before,
                "step {step}: the blocks went from {blocks_before} to {}",
                stats.blocks
            );
            blocks_before = stats.blocks;
            assert_eq!(
                stats.used_bytes,
                live.iter().map(|(p, _)| p.size).sum::<u64>()
            );
            assert_eq!(stats.block_bytes, stats.blocks * block);
            assert_eq!(
                (stats.own, stats.own_bytes),
                (own.len() as u64, own.iter().sum())
            );
            if step % 64 == 0 {
                check_tiling(&r, &live);
            }
        }
        check_tiling(&r, &live);
        assert!(
            new_blocks >= 4 && owned > 0,
            "{new_blocks} new blocks, {owned} with their own memory"
        );
        while !live.is_empty() {
            let (place, _) = live.swap_remove(rng.below(live.len() as u64) as usize);
            r.give(place);
        }
        for b in 0..r.blocks() {
            assert_eq!(r.free_ranges(b), vec![(0, block)], "block {b}");
        }
        let stats = r.stats();
        assert_eq!((stats.blocks, stats.used_bytes), (blocks_before, 0));
        assert_eq!(stats.largest_free, if stats.blocks > 0 { block } else { 0 });
    }

    #[test]
    fn random_takes_and_gives_match_the_model() {
        for seed in 1..=4 {
            random_sequence(seed, 4 << 20, 1_000);
        }
    }
}
