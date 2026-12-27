const CROWDED: u32 = 32;

#[derive(Default)]
pub(super) struct Cells {
    at: Vec<u64>,
    held: Vec<u32>,
    set: Vec<u64>,
    some: Vec<u64>,
    ends: Vec<(u64, u32)>,
}

impl Cells {
    pub(super) fn lay(&mut self, parts: impl Iterator<Item = (usize, (u64, u64))>, spots: &mut [(u32, u32)]) {
        self.ends.clear();
        self.at.clear();
        self.ends.extend(parts.flat_map(|(part, (start, end))| [(start, 2 * part as u32), (end, 2 * part as u32 + 1)]));
        self.ends.sort_unstable();
        for &(at, side) in &self.ends {
            if self.at.last() != Some(&at) {
                self.at.push(at);
            }
            let spot = &mut spots[side as usize / 2];
            *if side % 2 == 0 { &mut spot.0 } else { &mut spot.1 } = self.at.len() as u32 - 1;
        }
        let words = self.at.len().div_ceil(64);
        self.held.clear();
        self.held.resize(self.at.len(), 0);
        self.set.clear();
        self.set.resize(words, 0);
        self.some.clear();
        self.some.resize(words.div_ceil(64), 0);
    }

    pub(super) fn bytes(&self, start: u32, end: u32) -> u64 {
        self.at[end as usize] - self.at[start as usize]
    }

    pub(super) fn get(&self, at: u32) -> Option<u32> {
        (self.set[at as usize / 64] >> (at % 64) & 1 != 0).then(|| self.held[at as usize])
    }

    pub(super) fn put(&mut self, at: u32, piece: u32) {
        self.held[at as usize] = piece;
        self.set[at as usize / 64] |= 1 << (at % 64);
        self.some[at as usize / 4096] |= 1 << (at / 64 % 64);
    }

    pub(super) fn take(&mut self, at: u32) -> Option<u32> {
        let held = self.get(at)?;
        let word = &mut self.set[at as usize / 64];
        *word &= !(1 << (at % 64));
        if *word == 0 {
            self.some[at as usize / 4096] &= !(1 << (at / 64 % 64));
        }
        Some(held)
    }

    pub(super) fn before(&self, at: u32) -> Option<u32> {
        let below = |word: u64, bit: usize| word & ((1 << bit) - 1);
        let mut word = at as usize / 64;
        let mut left = below(self.set[word], at as usize % 64);
        if left == 0 {
            let mut group = word / 64;
            let mut words = below(self.some[group], word % 64);
            while words == 0 {
                group = group.checked_sub(1)?;
                words = self.some[group];
            }
            word = group * 64 + words.ilog2() as usize;
            left = self.set[word];
        }
        Some(self.held[word * 64 + left.ilog2() as usize])
    }

    pub(super) fn next(&self, from: u32, end: u32) -> Option<(u32, u32)> {
        if from >= end {
            return None;
        }
        let mut word = from as usize / 64;
        let mut left = self.set[word] >> (from % 64) << (from % 64);
        let last = (end as usize - 1) / 64;
        while left == 0 {
            word += 1;
            if word > last {
                return None;
            }
            left = self.set[word];
        }
        let at = (word * 64) as u32 + left.trailing_zeros();
        (at < end).then(|| (at, self.held[at as usize]))
    }

    pub(super) fn crowded(&self, start: u32, end: u32) -> bool {
        if end - start <= CROWDED {
            return false;
        }
        let (first, last) = (start as usize / 64, (end as usize - 1) / 64);
        let mut count = 0;
        for word in first..=last {
            let mut held = self.set[word];
            if word == first {
                held = held >> (start % 64) << (start % 64);
            }
            if word == last {
                held &= u64::MAX >> (63 - (end - 1) % 64);
            }
            count += held.count_ones();
            if count > CROWDED {
                return true;
            }
        }
        false
    }
}
