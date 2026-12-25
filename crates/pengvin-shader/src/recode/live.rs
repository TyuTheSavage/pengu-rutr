use super::{Arg, Block, Inst};

#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub(crate) struct Set(pub [u64; 4]);

impl Set {
    pub(crate) const ALL: Self = Self([u64::MAX; 4]);

    pub(crate) fn has(&self, r: u16) -> bool {
        r < 256 && self.0[usize::from(r / 64)] >> (r % 64) & 1 != 0
    }

    pub(crate) fn put(&mut self, r: u16) {
        if r < 256 {
            self.0[usize::from(r / 64)] |= 1 << (r % 64);
        }
    }

    pub(crate) fn cut(&mut self, r: u16) {
        if r < 256 {
            self.0[usize::from(r / 64)] &= !(1 << (r % 64));
        }
    }

    pub(crate) fn join(&mut self, other: &Self) {
        for (a, b) in self.0.iter_mut().zip(other.0) {
            *a |= b;
        }
    }

    pub(crate) fn without(&self, other: &Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] & !other.0[i]))
    }

    pub(crate) fn members(self) -> impl Iterator<Item = u16> {
        self.0.into_iter().zip([0, 64, 128, 192]).flat_map(|(mut word, first)| {
            std::iter::from_fn(move || {
                let r = (word != 0).then(|| word.trailing_zeros() as u16)?;
                word &= word - 1;
                Some(first + r)
            })
        })
    }

    pub(crate) fn meet(&mut self, other: &Self) {
        for (a, b) in self.0.iter_mut().zip(other.0) {
            *a &= b;
        }
    }
}

pub(crate) fn back(set: &mut Set, inst: &Inst) {
    for d in &inst.defs {
        d.sgprs().for_each(|r| set.cut(r));
    }
    for a in &inst.args {
        a.sgprs().for_each(|r| set.put(r));
    }
}

pub(crate) fn whole(inst: &Inst) -> bool {
    inst.format.vector() && inst.extra.0[1] == 0 && inst.extra.0[2] == 0
}

pub(crate) fn back_vector(set: &mut Set, inst: &Inst, full: bool) {
    if full && whole(inst) {
        for d in &inst.defs {
            d.vgprs().for_each(|r| set.cut(r));
        }
    }
    for a in &inst.args {
        a.vgprs().for_each(|r| set.put(r));
    }
}

pub(crate) fn exits(blocks: &[Block], entry: &[Set], b: usize) -> Set {
    let mut set = Set::default();
    for &next in &blocks[b].next {
        set.join(&entry[next]);
    }
    set
}

pub(crate) fn entries(blocks: &[Block], step: impl Fn(&mut Set, &Inst)) -> Vec<Set> {
    let mut entry = vec![Set::default(); blocks.len()];
    let mut again = true;
    while again {
        again = false;
        for b in (0..blocks.len()).rev() {
            let mut set = exits(blocks, &entry, b);
            for inst in blocks[b].insts.iter().rev() {
                step(&mut set, inst);
            }
            if set != entry[b] {
                entry[b] = set;
                again = true;
            }
        }
    }
    entry
}

pub(crate) fn after(insts: &[Inst], end: Set, step: impl Fn(&mut Set, &Inst)) -> Vec<Set> {
    let mut sets = vec![end; insts.len() + 1];
    let mut set = end;
    for (i, inst) in insts.iter().enumerate().rev() {
        step(&mut set, inst);
        sets[i] = set;
    }
    sets
}

pub(crate) fn reached(blocks: &[Block]) -> Vec<bool> {
    let mut seen = vec![false; blocks.len()];
    let mut list = vec![0];
    while let Some(b) = list.pop() {
        if !std::mem::replace(&mut seen[b], true) {
            list.extend(&blocks[b].next);
        }
    }
    seen
}

pub(crate) fn preceding(blocks: &[Block]) -> Vec<Vec<usize>> {
    let mut from = vec![Vec::new(); blocks.len()];
    for (b, block) in blocks.iter().enumerate() {
        for &next in &block.next {
            from[next].push(b);
        }
    }
    from
}

pub(crate) struct Free {
    list: Vec<u16>,
}

impl Free {
    pub(crate) fn new(busy: &Set, held: &Set, limit: u16) -> Self {
        Self { list: (0..limit).filter(|&r| !busy.has(r) && !held.has(r)).collect() }
    }

    pub(crate) fn one(&mut self) -> Option<u16> {
        self.list.pop()
    }

    pub(crate) fn pair(&mut self) -> Option<u16> {
        let at = self.list.windows(2).rposition(|w| w[0] % 2 == 0 && w[1] == w[0] + 1)?;
        let first = self.list.remove(at);
        self.list.remove(at);
        Some(first)
    }

    pub(crate) fn four(&mut self) -> Option<u16> {
        let at = self.list.windows(4).rposition(|w| w[0] % 4 == 0 && w[3] == w[0] + 3)?;
        let first = self.list[at];
        self.list.drain(at..at + 4);
        Some(first)
    }

    pub(crate) fn mask(&mut self, dwords: u8) -> Option<Arg> {
        let r = if dwords == 2 { self.pair() } else { self.one() }?;
        Some(super::s(r, dwords))
    }
}
