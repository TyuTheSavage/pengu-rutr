const RECENT: u32 = 1 << 11;
const WORDS: usize = RECENT as usize / 64;

#[derive(Default)]
pub(super) struct Closure {
    rows: Vec<[u64; WORDS]>,
    of: Vec<u32>,
}

fn place(id: u32) -> (usize, usize, u64) {
    let at = (id % RECENT) as usize;
    (at, at / 64, 1 << (at % 64))
}

impl Closure {
    pub(super) fn open(&mut self, id: u32) {
        if self.rows.is_empty() {
            self.rows.resize(RECENT as usize, [0; WORDS]);
            self.of.resize(RECENT as usize, 0);
        }
        let (row, ..) = place(id);
        (self.rows[row], self.of[row]) = ([0; WORDS], id);
    }

    pub(super) fn has(&self, id: u32, earlier: u32) -> bool {
        let (row, (_, word, bit)) = (place(id).0, place(earlier));
        id.wrapping_sub(earlier) < RECENT && self.of.get(row) == Some(&id) && self.rows[row][word] & bit != 0
    }

    pub(super) fn follow(&mut self, id: u32, earlier: u32, whole: bool) {
        let apart = id.wrapping_sub(earlier);
        if apart == 0 || apart >= RECENT {
            return;
        }
        let (own, last, _) = place(id);
        let (from, first, bit) = place(earlier.wrapping_add(1));
        let [into, other] = self.rows.get_disjoint_mut([own, place(earlier).0]).unwrap();
        let (low, high) = (bit - 1, !(u64::MAX >> (63 - own % 64)));
        if from <= own {
            or(&mut into[..first], &other[..first]);
            or(&mut into[last + 1..], &other[last + 1..]);
            if first == last {
                into[first] |= other[first] & (low | high);
            } else {
                into[first] |= other[first] & low;
                into[last] |= other[last] & high;
            }
        } else if first == last {
            into[last] |= other[last] & high & low;
        } else {
            or(&mut into[last + 1..first], &other[last + 1..first]);
            into[last] |= other[last] & high;
            into[first] |= other[first] & low;
        }
        if whole {
            let (_, word, bit) = place(earlier);
            into[word] |= bit;
        }
    }
}

fn or(into: &mut [u64], from: &[u64]) {
    into.iter_mut().zip(from).for_each(|(into, from)| *into |= from);
}
