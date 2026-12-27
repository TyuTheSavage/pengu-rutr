use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default, Clone, Copy)]
pub(crate) struct Mix(u64);

impl Hasher for Mix {
    fn finish(&self) -> u64 {
        self.0 ^ self.0 >> 29
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }

    fn write_u8(&mut self, n: u8) {
        self.write_u64(u64::from(n));
    }

    fn write_u16(&mut self, n: u16) {
        self.write_u64(u64::from(n));
    }

    fn write_u32(&mut self, n: u32) {
        self.write_u64(u64::from(n));
    }

    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(23) ^ n).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

type HashMap<K, V> = std::collections::HashMap<K, V, BuildHasherDefault<Mix>>;

pub(crate) type Bit = u32;

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct Fork {
    test: u16,
    clear: Bit,
    set: Bit,
}

pub(crate) struct Predicates {
    tests: u16,
    room: usize,
    forks: Vec<Fork>,
    ids: HashMap<Fork, Bit>,
    products: HashMap<(Bit, Bit), Bit>,
    halves: HashMap<(Bit, u16, bool), Bit>,
}

impl Default for Predicates {
    fn default() -> Self {
        Self::with_room(4096)
    }
}

impl Predicates {
    pub(crate) fn with_room(room: usize) -> Self {
        Self {
            tests: 0,
            room,
            forks: Vec::new(),
            ids: HashMap::default(),
            products: HashMap::default(),
            halves: HashMap::default(),
        }
    }

    pub(crate) fn test(&mut self, test: u16) -> Option<Bit> {
        self.fork(test, 0, 1)
    }

    pub(crate) fn given(&mut self, id: Bit, test: u16, value: bool) -> Option<Bit> {
        if id < 2 {
            return Some(id);
        }
        let invert = id & 1;
        let id = id ^ invert;
        let node = self.split(id);
        if node.test < test {
            return Some(id ^ invert);
        }
        if node.test == test {
            let half = if value { node.set } else { node.clear };
            return Some(half ^ invert);
        }
        if let Some(&half) = self.halves.get(&(id, test, value)) {
            return Some(half ^ invert);
        }
        let clear = self.given(node.clear, test, value)?;
        let set = self.given(node.set, test, value)?;
        let half = self.fork(node.test, clear, set)?;
        self.halves.insert((id, test, value), half);
        Some(half ^ invert)
    }

    pub(crate) fn without(&mut self, id: Bit, test: u16) -> Option<Bit> {
        let clear = self.given(id, test, false)?;
        let set = self.given(id, test, true)?;
        self.either(clear, set)
    }

    pub(crate) fn choose(&mut self, test: Bit, yes: Bit, no: Bit) -> Option<Bit> {
        let yes = self.and(test, yes)?;
        let no = self.and(test ^ 1, no)?;
        self.either(yes, no)
    }

    pub(crate) fn support(&self, id: Bit, tests: &mut std::collections::BTreeSet<u16>) -> usize {
        let mut seen = std::collections::HashSet::<Bit, BuildHasherDefault<Mix>>::default();
        let mut work = vec![id & !1];
        while let Some(id) = work.pop() {
            if id < 2 || !seen.insert(id) {
                continue;
            }
            let node = self.split(id);
            tests.insert(node.test);
            work.extend([node.clear & !1, node.set & !1]);
        }
        seen.len()
    }

    pub(crate) fn atom(&mut self) -> Option<Bit> {
        if self.tests == 384 {
            return None;
        }
        self.tests += 1;
        self.fork(self.tests, 0, 1)
    }

    fn fork(&mut self, test: u16, clear: Bit, set: Bit) -> Option<Bit> {
        if clear == set {
            return Some(set);
        }
        if self.forks.len() >= self.room {
            return None;
        }
        let invert = clear & 1;
        let key = Fork {
            test,
            clear: clear ^ invert,
            set: set ^ invert,
        };
        let id = self.ids.entry(key).or_insert_with(|| {
            self.forks.push(key);
            self.forks.len() as Bit * 2
        });
        Some(*id ^ invert)
    }

    pub(crate) fn merge(&mut self, test: Bit, clear: Bit, set: Bit) -> Option<Bit> {
        self.fork(self.split(test).test, clear, set)
    }

    fn split(&self, id: Bit) -> Fork {
        let Fork { test, clear, set } = self.forks[(id / 2 - 1) as usize];
        Fork {
            test,
            clear: clear ^ (id & 1),
            set: set ^ (id & 1),
        }
    }

    pub(crate) fn and(&mut self, x: Bit, y: Bit) -> Option<Bit> {
        let (a, b) = (x.min(y), x.max(y));
        if a == 0 || a ^ b == 1 {
            return Some(0);
        }
        if a == 1 || a == b {
            return Some(b);
        }
        if let Some(&v) = self.products.get(&(a, b)) {
            return Some(v);
        }
        if self.products.len() >= 2 * self.room {
            return None;
        }
        let left = self.split(a);
        let right = self.split(b);
        let test = left.test.max(right.test);
        let (a0, a1) = if left.test == test {
            (left.clear, left.set)
        } else {
            (a, a)
        };
        let (b0, b1) = if right.test == test {
            (right.clear, right.set)
        } else {
            (b, b)
        };
        let clear = self.and(a0, b0)?;
        let set = self.and(a1, b1)?;
        let result = self.fork(test, clear, set)?;
        self.products.insert((a, b), result);
        Some(result)
    }

    pub(crate) fn either(&mut self, a: Bit, b: Bit) -> Option<Bit> {
        Some(self.and(a ^ 1, b ^ 1)? ^ 1)
    }

    pub(crate) fn logic(&mut self, op: &str, a: Bit, b: Bit) -> Option<Bit> {
        match op {
            "mov" => Some(a),
            "not" => Some(a ^ 1),
            "and" => self.and(a, b),
            "andn2" => self.and(a, b ^ 1),
            "andn1" => self.and(a ^ 1, b),
            "or" => self.either(a, b),
            "orn1" => self.either(a ^ 1, b),
            "orn2" => self.either(a, b ^ 1),
            "xor" | "xnor" => {
                let l = self.and(a, b ^ 1)?;
                let r = self.and(a ^ 1, b)?;
                Some(self.either(l, r)? ^ u32::from(op == "xnor"))
            }
            "nand" => Some(self.and(a, b)? ^ 1),
            "nor" => Some(self.either(a, b)? ^ 1),
            _ => self.atom(),
        }
    }
}
