use std::collections::HashMap;

pub(crate) type Bit = u32;

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct Fork {
    test: u16,
    clear: Bit,
    set: Bit,
}

#[derive(Default)]
pub(crate) struct Predicates {
    tests: u16,
    forks: Vec<Fork>,
    ids: HashMap<Fork, Bit>,
    products: HashMap<(Bit, Bit), Bit>,
}

impl Predicates {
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
        if self.forks.len() >= 4096 {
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
        if self.products.len() >= 8192 {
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
