use super::ir::*;

pub(super) const NONE: u32 = u32::MAX;

#[derive(Default)]
pub(super) struct Graph {
    pub order: Vec<At>,
    pub number: Vec<u32>,
    pub idom: Vec<At>,
    pub depth: Vec<u32>,
    within: Vec<(u32, u32)>,
}

impl Graph {
    pub fn of(f: &Func) -> Self {
        let n = f.blocks.len();
        let mut number = vec![NONE; n];
        let mut seen = vec![false; n];
        let mut order = Vec::with_capacity(n);
        let mut stack: Vec<(At, usize)> = vec![(0, 0)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match successors(f.blocks[b as usize].end).get(k) {
                Some(&to) if !seen[to as usize] => {
                    seen[to as usize] = true;
                    stack.push((to, 0));
                }
                Some(_) => {}
                None => {
                    order.push(b);
                    stack.pop();
                }
            }
        }
        order.reverse();
        for (k, &b) in order.iter().enumerate() {
            number[b as usize] = k as u32;
        }
        let mut idom = vec![NONE; n];
        idom[0] = 0;
        let mut again = true;
        while again {
            again = false;
            for &b in &order[1..] {
                let mut best = NONE;
                for &p in &f.blocks[b as usize].preds {
                    if number[p as usize] == NONE || idom[p as usize] == NONE {
                        continue;
                    }
                    if best == NONE {
                        best = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, best);
                    while x != y {
                        while number[x as usize] > number[y as usize] {
                            x = idom[x as usize];
                        }
                        while number[y as usize] > number[x as usize] {
                            y = idom[y as usize];
                        }
                    }
                    best = x;
                }
                if idom[b as usize] != best {
                    idom[b as usize] = best;
                    again = true;
                }
            }
        }
        let mut depth = vec![0; n];
        for &b in &order[1..] {
            depth[b as usize] = depth[idom[b as usize] as usize] + 1;
        }
        let mut within = vec![(0, 0); n];
        for &b in &order {
            within[b as usize].1 = 1;
        }
        for &b in order[1..].iter().rev() {
            within[idom[b as usize] as usize].1 += within[b as usize].1;
        }
        let mut next = vec![0; n];
        for &b in &order {
            let size = within[b as usize].1;
            let up = idom[b as usize] as usize;
            let first = if b == 0 { 0 } else { next[up] };
            next[up] = first + size;
            within[b as usize] = (first, first + size);
            next[b as usize] = first + 1;
        }
        Self { order, number, idom, depth, within }
    }

    pub fn reached(&self, b: At) -> bool {
        self.number[b as usize] != NONE
    }

    pub fn dominates(&self, a: At, b: At) -> bool {
        let ((first, end), (at, _)) = (self.within[a as usize], self.within[b as usize]);
        a == b || (first..end).contains(&at)
    }

    pub fn common(&self, mut a: At, mut b: At) -> At {
        while a != b {
            if self.depth[a as usize] >= self.depth[b as usize] {
                a = self.idom[a as usize];
            } else {
                b = self.idom[b as usize];
            }
        }
        a
    }

    pub fn loops(&self, f: &Func) -> Vec<Loop> {
        let mut out: Vec<Loop> = Vec::new();
        for &h in &self.order {
            let latches: Vec<At> =
                f.blocks[h as usize].preds.iter().copied().filter(|&p| self.reached(p) && self.dominates(h, p)).collect();
            if latches.is_empty() {
                continue;
            }
            let mut inside = vec![false; f.blocks.len()];
            inside[h as usize] = true;
            let mut size = 1;
            let mut stack = latches.clone();
            while let Some(b) = stack.pop() {
                if inside[b as usize] || !self.reached(b) {
                    continue;
                }
                inside[b as usize] = true;
                size += 1;
                stack.extend(f.blocks[b as usize].preds.iter().copied());
            }
            out.push(Loop { header: h, latches, inside, size });
        }
        out
    }

    pub fn reducible(&self, f: &Func) -> bool {
        self.order.iter().all(|&b| {
            successors(f.blocks[b as usize].end)
                .iter()
                .all(|&to| self.number[to as usize] > self.number[b as usize] || self.dominates(to, b))
        })
    }
}

pub(super) struct Loop {
    pub header: At,
    pub latches: Vec<At>,
    pub inside: Vec<bool>,
    pub size: usize,
}

impl Loop {
    pub fn has(&self, b: At) -> bool {
        self.inside.get(b as usize).copied().unwrap_or(false)
    }
}

pub(super) fn nesting(f: &Func, loops: &[Loop]) -> Vec<u32> {
    (0..f.blocks.len()).map(|b| loops.iter().filter(|l| l.inside[b]).count() as u32).collect()
}
