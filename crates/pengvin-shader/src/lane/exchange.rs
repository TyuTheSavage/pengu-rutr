use crate::lane::maps::{HashMap, HashSet};

use super::flow::swap_values;
use super::ir::*;
use super::meet::WORDS;

#[derive(Default)]
struct Packet {
    requests: Args,
    words: Args,
}

impl Packet {
    fn waits_for(&self, f: &Func, v: V) -> bool {
        let mut seen = HashSet::default();
        let mut stack = Args::from_slice(f.args(v));
        while let Some(x) = stack.pop() {
            if self.requests.contains(&x) {
                return true;
            }
            if f.insts[x.0 as usize].home == NOWHERE && !f.args(x).is_empty() && seen.insert(x) {
                stack.extend_from_slice(f.args(x));
            }
        }
        false
    }

    fn accepts(&self, f: &Func, v: V) -> bool {
        let inst = &f.insts[v.0 as usize];
        if inst.guard.is_some() || !matches!(inst.op, Op::Meet | Op::MaskWord(0) | Op::HalfMask | Op::ReduceHalf(_) | Op::ReadLane) {
            return false;
        }
        if inst.op == Op::Meet && self.words.len() + inst.args.iter().filter(|x| !self.words.contains(x)).count() > WORDS as usize {
            return false;
        }
        !self.waits_for(f, v)
    }

    fn push(&mut self, f: &Func, v: V) {
        self.requests.push(v);
        for &word in f.args(v) {
            if !self.words.contains(&word) {
                self.words.push(word);
            }
        }
    }

    fn finish(&mut self, f: &mut Func, b: At, body: &mut Vec<V>, map: &mut HashMap<V, Args>) {
        let Some(&first) = self.requests.first() else { return };
        if self.requests.len() == 1 && self.words.len() == f.args(first).len() {
            body.push(first);
        } else {
            let words = std::mem::take(&mut self.words);
            let together = f.raw(Op::Meet, Ty::Words(words.len() as u8), words, b);
            body.push(together);
            let parts: Args = (0..f.args(together).len() as u8).map(|i| f.part(together, i)).collect();
            for &old in &self.requests {
                let lanes = f.args(old).iter().map(|word| parts[f.args(together).iter().position(|x| x == word).unwrap()]);
                map.insert(old, lanes.collect());
            }
        }
        self.requests.clear();
        self.words.clear();
    }
}

pub(super) fn pack(f: &mut Func) {
    let mut map = HashMap::default();
    for i in 0..f.blocks.len() {
        if !f.blocks[i].body.iter().any(|&v| f.op(v) == Op::Meet) {
            continue;
        }
        let old = std::mem::take(&mut f.blocks[i].body);
        let mut body = Vec::with_capacity(old.len());
        let mut pending = Packet::default();
        for v in old {
            if !pending.requests.is_empty() && !pending.accepts(f, v) {
                pending.finish(f, i as At, &mut body, &mut map);
            }
            if f.op(v) == Op::Meet {
                pending.push(f, v);
            } else {
                body.push(v);
            }
        }
        pending.finish(f, i as At, &mut body, &mut map);
        f.blocks[i].body = body;
    }
    if map.is_empty() {
        return;
    }
    let mut swaps = HashMap::default();
    for (i, inst) in f.insts.iter().enumerate() {
        if let Op::Part(k) = inst.op
            && let Some(parts) = map.get(&inst.args[0])
        {
            swaps.insert(V(i as u32), parts[usize::from(k)]);
        }
    }
    swap_values(f, &swaps);
}
