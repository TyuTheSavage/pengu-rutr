use super::graph::Graph;
use super::ir::*;
use crate::lane::maps::HashMap;

struct Arms {
    parent: Vec<usize>,
    kept: Vec<HashMap<V, V>>,
}

impl Arms {
    fn own(&mut self, f: &mut Func, arm: usize, v: V) -> V {
        let inst = &f.insts[v.0 as usize];
        if inst.home != NOWHERE || matches!(inst.op, Op::Const(_) | Op::Undef | Op::Push(_) | Op::Literal(_) | Op::Input(_)) {
            return v;
        }
        let mut above = arm;
        loop {
            if let Some(&held) = self.kept[above].get(&v) {
                return held;
            }
            if above == 0 {
                break;
            }
            above = self.parent[above];
        }
        let mut to = v;
        if arm != 0 {
            let mut inst = inst.clone();
            for a in &mut inst.args {
                *a = self.own(f, arm, *a);
            }
            f.insts.push(inst);
            to = V(f.insts.len() as u32 - 1);
        } else {
            for a in inst.args.clone() {
                self.own(f, arm, a);
            }
        }
        self.kept[arm].insert(v, to);
        to
    }
}

fn bare(f: &Func, b: At) -> bool {
    let block = &f.blocks[b as usize];
    block.end == End::Stop && block.body.is_empty() && block.phis.is_empty()
}

fn partings(f: &Func, g: &Graph) -> (Vec<usize>, Vec<usize>) {
    let mut leaves = vec![false; f.blocks.len()];
    for &b in &g.order {
        for to in successors(f.blocks[b as usize].end) {
            let mut a = b;
            while !bare(f, to) && !g.dominates(a, to) {
                leaves[a as usize] = true;
                a = g.idom[a as usize];
            }
        }
    }
    let mut parent = vec![0];
    let mut arm = vec![0; f.blocks.len()];
    let mut starts = vec![0; f.blocks.len()];
    for &b in &g.order {
        arm[b as usize] = if starts[b as usize] != 0 { starts[b as usize] } else { arm[g.idom[b as usize] as usize] };
        let End::If(_, yes, no) = f.blocks[b as usize].end else { continue };
        let ways = [yes, no];
        let own = |&to: &At| f.blocks[to as usize].preds == [b] && !leaves[to as usize] && !bare(f, to);
        if yes != no && ways.iter().all(own) {
            for to in ways {
                starts[to as usize] = parent.len();
                parent.push(arm[b as usize]);
            }
        }
    }
    (parent, arm)
}

pub(super) fn keep_apart(f: &mut Func) {
    let g = Graph::of(f);
    let (parent, arm) = partings(f, &g);
    if parent.len() == 1 {
        return;
    }
    let mut blocks: Vec<Vec<At>> = vec![Vec::new(); parent.len()];
    g.order.iter().for_each(|&b| blocks[arm[b as usize]].push(b));
    let mut arms = Arms { kept: vec![HashMap::default(); parent.len()], parent };
    for (own, blocks) in blocks.iter().enumerate() {
        for &b in blocks {
            for v in f.blocks[b as usize].body.clone() {
                for k in 0..f.insts[v.0 as usize].args.len() {
                    let a = f.insts[v.0 as usize].args[k];
                    f.insts[v.0 as usize].args[k] = arms.own(f, own, a);
                }
                if let Some(guard) = f.insts[v.0 as usize].guard {
                    f.insts[v.0 as usize].guard = Some(arms.own(f, own, guard));
                }
            }
            for to in successors(f.blocks[b as usize].end) {
                for k in 0..f.blocks[to as usize].preds.len() {
                    if f.blocks[to as usize].preds[k] != b {
                        continue;
                    }
                    for p in f.blocks[to as usize].phis.clone() {
                        let a = f.insts[p.0 as usize].args[k];
                        f.insts[p.0 as usize].args[k] = arms.own(f, own, a);
                    }
                }
            }
            if let End::If(c, yes, no) = f.blocks[b as usize].end {
                let c = arms.own(f, own, c);
                f.blocks[b as usize].end = End::If(c, yes, no);
            }
        }
    }
}
