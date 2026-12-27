use super::tree::Shape;
use super::*;

pub(super) fn verify(g: &Graph) -> Fallible<()> {
    let shape = Shape::new(g);
    let mut at = vec![(NONE, 0u32); g.insts.len()];
    for &b in &shape.order {
        for (k, &i) in g.blocks[b as usize].insts.iter().enumerate() {
            if at[i as usize].0 != NONE || g.inst(i).block != b {
                refuse!("instruction {i} is in two places");
            }
            at[i as usize] = (b, k as u32);
        }
    }
    let seen = |v: Val, b: Blk, k: u32| {
        let i = g.source(v);
        if g.inst(i).block == NOWHERE {
            return true;
        }
        let (home, j) = at[i as usize];
        home != NONE && if home == b { j < k } else { shape.dominates(home, b) }
    };
    for &b in &shape.order {
        if !shape.reachable(b) {
            continue;
        }
        let preds = &g.blocks[b as usize].preds;
        let mut phis = true;
        for (k, &i) in g.blocks[b as usize].insts.iter().enumerate() {
            let inst = g.inst(i);
            let args = g.args(i);
            let sound = if inst.op == Op::Phi {
                phis && args.len() == preds.len()
                    && args.iter().zip(preds).all(|(&v, &p)| g.bits(v) == inst.bits && (!shape.reachable(p) || seen(v, p, u32::MAX)))
            } else {
                phis = false;
                args.iter().all(|&v| seen(v, b, k as u32))
            };
            if !sound {
                refuse!("instruction {i}, {:?}, reads what is not there", inst.op);
            }
        }
    }
    tests(g, &g.body, &seen)
}

fn tests(g: &Graph, region: &[Node], seen: &dyn Fn(Val, Blk, u32) -> bool) -> Fallible<()> {
    let mut last = NONE;
    for node in region {
        match *node {
            Node::Block(b) => last = b,
            Node::If(i) => {
                let branch = &g.ifs[i as usize];
                if last == NONE || !seen(branch.cond, last, u32::MAX) {
                    refuse!("a branch reads what is not there");
                }
                for arm in &branch.arms {
                    tests(g, arm, seen)?;
                }
            }
            Node::Loop(l) => tests(g, &g.loops[l as usize].body, seen)?,
        }
    }
    Ok(())
}
