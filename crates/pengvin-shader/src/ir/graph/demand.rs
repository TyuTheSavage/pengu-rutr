use super::tree::Alias;
use super::*;

fn below(v: u64) -> u64 {
    if v == 0 { 0 } else { u64::MAX >> v.leading_zeros() }
}

fn part(op: Op, bits: u8, from: u8, k: usize, n: u64, c: &dyn Fn(usize) -> Option<u64>) -> u64 {
    let all = mask(from);
    let amount = |k: usize| c(k).map(|v| v as u32 & (u32::from(bits) - 1));
    match (op, k) {
        (Op::Copy | Op::Low | Op::Not | Op::Phi, _) => n,
        (Op::And, _) => n & c(1 - k).unwrap_or(u64::MAX),
        (Op::Or, _) => n & !c(1 - k).unwrap_or(0),
        (Op::Xor, _) => n,
        (Op::Add | Op::Sub | Op::Mul | Op::Neg, _) => below(n) & all,
        (Op::Shl | Op::Shr | Op::Sar, 1) => u64::from(bits - 1),
        (Op::Shl, 0) => amount(1).map_or(below(n), |s| n >> s),
        (Op::Shr, 0) => amount(1).map_or(all, |s| n << s & all),
        (Op::Sar, 0) => amount(1).map_or(all, |s| {
            let lost = all & !(all >> s);
            n << s & all | if n & lost != 0 { 1 << (bits - 1) } else { 0 }
        }),
        (Op::BfeU | Op::BfeS | Op::Bfi, 1..) if k == if op == Op::Bfi { 2 } else { 1 } => u64::from(bits - 1),
        (Op::BfeU | Op::BfeS, 0) => match (amount(1), c(2)) {
            (Some(at), Some(w)) => {
                let w = w.min(u64::from(bits) - u64::from(at)) as u8;
                if w == 0 {
                    return 0;
                }
                let sign = op == Op::BfeS && n & !mask(w) != 0;
                (n & mask(w)) << at | if sign { 1 << (at + u32::from(w) - 1) } else { 0 }
            }
            _ => all,
        },
        (Op::Bfi, 0 | 1) => match (amount(2), c(3)) {
            (Some(at), Some(w)) => {
                let field = mask(w.min(u64::from(bits) - u64::from(at)) as u8) << at;
                if k == 0 { n & !field } else { (n & field) >> at }
            }
            _ => all,
        },
        (Op::High, _) => n << bits,
        (Op::Pack, 0) => n & all,
        (Op::Pack, 1) => n >> from,
        (Op::Zext, _) => n & all,
        (Op::Sext, _) => n & all | if n & !all != 0 { 1 << (from - 1) } else { 0 },
        (Op::Rev, _) => n.reverse_bits() >> (64 - bits),
        (Op::Select, 1 | 2) => n,
        (Op::AlignByte, 2) => 3,
        (Op::AlignByte, _) => match c(2) {
            Some(s) => {
                let s = 8 * (s as u32 & 3);
                if k == 1 { n << s & all } else { n << s >> 32 & all }
            }
            None => all,
        },
        (Op::FAbs, _) => n & all >> 1,
        (Op::FNeg, _) => n,
        _ => all,
    }
}

pub(super) fn needs(g: &Graph) -> Vec<u64> {
    let mut need = vec![0u64; g.defs.len()];
    let mut todo: Vec<Ins> = Vec::new();
    let mut queued = vec![false; g.insts.len()];
    let add = |need: &mut Vec<u64>, todo: &mut Vec<Ins>, queued: &mut Vec<bool>, v: Val, n: u64| {
        let old = &mut need[v as usize];
        if n & !*old != 0 {
            *old |= n;
            let i = g.source(v);
            if !std::mem::replace(&mut queued[i as usize], true) {
                todo.push(i);
            }
        }
    };
    for b in g.order() {
        for &i in &g.blocks[b as usize].insts {
            if passes(g.inst(i).op) {
                continue;
            }
            for &v in g.args(i) {
                add(&mut need, &mut todo, &mut queued, v, mask(g.bits(v)));
            }
        }
    }
    for v in g.conditions() {
        add(&mut need, &mut todo, &mut queued, v, 1);
    }
    while let Some(i) = todo.pop() {
        queued[i as usize] = false;
        let inst = *g.inst(i);
        if !passes(inst.op) {
            continue;
        }
        let n = need[inst.out as usize];
        let args = g.args(i);
        for (k, &v) in args.iter().enumerate() {
            let from = g.bits(v);
            let c = |k: usize| args.get(k).and_then(|&v| g.value(v));
            let part = part(inst.op, inst.bits, from, k, n, &c) & mask(from);
            add(&mut need, &mut todo, &mut queued, v, part);
        }
    }
    need
}

fn passes(op: Op) -> bool {
    op.pure() || op == Op::Phi || op == Op::Copy
}

pub(super) fn demand(g: &mut Graph) -> usize {
    let need = needs(g);
    let mut hints = std::mem::take(&mut g.hints);
    hints.retain(|&v, _| need[v as usize] == mask(g.bits(v)));
    g.hints = hints;
    let mut alias = Alias::new(g);
    let mut changed = 0;
    for b in g.order() {
        let list = std::mem::take(&mut g.blocks[b as usize].insts);
        for &i in &list {
            let inst = *g.inst(i);
            if !passes(inst.op) {
                continue;
            }
            let n = need[inst.out as usize];
            let full = mask(inst.bits);
            if n == full {
                continue;
            }
            if n == 0 {
                let zero = g.konst(inst.bits, 0);
                alias.grow(g);
                alias.set(inst.out, zero);
                changed += 1;
                continue;
            }
            let args: Vec<Val> = g.args(i).to_vec();
            let c = |k: usize| g.value(args[k]);
            let mut turn: Option<(Op, Vec<Val>)> = None;
            let mut same = None;
            match inst.op {
                Op::And => {
                    for k in 0..2 {
                        if let Some(m) = c(1 - k)
                            && n & !m == 0
                        {
                            same = Some(args[k]);
                        }
                    }
                }
                Op::Or | Op::Xor | Op::Add => {
                    for k in 0..2 {
                        if let Some(m) = c(1 - k)
                            && (if inst.op == Op::Add { below(n) } else { n }) & m == 0
                        {
                            same = Some(args[k]);
                        }
                    }
                }
                Op::BfeU | Op::BfeS => {
                    if let (Some(at), Some(w)) = (c(1), c(2))
                        && w < inst.bits.into()
                        && n & !mask(w as u8) == 0
                    {
                        let at = at & u64::from(inst.bits - 1);
                        if at == 0 {
                            same = Some(args[0]);
                        } else {
                            turn = Some((Op::Shr, args[..2].to_vec()));
                        }
                    }
                }
                Op::Bfi => {
                    if let (Some(at), Some(w)) = (c(2), c(3))
                        && at < inst.bits.into()
                        && at + w <= inst.bits.into()
                    {
                        let field = mask(w as u8) << at;
                        if n & field == 0 {
                            same = Some(args[0]);
                        } else if n & !field == 0 {
                            turn = Some((Op::Shl, vec![args[1], args[2]]));
                        }
                    }
                }
                Op::Sar => {
                    if let Some(s) = c(1)
                        && n & !(full >> (s & u64::from(inst.bits - 1))) == 0
                    {
                        turn = Some((Op::Shr, args.clone()));
                    }
                }
                Op::Sext if n & !mask(g.bits(args[0])) == 0 => turn = Some((Op::Zext, args.clone())),
                Op::FAbs if n >> (inst.bits - 1) & 1 == 0 => same = Some(args[0]),
                Op::FNeg if n >> (inst.bits - 1) & 1 == 0 => same = Some(args[0]),
                _ => {}
            }
            if let Some(v) = same {
                alias.set(inst.out, v);
                changed += 1;
            } else if let Some((op, args)) = turn {
                g.insts[i as usize].op = op;
                g.set_args(i, &args);
                changed += 1;
            }
        }
        g.blocks[b as usize].insts = list;
    }
    if changed != 0 {
        alias.apply(g);
        g.sweep();
    }
    changed
}
