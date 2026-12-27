use crate::lane::maps::{HashMap, HashSet};

use super::flow::swap_values;
use super::graph::Graph;
use super::ir::*;
use super::pass::needed;

const WORTH_A_TIE: usize = 6;

fn paired(f: &Func, v: V) -> Option<(Pair, Picks)> {
    match f.op(v) {
        Op::Paired(kind, picks) => Some((kind, picks)),
        _ => None,
    }
}

fn home(up: &mut HashMap<V, V>, mut v: V) -> V {
    while let Some(&next) = up.get(&v).filter(|&&next| next != v) {
        if let Some(&last) = up.get(&next) {
            up.insert(v, last);
        }
        v = next;
    }
    v
}

#[derive(Default)]
struct Bill {
    paired: usize,
    split: usize,
    packs: HashSet<V>,
}

pub(super) fn settle(f: &mut Func) -> usize {
    if !f.insts.iter().any(|inst| matches!(inst.op, Op::Paired(..))) {
        return 0;
    }
    let g = Graph::of(f);
    let live = needed(f, &g.order);
    let all: Vec<V> = (0..f.insts.len() as u32).map(V).filter(|&v| live[v.0 as usize]).collect();
    let pairs: Vec<V> = all.iter().copied().filter(|&v| paired(f, v).is_some()).collect();
    let mut up: HashMap<V, V> = pairs.iter().map(|&v| (v, v)).collect();
    for &v in &pairs {
        for &a in f.args(v) {
            if paired(f, a).is_some() {
                let (a, b) = (home(&mut up, a), home(&mut up, v));
                up.insert(a, b);
            }
        }
    }
    let mut bills: HashMap<V, Bill> = HashMap::default();
    for &v in &pairs {
        let bill = bills.entry(home(&mut up, v)).or_default();
        bill.paired += 1;
        bill.split += 2;
        bill.packs.extend(f.args(v).iter().copied().filter(|&a| matches!(f.op(a), Op::PackHalves | Op::HalfBits)));
    }
    let mut kept: HashSet<V> = HashSet::default();
    for &v in &all {
        let half = matches!(f.op(v), Op::HalfOf(_));
        for &a in f.args(v).iter().chain(&f.insts[v.0 as usize].guard) {
            if up.contains_key(&a) {
                if half {
                    let at = home(&mut up, a);
                    bills.entry(at).or_default().paired += 1;
                } else if paired(f, v).is_none() && kept.insert(a) {
                    let at = home(&mut up, a);
                    bills.entry(at).or_default().split += 1;
                }
            }
        }
    }
    let mut swaps: HashMap<V, V> = HashMap::default();
    for &v in &pairs {
        let bill = &bills[&home(&mut up, v)];
        let cost = bill.paired + bill.packs.len();
        if cost < bill.split || cost == bill.split && bill.paired >= WORTH_A_TIE {
            continue;
        }
        let Some((kind, picks)) = paired(f, v) else { continue };
        let args = Args::from_slice(f.args(v));
        let op = match kind {
            Pair::Add => Op::FAdd,
            Pair::Mul => Op::FMul,
            Pair::Fma => Op::Fma,
        };
        let lanes = [0, 1].map(|lane| {
            let of: Args = args
                .iter()
                .enumerate()
                .map(|(k, a)| {
                    let word = swaps.get(a).copied().unwrap_or(*a);
                    let half = f.pure(Op::HalfOf(picks.of(k, lane)), Ty::Half, &[word]);
                    if picks.neg(k) { f.pure(Op::FNeg, Ty::Half, &[half]) } else { half }
                })
                .collect();
            f.pure(op, Ty::Half, &of)
        });
        let word = f.u(Op::PackHalves, &lanes);
        swaps.insert(v, word);
    }
    swap_values(f, &swaps);
    swaps.len()
}
