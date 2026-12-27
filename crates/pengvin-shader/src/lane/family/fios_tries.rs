use crate::lane::maps::{HashMap, HashSet};

use super::super::flow::{Swap, drop_pred, swap_uses};
use super::super::ir::*;
use super::super::{Refused, refuse};
use super::{Idiom, Seen, Site, Turns};
use crate::spirv::{ShaderOptions, ShaderStage};

const MOST_COPIES: u32 = 5;
const MOST_READS: usize = 32;
const MOST_WORK: usize = 1200;

pub(super) struct Tries;

struct Turn {
    map: HashMap<V, V>,
    left: V,
    edges: Vec<V>,
}

fn asks_memory(seen: &Seen, l: &Turns, c: V, moving: &HashSet<V>) -> bool {
    let f = seen.f;
    let mut stack = vec![c];
    let mut known = HashSet::default();
    while let Some(v) = stack.pop() {
        if moving.contains(&v) {
            return true;
        }
        let inst = &f.insts[v.0 as usize];
        let own = inst.home == NOWHERE || inst.op == Op::Phi && inst.home != l.header && l.has(inst.home);
        if known.insert(v) && own {
            stack.extend(inst.args.iter().copied());
        }
    }
    false
}

fn tried(seen: &Seen, l: &Turns) -> Option<Site> {
    let f = seen.f;
    let before = l.before?;
    let alone = !seen.loops().iter().any(|other| other.header != l.header && l.has(other.header));
    if !alone || f.blocks[before as usize].end != End::Jump(l.header) || l.exits.len() < 2 {
        return None;
    }
    let count = l.count.as_ref()?;
    let copies = count.most? + u32::from(!count.past);
    if !(2..=MOST_COPIES).contains(&copies) {
        return None;
    }
    let inside = |v: V| l.has(seen.early(v));
    let mut moving = HashSet::default();
    let mut values = Vec::new();
    for &b in &l.blocks {
        let block = &f.blocks[b as usize];
        values.extend(block.phis.iter().copied().filter(|p| seen.live[p.0 as usize]));
        for &v in block.body.iter().filter(|v| seen.live[v.0 as usize]) {
            let inst = &f.insts[v.0 as usize];
            let still = !inst.args.iter().any(|&a| inside(a));
            let safe = match inst.op {
                Op::Memory { coherent: false, .. } => f.constant(inst.args[1]).is_none(),
                op => op.fixed_read() && still,
            };
            if inst.guard.is_some() || !safe {
                return None;
            }
            if !still {
                moving.insert(v);
            }
            values.push(v);
        }
    }
    let floats = |&(k, inst): &(usize, &Inst)| seen.live[k] && inst.home == NOWHERE && inside(V(k as u32));
    let work = f.insts.iter().enumerate().filter(floats).count();
    let searches = l.exits.iter().any(|&(b, _)| match f.blocks[b as usize].end {
        End::If(c, ..) => b != count.test && asks_memory(seen, l, c, &moving),
        _ => false,
    });
    if !searches || moving.len() * copies as usize > MOST_READS || work * copies as usize > MOST_WORK {
        return None;
    }
    let mut words = vec![copies, l.blocks.len() as u32];
    words.extend(&l.blocks);
    words.extend(l.exits.iter().flat_map(|&(from, to)| [from, to]));
    Some(Site { entry: before, exit: l.header, values, words })
}

pub(super) fn mapped(f: &mut Func, map: &HashMap<V, V>, v: V) -> V {
    Swap::new(map).map(f, v)
}

fn ways_in(f: &Func, inside: &HashSet<At>, b: At) -> Vec<(usize, At)> {
    f.blocks[b as usize].preds.iter().copied().enumerate().filter(|way| inside.contains(&way.1)).collect()
}

pub(super) fn edge(f: &mut Func, on: &HashMap<At, V>, map: &HashMap<V, V>, from: At, to: At) -> V {
    let Some(&own) = on.get(&from) else { return f.yes(false) };
    match f.blocks[from as usize].end {
        End::If(c, yes, no) if yes != no => {
            let c = mapped(f, map, c);
            let c = if yes == to { c } else { f.not(c) };
            f.and(own, c)
        }
        _ => own,
    }
}

pub(super) fn picked(f: &mut Func, map: &HashMap<V, V>, phi: V, ways: &[(usize, V)]) -> V {
    let args = Args::from_slice(f.args(phi));
    let mut all = None;
    for &(k, on) in ways {
        let own = mapped(f, map, args[k]);
        all = Some(match all {
            None => own,
            Some(all) => f.select(on, own, all),
        });
    }
    all.unwrap_or_else(|| {
        let ty = f.ty(phi);
        f.undef(ty)
    })
}

fn any(f: &mut Func, all: &[V]) -> V {
    let none = f.yes(false);
    all.iter().fold(none, |held, &on| f.or(held, on))
}

fn settled(f: &mut Func, turns: &[Turn], values: &[V]) -> V {
    let mut all = values[values.len() - 1];
    for (turn, &value) in turns.iter().zip(values).rev().skip(1) {
        all = f.select(turn.left, value, all);
    }
    all
}

impl Idiom for Tries {
    fn name(&self) -> &'static str {
        "a few tries read side by side"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        if seen.opts.stage != ShaderStage::Compute {
            return Vec::new();
        }
        seen.loops().iter().find_map(|l| tried(seen, l)).into_iter().collect()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let (before, header) = (site.entry, site.exit);
        let [copies, count, words @ ..] = &site.words[..] else { return refuse("tries nobody counted") };
        let (blocks, exits) = words.split_at(*count as usize);
        let exits: Vec<(At, At)> = exits.chunks(2).map(|e| (e[0], e[1])).collect();
        let inside: HashSet<At> = blocks.iter().copied().collect();
        let held: HashSet<V> = site.values.iter().copied().collect();
        let Some(first) = f.blocks[header as usize].preds.iter().position(|&p| p == before) else { return refuse("tries entered another way") };
        let phis = f.blocks[header as usize].phis.clone();
        let mut state: HashMap<V, V> = phis.iter().map(|&p| (p, f.args(p)[first])).collect();
        let mut made: HashMap<(Op, Args), V> = HashMap::default();
        let mut turns: Vec<Turn> = Vec::new();
        for _ in 0..*copies {
            let mut map = state.clone();
            let mut on = HashMap::from_iter([(header, f.yes(true))]);
            for &b in blocks {
                if b != header {
                    let ways: Vec<(usize, V)> = ways_in(f, &inside, b).into_iter().map(|(k, p)| (k, edge(f, &on, &map, p, b))).collect();
                    let ons: Vec<V> = ways.iter().map(|way| way.1).collect();
                    let here = any(f, &ons);
                    on.insert(b, here);
                    for phi in f.blocks[b as usize].phis.clone() {
                        let value = picked(f, &map, phi, &ways);
                        map.insert(phi, value);
                    }
                }
                for v in f.blocks[b as usize].body.clone() {
                    if !held.contains(&v) {
                        continue;
                    }
                    let inst = f.insts[v.0 as usize].clone();
                    let args: Args = inst.args.iter().map(|&a| mapped(f, &map, a)).collect();
                    let read = match made.get(&(inst.op, args.clone())) {
                        Some(&read) => read,
                        None => {
                            let read = f.anchor(before, inst.op, inst.ty, &args);
                            f.insts[read.0 as usize].exact = inst.exact;
                            made.insert((inst.op, args), read);
                            read
                        }
                    };
                    map.insert(v, read);
                }
            }
            let edges: Vec<V> = exits.iter().map(|&(from, to)| edge(f, &on, &map, from, to)).collect();
            let left = any(f, &edges);
            let back: Vec<(usize, V)> = ways_in(f, &inside, header).into_iter().map(|(k, p)| (k, edge(f, &on, &map, p, header))).collect();
            state = phis.iter().map(|&p| (p, picked(f, &map, p, &back))).collect();
            turns.push(Turn { map, left, edges });
        }

        let mut owned = HashMap::default();
        for &v in &site.values {
            let ty = f.ty(v);
            let hole = f.undef(ty);
            let each: Vec<V> = turns.iter().map(|turn| turn.map.get(&v).copied().unwrap_or(hole)).collect();
            owned.insert(v, settled(f, &turns, &each));
        }
        let mut targets: Vec<At> = Vec::new();
        for &(_, to) in &exits {
            if !targets.contains(&to) {
                targets.push(to);
            }
        }
        let mut arrivals: Vec<(V, Vec<V>)> = Vec::new();
        for &to in &targets {
            let mine: Vec<(usize, At)> = exits.iter().enumerate().filter(|(_, exit)| exit.1 == to).map(|(j, exit)| (j, exit.0)).collect();
            let gone: Vec<V> = turns
                .iter()
                .map(|turn| {
                    let ons: Vec<V> = mine.iter().map(|&(j, _)| turn.edges[j]).collect();
                    any(f, &ons)
                })
                .collect();
            let gone = settled(f, &turns, &gone);
            let mut places = Vec::new();
            for &(j, from) in &mine {
                let Some(k) = f.blocks[to as usize].preds.iter().position(|&p| p == from) else { return refuse("tries that leave another way") };
                places.push((j, k));
            }
            let mut values = Vec::new();
            for phi in f.blocks[to as usize].phis.clone() {
                let each: Vec<V> = turns
                    .iter()
                    .map(|turn| {
                        let ways: Vec<(usize, V)> = places.iter().map(|&(j, k)| (k, turn.edges[j])).collect();
                        picked(f, &turn.map, phi, &ways)
                    })
                    .collect();
                values.push(settled(f, &turns, &each));
            }
            arrivals.push((gone, values));
        }

        for &(from, to) in &exits {
            drop_pred(f, to, from);
        }
        drop_pred(f, header, before);
        for &b in blocks {
            f.blocks[b as usize].end = End::Open;
            f.blocks[b as usize].preds.clear();
            f.blocks[b as usize].phis.clear();
        }
        f.blocks[before as usize].end = End::Open;
        let last = targets.len() - 1;
        let mut at = before;
        if last == 0 {
            f.end(at, End::Jump(targets[0]));
        }
        for k in 0..last {
            let next = if k + 1 == last { targets[last] } else { f.block() };
            f.end(at, End::If(arrivals[k].0, targets[k], next));
            at = next;
        }
        for (&to, (_, values)) in targets.iter().zip(&arrivals) {
            for (phi, &value) in f.blocks[to as usize].phis.clone().into_iter().zip(values) {
                f.insts[phi.0 as usize].args.push(value);
            }
        }
        swap_uses(f, &owned, |b| !inside.contains(&b), &HashSet::default());
        Ok(())
    }
}
