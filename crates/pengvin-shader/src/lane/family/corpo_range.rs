use crate::lane::maps::{HashMap, HashSet};

use super::super::flow::Swap;
use super::super::ir::*;
use super::super::pass::{Among, learn, under};
use super::super::{Refused, refuse};
use super::corpo_ways::Ways;
use super::{Idiom, Seen, Site, Turns};
use crate::spirv::{ShaderOptions, ShaderStage};

const WARP: u32 = 32;
const FEWEST_ROWS: u32 = 4;
const MOST_BLOCKS: usize = 4;
const MOST_WORDS: usize = 4;

pub(super) struct Range;

struct Reads<'s, 'a> {
    seen: &'s Seen<'a>,
    turns: &'s Turns,
    loads: Vec<V>,
}

impl Reads<'_, '_> {
    fn part(&self, v: V) -> bool {
        let f = self.seen.f;
        matches!(f.op(v), Op::Part(_)) && self.loads.contains(&f.args(v)[0])
    }

    fn rests(&self, v: V, given: &HashSet<V>, parts: bool, even: bool) -> bool {
        let f = self.seen.f;
        let mut stack = vec![v];
        let mut met = HashSet::default();
        while let Some(v) = stack.pop() {
            if !met.insert(v) || given.contains(&v) || f.constant(v).is_some() || parts && self.part(v) {
                continue;
            }
            let inst = &f.insts[v.0 as usize];
            if inst.home == NOWHERE && !inst.args.is_empty() {
                stack.extend(inst.args.iter().copied());
            } else if inst.home != NOWHERE && self.turns.has(inst.home) || even && !self.seen.even(v, Among::Wave) {
                return false;
            }
        }
        true
    }
}

fn kept(seen: &Seen, turns: &Turns, others: &[V], latch: At, way: (usize, usize)) -> bool {
    if others.is_empty() {
        return true;
    }
    let f = seen.f;
    let ways = Ways::of(seen);
    let mut facts = ways.known(latch).clone();
    if let End::If(c, yes, _) = f.blocks[latch as usize].end {
        learn(f, &mut facts, c, yes == turns.header);
    }
    let mut own = f.clone();
    others.iter().all(|&p| {
        let (start, next) = (f.args(p)[way.0], f.args(p)[way.1]);
        let next = under(&mut own, &facts, next, 10);
        next == p || next == start
    })
}

fn search(seen: &Seen, turns: &Turns) -> Option<Site> {
    let f = seen.f;
    let (before, count) = (turns.before?, turns.count.as_ref()?);
    let &[latch] = &turns.latches[..] else { return None };
    let counter = turns.counter(count.counter)?;
    let plain = counter.step == 1
        && f.is(counter.start, 0)
        && turns.holds(seen, count.limit)
        && seen.even(count.limit, Among::Wave)
        && turns.blocks.len() <= MOST_BLOCKS
        && !seen.partial(before);
    if !plain {
        return None;
    }
    let mut leaves = Vec::new();
    let mut loads = Vec::new();
    for &b in &turns.blocks {
        let block = &f.blocks[b as usize];
        match block.end {
            End::Jump(_) => {}
            End::If(c, yes, no) if turns.has(yes) != turns.has(no) => leaves.push((c, turns.has(no))),
            _ => return None,
        }
        for &v in block.body.iter().filter(|v| seen.live[v.0 as usize]) {
            if !matches!(f.op(v), Op::Memory { coherent: false, fixed: false, .. }) {
                return None;
            }
            loads.push(v);
        }
    }
    let mut parts = Vec::new();
    for &load in &loads {
        parts.extend(seen.uses(load).values.iter().copied());
    }
    if parts.is_empty() || parts.len() > MOST_WORDS || parts.iter().any(|&v| !matches!(f.op(v), Op::Part(_))) {
        return None;
    }
    let preds = &f.blocks[turns.header as usize].preds;
    let place = |b: At| preds.iter().position(|&p| p == b);
    let way = (place(before)?, place(latch)?);
    let others: Vec<V> =
        f.blocks[turns.header as usize].phis.iter().copied().filter(|&p| p != counter.phi && seen.live[p.0 as usize]).collect();
    if preds.len() != 2 || !kept(seen, turns, &others, latch, way) {
        return None;
    }
    let reads = Reads { seen, turns, loads };
    let only = HashSet::from_iter([counter.phi]);
    let held: HashSet<V> = others.iter().copied().chain([counter.phi]).collect();
    let rows = reads.loads.iter().all(|&load| f.args(load).iter().all(|&a| reads.rests(a, &only, false, true)));
    if !rows || !leaves.iter().all(|&(c, _)| reads.rests(c, &held, true, false)) {
        return None;
    }
    let mut words = vec![parts.len() as u32, leaves.len() as u32];
    words.extend(leaves.iter().map(|leave| u32::from(leave.1)));
    let mut values = vec![counter.phi, count.limit];
    values.extend(parts);
    values.extend(leaves.iter().map(|leave| leave.0));
    values.extend(others);
    Some(Site { entry: before, exit: turns.header, values, words })
}

impl Idiom for Range {
    fn name(&self) -> &'static str {
        "a table searched with one row per lane"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        if seen.f.paired || seen.opts.stage != ShaderStage::Compute || !seen.threads().is_multiple_of(WARP) {
            return Vec::new();
        }
        seen.loops().iter().filter_map(|turns| search(seen, turns)).collect()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let (before, head) = (site.entry, site.exit);
        let &[parts, leaves, ref signs @ ..] = &site.words[..] else { return refuse("a search with no measure") };
        let &[counter, limit, ref rest @ ..] = &site.values[..] else { return refuse("a search with no counter") };
        let (parts, rest) = rest.split_at(parts as usize);
        let (leaves, others) = rest.split_at(leaves as usize);
        let Some(way) = f.blocks[head as usize].preds.iter().position(|&p| p == before) else {
            return refuse("a search entered another way");
        };
        let [zero, one, last, fewest] = [0, 1, WARP - 1, FEWEST_ROWS].map(|k| f.word(k));
        let yes = f.yes(true);
        let [door, turn, fetch, test, again, out, join] = std::array::from_fn(|_| f.block());

        let many = f.b(Op::UCmp(Cmp::Ge), &[limit, fewest]);
        f.end(door, End::If(many, turn, join));

        let row = f.phi(turn, Ty::U32);
        let found = f.phi(turn, Ty::U32);
        let seeks = f.phi(turn, Ty::Bool);
        let olds: Vec<V> = parts.iter().map(|_| f.phi(turn, Ty::U32)).collect();
        let slot = f.u(Op::And, &[row, last]);
        let fresh = f.b(Op::UCmp(Cmp::Eq), &[slot, zero]);
        f.end(turn, End::If(fresh, fetch, test));

        let lane = f.u(Op::Input(Input::LaneInWave), &[]);
        let lane = f.u(Op::And, &[lane, last]);
        let own = f.u(Op::IAdd, &[row, lane]);
        let ahead = HashMap::from_iter([(counter, own)]);
        let mut made: HashMap<V, V> = HashMap::default();
        let mut news = Vec::with_capacity(parts.len());
        for &part in parts {
            let load = f.args(part)[0];
            let Op::Part(k) = f.op(part) else { return refuse("a searched row taken whole") };
            let copy = match made.get(&load) {
                Some(&copy) => copy,
                None => {
                    let mut swap = Swap::new(&ahead);
                    let args: Args = Args::from_slice(f.args(load)).iter().map(|&a| swap.map(f, a)).collect();
                    let (op, ty) = (f.op(load), f.ty(load));
                    let copy = f.anchor(fetch, op, ty, &args);
                    made.insert(load, copy);
                    copy
                }
            };
            news.push(f.part(copy, k));
        }
        f.end(fetch, End::Jump(test));

        let mut now: HashMap<V, V> = HashMap::from_iter([(counter, row)]);
        now.extend(others.iter().map(|&p| (p, f.args(p)[way])));
        let mut rows = Vec::with_capacity(parts.len());
        for (&old, &new) in olds.iter().zip(&news) {
            let held = f.phi(test, Ty::U32);
            f.insts[held.0 as usize].args = Args::from_slice(&[old, new]);
            rows.push(held);
        }
        for (&part, &held) in parts.iter().zip(&rows) {
            let word = f.anchor(test, Op::ReadLane, Ty::U32, &[held, slot]);
            now.insert(part, word);
        }
        let mut swap = Swap::new(&now);
        let mut gone = f.yes(false);
        for (&c, &sign) in leaves.iter().zip(signs) {
            let c = swap.map(f, c);
            let c = if sign != 0 { c } else { f.not(c) };
            gone = f.or(gone, c);
        }
        let stays = f.not(gone);
        let seeking = f.and(seeks, stays);
        let next = f.u(Op::IAdd, &[row, one]);
        let place = f.select(seeking, next, found);
        let more = f.anchor(test, Op::AnyLane, Ty::Bool, &[seeking]);
        f.end(test, End::If(more, again, out));
        f.end(again, End::Jump(turn));
        f.end(out, End::Jump(join));

        f.insts[row.0 as usize].args = Args::from_slice(&[zero, next]);
        f.insts[found.0 as usize].args = Args::from_slice(&[zero, place]);
        f.insts[seeks.0 as usize].args = Args::from_slice(&[yes, seeking]);
        for (&old, &held) in olds.iter().zip(&rows) {
            f.insts[old.0 as usize].args = Args::from_slice(&[zero, held]);
        }

        let start = f.phi(join, Ty::U32);
        f.insts[start.0 as usize].args = Args::from_slice(&[zero, place]);
        f.blocks[join as usize].end = End::Jump(head);
        f.blocks[head as usize].preds[way] = join;
        f.insts[counter.0 as usize].args[way] = start;
        f.blocks[door as usize].preds.push(before);
        f.blocks[before as usize].end = match f.blocks[before as usize].end {
            End::If(c, yes, no) => End::If(c, if yes == head { door } else { yes }, if no == head { door } else { no }),
            _ => End::Jump(door),
        };
        Ok(())
    }
}
