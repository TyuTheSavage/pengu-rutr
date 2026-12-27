use crate::lane::maps::{HashMap, HashSet};

use super::super::ir::*;
use super::super::{Refused, refuse};
use super::ceu_copy::{closed, copied, ends, landed, left_behind, turned, within};
use super::corpo_ways::Ways;
use super::fios_tries::mapped;
use super::luz_late::{beside, parts, toward};
use super::{Idiom, Seen, Site, Sum, Turns};
use crate::spirv::{ShaderOptions, ShaderStage};

const MOST_COPIES: u32 = 4;
const MOST_TURNS: u32 = 8;
const MOST_WORK: usize = 1400;
const MOST_READS: usize = 8;
const DEEP: u32 = 16;

pub(super) struct Ahead;

struct Read {
    v: V,
    level: usize,
    term: Vec<(V, bool)>,
}

struct Plan {
    before: At,
    header: At,
    latch: At,
    out: At,
    blocks: Vec<At>,
    phis: Vec<(V, V, V)>,
    counters: Vec<(V, V, u32)>,
    reads: Vec<Read>,
    outs: Vec<V>,
    copies: u32,
}

fn fewest(f: &Func, v: V) -> u32 {
    if let Some(bits) = f.constant(v) {
        return if bits > i32::MAX as u32 { 0 } else { bits };
    }
    let of = f.args(v);
    match f.op(v) {
        Op::FToS | Op::FToU => {
            let span = f.span(of[0], DEEP);
            if span.lo >= 1.0 { span.lo.min(f64::from(MOST_TURNS)) as u32 } else { 0 }
        }
        Op::SMax | Op::UMax => fewest(f, of[0]).max(fewest(f, of[1])),
        _ => 0,
    }
}

fn sure(seen: &Seen, l: &Turns) -> Option<u32> {
    let f = seen.f;
    let &[(test, _)] = &l.exits[..] else { return None };
    let End::If(c, yes, no) = f.blocks[test as usize].end else { return None };
    if l.has(yes) == l.has(no) {
        return None;
    }
    parts(f, vec![(c, l.has(yes))]).into_iter().find_map(|(c, on)| {
        let (Op::UCmp(cmp) | Op::SCmp(cmp)) = f.op(c) else { return None };
        let cmp = if on { cmp } else { cmp.inverse() };
        let of = f.args(c);
        [(of[0], of[1], cmp), (of[1], of[0], cmp.swapped())].into_iter().find_map(|(moving, limit, cmp)| {
            let sum = Sum::of(f, moving);
            let (phi, 1) = sum.only()? else { return None };
            let counter = l.counter(phi).filter(|c| c.step == 1 && sum.fixed == 1)?;
            let start = f.constant(counter.start)?;
            matches!(cmp, Cmp::Lt | Cmp::Ne).then(|| fewest(f, limit).saturating_sub(start))
        })
    })
}

fn copies(seen: &Seen, l: &Turns) -> Option<u32> {
    match l.count.as_ref().and_then(|count| count.turns) {
        Some(turns) => (2..=MOST_COPIES).contains(&turns).then_some(turns),
        None => sure(seen, l).filter(|&sure| sure >= MOST_COPIES).map(|_| MOST_COPIES),
    }
}

fn texture(op: Op) -> bool {
    !beside(op) && matches!(op, Op::Sample(_) | Op::Fetch { .. })
}

fn light(op: Op) -> bool {
    texture(op) || matches!(op, Op::Typed { stored: false, coherent: false } | Op::ImageRead { coherent: false, .. })
}

struct Look<'s, 'a> {
    seen: &'s Seen<'a>,
    l: &'s Turns,
    levels: HashMap<V, usize>,
}

impl Look<'_, '_> {
    fn level(&self, v: V) -> Option<usize> {
        let f = self.seen.f;
        let (mut stack, mut met, mut level) = (vec![v], HashSet::default(), 0);
        while let Some(v) = stack.pop() {
            if !met.insert(v) || f.constant(v).is_some() || !self.l.has(self.seen.early(v)) || self.l.counter(v).is_some() {
                continue;
            }
            if let Some(&known) = self.levels.get(&v) {
                level = level.max(known);
                continue;
            }
            let inst = &f.insts[v.0 as usize];
            if inst.home != NOWHERE {
                return None;
            }
            stack.extend(inst.args.iter().copied());
        }
        Some(level)
    }
}

fn plan(seen: &Seen, l: &Turns) -> Option<Plan> {
    let f = seen.f;
    let copies = copies(seen, l)?;
    let (before, &[(test, out)], &[latch]) = (l.before?, &l.exits[..], &l.latches[..]) else { return None };
    let alone = !seen.loops().iter().any(|other| other.header != l.header && l.has(other.header));
    if !alone || f.blocks[before as usize].end != End::Jump(l.header) || f.blocks[out as usize].preds != [test] {
        return None;
    }
    let body = within(seen, l);
    let floats = |&(k, inst): &(usize, &Inst)| seen.live[k] && inst.home == NOWHERE && l.has(seen.early(V(k as u32)));
    let work = f.insts.iter().enumerate().filter(floats).count() + body.len();
    let quiet = body.iter().all(|&v| !f.op(v).writes() && !f.op(v).lanes() && !beside(f.op(v)) && !matches!(f.op(v), Op::RayGet { .. }));
    if !quiet || work * copies as usize > MOST_WORK {
        return None;
    }
    let ways = Ways::of(seen);
    let mut look = Look { seen, l, levels: HashMap::default() };
    let mut reads = Vec::new();
    for &v in body.iter().filter(|&&v| light(f.op(v)) && f.insts[v.0 as usize].guard.is_none()) {
        let home = ways.spot(v).0;
        let mut b = home;
        let mut whole = true;
        while b != l.header {
            let over = seen.graph.idom[b as usize];
            whole &= f.blocks[b as usize].preds == [over] || ways.follows(over, b);
            b = over;
        }
        let term = toward(seen, l.header, home);
        let sides = f.args(v).iter().chain(term.iter().map(|(c, _)| c));
        let level = sides.map(|&a| look.level(a)).try_fold(0, |most: usize, level| level.map(|level| most.max(level)));
        let Some(level) = level.filter(|_| whole) else { continue };
        look.levels.insert(v, level + 1);
        reads.push(Read { v, level: level + 1, term });
    }
    let some = reads.iter().any(|read| texture(f.op(read.v)));
    if !some || reads.len() > MOST_READS {
        return None;
    }
    let mut phis = Vec::new();
    for phi in turned(seen, l) {
        let (start, next) = ends(seen, l, phi)?;
        phis.push((phi, start, next));
    }
    let counters = l.counters.iter().filter(|c| phis.iter().any(|p| p.0 == c.phi)).map(|c| (c.phi, c.start, c.step)).collect();
    Some(Plan { before, header: l.header, latch, out, blocks: l.blocks.clone(), phis, counters, reads, outs: left_behind(seen, l), copies })
}

fn asked_early(f: &mut Func, plan: &Plan) -> (At, Vec<HashMap<V, V>>) {
    let mut maps: Vec<HashMap<V, V>> = Vec::new();
    for turn in 0..plan.copies {
        let mut map = HashMap::default();
        for &(phi, start, step) in &plan.counters {
            let gone = f.word(turn.wrapping_mul(step));
            map.insert(phi, f.u(Op::IAdd, &[start, gone]));
        }
        maps.push(map);
    }
    let mut at = plan.before;
    f.blocks[at as usize].end = End::Open;
    let last = plan.reads.iter().map(|read| read.level).max().unwrap_or(0);
    for level in 1..=last {
        let own: Vec<&Read> = plan.reads.iter().filter(|read| read.level == level).collect();
        let mut any = f.yes(false);
        for map in &maps {
            for read in &own {
                let mut all = f.yes(true);
                for &(c, on) in &read.term {
                    let c = mapped(f, map, c);
                    let c = if on { c } else { f.not(c) };
                    all = f.and(all, c);
                }
                any = f.or(any, all);
            }
        }
        let always = f.is(any, 1);
        let go = if always { at } else { f.block() };
        let mut made = Vec::new();
        for (k, map) in maps.iter().enumerate() {
            for read in &own {
                let inst = f.insts[read.v.0 as usize].clone();
                let args: Args = inst.args.iter().map(|&a| mapped(f, map, a)).collect();
                let v = f.anchor(go, inst.op, inst.ty, &args);
                f.insts[v.0 as usize].exact = inst.exact;
                made.push((k, read.v, v));
            }
        }
        if !always {
            let join = f.block();
            f.end(at, End::If(any, go, join));
            f.end(go, End::Jump(join));
            for (_, _, v) in &mut made {
                let ty = f.ty(*v);
                let hole = f.undef(ty);
                let phi = f.phi(join, ty);
                f.insts[phi.0 as usize].args = Args::from_slice(&[hole, *v]);
                *v = phi;
            }
            at = join;
        }
        for (k, old, new) in made {
            maps[k].insert(old, new);
        }
    }
    (at, maps)
}

impl Idiom for Ahead {
    fn name(&self) -> &'static str {
        "the first turns of a loop laid side by side"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        if seen.opts.stage != ShaderStage::Compute || !seen.body().any(|(_, v)| texture(f.op(v))) {
            return Vec::new();
        }
        let l = seen.loops().iter().find(|l| plan(seen, l).is_some());
        l.map(|l| Site { entry: l.header, ..Site::default() }).into_iter().collect()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, opts: &ShaderOptions) -> Result<(), Refused> {
        let plan = {
            let seen = Seen::of(f, opts);
            seen.loops().iter().find(|l| l.header == site.entry).and_then(|l| plan(&seen, l))
        };
        let Some(plan) = plan else { return refuse("turns that no longer come in a row") };
        let inside: HashSet<At> = plan.blocks.iter().copied().collect();
        closed(f, plan.out, &plan.outs, &inside);
        let (mut from, maps) = asked_early(f, &plan);
        let mut state: HashMap<V, V> = plan.phis.iter().map(|&(phi, start, _)| (phi, start)).collect();
        for map in &maps {
            let hole = f.block();
            let leave = HashMap::from_iter([(plan.header, hole), (plan.out, plan.out)]);
            let known = f.blocks[plan.out as usize].preds.len();
            let made = copied(f, &plan.blocks, &leave, &[], state, |f, v, _| {
                let early = !matches!(f.op(v), Op::Phi) && plan.reads.iter().any(|read| read.v == v);
                early.then(|| map[&v])
            })?;
            landed(f, plan.out, known, &made)?;
            f.end(from, End::Jump(made.blocks[&plan.header]));
            state = plan.phis.iter().map(|&(phi, _, next)| (phi, mapped(f, &made.values, next))).collect();
            from = hole;
        }
        let Some(k) = f.blocks[plan.header as usize].preds.iter().position(|&p| p == plan.before) else { return refuse("turns entered another way") };
        f.blocks[plan.header as usize].preds[k] = from;
        f.blocks[from as usize].end = End::Jump(plan.header);
        for &(phi, _, _) in &plan.phis {
            f.insts[phi.0 as usize].args[k] = state[&phi];
        }
        if f.blocks[plan.header as usize].preds.contains(&plan.latch) { Ok(()) } else { refuse("turns with no way back") }
    }
}
