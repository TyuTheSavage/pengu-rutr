use crate::lane::maps::HashMap;

use super::super::ir::*;
use super::super::pass::Among;
use super::super::{Refused, refuse};
use super::corpo_flat::Made;
use super::corpo_trees::KINDS;
use super::{Family, Seen, Site};
use crate::spirv::ShaderStage;

const HALF: u32 = 32;
const MOST_STEPS: usize = 2048;

type Two = (V, V);

pub(super) struct Twice;

struct Pairs<'s, 'a> {
    seen: &'s Seen<'a>,
    n: Func,
    at: At,
    known: HashMap<V, Two>,
}

fn far(f: &Func, v: V) -> Option<bool> {
    if f.op(v) != Op::ReadLane {
        return None;
    }
    f.constant(f.args(v)[1]).map(|lane| lane & HALF != 0)
}

fn held(op: Op) -> bool {
    match op {
        Op::Input(input) => !matches!(input, Input::LocalId(_) | Input::Thread),
        Op::Reduce(kind) | Op::ReduceHalf(kind) => KINDS.iter().any(|held| held.1 == kind),
        Op::QuadAny | Op::Slope { .. } | Op::Meet | Op::Abreast | Op::Leave | Op::Demote | Op::RayStart { .. } | Op::RayStep { .. } | Op::RayTake { .. } => false,
        Op::RayGet { .. } | Op::Reorder { .. } => false,
        _ => true,
    }
}

impl Pairs<'_, '_> {
    fn index(&mut self, more: u32) -> V {
        let index = self.n.u(Op::Input(Input::Index), &[]);
        let warp = self.n.word(!(HALF - 1));
        let warp = self.n.u(Op::And, &[index, warp]);
        let index = self.n.u(Op::IAdd, &[index, warp]);
        let more = self.n.word(more);
        self.n.u(Op::IAdd, &[index, more])
    }

    fn lane(&mut self, more: u32) -> V {
        let index = self.n.u(Op::Input(Input::Index), &[]);
        let last = self.n.word(HALF - 1);
        let lane = self.n.u(Op::And, &[index, last]);
        let more = self.n.word(more);
        self.n.u(Op::IAdd, &[lane, more])
    }

    fn input(&mut self, input: Input, ty: Ty) -> Two {
        match input {
            Input::Index => (self.index(0), self.index(HALF)),
            Input::LaneInWave => (self.lane(0), self.lane(HALF)),
            Input::Upper => (self.n.yes(false), self.n.yes(true)),
            Input::WaveInGroup => {
                let (index, n) = (self.n.u(Op::Input(Input::Index), &[]), self.n.word(HALF.trailing_zeros()));
                let warp = self.n.u(Op::Shr, &[index, n]);
                (warp, warp)
            }
            input => {
                let v = self.n.pure(Op::Input(input), ty, &[]);
                (v, v)
            }
        }
    }

    fn tested(&mut self, word: V) -> V {
        let lane = self.lane(0);
        let (one, zero) = (self.n.word(1), self.n.word(0));
        let bit = self.n.u(Op::Shr, &[word, lane]);
        let bit = self.n.u(Op::And, &[bit, one]);
        self.n.b(Op::UCmp(Cmp::Ne), &[bit, zero])
    }

    fn pair(&mut self, v: V) -> Made<Two> {
        let f = self.seen.f;
        let mut stack = vec![v];
        while let Some(&top) = stack.last() {
            if self.known.contains_key(&top) {
                stack.pop();
                continue;
            }
            let inst = &f.insts[top.0 as usize];
            if inst.home != NOWHERE {
                return refuse("a value of a wave asked before it is made");
            }
            let missing: Vec<V> = inst.args.iter().copied().filter(|a| !self.known.contains_key(a)).collect();
            if !missing.is_empty() {
                stack.extend(missing);
                continue;
            }
            let of: Vec<Two> = inst.args.iter().map(|a| self.known[a]).collect();
            let made = match inst.op {
                Op::Input(input) => self.input(input, inst.ty),
                Op::LaneBit => (self.tested(of[0].0), self.tested(of[of.len() - 1].1)),
                op => {
                    let was = std::mem::replace(&mut self.n.exact, inst.exact);
                    let low: Args = of.iter().map(|two| two.0).collect();
                    let high: Args = of.iter().map(|two| two.1).collect();
                    let first = self.n.pure(op, inst.ty, &low);
                    let second = if low == high { first } else { self.n.pure(op, inst.ty, &high) };
                    self.n.exact = was;
                    (first, second)
                }
            };
            self.known.insert(top, made);
            stack.pop();
        }
        Ok(self.known[&v])
    }

    fn put(&mut self, op: Op, ty: Ty, args: &[V], guard: Option<V>) -> V {
        let v = self.n.anchor(self.at, op, ty, args);
        if guard.is_some() {
            self.n.only_where(v, guard);
        }
        v
    }

    fn mask(&mut self, on: V) -> V {
        self.put(Op::HalfMask, Ty::U32, &[on], None)
    }

    fn some(&mut self, on: V) -> V {
        self.put(Op::AnyLane, Ty::Bool, &[on], None)
    }

    fn asked(&mut self, op: Op, ty: Ty, of: &[Two], guard: Option<Two>) -> Made<Two> {
        let one = |v: V| Ok((v, v));
        let (low, high) = of[0];
        if matches!(op, Op::MaskWord(_)) && of.get(1).is_some_and(|rest| !self.n.is(rest.0, 0)) {
            return refuse("a mask of the wave with something left over");
        }
        match op {
            Op::AnyLane => {
                let either = self.n.or(low, high);
                one(self.some(either))
            }
            Op::MaskWord(0) => one(self.mask(low)),
            Op::MaskWord(_) => one(self.mask(high)),
            Op::HalfMask => Ok((self.mask(low), self.mask(high))),
            Op::Reduce(kind) => {
                let step = KINDS.iter().find(|held| held.1 == kind && (kind != Reduce::Add || ty == Ty::U32));
                let Some(&(join, ..)) = step else { return refuse("a sum of a wave with no step") };
                let both = self.n.pure(join, ty, &[low, high]);
                one(self.put(op, ty, &[both], None))
            }
            Op::ReduceHalf(kind) => {
                let first = self.put(Op::Reduce(kind), ty, &[low], None);
                Ok((first, self.put(Op::Reduce(kind), ty, &[high], None)))
            }
            Op::First => {
                let Some((a, b)) = guard else { return one(self.put(op, ty, &[low], None)) };
                let here = self.some(a);
                let (first, second) = (self.put(op, ty, &[low], Some(a)), self.put(op, ty, &[high], Some(b)));
                one(self.n.select(here, first, second))
            }
            Op::ReadLane => {
                if of[1].0 != of[1].1 {
                    return refuse("a lane read from a place of each lane's own");
                }
                let (last, half, zero) = (self.n.word(HALF - 1), self.n.word(HALF), self.n.word(0));
                let place = self.n.u(Op::And, &[of[1].0, last]);
                let far = self.n.u(Op::And, &[of[1].0, half]);
                let far = self.n.b(Op::UCmp(Cmp::Ne), &[far, zero]);
                match self.n.constant(far) {
                    Some(0) => one(self.put(op, ty, &[low, place], None)),
                    Some(_) => one(self.put(op, ty, &[high, place], None)),
                    None => {
                        let (first, second) = (self.put(op, ty, &[low, place], None), self.put(op, ty, &[high, place], None));
                        one(self.n.select(far, second, first))
                    }
                }
            }
            Op::Prefix => {
                let first = self.put(op, ty, &[low], None);
                let second = self.put(op, ty, &[high], None);
                let word = self.mask(low);
                let all = self.n.u(Op::BitCount, &[word]);
                Ok((first, self.n.u(Op::IAdd, &[second, all])))
            }
            Op::QuadLane(_) | Op::LaneXor(_) | Op::Shuffle => {
                let (a, b): (Args, Args) = (of.iter().map(|two| two.0).collect(), of.iter().map(|two| two.1).collect());
                let first = self.put(op, ty, &a, None);
                Ok((first, if a == b { first } else { self.put(op, ty, &b, None) }))
            }
            _ => refuse("a question to the wave with no answer from one warp"),
        }
    }

    fn step(&mut self, v: V) -> Made<()> {
        let f = self.seen.f;
        let inst = &f.insts[v.0 as usize];
        if !held(inst.op) {
            return refuse("a step one lane cannot do twice");
        }
        let of = inst.args.iter().map(|&a| self.pair(a)).collect::<Made<Vec<Two>>>()?;
        let guard = inst.guard.map(|guard| self.pair(guard)).transpose()?;
        let made = if inst.op.lanes() {
            if guard.is_some() && inst.op != Op::First {
                return refuse("a question to some lanes of the wave");
            }
            self.asked(inst.op, inst.ty, &of, guard)?
        } else {
            let was = std::mem::replace(&mut self.n.exact, inst.exact);
            let (a, b): (Args, Args) = (of.iter().map(|two| two.0).collect(), of.iter().map(|two| two.1).collect());
            let alike = a == b && guard.is_none_or(|two| two.0 == two.1);
            let once = alike && !matches!(inst.op, Op::BufferAtomic(_) | Op::SharedAtomic(_) | Op::ImageAtomic { .. });
            let first = self.put(inst.op, inst.ty, &a, guard.map(|two| two.0));
            let second = if once { first } else { self.put(inst.op, inst.ty, &b, guard.map(|two| two.1)) };
            self.n.exact = was;
            (first, second)
        };
        self.known.insert(v, made);
        Ok(())
    }

    fn weave(mut self) -> Made<Func> {
        let seen = self.seen;
        let (f, order) = (seen.f, &seen.graph.order);
        let live = |v: &V| seen.live[v.0 as usize];
        let mut spots: HashMap<At, At> = HashMap::default();
        for &b in order {
            let at = self.n.block();
            self.n.blocks[at as usize].apart = f.blocks[b as usize].apart;
            spots.insert(b, at);
        }
        let mut turning: Vec<(At, V, Two)> = Vec::new();
        for &b in order {
            for &p in f.blocks[b as usize].phis.iter().filter(|p| live(p)) {
                let first = self.n.phi(spots[&b], f.ty(p));
                let second = if seen.even(p, Among::Wave) { first } else { self.n.phi(spots[&b], f.ty(p)) };
                self.known.insert(p, (first, second));
                turning.push((b, p, (first, second)));
            }
        }
        for &b in order {
            self.at = spots[&b];
            for &v in f.blocks[b as usize].body.iter().filter(|v| live(v)) {
                self.step(v)?;
            }
            let end = match f.blocks[b as usize].end {
                End::Jump(to) => End::Jump(spots[&to]),
                End::If(c, yes, no) => {
                    let (a, b) = self.pair(c)?;
                    if a != b {
                        return refuse("a way each lane of the wave picks for itself");
                    }
                    End::If(a, spots[&yes], spots[&no])
                }
                End::Stop => End::Stop,
                End::Open => return refuse("a wave that never ends"),
            };
            self.n.end(self.at, end);
        }
        let back: HashMap<At, At> = spots.iter().map(|(&old, &new)| (new, old)).collect();
        for (b, p, two) in turning {
            let mut args: (Args, Args) = (Args::new(), Args::new());
            for from in self.n.blocks[spots[&b] as usize].preds.clone() {
                let Some(k) = f.blocks[b as usize].preds.iter().position(|&x| x == back[&from]) else {
                    return refuse("a turn of the wave with a way it never had");
                };
                let (first, second) = self.pair(f.args(p)[k])?;
                args.0.push(first);
                args.1.push(second);
            }
            if two.0 == two.1 && args.0 != args.1 {
                return refuse("a value of the wave that is not the same in both halves");
            }
            self.n.insts[two.0.0 as usize].args = args.0;
            if two.1 != two.0 {
                self.n.insts[two.1.0 as usize].args = args.1;
            }
        }
        Ok(self.n)
    }
}

impl Family for Twice {
    fn name(&self) -> &'static str {
        "both halves of a wave in one warp"
    }

    fn fits(&self, seen: &Seen) -> Option<Site> {
        let f = seen.f;
        let wide = seen.opts.stage == ShaderStage::Compute && f.paired && seen.threads().is_multiple_of(2 * HALF);
        if !wide || seen.body().count() > MOST_STEPS {
            return None;
        }
        let read: Vec<bool> = seen.body().filter_map(|(_, v)| far(f, v)).collect();
        let fits = read.contains(&true) && read.contains(&false) && !(0..f.insts.len()).any(|k| seen.live[k] && !held(f.insts[k].op));
        fits.then(Site::default)
    }

    fn make(&self, seen: &Seen, _: &Site) -> Result<Func, Refused> {
        let f = seen.f;
        let mut n = Func::default();
        (n.by_slot, n.mixed, n.joined, n.shared) = (f.by_slot, f.mixed, f.joined, f.shared);
        n.size = Some([seen.threads() / 2, 1, 1]);
        Pairs { seen, n, at: 0, known: HashMap::default() }.weave()
    }
}
