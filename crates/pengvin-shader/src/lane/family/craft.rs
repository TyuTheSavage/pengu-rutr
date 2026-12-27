use crate::lane::maps::{HashMap, HashSet};

use super::super::ir::*;
use super::super::{Refused, refuse};
use crate::spirv::ShaderOptions;

type Made<T> = Result<T, Refused>;

pub(in crate::lane) struct Craft<'a> {
    pub f: Func,
    pub from: &'a Func,
    pub opts: &'a ShaderOptions,
    pub at: At,
    stands: Vec<HashMap<V, V>>,
}

impl<'a> Craft<'a> {
    pub fn new(from: &'a Func, opts: &'a ShaderOptions) -> Self {
        let mut f = Func::default();
        f.by_slot = from.by_slot;
        f.paired = from.paired;
        f.size = from.size;
        f.shared = from.shared;
        f.joined = from.joined;
        f.mixed = from.mixed;
        let at = f.block();
        Self { f, from, opts, at, stands: vec![HashMap::default()] }
    }

    pub fn warps(&mut self, threads: [u32; 3]) {
        self.f.paired = false;
        self.f.size = Some(threads);
    }

    pub fn finish(mut self) -> Func {
        self.f.end(self.at, End::Stop);
        self.f
    }

    pub fn stand(&mut self, old: V, new: V) {
        self.stands.last_mut().unwrap().insert(old, new);
    }

    pub fn stood(&self, old: V) -> Option<V> {
        self.stands.iter().rev().find_map(|scope| scope.get(&old).copied())
    }

    pub fn carry(&mut self, old: V) -> Made<V> {
        let from = self.from;
        let mut stack = vec![old];
        while let Some(&top) = stack.last() {
            if self.stood(top).is_some() {
                stack.pop();
                continue;
            }
            let inst = &from.insts[top.0 as usize];
            if inst.op == Op::Phi {
                return refuse("a value that turns, carried with nothing to stand for it");
            }
            if inst.home != NOWHERE && (inst.op.writes() || inst.op.lanes()) {
                return refuse("an effect carried as a value");
            }
            let missing: Vec<V> = inst.args.iter().chain(&inst.guard).copied().filter(|&a| self.stood(a).is_none()).collect();
            if !missing.is_empty() {
                if stack.len() > 4 * from.insts.len() + 64 {
                    return refuse("a value that leans on itself");
                }
                stack.extend(missing);
                continue;
            }
            let args: Args = inst.args.iter().map(|&a| self.stood(a).unwrap()).collect();
            let guard = inst.guard.map(|a| self.stood(a).unwrap());
            let was = std::mem::replace(&mut self.f.exact, inst.exact);
            let made = if inst.home == NOWHERE {
                self.f.pure(inst.op, inst.ty, &args)
            } else {
                let made = self.f.anchor(self.at, inst.op, inst.ty, &args);
                self.f.only_where(made, guard);
                made
            };
            self.f.exact = was;
            self.stand(top, made);
            stack.pop();
        }
        Ok(self.stood(old).unwrap())
    }

    pub fn carry_all(&mut self, old: &[V]) -> Made<Vec<V>> {
        old.iter().map(|&v| self.carry(v)).collect()
    }

    pub fn seat(&mut self) -> (V, V) {
        let index = self.input(Input::Index);
        (self.uk(Op::And, index, 31), self.shr(index, 5))
    }

    pub fn as_thread(&mut self, index: V) -> HashMap<V, V> {
        let from = self.from;
        let lanes: u32 = if from.paired { 64 } else { 32 };
        let mut own = HashMap::default();
        for (k, inst) in from.insts.iter().enumerate() {
            let to = match inst.op {
                Op::Input(Input::Index) => index,
                Op::Input(Input::LaneInWave) => self.uk(Op::And, index, lanes - 1),
                Op::Input(Input::WaveInGroup) => self.shr(index, lanes.trailing_zeros()),
                Op::Input(Input::Upper) => {
                    let (half, zero) = (self.uk(Op::And, index, lanes / 2), self.word(0));
                    self.ne(half, zero)
                }
                _ => continue,
            };
            own.insert(V(k as u32), to);
        }
        own
    }

    pub fn as_first(&mut self, old: &[V]) -> Made<Vec<V>> {
        let zero = self.word(0);
        let own = self.as_thread(zero);
        self.as_if(own, old)
    }

    pub fn as_if(&mut self, mut own: HashMap<V, V>, old: &[V]) -> Made<Vec<V>> {
        own.extend(self.settle(&own, old)?);
        let held = std::mem::replace(&mut self.stands, vec![own]);
        let made = self.carry_all(old);
        self.stands = held;
        made
    }

    pub fn settle(&mut self, own: &HashMap<V, V>, old: &[V]) -> Made<HashMap<V, V>> {
        let from = self.from;
        let mut still = HashMap::default();
        let mut leans: HashMap<V, bool> = own.keys().map(|&v| (v, true)).collect();
        let mut stack: Vec<(V, bool)> = old.iter().map(|&v| (v, false)).collect();
        while let Some((v, done)) = stack.pop() {
            if leans.contains_key(&v) {
                continue;
            }
            let inst = &from.insts[v.0 as usize];
            if inst.op == Op::Phi {
                let Some(to) = self.stood(v) else { return refuse("a value that turns, asked for one thread") };
                leans.insert(v, false);
                still.insert(v, to);
                continue;
            }
            if matches!(inst.op, Op::Input(Input::LocalId(_) | Input::Thread)) {
                return refuse("a place in the group asked for another thread");
            }
            let all = inst.args.iter().chain(&inst.guard).copied();
            if !done {
                stack.push((v, true));
                stack.extend(all.map(|a| (a, false)));
                continue;
            }
            let moves = all.into_iter().any(|a| leans.get(&a) == Some(&true));
            leans.insert(v, moves);
            if !moves {
                let made = self.carry(v)?;
                still.insert(v, made);
            }
        }
        Ok(still)
    }

    pub fn bring(&mut self, old: V, but: V) -> Made<()> {
        let from = self.from;
        let mut met = HashSet::from_iter([but]);
        let mut stack = vec![old];
        while let Some(v) = stack.pop() {
            if !met.insert(v) || self.stood(v).is_some() {
                continue;
            }
            let inst = &from.insts[v.0 as usize];
            if inst.home == NOWHERE {
                stack.extend(inst.args.iter().copied());
            } else {
                self.carry(v)?;
            }
        }
        Ok(())
    }

    pub fn does(&mut self, op: Op, ty: Ty, args: &[V]) -> V {
        self.f.anchor(self.at, op, ty, args)
    }

    pub fn parts(&mut self, of: V, count: u8) -> Vec<V> {
        (0..count).map(|k| self.f.part(of, k)).collect()
    }

    pub fn load(&mut self, at: V, inside: V, dwords: u8, align: u8) -> Vec<V> {
        let op = Op::Memory { dwords, align, coherent: false, fixed: false };
        let v = self.does(op, Ty::Words(dwords), &[at, inside]);
        self.parts(v, dwords)
    }

    pub fn store(&mut self, at: V, inside: V, values: &[V]) {
        let mut args = Args::from_slice(&[at, inside]);
        for &v in values {
            args.push(self.f.cast(v, Ty::U32));
        }
        self.does(Op::StoreMemory { unit: 4, coherent: false }, Ty::None, &args);
    }

    pub fn shared_load(&mut self, at: V) -> V {
        self.does(Op::LoadShared, Ty::U32, &[at])
    }

    pub fn shared_store(&mut self, at: V, value: V) {
        let value = self.f.cast(value, Ty::U32);
        self.does(Op::StoreShared, Ty::None, &[at, value]);
    }

    pub fn shared_atomic(&mut self, op: Atomic, at: V, value: V) -> V {
        self.does(Op::SharedAtomic(op), Ty::U32, &[at, value])
    }

    pub fn barrier(&mut self) {
        self.does(Op::Barrier, Ty::None, &[]);
    }

    pub fn total(&mut self, how: Reduce, value: V) -> V {
        let ty = self.f.ty(value);
        self.does(Op::Reduce(how), ty, &[value])
    }

    pub fn before(&mut self, on: V) -> V {
        self.does(Op::Prefix, Ty::U32, &[on])
    }

    pub fn any(&mut self, on: V) -> V {
        self.does(Op::AnyLane, Ty::Bool, &[on])
    }

    pub fn swapped_lanes(&mut self, value: V, by: u8) -> V {
        let ty = self.f.ty(value);
        self.does(Op::LaneXor(by), ty, &[value])
    }

    pub fn address(&mut self, base: V, bytes: V) -> V {
        if self.f.is(bytes, 0) { base } else { self.f.pure(Op::Add64, Ty::U64, &[base, bytes]) }
    }

    pub fn word(&mut self, k: u32) -> V {
        self.f.word(k)
    }

    pub fn yes(&mut self, on: bool) -> V {
        self.f.yes(on)
    }

    pub fn input(&mut self, input: Input) -> V {
        self.f.u(Op::Input(input), &[])
    }

    pub fn u(&mut self, op: Op, args: &[V]) -> V {
        self.f.u(op, args)
    }

    pub fn uk(&mut self, op: Op, a: V, k: u32) -> V {
        let k = self.f.word(k);
        self.f.u(op, &[a, k])
    }

    pub fn add(&mut self, a: V, b: V) -> V {
        self.f.u(Op::IAdd, &[a, b])
    }

    pub fn sub(&mut self, a: V, b: V) -> V {
        self.f.u(Op::ISub, &[a, b])
    }

    pub fn mul(&mut self, a: V, b: V) -> V {
        self.f.u(Op::IMul, &[a, b])
    }

    pub fn shl(&mut self, a: V, n: u32) -> V {
        self.uk(Op::Shl, a, n)
    }

    pub fn shr(&mut self, a: V, n: u32) -> V {
        self.uk(Op::Shr, a, n)
    }

    pub fn bits(&mut self, a: V, at: u32, n: u32) -> V {
        let (at, n) = (self.f.word(at), self.f.word(n));
        self.f.u(Op::UBits, &[a, at, n])
    }

    pub fn eq(&mut self, a: V, b: V) -> V {
        self.f.b(Op::UCmp(Cmp::Eq), &[a, b])
    }

    pub fn ne(&mut self, a: V, b: V) -> V {
        self.f.b(Op::UCmp(Cmp::Ne), &[a, b])
    }

    pub fn lt(&mut self, a: V, b: V) -> V {
        self.f.b(Op::UCmp(Cmp::Lt), &[a, b])
    }

    pub fn and(&mut self, a: V, b: V) -> V {
        self.f.and(a, b)
    }

    pub fn or(&mut self, a: V, b: V) -> V {
        self.f.or(a, b)
    }

    pub fn not(&mut self, a: V) -> V {
        self.f.not(a)
    }

    pub fn pick(&mut self, c: V, a: V, b: V) -> V {
        self.f.select(c, a, b)
    }

    fn enter(&mut self) -> At {
        self.stands.push(HashMap::default());
        self.f.block()
    }

    fn leave(&mut self) {
        self.stands.pop();
    }

    pub fn when(&mut self, c: V, then: impl FnOnce(&mut Self) -> Made<()>) -> Made<()> {
        self.either(c, |c| then(c).map(|()| Vec::new()), |_| Ok(Vec::new())).map(|_| ())
    }

    pub fn either(
        &mut self,
        c: V,
        yes: impl FnOnce(&mut Self) -> Made<Vec<V>>,
        no: impl FnOnce(&mut Self) -> Made<Vec<V>>,
    ) -> Made<Vec<V>> {
        match self.f.constant(c) {
            Some(0) => return no(self),
            Some(_) => return yes(self),
            None => {}
        }
        let top = self.at;
        let then = self.enter();
        self.at = then;
        let first = yes(self)?;
        let then_end = self.at;
        self.leave();
        let other = self.enter();
        self.at = other;
        let second = no(self)?;
        let other_end = self.at;
        self.leave();
        if first.len() != second.len() {
            return refuse("two ways that end in a different number of values");
        }
        let join = self.f.block();
        self.f.end(top, End::If(c, then, other));
        self.f.end(then_end, End::Jump(join));
        self.f.end(other_end, End::Jump(join));
        self.at = join;
        first.into_iter().zip(second).map(|(a, b)| self.meet(&[a, b])).collect()
    }

    fn meet(&mut self, from: &[V]) -> Made<V> {
        if from.iter().all(|&v| v == from[0]) {
            return Ok(from[0]);
        }
        let ty = self.f.ty(from[0]);
        if from.iter().any(|&v| self.f.ty(v) != ty) {
            return refuse("two ways that end in values of different kinds");
        }
        let phi = self.f.phi(self.at, ty);
        self.f.insts[phi.0 as usize].args = Args::from_slice(from);
        Ok(phi)
    }

    pub fn while_(
        &mut self,
        held: &[V],
        on: impl FnOnce(&mut Self, &[V]) -> Made<V>,
        body: impl FnOnce(&mut Self, &[V]) -> Made<Vec<V>>,
    ) -> Made<Vec<V>> {
        let head = self.f.block();
        self.f.end(self.at, End::Jump(head));
        let phis: Vec<V> = held
            .iter()
            .map(|&v| {
                let ty = self.f.ty(v);
                self.f.phi(head, ty)
            })
            .collect();
        self.at = head;
        let on = on(self, &phis)?;
        let test = self.at;
        let inside = self.enter();
        self.at = inside;
        let next = body(self, &phis)?;
        let latch = self.at;
        self.leave();
        if next.len() != held.len() {
            return refuse("a loop that carries a different number of values around");
        }
        let after = self.f.block();
        self.f.end(test, End::If(on, inside, after));
        self.f.end(latch, End::Jump(head));
        for ((&phi, &first), &again) in phis.iter().zip(held).zip(&next) {
            let ty = self.f.ty(phi);
            let again = if self.f.ty(again) == ty { again } else { self.f.cast(again, ty) };
            self.f.insts[phi.0 as usize].args = Args::from_slice(&[first, again]);
        }
        self.at = after;
        Ok(phis)
    }

    pub fn replay(&mut self, entry: At, exit: At) -> Made<()> {
        let from = self.from;
        let mut order = Vec::new();
        let mut seen = vec![false; from.blocks.len()];
        let mut stack: Vec<(At, usize)> = vec![(entry, 0)];
        seen[entry as usize] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match successors(from.blocks[b as usize].end).get(k) {
                Some(&to) if to == exit => {}
                Some(&to) if !std::mem::replace(&mut seen[to as usize], true) => stack.push((to, 0)),
                Some(_) => {}
                None => {
                    order.push(b);
                    stack.pop();
                }
            }
        }
        order.reverse();
        if from.blocks[entry as usize].preds.iter().any(|&p| seen[p as usize]) {
            return refuse("a region that starts inside its own loop");
        }
        for v in self.brought(&order, &seen) {
            self.carry(v)?;
        }
        let mut place: HashMap<At, At> = HashMap::default();
        for &b in &order {
            let at = if b == entry { self.at } else { self.f.block() };
            self.f.blocks[at as usize].apart = from.blocks[b as usize].apart;
            place.insert(b, at);
        }
        let last = self.f.block();
        place.insert(exit, last);
        let mut phis: Vec<(At, V, V)> = Vec::new();
        for &b in order.iter().filter(|&&b| b != entry) {
            for &p in &from.blocks[b as usize].phis {
                let made = self.f.phi(place[&b], from.ty(p));
                self.stand(p, made);
                phis.push((b, p, made));
            }
        }
        for &b in &order {
            self.at = place[&b];
            for &v in &from.blocks[b as usize].body {
                let inst = &from.insts[v.0 as usize];
                let args: Args = inst.args.iter().map(|&a| self.carry(a)).collect::<Made<_>>()?;
                let guard = inst.guard.map(|a| self.carry(a)).transpose()?;
                let made = self.f.anchor(self.at, inst.op, inst.ty, &args);
                let slot = &mut self.f.insts[made.0 as usize];
                (slot.guard, slot.exact) = (guard, inst.exact);
                self.stand(v, made);
            }
            let end = match from.blocks[b as usize].end {
                End::Jump(to) => End::Jump(place[&to]),
                End::If(c, yes, no) => {
                    let c = self.carry(c)?;
                    End::If(c, place[&yes], place[&no])
                }
                _ => return refuse("a region that ends the program"),
            };
            self.f.end(self.at, end);
        }
        let mut fresh: HashMap<At, At> = place.iter().map(|(&old, &new)| (new, old)).collect();
        fresh.remove(&last);
        for (b, p, made) in phis {
            let args = self.arrived(place[&b], b, p, &fresh)?;
            self.f.insts[made.0 as usize].args = args;
        }
        self.at = last;
        for &p in &from.blocks[exit as usize].phis {
            let known = self.f.blocks[last as usize].preds.iter().all(|b| fresh.contains_key(b));
            if !known {
                return refuse("a region entered from outside");
            }
            let made = self.f.phi(last, from.ty(p));
            let args = self.arrived(last, exit, p, &fresh)?;
            self.f.insts[made.0 as usize].args = args;
            self.stand(p, made);
        }
        Ok(())
    }

    fn brought(&self, order: &[At], inside: &[bool]) -> Vec<V> {
        let from = self.from;
        let mut stack = Vec::new();
        for &b in order {
            let block = &from.blocks[b as usize];
            for &v in &block.body {
                let inst = &from.insts[v.0 as usize];
                stack.extend(inst.args.iter().chain(&inst.guard).copied());
            }
            if let End::If(c, ..) = block.end {
                stack.push(c);
            }
            for to in successors(block.end) {
                let next = &from.blocks[to as usize];
                let Some(k) = next.preds.iter().position(|&p| p == b) else { continue };
                stack.extend(next.phis.iter().map(|&p| from.args(p)[k]));
            }
        }
        let mut seen = HashSet::default();
        let mut out = Vec::new();
        while let Some(v) = stack.pop() {
            if !seen.insert(v) || self.stood(v).is_some() {
                continue;
            }
            let inst = &from.insts[v.0 as usize];
            if inst.home == NOWHERE {
                stack.extend(inst.args.iter().copied());
            } else if !inside[inst.home as usize] {
                out.push(v);
            }
        }
        out
    }

    fn arrived(&mut self, at: At, old: At, phi: V, fresh: &HashMap<At, At>) -> Made<Args> {
        let from = self.from;
        let mut args = Args::new();
        for p in self.f.blocks[at as usize].preds.clone() {
            let Some(&was) = fresh.get(&p) else { return refuse("a region entered from outside") };
            let Some(k) = from.blocks[old as usize].preds.iter().position(|&x| x == was) else {
                return refuse("a region with an edge it never had");
            };
            let v = from.args(phi)[k];
            let here = std::mem::replace(&mut self.at, p);
            let v = self.carry(v);
            self.at = here;
            args.push(v?);
        }
        Ok(args)
    }
}
