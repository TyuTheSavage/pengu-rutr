use std::collections::{BTreeMap, BTreeSet};
use crate::lane::maps::{HashMap, HashSet};

use super::super::flow::{Swap, split, swap_uses};
use super::super::ir::*;
use super::super::pass::Among;
use super::super::{Refused, refuse};
use super::{Idiom, Seen, Site};
use crate::spirv::{ShaderOptions, ShaderStage};

const FEWEST_KEYS: usize = 8;
const MOST_KEYS: usize = 64;
const FEWEST_COLUMNS: usize = 3;
const MOST_HELD: usize = 40;
const LARGEST_KEY: u32 = 255;
const DEEP: u32 = 8;
const LANES: u32 = 32;
const MOST_WAYS: usize = 4096;

pub(super) struct Palette;

type Column = (u32, u32, u8, u8);

#[derive(PartialEq, Eq, Hash)]
enum Token {
    Same(V),
    Made(Op, Ty, Vec<u32>),
}

struct Forms<'s, 'a> {
    seen: &'s Seen<'a>,
    numbers: HashMap<Token, u32>,
    memo: HashMap<(V, V), u32>,
}

impl Forms<'_, '_> {
    fn number(&mut self, token: Token) -> u32 {
        let next = self.numbers.len() as u32 + 1;
        *self.numbers.entry(token).or_insert(next)
    }

    fn of(&mut self, v: V, key: V) -> u32 {
        if v == key {
            return 0;
        }
        if self.seen.even(v, Among::Wave) {
            return self.number(Token::Same(v));
        }
        if let Some(&known) = self.memo.get(&(v, key)) {
            return known;
        }
        let f = self.seen.f;
        let (mut op, ty) = (f.op(v), f.ty(v));
        let mut args: Vec<u32> = f.args(v).iter().map(|&a| self.of(a, key)).collect();
        if let [a, b] = args[..]
            && a > b
        {
            let turned = match op {
                Op::UCmp(how) => Some(Op::UCmp(how.swapped())),
                Op::SCmp(how) => Some(Op::SCmp(how.swapped())),
                op if op.commutes() => Some(op),
                _ => None,
            };
            if let Some(turned) = turned {
                op = turned;
                args.swap(0, 1);
            }
        }
        let made = self.number(Token::Made(op, ty, args));
        self.memo.insert((v, key), made);
        made
    }
}

pub(super) fn moves_freely(op: Op) -> bool {
    let kept = matches!(op, Op::Memory { coherent: true, .. } | Op::Typed { coherent: true, .. } | Op::ImageRead { coherent: true, .. } | Op::LoadShared);
    (op.reads() || op.fixed_read()) && !kept
}

fn cut(seen: &Seen, b: At, roots: &[V]) -> Option<(V, Vec<V>)> {
    let f = seen.f;
    let mut stack = roots.to_vec();
    let mut known = HashSet::default();
    let mut key: Option<V> = None;
    let mut crossed = Vec::new();
    while let Some(v) = stack.pop() {
        if !known.insert(v) || seen.even(v, Among::Wave) {
            continue;
        }
        if f.ty(v) == Ty::U32 && f.most(v, DEEP) <= LARGEST_KEY {
            if key.replace(v).is_some_and(|held| held != v) {
                return None;
            }
            continue;
        }
        let inst = &f.insts[v.0 as usize];
        if inst.home != NOWHERE {
            if inst.home != b || inst.guard.is_some() || !moves_freely(inst.op) {
                return None;
            }
            crossed.push(v);
        } else if inst.args.is_empty() {
            return None;
        }
        stack.extend(inst.args.iter().copied());
    }
    key.map(|key| (key, crossed))
}

fn truth(f: &Func, c: V, known: &BTreeMap<V, bool>) -> Option<bool> {
    if let Some(bits) = f.constant(c) {
        return Some(bits != 0);
    }
    if let Some(&on) = known.get(&c) {
        return Some(on);
    }
    let of = f.args(c);
    match f.op(c) {
        Op::BNot => truth(f, of[0], known).map(|on| !on),
        op @ (Op::BAnd | Op::BOr) => {
            let stop = op == Op::BOr;
            match (truth(f, of[0], known), truth(f, of[1], known)) {
                (Some(on), _) | (_, Some(on)) if on == stop => Some(stop),
                (Some(_), Some(_)) => Some(!stop),
                _ => None,
            }
        }
        _ => None,
    }
}

fn arrives(f: &Func, from: At, to: At) -> bool {
    let mut stack = vec![(from, BTreeMap::<V, bool>::new())];
    let mut met = HashSet::default();
    while let Some((x, known)) = stack.pop() {
        let ways = match f.blocks[x as usize].end {
            End::If(c, yes, no) if yes != no => match truth(f, c, &known) {
                Some(true) => vec![yes],
                Some(false) => vec![no],
                None => vec![yes, no],
            },
            end => successors(end).to_vec(),
        };
        for next in ways {
            if next == to || met.len() > MOST_WAYS {
                return true;
            }
            let block = &f.blocks[next as usize];
            let Some(k) = block.preds.iter().position(|&p| p == x) else { return true };
            let told: Vec<(V, Option<bool>)> =
                block.phis.iter().filter(|&&p| f.ty(p) == Ty::Bool).map(|&p| (p, truth(f, f.args(p)[k], &known))).collect();
            let mut here = known.clone();
            for (p, on) in told {
                match on {
                    Some(on) => here.insert(p, on),
                    None => here.remove(&p),
                };
            }
            if met.insert((next, here.iter().map(|(&p, &on)| (p, on)).collect::<Vec<_>>())) {
                stack.push((next, here));
            }
        }
    }
    false
}

pub(super) fn untouched(seen: &Seen, b: At, before: usize) -> bool {
    let f = seen.f;
    let stirs = |op: Op| op.writes() && !matches!(op, Op::StoreShared | Op::SharedAtomic(_));
    if f.blocks[b as usize].body[..before].iter().any(|&v| stirs(f.op(v))) {
        return false;
    }
    seen.graph.order.iter().all(|&x| !f.blocks[x as usize].body.iter().any(|&v| stirs(f.op(v))) || !arrives(f, x, b))
}

fn chosen(seen: &Seen, b: At) -> bool {
    let f = seen.f;
    let [top] = f.blocks[b as usize].preds[..] else { return false };
    let End::If(c, ..) = f.blocks[top as usize].end else { return false };
    let mut stack = vec![c];
    let mut known = HashSet::default();
    while let Some(v) = stack.pop() {
        if f.op(v) == Op::HalfMask && f.is(f.args(v)[0], 1) {
            return true;
        }
        if known.insert(v) && f.insts[v.0 as usize].home == NOWHERE {
            stack.extend(f.args(v).iter().copied());
        }
    }
    false
}

struct Plan {
    gone: Vec<V>,
    crossed: Vec<V>,
    keys: Vec<V>,
    reads: Vec<V>,
    held: Vec<V>,
    late: Vec<V>,
    early: Vec<V>,
}

struct Body<'s, 'a> {
    seen: &'s Seen<'a>,
    b: At,
    spots: HashMap<V, usize>,
}

impl Body<'_, '_> {
    fn leans(&self, roots: &[V], on: &HashSet<V>) -> bool {
        let f = self.seen.f;
        let mut stack = roots.to_vec();
        let mut known = HashSet::default();
        while let Some(v) = stack.pop() {
            if on.contains(&v) {
                return true;
            }
            if known.insert(v) && f.insts[v.0 as usize].home == NOWHERE {
                stack.extend(f.args(v).iter().copied());
            }
        }
        false
    }

    fn kept_for(&self, v: V, own: &HashSet<V>) -> bool {
        let f = self.seen.f;
        let mut stack = vec![v];
        let mut known = HashSet::default();
        while let Some(v) = stack.pop() {
            let uses = self.seen.uses(v);
            if !uses.ends.is_empty() {
                return false;
            }
            for &u in uses.values.iter().filter(|u| !own.contains(*u)) {
                if f.insts[u.0 as usize].home != NOWHERE {
                    return false;
                }
                if known.insert(u) {
                    stack.push(u);
                }
            }
        }
        true
    }

    fn anchors(&self, roots: impl IntoIterator<Item = V>, cone: &HashSet<V>) -> Option<Vec<V>> {
        let f = self.seen.f;
        let mut stack: Vec<V> = roots.into_iter().collect();
        let mut known = HashSet::default();
        let mut out = Vec::new();
        while let Some(v) = stack.pop() {
            if cone.contains(&v) || !known.insert(v) {
                continue;
            }
            let inst = &f.insts[v.0 as usize];
            if inst.home == NOWHERE {
                stack.extend(inst.args.iter().copied());
            } else if inst.home == self.b {
                if inst.op != Op::Phi {
                    out.push(v);
                }
            } else if !self.seen.graph.dominates(inst.home, self.b) {
                return None;
            }
        }
        Some(out)
    }

    fn rows(&self) -> BTreeMap<V, BTreeMap<Column, (V, Vec<V>)>> {
        let (seen, f) = (self.seen, self.seen.f);
        let mut forms = Forms { seen, numbers: HashMap::default(), memo: HashMap::default() };
        let mut rows: BTreeMap<V, BTreeMap<Column, (V, Vec<V>)>> = BTreeMap::new();
        for &v in f.blocks[self.b as usize].body.iter().filter(|v| seen.live[v.0 as usize]) {
            let inst = &f.insts[v.0 as usize];
            let Op::Memory { dwords, align, coherent: false, .. } = inst.op else { continue };
            let uses = seen.uses(v);
            let parted = uses.ends.is_empty() && uses.values.iter().all(|&u| matches!(f.op(u), Op::Part(_)));
            if inst.guard.is_some() || !parted || seen.even(inst.args[0], Among::Wave) {
                continue;
            }
            let Some((key, crossed)) = cut(seen, self.b, &inst.args) else { continue };
            let column = (forms.of(inst.args[0], key), forms.of(inst.args[1], key), dwords, align);
            rows.entry(key).or_default().entry(column).or_insert((v, crossed));
        }
        let inner: HashSet<V> = rows.values().flat_map(|own| own.values()).flat_map(|held| held.1.iter().copied()).collect();
        for own in rows.values_mut() {
            own.retain(|_, held| !inner.contains(&held.0));
        }
        rows
    }

    fn plan(&self) -> Option<Plan> {
        let (seen, f) = (self.seen, self.seen.f);
        let body = &f.blocks[self.b as usize].body;
        let rows = self.rows();
        let mut sets: BTreeMap<Vec<Column>, Vec<V>> = BTreeMap::new();
        for (&key, own) in &rows {
            sets.entry(own.keys().copied().collect()).or_default().push(key);
        }
        let fits = |own: &(Vec<Column>, Vec<V>)| own.0.len() >= FEWEST_COLUMNS && (FEWEST_KEYS..=MOST_KEYS).contains(&own.1.len());
        let (_, keys) = sets.into_iter().filter(fits).max_by_key(|own| own.0.len() * own.1.len())?;
        let held = |key: &V| rows[key].values();
        let reads: Vec<V> = keys.iter().flat_map(held).map(|own| own.0).collect();
        let crossed: BTreeSet<(usize, V)> = keys.iter().flat_map(held).flat_map(|own| &own.1).map(|&v| (self.spots[&v], v)).collect();
        let crossed: Vec<V> = crossed.into_iter().map(|own| own.1).collect();
        let columns = reads.len() / keys.len();
        let mut group: HashSet<V> = reads.iter().chain(&crossed).copied().collect();
        loop {
            let more = crossed.iter().copied().find(|v| group.contains(v) && !self.kept_for(*v, &group));
            let Some(more) = more else { break };
            group.remove(&more);
        }
        let all = u64::MAX >> (64 - keys.len());
        let mut marks: HashMap<V, u64> = reads.iter().enumerate().map(|(k, &v)| (v, 1 << (k / columns))).collect();
        let mut cone = HashSet::default();
        for (k, inst) in f.insts.iter().enumerate() {
            if inst.home != NOWHERE || !seen.live[k] {
                continue;
            }
            let own = |a: &V| marks.get(a).copied().unwrap_or(0);
            let mark = inst.args.iter().map(own).fold(0, |x, y| x | y);
            let past = inst.args.iter().any(|a| cone.contains(a) && own(a) == all);
            if mark != 0 && !past {
                marks.insert(V(k as u32), mark);
                cone.insert(V(k as u32));
            }
        }
        let mut held: Vec<V> = cone.iter().copied().filter(|&v| {
            let uses = seen.uses(v);
            !uses.ends.is_empty() || uses.values.iter().any(|u| !cone.contains(u))
        }).collect();
        held.sort_unstable();
        if held.is_empty() || held.len() > MOST_HELD {
            return None;
        }
        let inside: HashSet<V> = cone.iter().chain(&reads).copied().collect();
        let asked = cone.iter().flat_map(|&v| f.args(v).iter().copied()).chain(keys.iter().copied());
        let needs = self.anchors(asked, &inside)?;
        let spot = |v: &V| self.spots[v];
        let first = group.iter().map(spot).min()?;
        let last = group.iter().chain(&needs).map(spot).max()?;
        let mut late: HashSet<V> = HashSet::default();
        let mut after = Vec::new();
        for &v in &body[first..=last] {
            if !seen.live[v.0 as usize] || group.contains(&v) {
                continue;
            }
            let inst = &f.insts[v.0 as usize];
            if !moves_freely(inst.op) {
                return None;
            }
            let roots: Vec<V> = inst.args.iter().chain(&inst.guard).copied().collect();
            if self.leans(&roots, &group) || self.leans(&roots, &late) {
                late.insert(v);
                after.push(v);
            }
        }
        let clear = !needs.iter().any(|v| late.contains(v) || group.contains(v)) && !group.iter().any(|v| self.leans(f.args(*v), &late));
        if !clear || !untouched(seen, self.b, last + 1) {
            return None;
        }
        let mut gone: Vec<V> = group.into_iter().collect();
        gone.sort_unstable_by_key(|v| self.spots[v]);
        Some(Plan { gone, crossed, keys, reads, held, late: after, early: needs })
    }
}

impl Idiom for Palette {
    fn name(&self) -> &'static str {
        "rows many lanes share, read once per warp"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        if seen.opts.stage != ShaderStage::Compute || seen.f.paired {
            return Vec::new();
        }
        let blocks = seen.graph.order.iter().copied().filter(|&b| {
            let reads = seen.f.blocks[b as usize].body.iter().filter(|&&v| matches!(seen.f.op(v), Op::Memory { .. })).count();
            reads >= FEWEST_KEYS * FEWEST_COLUMNS && !chosen(seen, b)
        });
        blocks
            .filter_map(|b| {
                let spots = seen.f.blocks[b as usize].body.iter().enumerate().map(|(k, &v)| (v, k)).collect();
                let plan = Body { seen, b, spots }.plan()?;
                let lists = [plan.gone, plan.crossed, plan.keys, plan.reads, plan.held, plan.late, plan.early];
                let words = lists.iter().map(|list| list.len() as u32).collect();
                Some(Site { entry: b, exit: b, values: lists.concat(), words })
            })
            .collect()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let b = site.entry;
        let mut rest = &site.values[..];
        let mut lists: Vec<Vec<V>> = Vec::new();
        for &count in &site.words {
            let (own, more) = rest.split_at(count as usize);
            lists.push(own.to_vec());
            rest = more;
        }
        let [gone, crossed, keys, reads, held, late, early] = &lists[..] else { return refuse("a palette with nothing in it") };
        let group: HashSet<V> = gone.iter().copied().collect();
        let after: HashSet<V> = late.iter().copied().collect();
        let body = std::mem::take(&mut f.blocks[b as usize].body);
        let Some(last) = body.iter().rposition(|v| group.contains(v) || after.contains(v) || early.contains(v)) else {
            return refuse("a palette nobody reads");
        };
        let (front, tail) = body.split_at(last + 1);
        let mut before: Vec<V> = front.iter().copied().filter(|v| !group.contains(v) && !after.contains(v)).collect();
        let whole = before.len();
        before.extend(late);
        before.extend(tail);
        f.blocks[b as usize].body = before;
        let join = split(f, b, whole);
        let (direct, shared) = (f.block(), f.block());
        for &v in gone {
            f.insts[v.0 as usize].home = direct;
        }
        f.blocks[direct as usize].body = gone.clone();

        let [zero, one, low, lanes, none] = [0, 1, LANES - 1, LANES, u32::MAX].map(|k| f.word(k));
        let (mut wanted, mut least, mut most) = (zero, none, zero);
        for &key in keys {
            let at = f.u(Op::And, &[key, low]);
            let bit = f.u(Op::Shl, &[one, at]);
            wanted = f.u(Op::Or, &[wanted, bit]);
            least = f.u(Op::UMin, &[least, key]);
            most = f.u(Op::UMax, &[most, key]);
        }
        let wanted = f.anchor(b, Op::Reduce(Reduce::Or), Ty::U32, &[wanted]);
        let least = f.anchor(b, Op::Reduce(Reduce::UMin), Ty::U32, &[least]);
        let most = f.anchor(b, Op::Reduce(Reduce::UMax), Ty::U32, &[most]);
        let yes = f.yes(true);
        let here = f.anchor(b, Op::HalfMask, Ty::U32, &[yes]);
        let wide = f.u(Op::ISub, &[most, least]);
        let near = f.b(Op::UCmp(Cmp::Lt), &[wide, lanes]);
        let away = f.u(Op::Not, &[here]);
        let missing = f.u(Op::And, &[wanted, away]);
        let held_here = f.b(Op::UCmp(Cmp::Eq), &[missing, zero]);
        let fits = f.and(near, held_here);
        f.end(b, End::If(fits, shared, direct));

        let lane = f.u(Op::Input(Input::LaneInWave), &[]);
        let lane = f.u(Op::And, &[lane, low]);
        let mine = f.u(Op::Shr, &[wanted, lane]);
        let mine = f.u(Op::And, &[mine, one]);
        let mine = f.b(Op::UCmp(Cmp::Ne), &[mine, zero]);
        let past = f.u(Op::ISub, &[lane, least]);
        let past = f.u(Op::And, &[past, low]);
        let own = f.u(Op::IAdd, &[least, past]);
        let columns = reads.len() / keys.len();
        let mut stands: HashMap<V, V> = HashMap::from_iter([(keys[0], own)]);
        let mut rows = Vec::new();
        for &v in crossed.iter().chain(&reads[..columns]) {
            let mut swap = Swap::new(&stands);
            let old = f.insts[v.0 as usize].clone();
            let args: Args = old.args.iter().map(|&a| swap.map(f, a)).collect();
            if args == old.args {
                continue;
            }
            let made = f.anchor(shared, old.op, old.ty, &args);
            f.only_where(made, Some(mine));
            f.insts[made.0 as usize].exact = old.exact;
            stands.insert(v, made);
        }
        for v in &reads[..columns] {
            let Some(&row) = stands.get(v) else { return refuse("a palette whose rows ask no key") };
            rows.push(row);
        }
        let mut parts: HashMap<V, Vec<(u8, V)>> = HashMap::default();
        for (k, inst) in f.insts.iter().enumerate() {
            if let Op::Part(n) = inst.op
                && inst.home == NOWHERE
                && group.contains(&inst.args[0])
            {
                parts.entry(inst.args[0]).or_default().push((n, V(k as u32)));
            }
        }
        let mut passed: HashMap<V, V> = HashMap::default();
        for (k, read) in reads.iter().enumerate() {
            let from = f.u(Op::And, &[keys[k / columns], low]);
            for (n, part) in parts.remove(read).unwrap_or_default() {
                let word = f.part(rows[k % columns], n);
                let ty = f.ty(word);
                let word = f.anchor(shared, Op::Shuffle, ty, &[word, from]);
                passed.insert(part, word);
            }
        }
        f.end(shared, End::Jump(join));
        f.end(direct, End::Jump(join));
        let mut swap = Swap::new(&passed);
        let mut fresh = HashSet::default();
        let mut owned = HashMap::default();
        for &v in held {
            let ty = f.ty(v);
            let own = swap.map(f, v);
            let phi = f.phi(join, ty);
            f.insts[phi.0 as usize].args = Args::from_slice(&[own, v]);
            fresh.insert(phi);
            owned.insert(v, phi);
        }
        swap_uses(f, &owned, |x| x != direct && x != shared, &fresh);
        Ok(())
    }
}
