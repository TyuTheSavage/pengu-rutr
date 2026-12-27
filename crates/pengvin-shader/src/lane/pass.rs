use crate::lane::maps::{HashMap, HashSet};
use std::rc::Rc;

use super::graph::{Graph, Loop, NONE};
use super::ir::*;
use crate::spirv::indexed_abi::{CELL_READY, CELL_SLOT, CELL_STATE, IMAGE_NUMBER_MASK, IMAGE_NUMBER_STAMP};

const NOTHING: V = V(u32::MAX);

pub(super) type Facts = HashMap<V, bool>;

pub(super) fn learn(f: &Func, facts: &mut Facts, cond: V, on: bool) {
    let mut stack = vec![(cond, on)];
    while let Some((c, on)) = stack.pop() {
        if facts.insert(c, on) == Some(on) {
            continue;
        }
        if let Some(other) = f.inverse(c) {
            facts.insert(other, !on);
        }
        match (f.op(c), on) {
            (Op::BNot, _) => stack.push((f.args(c)[0], !on)),
            (Op::BAnd, true) | (Op::BOr, false) => stack.extend(f.args(c).iter().map(|&a| (a, on))),
            (Op::BAnd, false) => {
                for (k, &a) in f.args(c).iter().enumerate() {
                    if facts.get(&a) == Some(&true) {
                        stack.push((f.args(c)[1 - k], false));
                    }
                }
            }
            (Op::BOr, true) => {
                for (k, &a) in f.args(c).iter().enumerate() {
                    if facts.get(&a) == Some(&false) {
                        stack.push((f.args(c)[1 - k], true));
                    }
                }
            }
            _ => {}
        }
    }
}

pub(super) fn under(f: &mut Func, facts: &Facts, v: V, depth: u32) -> V {
    if facts.is_empty() { v } else { within(f, facts, v, depth, &mut HashMap::default()) }
}

fn within(f: &mut Func, facts: &Facts, v: V, depth: u32, memo: &mut HashMap<V, V>) -> V {
    if facts.is_empty() || depth == 0 {
        return v;
    }
    if let Some(&known) = memo.get(&v) {
        return known;
    }
    let made = without(f, facts, v, depth, memo);
    memo.insert(v, made);
    made
}

fn without(f: &mut Func, facts: &Facts, v: V, depth: u32, memo: &mut HashMap<V, V>) -> V {
    let (op, ty) = (f.op(v), f.ty(v));
    if ty == Ty::Bool {
        if let Some(&on) = facts.get(&v) {
            return f.yes(on);
        }
        if matches!(op, Op::BAnd | Op::BOr | Op::BNot | Op::BXor | Op::Select) {
            let old = Args::from_slice(f.args(v));
            let new: Args = old.iter().map(|&a| within(f, facts, a, depth - 1, memo)).collect();
            if new != old {
                return f.pure(op, ty, &new);
            }
        }
        return v;
    }
    if op == Op::Select {
        let old = Args::from_slice(f.args(v));
        let cond = within(f, facts, old[0], depth - 1, memo);
        if let Some(on) = f.constant(cond) {
            return within(f, facts, if on != 0 { old[1] } else { old[2] }, depth - 1, memo);
        }
        if cond != old[0] {
            return f.pure(op, ty, &[cond, old[1], old[2]]);
        }
    }
    if op == Op::Bits {
        let old = f.args(v)[0];
        let new = within(f, facts, old, depth - 1, memo);
        if new != old {
            return f.pure(op, ty, &[new]);
        }
    }
    v
}

pub(super) fn earliest(f: &Func, g: &Graph) -> Vec<At> {
    let mut early = vec![0; f.insts.len()];
    for &b in &g.order {
        for &v in f.blocks[b as usize].phis.iter().chain(&f.blocks[b as usize].body) {
            early[v.0 as usize] = b;
        }
    }
    let mut again = true;
    while again {
        again = false;
        for (k, inst) in f.insts.iter().enumerate() {
            if inst.home != NOWHERE {
                continue;
            }
            let mut deep = 0;
            for a in &inst.args {
                let at = early[a.0 as usize];
                if g.reached(at) && g.depth[at as usize] > g.depth[deep as usize] {
                    deep = at;
                }
            }
            if early[k] != deep {
                early[k] = deep;
                again = true;
            }
        }
    }
    early
}

fn equal_phis(f: &Func, g: &Graph) -> Vec<V> {
    let order = &g.order;
    let early = earliest(f, g);
    let mut stands: Vec<V> = (0..f.insts.len() as u32).map(V).collect();
    let phis: Vec<V> = order.iter().flat_map(|&b| f.blocks[b as usize].phis.iter().copied()).collect();
    for &p in &phis {
        stands[p.0 as usize] = NOTHING;
    }
    let find = |stands: &[V], mut v: V| {
        for _ in 0..64 {
            let next = stands[v.0 as usize];
            if next == v || next == NOTHING {
                return next;
            }
            v = next;
        }
        v
    };
    let mut again = true;
    while again {
        again = false;
        for &p in &phis {
            if stands[p.0 as usize] == p {
                continue;
            }
            let mut only = NOTHING;
            let mut mixed = false;
            let mut holes = false;
            for &a in f.args(p) {
                if f.undefined(a) {
                    holes = true;
                    continue;
                }
                let a = find(&stands, a);
                if a == NOTHING {
                    holes = true;
                    continue;
                }
                if a == p {
                    continue;
                }
                if only != NOTHING && only != a {
                    mixed = true;
                    break;
                }
                only = a;
            }
            let here = f.insts[p.0 as usize].home;
            let away = holes && only != NOTHING && {
                let from = early[only.0 as usize];
                !g.reached(from) || !g.dominates(from, here) || from == here
            };
            let next = if mixed || away { p } else { only };
            if next != stands[p.0 as usize] {
                stands[p.0 as usize] = next;
                again = true;
            }
        }
    }
    let kept: Vec<V> = phis.iter().copied().filter(|&p| stands[p.0 as usize] == p).collect();
    let mut class: HashMap<V, u32> = HashMap::default();
    let mut names: HashMap<(At, Ty), u32> = HashMap::default();
    for &p in &kept {
        let next = names.len() as u32;
        let id = *names.entry((f.insts[p.0 as usize].home, f.ty(p))).or_insert(next);
        class.insert(p, id);
    }
    let mut count = names.len();
    loop {
        let mut split: HashMap<(u32, Vec<(bool, u32)>), u32> = HashMap::default();
        let mut next: HashMap<V, u32> = HashMap::default();
        for &p in &kept {
            let key: Vec<(bool, u32)> = f
                .args(p)
                .iter()
                .map(|&a| {
                    let a = find(&stands, a);
                    match class.get(&a) {
                        Some(&c) => (true, c),
                        None => (false, a.0),
                    }
                })
                .collect();
            let id = split.len() as u32;
            let id = *split.entry((class[&p], key)).or_insert(id);
            next.insert(p, id);
        }
        class = next;
        if split.len() == count {
            break;
        }
        count = split.len();
    }
    let mut first: HashMap<u32, V> = HashMap::default();
    for &p in &kept {
        let lead = *first.entry(class[&p]).or_insert(p);
        stands[p.0 as usize] = lead;
    }
    stands
}

pub(super) fn settled(f: &Func) -> Vec<Option<u32>> {
    equal_phis(f, &Graph::of(f)).into_iter().map(|v| if v == NOTHING { None } else { f.constant(v) }).collect()
}

fn holds_mask(f: &Func, words: [V; 2]) -> bool {
    let mut stack: Vec<V> = words.into_iter().filter(|&v| v != NOTHING).collect();
    let mut seen = HashSet::default();
    while let Some(v) = stack.pop() {
        match f.op(v) {
            Op::MaskWord(_) => return true,
            Op::Phi | Op::And | Op::Or | Op::Xor | Op::Not if seen.insert(v) => stack.extend(f.args(v).iter().copied()),
            _ => {}
        }
    }
    false
}

struct Turning {
    memo: HashMap<[V; 2], V>,
    early: Vec<At>,
    work: Vec<(V, [V; 2])>,
}

impl Turning {
    fn of(&mut self, f: &mut Func, g: &Graph, words: [V; 2]) -> V {
        if let Some(&v) = self.memo.get(&words) {
            return v;
        }
        if let Some(v) = self.parted(f, g, words) {
            self.memo.insert(words, v);
            return v;
        }
        let joins = |v: V| (v != NOTHING && f.op(v) == Op::Phi).then(|| f.insts[v.0 as usize].home);
        let at = match words.map(joins) {
            [Some(a), Some(b)] => Some(if g.dominates(a, b) { b } else { a }),
            [a, b] => a.or(b),
        };
        let fits = |v: V, at: At| {
            v == NOTHING || joins(v) == Some(at) || f.constant(v).is_some() || f.undefined(v) || {
                let from = self.early[v.0 as usize];
                from != at && g.dominates(from, at)
            }
        };
        let made = if let Some(at) = at.filter(|&at| words.iter().all(|&v| fits(v, at))) {
            let phi = f.phi(at, Ty::Bool);
            self.work.push((phi, words));
            phi
        } else {
            let words: Args = words.into_iter().filter(|&v| v != NOTHING).collect();
            if words.iter().all(|&v| f.undefined(v)) { f.undef(Ty::Bool) } else { f.b(Op::LaneBit, &words) }
        };
        self.memo.insert(words, made);
        made
    }

    fn parted(&mut self, f: &mut Func, g: &Graph, words: [V; 2]) -> Option<V> {
        let [lo, hi] = words;
        let op = f.op(lo);
        if let Some(on) = match op {
            Op::And => Some(Op::BAnd),
            Op::Or => Some(Op::BOr),
            Op::Xor => Some(Op::BXor),
            _ => None,
        } && (hi == NOTHING || f.op(hi) == op)
        {
            let args: Vec<[V; 2]> = (0..2).map(|k| [f.args(lo)[k], if hi == NOTHING { NOTHING } else { f.args(hi)[k] }]).collect();
            if args.iter().any(|&pair| holds_mask(f, pair)) {
                let [a, b] = [args[0], args[1]].map(|pair| self.of(f, g, pair));
                return Some(f.pure(on, Ty::Bool, &[a, b]));
            }
        }
        if op == Op::Not && (hi == NOTHING || f.op(hi) == op) {
            let pair = [f.args(lo)[0], if hi == NOTHING { NOTHING } else { f.args(hi)[0] }];
            if holds_mask(f, pair) {
                let v = self.of(f, g, pair);
                return Some(f.not(v));
            }
        }
        if hi == NOTHING {
            return (op == Op::MaskWord(0)).then(|| f.args(lo)[0]);
        }
        let own = [op == Op::MaskWord(0), f.op(hi) == Op::MaskWord(1)];
        if own == [true, true] && f.args(lo)[0] == f.args(hi)[0] {
            return Some(f.args(lo)[0]);
        }
        if own == [false, false] {
            return None;
        }
        let bit = |f: &mut Func, own: bool, v: V| if own { f.args(v)[0] } else { f.b(Op::LaneBit, &[v, v]) };
        let (low, high) = (bit(f, own[0], lo), bit(f, own[1], hi));
        let lane = f.u(Op::Input(Input::LaneInWave), &[]);
        let half = f.word(32);
        let upper = f.b(Op::UCmp(Cmp::Ge), &[lane, half]);
        Some(f.select(upper, high, low))
    }

    fn fill(&mut self, f: &mut Func, g: &Graph) {
        while let Some((phi, words)) = self.work.pop() {
            let at = f.insts[phi.0 as usize].home;
            let args: Args = (0..f.blocks[at as usize].preds.len())
                .map(|k| {
                    let from = words.map(|v| {
                        if v != NOTHING && f.op(v) == Op::Phi && f.insts[v.0 as usize].home == at { f.args(v)[k] } else { v }
                    });
                    self.of(f, g, from)
                })
                .collect();
            f.insts[phi.0 as usize].args = args;
        }
    }
}

pub(super) fn turn_masks(f: &mut Func) -> usize {
    let g = Graph::of(f);
    let live = needed(f, &g.order);
    let mut turning = Turning { memo: HashMap::default(), early: earliest(f, &g), work: Vec::new() };
    let mut swaps: HashMap<V, V> = HashMap::default();
    for k in 0..live.len() {
        let v = V(k as u32);
        if !live[k] || f.op(v) != Op::LaneBit {
            continue;
        }
        let words = [f.args(v)[0], f.args(v).get(1).copied().unwrap_or(NOTHING)];
        if !holds_mask(f, words) {
            continue;
        }
        let to = turning.of(f, &g, words);
        turning.fill(f, &g);
        if to != v {
            swaps.insert(v, to);
        }
    }
    super::flow::swap_values(f, &swaps);
    swaps.len()
}

pub(super) fn lift_masks(f: &mut Func) -> usize {
    let g = Graph::of(f);
    let live = needed(f, &g.order);
    let phis: Vec<V> = g
        .order
        .iter()
        .flat_map(|&b| f.blocks[b as usize].phis.iter().copied())
        .filter(|&p| f.ty(p) == Ty::U32 && live[p.0 as usize])
        .collect();
    let mut half: HashMap<V, Option<u8>> = phis.iter().map(|&p| (p, None)).collect();
    let mut again = true;
    while again {
        again = false;
        for &p in &phis {
            let Some(&mine) = half.get(&p) else { continue };
            let mut found = mine;
            let mut good = true;
            for &a in f.args(p) {
                let k = match f.op(a) {
                    Op::MaskWord(k) => Some(k),
                    Op::Undef | Op::Const(0 | u32::MAX) => continue,
                    Op::Phi => match half.get(&a) {
                        Some(&k) => k,
                        None => {
                            good = false;
                            break;
                        }
                    },
                    _ => {
                        good = false;
                        break;
                    }
                };
                match (found, k) {
                    (Some(x), Some(y)) if x != y => good = false,
                    (None, Some(_)) => found = k,
                    _ => {}
                }
            }
            if !good {
                half.remove(&p);
                again = true;
            } else if found != mine {
                half.insert(p, found);
                again = true;
            }
        }
    }
    let mut stack: Vec<V> = phis.iter().copied().filter(|p| matches!(half.get(p), Some(Some(_)))).collect();
    while let Some(p) = stack.pop() {
        let mine = half[&p];
        for &a in f.args(p) {
            if let Some(k) = half.get_mut(&a)
                && k.is_none()
            {
                *k = mine;
                stack.push(a);
            }
        }
    }
    half.retain(|_, k| k.is_some());
    let told = half.keys().any(|&p| f.args(p).iter().any(|&a| matches!(f.op(a), Op::MaskWord(_)) && f.args(a).len() > 1));
    let dark = if told { super::meet::partial(f, &g, &evenness(f, Among::Wave, true)) } else { vec![false; f.blocks.len()] };
    let apart = |f: &Func, p: &V| dark[f.insts[p.0 as usize].home as usize];
    if half.keys().all(|p| apart(f, p)) {
        return 0;
    }
    let made: HashMap<V, V> = phis
        .iter()
        .filter(|p| half.contains_key(p))
        .map(|&p| {
            let home = f.insts[p.0 as usize].home;
            (p, f.phi(home, Ty::Bool))
        })
        .collect();
    for &p in phis.iter().filter(|p| made.contains_key(p)) {
        let to = made[&p];
        let args: Args = Args::from_slice(f.args(p));
        let args: Args = args
            .iter()
            .map(|&a| match f.op(a) {
                Op::MaskWord(_) => f.args(a)[0],
                Op::Const(bits) => f.yes(bits != 0),
                Op::Phi => made[&a],
                _ => f.undef(Ty::Bool),
            })
            .collect();
        f.insts[to.0 as usize].args = args;
    }
    let mut swaps: HashMap<V, V> = HashMap::default();
    for &p in phis.iter().filter(|p| made.contains_key(p)) {
        let to = made[&p];
        if apart(f, &p) {
            continue;
        }
        let home = f.insts[p.0 as usize].home;
        let word = f.raw(Op::MaskWord(half[&p].unwrap()), Ty::U32, Args::from_slice(&[to]), home);
        f.blocks[home as usize].body.insert(0, word);
        swaps.insert(p, word);
    }
    super::flow::swap_values(f, &swaps);
    swaps.len()
}

pub(super) fn sibling(f: &mut Func, word: V, by: i32, dwords: u8, memo: &mut HashMap<V, V>) -> Option<V> {
    if let Some(&v) = memo.get(&word) {
        return Some(v);
    }
    let made = match f.op(word) {
        Op::Part(k) => {
            let load = f.args(word)[0];
            let Op::Title { offset, .. } = f.op(load) else { return None };
            let op = Op::Title { dwords, offset: offset + 4 * i32::from(k) + by, wide: dwords.is_power_of_two() };
            let args = Args::from_slice(f.args(load));
            let home = f.insts[load.0 as usize].home;
            if home == NOWHERE {
                f.pure(op, Ty::Words(dwords), &args)
            } else {
                let made = f.raw(op, Ty::Words(dwords), args, home);
                f.only_where(made, f.insts[load.0 as usize].guard);
                let body = &mut f.blocks[home as usize].body;
                let at = body.iter().position(|&x| x == load)?;
                body.insert(at, made);
                made
            }
        }
        Op::Root { .. } => {
            let &[at, lo, hi, away] = f.args(word) else { return None };
            let at = f.constant(at)?.wrapping_add(f.constant(away)?) as i32 + by;
            f.pure(Op::Title { dwords, offset: at, wide: dwords.is_power_of_two() }, Ty::Words(dwords), &[lo, hi])
        }
        Op::Select => {
            let args = Args::from_slice(f.args(word));
            let a = sibling(f, args[1], by, dwords, memo)?;
            let b = sibling(f, args[2], by, dwords, memo)?;
            f.pure(Op::Select, Ty::Words(dwords), &[args[0], a, b])
        }
        Op::Phi => {
            let home = f.insts[word.0 as usize].home;
            let args = Args::from_slice(f.args(word));
            let to = f.phi(home, Ty::Words(dwords));
            memo.insert(word, to);
            let mut out = Args::new();
            for a in args {
                out.push(if f.undefined(a) { f.undef(Ty::Words(dwords)) } else { sibling(f, a, by, dwords, memo)? });
            }
            f.insts[to.0 as usize].args = out;
            to
        }
        _ => return None,
    };
    memo.insert(word, made);
    Some(made)
}

pub(super) fn one_lane(f: &Func, cond: V) -> Option<u32> {
    let Op::UCmp(Cmp::Eq) = f.op(cond) else { return None };
    let [a, b] = [f.args(cond)[0], f.args(cond)[1]];
    let lane = |v: V| f.op(v) == Op::Input(Input::LaneInWave);
    if lane(a) { f.constant(b) } else if lane(b) { f.constant(a) } else { None }
}

pub(super) fn told(f: &Func, v: V, depth: u32) -> String {
    let op = f.op(v);
    if depth == 0 || f.args(v).is_empty() {
        return format!("{op:?}");
    }
    let args: Vec<String> = f.args(v).iter().map(|&a| told(f, a, depth - 1)).collect();
    format!("{op:?}[{}]", args.join(" "))
}

pub(super) fn comes_from_a_table(f: &Func, v: V, seen: &mut HashSet<V>) -> bool {
    if !seen.insert(v) {
        return true;
    }
    match f.op(v) {
        Op::Part(_) => matches!(f.op(f.args(v)[0]), Op::Title { .. }),
        Op::Root { .. } | Op::Push(_) | Op::PushAt | Op::Row(_) | Op::Undef => true,
        Op::Select => f.args(v)[1..].iter().all(|&a| comes_from_a_table(f, a, seen)),
        Op::Phi => f.args(v).iter().all(|&a| comes_from_a_table(f, a, seen)),
        _ => false,
    }
}

pub(super) fn interned(f: &mut Func, literals: &mut super::Literals, key: ([u32; 4], bool)) -> Result<V, super::Refused> {
    if key.0[0] >> 15 & 1 != 0 {
        return super::refuse("a sampler addressed in texels");
    }
    let at = literals.iter().position(|l| *l == key).unwrap_or_else(|| {
        literals.push(key);
        literals.len() - 1
    });
    Ok(f.u(Op::Literal(at as u8), &[]))
}

pub(super) fn sampler_number(f: &mut Func, words: &[V]) -> V {
    if f.by_slot {
        return words[1];
    }
    let (n, mask) = (f.word(4), f.word(0xfff0_0000));
    let up = f.u(Op::Shl, &[words[3], n]);
    f.u(Op::And, &[up, mask])
}

pub(super) fn settle_slots(f: &mut Func, literals: &mut super::Literals) -> Result<usize, super::Refused> {
    let g = Graph::of(f);
    let live = needed(f, &g.order);
    let mut swaps: HashMap<V, V> = HashMap::default();
    let mut cells: HashMap<V, V> = HashMap::default();
    for k in 0..live.len() {
        if !live[k] {
            continue;
        }
        let v = V(k as u32);
        let args = Args::from_slice(f.args(v));
        match f.op(v) {
            Op::Sampler { shadow } => {
                let fixed: Vec<u32> = args.iter().filter_map(|&w| f.constant(w)).collect();
                let to = if let [a, b, c, d] = fixed[..] {
                    interned(f, literals, ([a, b, c, d], shadow))?
                } else if comes_from_a_table(f, args[3], &mut Default::default()) {
                    sampler_number(f, &args)
                } else {
                    return Err(super::Refused(format!("a sampler built by the program: {}", told(f, args[3], 4))));
                };
                swaps.insert(v, to);
            }
            Op::Cell(at) => {
                let Some(row) = sibling(f, args[0], 16, 4, &mut cells) else {
                    return Err(super::Refused(format!("a typed buffer built by the program: {}", told(f, args[0], 4))));
                };
                let part = f.part(row, at);
                swaps.insert(v, part);
            }
            _ => {}
        }
    }
    super::flow::swap_values(f, &swaps);
    Ok(swaps.len())
}

fn image_number(f: &mut Func, word: V, checked: bool) -> V {
    let mask = f.word(IMAGE_NUMBER_MASK);
    if !checked {
        return f.u(Op::And, &[word, mask]);
    }
    let (stamp, none) = (f.word(IMAGE_NUMBER_STAMP), f.word(0));
    let number = f.u(Op::Xor, &[word, stamp]);
    let image = f.b(Op::UCmp(Cmp::Le), &[number, mask]);
    f.select(image, number, none)
}

fn cell_state(f: &mut Func, number: V) -> Option<V> {
    let Op::Part(k) = f.op(number) else { return None };
    let row = f.args(number)[0];
    let state = k + (CELL_STATE - CELL_SLOT) as u8;
    let in_row = match f.op(row) {
        Op::Title { dwords, offset, .. } => state < dwords && (offset + 4 * i32::from(k)).rem_euclid(32) == 4 * CELL_SLOT as i32,
        Op::Select | Op::Phi => k == 0 && f.insts[row.0 as usize].ty == Ty::Words(4),
        _ => false,
    };
    in_row.then(|| f.part(row, state))
}

pub(super) fn check_slots(f: &mut Func, opts: &crate::spirv::ShaderOptions) -> usize {
    let numbered = opts.target.image_handles && !opts.texture_mirror();
    let checked = opts.target.tunes(super::SLOT_CHECKS);
    if !numbered && !checked {
        return 0;
    }
    let live = needed(f, &Graph::of(f).order);
    let mut found: HashMap<V, V> = HashMap::default();
    let mut changed = 0;
    for k in (0..live.len()).filter(|&k| live[k]) {
        let op = f.insts[k].op;
        let image = numbered && super::fuse::pictured(op).is_some();
        if !image && !(checked && matches!(op, Op::Typed { .. } | Op::StoreTyped { .. })) {
            continue;
        }
        let word = f.insts[k].args[0];
        let to = match found.get(&word) {
            Some(&to) => to,
            None if image => image_number(f, word, checked),
            None => {
                let Some(state) = cell_state(f, word) else { continue };
                let (ready, none) = (f.word(CELL_READY), f.word(0));
                let ready = f.b(Op::UCmp(Cmp::Eq), &[state, ready]);
                f.select(ready, word, none)
            }
        };
        found.insert(word, to);
        f.insts[k].args[0] = to;
        changed += 1;
    }
    changed
}

pub(super) fn roots(f: &Func, order: &[At]) -> Vec<V> {
    let mut all = Vec::new();
    for &b in order {
        let block = &f.blocks[b as usize];
        all.extend(block.body.iter().copied().filter(|&v| f.op(v).writes()));
        if let End::If(c, ..) = block.end {
            all.push(c);
        }
    }
    all
}

pub(super) fn needed(f: &Func, order: &[At]) -> Vec<bool> {
    dependencies(f, roots(f, order), |inst, stack| stack.extend(inst.args.iter().copied()))
}

fn dependencies(f: &Func, mut stack: Vec<V>, follow: impl Fn(&Inst, &mut Vec<V>)) -> Vec<bool> {
    let mut live = vec![false; f.insts.len()];
    while let Some(v) = stack.pop() {
        if std::mem::replace(&mut live[v.0 as usize], true) {
            continue;
        }
        let inst = &f.insts[v.0 as usize];
        follow(inst, &mut stack);
        stack.extend(inst.guard);
    }
    live
}

fn helper_inputs(f: &Func, roots: Vec<V>) -> Vec<bool> {
    let mut known: Vec<Option<bool>> = vec![None; f.insts.len()];
    for (k, inst) in f.insts.iter().enumerate() {
        if inst.ty != Ty::Bool {
            continue;
        }
        let arg = |i: usize| known[inst.args[i].0 as usize];
        known[k] = match inst.op {
            Op::Input(Input::Live) => Some(false),
            Op::Const(n) => Some(n != 0),
            Op::BNot => arg(0).map(|on| !on),
            Op::BAnd | Op::BOr => {
                let stop = Some(inst.op == Op::BOr);
                if arg(0) == stop || arg(1) == stop { stop } else { arg(0).and(arg(1)) }
            }
            Op::Select => arg(0).and_then(|on| arg(if on { 1 } else { 2 })),
            _ => None,
        };
    }
    dependencies(f, roots, |inst, stack| {
        let args = &inst.args;
        match inst.op {
            Op::Select => {
                if let Some(on) = known[args[0].0 as usize] {
                    stack.push(args[0]);
                    stack.push(args[if on { 1 } else { 2 }]);
                    return;
                }
            }
            Op::BAnd | Op::BOr => {
                if let Some(&v) = args.iter().find(|v| known[v.0 as usize] == Some(inst.op == Op::BOr)) {
                    stack.push(v);
                    return;
                }
            }
            _ => {}
        }
        stack.extend(args.iter().copied());
    })
}

pub(super) fn visible_results(f: &mut Func) {
    let mut facts = Facts::default();
    let mut roots = Vec::new();
    for (k, inst) in f.insts.iter().enumerate() {
        let v = V(k as u32);
        match inst.op {
            Op::Input(Input::Live) => {
                facts.insert(v, true);
            }
            Op::Phi | Op::Color { .. } | Op::Depth | Op::Stencil | Op::Coverage => {}
            op if !op.pure() || op.fixed_read() => roots.push(v),
            Op::Root { .. } | Op::Table { .. } | Op::PushAt | Op::Row(_) => roots.push(v),
            _ => {}
        }
        roots.extend(inst.guard);
    }
    if facts.is_empty() {
        return;
    }
    for block in &f.blocks {
        if let End::If(cond, ..) = block.end {
            roots.push(cond);
        }
    }
    let shared = helper_inputs(f, roots);
    let mut memo = HashMap::default();
    let mut changes = Vec::new();
    for (k, shared) in shared.into_iter().enumerate() {
        let inst = &f.insts[k];
        if !shared && inst.op == Op::Select {
            let cond = inst.args[0];
            let next = within(f, &facts, cond, 10, &mut memo);
            if next != cond {
                changes.push((k, next));
            }
        }
    }
    for (k, cond) in changes {
        f.insts[k].args[0] = cond;
    }
}

struct Rebuild<'a> {
    old: &'a Func,
    new: Func,
    stands: Vec<V>,
    memo: Vec<V>,
}

impl Rebuild<'_> {
    fn map(&mut self, v: V) -> V {
        let mut stack = vec![v];
        while let Some(&top) = stack.last() {
            let k = top.0 as usize;
            if self.memo[k] != NOTHING {
                stack.pop();
                continue;
            }
            let other = self.stands[k];
            if other == NOTHING {
                self.memo[k] = self.new.undef(self.old.insts[k].ty);
                stack.pop();
                continue;
            }
            if other != top {
                let known = self.memo[other.0 as usize];
                if known == NOTHING {
                    stack.push(other);
                } else {
                    self.memo[k] = known;
                    stack.pop();
                }
                continue;
            }
            let inst = &self.old.insts[k];
            if inst.home != NOWHERE {
                self.memo[k] = self.new.undef(inst.ty);
                stack.pop();
                continue;
            }
            let before = stack.len();
            stack.extend(inst.args.iter().copied().filter(|a| self.memo[a.0 as usize] == NOTHING));
            if stack.len() > before {
                continue;
            }
            let args: Args = inst.args.iter().map(|a| self.memo[a.0 as usize]).collect();
            self.new.exact = inst.exact;
            self.memo[k] = match inst.op {
                Op::Const(_) | Op::Undef => self.new.pure(inst.op, inst.ty, &[]),
                op => self.new.pure(op, inst.ty, &args),
            };
            self.new.exact = false;
            stack.pop();
        }
        self.memo[v.0 as usize]
    }
}

pub(super) fn rebuild(old: &Func) -> Func {
    super::stop_if_closing();
    let g = Graph::of(old);
    let stands = equal_phis(old, &g);
    let live = needed(old, &g.order);
    let even = spread(old, Among::Wave);
    let mut r = Rebuild { old, new: Func::default(), memo: vec![NOTHING; old.insts.len()], stands };
    r.new.paired = old.paired;
    r.new.by_slot = old.by_slot;
    r.new.mixed = old.mixed;
    r.new.parted = old.parted;
    r.new.size = old.size;
    r.new.shared = old.shared;
    r.new.joined = old.joined;
    let mut place = vec![NONE; old.blocks.len()];
    for &b in &g.order {
        let at = r.new.block();
        r.new.blocks[at as usize].apart = old.blocks[b as usize].apart;
        place[b as usize] = at;
    }
    for &b in &g.order {
        for &p in &old.blocks[b as usize].phis {
            if live[p.0 as usize] && r.stands[p.0 as usize] == p {
                r.memo[p.0 as usize] = r.new.phi(place[b as usize], old.ty(p));
            }
        }
    }
    let mut facts: Vec<Rc<Facts>> = vec![Rc::new(Facts::default()); r.new.blocks.len()];
    let mut reads: HashMap<(Op, Args, Option<V>), Vec<(At, V)>> = HashMap::default();
    let mut edges: HashMap<(At, At), V> = HashMap::default();
    let mut done = vec![false; old.blocks.len()];
    let mut reached = vec![false; old.blocks.len()];
    reached[0] = true;
    for &b in &g.order {
        if !reached[b as usize] {
            continue;
        }
        let at = place[b as usize];
        let mut known = if b == 0 { Rc::new(Facts::default()) } else { facts[place[g.idom[b as usize] as usize] as usize].clone() };
        let entries: Vec<At> = old.blocks[b as usize].preds.iter().copied().filter(|&p| g.reached(p)).collect();
        if let [only] = entries[..]
            && done[only as usize]
            && let End::If(_, a, c) = old.blocks[only as usize].end
            && a != c
            && let Some(&cond) = edges.get(&(only, only))
        {
            learn(&r.new, Rc::make_mut(&mut known), cond, a == b);
        }
        let mut memo = HashMap::default();
        for &v in &old.blocks[b as usize].body {
            if !live[v.0 as usize] {
                continue;
            }
            let inst = &old.insts[v.0 as usize];
            let guard = inst.guard.map(|x| {
                let x = r.map(x);
                within(&mut r.new, &known, x, 10, &mut memo)
            });
            let guard = match guard.and_then(|x| r.new.constant(x)) {
                Some(0) => {
                    r.memo[v.0 as usize] = r.new.undef(inst.ty);
                    continue;
                }
                Some(_) => None,
                None => guard,
            };
            let args: Args = inst
                .args
                .iter()
                .map(|&a| {
                    let a = r.map(a);
                    within(&mut r.new, &known, a, 10, &mut memo)
                })
                .collect();
            let mut args = args;
            if inst.op == Op::ReadLane
                && let Some(lane) = r.new.constant(args[1])
            {
                while r.new.op(args[0]) == Op::Select
                    && let Some(own) = one_lane(&r.new, r.new.args(args[0])[0])
                {
                    args[0] = r.new.args(args[0])[if own == lane { 1 } else { 2 }];
                }
            }
            let fixed = args.first().is_some_and(|&a| r.new.constant(a).is_some());
            let same = fixed || inst.args.first().is_some_and(|a| even[a.0 as usize]);
            let folded = match inst.op {
                Op::AnyLane
                | Op::First
                | Op::ReadLane
                | Op::QuadLane(_)
                | Op::LaneXor(_)
                | Op::Shuffle
                | Op::Reduce(
                    Reduce::And
                    | Reduce::Or
                    | Reduce::UMin
                    | Reduce::UMax
                    | Reduce::SMin
                    | Reduce::SMax
                    | Reduce::Min
                    | Reduce::Max,
                ) if same => Some(args[0]),
                Op::QuadAny if fixed => Some(args[0]),
                Op::MaskWord(_) if r.new.is(args[0], 0) && args.get(1).is_none_or(|&rest| r.new.is(rest, 0)) => Some(r.new.word(0)),
                Op::MaskWord(_) if fixed && args.len() == 1 => Some(r.new.word(u32::MAX)),
                Op::Demote | Op::Leave if r.new.is(args[0], 0) => {
                    continue;
                }
                _ => None,
            };
            if let Some(value) = folded {
                r.memo[v.0 as usize] = value;
                continue;
            }
            if inst.op.fixed_read() {
                let before = [None, guard]
                    .iter()
                    .filter_map(|&guard| reads.get(&(inst.op, args.clone(), guard)))
                    .flatten()
                    .find(|&&(from, _)| g.dominates(from, b));
                if let Some(&(_, value)) = before {
                    r.memo[v.0 as usize] = value;
                    continue;
                }
                let made = r.new.anchor(at, inst.op, inst.ty, &args);
                r.new.only_where(made, guard);
                reads.entry((inst.op, args, guard)).or_default().push((b, made));
                r.memo[v.0 as usize] = made;
                continue;
            }
            let made = r.new.anchor(at, inst.op, inst.ty, &args);
            r.new.only_where(made, guard);
            r.new.insts[made.0 as usize].exact = inst.exact;
            r.memo[v.0 as usize] = made;
            if inst.op == Op::Leave {
                learn(&r.new, Rc::make_mut(&mut known), args[0], false);
                memo.clear();
            }
        }
        let end = match old.blocks[b as usize].end {
            End::If(c, yes, no) => {
                let c = r.map(c);
                let c = within(&mut r.new, &known, c, 10, &mut memo);
                match r.new.constant(c) {
                    Some(on) => End::Jump(if on != 0 { yes } else { no }),
                    None => {
                        edges.insert((b, b), c);
                        End::If(c, yes, no)
                    }
                }
            }
            end => end,
        };
        for to in successors(end) {
            reached[to as usize] = true;
        }
        let end = match end {
            End::Jump(to) => End::Jump(place[to as usize]),
            End::If(c, yes, no) => End::If(c, place[yes as usize], place[no as usize]),
            end => end,
        };
        r.new.end(at, end);
        facts[at as usize] = known;
        done[b as usize] = true;
    }
    let mut home = vec![NONE; r.new.blocks.len()];
    for (b, &at) in place.iter().enumerate() {
        if at != NONE {
            home[at as usize] = b as u32;
        }
    }
    for &b in &g.order {
        if !reached[b as usize] {
            continue;
        }
        let at = place[b as usize];
        let phis: Vec<V> =
            old.blocks[b as usize].phis.iter().copied().filter(|&p| live[p.0 as usize] && r.stands[p.0 as usize] == p).collect();
        if phis.is_empty() {
            continue;
        }
        let mut all: Vec<Args> = vec![Args::new(); phis.len()];
        for from in r.new.blocks[at as usize].preds.clone() {
            let was = home[from as usize];
            let k = old.blocks[b as usize].preds.iter().position(|&x| x == was).unwrap();
            let mut known = facts[from as usize].clone();
            if let End::If(c, yes, no) = r.new.blocks[from as usize].end
                && yes != no
            {
                learn(&r.new, Rc::make_mut(&mut known), c, yes == at);
            }
            let mut memo = HashMap::default();
            for (args, &p) in all.iter_mut().zip(&phis) {
                let mut v = r.map(old.args(p)[k]);
                if r.new.op(v) == Op::LaneBit && r.new.args(v).iter().any(|&w| pointer(&r.new, w)) {
                    v = r.new.undef(Ty::Bool);
                }
                args.push(within(&mut r.new, &known, v, 10, &mut memo));
            }
        }
        for (args, &p) in all.into_iter().zip(&phis) {
            let made = r.memo[p.0 as usize];
            r.new.insts[made.0 as usize].args = args;
        }
    }
    r.new
}

fn pointer(f: &Func, v: V) -> bool {
    match f.op(v) {
        Op::Push(_) | Op::PushAt | Op::Row(_) => true,
        Op::Part(_) => matches!(f.op(f.args(v)[0]), Op::Title { .. }),
        _ => false,
    }
}

pub(super) fn size(f: &Func) -> (usize, usize) {
    let g = Graph::of(f);
    let live = needed(f, &g.order);
    (live.iter().filter(|&&l| l).count(), g.order.len())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Among {
    Wave,
    Group,
}

fn level(f: &Func, g: &Graph, split: &[bool], b: At) -> bool {
    let top = g.idom[b as usize];
    if split[top as usize] && top != b {
        return false;
    }
    let mut stack: Vec<At> = f.blocks[b as usize].preds.clone();
    let mut seen = HashSet::default();
    while let Some(x) = stack.pop() {
        if !g.reached(x) || !seen.insert(x) {
            continue;
        }
        if split[x as usize] {
            return false;
        }
        if x != top {
            stack.extend(f.blocks[x as usize].preds.iter().copied());
        }
    }
    true
}

pub(super) fn crossings(f: &Func, g: &Graph, split: &[bool]) -> Vec<bool> {
    crossed(f, g, &super::meet::after(f, g), split)
}

fn crossed(f: &Func, g: &Graph, next: &[At], split: &[bool]) -> Vec<bool> {
    let mut met = vec![NONE; f.blocks.len()];
    let mut all = vec![false; f.blocks.len()];
    let mut way = vec![NONE; f.blocks.len()];
    let mut mixed = vec![false; f.blocks.len()];
    for &top in g.order.iter().filter(|&&b| split[b as usize]) {
        let join = next[top as usize];
        let mut list: Vec<At> = Vec::new();
        let mut stack = successors(f.blocks[top as usize].end).to_vec();
        while let Some(b) = stack.pop() {
            if b != join && std::mem::replace(&mut met[b as usize], top) != top {
                list.push(b);
                stack.extend(successors(f.blocks[b as usize].end));
            }
        }
        if (join as usize) < f.blocks.len() {
            list.push(join);
        }
        list.sort_unstable_by_key(|&b| g.number[b as usize]);
        'anew: loop {
            for &b in &list {
                way[b as usize] = NONE;
            }
            let (mut first, mut again) = (true, true);
            while again {
                again = false;
                for &b in &list {
                    let (mut own, mut clash) = (NONE, false);
                    for &p in &f.blocks[b as usize].preds {
                        let from = if p == top {
                            b
                        } else if p == join {
                            NONE
                        } else {
                            way[p as usize]
                        };
                        if from != NONE {
                            clash |= own != NONE && own != from;
                            own = from;
                        }
                    }
                    if clash && !std::mem::replace(&mut mixed[b as usize], true) && !first {
                        continue 'anew;
                    }
                    if mixed[b as usize] {
                        own = b;
                    }
                    again |= way[b as usize] != own;
                    way[b as usize] = own;
                }
                first = false;
            }
            break;
        }
        for b in list {
            all[b as usize] |= mixed[b as usize];
            mixed[b as usize] = false;
            way[b as usize] = NONE;
        }
    }
    all
}

pub(super) fn settle_uniform(f: &mut Func) {
    let uniform = spread(f, Among::Wave);
    for (inst, on) in f.insts.iter_mut().zip(uniform) {
        inst.uniform = on;
    }
}

fn unsettled(f: &Func, g: &Graph) -> HashSet<V> {
    let mut out = HashSet::default();
    let mut starts = vec![(0, 0)];
    for &b in &g.order {
        let body = &f.blocks[b as usize].body;
        starts.extend((0..body.len()).filter(|&k| f.op(body[k]) == Op::Barrier).map(|k| (b, k + 1)));
    }
    for start in starts {
        let mut stack = vec![start];
        let mut seen = HashSet::default();
        let (mut loads, mut stored) = (Vec::new(), false);
        while let Some((b, from)) = stack.pop() {
            if !seen.insert((b, from)) {
                continue;
            }
            let mut on = true;
            for &v in &f.blocks[b as usize].body[from..] {
                match f.op(v) {
                    Op::LoadShared => loads.push(v),
                    Op::StoreShared | Op::SharedAtomic(_) => stored = true,
                    Op::Barrier => {
                        on = false;
                        break;
                    }
                    _ => {}
                }
            }
            if on {
                stack.extend(successors(f.blocks[b as usize].end).into_iter().map(|to| (to, 0)));
            }
        }
        if stored {
            out.extend(loads);
        }
    }
    out
}

pub(super) fn spread(f: &Func, among: Among) -> Vec<bool> {
    evenness(f, among, false)
}

pub(super) fn evenness(f: &Func, among: Among, exact: bool) -> Vec<bool> {
    let group = among == Among::Group;
    let g = Graph::of(f);
    let racing = if group { unsettled(f, &g) } else { Default::default() };
    let loops = g.loops(f);
    let n = f.insts.len();
    let mut uniform: Vec<bool> = (0..n).map(|_| true).collect();
    let varies = |op: Op| {
        matches!(
            op,
            Op::LaneBit | Op::Interp { .. } | Op::InterpHalf { .. } | Op::Prefix | Op::QuadAny | Op::QuadLane(_) | Op::LaneXor(_) | Op::Shuffle | Op::Slope { .. }
                | Op::SharedAtomic(_) | Op::BufferAtomic(_) | Op::ImageAtomic { .. } | Op::RayStep { .. } | Op::RayGet { .. }
        ) || matches!(op, Op::Input(i) if !(if group { i.even_in_group() } else { i.even() }))
            || group && matches!(op, Op::ReadLane | Op::HalfMask)
            || f.paired && matches!(op, Op::ReduceHalf(_) | Op::HalfMask)
    };
    let always = |op: Op| {
        matches!(op, Op::Const(_) | Op::Undef)
            || !group && matches!(op, Op::AnyLane | Op::MaskWord(_) | Op::First | Op::ReadLane | Op::Reduce(_))
            || !group && !f.paired && matches!(op, Op::ReduceHalf(_) | Op::HalfMask | Op::Meet)
    };
    let mut home = vec![NONE; n];
    for &b in &g.order {
        for &v in f.blocks[b as usize].phis.iter().chain(&f.blocks[b as usize].body) {
            home[v.0 as usize] = b;
        }
    }
    let early = if loops.is_empty() { Vec::new() } else { earliest(f, &g) };
    let next = if exact { super::meet::after(f, &g) } else { Vec::new() };
    let (mut known, mut crosses) = (vec![false; f.blocks.len()], vec![false; f.blocks.len()]);
    let mut again = true;
    while again {
        again = false;
        let mut split = vec![false; f.blocks.len()];
        for &b in &g.order {
            if let End::If(c, ..) = f.blocks[b as usize].end {
                split[b as usize] = !uniform[c.0 as usize];
            }
        }
        let torn: Vec<&Loop> = loops
            .iter()
            .filter(|l| {
                g.order.iter().any(|&b| {
                    l.has(b) && split[b as usize] && successors(f.blocks[b as usize].end).iter().any(|&t| !l.has(t))
                })
            })
            .collect();
        let left = |v: V, to: At| torn.iter().any(|l| l.has(early[v.0 as usize]) && !l.has(to));
        if !torn.is_empty() {
            for &b in &g.order {
                let block = &f.blocks[b as usize];
                let asked = block.body.iter().map(|&v| &f.insts[v.0 as usize]).flat_map(|i| i.args.iter().chain(&i.guard)).copied();
                let end = if let End::If(c, ..) = block.end { Some(c) } else { None };
                for a in asked.chain(end) {
                    if uniform[a.0 as usize] && left(a, b) {
                        uniform[a.0 as usize] = false;
                        again = true;
                    }
                }
            }
        }
        let mut levels: HashMap<At, bool> = HashMap::default();
        if exact && split != known {
            crosses = crossed(f, &g, &next, &split);
            known.clone_from(&split);
        }
        for v in 0..n {
            if !uniform[v] {
                continue;
            }
            let inst = &f.insts[v];
            if always(inst.op) {
                continue;
            }
            let mut same = !varies(inst.op) && !racing.contains(&V(v as u32)) && inst.args.iter().chain(&inst.guard).all(|a| uniform[a.0 as usize]);
            if same && inst.op == Op::Phi && home[v] != NONE {
                let b = home[v];
                same = *levels.entry(b).or_insert_with(|| if exact { !crosses[b as usize] } else { level(f, &g, &split, b) });
            }
            if same && !torn.is_empty() {
                same = !inst.args.iter().any(|&a| left(a, early[v]));
            }
            if !same {
                uniform[v] = false;
                again = true;
            }
        }
    }
    uniform
}

/// Whether a lane that passes one more of the tests can only drop out of `c`, never come in.
fn drops_out(f: &Func, c: V, on: bool, tests: &[V], unequal: &[V], turned: &HashSet<V>) -> bool {
    if tests.contains(&c) {
        return !on;
    }
    if unequal.contains(&c) {
        return on;
    }
    if !turned.contains(&c) {
        return true;
    }
    match f.op(c) {
        Op::BNot => drops_out(f, f.args(c)[0], !on, tests, unequal, turned),
        Op::BAnd | Op::BOr => f.args(c).iter().all(|&a| drops_out(f, a, on, tests, unequal, turned)),
        _ => false,
    }
}

fn asks_others(op: Op) -> bool {
    matches!(
        op,
        Op::Reduce(_)
            | Op::ReduceHalf(_)
            | Op::MaskWord(_)
            | Op::HalfMask
            | Op::AnyLane
            | Op::Prefix
            | Op::First
            | Op::ReadLane
            | Op::Shuffle
    )
}

pub(super) fn lone_turns(f: &mut Func) -> usize {
    let g = Graph::of(f);
    let live = needed(f, &g.order);
    let loops = g.loops(f);
    let asking: Vec<V> = (0..f.insts.len() as u32).map(V).filter(|&v| live[v.0 as usize] && asks_others(f.op(v))).collect();
    let mut users: HashMap<V, Vec<V>> = HashMap::default();
    for (k, inst) in f.insts.iter().enumerate() {
        if !live[k] {
            continue;
        }
        for &a in inst.args.iter().chain(&inst.guard) {
            users.entry(a).or_default().push(V(k as u32));
        }
    }
    let mut ends: HashMap<V, Vec<At>> = HashMap::default();
    for &b in &g.order {
        if let End::If(c, ..) = f.blocks[b as usize].end {
            ends.entry(c).or_default().push(b);
        }
    }
    let mut facts: Vec<Rc<Facts>> = vec![Rc::new(Facts::default()); f.blocks.len()];
    let mut under_guard: HashMap<V, Facts> = HashMap::default();
    for &b in &g.order {
        if b == 0 {
            continue;
        }
        let mut known = facts[g.idom[b as usize] as usize].clone();
        if let [only] = f.blocks[b as usize].preds[..]
            && let End::If(c, yes, no) = f.blocks[only as usize].end
            && yes != no
        {
            learn(f, Rc::make_mut(&mut known), c, yes == b);
        }
        facts[b as usize] = known;
    }
    let firsts: Vec<V> = (0..f.insts.len() as u32).map(V).filter(|&v| live[v.0 as usize] && f.op(v) == Op::First).collect();
    let mut swaps = Vec::new();
    'next: for first in firsts {
        let source = f.args(first)[0];
        let bare = |mut v: V| {
            while f.op(v) == Op::Bits {
                v = f.args(v)[0];
            }
            v
        };
        let tests: Vec<V> = users
            .get(&first)
            .into_iter()
            .flatten()
            .copied()
            .filter(|&u| f.op(u) == Op::UCmp(Cmp::Eq) && f.args(u).iter().any(|&a| bare(a) == bare(source)))
            .collect();
        let unequal: Vec<V> = users
            .get(&first)
            .into_iter()
            .flatten()
            .copied()
            .filter(|&u| f.op(u) == Op::UCmp(Cmp::Ne) && f.args(u).iter().any(|&a| bare(a) == bare(source)))
            .collect();
        if tests.is_empty() && unequal.is_empty() {
            continue;
        }
        let told = |all: &Facts| {
            tests.iter().any(|t| all.get(t) == Some(&true)) || unequal.iter().any(|t| all.get(t) == Some(&false))
        };
        let mut holds = |facts: &Facts, guard: Option<V>| {
            told(facts)
                || guard.is_some_and(|guard| {
                    told(under_guard.entry(guard).or_insert_with(|| {
                        let mut all = Facts::default();
                        learn(f, &mut all, guard, true);
                        all
                    }))
                })
        };
        let mut stack: Vec<V> = users.get(&first).into_iter().flatten().copied().filter(|u| !tests.contains(u) && !unequal.contains(u)).collect();
        let mut seen: HashSet<V> = stack.iter().copied().collect();
        let mut loads = Vec::new();
        while let Some(u) = stack.pop() {
            let inst = &f.insts[u.0 as usize];
            if inst.op == Op::Phi {
                let b = inst.home;
                for (k, &a) in inst.args.iter().enumerate() {
                    if (a == first || seen.contains(&a)) && !holds(&facts[f.blocks[b as usize].preds[k] as usize], None) {
                        continue 'next;
                    }
                }
                continue;
            }
            if inst.home != NOWHERE {
                if holds(&facts[inst.home as usize], inst.guard) {
                    continue;
                }
                if !inst.op.fixed_read() {
                    continue 'next;
                }
                loads.push(u);
            } else if matches!(inst.op, Op::Block { .. } | Op::QuerySize(_)) {
                continue 'next;
            }
            for &b in ends.get(&u).into_iter().flatten() {
                if !holds(&facts[b as usize], None) {
                    continue 'next;
                }
            }
            for &w in users.get(&u).into_iter().flatten() {
                if seen.insert(w) {
                    stack.push(w);
                }
            }
        }
        let mut turned: HashSet<V> = tests.iter().chain(&unequal).copied().collect();
        let mut stack: Vec<V> = turned.iter().copied().collect();
        while let Some(t) = stack.pop() {
            for &w in users.get(&t).into_iter().flatten() {
                let inst = &f.insts[w.0 as usize];
                let follows = inst.home == NOWHERE
                    || inst.op == Op::Phi
                        && inst.args.iter().zip(&f.blocks[inst.home as usize].preds).any(|(&a, &from)| a == t && !g.dominates(inst.home, from));
                if follows && turned.insert(w) {
                    stack.push(w);
                }
            }
        }
        let home = f.insts[first.0 as usize].home;
        let around = loops.iter().filter(|l| l.has(home)).min_by_key(|l| l.size);
        // a loop that takes one value per turn asks whether any lane is left for the next one
        let goes_round = |v: V| {
            let (Some(l), Some(guard)) = (around, f.insts[first.0 as usize].guard) else { return false };
            if f.op(v) != Op::AnyLane || users.contains_key(&v) {
                return false;
            }
            let left = f.args(v)[0];
            let implies = |a: V, b: V| {
                let mut known = Facts::default();
                learn(f, &mut known, a, true);
                known.get(&b) == Some(&true)
            };
            let header = &f.blocks[l.header as usize];
            drops_out(f, left, true, &tests, &unequal, &turned)
                && ends.get(&v).into_iter().flatten().all(|&b| {
                    successors(f.blocks[b as usize].end).iter().any(|&to| to == l.header || !l.has(to))
                })
                && header.phis.iter().any(|&p| {
                    implies(guard, p)
                        && f.args(p).iter().zip(&header.preds).all(|(&a, &from)| !l.has(from) || implies(a, left))
                })
        };
        for &v in asking.iter().filter(|&&v| v != first) {
            let inst = &f.insts[v.0 as usize];
            if around.is_some_and(|l| !l.has(inst.home)) || goes_round(v) {
                continue;
            }
            if inst.args.iter().chain(&inst.guard).any(|a| turned.contains(a)) || holds(&facts[inst.home as usize], inst.guard) {
                continue 'next;
            }
        }
        swaps.push((first, source, loads));
    }
    let count = swaps.len();
    for (first, source, loads) in swaps {
        if let Some(exec) = f.insts[first.0 as usize].guard {
            for v in loads {
                let guard = match f.insts[v.0 as usize].guard {
                    Some(held) => f.and(held, exec),
                    None => exec,
                };
                f.only_where(v, Some(guard));
            }
        }
        let source = {
            let ty = f.ty(first);
            f.cast(source, ty)
        };
        let block = f.insts[first.0 as usize].home;
        f.blocks[block as usize].body.retain(|&v| v != first);
        for inst in &mut f.insts {
            for a in inst.args.iter_mut().chain(&mut inst.guard) {
                if *a == first {
                    *a = source;
                }
            }
        }
        for b in &mut f.blocks {
            if let End::If(c, yes, no) = b.end
                && c == first
            {
                b.end = End::If(source, yes, no);
            }
        }
    }
    count
}

pub(super) fn clean(mut f: Func) -> Func {
    let mut last = size(&f);
    for round in 0..8 {
        f = rebuild(&f);
        if turn_masks(&mut f) + lift_masks(&mut f) != 0 {
            f = rebuild(&f);
        }
        let turns = lone_turns(&mut f);
        let now = size(&f);
        if turns == 0 && round > 0 && now == last {
            break;
        }
        last = now;
    }
    settle_uniform(&mut f);
    f
}
