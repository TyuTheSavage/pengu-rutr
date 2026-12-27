use crate::lane::maps::HashMap;

use super::family::{self, Craft};
use super::graph::Graph;
use super::ir::*;
use super::pass::{Among, clean, evenness, needed};
use super::{Refused, meet, refuse};
use crate::spirv::{ORDER, Order, ShaderOptions, ShaderStage};

type Made<T> = Result<T, Refused>;

const LANES: u32 = 32;
const JOINED: u8 = 5;
const WINDOW: u32 = LANES << JOINED;
const COARSE: u8 = 5;
const MOST_BITS: u8 = 8;
const DEAD: u32 = LANES;
const FINE: u32 = 2 * LANES;
const OCTANT: u8 = 3;
const ALONG: usize = 7;
const FREE: usize = 96;
const MOST_READS: usize = 12;
const MOST_STEPS: usize = 900;

pub(super) fn part(f: &Func, opts: &ShaderOptions, which: Order) -> Made<Func> {
    let f = asked(f, opts)?;
    match which {
        Order::Keys => keys(&f, opts),
        Order::Body => body(&f, opts),
    }
}

struct Spot {
    at: At,
    step: usize,
    key: V,
    held: Vec<V>,
}

fn asked(f: &Func, opts: &ShaderOptions) -> Made<Func> {
    if opts.stage != ShaderStage::Compute
        || opts.wave64
        || opts.dispatch_threads
        || opts.dispatch_rows
        || f.paired
        || f.joined != 0
        || family::threads(f, opts) != LANES
    {
        return refuse("an order for lanes that share more than a wave");
    }
    let g = Graph::of(f);
    let mut f = f.clone();
    let told = g.order.iter().flat_map(|&b| &f.blocks[b as usize].body).any(|&v| matches!(f.op(v), Op::Reorder { .. }));
    if !told {
        ask_before_rays(&mut f, &g)?;
    }
    Ok(f)
}

fn leading(f: &Func, g: &Graph, ends: impl Iterator<Item = At>) -> Vec<bool> {
    let mut leads = vec![false; f.blocks.len()];
    let mut stack: Vec<At> = ends.collect();
    while let Some(b) = stack.pop() {
        for &p in &f.blocks[b as usize].preds {
            if g.reached(p) && !std::mem::replace(&mut leads[p as usize], true) {
                stack.push(p);
            }
        }
    }
    leads
}

fn ask_before_rays(f: &mut Func, g: &Graph) -> Made<()> {
    let starts: Vec<(At, usize, V)> = g
        .order
        .iter()
        .filter_map(|&b| {
            let body = &f.blocks[b as usize].body;
            body.iter().position(|&v| matches!(f.op(v), Op::RayStart { .. })).map(|step| (b, step, body[step]))
        })
        .collect();
    let firsts: Vec<(At, usize, V)> = starts
        .iter()
        .copied()
        .filter(|&(at, ..)| {
            let leads = leading(f, g, std::iter::once(at));
            !starts.iter().any(|&(other, ..)| leads[other as usize])
        })
        .collect();
    if firsts.is_empty() {
        return refuse("an order for a program whose rays start in no one place");
    }
    let leads = leading(f, g, firsts.iter().map(|&(at, ..)| at));
    let mut known: Vec<V> = firsts.iter().filter_map(|&(.., ray)| f.insts[ray.0 as usize].guard).collect();
    for &b in g.order.iter().filter(|&&b| leads[b as usize]) {
        if let End::If(c, ..) = f.blocks[b as usize].end {
            known.push(c);
        }
    }
    if known.iter().all(|&c| f.uniform(c)) {
        return refuse("an order for rays every lane of a wave traces");
    }
    let along: Vec<V> = firsts.iter().flat_map(|&(.., ray)| f.args(ray)[ALONG..ALONG + 3].to_vec()).collect();
    let cheap = behind(f, known.clone());
    let whole = behind(f, known.into_iter().chain(along.iter().copied()).collect());
    let more: Vec<&Inst> = f.insts.iter().zip(whole.iter().zip(&cheap)).filter(|&(_, (&on, &had))| on && !had).map(|(inst, _)| inst).collect();
    let free = more.len() <= FREE && more.iter().all(|inst| inst.home == NOWHERE || inst.op == Op::Phi);
    let turned = free && along.iter().any(|&v| !f.uniform(v));
    for (&(at, step, ray), along) in firsts.iter().zip(along.chunks_exact(3)) {
        let mut key = f.word(0);
        if turned {
            for (axis, &v) in along.iter().enumerate() {
                let word = f.cast(v, Ty::U32);
                let (last, axis) = (f.word(31), f.word(axis as u32));
                let below = f.u(Op::Shr, &[word, last]);
                let below = f.u(Op::Shl, &[below, axis]);
                key = f.u(Op::Or, &[key, below]);
            }
        }
        let guard = f.insts[ray.0 as usize].guard;
        let ask = f.anchor(at, Op::Reorder { bits: if turned { OCTANT } else { 0 } }, Ty::None, &[key]);
        f.insts[ask.0 as usize].guard = guard;
        let body = &mut f.blocks[at as usize].body;
        body.pop();
        body.insert(step, ask);
    }
    Ok(())
}

fn spots(f: &Func, g: &Graph) -> Made<(u8, Vec<Spot>)> {
    let mut bits = None;
    let mut spots: Vec<Spot> = Vec::new();
    for &at in &g.order {
        for (step, &v) in f.blocks[at as usize].body.iter().enumerate() {
            let inst = &f.insts[v.0 as usize];
            if let Op::Reorder { bits: asked } = inst.op {
                if *bits.get_or_insert(asked) != asked || spots.last().is_some_and(|spot| spot.at == at) {
                    return refuse("two orders asked of one program");
                }
                spots.push(Spot { at, step, key: inst.args[0], held: inst.guard.into_iter().collect() });
            }
        }
    }
    let Some(bits) = bits else { return refuse("a program that asks for no order") };
    if bits > MOST_BITS {
        return refuse("an order by more bits than its counters hold");
    }
    let leads = leading(f, g, spots.iter().map(|spot| spot.at));
    if spots.iter().any(|spot| leads[spot.at as usize]) {
        return refuse("an order asked again after another");
    }
    Ok((bits, spots))
}

fn behind(f: &Func, roots: Vec<V>) -> Vec<bool> {
    let mut live = vec![false; f.insts.len()];
    let mut stack = roots;
    while let Some(v) = stack.pop() {
        if !std::mem::replace(&mut live[v.0 as usize], true) {
            let inst = &f.insts[v.0 as usize];
            stack.extend(inst.args.iter().chain(&inst.guard).copied());
        }
    }
    live
}

fn told_twice(op: Op) -> bool {
    match op {
        Op::Sample(how) => !matches!(how.lod, Lod::Implicit | Lod::Bias),
        Op::RayGet { .. } | Op::LoadShared | Op::Slope { .. } | Op::QuadAny | Op::QuadLane(_) | Op::QueryLod(_) => false,
        op => !op.writes(),
    }
}

fn keys(f: &Func, opts: &ShaderOptions) -> Made<Func> {
    let graph = Graph::of(f);
    let (bits, spots) = spots(f, &graph)?;
    let mut leads = leading(f, &graph, spots.iter().map(|spot| spot.at));
    for spot in &spots {
        leads[spot.at as usize] = true;
    }
    if graph.loops(f).iter().any(|l| leads[l.header as usize]) {
        return refuse("a key behind a loop");
    }
    let mut g = f.clone();
    let (zero, yes, no) = (g.word(0), g.yes(true), g.yes(false));
    let out = g.block();
    let (living, sorting) = (g.phi(out, Ty::Bool), g.phi(out, Ty::U32));
    let mut roots = vec![living, sorting];
    let way: Vec<At> = graph.order.iter().copied().filter(|&b| leads[b as usize]).collect();
    for &b in &way {
        let to = |t: At| if leads[t as usize] { t } else { out };
        let spot = spots.iter().find(|spot| spot.at == b);
        let end = match f.blocks[b as usize].end {
            _ if spot.is_some() => End::Jump(out),
            End::Jump(t) => End::Jump(to(t)),
            End::If(c, x, y) => End::If(c, to(x), to(y)),
            end => end,
        };
        g.blocks[b as usize].end = end;
        if let End::If(c, ..) = end {
            roots.push(c);
        }
        if successors(end).contains(&out) {
            let (on, by) = match spot {
                Some(spot) => (spot.held.iter().fold(yes, |on, &c| g.and(on, c)), spot.key),
                None => (no, zero),
            };
            g.blocks[out as usize].preds.push(b);
            g.insts[living.0 as usize].args.push(on);
            g.insts[sorting.0 as usize].args.push(by);
        }
    }
    for spot in &spots {
        g.blocks[spot.at as usize].body.truncate(spot.step);
    }
    let live = behind(&g, roots);
    let mut reads = 0;
    for &b in &way {
        let body: Vec<V> = g.blocks[b as usize].body.iter().copied().filter(|v| live[v.0 as usize]).collect();
        if body.iter().any(|&v| !told_twice(g.op(v))) {
            return refuse("a key that cannot be told before its program runs");
        }
        reads += body.iter().filter(|&&v| g.op(v).reads()).count();
        g.blocks[b as usize].body = body;
    }
    if reads > MOST_READS || live.iter().filter(|&&on| on).count() > MOST_STEPS {
        return refuse("a key that costs as much as its program");
    }

    let mut c = Craft::new(&g, opts);
    c.warps([WINDOW, 1, 1]);
    c.f.joined = JOINED;
    c.f.shared = Some(if bits > COARSE { FINE + (1 << bits) } else { FINE });
    let index = c.input(Input::Index);
    let lane = c.uk(Op::And, index, LANES - 1);
    let warp = c.input(Input::WaveInGroup);
    let window = c.input(Input::GroupId(0));
    let first = c.shl(window, JOINED.into());
    let group = c.add(first, warp);
    stand_in(&mut c, group, lane, Some(lane));
    c.replay(0, out)?;
    let (alive, key) = (c.carry(living)?, c.carry(sorting)?);
    let wide = c.input(Input::GroupCount(0));
    let real = c.lt(group, wide);
    let alive = c.and(alive, real);
    let (slot, told) = if bits == 0 { closed_up(&mut c, alive, lane, warp)? } else { sorted(&mut c, alive, key, bits, index)? };
    let Room { at: room, inside, place } = room(&mut c, window);
    let [low, high] = [3, 4].map(|k| c.u(Op::Push((ORDER + k) as u8), &[]));
    let base = c.f.pure(Op::Join64, Ty::U64, &[low, high]);
    let bytes = c.shl(place, 2);
    let at = c.address(base, bytes);
    let zero = c.word(0);
    let first = c.eq(index, zero);
    let first = c.and(first, inside);
    c.store(at, first, &[told]);
    let bytes = c.shl(slot, 1);
    let at = c.address(room, bytes);
    c.does(Op::StoreMemory { unit: 2, coherent: false }, Ty::None, &[at, inside, index]);
    Ok(clean(c.finish()))
}

fn stand_in(c: &mut Craft, group: V, local: V, wave: Option<V>) {
    let size = c.from.size.unwrap_or(c.opts.workgroup_size.map(|n| n.max(1)));
    for k in 0..c.from.insts.len() {
        let Op::Input(input) = c.from.insts[k].op else { continue };
        let new = match input {
            Input::GroupId(0) => group,
            Input::Index => local,
            Input::LocalId(axis) => {
                let axis = usize::from(axis);
                let stride: u32 = size[..axis].iter().product();
                if size[axis] == 1 { c.word(0) } else { c.bits(local, stride.trailing_zeros(), size[axis].trailing_zeros()) }
            }
            Input::WaveInGroup => c.word(0),
            Input::LaneInWave => match wave {
                Some(lane) => lane,
                None => continue,
            },
            _ => continue,
        };
        c.stand(V(k as u32), new);
    }
}

struct Room {
    at: V,
    inside: V,
    place: V,
}

fn room(c: &mut Craft, window: V) -> Room {
    let [low, high, most] = [0, 1, 2].map(|k| c.u(Op::Push((ORDER + k) as u8), &[]));
    let base = c.f.pure(Op::Join64, Ty::U64, &[low, high]);
    let (wide, tall) = (c.input(Input::GroupCount(0)), c.input(Input::GroupCount(1)));
    let (row, slice) = (c.input(Input::GroupId(1)), c.input(Input::GroupId(2)));
    let wide = c.uk(Op::IAdd, wide, LANES - 1);
    let wide = c.shr(wide, JOINED.into());
    let rows = c.mul(slice, tall);
    let rows = c.add(rows, row);
    let before = c.mul(rows, wide);
    let place = c.add(before, window);
    let first = c.shl(place, WINDOW.trailing_zeros());
    let inside = c.lt(first, most);
    let bytes = c.shl(first, 1);
    Room { at: c.address(base, bytes), inside, place }
}

fn closed_up(c: &mut Craft, alive: V, lane: V, warp: V) -> Made<(V, V)> {
    let (one, zero) = (c.word(1), c.word(0));
    let on = c.pick(alive, one, zero);
    let count = c.total(Reduce::Add, on);
    let leads = c.eq(lane, zero);
    c.when(leads, |c| {
        c.shared_store(warp, count);
        Ok(())
    })?;
    c.barrier();
    let counts = c.shared_load(lane);
    let all = c.total(Reduce::Add, counts);
    let some = c.ne(counts, zero);
    let told = told(c, some, all);
    let lower = c.lt(lane, warp);
    let counts = c.pick(lower, counts, zero);
    let before = c.total(Reduce::Add, counts);
    let mine = c.before(alive);
    let mine = c.add(before, mine);
    let dead = c.not(alive);
    let other = c.before(dead);
    let ahead = c.shl(warp, LANES.trailing_zeros());
    let ahead = c.sub(ahead, before);
    let other = c.add(other, ahead);
    let other = c.add(other, all);
    Ok((c.pick(alive, mine, other), told))
}

fn told(c: &mut Craft, some: V, all: V) -> V {
    let (one, zero) = (c.word(1), c.word(0));
    let some = c.pick(some, one, zero);
    let busy = c.total(Reduce::Add, some);
    let full = c.uk(Op::IAdd, all, LANES - 1);
    let full = c.shr(full, LANES.trailing_zeros());
    let full = c.shl(full, 16);
    c.u(Op::Or, &[busy, full])
}

fn below(c: &mut Craft, value: V, lane: V) -> (V, V) {
    let zero = c.word(0);
    let (mut all, mut under) = (value, zero);
    for k in 0..LANES.trailing_zeros() {
        let other = c.swapped_lanes(all, 1 << k);
        let upper = c.uk(Op::And, lane, 1 << k);
        let upper = c.ne(upper, zero);
        let more = c.add(under, other);
        under = c.pick(upper, more, under);
        all = c.add(all, other);
    }
    (under, all)
}

fn sorted(c: &mut Craft, alive: V, key: V, bits: u8, index: V) -> Made<(V, V)> {
    let lane = c.uk(Op::And, index, LANES - 1);
    let warp = c.shr(index, LANES.trailing_zeros());
    let low = u32::from(bits.saturating_sub(COARSE));
    let words = if low == 0 { FINE } else { FINE + (1 << bits) };
    let (one, zero) = (c.word(1), c.word(0));
    let key = c.uk(Op::And, key, (1 << bits) - 1);
    let coarse = c.shr(key, low);
    let most = c.word(words);
    let clears = c.lt(index, most);
    c.when(clears, |c| {
        c.shared_store(index, zero);
        Ok(())
    })?;
    c.barrier();
    let dead = c.not(alive);
    let off = c.pick(dead, one, zero);
    let off = c.total(Reduce::Add, off);
    let leads = c.eq(lane, zero);
    c.when(leads, |c| {
        let at = c.uk(Op::IAdd, warp, DEAD);
        c.shared_store(at, off);
        Ok(())
    })?;
    let rank = c.either(
        alive,
        |c| {
            let rank = c.shared_atomic(Atomic::Add, coarse, one);
            if low == 0 {
                return Ok(vec![rank]);
            }
            let at = c.uk(Op::IAdd, key, FINE);
            Ok(vec![c.shared_atomic(Atomic::Add, at, one)])
        },
        |_| Ok(vec![zero]),
    )?[0];
    c.barrier();
    let counts = c.shared_load(lane);
    let (under, all) = below(c, counts, lane);
    let start = c.does(Op::Shuffle, Ty::U32, &[under, coarse]);
    let mut mine = c.add(start, rank);
    if low != 0 {
        let part = c.uk(Op::And, key, (1 << low) - 1);
        let first = c.sub(key, part);
        for k in 0..(1 << low) - 1 {
            let at = c.uk(Op::IAdd, first, FINE + k);
            let count = c.shared_load(at);
            let k = c.word(k);
            let lower = c.lt(k, part);
            let count = c.pick(lower, count, zero);
            mine = c.add(mine, count);
        }
    }
    let at = c.uk(Op::IAdd, lane, DEAD);
    let counts = c.shared_load(at);
    let none = c.word(LANES);
    let some = c.ne(counts, none);
    let told = told(c, some, all);
    let lower = c.lt(lane, warp);
    let counts = c.pick(lower, counts, zero);
    let ahead = c.total(Reduce::Add, counts);
    let other = c.before(dead);
    let other = c.add(other, ahead);
    let other = c.add(other, all);
    Ok((c.pick(alive, mine, other), told))
}

fn placed(op: Op) -> bool {
    matches!(
        op,
        Op::LaneBit
            | Op::MaskWord(_)
            | Op::HalfMask
            | Op::ReadLane
            | Op::Shuffle
            | Op::Reduce(_)
            | Op::ReduceHalf(_)
            | Op::LaneXor(_)
            | Op::Prefix
    )
}

fn body(f: &Func, opts: &ShaderOptions) -> Made<Func> {
    let g = Graph::of(f);
    let live = needed(f, &g.order);
    let mut crossed = false;
    for inst in f.insts.iter().zip(&live).filter(|&(_, &on)| on).map(|(inst, _)| inst) {
        let alone = match inst.op {
            Op::Barrier | Op::Meet | Op::Abreast | Op::LoadShared | Op::StoreShared | Op::SharedAtomic(_) => false,
            Op::Slope { .. } | Op::QuadAny | Op::QuadLane(_) | Op::QueryLod(_) => false,
            Op::Sample(how) => !matches!(how.lod, Lod::Implicit | Lod::Bias),
            _ => true,
        };
        if !alone {
            return refuse("an order for lanes that work with the rest of their group");
        }
        crossed |= placed(inst.op);
    }
    let mut from = f.clone();
    let out = from.block();
    for &b in &g.order {
        let kept: Vec<V> = f.blocks[b as usize].body.iter().copied().filter(|&v| !matches!(f.op(v), Op::Reorder { .. })).collect();
        from.blocks[b as usize].body = kept;
        if f.blocks[b as usize].end == End::Stop {
            from.blocks[b as usize].end = End::Jump(out);
            from.blocks[out as usize].preds.push(b);
        }
    }

    let mut c = Craft::new(&from, opts);
    let group = c.input(Input::GroupId(0));
    let lane = c.input(Input::Index);
    let window = c.shr(group, JOINED.into());
    let Room { at: room, inside, .. } = room(&mut c, window);
    let near = c.uk(Op::And, group, LANES - 1);
    let near = c.shl(near, LANES.trailing_zeros());
    let slot = c.u(Op::Or, &[near, lane]);
    let row = c.shr(slot, 1);
    let bytes = c.shl(row, 2);
    let at = c.address(room, bytes);
    let word = c.load(at, inside, 1, 4)[0];
    let half = c.uk(Op::And, slot, 1);
    let half = c.shl(half, 4);
    let told = c.u(Op::Shr, &[word, half]);
    let told = c.uk(Op::And, told, WINDOW - 1);
    let mine = c.pick(inside, told, slot);
    let first = c.uk(Op::And, group, !(LANES - 1));
    let warp = c.shr(mine, LANES.trailing_zeros());
    let moved = c.add(first, warp);
    let local = c.uk(Op::And, mine, LANES - 1);
    stand_in(&mut c, moved, local, (!crossed).then_some(local));
    c.replay(0, out)?;
    let stood: Vec<Option<V>> = (0..from.insts.len()).map(|k| c.stood(V(k as u32))).collect();
    let made = c.finish();
    stays_apart(&from, &made, &stood, crossed)?;
    Ok(clean(made))
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Kin {
    lane: bool,
    wave: Option<u32>,
    loose: bool,
}

fn ways(f: &Func, g: &Graph, newly: &[bool]) -> Vec<u32> {
    let next = meet::after(f, g);
    let mut under: Vec<Vec<At>> = vec![Vec::new(); f.blocks.len()];
    for &b in &g.order {
        let end = f.blocks[b as usize].end;
        if !matches!(end, End::If(c, ..) if newly[c.0 as usize]) {
            continue;
        }
        let mut seen = vec![false; f.blocks.len()];
        let mut stack: Vec<At> = successors(end).to_vec();
        while let Some(x) = stack.pop() {
            if x == next[b as usize] || std::mem::replace(&mut seen[x as usize], true) {
                continue;
            }
            under[x as usize].push(b);
            stack.extend(successors(f.blocks[x as usize].end));
        }
    }
    let mut known: HashMap<Vec<At>, u32> = HashMap::default();
    under
        .into_iter()
        .map(|way| {
            let next = known.len() as u32;
            *known.entry(way).or_insert(next)
        })
        .collect()
}

fn stays_apart(f: &Func, made: &Func, stood: &[Option<V>], crossed: bool) -> Made<()> {
    const MIXED: &str = "what a wave counts beside what only its own group knows";
    let g = Graph::of(f);
    let live = needed(f, &g.order);
    let (was, now) = (evenness(f, Among::Wave, true), evenness(made, Among::Wave, true));
    let newly: Vec<bool> = (0..f.insts.len()).map(|k| was[k] && stood[k].is_some_and(|v| !now[v.0 as usize])).collect();
    let way = ways(f, &g, &newly);
    let mut kin = vec![Kin::default(); f.insts.len()];
    let mut again = true;
    while again {
        again = false;
        for (k, inst) in f.insts.iter().enumerate().filter(|&(k, _)| live[k]) {
            let mut all = Kin::default();
            let mut fresh = false;
            for a in inst.args.iter().chain(&inst.guard).map(|a| a.0 as usize) {
                all.lane |= kin[a].lane;
                all.loose |= kin[a].loose;
                fresh |= newly[a];
                all.wave = match (all.wave, kin[a].wave) {
                    (Some(x), Some(y)) if x != y => return refuse(MIXED),
                    (x, y) => x.or(y),
                };
            }
            let home = (inst.home != NOWHERE).then(|| way[inst.home as usize]);
            let next = match inst.op {
                Op::Input(Input::LaneInWave) => Kin { lane: crossed, ..Kin::default() },
                Op::LaneBit => Kin { lane: inst.args.iter().all(|&a| f.constant(a).is_some()), ..Kin::default() },
                Op::AnyLane => Kin { loose: true, ..Kin::default() },
                Op::First | Op::ReadLane => Kin { lane: false, wave: all.wave, loose: true },
                op if op.lanes() => Kin { lane: false, wave: home, loose: false },
                op if inst.home == NOWHERE || op == Op::Phi => {
                    if all.wave.is_some() && (fresh || op == Op::Phi && all.wave != home) {
                        return refuse(MIXED);
                    }
                    let told = matches!(op, Op::UCmp(_) | Op::SCmp(_)) && (all.wave.is_some() || all.loose);
                    Kin { lane: all.lane && !told, ..all }
                }
                op => {
                    if all.lane {
                        return refuse("a lane's place in its wave used as its place in the picture");
                    }
                    if all.wave.is_some() && (fresh || all.wave != home) || all.loose && fresh && op.writes() {
                        return refuse(MIXED);
                    }
                    all
                }
            };
            if next != kin[k] {
                kin[k] = next;
                again = true;
            }
        }
    }
    for &b in &g.order {
        if let End::If(c, ..) = f.blocks[b as usize].end {
            let told = kin[c.0 as usize];
            if told.lane || told.wave.is_some_and(|home| home != way[b as usize]) {
                return refuse(MIXED);
            }
        }
    }
    Ok(())
}
