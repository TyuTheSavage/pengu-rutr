use crate::lane::maps::{HashMap, HashSet};

use super::super::flow::{split, swap_values};
use super::super::ir::*;
use super::super::pass::Among;
use super::super::{Refused, refuse};
use super::ceu_copy::{closed, copied, ends, landed, left_behind, parts_of, split_sum, turned, within};
use super::ceu_lanes::Lanes;
use super::corpo_slots::held;
use super::corpo_ways::Ways;
use super::fios_tries::mapped;
use super::luz_late::beside;
use super::{Idiom, Seen, Site, Sum, Turns, group, straight};
use crate::spirv::{ShaderOptions, ShaderStage};

const FARTHEST: u32 = 8;
const MOST_SIDE: u32 = 16;

pub(super) struct Blur;

struct Plan {
    before: At,
    header: At,
    out: At,
    blocks: Vec<At>,
    turn: V,
    reach: V,
    read: V,
    along: V,
    across: V,
    steps: Sum,
    lanes: Sum,
    along_from: Sum,
    across_from: Sum,
    tall: u32,
    wide: u32,
    parts: u32,
    room: u32,
    outs: Vec<V>,
}

fn whole(f: &Func, v: V) -> Option<V> {
    let near = |v: V| matches!(f.op(v), Op::SToF | Op::UToF).then(|| f.args(v)[0]);
    let half = |v: V| f.constant(v).is_some_and(|bits| [0.0, 0.5].contains(&f32::from_bits(bits)));
    near(v).or_else(|| {
        let of = f.args(v);
        (f.op(v) == Op::FAdd && half(of[1])).then(|| near(of[0])).flatten()
    })
}

fn cone(f: &Func, roots: &[V]) -> HashSet<V> {
    let mut stack = roots.to_vec();
    let mut met = HashSet::default();
    while let Some(v) = stack.pop() {
        if met.insert(v) && f.insts[v.0 as usize].home == NOWHERE {
            stack.extend(f.args(v).iter().copied());
        }
    }
    met
}

fn side(lanes: &mut Lanes, v: V) -> Option<(Sum, Sum, Vec<u32>)> {
    let seen = lanes.seen;
    let (from, moving) = split_sum(seen, &Sum::of(seen.f, v));
    let mut place = vec![0u32; lanes.threads as usize];
    for &(v, by) in &moving.terms {
        let row = lanes.row(v);
        for (at, told) in place.iter_mut().zip(row.iter()) {
            *at = at.checked_add((*told)?.checked_mul(by)?)?;
        }
    }
    Some((from, moving, place))
}

fn plan(seen: &Seen, l: &Turns) -> Option<Plan> {
    let f = seen.f;
    let (before, &[(test, out)]) = (l.before?, &l.exits[..]) else { return None };
    let ways = Ways::of(seen);
    let even = |v: V| seen.even(v, Among::Group);
    let level = ways.known(before).keys().all(|&c| even(c)) && !seen.partial(before);
    let alone = !seen.loops().iter().any(|o| o.header != l.header && (l.has(o.header) || o.has(l.header)));
    if !level || !alone || f.blocks[before as usize].end != End::Jump(l.header) || f.blocks[out as usize].preds != [test] {
        return None;
    }
    let body = within(seen, l);
    let mut textures = body.iter().copied().filter(|&v| matches!(f.op(v), Op::Sample(_)));
    let (Some(read), None) = (textures.next(), textures.next()) else { return None };
    let Op::Sample(how) = f.op(read) else { return None };
    let still = body.iter().all(|&v| v == read || f.op(v).fixed_read());
    let shape = !beside(f.op(read)) && how.gather.is_none() && !how.shadow && matches!(how.lod, Lod::Level | Lod::Zero);
    if !still || !shape || f.insts[read.0 as usize].guard.is_some() || !l.once(seen, ways.spot(read).0) {
        return None;
    }
    let End::If(c, yes, _) = f.blocks[test as usize].end else { return None };
    let (c, on) = straight(f, c);
    let leaves = (yes == out) == on;
    let (turn, next, reach) = turned(seen, l).into_iter().find_map(|phi| {
        let (start, next) = ends(seen, l, phi)?;
        let reach = (f.op(start) == Op::FNeg).then(|| f.args(start)[0])?;
        let of = f.args(next);
        let one = |v: V| f.is(v, 1.0f32.to_bits());
        let steps = f.op(next) == Op::FAdd && of.contains(&phi) && of.iter().any(|&a| one(a));
        (f.ty(phi) == Ty::F32 && steps && even(reach) && l.holds(seen, reach)).then_some((phi, next, reach))
    })?;
    let ends_past = match (f.op(c), f.args(c)) {
        (Op::FCmp(Cmp::Lt, _), &[a, b]) => leaves && a == reach && b == next,
        (Op::FCmp(Cmp::Gt, _), &[a, b]) => leaves && a == next && b == reach,
        (Op::FCmp(Cmp::Le, _), &[a, b]) => !leaves && a == next && b == reach,
        (Op::FCmp(Cmp::Ge, _), &[a, b]) => !leaves && a == reach && b == next,
        _ => return None,
    };
    let of = f.args(read);
    let all = cone(f, of);
    let users = |x: V| all.iter().copied().filter(|&u| f.insts[u.0 as usize].home == NOWHERE && f.args(u).contains(&x)).collect::<Vec<V>>();
    let (mut along, mut others) = (None, Vec::new());
    for u in users(turn) {
        let other = f.args(u).iter().copied().find(|&a| a != turn)?;
        let own = whole(f, other)?;
        if f.op(u) != Op::FAdd || along.is_some_and(|along| along != own) || users(other) != [u] {
            return None;
        }
        along = Some(own);
        others.push(other);
    }
    let along = along?;
    if of.contains(&turn) || others.iter().any(|v| of.contains(v)) {
        return None;
    }
    let mut leaves_in: Vec<V> = Vec::new();
    let mut stack: Vec<V> = of.to_vec();
    let mut met = HashSet::default();
    while let Some(v) = stack.pop() {
        if !met.insert(v) || even(v) || v == turn || v == along {
            continue;
        }
        if matches!(f.op(v), Op::SToF | Op::UToF) {
            let own = f.args(v)[0];
            if own == along && !others.contains(&v) && (of.contains(&v) || !users(v).iter().all(|u| others.contains(u))) {
                return None;
            }
            if own != along && !leaves_in.contains(&own) {
                leaves_in.push(own);
            }
            continue;
        }
        if f.insts[v.0 as usize].home != NOWHERE {
            return None;
        }
        stack.extend(f.args(v).iter().copied());
    }
    let &[across] = &leaves_in[..] else { return None };
    let still_there = |v: V| even(v) && l.holds(seen, v) || !even(v);
    if !ends_past || !met.iter().all(|&v| v == turn || still_there(v)) || !l.holds(seen, along) || !l.holds(seen, across) {
        return None;
    }
    let count = {
        let uses = seen.uses(read);
        let part = |u: V| if let Op::Part(k) = f.op(u) { Some(u32::from(k) + 1) } else { None };
        let parts: Option<Vec<u32>> = uses.values.iter().map(|&u| part(u)).collect();
        parts.filter(|_| uses.ends.is_empty())?.into_iter().max()?
    };
    let size = group(f, seen.opts);
    let threads: u32 = size.iter().product();
    let mut lanes = Lanes::of(seen, &ways)?;
    let (along_from, steps, rows) = side(&mut lanes, along)?;
    let (across_from, columns, places) = side(&mut lanes, across)?;
    let (tall, wide) = (rows.iter().max()? + 1, places.iter().max()? + 1);
    let fair = tall <= MOST_SIDE && wide <= MOST_SIDE && wide.is_power_of_two() && tall * wide == threads && threads.is_multiple_of(32);
    let room = held(seen);
    let words = wide * (tall + 2 * FARTHEST) * 4;
    let fits = fair && 4 * (room + words) <= seen.opts.target.lds_limits.compute;
    fits.then(|| Plan {
        before,
        header: l.header,
        out,
        blocks: l.blocks.clone(),
        turn,
        reach,
        read,
        along,
        across,
        steps,
        lanes: columns,
        along_from,
        across_from,
        tall,
        wide,
        parts: count,
        room,
        outs: left_behind(seen, l),
    })
}

impl Idiom for Blur {
    fn name(&self) -> &'static str {
        "a line of texels a whole group shares"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        if seen.opts.stage != ShaderStage::Compute || seen.f.paired && seen.body().any(|(_, v)| seen.f.op(v).lanes()) {
            return Vec::new();
        }
        let taken = seen.body().any(|(_, v)| matches!(seen.f.op(v), Op::Barrier | Op::LoadShared | Op::StoreShared | Op::SharedAtomic(_)));
        let l = seen.loops().iter().filter(|_| !taken).find(|l| plan(seen, l).is_some());
        l.map(|l| Site { entry: l.header, ..Site::default() }).into_iter().collect()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, opts: &ShaderOptions) -> Result<(), Refused> {
        let plan = {
            let seen = Seen::of(f, opts);
            seen.loops().iter().find(|l| l.header == site.entry).and_then(|l| plan(&seen, l))
        };
        let Some(plan) = plan else { return refuse("a line of texels no longer read in turns") };
        let threads = plan.tall * plan.wide;
        let numbers = [threads, plan.wide - 1, plan.wide.trailing_zeros(), 2, plan.room, 1, plan.tall];
        let [threads, column, shift, two, room, one, tall] = numbers.map(|k| f.word(k));
        let (first, most, none) = (f.float(1.0), f.float(FARTHEST as f32), f.float(0.0));
        let cut = f.f(Op::Trunc, &[plan.reach]);
        let exact = f.b(Op::FCmp(Cmp::Eq, true), &[cut, plan.reach]);
        let (low, high) = (f.b(Op::FCmp(Cmp::Ge, true), &[plan.reach, first]), f.b(Op::FCmp(Cmp::Le, true), &[plan.reach, most]));
        let fits = f.and(low, high);
        let fits = f.and(fits, exact);
        let reach = f.u(Op::FToU, &[plan.reach]);

        let len = f.blocks[plan.before as usize].body.len();
        let old = split(f, plan.before, len);
        let [fill, head, take, wait] = [0; 4].map(|_: u32| f.block());
        f.end(plan.before, End::If(fits, fill, old));
        f.end(fill, End::Jump(head));
        let index = f.u(Op::Input(Input::Index), &[]);
        let at = f.phi(head, Ty::U32);
        let both = f.u(Op::Shl, &[reach, one]);
        let rows = f.u(Op::IAdd, &[both, tall]);
        let texels = f.u(Op::Shl, &[rows, shift]);
        let more = f.b(Op::UCmp(Cmp::Lt), &[at, texels]);
        f.end(head, End::If(more, take, wait));
        let (row, lane) = (f.u(Op::Shr, &[at, shift]), f.u(Op::And, &[at, column]));
        let (along, across) = (plan.along_from.build(f), plan.across_from.build(f));
        let along = f.u(Op::IAdd, &[along, row]);
        let along = f.u(Op::ISub, &[along, reach]);
        let across = f.u(Op::IAdd, &[across, lane]);
        let map = HashMap::from_iter([(plan.along, along), (plan.across, across), (plan.turn, none)]);
        let inst = f.insts[plan.read.0 as usize].clone();
        let args: Args = inst.args.iter().map(|&a| mapped(f, &map, a)).collect();
        let texel = f.anchor(take, inst.op, inst.ty, &args);
        let place = f.u(Op::Shl, &[at, two]);
        let place = f.u(Op::IAdd, &[place, room]);
        for k in 0..plan.parts {
            let own = f.part(texel, k as u8);
            let own = f.cast(own, Ty::U32);
            let k = f.word(k);
            let to = f.u(Op::IAdd, &[place, k]);
            f.anchor(take, Op::StoreShared, Ty::None, &[to, own]);
        }
        let next = f.u(Op::IAdd, &[at, threads]);
        f.end(take, End::Jump(head));
        f.insts[at.0 as usize].args = Args::from_slice(&[index, next]);
        f.anchor(wait, Op::Barrier, Ty::None, &[]);

        closed(f, plan.out, &plan.outs, &plan.blocks.iter().copied().collect());
        let known = f.blocks[plan.out as usize].preds.len();
        let leave = HashMap::from_iter([(plan.out, plan.out)]);
        let made = copied(f, &plan.blocks, &leave, &[(wait, old, plan.header)], HashMap::default(), |_, _, _| None)?;
        landed(f, plan.out, known, &made)?;
        let (read, turn) = (made.values[&plan.read], made.values[&plan.turn]);
        let home = f.insts[read.0 as usize].home;
        let gone = f.f(Op::FAdd, &[turn, plan.reach]);
        let gone = f.u(Op::FToU, &[gone]);
        let (row, lane) = (plan.steps.build(f), plan.lanes.build(f));
        let row = f.u(Op::IAdd, &[row, gone]);
        let row = f.u(Op::Shl, &[row, shift]);
        let own = f.u(Op::IAdd, &[row, lane]);
        let own = f.u(Op::Shl, &[own, two]);
        let own = f.u(Op::IAdd, &[own, room]);
        let Some(spot) = f.blocks[home as usize].body.iter().position(|&v| v == read) else { return refuse("a texel that is gone") };
        f.blocks[home as usize].body.remove(spot);
        let mut swaps = HashMap::default();
        let parts = parts_of(f, read);
        for k in 0..plan.parts {
            let far = f.word(k);
            let from = f.u(Op::IAdd, &[own, far]);
            let word = f.raw(Op::LoadShared, Ty::U32, Args::from_slice(&[from]), home);
            f.blocks[home as usize].body.insert(spot, word);
            for &(_, part) in parts.iter().filter(|part| u32::from(part.0) == k) {
                let ty = f.ty(part);
                swaps.insert(part, f.cast(word, ty));
            }
        }
        swap_values(f, &swaps);
        f.shared = Some(plan.room + plan.wide * (plan.tall + 2 * FARTHEST) * 4);
        f.paired = false;
        Ok(())
    }
}
