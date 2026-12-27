use crate::lane::maps::HashMap;

use super::super::flow::swap_values;
use super::super::ir::*;
use super::super::pass::Among;
use super::super::{Refused, refuse};
use super::ceu_copy::{Strip, parts_of, split_sum, stirs};
use super::ceu_lanes::Lanes;
use super::corpo_slots::held;
use super::corpo_ways::Ways;
use super::{Idiom, Seen, Site, Sum, group};
use crate::spirv::indexed_abi::SDIM_2D;
use crate::spirv::{ShaderOptions, ShaderStage};

const FEWEST: usize = 3;
const MOST_THREADS: u32 = 256;
const PARTS: u32 = 4;

pub(super) struct Near;

struct Spot {
    from: [Sum; 2],
    own: [Sum; 2],
    row: [Vec<Option<u32>>; 2],
}

struct Plan {
    own: V,
    near: Vec<(V, [Sum; 2])>,
    wide: u32,
    room: u32,
    threads: u32,
    waited: bool,
}

fn spot(lanes: &mut Lanes, v: V) -> Option<Spot> {
    let seen = lanes.seen;
    let f = seen.f;
    let on = lanes.at(v);
    let mut side = |at: V| {
        let (from, moving) = split_sum(seen, &Sum::of(f, at));
        let mut place: Vec<Option<u32>> = on.iter().map(|&on| on.then_some(from.fixed)).collect();
        for &(v, by) in &moving.terms {
            let row = lanes.row(v);
            for (at, told) in place.iter_mut().zip(row.iter()) {
                if let Some(held) = at {
                    *held = held.wrapping_add((*told)?.wrapping_mul(by));
                }
            }
        }
        let own = Sum { fixed: from.fixed, ..moving };
        Some((Sum { fixed: 0, ..from }, own, place))
    };
    let of = f.args(v);
    let ((a, p, x), (b, q, y)) = (side(of[1])?, side(of[2])?);
    Some(Spot { from: [a, b], own: [p, q], row: [x, y] })
}

fn plain(f: &Func, v: V) -> bool {
    matches!(f.op(v), Op::Fetch { dim, .. } if u32::from(dim) == SDIM_2D)
}

fn calm(seen: &Seen, ways: &Ways, a: V, b: V) -> bool {
    let f = seen.f;
    let when = |v: V| {
        let (b, k) = ways.spot(v);
        (seen.graph.number[b as usize], k)
    };
    let stays = |op: Op| matches!(op, Op::Barrier | Op::Abreast);
    seen.body().all(|(_, v)| !(when(a) < when(v) && when(v) < when(b)) || !stirs(f, v) || stays(f.op(v)))
}

fn found(seen: &Seen) -> Option<Plan> {
    let f = seen.f;
    let list: Vec<V> = seen.body().map(|(_, v)| v).filter(|&v| plain(f, v)).collect();
    let size = group(f, seen.opts);
    let threads: u32 = size.iter().product();
    if list.len() <= FEWEST || threads > MOST_THREADS || !threads.is_multiple_of(32) {
        return None;
    }
    let ways = Ways::of(seen);
    let mut lanes = Lanes::of(seen, &ways)?;
    let parted = |v: V| {
        let uses = seen.uses(v);
        uses.ends.is_empty() && uses.values.iter().all(|&u| matches!(f.op(u), Op::Part(_)))
    };
    let turning = |v: V| seen.loops().iter().any(|l| l.has(ways.spot(v).0));
    let level = |b: At| ways.known(b).keys().all(|&c| seen.even(c, Among::Group)) && !seen.partial(b);
    for &own in &list {
        let inst = &f.insts[own.0 as usize];
        if turning(own) || inst.guard.is_some() || !level(inst.home) || !parted(own) || !seen.even(inst.args[0], Among::Group) {
            continue;
        }
        let Some(at) = spot(&mut lanes, own) else { continue };
        let wide = (0..threads).find_map(|w| {
            let wide = w + 1;
            let fits = (0..threads as usize).all(|k| match (at.row[0][k], at.row[1][k]) {
                (Some(x), Some(y)) => x < wide && y.checked_mul(wide).and_then(|row| row.checked_add(x)) == Some(k as u32),
                _ => false,
            });
            (wide.is_power_of_two() && fits).then_some(wide)
        });
        let Some(wide) = wide else { continue };
        let tall = threads / wide;
        let mut near: Vec<(V, [Sum; 2])> = Vec::new();
        for &other in list.iter().filter(|&&other| other != own) {
            let far = &f.insts[other.0 as usize];
            let rest = far.op == inst.op && far.args[0] == inst.args[0] && far.args[3..] == inst.args[3..];
            let after = seen.graph.dominates(inst.home, far.home) && ways.spot(own) != ways.spot(other);
            if !rest || !after || far.guard.is_some() || turning(other) || !parted(other) || !calm(seen, &ways, own, other) {
                continue;
            }
            let Some(there) = spot(&mut lanes, other) else { continue };
            let inside = there.row[0].iter().zip(&there.row[1]).all(|(x, y)| x.is_none_or(|x| x < wide) && y.is_none_or(|y| y < tall));
            if inside && there.from == at.from && there.row[0].iter().any(Option::is_some) {
                near.push((other, there.own));
            }
        }
        let Some(first) = near.first().map(|one| one.0).filter(|_| near.len() >= FEWEST) else { continue };
        let when = |v: V| {
            let (b, k) = ways.spot(v);
            (seen.graph.number[b as usize], k)
        };
        let same = ways.spot(own).0 == ways.spot(first).0 && ways.spot(own).1 > ways.spot(first).1;
        let room = held(seen);
        if same || near.iter().any(|one| when(one.0) < when(first)) || 4 * (room + threads * PARTS) > seen.opts.target.lds_limits.compute {
            continue;
        }
        let waits: Vec<V> = seen.body().map(|(_, v)| v).filter(|&v| matches!(f.op(v), Op::Barrier | Op::Abreast)).collect();
        let waited = near.iter().all(|one| ways.waited(&waits, own, one.0));
        return Some(Plan { own, near, wide, room, threads, waited });
    }
    None
}

impl Idiom for Near {
    fn name(&self) -> &'static str {
        "texels a lane beside has already read"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        if seen.opts.stage != ShaderStage::Compute || seen.f.paired {
            return Vec::new();
        }
        found(seen).map(|plan| Site { values: vec![plan.own], ..Site::default() }).into_iter().collect()
    }

    fn rewrite(&self, f: &mut Func, _: &Site, opts: &ShaderOptions) -> Result<(), Refused> {
        let plan = {
            let seen = Seen::of(f, opts);
            found(&seen)
        };
        let Some(Plan { own, near, wide, room, threads, waited }) = plan else { return refuse("a texel nobody else reads") };
        let index = f.u(Op::Input(Input::Index), &[]);
        let (two, base, shift) = (f.word(2), f.word(room), f.word(wide.trailing_zeros()));
        let mut asked: Vec<u8> = near.iter().flat_map(|one| parts_of(f, one.0)).map(|part| part.0).collect();
        asked.sort_unstable();
        asked.dedup();
        let place = f.u(Op::Shl, &[index, two]);
        let place = f.u(Op::IAdd, &[place, base]);
        let words: Vec<(V, V)> = asked
            .iter()
            .map(|&k| {
                let word = f.part(own, k);
                let far = f.word(k.into());
                (f.u(Op::IAdd, &[place, far]), f.cast(word, Ty::U32))
            })
            .collect();
        let mut strip = Strip::before(f, own)?;
        strip.past();
        for (at, word) in words {
            strip.put(Op::StoreShared, Ty::None, &[at, word], None);
        }
        if !waited {
            strip.put(Op::Barrier, Ty::None, &[], None);
        }
        let mut swaps = HashMap::default();
        for (v, own) in near {
            let sides = own.map(|sum| sum.build(f));
            let row = f.u(Op::Shl, &[sides[1], shift]);
            let at = f.u(Op::IAdd, &[row, sides[0]]);
            let at = f.u(Op::Shl, &[at, two]);
            let at = f.u(Op::IAdd, &[at, base]);
            let parts = parts_of(f, v);
            let mut strip = Strip::before(f, v)?;
            for &k in &asked {
                let own: Vec<V> = parts.iter().filter(|part| part.0 == k).map(|part| part.1).collect();
                if own.is_empty() {
                    continue;
                }
                let far = strip.f.word(k.into());
                let at = strip.f.u(Op::IAdd, &[at, far]);
                let word = strip.put(Op::LoadShared, Ty::U32, &[at], None);
                for part in own {
                    let ty = strip.f.ty(part);
                    let held = strip.f.cast(word, ty);
                    swaps.insert(part, held);
                }
            }
        }
        swap_values(f, &swaps);
        f.shared = Some(room + threads * PARTS);
        Ok(())
    }
}
