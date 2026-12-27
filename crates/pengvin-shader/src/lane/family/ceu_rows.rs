use super::super::ir::*;
use super::super::{Refused, refuse};
use super::ceu_lanes::Lanes;
use super::ceu_reach::{Reach, words};
use super::corpo_slots::{held, shared};
use super::corpo_ways::Ways;
use super::{Idiom, Seen, Site, Sum};
use crate::spirv::{ShaderOptions, ShaderStage};

const MOST_TOUCHES: usize = 512;

pub(super) struct Records;

struct Access {
    by: V,
    home: At,
    sum: Sum,
    lo: u32,
    hi: u32,
    reads: bool,
}

struct Region {
    lo: u32,
    hi: u32,
    step: u32,
    all: Vec<usize>,
    guest: Option<usize>,
    hosted: bool,
}

impl Region {
    fn rows(&self) -> u32 {
        (self.hi - self.lo + 1).div_ceil(self.step)
    }

    fn row(&self, access: &Access) -> (Vec<(V, u32)>, i32) {
        let step = self.step as i32;
        let terms = access.sum.terms.iter().map(|&(v, by)| (v, (by as i32 / step) as u32)).collect();
        let from = access.sum.fixed.wrapping_sub(self.lo) as i32;
        (terms, from.div_euclid(step))
    }
}

fn divisor(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { divisor(b, a % b) }
}

fn step(all: &[usize], list: &[Access]) -> u32 {
    let by = all.iter().flat_map(|&k| &list[k].sum.terms).fold(0, |n, &(_, by)| divisor(n, (by as i32).unsigned_abs()));
    match by {
        0 => 1,
        by if by.is_multiple_of(4) => 4,
        by if by.is_multiple_of(3) => 3,
        by if by.is_multiple_of(2) => 2,
        _ => 1,
    }
}

fn regions(list: &[Access]) -> Vec<Region> {
    let mut order: Vec<usize> = (0..list.len()).collect();
    order.sort_by_key(|&k| (list[k].lo, list[k].hi, k));
    let mut out: Vec<Region> = Vec::new();
    for k in order {
        let (lo, hi) = (list[k].lo, list[k].hi);
        match out.last_mut() {
            Some(last) if lo <= last.hi => {
                last.hi = last.hi.max(hi);
                last.all.push(k);
            }
            _ => out.push(Region { lo, hi, step: 1, all: vec![k], guest: None, hosted: false }),
        }
    }
    for region in &mut out {
        region.step = step(&region.all, list);
    }
    out
}

fn beside(host: &Region, guest: &Region, list: &[Access]) -> usize {
    let own: Vec<_> = host.all.iter().filter(|&&k| list[k].reads).map(|&k| (list[k].home, host.row(&list[k]))).collect();
    let met = |k: usize| own.contains(&(list[k].home, guest.row(&list[k])));
    guest.all.iter().filter(|&&k| list[k].reads && met(k)).count()
}

fn hosted(all: &mut [Region], list: &[Access]) {
    let mut pairs = Vec::new();
    for (a, host) in all.iter().enumerate().filter(|(_, r)| r.step == 3) {
        for (b, guest) in all.iter().enumerate().filter(|(_, r)| r.step == 1 && r.lo != r.hi) {
            let met = beside(host, guest, list);
            if met != 0 && guest.rows() == host.rows() {
                pairs.push((met, a, b));
            }
        }
    }
    pairs.sort_by_key(|&(met, a, b)| (std::cmp::Reverse(met), a, b));
    for (_, a, b) in pairs {
        if all[a].guest.is_none() && !all[b].hosted {
            all[a].guest = Some(b);
            all[b].hosted = true;
        }
    }
}

fn lone(region: &Region, list: &[Access]) -> bool {
    let reads: Vec<_> = region.all.iter().filter(|&&k| list[k].reads).map(|&k| (list[k].home, region.row(&list[k]))).collect();
    reads.iter().enumerate().all(|(k, read)| !reads[..k].contains(read))
}

fn moved(sum: &Sum, step: u32, wide: u32, lo: u32, base: u32) -> Sum {
    let (step, wide) = (step as i32, wide as i32);
    let from = sum.fixed.wrapping_sub(lo) as i32;
    let fixed = from.div_euclid(step).wrapping_mul(wide).wrapping_add(from.rem_euclid(step));
    let terms = sum.terms.iter().map(|&(v, by)| (v, (by as i32 / step).wrapping_mul(wide) as u32)).collect();
    Sum { terms, fixed: base.wrapping_add(fixed as u32) }
}

impl Idiom for Records {
    fn name(&self) -> &'static str {
        "records of group memory read whole"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        if seen.opts.stage != ShaderStage::Compute {
            return Vec::new();
        }
        let all: Vec<(At, V)> = seen.body().filter(|&(_, v)| shared(f.op(v))).collect();
        if all.len() < 2 || all.len() > MOST_TOUCHES {
            return Vec::new();
        }
        let ways = Ways::of(seen);
        let Some(mut lanes) = Lanes::of(seen, &ways) else { return Vec::new() };
        let mut reach = Reach::of(&mut lanes);
        let room = held(seen);
        let mut list = Vec::with_capacity(all.len());
        for (home, by) in all {
            let Some((lo, hi)) = reach.span(by).filter(|&(_, hi)| hi < room) else { return Vec::new() };
            list.push(Access { by, home, sum: words(f, f.args(by)[0]), lo, hi, reads: f.op(by) == Op::LoadShared });
        }
        let mut areas = regions(&list);
        let split = |r: &Region| matches!(r.step, 2 | 4) && !r.lo.is_multiple_of(r.step) && !lone(r, &list);
        if !areas.iter().any(|r| r.step == 3 && !lone(r, &list) || split(r)) {
            return Vec::new();
        }
        hosted(&mut areas, &list);
        let mut places: Vec<Option<Sum>> = vec![None; list.len()];
        let mut next = 0u32;
        for region in areas.iter().filter(|r| !r.hosted) {
            let wide = if region.step == 3 { 4 } else { region.step };
            let base = next.next_multiple_of(wide);
            for &k in &region.all {
                places[k] = Some(moved(&list[k].sum, region.step, wide, region.lo, base));
            }
            if let Some(guest) = region.guest.map(|k| &areas[k]) {
                for &k in &guest.all {
                    places[k] = Some(moved(&list[k].sum, 1, 4, guest.lo, base + 3));
                }
            }
            next = base + region.rows() * wide;
        }
        if 4 * next > seen.opts.target.lds_limits.compute {
            return Vec::new();
        }
        let mut site = Site { words: vec![next], ..Site::default() };
        for (access, place) in list.iter().zip(places) {
            let Some(place) = place else { return Vec::new() };
            site.values.push(access.by);
            site.words.push(place.terms.len() as u32);
            site.words.push(place.fixed);
            for (v, by) in place.terms {
                site.values.push(v);
                site.words.push(by);
            }
        }
        vec![site]
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let (mut values, mut words) = (site.values.iter().copied(), site.words.iter().copied());
        let Some(room) = words.next() else { return refuse("group memory of no size") };
        while let Some(by) = values.next() {
            let (Some(count), Some(fixed)) = (words.next(), words.next()) else { return refuse("a record cut short") };
            let mut terms = Vec::with_capacity(count as usize);
            for _ in 0..count {
                let (Some(v), Some(by)) = (values.next(), words.next()) else { return refuse("a record cut short") };
                terms.push((v, by));
            }
            let at = Sum { terms, fixed }.build(f);
            f.insts[by.0 as usize].args[0] = at;
        }
        f.shared = Some(room);
        Ok(())
    }
}
