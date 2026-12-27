use std::collections::BTreeMap;
use crate::lane::maps::HashMap;

use super::super::flow::swap_values;
use super::super::ir::*;
use super::super::{Refused, refuse};
use super::corpo_ways::{Ways, read_only};
use super::{Idiom, Seen, Site, Sum};
use crate::spirv::{ShaderOptions, ShaderStage};

const ROW: u32 = 16;
const DEEP: u32 = 8;
const FEWEST_BYTES: u32 = 12;

pub(super) struct Rows;
pub(super) struct Straddles;

#[derive(Clone)]
struct Piece {
    base: V,
    index: Option<V>,
    fixed: u32,
    sum: Sum,
    align: u32,
    bytes: u32,
}

fn piece(f: &Func, v: V) -> Option<Piece> {
    let inst = &f.insts[v.0 as usize];
    let Op::Memory { dwords, align, coherent: false, fixed: false } = inst.op else { return None };
    if inst.home == NOWHERE {
        return None;
    }
    let (mut base, mut fixed) = (inst.args[0], 0u32);
    while f.op(base) == Op::Add64
        && let Some(k) = f.constant(f.args(base)[1])
    {
        fixed = fixed.checked_add(k)?;
        base = f.args(base)[0];
    }
    let mut index = None;
    if f.op(base) == Op::Add64 {
        index = Some(f.args(base)[1]);
        base = f.args(base)[0];
    }
    let mut sum = index.map_or_else(Sum::default, |index| Sum::of(f, index));
    sum.fixed = sum.fixed.wrapping_add(fixed);
    Some(Piece { base, index, fixed, sum, align: align.into(), bytes: 4 * u32::from(dwords) })
}

fn fixed(f: &Func, v: V) -> u32 {
    piece(f, v).map_or(0, |own| own.sum.fixed)
}

fn even_bits(f: &Func, at: V) -> u32 {
    match f.op(at) {
        Op::Join64 => f.zeros(f.args(at)[0], DEEP).trailing_ones(),
        Op::Add64 => even_bits(f, f.args(at)[0]).min(f.zeros(f.args(at)[1], DEEP).trailing_ones()),
        _ => 0,
    }
}

struct Grid {
    unit: u32,
}

impl Grid {
    fn of(f: &Func, all: &[Piece]) -> Option<Self> {
        let first = all.first()?;
        let terms = first.sum.terms.iter().map(|&(v, by)| f.zeros(v, DEEP).trailing_ones() + by.trailing_zeros());
        let low = terms.fold(even_bits(f, first.base), u32::min).min(ROW.trailing_zeros());
        let mut unit = 1 << low;
        for piece in all {
            let align = piece.align.min(ROW);
            if align > unit {
                if !piece.sum.fixed.is_multiple_of(align) {
                    return None;
                }
                unit = align;
            }
        }
        (unit >= 8).then_some(Self { unit })
    }

    fn place(&self, piece: &Piece) -> Option<(u32, u32)> {
        let at = piece.sum.fixed;
        let within = at & (self.unit - 1);
        (within + piece.bytes <= self.unit).then_some((at / self.unit, within))
    }
}

fn span(low: u32, high: u32) -> (u32, u32) {
    if high - low == 4 {
        (low, 4)
    } else if low / 8 == (high - 1) / 8 {
        (low & !7, 8)
    } else {
        (0, ROW)
    }
}

fn bound(f: &Func, inside: V) -> Option<(Option<V>, V, u32)> {
    let of = f.args(inside);
    let (at, limit) = match f.op(inside) {
        Op::UCmp(Cmp::Lt) => (of[0], of[1]),
        Op::UCmp(Cmp::Gt) => (of[1], of[0]),
        Op::UCmp(Cmp::Ne) if f.is(of[1], 0) => (of[1], of[0]),
        _ => return None,
    };
    if let Some(k) = f.constant(at) {
        return Some((None, limit, k));
    }
    let of = f.args(limit);
    let last = match f.op(limit) {
        Op::ISub => f.constant(of[1]),
        Op::IAdd => f.constant(of[1]).map(u32::wrapping_neg),
        _ => None,
    };
    match last {
        Some(last) if f.op(of[0]) == Op::UMax && f.is(f.args(of[0])[1], last) => Some((Some(at), f.args(of[0])[0], last)),
        _ => Some((Some(at), limit, 0)),
    }
}

fn either(f: &mut Func, all: &[V]) -> V {
    let bounds: Option<Vec<(Option<V>, V, u32)>> = all.iter().map(|&inside| bound(f, inside)).collect();
    if let Some(bounds) = bounds
        && bounds.iter().all(|own| (own.0, own.1) == (bounds[0].0, bounds[0].1))
        && let Some((k, _)) = bounds.iter().enumerate().min_by_key(|(_, own)| own.2)
    {
        return all[k];
    }
    let mut any = all[0];
    for &inside in &all[1..] {
        any = f.or(any, inside);
    }
    any
}

fn whole_words(seen: &Seen, v: V) -> Option<Piece> {
    let f = seen.f;
    let own = piece(f, v)?;
    let split = seen.uses(v).values.iter().all(|&u| matches!(f.op(u), Op::Part(_)));
    split.then_some(own)
}

fn together(ways: &Ways, list: Vec<V>, loose: bool) -> Vec<Vec<V>> {
    let mut groups: Vec<Vec<V>> = Vec::new();
    for v in list {
        match groups.iter_mut().find(|group| ways.joins(group[0], v, loose)) {
            Some(group) => group.push(v),
            None => groups.push(vec![v]),
        }
    }
    groups
}

fn measure(pieces: &[Piece], places: &[(u32, u32)]) -> (u32, u32) {
    let low = places.iter().map(|place| place.1).min().unwrap_or(0);
    let high = places.iter().zip(pieces).map(|(place, own)| place.1 + own.bytes).max().unwrap_or(ROW);
    span(low, high)
}

fn ahead(pieces: &[Piece], places: &[(u32, u32)], start: u32) -> Option<(V, Option<V>, u32)> {
    let first = &pieces[0];
    if pieces.iter().any(|own| own.index != first.index) {
        return None;
    }
    let (near, place) = pieces.iter().zip(places).find(|(piece, place)| piece.fixed >= place.1 - start)?;
    Some((near.base, near.index, near.fixed - (place.1 - start)))
}

fn one_place(f: &Func, grid: &Grid, values: &[V]) -> bool {
    let pieces: Vec<Piece> = values.iter().filter_map(|&v| piece(f, v)).collect();
    let places: Vec<(u32, u32)> = pieces.iter().filter_map(|own| grid.place(own)).collect();
    if places.len() != values.len() {
        return false;
    }
    let told = |(&v, own): (&V, &Piece)| own.fixed == 0 || bound(f, f.args(v)[1]).is_some();
    let (start, _) = measure(&pieces, &places);
    ahead(&pieces, &places, start).is_some() || values.iter().zip(&pieces).all(told)
}

fn by_index(f: &Func, values: Vec<V>) -> Vec<Vec<V>> {
    let mut out: Vec<(Option<V>, Vec<V>)> = Vec::new();
    for v in values {
        let index = piece(f, v).and_then(|own| own.index);
        match out.iter_mut().find(|held| held.0 == index) {
            Some(held) => held.1.push(v),
            None => out.push((index, vec![v])),
        }
    }
    out.into_iter().map(|held| held.1).collect()
}

fn address(f: &mut Func, pieces: &[Piece], places: &[(u32, u32)], start: u32) -> V {
    if let Some((base, index, fixed)) = ahead(pieces, places, start) {
        let at = index.map_or(base, |index| f.pure(Op::Add64, Ty::U64, &[base, index]));
        if fixed == 0 {
            return at;
        }
        let fixed = f.word(fixed);
        return f.pure(Op::Add64, Ty::U64, &[at, fixed]);
    }
    let sum = Sum { terms: pieces[0].sum.terms.clone(), fixed: pieces[0].sum.fixed.wrapping_sub(places[0].1 - start) };
    let index = match pieces.iter().find(|own| own.fixed == 0 && own.sum.fixed == sum.fixed) {
        Some(Piece { index: Some(index), .. }) => *index,
        _ => sum.build(f),
    };
    f.pure(Op::Add64, Ty::U64, &[pieces[0].base, index])
}

impl Idiom for Rows {
    fn name(&self) -> &'static str {
        "neighbours read in one row"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let f = seen.f;
        let mut places: BTreeMap<(V, Vec<(V, u32)>), (Vec<V>, Vec<Piece>)> = BTreeMap::new();
        for (_, v) in seen.body() {
            let Some(own) = whole_words(seen, v) else { continue };
            let held = places.entry((own.base, own.sum.terms.clone())).or_default();
            held.0.push(v);
            held.1.push(own);
        }
        places.retain(|_, held| held.0.len() > 1);
        if places.is_empty() {
            return Vec::new();
        }
        let ways = Ways::of(seen);
        let mut out = Vec::new();
        for ((base, _), (values, pieces)) in places {
            let Some(grid) = Grid::of(f, &pieces) else { continue };
            let loose = read_only(f, seen.opts, base);
            let mut rows: BTreeMap<u32, Vec<V>> = BTreeMap::new();
            for (&v, own) in values.iter().zip(&pieces) {
                if let Some((row, _)) = grid.place(own) {
                    rows.entry(row).or_default().push(v);
                }
            }
            for list in rows.into_values() {
                let groups = together(&ways, list, loose).into_iter();
                let groups = groups.flat_map(|group| if one_place(f, &grid, &group) { vec![group] } else { by_index(f, group) });
                out.extend(groups.filter(|group| group.len() > 1 && one_place(f, &grid, group)).map(|values| Site {
                    words: vec![grid.unit, fixed(f, values[0])],
                    values,
                    ..Site::default()
                }));
            }
        }
        out
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let pieces: Option<Vec<Piece>> = site.values.iter().map(|&v| piece(f, v)).collect();
        let Some(pieces) = pieces else { return refuse("a row of memory read another way") };
        let first = &pieces[0];
        if pieces.iter().any(|own| own.base != first.base || own.sum.terms != first.sum.terms) {
            return refuse("a row of memory in two places");
        }
        let &[unit, fixed] = &site.words[..] else { return refuse("a row of memory with no measure") };
        let grid = Grid { unit };
        let places: Option<Vec<(u32, u32)>> = pieces.iter().map(|own| grid.place(own)).collect();
        let Some(places) = places.filter(|places| first.sum.fixed == fixed && places.iter().all(|place| place.0 == places[0].0)) else {
            return refuse("a row of memory with no known start");
        };
        let (start, bytes) = measure(&pieces, &places);
        let lead = site.values[0];
        let home = f.insts[lead.0 as usize].home;
        let Some(spot) = f.blocks[home as usize].body.iter().position(|&v| v == lead) else {
            return refuse("a row of memory no longer read");
        };
        let mut checks: Vec<V> = Vec::new();
        for &v in &site.values {
            let inside = f.args(v)[1];
            if !checks.contains(&inside) {
                checks.push(inside);
            }
        }
        let whole = either(f, &checks);
        let at = address(f, &pieces, &places, start);
        let dwords = (bytes / 4) as u8;
        let op = Op::Memory { dwords, align: bytes as u8, coherent: false, fixed: false };
        let row = f.raw(op, Ty::Words(dwords), Args::from_slice(&[at, whole]), home);
        f.only_where(row, f.insts[lead.0 as usize].guard);
        f.blocks[home as usize].body.insert(spot, row);
        let zero = f.word(0);
        let mut swaps = HashMap::default();
        for ((&v, own), place) in site.values.iter().zip(&pieces).zip(&places) {
            let inside = f.args(v)[1];
            for k in 0..own.bytes / 4 {
                let old = f.part(v, k as u8);
                let word = f.part(row, ((place.1 - start) / 4 + k) as u8);
                let word = if inside == whole { word } else { f.select(inside, word, zero) };
                swaps.insert(old, word);
            }
        }
        for &v in &site.values {
            let home = f.insts[v.0 as usize].home;
            f.blocks[home as usize].body.retain(|&x| x != v);
        }
        swap_values(f, &swaps);
        Ok(())
    }
}

fn straddles(f: &Func, own: &Piece) -> bool {
    let known = Grid::of(f, std::slice::from_ref(own)).is_some_and(|grid| grid.unit == ROW);
    known && own.bytes >= FEWEST_BYTES && own.sum.fixed % ROW + own.bytes > ROW
}

impl Idiom for Straddles {
    fn name(&self) -> &'static str {
        "words across two rows read as both rows"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        if seen.opts.stage != ShaderStage::Compute {
            return Vec::new();
        }
        let across = |v: V| whole_words(seen, v).is_some_and(|own| straddles(seen.f, &own));
        seen.body().filter(|&(_, v)| across(v)).map(|(_, v)| Site { values: vec![v], ..Site::default() }).collect()
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let v = site.values[0];
        let Some(own) = piece(f, v).filter(|own| straddles(f, own)) else { return refuse("words that fit one row") };
        let Inst { guard, home, ref args, .. } = f.insts[v.0 as usize];
        let inside = args[1];
        let Some(spot) = f.blocks[home as usize].body.iter().position(|&x| x == v) else {
            return refuse("words nobody reads");
        };
        let within = own.sum.fixed % ROW;
        let mut past = own.clone();
        past.fixed += ROW;
        past.sum.fixed = past.sum.fixed.wrapping_add(ROW);
        let op = Op::Memory { dwords: 4, align: ROW as u8, coherent: false, fixed: false };
        let mut rows = Vec::with_capacity(2);
        for piece in [&own, &past] {
            let at = address(f, std::slice::from_ref(piece), &[(0, within)], 0);
            let row = f.raw(op, Ty::Words(4), Args::from_slice(&[at, inside]), home);
            f.only_where(row, guard);
            rows.push(row);
        }
        f.blocks[home as usize].body.splice(spot..=spot, rows.iter().copied());
        let mut swaps = HashMap::default();
        for k in 0..own.bytes / 4 {
            let word = within / 4 + k;
            let old = f.part(v, k as u8);
            let new = f.part(rows[word as usize / 4], (word % 4) as u8);
            swaps.insert(old, new);
        }
        swap_values(f, &swaps);
        Ok(())
    }
}
