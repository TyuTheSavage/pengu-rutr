use std::collections::{BTreeMap, BTreeSet};
use crate::lane::maps::{HashMap, HashSet};

use super::super::flow::drop_pred;
use super::super::ir::*;
use super::super::{Refused, refuse};
use super::luz_tables::whole;
use super::{Idiom, Seen, Site};
use crate::spirv::ShaderOptions;

const FEWEST_FORKS: usize = 3;
const MOST_BLOCKS: usize = 512;
const MOST_KEYS: u32 = 128;
const DEEP: u32 = 48;

pub(super) struct Keys;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Cell {
    Word(u32),
    Hole,
    Own(V),
}

struct Region {
    join: At,
    inside: HashSet<At>,
    phis: Vec<V>,
}

struct Walk<'s, 'a> {
    seen: &'s Seen<'a>,
    region: &'s Region,
    from: At,
    key: V,
    bits: u32,
    free: Option<(V, bool)>,
    phis: HashMap<V, Cell>,
    memo: HashMap<V, Option<Cell>>,
    raw: bool,
    most: u32,
    stuck: Option<V>,
}

fn region(seen: &Seen, b: At) -> Option<Region> {
    let f = seen.f;
    let End::If(_, yes, no) = f.blocks[b as usize].end else { return None };
    let join = seen.after(b);
    if yes == no || join as usize >= f.blocks.len() {
        return None;
    }
    let mut inside = HashSet::default();
    let mut stack = vec![yes, no];
    while let Some(x) = stack.pop() {
        if x == join || !inside.insert(x) {
            continue;
        }
        let block = &f.blocks[x as usize];
        let quiet = !block.body.iter().any(|v| seen.live[v.0 as usize]) && matches!(block.end, End::Jump(_) | End::If(..));
        if x == b || !quiet || inside.len() > MOST_BLOCKS {
            return None;
        }
        for to in successors(block.end) {
            if seen.graph.dominates(to, x) {
                return None;
            }
            stack.push(to);
        }
    }
    let own = |&p: &At| p == b || inside.contains(&p) || !seen.graph.reached(p);
    if !inside.iter().all(|&x| f.blocks[x as usize].preds.iter().all(own)) {
        return None;
    }
    let phis = f.blocks[join as usize].phis.iter().copied().filter(|p| seen.live[p.0 as usize]).collect();
    Some(Region { join, inside, phis })
}

fn against(f: &Func, v: V) -> Option<(V, u32)> {
    let Op::UCmp(_) = f.op(v) else { return None };
    let of = f.args(v);
    match (f.constant(of[0]), f.constant(of[1])) {
        (None, Some(k)) => Some((of[0], k)),
        (Some(k), None) => Some((of[1], k)),
        _ => None,
    }
}

fn asked(seen: &Seen, b: At, region: &Region) -> Option<(V, u32)> {
    let f = seen.f;
    let mut votes: BTreeMap<V, (usize, u32)> = BTreeMap::new();
    let mut forks = 0;
    let blocks: BTreeSet<At> = region.inside.iter().copied().chain([b]).collect();
    for x in blocks {
        let End::If(c, ..) = f.blocks[x as usize].end else { continue };
        forks += 1;
        let mut stack = vec![c];
        let mut known = HashSet::default();
        let mut told = BTreeMap::new();
        while let Some(v) = stack.pop() {
            if !known.insert(v) {
                continue;
            }
            match f.op(v) {
                Op::BAnd | Op::BOr | Op::BNot | Op::BXor => stack.extend(f.args(v).iter().copied()),
                _ => {
                    if let Some((key, k)) = against(f, v) {
                        let most: &mut u32 = told.entry(key).or_default();
                        *most = k.max(*most);
                    }
                }
            }
        }
        for (key, k) in told {
            let vote = votes.entry(key).or_default();
            *vote = (vote.0 + 1, vote.1.max(k));
        }
    }
    let (key, (count, last)) = votes.into_iter().max_by_key(|&(key, (count, _))| (count, std::cmp::Reverse(key)))?;
    let ready = seen.graph.dominates(seen.early(key), b) && f.ty(key) == Ty::U32;
    (forks >= FEWEST_FORKS && count >= FEWEST_FORKS && ready).then_some((key, last))
}

impl Walk<'_, '_> {
    fn value(&mut self, v: V, depth: u32) -> Option<Cell> {
        let f = self.seen.f;
        if v == self.key {
            self.raw = true;
            return Some(Cell::Word(self.bits));
        }
        if let Some((free, on)) = self.free
            && free == v
        {
            return Some(Cell::Word(u32::from(on)));
        }
        if let Some(bits) = f.constant(v) {
            return Some(Cell::Word(bits));
        }
        if f.undefined(v) {
            return Some(Cell::Hole);
        }
        let inst = &f.insts[v.0 as usize];
        if inst.home != NOWHERE {
            if inst.op == Op::Phi && self.region.inside.contains(&inst.home) {
                return self.phis.get(&v).copied();
            }
            return self.seen.graph.dominates(inst.home, self.from).then_some(Cell::Own(v));
        }
        if inst.args.is_empty() {
            return Some(Cell::Own(v));
        }
        if depth == 0 {
            return None;
        }
        if let Some(&known) = self.memo.get(&v) {
            return known;
        }
        let made = self.computed(v, depth - 1);
        self.memo.insert(v, made);
        made
    }

    fn computed(&mut self, v: V, depth: u32) -> Option<Cell> {
        let f = self.seen.f;
        let op = f.op(v);
        let of = Args::from_slice(f.args(v));
        if let Op::UCmp(how) = op
            && let Some((key, k)) = against(f, v)
            && key == self.key
        {
            self.most = self.most.max(k);
            let on = if of[0] == key { how.holds(self.bits, k) } else { how.holds(k, self.bits) };
            return Some(Cell::Word(u32::from(on)));
        }
        if op == Op::Select {
            match self.value(of[0], depth)? {
                Cell::Word(0) | Cell::Hole => return self.value(of[2], depth),
                Cell::Word(_) => return self.value(of[1], depth),
                Cell::Own(_) => {}
            }
        }
        let cells = of.iter().map(|&a| self.value(a, depth)).collect::<Option<Vec<Cell>>>()?;
        match (op, &cells[..]) {
            (Op::BAnd, all) if all.contains(&Cell::Word(0)) => return Some(Cell::Word(0)),
            (Op::BAnd, &[Cell::Word(_), x] | &[x, Cell::Word(_)]) => return Some(x),
            (Op::BOr, &[Cell::Word(0), x] | &[x, Cell::Word(0)]) => return Some(x),
            (Op::BOr, &[Cell::Word(_), _] | &[_, Cell::Word(_)]) => return Some(Cell::Word(1)),
            (Op::Select, &[_, a, b]) if a == b => return Some(a),
            _ => {}
        }
        let words: Option<Vec<u32>> = cells
            .iter()
            .map(|&cell| match cell {
                Cell::Word(bits) => Some(bits),
                Cell::Hole => Some(0),
                Cell::Own(_) => None,
            })
            .collect();
        if let Some(words) = words {
            return whole(op, &words).map(Cell::Word);
        }
        let same = |(&a, &cell): (&V, &Cell)| match cell {
            Cell::Own(held) => held == a,
            Cell::Word(bits) => f.constant(a) == Some(bits),
            Cell::Hole => false,
        };
        of.iter().zip(&cells).all(same).then_some(Cell::Own(v))
    }

    fn run(&mut self) -> Option<Vec<Cell>> {
        let f = self.seen.f;
        let mut at = self.from;
        for _ in 0..=self.region.inside.len() {
            let to = match f.blocks[at as usize].end {
                End::Jump(to) => to,
                End::If(c, yes, no) => match self.value(c, DEEP)? {
                    Cell::Word(0) | Cell::Hole => no,
                    Cell::Word(_) => yes,
                    Cell::Own(free) => {
                        self.stuck = Some(free);
                        return None;
                    }
                },
                _ => return None,
            };
            let k = f.blocks[to as usize].preds.iter().position(|&p| p == at)?;
            let phis: Vec<V> = f.blocks[to as usize].phis.iter().copied().filter(|p| self.seen.live[p.0 as usize]).collect();
            let cells = phis.iter().map(|&p| self.value(f.args(p)[k], DEEP)).collect::<Option<Vec<Cell>>>()?;
            if to == self.region.join {
                return Some(cells);
            }
            self.phis.extend(phis.into_iter().zip(cells));
            at = to;
        }
        None
    }
}

struct Rows {
    cells: Vec<Vec<Cell>>,
    loose: bool,
}

fn rows(seen: &Seen, region: &Region, b: At, (key, last): (V, u32), free: Option<(V, bool)>) -> Result<Rows, Option<V>> {
    let bound = seen.f.most(key, 8);
    let loose = bound >= MOST_KEYS;
    let mut last = last;
    let mut cells = Vec::new();
    for bits in 0..MOST_KEYS {
        let mut walk = Walk {
            seen,
            region,
            from: b,
            key,
            bits,
            free,
            phis: HashMap::default(),
            memo: HashMap::default(),
            raw: false,
            most: 0,
            stuck: None,
        };
        let Some(row) = walk.run() else { return Err(walk.stuck) };
        if loose && walk.raw {
            return Err(None);
        }
        last = last.max(walk.most);
        cells.push(row);
        let past = if loose { bits > last } else { bits == bound };
        if past {
            return Ok(Rows { cells, loose });
        }
    }
    Err(None)
}

fn tell(words: &mut Vec<u32>, cell: Cell) {
    words.extend(match cell {
        Cell::Word(bits) => [0, bits],
        Cell::Hole => [1, 0],
        Cell::Own(v) => [2, v.0],
    });
}

fn told(pair: &[u32]) -> Cell {
    match pair {
        &[0, bits] => Cell::Word(bits),
        &[2, v] => Cell::Own(V(v)),
        _ => Cell::Hole,
    }
}

fn constant(f: &mut Func, ty: Ty, bits: u32) -> Result<V, Refused> {
    Ok(match ty {
        Ty::Bool => f.yes(bits != 0),
        Ty::U32 => f.word(bits),
        Ty::F32 => f.float_bits(bits),
        Ty::Half => f.half(f32::from_bits(bits)),
        _ => return refuse("a wide value picked by a key"),
    })
}

fn flag(f: &mut Func, at: V, on: &[Option<bool>]) -> V {
    let known: BTreeSet<bool> = on.iter().copied().flatten().collect();
    if known.len() < 2 {
        return f.yes(known.contains(&true));
    }
    let mut words = vec![0u32; on.len().div_ceil(32)];
    for (k, _) in on.iter().enumerate().filter(|(_, on)| **on == Some(true)) {
        words[k / 32] |= 1 << (k % 32);
    }
    let (five, low, one, zero) = (f.word(5), f.word(31), f.word(1), f.word(0));
    let word = if let [only] = words[..] {
        f.word(only)
    } else {
        let row = f.u(Op::Shr, &[at, five]);
        listed(f, row, &words)
    };
    let bit = if words.len() == 1 { at } else { f.u(Op::And, &[at, low]) };
    let word = f.u(Op::Shr, &[word, bit]);
    let word = f.u(Op::And, &[word, one]);
    f.b(Op::UCmp(Cmp::Ne), &[word, zero])
}

fn listed(f: &mut Func, at: V, words: &[u32]) -> V {
    let mut args = Args::from_slice(&[at]);
    for &word in words {
        args.push(f.word(word));
    }
    f.u(Op::OneOf, &args)
}

fn packed(f: &mut Func, at: V, words: &[u32]) -> Option<V> {
    let most = words.iter().copied().max()?;
    let width = (32 - most.leading_zeros()).max(1).next_power_of_two();
    if width as usize * words.len() > 32 {
        return None;
    }
    let all = words.iter().enumerate().fold(0, |all, (k, &word)| all | word << (k as u32 * width));
    let (all, scale, width) = (f.word(all), f.word(width.trailing_zeros()), f.word(width));
    let at = f.u(Op::Shl, &[at, scale]);
    Some(f.u(Op::UBits, &[all, at, width]))
}

fn table(f: &mut Func, ty: Ty, at: V, cells: &[Option<u32>]) -> Result<V, Refused> {
    let mut known: Vec<u32> = cells.iter().copied().flatten().collect();
    known.sort_unstable();
    known.dedup();
    match known[..] {
        [] => Ok(f.undef(ty)),
        [only] => constant(f, ty, only),
        _ if ty == Ty::Bool => {
            let on: Vec<Option<bool>> = cells.iter().map(|cell| cell.map(|bits| bits != 0)).collect();
            Ok(flag(f, at, &on))
        }
        [a, b] => {
            let on: Vec<Option<bool>> = cells.iter().map(|cell| cell.map(|bits| bits == a)).collect();
            let on = flag(f, at, &on);
            let (a, b) = (constant(f, ty, a)?, constant(f, ty, b)?);
            Ok(f.select(on, a, b))
        }
        [first, ..] if matches!(ty, Ty::U32 | Ty::F32) => {
            let words: Vec<u32> = cells.iter().map(|cell| cell.unwrap_or(first)).collect();
            let word = match packed(f, at, &words) {
                Some(word) => word,
                None => listed(f, at, &words),
            };
            Ok(f.cast(word, ty))
        }
        _ => refuse("a value of another kind picked by a key"),
    }
}

fn picked(f: &mut Func, ty: Ty, at: V, cells: &[Cell]) -> Result<V, Refused> {
    let mut own = None;
    for &cell in cells {
        if let Cell::Own(v) = cell
            && own.replace(v).is_some_and(|held| held != v)
        {
            return refuse("a key that picks among values of the lane");
        }
    }
    let words: Vec<Option<u32>> = cells.iter().map(|&cell| if let Cell::Word(bits) = cell { Some(bits) } else { None }).collect();
    let Some(own) = own else { return table(f, ty, at, &words) };
    if f.ty(own) != ty {
        return refuse("a key that picks a value of another kind");
    }
    let on: Vec<Option<bool>> = cells
        .iter()
        .map(|cell| match cell {
            Cell::Word(_) => Some(true),
            Cell::Own(_) => Some(false),
            Cell::Hole => None,
        })
        .collect();
    let on = flag(f, at, &on);
    let word = table(f, ty, at, &words)?;
    Ok(f.select(on, word, own))
}

impl Idiom for Keys {
    fn name(&self) -> &'static str {
        "a chain of questions about one number, looked up instead"
    }

    fn find(&self, seen: &Seen) -> Vec<Site> {
        let mut taken: HashSet<At> = HashSet::default();
        let mut out = Vec::new();
        for &b in &seen.graph.order {
            if taken.contains(&b) {
                continue;
            }
            let Some(region) = region(seen, b) else { continue };
            let Some((key, last)) = asked(seen, b, &region) else { continue };
            let (free, ways) = match rows(seen, &region, b, (key, last), None) {
                Ok(only) => (None, vec![only]),
                Err(Some(free)) => {
                    let both = [true, false].map(|on| rows(seen, &region, b, (key, last), Some((free, on))));
                    let [Ok(yes), Ok(no)] = both else { continue };
                    (Some(free), vec![yes, no])
                }
                Err(None) => continue,
            };
            let mut site = Site { entry: b, exit: region.join, values: vec![key], words: vec![u32::from(free.is_some())] };
            site.values.extend(free);
            site.values.extend(&region.phis);
            for way in &ways {
                site.words.extend([way.cells.len() as u32, u32::from(way.loose)]);
                for k in 0..region.phis.len() {
                    for row in &way.cells {
                        tell(&mut site.words, row[k]);
                    }
                }
            }
            taken.extend(&region.inside);
            out.push(site);
        }
        out
    }

    fn rewrite(&self, f: &mut Func, site: &Site, _: &ShaderOptions) -> Result<(), Refused> {
        let (b, join) = (site.entry, site.exit);
        let [has_free, words @ ..] = &site.words[..] else { return refuse("a key with nothing to pick") };
        let [key, rest @ ..] = &site.values[..] else { return refuse("a key with nothing to pick") };
        let (free, phis) = if *has_free != 0 { (rest.first().copied(), &rest[1..]) } else { (None, rest) };
        let mut words = words;
        let mut ways: Vec<Vec<V>> = Vec::new();
        while let [count, loose, more @ ..] = words {
            let each = 2 * *count as usize;
            let at = if *loose != 0 {
                let last = f.word(count - 1);
                f.u(Op::UMin, &[*key, last])
            } else {
                *key
            };
            let mut made = Vec::new();
            for (k, &phi) in phis.iter().enumerate() {
                let cells: Vec<Cell> = more[k * each..(k + 1) * each].chunks(2).map(told).collect();
                let ty = f.ty(phi);
                made.push(picked(f, ty, at, &cells)?);
            }
            ways.push(made);
            words = &more[phis.len() * each..];
        }
        let values: Vec<V> = match (free, &ways[..]) {
            (None, [only]) => only.clone(),
            (Some(free), [yes, no]) => yes.iter().zip(no).map(|(&yes, &no)| f.select(free, yes, no)).collect(),
            _ => return refuse("a key with nothing to pick"),
        };
        let mut inside = HashSet::default();
        let mut stack = successors(f.blocks[b as usize].end).to_vec();
        while let Some(x) = stack.pop() {
            if x != join && inside.insert(x) {
                stack.extend(successors(f.blocks[x as usize].end));
            }
        }
        let gone: Vec<At> = f.blocks[join as usize].preds.iter().copied().filter(|p| *p == b || inside.contains(p)).collect();
        for from in gone {
            drop_pred(f, join, from);
        }
        for &x in &inside {
            f.blocks[x as usize].end = End::Open;
            f.blocks[x as usize].preds.clear();
        }
        f.blocks[b as usize].end = End::Open;
        f.end(b, End::Jump(join));
        for phi in f.blocks[join as usize].phis.clone() {
            let value = match phis.iter().position(|&p| p == phi) {
                Some(k) => values[k],
                None => {
                    let ty = f.ty(phi);
                    f.undef(ty)
                }
            };
            f.insts[phi.0 as usize].args.push(value);
        }
        Ok(())
    }
}
