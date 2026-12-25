use super::scalars::{AND, AND64, OR, XOR, XOR64, is_move, is_select};
use super::*;

const V_MOV: u16 = 1;
const V_CNDMASK: u16 = 1;
const OR64: u16 = 17;
const ANDN: u16 = 20;
const ANDN64: u16 = 21;

pub(crate) const FROM_MEMORY: u8 = 1;
pub(crate) const FROM_ELSEWHERE: u8 = 2;
const ANY: u8 = FROM_MEMORY | FROM_ELSEWHERE;

const MOST_LEVELS: usize = 12;

/// A saved mask: its lanes are all among those of `level`, and are exactly those if `exact`.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Mask {
    level: usize,
    exact: bool,
}

/// Where the values of the vector registers come from, lane by lane.
///
/// A register is written only in the lanes that run, so a write inside a branch leaves the other lanes as they were. The lanes are held as
/// nested sets, each the lanes that ran when a mask was saved, the first being every lane of the wave.
#[derive(Clone, PartialEq, Debug)]
pub(crate) struct Origins {
    /// What the lanes that run hold.
    running: Vec<u8>,
    /// What the lanes of each set hold that are in none of the sets inside it and do not run.
    resting: Vec<Vec<u8>>,
    /// The lanes that run are exactly those of the innermost set.
    full: bool,
    masks: BTreeMap<u16, Mask>,
    lanes: u8,
}

fn mix(into: &mut [u8], from: &[u8]) {
    for (a, b) in into.iter_mut().zip(from) {
        *a |= b;
    }
}

enum Change {
    Narrow,
    Flip(usize),
    To(Mask),
}

impl Origins {
    pub(crate) fn start(wave64: bool) -> Self {
        Self {
            running: vec![FROM_ELSEWHERE; 512],
            resting: vec![vec![FROM_ELSEWHERE; 512]],
            full: false,
            masks: BTreeMap::new(),
            lanes: if wave64 { 2 } else { 1 },
        }
    }

    pub(crate) fn of(&self, r: u16) -> u8 {
        self.running[usize::from(r)]
    }

    fn inside(&self) -> Mask {
        Mask { level: self.resting.len() - 1, exact: self.full }
    }

    fn mask(&self, a: &Arg) -> Option<Mask> {
        match *a {
            Arg::Reg(EXEC, n) if n == self.lanes => Some(self.inside()),
            Arg::Reg(r, n) if n == self.lanes => self.masks.get(&r).copied(),
            // No lane at all is among any lanes.
            Arg::Value(0, _) => Some(Mask { level: usize::MAX, exact: false }),
            _ => None,
        }
    }

    fn save(&mut self) -> Mask {
        if !self.full && self.resting.len() < MOST_LEVELS {
            self.resting.push(vec![0; self.running.len()]);
            self.full = true;
        }
        self.inside()
    }

    fn fold(&mut self, level: usize) -> Vec<u8> {
        let mut all = self.running.clone();
        for set in &self.resting[level..] {
            mix(&mut all, set);
        }
        self.resting.truncate(level + 1);
        for mask in self.masks.values_mut().filter(|m| m.level > level) {
            *mask = Mask { level, exact: false };
        }
        all
    }

    fn change(&mut self, change: Change) {
        match change {
            Change::Narrow => {
                let last = self.resting.len() - 1;
                mix(&mut self.resting[last], &self.running);
                self.full = false;
            }
            Change::Flip(level) => {
                let ran = self.running.clone();
                let mut others = vec![0; ran.len()];
                for set in &self.resting[level..] {
                    mix(&mut others, set);
                }
                self.fold(level);
                self.resting[level] = ran;
                self.running = others;
                self.full = false;
            }
            Change::To(Mask { level, exact }) => {
                let level = level.min(self.resting.len() - 1);
                let all = self.fold(level);
                self.resting[level] = if exact { vec![0; all.len()] } else { all.clone() };
                self.running = all;
                self.full = exact;
            }
        }
    }

    /// The lanes a scalar instruction's result has, where they are known to be among a set.
    fn result(&self, x: &Inst) -> Option<Mask> {
        if is_move(x) {
            return self.mask(&x.args[0]);
        }
        let inexact = |level| Some(Mask { level, exact: false });
        let two = || (self.mask(&x.args[0]), self.mask(&x.args[1]));
        let either = |a: Mask, b: Mask| {
            let level = a.level.min(b.level);
            let exact = a.level == level && a.exact || b.level == level && b.exact;
            Mask { level, exact }
        };
        if is_select(x) {
            let (a, b) = two();
            return inexact(a?.level.min(b?.level));
        }
        if x.format != Format::Sop2 {
            return None;
        }
        let Code::Console(code) = x.code else { return None };
        match code {
            AND | AND64 => {
                let (a, b) = two();
                match (a, b) {
                    (Some(a), Some(b)) => inexact(a.level.max(b.level)),
                    (a, b) => inexact(a.or(b)?.level),
                }
            }
            ANDN | ANDN64 => inexact(two().0?.level),
            OR | OR64 => {
                let (a, b) = two();
                Some(either(a?, b?))
            }
            XOR | XOR64 => {
                let (a, b) = two();
                inexact(either(a?, b?).level)
            }
            _ => None,
        }
    }

    fn running_change(&self, x: &Inst) -> Change {
        let every = Change::To(Mask { level: 0, exact: false });
        let exec = Arg::Reg(EXEC, self.lanes);
        if !x.defs.contains(&exec) {
            return every;
        }
        if x.format == Format::Vopc {
            return Change::Narrow;
        }
        let Code::Console(code) = x.code else {
            return if is_move(x) { self.result(x).map_or(every, Change::To) } else { every };
        };
        let saves = x.format == Format::Sop1 && x.args.len() == 2 && x.args[1] == exec;
        let (a, b) = match x.format {
            Format::Sop2 => (&x.args[0], &x.args[1]),
            Format::Sop1 if saves => (&x.args[0], &exec),
            _ => return every,
        };
        let code = match (x.format, code) {
            (Format::Sop2, code) => code,
            (_, 0x24 | 0x3c) => AND64,
            (_, 0x25 | 0x3d) => OR64,
            (_, 0x26 | 0x3e) => XOR64,
            (_, 0x27 | 0x3f) => ANDN64,
            _ => return every,
        };
        let among = |a: &Arg, b: &Arg| {
            let (a, b) = (self.mask(a)?, self.mask(b)?);
            Some(Mask { level: a.level.min(b.level), exact: false })
        };
        match code {
            AND | AND64 if *a == exec || *b == exec => Change::Narrow,
            ANDN | ANDN64 if *a == exec => Change::Narrow,
            ANDN | ANDN64 | XOR | XOR64 if (*a == exec) != (*b == exec) => {
                let saved = if *a == exec { b } else { a };
                match self.mask(saved) {
                    Some(Mask { level, exact: true }) => Change::Flip(level),
                    Some(own) if matches!(code, ANDN | ANDN64) => Change::To(Mask { exact: false, ..own }),
                    _ => among(a, b).map_or(every, Change::To),
                }
            }
            _ if saves => match code {
                OR64 => {
                    let level = |m: Option<Mask>| m.map(|m| (m.level, m.exact));
                    match (level(self.mask(a)), self.inside().level) {
                        (Some((level, exact)), own) if level <= own => Change::To(Mask { level, exact }),
                        _ => every,
                    }
                }
                _ => every,
            },
            _ => self.result(x).map_or(every, Change::To),
        }
    }

    /// Where the value `x` leaves in a vector register comes from. `scalar` says it of a scalar register.
    fn source(&self, x: &Inst, scalar: &impl Fn(u16) -> u8) -> u8 {
        let copied = if x.extra.0 != [0; 3] {
            0
        } else if x.named("v_mov_b32") || x.is(Format::Vop1, V_MOV) {
            1
        } else if x.is(Format::Vop2, V_CNDMASK) {
            2
        } else {
            0
        };
        let from = |a: &Arg| match *a {
            Arg::Reg(r, _) if r >= V0 => self.of(r - V0),
            Arg::Reg(r, _) => scalar(r),
            _ => ANY,
        };
        if copied == 0 { ANY } else { x.args[..copied].iter().fold(0, |all, a| all | from(a)) }
    }

    /// Forgets the masks that nothing reads any more.
    pub(crate) fn keep(&mut self, live: &live::Set) {
        self.masks.retain(|&r, _| live.has(r));
    }

    /// The path taken when no lane runs.
    pub(crate) fn stop(&mut self) {
        self.running.fill(0);
    }

    pub(crate) fn step(&mut self, x: &Inst, scalar: impl Fn(u16) -> u8) {
        let from = self.source(x, &scalar);
        let exec = Arg::Reg(EXEC, self.lanes);
        let runs = x.defs.iter().any(|d| d.sgprs().any(|r| (EXEC..EXEC + 2).contains(&r)));
        let keeps = x.args.contains(&exec) && (is_move(x) || x.format == Format::Sop1 && x.args.len() == 2);
        // The lanes that run before a mask of them is saved are a set of their own from there on.
        let saved = if keeps && !x.defs.is_empty() && x.defs[0] != exec { Some(self.save()) } else { None };
        let result = saved.or_else(|| match x.format {
            Format::Vopc => Some(Mask { exact: false, ..self.inside() }),
            _ if x.format.scalar() => self.result(x),
            _ => None,
        });
        let change = runs.then(|| self.running_change(x));
        for r in x.defs.iter().flat_map(Arg::sgprs) {
            self.masks.remove(&r);
            if self.lanes == 2 && r > 0 {
                self.masks.remove(&(r - 1));
            }
        }
        if let Some(&Arg::Reg(r, n)) = x.defs.first()
            && r < EXEC
            && n == self.lanes
            && let Some(result) = result
        {
            let level = result.level.min(self.resting.len() - 1);
            self.masks.insert(r, Mask { level, exact: result.exact });
        }
        if let Some(change) = change {
            self.change(change);
        }
        for r in x.defs.iter().flat_map(Arg::vgprs) {
            self.running[usize::from(r)] = from;
        }
    }

    /// The sets both sides have, by their places: those that the same registers hold exactly, as many as keep one order.
    fn shared(&self, other: &Self) -> Vec<(usize, usize)> {
        let both = self.masks.iter().filter(|(_, m)| m.exact && m.level > 0);
        let mut pairs: Vec<_> = both
            .filter_map(|(r, m)| other.masks.get(r).filter(|o| o.exact && o.level > 0).map(|o| (m.level, o.level)))
            .collect();
        pairs.sort_unstable();
        pairs.dedup();
        let mut longest: Vec<Vec<(usize, usize)>> = vec![];
        for &(own, theirs) in &pairs {
            let inside = longest.iter().filter(|list| list.last().is_some_and(|last| last.0 < own && last.1 < theirs));
            let mut list = inside.rev().max_by_key(|list| list.len()).cloned().unwrap_or_default();
            list.push((own, theirs));
            longest.push(list);
        }
        let mut same = vec![(0, 0)];
        same.extend(longest.into_iter().rev().max_by_key(Vec::len).unwrap_or_default());
        same
    }

    pub(crate) fn join(&mut self, other: &Self) {
        let same = self.shared(other);
        let place = |level: usize, side: fn(&(usize, usize)) -> usize| same.iter().rposition(|pair| side(pair) <= level).unwrap_or(0);
        let moved = |m: Mask, side: fn(&(usize, usize)) -> usize| {
            let to = place(m.level, side);
            Mask { level: to, exact: m.exact && side(&same[to]) == m.level }
        };
        let mut resting = vec![vec![0; self.running.len()]; same.len()];
        for (level, set) in self.resting.iter().enumerate() {
            mix(&mut resting[place(level, |p| p.0)], set);
        }
        for (level, set) in other.resting.iter().enumerate() {
            mix(&mut resting[place(level, |p| p.1)], set);
        }
        let full = moved(self.inside(), |p| p.0).exact && moved(other.inside(), |p| p.1).exact;
        mix(&mut self.running, &other.running);
        let masks = self.masks.iter().filter_map(|(&r, &m)| {
            let (a, b) = (moved(m, |p| p.0), moved(*other.masks.get(&r)?, |p| p.1));
            Some((r, Mask { level: a.level.min(b.level), exact: a.exact && b.exact && a.level == b.level }))
        });
        self.masks = masks.collect();
        self.resting = resting;
        self.full = full;
    }
}
