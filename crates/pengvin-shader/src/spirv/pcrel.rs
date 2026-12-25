use crate::spirv::cfg::Cond;
use bumpalo::Bump;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::gfx10::{Dpp, Encoding, Fields, Instruction, NULL, Operand, Valu};

use super::SpirvError;
use crate::gfx10::effects::{self, Sgprs};
use super::cfg::{BasicBlock, Cfg, Terminator};
use super::lower::inline_const;

mod prefix;

const MERGED: u32 = u32::MAX;

const SPLIT: u32 = u32::MAX;

const NO_LANE: u32 = u32::MAX - 1;

const IMPLICIT: u32 = u32::MAX - 1;

const SHARED: u32 = u32::MAX - 2;

fn opaque(v: Val) -> Val {
    if v.tracked() { Val::Tainted(SHARED) } else { Val::Data }
}

const PER_LANE: u32 = 0x8000_0000;

const LANE_PAIRS: u32 = 0x4000_0000;

/// On a high word's pair: the address is the root plus a 64-bit value that nothing bounds, its carry
/// taken. Where in the root it points is not known, but it is the same place wherever the root is.
const ADRIFT: u32 = 0x2000_0000;

fn adrift(pair: Option<u32>) -> bool {
    pair.is_some_and(|p| p < NO_LANE && p & ADRIFT != 0)
}

/// The pair without `ADRIFT`.
fn anchored(pair: Option<u32>) -> Option<u32> {
    pair.map(|p| if p < NO_LANE { p & !ADRIFT } else { p })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Floor {
    aligned: bool,
    lowest: u32,
    highest: Option<u32>,
    pair: u32,
}

impl Floor {
    fn exact(at: u32, pair: u32) -> Self {
        Self { aligned: at & 3 == 0, lowest: at, highest: Some(at), pair }
    }
}

fn paired(lo: Option<Floor>, hi: Option<u32>) -> Option<Floor> {
    lo.filter(|f| hi == Some(f.pair) && f.pair < NO_LANE)
}

fn most(v: Val) -> Option<u32> {
    match v {
        Val::Const(c) | Val::Upto(c) | Val::Shifted(_, _, c) | Val::Positive(c) | Val::DwordOffset(c) => Some(c),
        _ => None,
    }
}

fn reach(terms: &[Option<u64>], offset: i64) -> Option<u64> {
    let sum = terms.iter().try_fold(0u64, |a, &t| t.map(|t| a + t))?;
    Some((sum as i64 + offset).max(0) as u64)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Link {
    before: u32,
    after: u32,
    exact: bool,
    sub: bool,
}

fn same<T: PartialEq>(a: Option<T>, b: Option<T>) -> Option<T> {
    if a == b { a } else { None }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Val<'a> {
    Undef,
    Const(u32),
    Data,
    Lo(u8, Option<u32>, Option<Floor>),
    Hi(u8, Option<u32>, Option<u32>),
    Carry(u8, Option<bool>, Option<Link>, u8),
    Mask(&'a [u32], bool, u8, bool),
    Packed(u8, bool),
    Tainted(u32),
    HighOnly(u32), // a low-half write left address bits only in the upper half
    Upto(u32),
    Positive(u32), // 1..=maximum
    DwordOffset(u32), // byte offset divisible by four, up to this maximum
    Shifted(u8, u8, u32), // source VGPR, logical right shift, maximum
    Real(u32),
    Range(u32, u32),
    Scaled(u8, u32),
    Test(Conditions<'a>, u8),
}

const EITHER_WORD: u8 = 2;

/// EXEC's level at the program's start, where not every lane may be on.
const LAUNCHED: u32 = 1;

/// The level of every lane of the quads that have a lane of `LAUNCHED`.
const QUADS: u32 = 0x4000_0000;

/// The lanes on at the program's start.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Start {
    Every,
    /// One at least. A pixel wave is launched for its covered pixels.
    Some,
    Any,
}

impl From<bool> for Start {
    fn from(every: bool) -> Self {
        if every { Start::Every } else { Start::Any }
    }
}

fn range(lo: f32, hi: f32) -> Val<'static> {
    let zero = |x: f32| if x == 0.0 { 0.0f32 } else { x };
    Val::Range(zero(lo).to_bits(), zero(hi).to_bits())
}

fn floats(lo: u32, hi: u32) -> (f32, f32) {
    (f32::from_bits(lo), f32::from_bits(hi))
}

fn finite_span(v: Val<'_>) -> Option<(f32, f32)> {
    let (a, b) = match v {
        Val::Range(a, b) => floats(a, b),
        Val::Const(c) => floats(c, c),
        _ => return None,
    };
    (a.is_finite() && b.is_finite()).then_some((a, b))
}

// For 1 + a*b, a product in [-1, 0] keeps the sum in [0, 1] even if
// rounded separately or flushed. Both endpoints are exactly representable.
fn unit_complement(a: Val<'_>, b: Val<'_>, neg: u8) -> bool {
    let (Some((a0, a1)), Some((b0, b1))) = (finite_span(a), finite_span(b)) else {
        return false;
    };
    if neg & 4 != 0 || a0 < -1.0 || a1 > 1.0 || b0 < -1.0 || b1 > 1.0 {
        return false;
    }
    if matches!(neg, 1 | 2) {
        a0 >= 0.0 && b0 >= 0.0 || a1 <= 0.0 && b1 <= 0.0
    } else {
        a0 >= 0.0 && b1 <= 0.0 || a1 <= 0.0 && b0 >= 0.0
    }
}

fn down(x: f64) -> f32 {
    let y = x as f32;
    if f64::from(y) > x { y.next_down() } else { y }
}

fn up(x: f64) -> f32 {
    let y = x as f32;
    if f64::from(y) < x { y.next_up() } else { y }
}

/// `x` moved outward (`dir` = -1 or 1) past what an f32 operation on operands of `size` can
/// round, and past denormals flushed to zero.
fn slack(x: f64, size: f64, dir: f64) -> f64 {
    let most = size * f64::from(f32::EPSILON) * 8.0 + 4.0 * f64::from(f32::MIN_POSITIVE);
    if x.is_finite() { x + dir * most } else { x }
}

fn loose(x: f64, dir: f64) -> f64 {
    slack(x, x.abs(), dir)
}

fn inline_word64(c: u8, k: u8) -> Option<u32> {
    let x = crate::gfx10::inline(c, 64)?;
    Some((x >> (32 * u32::from(k & 1))) as u32)
}

fn width(c: u32) -> u8 {
    (32 - c.leading_zeros()) as u8
}

impl Val<'_> {
    fn join(self, o: Self) -> Self {
        match (self, o) {
            (Self::Undef, x) | (x, Self::Undef) => x,
            (a, b) if a == b => a,
            (Self::Shifted(_, _, n) | Self::Positive(n) | Self::DwordOffset(n), x)
            | (x, Self::Shifted(_, _, n) | Self::Positive(n) | Self::DwordOffset(n)) => Self::Upto(n).join(x),
            (Self::Upto(a) | Self::Const(a), Self::Upto(b) | Self::Const(b)) => Self::upto(u64::from(a.max(b))),
            (Self::Upto(_), x) | (x, Self::Upto(_)) => Self::Data.join(x),
            (Self::Real(_), x) | (x, Self::Real(_)) => Self::Data.join(x),
            (Self::Range(a, b), Self::Range(c, d)) => {
                let ((a, b), (c, d)) = (floats(a, b), floats(c, d));
                range(a.min(c), b.max(d))
            }
            (Self::Range(a, b), Self::Const(c)) | (Self::Const(c), Self::Range(a, b)) if f32::from_bits(c).is_finite() => {
                let (a, b) = floats(a, b);
                let c = f32::from_bits(c);
                range(a.min(c), b.max(c))
            }
            (Self::Range(..) | Self::Scaled(..) | Self::Test(..), x)
            | (x, Self::Range(..) | Self::Scaled(..) | Self::Test(..)) => Self::Data.join(x),
            (Self::Const(_) | Self::Data, Self::Const(_) | Self::Data) => Self::Data,
            (Self::Lo(a, x, f), Self::Lo(b, y, g)) if a == b => {
                let floor = f.zip(g).map(|(f, g)| Floor {
                    aligned: f.aligned && g.aligned,
                    lowest: f.lowest.min(g.lowest),
                    highest: f.highest.zip(g.highest).map(|(a, b)| a.max(b)),
                    pair: if f.pair == g.pair { f.pair } else { SPLIT },
                });
                Self::Lo(a, same(x, y), floor)
            }
            (Self::Hi(a, x, f), Self::Hi(b, y, g)) if a == b => {
                let pair = if f.is_some() && f != g && anchored(f) == anchored(g) {
                    anchored(f).map(|p| p | ADRIFT)
                } else if f.is_some() && g.is_some() && f != g {
                    Some(SPLIT)
                } else {
                    same(f, g)
                };
                Self::Hi(a, same(x, y), pair)
            }
            (Self::Carry(a, x, f, w), Self::Carry(b, y, g, v)) if a == b && w == v => {
                Self::Carry(a, same(x, y), same(f, g), w)
            }
            (Self::Carry(a, ..), Self::Carry(b, ..)) if a == b => Self::Carry(a, None, None, EITHER_WORD),
            (Self::Carry(r, _, _, w), Self::Const(_) | Self::Data)
            | (Self::Const(_) | Self::Data, Self::Carry(r, _, _, w)) => Self::Carry(r, None, None, w),
            (Self::Mask(a, x, w, l), Self::Mask(b, y, v, k)) if a == b && w == v => Self::Mask(a, x && y, w, l && k),
            (Self::Mask(a, _, w, _), Self::Mask(b, _, v, _)) if w == v => Self::Mask(common(a, b), false, w, false),
            (Self::Mask(..), Self::Mask(..) | Self::Const(_) | Self::Data)
            | (Self::Const(_) | Self::Data, Self::Mask(..)) => Self::Data,
            (Self::Tainted(a), Self::Tainted(b)) => Self::Tainted(a.min(b)),
            (Self::Tainted(a), _) | (_, Self::Tainted(a)) => Self::Tainted(a),
            _ => Self::Tainted(MERGED),
        }
    }

    fn tracked(self) -> bool {
        matches!(
            self,
            Self::Lo(..) | Self::Hi(..) | Self::Carry(..) | Self::Packed(..) | Self::Tainted(_) | Self::HighOnly(_)
        )
    }

    fn derived(self, at: u32, o: Self) -> Self {
        match (self, o) {
            (Self::Tainted(a), Self::Tainted(b)) => Self::Tainted(a.min(b)),
            (Self::Tainted(a), _) | (_, Self::Tainted(a)) => Self::Tainted(a),
            (a, b) if a.tracked() || b.tracked() => Self::Tainted(at),
            _ => Self::Data,
        }
    }

    fn decided(self, at: u32, by: Self) -> Self {
        if by.tracked() { self.derived(at, by) } else { self }
    }

    fn below(n: u8) -> Self {
        if n < 32 { Self::Upto((1u32 << n) - 1) } else { Self::Data }
    }

    fn upto(m: u64) -> Self {
        if m < 1 << 31 { Self::Upto(m as u32) } else { Self::Data }
    }

    fn bits(self) -> u8 {
        most(self).map_or(32, width)
    }

    fn known(self) -> Option<u64> {
        match self {
            Self::Const(c) | Self::Lo(_, Some(c), _) | Self::Hi(_, Some(c), _) => Some(u64::from(c)),
            Self::Carry(_, Some(b), ..) => Some(u64::from(b)),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Lanes<'a> {
    levels: Vec<Val<'a>>,
    at: BTreeMap<u8, Vec<Val<'a>>>,
}

fn joined<'a>(levels: &[Val<'a>]) -> Val<'a> {
    levels.iter().fold(Val::Undef, |a, &v| a.join(v))
}

fn refold<'a>(levels: &mut Vec<Val<'a>>, keep: usize, depth: usize) {
    let folded = joined(&levels[keep.min(levels.len())..]);
    levels.truncate(keep);
    levels.resize(depth, folded);
}

impl<'a> Lanes<'a> {
    fn data(depth: usize) -> Self {
        Self {
            levels: vec![Val::Data; depth],
            at: BTreeMap::new(),
        }
    }

    fn rest(&self) -> Val<'a> {
        joined(&self.levels)
    }

    fn lane_levels(&self, lane: u8) -> &[Val<'a>] {
        self.at.get(&lane).map_or(&self.levels, Vec::as_slice)
    }

    fn lane(&self, lane: u8) -> Val<'a> {
        joined(self.lane_levels(lane))
    }

    fn any(&self) -> Val<'a> {
        self.at.values().fold(self.rest(), |a, v| a.join(joined(v)))
    }

    fn masked(&self) -> Val<'a> {
        let current = self.levels.last().copied().unwrap_or(Val::Data);
        self.at.values().fold(current, |a, v| a.join(v.last().copied().unwrap_or(Val::Data)))
    }

    fn write(&mut self, v: Val<'a>) {
        if self.levels.len() == 1 {
            self.levels[0] = v;
            self.at.clear();
            return;
        }
        for levels in std::iter::once(&mut self.levels).chain(self.at.values_mut()) {
            if let Some(last) = levels.last_mut() {
                *last = v;
            }
        }
        self.normalize();
    }

    fn write_lane(&mut self, lane: Option<u8>, v: Val<'a>) {
        match lane {
            Some(i) => {
                self.at.insert(i, vec![v; self.levels.len()]);
            }
            None => {
                for x in self.levels.iter_mut().chain(self.at.values_mut().flatten()) {
                    *x = x.join(v);
                }
            }
        }
        self.normalize();
    }

    fn retarget(&mut self, keep: usize, depth: usize) {
        for levels in std::iter::once(&mut self.levels).chain(self.at.values_mut()) {
            refold(levels, keep, depth);
        }
        self.normalize();
    }

    fn swap_last(&mut self) {
        for levels in std::iter::once(&mut self.levels).chain(self.at.values_mut()) {
            if let [.., a, b] = levels.as_mut_slice() {
                std::mem::swap(a, b);
            }
        }
    }

    fn normalize(&mut self) {
        let levels = &self.levels;
        self.at.retain(|_, v| v != levels);
    }

    fn join(&self, o: &Self) -> Self {
        let both = |a: &[Val<'a>], b: &[Val<'a>]| a.iter().zip(b).map(|(&x, &y)| x.join(y)).collect::<Vec<Val<'a>>>();
        let mut out = Self {
            levels: both(&self.levels, &o.levels),
            at: BTreeMap::new(),
        };
        for &l in self.at.keys().chain(o.at.keys()) {
            out.at.insert(l, both(self.lane_levels(l), o.lane_levels(l)));
        }
        out.normalize();
        out
    }

    fn is_data(&self) -> bool {
        self.levels.iter().all(|&v| v == Val::Data) && self.at.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct State<'a> {
    s: [Val<'a>; 128],
    scc: Val<'a>,
    v: BTreeMap<u8, Lanes<'a>>,
    exec: &'a [u32],
    shared_from: u16,
    wave64: bool,
    live: bool,
    exec_from: Val<'a>,
    wide: bool,
}

impl<'a> State<'a> {
    fn join_same(&mut self, o: &Self) -> bool {
        let mut changed = false;
        for (a, &b) in self.s.iter_mut().zip(o.s.iter()) {
            let j = a.join(b);
            changed |= j != *a;
            *a = j;
        }
        let scc = self.scc.join(o.scc);
        changed |= scc != self.scc;
        self.scc = scc;
        let live = self.live && o.live;
        changed |= live != self.live;
        self.live = live;
        let data = Lanes::data(self.exec.len());
        let regs: Vec<u8> = self.v.keys().chain(o.v.keys()).copied().collect();
        for r in regs {
            let a = self.v.get(&r).unwrap_or(&data);
            let j = a.join(o.v.get(&r).unwrap_or(&data));
            if &j != a {
                changed = true;
                if j.is_data() {
                    self.v.remove(&r);
                } else {
                    self.v.insert(r, j);
                }
            }
        }
        changed
    }

    fn widen_floors(&mut self, old: &Self) {
        fn widen<'v>(old: Val<'v>, new: Val<'v>) -> Val<'v> {
            match (old, new) {
                (Val::Upto(a) | Val::Const(a), Val::Upto(b)) if b > a => Val::below(width(b)),
                (Val::Lo(_, _, Some(f)), Val::Lo(r, x, Some(g))) if g.lowest < f.lowest => Val::Lo(r, x, None),
                (Val::Lo(_, _, Some(f)), Val::Lo(r, x, Some(g))) if g.highest > f.highest || f.highest.is_none() => {
                    Val::Lo(r, x, Some(Floor { highest: None, ..g }))
                }
                (Val::Range(a, b), Val::Range(c, d)) => {
                    let ((a, b), (c, d)) = (floats(a, b), floats(c, d));
                    if c < a || d > b { Val::Data } else { new }
                }
                _ => new,
            }
        }
        for (a, &b) in self.s.iter_mut().zip(old.s.iter()) {
            *a = widen(b, *a);
        }
        for (r, lanes) in self.v.iter_mut() {
            let Some(before) = old.v.get(r) else {
                continue;
            };
            if lanes.levels.len() == before.levels.len() {
                for (a, &b) in lanes.levels.iter_mut().zip(&before.levels) {
                    *a = widen(b, *a);
                }
            }
            for (l, a) in lanes.at.iter_mut() {
                let (old, n) = (before.lane_levels(*l), a.len());
                for (d, x) in a.iter_mut().enumerate() {
                    let b = if old.len() == n { old[d] } else { before.lane(*l) };
                    *x = widen(b, *x);
                }
            }
        }
    }

    fn sgpr(&self, code: u8) -> Val<'a> {
        match code {
            NULL => Val::Const(0),
            127 if !self.wave64 => Val::Const(0),
            126 | 127 if self.wide => Val::Mask(ALL, true, code - 126, true),
            126 | 127 => Val::Mask(self.exec, true, code - 126, self.live),
            c if c > 127 => Val::Data,
            c => self.s[c as usize],
        }
    }

    fn set_sgpr(&mut self, code: u8, v: Val<'a>) {
        if code != NULL && code < 126 {
            self.s[code as usize] = match v {
                Val::Scaled(..) => Val::Data,
                Val::Shifted(_, _, n) => Val::Upto(n),
                _ => v,
            };
        } else if (code == 126 || code == 127 && self.wave64) && v.tracked() && !self.exec_from.tracked() {
            self.exec_from = v;
        }
    }

    fn bound(&mut self, r: u8, most: u32) {
        match self.sgpr(r) {
            Val::Data => self.set_sgpr(r, Val::upto(u64::from(most))),
            Val::Upto(current) => self.set_sgpr(r, Val::Upto(current.min(most))),
            _ => {}
        }
    }

    fn lanes_on(&self, reg: u8) -> Val<'a> {
        let Some(l) = self.v.get(&reg) else { return Val::Data };
        if self.wide { l.any() } else { l.masked() }
    }

    fn vgpr(&self, reg: u8) -> Lanes<'a> {
        self.v
            .get(&reg)
            .cloned()
            .unwrap_or_else(|| Lanes::data(self.exec.len()))
    }

    fn put_vgpr(&mut self, reg: u8, lanes: Lanes<'a>) {
        self.unlink(reg, true);
        self.store(reg, lanes);
    }

    fn store(&mut self, reg: u8, mut lanes: Lanes<'a>) {
        let shared = u16::from(reg) >= self.shared_from;
        for x in lanes.levels.iter_mut().chain(lanes.at.values_mut().flatten()) {
            if shared {
                *x = opaque(*x);
            } else if let Val::Shifted(s, _, n) = *x && s == reg {
                *x = Val::Upto(n);
            } else if matches!(*x, Val::Test(..)) || matches!(*x, Val::Scaled(s, _) if s == reg) {
                *x = Val::Data;
            }
        }
        lanes.normalize();
        if lanes.is_data() {
            self.v.remove(&reg);
        } else {
            self.v.insert(reg, lanes);
        }
    }

    /// A write breaks comparisons and arithmetic links to the old value. A shifted
    /// value still has its original upper bound. A plain write changes only active lanes.
    fn unlink(&mut self, reg: u8, everywhere: bool) {
        for s in &mut self.s {
            if let Val::Test(conditions, _) = *s
                && conditions.iter().any(|p| p[0] as u8 == reg)
            {
                *s = Val::Data;
            }
        }
        for l in self.v.values_mut() {
            for levels in std::iter::once(&mut l.levels).chain(l.at.values_mut()) {
                let n = levels.len();
                for (d, x) in levels.iter_mut().enumerate() {
                    if everywhere || d + 1 == n {
                        match *x {
                            Val::Scaled(s, _) if s == reg => *x = Val::Data,
                            Val::Shifted(s, _, max) if s == reg => *x = Val::Upto(max),
                            _ => {}
                        }
                    }
                }
            }
            l.normalize();
        }
        self.v.retain(|_, l| !l.is_data());
    }

    fn write_vgpr(&mut self, reg: u8, v: Val<'a>) {
        self.unlink(reg, self.wide || u16::from(reg) >= self.shared_from);
        if v == Val::Data && !self.v.contains_key(&reg) {
            return;
        }
        let mut l = self.vgpr(reg);
        if u16::from(reg) >= self.shared_from {
            l.write(v);
            l.write_lane(None, v);
        } else if self.wide {
            l.levels.fill(v);
            l.at.clear();
        } else {
            l.write(v);
        }
        self.store(reg, l);
    }

    fn track_registers_of(&mut self, o: &Self) {
        for &r in o.v.keys() {
            self.v.entry(r).or_insert_with(|| Lanes::data(self.exec.len()));
        }
    }

    /// The same EXEC under another name: `exec`, one level below the first `shared` levels. The
    /// lanes of the last shared level that are not in EXEC are those of the levels between, none if
    /// EXEC is that level itself.
    fn rename_exec(&mut self, exec: &'a [u32]) {
        let shared = exec.len() - 1;
        for l in self.v.values_mut() {
            for levels in std::iter::once(&mut l.levels).chain(l.at.values_mut()) {
                let Some(now) = levels.pop() else { continue };
                let between = joined(&levels[(shared - 1).min(levels.len())..]);
                levels.truncate(shared - 1);
                levels.extend([between, now]);
            }
            l.normalize();
        }
        self.v.retain(|_, l| !l.is_data());
        self.exec = exec;
    }

    fn retarget(&mut self, exec: &'a [u32], keep: usize) {
        for l in self.v.values_mut() {
            l.retarget(keep, exec.len());
        }
        self.v.retain(|_, l| !l.is_data());
        self.exec = exec;
    }
}

#[derive(Debug, Default)]
pub(crate) struct CodeReads {
    sites: HashSet<usize>,
    /// The sites among them whose every byte is not proven the program's.
    unbounded: HashSet<usize>,
    pub base: usize,
    pub words: Vec<u32>,
}

impl CodeReads {
    pub fn reads(&self, offset: usize) -> bool {
        self.sites.contains(&offset)
    }

    /// Whether the load at `offset` may read beside the program: one whose index nothing bounds.
    /// Every other load is proven to lie inside it.
    pub fn may_read_beside(&self, offset: usize) -> bool {
        self.unbounded.contains(&offset)
    }
}

const KEEPS_SCC: &[&str] = &[
    "s_mov",
    "s_cmov",
    "s_cselect",
    "s_getpc",
    "s_setpc",
    "s_swappc",
    "s_brev",
    "s_ff0",
    "s_ff1",
    "s_flbit",
    "s_sext",
    "s_bitset",
    "s_movrel",
    "s_bfm",
    "s_mul_i32",
    "s_mul_hi",
    "s_pack",
    "s_mulk",
    "s_getreg",
    "s_setreg",
    "s_bitreplicate",
    "s_version",
    "s_waitcnt",
    "s_subvector",
    "s_set_gpr_idx",
    "s_call",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sum {
    Add,
    Sub,
    SubRev,
}

#[derive(Debug, Clone, Copy)]
struct Swap {
    step: u8,
    x: u8,
    y: u8,
    dwords: u8,
    first: usize,
    /// Only scalar instructions lie between the three steps, so no VGPR a saved compare ranged
    /// is written before the compare is put back.
    scalar_between: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Root {
    ProgramCounter,
    Shifted { sgpr: u8, shift: u8 },
    Split { lo: u8, hi: u8, shift: u8, bits: u8 },
    Launch { sgpr: u8, shift: u8 },
}

impl Root {
    fn writable(self) -> bool {
        !matches!(self, Root::ProgramCounter)
    }

    fn stores_addresses(self) -> bool {
        matches!(self, Root::Launch { .. })
    }

    fn widened(self, lo: Val, hi: Val, by: Val, r: u8) -> bool {
        let Val::Const(by) = by else {
            return false;
        };
        match self {
            Root::Shifted { shift, .. } | Root::Launch { shift, .. } => {
                by == u32::from(shift) && lo == Val::Packed(r, false) && hi == Val::Const(0)
            }
            Root::Split { shift, .. } => {
                by == u32::from(shift) && lo == Val::Packed(r, false) && hi == Val::Packed(r, true)
            }
            _ => false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Site {
    pub root: u8,
    pub lowest: usize,
    /// Nothing bounds its index on some path to it: it may read beside the program.
    unbounded: bool,
}

struct ExecRead<'a> {
    masks: Vec<Option<Mask<'a>>>,
    all_ones: bool,
    from: Val<'a>,
    test: Option<Conditions<'a>>,
}

impl<'a> Default for ExecRead<'a> {
    fn default() -> Self {
        Self { masks: Vec::new(), all_ones: false, from: Val::Data, test: None }
    }
}

struct Analysis<'a> {
    code: &'a [u8],
    wave64: bool,
    shared_from: u16,
    roots: &'a [(Root, Option<usize>)],
    arena: &'a Bump,
    paths: HashSet<&'a [u32]>,
    comparisons: HashSet<Conditions<'a>>,
    pairs: HashMap<(u32, u32), u32>,
    record: bool,
    sites: HashMap<usize, Site>,
    names: HashMap<u32, &'static str>,
    swaps: HashMap<usize, Swap>,
    swapped: HashMap<usize, Vec<Val<'a>>>,
    counters: HashMap<usize, Bounds>,
    first_lanes: HashMap<usize, u32>,
}

type Mask<'a> = (&'a [u32], bool, bool);
/// (Tagged VGPR, lowest, highest) triples valid in every lane whose bit is set.
type Conditions<'a> = &'a [[u32; 3]];

const ALL: &[u32] = &[0];
const ENTRY: &[u32] = &[0, LAUNCHED];
const WHOLE_QUADS: &[u32] = &[0, QUADS];

fn common<'a>(a: &'a [u32], b: &[u32]) -> &'a [u32] {
    &a[..a.iter().zip(b).take_while(|(x, y)| x == y).count()]
}

fn intern<'a, T: Copy + Eq + std::hash::Hash>(arena: &'a Bump, set: &mut HashSet<&'a [T]>, values: &[T]) -> &'a [T] {
    if let Some(&found) = set.get(values) {
        return found;
    }
    let values = arena.alloc_slice_copy(values);
    set.insert(values);
    values
}

// Bit 8 distinguishes unsigned bounds from float bits. The low byte is the VGPR.
const UNSIGNED: u32 = 1 << 8;

fn xor_operands(inst: &Instruction, wave64: bool) -> Option<(u8, u8, u8)> {
    if !matches!(inst.name(), Some("s_xor_b32" | "s_xor_b64")) {
        return None;
    }
    let Fields::Sop {
        dst: Some(Operand::Scalar { code: d, dwords }),
        src,
        ..
    } = inst.fields(wave64)
    else {
        return None;
    };
    let regs: Vec<u8> = src
        .iter()
        .filter_map(|o| match *o {
            Operand::Scalar { code, dwords: n } if n == dwords && code + n <= NULL => Some(code),
            _ => None,
        })
        .collect();
    if regs.len() != 2 || d + dwords > NULL {
        return None;
    }
    let other = if regs[0] == d {
        regs[1]
    } else if regs[1] == d {
        regs[0]
    } else {
        return None;
    };
    (d.abs_diff(other) >= dwords).then_some((d, other, dwords))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wave {
    W32,
    Native64,
    PossiblyPaired64,
}

// Native broadcasts use the first set bit of EXEC (lane zero if empty).
// Paired lowering can use different half-wave paths for different reads.
// Tag each run above the 64 explicit lane numbers and stop at an EXEC write.
fn first_lane_runs(cfg: &Cfg, wave: Wave) -> HashMap<usize, u32> {
    let mut out = HashMap::new();
    if wave == Wave::PossiblyPaired64 {
        return out;
    }
    for blk in &cfg.blocks {
        let mut run = None;
        for i in &blk.insts {
            match i.name() {
                Some("v_readfirstlane_b32") => {
                    let first = *run.get_or_insert(64 + i.offset as u32);
                    out.insert(i.offset, first);
                    if let Fields::Valu(v) = i.fields(wave != Wave::W32)
                        && matches!(v.dst, Some(Operand::Scalar { code: 126 | 127, .. }))
                    {
                        run = None;
                    }
                }
                // Only a change of EXEC can change its first lane.
                Some(name) if !writes_exec(name, &i.fields(wave != Wave::W32), wave != Wave::W32) => {}
                _ => run = None,
            }
        }
    }
    out
}

fn find_swaps(cfg: &Cfg, wave64: bool) -> HashMap<usize, Swap> {
    let mut out = HashMap::new();
    for blk in &cfg.blocks {
        let insts = &blk.insts;
        let writes: Vec<_> = insts.iter().map(|i| {
            effects::operands(&i.fields(wave64), i.name().unwrap_or("")).write
        }).collect();
        let touches = |at: usize, x: u8, y: u8, n: u8| {
            [x, y].iter().any(|&c| writes[at].touches(c.into(), n.into()))
        };
        let next = |from: usize, x: u8, y: u8, n: u8| (from + 1..insts.len()).find(|&k| touches(k, x, y, n));
        for i in 0..insts.len() {
            let Some((x, y, n)) = xor_operands(&insts[i], wave64) else {
                continue;
            };
            let Some(j) = next(i, x, y, n) else {
                continue;
            };
            if xor_operands(&insts[j], wave64) != Some((y, x, n)) {
                continue;
            }
            let Some(k) = next(j, x, y, n) else {
                continue;
            };
            if xor_operands(&insts[k], wave64) != Some((x, y, n)) {
                continue;
            }
            let first = insts[i].offset;
            let scalar = [Encoding::Sop2, Encoding::Sopk, Encoding::Sop1, Encoding::Sopc, Encoding::Sopp];
            let scalar_between = insts[i..k].iter().all(|inst| scalar.contains(&inst.encoding));
            for (step, at) in [(1u8, i), (2, j), (3, k)] {
                out.insert(insts[at].offset, Swap { step, x, y, dwords: n, first, scalar_between });
            }
        }
    }
    out
}

pub(crate) fn analyze_with(
    cfg: &Cfg,
    code: &[u8],
    wave: impl Into<Wave>,
    start: impl Into<Start>,
    shared_from: u16,
    thread_ids: &[u32],
    extra: &[(Root, Option<usize>)],
) -> Result<(CodeReads, Vec<(usize, u8)>), SpirvError> {
    let uses_pc = cfg.blocks.iter().any(|b| {
        matches!(b.term, Terminator::Call { .. })
            || b.insts
                .iter()
                .any(|i| matches!(i.name(), Some("s_getpc_b64" | "s_swappc_b64")))
    });
    if !uses_pc && extra.is_empty() {
        return Ok((CodeReads::default(), Vec::new()));
    }
    let mut roots = Vec::with_capacity(1 + extra.len());
    if uses_pc {
        roots.push((Root::ProgramCounter, Some(code.len())));
    }
    let first = roots.len();
    roots.extend_from_slice(extra);
    let mut sites = track(cfg, code, wave, start, shared_from, thread_ids, &roots)?;
    let others: Vec<(usize, u8)> = sites
        .iter()
        .filter(|(_, s)| usize::from(s.root) >= first)
        .map(|(&at, s)| (at, s.root - first as u8))
        .collect();
    sites.retain(|_, s| usize::from(s.root) < first);
    let Some(lowest) = sites.values().map(|s| s.lowest).min() else {
        return Ok((CodeReads::default(), others));
    };
    let base = lowest & !3;
    let words = code[base..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    Ok((
        CodeReads {
            unbounded: sites.iter().filter(|(_, s)| s.unbounded).map(|(&at, _)| at).collect(),
            sites: sites.into_keys().collect(),
            base,
            words,
        },
        others,
    ))
}

fn scalar(op: Operand) -> Option<u8> {
    match op {
        Operand::Scalar { code, dwords: 1 } if code < 106 => Some(code),
        _ => None,
    }
}

fn constant(op: Operand) -> Option<u32> {
    match op {
        Operand::Const(c) => inline_const(c),
        Operand::Literal(x) => Some(x),
        _ => None,
    }
}

// Input SGPR, multiplier and addend, with the ISA's 32-bit arithmetic.
type Affine = Option<(u8, u32, u32)>;

#[derive(Default)]
struct Bounds {
    fixed: Vec<(u8, u32)>,
    prefix: Option<prefix::Prefix>,
}

fn counter_bounds(cfg: &Cfg, wave64: bool) -> HashMap<usize, Bounds> {
    let n = cfg.blocks.len();
    let mut preds = vec![Vec::new(); n];
    for b in 0..n {
        for s in cfg.successors(b) {
            if s < n {
                preds[s].push(b);
            }
        }
    }
    let mut out: HashMap<usize, Bounds> = HashMap::new();
    for latch in 0..n {
        let Terminator::Branch { cond_op: Cond::Op("s_cbranch_scc0"), taken: head, not_taken } = cfg.blocks[latch].term else {
            continue;
        };
        if head < n && head != not_taken && cfg.blocks[head].offset <= cfg.blocks[latch].offset {
            if let Some(r) = counter_loop(cfg, &preds, head, latch, wave64) {
                for (at, bounds) in r {
                    out.entry(at).or_default().fixed.extend(bounds);
                }
            } else if let Some((at, prefix)) = prefix::prove(cfg, &preds, head, latch, wave64) {
                let bounds = out.entry(at).or_default();
                bounds.fixed.push((prefix.counter, prefix.last));
                bounds.prefix = Some(prefix);
            }
        }
    }
    out
}

/// Each block of a loop with the registers it steps and their steps.
type Counters = Vec<(usize, Vec<(u8, u32)>)>;

fn counter_loop(
    cfg: &Cfg,
    preds: &[Vec<usize>],
    head: usize,
    latch: usize,
    wave64: bool,
) -> Option<Counters> {
    let (first, last) = (cfg.blocks[head].offset, cfg.blocks[latch].offset);
    let mut body: Vec<usize> = (0..cfg.blocks.len())
        .filter(|&b| (first..=last).contains(&cfg.blocks[b].offset))
        .collect();
    body.sort_by_key(|&b| cfg.blocks[b].offset);
    let inside = |b: usize| body.contains(&b);
    let returns_into = |b: usize| {
        cfg.blocks
            .iter()
            .any(|x| matches!(x.term, Terminator::Call { ret_block, .. } if ret_block == b))
    };
    if body.iter().any(|&b| b == 0 || returns_into(b)) {
        return None;
    }
    let mut entry = None;
    for &b in &body {
        for &p in &preds[b] {
            let back = cfg.blocks[p].offset >= cfg.blocks[b].offset;
            match (inside(p), b == head) {
                (false, _) if entry.replace((p, b)).is_none() => {}
                (false, _) => return None,
                (true, _) if back && !(p == latch && b == head) => return None,
                _ => {}
            }
        }
        let calls = matches!(cfg.blocks[b].term, Terminator::Call { .. } | Terminator::IndirectJump { .. });
        let relative = cfg.blocks[b].insts.iter().any(|i| {
            matches!(i.name(), Some(n) if n.starts_with("s_movrel") || n.starts_with("s_set_gpr_idx") || (n.starts_with("v_movrel") && n != "v_movreld_b32"))
        });
        if calls || relative {
            return None;
        }
    }
    let (entry, first_block) = entry?;
    // An initial jump to the latch skips the head on the first iteration. In this
    // two-block shape the latch dominates the head, which must return to the latch.
    let rotated = first_block != head;
    if rotated && (body.len() != 2 || preds[head] != [latch] || !preds[latch].contains(&head)) {
        return None;
    }
    let constant = |op: Option<&Operand>| op.copied().and_then(constant);
    let scalar = |op: Option<&Operand>| op.copied().and_then(scalar);
    // The compare the back edge reads: the latch's last instruction that may write SCC. Vector
    // instructions, scalar memory loads and the scalar ops of KEEPS_SCC leave it; any other scalar
    // instruction is taken as the writer, so an unknown one ends the search and is refused below.
    let compare = cfg.blocks[latch].insts.iter().rev().find(|i| {
        let n = i.name().unwrap_or("");
        let keeps = !n.starts_with("s_")
            || n == "s_nop"
            || n.starts_with("s_waitcnt")
            || n.starts_with("s_load")
            || n.starts_with("s_buffer_load")
            || n.starts_with("s_inst_prefetch")
            || n.starts_with("s_cbranch")
            || n == "s_branch"
            || KEEPS_SCC.iter().any(|p| n.starts_with(p));
        !keeps
    })?;
    let Fields::Sop { src, .. } = compare.fields(wave64) else {
        return None;
    };
    if compare.name() != Some("s_cmp_eq_u32") {
        return None;
    }
    let (compared, end) = (scalar(src.first())?, constant(src.get(1))?);
    let mut outs: HashMap<usize, [Affine; 128]> = HashMap::new();
    let mut at: Vec<(usize, [Affine; 128])> = Vec::new();
    for &b in body.iter().cycle().skip(usize::from(rotated)).take(body.len()) {
        let mut st: [Affine; 128] = if b == first_block {
            std::array::from_fn(|r| Some((r as u8, 1, 0)))
        } else {
            let mut from = preds[b].iter().map(|p| outs.get(p));
            let mut st = *from.next()??;
            for o in from {
                let o = o?;
                for r in 0..128 {
                    if st[r] != o[r] {
                        st[r] = None;
                    }
                }
            }
            st
        };
        for i in &cfg.blocks[b].insts {
            at.push((i.offset, st));
            let fields = i.fields(wave64);
            let name = i.name().unwrap_or("");
            let write = effects::operands(&fields, name).write;
            let value = match (&fields, name) {
                (Fields::Sop { dst: Some(Operand::Scalar { dwords: 1, .. }), src, .. }, "s_mov_b32") => {
                    scalar(src.first()).and_then(|r| st[usize::from(r)])
                }
                (
                    Fields::Sop { dst: Some(Operand::Scalar { dwords: 1, .. }), src, .. },
                    "s_add_i32" | "s_add_u32" | "s_sub_i32" | "s_sub_u32" | "s_mul_i32",
                ) => {
                    let sub = name.starts_with("s_sub");
                    let term = match (scalar(src.first()), constant(src.get(1))) {
                        (Some(a), Some(k)) => Some((a, k)),
                        _ if !sub => scalar(src.get(1)).zip(constant(src.first())),
                        _ => None,
                    };
                    term.and_then(|(a, _)| st[usize::from(a)])
                        .zip(term)
                        .map(|((h, m, o), (_, k))| match name {
                            "s_mul_i32" => (h, m.wrapping_mul(k), o.wrapping_mul(k)),
                            _ if sub => (h, m, o.wrapping_sub(k)),
                            _ => (h, m, o.wrapping_add(k)),
                        })
                }
                _ => None,
            };
            for r in write.regs() {
                st[r] = value;
            }
        }
        outs.insert(b, st);
    }
    // At the test, compared = counter + bias. A taken branch completes
    // the iteration, possibly copying the temporary back with another add.
    let (counter, 1, bias) = outs.get(&latch)?[usize::from(compared)]? else { return None };
    if !rotated && counter != compared {
        return None;
    }
    let tail = if rotated { head } else { latch };
    let (source, 1, step) = outs.get(&tail)?[usize::from(counter)]? else { return None };
    if source != counter || step == 0 {
        return None;
    }
    // The counter's value on entry: its last write before the loop, looked for in the entry block
    // and then back through blocks with exactly one predecessor, so every path into the loop runs it.
    let writes = |i: &Instruction, reg: u8| {
        effects::operands(&i.fields(wave64), i.name().unwrap_or("")).write.has(reg.into())
    };
    // The counter the back edge compared must be the one the loop carries back: nothing after the
    // compare may write it.
    let after = cfg.blocks[latch].insts.iter().skip_while(|i| i.offset != compare.offset).skip(1);
    if after.clone().any(|i| writes(i, compared)) {
        return None;
    }
    let mut from = entry;
    let mut walked = vec![entry];
    let set = loop {
        if let Some(i) = cfg.blocks[from].insts.iter().rev().find(|i| writes(i, counter)) {
            break i;
        }
        if from == 0 {
            return None;
        }
        let [p] = preds[from][..] else {
            return None;
        };
        if inside(p) || walked.contains(&p) || returns_into(from) {
            return None;
        }
        walked.push(p);
        from = p;
    };
    let Fields::Sop { src: init, .. } = set.fields(wave64) else {
        return None;
    };
    if set.name() != Some("s_mov_b32") {
        return None;
    }
    let start = constant(init.first())?;
    // Equality is modulo 2^32. Prove the first hit within one period
    // of the unsigned displacement, even if the counter crosses zero.
    let span = end.wrapping_sub(start.wrapping_add(bias));
    if span % step != 0 || (rotated && span == 0) {
        return None;
    }
    Some(
        at.into_iter()
            .map(|(offset, st)| {
                // The final comparison exits before executing the skipped head.
                let distance = if rotated && offset < last { span - step } else { span };
                let bounds = (0..128u8)
                    .filter_map(|r| match st[usize::from(r)] {
                        Some((h, scale, k)) if h == counter => {
                            // Only the initial value may wrap. Every following
                            // index must fit without wrapping through zero.
                            let initial = start.wrapping_mul(scale).wrapping_add(k);
                            initial.checked_add(distance.checked_mul(scale)?).map(|m| (r, m))
                        }
                        _ => None,
                    })
                    .collect();
                (offset, bounds)
            })
            .collect(),
    )
}

const WIDEN_AFTER: u32 = 16;

pub(crate) fn track(
    cfg: &Cfg,
    code: &[u8],
    wave: impl Into<Wave>,
    start: impl Into<Start>,
    shared_from: u16,
    thread_ids: &[u32],
    roots: &[(Root, Option<usize>)],
) -> Result<HashMap<usize, Site>, SpirvError> {
    let wave = wave.into();
    let wave64 = wave != Wave::W32;
    let n = cfg.blocks.len();
    let returns = cfg.returns();
    let decoded: HashMap<usize, Instruction> = match crate::gfx10::decode(code) {
        Ok(list) => list.into_iter().map(|i| (i.offset, i)).collect(),
        Err(_) => HashMap::new(),
    };
    let ends = |blk: &BasicBlock| {
        let end = blk.insts.last().map_or(blk.offset, |i| i.offset + 4 * i.words.len());
        let own = blk.insts.is_empty() || !cfg.offset_to_block.contains_key(&end);
        decoded.get(&end).filter(|_| own)
    };
    let arena = Bump::new();
    let mut a = Analysis {
        code,
        arena: &arena,
        paths: HashSet::new(),
        comparisons: HashSet::new(),
        pairs: HashMap::new(),
        wave64,
        shared_from,
        roots,
        record: false,
        sites: HashMap::new(),
        names: cfg
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|i| Some((i.offset as u32, i.name()?)))
            .collect(),
        swaps: find_swaps(cfg, wave64),
        swapped: HashMap::new(),
        counters: counter_bounds(cfg, wave64),
        first_lanes: first_lane_runs(cfg, wave),
    };
    let start = start.into();
    let mut entry = State {
        s: [Val::Data; 128],
        scc: Val::Data,
        v: BTreeMap::new(),
        exec: if start == Start::Every { ALL } else { ENTRY },
        shared_from: if wave64 { shared_from } else { 256 },
        wave64,
        live: start != Start::Any,
        exec_from: Val::Undef,
        wide: false,
    };
    for (v, &most) in (0u8..3).zip(thread_ids) {
        entry.write_vgpr(v, Val::upto(u64::from(most)));
    }
    for (r, (root, _)) in roots.iter().enumerate() {
        let r = r as u8;
        match *root {
            Root::Shifted { sgpr, .. } | Root::Launch { sgpr, .. } => entry.set_sgpr(sgpr, Val::Packed(r, false)),
            Root::Split { lo, hi, .. } => {
                entry.set_sgpr(lo, Val::Packed(r, false));
                entry.set_sgpr(hi, Val::Packed(r, true));
            }
            Root::ProgramCounter => {}
        }
    }
    // A forward skip with a single-entry arm has no inputs other than
    // the current branch and its fallthrough. On a loop revisit the old
    // arm and merge reflect an earlier EXEC ancestry. Recompute both from
    // the accumulated branch input so a saved mask stays tied to its lanes.
    let mut incoming = vec![0usize; n];
    for b in 0..n {
        for s in cfg.successors(b) {
            if s < n {
                incoming[s] += 1;
            }
        }
    }
    let mut ins: Vec<Option<State>> = vec![None; n];
    ins[0] = Some(entry);
    let mut joins = vec![0u32; n];
    // Visit forward predecessors before their merge. Propagating a partial EXEC
    // history down the shorter arm first can lose lane bounds at later joins.
    let mut queue = BTreeSet::from([0usize]);
    while let Some(b) = queue.pop_first() {
        let Some(mut st) = ins[b].clone() else {
            continue;
        };
        for inst in &cfg.blocks[b].insts {
            a.step(&mut st, inst)?;
        }
        a.materialize(&mut st);
        let succs = a.transfer(&mut st, cfg, b, ends(&cfg.blocks[b]), &returns)?;
        if let Terminator::Branch { taken, not_taken: arm, .. } = cfg.blocks[b].term
            && b < arm && arm < taken && taken < n
            && incoming[arm] == 1 && incoming[taken] == 2
            && matches!(cfg.blocks[arm].term, Terminator::Jump(t) if t == taken)
        {
            // `incoming` has no edges out of an indirect jump. Those go to a call's return block
            // only, which also counts its call, so neither of these two is one.
            debug_assert!(!returns.contains(&arm) && !returns.contains(&taken));
            ins[arm] = None;
            ins[taken] = None;
        }
        let masks = cfg.blocks[b].term.exec_edges();
        for s in succs {
            if s >= n || st.live && masks.is_some_and(|(_, empty)| s == empty) {
                continue;
            }
            let live = masks.is_some_and(|(active, _)| s == active);
            // On the empty-mask edge, the current partition contributes
            // no lanes to a later merge. Outer levels still hold inactive
            // lanes, including lane zero for an empty readfirstlane.
            let empty = st.exec.len() > 1 && masks.is_some_and(|(_, empty)| s == empty);
            let edge = if empty || live && !st.live {
                let mut e = st.clone();
                if empty {
                    for lanes in e.v.values_mut() {
                        lanes.write(Val::Undef);
                    }
                }
                e.live = live;
                std::borrow::Cow::Owned(e)
            } else {
                std::borrow::Cow::Borrowed(&st)
            };
            let changed = match &mut ins[s] {
                Some(cur) if joins[s] >= WIDEN_AFTER => {
                    let before = cur.clone();
                    let changed = a.join_into(cur, &edge, s);
                    cur.widen_floors(&before);
                    changed
                }
                Some(cur) => a.join_into(cur, &edge, s),
                slot @ None => {
                    *slot = Some(edge.into_owned());
                    true
                }
            };
            if changed {
                joins[s] += 1;
                queue.insert(s);
            }
        }
    }
    a.record = true;
    for (b, st) in ins.iter().enumerate() {
        let Some(mut st) = st.clone() else {
            continue;
        };
        for inst in &cfg.blocks[b].insts {
            a.step(&mut st, inst)?;
        }
        a.materialize(&mut st);
        a.transfer(&mut st, cfg, b, ends(&cfg.blocks[b]), &returns)?;
        a.branch(&cfg.blocks[b], &st)?;
    }
    Ok(a.sites)
}

impl<'a> Analysis<'a> {
    fn read_out(&mut self, v: Val<'a>, lane: Option<u32>) -> Val<'a> {
        let mut out = |p: u32| match lane {
            _ if p & PER_LANE == 0 || p >= NO_LANE => p,
            Some(i) => {
                let next = LANE_PAIRS + self.pairs.len() as u32;
                *self.pairs.entry((p & !ADRIFT, i)).or_insert(next) | p & ADRIFT
            }
            None => NO_LANE,
        };
        match v {
            Val::Lo(r, x, f) => Val::Lo(r, x, f.map(|f| Floor { pair: out(f.pair), ..f })),
            Val::Hi(r, x, p) => Val::Hi(r, x, p.map(out)),
            v => v,
        }
    }

    fn tested(&mut self, triples: &[[u32; 3]]) -> Conditions<'a> {
        intern(self.arena, &mut self.comparisons, triples)
    }

    fn both(&mut self, a: Conditions<'a>, b: Conditions<'a>) -> Conditions<'a> {
        let mut all = [a, b].concat();
        all.sort_unstable();
        all.dedup();
        self.tested(&all)
    }

    fn extended(&mut self, parent: &[u32], id: u32) -> &'a [u32] {
        intern(self.arena, &mut self.paths, &[parent, &[id]].concat())
    }

    fn set_exec(&self, st: &mut State<'a>, next: &'a [u32]) {
        if next != st.exec {
            st.retarget(next, common(st.exec, next).len().saturating_sub(1));
        }
    }

    fn materialize(&mut self, st: &mut State<'a>) {
        if std::mem::replace(&mut st.wide, false) {
            self.set_exec(st, ALL);
            st.live = true;
        }
    }

    fn child(&mut self, st: &mut State<'a>, parent: &[u32], id: u32) {
        let next = self.extended(parent, id);
        self.set_exec(st, next);
    }

    fn restore(&mut self, st: &mut State<'a>, saved: Mask<'a>, id: u32) -> bool {
        match saved {
            (c, true, live) => {
                self.set_exec(st, c);
                live
            }
            (c, false, _) => {
                self.child(st, c, id);
                false
            }
        }
    }

    fn join_into(&mut self, cur: &mut State<'a>, inc: &State<'a>, block: usize) -> bool {
        if cur.exec == inc.exec {
            return cur.join_same(inc);
        }
        let marker = 0x8000_0000 | block as u32;
        let base = cur.exec.strip_suffix(&[marker]).unwrap_or(cur.exec);
        let before = cur.exec;
        let merged = self.extended(common(base, inc.exec), marker);
        let mut other = inc.clone();
        // A register that holds EXEC on both paths holds it here too, whichever path it was.
        for (a, b) in cur.s.iter_mut().zip(&mut other.s) {
            if let (Val::Mask(x, true, w, l), Val::Mask(y, true, v, k)) = (*a, *b)
                && x == cur.exec && y == inc.exec && w == v
            {
                (*a, *b) = (Val::Mask(merged, true, w, l), Val::Mask(merged, true, w, k));
            }
        }
        // A register that only one path tracks has no lanes between the levels on the other either.
        cur.track_registers_of(&other);
        other.track_registers_of(cur);
        cur.rename_exec(merged);
        other.rename_exec(merged);
        let changed = cur.join_same(&other);
        changed || cur.exec != before
    }

    fn exec_write(
        &mut self,
        st: &mut State<'a>,
        inst: &Instruction,
        name: &str,
        fields: &Fields,
        read: &ExecRead<'a>,
    ) -> Result<(), SpirvError> {
        let from = std::mem::replace(&mut st.exec_from, Val::Undef);
        self.check(inst, "EXEC written from", if read.from.tracked() { read.from } else { from })?;
        let cover = match fields {
            Fields::Sop { dst, .. } => exec_cover(name, *dst, self.wave64),
            _ => Cover::Other,
        };
        if st.wide {
            let back = match read.masks.first().copied().flatten() {
                Some((c, true, live)) if c == st.exec && cover == Cover::Whole && name.starts_with("s_mov_b") => Some(live),
                _ => None,
            };
            if let Some(live) = back {
                st.wide = false;
                st.live = live || st.exec == ALL;
                return Ok(());
            }
            self.materialize(st);
        }
        let old_live = st.live;
        let live = self.exec_written(st, inst, name, fields, read, old_live, cover);
        st.live = live || st.exec == ALL;
        if let Some(t) = read.test.filter(|_| cover == Cover::Whole || name.starts_with("v_cmpx")) {
            Self::narrow(st, t);
        }
        if name.contains("wrexec")
            && let Fields::Sop { dst: Some(Operand::Scalar { code, dwords }), .. } = *fields
        {
            for k in 0..dwords.max(1) {
                let word = if cover != Cover::Other && k < self.exec_words() {
                    Val::Mask(st.exec, true, k, st.live)
                } else {
                    Val::Data
                };
                st.set_sgpr(code + k, word);
            }
        }
        Ok(())
    }

    fn exec_words(&self) -> u8 {
        if self.wave64 { 2 } else { 1 }
    }

    fn exec_read(&mut self, st: &State<'a>, at: u32, name: &str, fields: &Fields) -> ExecRead<'a> {
        let (src, implicit) = match fields {
            Fields::Sop { src, .. } => (src.as_slice(), name.contains("saveexec") || name.contains("wrexec")),
            Fields::Valu(v) => (v.src.as_slice(), name.starts_with("v_cmpx")),
            _ => (&[][..], false),
        };
        let crossed = match fields {
            Fields::Valu(v) => Self::crossed(st, name, v),
            _ => None,
        };
        let rd = crossed.as_ref().unwrap_or(st);
        let from = if implicit {
            src.iter().fold(Val::Data, |a, o| a.derived(at, Self::whole(rd, o)))
        } else {
            Val::Data
        };
        let Fields::Sop { .. } = fields else {
            let test = match fields {
                Fields::Valu(v) if name.starts_with("v_cmpx") => self.compare_test(rd, name, v),
                _ => None,
            };
            return ExecRead { from, test, ..ExecRead::default() };
        };
        let words = self.exec_words();
        let compared = |op: &Operand| match Self::val(st, op, 0) {
            Val::Test(conditions, 0) if (1..words).all(|k| Self::val(st, op, k) == Val::Test(conditions, k)) => Some(conditions),
            _ => None,
        };
        let test = match name.trim_end_matches("_b64").trim_end_matches("_b32") {
            "s_and_saveexec" | "s_and" => src.iter().filter_map(compared).reduce(|a, b| self.both(a, b)),
            _ => None,
        };
        let mask = |op: &Operand| -> Option<Mask<'a>> {
            let n = match *op {
                Operand::Scalar { dwords, .. } => dwords.max(1).min(self.exec_words()),
                _ => 1,
            };
            match Self::val(st, op, 0) {
                Val::Mask(m, e, 0, l) if (1..n).all(|k| Self::val(st, op, k) == Val::Mask(m, e, k, l)) => {
                    Some((m, e, l))
                }
                _ => None,
            }
        };
        ExecRead {
            masks: src.iter().map(mask).collect(),
            all_ones: src.first().is_some_and(|o| {
                (0..self.exec_words()).all(|k| Self::val(st, o, k) == Val::Const(u32::MAX))
            }),
            from,
            test,
        }
    }

    /// Bounds implied by a plain comparison of a VGPR with a constant.
    fn compare_test(&mut self, st: &State<'a>, name: &str, v: &Valu) -> Option<Conditions<'a>> {
        let op = name.strip_prefix("v_cmpx_").or_else(|| name.strip_prefix("v_cmp_"))?;
        let modified = v.dpp.is_some() || v.sdwa.is_some() || v.clamp || v.omod != 0 || v.neg != 0 || v.abs != 0;
        let (reg, c, swapped) = match v.src.get(..2)? {
            [Operand::Vector { reg, .. }, c] => (*reg, c, false),
            [c, Operand::Vector { reg, .. }] => (*reg, c, true),
            _ => return None,
        };
        let Val::Const(c) = Self::val(st, c, 0) else {
            return None;
        };
        if modified || st.lanes_on(reg).tracked() {
            return None;
        }
        if op == "ne_u32" && c == 0 {
            return Some(self.tested(&[[UNSIGNED | u32::from(reg), 1, u32::MAX]]));
        }
        if matches!((op, swapped), ("gt_u32", true) | ("lt_u32", false)) {
            // Capture the bound on each existing quotient now. Reusing the dividend
            // after this compare cannot change the quotient or its saved mask.
            let last = c.checked_sub(1)?;
            let mut bounds = Vec::new();
            for (&r, lanes) in &st.v {
                let value = if st.wide { lanes.any() } else { lanes.masked() };
                if let Val::Shifted(source, by, _) = value && source == reg {
                    bounds.push([UNSIGNED | u32::from(r), 0, last >> by]);
                }
            }
            return (!bounds.is_empty()).then(|| self.tested(&bounds));
        }
        let op = op.strip_suffix("_f32")?;
        let c = f64::from(f32::from_bits(c));
        if !c.is_finite() {
            return None;
        }
        // NaNs fail these comparisons. Widen for denormals flushed to zero.
        let (lo, hi) = match (op, swapped) {
            ("lt" | "le", false) | ("gt" | "ge", true) => (f64::NEG_INFINITY, c),
            ("gt" | "ge", false) | ("lt" | "le", true) => (c, f64::INFINITY),
            ("eq", _) => (c, c),
            _ => return None,
        };
        let ftz = f64::from(f32::MIN_POSITIVE);
        let (lo, hi) = (down(lo - ftz), up(hi + ftz));
        Some(self.tested(&[[u32::from(reg), lo.to_bits(), hi.to_bits()]]))
    }

    /// EXEC was narrowed to lanes where the compare `test` held: each register it ranged is in
    /// that range in the current lanes, and so is, scaled back, the register it is a multiple of.
    fn narrow(st: &mut State<'a>, tests: Conditions<'a>) {
        for p in tests {
            if p[0] & UNSIGNED != 0 {
                Self::narrow_unsigned(st, p[0] as u8, p[1] > 0, p[2]);
                continue;
            }
            let (lo, hi) = floats(p[1], p[2]);
            Self::narrow_reg(st, p[0] as u8, lo, hi, 4);
        }
    }

    fn narrow_unsigned(st: &mut State<'a>, reg: u8, nonzero: bool, upper: u32) {
        let mut l = st.vgpr(reg);
        if u16::from(reg) >= st.shared_from || !l.at.is_empty() {
            return;
        }
        let Some(x) = l.levels.last_mut() else { return };
        let (max, positive) = match *x {
            Val::Shifted(_, _, n) | Val::Upto(n) => (n.min(upper), nonzero),
            Val::Positive(n) => (n.min(upper), true),
            _ => return,
        };
        if positive && max == 0 {
            return;
        }
        *x = if positive { Val::Positive(max) } else { Val::Upto(max) };
        st.store(reg, l);
    }

    fn narrow_reg(st: &mut State<'a>, reg: u8, lo: f32, hi: f32, links: u8) {
        let mut l = st.vgpr(reg);
        if u16::from(reg) >= st.shared_from || !l.at.is_empty() {
            return;
        }
        let Some(last) = l.levels.last_mut() else {
            return;
        };
        *last = match *last {
            Val::Scaled(s, k) if links > 0 => {
                let k = f64::from(f32::from_bits(k));
                let (a, b) = (loose(f64::from(lo), -1.0) / k, loose(f64::from(hi), 1.0) / k);
                Self::narrow_reg(st, s, down(loose(a, -1.0)), up(loose(b, 1.0)), links - 1);
                return;
            }
            Val::Data => range(lo, hi),
            Val::Range(a, b) => {
                let (a, b) = floats(a, b);
                let (a, b) = (a.max(lo), b.min(hi));
                if a > b {
                    return;
                }
                range(a, b)
            }
            _ => return,
        };
        st.store(reg, l);
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_written(
        &mut self,
        st: &mut State<'a>,
        inst: &Instruction,
        name: &str,
        fields: &Fields,
        read: &ExecRead<'a>,
        old_live: bool,
        cover: Cover,
    ) -> bool {
        let id = inst.offset as u32 + 2;
        let old = st.exec;
        if let Fields::Valu(_) = fields
            && name.starts_with("v_cmpx")
        {
            self.child(st, old, id);
            return false;
        }
        let Fields::Sop { dst, .. } = fields else {
            self.child(st, ALL, id);
            return false;
        };
        if name.contains("saveexec")
            && let Some(Operand::Scalar { code, dwords }) = *dst
        {
            for k in 0..dwords.max(1) {
                let word = if k < self.exec_words() { Val::Mask(old, true, k, old_live) } else { Val::Const(0) };
                st.set_sgpr(code + k, word);
            }
        }
        let op = name.trim_end_matches("_b64").trim_end_matches("_b32");
        match cover {
            Cover::Whole => {}
            Cover::Low if matches!(op, "s_and_saveexec" | "s_andn1_saveexec" | "s_andn1_wrexec") => {
                self.child(st, old, id);
                return false;
            }
            Cover::Low | Cover::Other => {
                self.child(st, ALL, id);
                return false;
            }
        }
        let m = |i: usize| read.masks.get(i).copied().flatten();
        let all_ones = read.all_ones;
        let deeper = |x: Mask<'a>, y: Mask<'a>| {
            if y.0.starts_with(x.0) {
                Some(y.0)
            } else if x.0.starts_with(y.0) {
                Some(x.0)
            } else {
                None
            }
        };
        match op {
            "s_mov" | "s_or_saveexec" if all_ones => {
                st.wide = old != ALL;
                true
            }
            "s_wqm" if m(0).is_some_and(|x| x.1 && x.0 == ALL) => {
                self.set_exec(st, ALL);
                true
            }
            "s_wqm" if let Some((c, true, live)) = m(0) && c == ENTRY => {
                self.set_exec(st, WHOLE_QUADS);
                live
            }
            "s_mov" => match m(0) {
                Some(c) => self.restore(st, c, id),
                None => {
                    self.child(st, ALL, id);
                    false
                }
            },
            "s_and_saveexec" if m(0).is_some_and(|x| x.1 && old.starts_with(x.0)) => old_live,
            "s_and_saveexec" | "s_andn1_saveexec" | "s_andn1_wrexec" => {
                self.child(st, old, id);
                false
            }
            // The launched lanes are all among their whole quads.
            "s_and" if let (Some(x), Some(y)) = (m(0), m(1))
                && x.1 && y.1
                && let Some(launched) = match (x.0 == WHOLE_QUADS, y.0 == WHOLE_QUADS) {
                    (true, false) => Some(y),
                    (false, true) => Some(x),
                    _ => None,
                }.filter(|z| z.0 == ENTRY) =>
            {
                self.restore(st, launched, id)
            }
            "s_and" => {
                match (m(0), m(1)) {
                    (Some(x), Some(y)) => match deeper(x, y) {
                        Some(d) => self.child(st, d, id),
                        None => self.child(st, x.0, id),
                    },
                    (Some(x), None) | (None, Some(x)) => self.child(st, x.0, id),
                    _ => self.child(st, ALL, id),
                }
                false
            }
            "s_andn2" | "s_andn2_saveexec" | "s_andn2_wrexec" => {
                let current = op == "s_andn2_wrexec" || m(1).is_some_and(|y| y.1 && y.0 == old);
                let parent = |x: Mask<'a>| old.split_last().is_some_and(|(_, p)| p == x.0);
                match m(0) {
                    // The saved lanes that EXEC is not, with EXEC exactly one level below them:
                    // the else side, held by the level before the last until now.
                    Some(x) if op != "s_andn2_saveexec" && x.1 && current && parent(x) => {
                        for l in st.v.values_mut() {
                            l.swap_last();
                        }
                        st.exec = self.extended(x.0, id);
                    }
                    Some(x) => self.child(st, x.0, id),
                    None => self.child(st, ALL, id),
                }
                false
            }
            "s_or" => match (m(0), m(1)) {
                (Some(x), Some(y)) if y.0.starts_with(x.0) => self.restore(st, x, id) || y.1 && y.2,
                (Some(x), Some(y)) if x.0.starts_with(y.0) => self.restore(st, y, id) || x.1 && x.2,
                _ => {
                    self.child(st, ALL, id);
                    false
                }
            },
            "s_or_saveexec" => match m(0) {
                Some(x) if old.starts_with(x.0) => self.restore(st, x, id) || old_live,
                Some(x) if x.0.starts_with(old) && x.1 => old_live,
                _ => {
                    self.child(st, ALL, id);
                    false
                }
            },
            "s_xor" => {
                match (m(0), m(1)) {
                    (Some(x), Some(y)) if x.0 != y.0 => match deeper(x, y) {
                        Some(d) => {
                            let shallow = if d == y.0 { x.0 } else { y.0 };
                            self.child(st, shallow, id)
                        }
                        None => self.child(st, ALL, id),
                    },
                    _ => self.child(st, ALL, id),
                }
                false
            }
            _ => {
                self.child(st, ALL, id);
                false
            }
        }
    }

    fn transfer(
        &self,
        st: &mut State<'a>,
        cfg: &Cfg,
        b: usize,
        end: Option<&Instruction>,
        returns: &[usize],
    ) -> Result<Vec<usize>, SpirvError> {
        let Some(inst) = end else {
            return Ok(cfg.successors(b));
        };
        let fields = inst.fields(self.wave64);
        match (inst.name(), &cfg.blocks[b].term, fields) {
            (Some("s_call_b64"), Terminator::Call { .. }, Fields::Sop { dst: Some(Operand::Scalar { code, .. }), .. }) => {
                if code >= 105 {
                    return Err(SpirvError::CodeAddress {
                        offset: inst.offset,
                        reason: format!(
                            "a call that writes its return address into s[{code}:{}], a register the analysis gives a meaning to",
                            u16::from(code) + 1
                        ),
                    });
                }
                let ret = (inst.offset + 4 * inst.words.len()) as u32;
                match self.pc_root() {
                    Some(r) => {
                        st.set_sgpr(code, Val::Lo(r, Some(ret), Some(Floor::exact(ret, inst.offset as u32))));
                        st.set_sgpr(code + 1, Val::Hi(r, Some(0), None));
                    }
                    None => {
                        st.set_sgpr(code, Val::Data);
                        st.set_sgpr(code + 1, Val::Data);
                    }
                }
                Ok(cfg.successors(b))
            }
            (Some("s_setpc_b64"), term @ (Terminator::Jump(_) | Terminator::IndirectJump { .. }), Fields::Sop { src, .. }) => {
                let to = src.first().map(|o| (Self::val(st, o, 0), Self::val(st, o, 1)));
                let exact = match to {
                    Some((Val::Lo(r, Some(t), _), Val::Hi(q, Some(0), _))) if r == q && Some(r) == self.pc_root() => Some(t as usize),
                    _ => None,
                };
                let goes = match *term {
                    Terminator::Jump(target) => vec![target],
                    _ => returns.to_vec(),
                };
                match goes.into_iter().find(|&t| exact == Some(cfg.blocks[t].offset)) {
                    Some(t) => Ok(vec![t]),
                    None => Err(SpirvError::CodeAddress {
                        offset: inst.offset,
                        reason: "an indirect jump not proven to go where the translation goes: s_setpc_b64 to an \
                                 address other than exactly a far jump's target or a call's return"
                            .to_string(),
                    }),
                }
            }
            (Some(name @ ("s_call_b64" | "s_setpc_b64")), ..) => Err(SpirvError::CodeAddress {
                offset: inst.offset,
                reason: format!("{name} moves the PC in a way the analysis does not follow"),
            }),
            _ => Ok(cfg.successors(b)),
        }
    }

    fn external_call(&self, st: &mut State<'a>, inst: &Instruction, name: &str, fields: &Fields) -> Result<(), SpirvError> {
        if name != "s_swappc_b64" {
            return Ok(());
        }
        let Fields::Sop { dst: Some(Operand::Scalar { code, .. }), src, .. } = fields else {
            return Err(SpirvError::CodeAddress { offset: inst.offset, reason: "s_swappc_b64 not decoded".to_string() });
        };
        let to = src.first().map_or(Val::Data, |o| Self::val(st, o, 0).join(Self::val(st, o, 1)));
        if to.tracked() {
            return Err(self.refuse(inst, "s_swappc_b64 jumps where the translation goes on to the next instruction, to an address built from", to));
        }
        if *code >= 105 {
            return Err(SpirvError::CodeAddress {
                offset: inst.offset,
                reason: format!(
                    "s_swappc_b64 writes its return address into s[{code}:{}], a register the analysis gives a meaning to",
                    u16::from(*code) + 1
                ),
            });
        }
        st.live = false;
        Ok(())
    }

    fn branch(&self, blk: &BasicBlock, st: &State<'a>) -> Result<(), SpirvError> {
        let Terminator::Branch { cond_op: Cond::Op(cond_op), .. } = blk.term else {
            return Ok(());
        };
        let cond = match cond_op {
            "s_cbranch_scc0" | "s_cbranch_scc1" => st.scc,
            "s_cbranch_vccz" | "s_cbranch_vccnz" => {
                let hi = if self.wave64 { st.sgpr(107) } else { Val::Data };
                if hi.tracked() { hi } else { st.sgpr(106) }
            }
            _ => return Ok(()),
        };
        if !cond.tracked() {
            return Ok(());
        }
        let at = blk.insts.last().map_or(blk.offset, |i| i.offset + 4 * i.words.len());
        Err(self.refuse_at(at, &format!("{cond_op} decided by"), cond))
    }

    fn refuse(&self, inst: &Instruction, why: &str, culprit: Val<'a>) -> SpirvError {
        self.refuse_at(inst.offset, why, culprit)
    }

    fn refuse_at(&self, offset: usize, why: &str, culprit: Val<'a>) -> SpirvError {
        let how = match culprit {
            Val::Tainted(MERGED) => " (a tracked value and another value meet at a control-flow merge)"
                .to_string(),
            Val::Tainted(IMPLICIT) => " (through SCC or VCC read as an operand)".to_string(),
            Val::Tainted(SHARED) => " (written to a wave64's shared VGPR)".to_string(),
            Val::Tainted(at) | Val::HighOnly(at) => format!(
                " (through {} at {at:#x})",
                self.names.get(&at).copied().unwrap_or("a call")
            ),
            Val::Lo(r, ..) | Val::Hi(r, ..) => format!(" (one half of an address from {})", self.name(r)),
            Val::Carry(r, ..) => format!(" (the carry of an add on {})", self.name(r)),
            Val::Packed(r, _) => format!(" (a part of the shifted address in {})", self.name(r)),
            _ => String::new(),
        };
        SpirvError::CodeAddress {
            offset,
            reason: format!("{why} {}{how}", self.origin()),
        }
    }

    fn pc_root(&self) -> Option<u8> {
        self.roots
            .iter()
            .position(|x| x.0 == Root::ProgramCounter)
            .map(|r| r as u8)
    }

    fn name(&self, r: u8) -> String {
        match self.roots.get(usize::from(r)).map(|x| x.0) {
            Some(Root::ProgramCounter) => "the program counter".to_string(),
            Some(Root::Shifted { sgpr, shift } | Root::Launch { sgpr, shift }) => {
                format!("the address in s{sgpr} << {shift}")
            }
            Some(Root::Split { lo, hi, shift, .. }) => format!("the address in s[{lo}], s[{hi}] << {shift}"),
            None => "an unknown base".to_string(),
        }
    }

    fn origin(&self) -> String {
        let names: Vec<String> = (0..self.roots.len() as u8).map(|r| self.name(r)).collect();
        names.join(" or ")
    }

    fn val(st: &State<'a>, op: &Operand, k: u8) -> Val<'a> {
        match *op {
            Operand::Scalar { code, .. } => st.sgpr(code.saturating_add(k)),
            Operand::Const(251) => {
                let hi = if st.wave64 { st.sgpr(107) } else { Val::Data };
                Val::Data.derived(IMPLICIT, st.sgpr(106)).derived(IMPLICIT, hi)
            }
            Operand::Const(253) => Val::Data.derived(IMPLICIT, st.scc),
            Operand::Const(254) => Val::Data.derived(IMPLICIT, st.sgpr(124)),
            Operand::Const(c) if k == 0 => inline_const(c).map_or(Val::Data, Val::Const),
            Operand::Const(c) => match c {
                128..=192 => Val::Const(0),
                193..=208 => Val::Const(u32::MAX),
                _ => Val::Data,
            },
            Operand::Literal(x) if k == 0 => Val::Const(x),
            Operand::Vector { reg, .. } => st.lanes_on(reg.saturating_add(k)),
            _ => Val::Data,
        }
    }

    fn val64(st: &State<'a>, op: &Operand, k: u8) -> Val<'a> {
        match *op {
            Operand::Const(c) => inline_word64(c, k).map_or_else(|| Self::val(st, op, k), Val::Const),
            _ => Self::val(st, op, k),
        }
    }

    fn crossed(st: &State<'a>, name: &str, v: &Valu) -> Option<State<'a>> {
        if v.dpp.is_none() && !name.starts_with("v_permlane") {
            return None;
        }
        let mut c = st.clone();
        for o in &v.src {
            if let Operand::Vector { reg, dwords } = *o {
                for k in 0..dwords.max(1) {
                    let r = reg.saturating_add(k);
                    let mut l = st.vgpr(r);
                    l.write_lane(None, l.any());
                    c.put_vgpr(r, l);
                }
            }
        }
        Some(c)
    }

    fn whole(st: &State<'a>, op: &Operand) -> Val<'a> {
        let n = match *op {
            Operand::Scalar { dwords, .. } | Operand::Vector { dwords, .. } => dwords.max(1),
            _ => 1,
        };
        (0..n).fold(Val::Undef, |a, k| a.join(Self::val(st, op, k)))
    }

    fn lane(&self, v: Val<'a>) -> Option<u8> {
        match v {
            Val::Const(l) => Some((l & if self.wave64 { 63 } else { 31 }) as u8),
            _ => None,
        }
    }

    fn code_site(
        &mut self,
        inst: &Instruction,
        lo: Val<'a>,
        hi: Val<'a>,
        static_offset: i64,
        reach: Option<u64>,
        writes: bool,
    ) -> Result<Option<u8>, SpirvError> {
        if !lo.tracked() && !hi.tracked() {
            return Ok(None);
        }
        let mut unbounded = false;
        let (root, lowest, highest) = match (lo, hi) {
            (Val::Lo(r, x, lf), Val::Hi(q, h, hf)) if r == q => {
                let limit = self.roots.get(usize::from(r)).and_then(|x| x.1);
                match (x, h) {
                    (Some(x), Some(0)) if limit.is_none_or(|l| (x as usize) < l) => {
                        let lowest = i64::from(x) + static_offset.min(0);
                        if lowest < 0 {
                            return Err(SpirvError::CodeAddress {
                                offset: inst.offset,
                                reason: format!(
                                    "access {} bytes before {}",
                                    -lowest,
                                    self.name(r)
                                ),
                            });
                        }
                        (r, lowest as usize, Some(x))
                    }
                    (Some(x), Some(h)) => {
                        return Err(SpirvError::CodeAddress {
                            offset: inst.offset,
                            reason: format!(
                                "address {:#x} from {} is outside its {:#x} bytes",
                                (u64::from(h) << 32) | u64::from(x),
                                self.name(r),
                                limit.unwrap_or(0)
                            ),
                        });
                    }
                    // The address's place in the program is the title's data, so no analysis can
                    // bound it. The whole program is kept: each byte of it reads as it is. What is
                    // beside the program in memory is no part of it, and reads 0.
                    _ if adrift(hf)
                        && paired(lf, anchored(hf)).is_some()
                        && self.roots.get(usize::from(r)).is_some_and(|x| x.0 == Root::ProgramCounter) =>
                    {
                        unbounded = true;
                        (r, 0, None)
                    }
                    _ => match paired(lf, hf) {
                        Some(f) if limit.is_some_and(|l| f.lowest as usize >= l) => {
                            return Err(SpirvError::CodeAddress {
                                offset: inst.offset,
                                reason: format!(
                                    "lowest address {:#x} from {} is outside its {:#x} bytes",
                                    f.lowest,
                                    self.name(r),
                                    limit.unwrap_or(0)
                                ),
                            });
                        }
                        Some(f) => {
                            let lowest = i64::from(f.lowest) + static_offset.min(0);
                            if lowest < 0 {
                                return Err(SpirvError::CodeAddress {
                                    offset: inst.offset,
                                    reason: format!("access {} bytes before {}", -lowest, self.name(r)),
                                });
                            }
                            (r, lowest as usize, f.highest)
                        }
                        // driver past 10 GB (#755 NV12b): no load of the shipped programs
                        // needs one, so one that would is refused.
                        None if self.roots.get(usize::from(r)).is_some_and(|x| x.0 == Root::ProgramCounter) => {
                            let why = match (lf, h, anchored(hf)) {
                                _ if adrift(hf) && paired(lf, anchored(hf)).is_some() => "nothing bounds its index",
                                (None, ..) => "no floor",
                                (_, _, Some(SPLIT)) => "paths that reach it with different floors meet",
                                (_, Some(0), None) => {
                                    "its low word has a floor and its high word is the program's: paths \
                                     with different addresses meet, or a carry out of the low word is dropped"
                                }
                                (Some(Floor { pair: SPLIT, .. }), ..) => "paths that reach it with different floors meet",
                                (Some(Floor { pair: NO_LANE, .. }), ..) | (_, _, Some(NO_LANE)) => {
                                    "a word of it is read out of a lane not proven the other's: \
                                     v_readfirstlane, v_readlane of a lane not known, or a wave64's \
                                     shared VGPR"
                                }
                                (Some(f), _, Some(p))
                                    if (LANE_PAIRS..PER_LANE).contains(&f.pair) || (LANE_PAIRS..PER_LANE).contains(&p) =>
                                {
                                    "its two words are read from different lanes of a vector register"
                                }
                                (_, _, Some(_)) => {
                                    "its low word moved after its high word took the carry: a carry out of \
                                     the low word is dropped"
                                }
                                _ => "its high word is not the program's with the low word's carry",
                            };
                            return Err(SpirvError::CodeAddress {
                                offset: inst.offset,
                                reason: format!("a load from the program's own code with no proven lowest address ({why})"),
                            });
                        }
                        _ => (r, 0, None),
                    },
                }
            }
            _ => {
                return Err(self.refuse(
                    inst,
                    "address built from",
                    if matches!(lo, Val::Lo(..)) { hi } else { lo },
                ));
            }
        };
        let read_only = !self.roots.get(usize::from(root)).is_some_and(|x| x.0.writable());
        if writes && read_only {
            return Err(SpirvError::CodeAddress {
                offset: inst.offset,
                reason: "write to the program's own memory".to_string(),
            });
        }
        if let Some((Root::ProgramCounter, Some(len))) = self.roots.get(usize::from(root)).copied()
            && !unbounded
        {
            let end = highest.zip(reach).map(|(h, n)| u64::from(h) + n);
            if end.is_none_or(|end| end > len as u64) {
                let what = match (highest, reach) {
                    (None, _) => "its highest address is not proven".to_string(),
                    (_, None) => "an offset it adds is not bounded".to_string(),
                    (Some(h), Some(n)) => format!("it may read up to byte {:#x} of {len:#x}", u64::from(h) + n),
                };
                return Err(SpirvError::CodeAddress {
                    offset: inst.offset,
                    reason: format!("a load from the program's own code that may read past the end of the code ({what})"),
                });
            }
        }
        let e = self.sites.entry(inst.offset).or_insert(Site { root, lowest, unbounded });
        e.lowest = e.lowest.min(lowest);
        e.unbounded |= unbounded;
        Ok(Some(root))
    }

    fn not_shared(&self, inst: &Instruction, op: &Operand) -> Result<(), SpirvError> {
        let shared = match *op {
            Operand::Vector { reg, dwords } => self.wave64 && u16::from(reg) + u16::from(dwords.max(1)) > self.shared_from,
            _ => false,
        };
        if shared {
            return Err(SpirvError::CodeAddress {
                offset: inst.offset,
                reason: "a load from the program's own code by an address or offset in a wave64's shared VGPR".to_string(),
            });
        }
        Ok(())
    }

    fn stored(&self, inst: &Instruction, root: Option<u8>, v: Val<'a>) -> Result<(), SpirvError> {
        let addresses = root
            .and_then(|r| self.roots.get(usize::from(r)))
            .is_some_and(|x| x.0.stores_addresses());
        if addresses {
            return Ok(());
        }
        self.check(inst, "stored to memory: a value built from", v)
    }

    fn widened_pair(&self, st: &State<'a>, v: &Valu) -> Option<u8> {
        let by = v.src.first().map(|o| Self::val(st, o, 0))?;
        let pair = v.src.get(1)?;
        self.widen(Self::val(st, pair, 0), Self::val(st, pair, 1), by)
    }

    fn descriptor_root(&self, inst: &Instruction, r: u8) -> Result<(), SpirvError> {
        if matches!(self.roots.get(usize::from(r)), Some((Root::ProgramCounter, _))) {
            return Ok(());
        }
        Err(SpirvError::CodeAddress {
            offset: inst.offset,
            reason: format!("buffer descriptor built from {}", self.name(r)),
        })
    }

    fn descriptor_words(&self, inst: &Instruction, st: &State<'a>, rsrc: &Operand) -> Result<(), SpirvError> {
        for w in 2..4 {
            self.check(inst, "buffer size or format built from", Self::val(st, rsrc, w))?;
        }
        Ok(())
    }

    fn widen(&self, lo: Val<'a>, hi: Val<'a>, by: Val<'a>) -> Option<u8> {
        let r = match lo {
            Val::Packed(r, false) => r,
            _ => return None,
        };
        let root = self.roots.get(usize::from(r))?.0;
        root.widened(lo, hi, by, r).then_some(r)
    }

    fn high_kept(&self, a: Val<'a>, b: Val<'a>) -> Option<Val<'a>> {
        let (Val::Packed(r, true), Val::Const(m)) = (a, b) else {
            return None;
        };
        let Some((Root::Split { bits, .. }, _)) = self.roots.get(usize::from(r)) else {
            return None;
        };
        let need = (1u32 << bits) - 1;
        (m & need == need).then_some(a)
    }

    fn check(&self, inst: &Instruction, why: &str, v: Val<'a>) -> Result<(), SpirvError> {
        if self.record && v.tracked() {
            return Err(self.refuse(inst, why, v));
        }
        Ok(())
    }

    fn step(&mut self, st: &mut State<'a>, inst: &Instruction) -> Result<(), SpirvError> {
        if let Some(bounds) = self.counters.get(&inst.offset) {
            for &(r, most) in &bounds.fixed {
                st.bound(r, most);
            }
            if let Some(prefix) = &bounds.prefix
                && let Some(pc) = self.pc_root()
                && let Some(ceiling) = prefix.ceiling(st, self.code, pc)
            {
                st.bound(prefix.sum, ceiling);
            }
        }
        let name = inst.name().unwrap_or("");
        let fields = inst.fields(self.wave64);
        if name == "s_swappc_b64" {
            self.materialize(st);
        }
        self.external_call(st, inst, name, &fields)?;
        let exec_fields = fields.clone();
        let writes_exec = writes_exec(name, &fields, self.wave64);
        let at = inst.offset as u32;
        st.exec_from = Val::Undef;
        let read = if writes_exec { self.exec_read(st, at, name, &fields) } else { ExecRead::default() };
        let keeps = keeps_part(name, &fields);
        match fields {
            Fields::Sop { dst, src, imm } => {
                if name == "s_setreg_b32" {
                    self.check(inst, "the MODE register written from", src.first().map_or(Val::Data, |o| Self::whole(st, o)))?;
                }
                self.salu(st, inst, name, dst, &src, imm);
            }
            Fields::Sopp { .. } => {
                if matches!(name, "s_sendmsg" | "s_sendmsghalt") {
                    self.check(inst, "message sent with M0 built from", st.sgpr(124))?;
                }
            }
            Fields::Smem {
                data,
                base,
                offset,
                soffset,
                ..
            } => self.smem(st, inst, name, data, base, offset, soffset)?,
            Fields::Valu(v) => self.valu(st, inst, name, &v, keeps),
            Fields::Vintrp { dst, src, .. } => {
                let mut from = Val::Data.derived(at, Self::whole(st, &src)).derived(at, st.sgpr(124));
                if name == "v_interp_p2_f32" || keeps {
                    from = from.derived(at, Self::whole(st, &dst));
                }
                Self::write(st, dst, from);
            }
            Fields::Ds { dst, addr, data, .. } => {
                if let Some(a) = addr {
                    self.check(inst, "LDS address built from", Self::whole(st, &a))?;
                }
                for d in &data {
                    self.check(inst, "stored to memory: a value built from", Self::whole(st, d))?;
                }
                if let Some(d) = dst {
                    Self::write_data(st, at, d, keeps);
                }
            }
            Fields::Buffer {
                data,
                addr,
                rsrc,
                soffset,
                offset,
                offen,
                idxen,
                format,
                lds,
                ..
            } => {
                if lds {
                    self.check(inst, "LDS address built from", st.sgpr(124))?;
                }
                self.buffer(st, inst, name, data, addr, rsrc, soffset, (offset, offen, idxen, format.is_some()))?;
                let (written, kept) = loaded(name, &exec_fields);
                if let Some(d) = written {
                    // A UNORM typed load returns each component in [0, 1], a missing one 0 or 1,
                    // never NaN.
                    let unorm = name.starts_with("tbuffer_load_format")
                        && !name.contains("d16")
                        && format.is_some_and(crate::gfx10::sp3::buffer_format_is_unorm);
                    let val = if unorm { range(0.0, 1.0) } else { Val::Data };
                    Self::write_loaded(st, at, d, keeps, val);
                }
                if let Some(d) = kept {
                    Self::keep(st, d);
                }
            }
            Fields::Image {
                data,
                addr,
                rsrc,
                sampler,
                ..
            } => {
                self.check(inst, "image descriptor built from", Self::whole(st, &rsrc))?;
                if let Some(s) = sampler {
                    self.check(inst, "sampler descriptor built from", Self::whole(st, &s))?;
                }
                for a in &addr {
                    self.check(inst, "image address built from", Self::whole(st, a))?;
                }
                if name.contains("_store") || name.contains("_atomic") {
                    self.check(inst, "stored to memory: a value built from", Self::whole(st, &data))?;
                }
                let (written, kept) = loaded(name, &exec_fields);
                if let Some(d) = written {
                    Self::write_data(st, at, d, keeps);
                }
                if let Some(d) = kept {
                    Self::keep(st, d);
                }
            }
            Fields::Flat {
                dst,
                addr,
                data,
                saddr,
                offset,
                lds,
                ..
            } => {
                if lds {
                    self.check(inst, "LDS address built from", st.sgpr(124))?;
                }
                self.flat(st, inst, name, inst.encoding, dst, addr, data, saddr, offset, keeps)?;
            }
            Fields::Exp { src, .. } => {
                for s in src.iter().flatten() {
                    self.check(inst, "exported: a value built from", Self::whole(st, s))?;
                }
            }
        }
        if writes_exec {
            self.exec_write(st, inst, name, &exec_fields, &read)?;
        }
        Ok(())
    }

    fn write(st: &mut State<'a>, op: Operand, v: Val<'a>) {
        match op {
            Operand::Vector { reg, dwords } => {
                for k in 0..dwords.max(1) {
                    st.write_vgpr(reg.saturating_add(k), v);
                }
            }
            Operand::Scalar { code, dwords } => {
                for k in 0..dwords.max(1) {
                    st.set_sgpr(code.saturating_add(k), v);
                }
            }
            _ => {}
        }
    }

    fn write_data(st: &mut State<'a>, at: u32, op: Operand, keeps: bool) {
        Self::write_loaded(st, at, op, keeps, Val::Data);
    }

    fn write_loaded(st: &mut State<'a>, at: u32, op: Operand, keeps: bool, val: Val<'a>) {
        match op {
            Operand::Vector { reg, dwords } if keeps => {
                for k in 0..dwords.max(1) {
                    let r = reg.saturating_add(k);
                    let old = st.vgpr(r).any();
                    st.write_vgpr(r, val.derived(at, old));
                }
            }
            _ => Self::write(st, op, val),
        }
    }

    fn salu(
        &mut self,
        st: &mut State<'a>,
        inst: &Instruction,
        name: &str,
        dst: Option<Operand>,
        src: &[Operand],
        imm: Option<u16>,
    ) {
        let at = inst.offset as u32;
        let s = |i: usize, k: u8| {
            src.get(i).map_or(Val::Data, |op| match (name, i, op) {
                ("s_mov_b64" | "s_cmov_b64" | "s_cselect_b64", ..) | ("s_lshl_b64", 0, _) => Self::val64(st, op, k),
                ("s_lshl_b64", _, Operand::Const(240..=248)) => Val::Data,
                _ => Self::val(st, op, k),
            })
        };
        let (dcode, dwords) = match dst {
            Some(Operand::Scalar { code, dwords }) => (Some(code), dwords.max(1)),
            _ => (None, 0),
        };
        let old = |k: u8| dcode.map_or(Val::Data, |c| st.sgpr(c.saturating_add(k)));
        let kimm = imm.map_or(Val::Data, |i| Val::Const(i as i16 as i32 as u32));
        let mut scc = src.iter().fold(Val::Data, |a, op| a.derived(at, Self::whole(st, op)));
        let cond = st.scc;
        if let Some(sw) = self.swaps.get(&inst.offset).copied() {
            st.scc = (0..sw.dwords).fold(Val::Data, |a, k| a.derived(at, st.sgpr(sw.x + k)).derived(at, st.sgpr(sw.y + k)));
            let read = |r: u8| (0..sw.dwords).map(|k| st.sgpr(r + k)).collect::<Vec<Val<'a>>>();
            let (target, vals) = match sw.step {
                1 => {
                    let mut both = read(sw.x);
                    both.extend(read(sw.y));
                    // A compare's bound is unlinked from the live registers when a VGPR it
                    // ranged is written. The saved copy is out of that write's reach.
                    if !sw.scalar_between {
                        for v in both.iter_mut().filter(|v| matches!(v, Val::Test(..))) {
                            *v = Val::Data;
                        }
                    }
                    self.swapped.insert(sw.first, both);
                    let mixed = (0..sw.dwords)
                        .map(|k| st.sgpr(sw.x + k).derived(at, st.sgpr(sw.y + k)))
                        .collect();
                    (sw.x, mixed)
                }
                step => {
                    let saved = self.swapped.get(&sw.first).cloned().unwrap_or_default();
                    let n = usize::from(sw.dwords);
                    let vals = if step == 2 { saved.get(..n) } else { saved.get(n..) };
                    match vals {
                        Some(v) if v.len() == n => (if step == 2 { sw.y } else { sw.x }, v.to_vec()),
                        _ => {
                            let r = if step == 2 { sw.y } else { sw.x };
                            (r, vec![Val::Tainted(at); n])
                        }
                    }
                }
            };
            for (k, v) in vals.into_iter().enumerate() {
                st.set_sgpr(target + k as u8, v);
            }
            return;
        }
        let out: Vec<Val<'a>> = match name {
            "s_getpc_b64" | "s_swappc_b64" => match self.pc_root() {
                Some(r) => {
                    let pc = inst.offset as u32 + 4;
                    vec![Val::Lo(r, Some(pc), Some(Floor::exact(pc, at))), Val::Hi(r, Some(0), None)]
                }
                None => vec![Val::Data, Val::Data],
            },
            "s_mov_b32" => vec![s(0, 0)],
            "s_mov_b64" => vec![s(0, 0), s(0, 1)],
            "s_and_b32" if self.high_kept(s(0, 0), s(1, 0)).or(self.high_kept(s(1, 0), s(0, 0))).is_some() => {
                vec![self.high_kept(s(0, 0), s(1, 0)).or(self.high_kept(s(1, 0), s(0, 0))).unwrap_or(Val::Data)]
            }
            "s_lshl_b64" if self.widen(s(0, 0), s(0, 1), s(1, 0)).is_some() => {
                let r = self.widen(s(0, 0), s(0, 1), s(1, 0)).unwrap_or(0);
                vec![Val::Lo(r, Some(0), Some(Floor::exact(0, at))), Val::Hi(r, Some(0), None)]
            }
            n if src.iter().all(|o| !Self::whole(st, o).tracked()) && Self::sbounded(n, &s).is_some() => {
                Self::sbounded(n, &s).unwrap_or_default()
            }
            "s_and_b32" | "s_and_b64" if let Some(words) = self.and_tests(&s, dwords) => words,
            // Bitwise operations cannot carry between words. SCC still depends on both.
            "s_and_b64" | "s_or_b64" => (0..2).map(|k| s(0, k).derived(at, s(1, k))).collect(),
            "s_movk_i32" => vec![kimm],
            "s_cmov_b32" => vec![old(0).join(s(0, 0)).decided(at, cond)],
            "s_cmov_b64" => vec![old(0).join(s(0, 0)).decided(at, cond), old(1).join(s(0, 1)).decided(at, cond)],
            "s_cmovk_i32" => vec![old(0).join(kimm).decided(at, cond)],
            "s_cselect_b32" => vec![s(0, 0).join(s(1, 0)).decided(at, cond)],
            "s_cselect_b64" => vec![s(0, 0).join(s(1, 0)).decided(at, cond), s(0, 1).join(s(1, 1)).decided(at, cond)],
            "s_add_u32" | "s_sub_u32" => {
                let kind = if name == "s_add_u32" { Sum::Add } else { Sum::Sub };
                let (v, c) = self.sum(at, kind, s(0, 0), s(1, 0), None, false);
                scc = c;
                vec![v]
            }
            "s_add_i32" | "s_sub_i32" => {
                let kind = if name == "s_add_i32" { Sum::Add } else { Sum::Sub };
                let (v, _) = self.sum(at, kind, s(0, 0), s(1, 0), None, false);
                vec![v]
            }
            "s_addk_i32" => {
                scc = Val::Data.derived(at, old(0));
                vec![self.sum(at, Sum::Add, old(0), kimm, None, false).0]
            }
            "s_addc_u32" | "s_subb_u32" => {
                let kind = if name == "s_addc_u32" { Sum::Add } else { Sum::Sub };
                let (v, c) = self.sum(at, kind, s(0, 0), s(1, 0), Some(st.scc), false);
                scc = c;
                vec![v]
            }
            _ => {
                let mut v = src
                    .iter()
                    .fold(Val::Data, |a, op| a.derived(at, Self::whole(st, op)));
                let rmw = matches!(inst.encoding, Encoding::Sopk)
                    && !matches!(name, "s_movk_i32" | "s_getreg_b32" | "s_call_b64")
                    || name.starts_with("s_bitset");
                if rmw {
                    for k in 0..dwords {
                        v = v.derived(at, old(k));
                    }
                }
                scc = v;
                vec![v; dwords as usize]
            }
        };
        if !KEEPS_SCC.iter().any(|p| name.starts_with(p)) {
            st.scc = scc;
        }
        if let Some(c) = dcode {
            for (k, v) in out.into_iter().enumerate().take(dwords as usize) {
                st.set_sgpr(c.saturating_add(k as u8), v);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn smem(
        &mut self,
        st: &mut State<'a>,
        inst: &Instruction,
        name: &str,
        data: Option<Operand>,
        base: Operand,
        offset: i32,
        soffset: Operand,
    ) -> Result<(), SpirvError> {
        let Some(d) = data else {
            return Ok(());
        };
        if matches!(name, "s_memtime" | "s_memrealtime") {
            Self::write(st, d, Val::Data);
            return Ok(());
        }
        let writes = name.contains("_store_") || name.contains("_atomic_");
        if self.record {
            self.check(inst, "memory offset built from", Self::val(st, &soffset, 0))?;
            let buffer = name.starts_with("s_buffer_");
            let lowest = if buffer {
                0
            } else if name.starts_with("s_load_dword") {
                i64::from(offset & !3)
            } else {
                i64::from(offset)
            };
            let dwords = match d {
                Operand::Scalar { dwords, .. } => u64::from(dwords.max(1)),
                _ => 16,
            };
            let ahead = if buffer {
                i64::from(offset as u32 & !3)
            } else if name.starts_with("s_load_dword") {
                i64::from(offset & !3)
            } else {
                i64::from(offset)
            };
            let mut reach = reach(&[most(Self::val(st, &soffset, 0)).map(u64::from), Some(4 * dwords)], ahead);
            if buffer && let Some(records) = most(Self::val(st, &base, 2)) {
                reach = Some(reach.map_or(u64::from(records), |r| r.min(u64::from(records))));
            }
            let root = self.code_site(inst, Self::val(st, &base, 0), Self::val(st, &base, 1), lowest, reach, writes)?;
            if buffer {
                if let Some(r) = root {
                    self.descriptor_root(inst, r)?;
                }
                self.descriptor_words(inst, st, &base)?;
            }
            if writes {
                self.stored(inst, root, Self::whole(st, &d))?;
            }
        }
        if !name.contains("_store_") {
            Self::write(st, d, Val::Data);
        }
        Ok(())
    }

    fn valu(&mut self, st: &mut State<'a>, inst: &Instruction, name: &str, v: &Valu, keeps: bool) {
        let at = inst.offset as u32;
        let crossed = Self::crossed(st, name, v);
        let rd: &State<'a> = crossed.as_ref().unwrap_or(st);
        let wide = |i: usize| i == 1 && matches!(name, "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64");
        let word = |i: usize, k: u8| {
            v.src
                .get(i)
                .map_or(Val::Data, |o| if wide(i) { Self::val64(rd, o, k) } else { Self::val(rd, o, k) })
        };
        let src = |i: usize| word(i, 0);
        let direct = v.dpp.is_none() && v.sdwa.is_none() && !v.clamp && v.omod == 0;
        let plain = direct && v.neg == 0 && v.abs == 0;
        // Absolute value is the identity on a non-negative range (up to signed zero).
        let unchanged = direct && v.neg == 0 && matches!(name, "v_sub_f32" | "v_fma_f32")
            && (0..3).all(|i| v.abs & (1 << i) == 0 || finite_span(src(i)).is_some_and(|(a, _)| a >= 0.0));
        let acc = v.dst.filter(|_| accumulates(name));
        let implicit = implicit_reads(name, v, self.wave64);
        let generic = |st: &State<'a>| {
            let sources = v.src.iter().fold(Val::Data, |a, o| a.derived(at, Self::whole(rd, o)));
            acc.iter().chain(&implicit).fold(sources, |a, o| a.derived(at, Self::whole(st, o)))
        };
        let relative = |st: &State<'a>| st.v.values().fold(Val::Data.derived(at, st.sgpr(124)), |a, l| a.derived(at, l.any()));
        let (result, carry): (Vec<Val<'a>>, Val<'a>) = match name {
            "v_writelane_b32" => {
                if let Some(Operand::Vector { reg, .. }) = v.dst {
                    let sel = v.src.get(1).map_or(Val::Data, |o| Self::val(st, o, 0));
                    if sel.tracked() {
                        let mut l = st.vgpr(reg);
                        l.write_lane(None, src(0).derived(at, sel));
                        st.put_vgpr(reg, l);
                        return;
                    }
                    let lane = v.src.get(1).and_then(|o| self.lane(Self::val(st, o, 0)));
                    let mut l = st.vgpr(reg);
                    if self.wave64
                        && u16::from(reg) >= self.shared_from
                        && let Some(i) = lane
                    {
                        l.write_lane(Some(i ^ 32), src(0));
                    }
                    l.write_lane(lane, src(0));
                    st.put_vgpr(reg, l);
                }
                return;
            }
            "v_readlane_b32" => {
                let val = match v.src.first() {
                    Some(&Operand::Vector { reg, .. }) => {
                        let l = st.vgpr(reg);
                        match v.src.get(1).and_then(|o| self.lane(Self::val(st, o, 0))) {
                            Some(i) => self.read_out(l.lane(i), Some(u32::from(i))),
                            None => self.read_out(l.any(), None),
                        }
                    }
                    _ => src(0),
                };
                (vec![val.decided(at, src(1))], Val::Data)
            }
            "v_readfirstlane_b32" => match v.src.first() {
                Some(&Operand::Vector { reg, .. }) => {
                    let first = if st.live {
                        src(0)
                    } else {
                        src(0).join(st.vgpr(reg).lane(0))
                    };
                    (vec![self.read_out(first, self.first_lanes.get(&inst.offset).copied())], Val::Data)
                }
                _ => (vec![src(0)], Val::Data),
            },
            "v_movrels_b32" => (vec![generic(st).derived(at, relative(st))], Val::Data),
            "v_movreld_b32" | "v_movrelsd_b32" | "v_movrelsd_2_b32" | "v_swaprel_b32" => {
                let moved = v
                    .dst
                    .iter()
                    .fold(generic(st).derived(at, relative(st)), |a, o| a.derived(at, Self::whole(st, o)));
                for r in 0..=255u8 {
                    if moved.tracked() || st.v.contains_key(&r) {
                        let mut l = st.vgpr(r);
                        l.write_lane(None, moved);
                        st.put_vgpr(r, l);
                    }
                }
                return;
            }
            "v_swap_b32" => {
                if let (Some(Operand::Vector { reg: d, .. }), Some(&Operand::Vector { reg: s, .. })) =
                    (v.dst, v.src.first())
                {
                    let (a, b) = (st.lanes_on(d), st.lanes_on(s));
                    if self.wave64 && [d, s].iter().any(|&r| u16::from(r) >= self.shared_from) {
                        let v = self.read_out(a.join(b), None);
                        st.write_vgpr(d, v);
                        st.write_vgpr(s, v);
                    } else {
                        st.write_vgpr(d, b);
                        st.write_vgpr(s, a);
                    }
                }
                return;
            }
            "v_mov_b32" if plain => (vec![src(0)], Val::Data),
            "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16"
                if v.dpp.is_none() && v.sdwa.is_none() =>
            {
                // OP_SEL_HI selects a half operand, OP_SEL selects which half.
                let result = v.src.iter().enumerate().fold(Val::Data, |a, (i, o)| {
                    let x = Self::whole(rd, o);
                    if v.opsel_hi & !v.opsel & (1 << i) != 0 && matches!(x, Val::HighOnly(_)) {
                        a
                    } else {
                        a.derived(at, x)
                    }
                });
                (vec![result], Val::Data)
            }
            "v_lshrrev_b32" if plain && !keeps
                && let Some(Operand::Vector { reg, .. }) = v.src.get(1)
                && u16::from(*reg) < st.shared_from && !src(1).tracked()
                && let Val::Const(by @ 1..=31) = src(0) =>
            {
                let max = most(src(1)).unwrap_or(u32::MAX) >> by;
                (vec![Val::Shifted(*reg, by as u8, max)], Val::Data)
            }
            // The clamp belongs to the instruction. Include the implicit accumulator
            // in the dependency check even though the output lies in [0, 1].
            "v_fmac_f32" | "v_max_f32" if v.clamp && v.dpp.is_none() && v.sdwa.is_none() && !generic(st).tracked() => {
                (vec![range(0.0, 1.0)], Val::Data)
            }
            "v_fma_f32" if direct && v.abs == 0 && src(2) == Val::Const(1.0f32.to_bits())
                && unit_complement(src(0), src(1), v.neg) =>
            {
                (vec![range(0.0, 1.0)], Val::Data)
            }
            "v_cmp_nle_f32" if plain && src(0) == Val::Const(0)
                && finite_span(src(1)).is_some_and(|(a, _)| a >= 0.0) =>
            {
                (vec![Val::Const(0); 2], Val::Data)
            }
            n if (plain || unchanged) && v.src.iter().all(|o| !Self::whole(st, o).tracked()) && Self::bounded(n, &word).is_some() => {
                (Self::bounded(n, &word).unwrap_or_default(), Val::Data)
            }
            "v_lshlrev_b64" if plain && self.widened_pair(st, v).is_some() => {
                let r = self.widened_pair(st, v).unwrap_or(0);
                (vec![Val::Lo(r, Some(0), Some(Floor::exact(0, at | PER_LANE))), Val::Hi(r, Some(0), None)], Val::Data)
            }
            n if let Some(conditions) = self.compare_test(rd, n, v) => {
                (vec![Val::Test(conditions, 0), Val::Test(conditions, 1)], Val::Data)
            }
            "v_mul_f32" | "v_mul_legacy_f32" if plain && !keeps && Self::scaled(rd, v).is_some() => {
                (vec![Self::scaled(rd, v).unwrap_or(Val::Data)], Val::Data)
            }
            "v_cndmask_b32" => {
                let selector = v.src.get(2).or_else(|| implicit.first());
                let zero = selector.is_some_and(|o| (0..self.exec_words()).all(|i| Self::val(st, o, i) == Val::Const(0)));
                let r = if plain && zero && !src(1).tracked() {
                    src(0)
                } else if plain {
                    src(0).join(src(1))
                } else {
                    src(0).derived(at, src(1))
                };
                let mask = selector.map_or(Val::Data, |o| Self::whole(st, o));
                (vec![r.decided(at, mask)], Val::Data)
            }
            "v_add_co_u32" | "v_sub_co_u32" | "v_subrev_co_u32" if plain => {
                let (r, c) = self.sum(at, sum_kind(name), src(0), src(1), None, true);
                (vec![r], c)
            }
            "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32" if plain => {
                let cin = self.carry_mask(st, v.src.get(2));
                let (r, c) = self.sum(at, sum_kind(name), src(0), src(1), Some(cin), true);
                (vec![r], c)
            }
            "v_add_nc_u32" | "v_add_u32" | "v_sub_nc_u32" | "v_sub_u32" | "v_subrev_nc_u32"
            | "v_subrev_u32"
                if plain =>
            {
                (vec![self.sum(at, sum_kind(name), src(0), src(1), None, true).0], Val::Data)
            }
            "v_add3_u32" if plain => {
                let ab = self.sum(at, Sum::Add, src(0), src(1), None, true).0;
                (vec![self.sum(at, Sum::Add, ab, src(2), None, true).0], Val::Data)
            }
            "v_lshl_add_u32" | "v_mad_u32_u24" | "v_mad_i32_i24" | "v_mad_u32_u16"
            | "v_mad_i32_i16" | "v_mul_lo_u32"
                if plain && v.src.len() == 3 =>
            {
                let product = src(0).derived(at, src(1));
                (vec![self.sum(at, Sum::Add, product, src(2), None, true).0], Val::Data)
            }
            "v_mad_u64_u32" if plain => {
                let product = src(0).derived(at, src(1));
                let addend = v.src.get(2);
                let lo = addend.map_or(Val::Data, |o| Self::val(st, o, 0));
                let hi = addend.map_or(Val::Data, |o| Self::val(st, o, 1));
                let r = match (product, lo, hi) {
                    (Val::Data | Val::Const(_), Val::Lo(r, x, lf), Val::Hi(q, h, hf)) if r == q => {
                        let lowest = match (x, h) {
                            (Some(x), Some(0)) => Some(x),
                            _ => paired(lf, hf).map(|f| f.lowest),
                        };
                        let floor = lowest.map(|lowest| Floor { aligned: false, lowest, highest: None, pair: at | PER_LANE });
                        vec![Val::Lo(r, None, floor), Val::Hi(r, None, floor.map(|f| f.pair))]
                    }
                    _ => {
                        let t = product.derived(at, lo).derived(at, hi);
                        vec![t, t]
                    }
                };
                let c = if r[0].tracked() { Val::Tainted(at) } else { Val::Data };
                (r, c)
            }
            _ => {
                let g = generic(st);
                (vec![g; 4], g)
            }
        };
        let cross = v.dpp.is_some() || name.starts_with("v_permlane");
        let result: Vec<Val<'a>> = match v.dst {
            Some(Operand::Vector { reg, dwords }) if keeps => {
                let lanes = |o: &Operand| match *o {
                    Operand::Vector { reg, dwords } => {
                        (0..dwords.max(1)).fold(Val::Undef, |a, k| a.join(st.vgpr(reg.saturating_add(k)).any()))
                    }
                    _ => Self::whole(st, o),
                };
                let read = if cross { v.src.iter().fold(Val::Data, |a, o| a.derived(at, lanes(o))) } else { Val::Data };
                (0..dwords.max(1))
                    .map(|k| {
                        let val = result.get(k as usize).copied().unwrap_or(result[0]);
                        let old = st.vgpr(reg.saturating_add(k)).any();
                        if name == "v_fma_f16" && v.opsel & 8 == 0 && v.sdwa.is_none()
                            && !cross && !val.tracked() && old.tracked()
                        {
                            Val::HighOnly(at)
                        } else if read.tracked() || old.tracked() {
                            val.derived(at, read).derived(at, old)
                        } else {
                            val
                        }
                    })
                    .collect()
            }
            _ => result,
        };
        if let Some(d) = v.dst.filter(|_| !name.starts_with("v_cmpx")) {
            match d {
                Operand::Vector { reg, dwords } => {
                    for k in 0..dwords.max(1) {
                        let val = result.get(k as usize).copied().unwrap_or(result[0]);
                        st.write_vgpr(reg.saturating_add(k), val);
                    }
                }
                Operand::Scalar { code, dwords } => {
                    for k in 0..dwords.max(1) {
                        let val = result.get(k as usize).copied().unwrap_or(result[0]);
                        st.set_sgpr(code.saturating_add(k), val);
                    }
                }
                _ => {}
            }
        }
        match (v.carry, carry) {
            (Some(Operand::Scalar { code, dwords }), Val::Carry(r, x, l, _)) => {
                let x = x.filter(|&set| !set || st.wide || st.exec.len() == 1);
                for k in 0..dwords.max(1) {
                    st.set_sgpr(code.saturating_add(k), Val::Carry(r, x, l, k));
                }
            }
            (Some(c), _) => Self::write(st, c, carry),
            (None, _) => {}
        }
    }

    /// A VGPR times a positive normal constant, into another VGPR: a link a compare on the
    /// product can narrow the factor through.
    fn scaled(st: &State<'a>, v: &Valu) -> Option<Val<'a>> {
        let (Some(Operand::Vector { reg: d, .. }), [a, b]) = (v.dst, v.src.as_slice()) else {
            return None;
        };
        let ((&Operand::Vector { reg, .. }, k) | (k, &Operand::Vector { reg, .. })) = (a, b) else {
            return None;
        };
        let Val::Const(k) = Self::val(st, k, 0) else {
            return None;
        };
        let f = f32::from_bits(k);
        let linked = reg != d && u16::from(reg) < st.shared_from && !st.lanes_on(reg).tracked();
        (f.is_normal() && f > 0.0 && linked).then_some(Val::Scaled(reg, k))
    }

    fn carry_mask(&self, st: &State<'a>, op: Option<&Operand>) -> Val<'a> {
        let Some(&Operand::Scalar { code, .. }) = op else {
            return Val::Data.join(self.carry_mask(st, Some(&Operand::Scalar { code: 106, dwords: 2 })));
        };
        (0..if self.wave64 { 2 } else { 1 })
            .map(|k| match st.sgpr(code.saturating_add(k)) {
                Val::Const(0) => Val::Const(0),
                Val::Const(u32::MAX) => Val::Const(1),
                Val::Carry(r, x, l, w) if w == k => Val::Carry(r, x, l, 0),
                Val::Carry(r, ..) => Val::Carry(r, None, None, 0),
                w if w.tracked() => w,
                _ => Val::Data,
            })
            .fold(Val::Undef, Val::join)
    }

    fn bounded(name: &str, word: &dyn Fn(usize, u8) -> Val<'a>) -> Option<Vec<Val<'a>>> {
        let src = |i: usize| word(i, 0);
        let k = |i: usize| match src(i) {
            Val::Const(c) => Some(c),
            _ => None,
        };
        let b = |i: usize| src(i).bits();
        let m = |i: usize| u64::from(most(src(i)).unwrap_or(u32::MAX));
        let ones = |n: u8| (1u64 << n) - 1;
        let low24 = |i: usize| match src(i) {
            Val::Const(c) => u64::from(c & 0xFF_FFFF),
            _ => m(i).min(0xFF_FFFF),
        };
        let shift = |i: usize| k(i).filter(|&s| s < 32);
        let max: u64 = match name {
            "v_add_nc_u32" => match (src(0), src(1)) {
                (Val::Const(u32::MAX), Val::Positive(n)) | (Val::Positive(n), Val::Const(u32::MAX)) => u64::from(n - 1),
                _ => return None,
            },
            "v_and_b32" | "v_min_u32" => m(0).min(m(1)),
            // The signed median lies between any two operands, even when
            // the third is negative. Only nonnegative bounds fit Upto.
            "v_med3_i32" | "v_med3_u32" => {
                let mut limits = (0..3).filter_map(k).filter(|&x| x <= i32::MAX as u32);
                u64::from(limits.next()?.max(limits.next()?))
            }
            "v_or_b32" | "v_xor_b32" => ones(b(0).max(b(1))),
            "v_and_or_b32" => ones(b(0).min(b(1)).max(b(2))),
            // OR is not monotone in either operand. Cover every possible set bit
            // and keep the shift wide so overflow cannot yield a smaller bound.
            "v_lshl_or_b32" => (ones(b(0)) << (k(1)? & 31)) | ones(b(2)),
            "v_lshlrev_b32" => m(1) << shift(0)?,
            "v_lshrrev_b32" => m(1) >> shift(0)?,
            "v_bfe_u32" => ones(b(0).min((k(2)? & 31) as u8)),
            "v_mul_u32_u24" => low24(0) * low24(1),
            "v_lshl_add_u32" => (m(0) << shift(1)?) + m(2),
            "v_ashrrev_i32" if k(0) == Some(31) && b(1) < 32 => return Some(vec![Val::Const(0)]),
            "v_fract_f32" => return Some(vec![Val::Real(0x3F7F_FFFF)]),
            "v_max_f32" if k(0) == Some(0) => {
                let (_, b) = finite_span(src(1))?;
                return Some(vec![range(0.0, b.max(0.0))]);
            }
            "v_sub_f32" if k(0) == Some(1.0f32.to_bits()) => {
                let (a, b) = finite_span(src(1))?;
                if a >= 0.0 && b <= 1.0 {
                    let hi = if a.is_normal() { up(1.0 - f64::from(a)) } else { 1.0 };
                    return Some(vec![range(0.0, hi)]);
                }
                return None;
            }
            "v_sqrt_f32" => {
                let (a, b) = finite_span(src(0))?;
                if a < 0.0 || b > 1.0 {
                    return None;
                }
                // sqrt is monotone on [0, 1], and the console's is exact at 1. Vulkan lets a host's be
                // a few ULP over, where 1 - sqrt(x) is negative and its own root a NaN, which no
                // range holds. The emitted load checks its offset against the code it embeds, and reads 0
                // outside that.
                let hi = if b == 1.0 { 1.0 } else { up(loose(f64::from(b).sqrt(), 1.0)) };
                return Some(vec![range(0.0, hi)]);
            }
            // Float ranges and constants: the products' extremes plus the addend's ends, moved outward
            // past any rounding mode, fused or not, with denormals flushed.
            "v_fma_f32" | "v_fmaak_f32" | "v_mul_f32" | "v_mul_legacy_f32" if (0..3).any(|i| matches!(src(i), Val::Range(..))) => {
                let span = |i: usize| {
                    let (a, b) = finite_span(src(i))?;
                    Some((loose(f64::from(a), -1.0), loose(f64::from(b), 1.0)))
                };
                let ((a0, a1), (b0, b1)) = (span(0)?, span(1)?);
                let (c0, c1) = if matches!(name, "v_fma_f32" | "v_fmaak_f32") { span(2)? } else { (0.0, 0.0) };
                let products = [a0 * b0, a0 * b1, a1 * b0, a1 * b1];
                let p0 = products.iter().copied().fold(f64::INFINITY, f64::min);
                let p1 = products.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let lo = slack(p0 + c0, p0.abs() + c0.abs(), -1.0);
                let hi = slack(p1 + c1, p1.abs() + c1.abs(), 1.0);
                return Some(vec![range(down(lo), up(hi))]);
            }
            "v_mul_f32" => {
                let (bound, k) = match (src(0), src(1)) {
                    (Val::Real(r), Val::Const(c)) | (Val::Const(c), Val::Real(r)) => (r, c),
                    _ => return None,
                };
                let k = f32::from_bits(k);
                if !(k.is_sign_positive() && k.is_finite()) {
                    return None;
                }
                let exact = f64::from(f32::from_bits(bound)) * f64::from(k);
                let mut product = exact as f32;
                if f64::from(product) < exact {
                    product = product.next_up();
                }
                return product.is_finite().then(|| vec![Val::Real(product.to_bits())]);
            }
            // Saturating: below 0 and NaN give 0, so only the top end bounds it.
            "v_cvt_u32_f32" => match src(0) {
                Val::Real(r) | Val::Range(_, r) => ones(width(f32::from_bits(r) as u32)),
                _ => return None,
            },
            "v_cvt_i32_f32" => match src(0) {
                Val::Range(a, b) => {
                    let (a, b) = floats(a, b);
                    if a > -1.0 && f64::from(b) < f64::from(1u32 << 31) {
                        return Some(vec![Val::upto(b.max(0.0) as u64)]);
                    }
                    return None;
                }
                _ => return None,
            },
            "v_lshlrev_b64" => {
                let (by, hi) = (shift(0)?, word(1, 1));
                if hi != Val::Const(0) || b(1) == 32 {
                    return None;
                }
                let n = m(1) << by;
                let lo = if by >= 2 && n < 1 << 31 { Val::DwordOffset(n as u32) } else { Val::upto(n) };
                let high = if n >> 32 == 0 { Val::Const(0) } else { Val::upto(n >> 32) };
                return Some(vec![lo, high]);
            }
            _ => return None,
        };
        if max >= 1 << 31 {
            return None;
        }
        Some(vec![Val::Upto(max as u32)])
    }

    /// A compare's lanes ANDed with anything untracked keep only lanes where it held.
    fn and_tests(&mut self, s: &dyn Fn(usize, u8) -> Val<'a>, dwords: u8) -> Option<Vec<Val<'a>>> {
        (0..dwords)
            .map(|k| match (s(0, k), s(1, k)) {
                (Val::Test(a, w), Val::Test(b, x)) if w == x => Some(Val::Test(self.both(a, b), w)),
                (Val::Test(a, w), o) | (o, Val::Test(a, w)) if !o.tracked() => Some(Val::Test(a, w)),
                // A wave32 compare writes only the low mask word, even when a
                // subsequent scalar AND operates on the full register pair.
                (a, b) if k == 1 && !self.wave64 && !a.tracked() && !b.tracked() => Some(Val::Data),
                _ => None,
            })
            .collect()
    }

    fn sbounded(name: &str, s: &dyn Fn(usize, u8) -> Val<'a>) -> Option<Vec<Val<'a>>> {
        let shift = match s(1, 0) {
            Val::Const(c) if c < 32 => Some(c),
            _ => None,
        };
        let bits = match name {
            "s_and_b32" => u32::from(s(0, 0).bits().min(s(1, 0).bits())),
            "s_or_b32" => u32::from(s(0, 0).bits().max(s(1, 0).bits())),
            "s_lshl_b32" => {
                let max = u64::from(most(s(0, 0))?).checked_shl(shift?)?;
                return (max < 1 << 31).then(|| vec![Val::upto(max)]);
            }
            "s_lshr_b32" => u32::from(s(0, 0).bits()).saturating_sub(shift?),
            "s_bfe_u32" => match s(1, 0) {
                Val::Const(c) => c >> 16 & 0x7F,
                _ => return None,
            },
            "s_ashr_i32" if shift == Some(31) && s(0, 0).bits() < 32 => return Some(vec![Val::Const(0)]),
            "s_lshl_b64" => {
                if s(0, 1) != Val::Const(0) || s(0, 0).bits() == 32 {
                    return None;
                }
                let n = u32::from(s(0, 0).bits()) + shift?;
                if n < 32 {
                    return Some(vec![Val::upto(u64::from(most(s(0, 0))?) << shift?), Val::Const(0)]);
                }
                let high = if n <= 32 { Val::Const(0) } else { Val::below((n - 32) as u8) };
                return Some(vec![Val::below(n.min(32) as u8), high]);
            }
            _ => return None,
        };
        (bits < 32).then(|| vec![Val::below(bits as u8)])
    }

    #[allow(clippy::too_many_arguments)]
    fn buffer(
        &mut self,
        st: &mut State<'a>,
        inst: &Instruction,
        name: &str,
        data: Option<Operand>,
        addr: Operand,
        rsrc: Operand,
        soffset: Operand,
        (offset, offen, idxen, format): (u16, bool, bool, bool),
    ) -> Result<(), SpirvError> {
        if name.ends_with("_inv") || name.ends_with("_wbinvl1") {
            return Ok(());
        }
        let writes = name.contains("_store_") || name.contains("_atomic_");
        if self.record {
            let bytes = match data {
                Some(Operand::Vector { dwords, .. }) if !format && !name.contains("_format_") => 4 * u64::from(dwords.max(1)),
                _ => 16,
            };
            let voffset = if offen { most(Self::val(st, &addr, u8::from(idxen))).map(u64::from) } else { Some(0) };
            let soff = most(Self::val(st, &soffset, 0)).map(u64::from);
            let mut reach = reach(&[voffset, soff, Some(bytes)], i64::from(offset));
            if let (Val::Const(w3), Some(records)) = (Self::val(st, &rsrc, 3), most(Self::val(st, &rsrc, 2)))
                && w3 >> 28 & 3 == 3
            {
                reach = Some(reach.map_or(u64::from(records), |r| r.min(u64::from(records))));
            }
            if let Some(r) = self.code_site(inst, Self::val(st, &rsrc, 0), Self::val(st, &rsrc, 1), 0, reach, writes)? {
                if offen || idxen {
                    self.not_shared(inst, &addr)?;
                }
                self.descriptor_root(inst, r)?;
            }
            self.descriptor_words(inst, st, &rsrc)?;
            self.check(inst, "buffer index or offset built from", Self::whole(st, &addr))?;
            self.check(inst, "buffer offset built from", Self::val(st, &soffset, 0))?;
            if writes && let Some(d) = data {
                self.check(inst, "stored to memory: a value built from", Self::whole(st, &d))?;
            }
        }
        Ok(())
    }

    // A second load can use the first table's contents as one-based indices.
    // Inspect every possible dword, including gaps. Unaligned loads can splice
    // adjacent words and therefore cannot use this proof.
    fn positive_table(&self, st: &State<'a>, addr: &Operand) -> Option<Val<'a>> {
        let (Val::Lo(r, _, lf), Val::Hi(q, _, hf)) = (Self::val(st, addr, 0), Self::val(st, addr, 1)) else {
            return None;
        };
        if r != q || r != self.pc_root()? {
            return None;
        }
        let f = paired(lf, hf)?;
        if !f.aligned {
            return None;
        }
        let bytes = self.code.get(f.lowest as usize..f.highest?.checked_add(4)? as usize)?;
        let mut max = 0;
        for &word in bytes.as_chunks::<4>().0 {
            let value = u32::from_le_bytes(word);
            if value == 0 || value > i32::MAX as u32 {
                return None;
            }
            max = max.max(value);
        }
        (max != 0).then_some(Val::Positive(max))
    }

    #[allow(clippy::too_many_arguments)]
    fn flat(
        &mut self,
        st: &mut State<'a>,
        inst: &Instruction,
        name: &str,
        enc: Encoding,
        dst: Option<Operand>,
        addr: Option<Operand>,
        data: Option<Operand>,
        saddr: Option<Operand>,
        offset: i16,
        keeps: bool,
    ) -> Result<(), SpirvError> {
        let writes = name.contains("_store_") || name.contains("_atomic_");
        if self.record {
            let scratch = enc == Encoding::Scratch || name.starts_with("scratch_");
            // LLVM's GFX10 decoder rejects a global SADDR of 0x7F (EXEC_HI) as an invalid
            // encoding; the interpreter adds EXEC_HI and s128 to the one VGPR offset, which the
            // lowering takes alone. Neither address is one this bounds.
            let undefined = !scratch && matches!(saddr, Some(Operand::Scalar { code: 127, .. }));
            let saddr = saddr.filter(|s| {
                !matches!(s, Operand::Scalar { code, .. } if *code == NULL || *code == 127 && scratch)
            });
            if scratch || undefined {
                let what = if scratch {
                    "scratch address built from"
                } else {
                    "address with SADDR 0x7F built from"
                };
                for a in addr.iter().chain(saddr.iter()) {
                    self.check(inst, what, Self::whole(st, a))?;
                }
                if writes && let Some(d) = data {
                    self.check(inst, "stored to memory: a value built from", Self::whole(st, &d))?;
                }
            } else {
                let mut root = None;
                let width = |o: &Option<Operand>| match *o {
                    Some(Operand::Vector { dwords, .. }) => 4 * u64::from(dwords.max(1)),
                    _ => 4,
                };
                let bytes = Some(width(&dst).max(width(&data)));
                if let Some(s) = saddr {
                    let mut voffset = Some(0);
                    if let Some(a) = addr {
                        self.check(inst, "memory offset built from", Self::whole(st, &a))?;
                        voffset = most(Self::whole(st, &a)).map(u64::from);
                    }
                    let reach = reach(&[voffset, bytes], i64::from(offset));
                    root = self.code_site(inst, Self::val(st, &s, 0), Self::val(st, &s, 1), i64::from(offset), reach, writes)?;
                } else if let Some(a) = addr {
                    let reach = reach(&[bytes], i64::from(offset));
                    root = self.code_site(inst, Self::val(st, &a, 0), Self::val(st, &a, 1), i64::from(offset), reach, writes)?;
                }
                if root.is_some()
                    && let Some(a) = addr
                {
                    self.not_shared(inst, &a)?;
                }
                if writes && let Some(d) = data {
                    self.stored(inst, root, Self::whole(st, &d))?;
                }
            }
        }
        if let Some(d) = dst {
            let val = if name == "global_load_dword" && offset == 0
                && matches!(saddr, None | Some(Operand::Scalar { code: NULL, .. }))
            {
                addr.as_ref().and_then(|a| self.positive_table(st, a)).unwrap_or(Val::Data)
            } else {
                Val::Data
            };
            Self::write_loaded(st, inst.offset as u32, d, keeps, val);
        }
        Ok(())
    }

    fn sum(
        &self,
        at: u32,
        kind: Sum,
        a: Val<'a>,
        b: Val<'a>,
        carry_in: Option<Val<'a>>,
        lanes: bool,
    ) -> (Val<'a>, Val<'a>) {
        let (p, q) = match kind {
            Sum::SubRev => (b, a),
            _ => (a, b),
        };
        let sub = kind != Sum::Add;
        let (ptr, other) = match (p, q) {
            (Val::Lo(..) | Val::Hi(..), x) if !x.tracked() => (Some(p), x),
            (x, Val::Lo(..) | Val::Hi(..)) if !sub && !x.tracked() => (Some(q), x),
            _ => (None, Val::Data),
        };
        let cin = carry_in.unwrap_or(Val::Const(0));
        let calculate = |x: Option<u64>| -> (Option<u32>, Option<bool>) {
            let (Some(x), Some(y), Some(c)) = (x, other.known(), cin.known()) else {
                return (None, None);
            };
            let r = if sub {
                x.wrapping_sub(y).wrapping_sub(c)
            } else {
                x + y + c
            };
            (Some(r as u32), Some(r >> 32 != 0))
        };
        match ptr {
            Some(Val::Lo(root, x, floor)) if !cin.tracked() => {
                let (r, c) = calculate(x.map(u64::from));
                let limit = self.roots.get(usize::from(root)).and_then(|r| r.1);
                let within = |v: u32| limit.is_some_and(|end| (v as usize) < end);
                let exact = x.is_some_and(within);
                let c = c.filter(|_| exact && r.is_some_and(within));
                let borrow = if cin == Val::Const(0) { 0 } else { cin.known().map_or(1, |c| c as u32) };
                let moved = floor.and_then(|f| match other {
                    Val::Const(k) if sub => f.lowest.checked_sub(k)?.checked_sub(borrow),
                    Val::Const(k) => f.lowest.checked_add(k),
                    _ if sub || cin != Val::Const(0) => None,
                    _ => Some(f.lowest),
                });
                let pair = match floor {
                    Some(f) if c == Some(false) => f.pair,
                    _ if lanes => at | PER_LANE,
                    _ => at,
                };
                let link = floor.zip(moved).map(|(f, _)| Link {
                    before: f.pair,
                    after: pair,
                    // From outside the root it would have needed a carry that the high word did not take.
                    exact,
                    sub,
                });
                let carry = if cin == Val::Const(0) { 0 } else { cin.known().map_or(1, |c| c as u32) };
                let raised = floor.and_then(|f| f.highest).and_then(|h| match other {
                    Val::Const(k) if sub => h.checked_sub(k),
                    Val::Const(k) => h.checked_add(k)?.checked_add(carry),
                    _ if sub || cin != Val::Const(0) => None,
                    o => h.checked_add(most(o)?),
                });
                let lowest = r.or(moved);
                let highest = r.or(raised);
                let aligned = match r {
                    Some(x) => x & 3 == 0,
                    None => floor.is_some_and(|f| f.aligned)
                        && cin == Val::Const(0)
                        && (matches!(other, Val::DwordOffset(_)) || matches!(other, Val::Const(k) if k & 3 == 0)),
                };
                (Val::Lo(root, r, lowest.map(|lowest| Floor { aligned, lowest, highest, pair })), Val::Carry(root, c, link, 0))
            }
            Some(Val::Hi(root, x, pair)) if matches!(cin, Val::Carry(q, ..) if q == root) || !cin.tracked() => {
                let (r, _) = calculate(x.map(u64::from));
                let carried = match (cin, other.known()) {
                    (Val::Carry(_, _, Some(l), _), by)
                        if l.sub == sub
                            && l.after < NO_LANE
                            && (anchored(pair) == Some(l.before) && l.before < NO_LANE || l.exact && x == Some(0)) =>
                    {
                        Some(if by == Some(0) && !adrift(pair) { l.after } else { l.after | ADRIFT })
                    }
                    (Val::Const(0), Some(0)) => pair,
                    _ => None,
                };
                (Val::Hi(root, r, carried), Val::Tainted(at))
            }
            Some(_) => (Val::Tainted(at), Val::Tainted(at)),
            None if p.tracked() || q.tracked() || cin.tracked() => (Val::Tainted(at), Val::Tainted(at)),
            None => {
                let r = match (p.known(), q.known(), cin.known()) {
                    (Some(x), Some(y), Some(c)) if carry_in.is_none() && !sub => {
                        Val::Const((x + y + c) as u32)
                    }
                    (Some(x), Some(y), Some(c)) if carry_in.is_none() => {
                        Val::Const(x.wrapping_sub(y).wrapping_sub(c) as u32)
                    }
                    _ if carry_in.is_none() && !sub => match (most(p), most(q)) {
                        (Some(a), Some(b)) => Val::upto(u64::from(a) + u64::from(b)),
                        _ => Val::Data,
                    },
                    _ => Val::Data,
                };
                (r, Val::Data)
            }
        }
    }

    fn keep(st: &mut State<'a>, op: Operand) {
        match op {
            Operand::Vector { reg, dwords } => {
                for k in 0..dwords.max(1) {
                    let r = reg.saturating_add(k);
                    if st.v.contains_key(&r) {
                        let mut l = st.vgpr(r);
                        l.write_lane(None, Val::Data);
                        st.put_vgpr(r, l);
                    }
                }
            }
            Operand::Scalar { code, dwords } => {
                for k in 0..dwords.max(1) {
                    let c = code.saturating_add(k);
                    st.set_sgpr(c, st.sgpr(c).join(Val::Data));
                }
            }
            _ => {}
        }
    }
}

fn loaded(name: &str, fields: &Fields) -> (Option<Operand>, Option<Operand>) {
    let (data, status, glc) = match *fields {
        Fields::Buffer { data: Some(d), tfe, cache, .. } => (d, tfe, cache.glc),
        Fields::Image { data, tfe, lwe, cache, .. } => (data, tfe || lwe, cache.glc),
        _ => return (None, None),
    };
    if name.contains("_store") {
        return (None, None);
    }
    if name.contains("_atomic") && !glc {
        return (None, Some(data));
    }
    match data {
        Operand::Vector { reg, dwords } if status && dwords > 1 => (
            Some(Operand::Vector { reg, dwords: dwords - 1 }),
            Some(Operand::Vector { reg: reg.saturating_add(dwords - 1), dwords: 1 }),
        ),
        Operand::Vector { reg, .. } if status => (None, Some(Operand::Vector { reg, dwords: 1 })),
        d => (Some(d), None),
    }
}

/// Whether a lane that is on may keep its old word: its row or bank is masked off, or its source lane
/// is off or out of the row and nothing asks for a 0 in its place.
fn skips_lanes(dpp: Dpp) -> bool {
    match dpp {
        Dpp::Row { row_mask, bank_mask, bound_ctrl, .. } => !bound_ctrl || row_mask != 0xF || bank_mask != 0xF,
        Dpp::Lanes { .. } => false,
    }
}

fn keeps_part(name: &str, fields: &Fields) -> bool {
    match fields {
        Fields::Valu(v) => {
            v.dpp.is_some_and(skips_lanes)
                || name.starts_with("v_permlane")
                // SDWA padding and sign extension replace every unused
                // bit. Only a partial destination with UNUSED_PRESERVE
                // takes any bits from the old word.
                || v.sdwa.is_some_and(|s| s.dst_sel != 6 && s.dst_unused == 2)
                || v.opsel & 8 != 0
                || crate::gfx10::exec::writes_half(name)
        }
        Fields::Image { d16, .. } => *d16 || name.contains("_d16"),
        _ => name.contains("_d16"),
    }
}

fn implicit_reads(name: &str, v: &Valu, wave64: bool) -> Vec<Operand> {
    let vcc = Operand::Scalar { code: 106, dwords: if wave64 { 2 } else { 1 } };
    let reads_vcc = name.starts_with("v_div_fmas")
        || name.contains("_co_ci_") && !matches!(v.src.get(2), Some(Operand::Scalar { .. }))
        || name == "v_cndmask_b32" && v.src.len() < 3;
    if reads_vcc { vec![vcc] } else { Vec::new() }
}

fn accumulates(name: &str) -> bool {
    name.starts_with("v_mac_")
        || name.starts_with("v_fmac_")
        || name.starts_with("v_pk_fmac_")
        || name.starts_with("v_dot") && name.split('_').nth(1).is_some_and(|s| s.ends_with('c'))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cover {
    Whole,
    Low,
    Other,
}

fn exec_cover(name: &str, dst: Option<Operand>, wave64: bool) -> Cover {
    let words: u8 = if wave64 { 2 } else { 1 };
    if name.contains("saveexec") || name.contains("wrexec") {
        let on_exec = match dst {
            Some(Operand::Scalar { code, dwords }) => {
                (u16::from(code)..u16::from(code) + u16::from(dwords.max(1))).any(|c| (126..126 + u16::from(words)).contains(&c))
            }
            _ => false,
        };
        return match () {
            _ if on_exec => Cover::Other,
            _ if name.ends_with("_b32") && wave64 => Cover::Low,
            _ => Cover::Whole,
        };
    }
    match dst {
        Some(Operand::Scalar { code: 126, dwords }) if dwords == words => Cover::Whole,
        Some(Operand::Scalar { code: 126, dwords: 1 }) => Cover::Low,
        _ => Cover::Other,
    }
}

fn writes_exec(name: &str, fields: &Fields, wave64: bool) -> bool {
    let exec = |op: &Operand| match *op {
        Operand::Scalar { code, dwords } => {
            (u16::from(code)..u16::from(code) + u16::from(dwords.max(1))).any(|c| c == 126 || c == 127 && wave64)
        }
        _ => false,
    };
    let dsts: Vec<&Operand> = match fields {
        Fields::Sop { dst, .. } => dst.iter().collect(),
        Fields::Smem { data, .. } if !name.contains("_store_") => data.iter().collect(),
        Fields::Smem { .. } | Fields::Sopp { .. } | Fields::Exp { .. } => Vec::new(),
        Fields::Valu(v) => v.dst.iter().chain(&v.carry).collect(),
        Fields::Vintrp { dst, .. } => vec![dst],
        Fields::Ds { dst, .. } | Fields::Flat { dst, .. } => dst.iter().collect(),
        Fields::Buffer { data, .. } => data.iter().collect(),
        Fields::Image { data, .. } => vec![data],
    };
    name.is_empty()
        || name.contains("saveexec")
        || name.contains("wrexec")
        || name.starts_with("v_cmpx")
        || dsts.into_iter().any(exec)
}

fn sum_kind(name: &str) -> Sum {
    if name.starts_with("v_subrev") {
        Sum::SubRev
    } else if name.starts_with("v_sub") || name.starts_with("s_sub") {
        Sum::Sub
    } else {
        Sum::Add
    }
}

#[cfg(test)]
mod fuzz;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gfx10::exec::{EXEC, Host, Machine, Program, Trap};

    impl From<bool> for Wave {
        fn from(wave64: bool) -> Self {
            if wave64 { Self::PossiblyPaired64 } else { Self::W32 }
        }
    }

    const S_ENDPGM: u32 = 0xBF81_0000;

    type Found = Result<(CodeReads, Vec<(usize, u8)>), SpirvError>;

    fn beside(found: Found, code: &[u8]) -> Found {
        let (reads, others) = found?;
        match (0..code.len()).find(|&at| reads.may_read_beside(at)) {
            Some(offset) => Err(SpirvError::CodeAddress {
                offset,
                reason: "a load from the program's own code with no proven lowest address (nothing bounds its index)".to_string(),
            }),
            None => Ok((reads, others)),
        }
    }

    fn bounds(cfg: &Cfg, code: &[u8], wave: impl Into<Wave>, start: impl Into<Start>, shared_from: u16, ids: &[u32], extra: &[(Root, Option<usize>)]) -> Found {
        beside(analyze_with(cfg, code, wave, start, shared_from, ids, extra), code)
    }

    fn bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn with_table(mut words: Vec<u32>, lit: usize, table: u32) -> Vec<u8> {
        words[lit] = (4 * (words.len() + 1 - lit)) as u32;
        words.extend(0..table);
        bytes(&words)
    }

    fn floor_with(code: &[u8], load: usize, wave64: bool, full: bool, shared_from: u16, ids: &[u32]) -> Result<usize, String> {
        let cfg = Cfg::build(code, wave64, 0).unwrap();
        match bounds(&cfg, code, wave64, full, shared_from, ids, &[]) {
            Ok((reads, _)) => {
                assert!(reads.reads(load), "the load reads the program's own code");
                Ok(reads.base)
            }
            Err(SpirvError::CodeAddress { offset, reason }) if offset == load => Err(reason),
            Err(e) => panic!("{e}"),
        }
    }

    fn loop_address_options() -> crate::spirv::ShaderOptions {
        crate::spirv::ShaderOptions {
            stage: crate::ShaderStage::Compute,
            wave64: false,
            workgroup_size: [1, 1, 1],
            ..Default::default()
        }
    }

    /// A program that loads a dword, a word and a byte of its own code at the program counter plus
    /// the 64-bit index in memory at `INDEX`, and stores the three at `LOADED`.
    fn unbounded_load_program() -> Vec<u8> {
        use crate::harness::asm::Arg::{Lit, S, V};
        let words = cat(&[
            vec![
                vec![0xBE82_1F00], // s_getpc_b64 s[2:3]
                op("v_mov_b32", V(0), &[Lit(INDEX as u32)]),
                op("v_mov_b32", V(1), &[k(0)]),
                vec![0xDC30_8000, 0x0C7D_0000], // global_load_dword v12, v[0:1], off
                vec![0xDC30_8004, 0x0D7D_0000], // global_load_dword v13, v[0:1], off offset:4
                add_co(15, 2, 12),
                op("v_add_co_ci_u32", V(16), &[S(3), V(13)]),
                vec![0xDC30_8000, 0x067D_000F], // global_load_dword v6, v[15:16], off
                vec![0xDC28_8000, 0x077D_000F], // global_load_ushort v7, v[15:16], off
                vec![0xDC20_8000, 0x087D_000F], // global_load_ubyte v8, v[15:16], off
                op("v_mov_b32", V(0), &[Lit(LOADED as u32)]),
                vec![0xDC70_8000, 0x007D_0600], // global_store_dword v[0:1], v6, off
                vec![0xDC70_8004, 0x007D_0700], // global_store_dword v[0:1], v7, off offset:4
                vec![0xDC70_8008, 0x007D_0800], // global_store_dword v[0:1], v8, off offset:8
                vec![S_ENDPGM],
            ],
            // The last bytes of the program, each its own value.
            vec![vec![0xA4A3_A2A1, 0xB4B3_B2B1]],
        ]);
        words.iter().flatten().flat_map(|w| w.to_le_bytes()).collect()
    }

    const INDEX: u64 = 0x3000_0000;
    const LOADED: u64 = 0x3000_0100;

    fn console(code: &[u8], index: u64) -> [u32; 3] {
        struct Memory<'a>(&'a [u8], [u8; 8]);
        impl Host for Memory<'_> {
            fn read(&mut self, addr: u64, out: &mut [u8]) -> bool {
                for (k, byte) in out.iter_mut().enumerate() {
                    let at = addr.wrapping_add(k as u64);
                    *byte = match at.checked_sub(INDEX) {
                        Some(i) if i < 8 => self.1[i as usize],
                        _ => usize::try_from(at).ok().and_then(|at| self.0.get(at)).copied().unwrap_or(0),
                    };
                }
                true
            }

            fn writable(&mut self, addr: u64, len: usize) -> bool {
                (LOADED..LOADED + 12).contains(&addr) && len == 4
            }
        }

        let program = Program::new(code, false).unwrap();
        interpret(&program, 1, 0, &mut Memory(code, index.to_le_bytes()), |ran, m| {
            ran.unwrap();
            let byte = |at: u64| m.fx.writes.get(&at).map_or(0, |w| w.0);
            std::array::from_fn(|n| u32::from_le_bytes(std::array::from_fn(|i| byte(LOADED + 4 * n as u64 + i as u64))))
        })
    }

    #[test]
    fn a_load_by_an_index_nothing_bounds_reads_each_byte_the_program_has_and_0_for_the_rest() {
        let code = unbounded_load_program();
        let module = crate::spirv::translate_gfx10_to_spirv(&code, &loop_address_options()).unwrap();
        super::super::tests::assert_spirv_valid(&module.as_bytes());
        let end = code.len() as i64;
        // Around the first and the last byte, where a load lies half inside; inside, at every
        // alignment; and far outside, where only all 64 bits of the address tell it from inside.
        let places = (-5..6).chain(end - 6..end + 5).chain([end / 2, end / 2 + 1, 1 << 32, (1 << 32) + 8, -(1 << 32), i64::MIN, i64::MAX - 3]);
        let mut inside = 0;
        for at in places {
            // The bytes the program has, independently of both interpreters.
            let byte = |k: i64| at.checked_add(k).and_then(|a| usize::try_from(a).ok()).and_then(|a| code.get(a)).copied().unwrap_or(0);
            let bytes = |n: i64| (0..n).fold(0u32, |v, k| v | u32::from(byte(k)) << (8 * k));
            let want = [bytes(4), bytes(2), bytes(1)];
            inside += u32::from(want[0] != 0);
            let index = at.wrapping_sub(4) as u64;
            assert_eq!(console(&code, index), want, "the console's interpreter at {at}");
            let mut memory = HashMap::from([(INDEX, index as u32), (INDEX + 4, (index >> 32) as u32)]);
            super::super::tests::simt::run_workgroup(&module.words, 1, &mut memory);
            let got = [LOADED, LOADED + 4, LOADED + 8].map(|a| memory[&a]);
            assert_eq!(got, want, "the translation at {at}");
        }
        assert!(inside >= 16, "{inside} places read program bytes");
    }

    fn add_co(d: u32, a: u32, b: u32) -> Vec<u32> {
        vec![0xD70F_6A00 | d, a | (256 + b) << 9]
    }

    fn interpret<R>(program: &Program, exec: u64, base: u64, host: &mut dyn Host, seen: impl FnOnce(Result<(), Trap>, &Machine<'_>) -> R) -> R {
        let mut wave = crate::gfx10::exec::Wave::new(256);
        wave.s[usize::from(EXEC)] = exec as u32;
        wave.s[usize::from(EXEC) + 1] = (exec >> 32) as u32;
        let mut machine = Machine::new(program, wave, host);
        machine.code_base = base;
        let ran = machine.run();
        seen(ran, &machine)
    }

    fn op(name: &str, dst: crate::harness::asm::Arg, src: &[crate::harness::asm::Arg]) -> Vec<u32> {
        crate::harness::asm::assemble(name, Some(dst), src, crate::harness::asm::Mods::default()).unwrap()
    }

    fn k(c: i32) -> crate::harness::asm::Arg {
        crate::harness::asm::Arg::Code(if c >= 0 { 128 + c as u16 } else { (192 - c) as u16 })
    }

    fn cat(parts: &[Vec<Vec<u32>>]) -> Vec<Vec<u32>> {
        parts.iter().flatten().cloned().collect()
    }

    fn indexed_load(index: &[Vec<u32>], data: u32) -> Result<(), String> {
        indexed_load_from(index, data, true)
    }

    fn indexed_load_from(index: &[Vec<u32>], data: u32, full: bool) -> Result<(), String> {
        use crate::harness::asm::Arg::{S, V};
        let mut words = vec![0xBE82_1F00, 0x8002_FF02, 0, 0x8203_8003];
        words.extend(index.iter().flatten());
        words.extend(op("v_mov_b32", V(13), &[k(0)]));
        words.extend(add_co(15, 2, 12));
        words.extend(op("v_add_co_ci_u32", V(16), &[S(3), V(13)]));
        let load = 4 * words.len();
        words.extend([0xDC30_8000, 0x017D_000F, S_ENDPGM]);
        floor_with(&with_table(words, 2, data), load, false, full, 256, &[]).map(|_| ())
    }

    #[test]
    fn a_bounded_index_a_loop_adds_to_settles() {
        use crate::harness::asm::Arg::{Lit, V};
        let index = vec![
            op("v_and_b32", V(12), &[Lit(60), V(5)]),
            op("v_add_nc_u32", V(12), &[k(4), V(12)]),
            vec![0xBF06_8000], // s_cmp_eq_u32 s0, 0
            vec![0xBF84_FFFD], // s_cbranch_scc0 to the v_add_nc_u32
        ];
        let (done, wait) = std::sync::mpsc::channel();
        std::thread::spawn(move || done.send(indexed_load(&index, 4100)));
        let why = wait.recv_timeout(std::time::Duration::from_secs(20)).expect("the analysis settles").unwrap_err();
        assert!(why.contains("its highest address is not proven"), "{why}");
    }
}
