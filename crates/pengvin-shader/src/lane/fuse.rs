use std::collections::BTreeMap;
use crate::lane::maps::{HashMap, HashSet};

use super::flow::{Swap, place, swap_values};
use super::graph::{Graph, NONE};
use super::ir::*;
use super::pass::{clean, needed};
use super::{Covered, LANE_SAMPLER, Literals, REFUSAL, Raised, Refused, caught, family, lower, raise_as, refuse};
use crate::spirv::{CompiledShader, ShaderOptions, ShaderStage};

pub const VERSION: u32 = 1;
pub const MOST_WORDS: usize = 64;

const NOTHING: V = V(u32::MAX);
const SLOT: i32 = 32;
const IMAGE_SLOT: u32 = 5;
const DEPTH: u32 = 12;
const ROUNDS: usize = 6;

type Seat = (u8, u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Grain {
    Word,
    Half,
    Unorm(u8),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Source {
    Part(u8),
    Zero,
    One,
    Unit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Texel {
    pub grain: Grain,
    pub sources: [Source; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Link {
    pub user: u8,
    pub offset: u32,
    pub view: u16,
    pub memory: u16,
    pub texel: Option<Texel>,
    pub extent: Option<u8>,
    pub written: bool,
}

impl Texel {
    pub fn new(grain: Grain, parts: u8, whole: bool, picks: [u8; 4]) -> Self {
        let one = if whole { Source::One } else { Source::Unit };
        let held = |part: u8| match part {
            _ if part < parts => Source::Part(part),
            3 => one,
            _ => Source::Zero,
        };
        Self {
            grain,
            sources: picks.map(|pick| match pick {
                0..=3 => held(pick),
                5 => one,
                _ => Source::Zero,
            }),
        }
    }

    pub fn of_buffer(word: u32) -> Option<Self> {
        let (grain, parts, whole) = match word >> 12 & 0x7f {
            20 | 21 => (Grain::Word, 1, true),
            22 => (Grain::Word, 1, false),
            62 | 63 => (Grain::Word, 2, true),
            64 => (Grain::Word, 2, false),
            72 | 73 => (Grain::Word, 3, true),
            74 => (Grain::Word, 3, false),
            75 | 76 => (Grain::Word, 4, true),
            77 => (Grain::Word, 4, false),
            13 => (Grain::Half, 1, false),
            29 => (Grain::Half, 2, false),
            71 => (Grain::Half, 4, false),
            1 => (Grain::Unorm(8), 1, false),
            14 => (Grain::Unorm(8), 2, false),
            56 => (Grain::Unorm(8), 4, false),
            7 => (Grain::Unorm(16), 1, false),
            23 => (Grain::Unorm(16), 2, false),
            65 => (Grain::Unorm(16), 4, false),
            _ => return None,
        };
        let picks = std::array::from_fn(|k| match word >> (3 * k) & 7 {
            1 => 5,
            pick @ 4..=7 => pick as u8 - 4,
            _ => 4,
        });
        Some(Self::new(grain, parts, whole, picks))
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Member {
    pub root: Vec<u8>,
    pub links: Vec<Link>,
    pub threads: Option<u8>,
    pub partial: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Relation {
    pub lead: u8,
    pub flat: [bool; 3],
    pub words: u8,
    pub members: Vec<Member>,
    pub lost: Vec<u16>,
}

pub struct Program<'a> {
    pub code: &'a [u8],
    pub opts: &'a ShaderOptions,
}

pub fn fuse(programs: &[Program<'_>], relation: &Relation, warps: &dyn Fn(u32, u32) -> u32) -> Result<CompiledShader, Refused> {
    let made = fused(programs, relation, warps);
    family::report(Covered::default());
    REFUSAL.set(made.as_ref().err().map(|why| why.0.clone()));
    made
}

fn fused(programs: &[Program<'_>], relation: &Relation, warps: &dyn Fn(u32, u32) -> u32) -> Result<CompiledShader, Refused> {
    let Some(first) = programs.first().map(|program| program.opts) else { return refuse("no programs to fuse") };
    if programs.len() < 2 || programs.len() != relation.members.len() || usize::from(relation.lead) >= programs.len() {
        return refuse("programs and members that do not match");
    }
    if usize::from(relation.words) > MOST_WORDS {
        return refuse("more root words than a launch carries");
    }
    for Program { opts, .. } in programs {
        if opts.stage != ShaderStage::Compute || opts.target.nvidia_sm < 75 || !super::module(opts) {
            return refuse("a program of another card or stage");
        }
        if opts.wave64 != first.wave64 || opts.float_mode != first.float_mode {
            return refuse("programs of two kinds of wave");
        }
        if opts.dispatch_rows || opts.scratch_bytes != 0 || opts.user_sgpr_base != 0 {
            return refuse("a program with a root of another form");
        }
    }
    let plain = !family::runs(first);
    match caught(|| whole(programs, relation, warps, false, plain)) {
        Err(why) if why.0 == LANE_SAMPLER => caught(|| whole(programs, relation, warps, true, plain)),
        made => made,
    }
}

fn whole(programs: &[Program<'_>], relation: &Relation, warps: &dyn Fn(u32, u32) -> u32, short: bool, plain: bool) -> Result<CompiledShader, Refused> {
    let raised = programs.iter().map(|program| raise_as(program.code, program.opts, short, plain)).collect::<Result<Vec<_>, _>>()?;
    if raised.iter().any(|raised| raised.f.size.is_some() || raised.f.joined != 0) {
        return refuse("a program rebuilt on a group of its own");
    }
    let lead = usize::from(relation.lead);
    let side = Side::of(&raised[lead].f, programs[lead].opts, relation.flat);
    let mut all = Whole::new(relation.members.len());
    let mut least = u32::MAX;
    for ((raised, program), member) in raised.iter().zip(programs).zip(&relation.members) {
        let shared = all.add(raised, program, member, &side)?;
        least = least.min(warps(registers(&raised.f), 4 * shared));
    }
    let Whole { mut f, literals, code, shared, quads, homes, door, .. } = all;
    f.end(door, End::Stop);
    f.by_slot = raised[0].f.by_slot;
    f.shared = Some(shared.saturating_sub(1));
    f = clean(f);
    let scene = Scene { side: &side, homes: &homes };
    let ties = scene.ties(&f)?;
    if !ties.is_empty() {
        scene.named(&f)?;
    }
    for tie in &ties {
        scene.forward(&mut f, tie)?;
    }
    if !ties.is_empty() {
        f = clean(f);
        scene.settle(&mut f, &ties, &relation.lost)?;
        f = clean(f);
    }
    let bytes = 4 * f.shared.unwrap_or(0);
    let mut lean = f.clone();
    for _ in 0..ROUNDS {
        if scene.share(&mut lean) == 0 {
            break;
        }
        lean = clean(lean);
    }
    if warps(registers(&lean), bytes) >= least {
        f = lean;
    } else if warps(registers(&f), bytes) < least {
        return refuse("registers that leave fewer warps resident");
    }
    let mut opts = programs[lead].opts.clone();
    opts.user_sgpr_count = relation.words;
    opts.lds_bytes = bytes;
    let shapes = raised.into_iter().next().map(|raised| raised.shapes);
    let Some(shapes) = shapes else { return refuse("no programs to fuse") };
    lower(Raised { f, literals, quads, shapes, strides: HashMap::default() }, &opts, &code, short)
}

struct Side {
    size: [u32; 3],
    group: [u32; 3],
    flat: [bool; 3],
    lanes: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Term {
    Group(u8),
    Local(u8),
    Other(V),
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Line {
    fixed: u32,
    terms: Vec<(Term, u32)>,
}

impl Line {
    fn only(term: Term) -> Self {
        Self { fixed: 0, terms: vec![(term, 1)] }
    }

    fn add(&mut self, other: &Self, by: u32) {
        self.fixed = self.fixed.wrapping_add(other.fixed.wrapping_mul(by));
        for &(term, n) in &other.terms {
            let n = n.wrapping_mul(by);
            match self.terms.binary_search_by_key(&term, |held| held.0) {
                Ok(at) => {
                    self.terms[at].1 = self.terms[at].1.wrapping_add(n);
                    if self.terms[at].1 == 0 {
                        self.terms.remove(at);
                    }
                }
                Err(at) if n != 0 => self.terms.insert(at, (term, n)),
                Err(_) => {}
            }
        }
    }

    fn of(&self, term: Term) -> u32 {
        self.terms.iter().find(|held| held.0 == term).map_or(0, |held| held.1)
    }
}

impl Side {
    fn of(f: &Func, opts: &ShaderOptions, flat: [bool; 3]) -> Self {
        Self {
            size: opts.workgroup_size.map(|n| n.max(1)),
            group: family::group(f, opts),
            flat,
            lanes: if opts.wave64 { 64 } else { 32 },
        }
    }

    fn threads(&self) -> u32 {
        self.size.iter().product()
    }

    fn step(&self, k: usize) -> Option<u32> {
        self.size[k].is_power_of_two().then(|| self.size[k].trailing_zeros())
    }

    fn field(&self, from: u32, count: Option<u32>) -> Option<u8> {
        let first = |k: usize| self.size[..k].iter().product::<u32>();
        (0..3)
            .find(|&k| {
                self.size[k] > 1
                    && 1u32.checked_shl(from) == Some(first(k))
                    && count.map_or(first(k) * self.size[k] == self.threads(), |n| 1u32.checked_shl(n) == Some(self.size[k]))
            })
            .map(|k| k as u8)
    }

    fn local(&self, f: &Func, v: V) -> Option<u8> {
        let whole = |v: V| match f.op(v) {
            Op::Input(Input::Index) => true,
            Op::Input(Input::LaneInWave) => self.threads() <= self.lanes,
            _ => false,
        };
        let of = f.args(v);
        match f.op(v) {
            Op::Input(Input::LocalId(k)) => Some(k),
            Op::Input(_) if whole(v) => self.field(0, None),
            Op::UBits if whole(of[0]) => self.field(f.constant(of[1])?, Some(f.constant(of[2])?)),
            Op::Shr if whole(of[0]) => self.field(f.constant(of[1])?, None),
            Op::And if whole(of[0]) => {
                let mask = f.constant(of[1])?;
                if mask & mask.wrapping_add(1) == 0 { self.field(0, Some(mask.count_ones())) } else { None }
            }
            _ => None,
        }
    }

    fn line(&self, f: &Func, v: V, depth: u32) -> Line {
        if let Some(bits) = f.constant(v) {
            return Line { fixed: bits, terms: Vec::new() };
        }
        if let Some(k) = self.local(f, v) {
            return Line::only(Term::Local(k));
        }
        let of = f.args(v);
        let mut out = Line::default();
        match f.op(v) {
            Op::Input(Input::GroupId(k)) => return Line::only(Term::Group(k)),
            _ if depth == 0 => return Line::only(Term::Other(v)),
            Op::IAdd => {
                out.add(&self.line(f, of[0], depth - 1), 1);
                out.add(&self.line(f, of[1], depth - 1), 1);
            }
            Op::ISub => {
                out.add(&self.line(f, of[0], depth - 1), 1);
                out.add(&self.line(f, of[1], depth - 1), u32::MAX);
            }
            Op::Or if !f.zeros(of[0], 8) & !f.zeros(of[1], 8) == 0 => {
                out.add(&self.line(f, of[0], depth - 1), 1);
                out.add(&self.line(f, of[1], depth - 1), 1);
            }
            Op::IMul if f.constant(of[1]).is_some() => {
                out.add(&self.line(f, of[0], depth - 1), f.constant(of[1]).unwrap_or(0));
            }
            Op::Shl if f.constant(of[1]).is_some_and(|n| n < 32) => {
                out.add(&self.line(f, of[0], depth - 1), 1 << f.constant(of[1]).unwrap_or(0));
            }
            _ => return Line::only(Term::Other(v)),
        }
        out
    }

    fn settled(f: &Func, v: V, depth: u32) -> bool {
        match f.op(v) {
            Op::Const(_) | Op::Push(_) | Op::Literal(_) => true,
            Op::Input(_) | Op::Undef | Op::LaneBit | Op::Interp { .. } | Op::InterpHalf { .. } => false,
            op => depth != 0 && op.pure() && f.args(v).iter().all(|&a| Self::settled(f, a, depth - 1)),
        }
    }

    fn own(&self, k: usize, line: &Line) -> bool {
        let (size, flat) = (self.size[k], self.flat[k]);
        let (group, local) = (line.of(Term::Group(k as u8)), line.of(Term::Local(k as u8)));
        line.fixed == 0
            && line.terms.iter().all(|&(term, _)| term == Term::Group(k as u8) || term == Term::Local(k as u8))
            && (group == size || flat)
            && (local == 1 || size == 1)
    }

    fn apart(&self, f: &Func, lines: &[Line], width: u32) -> bool {
        (0..3u8).all(|k| {
            let (size, flat) = (self.size[usize::from(k)], self.flat[usize::from(k)]);
            if flat && size == 1 {
                return true;
            }
            lines.iter().any(|line| {
                let group = line.of(Term::Group(k));
                let step = if size > 1 { line.of(Term::Local(k)) } else { group };
                (width..=i32::MAX as u32).contains(&step)
                    && (flat || group == step.wrapping_mul(size))
                    && line.terms.iter().all(|&(term, _)| match term {
                        Term::Group(other) => other == k || self.flat[usize::from(other)],
                        Term::Local(other) => other == k || self.size[usize::from(other)] == 1,
                        Term::Other(v) => Self::settled(f, v, 8),
                    })
            })
        })
    }
}

fn slot_of(f: &Func, v: V, depth: u32) -> Option<(V, i32)> {
    if depth == 0 {
        return None;
    }
    let of = f.args(v);
    match f.op(v) {
        Op::Part(k) => {
            let Op::Title { offset, .. } = f.op(of[0]) else { return None };
            let &[low, _] = f.args(of[0]) else { return None };
            Some((low, (offset + 4 * i32::from(k)).div_euclid(SLOT) * SLOT))
        }
        Op::IAdd => {
            let first = f.constant(of[1])?;
            if f.op(of[0]) != Op::Shr || !f.is(f.args(of[0])[1], IMAGE_SLOT) {
                return None;
            }
            Some((f.args(of[0])[0], i32::try_from(first.checked_mul(1 << IMAGE_SLOT)?).ok()?))
        }
        Op::Shr if f.is(of[1], IMAGE_SLOT) => Some((of[0], 0)),
        Op::Select => {
            let fixed = |v: V| f.constant(v).is_some() || f.undefined(v);
            match (slot_of(f, of[1], depth - 1), slot_of(f, of[2], depth - 1)) {
                (Some(a), Some(b)) => (a == b).then_some(a),
                (Some(a), None) if fixed(of[2]) => Some(a),
                (None, Some(b)) if fixed(of[1]) => Some(b),
                _ => None,
            }
        }
        Op::Own | Op::Bits | Op::And | Op::Or | Op::Shl | Op::UBits | Op::Join64 | Op::Add64 | Op::First => slot_of(f, of[0], depth - 1),
        _ => None,
    }
}

fn seat(f: &Func, v: V) -> Option<Seat> {
    let (low, offset) = slot_of(f, *f.args(v).first()?, DEPTH)?;
    let Op::Push(word) = f.op(low) else { return None };
    Some((word, u32::try_from(offset).ok()?))
}

fn free(f: &Func, v: V) -> bool {
    let mut stack = vec![v];
    let mut seen = HashSet::default();
    while let Some(v) = stack.pop() {
        if f.insts[v.0 as usize].home != NOWHERE {
            return false;
        }
        if seen.insert(v) {
            stack.extend(f.args(v).iter().copied());
        }
    }
    true
}

fn texel_parts(dim: u8) -> Option<usize> {
    use crate::spirv::indexed_abi::{SDIM_1D, SDIM_1D_ARRAY, SDIM_2D, SDIM_2D_ARRAY, SDIM_3D};
    match u32::from(dim) {
        SDIM_1D => Some(1),
        SDIM_2D | SDIM_1D_ARRAY => Some(2),
        SDIM_3D | SDIM_2D_ARRAY => Some(3),
        _ => None,
    }
}

pub(super) fn pictured(op: Op) -> Option<bool> {
    match op {
        Op::Sample(_) | Op::Fetch { .. } | Op::ImageRead { .. } | Op::ImageWrite { .. } | Op::QueryLod(_) | Op::QuerySize(_) => Some(false),
        Op::ImageAtomic { .. } => Some(true),
        _ => None,
    }
}

fn exchanges(op: Op) -> bool {
    op.lanes()
        || matches!(op, Op::Barrier | Op::Abreast | Op::LoadShared | Op::StoreShared | Op::SharedAtomic(_) | Op::Sample(Sampling { lod: Lod::Implicit | Lod::Bias, .. }) | Op::QueryLod(_))
}

#[derive(Clone, Copy)]
struct Held {
    memory: u16,
    texel: Option<Texel>,
    extent: Option<u8>,
    written: bool,
}

struct Whole {
    f: Func,
    literals: Literals,
    code: Vec<u8>,
    shared: u32,
    quads: Option<(u32, u32)>,
    homes: HashMap<Seat, Held>,
    views: HashMap<u16, Seat>,
    handles: HashMap<(Seat, bool), V>,
    door: At,
    met: bool,
    added: usize,
    count: usize,
}

impl Whole {
    fn new(count: usize) -> Self {
        let mut f = Func::default();
        let door = f.block();
        Self {
            f,
            literals: Vec::new(),
            code: Vec::new(),
            shared: 0,
            quads: None,
            homes: HashMap::default(),
            views: HashMap::default(),
            handles: HashMap::default(),
            door,
            met: false,
            added: 0,
            count,
        }
    }

    fn add(&mut self, raised: &Raised, program: &Program<'_>, member: &Member, side: &Side) -> Result<u32, Refused> {
        let old = &raised.f;
        let m = self.added;
        self.added += 1;
        if !raised.strides.is_empty() || old.paired {
            return refuse("a program with a root of another form");
        }
        let own = Side::of(old, program.opts, side.flat);
        let moved = own.size != side.size || own.group != side.group;
        if moved && raised.quads.is_some() {
            return refuse("a program that keeps to its own group");
        }
        match (self.quads, raised.quads) {
            (Some(held), Some(quads)) if held != quads => return refuse("quads of two orders"),
            (None, quads) => self.quads = quads,
            _ => {}
        }
        let g = Graph::of(old);
        let live = needed(old, &g.order);
        if old.blocks[0].preds.iter().any(|&p| g.reached(p)) {
            return refuse("a program that returns to where it begins");
        }
        let (mut uses_shared, mut meets, mut halts) = (false, false, false);
        for (inst, _) in old.insts.iter().zip(&live).filter(|&(_, &live)| live) {
            match inst.op {
                Op::Leave | Op::Demote if m + 1 != self.count => return refuse("lanes that leave before the next program"),
                Op::RayStart { .. } | Op::RayStep { .. } | Op::RayTake { .. } | Op::RayGet { .. } => return refuse("rays"),
                Op::PushAt | Op::Root { .. } => return refuse("a root read by index"),
                op if moved && exchanges(op) => return refuse("lanes that would trade with others on another grid"),
                Op::LoadShared | Op::StoreShared | Op::SharedAtomic(_) => uses_shared = true,
                Op::Meet | Op::Abreast => meets = true,
                Op::Barrier => halts = true,
                _ => {}
            }
        }
        let shared = if uses_shared { old.shared.unwrap_or(program.opts.lds_bytes / 4) } else { 0 };
        let mut to = HashMap::default();
        for link in &member.links {
            let Some(&word) = member.root.get(usize::from(link.user)) else { return refuse("a table outside the root") };
            let own = (word, link.offset);
            let home = *self.views.entry(link.view).or_insert(own);
            let held = Held { memory: link.memory, texel: link.texel, extent: link.extent, written: link.written };
            self.homes.entry(own).or_insert(held);
            self.homes.entry(home).or_insert(held);
            to.insert(own, home);
        }
        let (door, base) = (self.door, self.shared);
        self.f.blocks[door as usize].apart = Some(m);
        if self.met && meets {
            self.f.anchor(door, Op::Abreast, Ty::None, &[]);
        }
        self.met |= meets;
        let mut at = vec![NONE; old.blocks.len()];
        for &b in &g.order {
            at[b as usize] = self.f.block();
            self.f.blocks[at[b as usize] as usize].apart = Some(m);
        }
        let exit = self.f.block();
        if !self.code.len().is_multiple_of(4) {
            return refuse("a program that ends inside a word");
        }
        if self.literals.len() + raised.literals.len() > usize::from(u8::MAX) {
            return refuse("too many samplers of the programs' own");
        }
        let mut graft = Graft {
            from: old,
            into: &mut self.f,
            handles: &mut self.handles,
            memo: vec![NOTHING; old.insts.len()],
            member,
            to,
            own: &own,
            side,
            moved,
            literal: self.literals.len() as u8,
            table: (self.code.len() / 4) as u32,
            shared: base,
        };
        for &b in &g.order {
            for &p in &old.blocks[b as usize].phis {
                if live[p.0 as usize] {
                    graft.memo[p.0 as usize] = graft.into.phi(at[b as usize], old.ty(p));
                }
            }
        }
        let inside = graft.inside()?;
        if inside.is_some() && (moved || member.partial) && (meets || halts) {
            return refuse("a barrier only some threads would reach");
        }
        let entry = at[0];
        graft.into.end(door, inside.map_or(End::Jump(entry), |inside| End::If(inside, entry, exit)));
        for &b in &g.order {
            let here = at[b as usize];
            for &v in &old.blocks[b as usize].body {
                if live[v.0 as usize] {
                    graft.anchored(here, v)?;
                }
            }
            let end = match old.blocks[b as usize].end {
                End::Jump(to) => End::Jump(at[to as usize]),
                End::If(c, yes, no) => End::If(graft.map(c)?, at[yes as usize], at[no as usize]),
                End::Stop => End::Jump(exit),
                End::Open => End::Open,
            };
            graft.into.end(here, end);
        }
        let mut was = HashMap::default();
        for &b in &g.order {
            was.insert(at[b as usize], b);
        }
        for &b in &g.order {
            let phis: Vec<V> = old.blocks[b as usize].phis.iter().copied().filter(|p| live[p.0 as usize]).collect();
            if phis.is_empty() {
                continue;
            }
            let ways: Vec<Option<usize>> = graft.into.blocks[at[b as usize] as usize]
                .preds
                .iter()
                .map(|from| was.get(from).and_then(|from| old.blocks[b as usize].preds.iter().position(|p| p == from)))
                .collect();
            for p in phis {
                let mut args = Args::new();
                for way in &ways {
                    args.push(match way {
                        Some(k) => graft.map(old.args(p)[*k])?,
                        None => graft.into.undef(old.ty(p)),
                    });
                }
                let made = graft.memo[p.0 as usize];
                graft.into.insts[made.0 as usize].args = args;
            }
        }
        self.door = exit;
        self.literals.extend(raised.literals.iter().copied());
        self.code.extend_from_slice(program.code);
        self.shared += if uses_shared { shared + 1 } else { 0 };
        Ok(shared)
    }
}

struct Graft<'a> {
    from: &'a Func,
    into: &'a mut Func,
    handles: &'a mut HashMap<(Seat, bool), V>,
    memo: Vec<V>,
    member: &'a Member,
    to: HashMap<Seat, Seat>,
    own: &'a Side,
    side: &'a Side,
    moved: bool,
    literal: u8,
    table: u32,
    shared: u32,
}

impl Graft<'_> {
    fn inside(&mut self) -> Result<Option<V>, Refused> {
        let Some(first) = self.member.threads else { return Ok(None) };
        let mut inside = self.into.yes(true);
        for k in 0..3u8 {
            if self.side.flat[usize::from(k)] && self.side.size[usize::from(k)] == 1 {
                continue;
            }
            let most = self.into.u(Op::Push(first + k), &[]);
            let at = if self.moved || self.member.partial {
                self.thread(k)
            } else {
                let group = self.into.u(Op::Input(Input::GroupId(k)), &[]);
                let size = self.into.word(self.side.size[usize::from(k)]);
                self.into.u(Op::IMul, &[group, size])
            };
            let within = self.into.b(Op::UCmp(Cmp::Lt), &[at, most]);
            inside = self.into.and(inside, within);
        }
        Ok((!self.into.is(inside, 1)).then_some(inside))
    }

    fn thread(&mut self, k: u8) -> V {
        let group = self.into.u(Op::Input(Input::GroupId(k)), &[]);
        let size = self.into.word(self.side.size[usize::from(k)]);
        let first = self.into.u(Op::IMul, &[group, size]);
        if self.side.size[usize::from(k)] == 1 {
            return first;
        }
        let local = self.into.u(Op::Input(Input::LocalId(k)), &[]);
        self.into.u(Op::IAdd, &[first, local])
    }

    fn step(&self, k: u8) -> Result<u32, Refused> {
        self.own.step(usize::from(k)).ok_or(Refused("a group no shift divides".into()))
    }

    fn input(&mut self, input: Input) -> Result<Option<V>, Refused> {
        Ok(Some(match input {
            Input::GroupCount(k) if self.member.threads.is_some() => {
                let by = self.step(k)?;
                let first = self.member.threads.unwrap_or(0);
                let most = self.into.u(Op::Push(first + k), &[]);
                let (by, less) = (self.into.word(by), self.into.word((1 << by) - 1));
                let most = self.into.u(Op::IAdd, &[most, less]);
                self.into.u(Op::Shr, &[most, by])
            }
            _ if !self.moved => return Ok(None),
            Input::GroupId(k) => {
                let by = self.step(k)?;
                let (at, by) = (self.thread(k), self.into.word(by));
                self.into.u(Op::Shr, &[at, by])
            }
            Input::LocalId(k) => self.within(k)?,
            Input::Index => self.index()?,
            Input::LaneInWave if self.own.threads() <= self.own.lanes => self.index()?,
            _ => return refuse("a place in the group on another grid"),
        }))
    }

    fn within(&mut self, k: u8) -> Result<V, Refused> {
        self.step(k)?;
        let (at, mask) = (self.thread(k), self.into.word(self.own.size[usize::from(k)] - 1));
        Ok(self.into.u(Op::And, &[at, mask]))
    }

    fn index(&mut self) -> Result<V, Refused> {
        let mut index = self.into.word(0);
        let mut first = 0;
        for k in 0..3 {
            let part = self.within(k)?;
            let by = self.into.word(first);
            let part = self.into.u(Op::Shl, &[part, by]);
            index = self.into.u(Op::IAdd, &[index, part]);
            first += self.step(k)?;
        }
        Ok(index)
    }

    fn crossed(&self, v: V) -> Option<u8> {
        if !self.moved || !matches!(self.from.op(v), Op::IAdd | Op::Or) {
            return None;
        }
        let Line { fixed: 0, terms } = self.own.line(self.from, v, 3) else { return None };
        let &[(Term::Group(k), size), (Term::Local(other), 1)] = &terms[..] else { return None };
        (k == other && size == self.own.size[usize::from(k)]).then_some(k)
    }

    fn redirected(&self, op: Op, args: &[V]) -> Option<(Op, u8)> {
        let Op::Title { dwords, offset, wide } = op else { return None };
        let &[low, high] = args else { return None };
        let Op::Push(word) = self.into.op(low) else { return None };
        let slot = offset.div_euclid(SLOT) * SLOT;
        if !self.into.is(high, 0) || offset - slot + 4 * i32::from(dwords) > SLOT {
            return None;
        }
        let own = (word, u32::try_from(slot).ok()?);
        let &home = self.to.get(&own).filter(|&&home| home != own)?;
        let first = i32::try_from(home.1).ok()?;
        Some((Op::Title { dwords, offset: first + offset - slot, wide }, home.0))
    }

    fn turned(&self, op: Op) -> Result<Op, Refused> {
        Ok(match op {
            Op::Push(word) => match self.member.root.get(usize::from(word)) {
                Some(&word) => Op::Push(word),
                None => return refuse("a root word the launch does not carry"),
            },
            Op::Literal(k) => Op::Literal(k + self.literal),
            Op::Table { at, count } => Op::Table { at: at + self.table, count },
            Op::PushAt | Op::Root { .. } => return refuse("a root read by index"),
            op => op,
        })
    }

    fn map(&mut self, v: V) -> Result<V, Refused> {
        let mut stack = vec![v];
        while let Some(&top) = stack.last() {
            let k = top.0 as usize;
            if self.memo[k] != NOTHING {
                stack.pop();
                continue;
            }
            let from = self.from;
            let inst = &from.insts[k];
            if inst.home != NOWHERE {
                self.memo[k] = self.into.undef(inst.ty);
                stack.pop();
                continue;
            }
            if let Some(k) = self.crossed(top) {
                self.memo[top.0 as usize] = self.thread(k);
                stack.pop();
                continue;
            }
            if let Op::Input(input) = inst.op
                && let Some(at) = self.input(input)?
            {
                self.memo[k] = at;
                stack.pop();
                continue;
            }
            let before = stack.len();
            stack.extend(inst.args.iter().copied().filter(|a| self.memo[a.0 as usize] == NOTHING));
            if stack.len() > before {
                continue;
            }
            let mut args: Args = inst.args.iter().map(|a| self.memo[a.0 as usize]).collect();
            let mut op = self.turned(inst.op)?;
            if let Some((other, word)) = self.redirected(op, &args) {
                op = other;
                args[0] = self.into.u(Op::Push(word), &[]);
            }
            self.into.exact = inst.exact;
            self.memo[k] = self.into.pure(op, inst.ty, &args);
            self.into.exact = false;
            stack.pop();
        }
        Ok(self.memo[v.0 as usize])
    }

    fn anchored(&mut self, at: At, v: V) -> Result<(), Refused> {
        let from = self.from;
        let inst = &from.insts[v.0 as usize];
        let guard = match inst.guard {
            Some(guard) => Some(self.map(guard)?),
            None => None,
        };
        let mut args = Args::new();
        for &a in &inst.args {
            args.push(self.map(a)?);
        }
        let mut op = self.turned(inst.op)?;
        if let Some((other, word)) = self.redirected(op, &args) {
            op = other;
            args[0] = self.into.u(Op::Push(word), &[]);
        }
        if matches!(op, Op::LoadShared | Op::StoreShared | Op::SharedAtomic(_)) && self.shared != 0 {
            let first = self.into.word(self.shared);
            args[0] = self.into.u(Op::IAdd, &[args[0], first]);
        }
        if let Some(twin) = pictured(op)
            && let Some((user, offset)) = seat(from, v)
            && let Some(&word) = self.member.root.get(usize::from(user))
            && let Some(&home) = self.to.get(&(word, offset))
        {
            match self.handles.get(&(home, twin)) {
                Some(&held) => args[0] = held,
                None if free(self.into, args[0]) => {
                    self.handles.insert((home, twin), args[0]);
                }
                None => {}
            }
        }
        let made = self.into.anchor(at, op, inst.ty, &args);
        self.into.only_where(made, guard);
        self.into.insts[made.0 as usize].exact = inst.exact;
        self.memo[v.0 as usize] = made;
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Does {
    Read,
    Write,
    Turn,
}

fn does(op: Op) -> Option<Does> {
    match op {
        Op::Memory { .. } | Op::Typed { .. } | Op::Fetch { .. } | Op::ImageRead { .. } | Op::Sample(_) => Some(Does::Read),
        Op::StoreMemory { .. } | Op::StoreTyped { .. } | Op::ImageWrite { .. } => Some(Does::Write),
        Op::BufferAtomic(_) | Op::ImageAtomic { .. } => Some(Does::Turn),
        _ => None,
    }
}

#[derive(Clone, PartialEq, Eq)]
enum Place {
    Texel(Vec<Line>),
    Bytes(Line, u32),
}

#[derive(Clone)]
struct Touch {
    v: V,
    member: usize,
    does: Does,
    held: Held,
}

struct Tie {
    memory: u16,
    touches: Vec<Touch>,
}

struct Scene<'a> {
    side: &'a Side,
    homes: &'a HashMap<Seat, Held>,
}

impl Scene<'_> {
    fn touches(&self, f: &Func) -> Result<BTreeMap<u16, Vec<Touch>>, Refused> {
        let g = Graph::of(f);
        let live = needed(f, &g.order);
        let mut all: BTreeMap<u16, Vec<Touch>> = BTreeMap::new();
        for &b in &g.order {
            let block = &f.blocks[b as usize];
            for &v in block.body.iter().filter(|v| live[v.0 as usize]) {
                let Some(does) = does(f.op(v)) else { continue };
                let Some(held) = seat(f, v).and_then(|seat| self.homes.get(&seat)).copied().filter(|held| held.memory != 0) else { continue };
                let Some(member) = block.apart else { return refuse("a program with no place in the launch") };
                all.entry(held.memory).or_default().push(Touch { v, member, does, held });
            }
        }
        for (k, inst) in f.insts.iter().enumerate() {
            if live[k] && inst.home == NOWHERE && does(inst.op).is_some() && seat(f, V(k as u32)).and_then(|seat| self.homes.get(&seat)).is_some_and(|held| held.memory != 0) {
                return refuse("a read with no place of its own from what a program writes");
            }
        }
        Ok(all)
    }

    fn named(&self, f: &Func) -> Result<(), Refused> {
        let g = Graph::of(f);
        let live = needed(f, &g.order);
        for (k, inst) in f.insts.iter().enumerate().filter(|&(k, _)| live[k]) {
            let held = seat(f, V(k as u32)).and_then(|seat| self.homes.get(&seat));
            if does(inst.op).is_some() && held.is_none() {
                return refuse("memory with no name beside what one program hands to another");
            }
            if matches!(inst.op, Op::Title { .. } | Op::Block { .. }) && held.is_some_and(|held| held.memory != 0) {
                return refuse("constants another program writes");
            }
        }
        Ok(())
    }

    fn ties(&self, f: &Func) -> Result<Vec<Tie>, Refused> {
        let mut ties = Vec::new();
        for (memory, touches) in self.touches(f)? {
            let several = touches.iter().any(|touch| touch.member != touches[0].member);
            if !several || touches.iter().all(|touch| touch.does == Does::Read) {
                continue;
            }
            if touches.iter().any(|touch| touch.does == Does::Turn) {
                return refuse("a count two programs keep");
            }
            let mut spot = None;
            for touch in &touches {
                let Some(place) = self.place(f, touch.v) else { return refuse("what another program writes, read with a filter") };
                let place = match place {
                    Place::Bytes(line, _) => Place::Bytes(Line { fixed: 0, ..line }, 0),
                    place => place,
                };
                if spot.get_or_insert_with(|| place.clone()) != &place {
                    return refuse("a neighbour of what another program writes");
                }
            }
            for (k, touch) in touches.iter().enumerate().filter(|(_, touch)| touch.does == Does::Write) {
                for before in touches[..k].iter().filter(|before| before.member < touch.member) {
                    if !self.apart(f, &touches) {
                        return refuse("a place two threads of the launch may write");
                    }
                    if matches!(f.op(before.v), Op::Fetch { .. }) {
                        return refuse("a texture read before another program writes it");
                    }
                }
            }
            ties.push(Tie { memory, touches });
        }
        Ok(ties)
    }

    fn apart(&self, f: &Func, touches: &[Touch]) -> bool {
        let mut lines = Vec::new();
        let (mut least, mut most) = (u32::MAX, 0);
        for touch in touches {
            match self.place(f, touch.v) {
                Some(Place::Texel(at)) => {
                    lines = at;
                    (least, most) = (0, 1);
                }
                Some(Place::Bytes(line, bytes)) => {
                    least = least.min(line.fixed);
                    most = most.max(line.fixed.saturating_add(bytes));
                    lines = vec![line];
                }
                None => return false,
            }
        }
        most > least && self.side.apart(f, &lines, most - least)
    }

    fn index(&self, f: &Func, v: V) -> (V, Option<V>) {
        let of = f.args(v);
        if f.op(v) == Op::Select && f.is(of[2], u32::MAX) { (of[1], Some(of[0])) } else { (v, None) }
    }

    fn place(&self, f: &Func, v: V) -> Option<Place> {
        let args = f.args(v);
        let texel = |dim: u8| {
            let n = texel_parts(dim)?;
            Some(Place::Texel(args[1..1 + n].iter().map(|&at| self.side.line(f, at, DEPTH)).collect()))
        };
        match f.op(v) {
            Op::Fetch { dim, mip } => {
                if mip && !f.is(args[1 + texel_parts(dim)?], 0) {
                    return None;
                }
                texel(dim)
            }
            Op::ImageRead { dim, .. } | Op::ImageWrite { dim, .. } => texel(dim),
            Op::Typed { .. } | Op::StoreTyped { .. } => {
                let mut line = self.side.line(f, self.index(f, args[1]).0, DEPTH);
                let own = seat(f, v)?;
                line.terms.retain(|&(term, n)| {
                    !matches!(term, Term::Other(first) if n == 1 && slot_of(f, first, 1).is_some_and(|(low, offset)| f.op(low) == Op::Push(own.0) && offset as u32 == own.1))
                });
                Some(Place::Texel(vec![line]))
            }
            op @ (Op::Memory { .. } | Op::StoreMemory { .. }) => {
                let mut line = Line::default();
                let mut at = args[0];
                while f.op(at) == Op::Add64 {
                    let of = f.args(at);
                    line.add(&self.side.line(f, of[1], DEPTH), 1);
                    at = of[0];
                }
                let bytes = match op {
                    Op::Memory { dwords, .. } => 4 * u32::from(dwords),
                    Op::StoreMemory { unit: 4, .. } => 4 * (args.len() as u32 - 2),
                    _ => return None,
                };
                Some(Place::Bytes(line, bytes))
            }
            _ => None,
        }
    }

    fn kept(&self, f: &mut Func, grain: Grain, v: V) -> V {
        match grain {
            Grain::Word => v,
            Grain::Half => {
                let word = f.u(Op::ConvertHalves(false), &[v]);
                let half = f.pure(Op::HalfOf(0), Ty::Half, &[word]);
                f.cast(half, Ty::F32)
            }
            Grain::Unorm(bits) => {
                let most = ((1u32 << bits) - 1) as f32;
                let (most, less, by) = (f.float(most), f.float(-most), f.float(1.0 / most));
                let unit = f.f(Op::FSat, &[v]);
                let scaled = f.f(Op::FMul, &[unit, most]);
                let whole = f.f(Op::Round, &[scaled]);
                let near = f.f(Op::FMul, &[whole, by]);
                let left = f.f(Op::Fma, &[near, less, whole]);
                f.f(Op::Fma, &[left, by, near])
            }
        }
    }

    fn forward(&self, f: &mut Func, tie: &Tie) -> Result<(), Refused> {
        let first = |member: usize| tie.touches.iter().any(|touch| touch.does == Does::Write && touch.member < member);
        let taken: HashMap<V, &Touch> =
            tie.touches.iter().filter(|touch| touch.does == Does::Write || first(touch.member)).map(|touch| (touch.v, touch)).collect();
        if taken.values().all(|touch| touch.does == Does::Write) {
            return Ok(());
        }
        let mut cells: Vec<u32> = Vec::new();
        let mut grain = None;
        for touch in taken.values() {
            match self.place(f, touch.v) {
                Some(Place::Texel(_)) => {
                    let Some(texel) = touch.held.texel else { return refuse("a texel whose format is not known") };
                    if grain.replace(texel.grain).is_some_and(|held| held != texel.grain) {
                        return refuse("a texel read back as another format");
                    }
                    let whole = |k: usize, source: Source| match source {
                        Source::Part(part) => usize::from(part) == k,
                        _ => true,
                    };
                    if touch.does == Does::Write && !texel.sources.iter().enumerate().all(|(k, &source)| whole(k, source)) {
                        return refuse("a texel written in another order");
                    }
                    cells = vec![0, 1, 2, 3];
                }
                Some(Place::Bytes(line, bytes)) if touch.does == Does::Read => cells.extend((0..bytes / 4).map(|k| line.fixed + 4 * k)),
                Some(_) => {}
                None => return refuse("what another program writes, read with a filter"),
            }
        }
        cells.sort_unstable();
        cells.dedup();
        let ty = if grain.is_some() { Ty::F32 } else { Ty::U32 };
        let g = Graph::of(f);
        let no = f.yes(false);
        let hole = f.undef(ty);
        let mut out: Vec<Vec<(V, V)>> = vec![Vec::new(); f.blocks.len()];
        let mut joins: Vec<(At, Vec<(V, V)>)> = Vec::new();
        let mut swaps: HashMap<V, V> = HashMap::default();
        for &b in &g.order {
            let preds: Vec<At> = f.blocks[b as usize].preds.clone();
            let mut now = match preds[..] {
                [] => vec![(no, hole); cells.len()],
                [only] if g.reached(only) && g.number[only as usize] < g.number[b as usize] => out[only as usize].clone(),
                _ => {
                    let made: Vec<(V, V)> = cells.iter().map(|_| (f.phi(b, Ty::Bool), f.phi(b, ty))).collect();
                    joins.push((b, made.clone()));
                    made
                }
            };
            for v in f.blocks[b as usize].body.clone() {
                let Some(&touch) = taken.get(&v) else { continue };
                if touch.does == Does::Write {
                    self.stored(f, v, grain, &cells, &swaps, &mut now)?;
                } else {
                    self.taken(f, touch, &cells, &now, &mut swaps)?;
                }
            }
            out[b as usize] = now;
        }
        for (b, made) in joins {
            let preds = f.blocks[b as usize].preds.clone();
            for (k, (on, value)) in made.into_iter().enumerate() {
                let of = |p: &At| out[*p as usize].get(k).copied().unwrap_or((no, hole));
                f.insts[on.0 as usize].args = preds.iter().map(|p| of(p).0).collect();
                f.insts[value.0 as usize].args = preds.iter().map(|p| of(p).1).collect();
            }
        }
        swap_values(f, &swaps);
        Ok(())
    }

    fn stored(&self, f: &mut Func, v: V, grain: Option<Grain>, cells: &[u32], swaps: &HashMap<V, V>, now: &mut [(V, V)]) -> Result<(), Refused> {
        let args = Args::from_slice(f.args(v));
        let mut when = f.insts[v.0 as usize].guard.unwrap_or_else(|| f.yes(true));
        let place = self.place(f, v);
        let first = match f.op(v) {
            Op::ImageWrite { dim, .. } => 1 + texel_parts(dim).unwrap_or(0),
            Op::StoreTyped { .. } => {
                if let Some(inside) = self.index(f, args[1]).1 {
                    when = f.and(when, inside);
                }
                2
            }
            _ => {
                when = f.and(when, args[1]);
                2
            }
        };
        let mut swap = Swap::new(swaps);
        for &to in swaps.values() {
            swap.keep(to, to);
        }
        when = swap.map(f, when);
        for (&cell, slot) in cells.iter().zip(now) {
            let k = match &place {
                Some(Place::Texel(_)) => cell as usize,
                Some(Place::Bytes(line, bytes)) => {
                    let away = cell.wrapping_sub(line.fixed);
                    if !away.is_multiple_of(4) {
                        return refuse("a word written across two");
                    }
                    if away >= *bytes {
                        continue;
                    }
                    away as usize / 4
                }
                None => return refuse("a write of another form"),
            };
            let Some(&value) = args.get(first + k) else { return refuse("a write of another form") };
            let value = match grain {
                Some(grain) => {
                    let value = f.cast(value, Ty::F32);
                    let value = self.kept(f, grain, value);
                    f.insts[v.0 as usize].args[first + k] = value;
                    value
                }
                None => f.cast(value, Ty::U32),
            };
            let value = swap.map(f, value);
            let (on, held) = *slot;
            *slot = (f.or(on, when), f.select(when, value, held));
        }
        Ok(())
    }

    fn edge(&self, f: &mut Func, touch: &Touch, place: &Option<Place>, args: &[V]) -> Result<Option<V>, Refused> {
        if !matches!(f.op(touch.v), Op::Fetch { .. } | Op::ImageRead { .. }) {
            return Ok(None);
        }
        let Some(Place::Texel(lines)) = place else { return refuse("a read of another form") };
        let layer = |k: usize, line: &Line| k == 2 && line.terms.is_empty();
        let Some(word) = touch.held.extent else {
            let inside = lines.iter().enumerate().all(|(k, line)| self.side.own(k, line) || layer(k, line));
            return if inside { Ok(None) } else { refuse("a place past the edge of what another program writes") };
        };
        if lines.iter().enumerate().skip(2).any(|(k, line)| !layer(k, line)) {
            return refuse("a place past the edge of what another program writes");
        }
        let extent = f.u(Op::Push(word), &[]);
        let (low, high) = (f.word(0xffff), f.word(16));
        let most = [f.u(Op::And, &[extent, low]), f.u(Op::Shr, &[extent, high])];
        let mut inside = f.yes(true);
        for (k, most) in most.into_iter().enumerate().take(lines.len()) {
            let at = f.cast(args[1 + k], Ty::U32);
            let within = f.b(Op::UCmp(Cmp::Lt), &[at, most]);
            inside = f.and(inside, within);
        }
        Ok(Some(inside))
    }

    fn taken(&self, f: &mut Func, touch: &Touch, cells: &[u32], now: &[(V, V)], swaps: &mut HashMap<V, V>) -> Result<(), Refused> {
        let v = touch.v;
        let place = self.place(f, v);
        let args = Args::from_slice(f.args(v));
        let edge = self.edge(f, touch, &place, &args)?;
        let inside = match f.op(v) {
            Op::Memory { .. } => Some(args[1]),
            Op::Typed { .. } => self.index(f, args[1]).1,
            _ => None,
        };
        for k in 0..f.insts.len() {
            if !f.insts[k].args.contains(&v) {
                continue;
            }
            let Op::Part(part) = f.insts[k].op else { return refuse("a read kept whole") };
            let old = V(k as u32);
            let ty = f.ty(old);
            let found = match &place {
                Some(Place::Texel(_)) => {
                    let sources = touch.held.texel.map_or([Source::Zero; 4], |texel| texel.sources);
                    match sources[usize::from(part & 3)] {
                        Source::Part(part) => now.get(usize::from(part)).copied().map(|(on, value)| match edge {
                            Some(edge) => {
                                let zero = f.float_bits(0);
                                (on, f.select(edge, value, zero))
                            }
                            None => (on, value),
                        }),
                        other => {
                            let bits = match other {
                                Source::One => 1,
                                Source::Unit => 1f32.to_bits(),
                                _ => 0,
                            };
                            let value = f.float_bits(bits);
                            now.first().map(|&(on, _)| (on, value))
                        }
                    }
                }
                Some(Place::Bytes(line, _)) => cells.binary_search(&(line.fixed + 4 * u32::from(part))).ok().map(|at| now[at]),
                None => None,
            };
            let Some((on, value)) = found else { return refuse("a word no program wrote") };
            let value = f.cast(value, ty);
            let mut new = f.select(on, value, old);
            if let Some(inside) = inside {
                let zero = f.word(0);
                let zero = f.cast(zero, ty);
                new = f.select(inside, new, zero);
            }
            if new != old {
                swaps.insert(old, new);
            }
        }
        Ok(())
    }

    fn settle(&self, f: &mut Func, ties: &[Tie], lost: &[u16]) -> Result<(), Refused> {
        let left = self.touches(f)?;
        let mut unseen = HashSet::default();
        for tie in ties {
            let Some(touches) = left.get(&tie.memory) else { continue };
            for (k, touch) in touches.iter().enumerate().filter(|(_, touch)| touch.does == Does::Read) {
                if touches[..k].iter().any(|before| before.does == Does::Write && before.member < touch.member) && !self.apart(f, touches) {
                    return refuse("a place two threads of the launch may write");
                }
            }
            if lost.contains(&tie.memory) && touches.iter().all(|touch| touch.does == Does::Write) {
                unseen.extend(touches.iter().map(|touch| touch.v));
            }
        }
        if !unseen.is_empty() {
            for block in &mut f.blocks {
                block.body.retain(|v| !unseen.contains(v));
            }
        }
        Ok(())
    }

    fn quiet(&self, f: &Func, v: V) -> bool {
        let same = match f.op(v) {
            Op::Memory { coherent, .. } | Op::Typed { coherent, .. } | Op::ImageRead { coherent, .. } => !coherent,
            Op::Fetch { .. } => true,
            Op::Sample(how) => matches!(how.lod, Lod::Level | Lod::Zero | Lod::Gradients),
            _ => false,
        };
        same && seat(f, v).and_then(|seat| self.homes.get(&seat)).is_some_and(|held| held.memory == 0 && !held.written)
    }

    fn share(&self, f: &mut Func) -> usize {
        let g = Graph::of(f);
        let live = needed(f, &g.order);
        let mut seen: HashMap<(Op, Args, Option<V>), Vec<(At, V)>> = HashMap::default();
        let mut swaps = HashMap::default();
        for &b in &g.order {
            for &v in &f.blocks[b as usize].body {
                if !live[v.0 as usize] || !self.quiet(f, v) {
                    continue;
                }
                let inst = &f.insts[v.0 as usize];
                let found = [None, inst.guard]
                    .iter()
                    .filter_map(|&guard| seen.get(&(inst.op, inst.args.clone(), guard)))
                    .flatten()
                    .find(|&&(at, _)| g.dominates(at, b));
                match found {
                    Some(&(_, held)) => {
                        swaps.insert(v, held);
                    }
                    None => seen.entry((inst.op, inst.args.clone(), inst.guard)).or_default().push((b, v)),
                }
            }
        }
        swap_values(f, &swaps);
        for block in &mut f.blocks {
            block.body.retain(|v| !swaps.contains_key(v));
        }
        swaps.len()
    }
}

fn units(f: &Func) -> (Vec<(u32, u32)>, u32) {
    let mut out: Vec<(u32, u32)> = Vec::with_capacity(f.insts.len());
    let mut next = 0;
    for inst in &f.insts {
        let of = |k: usize| inst.args.get(k).and_then(|a| out.get(a.0 as usize)).copied().unwrap_or((0, 0));
        let held = match inst.op {
            Op::Part(k) => {
                let (first, count) = of(0);
                if u32::from(k) < count { (first + u32::from(k), 1) } else { (0, 0) }
            }
            Op::Bits | Op::ToHalf | Op::CutHalf | Op::FromHalf | Op::Low64 => {
                let (first, count) = of(0);
                (first, count.min(1))
            }
            Op::High64 => {
                let (first, count) = of(0);
                (first + count / 2, count / 2)
            }
            Op::Const(_) | Op::Undef | Op::Push(_) | Op::Literal(_) => (0, 0),
            _ if inst.uniform => (0, 0),
            _ => {
                let count = match inst.ty {
                    Ty::None | Ty::Bool => 0,
                    Ty::U32 | Ty::F32 | Ty::Half => 1,
                    Ty::U64 | Ty::F64 => 2,
                    Ty::Words(n) | Ty::Floats(n) => u32::from(n),
                };
                next += count;
                (next - count, count)
            }
        };
        out.push(held);
    }
    (out, next)
}

fn need(f: &Func, at: &[At], b: At, done: &mut [bool], list: &mut Vec<V>, v: V) {
    let mut stack = vec![(v, false)];
    while let Some((v, ready)) = stack.pop() {
        let k = v.0 as usize;
        if done[k] || f.insts[k].home != NOWHERE || at[k] != b {
            continue;
        }
        if ready {
            done[k] = true;
            list.push(v);
        } else {
            stack.push((v, true));
            stack.extend(f.args(v).iter().map(|&a| (a, false)));
        }
    }
}

fn steps(f: &Func, g: &Graph, at: &[At], live: &[bool]) -> Vec<Vec<V>> {
    let mut later: Vec<Vec<V>> = vec![Vec::new(); f.blocks.len()];
    for (k, &b) in at.iter().enumerate() {
        if live[k] && b != NONE {
            later[b as usize].push(V(k as u32));
        }
    }
    let mut done = vec![false; f.insts.len()];
    let mut out = vec![Vec::new(); f.blocks.len()];
    for &b in &g.order {
        let list: &mut Vec<V> = &mut out[b as usize];
        for &v in f.blocks[b as usize].body.iter().filter(|v| live[v.0 as usize]) {
            for &a in f.args(v).iter().chain(&f.insts[v.0 as usize].guard) {
                need(f, at, b, &mut done, list, a);
            }
            list.push(v);
        }
        if let End::If(c, ..) = f.blocks[b as usize].end {
            need(f, at, b, &mut done, list, c);
        }
        for &v in &later[b as usize] {
            need(f, at, b, &mut done, list, v);
        }
    }
    out
}

struct Bits(Vec<u64>);

impl Bits {
    fn set(&mut self, (first, count): (u32, u32), on: bool) {
        for at in first..first + count {
            let (word, bit) = (at as usize / 64, 1u64 << (at % 64));
            if on { self.0[word] |= bit } else { self.0[word] &= !bit }
        }
    }

    fn count(&self) -> u32 {
        self.0.iter().map(|word| word.count_ones()).sum()
    }
}

fn registers(f: &Func) -> u32 {
    let g = Graph::of(f);
    let (at, live) = place(f, false);
    let (units, count) = units(f);
    let steps = steps(f, &g, &at, &live);
    let width = count as usize / 64 + 1;
    let mut into: Vec<Vec<u64>> = vec![vec![0; width]; f.blocks.len()];
    let mut most = 0;
    let mut again = true;
    while again {
        again = false;
        for &b in g.order.iter().rev() {
            let mut now = Bits(vec![0; width]);
            for to in successors(f.blocks[b as usize].end) {
                let next = &f.blocks[to as usize];
                for (now, held) in now.0.iter_mut().zip(&into[to as usize]) {
                    *now |= held;
                }
                for &p in next.phis.iter().filter(|p| live[p.0 as usize]) {
                    for (&from, &a) in next.preds.iter().zip(f.args(p)) {
                        if from == b {
                            now.set(units[a.0 as usize], true);
                        }
                    }
                }
            }
            most = most.max(now.count());
            for &v in steps[b as usize].iter().rev() {
                let inst = &f.insts[v.0 as usize];
                if !matches!(inst.op, Op::Part(_) | Op::Bits | Op::ToHalf | Op::CutHalf | Op::FromHalf | Op::Low64 | Op::High64) {
                    now.set(units[v.0 as usize], false);
                }
                for &a in inst.args.iter().chain(&inst.guard) {
                    now.set(units[a.0 as usize], true);
                }
                most = most.max(now.count());
            }
            for &p in &f.blocks[b as usize].phis {
                now.set(units[p.0 as usize], false);
            }
            if now.0 != into[b as usize] {
                into[b as usize] = now.0;
                again = true;
            }
        }
    }
    most
}
