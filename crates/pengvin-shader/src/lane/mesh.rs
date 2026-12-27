use crate::lane::maps::{HashMap, HashSet};

use super::build::{Lane, Reg};
use super::flow::{Swap, drop_pred, one_stop, prune, split, swap_uses, trim};
use super::graph::{Graph, NONE, nesting};
use super::ir::*;
use super::pass::{Among, Facts, clean, evenness, learn, needed, under};
use super::{Refused, Stop, refuse};
use crate::gfx10::{Instruction, Operand};
use crate::ir::builder::{Builder, StructKind};
use crate::ir::ops::*;
use crate::native::clip_distances;
use crate::spirv::{
    CULL_AHEAD, CULL_BEHIND, CULL_OUTSIDE, CULL_SMALL, MESH_SHAPE_WORD, MeshStream, MeshTopology, STREAM_FIRST_GROUP,
    ShaderOptions, ShaderStage, mesh_stream as stream, param_places,
};

type Done = Result<(), Refused>;

const LANES: u32 = 32;
const ROWS: u32 = 3;
const LIST: u32 = 1;
const OUTSIDE: u32 = 15;
const UNEVEN: u32 = 16;
const SEEN: u32 = 32;
const LAST_VERTEX: u32 = 255;
const MOST_OUTPUT: u32 = 32 << 10;
const WIDEST: f32 = 8192.0;
const SNAP: f32 = 1.0 / 128.0;
const MOST_PLIES: u32 = 4;
const PLIED_WORK: u32 = 3600;
const PAIR: u32 = 2 * LANES;

pub(super) fn geometry(opts: &ShaderOptions) -> bool {
    matches!(opts.stage, ShaderStage::Mesh | ShaderStage::Vertex)
}

pub(super) fn still(insts: &[Instruction]) -> bool {
    !insts.iter().any(crate::spirv::writes_memory)
}

fn streams(opts: &ShaderOptions) -> bool {
    opts.stage == ShaderStage::Mesh && opts.target.mesh_via_compute
}

pub(super) fn covers(opts: &ShaderOptions) -> Done {
    if opts.mesh_draws || opts.mesh_statistics || opts.mesh_rows && (super::module(opts) || opts.ngg_es_verts == 0) {
        return refuse("draws of one launch told apart, or counted");
    }
    if opts.stage != ShaderStage::Mesh {
        return Ok(());
    }
    if opts.payload_bytes != 0 {
        return refuse("a mesh a task program feeds");
    }
    if streams(opts) && threads(opts) < limits(opts)[1] {
        return refuse("a stream of more triangles than lanes");
    }
    Ok(())
}

pub(super) fn threads(opts: &ShaderOptions) -> u32 {
    opts.workgroup_size.iter().map(|&n| n.max(1)).product()
}

fn lean(opts: &ShaderOptions) -> bool {
    opts.stage == ShaderStage::Mesh && opts.target.nvk_ir && !streams(opts) && opts.target.tunes(super::LEAN_MESHES)
}

fn culls(opts: &ShaderOptions) -> bool {
    lean(opts)
        && opts.mesh_topology == MeshTopology::Triangles
        && opts.user_sgpr_base + u32::from(opts.user_sgpr_count) <= MESH_SHAPE_WORD
}

fn row(opts: &ShaderOptions) -> u32 {
    limits(opts)[0].next_multiple_of(LANES)
}

pub(super) fn group_words(opts: &ShaderOptions) -> u32 {
    ROWS * row(opts)
}

fn limits(opts: &ShaderOptions) -> [u32; 2] {
    [opts.mesh_max_vertices.clamp(1, 256), opts.mesh_max_primitives.clamp(1, 256)]
}

fn distances(opts: &ShaderOptions) -> Result<(u32, u32), Refused> {
    if opts.vs_pos_format == 0 || opts.stage == ShaderStage::Mesh && opts.ngg_es_verts == 0 {
        return Ok((0, 0));
    }
    clip_distances(opts.vs_pos_format, opts.vs_clip_cntl).map_err(|e| Refused(e.to_string()))
}

fn shows(op: Op) -> bool {
    matches!(op, Op::Position | Op::Distance { .. } | Op::Param { .. } | Op::Triangle)
}

fn per_primitive(op: Op) -> bool {
    matches!(op, Op::Triangle | Op::Param { prim: true, .. })
}

impl Lane<'_> {
    pub fn begin_mesh(&mut self) -> Done {
        let wave = self.input(Input::MeshWave);
        let at = self.f.word(24);
        let info = self.f.u(Op::Shl, &[wave, at]);
        if self.opts.ngg_es_verts == 0 {
            let held = self.initial.get(&Reg::Scalar(3)).copied().unwrap_or_else(|| self.f.word(0));
            let rest = self.f.word(0xf0ff_ffff);
            let held = self.f.u(Op::And, &[held, rest]);
            let info = self.f.u(Op::Or, &[held, info]);
            self.begin_with(Reg::Scalar(3), info);
            let index = self.input(Input::Index);
            self.begin_with(Reg::Word(0), index);
            let group = match self.rows {
                Some((group, _)) => group,
                None => self.input(Input::GroupId(0)),
            };
            self.begin_with(Reg::Word(5), group);
            return Ok(());
        }
        self.begin_with(Reg::Scalar(3), info);
        let group = match self.rows {
            Some((group, _)) => group,
            None => self.input(Input::MeshGroup),
        };
        let step = self.opts.ngg_es_verts;
        let first = if step.is_power_of_two() {
            let n = self.f.word(step.trailing_zeros());
            self.f.u(Op::Shl, &[group, n])
        } else {
            let step = self.f.word(step);
            self.f.u(Op::IMul, &[group, step])
        };
        self.begin_with(Reg::Word(5), first);
        Ok(())
    }

    pub fn begin_vertex(&mut self) -> Done {
        for (first, index, sgpr, vgpr) in
            [(Input::FirstVertex, Input::Vertex, 2, 0), (Input::FirstInstance, Input::Instance, 3, 3)]
        {
            let first = self.input(first);
            self.begin_with(Reg::Scalar(sgpr), first);
            let index = self.input(index);
            let own = self.f.u(Op::ISub, &[index, first]);
            self.begin_with(Reg::Word(vgpr), own);
        }
        Ok(())
    }

    pub fn message(&mut self, imm: u16) -> Done {
        if self.opts.stage != ShaderStage::Mesh || !matches!(imm & 15, 9 | 10) {
            return refuse("a message to another stage");
        }
        let m0 = self.m0();
        let (low, at, n) = (self.f.word(0xfff), self.f.word(12), self.f.word(12));
        let told = [self.f.u(Op::And, &[m0, low]), self.f.u(Op::UBits, &[m0, at, n])];
        let most = limits(self.opts);
        let told = [0, 1].map(|k| {
            let most = self.f.word(most[k]);
            let told = self.f.u(Op::UMin, &[told[k], most]);
            match self.rows {
                Some((_, live)) => {
                    let none = self.f.word(0);
                    self.f.select(live, told, none)
                }
                None => told,
            }
        });
        self.f.anchor(self.at, Op::Counts, Ty::None, &told);
        Ok(())
    }

    fn exported(&mut self, src: &[Option<Operand>; 4], compr: bool) -> Result<[V; 4], Refused> {
        let zero = self.f.float(0.0);
        let mut out = [zero; 4];
        for k in 0..4 {
            if compr {
                let Some(op) = src[k & 2].or(src[k | 1]) else { continue };
                let word = self.scalar32(&op)?;
                let half = self.f.pure(Op::HalfOf(k as u8 & 1), Ty::Half, &[word]);
                out[k] = self.f.cast(half, Ty::F32);
            } else if let Some(op) = &src[k] {
                let word = self.scalar32(op)?;
                out[k] = self.f.cast(word, Ty::F32);
            }
        }
        Ok(out)
    }

    pub fn export_shape(&mut self, target: u8, src: &[Option<Operand>; 4], compr: bool) -> Done {
        let mesh = self.opts.stage == ShaderStage::Mesh;
        let lane = if mesh { self.input(Input::Index) } else { self.f.word(0) };
        match target {
            9 => {}
            12 => {
                let mut at = self.exported(src, compr)?;
                if self.opts.fills_rect {
                    at = self.rect_corner(at);
                }
                self.effect(Op::Position, Ty::None, &[at[0], at[1], at[2], at[3], lane]);
            }
            13 | 14 => {
                if !mesh && self.opts.vs_pos_format == 0 {
                    return Ok(());
                }
                let (clip, cull) = distances(self.opts)?;
                let at = self.exported(src, false)?;
                for (k, value) in at.into_iter().enumerate().filter(|&(k, _)| src[k].is_some()) {
                    let n = 4 * u32::from(target - 13) + k as u32;
                    if n < clip + cull {
                        let (cull, at) = if n < clip { (false, n) } else { (true, n - clip) };
                        let op = Op::Distance { cull, at: at as u8 };
                        self.effect(op, Ty::None, &[value, lane]);
                    }
                }
            }
            20 if mesh => {
                let Some(op) = &src[0] else { return Ok(()) };
                let word = self.scalar32(op)?;
                let n = self.f.word(9);
                let corners = match self.opts.mesh_topology {
                    MeshTopology::Triangles => 3,
                    MeshTopology::Lines => 2,
                    MeshTopology::Points => 1,
                };
                let mut args: Args = (0..corners)
                    .map(|k| {
                        let at = self.f.word(10 * k);
                        self.f.u(Op::UBits, &[word, at, n])
                    })
                    .collect();
                let (top, one, zero) = (self.f.word(31), self.f.word(1), self.f.word(0));
                let gone = self.f.u(Op::UBits, &[word, top, one]);
                args.push(lane);
                args.push(self.f.b(Op::UCmp(Cmp::Eq), &[gone, zero]));
                self.effect(Op::Triangle, Ty::None, &args);
            }
            32..=63 => self.export_param(target - 32, src, compr, lane)?,
            _ => return refuse("an export to somewhere else"),
        }
        Ok(())
    }

    fn export_param(&mut self, param: u8, src: &[Option<Operand>; 4], compr: bool, lane: V) -> Done {
        let opts = self.opts;
        let read = |location: u32| match opts.pixel_reads.0 {
            None => 15,
            Some(masks) => (0..4u8).fold(0, |out, c| {
                let bits = masks[usize::from(c)].checked_shr(location).unwrap_or(1);
                out | (bits as u8 & 1) << c
            }),
        };
        let places: Vec<_> = param_places(opts, param).into_iter().filter(|p| p.read).collect();
        if places.is_empty() {
            return Ok(());
        }
        let at = self.exported(src, compr)?;
        if let Some(layout) = self.stream {
            let mask = places.iter().fold(0, |m, p| m | read(p.location)) & layout.channels(param);
            if mask == 0 {
                return Ok(());
            }
            let prim = places[0].per_primitive;
            let hole = self.f.undef(Ty::F32);
            let kept = |c: usize| if mask >> c & 1 != 0 { at[c] } else { hole };
            let args = [kept(0), kept(1), kept(2), kept(3), lane];
            self.effect(Op::Param { at: param, prim, half: false, mask }, Ty::None, &args);
            return Ok(());
        }
        for place in places {
            let mask = read(place.location);
            let mut args = Args::new();
            for (_, &value) in at.iter().enumerate().filter(|&(c, _)| mask >> c & 1 != 0) {
                args.push(match place.half {
                    None => value,
                    Some(high) => {
                        let word = self.f.cast(value, Ty::U32);
                        self.f.pure(Op::HalfOf(u8::from(high)), Ty::Half, &[word])
                    }
                });
            }
            args.push(lane);
            let op = Op::Param { at: place.location as u8, prim: place.per_primitive, half: place.half.is_some(), mask };
            self.effect(op, Ty::None, &args);
        }
        Ok(())
    }

    fn rect_corner(&mut self, at: [V; 4]) -> [V; 4] {
        let w = at[3];
        let hidden = at.map(|v| self.f.b(Op::FClass(3), &[v]));
        let hidden = hidden.into_iter().reduce(|a, b| self.f.or(a, b)).unwrap();
        let low = self.f.f(Op::FNeg, &[w]);
        let mut out = at;
        for v in &mut out[..2] {
            let over = self.f.b(Op::FCmp(Cmp::Gt, true), &[*v, w]);
            *v = self.f.select(over, w, *v);
            let below = self.f.b(Op::FCmp(Cmp::Lt, true), &[*v, low]);
            *v = self.f.select(below, low, *v);
        }
        let (zero, behind) = (self.f.float(0.0), self.f.float(-1.0));
        [0, 1, 2, 3].map(|k| self.f.select(hidden, if k == 3 { behind } else { zero }, out[k]))
    }
}

pub(super) fn settle(mut f: Func, opts: &ShaderOptions) -> Result<Func, Stop> {
    if opts.stage == ShaderStage::Mesh && opts.wave64 && opts.target.nvk_ir {
        super::meet::whole_reductions(&mut f);
    }
    let mut f = hollow(clean(f));
    if opts.stage != ShaderStage::Mesh {
        return Ok(precise(f));
    }
    for _ in 0..8 {
        if forward(&mut f) + lead(&mut f, opts.wave64) + first_wave(&mut f, opts) == 0 {
            break;
        }
        f = hollow(clean(f));
    }
    if super::meet::numbers(&mut f)? != 0 {
        f = hollow(clean(f));
    }
    let together = quiet(&mut f, opts)?;
    f = hollow(clean(f));
    f = if together { gather(f, opts)? } else { compose(f, opts)? };
    Ok(precise(hollow(clean(f))))
}

fn even_of(f: &Func, even: &[bool], v: V) -> bool {
    match even.get(v.0 as usize) {
        Some(&on) => on,
        None => {
            let inst = &f.insts[v.0 as usize];
            inst.home == NOWHERE
                && !inst.op.lanes()
                && !matches!(inst.op, Op::Input(_) | Op::LaneBit)
                && inst.args.iter().all(|&a| even_of(f, even, a))
        }
    }
}

fn ready(f: &Func, g: &Graph, v: V, at: At) -> bool {
    let mut stack = vec![v];
    let mut seen = HashSet::default();
    while let Some(v) = stack.pop() {
        if !seen.insert(v) {
            continue;
        }
        let home = f.insts[v.0 as usize].home;
        if home == NOWHERE {
            stack.extend(f.args(v).iter().copied());
        } else if !g.reached(home) || !g.dominates(home, at) {
            return false;
        }
    }
    true
}

fn forward(f: &mut Func) -> usize {
    let g = Graph::of(f);
    let even = evenness(f, Among::Group, true);
    let mut stores: HashMap<u32, Vec<V>> = HashMap::default();
    let mut loads = Vec::new();
    for &b in &g.order {
        for &v in &f.blocks[b as usize].body {
            match f.op(v) {
                Op::StoreShared => match f.constant(f.args(v)[0]) {
                    Some(at) => stores.entry(at).or_default().push(v),
                    None => return 0,
                },
                Op::SharedAtomic(_) => return 0,
                Op::LoadShared => loads.push((b, v)),
                _ => {}
            }
        }
    }
    let mut swaps = HashMap::default();
    for (b, v) in loads {
        let Some(writers) = f.constant(f.args(v)[0]).and_then(|at| stores.get(&at)) else { continue };
        let mut only = None;
        let mut mixed = false;
        for &w in writers {
            let mut value = f.args(w)[1];
            if let Some(guard) = f.insts[w.0 as usize].guard {
                let mut facts = Facts::default();
                learn(f, &mut facts, guard, true);
                value = under(f, &facts, value, 10);
            }
            mixed |= only.is_some_and(|o| o != value) || !even_of(f, &even, value);
            only = Some(value);
        }
        if let Some(value) = only.filter(|&value| !mixed && ready(f, &g, value, b)) {
            let value = f.cast(value, f.ty(v));
            swaps.insert(v, value);
        }
    }
    let n = swaps.len();
    swap_uses(f, &swaps, |_| true, &HashSet::default());
    n
}

fn leads(f: &Func, even: &[bool], guard: V) -> bool {
    if even_of(f, even, guard) {
        return true;
    }
    let of = f.args(guard);
    match f.op(guard) {
        Op::BAnd | Op::BOr => of.iter().all(|&a| leads(f, even, a)),
        Op::UCmp(Cmp::Gt | Cmp::Ge) => even_of(f, even, of[0]) && counts_up(f, of[1]),
        Op::UCmp(Cmp::Lt | Cmp::Le) => even_of(f, even, of[1]) && counts_up(f, of[0]),
        Op::LaneBit => f.constant(of[0]).is_some_and(|bits| bits & 1 != 0),
        _ => false,
    }
}

fn led(f: &Func, g: &Graph, even: &[bool], b: At) -> bool {
    let mut at = b;
    while at != 0 {
        let top = g.idom[at as usize];
        if let End::If(c, yes, no) = f.blocks[top as usize].end
            && yes != no
            && !even_of(f, even, c)
        {
            let only = |side: At| f.blocks[side as usize].preds.len() == 1 && g.dominates(side, b);
            if only(no) || only(yes) && !leads(f, even, c) {
                return false;
            }
        }
        at = top;
    }
    true
}

fn counts_up(f: &Func, v: V) -> bool {
    matches!(f.op(v), Op::Input(Input::Index | Input::LaneInWave))
}

struct Leader {
    even: Vec<bool>,
    wave: Option<u32>,
    level: HashMap<At, bool>,
    memo: HashMap<V, Option<V>>,
    lane: u32,
    shift: u32,
}

impl Leader {
    fn level(&mut self, f: &Func, g: &Graph, b: At) -> bool {
        if let Some(&known) = self.level.get(&b) {
            return known;
        }
        let torn = |at: At| matches!(f.blocks[at as usize].end, End::If(c, x, y) if x != y && !even_of(f, &self.even, c));
        let top = g.idom[b as usize];
        let mut on = top == b || !torn(top);
        let mut stack = f.blocks[b as usize].preds.clone();
        let mut seen = HashSet::default();
        while let Some(x) = stack.pop() {
            if x == top || !g.reached(x) || !seen.insert(x) {
                continue;
            }
            on &= !torn(x);
            stack.extend(f.blocks[x as usize].preds.iter().copied());
        }
        self.level.insert(b, on);
        on
    }

    fn of(&mut self, f: &mut Func, g: &Graph, v: V, depth: u32) -> Option<V> {
        if even_of(f, &self.even, v) {
            return Some(v);
        }
        if let Some(&known) = self.memo.get(&v) {
            return known;
        }
        if depth > 300 {
            return None;
        }
        let args = Args::from_slice(f.args(v));
        let (op, ty, home, exact) = {
            let inst = &f.insts[v.0 as usize];
            (inst.op, inst.ty, inst.home, inst.exact)
        };
        let out = match op {
            Op::Input(Input::LaneInWave) => Some(f.word(self.lane)),
            Op::Input(Input::MeshWave) => self.wave.map(|wave| f.word(wave)),
            Op::Input(Input::Index) => {
                let wave = match self.wave {
                    Some(wave) => f.word(wave),
                    None => f.u(Op::Input(Input::MeshWave), &[]),
                };
                let (n, lane) = (f.word(self.shift), f.word(self.lane));
                let first = f.u(Op::Shl, &[wave, n]);
                Some(f.u(Op::IAdd, &[first, lane]))
            }
            Op::Input(_) => None,
            Op::LaneBit => {
                let word = args.get(self.lane as usize / 32).copied().unwrap_or(args[0]);
                even_of(f, &self.even, word).then(|| {
                    let (mask, zero) = (f.word(1 << (self.lane & 31)), f.word(0));
                    let bit = f.u(Op::And, &[word, mask]);
                    f.b(Op::UCmp(Cmp::Ne), &[bit, zero])
                })
            }
            Op::Phi if self.level(f, g, home) => {
                let phi = f.phi(home, ty);
                self.memo.insert(v, Some(phi));
                let hole = f.undef(ty);
                let mut all = true;
                let of: Args = args
                    .iter()
                    .map(|&a| {
                        let a = self.of(f, g, a, depth + 1);
                        all &= a.is_some();
                        a.unwrap_or(hole)
                    })
                    .collect();
                f.insts[phi.0 as usize].args = of;
                all.then_some(phi)
            }
            _ if home != NOWHERE || op.lanes() => None,
            _ => {
                let of: Option<Args> = args.iter().map(|&a| self.of(f, g, a, depth + 1)).collect();
                of.map(|of| {
                    let was = std::mem::replace(&mut f.exact, exact);
                    let made = f.pure(op, ty, &of);
                    f.exact = was;
                    made
                })
            }
        };
        self.memo.insert(v, out);
        out
    }
}

fn lead(f: &mut Func, wave64: bool) -> usize {
    let g = Graph::of(f);
    let even = evenness(f, Among::Wave, true);
    let mut asked = Vec::new();
    for &b in &g.order {
        let led = led(f, &g, &even, b);
        for &v in &f.blocks[b as usize].body {
            match f.op(v) {
                Op::First if led && f.insts[v.0 as usize].guard.is_none_or(|c| leads(f, &even, c)) => asked.push((v, 0)),
                Op::ReadLane => asked.extend(f.constant(f.args(v)[1]).map(|k| (v, k & if wave64 { 63 } else { 31 }))),
                _ => {}
            }
        }
    }
    let mut leaders: HashMap<u32, Leader> = HashMap::default();
    let mut swaps = HashMap::default();
    for (v, lane) in asked {
        let leader = leaders.entry(lane).or_insert_with(|| Leader {
            even: even.clone(),
            wave: None,
            level: HashMap::default(),
            memo: HashMap::default(),
            lane,
            shift: if wave64 { 6 } else { 5 },
        });
        let source = f.args(v)[0];
        if let Some(value) = leader.of(f, &g, source, 0) {
            let value = f.cast(value, f.ty(v));
            swaps.insert(v, value);
        }
    }
    let n = swaps.len();
    swap_uses(f, &swaps, |_| true, &HashSet::default());
    n
}

fn in_wave(f: &Func, v: V, wave: u32, depth: u32) -> Option<u32> {
    match f.op(v) {
        Op::Const(bits) => Some(bits),
        Op::Input(Input::MeshWave) => Some(wave),
        op @ (Op::Shl | Op::Shr | Op::And | Op::Or | Op::IAdd | Op::UBits | Op::UCmp(_) | Op::BNot | Op::BAnd | Op::BOr) if depth != 0 => {
            let mut of = [0; 3];
            for (slot, &a) in of.iter_mut().zip(f.args(v)) {
                *slot = in_wave(f, a, wave, depth - 1)?;
            }
            let [x, y, z] = of;
            Some(match op {
                Op::Shl => x << (y & 31),
                Op::Shr => x >> (y & 31),
                Op::And | Op::BAnd => x & y,
                Op::Or | Op::BOr => x | y,
                Op::IAdd => x.wrapping_add(y),
                Op::BNot => x ^ 1,
                Op::UBits if z < 32 => x >> (y & 31) & ((1 << z) - 1),
                Op::UCmp(c) => u32::from(c.holds(x, y)),
                _ => return None,
            })
        }
        _ => None,
    }
}

fn first_wave(f: &mut Func, opts: &ShaderOptions) -> usize {
    let shift = if opts.wave64 { 6 } else { 5 };
    let waves = threads(opts).div_ceil(1 << shift);
    if waves < 2 {
        return 0;
    }
    let g = Graph::of(f);
    let mut first = vec![false; f.blocks.len()];
    for &b in &g.order {
        let End::If(c, yes, no) = f.blocks[b as usize].end else { continue };
        let ways: Vec<Option<u32>> = (0..waves).map(|wave| in_wave(f, c, wave, 8)).collect();
        if yes == no || ways.iter().any(Option::is_none) || ways[1..].iter().any(|&way| way == ways[0]) {
            continue;
        }
        let side = if ways[0] == Some(0) { no } else { yes };
        if f.blocks[side as usize].preds.len() == 1 {
            for &x in g.order.iter().filter(|&&x| g.dominates(side, x)) {
                first[x as usize] = true;
            }
        }
    }
    let (wave, group) = (evenness(f, Among::Wave, true), evenness(f, Among::Group, true));
    let mut leader = Leader { even: group.clone(), wave: Some(0), level: HashMap::default(), memo: HashMap::default(), lane: 0, shift };
    let mut made = 0;
    let mut settle = |f: &mut Func, v: V, at: At| {
        if !even_of(f, &wave, v) || even_of(f, &group, v) {
            return v;
        }
        match leader.of(f, &g, v, 0) {
            Some(own) if own != v && ready(f, &g, own, at) => {
                made += 1;
                own
            }
            _ => v,
        }
    };
    for &b in g.order.iter().filter(|&&b| first[b as usize]) {
        for v in f.blocks[b as usize].body.clone() {
            if matches!(f.op(v), Op::StoreShared | Op::Counts) {
                for k in 0..f.args(v).len() {
                    let own = settle(f, f.args(v)[k], b);
                    f.insts[v.0 as usize].args[k] = own;
                }
            }
        }
    }
    for &b in &g.order {
        for p in f.blocks[b as usize].phis.clone() {
            for k in 0..f.args(p).len() {
                let from = f.blocks[b as usize].preds[k];
                if g.reached(from) && first[from as usize] && f.args(p)[k] != p {
                    let own = settle(f, f.args(p)[k], from);
                    f.insts[p.0 as usize].args[k] = own;
                }
            }
        }
    }
    made
}

fn asks_in_place(f: &Func, v: V, opts: &ShaderOptions) -> bool {
    (streams(opts) || opts.target.nvk_ir && threads(opts).is_multiple_of(LANES))
        && (!opts.wave64 || matches!(f.op(v), Op::QuadLane(_)) || opts.target.nvk_ir && takes_turns(f, v))
}

fn bare(f: &Func, mut v: V) -> V {
    while f.op(v) == Op::Bits {
        v = f.args(v)[0];
    }
    v
}

fn takes_turns(f: &Func, v: V) -> bool {
    if !matches!(f.op(v), Op::First | Op::Reduce(Reduce::UMin | Reduce::UMax)) {
        return false;
    }
    let mut own = vec![bare(f, f.args(v)[0])];
    if f.op(own[0]) == Op::Select {
        own.extend(f.args(own[0])[1..].iter().map(|&a| bare(f, a)));
    }
    (0..f.insts.len() as u32).map(V).any(|x| {
        matches!(f.op(x), Op::UCmp(Cmp::Eq | Cmp::Ne)) && {
            let [a, b] = [0, 1].map(|k| bare(f, f.args(x)[k]));
            a == v && own.contains(&b) || b == v && own.contains(&a)
        }
    })
}

fn quiet(f: &mut Func, opts: &ShaderOptions) -> Result<bool, Refused> {
    let g = Graph::of(f);
    let live = needed(f, &g.order);
    let mut together = false;
    for &b in &g.order {
        for &v in &f.blocks[b as usize].body {
            let op = f.op(v);
            if !live[v.0 as usize] {
                continue;
            }
            match op {
                Op::LoadShared | Op::SharedAtomic(_) => return refuse("group memory a mesh still reads"),
                Op::StoreShared | Op::Barrier | Op::Fence | Op::AnyLane | Op::Counts => {}
                _ if shows(op) => {}
                _ if op.writes() => return refuse("a mesh that writes memory"),
                _ if op.lanes() && asks_in_place(f, v, opts) => together = true,
                _ if op.lanes() => return Err(Refused(format!("a mesh that asks another lane ({op:?})"))),
                _ => {}
            }
        }
    }
    for &b in &g.order {
        let mut body = std::mem::take(&mut f.blocks[b as usize].body);
        body.retain(|&v| !matches!(f.op(v), Op::StoreShared | Op::Barrier | Op::Fence));
        f.blocks[b as usize].body = body;
    }
    Ok(together)
}

fn hollow(mut f: Func) -> Func {
    loop {
        let g = Graph::of(&f);
        let live = needed(&f, &g.order);
        let mut moved = false;
        for &b in &g.order {
            let End::If(_, yes, no) = f.blocks[b as usize].end else { continue };
            if yes == no {
                f.blocks[b as usize].end = End::Jump(yes);
                moved = true;
                break;
            }
            let bare = |f: &Func, at: At| {
                let block = &f.blocks[at as usize];
                block.body.iter().chain(&block.phis).all(|v| !live[v.0 as usize]) && block.preds.len() == 1
            };
            let walk = |f: &Func, mut at: At| {
                let mut from = b;
                while bare(f, at)
                    && let End::Jump(to) = f.blocks[at as usize].end
                {
                    (from, at) = (at, to);
                }
                (from, at)
            };
            let (a, c) = (walk(&f, yes), walk(&f, no));
            if a.1 != c.1 {
                continue;
            }
            let block = &f.blocks[a.1 as usize];
            let place = |from: At| block.preds.iter().position(|&p| p == from);
            let (Some(p), Some(q)) = (place(a.0), place(c.0)) else { continue };
            if block.phis.iter().any(|&v| live[v.0 as usize] && f.args(v)[p] != f.args(v)[q]) {
                continue;
            }
            f.blocks[b as usize].end = End::Jump(yes);
            drop_pred(&mut f, no, b);
            prune(&mut f);
            moved = true;
            break;
        }
        if !moved {
            one_stop(&mut f);
            let cut = trim(&mut f);
            f = clean(f);
            if cut == 0 {
                return f;
            }
        }
    }
}

struct Body {
    cut: At,
    end: End,
    region: Vec<At>,
    graph: Graph,
}

impl Body {
    fn take(f: &mut Func, cut: At, end: End, region: Vec<At>) -> Self {
        f.blocks[cut as usize].end = end;
        let graph = Graph::of(f);
        f.blocks[cut as usize].end = End::Open;
        Self { cut, end, region, graph }
    }
}

fn work(f: &Func, outputs: &[V], known: &HashMap<V, V>) -> Option<u32> {
    let mut seen = HashSet::default();
    let mut stack = outputs.to_vec();
    let mut work = 0;
    while let Some(v) = stack.pop() {
        if !seen.insert(v) || known.contains_key(&v) {
            continue;
        }
        let op = f.op(v);
        if op.lanes() {
            return None;
        }
        stack.extend_from_slice(f.args(v));
        if !f.uniform(v) {
            work += if op.reads() { 16 } else { 1 };
        }
    }
    Some(work)
}

fn placed(op: Op) -> bool {
    matches!(op, Op::Position | Op::Distance { .. })
}

fn worth_apart(f: &Func, vertex: &[V], known: &HashMap<V, V>) -> bool {
    const STORE: u32 = 8;
    const LISTING: u32 = 24;
    let (first, later): (Vec<V>, Vec<V>) = vertex.iter().copied().partition(|&v| placed(f.op(v)));
    if later.is_empty() {
        return false;
    }
    let stores = STORE * later.len() as u32;
    match [vertex, &first, &later].map(|outs| work(f, outs, known)) {
        [Some(whole), Some(first), Some(later)] => 8 * (first + LISTING) + 5 * (later + stores) < 8 * (whole + stores),
        _ => false,
    }
}

fn holds(f: &Func, shown: &[(At, V)], opts: &ShaderOptions) -> Done {
    let (clip, cull) = distances(opts)?;
    let mut read: [HashMap<u8, u8>; 2] = Default::default();
    let mut corners = 0;
    for &(_, v) in shown {
        match f.op(v) {
            Op::Param { at, prim, mask, .. } => *read[usize::from(prim)].entry(at).or_default() |= mask,
            Op::Triangle => corners = f.args(v).len() as u32 - 2,
            _ => {}
        }
    }
    let [vertex, triangle] = read.map(|read| read.values().map(|mask| mask.count_ones()).sum::<u32>());
    let [vertices, primitives] = limits(opts).map(|most| most.next_multiple_of(LANES));
    if 4 * ((4 + clip + cull + vertex) * vertices + triangle * primitives) + corners * primitives > MOST_OUTPUT {
        return refuse("more output than the mesh stage of the card holds");
    }
    Ok(())
}

fn live_corners(f: &mut Func, v: V, vertices: V) {
    let last = f.args(v).len() - 1;
    let mut live = f.args(v)[last];
    for k in 0..last - 1 {
        let valid = f.b(Op::UCmp(Cmp::Lt), &[f.args(v)[k], vertices]);
        live = f.and(live, valid);
    }
    f.insts[v.0 as usize].args[last] = live;
}

fn mark_corners(f: &mut Func, start: usize, vertices: V) {
    for b in start..f.blocks.len() {
        for v in f.blocks[b].body.clone() {
            if f.op(v) == Op::Triangle {
                live_corners(f, v, vertices);
            }
        }
    }
}

struct Lap {
    at: At,
    lane: V,
    total: V,
    gate: Option<(At, At, V)>,
    plies: u32,
}

impl Lap {
    fn open(f: &mut Func, at: At, count: V, most: u32, plies: u32) -> Self {
        let thread = f.u(Op::Input(Input::Thread), &[]);
        if most <= plies * LANES {
            return Self { at, lane: thread, total: f.word(0), gate: None, plies };
        }
        let (head, inside, after) = (f.block(), f.block(), f.block());
        f.end(at, End::Jump(head));
        let (base, total) = (f.phi(head, Ty::U32), f.phi(head, Ty::U32));
        let on = f.b(Op::UCmp(Cmp::Gt), &[count, base]);
        f.end(head, End::If(on, inside, after));
        let laps = f.word((most.next_power_of_two() - 1) & !(plies * LANES - 1));
        let first = f.u(Op::And, &[base, laps]);
        let lane = f.u(Op::IAdd, &[first, thread]);
        Self { at: inside, lane, total, gate: Some((head, after, base)), plies }
    }

    fn lanes(&self, f: &mut Func) -> Vec<V> {
        (0..self.plies)
            .map(|ply| match ply {
                0 => self.lane,
                _ => {
                    let past = f.word(ply * LANES);
                    f.u(Op::IAdd, &[self.lane, past])
                }
            })
            .collect()
    }

    fn close(self, f: &mut Func, at: At, more: V) -> (At, V) {
        let Some((head, after, base)) = self.gate else { return (at, more) };
        f.end(at, End::Jump(head));
        let (zero, step) = (f.word(0), f.word(self.plies * LANES));
        let next = f.u(Op::IAdd, &[base, step]);
        f.insts[base.0 as usize].args = Args::from_slice(&[zero, next]);
        f.insts[self.total.0 as usize].args = Args::from_slice(&[zero, more]);
        (after, self.total)
    }

    fn within(&self, f: &mut Func, count: V) -> V {
        f.b(Op::UCmp(Cmp::Gt), &[count, self.lane])
    }

    fn pack(&self, f: &mut Func, at: At, on: V, total: V) -> (V, V) {
        let word = f.anchor(at, Op::MaskWord(0), Ty::U32, &[on]);
        let thread = f.u(Op::Input(Input::Thread), &[]);
        let (one, all) = (f.word(1), f.word(u32::MAX));
        let own = f.u(Op::Shl, &[one, thread]);
        let below = f.u(Op::IAdd, &[own, all]);
        let before = f.u(Op::And, &[word, below]);
        let [before, count] = [before, word].map(|word| f.u(Op::BitCount, &[word]));
        (f.u(Op::IAdd, &[total, before]), f.u(Op::IAdd, &[total, count]))
    }
}

struct Parts<'a> {
    body: &'a Body,
    known: &'a HashMap<V, V>,
    counts: [V; 2],
    even: &'a [bool],
}

/// How many laps of 32 go through one body side by side, so that they wait for memory together.
fn plies(f: &Func, parts: &Parts<'_>, outs: &[V], most: u32, opts: &ShaderOptions) -> u32 {
    let wanted = most.div_ceil(LANES).next_power_of_two().min(MOST_PLIES);
    if wanted == 1 || outs.is_empty() || !opts.target.tunes(super::PLIED_MESHES) {
        return 1;
    }
    match work(f, outs, parts.known) {
        Some(work) if work * wanted <= PLIED_WORK => wanted,
        Some(work) if work * 2 <= PLIED_WORK => 2,
        _ => 1,
    }
}

/// Where two ways meet again. `on` says which plies came by the first; `other` is the block whose edge leads
/// here when none did, or with a `middle`, when every ply that wants the second way still has to take it.
struct Fork {
    other: At,
    middle: Option<At>,
    on: Vec<V>,
}

struct Arms {
    join: At,
    yes: Option<At>,
    no: Option<At>,
}

fn arms(f: &Func, g: &Graph, region: &[At], b: At, yes: At, no: At) -> Option<Arms> {
    let single = |side: At| f.blocks[side as usize].preds == [b];
    let join = match (single(yes), single(no)) {
        (true, false) => no,
        (false, true) => yes,
        (true, true) => {
            let mut met = region.iter().copied().filter(|&at| g.idom[at as usize] == b && at != yes && at != no);
            let join = met.next()?;
            if met.next().is_some() {
                return None;
            }
            join
        }
        (false, false) => return None,
    };
    let preds = &f.blocks[join as usize].preds;
    if preds.len() != 2 {
        return None;
    }
    let last = |side: At| {
        if side == join {
            return Some(None);
        }
        let last = preds.iter().copied().find(|&p| g.dominates(side, p))?;
        (f.blocks[last as usize].end == End::Jump(join)).then_some(Some(last))
    };
    Some(Arms { join, yes: last(yes)?, no: last(no)? })
}

fn speculative(op: Op) -> bool {
    matches!(op, Op::Typed { coherent: false, .. } | Op::Fetch { .. } | Op::ImageRead { coherent: false, .. })
}

/// Lays the body down once for all plies. A way that only some of them take is taken where any does: its reads
/// and outputs keep the ply's own condition, and what it leaves is picked by it.
fn braid(f: &mut Func, body: &Body, entry: At, froms: &[HashMap<V, V>], outs: &[V], even: &[bool]) -> Option<(Vec<At>, Vec<HashSet<V>>)> {
    let map: HashMap<At, At> = body.region.iter().map(|&b| (b, f.block())).collect();
    let place: HashMap<At, usize> = body.region.iter().enumerate().map(|(k, &b)| (b, k)).collect();
    let mut swaps: Vec<Swap<'_>> = froms.iter().map(Swap::new).collect();
    let mut made = vec![HashSet::default(); froms.len()];
    let mut ways: HashMap<At, Vec<V>> = HashMap::default();
    let mut forks: HashMap<At, Fork> = HashMap::default();
    let mut detours: HashMap<At, At> = HashMap::default();
    let mut doors: HashMap<At, At> = HashMap::default();
    let g = &body.graph;
    let mut ends = Vec::new();
    let steps = std::iter::once((body.cut, None)).chain(body.region.iter().map(|&b| (b, Some(b))));
    for (b, copied) in steps.collect::<Vec<_>>() {
        let to = match copied {
            None => entry,
            Some(b) => {
                let to = map[&b];
                let preds = f.blocks[b as usize].preds.clone();
                let door = doors.get(&b).copied();
                let new = |p: &At| door.or(detours.get(p).copied()).unwrap_or_else(|| if *p == body.cut { entry } else { map[p] });
                f.blocks[to as usize].preds = preds.iter().map(new).collect();
                if !ways.contains_key(&b) && let Some(way) = ways.get(&g.idom[b as usize]).cloned() {
                    ways.insert(b, way);
                }
                let fork = forks.remove(&b).map(|fork| (preds.iter().position(|&p| p == fork.other).unwrap(), fork));
                for p in f.blocks[b as usize].phis.clone() {
                    if froms[0].contains_key(&p) {
                        continue;
                    }
                    let (ty, old) = (f.ty(p), Args::from_slice(f.args(p)));
                    let mut first: Option<(Args, V)> = None;
                    for (ply, swap) in swaps.iter_mut().enumerate() {
                        let mut args: Args = old.iter().map(|&a| swap.map(f, a)).collect();
                        if let Some((at, Fork { middle, on, .. })) = &fork {
                            match middle {
                                None => args[1 - at] = f.select(on[ply], args[1 - at], args[*at]),
                                Some(middle) if args[0] != args[1] => {
                                    let (hole, came) = (f.undef(ty), args[1 - at]);
                                    let held = f.phi(*middle, ty);
                                    f.insts[held.0 as usize].args = Args::from_slice(&[hole, came]);
                                    args[1 - at] = held;
                                    args[*at] = f.select(on[ply], held, args[*at]);
                                }
                                Some(_) => {}
                            }
                        }
                        let own = match &first {
                            Some((known, own)) if *known == args => *own,
                            _ if args.iter().all(|&a| a == args[0]) => args[0],
                            _ => {
                                let own = f.phi(to, ty);
                                f.insts[own.0 as usize].args = args.clone();
                                own
                            }
                        };
                        first.get_or_insert((args, own));
                        swap.keep(p, own);
                    }
                }
                let way = ways.get(&b).cloned();
                for v in f.blocks[b as usize].body.clone() {
                    let shown = shows(f.op(v));
                    if shown && !outs.contains(&v) || froms[0].contains_key(&v) {
                        continue;
                    }
                    let (op, ty, exact, guard) = {
                        let inst = &f.insts[v.0 as usize];
                        (inst.op, inst.ty, inst.exact, inst.guard)
                    };
                    let old = Args::from_slice(f.args(v));
                    let mut first: Option<(Args, Option<V>, V)> = None;
                    for (ply, swap) in swaps.iter_mut().enumerate() {
                        let mut args: Args = old.iter().map(|&a| swap.map(f, a)).collect();
                        let mut guard = guard.map(|g| swap.map(f, g)).filter(|&g| !f.is(g, 1));
                        if let Some(way) = way.as_ref().filter(|_| !speculative(op)) {
                            guard = Some(guard.map_or(way[ply], |g| f.and(g, way[ply])));
                        }
                        if matches!(op, Op::Memory { .. }) && let Some(on) = guard.take() {
                            args[1] = f.and(args[1], on);
                        }
                        let own = match &first {
                            Some((known, on, own)) if !shown && *known == args && *on == guard => *own,
                            _ => {
                                let own = f.anchor(to, op, ty, &args);
                                f.insts[own.0 as usize].exact = exact;
                                f.only_where(own, guard);
                                if shown {
                                    made[ply].insert(own);
                                }
                                own
                            }
                        };
                        first.get_or_insert((args, guard, own));
                        swap.keep(v, own);
                    }
                }
                to
            }
        };
        let end = if copied.is_some() { f.blocks[b as usize].end } else { body.end };
        let ahead = |to: At| place.get(&to).is_some_and(|&at| copied.is_none_or(|b| at > place[&b]));
        f.blocks[to as usize].end = match end {
            End::Stop | End::Open => {
                ends.push(to);
                End::Open
            }
            End::Jump(next) if ahead(next) => End::Jump(detours.get(&b).copied().unwrap_or(map[&next])),
            End::If(c, yes, no) if ahead(yes) && ahead(no) => {
                let on: Vec<V> = swaps.iter_mut().map(|swap| swap.map(f, c)).collect();
                if yes == no || even_of(f, even, c) || on.iter().all(|&own| own == on[0]) {
                    End::If(on[0], map[&yes], map[&no])
                } else {
                    let Arms { join, yes: first, no: second } = arms(f, g, &body.region, b, yes, no)?;
                    let idle = |f: &Func, side: At, last: Option<At>| {
                        last.is_none_or(|last| {
                            let shut = |&v: &V| shows(f.op(v)) && !outs.contains(&v) || froms[0].contains_key(&v);
                            last == side && f.blocks[side as usize].body.iter().all(shut)
                        })
                    };
                    let off: Vec<V> = on.iter().map(|&own| f.not(own)).collect();
                    let within = |f: &mut Func, on: &[V]| -> Vec<V> {
                        match ways.get(&b) {
                            Some(way) => on.iter().zip(way).map(|(&own, &way)| f.and(own, way)).collect(),
                            None => on.to_vec(),
                        }
                    };
                    let (taking, leaving) = (within(f, &on), within(f, &off));
                    let any = |f: &mut Func, on: &[V]| on.iter().copied().reduce(|a, b| f.or(a, b)).unwrap();
                    let (taken, rest) = (any(f, &taking), any(f, &leaving));
                    for (side, way) in [(yes, taking), (no, leaving)] {
                        if side != join {
                            ways.insert(side, way);
                        }
                    }
                    if idle(f, no, second) {
                        forks.insert(join, Fork { other: second.unwrap_or(b), middle: None, on });
                        End::If(taken, map[&yes], map[&no])
                    } else if idle(f, yes, first) {
                        forks.insert(join, Fork { other: first.unwrap_or(b), middle: None, on: off });
                        End::If(rest, map[&no], map[&yes])
                    } else {
                        let (last, other) = (first?, second?);
                        let middle = f.block();
                        f.blocks[middle as usize].preds = vec![to, map[&last]];
                        f.blocks[middle as usize].end = End::If(rest, map[&no], map[&join]);
                        detours.insert(last, middle);
                        doors.insert(no, middle);
                        forks.insert(join, Fork { other, middle: Some(middle), on });
                        End::If(taken, map[&yes], middle)
                    }
                }
            }
            _ => return None,
        };
    }
    Some((ends, made))
}

/// Lanes past the count do the last one again, and write the same values to the same place.
fn visit_plied(
    f: &mut Func,
    (at, join): (At, At),
    parts: &Parts<'_>,
    outs: &[V],
    lanes: &[V],
    on: V,
    opts: &ShaderOptions,
) -> Option<Vec<HashSet<V>>> {
    let index = f.u(Op::Input(Input::Index), &[]);
    let count = parts.counts[usize::from(per_primitive(f.op(outs[0])))];
    let own = f.b(Op::UCmp(Cmp::Gt), &[count, index]);
    let mut facts = Facts::default();
    learn(f, &mut facts, own, true);
    let facts: Vec<(V, V)> = facts.into_iter().map(|(v, on)| (v, f.yes(on))).collect();
    let froms: Vec<HashMap<V, V>> = lanes
        .iter()
        .map(|&lane| {
            let mut from = parts.known.clone();
            renumber(f, &mut from, index, lane, opts);
            from.extend(facts.iter().copied());
            from
        })
        .collect();
    let entry = f.block();
    let (ends, made) = braid(f, parts.body, entry, &froms, outs, parts.even)?;
    f.end(at, End::If(on, entry, join));
    for last in ends {
        f.end(last, End::Jump(join));
    }
    Some(made)
}

fn held_back(f: &mut Func, lanes: &[V], count: V) -> Vec<V> {
    let less = f.word(u32::MAX);
    let last = f.u(Op::IAdd, &[count, less]);
    lanes.iter().map(|&lane| f.u(Op::UMin, &[lane, last])).collect()
}

fn visit(f: &mut Func, (at, join): (At, At), parts: &Parts<'_>, outs: &[V], (lane, on): (V, V), opts: &ShaderOptions) {
    let index = f.u(Op::Input(Input::Index), &[]);
    let count = parts.counts[usize::from(per_primitive(f.op(outs[0])))];
    let own = f.b(Op::UCmp(Cmp::Gt), &[count, index]);
    let guard = f.insts[outs[0].0 as usize].guard;
    let same = outs.iter().all(|v| f.insts[v.0 as usize].guard == guard);
    let guard = guard.filter(|_| same);
    let mut from = parts.known.clone();
    renumber(f, &mut from, index, lane, opts);
    let on = match guard.filter(|&guard| guard != own) {
        Some(guard) => {
            let guard = Swap::new(&from).map(f, guard);
            f.and(on, guard)
        }
        None => on,
    };
    let entry = f.block();
    f.end(at, End::If(on, entry, join));
    let mut facts = Facts::default();
    if let Some(guard) = guard {
        learn(f, &mut facts, guard, true);
    }
    learn(f, &mut facts, own, true);
    for (v, on) in facts {
        let on = f.yes(on);
        from.insert(v, on);
    }
    for last in copy(f, parts.body, entry, from, outs, same, None).0 {
        f.end(last, End::Jump(join));
    }
}

fn carried(f: &mut Func, (at, join): (At, At), corners: usize, own: Option<&HashSet<V>>) -> Args {
    let (zero, no) = (f.word(0), f.yes(false));
    let none: Args = std::iter::repeat_n(zero, corners).chain([no]).collect();
    let g = Graph::of(f);
    let mut held: HashMap<At, Args> = HashMap::from_iter([(at, none.clone())]);
    let mut met: Vec<(At, Args)> = Vec::new();
    for &b in g.order.iter().filter(|&&b| b != at && g.dominates(at, b)) {
        let preds = f.blocks[b as usize].preds.clone();
        let mut now = if let [only] = preds[..] {
            held.get(&only).unwrap_or(&none).clone()
        } else {
            let phis: Args = none
                .iter()
                .map(|&v| {
                    let ty = f.ty(v);
                    f.phi(b, ty)
                })
                .collect();
            met.push((b, phis.clone()));
            phis
        };
        let body = std::mem::take(&mut f.blocks[b as usize].body);
        let mut kept = Vec::with_capacity(body.len());
        for v in body {
            if f.op(v) != Op::Triangle || own.is_some_and(|own| !own.contains(&v)) {
                kept.push(v);
                continue;
            }
            let mut next = Args::from_slice(f.args(v));
            next.remove(corners);
            if let Some(on) = f.insts[v.0 as usize].guard {
                for (to, &was) in next.iter_mut().zip(&now) {
                    *to = f.select(on, *to, was);
                }
            }
            now = next;
        }
        f.blocks[b as usize].body = kept;
        held.insert(b, now);
    }
    for (b, phis) in met {
        let preds = f.blocks[b as usize].preds.clone();
        for (k, phi) in phis.into_iter().enumerate() {
            f.insts[phi.0 as usize].args = preds.iter().map(|from| held.get(from).unwrap_or(&none)[k]).collect();
        }
    }
    held.remove(&join).unwrap_or(none)
}

fn shape(f: &mut Func, k: u32) -> V {
    f.u(Op::Push((MESH_SHAPE_WORD + k) as u8), &[])
}

fn tell_corners(f: &mut Func, start: usize, opts: &ShaderOptions) {
    let wide = row(opts);
    for b in start..f.blocks.len() {
        let body = std::mem::take(&mut f.blocks[b].body);
        for v in body {
            f.blocks[b].body.push(v);
            if f.op(v) != Op::Position {
                continue;
            }
            let [x, y, w, lane] = [0, 1, 3, 4].map(|k| f.args(v)[k]);
            let guard = f.insts[v.0 as usize].guard;
            let low = f.f(Op::FNeg, &[w]);
            let none = f.word(0);
            let mut code = none;
            for (bit, value, limit, side) in [(1, x, low, Cmp::Lt), (2, x, w, Cmp::Gt), (4, y, low, Cmp::Lt), (8, y, w, Cmp::Gt)] {
                let out = f.b(Op::FCmp(side, true), &[value, limit]);
                let bit = f.word(bit);
                let bit = f.select(out, bit, none);
                code = f.u(Op::Or, &[code, bit]);
            }
            let over = f.f(Op::Rcp, &[w]);
            let (zero, widest) = (f.float(0.0), f.float(WIDEST));
            let mut even = f.b(Op::FCmp(Cmp::Gt, true), &[w, zero]);
            let place = [(x, 0), (y, 1)].map(|(value, k)| {
                let (scale, middle) = (shape(f, k), shape(f, 2 + k));
                let (scale, middle) = (f.cast(scale, Ty::F32), f.cast(middle, Ty::F32));
                let value = f.f(Op::FMul, &[value, over]);
                let value = f.f(Op::Fma, &[value, scale, middle]);
                let far = f.f(Op::FAbs, &[value]);
                let near = f.b(Op::FCmp(Cmp::Lt, true), &[far, widest]);
                even = f.and(even, near);
                f.cast(value, Ty::U32)
            });
            let uneven = f.word(UNEVEN);
            let uneven = f.select(even, none, uneven);
            let code = f.u(Op::Or, &[code, uneven]);
            for (k, value) in (0..).zip([code, place[0], place[1]]) {
                let first = f.word(k * wide);
                let at = f.u(Op::IAdd, &[lane, first]);
                let told = f.anchor(b as At, Op::StoreShared, Ty::None, &[at, value]);
                f.insts[told.0 as usize].guard = guard;
            }
        }
    }
}

fn faces(f: &mut Func, b: At, ends: &[V], opts: &ShaderOptions) -> (V, [V; 3]) {
    let (wide, most) = (row(opts), f.word(limits(opts)[0] - 1));
    let corners = [0, 1, 2].map(|k| {
        let at = f.u(Op::UMin, &[ends[k], most]);
        [0, 1, 2].map(|k| {
            let first = f.word(k * wide);
            let at = f.u(Op::IAdd, &[at, first]);
            f.anchor(b, Op::LoadShared, Ty::U32, &[at])
        })
    });
    let flags = shape(f, 4);
    let has = |f: &mut Func, word: V, bits: u32| {
        let (bits, zero) = (f.word(bits), f.word(0));
        let word = f.u(Op::And, &[word, bits]);
        f.b(Op::UCmp(Cmp::Ne), &[word, zero])
    };
    let join = |f: &mut Func, op: Op| {
        let pair = f.u(op, &[corners[0][0], corners[1][0]]);
        f.u(op, &[pair, corners[2][0]])
    };
    let (all, any) = (join(f, Op::And), join(f, Op::Or));
    let beyond = has(f, all, OUTSIDE);
    let may = has(f, flags, CULL_OUTSIDE);
    let beyond = f.and(beyond, may);
    let uneven = has(f, any, UNEVEN);
    let even = f.not(uneven);

    let [x, y] = [1, 2].map(|row| [0, 1, 2].map(|k| f.cast(corners[k][row], Ty::F32)));
    let minus = |f: &mut Func, a: V, b: V| {
        let b = f.f(Op::FNeg, &[b]);
        f.f(Op::FAdd, &[a, b])
    };
    let sides = [(x, 1), (y, 1), (x, 2), (y, 2)].map(|(of, k)| minus(f, of[k], of[0]));
    let [ax, ay, bx, by] = sides;
    let cross = f.f(Op::FMul, &[bx, ay]);
    let cross = f.f(Op::FNeg, &[cross]);
    let area = f.f(Op::Fma, &[ax, by, cross]);
    let reach = sides.map(|side| f.f(Op::FAbs, &[side]));
    let reach = reach.into_iter().reduce(|a, b| f.f(Op::FAdd, &[a, b])).unwrap();
    let snap = f.float(SNAP);
    let slack = f.f(Op::FMul, &[reach, snap]);
    let under = f.f(Op::FNeg, &[slack]);
    let mut gone = beyond;
    for (side, limit, bit) in [(Cmp::Gt, slack, CULL_AHEAD), (Cmp::Lt, under, CULL_BEHIND)] {
        let turned = f.b(Op::FCmp(side, true), &[area, limit]);
        let may = has(f, flags, bit);
        let turned = f.and(turned, may);
        let turned = f.and(turned, even);
        gone = f.or(gone, turned);
    }
    let may = has(f, flags, CULL_SMALL);
    let may = f.and(may, even);
    for of in [x, y] {
        let [low, high] = [Op::FMin, Op::FMax].map(|op| {
            let pair = f.f(op, &[of[0], of[1]]);
            f.f(op, &[pair, of[2]])
        });
        let low = minus(f, low, snap);
        let high = f.f(Op::FAdd, &[high, snap]);
        let [low, high] = [low, high].map(|side| f.f(Op::Floor, &[side]));
        let between = f.b(Op::FCmp(Cmp::Eq, true), &[low, high]);
        let between = f.and(between, may);
        gone = f.or(gone, between);
    }
    (f.not(gone), corners.map(|corner| corner[0]))
}

struct Outs<'a> {
    of: &'a [V],
    count: V,
    most: u32,
    listed: Option<V>,
    cull: bool,
}

/// Where more than a pair of laps is left, the plies share one body, and a smaller group goes round as before.
fn crowded(f: &mut Func, at: At, count: V) -> (At, At, At) {
    let (many, few, after) = (f.block(), f.block(), f.block());
    let pair = f.word(PAIR);
    let more = f.b(Op::UCmp(Cmp::Gt), &[count, pair]);
    f.end(at, End::If(more, many, few));
    (many, few, after)
}

fn vertices_of(f: &mut Func, at: At, parts: &Parts<'_>, outs: &Outs<'_>, opts: &ShaderOptions) -> At {
    let plies = plies(f, parts, outs.of, outs.most, opts);
    if plies > 1 {
        let start = f.blocks.len();
        let split = outs.most > PAIR;
        let (many, few, after) = if split { crowded(f, at, outs.count) } else { (at, at, NONE) };
        let held = f.blocks[many as usize].body.len();
        if let Some(end) = vertices_in(f, many, parts, outs, plies, opts) {
            if !split {
                return end;
            }
            let pair = Outs { most: PAIR, ..*outs };
            let last = vertices_in(f, few, parts, &pair, 1, opts).unwrap();
            f.end(end, End::Jump(after));
            f.end(last, End::Jump(after));
            return after;
        }
        f.blocks[many as usize].body.truncate(held);
        f.blocks.truncate(start);
        f.blocks[at as usize].end = End::Open;
    }
    vertices_in(f, at, parts, outs, 1, opts).unwrap()
}

fn vertices_in(f: &mut Func, at: At, parts: &Parts<'_>, outs: &Outs<'_>, plies: u32, opts: &ShaderOptions) -> Option<At> {
    let Outs { of, count, most, listed, cull } = *outs;
    let start = f.blocks.len();
    let lap = Lap::open(f, at, count, most, plies);
    let join = f.block();
    let on = lap.within(f, count);
    let vertex = |f: &mut Func, lane: V| match listed {
        None => lane,
        Some(list) => {
            let from = f.u(Op::IAdd, &[lane, list]);
            let lane = f.anchor(lap.at, Op::LoadShared, Ty::U32, &[from]);
            let last = f.word(LAST_VERTEX);
            f.u(Op::And, &[lane, last])
        }
    };
    if plies == 1 {
        let lane = vertex(f, lap.lane);
        visit(f, (lap.at, join), parts, of, (lane, on), opts);
    } else {
        let lanes = lap.lanes(f);
        let lanes: Vec<V> = held_back(f, &lanes, count).into_iter().map(|lane| vertex(f, lane)).collect();
        visit_plied(f, (lap.at, join), parts, of, &lanes, on, opts)?;
    }
    if cull {
        tell_corners(f, start, opts);
    }
    let zero = f.word(0);
    Some(lap.close(f, join, zero).0)
}

struct Faces<'a> {
    of: &'a [V],
    beside: &'a [V],
    counts: [V; 2],
    most: u32,
    cull: bool,
    marks: bool,
}

fn triangles_of(f: &mut Func, at: At, parts: &Parts<'_>, faces: &Faces<'_>, opts: &ShaderOptions) -> (At, V) {
    let plies = plies(f, parts, faces.of, faces.most, opts);
    if plies > 1 {
        let start = f.blocks.len();
        let split = faces.most > PAIR;
        let (many, few, after) = if split { crowded(f, at, faces.counts[1]) } else { (at, at, NONE) };
        if let Some((end, total)) = triangles_in(f, many, parts, faces, plies, opts) {
            if !split {
                return (end, total);
            }
            let pair = Faces { most: PAIR, ..*faces };
            let (last, less) = triangles_in(f, few, parts, &pair, 1, opts).unwrap();
            f.end(end, End::Jump(after));
            f.end(last, End::Jump(after));
            let sum = f.phi(after, Ty::U32);
            f.insts[sum.0 as usize].args = Args::from_slice(&[total, less]);
            return (after, sum);
        }
        f.blocks.truncate(start);
        f.blocks[at as usize].end = End::Open;
    }
    triangles_in(f, at, parts, faces, 1, opts).unwrap()
}

fn triangles_in(f: &mut Func, at: At, parts: &Parts<'_>, all: &Faces<'_>, plies: u32, opts: &ShaderOptions) -> Option<(At, V)> {
    let Faces { of, beside, counts: [vertices, primitives], most, cull, marks } = *all;
    let corners = f.args(of[0]).len() - 2;
    let (yes, seen) = (f.yes(true), f.word(SEEN));
    let lap = Lap::open(f, at, primitives, most, plies);
    let join = f.block();
    let on = lap.within(f, primitives);
    let lanes = lap.lanes(f);
    let made = if plies == 1 {
        visit(f, (lap.at, join), parts, of, (lap.lane, on), opts);
        None
    } else {
        let held = held_back(f, &lanes, primitives);
        Some(visit_plied(f, (lap.at, join), parts, of, &held, on, opts)?)
    };
    let mut found = Vec::new();
    for (ply, &lane) in lanes.iter().enumerate() {
        let mut ends = carried(f, (lap.at, join), corners, made.as_ref().map(|made| &made[ply]));
        let mut live = ends.pop().unwrap();
        if made.is_some() {
            let own = f.b(Op::UCmp(Cmp::Gt), &[primitives, lane]);
            live = f.and(live, own);
        }
        for &end in &ends {
            let real = f.b(Op::UCmp(Cmp::Lt), &[end, vertices]);
            live = f.and(live, real);
        }
        let mut codes = Vec::new();
        if cull {
            let (seen, own) = faces(f, join, &ends, opts);
            live = f.and(live, seen);
            codes.extend(own);
        }
        found.push((lane, ends, live, codes));
    }
    let mut more = lap.total;
    let mut placed = Vec::new();
    for (_, _, live, _) in &found {
        let (place, next) = lap.pack(f, join, *live, more);
        placed.push(place);
        more = next;
    }
    let mut from = join;
    for ((lane, ends, live, codes), place) in found.into_iter().zip(placed) {
        let (put, next) = (f.block(), f.block());
        f.end(from, End::If(live, put, next));
        let shown: Args = ends.iter().copied().chain([place, yes]).collect();
        f.anchor(put, Op::Triangle, Ty::None, &shown);
        if marks {
            for (&end, code) in ends.iter().zip(codes) {
                let code = f.u(Op::Or, &[code, seen]);
                f.anchor(put, Op::StoreShared, Ty::None, &[end, code]);
            }
        }
        if beside.is_empty() {
            f.end(put, End::Jump(next));
        } else {
            let start = f.blocks.len();
            visit(f, (put, next), parts, beside, (lane, yes), opts);
            for b in start..f.blocks.len() {
                for v in f.blocks[b].body.clone() {
                    if per_primitive(f.op(v)) {
                        *f.insts[v.0 as usize].args.last_mut().unwrap() = place;
                    }
                }
            }
        }
        from = next;
    }
    Some(lap.close(f, from, more))
}

fn meshlet(f: &mut Func, mut at: At, parts: &Parts<'_>, vertex: Vec<V>, triangle: Vec<V>, opts: &ShaderOptions) -> At {
    let most = limits(opts);
    let [vertices, primitives] = parts.counts.map(|v| Swap::new(parts.known).map(f, v));
    let (zero, seen) = (f.word(0), f.word(SEEN));
    let cull = culls(opts) && vertex.iter().any(|&v| f.op(v) == Op::Position);
    let (first, later): (Vec<V>, Vec<V>) = if cull && worth_apart(f, &vertex, parts.known) {
        vertex.into_iter().partition(|&v| placed(f.op(v)))
    } else {
        (vertex, Vec::new())
    };
    if !first.is_empty() {
        at = vertices_of(f, at, parts, &Outs { of: &first, count: vertices, most: most[0], listed: None, cull }, opts);
    }

    let (faced, beside): (Vec<V>, Vec<V>) = triangle.into_iter().partition(|&v| f.op(v) == Op::Triangle);
    let counts = [vertices, primitives];
    let faces = Faces { of: &faced, beside: &beside, counts, most: most[1], cull, marks: !later.is_empty() };
    let (after, total) = triangles_of(f, at, parts, &faces, opts);
    f.anchor(after, Op::Counts, Ty::None, &[vertices, total]);
    if later.is_empty() {
        return after;
    }

    if most[0] <= LANES {
        let lap = Lap::open(f, after, vertices, most[0], 1);
        let own = lap.within(f, vertices);
        let code = f.anchor(lap.at, Op::LoadShared, Ty::U32, &[lap.lane]);
        let used = f.u(Op::And, &[code, seen]);
        let used = f.b(Op::UCmp(Cmp::Ne), &[used, zero]);
        let used = f.and(own, used);
        let join = f.block();
        visit(f, (lap.at, join), parts, &later, (lap.lane, used), opts);
        return join;
    }
    let list = f.word(LIST * row(opts));
    let plies = if opts.target.tunes(super::PLIED_MESHES) { most[0].div_ceil(LANES).next_power_of_two().min(MOST_PLIES) } else { 1 };
    let lap = Lap::open(f, after, vertices, most[0], plies);
    let lanes = lap.lanes(f);
    let used: Vec<V> = lanes
        .iter()
        .map(|&lane| {
            let own = f.b(Op::UCmp(Cmp::Gt), &[vertices, lane]);
            let code = f.anchor(lap.at, Op::LoadShared, Ty::U32, &[lane]);
            let used = f.u(Op::And, &[code, seen]);
            let used = f.b(Op::UCmp(Cmp::Ne), &[used, zero]);
            f.and(own, used)
        })
        .collect();
    let mut more = lap.total;
    let mut placed = Vec::new();
    for &used in &used {
        let (place, next) = lap.pack(f, lap.at, used, more);
        placed.push(place);
        more = next;
    }
    let mut from = lap.at;
    for ((lane, used), place) in lanes.into_iter().zip(used).zip(placed) {
        let (keep, next) = (f.block(), f.block());
        f.end(from, End::If(used, keep, next));
        let to = f.u(Op::IAdd, &[place, list]);
        f.anchor(keep, Op::StoreShared, Ty::None, &[to, lane]);
        f.end(keep, End::Jump(next));
        from = next;
    }
    let (after, total) = lap.close(f, from, more);
    vertices_of(f, after, parts, &Outs { of: &later, count: total, most: most[0], listed: Some(list), cull: false }, opts)
}

fn compose(mut f: Func, opts: &ShaderOptions) -> Result<Func, Refused> {
    let g = Graph::of(&f);
    one_stop(&mut f);
    let mut counts = Vec::new();
    for &b in &g.order {
        let mut body = std::mem::take(&mut f.blocks[b as usize].body);
        counts.extend(body.extract_if(.., |v| f.op(*v) == Op::Counts));
        f.blocks[b as usize].body = body;
    }
    let [counts] = counts[..] else { return refuse("a mesh that tells its counts in several places") };
    let (verts, prims) = (f.args(counts)[0], f.args(counts)[1]);
    for &b in &g.order {
        if f.blocks[b as usize].body.iter().any(|&v| shows(f.op(v))) {
            let rest = split(&mut f, b, 0);
            f.end(b, End::Jump(rest));
        }
    }
    let g = Graph::of(&f);
    let live = needed(&f, &g.order);
    let even = evenness(&f, Among::Group, true);
    let nest = nesting(&f, &g.loops(&f));
    let mut shown = Vec::new();
    let mut exit = NONE;
    for &b in &g.order {
        shown.extend(f.blocks[b as usize].body.iter().copied().filter(|&v| shows(f.op(v))).map(|v| (b, v)));
        if f.blocks[b as usize].end == End::Stop {
            exit = b;
        }
    }
    if exit == NONE || shown.is_empty() {
        return refuse("a mesh that shows nothing");
    }
    if !even[verts.0 as usize] || !even[prims.0 as usize] {
        return refuse("a mesh whose counts differ between lanes");
    }
    let fits = |s: At| {
        nest[s as usize] == 0
            && shown.iter().all(|&(b, _)| b != s && g.dominates(s, b))
            && ready(&f, &g, verts, s)
            && ready(&f, &g, prims, s)
            && g.order.iter().filter(|&&b| b == s || !g.dominates(s, b)).all(|&b| {
                let block = &f.blocks[b as usize];
                block.phis.iter().chain(&block.body).all(|&v| !live[v.0 as usize] || even[v.0 as usize])
            })
    };
    let mut cut = Some(exit);
    while let Some(at) = cut.filter(|&at| !fits(at)) {
        cut = (at != 0).then(|| g.idom[at as usize]);
    }
    let (mut at, body, known) = match cut {
        Some(cut) => {
            let region = g.order.iter().copied().filter(|&b| b != cut && g.dominates(cut, b)).collect();
            let end = f.blocks[cut as usize].end;
            let body = Body::take(&mut f, cut, end, region);
            (cut, body, HashMap::default())
        }
        None if ready(&f, &g, verts, exit) && ready(&f, &g, prims, exit) => {
            let same: Vec<V> = (0..live.len() as u32)
                .map(V)
                .filter(|&v| {
                    let home = f.insts[v.0 as usize].home;
                    live[v.0 as usize] && home != NOWHERE && g.reached(home) && g.dominates(home, exit) && even[v.0 as usize]
                })
                .collect();
            let first = split(&mut f, 0, 0);
            f.blocks[first as usize].preds = vec![0];
            let region: Vec<At> = g.order.iter().map(|&b| if b == 0 { first } else { b }).collect();
            let body = Body::take(&mut f, 0, End::Jump(first), region);
            let entry = f.block();
            let (ends, mut known) = copy(&mut f, &body, entry, HashMap::default(), &[], false, None);
            let [last] = ends[..] else { return refuse("a mesh that ends in several places") };
            f.blocks[0].end = End::Jump(entry);
            f.blocks[entry as usize].preds.push(0);
            known.retain(|v, _| same.contains(v));
            (last, body, known)
        }
        None => return refuse("a mesh that shows before it counts"),
    };
    let native = opts.target.nvk_ir && !streams(opts);
    if native {
        holds(&f, &shown, opts)?;
    }
    let (vertex, triangle): (Vec<V>, Vec<V>) = shown.into_iter().map(|x| x.1).partition(|&v| !per_primitive(f.op(v)));
    if !triangle.iter().any(|&v| f.op(v) == Op::Triangle) {
        return refuse("primitives with no corners");
    }
    if lean(opts) {
        let parts = Parts { body: &body, known: &known, counts: [verts, prims], even: &even };
        at = meshlet(&mut f, at, &parts, vertex, triangle, opts);
    } else {
        let mut real = verts;
        if !streams(opts) {
            let mut swap = Swap::new(&known);
            let counts = [verts, prims].map(|v| swap.map(&mut f, v));
            f.anchor(at, Op::Counts, Ty::None, &counts);
            real = counts[0];
        }
        let most = limits(opts);
        for (outs, count, most) in [(vertex, verts, most[0]), (triangle, prims, most[1])] {
            if outs.is_empty() {
                continue;
            }
            let start = f.blocks.len();
            let bound = native && per_primitive(f.op(outs[0]));
            at = section(&mut f, at, &body, &known, &outs, count, most, opts)?;
            if bound {
                mark_corners(&mut f, start, real);
            }
        }
    }
    f.blocks[at as usize].end = End::Stop;
    prune(&mut f);
    Ok(f)
}

fn gather(mut f: Func, opts: &ShaderOptions) -> Result<Func, Refused> {
    one_stop(&mut f);
    let g = Graph::of(&f);
    let (mut counts, mut shown) = (Vec::new(), Vec::new());
    for &b in &g.order {
        let mut body = std::mem::take(&mut f.blocks[b as usize].body);
        counts.extend(body.extract_if(.., |v| f.op(*v) == Op::Counts).map(|v| (b, v)));
        shown.extend(body.iter().copied().filter(|&v| shows(f.op(v))).map(|v| (b, v)));
        f.blocks[b as usize].body = body;
    }
    let [(home, counts)] = counts[..] else { return refuse("a mesh that tells its counts in several places") };
    let told = [f.args(counts)[0], f.args(counts)[1]];
    let even = evenness(&f, Among::Group, true);
    if told.iter().any(|&n| !even[n.0 as usize]) {
        return refuse("a mesh whose counts differ between lanes");
    }
    if shown.iter().any(|&(b, _)| told.iter().any(|&n| !ready(&f, &g, n, b))) {
        return refuse("a mesh that shows before it counts");
    }
    let Some(corners) = shown.iter().find(|&&(_, v)| f.op(v) == Op::Triangle).map(|&(_, v)| f.args(v).len() - 2) else {
        return refuse("primitives with no corners");
    };
    if !streams(opts) {
        if opts.target.nvk_ir {
            holds(&f, &shown, opts)?;
        }
        if !opts.target.nvk_ir && !told_by_waves(&f, &g, home) {
            return refuse("a mesh that tells its counts in some lanes only");
        }
        f.anchor(home, Op::Counts, Ty::None, &told);
    }
    let most = limits(opts)[1];
    let index = f.u(Op::Input(Input::Index), &[]);
    let own = told.map(|n| f.b(Op::UCmp(Cmp::Gt), &[n, index]));
    let fits = (threads(opts) > most).then(|| {
        let most = f.word(most);
        f.b(Op::UCmp(Cmp::Gt), &[most, index])
    });
    for &(_, v) in &shown {
        let op = f.op(v);
        let own = own[usize::from(per_primitive(op))];
        let on = if op == Op::Triangle {
            let last = f.args(v).len() - 1;
            let alive = f.and(f.args(v)[last], own);
            f.insts[v.0 as usize].args[last] = alive;
            if !streams(opts) {
                live_corners(&mut f, v, told[0]);
            }
            fits
        } else {
            Some(own)
        };
        let guard = f.insts[v.0 as usize].guard;
        f.insts[v.0 as usize].guard = match (guard, on) {
            (Some(guard), Some(on)) => Some(f.and(guard, on)),
            (guard, on) => guard.or(on),
        };
    }
    let first = split(&mut f, 0, 0);
    f.blocks[first as usize].preds = vec![0];
    if !streams(opts) {
        let outs: Vec<V> = shown.into_iter().map(|(_, v)| v).collect();
        let region = g.order.iter().map(|&b| if b == 0 { first } else { b }).collect();
        let body = Body::take(&mut f, 0, End::Jump(first), region);
        warps(&mut f, body, &outs, index, corners, fits, opts);
        return Ok(f);
    }
    f.blocks[0].end = End::Jump(first);
    fill(&mut f, 0, index, corners, fits);
    Ok(f)
}

fn told_by_waves(f: &Func, g: &Graph, home: At) -> bool {
    let even = evenness(f, Among::Wave, true);
    let mut at = home;
    while at != 0 {
        at = g.idom[at as usize];
        if let End::If(c, yes, no) = f.blocks[at as usize].end
            && yes != no
            && !even[c.0 as usize]
        {
            return false;
        }
    }
    true
}

fn turns(f: &mut Func, at: At, after: At, count: impl FnOnce(&mut Func) -> V) -> (At, At, V) {
    let head = f.block();
    let latch = f.block();
    let inside = f.block();
    f.end(at, End::Jump(head));
    f.end(latch, End::Jump(head));
    let base = f.phi(head, Ty::U32);
    let (zero, step) = (f.word(0), f.word(LANES));
    let more = f.u(Op::IAdd, &[base, step]);
    f.insts[base.0 as usize].args = Args::from_slice(&[zero, more]);
    let count = count(f);
    let on = f.b(Op::UCmp(Cmp::Gt), &[count, base]);
    f.end(head, End::If(on, inside, after));
    let thread = f.u(Op::Input(Input::Thread), &[]);
    (inside, latch, f.u(Op::IAdd, &[base, thread]))
}

fn renumber(f: &mut Func, from: &mut HashMap<V, V>, index: V, lane: V, opts: &ShaderOptions) {
    from.insert(index, lane);
    let shift = if opts.wave64 { 6 } else { 5 };
    let (mask, shift) = (f.word((1 << shift) - 1), f.word(shift));
    let (in_wave, wave) = (f.u(Op::Input(Input::LaneInWave), &[]), f.u(Op::Input(Input::MeshWave), &[]));
    from.insert(in_wave, f.u(Op::And, &[lane, mask]));
    from.insert(wave, f.u(Op::Shr, &[lane, shift]));
}

fn warps(f: &mut Func, body: Body, outs: &[V], index: V, corners: usize, fits: Option<V>, opts: &ShaderOptions) {
    let after = f.block();
    let (inside, latch, lane) = turns(f, 0, after, |f| f.word(threads(opts)));
    let mut from = HashMap::default();
    renumber(f, &mut from, index, lane, opts);
    let fits = fits.map(|v| Swap::new(&from).map(f, v));
    let ends = copy(f, &body, inside, from, outs, false, None).0;
    fill(f, inside, lane, corners, fits);
    for last in ends {
        f.end(last, End::Jump(latch));
    }
    f.blocks[after as usize].end = End::Stop;
    prune(f);
}

fn section(
    f: &mut Func,
    at: At,
    body: &Body,
    known: &HashMap<V, V>,
    outs: &[V],
    count: V,
    most: u32,
    opts: &ShaderOptions,
) -> Result<At, Refused> {
    let stream = streams(opts);
    let index = f.u(Op::Input(Input::Index), &[]);
    let own = f.b(Op::UCmp(Cmp::Gt), &[count, index]);
    let guard = f.insts[outs[0].0 as usize].guard;
    let same = outs.iter().all(|v| f.insts[v.0 as usize].guard == guard);
    let triangles = per_primitive(f.op(outs[0]));
    let guard = guard.filter(|_| same);
    let corners = outs.iter().find(|&&v| f.op(v) == Op::Triangle).map_or(0, |&v| f.args(v).len() - 2);

    let after = f.block();
    let inside;
    let next;
    let lane;
    if !stream && most > LANES {
        (inside, next, lane) = turns(f, at, after, |f| Swap::new(known).map(f, count));
    } else {
        inside = if stream && triangles && threads(opts) > most {
            let room = f.block();
            let most = f.word(most);
            let fits = f.b(Op::UCmp(Cmp::Gt), &[most, index]);
            f.end(at, End::If(fits, room, after));
            room
        } else {
            at
        };
        next = after;
        lane = if stream { index } else { f.u(Op::Input(Input::Thread), &[]) };
    }
    let mut from = known.clone();
    if lane != index {
        renumber(f, &mut from, index, lane, opts);
    }
    let moved = from.clone();
    let bare = |f: &mut Func, v: V| Swap::new(&moved).map(f, v);

    let proven = guard.is_none_or(|g| g == own);
    let wrap = match guard {
        Some(guard) if !proven && !triangles => f.and(own, guard),
        Some(guard) if stream => guard,
        _ => own,
    };
    let alive = guard.filter(|_| triangles && !stream && !proven).map(|g| bare(f, g));
    let entry = f.block();
    let on = bare(f, wrap);
    if stream && triangles {
        let gone = f.block();
        blank(f, gone, lane, corners, None);
        f.end(inside, End::If(on, entry, gone));
        f.end(gone, End::Jump(next));
    } else {
        f.end(inside, End::If(on, entry, next));
    }
    let mut facts = Facts::default();
    if let Some(guard) = guard {
        learn(f, &mut facts, guard, true);
    }
    learn(f, &mut facts, own, true);
    for (v, on) in facts {
        let on = f.yes(on);
        from.insert(v, on);
    }
    let ends = copy(f, body, entry, from, outs, same, alive).0;
    if triangles {
        fill(f, entry, lane, corners, None);
    }
    for last in ends {
        f.end(last, End::Jump(next));
    }
    Ok(after)
}

fn copy(f: &mut Func, body: &Body, entry: At, mut from: HashMap<V, V>, outs: &[V], free: bool, alive: Option<V>) -> (Vec<At>, HashMap<V, V>) {
    let map: HashMap<At, At> = body.region.iter().map(|&b| (b, f.block())).collect();
    let mut phis = Vec::new();
    let mut made = Vec::new();
    for &b in &body.region {
        let to = map[&b];
        for p in f.blocks[b as usize].phis.clone() {
            if from.contains_key(&p) {
                continue;
            }
            let ty = f.ty(p);
            let own = f.phi(to, ty);
            from.insert(p, own);
            phis.push((b, p, own));
        }
        for v in f.blocks[b as usize].body.clone() {
            if shows(f.op(v)) && !outs.contains(&v) || from.contains_key(&v) {
                continue;
            }
            let (op, ty, exact) = (f.op(v), f.ty(v), f.insts[v.0 as usize].exact);
            let own = f.anchor(to, op, ty, &[]);
            f.insts[own.0 as usize].exact = exact;
            from.insert(v, own);
            made.push((v, own));
        }
    }
    let mut swap = Swap::new(&from);
    for (v, own) in made {
        let old = Args::from_slice(f.args(v));
        let mut args: Args = old.iter().map(|&a| swap.map(f, a)).collect();
        let shown = shows(f.op(v));
        if let (Op::Triangle, Some(alive)) = (f.op(v), alive) {
            let last = args.pop().unwrap();
            args.push(f.and(last, alive));
        }
        f.insts[own.0 as usize].args = args;
        let guard = f.insts[v.0 as usize].guard.filter(|_| !(shown && free));
        f.insts[own.0 as usize].guard = guard.map(|g| swap.map(f, g));
    }
    for (b, p, own) in phis {
        let old = Args::from_slice(f.args(p));
        let args = old.iter().map(|&a| swap.map(f, a)).collect();
        f.insts[own.0 as usize].args = args;
        debug_assert_eq!(old.len(), f.blocks[b as usize].preds.len());
    }
    let mut ends = Vec::new();
    let mut turned = |f: &mut Func, end: End, at: At, ends: &mut Vec<At>| match end {
        End::Jump(to) => End::Jump(map[&to]),
        End::If(c, yes, no) => End::If(swap.map(f, c), map[&yes], map[&no]),
        End::Stop | End::Open => {
            ends.push(at);
            End::Open
        }
    };
    let end = turned(f, body.end, entry, &mut ends);
    f.blocks[entry as usize].end = end;
    for &b in &body.region {
        let to = map[&b];
        let preds = f.blocks[b as usize].preds.iter().map(|p| if *p == body.cut { entry } else { map[p] }).collect();
        f.blocks[to as usize].preds = preds;
        let end = f.blocks[b as usize].end;
        let end = turned(f, end, to, &mut ends);
        f.blocks[to as usize].end = end;
    }
    (ends, from)
}

fn blank(f: &mut Func, at: At, lane: V, corners: usize, on: Option<V>) {
    let (zero, no) = (f.word(0), f.yes(false));
    let args: Args = std::iter::repeat_n(zero, corners).chain([lane, no]).collect();
    let v = f.anchor(at, Op::Triangle, Ty::None, &args);
    f.insts[v.0 as usize].guard = on;
}

fn fill(f: &mut Func, entry: At, lane: V, corners: usize, on: Option<V>) {
    let mut order = vec![entry];
    let mut seen = vec![false; f.blocks.len()];
    seen[entry as usize] = true;
    let mut k = 0;
    while let Some(&b) = order.get(k) {
        k += 1;
        for to in successors(f.blocks[b as usize].end) {
            if !std::mem::replace(&mut seen[to as usize], true) {
                order.push(to);
            }
        }
    }
    let mut shown = vec![false; f.blocks.len()];
    let mut masked = false;
    for &b in &order {
        for &v in f.blocks[b as usize].body.iter().filter(|&&v| f.op(v) == Op::Triangle) {
            shown[b as usize] = true;
            masked |= f.insts[v.0 as usize].guard.is_some();
        }
    }
    let mut ahead = shown.clone();
    let mut behind = vec![false; f.blocks.len()];
    let mut again = true;
    while again {
        again = false;
        for &b in &order {
            for to in successors(f.blocks[b as usize].end) {
                let (next, past) = (ahead[to as usize], shown[b as usize] || behind[b as usize]);
                again |= next && !ahead[b as usize] || past && !behind[to as usize];
                ahead[b as usize] |= next;
                behind[to as usize] |= past;
            }
        }
    }
    let holes: Vec<(At, At)> = order
        .iter()
        .filter_map(|&b| match f.blocks[b as usize].end {
            End::If(_, yes, no) if !shown[b as usize] && ahead[yes as usize] != ahead[no as usize] => {
                Some((b, if ahead[yes as usize] { no } else { yes }))
            }
            _ => None,
        })
        .collect();
    if masked || !ahead[entry as usize] || holes.iter().any(|&(from, _)| behind[from as usize]) {
        blank(f, entry, lane, corners, on);
        return;
    }
    for (from, to) in holes {
        let hole = f.block();
        blank(f, hole, lane, corners, on);
        if let End::If(c, yes, no) = f.blocks[from as usize].end {
            let turn = |at: At| if at == to { hole } else { at };
            f.blocks[from as usize].end = End::If(c, turn(yes), turn(no));
        }
        for p in f.blocks[to as usize].preds.iter_mut().filter(|p| **p == from) {
            *p = hole;
        }
        f.blocks[hole as usize].preds.push(from);
        f.blocks[hole as usize].end = End::Jump(to);
    }
}

fn precise(mut f: Func) -> Func {
    let g = Graph::of(&f);
    let mut stack: Vec<V> = Vec::new();
    for &b in &g.order {
        for &v in &f.blocks[b as usize].body {
            if f.op(v) == Op::Position {
                stack.extend(f.args(v)[..4].iter().copied());
            }
        }
    }
    let mut seen = HashSet::default();
    while let Some(v) = stack.pop() {
        if !seen.insert(v) {
            continue;
        }
        let inst = &mut f.insts[v.0 as usize];
        if matches!(inst.op, Op::Memory { .. } | Op::Title { .. } | Op::Block { .. } | Op::Root { .. }) {
            continue;
        }
        inst.exact |= matches!(inst.ty, Ty::F32 | Ty::Half);
        stack.extend(inst.args.iter().copied());
    }
    f
}

pub(super) fn group_size(f: &Func, opts: &ShaderOptions) -> [u32; 3] {
    let own = f.insts.iter().any(|i| i.op == Op::Input(Input::Thread));
    if own { [LANES, 1, 1] } else { opts.workgroup_size.map(|n| n.max(1)) }
}

struct Stream {
    layout: MeshStream,
    place: stream::Place,
}

#[derive(Default)]
pub(super) struct Shapes {
    layout: Option<MeshStream>,
    stream: Option<Stream>,
    block: Option<u32>,
    corners: Option<u32>,
    position: Option<u32>,
    distances: [Option<u32>; 2],
    params: HashMap<u32, u32>,
}

impl Shapes {
    pub fn new(layout: Option<MeshStream>) -> Self {
        Self { layout, ..Self::default() }
    }

    pub fn model(opts: &ShaderOptions) -> Option<u32> {
        match opts.stage {
            ShaderStage::Vertex => Some(EXEC_MODEL_VERTEX),
            ShaderStage::Mesh if !streams(opts) => Some(EXEC_MODEL_MESH_EXT),
            _ => None,
        }
    }

    pub fn begin(&mut self, b: &mut Builder, group: u32) {
        let Some(layout) = self.layout else { return };
        self.stream = Some(Stream { layout, place: layout.open(b, group) });
    }

    pub fn streamed(&self) -> bool {
        self.layout.is_some()
    }

    pub fn first_group(b: &mut Builder) -> u32 {
        stream::push(b, STREAM_FIRST_GROUP)
    }

    pub fn modes(&self, b: &mut Builder, opts: &ShaderOptions, size: [u32; 3]) {
        if opts.stage == ShaderStage::Vertex {
            return;
        }
        b.add_execution_mode(EXEC_MODE_LOCAL_SIZE, &size);
        if self.streamed() {
            return;
        }
        b.add_capability(CAP_MESH_SHADING_EXT);
        b.add_extension("SPV_EXT_mesh_shader");
        let [vertices, primitives] = limits(opts);
        b.add_execution_mode(EXEC_MODE_OUTPUT_VERTICES, &[vertices]);
        b.add_execution_mode(EXEC_MODE_OUTPUT_PRIMITIVES_EXT, &[primitives]);
        let topology = match opts.mesh_topology {
            MeshTopology::Points => EXEC_MODE_OUTPUT_POINTS,
            MeshTopology::Lines => EXEC_MODE_OUTPUT_LINES_EXT,
            MeshTopology::Triangles => EXEC_MODE_OUTPUT_TRIANGLES_EXT,
        };
        b.add_execution_mode(topology, &[]);
    }

    fn output(b: &mut Builder, ty: u32) -> u32 {
        let ptr = b.ty_ptr(SC_OUTPUT, ty);
        let var = b.global_var(ptr, SC_OUTPUT);
        b.add_interface_var(var);
        var
    }

    fn builtin(b: &mut Builder, ty: u32, builtin: u32) -> u32 {
        let var = Self::output(b, ty);
        b.decorate(var, DEC_BUILTIN, &[builtin]);
        var
    }

    fn vertex_block(&mut self, b: &mut Builder, opts: &ShaderOptions) -> Result<u32, Refused> {
        if let Some(var) = self.block {
            return Ok(var);
        }
        let float = b.ty_f32();
        let (clip, cull) = distances(opts)?;
        let mut members = vec![b.ty_vec4_f32()];
        let mut names = vec![BUILTIN_POSITION];
        for (n, capability, name) in
            [(clip, CAP_CLIP_DISTANCE, BUILTIN_CLIP_DISTANCE), (cull, CAP_CULL_DISTANCE, BUILTIN_CULL_DISTANCE)]
        {
            if n > 0 {
                b.add_capability(capability);
                members.push(b.ty_array(float, n));
                names.push(name);
            }
        }
        let block = b.ty_struct(members, StructKind::MeshVertexBlock);
        b.decorate(block, DEC_BLOCK, &[]);
        for (k, name) in names.into_iter().enumerate() {
            b.member_decorate(block, k as u32, DEC_BUILTIN, &[name]);
        }
        let array = b.ty_array(block, limits(opts)[0]);
        let var = Self::output(b, array);
        self.block = Some(var);
        Ok(var)
    }

    fn vec4(b: &mut Builder, half: bool) -> (u32, u32) {
        let scalar = if half {
            b.add_capability(CAP_STORAGE_INPUT_OUTPUT_16);
            b.ty_f16()
        } else {
            b.ty_f32()
        };
        (scalar, b.ty_vec(scalar, 4))
    }

    pub fn put(&mut self, b: &mut Builder, opts: &ShaderOptions, op: Op, ids: &[u32]) -> Done {
        if self.stream.is_some() {
            return self.pour(b, opts, op, ids);
        }
        let mesh = opts.stage == ShaderStage::Mesh;
        match op {
            Op::Counts => b.emit(OP_SET_MESH_OUTPUTS_EXT, &ids[..2]),
            Op::Position => {
                let (_, four) = Self::vec4(b, false);
                let value = b.composite_construct(four, &ids[..4]);
                let at = if mesh {
                    let var = self.vertex_block(b, opts)?;
                    let ptr = b.ty_ptr(SC_OUTPUT, four);
                    let zero = b.const_u32(0);
                    b.access_chain(ptr, var, &[ids[4], zero])
                } else {
                    *self.position.get_or_insert_with(|| Self::builtin(b, four, BUILTIN_POSITION))
                };
                b.store(at, value);
            }
            Op::Distance { cull, at } => {
                let float = b.ty_f32();
                let ptr = b.ty_ptr(SC_OUTPUT, float);
                let (clip, culls) = distances(opts)?;
                let place = b.const_u32(at.into());
                let to = if mesh {
                    let var = self.vertex_block(b, opts)?;
                    let member = b.const_u32(1 + u32::from(cull && clip > 0));
                    b.access_chain(ptr, var, &[ids[1], member, place])
                } else {
                    let slot = &mut self.distances[usize::from(cull)];
                    let var = *slot.get_or_insert_with(|| {
                        b.add_capability(if cull { CAP_CULL_DISTANCE } else { CAP_CLIP_DISTANCE });
                        let array = b.ty_array(float, if cull { culls } else { clip });
                        Self::builtin(b, array, if cull { BUILTIN_CULL_DISTANCE } else { BUILTIN_CLIP_DISTANCE })
                    });
                    b.access_chain(ptr, var, &[place])
                };
                b.store(to, ids[0]);
            }
            Op::Param { at, prim, half, mask } => {
                let narrow = half && opts.target.storage_input_output16;
                let (scalar, four) = Self::vec4(b, narrow);
                let location = u32::from(at);
                let var = match self.params.get(&location) {
                    Some(&var) => var,
                    None => {
                        let ty = if mesh { b.ty_array(four, limits(opts)[usize::from(prim)]) } else { four };
                        let var = Self::output(b, ty);
                        b.decorate(var, DEC_LOCATION, &[location]);
                        if prim {
                            b.decorate(var, DEC_PER_PRIMITIVE_EXT, &[]);
                        }
                        self.params.insert(location, var);
                        var
                    }
                };
                let count = mask.count_ones() as usize;
                let values: Vec<u32> =
                    ids[..count].iter().map(|&v| if narrow { b.emit_res(OP_F_CONVERT, scalar, &[v]) } else { v }).collect();
                let lane = mesh.then_some(ids[count]);
                if mask == 15 {
                    let value = b.composite_construct(four, &values);
                    let to = match lane {
                        Some(lane) => {
                            let ptr = b.ty_ptr(SC_OUTPUT, four);
                            b.access_chain(ptr, var, &[lane])
                        }
                        None => var,
                    };
                    b.store(to, value);
                    return Ok(());
                }
                let ptr = b.ty_ptr(SC_OUTPUT, scalar);
                for (c, value) in (0..4u32).filter(|c| mask >> c & 1 != 0).zip(values) {
                    let c = b.const_u32(c);
                    let path: Vec<u32> = lane.into_iter().chain([c]).collect();
                    let to = b.access_chain(ptr, var, &path);
                    b.store(to, value);
                }
            }
            Op::Triangle => {
                let word = b.ty_u32();
                let (element, name) = match opts.mesh_topology {
                    MeshTopology::Triangles => (b.ty_uvec3(), BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT),
                    MeshTopology::Lines => (b.ty_uvec2(), BUILTIN_PRIMITIVE_LINE_INDICES_EXT),
                    MeshTopology::Points => (word, BUILTIN_PRIMITIVE_POINT_INDICES_EXT),
                };
                let var = *self.corners.get_or_insert_with(|| {
                    let array = b.ty_array(element, limits(opts)[1]);
                    Self::builtin(b, array, name)
                });
                let n = ids.len() - 2;
                let (lane, alive) = (ids[n], ids[n + 1]);
                let yes = b.const_bool(true);
                let zero = b.const_u32(0);
                let corners: Vec<u32> =
                    ids[..n].iter().map(|&v| if alive == yes { v } else { b.select(word, alive, v, zero) }).collect();
                let value = if n == 1 { corners[0] } else { b.composite_construct(element, &corners) };
                let ptr = b.ty_ptr(SC_OUTPUT, element);
                let to = b.access_chain(ptr, var, &[lane]);
                b.store(to, value);
            }
            _ => unreachable!("{op:?} is no output"),
        }
        Ok(())
    }

    fn pour(&mut self, b: &mut Builder, opts: &ShaderOptions, op: Op, ids: &[u32]) -> Done {
        let Some(Stream { layout, place }) = self.stream else { unreachable!() };
        let (float, four) = Self::vec4(b, false);
        match op {
            Op::Position | Op::Param { .. } => {
                let value = b.composite_construct(four, &ids[..4]);
                let target = if let Op::Param { at, .. } = op { 32 + at } else { 12 };
                if let Some(to) = layout.pointer(b, place, ids[4], target) {
                    b.store_aligned(to, value, 16);
                }
            }
            Op::Distance { cull, at } => {
                let n = u32::from(at) + if cull { distances(opts)?.0 } else { 0 };
                let Some(row) = layout.pointer(b, place, ids[1], 13 + (n / 4) as u8) else { return Ok(()) };
                let ptr = b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, float);
                let c = b.const_u32(n % 4);
                let to = b.access_chain(ptr, row, &[c]);
                b.store_aligned(to, ids[0], 4);
            }
            Op::Triangle => {
                let n = ids.len() - 2;
                layout.store_primitive(b, place, ids[n], &ids[..n], ids[n + 1]);
            }
            Op::Counts => {}
            _ => unreachable!("{op:?} is no output"),
        }
        Ok(())
    }
}
