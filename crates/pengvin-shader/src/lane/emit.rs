use crate::lane::maps::HashMap;

use super::flow::{Merge, Shape};
use super::graph::NONE;
use super::ir::*;
use super::meet::{WORDS, halves};
use super::mesh::Shapes;
use super::{CONSTANT_STEPS, Refused, TABLE_STEPS, refuse};
use crate::ir::builder::Builder;
use crate::ir::numbered::{APART, AT_COHERENT, BUILTIN_WORKGROUP_INDEX, EXEC_MODE_JOINED_GROUPS, IMAGE_COHERENT, IN_HEAP, SCOPE_WAVE};
use crate::ir::ops::*;
use crate::spirv::indexed_abi::*;
use crate::spirv::roots::{MOST_CONSTANT_BYTES, SET};
use crate::spirv::{MESH_ROW_PREFIX, QUAD_HIDDEN, ShaderOptions, ShaderStage, flat_local_size};

const CAP_RAW_ACCESS_CHAINS: u32 = 5414;
const CAP_BINDLESS_TEXTURE: u32 = 5390;
const CAP_QUAD_CONTROL: u32 = 5087;
const OP_RAW_ACCESS_CHAIN: u32 = 5398;
const OP_CONVERT_U_TO_IMAGE: u32 = 5391;
const OP_CONVERT_U_TO_SAMPLED_IMAGE: u32 = 5395;
const OP_ADDRESSING_MODE: u32 = 5397;
const OP_QUAD_ANY: u32 = 5111;
const PER_ELEMENT: u32 = 2;
const CELLS_READ: u32 = 64;
const CELLS_WRITTEN: u32 = 65;
const M_CONSTANTS: u32 = 0x8200;
const M_LOAD_AT: u32 = 0x8201;
const M_STORE_AT: u32 = 0x8202;
const M_SAMPLE: u32 = 0x8203;
const M_FETCH: u32 = 0x8204;
const M_QUERY_LOD: u32 = 0x8205;
const M_QUERY_SIZE: u32 = 0x8206;
const M_IMAGE_LOAD: u32 = 0x8207;
const M_IMAGE_STORE: u32 = 0x8208;
const M_IMAGE_ATOMIC: u32 = 0x8209;
const M_FMULZ: u32 = 0x8210;
const M_FFMAZ: u32 = 0x8211;
const M_FRCP: u32 = 0x8212;
const M_FSAT: u32 = 0x8213;
const M_UMUL_HIGH: u32 = 0x8214;
const M_IMUL_HIGH: u32 = 0x8215;
const M_PACK_HALF_RTZ: u32 = 0x8216;
const M_NONE: u32 = crate::ir::numbered::NONE;
const M_FIXED: u32 = 4;
const M_BUFFER: u32 = 9;
const TURN_ROUNDED_NEAREST_AFTER: u32 = 0x40c9_0fdb;
const TURN_ROUNDED_DOWN_AFTER: u32 = 0x40c9_0fdc;

#[derive(Clone, Copy)]
struct Table {
    at: u32,
    end: u32,
    var: Option<u32>,
}

pub(super) struct Emit<'a> {
    pub b: Builder,
    f: &'a Func,
    pub opts: &'a ShaderOptions,
    at: Vec<At>,
    live: Vec<bool>,
    stuck: Vec<bool>,
    ids: Vec<u32>,
    done: Vec<bool>,
    labels: Vec<u32>,
    inputs: HashMap<(u32, u32), u32>,
    roots: HashMap<u8, u32>,
    cells: [Option<(u32, u32)>; 2],
    shared: Option<u32>,
    meetings: Option<u32>,
    outputs: HashMap<(u8, u8), u32>,
    attrs: HashMap<(u8, Interp), u32>,
    special: [Option<u32>; 3],
    exits: HashMap<At, u32>,
    sets: u8,
    helper: Option<u32>,
    quads: Option<(u32, u32)>,
    strides: &'a HashMap<u8, u32>,
    literals: Vec<u32>,
    handles: bool,
    bindless: bool,
    pub module: bool,
    in_heap: bool,
    pub short: bool,
    settled: bool,
    feeds: crate::lane::maps::HashSet<V>,
    entry: u32,
    lanes: u32,
    pub queries: HashMap<u8, u32>,
    pub seen: HashMap<(u32, u8, bool, bool), u32>,
    shapes: Shapes,
    code: &'a [u8],
    tables: Vec<Table>,
    lists: HashMap<Vec<u32>, u32>,
}

impl<'a> Emit<'a> {
    pub fn new(
        f: &'a Func,
        opts: &'a ShaderOptions,
        at: Vec<At>,
        live: Vec<bool>,
        stuck: Vec<bool>,
        strides: &'a HashMap<u8, u32>,
        handles: bool,
        quads: Option<(u32, u32)>,
        shapes: Shapes,
        code: &'a [u8],
    ) -> Self {
        let model = match opts.stage {
            ShaderStage::Pixel => EXEC_MODEL_FRAGMENT,
            _ => Shapes::model(opts).unwrap_or(EXEC_MODEL_GL_COMPUTE),
        };
        let mut b = Builder::new(model, &opts.entry_point);
        b.set_hoisting(false);
        let entry = b.alloc_id();
        let labels = f.blocks.iter().map(|_| b.alloc_id()).collect();
        Self {
            b,
            ids: vec![0; f.insts.len()],
            done: vec![false; f.insts.len()],
            labels,
            f,
            opts,
            at,
            live,
            stuck,
            inputs: HashMap::default(),
            roots: HashMap::default(),
            cells: [None; 2],
            shared: None,
            meetings: None,
            outputs: HashMap::default(),
            attrs: HashMap::default(),
            special: [None; 3],
            exits: HashMap::default(),
            sets: 0,
            helper: None,
            quads,
            strides,
            literals: Vec::new(),
            handles,
            bindless: false,
            module: super::module(opts),
            in_heap: super::module(opts) && opts.texture_mirror(),
            short: false,
            settled: false,
            feeds: Default::default(),
            entry,
            lanes: if opts.wave64 { 64 } else { 32 },
            queries: HashMap::default(),
            seen: HashMap::default(),
            shapes,
            code,
            tables: Vec::new(),
            lists: HashMap::default(),
        }
    }

    fn users(&self, v: V) -> String {
        let mut seen: Vec<String> = (0..self.f.insts.len())
            .filter(|&k| self.live[k] && (self.f.insts[k].args.contains(&v) || self.f.insts[k].guard == Some(v)))
            .map(|k| format!("{:?}", self.f.insts[k].op))
            .collect();
        seen.sort();
        seen.dedup();
        seen.join(" ")
    }

    fn ty(&mut self, ty: Ty) -> u32 {
        match ty {
            Ty::None => self.b.ty_void(),
            Ty::Bool => self.b.ty_bool(),
            Ty::U32 => self.b.ty_u32(),
            Ty::F32 | Ty::Half => self.b.ty_f32(),
            Ty::U64 => self.b.ty_u64(),
            Ty::F64 => self.b.ty_f64(),
            Ty::Words(1) => self.b.ty_u32(),
            Ty::Words(n) => {
                let u = self.b.ty_u32();
                self.b.ty_vec(u, n.into())
            }
            Ty::Floats(1) => self.b.ty_f32(),
            Ty::Floats(n) => {
                let f = self.b.ty_f32();
                self.b.ty_vec(f, n.into())
            }
        }
    }

    fn id(&mut self, v: V) -> u32 {
        let inst = &self.f.insts[v.0 as usize];
        match inst.op {
            Op::Const(bits) => match inst.ty {
                Ty::Bool => self.b.const_bool(bits != 0),
                Ty::U32 => self.b.const_u32(bits),
                _ => self.b.const_f32_bits(bits),
            },
            Op::Undef => {
                let ty = self.ty(inst.ty);
                self.b.undef(ty)
            }
            Op::ToHalf | Op::CutHalf | Op::FromHalf => self.id(inst.args[0]),
            _ => {
                if self.ids[v.0 as usize] == 0 {
                    self.ids[v.0 as usize] = self.b.alloc_id();
                }
                self.ids[v.0 as usize]
            }
        }
    }

    pub fn t(&mut self, op: u32, ty: u32, args: &[u32]) -> u32 {
        let id = self.b.alloc_id();
        self.b.define(op, ty, id, args);
        id
    }

    fn glsl(&mut self, op: u32, ty: u32, args: &[u32]) -> u32 {
        self.t(OP_GLSL + op, ty, args)
    }

    pub fn k(&mut self, v: u32) -> u32 {
        self.b.const_u32(v)
    }

    fn kf(&mut self, v: f32) -> u32 {
        self.b.const_f32(v)
    }

    pub fn vector(&mut self, scalar: u32, parts: &[u32]) -> u32 {
        if let [only] = parts {
            return *only;
        }
        let ty = self.b.ty_vec(scalar, parts.len() as u32);
        self.t(OP_COMPOSITE_CONSTRUCT, ty, parts)
    }

    fn need(&mut self, v: V, here: At) -> Result<(), Refused> {
        let mut stack = vec![v];
        while let Some(&top) = stack.last() {
            let k = top.0 as usize;
            let inst = &self.f.insts[k];
            if self.done[k] || inst.home != NOWHERE || matches!(inst.op, Op::Const(_) | Op::Undef) {
                stack.pop();
                continue;
            }
            if self.at[k] != here && !matches!(inst.op, Op::ToHalf | Op::CutHalf | Op::FromHalf) {
                stack.pop();
                continue;
            }
            let before = stack.len();
            for &a in &inst.args {
                let j = a.0 as usize;
                let x = &self.f.insts[j];
                if !self.done[j]
                    && x.home == NOWHERE
                    && !matches!(x.op, Op::Const(_) | Op::Undef)
                    && (self.at[j] == here || matches!(x.op, Op::ToHalf | Op::CutHalf | Op::FromHalf))
                {
                    stack.push(a);
                }
            }
            if stack.len() > before {
                continue;
            }
            self.compute(top)?;
            self.done[k] = true;
            stack.pop();
        }
        Ok(())
    }

    fn store_value(&mut self, unit: u8, values: &[u32]) -> (u32, u32) {
        if unit == 4 {
            let word = self.b.ty_u32();
            let ty = if values.len() == 1 { word } else { self.b.ty_vec(word, values.len() as u32) };
            return (ty, self.vector(word, values));
        }
        let ty = if unit == 2 {
            self.b.add_capability(CAP_STORAGE_BUFFER_16BIT_ACCESS);
            self.b.ty_u16()
        } else {
            self.b.add_capability(CAP_STORAGE_BUFFER_8BIT_ACCESS);
            self.b.ty_u8()
        };
        (ty, self.t(OP_U_CONVERT, ty, values))
    }

    fn split(&mut self, at: V) -> (V, Option<V>, i32) {
        const LIMIT: u32 = (1 << 23) - 16;
        let (mut base, mut fixed) = (at, 0);
        if self.f.op(base) == Op::Add64
            && let Some(k) = self.f.constant(self.f.args(base)[1]).filter(|&k| k < LIMIT)
        {
            (base, fixed) = (self.f.args(base)[0], k);
        }
        if self.f.op(base) != Op::Add64 {
            return (base, None, fixed as i32);
        }
        let more = self.f.args(base)[1];
        base = self.f.args(base)[0];
        if !self.ready(base) && self.f.op(base) != Op::Join64 || !self.ready(more) {
            return (if fixed == 0 { at } else { self.f.args(at)[0] }, None, fixed as i32);
        }
        if self.f.op(more) == Op::IAdd
            && let [x, k] = *self.f.args(more)
            && let Some(k) = self.f.constant(k).filter(|&k| k < LIMIT - fixed)
            && self.f.most(x, 8) <= u32::MAX - k
            && self.ready(x)
        {
            return (base, Some(x), (k + fixed) as i32);
        }
        (base, Some(more), fixed as i32)
    }

    fn ready(&self, v: V) -> bool {
        self.ids[v.0 as usize] != 0 || self.f.insts[v.0 as usize].home != NOWHERE || matches!(self.f.op(v), Op::Const(_) | Op::Undef)
    }

    fn stepped(&mut self, v: V, id: u32, step: u32) -> u32 {
        if self.f.zeros(v, 6) & (step - 1) == step - 1 {
            return id;
        }
        let (u, mask) = (self.b.ty_u32(), self.k(!(step - 1)));
        self.t(OP_BITWISE_AND, u, &[id, mask])
    }

    fn dword_pair(&mut self, v: V, id: u32) -> u32 {
        if self.f.op(v) == Op::Join64 && self.f.zeros(self.f.args(v)[0], 6) & 3 == 3 {
            return id;
        }
        let (wide, mask) = (self.b.ty_u64(), self.b.const_u64(!3));
        self.t(OP_BITWISE_AND, wide, &[id, mask])
    }

    fn first_row(&mut self, base: u32) -> (u32, u32) {
        let (u, wide) = (self.b.ty_u32(), self.b.ty_u64());
        let (mask, lead) = (self.b.const_u64(!15), self.k(12));
        let lo = self.t(OP_U_CONVERT, u, &[base]);
        let address = self.t(OP_BITWISE_AND, wide, &[base, mask]);
        let lead = self.t(OP_BITWISE_AND, u, &[lo, lead]);
        (address, lead)
    }

    fn table_at(&mut self, args: &[V], ids: &[u32], step: u32) -> Vec<u32> {
        (0..ids.len()).map(|k| if k == 1 { ids[k] } else { self.stepped(args[k], ids[k], step) }).collect()
    }

    fn wide_at(&mut self, base: V) -> u32 {
        if self.ready(base) {
            return self.id(base);
        }
        let wide = self.b.ty_u64();
        let u = self.b.ty_u32();
        let of: Vec<u32> = self.f.args(base).to_vec().iter().map(|&a| self.id(a)).collect();
        match self.f.op(base) {
            Op::Join64 => {
                let pair = self.vector(u, &of);
                self.t(OP_BITCAST, wide, &[pair])
            }
            _ => self.id(base),
        }
    }

    fn shown(&mut self, image: V, sampler: Option<V>) -> Result<(u32, Vec<u32>), Refused> {
        let u = self.b.ty_u32();
        let at = self.id(image);
        let open = sampler.is_some_and(|s| {
            self.in_heap && !(self.f.uniform(s) && self.f.uniform(image)) && !matches!(self.f.op(s), Op::Literal(_))
                && self.f.most(s, 8) >= HEAP_SAMPLER_BASE + HEAP_SAMPLERS
        });
        if open && !self.short {
            return refuse(super::LANE_SAMPLER);
        }
        let by = sampler.map(|s| {
            let id = self.id(s);
            if open {
                let last = self.k(HEAP_SAMPLER_BASE + HEAP_SAMPLERS - 1);
                self.t(OP_GLSL + GLSL_U_MIN, u, &[id, last])
            } else {
                id
            }
        });
        if !self.in_heap {
            return Ok((0, vec![by.map_or(at, |by| self.t(OP_BITWISE_OR, u, &[at, by]))]));
        }
        let place = std::iter::once(at).chain(by).collect();
        if [Some(image), sampler].into_iter().flatten().all(|v| self.f.uniform(v)) {
            return Ok((IN_HEAP, place));
        }
        match super::heap::homes(self.f, image) {
            [_, true] => Ok((IN_HEAP | APART, place)),
            _ => {
                let Some(by) = by else { return Ok((0, vec![at])) };
                let up = self.k(20);
                let by = self.t(OP_SHIFT_LEFT_LOGICAL, u, &[by, up]);
                Ok((0, vec![self.t(OP_BITWISE_OR, u, &[at, by])]))
            }
        }
    }

    fn cell_place(&self, cell: V) -> u32 {
        u32::from(self.in_heap && self.f.uniform(cell)) * IN_HEAP
    }

    fn native(&mut self, v: V, ids: &[u32], id: u32, ty: u32) -> Result<bool, Refused> {
        let inst = &self.f.insts[v.0 as usize];
        let args = inst.args.clone();
        let wide = self.b.ty_u64();
        let u = self.b.ty_u32();
        match inst.op {
            Op::Block { dwords, offset } => {
                let loose = self.opts.target.tunes(21)
                    && (self.f.op(args[0]) != Op::Join64 || self.f.zeros(self.f.args(args[0])[0], 6) & 12 != 12);
                let low = if self.f.is(args[2], 0) {
                    4
                } else if !loose && self.opts.target.tunes(CONSTANT_STEPS) {
                    self.f.zeros(args[2], 8).trailing_ones().max(2)
                } else {
                    2
                };
                let align = 1u32 << offset.trailing_zeros().min(low).min(4);
                if loose && self.f.is(args[2], 0) && dwords == 1 {
                    let (base, lead) = self.first_row(ids[0]);
                    let row = self.k(offset / 16);
                    let boolean = self.b.ty_bool();
                    let valid = self.t(OP_U_LESS_THAN, boolean, &[row, ids[1]]);
                    let (span, zero) = (self.k((offset / 16 + 2).min(4096)), self.k(0));
                    let rows = self.t(OP_SELECT, u, &[valid, span, zero]);
                    self.b.define(M_CONSTANTS, ty, id, &[base, lead, rows, offset, 4, 16]);
                } else {
                    let floored = args[..2].iter().all(|&a| self.f.uniform(a));
                    let base = if floored { ids[0] } else { self.dword_pair(args[0], ids[0]) };
                    self.b.define(M_CONSTANTS, ty, id, &[base, ids[2], ids[1], offset, align.max(4), 16]);
                }
            }
            Op::Title { dwords, offset, wide: row } => {
                let stuck = self.stuck[v.0 as usize];
                let precise = self.opts.target.tunes(21);
                let whole = row && self.opts.target.tunes(TABLE_STEPS);
                let loose = precise && !whole && (self.f.zeros(args[0], 6) & 12 != 12
                    || args.get(2).is_some_and(|&m| self.f.zeros(m, 6) & 12 != 12));
                let bytes = u32::from(dwords) * 4;
                let last = 65536 - bytes - if loose { 12 } else { 0 };
                let row = row && !stuck && (0..1 << 16).contains(&offset)
                    && (!precise || offset as u32 <= last)
                    && (ids.len() == 2 || self.feeds.contains(&v));
                let floored = row && !precise && args.iter().all(|&a| self.f.uniform(a));
                let ids = if floored { ids.to_vec() } else { self.table_at(&args, ids, if whole { 16 } else { 4 }) };
                let pair = self.vector(u, &ids[..2]);
                let base = self.t(OP_BITCAST, wide, &[pair]);
                if row {
                    let base = match ids.get(2) {
                        Some(&more) => {
                            let more = self.t(OP_U_CONVERT, wide, &[more]);
                            self.t(OP_I_ADD, wide, &[base, more])
                        }
                        None => base,
                    };
                    let (base, lead) = if loose { self.first_row(base) } else { (base, self.k(0)) };
                    let rows = self.k(4096);
                    let align = if loose { 4 } else if precise { bytes.min(1 << offset.trailing_zeros().min(4)) } else { bytes };
                    self.b.define(M_CONSTANTS, ty, id, &[base, lead, rows, offset as u32, align, 16]);
                } else {
                    let more = ids.get(2).copied().unwrap_or(M_NONE);
                    let align = if whole { 1 << offset.trailing_zeros().clamp(2, 4) } else { 4 };
                    self.b.define(M_LOAD_AT, ty, id, &[base, more, M_NONE, offset as u32, align, u32::from(!stuck) * M_FIXED]);
                }
            }
            Op::Memory { align, coherent, fixed, .. } => {
                let (base, more, imm) = self.split(args[0]);
                let base = self.wide_at(base);
                let more = more.map_or(M_NONE, |m| self.id(m));
                let cond = if self.f.is(args[1], 1) { M_NONE } else { ids[1] };
                let fixed = fixed && !self.stuck[v.0 as usize];
                let flags = u32::from(coherent) * AT_COHERENT | u32::from(fixed) * M_FIXED;
                self.b.define(M_LOAD_AT, ty, id, &[base, more, cond, imm as u32, align.into(), flags]);
            }
            Op::StoreMemory { unit, coherent } => {
                let (base, more, imm) = self.split(args[0]);
                let base = self.wide_at(base);
                let more = more.map_or(M_NONE, |m| self.id(m));
                let cond = if self.f.is(args[1], 1) { M_NONE } else { ids[1] };
                let (_, value) = self.store_value(unit, &ids[2..]);
                self.b.emit(M_STORE_AT, &[value, base, more, cond, imm as u32, unit.into(), u32::from(coherent) * AT_COHERENT]);
            }
            Op::Typed { stored, coherent } => {
                let op = if stored { M_IMAGE_LOAD } else { M_FETCH };
                let how = M_BUFFER | u32::from(coherent) * IMAGE_COHERENT | self.cell_place(args[0]);
                self.b.define(op, ty, id, &[how, ids[0], ids[1]]);
            }
            Op::StoreTyped { coherent, .. } => {
                let mut all = vec![M_BUFFER | u32::from(coherent) * IMAGE_COHERENT | self.cell_place(args[0]), ids[0], ids[1]];
                all.extend(&ids[2..6]);
                self.b.emit(M_IMAGE_STORE, &all);
            }
            Op::Sample(how) => {
                let lod = match how.lod {
                    Lod::Implicit => 0,
                    Lod::Bias => 1,
                    Lod::Level => 2,
                    Lod::Zero => 3,
                    Lod::Gradients => 4,
                };
                let mut word = u32::from(how.dim) | lod << 4 | u32::from(how.shadow) << 7;
                if let Some(c) = how.gather {
                    word |= 1 << 8 | u32::from(c) << 9;
                }
                word |= u32::from(how.offset) << 11 | u32::from(how.clamp) << 12;
                let (place, handle) = self.shown(args[0], Some(args[1]))?;
                let mut all = vec![word | place];
                all.extend(handle);
                all.extend(&ids[2..]);
                if how.shadow && how.gather.is_none() {
                    let f = self.b.ty_f32();
                    let r = self.t(M_SAMPLE, f, &all);
                    let zero = self.kf(0.0);
                    self.b.define(OP_COMPOSITE_CONSTRUCT, ty, id, &[r, zero, zero, zero]);
                } else {
                    self.b.define(M_SAMPLE, ty, id, &all);
                }
            }
            Op::QueryLod(dim) => {
                let (place, handle) = self.shown(args[0], Some(args[1]))?;
                let mut all = vec![u32::from(dim) | place];
                all.extend(handle);
                all.extend(&ids[2..2 + spatial(dim)]);
                self.b.define(M_QUERY_LOD, ty, id, &all);
            }
            Op::QuerySize(dim) => {
                let (place, _) = self.shown(args[0], None)?;
                self.b.define(M_QUERY_SIZE, ty, id, &[u32::from(dim) | place, ids[0], ids[1]]);
            }
            Op::Fetch { dim, mip } => {
                let n = texel_parts(dim);
                let (place, _) = self.shown(args[0], None)?;
                let mut all = vec![u32::from(dim) | u32::from(mip) << 4 | place, ids[0]];
                all.extend(&ids[1..1 + n + usize::from(sampled_apart(dim))]);
                if mip {
                    all.push(ids[1 + n]);
                }
                self.b.define(M_FETCH, ty, id, &all);
            }
            Op::ImageRead { dim, coherent } => {
                let (place, _) = self.shown(args[0], None)?;
                let mut all = vec![u32::from(dim) | u32::from(coherent) * IMAGE_COHERENT | place];
                all.extend(ids);
                self.b.define(M_IMAGE_LOAD, ty, id, &all);
            }
            Op::ImageWrite { dim, coherent } => {
                let (place, _) = self.shown(args[0], None)?;
                let mut all = vec![u32::from(dim) | u32::from(coherent) * IMAGE_COHERENT | place];
                all.extend(ids);
                self.b.emit(M_IMAGE_STORE, &all);
            }
            Op::ImageAtomic { dim, op } => {
                let (place, _) = self.shown(args[0], None)?;
                let mut all = vec![u32::from(dim) | place, atomic_code(op), ids[0]];
                all.extend(&ids[1..]);
                self.b.define(M_IMAGE_ATOMIC, ty, id, &all);
            }
            Op::FMulLegacy => self.b.define(M_FMULZ, ty, id, ids),
            Op::FmaLegacy => self.b.define(M_FFMAZ, ty, id, ids),
            Op::Rcp => self.b.define(M_FRCP, ty, id, ids),
            Op::FSat => self.b.define(M_FSAT, ty, id, ids),
            Op::Sin => self.b.define(OP_SIN_TURNS, ty, id, ids),
            Op::Cos => self.b.define(OP_COS_TURNS, ty, id, ids),
            Op::UMulHigh => self.b.define(M_UMUL_HIGH, ty, id, ids),
            Op::SMulHigh => self.b.define(M_IMUL_HIGH, ty, id, ids),
            _ => return Ok(false),
        }
        Ok(true)
    }

    pub fn run(mut self, shape: &Shape, early: bool) -> Result<(Vec<u32>, Vec<u32>), Refused> {
        for k in 0..self.f.insts.len() {
            if !self.live[k] || !matches!(self.f.insts[k].op, Op::Block { .. }) {
                continue;
            }
            let mut stack = self.f.insts[k].args[..2].to_vec();
            while let Some(v) = stack.pop() {
                match self.f.op(v) {
                    Op::Join64 | Op::And | Op::Part(_) | Op::Bits => stack.extend(self.f.args(v).iter().copied()),
                    Op::Title { .. } => {
                        self.feeds.insert(v);
                    }
                    _ => {}
                }
            }
        }
        self.join_tables()?;
        let first = self.labels[0];
        self.b.enter_entry_block(self.entry);
        self.begin_entry();
        self.b.emit(OP_BRANCH, &[first]);
        for &b in &shape.order {
            if self.f.blocks[b as usize].body.iter().any(|&v| self.ends(v)) {
                let exit = self.b.alloc_id();
                self.exits.insert(b, exit);
            }
        }
        let mut placed: HashMap<At, Vec<V>> = HashMap::default();
        for k in 0..self.f.insts.len() {
            if self.live[k] && self.at[k] != NONE {
                placed.entry(self.at[k]).or_default().push(V(k as u32));
            }
        }
        for &b in &shape.order {
            let label = self.labels[b as usize];
            self.b.label(label);
            let block = &self.f.blocks[b as usize];
            for &p in &block.phis {
                if !self.live[p.0 as usize] {
                    continue;
                }
                let ty = self.ty(self.f.ty(p));
                let mut args = Vec::new();
                for (k, &a) in self.f.args(p).iter().enumerate() {
                    args.push(self.id(a));
                    let from = block.preds[k];
                    args.push(self.exits.get(&from).copied().unwrap_or(self.labels[from as usize]));
                }
                let id = self.id(p);
                self.b.define(OP_PHI, ty, id, &args);
            }
            let mut demotes = block.body.iter().filter(|&&v| self.ends(v)).count();
            for &v in &block.body {
                if !self.live[v.0 as usize] {
                    continue;
                }
                if self.ends(v) {
                    let dead = self.f.args(v)[0];
                    self.need(dead, b)?;
                    let dead = self.id(dead);
                    demotes -= 1;
                    let next = if demotes == 0 { self.exits[&b] } else { self.b.alloc_id() };
                    self.demote(dead, next, self.f.op(v) == Op::Leave);
                    continue;
                }
                if self.f.insts[v.0 as usize].guard.is_some() {
                    return refuse("an effect left under a mask");
                }
                for a in self.f.args(v).to_vec() {
                    self.need(a, b)?;
                }
                self.compute(v)?;
            }
            if let End::If(c, ..) = block.end {
                self.need(c, b)?;
            }
            for v in placed.remove(&b).unwrap_or_default() {
                self.need(v, b)?;
            }
            match shape.merges.get(b as usize).copied().flatten() {
                Some(Merge::Selection(to)) => {
                    let to = self.labels[to as usize];
                    self.b.emit(OP_SELECTION_MERGE, &[to, SELECTION_CONTROL_NONE]);
                }
                Some(Merge::Loop(to, again)) => {
                    let (to, again) = (self.labels[to as usize], self.labels[again as usize]);
                    self.b.emit(OP_LOOP_MERGE, &[to, again, LOOP_CONTROL_NONE]);
                }
                None => {}
            }
            match block.end {
                End::Jump(to) => {
                    let to = self.labels[to as usize];
                    self.b.emit(OP_BRANCH, &[to]);
                }
                End::If(c, yes, no) => {
                    let c = self.id(c);
                    let (yes, no) = (self.labels[yes as usize], self.labels[no as usize]);
                    self.b.emit(OP_BRANCH_CONDITIONAL, &[c, yes, no]);
                }
                End::Stop => self.b.emit(OP_RETURN, &[]),
                End::Open => self.b.emit(OP_UNREACHABLE, &[]),
            }
        }
        self.finish_modes(early);
        let entry = self.entry;
        let literals = std::mem::take(&mut self.literals);
        let bindless = self.bindless;
        if self.module {
            let module = self.b.plain(entry);
            let words = crate::ir::nir::write(&module).map_err(|why| Refused(format!("NIR: {why}")))?;
            return Ok((words, literals));
        }
        let mut words = self.b.unoptimized(entry);
        if bindless {
            let mut at = 5;
            while words[at] & 0xffff != OP_MEMORY_MODEL {
                at += (words[at] >> 16) as usize;
            }
            at += (words[at] >> 16) as usize;
            words.splice(at..at, [2 << 16 | OP_ADDRESSING_MODE, 32]);
        }
        Ok((words, literals))
    }

    fn ends(&self, v: V) -> bool {
        self.live[v.0 as usize] && matches!(self.f.op(v), Op::Demote | Op::Leave)
    }

    fn demote(&mut self, dead: u32, next: u32, leaves: bool) {
        let away = self.b.alloc_id();
        self.b.emit(OP_SELECTION_MERGE, &[next, SELECTION_CONTROL_NONE]);
        self.b.emit(OP_BRANCH_CONDITIONAL, &[dead, away, next]);
        self.b.label(away);
        self.b.add_capability(CAP_DEMOTE_TO_HELPER_INVOCATION);
        self.b.emit(OP_DEMOTE_TO_HELPER_INVOCATION, &[]);
        if leaves {
            self.b.emit(OP_RETURN, &[]);
        } else {
            self.b.emit(OP_BRANCH, &[next]);
        }
        self.b.label(next);
    }

    fn begin_entry(&mut self) {
        if self.shapes.streamed() {
            let u = self.b.ty_u32();
            let three = self.b.ty_vec(u, 3);
            let group = self.input(three, BUILTIN_WORKGROUP_ID);
            let group = self.t(OP_COMPOSITE_EXTRACT, u, &[group, 0]);
            self.shapes.begin(&mut self.b, group);
        }
        if self.opts.stage != ShaderStage::Pixel {
            return;
        }
        let (u, bool_ty) = (self.b.ty_u32(), self.b.ty_bool());
        if self.opts.target.quad_mask_word && !self.opts.no_hidden_pixels {
            let one = self.k(1);
            let [x, y] = [0u8, 1].map(|c| {
                let at = self.frag_coord(c);
                let at = self.t(OP_CONVERT_F_TO_U, u, &[at]);
                self.t(OP_BITWISE_AND, u, &[at, one])
            });
            let row = self.t(OP_SHIFT_LEFT_LOGICAL, u, &[y, one]);
            let pixel = self.t(OP_BITWISE_OR, u, &[x, row]);
            let hidden = self.push(QUAD_HIDDEN);
            let bits = self.t(OP_SHIFT_RIGHT_LOGICAL, u, &[hidden, pixel]);
            let bit = self.t(OP_BITWISE_AND, u, &[bits, one]);
            let zero = self.k(0);
            let dead = self.t(OP_I_NOT_EQUAL, bool_ty, &[bit, zero]);
            let next = self.b.alloc_id();
            self.demote(dead, next, false);
        }
        let mut sets = 0u8;
        let mut live = false;
        for (k, inst) in self.f.insts.iter().enumerate() {
            match inst.op {
                Op::Input(Input::Weight(set, _)) if self.live[k] => sets |= 1 << set,
                Op::Input(Input::Live) if self.live[k] => live = true,
                _ => {}
            }
        }
        self.sets = sets;
        if live {
            self.b.add_capability(CAP_DEMOTE_TO_HELPER_INVOCATION);
                let helper = self.t(OP_IS_HELPER_INVOCATION_EXT, bool_ty, &[]);
            self.helper = Some(self.t(OP_LOGICAL_NOT, bool_ty, &[helper]));
        }
    }

    fn frag_coord(&mut self, c: u8) -> u32 {
        let f = self.b.ty_f32();
        let four = self.b.ty_vec(f, 4);
        let v = self.input(four, BUILTIN_FRAG_COORD);
        self.t(OP_COMPOSITE_EXTRACT, f, &[v, c.into()])
    }

    fn weight(&mut self, set: u8, k: u8) -> u32 {
        let f = self.b.ty_f32();
        let i = self.b.ty_i32();
        let three = self.b.ty_vec(f, 3);
        self.b.add_capability(CAP_FRAGMENT_BARYCENTRIC_KHR);
        self.b.add_extension("SPV_KHR_fragment_shader_barycentric");
        let linear = set >= 4;
        let builtin = if linear { BUILTIN_BARY_COORD_NO_PERSP_KHR } else { BUILTIN_BARY_COORD_KHR };
        let known = self.inputs.contains_key(&(three, builtin));
        let several = (self.sets & if linear { 0x70 } else { 0x07 }).count_ones() > 1;
        let mut v = self.input(three, builtin);
        let var = self.inputs[&(three, builtin)];
        match set % 4 {
            0 if several => {
                self.b.add_capability(CAP_INTERPOLATION_FUNCTION);
                self.b.add_capability(CAP_SAMPLE_RATE_SHADING);
                let id = self.flat_input(i, BUILTIN_SAMPLE_ID);
                v = self.glsl(GLSL_INTERPOLATE_AT_SAMPLE, three, &[var, id]);
            }
            2 if several => {
                self.b.add_capability(CAP_INTERPOLATION_FUNCTION);
                v = self.glsl(GLSL_INTERPOLATE_AT_CENTROID, three, &[var]);
            }
            0 if !known => {
                self.b.add_capability(CAP_SAMPLE_RATE_SHADING);
                self.b.decorate(var, DEC_SAMPLE, &[]);
            }
            2 if !known => self.b.decorate(var, DEC_CENTROID, &[]),
            _ => {}
        }
        self.t(OP_COMPOSITE_EXTRACT, f, &[v, u32::from(k) + 1])
    }

    fn flat_input(&mut self, ty: u32, builtin: u32) -> u32 {
        let known = self.inputs.contains_key(&(ty, builtin));
        let v = self.input(ty, builtin);
        if !known {
            let var = self.inputs[&(ty, builtin)];
            self.b.decorate(var, DEC_FLAT, &[]);
        }
        v
    }

    fn attribute(&mut self, at: u8, chan: u8, mode: Interp, half: bool) -> u32 {
        let f = self.b.ty_f32();
        let narrow = half && self.opts.target.storage_input_output16;
        let scalar = if narrow {
            self.b.add_capability(CAP_STORAGE_INPUT_OUTPUT_16);
            self.b.ty_f16()
        } else {
            f
        };
        let four = self.b.ty_vec(scalar, 4);
        let corner = matches!(mode, Interp::Vertex(_));
        let key = (at, if corner { Interp::Vertex(0) } else { mode });
        let var = match self.attrs.get(&key) {
            Some(&var) => var,
            None => {
                let ty = if corner {
                    self.b.add_capability(CAP_FRAGMENT_BARYCENTRIC_KHR);
                    self.b.add_extension("SPV_KHR_fragment_shader_barycentric");
                    self.b.ty_array(four, 3)
                } else {
                    four
                };
                let ptr = self.b.ty_ptr(SC_INPUT, ty);
                let var = self.b.global_var(ptr, SC_INPUT);
                self.b.decorate(var, DEC_LOCATION, &[at.into()]);
                match mode {
                    Interp::Flat => self.b.decorate(var, DEC_FLAT, &[]),
                    Interp::Vertex(_) => self.b.decorate(var, DEC_PER_VERTEX_KHR, &[]),
                    Interp::Primitive if self.opts.target.mesh_via_compute => self.b.decorate(var, DEC_FLAT, &[]),
                    Interp::Primitive => {
                        self.b.add_capability(CAP_MESH_SHADING_EXT);
                        self.b.add_extension("SPV_EXT_mesh_shader");
                        self.b.decorate(var, DEC_PER_PRIMITIVE_EXT, &[]);
                    }
                    Interp::Set(set) => {
                        if set >= 4 {
                            self.b.decorate(var, DEC_NO_PERSPECTIVE, &[]);
                        }
                        match set % 4 {
                            0 => {
                                self.b.add_capability(CAP_SAMPLE_RATE_SHADING);
                                self.b.decorate(var, DEC_SAMPLE, &[]);
                            }
                            2 => self.b.decorate(var, DEC_CENTROID, &[]),
                            _ => {}
                        }
                    }
                }
                self.b.add_interface_var(var);
                self.attrs.insert(key, var);
                var
            }
        };
        let v = if let Interp::Vertex(k) = mode {
            let ptr = self.b.ty_ptr(SC_INPUT, f);
            let (k, c) = (self.k(k.into()), self.k(chan.into()));
            let p = self.t(OP_ACCESS_CHAIN, ptr, &[var, k, c]);
            self.t(OP_LOAD, f, &[p])
        } else {
            let v = self.t(OP_LOAD, four, &[var]);
            self.t(OP_COMPOSITE_EXTRACT, scalar, &[v, chan.into()])
        };
        if narrow { self.t(OP_F_CONVERT, f, &[v]) } else { v }
    }

    fn place_output(&mut self, ty: u32, decorations: &[(u32, u32)]) -> u32 {
        let ptr = self.b.ty_ptr(SC_OUTPUT, ty);
        let var = self.b.global_var(ptr, SC_OUTPUT);
        for &(what, value) in decorations {
            self.b.decorate(var, what, &[value]);
        }
        self.b.add_interface_var(var);
        var
    }

    fn put(&mut self, op: Op, ids: &[u32]) {
        let (f, i, u) = (self.b.ty_f32(), self.b.ty_i32(), self.b.ty_u32());
        match op {
            Op::Color { slot, index, kind } => {
                let element = match kind {
                    0 => f,
                    1 => u,
                    _ => i,
                };
                let ty = self.b.ty_vec(element, 4);
                let parts: Vec<u32> = ids.iter().map(|&x| if kind == 2 { self.t(OP_BITCAST, i, &[x]) } else { x }).collect();
                let value = self.t(OP_COMPOSITE_CONSTRUCT, ty, &parts);
                let var = match self.outputs.get(&(slot, index)) {
                    Some(&var) => var,
                    None => {
                        let mut how = vec![(DEC_LOCATION, u32::from(slot))];
                        if self.opts.ps_dual_source {
                            how.push((DEC_INDEX, index.into()));
                        }
                        let var = self.place_output(ty, &how);
                        self.outputs.insert((slot, index), var);
                        var
                    }
                };
                self.b.emit(OP_STORE, &[var, value]);
            }
            Op::Depth => {
                let var = match self.special[0] {
                    Some(var) => var,
                    None => {
                        self.b.add_execution_mode(EXEC_MODE_DEPTH_REPLACING, &[]);
                        match self.opts.db_shader_control >> 13 & 3 {
                            1 => self.b.add_execution_mode(EXEC_MODE_DEPTH_LESS, &[]),
                            2 => self.b.add_execution_mode(EXEC_MODE_DEPTH_GREATER, &[]),
                            _ => {}
                        }
                        let var = self.place_output(f, &[(DEC_BUILTIN, BUILTIN_FRAG_DEPTH)]);
                        self.special[0] = Some(var);
                        var
                    }
                };
                self.b.emit(OP_STORE, &[var, ids[0]]);
            }
            Op::Stencil => {
                let var = match self.special[1] {
                    Some(var) => var,
                    None => {
                        self.b.add_capability(CAP_STENCIL_EXPORT_EXT);
                        self.b.add_extension("SPV_EXT_shader_stencil_export");
                        self.b.add_execution_mode(EXEC_MODE_STENCIL_REF_REPLACING_EXT, &[]);
                        let var = self.place_output(i, &[(DEC_BUILTIN, BUILTIN_FRAG_STENCIL_REF_EXT)]);
                        self.special[1] = Some(var);
                        var
                    }
                };
                let value = self.t(OP_BITCAST, i, &[ids[0]]);
                self.b.emit(OP_STORE, &[var, value]);
            }
            _ => {
                let var = match self.special[2] {
                    Some(var) => var,
                    None => {
                        let ty = self.b.ty_array(i, 1);
                        let var = self.place_output(ty, &[(DEC_BUILTIN, BUILTIN_SAMPLE_MASK)]);
                        self.special[2] = Some(var);
                        var
                    }
                };
                let ptr = self.b.ty_ptr(SC_OUTPUT, i);
                let zero = self.k(0);
                let p = self.t(OP_ACCESS_CHAIN, ptr, &[var, zero]);
                let value = self.t(OP_BITCAST, i, &[ids[0]]);
                self.b.emit(OP_STORE, &[p, value]);
            }
        }
    }

    fn finish_modes(&mut self, early: bool) {
        if !self.module {
            self.b.add_capability(CAP_SIGNED_ZERO_INF_NAN_PRESERVE);
            self.b.add_execution_mode(EXEC_MODE_SIGNED_ZERO_INF_NAN_PRESERVE, &[32]);
        }
        match self.opts.stage {
            ShaderStage::Pixel => {
                self.b.add_execution_mode(EXEC_MODE_ORIGIN_UPPER_LEFT, &[]);
                if self.opts.target.nvk_ir && self.f.insts.iter().zip(&self.live).any(|(inst, &used)| used && inst.op == Op::QuadAny) {
                    self.b.add_extension("SPV_KHR_maximal_reconvergence");
                    self.b.add_execution_mode(EXEC_MODE_MAXIMALLY_RECONVERGES_KHR, &[]);
                    self.b.add_execution_mode(EXEC_MODE_QUAD_DERIVATIVES_KHR, &[]);
                    self.b.add_execution_mode(EXEC_MODE_REQUIRE_FULL_QUADS_KHR, &[]);
                }
                if early || self.opts.db_shader_control & 1 << 12 != 0 {
                    self.b.add_execution_mode(EXEC_MODE_EARLY_FRAGMENT_TESTS, &[]);
                }
            }
            ShaderStage::Mesh | ShaderStage::Vertex => {
                let size = super::mesh::group_size(self.f, self.opts);
                self.shapes.modes(&mut self.b, self.opts, size);
            }
            _ => {
                let size = super::family::group(self.f, self.opts);
                self.b.add_execution_mode(EXEC_MODE_LOCAL_SIZE, &size);
                if self.f.joined != 0 {
                    self.b.add_execution_mode(EXEC_MODE_JOINED_GROUPS, &[self.f.joined.into()]);
                }
                if let Some((capability, mode)) = self.quads {
                    self.b.add_capability(capability);
                    self.b.add_extension("SPV_KHR_compute_shader_derivatives");
                    self.b.add_execution_mode(mode, &[]);
                }
            }
        }
    }

    fn input(&mut self, ty: u32, builtin: u32) -> u32 {
        let var = match self.inputs.get(&(ty, builtin)) {
            Some(&var) => var,
            None => {
                let ptr = self.b.ty_ptr(SC_INPUT, ty);
                let var = self.b.global_var(ptr, SC_INPUT);
                self.b.decorate(var, DEC_BUILTIN, &[builtin]);
                if self.opts.stage == ShaderStage::Pixel && ty == self.b.ty_u32() {
                    self.b.decorate(var, DEC_FLAT, &[]);
                }
                self.b.add_interface_var(var);
                self.inputs.insert((ty, builtin), var);
                var
            }
        };
        self.t(OP_LOAD, ty, &[var])
    }

    fn index(&mut self) -> u32 {
        let u = self.b.ty_u32();
        self.input(u, BUILTIN_LOCAL_INVOCATION_INDEX)
    }

    fn lane(&mut self) -> Result<u32, Refused> {
        let u = self.b.ty_u32();
        if matches!(self.opts.stage, ShaderStage::Compute | ShaderStage::Mesh) {
            let index = self.index();
            let mask = self.k(self.lanes - 1);
            return Ok(self.t(OP_BITWISE_AND, u, &[index, mask]));
        }
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        Ok(self.input(u, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID))
    }

    fn push(&mut self, word: u32) -> u32 {
        let at = self.k(word);
        self.push_at(at)
    }

    fn push_at(&mut self, at: u32) -> u32 {
        let u = self.b.ty_u32();
        let var = self.b.push_constants_var();
        self.b.add_interface_var(var);
        let ptr = self.b.ty_ptr(SC_PUSH_CONSTANT, u);
        let zero = self.k(0);
        let p = self.t(OP_ACCESS_CHAIN, ptr, &[var, zero, at]);
        self.t(OP_LOAD, u, &[p])
    }

    pub fn global(&mut self, field: u32) -> u32 {
        let ty = self.b.ty_u64();
        let var = self.b.indexed_globals_var();
        let ptr = self.b.ty_ptr(SC_UNIFORM, ty);
        let at = self.k(field);
        let p = self.t(OP_ACCESS_CHAIN, ptr, &[var, at]);
        self.t(OP_LOAD, ty, &[p])
    }

    fn pointer(&mut self, at: u32, ty: u32, align: u32, constant: bool) -> u32 {
        let tag = align | if constant { READ_ONLY_BLOCK } else { 0 };
        let block = self.b.ty_phys_buf_block(ty, tag);
        let outer = self.b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, block);
        let p = self.t(OP_CONVERT_U_TO_PTR, outer, &[at]);
        let inner = self.b.ty_ptr(SC_PHYSICAL_STORAGE_BUFFER, ty);
        let zero = self.k(0);
        self.t(OP_ACCESS_CHAIN, inner, &[p, zero])
    }

    fn scope(&mut self) -> u32 {
        self.b.add_capability(CAP_GROUP_NON_UNIFORM);
        self.k(SCOPE_SUBGROUP)
    }

    fn quad(&mut self, value: u32, ty: u32, ctrl: u8) -> Result<u32, Refused> {
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_QUAD);
        let scope = self.scope();
        let from = |k: u32| ctrl as u32 >> (2 * k) & 3;
        if (1..4).all(|k| from(k) == from(0)) {
            let k = self.k(from(0));
            return Ok(self.t(OP_GROUP_NON_UNIFORM_QUAD_BROADCAST, ty, &[scope, value, k]));
        }
        for (dir, flip) in [(0u32, 1u32), (1, 2), (2, 3)] {
            if (0..4).all(|k| from(k) == k ^ flip) {
                let dir = self.k(dir);
                return Ok(self.t(OP_GROUP_NON_UNIFORM_QUAD_SWAP, ty, &[scope, value, dir]));
            }
        }
        let u = self.b.ty_u32();
        self.b.add_capability(CAP_GROUP_NON_UNIFORM_SHUFFLE);
        let lane = self.input(u, BUILTIN_SUBGROUP_LOCAL_INVOCATION_ID);
        let (three, high, one, bits) = (self.k(3), self.k(!3), self.k(1), self.k(ctrl.into()));
        let k = self.t(OP_BITWISE_AND, u, &[lane, three]);
        let base = self.t(OP_BITWISE_AND, u, &[lane, high]);
        let shift = self.t(OP_SHIFT_LEFT_LOGICAL, u, &[k, one]);
        let pick = self.t(OP_SHIFT_RIGHT_LOGICAL, u, &[bits, shift]);
        let pick = self.t(OP_BITWISE_AND, u, &[pick, three]);
        let src = self.t(OP_BITWISE_OR, u, &[base, pick]);
        Ok(self.t(OP_GROUP_NON_UNIFORM_SHUFFLE, ty, &[scope, value, src]))
    }

    fn not_uniform(&mut self, id: u32) {
        self.b.add_capability(CAP_SHADER_NON_UNIFORM);
        self.b.decorate(id, DEC_NON_UNIFORM, &[]);
    }

    fn image_type(&mut self, dim: u8, written: bool) -> u32 {
        let f = self.b.ty_f32();
        let (d, arrayed, ms) = match u32::from(dim) {
            SDIM_1D => (IMG_DIM_1D, 0, 0),
            SDIM_3D => (IMG_DIM_3D, 0, 0),
            SDIM_CUBE => (IMG_DIM_CUBE, 0, 0),
            SDIM_1D_ARRAY => (IMG_DIM_1D, 1, 0),
            SDIM_2D_ARRAY => (IMG_DIM_2D, 1, 0),
            SDIM_CUBE_ARRAY => (IMG_DIM_CUBE, 1, 0),
            SDIM_2DMS => (IMG_DIM_2D, 0, 1),
            SDIM_2DMS_ARRAY => (IMG_DIM_2D, 1, 1),
            _ => (IMG_DIM_2D, 0, 0),
        };
        if written {
            self.b.add_capability(CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT);
            self.b.add_capability(CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
        }
        self.b.ty_image(f, d, 0, arrayed, ms, if written { 2 } else { 1 }, IMG_FMT_UNKNOWN)
    }

    fn within(&mut self, at: V, most: u32) -> u32 {
        let index = self.id(at);
        if matches!(self.f.op(at), Op::Literal(_)) || self.f.most(at, 8) < most {
            return index;
        }
        let (u, last) = (self.b.ty_u32(), self.k(most - 1));
        self.glsl(GLSL_U_MIN, u, &[index, last])
    }

    fn element(&mut self, var: u32, ty: u32, at: V, most: u32) -> u32 {
        self.b.add_capability(CAP_RUNTIME_DESCRIPTOR_ARRAY);
        let ptr = self.b.ty_ptr(SC_UNIFORM_CONSTANT, ty);
        let mut index = self.within(at, most);
        let apart = !self.f.uniform(at);
        if apart {
            let u = self.b.ty_u32();
            index = self.t(OP_COPY_OBJECT, u, &[index]);
            self.not_uniform(index);
        }
        let p = self.t(OP_ACCESS_CHAIN, ptr, &[var, index]);
        let v = self.t(OP_LOAD, ty, &[p]);
        if apart {
            self.not_uniform(p);
            self.not_uniform(v);
        }
        v
    }

    fn image(&mut self, dim: u8, written: bool, at: V) -> u32 {
        if self.handles {
            self.bindless = true;
            self.b.add_capability(CAP_BINDLESS_TEXTURE);
            self.b.add_extension("SPV_NV_bindless_texture");
            let ty = self.image_type(dim, written);
            let word = self.id(at);
            return self.t(OP_CONVERT_U_TO_IMAGE, ty, &[word]);
        }
        let ((var, ty), most) = if written {
            self.b.add_capability(CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT);
            self.b.add_capability(CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
            let array = self.b.indexed_storage_image_array_var(UFAM_F32_UNKNOWN, sdim_to_udim(dim.into()));
            (array, joined_storage_capacity(UFAM_F32_UNKNOWN))
        } else {
            (self.b.indexed_sampled_image_array_var(NUM_F32, dim.into()), joined_sampled_capacity(NUM_F32, dim.into()))
        };
        self.element(var, ty, at, most)
    }

    fn sampled(&mut self, dim: u8, image: V, sampler: V) -> u32 {
        let ty = self.image_type(dim, false);
        let pair = self.b.ty_sampled_image(ty);
        if self.handles {
            self.bindless = true;
            self.b.add_capability(CAP_BINDLESS_TEXTURE);
            self.b.add_extension("SPV_NV_bindless_texture");
            let u = self.b.ty_u32();
            let (a, b) = (self.id(image), self.id(sampler));
            let both = self.t(OP_BITWISE_OR, u, &[a, b]);
            return self.t(OP_CONVERT_U_TO_SAMPLED_IMAGE, pair, &[both]);
        }
        let image = self.image(dim, false, image);
        let var = self.b.indexed_sampler_array_var();
        let ty = self.b.ty_sampler();
        let sampler = self.element(var, ty, sampler, MAX_SAMPLERS);
        self.t(OP_SAMPLED_IMAGE, pair, &[image, sampler])
    }

    fn cell(&mut self, slot: V, written: bool) -> u32 {
        let which = usize::from(written);
        let (var, ty) = match self.cells[which] {
            Some(pair) => pair,
            None => {
                let pair = self.b.cell_array(if written { CELLS_WRITTEN } else { CELLS_READ }, written);
                self.cells[which] = Some(pair);
                pair
            }
        };
        self.element(var, ty, slot, MAX_CELLS)
    }

    fn shared_word(&mut self, at: V) -> u32 {
        let u = self.b.ty_u32();
        let var = match self.shared {
            Some(var) => var,
            None => {
                let words = if self.opts.stage == ShaderStage::Mesh {
                    super::mesh::group_words(self.opts)
                } else {
                    self.f.shared.unwrap_or(self.opts.lds_bytes / 4) + 1
                };
                let array = self.b.ty_array(u, words);
                let ptr = self.b.ty_ptr(SC_WORKGROUP, array);
                let var = self.b.global_var(ptr, SC_WORKGROUP);
                self.b.add_interface_var(var);
                self.shared = Some(var);
                var
            }
        };
        let ptr = self.b.ty_ptr(SC_WORKGROUP, u);
        let at = self.id(at);
        self.t(OP_ACCESS_CHAIN, ptr, &[var, at])
    }

    fn group_words(&mut self, count: u32) -> u32 {
        let u = self.b.ty_u32();
        let array = self.b.ty_array(u, count);
        let ptr = self.b.ty_ptr(SC_WORKGROUP, array);
        let var = self.b.global_var(ptr, SC_WORKGROUP);
        self.b.add_interface_var(var);
        var
    }

    fn meeting_words(&mut self) -> u32 {
        if let Some(var) = self.meetings {
            return var;
        }
        let var = self.group_words(2 * WORDS * halves(self.f, self.opts));
        self.meetings = Some(var);
        var
    }

    fn half(&mut self) -> u32 {
        let u = self.b.ty_u32();
        if self.module {
            self.b.add_capability(CAP_GROUP_NON_UNIFORM);
            return self.input(u, BUILTIN_SUBGROUP_ID);
        }
        let (index, five) = (self.index(), self.k(5));
        self.t(OP_SHIFT_RIGHT_LOGICAL, u, &[index, five])
    }

    fn come_abreast(&mut self) -> Result<(), Refused> {
        let mut order = MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_WORKGROUP_MEMORY;
        // the fence before the wait lets earlier accesses end, the wait itself keeps later ones behind it
        if std::mem::take(&mut self.settled) {
            order |= MEM_SEM_UNIFORM_MEMORY | MEM_SEM_IMAGE_MEMORY;
        }
        if halves(self.f, self.opts) <= 2 {
            self.wait(order);
            return Ok(());
        }
        if !self.opts.target.nvk_ir {
            return refuse("halves of a wave that would meet on a driver that only stops the whole group");
        }
        let [wave, group, order] = [SCOPE_WAVE, SCOPE_WORKGROUP, order].map(|k| self.k(k));
        self.b.emit(OP_CONTROL_BARRIER, &[wave, group, order]);
        Ok(())
    }

    fn wait(&mut self, semantics: u32) {
        let (scope, semantics) = (self.k(SCOPE_WORKGROUP), self.k(semantics));
        self.b.emit(OP_CONTROL_BARRIER, &[scope, scope, semantics]);
    }

    fn atomic(&mut self, op: Atomic, ptr: u32, scope: u32, value: u32, other: Option<u32>, id: u32) {
        let u = self.b.ty_u32();
        let (scope, none) = (self.k(scope), self.k(MEM_SEM_NONE));
        let code = match op {
            Atomic::Swap => OP_ATOMIC_EXCHANGE,
            Atomic::Add => OP_ATOMIC_I_ADD,
            Atomic::Sub => OP_ATOMIC_I_SUB,
            Atomic::SMin => OP_ATOMIC_S_MIN,
            Atomic::UMin => OP_ATOMIC_U_MIN,
            Atomic::SMax => OP_ATOMIC_S_MAX,
            Atomic::UMax => OP_ATOMIC_U_MAX,
            Atomic::And => OP_ATOMIC_AND,
            Atomic::Or => OP_ATOMIC_OR,
            Atomic::Xor => OP_ATOMIC_XOR,
            Atomic::FMin | Atomic::FMax => unreachable!("a float atomic left whole"),
            Atomic::CmpSwap => {
                let seen = other.unwrap_or(value);
                self.b.define(OP_ATOMIC_COMPARE_EXCHANGE, u, id, &[ptr, scope, none, none, value, seen]);
                return;
            }
        };
        self.b.define(code, u, id, &[ptr, scope, none, value]);
    }

    fn sign_reaches(&self, v: V) -> bool {
        if self.f.most(v, 6) <= i32::MAX as u32 {
            return false;
        }
        let mut stack = vec![v];
        let mut seen = crate::lane::maps::HashSet::default();
        while let Some(v) = stack.pop() {
            if seen.len() > 64 || !seen.insert(v) {
                continue;
            }
            let of = self.f.args(v);
            match self.f.op(v) {
                Op::SBits | Op::Sar => return true,
                Op::Select => stack.extend(&of[1..]),
                Op::Phi | Op::IAdd | Op::ISub | Op::IMul | Op::SMin | Op::SMax | Op::UMin | Op::UMax | Op::And | Op::Or | Op::Xor => {
                    stack.extend(of);
                }
                _ => {}
            }
        }
        false
    }

    fn cut(&self, v: V, past: bool) -> bool {
        let mut stack = vec![v];
        let mut seen = crate::lane::maps::HashSet::default();
        while let Some(v) = stack.pop() {
            if seen.len() > 64 || !seen.insert(v) {
                continue;
            }
            let of = self.f.args(v);
            match self.f.op(v) {
                Op::CutHalf if !past || !self.f.span(of[0], 5).within(HALF_MOST.into()) => return true,
                Op::Select => stack.extend(&of[1..]),
                Op::Phi | Op::FNeg | Op::FAbs | Op::FromHalf | Op::ToHalf | Op::CutHalf | Op::Bits => stack.extend(of),
                _ => {}
            }
        }
        false
    }

    fn cut_inside(&self, v: V) -> bool {
        self.cut(v, false)
    }

    fn hold(&mut self, v: V, id: u32) -> u32 {
        if !self.cut(v, true) {
            return id;
        }
        let (f, bool_ty) = (self.b.ty_f32(), self.b.ty_bool());
        let (most, infinity) = (self.kf(HALF_MOST), self.kf(f32::INFINITY));
        let (size, held) = if self.f.span(v, 5).lo >= 0.0 {
            (id, self.glsl(GLSL_N_MIN, f, &[id, most]))
        } else {
            let least = self.kf(-HALF_MOST);
            (self.glsl(GLSL_F_ABS, f, &[id]), self.glsl(GLSL_N_CLAMP, f, &[id, least, most]))
        };
        let finite = self.t(OP_F_ORD_LESS_THAN, bool_ty, &[size, infinity]);
        self.t(OP_SELECT, f, &[finite, held, id])
    }

    fn class(&mut self, x: u32, mask: u16, half: bool, id: u32) {
        let bool_ty = self.b.ty_bool();
        let f = self.b.ty_f32();
        if mask == 3 {
            self.b.define(OP_IS_NAN, bool_ty, id, &[x]);
            return;
        }
        let a = self.glsl(GLSL_F_ABS, f, &[x]);
        let inf = self.kf(f32::INFINITY);
        let least = self.kf(if half { (-14f32).exp2() } else { f32::MIN_POSITIVE });
        let negative = (mask >> 5 & 1) | (mask >> 4 & 1) << 1 | (mask >> 3 & 1) << 2 | (mask >> 2 & 1) << 3;
        let positive = mask >> 6 & 15;
        let nan = mask & 3 != 0;
        let range = |s: &mut Self, set: u16| -> Option<u32> {
            Some(match set & 13 {
                0 => return None,
                1 => s.t(OP_F_ORD_LESS_THAN, bool_ty, &[a, least]),
                4 => {
                    let low = s.t(OP_F_ORD_GREATER_THAN_EQUAL, bool_ty, &[a, least]);
                    let high = s.t(OP_F_ORD_LESS_THAN, bool_ty, &[a, inf]);
                    s.t(OP_LOGICAL_AND, bool_ty, &[low, high])
                }
                5 => s.t(OP_F_ORD_LESS_THAN, bool_ty, &[a, inf]),
                8 => s.t(OP_F_ORD_EQUAL, bool_ty, &[a, inf]),
                12 => s.t(OP_F_ORD_GREATER_THAN_EQUAL, bool_ty, &[a, least]),
                9 => {
                    let low = s.t(OP_F_ORD_LESS_THAN, bool_ty, &[a, least]);
                    let high = s.t(OP_F_ORD_EQUAL, bool_ty, &[a, inf]);
                    s.t(OP_LOGICAL_OR, bool_ty, &[low, high])
                }
                _ => s.t(OP_F_ORD_LESS_THAN_EQUAL, bool_ty, &[a, inf]),
            })
        };
        if nan && negative == positive && negative & 13 == 8 {
            self.b.define(OP_F_UNORD_GREATER_THAN_EQUAL, bool_ty, id, &[a, inf]);
            return;
        }
        let mut parts = Vec::new();
        if negative == positive {
            parts.extend(range(self, negative));
        } else {
            let u = self.b.ty_u32();
            let (bits, zero) = (self.t(OP_BITCAST, u, &[x]), self.k(0));
            for (set, code) in [(negative, OP_S_LESS_THAN), (positive, OP_S_GREATER_THAN_EQUAL)] {
                let Some(r) = range(self, set) else { continue };
                let side = self.t(code, bool_ty, &[bits, zero]);
                parts.push(self.t(OP_LOGICAL_AND, bool_ty, &[r, side]));
            }
        }
        if nan {
            parts.push(self.t(OP_IS_NAN, bool_ty, &[x]));
        }
        let no = self.b.const_bool(false);
        let all = parts.into_iter().reduce(|p, q| self.t(OP_LOGICAL_OR, bool_ty, &[p, q])).unwrap_or(no);
        self.b.define(OP_COPY_OBJECT, bool_ty, id, &[all]);
    }

    fn compute(&mut self, v: V) -> Result<(), Refused> {
        let inst = &self.f.insts[v.0 as usize];
        let (op, ty_, exact) = (inst.op, inst.ty, inst.exact);
        let args = inst.args.clone();
        if matches!(op, Op::ToHalf | Op::CutHalf | Op::FromHalf | Op::Const(_) | Op::Undef) {
            return Ok(());
        }
        let id = self.id(v);
        let ty = self.ty(ty_);
        let u = self.b.ty_u32();
        let f = self.b.ty_f32();
        let bool_ty = self.b.ty_bool();
        let mut ids: Vec<u32> = args.iter().map(|&a| self.id(a)).collect();
        let hold = match op {
            Op::Color { slot, kind: 0, .. } => self.opts.ps_normalized & (1 << slot) == 0,
            Op::ImageWrite { .. } | Op::StoreTyped { .. } => true,
            _ => false,
        };
        if hold {
            for (id, &a) in ids.iter_mut().zip(&args) {
                if self.f.ty(a) == Ty::F32 {
                    *id = self.hold(a, *id);
                }
            }
        }
        if self.module && self.native(v, &ids, id, ty)? {
            if exact && matches!(op, Op::FMulLegacy | Op::FmaLegacy) {
                self.b.decorate(id, DEC_NO_CONTRACTION, &[]);
            }
            return Ok(());
        }
        let direct = |s: &mut Self, code: u32| s.b.define(code, ty, id, &ids);
        let ext = |s: &mut Self, code: u32| s.b.define(OP_GLSL + code, ty, id, &ids);
        match op {
            Op::FAdd => direct(self, OP_F_ADD),
            Op::FMul => direct(self, OP_F_MUL),
            Op::Fma => ext(self, GLSL_FMA),
            Op::FMulLegacy | Op::FmaLegacy => {
                let zero = self.kf(0.0);
                let sizes = [ids[0], ids[1]].map(|x| self.glsl(GLSL_F_ABS, f, &[x]));
                let least = self.glsl(GLSL_N_MIN, f, &sizes);
                let none = self.t(OP_F_ORD_EQUAL, bool_ty, &[least, zero]);
                let (whole, rest) = match ids.get(2) {
                    Some(&more) => (self.glsl(GLSL_FMA, f, &ids), more),
                    None => (self.t(OP_F_MUL, f, &ids), zero),
                };
                self.b.define(OP_SELECT, ty, id, &[none, rest, whole]);
            }
            Op::FMin => ext(self, GLSL_N_MIN),
            Op::FMax => ext(self, GLSL_N_MAX),
            Op::FNeg => direct(self, OP_F_NEGATE),
            Op::FAbs => ext(self, GLSL_F_ABS),
            Op::FSat => {
                let (zero, one) = (self.kf(0.0), self.kf(1.0));
                self.b.define(OP_GLSL + GLSL_N_CLAMP, ty, id, &[ids[0], zero, one]);
            }
            Op::Rcp => {
                let one = self.kf(1.0);
                self.b.define(OP_F_DIV, ty, id, &[one, ids[0]]);
            }
            Op::Rsq => ext(self, GLSL_INVERSE_SQRT),
            Op::Sqrt => ext(self, GLSL_SQRT),
            Op::Exp2 => ext(self, GLSL_EXP2),
            Op::Log2 => ext(self, GLSL_LOG2),
            Op::Sin | Op::Cos => {
                let k = f32::from_bits(if self.module { TURN_ROUNDED_NEAREST_AFTER } else { TURN_ROUNDED_DOWN_AFTER });
                let k = self.kf(k);
                let x = self.t(OP_F_MUL, f, &[ids[0], k]);
                self.b.define(OP_GLSL + if op == Op::Sin { GLSL_SIN } else { GLSL_COS }, ty, id, &[x]);
            }
            Op::Floor => ext(self, GLSL_FLOOR),
            Op::Ceil => ext(self, GLSL_CEIL),
            Op::Trunc => ext(self, GLSL_TRUNC),
            Op::Round => ext(self, GLSL_ROUND_EVEN),
            Op::Fract => ext(self, GLSL_FRACT),
            Op::Ldexp => {
                let i = self.b.ty_i32();
                let n = self.t(OP_BITCAST, i, &[ids[1]]);
                self.b.define(OP_GLSL + GLSL_LDEXP, ty, id, &[ids[0], n]);
            }
            Op::FCmp(c, ordered) => {
                let code = match (c, ordered) {
                    (Cmp::Eq, true) => OP_F_ORD_EQUAL,
                    (Cmp::Ne, true) => OP_F_ORD_NOT_EQUAL,
                    (Cmp::Lt, true) => OP_F_ORD_LESS_THAN,
                    (Cmp::Le, true) => OP_F_ORD_LESS_THAN_EQUAL,
                    (Cmp::Gt, true) => OP_F_ORD_GREATER_THAN,
                    (Cmp::Ge, true) => OP_F_ORD_GREATER_THAN_EQUAL,
                    (Cmp::Eq, false) => OP_F_UNORD_EQUAL,
                    (Cmp::Ne, false) => OP_F_UNORD_NOT_EQUAL,
                    (Cmp::Lt, false) => OP_F_UNORD_LESS_THAN,
                    (Cmp::Le, false) => OP_F_UNORD_LESS_THAN_EQUAL,
                    (Cmp::Gt, false) => OP_F_UNORD_GREATER_THAN,
                    (Cmp::Ge, false) => OP_F_UNORD_GREATER_THAN_EQUAL,
                };
                direct(self, code);
            }
            Op::FClass(mask) => self.class(ids[0], mask, self.f.ty(args[0]) == Ty::Half, id),
            Op::CubeFace | Op::CubeS | Op::CubeT | Op::CubeMajor => self.cube_part(op, [ids[0], ids[1], ids[2]], id),
            Op::UToF if !self.module && self.sign_reaches(args[0]) => {
                let (low, n, scale) = (self.k(0xffff), self.k(16), self.kf(65536.0));
                let (high, low) = (self.t(OP_SHIFT_RIGHT_LOGICAL, u, &[ids[0], n]), self.t(OP_BITWISE_AND, u, &[ids[0], low]));
                let [high, low] = [high, low].map(|x| self.t(OP_CONVERT_U_TO_F, f, &[x]));
                let high = self.t(OP_F_MUL, f, &[high, scale]);
                self.b.define(OP_F_ADD, ty, id, &[high, low]);
            }
            Op::UToF => direct(self, OP_CONVERT_U_TO_F),
            Op::SToF => {
                let i = self.b.ty_i32();
                let x = self.t(OP_BITCAST, i, &[ids[0]]);
                self.b.define(OP_CONVERT_S_TO_F, ty, id, &[x]);
            }
            Op::FToU => direct(self, OP_CONVERT_F_TO_U),
            Op::FToS => {
                let i = self.b.ty_i32();
                let x = self.t(OP_CONVERT_F_TO_S, i, &[ids[0]]);
                self.b.define(OP_BITCAST, ty, id, &[x]);
            }
            Op::HalfOf(k) => {
                let two = self.b.ty_vec(f, 2);
                let pair = self.glsl(GLSL_UNPACK_HALF_2X16, two, &[ids[0]]);
                self.b.define(OP_COMPOSITE_EXTRACT, ty, id, &[pair, k.into()]);
            }
            Op::ConvertHalves(cut) => {
                let high = ids.get(1).copied().unwrap_or_else(|| self.kf(0.0));
                if cut {
                    self.b.define(M_PACK_HALF_RTZ, ty, id, &[ids[0], high]);
                } else {
                    let pair = self.vector(f, &[ids[0], high]);
                    self.b.define(OP_GLSL + GLSL_PACK_HALF_2X16, ty, id, &[pair]);
                }
            }
            Op::PackHalves | Op::HalfBits if self.module && args.iter().any(|&a| self.cut_inside(a)) => {
                let rest = self.kf(0.0);
                self.b.define(M_PACK_HALF_RTZ, ty, id, &[ids[0], ids.get(1).copied().unwrap_or(rest)]);
            }
            Op::PackHalves => {
                let ids = [self.hold(args[0], ids[0]), self.hold(args[1], ids[1])];
                let pair = self.vector(f, &ids);
                self.b.define(OP_GLSL + GLSL_PACK_HALF_2X16, ty, id, &[pair]);
            }
            Op::HalfBits => {
                let zero = self.kf(0.0);
                let half = self.hold(args[0], ids[0]);
                let pair = self.vector(f, &[half, zero]);
                self.b.define(OP_GLSL + GLSL_PACK_HALF_2X16, ty, id, &[pair]);
            }
            Op::Paired(kind, picks) => {
                let half = self.b.ty_f16();
                let two = self.b.ty_vec(half, 2);
                let mut pairs = Vec::with_capacity(ids.len());
                for (k, &word) in ids.iter().enumerate() {
                    let mut pair = self.t(OP_BITCAST, two, &[word]);
                    let from = [0, 1].map(|lane| u32::from(picks.of(k, lane)));
                    if from != [0, 1] {
                        let parts = from.map(|at| self.t(OP_COMPOSITE_EXTRACT, half, &[pair, at]));
                        pair = self.t(OP_COMPOSITE_CONSTRUCT, two, &parts);
                    }
                    pairs.push(if picks.neg(k) { self.t(OP_F_NEGATE, two, &[pair]) } else { pair });
                }
                let code = match kind {
                    Pair::Add => OP_F_ADD,
                    Pair::Mul => OP_F_MUL,
                    Pair::Fma => OP_GLSL + GLSL_FMA,
                };
                let made = self.t(code, two, &pairs);
                self.b.define(OP_BITCAST, ty, id, &[made]);
            }
            Op::PackUnorm8(_) => return refuse("a byte packed"),
            Op::IAdd => direct(self, OP_I_ADD),
            Op::ISub if self.opts.target.abs_as_select && ty_ == Ty::U32 && self.f.is(args[0], 0) => {
                self.b.define(OP_S_NEGATE, ty, id, &[ids[1]]);
            }
            Op::ISub => direct(self, OP_I_SUB),
            Op::IMul => direct(self, OP_I_MUL),
            Op::UMulHigh | Op::SMulHigh => {
                let pair = self.b.ty_carry_result();
                let code = if op == Op::UMulHigh { OP_U_MUL_EXTENDED } else { OP_S_MUL_EXTENDED };
                let r = self.t(code, pair, &ids);
                self.b.define(OP_COMPOSITE_EXTRACT, ty, id, &[r, 1]);
            }
            Op::Shl => direct(self, OP_SHIFT_LEFT_LOGICAL),
            Op::Shr => direct(self, OP_SHIFT_RIGHT_LOGICAL),
            Op::Sar => direct(self, OP_SHIFT_RIGHT_ARITHMETIC),
            Op::And => direct(self, OP_BITWISE_AND),
            Op::Or => direct(self, OP_BITWISE_OR),
            Op::Xor => direct(self, OP_BITWISE_XOR),
            Op::Not => direct(self, OP_NOT),
            Op::UMin => ext(self, GLSL_U_MIN),
            Op::UMax => ext(self, GLSL_U_MAX),
            Op::SMin => ext(self, GLSL_S_MIN),
            Op::SMax if self.opts.target.abs_as_select && ty_ == Ty::U32 => {
                let pair = [0, 1].into_iter().find(|&i| {
                    let neg = args[1 - i];
                    self.f.op(neg) == Op::ISub && self.f.is(self.f.args(neg)[0], 0)
                        && self.f.args(neg)[1] == args[i]
                });
                if let Some(i) = pair {
                    let zero = self.k(0);
                    let negative = self.t(OP_S_LESS_THAN, bool_ty, &[ids[i], zero]);
                    self.b.define(OP_SELECT, ty, id, &[negative, ids[1 - i], ids[i]]);
                } else {
                    ext(self, GLSL_S_MAX);
                }
            }
            Op::SMax => ext(self, GLSL_S_MAX),
            Op::UBits => direct(self, OP_BITFIELD_U_EXTRACT),
            Op::SBits => direct(self, OP_BITFIELD_S_EXTRACT),
            Op::Insert(at, n) => {
                let (at, n) = (self.k(at.into()), self.k(n.into()));
                self.b.define(OP_BITFIELD_INSERT, ty, id, &[ids[0], ids[1], at, n]);
            }
            Op::BitCount => direct(self, OP_BIT_COUNT),
            Op::LowBit => ext(self, GLSL_FIND_I_LSB),
            Op::HighBit => ext(self, GLSL_FIND_U_MSB),
            Op::HighBitSigned => ext(self, GLSL_FIND_S_MSB),
            Op::Reverse => direct(self, OP_BIT_REVERSE),
            Op::Carry => {
                let sum = self.t(OP_I_ADD, u, &ids);
                self.b.define(OP_U_LESS_THAN, ty, id, &[sum, ids[0]]);
            }
            Op::Borrow => direct(self, OP_U_LESS_THAN),
            Op::UCmp(c) | Op::SCmp(c) => {
                let signed = matches!(op, Op::SCmp(_));
                let code = match (c, signed) {
                    (Cmp::Eq, _) => OP_I_EQUAL,
                    (Cmp::Ne, _) => OP_I_NOT_EQUAL,
                    (Cmp::Lt, false) => OP_U_LESS_THAN,
                    (Cmp::Le, false) => OP_U_LESS_THAN_EQUAL,
                    (Cmp::Gt, false) => OP_U_GREATER_THAN,
                    (Cmp::Ge, false) => OP_U_GREATER_THAN_EQUAL,
                    (Cmp::Lt, true) => OP_S_LESS_THAN,
                    (Cmp::Le, true) => OP_S_LESS_THAN_EQUAL,
                    (Cmp::Gt, true) => OP_S_GREATER_THAN,
                    (Cmp::Ge, true) => OP_S_GREATER_THAN_EQUAL,
                };
                direct(self, code);
            }
            Op::Bits => direct(self, OP_BITCAST),
            Op::Join64 => {
                let pair = self.vector(u, &ids);
                self.b.define(OP_BITCAST, ty, id, &[pair]);
            }
            Op::Low64 => direct(self, OP_U_CONVERT),
            Op::High64 => {
                let two = self.b.ty_vec(u, 2);
                let pair = self.t(OP_BITCAST, two, &ids);
                self.b.define(OP_COMPOSITE_EXTRACT, ty, id, &[pair, 1]);
            }
            Op::Shl64 => direct(self, OP_SHIFT_LEFT_LOGICAL),
            Op::Shr64 => direct(self, OP_SHIFT_RIGHT_LOGICAL),
            Op::Sar64 => direct(self, OP_SHIFT_RIGHT_ARITHMETIC),
            Op::Add64 => {
                let more = self.t(OP_U_CONVERT, ty, &[ids[1]]);
                self.b.define(OP_I_ADD, ty, id, &[ids[0], more]);
            }
            Op::Nonzero64 | Op::FAdd64 | Op::FMul64 | Op::Fma64 | Op::FToF64 | Op::F64ToF => {
                return refuse("64-bit arithmetic");
            }
            Op::BAnd => direct(self, OP_LOGICAL_AND),
            Op::BOr => direct(self, OP_LOGICAL_OR),
            Op::BXor => direct(self, OP_LOGICAL_NOT_EQUAL),
            Op::BNot => direct(self, OP_LOGICAL_NOT),
            Op::Select => direct(self, OP_SELECT),
            Op::LaneBit => {
                let lane = self.lane()?;
                let word = if ids.len() == 2 && !matches!(self.opts.stage, ShaderStage::Pixel) {
                    let k = self.k(32);
                    let upper = self.t(OP_U_GREATER_THAN_EQUAL, bool_ty, &[lane, k]);
                    self.t(OP_SELECT, u, &[upper, ids[1], ids[0]])
                } else {
                    ids[0]
                };
                let (mask, one, zero) = (self.k(31), self.k(1), self.k(0));
                let at = self.t(OP_BITWISE_AND, u, &[lane, mask]);
                let bit = self.t(OP_SHIFT_RIGHT_LOGICAL, u, &[word, at]);
                let bit = self.t(OP_BITWISE_AND, u, &[bit, one]);
                self.b.define(OP_I_NOT_EQUAL, ty, id, &[bit, zero]);
            }
            Op::MaskWord(0) | Op::HalfMask => {
                self.b.add_capability(CAP_GROUP_NON_UNIFORM_BALLOT);
                let scope = self.scope();
                let four = self.b.ty_vec(u, 4);
                let ballot = self.t(OP_GROUP_NON_UNIFORM_BALLOT, four, &[scope, ids[0]]);
                self.b.define(OP_COMPOSITE_EXTRACT, ty, id, &[ballot, 0]);
            }
            Op::MaskWord(_) => {
                let zero = self.k(0);
                self.b.define(OP_COPY_OBJECT, ty, id, &[zero]);
            }
            Op::ScalarNonzero => {
                let zero = self.k(0);
                let all = ids[1..].iter().fold(ids[0], |a, &b| self.t(OP_BITWISE_OR, u, &[a, b]));
                self.b.define(OP_I_NOT_EQUAL, ty, id, &[all, zero]);
            }
            Op::AnyLane => {
                self.b.add_capability(CAP_GROUP_NON_UNIFORM_VOTE);
                let scope = self.scope();
                self.b.define(OP_GROUP_NON_UNIFORM_ANY, ty, id, &[scope, ids[0]]);
            }
            Op::QuadAny => {
                self.b.add_capability(CAP_QUAD_CONTROL);
                self.b.add_extension("SPV_KHR_quad_control");
                self.b.add_capability(CAP_GROUP_NON_UNIFORM_VOTE);
                self.b.define(OP_QUAD_ANY, ty, id, &ids);
            }
            Op::First => {
                self.b.add_capability(CAP_GROUP_NON_UNIFORM_BALLOT);
                let scope = self.scope();
                self.b.define(OP_GROUP_NON_UNIFORM_BROADCAST_FIRST, ty, id, &[scope, ids[0]]);
            }
            Op::ReadLane => {
                self.b.add_capability(CAP_GROUP_NON_UNIFORM_SHUFFLE);
                let scope = self.scope();
                let mask = self.k(31);
                let lane = self.t(OP_BITWISE_AND, u, &[ids[1], mask]);
                self.b.define(OP_GROUP_NON_UNIFORM_SHUFFLE, ty, id, &[scope, ids[0], lane]);
            }
            Op::Shuffle => {
                self.b.add_capability(CAP_GROUP_NON_UNIFORM_SHUFFLE);
                let scope = self.scope();
                self.b.define(OP_GROUP_NON_UNIFORM_SHUFFLE, ty, id, &[scope, ids[0], ids[1]]);
            }
            Op::Meet => {
                let (&turn, words) = ids.split_last().unwrap();
                let var = self.meeting_words();
                let ptr = self.b.ty_ptr(SC_WORKGROUP, u);
                let half = self.half();
                let (one, side, pair) = (self.k(1), self.k(WORDS.trailing_zeros()), self.k(2 * WORDS));
                let other = self.t(OP_BITWISE_XOR, u, &[half, one]);
                let side = self.t(OP_SHIFT_LEFT_LOGICAL, u, &[turn, side]);
                let rows = [half, other].map(|half| {
                    let row = self.t(OP_I_MUL, u, &[half, pair]);
                    self.t(OP_I_ADD, u, &[row, side])
                });
                let place = |s: &mut Self, row: u32, k: usize| {
                    let k = s.k(k as u32);
                    let at = s.t(OP_I_ADD, u, &[row, k]);
                    s.t(OP_ACCESS_CHAIN, ptr, &[var, at])
                };
                for (k, &word) in words.iter().enumerate() {
                    let p = place(self, rows[0], k);
                    self.b.emit(OP_STORE, &[p, word]);
                }
                self.come_abreast()?;
                let parts: Vec<u32> = (0..words.len())
                    .map(|k| {
                        let p = place(self, rows[1], k);
                        self.t(OP_LOAD, u, &[p])
                    })
                    .collect();
                self.b.define(if parts.len() == 1 { OP_COPY_OBJECT } else { OP_COMPOSITE_CONSTRUCT }, ty, id, &parts);
            }
            Op::Abreast => self.come_abreast()?,
            Op::Settle => {
                let order = MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_UNIFORM_MEMORY | MEM_SEM_IMAGE_MEMORY;
                let (scope, order) = (self.k(SCOPE_WORKGROUP), self.k(order));
                self.b.emit(OP_MEMORY_BARRIER, &[scope, order]);
                self.settled = true;
            }
            Op::Reduce(kind) | Op::ReduceHalf(kind) => {
                self.b.add_capability(CAP_GROUP_NON_UNIFORM_ARITHMETIC);
                let scope = self.scope();
                let float = ty_ == Ty::F32 || ty_ == Ty::Half;
                let code = match (kind, float) {
                    (Reduce::Add, false) => OP_GROUP_NON_UNIFORM_I_ADD,
                    (Reduce::Add, true) => 350,
                    (Reduce::Min, _) => 355,
                    (Reduce::Max, _) => 358,
                    (Reduce::UMin, _) => OP_GROUP_NON_UNIFORM_U_MIN,
                    (Reduce::UMax, _) => OP_GROUP_NON_UNIFORM_U_MAX,
                    (Reduce::SMin, _) => OP_GROUP_NON_UNIFORM_S_MIN,
                    (Reduce::SMax, _) => OP_GROUP_NON_UNIFORM_S_MAX,
                    (Reduce::And, _) => OP_GROUP_NON_UNIFORM_BITWISE_AND,
                    (Reduce::Or, _) => OP_GROUP_NON_UNIFORM_BITWISE_OR,
                    (Reduce::Xor, _) => OP_GROUP_NON_UNIFORM_BITWISE_XOR,
                };
                self.b.define(code, ty, id, &[scope, GROUP_OPERATION_REDUCE, ids[0]]);
            }
            Op::QuadLane(ctrl) => {
                let r = self.quad(ids[0], ty, ctrl)?;
                self.b.define(OP_COPY_OBJECT, ty, id, &[r]);
            }
            Op::LaneXor(by) => {
                let scope = self.scope();
                let by = self.k(by.into());
                self.b.add_capability(CAP_GROUP_NON_UNIFORM_SHUFFLE);
                self.b.define(OP_GROUP_NON_UNIFORM_SHUFFLE_XOR, ty, id, &[scope, ids[0], by]);
            }
            Op::Prefix => {
                self.b.add_capability(CAP_GROUP_NON_UNIFORM_BALLOT);
                let scope = self.scope();
                let four = self.b.ty_vec(u, 4);
                let ballot = self.t(OP_GROUP_NON_UNIFORM_BALLOT, four, &[scope, ids[0]]);
                self.b.define(OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT, ty, id, &[scope, 2, ballot]);
            }
            Op::Push(word) => {
                let r = self.push(word.into());
                self.b.define(OP_COPY_OBJECT, ty, id, &[r]);
            }
            Op::PushAt => {
                let r = self.push_at(ids[0]);
                self.b.define(OP_COPY_OBJECT, ty, id, &[r]);
            }
            Op::Literal(k) => {
                while self.literals.len() <= usize::from(k) {
                    let at = self.literals.len() as u32;
                    let spec = self.b.spec_const_u32(at, 0);
                    self.literals.push(spec);
                }
                let spec = self.literals[usize::from(k)];
                self.b.define(OP_COPY_OBJECT, ty, id, &[spec]);
            }
            Op::Table { at, .. } => {
                let (table, first) = self.table(at);
                let index = if first == 0 {
                    ids[0]
                } else {
                    let first = self.k(first);
                    self.t(OP_I_ADD, u, &[ids[0], first])
                };
                let ptr = self.b.ty_ptr(SC_FUNCTION, u);
                let p = self.t(OP_ACCESS_CHAIN, ptr, &[table, index]);
                self.b.define(OP_LOAD, ty, id, &[p]);
            }
            Op::OneOf => {
                let words: Option<Vec<u32>> = args[1..].iter().map(|&a| self.f.constant(a)).collect();
                if let Some(words) = words {
                    let list = self.list(words);
                    let ptr = self.b.ty_ptr(SC_FUNCTION, u);
                    let p = self.t(OP_ACCESS_CHAIN, ptr, &[list, ids[0]]);
                    self.b.define(OP_LOAD, ty, id, &[p]);
                } else {
                    let mut r = ids[1];
                    for (k, &word) in ids[2..].iter().enumerate() {
                        let own = self.k(k as u32 + 1);
                        let on = self.t(OP_I_EQUAL, bool_ty, &[ids[0], own]);
                        r = self.t(OP_SELECT, u, &[on, word, r]);
                    }
                    self.b.define(OP_COPY_OBJECT, ty, id, &[r]);
                }
            }
            Op::Input(input) => {
                let r = self.builtin(input)?;
                self.b.define(OP_COPY_OBJECT, ty, id, &[r]);
            }
            Op::Interp { at, chan, mode } => {
                let r = self.attribute(at, chan, mode, false);
                self.b.define(OP_COPY_OBJECT, ty, id, &[r]);
            }
            Op::InterpHalf { at, chan, mode } => {
                let r = self.attribute(at, chan, mode, true);
                self.b.define(OP_COPY_OBJECT, ty, id, &[r]);
            }
            Op::Slope { down, coarse } => {
                self.b.add_capability(CAP_DERIVATIVE_CONTROL);
                direct(self, match (down, coarse) {
                    (false, false) => OP_DPDX_FINE,
                    (true, false) => OP_DPDY_FINE,
                    (false, true) => OP_DPDX_COARSE,
                    (true, true) => OP_DPDY_COARSE,
                });
            }
            Op::Part(k) => {
                if matches!(self.f.ty(args[0]), Ty::Words(1) | Ty::Floats(1)) {
                    self.b.define(OP_COPY_OBJECT, ty, id, &ids);
                } else {
                    self.b.define(OP_COMPOSITE_EXTRACT, ty, id, &[ids[0], k.into()]);
                }
            }
            Op::Title { dwords, offset, wide: row } => {
                let wide = self.b.ty_u64();
                let arena = self.global(0);
                let ids = self.table_at(&args, &ids, 4);
                let base = if self.f.is(args[1], 0) {
                    self.t(OP_U_CONVERT, wide, &[ids[0]])
                } else {
                    let pair = self.vector(u, &ids[..2]);
                    self.t(OP_BITCAST, wide, &[pair])
                };
                let mut at = self.t(OP_I_ADD, wide, &[arena, base]);
                if let Some(&more) = ids.get(2) {
                    let more = self.t(OP_U_CONVERT, wide, &[more]);
                    at = self.t(OP_I_ADD, wide, &[at, more]);
                }
                if offset != 0 {
                    let k = self.b.const_u64(offset as i64 as u64);
                    at = self.t(OP_I_ADD, wide, &[at, k]);
                }
                let align = if row {
                    let base = self.f.zeros(args[0], 6);
                    let more = args.get(2).map_or(u32::MAX, |&m| self.f.zeros(m, 6));
                    let zeros = (base & more & !(offset as u32)) | 3;
                    (1u32 << zeros.trailing_ones().min(4)).min(4 * u32::from(dwords))
                } else {
                    4
                };
                let p = self.pointer(at, ty, align, !self.stuck[v.0 as usize]);
                self.b.define(OP_LOAD, ty, id, &[p, MEM_ACCESS_ALIGNED, align]);
            }
            Op::Root { binding, lanes: 0, .. } => {
                let var = match self.roots.get(&binding) {
                    Some(&var) => var,
                    None => {
                        let var = self.b.words_block(SC_UNIFORM, SET, binding.into(), Some(MOST_CONSTANT_BYTES / 4));
                        self.roots.insert(binding, var);
                        var
                    }
                };
                let ptr = self.b.ty_ptr(SC_UNIFORM, u);
                let zero = self.k(0);
                let two = self.k(2);
                let at = match self.f.constant(args[0]) {
                    Some(bytes) => self.k(bytes / 4),
                    None => {
                        let (base, k) = match self.f.op(args[0]) {
                            Op::IAdd if self.f.constant(self.f.args(args[0])[1]).is_some() => {
                                (self.f.args(args[0])[0], self.f.constant(self.f.args(args[0])[1]).unwrap())
                            }
                            _ => (args[0], 0),
                        };
                        let known = self.ids[base.0 as usize] != 0 || self.f.insts[base.0 as usize].home != NOWHERE;
                        if k != 0 && known {
                            let base = self.id(base);
                            let word = self.t(OP_SHIFT_RIGHT_LOGICAL, u, &[base, two]);
                            let k = self.k(k / 4);
                            self.t(OP_I_ADD, u, &[word, k])
                        } else {
                            self.t(OP_SHIFT_RIGHT_LOGICAL, u, &[ids[0], two])
                        }
                    }
                };
                let p = self.t(OP_ACCESS_CHAIN, ptr, &[var, zero, at]);
                self.b.define(OP_LOAD, ty, id, &[p]);
            }
            Op::Root { binding, dwords, .. } => {
                let var = match self.roots.get(&binding) {
                    Some(&var) => var,
                    None => {
                        let var = self.b.words_block(SC_STORAGE_BUFFER, SET, binding.into(), None);
                        self.b.decorate(var, DEC_NON_WRITABLE, &[]);
                        self.roots.insert(binding, var);
                        var
                    }
                };
                self.b.add_capability(CAP_RAW_ACCESS_CHAINS);
                self.b.add_extension("SPV_NV_raw_access_chains");
                let stride = self.strides.get(&binding).copied().unwrap_or(0);
                let step = self.k(stride);
                let count = u32::from(dwords);
                let zeros = self.f.zeros(args[1], 6) & !stride;
                let align = 1u32 << zeros.trailing_ones().min(4);
                let pad = count == 3 && align == 16 && stride >= 16 && self.f.most(args[1], 6) <= stride - 16;
                let whole = if pad { 4 } else { count };
                let align = align.min(4 * whole.next_power_of_two());
                let inner = if whole == 1 { u } else { self.b.ty_vec(u, whole) };
                let ptr = self.b.ty_ptr(SC_STORAGE_BUFFER, inner);
                let p = self.t(OP_RAW_ACCESS_CHAIN, ptr, &[var, step, ids[0], ids[1], PER_ELEMENT]);
                self.b.decorate(p, DEC_NON_WRITABLE, &[]);
                if whole == count {
                    self.b.define(OP_LOAD, ty, id, &[p, MEM_ACCESS_ALIGNED, align]);
                } else {
                    let r = self.t(OP_LOAD, inner, &[p, MEM_ACCESS_ALIGNED, align]);
                    self.b.define(OP_VECTOR_SHUFFLE, ty, id, &[r, r, 0, 1, 2]);
                }
            }
            Op::Block { .. } => return refuse("a block of constants outside a module"),
            Op::Own => self.b.define(OP_COPY_OBJECT, ty, id, &ids),
            Op::Image | Op::Twin | Op::Kind | Op::Sampler { .. } | Op::Cell(_) => return refuse("a descriptor never settled"),
            Op::Memory { align, coherent, fixed, .. } => {
                let wide = self.b.ty_u64();
                let arena = self.global(0);
                let at = if self.f.is(args[1], 1) {
                    ids[0]
                } else {
                    let none = self.b.const_u64(0);
                    self.t(OP_SELECT, wide, &[ids[1], ids[0], none])
                };
                let at = self.t(OP_I_ADD, wide, &[arena, at]);
                let p = self.pointer(at, ty, align.into(), fixed && !self.stuck[v.0 as usize]);
                self.b.define(OP_LOAD, ty, id, &[p, MEM_ACCESS_ALIGNED | u32::from(coherent) * MEM_ACCESS_VOLATILE, align.into()]);
            }
            Op::StoreMemory { unit, coherent } => {
                let wide = self.b.ty_u64();
                let arena = self.global(0);
                let at = self.t(OP_I_ADD, wide, &[arena, ids[0]]);
                let (inner, value) = self.store_value(unit, &ids[2..]);
                let p = self.pointer(at, inner, unit.into(), false);
                self.b.emit(OP_STORE, &[p, value, MEM_ACCESS_ALIGNED | u32::from(coherent) * MEM_ACCESS_VOLATILE, unit.into()]);
            }
            Op::BufferAtomic(kind) => {
                let at = if self.module {
                    ids[0]
                } else {
                    let wide = self.b.ty_u64();
                    let arena = self.global(0);
                    self.t(OP_I_ADD, wide, &[arena, ids[0]])
                };
                let p = self.pointer(at, u, 4, false);
                self.atomic(kind, p, SCOPE_DEVICE, ids[2], ids.get(3).copied(), id);
            }
            Op::Typed { stored, .. } => {
                let image = self.cell(args[0], stored);
                self.b.define(if stored { OP_IMAGE_READ } else { OP_IMAGE_FETCH }, ty, id, &[image, ids[1]]);
            }
            Op::StoreTyped { .. } => {
                let image = self.cell(args[0], true);
                let value = self.vector(f, &ids[2..6]);
                self.b.emit(OP_IMAGE_WRITE, &[image, ids[1], value]);
            }
            Op::RayStart { .. } | Op::RayStep { .. } | Op::RayTake { .. } | Op::RayGet { .. } => self.ray(op, &ids, id, ty),
            Op::LoadShared => {
                let p = self.shared_word(args[0]);
                self.b.define(OP_LOAD, ty, id, &[p]);
            }
            Op::StoreShared => {
                let p = self.shared_word(args[0]);
                self.b.emit(OP_STORE, &[p, ids[1]]);
            }
            Op::SharedAtomic(kind) => {
                let p = self.shared_word(args[0]);
                self.atomic(kind, p, SCOPE_WORKGROUP, ids[1], ids.get(2).copied(), id);
            }
            Op::Sample(how) => self.sample(how, &args, &ids, id),
            Op::QueryLod(dim) => {
                self.b.add_capability(CAP_IMAGE_QUERY);
                let pair = self.sampled(dim, args[0], args[1]);
                let n = spatial(dim);
                let at = self.vector(f, &ids[2..2 + n]);
                self.b.define(OP_IMAGE_QUERY_LOD, ty, id, &[pair, at]);
            }
            Op::QuerySize(dim) => {
                self.b.add_capability(CAP_IMAGE_QUERY);
                let image = self.image(dim, false, args[0]);
                let n = size_parts(dim);
                let sized = if n == 1 { u } else { self.b.ty_vec(u, n as u32) };
                let size = self.t(OP_IMAGE_QUERY_SIZE_LOD, sized, &[image, ids[1]]);
                let levels = self.t(OP_IMAGE_QUERY_LEVELS, u, &[image]);
                let zero = self.k(0);
                let mut parts: Vec<u32> = (0..n)
                    .map(|k| if n == 1 { size } else { self.t(OP_COMPOSITE_EXTRACT, u, &[size, k as u32]) })
                    .collect();
                parts.resize(3, zero);
                parts.push(levels);
                self.b.define(OP_COMPOSITE_CONSTRUCT, ty, id, &parts);
            }
            Op::Fetch { dim, mip } => {
                let image = self.image(dim, false, args[0]);
                let n = texel_parts(dim);
                let i = self.b.ty_i32();
                let parts: Vec<u32> = ids[1..1 + n].iter().map(|&x| self.t(OP_BITCAST, i, &[x])).collect();
                let at = self.vector(i, &parts);
                let zero = self.k(0);
                let level = if mip || sampled_apart(dim) { ids[1 + n] } else { zero };
                let how = if sampled_apart(dim) { IMG_OP_SAMPLE } else { IMG_OP_LOD };
                self.b.define(OP_IMAGE_FETCH, ty, id, &[image, at, how, level]);
            }
            Op::ImageRead { dim, .. } | Op::ImageWrite { dim, .. } => {
                let image = self.image(dim, true, args[0]);
                let n = texel_parts(dim);
                let i = self.b.ty_i32();
                let parts: Vec<u32> = ids[1..1 + n].iter().map(|&x| self.t(OP_BITCAST, i, &[x])).collect();
                let at = self.vector(i, &parts);
                if matches!(op, Op::ImageRead { .. }) {
                    self.b.define(OP_IMAGE_READ, ty, id, &[image, at]);
                } else {
                    let value = self.vector(f, &ids[1 + n..5 + n]);
                    self.b.emit(OP_IMAGE_WRITE, &[image, at, value]);
                }
            }
            Op::ImageAtomic { dim, op: kind } => {
                let (var, image) = self.b.indexed_storage_image_array_var(UFAM_R32UI, sdim_to_udim(dim.into()));
                let ptr = self.b.ty_ptr(SC_UNIFORM_CONSTANT, image);
                let mut index = self.within(args[0], MAX_STORAGE_IMAGES);
                let apart = !self.f.uniform(args[0]);
                if apart {
                    index = self.t(OP_COPY_OBJECT, u, &[index]);
                    self.not_uniform(index);
                }
                let p = self.t(OP_ACCESS_CHAIN, ptr, &[var, index]);
                let n = coordinates(dim);
                let at = self.vector(u, &ids[1..1 + n]);
                let texel = self.b.ty_ptr(SC_IMAGE, u);
                let sample = self.k(0);
                let texel = self.t(OP_IMAGE_TEXEL_POINTER, texel, &[p, at, sample]);
                if apart {
                    self.not_uniform(p);
                    self.not_uniform(texel);
                }
                self.atomic(kind, texel, SCOPE_DEVICE, ids[1 + n], ids.get(2 + n).copied(), id);
            }
            Op::Barrier => {
                self.settled = false;
                self.wait(MEM_SEM_ACQUIRE_RELEASE | MEM_SEM_WORKGROUP_MEMORY | MEM_SEM_UNIFORM_MEMORY | MEM_SEM_IMAGE_MEMORY);
            }
            Op::Fence | Op::Reorder { .. } => {}
            Op::Color { .. } | Op::Depth | Op::Stencil | Op::Coverage => self.put(op, &ids),
            Op::Counts | Op::Position | Op::Distance { .. } | Op::Param { .. } | Op::Triangle => {
                self.shapes.put(&mut self.b, self.opts, op, &ids)?;
            }
            Op::Demote | Op::Leave | Op::Phi | Op::Const(_) | Op::Row(_) | Op::Undef | Op::ToHalf | Op::CutHalf | Op::FromHalf => unreachable!(),
        }
        if exact && matches!(op, Op::FAdd | Op::FMul | Op::Fma) {
            self.b.decorate(id, DEC_NO_CONTRACTION, &[]);
        }
        Ok(())
    }

    fn sample(&mut self, how: Sampling, args: &[V], ids: &[u32], id: u32) {
        let f = self.b.ty_f32();
        let four = self.b.ty_vec(f, 4);
        let pair = self.sampled(how.dim, args[0], args[1]);
        let n = coordinates(how.dim);
        let at = self.vector(f, &ids[2..2 + n]);
        let mut next = 2 + n;
        let mut take = |count: usize| {
            let from = next;
            next += count;
            from..next
        };
        let mut flags = 0;
        let mut more = Vec::new();
        match how.lod {
            Lod::Bias => {
                flags |= IMG_OP_BIAS;
                more.push(ids[take(1).start]);
            }
            Lod::Level if how.gather.is_none() => {
                flags |= IMG_OP_LOD;
                more.push(ids[take(1).start]);
            }
            Lod::Zero | Lod::Level if how.gather.is_none() => {
                flags |= IMG_OP_LOD;
                let zero = self.kf(0.0);
                more.push(zero);
            }
            Lod::Gradients => {
                flags |= IMG_OP_GRAD;
                let k = spatial(how.dim);
                for _ in 0..2 {
                    let r = take(k);
                    let g = self.vector(f, &ids[r]);
                    more.push(g);
                }
            }
            _ => {}
        }
        let dref = how.shadow.then(|| ids[take(1).start]);
        if how.offset {
            let word = args[take(1).start];
            let i = self.b.ty_i32();
            let k = spatial(how.dim);
            let field = |bits: u32, at: u32| ((bits >> at & 63) << 26) as i32 >> 26;
            if let Some(bits) = self.f.constant(word) {
                let parts: Vec<u32> = (0..k as u32).map(|c| self.b.const_i32(field(bits, 8 * c))).collect();
                let v = if k == 1 {
                    parts[0]
                } else {
                    let ty = self.b.ty_vec(i, k as u32);
                    self.b.const_composite(ty, &parts)
                };
                flags |= IMG_OP_CONST_OFFSET;
                more.push(v);
            } else {
                self.b.add_capability(CAP_IMAGE_GATHER_EXTENDED);
                let word = self.id(word);
                let word = self.t(OP_BITCAST, i, &[word]);
                let six = self.k(6);
                let parts: Vec<u32> = (0..k as u32)
                    .map(|c| {
                        let at = self.k(8 * c);
                        self.t(OP_BITFIELD_S_EXTRACT, i, &[word, at, six])
                    })
                    .collect();
                let v = self.vector(i, &parts);
                flags |= IMG_OP_OFFSET;
                more.push(v);
            }
        }
        if how.clamp {
            self.b.add_capability(CAP_MIN_LOD);
            flags |= IMG_OP_MIN_LOD;
            more.push(ids[take(1).start]);
        }
        let mut ops = vec![pair, at];
        let explicit = flags & (IMG_OP_LOD | IMG_OP_GRAD) != 0;
        if let Some(component) = how.gather {
            match dref {
                Some(d) => ops.push(d),
                None => ops.push(self.k(component.into())),
            }
            if flags != 0 {
                ops.push(flags);
                ops.extend(more);
            }
            self.b.define(if dref.is_some() { OP_IMAGE_DREF_GATHER } else { OP_IMAGE_GATHER }, four, id, &ops);
            return;
        }
        ops.extend(dref);
        if flags != 0 {
            ops.push(flags);
            ops.extend(more);
        }
        match dref {
            Some(_) => {
                let code = if explicit { OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD } else { OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD };
                let r = self.t(code, f, &ops);
                let zero = self.kf(0.0);
                self.b.define(OP_COMPOSITE_CONSTRUCT, four, id, &[r, zero, zero, zero]);
            }
            None => {
                let code = if explicit { OP_IMAGE_SAMPLE_EXPLICIT_LOD } else { OP_IMAGE_SAMPLE_IMPLICIT_LOD };
                self.b.define(code, four, id, &ops);
            }
        }
    }

    fn cube_part(&mut self, op: Op, [x, y, z]: [u32; 3], id: u32) {
        let f = self.b.ty_f32();
        let b = self.b.ty_bool();
        let zero = self.kf(0.0);
        let abs = [x, y, z].map(|v| self.glsl(GLSL_F_ABS, f, &[v]));
        let ge = |s: &mut Self, p: u32, q: u32| s.t(OP_F_ORD_GREATER_THAN_EQUAL, b, &[p, q]);
        let zx = ge(self, abs[2], abs[0]);
        let zy = ge(self, abs[2], abs[1]);
        let on_z = self.t(OP_LOGICAL_AND, b, &[zx, zy]);
        let on_y = ge(self, abs[1], abs[0]);
        let pick = |s: &mut Self, a: u32, b: u32, c: u32| {
            let r = s.t(OP_SELECT, f, &[on_y, b, a]);
            s.t(OP_SELECT, f, &[on_z, c, r])
        };
        let neg = |s: &mut Self, v: u32| s.t(OP_F_NEGATE, f, &[v]);
        let less = |s: &mut Self, v: u32| s.t(OP_F_ORD_LESS_THAN, b, &[v, zero]);
        let r = match op {
            Op::CubeMajor => {
                let two = self.kf(2.0);
                let m = pick(self, x, y, z);
                self.t(OP_F_MUL, f, &[m, two])
            }
            Op::CubeFace => {
                let mut side = |s: &mut Self, v: u32, k: f32| {
                    let low = less(s, v);
                    let (p, q) = (s.kf(k), s.kf(k + 1.0));
                    s.t(OP_SELECT, f, &[low, q, p])
                };
                let (a, b, c) = (side(self, x, 0.0), side(self, y, 2.0), side(self, z, 4.0));
                pick(self, a, b, c)
            }
            Op::CubeS => {
                let (nz, nx) = (neg(self, z), neg(self, x));
                let (lx, lz) = (less(self, x), less(self, z));
                let a = self.t(OP_SELECT, f, &[lx, z, nz]);
                let c = self.t(OP_SELECT, f, &[lz, nx, x]);
                pick(self, a, x, c)
            }
            _ => {
                let (ny, nz) = (neg(self, y), neg(self, z));
                let ly = less(self, y);
                let b = self.t(OP_SELECT, f, &[ly, nz, z]);
                pick(self, ny, b, ny)
            }
        };
        self.b.define(OP_COPY_OBJECT, f, id, &[r]);
    }

    fn join_tables(&mut self) -> Result<(), Refused> {
        let mut spans: Vec<(u32, u32)> = (0..self.f.insts.len())
            .filter(|&k| self.live[k])
            .filter_map(|k| match self.f.insts[k].op {
                Op::Table { at, count } => Some((at, at + u32::from(count))),
                _ => None,
            })
            .collect();
        spans.sort_unstable();
        for (at, end) in spans {
            match self.tables.last_mut() {
                Some(table) if at < table.end => table.end = table.end.max(end),
                _ => self.tables.push(Table { at, end, var: None }),
            }
        }
        let words: u32 = self.tables.iter().map(|t| t.end - t.at).sum();
        if words > MOST_CONSTANT_BYTES / 4 {
            return refuse("tables of the program past 64 KiB together");
        }
        Ok(())
    }

    fn table(&mut self, at: u32) -> (u32, u32) {
        let held = self.tables.partition_point(|t| t.at <= at) - 1;
        let Table { at: first, end, var } = self.tables[held];
        if let Some(var) = var {
            return (var, at - first);
        }
        let u = self.b.ty_u32();
        let words: Vec<u32> = (first as usize..end as usize)
            .map(|k| {
                let word = self.code.get(4 * k..4 * k + 4).map_or(0, |w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]));
                self.k(word)
            })
            .collect();
        let array = self.b.ty_array(u, end - first);
        let all = self.b.const_composite(array, &words);
        let var = self.b.local_var_init(array, all);
        self.tables[held].var = Some(var);
        (var, at - first)
    }

    fn list(&mut self, words: Vec<u32>) -> u32 {
        if let Some(&var) = self.lists.get(&words) {
            return var;
        }
        let u = self.b.ty_u32();
        let ids: Vec<u32> = words.iter().map(|&word| self.k(word)).collect();
        let array = self.b.ty_array(u, ids.len() as u32);
        let all = self.b.const_composite(array, &ids);
        let var = self.b.local_var_init(array, all);
        self.lists.insert(words, var);
        var
    }

    fn draw_input(&mut self, name: u32) -> u32 {
        self.b.add_capability(CAP_DRAW_PARAMETERS);
        let (i, u) = (self.b.ty_i32(), self.b.ty_u32());
        let v = self.input(i, name);
        self.t(OP_BITCAST, u, &[v])
    }

    fn mesh_group(&mut self) -> Result<u32, Refused> {
        let u = self.b.ty_u32();
        if self.module && !self.shapes.streamed() {
            return Ok(self.input(u, BUILTIN_WORKGROUP_INDEX));
        }
        let [x, y, z] = [self.builtin(Input::GroupId(0))?, self.builtin(Input::GroupId(1))?, self.builtin(Input::GroupId(2))?];
        if self.shapes.streamed() {
            let first = Shapes::first_group(&mut self.b);
            return Ok(self.t(OP_I_ADD, u, &[x, first]));
        }
        let [wide, high] = [self.builtin(Input::GroupCount(0))?, self.builtin(Input::GroupCount(1))?];
        let slice = self.t(OP_I_MUL, u, &[z, high]);
        let row = self.t(OP_I_ADD, u, &[slice, y]);
        let rows = self.t(OP_I_MUL, u, &[row, wide]);
        Ok(self.t(OP_I_ADD, u, &[rows, x]))
    }

    fn builtin(&mut self, input: Input) -> Result<u32, Refused> {
        let u = self.b.ty_u32();
        let three = self.b.ty_vec(u, 3);
        let size = self.f.size.unwrap_or(self.opts.workgroup_size.map(|n| n.max(1)));
        let flat = self.f.size.is_none() && flat_local_size(self.opts).is_some();
        Ok(match input {
            Input::LocalId(k) if size[usize::from(k)] == 1 && k > 0 => self.k(0),
            Input::LocalId(k) if flat => {
                let index = self.index();
                let shift = |s: &mut Self, v: u32, n: u32| {
                    if n == 1 {
                        v
                    } else if n.is_power_of_two() {
                        let n = s.k(n.trailing_zeros());
                        s.t(OP_SHIFT_RIGHT_LOGICAL, u, &[v, n])
                    } else {
                        let n = s.k(n);
                        s.t(OP_U_DIV, u, &[v, n])
                    }
                };
                let rest = |s: &mut Self, v: u32, n: u32| {
                    if n.is_power_of_two() {
                        let n = s.k(n - 1);
                        s.t(OP_BITWISE_AND, u, &[v, n])
                    } else {
                        let n = s.k(n);
                        s.t(OP_U_MOD, u, &[v, n])
                    }
                };
                match k {
                    0 => rest(self, index, size[0]),
                    1 => {
                        let row = shift(self, index, size[0]);
                        rest(self, row, size[1])
                    }
                    _ => shift(self, index, size[0] * size[1]),
                }
            }
            Input::LocalId(k) => {
                let v = self.input(three, BUILTIN_LOCAL_INVOCATION_ID);
                self.t(OP_COMPOSITE_EXTRACT, u, &[v, k.into()])
            }
            Input::GroupId(k) => {
                let v = self.input(three, BUILTIN_WORKGROUP_ID);
                self.t(OP_COMPOSITE_EXTRACT, u, &[v, k.into()])
            }
            Input::GroupCount(k) => {
                let v = self.input(three, BUILTIN_NUM_WORKGROUPS);
                self.t(OP_COMPOSITE_EXTRACT, u, &[v, k.into()])
            }
            Input::LaneInWave => self.lane()?,
            Input::Upper => {
                let bool_ty = self.b.ty_bool();
                let (half, one, zero) = (self.half(), self.k(1), self.k(0));
                let half = self.t(OP_BITWISE_AND, u, &[half, one]);
                self.t(OP_I_NOT_EQUAL, bool_ty, &[half, zero])
            }
            Input::WaveInGroup | Input::MeshWave => {
                let shift = self.lanes.trailing_zeros();
                let numbered = input == Input::WaveInGroup && self.module && self.quads.is_none();
                let (from, by) = if numbered && super::specialized(self.opts, super::WAVE_INDEX) {
                    (self.half(), shift - 5)
                } else {
                    (self.index(), shift)
                };
                if by == 0 {
                    return Ok(from);
                }
                let n = self.k(by);
                self.t(OP_SHIFT_RIGHT_LOGICAL, u, &[from, n])
            }
            Input::Index | Input::Thread => self.index(),
            Input::MeshGroup => self.mesh_group()?,
            Input::RowEnd(k) => {
                let first = MESH_ROW_PREFIX.start as u32;
                let wide = self.b.ty_u64();
                let words = [first, first + 1].map(|word| self.push(word));
                let pair = self.vector(u, &words);
                let list = self.t(OP_BITCAST, wide, &[pair]);
                let past = self.b.const_u64(4 * u64::from(k));
                let at = self.t(OP_I_ADD, wide, &[list, past]);
                let p = self.pointer(at, u, 4, true);
                self.t(OP_LOAD, u, &[p, MEM_ACCESS_ALIGNED, 4])
            }
            Input::Vertex => self.draw_input(BUILTIN_VERTEX_INDEX),
            Input::Instance => self.draw_input(BUILTIN_INSTANCE_INDEX),
            Input::FirstVertex => self.draw_input(BUILTIN_BASE_VERTEX),
            Input::FirstInstance => self.draw_input(BUILTIN_BASE_INSTANCE),
            Input::Live => self.helper.unwrap(),
            Input::FragCoord(c) => self.frag_coord(c),
            Input::Weight(set, k) => self.weight(set, k),
            Input::FrontFacing => {
                let bool_ty = self.b.ty_bool();
                self.input(bool_ty, BUILTIN_FRONT_FACING)
            }
            Input::Layer => {
                self.b.add_capability(CAP_GEOMETRY);
                let i = self.b.ty_i32();
                let v = self.flat_input(i, BUILTIN_LAYER);
                self.t(OP_BITCAST, u, &[v])
            }
            Input::SampleId => {
                self.b.add_capability(CAP_SAMPLE_RATE_SHADING);
                let i = self.b.ty_i32();
                let v = self.flat_input(i, BUILTIN_SAMPLE_ID);
                self.t(OP_BITCAST, u, &[v])
            }
            Input::SampleMask => {
                let i = self.b.ty_i32();
                let ty = self.b.ty_array(i, 1);
                let v = self.input(ty, BUILTIN_SAMPLE_MASK);
                let v = self.t(OP_COMPOSITE_EXTRACT, i, &[v, 0]);
                self.t(OP_BITCAST, u, &[v])
            }
            Input::PrimitiveId => return refuse("a primitive number"),
        })
    }
}

fn atomic_code(op: Atomic) -> u32 {
    match op {
        Atomic::Swap => OP_ATOMIC_EXCHANGE,
        Atomic::CmpSwap => OP_ATOMIC_COMPARE_EXCHANGE,
        Atomic::Add => OP_ATOMIC_I_ADD,
        Atomic::Sub => OP_ATOMIC_I_SUB,
        Atomic::SMin => OP_ATOMIC_S_MIN,
        Atomic::UMin => OP_ATOMIC_U_MIN,
        Atomic::SMax => OP_ATOMIC_S_MAX,
        Atomic::UMax => OP_ATOMIC_U_MAX,
        Atomic::And => OP_ATOMIC_AND,
        Atomic::Or => OP_ATOMIC_OR,
        Atomic::Xor => OP_ATOMIC_XOR,
        Atomic::FMin | Atomic::FMax => unreachable!("a float atomic left whole"),
    }
}

fn spatial(dim: u8) -> usize {
    match u32::from(dim) {
        SDIM_1D | SDIM_1D_ARRAY => 1,
        SDIM_3D | SDIM_CUBE | SDIM_CUBE_ARRAY => 3,
        _ => 2,
    }
}

fn coordinates(dim: u8) -> usize {
    match u32::from(dim) {
        SDIM_1D => 1,
        SDIM_2D | SDIM_1D_ARRAY => 2,
        SDIM_3D | SDIM_CUBE | SDIM_2D_ARRAY => 3,
        SDIM_CUBE_ARRAY => 4,
        _ => 2,
    }
}

fn sampled_apart(dim: u8) -> bool {
    matches!(u32::from(dim), SDIM_2DMS | SDIM_2DMS_ARRAY)
}

fn texel_parts(dim: u8) -> usize {
    match u32::from(dim) {
        SDIM_1D => 1,
        SDIM_3D | SDIM_2D_ARRAY | SDIM_2DMS_ARRAY => 3,
        _ => 2,
    }
}

fn size_parts(dim: u8) -> usize {
    match u32::from(dim) {
        SDIM_1D => 1,
        SDIM_3D | SDIM_2D_ARRAY | SDIM_2DMS_ARRAY | SDIM_CUBE_ARRAY => 3,
        _ => 2,
    }
}
