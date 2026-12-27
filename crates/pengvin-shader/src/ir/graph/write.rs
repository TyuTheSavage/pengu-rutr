use std::collections::HashMap;

use super::super::ops::*;
use super::super::{Code, Module};
use super::op::Class;
use super::*;

const SC_IMAGE: u32 = 11;

#[derive(Clone, PartialEq, Eq, Hash)]
enum Key {
    Bool,
    Int(u32, bool),
    Float(u32),
    Vector(u32, u32),
    Pointer(u32, u32),
    Pair(u32),
    Block(u32, bool),
    Sampled(u32),
    Sampler,
}

#[derive(Clone, Copy)]
struct Round {
    merge: u32,
    next: u32,
}

#[derive(Clone, Copy)]
enum Exit {
    Branch(u32),
    Return,
}

struct Writer<'a> {
    g: &'a Graph,
    out: Module,
    fresh: Code,
    body: Code,
    types: HashMap<Key, u32>,
    consts: HashMap<(u32, u64), u32>,
    ids: [Vec<u32>; 2],
    wants: Vec<u8>,
    labels: Vec<u32>,
    ends: Vec<u32>,
    now: u32,
    wide: Map<(Blk, Val, Val), u32>,
    vectors: Map<Ins, u32>,
    void: u32,
    lost: bool,
}

pub(super) fn module(g: &Graph, from: &Module) -> Fallible<Module> {
    let mut w = Writer {
        g,
        out: Module {
            bound: from.bound,
            glsl: from.glsl,
            capabilities: from.capabilities.clone(),
            extensions: from.extensions.clone(),
            vulkan_memory_model: from.vulkan_memory_model,
            paired_waves: from.paired_waves,
            model: from.model,
            entry: from.entry,
            entry_name: from.entry_name.clone(),
            interface: from.interface.clone(),
            modes: from.modes.clone(),
            names: Code::default(),
            annotations: Code::default(),
            decls: from.decls.clone(),
            functions: Code::default(),
        },
        fresh: Code::default(),
        body: Code::with_capacity(g.insts.len()),
        types: HashMap::new(),
        consts: HashMap::new(),
        ids: [vec![0; g.defs.len()], vec![0; g.defs.len()]],
        wants: vec![0; g.defs.len()],
        labels: vec![0; g.blocks.len()],
        ends: vec![0; g.blocks.len()],
        now: 0,
        wide: Map::default(),
        vectors: Map::default(),
        void: 0,
        lost: false,
    };
    let function = w.header(from);
    w.demand();
    let order = g.order();
    for &b in &order {
        w.labels[b as usize] = w.id();
    }
    let first = Graph::first(&g.body);
    w.body.push(OP_FUNCTION, w.void, from.entry, &[FUNC_CONTROL_NONE, function]);
    w.open(w.labels[first as usize]);
    w.locals();
    w.region(&g.body, Exit::Return, None, true)?;
    w.put(OP_FUNCTION_END, &[]);
    if w.lost {
        refuse!("a value is read before it is written");
    }
    Ok(w.finish())
}

impl Writer<'_> {
    fn id(&mut self) -> u32 {
        self.out.fresh()
    }

    fn put(&mut self, op: u32, a: &[u32]) {
        self.body.push(op, 0, 0, a);
    }

    fn header(&mut self, from: &Module) -> u32 {
        let mut function = 0;
        let mut keep: Set<u32> = Set::default();
        for (inst, a) in from.decls.iter() {
            keep.insert(inst.id);
            let id = inst.id;
            match (inst.op, a) {
                (OP_TYPE_VOID, _) => self.void = id,
                (OP_TYPE_FUNCTION, &[_]) => function = id,
                (OP_TYPE_BOOL, _) => {
                    self.types.insert(Key::Bool, id);
                }
                (OP_TYPE_INT, &[bits, signed]) => {
                    self.types.insert(Key::Int(bits, signed != 0), id);
                }
                (OP_TYPE_FLOAT, &[bits, ..]) => {
                    self.types.insert(Key::Float(bits), id);
                }
                (OP_TYPE_VECTOR, &[ty, n]) => {
                    self.types.insert(Key::Vector(ty, n), id);
                }
                (OP_TYPE_SAMPLED_IMAGE, &[ty]) => {
                    self.types.insert(Key::Sampled(ty), id);
                }
                (OP_TYPE_SAMPLER, _) => {
                    self.types.insert(Key::Sampler, id);
                }
                (OP_TYPE_POINTER, &[class, ty]) => {
                    self.types.entry(Key::Pointer(class, ty)).or_insert(id);
                }
                (OP_CONSTANT, a) => {
                    let value = u64::from(a[0]) | a.get(1).map_or(0, |&hi| u64::from(hi) << 32);
                    self.consts.insert((inst.ty, value), id);
                }
                (op @ (OP_CONSTANT_TRUE | OP_CONSTANT_FALSE), _) => {
                    self.consts.insert((inst.ty, u64::from(op == OP_CONSTANT_TRUE)), id);
                }
                _ => {}
            }
        }
        for (list, to) in [(&from.names, &mut self.out.names), (&from.annotations, &mut self.out.annotations)] {
            for (inst, a) in list.iter() {
                if inst.op == OP_MEMBER_DECORATE || keep.contains(&a[0]) {
                    to.copy(list, inst);
                }
            }
        }
        function
    }

    fn finish(mut self) -> Module {
        let mut used = vec![false; self.out.bound as usize];
        let mark = |used: &mut Vec<bool>, ty: u32, a: &[u32]| {
            for &w in std::iter::once(&ty).chain(a) {
                if let Some(u) = used.get_mut(w as usize) {
                    *u = true;
                }
            }
        };
        for (inst, a) in self.body.iter() {
            mark(&mut used, inst.ty, a);
        }
        let mut decls = std::mem::take(&mut self.out.decls);
        decls.append(&self.fresh);
        let mut kept = vec![true; decls.len()];
        let mut dropped: Set<u32> = Set::default();
        for (k, inst) in decls.insts.iter().enumerate().rev() {
            let spare = matches!(inst.op, OP_CONSTANT_TRUE..=OP_CONSTANT_NULL | OP_UNDEF | OP_TYPE_BOOL..=OP_TYPE_POINTER);
            if spare && !used[inst.id as usize] {
                kept[k] = false;
                dropped.insert(inst.id);
            } else {
                mark(&mut used, inst.ty, decls.args(inst));
            }
        }
        decls.retain(|k, _, _| kept[k]);
        self.out.decls = decls;
        for notes in [&mut self.out.names, &mut self.out.annotations] {
            notes.retain(|_, _, a| !dropped.contains(&a[0]));
        }
        self.out.functions = self.body;
        self.out
    }

    fn note(&mut self, id: u32, what: u32) {
        self.out.annotations.push(OP_DECORATE, 0, 0, &[id, what]);
    }

    fn ty(&mut self, key: Key) -> u32 {
        if let Some(&id) = self.types.get(&key) {
            return id;
        }
        let id = match key {
            Key::Pair(ty) => {
                let id = self.id();
                self.fresh.push(OP_TYPE_STRUCT, 0, id, &[ty, ty]);
                id
            }
            Key::Block(ty, sealed) => {
                let id = self.id();
                self.fresh.push(OP_TYPE_STRUCT, 0, id, &[ty]);
                self.note(id, DEC_BLOCK);
                self.out.annotations.push(OP_MEMBER_DECORATE, 0, 0, &[id, 0, DEC_OFFSET, 0]);
                if sealed {
                    self.out.annotations.push(OP_MEMBER_DECORATE, 0, 0, &[id, 0, DEC_NON_WRITABLE]);
                }
                id
            }
            ref simple => {
                let (op, args, cap) = match *simple {
                    Key::Bool => (OP_TYPE_BOOL, vec![], 0),
                    Key::Int(w, s) => (OP_TYPE_INT, vec![w, u32::from(s)], match w {
                        8 => CAP_INT8,
                        16 => CAP_INT16,
                        64 => CAP_INT64,
                        _ => 0,
                    }),
                    Key::Float(w) => (OP_TYPE_FLOAT, vec![w], match w {
                        16 => CAP_FLOAT16,
                        64 => CAP_FLOAT64,
                        _ => 0,
                    }),
                    Key::Vector(t, n) => (OP_TYPE_VECTOR, vec![t, n], 0),
                    Key::Pointer(c, t) => (OP_TYPE_POINTER, vec![c, t], 0),
                    Key::Sampled(t) => (OP_TYPE_SAMPLED_IMAGE, vec![t], 0),
                    Key::Sampler => (OP_TYPE_SAMPLER, vec![], 0),
                    _ => unreachable!(),
                };
                if cap != 0 {
                    self.out.capabilities.insert(cap);
                }
                let id = self.id();
                self.fresh.push(op, 0, id, &args);
                id
            }
        };
        self.types.insert(key, id);
        id
    }

    fn scalar(&mut self, class: Class, bits: u8) -> u32 {
        self.ty(match class {
            _ if bits == 1 => Key::Bool,
            Class::Float => Key::Float(bits.into()),
            _ => Key::Int(bits.into(), false),
        })
    }

    fn vector(&mut self, ty: u32, n: usize) -> u32 {
        if n == 1 { ty } else { self.ty(Key::Vector(ty, n as u32)) }
    }

    fn literal(&mut self, ty: u32, bits: u8, value: u64) -> u32 {
        if let Some(&id) = self.consts.get(&(ty, value)) {
            return id;
        }
        let id = self.id();
        match bits {
            1 => self.fresh.push(if value != 0 { OP_CONSTANT_TRUE } else { OP_CONSTANT_FALSE }, ty, id, &[]),
            64 => self.fresh.push(OP_CONSTANT, ty, id, &[value as u32, (value >> 32) as u32]),
            _ => self.fresh.push(OP_CONSTANT, ty, id, &[value as u32]),
        }
        self.consts.insert((ty, value), id);
        id
    }

    fn word(&mut self, value: u32) -> u32 {
        let ty = self.scalar(Class::Int, 32);
        self.literal(ty, 32, value.into())
    }

    fn arg(&self, ins: Ins, k: usize) -> Class {
        let i = self.g.inst(ins);
        match i.op {
            Op::Ldexp => if k == 0 { Class::Float } else { Class::Int },
            op if op.float_args() => Class::Float,
            Op::VarStore => match self.g.info_of(ins) {
                Info::Var { path, float: true, .. } if k >= path.iter().filter(|s| **s == Step::Index).count() => Class::Float,
                _ => Class::Int,
            },
            Op::ImageStore => {
                let Info::Tex(t) = self.g.info_of(ins) else { unreachable!() };
                let data = 1 + usize::from(t.coords)..1 + usize::from(t.coords) + usize::from(t.data);
                if data.contains(&k) && self.texel(t.image).0 { Class::Float } else { Class::Int }
            }
            Op::Tex => {
                let Info::Tex(t) = self.g.info_of(ins) else { unreachable!() };
                if t.op == OP_IMAGE_FETCH || k < 2 {
                    return Class::Int;
                }
                let mut at = 2 + usize::from(t.coords) + usize::from(t.dref);
                if k < at {
                    return Class::Float;
                }
                for bit in [IMG_OP_BIAS, IMG_OP_LOD, IMG_OP_GRAD, IMG_OP_CONST_OFFSET, IMG_OP_OFFSET, IMG_OP_SAMPLE, IMG_OP_MIN_LOD] {
                    if t.operands & bit == 0 {
                        continue;
                    }
                    let (n, class) = match bit {
                        IMG_OP_GRAD => (2 * usize::from(t.grads), Class::Float),
                        IMG_OP_CONST_OFFSET | IMG_OP_OFFSET => (t.offsets.into(), Class::Int),
                        IMG_OP_SAMPLE => (1, Class::Int),
                        _ => (1, Class::Float),
                    };
                    at += n;
                    if k < at {
                        return class;
                    }
                }
                Class::Int
            }
            Op::ImageQuery => match self.g.info_of(ins) {
                Info::Tex(t) if t.op == OP_IMAGE_QUERY_LOD && k >= 2 => Class::Float,
                _ => Class::Int,
            },
            _ => Class::Int,
        }
    }

    fn result(&self, ins: Ins) -> Class {
        let i = self.g.inst(ins);
        if i.op.float_result() {
            return Class::Float;
        }
        match self.g.info_of(ins) {
            Info::Tex(t) if t.float => Class::Float,
            Info::Var { float: true, .. } => Class::Float,
            _ => Class::Int,
        }
    }

    fn texel(&self, var: u32) -> (bool, bool) {
        let mut ty = if var & HEAP != 0 { var & !HEAP } else { self.g.var(var).ty };
        loop {
            ty = match self.g.types[ty as usize] {
                Ty::Array(t, _) | Ty::RuntimeArray(t) | Ty::Image(t) => t,
                Ty::Float(_) => return (true, false),
                Ty::Int(_, signed) => return (false, signed),
                _ => return (false, false),
            };
        }
    }

    fn demand(&mut self) {
        for b in self.g.order() {
            for &i in &self.g.blocks[b as usize].insts {
                for (k, &v) in self.g.args(i).iter().enumerate() {
                    self.wants[v as usize] |= if self.arg(i, k) == Class::Float { 2 } else { 1 };
                }
                let inst = self.g.inst(i);
                if matches!(inst.op, Op::Mul | Op::MulHiU | Op::MulHiS) {
                    let a = self.g.args(i);
                    let e = self.wide.entry((b, a[0], a[1])).or_insert(0);
                    *e |= if inst.op == Op::Mul { 1 } else { 2 };
                }
            }
        }
        for v in self.g.conditions() {
            self.wants[v as usize] |= 1;
        }
        self.wide.retain(|_, v| *v == 3);
        self.wide.values_mut().for_each(|v| *v = 0);
    }

    fn get(&mut self, v: Val, class: Class) -> u32 {
        let slot = usize::from(class == Class::Float);
        let known = self.ids[slot][v as usize];
        if known != 0 {
            return known;
        }
        let i = *self.g.def(v);
        let id = match i.op {
            Op::Const => {
                let ty = self.scalar(class, i.bits);
                self.literal(ty, i.bits, self.g.literals[i.info as usize])
            }
            Op::Undef => {
                let ty = self.scalar(class, i.bits);
                let id = self.id();
                self.fresh.push(OP_UNDEF, ty, id, &[]);
                id
            }
            Op::Spec => {
                let Info::Mode(id) = self.g.infos[i.info as usize] else { unreachable!() };
                if class == Class::Float {
                    let ty = self.scalar(class, i.bits);
                    return self.emit(OP_BITCAST, ty, &[id]);
                }
                id
            }
            _ => {
                self.lost = true;
                1
            }
        };
        self.ids[slot][v as usize] = id;
        id
    }

    fn emit(&mut self, op: u32, ty: u32, a: &[u32]) -> u32 {
        let id = self.id();
        self.body.push(op, ty, id, a);
        id
    }

    fn pack(&mut self, vals: &[Val], class: Class) -> u32 {
        if vals.len() == 1 {
            return self.get(vals[0], class);
        }
        if let Some(whole) = self.whole(vals, class) {
            return whole;
        }
        let parts: Vec<u32> = vals.iter().map(|&v| self.get(v, class)).collect();
        let ty = self.scalar(class, self.g.bits(vals[0]));
        let ty = self.vector(ty, vals.len());
        self.emit(OP_COMPOSITE_CONSTRUCT, ty, &parts)
    }

    fn whole(&self, vals: &[Val], class: Class) -> Option<u32> {
        let first = self.g.defs[vals[0] as usize];
        let i = self.g.inst(first.ins);
        if first.comp != 0 || usize::from(i.n) != vals.len() || self.result(first.ins) != class {
            return None;
        }
        vals.iter().enumerate().all(|(k, &v)| v == i.out + k as u32).then(|| self.vectors.get(&first.ins).copied())?
    }

    fn define(&mut self, ins: Ins, class: Class, id: u32) {
        let i = *self.g.inst(ins);
        let slot = usize::from(class == Class::Float);
        let ty = self.scalar(class, i.bits);
        if i.n > 1 {
            self.vectors.insert(ins, id);
        }
        for k in 0..u32::from(i.n) {
            let v = (i.out + k) as usize;
            if self.wants[v] == 0 && self.g.def(v as Val).op != Op::Ballot {
                continue;
            }
            self.ids[slot][v] = if i.n == 1 { id } else { self.emit(OP_COMPOSITE_EXTRACT, ty, &[id, k]) };
        }
    }

    fn recast(&mut self, ins: Ins, class: Class) {
        let i = *self.g.inst(ins);
        if i.bits == 1 {
            for v in i.out..i.out + u32::from(i.n) {
                let id = self.ids[0][v as usize].max(self.ids[1][v as usize]);
                self.ids[0][v as usize] = id;
                self.ids[1][v as usize] = id;
            }
            return;
        }
        let (from, to, other) = if class == Class::Float { (1, 0, Class::Int) } else { (0, 1, Class::Float) };
        for v in i.out..i.out + u32::from(i.n) {
            if self.wants[v as usize] & (1 << to) != 0 {
                let ty = self.scalar(other, i.bits);
                let id = self.ids[from][v as usize];
                self.ids[to][v as usize] = self.emit(OP_BITCAST, ty, &[id]);
            }
        }
    }

    fn open(&mut self, label: u32) {
        self.body.push(OP_LABEL, 0, label, &[]);
        self.now = label;
    }

    fn locals(&mut self) {
        let g = self.g;
        for var in g.vars.iter().filter(|v| v.local) {
            let ty = self.ty(Key::Pointer(var.class, var.ty));
            let start = (var.start != 0).then_some(var.start);
            self.body.push_parts(OP_VARIABLE, ty, var.id, &[var.class], start.as_slice());
        }
    }

    fn hollow(&self, region: &[Node]) -> bool {
        matches!(region, [Node::Block(b)] if self.g.blocks[*b as usize].insts.is_empty() && self.g.blocks[*b as usize].jump == Jump::Next)
    }

    fn region(&mut self, region: &[Node], exit: Exit, round: Option<Round>, opened: bool) -> Fallible<()> {
        let g = self.g;
        for (k, node) in region.iter().enumerate() {
            match *node {
                Node::Block(b) => {
                    if k > 0 || !opened {
                        self.open(self.labels[b as usize]);
                        self.phis(b);
                    }
                    for &i in &g.blocks[b as usize].insts {
                        if g.inst(i).op != Op::Phi {
                            self.inst(b, i)?;
                        }
                    }
                    self.ends[b as usize] = self.now;
                    match region.get(k + 1) {
                        Some(Node::Block(next)) => self.put(OP_BRANCH, &[self.labels[*next as usize]]),
                        Some(_) => {}
                        None => match (g.blocks[b as usize].jump, exit) {
                            (Jump::Next, Exit::Branch(to)) => self.put(OP_BRANCH, &[to]),
                            (Jump::Next, Exit::Return) | (Jump::Return, _) => self.put(OP_RETURN, &[]),
                            (Jump::Break, _) => self.put(OP_BRANCH, &[round.unwrap().merge]),
                            (Jump::Continue, _) => self.put(OP_BRANCH, &[round.unwrap().next]),
                            (Jump::Never, _) => self.put(OP_UNREACHABLE, &[]),
                        },
                    }
                }
                Node::If(i) => {
                    let branch = &g.ifs[i as usize];
                    let Some(&Node::Block(join)) = region.get(k + 1) else { unreachable!() };
                    let join = self.labels[join as usize];
                    let cond = self.get(branch.cond, Class::Int);
                    let control = if branch.lanes { SELECTION_CONTROL_DONT_FLATTEN } else { SELECTION_CONTROL_NONE };
                    let hollow = [0, 1].map(|k| self.hollow(&branch.arms[k]));
                    let skip = [hollow[0] && !hollow[1], hollow[1] && !hollow[0]];
                    let mut to = [join; 2];
                    for k in 0..2 {
                        let first = Graph::first(&branch.arms[k]);
                        if skip[k] {
                            self.ends[first as usize] = self.now;
                        } else {
                            to[k] = self.labels[first as usize];
                        }
                    }
                    self.put(OP_SELECTION_MERGE, &[join, control]);
                    self.put(OP_BRANCH_CONDITIONAL, &[cond, to[0], to[1]]);
                    for k in 0..2 {
                        if !skip[k] {
                            self.region(&branch.arms[k], Exit::Branch(join), round, false)?;
                        }
                    }
                }
                Node::Loop(l) => {
                    let body = &g.loops[l as usize].body;
                    let Some(&Node::Block(join)) = region.get(k + 1) else { unreachable!() };
                    let inner = Round { merge: self.labels[join as usize], next: self.id() };
                    let first = Graph::first(body);
                    let header = self.labels[first as usize];
                    let before = self.now;
                    self.put(OP_BRANCH, &[header]);
                    self.open(header);
                    let back = self.header_phis(first, before, inner.next);
                    let start = self.id();
                    self.put(OP_LOOP_MERGE, &[inner.merge, inner.next, g.loops[l as usize].control]);
                    self.put(OP_BRANCH, &[start]);
                    self.open(start);
                    self.region(body, Exit::Branch(inner.next), Some(inner), true)?;
                    self.open(inner.next);
                    for (id, ty, args) in back {
                        let mut words = Vec::with_capacity(2 * args.len());
                        for (v, p) in args {
                            words.push(self.get(v, Class::Int));
                            words.push(self.ends[p as usize]);
                        }
                        self.body.push(OP_PHI, ty, id, &words);
                    }
                    self.put(OP_BRANCH, &[header]);
                }
            }
        }
        Ok(())
    }

    fn phi_list(&self, b: Blk) -> Vec<Ins> {
        self.g.blocks[b as usize].insts.iter().copied().take_while(|&i| self.g.inst(i).op == Op::Phi).collect()
    }

    fn phis(&mut self, b: Blk) {
        let list = self.phi_list(b);
        let mut at = Vec::new();
        for &i in &list {
            let ty = self.scalar(Class::Int, self.g.inst(i).bits);
            let mut words = Vec::new();
            for (k, &v) in self.g.args(i).iter().enumerate() {
                words.push(self.get(v, Class::Int));
                words.push(self.ends[self.g.blocks[b as usize].preds[k] as usize]);
            }
            at.push(self.emit(OP_PHI, ty, &words));
        }
        self.name_phis(&list, &at);
    }

    fn name_phis(&mut self, list: &[Ins], ids: &[u32]) {
        for (&i, &id) in list.iter().zip(ids) {
            self.ids[0][self.g.inst(i).out as usize] = id;
        }
        for &i in list {
            self.recast(i, Class::Int);
        }
    }

    #[allow(clippy::type_complexity)]
    fn header_phis(&mut self, b: Blk, before: u32, next: u32) -> Vec<(u32, u32, Vec<(Val, Blk)>)> {
        let list = self.phi_list(b);
        let preds = &self.g.blocks[b as usize].preds;
        let mut ids = Vec::new();
        let mut back = Vec::new();
        for &i in &list {
            let bits = self.g.inst(i).bits;
            let ty = self.scalar(Class::Int, bits);
            let args = self.g.args(i);
            let start = self.get(args[0], Class::Int);
            let again = self.id();
            if args.len() == 1 {
                self.fresh.push(OP_UNDEF, ty, again, &[]);
            } else {
                back.push((again, ty, args.iter().copied().zip(preds.iter().copied()).skip(1).collect()));
            }
            ids.push(self.emit(OP_PHI, ty, &[start, before, again, next]));
        }
        self.name_phis(&list, &ids);
        back
    }

    fn inst(&mut self, b: Blk, ins: Ins) -> Fallible<()> {
        let g = self.g;
        let i = *g.inst(ins);
        let class = self.result(ins);
        let args = g.args(ins);
        let id = match i.op {
            Op::Mul | Op::MulHiU | Op::MulHiS if self.wide.contains_key(&(b, args[0], args[1])) || i.op != Op::Mul => {
                let ty = self.scalar(Class::Int, i.bits);
                let mut whole = self.wide.get(&(b, args[0], args[1])).copied().unwrap_or(0);
                if whole == 0 {
                    let pair = self.ty(Key::Pair(ty));
                    let (x, y) = (self.get(args[0], Class::Int), self.get(args[1], Class::Int));
                    let signed = i.op == Op::MulHiS || i.op == Op::Mul && g.blocks[b as usize].insts.iter().any(|&j| g.inst(j).op == Op::MulHiS && g.args(j) == args);
                    whole = self.emit(if signed { OP_S_MUL_EXTENDED } else { OP_U_MUL_EXTENDED }, pair, &[x, y]);
                    if let Some(slot) = self.wide.get_mut(&(b, args[0], args[1])) {
                        *slot = whole;
                    }
                }
                self.emit(OP_COMPOSITE_EXTRACT, ty, &[whole, u32::from(i.op != Op::Mul)])
            }
            Op::Copy => self.get(args[0], class),
            Op::High => {
                let whole = self.get(args[0], Class::Int);
                let ty = self.scalar(Class::Int, i.bits);
                let pair = self.vector(ty, 2);
                let pair = self.emit(OP_BITCAST, pair, &[whole]);
                self.emit(OP_COMPOSITE_EXTRACT, ty, &[pair, 1])
            }
            Op::Pack => {
                let pair = self.pack(args, Class::Int);
                let ty = self.scalar(Class::Int, i.bits);
                self.emit(OP_BITCAST, ty, &[pair])
            }
            op if op.pure() || op == Op::Select => self.alu(ins)?,
            Op::Load | Op::Store | Op::Atomic => {
                let Some(id) = self.global(ins) else { return Ok(()) };
                id
            }
            Op::VarLoad | Op::VarStore | Op::VarAtomic | Op::Interpolate => {
                let Some(id) = self.variable(ins)? else { return Ok(()) };
                id
            }
            Op::Read => self.native(ins),
            Op::Write => {
                self.native(ins);
                return Ok(());
            }
            Op::Tex | Op::ImageLoad | Op::ImageStore | Op::ImageAtomic | Op::ImageQuery => {
                let Some(id) = self.image(ins)? else { return Ok(()) };
                id
            }
            op if op.group() => self.group(ins)?,
            Op::Barrier | Op::MemoryBarrier => {
                let Info::Barrier { execution, memory, semantics } = *g.info_of(ins) else { unreachable!() };
                let (e, m, s) = (self.word(execution), self.word(memory), self.word(semantics));
                if i.op == Op::Barrier {
                    self.put(OP_CONTROL_BARRIER, &[e, m, s]);
                } else {
                    self.put(OP_MEMORY_BARRIER, &[m, s]);
                }
                return Ok(());
            }
            Op::WaveBarrier => {
                let id = self.id();
                self.body.push(OP_NVK_PAIR_FENCE, self.void, id, &[]);
                return Ok(());
            }
            Op::Demote | Op::EmitVertex | Op::EndPrimitive => {
                let op = match i.op {
                    Op::Demote => OP_DEMOTE_TO_HELPER_INVOCATION,
                    Op::EmitVertex => OP_EMIT_VERTEX,
                    _ => OP_END_PRIMITIVE,
                };
                self.put(op, &[]);
                return Ok(());
            }
            Op::SetMeshOutputs => {
                let a = [self.get(args[0], Class::Int), self.get(args[1], Class::Int)];
                self.put(OP_SET_MESH_OUTPUTS_EXT, &a);
                return Ok(());
            }
            Op::IsHelper => {
                let ty = self.scalar(Class::Int, 1);
                self.emit(OP_IS_HELPER_INVOCATION_EXT, ty, &[])
            }
            Op::Clock => {
                let Info::Mode(scope) = *g.info_of(ins) else { unreachable!() };
                let ty = self.scalar(Class::Int, i.bits);
                let ty = self.vector(ty, i.n.into());
                let scope = self.word(scope);
                self.emit(OP_READ_CLOCK_KHR, ty, &[scope])
            }
            other => refuse!("write {other:?}"),
        };
        if i.op == Op::Copy {
            for slot in 0..2 {
                let from = self.ids[slot][args[0] as usize];
                self.ids[slot][i.out as usize] = from;
            }
        }
        self.define(ins, class, id);
        self.recast(ins, class);
        Ok(())
    }

    fn alu(&mut self, ins: Ins) -> Fallible<u32> {
        let g = self.g;
        let i = *g.inst(ins);
        let args = g.args(ins);
        let class = self.result(ins);
        let ty = self.scalar(class, i.bits);
        let logical = g.bits(args[0]) == 1;
        let mut ids: Vec<u32> = (0..args.len()).map(|k| self.get(args[k], self.arg(ins, k))).collect();
        if matches!(i.op, Op::Shl | Op::Shr | Op::Sar) && !self.within(args[1], i.bits.into()) {
            let word = self.scalar(Class::Int, g.bits(args[1]));
            let most = self.literal(word, g.bits(args[1]), u64::from(i.bits) - 1);
            ids[1] = self.emit(OP_BITWISE_AND, word, &[ids[1], most]);
        }
        let op = match i.op {
            Op::Select => OP_SELECT,
            Op::And if logical => OP_LOGICAL_AND,
            Op::Or if logical => OP_LOGICAL_OR,
            Op::Xor | Op::Ne if logical => OP_LOGICAL_NOT_EQUAL,
            Op::Eq if logical => OP_LOGICAL_EQUAL,
            Op::Not if logical => OP_LOGICAL_NOT,
            Op::FNe if args[0] == args[1] => return Ok(self.emit(OP_IS_NAN, ty, &ids[..1])),
            Op::Sext => OP_S_CONVERT,
            Op::BfeS => OP_BITFIELD_S_EXTRACT,
            Op::F2S => OP_CONVERT_F_TO_S,
            Op::S2F => OP_CONVERT_S_TO_F,
            Op::AbsS => return Ok(self.emit(OP_GLSL + GLSL_S_ABS, ty, &ids)),
            Op::MinS => return Ok(self.emit(OP_GLSL + GLSL_S_MIN, ty, &ids)),
            Op::MaxS => return Ok(self.emit(OP_GLSL + GLSL_S_MAX, ty, &ids)),
            Op::MsbS => return Ok(self.emit(OP_GLSL + GLSL_FIND_S_MSB, ty, &ids)),
            Op::Ldexp => return Ok(self.emit(OP_GLSL + GLSL_LDEXP, ty, &ids)),
            Op::AlignByte => return Ok(self.emit(OP_NVK_ALIGN_BYTE, ty, &ids)),
            Op::HalfRtz | Op::TypedHalf => {
                return Ok(self.emit(if i.op == Op::HalfRtz { OP_NVK_HALF_RTZ } else { OP_NVK_TYPED_HALF }, ty, &ids));
            }
            Op::FAddRtz | Op::FMulRtz | Op::SinTurns | Op::CosTurns => {
                let op = match i.op {
                    Op::FAddRtz => OP_F_ADD_RTZ,
                    Op::FMulRtz => OP_F_MUL_RTZ,
                    Op::SinTurns => OP_SIN_TURNS,
                    _ => OP_COS_TURNS,
                };
                return Ok(self.emit(op, ty, &ids));
            }
            Op::PackHalf | Op::PackSnorm | Op::PackUnorm => {
                let f = self.scalar(Class::Float, 32);
                let f = self.vector(f, 2);
                let pair = self.emit(OP_COMPOSITE_CONSTRUCT, f, &ids);
                let op = match i.op {
                    Op::PackHalf => GLSL_PACK_HALF_2X16,
                    Op::PackSnorm => GLSL_PACK_SNORM_2X16,
                    _ => GLSL_PACK_UNORM_2X16,
                };
                return Ok(self.emit(OP_GLSL + op, ty, &[pair]));
            }
            Op::UnpackSnorm | Op::UnpackUnorm => {
                let half = self.scalar(Class::Int, 32);
                let whole = self.emit(OP_U_CONVERT, half, &ids);
                let pair = self.vector(ty, 2);
                let op = if i.op == Op::UnpackSnorm { GLSL_UNPACK_SNORM_2X16 } else { GLSL_UNPACK_UNORM_2X16 };
                let pair = self.emit(OP_GLSL + op, pair, &[whole]);
                return Ok(self.emit(OP_COMPOSITE_EXTRACT, ty, &[pair, 0]));
            }
            Op::Mantissa | Op::Exponent => refuse!("frexp"),
            op => {
                if let Some((code, ..)) = op.spirv() {
                    code
                } else if let Some((code, ..)) = op.glsl() {
                    let id = self.emit(OP_GLSL + code, ty, &ids);
                    if i.flags & EXACT != 0 {
                        self.note(id, DEC_NO_CONTRACTION);
                    }
                    return Ok(id);
                } else {
                    refuse!("alu {op:?}")
                }
            }
        };
        let id = self.emit(op, ty, &ids);
        if i.flags & EXACT != 0 {
            self.note(id, DEC_NO_CONTRACTION);
        }
        Ok(id)
    }

    fn within(&self, v: Val, limit: u64) -> bool {
        let fits = |v: Val| self.g.value(v).is_some_and(|k| k < limit);
        match (self.g.op(v), self.g.operands(v)) {
            (Op::And | Op::MinU, &[_, k]) => fits(k),
            (Op::BfeU, &[_, _, n]) => self.g.value(n).is_some_and(|n| n < 32 && 1 << n <= limit),
            _ => fits(v),
        }
    }

    fn global(&mut self, ins: Ins) -> Option<u32> {
        let g = self.g;
        let i = *g.inst(ins);
        let args = g.args(ins);
        let (bits, n) = if i.op == Op::Store { (g.bits(args[1]), args.len() - 1) } else { (i.bits, i.n.into()) };
        let (access, align, scope) = match *g.info_of(ins) {
            Info::Global { access, align, scope } => (access, align, scope),
            _ => (0, 0, 0),
        };
        match bits {
            8 => { self.out.capabilities.insert(CAP_STORAGE_BUFFER_8BIT_ACCESS); },
            16 => { self.out.capabilities.insert(CAP_STORAGE_BUFFER_16BIT_ACCESS); },
            _ => {}
        }
        let scalar = self.scalar(Class::Int, bits);
        let ty = self.vector(scalar, n);
        let block = self.ty(Key::Block(ty, access & SEALED != 0));
        let outer = self.ty(Key::Pointer(SC_PHYSICAL_STORAGE_BUFFER, block));
        let inner = self.ty(Key::Pointer(SC_PHYSICAL_STORAGE_BUFFER, ty));
        let address = self.get(args[0], Class::Int);
        let ptr = self.emit(OP_CONVERT_U_TO_PTR, outer, &[address]);
        let zero = self.word(0);
        let ptr = self.emit(OP_ACCESS_CHAIN, inner, &[ptr, zero]);
        if i.op == Op::Atomic {
            return Some(self.atomic(ins, ptr, &args[1..], ty));
        }
        let mask = access & !SEALED | if align != 0 { MEM_ACCESS_ALIGNED } else { 0 };
        let mut tail = Vec::new();
        if mask != 0 {
            tail.push(mask);
            if align != 0 {
                tail.push(align);
            }
            if mask & (MEM_ACCESS_MAKE_POINTER_AVAILABLE | MEM_ACCESS_MAKE_POINTER_VISIBLE) != 0 {
                tail.push(self.word(scope));
            }
        }
        if i.op == Op::Load {
            tail.insert(0, ptr);
            return Some(self.emit(OP_LOAD, ty, &tail));
        }
        let value = self.pack(&args[1..], Class::Int);
        tail.splice(0..0, [ptr, value]);
        self.put(OP_STORE, &tail);
        None
    }

    fn atomic(&mut self, ins: Ins, ptr: u32, data: &[Val], ty: u32) -> u32 {
        let (op, scope, semantics, unequal) = match self.g.info_of(ins) {
            Info::Atomic { op, scope, semantics, unequal } => (*op, *scope, *semantics, *unequal),
            Info::Var { op, scope, semantics, access, .. } => (*op, *scope, *semantics, *access),
            Info::Tex(t) => (t.op, t.scope, t.operands, 0),
            _ => unreachable!(),
        };
        let mut a = vec![ptr, self.word(scope), self.word(semantics)];
        if op == OP_ATOMIC_COMPARE_EXCHANGE {
            a.push(self.word(unequal));
        }
        for &v in data {
            let mut id = self.get(v, Class::Int);
            if self.g.bits(v) == 32 && Some(&ty) == self.types.get(&Key::Int(32, true)) {
                id = self.emit(OP_BITCAST, ty, &[id]);
            }
            a.push(id);
        }
        self.emit(op, ty, &a)
    }

    fn place(&mut self, var: u32, path: &[Step], args: &[Val]) -> Fallible<(u32, u32, u32, usize)> {
        let info = self.g.var(var).clone();
        let mut ty = info.ty;
        let mut a = vec![info.id];
        let mut used = 0;
        for step in path {
            match *step {
                Step::Member(k) => {
                    a.push(self.word(k));
                    let Ty::Struct(list) = &self.g.types[ty as usize] else { refuse!("member of no struct") };
                    ty = list[k as usize];
                }
                Step::Index => {
                    a.push(self.get(args[used], Class::Int));
                    used += 1;
                    ty = match self.g.types[ty as usize] {
                        Ty::Vector(t, _) | Ty::Array(t, _) | Ty::RuntimeArray(t) => t,
                        ref other => refuse!("index into {other:?}"),
                    };
                }
            }
        }
        if path.is_empty() {
            return Ok((info.id, ty, info.class, 0));
        }
        let ptr = self.ty(Key::Pointer(info.class, ty));
        Ok((self.emit(OP_ACCESS_CHAIN, ptr, &a), ty, info.class, used))
    }

    fn variable(&mut self, ins: Ins) -> Fallible<Option<u32>> {
        let g = self.g;
        let i = *g.inst(ins);
        let Info::Var { var, path, access, scope, op, .. } = g.info_of(ins) else { unreachable!() };
        let args = g.args(ins);
        let (ptr, ty, _, used) = self.place(*var, path, args)?;
        let mut tail = Vec::new();
        if *access != 0 && i.op != Op::VarAtomic {
            tail.push(*access);
            if access & (MEM_ACCESS_MAKE_POINTER_AVAILABLE | MEM_ACCESS_MAKE_POINTER_VISIBLE) != 0 {
                tail.push(self.word(*scope));
            }
        }
        Ok(match i.op {
            Op::VarLoad => {
                tail.insert(0, ptr);
                Some(self.emit(OP_LOAD, ty, &tail))
            }
            Op::VarStore => {
                let class = self.arg(ins, used);
                let mut value = self.pack(&args[used..], class);
                let natural = self.scalar(class, g.bits(args[used]));
                let natural = self.vector(natural, args.len() - used);
                if natural != ty {
                    value = self.emit(OP_BITCAST, ty, &[value]);
                }
                tail.splice(0..0, [ptr, value]);
                self.put(OP_STORE, &tail);
                None
            }
            Op::VarAtomic => Some(self.atomic(ins, ptr, &args[used..], ty)),
            _ => {
                let ty = self.scalar(self.result(ins), i.bits);
                let ty = self.vector(ty, i.n.into());
                let mut a = vec![ptr];
                if let Some(&v) = args.get(used) {
                    a.push(self.get(v, Class::Int));
                }
                Some(self.emit(OP_GLSL + *op, ty, &a))
            }
        })
    }

    fn native(&mut self, ins: Ins) -> u32 {
        let g = self.g;
        let i = *g.inst(ins);
        let Info::Read { kind, mode, at, var } = *g.info_of(ins) else { unreachable!() };
        let args = g.args(ins);
        let word = self.scalar(Class::Int, 32);
        let store = i.op == Op::Write;
        let ty = if store { self.void } else { self.vector(word, i.n.into()) };
        if matches!(kind, Kind::Constant | Kind::Place | Kind::Coherent | Kind::Shared) {
            let head = match kind {
                Kind::Shared => 1,
                _ => 3,
            };
            let mut a: Vec<u32> = args[..head].iter().map(|&v| self.get(v, Class::Int)).collect();
            if kind == Kind::Shared {
                a.insert(0, var);
            }
            a.push(self.word(at));
            if kind == Kind::Shared {
                a.extend([self.word(mode & 0xff), self.word(mode >> 8)]);
            }
            if store {
                a.push(self.pack(&args[head..], Class::Int));
            }
            if matches!(kind, Kind::Place | Kind::Coherent) {
                a.push(self.word(mode));
            }
            let op = match (kind, store) {
                (Kind::Constant, _) => OP_NVK_CONSTANT,
                (Kind::Place, false) => OP_NVK_READ,
                (Kind::Place, true) => OP_NVK_WRITE,
                (Kind::Coherent, false) => OP_NVK_READ_COHERENT,
                (Kind::Coherent, true) => OP_NVK_WRITE_COHERENT,
                (_, false) => OP_NVK_SHARED_READ,
                (_, true) => OP_NVK_SHARED_WRITE,
            };
            return self.emit(op, ty, &a);
        }
        let mut a: Vec<u32> = if kind == Kind::ReadBlock {
            vec![self.get(args[0], Class::Int), self.pack(&args[1..], Class::Int)]
        } else {
            args.iter().map(|&v| self.get(v, Class::Int)).collect()
        };
        let op = match kind {
            Kind::Scalar => OP_NVK_LOAD_SCALAR,
            Kind::Invariant => OP_NVK_LOAD_INVARIANT,
            Kind::Mutable => OP_NVK_LOAD_MUTABLE,
            Kind::BoundedScalar => OP_NVK_LOAD_BOUNDED,
            Kind::WarpBlock => OP_NVK_WARP_BLOCK,
            Kind::ReadBlock => OP_NVK_READ_BLOCK,
            Kind::IndexedRow => OP_NVK_INDEXED_ROW,
            _ => OP_NVK_RAW_WORDS,
        };
        if !matches!(kind, Kind::BoundedScalar | Kind::WarpBlock) {
            a.push(self.word(mode));
        }
        self.emit(op, ty, &a)
    }

    fn descriptor(&mut self, var: u32, index: Val, nonuniform: bool, load: bool) -> Fallible<(u32, u32)> {
        if var & HEAP != 0 {
            let (op, ty) = if var == HEAP { (OP_NVK_HEAP_SAMPLER, self.ty(Key::Sampler)) } else { (OP_NVK_HEAP_IMAGE, var & !HEAP) };
            let index = self.get(index, Class::Int);
            let id = self.emit(op, ty, &[index]);
            if nonuniform {
                self.note(id, DEC_NON_UNIFORM);
            }
            return Ok((id, ty));
        }
        let info = self.g.var(var).clone();
        let ty = match self.g.types[info.ty as usize] {
            Ty::RuntimeArray(t) | Ty::Array(t, _) => t,
            ref other => refuse!("descriptor {other:?}"),
        };
        let ptr = self.ty(Key::Pointer(info.class, ty));
        let index = self.get(index, Class::Int);
        let chain = self.emit(OP_ACCESS_CHAIN, ptr, &[var, index]);
        let id = if load { self.emit(OP_LOAD, ty, &[chain]) } else { chain };
        if nonuniform {
            self.note(chain, DEC_NON_UNIFORM);
            if load {
                self.note(id, DEC_NON_UNIFORM);
            }
        }
        Ok((id, ty))
    }

    fn image(&mut self, ins: Ins) -> Fallible<Option<u32>> {
        let g = self.g;
        let i = *g.inst(ins);
        let Info::Tex(t) = g.info_of(ins) else { unreachable!() };
        let args = g.args(ins);
        if t.op == OP_NVK_HEAP_ATOMIC {
            let (coords, data) = args[1..].split_at(t.coords.into());
            let mut a = vec![self.get(args[0], Class::Int), self.pack(coords, Class::Int), self.word(t.operands), self.word(t.scope)];
            for &v in data {
                a.push(self.get(v, Class::Int));
            }
            let ty = self.scalar(Class::Int, i.bits);
            return Ok(Some(self.emit(t.op, ty, &a)));
        }
        let (mut image, image_ty) = self.descriptor(t.image, args[0], t.image_nonuniform, i.op != Op::ImageAtomic)?;
        let mut at = 1;
        if t.sampler != 0 {
            let (sampler, _) = self.descriptor(t.sampler, args[1], t.sampler_nonuniform, true)?;
            let ty = self.ty(Key::Sampled(image_ty));
            image = self.emit(OP_SAMPLED_IMAGE, ty, &[image, sampler]);
            if t.image_nonuniform || t.sampler_nonuniform {
                self.note(image, DEC_NON_UNIFORM);
            }
            at = 2;
        }
        let coords = &args[at..at + usize::from(t.coords)];
        at += usize::from(t.coords);
        if i.op == Op::ImageAtomic {
            let ty = self.ty(Key::Int(i.bits.into(), t.signed));
            let ptr = self.ty(Key::Pointer(SC_IMAGE, ty));
            let (place, sample) = coords.split_at(coords.len() - 1);
            let place = self.pack(place, Class::Int);
            let sample = self.get(sample[0], Class::Int);
            let ptr = self.emit(OP_IMAGE_TEXEL_POINTER, ptr, &[image, place, sample]);
            let old = self.atomic(ins, ptr, &args[at..], ty);
            let word = self.scalar(Class::Int, i.bits);
            return Ok(Some(if t.signed { self.emit(OP_BITCAST, word, &[old]) } else { old }));
        }
        let mut a = vec![image];
        if !coords.is_empty() {
            let class = if matches!(i.op, Op::Tex) && t.op != OP_IMAGE_FETCH || t.op == OP_IMAGE_QUERY_LOD { Class::Float } else { Class::Int };
            a.push(self.pack(coords, class));
        }
        if t.dref {
            a.push(self.get(args[at], Class::Float));
            at += 1;
        }
        if t.op == OP_IMAGE_GATHER {
            a.push(self.word(t.component.into()));
        }
        if i.op == Op::ImageStore {
            let data = &args[at..at + usize::from(t.data)];
            at += usize::from(t.data);
            let (float, signed) = self.texel(t.image);
            let mut value = self.pack(data, if float { Class::Float } else { Class::Int });
            if signed {
                let ty = self.ty(Key::Int(32, true));
                let ty = self.vector(ty, data.len());
                value = self.emit(OP_BITCAST, ty, &[value]);
            }
            a.push(value);
        }
        if t.operands != 0 {
            a.push(t.operands);
            for bit in 0..12 {
                let bit = 1 << bit;
                if t.operands & bit == 0 {
                    continue;
                }
                match bit {
                    IMG_OP_GRAD => {
                        for _ in 0..2 {
                            a.push(self.pack(&args[at..at + usize::from(t.grads)], Class::Float));
                            at += usize::from(t.grads);
                        }
                    }
                    IMG_OP_CONST_OFFSET => {
                        let n = usize::from(t.offsets);
                        let parts: Vec<u32> = args[at..at + n].iter().map(|&v| self.get(v, Class::Int)).collect();
                        at += n;
                        if n == 1 {
                            a.push(parts[0]);
                        } else {
                            let ty = self.scalar(Class::Int, 32);
                            let ty = self.vector(ty, n);
                            let id = self.id();
                            self.fresh.push(OP_CONSTANT_COMPOSITE, ty, id, &parts);
                            a.push(id);
                        }
                    }
                    IMG_OP_OFFSET => {
                        a.push(self.pack(&args[at..at + usize::from(t.offsets)], Class::Int));
                        at += usize::from(t.offsets);
                    }
                    0x100 | 0x200 => a.push(self.word(t.scope)),
                    0x400 | 0x800 => {}
                    _ => {
                        let class = self.arg(ins, at);
                        a.push(self.get(args[at], class));
                        at += 1;
                    }
                }
            }
        }
        if i.op == Op::ImageStore {
            self.put(OP_IMAGE_WRITE, &a);
            return Ok(None);
        }
        let scalar = if t.float { self.scalar(Class::Float, i.bits) } else { self.ty(Key::Int(i.bits.into(), t.signed)) };
        let ty = self.vector(scalar, i.n.into());
        let mut id = self.emit(t.op, ty, &a);
        if t.signed && !t.float {
            let word = self.scalar(Class::Int, i.bits);
            let word = self.vector(word, i.n.into());
            id = self.emit(OP_BITCAST, word, &[id]);
        }
        Ok(Some(id))
    }

    fn group(&mut self, ins: Ins) -> Fallible<u32> {
        let g = self.g;
        let i = *g.inst(ins);
        let args = g.args(ins);
        let scope = self.word(SCOPE_SUBGROUP);
        let ty = self.scalar(Class::Int, i.bits);
        let ty = self.vector(ty, i.n.into());
        let op = match i.op {
            Op::Elect => OP_GROUP_NON_UNIFORM_ELECT,
            Op::Any => OP_GROUP_NON_UNIFORM_ANY,
            Op::All => 334,
            Op::Broadcast => OP_GROUP_NON_UNIFORM_BROADCAST,
            Op::BroadcastFirst => OP_GROUP_NON_UNIFORM_BROADCAST_FIRST,
            Op::Ballot => OP_GROUP_NON_UNIFORM_BALLOT,
            Op::InverseBallot => OP_GROUP_NON_UNIFORM_INVERSE_BALLOT,
            Op::BallotLsb => OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB,
            Op::BallotMsb => OP_GROUP_NON_UNIFORM_BALLOT_FIND_MSB,
            Op::Shuffle => OP_GROUP_NON_UNIFORM_SHUFFLE,
            Op::ShuffleXor => OP_GROUP_NON_UNIFORM_SHUFFLE_XOR,
            Op::QuadBroadcast => OP_GROUP_NON_UNIFORM_QUAD_BROADCAST,
            Op::QuadSwap => OP_GROUP_NON_UNIFORM_QUAD_SWAP,
            Op::BallotCount | Op::Reduce => {
                let Info::Group { op, how, cluster } = *g.info_of(ins) else { unreachable!() };
                let mut a = vec![scope, how, self.pack(args, Class::Int)];
                if cluster != 0 {
                    a.push(self.word(cluster));
                }
                return Ok(self.emit(op, ty, &a));
            }
            other => refuse!("group {other:?}"),
        };
        let mut a = vec![scope];
        match i.op {
            Op::InverseBallot | Op::BallotLsb | Op::BallotMsb => a.push(self.pack(args, Class::Int)),
            _ => {
                for &v in args {
                    a.push(self.get(v, Class::Int));
                }
            }
        }
        Ok(self.emit(op, ty, &a))
    }
}
