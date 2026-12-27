use std::collections::HashMap;
use std::rc::Rc;

use super::super::flow::{self, Block as Span};
use super::super::ops::*;
use super::super::{Code, Module, values};
use super::shape::{Item, Test, Tree, shape};
use super::*;
use crate::spirv::facts::{Fact, Facts};

#[derive(Clone, Copy)]
struct Line<'a> {
    op: u32,
    ty: u32,
    id: u32,
    a: &'a [u32],
}

#[derive(Clone, Copy)]
struct Handle {
    var: u32,
    index: Val,
    nonuniform: bool,
}

#[derive(Clone)]
enum Id {
    None,
    Vals(Rc<[Val]>),
    Slots { base: u32, ty: u32 },
    Var(Rc<Place>),
    Physical { address: Val, ty: u32, sealed: bool },
    Image(Handle),
    Sampled { image: Handle, sampler: Handle },
    Texel { image: Handle, coords: Rc<[Val]> },
}

struct Place {
    var: u32,
    path: Vec<Step>,
    args: Vec<Val>,
    ty: u32,
}

struct Fun {
    params: Vec<u32>,
    result: Option<u32>,
    blocks: Vec<Span>,
    tree: Tree,
}

struct Round {
    written: Rc<[u32]>,
    breaks: Vec<(Blk, Vec<Val>)>,
    continues: Vec<(Blk, Vec<Val>)>,
}

struct Reader<'a> {
    g: Graph,
    module: &'a Module,
    code: &'a Code,
    ids: Vec<Id>,
    functions: HashMap<u32, Rc<Fun>>,
    facts: &'a Facts,
    typed: Vec<u32>,
    exact: Vec<bool>,
    nonuniform: Vec<bool>,
    sealed: Vec<bool>,
    offsets: HashMap<(u32, u32), u32>,
    slots: Vec<Val>,
    slot_bits: Vec<u8>,
    log: Vec<(u32, Val)>,
    stamp: Vec<u32>,
    place: Vec<u32>,
    turn: u32,
    phis: Map<u32, (u32, u32)>,
    locals: Map<u32, (u32, u32)>,
    roots: Map<u32, u32>,
    changed: Set<u32>,
    results: Vec<(u32, u32)>,
    rounds: Vec<Round>,
    region: Region,
    at: Blk,
}

pub(super) fn graph(module: &Module, facts: &Facts) -> Fallible<Graph> {
    let bound = module.bound as usize;
    let mut r = Reader {
        g: Graph::new(),
        module,
        code: &module.functions,
        ids: vec![Id::None; bound],
        functions: HashMap::new(),
        facts,
        typed: vec![0; bound],
        exact: vec![false; bound],
        nonuniform: vec![false; bound],
        sealed: vec![false; bound],
        offsets: HashMap::new(),
        slots: Vec::new(),
        slot_bits: Vec::new(),
        log: Vec::new(),
        stamp: Vec::new(),
        place: Vec::new(),
        turn: 0,
        phis: Map::default(),
        locals: Map::default(),
        roots: Map::default(),
        changed: Set::default(),
        results: Vec::new(),
        rounds: Vec::new(),
        region: Vec::new(),
        at: 0,
    };
    r.g.types = vec![Ty::None; bound];
    r.globals()?;
    for inst in module.decls.insts.iter().chain(&module.functions.insts) {
        if inst.ty != 0 {
            r.typed[inst.id as usize] = inst.ty;
        }
    }
    r.functions()?;
    let first = r.g.block();
    r.at = first;
    r.region.push(Node::Block(first));
    r.call(module.entry, &[])?;
    r.g.body = std::mem::take(&mut r.region);
    Ok(r.g)
}

fn line(code: &Code, k: usize) -> Line<'_> {
    let inst = &code.insts[k];
    Line { op: inst.op, ty: inst.ty, id: inst.id, a: code.args(inst) }
}

impl<'a> Reader<'a> {
    fn line(&self, k: usize) -> Line<'a> {
        line(self.code, k)
    }

    fn phis(&self, block: &Span) -> impl Iterator<Item = Line<'a>> + use<'a> {
        let code = self.code;
        (block.start + 1..block.end).map(|k| line(code, k)).take_while(|l| l.op == OP_PHI)
    }

    fn op(&self, k: usize) -> u32 {
        self.code.insts[k].op
    }

    fn globals(&mut self) -> Fallible<()> {
        let module = self.module;
        let mut builtins: HashMap<u32, u32> = HashMap::new();
        self.g.stage = module.model;
        for (_, a) in module.modes.iter() {
            if let &[_, EXEC_MODE_LOCAL_SIZE, x, y, z] = a {
                self.g.local = [x, y, z];
            }
        }
        for (inst, a) in module.annotations.iter() {
            match (inst.op, a) {
                (OP_DECORATE, &[id, DEC_NO_CONTRACTION]) => self.exact[id as usize] = true,
                (OP_DECORATE, &[id, DEC_NON_UNIFORM]) => self.nonuniform[id as usize] = true,
                (OP_DECORATE, &[id, DEC_BUILTIN, which]) => {
                    builtins.insert(id, which);
                }
                (OP_MEMBER_DECORATE, &[id, _, DEC_NON_WRITABLE]) => self.sealed[id as usize] = true,
                (OP_MEMBER_DECORATE, &[id, member, DEC_OFFSET, offset]) => {
                    self.offsets.insert((id, member), offset);
                }
                _ => {}
            }
        }
        for (inst, a) in module.decls.iter() {
            let (op, ty, id) = (inst.op, inst.ty, inst.id as usize);
            match op {
                OP_TYPE_VOID => self.g.types[id] = Ty::Void,
                OP_TYPE_BOOL => self.g.types[id] = Ty::Bool,
                OP_TYPE_INT => self.g.types[id] = Ty::Int(a[0], a[1] != 0),
                OP_TYPE_FLOAT => self.g.types[id] = Ty::Float(a[0]),
                OP_TYPE_VECTOR => self.g.types[id] = Ty::Vector(a[0], a[1]),
                OP_TYPE_MATRIX => self.g.types[id] = Ty::Matrix(a[0], a[1]),
                OP_TYPE_ARRAY => {
                    let Id::Vals(n) = &self.ids[a[1] as usize] else { refuse!("array length") };
                    let n = self.g.value(n[0]).unwrap_or(0) as u32;
                    self.g.types[id] = Ty::Array(a[0], n);
                }
                OP_TYPE_RUNTIME_ARRAY => self.g.types[id] = Ty::RuntimeArray(a[0]),
                OP_TYPE_STRUCT => self.g.types[id] = Ty::Struct(a.to_vec()),
                OP_TYPE_POINTER => self.g.types[id] = Ty::Pointer(a[0], a[1]),
                OP_TYPE_IMAGE => self.g.types[id] = Ty::Image(a[0]),
                OP_TYPE_SAMPLER => self.g.types[id] = Ty::Sampler,
                OP_TYPE_SAMPLED_IMAGE => self.g.types[id] = Ty::SampledImage(a[0]),
                OP_TYPE_FUNCTION => self.g.types[id] = Ty::Function,
                OP_CONSTANT => {
                    let bits = self.scalar(ty)?;
                    let value = u64::from(a[0]) | a.get(1).map_or(0, |&hi| u64::from(hi) << 32);
                    let v = self.g.konst(bits, value);
                    self.ids[id] = Id::Vals([v].into());
                }
                OP_CONSTANT_TRUE | OP_CONSTANT_FALSE => {
                    let v = self.g.konst(1, u64::from(op == OP_CONSTANT_TRUE));
                    self.ids[id] = Id::Vals([v].into());
                }
                OP_CONSTANT_NULL | OP_UNDEF => {
                    let mut bits = Vec::new();
                    self.flat(ty, &mut bits)?;
                    let vals = bits.iter().map(|&b| if op == OP_UNDEF { self.g.undef(b) } else { self.g.konst(b, 0) }).collect();
                    self.ids[id] = Id::Vals(vals);
                }
                OP_CONSTANT_COMPOSITE => self.ids[id] = Id::Vals(self.join(a)?),
                OP_SPEC_CONSTANT => {
                    let bits = self.scalar(ty)?;
                    let info = self.g.info(Info::Mode(inst.id));
                    let ins = self.g.make(Op::Spec, bits, 1, &[], info, 0);
                    self.g.insts[ins as usize].block = NOWHERE;
                    self.ids[id] = Id::Vals([self.g.inst(ins).out].into());
                }
                OP_VARIABLE => {
                    let Ty::Pointer(class, ty) = self.g.types[ty as usize] else { refuse!("variable type") };
                    let init = match a.get(1) {
                        Some(&init) => Some(self.vals(init)?.to_vec()),
                        None => None,
                    };
                    self.var(Var { id: inst.id, class, ty, builtin: builtins.get(&inst.id).copied(), init, start: a.get(1).copied().unwrap_or(0), local: false });
                }
                other => refuse!("global {other}"),
            }
        }
        Ok(())
    }

    fn var(&mut self, var: Var) {
        let (id, ty) = (var.id, var.ty);
        let at = self.g.vars.len() as u32;
        self.g.vars.push(var);
        self.g.var_ids.insert(id, at);
        self.ids[id as usize] = Id::Var(Rc::new(Place { var: id, path: Vec::new(), args: Vec::new(), ty }));
    }

    fn scalar(&self, ty: u32) -> Fallible<u8> {
        Ok(match self.g.types[ty as usize] {
            Ty::Bool => 1,
            Ty::Int(w, _) | Ty::Float(w) => w as u8,
            ref other => refuse!("scalar {other:?}"),
        })
    }

    fn flat(&self, ty: u32, out: &mut Vec<u8>) -> Fallible<()> {
        match &self.g.types[ty as usize] {
            Ty::Vector(t, n) | Ty::Array(t, n) | Ty::Matrix(t, n) => {
                if *n > 1 << 14 {
                    refuse!("large composite");
                }
                for _ in 0..*n {
                    self.flat(*t, out)?;
                }
            }
            Ty::Struct(list) => {
                for &t in list {
                    self.flat(t, out)?;
                }
            }
            Ty::Void => {}
            _ => out.push(self.scalar(ty)?),
        }
        Ok(())
    }

    fn size(&self, ty: u32) -> Fallible<usize> {
        let mut bits = Vec::new();
        self.flat(ty, &mut bits)?;
        Ok(bits.len())
    }

    fn vector(&self, ty: u32) -> Fallible<(u8, u8)> {
        Ok(match self.g.types[ty as usize] {
            Ty::Vector(t, n) => (self.scalar(t)?, n as u8),
            _ => (self.scalar(ty)?, 1),
        })
    }

    fn vals(&self, id: u32) -> Fallible<Rc<[Val]>> {
        match &self.ids[id as usize] {
            Id::Vals(v) => Ok(v.clone()),
            _ => refuse!("id {id} is no value"),
        }
    }

    fn one(&self, id: u32) -> Fallible<Val> {
        Ok(self.vals(id)?[0])
    }

    fn join(&self, ids: &[u32]) -> Fallible<Rc<[Val]>> {
        let mut out = Vec::new();
        for &id in ids {
            out.extend_from_slice(&self.vals(id)?);
        }
        Ok(out.into())
    }

    fn literal(&self, id: u32) -> Fallible<u32> {
        match self.g.value(self.one(id)?) {
            Some(v) => Ok(v as u32),
            None => refuse!("id {id} is no literal"),
        }
    }

    fn functions(&mut self) -> Fallible<()> {
        let list = flow::functions(self.code);
        for &(begin, end) in &list {
            let head = self.line(begin);
            let mut params = Vec::new();
            for k in (begin + 1..end).take_while(|&k| self.op(k) == OP_FUNCTION_PARAMETER) {
                let param = self.line(k);
                if matches!(self.g.types[param.ty as usize], Ty::Pointer(..)) {
                    refuse!("pointer parameter");
                }
                params.push(param.id);
            }
            let blocks = flow::blocks_of(self.code, begin, end);
            let tree = shape(self.code, &blocks, &mut self.slots, &mut self.slot_bits)?;
            for block in &blocks {
                for phi in self.phis(block) {
                    let place = self.reserve(phi.ty)?;
                    self.phis.insert(phi.id, place);
                }
            }
            let result = (self.g.types[head.ty as usize] != Ty::Void).then_some(head.ty);
            self.functions.insert(head.id, Rc::new(Fun { params, result, blocks, tree }));
        }
        for (begin, end) in list {
            self.locals(begin, end)?;
        }
        Ok(())
    }

    fn reserve(&mut self, ty: u32) -> Fallible<(u32, u32)> {
        let base = self.slots.len() as u32;
        let mut bits = Vec::new();
        self.flat(ty, &mut bits)?;
        let n = bits.len();
        self.slots.resize(self.slots.len() + n, NONE);
        self.slot_bits.extend(bits);
        Ok((base, n as u32))
    }

    fn locals(&mut self, begin: usize, end: usize) -> Fallible<()> {
        let mut open: Map<u32, u32> = Map::default();
        for k in begin + 1..end {
            let l = self.line(k);
            match l.op {
                OP_VARIABLE => {
                    let Ty::Pointer(_, ty) = self.g.types[l.ty as usize] else { refuse!("variable type") };
                    open.insert(l.id, ty);
                    self.roots.insert(l.id, l.id);
                }
                OP_ACCESS_CHAIN => {
                    if let Some(&root) = self.roots.get(&l.a[0]) {
                        self.roots.insert(l.id, root);
                        if l.a[1..].iter().any(|&i| self.literal(i).is_err()) {
                            open.remove(&root);
                        }
                    }
                }
                OP_LOAD => {}
                OP_STORE => {
                    if self.roots.contains_key(&l.a[1]) {
                        refuse!("stored pointer");
                    }
                    if let Some(&root) = self.roots.get(&l.a[0]) {
                        self.changed.insert(root);
                    }
                }
                _ => {
                    if !self.roots.is_empty() && values(l.op, l.a).any(|id| self.roots.contains_key(&id)) {
                        refuse!("local pointer in {}", l.op);
                    }
                }
            }
        }
        for (id, ty) in open {
            if self.size(ty)? <= 64 {
                let place = self.reserve(ty)?;
                self.locals.insert(id, place);
            }
        }
        Ok(())
    }

    fn set(&mut self, slot: u32, v: Val) {
        let old = &mut self.slots[slot as usize];
        if *old != v {
            self.log.push((slot, *old));
            *old = v;
        }
    }

    fn put(&mut self, base: u32, vals: &[Val]) {
        for (k, &v) in vals.iter().enumerate() {
            self.set(base + k as u32, v);
        }
    }

    fn slot(&mut self, slot: u32) -> Val {
        match self.slots[slot as usize] {
            NONE => self.g.undef(self.slot_bits[slot as usize]),
            v => v,
        }
    }

    fn stamped(&mut self, slot: u32) -> bool {
        if self.stamp.len() < self.slots.len() {
            self.stamp.resize(self.slots.len(), 0);
            self.place.resize(self.slots.len(), 0);
        }
        std::mem::replace(&mut self.stamp[slot as usize], self.turn) == self.turn
    }

    fn undo(&mut self, mark: usize) -> Vec<(u32, Val)> {
        self.turn += 1;
        let mut changed = Vec::new();
        for k in mark..self.log.len() {
            let slot = self.log[k].0;
            if !self.stamped(slot) {
                changed.push((slot, self.slots[slot as usize]));
            }
        }
        while self.log.len() > mark {
            let (slot, old) = self.log.pop().unwrap();
            self.slots[slot as usize] = old;
        }
        changed
    }

    fn call(&mut self, id: u32, args: &[u32]) -> Fallible<Rc<[Val]>> {
        let fun = self.functions[&id].clone();
        for (&param, &arg) in fun.params.iter().zip(args) {
            self.ids[param as usize] = self.ids[arg as usize].clone();
        }
        let result = match fun.result {
            Some(ty) => self.reserve(ty)?,
            None => (0, 0),
        };
        for &flag in &fun.tree.flags {
            let no = self.g.konst(1, 0);
            self.set(flag, no);
        }
        self.results.push(result);
        let rounds = std::mem::take(&mut self.rounds);
        self.list(&fun, &fun.tree.items)?;
        self.rounds = rounds;
        self.results.pop();
        Ok((result.0..result.0 + result.1).map(|s| self.slot(s)).collect())
    }

    fn list(&mut self, fun: &Rc<Fun>, items: &[Item]) -> Fallible<bool> {
        for item in items {
            match item {
                Item::Code(b) => self.code(fun, *b)?,
                Item::Edge(from, to) => self.edge(fun, *from, *to)?,
                Item::Flag(slot) => {
                    let yes = self.g.konst(1, 1);
                    self.set(*slot, yes);
                }
                Item::Result(id) => {
                    let vals = self.vals(*id)?;
                    let (base, _) = *self.results.last().unwrap();
                    self.put(base, &vals);
                }
                Item::Jump(jump) => {
                    if matches!(jump, Jump::Break | Jump::Continue) {
                        let round = self.rounds.last().unwrap();
                        let vals = round.written.iter().map(|&s| self.slots[s as usize]).collect();
                        let round = self.rounds.last_mut().unwrap();
                        if *jump == Jump::Break { &mut round.breaks } else { &mut round.continues }.push((self.at, vals));
                    }
                    self.g.blocks[self.at as usize].jump = *jump;
                    return Ok(false);
                }
                Item::If { test, arms, lanes } => {
                    if !self.branch(fun, test, arms, *lanes)? {
                        return Ok(false);
                    }
                }
                Item::Loop(body, control) => {
                    if !self.repeat(fun, body, *control)? {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }

    fn open(&mut self) -> (Region, Blk) {
        let outer = (std::mem::take(&mut self.region), self.at);
        self.at = self.g.block();
        self.region.push(Node::Block(self.at));
        outer
    }

    fn test(&mut self, test: &Test) -> Fallible<Val> {
        Ok(match test {
            Test::Cond(id) => self.one(*id)?,
            Test::Flag(slot) => self.slot(*slot),
            Test::Case(id, literals) => {
                let sel = self.one(*id)?;
                let bits = self.g.bits(sel);
                if bits == 64 {
                    refuse!("wide switch");
                }
                let mut out = NONE;
                for &l in literals {
                    let k = self.g.konst(bits, l.into());
                    let hit = self.g.emit(self.at, Op::Eq, 1, &[sel, k]);
                    out = if out == NONE { hit } else { self.g.emit(self.at, Op::Or, 1, &[out, hit]) };
                }
                out
            }
        })
    }

    fn branch(&mut self, fun: &Rc<Fun>, test: &Test, arms: &[Vec<Item>; 2], lanes: bool) -> Fallible<bool> {
        let cond = self.test(test)?;
        let mark = self.log.len();
        let mut regions: [Region; 2] = Default::default();
        let mut ends = [None, None];
        for k in 0..2 {
            let outer = self.open();
            let falls = self.list(fun, &arms[k])?;
            let end = self.at;
            regions[k] = std::mem::replace(&mut self.region, outer.0);
            self.at = outer.1;
            let changed = self.undo(mark);
            if falls {
                ends[k] = Some((end, changed));
            }
        }
        let id = self.g.ifs.len() as u32;
        self.g.ifs.push(If { cond, arms: regions, lanes });
        self.region.push(Node::If(id));
        let join = self.g.block();
        self.region.push(Node::Block(join));
        self.at = join;
        match ends {
            [None, None] => return Ok(false),
            [Some((end, changed)), None] | [None, Some((end, changed))] => {
                self.g.blocks[join as usize].preds = vec![end];
                for (slot, v) in changed {
                    self.set(slot, v);
                }
            }
            [Some((left, one)), Some((right, two))] => {
                self.g.blocks[join as usize].preds = vec![left, right];
                self.turn += 1;
                let mut both: Vec<(u32, [Val; 2])> = Vec::with_capacity(one.len() + two.len());
                for (slot, v) in one {
                    self.stamped(slot);
                    self.place[slot as usize] = both.len() as u32;
                    both.push((slot, [v, self.slots[slot as usize]]));
                }
                for (slot, v) in two {
                    if self.stamped(slot) {
                        both[self.place[slot as usize] as usize].1[1] = v;
                    } else {
                        both.push((slot, [self.slots[slot as usize], v]));
                    }
                }
                for (slot, vals) in both {
                    let v = self.merge(join, slot, &vals);
                    self.set(slot, v);
                }
            }
        }
        Ok(true)
    }

    fn merge(&mut self, join: Blk, slot: u32, vals: &[Val]) -> Val {
        if vals.iter().all(|&v| v == vals[0]) {
            return vals[0];
        }
        let bits = self.slot_bits[slot as usize];
        let args: Vec<Val> = vals.iter().map(|&v| if v == NONE { self.g.undef(bits) } else { v }).collect();
        self.g.emit(join, Op::Phi, bits, &args)
    }

    fn written(&self, fun: &Fun, items: &[Item], out: &mut Set<u32>) {
        for item in items {
            match item {
                Item::Code(b) => self.written_block(fun, *b, out),
                Item::Edge(_, to) => {
                    let block = &fun.blocks[*to as usize];
                    for phi in self.phis(block) {
                        let (base, n) = self.phis[&phi.id];
                        out.extend(base..base + n);
                    }
                }
                Item::Flag(slot) => {
                    out.insert(*slot);
                }
                Item::If { arms, .. } => arms.iter().for_each(|a| self.written(fun, a, out)),
                Item::Loop(body, _) => self.written(fun, body, out),
                Item::Result(_) | Item::Jump(_) => {}
            }
        }
    }

    fn written_block(&self, fun: &Fun, b: u32, out: &mut Set<u32>) {
        let block = &fun.blocks[b as usize];
        for k in block.start + 1..block.end {
            if self.op(k) == OP_STORE
                && let Some(&(base, n)) = self.roots.get(&self.line(k).a[0]).and_then(|root| self.locals.get(root))
            {
                out.extend(base..base + n);
            }
        }
    }

    fn repeat(&mut self, fun: &Rc<Fun>, body: &[Item], control: u32) -> Fallible<bool> {
        let mut written = Set::default();
        self.written(fun, body, &mut written);
        let mut written: Vec<u32> = written.into_iter().collect();
        written.sort_unstable();
        let written: Rc<[u32]> = written.into();
        let mark = self.log.len();
        let before = self.at;
        let outer = self.open();
        let header = self.at;
        let mut phis = Vec::with_capacity(written.len());
        for &slot in written.iter() {
            let entry = self.slot(slot);
            let phi = self.g.emit(header, Op::Phi, self.slot_bits[slot as usize], &[entry]);
            phis.push(phi);
            self.set(slot, phi);
        }
        self.rounds.push(Round { written: written.clone(), breaks: Vec::new(), continues: Vec::new() });
        if self.list(fun, body)? {
            let vals = written.iter().map(|&s| self.slots[s as usize]).collect();
            let at = self.at;
            self.rounds.last_mut().unwrap().continues.push((at, vals));
        }
        let round = self.rounds.pop().unwrap();
        self.g.blocks[header as usize].preds = std::iter::once(before).chain(round.continues.iter().map(|c| c.0)).collect();
        for (k, &phi) in phis.iter().enumerate() {
            let slot = written[k];
            let mut args = vec![self.g.operands(phi)[0]];
            for (_, vals) in &round.continues {
                let v = if vals[k] == NONE { self.g.undef(self.slot_bits[slot as usize]) } else { vals[k] };
                args.push(v);
            }
            let ins = self.g.source(phi);
            self.g.set_args(ins, &args);
        }
        let region = std::mem::replace(&mut self.region, outer.0);
        self.at = outer.1;
        self.undo(mark);
        let id = self.g.loops.len() as u32;
        self.g.loops.push(Loop { body: region, control });
        self.region.push(Node::Loop(id));
        let join = self.g.block();
        self.region.push(Node::Block(join));
        self.at = join;
        if round.breaks.is_empty() {
            return Ok(false);
        }
        self.g.blocks[join as usize].preds = round.breaks.iter().map(|b| b.0).collect();
        for (k, &slot) in written.iter().enumerate() {
            let vals: Vec<Val> = round.breaks.iter().map(|b| b.1[k]).collect();
            let v = self.merge(join, slot, &vals);
            self.set(slot, v);
        }
        Ok(true)
    }

    fn edge(&mut self, fun: &Fun, from: u32, to: u32) -> Fallible<()> {
        let label = fun.blocks[from as usize].label;
        let block = &fun.blocks[to as usize];
        let mut writes = Vec::new();
        for l in self.phis(block) {
            let Some(pair) = l.a.chunks_exact(2).find(|p| p[1] == label) else { refuse!("phi without its edge") };
            writes.push((self.phis[&l.id].0, self.vals(pair[0])?));
        }
        for (base, vals) in writes {
            self.put(base, &vals);
        }
        Ok(())
    }

    fn code(&mut self, fun: &Fun, b: u32) -> Fallible<()> {
        let block = &fun.blocks[b as usize];
        for k in block.start + 1..block.end {
            let l = self.line(k);
            self.inst(l).map_err(|why| Unsupported(format!("{} in {:#x}", why.0, l.op)))?;
        }
        Ok(())
    }

    fn emit(&mut self, op: Op, bits: u8, args: &[Val]) -> Val {
        self.g.emit(self.at, op, bits, args)
    }

    fn full(&mut self, op: Op, bits: u8, n: u8, args: &[Val], info: Info) -> Rc<[Val]> {
        let info = self.g.info(info);
        let ins = self.g.make(op, bits, n, args, info, 0);
        self.g.append(self.at, ins);
        let out = self.g.inst(ins).out;
        (out..out + u32::from(n)).collect()
    }

    fn resize(&mut self, v: Val, bits: u8, signed: bool) -> Val {
        let from = self.g.bits(v);
        if from == bits {
            return v;
        }
        if let Some(x) = self.g.value(v) {
            let x = if signed { sext(x, from) as u64 } else { x };
            return self.g.konst(bits, x);
        }
        let op = if from > bits { Op::Low } else if signed { Op::Sext } else { Op::Zext };
        self.emit(op, bits, &[v])
    }

    fn cast(&mut self, vals: &[Val], bits: u8, n: usize) -> Rc<[Val]> {
        let mut vals = vals.to_vec();
        loop {
            let from = self.g.bits(vals[0]);
            if from == bits {
                debug_assert_eq!(vals.len(), n);
                return vals.into();
            }
            vals = if from < bits {
                vals.chunks(2).map(|p| self.emit(Op::Pack, 2 * from, p)).collect()
            } else {
                vals.iter().flat_map(|&v| [self.emit(Op::Low, from / 2, &[v]), self.emit(Op::High, from / 2, &[v])]).collect()
            };
        }
    }

    fn access(&self, a: &[u32]) -> Fallible<(u32, u32, u32)> {
        let Some(&mask) = a.first() else { return Ok((0, 0, 0)) };
        let mut rest = a[1..].iter();
        let mut align = 0;
        let mut scope = 0;
        if mask & MEM_ACCESS_ALIGNED != 0 {
            align = *rest.next().unwrap();
        }
        if mask & (MEM_ACCESS_MAKE_POINTER_AVAILABLE | MEM_ACCESS_MAKE_POINTER_VISIBLE) != 0 {
            scope = self.literal(*rest.next().unwrap())?;
        }
        Ok((mask & !MEM_ACCESS_ALIGNED, align, scope))
    }

    fn inst(&mut self, l: Line) -> Fallible<()> {
        let Line { op, id, a, .. } = l;
        match op {
            OP_PHI => {
                let (base, n) = self.phis[&id];
                let vals = (base..base + n).map(|s| self.slot(s)).collect();
                self.define(id, vals);
            }
            OP_SELECTION_MERGE | OP_LOOP_MERGE | OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_SWITCH | OP_RETURN | OP_RETURN_VALUE | OP_UNREACHABLE => {}
            OP_VARIABLE => self.local(l)?,
            OP_STORE => self.store(a)?,
            OP_IMAGE_WRITE => self.image_write(a)?,
            OP_CONTROL_BARRIER | OP_MEMORY_BARRIER => {
                let skip = usize::from(op == OP_CONTROL_BARRIER);
                let execution = if skip == 1 { self.literal(a[0])? } else { 0 };
                let info = Info::Barrier { execution, memory: self.literal(a[skip])?, semantics: self.literal(a[skip + 1])? };
                self.full(if skip == 1 { Op::Barrier } else { Op::MemoryBarrier }, 0, 0, &[], info);
            }
            OP_NVK_PAIR_FENCE | OP_DEMOTE_TO_HELPER_INVOCATION | OP_EMIT_VERTEX | OP_END_PRIMITIVE => {
                let op = match op {
                    OP_NVK_PAIR_FENCE => Op::WaveBarrier,
                    OP_EMIT_VERTEX => Op::EmitVertex,
                    OP_END_PRIMITIVE => Op::EndPrimitive,
                    _ => Op::Demote,
                };
                self.full(op, 0, 0, &[], Info::None);
            }
            OP_SET_MESH_OUTPUTS_EXT => {
                let args = self.join(a)?;
                self.full(Op::SetMeshOutputs, 0, 0, &args, Info::None);
            }
            OP_FUNCTION_CALL => {
                let vals = self.call(a[0], &a[1..])?;
                self.define(id, vals);
            }
            OP_ACCESS_CHAIN => self.chain(l)?,
            OP_CONVERT_U_TO_PTR => {
                let Ty::Pointer(_, ty) = self.g.types[l.ty as usize] else { refuse!("pointer type") };
                self.ids[id as usize] = Id::Physical { address: self.one(a[0])?, ty, sealed: self.sealed[ty as usize] };
            }
            OP_SAMPLED_IMAGE => {
                let (&Id::Image(image), &Id::Image(sampler)) = (&self.ids[a[0] as usize], &self.ids[a[1] as usize]) else {
                    refuse!("sampled image")
                };
                self.ids[id as usize] = Id::Sampled { image, sampler };
            }
            OP_IMAGE_TEXEL_POINTER => {
                let Id::Image(image) = self.ids[a[0] as usize] else { refuse!("texel pointer") };
                let coords = self.join(&a[1..])?;
                self.ids[id as usize] = Id::Texel { image, coords };
            }
            OP_NVK_HEAP_IMAGE | OP_NVK_HEAP_SAMPLER => {
                let var = HEAP | if op == OP_NVK_HEAP_IMAGE { l.ty } else { 0 };
                self.ids[id as usize] = Id::Image(Handle { var, index: self.one(a[0])?, nonuniform: self.nonuniform[id as usize] });
            }
            OP_NVK_WRITE | OP_NVK_WRITE_COHERENT | OP_NVK_SHARED_WRITE => self.write(op, a)?,
            OP_LOAD => {
                if let Some(vals) = self.load(l)? {
                    self.define(id, vals);
                }
            }
            OP_COPY_OBJECT => {
                self.ids[id as usize] = self.ids[a[0] as usize].clone();
                self.learn(id);
            }
            _ => {
                let vals = self.value(l)?;
                self.define(id, vals);
            }
        }
        Ok(())
    }

    fn define(&mut self, id: u32, vals: Rc<[Val]>) {
        self.ids[id as usize] = Id::Vals(vals);
        self.learn(id);
    }

    fn learn(&mut self, id: u32) {
        let known = self.facts.of(id);
        if known.is_empty() {
            return;
        }
        let Id::Vals(vals) = self.ids[id as usize].clone() else { return };
        for fact in known {
            let hint = match *fact {
                Fact::Uniform => Hint::Uniform,
                Fact::Between(lo, hi) => Hint::Between(lo, hi),
                Fact::Aligned(n) => Hint::Aligned(n),
                Fact::Immutable => Hint::Immutable,
                Fact::LiveUnder(mask) => match self.one(mask) {
                    Ok(v) => Hint::LiveUnder(v),
                    Err(_) => continue,
                },
            };
            for &v in vals.iter() {
                let list = self.g.hints.entry(v).or_default();
                if !list.contains(&hint) {
                    list.push(hint);
                }
            }
        }
    }

    fn local(&mut self, l: Line) -> Fallible<()> {
        let a = l.a;
        let Ty::Pointer(class, ty) = self.g.types[l.ty as usize] else { refuse!("variable type") };
        let init = match a.get(1) {
            Some(&id) => Some(self.vals(id)?),
            None => None,
        };
        if let Some(&(base, n)) = self.locals.get(&l.id) {
            for k in 0..n {
                let v = match &init {
                    Some(vals) => vals[k as usize],
                    None => self.g.undef(self.slot_bits[(base + k) as usize]),
                };
                self.set(base + k, v);
            }
            self.ids[l.id as usize] = Id::Slots { base, ty };
        } else if !self.g.var_ids.contains_key(&l.id) {
            let init = init.map(|v| v.to_vec());
            if init.is_none() && !matches!(self.g.types[ty as usize], Ty::Array(..)) {
                refuse!("local {:?}", self.g.types[ty as usize]);
            }
            self.var(Var { id: l.id, class, ty, builtin: None, init, start: a.get(1).copied().unwrap_or(0), local: true });
        } else if self.changed.contains(&l.id) {
            refuse!("array of an inlined function");
        }
        Ok(())
    }

    fn chain(&mut self, l: Line) -> Fallible<()> {
        let a = l.a;
        let nonuniform = self.nonuniform[l.id as usize];
        let id = match self.ids[a[0] as usize].clone() {
            Id::Slots { mut base, mut ty } => {
                for &i in &a[1..] {
                    let i = self.literal(i)?;
                    match self.g.types[ty as usize].clone() {
                        Ty::Vector(t, _) | Ty::Array(t, _) => {
                            base += i * self.size(t)? as u32;
                            ty = t;
                        }
                        Ty::Struct(list) => {
                            for &t in &list[..i as usize] {
                                base += self.size(t)? as u32;
                            }
                            ty = list[i as usize];
                        }
                        other => refuse!("chain into {other:?}"),
                    }
                }
                Id::Slots { base, ty }
            }
            Id::Physical { address, mut ty, sealed } => {
                let mut offset = 0u64;
                for &i in &a[1..] {
                    let i = self.literal(i)?;
                    match self.g.types[ty as usize].clone() {
                        Ty::Struct(list) => {
                            offset += u64::from(self.offsets.get(&(ty, i)).copied().unwrap_or(0));
                            ty = list[i as usize];
                        }
                        Ty::Vector(t, _) => {
                            offset += u64::from(i) * u64::from(self.scalar(t)? / 8);
                            ty = t;
                        }
                        other => refuse!("physical chain into {other:?}"),
                    }
                }
                let address = if offset == 0 {
                    address
                } else {
                    let k = self.g.konst(64, offset);
                    self.emit(Op::Add, 64, &[address, k])
                };
                Id::Physical { address, ty, sealed }
            }
            Id::Var(place) => {
                let (mut path, mut args, mut ty) = (place.path.clone(), place.args.clone(), place.ty);
                let class = self.g.var(place.var).class;
                for &i in &a[1..] {
                    match self.g.types[ty as usize].clone() {
                        Ty::Struct(list) => {
                            let i = self.literal(i)?;
                            path.push(Step::Member(i));
                            ty = list[i as usize];
                        }
                        Ty::Vector(t, _) | Ty::Array(t, _) | Ty::RuntimeArray(t) => {
                            let v = self.one(i)?;
                            let v = self.resize(v, 32, false);
                            path.push(Step::Index);
                            args.push(v);
                            ty = t;
                        }
                        other => refuse!("chain into {other:?}"),
                    }
                }
                if class == SC_UNIFORM_CONSTANT {
                    if args.len() != 1 {
                        refuse!("descriptor chain");
                    }
                    Id::Image(Handle { var: place.var, index: args[0], nonuniform })
                } else {
                    Id::Var(Rc::new(Place { var: place.var, path, args, ty }))
                }
            }
            _ => refuse!("chain of no pointer"),
        };
        self.ids[l.id as usize] = id;
        Ok(())
    }

    fn place(&self, p: &Place, access: u32, scope: u32, op: u32, semantics: u32) -> Info {
        let mut ty = p.ty;
        while let Ty::Vector(t, _) = self.g.types[ty as usize] {
            ty = t;
        }
        let float = matches!(self.g.types[ty as usize], Ty::Float(_));
        Info::Var { var: p.var, path: p.path.clone(), access, scope, op, semantics, float }
    }

    fn load(&mut self, l: Line) -> Fallible<Option<Rc<[Val]>>> {
        let a = l.a;
        Ok(Some(match self.ids[a[0] as usize].clone() {
            Id::Slots { base, ty } => {
                let n = self.size(ty)? as u32;
                (base..base + n).map(|s| self.slot(s)).collect()
            }
            Id::Physical { address, sealed, .. } => {
                let (access, align, scope) = self.access(&a[1..])?;
                let (bits, n) = self.vector(l.ty)?;
                let access = access | if sealed { SEALED } else { 0 };
                self.full(Op::Load, bits, n, &[address], Info::Global { align, access, scope })
            }
            Id::Image(from) => {
                let nonuniform = from.nonuniform || self.nonuniform[l.id as usize];
                self.ids[l.id as usize] = Id::Image(Handle { nonuniform, ..from });
                return Ok(None);
            }
            Id::Var(p) => {
                if self.g.var(p.var).class == SC_UNIFORM_CONSTANT {
                    refuse!("single descriptor");
                }
                let (access, _, scope) = self.access(&a[1..])?;
                let (bits, n) = self.vector(l.ty)?;
                let info = self.place(&p, access, scope, 0, 0);
                self.full(Op::VarLoad, bits, n, &p.args, info)
            }
            _ => refuse!("load of no pointer"),
        }))
    }

    fn store(&mut self, a: &[u32]) -> Fallible<()> {
        let vals = self.vals(a[1])?;
        match self.ids[a[0] as usize].clone() {
            Id::Slots { base, .. } => self.put(base, &vals),
            Id::Physical { address, .. } => {
                let (access, align, scope) = self.access(&a[2..])?;
                let mut args = vec![address];
                args.extend_from_slice(&vals);
                self.full(Op::Store, 0, 0, &args, Info::Global { align, access, scope });
            }
            Id::Var(p) => {
                let (access, _, scope) = self.access(&a[2..])?;
                if !matches!(self.g.types[p.ty as usize], Ty::Vector(..) | Ty::Int(..) | Ty::Float(_) | Ty::Bool) {
                    refuse!("store of {:?}", self.g.types[p.ty as usize]);
                }
                let mut args = p.args.clone();
                args.extend_from_slice(&vals);
                let info = self.place(&p, access, scope, 0, 0);
                self.full(Op::VarStore, 0, 0, &args, info);
            }
            _ => refuse!("store to no pointer"),
        }
        Ok(())
    }

    fn operands(&self, a: &[u32], tex: &mut TexInfo, args: &mut Vec<Val>) -> Fallible<()> {
        let Some(&mask) = a.first() else { return Ok(()) };
        if mask & !0xfff != 0 || mask & 0x20 != 0 {
            refuse!("image operands {mask:#x}");
        }
        tex.operands = mask;
        let mut at = 1;
        for bit in 0..12 {
            let bit = 1 << bit;
            if mask & bit == 0 || matches!(bit, 0x400 | 0x800) {
                continue;
            }
            if matches!(bit, 0x100 | 0x200) {
                tex.scope = self.literal(a[at])?;
                at += 1;
                continue;
            }
            let count = if bit == IMG_OP_GRAD { 2 } else { 1 };
            let vals = self.join(&a[at..at + count])?;
            at += count;
            match bit {
                IMG_OP_GRAD => tex.grads = vals.len() as u8 / 2,
                IMG_OP_CONST_OFFSET | IMG_OP_OFFSET => tex.offsets = vals.len() as u8,
                _ => {}
            }
            args.extend_from_slice(&vals);
        }
        Ok(())
    }

    fn sampled(&self, ty: u32) -> (bool, bool) {
        let mut ty = ty;
        while let Ty::Vector(t, _) = self.g.types[ty as usize] {
            ty = t;
        }
        (matches!(self.g.types[ty as usize], Ty::Float(_)), matches!(self.g.types[ty as usize], Ty::Int(_, true)))
    }

    fn image_write(&mut self, a: &[u32]) -> Fallible<()> {
        let Id::Image(Handle { var, index, nonuniform }) = self.ids[a[0] as usize] else { refuse!("image write") };
        let coords = self.vals(a[1])?;
        let data = self.vals(a[2])?;
        let mut tex = TexInfo { op: OP_IMAGE_WRITE, image: var, image_nonuniform: nonuniform, coords: coords.len() as u8, data: data.len() as u8, ..TexInfo::default() };
        let mut args = vec![index];
        args.extend_from_slice(&coords);
        args.extend_from_slice(&data);
        self.operands(&a[3..], &mut tex, &mut args)?;
        self.full(Op::ImageStore, 0, 0, &args, Info::Tex(tex));
        Ok(())
    }

    fn image(&mut self, l: Line) -> Fallible<Rc<[Val]>> {
        let Line { op, a, .. } = l;
        let (bits, n) = self.vector(l.ty)?;
        let (float, signed) = self.sampled(l.ty);
        let mut tex = TexInfo { op, float, signed, ..TexInfo::default() };
        let mut args = Vec::new();
        match self.ids[a[0] as usize].clone() {
            Id::Image(image) => {
                (tex.image, tex.image_nonuniform) = (image.var, image.nonuniform);
                args.push(image.index);
            }
            Id::Sampled { image, sampler } => {
                (tex.image, tex.image_nonuniform) = (image.var, image.nonuniform);
                (tex.sampler, tex.sampler_nonuniform) = (sampler.var, sampler.nonuniform);
                args.extend([image.index, sampler.index]);
            }
            _ => refuse!("image operand"),
        }
        let rest = match op {
            OP_IMAGE_QUERY_SIZE | OP_IMAGE_QUERY_LEVELS | OP_IMAGE_QUERY_SAMPLES => {
                return Ok(self.full(Op::ImageQuery, bits, n, &args, Info::Tex(tex)));
            }
            OP_IMAGE_QUERY_SIZE_LOD | OP_IMAGE_QUERY_LOD => {
                let more = self.vals(a[1])?;
                tex.coords = more.len() as u8;
                args.extend_from_slice(&more);
                return Ok(self.full(Op::ImageQuery, bits, n, &args, Info::Tex(tex)));
            }
            OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD | OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD | OP_IMAGE_GATHER | OP_IMAGE_DREF_GATHER => 3,
            _ => 2,
        };
        let coords = self.vals(a[1])?;
        tex.coords = coords.len() as u8;
        args.extend_from_slice(&coords);
        if op == OP_IMAGE_GATHER {
            tex.component = self.literal(a[2])? as u8;
        } else if rest == 3 {
            tex.dref = true;
            args.push(self.one(a[2])?);
        }
        self.operands(a.get(rest..).unwrap_or(&[]), &mut tex, &mut args)?;
        Ok(self.full(if op == OP_IMAGE_READ { Op::ImageLoad } else { Op::Tex }, bits, n, &args, Info::Tex(tex)))
    }

    fn atomic(&mut self, l: Line) -> Fallible<Rc<[Val]>> {
        let Line { op, a, .. } = l;
        let bits = self.scalar(l.ty)?;
        let scope = self.literal(a[1])?;
        let semantics = self.literal(a[2])?;
        let (unequal, data) = if op == OP_ATOMIC_COMPARE_EXCHANGE { (self.literal(a[3])?, [self.one(a[4])?, self.one(a[5])?].to_vec()) } else { (0, vec![self.one(a[3])?]) };
        let signed = matches!(self.g.types[l.ty as usize], Ty::Int(_, true));
        Ok(match self.ids[a[0] as usize].clone() {
            Id::Physical { address, .. } => {
                let args: Vec<Val> = std::iter::once(address).chain(data).collect();
                self.full(Op::Atomic, bits, 1, &args, Info::Atomic { op, scope, semantics, unequal })
            }
            Id::Var(p) => {
                let args: Vec<Val> = p.args.iter().copied().chain(data).collect();
                let info = self.place(&p, unequal, scope, op, semantics);
                self.full(Op::VarAtomic, bits, 1, &args, info)
            }
            Id::Texel { image: Handle { var: image, index, nonuniform: image_nonuniform }, coords } => {
                let args: Vec<Val> = std::iter::once(index).chain(coords.iter().copied()).chain(data).collect();
                let tex = TexInfo { op, image, image_nonuniform, coords: coords.len() as u8, scope, operands: semantics, signed, ..TexInfo::default() };
                self.full(Op::ImageAtomic, bits, 1, &args, Info::Tex(tex))
            }
            _ => refuse!("atomic on no pointer"),
        })
    }

    fn map(&mut self, op: Op, bits: u8, n: usize, args: &[u32], flags: u8) -> Fallible<Rc<[Val]>> {
        let mut lists = Vec::with_capacity(args.len());
        for &id in args {
            lists.push(self.vals(id)?);
        }
        Ok((0..n)
            .map(|k| {
                let args: Vec<Val> = lists.iter().map(|l| if l.len() == 1 { l[0] } else { l[k] }).collect();
                let ins = self.g.make(op, bits, 1, &args, 0, flags);
                self.g.append(self.at, ins);
                self.g.inst(ins).out
            })
            .collect())
    }

    fn not(&mut self, vals: &[Val]) -> Rc<[Val]> {
        vals.iter().map(|&v| self.emit(Op::Not, self.g.bits(v), &[v])).collect()
    }

    fn value(&mut self, l: Line) -> Fallible<Rc<[Val]>> {
        let Line { op, a, .. } = l;
        let exact = if self.exact[l.id as usize] { EXACT } else { 0 };
        if (OP_IMAGE_SAMPLE_IMPLICIT_LOD..=OP_IMAGE_QUERY_SAMPLES).contains(&op) && op != OP_IMAGE_WRITE {
            return self.image(l);
        }
        if (OP_ATOMIC_EXCHANGE..=OP_ATOMIC_XOR).contains(&op) {
            return self.atomic(l);
        }
        match op {
            OP_GLSL..=OP_GLSL_LAST => return self.glsl(l, exact),
            OP_NVK..=OP_NVK_LAST => return self.native(l),
            OP_SIN_TURNS => return self.map(Op::SinTurns, 32, 1, a, exact),
            OP_COS_TURNS => return self.map(Op::CosTurns, 32, 1, a, exact),
            OP_F_ADD_RTZ => return self.map(Op::FAddRtz, 32, 1, a, exact),
            OP_F_MUL_RTZ => return self.map(Op::FMulRtz, 32, 1, a, exact),
            OP_COMPOSITE_CONSTRUCT => return self.join(a),
            OP_COMPOSITE_EXTRACT => {
                let vals = self.vals(a[0])?;
                let mut ty = self.type_of(a[0])?;
                let mut at = 0;
                for &i in &a[1..] {
                    match self.g.types[ty as usize].clone() {
                        Ty::Struct(list) => {
                            for &t in &list[..i as usize] {
                                at += self.size(t)?;
                            }
                            ty = list[i as usize];
                        }
                        Ty::Vector(t, _) | Ty::Array(t, _) | Ty::Matrix(t, _) => {
                            at += i as usize * self.size(t)?;
                            ty = t;
                        }
                        other => refuse!("extract from {other:?}"),
                    }
                }
                let n = self.size(ty)?;
                return Ok(vals[at..at + n].into());
            }
            OP_COMPOSITE_INSERT => {
                if a.len() != 3 {
                    refuse!("nested insert");
                }
                let mut vals = self.vals(a[1])?.to_vec();
                vals[a[2] as usize] = self.one(a[0])?;
                return Ok(vals.into());
            }
            OP_VECTOR_SHUFFLE => {
                let all = self.join(&a[..2])?;
                return Ok(a[2..].iter().map(|&i| all.get(i as usize).copied().unwrap_or_else(|| self.g.undef(self.g.bits(all[0])))).collect());
            }
            OP_VECTOR_EXTRACT_DYNAMIC => {
                let vals = self.vals(a[0])?;
                let index = self.one(a[1])?;
                let bits = self.g.bits(vals[0]);
                let mut out = vals[0];
                for (k, &v) in vals.iter().enumerate().skip(1) {
                    let hit = self.at_index(index, k);
                    out = self.emit(Op::Select, bits, &[hit, v, out]);
                }
                return Ok([out].into());
            }
            OP_VECTOR_INSERT_DYNAMIC => {
                let vals = self.vals(a[0])?;
                let item = self.one(a[1])?;
                let index = self.one(a[2])?;
                let mut out = Vec::new();
                for (k, &v) in vals.iter().enumerate() {
                    let hit = self.at_index(index, k);
                    out.push(self.emit(Op::Select, self.g.bits(v), &[hit, item, v]));
                }
                return Ok(out.into());
            }
            OP_BITCAST => {
                let vals = self.vals(a[0])?;
                let (bits, n) = self.vector(l.ty)?;
                return Ok(self.cast(&vals, bits, n.into()));
            }
            OP_U_CONVERT | OP_S_CONVERT => {
                let vals = self.vals(a[0])?;
                let (bits, _) = self.vector(l.ty)?;
                return Ok(vals.iter().map(|&v| self.resize(v, bits, op == OP_S_CONVERT)).collect());
            }
            OP_I_ADD_CARRY | OP_I_SUB_BORROW => {
                let (x, y) = (self.one(a[0])?, self.one(a[1])?);
                let bits = self.g.bits(x);
                let (value, flag) = if op == OP_I_ADD_CARRY {
                    let sum = self.emit(Op::Add, bits, &[x, y]);
                    (sum, self.emit(Op::LtU, 1, &[sum, x]))
                } else {
                    (self.emit(Op::Sub, bits, &[x, y]), self.emit(Op::LtU, 1, &[x, y]))
                };
                let (one, zero) = (self.g.konst(bits, 1), self.g.konst(bits, 0));
                let flag = self.emit(Op::Select, bits, &[flag, one, zero]);
                return Ok([value, flag].into());
            }
            OP_U_MUL_EXTENDED | OP_S_MUL_EXTENDED => {
                let args = [self.one(a[0])?, self.one(a[1])?];
                let bits = self.g.bits(args[0]);
                let low = self.emit(Op::Mul, bits, &args);
                let high = self.emit(if op == OP_U_MUL_EXTENDED { Op::MulHiU } else { Op::MulHiS }, bits, &args);
                return Ok([low, high].into());
            }
            OP_IS_NAN => return self.map(Op::FNe, 1, self.vals(a[0])?.len(), &[a[0], a[0]], 0),
            OP_IS_INF => {
                let vals = self.vals(a[0])?;
                return Ok(vals
                    .iter()
                    .map(|&v| {
                        let bits = self.g.bits(v);
                        let size = self.emit(Op::FAbs, bits, &[v]);
                        let inf = self.g.konst(bits, infinity(bits));
                        self.emit(Op::FEq, 1, &[size, inf])
                    })
                    .collect());
            }
            OP_READ_CLOCK_KHR => {
                let (bits, n) = self.vector(l.ty)?;
                let info = Info::Mode(self.literal(a[0])?);
                return Ok(self.full(Op::Clock, bits, n, &[], info));
            }
            OP_IS_HELPER_INVOCATION_EXT => return Ok(self.full(Op::IsHelper, 1, 1, &[], Info::None)),
            OP_GROUP_NON_UNIFORM_ELECT..=OP_GROUP_NON_UNIFORM_QUAD_SWAP => return self.group(l),
            _ => {}
        }
        let (bits, n) = self.vector(l.ty)?;
        let n = usize::from(n);
        let (x, y) = (a.first().copied().unwrap_or(0), a.get(1).copied().unwrap_or(0));
        let simple = match op {
            OP_I_ADD => Op::Add,
            OP_I_SUB => Op::Sub,
            OP_I_MUL => Op::Mul,
            OP_U_DIV => Op::DivU,
            OP_U_MOD => Op::ModU,
            OP_S_NEGATE => Op::Neg,
            OP_NOT | OP_LOGICAL_NOT => Op::Not,
            OP_BITWISE_AND | OP_LOGICAL_AND => Op::And,
            OP_BITWISE_OR | OP_LOGICAL_OR => Op::Or,
            OP_BITWISE_XOR | OP_LOGICAL_NOT_EQUAL => Op::Xor,
            OP_SELECT => Op::Select,
            OP_I_EQUAL => Op::Eq,
            OP_I_NOT_EQUAL => Op::Ne,
            OP_U_LESS_THAN => Op::LtU,
            OP_S_LESS_THAN => Op::LtS,
            OP_U_GREATER_THAN_EQUAL => Op::GeU,
            OP_S_GREATER_THAN_EQUAL => Op::GeS,
            OP_F_ADD => Op::FAdd,
            OP_F_SUB => Op::FSub,
            OP_F_MUL => Op::FMul,
            OP_F_DIV => Op::FDiv,
            OP_F_NEGATE => Op::FNeg,
            OP_F_ORD_EQUAL => Op::FEq,
            OP_F_UNORD_NOT_EQUAL => Op::FNe,
            OP_F_ORD_LESS_THAN => Op::FLt,
            OP_F_ORD_GREATER_THAN_EQUAL => Op::FGe,
            OP_CONVERT_F_TO_U => Op::F2U,
            OP_CONVERT_F_TO_S => Op::F2S,
            OP_CONVERT_U_TO_F => Op::U2F,
            OP_CONVERT_S_TO_F => Op::S2F,
            OP_F_CONVERT => Op::F2F,
            OP_BIT_REVERSE => Op::Rev,
            OP_U_GREATER_THAN => return self.map(Op::LtU, 1, n, &[y, x], 0),
            OP_S_GREATER_THAN => return self.map(Op::LtS, 1, n, &[y, x], 0),
            OP_U_LESS_THAN_EQUAL => return self.map(Op::GeU, 1, n, &[y, x], 0),
            OP_S_LESS_THAN_EQUAL => return self.map(Op::GeS, 1, n, &[y, x], 0),
            OP_F_ORD_GREATER_THAN => return self.map(Op::FLt, 1, n, &[y, x], 0),
            OP_F_ORD_LESS_THAN_EQUAL => return self.map(Op::FGe, 1, n, &[y, x], 0),
            OP_LOGICAL_EQUAL => {
                let v = self.map(Op::Xor, 1, n, &[x, y], 0)?;
                return Ok(self.not(&v));
            }
            OP_F_UNORD_LESS_THAN | OP_F_UNORD_GREATER_THAN | OP_F_UNORD_LESS_THAN_EQUAL | OP_F_UNORD_GREATER_THAN_EQUAL => {
                let (opposite, args) = match op {
                    OP_F_UNORD_LESS_THAN => (Op::FGe, [x, y]),
                    OP_F_UNORD_GREATER_THAN => (Op::FGe, [y, x]),
                    OP_F_UNORD_LESS_THAN_EQUAL => (Op::FLt, [y, x]),
                    _ => (Op::FLt, [x, y]),
                };
                let v = self.map(opposite, 1, n, &args, 0)?;
                return Ok(self.not(&v));
            }
            OP_F_ORD_NOT_EQUAL | OP_F_UNORD_EQUAL => {
                let less = self.map(Op::FLt, 1, n, &[x, y], 0)?;
                let more = self.map(Op::FLt, 1, n, &[y, x], 0)?;
                let v: Vec<Val> = less.iter().zip(more.iter()).map(|(&l, &m)| self.emit(Op::Or, 1, &[l, m])).collect();
                return Ok(if op == OP_F_UNORD_EQUAL { self.not(&v) } else { v.into() });
            }
            OP_SHIFT_LEFT_LOGICAL | OP_SHIFT_RIGHT_LOGICAL | OP_SHIFT_RIGHT_ARITHMETIC | OP_BITFIELD_U_EXTRACT | OP_BITFIELD_S_EXTRACT | OP_BITFIELD_INSERT => {
                let op = match op {
                    OP_SHIFT_LEFT_LOGICAL => Op::Shl,
                    OP_SHIFT_RIGHT_LOGICAL => Op::Shr,
                    OP_SHIFT_RIGHT_ARITHMETIC => Op::Sar,
                    OP_BITFIELD_U_EXTRACT => Op::BfeU,
                    OP_BITFIELD_S_EXTRACT => Op::BfeS,
                    _ => Op::Bfi,
                };
                let plain = if op == Op::Bfi { 4 } else { 3 };
                let mut out = Vec::new();
                for k in 0..n {
                    let mut args = Vec::new();
                    for (i, &id) in a.iter().enumerate() {
                        let l = self.vals(id)?;
                        let v = if l.len() == 1 { l[0] } else { l[k] };
                        args.push(if i + 2 >= plain { self.resize(v, 32, false) } else { v });
                    }
                    out.push(self.emit(op, bits, &args));
                }
                return Ok(out.into());
            }
            OP_BIT_COUNT => {
                let vals = self.vals(x)?;
                return Ok(vals
                    .iter()
                    .map(|&v| {
                        let c = self.emit(Op::Count, 32, &[v]);
                        self.resize(c, bits, false)
                    })
                    .collect());
            }
            other => refuse!("op {other}"),
        };
        self.map(simple, bits, n, a, if simple.float_args() || simple.float_result() { exact } else { 0 })
    }

    fn at_index(&mut self, index: Val, k: usize) -> Val {
        let k = self.g.konst(self.g.bits(index), k as u64);
        self.emit(Op::Eq, 1, &[index, k])
    }

    fn type_of(&self, id: u32) -> Fallible<u32> {
        match self.typed[id as usize] {
            0 => refuse!("id {id} has no type"),
            ty => Ok(ty),
        }
    }

    fn group(&mut self, l: Line) -> Fallible<Rc<[Val]>> {
        let Line { op, a, .. } = l;
        if self.literal(a[0])? != SCOPE_SUBGROUP {
            refuse!("group scope");
        }
        let (bits, n) = self.vector(l.ty)?;
        let kind = match op {
            OP_GROUP_NON_UNIFORM_ELECT => Op::Elect,
            OP_GROUP_NON_UNIFORM_ANY => Op::Any,
            334 => Op::All,
            OP_GROUP_NON_UNIFORM_BROADCAST => Op::Broadcast,
            OP_GROUP_NON_UNIFORM_BROADCAST_FIRST => Op::BroadcastFirst,
            OP_GROUP_NON_UNIFORM_BALLOT => Op::Ballot,
            OP_GROUP_NON_UNIFORM_INVERSE_BALLOT => Op::InverseBallot,
            OP_GROUP_NON_UNIFORM_BALLOT_BIT_COUNT => Op::BallotCount,
            OP_GROUP_NON_UNIFORM_BALLOT_FIND_LSB => Op::BallotLsb,
            OP_GROUP_NON_UNIFORM_BALLOT_FIND_MSB => Op::BallotMsb,
            OP_GROUP_NON_UNIFORM_SHUFFLE => Op::Shuffle,
            OP_GROUP_NON_UNIFORM_SHUFFLE_XOR => Op::ShuffleXor,
            OP_GROUP_NON_UNIFORM_QUAD_BROADCAST => Op::QuadBroadcast,
            OP_GROUP_NON_UNIFORM_QUAD_SWAP => Op::QuadSwap,
            OP_GROUP_NON_UNIFORM_I_ADD..=OP_GROUP_NON_UNIFORM_BITWISE_XOR => Op::Reduce,
            other => refuse!("group op {other}"),
        };
        if matches!(kind, Op::BallotCount | Op::Reduce) {
            let cluster = match a.get(3) {
                Some(&id) => self.literal(id)?,
                None => 0,
            };
            let args = self.vals(a[2])?;
            let info = Info::Group { op, how: a[1], cluster };
            if kind == Op::Reduce {
                let mut out = Vec::new();
                for &v in args.iter() {
                    out.extend_from_slice(&self.full(kind, bits, 1, &[v], info.clone()));
                }
                return Ok(out.into());
            }
            return Ok(self.full(kind, bits, n, &args, info));
        }
        if matches!(kind, Op::Broadcast | Op::BroadcastFirst | Op::Shuffle | Op::ShuffleXor | Op::QuadBroadcast | Op::QuadSwap) {
            let vals = self.vals(a[1])?;
            let index = match a.get(2) {
                Some(&id) => Some(self.one(id)?),
                None => None,
            };
            let mut out = Vec::new();
            for &v in vals.iter() {
                let args: Vec<Val> = std::iter::once(v).chain(index).collect();
                out.extend_from_slice(&self.full(kind, bits, 1, &args, Info::None));
            }
            return Ok(out.into());
        }
        let args = if a.len() > 1 { self.vals(a[1])? } else { [].into() };
        Ok(self.full(kind, bits, n, &args, Info::None))
    }

    fn glsl(&mut self, l: Line, exact: u8) -> Fallible<Rc<[Val]>> {
        let (op, args) = (l.op - OP_GLSL, l.a);
        if op == GLSL_FREXP_STRUCT {
            let v = self.one(args[0])?;
            let bits = self.g.bits(v);
            let mantissa = self.emit(Op::Mantissa, bits, &[v]);
            let exponent = self.emit(Op::Exponent, 32, &[v]);
            return Ok([mantissa, exponent].into());
        }
        let (bits, n) = self.vector(l.ty)?;
        let n = usize::from(n);
        let kind = match op {
            GLSL_ROUND_EVEN => Op::Round,
            GLSL_TRUNC => Op::Trunc,
            GLSL_F_ABS => Op::FAbs,
            GLSL_S_ABS => Op::AbsS,
            GLSL_FLOOR => Op::Floor,
            GLSL_CEIL => Op::Ceil,
            GLSL_FRACT => Op::Fract,
            GLSL_SIN => Op::Sin,
            14 => Op::Cos,
            GLSL_EXP2 => Op::Exp2,
            GLSL_LOG2 => Op::Log2,
            GLSL_SQRT => Op::Sqrt,
            GLSL_INVERSE_SQRT => Op::Rsq,
            GLSL_F_MIN | GLSL_N_MIN => Op::FMin,
            GLSL_U_MIN => Op::MinU,
            GLSL_S_MIN => Op::MinS,
            GLSL_F_MAX | GLSL_N_MAX => Op::FMax,
            GLSL_U_MAX => Op::MaxU,
            GLSL_S_MAX => Op::MaxS,
            GLSL_FMA => Op::Fma,
            GLSL_FIND_I_LSB => Op::Lsb,
            GLSL_FIND_S_MSB => Op::MsbS,
            GLSL_FIND_U_MSB => Op::MsbU,
            GLSL_F_CLAMP | GLSL_N_CLAMP | 44 | GLSL_S_CLAMP => {
                let (low, high) = match op {
                    44 => (Op::MaxU, Op::MinU),
                    GLSL_S_CLAMP => (Op::MaxS, Op::MinS),
                    _ => (Op::FMax, Op::FMin),
                };
                let bottom = self.map(low, bits, n, &args[..2], exact)?;
                let top = self.vals(args[2])?;
                return Ok((0..n).map(|k| self.emit(high, bits, &[bottom[k], top[if top.len() == 1 { 0 } else { k }]])).collect());
            }
            GLSL_LDEXP => {
                let vals = self.vals(args[0])?;
                let exps = self.vals(args[1])?;
                return Ok((0..n)
                    .map(|k| {
                        let e = self.resize(exps[if exps.len() == 1 { 0 } else { k }], 32, true);
                        self.emit(Op::Ldexp, bits, &[vals[k], e])
                    })
                    .collect());
            }
            GLSL_PACK_HALF_2X16 | GLSL_PACK_SNORM_2X16 | GLSL_PACK_UNORM_2X16 => {
                let vals = self.vals(args[0])?;
                let op = match op {
                    GLSL_PACK_HALF_2X16 => Op::PackHalf,
                    GLSL_PACK_SNORM_2X16 => Op::PackSnorm,
                    _ => Op::PackUnorm,
                };
                return Ok([self.emit(op, 32, &vals)].into());
            }
            GLSL_UNPACK_HALF_2X16 | GLSL_UNPACK_SNORM_2X16 | GLSL_UNPACK_UNORM_2X16 => {
                let v = self.one(args[0])?;
                let op = match op {
                    GLSL_UNPACK_HALF_2X16 => Op::F2F,
                    GLSL_UNPACK_SNORM_2X16 => Op::UnpackSnorm,
                    _ => Op::UnpackUnorm,
                };
                return Ok([Op::Low, Op::High]
                    .into_iter()
                    .map(|half| {
                        let h = self.emit(half, 16, &[v]);
                        self.emit(op, 32, &[h])
                    })
                    .collect());
            }
            GLSL_INTERPOLATE_AT_CENTROID | GLSL_INTERPOLATE_AT_SAMPLE => {
                let Id::Var(p) = self.ids[args[0] as usize].clone() else { refuse!("interpolation") };
                let mut vals = p.args.clone();
                if op == GLSL_INTERPOLATE_AT_SAMPLE {
                    vals.push(self.one(args[1])?);
                }
                let info = self.place(&p, 0, 0, op, 0);
                return Ok(self.full(Op::Interpolate, bits, n as u8, &vals, info));
            }
            other => refuse!("glsl {other}"),
        };
        self.map(kind, bits, n, args, exact)
    }

    fn write(&mut self, op: u32, a: &[u32]) -> Fallible<()> {
        let (info, args) = if op == OP_NVK_SHARED_WRITE {
            let Id::Var(p) = self.ids[a[0] as usize].clone() else { refuse!("shared memory") };
            let mode = self.literal(a[3])? | self.literal(a[4])? << 8;
            (Info::Read { kind: Kind::Shared, mode, at: self.literal(a[2])?, var: p.var }, self.join(&[a[1], a[5]])?)
        } else {
            let kind = if op == OP_NVK_WRITE { Kind::Place } else { Kind::Coherent };
            (Info::Read { kind, mode: self.literal(a[5])?, at: self.literal(a[3])?, var: 0 }, self.join(&[a[0], a[1], a[2], a[4]])?)
        };
        self.full(Op::Write, 0, 0, &args, info);
        Ok(())
    }

    fn native(&mut self, l: Line) -> Fallible<Rc<[Val]>> {
        let Line { op, a, .. } = l;
        let (bits, n) = self.vector(l.ty)?;
        let last = |s: &Self| s.literal(*a.last().unwrap());
        let (kind, mode, count) = match op {
            OP_NVK_LOAD_SCALAR => (Kind::Scalar, last(self)?, a.len() - 1),
            OP_NVK_LOAD_INVARIANT => (Kind::Invariant, last(self)?, a.len() - 1),
            OP_NVK_LOAD_MUTABLE => (Kind::Mutable, last(self)?, a.len() - 1),
            OP_NVK_LOAD_BOUNDED => (Kind::BoundedScalar, 0, a.len()),
            OP_NVK_WARP_BLOCK => (Kind::WarpBlock, 0, a.len()),
            OP_NVK_READ_BLOCK => (Kind::ReadBlock, last(self)?, a.len() - 1),
            OP_NVK_INDEXED_ROW => (Kind::IndexedRow, last(self)?, a.len() - 1),
            OP_NVK_RAW_WORDS => (Kind::RawWords, last(self)?, a.len() - 1),
            OP_NVK_CONSTANT => {
                let vals = self.join(&a[..3])?;
                let info = Info::Read { kind: Kind::Constant, mode: 0, at: self.literal(a[3])?, var: 0 };
                return Ok(self.full(Op::Read, bits, n, &vals, info));
            }
            OP_NVK_READ | OP_NVK_READ_COHERENT => {
                let vals = self.join(&a[..3])?;
                let kind = if op == OP_NVK_READ { Kind::Place } else { Kind::Coherent };
                let info = Info::Read { kind, mode: self.literal(a[4])?, at: self.literal(a[3])?, var: 0 };
                return Ok(self.full(Op::Read, bits, n, &vals, info));
            }
            OP_NVK_SHARED_READ => {
                let Id::Var(p) = self.ids[a[0] as usize].clone() else { refuse!("shared memory") };
                let vals = self.join(&a[1..2])?;
                let mode = self.literal(a[3])? | self.literal(a[4])? << 8;
                let info = Info::Read { kind: Kind::Shared, mode, at: self.literal(a[2])?, var: p.var };
                return Ok(self.full(Op::Read, bits, n, &vals, info));
            }
            OP_NVK_HEAP_ATOMIC => {
                let coords = self.vals(a[1])?;
                let mut args = vec![self.one(a[0])?];
                args.extend_from_slice(&coords);
                args.extend_from_slice(&self.join(&a[4..])?);
                let tex = TexInfo {
                    op,
                    image: HEAP,
                    coords: coords.len() as u8,
                    operands: self.literal(a[2])?,
                    scope: self.literal(a[3])?,
                    ..TexInfo::default()
                };
                return Ok(self.full(Op::ImageAtomic, bits, n, &args, Info::Tex(tex)));
            }
            OP_NVK_ALIGN_BYTE => return self.map(Op::AlignByte, 32, 1, a, 0),
            OP_NVK_I_MAD => {
                let vals = self.join(a)?;
                let product = self.emit(Op::Mul, 32, &vals[..2]);
                return Ok([self.emit(Op::Add, 32, &[product, vals[2]])].into());
            }
            OP_NVK_IMAGE_SLOT => {
                let vals = self.join(&a[..2])?;
                let packed = self.literal(a[2])?;
                let (three, packed) = (self.g.konst(32, 3), self.g.konst(32, packed.into()));
                let (low, at) = (self.g.konst(32, 0x3fff_ffff), self.g.konst(32, 30));
                let known = self.emit(Op::LtU, 1, &[vals[1], three]);
                let class = self.emit(Op::Select, 32, &[known, vals[1], packed]);
                let slot = self.emit(Op::And, 32, &[vals[0], low]);
                let class = self.emit(Op::Shl, 32, &[class, at]);
                return Ok([self.emit(Op::Or, 32, &[slot, class])].into());
            }
            OP_NVK_HALF_RTZ => return self.map(Op::HalfRtz, 32, 1, a, 0),
            OP_NVK_TYPED_HALF => return self.map(Op::TypedHalf, 32, 1, a, 0),
            other => refuse!("native {other:#x}"),
        };
        let vals = self.join(&a[..count])?;
        Ok(self.full(Op::Read, bits, n, &vals, Info::Read { kind, mode, at: 0, var: 0 }))
    }
}

fn infinity(bits: u8) -> u64 {
    match bits {
        16 => 0x7c00,
        32 => 0x7f80_0000,
        _ => 0x7ff0_0000_0000_0000,
    }
}
