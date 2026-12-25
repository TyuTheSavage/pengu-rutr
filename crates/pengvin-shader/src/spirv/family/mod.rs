use super::{LiteralSamplerSlot, ShaderOptions, SpirvError, ops};
use std::collections::{BTreeMap, HashMap, HashSet};
mod admission;
mod emit;
mod mesh;
pub(super) use mesh::{MESH_SELECTOR, MeshTrace};
pub use mesh::{MeshFamily, MeshPush};
mod operands;
mod pack;
mod pixel;
mod resolve;
pub(super) use resolve::resolve_head;
pub use resolve::resolve_prefix;
mod derivatives;
pub use derivatives::PixelDerivatives;
use operands::operands;
use ops::*;
pub use pixel::PixelLayout;
type W = Vec<u32>;
const LOCAL: u32 = 0x80000000;
const REG: u32 = 0xc0000000;
fn rows(mut w: &[u32]) -> impl Iterator<Item = &[u32]> {
    std::iter::from_fn(move || {
        if w.is_empty() {
            return None;
        }
        let n = (w[0] >> 16) as usize;
        assert_ne!(n, 0);
        let (x, r) = w.split_at(n);
        w = r;
        Some(x)
    })
}
fn ids(i: &[u32], f: impl FnMut(usize)) -> Option<usize> {
    operands(i, f).unwrap_or_else(|| {
        panic!(
            "unknown SPIR-V {} {} {:?}",
            i[0] & 65535,
            i.len(),
            &i[1..i.len().min(10)]
        )
    })
}
fn op(i: &[u32]) -> u32 {
    i[0] & 65535
}
fn put(w: &mut W, tag: u32, a: &[u32]) {
    assert!(a.len() < 65535);
    w.push(((a.len() as u32 + 1) << 16) | tag);
    w.extend_from_slice(a)
}
fn map_ids(x: &[u32], mut f: impl FnMut(u32) -> u32) -> W {
    let mut a = x.to_vec();
    ids(x, |k| a[k] = f(x[k]));
    a
}
fn flatten(x: &[u32], mut f: impl FnMut(u32) -> u32) -> W {
    let mut out = W::with_capacity(x.len());
    for row in rows(x) {
        let at = out.len();
        out.extend_from_slice(row);
        ids(row, |k| out[at + k] = f(row[k]));
    }
    out
}
#[derive(Clone, Hash, PartialEq, Eq, Default)]
struct Shape {
    code: W,
    attrs: W,
    cond: u32,
    exit: u8,
}
#[derive(Default)]
pub(super) struct Trace {
    pub(super) derivatives: Option<PixelDerivatives>,
    pub(super) pixel: Option<PixelLayout>,
    pub(super) mesh: Option<MeshTrace>,
    pub(super) ordinal: u32,
    pub(super) offset: usize,
    pub(super) pc: u32,
    pub(super) scc: u32,
    pub(super) len: usize,
    pub(super) vars: HashMap<u32, (u8, u32)>,
    samplers: HashMap<u32, W>,
    pub(super) steps: Vec<Step>,
}
impl Trace {
    fn record_samplers(&mut self, shader: &super::CompiledShader) -> Result<(), SpirvError> {
        for literal in &shader.literal_samplers {
            let at = literal.word_offset;
            let first = at.checked_sub(3).ok_or_else(incompatible)?;
            let Some(&[header, _, id, 0]) = shader.words.get(first..=at) else {
                return Err(incompatible());
            };
            if header != (4 << 16 | OP_SPEC_CONSTANT) || id == 0 || id >= shader.words[3] {
                return Err(incompatible());
            }
            let mut key = literal.ssharp.to_vec();
            key.push(u32::from(literal.compare));
            if self.samplers.insert(id, key).is_some() {
                return Err(incompatible());
            }
        }
        Ok(())
    }
}

pub(super) struct Step {
    pub(super) block: u32,
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) label: u32,
    pub(super) targets: Option<(u32, u32)>,
}
#[derive(Default)]
struct Scratch {
    shape: Shape,
    positions: Vec<usize>,
    saved: Vec<(usize, u32)>,
    args: W,
}

struct Data<'a> {
    map: W,
    attrs: Vec<W>,
    decorations: W,
    trace: &'a Trace,
    regs: W,
}
impl<'a> Data<'a> {
    fn id(&self, id: u32) -> u32 {
        self.map[id as usize]
    }
    fn attr(&self, id: u32) -> &[u32] {
        &self.attrs[self.decorations[id as usize] as usize]
    }
    fn decorate(&mut self, row: &[u32]) {
        let index = &mut self.decorations[row[1] as usize];
        if *index == 0 {
            *index = self.attrs.len() as u32;
            self.attrs.push(W::new());
        }
        self.attrs[*index as usize].extend_from_slice(row);
    }
    fn normalize(
        &mut self,
        src: &[u32],
        begin: u32,
        strict: bool,
        cond: u32,
        scratch: &mut Scratch,
    ) -> Result<(), SpirvError> {
        let Scratch {
            shape,
            positions,
            saved,
            args,
        } = scratch;
        shape.code.clear();
        shape.attrs.clear();
        shape.exit = 0;
        shape.cond = 0;
        args.clear();
        positions.clear();
        if begin != 0 {
            let id = begin as usize;
            saved.push((id, self.map[id]));
            self.map[id] = LOCAL;
        }
        let mut at = 0;
        let mut local = LOCAL;
        for row in rows(src) {
            if let Some(p) = operands(row, |j| positions.push(at + j)).ok_or_else(incompatible)? {
                let id = row[p] as usize;
                local += 1;
                if row[p] == cond {
                    shape.cond = local;
                }
                saved.push((id, self.map[id]));
                self.map[id] = local;
                for d in rows(self.attr(row[p])) {
                    let t = shape.attrs.len();
                    shape.attrs.extend_from_slice(d);
                    shape.attrs[t + 1] = local;
                }
            }
            at += row.len();
        }
        shape.code.extend_from_slice(src);
        for &pos in positions.iter() {
            let id = src[pos] as usize;
            let mapped = &mut self.map[id];
            if strict && self.regs[id] != 0 && *mapped < REG {
                saved.push((id, *mapped));
                *mapped = REG + args.len() as u32;
                args.push(self.regs[id]);
            }
            if strict && *mapped == 0 {
                return Err(incompatible());
            }
            shape.code[pos] = *mapped;
        }
        for (id, prior) in saved.drain(..) {
            self.map[id] = prior;
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Default)]
enum Interface {
    #[default]
    Compute,
    Pixel(PixelLayout),
    Mesh,
}

impl Interface {
    fn pixel(self) -> Option<PixelLayout> {
        if let Self::Pixel(layout) = self {
            Some(layout)
        } else {
            None
        }
    }

    fn address(self) -> (u32, u32) {
        match self {
            Self::Compute => (36, 37),
            Self::Pixel(layout) => layout.address(),
            Self::Mesh => (mesh::MESH_ADDRESS, mesh::MESH_ADDRESS + 1),
        }
    }
}

#[derive(Default)]
struct Library {
    pixel_wave64: Option<bool>,
    derivatives: Option<PixelDerivatives>,
    uses_demote: bool,
    interface: Interface,
    uploads: BTreeMap<u32, u32>,
    textures: BTreeMap<u32, u32>,
    ring: Option<mesh::Ring>,
    high: u32,
    header: W,
    front: W,
    imports: W,
    mem: W,
    mode: W,
    entry: W,
    attributes: W,
    types: W,
    helpers: W,
    fun: W,
    vars: W,
    pre: W,
    prefix: W,
    globals: HashMap<(W, W, W), u32>,
    funcs: HashMap<Shape, u32>,
    symbol: HashMap<(W, W), u32>,
    decl: HashMap<(u32, u32, u32), u32>,
    slots: BTreeMap<(u8, u32, u32), u32>,
    slot_kinds: HashMap<u32, (u32, u32, W)>,
    initial: BTreeMap<u32, u32>,
    lits: W,
    prefix_shape: Option<Shape>,
    main: u32,
    lab: u32,
    pc: u32,
    scc: u32,
    ordinal: u32,
    regs: u32,
    ut: u32,
    ptr: u32,
    ul: u32,
    boolean: u32,
    v4: u32,
    push: u32,
    bounds: Vec<pack::Boundaries>,
    programs: Vec<W>,
    micro: Vec<(Shape, usize, u32)>,
    classes: HashMap<Shape, u32>,
    samplers: Vec<W>,
    constants: BTreeMap<u32, u32>,
    body: W,
}
impl Library {
    fn alloc(&mut self) -> u32 {
        self.high += 1;
        self.high
    }
    fn bind(&mut self, attrs: &[u32], id: u32) {
        for d in rows(attrs) {
            let at = self.attributes.len();
            self.attributes.extend_from_slice(d);
            self.attributes[at + 1] = id;
        }
    }
    fn shape(&mut self, s: &Shape, entry: u32, bindings: &[u32]) -> (W, W) {
        let mut locals = vec![entry];
        for i in rows(&s.code) {
            if let Some(p) = ids(i, |_| {}) {
                assert_eq!(i[p], LOCAL + locals.len() as u32);
                locals.push(self.alloc());
            }
        }
        let f = |a: u32| match a {
            REG.. => bindings[(a - REG) as usize],
            LOCAL.. => locals[(a - LOCAL) as usize],
            _ => a,
        };
        self.attributes.extend(flatten(&s.attrs, f));
        (flatten(&s.code, f), locals)
    }
    fn append(
        &mut self,
        words: &[u32],
        t: &Trace,
        pending: &mut admission::Pending,
    ) -> Result<(), SpirvError> {
        if matches!(self.interface, Interface::Mesh) != t.mesh.is_some() {
            return Err(incompatible());
        }
        let mut scratch = Scratch::default();
        let bx = words
            .len()
            .checked_sub(t.len)
            .and_then(|x| x.checked_sub(1))
            .ok_or_else(incompatible)?;
        let bound = words[3] as usize;
        let first = self.programs.is_empty();
        let mut next = 5;
        for step in &t.steps {
            if step.start > step.end || step.end > t.len || bx + step.start < next {
                return Err(incompatible());
            }
            for row in rows(&words[next..bx + step.start]) {
                if !matches!(
                    op(row),
                    OP_NAME
                        | OP_CAPABILITY
                        | OP_EXTENSION
                        | OP_MEMORY_MODEL
                        | OP_EXT_INST_IMPORT
                        | OP_DECORATE
                        | OP_MEMBER_DECORATE
                ) {
                    operands(row, |_| {}).ok_or_else(incompatible)?;
                }
            }
            next = bx + step.end;
        }
        for row in rows(&words[next..]) {
            operands(row, |_| {}).ok_or_else(incompatible)?;
        }
        let mut m = Data {
            map: vec![0; bound],
            attrs: vec![W::new()],
            decorations: vec![0; bound],
            trace: t,
            regs: vec![0; bound],
        };
        let mut at = 5;
        let mut what = W::new();
        let mut imports = W::new();
        let mut mem = W::new();
        let mut stages = W::new();
        let mut modes = W::new();
        let mut entry = 0;
        for i in rows(&words[5..]) {
            match op(i) {
                OP_CAPABILITY | OP_EXTENSION => what.extend_from_slice(i),
                OP_EXT_INST_IMPORT => {
                    imports.extend_from_slice(i);
                    m.map[i[1] as usize] = i[1];
                    self.high = self.high.max(i[1]);
                }
                OP_MEMORY_MODEL => mem.extend_from_slice(i),
                OP_ENTRY_POINT => {
                    entry = i[2];
                    stages.extend_from_slice(i);
                }
                OP_EXECUTION_MODE => modes.extend_from_slice(i),
                OP_DECORATE | OP_MEMBER_DECORATE => m.decorate(i),
                OP_NAME => {}
                _ => break,
            }
            at += i.len();
        }
        if first {
            self.header = words[..5].to_vec();
            self.front = what.clone();
            self.imports = imports.clone();
            self.mem = mem.clone();
            self.main = self.alloc();
            self.lab = self.alloc();
        }
        if (matches!(self.interface, Interface::Compute) && self.front != what)
            || self.imports != imports
            || self.mem != mem
        {
            return Err(incompatible());
        }
        m.map[entry as usize] = self.main;
        let mut seen = HashSet::new();
        while op(&words[at..]) != OP_FUNCTION {
            let x = &words[at..at + (words[at] >> 16) as usize];
            at += x.len();
            let r = ids(x, |_| {}).unwrap();
            let id = x[r];
            let mut key = x.to_vec();
            ids(x, |k| key[k] = if k == r { 0 } else { m.id(x[k]) });
            let mut attributes = m.attr(id).to_vec();
            let mut pos = 0;
            while pos < attributes.len() {
                attributes[pos + 1] = 0;
                pos += (attributes[pos] >> 16) as usize;
            }
            let mut sam = W::new();
            if op(x) == OP_SPEC_CONSTANT {
                if attributes.len() != 4 || attributes[2] != DEC_SPEC_ID || key[1] != self.ut {
                    return Err(incompatible());
                }
                sam = t.samplers.get(&id).ok_or_else(incompatible)?.clone();
                attributes[3] = 0;
            }
            let k = (key.clone(), attributes.clone(), sam.clone());
            let cur = if let Some(&key) = self.globals.get(&k) {
                key
            } else {
                let value = self.alloc();
                key[r] = value;
                self.types.extend_from_slice(&key);
                self.globals.insert(k, value);
                if !sam.is_empty() {
                    attributes[3] = self.samplers.len() as u32;
                    self.samplers.push(sam);
                }
                self.bind(&attributes, value);
                match op(x) {
                    OP_TYPE_INT if x[2..] == [32, 0] => self.ut = value,
                    OP_TYPE_INT if x[2..] == [64, 0] => self.ul = value,
                    OP_TYPE_VECTOR if key[2] == self.ut && key[3] == 4 => self.v4 = value,
                    OP_TYPE_BOOL => self.boolean = value,
                    OP_CONSTANT if key[1] == self.ut => {
                        self.constants.insert(x[3], value);
                    }
                    OP_TYPE_POINTER => {
                        self.decl.insert((OP_TYPE_POINTER, key[2], key[3]), value);
                        if key[2] == SC_FUNCTION && key[3] == self.ut {
                            self.ptr = value;
                        }
                    }
                    OP_VARIABLE if key[3] == SC_PUSH_CONSTANT => self.push = value,
                    _ => {}
                }
                value
            };
            m.map[id as usize] = cur;
            if op(x) == OP_VARIABLE {
                if !seen.insert(cur) {
                    return Err(incompatible());
                }
                if !matches!(self.interface, Interface::Compute) && x[3] == SC_UNIFORM_CONSTANT {
                    let mut set = None;
                    let mut slot = None;
                    for attr in rows(m.attr(id)) {
                        let dst = match attr[2] {
                            DEC_DESCRIPTOR_SET => &mut set,
                            DEC_BINDING => &mut slot,
                            _ => continue,
                        };
                        if attr.len() != 4 || dst.replace(attr[3]).is_some() {
                            return Err(incompatible());
                        }
                    }
                    let Some(binding @ 1..=63) = slot else {
                        return Err(incompatible());
                    };
                    if set != Some(0) {
                        return Err(incompatible());
                    }
                    if binding > 1 || matches!(self.interface, Interface::Mesh) {
                        pending.textures.bind(&mut self.textures, binding, cur)?;
                    }
                }
            }
        }
        let mut ep = flatten(&stages, |id| m.id(id));
        let modes = flatten(&modes, |id| m.id(id));
        let end = 3
            + ep[3..]
                .iter()
                .position(|x| x.to_le_bytes().contains(&0))
                .unwrap()
            + 1;
        ep[end..].sort_unstable();
        if first {
            self.entry = ep.clone();
            self.mode = modes.clone();
        }
        if modes != self.mode {
            return Err(incompatible());
        }
        if !matches!(self.interface, Interface::Compute) {
            let model = if t.mesh.is_some() {
                EXEC_MODEL_MESH_EXT
            } else {
                EXEC_MODEL_FRAGMENT
            };
            if end != 5 || ep[1] != model || ep[1..end] != self.entry[1..end] {
                return Err(incompatible());
            }
            let optional: HashSet<_> = self.textures.values().copied().collect();
            let static_io = |a: &[u32]| {
                a[end..]
                    .iter()
                    .copied()
                    .filter(|id| !optional.contains(id))
                    .collect::<Vec<_>>()
            };
            let incoming = static_io(&ep);
            let existing = static_io(&self.entry);
            if incoming != existing && (t.mesh.is_none() || !self.mesh_subset(&incoming, &existing))
            {
                return Err(incompatible());
            }
        } else if ep != self.entry {
            return Err(incompatible());
        }
        while words[at + 2] != entry {
            let start = at;
            let fid = words[at + 2];
            loop {
                let code = op(&words[at..]);
                at += (words[at] >> 16) as usize;
                if code == OP_FUNCTION_END {
                    break;
                }
            }
            m.normalize(&words[start..at], 0, false, 0, &mut scratch)?;
            let s = std::mem::take(&mut scratch.shape);
            let f = if let Some(&id) = self.funcs.get(&s) {
                id
            } else {
                let (ops, ls) = self.shape(&s, 0, &[]);
                self.helpers.extend(ops);
                self.funcs.insert(s, ls[1]);
                ls[1]
            };
            m.map[fid as usize] = f;
        }
        let f = &words[at..at + 5];
        assert_eq!(op(f), OP_FUNCTION);
        let f = map_ids(f, |id| m.id(id));
        at += 5;
        assert_eq!(op(&words[at..]), OP_LABEL);
        m.map[words[at + 1] as usize] = self.lab;
        at += 2;
        if first {
            self.fun = f.clone();
            put(&mut self.fun, OP_LABEL, &[self.lab]);
        }
        if self.fun[..5] != f {
            return Err(incompatible());
        }
        let mut pre = at;
        while op(&words[pre..]) == OP_VARIABLE {
            pre += (words[pre] >> 16) as usize;
        }
        let prefix = pixel::Prefix::new(self, &m, &words[pre..bx], &words[bx..bx + t.offset])?;
        let base = &prefix.body[..];
        let mut prefix_slots = BTreeMap::new();
        let (head, tail) = if let Some(ring) = &t.mesh {
            (
                &words[bx + t.offset..bx + ring.head],
                &words[bx + ring.tail..bx + t.len],
            )
        } else {
            (&[][..], &[][..])
        };
        for row in rows(base).chain(rows(head)).chain(rows(tail)) {
            ids(row, |j| {
                let n = prefix_slots.len() as u32;
                prefix_slots.entry(row[j]).or_insert(n);
            });
        }
        let mut overwrites = HashSet::new();
        let mut accessed = HashSet::new();
        for row in rows(base) {
            if matches!(op(row), OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_SWITCH) {
                break;
            }
            ids(row, |j| {
                if accessed.insert(row[j]) && op(row) == OP_STORE && j == 1 {
                    overwrites.insert(row[j]);
                }
            });
        }
        let mut other = BTreeMap::new();
        while op(&words[at..]) == OP_VARIABLE {
            let x = &words[at..at + (words[at] >> 16) as usize];
            at += x.len();
            let old = x[2];
            let typ = m.id(x[1]);
            let init = if x.len() == 5 && !overwrites.contains(&old) {
                m.id(x[4])
            } else {
                0
            };
            let k = if let Some(&(n, _)) = prefix.saved.get(&old) {
                if typ != self.ptr {
                    return Err(incompatible());
                }
                (5, n)
            } else if old == t.pc {
                (1, 0)
            } else if old == t.scc {
                (2, 0)
            } else if let Some(&k) = t.vars.get(&old) {
                k
            } else {
                let n = other.entry(typ).or_insert(0);
                *n += 1;
                (3, typ * 10000 + *n)
            };
            let k = if prefix.inputs.contains_key(&old) {
                (254, k.1, init)
            } else if let Some(&index) = prefix_slots.get(&old) {
                (if k.0 >= 32 { 255 } else { 4 }, index, init)
            } else {
                (k.0, k.1, init)
            };
            let var = if let Some(&old) = self.slots.get(&k) {
                old
            } else {
                let v = self.alloc();
                self.slots.insert(k, v);
                let mut a = vec![typ, v, SC_FUNCTION];
                if init != 0 {
                    a.push(init);
                }
                put(&mut self.vars, OP_VARIABLE, &a);
                self.bind(m.attr(old), v);
                if k.0 >= 32 {
                    if typ != self.ptr {
                        return Err(incompatible());
                    }
                    self.regs += 1;
                    self.initial.insert(v, self.regs);
                }
                v
            };
            let mut dec = m.attr(old).to_vec();
            let mut i = 0;
            while i < dec.len() {
                dec[i + 1] = var;
                i += (dec[i] >> 16) as usize;
            }
            let definition = (typ, init, dec);
            if let Some(prior) = self.slot_kinds.get(&var) {
                if prior != &definition {
                    return Err(incompatible());
                }
            } else {
                self.slot_kinds.insert(var, definition);
            }
            if k.0 >= 32 {
                m.regs[old as usize] = self.initial[&var];
            }
            m.map[old as usize] = var;
        }
        self.pc = m.id(t.pc);
        self.scc = m.id(t.scc);
        for i in rows(&words[at..bx]) {
            let p = ids(i, |_| {}).ok_or_else(incompatible)?;
            let mut a = i.to_vec();
            ids(i, |k| a[k] = if k == p { 0 } else { m.id(i[k]) });
            let mut dec = m.attr(i[p]).to_vec();
            let mut at = 0;
            while at < dec.len() {
                dec[at + 1] = 0;
                at += (dec[at] >> 16) as usize;
            }
            let key = (a.clone(), dec.clone());
            let id = if let Some(&v) = self.symbol.get(&key) {
                v
            } else {
                let v = self.alloc();
                self.symbol.insert(key, v);
                self.bind(&dec, v);
                a[p] = v;
                self.pre.extend(a);
                v
            };
            m.map[i[p] as usize] = id;
        }
        m.normalize(base, 0, false, 0, &mut scratch)?;
        let p = std::mem::take(&mut scratch.shape);
        let mut local_idx = 0;
        if first {
            let (a, ls) = self.shape(&p, 0, &[]);
            self.prefix = a;
            self.lits = ls;
            self.prefix_shape = Some(p.clone());
        }
        let prev = self.prefix_shape.as_ref().unwrap();
        if prev.attrs != p.attrs || prev.code.len() != p.code.len() {
            return Err(incompatible());
        }
        for i in rows(base) {
            if let Some(k) = ids(i, |_| {}) {
                local_idx += 1;
                m.map[i[k] as usize] = *self.lits.get(local_idx).ok_or_else(incompatible)?;
            }
        }
        if local_idx + 1 != self.lits.len() {
            return Err(incompatible());
        }
        if self.prefix != flatten(base, |id| m.id(id)) {
            return Err(incompatible());
        }
        prefix.apply(&m, &mut self.uploads, &mut pending.uploads)?;
        let ordinal = m.id(t.ordinal);
        if first {
            self.ordinal = ordinal;
        }
        if ordinal != self.ordinal || self.regs >= 1024 {
            return Err(incompatible());
        }
        if t.mesh.is_some() {
            self.mesh_ring(&mut m, &words[bx..], &mut scratch)?;
        }
        self.encode(&mut m, &words[bx..], scratch)?;
        if !first && what != self.front {
            for typ in [OP_CAPABILITY, OP_EXTENSION] {
                for item in rows(&what).filter(|i| op(i) == typ) {
                    if !rows(&self.front).any(|old| old == item) {
                        let at = if typ == OP_CAPABILITY {
                            rows(&self.front)
                                .take_while(|x| op(x) == OP_CAPABILITY)
                                .map(<[u32]>::len)
                                .sum()
                        } else {
                            self.front.len()
                        };
                        self.front.splice(at..at, item.iter().copied());
                    }
                }
            }
        }
        if !matches!(self.interface, Interface::Compute) {
            self.entry.extend_from_slice(&ep[end..]);
            self.entry[end..].sort_unstable();
            let mut last = None;
            let mut index = end;
            for n in end..self.entry.len() {
                let x = self.entry[n];
                if last != Some(x) {
                    self.entry[index] = x;
                    index += 1;
                }
                last = Some(x);
            }
            self.entry.truncate(index);
            self.entry[0] = (index as u32) << 16 | OP_ENTRY_POINT;
        }
        Ok(())
    }
    fn encode(&mut self, m: &mut Data, w: &[u32], mut scratch: Scratch) -> Result<(), SpirvError> {
        let mut stream = W::with_capacity(m.trace.steps.len() * 4);
        let mut entries = BTreeMap::new();
        let mut patches = Vec::new();
        for step in &m.trace.steps {
            let raw = &w[step.start..step.end];
            let mut cond = 0;
            let payload = if let Some((a, b)) = step.targets {
                let pause = m.trace.mesh.is_some() && a == b && a != u32::MAX && raw.len() > 3;
                let (store, before) = if pause {
                    raw.split_at(3)
                } else {
                    let (body, store) = raw.split_last_chunk::<3>().ok_or_else(incompatible)?;
                    (&store[..], body)
                };
                if store[0] != ((3 << 16) | OP_STORE) || store[1] != m.trace.pc {
                    return Err(incompatible());
                }
                if a != b {
                    let (code, sel) = before.split_last_chunk::<6>().ok_or_else(incompatible)?;
                    if sel[0] != ((6 << 16) | OP_SELECT) || store[2] != sel[2] {
                        return Err(incompatible());
                    }
                    cond = sel[3];
                    code
                } else {
                    if m.trace.mesh.is_none() && !before.is_empty() {
                        return Err(incompatible());
                    }
                    before
                }
            } else {
                raw
            };
            m.normalize(payload, step.label, true, cond, &mut scratch)?;
            let shape = &mut scratch.shape;
            let bind = &scratch.args;
            if cond != 0 {
                if shape.cond == 0 {
                    return Err(incompatible());
                }
                shape.exit = 2;
            } else if step.targets.is_some() {
                shape.exit = 1;
            }
            let n = bind.len();
            if n > 64 {
                return Err(incompatible());
            }
            let len = ((n + 12) / 12).max(1) as u32;
            let class = if let Some(&c) = self.classes.get(shape) {
                c
            } else {
                let c = self.micro.len() as u32 + 1;
                if c >= 4096 {
                    return Err(incompatible());
                }
                self.classes.insert(shape.clone(), c);
                self.micro.push((std::mem::take(shape), n, len));
                c
            };
            let (template, arity, span) = &self.micro[class as usize - 1];
            if *arity != n || *span != len || template.code.len() != payload.len() {
                return Err(incompatible());
            }
            let at = stream.len();
            entries.entry(step.block).or_insert(at as u32 / 4);
            stream.resize(at + 4 * len as usize, 0);
            stream[at] = class;
            if let Some((a, b)) = step.targets {
                if n > 2 {
                    return Err(incompatible());
                }
                patches.push((at + 1, a));
                patches.push((at + 2, b));
            }
            for (j, &reg) in bind.iter().enumerate() {
                let slot = (j + 1) / 3;
                let shift = 10 * ((j + 1) % 3) + 2 * usize::from(slot == 0);
                assert!(reg < 1024);
                stream[at + slot] |= reg << shift;
            }
            for (arg, &slot) in bind.iter().enumerate() {
                let (index, offset) = match arg {
                    0 => (0, 12),
                    1 => (0, 22),
                    _ => (1 + (arg - 2) / 3, ((arg - 2) % 3) * 10),
                };
                if slot == 0 || slot > self.regs || (stream[at + index] >> offset) & 1023 != slot {
                    return Err(incompatible());
                }
            }
        }
        for (slot, block) in patches {
            stream[slot] = if block == u32::MAX {
                u32::MAX
            } else {
                *entries.get(&block).ok_or_else(incompatible)?
            };
        }
        let mut at = 0;
        let mut previous = None;
        for step in &m.trace.steps {
            if previous != Some(step.block)
                && entries.get(&step.block).copied() != Some((at / 4) as u32)
            {
                return Err(incompatible());
            }
            previous = Some(step.block);
            let tag = stream.get(at).copied().ok_or_else(incompatible)? & 4095;
            let (op, _, length) = self
                .micro
                .get(tag.wrapping_sub(1) as usize)
                .ok_or_else(incompatible)?;
            if let Some((left, right)) = step.targets {
                if op.exit != if left == right { 1 } else { 2 } {
                    return Err(incompatible());
                }
                for (j, block) in [left, right].into_iter().enumerate() {
                    let expected = if block == u32::MAX {
                        u32::MAX
                    } else {
                        *entries.get(&block).ok_or_else(incompatible)?
                    };
                    if stream[at + 1 + j] != expected {
                        return Err(incompatible());
                    }
                }
            } else if op.exit != 0 {
                return Err(incompatible());
            }
            at += *length as usize * 4;
        }
        if at != stream.len() {
            return Err(incompatible());
        }
        self.bounds.push(pack::Boundaries::from_trace(m, &entries));
        self.programs.push(stream);
        Ok(())
    }
}

pub(super) fn incompatible() -> SpirvError {
    SpirvError::Lowering("the programs need separate shaders".into())
}
#[derive(Default)]
pub struct ComputeFamily(Library);
pub struct LinkedFamily {
    pub uses_demote: bool,
    pub words: Vec<u32>,
    pub literal_samplers: Vec<LiteralSamplerSlot>,
    pub table: Vec<u32>,
}
pub struct PixelFamily(Library);
impl PixelFamily {
    pub fn new(derivatives: PixelDerivatives, layout: PixelLayout) -> Self {
        Self(Library {
            derivatives: Some(derivatives),
            interface: Interface::Pixel(layout),
            ..Library::default()
        })
    }
    pub fn add(&mut self, code: &[u8], opts: &ShaderOptions) -> Result<(), SpirvError> {
        self.try_add(code, opts)
    }
    pub fn try_add(&mut self, code: &[u8], opts: &ShaderOptions) -> Result<(), SpirvError> {
        let layout = PixelLayout::for_users(opts.user_sgpr_base, opts.user_sgpr_count)
            .ok_or_else(incompatible)?;
        if self.0.interface.pixel() != Some(layout)
            || self.0.programs.len() >= 128
            || opts.stage != super::ShaderStage::Pixel
            || !opts.target.nvidia_shapes
            || self.0.pixel_wave64.is_some_and(|wide| wide != opts.wave64)
            || (opts.pixel_offsets.is_some() && layout != PixelLayout::FileShared)
            || opts.variants.is_some()
            || opts.harness.is_some()
            || opts.probe.is_some()
        {
            return Err(incompatible());
        }
        let previous = self.0.pixel_wave64.replace(opts.wave64);
        let result = self.0.add(code, opts);
        if result.is_err() {
            self.0.pixel_wave64 = previous;
        }
        result
    }
    pub fn link(self) -> Result<LinkedFamily, SpirvError> {
        self.0.link()
    }
}
impl ComputeFamily {
    pub fn add(&mut self, code: &[u8], opts: &ShaderOptions) -> Result<(), SpirvError> {
        if self.0.programs.len() >= 32
            || !opts.target.nvidia_shapes
            || opts.stage != super::ShaderStage::Compute
            || opts.wave64
        {
            return Err(incompatible());
        }
        self.0.add(code, opts)
    }
    pub fn link(self) -> Result<LinkedFamily, SpirvError> {
        self.0.link()
    }
}
impl Library {
    fn add(&mut self, code: &[u8], opts: &ShaderOptions) -> Result<(), SpirvError> {
        let mut trace = Trace {
            derivatives: self.derivatives,
            pixel: self.interface.pixel(),
            ..Trace::default()
        };
        let shader = super::translate(code, opts, Some(&mut trace))?;
        if let Some(derivatives) = self.derivatives {
            derivatives.verify(&shader.words, &trace)?;
        }
        if trace.steps.is_empty()
            || trace.ordinal == 0
            || shader.uses_bvh64
            || (self.interface.pixel().is_none() && shader.uses_demote)
            || shader.lds_dwords > 0
        {
            return Err(incompatible());
        }
        trace.record_samplers(&shader)?;
        self.load(&shader.words, &trace)?;
        self.uses_demote |= shader.uses_demote;
        Ok(())
    }
    fn link(mut self) -> Result<LinkedFamily, SpirvError> {
        let k = &mut self;
        if k.programs.len() < 2
            || k.micro.is_empty()
            || k.regs >= 1024
            || [k.ut, k.ul, k.boolean, k.ptr, k.push, k.scc, k.pc, k.ordinal].contains(&0)
        {
            return Err(incompatible());
        }

        for (&dst, &src) in &k.uploads {
            put(&mut k.prefix, OP_STORE, &[dst, src]);
        }
        let words = k.emit_all();
        let mut table = vec![0; k.programs.len() * 4];
        for (n, code) in k.programs.iter().enumerate() {
            table[4 * n] = (table.len() / 4) as u32;
            table[4 * n + 1] = (code.len() / 4) as u32;
            table.extend_from_slice(code);
        }
        let mut pos = 5;
        let mut samplers = Vec::new();
        let mut index = HashMap::new();
        while pos < words.len() {
            let tag = words[pos] & 65535;
            let n = (words[pos] >> 16) as usize;
            if tag == OP_DECORATE && words[pos + 2] == DEC_SPEC_ID {
                index.insert(words[pos + 1], words[pos + 3] as usize);
            }
            if tag == OP_SPEC_CONSTANT {
                let v = &k.samplers[index[&words[pos + 2]]];
                samplers.push(LiteralSamplerSlot {
                    ssharp: v[..4].try_into().unwrap(),
                    compare: v[4] != 0,
                    word_offset: pos + 3,
                });
            }
            if tag == OP_FUNCTION {
                break;
            }
            pos += n;
        }
        assert_eq!(samplers.len(), k.samplers.len());
        Ok(LinkedFamily {
            uses_demote: k.uses_demote,
            words,
            literal_samplers: samplers,
            table,
        })
    }
}
