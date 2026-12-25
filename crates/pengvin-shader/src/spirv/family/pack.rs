use super::*;
use std::collections::BTreeSet;
fn parameter(op: u32, k: usize) -> bool {
    match op {
        OP_EXT_INST => k >= 5,
        OP_BITCAST
        | OP_CONVERT_F_TO_U..=OP_CONVERT_U_TO_F
        | OP_S_NEGATE..=OP_F_DIV
        | OP_LOGICAL_EQUAL..=OP_F_ORD_GREATER_THAN_EQUAL
        | OP_SHIFT_RIGHT_LOGICAL..=OP_BIT_COUNT
        | OP_COMPOSITE_CONSTRUCT => k >= 3,
        OP_STORE => k == 2,
        _ => false,
    }
}
impl Library {
    pub(super) fn fold(&mut self) -> (Vec<W>, PacketPlan) {
        let mut types = HashSet::new();
        let mut constants = BTreeMap::new();
        for r in rows(&self.types) {
            if matches!(op(r), OP_TYPE_INT | OP_TYPE_FLOAT) && r[2] == 32 {
                types.insert(r[1]);
            }
            if op(r) == OP_CONSTANT && r.len() == 4 && types.contains(&r[1]) {
                constants.insert(r[2], (r[1], r[3]));
            }
        }
        let mut signatures: HashMap<(Shape, usize), usize> = HashMap::new();
        let mut groups: Vec<(Vec<usize>, Vec<usize>)> = Vec::new();
        let orig = std::mem::take(&mut self.micro);
        for (idx, (src, n, len)) in orig.iter().enumerate() {
            let mut s = src.clone();
            let mut fields = vec![];
            if *len == 1 && *n <= 8 && s.exit == 0 {
                let mut at = 0;
                for r in rows(&src.code) {
                    ids(r, |k| {
                        if parameter(op(r), k) {
                            if let Some(&(ty, _)) = constants.get(&r[k]) {
                                s.code[at + k] = 0x40000000 | ty;
                                fields.push(at + k);
                            }
                        }
                    });
                    at += r.len();
                }
            }
            let g = *signatures.entry((s, *n)).or_insert_with(|| {
                let g = groups.len();
                groups.push((fields, Vec::new()));
                g
            });
            groups[g].1.push(idx);
        }
        let mut recipe = vec![(usize::MAX, W::new()); orig.len()];
        let mut params = Vec::new();
        while let Some((fields, members)) = groups.pop() {
            let first = members[0];
            let (mut template, n, words) = orig[first].clone();
            let space = if n <= 8 { 3 - (n + 1) / 3 } else { 0 };
            let mut variants: Vec<(W, Vec<usize>)> = Vec::new();
            if members.len() > 1 {
                for j in &fields {
                    let column: W = members.iter().map(|&q| orig[q].0.code[*j]).collect();
                    if column.iter().all(|x| *x == column[0]) {
                        continue;
                    }
                    if let Some(v) = variants.iter_mut().find(|v| v.0 == column) {
                        v.1.push(*j)
                    } else {
                        variants.push((column, vec![*j]));
                    }
                }
            }
            if variants.len() > space {
                let col = variants
                    .iter()
                    .min_by_key(|v| v.0.iter().copied().collect::<BTreeSet<_>>().len())
                    .unwrap();
                let mut parts = BTreeMap::new();
                for (&q, &t) in members.iter().zip(&col.0) {
                    parts.entry(t).or_insert_with(Vec::new).push(q);
                }
                for (_, p) in parts {
                    groups.push((fields.clone(), p));
                }
                continue;
            }
            let mut args = vec![];
            for (t, (values, insertions)) in variants.iter().enumerate() {
                let ty = constants[&values[0]].0;
                args.push(ty);
                assert!(values.iter().all(|k| constants[k].0 == ty));
                for &pos in insertions {
                    template.code[pos] = REG + (n + t) as u32;
                }
            }
            let dst = self.micro.len();
            for (i, &src) in members.iter().enumerate() {
                let literals: W = variants.iter().map(|v| constants[&v.0[i]].1).collect();
                for (&encoded, &original) in template.code.iter().zip(&orig[src].0.code) {
                    if encoded != original {
                        let literal = (encoded - REG) as usize - n;
                        assert_eq!(constants[&original], (args[literal], literals[literal]));
                    }
                }
                recipe[src] = (dst, literals);
            }
            params.push(args);
            self.micro.push((template, n, words));
        }

        let candidates = PacketPlan::candidates(self, &orig);
        assert_eq!(self.bounds.len(), self.programs.len());
        let mut marked = vec![Vec::new(); self.programs.len()];
        for (p, code) in self.programs.iter_mut().enumerate() {
            let mut at = 0;
            while at < code.len() {
                let old = ((code[at] & 4095) - 1) as usize;
                let (tag, args) = &recipe[old];
                assert!(*tag < 4095);
                if let Some(form) = &candidates[old]
                    && let Some(record) = form.translate(&code[at..at + 4], &self.bounds[p])
                {
                    marked[p].push((at, record));
                }
                code[at] = code[at] & !4095 | (*tag as u32 + 1);
                for (j, &v) in args.iter().enumerate() {
                    assert_eq!(code[at + 3 - j], 0);
                    code[at + 3 - j] = v;
                }
                assert_eq!(code[at] & 4095, *tag as u32 + 1);
                for (j, &v) in args.iter().enumerate() {
                    assert_eq!(code[at + 3 - j], v);
                }
                at += orig[old].2 as usize * 4;
            }
            assert_eq!(at, code.len());
        }
        let plan = PacketPlan::finish(self, &mut params, marked);
        (params, plan)
    }
}

pub(super) struct Boundaries {
    entries: BTreeSet<usize>,
    labels: BTreeMap<u32, (u8, u32)>,
}

impl Boundaries {
    pub(super) fn from_trace(m: &Data, entries: &BTreeMap<u32, u32>) -> Self {
        let mut labels = BTreeMap::new();
        for (&var, &label) in &m.trace.vars {
            let slot = m.regs[var as usize];
            if slot != 0 {
                assert!(labels.insert(slot, label).is_none());
            }
        }
        Self {
            entries: entries.values().map(|&n| n as usize * 4).collect(),
            labels,
        }
    }
}

struct Candidate {
    arity: usize,
    op: Alu,
}

impl Candidate {
    fn translate(&self, row: &[u32], bounds: &Boundaries) -> Option<[u32; 4]> {
        let mut args = [0; 8];
        for (j, slot) in args[..self.arity].iter_mut().enumerate() {
            let w = (j + 1) / 3;
            let shift = 10 * ((j + 1) % 3) + 2 * usize::from(w == 0);
            *slot = (row[w] >> shift) & 1023;
            if *slot == 0 || !bounds.labels.contains_key(slot) {
                return None;
            }
        }
        let (dst, record) = self.op.words(&args);
        let lo = record[0] >> 22;
        let hi = record[2] >> 22;
        if bounds.labels[&dst].0 != b'v'
            || bounds.labels[&lo] != (b's', 126)
            || hi != 0 && bounds.labels[&hi] != (b's', 127)
        {
            return None;
        }
        assert_eq!(record[0] & 4095, 0);
        assert_eq!(record[0] >> 12 & 1023, args[self.op.dst as usize]);
        assert_eq!(lo, args[self.op.mask as usize]);
        assert_eq!(hi, self.op.upper.map_or(0, |v| args[v as usize]));
        assert_eq!(record[2] & ((1 << 22) - 1), self.op.flags);
        assert_eq!(record[3], self.op.literal);
        for j in 0..3 {
            assert_eq!(record[1] >> (10 * j) & 1023, args[self.op.src[j] as usize]);
        }
        Some(record)
    }
}

fn packet_tag(len: usize) -> u32 {
    match len {
        1 => 4095,
        4 => 4094,
        _ => unreachable!(),
    }
}

#[derive(Clone, Default)]
struct Features {
    ops: u16,
    flags: u32,
    aliases: [u8; 3],
}

impl Features {
    fn include(&mut self, row: &[u32; 4], prior: &[(usize, [u32; 4])]) {
        self.ops |= 1 << (row[2] & 15);
        self.flags |= row[2];
        for (j, alias) in self.aliases.iter_mut().enumerate() {
            let src = (row[1] >> (10 * j)) & 1023;
            for (q, (_, prev)) in prior.iter().enumerate() {
                if src == ((prev[0] >> 12) & 1023) {
                    *alias |= 1 << q;
                }
            }
        }
    }
}

pub(super) struct PacketPlan {
    pub(super) weights: Vec<usize>,
    widths: BTreeMap<usize, Vec<Features>>,
}

impl PacketPlan {
    fn candidates(k: &Library, orig: &[(Shape, usize, u32)]) -> Vec<Option<Candidate>> {
        if k.pixel_wave64 == Some(true) {
            return orig.iter().map(|_| None).collect();
        }
        let env = Env::for_alu(k);
        orig.iter()
            .map(|(s, n, len)| {
                if k.interface.pixel().is_none()
                    || *len != 1
                    || *n > 8
                    || s.exit != 0
                    || s.cond != 0
                {
                    return None;
                }
                let op = Alu::extract(s, env.as_ref()?)?;
                Some(Candidate { arity: *n, op })
            })
            .collect()
    }

    fn finish(k: &mut Library, params: &mut Vec<W>, marked: Vec<Vec<(usize, [u32; 4])>>) -> Self {
        let width = 4;
        let mut counts = vec![0usize; k.micro.len()];
        let mut usable = counts.clone();
        for (p, program) in k.programs.iter().enumerate() {
            let mut i = 0;
            while i < program.len() {
                let tag = (program[i] & 4095) as usize - 1;
                counts[tag] += 1;
                let (s, _, len) = &k.micro[tag];
                if s.exit != 0 {
                    for &dst in &program[i + 1..i + 3] {
                        assert!(
                            dst == u32::MAX || k.bounds[p].entries.contains(&(4 * dst as usize))
                        );
                    }
                }
                i += 4 * (*len as usize);
            }
            assert_eq!(i, program.len());
            for &(at, _) in &marked[p] {
                let tag = (program[at] & 4095) as usize - 1;
                assert_eq!(k.micro[tag].2, 1);
                assert_eq!(k.micro[tag].0.exit, 0);
                usable[tag] += 1;
            }
        }
        assert!(counts.iter().zip(&usable).all(|(&a, &b)| a != 0 && b <= a));
        let hot: usize = usable.iter().sum();
        let removable = counts.iter().zip(&usable).filter(|(a, b)| a == b).count();
        let ordinary = k
            .micro
            .iter()
            .enumerate()
            .any(|(j, (s, _, n))| *n == 1 && s.exit == 0 && counts[j] > usable[j]);
        if hot == 0 || !ordinary || k.micro.len() - removable >= packet_tag(width) as usize {
            return Self {
                weights: counts,
                widths: BTreeMap::new(),
            };
        }
        let mut remap = Vec::with_capacity(counts.len());
        let mut weights = vec![];
        let mut fields = Vec::new();
        for (i, (entry, lits)) in std::mem::take(&mut k.micro)
            .into_iter()
            .zip(std::mem::take(params))
            .enumerate()
        {
            let len = entry.2 as usize;
            let calls = counts[i] - usable[i];
            if calls == 0 {
                remap.push((0u32, len));
            } else {
                weights.push(calls);
                fields.push(lits);
                k.micro.push(entry);
                remap.push((k.micro.len() as u32, len));
            }
        }
        *params = fields;
        assert_eq!(remap.len(), counts.len());
        let mut runs = BTreeMap::<usize, usize>::new();
        let mut widths = BTreeMap::new();
        let mut actual = vec![0usize; weights.len()];
        for (p, code) in k.programs.iter_mut().enumerate() {
            let starts = &k.bounds[p].entries;
            let mut i = 0;
            let mut hot_index = 0;
            let mut covered = 0;
            let commands = &marked[p];
            while i < code.len() {
                let Some(&(at, first)) = commands.get(hot_index).filter(|&&(at, _)| at == i) else {
                    let old = (code[i] & 4095) as usize - 1;
                    let (tag, len) = remap[old];
                    assert_ne!(tag, 0);
                    actual[tag as usize - 1] += 1;
                    code[i] = code[i] & !4095 | tag;
                    assert_eq!(k.micro[tag as usize - 1].2 as usize, len);
                    i += 4 * len;
                    continue;
                };
                assert_eq!(at, i);
                let mask = |r: &[u32; 4]| (r[0] >> 22, r[2] >> 22);
                let fits = commands
                    .get(hot_index..hot_index + width)
                    .is_some_and(|group| {
                        group.iter().enumerate().all(|(j, (offset, row))| {
                            *offset == i + j * 4
                                && (j == 0 || !starts.contains(offset))
                                && mask(row) == mask(&first)
                        })
                    });
                let n = if fits { width } else { 1 };
                let features = widths
                    .entry(n)
                    .or_insert_with(|| vec![Features::default(); n]);
                for (j, &(offset, mut row)) in commands[hot_index..hot_index + n].iter().enumerate()
                {
                    assert_eq!(offset, i + j * 4);
                    features[j].include(&row, &commands[hot_index..hot_index + j]);
                    if j == 0 {
                        row[0] |= packet_tag(n);
                    } else {
                        assert!(!starts.contains(&offset));
                    }
                    code[offset..offset + 4].copy_from_slice(&row);
                }
                i += 4 * n;
                hot_index += n;
                covered += n;
                *runs.entry(n).or_insert(0) += 1;
            }
            assert_eq!(i, code.len());
            assert_eq!(covered, commands.len());
            assert!(starts.iter().all(|&off| code[off] & 4095 != 0));
            let mut pc = 0;
            let mut check = 0;
            while pc < code.len() {
                let tag = code[pc] & 4095;
                if let Some(&len) = runs.keys().find(|&&n| packet_tag(n) == tag) {
                    for j in 0..len {
                        let (at, expected) = commands[check];
                        assert_eq!(at, pc + 4 * j);
                        let mut row: [u32; 4] = code[at..at + 4].try_into().unwrap();
                        assert_eq!(row[0] & 4095, if j == 0 { tag } else { 0 });
                        row[0] &= !4095;
                        assert_eq!(row, expected);
                        check += 1;
                    }
                    pc += len * 4;
                } else {
                    pc += 4 * k.micro[tag as usize - 1].2 as usize;
                }
            }
            assert_eq!(pc, code.len());
            assert_eq!(check, commands.len());
        }
        assert_eq!(weights, actual);
        assert_eq!(
            runs.iter().map(|(&n, &count)| n * count).sum::<usize>(),
            hot
        );
        Self { weights, widths }
    }
}

const EXT: u32 = 1 << 16;
const STRICT: u32 = 1 << 17;
const MUL: u32 = STRICT | OP_F_MUL;
const FMA: u32 = STRICT | EXT | 50;
const ADD: u32 = STRICT | OP_F_ADD;
const SUB: u32 = STRICT | OP_F_SUB;
const MAX: u32 = EXT | 80;
const MIN: u32 = EXT | 79;
const SAT: u32 = EXT | 81;
const ABS: u32 = 0x7fffffff;
const SIGN: u32 = 0x80000000;
const EXP: u32 = 0x7f800000;
const ONE: u32 = 0x3f800000;
const TWO: u32 = 0x40000000;
const CLAMP: u32 = 1 << 16;
const DOUBLE: u32 = 1 << 17;
const LITERAL: u32 = 1;
const FLUSH: u32 = 2;
const NEG: u32 = 4;

#[derive(Clone, Debug, PartialEq, Eq)]
enum Expr {
    Input(u32),
    Imm(u32),
    Op(u32, Vec<Expr>),
}

use Expr::{Imm, Input, Op};

impl Expr {
    fn args(&self, tag: u32) -> Option<&[Expr]> {
        match self {
            Op(t, x) if *t == tag => Some(x),
            _ => None,
        }
    }

    fn ballot(&self) -> Option<&Expr> {
        let [Imm(3), vector] = self.args(OP_GROUP_NON_UNIFORM_INVERSE_BALLOT)? else {
            return None;
        };
        let [src, Imm(0), Imm(0), Imm(0)] = vector.args(OP_COMPOSITE_CONSTRUCT)? else {
            return None;
        };
        Some(src)
    }

    fn from_shader(s: &Shape, env: &Env) -> Option<(u32, Expr)> {
        if s.exit != 0 || s.cond != 0 || s.code.len() > 550 {
            return None;
        }
        let mut strict = HashSet::new();
        for row in rows(&s.attrs) {
            if op(row) != OP_DECORATE || row.len() != 3 || row[2] != DEC_NO_CONTRACTION {
                return None;
            }
            strict.insert(row[1]);
        }
        let mut defs = HashMap::<u32, Expr>::new();
        let mut out = None;
        let mut nodes = HashMap::<u32, usize>::new();
        for row in rows(&s.code) {
            if out.is_some() || row.len() < 3 {
                return None;
            }
            let get = |v: &u32| {
                defs.get(v)
                    .cloned()
                    .or_else(|| env.constants.get(v).copied().map(Imm))
            };
            let mut tag = op(row);
            if tag == OP_STORE {
                if row.len() != 3 || row[1] < REG {
                    return None;
                }
                out = Some((row[1] - REG, get(&row[2])?));
                continue;
            }
            if strict.remove(&row[2]) {
                tag |= STRICT;
            }
            let a = &row[3..];
            let size = 1 + a
                .iter()
                .map(|v| nodes.get(v).copied().unwrap_or(1))
                .sum::<usize>();
            if size > 2048 {
                return None;
            }
            nodes.insert(row[2], size);
            let arg = match tag {
                OP_LOAD if a.len() == 1 && a[0] >= REG && row[1] == env.ut => Input(a[0] - REG),
                OP_BITCAST if a.len() == 1 && (row[1] == env.ut || row[1] == env.ft) => get(&a[0])?,
                t if (t & !STRICT) == OP_EXT_INST && row[3] == env.glsl && row[1] == env.ft => Op(
                    EXT | row[4] | (tag & STRICT),
                    row[5..].iter().map(get).collect::<Option<_>>()?,
                ),
                MUL
                | ADD
                | SUB
                | OP_F_NEGATE
                | OP_SELECT
                | OP_BITWISE_AND
                | OP_BITWISE_XOR
                | OP_BITWISE_OR
                | OP_I_ADD
                | OP_I_SUB
                | OP_I_MUL
                | OP_I_EQUAL
                | OP_U_GREATER_THAN
                | OP_BITFIELD_U_EXTRACT
                | OP_COMPOSITE_CONSTRUCT
                | OP_GROUP_NON_UNIFORM_INVERSE_BALLOT => {
                    Op(tag, a.iter().map(get).collect::<Option<_>>()?)
                }
                _ => return None,
            };
            defs.insert(row[2], arg);
        }
        if !strict.is_empty() {
            return None;
        }
        out
    }

    fn flush(self) -> Self {
        let e = Op(OP_BITWISE_AND, vec![self.clone(), Imm(EXP)]);
        let tiny = Op(OP_I_EQUAL, vec![e, Imm(0)]);
        let s = Op(OP_BITWISE_AND, vec![self.clone(), Imm(SIGN)]);
        Op(OP_SELECT, vec![tiny, s, self])
    }

    fn deneg(self) -> Self {
        let minus = Op(OP_I_EQUAL, vec![self.clone(), Imm(SIGN)]);
        Op(OP_SELECT, vec![minus, Imm(0), self])
    }

    fn twice(self) -> Self {
        let v = self.flush().deneg();
        let magnitude = Op(OP_BITWISE_AND, vec![v.clone(), Imm(ABS)]);
        let nan = Op(OP_U_GREATER_THAN, vec![magnitude, Imm(EXP)]);
        let result = Op(MUL, vec![v.clone(), Imm(TWO)]);
        Op(OP_SELECT, vec![nan, v, result])
    }

    fn mask(self) -> Self {
        let words = Op(OP_COMPOSITE_CONSTRUCT, vec![self, Imm(0), Imm(0), Imm(0)]);
        Op(OP_GROUP_NON_UNIFORM_INVERSE_BALLOT, vec![Imm(3), words])
    }

    fn bind(&self, slots: &[u32]) -> Self {
        match self {
            Input(k) => Input(slots[*k as usize]),
            Imm(v) => Imm(*v),
            Op(tag, a) => Op(*tag, a.iter().map(|t| t.bind(slots)).collect()),
        }
    }
}

struct Env {
    glsl: u32,
    ut: u32,
    ft: u32,
    constants: HashMap<u32, u32>,
}

impl Env {
    fn for_alu(src: &Library) -> Option<Self> {
        let imports = rows(&src.imports).find(|i| {
            op(i) == OP_EXT_INST_IMPORT
                && i[2..]
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .take_while(|&b| b != 0)
                    .eq(b"GLSL.std.450".iter().copied())
        })?;
        let ft = rows(&src.types).find(|i| op(i) == OP_TYPE_FLOAT && i[2] == 32)?[1];
        let constants = rows(&src.types)
            .filter(|i| op(i) == OP_CONSTANT && i.len() == 4 && (i[1] == src.ut || i[1] == ft))
            .map(|i| (i[2], i[3]))
            .collect();
        Some(Self {
            glsl: imports[1],
            ut: src.ut,
            ft,
            constants,
        })
    }
}

#[derive(Clone)]
struct Alu {
    dst: u32,
    mask: u32,
    upper: Option<u32>,
    src: [u32; 3],
    flags: u32,
    literal: u32,
    root: Expr,
}

impl Alu {
    fn extract(s: &Shape, env: &Env) -> Option<Self> {
        let (dst, root) = Expr::from_shader(s, env)?;
        let [cond, mut_val, Input(previous)] = root.args(OP_SELECT)? else {
            return None;
        };
        if dst != *previous {
            return None;
        }
        let [Imm(3), lanes] = cond.args(OP_GROUP_NON_UNIFORM_INVERSE_BALLOT)? else {
            return None;
        };
        let [Input(lo), hi, Imm(0), Imm(0)] = lanes.args(OP_COMPOSITE_CONSTRUCT)? else {
            return None;
        };
        let mask = *lo;
        let upper = match hi {
            Imm(0) => None,
            Input(i) => Some(*i),
            _ => return None,
        };
        if mask == dst || upper == Some(dst) {
            return None;
        }
        let mut v = mut_val;
        let mut flags = 0;
        if let Some([zero, Imm(0), Imm(ONE)]) = v.args(SAT) {
            let [_, _, raw] = zero.args(OP_SELECT)? else {
                return None;
            };
            v = raw;
            flags |= CLAMP;
        }
        if let Some([_, _, times]) = v.args(OP_SELECT)
            && let Some([zero, Imm(TWO)]) = times.args(MUL)
            && let Some([_, _, ftz]) = zero.args(OP_SELECT)
            && let Some([_, _, raw]) = ftz.args(OP_SELECT)
        {
            v = raw;
            flags |= DOUBLE;
        }
        let Op(op, args) = v else { return None };
        if !(2..=3).contains(&args.len()) {
            return None;
        }
        let mut parts: Vec<_> = args.iter().collect();
        flags |= match *op {
            MUL => 0,
            FMA => 1,
            ADD => 2,
            SUB => 3,
            MAX => 4,
            MIN => 5,
            OP_SELECT => {
                parts[0] = args[0].ballot()?;
                if let Some([x, Imm(ABS)]) = args[1].args(OP_BITWISE_AND) {
                    parts[1] = x;
                    7
                } else {
                    6
                }
            }
            OP_I_MUL => 8,
            OP_I_ADD => 9,
            OP_I_SUB => 10,
            OP_BITWISE_AND => 11,
            OP_BITWISE_OR => 12,
            OP_BITWISE_XOR => {
                if let Some([x, Imm(16), Imm(16)]) = args[0].args(OP_BITFIELD_U_EXTRACT) {
                    parts[0] = x;
                    14
                } else {
                    13
                }
            }
            _ => return None,
        };
        let mut src = [dst; 3];
        let mut literal = None;
        for (j, mut a) in parts.into_iter().enumerate() {
            let shift = 4 + j * 3;
            if let Some([neg]) = a.args(OP_F_NEGATE) {
                flags |= NEG << shift;
                a = neg;
            }
            if let Some([_, _, raw]) = a.args(OP_SELECT) {
                flags |= FLUSH << shift;
                a = raw;
            }
            match *a {
                Input(k) => src[j] = k,
                Imm(k) if literal.is_none_or(|l| l == k) => {
                    literal = Some(k);
                    flags |= LITERAL << shift;
                }
                _ => return None,
            }
        }
        let out = Self {
            dst,
            mask,
            upper,
            src,
            flags,
            literal: literal.unwrap_or_default(),
            root,
        };
        let (d, w) = out.words(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
        if d != dst + 1 || Self::project(w) != out.root.bind(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]) {
            return None;
        }
        Some(out)
    }

    fn words(&self, bindings: &[u32]) -> (u32, [u32; 4]) {
        let dst = bindings[self.dst as usize];
        let mask = bindings[self.mask as usize];
        assert_ne!(dst, mask);
        let [a, b, c] = self.src.map(|k| bindings[k as usize]);
        (
            dst,
            [
                dst << 12 | mask << 22,
                a | b << 10 | c << 20,
                self.flags | self.upper.map_or(0, |i| bindings[i as usize]) << 22,
                self.literal,
            ],
        )
    }

    fn project([head, inputs, flags, literal]: [u32; 4]) -> Expr {
        let dst = head >> 12 & 1023;
        let mask = head >> 22;
        let [a, b, c] = std::array::from_fn(|j| {
            let f = flags >> (4 + j * 3);
            let mut v = if f & LITERAL != 0 {
                Imm(literal)
            } else {
                Input(inputs >> (j * 10) & 1023)
            };
            if f & FLUSH != 0 {
                v = v.flush();
            }
            if f & NEG != 0 {
                v = Op(OP_F_NEGATE, vec![v]);
            }
            v
        });
        let mut result = match flags & 15 {
            0 => Op(MUL, vec![a, b]),
            1 => Op(FMA, vec![a, b, c]),
            2 => Op(ADD, vec![a, b]),
            3 => Op(SUB, vec![a, b]),
            4 => Op(MAX, vec![a, b]),
            5 => Op(MIN, vec![a, b]),
            6 => Op(OP_SELECT, vec![a.mask(), b, c]),
            7 => Op(
                OP_SELECT,
                vec![a.mask(), Op(OP_BITWISE_AND, vec![b, Imm(ABS)]), c],
            ),
            8 => Op(OP_I_MUL, vec![a, b]),
            9 => Op(OP_I_ADD, vec![a, b]),
            10 => Op(OP_I_SUB, vec![a, b]),
            11 => Op(OP_BITWISE_AND, vec![a, b]),
            12 => Op(OP_BITWISE_OR, vec![a, b]),
            13 => Op(OP_BITWISE_XOR, vec![a, b]),
            14 => Op(
                OP_BITWISE_XOR,
                vec![Op(OP_BITFIELD_U_EXTRACT, vec![a, Imm(16), Imm(16)]), b],
            ),
            _ => unreachable!(),
        };
        if flags & DOUBLE != 0 {
            result = result.twice();
        }
        if flags & CLAMP != 0 {
            result = Op(SAT, vec![result.deneg(), Imm(0), Imm(ONE)]);
        }
        let high = flags >> 22;
        let hi = if high == 0 { Imm(0) } else { Input(high) };
        let bits = Op(
            OP_COMPOSITE_CONSTRUCT,
            vec![Input(mask), hi, Imm(0), Imm(0)],
        );
        let pred = Op(OP_GROUP_NON_UNIFORM_INVERSE_BALLOT, vec![Imm(3), bits]);
        Op(OP_SELECT, vec![pred, result, Input(dst)])
    }
}

struct Fields {
    dst: u32,
    slot: [u32; 3],
    raw: [u32; 3],
    flags: u32,
    literal: u32,
}

impl Library {
    fn raw_op(&mut self, tag: u32, args: &[u32]) -> u32 {
        self.op(tag, self.ut, args)
    }
    fn bit(&mut self, flags: u32, mask: u32) -> u32 {
        let mask = self.lit(mask);
        let zero = self.lit(0);
        let m = self.raw_op(OP_BITWISE_AND, &[flags, mask]);
        self.op(OP_I_NOT_EQUAL, self.boolean, &[m, zero])
    }
    fn choose(&mut self, pred: u32, yes: u32, no: u32) -> u32 {
        self.raw_op(OP_SELECT, &[pred, yes, no])
    }
    fn ten(&mut self, word: u32, start: u32) -> u32 {
        let start = self.lit(start);
        let width = self.lit(10);
        self.raw_op(OP_BITFIELD_U_EXTRACT, &[word, start, width])
    }
    fn component(&mut self, record: u32, j: u32) -> u32 {
        self.raw_op(OP_COMPOSITE_EXTRACT, &[record, j])
    }
    fn load_cell(&mut self, bank: u32, slot: u32) -> u32 {
        let cell = self.op(OP_ACCESS_CHAIN, self.ptr, &[bank, slot]);
        self.raw_op(OP_LOAD, &[cell])
    }
    fn lane_mask(&mut self, bits: u32, upper: u32) -> u32 {
        let zero = self.lit(0);
        let group = self.lit(3);
        let vec = self.op(OP_COMPOSITE_CONSTRUCT, self.v4, &[bits, upper, zero, zero]);
        self.op(
            OP_GROUP_NON_UNIFORM_INVERSE_BALLOT,
            self.boolean,
            &[group, vec],
        )
    }
    fn flush(&mut self, bits: u32) -> u32 {
        let exp = self.lit(EXP);
        let sign = self.lit(SIGN);
        let zero = self.lit(0);
        let e = self.raw_op(OP_BITWISE_AND, &[bits, exp]);
        let tiny = self.op(OP_I_EQUAL, self.boolean, &[e, zero]);
        let s = self.raw_op(OP_BITWISE_AND, &[bits, sign]);
        self.choose(tiny, s, bits)
    }
    fn deneg(&mut self, bits: u32) -> u32 {
        let sign = self.lit(SIGN);
        let zero = self.lit(0);
        let minus = self.op(OP_I_EQUAL, self.boolean, &[bits, sign]);
        self.choose(minus, zero, bits)
    }
    fn math(&mut self, env: &Env, tag: u32, raw: &[u32]) -> u32 {
        let mut args = vec![];
        if tag & EXT != 0 {
            args.extend([env.glsl, tag & 65535]);
        }
        for &v in raw {
            args.push(self.op(OP_BITCAST, env.ft, &[v]));
        }
        let x = self.op(
            if tag & EXT != 0 {
                OP_EXT_INST
            } else {
                tag & 65535
            },
            env.ft,
            &args,
        );
        if tag & STRICT != 0 {
            put(&mut self.attributes, OP_DECORATE, &[x, DEC_NO_CONTRACTION]);
        }
        self.raw_op(OP_BITCAST, &[x])
    }
    fn evaluate(&mut self, env: &Env, form: &Features, f: &Fields, prior: &[(u32, u32)]) -> u32 {
        let flags = f.flags;
        let mut inputs = [0; 3];
        for (j, input) in inputs.iter_mut().enumerate() {
            let mut v = f.raw[j];
            for (k, &(dst, val)) in prior.iter().enumerate() {
                if form.aliases[j] & (1 << k) != 0 {
                    let alias = self.op(OP_I_EQUAL, self.boolean, &[f.slot[j], dst]);
                    v = self.choose(alias, val, v);
                }
            }
            let shift = 4 + 3 * j;
            if form.flags & (LITERAL << shift) != 0 {
                let imm = self.bit(flags, LITERAL << shift);
                v = self.choose(imm, f.literal, v);
            }
            if form.flags & (FLUSH << shift) != 0 {
                let ftz = self.bit(flags, FLUSH << shift);
                let flushed = self.flush(v);
                v = self.choose(ftz, flushed, v);
            }
            if form.flags & (NEG << shift) != 0 {
                let neg = self.bit(flags, NEG << shift);
                let minus = self.math(env, OP_F_NEGATE, &[v]);
                v = self.choose(neg, minus, v);
            }
            *input = v;
        }
        let [a, b, c] = inputs;
        let mut variants = [None; 16];
        for (i, item) in variants.iter_mut().enumerate() {
            if form.ops & (1 << i) == 0 {
                continue;
            }
            *item = Some(match i {
                0 => self.math(env, MUL, &[a, b]),
                1 => self.math(env, FMA, &[a, b, c]),
                2 => self.math(env, ADD, &[a, b]),
                3 => self.math(env, SUB, &[a, b]),
                4 => self.math(env, MAX, &[a, b]),
                5 => self.math(env, MIN, &[a, b]),
                6 | 7 => {
                    let zero = self.lit(0);
                    let p = self.lane_mask(a, zero);
                    let x = if i == 6 {
                        b
                    } else {
                        let abs = self.lit(ABS);
                        self.raw_op(OP_BITWISE_AND, &[b, abs])
                    };
                    self.choose(p, x, c)
                }
                8..=13 => self.raw_op(
                    [
                        OP_I_MUL,
                        OP_I_ADD,
                        OP_I_SUB,
                        OP_BITWISE_AND,
                        OP_BITWISE_OR,
                        OP_BITWISE_XOR,
                    ][i - 8],
                    &[a, b],
                ),
                14 => {
                    let half = self.lit(16);
                    let hi = self.raw_op(OP_BITFIELD_U_EXTRACT, &[a, half, half]);
                    self.raw_op(OP_BITWISE_XOR, &[hi, b])
                }
                _ => unreachable!(),
            });
        }
        for i in 0..4 {
            let mut condition = None;
            for j in 0..8 >> i {
                variants[j] = match (variants[2 * j], variants[2 * j + 1]) {
                    (Some(a), Some(b)) => {
                        let bit = *condition.get_or_insert_with(|| self.bit(flags, 1 << i));
                        Some(self.choose(bit, b, a))
                    }
                    (x, y) => x.or(y),
                };
            }
        }
        let mut value = variants[0].unwrap();
        if form.flags & DOUBLE != 0 {
            let two = self.lit(TWO);
            let abs = self.lit(ABS);
            let exp = self.lit(EXP);
            let double = self.bit(flags, DOUBLE);
            let ftz = self.flush(value);
            let x = self.deneg(ftz);
            let magnitude = self.raw_op(OP_BITWISE_AND, &[x, abs]);
            let nan = self.op(OP_U_GREATER_THAN, self.boolean, &[magnitude, exp]);
            let scaled = self.math(env, MUL, &[x, two]);
            let preserve = self.choose(nan, x, scaled);
            value = self.choose(double, preserve, value);
        }
        if form.flags & CLAMP != 0 {
            let zero = self.lit(0);
            let one = self.lit(ONE);
            let clamp = self.bit(flags, CLAMP);
            let x = self.deneg(value);
            let sat = self.math(env, SAT, &[x, zero, one]);
            value = self.choose(clamp, sat, value);
        }
        value
    }

    fn execute_packet(&mut self, env: &Env, path: &PacketPath, forms: &[Features]) {
        let mut records = vec![path.first];
        for k in 1..forms.len() {
            let delta = self.lit(k as u32);
            let index = self.raw_op(OP_I_ADD, &[path.pc, delta]);
            records.push(self.read(path.base, index));
        }
        let stride = self.lit(forms.len() as u32);
        let next = self.raw_op(OP_I_ADD, &[path.pc, stride]);
        self.emit(OP_STORE, &[self.pc, next]);
        let first = self.component(path.first, 0);
        let mask = self.ten(first, 22);
        let bits = self.load_cell(path.bank, mask);
        let zero = self.lit(0);
        let high = if forms[0].flags >> 22 == 0 {
            zero
        } else {
            let flags = self.component(path.first, 2);
            let hi = self.ten(flags, 22);
            let missing = self.op(OP_I_EQUAL, self.boolean, &[hi, zero]);
            let slot = self.choose(missing, mask, hi);
            let value = self.load_cell(path.bank, slot);
            self.choose(missing, zero, value)
        };
        let active = self.lane_mask(bits, high);
        let mut fields = Vec::new();
        for (row, form) in records.into_iter().zip(forms) {
            let [h, inputs, flags, literal] = [0, 1, 2, 3].map(|i| self.component(row, i));
            let dst = self.ten(h, 12);
            let slot = [0, 10, 20].map(|i| self.ten(inputs, i));
            let raw = std::array::from_fn(|j| {
                if j == 2 && form.ops & ((1 << 1) | (1 << 6) | (1 << 7)) == 0 {
                    zero
                } else {
                    self.load_cell(path.bank, slot[j])
                }
            });
            fields.push(Fields {
                dst,
                slot,
                raw,
                flags,
                literal,
            });
        }
        let mut results = vec![];
        for (f, form) in fields.iter().zip(forms) {
            let value = self.evaluate(env, form, f, &results);
            results.push((f.dst, value));
        }
        for (dst, val) in results {
            let ptr = self.op(OP_ACCESS_CHAIN, self.ptr, &[path.bank, dst]);
            let old = self.raw_op(OP_LOAD, &[ptr]);
            let selected = self.choose(active, val, old);
            self.emit(OP_STORE, &[ptr, selected]);
        }
        self.emit(OP_BRANCH, &[path.step]);
    }

    pub(super) fn select_packet(&mut self, plan: &PacketPlan, tag: u32, path: PacketPath) {
        if plan.widths.is_empty() {
            return;
        }
        let env = Env::for_alu(self).unwrap();
        let ordinary = self.alloc();
        let hot = self.alloc();
        let (&short, forms) = plan.widths.first_key_value().unwrap();
        let check = if plan.widths.len() == 1 {
            let code = self.lit(packet_tag(short));
            self.op(OP_I_EQUAL, self.boolean, &[tag, code])
        } else {
            assert_eq!(short, 1);
            assert_eq!(plan.widths.len(), 2);
            let code = self.lit(4093);
            self.op(OP_U_GREATER_THAN, self.boolean, &[tag, code])
        };
        self.emit(
            OP_SELECTION_MERGE,
            &[ordinary, SELECTION_CONTROL_DONT_FLATTEN],
        );
        self.emit(OP_BRANCH_CONDITIONAL, &[check, hot, ordinary]);
        self.emit(OP_LABEL, &[hot]);
        if plan.widths.len() > 1 {
            let split = self.alloc();
            let wide = self.alloc();
            let (&n, features) = plan.widths.last_key_value().unwrap();
            let code = self.lit(packet_tag(n));
            let check = self.op(OP_I_EQUAL, self.boolean, &[tag, code]);
            self.emit(OP_SELECTION_MERGE, &[split, SELECTION_CONTROL_DONT_FLATTEN]);
            self.emit(OP_BRANCH_CONDITIONAL, &[check, wide, split]);
            self.emit(OP_LABEL, &[wide]);
            self.execute_packet(&env, &path, features);
            self.emit(OP_LABEL, &[split]);
        }
        self.execute_packet(&env, &path, forms);
        self.emit(OP_LABEL, &[ordinary]);
    }
}

pub(super) struct PacketPath {
    pub(super) bank: u32,
    pub(super) base: u32,
    pub(super) pc: u32,
    pub(super) first: u32,
    pub(super) step: u32,
}
