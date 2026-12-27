
use crate::spirv::cfg::Cond;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::gfx10::{Fields, NULL, Operand};

use super::super::cfg::{Cfg, Terminator};

pub(super) const VCC: u8 = 106;
pub(super) const EXEC: u8 = 126;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Reg {
    S(u8),
    V(u8),
    Scc,
}

impl Reg {
    pub fn is_exec(self) -> bool {
        matches!(self, Self::S(c) if c == EXEC || c == EXEC + 1)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct Value(pub u32);

pub(super) type Site = (usize, usize);

#[derive(Debug, Clone)]
pub(super) struct SsaInst {
    pub offset: usize,
    pub name: &'static str,
    pub fields: Fields,
    pub reads: Vec<(Reg, Value)>,
    pub old_dsts: Vec<(Reg, Value)>,
    pub writes: Vec<(Reg, Value)>,
}

fn value_of(pairs: &[(Reg, Value)], reg: Reg) -> Option<Value> {
    pairs.iter().find_map(|&(r, v)| (r == reg).then_some(v))
}

impl SsaInst {
    #[inline]
    pub fn name(&self) -> &'static str {
        self.name
    }

    pub fn read(&self, reg: Reg) -> Option<Value> {
        value_of(&self.reads, reg)
    }

    pub fn old_dst(&self, reg: Reg) -> Option<Value> {
        value_of(&self.old_dsts, reg)
    }

    pub fn write(&self, reg: Reg) -> Option<Value> {
        value_of(&self.writes, reg)
    }

    pub fn restores_exec(&self) -> bool {
        matches!(self.name, "s_mov_b32" | "s_mov_b64")
            && self.writes.iter().any(|&(r, _)| r == Reg::S(EXEC))
    }

    pub fn restores_only_exec(&self) -> bool {
        matches!(self.name, "s_mov_b32" | "s_mov_b64")
            && self.writes.iter().all(|&(r, _)| r.is_exec())
    }

    pub fn srcs(&self) -> &[Operand] {
        match &self.fields {
            Fields::Valu(v) => v.src.as_slice(),
            Fields::Sop { src, .. } => src.as_slice(),
            _ => &[],
        }
    }

    pub fn copied_words(&self) -> Option<Vec<(Value, Option<Value>)>> {
        let Fields::Valu(val) = &self.fields else {
            return None;
        };
        if self.name != "v_lshrrev_b64" || val.src.len() < 2 || const_u32(&val.src[0]) != Some(0) {
            return None;
        }
        let (base, dwords, scalar) = match val.src[1] {
            Operand::Vector { reg, dwords } => (reg, dwords, false),
            Operand::Scalar { code, dwords } => (code, dwords, true),
            _ => (0, 0, false),
        };
        let words = self.writes.iter().enumerate().map(|(word, &(_, w))| {
            let source = (word < usize::from(dwords)).then(|| {
                let r = (usize::from(base) + word) as u8;
                if scalar { Reg::S(r) } else { Reg::V(r) }
            });
            (w, source.and_then(|r| self.read(r)))
        });
        Some(words.collect())
    }
}

#[derive(Debug, Clone)]
pub(super) struct SsaPhi {
    pub reg: Reg,
    pub value: Value,
    pub args: Vec<Value>,
}

#[derive(Debug, Clone)]
pub(super) struct SsaBlock {
    pub preds: Vec<usize>,
    pub succs: Vec<usize>,
    pub phis: Vec<SsaPhi>,
    pub insts: Vec<SsaInst>,
    pub term: Terminator,
}

pub(super) struct SsaProg {
    pub wave64: bool,
    pub blocks: Vec<SsaBlock>,
    pub val_reg: Vec<Reg>,
    pub rpo: Vec<usize>,
    pub rpo_order: Vec<usize>,
    pub idom: Vec<usize>,
    pub dom_tin: Vec<u32>,
    pub dom_tout: Vec<u32>,
    pub def_inst: HashMap<Value, Site>,
    pub def_phi: HashMap<Value, (usize, usize)>,
    pub def_block: HashMap<Value, usize>,
    pub inst_uses: HashMap<Value, Vec<Site>>,
    pub old_dst_uses: HashMap<Value, Vec<Site>>,
    pub phi_uses: HashMap<Value, Vec<(usize, usize)>>,
}

pub(super) fn const_u32(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Literal(k) => Some(k),
        Operand::Const(c @ 128..=192) => Some(u32::from(c - 128)),
        Operand::Const(c @ 193..=208) => Some((-(i32::from(c - 192))) as u32),
        Operand::Const(240) => Some(0.5f32.to_bits()),
        Operand::Const(241) => Some((-0.5f32).to_bits()),
        Operand::Const(242) => Some(1.0f32.to_bits()),
        Operand::Const(243) => Some((-1.0f32).to_bits()),
        Operand::Const(244) => Some(2.0f32.to_bits()),
        Operand::Const(245) => Some((-2.0f32).to_bits()),
        Operand::Const(246) => Some(4.0f32.to_bits()),
        Operand::Const(247) => Some((-4.0f32).to_bits()),
        Operand::Const(248) => Some(0x3E22_F983),
        Operand::Scalar { code, .. } if code == NULL => Some(0),
        _ => None,
    }
}

pub(super) fn read_op_word(inst: &SsaInst, op: &Operand, word: u8) -> Option<Value> {
    match *op {
        Operand::Scalar { code, .. } if code != NULL => inst.read(Reg::S(code.saturating_add(word))),
        Operand::Vector { reg, .. } => inst.read(Reg::V(reg.saturating_add(word))),
        _ => None,
    }
}

pub(super) fn read_op(inst: &SsaInst, op: &Operand) -> Option<Value> {
    read_op_word(inst, op, 0)
}

pub(super) fn other_than<'a>(inst: &SsaInst, srcs: &'a [Operand], v: Value) -> Option<&'a Operand> {
    match srcs {
        [a, b, ..] if read_op(inst, a) == Some(v) => Some(b),
        [a, b, ..] if read_op(inst, b) == Some(v) => Some(a),
        _ => None,
    }
}

pub(super) fn beside(srcs: &[Operand], k: u32) -> Option<&Operand> {
    match srcs {
        [a, b, ..] if const_u32(a) == Some(k) => Some(b),
        [a, b, ..] if const_u32(b) == Some(k) => Some(a),
        _ => None,
    }
}

pub(super) fn mov_source(inst: &SsaInst) -> Option<Value> {
    match (inst.name(), &inst.fields) {
        ("v_mov_b32", Fields::Valu(val)) if val.src.len() == 1 => read_op(inst, &val.src[0]),
        ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => read_op(inst, &src[0]),
        _ => None,
    }
}

pub(super) fn primary_write(inst: &SsaInst) -> Option<Value> {
    match &inst.fields {
        Fields::Valu(v) => match v.dst {
            Some(Operand::Vector { reg, .. }) => inst.write(Reg::V(reg)),
            Some(Operand::Scalar { code, .. }) if code != NULL => inst.write(Reg::S(code)),
            _ => None,
        },
        Fields::Sop { dst, .. } => match dst {
            Some(Operand::Scalar { code, .. }) if *code != NULL => inst.write(Reg::S(*code)),
            _ => None,
        },
        Fields::Flat {
            dst: Some(Operand::Vector { reg, .. }),
            ..
        } => inst.write(Reg::V(*reg)),
        Fields::Smem {
            data: Some(Operand::Scalar { code, .. }),
            ..
        } if !inst.name.contains("store") && *code != NULL => inst.write(Reg::S(*code)),
        Fields::Ds {
            dst: Some(Operand::Vector { reg, .. }),
            ..
        } => inst.write(Reg::V(*reg)),
        _ => None,
    }
}

const READ_MODIFY_WRITE: &[&str] = &[
    "atomic", "wrxchg", "inc_rtn", "dec_rtn", "movrel", "swaprel",
];
const SCALAR_DST_READERS: &[&str] = &["s_cmovk_", "s_addk_", "s_mulk_"];
const SCC_READERS: &[&str] = &["s_cselect_", "s_cmovk_", "s_addc_", "s_subb_"];
const SCC_WRITERS: &[&str] = &[
    "s_cmp_",
    "s_bitcmp",
    "s_and_",
    "s_or_",
    "s_xor_",
    "s_andn2_",
    "s_orn2_",
    "s_nand_",
    "s_nor_",
    "s_xnor_",
    "s_not_",
    "s_add_",
    "s_sub_",
    "s_addc_",
    "s_subb_",
    "s_lshl_",
    "s_lshr_",
    "s_ashr_",
    "s_bfe_",
    "s_min_",
    "s_max_",
    "s_abs_",
    "s_wqm_",
    "s_quadmask_",
    "s_bcnt",
];

fn starts_with_any(name: &str, prefixes: &[&str]) -> bool {
    prefixes.iter().any(|p| name.starts_with(p))
}

fn inst_rw(fields: &Fields, name: &str, wave64: bool) -> (Vec<Reg>, Vec<Reg>) {
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    let push = |dst: &mut Vec<Reg>, r: Reg| {
        if !dst.contains(&r) {
            dst.push(r);
        }
    };
    let push_pair = |dst: &mut Vec<Reg>, code: u8| {
        push(dst, Reg::S(code));
        if wave64 {
            push(dst, Reg::S(code + 1));
        }
    };
    let push_op = |dst: &mut Vec<Reg>, op: &Operand| match *op {
        Operand::Scalar { code, dwords } if code != NULL => {
            for k in 0..dwords {
                let c = code.saturating_add(k);
                if c < 128 && (wave64 || (c != EXEC + 1 && c != VCC + 1)) {
                    push(dst, Reg::S(c));
                }
            }
        }
        Operand::Vector { reg, dwords } => {
            for k in 0..dwords {
                push(dst, Reg::V(reg.saturating_add(k)));
            }
        }
        Operand::Const(251) => push_pair(dst, VCC),
        Operand::Const(252) => push_pair(dst, EXEC),
        Operand::Const(253) => push(dst, Reg::Scc),
        _ => {}
    };

    let rmw = matches!(
        name,
        "v_fmac_f32"
            | "v_mac_f32"
            | "v_fmac_f16"
            | "v_dot2c_f32_f16"
            | "v_dot4c_i32_i8"
            | "v_writelane_b32"
    ) || READ_MODIFY_WRITE.iter().any(|part| name.contains(part));

    match fields {
        Fields::Valu(v) => {
            for s in &v.src {
                push_op(&mut reads, s);
            }
            // A `v_cmpx` writes exec alone (below), whatever destination it names.
            if let Some(d) = v.dst.as_ref().filter(|_| !name.starts_with("v_cmpx_")) {
                if rmw {
                    push_op(&mut reads, d);
                }
                push_op(&mut writes, d);
            }
            if let Some(c) = &v.carry {
                push_op(&mut writes, c);
            }
            if name.starts_with("v_cmpx_") {
                push_pair(&mut reads, EXEC);
                push_pair(&mut writes, EXEC);
            }
        }
        Fields::Sop { dst, src, .. } => {
            for s in src {
                push_op(&mut reads, s);
            }
            if let Some(d) = dst {
                if starts_with_any(name, SCALAR_DST_READERS) {
                    push_op(&mut reads, d);
                }
                push_op(&mut writes, d);
            }
            if name.contains("saveexec") || name.contains("wrexec") {
                push_pair(&mut reads, EXEC);
                push_pair(&mut writes, EXEC);
                push(&mut writes, Reg::Scc);
            }
            if starts_with_any(name, SCC_READERS) {
                push(&mut reads, Reg::Scc);
            }
            if starts_with_any(name, SCC_WRITERS) {
                push(&mut writes, Reg::Scc);
            }
        }
        Fields::Smem {
            data,
            base,
            soffset,
            cache,
            ..
        } => {
            push_op(&mut reads, base);
            push_op(&mut reads, soffset);
            if let Some(d) = data {
                if name.contains("store") || name.contains("atomic") {
                    push_op(&mut reads, d);
                    if name.contains("atomic") && cache.glc {
                        push_op(&mut writes, d);
                    }
                } else {
                    push_op(&mut writes, d);
                }
            }
        }
        Fields::Flat {
            dst,
            addr,
            data,
            saddr,
            ..
        } => {
            if let Some(a) = addr {
                push_op(&mut reads, a);
            }
            if let Some(sa) = saddr {
                push_op(&mut reads, sa);
            }
            if let Some(d) = data {
                push_op(&mut reads, d);
            }
            if let Some(d) = dst {
                push_op(&mut writes, d);
            }
        }
        Fields::Buffer {
            data,
            addr,
            rsrc,
            soffset,
            cache,
            ..
        } => {
            push_op(&mut reads, addr);
            push_op(&mut reads, rsrc);
            push_op(&mut reads, soffset);
            if let Some(d) = data {
                if name.contains("store") {
                    push_op(&mut reads, d);
                } else if name.contains("atomic") {
                    push_op(&mut reads, d);
                    if cache.glc {
                        push_op(&mut writes, d);
                    }
                } else {
                    push_op(&mut writes, d);
                }
            }
        }
        Fields::Image {
            data,
            addr,
            rsrc,
            sampler,
            cache,
            ..
        } => {
            for a in addr {
                push_op(&mut reads, a);
            }
            push_op(&mut reads, rsrc);
            if let Some(s) = sampler {
                push_op(&mut reads, s);
            }
            if name.contains("store") {
                push_op(&mut reads, data);
            } else if name.contains("atomic") {
                push_op(&mut reads, data);
                if cache.glc {
                    push_op(&mut writes, data);
                }
            } else {
                push_op(&mut writes, data);
            }
        }
        Fields::Ds {
            dst, addr, data, ..
        } => {
            if let Some(a) = addr {
                push_op(&mut reads, a);
            }
            for d in data {
                push_op(&mut reads, d);
            }
            if let Some(d) = dst {
                push_op(&mut writes, d);
            }
        }
        Fields::Vintrp { dst, src, .. } => {
            push_op(&mut reads, src);
            push_op(&mut writes, dst);
        }
        Fields::Exp { src, .. } => {
            for s in src.iter().flatten() {
                push_op(&mut reads, s);
            }
        }
        Fields::Sopp { .. } => {
            if matches!(name, "s_cbranch_scc0" | "s_cbranch_scc1") {
                push(&mut reads, Reg::Scc);
            } else if matches!(name, "s_cbranch_vccz" | "s_cbranch_vccnz") {
                push_pair(&mut reads, VCC);
            } else if matches!(name, "s_cbranch_execz" | "s_cbranch_execnz") {
                push_pair(&mut reads, EXEC);
            }
        }
    }
    (reads, writes)
}

impl SsaProg {
    pub fn build(cfg: &Cfg, wave64: bool) -> Self {
        let n = cfg.blocks.len();
        let succs: Vec<Vec<usize>> = (0..n).map(|b| cfg.successors(b)).collect();

        let mut post = Vec::with_capacity(n);
        let mut seen = vec![false; n];
        if n > 0 {
            let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
            seen[0] = true;
            while let Some(&mut (b, ref mut i)) = stack.last_mut() {
                if let Some(&s) = succs[b].get(*i) {
                    *i += 1;
                    if s < n && !seen[s] {
                        seen[s] = true;
                        stack.push((s, 0));
                    }
                } else {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        let rpo_order: Vec<usize> = post.into_iter().rev().collect();
        let mut rpo = vec![usize::MAX; n];
        for (idx, &b) in rpo_order.iter().enumerate() {
            rpo[b] = idx;
        }

        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &b in &rpo_order {
            for &s in &succs[b] {
                if s < n && !preds[s].contains(&b) {
                    preds[s].push(b);
                }
            }
        }

        let mut idom = vec![usize::MAX; n];
        if n > 0 {
            idom[0] = 0;
        }
        let intersect = |idom: &[usize], mut a: usize, mut b: usize| {
            while a != b {
                while rpo[a] > rpo[b] {
                    a = idom[a];
                }
                while rpo[b] > rpo[a] {
                    b = idom[b];
                }
            }
            a
        };
        loop {
            let mut changed = false;
            for &b in rpo_order.iter().skip(1) {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    new = if new == usize::MAX {
                        p
                    } else {
                        intersect(&idom, p, new)
                    };
                }
                if new != idom[b] {
                    idom[b] = new;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        let mut dom_children: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &b in &rpo_order {
            let d = idom[b];
            if d != b && d < n {
                dom_children[d].push(b);
            }
        }
        let mut dom_tin = vec![u32::MAX; n];
        let mut dom_tout = vec![0u32; n];
        if let Some(&root) = rpo_order.first() {
            let mut timer = 0u32;
            let mut stack = vec![(root, 0usize)];
            dom_tin[root] = timer;
            timer += 1;
            while let Some((u, ci)) = stack.last_mut() {
                let u = *u;
                if *ci < dom_children[u].len() {
                    let c = dom_children[u][*ci];
                    *ci += 1;
                    dom_tin[c] = timer;
                    timer += 1;
                    stack.push((c, 0));
                } else {
                    dom_tout[u] = timer;
                    stack.pop();
                }
            }
        }

        let mut df: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &b in &rpo_order {
            if preds[b].len() >= 2 {
                for &p in &preds[b] {
                    let mut runner = p;
                    while runner != idom[b] && runner != usize::MAX {
                        if !df[runner].contains(&b) {
                            df[runner].push(b);
                        }
                        if runner == idom[runner] {
                            break;
                        }
                        runner = idom[runner];
                    }
                }
            }
        }

        /// An instruction's offset, name, fields, reads and writes.
        type RawInst = (usize, &'static str, Fields, Vec<Reg>, Vec<Reg>);
        let mut raw_insts: Vec<Vec<RawInst>> =
            vec![Vec::new(); n];
        let mut def_blocks: BTreeMap<Reg, Vec<usize>> = BTreeMap::new();
        let mut all_regs: HashSet<Reg> = HashSet::new();

        for &b in &rpo_order {
            let mut blk_defs = HashSet::new();
            for inst in &cfg.blocks[b].insts {
                let name = inst.name().unwrap_or("");
                let fields = inst.fields(wave64);
                let (reads, writes) = inst_rw(&fields, name, wave64);
                for &r in &reads {
                    all_regs.insert(r);
                }
                for &r in &writes {
                    all_regs.insert(r);
                    blk_defs.insert(r);
                }
                raw_insts[b].push((inst.offset, name, fields, reads, writes));
            }
            for r in blk_defs {
                def_blocks.entry(r).or_default().push(b);
            }
        }

        let mut phi_regs: Vec<Vec<Reg>> = vec![Vec::new(); n];
        for (reg, defs) in &def_blocks {
            let mut has_phi = HashSet::new();
            let mut work = defs.clone();
            let mut in_work: HashSet<usize> = defs.iter().copied().collect();
            while let Some(b) = work.pop() {
                for &y in &df[b] {
                    if has_phi.insert(y) {
                        phi_regs[y].push(*reg);
                        if in_work.insert(y) {
                            work.push(y);
                        }
                    }
                }
            }
        }
        for pr in &mut phi_regs {
            pr.sort_unstable();
        }

        let mut val_reg: Vec<Reg> = Vec::new();
        let mut new_val = |reg: Reg| -> Value {
            let v = Value(val_reg.len() as u32);
            val_reg.push(reg);
            v
        };

        let mut stacks: HashMap<Reg, Vec<Value>> = HashMap::new();
        let mut sorted_regs: Vec<Reg> = all_regs.into_iter().collect();
        sorted_regs.sort_unstable();
        for reg in sorted_regs {
            let init = new_val(reg);
            stacks.insert(reg, vec![init]);
        }

        let mut blocks: Vec<SsaBlock> = (0..n)
            .map(|b| SsaBlock {
                preds: preds[b].clone(),
                succs: succs[b].clone(),
                phis: Vec::new(),
                insts: Vec::new(),
                term: cfg.blocks[b].term.clone(),
            })
            .collect();

        for &b in &rpo_order {
            let np = blocks[b].preds.len();
            for &reg in &phi_regs[b] {
                let v = new_val(reg);
                blocks[b].phis.push(SsaPhi {
                    reg,
                    value: v,
                    args: vec![Value(u32::MAX); np],
                });
            }
        }

        if let Some(&root) = rpo_order.first() {
            let mut dfs: Vec<(usize, usize, Vec<Reg>)> = Vec::new();
            let mut entered = vec![false; n];
            dfs.push((root, 0, Vec::new()));

            while let Some((b, ci, pushed)) = dfs.last_mut() {
                let b = *b;
                if !entered[b] {
                    entered[b] = true;
                    for phi in &blocks[b].phis {
                        stacks.entry(phi.reg).or_default().push(phi.value);
                        pushed.push(phi.reg);
                    }
                    let mut out_insts = Vec::with_capacity(raw_insts[b].len());
                    for (offset, name, fields, r_regs, w_regs) in std::mem::take(&mut raw_insts[b]) {
                        let reads: Vec<(Reg, Value)> = r_regs
                            .iter()
                            .filter_map(|&r| stacks.get(&r).and_then(|s| s.last().copied()).map(|v| (r, v)))
                            .collect();
                        let old_dsts: Vec<(Reg, Value)> = w_regs
                            .iter()
                            .filter(|r| matches!(r, Reg::V(_)))
                            .filter_map(|&r| stacks.get(&r).and_then(|s| s.last().copied()).map(|v| (r, v)))
                            .collect();
                        let mut writes = Vec::with_capacity(w_regs.len());
                        for &r in &w_regs {
                            let v = new_val(r);
                            stacks.entry(r).or_default().push(v);
                            pushed.push(r);
                            writes.push((r, v));
                        }
                        out_insts.push(SsaInst {
                            offset,
                            name,
                            fields,
                            reads,
                            old_dsts,
                            writes,
                        });
                    }
                    blocks[b].insts = out_insts;

                    let b_succs = blocks[b].succs.clone();
                    for s in b_succs {
                        if let Some(pos) = blocks[s].preds.iter().position(|&p| p == b) {
                            for phi in &mut blocks[s].phis {
                                if let Some(&top) = stacks.get(&phi.reg).and_then(|st| st.last()) {
                                    phi.args[pos] = top;
                                }
                            }
                        }
                    }
                }

                if *ci < dom_children[b].len() {
                    let c = dom_children[b][*ci];
                    *ci += 1;
                    dfs.push((c, 0, Vec::new()));
                } else {
                    for r in pushed.drain(..).rev() {
                        if let Some(st) = stacks.get_mut(&r) {
                            st.pop();
                        }
                    }
                    dfs.pop();
                }
            }
        }

        let mut def_inst = HashMap::new();
        let mut def_phi = HashMap::new();
        let mut def_block = HashMap::new();
        let mut inst_uses: HashMap<Value, Vec<Site>> = HashMap::new();
        let mut old_dst_uses: HashMap<Value, Vec<Site>> = HashMap::new();
        let mut phi_uses: HashMap<Value, Vec<(usize, usize)>> = HashMap::new();

        for &b in &rpo_order {
            for (pi, phi) in blocks[b].phis.iter().enumerate() {
                def_phi.insert(phi.value, (b, pi));
                def_block.insert(phi.value, b);
                for &arg in &phi.args {
                    if arg.0 != u32::MAX {
                        phi_uses.entry(arg).or_default().push((b, pi));
                    }
                }
            }
            for (ii, inst) in blocks[b].insts.iter().enumerate() {
                for &(_, w) in &inst.writes {
                    def_inst.insert(w, (b, ii));
                    def_block.insert(w, b);
                }
                for &(_, r) in &inst.reads {
                    inst_uses.entry(r).or_default().push((b, ii));
                }
                for &(_, o) in &inst.old_dsts {
                    old_dst_uses.entry(o).or_default().push((b, ii));
                }
            }
        }

        Self {
            wave64,
            blocks,
            val_reg,
            rpo,
            rpo_order,
            idom,
            dom_tin,
            dom_tout,
            def_inst,
            def_phi,
            def_block,
            inst_uses,
            old_dst_uses,
            phi_uses,
        }
    }

    #[inline]
    pub fn val_reg(&self, v: Value) -> Reg {
        self.val_reg[v.0 as usize]
    }

    #[inline]
    pub fn dominates(&self, a: usize, b: usize) -> bool {
        let ta = self.dom_tin.get(a).copied().unwrap_or(u32::MAX);
        let tb = self.dom_tin.get(b).copied().unwrap_or(u32::MAX);
        ta != u32::MAX && tb != u32::MAX && ta <= tb && self.dom_tout[b] <= self.dom_tout[a]
    }

    #[inline]
    pub fn inst(&self, site: Site) -> &SsaInst {
        &self.blocks[site.0].insts[site.1]
    }

    pub fn const_operand(&self, inst: &SsaInst, op: &Operand) -> Option<u32> {
        const_u32(op).or_else(|| read_op(inst, op).and_then(|x| self.const_val(x)))
    }

    pub fn defined_in(&self, v: Value, blocks: &HashSet<usize>) -> bool {
        self.def_block.get(&v).is_some_and(|b| blocks.contains(b))
    }

    pub fn sorted_regs<'v>(&self, vals: impl IntoIterator<Item = &'v Value>) -> Vec<Reg> {
        vals.into_iter()
            .map(|&v| self.val_reg(v))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    pub fn forward_closure(
        &self,
        seeds: impl IntoIterator<Item = Value>,
        copy: impl Fn(Site, Value) -> Option<Value>,
        through_phi: impl Fn(usize) -> bool,
    ) -> HashSet<Value> {
        let mut set = HashSet::new();
        let mut work = Vec::new();
        for v in seeds {
            if set.insert(v) {
                work.push(v);
            }
        }
        while let Some(v) = work.pop() {
            for &u in self.inst_uses.get(&v).into_iter().flatten() {
                if let Some(w) = copy(u, v)
                    && set.insert(w)
                {
                    work.push(w);
                }
            }
            for &(pb, pi) in self.phi_uses.get(&v).into_iter().flatten() {
                let pv = self.blocks[pb].phis[pi].value;
                if through_phi(pb) && set.insert(pv) {
                    work.push(pv);
                }
            }
        }
        set
    }

    pub fn natural_loop(&self, h: usize) -> Option<HashSet<usize>> {
        let mut back_edges = Vec::new();
        for &pred in &self.blocks[h].preds {
            if self.dominates(h, pred) {
                back_edges.push(pred);
            }
        }
        if back_edges.is_empty() {
            return None;
        }
        let mut body = HashSet::new();
        body.insert(h);
        let mut work = Vec::new();
        for u in back_edges {
            if body.insert(u) {
                work.push(u);
            }
        }
        while let Some(b) = work.pop() {
            for &pred in &self.blocks[b].preds {
                if body.insert(pred) {
                    work.push(pred);
                }
            }
        }
        Some(body)
    }

    pub fn innermost_loop_containing(&self, target_block: usize) -> Option<(usize, HashSet<usize>)> {
        if self.rpo.get(target_block).copied().unwrap_or(usize::MAX) == usize::MAX {
            return None;
        }
        let mut best: Option<(usize, HashSet<usize>)> = None;
        let mut h = target_block;
        loop {
            if let Some(body) = self.natural_loop(h)
                && body.contains(&target_block)
            {
                let better = best
                    .as_ref()
                    .is_none_or(|(_, prev)| body.len() < prev.len());
                if better {
                    best = Some((h, body));
                }
            }
            let next = self.idom[h];
            if next == h || next == usize::MAX {
                break;
            }
            h = next;
        }
        best
    }

    pub fn strip_mov(&self, mut v: Value) -> Value {
        for _ in 0..16 {
            let Some(&site) = self.def_inst.get(&v) else {
                break;
            };
            let inst = self.inst(site);
            let next = mov_source(inst).or_else(|| {
                inst.copied_words()
                    .and_then(|words| words.into_iter().find(|&(w, _)| w == v))
                    .and_then(|(_, source)| source)
            });
            match next {
                Some(n) if n != v => v = n,
                _ => break,
            }
        }
        v
    }

    pub fn const_val(&self, v: Value) -> Option<u32> {
        let v = self.strip_mov(v);
        let site = *self.def_inst.get(&v)?;
        let inst = self.inst(site);
        match (inst.name(), &inst.fields) {
            ("v_mov_b32", Fields::Valu(val)) if val.src.len() == 1 => const_u32(&val.src[0]),
            ("s_mov_b32", Fields::Sop { src, .. }) if src.len() == 1 => const_u32(&src[0]),
            ("s_movk_i32", Fields::Sop { imm: Some(imm), .. }) => Some((*imm as i16 as i32) as u32),
            ("s_brev_b32", Fields::Sop { src, .. }) if src.len() == 1 => {
                const_u32(&src[0]).map(u32::reverse_bits)
            }
            _ => None,
        }
    }

    pub fn trace_to_header_phi(
        &self,
        start: Value,
        header: usize,
        loop_blocks: &HashSet<usize>,
    ) -> Option<Value> {
        let mut visited = HashSet::new();
        let mut work = vec![start];
        while let Some(v) = work.pop() {
            if !visited.insert(v) || visited.len() > 64 {
                continue;
            }
            if let Some(&(b, pi)) = self.def_phi.get(&v) {
                if b == header {
                    return Some(v);
                }
                if loop_blocks.contains(&b) {
                    let blk = &self.blocks[b];
                    let phi = &blk.phis[pi];
                    for (&pred, &arg) in blk.preds.iter().zip(&phi.args) {
                        if self.rpo[pred] < self.rpo[b] && arg.0 != u32::MAX {
                            work.push(arg);
                        }
                    }
                }
                continue;
            }
            let Some(&site) = self.def_inst.get(&v) else {
                continue;
            };
            if !loop_blocks.contains(&site.0) {
                continue;
            }
            let inst = self.inst(site);
            if let Some(a) = mov_source(inst) {
                work.push(a);
            } else if inst.name() == "v_cndmask_b32"
                && let Fields::Valu(val) = &inst.fields
                && val.src.len() >= 2
            {
                if let Some(b) = read_op(inst, &val.src[1]) {
                    work.push(b);
                }
                if let Some(a) = read_op(inst, &val.src[0]) {
                    work.push(a);
                }
            }
        }
        None
    }

    pub fn trace_ray_input(
        &self,
        v: Value,
        header: usize,
        loop_blocks: &HashSet<usize>,
    ) -> Option<(Value, bool)> {
        if let Some(hp) = self.trace_to_header_phi(v, header, loop_blocks) {
            return Some((hp, true));
        }
        let s = self.strip_mov(v);
        if !self.def_block.get(&s).is_some_and(|b| loop_blocks.contains(b)) {
            return Some((s, false));
        }
        None
    }

    pub fn header_phi_entry_val(&self, phi_val: Value, loop_blocks: &HashSet<usize>) -> Option<Value> {
        let &(b, pi) = self.def_phi.get(&phi_val)?;
        let block = &self.blocks[b];
        let phi = &block.phis[pi];
        let mut entry = None;
        for (&pred, &arg) in block.preds.iter().zip(&phi.args) {
            if !loop_blocks.contains(&pred) && arg.0 != u32::MAX {
                match entry {
                    None => entry = Some(arg),
                    Some(prev) if prev == arg => {}
                    Some(_) => return Some(phi_val),
                }
            }
        }
        entry
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum Atom {
    Lane(Value),
    Phi(Value),
    Opaque(Value),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct Bool(pub u32);

impl Bool {
    pub const FALSE: Self = Self(0);
    pub const TRUE: Self = Self(1);
}

pub(super) type Meets = HashMap<Vec<(Bool, bool)>, bool>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Join {
    And,
    Or,
}

#[derive(Default)]
pub(super) struct Bdd {
    nodes: Vec<(Atom, Bool, Bool)>,
    unique: HashMap<(Atom, Bool, Bool), Bool>,
    not_cache: HashMap<Bool, Bool>,
    joins: HashMap<(Join, Bool, Bool), Bool>,
}

impl Bdd {
    pub fn atom(&mut self, a: Atom) -> Bool {
        self.mk(a, Bool::FALSE, Bool::TRUE)
    }

    pub fn node(&self, b: Bool) -> Option<(Atom, Bool, Bool)> {
        if b.0 < 2 {
            None
        } else {
            self.nodes.get((b.0 - 2) as usize).copied()
        }
    }

    fn mk(&mut self, a: Atom, lo: Bool, hi: Bool) -> Bool {
        if lo == hi {
            return lo;
        }
        if let Some(&id) = self.unique.get(&(a, lo, hi)) {
            return id;
        }
        let id = Bool((self.nodes.len() + 2) as u32);
        self.nodes.push((a, lo, hi));
        self.unique.insert((a, lo, hi), id);
        id
    }

    pub fn not(&mut self, x: Bool) -> Bool {
        if x == Bool::FALSE {
            return Bool::TRUE;
        }
        if x == Bool::TRUE {
            return Bool::FALSE;
        }
        if let Some(&r) = self.not_cache.get(&x) {
            return r;
        }
        let (a, lo, hi) = self.nodes[(x.0 - 2) as usize];
        let nlo = self.not(lo);
        let nhi = self.not(hi);
        let r = self.mk(a, nlo, nhi);
        self.not_cache.insert(x, r);
        r
    }

    pub fn and(&mut self, x: Bool, y: Bool) -> Bool {
        self.join(Join::And, x, y)
    }

    pub fn or(&mut self, x: Bool, y: Bool) -> Bool {
        self.join(Join::Or, x, y)
    }

    fn join(&mut self, op: Join, x: Bool, y: Bool) -> Bool {
        let (absorbing, identity) = match op {
            Join::And => (Bool::FALSE, Bool::TRUE),
            Join::Or => (Bool::TRUE, Bool::FALSE),
        };
        if x == absorbing || y == absorbing {
            return absorbing;
        }
        if x == identity {
            return y;
        }
        if y == identity || x == y {
            return x;
        }
        let key = if x < y { (op, x, y) } else { (op, y, x) };
        if let Some(&r) = self.joins.get(&key) {
            return r;
        }
        if self.nodes.len() > 262_144 {
            return match op {
                Join::And => x,
                Join::Or => Bool::TRUE,
            };
        }
        let (ax, lox, hix) = self.nodes[(x.0 - 2) as usize];
        let (ay, loy, hiy) = self.nodes[(y.0 - 2) as usize];
        let r = match ax.cmp(&ay) {
            std::cmp::Ordering::Equal => {
                let lo = self.join(op, lox, loy);
                let hi = self.join(op, hix, hiy);
                self.mk(ax, lo, hi)
            }
            std::cmp::Ordering::Less => {
                let lo = self.join(op, lox, y);
                let hi = self.join(op, hix, y);
                self.mk(ax, lo, hi)
            }
            std::cmp::Ordering::Greater => {
                let lo = self.join(op, x, loy);
                let hi = self.join(op, x, hiy);
                self.mk(ay, lo, hi)
            }
        };
        self.joins.insert(key, r);
        r
    }

    pub fn xor(&mut self, x: Bool, y: Bool) -> Bool {
        let ny = self.not(y);
        let a = self.and(x, ny);
        let nx = self.not(x);
        let b = self.and(nx, y);
        self.or(a, b)
    }

    pub fn andn2(&mut self, x: Bool, y: Bool) -> Bool {
        let ny = self.not(y);
        self.and(x, ny)
    }

    pub fn sat_cached(&self, lits: &[(Bool, bool)], memo: &mut Meets) -> bool {
        let mut budget = 4096usize;
        fn go(
            bdd: &Bdd,
            raw: &[(Bool, bool)],
            memo: &mut Meets,
            budget: &mut usize,
        ) -> bool {
            let mut norm: Vec<(Bool, bool)> = Vec::with_capacity(raw.len());
            for &(b, want) in raw {
                if b == Bool::FALSE {
                    if want {
                        return false;
                    }
                    continue;
                }
                if b == Bool::TRUE {
                    if !want {
                        return false;
                    }
                    continue;
                }
                norm.push((b, want));
            }
            if norm.is_empty() {
                return true;
            }
            norm.sort_unstable();
            norm.dedup();
            for w in norm.windows(2) {
                if w[0].0 == w[1].0 {
                    return false;
                }
            }
            if norm.len() == 1 {
                return true;
            }
            if let Some(&r) = memo.get(&norm) {
                return r;
            }
            if *budget == 0 {
                return true;
            }
            *budget -= 1;
            let min_atom = norm
                .iter()
                .map(|&(b, _)| bdd.nodes[(b.0 - 2) as usize].0)
                .min()
                .unwrap();
            let mut lo_lits = Vec::with_capacity(norm.len());
            let mut hi_lits = Vec::with_capacity(norm.len());
            for &(b, want) in &norm {
                let (a, lo, hi) = bdd.nodes[(b.0 - 2) as usize];
                if a == min_atom {
                    lo_lits.push((lo, want));
                    hi_lits.push((hi, want));
                } else {
                    lo_lits.push((b, want));
                    hi_lits.push((b, want));
                }
            }
            let r = go(bdd, &lo_lits, memo, budget) || go(bdd, &hi_lits, memo, budget);
            if memo.len() < 65_536 {
                memo.insert(norm, r);
            }
            r
        }
        go(self, lits, memo, &mut budget)
    }

    pub fn sat_under_atoms(&self, b: Bool, want: bool, fixed: &HashMap<Atom, bool>) -> bool {
        let mut memo: HashMap<Bool, bool> = HashMap::new();
        fn rec(
            bdd: &Bdd,
            cur: Bool,
            want: bool,
            fixed: &HashMap<Atom, bool>,
            memo: &mut HashMap<Bool, bool>,
        ) -> bool {
            if cur == Bool::FALSE {
                return !want;
            }
            if cur == Bool::TRUE {
                return want;
            }
            if let Some(&r) = memo.get(&cur) {
                return r;
            }
            let (a, lo, hi) = bdd.nodes[(cur.0 - 2) as usize];
            let r = match fixed.get(&a) {
                Some(&true) => rec(bdd, hi, want, fixed, memo),
                Some(&false) => rec(bdd, lo, want, fixed, memo),
                None => rec(bdd, lo, want, fixed, memo) || rec(bdd, hi, want, fixed, memo),
            };
            memo.insert(cur, r);
            r
        }
        rec(self, b, want, fixed, &mut memo)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MaskOp {
    And,
    Or,
    Xor,
    Andn2,
    Orn2,
}

impl MaskOp {
    fn binary(base: &str) -> Option<Self> {
        match base {
            "s_and" => Some(Self::And),
            "s_or" => Some(Self::Or),
            "s_xor" => Some(Self::Xor),
            "s_andn2" => Some(Self::Andn2),
            "s_orn2" => Some(Self::Orn2),
            _ => None,
        }
    }

    fn saveexec(base: &str) -> Option<Self> {
        match base {
            "s_and_saveexec" => Some(Self::And),
            "s_or_saveexec" => Some(Self::Or),
            "s_xor_saveexec" => Some(Self::Xor),
            "s_andn2_saveexec" => Some(Self::Andn2),
            _ => None,
        }
    }

    fn apply(self, bdd: &mut Bdd, a: Bool, b: Bool) -> Bool {
        match self {
            Self::And => bdd.and(a, b),
            Self::Or => bdd.or(a, b),
            Self::Xor => bdd.xor(a, b),
            Self::Andn2 => bdd.andn2(a, b),
            Self::Orn2 => {
                let nb = bdd.not(b);
                bdd.or(a, nb)
            }
        }
    }
}

pub(super) struct ExecInfo {
    pub bdd: Bdd,
    pub reach: Vec<Bool>,
    pub out_exec: Vec<Bool>,
    pub guards: Vec<Vec<Option<Bool>>>,
    pub masks: HashMap<Value, Bool>,
    pub highs: HashMap<Value, Value>,
    pub phi_masks: HashMap<Value, Vec<Bool>>,
}

impl ExecInfo {
    pub fn analyze(ir: &SsaProg) -> Self {
        let n = ir.blocks.len();
        let mut bdd = Bdd::default();
        let mut reach = vec![Bool::TRUE; n];
        let mut guards: Vec<Vec<Option<Bool>>> = (0..n)
            .map(|b| vec![None; ir.blocks[b].insts.len()])
            .collect();
        let mut masks: HashMap<Value, Bool> = HashMap::new();
        let mut highs: HashMap<Value, Value> = HashMap::new();
        let mut phi_masks: HashMap<Value, Vec<Bool>> = HashMap::new();
        let mut out_exec = vec![Bool::TRUE; n];

        let wave64 = ir.wave64;
        let suffix = if wave64 { "_b64" } else { "_b32" };

        let lookup_mask = |bdd: &mut Bdd,
                           masks: &HashMap<Value, Bool>,
                           cur_exec: Bool,
                           inst: &SsaInst,
                           op: &Operand|
         -> Option<Bool> {
            match *op {
                Operand::Scalar { code, .. } if code == EXEC => Some(cur_exec),
                Operand::Scalar { code, .. } if code != NULL => {
                    let v = inst.read(Reg::S(code))?;
                    Some(masks.get(&v).copied().unwrap_or_else(|| bdd.atom(Atom::Opaque(v))))
                }
                Operand::Const(128) => Some(Bool::FALSE),
                Operand::Const(193) => Some(Bool::TRUE), // -1
                Operand::Literal(0) => Some(Bool::FALSE),
                Operand::Literal(u32::MAX) => Some(Bool::TRUE),
                _ => None,
            }
        };

        let record_mask_write = |masks: &mut HashMap<Value, Bool>,
                                 highs: &mut HashMap<Value, Value>,
                                 inst: &SsaInst,
                                 code: u8,
                                 b: Bool| {
            if let Some(lo) = inst.write(Reg::S(code)) {
                masks.insert(lo, b);
                if wave64 && let Some(hi) = inst.write(Reg::S(code.saturating_add(1))) {
                    highs.insert(hi, lo);
                }
            }
        };

        let is_zero_exec_edge = |p: usize, b: usize| -> bool {
            matches!(
                ir.blocks[p].term,
                Terminator::Branch {
                    cond_op: Cond::Op("s_cbranch_execz"),
                    taken,
                    not_taken,
                } if taken == b && not_taken != b
            ) || matches!(
                ir.blocks[p].term,
                Terminator::Branch {
                    cond_op: Cond::Op("s_cbranch_execnz"),
                    taken,
                    not_taken,
                } if not_taken == b && taken != b
            )
        };

        for &b in &ir.rpo_order {
            let blk = &ir.blocks[b];

            let mut cur_exec = if b == 0 {
                Bool::TRUE
            } else {
                let mut exec_phi_b = None;
                let is_loop_hdr = blk.preds.iter().any(|&p| ir.rpo[p] >= ir.rpo[b]);
                for phi in &blk.phis {
                    if phi.reg == Reg::S(EXEC) {
                        if is_loop_hdr {
                            let a = bdd.atom(Atom::Phi(phi.value));
                            masks.insert(phi.value, a);
                            exec_phi_b = Some(a);
                        } else {
                            let mut edge_bs = Vec::with_capacity(blk.preds.len());
                            let mut same = None;
                            let mut all_same = true;
                            for (&p, &arg) in blk.preds.iter().zip(&phi.args) {
                                let eb = masks
                                    .get(&arg)
                                    .copied()
                                    .unwrap_or(out_exec[p]);
                                let phi_eb = if is_zero_exec_edge(p, b) {
                                    Bool::FALSE
                                } else if eb == out_exec[p] && out_exec[p] != Bool::FALSE {
                                    Bool::TRUE
                                } else {
                                    eb
                                };
                                edge_bs.push(phi_eb);
                                match same {
                                    None => same = Some(eb),
                                    Some(prev) if prev != eb => all_same = false,
                                    _ => {}
                                }
                            }
                            let joined = if all_same {
                                same.unwrap_or(Bool::TRUE)
                            } else {
                                phi_masks.insert(phi.value, edge_bs);
                                bdd.atom(Atom::Phi(phi.value))
                            };
                            masks.insert(phi.value, joined);
                            exec_phi_b = Some(joined);
                        }
                    } else if matches!(phi.reg, Reg::S(c) if c != EXEC + 1) {
                        let any_mask = phi.args.iter().any(|a| masks.contains_key(a));
                        if any_mask {
                            if is_loop_hdr {
                                let a = bdd.atom(Atom::Phi(phi.value));
                                masks.insert(phi.value, a);
                            } else {
                                let edge_bs: Vec<Bool> = phi
                                    .args
                                    .iter()
                                    .map(|a| {
                                        masks
                                            .get(a)
                                            .copied()
                                            .unwrap_or_else(|| bdd.atom(Atom::Opaque(*a)))
                                    })
                                    .collect();
                                let all_same = edge_bs.windows(2).all(|w| w[0] == w[1]);
                                let joined = if all_same && !edge_bs.is_empty() {
                                    edge_bs[0]
                                } else {
                                    phi_masks.insert(phi.value, edge_bs);
                                    bdd.atom(Atom::Phi(phi.value))
                                };
                                masks.insert(phi.value, joined);
                            }
                        }
                    }
                }
                exec_phi_b.unwrap_or_else(|| {
                    if blk.preds.len() == 1 {
                        let p = blk.preds[0];
                        if is_zero_exec_edge(p, b) {
                            Bool::FALSE
                        } else {
                            out_exec[p]
                        }
                    } else {
                        out_exec[ir.idom[b]]
                    }
                })
            };
            reach[b] = cur_exec;

            for (ii, inst) in blk.insts.iter().enumerate() {
                if cur_exec != Bool::TRUE {
                    guards[b][ii] = Some(cur_exec);
                }
                let name = inst.name();
                if name.starts_with("v_cmp_") {
                    if let Fields::Valu(v) = &inst.fields
                        && let Some(Operand::Scalar { code, .. }) = v.dst
                        && code != NULL
                        && let Some(lo) = inst.write(Reg::S(code))
                    {
                        let atom = bdd.atom(Atom::Lane(lo));
                        let m = bdd.and(cur_exec, atom);
                        record_mask_write(&mut masks, &mut highs, inst, code, m);
                    }
                } else if name.starts_with("v_cmpx_") {
                    if let Some(lo) = inst.write(Reg::S(EXEC)) {
                        let atom = bdd.atom(Atom::Lane(lo));
                        cur_exec = bdd.and(cur_exec, atom);
                        record_mask_write(&mut masks, &mut highs, inst, EXEC, cur_exec);
                    }
                } else if let Fields::Sop {
                    dst: Some(Operand::Scalar { code: dst, .. }),
                    src,
                    ..
                } = &inst.fields
                {
                    let dst = *dst;
                    let base = name.strip_suffix(suffix).unwrap_or("");
                    let is_mask = dst == EXEC
                        || src.iter().any(|o| {
                            matches!(o, Operand::Scalar { code, .. }
                                if *code == EXEC || inst.read(Reg::S(*code)).is_some_and(|v| masks.contains_key(&v)))
                        });
                    if base == "s_mov" && src.len() == 1 {
                        if let Some(m) = lookup_mask(&mut bdd, &masks, cur_exec, inst, &src[0])
                            && is_mask
                        {
                            if dst == EXEC {
                                cur_exec = m;
                            }
                            record_mask_write(&mut masks, &mut highs, inst, dst, m);
                        }
                    } else if let Some(op) = MaskOp::binary(base)
                        && src.len() >= 2
                    {
                        if is_mask
                            && let (Some(a), Some(b_m)) = (
                                lookup_mask(&mut bdd, &masks, cur_exec, inst, &src[0]),
                                lookup_mask(&mut bdd, &masks, cur_exec, inst, &src[1]),
                            )
                        {
                            let m = op.apply(&mut bdd, a, b_m);
                            if dst == EXEC {
                                cur_exec = m;
                            }
                            record_mask_write(&mut masks, &mut highs, inst, dst, m);
                        }
                    } else if base == "s_not" && src.len() == 1 {
                        if is_mask
                            && let Some(a) = lookup_mask(&mut bdd, &masks, cur_exec, inst, &src[0])
                        {
                            let m = bdd.not(a);
                            if dst == EXEC {
                                cur_exec = m;
                            }
                            record_mask_write(&mut masks, &mut highs, inst, dst, m);
                        }
                    } else if let Some(op) = MaskOp::saveexec(base)
                        && src.len() == 1
                    {
                        let old = cur_exec;
                        record_mask_write(&mut masks, &mut highs, inst, dst, old);
                        if let Some(a) = lookup_mask(&mut bdd, &masks, cur_exec, inst, &src[0]) {
                            cur_exec = match op {
                                MaskOp::Andn2 => op.apply(&mut bdd, a, old),
                                _ => op.apply(&mut bdd, old, a),
                            };
                        }
                        record_mask_write(&mut masks, &mut highs, inst, EXEC, cur_exec);
                    } else if base == "s_andn2_wrexec" && src.len() == 1 {
                        let old = cur_exec;
                        if let Some(a) = lookup_mask(&mut bdd, &masks, cur_exec, inst, &src[0]) {
                            cur_exec = bdd.andn2(a, old);
                            record_mask_write(&mut masks, &mut highs, inst, dst, cur_exec);
                        }
                        record_mask_write(&mut masks, &mut highs, inst, EXEC, cur_exec);
                    } else if dst == EXEC
                        && let Some(ev) = inst.write(Reg::S(EXEC))
                    {
                        cur_exec = bdd.atom(Atom::Opaque(ev));
                        record_mask_write(&mut masks, &mut highs, inst, EXEC, cur_exec);
                    }
                }
            }
            out_exec[b] = cur_exec;
        }

        Self {
            bdd,
            reach,
            out_exec,
            guards,
            masks,
            highs,
            phi_masks,
        }
    }

    pub fn make_load_cond(&self, site: Site) -> Vec<(Bool, bool)> {
        let mut cond = Vec::with_capacity(1);
        if let Some(g) = self.guards[site.0][site.1]
            && g != Bool::TRUE
        {
            cond.push((g, true));
        }
        cond
    }
}
