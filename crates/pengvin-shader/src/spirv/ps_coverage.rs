use std::collections::HashSet;

use super::cfg::Cfg;
use crate::gfx10::effects::{self, Sgprs};
use crate::gfx10::{Fields, Instruction, Operand};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct PixelPaths {
    pub early_depth: bool,
}

impl PixelPaths {
    pub(super) fn hash<H: std::hash::Hasher>(self, state: &mut H) {
        let Self { early_depth } = self;
        if early_depth {
            state.write(b"pengvin-ps-early-depth-v1");
        }
    }
}

#[derive(Clone, Copy)]
struct Covering {
    exec: bool,
    sgprs: u128,
}

impl Covering {
    fn mask(self, op: Option<&Operand>, lanes: u8) -> bool {
        match op {
            Some(Operand::Scalar { code: 126, dwords }) => *dwords == lanes && self.exec,
            Some(&Operand::Scalar { code, dwords }) if dwords == lanes && code + lanes <= 108 => {
                (code..code + lanes).all(|reg| self.sgprs >> reg & 1 != 0)
            }
            Some(Operand::Const(193)) => true,
            Some(Operand::Literal(u32::MAX)) => lanes == 1,
            _ => false,
        }
    }

    fn forget(&mut self, written: Sgprs, wave64: bool) {
        self.sgprs &= !(written.0 | if wave64 { written.0 >> 1 } else { 0 });
    }

    fn step(&mut self, inst: &Instruction, wave64: bool) {
        let name = inst.name().unwrap_or("");
        let fields = inst.fields(wave64);
        let lanes = if wave64 { 2u8 } else { 1 };
        let exec_written = effects::exec(inst, &fields, name, wave64).write;
        let mut exec = false;
        let mut kept = None;
        if let Fields::Sop { dst: Some(Operand::Scalar { code: dst, .. }), src, .. } = &fields
            && let Some(op) = name.strip_suffix(if wave64 { "_b64" } else { "_b32" })
        {
            let [a, b] = [0, 1].map(|at| self.mask(src.get(at), lanes));
            let (op, saves) = op.strip_suffix("_saveexec").map_or((op, false), |op| (op, true));
            let b = if saves { self.exec } else { b };
            let covers = match op {
                "s_mov" | "s_wqm" => a,
                "s_or" => a || b,
                "s_orn2" => a,
                "s_orn1" => b,
                "s_and" | "s_cselect" => a && b,
                _ => false,
            };
            if saves {
                exec = covers;
                kept = self.exec.then_some(*dst);
            } else if *dst == 126 {
                exec = covers;
            } else {
                kept = covers.then_some(*dst);
            }
        }
        self.forget(effects::sgprs(&fields, name, wave64).write, wave64);
        if name.starts_with("s_movrel") || name.starts_with("s_set_gpr_idx") {
            self.sgprs = 0;
        }
        if let Some(dst) = kept.filter(|dst| dst + lanes <= 108) {
            self.sgprs |= ((1 << lanes) - 1) << dst;
        }
        if exec_written {
            self.exec = exec;
        }
    }
}

pub(super) fn covered_exports(cfg: &Cfg, wave64: bool) -> HashSet<usize> {
    let returns = cfg.returns();
    let entry = Covering { exec: true, sgprs: 0 };
    let meet = |_: usize, old: &mut Covering, new: &Covering| {
        let was = *old;
        old.exec &= new.exec;
        old.sgprs &= new.sgprs;
        (was.exec, was.sgprs) != (old.exec, old.sgprs)
    };
    let mut flow = crate::gfx10::blocks::Forward::new(cfg.blocks.len(), entry, meet);
    while let Some((at, mut state)) = flow.next() {
        for inst in &cfg.blocks[at].insts {
            state.step(inst, wave64);
        }
        let term = &cfg.blocks[at].term;
        state.forget(term.scalars(wave64).1.regs, wave64);
        for next in term.outgoing(&returns) {
            flow.send(next, &state);
        }
    }
    let mut covered = HashSet::new();
    for (block, state) in cfg.blocks.iter().zip(flow.inputs) {
        let Some(mut state) = state else { continue };
        for inst in &block.insts {
            if state.exec && inst.encoding == crate::gfx10::Encoding::Exp {
                covered.insert(inst.offset);
            }
            state.step(inst, wave64);
        }
    }
    covered
}
