use super::ShaderOptions;
use super::cfg::{Cfg, LiveScalars, Terminator};
use crate::gfx10::effects::{Effects, Fence};
use crate::gfx10::{Encoding, Fields, Instruction};
use std::borrow::Cow;

fn transparent(inst: &Instruction, wide: bool, live: LiveScalars) -> bool {
    let Some(name) = inst.name() else {
        return false;
    };
    if matches!(
        name,
        "s_waitcnt" | "s_nop" | "s_clause" | "v_nop" | "s_inst_prefetch"
    ) {
        return true;
    }
    let fields = inst.fields(wide);
    let e = Effects::of(inst, &fields, wide);
    if e.exec.widens()
        || e.vgpr.relative
        || e.lanes.cross
        || e.fence != Fence::default()
        || e.scc.write && live.scc
        || e.sgpr.write.overlaps(live.regs)
    {
        return false;
    }
    match inst.encoding {
        Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopk | Encoding::Sopc => {
            matches!(fields, Fields::Sop { .. })
                && !e.memory.read.any()
                && !e.memory.write.any()
                && !name.starts_with("s_set")
                && !name.starts_with("s_get")
                && !name.starts_with("s_movrel")
                && !name.starts_with("s_swap")
        }
        Encoding::Ds => {
            e.exec.masked
                && (name.starts_with("ds_read") || name.starts_with("ds_write"))
                && matches!(fields, Fields::Ds { gds: false, .. })
        }
        Encoding::Vop1
        | Encoding::Vop2
        | Encoding::Vop3
        | Encoding::Vop3p
        | Encoding::Vopc
        | Encoding::Flat
        | Encoding::Global
        | Encoding::Mubuf
        | Encoding::Mtbuf
        | Encoding::Scratch => {
            e.exec.masked
                && !name.contains("readlane")
                && !name.contains("writelane")
                && !name.contains("readfirstlane")
        }
        _ => false,
    }
}

fn reaches(cfg: &Cfg, wide: bool, body: usize, end: usize, live: LiveScalars) -> bool {
    let mut at = body;
    while at != end {
        let block = &cfg.blocks[at];
        if !block.insts.iter().all(|inst| transparent(inst, wide, live)) {
            return false;
        }
        let next = match block.term {
            Terminator::Jump(next) => next,
            Terminator::End => {
                return cfg.blocks[end].insts.is_empty()
                    && matches!(cfg.blocks[end].term, Terminator::End);
            }
            _ => match block.term.exec_edges() {
                Some((_, empty)) => empty,
                None => return false,
            },
        };
        if next <= at {
            return false;
        }
        at = next;
    }
    true
}

pub(super) fn simplify(cfg: &mut Cow<'_, Cfg>, opts: &ShaderOptions) {
    if !opts.nvk_ir()
        || !opts.compute_ssa()
        || opts.variants.is_some()
        || cfg.uses_dynamic_vgprs
        || opts.vgprs != 0 && cfg.max_vgpr > opts.vgprs
        || !cfg
            .blocks
            .iter()
            .any(|block| block.term.exec_edges().is_some())
        || cfg.blocks.iter().any(|b| {
            matches!(
                b.term,
                Terminator::Call { .. } | Terminator::IndirectJump { .. }
            )
        })
    {
        return;
    }
    let (live, _) = cfg.compute_sgpr_liveness(opts.wave64);
    for header in (0..cfg.blocks.len()).rev() {
        let Some((body, end)) = cfg.blocks[header].term.exec_edges() else {
            continue;
        };
        if body > header && end > header && reaches(cfg, opts.wave64, body, end, live[end]) {
            cfg.to_mut().blocks[header].term = Terminator::Jump(body);
        }
    }
}
