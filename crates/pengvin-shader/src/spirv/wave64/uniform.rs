use super::*;
use crate::gfx10::ImageOp;
use std::collections::VecDeque;

#[derive(Clone, Copy)]
struct Step {
    at: usize,
    reads: Vgprs,
    writes: Vgprs,
    generate: Vgprs,
    observe: bool,
}

fn ordinary(o: &Operand) -> bool {
    matches!(o, Operand::Vector { .. } | Operand::Scalar { code: 0..=105, .. }
        | Operand::Literal(_) | Operand::Const(128..=208 | 240..=248))
}

fn step(inst: &Instruction, wide: bool, full: bool) -> Option<Step> {
    let name = inst.name().unwrap_or("");
    let fields = inst.fields(wide);
    let v = effects::vgprs(&fields, name);
    let mut generate = Vgprs::NONE;
    let observe = matches!(&fields, Fields::Valu(alu) if alu.dpp.is_none() && alu.sdwa.is_none()
        && (name == "v_readfirstlane_b32" || name.starts_with("v_cmp_") || name.starts_with("v_cmpx_"))
        && alu.src.iter().all(ordinary));
    if !observe && v.write == Vgprs::NONE {
        return None;
    }
    if full && !v.relative && v.cross == Vgprs::NONE {
        let dst = match uniform_write(inst, name, &fields) {
            Some(UniformWrite::Valu { reg, srcs })
                if matches!(&fields, Fields::Valu(alu) if alu.carry.is_none())
                    && srcs.iter().all(ordinary) =>
            {
                Some((reg, 1))
            }
            Some(UniformWrite::Load {
                reg,
                dwords,
                rsrc,
                soffset,
                addr,
            }) if matches!(&fields, Fields::Buffer { cache, .. } if !cache.dlc)
                && ordinary(&rsrc)
                && ordinary(&soffset)
                && addr.as_ref().is_none_or(ordinary) =>
            {
                Some((reg, dwords))
            }
            _ => match &fields {
                Fields::Image {
                    op: ImageOp::Load { .. },
                    data: Operand::Vector { reg, dwords },
                    rsrc: Operand::Scalar { code: 0..=98, .. },
                    cache,
                    tfe: false,
                    lwe: false,
                    d16: false,
                    dmask,
                    ..
                } if *cache == Default::default() && dmask.count_ones() == u32::from(*dwords) => {
                    Some((*reg, *dwords))
                }
                _ => None,
            },
        };
        if let Some((first, len)) = dst {
            for j in 0..len {
                generate.add(first as usize + j as usize);
            }
        }
    }
    Some(Step {
        at: inst.offset,
        reads: v.read.or(v.cross),
        writes: v.write,
        generate: generate.and(v.def),
        observe,
    })
}

pub(super) fn analyze(
    cfg: &Cfg,
    opts: &ShaderOptions,
    rq: &super::super::rayquery::Plan,
) -> HashSet<usize> {
    if cfg.blocks.is_empty()
        || cfg.uses_dynamic_vgprs
        || rq.is_active()
        || opts.variants.is_some()
        || opts.dispatch_threads
        || super::super::whole_waves(opts).is_some()
        || opts.vgprs != 0 && cfg.max_vgpr > opts.vgprs
        || cfg.blocks.iter().any(|b| {
            matches!(
                b.term,
                Terminator::Call { .. } | Terminator::IndirectJump { .. }
            )
        })
    {
        return HashSet::new();
    }
    let exec = super::super::execflow::analyze(cfg, opts.wave64, false, false, rq);
    let mut blocks = Vec::with_capacity(cfg.blocks.len());
    for block in &cfg.blocks {
        let mut state = exec[block.id].clone();
        let mut ops = Vec::new();
        for inst in &block.insts {
            if let Some(op) = step(inst, opts.wave64, state.exec == super::super::execflow::ALL) {
                ops.push(op);
            }
            state.step(inst, opts.wave64, false);
        }
        blocks.push(ops);
    }
    let mut entry = vec![Vgprs::ALL; blocks.len()];
    let mut seen = vec![false; blocks.len()];
    let mut queued = vec![false; blocks.len()];
    let mut todo = VecDeque::from([0]);
    entry[0] = Vgprs::NONE;
    seen[0] = true;
    let mut decisions = HashMap::new();
    while let Some(b) = todo.pop_front() {
        queued[b] = false;
        let mut uniform = entry[b];
        for op in &blocks[b] {
            let known = op.reads.minus(uniform) == Vgprs::NONE;
            if op.observe {
                *decisions.entry(op.at).or_insert(true) &= known;
            }
            uniform = uniform.minus(op.writes);
            if known {
                uniform = uniform.or(op.generate);
            }
        }
        for next in cfg.successors(b) {
            let changed = entry[next].intersect_with(uniform);
            if (changed || !seen[next]) && !queued[next] {
                todo.push_back(next);
                seen[next] = true;
                queued[next] = true;
            }
        }
    }
    decisions
        .into_iter()
        .filter_map(|(at, known)| known.then_some(at))
        .collect()
}
