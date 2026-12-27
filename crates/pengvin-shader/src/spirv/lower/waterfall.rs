use super::{
    Encoding, Fields, Instruction, LoweringCtx, Operand, RegKey, Region, ShaderStage, SpirvError,
};
use crate::gfx10::{ImageOp, Lod, effects};
use crate::spirv::{Addresses, wave64::extract_single_block_loop};

fn sgpr(operand: Operand, width: u8) -> Option<u8> {
    match operand {
        Operand::Scalar { code, dwords } if dwords == width && code <= 106 - width => Some(code),
        _ => None,
    }
}

const SHARED_LOADS: [&str; 6] = [
    "s_clause",
    "s_mov_b32",
    "s_lshl_b32",
    "s_buffer_load_dwordx4",
    "buffer_load_dwordx3",
    "buffer_load_dwordx4",
];

pub(super) struct Waterfall<'a> {
    block: usize,
    remaining: u8,
    keys: Vec<(u8, u8)>,
    apart: effects::Sgprs,
    body: &'a [Instruction],
}

struct Head {
    remaining: Option<u8>,
    keys: Vec<(u8, u8)>,
    masks: effects::Sgprs,
    end: usize,
}

fn real(i: &Instruction) -> bool {
    !matches!(i.name(), Some("s_waitcnt" | "s_nop" | "s_clause"))
}

fn first_lane(i: &Instruction) -> Option<(u8, u8)> {
    if i.name()? != "v_readfirstlane_b32" || i.encoding != Encoding::Vop1 || i.words.len() != 1 {
        return None;
    }
    let Fields::Valu(read) = i.fields(false) else { return None };
    let [Operand::Vector { reg, .. }] = read.src[..] else { return None };
    Some((sgpr(read.dst?, 1)?, reg))
}

fn one_key(ops: &[(usize, &Instruction)]) -> Option<Head> {
    let [(_, first), (end, compare), ..] = ops else { return None };
    let (key, lane) = first_lane(first)?;
    if !matches!(compare.name()?, "v_cmpx_eq_i32" | "v_cmpx_eq_u32")
        || compare.encoding != Encoding::Vopc
        || compare.words.len() != 1
    {
        return None;
    }
    let Fields::Valu(eq) = compare.fields(false) else { return None };
    let ([Operand::Scalar { code, dwords: 1 }, Operand::Vector { reg, .. }], None) = (&eq.src[..], eq.carry) else {
        return None;
    };
    (*code == key && *reg == lane).then(|| Head {
        remaining: None,
        keys: vec![(key, lane)],
        masks: effects::Sgprs::NONE,
        end: end + 1,
    })
}

fn two_keys(ops: &[(usize, &Instruction)]) -> Option<Head> {
    let mut keys: Vec<(u8, u8)> = Vec::new();
    let mut found: Vec<(usize, u8)> = Vec::new();
    for &(_, i) in ops.get(..4)? {
        if let Some(read) = first_lane(i) {
            keys.push(read);
            continue;
        }
        if !matches!(i.name()?, "v_cmp_eq_i32" | "v_cmp_eq_u32") {
            return None;
        }
        let Fields::Valu(eq) = i.fields(false) else { return None };
        let [Operand::Scalar { code, dwords: 1 }, Operand::Vector { reg, .. }] = eq.src[..] else { return None };
        let to = match eq.dst {
            Some(Operand::Scalar { code, .. }) if code < 106 || code == 106 => code,
            None => 106,
            _ => return None,
        };
        found.push((keys.iter().position(|&k| k == (code, reg))?, to));
    }
    let [(a, ma), (b, mb)] = found[..] else { return None };
    let ((_, join), (end, save)) = (ops.get(4)?, ops.get(5)?);
    if keys.len() != 2 || a == b || ma == mb || keys[0].0 == keys[1].0 || join.name()? != "s_and_b32" || save.name()? != "s_and_saveexec_b32" {
        return None;
    }
    let mask = |op: &Operand| match *op {
        Operand::Scalar { code, .. } if code <= 106 => Some(code),
        _ => None,
    };
    let Fields::Sop { dst: Some(both), src, .. } = join.fields(false) else { return None };
    let [x, y] = &src[..] else { return None };
    let (x, y) = (mask(x)?, mask(y)?);
    let both = sgpr(both, 1)?;
    let Fields::Sop { dst: Some(old), src, .. } = save.fields(false) else { return None };
    let [taken] = &src[..] else { return None };
    let old = sgpr(old, 1)?;
    if (x, y) != (ma, mb) && (x, y) != (mb, ma) || mask(taken)? != both {
        return None;
    }
    let masks = [ma, mb, both].iter().fold(effects::Sgprs::NONE, |m, &r| m.or(effects::Sgprs::pair(r, false)));
    if keys.iter().any(|&(key, _)| key == old || masks.has(usize::from(key))) {
        return None;
    }
    Some(Head { remaining: Some(old), keys, masks: masks.minus(effects::Sgprs::pair(old, false)), end: end + 1 })
}

fn scalar_step(name: &str, wide: bool) -> bool {
    matches!(
        name,
        "s_add_u32" | "s_bfe_u32" | "s_and_b32" | "s_or_b32" | "s_mul_i32" | "s_max_u32" | "s_mov_b32" | "s_lshl_b32"
    ) || wide
        && matches!(
            name,
            "s_lshr_b32"
                | "s_lshl1_add_u32"
                | "s_lshl2_add_u32"
                | "s_lshl3_add_u32"
                | "s_lshl4_add_u32"
                | "s_cmp_eq_i32"
                | "s_cmp_eq_u32"
                | "s_cmp_lg_i32"
                | "s_cmp_lg_u32"
                | "s_cselect_b32"
                | "s_movk_i32"
                | "s_bfm_b32"
                | "s_mov_b64"
        )
}

fn plain_image(fields: &Fields) -> Option<(Operand, Option<Operand>)> {
    let &Fields::Image { op, rsrc, sampler, tfe: false, lwe: false, cache, .. } = fields else { return None };
    let level = match op {
        ImageOp::Sample(f) => matches!(f.lod, Lod::Level | Lod::Zero | Lod::Gradients),
        ImageOp::Load { .. } => true,
        _ => false,
    };
    (level && cache == Default::default()).then_some((rsrc, sampler))
}

impl<'a> LoweringCtx<'a> {
    pub(super) fn waterfall(&self, body: &Region) -> Option<Waterfall<'a>> {
        let rebased = self.nvidia_shapes && self.opts.target.addresses == Addresses::Rebased;
        if !(rebased || self.opts.nvk_ir())
            || self.opts.stage != ShaderStage::Compute
            || self.opts.wave64
            || self.cfg.uses_dynamic_vgprs
            || self.rq.is_active()
            || self.opts.card_check.is_some()
            || self.opts.card_range.is_some()
            || self.lane_gate.is_some()
        {
            return None;
        }
        let (block, "s_cbranch_execnz" | "s_cbranch_scc1", true) = extract_single_block_loop(body)?
        else {
            return None;
        };
        let wide = self.opts.target.lane_textures;
        let insts = &self.cfg.blocks[block].insts;
        if !self.opts.nvk_ir()
            && !self.opts.target.shared_loads
            && insts.iter().any(|i| i.name().is_some_and(|name| SHARED_LOADS.contains(&name)))
        {
            return None;
        }
        let ops: Vec<_> = insts.iter().enumerate().filter(|(_, i)| real(i)).collect();
        let head = one_key(&ops).or_else(|| two_keys(&ops).filter(|_| wide))?;
        let &(end, advance) = ops.last()?;
        if advance.name()? != "s_andn2_wrexec_b32" || end < head.end {
            return None;
        }
        let Fields::Sop {
            dst: Some(mask),
            src,
            ..
        } = advance.fields(false)
        else {
            return None;
        };
        let remaining = sgpr(mask, 1)?;
        if head.keys.iter().any(|&(key, _)| key == remaining)
            || src != [mask]
            || match head.remaining {
                Some(saved) => saved != remaining,
                None if self.lane_masks() => self.cache.get(&RegKey::M(remaining))? != self.cache.get(&RegKey::M(126))?,
                None => self.cache.get(&RegKey::S(remaining))? != self.cache.get(&RegKey::S(126))?,
            }
        {
            return None;
        }
        let body = &insts[head.end..end];
        let live = self.sgpr_live_out.get(block)?;
        let mut reads = effects::Sgprs::NONE;
        let mut external = effects::Sgprs::NONE;
        let mut writes = head.keys.iter().fold(effects::Sgprs::NONE, |set, &(key, _)| set.or(effects::Sgprs::pair(key, false)));
        let mut scc = false;
        let mut fetch = false;
        let mut output = false;
        let mut images = Vec::new();
        for i in body {
            let name = i.name()?;
            let fields = i.fields(false);
            match (name, &fields) {
                ("s_waitcnt" | "s_nop" | "s_clause", _) => continue,
                (_, Fields::Sop { .. }) if scalar_step(name, wide) => {}
                (
                    "s_load_dwordx4" | "s_buffer_load_dword" | "s_buffer_load_dwordx2"
                    | "s_buffer_load_dwordx4",
                    Fields::Smem { cache, .. },
                ) if *cache == Default::default() && self.plain_scalar_load(i.offset) => {
                    fetch |= name == "s_load_dwordx4"
                }
                ("s_load_dwordx8", Fields::Smem { cache, .. })
                    if wide && *cache == Default::default() && self.plain_scalar_load(i.offset) =>
                {
                    fetch = true
                }
                (
                    "buffer_load_dword"
                    | "buffer_load_dwordx2"
                    | "buffer_load_dwordx3"
                    | "buffer_load_dwordx4"
                    | "buffer_load_format_x"
                    | "tbuffer_load_format_xy",
                    Fields::Buffer {
                        lds: false,
                        tfe: false,
                        cache,
                        ..
                    },
                ) if *cache == Default::default() => output = true,
                ("v_mov_b32", Fields::Valu(v))
                    if i.encoding == Encoding::Vop1
                        && i.words.len() <= if wide { 2 } else { 1 }
                        && matches!(v.src[..], [Operand::Scalar { .. }])
                        || wide && i.encoding == Encoding::Vop1 && matches!(v.src[..], [Operand::Const(_) | Operand::Literal(_)]) =>
                {
                    output = true
                }
                (_, Fields::Image { .. }) if wide => {
                    images.push(plain_image(&fields)?);
                    output = true;
                }
                _ => return None,
            }
            if !scc && effects::reads_scc(&fields, name) {
                return None;
            }
            scc |= effects::writes_scc(name);
            let regs = effects::sgprs(&fields, name, false);
            external = external.or(regs.read.minus(writes));
            reads = reads.or(regs.read);
            writes = writes.or(regs.write);
        }
        let gone = writes.or(head.masks);
        if !fetch
            || !output
            || external.and(gone).any()
            || reads.or(gone).has(usize::from(remaining))
            || reads.has(126) || reads.has(127)
            || gone.minus(effects::Sgprs::ALLOCATABLE.or(head.masks).minus(live.regs)).any()
        {
            return None;
        }
        let whole = |op: Operand, words: usize| match op {
            Operand::Scalar { code, .. } => !writes.touches(usize::from(code), words) || (0..words).all(|w| writes.has(usize::from(code) + w)),
            _ => false,
        };
        if images.iter().any(|&(rsrc, sampler)| !whole(rsrc, 4) || sampler.is_some_and(|s| !whole(s, 4))) {
            return None;
        }
        Some(Waterfall {
            block,
            remaining,
            keys: head.keys,
            apart: writes,
            body,
        })
    }

    pub(super) fn lower_waterfall(
        &mut self,
        plan: Waterfall<'_>,
    ) -> Result<bool, SpirvError> {
        self.last_block = Some(plan.block);
        self.exec_all = false;
        let active = self.exec_active();
        let body = self.b.alloc_id();
        let merge = self.b.alloc_id();
        self.b.selection_merge_lanes(merge);
        self.b.branch_cond(active, body, merge);
        self.b.label(body);
        for &(key, lane) in &plan.keys {
            let own = self.read_vgpr(lane);
            self.write_sgpr(key, own);
        }
        self.exec_all = true;
        self.lane_scalars = true;
        self.apart = plan.apart;
        let loads = self.nvk_loads;
        for inst in plan.body {
            self.nvk_loads = if self.opts.nvk_vectors() && inst.encoding == Encoding::Mubuf {
                loads
            } else {
                crate::spirv::nvk::Loads::Portable
            };
            self.lower_inst(inst)?;
        }
        self.nvk_loads = loads;
        self.lane_scalars = false;
        self.apart = effects::Sgprs::NONE;
        self.exec_all = false;
        self.b.branch(merge);
        self.b.label(merge);
        self.invalidate_cache();
        let zero = self.b.const_u32(0);
        let clear = self.b.const_bool(false);
        self.write_sgpr(plan.remaining, zero);
        if self.lane_masks() {
            self.write_mask(plan.remaining, clear);
        }
        self.write_sgpr(126, zero);
        self.write_scc(clear);
        Ok(false)
    }
}
