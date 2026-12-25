use std::collections::{HashMap, HashSet};

use crate::gfx10::{Fields, Instruction, NULL, Operand};
use crate::native::{ResourceType, RootType, UsedResource};

use super::cfg::Cfg;
use super::{ShaderOptions, ShaderStage};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tag {
    User(u8),
    Zero,
    View { slot: u16, word: u8 },
    Unknown,
}

#[derive(Default)]
pub(crate) struct TableCbvPlan {
    pub slot_count: usize,
    pub desc_loads: HashMap<usize, usize>,
    pub buffer_loads: HashMap<usize, usize>,
}

fn kill_operand(st: &mut [Tag; 106], op: &Operand) {
    if let Operand::Scalar { code, dwords } = *op {
        for k in 0..dwords {
            let r = usize::from(code.saturating_add(k));
            if r < st.len() {
                st[r] = Tag::Unknown;
            }
        }
    }
}

fn step(
    st: &mut [Tag; 106],
    inst: &Instruction,
    wave64: bool,
    table_slots: &HashMap<(u8, u32), u16>,
    desc_loads: Option<&mut HashMap<usize, u16>>,
) {
    let name = inst.name().unwrap_or("");
    let fields = inst.fields(wave64);

    if name == "s_mov_b32"
        && let Fields::Sop {
            dst: Some(Operand::Scalar { code: d, dwords: 1 }),
            src,
            ..
        } = &fields
        && let Some(s) = src.first()
    {
        if usize::from(*d) < st.len() {
            st[usize::from(*d)] = match *s {
                Operand::Const(128) | Operand::Literal(0) => Tag::Zero,
                Operand::Scalar { code, .. } if usize::from(code) < st.len() => {
                    st[usize::from(code)]
                }
                _ => Tag::Unknown,
            };
        }
        return;
    }

    if name == "s_mov_b64"
        && let Fields::Sop {
            dst: Some(Operand::Scalar { code: d, dwords: 2 }),
            src,
            ..
        } = &fields
        && let Some(s) = src.first()
    {
        let d = usize::from(*d);
        if d + 1 < st.len() {
            match *s {
                Operand::Const(128) | Operand::Literal(0) => {
                    st[d] = Tag::Zero;
                    st[d + 1] = Tag::Zero;
                }
                Operand::Scalar { code, .. } if usize::from(code) + 1 < st.len() => {
                    let s = usize::from(code);
                    let pair = (st[s], st[s + 1]);
                    st[d] = pair.0;
                    st[d + 1] = pair.1;
                }
                _ => {
                    st[d] = Tag::Unknown;
                    st[d + 1] = Tag::Unknown;
                }
            }
        }
        return;
    }

    // M0-relative scalar writes can clobber any SGPR.
    if name.starts_with("s_movreld_") {
        st.fill(Tag::Unknown);
        return;
    }

    if name == "s_load_dwordx4"
        && let Fields::Smem {
            data: Some(Operand::Scalar { code: d, dwords: 4 }),
            base: Operand::Scalar { code: b, .. },
            offset,
            soffset,
            ..
        } = &fields
    {
        let zero_soff = matches!(
            soffset,
            Operand::Scalar { code: NULL, .. } | Operand::Const(128)
        );
        let b = usize::from(*b);
        let d = usize::from(*d);
        if zero_soff
            && *offset >= 0
            && (*offset as u32).is_multiple_of(4)
            && b + 1 < st.len()
            && d + 3 < st.len()
            && let (Tag::User(ud), Tag::Zero) = (st[b], st[b + 1])
            && let Some(&slot) = table_slots.get(&(ud, (*offset as u32) / 4))
        {
            for k in 0..4u8 {
                st[d + usize::from(k)] = Tag::View { slot, word: k };
            }
            if let Some(loads) = desc_loads {
                loads.insert(inst.offset, slot);
            }
            return;
        }
    }

    match &fields {
        Fields::Sop { dst: Some(op), .. } => kill_operand(st, op),
        Fields::Smem { data: Some(op), .. }
            if !name.starts_with("s_store_") && !name.starts_with("s_buffer_store_") =>
        {
            kill_operand(st, op);
        }
        Fields::Valu(v) => {
            if let Some(op) = &v.dst {
                kill_operand(st, op);
            }
            if let Some(op) = &v.carry {
                kill_operand(st, op);
            }
        }
        Fields::Flat { dst: Some(op), .. } => kill_operand(st, op),
        _ => {}
    }
}

fn proven_slot(st: &[Tag; 106], rsrc: u8) -> Option<u16> {
    let r = usize::from(rsrc);
    if r + 3 >= st.len() {
        return None;
    }
    let Tag::View { slot, word: 0 } = st[r] else {
        return None;
    };
    for k in 1..4u8 {
        if st[r + usize::from(k)] != (Tag::View { slot, word: k }) {
            return None;
        }
    }
    Some(slot)
}

fn entry_tags(opts: &ShaderOptions, first_user_sgpr: u8) -> [Tag; 106] {
    let user_cnt = if matches!(
        opts.stage,
        ShaderStage::Compute | ShaderStage::Amplification
    ) && opts.compute_rsrc2 != 0
    {
        ((opts.compute_rsrc2 >> 1) & 0x1F) as u8
    } else {
        opts.user_sgpr_count
    };
    let count = u32::from(user_cnt).min(64u32.saturating_sub(opts.user_sgpr_base)) as u8;

    let mut entry = [Tag::Unknown; 106];
    for s in 0..count {
        let reg = first_user_sgpr.saturating_add(s);
        if opts.stage == ShaderStage::Amplification
            && !matches!(super::task::amplification_user(reg), super::task::User::Push(d) if d == u32::from(s))
        {
            continue;
        }
        if super::task::mesh_payload_dword(opts, s) {
            continue;
        }
        if usize::from(reg) < entry.len() {
            entry[usize::from(reg)] = Tag::User(s);
        }
    }

    entry
}

pub fn table_views(used: &[UsedResource]) -> Vec<UsedResource> {
    used.iter().copied().filter(|u| {
        u.root == RootType::Table && match u.kind {
            ResourceType::Srv | ResourceType::Uav => matches!(u.dwords, 4 | 8),
            ResourceType::Cbv => u.dwords == 4,
            _ => false,
        }
    }).collect()
}

#[derive(Clone, Copy)]
pub(super) enum View {
    Constant,
    Raw,
    Structured(u32),
    Typed,
}

impl View {
    pub(super) fn stride(self) -> Option<u32> {
        match self {
            Self::Constant => Some(16),
            Self::Raw => Some(0),
            Self::Structured(stride) => Some(stride),
            Self::Typed => None,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Binding {
    pub view: View,
    pub immutable: bool,
}

#[derive(Default)]
pub(super) struct Views {
    pub buffers: HashMap<usize, Binding>,
    pub images: HashMap<usize, bool>,
}

pub(super) fn views(cfg: &Cfg, opts: &ShaderOptions, first: u8) -> Views {
    let mut out = Views::default();
    if !opts.nvk_views() || cfg.blocks.is_empty() || opts.table_views.len() >= usize::from(u16::MAX) {
        return out;
    }
    let mut slots = HashMap::new();
    for (index, u) in opts.table_views.iter().enumerate() {
        slots.entry((u.user_data, u.table_offset_dwords))
            .and_modify(|slot| *slot = u16::MAX)
            .or_insert(index as u16);
    }
    slots.retain(|_, slot| *slot != u16::MAX);
    let advance = |state: &mut [Tag; 106], inst: &Instruction| {
        let fields = inst.fields(opts.wave64);
        let name = inst.name().unwrap_or("");
        if name.is_empty() || name.starts_with("s_movreld_") {
            state.fill(Tag::Unknown);
        } else if matches!(name, "s_load_dwordx8" | "s_load_dwordx16")
            && let Fields::Smem {
                data: Some(Operand::Scalar { code, dwords }),
                base: Operand::Scalar { code: base, .. },
                offset, soffset: Operand::Scalar { code: NULL, .. } | Operand::Const(128), ..
            } = fields
            && offset >= 0 && offset % 4 == 0
            && opts.pixel_offsets.and_then(|o| o.shift(inst, offset)).is_none()
            && let Some(&[Tag::User(ud), Tag::Zero]) = state.get(base as usize..base as usize + 2)
            && let Some(dst) = state.get_mut(code as usize..code as usize + dwords as usize)
        {
            for (i, word) in dst.iter_mut().enumerate() {
                let offset = offset as u32 / 4 + (i & !7) as u32;
                *word = match slots.get(&(ud, offset)) {
                    Some(&slot) if opts.table_views[slot as usize].dwords == 8 => Tag::View { slot, word: (i % 8) as u8 },
                    _ => Tag::Unknown,
                };
            }
        } else if name == "s_mov_b32" || name == "s_mov_b64" || name == "s_load_dwordx4" && !matches!(
            fields, Fields::Smem { offset, .. } if opts.pixel_offsets.and_then(|o| o.shift(inst, offset)).is_some()
        ) {
            step(state, inst, opts.wave64, &slots, None);
        } else {
            for reg in crate::gfx10::effects::Effects::of(inst, &fields, opts.wave64).sgpr.write.regs() {
                if reg < state.len() {
                    state[reg] = Tag::Unknown;
                }
            }
        }
    };
    let ins = cfg.scalar_inputs(entry_tags(opts, first), Tag::Unknown, advance, |a, b| {
        if a == b { a } else { Tag::Unknown }
    });
    for (block, state) in cfg.blocks.iter().zip(ins) {
        let Some(mut state) = state else { continue };
        for inst in &block.insts {
            let name = inst.name().unwrap_or("");
            let rsrc = match inst.fields(opts.wave64) {
                Fields::Smem { base, .. } if name.starts_with("s_buffer_load_dword") => Some(base),
                Fields::Buffer { rsrc, lds: false, tfe: false, .. }
                    if name.starts_with("buffer_load_") || opts.target.texel_windows && name.starts_with("buffer_store_format_") => Some(rsrc),
                Fields::Image { rsrc: Operand::Scalar { code, dwords }, .. } => {
                    if let Some(slot) = proven_slot(&state, code)
                        && opts.table_views[slot as usize].dwords == 8
                        && (4..dwords).all(|word| state.get(code as usize + word as usize) == Some(&Tag::View { slot, word }))
                    {
                        out.images.insert(inst.offset, opts.table_views[slot as usize].kind == ResourceType::Uav);
                    }
                    None
                }
                _ => None,
            };
            if let Some(Operand::Scalar { code, dwords: 4 }) = rsrc
                && let Some(slot) = proven_slot(&state, code)
                && opts.table_views[slot as usize].dwords == 4
            {
                let resource = opts.table_views[usize::from(slot)];
                if name.starts_with("buffer_store_") && resource.kind != ResourceType::Uav {
                    advance(&mut state, inst);
                    continue;
                }
                let view = if resource.kind == ResourceType::Cbv {
                    View::Constant
                } else if name.contains("_format_") {
                    View::Typed
                } else if resource.stride == 1 {
                    View::Raw
                } else if (4..=0x3fff).contains(&resource.stride) && resource.stride.is_multiple_of(4) {
                    View::Structured(resource.stride)
                } else {
                    advance(&mut state, inst);
                    continue;
                };
                let immutable = resource.kind != ResourceType::Uav
                    && matches!(inst.fields(opts.wave64), Fields::Buffer { cache, .. } if cache == Default::default());
                out.buffers.insert(inst.offset, Binding { view, immutable });
            }
            advance(&mut state, inst);
        }
    }
    out
}

pub(crate) fn analyze(cfg: &Cfg, opts: &ShaderOptions, first_user_sgpr: u8) -> TableCbvPlan {
    if opts.table_cbvs.is_empty()
        || opts.card_check.is_some()
        || cfg.blocks.is_empty()
    {
        return TableCbvPlan::default();
    }

    let mut table_slots: HashMap<(u8, u32), u16> = HashMap::new();
    for u in opts.table_cbvs.iter() {
        if u.kind == ResourceType::Cbv && u.root == RootType::Table && u.dwords == 4 {
            let next = table_slots.len();
            if let Ok(slot) = u16::try_from(next) {
                table_slots
                    .entry((u.user_data, u.table_offset_dwords))
                    .or_insert(slot);
            }
        }
    }
    if table_slots.is_empty() {
        return TableCbvPlan::default();
    }

    let entry = entry_tags(opts, first_user_sgpr);
    let ins = cfg.scalar_inputs(
        entry,
        Tag::Unknown,
        |st, inst| step(st, inst, opts.wave64, &table_slots, None),
        |a, b| if a == b { a } else { Tag::Unknown },
    );
    let mut raw_desc_loads: HashMap<usize, u16> = HashMap::new();
    let mut raw_buffer_loads: HashMap<usize, u16> = HashMap::new();
    let mut active_raw: HashSet<u16> = HashSet::new();
    for (b, blk) in cfg.blocks.iter().enumerate() {
        let Some(mut st) = ins[b] else {
            continue;
        };
        for inst in &blk.insts {
            let name = inst.name().unwrap_or("");
            if name.starts_with("s_buffer_load_dword")
                && let Fields::Smem {
                    data: Some(Operand::Scalar { dwords, .. }),
                    base: Operand::Scalar { code: rsrc, .. },
                    offset,
                    soffset,
                    ..
                } = inst.fields(opts.wave64)
            {
                let zero_soff = matches!(
                    soffset,
                    Operand::Scalar { code: NULL, .. } | Operand::Const(128)
                );
                if zero_soff
                    && offset >= 0
                    && ((offset as u32) & !3)
                        .checked_add(4 * u32::from(dwords))
                        .is_some()
                    && let Some(slot) = proven_slot(&st, rsrc)
                {
                    raw_buffer_loads.insert(inst.offset, slot);
                    active_raw.insert(slot);
                }
            }
            step(
                &mut st,
                inst,
                opts.wave64,
                &table_slots,
                Some(&mut raw_desc_loads),
            );
        }
    }

    if active_raw.is_empty() {
        return TableCbvPlan::default();
    }

    let mut sorted: Vec<u16> = active_raw.into_iter().collect();
    sorted.sort_unstable();
    let remap: HashMap<u16, usize> = sorted
        .into_iter()
        .enumerate()
        .map(|(i, raw)| (raw, i))
        .collect();

    let desc_loads = raw_desc_loads
        .into_iter()
        .filter_map(|(off, raw)| remap.get(&raw).map(|&idx| (off, idx)))
        .collect();
    let buffer_loads = raw_buffer_loads
        .into_iter()
        .filter_map(|(off, raw)| remap.get(&raw).map(|&idx| (off, idx)))
        .collect();

    TableCbvPlan {
        slot_count: remap.len(),
        desc_loads,
        buffer_loads,
    }
}

pub fn table_cbv_resources(used: &[UsedResource]) -> Vec<UsedResource> {
    used.iter()
        .copied()
        .filter(|u| u.kind == ResourceType::Cbv && u.root == RootType::Table && u.dwords == 4)
        .collect()
}
