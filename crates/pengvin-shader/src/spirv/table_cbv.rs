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
    Derived { slot: u16, part: Part },
    Unknown,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Part {
    Stride,
    Step,
    Bytes,
    High,
    Modes,
    Raw,
}

#[derive(Default)]
pub(crate) struct TableCbvPlan {
    pub slot_count: usize,
    pub desc_loads: HashMap<usize, usize>,
    pub buffer_loads: HashMap<usize, usize>,
}

impl TableCbvPlan {
    pub(super) fn leave<T>(&mut self, sites: &HashMap<usize, T>) {
        if sites.is_empty() {
            return;
        }
        self.buffer_loads.retain(|at, _| !sites.contains_key(at));
        let used: HashSet<usize> = self.buffer_loads.values().copied().collect();
        self.desc_loads.retain(|_, slot| used.contains(slot));
    }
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

fn derived(st: &[Tag; 106], name: &str, src: &[Operand]) -> Option<Tag> {
    let [a, b] = src else { return None };
    let tag = |op: &Operand| match *op {
        Operand::Scalar { code, dwords: 1 } => st.get(usize::from(code)).copied(),
        _ => None,
    };
    let (slot, part) = match (name, tag(a), tag(b), *a, *b) {
        ("s_bfe_u32", Some(Tag::View { slot, word: 1 }), _, _, Operand::Literal(0x000e_0010)) => (slot, Part::Stride),
        ("s_max_u32", Some(Tag::Derived { slot, part: Part::Stride }), _, _, Operand::Const(129)) => (slot, Part::Step),
        ("s_mul_i32", Some(Tag::View { slot, word: 2 }), Some(Tag::Derived { slot: other, part: Part::Step }), ..)
        | ("s_mul_i32", Some(Tag::Derived { slot: other, part: Part::Step }), Some(Tag::View { slot, word: 2 }), ..)
            if slot == other => (slot, Part::Bytes),
        ("s_and_b32", Some(Tag::View { slot, word: 1 }), _, _, Operand::Literal(0xc000_ffff))
        | ("s_and_b32", _, Some(Tag::View { slot, word: 1 }), Operand::Literal(0xc000_ffff), _) => (slot, Part::High),
        ("s_and_b32", Some(Tag::View { slot, word: 3 }), _, _, Operand::Literal(0xcfff_ffff))
        | ("s_and_b32", _, Some(Tag::View { slot, word: 3 }), Operand::Literal(0xcfff_ffff), _) => (slot, Part::Modes),
        ("s_or_b32", Some(Tag::Derived { slot, part: Part::Modes }), _, _, Operand::Literal(0x3000_0000))
        | ("s_or_b32", _, Some(Tag::Derived { slot, part: Part::Modes }), Operand::Literal(0x3000_0000), _) => (slot, Part::Raw),
        _ => return None,
    };
    Some(Tag::Derived { slot, part })
}

fn derived_slot(st: &[Tag; 106], rsrc: u8) -> Option<u16> {
    let r = usize::from(rsrc);
    let &[Tag::View { slot, word: 0 }, high, bytes, raw] = st.get(r..r + 4)? else { return None };
    let part = |tag, part| tag == Tag::Derived { slot, part };
    (part(high, Part::High) && part(bytes, Part::Bytes) && part(raw, Part::Raw)).then_some(slot)
}

fn entry_tags(opts: &ShaderOptions, first_user_sgpr: u8) -> [Tag; 106] {
    user_sgprs(opts, first_user_sgpr).map(|user| user.map_or(Tag::Unknown, Tag::User))
}

pub(super) fn user_sgprs(opts: &ShaderOptions, first_user_sgpr: u8) -> [Option<u8>; 106] {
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

    let mut entry = [None; 106];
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
            entry[usize::from(reg)] = Some(s);
        }
    }

    entry
}

pub fn root_views(used: &[UsedResource]) -> Vec<UsedResource> {
    let samplers = used.iter().copied().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Sampler && u.dwords == 4);
    table_views(used).into_iter().chain(samplers).collect()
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
    pub slot: u16,
    pub view: View,
    pub immutable: bool,
}

#[derive(Clone, Copy)]
pub(super) struct TableLoad {
    pub at: usize,
    pub user_data: u8,
    pub first: u32,
    pub dwords: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Source {
    pub kind: Option<ResourceType>,
    pub stride: u32,
    pub raw: bool,
    pub immutable: bool,
}

impl Source {
    pub(super) fn constant(self) -> bool {
        self.kind == Some(ResourceType::Cbv)
    }

    pub(super) fn base_align(self, offset: u32) -> u32 {
        match self.stride {
            _ if self.constant() => 16,
            0 => offset.min(4),
            1 => 4,
            stride => 1 << stride.trailing_zeros().min(2),
        }
    }

    pub(super) fn length_step(self) -> u32 {
        match self.stride {
            _ if self.constant() => 16,
            0 => 1,
            1 => 4,
            stride => stride,
        }
    }
}

#[derive(Default)]
pub(super) struct Views {
    pub tables: Vec<TableLoad>,
    pub buffers: HashMap<usize, Binding>,
    pub sources: HashMap<usize, Source>,
    pub low_pointers: HashSet<usize>,
    pub table_pointers: HashSet<usize>,
    pub images: HashMap<usize, bool>,
}

pub(super) fn views(cfg: &Cfg, opts: &ShaderOptions, first: u8) -> Views {
    let mut out = Views::default();
    if !opts.knows_views() || cfg.blocks.is_empty() || opts.table_views.len() >= usize::from(u16::MAX) {
        return out;
    }
    let resource = |slot: u16| opts.table_views.get(usize::from(slot));
    let mut anonymous = HashMap::new();
    if opts.null_window() {
        let loads = cfg.blocks.iter().flat_map(|block| &block.insts)
            .filter(|inst| matches!(inst.name(), Some("s_load_dwordx4" | "s_load_dwordx8" | "s_load_dwordx16")));
        for (index, inst) in loads.enumerate() {
            if let Ok(slot) = u16::try_from(opts.table_views.len() + 2 * index)
                && slot < u16::MAX - 2
            {
                anonymous.insert(inst.offset, slot);
            }
        }
    }
    let mut slots = HashMap::new();
    for (index, u) in opts.table_views.iter().enumerate() {
        slots.entry((u.user_data, u.table_offset_dwords))
            .and_modify(|slot| *slot = u16::MAX)
            .or_insert(index as u16);
    }
    let tables: HashSet<u8> = opts.table_views.iter().map(|u| u.user_data).collect();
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
                *word = match (slots.get(&(ud, offset)), anonymous.get(&inst.offset)) {
                    (Some(&slot), _) if opts.table_views[slot as usize].dwords == 8 => Tag::View { slot, word: (i % 8) as u8 },
                    (None, Some(&slot)) => Tag::View { slot: slot + (i / 8) as u16, word: (i % 8) as u8 },
                    _ => Tag::Unknown,
                };
            }
        } else if let Fields::Smem { data: Some(Operand::Scalar { code, dwords }), base: Operand::Scalar { code: base, .. }, offset, soffset, .. } = fields
            && let Some(&slot) = anonymous.get(&inst.offset)
            && let Some(&[Tag::User(ud), Tag::Zero]) = state.get(usize::from(base)..usize::from(base) + 2)
            && (dwords > 4 || offset < 0 || offset % 4 != 0
                || !matches!(soffset, Operand::Scalar { code: NULL, .. } | Operand::Const(128))
                || !slots.contains_key(&(ud, offset as u32 / 4)))
            && let Some(dst) = state.get_mut(usize::from(code)..usize::from(code) + usize::from(dwords))
        {
            for (i, word) in dst.iter_mut().enumerate() {
                *word = Tag::View { slot: slot + (i / 8) as u16, word: (i % 8) as u8 };
            }
        } else if let Fields::Sop { dst: Some(Operand::Scalar { code, dwords: 1 }), src, .. } = &fields
            && let Some(dst) = state.get(usize::from(*code)).and_then(|_| derived(state, name, src))
        {
            state[usize::from(*code)] = dst;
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
                        && let Some(resource) = resource(slot)
                        && resource.dwords == 8
                        && (4..dwords).all(|word| state.get(code as usize + word as usize) == Some(&Tag::View { slot, word }))
                    {
                        out.images.insert(inst.offset, resource.kind == ResourceType::Uav);
                    }
                    None
                }
                Fields::Smem {
                    data: Some(Operand::Scalar { dwords, .. }),
                    base: Operand::Scalar { code, .. },
                    offset,
                    soffset: Operand::Scalar { code: NULL, .. } | Operand::Const(128),
                    ..
                } if name.starts_with("s_load_dword") && offset >= 0 && offset % 4 == 0 => {
                    if let Some(&[Tag::User(user_data), Tag::Zero]) = state.get(usize::from(code)..usize::from(code) + 2)
                        && tables.contains(&user_data)
                    {
                        out.tables.push(TableLoad { at: inst.offset, user_data, first: offset as u32 / 4, dwords });
                    }
                    None
                }
                _ => None,
            };
            match inst.fields(opts.wave64) {
                Fields::Smem { base: Operand::Scalar { code, dwords: 2 }, .. }
                    if name.starts_with("s_load_dword") && state.get(usize::from(code) + 1) == Some(&Tag::Zero) =>
                {
                    out.low_pointers.insert(inst.offset);
                    if matches!(state[usize::from(code)], Tag::User(_)) {
                        out.table_pointers.insert(inst.offset);
                    }
                }
                Fields::Smem { base: Operand::Scalar { code, dwords: 4 }, .. }
                | Fields::Buffer { rsrc: Operand::Scalar { code, .. }, .. } => {
                    let whole = proven_slot(&state, code);
                    let slot = whole.or_else(|| derived_slot(&state, code));
                    let raw = whole.is_none();
                    let source = match slot.map(resource) {
                        Some(Some(resource)) if resource.dwords == 4 => Some(Source {
                            kind: Some(resource.kind),
                            stride: resource.stride,
                            raw: raw || resource.stride == 1,
                            immutable: resource.kind != ResourceType::Uav && match inst.fields(opts.wave64) {
                                Fields::Buffer { cache, .. } | Fields::Smem { cache, .. } => cache == Default::default(),
                                _ => false,
                            },
                        }),
                        Some(None) => Some(Source { kind: None, stride: 0, raw, immutable: false }),
                        _ => None,
                    };
                    if let Some(source) = source {
                        out.sources.insert(inst.offset, source);
                    }
                }
                _ => {}
            }
            if let Some(Operand::Scalar { code, dwords: 4 }) = rsrc
                && let Some(slot) = proven_slot(&state, code)
                && let Some(&resource) = resource(slot)
                && resource.dwords == 4
            {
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
                out.buffers.insert(inst.offset, Binding { slot, view, immutable });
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
