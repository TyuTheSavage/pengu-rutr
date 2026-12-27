use std::collections::{HashMap, HashSet};

use crate::gfx10::effects::Effects;
use crate::gfx10::{Fields, Instruction, NULL, Operand};
use crate::native::{ResourceType, UsedResource};

use super::ShaderOptions;
use super::cfg::Cfg;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum From {
    User(u8),
    Zero,
    Near(u8),
    View { user: u8, at: u32, word: u8 },
    Any { user: u8, word: u8 },
    Stride { user: u8, at: u32 },
    Bytes { user: u8, at: u32 },
    Other,
}

#[derive(Clone, Copy)]
pub(super) struct Even {
    pub base: u32,
    pub limit: u32,
    pub element: Option<u32>,
}

#[derive(Default)]
pub(super) struct Origins {
    pub steady: HashSet<usize>,
    pub sampled: HashSet<usize>,
    pub even: HashMap<usize, Even>,
    pub descriptors: HashSet<usize>,
    pub images: HashSet<usize>,
    pub strides: HashMap<usize, u32>,
}

struct Tables<'a>(&'a [UsedResource]);

impl Tables<'_> {
    fn has(&self, user: u8) -> bool {
        self.0.iter().any(|u| u.user_data == user)
    }

    fn stride(&self, user: u8, at: u32) -> Option<u32> {
        let mut strides = self.0.iter().filter(|u| u.user_data == user && u.table_offset_dwords == at && u.kind != ResourceType::Cbv).map(|u| u.stride);
        let first = strides.next().filter(|stride| (4..=0x3fff).contains(stride) && stride % 4 == 0)?;
        strides.all(|stride| stride == first).then_some(first)
    }

    fn even(&self, base: From, records: From) -> Option<Even> {
        let From::View { user, at, .. } = base else { return None };
        let stride = self.stride(user, at)?;
        let step = 1 << stride.trailing_zeros().min(4);
        let bytes = records == From::Bytes { user, at };
        Some(Even { base: step, limit: if bytes { step } else { 1 }, element: bytes.then_some(stride) })
    }

    fn written(&self, from: From) -> Option<bool> {
        let is_uav = |u: &UsedResource| u.kind == ResourceType::Uav;
        match from {
            From::View { user, at, .. } => {
                let mut kinds = self.0.iter().filter(|u| u.user_data == user && u.table_offset_dwords == at).map(is_uav);
                let first = kinds.next()?;
                kinds.all(|kind| kind == first).then_some(first)
            }
            From::Any { user, .. } if self.has(user) => {
                (!self.0.iter().any(|u| u.user_data == user && is_uav(u))).then_some(false)
            }
            _ => None,
        }
    }
}

fn user_sgpr(opts: &ShaderOptions, first: u8) -> [From; 106] {
    super::table_cbv::user_sgprs(opts, first).map(|user| user.map_or(From::Other, From::User))
}

const SCC: u8 = 253;

fn step(state: &mut [From; 106], inst: &Instruction, wave64: bool) -> bool {
    let name = inst.name().unwrap_or("");
    if name.is_empty() || name.starts_with("s_movreld_") {
        state.fill(From::Other);
        return false;
    }
    let fields = inst.fields(wave64);
    let read = |state: &[From; 106], op: &Operand, k: u8| match *op {
        Operand::Const(128) | Operand::Literal(0) | Operand::Scalar { code: SCC, .. } => From::Zero,
        Operand::Scalar { code, .. } => state.get(usize::from(code) + usize::from(k)).copied().unwrap_or(From::Other),
        _ => From::Other,
    };
    let mut found: Vec<(usize, From)> = Vec::new();
    let mut table = false;
    match &fields {
        Fields::Sop { dst: Some(Operand::Scalar { code, dwords }), src, .. } => {
            let at = usize::from(*code);
            let first = src.first();
            match (name, first) {
                ("s_mov_b32", Some(op)) => found.push((at, read(state, op, 0))),
                ("s_mov_b64", Some(op)) if *dwords == 2 => {
                    let wide = matches!(op, Operand::Scalar { .. });
                    found.extend([(at, read(state, op, 0)), (at + 1, if wide { read(state, op, 1) } else { read(state, op, 0) })]);
                }
                ("s_add_u32", Some(_)) => {
                    let of = |k: usize| src.get(k).map_or(From::Other, |op| read(state, op, 0));
                    let near = |a: From| match a {
                        From::User(user) | From::Near(user) => Some(user),
                        _ => None,
                    };
                    match (of(0), of(1)) {
                        (From::Zero, From::Zero) => found.push((at, From::Zero)),
                        (a, b) => match (near(a), near(b)) {
                            (Some(user), None) | (None, Some(user)) => found.push((at, From::Near(user))),
                            _ => {}
                        },
                    }
                }
                ("s_bfe_u32", Some(op)) => {
                    if let From::View { user, at: slot, word: 1 } = read(state, op, 0)
                        && matches!(src.get(1), Some(Operand::Literal(0x000e_0010)))
                    {
                        found.push((at, From::Stride { user, at: slot }));
                    }
                }
                ("s_max_u32", Some(_)) => {
                    let one = src.iter().any(|op| matches!(op, Operand::Const(129) | Operand::Literal(1)));
                    let stride = src.iter().map(|op| read(state, op, 0)).find(|from| matches!(from, From::Stride { .. }));
                    found.extend(stride.filter(|_| one).map(|from| (at, from)));
                }
                ("s_mul_i32", Some(_)) => {
                    let of = |k: usize| src.get(k).map_or(From::Other, |op| read(state, op, 0));
                    if let (From::View { user, at: slot, word: 2 }, From::Stride { user: u, at: a })
                    | (From::Stride { user: u, at: a }, From::View { user, at: slot, word: 2 }) = (of(0), of(1))
                        && (user, slot) == (u, a)
                    {
                        found.push((at, From::Bytes { user, at: slot }));
                    }
                }
                ("s_addc_u32", Some(_)) if src.iter().all(|op| read(state, op, 0) == From::Zero) => found.push((at, From::Zero)),
                ("s_and_b32", Some(_)) if src.iter().any(|op| matches!(op, Operand::Literal(mask) if mask & 0xffff == 0xffff)) => {
                    let kept = src.iter().map(|op| read(state, op, 0)).find(|from| {
                        matches!(from, From::View { word: 1, .. } | From::Any { word: 1, .. })
                    });
                    found.extend(kept.map(|from| (at, from)));
                }
                _ => {}
            }
        }
        Fields::Smem { data: Some(Operand::Scalar { code, dwords }), base: Operand::Scalar { code: base, .. }, offset, soffset, .. }
            if name.starts_with("s_load_dwordx") && *offset >= 0 && offset % 16 == 0 =>
        {
            let base = usize::from(*base);
            let still = matches!(soffset, Operand::Scalar { code: NULL, .. } | Operand::Const(128));
            let from = state.get(base).copied().unwrap_or(From::Other);
            let from = if state.get(base + 1) == Some(&From::Zero) { from } else { From::Other };
            let known = |k: u8| match from {
                From::User(user) if still => From::View { user, at: *offset as u32 / 4 + u32::from(k & !7), word: k & 7 },
                From::User(user) | From::Near(user) => From::Any { user, word: k & 7 },
                _ => From::Other,
            };
            table = *dwords >= 4 && matches!(from, From::User(_) | From::Near(_));
            found.extend((0..*dwords).map(|k| (usize::from(*code) + usize::from(k), known(k))));
        }
        _ => {}
    }
    for reg in Effects::of(inst, &fields, wave64).sgpr.write.regs() {
        if reg < 106 {
            state[reg] = From::Other;
        }
    }
    for (reg, from) in found {
        if reg < 106 {
            state[reg] = from;
        }
    }
    table
}

fn base_of(state: &[From; 106], rsrc: u8) -> From {
    let at = usize::from(rsrc);
    match (state.get(at), state.get(at + 1)) {
        (Some(&from @ From::View { user, at, word: 0 }), Some(&From::View { user: u, at: a, word: 1 })) if (user, at) == (u, a) => from,
        (Some(&from @ From::Any { user, word: 0 }), Some(&From::Any { user: u, word: 1 })) if user == u => from,
        _ => From::Other,
    }
}

fn whole(state: &[From; 106], rsrc: u8) -> bool {
    let words = state.get(usize::from(rsrc)..usize::from(rsrc) + 8);
    words.is_some_and(|words| match words[0] {
        From::View { user, at, word: 0 } => (0..8).all(|k| words[usize::from(k)] == From::View { user, at, word: k }),
        From::Any { user, word: 0 } => (0..8).all(|k| words[usize::from(k)] == From::Any { user, word: k }),
        _ => false,
    })
}

pub(super) fn analyze(cfg: &Cfg, opts: &ShaderOptions, first: u8) -> Origins {
    let mut out = Origins::default();
    if cfg.blocks.is_empty() {
        return out;
    }
    let tables = Tables(&opts.table_views);
    let ins = cfg.scalar_inputs(user_sgpr(opts, first), From::Other, |state, inst| {
        step(state, inst, opts.wave64);
    }, |a, b| if a == b { a } else { From::Other });
    let mut loads = Vec::new();
    let mut told = true;
    let mut writes = false;
    for (block, state) in cfg.blocks.iter().zip(ins) {
        let Some(mut state) = state else { continue };
        for inst in &block.insts {
            let name = inst.name().unwrap_or("");
            let fields = inst.fields(opts.wave64);
            if let Fields::Image { rsrc: Operand::Scalar { code, .. }, r128: false, .. } = &fields
                && whole(&state, *code)
            {
                out.images.insert(inst.offset);
            }
            match &fields {
                Fields::Buffer { rsrc: Operand::Scalar { code, .. }, cache, lds, .. } => {
                    let from = base_of(&state, *code);
                    let records = state.get(usize::from(*code) + 2).copied().unwrap_or(From::Other);
                    if let Some(even) = tables.even(from, records) {
                        out.even.insert(inst.offset, even);
                    }
                    if name.starts_with("buffer_store") || name.starts_with("buffer_atomic") || name.starts_with("tbuffer_store") {
                        writes = true;
                        told &= tables.written(from) == Some(true);
                    } else if tables.written(from) == Some(false) {
                        out.sampled.insert(inst.offset);
                    }
                    if name.starts_with("buffer_load") && *cache == Default::default() && !lds {
                        loads.push((inst.offset, from));
                    }
                }
                _ => {
                    if name.is_empty() || Effects::of(inst, &fields, opts.wave64).memory.write.any() && !name.starts_with("ds_") && !name.starts_with("image_") {
                        writes = true;
                        told = false;
                    }
                }
            }
            if step(&mut state, inst, opts.wave64) {
                out.descriptors.insert(inst.offset);
            }
            if name == "s_bfe_u32"
                && let Fields::Sop { dst: Some(Operand::Scalar { code, .. }), .. } = fields
                && let Some(&From::Stride { user, at }) = state.get(usize::from(code))
                && let Some(stride) = tables.stride(user, at)
            {
                out.strides.insert(inst.offset, stride);
            }
        }
    }
    for (at, from) in loads {
        let steady = match tables.written(from) {
            Some(written) => !written || !writes,
            None => !writes || told && matches!(from, From::Any { user, .. } if !tables.has(user)),
        };
        if steady {
            if tables.written(from).is_none() {
                out.sampled.insert(at);
            }
            out.steady.insert(at);
        }
    }
    out
}
