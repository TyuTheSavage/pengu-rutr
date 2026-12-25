use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::pipeline::CodeBlob;
use pengvin_shader::native::HwStage;

pub(super) enum Shaders {
    Compute(Arc<super::pipeline::CompactCompute>),
    Graphics(super::pipeline::GraphicsPrograms),
}

pub(super) type Source = u16;

pub(super) fn loaded(user: u8, dword: u32) -> Option<Source> {
    (dword < 0xff).then(|| u16::from(user) | (dword as u16 + 1) << 8)
}

pub(super) struct Offsets {
    pub id: u64,
    pub words: Box<[u32]>,
}

#[derive(Default)]
pub(super) struct Tables {
    queued: AtomicBool,
    slots: OnceLock<Box<[(Source, Offsets)]>>,
    plan: OnceLock<&'static crate::vk::tape::warm::Plan>,
}

impl Tables {
    pub(super) fn get(self: &Arc<Self>, source: Source, shaders: impl FnOnce() -> Shaders) -> Option<&Offsets> {
        if let Some(slots) = self.slots.get() {
            return slots.iter().find_map(|(from, offsets)| (*from == source).then_some(offsets));
        }
        self.queue(shaders);
        None
    }

    #[inline]
    pub(super) fn plan(self: &Arc<Self>, shaders: impl FnOnce() -> Shaders) -> Option<&'static crate::vk::tape::warm::Plan> {
        if let Some(&plan) = self.plan.get() {
            return Some(plan);
        }
        self.queue(shaders);
        None
    }

    fn queue(self: &Arc<Self>, shaders: impl FnOnce() -> Shaders) {
        if !self.queued.load(Ordering::Relaxed) && !self.queued.swap(true, Ordering::Relaxed) {
            let tables = Arc::clone(self);
            let shaders = shaders();
            crate::d3d12x::compiler::scan_tables(move || {
                let slots = tables.slots.get_or_init(|| fixed(&shaders));
                let _ = tables.plan.set(super::warm_plans::plan(&shaders, slots));
            });
        }
    }
}

fn scan(code: &[u8], wave64: bool, mut load: impl FnMut(Source, u32)) {
    use pengvin_shader::gfx10::{Fields, NULL, Operand, decode};
    let Ok(insts) = decode(code) else {
        return;
    };
    let Some(last) = insts.iter().rposition(|i| i.name().is_some_and(|n| n.starts_with("s_load_dword"))) else {
        return;
    };
    let mut origin: [Option<Source>; 128] = std::array::from_fn(|r| Some(r as Source));
    for inst in &insts[..=last] {
        if !inst.may_write_scalar() {
            continue;
        }
        let name = inst.name().unwrap_or("");
        let fields = inst.fields(wave64);
        let mut from = None;
        if let Fields::Smem {
            base: Operand::Scalar { code: base, .. },
            data: Some(Operand::Scalar { dwords, .. }),
            offset,
            soffset: Operand::Scalar { code: NULL, .. },
            ..
        } = fields
            && name.starts_with("s_load_dword")
            && (0..0x1_0000).contains(&offset)
            && let Some(source) = origin.get(base as usize).copied().flatten()
        {
            let offset = offset as u32;
            for slot in ((offset & !31)..offset + 4 * u32::from(dwords)).step_by(32) {
                load(source, slot);
            }
            from = u8::try_from(source).ok().map(|user| (user, offset / 4));
        }
        let (dst, carry) = match fields {
            Fields::Sop { dst: Some(Operand::Scalar { code: to, .. }), src, .. } if name == "s_mov_b32" => {
                let from = match src.first() {
                    Some(Operand::Scalar { code, .. }) => origin.get(*code as usize).copied().flatten(),
                    _ => None,
                };
                if let Some(o) = origin.get_mut(to as usize) {
                    *o = from;
                }
                continue;
            }
            Fields::Sop { dst, .. } | Fields::Flat { dst, .. } => (dst, None),
            Fields::Smem { data, .. } => (data, None),
            Fields::Valu(v) => (v.dst, v.carry),
            _ => continue,
        };
        for op in [dst, carry] {
            if let Some(Operand::Scalar { code, dwords }) = op {
                for r in code..code.saturating_add(dwords) {
                    if let Some(o) = origin.get_mut(r as usize) {
                        *o = from.and_then(|(user, first)| loaded(user, first + u32::from(r - code)));
                    }
                }
            }
        }
    }
}

pub(super) fn stage_loads(code: &[u8], wave64: bool) -> Box<[(Source, u32)]> {
    let mut slots = Vec::new();
    scan(code, wave64, |source, offset| slots.push((source, offset)));
    slots.into_boxed_slice()
}

fn fixed(shaders: &Shaders) -> Box<[(Source, Offsets)]> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let mut by = HashMap::<Source, Vec<u32>>::new();
    let mut add = |code: &CodeBlob, wave64: bool, first: u8| {
        for &(source, offset) in code.table_loads(wave64) {
            if let Some(user) = (source as u8).checked_sub(first) {
                by.entry(source & 0xff00 | u16::from(user)).or_default().push(offset);
            }
        }
    };
    match shaders {
        Shaders::Compute(program) => add(&program.code, program.wave64, 0),
        Shaders::Graphics(stages) => {
            for (stage, code, opts) in stages.iter() {
                match stage {
                    HwStage::Ps => add(code, opts.wave64, 0),
                    HwStage::Ms => add(code, opts.wave64, if opts.ngg_es_verts != 0 { 8 } else { 0 }),
                    _ => {}
                }
            }
        }
    }
    by.into_iter()
        .map(|(source, mut words)| {
            words.sort_unstable();
            words.dedup();
            (source, Offsets { id: NEXT.fetch_add(1, Ordering::Relaxed), words: words.into_boxed_slice() })
        })
        .collect()
}

#[inline]
pub(crate) fn peek(at: u64, out: &mut [u8]) -> bool {
    peek_slots(at, &[], out)
}

#[inline]
pub(super) fn peek_slots(at: u64, offsets: &[u32], out: &mut [u8]) -> bool {
    if at < 0x1_0000 || out.is_empty() || super::guarded() {
        return false;
    }
    pengvin_linux::mem::read_slots32(at as usize, offsets, out).is_ok()
}
