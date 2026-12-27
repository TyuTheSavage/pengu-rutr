use std::collections::HashMap;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::pipeline::CodeBlob;
use pengvin_shader::gfx10::exec::Program;
use pengvin_shader::gfx10::samplers::{ImageStore, Value, image_stores, stores_an_image};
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
    pub words: Arc<[u32]>,
}

#[derive(Default)]
pub(super) struct ImageWrites {
    pub slots: Vec<(u8, u32)>,
    pub words: Vec<(u8, Box<[Value; 8]>)>,
    pub elsewhere: bool,
}

struct Found<T> {
    queued: AtomicBool,
    value: OnceLock<T>,
}

impl<T> Default for Found<T> {
    fn default() -> Self {
        Self { queued: AtomicBool::new(false), value: OnceLock::new() }
    }
}

struct Loads {
    slots: Box<[(Source, Offsets)]>,
    plan: &'static crate::vk::tape::warm::Plan,
}

#[derive(Default)]
pub(super) struct Tables {
    loads: Found<Loads>,
    writes: Found<ImageWrites>,
    stores: Found<bool>,
}

impl Tables {
    pub(super) fn get(self: &Arc<Self>, source: Source, shaders: impl FnOnce() -> Shaders) -> Option<&Offsets> {
        let loads = self.found(|t| &t.loads, shaders, loads)?;
        loads.slots.iter().find_map(|(from, offsets)| (*from == source).then_some(offsets))
    }

    #[inline]
    pub(super) fn plan(self: &Arc<Self>, shaders: impl FnOnce() -> Shaders) -> Option<&'static crate::vk::tape::warm::Plan> {
        self.found(|t| &t.loads, shaders, loads).map(|loads| loads.plan)
    }

    pub(super) fn image_writes(self: &Arc<Self>, shaders: impl FnOnce() -> Shaders) -> Option<&ImageWrites> {
        self.found(|t| &t.writes, shaders, image_writes)
    }

    pub(super) fn stores(self: &Arc<Self>, shaders: impl FnOnce() -> Shaders) -> Option<&bool> {
        self.found(|t| &t.stores, shaders, stores)
    }

    fn found<T: Send + Sync + 'static>(
        self: &Arc<Self>,
        of: fn(&Self) -> &Found<T>,
        shaders: impl FnOnce() -> Shaders,
        scan: fn(&Shaders) -> T,
    ) -> Option<&T> {
        let found = of(self);
        if let Some(value) = found.value.get() {
            return Some(value);
        }
        if !found.queued.load(Ordering::Relaxed) && !found.queued.swap(true, Ordering::Relaxed) {
            let tables = Arc::clone(self);
            let shaders = shaders();
            crate::d3d12x::compiler::scan_tables(move || {
                let _ = of(&tables).value.set(scan(&shaders));
            });
        }
        None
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

fn loads(shaders: &Shaders) -> Loads {
    let slots = fixed(shaders);
    let plan = super::warm_plans::plan(shaders, &slots);
    Loads { slots, plan }
}

fn fixed(shaders: &Shaders) -> Box<[(Source, Offsets)]> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let mut by = HashMap::<Source, Vec<u32>>::new();
    stages(shaders, |code, wave64, first| {
        for &(source, offset) in code.table_loads(wave64) {
            if let Some(user) = (source as u8).checked_sub(first) {
                by.entry(source & 0xff00 | u16::from(user)).or_default().push(offset);
            }
        }
    });
    by.into_iter()
        .map(|(source, mut words)| {
            words.sort_unstable();
            words.dedup();
            (source, Offsets { id: NEXT.fetch_add(1, Ordering::Relaxed), words: words.into() })
        })
        .collect()
}

#[inline]
pub(crate) fn peek(at: u64, out: &mut [u8]) -> bool {
    peek_slots(at, &[], out)
}

fn stages(shaders: &Shaders, mut each: impl FnMut(&CodeBlob, bool, u8)) {
    match shaders {
        Shaders::Compute(program) => each(&program.code, program.wave64, 0),
        Shaders::Graphics(stages) => {
            for (stage, code, opts) in stages.iter() {
                match stage {
                    HwStage::Ps => each(code, opts.wave64, 0),
                    HwStage::Ms => each(code, opts.wave64, if opts.ngg_es_verts != 0 { 8 } else { 0 }),
                    _ => {}
                }
            }
        }
    }
}

fn stores(shaders: &Shaders) -> bool {
    match shaders {
        Shaders::Compute(_) => true,
        Shaders::Graphics(stages) => stages.iter().any(|(_, code, _)| pengvin_shader::spirv::stores(&code.bytes())),
    }
}

fn image_writes(shaders: &Shaders) -> ImageWrites {
    let mut writes = ImageWrites::default();
    stages(shaders, |code, wave64, first| {
        let code = code.bytes();
        if !stores_an_image(&code) {
            return;
        }
        let Ok(program) = Program::new(&code, wave64) else {
            writes.elsewhere = true;
            return;
        };
        for store in image_stores(&program) {
            match store {
                ImageStore::Slot { user, offset } if user >= first => {
                    let slot = (user - first, offset);
                    if !writes.slots.contains(&slot) {
                        writes.slots.push(slot);
                    }
                }
                ImageStore::Words(words) => writes.words.push((first, words)),
                _ => writes.elsewhere = true,
            }
        }
    });
    writes
}

#[inline]
pub(super) fn peek_slots(at: u64, offsets: &[u32], out: &mut [u8]) -> bool {
    if at < 0x1_0000 || out.is_empty() || super::guarded() {
        return false;
    }
    pengvin_linux::mem::read_slots32(at as usize, offsets, out).is_ok()
}

pub(super) fn peek_rows(at: &[u64], out: &mut Vec<[u8; 32]>, lost: &mut Vec<bool>) {
    out.clear();
    out.resize(at.len(), [0; 32]);
    lost.clear();
    lost.resize(at.len(), false);
    let held = !super::guarded() && at.iter().all(|&at| at >= 0x1_0000);
    if held && pengvin_linux::mem::read_rows32(at, out) {
        return;
    }
    for ((&at, row), lost) in at.iter().zip(out).zip(lost) {
        *lost = !peek(at, row);
    }
}
