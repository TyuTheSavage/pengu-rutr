use std::collections::{BTreeMap, HashSet};
use std::sync::Mutex;

use super::crumbs::{Offsets, Shaders, Source};
use super::kernels::{self, Kernel};
use crate::vk::tape::warm::{self, ENTITY, MATERIAL, Mesh, Plan, Slots};
use pengvin_shader::native::HwStage;

const SCENE: u8 = 8;
const OWN: u8 = 9;
const SIDE: u8 = 10;
const MESH_WORDS: u8 = 16;
const PIXEL_WORDS: u8 = 32;
const SLOT: u32 = 32;
const MATERIAL_SLOT: u32 = 0xac0 / SLOT;
const ENTITY_SLOT: u32 = 0xb20 / SLOT;
const PIECE: usize = 16;

pub(super) fn make_ready() {
    if let Some(vk) = super::backend::get()
        && vk.host_gfx == pengvin_shader::HostGfx::Gfx12
        && vk.ctx.host().title_memory() == crate::vk::host::TitleMemory::Identity
        && let Some(kernel) = kernels::bound(Kernel::Warm)
    {
        warm::with(kernel.shaders()[0]);
    }
    if let Some(kernel) = kernels::bound(Kernel::Twin) {
        crate::vk::tape::twin::with(kernel.shaders()[0]);
    }
}

fn kept(plan: Plan) -> &'static Plan {
    static KEPT: Mutex<Option<HashSet<&'static Plan>>> = Mutex::new(None);
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    let kept = kept.get_or_insert_default();
    if let Some(&same) = kept.get(&plan) {
        return same;
    }
    let plan: &'static Plan = Box::leak(Box::new(plan));
    kept.insert(plan);
    plan
}

fn take(slots: &mut Vec<u32>, below: u32) -> [u32; 2] {
    let mut mask = 0u64;
    slots.retain(|&slot| {
        let taken = slot < below;
        mask |= u64::from(taken) << (slot & 63);
        !taken
    });
    [mask as u32, (mask >> 32) as u32]
}

pub(super) fn plan(shaders: &Shaders, tables: &[(Source, Offsets)]) -> &'static Plan {
    let has = |stage: HwStage, words: u8| match shaders {
        Shaders::Compute(_) => false,
        Shaders::Graphics(stages) => stages.iter().any(|(own, _, opts)| *own == stage && opts.user_sgprs >= words),
    };
    let mesh = has(HwStage::Ms, MESH_WORDS);
    let first = if mesh || matches!(shaders, Shaders::Compute(_)) { 0 } else { PIXEL_WORDS };
    let mut slots: BTreeMap<u8, Vec<u32>> = tables
        .iter()
        .filter_map(|(source, offsets)| {
            let user = u8::try_from(*source).ok()?;
            if user >= PIXEL_WORDS {
                return None;
            }
            Some((user, offsets.words.iter().map(|offset| offset / SLOT).collect()))
        })
        .collect();
    let mut plan = Plan::default();
    if mesh {
        let scene = slots.get(&SCENE).map_or(&[][..], |slots| slots);
        let how = |slot: u32, bit: u32| if scene.contains(&slot) { bit } else { 0 };
        let how = how(ENTITY_SLOT, ENTITY) | how(MATERIAL_SLOT, MATERIAL);
        let own = slots.get_mut(&OWN).map_or([0; 2], |slots| take(slots, 64));
        let side = slots.get_mut(&SIDE).map_or([0; 2], |slots| take(slots, 32));
        plan.mesh = Some(Mesh { own, side: side[0], how });
    }
    for (user, mut slots) in slots {
        slots.sort_unstable();
        slots.dedup();
        for block in slots.chunk_by(|a, b| a / 64 == b / 64) {
            for piece in block.chunks(PIECE) {
                let mask = piece.iter().fold(0u64, |mask, slot| mask | 1 << (slot % 64));
                plan.tables.push(Slots {
                    word: first + user,
                    first: (piece[0] / 64 * 64) as u16,
                    mask: [mask as u32, (mask >> 32) as u32],
                });
            }
        }
    }
    kept(plan)
}
