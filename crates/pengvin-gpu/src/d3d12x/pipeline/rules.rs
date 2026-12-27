use super::{HwStage, Program, Recipe};
use pengvin_shader::{ResourceType, ShaderOptions};
use smallvec::SmallVec;

fn view_offsets(code: &[u8]) -> SmallVec<[u32; 16]> {
    let mut offsets = SmallVec::new();
    for pair in code.as_chunks::<4>().0.windows(2) {
        let word = u32::from_le_bytes(pair[0]);
        if word >> 26 != 0x3d {
            continue;
        }
        let opcode = word >> 18 & 0xff;
        if opcode > 4 {
            continue;
        }
        let first = (u32::from_le_bytes(pair[1]) << 11) as i32 >> 13;
        let end = first + (1 << opcode);
        if end > 0 {
            offsets.extend(first.max(0) as u32..end as u32);
        }
    }
    offsets.sort_unstable();
    offsets.dedup();
    offsets
}

pub(super) fn key_options(recipe: &Recipe<'_>, hash: &mut blake3::Hasher) -> Option<ShaderOptions> {
    let original = &recipe.options;
    if !original.target.nvk_texel_slots
        || !original.target.nvk_vectors
        || !original.target.nvk_ir
        || !original.target.nvk_constants
        || original.table_views.is_empty()
        || original.table_views.len() >= usize::from(u16::MAX)
        || recipe.code.is_empty()
        || !matches!(recipe.program, Program::Title)
        || !matches!(recipe.stage, HwStage::Cs | HwStage::Ps | HwStage::Ms)
        || original.variants.is_some()
        || original.harness.is_some()
        || original.probe.is_some()
    {
        return None;
    }
    let offsets = view_offsets(&recipe.code);
    let mut options = original.clone();
    let views = &mut options.table_views;
    let extents = original.target.lane_ir && original.target.tunes(18);
    let mut tables = [0u8; 64];
    views.retain(|view| {
        let user = usize::from(view.user_data);
        let flags = 1 | (u8::from(view.kind == ResourceType::Uav) << 1);
        tables[user / 4] |= flags << (2 * (user % 4));
        extents && view.dwords == 4 && matches!(view.kind, ResourceType::Cbv | ResourceType::Srv | ResourceType::Uav)
            || offsets.binary_search(&view.table_offset_dwords).is_ok()
    });
    hash.update(b"nvk-table-access-v1");
    hash.update(&tables);
    views.sort_by_key(|view| (view.user_data, view.table_offset_dwords));
    for view in views {
        view.lower_bound = 0;
        view.slot = 0;
    }
    Some(options)
}
