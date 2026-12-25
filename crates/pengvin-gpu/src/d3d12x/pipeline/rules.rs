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
        if !matches!(opcode, 2..=4) {
            continue;
        }
        let bytes = u32::from_le_bytes(pair[1]) & 0x1f_ffff;
        if bytes & 0x10_0003 != 0 {
            continue;
        }
        let first = bytes / 4;
        offsets.extend((first..first + (1 << opcode)).step_by(4));
    }
    offsets.sort_unstable();
    offsets.dedup();
    offsets
}

pub(super) fn key_options(recipe: &Recipe<'_>) -> Option<ShaderOptions> {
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
    views.retain(|view| offsets.binary_search(&view.table_offset_dwords).is_ok());
    views.sort_by_key(|view| (view.user_data, view.table_offset_dwords));
    for view in views {
        view.lower_bound = 0;
        view.slot = 0;
        if view.dwords == 8 || view.kind == ResourceType::Cbv {
            view.stride = 0;
        }
    }
    Some(options)
}
