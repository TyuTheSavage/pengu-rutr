use std::sync::OnceLock;

use super::{CodeBlob, FixedState, GraphicsPrograms, HwStage, PipelineState, StageInputs, Staging, Targets, u32_at};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::d3d12x) enum Leaves {
    Nothing,
    Nearest { greater: bool, stencil: Option<u8>, colors: u32 },
    #[default]
    Ordered,
}

#[derive(Default)]
pub(super) struct Depth {
    leaves: [Leaves; 2],
    colors: Option<u32>,
    quiet: OnceLock<bool>,
}

impl Depth {
    pub(super) fn new(programs: &GraphicsPrograms, state: &FixedState) -> Self {
        let mut leaves = [false, true].map(|stencil| leaves(state, stencil));
        if matches!(leaves[1], Leaves::Nearest { stencil: Some(_), .. })
            && programs.iter().any(|(stage, _, opts)| *stage == HwStage::Ps && (opts.db_shader_control & 2 != 0 || opts.ps_z_format > 1))
        {
            leaves[1] = Leaves::Ordered;
        }
        Self {
            leaves,
            colors: colors(state, programs),
            ..Self::default()
        }
    }
}

fn colors(state: &FixedState, programs: &[(HwStage, CodeBlob, StageInputs)]) -> Option<u32> {
    const TARGET: usize = 40;
    const WRITES: usize = 36;
    let Some((_, _, pixel)) = programs.iter().find(|(stage, ..)| *stage == HwStage::Ps) else { return Some(0) };
    let exported = if pixel.ps_col_format | pixel.ps_shader_mask == 0 { u32::MAX } else { pixel.ps_shader_mask };
    let independent = u32_at(&state.blend, 4) != 0;
    let mut all = 0;
    for slot in (0..state.rtv_count.min(8) as usize).filter(|&slot| state.rtv_formats[slot] != 0) {
        let at = 8 + if independent { TARGET * slot } else { 0 };
        let own = u32::from(state.blend[at + WRITES]) & 15 & exported >> (4 * slot);
        if own != 0 && (u32_at(&state.blend, at) != 0 || u32_at(&state.blend, at + 4) != 0) {
            return None;
        }
        all |= own << (4 * slot);
    }
    Some(all)
}

fn leaves(state: &FixedState, stencil: bool) -> Leaves {
    const KEEP: u32 = 1;
    const ALWAYS: u32 = 8;
    let word = |at| u32_at(&state.depth, at);
    if state.depth_bounds {
        return Leaves::Ordered;
    }
    let stencil = if !stencil || word(12) == 0 {
        None
    } else if state.replaces_stencil_on_depth_pass() {
        Some(state.depth[17]).filter(|&mask| mask != 0)
    } else if word(32) == ALWAYS && word(48) == ALWAYS && [20, 24, 28, 36, 40, 44].into_iter().all(|at| word(at) == KEEP) {
        None
    } else {
        return Leaves::Ordered;
    };
    match (word(0) != 0, word(4) != 0, word(8)) {
        (false, ..) if stencil.is_none() => Leaves::Nothing,
        (true, true, 2 | 4) => Leaves::Nearest { greater: false, stencil, colors: 0 },
        (true, true, 5 | 7) => Leaves::Nearest { greater: true, stencil, colors: 0 },
        _ => Leaves::Ordered,
    }
}

pub(super) fn colors_the_nearest(state: &FixedState, programs: &[(HwStage, CodeBlob, StageInputs)], targets: &Targets) -> Option<bool> {
    const ALWAYS: u32 = 8;
    let word = |at| u32_at(&state.depth, at);
    if state.depth_bounds || word(0) == 0 || word(4) == 0 || colors(state, programs).is_none_or(|colors| colors == 0) {
        return None;
    }
    let front = [state.depth[16], state.depth[17]];
    let back = state.stencil_back_masks.unwrap_or(front);
    let stencil_holds = targets.stencil == 0
        || word(12) == 0
        || word(32) == ALWAYS && word(48) == ALWAYS
        || (front[0] | back[0]) & (front[1] | back[1]) == 0;
    match word(8) {
        _ if !stencil_holds => None,
        4 => Some(false),
        7 => Some(true),
        _ => None,
    }
}

impl PipelineState {
    pub(in crate::d3d12x) fn leaves(&self, targets: &Targets) -> Leaves {
        let written = match targets.count {
            0 => Some(0),
            count => self.depth.colors.map(|colors| colors & u32::MAX >> (32 - 4 * u32::from(count.min(8)))),
        };
        match (self.depth.leaves[usize::from(targets.stencil != 0)], written) {
            (Leaves::Nearest { greater, stencil, .. }, Some(colors)) if self.quiet() => Leaves::Nearest { greater, stencil, colors },
            (Leaves::Nothing, Some(0)) if self.quiet() => Leaves::Nothing,
            _ => Leaves::Ordered,
        }
    }

    pub(super) fn quiet(&self) -> bool {
        *self.depth.quiet.get_or_init(|| {
            self.graphics_template().is_some_and(|t| {
                t.programs.iter().all(|(_, code, _)| !pengvin_shader::spirv::stores(&code.bytes()))
            })
        })
    }
}

impl Staging<'_> {
    pub(super) fn takes_table(&self) -> bool {
        self.staged.iter().all(super::Linked::takes_row)
    }
}

pub(in crate::d3d12x) fn takes_table(pso: &PipelineState, targets: &Targets) -> bool {
    pso.graphics_template().is_some_and(|t| t.staging(targets).takes_table())
}
