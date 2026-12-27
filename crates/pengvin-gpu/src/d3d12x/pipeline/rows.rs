use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

use pengvin_shader::HostGfx;
use pengvin_shader::recode::table;

use super::{CodeBlob, GraphicsPrograms, HwStage, Linked, PipelineState, StageInputs, Targets, backend};

#[derive(Default)]
pub(super) struct Rows {
    fits: bool,
    refused: AtomicBool,
    reads: OnceLock<Option<Reads>>,
}

#[derive(Clone, Copy)]
pub(in crate::d3d12x) struct Reads {
    pub mesh: u32,
    pub pixel: Option<u32>,
}

impl Rows {
    pub(super) fn new(programs: &GraphicsPrograms) -> Self {
        let fits = matches!(&**programs, [(HwStage::Ms, ..)] | [(HwStage::Ms, ..), (HwStage::Ps, ..)] | [(HwStage::Ps, ..), (HwStage::Ms, ..)]);
        Self { fits, ..Self::default() }
    }
}

pub(super) fn parameter(programs: &[(HwStage, CodeBlob, StageInputs)], targets: &Targets) -> Option<u8> {
    if !targets.mesh_table || programs.len() == 1 {
        return None;
    }
    let (_, code, _) = programs.iter().find(|(stage, ..)| *stage == HwStage::Ms)?;
    pengvin_shader::recode::free_parameter(&code.bytes())
}

impl Linked<'_> {
    pub(super) fn takes_row(&self) -> bool {
        if self.recipe.options.target.nvk_ir {
            return self.recipe.stage == HwStage::Ms && !self.recipe.options.target.mesh_via_compute && self.translates();
        }
        self.recodes() && (self.recipe.stage != HwStage::Ps || self.recipe.options.row_param.is_some())
    }
}

fn reads(pso: &PipelineState) -> Option<Reads> {
    const MESH_USER: u8 = 8;
    if !pso.quiet() {
        return None;
    }
    let t = pso.graphics_template()?;
    let mut reads = Reads { mesh: 0, pixel: None };
    for (stage, code, opts) in t.programs.iter() {
        let live = pengvin_shader::spirv::live_in_sgprs(&code.bytes(), opts.wave64).ok()?;
        let first = if *stage == HwStage::Ms { MESH_USER } else { 0 };
        let words = live.into_iter().filter_map(|r| r.checked_sub(first)).filter(|&w| w < opts.user_sgprs.min(32));
        let words = words.fold(0u32, |all, w| all | 1 << w);
        if *stage == HwStage::Ms { reads.mesh = words } else { reads.pixel = Some(words) }
    }
    let given = (1u32 << table::WORDS.end) - (1 << table::WORDS.start);
    (reads.pixel.unwrap_or(0) & !given == 0 && reads.mesh >> table::WORDS.end == 0).then_some(reads)
}

impl PipelineState {
    #[inline]
    pub(in crate::d3d12x) fn row_reads(&self) -> Option<Reads> {
        if !self.rows.fits || self.rows.refused.load(Ordering::Relaxed) {
            return None;
        }
        *self.rows.reads.get_or_init(|| reads(self))
    }

    #[cold]
    pub(in crate::d3d12x) fn refuse_rows(&self) {
        self.rows.refused.store(true, Ordering::Relaxed);
    }
}

pub(in crate::d3d12x) fn may_take_rows(pso: &PipelineState, targets: &Targets) -> bool {
    let target = backend::shader_target();
    let native = target.nvk_ir && target.lane_ir;
    !targets.masked
        && !targets.mesh_statistics
        && (native || matches!(target.gfx, HostGfx::Gfx11 | HostGfx::Gfx12))
        && !target.mesh_via_compute
        && pso.row_reads().is_some_and(|reads| !native || reads.pixel.is_none())
}
