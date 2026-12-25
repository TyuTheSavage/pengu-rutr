use super::Function;
use super::checks;

/// Retail `frame_render_phase_invoke` detour and phase labels.
/// Ported from gamingwithhomie/larp.
#[derive(Debug, Clone, Copy)]
pub struct RenderPhases {
    /// `frame_render_phase_invoke(phase)`: calls a phase's function on the thread recording it.
    pub invoke: Function,
    /// Offset of the 32-bit phase number in the phase record passed to `invoke`.
    pub id: usize,
    /// Strictly sorted, unique `(phase_id, label)` pairs for known retail phases.
    pub names: &'static [(u32, &'static str)],
}

checks! { RenderPhases { invoke } ignoring { id, names } }
