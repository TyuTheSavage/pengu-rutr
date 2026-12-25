use super::Function;
use super::{checks, rel32};

#[derive(Debug, Clone, Copy)]
pub struct FrameTrace {
    /// `gfxFrameTrace_Mark(frame, phase, value)` at `0xa1c290`, whose first seven bytes (`push rsi; push rdi; push rbx;
    /// sub rsp, 0x30`) a detour displaces. The title's pace wait (`0x9ef0f0`) calls it with phase 0xb on the thread
    /// that begins each frame, before the frame begins.
    pub mark: Function,
    pub render_wait: [(usize, &'static [u8]); 2],
}

checks! { FrameTrace { mark, render_wait } }

impl FrameTrace {
    pub fn render_wait_counters(&self) -> [usize; 2] {
        self.render_wait.map(|(rva, code)| rel32(rva + code.len(), code, 3))
    }
}
