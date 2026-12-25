use super::{Entries, checks};
use super::{CallSite, Check, Checks};

#[derive(Debug, Clone, Copy)]
pub struct Vignette {
    pub build_call: CallSite,
    pub values: usize,
    pub intensity: usize,
    pub gradient_colours: [usize; 2],
    pub gradient_factors: [usize; 2],
    pub requested: [usize; 2],
}

checks! { Vignette { build_call } ignoring {
    values, intensity, gradient_colours, gradient_factors, requested,
} }

/// The darker edges the exposure spotmeter update (0x49_6970) adds while aiming
/// (`SPOTMETER_aiming`) and while moving fast (`SPOTMETER_fast`). Each guard ends in the short
/// `jne rel8` (`75 xx`) that skips its block; rewriting that opcode to `jmp rel8` (`EB xx`) with
/// the same displacement always skips it, and writing `75` back restores the title's own test.
#[derive(Debug, Clone, Copy)]
pub struct AimVignette {
    pub aiming: (usize, &'static [u8]),
    pub fast: (usize, &'static [u8]),
}

impl AimVignette {
    pub const JNE: u8 = 0x75;
    pub const JMP: u8 = 0xEB;

    /// Image offsets of the two guards' trailing `jne rel8` opcodes: aiming, then fast.
    pub fn jumps(&self) -> [usize; 2] {
        [self.aiming, self.fast].map(|(rva, guard)| rva + guard.len() - 2)
    }
}

impl Checks for AimVignette {
    fn checks(&self, group: &'static str, out: &mut Vec<Check>) {
        self.aiming.entries(group, "aiming", out);
        self.fast.entries(group, "fast", out);
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DepthOfField {
    pub mode_store: usize,
    pub mode_store_code: &'static [u8; 6],
}

impl Checks for DepthOfField {
    fn checks(&self, group: &'static str, out: &mut Vec<Check>) {
        (self.mode_store, self.mode_store_code as &[u8]).entries(group, "mode_store", out);
    }
}

/// In the title's set-up of a pass's shared resources (0x204CB0): the test of the pass type that
/// sends types 0xB and 0x2B to bind the title's black texture and far depth over the scene copy
/// and depth glass refracts, which the same function bound at 0x204FE0.
#[derive(Debug, Clone, Copy)]
pub struct GlassScene {
    pub default_test: usize,
    pub default_test_code: &'static [u8; 8],
}

impl Checks for GlassScene {
    fn checks(&self, group: &'static str, out: &mut Vec<Check>) {
        (self.default_test, self.default_test_code as &[u8]).entries(group, "default_test", out);
    }
}
