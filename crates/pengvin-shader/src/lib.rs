pub mod dependencies;
pub mod harness;
mod hit_probes;
pub mod hit_sun;
include!(concat!(env!("OUT_DIR"), "/translator.rs"));

pub use dxbc::{Container, FourCC, Part, selected_native_part};
pub use native::{
    HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource, fspx_compute_slices,
    native_programs,
};
pub use ir::lift::{Lifted, lift};
pub use ir::nir::{NUMBERED_VERSION, VERSION as NIR_VERSION};
pub use spirv::{
    Addresses, CompiledShader, Descriptors, HostGfx, LdsLimits,
    LiteralSamplerSlot, RayNodes, ShaderOptions, ShaderStage, SpirvError, SpirvShape, Target,
    Variants, Wave64, indexed_abi, spirv_shape, translate_gfx10_to_spirv,
};

pub const SOURCE_HASH: &str = include_str!(concat!(env!("OUT_DIR"), "/source_hash"));

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ShaderError {
    #[error("not a DXBC container")]
    NotDxbc,
    #[error("malformed shader: {0}")]
    Malformed(&'static str),
    #[error("GFX10 code at {offset:#x}: {reason}")]
    Isa { offset: usize, reason: &'static str },
    /// Valid code the translator cannot handle yet: an opcode name or a construct.
    #[error("GFX10 code at {offset:#x}: {what} is not supported")]
    Unsupported { offset: usize, what: &'static str },
}
