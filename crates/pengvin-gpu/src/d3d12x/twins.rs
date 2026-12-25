use std::collections::HashMap;
use std::sync::{LazyLock, PoisonError, RwLock};

use pengvin_core::cuts::Cut;
use smallvec::SmallVec;

use super::backend::ShaderCode;
use crate::vk::ffi::VkShaderEXT;

static EARLY: Cut = Cut::new(85);
static PLAIN: LazyLock<RwLock<HashMap<VkShaderEXT, VkShaderEXT>>> = LazyLock::new(Default::default);

const MARK: &[u8; 16] = b"pengvin-two-code";

pub(super) fn register() {
    EARLY.register("recoded-early-loads");
}

pub(super) fn halves<'a>(code: &ShaderCode<'a>) -> Option<[ShaderCode<'a>; 2]> {
    match *code {
        ShaderCode::Spirv(words) => pengvin_shader::recode::halves(words).map(|(a, b)| [ShaderCode::Spirv(a), ShaderCode::Spirv(b)]),
        ShaderCode::Binary(bytes) => split(bytes).map(|(a, b)| [ShaderCode::Binary(a), ShaderCode::Binary(b)]),
    }
}

fn split(bytes: &[u8]) -> Option<(&[u8], &[u8])> {
    let (size, rest) = bytes.strip_prefix(MARK)?.split_first_chunk::<8>()?;
    rest.split_at_checked(u64::from_le_bytes(*size) as usize)
}

pub(super) fn first(binary: &[u8]) -> &[u8] {
    split(binary).map_or(binary, |(early, _)| early)
}

pub(super) fn join(early: &[u8], plain: &[u8]) -> Vec<u8> {
    [&MARK[..], &(early.len() as u64).to_le_bytes(), early, plain].concat()
}

pub(super) fn keep(early: VkShaderEXT, plain: VkShaderEXT) {
    PLAIN.write().unwrap_or_else(PoisonError::into_inner).insert(early, plain);
}

pub(super) fn forget(early: VkShaderEXT) -> Option<VkShaderEXT> {
    PLAIN.write().unwrap_or_else(PoisonError::into_inner).remove(&early)
}

pub(super) fn plain(early: VkShaderEXT) -> Option<VkShaderEXT> {
    PLAIN.read().unwrap_or_else(PoisonError::into_inner).get(&early).copied()
}

pub(super) fn chosen(shaders: &[VkShaderEXT]) -> Option<SmallVec<[VkShaderEXT; 8]>> {
    if EARLY.on() {
        return None;
    }
    let plain = PLAIN.read().unwrap_or_else(PoisonError::into_inner);
    (!plain.is_empty()).then(|| shaders.iter().map(|s| plain.get(s).copied().unwrap_or(*s)).collect())
}
