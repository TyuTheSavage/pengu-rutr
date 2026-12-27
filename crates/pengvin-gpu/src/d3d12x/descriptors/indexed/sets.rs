use std::borrow::Cow;

use pengvin_shader::indexed_abi::{
    BINDING_CELLS, BINDING_GLOBALS, BINDING_SAMPLED_BASE, MAX_CELLS, BINDING_SAMPLERS, BINDING_STORAGE_BASE, NUM_F32, NUM_I32, NUM_U32, SDIM_1D,
    SDIM_2D, SDIM_2D_ARRAY, SDIM_3D, SDIM_COUNT, SDIM_CUBE, SDIM_CUBE_ARRAY, UDIM_1D, UDIM_2D, UDIM_2D_ARRAY, UDIM_3D,
    UDIM_COUNT, UFAM_F32_UNKNOWN, UFAM_I32_UNKNOWN, UFAM_R32I, UFAM_R32UI, UFAM_U32_UNKNOWN,
};

pengvin_core::switch!(pub(super) SMALL_SETS = "dev.gpu.small_sets", Never, Launch, "Image and sampler handles live in sets of at most 64 KiB, which the card reads through its constant cache.");

pub(super) const COUNT: usize = 7;
const LARGE: usize = 0;
const STORAGE: usize = 2;
const SAMPLED: usize = 3;
const SAMPLERS: usize = 4;
const LINES: usize = 5;
const CELLS: usize = 6;

pub(super) const HANDLES: u32 = 16_384;

pub(super) const fn home(binding: u32) -> usize {
    match binding {
        BINDING_GLOBALS => SAMPLED,
        BINDING_SAMPLERS => SAMPLERS,
        BINDING_CELLS.. => CELLS,
        BINDING_STORAGE_BASE.. => STORAGE,
        _ => match sampled(binding) {
            (NUM_F32, SDIM_2D) => LARGE,
            (NUM_F32, SDIM_1D) => LINES,
            _ => SAMPLED,
        },
    }
}

const fn sampled(binding: u32) -> (u32, u32) {
    let array = binding - BINDING_SAMPLED_BASE;
    (array / SDIM_COUNT, array % SDIM_COUNT)
}

pub(super) const fn capacity(binding: u32) -> Option<u32> {
    if binding >= BINDING_CELLS {
        return Some(MAX_CELLS);
    }
    if binding >= BINDING_STORAGE_BASE {
        let array = binding - BINDING_STORAGE_BASE;
        return Some(match (array / UDIM_COUNT, array % UDIM_COUNT) {
            (UFAM_F32_UNKNOWN, UDIM_2D) => 4096,
            (UFAM_F32_UNKNOWN, UDIM_2D_ARRAY) | (UFAM_U32_UNKNOWN, UDIM_2D) => 2048,
            (UFAM_F32_UNKNOWN, UDIM_3D) | (UFAM_U32_UNKNOWN, UDIM_2D_ARRAY) | (UFAM_R32UI, UDIM_2D) => 1024,
            (UFAM_U32_UNKNOWN, UDIM_3D) | (UFAM_I32_UNKNOWN, UDIM_2D) | (UFAM_R32UI, UDIM_2D_ARRAY) => 512,
            (UFAM_I32_UNKNOWN, UDIM_2D_ARRAY) | (UFAM_R32UI, UDIM_3D) | (UFAM_R32I, UDIM_2D) => 256,
            (UFAM_F32_UNKNOWN | UFAM_U32_UNKNOWN, UDIM_1D) | (UFAM_I32_UNKNOWN, UDIM_3D) | (UFAM_R32I, UDIM_2D_ARRAY) => 128,
            _ => 64,
        });
    }
    Some(match sampled(binding) {
        (NUM_F32, SDIM_1D | SDIM_2D) => return None,
        (NUM_F32, SDIM_2D_ARRAY) => 4096,
        (NUM_U32, SDIM_2D) => 3072,
        (NUM_F32, SDIM_3D | SDIM_CUBE) | (NUM_I32, SDIM_2D) | (NUM_U32, SDIM_2D_ARRAY) => 1024,
        (NUM_U32, SDIM_3D) | (NUM_I32, SDIM_2D_ARRAY) => 512,
        (NUM_F32, SDIM_CUBE_ARRAY) | (NUM_U32, SDIM_1D) => 256,
        (NUM_I32, SDIM_3D) => 128,
        _ => 64,
    })
}

pub(super) fn moved(words: &[u32]) -> Cow<'_, [u32]> {
    const FUNCTION: u32 = 54;
    const DECORATE: u32 = 71;
    const BINDING: u32 = 33;
    const DESCRIPTOR_SET: u32 = 34;
    let mut bindings = Vec::new();
    let mut sets = Vec::new();
    let mut at = 5;
    while let Some(&head) = words.get(at) {
        let count = (head >> 16) as usize;
        match (head & 0xffff, words.get(at..at + count)) {
            (FUNCTION, _) | (_, None | Some([])) => break,
            (DECORATE, Some(&[_, name, BINDING, binding])) => bindings.push((name, binding)),
            (DECORATE, Some(&[_, name, DESCRIPTOR_SET, 0])) => sets.push((name, at + 3)),
            _ => {}
        }
        at += count;
    }
    if sets.is_empty() {
        return Cow::Borrowed(words);
    }
    let mut words = words.to_vec();
    for (name, at) in sets {
        if let Some(&(_, binding)) = bindings.iter().find(|&&(held, _)| held == name) {
            words[at] = home(binding) as u32;
        }
    }
    Cow::Owned(words)
}

const _: () = {
    let mut held = [0; COUNT];
    let mut binding = BINDING_SAMPLED_BASE;
    while binding < pengvin_shader::indexed_abi::TOTAL_BINDINGS {
        if let Some(count) = capacity(binding) {
            held[home(binding)] += count;
        }
        binding += 1;
    }
    assert!(held[LARGE] == 0 && held[LINES] == 0 && held[STORAGE] <= HANDLES && held[SAMPLED] + 2 <= HANDLES && 2 * MAX_CELLS <= HANDLES);
    assert!(pengvin_shader::spirv::ROOT_SET == 1);
};
