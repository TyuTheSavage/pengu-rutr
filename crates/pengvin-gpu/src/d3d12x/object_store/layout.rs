use std::path::PathBuf;

use super::super::descriptors::indexed;
use super::catalog::Key;

const WINDOWS: &str = "texel-windows-v";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::d3d12x) struct Indexed {
    push: [u8; 12],
    revision: u8,
}

impl Indexed {
    pub(super) fn of(vendor: u32, layout: &[u8]) -> Option<Self> {
        if vendor != 0x10de {
            return None;
        }
        let (sets, push) = layout.split_last_chunk::<12>()?;
        let base = indexed::layout_description(u32::MAX);
        let extension = sets.strip_prefix(base.as_slice())?;
        let revision = if extension.is_empty() {
            0
        } else {
            std::str::from_utf8(extension).ok()?.strip_prefix(WINDOWS)?.parse().ok()?
        };
        Some(Self { push: *push, revision })
    }

    pub(super) fn compatible(&self) -> Vec<Key> {
        let mut prefix = blake3::Hasher::new();
        prefix.update(&indexed::layout_description(u32::MAX));
        (0..=self.revision.max(indexed::TEXEL_LAYOUT_REVISION))
            .map(|revision| {
                let mut hash = prefix.clone();
                if revision != 0 {
                    hash.update(format!("{WINDOWS}{revision}").as_bytes());
                }
                *hash.update(&self.push).finalize().as_bytes()
            })
            .collect()
    }
}

pub(super) struct Peer {
    pub(super) path: PathBuf,
    pub(super) same_driver: bool,
    pub(super) nvk_compatible: bool,
    pub(super) same_layout: bool,
}

pub(super) fn set_zero_only(words: &[u32]) -> bool {
    const FUNCTION: u32 = 54;
    const DECORATE: u32 = 71;
    const DECORATE_ID: u32 = 332;
    const DESCRIPTOR_SET: u32 = 34;
    if pengvin_shader::spirv::is_nir(words) {
        return true;
    }
    let [0x07230203, _, _, _, _, body @ ..] = words else { return false };
    let mut instructions = body;
    while let Some(&head) = instructions.first() {
        let count = (head >> 16) as usize;
        let Some((op, rest)) = instructions.split_at_checked(count) else { return false };
        match (head & 0xffff, op) {
            (_, []) => return false,
            (FUNCTION, [_, _, _, _, _]) => return true,
            (DECORATE, [_, _, DESCRIPTOR_SET, 0]) => {}
            (DECORATE | DECORATE_ID, [_, _, DESCRIPTOR_SET, ..]) => return false,
            _ => {}
        }
        instructions = rest;
    }
    false
}
