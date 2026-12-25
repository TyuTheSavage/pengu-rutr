use super::ops::*;

pub(super) fn ordinary_read(op: u32) -> bool {
    matches!(
        op,
        OP_NVK_LOAD_MUTABLE | OP_NVK_LOAD_BOUNDED | OP_NVK_READ_BLOCK | OP_NVK_INDEXED_ROW | OP_NVK_RAW_WORDS
    )
}

pub(super) fn pure(op: u32) -> bool {
    matches!(op, OP_NVK_ALIGN_BYTE | OP_NVK_I_MAD | OP_NVK_IMAGE_SLOT | OP_NVK_HALF_RTZ | OP_NVK_TYPED_HALF)
}

pub(super) fn constant_read(op: u32, args: &[u32], literals: &[Option<u32>]) -> bool {
    let mode = args.last().and_then(|&id| literals[id as usize]);
    match op {
        OP_NVK_LOAD_INVARIANT => true,
        OP_NVK_READ_BLOCK => mode.is_some_and(|v| v & 0x100 != 0),
        OP_NVK_INDEXED_ROW => mode == Some(1),
        OP_NVK_RAW_WORDS => mode == Some(2),
        _ => false,
    }
}
