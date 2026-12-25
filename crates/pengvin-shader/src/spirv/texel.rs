use super::indexed_abi::{NUM_F32, NUM_I32, NUM_U32};

pub const START: u64 = 4 << 20;
pub const END: u64 = 1 << 37;
pub const LOG_TEXELS: u32 = 27;
pub const SET: u32 = 1;

#[derive(Clone, Copy)]
pub struct Windows {
    pub vk_format: u32,
    pub class: u32,
    pub shift: u32,
}

impl Windows {
    pub fn bytes(self) -> u64 {
        1 << (LOG_TEXELS + self.shift)
    }

    pub fn count(self) -> u32 {
        (END - START).div_ceil(self.bytes()) as u32
    }
}

fn shape(format: u32) -> Option<Windows> {
    let spec = super::mem::gfx10_format_entry(format);
    let numeric = spec >> 24 & 7;
    let class = match numeric {
        0 | 1 => NUM_F32,
        4 => NUM_U32,
        5 => NUM_I32,
        _ => return None,
    };
    let (vk_format, shift) = match format {
        1..=6 => (9 + numeric, 0),
        7..=13 => (70 + numeric, 1),
        14..=19 => (16 + numeric, 1),
        20..=21 => (94 + numeric, 2),
        23..=29 => (77 + numeric, 2),
        50 | 54 => (64 + numeric, 2),
        56..=61 => (37 + numeric, 2),
        62..=63 => (97 + numeric, 3),
        65..=71 => (91 + numeric, 3),
        75..=76 => (103 + numeric, 4),
        _ => return None,
    };
    Some(Windows { vk_format, class, shift })
}

pub fn windows() -> impl Iterator<Item = Windows> {
    (1..=77).filter_map(shape)
}

pub(super) fn entry(format: u32, store: bool) -> u32 {
    let meta = super::mem::gfx10_format_entry(format);
    let numeric = meta >> 24 & 7;
    let width = meta & 63;
    let (format, conversion) = match (numeric, width) {
        (0..=3, 8 | 16) | (0, 10) if store => (format + 4 - (numeric & 2), 5 + (numeric & 1)),
        (2 | 3, 8 | 16) => (format + 2, numeric),
        (6, 16) => (format - 2, 1),
        (6, 32) => (format - 2, 4),
        _ => (format, 0),
    };
    let Some(view) = shape(format) else { return 0 };
    let first: u32 = windows().take_while(|w| w.vk_format != view.vk_format)
        .filter(|w| w.class == view.class).map(Windows::count).sum();
    assert!(first + view.count() <= 1 << 14);
    first | view.shift << 14 | view.class << 17 | 1 << 19 | conversion << 20 | (meta >> 28) << 23
        | if store { width << 26 } else { 0 }
}
