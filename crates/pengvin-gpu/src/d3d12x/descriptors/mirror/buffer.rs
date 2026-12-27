use pengvin_shader::spirv::texel;

use super::Header;

const ONE_D_TYPED: u32 = 5;
const NOWHERE: [u32; 2] = [texel::END as u32, (texel::END >> 32) as u32];

const UNORM: u32 = 0;
const SNORM: u32 = 1;
const FLOAT: u32 = 2;
const UINT: u32 = 6;
const SINT: u32 = 7;

const SOURCE_ONE_INT: u32 = 6;
const SOURCE_ONE_FLOAT: u32 = 7;

const EMPTY: u32 = 2 | UINT << 12 | 0x0f << 16 | ONE_D_TYPED << 28;

struct Texel {
    bytes: u32,
    channels: u32,
    sizes: u32,
    kind: u32,
    float: bool,
}

const fn texel(format: u32) -> Option<Texel> {
    let (bytes, channels, sizes, first) = match format {
        1..=6 => (1, 1, 0x1d, 1),
        7..=13 => (2, 1, 0x1b, 7),
        14..=19 => (2, 2, 0x18, 14),
        20..=22 => (4, 1, 0x0f, 16),
        23..=29 => (4, 2, 0x0c, 23),
        36 => (4, 3, 0x21, 30),
        50..=55 => (4, 4, 0x09, 50),
        56..=61 => (4, 4, 0x08, 56),
        62..=64 => (8, 2, 0x04, 58),
        65..=71 => (8, 4, 0x03, 65),
        72..=74 => (12, 3, 0x02, 68),
        75..=77 => (16, 4, 0x01, 71),
        _ => return None,
    };
    let (kind, float) = match format - first {
        0 => (UNORM, true),
        1 => (SNORM, true),
        4 => (UINT, false),
        5 => (SINT, false),
        6 if matches!(format, 22 | 64 | 74 | 77) => (UINT, true),
        6 => (FLOAT, true),
        _ => return None,
    };
    Some(Texel { bytes, channels, sizes, kind, float })
}

impl Texel {
    fn shape(&self, modes: u32) -> u32 {
        let one = if self.float { SOURCE_ONE_FLOAT } else { SOURCE_ONE_INT };
        let sources = (0..4).fold(0, |sources, channel| {
            let source = match modes >> (3 * channel) & 7 {
                select @ 4..=7 if select - 4 < self.channels => select - 2,
                1 | 7 => one,
                _ => 0,
            };
            sources | source << (3 * channel)
        });
        sources | self.kind << 12 | self.sizes << 16 | ONE_D_TYPED << 28
    }
}

fn typed([_, high, _, modes]: [u32; 4]) -> Option<Texel> {
    let format = modes >> 12 & 0x7f;
    texel(format).filter(|texel| modes >> 30 == 0 && high >> 16 & 0x3fff == texel.bytes)
}

pub(crate) fn holds(view: [u32; 4]) -> bool {
    typed(view).is_some() && (0..3).all(|channel| view[3] >> (3 * channel) & 7 != 1)
}

#[inline]
pub(super) fn header(slot: &Header) -> Header {
    let &[low, high, records, modes, ..] = slot;
    let view = [low, high, records, modes];
    if view == [0; 4] {
        return [0; 8];
    }
    let (at, last, shape) = match typed(view) {
        Some(texel) if records != 0 => ([low, high & 0xffff], records - 1, texel.shape(modes)),
        Some(texel) => (NOWHERE, 0, texel.shape(modes)),
        None => (NOWHERE, 0, EMPTY),
    };
    [at[0], at[1], last, shape, low, high, records, modes]
}

#[inline]
pub(crate) fn view(first: [u32; 4], rest: impl FnOnce() -> [u32; 4]) -> [u32; 4] {
    if first[3] >> 28 == ONE_D_TYPED { rest() } else { first }
}
