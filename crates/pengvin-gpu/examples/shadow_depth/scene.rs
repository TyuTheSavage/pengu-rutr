use super::{Stage, workloads::STRIDE};

/// The scene's title address where the driver maps memory at chosen addresses.
pub const BASE: u32 = 0x20000000;
/// Its title address on a rebased host: an offset into the arena, past the page an out-of-window access reads.
pub const REBASED_BASE: u32 = 0x10000;
const MESHLETS: usize = 0x3000;
const STREAMS: usize = 0x8000;
const GROUPS: usize = 16;
pub const JOINTS: usize = 0x7000;
const FIRST: usize = 16;
pub const NO_POINTS: usize = 24;
const FOUR: [u8; 4] = [16, 32, 64, 143];
const SKINS: &[([u8; 4], bool, bool)] = &[
    (FOUR, false, false),
    (FOUR, true, false),
    (FOUR, false, true),
    (FOUR, true, true),
    ([0, 128, 127, 0], false, false),
    ([255, 0, 127, 63], true, false),
    ([127, 128, 0, 64], false, false),
    ([63, 65, 127, 0], true, false),
    ([255, 0, 0, 0], true, true),
];

pub fn influences(probe: u32) -> Option<Vec<(u32, u8)>> {
    let &(weights, _, remap) = SKINS.get((probe as usize).checked_sub(FIRST)?)?;
    let joints = if remap { [4, 0, 5, 6] } else { [0, 1, 2, 3] };
    let mut active = vec![(joints[0], weights[0])];
    for i in 1..4 {
        if weights[i] == 0 {
            break;
        }
        active.push((joints[i], weights[i]));
    }
    Some(active)
}

struct Slab {
    base: u32,
    data: Vec<u8>,
}
impl Slab {
    fn words(&mut self, at: usize, words: &[u32]) {
        for (i, word) in words.iter().enumerate() {
            self.data[at + i * 4..at + i * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
    fn float(&mut self, at: usize, v: f32) {
        self.words(at, &[v.to_bits()])
    }
    fn desc(&mut self, at: usize, offset: usize, length: u32, stride: u32, format: u32) {
        assert!(offset + length as usize <= self.data.len());
        let flags = if stride == 0 { 0x31000fac } else { 0x1000fac };
        self.words(
            at,
            &[
                self.base + offset as u32,
                stride << 16,
                length / stride.max(1),
                flags | (format << 12),
            ],
        );
    }
    fn stream(&mut self, at: usize, offset: u32, stride: u32, format: u32) {
        self.words(STREAMS + at, &[offset << 7 | stride << 3 | format]);
    }
    fn skin(&mut self, weights: [u8; 4], wide: bool, remap: bool) {
        for joint in 0..7 {
            let at = JOINTS + 48 * joint;
            for i in 0..3 {
                self.float(at + i * 20, 1.);
            }
            self.float(at + 44, joint as f32 / 64.);
        }
        if remap {
            self.words(0x2054, &[17]);
            self.words(0x2074, &[0x80]);
            self.words(0x1f080 + if wide { 0x44 } else { 4 }, &[0x0003001a]);
        }
        if wide {
            self.stream(32, 0x4400, 8, 0);
        }
        for i in 0..GROUPS * 128 {
            self.words(STREAMS + 0x8800 + i * 4, &[u32::from_le_bytes(weights)]);
            if wide {
                let high = if remap { 0x01000100 } else { 0 };
                self.words(
                    STREAMS + 0x4400 + i * 8,
                    &[high | 0x7001f000, high | 0x80032002],
                );
            } else {
                self.words(STREAMS + 0xa800 + i * 4, &[0x03020100]);
            }
        }
    }
    fn populate(&mut self, probe: usize, stage: Stage) {
        let (source, clamp, rounding, generic) = match probe {
            12 => (0, true, false, false),
            13 => (1, false, true, false),
            14 => (1, false, true, true),
            15 => (1, false, false, true),
            // Use a valid cell with nonzero deformation so skipping the points check changes depth.
            NO_POINTS => (1, false, false, false),
            FIRST.. => (2, false, false, false),
            _ => (probe, false, false, false),
        };
        let (vertices, triangles) = [(32, 32), (83, 92), (128, 128), (92, 92)][source / 3];
        let mode = source % 3;
        for (slot, data, len) in [
            (0, 0x2000, 256),
            (32, 0x2100, 256),
            (64, 0x2200, 256),
            (96, MESHLETS, 0x4000),
            (128, 0x2300, 512),
            (160, 0x2500, 512),
            (192, 0x2700, 512),
            (224, 0x2900, 512),
            (0x1040, JOINTS, 4096),
            (0x1680, 0x1e000, 4096),
            (0x1740, 0x1f000, 2048),
            (0x1760, 0x1f800, 2048),
        ] {
            self.desc(slot, data, len, 0, 22);
        }
        self.words(0x2074, &[u32::MAX]);
        self.words(0x2900, &[u32::MAX; 4]);
        for i in 0..3 {
            self.float(0x2100 + i * 16, 1.);
            self.float(JOINTS + i * 20, 1.);
        }
        for at in [0x2300, 0x2500, 0x2660, 0x2860] {
            for i in 0..4 {
                self.float(at + i * 20, 1.)
            }
        }
        // S17 has no deformation grid. The middle probe moves in depth. In the third,
        // the camera must undo the world transform exactly to match the first probe.
        if stage == Stage::S17 {
            if mode == 1 {
                self.float(0x2300 + 56, 1. / 16.);
            } else if mode == 2 {
                self.float(0x2300 + 40, 2.);
                self.float(0x2300 + 56, 0.25);
                self.float(0x2660 + 40, 0.5);
                self.float(0x2660 + 56, -0.125);
            }
        }
        self.words(0x1800, &[0, 0, 0, 1]);
        self.words(0x1810, &[0, 2, 0, 0]);
        self.words(0x1820, &[0x10000, 0x30002, 0x50004, 0x70006]);
        if rounding {
            self.float(0x1908, 256.);
            self.float(0x1918, -255.625);
        } else if mode == 1 {
            for i in 0..8 {
                self.float(0x1908 + i * 16, (i + 1) as f32 / 256.);
            }
        }
        for (slot, source, expanded, format) in
            [(0x1440, 0x1800, 0x1a00, 75), (0x1620, 0x1900, 0x1c00, 77)]
        {
            if generic {
                for i in 0..16 {
                    let at = source + 16 * i;
                    self.data.copy_within(at..at + 16, expanded + 32 * i);
                }
                self.desc(slot, expanded, 512, 32, format);
            } else {
                self.desc(slot, source, 256, 16, format);
            }
        }
        self.words(MESHLETS, &[GROUPS as u32]);
        self.stream(0, 512, 8, 0);
        self.stream(12, 0x4400, 8, 2);
        self.stream(24, 0x8800, 4, 0);
        self.stream(32, 0xa800, 4, 5);
        self.stream(68, 0xc800, 8, 0);
        self.words(
            STREAMS + 0x60,
            &[(-1f32).to_bits(), (-1f32).to_bits(), 0, 2],
        );
        self.words(STREAMS + 0x70, &[(1f32 / 64.).to_bits(); 3]);
        for group in 0..GROUPS {
            let offset = group * 768;
            let start = MESHLETS + 12 + GROUPS * 16 + offset;
            self.words(
                MESHLETS + 12 + group * 16,
                &[
                    if clamp || rounding {
                        2
                    } else {
                        ((vertices - 1) | ((triangles - 1) << 7)) as u32
                    },
                    ((offset / 2) | (((offset + 256) / 4) << 16)) as u32,
                ],
            );
            for i in 0..vertices {
                let index = group * 128 + i;
                self.data[start + i * 2..start + i * 2 + 2]
                    .copy_from_slice(&(index as u16).to_le_bytes());
                let (x, y, z) = match i {
                    0 => (4, 4, 16),
                    1 => (28, 4, 16),
                    2 => (4, 28, 16),
                    _ => (
                        3 + (i * 57 + group * 19) % 26,
                        3 + (i * 17 + group * 5) % 26,
                        17 + i % 15,
                    ),
                };
                let x = x + 32 * (group % 4);
                let y = y + 32 * (group / 4);
                self.words(
                    STREAMS + 512 + index * 8,
                    &[((x << 8) | y) as u32, ((z + group) << 16) as u32],
                );
                self.words(STREAMS + 0x8800 + 4 * index, &[255]);
                self.words(
                    STREAMS + 0xc800 + 8 * index,
                    &[if mode == 2 { 65535 } else { 0x80000000 }, 0x80008000],
                );
            }
            for i in 0..triangles {
                let (a, b, c) = if i == 0 {
                    (0, 1, if clamp { 127 } else { 2 })
                } else {
                    (
                        i * 19 % vertices,
                        (i * 11 + 2) % vertices,
                        (i * 5 + 3) % vertices,
                    )
                };
                self.words(start + 256 + i * 4, &[(a | (b << 7) | (c << 14)) as u32]);
            }
        }
        if probe == 0 && stage == Stage::S17 {
            // Long indexed draws wrap through the same sixteen tiles. Each descriptor starts
            // one word later in the same cyclic index table, past the vertex streams.
            for i in 0..LARGE_ROW + GROUPS - 1 {
                self.words(0x1a000 + i * 4, &[(i % GROUPS) as u32]);
            }
            for row in 0..GROUPS {
                self.desc(
                    0x400 + 32 * row,
                    0x1a000 + 4 * row,
                    LARGE_ROW as u32 * 4,
                    4,
                    20,
                );
            }
        } else if probe == 0 {
            for row in 0..GROUPS {
                self.words(
                    0x400 + 32 * row,
                    &[self.base + 0x600 + 64 * row as u32, 4 << 16, 16, 0x1014fac],
                );
                for i in 0..GROUPS {
                    self.words(0x600 + 64 * row + 4 * i, &[((row + i) % GROUPS) as u32]);
                }
            }
        }
        if probe >= FIRST {
            let (weights, wide, remap) = SKINS[probe - FIRST];
            self.skin(weights, wide, remap);
            if probe == NO_POINTS {
                // Style zero has no grid. Keep the depth shift from remapped joint 4.
                self.words(0x1e000 + 1540, &[u32::MAX]);
            }
        }
    }
}

pub const LARGE_ROW: usize = 512;

impl Stage {
    pub fn probes(self) -> usize {
        match self {
            Self::S02 => FIRST,
            Self::S11 => FIRST + SKINS.len(),
            Self::S17 => 13, // Four triplets and the primitive clamp probe.
        }
    }
}

pub fn build(stage: Stage, base: u32) -> Vec<u8> {
    let n = stage.probes();
    let mut data = Vec::with_capacity(n * STRIDE as usize);
    for i in 0..n {
        let mut slab = Slab {
            base: base + i as u32 * STRIDE,
            data: vec![0; STRIDE as usize],
        };
        slab.populate(i, stage);
        data.extend(slab.data);
    }
    data
}
