//! Deterministic synthetic inputs. Slots are byte offsets in the two tables.
use super::BASE;

pub const SCENE: usize = 0;
pub const PASS: usize = 0x1000;
const CONTROLS: usize = 0x2000;
const CAMERA: usize = 0x3000;
const MATRIX: usize = 0x4000;
const OUTPUT: usize = 0x5000;
pub const EXPOSURE: usize = 0x6000;
const PREV_EXPOSURE: usize = 0x7000;
const MASK: usize = 0x8000;

#[derive(Clone, Copy)]
pub struct Case {
    pub w: u32,
    pub h: u32,
    seed: u32,
    mask: bool,
    pub packed: bool,
    aux: bool,
    pub alias: bool,
    pub name: &'static str,
}

impl Case {
    pub fn dimensions(self, slot: u32) -> (u32, u32) {
        let s = match slot {
            0x700 => 16,
            0xa00 => return (1, 1),
            0xe0 => 8,
            0x140 | 0x180 | 0x340 => 2,
            _ => 1,
        };
        (self.w.div_ceil(s), self.h.div_ceil(s))
    }
    fn at(self, x: u32, y: u32) -> u32 {
        let mut v = (self.seed ^ (x * 35023 + y * 2587)).wrapping_mul(0x9e3779b9);
        v ^= v >> 13;
        v = v.wrapping_mul(0x85ebca6b);
        v ^ (v >> 16)
    }
    pub fn filled(self) -> bool {
        !self.name.starts_with("clear")
    }
    pub fn controlled(self) -> bool {
        !matches!(
            self.name,
            "clear" | "clear-mask" | "simple" | "no-history" | "mixed" | "noise" | "edges"
        )
    }
    // Use signed zeros, negative previous depths and values next to
    // the motion and shared-exponent thresholds.
    fn edge_value(self, slot: u32, x: u32, y: u32, v: u32, k: u32) -> Option<u32> {
        Some(match slot {
            0x740 => match self.seed % 6 {
                0 => k >> 23 & 255,
                1 => 1,
                2 => 2,
                3 => 3,
                4 => 5,
                _ => 0,
            },
            0x820 => {
                let vals = [
                    0u32, 0x8000, 0x0001, 0x8001, 0x36ff, 0xb6ff, 0x37ff, 0xb7ff, 0x3800, 0xb800,
                    0x3801, 0xb801, 0xc500, 0x4500, 0x400, 0x8400,
                ];
                if self.seed.is_multiple_of(4) {
                    v & 0x3fff3fff | k & 0x80008000
                } else {
                    vals[(k % 16) as usize] | (vals[(k >> 4 & 15) as usize] << 16)
                }
            }
            0x20 => {
                (match k % 4 {
                    0 => 0x4400,
                    1 => 0x4480,
                    2 => 0x43ff,
                    _ => 0x43f0 + (v % 36),
                }) | ((k & 256) << 7)
            }
            0x80 => ((self.seed % 6) & 3) << 6 | k & 63,
            0xac0 => match v % 16 {
                0 => 0,
                1 => 0x80000000,
                2 => 0.000001f32.to_bits(),
                3 => 1f32.to_bits(),
                4 => 0.75f32.to_bits(),
                _ => 0.25f32
                    .to_bits()
                    .wrapping_add_signed((k & 0xff) as i32 - 128),
            },
            0xe0 => {
                ([0u32, 1, 0x3400, 0x3bff, 0x3c00, 0x3c01, 0x37ff, 0x3000][(k % 8) as usize])
                    | ([
                        0x4400, 0x439a, 0x4399, 0x4433, 0x4434, 0x4435, 0x43ff, 0x4000,
                    ][(v % 8) as usize]
                        << 16)
            }
            0x1e0 | 0x120 | 0xa0 | 0x1a0 => {
                let t = self.at(x + slot, y + 17);
                match t % 12 {
                    0 => 0,
                    1 => 0xffffffff,
                    2 => 0x07ffffff,
                    3 => 0x80000000,
                    4..=7 => (t & 0xf8000000) | (0x1ff << 18) | (0x100 << 9) | (k % 512),
                    _ => t,
                }
            }
            // Leave an unset exponent bit in each R11G11B10 component.
            0x60 | 0x160 => k & 0xf79c_e79e,
            0x100 => [0, 4, 8, 12][((k >> 4) & 3) as usize],
            _ => return None,
        })
    }

    // Stencil and the material mask are integer green reads. Motion is RG16F.
    // 0x20 is R16F. 0x80 packs material, roughness and age into one byte.
    fn value(self, slot: u32, x: u32, y: u32) -> u32 {
        let v = self.at(x, y);
        if self.controlled() {
            let val = match (slot, self.name) {
                (0x740, _) => 0,
                (0x820, "outside") => 0x50005000,
                (0x820, "clip-edge") => {
                    if x & 1 == 0 {
                        0xb8003800
                    } else {
                        0x3800b800
                    }
                }
                // Previous depth 4.5 against 4.0. With 1/8 relative error, the
                // stationary threshold (12) kills a tap and the moving one (4)
                // keeps it. Alternate columns and swap the first lane.
                (0x820, "mixed-slow" | "mixed-fast") => {
                    if (x % 2 == 1) == (self.name == "mixed-slow") {
                        0x3400
                    } else {
                        0
                    }
                }
                (0x20, "mixed-slow" | "mixed-fast") => 0x4480,
                (0x820, "shift") => 0x34003800,
                (0x820, "border") => 0xb400b400,
                (0x820, "move") => 0x3800ba00,
                (0x820, "sharp-turn") => 0x4080bc00,
                (0x20, "reject-depth" | "low-depth") => 0x4800,
                (0x20, "near-depth") => 0x4408,
                (0x20, "reject-empty") => 0,
                (0x80, "reject-material" | "low-material") => 0x85,
                (0xc0, "reject-confidence" | "no-confidence") => 0x0f,
                (0xc0, "faded") => 0x81,
                (0xc0, _) => 0x8f,
                (0xe0, "no-confidence") => 0x48003800,
                (0xe0, _) => 0x44003800,
                (0x100, "diffuse-only") => 0,
                (0x100, "aux-only") => 8,
                (0x100, "caustics-only") => 4,
                (0x100, _) => 12,
                (0x1c0, "reject-normal" | "weak-normal") => 0,
                (0x120 | 0x1a0 | 0xa0, "all-black" | "history-black") => 0,
                (0x60 | 0x160 | 0x1e0, "all-black") => 0,
                _ => return self.base(slot, x, y),
            };
            return val;
        }
        if matches!(self.name, "noise" | "edges") {
            let k = self.at(x + 7, y + 3);
            if self.name == "edges"
                && let Some(value) = self.edge_value(slot, x, y, v, k)
            {
                return value;
            }
            return match slot {
                0x740 => {
                    if self.seed.is_multiple_of(4) {
                        v >> 20 & 0xff
                    } else {
                        self.seed % 4
                    }
                }
                0xac0 => {
                    if v.is_multiple_of(13) {
                        0
                    } else if v & 4 == 0 {
                        0.25f32.to_bits()
                    } else {
                        (0.25f32 + (v & 31) as f32 / 2048.).to_bits()
                    }
                }
                0x820 => {
                    let values = [
                        0u32, 0x8000, 0x3c00, 0xbc00, 0x3400, 0xb400, 0x3800, 0xb800, 0x3000,
                        0xb200, 0x1800, 0x1c00, 0x4160, 0xc0e0, 0x27e0, 0x2b00,
                    ];
                    values[(k % 16) as usize] | (values[(k >> 4 & 15) as usize] << 16)
                }
                0x40 => {
                    if self.seed.is_multiple_of(3) {
                        v
                    } else {
                        0xff800800
                    }
                }
                0x20 => match v % 13 {
                    0 => 0,
                    1 => 0x3500,
                    2 => 0xc400,
                    3 => 0x4800,
                    4 => 0xc800,
                    _ => 0x43f0 + (k % 33),
                },
                0x80 => {
                    if self.seed.is_multiple_of(4) {
                        v & 255
                    } else {
                        (self.seed % 4) << 6 | v & 63
                    }
                }
                0x1c0 => {
                    if self.seed.is_multiple_of(3) {
                        v & 65535
                    } else {
                        0x8080 + (v & 0x0f0f) - 0x0808
                    }
                }
                0x60 | 0x160 => (v ^ (slot * 99)) & 0xe73ce79c,
                0xc0 => v & 255,
                0xa0 | 0x120 | 0x1a0 | 0x1e0 => {
                    if k.is_multiple_of(7) {
                        0
                    } else {
                        (v & 0x07ffffff) | ((5 + (k.wrapping_add(slot)) % 27) << 27)
                    }
                }
                0xe0 => {
                    if k & 1 == 0 {
                        0x44003000 + (v % 3073)
                    } else {
                        0x40003c00
                    }
                }
                0x100 => v & 15,
                _ => self.base(slot, x, y),
            };
        }
        self.base(slot, x, y)
    }
    fn base(self, slot: u32, x: u32, y: u32) -> u32 {
        let v = self.at(x, y);
        match slot {
            0x700 => {
                if self.mask && (!self.filled() || v.is_multiple_of(3)) {
                    1
                } else {
                    0
                }
            }
            0x740 => {
                if self.name == "simple" {
                    0
                } else {
                    v >> 20 & 0x7f
                }
            }
            0x820 => 0,
            0xa00 => 1f32.to_bits(),
            0xac0 => {
                if self.name == "clear" {
                    0
                } else {
                    0.25f32.to_bits()
                }
            }
            0x20 => 0x4400, // previous depth = 4
            0x40 => 0xff800800,
            0x60 | 0x160 => 0x701a8350 + (v & 0x0301c01f),
            0x80 => 5,
            0xa0 | 0x120 | 0x1a0 | 0x1e0 => 0x80641284 + (v & 0x3f3f3f),
            0xc0 => v & 0xff,
            0xe0 => 0x3c003800,
            0x100 => {
                if self.name == "simple" {
                    0
                } else {
                    v >> 10 & 12
                }
            }
            0x140 | 0x180 => v & 65535,
            0x1c0 => 0x8080,
            _ => unreachable!(),
        }
    }
    pub fn data(self, slot: u32, fmt: u32) -> Vec<u8> {
        let (w, h) = self.dimensions(slot);
        let bytes = match fmt {
            22 | 62 => 1,
            49 | 54 | 57 => 2,
            2 => 16,
            _ => 4,
        };
        let mut data = Vec::with_capacity((w * h) as usize * bytes);
        for y in 0..h {
            for x in 0..w {
                let value = self.value(slot, x, y).to_le_bytes();
                data.extend_from_slice(&value[..bytes.min(4)]);
                if bytes > 4 {
                    data.extend_from_slice(&[0; 12]);
                }
            }
        }
        data
    }
    // Two descriptor tables followed by seven constant buffers. All
    // addresses point inside the replay allocation.
    pub fn words(self) -> Vec<u32> {
        let mut d = vec![0u32; 16384];
        for (off, addr, n, stride) in [
            (PASS + 0x380, CONTROLS, 34, 16),
            (PASS, CAMERA, 288, 0),
            (PASS + 0x360, MATRIX, 30, 16),
            (0xf00, OUTPUT, 52, 16),
            (0xf60, MASK, 214, 16),
            (0x2e0, EXPOSURE, 1, 16),
            (0x4c0, PREV_EXPOSURE, 1, 16),
        ] {
            d[off / 4..][..4].copy_from_slice(&[
                BASE as u32 + addr as u32,
                stride << 16,
                n,
                match addr {
                    CAMERA => 0x31014fac,
                    EXPOSURE | PREV_EXPOSURE => 0x11014fac,
                    _ => 0x2403c,
                },
            ]);
        }
        let mut row = |off: usize, vals: &[f32]| {
            for (i, v) in vals.iter().enumerate() {
                d[off / 4 + i] = v.to_bits();
            }
        };
        row(
            CONTROLS + 0x10,
            &[
                self.w as f32,
                self.h as f32,
                1. / self.w as f32,
                1. / self.h as f32,
            ],
        );
        row(CONTROLS + 0x7c, &[12., 4., 0., 0., 0.99]);
        row(CONTROLS + 0xb8, &[0.3, 0.7]);
        row(CONTROLS + 0xdc, &[0.97]);
        row(CONTROLS + 0x108, &[4., 0.]);
        row(
            CONTROLS + 0x150,
            &[-1., 0., 0., 0., 0., -1., 0., 0., 0., 0., -1., 0.],
        );
        row(CONTROLS + 0x190, &[1., 0.]);
        row(CONTROLS + 0x1e8, &[1.]);
        row(
            CONTROLS + 0x200,
            &[
                self.w.div_ceil(8) as f32,
                self.h.div_ceil(8) as f32,
                0.5,
                1.,
            ],
        );
        row(CAMERA + 8, &[-1., -1., 1., 0., 0., 0., 1., 0., 0., 0., 1.]);
        row(CAMERA + 0x38, &[25.5]);
        row(CAMERA + 0x4c, &[1. / self.w as f32, 1. / self.h as f32]);
        row(EXPOSURE, &[2., 0.5]);
        row(PREV_EXPOSURE, &[2.]);
        row(OUTPUT + 0x90, &[1.]);
        row(
            MATRIX + 0x1a0,
            &[
                1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 1., 0., 0., 0., 0.,
            ],
        );
        d[(CONTROLS + 0x20) / 4] = u32::from(!matches!(
            self.name,
            "simple" | "no-history" | "cut" | "low-cut"
        ));
        d[(CONTROLS + 0x28) / 4] = 10;
        d[(CONTROLS + 0x2c) / 4] = self.packed as u32;
        d[(CONTROLS + 0x84) / 4] = 16;
        d[(CONTROLS + 0x88) / 4] = 16;
        // Low GI omits the normal check. Matching history must survive even
        // with zero previous normals, while the other rejection gates still apply.
        if matches!(
            self.name,
            "weak-normal" | "low-depth" | "low-material" | "low-cut"
        ) {
            d[(CONTROLS + 0x8c) / 4] = 0;
        }
        if self.name == "limited" {
            d[(CONTROLS + 0x84) / 4] = 2;
        }
        if matches!(self.name, "noise" | "edges") {
            let k = self.seed;
            d[(CONTROLS + 0x84) / 4] = 1 + (k + 8) % 16;
            d[(CONTROLS + 0x88) / 4] = 1 + (k + 4) % 16;
            d[(CONTROLS + 0x20) / 4] = u32::from(!k.is_multiple_of(15));
            d[(CONTROLS + 0xb8) / 4] = [0.4f32, 0.5, 0.7][(k % 3) as usize].to_bits();
            d[EXPOSURE / 4] = [1f32, 1.235, 0.01, 100., 0.063][(k % 5) as usize].to_bits();
            d[(EXPOSURE + 4) / 4] = (1.0 / f32::from_bits(d[EXPOSURE / 4])).to_bits();
            if self.name == "edges" {
                // Vary rejection and confidence alongside camera jitter,
                // history strength and both exposure scales.
                d[PREV_EXPOSURE / 4] =
                    [1.125f32, 0.0625, 1., 0.25, 16., 0.001][(k % 6) as usize].to_bits();
                let at = self.at(13, 11) as usize;
                d[(CONTROLS + 0x7c) / 4] =
                    [0.0f32, 1., 2., 4., 8., 12., 16., 100.][(at >> 1) & 7].to_bits();
                d[(CONTROLS + 0x108) / 4] = [8f32, 2., 4., 16.][(at >> 5) & 3].to_bits();
                d[(CONTROLS + 0x10c) / 4] = [0.0f32, 0.5, -0.5, 0.03125][(at >> 8) & 3].to_bits();
                d[(CONTROLS + 0x8c) / 4] =
                    [0.0f32, 0.99, -1., 1., 0.75, 0.001, 0.99999, 0.5][(at >> 10) & 7].to_bits();
                d[(CONTROLS + 0xdc) / 4] = [0.0f32, 1., 0.8, 0.1][(at >> 23) & 3].to_bits();
                d[(CONTROLS + 0x190) / 4] = [0.0f32, 1., 0.7, 0.01][(at >> 25) & 3].to_bits();
                d[(CONTROLS + 0x194) / 4] = [0.0f32, 0.4, 0.9, 1.][(at >> 13) & 3].to_bits();
                d[(CONTROLS + 0x1e8) / 4] = [0.05f32, 1., 0.75, 0.5][(at >> 15) & 3].to_bits();
                d[(CONTROLS + 0x208) / 4] = [0.0f32, 0.2, 0.6, 1.][(at >> 17) & 3].to_bits();
                d[(OUTPUT + 0x90) / 4] = [0.0f32, 0.2, 0.6, 1.][(at >> 19) & 3].to_bits();
                d[(MATRIX + 0x1d0) / 4] = [0.0f32, 0.0002, 0.1, 0.01][(at >> 21) & 3].to_bits();
                d[(MATRIX + 0x1d4) / 4] = [0.0f32, -0.0002, -0.1, 0.001][(at >> 7) & 3].to_bits();
                d[(CAMERA + 0x10) / 4] = [1.0f32, 1.05, 0.999, 0.9][(at >> 9) & 3].to_bits();
                d[(CAMERA + 0x14) / 4] = [0.0f32, 0.001, -0.33, 0.2][(at >> 5) & 3].to_bits();
                d[(CAMERA + 0x28) / 4] = [0.0f32, -0.001, -0.03, 0.002][(at >> 20) & 3].to_bits();
            } else {
                d[(CONTROLS + 0x8c) / 4] =
                    [0f32, 0.9, 0.99, -0., 0.99999][(k % 5) as usize].to_bits();
                d[(CONTROLS + 0x10c) / 4] =
                    [0f32, 0.25, -0.0007, -0.03125][(k % 4) as usize].to_bits();
                d[(CONTROLS + 0x194) / 4] = 0.5f32.to_bits();
                d[(CONTROLS + 0x1e8) / 4] = 0.95f32.to_bits();
                d[(CAMERA + 0x10) / 4] = 0.875f32.to_bits();
                d[(CAMERA + 0x14) / 4] = (-0.2f32).to_bits();
                d[(CAMERA + 0x28) / 4] = 0.05f32.to_bits();
                d[(MATRIX + 0x1d0) / 4] = 0.15f32.to_bits();
                d[PREV_EXPOSURE / 4] = [1.125f32, 5., 1., 0.25][(k % 4) as usize].to_bits();
            }
        }
        d[(MASK + 0x9d8) / 4] = self.mask as u32;
        d[(MASK + 0x9dc) / 4] = self.mask as u32;
        d[(OUTPUT + 0x2a0) / 4] = self.aux as u32;
        d
    }
}

pub fn cases(count: u32, edges: bool) -> Vec<Case> {
    let sample = Case {
        w: 19,
        h: 11,
        seed: 1,
        mask: false,
        packed: true,
        aux: true,
        alias: true,
        name: "clear",
    };
    let mut cases = vec![
        sample,
        Case {
            mask: true,
            alias: false,
            name: "clear-mask",
            ..sample
        },
        Case {
            w: 1,
            h: 1,
            packed: false,
            aux: false,
            alias: false,
            ..sample
        },
        Case {
            w: 9,
            h: 4,
            mask: true,
            alias: false,
            packed: false,
            name: "clear-mask",
            ..sample
        },
        Case {
            w: 8,
            h: 4,
            name: "simple",
            ..sample
        },
        Case {
            w: 29,
            h: 14,
            name: "no-history",
            alias: false,
            ..sample
        },
        Case {
            w: 42,
            h: 19,
            name: "mixed",
            ..sample
        },
    ];
    for name in [
        "steady",
        "reject-depth",
        "reject-empty",
        "reject-normal",
        "reject-material",
        "reject-confidence",
        "no-confidence",
        "outside",
        "cut",
        "border",
        "shift",
        "move",
        "faded",
        "all-black",
        "history-black",
        "sharp-turn",
        "packed-off",
        "diffuse-only",
        "aux-only",
        "caustics-only",
        "limited",
        "weak-normal",
        "low-depth",
        "low-material",
        "low-cut",
        "clip-edge",
        "near-depth",
    ] {
        let packed = name != "packed-off";
        cases.push(Case {
            name,
            w: 16,
            h: 8,
            packed,
            aux: packed,
            alias: packed,
            ..sample
        });
    }
    for seed in 1..=count {
        let w = 1 + (23 * seed) % 129;
        let h = 1 + (51 * seed) % 77;
        let alias = !seed.is_multiple_of(3);
        cases.push(Case {
            name: if edges { "edges" } else { "noise" },
            w,
            h,
            seed,
            alias,
            packed: alias || seed & 1 == 0,
            aux: alias || seed & 2 == 0,
            mask: seed.is_multiple_of(7),
        });
    }
    for name in ["mixed-slow", "mixed-fast"] {
        cases.push(Case {
            name,
            w: 16,
            h: 8,
            ..sample
        });
    }

    cases
}

pub fn mip_witness() -> Case {
    Case {
        w: 8,
        h: 4,
        seed: 1,
        mask: false,
        packed: false,
        aux: false,
        alias: false,
        name: "simple",
    }
}

pub fn unit_exposure(words: &mut [u32]) {
    words[EXPOSURE / 4] = 1.0f32.to_bits();
    words[EXPOSURE / 4 + 1] = 1.0f32.to_bits();
    words[PREV_EXPOSURE / 4] = 1.0f32.to_bits();
}

pub fn timed() -> Vec<Case> {
    let c = Case {
        w: 2288,
        h: 960,
        seed: 1,
        mask: false,
        packed: true,
        aux: true,
        alias: true,
        name: "steady",
    };
    [
        "clear",
        "clear-mask",
        "no-history",
        "mixed",
        "steady",
        "mixed-slow",
        "reject-depth",
        "diffuse-only",
        "aux-only",
        "caustics-only",
    ]
    .into_iter()
    .map(|name| Case {
        name,
        mask: name == "clear-mask",
        ..c
    })
    .collect()
}
