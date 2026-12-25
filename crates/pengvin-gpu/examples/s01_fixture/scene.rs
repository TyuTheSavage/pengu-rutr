pub const BASE: u32 = 0x2400_0000;
pub const SIDE: usize = 64;
pub const GROUPS: usize = 16;
pub const STRIDE: usize = 0x50000;
const SCENE: usize = 0;
const MODEL: usize = 0x1000;
const UNIFORM: usize = 0x2000;
const SAMPLERS: usize = 0x3000;
const BONE: usize = 0x4000;
const WORLD: usize = 0x5000;
const VIEW: usize = 0x6000;
const SCREEN: usize = 0x7000;
const POSE: usize = 0x8000;
const PARTS: usize = 0x9000;
const CONTROL: usize = 0xa000;
const MESH: usize = 0xb000;
const VERTEX: usize = 0x10000;
const TEXTURES: usize = 0x14000;
const STYLE: usize = 0x18000;
const PAINT: usize = 0x19000;
const FLAGS: usize = 0x1a000;
const DETAIL: usize = 0x1b000;
const OBJECT: usize = 0x1c000;
const MATERIAL: usize = 0x1d000;
const DECAL: usize = 0x1e000;
const TRANSFORM: usize = 0x1f000;
const LOOKUP: usize = 0x20000;
const SETTINGS: usize = 0x21000;
const DIRT: usize = 0x22000;
const PLATE: usize = 0x23000;
const BLANK: usize = 0x24000;
const INDEX: usize = 0x25000;

pub type Push = [u32; 64];
pub const CASES: [(&str, u32); 16] = [
    ("plain", 0x3ffff),
    ("alpha", 0x3ffff),
    ("normal", 0x3faff),
    ("uv", 0x3ffbf),
    ("flat", 0x3cffb),
    ("decal", 0x38fff),
    ("layers", 0x3fcff),
    ("maps", 0x3edff),
    ("shading", 0x3fff0),
    ("coat", 0x2ff7f),
    ("mix", 0),
    ("mixed-index", 0),
    ("no-livery", 0x3fffd),
    ("livery", 0x3fffd),
    ("mixed-no-livery", 0),
    ("mixed-livery", 0),
];

fn w(b: &mut [u8], at: usize, value: u32) {
    b[at..at + 4].copy_from_slice(&value.to_le_bytes());
}
fn words(b: &mut [u8], at: usize, values: &[u32]) {
    for (i, &v) in values.iter().enumerate() {
        w(b, at + 4 * i, v)
    }
}
fn floats(b: &mut [u8], at: usize, values: &[f32]) {
    for (i, &v) in values.iter().enumerate() {
        w(b, at + 4 * i, v.to_bits())
    }
}
fn identity(b: &mut [u8], at: usize, n: usize) {
    for i in 0..n {
        w(b, at + 20 * i, 1f32.to_bits())
    }
}
fn descriptor(b: &mut [u8], at: usize, base: u32, off: usize, bytes: u32) {
    words(b, at, &[base + off as u32, 0, bytes, 0x31016fac])
}
fn mesh(b: &mut [u8], case: usize) {
    const N: [usize; 16] = [
        3, 4, 7, 8, 15, 16, 31, 32, 33, 63, 64, 65, 96, 126, 127, 128,
    ];
    const START: usize = MESH + 12 + 16 * GROUPS;
    let indexed = case == 11;
    let float_uv = case % 2 == 0;
    let float_color = case % 3 == 2;
    words(
        b,
        MESH,
        &[
            GROUPS as u32 | if indexed { 0 } else { 0x60000000 },
            (GROUPS * 128) as u32,
        ],
    );
    for (slot, start, stride, kind) in [
        (0, 512, 8, 0),
        (
            4,
            1024,
            if float_color { 16 } else { 4 },
            if float_color { 0 } else { 6 },
        ),
        (8, 2048, 4, 0),
        (32, 2304, 4, 0),
        (44, 2560, 4, 0),
        (48, 2816, 4, 0),
        (52, 3072, 4, 0),
    ] {
        w(b, VERTEX + slot, start << 7 | stride << 3 | kind);
    }
    for (k, slot) in [12, 16, 56, 60].into_iter().enumerate() {
        w(
            b,
            VERTEX + slot,
            ((4096 + 512 * k as u32) << 7) | if float_uv { (8 << 3) | 2 } else { 4 << 3 },
        )
    }
    floats(b, VERTEX + 96, &[-1., -1., 0.]);
    w(b, VERTEX + 108, 2);
    floats(b, VERTEX + 112, &[1. / 32., 1. / 32., 1. / 64., 2.]);
    for tile in 0..GROUPS {
        let v = N[tile];
        let p = N[15 - tile] - 2;
        let first = 128 * tile;
        words(
            b,
            MESH + 12 + 16 * tile,
            &[
                ((v - 1) | ((p - 1) << 7)) as u32,
                (first | first << 16) as u32,
            ],
        );
        let mut tri = (1 << 7) | ((v - 1) << 14);
        if case % 3 == 1 && tile % 2 == 0 {
            tri = ((v - 1) << 7) | (1 << 14);
        }
        w(b, START + 4 * (first + p - 1), tri as u32);
        for j in 0..v {
            let local = if j == 1 {
                1
            } else if j == v - 1 {
                2
            } else {
                0
            };
            let at = START + GROUPS * 128 * 4 + 2 * (first + j);
            b[at..at + 2].copy_from_slice(&((3 * tile + local) as u16).to_le_bytes());
        }
        for (local, (x, y)) in [(2, 2), (14, 2), (2, 13)].into_iter().enumerate() {
            let i = 3 * tile + local;
            let x = (x + 16 * (tile % 4)) as u32;
            let y = (SIDE - y - 16 * (tile / 4)) as u32;
            words(
                b,
                VERTEX + 512 + 8 * i,
                &[x << 8 | y, (16 + tile as u32) << 16],
            );
            let layer = ((tile + local) % 4) as u32;
            if float_color {
                floats(
                    b,
                    VERTEX + 1024 + 16 * i,
                    &[
                        0.25 + 0.125 * layer as f32,
                        0.625,
                        0.75,
                        layer as f32 / 255.,
                    ],
                );
            } else {
                w(
                    b,
                    VERTEX + 1024 + 4 * i,
                    0x00c09040 + (i as u32 * 3) | (layer << 24),
                );
            }
            let rotated = case >= 4 && i % 2 == 0;
            let n = if rotated {
                0x80000000 | (512 + 3 * i as u32) << 20 | (512 << 10) | 510
            } else {
                0x207f8080
            };
            w(
                b,
                VERTEX + 2048 + 4 * i,
                n | if tile % 2 == 1 { 1 << 30 } else { 0 },
            );
            b[VERTEX + 2304 + i] = (i % 2) as u8;
            w(b, VERTEX + 2560 + 4 * i, 1023 | (576 << 10) | (512 << 20));
            w(b, VERTEX + 2816 + 4 * i, 0x003060a0 | layer << 24);
            w(b, VERTEX + 3072 + 4 * i, 0x00e0b080);
            for k in 0..4 {
                let u = if local == 1 { 0.9375 } else { -0.0625 } + k as f32 * 0.125;
                let v = if local == 2 { 1.125 } else { 0.125 } + tile as f32 * 0.03125;
                let off = VERTEX + 4096 + 512 * k;
                if float_uv {
                    floats(b, off + 8 * i, &[u, v]);
                } else {
                    w(
                        b,
                        off + 4 * i,
                        ((u * 16384.) as i16 as u16) as u32 | ((v * 16384.) as u32) << 16,
                    );
                }
            }
        }
    }
}

fn mixed_paint(b: &mut [u8]) {
    floats(b, STYLE + 120, &[1.]);
    w(b, STYLE + 176, 0);
    floats(b, STYLE + 240, &[0.375, 0.25, 0.125]);
    floats(b, STYLE + 324, &[0.375, 0.5, 0.625, 0.75]);
    for start in [556, 600, 636, 660, 668, 692] {
        floats(b, STYLE + start, &[0.125, 0.875]);
    }
    w(b, STYLE + 712, 2);
    floats(b, STYLE + 748, &[0.125, 0.875, 0.625, 0.5, 0.25, 0.375]);
    for k in 0..17 {
        let mat = LOOKUP + k * 228;
        let i = k as u8;
        let color = [36 + 11 * i, 220 - 10 * i, 56 + 9 * i, 0];
        let curve = [18 + 6 * i, 124 + 8 * i, 116 - 5 * i, 248 - 7 * i];
        let scale_gain = [104 + 8 * i, 16 + 12 * i, 0, 0];
        w(b, mat + 16, u32::from_le_bytes(color));
        w(b, mat + 24, u32::from_le_bytes(curve));
        w(b, mat + 68, u32::from_le_bytes(scale_gain));
    }
}

pub fn expected(tile: usize, x: usize, y: usize) -> u32 {
    let d = if x >= 2 && y >= 2 && (2 * x - 3) * 11 + (2 * y - 3) * 12 < 264 {
        (16 + tile) as f32 / 64.
    } else {
        0.
    };
    d.to_bits()
}
pub fn build(
    origin: u32,
    textures: &[[u32; 8]; 5],
    samplers: &[[u32; 4]; 2],
) -> (Vec<u8>, Vec<Push>) {
    let mut data = vec![0u8; STRIDE * CASES.len()];
    let mut pushes = Vec::new();
    for (case, b) in data.chunks_exact_mut(STRIDE).enumerate() {
        let base = origin + (case * STRIDE) as u32;
        let permutation = usize::from(case == 1);
        let livery = case == 13 || case == 15;
        let case = match case {
            1 => 0,
            13 | 15 => case - 1,
            _ => case,
        };
        let mut push = [0; 64];
        for (slot, offset) in [
            (8, SCENE),
            (9, MODEL),
            (10, UNIFORM),
            (11, VERTEX),
            (15, TEXTURES),
            (16, SAMPLERS),
        ] {
            push[slot] = base + offset as u32;
        }
        for table in [SCENE, MODEL, UNIFORM] {
            for off in (0..4096).step_by(32) {
                descriptor(b, table + off, base, BLANK, 4096)
            }
        }
        for (at, off) in [
            (160, BONE),
            (448, SETTINGS),
            (1312, PLATE),
            (1344, LOOKUP),
            (1472, DECAL),
            (1536, TRANSFORM),
            (1600, DIRT),
            (1760, VIEW),
            (2560, STYLE),
            (2720, PAINT),
            (2752, MATERIAL),
            (2848, OBJECT),
        ] {
            descriptor(b, SCENE + at, base, off, 4096)
        }
        for (at, off) in [
            (0, POSE),
            (64, CONTROL),
            (96, DETAIL),
            (160, MESH),
            (192, SCREEN),
            (224, WORLD),
            (256, PARTS),
            (288, VIEW),
            (320, FLAGS),
        ] {
            descriptor(
                b,
                MODEL + at,
                base,
                off,
                if off == MESH { 0x5000 } else { 4096 },
            )
        }
        descriptor(b, UNIFORM, base, 0x26000, 4096);
        for off in (0..4096).step_by(16) {
            words(b, SAMPLERS + off, &samplers[usize::from(off == 0x4b0)]);
        }
        for n in 0..512 {
            let image = if n == 8 { 4 } else { (n + permutation) % 4 };
            words(b, TEXTURES + n * 32, &textures[image]);
        }
        if case == 11 {
            let table = TEXTURES + 32 * 256;
            words(
                b,
                table,
                &[base + INDEX as u32, 4 << 16, GROUPS as u32, 0x00016fac],
            );
            for i in 0..GROUPS {
                w(b, INDEX + i * 4, i as u32);
            }
            push[13] = (1 << 28) | 256;
        }
        for off in [BONE, BONE + 48, BONE + 96, BONE + 144] {
            identity(b, off, 3)
        }
        for off in [WORLD, WORLD + 64, VIEW + 352, VIEW + 416] {
            identity(b, off, 4)
        }
        floats(b, WORLD + 64 + 48, &[0.125, -0.0625]);
        w(b, POSE + 52, 2);
        w(b, POSE + 116, u32::MAX);
        floats(b, SCREEN + 68, &[64., 64.]);
        floats(b, VIEW + 304, &[64., 64.]);
        floats(b, VIEW + 0x678, &[0.25, 0.625, 0.5, 0.375]);
        for k in 0..4 {
            w(b, PARTS + 4 * k, k as u32);
            let detail = DETAIL + 16 * k;
            w(b, detail + 12, 0x101 + (k as u32) * 0x101);
            if case >= 5 && k != 0 {
                for n in 0..3 {
                    w(b, detail + 4 * n, (k as u32) << 16)
                }
                let layer = DECAL + k * 64;
                w(b, layer, k as u32);
                floats(b, layer + 4, &[1., 0.125, 0.0625]);
                w(b, layer + 36, k as u32);
            }
            let part = PAINT + k * 100;
            words(b, part, &[0x4080c0ff, 0x00ff80c0]);
            for n in [20, 36] {
                w(b, part + n, 0x20103c00)
            }
            w(
                b,
                part + 48,
                if case >= 6 { [0, 1, 8, 0x10001][k] } else { 0 },
            );
            w(b, part + 52, 0x30000000);
            w(b, LOOKUP + 228 * k + 172, (k as u32) << 8 | (k * 29) as u32);
        }
        if case >= 12 {
            w(b, STYLE + 0x3a8, if livery { 4 } else { 0 });
            for k in 0..4 {
                let layer = DECAL + (4 + k) * 64;
                words(
                    b,
                    layer,
                    &[0x101 + k as u32, 0x30003000, 0x3a00, 0x3a000000],
                );
                words(b, layer + 16, &[0xffff, 0x5555, 0xaaaa5555, 0x3333ffff]);
                let map = [[1, 2, 3], [0, 3, 1], [3, 0, 2], [2, 1, 0]][k];
                words(b, layer + 32, &[0, map[0], map[1], map[2]]);
                floats(b, layer + 48, &[1., 1., 1.]);
            }
            for k in 0..17 {
                let part = PAINT + k * 100;
                w(b, part, (0x881c46e3u32).rotate_left(k as u32));
                w(b, part + 4, (0x70c7451cu32).rotate_left(2 * k as u32));
                w(b, part + 48, if k % 2 == 0 { 0x80 } else { 8 });
                w(b, LOOKUP + 228 * k + 8, 0x00fd8080);
                w(b, LOOKUP + 228 * k + 84, 0x38003800);
                w(
                    b,
                    LOOKUP + 228 * k + 172,
                    ((k % 4) as u32) << 8 | (k * 13) as u32,
                );
            }
        }
        w(b, FLAGS, CASES[case].1);
        w(b, SETTINGS + 24, if case % 2 == 1 { 1 << 17 } else { 0 });
        let uni = 0x26000;
        floats(b, uni + 8, &[0.25, 0.75, 0.625, (case % 2) as f32]);
        floats(b, uni + 176, &[1., if case < 4 { -1. } else { 0. }, 1., 1.]);
        floats(b, uni + 208, &[0.5, 1.]);
        floats(b, uni + 244, &[0.375]);
        floats(b, uni + 340, &[0.0625]);
        floats(b, TRANSFORM, &[1., 0., 0.125]);
        floats(b, TRANSFORM + 48, &[0., 1., -0.25]);
        for off in [
            40, 76, 80, 96, 100, 124, 128, 152, 160, 164, 168, 172, 176, 352, 392, 396, 400, 404,
            412, 416, 420, 424, 440, 444, 480, 484, 488, 496, 500, 512, 516, 520, 524, 528, 532,
            536, 544, 548, 552, 592, 596, 600, 604, 620, 700, 704, 728, 736, 740, 956,
        ] {
            floats(b, STYLE + off, &[0.5]);
        }
        w(b, STYLE + 712, 4);
        w(b, STYLE + 944, (case % 4) as u32);
        if case == 14 {
            mixed_paint(b);
        }
        let bias = if case >= 8 { 128 } else { 0 };
        push[14] = bias as u32;
        for slot in 0..32 {
            w(
                b,
                MATERIAL + bias + 4 * slot,
                if matches!(slot, 3 | 4 | 8 | 15) {
                    8
                } else {
                    1 + (slot % 3) as u32
                },
            );
        }
        mesh(b, case);
        pushes.push(push);
    }
    (data, pushes)
}

pub fn check(origin: u32, data: &[u8], pushes: &[Push]) {
    assert_eq!(data.len(), STRIDE * CASES.len());
    assert_eq!(pushes.len(), CASES.len());
    for (idx, (block, push)) in data.chunks_exact(STRIDE).zip(pushes).enumerate() {
        let word = |at| u32::from_le_bytes(block[at..at + 4].try_into().unwrap());
        let base = origin + idx as u32 * STRIDE as u32;
        let offset = |ptr: u32| -> usize {
            let o = (ptr - base) as usize;
            assert!(o < STRIDE);
            o
        };
        if idx >= 12 {
            let style = offset(word(offset(push[8]) + 2560));
            let flags = offset(word(offset(push[9]) + 320));
            let livery = word(style + 0x3a8);
            assert_eq!(word(flags) & 2, 0);
            assert_eq!(livery, if idx % 2 == 1 { 4 } else { 0 });
            if idx >= 14 {
                for start in [556, 600, 636, 660, 668, 692] {
                    let a = f32::from_bits(word(style + start));
                    let b = f32::from_bits(word(style + start + 4));
                    assert!(0. < a && a < b && b < 1.);
                }
                let lookup = offset(word(offset(push[8]) + 1344));
                let mut previous_gain = 0;
                for k in 0..17 {
                    let [scale, gain, _, _] = word(lookup + k * 228 + 68).to_le_bytes();
                    assert!(scale > 85 && gain > previous_gain);
                    previous_gain = gain;
                }
            }
            if livery != 0 {
                let prev = &data[STRIDE * (idx - 1)..STRIDE * idx];
                for byte in SAMPLERS..STRIDE {
                    if byte != style + 0x3a8 {
                        assert_eq!(prev[byte], block[byte]);
                    }
                }
                for channel in [36, 40, 44] {
                    let mut assigned = [false; 4];
                    for part in 0..4 {
                        let tags = word(DETAIL + part * 16 + 12);
                        let id = livery + ((tags - 1) & 255);
                        let slot = word(DECAL + id as usize * 64 + channel);
                        assigned[slot as usize] = true;
                    }
                    assert!(assigned.into_iter().all(|x| x));
                }
            }
        }
        let mesh = offset(word(offset(push[9]) + 160));
        let vertex = offset(push[11]);
        let count = (word(mesh) & 0x1ffff) as usize;
        assert_eq!(count, GROUPS);
        let triangles = mesh + 12 + count * 16;
        let vertices = triangles + 4 * word(mesh + 4) as usize;
        let material = offset(word(offset(push[8]) + 2752)) + push[14] as usize;
        for i in 0..32 {
            assert_eq!(word(material + 4 * i) == 8, matches!(i, 3 | 4 | 8 | 15));
            assert!(word(material + 4 * i) < 9)
        }
        for g in 0..count {
            let tile = if push[13] >> 28 & 1 == 1 {
                let d = offset(push[15]) + (push[13] & 1023) as usize * 32;
                word(offset(word(d)) + 4 * g) as usize
            } else {
                g
            };
            assert_eq!(tile, g);
            let info = word(mesh + 12 + tile * 16);
            let starts = word(mesh + 16 + tile * 16);
            let mut coords = Vec::new();
            let n = 1 + (info >> 7 & 127) as usize;
            for t in 0..n {
                let tri = word(triangles + 4 * ((starts >> 16) as usize + t));
                if t + 1 < n {
                    assert_eq!(tri, 0);
                    continue;
                }
                for c in 0..3 {
                    let lane = (tri >> (7 * c)) & 127;
                    assert!(lane <= info & 127);
                    let pos = vertices + 2 * ((starts & 65535) + lane) as usize;
                    let k = u16::from_le_bytes(block[pos..pos + 2].try_into().unwrap()) as usize;
                    assert!(k < 48);
                    let stream = word(vertex) as usize;
                    let off = vertex + ((stream >> 7) & 0x1fffffc) + ((stream >> 3) & 60) * k;
                    let (a, b) = (word(off), word(off + 4));
                    let x = (a >> 8) as usize;
                    let y = SIDE - (((b & 65535) << 8 | a & 255) as usize);
                    assert_eq!(b >> 16, (16 + tile) as u32);
                    coords.push((x - 16 * (tile % 4), y - 16 * (tile / 4)));
                }
            }
            coords.sort();
            assert_eq!(coords, [(2, 2), (2, 13), (14, 2)]);
        }
    }
    assert_eq!(
        (0..SIDE * SIDE)
            .filter(|&i| expected(0, i % 16, i / SIDE % 16) != 0f32.to_bits())
            .count(),
        66 * GROUPS
    );
}

pub fn dense(data: &mut [u8], pushes: &mut [Push], size: usize) {
    const START: usize = MESH + 12 + 16 * GROUPS;
    const STREAM: usize = 0x28000;
    const STEP: usize = 80;
    assert!(STREAM + 512 + STEP * GROUPS * 81 <= STRIDE);
    assert!(matches!(size, 64 | 128 | 256));
    for (b, push) in data.chunks_exact_mut(STRIDE).zip(pushes) {
        floats(b, SCREEN + 68, &[size as f32; 2]);
        floats(b, VIEW + 304, &[size as f32; 2]);
        let indexed = push[13] != 0;
        push[11] = push[8] + STREAM as u32;
        let slots = [
            (0, 8),
            (4, 16),
            (8, 4),
            (12, 8),
            (16, 8),
            (32, 4),
            (44, 4),
            (48, 4),
            (52, 4),
            (56, 8),
            (60, 8),
        ];
        let mut start = 512usize;
        for (slot, bytes) in slots {
            let off = STREAM + slot;
            let tag = match slot {
                12 | 16 | 56 | 60 => 2,
                _ => 0,
            };
            w(b, off, ((start as u32) << 7) | (bytes << 3) | tag);
            start += bytes as usize * GROUPS * 81;
        }
        assert!(STREAM + start <= STRIDE);
        let get = |b: &[u8], off: usize| u32::from_le_bytes(b[off..off + 4].try_into().unwrap());
        let addr = |b: &[u8], slot: usize, i: usize| {
            let v = get(b, STREAM + slot) as usize;
            STREAM + ((v >> 7) & 0x1fffffc) + if slot == 32 { i } else { ((v >> 3) & 60) * i }
        };
        floats(b, STREAM + 96, &[-1., -1., 0.]);
        w(b, STREAM + 108, 2);
        floats(b, STREAM + 112, &[1. / 64., 1. / 64., 1. / 64., 2.]);
        for g in 0..GROUPS {
            let first = 128 * g;
            let cells = if g % 4 == 1 { 4 } else { 8 };
            let row = cells + 1;
            let vertices = row * row;
            let tris = 2 * cells * cells;
            words(
                b,
                MESH + 12 + 16 * g,
                &[
                    ((vertices - 1) | ((tris - 1) << 7)) as u32,
                    (first | first << 16) as u32,
                ],
            );
            for i in 0..vertices {
                let index = g * 81 + i;
                let entry = START + GROUPS * 128 * 4 + 2 * (first + i);
                b[entry..entry + 2].copy_from_slice(&(index as u16).to_le_bytes());
                let (cx, cy) = (i % row, i / row);
                let (x, y) = (
                    g % 4 * 32 + 4 + 24 * cx / cells,
                    g / 4 * 32 + 4 + 24 * cy / cells,
                );
                let pos = addr(b, 0, index);
                words(
                    b,
                    pos,
                    &[((x << 8) | (128 - y)) as u32, ((16 + g) << 16) as u32],
                );
                let layer = ((g + i / row + i % row) % 4) as u32;
                let color = addr(b, 4, index);
                floats(
                    b,
                    color,
                    &[
                        0.25 + 0.125 * layer as f32,
                        0.625,
                        0.75,
                        layer as f32 / 255.,
                    ],
                );
                let old = VERTEX + 2048 + 4 * (3 * g + i % 3);
                let code = get(b, old);
                for (slot, v) in [
                    (8, code),
                    (44, 1023 | (576 << 10) | (512 << 20)),
                    (48, 0x003060a0 | layer << 24),
                    (52, 0x00e0b080),
                ] {
                    let off = addr(b, slot, index);
                    w(b, off, v);
                }
                let sk = addr(b, 32, index);
                b[sk] = ((index + usize::from(indexed)) & 1) as u8;
                for (k, slot) in [12, 16, 56, 60].into_iter().enumerate() {
                    let off = addr(b, slot, index);
                    floats(
                        b,
                        off,
                        &[
                            cx as f32 / cells as f32 + k as f32 / 8. - 0.0625,
                            cy as f32 / cells as f32 + g as f32 / 32. + 0.125,
                        ],
                    );
                }
            }
            for i in 0..cells * cells {
                let p = i % cells + row * (i / cells);
                let a = [p, p + 1, p + row];
                let d = [p + row, p + 1, p + row + 1];
                for (k, [x, y, z]) in [a, d].into_iter().enumerate() {
                    assert!(x < vertices && y < vertices && z < vertices);
                    w(
                        b,
                        START + 4 * (first + 2 * i + k),
                        (x | (y << 7) | (z << 14)) as u32,
                    );
                }
            }
        }
    }
}

include!("edge.rs");
