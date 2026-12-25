use std::collections::HashMap;

use crate::gfx10::exec::{EXEC, Host, Machine, Program, Wave};
use crate::harness::asm::Arg;

use super::super::{Addresses, Descriptors, RayNodes, ShaderOptions, Target, translate_gfx10_to_spirv};
use super::{S_ENDPGM, asm, s_mov, simt, words_to_bytes};

pub(super) const LANES: usize = 32;
const RAYS: u32 = 0x1_0000;
const OUT: u32 = 64;
const NODES: u32 = 0x10_0000;
const MISS: u32 = u32::MAX;
const CORNERS: [[usize; 3]; 4] = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]];

pub(super) fn program() -> Vec<u8> {
    let mut words = Vec::new();
    for (k, w) in [0, 1 << 31, 0, 8 << 28 | 1 << 24].into_iter().enumerate() {
        words.extend(s_mov(8 + k as u8, w));
    }
    words.extend(asm("v_lshlrev_b32", Some(Arg::V(16)), &[Arg::Code(128 + 7), Arg::V(0)]));
    words.extend(asm("v_add_nc_u32", Some(Arg::V(16)), &[Arg::Lit(RAYS), Arg::V(16)]));
    words.extend(asm("v_mov_b32", Some(Arg::V(17)), &[Arg::Code(128)]));
    for k in 0..11u32 {
        // global_load_dword v[4 + k], v[16:17], off offset:4k
        words.extend([0xDC30_8000 | (4 * k), (4 + k) << 24 | 0x7D << 16 | 16]);
    }
    words.push(0xBF8C_0000);
    words.extend([0xF198_8F01, 0x0002_0004]);
    // global_store_dwordx4 v[16:17], v[0:3], off offset:64
    words.extend([0xDC78_8000 | OUT, 0x007D_0010]);
    words.push(S_ENDPGM);
    words_to_bytes(&words)
}

struct Memory<'a>(&'a HashMap<u64, u32>);

impl Host for Memory<'_> {
    fn read(&mut self, addr: u64, out: &mut [u8]) -> bool {
        for (k, byte) in out.iter_mut().enumerate() {
            let at = addr + k as u64;
            *byte = (self.0.get(&(at & !3)).copied().unwrap_or(0) >> (8 * (at & 3))) as u8;
        }
        true
    }

    fn executes_images(&self) -> bool {
        true
    }
}

fn on_the_console(program: &Program, mem: &HashMap<u64, u32>) -> Vec<[u32; 4]> {
    let mut start = Wave::new(0);
    start.s[usize::from(EXEC)] = u32::MAX;
    for (lane, value) in start.v[0][..LANES].iter_mut().enumerate() {
        *value = lane as u32;
    }
    let mut host = Memory(mem);
    let mut machine = Machine::new(program, start, &mut host);
    machine.run().unwrap();
    (0..LANES)
        .map(|lane| std::array::from_fn(|k| machine.wave.v[k][lane]))
        .collect()
}

fn lowered(module: &simt::Module<'_>, mut mem: HashMap<u64, u32>) -> Vec<[u32; 4]> {
    simt::execute(module, LANES, &mut mem);
    (0..LANES)
        .map(|lane| {
            let at = u64::from(RAYS) + 128 * lane as u64 + u64::from(OUT);
            std::array::from_fn(|k| mem[&(at + 4 * k as u64)])
        })
        .collect()
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }

    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }

    /// A float of either sign whose magnitude is in [2^lo, 2^(hi + 1)), subnormal below 2^-126.
    fn float(&mut self, lo: i32, hi: i32) -> f32 {
        let e = lo + self.below((hi - lo + 1) as u32) as i32;
        let (sign, m) = (self.next() & 0x8000_0000, self.next() & 0x7F_FFFF);
        let bits = if e >= -126 {
            ((e + 127) as u32) << 23 | m
        } else {
            (1 << 23 | m) >> (-126 - e)
        };
        f32::from_bits(sign | bits)
    }

    fn special(&mut self, x: f32) -> f32 {
        const SPECIAL: [f32; 9] = [
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::MAX,
            -f32::MAX,
            1.0,
            -1.0,
        ];
        if self.below(4) == 0 {
            SPECIAL[self.below(9) as usize]
        } else {
            x
        }
    }
}

/// A normal f32 as the f16 it truncates to; one too large or too small for an f16 as infinity or 0.
fn half(x: f32) -> u32 {
    let bits = x.to_bits();
    let sign = bits >> 16 & 0x8000;
    let e = (bits >> 23 & 0xFF) as i32 - 127 + 15;
    match e {
        _ if x.is_nan() => 0x7E00,
        31.. => sign | 0x7C00,
        ..=0 => sign,
        _ => sign | (e as u32) << 10 | (bits >> 13 & 0x3FF),
    }
}

pub(super) fn options() -> ShaderOptions {
    ShaderOptions {
        wave64: false,
        workgroup_size: [LANES as u32, 1, 1],
        target: Target {
            ray_nodes: RayNodes::Lowered,
            descriptors: Descriptors::Indexed,
            addresses: Addresses::Rebased,
            ..Target::default()
        },
        ..ShaderOptions::default()
    }
}

fn rounding(rtz_f32: bool) -> ShaderOptions {
    let options = options();
    ShaderOptions { target: Target { rtz_f32, ..options.target }, ..options }
}

/// A slab's difference or product never falls below 2^-126, where the lowering is not the interpreter's.
fn lane(rng: &mut Rng, mem: &mut HashMap<u64, u32>, lane: usize) -> u32 {
    let scene = rng.below(5);
    let kind = if scene == 4 {
        5
    } else {
        [0, 1, 2, 3, 4, 5, 5, 4, 5, 6][rng.below(10) as usize]
    };
    let (corner, dir) = match scene {
        1 => ((20, 30), (120, 126)),
        2 => ((10, 20), (-130, -120)),
        _ => ((-4, 3), (-6, 2)),
    };
    let value = |rng: &mut Rng, x: f32| if scene == 3 { rng.special(x) } else { x };
    let origin: [f32; 3] = std::array::from_fn(|_| rng.float(-4, 3));
    let mut dir: [f32; 3] = std::array::from_fn(|_| rng.float(dir.0, dir.1));
    let target: [f32; 3] = std::array::from_fn(|_| rng.float(-4, 3));
    let edges: [[f32; 3]; 2] = std::array::from_fn(|_| std::array::from_fn(|_| rng.float(-4, 1)));
    if kind < 4 && scene != 1 && scene != 2 {
        dir = std::array::from_fn(|c| target[c] - origin[c]);
    }
    let inv = dir.map(|d| 1.0 / d);
    let ahead = rng.float(-1, 3).abs();
    let mut tmax = if rng.below(8) == 0 {
        f32::INFINITY
    } else {
        rng.float(-2, 30).abs()
    };

    let mut words: [u32; 32] = std::array::from_fn(|_| rng.next());
    if kind < 4 {
        for w in &mut words[..15] {
            *w = rng.float(-4, 3).to_bits();
        }
        let around = [
            edges[0],
            edges[1],
            std::array::from_fn(|c| -edges[0][c] - edges[1][c]),
        ];
        for (j, &v) in CORNERS[kind as usize].iter().enumerate() {
            for c in 0..3 {
                words[3 * v + c] = (target[c] + around[j][c]).to_bits();
            }
        }
    } else {
        for w in &mut words[..4] {
            *w = if rng.below(5) == 0 {
                MISS
            } else {
                rng.next() >> 1
            };
        }
        for i in 0..4 {
            for c in 0..3 {
                let low = match i {
                    1 if scene == 4 => origin[c] + dir[c] * ahead - rng.float(-4, 1).abs(),
                    0 | 2 => origin[c] - rng.float(-4, 3).abs(),
                    _ => rng.float(corner.0, corner.1),
                };
                let high = low + rng.float(corner.0 - 2, corner.1).abs();
                let (low, high) = if scene != 4 && rng.below(8) == 0 {
                    (high, low)
                } else {
                    (low, high)
                };
                if kind == 5 {
                    words[4 + 6 * i + c] = low.to_bits();
                    words[4 + 6 * i + 3 + c] = high.to_bits();
                } else {
                    for (h, x) in [(0, low), (1, high)] {
                        let at = 16 + 12 * i + 6 * h + 2 * c;
                        words[at / 4] =
                            words[at / 4] & !(0xFFFF << (8 * (at % 4))) | half(x) << (8 * (at % 4));
                    }
                }
            }
        }
    }
    if scene == 4 {
        // The second child's entry distance rounded to nearest, less a step: what it is rounded
        // toward zero when the nearest was away from zero.
        let enter = (0..3)
            .map(|c| {
                let plane =
                    f32::from_bits(words[4 + 6 + 3 * usize::from(inv[c].is_sign_negative()) + c]);
                (plane - origin[c]) * inv[c]
            })
            .fold(f32::NAN, f32::max);
        if enter > 0.0 && enter.is_finite() {
            tmax = f32::from_bits(enter.to_bits() - 1);
        }
    }

    let node = NODES + 128 * lane as u32;
    let ray = [tmax]
        .into_iter()
        .chain(origin)
        .chain(dir)
        .chain(inv)
        .map(|x| value(rng, x).to_bits());
    for (k, w) in [node >> 6 << 3 | kind].into_iter().chain(ray).enumerate() {
        mem.insert(u64::from(RAYS) + 128 * lane as u64 + 4 * k as u64, w);
    }
    for (k, w) in words.into_iter().enumerate() {
        let w = if k < 4 && kind >= 4 {
            w
        } else {
            value(rng, f32::from_bits(w)).to_bits()
        };
        mem.insert(u64::from(node) + 4 * k as u64, w);
    }
    kind
}

#[test]
fn lowered_ray_nodes_write_the_interpreters_words() {
    let code = program();
    for rtz_f32 in [false, true] {
        check_against_the_interpreter(&code, &rounding(rtz_f32));
    }
}

fn check_against_the_interpreter(code: &[u8], options: &ShaderOptions) {
    let words = translate_gfx10_to_spirv(code, options).unwrap().words;
    let program = Program::new(code, false).unwrap();
    let module = simt::prepare(&words);
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut hits = HashMap::<u32, usize>::new();
    for round in 0..64 {
        let mut mem = HashMap::new();
        let kinds: Vec<u32> = (0..LANES).map(|l| lane(&mut rng, &mut mem, l)).collect();
        let want = on_the_console(&program, &mem);
        let got = lowered(&module, mem);
        for (l, kind) in kinds.into_iter().enumerate() {
            assert_eq!(got[l], want[l], "round {round}, lane {l}, kind {kind}");
            if want[l][0] != MISS && want[l][0] >> 23 & 0xFF != 0xFF {
                *hits.entry(kind).or_default() += 1;
            }
        }
    }
    for kind in 0..6 {
        assert!(hits.get(&kind).copied().unwrap_or(0) >= 10, "{hits:?}");
    }
}
