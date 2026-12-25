use super::*;
use pengvin_shader::gfx10::exec::{Host, Machine, Program, Wave};

pub const STRIDE: u32 = 0x20000;
pub const SIZE: u32 = 128;
const PLANS: &[&[u32]] = &[
    &[1, 15],
    &[0, 4, 3],
    &[2, 0, 1, 0],
    &[2, 1, 0, 2, 6],
    &[0, 0, 3, 0, 2, 0],
    &[2, 0, 1, 0, 3, 0, 4],
    &[0, 0, 0, 0, 0, 0, 1],
    &[1, 1, 1, 1, 1, 1, 1],
    &[0; 7],
];

// Seven-row S17 grids sampled on the stress route. These exercise the live size range
// with synthetic geometry, including long runs in one row and empty rows.
const RIGID_PLANS: &[&[u32]] = &[
    &[1, 1, 2, 4, 1, 1, 9],
    &[11, 9, 1, 23, 21, 4, 1],
    &[89, 23, 21, 2, 12, 21, 6],
    &[82, 8, 37, 8, 1, 175, 157],
    &[0, 5, 166, 1, 250, 256, 21],
    &[180, 204, 198, 51, 332, 59, 76],
];

pub struct Draw {
    pub push: [u32; 64],
    pub groups: [u32; 3],
}

pub struct Sample {
    pub singles: Vec<Draw>,
    pub rows: Option<Draw>,
    pub active: u32,
    pub probe: u32,
}

pub struct Cases {
    pub direct: Vec<Sample>,
    pub batches: Vec<Sample>,
    pub prefixes: Vec<u8>,
}

fn single(base: u32, stage: Stage, case: u32, count: u32) -> Draw {
    let model = base + case * STRIDE;
    let mut push = [0; 64];
    if stage == Stage::S17 {
        push[9] = model + 96;
        push[10] = model + 0x8000;
        push[13] = base + 0x400;
    } else {
        push[8] = model + 0x1000;
        push[9] = model;
        push[11] = model + 0x8000;
        push[15] = base + 0x400;
    }
    Draw {
        push,
        groups: [count, 1, 1],
    }
}

impl Cases {
    pub fn build(base: u32, stage: Stage, pointers: u64) -> Self {
        assert_eq!(
            (MESH_ROW_WORDS, MESH_ROW_COUNT, MESH_ROW_PREFIX),
            (9..15, 7, 23..25)
        );
        assert_eq!(pointers % 16, 0);
        let n = stage.probes() as u32;
        let direct = (0..n)
            .map(|case| Sample {
                singles: vec![single(base, stage, case, 16)],
                rows: None,
                active: 16,
                probe: case,
            })
            .collect();
        let mut batches = Vec::new();
        let mut prefixes = Vec::new();
        let extra = if stage == Stage::S17 {
            RIGID_PLANS
        } else {
            &[]
        };
        for mode in (0..3).chain(12..n) {
            for (k, plan) in PLANS.iter().chain(extra).enumerate() {
                if mode >= 12 && k != 7 {
                    continue;
                }
                let mut packed = single(base, stage, mode, 0);
                let mut singles = Vec::new();
                let mut active = 0u32;
                let pointer = pointers + prefixes.len() as u64;
                for row in 0..MESH_ROW_COUNT {
                    let count = plan.get(row as usize).copied().unwrap_or(0);
                    let case = if mode < 12 {
                        3 * ((k as u32 + row) % 4) + mode
                    } else {
                        mode
                    };
                    let mut draw = single(base, stage, case, count);
                    draw.push[8] = packed.push[8];
                    if stage == Stage::S17 {
                        assert!(count <= scene::LARGE_ROW as u32);
                        draw.push[12] = (1 << 28) | (active % 16);
                    } else {
                        draw.push[13] = (1 << 28) | active.min(15);
                    }
                    packed.push[mesh_row(row)].copy_from_slice(&draw.push[MESH_ROW_WORDS]);
                    if count != 0 {
                        singles.push(draw)
                    }
                    active += count;
                    prefixes.extend(active.to_le_bytes());
                }
                assert!(stage == Stage::S17 || active <= 16);
                prefixes.extend(0u32.to_le_bytes());
                packed.push[MESH_ROW_PREFIX]
                    .copy_from_slice(&[pointer as u32, (pointer >> 32) as u32]);
                packed.groups = [active, 1, 1];
                batches.push(Sample {
                    singles,
                    rows: Some(packed),
                    active,
                    probe: mode,
                });
            }
        }
        Self {
            direct,
            batches,
            prefixes,
        }
    }
}

struct Memory<'a> {
    base: u32,
    data: &'a [u8],
    joints: u64,
}
impl Host for Memory<'_> {
    fn read(&mut self, addr: u64, out: &mut [u8]) -> bool {
        let Some(offset) = addr.checked_sub(u64::from(self.base)).map(|n| n as usize) else {
            return false;
        };
        let Some(src) = self.data.get(offset..).and_then(|b| b.get(..out.len())) else {
            return false;
        };
        let within = offset % STRIDE as usize;
        if let Some(delta) = within.checked_sub(scene::JOINTS)
            && delta < 64 * 48
        {
            self.joints |= 1 << (delta / 48);
        }
        out.copy_from_slice(src);
        true
    }
    fn writable(&mut self, _: u64, _: usize) -> bool {
        false
    }
}

pub fn validate(ps: &PrimitiveStage, base: u32, data: &[u8], cases: &Cases) -> Result<()> {
    let prog = Program::new(&ps.code, true)
        .unwrap()
        .starting(ps.float_mode)
        .with_vgprs(ps.vgprs);
    let mut total = 0;
    for case in cases.direct.iter().chain(&cases.batches) {
        let mut tile = 0;
        let influences = scene::influences(case.probe);
        for draw in &case.singles {
            let push = &draw.push;
            let (nv, nt) = match case.probe {
                12..=14 => (3, 1),
                15.. => (32, 32),
                _ => [(32, 32), (83, 92), (128, 128), (92, 92)]
                    [((push[9] - base) / STRIDE / 3) as usize],
            };
            for group in 0..draw.groups[0] {
                let start = |id: u32| {
                    let mut w = Wave::new(ps.lds_bytes as usize);
                    w.s[3] = id << 24;
                    w.s[126..128].fill(u32::MAX);
                    w.s[8..25].copy_from_slice(&push[..17]);
                    w.v[5].fill(group << 7);
                    w
                };
                let mut h = Memory {
                    base,
                    data,
                    joints: 0,
                };
                let mut j = Memory {
                    base,
                    data,
                    joints: 0,
                };
                let mut a = Machine::new(&prog, start(0), &mut h);
                let mut b = Machine::new(&prog, start(1), &mut j);
                a.code_base = 1 << 44;
                b.code_base = 1 << 44;
                let (mut x, mut y) = (0, 0);
                loop {
                    let l = a.run_from(x, true).unwrap();
                    b.wave.lds.copy_from_slice(&a.wave.lds);
                    b.wave.lds_t.copy_from_slice(&a.wave.lds_t);
                    let r = b.run_from(y, true).unwrap();
                    a.wave.lds.copy_from_slice(&b.wave.lds);
                    a.wave.lds_t.copy_from_slice(&b.wave.lds_t);
                    if l.is_none() && r.is_none() {
                        break;
                    }
                    x = l.unwrap();
                    y = r.unwrap();
                }
                let mut verts = 0;
                let mut tris = 0;
                for m in [&a, &b] {
                    assert!(m.fx.writes.is_empty());
                    if let Some(s) = m.fx.exports.get(&12) {
                        for i in 0..64 {
                            if s.lanes >> i & 1 == 0 {
                                continue;
                            }
                            let [x, y, z, w] = s.values[i].map(f32::from_bits);
                            assert_eq!(w, 1.);
                            assert!((0.0..1.0).contains(&z));
                            if tile == 0 && (13..=14).contains(&case.probe) {
                                assert_eq!(z.to_bits(), 0x3e978000, "deformation contracted");
                            }
                            if let Some(weights) = &influences {
                                let shift: f32 = weights
                                    .iter()
                                    .map(|&(joint, weight)| joint as f32 * weight as f32 / 255.)
                                    .sum();
                                let rest_z = if verts < 3 { 16 } else { 17 + verts % 15 };
                                let expected = ((rest_z + tile) as f32 + shift) / 64.;
                                assert!(
                                    z.to_bits().abs_diff(expected.to_bits()) <= 4,
                                    "probe {} tile {tile} z={z} expected={expected}",
                                    case.probe
                                );
                            }
                            let pos = [x, y].map(|v| (v + 1.) * 64.);
                            assert_eq!(
                                pos.map(|v| (v / 32.).floor() as u32),
                                [tile % 4, tile / 4 % 4]
                            );
                            verts += 1;
                        }
                    }
                    if let Some(s) = m.fx.exports.get(&20) {
                        for i in 0..64 {
                            if s.lanes >> i & 1 == 0 {
                                continue;
                            }
                            if case.probe == 12 {
                                assert_eq!(
                                    s.values[i][0],
                                    (1 << 10) | (2 << 20),
                                    "primitive not clamped"
                                );
                            }
                            for k in [0, 10, 20] {
                                assert!(((s.values[i][0] >> k) & 1023) < nv)
                            }
                            tris += 1;
                        }
                    }
                }
                if let Some(weights) = &influences {
                    let mask = weights.iter().fold(0, |mask, &(id, _)| mask | (1u64 << id));
                    assert_eq!(
                        h.joints | j.joints,
                        mask,
                        "joint loads for probe {}",
                        case.probe
                    );
                    if tile == 0 && case.rows.is_none() {
                        println!("skin probe={} joint_weights={weights:?}", case.probe);
                    }
                }
                assert_eq!((verts, tris), (nv, nt));
                tile += 1;
                total += 1;
            }
        }
        assert_eq!(tile, case.active);
    }
    println!(
        "cpu meshlets={total} singles={} batches={} addressing=ok",
        cases.direct.len(),
        cases.batches.len()
    );
    Ok(())
}
