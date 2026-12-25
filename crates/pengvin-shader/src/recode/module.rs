use std::collections::HashMap;

use crate::spirv::MeshTopology;

use super::*;

pub const MAGIC: u32 = 0x4343_5650;
pub const VERSION: u32 = 2;

pub const HAS_BARRIER: u32 = 1 << 1;
const NO_STORES: u32 = 1 << 2;

const HEAD: usize = 40;

const REGISTER: u32 = 0 << 30;
const VALUE: u32 = 1 << 30;
const WIDE: u32 = 2 << 30;
const NOTHING: u32 = 3 << 30;

pub fn is_module(words: &[u32]) -> bool {
    matches!(words, [MAGIC, VERSION, _, count, _, ..] if *count as usize == words.len() || halves(words).is_some())
}

pub fn halves(words: &[u32]) -> Option<(&[u32], &[u32])> {
    let (early, plain) = words.split_at_checked(*words.get(3)? as usize)?;
    (is_module(early) && is_module(plain)).then_some((early, plain))
}

fn argument(words: &mut Vec<u32>, a: &Arg) {
    match *a {
        Arg::Reg(r, n) => words.push(REGISTER | u32::from(r) | u32::from(n) << 16),
        Arg::Value(x, bytes) if bytes < 8 => words.extend([VALUE | u32::from(bytes), x as u32]),
        Arg::Value(x, _) => words.extend([WIDE, x as u32, (x >> 32) as u32]),
        Arg::Attribute(index, chan, high) => {
            words.push(NOTHING | 1 << 29 | u32::from(index) | u32::from(chan) << 8 | u32::from(high) << 10);
        }
        Arg::None => words.push(NOTHING),
    }
}

fn stage_number(stage: ShaderStage) -> u32 {
    match stage {
        ShaderStage::Compute => 0,
        ShaderStage::Pixel => 1,
        ShaderStage::Mesh => 2,
        _ => 3,
    }
}

pub(crate) fn encode(program: &Program<'_>) -> Vec<u32> {
    let o = program.options;
    let mut names: Vec<&'static str> = vec![];
    let mut places: HashMap<&'static str, u32> = HashMap::new();
    let mut body = vec![];
    for b in &program.blocks {
        body.extend([b.kind, b.depth, b.next.len() as u32, b.insts.len() as u32]);
        body.extend(b.next.iter().map(|&n| n as u32));
        for x in &b.insts {
            body.push(
                x.format as u32
                    | u32::from(x.e64) << 8
                    | (x.defs.len() as u32) << 9
                    | (x.args.len() as u32) << 12
                    | u32::from(x.target.is_some()) << 17,
            );
            body.push(match x.code {
                Code::Console(c) => c.into(),
                Code::Card(name) => {
                    1 << 31
                        | *places.entry(name).or_insert_with(|| {
                            names.push(name);
                            names.len() as u32 - 1
                        })
                }
            });
            x.defs.iter().chain(&x.args).for_each(|a| argument(&mut body, a));
            body.extend(x.extra.0);
            if let Some(target) = x.target {
                body.push(target as u32);
            }
        }
    }
    let mut text = vec![];
    for name in &names {
        let mut bytes = name.as_bytes().to_vec();
        bytes.resize(bytes.len() / 4 * 4 + 4, 0);
        text.push(bytes.len() as u32 / 4);
        text.extend(bytes.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)));
    }
    let data: Vec<u32> = if program.code_data {
        program.code.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect()
    } else {
        vec![]
    };
    let scalars = (0..SGPRS).rev().find(|&r| program.taken.has(r)).map_or(1, |r| u32::from(r) + 1);
    let interpolants = &program.interpolants;
    let mut words = vec![0u32; HEAD];
    words[0] = MAGIC;
    words[1] = VERSION;
    words[2] = stage_number(o.stage);
    words[4] = u32::from(program.has_barrier()) * HAS_BARRIER | u32::from(!program.stores) * NO_STORES;
    words[5] = match program.card {
        Card::Rdna2 => 0x0a03,
        Card::Rdna3 => 0x0b00,
        Card::Rdna4 => 0x0c00,
    };
    words[6] = if o.wave64 { 64 } else { 32 };
    words[7] = program.vgprs.max(1).into();
    words[8] = scalars;
    words[9] = program.lds_bytes;
    words[10] = o.float_mode.into();
    words[11] = o.compute_rsrc2;
    words[12..15].copy_from_slice(&o.workgroup_size.map(|n| n.max(1)));
    words[14] *= program.shares;
    words[15] = o.ps_input_addr;
    words[16] = program.depth_control;
    words[17] = program.colors;
    words[18] = program.color_mask;
    words[19] = program.depth;
    words[20] = u32::from(o.ps_per_sample) | u32::from(program.blends_pair()) << 1;
    words[21] = interpolants.len() as u32;
    words[22] = program.positions;
    words[23] = program.clip;
    words[24] = program.params;
    words[25] = o.mesh_max_vertices;
    words[26] = o.mesh_max_primitives;
    words[27] = match o.mesh_topology {
        MeshTopology::Points => 1,
        MeshTopology::Lines => 2,
        MeshTopology::Triangles => 3,
    };
    words[28] = program.inputs.len() as u32;
    words[29] = names.len() as u32;
    words[30] = program.blocks.len() as u32;
    words[31] = data.len() as u32;
    words.extend_from_slice(interpolants);
    for i in &program.inputs {
        words.push(i.source as u32 | i.detail << 8);
        argument(&mut words, &i.to);
    }
    words.extend(text);
    words.extend(body);
    words.extend(data);
    words[3] = words.len() as u32;
    words
}
