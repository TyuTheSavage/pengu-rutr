#![allow(dead_code)]

use pengvin_shader::harness::asm::{Arg, END, Mods, assemble};
use pengvin_shader::native::ComputeIo;

pub const TITLE: [u32; 4] = [0, 0x8000_0000, 0xffff_ffff, 0x8900_03ff];
pub const MISS: u32 = u32::MAX;
pub const RAY_IO: ComputeIo = ComputeIo { rsrc2: 12 << 1, threads: [64, 1, 1] };

pub type Boxes = [(u32, [f32; 3], [f32; 3]); 4];

pub fn put(nodes: &mut [u8], at: usize, words: &[u32]) {
    for (k, w) in words.iter().enumerate() {
        nodes[at + 4 * k..at + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
    }
}

pub fn box32(nodes: &mut [u8], at: usize, boxes: &Boxes) {
    let mut words: Vec<u32> = boxes.iter().map(|b| b.0).collect();
    for (_, low, high) in boxes {
        words.extend(low.iter().chain(high).map(|x| x.to_bits()));
    }
    words.extend([0; 4]);
    put(nodes, at, &words);
}

pub fn box16(nodes: &mut [u8], at: usize, boxes: &Boxes) {
    put(nodes, at, &boxes.map(|b| b.0));
    for (i, (_, low, high)) in boxes.iter().enumerate() {
        for (c, x) in low.iter().chain(high).enumerate() {
            let to = at + 16 + 12 * i + 2 * c;
            let half = pengvin_shader::gfx10::exec::num::f32_to_f16(*x, false);
            nodes[to..to + 2].copy_from_slice(&half.to_le_bytes());
        }
    }
}

pub fn triangles(nodes: &mut [u8], at: usize, corners: &[[f32; 3]; 5], id: u32) {
    let mut words: Vec<u32> = corners.iter().flatten().map(|x| x.to_bits()).collect();
    words.push(id);
    put(nodes, at, &words);
}

pub fn code(wide: bool) -> Vec<u8> {
    let shift = |to: u8, by: u16| {
        assemble("v_lshlrev_b32", Some(Arg::V(to)), &[Arg::Code(128 + by), Arg::V(0)], Mods::default())
            .expect("v_lshlrev_b32")
    };
    let load = |to: u32, offset: u32| vec![0xdc38_8000 | offset, to << 24 | 1];
    let intersect = vec![if wide { 0xf19c_8f01 } else { 0xf198_8f01 }, 0x0002_0004];
    let store = vec![0xdc78_8000, 2 << 16 | 20];
    [shift(1, 6), shift(20, 4), load(4, 0), load(8, 16), load(12, 32), intersect, store, vec![END]]
        .iter()
        .flatten()
        .flat_map(|w| w.to_le_bytes())
        .collect()
}
