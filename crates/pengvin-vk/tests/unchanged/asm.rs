use std::collections::HashMap;

use pengvin_shader::gfx10::{Encoding, Instruction};
use pengvin_shader::harness::asm::{Mods, Sdwa, assemble, assemble_sdwa};

pub use pengvin_shader::harness::asm::Arg::{self, Code, Lit, S, V};

pub const ZERO: Arg = Code(128);
pub const ONE: Arg = Code(129);
pub const ALL: Arg = Code(193);
pub const VCC: Arg = S(106);
pub const M0: Arg = S(124);
pub const EXEC: Arg = S(126);

pub const TABLE: u8 = 0;
pub const VIEW: u8 = 20;
pub const SAMPLER: u8 = 28;
pub const INPUT: u8 = 32;
pub const OUTPUT: u8 = 36;
pub const LOADED: std::ops::Range<u8> = 4..16;
pub const RESULT: u8 = 16;
pub const FOLD: u8 = 30;
const POINTER: u8 = 60;

const NO_BASE: u32 = 125;

fn opcode(encoding: Encoding, name: &str) -> u32 {
    (0..0x400u16)
        .find(|&op| Instruction::new(0, encoding, op, Vec::new()).name() == Some(name))
        .unwrap_or_else(|| panic!("no {name}"))
        .into()
}

#[derive(Clone, Copy)]
pub struct Shape {
    pub dim: u32,
    pub dmask: u32,
    pub glc: bool,
    pub a16: bool,
    pub d16: bool,
    pub r128: bool,
}

pub const FLAT: Shape = Shape { dim: 1, dmask: 15, glc: false, a16: false, d16: false, r128: false };

pub struct Asm {
    pub wave64: bool,
    words: Vec<u32>,
    labels: HashMap<&'static str, usize>,
    jumps: Vec<(usize, &'static str)>,
}

impl Asm {
    pub fn new(wave64: bool) -> Self {
        Self { wave64, words: Vec::new(), labels: HashMap::new(), jumps: Vec::new() }
    }

    pub fn raw(&mut self, words: &[u32]) {
        self.words.extend_from_slice(words);
    }

    pub fn op(&mut self, name: &str, dst: Option<Arg>, src: &[Arg]) {
        self.with(name, dst, src, Mods::default());
    }

    pub fn with(&mut self, name: &str, dst: Option<Arg>, src: &[Arg], mods: Mods) {
        self.raw(&assemble(name, dst, src, mods).unwrap_or_else(|| panic!("assemble {name}")));
    }

    pub fn carry(&mut self, name: &str, dst: Arg, carry: u8, src: &[Arg]) {
        self.with(name, Some(dst), src, Mods { abs: carry & 7, opsel: carry >> 3, ..Mods::default() });
    }

    pub fn sdwa(&mut self, name: &str, dst: Option<Arg>, src: &[Arg], sdwa: Sdwa) {
        self.raw(&assemble_sdwa(name, dst, src, sdwa).unwrap_or_else(|| panic!("assemble {name}")));
    }

    pub fn sdwa_scalar(&mut self, name: &str, dst: Arg, src: Arg, scalar: u8, sdwa: Sdwa) {
        self.sdwa(name, Some(dst), &[src, V(scalar)], sdwa);
        *self.words.last_mut().unwrap() |= 1 << 31;
    }

    pub fn dpp(&mut self, name: &str, dst: u8, src: [u8; 2], control: u32) {
        let op = opcode(Encoding::Vop2, name);
        self.raw(&[op << 25 | u32::from(dst) << 17 | u32::from(src[1]) << 9 | 0xFA, 0xFF << 24 | control << 8 | u32::from(src[0])]);
    }

    pub fn mask(&mut self, name: &str, dst: Arg, src: &[Arg]) {
        let name = format!("{name}_b{}", if self.wave64 { 64 } else { 32 });
        self.op(&name, Some(dst), src);
    }

    pub fn sopp(&mut self, name: &str, value: u16) {
        self.raw(&[0xBF80_0000 | opcode(Encoding::Sopp, name) << 16 | u32::from(value)]);
    }

    pub fn wait(&mut self) {
        self.sopp("s_waitcnt", 0);
    }

    pub fn jump(&mut self, name: &str, label: &'static str) {
        self.jumps.push((self.words.len(), label));
        self.sopp(name, 0);
    }

    pub fn label(&mut self, label: &'static str) {
        self.labels.insert(label, self.words.len());
    }

    pub fn scalar_load(&mut self, name: &str, dst: u8, base: u8, offset: u32) {
        self.raw(&[0x3D << 26 | opcode(Encoding::Smem, name) << 18 | u32::from(dst) << 6 | u32::from(base) >> 1, NO_BASE << 25 | offset]);
    }

    pub fn scalar_load_at(&mut self, name: &str, dst: u8, base: u8, at: u8) {
        self.raw(&[0x3D << 26 | opcode(Encoding::Smem, name) << 18 | u32::from(dst) << 6 | u32::from(base) >> 1, u32::from(at) << 25]);
    }

    pub fn buffer(&mut self, name: &str, data: u8, address: u8, view: u8, flags: u32) {
        let op = opcode(Encoding::Mubuf, name);
        self.raw(&[0x38 << 26 | op >> 7 << 25 | (op & 0x7F) << 18 | flags, 128 << 24 | u32::from(view) >> 2 << 16 | u32::from(data) << 8 | u32::from(address)]);
    }

    pub fn typed(&mut self, name: &str, format: u32, data: u8, address: u8, view: u8, flags: u32) {
        let op = opcode(Encoding::Mtbuf, name);
        self.raw(&[
            0x3A << 26 | format << 19 | (op & 7) << 16 | flags,
            128 << 24 | op >> 3 << 21 | u32::from(view) >> 2 << 16 | u32::from(data) << 8 | u32::from(address),
        ]);
    }

    pub fn image(&mut self, name: &str, data: u8, address: u8, shape: Shape) {
        let op = opcode(Encoding::Mimg, name);
        self.raw(&[
            0x3C << 26
                | (op & 0x7F) << 18
                | u32::from(shape.r128) << 15
                | u32::from(shape.glc) << 13
                | shape.dmask << 8
                | shape.dim << 3
                | op >> 7,
            u32::from(shape.d16) << 31
                | u32::from(shape.a16) << 30
                | u32::from(SAMPLER) >> 2 << 21
                | u32::from(VIEW) >> 2 << 16
                | u32::from(data) << 8
                | u32::from(address),
        ]);
    }

    pub fn group(&mut self, name: &str, dst: u8, address: u8, data: [u8; 2], offset: u32) {
        self.raw(&[
            0x36 << 26 | opcode(Encoding::Ds, name) << 18 | offset,
            u32::from(dst) << 24 | u32::from(data[1]) << 16 | u32::from(data[0]) << 8 | u32::from(address),
        ]);
    }

    pub fn global(&mut self, name: &str, dst: u8, address: u8, data: u8, base: Option<u8>, offset: u32) {
        self.raw(&[
            0x37 << 26 | opcode(Encoding::Global, name) << 18 | 2 << 14 | offset,
            u32::from(dst) << 24 | base.map_or(NO_BASE, u32::from) << 16 | u32::from(data) << 8 | u32::from(address),
        ]);
    }

    pub fn interpolate(&mut self, dst: u8, attribute: u32, channel: u32) {
        let to = u32::from(dst) << 18 | attribute << 10 | channel << 8;
        self.raw(&[0x32 << 26 | to, 0x32 << 26 | 1 << 16 | to | 1]);
    }

    pub fn flat(&mut self, dst: u8, attribute: u32, channel: u32) {
        self.raw(&[0x32 << 26 | 2 << 16 | u32::from(dst) << 18 | attribute << 10 | channel << 8 | 2]);
    }

    pub fn export(&mut self, target: u32, flags: u32, regs: [u8; 4]) {
        self.raw(&[0x3E << 26 | target << 4 | flags, u32::from_le_bytes(regs)]);
    }

    pub fn table(&mut self, user: u8, loads: &[(&str, u8, u32)]) {
        self.op("s_mov_b32", Some(S(POINTER)), &[S(user)]);
        self.op("s_mov_b32", Some(S(POINTER + 1)), &[ZERO]);
        for &(name, dst, offset) in loads {
            self.scalar_load(name, dst, POINTER, offset);
        }
        self.wait();
    }

    pub fn texture(&mut self) {
        self.table(TABLE, &[("s_load_dwordx8", VIEW, 0), ("s_load_dwordx4", SAMPLER, 32)]);
    }

    pub fn views(&mut self) {
        self.table(TABLE + 2, &[("s_load_dwordx4", INPUT, 64), ("s_load_dwordx4", OUTPUT, 80)]);
    }

    pub fn tables(&mut self) {
        self.texture();
        self.views();
    }

    pub fn inputs(&mut self) {
        self.tables();
        for (k, reg) in LOADED.step_by(4).enumerate() {
            self.buffer("buffer_load_dwordx4", reg, 0, INPUT, IDXEN | 16 * k as u32);
        }
        self.wait();
        self.op("v_mov_b32", Some(V(FOLD)), &[ZERO]);
    }

    pub fn fold(&mut self, reg: u8, count: u8) {
        for k in reg..reg + count {
            self.op("v_xor_b32", Some(V(FOLD)), &[V(k), V(FOLD)]);
        }
    }

    pub fn store(&mut self, reg: u8, offset: u32) {
        self.buffer("buffer_store_dword", reg, 0, OUTPUT, IDXEN | offset);
    }

    pub fn finish(mut self) -> Vec<u8> {
        self.sopp("s_endpgm", 0);
        for (at, label) in self.jumps {
            self.words[at] |= u32::from((self.labels[label] as i32 - at as i32 - 1) as u16);
        }
        self.words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }
}

pub const OFFEN: u32 = 1 << 12;
pub const IDXEN: u32 = 1 << 13;
pub const GLC: u32 = 1 << 14;
pub const EXPORT_DONE: u32 = 1 << 11;
pub const EXPORT_LAST: u32 = 3 << 11;
pub const EXPORT_HALVES: u32 = 1 << 10;
