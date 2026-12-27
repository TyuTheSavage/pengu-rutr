use std::sync::OnceLock;

use pengvin_shader::native::{NativeProgram, StageIo};

mod denoise;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Skip {
    #[default]
    None,
    Lights,
    Lod,
    Gi,
    Denoise,
    Hair,
    Sun,
    All,
}

pengvin_core::choices!(Skip {
    Skip::None => "None",
    Skip::Lights => "Local Light Limit",
    Skip::Lod => "Distant Light Shadows",
    Skip::Gi => "Indirect Lighting",
    Skip::Denoise => "Shadow Filtering",
    Skip::Hair => "Hair Shadows",
    Skip::Sun => "Sun Shadow Alpha Test",
    Skip::All => "All",
});

impl Skip {
    fn allows(self, pass: Self) -> bool {
        self != Self::All && self != pass
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Passes {
    pub local: bool,
    pub distant: bool,
    pub sun: bool,
    pub skip: Skip,
}

static PASSES: OnceLock<Passes> = OnceLock::new();

pub(super) fn shader_key() -> [u8; 6] {
    PASSES.get().copied().map_or([0; 6], Passes::shader_key)
}

impl Passes {
    pub fn configure(self) {
        if self.local || self.sun || self.distant {
            PASSES.set(self).expect("RT shadows already configured");
        }
    }

    pub fn hair(self) -> bool {
        self.enabled(Skip::Hair)
    }

    fn enabled(self, pass: Skip) -> bool {
        let active = match pass {
            Skip::Lights | Skip::Denoise | Skip::Hair => self.local,
            Skip::Lod => self.distant,
            Skip::Sun => self.sun,
            Skip::Gi => self.local || self.sun || self.distant,
            Skip::None | Skip::All => false,
        };
        active && self.skip.allows(pass)
    }

    pub fn shader_key(self) -> [u8; 6] {
        let [lights, denoise, lod, gi, sun] = [Skip::Lights, Skip::Denoise, Skip::Lod, Skip::Gi, Skip::Sun].map(|pass| self.enabled(pass));
        [self.local, lights, denoise, lod, gi, sun].map(u8::from)
    }
}

#[derive(Clone, Copy, Debug)]
enum Program {
    Balance,
    Classifier,
    Poisson,
    Packed,
    Distant,
    MixedProbes(usize),
    SharedProbes,
}

impl Program {
    fn identify(cs: &NativeProgram, passes: &Passes) -> Option<Self> {
        let StageIo::Cs(io) = &cs.io else { return None };
        let (program, pass, vgprs, group, digest) = match cs.code.len() {
            12224 => (Self::Balance, Skip::Lights, 96, [8, 6, 1], "901a93250eabb087ae73474fc624b86b9ca396ab56f80954107decf1697c1fc4"),
            12864 => (Self::Classifier, Skip::Lights, 128, [8, 8, 1], "1f2f5600438126665070683421a3ce57e4f4a6940d1bffa7ea2af4ea8e67e551"),
            10496 => (Self::Poisson, Skip::Denoise, 32, [8, 8, 1], "2b260b37ca08bd27de3181106badcfac632f6137916436d89c85efae07eff037"),
            10624 => (Self::Packed, Skip::Denoise, 40, [8, 8, 1], "34cf8c95cd5721a555e136705cb4e6b8dfd107408d1204af1eac734b57364d42"),
            22376 => (Self::Distant, Skip::Lod, 80, [8, 4, 1], "f2d6c00e94feb645af070ed3274ef90459b85544e62fc37d238ab5a3f8f22736"),
            14656 => (Self::MixedProbes(0x32c), Skip::Gi, 64, [32, 1, 1], "023fe80881ee5939511197edbc6f8ab648bf88fd77bdb08f49d09261f839c6f1"),
            21056 => (Self::MixedProbes(0x334), Skip::Gi, 64, [32, 1, 1], "4c4471a18ee3ca053230d03511f206911685a615540d56b81edf038296cc80ac"),
            17384 => (Self::SharedProbes, Skip::Gi, 64, [32, 1, 1], "66b84747ab3cdfbc9047951f4dde68aa3fb42ba48b75dde952f827d8fc59d35a"),
            26088 => (Self::SharedProbes, Skip::Gi, 64, [32, 1, 1], "787e74f57183b4a5828ed575a83ec316d9e0e0d385123dad7c1fb5ad7fe6f22a"),
            _ => return None,
        };
        let active = match pass {
            Skip::Denoise => passes.local,
            _ => passes.enabled(pass),
        };
        let wave64 = matches!(pass, Skip::Lights | Skip::Denoise);
        (active
            && cs.wave64 == wave64
            && cs.vgprs == vgprs
            && io.threads == group
            && (!wave64 || io.lds_bytes() == 0)
            && blake3::hash(&cs.code).to_hex().as_str() == digest)
            .then_some(program)
    }
}

pub(super) fn sun_alpha(id: u32) -> bool {
    PASSES.get().is_some_and(|passes| passes.enabled(Skip::Sun)) && pengvin_shader::spirv::sun_trace(shipped_id(id))
}

pub(super) fn shipped_id(id: u32) -> u32 {
    match id {
        0xf3b0_6f07 => 0x49fe_ac3c,
        0xdaf4_09b2 => 0x7092_fb0d,
        0x7cc0_61a5 => 0x07a7_2baf,
        0x5010_bca6 => 0x6214_2fc4,
        0x4dd5_612b => 0xc5b2_09ab,
        _ => super::sun_rays::shipped_id(id),
    }
}

pub(super) fn apply(cs: &mut NativeProgram) {
    let Some(passes) = PASSES.get() else { return };
    let Some(program) = Program::identify(cs, passes) else { return };
    let StageIo::Cs(io) = &mut cs.io else { return };
    let code = &mut cs.code;
    let id = pengvin_shader::spirv::program_id(code);
    let lds = |bytes: u32| bytes.div_ceil(512) << 15;
    match program {
        Program::Balance => code[0x1728] = int(63) as u8,
        Program::Classifier => {
            classifier(code);
            io.rsrc2 |= lds(64 * 64 * 4);
        }
        Program::Poisson | Program::Packed if !passes.enabled(Skip::Denoise) => {
            super::rt_shadow_denoise::apply(code);
            return;
        }
        Program::Poisson | Program::Packed => {
            denoise::filter(code, matches!(program, Program::Packed));
            io.rsrc2 |= lds(64 * 8);
        }
        Program::Distant => write(code, 0x19c4, &[0x20]),
        Program::MixedProbes(at) => write(code, at, &[mov(4, v(4)), NOP]),
        Program::SharedProbes => write(code, 0x390, &[mov(14, v(12))]),
    }
    tracing::debug!(
        ?program,
        original = format_args!("{id:08x}"),
        patched = format_args!("{:08x}", pengvin_shader::spirv::program_id(code)),
        "RT shadows"
    );
}

const NOP: u32 = 0xbf80_0000;
const WAIT_LGKM: u32 = 0xbf8c_c07f;
const LSHL_ADD: u32 = 0x346;
const LSHL_REV: u32 = 0x01a;

fn v(reg: u32) -> u32 {
    256 + reg
}

fn int(n: u32) -> u32 {
    128 + n
}

fn mov(dst: u32, src: u32) -> u32 {
    0x7e00_0200 | dst << 17 | src
}

fn vop2(op: u32, dst: u32, src0: u32, reg: u32) -> u32 {
    op << 25 | dst << 17 | reg << 9 | src0
}

fn vop3(op: u32, dst: u32, a: u32, b: u32, c: u32) -> [u32; 2] {
    [0xd400_0000 | op << 16 | dst, a | b << 9 | c << 18]
}

fn write(code: &mut [u8], at: usize, words: &[u32]) {
    for (bytes, word) in code[at..at + words.len() * 4].as_chunks_mut::<4>().0.iter_mut().zip(words) {
        bytes.copy_from_slice(&word.to_le_bytes());
    }
}

fn replace(code: &mut [u8], start: usize, end: usize, words: &[u32]) {
    let at = start + words.len() * 4;
    assert!(at + 4 <= end);
    write(code, start, words);
    write(code, at, &[0xbf82_0000 | ((end - at - 4) / 4) as u32]);
    for bytes in code[at + 4..end].as_chunks_mut::<4>().0 {
        bytes.copy_from_slice(&NOP.to_le_bytes());
    }
}

fn classifier(code: &mut [u8]) {
    const LANE: u32 = 122;
    const ADDRESS: u32 = 123;
    const MBCNT_LO: u32 = 0x365;
    const MBCNT_HI: u32 = 0x366;
    const WRITE_B32: u32 = 0x00d;
    const READ_B32: u32 = 0x036;
    code[0x0ccc] = int(63) as u8;
    code[0x272c] = int(63) as u8;
    const WRITE_SLOT: u32 = 30;
    const READ_SLOT: u32 = 1;
    for (slot, start, end) in [(WRITE_SLOT, 0x2388, 0x24e4), (READ_SLOT, 0x2794, 0x2820)] {
        let mut ops = Vec::new();
        ops.extend(vop3(MBCNT_LO, LANE, 0xc1, int(0), 0));
        ops.extend(vop3(MBCNT_HI, LANE, 0xc1, v(LANE), 0));
        ops.extend(vop3(LSHL_ADD, ADDRESS, v(slot), int(6), v(LANE)));
        ops.push(vop2(LSHL_REV, ADDRESS, int(2), ADDRESS));
        if slot == WRITE_SLOT {
            ops.extend([0xd800_0000 | WRITE_B32 << 18, ADDRESS | 67 << 8]);
        } else {
            ops.extend([0xd800_0000 | READ_B32 << 18, ADDRESS | 27 << 24, WAIT_LGKM]);
        }
        replace(code, start, end, &ops);
    }
}
