use crate::gfx10::Encoding;

use super::Card;

fn missing_on_rdna2(encoding: Encoding, opcode: u16) -> bool {
    match encoding {
        Encoding::Vop2 => matches!(opcode, 0x1f..=0x21),
        Encoding::Vop3 => matches!(opcode, 0x141),
        _ => false,
    }
}

fn missing_on_rdna3(encoding: Encoding, opcode: u16) -> bool {
    match encoding {
        Encoding::Sop1 => matches!(opcode, 0x11..=0x12 | 0x35),
        Encoding::Sopp => matches!(opcode, 0x1e | 0x28),
        Encoding::Smem => matches!(
            opcode,
            0x5..=0x7 | 0x10..=0x12 | 0x15..=0x1a | 0x21 | 0x24..=0x25 | 0x28..=0x2a | 0x40..=0x4c
                | 0x60..=0x6c | 0x80..=0x8c | 0xa0..=0xac
        ),
        Encoding::Vop2 => matches!(opcode, 0xd | 0x1f..=0x21),
        Encoding::Vop1 => matches!(opcode, 0x41),
        Encoding::Vop3 => matches!(opcode, 0x141 | 0x342..=0x343 | 0x35a),
        Encoding::Vop3p => matches!(opcode, 0x14..=0x16),
        Encoding::Ds => matches!(opcode, 0x80..=0x8b | 0x8d | 0x92..=0x93 | 0x95 | 0xc0..=0xcb | 0xcd | 0xd2..=0xd3),
        Encoding::Mubuf => matches!(opcode, 0x5e..=0x60),
        Encoding::Mimg => matches!(
            opcode,
            0x1d..=0x1f | 0x51 | 0x54..=0x56 | 0x58..=0x59 | 0x5c..=0x5e | 0x68..=0x6f
        ),
        Encoding::Flat => matches!(opcode, 0x5e..=0x60),
        Encoding::Global => matches!(opcode, 0x5e..=0x60),
        _ => false,
    }
}

fn missing_on_rdna4(encoding: Encoding, opcode: u16) -> bool {
    match encoding {
        Encoding::Sopk => matches!(opcode, 0x3..=0xe | 0x17..=0x1c),
        Encoding::Sop1 => matches!(opcode, 0x11..=0x12 | 0x35),
        Encoding::Sopp => matches!(opcode, 0x1e | 0x28),
        Encoding::Smem => matches!(
            opcode,
            0x5..=0x7 | 0x10..=0x12 | 0x15..=0x1a | 0x1f | 0x21 | 0x24..=0x25 | 0x28..=0x2a | 0x40..=0x4c
                | 0x60..=0x6c | 0x80..=0x8c | 0xa0..=0xac
        ),
        Encoding::Vop2 => matches!(opcode, 0x2 | 0x6 | 0xd | 0x1f..=0x21),
        Encoding::Vop1 => matches!(opcode, 0x41),
        Encoding::Vopc => matches!(
            opcode,
            0x0 | 0xf..=0x10 | 0x1f..=0x20 | 0x2f..=0x30 | 0x3f | 0x80 | 0x87 | 0x90 | 0x97 | 0xa0 | 0xa7
                | 0xb0 | 0xb7 | 0xc0 | 0xc8 | 0xd0 | 0xd8 | 0xe0 | 0xef..=0xf0 | 0xff
        ),
        Encoding::Vop3 => matches!(opcode, 0x141 | 0x164..=0x167 | 0x2ff | 0x342..=0x343 | 0x35a),
        Encoding::Vop3p => matches!(opcode, 0x14..=0x16),
        Encoding::Ds => matches!(
            opcode,
            0x11 | 0x18..=0x1d | 0x31 | 0x34 | 0x3f | 0x51 | 0x71 | 0x80..=0x8b | 0x8d | 0x92..=0x93 | 0x95
                | 0xc0..=0xcb | 0xcd | 0xd2..=0xd3
        ),
        Encoding::Mubuf => matches!(opcode, 0x3e | 0x5e..=0x60 | 0x71..=0x72),
        Encoding::Mimg => matches!(opcode, 0x1d | 0x51 | 0x54..=0x56 | 0x58..=0x59 | 0x5c..=0x5e | 0x68..=0x6f),
        Encoding::Flat => matches!(opcode, 0x3e | 0x5e..=0x60),
        Encoding::Global => matches!(opcode, 0x3e | 0x5e..=0x60),
        _ => false,
    }
}

pub(super) fn runs(card: Card, encoding: Encoding, opcode: u16) -> bool {
    let (encoding, opcode) = match (encoding, opcode) {
        (Encoding::Vop3, 0..0x100) => (Encoding::Vopc, opcode),
        (Encoding::Vop3, 0x100..0x140) => (Encoding::Vop2, opcode - 0x100),
        (Encoding::Vop3, 0x180..0x200) => (Encoding::Vop1, opcode - 0x180),
        own => own,
    };
    match card {
        Card::Rdna2 => !missing_on_rdna2(encoding, opcode),
        Card::Rdna3 => !missing_on_rdna3(encoding, opcode),
        Card::Rdna4 => !missing_on_rdna4(encoding, opcode),
    }
}
