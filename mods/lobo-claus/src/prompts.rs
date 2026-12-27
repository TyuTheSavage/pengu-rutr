//! What the player can do with him, in the corner of the screen where the title writes such things: its own words, in the
//! player's language, and its own buttons, for whatever they play with.

use pengvin_mod::Host;

use crate::animal::joaat;

pub const PET: u8 = 1;
pub const PICK_UP: u8 = 2;
pub const SHARE: u8 = 4;
pub const THROW: u8 = 8;
pub const PUT_DOWN: u8 = 16;
pub const STOW: u8 = 32;

/// The words by the number the title has them under, and the control whose button is shown: on a controller, and with
/// keyboard and mouse. The controls are only for the picture, `buttons` does the listening.
/// The title puts each new one on top of the others, so the last comes first here.
const ALL: [(u8, u32, &str, &str); 6] = [
    (
        PUT_DOWN,
        0x10D3_78CC,
        "INPUT_OPEN_WHEEL_MENU",
        "INPUT_MELEE_COUNTER",
    ),
    (
        STOW,
        0x1767_E36E,
        "INPUT_OPEN_WHEEL_MENU",
        "INPUT_MELEE_COUNTER",
    ),
    (THROW, 0x0A73_98ED, "INPUT_CONTEXT_RT", "INPUT_CONTEXT_RT"),
    (
        PICK_UP,
        0x18D5_7C0E,
        "INPUT_OPEN_WHEEL_MENU",
        "INPUT_MELEE_COUNTER",
    ),
    (SHARE, 0xC24C_5876, "INPUT_CONTEXT_X", "INPUT_CONTEXT_X"),
    (PET, 0x3878_E6B2, "INPUT_CONTEXT_A", "INPUT_CONTEXT_Y"),
];

const BEGIN: u64 = 0xA5AE_6BE6_FB06_821B;
const CONTROL: u64 = 0x6B5F_7DA7_4ACA_D48B;
const TEXT: u64 = 0x62CF_E87A_B90C_8339;
const PRIORITY: u64 = 0x2F2E_9D76_35DB_0AD7;
const TRANSPORT: u64 = 0x38C5_99AA_7891_B5CA;
const STANDARD: u64 = 0x6688_8BE4_3399_A986;
const END: u64 = 0x5DD5_2746_0855_D969;
const VISIBLE: u64 = 0x021F_8A11_8EDE_A533;
const ENABLED: u64 = 0xC59C_F2DE_75F0_4B2F;
const DELETE: u64 = 0xB2EC_30A6_FF12_1772;
const VALID: u64 = 0x22EA_7656_CB8B_9604;

pub struct Prompts {
    host: Host,
    shown: [Option<u32>; ALL.len()],
    wanted: u8,
    pad: bool,
}

impl Prompts {
    pub fn new(host: Host) -> Self {
        Self {
            host,
            shown: [None; ALL.len()],
            wanted: 0,
            pad: false,
        }
    }

    fn change(&self, native: u64, arguments: &[u64]) {
        // SAFETY: on the script thread; every caller below passes the native's own arguments.
        unsafe { self.host.natives().call_void(native, arguments) };
    }

    /// Shows these, and no others. On the script thread, every frame.
    pub fn show(&mut self, wanted: u8, pad: bool) {
        let there = |id: u32| {
            // SAFETY: as above; the prompt's number, and a yes or no.
            unsafe { self.host.natives().call::<1>(VALID, &[id.into()]) }
                .is_some_and(|[yes]| yes & 0xFF != 0)
        };
        let same = wanted == self.wanted
            && pad == self.pad
            && self.shown.iter().flatten().all(|id| there(*id));
        if same {
            return;
        }
        // all of them anew, or they would change places
        for id in std::mem::take(&mut self.shown).into_iter().flatten() {
            if there(id) {
                self.change(DELETE, &[id.into()]);
            }
        }
        (self.wanted, self.pad) = (wanted, pad);
        self.shown = std::array::from_fn(|i| {
            (wanted & ALL[i].0 != 0)
                .then(|| self.make(i, pad))
                .flatten()
        });
    }

    fn make(&self, i: usize, pad: bool) -> Option<u32> {
        let (_, text, on_pad, on_keys) = *ALL.get(i)?;
        // SAFETY: as above; no arguments, and the new prompt's number.
        let [id] = unsafe { self.host.natives().call::<1>(BEGIN, &[]) }?;
        let id = u64::from(id as u32);
        let control = joaat(if pad { on_pad } else { on_keys });
        self.change(CONTROL, &[id, control.into()]);
        self.change(TEXT, &[id, text.into()]);
        self.change(PRIORITY, &[id, 3]);
        self.change(TRANSPORT, &[id, 0]);
        self.change(STANDARD, &[id, 0]);
        self.change(END, &[id]);
        self.change(VISIBLE, &[id, 1]);
        self.change(ENABLED, &[id, 1]);
        Some(id as u32)
    }
}
