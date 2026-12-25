use super::{Native, Natives, Ped, call, cells, flag};
use crate::script_hook::Cells;

pub(super) const PISTOL: u64 = 0x362C_337E;
pub(super) const C4: u64 = 0x25EA_E03C;
/// The title's weapons, to find the ones a player carries.
#[rustfmt::skip]
pub(super) const WEAPONS: &[u32] = &[
    0x7D03_1916, 0xD733_B1A7, 0x92F5_E3A1, 0x3CCE_9A46, 0xFF62_BC03, 0x88DF_12FD, 0x48E8_4F9C, 0xECD5_BD09,
    0x3053_EF4E, 0x9CC2_B16E, 0x2107_ACB4, 0x01A4_0E9B, 0x6D5E_5545, 0x2677_C539, 0x3C46_58E4, 0xA92F_0EF8,
    0xC911_2B30, 0x5920_42F5, 0x3E02_3216, 0x7B7A_2465, 0xD20C_3144, 0xD188_2243, 0x78F7_8BAD, 0x534C_170A,
    0xA856_495A, 0x61C6_EF2D, 0x2AC4_081F, 0x9C77_67FE, 0xCECD_88AB, 0xA8E9_2E55, 0xA13B_CF8E, 0xB935_906B,
    0xE920_3A47, 0xDBF1_6A2E, 0x8869_50EC, 0xB661_7F6E, 0x5EA6_E528, 0x185A_E7B8, 0x29E4_8687, 0x665A_20B5,
    0x3043_58ED, 0x433E_022D, 0x9B1C_613C, 0x848F_20FB, 0x74C2_BED3, 0x901E_5FDC, 0xE957_8D10, 0x318E_1251,
    0xA50E_7DA7, 0xCD64_ED9F, 0xBB05_E17E, 0x8D61_85FC, 0xA602_3444, 0xB4CE_B6BD, 0x98E7_9C22, 0x3BB4_EDF6,
    0x573F_E73A, 0xF59F_9D17, 0xD5B2_8DE0, 0x92B2_4A47, 0x0EF7_F5B4, 0xF591_E1D5, 0x4969_611C, 0xB205_1B12,
    0x0A1A_9ED3, 0x5C8D_3FBB, 0xF836_34D3, 0xDE4A_FAD0, 0x8899_6B66, 0xC92D_C245, 0x2304_6C43, 0xC911_BFE8,
    0x7351_511C, 0x820C_695B, 0xD39B_ACD9, 0xCC39_3D09, 0x3B20_9582, 0xF863_3A63, 0x7115_D13A, 0xEC26_DA4A,
    0x9BAD_FC50, 0xB446_5A0D, 0xD5CB_E3C6, 0x6B44_EFE1, 0x2F75_6162, 0x6370_1876, 0x79ED_8F18, 0x298D_4E30,
    0x54BE_4720, 0x6390_0E61, 0x98FD_64C0, 0xBB98_E9A9, 0xB77A_8708, 0x9A4E_3D8B, 0xE41E_D6A6, 0xF685_0EB5,
    0xF6F0_83A9, 0x2F82_4957, 0x06A2_16BD, 0x29EB_8AE0, 0x1F1A_340C, 0xCCCA_787D, 0x82AC_E2D4, 0xE225_6499,
    0xEBA4_BBDE, 0x300A_EA9F, 0x3229_39ED, 0x73C0_E6BD, 0x13A8_DC79, 0xF238_661C, 0xC24E_18BF, 0x9007_14B7,
    0xBC1A_27DB, 0xA2FB_1CAE, 0x3AA9_EF96, 0x2E40_179C, 0xDA8C_5BF2, 0xB46F_4EFE, 0xBA57_F42A, 0x362C_337E,
    0x7A06_F871, 0xA4C5_1AAE, 0x9061_7EE6, 0x218C_BD7D, 0x1E83_BCDB, 0x0208_AC5F, 0x1D1E_ABBB, 0x2B14_D923,
    0x6D3C_24F6, 0x74FB_F8D2, 0x7C99_88A1, 0x8A47_693C, 0xF2FB_85F4, 0x57B9_9612, 0x29A3_6C83, 0xFA94_B2A7,
    0x57F8_C9B6, 0x86F4_CC1D, 0xC9B4_2369, 0x1FEF_3CBD, 0xE62B_E403, 0xC468_68A4, 0xB094_2FB7, 0xE685_E32F,
    0x796A_1F2A, 0xEF09_5C0C, 0x8FC7_EF8A, 0x3058_D715, 0x4CAA_58EA, 0x3FE3_E5E2, 0xBD56_DB74, 0x9DCF_0EA2,
    0x9A60_5B86, 0x1CDD_313E, 0xACBF_3E81, 0xCF33_9C0D, 0x6B99_2EEE, 0xD9B5_9571, 0xC85C_8AB8, 0xA4C7_9BDE,
    0xE169_7765, 0x83E0_1A9B, 0x2479_75D7, 0x5875_B5DC, 0x58A6_DAA2, 0xA3A5_3E1C, 0x857A_5CD9, 0x6A30_89E9,
    0xC856_ABDF, 0x01B4_2DD9, 0xFE23_E55B, 0x6231_5124, 0x5DD5_E66D, 0x331E_81BD, 0x5523_0E04, 0x9232_EFAB,
    0xFE4F_1686, 0x260E_29A8, 0xA1A4_10AF, 0x731A_673B, 0xAFA6_33BB, 0xED6E_6008, 0xAA6E_1BAB, 0x9156_5D94,
    0xEAF3_7D56, 0x72E7_B75C, 0x49C9_C264, 0x5CDD_CF5F, 0x49B2_0F3C, 0x6EE1_85AC, 0xDD26_FA33, 0xD17E_2826,
    0x34AF_1DB6, 0x72D1_DA9D, 0xD993_F28B, 0x9BFB_EA47, 0x5B5C_4885, 0x517A_B3F0, 0x0CFB_4649, 0xBD77_38E4,
    0xE820_0B5D, 0x2EDA_FB4B, 0x2ADA_4BA0, 0xDC97_2F17, 0x7F02_43FE, 0xBA5C_92A6, 0x25DC_BACC, 0x015E_D820,
    0xF802_B279, 0x2874_E26D, 0x0D8D_730A, 0xFFE8_A461, 0xBCE9_3FE3, 0x062A_5E7F, 0xBCD8_E602, 0x7B06_C824,
    0xF032_2204, 0x9FCA_D864, 0x6160_8186, 0x42A2_194A, 0x457B_FA09, 0xE1FD_32E0, 0xA96D_4140, 0x0905_EDB5,
    0xA0F6_D6A7, 0xD8C4_E146, 0x47DA_1DB2, 0xD75A_BF0B, 0xC79A_FBE5, 0x5BCC_9B46, 0x4ACF_C529, 0xE33B_F980,
    0xFB1F_3128, 0xF8F8_C23C, 0x3A7F_4DE1, 0xCF54_BB17, 0xF6A4_9C8C, 0x07CF_1F5A, 0x3DB0_3763, 0xC4E9_D4ED,
    0x862C_AD44, 0x027D_F103, 0x369B_15FB, 0xF31C_A13A, 0xC537_7222, 0x44B3_E022, 0xD25B_A34B, 0x1EA1_A5F8,
    0x3A06_D479, 0x9FEF_19BC, 0x40A0_9237, 0x25EA_E03C, 0x6323_18EC, 0xA17B_7528, 0x3DEF_9F33, 0x3AE8_5D33,
    0x0E1E_5FB9, 0x8B79_A666, 0xD61F_5F2D, 0x7B80_6ACE, 0xC64C_C482, 0x7DA4_8F3F, 0xAC7C_117B, 0x4BEF_5D10,
    0x7074_FFEF, 0x2478_4CF6, 0x8A54_5EC9, 0xC35C_9BF1, 0xF52B_6B10, 0xB371_B958, 0x9B87_7501, 0xEDDA_1BF8,
    0x243A_8090, 0x7537_DA1A, 0x2B9F_448B, 0xF30B_0622, 0x83B3_9584, 0x4828_1305, 0x2E30_4DF6, 0x241C_85A2,
    0x7708_0F3E, 0x5694_B416, 0x40C2_BFB8, 0x4F9E_6ACE, 0x5357_41A4, 0x6531_E559, 0xE39F_FE2C, 0x817F_229B,
];

pub(super) fn current(n: &Natives<'_>, [a, b]: Ped) -> u64 {
    let mut weapon = cells(&[]);
    call(
        n,
        Native::CurrentWeapon,
        &[a, b, weapon.0.as_mut_ptr() as u64, 0, 0],
        1,
    );
    weapon.0[0] & 0xffff_ffff
}

pub(super) fn select(n: &Natives<'_>, [a, b]: Ped, weapon: u64) {
    call(n, Native::SelectWeapon, &[a, b, weapon, 1, 0, 0, 0, 0], 0);
}

struct Ammo {
    kind: u64,
    original: u64,
}

impl Ammo {
    fn read(n: &Natives<'_>, [a, b]: Ped, weapon: u64) -> Option<Self> {
        let kind = call(n, Native::WeaponAmmoType, &[a, b, weapon], 1)[0] & 0xffff_ffff;
        if kind == 0 {
            return None;
        }
        let original = call(n, Native::AmmoCount, &[a, b, kind], 1)[0] & 0xffff_ffff;
        Some(Self { kind, original })
    }

    fn count(&self, n: &Natives<'_>, [a, b]: Ped) -> u64 {
        call(n, Native::AmmoCount, &[a, b, self.kind], 1)[0] & 0xffff_ffff
    }

    fn set(&self, n: &Natives<'_>, [a, b]: Ped, count: u64) {
        call(n, Native::SetAmmo, &[a, b, self.kind, count, 0], 0);
    }
}

pub(super) struct Weapon {
    pub(super) hash: u64,
    added: bool,
    id: Option<Cells>,
    clip: Option<u32>,
    ammo: Option<Ammo>,
}

impl Weapon {
    pub(super) fn new(n: &Natives<'_>, ped: Ped, hash: u64) -> Self {
        Self {
            hash,
            added: false,
            id: None,
            clip: None,
            ammo: Ammo::read(n, ped, hash),
        }
    }

    pub(super) fn carried(&self, n: &Natives<'_>, [a, b]: Ped) -> bool {
        flag(n, Native::CarryingWeapon, &[a, b, self.hash])
    }

    /// Whether the weapon has a kind of ammunition, so that it can be refilled.
    pub(super) fn takes_ammo(&self) -> bool {
        self.ammo.is_some()
    }

    /// Asks for the weapon, unless the player carries it: the task that brings it, which must be held until it ends.
    pub(super) fn equip(&mut self, n: &Natives<'_>, ped: Ped, token: u32) -> Option<u64> {
        if self.carried(n, ped) {
            return None;
        }
        let [a, b] = ped;
        let one = 0xffff_ffff_0000_0001;
        let reason = 0xe4df_46d5_0000_0000;
        self.added = !flag(n, Native::OwnsWeapon, &[a, b, self.hash, 0, 0]);
        let args = [a, b, 0, 0, self.hash, one, reason, 0, 0, u64::from(token)];
        Some(call(n, Native::GiveWeapon, &args, 1)[0])
    }

    pub(super) fn remember(&mut self, n: &Natives<'_>, ped: Ped) {
        let found = self.id.is_none() && self.identify(n, ped);
        let read = self.hash != C4 && self.clip.is_none() && {
            self.clip = self.clip_ammo(n, ped);
            self.clip.is_some()
        };
        if found || read {
            tracing::info!(weapon=self.hash,temporary=self.added,clip=?self.clip,"Rush hour: equipment");
        }
    }

    fn identify(&mut self, n: &Natives<'_>, ped: Ped) -> bool {
        if current(n, ped) != self.hash {
            return false;
        }
        let [a, b] = ped;
        let mut id = cells(&[]);
        let ptr = id.0.as_mut_ptr() as u64;
        if !flag(n, Native::CurrentWeaponId, &[a, b, ptr]) || id.0[..2] == [0, 0] {
            return false;
        }
        self.id = Some(id);
        true
    }

    fn clip_ammo(&mut self, n: &Natives<'_>, [a, b]: Ped) -> Option<u32> {
        let ptr = self.id.as_mut()?.0.as_mut_ptr() as u64;
        let mut clip = 0u32;
        flag(n, Native::ClipAmmo, &[a, b, (&raw mut clip) as u64, ptr]).then_some(clip)
    }

    pub(super) fn load(&mut self, n: &Natives<'_>, ped: Ped, rounds: u32) -> Option<u32> {
        self.remember(n, ped);
        self.clip?;
        let [a, b] = ped;
        let ptr = self.id.as_mut()?.0.as_mut_ptr() as u64;
        call(n, Native::SetClipAmmo, &[a, b, ptr, rounds.into()], 1);
        self.clip_ammo(n, ped)
    }

    /// Rounds currently loaded in the clip. The reserve count (`AmmoCount`) stays put while firing.
    pub(super) fn clip_count(&mut self, n: &Natives<'_>, ped: Ped) -> Option<u32> {
        if self.id.is_none() {
            self.remember(n, ped);
        }
        self.clip_ammo(n, ped)
    }

    pub(super) fn reserve(&self) -> u64 {
        u64::from(!self.added || self.ammo.as_ref().is_some_and(|ammo| ammo.original > 0))
    }

    pub(super) fn refill(&mut self, n: &Natives<'_>, ped: Ped, rounds: u64) -> Result<u64, String> {
        let name = if self.hash == C4 { "C4" } else { "pistol" };
        if !self.carried(n, ped) {
            return Err(format!("The player is missing the {name}"));
        }
        if self.ammo.is_none() {
            self.ammo = Ammo::read(n, ped, self.hash);
            if self.added
                && let Some(ammo) = &mut self.ammo
            {
                ammo.original = 0;
            }
        }
        let ammo = self
            .ammo
            .as_ref()
            .ok_or_else(|| format!("Missing ammunition for the {name}"))?;
        if ammo.count(n, ped) < rounds {
            ammo.set(n, ped, rounds);
        }
        let count = ammo.count(n, ped);
        if count < rounds {
            return Err(format!("Not enough ammunition for the {name}"));
        }
        Ok(count)
    }

    pub(super) fn count(&self, n: &Natives<'_>, ped: Ped) -> Option<u64> {
        self.ammo.as_ref().map(|ammo| ammo.count(n, ped))
    }

    pub(super) fn restore(&mut self, n: &Natives<'_>, ped: Ped) {
        let [a, b] = ped;
        if self.added && self.id.is_none() && self.carried(n, ped) {
            select(n, ped, self.hash);
            self.remember(n, ped);
        }
        if let Some(ammo) = &self.ammo
            && ammo.count(n, ped) != ammo.original
        {
            ammo.set(n, ped, ammo.original);
        }
        if let Some(mut id) = self.id.take() {
            let ptr = id.0.as_mut_ptr() as u64;
            if self.added && self.carried(n, ped) {
                call(n, Native::RemoveWeapon, &[a, b, ptr, 0], 1);
            } else if let Some(rounds) = self.clip {
                call(n, Native::SetClipAmmo, &[a, b, ptr, rounds.into()], 1);
            }
        }
        tracing::info!(
            weapon = self.hash,
            temporary = self.added,
            carried = self.carried(n, ped),
            original = ?self.ammo.as_ref().map(|a| a.original),
            ammo = ?self.count(n, ped),
            "Rush hour: restored"
        );
    }
}
