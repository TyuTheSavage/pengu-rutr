//! Criminal profile, the leads' relationship, and ammo refill, for title 1.0.2.1.

use pengvin_mod::Host;

use crate::natives::{NativeWorld, Ped, World};

const H_GET_TEMPERAMENT_SCORE: u64 = 0xDBC5_FD94_E329_B1B7;
const H_SET_TEMPERAMENT_SCORE: u64 = 0x4FA3_A918_D3A6_2600;
const H_GET_TEMPERAMENT_PROFILE: u64 = 0x6FD0_83FF_CF8D_1155;
const H_GET_TEMPERAMENT_CONDITION: u64 = 0x8E7E_5529_D775_CC9F;
const H_SET_TEMPERAMENT_CONDITION: u64 = 0xB99B_A0E3_611E_FFBB;

const H_GET_RELATIONSHIP: u64 = 0x90E7_41FD_01D3_9097;
const H_SET_RELATIONSHIP: u64 = 0xE511_D254_B392_363D;
const H_SET_RELATIONSHIP_GRADE: u64 = 0x3F29_BC09_7139_E9E0;

const H_GET_PED_AMMO_TYPE_FROM_WEAPON: u64 = 0xCD94_608B_8015_2C74;
const H_GET_MAX_AMMO: u64 = 0x85DF_36CC_23E9_EDD3;
const H_SET_PED_AMMO_BY_TYPE: u64 = 0xEE18_9281_A02E_1E0F;
const H_REFILL_AMMO_IN_CURRENT_PED_WEAPON: u64 = 0x543F_AA0B_F5D5_4848;

const LEAD_KEYS: [u32; 2] = [0x257E_5BAC, 0x2FE5_AF54];
/// The title's profile value for Professional, Hardened, Violent and Psycho.
const PROFILE_VALUES: [i32; 4] = [7, 5, 4, 2];
/// The score each profile is set to (oakboat/gta6master, MIT).
const PROFILE_SCORES: [f32; 4] = [0.0, -26.0, -56.0, -85.0];
const IRREDEEMABLE: usize = 4;
const IRREDEEMABLE_CONDITION: i32 = 3;

/// Image offset of the pointer to the relationship object, and its story range fields.
const RVA_RELATIONSHIP: usize = 0x0A94_B7A8;
const REL_HIGH: usize = 0x188;
const REL_LOW: usize = 0x18C;
const REL_BLOCKED: usize = 0x191;

/// Every firearm of the title's item catalog (pistols through special guns): throwables are left
/// alone, since the title takes an emptied one away.
const FIREARMS: [u32; 56] = [
    0x6370_1876,
    0x29EB_8AE0,
    0x362C_337E,
    0xB46F_4EFE,
    0x5875_B5DC,
    0x58A6_DAA2,
    0x9FCA_D864,
    0xA0F6_D6A7,
    0x6390_0E61,
    0xB094_2FB7,
    0x796A_1F2A,
    0xA96D_4140,
    0x40C2_BFB8,
    0x78F7_8BAD,
    0x5EA6_E528,
    0x3B20_9582,
    0x42A2_194A,
    0x9B87_7501,
    0xEDDA_1BF8,
    0x241C_85A2,
    0x817F_229B,
    0xD20C_3144,
    0x298D_4E30,
    0x1CDD_313E,
    0x01B4_2DD9,
    0x5DD5_E66D,
    0xB371_B958,
    0xE685_E32F,
    0xACBF_3E81,
    0xCF33_9C0D,
    0x7708_0F3E,
    0x5694_B416,
    0x73C0_E6BD,
    0xF238_661C,
    0x2E40_179C,
    0xA4C5_1AAE,
    0x218C_BD7D,
    0x8A47_693C,
    0x6231_5124,
    0x6EE1_85AC,
    0xDD26_FA33,
    0x3A7F_4DE1,
    0xF6A4_9C8C,
    0xF6F0_83A9,
    0x2F82_4957,
    0x13A8_DC79,
    0x3DB0_3763,
    0xC4E9_D4ED,
    0xD188_2243,
    0xF2FB_85F4,
    0x7115_D13A,
    0x1FEF_3CBD,
    0x9A60_5B86,
    0x9C77_67FE,
    0xCECD_88AB,
    0xF591_E1D5,
];

fn f32_of(cell: u64) -> f32 {
    f32::from_bits(cell as u32)
}

fn int_of(n: &NativeWorld, hash: u64, args: &[u64]) -> Option<i32> {
    n.call::<1>(hash, args).map(|r| r[0] as i32)
}

pub(crate) fn profile_supported(n: &NativeWorld) -> bool {
    [
        H_GET_TEMPERAMENT_SCORE,
        H_SET_TEMPERAMENT_SCORE,
        H_GET_TEMPERAMENT_PROFILE,
        H_GET_TEMPERAMENT_CONDITION,
        H_SET_TEMPERAMENT_CONDITION,
    ]
    .into_iter()
    .all(|hash| n.exists(hash))
}

pub(crate) fn profile(n: &NativeWorld, who: usize) -> Option<usize> {
    if !profile_supported(n) {
        return None;
    }
    let key = u64::from(LEAD_KEYS[who]);
    if int_of(n, H_GET_TEMPERAMENT_CONDITION, &[key])? == IRREDEEMABLE_CONDITION {
        return Some(IRREDEEMABLE);
    }
    let value = int_of(n, H_GET_TEMPERAMENT_PROFILE, &[key])?;
    if let Some(index) = PROFILE_VALUES.iter().position(|&v| v == value) {
        return Some(index);
    }
    let score = f32_of(n.call::<1>(H_GET_TEMPERAMENT_SCORE, &[key])?[0]);
    score.is_finite().then_some(match score {
        s if s > -11.0 => 0,
        s if s > -41.0 => 1,
        s if s > -71.0 => 2,
        _ => 3,
    })
}

pub(crate) fn set_profile(n: &NativeWorld, who: usize, index: usize) -> Result<(), String> {
    if !profile_supported(n) {
        return Err("Criminal profile unavailable".into());
    }
    let key = u64::from(LEAD_KEYS[who]);
    if index == IRREDEEMABLE {
        n.call_void(
            H_SET_TEMPERAMENT_CONDITION,
            &[key, IRREDEEMABLE_CONDITION as u64],
        );
    } else {
        if int_of(n, H_GET_TEMPERAMENT_CONDITION, &[key]) != Some(0) {
            n.call_void(H_SET_TEMPERAMENT_CONDITION, &[key, 0]);
        }
        n.call_void(
            H_SET_TEMPERAMENT_SCORE,
            &[key, u64::from(PROFILE_SCORES[index].to_bits())],
        );
    }
    match profile(n, who) {
        Some(now) if now == index => Ok(()),
        _ => Err("The title kept the old profile".into()),
    }
}

/// The lead's exact score and condition, as a profile lock keeps them.
pub(crate) fn temperament(n: &NativeWorld, who: usize) -> Option<(f32, i32)> {
    if !profile_supported(n) {
        return None;
    }
    let key = u64::from(LEAD_KEYS[who]);
    let score = f32_of(n.call::<1>(H_GET_TEMPERAMENT_SCORE, &[key])?[0]);
    let condition = int_of(n, H_GET_TEMPERAMENT_CONDITION, &[key])?;
    score.is_finite().then_some((score, condition))
}

/// Puts back a locked score and condition the title moved; true when it had to.
pub(crate) fn restore_temperament(n: &NativeWorld, who: usize, score: f32, condition: i32) -> bool {
    let Some((now_score, now_condition)) = temperament(n, who) else {
        return false;
    };
    let key = u64::from(LEAD_KEYS[who]);
    let mut moved = false;
    if now_condition != condition {
        n.call_void(H_SET_TEMPERAMENT_CONDITION, &[key, condition as u64]);
        moved = true;
    }
    if (now_score - score).abs() >= 0.5 {
        n.call_void(H_SET_TEMPERAMENT_SCORE, &[key, u64::from(score.to_bits())]);
        moved = true;
    }
    moved
}

pub(crate) fn relationship(n: &NativeWorld) -> Option<i32> {
    let value = f32_of(n.call::<1>(H_GET_RELATIONSHIP, &[])?[0]);
    value.is_finite().then(|| value.round() as i32)
}

/// The relationship object while its story range fields read sane.
fn relationship_object(host: Host) -> Option<usize> {
    let base = host.title_base();
    let mem = host.memory();
    if base == 0 {
        return None;
    }
    // SAFETY: plain integers read through the host's guarded read.
    let object = unsafe { mem.read_val::<u64>(base + RVA_RELATIONSHIP) }? as usize;
    if object < 0x10000 {
        return None;
    }
    let (high, low, blocked) = unsafe {
        (
            mem.read_val::<i32>(object + REL_HIGH)?,
            mem.read_val::<i32>(object + REL_LOW)?,
            mem.read_val::<u8>(object + REL_BLOCKED)?,
        )
    };
    (0 <= low && low <= high && high <= 100 && blocked <= 1).then_some(object)
}

/// Runs `call` with the story's lock cleared and its range widened to take `points`, then puts
/// the range and the lock back at once: the new value stays.
fn unlocked(host: Host, object: usize, points: Option<i32>, call: impl FnOnce() -> bool) -> bool {
    let mem = host.memory();
    // SAFETY: fields of the validated relationship object, through guarded reads and writes.
    unsafe {
        let (Some(high), Some(low), Some(blocked)) = (
            mem.read_val::<i32>(object + REL_HIGH),
            mem.read_val::<i32>(object + REL_LOW),
            mem.read_val::<u8>(object + REL_BLOCKED),
        ) else {
            return false;
        };
        let opened = points.is_none_or(|p| {
            mem.write(object + REL_HIGH, &high.max(p).to_le_bytes())
                && mem.write(object + REL_LOW, &low.min(p).to_le_bytes())
        }) && mem.write(object + REL_BLOCKED, &[0]);
        let called = opened && call();
        let restored = mem.write(object + REL_HIGH, &high.to_le_bytes())
            && mem.write(object + REL_LOW, &low.to_le_bytes())
            && mem.write(object + REL_BLOCKED, &[blocked]);
        called && restored
    }
}

/// Sets the relationship even outside the story's range; its grade follows with
/// [`set_relationship_grade`] a moment later.
pub(crate) fn set_relationship(host: Host, n: &NativeWorld, points: i32) -> Result<usize, String> {
    if !n.exists(H_SET_RELATIONSHIP) || !n.exists(H_SET_RELATIONSHIP_GRADE) {
        return Err("Relationship unavailable".into());
    }
    let points = points.clamp(0, 100);
    let object = relationship_object(host).ok_or("Relationship unavailable right now")?;
    if !unlocked(host, object, Some(points), || {
        n.call_void(H_SET_RELATIONSHIP, &[points as u64, 0])
    }) {
        return Err("Relationship unavailable right now".into());
    }
    Ok(object)
}

pub(crate) fn set_relationship_grade(
    host: Host,
    n: &NativeWorld,
    object: usize,
    points: i32,
) -> bool {
    let grade: u64 = match points {
        p if p < 21 => 0,
        p if p < 61 => 1,
        p if p < 86 => 2,
        _ => 3,
    };
    relationship_object(host) == Some(object)
        && unlocked(host, object, None, || {
            n.call_void(H_SET_RELATIONSHIP_GRADE, &[grade])
        })
}

pub(crate) fn refill_ammo(n: &NativeWorld) -> Result<(), String> {
    let ped: Ped = n.player();
    if ped == [0, 0] || !n.exists(H_SET_PED_AMMO_BY_TYPE) {
        return Err("Ammo refill unavailable".into());
    }
    let mut filled = Vec::with_capacity(FIREARMS.len());
    for weapon in FIREARMS {
        let weapon = u64::from(weapon);
        let Some(ammo) = n
            .call::<1>(H_GET_PED_AMMO_TYPE_FROM_WEAPON, &[ped[0], ped[1], weapon])
            .map(|r| r[0] as u32)
            .filter(|&ammo| ammo != 0 && !filled.contains(&ammo))
        else {
            continue;
        };
        let mut max = 0i32;
        n.call::<1>(
            H_GET_MAX_AMMO,
            &[ped[0], ped[1], std::ptr::from_mut(&mut max) as u64, weapon],
        );
        let max = if max > 0 { max } else { 9999 };
        if n.call_void(
            H_SET_PED_AMMO_BY_TYPE,
            &[ped[0], ped[1], u64::from(ammo), max as u64, 0],
        ) {
            filled.push(ammo);
        }
    }
    let reloaded = n.call_void(H_REFILL_AMMO_IN_CURRENT_PED_WEAPON, &ped);
    if filled.is_empty() && !reloaded {
        return Err("Ammo refill failed".into());
    }
    Ok(())
}
