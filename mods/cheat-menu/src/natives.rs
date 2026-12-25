//! Title script native hashes, `World` abstraction, and typed native wrappers over `pengvin_mod::hooks::Natives`.

use pengvin_mod::hooks::Natives;

use crate::state::WEATHERS;
use crate::vehicles::Vehicle;

pub type Ped = [u64; 2];

// Verified 64-bit native hashes for title 1.0.2.1.
pub const H_PLAYER_PED_ID: u64 = 0x6471_F11F_F69D_8A77;
pub const H_GET_ENTITY_COORDS: u64 = 0x6C66_0BB2_5792_A0F9;
pub const H_FREEZE_ENTITY_POSITION: u64 = 0x294E_68AB_8261_0485;
pub const H_REQUEST_COLLISION_AT_COORD: u64 = 0x9D5F_CC36_F5C8_DF0E;
pub const H_HAS_COLLISION_LOADED_AROUND_ENTITY: u64 = 0xAD46_30A3_414E_9FF6;
pub const H_SET_MAX_WANTED_LEVEL: u64 = 0x11DC_91E6_D75B_42D3;
pub const H_SET_ENTITY_INVINCIBLE: u64 = 0x3BD9_0347_5A3C_78C9;
pub const H_START_PLAYER_TELEPORT: u64 = 0xA122_59A4_2077_DD3A;
pub const H_IS_PLAYER_TELEPORT_ACTIVE: u64 = 0x787C_014A_F7A1_1514;
pub const H_STOP_PLAYER_TELEPORT: u64 = 0xB99F_E417_F7A7_479E;
pub const H_GET_CLOCK_HOURS: u64 = 0x3D4E_6E66_37D3_0DF7;
pub const H_GET_CLOCK_MINUTES: u64 = 0x47DC_2440_B1E9_DDCE;
pub const H_SET_CLOCK_TIME: u64 = 0x04D2_1127_C5AD_3A60;
pub const H_SET_ENTITY_COORDS_NO_OFFSET: u64 = 0x53E2_5C7A_DC65_CCAE;
pub const H_GET_GROUND_Z: u64 = 0x9CE6_1954_D5D6_3565;
pub const H_GET_VEHICLE_PED_IS_USING: u64 = 0xE5D1_5782_9F6B_52FE;
pub const H_SET_WEATHER_TYPE: u64 = 0x01F6_A4A5_A6E8_B0E5;

pub const H_IS_WAYPOINT_ACTIVE: u64 = 0x3954_A11B_DFD4_E440;
pub const H_GET_WAYPOINT_COORDS: u64 = 0x3C08_78C4_D64C_F2F8;
pub const H_GET_WEATHER: u64 = 0x09D5_557C_AEFD_E2C9;
pub const H_GET_ENTITY_HEADING: u64 = 0x91D0_AAF8_3DCF_226A;
pub const H_GET_WATER_HEIGHT: u64 = 0x5D9D_3FC0_230C_96F5;
pub const H_REQUEST_SCRIPT_SAVE: u64 = 0xC558_FB94_2845_F764;
pub const H_GET_PLAYER_WANTED_LEVEL: u64 = 0xF674_0262_543A_CD06;
pub const H_CLEAR_PLAYER_WANTED_LEVEL: u64 = 0x6D73_8559_B1B4_6693;
pub const H_AUTOSAVE_ENABLED: u64 = 0x3CFB_9100_DA26_9303;
pub const H_GET_ENTITY_HEALTH: u64 = 0x158C_3F08_7DC9_7878;
pub const H_GET_ENTITY_MAX_HEALTH: u64 = 0x92E8_F3C3_EA28_A89F;
pub const H_SET_ENTITY_HEALTH: u64 = 0x7420_54EA_53D8_9812;
pub const H_SET_VEHICLE_FIXED: u64 = 0x562E_51A9_867E_ED7D;
pub const H_GET_VEHICLE_ENGINE_HEALTH: u64 = 0xBC4D_DF7E_6F24_0053;
pub const H_GET_VEHICLE_BODY_HEALTH: u64 = 0x81CC_3E91_BDEE_C47A;
pub const H_GET_VEHICLE_PETROL_TANK_HEALTH: u64 = 0x92AF_6741_E1A5_64CA;
pub const H_SET_VEHICLE_ENGINE_HEALTH: u64 = 0x74B9_AB10_7423_A466;
pub const H_SET_VEHICLE_BODY_HEALTH: u64 = 0x0D73_985F_AA33_551B;
pub const H_SET_VEHICLE_PETROL_TANK_HEALTH: u64 = 0x1C41_36B3_954D_6E71;
pub const H_GET_LEFT_HEADLIGHT_DAMAGED: u64 = 0x91C3_DD27_4DB2_3C2B;
pub const H_GET_RIGHT_HEADLIGHT_DAMAGED: u64 = 0xBC95_6B2B_F731_79A5;
pub const H_SET_ENTITY_VELOCITY: u64 = 0x9169_2E90_E366_4484;
pub const H_SET_ENTITY_HAS_GRAVITY: u64 = 0x5EF7_C058_F312_48D7;
pub const H_SET_ENTITY_ROTATION: u64 = 0x0121_BBE1_6337_CEB2;
pub const H_SET_ENTITY_ANGULAR_VELOCITY: u64 = 0x6C02_4422_F1CA_C1EA;
pub const H_SET_ENTITY_COMPLETELY_DISABLE_COLLISION: u64 = 0xB7EC_78A5_1FA7_F137;
pub const H_IS_PED_JUMPING: u64 = 0xFF5F_4068_3125_43A6;
pub const H_SET_PED_CAN_RAGDOLL: u64 = 0xA95A_B1D5_4ED7_C88F;
pub const H_RESTORE_PED_STAMINA: u64 = 0x7640_5DE0_98A9_7F2F;
pub const H_MODIFY_VEHICLE_TOP_SPEED: u64 = 0x8B35_3295_CA52_6C73;
pub const H_SET_VEHICLE_CHEAT_POWER_INCREASE: u64 = 0xAD41_E5E7_3182_066B;
pub const H_SET_VEHICLE_GRAVITY: u64 = 0x588A_DBCC_60B3_3179;
pub const H_SET_VEHICLE_FORWARD_SPEED: u64 = 0x60ED_0918_0606_D50B;
pub const H_GET_ENTITY_SPEED: u64 = 0x5ACC_207E_0494_5AEF;

pub const H_SET_TIME_SCALE: u64 = 0xAF7A_B7A9_697D_509F;
pub const H_SET_WIND_SPEED: u64 = 0x23FB_5660_2FF3_D27D;
pub const H_SET_ENTITY_VISIBLE: u64 = 0x37B2_7ED0_E86B_4B03;
pub const H_IS_ENTITY_VISIBLE: u64 = 0x805B_FB35_0036_9134;
pub const H_SET_PED_DENSITY_THIS_FRAME: u64 = 0x20E1_0293_D13A_DD21;
pub const H_SET_SCENARIO_PED_DENSITY_THIS_FRAME: u64 = 0x5E3F_C767_85AA_9EBC;
pub const H_SET_VEHICLE_DENSITY_THIS_FRAME: u64 = 0x03D8_4ECC_9F9C_8B14;
pub const H_SET_RANDOM_VEHICLE_DENSITY_THIS_FRAME: u64 = 0x6F1E_15F3_E06E_2BBB;
pub const H_SET_PARKED_VEHICLE_DENSITY_THIS_FRAME: u64 = 0xC729_E2B5_0120_5689;
pub const H_CLEAR_AREA: u64 = 0x1588_2A4E_C477_D569;

/// Heights probed with `GET_WATER_HEIGHT_NO_WAVES` for ocean (`z ~ 0`) and elevated lakes.
const WATER_PROBES: [f32; 4] = [2.0, 25.0, 100.0, 500.0];

pub(crate) const fn joaat(name: &[u8]) -> u32 {
    let mut h = 0u32;
    let mut i = 0;
    while i < name.len() {
        h = h.wrapping_add(name[i].to_ascii_lowercase() as u32);
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
        i += 1;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

pub(crate) fn hash(name: &str) -> u32 {
    joaat(name.as_bytes())
}

pub(crate) fn vector(at: [f32; 3]) -> [u64; 2] {
    [
        u64::from(at[0].to_bits()) | (u64::from(at[1].to_bits()) << 32),
        u64::from(at[2].to_bits()),
    ]
}

pub(crate) trait World {
    fn player(&self) -> Ped;
    fn coords(&self, ped: Ped) -> [f32; 3];
    fn freeze(&self, ped: Ped, on: bool);
    fn request_collision(&self, at: [f32; 3]);
    fn max_wanted_level(&self, level: i32);
    fn wanted_level(&self) -> i32 {
        0
    }
    fn clear_wanted_level(&self) {}
    fn invincible(&self, ped: Ped, on: bool);
    fn start_teleport(&self, _at: [f32; 3], _radians: f32) {}
    fn teleport_active(&self) -> bool {
        false
    }
    fn stop_teleport(&self) {}
    fn clock(&self) -> (i64, i64) {
        (0, 0)
    }
    fn set_clock(&self, _h: u32, _m: u32) {}
    fn set_weather(&self, _name_hash: u32) {}
    fn collision_loaded(&self) -> bool {
        true
    }
    fn time_scale(&self, _scale: f32) {}
    fn wind_speed(&self, _speed: f32) {}
    fn player_visible(&self, _ped: Ped, _on: bool) {}
    fn player_shown(&self, _ped: Ped) -> bool {
        true
    }
    fn no_population(&self) {}
    fn clear_area(&self, _at: [f32; 3], _radius: f32) {}
}

#[derive(Clone, Copy)]
pub(crate) struct NativeWorld {
    natives: Natives,
}

impl NativeWorld {
    pub(crate) fn new(natives: Natives) -> Self {
        Self { natives }
    }

    pub(crate) fn exists(&self, hash: u64) -> bool {
        self.natives.exists(hash)
    }

    pub(crate) fn call<const N: usize>(&self, hash: u64, args: &[u64]) -> Option<[u64; N]> {
        if !self.natives.exists(hash) {
            return None;
        }
        // SAFETY: called exclusively on the title's script tick thread with matching arg cells.
        unsafe { self.natives.call::<N>(hash, args) }
    }

    pub(crate) fn call_void(&self, hash: u64, args: &[u64]) -> bool {
        if !self.natives.exists(hash) {
            return false;
        }
        // SAFETY: called exclusively on the title's script tick thread with matching arg cells.
        unsafe { self.natives.call_void(hash, args) }
    }

    pub(crate) fn place(&self, entity: Ped, at: [f32; 3]) {
        let v = vector(at);
        self.call_void(
            H_SET_ENTITY_COORDS_NO_OFFSET,
            &[entity[0], entity[1], v[0], v[1], 0, 0, 0, 0],
        );
    }

    pub(crate) fn vehicle_ped_is_using(&self, ped: Ped) -> Ped {
        if ped == [0, 0] {
            return [0, 0];
        }
        self.call::<2>(H_GET_VEHICLE_PED_IS_USING, &[ped[0], ped[1], 0])
            .unwrap_or([0, 0])
    }

    pub(crate) fn current_weather(&self) -> Option<usize> {
        let current = self.call::<1>(H_GET_WEATHER, &[])?[0] as u32;
        WEATHERS.iter().position(|&(_, name)| hash(name) == current)
    }

    pub(crate) fn ground_z(&self, x: f32, y: f32) -> Option<f32> {
        let mut z = 0.0_f32;
        #[repr(align(16))]
        struct Normal([f32; 4]);
        let mut normal = Normal([0.0; 4]);
        let v = vector([x, y, 1000.0]);
        let r = self.call::<1>(
            H_GET_GROUND_Z,
            &[
                v[0],
                v[1],
                std::ptr::from_mut(&mut z) as u64,
                normal.0.as_mut_ptr() as u64,
            ],
        )?;
        (r[0] & 0xFF != 0 && z.is_finite()).then_some(z)
    }

    pub(crate) fn water_z(&self, x: f32, y: f32) -> Option<f32> {
        if !self.exists(H_GET_WATER_HEIGHT) {
            return None;
        }
        let mut best: Option<f32> = None;
        let xy = u64::from(x.to_bits()) | (u64::from(y.to_bits()) << 32);
        for probe_z in WATER_PROBES {
            let mut water = f32::NAN;
            if let Some(r) = self.call::<1>(
                H_GET_WATER_HEIGHT,
                &[
                    xy,
                    u64::from(probe_z.to_bits()),
                    std::ptr::from_mut(&mut water) as u64,
                ],
            ) && r[0] & 0xFF != 0
                && water.is_finite()
                && water > -500.0
            {
                best = Some(best.map_or(water, |b| b.max(water)));
            }
        }
        best
    }

    pub(crate) fn spawn_position(&self, vehicle: &Vehicle) -> Result<([f32; 3], f32), String> {
        let ped = self.player();
        if ped == [0, 0] {
            return Err("Vehicle spawn point unavailable".into());
        }
        let [x, y, z] = self.coords(ped);
        let heading = self
            .call::<1>(H_GET_ENTITY_HEADING, &ped)
            .map(|r| f32::from_bits(r[0] as u32))
            .unwrap_or(f32::NAN);
        if ![x, y, z, heading].iter().all(|v| v.is_finite()) {
            return Err("Vehicle spawn point unavailable".into());
        }
        let distance = if vehicle.is_aircraft() {
            15.0
        } else if vehicle.is_boat() {
            8.0
        } else {
            6.0
        };
        let (sin, cos) = heading.sin_cos();
        let mut at = [x - sin * distance, y + cos * distance, z];
        if vehicle.is_boat() {
            let mut water = f32::NAN;
            let xy = u64::from(at[0].to_bits()) | (u64::from(at[1].to_bits()) << 32);
            let ok = self
                .call::<1>(
                    H_GET_WATER_HEIGHT,
                    &[
                        xy,
                        u64::from((z + 2.0).to_bits()),
                        std::ptr::from_mut(&mut water) as u64,
                    ],
                )
                .is_some_and(|r| r[0] & 0xFF != 0);
            if !ok || !water.is_finite() {
                return Err("Face nearby water to spawn a boat".into());
            }
            at[2] = water + 0.3;
        }
        Ok((at, heading))
    }
}

impl World for NativeWorld {
    fn player(&self) -> Ped {
        self.call::<2>(H_PLAYER_PED_ID, &[]).unwrap_or([0, 0])
    }

    fn coords(&self, ped: Ped) -> [f32; 3] {
        let Some(r) = self.call::<2>(H_GET_ENTITY_COORDS, &[ped[0], ped[1], 1]) else {
            return [0.0; 3];
        };
        [
            f32::from_bits(r[0] as u32),
            f32::from_bits((r[0] >> 32) as u32),
            f32::from_bits(r[1] as u32),
        ]
    }

    fn freeze(&self, ped: Ped, on: bool) {
        self.call_void(H_FREEZE_ENTITY_POSITION, &[ped[0], ped[1], u64::from(on)]);
    }

    fn request_collision(&self, at: [f32; 3]) {
        let v = vector(at);
        self.call_void(H_REQUEST_COLLISION_AT_COORD, &v);
    }

    fn max_wanted_level(&self, level: i32) {
        self.call_void(H_SET_MAX_WANTED_LEVEL, &[u64::from(level as u32)]);
    }

    fn wanted_level(&self) -> i32 {
        let ped = self.player();
        self.call::<1>(H_GET_PLAYER_WANTED_LEVEL, &ped)
            .map_or(0, |r| r[0] as i32)
    }

    fn clear_wanted_level(&self) {
        let ped = self.player();
        self.call_void(H_CLEAR_PLAYER_WANTED_LEVEL, &ped);
    }

    fn invincible(&self, ped: Ped, on: bool) {
        self.call_void(H_SET_ENTITY_INVINCIBLE, &[ped[0], ped[1], u64::from(on)]);
    }

    fn start_teleport(&self, at: [f32; 3], radians: f32) {
        let v = vector(at);
        self.call_void(
            H_START_PLAYER_TELEPORT,
            &[0, v[0], v[1], u64::from(radians.to_bits()), 0, 0, 0, 0, 0],
        );
    }

    fn teleport_active(&self) -> bool {
        self.call::<1>(H_IS_PLAYER_TELEPORT_ACTIVE, &[])
            .is_some_and(|r| r[0] & 0xFF != 0)
    }

    fn stop_teleport(&self) {
        self.call_void(H_STOP_PLAYER_TELEPORT, &[]);
    }

    fn clock(&self) -> (i64, i64) {
        let h = self
            .call::<1>(H_GET_CLOCK_HOURS, &[])
            .map_or(0, |r| r[0] as i64);
        let m = self
            .call::<1>(H_GET_CLOCK_MINUTES, &[])
            .map_or(0, |r| r[0] as i64);
        (h, m)
    }

    fn set_clock(&self, h: u32, m: u32) {
        self.call_void(H_SET_CLOCK_TIME, &[u64::from(h), u64::from(m), 0, 0]);
    }

    fn set_weather(&self, name_hash: u32) {
        self.call_void(
            H_SET_WEATHER_TYPE,
            &[u64::from(name_hash), 1, 1, 0, 0, 0, 0],
        );
    }

    fn collision_loaded(&self) -> bool {
        let ped = self.player();
        self.call::<1>(H_HAS_COLLISION_LOADED_AROUND_ENTITY, &ped)
            .is_some_and(|r| r[0] & 0xFF != 0)
    }

    fn time_scale(&self, scale: f32) {
        self.call_void(H_SET_TIME_SCALE, &[u64::from(scale.to_bits())]);
    }

    fn wind_speed(&self, speed: f32) {
        self.call_void(H_SET_WIND_SPEED, &[u64::from(speed.to_bits())]);
    }

    fn player_visible(&self, ped: Ped, on: bool) {
        self.call_void(H_SET_ENTITY_VISIBLE, &[ped[0], ped[1], u64::from(on)]);
    }

    fn player_shown(&self, ped: Ped) -> bool {
        self.call::<1>(H_IS_ENTITY_VISIBLE, &ped)
            .is_none_or(|r| r[0] & 0xFF != 0)
    }

    fn no_population(&self) {
        let zero = u64::from(0.0_f32.to_bits());
        for native in [
            H_SET_PED_DENSITY_THIS_FRAME,
            H_SET_SCENARIO_PED_DENSITY_THIS_FRAME,
            H_SET_VEHICLE_DENSITY_THIS_FRAME,
            H_SET_RANDOM_VEHICLE_DENSITY_THIS_FRAME,
            H_SET_PARKED_VEHICLE_DENSITY_THIS_FRAME,
        ] {
            self.call_void(native, &[zero]);
        }
    }

    fn clear_area(&self, at: [f32; 3], radius: f32) {
        let v = vector(at);
        self.call_void(
            H_CLEAR_AREA,
            &[v[0], v[1], u64::from(radius.to_bits()), 0x0B5C_0583],
        );
    }
}
