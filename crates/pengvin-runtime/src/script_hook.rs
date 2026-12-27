//! The title 1.0.2.1 only (PE timestamp 1794606036); every address is an offset in that image.
//! The hook replaces `script_call`'s first 14 bytes with `jmp [rip+0]; dq stub`; the stub ticks only on a new frame, and an outermost call, so no frame of ours is on the stack while title code runs.
//! A native that faults ends the run: only natives whose handlers were read are called.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use anyhow::{Result, bail};

use crate::geometry_probe::{self, CANDIDATES, Probe};

const TIMESTAMP: u32 = 1_794_606_036;
const SCRIPT_CALL: usize = 0x3de_1f10;
const SCRIPT_CALL_HEAD: [u8; 14] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x30,
];
const SCRIPT_INTERPRET: usize = 0x3de_2550;
const SCRIPT_INTERPRET_HEAD: [u8; 19] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xEC, 0xD8,
    0x04, 0x00, 0x00,
];
const SCRIPT_RUN: usize = 0x5_1860;
const SCRIPT_RUN_HEAD: [u8; 6] = [0x56, 0x53, 0x48, 0x83, 0xEC, 0x38];
const SCRIPT_RUN_CALL: usize = 0x5_1888;
const SCRIPT_RUN_CALL_BYTES: [u8; 7] = [0x41, 0xFF, 0x92, 0x88, 0x00, 0x00, 0x00];
const ENGINE_CALL: usize = 0x4e7_0344;
const ENGINE_CALL_BYTES: [u8; 5] = [0xE8, 0x17, 0x15, 0x1E, 0xFB];
const INTERPRET_CALL: usize = 0x3de_204f;
const INTERPRET_CALL_BYTES: [u8; 5] = [0xE8, 0xEC, 0x04, 0x00, 0x00];
const CALL_TO_RUN_CALLER: usize = 0x50;
const INTERPRET_TO_RUN_CALLER: usize = CALL_TO_RUN_CALLER + 0x70;
use pengvin_mod::title::{FRAME_NUMBER, PLAYER_PED};
const TLS_SCRIPT_THREAD: usize = 0x1478;
const TLS_SCRIPT_ID: usize = 0xf38;
const TLS_VM_READY: usize = 0xf48;
/// `thread+8` is its instance; the instance's id at +0x348 (`script_call` +0x3de1f1e, +0x3de1f37).
const THREAD_INSTANCE: usize = 0x8;
/// The thread's calls under way: `script_call` adds one before the interpreter (+0x3de1fe2) and
/// takes it off after (+0x3de20a0).
const THREAD_CALLS: usize = 0x60;
const INSTANCE_ID: usize = 0x348;
/// Writes the id of the script whose thread is current, or 0 if the title does not find it.
const THIS_SCRIPT: usize = 0x4f6_1e80;
const THIS_SCRIPT_HEAD: [u8; 15] = [
    0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x30, 0x48, 0x8D, 0x7C, 0x24, 0x2C, 0x48, 0x89, 0xCE,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Native {
    PlayerPedId,
    GetEntityCoords,
    SetEntityHeading,
    FreezeEntityPosition,
    RequestCollisionAtCoord,
    HasCollisionLoadedAroundEntity,
    SetMaxWantedLevel,
    SetEntityInvincible,
    GetGameTimer,
    StartPlayerTeleport,
    UpdatePlayerTeleport,
    IsPlayerTeleportActive,
    StopPlayerTeleport,
    GetClockHours,
    GetClockMinutes,
    SetClockTime,
    SetEntityCoordsNoOffset,
    SetEntityCollision,
    GetGroundZ,
    SetCamRelative,
    GetVehiclePedIsUsing,
    SetPedIntoVehicle,
    CreateVehicle,
    SetWeatherType,
    GetWeather,
    GetHeading,
    GetWaterHeight,
    IsWaypointActive,
    GetWaypointCoords,
    GetEntityModel,
    RequestScriptSave,
    GetWantedLevel,
    ClearWantedLevel,
    AutosaveEnabled,
    GetEntityHealth,
    GetEntityMaxHealth,
    SetEntityHealth,
    SetVehicleFixed,
    GetVehicleEngineHealth,
    GetVehicleBodyHealth,
    GetVehiclePetrolTankHealth,
    SetVehicleEngineHealth,
    SetVehicleBodyHealth,
    SetVehiclePetrolTankHealth,
    GetLeftHeadlightDamaged,
    GetRightHeadlightDamaged,
    SetEntityVelocity,
    SetEntityHasGravity,
    SetEntityRotation,
    SetEntityAngularVelocity,
    SetEntityCompletelyDisableCollision,
    IsPedJumping,
    IsVaulting,
    Impact,
    DriverOfVehicle,
    SetEntityCoordsNoOffsetDeferred,
    PreserveClip,
    ClearPedTasks,
    ReleaseEntity,
    SetTimecycleModifier,
    SetTimecycleModifierStrength,
    GetTimecycleModifierIndex,
    ClearTimecycleModifier,
    SetPedCanRagdoll,
    RestorePedStamina,
    ModifyVehicleTopSpeed,
    SetVehicleCheatPowerIncrease,
    SetVehicleGravity,
    SetVehicleForwardSpeed,
    GetEntitySpeed,
    SetCamActive,
    DoesCamExist,
    SetCamCoord,
    SetCamRot,
    SetCamFov,
    IsCamRendering,
    IsScreenFadedIn,
    GetIsLoadingScreenActive,
    IsLoadSceneActive,
    IsGameplayCamRendering,
    IsCutscenePlaying,
    IsPlayerSwitchInProgress,
    GetFinalRenderedCamCoord,
    GetFinalRenderedCamRot,
    SetTimeScale,
    SetWindSpeed,
    SetEntityVisible,
    IsEntityVisible,
    SetPedDensityThisFrame,
    SetScenarioPedDensityThisFrame,
    SetVehicleDensityThisFrame,
    SetRandomVehicleDensityThisFrame,
    SetParkedVehicleDensityThisFrame,
    ClearArea,
    ClearAreaOfPeds,
    ClearAmbientRoadPopulation,
    MinMove,
    ResetMinMove,
    ResetMove,
    Junction,
    Green,
    ResetJunction,
    IsRunning,
    IsSprinting,
    SetMoveBlend,
    LockState,
    VehicleNeedsKeys,
    VehicleNeverUnlocks,
    EngineRunning,
    Rain,
    GetEntityVelocity,
    NearbyVehicles,
    DoesEntityExist,
    SetFollowView,
    InFollowView,
    ClearFollowView,
    ProbeRay,
    ProbeSweep,
    ProbeResult,
    GiveWeapon,
    SelectWeapon,
    CurrentWeapon,
    CarryingWeapon,
    WeaponAmmoType,
    WeaponGroup,
    SetAmmo,
    AmmoCount,
    IsReloading,
    IsCop,
    ReportSpotted,
    OnFire,
    NearbyPeds,
    IsDead,
    InCombat,
    WantedIncident,
    DispatchPolice,
    OwnsWeapon,
    CurrentWeaponId,
    ClipAmmo,
    SetClipAmmo,
    RemoveWeapon,
    ExplosionNearby,
    LastVehicle,
    HaltVehicle,
    ResumeVehicle,
    ModelDimensions,
    PopulationType,
    PassengerCapacity,
    SeatOccupant,
    IsPlayer,
    DispatchAlways,
    DispatchDelay,
    IsPlayerInteractiveFocusing,
    IsThisModelAHeli,
    IsThisModelAPlane,
    IsThisModelABike,
    GetSelectedPedWeapon,
    RightHandEntity,
    LeftHandEntity,
    HasNitrous,
}

/// The last four are the engine's own teleport; their ids were read in their handlers, which have the usual shape.
pub(crate) const NATIVES: [(Native, &str, u64, usize); 16] = [
    (
        Native::PlayerPedId,
        "PLAYER_PED_ID",
        0x6471_F11F_F69D_8A77,
        0x450_4480,
    ),
    (
        Native::GetEntityCoords,
        "GET_ENTITY_COORDS",
        0x6C66_0BB2_5792_A0F9,
        0x3c0_9d00,
    ),
    (
        Native::SetEntityHeading,
        "SET_ENTITY_HEADING",
        0xBA3B_9AE4_30D4_63F9,
        0x3c1_3b80,
    ),
    (
        Native::FreezeEntityPosition,
        "FREEZE_ENTITY_POSITION",
        0x294E_68AB_8261_0485,
        0x3c0_8a00,
    ),
    (
        Native::RequestCollisionAtCoord,
        "REQUEST_COLLISION_AT_COORD",
        0x9D5F_CC36_F5C8_DF0E,
        0x446_9e80,
    ),
    (
        Native::HasCollisionLoadedAroundEntity,
        "HAS_COLLISION_LOADED_AROUND_ENTITY",
        0xAD46_30A3_414E_9FF6,
        0x3c0_ce60,
    ),
    (
        Native::SetMaxWantedLevel,
        "SET_MAX_WANTED_LEVEL",
        0x11DC_91E6_D75B_42D3,
        0x3e9_0b70,
    ),
    (
        Native::SetEntityInvincible,
        "SET_ENTITY_INVINCIBLE",
        0x3BD9_0347_5A3C_78C9,
        0x3c1_4370,
    ),
    (
        Native::GetGameTimer,
        "GET_GAME_TIMER",
        0x582C_0998_B098_1713,
        0x3e8_5810,
    ),
    (
        Native::StartPlayerTeleport,
        "START_PLAYER_TELEPORT",
        0xA122_59A4_2077_DD3A,
        0x450_9330,
    ),
    (
        Native::UpdatePlayerTeleport,
        "UPDATE_PLAYER_TELEPORT",
        0x8D34_043E_3C62_31B9,
        0x450_ac70,
    ),
    (
        Native::IsPlayerTeleportActive,
        "IS_PLAYER_TELEPORT_ACTIVE",
        0x787C_014A_F7A1_1514,
        0x450_3460,
    ),
    (
        Native::StopPlayerTeleport,
        "STOP_PLAYER_TELEPORT",
        0xB99F_E417_F7A7_479E,
        0x450_93d0,
    ),
    (
        Native::GetClockHours,
        "GET_CLOCK_HOURS",
        0x3D4E_6E66_37D3_0DF7,
        0x3cd_0e10,
    ),
    (
        Native::GetClockMinutes,
        "GET_CLOCK_MINUTES",
        0x47DC_2440_B1E9_DDCE,
        0x3cd_0e60,
    ),
    (
        Native::SetClockTime,
        "SET_CLOCK_TIME",
        0x04D2_1127_C5AD_3A60,
        0x3cd_69a0,
    ),
];

const DOWNTOWN_NATIVES: [(Native, &str, u64, usize); 8] = [
    (
        Native::SetEntityCoordsNoOffset,
        "SET_ENTITY_COORDS_NO_OFFSET",
        0x53E2_5C7A_DC65_CCAE,
        0x3C1_36D0,
    ),
    (
        Native::SetEntityCollision,
        "SET_ENTITY_COLLISION",
        0xF6BA_C473_0990_7DF6,
        0x3C1_34D0,
    ),
    (
        Native::GetGroundZ,
        "GET_GROUND_Z_AND_NORMAL_FOR_3D_COORD",
        0x9CE6_1954_D5D6_3565,
        0x3E8_5910,
    ),
    (
        Native::SetCamRelative,
        "_0x9DE5429C2D9AB686 (camera heading, pitch, rate)",
        0x9DE5_429C_2D9A_B686,
        0x3CC_DBD0,
    ),
    (
        Native::GetVehiclePedIsUsing,
        "GET_VEHICLE_PED_IS_USING",
        0xE5D1_5782_9F6B_52FE,
        0x4BF_5050,
    ),
    (
        Native::SetPedIntoVehicle,
        "SET_PED_INTO_VEHICLE",
        0x61E3_F9C2_08A4_F29D,
        0x4BF_8EA0,
    ),
    (
        Native::CreateVehicle,
        "VI_CREATE_VEHICLE_ASYNC",
        0xE964_9529_58DE_F7B3,
        0x4A8_0260,
    ),
    (
        Native::SetWeatherType,
        "SET_WEATHER_TYPE",
        0x01F6_A4A5_A6E8_B0E5,
        0x3E9_20D0,
    ),
];
const MENU_NATIVES: [(Native, &str, u64, usize); 39] = [
    (Native::IsWaypointActive, "IS_WAYPOINT_ACTIVE", 0x3954_A11B_DFD4_E440, 0x44C_0DE0),
    (Native::GetWaypointCoords, "_GET_WAYPOINT_COORDS", 0x3C08_78C4_D64C_F2F8, 0x44B_E440),
    (Native::GetEntityModel, "GET_ENTITY_MODEL", 0x6DEF_2C9A_2589_560C, 0x3C0_A460),
    (Native::GetWeather, "GET_NEXT_WEATHER_TYPE_HASH_NAME", 0x09D5_557C_AEFD_E2C9, 0x3E8_6810),
    (Native::GetHeading, "GET_ENTITY_HEADING", 0x91D0_AAF8_3DCF_226A, 0x3C0_9ED0),
    (Native::GetWaterHeight, "GET_WATER_HEIGHT_NO_WAVES", 0x5D9D_3FC0_230C_96F5, 0x4A8_7930),
    (Native::RequestScriptSave, "REQUEST_SCRIPT_SAVE", 0xC558_FB94_2845_F764, 0x446_1180),
    (
        Native::GetWantedLevel,
        "GET_PLAYER_WANTED_LEVEL",
        0xF674_0262_543A_CD06,
        0x3E8_85A0,
    ),
    (
        Native::ClearWantedLevel,
        "CLEAR_PLAYER_WANTED_LEVEL",
        0x6D73_8559_B1B4_6693,
        0x3E8_3400,
    ),
    (
        Native::AutosaveEnabled,
        "SAVEGAME_IS_AUTOSAVE_ENABLED",
        0x3CFB_9100_DA26_9303,
        0x446_1D20,
    ),
    (
        Native::GetEntityHealth,
        "GET_ENTITY_HEALTH",
        0x158C3F087DC97878,
        0x3C09F50,
    ),
    (
        Native::GetEntityMaxHealth,
        "GET_ENTITY_MAX_HEALTH",
        0x92E8F3C3EA28A89F,
        0x3C0A3E0,
    ),
    (
        Native::SetEntityHealth,
        "SET_ENTITY_HEALTH",
        0x742054EA53D89812,
        0x3C13BE0,
    ),
    (
        Native::SetVehicleFixed,
        "SET_VEHICLE_FIXED",
        0x562E51A9867EED7D,
        0x4A93300,
    ),
    (
        Native::GetVehicleEngineHealth,
        "GET_VEHICLE_ENGINE_HEALTH",
        0xBC4DDF7E6F240053,
        0x4A865D0,
    ),
    (
        Native::GetVehicleBodyHealth,
        "GET_VEHICLE_BODY_HEALTH",
        0x81CC3E91BDEEC47A,
        0x4A86150,
    ),
    (
        Native::GetVehiclePetrolTankHealth,
        "GET_VEHICLE_PETROL_TANK_HEALTH",
        0x92AF6741E1A564CA,
        0x4A87020,
    ),
    (
        Native::SetVehicleEngineHealth,
        "SET_VEHICLE_ENGINE_HEALTH",
        0x74B9AB107423A466,
        0x4A93100,
    ),
    (
        Native::SetVehicleBodyHealth,
        "SET_VEHICLE_BODY_HEALTH",
        0x0D73985FAA33551B,
        0x4A91FD0,
    ),
    (
        Native::SetVehiclePetrolTankHealth,
        "SET_VEHICLE_PETROL_TANK_HEALTH",
        0x1C4136B3954D6E71,
        0x4A94170,
    ),
    (
        Native::GetLeftHeadlightDamaged,
        "GET_IS_LEFT_VEHICLE_HEADLIGHT_DAMAGED",
        0x91C3DD274DB23C2B,
        0x4A838A0,
    ),
    (
        Native::GetRightHeadlightDamaged,
        "GET_IS_RIGHT_VEHICLE_HEADLIGHT_DAMAGED",
        0xBC956B2BF73179A5,
        0x4A83900,
    ),
    // Noclip and Player/Vehicle submenus: ids and handlers verified in 1.0.2.1.
    (Native::SetEntityVelocity, "SET_ENTITY_VELOCITY", 0x9169_2E90_E366_4484, 0x3C1_4F10),
    (Native::SetEntityHasGravity, "SET_ENTITY_HAS_GRAVITY", 0x5EF7_C058_F312_48D7, 0x3C1_3B20),
    (Native::SetEntityRotation, "SET_ENTITY_ROTATION", 0x0121_BBE1_6337_CEB2, 0x3C1_4D00),
    (Native::SetEntityAngularVelocity, "SET_ENTITY_ANGULAR_VELOCITY", 0x6C02_4422_F1CA_C1EA, 0x3C1_2E90),
    (
        Native::SetEntityCompletelyDisableCollision,
        "SET_ENTITY_COMPLETELY_DISABLE_COLLISION",
        0xB7EC_78A5_1FA7_F137,
        0x3C1_3540,
    ),
    (Native::IsPedJumping, "IS_PED_JUMPING", 0xFF5F_4068_3125_43A6, 0x4BD_0EA0),
    (Native::SetPedCanRagdoll, "SET_PED_CAN_RAGDOLL", 0xA95A_B1D5_4ED7_C88F, 0x4BD_83B0),
    (Native::RestorePedStamina, "_RESTORE_PED_STAMINA", 0x7640_5DE0_98A9_7F2F, 0x4BD_54C0),
    (Native::ModifyVehicleTopSpeed, "MODIFY_VEHICLE_TOP_SPEED", 0x8B35_3295_CA52_6C73, 0x4A8_BE20),
    (
        Native::SetVehicleCheatPowerIncrease,
        "SET_VEHICLE_CHEAT_POWER_INCREASE",
        0xAD41_E5E7_3182_066B,
        0x4A9_2630,
    ),
    (Native::SetVehicleGravity, "SET_VEHICLE_GRAVITY", 0x588A_DBCC_60B3_3179, 0x4A9_34E0),
    (Native::SetVehicleForwardSpeed, "SET_VEHICLE_FORWARD_SPEED", 0x60ED_0918_0606_D50B, 0x4A9_33C0),
    (Native::GetEntitySpeed, "GET_ENTITY_SPEED", 0x5ACC_207E_0494_5AEF, 0x3C0_A900),
    // +0x3c16530 -> +0x3c23680 resolves the hash, installs its index immediately,
    // and clears the pending transition. The transition native only queues it.
    (Native::SetTimecycleModifier, "SET_TIMECYCLE_MODIFIER", 0xDF6B_189F_EBC2_F881, 0x3C1_6530),
    (Native::SetTimecycleModifierStrength, "SET_TIMECYCLE_MODIFIER_STRENGTH", 0x3AB3_C0C8_0248_B363, 0x3C1_6580),
    (Native::GetTimecycleModifierIndex, "GET_TIMECYCLE_MODIFIER_INDEX", 0x6C1D_4C2C_58FA_C6BD, 0x3C0_C9D0),
    (Native::ClearTimecycleModifier, "CLEAR_TIMECYCLE_MODIFIER", 0x29CB_6E04_F1C0_B50D, 0x3C0_66F0),
];
const FLIGHT_NATIVES: [(Native, &str, u64, usize); 5] = [
    (Native::SetCamActive, "SET_CAM_ACTIVE", 0x9EC7_FF37_78D6_A435, 0x3CD_64A0),
    (Native::DoesCamExist, "DOES_CAM_EXIST", 0x89B0_28FB_EAC5_2BA8, 0x3CD_0250),
    (Native::SetCamCoord, "SET_CAM_COORD", 0x611B_6219_0611_82BE, 0x3CD_6540),
    (Native::SetCamRot, "SET_CAM_ROT", 0xF528_78E6_9C20_597E, 0x3CD_67E0),
    (Native::SetCamFov, "SET_CAM_FOV", 0x7726_2BD6_D899_91A6, 0x3CD_6640),
];
const VIEW_PHASE_NATIVES: [(Native, &str, u64, usize); 1] = [
    (Native::IsCamRendering, "IS_CAM_RENDERING", 0x3AC9_2C60_BBEA_0759, 0x03CD_3BA0),
];
const LOADING_NATIVES: [(Native, &str, u64, usize); 3] = [
    (Native::IsScreenFadedIn, "IS_SCREEN_FADED_IN", 0x0430_B50D_C806_5BD9, 0x3CD_48C0),
    (Native::GetIsLoadingScreenActive, "GET_IS_LOADING_SCREEN_ACTIVE", 0x6F9A_64F3_8E2B_40A7, 0x3CC_E040),
    (Native::IsLoadSceneActive, "IS_LOAD_SCENE_ACTIVE", 0x3888_A0D5_30BA_20AF, 0x445_FA10),
];
const STARTUP_NATIVES: [(Native, &str, u64, usize); 3] = [
    (Native::IsGameplayCamRendering, "IS_GAMEPLAY_CAM_RENDERING", 0xB7CB_1BED_799F_158E, 0x3CD_4260),
    (Native::IsCutscenePlaying, "_IS_CUTSCENE_PLAYING", 0x5729_0336_25ED_A6F2, 0x4BF_56C0),
    (Native::IsPlayerSwitchInProgress, "IS_PLAYER_SWITCH_IN_PROGRESS", 0xAD68_86E2_12DF_34E0, 0x445_FE00),
];
// The camera frame generation is given (`display.frame_generation`): ids and handlers as ScriptHook VI's NativeDB has
// them for 1.0.2.1 ("corroborated"), each `mov rcx, id` found once in the executable, in its handler.
const CAMERA_NATIVES: [(Native, &str, u64, usize); 2] = [
    (Native::GetFinalRenderedCamCoord, "GET_FINAL_RENDERED_CAM_COORD", 0x13D4_BE90_ACAD_1FDA, 0x3CD_2F10),
    (Native::GetFinalRenderedCamRot, "GET_FINAL_RENDERED_CAM_ROT", 0x7A22_D935_9FD9_7A42, 0x3CD_3090),
];
// The world hold (`route/hold.rs`): ids and handlers as ScriptHook VI's NativeDB has them for 1.0.2.1, all
// "corroborated" but SET_PED_DENSITY_MULTIPLIER_THIS_FRAME ("inferred-medium"); CLEAR_AREA's flag is the one
// the NativeDB saw remove vehicles in game. SET_WIND_SPEED's handler (+0x3e950c0) drops the override for a
// negative speed. CLEAR_AREA_OF_PEDS reads the vector in two cells, the radius and three flags (+0x4bc77d0);
// _CLEAR_AMBIENT_ROAD_POPULATION reads nothing (+0x44fd090).
const WORLD_NATIVES: [(Native, &str, u64, usize); 12] = [
    (Native::SetTimeScale, "SET_TIME_SCALE", 0xAF7A_B7A9_697D_509F, 0x3E9_1720),
    (Native::SetWindSpeed, "SET_WIND_SPEED", 0x23FB_5660_2FF3_D27D, 0x3E9_21A0),
    (Native::SetEntityVisible, "SET_ENTITY_VISIBLE", 0x37B2_7ED0_E86B_4B03, 0x3C1_4F80),
    (Native::IsEntityVisible, "IS_ENTITY_VISIBLE", 0x805B_FB35_0036_9134, 0x3C0_E7D0),
    (Native::SetPedDensityThisFrame, "SET_PED_DENSITY_MULTIPLIER_THIS_FRAME", 0x20E1_0293_D13A_DD21, 0x4BD_8960),
    (
        Native::SetScenarioPedDensityThisFrame,
        "SET_SCENARIO_PED_DENSITY_MULTIPLIER_THIS_FRAME",
        0x5E3F_C767_85AA_9EBC,
        0x4BD_B5E0,
    ),
    (Native::SetVehicleDensityThisFrame, "SET_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME", 0x03D8_4ECC_9F9C_8B14, 0x4A9_2990),
    (
        Native::SetRandomVehicleDensityThisFrame,
        "SET_RANDOM_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME",
        0x6F1E_15F3_E06E_2BBB,
        0x4A9_0FD0,
    ),
    (
        Native::SetParkedVehicleDensityThisFrame,
        "SET_PARKED_VEHICLE_DENSITY_MULTIPLIER_THIS_FRAME",
        0xC729_E2B5_0120_5689,
        0x4A9_08C0,
    ),
    (Native::ClearArea, "CLEAR_AREA", 0x1588_2A4E_C477_D569, 0x3E8_2F40),
    (Native::ClearAreaOfPeds, "CLEAR_AREA_OF_PEDS", 0x13EF_4B1E_67AE_2185, 0x4BC_77D0),
    (
        Native::ClearAmbientRoadPopulation,
        "_CLEAR_AMBIENT_ROAD_POPULATION",
        0xAA02_2C2D_AAC9_1D0E,
        0x44F_D090,
    ),
];
const DRIVING_NATIVES: [(Native, &str, u64, usize); 60] = [
    (Native::HaltVehicle, "BRING_VEHICLE_TO_HALT", 0x61CD_95DF_D9F4_170F, 0x4A7_F340),
    (Native::ResumeVehicle, "STOP_BRINGING_VEHICLE_TO_HALT", 0x0225_E7D1_83F9_CCF4, 0x4A9_58C0),
    (Native::ModelDimensions, "GET_MODEL_DIMENSIONS", 0x2FAB_5818_2347_222A, 0x3E8_67B0),
    (Native::DispatchAlways, "_SET_CRIME_INCIDENT_DISPATCH_ALWAYS", 0xC62E_B718_0D2D_9B96, 0x3E9_02E0),
    (Native::DispatchDelay, "_SET_CRIME_INCIDENT_DISPATCH_DELAY", 0x4095_C5D4_D9C3_7B64, 0x3E9_0330),
    (Native::LastVehicle, "GET_PLAYERS_LAST_VEHICLE", 0xF4F4_E615_D069_188D, 0x450_1530),
    (Native::PopulationType, "GET_ENTITY_POPULATION_TYPE", 0x4928_47A4_521D_779D, 0x3C0_A5A0),
    (Native::PassengerCapacity, "GET_VEHICLE_MAX_NUMBER_OF_PASSENGERS", 0xEA19_D1F9_563A_A0E3, 0x4A8_4370),
    (Native::SeatOccupant, "GET_PED_IN_VEHICLE_SEAT", 0x8F49_AC99_44BF_22DD, 0x4A8_5110),
    (Native::IsPlayer, "IS_PED_A_PLAYER", 0x7393_4974_EDAC_B3CB, 0x4BC_FB50),
    (Native::ExplosionNearby, "IS_EXPLOSION_IN_SPHERE", 0x27D3_446F_29D2_27B9, 0x3C0_E9D0),
    (Native::WantedIncident, "_GET_WANTED_INCIDENT_FOR_PED", 0xC608_3B9E_AAA4_6238, 0x3E8_8160),
    (Native::DispatchPolice, "SET_DISPATCH_COPS_FOR_PLAYER", 0x7042_B9CC_AD69_C9EC, 0x3E9_0440),
    (Native::OwnsWeapon, "HAS_PED_GOT_WEAPON", 0x770B_D743_7213_4FD0, 0x4A8_81D0),
    (Native::CurrentWeaponId, "_GET_CURRENT_PED_WEAPON_GUID", 0xC498_B5E2_4B6D_E1D7, 0x4A8_28E0),
    (Native::ClipAmmo, "GET_AMMO_IN_CLIP_BY_INVENTORY_UID", 0x767F_0AE9_9870_FF7A, 0x4A8_1CC0),
    (Native::SetClipAmmo, "SET_AMMO_IN_CLIP", 0x29A3_4B68_232D_56CB, 0x4A8_E1C0),
    (Native::RemoveWeapon, "_REMOVE_WEAPON_FROM_PED_BY_GUID", 0x6E7E_EB7A_AE3C_48EA, 0x4A8_D3D0),
    (Native::GiveWeapon, "_GIVE_WEAPON_TO_PED_WITH_OPTIONS", 0xF6B9_0B9A_3B4F_8493, 0x4A8_7F20),
    (Native::SelectWeapon, "SET_CURRENT_PED_WEAPON", 0xAB68_83F3_5209_6D4D, 0x4A8_ECA0),
    (Native::CurrentWeapon, "GET_CURRENT_PED_WEAPON", 0x465F_E2AB_C578_1BB4, 0x4A8_2950),
    (Native::CarryingWeapon, "IS_PED_CARRYING_WEAPON", 0x2BD7_4AAD_0D65_E791, 0x4A8_92B0),
    (Native::WeaponAmmoType, "GET_PED_AMMO_TYPE_FROM_WEAPON", 0xCD94_608B_8015_2C74, 0x4A8_4FB0),
    (Native::WeaponGroup, "GET_WEAPONTYPE_GROUP", 0xAE66_00DA_1235_EB35, 0x4A8_7C60),
    (Native::SetAmmo, "SET_PED_AMMO_BY_TYPE", 0xEE18_9281_A02E_1E0F, 0x4A9_0910),
    (Native::AmmoCount, "GET_PED_AMMO_BY_TYPE", 0xAA86_B93E_C62D_DFCE, 0x4A8_4F50),
    (Native::IsReloading, "IS_PED_RELOADING", 0x739B_A6AE_DB4E_FF39, 0x4BD_1550),
    (Native::IsCop, "_IS_PED_A_COP", 0xCC53_2654_BF7A_E433, 0x3E8_C080),
    (Native::ReportSpotted, "REPORT_POLICE_SPOTTED_PLAYER", 0x0596_3394_3433_08C0, 0x3E8_F3C0),
    (Native::OnFire, "IS_ENTITY_ON_FIRE", 0x31DA_83C1_E428_3C8E, 0x3C0_E2C0),
    (Native::NearbyPeds, "GET_PED_NEARBY_PEDS", 0x8173_B594_DC07_0A03, 0x4BC_B640),
    (Native::IsDead, "IS_ENTITY_DEAD", 0x18AF_B445_82A4_E077, 0x3C0_DDB0),
    (Native::InCombat, "IS_PED_IN_COMBAT", 0x9959_D871_B7A6_0E03, 0x3CD_46A0),
    (Native::MinMove, "SET_PED_MIN_MOVE_BLEND_RATIO", 0x966C_42A6_58E1_B4E8, 0x4BD_A030),
    (Native::ResetMinMove, "_CLEAR_PED_MIN_MOVE_BLEND_RATIO", 0xE15F_C0E5_0D63_2A34, 0x4BC_8200),
    (Native::ResetMove, "_CLEAR_PED_DESIRED_MOVE_BLEND_RATIO", 0xE0B3_2438_927A_18FF, 0x44B_D390),
    (Native::Junction, "_GET_JUNCTION_ID_CLOSEST_TO_COORDS", 0x59B3_347D_71B7_FBF2, 0x445_E220),
    (Native::Green, "_ENABLE_EXCLUSIVE_JUNCTION_ENTRANCE_PRIORITY", 0xC8F7_12EF_9443_56CC, 0x445_D440),
    (Native::ResetJunction, "_CLEAR_JUNCTION_OVERRIDE", 0xC49E_C99C_F953_A24B, 0x445_CE90),
    (Native::IsRunning, "IS_PED_RUNNING", 0xE890_D75D_3AD7_9003, 0x44C_1430),
    (Native::IsSprinting, "IS_PED_SPRINTING", 0xD3F0_3E97_A81B_A832, 0x44C_14B0),
    (Native::PreserveClip, "_SET_PED_INFINITE_AMMO_CLIP", 0x4943_58BE_0455_E1F9, 0x4A9_0C30),
    (Native::ClearPedTasks, "CLEAR_PED_TASKS_IMMEDIATELY", 0x834C_DF67_555C_B075, 0x44B_D5C0),
    (Native::ReleaseEntity, "SET_ENTITY_AS_NO_LONGER_NEEDED", 0xE9D4_698B_B68E_2D07, 0x3C1_3010),
    (Native::Impact, "_GET_COLLISION_INTENSITY", 0x9DDC_7D7B_92A7_E980, 0x3C0_8FF0),
    (Native::SetEntityCoordsNoOffsetDeferred, "_SET_ENTITY_COORDS_NO_OFFSET_DEFERRED", 0x8A3B_B2FC_B350_7760, 0x3CD_7220),
    (Native::DriverOfVehicle, "GET_DRIVER_OF_VEHICLE", 0x9C81_75D8_D69C_4A3E, 0x4A8_2E70),
    (Native::IsVaulting, "IS_PED_VAULTING", 0x0A8C_F4A1_EE83_8F2E, 0x4BD_1CD0),
    (Native::SetMoveBlend, "SET_PED_DESIRED_MOVE_BLEND_RATIO", 0x8E96_ED3A_E167_D537, 0x44C_3900),
    (Native::LockState, "SET_VEHICLE_DOORS_LOCKED", 0xF8A2_AA26_6908_7595, 0x4A9_2FE0),
    (Native::VehicleNeedsKeys, "_SET_VEHICLE_NEEDS_KEYS", 0xE0EF_4FFB_6A7C_23C7, 0x4A9_3EA0),
    (Native::VehicleNeverUnlocks, "_SET_VEHICLE_NEVER_UNLOCKS", 0xEF71_85CF_3B34_C7C6, 0x4A9_3F00),
    (Native::EngineRunning, "GET_IS_VEHICLE_ENGINE_RUNNING", 0xD336_13CF_E552_CF8A, 0x4A8_39C0),
    (Native::Rain, "SET_RAIN", 0xD97C_F029_E6C2_03FA, 0x3E9_13F0),
    (Native::GetEntityVelocity, "GET_ENTITY_VELOCITY", 0x2730_6B56_B7FA_2D4E, 0x3C0_AAB0),
    (Native::NearbyVehicles, "GET_PED_NEARBY_VEHICLES", 0x05DE_F27D_3007_9634, 0x4BC_B6A0),
    (Native::DoesEntityExist, "DOES_ENTITY_EXIST", 0xD1F0_E988_2BD4_2914, 0x3C0_7510),
    // The on-foot view, 0 to 2 nearest to farthest: set holds it until cleared, and View does not step it.
    (Native::SetFollowView, "SET_FOLLOW_PED_CAM_VIEW_MODE", 0x45F0_6CF4_5EEF_51DA, 0x3CD_7460),
    (Native::InFollowView, "_IS_IN_GAMEPLAY_CAM_VIEW_MODE", 0xBCEC_0400_5EA6_1048, 0x3CD_43A0),
    (Native::ClearFollowView, "_CLEAR_FOLLOW_PED_CAM_VIEW_MODE", 0x94C7_B901_D0D1_98CD, 0x3CC_E2B0),
];
// The player tick uses this whole group whenever keyboard and mouse are enabled.
const RICO_NATIVES: [(Native, &str, u64, usize); 8] = [
    (Native::IsPlayerInteractiveFocusing, "_IS_PLAYER_INTERACTIVE_FOCUSING", 0xF8F7_1B7D_E5AE_4019, 0x450_32B0),
    (Native::IsThisModelAHeli, "IS_THIS_MODEL_A_HELI", 0x6241_EB3F_464A_92E9, 0x4A8_98A0),
    (Native::IsThisModelAPlane, "IS_THIS_MODEL_A_PLANE", 0x5350_7852_9427_C5E3, 0x4A8_9960),
    (Native::IsThisModelABike, "IS_THIS_MODEL_A_BIKE", 0xDEDA_3388_8CCE_42E0, 0x4A8_9780),
    (Native::HasNitrous, "_HAS_NITROUS", 0xCAC4_3A3D_F623_52DD, 0x4A8_8170),
    (Native::GetSelectedPedWeapon, "GET_SELECTED_PED_WEAPON", 0xA8FE_D254_7BDA_3A0F, 0x4A8_5C40),
    (Native::RightHandEntity, "_GET_ENTITY_ATTACHED_TO_PED_RIGHT_HAND", 0x562E_4C2A_72A2_0A2F, 0x3C0_9990),
    (Native::LeftHandEntity, "_GET_ENTITY_ATTACHED_TO_PED_LEFT_HAND", 0xECDA_45FE_2912_BC38, 0x3C0_9920),
];

const TOTAL_NATIVES: usize = NATIVES.len()
    + DRIVING_NATIVES.len()
    + DOWNTOWN_NATIVES.len()
    + MENU_NATIVES.len()
    + FLIGHT_NATIVES.len()
    + VIEW_PHASE_NATIVES.len()
    + LOADING_NATIVES.len()
    + STARTUP_NATIVES.len()
    + CAMERA_NATIVES.len()
    + WORLD_NATIVES.len()
    + CANDIDATES.len()
    + RICO_NATIVES.len();

fn native_labels() -> impl Iterator<Item = (Native, &'static str)> {
    NATIVES
        .iter()
        .chain(&DOWNTOWN_NATIVES)
        .chain(&MENU_NATIVES)
        .chain(&FLIGHT_NATIVES)
        .chain(&VIEW_PHASE_NATIVES)
        .chain(&LOADING_NATIVES)
        .chain(&STARTUP_NATIVES)
        .chain(&CAMERA_NATIVES)
        .chain(&WORLD_NATIVES)
        .chain(&DRIVING_NATIVES)
        .chain(&CANDIDATES)
        .chain(&RICO_NATIVES)
        .map(|&(native, name, _, _)| (native, name))
}

fn native_name(index: usize) -> &'static str {
    native_labels()
        .find_map(|(native, name)| (native as usize == index).then_some(name))
        .unwrap_or("?")
}

/// The offsets `i` in `code` where `48 B9 <8-byte id>` (`mov rcx, id`) starts, in order, with the id inside `code`.
fn mov_rcx_id_sites(code: &[u8]) -> impl Iterator<Item = usize> + '_ {
    // A candidate at `i` needs 8 more bytes: `i + 10 <= code.len()`, so the search ends 8 bytes
    // before the end of `code`.
    let searched = &code[..code.len().saturating_sub(8)];
    memchr::memmem::find_iter(searched, &[0x48, 0xB9])
}

/// An id counts when `48 B9 <id>` (`mov rcx, id`) is in `.text` exactly once, in a function that starts with the handlers' shape.
pub(crate) fn find_handlers(
    image: &[u8],
    text: std::ops::Range<usize>,
    functions: &[(u32, u32)],
    ids: &[u64],
) -> Vec<Result<usize, String>> {
    let mut hits: Vec<Vec<usize>> = vec![Vec::new(); ids.len()];
    let code = &image[text.clone()];
    for i in mov_rcx_id_sites(code) {
        let value = u64::from_le_bytes(code[i + 2..i + 10].try_into().unwrap_or_default());
        if let Some(n) = ids.iter().position(|&id| id == value) {
            hits[n].push(text.start + i);
        }
    }
    hits.into_iter()
        .zip(ids)
        .map(|(sites, id)| {
            let [site] = sites[..] else {
                return Err(format!("id {id:#018x}: `mov rcx, id` found {} times, not once", sites.len()));
            };
            let at = functions.partition_point(|&(begin, _)| begin as usize <= site);
            let Some(&(begin, end)) = at.checked_sub(1).and_then(|k| functions.get(k)) else {
                return Err(format!("id {id:#018x} at +{site:#x}: in no function of .pdata"));
            };
            if site >= end as usize {
                return Err(format!("id {id:#018x} at +{site:#x}: in no function of .pdata"));
            }
            let start = begin as usize;
            if handler_shape(image, start, site) {
                Ok(start)
            } else {
                Err(format!("id {id:#018x} at +{site:#x}: its function +{start:#x} does not start as a native's handler"))
            }
        })
        .collect()
}

/// Every verified `(id, handler_rva)` in `.text` whose `48 B9 <id>` (`mov rcx, id`)
/// appears once and sits inside a `.pdata` function with the native handler prologue.
pub(crate) fn discover_all_handlers(
    image: &[u8],
    text: std::ops::Range<usize>,
    functions: &[(u32, u32)],
) -> std::collections::HashMap<u64, usize> {
    let text_start = text.start;
    let Some(code) = image.get(text) else {
        return std::collections::HashMap::new();
    };
    let mut sites: std::collections::HashMap<u64, Option<usize>> =
        std::collections::HashMap::new();
    for i in mov_rcx_id_sites(code) {
        let id = u64::from_le_bytes(code[i + 2..i + 10].try_into().unwrap_or_default());
        if id != 0 {
            let site = text_start + i;
            sites
                .entry(id)
                .and_modify(|slot| *slot = None)
                .or_insert(Some(site));
        }
    }
    let mut handlers = std::collections::HashMap::new();
    for (id, site) in sites {
        let Some(site) = site else { continue };
        let at = functions.partition_point(|&(begin, _)| begin as usize <= site);
        let Some(&(begin, end)) = at.checked_sub(1).and_then(|k| functions.get(k)) else {
            continue;
        };
        if site >= end as usize {
            continue;
        }
        let start = begin as usize;
        if handler_shape(image, start, site) {
            handlers.insert(id, start);
        }
    }
    handlers
}

/// `mov r, rcx` (`48 89 C8+r`) is absent in STOP_PLAYER_TELEPORT; the `js` goes to the `mov rax, [r]` (`48 8B`) 3 bytes before `site`.
fn handler_shape(image: &[u8], start: usize, site: usize) -> bool {
    let Some(head) = start.checked_add(40).and_then(|end| image.get(start..end)) else {
        return false;
    };
    (0..24).any(|k| {
        if head[k..k + 4] != [0x83, 0x79, 0x10, 0x00] {
            return false;
        }
        let j = if head[k + 4] == 0x48 && head[k + 5] == 0x89 && head[k + 6] & 0xF8 == 0xC8 {
            k + 7
        } else {
            k + 4
        };
        let target = match head[j] {
            0x78 => (start + j + 2).wrapping_add_signed(isize::from(head[j + 1] as i8)),
            0x0F if head[j + 1] == 0x88 => {
                let rel = i32::from_le_bytes(head[j + 2..j + 6].try_into().unwrap_or_default());
                (start + j + 6).wrapping_add_signed(rel as isize)
            }
            _ => return false,
        };
        target.checked_add(3) == Some(site) && image.get(target..target + 2) == Some(&[0x48, 0x8B][..])
    })
}

pub(crate) fn functions(base: usize, pdata: &pengvin_pe::SectionInfo) -> Vec<(u32, u32)> {
    let count = pdata.virtual_size as usize / 12;
    // SAFETY: `.pdata` is part of the mapped image, `count` entries of 12 bytes.
    let words =
        unsafe { std::slice::from_raw_parts((base + pdata.rva as usize) as *const u32, count * 3) };
    let mut all: Vec<(u32, u32)> = words
        .as_chunks::<3>()
        .0
        .iter()
        .map(|w| (w[0], w[1]))
        .filter(|&(b, e)| b != 0 && e > b)
        .collect();
    all.sort_unstable();
    all
}

const D_FRAME_AT: usize = 0x00;
const D_LAST_FRAME: usize = 0x08;
const D_STILL: usize = 0x0C;
const D_TICK: usize = 0x10;
const D_FUNCTION: usize = 0x20;
const D_UNWIND: usize = 0x30;
const C_TRAMPOLINE: usize = 21;
const C_SLOW: usize = 0x40;
const PAGE: usize = 0x1000;
const SLOW_PROLOGUE: u8 = 17;

pub(crate) struct Stub {
    code: usize,
    target: usize,
}

impl Stub {

    unsafe fn build_with_head(
        target: usize,
        frame_at: usize,
        tick: usize,
        head_len: usize,
    ) -> Result<Stub> {
        if !(14..=C_SLOW - C_TRAMPOLINE - 14).contains(&head_len) {
            bail!("script hook prologue does not fit the trampoline");
        }
        // The stub is assembled for its code at offset 0 and its data page at `PAGE`: every jump and
        // load in it is relative to itself, so the kernel may put the mapping where it likes.
        let (code, data) = (0usize, PAGE);
        // SAFETY: the caller checked this exact prologue and its mapped bounds.
        let moved = unsafe { std::slice::from_raw_parts(target as *const u8, head_len) };
        let mut c = Vec::with_capacity(256);
        let rip_to = |c: &Vec<u8>, len_after: usize, to: usize| {
            ((to as i64) - ((code + c.len() + len_after) as i64)) as i32
        };
        c.extend([0x48, 0x8B, 0x05]);
        c.extend(rip_to(&c, 4, data + D_FRAME_AT).to_le_bytes());
        c.extend([0x8B, 0x00, 0x3B, 0x05]);
        c.extend(rip_to(&c, 4, data + D_LAST_FRAME).to_le_bytes());
        c.extend([0x0F, 0x85]);
        c.extend(rip_to(&c, 4, code + C_SLOW).to_le_bytes());
        debug_assert_eq!(c.len(), C_TRAMPOLINE);
        c.extend_from_slice(moved);
        c.extend([0xFF, 0x25, 0, 0, 0, 0]);
        c.extend(((target + head_len) as u64).to_le_bytes());
        c.resize(C_SLOW, 0xCC);
        c.extend([0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53]);
        c.extend([0x48, 0x81, 0xEC, 0x88, 0, 0, 0]);
        debug_assert_eq!(c.len(), C_SLOW + usize::from(SLOW_PROLOGUE));
        for (n, modrm) in [0x44u8, 0x4C, 0x54, 0x5C, 0x64, 0x6C]
            .into_iter()
            .enumerate()
        {
            c.extend([0x0F, 0x11, modrm, 0x24, 0x20 + 0x10 * n as u8]);
        }
        c.extend([0x48, 0x8B, 0x8C, 0x24, 0xB0, 0, 0, 0]);
        c.extend([0x48, 0x8D, 0x94, 0x24, 0xB8, 0, 0, 0]);
        c.extend([0xFF, 0x15]);
        c.extend(rip_to(&c, 4, data + D_TICK).to_le_bytes());
        for (n, modrm) in [0x44u8, 0x4C, 0x54, 0x5C, 0x64, 0x6C]
            .into_iter()
            .enumerate()
        {
            c.extend([0x0F, 0x10, modrm, 0x24, 0x20 + 0x10 * n as u8]);
        }
        c.extend([0x48, 0x81, 0xC4, 0x88, 0, 0, 0]);
        c.extend([0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58, 0x5A, 0x59]);
        c.push(0xE9);
        c.extend(rip_to(&c, 4, code + C_TRAMPOLINE).to_le_bytes());
        let slow_end = c.len();
        // The slow part's unwind data: version 1, no handler, the prologue's codes from the last.
        let mut unwind = vec![1u8, SLOW_PROLOGUE, 8, 0];
        unwind.extend([SLOW_PROLOGUE, 0x01, 0x88 / 8, 0]);
        for (end, reg) in [(10u8, 11u8), (8, 10), (6, 9), (4, 8), (2, 2), (1, 1)] {
            unwind.extend([end, reg << 4]);
        }
        if c.len() > PAGE {
            bail!("script hook stub is longer than its page");
        }
        let (code, data) = pengvin_linux::mem::code_with_data(&c, PAGE)
            .map(|(code, data)| (code.as_ptr() as usize, data.as_ptr() as usize))
            .map_err(|e| anyhow::anyhow!("mapping the script hook's stub failed: {e}"))?;
        debug_assert_eq!(data, code + PAGE);
        // SAFETY: the data page is ours and writable; the code was written and sealed by the mapping.
        unsafe {
            ((data + D_FRAME_AT) as *mut u64).write(frame_at as u64);
            ((data + D_LAST_FRAME) as *mut u32).write(0);
            ((data + D_STILL) as *mut u32).write(0);
            ((data + D_TICK) as *mut u64).write(tick as u64);
            let entry = (data + D_FUNCTION) as *mut [u32; 3];
            entry.write([C_SLOW as u32, slow_end as u32, (PAGE + D_UNWIND) as u32]);
            std::ptr::copy_nonoverlapping(
                unwind.as_ptr(),
                (data + D_UNWIND) as *mut u8,
                unwind.len(),
            );
        }
        // SAFETY: the entry and its unwind data are in the data page, which is never unmapped.
        if !unsafe { pengvin_loader::add_function_table((data + D_FUNCTION) as *const pengvin_loader::RuntimeFunction, 1, code as u64) } {
            bail!("registering the script hook stub's unwind data failed");
        }
        Ok(Stub { code, target })
    }

    pub(crate) fn entry(&self) -> usize {
        self.code
    }

    pub(crate) fn last_frame(&self) -> &'static AtomicU32 {
        // SAFETY: the data page lives as long as the process; 4-byte aligned.
        unsafe { AtomicU32::from_ptr((self.code + PAGE + D_LAST_FRAME) as *mut u32) }
    }

    /// Ticks again on each new value of the `u32` at `frame_at` after a [`Stub::hold`].
    pub(crate) fn release(&self, frame_at: usize) {
        // SAFETY: our data page; an aligned 8-byte store, which the stub reads whole.
        unsafe {
            AtomicUsize::from_ptr((self.code + PAGE + D_FRAME_AT) as *mut usize).store(frame_at, Ordering::Release)
        };
    }

    /// No more ticks: the stub compares a cell that stays 0 with the last frame, set to 0.
    pub(crate) fn hold(&self) {
        let data = self.code + PAGE;
        self.last_frame().store(0, Ordering::Relaxed);
        // SAFETY: our data page; an aligned 8-byte store, which the stub reads whole.
        unsafe {
            AtomicUsize::from_ptr((data + D_FRAME_AT) as *mut usize)
                .store(data + D_STILL, Ordering::Release)
        };
    }

    /// # Safety
    /// No thread runs the target's first 14 bytes meanwhile (no title thread runs yet).
    pub(crate) unsafe fn patch(&self) -> Result<()> {
        let mut jump = [0xFF, 0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        jump[6..].copy_from_slice(&(self.code as u64).to_le_bytes());
        // SAFETY: the target's 14 bytes are code of a mapped image (or a test's page).
        unsafe { pengvin_linux::mem::patch(self.target, 14, |bytes| bytes.copy_from_slice(&jump)) }
            .map_err(|e| anyhow::anyhow!("making the script call writable failed: {e}"))
    }
}

struct Hook {
    base: usize,
    size: usize,
    script_lock: bool,
    run_caller: Option<usize>,
    stub: Stub,
    handlers: [usize; TOTAL_NATIVES],
    downtown: bool,
    presence: bool,
    asi: bool,
    flight: bool,
    /// The camera natives are bound: each tick gives frame generation the rendered camera.
    camera: bool,
    holdable: bool,
    phases: bool,
    probe: Option<std::sync::Mutex<Probe>>,
}

impl Hook {
    unsafe fn called_by_engine(&self, stack: usize) -> bool {
        self.run_caller.is_some_and(|slot| {
            let caller = unsafe { ((stack + slot) as *const usize).read() };
            caller == self.base + ENGINE_CALL + ENGINE_CALL_BYTES.len()
        })
    }
}

static HOOK: OnceLock<Hook> = OnceLock::new();
static HELD: AtomicBool = AtomicBool::new(false);

/// Lets a hook installed held start ticking: a benchmark was asked for.
pub(crate) fn release_held() {
    if HELD.swap(false, Ordering::SeqCst)
        && let Some(hook) = HOOK.get()
    {
        hook.stub.release(hook.base + FRAME_NUMBER);
        tracing::info!("script hook: released for a benchmark");
    }
}

fn hold_again(hook: &Hook) {
    let asks = crate::route::flight::asks();
    let armed = LANDING_GAMEPLAY.get().is_some_and(|landing| (landing.armed)());
    if !crate::route::flight::settled(armed) {
        return;
    }
    if !hook.phases {
        hook.stub.hold();
    }
    HELD.store(true, Ordering::SeqCst);
    crate::route::flight::stand_down();
    if crate::route::flight::asks() == asks {
        pengvin_core::diagnostics::perf::title::benchmark(false);
        tracing::info!("script hook: held again after the benchmark");
    } else {
        crate::route::flight::activate();
    }
}

pub(crate) fn process_ms() -> u128 {
    process_us() / 1000
}
pub(crate) fn process_us() -> u128 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_micros()
}
static BUSY: AtomicBool = AtomicBool::new(false);
static TICKED: AtomicU32 = AtomicU32::new(0);
static SKIPPED: AtomicU32 = AtomicU32::new(0);

static IN_NATIVE: AtomicUsize = AtomicUsize::new(0);
static TICK_SINCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static NATIVE_US: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TICK_TID: AtomicU32 = AtomicU32::new(0);
static TICK_ENDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[derive(Clone, Copy)]
struct Moment {
    native: usize,
    native_us: u64,
    tick_since_ms: u64,
    tick_ended_us: u64,
    ticks: u32,
    tid: u32,
}

impl Moment {
    fn line(self, now_us: u64, fault_tid: u32) -> String {
        let ms = |us: u64| now_us.saturating_sub(us) as f64 / 1000.0;
        let (tid, ticks) = (self.tid, self.ticks);
        let doing = if self.native != 0 {
            let name = native_name(self.native - 1);
            let call = ms(self.native_us);
            format!("{name} in call for {call:.1} ms on thread {tid}")
        } else if self.tick_since_ms != 0 {
            let since = ms((self.tick_since_ms - 1) * 1000);
            format!("no native in call, tick {ticks} under way for {since:.1} ms on thread {tid}")
        } else if self.tick_ended_us != 0 {
            let ago = ms(self.tick_ended_us - 1);
            format!("no native in call, tick {ticks} ended {ago:.1} ms ago on thread {tid}")
        } else {
            "no tick of ours yet".to_owned()
        };
        let tick = if self.native != 0 {
            format!(", tick {ticks}")
        } else {
            String::new()
        };
        format!("[seh] script hook: {doing} (the fault is on thread {fault_tid}){tick}\n")
    }
}

/// Reads atomics only and takes no lock, as it runs inside the report.
pub(crate) fn at_fault() -> Option<String> {
    HOOK.get()?;
    let moment = Moment {
        native: IN_NATIVE.load(Ordering::Acquire),
        native_us: NATIVE_US.load(Ordering::Relaxed),
        tick_since_ms: TICK_SINCE.load(Ordering::Relaxed),
        tick_ended_us: TICK_ENDED.load(Ordering::Relaxed),
        ticks: TICKED.load(Ordering::Relaxed),
        tid: TICK_TID.load(Ordering::Relaxed),
    };
    Some(moment.line(process_us() as u64, pengvin_linux::thread::tid()))
}

/// A tick or native call that has not returned for 5 s, or the title's frame number standing for 5 s, is a stall (the title's own watchdog ends the process 30 s into a freeze).
fn watch(base: usize) {
    let spawned = pengvin_linux::thread::spawn(pengvin_linux::thread::Class::Background, "pengvin-script-watch", 0, move || {
        let (mut frame_was, mut same_since, mut told) = (0u32, process_ms(), false);
        loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            let now = process_ms();
            // SAFETY: the title's frame number, in `.data`.
            let frame = unsafe { ((base + FRAME_NUMBER) as *const u32).read_volatile() };
            if frame != frame_was {
                (frame_was, same_since, told) = (frame, now, false);
                continue;
            }
            if told || now - same_since < 5000 || frame == 0 {
                continue;
            }
            told = true;
            let since = TICK_SINCE.load(Ordering::Relaxed);
            let native = IN_NATIVE.load(Ordering::Relaxed);
            let inside = match (since, native) {
                (0, _) => "no tick of ours under way".to_owned(),
                (t, 0) => format!("a tick of ours under way for {} ms, not in a native", now.saturating_sub(u128::from(t - 1))),
                (t, n) => format!("a tick of ours under way for {} ms, in {}", now.saturating_sub(u128::from(t - 1)), native_name(n - 1)),
            };
            let chain = CHAIN.lock().map(|c| c.clone()).unwrap_or_default();
            tracing::error!("script hook: the title's frame number has stood at {frame} for {} ms; {inside}; the tick's title chain {chain}", now - same_since);
            for line in pengvin_linux::wait::standing(std::time::Duration::from_millis((now - same_since) as u64)) {
                tracing::error!("script hook: standing wait: {line}");
            }
        }
    });
    if let Err(e) = spawned {
        tracing::warn!("script hook: no watch thread: {e}");
    }
}

pub(crate) fn chain() -> String {
    CHAIN.lock().map(|c| c.clone()).unwrap_or_default()
}

#[repr(C)]
pub(crate) struct Context {
    pub(crate) args: *mut u64,
    pub(crate) ret: *mut u64,
    pub(crate) argc: i32,
    pub(crate) retc: u32,
}

#[repr(C, align(16))]
pub(crate) struct Cells(pub(crate) [u64; 16]);

pub(crate) struct Natives<'a>(&'a Hook, usize);

impl Natives<'_> {
    pub(crate) fn script_thread(&self) -> usize {
        self.1
    }
    pub(crate) fn title_base(&self) -> usize {
        self.0.base
    }
    pub(crate) fn is_script_camera_rendering(&self, handle: i32) -> bool {
        self.0.handlers[Native::IsCamRendering as usize] != 0
            && self
                .call(
                    Native::IsCamRendering,
                    &mut crate::route::cells(&[u64::from(handle as u32)]),
                    1,
                    1,
                )
                .0[0]
                & 0xff
                != 0
    }
    pub(crate) fn call(&self, native: Native, args: &mut Cells, argc: usize, retc: usize) -> Cells {
        let mut ret = Cells([0; 16]);
        assert!(argc <= args.0.len() && retc <= ret.0.len());
        let mut handler = self.0.handlers[native as usize];
        if handler == 0 && native == Native::CreateVehicle {
            handler = crate::mods::natives::handler_for_hash(0xE964_9529_58DE_F7B3).unwrap_or(0);
        }
        assert_ne!(handler, 0, "unbound native {native:?}");
        let mut context = Context {
            args: args.0.as_mut_ptr(),
            ret: if retc == 0 {
                std::ptr::null_mut()
            } else {
                ret.0.as_mut_ptr()
            },
            argc: argc as i32,
            retc: retc as u32,
        };
        // SAFETY: a handler found by its id at install, of the shape `fn(context*)`; the cells
        // are what its body reads (each caller in `route/tour.rs` says which).
        let f: extern "win64" fn(*mut Context) = unsafe { std::mem::transmute(handler) };
        NATIVE_US.store(process_us() as u64, Ordering::Relaxed);
        IN_NATIVE.store(native as usize + 1, Ordering::Release);
        f(&mut context);
        IN_NATIVE.store(0, Ordering::Relaxed);
        ret
    }
}

extern "win64" fn script_tick(thread: usize, stack: usize) {
    let Some(hook) = HOOK.get() else { return };
    if unsafe { hook.called_by_engine(stack) } {
        return;
    }
    if BUSY.swap(true, Ordering::Acquire) {
        return;
    }
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tick(hook, thread)));
    match result {
        Ok(exit) => {
            BUSY.store(false, Ordering::Release);
            if let Some(exit) = exit {
                exit.request();
            }
        }
        Err(_) => {
            crate::route::flight::disarm();
            tracing::error!("script hook: the tick panicked; no more ticks");
            hook.stub.hold();
            pengvin_core::diagnostics::perf::title::benchmark(false);
            BUSY.store(false, Ordering::Release);
        }
    }
}

/// Whether the title finds the script whose thread is current. While a save loads it may not, and
/// natives that need that script, as `GET_HASH_OF_THIS_SCRIPT_NAME`, then read through null.
///
/// # Safety
///
/// `this_script` must be [`THIS_SCRIPT`] in the mapped title, or a function of its shape, callable
/// on this thread.
unsafe fn script_is_found(this_script: usize) -> bool {
    let mut id = 0u32;
    // SAFETY: the caller's promise; it writes one `u32`.
    unsafe {
        let this_script: extern "win64" fn(*mut u32) = std::mem::transmute(this_script);
        this_script(&mut id);
    }
    id != 0
}

static CHAIN: pengvin_probe::Mutex<String> = pengvin_probe::Mutex::new(String::new());

fn title_chain(_base: usize, _size: usize, _depth: usize) -> Vec<u32> {
    Vec::new()
}

struct ScriptContext {
    current: *mut usize,
    was: usize,
    id: *mut u32,
    id_was: u32,
}
impl Drop for ScriptContext {
    fn drop(&mut self) {
        TICK_SINCE.store(0, Ordering::Relaxed);
        TICK_ENDED.store(process_us() as u64 + 1, Ordering::Relaxed);
        // SAFETY: pointers into this same call's live title TLS.
        unsafe {
            self.id.write(self.id_was);
            self.current.write(self.was);
        }
    }
}

struct LandingGameplayObserver {
    armed: fn() -> bool,
    pending: fn() -> bool,
    observe: fn(bool),
}

static LANDING_GAMEPLAY: OnceLock<LandingGameplayObserver> = OnceLock::new();

pub fn observe_landing_gameplay(armed: fn() -> bool, pending: fn() -> bool, observe: fn(bool)) {
    let _ = LANDING_GAMEPLAY.set(LandingGameplayObserver { armed, pending, observe });
}

pub const MOD_ELECT_FRAMES: u32 = 60;
pub const MOD_LOST_FRAMES: u32 = 90;

/// Single-thread election for `mods::tick`, mirroring `route::downtown`'s election rules:
/// observe candidate script threads for [`MOD_ELECT_FRAMES`] frames to pick the most consistent
/// thread, stick to it across frames, and fail over to a fresh election if it goes idle for
/// [`MOD_LOST_FRAMES`] frames.
#[derive(Debug, Default)]
pub struct ModThreadElection {
    chosen: Option<(u32, u32)>,
    election: Option<(u32, Vec<(u32, u32, u32)>)>,
}

impl ModThreadElection {
    pub const fn new() -> Self {
        Self {
            chosen: None,
            election: None,
        }
    }

    pub fn elected(&self) -> Option<u32> {
        self.chosen.map(|(id, _)| id)
    }

    /// Observes `thread_id` running on `frame`. Returns `true` iff `thread_id` is the elected
    /// script thread that owns mod ticking.
    pub fn observe(&mut self, frame: u32, thread_id: u32) -> bool {
        if let Some((chosen_id, last_seen)) = self.chosen {
            if thread_id == chosen_id {
                self.chosen = Some((chosen_id, frame));
                return true;
            }
            if frame.wrapping_sub(last_seen) < MOD_LOST_FRAMES {
                return false;
            }
            tracing::info!(
                thread = chosen_id,
                frame,
                last_seen,
                "script hook: elected mod script thread went idle; electing another"
            );
            self.chosen = None;
        }
        let (start, seen) = self.election.get_or_insert_with(|| (frame, Vec::new()));
        match seen.iter_mut().find(|entry| entry.0 == thread_id) {
            Some(entry) if entry.2 != frame => {
                entry.1 += 1;
                entry.2 = frame;
            }
            Some(_) => {}
            None => seen.push((thread_id, 1, frame)),
        }
        if frame.wrapping_sub(*start) < MOD_ELECT_FRAMES {
            return false;
        }
        let best = seen
            .iter()
            .max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0)))
            .map(|entry| (entry.0, entry.1));
        let span = frame.wrapping_sub(*start);
        let candidates = seen.len();
        self.election = None;
        let Some((winner, frames)) = best else {
            return false;
        };
        self.chosen = Some((winner, frame));
        tracing::info!(
            thread = winner,
            frames,
            of = span,
            candidates,
            "script hook: elected mod script thread"
        );
        winner == thread_id
    }
}

static MOD_ELECTION: pengvin_probe::Mutex<ModThreadElection> =
    pengvin_probe::Mutex::new(ModThreadElection::new());

thread_local! {
    static CURRENT_SCRIPT_THREAD: Cell<usize> = const { Cell::new(0) };
}

pub(crate) fn current_script_thread() -> usize {
    CURRENT_SCRIPT_THREAD.get()
}

enum ModVehicleSpawn {
    Looking {
        model_key: u64,
        at: [f32; 3],
        heading: f32,
        since: std::time::Instant,
        checked: std::collections::HashSet<u64>,
        probes: usize,
        last_error: Option<crate::route::downtown::RouteError>,
    },
    Creating {
        task: crate::route::downtown::Spawning,
        thread: usize,
        since: std::time::Instant,
    },
}

static MOD_VEHICLE_SPAWN: pengvin_probe::Mutex<Option<ModVehicleSpawn>> =
    pengvin_probe::Mutex::new(None);
static MOD_VEHICLE_SPAWN_ACTIVE: AtomicBool = AtomicBool::new(false);

pub(crate) fn queue_mod_vehicle_spawn(model_key: u64, at: [f32; 3], heading: f32) {
    let mut slot = MOD_VEHICLE_SPAWN.lock().unwrap_or_else(|e| e.into_inner());
    *slot = Some(ModVehicleSpawn::Looking {
        model_key,
        at,
        heading,
        since: std::time::Instant::now(),
        checked: std::collections::HashSet::new(),
        probes: 0,
        last_error: None,
    });
    MOD_VEHICLE_SPAWN_ACTIVE.store(true, Ordering::Release);
}

pub(crate) fn clear_mod_vehicle_spawn() {
    MOD_VEHICLE_SPAWN_ACTIVE.store(false, Ordering::Release);
    *MOD_VEHICLE_SPAWN.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

fn poll_mod_vehicle_spawn(ped_exists: bool, n: &Natives<'_>) -> bool {
    if !MOD_VEHICLE_SPAWN_ACTIVE.load(Ordering::Acquire) {
        return false;
    }
    if !ped_exists {
        return false;
    }
    let spawn = {
        let mut slot = MOD_VEHICLE_SPAWN.lock().unwrap_or_else(|e| e.into_inner());
        slot.take()
    };
    let Some(spawn) = spawn else {
        MOD_VEHICLE_SPAWN_ACTIVE.store(false, Ordering::Release);
        return false;
    };
    let next = match spawn {
        ModVehicleSpawn::Looking {
            model_key,
            at,
            heading,
            since,
            mut checked,
            mut probes,
            mut last_error,
        } => {
            if since.elapsed() >= std::time::Duration::from_secs(30) {
                tracing::warn!(
                    model_key = format_args!("{model_key:#x}"),
                    probes,
                    ?last_error,
                    "mods: vehicle script search timed out"
                );
                crate::mods::emit_host_event(
                    "pengvin:spawn_vehicle_result",
                    b"err:No active vehicle script",
                );
                None
            } else if n.0.handlers[Native::CreateVehicle as usize] == 0
                && crate::mods::natives::handler_for_hash(0xE964_9529_58DE_F7B3).is_none()
            {
                crate::mods::emit_host_event(
                    "pengvin:spawn_vehicle_result",
                    b"err:CreateVehicle native unavailable",
                );
                None
            } else {
                let candidate = match crate::route::downtown::current_program(n) {
                    Ok(program) if checked.insert(program) => {
                        probes += 1;
                        match crate::route::downtown::vehicle_task_token(program) {
                            Ok(token) => Some((program, token)),
                            Err(why) => {
                                last_error = Some(why);
                                None
                            }
                        }
                    }
                    Ok(_) => None,
                    Err(why) => {
                        last_error = Some(why);
                        None
                    }
                };
                if let Some((program, token)) = candidate {
                    tracing::info!(
                        model_key = format_args!("{model_key:#x}"),
                        program = format_args!("{program:#x}"),
                        token,
                        "mods: creating vehicle"
                    );
                    match crate::route::downtown::spawn_vehicle(n, model_key, at, heading, token) {
                        Ok(task) => Some(ModVehicleSpawn::Creating {
                            task,
                            thread: n.script_thread(),
                            since,
                        }),
                        Err(why) => {
                            let msg = format!("err:{why}");
                            crate::mods::emit_host_event(
                                "pengvin:spawn_vehicle_result",
                                msg.as_bytes(),
                            );
                            None
                        }
                    }
                } else {
                    Some(ModVehicleSpawn::Looking {
                        model_key,
                        at,
                        heading,
                        since,
                        checked,
                        probes,
                        last_error,
                    })
                }
            }
        }
        ModVehicleSpawn::Creating {
            mut task,
            thread,
            since,
        } => {
            if n.script_thread() == thread {
                match task.poll(n) {
                    Ok(Some(_)) => {
                        crate::mods::emit_host_event("pengvin:spawn_vehicle_result", b"ok");
                        None
                    }
                    Err(why) => {
                        let msg = format!("err:{why}");
                        crate::mods::emit_host_event(
                            "pengvin:spawn_vehicle_result",
                            msg.as_bytes(),
                        );
                        None
                    }
                    Ok(None) => Some(ModVehicleSpawn::Creating {
                        task,
                        thread,
                        since,
                    }),
                }
            } else if since.elapsed() < std::time::Duration::from_secs(60) {
                Some(ModVehicleSpawn::Creating {
                    task,
                    thread,
                    since,
                })
            } else {
                crate::mods::emit_host_event(
                    "pengvin:spawn_vehicle_result",
                    b"err:Vehicle script ended before confirmation",
                );
                None
            }
        }
    };
    let active = next.is_some();
    if let Some(next) = next {
        let mut slot = MOD_VEHICLE_SPAWN.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(next);
        }
        MOD_VEHICLE_SPAWN_ACTIVE.store(true, Ordering::Release);
    } else {
        let slot = MOD_VEHICLE_SPAWN.lock().unwrap_or_else(|e| e.into_inner());
        MOD_VEHICLE_SPAWN_ACTIVE.store(slot.is_some(), Ordering::Release);
    }
    active
}

pub(crate) fn with_current_script_thread<R>(thread: usize, run: impl FnOnce() -> R) -> R {
    struct Guard(usize);
    impl Drop for Guard {
        fn drop(&mut self) {
            CURRENT_SCRIPT_THREAD.set(self.0);
        }
    }
    let _guard = Guard(CURRENT_SCRIPT_THREAD.replace(thread));
    run()
}

static PHASES_FRAME: AtomicU32 = AtomicU32::new(0);

fn phases_due(frame: u32) -> bool {
    frame.wrapping_sub(PHASES_FRAME.load(Ordering::Relaxed)) >= 8
}

const PHASE_NATIVES: [Native; 5] = [
    Native::GetIsLoadingScreenActive,
    Native::IsLoadSceneActive,
    Native::IsPlayerSwitchInProgress,
    Native::IsScreenFadedIn,
    Native::IsCutscenePlaying,
];

fn camera_control(n: &Natives<'_>, ped: bool) -> rico::turn::CameraControl {
    use rico::turn::CameraControl;

    if !ped {
        return CameraControl::Player;
    }
    let flag = |native, args: &[u64]| n.call(native, &mut crate::route::cells(args), args.len(), 1).0[0] & 0xff != 0;
    if crate::vehicle_seat::holding_pressure_washer() || flag(Native::IsCutscenePlaying, &[]) {
        return CameraControl::Scripted;
    }
    let aiming = rico::turn::aiming_now();
    let gameplay = flag(Native::IsGameplayCamRendering, &[]);
    if !gameplay && !aiming {
        CameraControl::Scripted
    } else if gameplay && aiming && flag(Native::IsPlayerInteractiveFocusing, &[0]) {
        CameraControl::Interactive
    } else {
        CameraControl::Player
    }
}

fn read_phases(natives: &Natives<'_>, frame: u32, ped: bool) {
    PHASES_FRAME.store(frame, Ordering::Relaxed);
    let flag = |native: Native| natives.call(native, &mut Cells([0; 16]), 0, 1).0[0] & 0xff != 0;
    let cutscene = flag(Native::IsCutscenePlaying);
    let loading = !ped
        || flag(Native::GetIsLoadingScreenActive)
        || flag(Native::IsLoadSceneActive)
        || flag(Native::IsPlayerSwitchInProgress)
        || (!cutscene && !flag(Native::IsScreenFadedIn));
    pengvin_core::diagnostics::perf::title::script(loading, cutscene);
}

fn tick(hook: &Hook, thread: usize) -> Option<crate::route::flight::BenchmarkExit> {
    // SAFETY: reads of the title's globals (in `.data`) and of this thread's block.
    unsafe {
        let frame = ((hook.base + FRAME_NUMBER) as *const u32).read_volatile();
        let parked = hook.phases && HELD.load(Ordering::SeqCst);
        if parked && !phases_due(frame) {
            hook.stub.last_frame().store(frame, Ordering::Relaxed);
            return None;
        }
        let block = pengvin_loader::title_tls_block()?;
        let current = (block + TLS_SCRIPT_THREAD) as *mut usize;
        let was = current.read();
        let running = |t: usize| t != 0 && ((t + THREAD_CALLS) as *const u32).read() != 0;
        let eligible = if thread == 0 || ((block + TLS_VM_READY) as *const u8).read() == 0 {
            false
        } else if hook.downtown || hook.presence || hook.asi || hook.flight {
            // Do not enter from recursive interpreter calls.
            was == thread && ((thread + THREAD_CALLS) as *const u32).read() == 1
        } else {
            !running(thread) && !running(was)
        };
        if !eligible {
            let skipped = SKIPPED.fetch_add(1, Ordering::Relaxed) + 1;
            if skipped == 100_000 && TICKED.load(Ordering::Relaxed) == 0 {
                tracing::warn!("script hook: {skipped} calls on new frames and none outermost yet");
            }
            return None;
        }
        if TICKED.fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::info!(
                "script hook: first tick, title frame {frame}, after {} calls passed by",
                SKIPPED.load(Ordering::Relaxed)
            );
        }
        let instance = ((thread + THREAD_INSTANCE) as *const usize).read();
        if instance == 0 {
            return None;
        }
        let thread_id = ((instance + INSTANCE_ID) as *const u32).read();
        let ped = ((hook.base + PLAYER_PED) as *const usize).read_volatile();
        if hook.downtown && ped == 0 {
            hook.stub.last_frame().store(frame, Ordering::Relaxed);
            return None;
        }
        let id = (block + TLS_SCRIPT_ID) as *mut u32;
        let id_was = id.read();
        TICK_TID.store(pengvin_linux::thread::tid(), Ordering::Relaxed);
        let _scope = ScriptContext {
            current,
            was,
            id,
            id_was,
        };
        let natives = Natives(hook, thread);
        if hook.downtown {
            if id_was != thread_id || !crate::route::downtown::owns_tick(&natives, frame, thread_id) {
                if crate::route::downtown::finished() && !crate::mods::ticking() {
                    hook.stub.hold();
                }
                return None;
            }
        } else if !hook.presence && !hook.asi && !hook.flight {
            current.write(thread);
            id.write(thread_id);
        }
        TICK_SINCE.store(process_ms() as u64 + 1, Ordering::Relaxed);
        if parked {
            read_phases(&natives, frame, ped != 0);
            hook.stub.last_frame().store(frame, Ordering::Relaxed);
            return None;
        }
        static WORLD_FRAME: AtomicU32 = AtomicU32::new(u32::MAX);
        static MOD_TICK_FRAME: AtomicU32 = AtomicU32::new(u32::MAX);
        let tick_world = WORLD_FRAME.swap(frame, Ordering::Relaxed) != frame;
        let mods_ticking = crate::mods::ticking();
        let mod_owns = if hook.downtown {
            tick_world
        } else if mods_ticking {
            MOD_ELECTION
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .observe(frame, thread_id)
        } else {
            false
        };
        let mut observer_wants_more = false;
        if mods_ticking {
            let mark = ScriptLockMark::take();
            with_current_script_thread(thread, || {
                observer_wants_more = crate::mods::notify_script_observers(thread, frame);
                if mod_owns && MOD_TICK_FRAME.swap(frame, Ordering::Relaxed) != frame {
                    crate::mods::tick(frame, ped != 0);
                }
            });
            if let Some(mark) = mark {
                let released = mark.restore();
                if released > 0 {
                    let times = TICKS_LEFT_LOCKED.fetch_add(1, Ordering::Relaxed) + 1;
                    if times <= 8 || times.is_power_of_two() {
                        tracing::warn!(
                            released,
                            before = mark.depth,
                            times,
                            "script hook: restored script lock levels the mods' tick left held"
                        );
                    }
                }
            }
        }
        let mod_spawn_active = poll_mod_vehicle_spawn(ped != 0, &natives);
        // The first script of the frame may have no current script id. Leave the frame open
        // for a later script while a player read is due, without repeating the world tick.
        let seat_due = hook.presence && crate::vehicle_seat::due(frame);
        let presence_due = hook.presence && crate::presence::due(frame, ped != 0);
        let player_due = seat_due || presence_due;
        let player_ready = player_due && script_is_found(hook.base + THIS_SCRIPT);
        let keep_unlatched = observer_wants_more || mod_spawn_active || (player_due && !player_ready);
        let mod_done = !mods_ticking || mod_owns || MOD_TICK_FRAME.load(Ordering::Relaxed) == frame;
        let flight = hook.flight && crate::route::flight::requested();
        let capture = tick_world && pengvin_core::diagnostics::perf::title::on();
        if capture {
            if !flight {
                pengvin_core::diagnostics::perf::title::benchmark(false);
            }
            if hook.phases && phases_due(frame) {
                read_phases(&natives, frame, ped != 0);
            }
        }
        if !flight && !keep_unlatched && mod_done {
            hook.stub.last_frame().store(frame, Ordering::Relaxed);
        }
        if tick_world && !hook.downtown && crate::route::tour::wants_chain() {
            let chain: Vec<String> = title_chain(hook.base, hook.size, 10)
                .iter()
                .map(|r| format!("+{r:#x}"))
                .collect();
            if let Ok(mut c) = CHAIN.lock() {
                *c = chain.join("<");
            }
        }
        if tick_world && hook.presence && rico::enabled() {
            let control = camera_control(&natives, ped != 0);
            rico::turn::set_camera_control(frame, control);
            if pengvin_win32::look::enabled() {
                let player = (ped != 0 && control == rico::turn::CameraControl::Player).then(|| {
                    let handle = crate::route::call(&natives, Native::PlayerPedId, &[], 2);
                    crate::route::located(&natives, handle, true)
                });
                pengvin_win32::look::player(player);
            }
        }
        if hook.camera && (!mods_ticking || tick_world) {
            *CAMERA.lock().unwrap_or_else(|e| e.into_inner()) = rendered_camera(&natives);
        }
        if hook.downtown {
            crate::route::downtown::tick(&natives);
            if crate::route::downtown::finished() && !crate::mods::ticking() {
                hook.stub.hold();
            }
        } else {
            if flight {
                if tick_world {
                    crate::route::flight::service_benchmark_results();
                    if let Some(landing) = LANDING_GAMEPLAY.get()
                        && (landing.pending)()
                        && !rico::keyboard_events::capture().menu
                        && pengvin_win32::window::focused()
                    {
                        (landing.observe)(crate::route::flight::benchmark_gameplay_ready(ped != 0, &natives));
                    }
                }
                let (active, looking, exit) =
                    crate::route::flight::tick(frame, ped != 0, &natives, tick_world);
                if capture {
                    pengvin_core::diagnostics::perf::title::benchmark(active || !crate::route::flight::settled(false));
                }
                if tick_world
                    && ped != 0
                    && exit.is_none()
                    && let Some(probe) = &hook.probe
                    && let Ok(mut probe) = probe.try_lock()
                {
                    probe.tick(frame, &natives);
                }
                if !looking && (active || (!keep_unlatched && mod_done)) {
                    hook.stub.last_frame().store(frame, Ordering::Relaxed);
                }
                if active {
                    return exit;
                }
                if hook.holdable && tick_world && !crate::mods::ticking() {
                    hold_again(hook);
                }
            }
            if tick_world {
                crate::route::tour::tick(frame, ped != 0, &natives);
                crate::route::scene::tick(frame, ped != 0, &natives);
            }
            if player_ready && presence_due {
                crate::presence::tick(frame, &natives);
            }
            if player_ready && seat_due {
                crate::vehicle_seat::tick(frame, ped != 0, &natives);
            }
        }
    }
    None
}

pub use crate::route::flight::{
    BENCHMARK_CLOCK, BENCHMARK_INVINCIBLE, BENCHMARK_MAX_WANTED_LEVEL, BENCHMARK_WEATHER,
    BenchmarkAvailability, BenchmarkExportAck, BenchmarkFlightEvent, BenchmarkFlightHooks, BenchmarkOrigin,
    BenchmarkResults, BenchmarkResultsAction, BenchmarkResultsHooks, BenchmarkRunOutcome,
    BenchmarkSegment, BenchmarkSessionEvent, BenchmarkSessionHooks, BenchmarkStart, activate as arm_benchmark,
    benchmark_availability,
    benchmark_curtain_active, benchmark_controls_player, benchmark_menu_accept, benchmark_preparation_error, benchmark_results_key, benchmark_route_hash,
    benchmark_title_build_id, builtin_benchmark_route_hash, install_benchmark_flight_hooks,
    install_benchmark_present_id_reader, install_benchmark_results_hooks,
    install_benchmark_session_hooks, poll_benchmark_results_keys, request_benchmark,
    request_benchmark_from, restore_after_benchmark, set_benchmark_results_silent,
    show_benchmark_results, story_save_loaded, story_saves_held, update_benchmark_results_export,
};

#[derive(Debug, Clone)]
pub struct Script {
    pub route: crate::route::Route<std::convert::Infallible>,
    pub benchmark_flight: bool,
    pub spin: u32,
    pub look_down: u32,
    pub spin_stick: crate::route::SpinStick,
    pub aim: crate::route::Aim,
    pub weapon_wheel: Option<crate::route::Wheel>,
    pub clock: Option<crate::route::Clock>,
    /// The folder a scene's shots are written to.
    pub shots: std::path::PathBuf,
}

/// The title's rendered camera as of the last tick: position, up, right, forward, in world metres (z up).
static CAMERA: std::sync::Mutex<Option<[[f32; 3]; 4]>> = std::sync::Mutex::new(None);

/// The title's rendered camera as of the last script tick (position, up, right, forward), for frame
/// generation; `None` before the first tick, or without `display.frame_generation` or the hook.
pub fn camera() -> Option<[[f32; 3]; 4]> {
    *CAMERA.lock().unwrap_or_else(|e| e.into_inner())
}

/// The rendered camera: its coordinates, and its rotation in rotation order 2 (pitch, roll, heading; radians, as
/// SET_CAM_ROT takes them in this title), turned into its axes. `None` when a value is not finite.
pub(crate) fn rendered_camera(n: &Natives<'_>) -> Option<[[f32; 3]; 4]> {
    let v3 = |c: Cells| {
        [f32::from_bits(c.0[0] as u32), f32::from_bits((c.0[0] >> 32) as u32), f32::from_bits(c.0[1] as u32)]
    };
    let at = v3(n.call(Native::GetFinalRenderedCamCoord, &mut crate::route::tour::cells(&[]), 0, 2));
    let rot = v3(n.call(Native::GetFinalRenderedCamRot, &mut crate::route::tour::cells(&[2]), 1, 2));
    once_rot(rot);
    let [up, right, forward] = axes(rot);
    let camera = [at, up, right, forward];
    camera.as_flattened().iter().all(|v| v.is_finite()).then_some(camera)
}

fn once_rot(rot: [f32; 3]) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::info!(?rot, "frame generation: the title's first rendered camera rotation")
    });
}

/// Up, right and forward of a camera turned by (pitch, roll, heading) in rotation order 2: heading about z, then
/// pitch about x, then roll about y, applied to the camera's own right x, forward y and up z.
pub(crate) fn axes([pitch, roll, heading]: [f32; 3]) -> [[f32; 3]; 3] {
    let ((sp, cp), (sr, cr), (sh, ch)) = (pitch.sin_cos(), roll.sin_cos(), heading.sin_cos());
    let forward = [-sh * cp, ch * cp, sp];
    let right = [ch * cr - sh * sp * sr, sh * cr + ch * sp * sr, -cp * sr];
    let up = [ch * sr + sh * sp * cr, sh * sr - ch * sp * cr, cp * cr];
    [up, right, forward]
}

/// # Safety
/// `image` is the title, mapped, its imports bound, and no title thread runs yet.
pub unsafe fn install_asked(base: usize, info: &pengvin_pe::ImageInfo, sample: fn() -> u64) {
    let settings = crate::settings::settings();
    let script = settings.script.as_ref();
    let probe = geometry_probe::asked(settings, info);
    let downtown = crate::route::downtown::requested();
    crate::route::flight::configure_benchmark_probe(sample);
    let flight = (!downtown).then(crate::route::flight::asked).flatten();
    let benchmark_flight = script.is_some_and(|s| s.benchmark_flight);
    if benchmark_flight && flight.is_none() {
        crate::route::flight::abort_setup();
        return;
    }
    let tour = (!downtown && flight.is_none())
        .then(crate::route::tour::Switches::asked)
        .flatten();
    let scene = (!downtown && flight.is_none())
        .then(crate::route::scene::asked)
        .flatten();
    let asi = if !downtown && flight.is_none() {
        settings.asi.as_ref()
    } else {
        None
    };
    let presence = (!downtown && flight.is_none()).then(crate::presence::requested).flatten();
    let presence_for_hook = match presence {
        Some(show) if show.mission || show.location => Some(show),
        Some(show) => {
            crate::presence::start(show);
            None
        }
        None => None,
    };
    // The Discord status reads the player through these natives when mission or location is on, and
    // keyboard and mouse the player's seat (`vehicle_seat.rs`).
    let seat = !downtown && flight.is_none() && crate::vehicle_seat::wanted();
    let presence_natives = presence_for_hook.is_some() || seat;
    let session = !downtown && settings.benchmark_session.is_some();
    let camera = settings.frame_generation;
    let phases = pengvin_core::diagnostics::perf::title::on();
    let idle = flight.is_none() && tour.is_none() && scene.is_none() && !presence_natives && asi.is_none() && !camera;
    let held = !downtown && idle && (session || phases);
    let lone = held && !session;
    if !downtown && idle && !held {
        return;
    }
    let route_startup = scene.as_ref().is_some_and(|s| s.places_player)
        || tour.as_ref().is_some_and(|sw| sw.fixed_pan(0));
    let route_natives = |flight: bool| {
        downtown
            || flight
            || lone
            || presence_natives
            || asi.is_some()
            || tour.as_ref().is_some_and(crate::route::tour::Switches::sets_camera)
            // A scene's weather step calls SET_WEATHER_TYPE, one of these.
            || scene.is_some()
    };
    // SAFETY: the caller's promise.
    let mut installed = unsafe {
        install(
            base,
            info,
            Modes {
                downtown,
                route_startup,
                route_natives: route_natives(flight.is_some() || session),
                presence: presence_natives,
                asi: asi.is_some() || lone,
                flight: flight.is_some() || session,
                camera,
                held,
                phases,
            },
            probe,
        )
    };
    let mut benchmark = session;
    if let Err(why) = &installed
        && session
        && flight.is_none()
        && !held
    {
        tracing::warn!("benchmark: off: the flight sites did not install: {why:#}");
        benchmark = false;
        // SAFETY: the caller's promise; a refused install leaves at most the StopRendering guard, which passes calls through.
        installed = unsafe {
            install(base, info,
                Modes {
                    downtown,
                    route_startup,
                    route_natives: route_natives(false), presence: presence_natives,
                    asi: asi.is_some(),
                    flight: false, camera,
                    held: false,
                    phases,
                }, None)
        };
    }
    if benchmark && installed.is_ok() {
        crate::route::flight::enable_benchmark();
    }
    match installed {
        Ok(()) if downtown => crate::route::downtown::start(sample),
        Ok(()) if flight.is_some() => {
            crate::route::flight::activate();
            crate::route::flight::start(flight.expect("a flight"));
        }
        Ok(()) => {
            if let Some(tour) = tour {
                crate::route::tour::start(tour);
            }
            if let Some(scene) = scene {
                crate::route::scene::start(scene);
            }
            if let Some(show) = presence_for_hook {
                crate::presence::start(show);
            }
        }
        Err(why) if lone => {
            tracing::warn!("performance capture: no loading or cutscene phases: script hook not installed: {why:#}")
        }
        Err(why) => match install_loss(downtown, flight.is_some(), tour.is_some() || scene.is_some(), held, presence_natives,
            asi.is_some(),
        ) {
            InstallLoss::Flight => {
                tracing::error!("camera flight: off: script hook not installed: {why:#}");
                crate::route::lost(format_args!("script hook not installed: {why:#}"));
                if benchmark_flight {
                    crate::route::flight::abort_setup();
                }
            }
            InstallLoss::Downtown => {
                tracing::error!("bench route: off: script hook not installed: {why:#}");
                crate::route::lost(format_args!("script hook not installed: {why:#}"));
            }
            InstallLoss::Tour => {
                tracing::error!("script tour: off: script hook not installed: {why:#}");
                crate::route::lost(format_args!("script hook not installed: {why:#}"));
            }
            InstallLoss::Session => {
                tracing::error!("benchmark: off: script hook not installed: {why:#}")
            }
            InstallLoss::Presence => {
                tracing::error!("discord presence: off: script hook not installed: {why:#}")
            }
            InstallLoss::Asi => {
                tracing::error!("asi: off: script hook not installed: {why:#}")
            }
            InstallLoss::Camera => {
                tracing::warn!("frame generation: no camera for AMD: script hook not installed: {why:#}")
            }
        },
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InstallLoss {
    Flight,
    Downtown,
    Tour,
    Session,
    Presence,
    Asi,
    Camera,
}

/// Which failure a refused install reports, and for a flight or tour marks the run lost. A tour
/// comes before Discord presence and the benchmark session, both of which can be on at the same
/// time: a tour that lost its hook is lost whatever else was asked for.
fn install_loss(downtown: bool, flight: bool, tour: bool, session: bool, presence: bool,
    asi: bool) -> InstallLoss {
    if flight {
        InstallLoss::Flight
    } else if downtown {
        InstallLoss::Downtown
    } else if tour {
        InstallLoss::Tour
    } else if session {
        InstallLoss::Session
    } else if presence {
        InstallLoss::Presence
    } else if asi {
        InstallLoss::Asi
    } else {
        InstallLoss::Camera
    }
}

/// Which route features the one script-hook install arms.
struct Modes {
    downtown: bool,
    route_startup: bool,
    route_natives: bool,
    presence: bool,
    asi: bool,
    flight: bool,
    camera: bool,
    held: bool,
    phases: bool,
}

unsafe fn install(
    base: usize,
    info: &pengvin_pe::ImageInfo,
    modes: Modes,
    probe: Option<Probe>,
) -> Result<()> {
    let Modes {
        downtown,
        route_startup,
        route_natives,
        presence,
        asi,
        flight,
        camera,
        held,
        phases,
    } = modes;
    if info.timestamp != TIMESTAMP {
        bail!(
            "the title's PE timestamp is {}, the hook knows {TIMESTAMP} (1.0.2.1) only",
            info.timestamp
        );
    }
    // The mapped header, too.
    // SAFETY: the headers are mapped.
    let mapped = unsafe {
        let nt = ((base + 0x3c) as *const u32).read_unaligned() as usize;
        ((base + nt + 8) as *const u32).read_unaligned()
    };
    if mapped != TIMESTAMP {
        bail!("the mapped header's timestamp is {mapped}, not {TIMESTAMP}");
    }
    let size = info.size_of_image as usize;
    let (site, expected): (usize, &[u8]) = if downtown || presence || asi || flight {
        (SCRIPT_INTERPRET, &SCRIPT_INTERPRET_HEAD)
    } else {
        (SCRIPT_CALL, &SCRIPT_CALL_HEAD)
    };
    if [site + expected.len(), FRAME_NUMBER + 4, PLAYER_PED + 8]
        .iter()
        .any(|&end| end > size)
    {
        bail!("the image is too small for the hook's offsets");
    }
    // SAFETY: inside the mapped image.
    let head = unsafe { std::slice::from_raw_parts((base + site) as *const u8, expected.len()) };
    if head != expected {
        bail!("script entry (+{site:#x}) starts {head:02x?}, not {expected:02x?}");
    }
    let section = |name: &str| info.sections.iter().find(|s| s.name == name);
    let (Some(text), Some(pdata)) = (section(".text"), section(".pdata")) else {
        bail!("no .text or .pdata section");
    };
    let text_range = text.rva as usize..(text.rva + text.virtual_size) as usize;
    let start = std::time::Instant::now();
    // SAFETY: the image is mapped from its base to the end of `.text`.
    let bytes = unsafe { std::slice::from_raw_parts(base as *const u8, text_range.end) };
    let checking_view = crate::route::checking_view();
    let startup = downtown || flight || checking_view || route_startup;
    let player = presence && rico::enabled();
    let seat = presence && crate::vehicle_seat::wanted();
    let player_camera = |native| player && matches!(native, Native::IsGameplayCamRendering | Native::IsCutscenePlaying);
    let active = NATIVES
        .iter()
        .chain(
            DOWNTOWN_NATIVES
                .iter()
                .take(if route_natives { DOWNTOWN_NATIVES.len() } else { 0 }),
        )
        .chain(FLIGHT_NATIVES.iter().take(if flight { FLIGHT_NATIVES.len() } else { 0 }))
        .chain(LOADING_NATIVES.iter().filter(|_| startup))
        .chain(STARTUP_NATIVES.iter().filter(|n| startup || player_camera(n.0)))
        .chain(CAMERA_NATIVES.iter().filter(|_| camera || flight || checking_view))
        .chain(DRIVING_NATIVES.iter().filter(|n| flight || (seat && matches!(n.0, Native::SeatOccupant))))
        .chain(WORLD_NATIVES.iter().take(if route_natives { WORLD_NATIVES.len() } else { 0 }));
    let extra_menu = MENU_NATIVES.iter().filter(|native| {
        ((presence || flight) && matches!(native.0, Native::GetEntityModel))
            || ((flight || checking_view) && matches!(native.0, Native::GetHeading))
            || (flight && matches!(native.0, Native::GetWantedLevel | Native::ClearWantedLevel | Native::IsPedJumping | Native::GetWeather | Native::SetEntityVelocity | Native::SetEntityAngularVelocity | Native::SetVehicleForwardSpeed | Native::SetPedCanRagdoll))
    });
    let active = active.chain(extra_menu)
        .chain(RICO_NATIVES.iter().take(if seat { RICO_NATIVES.len() } else { 0 }));
    let required = active.clone().count();
    let reads = LOADING_NATIVES
        .iter()
        .chain(&STARTUP_NATIVES)
        .filter(|native| phases && !startup && !player_camera(native.0) && PHASE_NATIVES.contains(&native.0));
    let active = active
        .chain(reads)
        .chain(VIEW_PHASE_NATIVES.iter().filter(|_| flight));
    let ids: Vec<u64> = active.clone().map(|n| n.2).collect();
    let title_functions = functions(base, pdata);
    let found = find_handlers(bytes, text_range.clone(), &title_functions, &ids);
    let mut handlers = [0; TOTAL_NATIVES];
    let mut refused = Vec::new();
    let mut unread = Vec::new();
    for (index, (&(native, name, _, expected), found)) in active.zip(found).enumerate() {
        let missing = if index < required { &mut refused } else { &mut unread };
        match found {
            Ok(at) if at == expected => handlers[native as usize] = base + at,
            _ if native == Native::IsCamRendering => {
                tracing::warn!("camera flight: IS_CAM_RENDERING did not match");
            }
            Ok(at) => missing.push(format!(
                "{name} found at +{at:#x}, 1.0.2.1 has it at +{expected:#x}"
            )),
            Err(why) => missing.push(format!("{name}: {why}")),
        }
    }
    if !refused.is_empty() {
        bail!("natives not found as expected: {}", refused.join("; "));
    }
    if !unread.is_empty() {
        tracing::warn!(
            "performance capture: no loading or cutscene phases: natives not found as expected: {}",
            unread.join("; ")
        );
    }
    let phases = phases && unread.is_empty();
    let probe = probe.and_then(|probe| {
        if !flight || !geometry_probe::matches_candidate_build(bytes, &text_range, info) {
            tracing::warn!("geometry probe: the flight or candidate build signature did not match");
            return None;
        }
        let candidate_ids = CANDIDATES.map(|(_, _, id, _)| id);
        let found = find_handlers(bytes, text_range.clone(), &title_functions, &candidate_ids);
        if !CANDIDATES
            .iter()
            .zip(&found)
            .all(|((_, _, _, expected), found)| found.as_ref() == Ok(expected))
        {
            tracing::warn!("geometry probe: the candidate handler registrations did not match: {found:?}");
            return None;
        }
        // SAFETY: this fingerprinted image is still in startup and the title cannot enter the sites.
        if let Err(error) = unsafe { geometry_probe::install_traces(base, bytes) } {
            tracing::warn!("geometry probe: could not install candidate traces: {error:#}");
            return None;
        }
        for (native, _, _, at) in CANDIDATES {
            handlers[native as usize] = base + at;
        }
        Some(std::sync::Mutex::new(probe))
    });
    if downtown || asi || flight {
        for (rva, expected) in [
            (
                crate::route::downtown::PIN,
                [
                    0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x38,
                ],
            ),
            (
                crate::route::downtown::UNPIN,
                [
                    0x41, 0x57, 0x41, 0x56, 0x41, 0x54, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28,
                ],
            ),
        ] {
            if !text_range.contains(&rva)
                || bytes.get(rva..rva + expected.len()) != Some(&expected)
                || title_functions
                    .binary_search_by_key(&(rva as u32), |&(begin, _)| begin)
                    .is_err()
            {
                bail!("vehicle helper +{rva:#x} is not the expected function");
            }
        }
    }
    if presence
        && (!text_range.contains(&THIS_SCRIPT)
            || bytes.get(THIS_SCRIPT..THIS_SCRIPT + THIS_SCRIPT_HEAD.len())
                != Some(&THIS_SCRIPT_HEAD))
    {
        bail!("the current script's id (+{THIS_SCRIPT:#x}) is not the code 1.0.2.1 has there");
    }
    let mismatch = |&(_, rva, expected): &(&str, usize, &[u8])| {
        !text_range.contains(&rva) || bytes.get(rva..rva + expected.len()) != Some(expected)
    };
    let bad_lock = SCRIPT_LOCK_SITES.into_iter().find(mismatch);
    let script_lock = bad_lock.is_none() && SCRIPT_LOCK + 32 <= size;
    if flight {
        if let Some((name, rva, _)) = bad_lock.or_else(|| crate::route::flight::SITES.into_iter().find(mismatch)) {
            bail!("camera flight: {name} (+{rva:#x}) is not the code 1.0.2.1 has there");
        }
        if !script_lock {
            bail!("camera flight: script lock (+{SCRIPT_LOCK:#x}) outside the title image");
        }
        // SAFETY: the caller's promise; StopRendering's bytes were compared just above.
        unsafe { crate::route::flight::install_guard(base) }
            .map_err(|e| anyhow::anyhow!("camera flight: the guard on StopRendering: {e}"))?;
        if handlers[Native::IsCamRendering as usize] != 0 {
            // SAFETY: title threads have not started and the hook verifies its own call bytes.
            if let Err(why) = unsafe { crate::route::view_phase::install(base, bytes) } {
                tracing::warn!(%why, "camera flight: view-phase sampling unavailable");
            }
        }
    }
    tracing::info!(
        "script hook: {} natives found by their ids in {} ms",
        ids.len(),
        start.elapsed().as_millis()
    );
    let sites: [(usize, &[u8]); 5] = [
        (SCRIPT_CALL, &SCRIPT_CALL_HEAD),
        (INTERPRET_CALL, &INTERPRET_CALL_BYTES),
        (SCRIPT_RUN, &SCRIPT_RUN_HEAD),
        (SCRIPT_RUN_CALL, &SCRIPT_RUN_CALL_BYTES),
        (ENGINE_CALL, &ENGINE_CALL_BYTES),
    ];
    let known = sites
        .iter()
        .all(|&(at, code)| bytes.get(at..at + code.len()) == Some(code));
    if !known {
        tracing::warn!("script hook: a tick may land in a script the engine calls from its own jobs, instructions differ");
    }
    let run_caller = known.then_some(if site == SCRIPT_CALL {
        CALL_TO_RUN_CALLER
    } else {
        INTERPRET_TO_RUN_CALLER
    });
    let tick = script_tick as extern "win64" fn(usize, usize) as usize;
    // SAFETY: the exact moved prologue was compared above; the frame number is in `.data`.
    let stub =
        unsafe { Stub::build_with_head(base + site, base + FRAME_NUMBER, tick, expected.len())? };
    let at = stub.entry();
    if held {
        if !phases {
            stub.hold();
        }
        HELD.store(true, Ordering::Release);
    }
    let hook = HOOK.get_or_init(|| Hook {
        base,
        size,
        script_lock,
        run_caller,
        stub,
        handlers,
        downtown,
        presence,
        asi,
        flight,
        camera,
        holdable: held,
        phases,
        probe,
    });
    // SAFETY: no title thread runs yet (the caller's promise).
    unsafe { hook.stub.patch()? };
    tracing::info!(held, phases, "script hook: installed at title+{site:#x} (stub at {at:#x})");
    watch(base);
    Ok(())
}

/// Reuse the benchmark/menu hook if present, including one parked between runs.
///
/// # Safety
/// The title image is mapped and no title thread has started.
pub(crate) unsafe fn ensure_mod_tick(base: usize, info: &pengvin_pe::ImageInfo) -> Result<()> {
    if HOOK.get().is_none() {
        // SAFETY: caller's contract.
        unsafe {
            install(
                base,
                info,
                Modes {
                    downtown: false,
                    route_startup: false,
                    route_natives: true,
                    presence: false,
                    asi: true,
                    flight: false,
                    camera: false,
                    held: false,
                    phases: pengvin_core::diagnostics::perf::title::on(),
                },
                None,
            )?;
        }
    }
    release_held();
    Ok(())
}

pub(crate) fn known_natives() -> impl Iterator<Item = (&'static str, u64, usize)> {
    NATIVES
        .iter()
        .chain(&DOWNTOWN_NATIVES)
        .chain(&MENU_NATIVES)
        .chain(&FLIGHT_NATIVES)
        .chain(&VIEW_PHASE_NATIVES)
        .chain(&LOADING_NATIVES)
        .chain(&STARTUP_NATIVES)
        .chain(&CAMERA_NATIVES)
        .chain(&RICO_NATIVES)
        .map(|&(_, name, hash, rva)| (name, hash, rva))
        .chain([
            ("GET_PLAYER_INDEX", 0x26A8_372B_B81C_7A4F, 0x450_1320),
            ("IS_PLAYER_CONTROL_ON", 0xBF30_72E0_CFFA_E89E, 0x450_3000),
        ])
}

/// Faults allowed on the same native hash before it is automatically quarantined.
pub const NATIVE_FAULT_CUTOFF: u32 = 3;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeFault {
    /// The native handler raised a synchronous fault signal (`SIGSEGV`/`SIGBUS`/`SIGILL`/`SIGFPE`).
    Signal(u32),
    /// The native hash reached [`NATIVE_FAULT_CUTOFF`] faults and is quarantined for the session.
    Quarantined,
}

/// Tracks per-native fault counts and quarantines hashes that repeatedly fault.
#[derive(Default)]
pub struct NativeFaultTracker {
    counts: std::sync::Mutex<std::collections::HashMap<u64, u32>>,
}

impl NativeFaultTracker {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn fault_count(&self, hash: u64) -> u32 {
        self.counts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&hash)
            .copied()
            .unwrap_or(0)
    }

    pub fn is_quarantined(&self, hash: u64) -> bool {
        hash != 0 && self.fault_count(hash) >= NATIVE_FAULT_CUTOFF
    }

    /// Records a fault on `hash`, returning `(new_count, newly_quarantined)`.
    pub fn record_fault(&self, hash: u64) -> (u32, bool) {
        if hash == 0 {
            return (0, false);
        }
        let mut counts = self.counts.lock().unwrap_or_else(|e| e.into_inner());
        let entry = counts.entry(hash).or_insert(0);
        *entry = entry.saturating_add(1);
        let count = *entry;
        (count, count == NATIVE_FAULT_CUTOFF)
    }
}

static NATIVE_FAULTS: OnceLock<NativeFaultTracker> = OnceLock::new();

fn native_faults() -> &'static NativeFaultTracker {
    NATIVE_FAULTS.get_or_init(NativeFaultTracker::new)
}

pub fn is_native_quarantined(hash: u64) -> bool {
    native_faults().is_quarantined(hash)
}

pub(crate) const LOCK_ENTER: usize = 0x4b40;
pub(crate) const LOCK_LEAVE: usize = 0x4d9_dab0;
pub(crate) const SCRIPT_LOCK: usize = 0xaad_44e0;
const THREAD_LOCK_ID: usize = 0x1454;
const LOCK_DEPTH: usize = 0x10;
const SCRIPT_LOCK_SITES: [(&str, usize, &[u8]); 3] = [
    (
        "Lock_Enter",
        LOCK_ENTER,
        &[
            0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28, 0x8b, 0x69,
            0x1c, 0x48, 0x8b, 0x19, 0x65, 0x48, 0x8b, 0x04, 0x25, 0x58,
        ],
    ),
    (
        "Lock_Leave",
        LOCK_LEAVE,
        &[
            0x48, 0x8b, 0x01, 0xff, 0x49, 0x10, 0x75, 0x2a, 0x49, 0xb8, 0x00, 0x00, 0x00, 0x00,
            0xff, 0xff, 0xff, 0xff, 0x44, 0x8d, 0x48, 0xff, 0x48, 0x89,
        ],
    ),
    (
        "the script lock's lea in SET_CAM_ACTIVE",
        0x3cd_64af,
        &[0x48, 0x8d, 0x3d, 0x2a, 0xe0, 0xdf, 0x06],
    ),
];

struct ScriptLock {
    base: usize,
    tls: usize,
}

impl ScriptLock {
    fn current() -> Option<Self> {
        let hook = HOOK.get().filter(|hook| hook.script_lock)?;
        let tls = pengvin_loader::title_read::title_tls_block();
        (tls != 0).then_some(Self { base: hook.base, tls })
    }

    fn depth(&self) -> u32 {
        let lock = self.base + SCRIPT_LOCK;
        let id = unsafe { ((self.tls + THREAD_LOCK_ID) as *const u32).read() };
        let state = unsafe { AtomicUsize::from_ptr(lock as *mut usize) }.load(Ordering::Acquire);
        if id == u32::MAX || (state >> 32) as u32 != id {
            return 0;
        }
        unsafe { ((lock + LOCK_DEPTH) as *const u32).read() }
    }

    fn restore(&self, before: u32) -> u32 {
        let held = self.depth().saturating_sub(before);
        let args = [(self.base + SCRIPT_LOCK) as u64, 0, 0, 0, 0, 0, 0, 0];
        for done in 0..held {
            if let Err(fault) = unsafe { crate::mods::guard::call_title(self.base + LOCK_LEAVE, &args) } {
                tracing::error!(signal = fault.sig, done, before, "script hook: failed to restore the script lock");
                return done;
            }
        }
        held
    }
}

static TICKS_LEFT_LOCKED: AtomicU32 = AtomicU32::new(0);

pub(crate) struct ScriptLockMark {
    lock: ScriptLock,
    depth: u32,
}

impl ScriptLockMark {
    pub(crate) fn take() -> Option<Self> {
        let lock = ScriptLock::current()?;
        let depth = lock.depth();
        Some(Self { lock, depth })
    }

    pub(crate) fn restore(&self) -> u32 {
        self.lock.restore(self.depth)
    }
}

unsafe fn invoke_native_16_guarded(
    address: usize,
    arguments: &[u64],
) -> std::result::Result<[u64; 16], pengvin_loader::title_read::GuardedFault> {
    #[repr(align(32))]
    struct Scratch<const N: usize>([u64; N]);
    let mut args = Scratch([0; 32]);
    args.0[..arguments.len()].copy_from_slice(arguments);
    // Some handlers write full vector or structure results past the four ABI cells.
    let mut ret = Scratch([0; 16]);
    let mut context = Context {
        args: args.0.as_mut_ptr(),
        ret: ret.0.as_mut_ptr(),
        argc: arguments.len() as i32,
        retc: 4,
    };
    let call_args = [&raw mut context as u64, 0, 0, 0, 0, 0, 0, 0];
    // SAFETY: caller guarantees `address` is a verified Win64 native handler taking `*mut Context`
    // in `rcx`; `call_title_guarded` recovers from synchronous hardware faults cleanly.
    unsafe { call_title_guarded(address, &call_args) }?;
    Ok(ret.0)
}

pub(crate) unsafe fn call_title_guarded(
    address: usize,
    args: &[u64; 8],
) -> std::result::Result<u64, pengvin_loader::title_read::GuardedFault> {
    let mark = ScriptLockMark::take();
    let returned = unsafe { crate::mods::guard::call_title(address, args) };
    if returned.is_err()
        && let Some(mark) = mark
    {
        let released = mark.restore();
        if released > 0 {
            tracing::warn!(
                released,
                before = mark.depth,
                called = format_args!("+{:#x}", address.wrapping_sub(mark.lock.base)),
                "script hook: restored script lock after a fault in a title function"
            );
        }
    }
    returned
}

unsafe fn mod_call_16_guarded_with(
    tracker: &NativeFaultTracker,
    hash: u64,
    address: usize,
    arguments: &[u64],
) -> std::result::Result<[u64; 16], NativeFault> {
    if tracker.is_quarantined(hash) {
        return Err(NativeFault::Quarantined);
    }
    // SAFETY: forwarded under caller's contract.
    match unsafe { invoke_native_16_guarded(address, arguments) } {
        Ok(ret) => Ok(ret),
        Err(fault) => {
            let (count, newly_quarantined) = tracker.record_fault(hash);
            // Where it faulted, and what was at the address it touched.
            let at = pengvin_loader::crash::locate(fault.rip as usize);
            let touched = format!("{:#x} ({})", fault.addr, pengvin_loader::crash::memory_at(fault.addr as usize));
            if newly_quarantined {
                tracing::error!(
                    hash = format_args!("{hash:#018x}"),
                    sig = fault.sig,
                    at,
                    touched,
                    faults = count,
                    "script hook: native quarantined after repeated faults"
                );
            } else {
                tracing::warn!(
                    hash = format_args!("{hash:#018x}"),
                    sig = fault.sig,
                    at,
                    touched,
                    faults = count,
                    "script hook: native call faulted and was recovered"
                );
            }
            Err(NativeFault::Signal(fault.sig))
        }
    }
}

/// Fault-guarded 16-cell native call with per-hash quarantine after [`NATIVE_FAULT_CUTOFF`] faults.
///
/// # Safety
/// `address` is a verified native handler matching `arguments`, invoked with a live script context.
pub unsafe fn mod_call_16_guarded(
    hash: u64,
    address: usize,
    arguments: &[u64],
) -> std::result::Result<[u64; 16], NativeFault> {
    // SAFETY: forwarded under the caller's contract against the session fault tracker.
    unsafe { mod_call_16_guarded_with(native_faults(), hash, address, arguments) }
}

/// Fault-guarded 4-cell native call with per-hash quarantine after [`NATIVE_FAULT_CUTOFF`] faults.
///
/// # Safety
/// `address` is a verified native handler matching `arguments`, invoked with a live script context.
pub unsafe fn mod_call_guarded(
    hash: u64,
    address: usize,
    arguments: &[u64],
) -> std::result::Result<[u64; 4], NativeFault> {
    // SAFETY: forwarded under the caller's contract.
    let ret = unsafe { mod_call_16_guarded(hash, address, arguments)? };
    Ok(std::array::from_fn(|i| ret[i]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::arch::x86_64::{__m128i, _mm_set_epi64x, _mm_storeu_si128};

    static TICKS: AtomicU32 = AtomicU32::new(0);
    static TICK_ARG: AtomicUsize = AtomicUsize::new(0);
    static IN_STUB: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
    static UNWOUND: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];

    /// Rust's frames have no Windows unwind data, so the walk starts at the stub's.
    #[unsafe(naked)]
    extern "win64" fn noting_tick(_thread: usize) {
        std::arch::naked_asm!(
            "mov rax, [rsp]",
            "mov [rip + {at}], rax",
            "lea rax, [rsp + 8]",
            "mov [rip + {at} + 8], rax",
            "jmp {tick}",
            at = sym IN_STUB,
            tick = sym test_tick,
        )
    }

    extern "win64" fn test_tick(thread: usize) {
        TICKS.fetch_add(1, Ordering::SeqCst);
        TICK_ARG.store(thread, Ordering::SeqCst);
        let rip = IN_STUB[0].load(Ordering::SeqCst);
        let rsp = IN_STUB[1].load(Ordering::SeqCst);
        let unwound = pengvin_loader::caller(rip, rsp).unwrap_or_default();
        UNWOUND[0].store(unwound[0], Ordering::SeqCst);
        UNWOUND[1].store(unwound[1], Ordering::SeqCst);
        // SAFETY: only volatile registers are written, all declared.
        unsafe {
            std::arch::asm!(
                "mov rax, -1", "mov rcx, -1", "mov rdx, -1", "mov r8, -1", "mov r9, -1", "mov r10, -1", "mov r11, -1",
                "pcmpeqd xmm0, xmm0", "pcmpeqd xmm1, xmm1", "pcmpeqd xmm2, xmm2", "pcmpeqd xmm3, xmm3", "pcmpeqd xmm4, xmm4", "pcmpeqd xmm5, xmm5",
                "cmp rax, rax",
                out("rax") _, out("rcx") _, out("rdx") _, out("r8") _, out("r9") _, out("r10") _, out("r11") _,
                out("xmm0") _, out("xmm1") _, out("xmm2") _, out("xmm3") _, out("xmm4") _, out("xmm5") _,
            );
        }
    }

    #[test]
    fn the_stub_keeps_registers_and_unwinds_to_the_caller() {
        let mut f = SCRIPT_CALL_HEAD.to_vec();
        f.extend([
            0x49, 0x89, 0x09, 0x49, 0x89, 0x51, 0x08, 0x4D, 0x89, 0x41, 0x10,
        ]);
        f.extend([
            0x48, 0x8B, 0x84, 0x24, 0x90, 0, 0, 0, 0x49, 0x89, 0x41, 0x18,
        ]);
        f.extend([
            0x48, 0x8B, 0x84, 0x24, 0x98, 0, 0, 0, 0x49, 0x89, 0x41, 0x20,
        ]);
        for (n, modrm) in [0x41u8, 0x49, 0x51, 0x59, 0x61, 0x69]
            .into_iter()
            .enumerate()
        {
            f.extend([0x41, 0x0F, 0x11, modrm, 0x28 + 0x10 * n as u8]);
        }
        f.extend([
            0x4D, 0x89, 0x91, 0x88, 0, 0, 0, 0x4D, 0x89, 0x99, 0x90, 0, 0, 0,
        ]);
        f.extend([
            0x48, 0x83, 0xC4, 0x30, 0x5B, 0x5D, 0x5F, 0x5E, 0x41, 0x5C, 0x41, 0x5E, 0x41, 0x5F,
            0xC3,
        ]);
        let target = pengvin_linux::mem::code(&f).unwrap().as_ptr() as usize;
        let frame = Box::leak(Box::new(AtomicU32::new(7)));
        // SAFETY: the function's first 14 bytes are the prologue; the cell lives forever.
        let stub = unsafe {
            Stub::build_with_head(
                target,
                frame.as_ptr() as usize,
                noting_tick as extern "win64" fn(usize) as usize,
                SCRIPT_CALL_HEAD.len(),
            )
            .unwrap()
        };
        // SAFETY: nothing runs the function meanwhile.
        unsafe { stub.patch().unwrap() };

        let call = |out: &mut [u64; 0x98 / 8], record: &mut [usize; 2]| {
            let regs: [u64; 6] = [0x1111, 0x2222, 0x3333, 0x5555, 0x6666, 0xAAAA];
            // SAFETY: SSE2 is x86-64's baseline.
            let x: [__m128i; 6] = std::array::from_fn(|n| unsafe {
                _mm_set_epi64x(0x100 + n as i64, 0x200 + n as i64)
            });
            // SAFETY: calls the hooked function with the win64 convention: four registers, two
            // stack arguments above the 32 bytes of home space; everything volatile clobbered.
            unsafe {
                std::arch::asm!(
                    "sub rsp, 0x30",
                    "mov [rsp+0x20], rdi",
                    "mov [rsp+0x28], r13",
                    "mov [rsi], rsp",
                    "lea rax, [rip + 2f]",
                    "mov [rsi+8], rax",
                    "call r12",
                    "2:",
                    "add rsp, 0x30",
                    in("r12") target, in("rsi") record.as_mut_ptr(), in("rdi") regs[3], in("r13") regs[4],
                    in("rcx") regs[0], in("rdx") regs[1], in("r8") regs[2], in("r9") out.as_mut_ptr(),
                    in("r10") regs[5], in("r11") regs[5] + 1,
                    in("xmm0") x[0], in("xmm1") x[1], in("xmm2") x[2], in("xmm3") x[3], in("xmm4") x[4], in("xmm5") x[5],
                    clobber_abi("win64"),
                );
            }
            assert_eq!(out[..5], regs[..5]);
            for (n, x) in x.iter().enumerate() {
                let mut want = [0u64; 2];
                // SAFETY: a 16-byte store into our array.
                unsafe { _mm_storeu_si128(want.as_mut_ptr().cast(), *x) };
                assert_eq!(out[5 + 2 * n..7 + 2 * n], want, "xmm{n}");
            }
            assert_eq!(out[0x88 / 8..], [regs[5], regs[5] + 1], "r10, r11");
        };
        let mut out = [0u64; 0x98 / 8];
        let mut record = [0usize; 2];
        call(&mut out, &mut record);
        assert_eq!(TICKS.load(Ordering::SeqCst), 1, "a new frame: one tick");
        assert_eq!(
            TICK_ARG.load(Ordering::SeqCst),
            0x1111,
            "the tick has the call's rcx"
        );
        assert_eq!(
            UNWOUND[0].load(Ordering::SeqCst),
            record[0],
            "unwound to the caller's stack pointer"
        );
        assert_eq!(
            UNWOUND[1].load(Ordering::SeqCst),
            record[1],
            "unwound to the caller's return address"
        );
        stub.last_frame().store(7, Ordering::SeqCst);
        call(&mut out, &mut record);
        assert_eq!(TICKS.load(Ordering::SeqCst), 1, "the same frame: no tick");
        frame.store(8, Ordering::SeqCst);
        call(&mut out, &mut record);
        assert_eq!(TICKS.load(Ordering::SeqCst), 2, "the next frame: a tick");
        stub.hold();
        frame.store(9, Ordering::SeqCst);
        call(&mut out, &mut record);
        assert_eq!(TICKS.load(Ordering::SeqCst), 2, "held: no more ticks");
    }
}
