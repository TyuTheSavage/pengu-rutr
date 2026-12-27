//! The title's graphics settings one by one (`[graphics]`), written over whichever console graphics preset it loads.
//!
//! Every console preset in presets.zmt is a set of values for the members of `fwGraphicsSettings` and
//! `fwAdvancedGraphicsSettings` (hair quality, reflection quality, RT local shadows, LOD scale, ...). Each of those
//! members is a setting here, named after its parser member and titled with the label of the title's own PC menu
//! text where it has one; a setting left unset keeps the preset's value. `graphics.preset` picks the preset itself
//! (the console's, or the PS5 Pro one: [`crate::console_preset`]).
//!
//! `CSystemSettings_ApplyNamedPreset` (+0x1d704f0) looks up the named preset and calls
//! `parManager_DeserializeNode` (+0x4079490) at +0x1d706aa with r9 = the settings container (`CSettingsData`) it
//! fills. That call is retargeted to [`deserialized`], which runs the original and, when it returned true, writes the
//! set values into the container. They land before `CSystemSettings_Apply` reads them, as the preset's own values
//! would.
//!
//! Every written member is checked against the title's own parser metadata before the hook goes in: the descriptor
//! of the structure holding it (name hash and size), its offset in the descriptor's member-offset table, and the
//! member record's name hash (case-sensitive one-at-a-time hash of the member name) and type byte. One mismatch and
//! nothing is installed. The member list was read from those tables; names and the menu labels come from Hufflez's
//! Linux build (THIRD-PARTY.md).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::resolution::{Site, matches};

/// `CSettingsData` + 0x450: `CSystemSettings`; its `graphics` (`fwGraphicsSettings`) at +0x10 and
/// `advancedGraphics` (`fwAdvancedGraphicsSettings`) at +0x90.
pub const SYSTEM: usize = 0x450;
pub const GRAPHICS: usize = SYSTEM + 0x10;
pub const ADVANCED: usize = SYSTEM + 0x90;

/// The graphics preset the title loads: one of the console presets in presets.zmt.
///
/// Series X and PS5 hold the same graphics values (only `videoCardDescription` differs); the file's fifth preset,
/// SafeMode (0x7C3F7B63), is not offered.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Preset {
    /// Series S, with less than any console draws, for the graphics of a handheld's processor.
    Handheld,
    SeriesS,
    #[default]
    SeriesX,
    Ps5,
    /// Ultra BVH, RT sun and RT local light shadows; pool 2 and the RT pool are sized for it.
    Ps5Pro,
}

pengvin_core::choices!(Preset {
    Preset::Handheld => "Handheld",
    Preset::SeriesS => "Xbox Series S",
    Preset::SeriesX => "Xbox Series X",
    Preset::Ps5 => "PS5",
    Preset::Ps5Pro => "PS5 Pro",
});

impl Preset {
    /// The preset's key in presets.zmt.
    pub fn key(self) -> u32 {
        use crate::console_preset as key;
        match self {
            Preset::Handheld | Preset::SeriesS => key::SERIES_S,
            Preset::SeriesX => key::SERIES_X,
            Preset::Ps5 => key::PS5,
            Preset::Ps5Pro => key::PS5_PRO,
        }
    }
}

/// The game's quality enum (`fwGraphicsQuality`, parser enum 0xaae5818c).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
#[repr(i32)]
pub enum Quality {
    Low = 0,
    Medium = 1,
    High = 2,
    Ultra = 3,
}

pengvin_core::choices!(Quality {
    Quality::Low => "Low",
    Quality::Medium => "Medium",
    Quality::High => "High",
    Quality::Ultra => "Ultra",
});

/// A parser member's value and its parser type byte.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Value {
    /// Type 0x0e: an enum, 32 bits.
    Quality(i32),
    /// Type 0x05: a signed 32-bit integer.
    Int(i32),
    /// Type 0x00: a bool, one byte.
    Bool(bool),
    /// Type 0x07: a float.
    Float(f32),
}

impl Value {
    pub fn parser_type(self) -> u8 {
        match self {
            Value::Quality(_) => 0x0e,
            Value::Int(_) => 0x05,
            Value::Bool(_) => 0x00,
            Value::Float(_) => 0x07,
        }
    }

    fn bytes(self) -> Vec<u8> {
        match self {
            Value::Quality(v) | Value::Int(v) => v.to_le_bytes().to_vec(),
            Value::Bool(v) => vec![u8::from(v)],
            Value::Float(v) => v.to_le_bytes().to_vec(),
        }
    }
}

/// A setting's value as the parser member's.
pub trait Member: Copy {
    fn value(self) -> Value;

    fn valid(self) -> bool { true }
}

impl Member for Quality {
    fn value(self) -> Value {
        Value::Quality(self as i32)
    }
}

impl Member for bool {
    fn value(self) -> Value {
        Value::Bool(self)
    }
}

impl Member for f32 {
    fn valid(self) -> bool { self.is_finite() }

    fn value(self) -> Value {
        Value::Float(self)
    }
}

impl Member for u32 {
    fn valid(self) -> bool { i32::try_from(self).is_ok() }

    fn value(self) -> Value {
        Value::Int(self.min(i32::MAX as u32) as i32)
    }
}

/// A switch's value in the `graphics!` table, named as the UIs label it.
#[derive(Clone, Copy)]
enum Switch {
    Off,
    On,
}

/// A value in the `graphics!` table as its member holds it: a switch is a bool, everything else is itself.
trait PresetValue<T> {
    fn value(self) -> T;
}

impl<T> PresetValue<T> for T {
    fn value(self) -> T {
        self
    }
}

impl PresetValue<bool> for Switch {
    fn value(self) -> bool {
        matches!(self, Switch::On)
    }
}

/// Whether a configured override pushes GPU pool 2 / RT memory usage above a console preset.
trait ExceedsPreset: Copy {
    fn exceeds_preset(self, preset: Self) -> bool;
}

impl ExceedsPreset for Quality {
    fn exceeds_preset(self, preset: Self) -> bool {
        (self as i32) > (preset as i32)
    }
}

impl ExceedsPreset for bool {
    fn exceeds_preset(self, _preset: Self) -> bool {
        false
    }
}

impl ExceedsPreset for f32 {
    fn exceeds_preset(self, _preset: Self) -> bool {
        false
    }
}

impl ExceedsPreset for u32 {
    fn exceeds_preset(self, _preset: Self) -> bool {
        false
    }
}

/// A member's help: its description, then what the title holds after loading each preset, set by it or not.
/// The structure a member lives in, as the title's parser describes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Structure {
    /// Offset of the structure inside the settings container.
    pub in_container: usize,
    /// RVA of its parser descriptor: name hash at +0x10, size at +0x14, member offsets as u16 at +0x1e + 4 * index.
    pub descriptor: usize,
    pub name_hash: u32,
    pub size: u32,
}

pub const FW_GRAPHICS: Structure = Structure { in_container: GRAPHICS, descriptor: 0x6c3_7010, name_hash: 0x299f_3ebe, size: 0x80 };
pub const FW_ADVANCED: Structure = Structure { in_container: ADVANCED, descriptor: 0x6c3_8580, name_hash: 0x66dc_3753, size: 0x148 };

/// One written member: where its parser record and offset-table entry sit, and the value written.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Field {
    pub name: &'static str,
    pub of: Structure,
    /// Index in the descriptor's member-offset table.
    pub index: usize,
    /// Offset inside the structure.
    pub at: usize,
    /// RVA of the member's parser record (name hash, then the type byte).
    pub record: usize,
    pub value: Value,
}

impl Field {
    /// Offset inside the settings container.
    pub fn in_container(&self) -> usize {
        self.of.in_container + self.at
    }
}

/// Anti-aliasing belongs to the display settings. The title compares this word at
/// +0x2244948 when deciding whether a settings change needs a renderer restart.
pub const TAA_OFFSET: usize = GRAPHICS + 0x6c;

pub fn taa(mode: i32) -> Field {
    Field {
        name: "taa",
        of: FW_GRAPHICS,
        index: 22,
        at: TAA_OFFSET - GRAPHICS,
        record: 0x6c36_f15,
        value: Value::Quality(mode),
    }
}

macro_rules! graphics {
    ($(
        $key:ident : $ty:ty = $name:literal, $of:ident, $index:literal, $at:literal, $record:literal,
        [$series_s:expr, $series_x:expr, $ps5:expr, $ps5_pro:expr], $title:literal, $help:literal;
    )*) => {
        pengvin_core::section! {
            pub struct Graphics / GraphicsLayer {
                #[title = "Graphics Preset"]
                #[help = "A preset replaces all graphics settings."]
                pub preset: Preset = Preset::SeriesX,
                $(
                    #[title = $title]
                    #[help = $help]
                    pub $key: Option<$ty> = None,
                )*
            }
        }

        /// Every member a setting of [`Graphics`] writes: (setting, parser member, structure, offset-table index,
        /// offset in the structure, RVA of the member record).
        pub const MEMBERS: &[(&str, &str, Structure, usize, usize, usize)] =
            &[$((stringify!($key), $name, $of, $index, $at, $record),)*];

        impl Graphics {
            /// Every member as the title holds it after loading `preset`.
            pub fn preset_values(preset: Preset) -> Graphics {
                use {Quality::{High, Low, Medium, Ultra}, Switch::{Off, On}};
                let column = match preset {
                    Preset::Handheld => return Self::handheld(),
                    Preset::SeriesS => 0,
                    Preset::SeriesX => 1,
                    Preset::Ps5 => 2,
                    Preset::Ps5Pro => 3,
                };
                Graphics {
                    $($key: Some(PresetValue::<$ty>::value([$series_s, $series_x, $ps5, $ps5_pro][column])),)*
                    ..Graphics::default()
                }
            }

            pub fn member_check(key: &str) -> Option<fn(&serde_json::Value) -> bool> {
                match key {
                    $(stringify!($key) => Some(|value| <$ty as serde::Deserialize>::deserialize(value).is_ok_and(Member::valid)),)*
                    _ => None,
                }
            }

            fn fill(&mut self, from: &Self) {
                $(self.$key = self.$key.or(from.$key);)*
            }

            pub fn validate(&self) -> Result<(), String> {
                $(
                    if self.$key.is_some_and(|value| !Member::valid(value)) {
                        return Err(concat!("graphics.", stringify!($key), ": value out of range").to_owned());
                    }
                )*
                Ok(())
            }

            /// Whether this graphics configuration needs larger Pool 2 and transient page budgets than
            /// the stock Series X preset (either `Preset::Ps5Pro` or overrides pushed above Series X).
            pub fn needs_larger_pools(&self) -> bool {
                use {Quality::{High, Low, Medium, Ultra}, Switch::{Off, On}};
                if self.preset == Preset::Ps5Pro {
                    return true;
                }
                if $(self.$key.is_some_and(|v| ExceedsPreset::exceeds_preset(v, PresetValue::<$ty>::value($series_x))) ||)* false {
                    return true;
                }
                self.rt_lod_light_shadows == Some(true)
                    || self.shadow_long_shadows == Some(true)
                    || self.tree_tessellation_enabled == Some(true)
                    || self.volumetrics_raymarch_resolution_unclamped == Some(true)
                    || self.water_reflection_res_x.is_some_and(|v| v > 512)
                    || self.water_reflection_res_y.is_some_and(|v| v > 256)
                    || self.vehicle_hd_count.is_some_and(|v| v > 2)
                    || self.lod_scale.is_some_and(|v| v > 1.0)
                    || self.grass_lod.is_some_and(|v| v > 1.0)
                    || self.world_height_shadow_quality.is_some_and(|v| v > 0.0)
                    || self.directional_screen_space_shadow_quality.is_some_and(|v| v > 0.0)
                    || self.vehicle_lod_bias.is_some_and(|v| v > 0.0)
            }

            /// Whether this graphics configuration exceeds the stock Series S preset (a higher console
            /// preset or overrides pushed above Series S).
            pub fn exceeds_series_s(&self) -> bool {
                use {Quality::{High, Low, Medium}, Switch::{Off, On}};
                if self.needs_larger_pools() || matches!(self.preset, Preset::SeriesX | Preset::Ps5) {
                    return true;
                }
                if $(self.$key.is_some_and(|v| ExceedsPreset::exceeds_preset(v, PresetValue::<$ty>::value($series_s))) ||)* false {
                    return true;
                }
                self.shadow_alpha_tinted_shadows == Some(true)
                    || self.decoration_resolution_shift == Some(0)
                    || self.grass_lod.is_some_and(|v| v > 0.8)
                    || self.vehicle_hd_count.is_some_and(|v| v > 0)
            }

            /// The members the set settings write, in the title's member order.
            pub fn fields(&self) -> Vec<Field> {
                let mut out = Vec::new();
                $(
                    if let Some(value) = self.$key {
                        out.push(Field {
                            name: $name,
                            of: $of,
                            index: $index,
                            at: $at,
                            record: $record,
                            value: Member::value(value),
                        });
                    }
                )*
                out
            }
        }
    };
}

// Read from the parser tables of game_scarlett_master.exe 1.0.2.1 (records in member order, enum records 0x37 bytes
// and the others 0x2c); names checked against presets.zmt's member names. The four values are what the title held
// after loading the Series S, Series X, PS5 and PS5 Pro preset, read back on the title. Left out: fsrQuality, taa and
// scalingMode (PengVIn's upscaler and render size own them), volumetricsQuality and waterQuality (every preset sets
// them to Custom, a value the settings here do not offer) and the members whose names are not known.
graphics! {
    ambient_lighting_quality: Quality = "ambientLightingQuality", FW_GRAPHICS, 8, 0x34, 0x6c36_c3f, [Medium, Medium, Medium, Medium], "Ambient Lighting Quality", "The quality of ambient lighting and ambient occlusion.";
    sun_shadow_quality: Quality = "directionalShadowQuality", FW_GRAPHICS, 11, 0x40, 0x6c36_cce, [Medium, Medium, Medium, Low], "Sun Shadow Quality", "Medium keeps Series X shadows, High extends fine detail farther, and Ultra sharpens it.";
    global_illumination_quality: Quality = "globalIlluminationQuality", FW_GRAPHICS, 13, 0x48, 0x6c36_d31, [Medium, Medium, Medium, High], "Global Illumination Quality", "The quality of indirect lighting, which turns off with Ray Tracing on Minimal or Custom without lighting.";
    hair_quality: Quality = "hairQuality", FW_GRAPHICS, 15, 0x50, 0x6c36_d94, [Medium, High, High, High], "Hair Quality", "The detail of hair rendering on characters.";
    lighting_quality: Quality = "lightingQuality", FW_GRAPHICS, 16, 0x54, 0x6c36_dcb, [Medium, Medium, Medium, Medium], "Lighting Quality", "The quality of direct lighting from light sources.";
    local_shadow_quality: Quality = "localShadowQuality", FW_GRAPHICS, 17, 0x58, 0x6c36_e02, [Low, High, High, Low], "Local Shadow Quality", "The resolution and detail of shadows cast by lamps, headlights and other local lights.";
    mirror_quality: Quality = "mirrorQuality", FW_GRAPHICS, 18, 0x5c, 0x6c36_e39, [High, High, High, High], "Mirror Quality", "The quality of reflections in mirrors.";
    particle_quality: Quality = "particleQuality", FW_GRAPHICS, 19, 0x60, 0x6c36_e70, [Medium, Medium, Medium, Medium], "Particle Quality", "The amount and detail of particle effects such as smoke, sparks and spray.";
    reflection_quality: Quality = "reflectionQuality", FW_GRAPHICS, 20, 0x64, 0x6c36_ea7, [Low, Low, Low, Low], "Reflection Quality", "The quality of reflections on wet roads, vehicles, glass and other shiny surfaces.";
    subsurface_scatter_quality: Quality = "subsurfaceScatterQuality", FW_GRAPHICS, 21, 0x68, 0x6c36_ede, [Medium, Medium, Medium, Medium], "Skin Quality", "The quality of light scattering beneath skin and other translucent surfaces.";
    tessellation: Quality = "tessellation", FW_GRAPHICS, 23, 0x70, 0x6c36_f4c, [Low, High, High, High], "Tessellation", "The amount of geometric detail added to terrain and water.";
    texture_quality: Quality = "textureQuality", FW_GRAPHICS, 24, 0x74, 0x6c36_f83, [Medium, High, High, High], "Texture Quality", "Higher settings load sharper textures and use more video memory.";
    alpha_transmission: Quality = "alphaTransmission", FW_ADVANCED, 0, 0x14, 0x6c37_687, [High, High, High, High], "Alpha Transmission Quality", "Low hides small see-through surfaces, like distant glass, sooner.";
    bvh_quality: Quality = "bvhQuality", FW_ADVANCED, 1, 0x18, 0x6c37_6be, [Low, High, High, Ultra], "Ray Tracing Scene Detail", "How much of the world is included in the scene that ray traced effects are traced against.";
    damage_models_enabled: bool = "damageModelsEnabled", FW_ADVANCED, 2, 0x1c, 0x6c37_6f5, [On, On, On, On], "Damage Models", "Damage effects from hits on characters and objects.";
    decal_quality: Quality = "decalQuality", FW_ADVANCED, 3, 0x20, 0x6c37_721, [High, High, High, High], "Decal Quality", "The detail of decals such as tire marks, bullet holes and stains.";
    decoration_resolution_shift: u32 = "decorationResolutionShift", FW_ADVANCED, 4, 0x24, 0x6c37_758, [1, 0, 0, 0], "Decoration Resolution Shift", "Probably: 1 halves the resolution of tattoos and similar decals.";
    deepsurface_quality: Quality = "deepsurfaceQuality", FW_ADVANCED, 5, 0x28, 0x6c37_784, [High, High, High, High], "Deformable Surface Quality", "The detail of surfaces that deform underfoot and under wheels, such as sand and mud.";
    directional_screen_space_shadow_quality: f32 = "directionalScreenSpaceShadowQuality", FW_ADVANCED, 6, 0x2c, 0x6c37_7bb, [0.0, 0.0, 0.0, 0.0], "Contact Shadows", "The quality of fine screen space shadows where objects meet the surfaces they rest on.";
    fur_display_quality: Quality = "furDisplayQuality", FW_ADVANCED, 8, 0x34, 0x6c37_813, [Medium, Medium, Medium, Medium], "Fur Quality", "The detail of fur rendering on animals and clothing.";
    grass_lod: f32 = "grassLod", FW_ADVANCED, 9, 0x38, 0x6c37_84a, [0.8, 1.0, 1.0, 1.0], "Grass Detail Distance", "How far out grass keeps its full detail.";
    hair_gpu_memory_budget: Quality = "hairGpuMemoryBudget", FW_ADVANCED, 10, 0x3c, 0x6c37_876, [Low, High, High, High], "Hair Memory Budget", "Probably: memory for hair detail.";
    hair_simulation_quality: Quality = "hairSimulationQuality", FW_ADVANCED, 11, 0x40, 0x6c37_8ad, [Low, High, High, High], "Hair Simulation Quality", "The detail of hair movement on characters.";
    lod_scale: f32 = "lodScale", FW_ADVANCED, 12, 0x44, 0x6c37_8e4, [1.0, 1.0, 1.0, 1.0], "Level of Detail", "How far buildings and objects keep their detailed models.";
    max_tex_upgrades_per_frame: u32 = "maxTexUpgradesPerFrame", FW_ADVANCED, 27, 0x80, 0x6c37_b78, [5, 5, 5, 5], "Texture Upgrades Per Frame", "Textures sharpened per frame. Higher fills in detail faster.";
    texture_streaming_quality: Quality = "textureStreamingQuality", FW_ADVANCED, 28, 0x84, 0x6c37_ba4, [Low, Medium, Medium, Medium], "Texture Streaming Quality", "How far away textures load at full detail.";
    motion_blur: bool = "motionBlur", FW_ADVANCED, 30, 0x8c, 0x6c37_c07, [On, On, On, On], "Motion Blur", "Blurs fast movement of the camera and of objects.";
    motion_blur_limit: f32 = "motionBlurLimit", FW_ADVANCED, 31, 0x90, 0x6c37_c33, [16.0, 16.0, 16.0, 16.0], "Motion Blur Limit", "Probably: the longest blur streak.";
    motion_blur_scale: f32 = "motionBlurScale", FW_ADVANCED, 32, 0x94, 0x6c37_c5f, [1.0, 1.0, 1.0, 1.5], "Motion Blur Strength", "How strong motion blur is.";
    particle_lighting_quality: Quality = "particleLightingQuality", FW_ADVANCED, 33, 0x98, 0x6c37_c8b, [Low, High, High, High], "Particle Lighting Quality", "The quality of lighting applied to particle effects.";
    pom_quality: Quality = "POMQuality", FW_ADVANCED, 36, 0xa4, 0x6c37_d30, [Medium, Medium, Medium, Medium], "Parallax Occlusion Quality", "The quality of parallax occlusion mapping, the depth effect on flat surfaces such as brick and cobbles.";
    rt_directional_shadows: Quality = "rtDirectionalShadows", FW_ADVANCED, 37, 0xa8, 0x6c37_d67, [Low, Low, Low, High], "Ray Traced Sun Shadows", "Quality of ray-traced sun shadows.";
    rt_local_shadows: Quality = "rtLocalShadows", FW_ADVANCED, 38, 0xac, 0x6c37_d9e, [Low, Low, Low, High], "Ray Traced Local Shadows", "Ray-traced shadows from lamps, headlights and other local lights. Low turns them off, and local lights cast ordinary shadow-map shadows.";
    rt_lod_light_shadows: bool = "rtLODLightShadows", FW_ADVANCED, 39, 0xb0, 0x6c37_dd5, [Off, Off, Off, On], "Ray Traced Distant Light Shadows", "Ray-traced shadows from distant lights.";
    rt_dynamic_shadows: bool = "rtDynamicShadows", FW_ADVANCED, 40, 0xb1, 0x6c37_e01, [On, On, On, On], "Ray Traced Dynamic Shadows", "Probably: ray-traced shadows from moving objects.";
    scattering_volume_quality: Quality = "scatteringVolumeQuality", FW_ADVANCED, 42, 0xb8, 0x6c37_e64, [Medium, Medium, Medium, Medium], "Sky Scattering Quality", "The detail of the volume the sky's light scattering is worked out in.";
    shadow_alpha_shadow_quality: Quality = "shadowAlphaShadowQuality", FW_ADVANCED, 43, 0xbc, 0x6c37_e9b, [Low, Medium, Medium, High], "Transparency Shadow Quality", "The quality of shadows cast by transparent surfaces and particles.";
    shadow_alpha_tinted_shadows: bool = "shadowAlphaTintedShadows", FW_ADVANCED, 44, 0xc0, 0x6c37_ed2, [Off, On, On, On], "Tinted Shadows", "Choose whether transparent surfaces such as colored glass tint the shadows they cast.";
    shadow_grass_shadows: Quality = "shadowGrassShadows", FW_ADVANCED, 45, 0xc4, 0x6c37_efe, [Low, Medium, Medium, Medium], "Grass Shadows", "The quality of shadows cast by grass.";
    shadow_long_shadows: bool = "shadowLongShadows", FW_ADVANCED, 46, 0xc8, 0x6c37_f35, [Off, Off, Off, Off], "Long Shadows", "Extends distant sun and moon shadows and keeps smaller objects visible in them.";
    shadow_particle_shadows: bool = "shadowParticleShadows", FW_ADVANCED, 47, 0xc9, 0x6c37_f61, [On, On, On, On], "Particle Shadows", "Choose whether particle effects such as smoke cast shadows.";
    shadow_soft_shadows: Quality = "shadowSoftShadows", FW_ADVANCED, 48, 0xcc, 0x6c37_f8d, [High, High, High, High], "Soft Shadows", "The quality of shadow edge softening.";
    sharpen_enabled: bool = "sharpenEnabled", FW_ADVANCED, 49, 0xd0, 0x6c37_fc4, [Off, Off, Off, Off], "Built-In Sharpening", "Sharpens fine edges independently of upscaler sharpening.";
    ssro_sample_count: u32 = "ssroSampleCount", FW_ADVANCED, 51, 0xd8, 0x6c38_01c, [2, 2, 2, 2], "SSRO Samples", "Probably: samples for screen-space reflection occlusion.";
    terrain_quality: Quality = "terrainQuality", FW_ADVANCED, 52, 0xdc, 0x6c38_048, [Low, Medium, Medium, Medium], "Terrain Quality", "The geometric detail of the ground.";
    terrain_shadow_quality: Quality = "terrainShadowQuality", FW_ADVANCED, 53, 0xe0, 0x6c38_07f, [Medium, Medium, Medium, Medium], "Terrain Shadow Quality", "The quality of shadows cast by the ground itself.";
    transfer_queues_enabled: bool = "transferQueuesEnabled", FW_ADVANCED, 54, 0xe4, 0x6c38_0b6, [On, On, On, On], "Transfer Queues", "Copies data on a queue of its own.";
    tree_quality: Quality = "treeQuality", FW_ADVANCED, 55, 0xe8, 0x6c38_0e2, [Low, Medium, Medium, Medium], "Tree Quality", "The detail of trees and the distance at which it is shown.";
    tree_tessellation_enabled: bool = "treeTessellationEnabled", FW_ADVANCED, 56, 0xec, 0x6c38_119, [Off, Off, Off, Off], "Tree Tessellation", "Choose whether extra geometric detail is added to trees.";
    imposter_quality: Quality = "imposterQuality", FW_ADVANCED, 57, 0xf0, 0x6c38_145, [Low, Medium, Medium, Medium], "Imposter Quality", "Detail of the flat stand-ins drawn for distant objects.";
    vehicle_lod_bias: f32 = "vehicleLodBias", FW_ADVANCED, 58, 0xf4, 0x6c38_17c, [0.0, 0.0, 0.0, 0.0], "Vehicle Detail Distance", "The distance at which vehicles switch to more detailed models.";
    vehicle_max_texture_quality: Quality = "vehicleMaxTextureQuality", FW_ADVANCED, 59, 0xf8, 0x6c38_1a8, [Medium, Ultra, Ultra, Ultra], "Vehicle Texture Quality", "Probably: top texture detail for vehicles.";
    vehicle_hd_count: u32 = "vehicleHDCount", FW_ADVANCED, 60, 0xfc, 0x6c38_1df, [0, 2, 2, 2], "Detailed Vehicles", "Probably: how many vehicles show at full detail at once.";
    volumetrics_lighting_quality: Quality = "volumetricsLightingQuality", FW_ADVANCED, 61, 0x100, 0x6c38_20b, [Low, Medium, Medium, Medium], "Volumetric Lighting Quality", "The quality of lighting within fog, haze and light shafts.";
    volumetrics_raymarch_quality: Quality = "volumetricsRaymarchQuality", FW_ADVANCED, 62, 0x104, 0x6c38_242, [Medium, Medium, Medium, Medium], "Volumetric Detail", "The detail of fog, haze and clouds.";
    volumetrics_raymarch_resolution_unclamped: bool = "volumetricsRaymarchResolutionUnclamped", FW_ADVANCED, 63, 0x108, 0x6c38_279, [Off, Off, Off, Off], "Full Resolution Volumetrics", "Choose whether fog, haze and clouds are rendered without a resolution limit.";
    water_lighting_quality: Quality = "waterLightingQuality", FW_ADVANCED, 64, 0x10c, 0x6c38_2a5, [High, High, High, High], "Water Lighting Quality", "The quality of lighting on and beneath water.";
    water_reflection_res_x: u32 = "waterReflectionResX", FW_ADVANCED, 65, 0x110, 0x6c38_2dc, [512, 512, 512, 512], "Water Reflection Width", "The width in pixels of the reflection drawn on water.";
    water_reflection_res_y: u32 = "waterReflectionResY", FW_ADVANCED, 66, 0x114, 0x6c38_308, [256, 256, 256, 256], "Water Reflection Height", "The height in pixels of the reflection drawn on water.";
    water_reflection_ssr: bool = "waterReflectionSSR", FW_ADVANCED, 67, 0x118, 0x6c38_334, [On, On, On, On], "Water Screen Space Reflections", "Screen space reflections on water.";
    water_simulation_quality: Quality = "waterSimulationQuality", FW_ADVANCED, 70, 0x124, 0x6c38_3ce, [Medium, High, High, High], "Water Simulation Quality", "The detail of waves, wakes and ripples.";
    water_surface_wave_sim_quality: Quality = "waterSurfaceWaveSimQuality", FW_ADVANCED, 71, 0x128, 0x6c38_405, [Medium, High, High, High], "Water Surface Waves", "The detail of surface waves on oceans and open water.";
    water_tessellation_quality: Quality = "waterTessellationQuality", FW_ADVANCED, 72, 0x12c, 0x6c38_43c, [Low, Low, Low, Low], "Water Tessellation", "The amount of geometric detail added to water surfaces.";
    weapon_max_texture_quality: Quality = "weaponMaxTextureQuality", FW_ADVANCED, 73, 0x130, 0x6c38_473, [Low, Medium, Medium, Medium], "Weapon Texture Quality", "Probably: top texture detail for weapons.";
    world_height_shadow_quality: f32 = "worldHeightShadowQuality", FW_ADVANCED, 74, 0x134, 0x6c38_4aa, [0.0, 0.0, 0.0, 0.0], "World Height Shadows", "The quality of the large scale shadows cast by the height of the world.";
    coarse_shading: bool = "vrsEnabled", FW_ADVANCED, 76, 0x139, 0x6c38_502, [Off, Off, Off, Off], "Variable Rate Shading", "Shades the ground, scenery and plants in blocks of pixels, which is faster but blurs textures.";
    timecycle_quality: Quality = "timecycleQuality", FW_ADVANCED, 77, 0x13c, 0x6c38_52e, [Low, Medium, Medium, Medium], "Time of Day Quality", "Probably: detail of time-of-day lighting and sky.";
    manual_mip_bias: f32 = "manualMipBias", FW_ADVANCED, 78, 0x140, 0x6c38_565, [-1.5, 0.0, 0.0, 0.0], "Texture Mip Bias", "Negative sharpens textures but can shimmer.";
}

impl Graphics {
    fn handheld() -> Self {
        use Quality::{Low, Medium};
        Self {
            ambient_lighting_quality: Some(Low),
            sun_shadow_quality: Some(Low),
            hair_quality: Some(Low),
            lighting_quality: Some(Low),
            mirror_quality: Some(Low),
            particle_quality: Some(Low),
            subsurface_scatter_quality: Some(Low),
            alpha_transmission: Some(Low),
            decal_quality: Some(Medium),
            deepsurface_quality: Some(Low),
            fur_display_quality: Some(Low),
            grass_lod: Some(0.5),
            pom_quality: Some(Low),
            rt_dynamic_shadows: Some(false),
            scattering_volume_quality: Some(Low),
            shadow_soft_shadows: Some(Low),
            terrain_shadow_quality: Some(Low),
            volumetrics_raymarch_quality: Some(Low),
            water_lighting_quality: Some(Low),
            water_reflection_res_x: Some(256),
            water_reflection_res_y: Some(128),
            water_reflection_ssr: Some(false),
            water_simulation_quality: Some(Low),
            water_surface_wave_sim_quality: Some(Low),
            ..Self::preset_values(Preset::SeriesS)
        }
    }

    /// These settings with every one the player left alone at its preset's value, where the title has no such preset.
    pub fn over_the_console_preset(&self) -> Self {
        if self.preset != Preset::Handheld {
            return self.clone();
        }
        let mut out = self.clone();
        out.fill(&Self::handheld());
        out
    }
}

/// The parser's member name hash: Jenkins one-at-a-time over the name as written (case kept).
pub const fn name_hash(name: &str) -> u32 {
    let bytes = name.as_bytes();
    let mut h: u32 = 0;
    let mut i = 0;
    while i < bytes.len() {
        h = h.wrapping_add(bytes[i] as u32);
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
        i += 1;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

/// Writes `fields` into a settings container image.
pub fn write_fields(container: &mut [u8], fields: &[Field]) {
    for field in fields {
        let at = field.in_container();
        let bytes = field.value.bytes();
        container[at..at + bytes.len()].copy_from_slice(&bytes);
    }
}

/// The deserialize call and the instructions that set up its arguments (`mov rdx,[r15+8]; mov rcx,rsi;
/// mov r8,rax; mov r9,rdi; mov byte [rsp+0x20],0; call parManager_DeserializeNode; mov rdi,[rsp+0x40]; mov esi,eax;
/// jmp`). r9 is the container.
const CALL: Site = Site {
    at: 0x1d7_0698,
    what: "the preset's parManager_DeserializeNode call",
    bytes: &[
        0x49, 0x8b, 0x57, 0x08, 0x48, 0x89, 0xf1, 0x49, 0x89, 0xc0, 0x49, 0x89, 0xf9, 0xc6, 0x44, 0x24, 0x20, 0x00,
        0xe8, 0xe1, 0x8d, 0x30, 0x02, 0x48, 0x8b, 0x7c, 0x24, 0x40, 0x89, 0xc6, 0xeb, 0x02,
    ],
};
const CALL_AT: usize = 0x1d7_06aa;
const DESERIALIZE: usize = 0x407_9490;

/// `CSystemSettings_Apply` reading `graphics.reflectionQuality` and `graphics.localShadowQuality` through
/// `CSystemSettings` (rsi): `mov ecx,[rsi+0x74]` and `cmp dword [rsi+0x68],3` — graphics sits at +0x10.
const GRAPHICS_READS: [Site; 2] = [
    Site { at: 0x224_3602, what: "CSystemSettings_Apply's reflectionQuality read", bytes: &[0x8b, 0x4e, 0x74] },
    Site { at: 0x224_3775, what: "CSystemSettings_Apply's localShadowQuality read", bytes: &[0x83, 0x7e, 0x68, 0x03] },
];

/// The `CSystemSettings` descriptor (hash 0xbbade83d, size 0x2a8) whose first offset entry is advancedGraphics at
/// 0x90, and the container's (`CSettingsData`) whose first entry is `system` at 0x450.
const SYSTEM_DESCRIPTOR: Site = Site {
    at: 0x6c3_9278,
    what: "CSystemSettings' parser descriptor",
    bytes: &[0x3d, 0xe8, 0xad, 0xbb, 0xa8, 0x02, 0x00, 0x00, 0x80, 0x0d, 0x10, 0x00, 0x00, 0x00, 0x90, 0x00],
};
const CONTAINER_OFFSETS: Site = Site {
    at: 0x6c3_8ef8,
    what: "CSettingsData's parser descriptor (system at 0x450)",
    bytes: &[0x61, 0x7c, 0x08, 0x35, 0xf8, 0x06, 0x00, 0x00, 0x80, 0x05, 0x10, 0x00, 0x00, 0x00, 0x50, 0x04],
};

static FIELDS: OnceLock<Vec<Field>> = OnceLock::new();
static BASE: AtomicUsize = AtomicUsize::new(0);
static DONE: OnceLock<()> = OnceLock::new();
static PRESET_TAA: OnceLock<u32> = OnceLock::new();

/// Keep the preset's mode for the menu to restore when the override is cleared.
pub fn preset_taa() -> Option<u32> {
    PRESET_TAA.get().copied()
}

fn write_preset(image: &mut [u8], fields: &[Field], preset_taa: &OnceLock<u32>) {
    if fields.iter().any(|f| f.in_container() == TAA_OFFSET) {
        preset_taa.get_or_init(|| u32::from_le_bytes(image[TAA_OFFSET..TAA_OFFSET + 4].try_into().unwrap()));
    }
    write_fields(image, fields);
}

/// Stands in for `parManager_DeserializeNode` at the preset's call; returns what it returned, every bit of rax.
extern "win64" fn deserialized(node_name: usize, node: usize, structure: usize, container: usize, check: u8) -> u64 {
    let base = BASE.load(Ordering::Acquire);
    // SAFETY: the title's function, with its own arguments.
    let original = unsafe {
        std::mem::transmute::<usize, extern "win64" fn(usize, usize, usize, usize, u8) -> u64>(base + DESERIALIZE)
    };
    let done = original(node_name, node, structure, container, check);
    if done as u8 != 0 && container != 0 {
        let fields = FIELDS.get().map_or(&[][..], Vec::as_slice);
        // SAFETY: the container the title just filled; `SYSTEM + 0x2a8` bytes of it are the system settings.
        let image = unsafe { std::slice::from_raw_parts_mut(container as *mut u8, SYSTEM + 0x2a8) };
        write_preset(image, fields, &PRESET_TAA);
        if DONE.set(()).is_ok() {
            let names: Vec<_> = fields.iter().map(|f| f.name).collect();
            let text = format!("graphics settings: {} written over the preset ({})", fields.len(), names.join(", "));
            tracing::info!("{text}");
            println!("{text}");
        }
    }
    done
}

/// Checks one field against the parser tables of the mapped image. `None` when it matches.
///
/// # Safety
/// `base..base + size` is the title's mapped image.
unsafe fn field_differs(base: usize, size: usize, field: &Field) -> Option<String> {
    let read = |at: usize, len: usize| -> Option<&[u8]> {
        // SAFETY: bounds checked against the image; the caller's promise.
        (at + len <= size).then(|| unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) })
    };
    let d = field.of.descriptor;
    let mut head = field.of.name_hash.to_le_bytes().to_vec();
    head.extend(field.of.size.to_le_bytes());
    if read(d + 0x10, 8)? != head.as_slice() {
        return Some(format!("descriptor +{d:#x} is not {:#x}/{:#x}", field.of.name_hash, field.of.size));
    }
    let entry = read(d + 0x1c + 4 * field.index, 4)?;
    if entry != [0, 0, field.at as u8, (field.at >> 8) as u8] {
        return Some(format!("{}: offset entry {} is {entry:02x?}, not {:#x}", field.name, field.index, field.at));
    }
    let record = read(field.record, 5)?;
    let hash = u32::from_le_bytes(record[..4].try_into().ok()?);
    if hash != name_hash(field.name) || record[4] != field.value.parser_type() {
        return Some(format!("{}: record +{:#x} holds {hash:#x} type {:#x}", field.name, field.record, record[4]));
    }
    None
}

/// Installs the hook that writes `fields` over the preset; nothing when there is nothing to write or when any check
/// fails.
///
/// # Safety
/// `base..base + size` is the title's mapped image and no thread runs its code yet.
pub unsafe fn apply(base: usize, size: usize, fields: Vec<Field>) {
    if fields.is_empty() {
        return;
    }
    let say = |text: String| {
        tracing::warn!("{text}");
        println!("{text}");
    };
    let sites = [&CALL, &GRAPHICS_READS[0], &GRAPHICS_READS[1], &SYSTEM_DESCRIPTOR, &CONTAINER_OFFSETS];
    for site in sites {
        // SAFETY: the caller's promise.
        let found = unsafe { matches(base, size, site) };
        if found != crate::frame_rate::Patched::Done {
            return say(format!("graphics settings: NOT written, {} at +{:#x}: {found:?}", site.what, site.at));
        }
    }
    for field in &fields {
        // SAFETY: the caller's promise.
        if let Some(why) = unsafe { field_differs(base, size, field) }.or_else(|| {
            (field.in_container() + field.value.bytes().len() > SYSTEM + 0x2a8).then(|| format!("{} past the system settings", field.name))
        }) {
            return say(format!("graphics settings: NOT written, the title's parser tables differ: {why}"));
        }
    }
    let count = fields.len();
    if FIELDS.set(fields).is_err() {
        return;
    }
    BASE.store(base, Ordering::Release);
    let old: [u8; 5] = CALL.bytes[18..23].try_into().expect("five bytes");
    // SAFETY: the call checked above; nothing runs yet.
    match unsafe { pengvin_loader::detour::call_site(base + CALL_AT, &old, deserialized as *const () as usize) } {
        Ok(()) => {
            let text = format!("graphics settings: {count} after the preset deserializes (+{CALL_AT:#x})");
            tracing::info!("{text}");
            println!("{text}");
        }
        Err(e) => say(format!("graphics settings: NOT written: {e}")),
    }
}

/// The title image laid out at its RVAs, from config.toml's game (game_scarlett_master.exe 1.0.2.1), for offline
/// checks of patch sites.
#[cfg(test)]
pub(crate) fn title_image() -> Option<Vec<u8>> {
    let path = pengvin_core::paths::configured("game")?.join("game_scarlett_master.exe");
    let file = std::fs::read(path).ok()?;
    let info = pengvin_pe::ImageInfo::parse(&file).ok()?;
    let end = info.sections.iter().map(|s| (s.rva + s.virtual_size.max(s.file_size)) as usize).max()?;
    let mut image = vec![0u8; end];
    for s in &info.sections {
        let (from, len) = (s.file_offset as usize, s.file_size.min(s.virtual_size.max(s.file_size)) as usize);
        image[s.rva as usize..s.rva as usize + len].copy_from_slice(&file[from..from + len]);
    }
    Some(image)
}
