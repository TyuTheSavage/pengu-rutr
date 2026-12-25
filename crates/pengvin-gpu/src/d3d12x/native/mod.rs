use std::sync::LazyLock;

use pengvin_shader::{
    Addresses, CompiledShader, Descriptors, HostGfx, LiteralSamplerSlot, ShaderOptions,
    ShaderStage, Target, Wave64,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Architecture {
    Rdna2,
    Rdna3,
    Rdna4,
    Nvidia,
}

impl Architecture {
    fn of(target: &Target) -> Option<Self> {
        if !target.fast_shaders && !target.automatic_shaders {
            return None;
        }
        if target.indexed_nvidia() {
            return Some(Self::Nvidia);
        }
        match (target.nvidia_shapes, target.addresses, target.descriptors) {
            (false, Addresses::Identity, Descriptors::Raw) => Some(match target.gfx {
                HostGfx::Gfx10_1 => return None,
                HostGfx::Gfx10_3 => Self::Rdna2,
                HostGfx::Gfx11 => Self::Rdna3,
                HostGfx::Gfx12 => Self::Rdna4,
            }),
            _ => None,
        }
    }
}

struct Shader {
    architectures: &'static [Architecture],
    name: &'static str,
    stage: ShaderStage,
    matches: fn(&[u8], &ShaderOptions) -> bool,
    // Physical local size for kernels that process the same logical group with more lanes.
    workgroup_size: Option<[u32; 3]>,
    lds_dwords: u32,
    uses_raw_desc: bool,
    uses_demote: bool,
    explicit: bool,
    automatic: bool,
    variants: &'static [Variant],
}

struct Pair {
    architectures: &'static [Architecture],
    producer_stage: ShaderStage,
    producer_len: usize,
    producer: &'static str,
    pixel_len: usize,
    pixel: &'static str,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PushLayout {
    Plain,
    MeshRows,
    QuadMask,
}

struct Variant {
    addresses: Addresses,
    wave64: Option<Wave64>,
    push: PushLayout,
    ftz: Option<bool>,
    bytes: &'static [u8],
    validation: &'static [u8],
    samplers: &'static [LiteralSamplerSlot],
    validation_samplers: &'static [LiteralSamplerSlot],
    hash: &'static LazyLock<blake3::Hash>,
}

#[derive(Clone, Copy)]
pub(crate) struct Module {
    shader: &'static Shader,
    variant: &'static Variant,
}

impl std::fmt::Debug for Module {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.shader.name)
    }
}

const fn sampler_slots<const N: usize>(
    bytes: &[u8],
    bindings: [(u32, [u32; 4], bool); N],
) -> [LiteralSamplerSlot; N] {
    const OP_DECORATE: u32 = 71;
    const SPEC_ID: u32 = 1;
    const OP_TYPE_INT: u32 = 21;
    const OP_SPEC_CONSTANT: u32 = 50;
    let (words, tail) = bytes.as_chunks::<4>();
    assert!(tail.is_empty());
    let mut ids = [0; N];
    let mut slots = [LiteralSamplerSlot {
        ssharp: [0; 4],
        compare: false,
        word_offset: 0,
    }; N];
    let mut uint = 0;
    let mut found = 0;
    let mut at = 5;
    while found < N && at < words.len() {
        let head = u32::from_le_bytes(words[at]);
        let size = (head >> 16) as usize;
        assert!(size != 0);
        if size == 4 {
            let a = u32::from_le_bytes(words[at + 1]);
            let b = u32::from_le_bytes(words[at + 2]);
            let c = u32::from_le_bytes(words[at + 3]);
            match head & 0xffff {
                OP_TYPE_INT if b == 32 && c == 0 => uint = a,
                OP_DECORATE if b == SPEC_ID => {
                    let mut i = 0;
                    while i < N {
                        if c == bindings[i].0 {
                            assert!(ids[i] == 0, "duplicate sampler SpecId");
                            ids[i] = a;
                        }
                        i += 1;
                    }
                }
                OP_SPEC_CONSTANT => {
                    let mut i = 0;
                    while i < N {
                        if b == ids[i] {
                            assert!(
                                a == uint && c == 0,
                                "sampler must be a uint defaulting to zero"
                            );
                            let (_, ssharp, compare) = bindings[i];
                            slots[i] = LiteralSamplerSlot {
                                ssharp,
                                compare,
                                word_offset: at + 3,
                            };
                            found += 1;
                        }
                        i += 1;
                    }
                }
                _ => {}
            }
        }
        at += size;
    }
    assert!(found == N, "missing sampler specialization constant");
    slots
}

fn module_hash(bytes: &[u8], samplers: &[LiteralSamplerSlot]) -> blake3::Hash {
    let mut h = blake3::Hasher::new();
    h.update(bytes);
    for sampler in samplers {
        h.update(&(sampler.word_offset as u64).to_le_bytes());
        for word in sampler.ssharp {
            h.update(&word.to_le_bytes());
        }
        h.update(&[u8::from(sampler.compare)]);
    }
    h.finalize()
}

#[allow(unused_macros)]
macro_rules! modules {
    ($name:ident, $bindings:expr; $( $address:ident($stem:literal, $args:expr, $wave64:expr, $push:ident) => [$(($suffix:literal, $ftz:expr $(, $strip:literal)?)),+], )+) => {
        &[$($({
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", stringify!($name), $stem, $suffix, ".spv"));
            const VALIDATION: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", stringify!($name), $stem, $suffix, $($strip,)? ".spv"));
            const SAMPLERS: &[LiteralSamplerSlot] = &sampler_slots(BYTES, $bindings);
            static HASH: LazyLock<blake3::Hash> = LazyLock::new(|| module_hash(BYTES, SAMPLERS));
            Variant {
                addresses: Addresses::$address,
                wave64: $wave64,
                push: PushLayout::$push,
                ftz: $ftz,
                bytes: BYTES,
                validation: VALIDATION,
                samplers: SAMPLERS,
                validation_samplers: &sampler_slots(VALIDATION, $bindings),
                hash: &HASH,
            }
        },)+)+]
    };
}

mod animated_foliage;
mod cascade;
mod compute;
mod deferred_textured_alpha_clip_mesh;
mod deferred_textured_alpha_clip_pixel;
mod deferred_textured_terrain_normal_tint_mesh;
mod fluid_projection;
mod foliage;
mod prop_foliage_deferred_mesh_gfx103;
mod radix_scatter;
mod ray_bin_offsets;
mod s13;
mod temporal_resolve;
mod terrain_material;
mod vehicle;
mod vehicle_nodeform_gfx103;
mod vehicle_nodeform_pixel;
mod vehicle_pixel;
mod vehicle_skin4_gfx103;

macro_rules! shaders {
    (@group) => { None };
    (@group $group:expr) => { Some($group) };
    (@check compute::$program:ident) => { |code, opts| compute::$program.matches(code, opts) };
    (@check $module:ident::$check:ident) => { $module::$check };
    ($($name:ident($($build:tt)*) {
        stage: $stage:ident $(($lanes:ident, $math:ident))?,
        $(literal_samplers: [$($sampler:expr),* $(,)?],)?
        matches: $module:ident::$check:ident,
        architectures: $architectures:expr,
        $(workgroup_size: $group:expr,)?
        lds_dwords: $lds_dwords:expr,
        uses_raw_desc: $uses_raw_desc:expr,
        $(uses_demote: $uses_demote:expr,)?
        $(explicit: $explicit:expr,)?
        $(automatic: $automatic:expr,)?
    })*) => {
        static SHADERS: &[Shader] = &[
            $(Shader {
                name: stringify!($name),
                stage: ShaderStage::$stage,
                matches: shaders!(@check $module::$check),
                variants: variants!($stage $(($lanes, $math))?, modules, $name, [$($($sampler),*)?]),
                architectures: $architectures,
                workgroup_size: shaders!(@group $($group)?),
                lds_dwords: $lds_dwords,
                uses_raw_desc: $uses_raw_desc,
                uses_demote: false $(|| $uses_demote)?,
                explicit: false $(|| $explicit)?,
                automatic: false $(|| $automatic)?,
            },)*
        ];
    };
}

include!("registry.rs");

pub(super) use temporal_resolve::fix_low_gi;

static PAIRS: &[Pair] = &[
    Pair {
        architectures: &[Architecture::Rdna2],
        producer_stage: ShaderStage::Mesh,
        producer_len: 4376,
        producer: "deferred_textured_alpha_clip_mesh",
        pixel_len: 4760,
        pixel: "deferred_textured_alpha_clip_pixel",
    },
    Pair {
        architectures: &[Architecture::Rdna4],
        producer_stage: ShaderStage::Mesh,
        producer_len: 4376,
        producer: "deferred_textured_alpha_clip_mesh_gfx12",
        pixel_len: 4760,
        pixel: "deferred_textured_alpha_clip_pixel_gfx12",
    },
];

fn select_shader(
    shader: &'static Shader,
    architecture: Architecture,
    code: &[u8],
    opts: &ShaderOptions,
) -> Option<Module> {
    if code.is_empty()
        || opts.entry_point != "main"
        || opts.dispatch_threads
        || opts.stage == ShaderStage::Mesh && opts.target.mesh_via_compute
        || opts.mesh_draws
        || opts.variants.is_some()
        || opts.harness.is_some()
        || opts.probe.is_some()
        || opts.full_buffers
        || opts.card_range.is_some()
        || opts.card_check.is_some()
    {
        return None;
    }
    let push = match (opts.stage, opts.mesh_rows, opts.target.quad_mask_word) {
        (ShaderStage::Mesh, true, _) => PushLayout::MeshRows,
        (_, true, _) => return None,
        (ShaderStage::Pixel, false, true) => PushLayout::QuadMask,
        _ => PushLayout::Plain,
    };
    if shader.stage != opts.stage
        || (opts.target.automatic_shaders && !shader.automatic)
        || !shader.architectures.contains(&architecture)
        || !(shader.matches)(code, opts)
    {
        return None;
    }
    let addresses = match architecture {
        Architecture::Nvidia => Addresses::Rebased,
        _ => opts.target.addresses,
    };
    let variant = shader.variants.iter().find(|v| {
        v.addresses == addresses
            && v.push == push
            && v.wave64
                .is_none_or(|wave| opts.wave64 && wave == opts.target.wave64)
            && v.ftz
                .is_none_or(|ftz| ftz == opts.target.declares_f32_flush())
    })?;
    Some(Module { shader, variant })
}

fn select_in(shaders: &'static [Shader], code: &[u8], opts: &ShaderOptions) -> Option<Module> {
    let architecture = Architecture::of(&opts.target)?;
    shaders
        .iter()
        .filter(|shader| !shader.explicit)
        .find_map(|shader| select_shader(shader, architecture, code, opts))
}

pub(super) fn select(code: &[u8], opts: &ShaderOptions) -> Option<Module> {
    select_in(SHADERS, code, opts)
}

fn select_pair_in(
    shaders: &'static [Shader],
    pairs: &[Pair],
    producer_code: &[u8],
    producer_opts: &ShaderOptions,
    pixel_code: &[u8],
    pixel_opts: &ShaderOptions,
) -> Option<(Module, Module)> {
    let architecture = Architecture::of(&producer_opts.target)?;
    if Architecture::of(&pixel_opts.target) != Some(architecture) {
        return None;
    }
    pairs.iter().find_map(|pair| {
        if !pair.architectures.contains(&architecture)
            || pair.producer_stage != producer_opts.stage
            || pixel_opts.stage != ShaderStage::Pixel
            || pair.producer_len != producer_code.len()
            || pair.pixel_len != pixel_code.len()
        {
            return None;
        }
        let producer = shaders.iter().find(|s| s.name == pair.producer)?;
        let pixel = shaders.iter().find(|s| s.name == pair.pixel)?;
        let prod_mod = select_shader(producer, architecture, producer_code, producer_opts)?;
        let px_mod = select_shader(pixel, architecture, pixel_code, pixel_opts)?;
        Some((prod_mod, px_mod))
    })
}

pub(super) fn select_pair(
    producer_code: &[u8],
    producer_opts: &ShaderOptions,
    pixel_code: &[u8],
    pixel_opts: &ShaderOptions,
) -> Option<(Module, Module)> {
    select_pair_in(
        SHADERS,
        PAIRS,
        producer_code,
        producer_opts,
        pixel_code,
        pixel_opts,
    )
}

pub(super) fn hash(automatic: bool) -> Option<blake3::Hash> {
    if SHADERS.is_empty() {
        return None;
    }
    let mut h = blake3::Hasher::new();
    for shader in SHADERS.iter().filter(|s| !automatic || s.automatic) {
        h.update(shader.name.as_bytes());
        h.update(&[0]);
        for variant in shader.variants {
            h.update(variant.hash.as_bytes());
        }
    }
    Some(h.finalize())
}

impl Module {
    pub(super) fn assembled(&self, sm: u32) -> Option<(&'static str, &'static [u8], &'static [LiteralSamplerSlot])> {
        let data: &[u8] = match (self.shader.name, sm) {
            ("final_gather_nvidia", 89) => include_bytes!(concat!(env!("OUT_DIR"), "/gather.sm89")),
            ("final_gather_nvidia", 120) => include_bytes!(concat!(env!("OUT_DIR"), "/gather.sm120")),
            ("final_gather_transmission_nvidia", 89) => include_bytes!(concat!(env!("OUT_DIR"), "/transmission.sm89")),
            ("final_gather_transmission_nvidia", 120) => include_bytes!(concat!(env!("OUT_DIR"), "/transmission.sm120")),
            _ => return None,
        };
        Some((self.shader.name, data, self.variant.samplers))
    }

    pub(super) fn hash(&self) -> blake3::Hash {
        **self.variant.hash
    }

    pub(super) fn compile(&self, opts: &ShaderOptions) -> CompiledShader {
        let strip = opts.strip_custom_ext_for_validation;
        let (bytes, samplers) = if strip {
            (self.variant.validation, self.variant.validation_samplers)
        } else {
            (self.variant.bytes, self.variant.samplers)
        };
        CompiledShader {
            stage: self.shader.stage,
            words: bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect(),
            entry_point: opts.entry_point.clone(),
            workgroup_size: self.shader.workgroup_size.unwrap_or(opts.workgroup_size),
            lds_dwords: self.shader.lds_dwords,
            uses_raw_desc: self.shader.uses_raw_desc
                && self.variant.addresses == Addresses::Identity
                && !strip,
            uses_bvh64: false,
            uses_demote: self.shader.uses_demote || self.variant.push == PushLayout::QuadMask,
            wave64: opts.wave64,
            harness_points: Vec::new(),
            literal_samplers: samplers.to_vec(),
        }
    }
}
