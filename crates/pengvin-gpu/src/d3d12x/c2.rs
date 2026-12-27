//! Directional depth attachments live as long as the one title device.
//! The launch preset is immutable once published.
use super::{
    backend::{self, NativeImageHandle, VkComponentMapping, VkImageSubresourceRange},
    descriptors::DescriptorBackend,
    sync,
    textures::ImageViewKey,
    views::DEFAULT_MAPPING,
};
use crate::{
    resource::ResourceDesc,
    vk::{NativeImage, ffi},
};
use std::sync::{
    Arc, Mutex, Once,
    atomic::{AtomicBool, Ordering},
};

// A private tile can outlive the recording that allocated it. Only a full, unconditional
// clear makes it safe to sample, locally first and on other lists once submitted.
#[derive(Clone, Default)]
pub(super) struct Initialization(Arc<AtomicBool>);

impl Initialization {
    pub(super) fn visible(&self, local: &[Self]) -> bool {
        self.0.load(Ordering::Acquire) || local.iter().any(|entry| Arc::ptr_eq(&self.0, &entry.0))
    }

    pub(super) fn submit(&self) {
        self.0.store(true, Ordering::Release);
    }
}

struct Map {
    parent: u64,
    image: NativeImageHandle,
    view: u64,
    words: [u32; 8],
    initialized: Initialization,
    _keep: Arc<NativeImage>,
}
static MAPS: Mutex<Vec<Map>> = Mutex::new(Vec::new());
static FAILED: AtomicBool = AtomicBool::new(false);
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum SunMaps {
    #[default]
    Native,
    Mixed,
    Ultra,
}

static MAP_POLICY: std::sync::OnceLock<(SunMaps, bool)> = std::sync::OnceLock::new();

pub fn configure_sun_maps(maps: SunMaps, long: bool) {
    MAP_POLICY
        .set((maps, long))
        .expect("sun shadows already configured");
}

pub(super) fn shader_key() -> [u8; 2] {
    let (maps, long) = MAP_POLICY.get().copied().unwrap_or_default();
    [maps as u8, u8::from(long)]
}

fn variant() -> SunMaps {
    MAP_POLICY.get().copied().unwrap_or_default().0
}

pub(super) fn enabled() -> bool {
    variant() != SunMaps::Native
}

pub(super) fn sides() -> &'static [u32] {
    match variant() {
        SunMaps::Native => &[],
        SunMaps::Mixed => &[1024, 2048],
        SunMaps::Ultra => &[8192],
    }
}

pub(super) fn resolve(id: u32) -> bool {
    variant() == SunMaps::Ultra && sun_resolve(id)
}

fn sun_resolve(id: u32) -> bool {
    matches!(id, 0x9de7_f4ae | 0x8d12_8a5b | 0x4b86_febb | 0x795c_a349)
}

fn uses_sun_fit(id: u32, maps: SunMaps, long: bool) -> bool {
    long && (sun_resolve(id)
        || pengvin_shader::spirv::sun_mask_program(id)
        || (maps != SunMaps::Native && pengvin_shader::spirv::sun_caster_program(id)))
}

pub(super) fn long_program(id: u32) -> bool {
    let (maps, long) = MAP_POLICY.get().copied().unwrap_or_default();
    uses_sun_fit(id, maps, long)
}

// These are the two halves of one tile list operation. Change the
// checkerboard predicate identically in count and scatter, before hashing
// the pipeline. The title still owns all offsets, draws and indirect args.
fn full_id(len: usize, id: u32) -> Option<u32> {
    match (len, id) {
        (9152, 0x2f60_4610) => Some(0xcdaa_7624),
        (14528, 0x3ae2_6685) => Some(0x07b3_96f9),
        _ => None,
    }
}

pub(super) fn classify(code: &mut [u8]) {
    if !matches!(code.len(), 9152 | 14528) || !enabled() {
        return;
    }
    use pengvin_shader::spirv::program_id;
    let id = program_id(code);
    let Some(expected) = full_id(code.len(), id) else {
        return;
    };
    // s_andn2_b64 vcc, vcc, s[10:11] -> s_mov_b64 vcc, 0.
    // A tile can request paired pixels even when the global bit is clear.
    let at = 0x140..0x144;
    let original = 0x8aea_0a6au32.to_le_bytes();
    if code[at.clone()] != original {
        tracing::error!("unrecognized shadow classifier instruction in {id:08x}");
        return;
    }
    code[at.clone()].copy_from_slice(&0xbeea_0480u32.to_le_bytes());
    if program_id(code) != expected {
        code[at].copy_from_slice(&original);
        tracing::error!("unexpected patched shadow classifier identity for {id:08x}");
        return;
    }
    tracing::info!("shadow classifier {id:08x} -> {expected:08x}");
}

fn allocate(parent: u64, side: u32) -> Option<Map> {
    let vk = backend::get()?;
    use pengvin_shader::HostGfx;
    let read = match &vk.descriptors {
        DescriptorBackend::Native(_) => matches!(vk.host_gfx, HostGfx::Gfx11 | HostGfx::Gfx12),
        DescriptorBackend::Indexed(_) => variant() == SunMaps::Ultra && backend::shader_target().lane_ir,
    };
    if !read {
        return None;
    }
    let mut props = ffi::VkFormatProperties::default();
    // SAFETY: query a physical device owned by the active context.
    unsafe {
        (vk.ctx.inst.get_physical_device_format_properties)(vk.ctx.physical_device, 124, &mut props)
    };
    tracing::info!(
        features = props.optimalTilingFeatures,
        "C2 D16 capabilities"
    );
    if props.optimalTilingFeatures & 0xc00 != 0xc00 {
        return None;
    }
    let desc = ResourceDesc {
        dimension: 3,
        alignment: 0,
        width: side.into(),
        height: side,
        depth_or_array_size: 1,
        mip_levels: 1,
        format: 55,
        sample_count: 1,
        sample_quality: 0,
        layout: 0,
        flags: 2,
    };
    let (keep, _) = vk.create_native_image(&desc, None, false)?;
    // Transfer source/destination, sampled, depth attachment.
    if keep.format_info.vk_format != 124 || keep.effective_usage & 0x27 != 0x27 {
        tracing::error!(
            usage = keep.effective_usage,
            format = keep.format_info.vk_format,
            "unsupported C2 allocation"
        );
        return None;
    }
    let image = NativeImageHandle {
        image: keep.image,
        format: 124,
        width: side.into(),
        height: side,
        depth: 1,
        mip_levels: 1,
        array_layers: 1,
        samples: 1,
        dimension: 3,
    };
    let view = vk.create_image_view(
        keep.image,
        1,
        124,
        VkComponentMapping::default(),
        VkImageSubresourceRange::whole(2, 1, 1),
        0x24,
        0.,
        false,
    )?;
    let key = ImageViewKey {
        dxgi_format: 56,
        view_type: 1,
        base_mip: 0,
        mip_count: 1,
        base_layer: 0,
        layer_count: 1,
        swizzle_mapping: DEFAULT_MAPPING,
        usage: 4,
        min_lod: 0,
        plane_slice: 0,
    };
    let words = vk.descriptors.sampled_image_slot(view, key, 124, 1, [side, side, 1]);
    let Some(words) = words.map(|words| words.slot).filter(|w| w[0] != 0) else {
        vk.destroy_image_view(view);
        return None;
    };
    sync::init_image(keep.clone());
    tracing::info!(
        parent,
        sidecar = image.image,
        usage = keep.effective_usage,
        side,
        "shadow private allocation D16"
    );
    Some(Map {
        parent,
        image,
        view,
        words,
        initialized: Initialization::default(),
        _keep: keep,
    })
}

pub(super) fn target(parent: u64, side: u32) -> Option<(NativeImageHandle, u64, Initialization)> {
    if !sides().contains(&side) {
        return None;
    }
    let mut maps = MAPS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(m) = maps
        .iter()
        .find(|m| m.parent == parent && m.image.width == side)
    {
        return Some((m.image, m.view, m.initialized.clone()));
    }
    if FAILED.load(Ordering::Relaxed) {
        return None;
    }
    if maps.len() < 2 * sides().len()
        && let Some(m) = allocate(parent, side)
    {
        let v = (m.image, m.view, m.initialized.clone());
        maps.push(m);
        return Some(v);
    }
    tracing::error!(
        parent,
        "private sun depth target unavailable, using the atlas"
    );
    FAILED.store(true, Ordering::Relaxed);
    None
}

pub(super) fn words(program: u32, table: u32, local: &[Initialization]) -> [u32; 8] {
    if !resolve(program) {
        return [0; 8];
    }
    let mut bytes = [0; 32];
    if super::crumbs::peek(u64::from(table) + 0x360, &mut bytes) {
        let t = std::array::from_fn(|i| {
            u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
        });
        if let Some((_, 0, id)) = super::release_slots::view_of(&t)
            && id != 0
        {
            let maps = MAPS.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(m) = maps
                .iter()
                .find(|m| super::slot_map::image_id(m.parent) == id)
            {
                // A resolve recorded before the initializing list is submitted uses
                // the compatibility blit in the original atlas.
                if !m.initialized.visible(local) {
                    return [0; 8];
                }
                static SEEN: [Once; 2] = [Once::new(), Once::new()];
                SEEN[usize::from(matches!(program, 0x795c_a349 | 0x8d12_8a5b))].call_once(|| {
                    tracing::info!(
                        program,
                        parent = m.parent,
                        sidecar = m.image.image,
                        "C2 resolve descriptor"
                    )
                });
                return m.words;
            }
        }
    }
    static MISS: Once = Once::new();
    MISS.call_once(|| tracing::warn!(program, "C2 unmatched descriptor, using original atlas"));
    [0; 8]
}
