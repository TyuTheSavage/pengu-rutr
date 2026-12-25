//! The RT local shadow atlas unpacked for the lighting shaders.
//!
//! With RT local shadows on (the PS5 Pro preset), `CS_DenoiseShadowMaskPoissonDisc` stores each texel of
//! `g_CShadowMask_BankedFormat3ETargets[idx]` (R8_UINT) as `penumbra << 6 | round(sqrt(shadow) * 63)`, for the next
//! frame's trace to read as history, while the 240 `TL_PS_*` lighting shaders read the bound atlas as `byte / 255`:
//! blocky penumbras. As Hufflez's Linux build does (graphics.rt-local-shadows-unpack, rt_local_shadow_unpack.comp),
//! a pass of ours writes `round(((byte & 63) / 63)^2 * 255)` into `g_CShadowMask_TraceResolveFormat3ETarget` (same size
//! and format, unused for the rest of the frame), recorded into the title's list right after the denoise; the
//! loader's bind hook then hands the lighting shaders that target in place of the packed one.
//!
//! With the secondary (hair / non-BVH) shadow pass on (the Pro preset turns it on with RT local shadows), the pass is
//! Hufflez's composite instead (rt_local_shadow_tile_scan.comp + rt_local_shadow_resolve.comp, here
//! `rt_shadow_composite/`): the scan overwrites the secondary tile map with the composite and
//! lists the tiles that need texels, the resolve writes those into the target; t231 then reads the composite tile
//! map.

use std::ffi::c_void;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::d3d12x::{backend, list, sync, textures};
use crate::object::This;
use crate::vk::{NativeImage, VkBufferAlloc};
use crate::vk::ffi::*;
use pengvin_core::gpu::shadows::{Ask, Recorded, Secondary};
use crate::vk::compute::Storage;

const GROUP: u32 = 16;
const UNPACK: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/unpack.raw.spv"));

/// The unpacked 8-bit linear shadow of one packed texel: `round(((packed & 63) / 63)^2 * 255)` in exact integers.
pub const fn unpacked(packed: u32) -> u32 {
    let s = packed & 63;
    (s * s * 255 * 2 + 63 * 63) / (2 * 63 * 63)
}

/// The kernel: 16x16 groups; binding 0 the packed atlas, binding 1 the target; push constants width, height.
pub fn spirv() -> Vec<u32> {
    crate::shader_words(UNPACK)
}

/// Of the title's command lists' own function tables: a pointer that is not one of our lists is refused.
fn is_list(list: *const c_void) -> bool {
    // SAFETY: a non-null pointer the title holds as its open list; its first word is the object's table.
    !list.is_null() && {
        let table = unsafe { *list.cast::<*const ()>() };
        table == list::FUNCTIONS.0.as_ptr().cast() || table == list::NEWER_FUNCTIONS.0.as_ptr().cast()
    }
}

/// One of the title's resources as a storage image of `format`: (its address, the image, a storage view).
fn image(resource: usize, format: VkFormat, what: &str) -> Result<(u64, Arc<NativeImage>, VkImageView), String> {
    let made = crate::resource::made((resource as *const c_void).cast())
        .ok_or_else(|| format!("{what}: not one of the title's resources"))?;
    let (_, native) = textures::lookup_kept(&made).ok_or_else(|| format!("{what}: no image of it"))?;
    if native.format_info.vk_format != format || native.effective_usage & VK_IMAGE_USAGE_STORAGE_BIT == 0 {
        return Err(format!(
            "{what}: VkFormat {} usage {:#x}, not a storage VkFormat {format}",
            native.format_info.vk_format, native.effective_usage
        ));
    }
    let view = native.storage_view(0, 0).map_err(|e| format!("{what}: {e}"))?;
    Ok((made.address, native, view))
}

/// Records the unpack of `packed` into `target` (both `ID3D12Resource`s, R8_UINT, one mip) in the title's `list`.
pub fn record(list: *const c_void, packed: *const c_void, target: *const c_void) -> Result<(), String> {
    if !is_list(list) {
        return Err("not one of the title's command lists".into());
    }
    let (_, src, src_view) = image(packed as usize, VK_FORMAT_R8_UINT, "the packed atlas")?;
    let (dst_va, dst, dst_view) = image(target as usize, VK_FORMAT_R8_UINT, "the unpacked target")?;
    if src.image == dst.image {
        return Err("the packed atlas and the target are one image".into());
    }
    let (w, h) = (src.desc.width, src.desc.height);
    if dst.desc.width < w || dst.desc.height < h {
        return Err(format!("the target ({}x{}) is smaller than the atlas ({w}x{h})", dst.desc.width, dst.desc.height));
    }
    let ctx = backend::get().ok_or("no Vulkan backend")?.ctx;
    static PASS: OnceLock<Result<Storage<2, 0, 2>, String>> = OnceLock::new();
    let pass = PASS.get_or_init(|| {
        Storage::new(ctx, UNPACK, "the RT local shadow atlas unpacked").map_err(|e| e.to_string())
    }).as_ref().map_err(Clone::clone)?;
    let recorded = list::record_foreign(list.cast::<crate::object::Object>() as This, *b"SHUN", 0, |cmd| {
        let groups = [w.div_ceil(GROUP), h.div_ceil(GROUP), 1];
        unsafe { pass.dispatch(cmd, [src_view, dst_view], [], [w, h], groups) };
        sync::hold(cmd, (src.clone(), dst.clone()));
        textures::clear_dirty(dst_va, dst.image);
    });
    recorded.ok_or_else(|| "the title's list is not recording".into())
}

// ------------------------------------------------------------------------------------------- the composite

static SCAN_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/scan.raw.spv"));
static RESOLVE_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/resolve.raw.spv"));
static RESOLVE_POW2_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/resolve_pow2.raw.spv"));
/// Atlas slots and tile maps are 8x8 texels per tile.
const TILE: u32 = 8;
const SCAN_GROUP: u32 = 16;
/// Work items the list holds (16 MiB): one per atlas slot; the Pro preset's atlas has 294,912 slots, and four times
/// that at native 4K (Hufflez's build sizes it `max(max_slots, 262144)` each time).
const WORK_ITEMS: u64 = 1 << 21;
const _: () = assert!(WORK_ITEMS >= 4 * 294_912);
/// The resolve's fixed group count; each group walks the list in strides of it.
const RESOLVE_GROUPS: u32 = 4096;

struct Composite {
    scan: Storage<2, 2, 6>,
    counters: VkBufferAlloc,
    work: VkBufferAlloc,
}

fn composite() -> Result<&'static Composite, String> {
    static MADE: OnceLock<Result<Composite, String>> = OnceLock::new();
    MADE.get_or_init(make_composite).as_ref().map_err(Clone::clone)
}

fn make_composite() -> Result<Composite, String> {
    let ctx = backend::get().ok_or("no Vulkan backend")?.ctx;
    let scan = Storage::new(ctx, SCAN_SPV, "the RT local shadow composite: tile scan").map_err(|e| e.to_string())?;
    let buffer = |size: u64| {
        ctx.create_buffer(
            size,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            false,
        )
        .map_err(|e| format!("the composite's buffers: {e:?}"))
    };
    let counters = buffer(16)?;
    let work = buffer(WORK_ITEMS * 8)?;
    Ok(Composite { scan, counters, work })
}

// Keep the general kernel for the minimum blend, which can be faster on sparse tiles.
fn shifted_resolve(product: bool, pitches: [u32; 3]) -> bool {
    product && pitches.into_iter().all(u32::is_power_of_two)
}

// Compile only the pipeline the atlas needs. Both stay live across size changes
// because earlier command lists can still refer to either pipeline and layout.
fn resolve_pipeline(product: bool, pitches: [u32; 3]) -> Result<&'static Storage<3, 2, 7>, String> {
    static POW2: OnceLock<Option<Storage<3, 2, 7>>> = OnceLock::new();
    static GENERAL: OnceLock<Result<Storage<3, 2, 7>, String>> = OnceLock::new();
    let ctx = backend::get().ok_or("no Vulkan backend")?.ctx;
    let make = |code: &[u8], name: &str| Storage::new(ctx, code, name).map_err(|e| e.to_string());
    if shifted_resolve(product, pitches)
        && let Some(p) = POW2.get_or_init(|| {
            make(RESOLVE_POW2_SPV, "the RT local shadow composite: power-of-two resolve")
                .inspect_err(|why| tracing::warn!(%why, "using the general RT local shadow resolve"))
                .ok()
        })
    {
        return Ok(p);
    }
    GENERAL
        .get_or_init(|| make(RESOLVE_SPV, "the RT local shadow composite: resolve"))
        .as_ref()
        .map_err(Clone::clone)
}

/// Records the composite in the title's `list`: the secondary tile map holds the composite,
/// and the tiles that need texels are resolved from `packed` (primary, 6-bit sqrt) and the secondary atlas into
/// `target`.
pub fn record_composite(list: *const c_void, packed: usize, target: usize, sec: &Secondary) -> Result<(), String> {
    if !is_list(list) {
        return Err("not one of the title's command lists".into());
    }
    let (_, prim_at, prim_at_view) = image(packed, VK_FORMAT_R8_UINT, "the packed atlas")?;
    let (dst_va, dst, dst_view) = image(target, VK_FORMAT_R8_UINT, "the unpacked target")?;
    let (_, prim_map, prim_map_view) = image(sec.primary_map, VK_FORMAT_R32_UINT, "the primary tile map")?;
    let (sec_map_va, sec_map, sec_map_view) = image(sec.secondary_map, VK_FORMAT_R32_UINT, "the secondary tile map")?;
    let (_, sec_at, sec_at_view) = image(sec.secondary_atlas, VK_FORMAT_R8_UINT, "the secondary atlas")?;
    let images = [&prim_at, &dst, &prim_map, &sec_map, &sec_at];
    for (i, a) in images.iter().enumerate() {
        if images[i + 1..].iter().any(|b| b.image == a.image) {
            return Err("two of the composite's images are one".into());
        }
    }
    let size = |i: &NativeImage| (i.desc.width, i.desc.height);
    let ((pw, ph), (dw, dh), (tw, th), (sw, sh), (aw, ah)) =
        (size(&prim_at), size(&dst), size(&prim_map), size(&sec_map), size(&sec_at));
    if dw < pw || dh < ph || sw != tw || sh != th || pw < TILE || ph < TILE || aw < TILE || ah < TILE {
        return Err(format!(
            "sizes: atlas {pw}x{ph}, target {dw}x{dh}, tile maps {tw}x{th} / {sw}x{sh}, secondary atlas {aw}x{ah}"
        ));
    }
    let (prim_pitch, sec_pitch, dst_pitch) = (pw / TILE, aw / TILE, dw / TILE);
    let max_slots = dst_pitch * (dh / TILE);
    if u64::from(max_slots) > WORK_ITEMS {
        return Err(format!("{max_slots} atlas slots, the work list holds {WORK_ITEMS}"));
    }
    let c = composite()?;
    let resolve = resolve_pipeline(sec.product, [prim_pitch, sec_pitch, dst_pitch])?;
    let ctx = backend::get().ok_or("no Vulkan backend")?.ctx;
    let recorded = list::record_foreign(list.cast::<crate::object::Object>() as This, *b"SHCO", 0, |cmd| {
        let counters = c.counters.buffer;
        let work = c.work.buffer;
        let product = u32::from(sec.product);
        let scan_push = [tw, th, max_slots, prim_pitch * (ph / TILE), sec_pitch * (ah / TILE), product];
        let resolve_push = [prim_pitch, sec_pitch, dst_pitch, dw, dh, max_slots, product];
        // SAFETY: the title's recording command buffer; our pipelines, buffers and views, held until it retires.
        unsafe {
            (ctx.dev.cmd_fill_buffer)(cmd, c.counters.buffer, 0, 16, 0);
            sync::memory_barrier(cmd);
            let groups = [tw.div_ceil(SCAN_GROUP), th.div_ceil(SCAN_GROUP), 1];
            c.scan.dispatch(cmd, [prim_map_view, sec_map_view], [counters, work], scan_push, groups);
            sync::memory_barrier(cmd);
            let views = [prim_at_view, sec_at_view, dst_view];
            resolve.dispatch(cmd, views, [work, counters], resolve_push, [RESOLVE_GROUPS.min(max_slots), 1, 1]);
        }
        sync::hold(cmd, (prim_at.clone(), dst.clone(), prim_map.clone(), sec_map.clone(), sec_at.clone()));
        textures::clear_dirty(dst_va, dst.image);
        textures::clear_dirty(sec_map_va, sec_map.image);
    });
    recorded.ok_or_else(|| "the title's list is not recording".into())
}

static FAILED: AtomicBool = AtomicBool::new(false);
static COMPOSITE_FAILED: AtomicBool = AtomicBool::new(false);

fn first_failure(flag: &AtomicBool, what: &str, why: &str) {
    if !flag.swap(true, Ordering::Relaxed) {
        tracing::warn!(%why, "RT local shadow unpack: {what}");
        println!("RT local shadow unpack: {what}: {why}");
    }
}

/// The loader's record hook: the composite when the secondary pass ran, else (or when it cannot) the plain
/// unpack; the first failure of each is logged.
pub fn record_for_hook(ask: &Ask) -> Recorded {
    let list = ask.list as *const c_void;
    if let Some(sec) = &ask.secondary {
        match record_composite(list, ask.packed, ask.target, sec) {
            Ok(()) => return Recorded::Composited,
            Err(why) => first_failure(&COMPOSITE_FAILED, "composite not recorded, plain unpack instead", &why),
        }
    }
    match record(list, ask.packed as *const c_void, ask.target as *const c_void) {
        Ok(()) => Recorded::Unpacked,
        Err(why) => {
            first_failure(&FAILED, "not recorded", &why);
            Recorded::Nothing
        }
    }
}
