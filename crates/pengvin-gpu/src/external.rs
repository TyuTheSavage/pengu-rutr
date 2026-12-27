use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use pengvin_probe::Mutex;

use crate::d3d12x::backend::{self, NativeImageHandle};
use crate::d3d12x::descriptors::native::decode_vsharp_range;
use crate::d3d12x::{list, sync, textures};
use crate::object::This;
use crate::vk::NativeImage;
use crate::vk::ffi::*;

pub mod camera;
pub mod capture;
mod e5b9;
pub mod every;
pub mod fog;
mod fog_lay;
pub(crate) use fog_lay::lay as lay_fog;
pub mod dlss;
pub mod raw;
pub mod replay;
pub mod rr;
mod sanitize;
mod steady;
mod thin;
pub mod water;
pub mod xess;

// FidelityFX resource descriptions (the API's `ffx_api_types.h`, MIT).
const FFX_TEXTURE2D: u32 = 2;
const FFX_R32G32B32A32_FLOAT: u32 = 3;
const FFX_R16G16B16A16_FLOAT: u32 = 4;
const FFX_R32G32_FLOAT: u32 = 6;
const FFX_R11G11B10_FLOAT: u32 = 16;
const FFX_R16G16_FLOAT: u32 = 18;
const FFX_R16_FLOAT: u32 = 21;
const FFX_R8_UNORM: u32 = 25;
const FFX_R32_FLOAT: u32 = 28;
const FFX_R9G9B9E5_SHAREDEXP: u32 = 29;
const FFX_USAGE_UAV: u32 = 1 << 1;
const FFX_USAGE_DEPTHTARGET: u32 = 1 << 2;
const FFX_USAGE_STENCILTARGET: u32 = 1 << 5;

const VK_R8_UNORM: u32 = 9;
const VK_R16_SFLOAT: u32 = 76;
const VK_R16G16_SFLOAT: u32 = 83;
const VK_R16G16B16A16_SFLOAT: u32 = 97;
const VK_R32_SFLOAT: u32 = 100;
const VK_R32G32_SFLOAT: u32 = 103;
const VK_R32G32B32A32_SFLOAT: u32 = 109;
const VK_B10G11R11_UFLOAT: u32 = 122;
const VK_E5B9G9R9_UFLOAT: u32 = 123;
const VK_D32_SFLOAT: u32 = 126;
const VK_D32_SFLOAT_S8_UINT: u32 = 130;

pub struct Device {
    pub device: VkDevice,
    pub physical_device: VkPhysicalDevice,
    pub get_device_proc_addr: PFN_vkGetDeviceProcAddr,
    pub fp8: bool,
    pub emulated_fp8: bool,
    pub kmd_adapter: Option<(u32, u32)>,
    pub missing: Vec<&'static str>,
}

pub use pengvin_shader::spirv::fsr4;
pub use crate::upscaler::{Image, upscaler_dispatched, upscaler_dispatches, want_fp8};

pengvin_core::switch!(TENSOR_FSR = "dev.gpu.tensor_fsr", Nvk, Launch, "Runs FSR 4's INT8 convolutions on Tensor Cores.");

#[derive(Clone, Copy, Debug)]
pub enum FsrMatrix {
    Wave32,
    Warp,
}

pub fn fsr_matrix(device: VkDevice) -> Option<FsrMatrix> {
    let vk = backend::get()?;
    let ctx = vk.ctx;
    if ctx.device != device || !ctx.extensions.fsr_int8_matrix || !ctx.subgroups.full {
        return None;
    }
    if ctx.driver_id == VK_DRIVER_ID_MESA_NVK {
        return (TENSOR_FSR.on() && ctx.subgroups.fixed(32)).then_some(FsrMatrix::Warp);
    }
    (vk.shader_object_subgroups(VK_SHADER_STAGE_COMPUTE_BIT, false).required_size == Some(32))
        .then_some(FsrMatrix::Wave32)
}

pub fn device() -> Option<Device> {
    let vk = backend::get()?;
    let ctx = vk.ctx;
    let e = &ctx.extensions;
    // The title's auto exposure (FidelityFX's SPD pass) needs compute derivatives.
    let needs = [(e.compute_derivative_groups.iter().any(|&on| on), "VK_KHR_compute_shader_derivatives")];
    let missing = needs.iter().filter_map(|&(on, name)| (!on).then_some(name)).collect();
    Some(Device {
        device: ctx.device,
        physical_device: ctx.physical_device,
        get_device_proc_addr: ctx.inst.get_device_proc_addr,
        fp8: e.fp8_cooperative_matrix,
        emulated_fp8: e.fp8_emulated,
        kmd_adapter: ctx.host().amdgpu_info.map(|info| (info.external_rev, info.family)),
        missing,
    })
}

pub use pengvin_mod::events::{PreUpscaleFrame, PreUpscaleHookFn};
use pengvin_core::callback::Callback;

struct PreUpscaleEntry {
    handle: u64,
    callback: Callback<PreUpscaleHookFn>,
}

static HAS_PRE_UPSCALE_HOOKS: AtomicBool = AtomicBool::new(false);
static NEXT_PRE_UPSCALE_HANDLE: AtomicU64 = AtomicU64::new(1);
static PRE_UPSCALE_HOOKS: std::sync::LazyLock<Mutex<Vec<PreUpscaleEntry>>> =
    std::sync::LazyLock::new(|| Mutex::new(Vec::new()));

pub fn register_pre_upscale_hook(callback: Callback<PreUpscaleHookFn>) -> u64 {
    let handle = NEXT_PRE_UPSCALE_HANDLE.fetch_add(1, Ordering::Relaxed);
    let mut hooks = PRE_UPSCALE_HOOKS.lock().unwrap_or_else(|e| e.into_inner());
    hooks.push(PreUpscaleEntry { handle, callback });
    HAS_PRE_UPSCALE_HOOKS.store(true, Ordering::Release);
    handle
}

pub fn unregister_pre_upscale_hook(handle: u64) -> bool {
    let mut hooks = PRE_UPSCALE_HOOKS.lock().unwrap_or_else(|e| e.into_inner());
    let before = hooks.len();
    hooks.retain(|e| e.handle != handle);
    HAS_PRE_UPSCALE_HOOKS.store(!hooks.is_empty(), Ordering::Release);
    hooks.len() != before
}

pub fn clear_pre_upscale_hooks() {
    let mut hooks = PRE_UPSCALE_HOOKS.lock().unwrap_or_else(|e| e.into_inner());
    hooks.clear();
    HAS_PRE_UPSCALE_HOOKS.store(false, Ordering::Release);
}

fn run_pre_upscale_hooks(args: &Upscale) -> bool {
    if !HAS_PRE_UPSCALE_HOOKS.load(Ordering::Acquire) {
        return false;
    }
    let Some(dev) = device() else { return false };
    let frame = PreUpscaleFrame {
        size: size_of::<PreUpscaleFrame>() as u32,
        device: dev.device,
        physical_device: dev.physical_device,
        get_device_proc_addr: Some(dev.get_device_proc_addr),
        cmd: crate::vk::tape::driver(args.cmd),
        color_image: args.color.image,
        color_width: args.color.description[2],
        color_height: args.color.description[3],
        depth_image: args.depth.image,
        motion_image: args.motion.image,
        output_image: args.output.image,
    };
    let entries: Vec<_> = {
        let hooks = PRE_UPSCALE_HOOKS.lock().unwrap_or_else(|e| e.into_inner());
        hooks.iter().map(|e| e.callback.clone()).collect()
    };
    for callback in &entries {
        // SAFETY: command buffer is recording and Vulkan handles stay live for this pass.
        callback.dispatch(|cb, user| unsafe { cb(user, &frame) });
    }
    !entries.is_empty()
}

pub struct Upscale {
    pub cmd: VkCommandBuffer,
    pub color: Image,
    pub depth: Image,
    pub motion: Image,
    pub exposure: Option<Image>,
    pub reactive: Option<Image>,
    pub transparency: Option<Image>,
    pub output: Image,
    inputs: Option<[Arc<NativeImage>; 3]>,
    destination: Option<Arc<NativeImage>>,
    output_view: VkImageView,
}

fn words<const N: usize>(at: u64) -> Option<[u32; N]> {
    let mut data = [0u32; N];
    let bytes = unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<u8>(), N * 4) };
    crate::d3d12x::crumbs::peek(at, bytes).then_some(data)
}

fn constants(table: u32, slot: u64) -> Option<u64> {
    buffer(table, slot).map(|(base, _)| base)
}

fn buffer(table: u32, slot: u64) -> Option<(u64, u64)> {
    let descriptor: [u32; 4] = words(u64::from(table) + slot * 32)?;
    let (base, bytes, _) = (descriptor[3] >> 30 == 0).then(|| decode_vsharp_range(descriptor))??;
    Some((base, bytes))
}

fn texture(resource: *const c_void) -> Result<(u64, NativeImageHandle, Arc<NativeImage>), String> {
    let made = crate::resource::made(resource.cast()).ok_or("not one of the title's resources")?;
    let (img, held) = textures::acquire(&made, textures::Claim { call: "external upscale", mip: 0 }).ok_or("no image of it")?;
    Ok((made.address, img, held))
}

fn image(img: &NativeImageHandle, ffx_format: u32, usage: u32) -> Image {
    Image {
        image: img.image,
        description: [FFX_TEXTURE2D, ffx_format, img.width, img.height, 1, 1, 0, usage],
    }
}

fn input(resource: *const c_void, name: &str, formats: &[(u32, u32)]) -> Result<(Arc<NativeImage>, Image), String> {
    let (_, img, native) = texture(resource).map_err(|e| format!("{name}: {e}"))?;
    let &(_, ffx) = formats
        .iter()
        .find(|(vk, _)| *vk == img.format)
        .ok_or_else(|| format!("{name}: VkFormat {} is not one the library reads", img.format))?;
    Ok((native, image(&img, ffx, 0)))
}

static OWN: Mutex<Vec<Arc<NativeImage>>> = Mutex::new(Vec::new());

const DXGI_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_R32_UINT: u32 = 42;

fn own_image(width: u32, height: u32, format: u32, what: &str) -> Option<Arc<NativeImage>> {
    let mut own = OWN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(img) = own.iter().find(|i| i.desc.width == width && i.desc.height == height && i.desc.dxgi_format == format) {
        return Some(img.clone());
    }
    let img = fresh_image(width, height, format, what)?;
    own.push(img.clone());
    Some(img)
}

fn fresh_image(width: u32, height: u32, format: u32, what: &str) -> Option<Arc<NativeImage>> {
    let desc = crate::resource::ResourceDesc {
        dimension: 3,
        alignment: 0,
        width: u64::from(width),
        height,
        depth_or_array_size: 1,
        mip_levels: 1,
        format,
        sample_count: 1,
        sample_quality: 0,
        layout: 0,
        flags: 0x4, // unordered access
    };
    let (img, _) = backend::get()?.create_native_image(&desc, None, false)?;
    sync::init_image(img.clone());
    tracing::info!(width, height, format, "upscaler: an image of our own, {what}");
    Some(img)
}

fn handle(img: &NativeImage) -> NativeImageHandle {
    NativeImageHandle {
        image: img.image,
        format: img.format_info.vk_format as u32,
        width: img.desc.width,
        height: img.desc.height,
        depth: 1,
        mip_levels: 1,
        array_layers: 1,
        samples: 1,
        dimension: 3,
    }
}

fn blit(cmd: VkCommandBuffer, from: &NativeImageHandle, to: &NativeImageHandle) {
    let Some(vk) = backend::get() else {
        return;
    };
    let layers = VkImageSubresourceLayers::single(VK_IMAGE_ASPECT_COLOR_BIT, 0, 0);
    let corner = |w: u32, h: u32| [VkOffset3D::default(), VkOffset3D { x: w as i32, y: h as i32, z: 1 }];
    let region = VkImageBlit2 {
        sType: VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
        pNext: std::ptr::null(),
        srcSubresource: layers,
        srcOffsets: corner(from.width, from.height),
        dstSubresource: layers,
        dstOffsets: corner(to.width, to.height),
    };
    sync::memory_barrier(cmd);
    unsafe { vk.ctx.blit_image(cmd, (from.image, VK_IMAGE_LAYOUT_GENERAL), (to.image, VK_IMAGE_LAYOUT_GENERAL), &region, VK_FILTER_NEAREST) };
}

fn packs_rgb9e5(format: u32, provider: crate::upscaler::Provider, direct_ok: bool) -> bool {
    format == VK_E5B9G9R9_UFLOAT && !(provider == crate::upscaler::Provider::Fsr4 && direct_ok)
}

pub fn upscale(
    list: *const c_void,
    [color, depth, motion, output]: [*const c_void; 4],
    [exposure, reactive, transparency]: [*const c_void; 3],
    provider: crate::upscaler::Provider,
    run: impl FnOnce(&Upscale) -> bool,
    after: impl FnOnce(&Upscale),
) -> Result<bool, String> {
    let at = |r: *const c_void| (!r.is_null()).then(|| crate::resource::made(r.cast()).map(|m| format!("{:#x}", m.address)));
    static WHERE: std::sync::Once = std::sync::Once::new();
    WHERE.call_once(|| {
        tracing::info!(colour = ?at(color), depth = ?at(depth), motion = ?at(motion), exposure = ?at(exposure),
            reactive = ?at(reactive), transparency = ?at(transparency), output = ?at(output),
            "FidelityFX: the title's images of the first upscaling given an exposure or masks, by address");
    });
    if !exposure.is_null() {
        static WHERE_EXPOSURE: std::sync::Once = std::sync::Once::new();
        WHERE_EXPOSURE.call_once(|| {
            tracing::info!(exposure = ?at(exposure), "FidelityFX: the title's exposure image, by address");
        });
    }
    let (color_source, color) = input(
        color,
        "colour",
        &[
            (VK_R16G16B16A16_SFLOAT, FFX_R16G16B16A16_FLOAT),
            (VK_B10G11R11_UFLOAT, FFX_R11G11B10_FLOAT),
            (VK_E5B9G9R9_UFLOAT, FFX_R9G9B9E5_SHAREDEXP),
        ],
    )?;
    let (depth_source, depth) = {
        let (va, img, mut native) = texture(depth).map_err(|e| format!("depth: {e}"))?;
        let depth = match img.format {
            VK_R32_SFLOAT => image(&img, FFX_R32_FLOAT, 0),
            // AMD's DLL reads a depth image through its depth aspect when the usage says depth (and stencil).
            VK_D32_SFLOAT => image(&img, FFX_R32_FLOAT, FFX_USAGE_DEPTHTARGET),
            VK_D32_SFLOAT_S8_UINT => image(&img, FFX_R32_FLOAT, FFX_USAGE_DEPTHTARGET | FFX_USAGE_STENCILTARGET),
            other => match textures::depth_twin(va, img.image) {
                Some((twin, source)) if twin.format == VK_R32_SFLOAT => {
                    native = source;
                    image(&twin, FFX_R32_FLOAT, 0)
                }
                _ => return Err(format!("depth: VkFormat {other}, with no R32 twin")),
            },
        };
        (native, depth)
    };
    let (motion_source, motion) = input(motion, "motion vectors", &[(VK_R16G16_SFLOAT, FFX_R16G16_FLOAT)])?;
    let optional = |resource: *const c_void, name, formats: &[(u32, u32)]| {
        (!resource.is_null()).then(|| input(resource, name, formats)).transpose()
    };
    let (exposure_source, exposure) = optional(
        exposure,
        "exposure",
        &[
            (VK_R32_SFLOAT, FFX_R32_FLOAT),
            (VK_R32G32_SFLOAT, FFX_R32G32_FLOAT),
            // The title's (seen in a run): the library reads its first texel's red.
            (VK_R32G32B32A32_SFLOAT, FFX_R32G32B32A32_FLOAT),
            (VK_R16_SFLOAT, FFX_R16_FLOAT),
            (VK_R16G16_SFLOAT, FFX_R16G16_FLOAT),
            (VK_R16G16B16A16_SFLOAT, FFX_R16G16B16A16_FLOAT),
        ],
    )?
    .unzip();
    let mask = [(VK_R8_UNORM, FFX_R8_UNORM)];
    let reactive = optional(reactive, "reactive mask", &mask)?.map(|(_, image)| image);
    let transparency = optional(transparency, "transparency and composition mask", &mask)?.map(|(_, image)| image);
    let (out_va, out_img, destination) = texture(output).map_err(|e| format!("output: {e}"))?;
    let direct_ok = out_img.format == VK_E5B9G9R9_UFLOAT
        && provider == crate::upscaler::Provider::Fsr4
        && destination.typed_storage_view().is_ok();
    let pack = packs_rgb9e5(out_img.format, provider, direct_ok);
    let mut conversion = None;
    let (written, ffx, output_view) = match out_img.format {
        VK_R16G16B16A16_SFLOAT => (out_img, FFX_R16G16B16A16_FLOAT, VK_NULL_HANDLE),
        VK_B10G11R11_UFLOAT => (out_img, FFX_R11G11B10_FLOAT, VK_NULL_HANDLE),
        VK_E5B9G9R9_UFLOAT if !pack => (out_img, FFX_R9G9B9E5_SHAREDEXP, VK_NULL_HANDLE),
        _ => {
            let h = own_image(out_img.width, out_img.height, DXGI_R16G16B16A16_FLOAT, "the intermediate upscaler output")
                .ok_or("output: no image of our own to write it to")?;
            if pack {
                let packed = e5b9::Packed::new(&destination).map_err(|e| format!("output: {e}"))?;
                conversion = Some((h.clone(), packed));
            }
            (handle(&h), FFX_R16G16B16A16_FLOAT, h.typed_storage_view().unwrap_or(VK_NULL_HANDLE))
        }
    };
    let output = image(&written, ffx, FFX_USAGE_UAV);
    let fsr4 = provider == crate::upscaler::Provider::Fsr4;
    let lights = steady::Lights::of(&color_source, exposure_source.as_ref(), fsr4);
    let list = list.cast::<crate::object::Object>() as This;
    let graphics = list::on_graphics_queue(list);
    list::record_foreign(list, *b"UPSC", provider as u32, |cmd| {
        let (color_source, color, color_repaired) = match lights {
            Some(lights) => {
                lights.record(cmd)?;
                let color = image(&handle(&lights.steadied), FFX_R16G16B16A16_FLOAT, 0);
                (lights.steadied, color, lights.sanitized)
            }
            None => (color_source, color, false),
        };
        let mut args = Upscale {
            cmd,
            color,
            depth,
            motion,
            exposure,
            reactive,
            transparency,
            output,
            inputs: Some([color_source, motion_source, depth_source]),
            destination: Some(destination),
            output_view,
        };
        let hooked = run_pre_upscale_hooks(&args);
        // Captures and frame generation still take the title's own.
        let (color, motion) = (args.color, args.motion);
        if fsr4 {
            sanitize::record(&mut args, graphics, color_repaired && !hooked);
        }
        let ran = run(&args);
        (args.color, args.motion) = (color, motion);
        if ran && written.image != out_img.image {
            if let Some((source, packed)) = &conversion {
                e5b9::record(cmd, source, packed)?;
            } else {
                blit(cmd, &written, &out_img);
            }
        }
        if ran {
            after(&args);
            textures::clear_dirty(out_va, out_img.image);
        }
        Ok(ran)
    })
    .ok_or_else(|| "the title's list is not recording".to_owned())?
}

pub fn hold_upscaler(cmd: VkCommandBuffer, lifetime: &Arc<()>) {
    sync::hold(cmd, Arc::clone(lifetime));
}

pub fn finish_submitted() {
    let Some(vk) = backend::get() else {
        return;
    };
    let ctx = vk.ctx;
    for q in [ctx.graphics_queue(), ctx.compute_queue(), ctx.transfer_queue()].into_iter().chain(ctx.lanes()) {
        if let Err(why) = q.wait_idle(ctx) {
            tracing::warn!(%why, "a queue could not be waited for");
        }
    }
}
