use super::models::{self, Fsr4Model};
use pengvin_gpu::external::{Device, fsr_matrix_supported, fsr4};
use pengvin_gpu::vk::ffi::*;
use pengvin_win32::vk_thunk::{Allocator, PfnWin64Void, vkGetDeviceProcAddr_win64};
use std::collections::BTreeMap;
use std::ffi::{CStr, c_char, c_void};
use std::sync::{Mutex, OnceLock};

type CreateShader = unsafe extern "win64" fn(usize, *const c_void, Allocator, *mut u64) -> i32;
type DestroyShader = unsafe extern "win64" fn(usize, u64, Allocator);
type CreateCompute =
    unsafe extern "win64" fn(usize, u64, u32, *const c_void, Allocator, *mut u64) -> i32;
static CREATE_SHADER: OnceLock<CreateShader> = OnceLock::new();
static DESTROY_SHADER: OnceLock<DestroyShader> = OnceLock::new();
static CREATE_COMPUTE: OnceLock<CreateCompute> = OnceLock::new();
static MODULES: Mutex<BTreeMap<(VkDevice, VkShaderModule), (VkShaderModule, usize)>> =
    Mutex::new(BTreeMap::new());

pub(super) fn proc_addr(device: &Device, version: &str) -> usize {
    let original = super::gdpa_for_dll(device);
    if version == "4.1.2"
        && !device.fp8
        && fsr_matrix_supported()
        && matches!(models::chosen(), Fsr4Model::Auto | Fsr4Model::Int8)
        && models::made().1.is_none_or(|m| m == Fsr4Model::Int8)
    {
        lookup as *const () as usize
    } else {
        original
    }
}

unsafe extern "win64" fn lookup(device: usize, name: *const c_char) -> Option<PfnWin64Void> {
    let original = unsafe { vkGetDeviceProcAddr_win64(device, name) }?;
    let hook = match unsafe { CStr::from_ptr(name) }.to_bytes() {
        b"vkGetDeviceProcAddr" => lookup as *const (),
        b"vkCreateShaderModule" => {
            CREATE_SHADER.get_or_init(|| unsafe {
                std::mem::transmute::<PfnWin64Void, CreateShader>(original)
            });
            create_shader as *const ()
        }
        b"vkDestroyShaderModule" => {
            DESTROY_SHADER.get_or_init(|| unsafe {
                std::mem::transmute::<PfnWin64Void, DestroyShader>(original)
            });
            destroy_shader as *const ()
        }
        b"vkCreateComputePipelines" => {
            CREATE_COMPUTE.get_or_init(|| unsafe {
                std::mem::transmute::<PfnWin64Void, CreateCompute>(original)
            });
            create_compute as *const ()
        }
        _ => return Some(original),
    };
    Some(unsafe { std::mem::transmute::<*const (), PfnWin64Void>(hook) })
}

unsafe extern "win64" fn create_shader(
    device: VkDevice,
    raw: *const c_void,
    alloc: Allocator,
    module: *mut VkShaderModule,
) -> VkResult {
    let create = *CREATE_SHADER.get().unwrap();
    let status = unsafe { create(device, raw, alloc, module) };
    if status != VK_SUCCESS || DESTROY_SHADER.get().is_none() {
        return status;
    }
    let info = unsafe { &*raw.cast::<VkShaderModuleCreateInfo>() };
    if !info.pNext.is_null()
        || info.flags != 0
        || !info.codeSize.is_multiple_of(4)
        || !(12000..=90000).contains(&info.codeSize)
        || info.pCode.is_null()
    {
        return status;
    }
    let words = unsafe { std::slice::from_raw_parts(info.pCode, info.codeSize / 4) };
    let Some((pass, code)) = fsr4::matrix_int8(words) else {
        return status;
    };
    let candidate = VkShaderModuleCreateInfo {
        sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        codeSize: code.len() * 4,
        pCode: code.as_ptr(),
    };
    let mut replacement = 0;
    if unsafe {
        create(
            device,
            (&raw const candidate).cast(),
            alloc,
            &mut replacement,
        )
    } == VK_SUCCESS
    {
        MODULES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert((device, unsafe { *module }), (replacement, pass));
    }
    status
}

unsafe extern "win64" fn destroy_shader(
    device: VkDevice,
    module: VkShaderModule,
    alloc: Allocator,
) {
    let destroy = *DESTROY_SHADER.get().unwrap();
    let replacement = MODULES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&(device, module));
    if let Some((replacement, _)) = replacement {
        unsafe { destroy(device, replacement, alloc) };
    }
    unsafe { destroy(device, module, alloc) };
}

unsafe fn replacement(
    device: VkDevice,
    stage: &VkPipelineShaderStageCreateInfo,
) -> Option<(VkShaderModule, usize)> {
    if stage.stage != VK_SHADER_STAGE_COMPUTE_BIT
        || stage.pName.is_null()
        || !stage.pSpecializationInfo.is_null()
    {
        return None;
    }
    if !stage.pNext.is_null() {
        if unsafe { *stage.pNext.cast::<VkStructureType>() }
            != VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO
        {
            return None;
        }
        let size = unsafe {
            &*stage
                .pNext
                .cast::<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo>()
        };
        if !size.pNext.is_null() || !matches!(size.requiredSubgroupSize, 32 | 64) {
            return None;
        }
    }
    let (module, pass) = MODULES.lock().ok()?.get(&(device, stage.module)).copied()?;
    let name = format!("fsr4_model_v07_fp8_no_scale_pass{pass}");
    (unsafe { CStr::from_ptr(stage.pName) }.to_bytes() == name.as_bytes()).then_some((module, pass))
}

unsafe extern "win64" fn create_compute(
    device: VkDevice,
    cache: u64,
    count: u32,
    raw: *const c_void,
    alloc: Allocator,
    pipelines: *mut VkPipeline,
) -> VkResult {
    let create = *CREATE_COMPUTE.get().unwrap();
    if count == 1 && !raw.is_null() {
        let mut info = unsafe { *raw.cast::<VkComputePipelineCreateInfo>() };
        if let Some((module, pass)) = unsafe { replacement(device, &info.stage) } {
            let entry = fsr4::entry(pass);
            let size = VkPipelineShaderStageRequiredSubgroupSizeCreateInfo {
                sType: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
                pNext: std::ptr::null(),
                requiredSubgroupSize: 32,
            };
            info.stage.module = module;
            info.stage.pName = entry.as_ptr();
            info.stage.flags &= !VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT;
            info.stage.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
            info.stage.pNext = (&raw const size).cast();
            let status =
                unsafe { create(device, cache, 1, (&raw const info).cast(), alloc, pipelines) };
            if status == VK_SUCCESS || status == VK_ERROR_DEVICE_LOST {
                return status;
            }
        }
    }
    unsafe { create(device, cache, count, raw, alloc, pipelines) }
}
