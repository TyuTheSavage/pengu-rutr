use super::models::{self, Fsr4Model};
use pengvin_gpu::external::{Device, FsrMatrix, fsr4, fsr_matrix};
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
static MODULES: Mutex<BTreeMap<(VkDevice, VkShaderModule), (VkShaderModule, usize, FsrMatrix)>> =
    Mutex::new(BTreeMap::new());

pub(super) fn proc_addr(device: &Device, version: &str) -> usize {
    let original = super::gdpa_for_dll(device);
    if !version.starts_with("4.") {
        return original;
    }
    if version == "4.1.2"
        && !device.fp8
        && fsr_matrix(device.device).is_some()
        && matches!(models::chosen(), Fsr4Model::Auto | Fsr4Model::Int8)
        && models::made().1.is_none_or(|m| m == Fsr4Model::Int8)
    {
        lookup::<true> as *const () as usize
    } else {
        lookup::<false> as *const () as usize
    }
}

unsafe extern "win64" fn lookup<const MATRIX: bool>(
    device: usize,
    name: *const c_char,
) -> Option<PfnWin64Void> {
    let original = unsafe { vkGetDeviceProcAddr_win64(device, name) }?;
    let hook = match unsafe { CStr::from_ptr(name) }.to_bytes() {
        b"vkGetDeviceProcAddr" => lookup::<MATRIX> as *const (),
        b"vkCreateShaderModule" => {
            CREATE_SHADER.get_or_init(|| unsafe {
                std::mem::transmute::<PfnWin64Void, CreateShader>(original)
            });
            create_shader::<MATRIX> as *const ()
        }
        b"vkDestroyShaderModule" if MATRIX => {
            DESTROY_SHADER.get_or_init(|| unsafe {
                std::mem::transmute::<PfnWin64Void, DestroyShader>(original)
            });
            destroy_shader as *const ()
        }
        b"vkCreateComputePipelines" if MATRIX => {
            CREATE_COMPUTE.get_or_init(|| unsafe {
                std::mem::transmute::<PfnWin64Void, CreateCompute>(original)
            });
            create_compute as *const ()
        }
        _ => return Some(original),
    };
    Some(unsafe { std::mem::transmute::<*const (), PfnWin64Void>(hook) })
}

fn module_info(code: &[u32]) -> VkShaderModuleCreateInfo {
    VkShaderModuleCreateInfo {
        sType: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        pNext: std::ptr::null(),
        flags: 0,
        codeSize: code.len() * 4,
        pCode: code.as_ptr(),
    }
}

unsafe extern "win64" fn create_shader<const MATRIX: bool>(
    device: VkDevice,
    raw: *const c_void,
    alloc: Allocator,
    module: *mut VkShaderModule,
) -> VkResult {
    let create = *CREATE_SHADER.get().unwrap();
    let info = unsafe { &*raw.cast::<VkShaderModuleCreateInfo>() };
    if !info.pNext.is_null()
        || info.flags != 0
        || !info.codeSize.is_multiple_of(4)
        || info.codeSize < 20
        || info.pCode.is_null()
    {
        return unsafe { create(device, raw, alloc, module) };
    }
    let words = unsafe { std::slice::from_raw_parts(info.pCode, info.codeSize / 4) };
    if let Some(code) = fsr4::finite_history(words) {
        let finite = module_info(&code);
        let status = unsafe { create(device, (&raw const finite).cast(), alloc, module) };
        tracing::info!(
            status,
            words = words.len(),
            "FSR 4: the colour this shader hands to later frames stays finite"
        );
        if status == VK_SUCCESS {
            return status;
        }
    }
    let status = unsafe { create(device, raw, alloc, module) };
    if !MATRIX
        || status != VK_SUCCESS
        || DESTROY_SHADER.get().is_none()
        || !(12000..=90000).contains(&info.codeSize)
    {
        return status;
    }
    let Some(matrix) = fsr_matrix(device) else {
        return status;
    };
    let rewrite = match matrix {
        FsrMatrix::Wave32 => fsr4::matrix_int8,
        FsrMatrix::Warp => fsr4::tensor_int8,
    };
    let Some((pass, code)) = rewrite(words) else {
        return status;
    };
    let candidate = module_info(&code);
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
            .insert((device, unsafe { *module }), (replacement, pass, matrix));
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
    if let Some((replacement, _, _)) = replacement {
        unsafe { destroy(device, replacement, alloc) };
    }
    unsafe { destroy(device, module, alloc) };
}

unsafe fn replacement(
    device: VkDevice,
    stage: &VkPipelineShaderStageCreateInfo,
) -> Option<(VkShaderModule, usize, FsrMatrix)> {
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
    let (module, pass, matrix) = MODULES.lock().ok()?.get(&(device, stage.module)).copied()?;
    let name = format!("fsr4_model_v07_fp8_no_scale_pass{pass}");
    (unsafe { CStr::from_ptr(stage.pName) }.to_bytes() == name.as_bytes()).then_some((module, pass, matrix))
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
        if let Some((module, pass, matrix)) = unsafe { replacement(device, &info.stage) } {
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
            info.stage.pNext = match matrix {
                FsrMatrix::Wave32 => (&raw const size).cast(),
                FsrMatrix::Warp => std::ptr::null(),
            };
            let status =
                unsafe { create(device, cache, 1, (&raw const info).cast(), alloc, pipelines) };
            if status == VK_SUCCESS || status == VK_ERROR_DEVICE_LOST {
                tracing::debug!(?matrix, pass, status, "FSR 4 INT8 matrix pipeline");
                return status;
            }
            tracing::debug!(?matrix, pass, status, "using FSR 4's original INT8 pipeline");
        }
    }
    unsafe { create(device, cache, count, raw, alloc, pipelines) }
}
