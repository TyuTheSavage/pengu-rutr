#![allow(dead_code)]

use pengvin_gpu::vk::harness::Runner;
use pengvin_gpu::vk::{VkContext, VkError};
use pengvin_shader::native::ComputeIo;
use pengvin_shader::{ShaderOptions, ShaderStage, Target};

pub const SPACE: (u64, u64) = (4 << 20, 1 << 37);
pub const MAPPED: &str = "the driver maps memory at chosen addresses (VK_DRIVER_FILES of the patched Mesa)";

pub fn identity(ctx: &'static VkContext, runs: &[(u64, Vec<u8>)]) -> Result<Runner, VkError> {
    let runner = Runner::new(ctx)?;
    runner.declare(SPACE)?;
    if !runs.is_empty() {
        runner.place(runs)?;
    }
    Ok(runner)
}

pub fn compute(io: ComputeIo, wave64: bool, vgprs: u16, target: Target) -> ShaderOptions {
    ShaderOptions {
        stage: ShaderStage::Compute,
        wave64,
        vgprs,
        workgroup_size: io.threads,
        lds_bytes: io.lds_bytes(),
        user_sgpr_count: io.user_sgprs(),
        compute_rsrc2: io.rsrc2,
        target,
        ..ShaderOptions::default()
    }
}

pub fn mapped(regions: &[(u64, u64)]) -> impl FnMut(u64, &mut [u8]) -> bool + '_ {
    move |addr, out| {
        let inside = regions.iter().any(|&(base, len)| {
            addr >= base && addr.checked_add(out.len() as u64).is_some_and(|end| end <= base + len)
        });
        if inside {
            unsafe { std::ptr::copy_nonoverlapping(addr as *const u8, out.as_mut_ptr(), out.len()) };
        }
        inside
    }
}

pub fn address(push: &mut [u32], at: usize, address: u64) {
    push[at] = address as u32;
    push[at + 1] = (address >> 32) as u32;
}

pub fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let mid = values.len() / 2;
    if values.len() % 2 == 1 { values[mid] } else { 0.5 * (values[mid - 1] + values[mid]) }
}
