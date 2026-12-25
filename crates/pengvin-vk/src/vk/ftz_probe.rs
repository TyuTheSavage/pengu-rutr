use std::time::Instant;

use pengvin_shader::spirv::ftz_probe::{
    FTZ_PROBE_INPUTS, FTZ_PROBE_OUTPUTS, FTZ_PROBE_WORDS, ftz_probe_failures, ftz_probe_spirv,
};

use super::VkError;
use super::context::VkContext;
use super::ffi::*;

/// Executes a 1-invocation compute shader on `ctx` to verify whether the active host driver
/// flushes FP32 subnormals to zero in hardware on plain SPIR-V arithmetic/comparison instructions
/// even when `shaderDenormFlushToZeroFloat32` is reported as `false`.
///
/// Returns `true` only if the compute dispatch completes cleanly and every single probe case
/// matches hardware flush-to-zero semantics; returns `false` on any Vulkan error or divergence so
/// callers fall back to full software denormal flushing.
pub fn probe_partial_hw_f32_flush(ctx: &VkContext) -> bool {
    let started = Instant::now();
    match run_probe(ctx) {
        Ok(outputs) => {
            let failures = ftz_probe_failures(&outputs);
            let elapsed_us = started.elapsed().as_micros();
            if failures.is_empty() {
                tracing::info!(
                    elapsed_us,
                    cases = FTZ_PROBE_OUTPUTS,
                    "ftz probe: host driver flushes FP32 arithmetic denormals in hardware; enabling partial software FTZ"
                );
                true
            } else {
                tracing::info!(
                    elapsed_us,
                    failed = failures.len(),
                    first = failures[0].0,
                    got = format_args!("{:#010x}", failures[0].1),
                    "ftz probe: host driver diverged from hardware FP32 FTZ; keeping full software FTZ"
                );
                false
            }
        }
        Err(err) => {
            tracing::warn!(%err, "ftz probe: compute probe failed; keeping full software FTZ");
            false
        }
    }
}

fn run_probe(ctx: &VkContext) -> Result<[u32; FTZ_PROBE_OUTPUTS], VkError> {
    let bytes = (FTZ_PROBE_WORDS * std::mem::size_of::<u32>()) as u64;
    let visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    let buf = ctx.create_shared_buffer(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, visible, true)?;
    if buf.mapped.is_null() || buf.device_address == 0 {
        return Err(VkError::Unsupported("ftz probe buffer has no mapped pointer or device address".into()));
    }

    unsafe {
        let words = std::slice::from_raw_parts_mut(buf.mapped.cast::<u32>(), FTZ_PROBE_WORDS);
        words[..FTZ_PROBE_INPUTS.len()].copy_from_slice(&FTZ_PROBE_INPUTS);
        words[FTZ_PROBE_INPUTS.len()..].fill(0xdead_beef);
    }
    let range = VkPushConstantRange { stageFlags: VK_SHADER_STAGE_COMPUTE_BIT, offset: 0, size: 8 };
    let layout = ctx.pipeline_layout(&[], &[range])?;
    let pipeline = layout.uncached(&ftz_probe_spirv())?;
    let (buf, _, _) = ctx.submit_one_shot(ctx.compute_queue(), |cmd| {
        unsafe {
            (ctx.dev.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.raw);
            (ctx.dev.cmd_push_constants)(cmd, layout.raw, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, (&raw const buf.device_address).cast());
            (ctx.dev.cmd_dispatch)(cmd, 1, 1, 1);
        }
        ctx.compute_to_host(cmd);
        Ok((buf, pipeline, layout))
    })?;
    let words = unsafe { std::slice::from_raw_parts(buf.mapped.cast::<u32>(), FTZ_PROBE_WORDS) };
    Ok(words[FTZ_PROBE_INPUTS.len()..].try_into().unwrap())
}
