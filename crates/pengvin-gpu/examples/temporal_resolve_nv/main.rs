//! NVIDIA (Indexed + Rebased) replay of screen probe temporal resolve (S22).
//!
//! Uses the fixtures of `examples/temporal_resolve` with arena offsets as addresses
//! and indexed image handles in set 0, as the runtime binds them.
//! `temporal_resolve_nv STOCK.spv CANDIDATE.spv [--random N] [--edges] [--mip N]
//! [--mip-witness] [--time] [--candidate-first]`
//! STOCK is the translator's export of compute 523 and CANDIDATE the production
//! export; both keep their literal samplers at slots 2 (nearest clamp) and 3
//! (linear clamp). Keep exported modules private.
//!
//! Witnesses, set in the environment: `TR_SWAP_SAMPLERS` swaps the two literal
//! sampler slots, `TR_BORDER_SLOT=N` gives slot N clamp-to-border addressing,
//! `TR_CLASS_WITNESS` relabels the R8_UINT history handle as F32,
//! `TR_WRONG_VIEW=1|2` points the history or depth input at another view. `TR_HASH` prints
//! a digest of the stock outputs per case, to count the cases a witness changes;
//! `TR_DUMP` prints every output at the first mismatching pixel.

#[allow(dead_code)]
#[path = "../temporal_resolve/fixtures.rs"]
mod fixtures;
#[allow(dead_code)]
#[path = "../temporal_resolve/images.rs"]
mod images;
#[path = "../temporal_resolve/replay.rs"]
mod replay;
#[path = "../rebased/arena.rs"]
mod arena;

use fixtures::PASS;
use pengvin_gpu::vk::ffi::*;
use pengvin_gpu::vk::harness::Runner;
use pengvin_gpu::vk::{NativeImage, VkContext, VkError};
use replay::Arena;
use pengvin_shader::indexed_abi::{
    BINDING_SAMPLED_BASE, BINDING_SAMPLERS, BINDING_STORAGE_BASE, NUM_F32, NUM_U32, SDIM_2D,
    TOTAL_BINDINGS, UDIM_2D, encode_image_handle, sampled_binding, storage_binding,
};
use sha2::{Digest, Sha256};
use std::ptr::null;

/// Addresses in the fixtures are offsets in the rebased arena.
pub const BASE: u64 = 0;
const ARENA: usize = 65536;
const SLOTS: u32 = 64;
const SAMPLERS: [[u32; 4]; 2] = [[0x92, 0x00c0_0000, 0x1400_0000, 0], [0x92, 0x00c0_0000, 0x1450_0000, 0]];

fn num_class(dxgi: u32) -> u32 {
    match dxgi {
        3 | 12 | 22 | 30 | 42 | 57 | 62 => NUM_U32,
        _ => NUM_F32,
    }
}

/// Image slots for one dispatch: handles go into the tables, views into set 0.
#[derive(Clone)]
pub struct Slots {
    next: Vec<u32>,
    views: Vec<(u32, u32, VkImageView)>,
}

impl Slots {
    fn new() -> Self {
        Self { next: vec![1; TOTAL_BINDINGS as usize], views: Vec::new() }
    }
    fn take(&mut self, binding: u32, view: VkImageView) -> u32 {
        let slot = self.next[binding as usize];
        assert!(slot < SLOTS);
        self.next[binding as usize] += 1;
        self.views.push((binding, slot, view));
        slot
    }
    pub fn sampled(&mut self, view: VkImageView, dxgi: u32) -> [u32; 8] {
        let class = num_class(dxgi);
        let slot = self.take(sampled_binding(class, SDIM_2D), view);
        encode_image_handle(SDIM_2D, class, false, false, slot, 0)
    }
    pub fn storage(&mut self, view: VkImageView, dxgi: u32) -> [u32; 8] {
        let class = num_class(dxgi);
        let slot = self.take(storage_binding(class, UDIM_2D), view);
        encode_image_handle(SDIM_2D, class, true, false, slot, 0)
    }
    fn write(&self, ctx: &VkContext, set: VkDescriptorSet) {
        for &(binding, slot, view) in &self.views {
            let storage = binding >= BINDING_STORAGE_BASE;
            let info = VkDescriptorImageInfo { sampler: VK_NULL_HANDLE, imageView: view, imageLayout: VK_IMAGE_LAYOUT_GENERAL };
            let kind = if storage { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE } else { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE };
            describe(ctx, set, (binding, slot, kind), &info, null());
        }
    }
}

fn describe(
    ctx: &VkContext,
    set: VkDescriptorSet,
    (binding, element, kind): (u32, u32, VkDescriptorType),
    image: *const VkDescriptorImageInfo,
    buffer: *const VkDescriptorBufferInfo,
) {
    let w = VkWriteDescriptorSet {
        sType: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        pNext: null(),
        dstSet: set,
        dstBinding: binding,
        dstArrayElement: element,
        descriptorCount: 1,
        descriptorType: kind,
        pImageInfo: image,
        pBufferInfo: buffer,
        pTexelBufferView: null(),
    };
    unsafe { (ctx.dev.update_descriptor_sets)(ctx.device, 1, &w, 0, null()) };
}

impl images::Bind for Slots {
    fn read(&mut self, input: &images::Input, dxgi: u32) -> [u32; 8] {
        self.sampled(input.view(), dxgi)
    }
    fn written(&mut self, _: &'static VkContext, image: &pengvin_gpu::vk::NativeImage, dxgi: u32) -> [u32; 8] {
        // The default view is sampled only; the runtime binds a typed storage view of the level.
        let range = VkImageSubresourceRange::whole(VK_IMAGE_ASPECT_COLOR_BIT, 1, 1);
        let view = image.create_custom_view(VK_IMAGE_VIEW_TYPE_2D, image.format_info.vk_format, VkComponentMapping::default(), range).unwrap();
        self.storage(view, dxgi)
    }
}

fn sampler(ctx: &VkContext, w: [u32; 4], border: bool) -> VkSampler {
    let field = |word: u32, at: u32, bits: u32| (word >> at) & ((1 << bits) - 1);
    assert_eq!(field(w[0], 0, 9), 0x92, "clamp to edge in U, V and W");
    let linear = field(w[2], 20, 2) == 1;
    assert_eq!(field(w[2], 22, 2), field(w[2], 20, 2));
    let filter = if linear { VK_FILTER_LINEAR } else { VK_FILTER_NEAREST };
    let address = if border { VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER } else { VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE };
    let ci = VkSamplerCreateInfo {
        sType: VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        pNext: null(),
        flags: 0,
        magFilter: filter,
        minFilter: filter,
        mipmapMode: VK_SAMPLER_MIPMAP_MODE_NEAREST,
        addressModeU: address,
        addressModeV: address,
        addressModeW: address,
        mipLodBias: 0.0,
        anisotropyEnable: 0,
        maxAnisotropy: 1.0,
        compareEnable: 0,
        compareOp: VK_COMPARE_OP_NEVER,
        minLod: field(w[1], 0, 12) as f32 / 256.0,
        maxLod: field(w[1], 12, 12) as f32 / 256.0,
        borderColor: VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
        unnormalizedCoordinates: 0,
    };
    let mut s = VK_NULL_HANDLE;
    VkError::check("vkCreateSampler", unsafe { (ctx.dev.create_sampler)(ctx.device, &ci, null(), &mut s) }).unwrap();
    s
}

/// Set 0 as the runtime lays it out: globals, samplers, sampled and storage arrays, and a pipeline
/// layout defined like the runner's, so it is compatible for binding and push constants.
fn create_set(ctx: &'static VkContext) -> (arena::Arena, VkPipelineLayout) {
    let mut arrays = vec![(BINDING_SAMPLERS, VK_DESCRIPTOR_TYPE_SAMPLER, SLOTS)];
    for b in BINDING_SAMPLED_BASE..TOTAL_BINDINGS {
        let t = if b < BINDING_STORAGE_BASE { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE } else { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE };
        arrays.push((b, t, SLOTS));
    }
    let memory = arena::Arena::new(ctx, &[], ARENA as u64, VK_SHADER_STAGE_COMPUTE_BIT, &arrays).unwrap();
    let set = memory.set;
    // TR_SWAP_SAMPLERS puts the linear clamp at slot 2 and the nearest clamp at slot 3.
    // TR_BORDER_SLOT=N gives slot N the same filter with clamp-to-border addressing.
    let border: Option<u32> = std::env::var("TR_BORDER_SLOT").ok().map(|v| v.parse().unwrap());
    for (k, s) in SAMPLERS.iter().enumerate() {
        let slot = if std::env::var_os("TR_SWAP_SAMPLERS").is_some() { 3 - k as u32 } else { k as u32 + 2 };
        let info = VkDescriptorImageInfo { sampler: sampler(ctx, *s, border == Some(slot)), imageView: VK_NULL_HANDLE, imageLayout: VK_IMAGE_LAYOUT_UNDEFINED };
        describe(ctx, set, (BINDING_SAMPLERS, slot, VK_DESCRIPTOR_TYPE_SAMPLER), &info, null());
    }
    let range = VkPushConstantRange { stageFlags: VK_SHADER_STAGE_COMPUTE_BIT, offset: 0, size: 256 };
    let pli = VkPipelineLayoutCreateInfo {
        sType: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        pNext: null(),
        flags: 0,
        setLayoutCount: 1,
        pSetLayouts: &memory.layout,
        pushConstantRangeCount: 1,
        pPushConstantRanges: &range,
    };
    let mut pipeline_layout = VK_NULL_HANDLE;
    VkError::check("vkCreatePipelineLayout", unsafe { (ctx.dev.create_pipeline_layout)(ctx.device, &pli, null(), &mut pipeline_layout) }).unwrap();
    (memory, pipeline_layout)
}

fn module(path: &str) -> Vec<u32> {
    let bytes = std::fs::read(path).unwrap();
    let words = replay::words(&bytes);
    assert_eq!(words[0], 0x0723_0203);
    println!("{path}: {} words, SHA-256 {:x}", words.len(), Sha256::digest(&bytes));
    words
}

struct Replay<'a> {
    r: &'a Runner,
    memory: &'a arena::Arena,
    layout: VkPipelineLayout,
    qpool: VkQueryPool,
}

impl Arena for Replay<'_> {
    const INDEXED: bool = true;
    type Slots = Slots;
    fn runner(&self) -> &Runner {
        self.r
    }
    fn slots(&self) -> Slots {
        Slots::new()
    }
    fn submit(&self, pipe: VkPipeline, d: &[u32], slots: &Slots, groups: [u32; 3]) -> bool {
        slots.write(self.r.context(), self.memory.set);
        assert!(std::mem::size_of_val(d) <= ARENA);
        unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), self.memory.mapped().cast::<u32>(), d.len()) };
        self.r.dispatch_title_readback(pipe, &replay::push(), groups, self.memory.set).unwrap();
        let after = unsafe { std::slice::from_raw_parts(self.memory.mapped().cast::<u32>(), d.len()) };
        after == d
    }
    fn mip_view(&self, slots: &mut Slots, incident: &NativeImage, base: u32) -> [u32; 8] {
        let range = VkImageSubresourceRange { aspectMask: VK_IMAGE_ASPECT_COLOR_BIT, baseMipLevel: base, levelCount: 5 - base, baseArrayLayer: 0, layerCount: 1 };
        let view = incident.create_custom_view(VK_IMAGE_VIEW_TYPE_2D, incident.format_info.vk_format, VkComponentMapping::default(), range).unwrap();
        slots.sampled(view, 67)
    }
    fn sample(&self, pipe: VkPipeline, groups: [u32; 3], name: &str, _: bool) -> Vec<f64> {
        vec![time_us(self, pipe, groups, if name == "clear" { 64 } else { 16 })]
    }
    fn patch(&self, d: &mut [u32]) {
        if std::env::var_os("TR_CLASS_WITNESS").is_some() {
            // Relabel the R8_UINT history handle as F32: both modules must read the F32 binding at the same slot.
            let at = (PASS + 0x80) / 4;
            assert_eq!(d[at] >> 4 & 3, 1);
            d[at] &= !0x30;
        }
        if let Ok(v) = std::env::var("TR_WRONG_VIEW") {
            // Point one input at another bound view of the same class: 1 moves the R8_UINT
            // history (0x80) to 0xc0, 2 moves the depth history (0x20) to the normals (0x1c0).
            let (from, to) = match v.as_str() {
                "1" => (0xc0, 0x80),
                "2" => (0x1c0, 0x20),
                _ => panic!("TR_WRONG_VIEW is 1 or 2"),
            };
            let (from, to) = ((PASS + from) / 4, (PASS + to) / 4);
            assert_eq!(d[from] >> 4 & 3, d[to] >> 4 & 3, "same class");
            assert_ne!(d[from + 1], d[to + 1]);
            d[to + 1] = d[from + 1];
        }
    }
    fn ages(&self) -> bool {
        !["TR_CLASS_WITNESS", "TR_BORDER_SLOT", "TR_SWAP_SAMPLERS", "TR_WRONG_VIEW"].iter().any(|v| std::env::var_os(v).is_some())
    }
    fn dump(&self) -> bool {
        std::env::var_os("TR_DUMP").is_some()
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(args.len() >= 2, "STOCK.spv CANDIDATE.spv [--random N] [--edges] [--mip N] [--mip-witness] [--time] [--candidate-first]");
    let (mut count, mut mip, mut timing, mut edges, mut witness, mut candidate_first) = (32, 0, false, false, false, false);
    let mut it = args[2..].iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--random" => count = it.next().unwrap().parse().unwrap(),
            "--mip" => mip = it.next().unwrap().parse().unwrap(),
            "--time" => timing = true,
            "--edges" => edges = true,
            "--mip-witness" => witness = true,
            "--candidate-first" => candidate_first = true,
            _ => panic!("unknown argument {a}"),
        }
    }
    assert!(mip <= 3 && count <= 65536);
    assert!(!timing || (mip == 0 && !edges), "timings use the fixed mip zero inputs");
    let shaders = [module(&args[0]), module(&args[1])];
    assert!(shaders[0] != shaders[1], "translator required for comparison");

    let ctx = VkContext::global().unwrap();
    let target = ctx.host().shader_target().unwrap();
    println!("{} {target:?}", ctx.device_name);
    let (memory, layout) = create_set(ctx);
    let r = Runner::with_set_layouts(ctx, &[memory.layout]).unwrap();
    let mut pipelines = [VK_NULL_HANDLE; 2];
    let order = if candidate_first { [1, 0] } else { [0, 1] };
    println!("pipeline creation order: {order:?}");
    for i in order {
        pipelines[i] = r.pipeline_for_target(&shaders[i], false, &target).unwrap();
    }
    let qpi = VkQueryPoolCreateInfo {
        sType: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        pNext: null(),
        flags: 0,
        queryType: VK_QUERY_TYPE_TIMESTAMP,
        queryCount: 2,
        pipelineStatistics: 0,
    };
    let mut qpool = VK_NULL_HANDLE;
    VkError::check("vkCreateQueryPool", unsafe { (ctx.dev.create_query_pool)(ctx.device, &qpi, null(), &mut qpool) }).unwrap();
    let rp = Replay { r: &r, memory: &memory, layout, qpool };
    if witness {
        let stock = replay::mip_witness(&rp, pipelines[0], "stock");
        let candidate = replay::mip_witness(&rp, pipelines[1], "candidate");
        replay::same("both mip states", &stock, &candidate);
        return;
    }
    let cases = if timing { fixtures::timed() } else { fixtures::cases(count, edges) };
    let mut compared = 0usize;
    for (i, &case) in cases.iter().enumerate() {
        let reference = replay::compare(&rp, pipelines, case, i, mip, timing);
        compared += reference.iter().map(Vec::len).sum::<usize>();
        if std::env::var_os("TR_HASH").is_some() {
            let mut h = Sha256::new();
            for r in &reference {
                h.update(r);
            }
            println!("HASH {i} {:x}", h.finalize());
        }
    }
    for p in pipelines {
        r.destroy(p);
    }
    unsafe { (ctx.dev.destroy_query_pool)(ctx.device, qpool, null()) };
    println!("{} cases matched, {compared} bytes, input mip {mip}", cases.len());
}

/// GPU microseconds per dispatch over `n` dispatches in one submission.
fn time_us(rp: &Replay, pipe: VkPipeline, groups: [u32; 3], n: u32) -> f64 {
    let ctx = rp.r.context();
    let push = replay::push();
    let layout = rp.layout;
    ctx.submit_one_shot(ctx.compute_queue(), |cmd| {
        unsafe {
            (ctx.dev.cmd_reset_query_pool)(cmd, rp.qpool, 0, 2);
            (ctx.dev.cmd_bind_pipeline)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            (ctx.dev.cmd_bind_descriptor_sets)(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &rp.memory.set, 0, null());
            (ctx.dev.cmd_push_constants)(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 256, push.as_ptr().cast());
            (ctx.dev.cmd_write_timestamp2)(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, rp.qpool, 0);
            for _ in 0..n {
                (ctx.dev.cmd_dispatch)(cmd, groups[0], groups[1], groups[2]);
                let mb = VkMemoryBarrier2::between(
                    (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT),
                    (VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT),
                );
                ctx.barriers(cmd, &[mb], &[], &[]);
            }
            (ctx.dev.cmd_write_timestamp2)(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, rp.qpool, 1);
        }
        Ok(())
    })
    .unwrap();
    let mut ts = [0u64; 2];
    VkError::check("vkGetQueryPoolResults", unsafe {
        (ctx.dev.get_query_pool_results)(ctx.device, rp.qpool, 0, 2, 16, ts.as_mut_ptr().cast(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT)
    })
    .unwrap();
    ts[1].wrapping_sub(ts[0]) as f64 * f64::from(ctx.properties.limits.timestamp_period) / 1000.0 / f64::from(n)
}
