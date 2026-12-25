use super::{
    bridge::{Op, Tensor, View},
    programs::Kernel,
    *,
};
use crate::vk::context::Sampler;
use crate::vk::compute::Compute as Pass;
use crate::vk::{VkBufferAlloc, VkError};
use std::ptr::null;

struct Pipeline {
    pass: Pass,
    sampler: Option<Sampler<'static>>,
}

/// `bgra`: the generated image is BGRA, which SPIR-V has no name for, so the four-channel images go untyped.
fn typed_outputs(words: &[u32], hdr: bool, bgra: bool) -> Vec<u32> {
    let mut code = words.to_vec();
    let mut at = 5;
    let mut extended = false;
    let mut need_extended = false;
    let mut untyped = false;
    while at < code.len() {
        let op = code[at] & 65535;
        if op == 17 && code[at + 1] == 49 {
            extended = true;
        }
        if op == 25 && code[at + 7] == 2 {
            match code[at + 8] {
                25 => code[at + 8] = 27,
                1 if hdr => {
                    code[at + 8] = 11;
                    need_extended = true;
                }
                1 if bgra => {
                    code[at + 8] = 0;
                    untyped = true;
                }
                1 => code[at + 8] = 4,
                _ => (),
            }
        }
        at += (code[at] >> 16) as usize;
    }
    if need_extended && !extended {
        code.splice(5..5, [0x20011, 49]);
    }
    if untyped {
        // StorageImageReadWithoutFormat and StorageImageWriteWithoutFormat; naming one twice is allowed.
        code.splice(5..5, [0x20011, 55, 0x20011, 56]);
    }
    code
}

impl Pipeline {
    fn new(ctx: &'static VkContext, kernel: &Kernel, hdr: bool, bgra: bool) -> Result<Self, VkError> {
        let program = kernel.program;
        let push = VkPushConstantRange {
            stageFlags: VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: program.push,
        };
        let bindings: Vec<_> = program.bindings.iter()
            .map(|&(slot, kind)| binding(slot, kind, VK_SHADER_STAGE_COMPUTE_BIT))
            .collect();
        let layout = ctx.push_layout(&bindings, &[push])?;
        let sampler = if let Some(s) = kernel.sampler {
            let info = VkSamplerCreateInfo {
                sType: VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
                magFilter: (s.filter >> 2) & 1,
                minFilter: (s.filter >> 4) & 1,
                mipmapMode: s.filter & 1,
                addressModeU: s.address_u - 1,
                addressModeV: s.address_v - 1,
                addressModeW: s.address_w - 1,
                minLod: s.min_lod,
                maxLod: s.max_lod,
                mipLodBias: s.mip_lod_bias,
                borderColor: s.border_color * 2,
                ..unsafe { std::mem::zeroed() }
            };
            Some(ctx.sampler(&info)?)
        } else {
            None
        };
        let pass = Pass::new(layout, &typed_outputs(&program.words, hdr, bgra))?;
        Ok(Self { pass, sampler })
    }
}

pub(super) struct Compute {
    ctx: &'static VkContext,
    hdr: bool,
    bgra: bool,
    pipelines: BTreeMap<u32, Pipeline>,
    images: BTreeMap<usize, OwnImage>,
    arrays: BTreeMap<usize, VkImageView>,
    buffers: BTreeMap<usize, VkBufferAlloc>,
    upload: Option<VkBufferAlloc>,
    retime: Option<Op>,
}
impl Drop for Compute {
    fn drop(&mut self) {
        for &view in self.arrays.values() {
            unsafe { (self.ctx.dev.destroy_image_view)(self.ctx.device, view, null()) }
        }
    }
}

impl Compute {
    pub fn new(ctx: &'static VkContext, hdr: bool, bgra: bool) -> Self {
        Self {
            ctx,
            hdr,
            bgra,
            pipelines: BTreeMap::new(),
            images: BTreeMap::new(),
            arrays: BTreeMap::new(),
            buffers: BTreeMap::new(),
            upload: None,
            retime: None,
        }
    }
    fn buffer(&self, n: u64, usage: u32, source: &[u8]) -> Result<VkBufferAlloc, VkError> {
        let mut memory = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        if !source.is_empty() {
            memory |= VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        }
        let b = self
            .ctx
            .create_buffer(n, usage, memory, false)
            .or_else(|e| {
                if source.is_empty() {
                    Err(e)
                } else {
                    self.ctx.create_buffer(
                        n,
                        usage,
                        memory & !VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                        false,
                    )
                }
            })?;
        if !source.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(source.as_ptr(), b.mapped, source.len());
                b.mapped
                    .add(source.len())
                    .write_bytes(0, n as usize - source.len())
            }
        }
        Ok(b)
    }
    fn allocate(&mut self, views: &[View], tensors: &[Tensor]) -> Result<(), String> {
        for &View { index, array } in views {
            if index < 8 {
                continue;
            }
            let t = tensors.get(index - 8).ok_or("unknown XeFG tensor")?;
            if t.format == 0 {
                if self.buffers.contains_key(&index) {
                    continue;
                }
                let n = t.size[0] as u64;
                if n == 0 || t.data.len() as u64 > n {
                    return Err("invalid XeFG tensor size".into());
                }
                let b = self
                    .buffer(
                        n,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                            | VK_BUFFER_USAGE_TRANSFER_DST_BIT
                            | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                        &t.data,
                    )
                    .map_err(|e| e.to_string())?;
                self.buffers.insert(index, b);
            } else {
                if let std::collections::btree_map::Entry::Vacant(entry) = self.images.entry(index)
                {
                    let format = match t.format {
                        28 => VK_FORMAT_R8G8B8A8_UNORM,
                        24 => VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                        3 => VK_FORMAT_R32G32B32A32_UINT,
                        17 => VK_FORMAT_R32G32_UINT,
                        52 => VK_FORMAT_R8G8_SINT,
                        61 => VK_FORMAT_R8_UNORM,
                        41 => VK_FORMAT_R32_SFLOAT,
                        f => return Err(format!("unsupported XeFG tensor format {f}")),
                    };
                    let mut usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
                    if t.data.is_empty() {
                        usage |= VK_IMAGE_USAGE_STORAGE_BIT;
                    }
                    let img = OwnImage::layers(
                        self.ctx,
                        t.size,
                        format,
                        usage,
                        VK_IMAGE_ASPECT_COLOR_BIT,
                        "XeFG tensor",
                        t.layers,
                    )?;
                    entry.insert(img);
                    if !t.data.is_empty() {
                        if self.upload.is_some() {
                            return Err("XeFG: unexpected second noise texture".into());
                        }
                        self.upload = Some(
                            self.buffer(
                                t.data.len() as u64,
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                &t.data,
                            )
                            .map_err(|e| e.to_string())?,
                        );
                    }
                }
                if array && t.layers == 1 && !self.arrays.contains_key(&index) {
                    let img = &self.images[&index];
                    let info = VkImageViewCreateInfo {
                        sType: VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                        pNext: null(),
                        flags: 0,
                        image: img.image,
                        viewType: VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                        format: if img.format == VK_FORMAT_R8G8_SINT {
                            VK_FORMAT_R8G8_UINT
                        } else {
                            img.format
                        },
                        components: VkComponentMapping::default(),
                        subresourceRange: img.range(),
                    };
                    let mut view = 0;
                    VkError::check("XeFG tensor view", unsafe {
                        (self.ctx.dev.create_image_view)(self.ctx.device, &info, null(), &mut view)
                    })
                    .map_err(|e| e.to_string())?;
                    self.arrays.insert(index, view);
                }
            }
        }
        Ok(())
    }
    fn init(
        &mut self,
        cmd: VkCommandBuffer,
        tensors: Vec<Tensor>,
        ops: &[Op],
    ) -> Result<(), String> {
        for op in ops {
            match op {
                Op::Run(dispatch) => {
                    let kernel = &dispatch.kernel;
                    let views = &dispatch.views;
                    self.allocate(views, &tensors)?;
                    if let std::collections::btree_map::Entry::Vacant(e) =
                        self.pipelines.entry(kernel.program.id)
                    {
                        e.insert(
                            Pipeline::new(self.ctx, kernel, self.hdr, self.bgra).map_err(|e| e.to_string())?,
                        );
                    }
                }
                Op::Clear(index) => self.allocate(
                    &[View {
                        index: *index,
                        array: false,
                    }],
                    &tensors,
                )?,
            }
        }
        let images: Vec<_> = self
            .images
            .values()
            .filter_map(OwnImage::to_general)
            .collect();
        barrier(self.ctx, cmd, &images);
        for (&i, img) in &self.images {
            if tensors[i - 8].data.is_empty() {
                unsafe {
                    (self.ctx.dev.cmd_clear_color_image)(
                        cmd,
                        img.image,
                        VK_IMAGE_LAYOUT_GENERAL,
                        &VkClearColorValue { float32: [0.; 4] },
                        1,
                        &img.range(),
                    )
                };
                continue;
            }
            let upload = self.upload.as_ref().ok_or("XeFG: missing noise texture")?;
            let region = buffer_region(0, VK_IMAGE_ASPECT_COLOR_BIT, img.size);
            unsafe { self.ctx.buffer_to_image(cmd, upload.buffer, (img.image, VK_IMAGE_LAYOUT_GENERAL), &[region]) };
        }
        for (&i, b) in &self.buffers {
            if tensors[i - 8].data.is_empty() {
                unsafe { (self.ctx.dev.cmd_fill_buffer)(cmd, b.buffer, 0, VK_WHOLE_SIZE, 0) }
            }
        }
        tracing::info!(
            programs = self.pipelines.len(),
            ops = ops.len(),
            buffers = self.buffers.len(),
            images = self.images.len(),
            "XeFG: Vulkan graph ready"
        );
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        cmd: VkCommandBuffer,
        external: [VkImageView; 8],
        ops: &mut [Op],
        tensors: Vec<Tensor>,
        count: usize,
        pen: &Pen,
        mut emit: impl FnMut(),
    ) -> Result<(), String> {
        if !tensors.is_empty() {
            if !self.pipelines.is_empty() {
                return Err("XeFG attempted to replace live tensors".into());
            }
            self.init(cmd, tensors, ops)?;
        }
        if count == 1 {
            self.encode(cmd, external, ops, pen)?;
            emit();
            return Ok(());
        }
        let (shared, frames, motion) = flow::Motion::split(ops)?;
        let size = self
            .buffers
            .get(&motion.input)
            .ok_or("XeFG: missing optical flow")?
            .size;
        if size < motion.bytes() {
            return Err("XeFG: truncated optical flow".into());
        }
        if let Some(Op::Run(d)) = &self.retime {
            if d.push[..3] != motion.grid || d.views[0].index != motion.input {
                return Err("XeFG: optical flow changed within a batch".into());
            }
        } else {
            let pass = motion.pass();
            let Op::Run(d) = &pass else { unreachable!() };
            let pipeline =
                Pipeline::new(self.ctx, &d.kernel, self.hdr, self.bgra).map_err(|e| e.to_string())?;
            let buffer = self
                .buffer(size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &[])
                .map_err(|e| e.to_string())?;
            self.pipelines.insert(d.kernel.program.id, pipeline);
            self.buffers.insert(flow::OUTPUT, buffer);
            self.retime = Some(pass);
        }
        self.encode(cmd, external, shared, pen)?;
        for k in 1..=count {
            if k > 1 {
                self.encode(cmd, external, &[Op::Clear(motion.depth)], pen)?;
            }
            let t = k as f32 / (count + 1) as f32;
            let pass = self.retime.as_mut().unwrap();
            motion.position(frames, pass, t);
            if t != 0.5 {
                self.encode(cmd, external, self.retime.as_slice(), pen)?;
            }
            self.encode(cmd, external, frames, pen)?;
            emit();
        }
        Ok(())
    }
    fn encode(
        &self,
        cmd: VkCommandBuffer,
        external: [VkImageView; 8],
        ops: &[Op],
        pen: &Pen,
    ) -> Result<(), String> {
        let vk = &self.ctx.dev;
        for op in ops {
            pen.rest(cmd);
            barrier(self.ctx, cmd, &[]);
            let (kernel, groups, views, push) = match op {
                Op::Clear(i) => {
                    let b = self.buffers.get(i).ok_or("missing XeFG clear buffer")?;
                    unsafe { (vk.cmd_fill_buffer)(cmd, b.buffer, 0, VK_WHOLE_SIZE, 0) };
                    continue;
                }
                Op::Run(d) => (&d.kernel, d.groups, &d.views, &d.push),
            };
            let program = kernel.program;
            let p = self
                .pipelines
                .get(&program.id)
                .ok_or("unexpected XeFG kernel")?;
            let mut images: [VkDescriptorImageInfo; 17] = unsafe { std::mem::zeroed() };
            let mut buffers: [VkDescriptorBufferInfo; 17] = unsafe { std::mem::zeroed() };
            let mut writes: [VkWriteDescriptorSet; 17] = unsafe { std::mem::zeroed() };
            for (i, (&(binding, kind), &View { index, array })) in
                program.bindings.iter().zip(views).enumerate()
            {
                let w = &mut writes[i];
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                w.dstBinding = binding;
                w.descriptorCount = 1;
                w.descriptorType = kind;
                match kind {
                    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER | VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER => {
                        let b = self.buffers.get(&index).ok_or_else(|| {
                            format!("XeFG: missing buffer {index} for {}:{binding}", program.id)
                        })?;
                        buffers[i] = VkDescriptorBufferInfo {
                            buffer: b.buffer,
                            offset: 0,
                            range: b.size,
                        };
                        w.pBufferInfo = &buffers[i];
                    }
                    VK_DESCRIPTOR_TYPE_SAMPLER => {
                        images[i].sampler = p.sampler.as_ref().ok_or("XeFG: no sampler")?.raw;
                        w.pImageInfo = &images[i];
                    }
                    _ => {
                        let view = if index < 8 {
                            external[index]
                        } else if array && self.arrays.contains_key(&index) {
                            self.arrays[&index]
                        } else {
                            self.images.get(&index).map_or(0, |img| img.view)
                        };
                        if view == 0 {
                            return Err(format!(
                                "XeFG: missing view {index} for {}:{binding}",
                                program.id
                            ));
                        }
                        images[i].imageView = view;
                        images[i].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                        w.pImageInfo = &images[i];
                    }
                }
            }
            pen.own(cmd, *b"XeFG", program.id);
            unsafe {
                p.pass.dispatch(cmd, &writes[..views.len()], &push[..program.push as usize / 4], groups);
            }
        }
        Ok(())
    }
}
