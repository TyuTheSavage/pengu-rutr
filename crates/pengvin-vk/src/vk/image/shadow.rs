use super::*;

type CreatePair =
    unsafe extern "system" fn(VkDevice, *const VkImageCreateInfo, *mut VkImage) -> VkResult;

struct Shared<const N: usize> {
    ctx: &'static VkContext,
    images: [VkImage; N],
    descs: [NativeImageDesc; N],
    info: [FormatInfo; N],
    params: [CreateParams; N],
    reqs: [VkMemoryRequirements; N],
}

fn shared_by(formats: &[u32]) -> Option<&'static std::ffi::CStr> {
    match formats {
        [55, 56] | [40, 41] => Some(c"vkCreateShadowPairPENGVIN"),
        [118, 41, 62] => Some(c"vkCreateDepthPlanesPENGVIN"),
        _ => None,
    }
}

impl<const N: usize> Drop for Shared<N> {
    fn drop(&mut self) {
        for &image in &self.images {
            if image != VK_NULL_HANDLE {
                unsafe { (self.ctx.dev.destroy_image)(self.ctx.device, image, std::ptr::null()) };
            }
        }
    }
}

impl<const N: usize> Shared<N> {
    fn create(ctx: &'static VkContext, descs: [NativeImageDesc; N]) -> Option<Self> {
        let entry = shared_by(&descs.map(|desc| desc.dxgi_format))?;
        if descs[0].image_type != VK_IMAGE_TYPE_2D
            || descs[0].mip_levels != 1
            || descs[0].samples != VK_SAMPLE_COUNT_1_BIT
        {
            return None;
        }
        // SAFETY: this entry and the matching signature are private to the patched driver.
        let create = unsafe {
            let proc = (ctx.inst.get_device_proc_addr)(ctx.device, entry.as_ptr())?;
            std::mem::transmute::<PFN_vkVoidFunction, CreatePair>(proc)
        };
        if descs.iter().any(|desc| dxgi_format_info(desc.dxgi_format).is_none()) {
            return None;
        }
        let info = descs.map(|desc| dxgi_format_info(desc.dxgi_format).unwrap());
        let params: [_; N] =
            std::array::from_fn(|i| NativeImage::compute_create_params(&descs[i], info[i], true));
        if params.iter().any(|p| p.view_format_count != 0) {
            return None;
        }
        let ci: [_; N] = std::array::from_fn(|i| {
            let p = params[i];
            NativeImage::make_image_create_info(
                &descs[i],
                info[i],
                p.flags,
                p.usage,
                p.tiling,
                std::ptr::null(),
                &ctx.shared_families,
            )
        });
        let mut images = [VK_NULL_HANDLE; N];
        // SAFETY: both arrays have as many elements as the entry takes. On failure the driver owns the cleanup.
        let result = unsafe { create(ctx.device, ci.as_ptr(), images.as_mut_ptr()) };
        if result != VK_SUCCESS {
            static FIRST_REFUSAL: std::sync::Once = std::sync::Once::new();
            FIRST_REFUSAL.call_once(|| {
                tracing::debug!(
                    result,
                    width = descs[0].width,
                    height = descs[0].height,
                    layers = descs[0].array_layers,
                    format = descs[0].dxgi_format,
                    "the driver declined to share a depth with the textures compute writes, keeping separate images"
                );
            });
            return None;
        }
        let reqs = images.map(|image| {
            let mut r = VkMemoryRequirements::default();
            unsafe { (ctx.dev.get_image_memory_requirements)(ctx.device, image, &mut r) };
            r
        });
        Some(Self { ctx, images, descs, info, params, reqs })
    }

    fn fits(&self, held: &ImageMemory) -> bool {
        held.is_aliasable() && self.bound_at(held.offset, held.size, held.memory_type)
    }

    fn bound_at(&self, offset: u64, room: u64, kind: u32) -> bool {
        self.reqs.iter().all(|r| {
            r.memoryTypeBits & (1 << kind) != 0 && offset.is_multiple_of(r.alignment.max(1)) && r.size <= room
        })
    }

    fn bind(
        mut self,
        memory: VkDeviceMemory,
        offset: u64,
        room: u64,
        kind: u32,
        allocation: Option<ImageMemory>,
    ) -> Option<[NativeImage; N]> {
        if !self.bound_at(offset, room, kind) {
            return None;
        }
        let ctx = self.ctx;
        let made = std::array::from_fn(|i| {
            if unsafe { (ctx.dev.bind_image_memory)(ctx.device, self.images[i], memory, offset) }
                != VK_SUCCESS
            {
                return None;
            }
            // finish_init destroys the image on failure.
            let image = std::mem::replace(&mut self.images[i], VK_NULL_HANDLE);
            NativeImage::finish_init(
                ctx,
                image,
                memory,
                offset,
                self.reqs[i].size,
                allocation.clone(),
                self.descs[i],
                self.info[i],
                self.params[i],
            )
            .ok()
        });
        made.iter().all(Option::is_some).then(|| made.map(Option::unwrap))
    }

    fn allocate(&self, siblings: &[NativeImageDesc]) -> Option<ImageMemory> {
        let ctx = self.ctx;
        let one_shape = siblings.is_empty();
        let siblings = siblings.iter().map(|desc| NativeImage::query_memory_requirements(ctx, desc, true).ok());
        let mut group = self.reqs[0];
        for r in siblings.chain(self.reqs[1..].iter().copied().map(Some)) {
            let r = r?;
            group.size = group.size.max(r.size);
            group.alignment = group.alignment.max(r.alignment);
            group.memoryTypeBits &= r.memoryTypeBits;
        }
        let usage = spill_use(&self.descs[0], &self.params[0]);
        let alone = one_shape.then(|| crate::vk::memory::allocate_alone(ctx, self.images[0], &group, usage)).flatten();
        let allocation = match alone {
            Some(alone) => alone,
            None => {
                let mut allocation = crate::vk::memory::allocate_card_only(ctx, &group, usage)
                    .or_else(|| crate::vk::memory::allocate(ctx, &group, usage).ok())?;
                allocation.mark_aliasable();
                allocation
            }
        };
        let tally = Tally::record(false, allocation.size, || layout_sum(&self.descs[0], self.info[0], &self.reqs[0]));
        Some(ImageMemory::new(allocation, tally))
    }
}

impl NativeImage {
    pub fn shadow_pair(
        ctx: &'static VkContext,
        descs: [NativeImageDesc; 2],
        memory: VkDeviceMemory,
        offset: u64,
        room: u64,
        kind: u32,
    ) -> Option<[Self; 2]> {
        Shared::create(ctx, descs)?.bind(memory, offset, room, kind, None)
    }

    pub fn own_shared_depth<const N: usize>(
        ctx: &'static VkContext,
        descs: [NativeImageDesc; N],
        siblings: &[NativeImageDesc],
        of: Option<ImageMemory>,
    ) -> Option<[Self; N]> {
        let shared = Shared::create(ctx, descs)?;
        let held = of.filter(|held| shared.fits(held)).or_else(|| shared.allocate(siblings))?;
        let (memory, offset, room, kind) = (held.memory, held.offset, held.size, held.memory_type);
        shared.bind(memory, offset, room, kind, Some(held))
    }

    pub fn held_shadow_pair(
        ctx: &'static VkContext,
        descs: [NativeImageDesc; 2],
    ) -> Option<[Self; 2]> {
        let pair = Shared::create(ctx, descs)?;
        let [depth, storage] = &pair.reqs;
        let both = VkMemoryRequirements {
            size: depth.size.max(storage.size),
            alignment: depth.alignment.max(storage.alignment),
            memoryTypeBits: depth.memoryTypeBits & storage.memoryTypeBits,
        };
        if both.memoryTypeBits == 0 {
            return None;
        }
        let usage = spill_use(&descs[1], &pair.params[1]);
        let mut allocation = super::super::memory::allocate(ctx, &both, usage).ok()?;
        allocation.mark_aliasable();
        let tally = Tally::record(false, allocation.size, || layout_sum(&descs[1], pair.info[1], storage));
        let block = ImageMemory::new(allocation, tally);
        let (memory, offset, room, kind) = (block.memory, block.offset, block.size, block.memory_type);
        pair.bind(memory, offset, room, kind, Some(block))
    }
}
