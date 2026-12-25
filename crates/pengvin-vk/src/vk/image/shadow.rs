use super::*;

type CreatePair =
    unsafe extern "system" fn(VkDevice, *const VkImageCreateInfo, *mut VkImage) -> VkResult;

struct Pair {
    ctx: &'static VkContext,
    images: [VkImage; 2],
    descs: [NativeImageDesc; 2],
    info: [FormatInfo; 2],
    params: [CreateParams; 2],
    reqs: [VkMemoryRequirements; 2],
}

impl Drop for Pair {
    fn drop(&mut self) {
        for &image in &self.images {
            if image != VK_NULL_HANDLE {
                unsafe { (self.ctx.dev.destroy_image)(self.ctx.device, image, std::ptr::null()) };
            }
        }
    }
}

impl Pair {
    fn create(ctx: &'static VkContext, descs: [NativeImageDesc; 2]) -> Option<Self> {
        if descs[0].dxgi_format != 55
            || descs[1].dxgi_format != 56
            || descs[0].image_type != VK_IMAGE_TYPE_2D
            || descs[0].mip_levels != 1
            || descs[0].samples != VK_SAMPLE_COUNT_1_BIT
        {
            return None;
        }
        // SAFETY: this entry and the matching signature are private to the patched driver.
        let create = unsafe {
            let proc =
                (ctx.inst.get_device_proc_addr)(ctx.device, c"vkCreateShadowPairPENGVIN".as_ptr())?;
            std::mem::transmute::<PFN_vkVoidFunction, CreatePair>(proc)
        };
        let info = [
            dxgi_format_info(descs[0].dxgi_format)?,
            dxgi_format_info(descs[1].dxgi_format)?,
        ];
        let params: [_; 2] =
            std::array::from_fn(|i| NativeImage::compute_create_params(&descs[i], info[i], true));
        if params.iter().any(|p| p.view_format_count != 0) {
            return None;
        }
        let ci: [_; 2] = std::array::from_fn(|i| {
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
        let mut images = [VK_NULL_HANDLE; 2];
        // SAFETY: both arrays have two elements. On failure the driver owns the cleanup.
        let result = unsafe { create(ctx.device, ci.as_ptr(), images.as_mut_ptr()) };
        if result != VK_SUCCESS {
            static FIRST_REFUSAL: std::sync::Once = std::sync::Once::new();
            FIRST_REFUSAL.call_once(|| {
                tracing::debug!(
                    result,
                    width = descs[0].width,
                    height = descs[0].height,
                    layers = descs[0].array_layers,
                    "the driver declined a D16/R16 shadow pair, keeping separate images"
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

    fn bind(
        mut self,
        memory: VkDeviceMemory,
        offset: u64,
        allocation: Option<ImageMemory>,
    ) -> Option<[NativeImage; 2]> {
        let ctx = self.ctx;
        let mut owned = [allocation.clone(), allocation];
        let mut bind = |i: usize| {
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
                owned[i].take(),
                self.descs[i],
                self.info[i],
                self.params[i],
            )
            .ok()
        };
        Some([bind(0)?, bind(1)?])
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
        let pair = Pair::create(ctx, descs)?;
        if pair.reqs.iter().any(|r| {
            r.memoryTypeBits & (1 << kind) == 0
                || !offset.is_multiple_of(r.alignment.max(1))
                || r.size > room
        }) {
            return None;
        }
        pair.bind(memory, offset, None)
    }

    pub fn held_shadow_pair(
        ctx: &'static VkContext,
        descs: [NativeImageDesc; 2],
    ) -> Option<[Self; 2]> {
        let pair = Pair::create(ctx, descs)?;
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
        pair.bind(block.memory, block.offset, Some(block))
    }
}
