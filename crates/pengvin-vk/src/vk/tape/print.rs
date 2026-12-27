use super::*;

const LIVES: usize = 1 << 16;

static DIED: [AtomicU32; LIVES] = [const { AtomicU32::new(0) }; LIVES];

#[inline(always)]
fn deaths(handle: u64) -> &'static AtomicU32 {
    &DIED[(handle.wrapping_mul(0x9fb2_1c65_1e98_df25) >> 48) as usize]
}

fn died(handle: u64) {
    if handle != 0 {
        deaths(handle).fetch_add(1, Ordering::Relaxed);
    }
}

macro_rules! deaths {
    ($($name:literal $wrap:ident;)+) => {
        $(mod $wrap {
            use super::*;

            type Call = unsafe extern "system" fn(VkDevice, u64, *const c_void);

            pub static REAL: AtomicUsize = AtomicUsize::new(0);

            pub unsafe extern "system" fn over(device: VkDevice, handle: u64, host: *const c_void) {
                died(handle);
                unsafe { std::mem::transmute::<usize, Call>(REAL.load(Ordering::Relaxed))(device, handle, host) };
            }
        })+

        pub(super) fn death(name: &CStr) -> Option<(&'static AtomicUsize, usize)> {
            $(if name == $name {
                return Some((&$wrap::REAL, $wrap::over as *const () as usize));
            })+
            None
        }
    };
}

deaths! {
    c"vkDestroyImage" image;
    c"vkDestroyImageView" image_view;
    c"vkDestroyBuffer" buffer;
    c"vkDestroyBufferView" buffer_view;
    c"vkDestroySampler" sampler;
    c"vkDestroyPipeline" pipeline;
    c"vkDestroyShaderEXT" shader;
    c"vkDestroyQueryPool" query_pool;
}

#[derive(Clone, Copy, Default)]
struct End {
    shape: usize,
    words: usize,
    loose: bool,
}

#[derive(Default)]
pub struct Prints {
    shape: Vec<u64>,
    words: Vec<u32>,
    ends: Vec<End>,
}

#[derive(Clone, Copy)]
pub struct Print<'a> {
    pub shape: Option<&'a [u64]>,
    pub words: &'a [u32],
}

pub(super) struct Sink<'a> {
    shape: &'a mut Vec<u64>,
    words: &'a mut Vec<u32>,
    loose: bool,
    open: [i32; 3],
    broken: bool,
}

const RENDERING: usize = 0;
const QUERY: usize = 1;
const PREDICATE: usize = 2;

pub(super) trait Told {
    fn tell(&self, to: &mut Sink<'_>);
}

macro_rules! numbers {
    ($($ty:ty)+) => {
        $(impl Told for $ty {
            #[inline(always)]
            fn tell(&self, to: &mut Sink<'_>) {
                to.shape.push(*self as u64);
            }
        })+
    };
}

numbers! { u32 u64 usize }

impl Told for i32 {
    #[inline(always)]
    fn tell(&self, to: &mut Sink<'_>) {
        to.shape.push(u64::from(self.cast_unsigned()));
    }
}

impl Told for f32 {
    #[inline(always)]
    fn tell(&self, to: &mut Sink<'_>) {
        to.shape.push(u64::from(self.to_bits()));
    }
}

impl<T> Told for *mut T {
    fn tell(&self, to: &mut Sink<'_>) {
        to.loose = true;
    }
}

impl<T: Told, const N: usize> Told for [T; N] {
    #[inline(always)]
    fn tell(&self, to: &mut Sink<'_>) {
        for one in self {
            one.tell(to);
        }
    }
}

macro_rules! told {
    ($($ty:ident { $($field:ident)* $(; $($handle:ident)+)? $(! $($left:ident)+)? })+) => {
        $(impl Told for $ty {
            #[inline]
            fn tell(&self, to: &mut Sink<'_>) {
                let Self { $($field,)* $($($handle,)+)? $($($left: _,)+)? } = self;
                $($field.tell(to);)*
                $($(to.cite(*$handle);)+)?
            }
        })+
    };
}

told! {
    VkOffset2D { x y }
    VkExtent2D { width height }
    VkOffset3D { x y z }
    VkExtent3D { width height depth }
    VkRect2D { offset extent }
    VkViewport { x y width height minDepth maxDepth }
    VkImageSubresourceRange { aspectMask baseMipLevel levelCount baseArrayLayer layerCount }
    VkImageSubresourceLayers { aspectMask mipLevel baseArrayLayer layerCount }
    VkMemoryBarrier2 { srcStageMask srcAccessMask dstStageMask dstAccessMask ! sType pNext }
    VkBufferMemoryBarrier2 { srcStageMask srcAccessMask dstStageMask dstAccessMask srcQueueFamilyIndex dstQueueFamilyIndex offset size; buffer ! sType pNext }
    VkImageMemoryBarrier2 { srcStageMask srcAccessMask dstStageMask dstAccessMask oldLayout newLayout srcQueueFamilyIndex dstQueueFamilyIndex subresourceRange; image ! sType pNext }
    VkClearRect { rect baseArrayLayer layerCount }
    VkDescriptorImageInfo { imageLayout; sampler imageView }
    VkDescriptorBufferInfo { offset range; buffer }
    VkImageBlit2 { srcSubresource srcOffsets dstSubresource dstOffsets ! sType pNext }
    VkImageCopy2 { srcSubresource srcOffset dstSubresource dstOffset extent ! sType pNext }
    VkImageResolve { srcSubresource srcOffset dstSubresource dstOffset extent }
    VkBufferImageCopy2 { bufferOffset bufferRowLength bufferImageHeight imageSubresource imageOffset imageExtent ! sType pNext }
    VkDeviceAddressRange { address size }
    VkStridedDeviceAddressRange { address size stride }
    VkDeviceMemoryCopy { src srcFlags dst dstFlags ! sType pNext }
    VkDeviceMemoryImageCopy { range flags rowLength imageHeight subresource layout offset extent ! sType pNext }
    VkDrawIndirect2Info { range flags drawCount ! sType pNext }
    VkDrawIndirectCount2Info { range flags countRange countFlags maxDrawCount ! sType pNext }
    VkDispatchIndirect2Info { range flags ! sType pNext }
    VkMemoryMarkerInfo { stage dst flags marker ! sType pNext }
    VkBindIndexBuffer3Info { range flags indexType ! sType pNext }
    VkBufferCopy { srcOffset dstOffset size }
}

impl Told for MeshBatchDraw {
    #[inline(always)]
    fn tell(&self, to: &mut Sink<'_>) {
        let Self { address, tag: _, offset, size } = *self;
        to.shape.push(address);
        to.shape.push(u64::from(offset) | u64::from(size) << 16);
    }
}

impl Sink<'_> {
    #[inline(always)]
    fn cite(&mut self, handle: u64) {
        self.shape.extend([handle, u64::from(deaths(handle).load(Ordering::Relaxed))]);
    }

    #[inline(always)]
    unsafe fn all<T: Told>(&mut self, at: *const T, count: u32) {
        self.shape.push(u64::from(count));
        if !at.is_null() {
            unsafe { slice(at, count as usize) }.iter().for_each(|one| one.tell(self));
        }
    }

    unsafe fn bytes(&mut self, at: *const u8, count: usize) {
        self.shape.push(count as u64);
        for part in unsafe { slice(at, count) }.chunks(8) {
            let mut word = [0; 8];
            word[..part.len()].copy_from_slice(part);
            self.shape.push(u64::from_le_bytes(word));
        }
    }

    unsafe fn constants(&mut self, at: *const u8, bytes: usize) {
        let whole = unsafe { slice(at, bytes) }.as_chunks::<4>();
        self.words.extend(whole.0.iter().map(|&word| u32::from_le_bytes(word)));
        self.loose |= !whole.1.is_empty();
    }

    fn turn(&mut self, what: usize, by: i32) {
        self.open[what] += by;
        self.broken |= self.open[what] < 0;
    }

    unsafe fn attachment(&mut self, at: *const VkRenderingAttachmentInfo, depth: bool) {
        let Some(info) = (unsafe { at.as_ref() }) else { return self.shape.push(u64::MAX) };
        self.cite(info.imageView);
        if info.imageView == 0 {
            return;
        }
        info.imageLayout.tell(self);
        info.resolveMode.tell(self);
        info.resolveImageLayout.tell(self);
        info.loadOp.tell(self);
        info.storeOp.tell(self);
        self.cite(info.resolveImageView);
        if info.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR {
            unsafe { self.clear(&info.clearValue, depth) };
        }
    }

    unsafe fn clear(&mut self, value: &VkClearValue, depth: bool) {
        unsafe {
            if depth {
                value.depthStencil.depth.tell(self);
                value.depthStencil.stencil.tell(self);
            } else {
                value.color.uint32.tell(self);
            }
        }
    }

    #[inline(always)]
    unsafe fn command(&mut self, op: *const Head) {
        let kind = unsafe { (*op).kind };
        if matches!(kind, Kind::tag | Kind::plan | Kind::rows | Kind::targets) {
            return;
        }
        self.shape.push(kind as u64);
        unsafe {
            match kind {
                Kind::push_constants => {
                    let &push_constants::Args { layout, stages, offset, size, values } = args!(op, push_constants);
                    (layout, u64::from(stages), u64::from(offset) | u64::from(size) << 32).tell(self);
                    self.constants(values.cast(), size as usize);
                }
                Kind::draw_mesh_batch => {
                    let &draw_mesh_batch::Args { count, draws, words } = args!(op, draw_mesh_batch);
                    self.all(draws, count);
                    let bytes: usize = slice(draws, count as usize).iter().map(|draw| usize::from(draw.size)).sum();
                    self.constants(words.cast(), bytes);
                }
                Kind::draw_mesh_table => {
                    let &draw_mesh_table::Args { count, groups, ends } = args!(op, draw_mesh_table);
                    self.all(groups, count);
                    ends.tell(self);
                }
                Kind::draw_indirect => self.all(args!(op, draw_indirect).info, 1),
                Kind::draw_indexed_indirect => self.all(args!(op, draw_indexed_indirect).info, 1),
                Kind::draw_mesh_indirect => self.all(args!(op, draw_mesh_indirect).info, 1),
                Kind::draw_count => self.all(args!(op, draw_count).info, 1),
                Kind::draw_indexed_count => self.all(args!(op, draw_indexed_count).info, 1),
                Kind::draw_mesh_count => self.all(args!(op, draw_mesh_count).info, 1),
                Kind::dispatch_indirect => self.all(args!(op, dispatch_indirect).info, 1),
                Kind::bind_index => self.all(args!(op, bind_index).info, 1),
                Kind::bind_index_buffer => {
                    let &bind_index_buffer::Args { buffer, offset, size, kind } = args!(op, bind_index_buffer);
                    self.cite(buffer);
                    (offset, size, u64::from(kind)).tell(self);
                }
                Kind::bind_shaders => {
                    let &bind_shaders::Args { count, stages, shaders } = args!(op, bind_shaders);
                    self.all(stages, count);
                    for at in 0..count as usize {
                        self.cite(if shaders.is_null() { 0 } else { *shaders.add(at) });
                    }
                }
                Kind::bind_pipeline => {
                    let &bind_pipeline::Args { point, pipeline } = args!(op, bind_pipeline);
                    point.tell(self);
                    self.cite(pipeline);
                }
                Kind::bind_sets => {
                    let &bind_sets::Args { point, layout, first, count, sets, moved, offsets } = args!(op, bind_sets);
                    (u64::from(point), layout, u64::from(first)).tell(self);
                    self.all(sets, count);
                    self.all(offsets, moved);
                }
                Kind::push_set => {
                    let &push_set::Args { point, layout, set, count, writes } = args!(op, push_set);
                    (u64::from(point), layout, u64::from(set) | u64::from(count) << 32).tell(self);
                    for write in slice(writes, count as usize) {
                        [write.dstBinding, write.dstArrayElement].tell(self);
                        write.descriptorType.tell(self);
                        self.all(write.pImageInfo, write.descriptorCount);
                        self.all(write.pBufferInfo, write.descriptorCount);
                        for at in 0..write.descriptorCount as usize {
                            self.cite(if write.pTexelBufferView.is_null() { 0 } else { *write.pTexelBufferView.add(at) });
                        }
                    }
                }
                Kind::set_vertex_input => {}
                Kind::barrier => {
                    let info = &*args!(op, barrier).info;
                    info.dependencyFlags.tell(self);
                    self.all(info.pMemoryBarriers, info.memoryBarrierCount);
                    self.all(info.pBufferMemoryBarriers, info.bufferMemoryBarrierCount);
                    self.all(info.pImageMemoryBarriers, info.imageMemoryBarrierCount);
                }
                Kind::begin_rendering => {
                    let info = &*args!(op, begin_rendering).info;
                    self.turn(RENDERING, 1);
                    info.renderArea.tell(self);
                    [info.flags, info.layerCount, info.viewMask, info.colorAttachmentCount].tell(self);
                    for at in 0..info.colorAttachmentCount as usize {
                        self.attachment(info.pColorAttachments.add(at), false);
                    }
                    self.attachment(info.pDepthAttachment, true);
                    self.attachment(info.pStencilAttachment, true);
                }
                Kind::end_rendering => self.turn(RENDERING, -1),
                Kind::clear_attachments => {
                    let &clear_attachments::Args { count, attachments, rects, rect } = args!(op, clear_attachments);
                    for clear in slice(attachments, count as usize) {
                        [clear.aspectMask, clear.colorAttachment].tell(self);
                        self.clear(&clear.clearValue, clear.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT == 0);
                    }
                    self.all(rect, rects);
                }
                Kind::set_viewport => {
                    let &set_viewport::Args { first, count, viewports } = args!(op, set_viewport);
                    first.tell(self);
                    self.all(viewports, count);
                }
                Kind::set_scissor => {
                    let &set_scissor::Args { first, count, scissors } = args!(op, set_scissor);
                    first.tell(self);
                    self.all(scissors, count);
                }
                Kind::set_viewports => {
                    let &set_viewports::Args { count, viewports } = args!(op, set_viewports);
                    self.all(viewports, count);
                }
                Kind::set_scissors => {
                    let &set_scissors::Args { count, scissors } = args!(op, set_scissors);
                    self.all(scissors, count);
                }
                Kind::set_blend_constants => self.all(args!(op, set_blend_constants).constants, 1),
                Kind::set_sample_mask => {
                    let &set_sample_mask::Args { samples, mask } = args!(op, set_sample_mask);
                    samples.tell(self);
                    self.all(mask, samples.div_ceil(32).max(1));
                }
                Kind::set_blend_enable => {
                    let &set_blend_enable::Args { first, count, values } = args!(op, set_blend_enable);
                    first.tell(self);
                    self.all(values, count);
                }
                Kind::set_blend_equation => {
                    let &set_blend_equation::Args { first, count, values } = args!(op, set_blend_equation);
                    first.tell(self);
                    self.all(values, count);
                }
                Kind::set_write_mask => {
                    let &set_write_mask::Args { first, count, values } = args!(op, set_write_mask);
                    first.tell(self);
                    self.all(values, count);
                }
                Kind::set_fragment_shading_rate => {
                    let &set_fragment_shading_rate::Args { size, combiner_ops } = args!(op, set_fragment_shading_rate);
                    self.all(size, 1);
                    self.all(combiner_ops, 1);
                }
                Kind::shaders_wrote_depth => self.cite(args!(op, shaders_wrote_depth).depth),
                Kind::resolve_image => {
                    let &resolve_image::Args { from, from_layout, to, to_layout, count, regions } = args!(op, resolve_image);
                    self.cite(from);
                    self.cite(to);
                    from_layout.tell(self);
                    to_layout.tell(self);
                    self.all(regions, count);
                }
                Kind::clear_color_image => {
                    let &clear_color_image::Args { image, layout, color, count, ranges } = args!(op, clear_color_image);
                    self.cite(image);
                    layout.tell(self);
                    (*color).uint32.tell(self);
                    self.all(ranges, count);
                }
                Kind::blit_image => {
                    let info = &*args!(op, blit_image).info;
                    self.cite(info.srcImage);
                    self.cite(info.dstImage);
                    info.srcImageLayout.tell(self);
                    info.dstImageLayout.tell(self);
                    info.filter.tell(self);
                    self.all(info.pRegions, info.regionCount);
                }
                Kind::copy_image => {
                    let info = &*args!(op, copy_image).info;
                    self.cite(info.srcImage);
                    self.cite(info.dstImage);
                    info.srcImageLayout.tell(self);
                    info.dstImageLayout.tell(self);
                    self.all(info.pRegions, info.regionCount);
                }
                Kind::copy_image_to_buffer => {
                    let info = &*args!(op, copy_image_to_buffer).info;
                    self.cite(info.srcImage);
                    self.cite(info.dstBuffer);
                    info.srcImageLayout.tell(self);
                    self.all(info.pRegions, info.regionCount);
                }
                Kind::copy_buffer_to_image => {
                    let info = &*args!(op, copy_buffer_to_image).info;
                    self.cite(info.srcBuffer);
                    self.cite(info.dstImage);
                    info.dstImageLayout.tell(self);
                    self.all(info.pRegions, info.regionCount);
                }
                Kind::copy_memory => {
                    let info = &*args!(op, copy_memory).info;
                    self.all(info.regions, info.regionCount);
                }
                Kind::copy_memory_to_image => {
                    let info = &*args!(op, copy_memory_to_image).info;
                    self.cite(info.image);
                    self.all(info.regions, info.regionCount);
                }
                Kind::copy_image_to_memory => {
                    let info = &*args!(op, copy_image_to_memory).info;
                    self.cite(info.image);
                    self.all(info.regions, info.regionCount);
                }
                Kind::update_memory => {
                    let &update_memory::Args { range, flags, size, data } = args!(op, update_memory);
                    self.all(range, 1);
                    flags.tell(self);
                    self.bytes(data.cast(), size as usize);
                }
                Kind::fill_memory => {
                    let &fill_memory::Args { range, flags, value } = args!(op, fill_memory);
                    self.all(range, 1);
                    [flags, value].tell(self);
                }
                Kind::write_marker => self.all(args!(op, write_marker).info, 1),
                Kind::copy_buffer => {
                    let &copy_buffer::Args { from, to, count, regions } = args!(op, copy_buffer);
                    self.cite(from);
                    self.cite(to);
                    self.all(regions, count);
                }
                Kind::update_buffer => {
                    let &update_buffer::Args { buffer, offset, size, data } = args!(op, update_buffer);
                    self.cite(buffer);
                    offset.tell(self);
                    self.bytes(data.cast(), size as usize);
                }
                Kind::fill_buffer => {
                    let &fill_buffer::Args { buffer, offset, size, value } = args!(op, fill_buffer);
                    self.cite(buffer);
                    (offset, size, u64::from(value)).tell(self);
                }
                Kind::begin_query => {
                    let &begin_query::Args { pool, query, flags } = args!(op, begin_query);
                    self.turn(QUERY, 1);
                    self.cite(pool);
                    [query, flags].tell(self);
                }
                Kind::end_query => {
                    let &end_query::Args { pool, query } = args!(op, end_query);
                    self.turn(QUERY, -1);
                    self.cite(pool);
                    query.tell(self);
                }
                Kind::reset_queries => {
                    let &reset_queries::Args { pool, first, count } = args!(op, reset_queries);
                    self.cite(pool);
                    [first, count].tell(self);
                }
                Kind::copy_queries_to_memory => {
                    let &copy_queries_to_memory::Args { pool, first, count, range, flags, results } = args!(op, copy_queries_to_memory);
                    self.cite(pool);
                    [first, count, flags, results].tell(self);
                    self.all(range, 1);
                }
                Kind::begin_predicate => {
                    self.turn(PREDICATE, 1);
                    self.loose = true;
                }
                Kind::end_predicate => self.turn(PREDICATE, -1),
                Kind::write_timestamp | Kind::copy_queries => self.loose = true,
                _ => self.loose |= !plain(op, kind, self),
            }
        }
    }
}

impl Told for (u64, u64, u64) {
    #[inline(always)]
    fn tell(&self, to: &mut Sink<'_>) {
        to.shape.extend([self.0, self.1, self.2]);
    }
}

impl Prints {
    pub fn add(&mut self, cut: Cut) -> bool {
        if cut.tape.state.load(Ordering::Acquire) & !(TURN - 1) != cut.turn {
            return false;
        }
        let from = self.shape.len();
        let mut sink = Sink { shape: &mut self.shape, words: &mut self.words, loose: false, open: [0; 3], broken: false };
        let mut op = cut.first;
        while let Some(head) = unsafe { op.as_ref() } {
            unsafe { sink.command(op) };
            op = head.next;
        }
        let whole = !sink.broken && sink.open == [0; 3];
        let loose = sink.loose;
        if loose {
            self.shape.truncate(from);
        }
        self.ends.push(End { shape: self.shape.len(), words: self.words.len(), loose });
        whole
    }

    pub fn add_loose(&mut self) {
        self.ends.push(End { shape: self.shape.len(), words: self.words.len(), loose: true });
    }

    pub fn len(&self) -> usize {
        self.ends.len()
    }

    pub fn weight(&self) -> usize {
        self.shape.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    pub fn at(&self, at: usize) -> Print<'_> {
        let from = at.checked_sub(1).map_or(End::default(), |before| self.ends[before]);
        let end = self.ends[at];
        Print { shape: (!end.loose).then(|| &self.shape[from.shape..end.shape]), words: &self.words[from.words..end.words] }
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = Print<'_>> {
        (0..self.len()).map(|at| self.at(at))
    }

    pub fn clear(&mut self) {
        self.shape.clear();
        self.words.clear();
        self.ends.clear();
    }
}

pub fn prints() -> bool {
    !order::wanted() && !BLIND.load(Ordering::Relaxed)
}

pub(super) static BLIND: AtomicBool = AtomicBool::new(false);
