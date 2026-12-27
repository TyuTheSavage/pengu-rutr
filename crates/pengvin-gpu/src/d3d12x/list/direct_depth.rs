use super::*;
use crate::d3d12x::frame::pass::EVERYTHING;
use crate::vk::ffi::pass::Stale;

const STATE_UNORDERED_ACCESS: u32 = 0x8;
const ACCESS_UNORDERED_ACCESS: u32 = 0x10;
const LAYOUT_UNDEFINED: u32 = u32::MAX;
const LAYOUTS_UNORDERED_ACCESS: [u32; 3] = [3, 20, 26];
const RESOURCE_AT: usize = 24;
const RANGE_AT: usize = 32;
const ALL: u32 = u32::MAX;

pengvin_core::switch!(
    DRAWN_DEPTH = "dev.gpu.drawn_depth", NvidiaAndNvk, Live,
    "Draws the depth and stencil that compute wrote back into place. Off copies them."
);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Crossing {
    ToTwin,
    ToDepth,
}

struct Part {
    mips: std::ops::Range<u32>,
    layers: std::ops::Range<u32>,
    planes: std::ops::Range<u32>,
}

fn within(first: u32, count: u32, most: u32) -> std::ops::Range<u32> {
    first.min(most)..first.saturating_add(count).min(most)
}

impl Part {
    fn index(at: u32, image: &NativeImageHandle) -> Self {
        let (mips, layers) = (image.mip_levels.max(1), image.array_layers.max(1));
        if at == ALL {
            return Self { mips: 0..mips, layers: 0..layers, planes: 0..2 };
        }
        let (layer, plane) = (at / mips % layers, at / mips / layers);
        Self { mips: within(at % mips, 1, mips), layers: within(layer, 1, layers), planes: within(plane, 1, 2) }
    }

    fn range([mip, mips, layer, layers, plane, planes]: [u32; 6], image: &NativeImageHandle) -> Self {
        if mips == 0 {
            return Self::index(mip, image);
        }
        Self {
            mips: within(mip, mips, image.mip_levels.max(1)),
            layers: within(layer, layers, image.array_layers.max(1)),
            planes: within(plane, planes, 2),
        }
    }
}

fn crossing(written: bool, writes: bool) -> Option<Crossing> {
    match (written, writes) {
        (false, true) => Some(Crossing::ToTwin),
        (true, false) => Some(Crossing::ToDepth),
        _ => None,
    }
}

impl CommandList {
    pub(super) fn cross_states(&mut self, barriers: &[D3d12ResourceBarrier]) {
        if !textures::DIRECT_DEPTH.on() {
            return;
        }
        for b in barriers.iter().filter(|b| b.ty == 0 && b.flags != 1) {
            let [before, after] = [b.transition.state_before, b.transition.state_after].map(|state| state & STATE_UNORDERED_ACCESS != 0);
            if let Some(crossing) = crossing(before, after) {
                self.cross(b.transition.resource, crossing, |image| Part::index(b.transition.subresource, image));
            }
        }
    }

    pub(super) fn cross_groups(&mut self, groups: &[D3d12BarrierGroup]) {
        if !textures::DIRECT_DEPTH.on() {
            return;
        }
        for group in groups.iter().filter(|g| g.ty == 1 && !g.ptr.is_null() && g.count <= barriers::MOST_READ) {
            for k in 0..group.count as usize {
                let ([_, _, before, after, from, to], resource, range) = unsafe {
                    let entry = group.ptr.add(k * barriers::TEXTURE_BARRIER_BYTES);
                    (
                        entry.cast::<[u32; 6]>().read_unaligned(),
                        entry.add(RESOURCE_AT).cast::<This>().read_unaligned(),
                        entry.add(RANGE_AT).cast::<[u32; 6]>().read_unaligned(),
                    )
                };
                let writes = |access: u32, layout: u32| access & ACCESS_UNORDERED_ACCESS != 0 || LAYOUTS_UNORDERED_ACCESS.contains(&layout);
                if from != LAYOUT_UNDEFINED && let Some(crossing) = crossing(writes(before, from), writes(after, to)) {
                    self.cross(resource, crossing, |image| Part::range(range, image));
                }
            }
        }
    }

    fn cross(&mut self, resource: This, crossing: Crossing, part: impl FnOnce(&NativeImageHandle) -> Part) {
        let Some(made) = resource::made(resource).filter(|made| made.desc.flags & 0x6 == 0x6) else { return };
        if crossing == Crossing::ToDepth && let Some(depth) = textures::drawn_over_storage(&made) {
            return self.shaders_wrote_depth(depth);
        }
        let Some(apart) = textures::drawn_apart(&made) else { return };
        if crossing == Crossing::ToTwin && !apart.read_as_drawn {
            return;
        }
        let part = part(&apart.drawn);
        self.carry(apart, crossing, part, textures::memory_of_resource(&made));
    }

    /// The card's coarse depth still holds what was drawn before, and would hide what compute uncovered.
    fn shaders_wrote_depth(&mut self, depth: backend::VkImage) {
        let Some(told) = backend::get().filter(|_| self.cmd != 0).and_then(|vk| vk.fns.cmd_shaders_wrote_depth) else { return };
        self.pause_rendering();
        self.stray();
        // SAFETY: `self.cmd` is recording outside a pass, and the store keeps the image alive as long as the list.
        unsafe { told(self.cmd, depth) };
    }

    pub(super) fn carry_to_depth(&mut self, att: &BoundAttachment) {
        let Some(apart) = att.native.and_then(|native| textures::drawn_at(att.va, native.image)) else { return };
        self.carry_whole(apart, Crossing::ToDepth, plan::attachment_memory(att));
    }

    pub(super) fn before_copying(&mut self, from: &resource::Made) {
        if let Some(apart) = textures::tested_apart(from) {
            self.carry_whole(apart, Crossing::ToDepth, textures::memory_of_resource(from));
        }
    }

    pub(super) fn after_copying(&mut self, into: &resource::Made) {
        if let Some(apart) = textures::tested_apart(into) {
            self.carry_whole(apart, Crossing::ToTwin, textures::memory_of_resource(into));
        }
    }

    fn carry_whole(&mut self, apart: textures::DrawnApart, crossing: Crossing, memory: Option<(u64, u64)>) {
        let part = Part::index(ALL, &apart.drawn);
        self.carry(textures::DrawnApart { written: 0b11, ..apart }, crossing, part, memory);
    }

    fn carry(&mut self, apart: textures::DrawnApart, crossing: Crossing, part: Part, memory: Option<(u64, u64)>) {
        let textures::DrawnApart { drawn, planes, target, views, written, .. } = apart;
        let Some(vk) = backend::get().filter(|_| self.cmd != 0) else { return };
        let asked = match crossing {
            Crossing::ToTwin if written == 0 => 0b11,
            _ => written,
        };
        let planes: Vec<_> = (0..)
            .zip([(planes[0], VK_IMAGE_ASPECT_DEPTH_BIT), (planes[1], VK_IMAGE_ASPECT_STENCIL_BIT)])
            .filter(|(plane, _)| asked >> plane & 1 != 0 && part.planes.contains(plane))
            .filter_map(|(_, (twin, aspect))| Some((twin?, aspect)))
            .collect();
        if planes.is_empty() || part.mips.is_empty() || part.layers.is_empty() {
            return;
        }
        let draw = target
            .filter(|_| crossing == Crossing::ToDepth && drawn.format == crate::vk::planes::FORMAT
                && (drawn.mip_levels, drawn.array_layers) == (1, 1)
                && self.barrier_queue() == QueueKind::Graphics && DRAWN_DEPTH.on())
            .and_then(|target| Some((crate::vk::planes::of(vk.ctx)?, target)));
        let (units, stale, stages, reads_here, writes_here) = if draw.is_some() {
            (
                Units::DEPTH.with(Units::PIXEL),
                plan::SHOWN,
                backend::VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | backend::VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT
                    | backend::VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                backend::VK_ACCESS_2_SHADER_READ_BIT | backend::VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
                backend::VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
            )
        } else {
            (Units::COPY, Stale::NONE, backend::VK_PIPELINE_STAGE_2_COPY_BIT, backend::VK_ACCESS_2_TRANSFER_READ_BIT, backend::VK_ACCESS_2_TRANSFER_WRITE_BIT)
        };
        let mut around = backend::VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | backend::VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        let mut writes = backend::VK_ACCESS_2_SHADER_WRITE_BIT | backend::VK_ACCESS_2_TRANSFER_WRITE_BIT;
        let mut reads = backend::VK_ACCESS_2_SHADER_READ_BIT | backend::VK_ACCESS_2_TRANSFER_READ_BIT;
        if self.barrier_queue() == QueueKind::Graphics {
            around |= backend::VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
            writes |= backend::VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            reads |= backend::VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
        } else {
            let copied = crate::vk::image::copied_on_compute(vk.ctx, drawn.format);
            if planes.iter().any(|(_, aspect)| copied & aspect == 0) {
                warn_once!("compute writes a depth texture on a queue this driver cannot copy depth on: what is drawn or read from it is stale (dev.gpu.direct_depth=false copies it as before)");
                return;
            }
        }
        self.pause_rendering();
        // The title's predicate would skip the draws, and its statistics would count them.
        self.quiesce();
        let others = plan::TITLE.with(Units::DEPTH);
        if self.planned() {
            self.stray();
            self.ask(others, units, stale, memory.unwrap_or(EVERYTHING));
        } else {
            barriers::emit(self.cmd, around, writes, stages, reads_here | writes_here);
        }
        if let Some((pass, target)) = draw {
            let extent = VkExtent2D { width: drawn.width, height: drawn.height };
            let asked = |plane| planes.iter().any(|&(_, aspect)| aspect == plane);
            let from = [views[0].filter(|_| asked(VK_IMAGE_ASPECT_DEPTH_BIT)), views[1].filter(|_| asked(VK_IMAGE_ASPECT_STENCIL_BIT))];
            crate::d3d12x::pass_time::about(|| format!("format {} {}x{}, to depth for compute, drawn", drawn.format, drawn.width, drawn.height));
            // The title's quad mask stays on the card and would leave its pixels out of this draw too.
            if let Some(set) = vk.quad_mask_on_card() {
                // SAFETY: `self.cmd` is recording, and the call only stores the mask in its state.
                unsafe { set(self.cmd, sample_mask::ALL) };
                self.quad_on_card = Some(sample_mask::ALL);
            }
            marked(self.cmd, InternalSite::SyncTwin, || pass.draw(self.cmd, target, extent, from));
        }
        for (twin, aspect) in planes.into_iter().filter(|_| draw.is_none()) {
            let ((src, src_aspect), (dst, dst_aspect)) = match crossing {
                Crossing::ToTwin => ((drawn, aspect), (twin, VK_IMAGE_ASPECT_COLOR_BIT)),
                Crossing::ToDepth => ((twin, VK_IMAGE_ASPECT_COLOR_BIT), (drawn, aspect)),
            };
            let regions: Vec<VkImageCopy2> = part.mips.clone()
                .map(|mip| {
                    let VkExtent3D { width, height, .. } = mip_extent(&drawn, mip);
                    let [from, to] = [src_aspect, dst_aspect].map(|aspect| image_layers(aspect, mip, part.layers.start, part.layers.len() as u32));
                    VkImageCopy2::whole(from, to, [width, height, 1])
                })
                .collect();
            crate::d3d12x::pass_time::about(|| format!("format {} {}x{}x{}, {} of {} levels, {} for compute",
                drawn.format, drawn.width, drawn.height, drawn.array_layers, part.mips.len(), drawn.mip_levels,
                if crossing == Crossing::ToTwin { "from depth" } else { "to depth" }));
            marked(self.cmd, InternalSite::SyncTwin, || unsafe {
                vk.ctx.copy_image(self.cmd, (src.image, VK_IMAGE_LAYOUT_GENERAL), (dst.image, VK_IMAGE_LAYOUT_GENERAL), &regions);
            });
        }
        if self.planned() {
            let memory = Memory::from(memory);
            self.plan_copy(Kind::Copy, units, Memory::Nowhere, memory, memory.bytes().min(1 << 28));
            self.ask(units, others, plan::SHOWN, memory.span());
        } else {
            barriers::emit(self.cmd, stages, writes_here, around, writes | reads);
        }
        if draw.is_some() {
            self.forget_state();
        }
        self.dirty_stages.mark(barriers::DirtyStages::TRANSFER);
    }
}
