use crate::d3d12x::backend::{
    self, VK_STRUCTURE_TYPE_DISPATCH_INDIRECT_2_INFO_KHR, VK_STRUCTURE_TYPE_DRAW_INDIRECT_2_INFO_KHR,
    VK_STRUCTURE_TYPE_DRAW_INDIRECT_COUNT_2_INFO_KHR, VkCommandBuffer, VkDeviceAddressRange, VkDispatchIndirect2Info,
    VkDrawIndirect2Info, VkDrawIndirectCount2Info, VkStridedDeviceAddressRange,
};
use crate::d3d12x::indirect;
use crate::d3d12x::marks::{self, Kind};

#[cfg_attr(feature = "frame-work", derive(Debug, serde::Serialize, serde::Deserialize))]
#[derive(Clone, Copy)]
pub(in crate::d3d12x) enum DrawCall {
    Vertices { count: u32, instances: u32, first: u32, first_instance: u32 },
    Indexed { count: u32, instances: u32, first: u32, base_vertex: i32, first_instance: u32 },
    Mesh([u32; 3]),
    Indirect { kind: u32, range: VkStridedDeviceAddressRange, count: VkDeviceAddressRange, max: u32 },
    Dispatch([u32; 3]),
    DispatchIndirect { va: u64, stride: u64, count: u32 },
}

impl DrawCall {
    pub(in crate::d3d12x) fn indirect(kind: u32, address: u64, stride: u64, max: u32, count: u64) -> Self {
        DrawCall::Indirect {
            kind,
            range: VkStridedDeviceAddressRange { address, size: stride * u64::from(max), stride },
            count: VkDeviceAddressRange { address: count, size: 4 },
            max,
        }
    }

    pub(in crate::d3d12x) fn single_draw(&self) -> bool {
        match self {
            DrawCall::Vertices { count, instances, .. } | DrawCall::Indexed { count, instances, .. } => *count != 0 && *instances != 0,
            DrawCall::Mesh(groups) => !groups.contains(&0),
            DrawCall::Indirect { count, max, .. } => *max == 1 && count.address == 0,
            _ => false,
        }
    }

    pub(in crate::d3d12x) fn draws(&self) -> bool {
        !matches!(self, DrawCall::Dispatch(_) | DrawCall::DispatchIndirect { .. })
    }

    pub(in crate::d3d12x) fn indexed(&self) -> bool {
        match self {
            DrawCall::Indexed { .. } => true,
            DrawCall::Indirect { kind, .. } => *kind == indirect::ARG_DRAW_INDEXED,
            _ => false,
        }
    }

    pub(in crate::d3d12x) fn dispatches(&self) -> u32 {
        match self {
            DrawCall::DispatchIndirect { count, .. } => *count,
            _ => 1,
        }
    }
}

pub(in crate::d3d12x) fn emit(
    vk: &backend::VkBackend,
    cmd: VkCommandBuffer,
    call: DrawCall,
    programs: Option<[u32; 4]>,
    root_args: Option<&[u32; marks::COMPUTE_ROOT_WORDS]>,
) -> bool {
    record(&vk.fns, cmd, call, programs, root_args)
}

#[inline]
pub(super) fn record(
    fns: &crate::vk::ffi::DrawCommands,
    cmd: VkCommandBuffer,
    call: DrawCall,
    programs: Option<[u32; 4]>,
    root_args: Option<&[u32; marks::COMPUTE_ROOT_WORDS]>,
) -> bool {
    let begin = |kind, groups, extra| {
        programs.map_or(0, |ids| marks::begin(cmd, ids, kind, groups, extra, root_args))
    };
    unsafe {
        match call {
            DrawCall::Vertices { count, instances, first, first_instance } => {
                let mark = begin(Kind::Draw, [count, instances, 0], 0);
                (fns.cmd_draw)(cmd, count, instances, first, first_instance);
                marks::end(cmd, mark);
            }
            DrawCall::Indexed { count, instances, first, base_vertex, first_instance } => {
                let mark = begin(Kind::Indexed, [count, instances, 0], 0);
                (fns.cmd_draw_indexed)(cmd, count, instances, first, base_vertex, first_instance);
                marks::end(cmd, mark);
            }
            DrawCall::Mesh([x, y, z]) => {
                let Some(f) = fns.cmd_draw_mesh_tasks_ext else {
                    return false;
                };
                let mark = begin(Kind::Mesh, [x, y, z], 0);
                f(cmd, x, y, z);
                marks::end(cmd, mark);
            }
            DrawCall::Indirect { kind, range, count, max } => {
                let (plain, counted) = match kind {
                    indirect::ARG_DRAW => (Some(fns.cmd_draw_indirect2), Some(fns.cmd_draw_indirect_count2)),
                    indirect::ARG_DRAW_INDEXED => {
                        (Some(fns.cmd_draw_indexed_indirect2), Some(fns.cmd_draw_indexed_indirect_count2))
                    }
                    _ => (fns.cmd_draw_mesh_tasks_indirect2, fns.cmd_draw_mesh_tasks_indirect_count2),
                };
                let args = range.address;
                let has_count = count.address != 0;
                let range = VkStridedDeviceAddressRange { address: crate::um::to_gpu_va(range.address), ..range };
                if has_count {
                    let Some(f) = counted else {
                        return false;
                    };
                    let info = VkDrawIndirectCount2Info {
                        sType: VK_STRUCTURE_TYPE_DRAW_INDIRECT_COUNT_2_INFO_KHR,
                        pNext: std::ptr::null(),
                        range,
                        flags: backend::TITLE_ADDRESS,
                        countRange: VkDeviceAddressRange { address: crate::um::to_gpu_va(count.address), ..count },
                        countFlags: backend::TITLE_ADDRESS,
                        maxDrawCount: max,
                    };
                    let mark = begin(Kind::IndirectDraw, [max, 0, 0], args);
                    f(cmd, &info);
                    marks::end(cmd, mark);
                } else {
                    let Some(f) = plain else {
                        return false;
                    };
                    let info = VkDrawIndirect2Info {
                        sType: VK_STRUCTURE_TYPE_DRAW_INDIRECT_2_INFO_KHR,
                        pNext: std::ptr::null(),
                        range,
                        flags: backend::TITLE_ADDRESS,
                        drawCount: max,
                    };
                    let mark = begin(Kind::IndirectDraw, [max, 0, 0], args);
                    f(cmd, &info);
                    marks::end(cmd, mark);
                }
            }
            DrawCall::Dispatch([x, y, z]) => {
                let mark = begin(Kind::Dispatch, [x, y, z], 0);
                (fns.cmd_dispatch)(cmd, x, y, z);
                marks::end(cmd, mark);
            }
            DrawCall::DispatchIndirect { va, stride, count } => {
                let mut info = VkDispatchIndirect2Info {
                    sType: VK_STRUCTURE_TYPE_DISPATCH_INDIRECT_2_INFO_KHR,
                    pNext: std::ptr::null(),
                    range: VkDeviceAddressRange { address: crate::um::to_gpu_va(va), size: 12 },
                    flags: backend::TITLE_ADDRESS,
                };
                for i in 0..count {
                    let mark = begin(Kind::IndirectDispatch, [0, 0, 0], va + stride * u64::from(i));
                    (fns.cmd_dispatch_indirect2)(cmd, &info);
                    marks::end(cmd, mark);
                    info.range.address += stride;
                }
            }
        }
    }
    true
}
