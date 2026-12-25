use super::super::{CommandList, draw_state::DrawState, viewport_bits};
use crate::vk::ffi::{DrawCommands, VkExtent2D, VkOffset2D, VkRect2D, VkViewport};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(in crate::d3d12x::list) struct Raster {
    dirty: u16,
    viewports: Vec<[u32; 6]>,
    scissors: Vec<[u32; 4]>,
    topology: Option<u32>,
    cull: (u32, u32),
    blend: [u32; 4],
    stencil: [u32; 2],
    depth: bool,
    bounds: [u32; 2],
    bias: [u32; 3],
    draw: Option<(u32, DrawState)>,
    optional: [bool; 5],
}

impl Raster {
    pub(in crate::d3d12x::list) fn capture(list: &CommandList, dirty: u16, fns: &DrawCommands) -> Box<Self> {
        let (x, y, z) = list.depth_bias.unwrap_or(list.graphics.depth_bias);
        Box::new(Self {
            dirty,
            viewports: list.viewports[..list.viewport_count]
                .iter()
                .copied()
                .map(viewport_bits)
                .collect(),
            scissors: list.scissors[..list.scissor_count]
                .iter()
                .map(|s| [s.offset.x as u32, s.offset.y as u32, s.extent.width, s.extent.height])
                .collect(),
            topology: list.topology,
            cull: list.graphics.cull,
            blend: list.blend_constants.map(f32::to_bits),
            stencil: [list.stencil_ref_front, list.stencil_ref_back],
            depth: list.graphics.depth_bounds,
            bounds: [list.depth_bounds_min, list.depth_bounds_max].map(f32::to_bits),
            bias: [x, y, z].map(f32::to_bits),
            draw: list
                .graphics_resolved
                .held(list.graphics.resolved)
                .and_then(|held| held.draw.as_deref().map(|d| (held.draw_state_id, *d))),
            optional: [
                fns.cmd_set_viewport_with_count.is_some(),
                fns.cmd_set_scissor_with_count.is_some(),
                fns.cmd_set_primitive_topology.is_some(),
                fns.cmd_set_depth_bounds_test_enable.is_some(),
                fns.cmd_set_conservative_rasterization_mode.is_some(),
            ],
        })
    }

    pub(super) fn valid(&self) -> bool {
        self.viewports.len() <= 16
            && self.scissors.len() <= 16
            && self.draw.is_none_or(|(id, d)| id != 0 && d.blend.count <= 8)
    }

    pub(super) fn configure(&self, fns: &mut DrawCommands) {
        if !self.optional[0] {
            fns.cmd_set_viewport_with_count = None;
        }
        if !self.optional[1] {
            fns.cmd_set_scissor_with_count = None;
        }
        if !self.optional[2] {
            fns.cmd_set_primitive_topology = None;
        }
        if !self.optional[3] {
            fns.cmd_set_depth_bounds_test_enable = None;
        }
        if !self.optional[4] {
            fns.cmd_set_conservative_rasterization_mode = None;
        }
    }

    pub(super) fn record(&self, list: &mut CommandList, fns: &DrawCommands) {
        list.viewport_count = self.viewports.len();
        list.scissor_count = self.scissors.len();
        for (out, v) in list.viewports.iter_mut().zip(&self.viewports) {
            let [x, y, width, height, min, max] = v.map(f32::from_bits);
            *out = VkViewport {
                x,
                y,
                width,
                height,
                minDepth: min,
                maxDepth: max,
            };
        }
        for (out, &[x, y, width, height]) in list.scissors.iter_mut().zip(&self.scissors) {
            *out = VkRect2D {
                offset: VkOffset2D {
                    x: x as i32,
                    y: y as i32,
                },
                extent: VkExtent2D { width, height },
            };
        }
        list.topology = self.topology;
        list.graphics.cull = self.cull;
        list.blend_constants = self.blend.map(f32::from_bits);
        [list.stencil_ref_front, list.stencil_ref_back] = self.stencil;
        list.graphics.depth_bounds = self.depth;
        [list.depth_bounds_min, list.depth_bounds_max] = self.bounds.map(f32::from_bits);
        let [x, y, z] = self.bias.map(f32::from_bits);
        list.depth_bias = Some((x, y, z));
        list.apply_dynamic_state(fns, self.dirty, self.draw.as_ref().map(|(id, state)| (*id, state)));
    }
}
