use super::{CommandList, RootPlan, backend, pipeline};

#[derive(Clone, Copy)]
pub(super) struct Program {
    serial: usize,
    root: RootPlan,
    user: u64,
    spill: u64,
    amplification: u64,
    short: bool,
    variant: pipeline::GraphicsVariant,
}

impl Program {
    fn build(list: &CommandList, pso: &pipeline::PipelineState, short: bool) -> Option<Self> {
        let root = list.graphics.root;
        let variant = list.graphics_variant;
        let mut user = 0u64;
        let mut spill = 0u64;
        let mut seen = 0;
        let mut amplification = 0u64;
        for stage in pso.users() {
            let at = match stage.kind {
                pipeline::StageKind::Amplification if !short => {
                    amplification = 3u64 << pengvin_shader::spirv::AMPLIFICATION_TABLE;
                    continue;
                }
                pipeline::StageKind::Mesh => 0,
                pipeline::StageKind::Pixel if !short => 32,
                _ => return None,
            };
            if seen & (1u64 << at) != 0 {
                return None;
            }
            seen |= 1u64 << at;
            let n = usize::from(stage.sgprs).min(32);
            let mut src = (1u64 << n) - 1;
            let mut table = if root.spills() { 3u64 } else { 0 };
            let heaps = usize::from(root.inline_heaps);
            if heaps != 0 {
                let first = if root.end == u8::MAX {
                    n.saturating_sub(heaps)
                } else {
                    usize::from(root.end)
                };
                let len = if variant.is_empty() {
                    32
                } else {
                    n.clamp(3, 32)
                };
                if first < len {
                    let mask = ((1u64 << heaps.min(len - first)) - 1) << first;
                    src &= !mask;
                    table &= !mask;
                }
            }
            user |= (src & !table) << at;
            spill |= table << at;
        }
        if !short {
            let mut fixed = 1u64 << pengvin_shader::spirv::QUAD_HIDDEN;
            if pso.draw_offsets() != [0; 2] {
                fixed |= 3u64 << pengvin_shader::spirv::PIXEL_OFFSETS;
            }
            if !variant.is_empty() {
                let mut zeros = [0u32; 64];
                let mut ones = [u32::MAX; 64];
                variant.write(&mut zeros);
                variant.write(&mut ones);
                for i in 0..64 {
                    if zeros[i] == ones[i] {
                        fixed |= 1u64 << i;
                    } else if zeros[i] != 0 || ones[i] != u32::MAX {
                        return None;
                    }
                }
            }
            amplification &= !fixed;
            user &= !(fixed | amplification);
            spill &= !(fixed | amplification);
        }
        Some(Self {
            serial: pso.serial,
            root,
            user,
            spill,
            amplification,
            short,
            variant,
        })
    }
}

impl CommandList {
    pub(super) fn patch_mesh(&mut self, vk: &backend::VkBackend, pso: &pipeline::PipelineState) {
        pengvin_probe::total!("mesh batch draws", 1);
        let dirty = std::mem::take(&mut self.mesh_batch.dirty);
        let first = self.mesh_batch.draws.len() == 1;
        if first || self.mesh_batch.invalid {
            self.mesh_batch.invalid = false;
            self.push(vk, true, pso, None, None);
            return;
        }
        if self.cmd_pushed_pso == pso.serial && !self.graphics.spill_dirty {
            pengvin_probe::total!("mesh unchanged draws", 1);
            return;
        }
        let short = self.graphics.mesh_user.is_some()
            && self.graphics_variant.is_empty()
            && vk.quad_mask_on_card().is_some();
        let plan = match self.mesh_batch.plan {
            Some(p)
                if p.serial == pso.serial
                    && p.root == self.graphics.root
                    && p.short == short
                    && p.variant == self.graphics_variant =>
            {
                p
            }
            _ => {
                self.mesh_batch.plan = Program::build(self, pso, short);
                let Some(p) = self.mesh_batch.plan else {
                    self.push(vk, true, pso, None, None);
                    return;
                };
                p
            }
        };
        let mut change = plan.user & (u64::from(dirty) * 0x1_0000_0001);
        let mut spill = [0; 2];
        let mut amp = [0; 2];
        if (self.graphics.root.spills() || plan.amplification != 0)
            && (self.graphics.spill_dirty || self.graphics.spill_va == 0)
        {
            let va = self.spill_table(true);
            if va == 0 {
                self.push(vk, true, pso, None, None);
                return;
            }
            spill = super::halves(va);
            if plan.amplification != 0 {
                amp = super::halves(va - 4 * super::AMPLIFICATION_LEAD as u64);
            }
            change |= plan.spill | plan.amplification;
        }
        let mut changed = 0u64;
        while change != 0 {
            let bit = change.trailing_zeros() as usize;
            let word = if plan.amplification & (1u64 << bit) != 0 {
                amp[bit - pengvin_shader::spirv::AMPLIFICATION_TABLE as usize]
            } else if plan.spill & (1u64 << bit) != 0 {
                spill[bit & 1]
            } else {
                self.graphics_user[bit & 31]
            };
            if self.cmd_pushed[bit] != word {
                self.cmd_pushed[bit] = word;
                changed |= 1u64 << bit;
            }
            change &= change - 1;
        }
        if pengvin_probe::attached() {
            let mut check = [0; 64];
            if short {
                self.fill_stage_file(&mut check[..32], self.graphics.mesh_user.unwrap(), true);
            } else {
                self.graphics_words_into(&mut check, pso);
            }
            let n = if short { 32 } else { 64 };
            if self.cmd_pushed[..n] != check[..n] {
                static FIRST: std::sync::Once = std::sync::Once::new();
                FIRST.call_once(|| tracing::error!(?dirty, ?change, ?check, pushed=?self.cmd_pushed, "mesh template constants differed from the full recording"));
                pengvin_probe::total!("mesh template differences", 1);
                self.cmd_pushed[..n].copy_from_slice(&check[..n]);
                changed = if short { u32::MAX as u64 } else { u64::MAX };
            }
            pengvin_probe::total!("mesh template draws", 1);
        }
        if changed != 0 {
            let first = changed.trailing_zeros() as usize;
            let end = 64 - changed.leading_zeros() as usize;
            let draw = self.mesh_batch.draws.last_mut().unwrap();
            draw.offset = (first * 4) as u16;
            draw.size = ((end - first) * 4) as u16;
            self.mesh_batch
                .constants
                .extend_from_slice(&self.cmd_pushed[first..end]);
        }
        self.cmd_pushed_pso = pso.serial;
    }
}
