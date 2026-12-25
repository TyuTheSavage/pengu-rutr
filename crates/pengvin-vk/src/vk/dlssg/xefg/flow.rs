use super::{
    bridge::{Dispatch, Op, View},
    programs::{Kernel, Program},
    *,
};

pub(super) const OUTPUT: usize = usize::MAX;

pub(super) struct Motion {
    pub input: usize,
    pub depth: usize,
    pub grid: [u32; 3],
    splat: [f32; 2],
    reconstruct: [f32; 2],
}

fn buffer(d: &Dispatch, binding: u32) -> Option<usize> {
    d.kernel
        .program
        .bindings
        .iter()
        .zip(&d.views)
        .find_map(|(&(slot, kind), view)| {
            (slot == binding && kind == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).then_some(view.index)
        })
}

impl Motion {
    pub fn split(ops: &mut [Op]) -> Result<(&[Op], &mut [Op], Self), String> {
        let at = ops
            .iter()
            .position(|op| matches!(op, Op::Run(d) if matches!(d.kernel.program.id, 7456 | 7463)))
            .ok_or("XeFG: missing motion projection")?;
        let (shared, frames) = ops.split_at_mut(at);
        let [Op::Run(splat), Op::Run(reconstruct), ..] = frames else {
            return Err("XeFG: missing reconstruction".into());
        };
        if !matches!(
            (splat.kernel.program.id, reconstruct.kernel.program.id),
            (7456, 7444 | 7423) | (7463, 7420 | 7417) | (_, 7421 | 7430)
        ) {
            return Err("XeFG: unsupported reconstruction kernels".into());
        }
        let input = reconstruct.views[0].index;
        let depth = buffer(splat, 64).ok_or("XeFG: missing projected depth")?;
        let p = &reconstruct.push;
        let resolved = matches!(shared.last(), Some(Op::Run(d)) if d.kernel.program.id == 7470 && buffer(d, 64) == Some(input));
        let cleared = shared
            .iter()
            .any(|op| matches!(op, Op::Clear(i) if *i == depth));
        if !resolved
            || !cleared
            || buffer(reconstruct, 8) != Some(depth)
            || p[50] != 0.5f32.to_bits()
            || p[36] == 0
            || p[37] == 0
            || p[36] > p[46]
        {
            return Err("XeFG: unsupported multi-frame graph".into());
        }
        let motion = Self {
            input,
            depth,
            grid: [p[36], p[37], p[46]],
            splat: [splat.push[4], splat.push[5]].map(f32::from_bits),
            reconstruct: [p[20], p[21]].map(f32::from_bits),
        };
        Ok((shared, frames, motion))
    }

    pub fn bytes(&self) -> u64 {
        let [_, height, stride] = self.grid;
        (u64::from(height) * u64::from(stride)).saturating_mul(8)
    }

    pub fn pass(&self) -> Op {
        static PROGRAM: OnceLock<Program> = OnceLock::new();
        let program = PROGRAM.get_or_init(|| Program {
            id: u32::MAX,
            words: builtin!("flow"),
            push: 16,
            bindings: vec![
                (0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
                (1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
            ],
        });
        let kernel = Arc::new(Kernel {
            program,
            slots: Vec::new(),
            sampler: None,
        });
        let [w, h, _] = self.grid;
        let mut push = [0; 64];
        push[..3].copy_from_slice(&self.grid);
        Op::Run(Box::new(Dispatch {
            kernel,
            groups: [w.div_ceil(8), h.div_ceil(8), 1],
            views: [self.input, OUTPUT]
                .map(|index| View {
                    index,
                    array: false,
                })
                .into_iter()
                .collect(),
            push,
        }))
    }

    pub fn position(&self, frames: &mut [Op], pass: &mut Op, t: f32) {
        let ([Op::Run(splat), Op::Run(reconstruct), ..], Op::Run(flow)) = (frames, pass) else {
            unreachable!()
        };
        let scale = |v: f32| (v * (2.0 * (1.0 - t))).to_bits();
        splat.push[4..6].copy_from_slice(&self.splat.map(scale));
        reconstruct.push[20..22].copy_from_slice(&self.reconstruct.map(scale));
        reconstruct.push[50] = t.to_bits();
        reconstruct.views[0].index = if t == 0.5 { self.input } else { OUTPUT };
        flow.push[3] = t.to_bits();
    }
}
