use super::arena::Arena;
use super::*;

#[derive(Clone, Copy)]
pub(super) struct Regions {
    pub nodes: u64,
    pub rays: u64,
    pub out: u64,
}

pub(super) const FIXED: Regions = Regions {
    nodes: NODES,
    rays: RAYS,
    out: OUT,
};
// Offset zero is the shader's fallback for an out-of-window access.
pub(super) const COMPACT: Regions = Regions {
    nodes: PAGE as u64,
    rays: (PAGE + BYTES) as u64,
    out: (PAGE + 2 * BYTES) as u64,
};

pub(super) struct Memory(Option<Arena>);

impl Memory {
    pub fn new(ctx: &'static VkContext, rebased: bool) -> (Self, Runner) {
        if rebased {
            let storage = Arena::new(
                ctx,
                &[(COMPACT.nodes, &scene())],
                COMPACT.out + BYTES as u64,
                VK_SHADER_STAGE_COMPUTE_BIT,
                &[],
            )
            .expect("the rebased ray arena");
            let runner =
                Runner::with_set_layouts(ctx, &[storage.layout]).expect("indexed compute layout");
            (Self(Some(storage)), runner)
        } else {
            let runs = [(NODES, scene()), (RAYS, vec![0; BYTES]), (OUT, vec![0; BYTES])];
            (Self(None), card::identity(ctx, &runs).expect(card::MAPPED))
        }
    }

    pub fn regions(&self) -> Regions {
        if self.0.is_some() { COMPACT } else { FIXED }
    }

    fn mapped(&self, addr: u64) -> *mut u8 {
        match &self.0 {
            Some(storage) => unsafe { storage.mapped().add(addr as usize) },
            None => addr as *mut u8,
        }
    }

    pub fn read(&self, addr: u64, out: &mut [u8]) -> bool {
        let r = self.regions();
        let inside = [r.nodes, r.rays, r.out].iter().any(|&base| {
            addr >= base
                && addr
                    .checked_add(out.len() as u64)
                    .is_some_and(|end| end <= base + BYTES as u64)
        });
        if inside {
            unsafe {
                std::ptr::copy_nonoverlapping(self.mapped(addr), out.as_mut_ptr(), out.len())
            };
        }
        inside
    }

    pub fn input(&mut self) -> &mut [u32; 64 * 16] {
        unsafe { &mut *self.mapped(self.regions().rays).cast() }
    }

    pub fn output(&mut self) -> &mut [u32; 64 * 8] {
        unsafe { &mut *self.mapped(self.regions().out).cast() }
    }

    pub fn dispatch(&self, runner: &Runner, pipeline: VkPipeline, push: &[u32; 64]) {
        match &self.0 {
            Some(storage) => runner.dispatch_title_readback(pipeline, push, [1, 1, 1], storage.set),
            None => runner.dispatch_title(pipeline, push, [1, 1, 1]),
        }
        .expect("the dispatch");
    }
}
