use std::sync::Once;

use pengvin_core::cuts::Cut;

use super::{CommandList, DrawCall, backend, pipeline};
use crate::external::rr;
use crate::vk::ffi::VkCommandBuffer;

const MEASURE: u32 = 0x1fa3_e94f;
const ANTIALIAS: u32 = 0x7b1e_86f0;
const TABLES: usize = 48;
const LOOK: u64 = 5;
const AGE: u64 = 6;
const LOOK_READ: u64 = 5;
const AGE_READ: u64 = 13;
const PICTURE: u64 = 20;

static JOIN: Cut = Cut::new(102);

pub(in crate::d3d12x) fn install() {
    JOIN.register("antialiasing-measures-too");
}

#[derive(Clone, Copy)]
pub(super) struct Measured {
    cmd: VkCommandBuffer,
    groups: [u32; 3],
    size: *mut u32,
    tables: [u32; 2],
}

fn same_pictures(measured: [u32; 2], antialias: [u32; 2]) -> bool {
    let [_, from] = measured;
    let [_, to] = antialias;
    let same = |a: u64, b: u64| {
        let made = rr::bound(from, a)?;
        (made.image == rr::bound(to, b)?.image).then_some(made.desc.width..made.desc.height)
    };
    let picture = rr::bound(to, PICTURE).map(|image| image.desc.width..image.desc.height);
    picture.is_some() && same(LOOK, LOOK_READ) == picture && same(AGE, AGE_READ) == picture
}

impl CommandList {
    pub(super) fn measured(&mut self, pso: &pipeline::PipelineState, threads: Option<[u32; 3]>, call: DrawCall) -> bool {
        let before = self.measured.take();
        let (DrawCall::Dispatch(groups), None) = (call, threads) else { return false };
        let program = pso.compute_program_id();
        if !matches!(program, Some(MEASURE | ANTIALIAS)) || !backend::shader_target().nvk_ir || !JOIN.on() || !self.can_group_compute(pso) {
            return false;
        }
        let tables = [self.compute_user[4], self.compute_user[5]];
        if program == Some(MEASURE) {
            let size = self.transient(size_of::<[u32; 3]>());
            if size == 0 {
                return false;
            }
            self.flush_compute_pass();
            unsafe { (size as *mut [u32; 3]).write_volatile(groups) };
            self.dispatch_bound(pso, None, DrawCall::DispatchIndirect { va: size, stride: 12, count: 1 });
            self.measured = Some(Measured { cmd: self.cmd, groups, size: size as *mut u32, tables });
            return true;
        }
        let Some(before) = before.filter(|before| before.cmd == self.cmd && before.groups == groups) else { return false };
        static JOINED: [Once; 2] = [const { Once::new() }; 2];
        if !same_pictures(before.tables, tables) {
            JOINED[0].call_once(|| tracing::info!("the antialiasing keeps the pass before it: the two do not share their pictures"));
            return false;
        }
        let Some(both) = pso.measuring_bound().cloned() else { return false };
        JOINED[1].call_once(|| tracing::info!("the antialiasing does the work of the pass before it"));
        self.flush_compute_pass();
        unsafe { before.size.write_volatile(0) };
        self.instead = Some((both, before.tables));
        self.dispatch_bound(pso, None, call);
        self.instead = None;
        true
    }

    pub(super) fn push_measured(&mut self, vk: &backend::VkBackend) {
        if let Some((_, tables)) = self.instead {
            self.push_at(vk, TABLES, &tables);
        }
    }
}
