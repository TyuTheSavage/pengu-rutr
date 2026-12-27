use super::{VkBackend, VkCommandBuffer, VkCommandBufferSubmitInfo};
use crate::d3d12x::{buffer_pool::{Pool, Pooled, Usage}, list::stock};
use crate::vk::{ffi, probe};

static STAMPS: Pool = Pool::new(Usage::Readback);

pub(super) struct Readback {
    family: u32,
    tails: Vec<VkCommandBuffer>,
    staging: Option<Pooled>,
    runs: Vec<probe::QueryRun>,
    next: usize,
}

impl Readback {
    pub fn is_done(&self) -> bool {
        self.next >= self.runs.len()
    }

    pub fn submitted(&mut self, recording: u64, list: u64, count: u32) {
        let remaining = &mut self.runs[self.next..];
        if let Some(index) = remaining.iter_mut().position(|run| run.submitted(recording, list, count)) {
            self.next += index + 1;
        } else {
            pengvin_probe::count!("card: unmatched timestamp readback", 1);
        }
    }

    fn tail(&mut self, vk: &VkBackend, group: &probe::QueryGroup) -> Option<VkCommandBuffer> {
        let buffer = self.staging.as_ref()?.buffer;
        let cmd = stock::take(self.family)?;
        self.tails.push(cmd);
        vk.ctx.begin_commands(cmd, ffi::VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT).ok()?;
        unsafe { group.record(vk.ctx, cmd, buffer) };
        let ended = unsafe { (vk.ctx.dev.end_command_buffer)(cmd) };
        stock::ended(cmd);
        (ended == ffi::VK_SUCCESS).then_some(cmd)
    }
}

impl Drop for Readback {
    fn drop(&mut self) {
        if let Some(buffer) = self.staging.take() {
            for run in &self.runs {
                let Some((list, offset, count)) = run.ticks(buffer.size) else { continue };
                let words = unsafe { std::slice::from_raw_parts(buffer.mapped.cast::<u64>().add(offset), buffer.size as usize / 8 - offset) };
                pengvin_probe::emit!(Stamps { list, first: 0 }, &words[..count]);
                run.pixels(list, words);
            }
        }
        stock::give(self.family, std::mem::take(&mut self.tails));
    }
}

pub(super) fn prepare(
    vk: &VkBackend,
    lane: usize,
    cmds: &[VkCommandBufferSubmitInfo],
) -> Option<(Vec<VkCommandBufferSubmitInfo>, Readback)> {
    let copies = probe::query_copies(cmds.iter().map(|info| info.commandBuffer))?;
    let mut pending = Readback {
        family: vk.lane_family(lane),
        tails: Vec::new(),
        staging: STAMPS.take(vk.ctx, copies.count * 8),
        runs: Vec::new(),
        next: 0,
    };
    let (commands, measured) = copies.commands(cmds, |group| pending.tail(vk, group), VkCommandBufferSubmitInfo::command);
    pending.runs = copies.runs;
    if !measured {
        pengvin_probe::count!("card: timestamp readback unavailable", 1);
        pending.staging = None;
    }
    Some((commands, pending))
}
