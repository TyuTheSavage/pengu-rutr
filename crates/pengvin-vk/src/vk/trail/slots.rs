use std::sync::atomic::{AtomicU32, Ordering::{Acquire, Relaxed, Release}};

use super::super::context::{VkBufferAlloc, VkContext};
use super::super::ffi::*;
use super::{ASKED, WANTED, Way, way};

const WORDS: usize = 4;
const STARTED: usize = 0;
const CLEAR: usize = 1;
const ENDED: usize = 3;

pub struct Slots {
    way: Way,
    memory: VkBufferAlloc,
    count: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Told {
    pub started: bool,
    pub clear: bool,
    pub ended: bool,
}

impl Slots {
    #[cold]
    pub fn open(count: usize) -> Option<Self> {
        if !ASKED.load(Relaxed) && !WANTED.load(Relaxed) {
            return None;
        }
        let ctx = VkContext::opened()?;
        let way = way(ctx, true)?;
        let bytes = count * WORDS * size_of::<u32>();
        let memory = ctx
            .create_shared_buffer(
                bytes as u64,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                true,
            )
            .inspect_err(|why| tracing::warn!(%why, "device fault: no memory for the card to mark its passes in"))
            .ok()?;
        if memory.mapped.is_null() || memory.device_address == 0 {
            return None;
        }
        unsafe { memory.mapped.write_bytes(0, bytes) };
        Some(Self { way, memory, count })
    }

    fn at(&self, pass: u32, word: usize) -> u64 {
        self.memory.device_address + ((pass as usize % self.count * WORDS + word) * size_of::<u32>()) as u64
    }

    fn word(&self, pass: u32, word: usize) -> &AtomicU32 {
        unsafe { AtomicU32::from_ptr(self.memory.mapped.cast::<u32>().add(pass as usize % self.count * WORDS + word)) }
    }

    pub fn start(&self, cmd: VkCommandBuffer, pass: u32) {
        self.way.write(cmd, self.at(pass, STARTED), pass, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT);
    }

    pub fn end(&self, cmd: VkCommandBuffer, pass: u32, last: bool) {
        match self.way {
            Way::Passing(mark) if last => unsafe { mark(cmd, self.at(pass, ENDED - 1), pass) },
            Way::Passing(_) => {}
            Way::Timeline(_) => self.way.write(cmd, self.at(pass, ENDED), pass, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT),
        }
    }

    pub fn forget(&self, pass: u32) {
        (0..WORDS).for_each(|word| self.word(pass, word).store(0, Release));
    }

    pub fn told(&self, pass: u32) -> Told {
        let holds = |word| self.word(pass, word).load(Acquire) == pass;
        Told { started: holds(STARTED), clear: holds(CLEAR), ended: holds(ENDED) }
    }
}
