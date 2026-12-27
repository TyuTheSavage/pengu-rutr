use crate::vk::ffi::{
    VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
    VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
};
use crate::vk::{VkBufferAlloc, VkContext};
use pengvin_probe::Mutex;

pub(super) enum Usage {
    Paint,
    Scratch,
    Readback,
    Values,
    Order,
    Told,
    Rows,
    Bins,
}

pub(super) struct Pool {
    usage: Usage,
    idle: Mutex<Idle>,
}

struct Idle {
    buffers: Vec<VkBufferAlloc>,
    bytes: u64,
}

impl Idle {
    fn remove(&mut self, index: usize) -> VkBufferAlloc {
        let held = self.buffers.swap_remove(index);
        self.bytes -= held.size;
        held
    }
}

pub(super) struct Pooled {
    pool: &'static Pool,
    held: Option<VkBufferAlloc>,
}

impl std::ops::Deref for Pooled {
    type Target = VkBufferAlloc;

    fn deref(&self) -> &VkBufferAlloc {
        self.held.as_ref().unwrap()
    }
}

impl Drop for Pooled {
    fn drop(&mut self) {
        if let Some(buffer) = self.held.take() {
            self.pool.give(buffer);
        }
    }
}

impl Pool {
    const BYTES: u64 = 64 << 20;

    pub(super) const fn new(usage: Usage) -> Self {
        Self { usage, idle: Mutex::new(Idle { buffers: Vec::new(), bytes: 0 }) }
    }

    fn screen(&self) -> bool {
        matches!(self.usage, Usage::Paint | Usage::Scratch)
    }

    pub(super) fn take(&'static self, ctx: &'static VkContext, bytes: u64) -> Option<Pooled> {
        let size = if self.screen() { bytes } else { bytes.max(4096) };
        let max = if self.screen() { size } else { size.saturating_mul(2) };
        let reused = {
            let mut idle = self.idle.lock().unwrap_or_else(|e| e.into_inner());
            let slot = idle.buffers.iter().enumerate()
                .filter(|(_, b)| (size..=max).contains(&b.size) && b.belongs_to(ctx))
                .min_by_key(|(_, b)| b.size)
                .map(|(i, _)| i);
            slot.map(|i| idle.remove(i))
        };
        if matches!(self.usage, Usage::Readback) {
            super::readback::count_reuse(reused.is_some());
        }
        let buffer = reused.or_else(|| self.allocate(ctx, size))?;
        Some(Pooled { pool: self, held: Some(buffer) })
    }

    fn allocate(&self, ctx: &'static VkContext, size: u64) -> Option<VkBufferAlloc> {
        let mut usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if self.screen() {
            usage |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        }
        if matches!(self.usage, Usage::Scratch) {
            return ctx.create_buffer(size, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false).ok();
        }
        if matches!(self.usage, Usage::Order | Usage::Told | Usage::Rows | Usage::Bins) {
            usage |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        }
        if matches!(self.usage, Usage::Rows | Usage::Bins) {
            usage |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
        }
        if matches!(self.usage, Usage::Rows) {
            return ctx.create_fed_buffer(size, usage, true).ok().filter(|b| !b.mapped.is_null() && b.device_address != 0);
        }
        if matches!(self.usage, Usage::Order | Usage::Bins) {
            return ctx.create_shared_buffer(size, usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, true).ok()
                .filter(|b| b.device_address != 0);
        }
        let addressed = matches!(self.usage, Usage::Values | Usage::Told);
        let host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        ctx.create_buffer(size, usage, host | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, addressed)
            .or_else(|_| ctx.create_buffer(size, usage, host, addressed))
            .ok()
            .filter(|b| !b.mapped.is_null() && (!addressed || b.device_address != 0))
    }

    fn give(&self, buffer: VkBufferAlloc) {
        let mut evicted = Vec::new();
        let mut idle = self.idle.lock().unwrap_or_else(|e| e.into_inner());
        if self.screen() {
            if buffer.size > Self::BYTES {
                std::mem::swap(&mut evicted, &mut idle.buffers);
                idle.bytes = 0;
                return;
            }
            while idle.buffers.len() >= 16 || idle.bytes + buffer.size > Self::BYTES {
                let old = idle.buffers.remove(0);
                idle.bytes -= old.size;
                evicted.push(old);
            }
        } else if idle.buffers.len() >= 128 || buffer.size > Self::BYTES - idle.bytes {
            return;
        }
        idle.bytes += buffer.size;
        idle.buffers.push(buffer);
    }
}
