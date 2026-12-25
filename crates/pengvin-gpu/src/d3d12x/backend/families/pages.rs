use crate::vk::context::{VkBufferAlloc, VkContext};
use crate::vk::ffi::{
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
};

const HOST: u32 = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
const LOCAL: u32 = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
const PAGE: u64 = 4 << 20;
const LOCAL_LIMIT: u64 = 32 << 20;
const HOST_LIMIT: u64 = 256 << 20;

#[derive(Default)]
pub(super) struct Pages {
    pages: Vec<Page>,
    local: u64,
    host: u64,
}

struct Page {
    buffer: VkBufferAlloc,
    used: u64,
}

impl Pages {
    fn add(&mut self, ctx: &'static VkContext, size: u64) -> Option<usize> {
        let size = size.next_multiple_of(PAGE);
        let allocate = |types| {
            let b = ctx
                .create_shared_buffer_in(
                    size,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    HOST,
                    true,
                    types,
                )
                .ok()?;
            if b.mapped.is_null()
                || b.device_address == 0
                || !b.device_address.is_multiple_of(16)
                || b.device_address.checked_add(size).is_none()
            {
                return None;
            }
            Some(b)
        };
        let buffer = if self.local + size <= LOCAL_LIMIT
            && let Some(kind) = ctx.find_memory_type(u32::MAX, HOST | LOCAL, 0)
            && ctx.device_local_fits(kind, size)
            && let Some(buffer) = allocate(1 << kind)
        {
            self.local += size;
            buffer
        } else {
            if self.host + size > HOST_LIMIT {
                return None;
            }
            let mut types = 0;
            let memory = &ctx.memory_properties;
            for (i, kind) in memory
                .memoryTypes
                .iter()
                .take(memory.memoryTypeCount as usize)
                .enumerate()
            {
                let heap = &memory.memoryHeaps[kind.heapIndex as usize];
                if kind.propertyFlags & LOCAL == 0
                    && heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT == 0
                {
                    types |= 1 << i;
                }
            }
            let buffer = allocate(types)?;
            self.host += size;
            buffer
        };
        let index = self.pages.len();
        self.pages.push(Page { buffer, used: 0 });
        tracing::debug!(
            local_bytes = self.local,
            host_bytes = self.host,
            "shader family pages"
        );
        Some(index)
    }

    pub(super) fn place(
        &mut self,
        ctx: &'static VkContext,
        variant: u32,
        program: &[u8],
    ) -> Option<u64> {
        let start = variant.checked_add(1)?;
        let prefix = (start as usize).checked_mul(16)?;
        let size = prefix.checked_add(program.len())? as u64;
        let count = u32::try_from(program.len() / 16).ok()?;
        if count == 0 || !program.len().is_multiple_of(16) {
            return None;
        }
        let space = self.pages.iter().position(|page| page.buffer.size - page.used >= size);
        let index = match space {
            Some(index) => index,
            None => self.add(ctx, size)?,
        };
        let page = &mut self.pages[index];
        let buffer = &page.buffer;
        let address = buffer.device_address + page.used;
        let mut header = [0u8; 16];
        header[..4].copy_from_slice(&start.to_le_bytes());
        header[4..8].copy_from_slice(&count.to_le_bytes());
        unsafe {
            let base = buffer.mapped.add(page.used as usize);
            std::ptr::write_bytes(base, 0, prefix - 16);
            std::ptr::copy_nonoverlapping(header.as_ptr(), base.add(prefix - 16), 16);
            std::ptr::copy_nonoverlapping(program.as_ptr(), base.add(prefix), program.len());
        }
        page.used += size;
        Some(address)
    }
}
