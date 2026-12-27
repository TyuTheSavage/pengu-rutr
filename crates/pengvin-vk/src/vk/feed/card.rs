
use std::collections::VecDeque;

use super::super::context::VkQueueHandle;
use super::super::ffi::*;
use super::super::arena::Pieces;
use super::super::host::ArenaMissing;
use super::{Copies, Region, SendResult};

pub const STAGING: u64 = 64 << 20;

pub const BUDGET: usize = (STAGING / 4) as usize;

#[derive(Debug)]
pub(super) struct Ring {
    size: u64,
    head: u64,
    used: VecDeque<(u64, u64, u64)>,
}

impl Ring {
    pub fn new(size: u64) -> Self {
        Self {
            size,
            head: 0,
            used: VecDeque::new(),
        }
    }

    pub fn room(&self, len: u64) -> Option<u64> {
        if len > self.size {
            return None;
        }
        let Some(&(_, oldest, _)) = self.used.front() else {
            return Some(0);
        };
        if oldest < self.head {
            if self.head + len <= self.size {
                Some(self.head)
            } else {
                (len <= oldest).then_some(0)
            }
        } else {
            (self.head + len <= oldest).then_some(self.head)
        }
    }

    /// Returns `(at, len)` for the largest contiguous free slice up to `want` (at least `min_len`).
    pub fn room_up_to(&self, want: u64, min_len: u64) -> Option<(u64, u64)> {
        let want = want.min(self.size);
        if want < min_len {
            return None;
        }
        let Some(&(_, oldest, _)) = self.used.front() else {
            return Some((0, want));
        };
        if oldest < self.head {
            let tail = self.size - self.head;
            if tail >= want {
                Some((self.head, want))
            } else if oldest >= want {
                Some((0, want))
            } else if tail >= oldest && tail >= min_len {
                Some((self.head, tail))
            } else if oldest >= min_len {
                Some((0, oldest))
            } else {
                None
            }
        } else {
            let avail = oldest - self.head;
            (avail >= min_len).then_some((self.head, avail.min(want)))
        }
    }

    pub fn taken(&mut self, value: u64, at: u64, len: u64) {
        self.head = at + len;
        self.used.push_back((value, at, at + len));
    }

    pub fn settle(&mut self, reached: u64) {
        while self
            .used
            .front()
            .is_some_and(|&(value, _, _)| value <= reached)
        {
            self.used.pop_front();
        }
        if self.used.is_empty() {
            self.head = 0;
        }
    }

    pub fn oldest(&self) -> Option<u64> {
        self.used.front().map(|&(value, _, _)| value)
    }
}

pub struct On<'a> {
    pub device: VkDevice,
    pub dev: &'a VkDeviceFns,
    pub queue: VkQueueHandle,
    pub memory: &'a VkPhysicalDeviceMemoryProperties,
    pub arena: Pieces,
    pub origin: u64,
}

pub struct VkCopies {
    device: VkDevice,
    queue: VkQueueHandle,
    arena: Pieces,
    origin: u64,
    clock: VkSemaphore,
    staging: VkBuffer,
    memory: VkDeviceMemory,
    mapped: *mut u8,
    host_cached: bool,
    ring: Ring,
    pool: VkCommandPool,
    running: VecDeque<(u64, VkCommandBuffer)>,
    spare: Vec<VkCommandBuffer>,
    copies_buf: Vec<VkBufferCopy>,
    destroy_buffer: PFN_vkDestroyBuffer,
    free_memory: PFN_vkFreeMemory,
    destroy_semaphore: PFN_vkDestroySemaphore,
    destroy_command_pool: PFN_vkDestroyCommandPool,
    allocate_command_buffers: PFN_vkAllocateCommandBuffers,
    reset_command_buffer: PFN_vkResetCommandBuffer,
    begin_command_buffer: PFN_vkBeginCommandBuffer,
    end_command_buffer: PFN_vkEndCommandBuffer,
    cmd_copy_buffer: PFN_vkCmdCopyBuffer,
    cmd_fill_buffer: PFN_vkCmdFillBuffer,
    queue_submit2: PFN_vkQueueSubmit2,
    get_semaphore_counter_value: PFN_vkGetSemaphoreCounterValue,
}

// SAFETY: the mapped staging memory is written only under the feed's lock.
unsafe impl Send for VkCopies {}

/// The copies of `regions` that land in `buffer`, one of the arena's buffers; refused if any of
/// them is in none.
fn fill_buffer_copies(
    arena: Pieces,
    buffer: VkBuffer,
    origin: u64,
    at: u64,
    regions: &[Region],
    out: &mut Vec<VkBufferCopy>,
) -> Result<(), VkResult> {
    out.clear();
    for region in regions {
        let offset = region
            .at
            .checked_sub(origin)
            .ok_or(VK_ERROR_INITIALIZATION_FAILED)?;
        for (to, dst, skip, size) in arena.spread(offset, region.len)? {
            if to == buffer {
                out.push(VkBufferCopy {
                    srcOffset: at + region.from + skip,
                    dstOffset: dst,
                    size,
                });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
fn buffer_copies(
    arena: Pieces,
    origin: u64,
    at: u64,
    regions: &[Region],
) -> Result<Vec<(VkBuffer, VkBufferCopy)>, VkResult> {
    let mut out = Vec::new();
    let mut copies = Vec::new();
    for buffer in arena.buffers() {
        fill_buffer_copies(arena, buffer, origin, at, regions, &mut copies)?;
        out.extend(copies.iter().map(|&copy| (buffer, copy)));
    }
    Ok(out)
}

fn staging_type(memory: &VkPhysicalDeviceMemoryProperties, allowed: u32) -> Option<(u32, bool)> {
    let want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    let types = &memory.memoryTypes[..(memory.memoryTypeCount as usize).min(32)];
    (0..types.len() as u32)
        .filter(|&kind| {
            allowed & (1 << kind) != 0 && types[kind as usize].propertyFlags & want == want
        })
        .min_by_key(|&kind| {
            let flags = types[kind as usize].propertyFlags;
            (
                flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT != 0,
                flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT == 0,
            )
        })
        .map(|kind| {
            let cached =
                types[kind as usize].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT != 0;
            (kind, cached)
        })
}

impl VkCopies {
    /// The arena's buffers once a hole in it is filled. Fills that finish at once may tell in
    /// either order; an older list never replaces a newer one.
    pub(super) fn set_arena(&mut self, arena: Pieces) {
        if arena.newer_than(&self.arena) {
            self.arena = arena;
        }
    }

    pub fn new(on: On<'_>) -> Result<(Self, VkSemaphore), ArenaMissing> {
        let On {
            device,
            dev,
            queue,
            memory,
            arena,
            origin,
        } = on;
        let unmade = |call, result| ArenaMissing::Made { call, result };
        let kind = VkSemaphoreTypeCreateInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            pNext: std::ptr::null(),
            semaphoreType: VK_SEMAPHORE_TYPE_TIMELINE,
            initialValue: 0,
        };
        let info = VkSemaphoreCreateInfo {
            sType: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            pNext: (&raw const kind).cast(),
            flags: 0,
        };
        let mut clock = VK_NULL_HANDLE;
        let made = unsafe { (dev.create_semaphore)(device, &info, std::ptr::null(), &mut clock) };
        if made != VK_SUCCESS {
            return Err(unmade("vkCreateSemaphore", made));
        }
        let mut copies = Self {
            device,
            queue,
            arena,
            origin,
            clock,
            staging: VK_NULL_HANDLE,
            memory: VK_NULL_HANDLE,
            mapped: std::ptr::null_mut(),
            host_cached: false,
            ring: Ring::new(STAGING),
            pool: VK_NULL_HANDLE,
            running: VecDeque::new(),
            spare: Vec::new(),
            copies_buf: Vec::new(),
            destroy_buffer: dev.destroy_buffer,
            free_memory: dev.free_memory,
            destroy_semaphore: dev.destroy_semaphore,
            destroy_command_pool: dev.destroy_command_pool,
            allocate_command_buffers: dev.allocate_command_buffers,
            reset_command_buffer: dev.reset_command_buffer,
            begin_command_buffer: dev.begin_command_buffer,
            end_command_buffer: dev.end_command_buffer,
            cmd_copy_buffer: dev.cmd_copy_buffer,
            cmd_fill_buffer: dev.cmd_fill_buffer,
            queue_submit2: dev.queue_submit2,
            get_semaphore_counter_value: dev.get_semaphore_counter_value,
        };
        let give_up = |mut copies: Self, call, result| {
            unsafe { copies.destroy() };
            Err(unmade(call, result))
        };
        let info = VkBufferCreateInfo {
            sType: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: 0,
            size: STAGING,
            usage: VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            sharingMode: VK_SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: std::ptr::null(),
        };
        let made =
            unsafe { (dev.create_buffer)(device, &info, std::ptr::null(), &mut copies.staging) };
        if made != VK_SUCCESS {
            return give_up(copies, "vkCreateBuffer", made);
        }
        let mut needs = VkMemoryRequirements::default();
        unsafe { (dev.get_buffer_memory_requirements)(device, copies.staging, &mut needs) };
        let Some((kind, host_cached)) = staging_type(memory, needs.memoryTypeBits) else {
            return give_up(
                copies,
                "a host-coherent memory type",
                VK_ERROR_FEATURE_NOT_PRESENT,
            );
        };
        copies.host_cached = host_cached;
        let info = VkMemoryAllocateInfo {
            sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            pNext: std::ptr::null(),
            allocationSize: needs.size,
            memoryTypeIndex: kind,
        };
        crate::footprint::site(crate::footprint::Site::FeedCopies);
        let made =
            unsafe { (dev.allocate_memory)(device, &info, std::ptr::null(), &mut copies.memory) };
        if made != VK_SUCCESS {
            return give_up(copies, "vkAllocateMemory", made);
        }
        let bound = unsafe { (dev.bind_buffer_memory)(device, copies.staging, copies.memory, 0) };
        if bound != VK_SUCCESS {
            return give_up(copies, "vkBindBufferMemory", bound);
        }
        let mut mapped: *mut std::ffi::c_void = std::ptr::null_mut();
        let made =
            unsafe { (dev.map_memory)(device, copies.memory, 0, VK_WHOLE_SIZE, 0, &mut mapped) };
        if made != VK_SUCCESS {
            return give_up(copies, "vkMapMemory", made);
        }
        copies.mapped = mapped.cast();
        let info = VkCommandPoolCreateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            pNext: std::ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queueFamilyIndex: copies.queue.family(),
        };
        let made =
            unsafe { (dev.create_command_pool)(device, &info, std::ptr::null(), &mut copies.pool) };
        if made != VK_SUCCESS {
            return give_up(copies, "vkCreateCommandPool", made);
        }
        Ok((copies, clock))
    }

    fn reached(&self) -> Result<u64, VkResult> {
        let mut value = 0;
        let read =
            unsafe { (self.get_semaphore_counter_value)(self.device, self.clock, &mut value) };
        if read == VK_SUCCESS {
            crate::vk::sent::observed(self.clock, value);
            Ok(value)
        } else {
            Err(read)
        }
    }

    fn settle(&mut self, reached: u64) {
        self.ring.settle(reached);
        while self
            .running
            .front()
            .is_some_and(|&(value, _)| value <= reached)
        {
            if let Some((_, cmd)) = self.running.pop_front() {
                self.spare.push(cmd);
            }
        }
    }

    fn room(&mut self, len: u64) -> Result<Result<u64, (VkSemaphore, u64)>, VkResult> {
        let reached = self.reached()?;
        self.settle(reached);
        if let Some(at) = self.ring.room(len) {
            return Ok(Ok(at));
        }
        let Some(oldest) = self.ring.oldest() else {
            return Err(VK_ERROR_OUT_OF_HOST_MEMORY);
        };
        Ok(Err((self.clock, oldest)))
    }

    fn command(&mut self) -> Result<VkCommandBuffer, VkResult> {
        if let Some(cmd) = self.spare.pop() {
            let reset = unsafe { (self.reset_command_buffer)(cmd, 0) };
            return if reset == VK_SUCCESS {
                Ok(cmd)
            } else {
                self.spare.push(cmd);
                Err(reset)
            };
        }
        let info = VkCommandBufferAllocateInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            pNext: std::ptr::null(),
            commandPool: self.pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount: 1,
        };
        let mut cmd: VkCommandBuffer = 0;
        let made = unsafe { (self.allocate_command_buffers)(self.device, &info, &mut cmd) };
        if made == VK_SUCCESS {
            Ok(cmd)
        } else {
            Err(made)
        }
    }

    fn record(
        &mut self,
        cmd: VkCommandBuffer,
        at: u64,
        regions: &[Region],
        zeros: &[(u64, u64)],
    ) -> Result<(), VkResult> {
        let begin = VkCommandBufferBeginInfo {
            sType: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: std::ptr::null(),
            flags: crate::vk::commands::usage(VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT),
            pInheritanceInfo: std::ptr::null(),
        };
        let begun = unsafe { (self.begin_command_buffer)(cmd, &begin) };
        if begun != VK_SUCCESS {
            return Err(begun);
        }
        crate::vk::probe::began(cmd, 0, begin.flags);
        for &(dst, len) in zeros {
            let dst = dst
                .checked_sub(self.origin)
                .ok_or(VK_ERROR_INITIALIZATION_FAILED)?;
            for (buffer, dst, _, len) in self.arena.spread(dst, len)? {
                unsafe { (self.cmd_fill_buffer)(cmd, buffer, dst, len, 0) };
            }
        }
        if !regions.is_empty() {
            let arena = self.arena;
            for buffer in arena.buffers() {
                fill_buffer_copies(arena, buffer, self.origin, at, regions, &mut self.copies_buf)?;
                if self.copies_buf.is_empty() {
                    continue;
                }
                unsafe {
                    (self.cmd_copy_buffer)(
                        cmd,
                        self.staging,
                        buffer,
                        self.copies_buf.len() as u32,
                        self.copies_buf.as_ptr(),
                    )
                };
            }
        }
        crate::vk::probe::ending(cmd);
        let ended = unsafe { (self.end_command_buffer)(cmd) };
        if ended == VK_SUCCESS {
            Ok(())
        } else {
            Err(ended)
        }
    }

    /// # Safety
    ///
    /// The device still exists, has finished every copy, and is sent no more.
    pub unsafe fn destroy(&mut self) {
        if self.clock == VK_NULL_HANDLE {
            return;
        }
        if self.pool != VK_NULL_HANDLE {
            unsafe { (self.destroy_command_pool)(self.device, self.pool, std::ptr::null()) };
        }
        if self.staging != VK_NULL_HANDLE {
            unsafe { (self.destroy_buffer)(self.device, self.staging, std::ptr::null()) };
        }
        if self.memory != VK_NULL_HANDLE {
            unsafe { (self.free_memory)(self.device, self.memory, std::ptr::null()) };
        }
        unsafe { (self.destroy_semaphore)(self.device, self.clock, std::ptr::null()) };
        self.running.clear();
        self.spare.clear();
        self.pool = VK_NULL_HANDLE;
        self.staging = VK_NULL_HANDLE;
        self.memory = VK_NULL_HANDLE;
        self.mapped = std::ptr::null_mut();
        self.clock = VK_NULL_HANDLE;
    }
}

impl Copies for VkCopies {
    fn budget(&self) -> usize {
        BUDGET
    }

    fn reserve_direct(
        &mut self,
        want: usize,
        min_len: usize,
    ) -> Result<Option<(u64, *mut u8, usize)>, VkResult> {
        if !self.host_cached || self.clock == VK_NULL_HANDLE || self.mapped.is_null() {
            return Ok(None);
        }
        let reached = self.reached()?;
        self.settle(reached);
        let Some((at, avail)) = self.ring.room_up_to(want as u64, min_len as u64) else {
            return Ok(None);
        };
        // SAFETY: `[at, at + avail)` lies within the mapped staging ring and is not read by any in-flight copy.
        Ok(Some((at, unsafe { self.mapped.add(at as usize) }, avail as usize)))
    }

    fn send_direct(
        &mut self,
        at: u64,
        len: u64,
        regions: &[Region],
        zeros: &[(u64, u64)],
        waits: &[(VkSemaphore, u64)],
        signal: u64,
    ) -> Result<SendResult, VkResult> {
        if self.clock == VK_NULL_HANDLE {
            return Err(VK_ERROR_DEVICE_LOST);
        }
        let cmd = self.command()?;
        let sent = self
            .record(cmd, at, regions, zeros)
            .and_then(|()| self.queue.submit_copy(self.queue_submit2, cmd, waits, (self.clock, signal)));
        match sent {
            Ok(()) => {
                if len != 0 {
                    self.ring.taken(signal, at, len);
                }
                self.running.push_back((signal, cmd));
                Ok(SendResult::Ok)
            }
            Err(result) => {
                self.spare.push(cmd);
                Err(result)
            }
        }
    }

    fn send(
        &mut self,
        staged: &[u8],
        regions: &[Region],
        zeros: &[(u64, u64)],
        waits: &[(VkSemaphore, u64)],
        signal: u64,
    ) -> Result<SendResult, VkResult> {
        if self.clock == VK_NULL_HANDLE {
            return Err(VK_ERROR_DEVICE_LOST);
        }
        let len = staged.len() as u64;
        let at = if len == 0 {
            let reached = self.reached()?;
            self.settle(reached);
            0
        } else {
            let at = match self.room(len)? {
                Ok(at) => at,
                Err((sem, val)) => return Ok(SendResult::Wait(sem, val)),
            };
            // SAFETY: `[at, at + len)` is inside the mapped ring and read by no copy the card runs.
            unsafe {
                super::parallel::parallel_copy(staged, self.mapped.add(at as usize));
            }
            at
        };
        self.send_direct(at, len, regions, zeros, waits, signal)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_copy_lands_at_its_title_address_less_the_buffers_origin() {
        let region = |from, at, len| Region { from, at, len };
        let regions = [
            region(0, 0x40_0000, 0x1000),
            region(0x1000, 0x40_8000, 0x2000),
        ];
        let whole = Pieces::whole(7);
        let copies = buffer_copies(whole, 0x40_0000, 0x100, &regions).unwrap();
        let got: Vec<(u64, u64, u64, u64)> = copies
            .iter()
            .map(|&(b, c)| (b, c.srcOffset, c.dstOffset, c.size))
            .collect();
        assert_eq!(got, [(7, 0x100, 0, 0x1000), (7, 0x1100, 0x8000, 0x2000)]);
        let copies = buffer_copies(whole, 0, 0x100, &regions).unwrap();
        assert_eq!(copies[1].1.dstOffset, 0x40_8000);
        assert_eq!(
            buffer_copies(whole, 0x40_0000, 0, &[region(0, 0x3f_f000, 0x1000)]).err(),
            Some(VK_ERROR_INITIALIZATION_FAILED)
        );
    }

    #[test]
    fn ring_room_up_to_wraps_and_respects_min_len() {
        let mut ring = Ring::new(1024);
        assert_eq!(ring.room_up_to(512, 128), Some((0, 512)));
        ring.taken(1, 0, 768);
        assert_eq!(ring.room_up_to(512, 128), Some((768, 256)));
        assert_eq!(ring.room_up_to(512, 300), None);
        ring.taken(2, 768, 200);
        ring.settle(1);
        assert_eq!(ring.room_up_to(512, 128), Some((0, 512)));
        ring.taken(3, 0, 512);
        assert_eq!(ring.room_up_to(400, 128), Some((512, 256)));
        assert_eq!(ring.room_up_to(400, 300), None);
    }
}
