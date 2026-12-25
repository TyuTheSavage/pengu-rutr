use std::fs::OpenOptions;
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};
use std::ptr;
use std::time::Instant;

use pengvin_linux::{mem, sys};

use super::{GRAIN, Um, binds, stores};
use crate::vk::ffi::*;

#[repr(C)]
struct Create {
    memfd: u32,
    flags: u32,
    offset: u64,
    size: u64,
}

impl Um {
    pub(super) fn dense_heap(&self, bytes: u64) -> Option<(binds::Name, usize)> {
        if !self.ctx.extensions.dma_buf
            || !(256 << 20..=2 << 30).contains(&bytes)
            || !bytes.is_multiple_of(GRAIN)
            || mem::available() < bytes as usize + (4 << 30)
        {
            return None;
        }
        let ram = self.ram?;
        let query: PFN_vkGetMemoryFdPropertiesKHR = unsafe {
            load_device_fn(self.ctx.inst.get_device_proc_addr, self.ctx.device, c"vkGetMemoryFdPropertiesKHR")?
        };
        let device = OpenOptions::new().read(true).write(true).open("/dev/udmabuf").ok()?;
        let file = sys::memfd(c"title heap", libc::MFD_ALLOW_SEALING | libc::MFD_CLOEXEC, bytes as usize).ok()?;
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, libc::F_SEAL_SHRINK) } != 0 {
            return None;
        }
        let create = Create { memfd: file.as_raw_fd() as u32, flags: 1, offset: 0, size: bytes };
        let store = mem::store(mem::Pages {
            kind: mem::Kind::Ram,
            fd: file.into_raw_fd(),
            ours: true,
            bytes: bytes as usize,
            grain: bytes.next_power_of_two() as usize,
            offsets: vec![Some(0)],
            whole: false,
            window: true,
        }).ok()?;
        let made = mem::window(store).and_then(|cpu| {
            let at = cpu as *mut libc::c_void;
            if unsafe { libc::madvise(at, bytes as usize, libc::MADV_HUGEPAGE) } != 0
                || unsafe { libc::madvise(at, bytes as usize, libc::MADV_POPULATE_WRITE) } != 0
            {
                return None;
            }
            let began = Instant::now();
            let mem::Large { made, refused } = mem::make_large(cpu..cpu + bytes as usize);
            tracing::info!(made, refused, ms = began.elapsed().as_millis(), "title heap: gathered into large pages");
            let fd = unsafe { libc::ioctl(device.as_raw_fd(), 0x4018_7542, &raw const create) };
            if fd < 0 {
                return None;
            }
            let fd = unsafe { OwnedFd::from_raw_fd(fd) };
            let mut props = VkMemoryFdPropertiesKHR {
                sType: VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
                pNext: ptr::null_mut(),
                memoryTypeBits: 0,
            };
            let handle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT;
            let result = unsafe { query(self.ctx.device, handle, fd.as_raw_fd(), &mut props) };
            if result != VK_SUCCESS || props.memoryTypeBits & (1 << ram) == 0 {
                tracing::debug!(result, ram, types = props.memoryTypeBits, "title heap: the card did not offer cached RAM for this buffer");
                return None;
            }
            let import = VkImportMemoryFdInfoKHR {
                sType: VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
                pNext: ptr::null(),
                handleType: handle,
                fd: fd.as_raw_fd(),
            };
            let info = VkMemoryAllocateInfo {
                sType: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                pNext: (&raw const import).cast(),
                allocationSize: bytes,
                memoryTypeIndex: ram,
            };
            let mut memory = VK_NULL_HANDLE;
            crate::footprint::site(crate::footprint::Site::UmPool);
            if unsafe { (self.ctx.dev.allocate_memory)(self.ctx.device, &info, ptr::null(), &mut memory) } != VK_SUCCESS {
                return None;
            }
            let _ = fd.into_raw_fd();
            Some((binds::Name::Memory(memory), cpu))
        });
        if let Some((name, _)) = made {
            stores().insert(name, store);
            tracing::info!(mib = bytes >> 20, "title heap: the card shares the CPU's large-page backing");
        } else {
            let _ = mem::close(store);
        }
        made
    }
}
