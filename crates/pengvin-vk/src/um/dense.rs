use std::ffi::CStr;
use std::fs::OpenOptions;
use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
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

static UDMABUF_UNAVAILABLE: AtomicBool = AtomicBool::new(false);

struct TempMap {
    base: *mut libc::c_void,
    len: usize,
}

impl Drop for TempMap {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.base, self.len) };
    }
}

fn populate_large_memfd(fd: i32, total: usize, collapse: bool) -> Option<(mem::Large, u128)> {
    let grain = GRAIN as usize;
    let span = total.checked_add(grain)?;
    let res = unsafe {
        libc::mmap(
            ptr::null_mut(),
            span,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if res == libc::MAP_FAILED {
        return None;
    }
    let _guard = TempMap { base: res, len: span };
    let aligned = (res as usize).next_multiple_of(grain);
    let got = unsafe {
        libc::mmap(
            aligned as *mut libc::c_void,
            total,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED | libc::MAP_FIXED,
            fd,
            0,
        )
    };
    if got != aligned as *mut libc::c_void {
        return None;
    }
    let began = Instant::now();
    if unsafe { libc::madvise(got, total, libc::MADV_HUGEPAGE) } != 0
        || unsafe { libc::madvise(got, total, libc::MADV_POPULATE_WRITE) } != 0
    {
        return None;
    }
    let large = if collapse {
        mem::make_large(aligned..aligned + total)
    } else {
        mem::Large::default()
    };
    Some((large, began.elapsed().as_millis()))
}

impl Um {
    fn make_dense_backing(
        &self,
        bytes: u64,
        phase: u64,
        headroom: usize,
        label: &'static CStr,
        collapse: bool,
    ) -> Option<(binds::Name, usize, mem::Store, mem::Large, u128)> {
        let phase = phase & (GRAIN - 1);
        if !self.ctx.extensions.dma_buf
            || !bytes.is_multiple_of(GRAIN)
            || !phase.is_multiple_of(mem::PAGE as u64)
        {
            return None;
        }
        let total = phase.checked_add(bytes)?.next_multiple_of(GRAIN);
        if mem::available() < total as usize + headroom {
            return None;
        }
        let ram = self.ram?;
        let query: PFN_vkGetMemoryFdPropertiesKHR = unsafe {
            load_device_fn(self.ctx.inst.get_device_proc_addr, self.ctx.device, c"vkGetMemoryFdPropertiesKHR")?
        };
        let device = match OpenOptions::new().read(true).write(true).open("/dev/udmabuf") {
            Ok(device) => device,
            Err(_) => {
                UDMABUF_UNAVAILABLE.store(true, Ordering::Relaxed);
                return None;
            }
        };
        let file = sys::memfd(label, libc::MFD_ALLOW_SEALING | libc::MFD_CLOEXEC, total as usize).ok()?;
        if unsafe { libc::fcntl(file.as_raw_fd(), libc::F_ADD_SEALS, libc::F_SEAL_SHRINK) } != 0 {
            return None;
        }
        // When `phase != 0`, populate and collapse the 2 MiB shmem folios at file offset 0 before
        // mapping the `window` at `phase`: Linux only installs 2 MiB PMDs when VA and file offset
        // share the same 2 MiB phase (`(va & 0x1fffff) == (off & 0x1fffff)`).
        let pre_populated = if phase != 0 {
            Some(populate_large_memfd(file.as_raw_fd(), total as usize, collapse)?)
        } else {
            None
        };
        let create = Create { memfd: file.as_raw_fd() as u32, flags: 1, offset: phase, size: bytes };
        let store = mem::store(mem::Pages {
            kind: mem::Kind::Ram,
            fd: file.into_raw_fd(),
            ours: true,
            bytes: bytes as usize,
            grain: bytes.next_power_of_two() as usize,
            offsets: vec![Some(phase)],
            whole: false,
            window: true,
            homed: false,
        })
        .ok()?;
        let made = mem::window(store).and_then(|cpu| {
            let (large, ms) = if let Some(done) = pre_populated {
                done
            } else {
                let at = cpu as *mut libc::c_void;
                let began = Instant::now();
                if unsafe { libc::madvise(at, bytes as usize, libc::MADV_HUGEPAGE) } != 0
                    || unsafe { libc::madvise(at, bytes as usize, libc::MADV_POPULATE_WRITE) } != 0
                {
                    return None;
                }
                // Boot heaps use `MADV_COLLAPSE`; named pools rely on `MADV_HUGEPAGE` +
                // `MADV_POPULATE_WRITE` so 2 MiB shmem folios are populated directly under
                // `shmem_enabled=advise` without forcing synchronous compaction.
                let large = if collapse {
                    mem::make_large(cpu..cpu + bytes as usize)
                } else {
                    mem::Large::default()
                };
                (large, began.elapsed().as_millis())
            };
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
            Some((binds::Name::Memory(memory), cpu, large, ms))
        });
        if let Some((name, cpu, large, ms)) = made {
            Some((name, cpu, store, large, ms))
        } else {
            let _ = mem::close(store);
            None
        }
    }

    pub(super) fn dense_heap(&self, bytes: u64) -> Option<(binds::Name, usize)> {
        if !(256 << 20..=2 << 30).contains(&bytes) {
            return None;
        }
        let (name, cpu, store, mem::Large { made, refused }, ms) =
            self.make_dense_backing(bytes, 0, 4 << 30, c"title heap", true)?;
        tracing::info!(made, refused, ms, "title heap: gathered into large pages");
        stores().insert(name, store);
        tracing::info!(mib = bytes >> 20, "title heap: the card shares the CPU's large-page backing");
        Some((name, cpu))
    }

    pub(super) fn dense_named_pool(&self, bytes: u64, phase: u64) -> Option<(binds::Name, usize)> {
        if UDMABUF_UNAVAILABLE.load(Ordering::Relaxed)
            || !(32 << 20..=2 << 30).contains(&bytes)
        {
            return None;
        }
        let (name, cpu, store, _, ms) =
            self.make_dense_backing(bytes, phase, 4 << 30, c"title dense pool", false)?;
        stores().insert(name, store);
        tracing::info!(
            mib = bytes >> 20,
            phase_kib = (phase & (GRAIN - 1)) >> 10,
            ms,
            "title dense pool: backed with 2 MiB huge-page udmabuf"
        );
        Some((name, cpu))
    }
}
