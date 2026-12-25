use super::*;

const CHUNK: u32 = 128;

#[repr(C)]
#[derive(Default)]
pub(in crate::d3d12x) struct Job {
    pub pairs: u64,
    pub destination: u64,
    pub stats: u64,
    pub words: u64,
    pub copy: u64,
    pub rows: u32,
    pub most: u32,
}

#[derive(Default)]
pub(super) struct Jobs(Vec<(u64, u32)>);

impl Jobs {
    pub(super) fn clear(&mut self) {
        self.0.clear();
    }
}

impl CommandList {
    pub(super) fn table_job(&mut self) -> Option<*mut Job> {
        if self.table_jobs.0.last().is_none_or(|&(_, used)| used == CHUNK) {
            let at = self.alloc_list_upload(Writer::Cpu, CHUNK as usize * size_of::<Job>(), 64);
            if at == 0 {
                return None;
            }
            self.table_jobs.0.push((at, 0));
        }
        let (at, used) = self.table_jobs.0.last_mut()?;
        let job = unsafe { (*at as *mut Job).add(*used as usize) };
        *used += 1;
        unsafe { job.write(Job::default()) };
        Some(job)
    }

    pub(super) fn sum_tables(&mut self, vk: &backend::VkBackend, cmd: VkCommandBuffer) -> bool {
        let any = !self.table_jobs.0.is_empty();
        for (at, n) in self.table_jobs.0.drain(..) {
            self.pen.own(cmd, *b"KRNL", kernels::Kernel::TableRows as u32);
            commands::run_kernel(vk, cmd, kernels::Kernel::TableRows, &to_gpu_va(at).to_le_bytes(), InternalSite::TabledRecords, n);
        }
        any
    }
}
