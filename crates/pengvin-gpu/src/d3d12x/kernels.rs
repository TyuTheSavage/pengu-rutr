use std::sync::{Arc, OnceLock};

use crate::d3d12x::backend;
use crate::d3d12x::objects::{self, Bound};
use pengvin_shader::spirv as mesh;

include!("kernels/programs.rs");

pub(crate) fn packed_grid(rows: u32, max: u32) -> (u32, u32) {
    let width = max.next_power_of_two();
    ((rows * width).div_ceil(64), width.trailing_zeros())
}

impl Kernel {
    pub(crate) fn tabled(self, packed: bool) -> Option<Self> {
        Some(match (self, packed) {
            (Self::DispatchRecords, false) => Self::DispatchTable,
            (Self::DispatchRecords, true) => Self::DispatchPacked,
            (Self::DrawRecords, false) => Self::DrawTable,
            (Self::DrawRecords, true) => Self::DrawPacked,
            (Self::VisibleDraws, false) => Self::VisibleTable,
            (Self::MeshRecords, false) => Self::MeshTable,
            (Self::MeshRecords, true) => Self::MeshPacked,
            (Self::MeshGrid, false) => Self::GridTable,
            (Self::MeshGrid, true) => Self::GridPacked,
            (Self::MeshStreams, false) => Self::StreamTable,
            _ => return None,
        })
    }
}

pub(super) fn warm(vk: &backend::VkBackend) {
    for &kernel in Kernel::ALL {
        if !vk.keeps_objects() || !objects::warm::can_follow() {
            break;
        }
        objects::warm::restore_kernel(vk, &kernel.module().0);
    }
}

pub(crate) fn bound(kernel: Kernel) -> Option<&'static Arc<Bound>> {
    static BOUND: [OnceLock<Option<Arc<Bound>>>; Kernel::ALL.len()] = [const { OnceLock::new() }; Kernel::ALL.len()];
    BOUND[kernel as usize].get_or_init(|| {
        let vk = backend::get()?;
        let kernel = match kernel {
            Kernel::MeshRegions if vk.rdna1() && crate::settings::settings().rdna1_parallel_regions => Kernel::ParallelRegions,
            _ => kernel,
        };
        let (code, what) = kernel.module();
        crate::vk::warps::name(&code, what);
        let bound = objects::internal_compute(vk, &code)
            .inspect_err(|why| tracing::error!(%why, "internal compute stage object creation failed"))
            .ok()?;
        for &shader in bound.shaders() {
            crate::vk::probe::ours(what, false, shader, false);
        }
        Some(bound)
    }).as_ref()
}

pub(crate) const RECORD_ROW: u64 = size_of::<RecordArgs>() as u64;
const _: () = assert!(size_of::<RecordArgs>() == size_of::<MeshArgs>());

pub(crate) mod stat {
    pub(crate) use super::{CANDIDATES, DROPPED, ODD, ODD_AT, REFUSED, VISIBLE, WANTED, WIDE};
    pub(crate) const WORDS: usize = 32;
}

#[repr(C)]
pub(crate) struct RecordArgs {
    pub source: u64,
    pub destination: u64,
    pub count: u64,
    pub stats: u64,
    pub stride: u32,
    pub max: u32,
    pub words: u32,
    pub pad: u32,
}

#[repr(C)]
pub(crate) struct Packed4Args {
    pub source: u64,
    pub destination: u64,
    pub pairs: u32,
    pub pad: u32,
}

#[repr(C)]
pub(crate) struct MeshArgs {
    pub source: u64,
    pub destination: u64,
    pub count: u64,
    pub stats: u64,
    pub stride: u32,
    pub max: u32,
    pub most: u32,
    pub grid_rows: u32,
}

#[repr(C)]
pub(crate) struct GatherArgs {
    pub table: u64,
    pub scratch: u64,
    pub entries: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct GatherEntry {
    pub destination: u64,
    pub list: u64,
    pub count: u32,
    pub binary: u32,
}

#[repr(C)]
pub(crate) struct PredicateArgs {
    pub source: u64,
    pub destination: u64,
    pub render_if_zero: u32,
    pub pad: u32,
}

/// One draw of a batch: its record as [`RecordArgs`] has it, the `index`th under the count, and the
/// [`STREAM_RECORD`] written for it.
#[repr(C)]
pub(crate) struct RegionArgs {
    pub source: u64,
    pub destination: u64,
    pub count: u64,
    pub stats: u64,
    pub index: u32,
    pub vertices: u32,
    pub group_bytes: u32,
    pub pad: u32,
}

const _: () = assert!(size_of::<RegionArgs>() as u64 == RECORD_ROW);

const _: () = assert!(MESH_ROW_COUNT == 7 && RECORD_ROW == 48);
const _: () = assert!(
    STREAM_RECORD == pengvin_shader::spirv::STREAM_RECORD as u64 && STREAM_INDEXED == pengvin_shader::spirv::STREAM_INDEXED
);

#[cfg(test)]
mod tests {
    use super::Kernel;

    /// A batch's records run as one dispatch over a table of their arguments write what each would alone,
    /// output and stats: records of every length, with and without a count, a count past `max` included.
    #[test]
    #[ignore = "hardware: Vulkan compute with buffer device addresses"]
    fn a_table_of_records_writes_what_each_record_would_alone() {
        use crate::vk::VkContext;
        use crate::vk::harness::Runner;
        use super::{RECORD_ROW, RecordArgs};

        let runner = Runner::new(VkContext::global().expect("Vulkan")).expect("harness runner");
        let source = runner.buffer(1 << 20).expect("source");
        // SAFETY: the buffer is host-visible and `1 << 20` bytes.
        let words = unsafe { std::slice::from_raw_parts_mut(source.mapped.cast::<u32>(), (1 << 20) / 4) };
        for (i, w) in words.iter_mut().enumerate() {
            let mixed = (i as u32).wrapping_mul(2_654_435_761) >> 20;
            *w = if i % 17 == 0 { mixed << 12 } else { mixed % 300 };
        }
        let count_at = source.device_address + 4;
        words[1] = 5;
        // (stride, max, a count, `words` or `most`)
        let records: [(u32, u32, bool, u32); 8] = [(12, 1, false, 4), (16, 3, false, 5), (20, 100, true, 4), (12, 4, true, 5), (32, 700, false, 5), (12, 64, false, 4), (24, 65, true, 4), (20, 2, true, 5)];
        let flat = |bytes: &[u8]| bytes.to_vec();
        for (name, kernel, limit) in [
            ("dispatch", Kernel::DispatchRecords, None),
            ("draw", Kernel::DrawRecords, None),
            ("mesh", Kernel::MeshRecords, None),
            ("mesh packed", Kernel::MeshRecords, Some(13)),
            ("mesh singles", Kernel::MeshRecords, Some(1)),
        ] {
            let packed = limit.is_some();
            let data = records.map(|(s, n, c, w)| (s, n.min(limit.unwrap_or(n)), c, w));
            let records = if packed { &data[..7] } else { &data[..] };
            let alone = runner.pipeline(&kernel.module().0, true).expect("pipeline");
            let code = kernel.tabled(packed).unwrap().module().0;
            let tabled = runner.pipeline(&code, !packed).expect("tabled pipeline");
            let page = 1u64 << 15;
            let out = [runner.buffer(8 * page as usize).expect("out"), runner.buffer(8 * page as usize).expect("out")];
            let stats = [runner.buffer(8 * 4096).expect("stats"), runner.buffer(8 * 4096).expect("stats")];
            for buffer in out.iter().chain(&stats) {
                unsafe { buffer.mapped.cast::<u8>().write_bytes(0, buffer.size as usize) };
            }
            let args = |pass: usize, k: usize| {
                let (stride, max, counted, last) = records[k];
                RecordArgs {
                    source: source.device_address + 4096 * k as u64,
                    destination: out[pass].device_address + page * k as u64,
                    count: if counted { count_at } else { 0 },
                    stats: stats[pass].device_address + 4096 * k as u64,
                    stride,
                    max,
                    words: last,
                    pad: 0,
                }
            };
            let push = |args: &[u8]| {
                let mut push = [0u32; 64];
                for (w, chunk) in push.iter_mut().zip(args.chunks(4)) {
                    *w = u32::from_le_bytes(chunk.try_into().expect("four bytes"));
                }
                push
            };
            for (k, record) in records.iter().enumerate() {
                let args = args(0, k);
                // SAFETY: `RecordArgs` is `repr(C)` words with no padding.
                let bytes = unsafe { std::slice::from_raw_parts((&raw const args).cast::<u8>(), size_of::<RecordArgs>()) };
                runner.dispatch_title(alone, &push(bytes), [record.1.div_ceil(64), 1, 1]).expect("alone");
            }
            let table = runner.buffer(records.len() * RECORD_ROW as usize).expect("table");
            for k in 0..records.len() {
                let args = args(1, k);
                // SAFETY: the table is host-visible and holds a row for every record.
                unsafe { table.mapped.add(k * RECORD_ROW as usize).cast::<RecordArgs>().write_unaligned(args) };
            }
            let max = records.iter().map(|r| r.1).max().unwrap();
            let mut table_push = push(&table.device_address.to_le_bytes());
            let rows = records.len() as u32;
            let groups = if packed {
                let (groups, shift) = super::packed_grid(rows, max);
                table_push[2] = rows;
                table_push[3] = shift;
                [groups, 1, 1]
            } else {
                [max.div_ceil(64), rows, 1]
            };
            runner.dispatch_title(tabled, &table_push, groups).expect("tabled");
            // SAFETY: both passes are done and the buffers host-visible.
            let read = |b: &crate::vk::VkBufferAlloc| unsafe { flat(std::slice::from_raw_parts(b.mapped, b.size as usize)) };
            assert!(read(&out[0]) == read(&out[1]), "{name}: the tabled run's records differ from each alone");
            let (a, b) = (read(&stats[0]), read(&stats[1]));
            // Which odd record a block keeps is the last wave's to store it, alone or not: the counts are what's exact.
            let sample = |w: usize| (super::stat::ODD_AT..super::stat::ODD + 5).contains(&(w % 1024));
            let differ: Vec<usize> = (0..a.len() / 4).filter(|&w| !sample(w) && a[4 * w..4 * w + 4] != b[4 * w..4 * w + 4]).collect();
            assert!(differ.is_empty(), "{name}: the tabled run's stats differ from each alone at words {differ:?}");
            assert!(read(&out[0]).iter().any(|&b| b != 0), "{name}: nothing was written");
            runner.destroy(alone);
            runner.destroy(tabled);
        }
    }
}
