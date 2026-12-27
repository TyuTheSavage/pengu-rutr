//! 32-byte `CBV_SRV_UAV` slots, 16-byte `SAMPLER`, 64-byte `RTV`/`DSV` (`RtvDsvRecord`); `GPU VA == CPU VA`.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use crate::d3d12x::backend::UnifiedArena;
use crate::d3d12x::descriptors::slot;
use crate::object::{
    self, DESCRIPTOR_HEAP, E_INVALIDARG, E_OUTOFMEMORY, HRESULT, Iid, Object, Table, This, guid,
};
use crate::resource::PAGEABLE_IIDS;

pub(crate) use crate::d3d12x::descriptors::{RTV_INCREMENT, increment};

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x8efb471d,
        0x616c,
        0x4f49,
        [0x90, 0xf7, 0x12, 0x7b, 0xb7, 0x63, 0xfa, 0x51],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

static HEAP_ARENA: UnifiedArena = UnifiedArena::new(false, 64 << 20);

#[repr(C)]
struct DescriptorHeap {
    object: Object,
    desc: [u32; 4],
    start: u64,
}

impl Drop for DescriptorHeap {
    fn drop(&mut self) {
        slot::heap_destroyed(self.desc, self.start);
        if self.desc[0] == 0 {
            views(|held| held.retain(|heap| heap.start != self.start));
            let_go(self.start);
        }
    }
}

fn heap<'a>(this: This) -> &'a DescriptorHeap {
    unsafe { &*this.cast::<DescriptorHeap>() }
}

fn views<T>(with: impl FnOnce(&mut Vec<std::ops::Range<u64>>) -> T) -> T {
    static HELD: pengvin_probe::Mutex<Vec<std::ops::Range<u64>>> = pengvin_probe::Mutex::new(Vec::new());
    with(&mut HELD.lock().unwrap_or_else(|e| e.into_inner()))
}

pub(crate) fn view_heap_at(at: u64) -> Option<std::ops::Range<u64>> {
    views(|held| held.iter().find(|heap| heap.contains(&at)).cloned())
}

static UNKEPT: AtomicBool = AtomicBool::new(false);

struct Kept(u64, u64);

static KEPT: pengvin_probe::Mutex<Vec<Kept>> = pengvin_probe::Mutex::new(Vec::new());

#[inline]
pub(crate) fn keep_tables_in_ram() {
    if UNKEPT.load(Relaxed) && UNKEPT.swap(false, Relaxed) {
        let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
        for heap in views(|held| held.clone()) {
            if !kept.iter().any(|kept| kept.0 == heap.start) {
                let bytes = (heap.end - heap.start) as usize;
                kept.push(Kept(heap.start, crate::um::keep(heap.start as usize, bytes, crate::um::Keep::Tables)));
                tracing::info!(start = format_args!("{:#x}", heap.start), mib = bytes >> 20, "the title's descriptor tables stay in RAM, where they are read as lists are planned");
            }
        }
    }
}

fn let_go(start: u64) {
    KEPT.lock().unwrap_or_else(|e| e.into_inner()).retain(|kept| {
        let stays = kept.0 != start;
        if !stays {
            crate::um::unkeep(kept.1);
        }
        stays
    });
}

pub(crate) fn heap_kind_and_start(this: This) -> Option<(u32, u64)> {
    if this.is_null() {
        return None;
    }
    let h = heap(this);
    Some((h.desc[0], h.start))
}

extern "win64" fn heap_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        DESCRIPTOR_HEAP,
        iid,
        object::is(iid, &HEAP_IIDS).then_some(this),
        out,
    )
}

extern "win64" fn heap_release(this: This) -> u32 {
    object::release_boxed::<DescriptorHeap>(this)
}

extern "win64" fn heap_desc(this: This, out: *mut [u32; 4]) {
    if !out.is_null() {
        unsafe { out.write(heap(this).desc) };
    }
}

extern "win64" fn heap_start(this: This) -> u64 {
    heap(this).start
}

pub(crate) static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<DESCRIPTOR_HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = crate::device::parent_device as *const ();
    f[8] = heap_desc as *const ();
    f[9] = heap_start as *const ();
    f[10] = heap_start as *const ();
    Table(f)
};

pub(crate) extern "win64" fn create_heap(
    _: This,
    desc_ptr: *const [u32; 4],
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let Some(&desc) = (unsafe { desc_ptr.as_ref() }) else {
        return E_INVALIDARG;
    };
    let Some(step) = increment(desc[0]) else {
        return E_INVALIDARG;
    };
    let size = u64::from(step) * u64::from(desc[1].max(1));
    // Xbox placed-heap extension: two u64s (va, size) follow the 16-byte `D3D12_DESCRIPTOR_HEAP_DESC` when non-zero.
    let placement = unsafe { desc_ptr.add(1).cast::<[u64; 2]>().read_unaligned() };
    let placed = placement[0] >= 0x1_0000 && placement[1] == size;
    let start = if placed {
        if desc[0] <= 1 && placement[0] >= 1 << 32 {
            static ABOVE: [std::sync::Once; 2] = [const { std::sync::Once::new() }; 2];
            ABOVE[desc[0] as usize].call_once(|| {
                tracing::warn!(
                    kind = desc[0],
                    va = format_args!("{:#x}", placement[0]),
                    size,
                    "a shader-visible descriptor heap is placed above 4 GiB: shaders receive only its low 32 bits"
                );
            });
        }
        placement[0]
    } else {
        match HEAP_ARENA.alloc(size as usize, 256) {
            Some(at) => {
                unsafe { std::ptr::write_bytes(at as *mut u8, 0, size as usize) };
                at as u64
            }
            None => return E_OUTOFMEMORY,
        }
    };
    slot::heap_created(desc, start, size, placed);
    if desc[0] == 0 {
        views(|held| held.push(start..start + size));
        UNKEPT.store(true, Relaxed);
    }
    let h = Box::new(DescriptorHeap {
        object: Object::new(&HEAP_FUNCTIONS),
        desc,
        start,
    });
    object::hand_out(DESCRIPTOR_HEAP, h, iid, &HEAP_IIDS, out)
}

pub(crate) extern "win64" fn increment_size(_: This, kind: u32) -> u32 {
    increment(kind).unwrap_or(0)
}

pub(crate) extern "win64" fn copy_simple(
    _: This,
    count: u32,
    dst: u64,
    src: u64,
    kind: u32,
) {
    slot::copy_slots_simple(count, dst, src, kind);
}

#[allow(clippy::too_many_arguments)]
pub(crate) extern "win64" fn copy(
    _: This,
    dst_ranges: u32,
    dst_starts: *const u64,
    dst_sizes: *const u32,
    src_ranges: u32,
    src_starts: *const u64,
    src_sizes: *const u32,
    kind: u32,
) {
    if increment(kind).is_none()
        || dst_starts.is_null()
        || src_starts.is_null()
        || dst_ranges == 0
        || src_ranges == 0
    {
        return;
    }
    let (dst_starts, src_starts) = unsafe {
        (
            std::slice::from_raw_parts(dst_starts, dst_ranges as usize),
            std::slice::from_raw_parts(src_starts, src_ranges as usize),
        )
    };
    let sizes = |ptr: *const u32, n: usize| {
        (!ptr.is_null()).then(|| unsafe { std::slice::from_raw_parts(ptr, n) })
    };
    slot::copy_slot_ranges(
        dst_starts,
        sizes(dst_sizes, dst_starts.len()),
        src_starts,
        sizes(src_sizes, src_starts.len()),
        kind,
    );
}
