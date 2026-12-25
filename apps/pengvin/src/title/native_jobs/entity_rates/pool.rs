#[repr(C)]
pub(super) struct Pool {
    items: *mut u8,
    stride: u32,
    capacity: u32,
    _used: [u8; 0x18],
    states: *const u32,
    live: u32,
}

const _: () = {
    assert!(std::mem::offset_of!(Pool, capacity) == 0xc);
    assert!(std::mem::offset_of!(Pool, states) == 0x28);
    assert!(std::mem::offset_of!(Pool, live) == 0x30);
};

pub(super) unsafe fn each(at: usize, mut visit: impl FnMut(u32, *mut u8)) {
    unsafe {
        let pool = (at as *const *const Pool).read();
        if pool.is_null() || (*pool).items.is_null() || (*pool).states.is_null() {
            return;
        }
        let pool = &*pool;
        for slot in 0..pool.capacity.min(0x1_ffff) {
            if !pool.states.add(slot as usize).read() & pool.live == 0 {
                visit(slot, pool.items.add(slot as usize * pool.stride as usize));
            }
        }
    }
}
