use super::{FIRST_COMPLEX, SECOND_COMPLEX, Side};
use pengvin_gpu::topology;
use std::ffi::c_void;
use std::sync::OnceLock;

pub struct Awaited {
    pub start: usize,
    pub entries: Vec<usize>,
}

static AWAITED: OnceLock<Awaited> = OnceLock::new();

pub(super) fn asked(mask: usize) -> bool {
    (mask & FIRST_COMPLEX == 0) == (mask & SECOND_COMPLEX == 0)
}

pub(super) fn side() -> Side {
    if topology::plan().render_workers.is_some() {
        Side::Render
    } else {
        Side::Sim
    }
}

pub fn set_awaited(awaited: Awaited) {
    let _ = AWAITED.set(awaited);
}

pub(super) fn awaited(thread: *mut c_void) -> bool {
    AWAITED.get().is_some_and(|awaited| {
        pengvin_win32::thread::start_of(thread).is_some_and(|(start, param)| {
            start == awaited.start
                && param != 0
                && awaited
                    .entries
                    .contains(&unsafe { (param as *const usize).read() })
        })
    })
}
