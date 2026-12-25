use std::ops::Range;

const LARGE: usize = 2 << 20;

#[derive(Clone, Copy, Default, Debug)]
pub struct Large {
    pub made: usize,
    pub refused: usize,
}

pub fn make_large(range: Range<usize>) -> Large {
    let mut large = Large::default();
    for at in (range.start.next_multiple_of(LARGE)..range.end / LARGE * LARGE).step_by(LARGE) {
        if unsafe { libc::madvise(at as *mut libc::c_void, LARGE, libc::MADV_COLLAPSE) } == 0 {
            large.made += 1;
        } else {
            large.refused += 1;
        }
    }
    large
}
