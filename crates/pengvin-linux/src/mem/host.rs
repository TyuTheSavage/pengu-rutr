//! The host's own images: this executable and its shared objects. The table does not hold them,
//! as the dynamic loader mapped them.

use std::ffi::{c_int, c_void};
use std::ops::Range;

use super::{Access, PAGE, Refused};

/// Pages of one image with one access.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostRun {
    pub image: Range<usize>,
    /// From the page asked about to the end of the run.
    pub run: Range<usize>,
    pub access: Access,
}

/// The page-aligned segments of one image, in address order.
type Segments = Vec<Range<usize>>;

unsafe extern "C" fn each_image(
    info: *mut libc::dl_phdr_info,
    _: usize,
    visit: *mut c_void,
) -> c_int {
    // SAFETY: `dl_iterate_phdr`'s arguments; `visit` is what `images` passed.
    let (info, visit) = unsafe { (&*info, &mut *visit.cast::<&mut dyn FnMut(Segments)>()) };
    if info.dlpi_phdr.is_null() {
        return 0;
    }
    // SAFETY: the object's program headers.
    let headers = unsafe { std::slice::from_raw_parts(info.dlpi_phdr, info.dlpi_phnum.into()) };
    let segments: Segments = headers
        .iter()
        .filter(|h| h.p_type == libc::PT_LOAD && h.p_memsz > 0)
        .map(|h| {
            let start = (info.dlpi_addr + h.p_vaddr) as usize;
            start - start % PAGE..(start + h.p_memsz as usize).next_multiple_of(PAGE)
        })
        .collect();
    if !segments.is_empty() {
        visit(segments);
    }
    0
}

fn images(mut visit: impl FnMut(Segments)) {
    let mut visit: &mut dyn FnMut(Segments) = &mut visit;
    // SAFETY: `each_image` gets back the pointer to `visit`, which outlives the call.
    unsafe { libc::dl_iterate_phdr(Some(each_image), (&raw mut visit).cast()) };
}

#[expect(clippy::undocumented_unsafe_blocks)]
pub fn touch_own_code() -> std::io::Result<()> {
    let (_, code) = image_at(touch_own_code as *const () as usize).ok_or(std::io::ErrorKind::NotFound)?;
    if unsafe { libc::madvise(code.start as *mut c_void, code.len(), libc::MADV_POPULATE_READ) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// The image with a segment at `at`, and that segment.
fn image_at(at: usize) -> Option<(Range<usize>, Range<usize>)> {
    let mut found = None;
    images(|segments| {
        if let Some(segment) = segments.iter().find(|s| s.contains(&at)) {
            let image = segments[0].start..segments[segments.len() - 1].end;
            found = Some((image, segment.clone()));
        }
    });
    found
}

/// The end and access of the run of pages at `page`, up to `end`.
fn run_at(page: usize, end: usize) -> Option<(usize, Access)> {
    let mapping = super::mapping_at(page)?;
    Some((mapping.range.end.min(end), access_of(mapping.prot)))
}

pub(super) fn access_of(prot: c_int) -> Access {
    let has = |bit| prot & bit != 0;
    match (
        has(libc::PROT_READ),
        has(libc::PROT_WRITE),
        has(libc::PROT_EXEC),
    ) {
        (false, false, false) => Access::None,
        (_, false, false) => Access::Read,
        (_, true, false) => Access::ReadWrite,
        (_, false, true) => Access::ReadExecute,
        (_, true, true) => Access::ReadWriteExecute,
    }
}

/// The page-aligned `PT_LOAD` segment of the host image that holds `at`.
pub fn host_segment(at: usize) -> Option<Range<usize>> {
    image_at(at).map(|(_, segment)| segment)
}

/// The run of a host image's pages that `at` is in. It asks the kernel, as a segment's access is
/// not what its header says once it is relocated.
pub fn host_run(at: usize) -> Option<HostRun> {
    let (image, segment) = image_at(at)?;
    let page = at - at % PAGE;
    let (end, access) = run_at(page, segment.end)?;
    Some(HostRun {
        image,
        run: page..end,
        access,
    })
}

/// The access the kernel gives the page at `at`, for memory the table does not hold: the host's
/// images and what the host or a mod mapped itself. `None` where nothing is mapped.
pub fn kernel_access(at: usize) -> Option<Access> {
    super::mapping_at(at - at % PAGE).map(|mapping| access_of(mapping.prot))
}

/// The start of the first segment of a host image after `at`. Some images have holes between
/// theirs.
pub fn next_host_segment(at: usize) -> Option<usize> {
    let mut next = None;
    images(|segments| {
        let starts = segments.iter().map(|segment| segment.start);
        next = starts.filter(|&start| start > at).chain(next).min();
    });
    next
}

/// From the end of the last host image segment at or before `at` to the start of the first one
/// after it: the span around `at` no segment is in, when none holds `at`.
pub fn host_gap(at: usize) -> Range<usize> {
    let (mut start, mut end) = (0, usize::MAX);
    images(|segments| {
        for segment in segments {
            if segment.end <= at {
                start = start.max(segment.end);
            } else if segment.start > at {
                end = end.min(segment.start);
            }
        }
    });
    start..end
}

/// Changes the access of pages of one segment of a host image, and answers the first page's
/// before.
pub fn protect_host(at: usize, len: usize, access: Access) -> Result<Access, Refused> {
    let end = at
        .checked_add(len)
        .and_then(|end| end.checked_next_multiple_of(PAGE))
        .filter(|_| len > 0)
        .ok_or(Refused::Asked)?;
    let range = at - at % PAGE..end;
    let (_, segment) = image_at(at).ok_or(Refused::NotReserved)?;
    if range.end > segment.end {
        return Err(Refused::NotReserved);
    }
    let (_, before) = run_at(range.start, range.end).ok_or(Refused::NotCommitted)?;
    super::set_protection(&range, access.bits())
        .map_err(|e| Refused::Kernel(e.raw_os_error().unwrap_or(libc::EINVAL)))?;
    Ok(before)
}
