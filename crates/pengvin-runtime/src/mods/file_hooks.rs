//! Native ABI v1 file watcher bridge between [`pengvin_mod::events::FileWatcher`] and
//! `pengvin_win32::file_hooks`.

use super::callbacks::{Callbacks, HookKind};
use std::sync::Arc;

use pengvin_mod::events::{
    FileWatcher, PATH_DSTORAGE, PATH_READFILE, PLAN_PREFIX, PLAN_SKIP, ReadInfo,
};
use pengvin_win32::file_hooks::{self, FileWatch, Plan, Read, ReadKind};

/// A mod's watcher, copied out of the mod's table at `watch`. The registry and every claim hold
/// it; nothing beyond the `Arc` is freed when it is unwatched.
struct Ffi {
    calls: Arc<Callbacks>,
    w: FileWatcher,
    user: usize,
}

/// The read as the mod sees it; `name` points into `read` and is valid only while it lives.
fn info(read: &Read<'_>) -> ReadInfo {
    ReadInfo {
        size: size_of::<ReadInfo>() as u32,
        path_kind: match read.kind {
            ReadKind::DirectStorage => PATH_DSTORAGE,
            ReadKind::ReadFile => PATH_READFILE,
        },
        compression: read.compression,
        offset: read.offset,
        source_size: read.source_size,
        destination_size: read.destination_size,
        destination: read.destination,
        name: read.name.as_ptr(),
        name_len: read.name.len(),
    }
}

// The callbacks' thread safety and their not unwinding are the mod's side of the table's contract.
impl FileWatch for Ffi {
    fn open(&self, path: &str, len: u64) -> u64 {
        let Some(on_open) = self.w.on_open else {
            return 0;
        };
        let Some(_call) = self.calls.enter() else { return 0 };
        // SAFETY: the path is lent for this call only.
        unsafe { on_open(self.user, path.as_ptr(), path.len(), len) }
    }

    fn close(&self, token: u64) {
        if let (Some(on_close), Some(_call)) = (self.w.on_close, self.calls.enter()) {
            // SAFETY: `user` is mod-owned and valid for the watcher's lifetime.
            unsafe { on_close(self.user, token) };
        }
    }

    fn before(&self, token: u64, read: &Read<'_>) -> (Plan, u64) {
        let (Some(before_read), Some(_call)) = (self.w.before_read, self.calls.enter()) else {
            return (Plan::AsUsual, 0);
        };
        let info = info(read);
        // SAFETY: `info` and the name it points at are lent for this call only.
        let plan = unsafe { before_read(self.user, token, &info) };
        let kind = match plan.kind {
            PLAN_PREFIX => Plan::Prefix(plan.len as usize),
            PLAN_SKIP => Plan::Skip,
            // PLAN_AS_USUAL, and kinds this host does not know.
            _ => Plan::AsUsual,
        };
        (kind, plan.cookie)
    }

    fn after(
        &self,
        token: u64,
        read: &Read<'_>,
        out: &mut [u8],
        filled: usize,
        cookie: u64,
    ) -> Option<usize> {
        let (Some(after_read), Some(_call)) = (self.w.after_read, self.calls.enter()) else {
            return Some(filled);
        };
        let info = info(read);
        // SAFETY: `info`, its name and `out` are lent for this call only; `out` is writable for
        // its length.
        let served = unsafe {
            after_read(
                self.user,
                token,
                &info,
                out.as_mut_ptr(),
                out.len(),
                filled,
                cookie,
            )
        };
        // A negative count fails the read; the registry refuses one past `out`.
        usize::try_from(served).ok()
    }

    fn object(&self, token: u64, object: usize) {
        // `on_object` stays `None` for a mod whose `size` does not cover it.
        if let (Some(on_object), Some(_call)) = (self.w.on_object, self.calls.enter()) {
            // SAFETY: `user` is mod-owned and valid for the watcher's lifetime.
            unsafe { on_object(self.user, token, object) };
        }
    }
}

const _: () = assert!(size_of::<FileWatcher>() == FileWatcher::SIZE_V1_6 as usize);

/// Copies only the fields a mod's `size` covers; the rest stay `None`.
unsafe fn copy_watcher(watcher: *const FileWatcher) -> Option<FileWatcher> {
    if watcher.is_null() {
        return None;
    }
    // SAFETY: the mod lends a table that starts with its `size`, for this call only.
    let size = unsafe { watcher.cast::<u32>().read_unaligned() };
    if size < FileWatcher::SIZE_V1 {
        return None;
    }
    let mut copy = FileWatcher { size, ..FileWatcher::default() };
    let len = (size as usize).min(size_of::<FileWatcher>());
    // SAFETY: `size` says the mod lent at least `len` bytes; every bit pattern the ABI allows in
    // them is a valid `Option` of a function pointer.
    unsafe {
        std::ptr::copy_nonoverlapping(watcher.cast::<u8>(), (&raw mut copy).cast::<u8>(), len);
    }
    Some(copy)
}

/// Per-mod tracker for active file watcher handles, enforcing ownership on `unwatch` and
/// cleaning up all handles on shutdown via [`Self::unwatch_all`].
#[derive(Default)]
pub(crate) struct Watchers(pub(super) Arc<Callbacks>);

impl Watchers {
    /// Registers a watcher owned by this tracker. Returns `0` if closed, null, or undersized.
    ///
    /// # Safety
    /// If non-null, `watcher` must be readable for at least its leading `size` field, and when
    /// `size >= FileWatcher::SIZE_V1`, for all ABI v1 fields.
    pub(crate) unsafe fn watch(&self, watcher: *const FileWatcher, user: usize) -> u64 {
        let Some(w) = (unsafe { copy_watcher(watcher) }) else {
            return 0;
        };
        self.0.register(HookKind::File, || file_hooks::watch(Arc::new(Ffi { calls: self.0.clone(), w, user })))
    }

    pub(crate) fn unwatch(&self, handle: u64) -> bool {
        self.0.remove(HookKind::File, handle) && file_hooks::unwatch(handle)
    }

    pub(crate) fn unwatch_all(&self) {
        for handle in self.0.close(HookKind::File) {
            file_hooks::unwatch(handle);
        }
    }
}

impl Drop for Watchers {
    fn drop(&mut self) {
        self.unwatch_all();
    }
}
