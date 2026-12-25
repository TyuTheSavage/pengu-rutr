//! ABI v1.8 `files`: a mod's files shown in the title's folder.

use crate::Utf8;

/// Raw C-ABI v1.8 table; laid out as `pengvin_files_api_t`. Any thread.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FilesApi {
    pub ctx: usize,
    /// Shows a file or folder of the mod's at `path` in the title's folder. A nonzero handle, or 0
    /// if refused. See the C header.
    pub overlay: unsafe extern "C" fn(ctx: usize, path: Utf8, source: Utf8) -> u64,
    /// Takes one of this mod's overlays away.
    pub remove: unsafe extern "C" fn(ctx: usize, handle: u64) -> bool,
}

impl FilesApi {
    /// A table whose calls all refuse; hosts fill the real one.
    pub fn unsupported(ctx: usize) -> Self {
        unsafe extern "C" fn overlay(_: usize, _: Utf8, _: Utf8) -> u64 {
            0
        }
        unsafe extern "C" fn remove(_: usize, _: u64) -> bool {
            false
        }
        Self { ctx, overlay, remove }
    }
}

/// Safe wrapper around [`FilesApi`].
#[derive(Clone, Copy)]
pub struct Files<'a> {
    pub(crate) api: &'a FilesApi,
}

impl Files<'_> {
    /// Shows `source`, a file or a folder with all that is in it now, at `path` in the title's
    /// folder: `overlay("common.rpf", "common.rpf")`, or `overlay("pack", "pack")`. An empty `path`
    /// is the title's folder itself. The title finds the mod's files in place of its own and beside
    /// them, and cannot change them. `source` is inside the mod's folder or its data folder:
    /// absolute, or relative to the mod's folder. It is listed once, by this call: a file added to
    /// it later is not shown, and one deleted later is not found, nor is the title's own file it
    /// stands for. The handle for [`Self::remove`], or `None` if refused; the log says why.
    pub fn overlay(&self, path: &str, source: &str) -> Option<u64> {
        // SAFETY: the texts are lent for the call.
        let handle = unsafe { (self.api.overlay)(self.api.ctx, path.into(), source.into()) };
        (handle != 0).then_some(handle)
    }

    /// See [`FilesApi::remove`].
    pub fn remove(&self, handle: u64) -> bool {
        // SAFETY: plain values.
        unsafe { (self.api.remove)(self.api.ctx, handle) }
    }
}
