//! The files table (ABI v1.8): mods' files shown in the title's folder by
//! [`pengvin_win32::file_overlay`].

use std::path::{Path, PathBuf};

use pengvin_mod::files::FilesApi;
use pengvin_win32::file_overlay::{self, Layer};

use super::callbacks::{Callbacks, HookKind};
use super::{ModContext, Utf8, mod_ctx, own_path};

/// The longest path the title can name.
const MAX_PATH_BYTES: usize = 32_767;

pub(super) fn api(ctx: usize) -> FilesApi {
    FilesApi { ctx, overlay, remove }
}

unsafe extern "C" fn overlay(ctx: usize, path: Utf8, source: Utf8) -> u64 {
    // SAFETY: `ctx` is the pinned `ModContext` this table was built for.
    let Some(c) = (unsafe { mod_ctx(ctx) }) else {
        return 0;
    };
    // SAFETY: the mod lends both texts for the call.
    let texts = unsafe { (path.text(MAX_PATH_BYTES), source.text(MAX_PATH_BYTES)) };
    let (Some(path), Some(source)) = texts else {
        let mod_id = &c.identity.id;
        tracing::warn!(%mod_id, "mods: a mod's files are not shown in the title's folder: invalid or overlong UTF-8 path/source");
        return 0;
    };
    let mod_id = &c.identity.id;
    match show(c, path, source) {
        Ok((handle, files)) => {
            tracing::info!(%mod_id, path, source, files, "mods: a mod shows its files in the title's folder");
            handle
        }
        Err(why) => {
            tracing::warn!(%mod_id, path, source, %why, "mods: a mod's files are not shown in the title's folder");
            0
        }
    }
}

/// `raw` as [`own_path`] finds it, refused if it is a link or is reached through one inside the
/// mod's folders. The folders themselves may be links.
fn own_source(mod_dir: &Path, data_dir: &Path, raw: &str) -> Result<PathBuf, String> {
    let source = own_path(mod_dir, data_dir, raw)
        .ok_or("the source is not in the mod's folder or its data folder")?;
    let roots = [mod_dir, data_dir];
    // Rebuilt from its names: a trailing `/` would have a link followed.
    let named: PathBuf = mod_dir.join(raw.replace('\\', "/")).components().collect();
    for path in named.ancestors() {
        if roots.contains(&path) {
            break;
        }
        if path.symlink_metadata().is_ok_and(|meta| meta.is_symlink()) {
            return Err(format!("{} is a link", path.display()));
        }
        // The folder by another name, as a mod that follows links itself would give it.
        if path.canonicalize().is_ok_and(|path| roots.iter().any(|root| root.canonicalize().is_ok_and(|root| root == path))) {
            break;
        }
    }
    Ok(source)
}

fn show(c: &ModContext, path: &str, source: &str) -> Result<(u64, usize), String> {
    if c.title_dir.is_empty() {
        return Err("the title's folder is not known".into());
    }
    let source = own_source(Path::new(&c.mod_dir), Path::new(&c.data_dir), source)?;
    let layer = Layer::read(Path::new(&c.title_dir), path, &source)?;
    let files = layer.files();
    if layer.archives() {
        pengvin_linux::crash::external::mod_archive();
    }
    let mut shown = Err("the mod has ended".into());
    c.calls.register(HookKind::Overlay, || {
        shown = file_overlay::add(layer, &c.identity.id);
        *shown.as_ref().unwrap_or(&0)
    });
    shown.map(|handle| (handle, files))
}

unsafe extern "C" fn remove(ctx: usize, handle: u64) -> bool {
    // SAFETY: as in `overlay`.
    unsafe { mod_ctx(ctx) }
        .is_some_and(|c| c.calls.remove(HookKind::Overlay, handle) && file_overlay::remove(handle))
}

/// Takes away all that one mod shows, for good.
pub(super) fn close_owner(calls: &Callbacks) {
    for handle in calls.close(HookKind::Overlay) {
        file_overlay::remove(handle);
    }
}
