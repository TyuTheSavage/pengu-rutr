//! ABI v1.6 session calls: ending the title, freeing a canvas outside a pass, and the title's paths.

use std::path::Path;
use std::sync::atomic::Ordering;

use pengvin_mod::session::SessionApi;
use pengvin_win32::fs::{ResolveMode, host_to_win_path, resolve_path};

use super::{Utf8, caller, mod_ctx};

/// The longest path the title can name.
const MAX_PATH_BYTES: usize = 32_767;

pub(super) fn api(ctx: usize) -> SessionApi {
    SessionApi { ctx, request_exit, canvas_release, to_title_path, to_host_path }
}

unsafe extern "C" fn request_exit(ctx: usize) -> bool {
    let Some(c) = (unsafe { caller(ctx) }) else {
        return false;
    };
    let Some(exit_game) = c.session.services.exit_game else {
        return false;
    };
    // Not from `pengvin_mod_entry`: the title has not started.
    if !c.calls.active() {
        return false;
    }
    if pengvin_win32::psm::ending() || c.session.exit_requested.swap(true, Ordering::AcqRel) {
        return true;
    }
    tracing::info!(mod_id = %c.identity.id, "mods: a mod asked to exit the title");
    // The caller may hold its own locks, and the exit saves settings first.
    let started = std::thread::Builder::new()
        .name("mod-exit".into())
        .spawn(move || exit_game("Exit Game asked by a mod"))
        .is_ok();
    if !started {
        c.session.exit_requested.store(false, Ordering::Release);
    }
    started
}

unsafe extern "C" fn canvas_release(ctx: usize, id: u32) -> bool {
    let Some(c) = (unsafe { caller(ctx) }) else {
        return false;
    };
    c.session.canvases.release(c.owner(), id)
}

unsafe extern "C" fn to_title_path(ctx: usize, host_path: Utf8, out: *mut u8, cap: usize) -> usize {
    if unsafe { mod_ctx(ctx) }.is_none() {
        return 0;
    }
    let Some(path) = (unsafe { host_path.text(MAX_PATH_BYTES) }).filter(|p| p.starts_with('/')) else {
        return 0;
    };
    unsafe { put_path(&host_to_win_path(Path::new(path)), out, cap) }
}

unsafe extern "C" fn to_host_path(ctx: usize, title_path: Utf8, out: *mut u8, cap: usize) -> usize {
    if unsafe { mod_ctx(ctx) }.is_none() {
        return 0;
    }
    let Some(path) = (unsafe { title_path.text(MAX_PATH_BYTES) }).filter(|p| names_a_drive(p)) else {
        return 0;
    };
    let Ok(host) = resolve_path(path, ResolveMode::Existing) else {
        return 0;
    };
    host.to_str().map_or(0, |host| unsafe { put_path(host, out, cap) })
}

/// `X:\...` or `X:/...`, after any `\\?\`, `\??\` or `\\.\` prefix.
fn names_a_drive(path: &str) -> bool {
    let path = [r"\\?\", r"\??\", r"\\.\"].iter().find_map(|p| path.strip_prefix(p)).unwrap_or(path);
    matches!(path.as_bytes(), [letter, b':', b'\\' | b'/', ..] if letter.is_ascii_alphabetic())
}

/// Writes as much of `text` as fits with a NUL; the full length either way.
unsafe fn put_path(text: &str, out: *mut u8, cap: usize) -> usize {
    if !out.is_null() && cap > 0 {
        let n = text.len().min(cap - 1);
        // SAFETY: the caller lends `cap` writable bytes at `out`.
        unsafe {
            std::ptr::copy_nonoverlapping(text.as_ptr(), out, n);
            out.add(n).write(0);
        }
    }
    text.len()
}
