
use std::ffi::{c_char, c_void};
use std::path::{Path, PathBuf};
use std::time::Duration;

use pengvin_runtime::route::scene::PHOTOS;

use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, NOT_SUPPORTED, Object, S_OK, add_ref, missing, put, text,
};
use super::xasync::E_INVALIDARG;

const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;

pub(crate) const HDR_PROVIDER: Guid = Guid::new(
    0x03f0_fe74,
    0xfdd9,
    0x4e5c,
    [0xb6, 0x30, 0xf9, 0x33, 0x9c, 0x47, 0xac, 0xc5],
);
pub(crate) const HDR_IID: Guid = Guid::new(
    0x35f0_7670,
    0x706e,
    0x4bfb,
    [0x94, 0x76, 0x09, 0x07, 0x98, 0xc5, 0xeb, 0xf3],
);
pub(crate) const SHELL: Guid = Guid::new(
    0x1b33_9674,
    0x328d,
    0x4283,
    [0xa2, 0x00, 0x31, 0x71, 0xf1, 0x8d, 0x36, 0x39],
);
pub(crate) const CAPTURE_PROVIDER: Guid = Guid::new(
    0xa4f1_aee2,
    0x4bf1,
    0x4485,
    [0xb0, 0x08, 0xa7, 0xc2, 0x6d, 0x52, 0xac, 0x27],
);
pub(crate) const CAPTURE_IID_2026: Guid = Guid::new(
    0x22e6_72d7,
    0xb4e3,
    0x406c,
    [0xbd, 0x50, 0x8f, 0x0d, 0x25, 0x23, 0x6f, 0x9e],
);

pub(crate) static HDR_OBJECT: Object = Object::new("hdr", &HDR_VTABLE);
pub(crate) static SHELL_OBJECT: Object = Object::new("shell", &SHELL_VTABLE);
pub(crate) static CAPTURE_OBJECT: Object = Object::new("capture", &CAPTURE_VTABLE);

pub(crate) const INTERFACES: &[Interface] = &[
    (HDR_PROVIDER, HDR_IID, &HDR_OBJECT),
    (SHELL, SHELL, &SHELL_OBJECT),
    (CAPTURE_PROVIDER, CAPTURE_IID_2026, &CAPTURE_OBJECT),
];

type This = *const Object;

extern "win64" fn try_enable_hdr(_: This, preference: u32, info: *mut c_void) -> u32 {
    if !pengvin_gpu::settings::settings().hdr.on {
        tracing::info!(preference, "HDR mode: disabled (SDR presentation)");
        return 2;
    }
    let window = pengvin_win32::window::title_window().is_some();
    let offered = pengvin_gpu::vk::probe_hdr10_surface();
    let display = offered.then(|| *pengvin_gpu::vk::hdr_settings());
    let Some(nits) = hdr_mode(info, display) else {
        tracing::info!(preference, window, "HDR mode: disabled (SDR presentation)");
        return 2;
    };
    if let Some(display) = display
        && display.peak_from != pengvin_gpu::vk::hdr_settings::Source::Default
    {
        pengvin_game::hdr_calibration::set_peak(display.peak as u32);
    }
    tracing::info!(
        preference,
        window,
        reports_luminance = !info.is_null(),
        minimum_nits = nits[0],
        peak_nits = nits[1],
        full_frame_nits = nits[2],
        "HDR mode: enabled (the display offers HDR10)"
    );
    1
}

/// Writes `XDisplayHdrModeInfo` min, peak and full-frame nits to `info`: the display's own, so the title grades for
/// it. Its PQ picture then reaches the compositor as it encoded it.
fn hdr_mode(info: *mut c_void, settings: Option<pengvin_gpu::vk::HdrSettings>) -> Option<[f32; 3]> {
    let settings = settings?;
    let nits = [
        settings.min,
        settings.peak,
        settings.full_frame,
    ];
    if !info.is_null() {
        // SAFETY: the title supplies the output buffer for XDisplayHdrModeInfo.
        unsafe { info.cast::<[f32; 3]>().write_unaligned(nits) };
    }
    Some(nits)
}

extern "win64" fn launch_uri(_: This, _user: *const c_void, uri: *const c_char) -> HRESULT {
    tracing::info!(uri = text(uri).unwrap_or_default(), "URI not launched");
    NOT_SUPPORTED
}

static DEFERRAL: u8 = 0;

extern "win64" fn acquire_deferral(_: This, out: *mut *mut c_void) -> HRESULT {
    tracing::debug!("display deferral acquired");
    put(out, (&raw const DEFERRAL).cast_mut().cast())
}

extern "win64" fn close_deferral(_: This, _handle: *mut c_void) {
    tracing::debug!("display deferral closed");
}

/// `XAppCaptureTakeScreenshotResult`: the picture's id, and the formats it was kept in.
#[repr(C)]
struct ScreenshotResult {
    local_id: [u8; 250],
    formats: u16,
}

/// `XAppCaptureScreenshotFormatFlag::SDR`.
const FORMAT_SDR: u16 = 1;

/// How long the title's call waits for its picture. A frame read back and written took 120 ms at 1920x1080.
const PHOTO_MOST: Duration = Duration::from_secs(5);

/// The local time as `20261212-163811`.
fn stamp() -> String {
    // SAFETY: `time` takes a null pointer, and `localtime_r` fills the zeroed `tm` it is given.
    let tm = unsafe {
        let secs = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        libc::localtime_r(&secs, &mut tm);
        tm
    };
    format!(
        "{:04}{:02}{:02}-{:02}{:02}{:02}",
        tm.tm_year + 1900,
        tm.tm_mon + 1,
        tm.tm_mday,
        tm.tm_hour,
        tm.tm_min,
        tm.tm_sec
    )
}

/// A file for a photo taken at `stamp` that `folder` does not hold yet: a second one in the same second is `-2`.
fn free_photo(folder: &Path, stamp: &str) -> PathBuf {
    let mut path = folder.join(format!("photo-{stamp}.png"));
    let mut n = 1;
    while path.exists() {
        n += 1;
        path = folder.join(format!("photo-{stamp}-{n}.png"));
    }
    path
}

/// The answer for the picture written to `path`: its file name without the ending as the id, kept as SDR.
fn screenshot_result(path: &Path) -> ScreenshotResult {
    let mut result = ScreenshotResult { local_id: [0; 250], formats: FORMAT_SDR };
    let id = path.file_stem().map(|stem| stem.as_encoded_bytes()).unwrap_or_default();
    // The id is a C string: its last byte stays zero.
    let length = id.len().min(result.local_id.len() - 1);
    result.local_id[..length].copy_from_slice(&id[..length]);
    result
}

/// `XAppCaptureTakeScreenshot`, which the title's photo mode calls from a task-queue thread: the frame shown
/// next is written as a PNG under `photos`, and the title is answered once the file exists, so its "saved"
/// is true. The title asks nothing more of the picture.
extern "win64" fn take_screenshot(_: This, _user: *const c_void, result: *mut ScreenshotResult) -> HRESULT {
    if result.is_null() {
        return E_INVALIDARG;
    }
    match PHOTOS.ask_and_wait(free_photo(&pengvin_core::paths::photos(), &stamp()), PHOTO_MOST) {
        Ok(path) => {
            tracing::info!(path = %path.display(), "screenshot taken");
            // SAFETY: the title supplies the result to fill.
            unsafe { result.write_unaligned(screenshot_result(&path)) };
            S_OK
        }
        Err(why) => {
            tracing::warn!(%why, "screenshot not taken");
            E_FAIL
        }
    }
}

static HDR_VTABLE: Methods<5> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),
    try_enable_hdr as *const (), // 0x20
]);

static SHELL_VTABLE: Methods<6> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    launch_uri as *const (),       // 0x18
    acquire_deferral as *const (), // 0x20
    close_deferral as *const (),   // 0x28
]);

static CAPTURE_VTABLE: Methods<6> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),    // 0x18 diagnostic screenshot
    missing::<4> as *const (),    // 0x20 diagnostic clip
    take_screenshot as *const (), // 0x28
]);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn photos_of_one_second_do_not_overwrite_each_other() {
        let folder = tempfile::tempdir().unwrap();
        let first = free_photo(folder.path(), "20261212-163811");
        std::fs::write(&first, b"").unwrap();
        let second = free_photo(folder.path(), "20261212-163811");
        std::fs::write(&second, b"").unwrap();
        let third = free_photo(folder.path(), "20261212-163811");
        let names: Vec<_> = [&first, &second, &third].map(|p| p.file_name().unwrap().to_str().unwrap().to_owned()).into();
        assert_eq!(names, ["photo-20261212-163811.png", "photo-20261212-163811-2.png", "photo-20261212-163811-3.png"]);
    }
}
