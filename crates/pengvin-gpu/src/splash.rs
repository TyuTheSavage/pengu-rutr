use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};
use pengvin_probe::Mutex;
use std::time::{Duration, Instant};

use crate::vk::context::VkContext;
use crate::vk::ffi::*;
use crate::splash_layout as lay;
use crate::vk::compose::Space;
use crate::vk::{NativeImage, Plane, VkError};

/// One way only. A key during the boot does not close it; one once the first screen is up does, even before a frame of it is drawn.
static STATE: AtomicU8 = AtomicU8::new(BOOT);
const BOOT: u8 = 0;
const ARMED: u8 = 1;
const CLOSED: u8 = 2;
const CLOSING: u8 = 3;
const HOLD_MAX: Duration = Duration::from_secs(4);
static CLOSING_AT: Mutex<Option<Instant>> = Mutex::new(None);
static ARMED_AT: Mutex<Option<Instant>> = Mutex::new(None);
static STARTED: OnceLock<Instant> = OnceLock::new();

/// The title's empty first screen's colour (red, green, blue, 0..1) as an SDR plane shows it.
const KEY_RGB: [f32; 3] = [32.0 / 255.0, 32.0 / 255.0, 44.0 / 255.0];
/// How far from the key a texel may be and still be keyed out (it fades in up to twice that).
const KEY_TOLERANCE: f32 = 0.03;
/// The first screen's colour as this run's title draws it, read back as sRGB: KEY_RGB in SDR, but in HDR at the
/// title's own UI white, which the read-back may put brighter or dimmer. Learned once, from the probe.
static SEEN_KEY: OnceLock<[f32; 3]> = OnceLock::new();

fn key() -> [f32; 3] {
    SEEN_KEY.get().copied().unwrap_or(KEY_RGB)
}

static BACKGROUND: OnceLock<[u8; 3]> = OnceLock::new();
static PROMPTS: Mutex<Option<([u32; 2], [i32; 4])>> = Mutex::new(None);
struct Crop {
    rgba: Vec<u8>,
    size: [u32; 2],
    place: [f32; 4],
    frame: [u32; 2],
}
static CROP: Mutex<Option<Crop>> = Mutex::new(None);
static LAST_CROP: Mutex<Option<Vec<u8>>> = Mutex::new(None);
static SHOWN: Mutex<Option<(Arc<NativeImage>, [f32; 4], [u32; 2])>> = Mutex::new(None);
/// Replaced prompt-crop images wait to be handed to the swapchain's per-slot fence retirement.
static PENDING_RETIRE: Mutex<Vec<Arc<NativeImage>>> = Mutex::new(Vec::new());
/// True while a native modal (e.g. Exit Game confirmation) is up over the landing screen.
static MODAL_OPEN: AtomicBool = AtomicBool::new(false);
static ASPECT: OnceLock<f32> = OnceLock::new();
fn kept_place() -> &'static Mutex<Option<[f32; 4]>> {
    static PLACE: Mutex<Option<[f32; 4]>> = Mutex::new(None);
    &PLACE
}
static LOADED_BYTES: AtomicU64 = AtomicU64::new(0);
static LOADED_REQUESTS: AtomicU64 = AtomicU64::new(0);
static PROBING: AtomicBool = AtomicBool::new(false);
static PROBE_TICK: AtomicU32 = AtomicU32::new(0);
const PROBE_BOTTOM: f32 = 0.20;
const PROBE_EVERY: u32 = 2;
const VERSION_RGB: [u8; 3] = [78, 78, 84];
/// The logo's red (`.cls-6` in splash.svg), also the load bar's fill.
const LOGO_RED: [u8; 3] = [0xd0, 0x1b, 0x33];
/// What the logo (transparent in splash.svg) is drawn on, and the screen around it.
const LOGO_BACKGROUND: [u8; 3] = [0x11, 0x11, 0x11];
/// The Christmas theme's page colour, under splash-xmas.svg.
const CHRISTMAS_BACKGROUND: [u8; 3] = [0x3a, 0x15, 0x19];
/// The launcher's Christmas theme is on: the splash wears it too.
static CHRISTMAS: AtomicBool = AtomicBool::new(false);

pub fn set_christmas(on: bool) {
    CHRISTMAS.store(on, Ordering::Relaxed);
}
pub fn loaded(bytes: u64) {
    LOADED_BYTES.fetch_add(bytes, Ordering::Relaxed);
    LOADED_REQUESTS.fetch_add(1, Ordering::Relaxed);
}

fn replace_shown(next: Option<(Arc<NativeImage>, [f32; 4], [u32; 2])>) {
    let prev = {
        let mut shown = SHOWN.lock().unwrap_or_else(|p| p.into_inner());
        std::mem::replace(&mut *shown, next)
    };
    if let Some((old, _, _)) = prev {
        PENDING_RETIRE
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(old);
    }
}

pub(crate) fn take_retired() -> Vec<Arc<NativeImage>> {
    std::mem::take(&mut *PENDING_RETIRE.lock().unwrap_or_else(|p| p.into_inner()))
}

pub(crate) fn keep_retired(images: Vec<Arc<NativeImage>>) {
    if !images.is_empty() {
        PENDING_RETIRE
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .extend(images);
    }
}

pub fn set_modal_open(open: bool) {
    MODAL_OPEN.store(open, Ordering::Release);
}

pub fn modal_open() -> bool {
    MODAL_OPEN.load(Ordering::Acquire)
}

pub fn first_screen(up: bool) {
    if up {
        arm();
    } else if STATE.load(Ordering::Relaxed) == ARMED && !MODAL_OPEN.load(Ordering::Acquire) {
        dismiss();
    }
}

pub fn arm() {
    if STATE
        .compare_exchange(BOOT, ARMED, Ordering::Relaxed, Ordering::Relaxed)
        .is_ok()
    {
        *ARMED_AT.lock().unwrap_or_else(|p| p.into_inner()) = Some(Instant::now());
        if let Some(started) = STARTED.get() {
            let took = started.elapsed();
            remember_load(LOADED_BYTES.load(Ordering::Relaxed));
            tracing::info!(
                boot_ms = took.as_millis() as u64,
                loaded_mb = LOADED_BYTES.load(Ordering::Relaxed) / 1_000_000,
                loaded_requests = LOADED_REQUESTS.load(Ordering::Relaxed),
                "splash: the first screen is up"
            );
        }
    }
}

pub fn dismiss() {
    if STATE
        .compare_exchange(ARMED, CLOSING, Ordering::Relaxed, Ordering::Relaxed)
        .is_ok()
    {
        *CLOSING_AT.lock().unwrap_or_else(|p| p.into_inner()) = Some(Instant::now());
        if PICTURE.get().is_some_and(Option::is_some) {
            tracing::info!("splash: the first screen was left; the picture stays until the next screen");
        }
    }
}

fn close() {
    if STATE
        .compare_exchange(CLOSING, CLOSED, Ordering::Relaxed, Ordering::Relaxed)
        .is_ok()
    {
        replace_shown(None);
        if PICTURE.get().is_some_and(Option::is_some) {
            tracing::info!("splash: no longer drawn");
        }
    }
}

static PICTURE: OnceLock<Option<NativeImage>> = OnceLock::new();
fn load_file() -> std::path::PathBuf {
    crate::settings::settings().cache.join("splash-boot-load.txt")
}

fn expected_load() -> Option<u64> {
    static TOTAL: OnceLock<Option<u64>> = OnceLock::new();
    *TOTAL.get_or_init(|| {
        let bytes = std::fs::read_to_string(load_file()).ok()?.trim().parse::<u64>().ok()?;
        (bytes >= 10_000_000).then_some(bytes)
    })
}

fn remember_load(bytes: u64) {
    let _ = std::fs::write(load_file(), bytes.to_string());
}

pub(crate) fn load_progress(loaded: u64, total: u64) -> f32 {
    (loaded as f64 / total.max(1) as f64).clamp(0.0, 0.99) as f32
}

fn bar_images(ctx: &'static VkContext) -> Option<(&'static NativeImage, &'static NativeImage)> {
    static BAR: OnceLock<Option<(NativeImage, NativeImage)>> = OnceLock::new();
    BAR.get_or_init(|| {
        upload(ctx, 1, 1, &[46, 46, 46, 46])
            .and_then(|t| upload(ctx, 1, 1, &[LOGO_RED[0], LOGO_RED[1], LOGO_RED[2], 255]).map(|f| (t, f)))
            .inspect_err(|e| tracing::warn!(error = %e, "splash: no load bar"))
            .ok()
    })
    .as_ref()
    .map(|(t, f)| (t, f))
}

/// The splash's planes in place of the title's, over `ui`: the title's last plane, its UI, in whatever space it has.
pub(crate) fn planes<'a>(
    ctx: &'static VkContext,
    ui: Option<Plane<'a>>,
    prompt_slot: &'a mut Option<Arc<NativeImage>>,
) -> Vec<Plane<'a>> {
    if STATE.load(Ordering::Relaxed) == CLOSING
        && CLOSING_AT
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .is_some_and(|at| at.elapsed() > HOLD_MAX)
    {
        close();
    }
    if STATE.load(Ordering::Relaxed) == CLOSED || !crate::settings::settings().splash {
        return Vec::new();
    }
    if MODAL_OPEN.load(Ordering::Acquire) {
        return Vec::new();
    }
    let started = *STARTED.get_or_init(Instant::now);
    if STATE.load(Ordering::Relaxed) == BOOT {
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        let second = started.elapsed().as_secs();
        if LOGGED.swap(second + 1, Ordering::Relaxed) <= second {
            tracing::info!(
                second,
                loaded_mb = LOADED_BYTES.load(Ordering::Relaxed) / 1_000_000,
                loaded_requests = LOADED_REQUESTS.load(Ordering::Relaxed),
                "splash: loaded so far"
            );
        }
    }
    let Some(picture) = picture(ctx) else {
        return Vec::new();
    };
    if STATE.load(Ordering::Relaxed) == CLOSED {
        return Vec::new();
    }
    let whole = |image: &'a NativeImage| Plane::ui(image, Space::Srgb);
    let frame = ui.map(|p| p.image);
    let [tw, th] = frame.map_or([1920, 1080], |f| [f.desc.width, f.desc.height]);
    let (fw, fh) = canvas([tw, th]);
    let lo = lay::layout(fw, fh, picture.desc.width as f32 / picture.desc.height as f32);
    let mut out = Vec::new();
    let wide = window_size().map_or(fw as u32, |(w, _)| w.max(1));
    let filled = background(ctx, [wide, ((wide as f32 * fh / fw).round() as u32).max(1)]);
    if let Some(fill) = filled {
        out.push(whole(fill));
    }
    out.push(Plane {
        placement: filled.map(|_| lo.logo),
        ..whole(picture)
    });
    let armed = *ARMED_AT.lock().unwrap_or_else(|p| p.into_inner());
    if STATE.load(Ordering::Relaxed) == BOOT
        && SHOWN.lock().unwrap_or_else(|p| p.into_inner()).is_none()
        && let Some((track, fill)) = bar_images(ctx)
    {
        let [l, t, r, b] = lo.bar;
        let (from, to) = match expected_load() {
            Some(total) => (0.0, load_progress(LOADED_BYTES.load(Ordering::Relaxed), total)),
            None => {
                let phase = started.elapsed().as_secs_f32() % 2.0;
                let start = (1.0 - (phase - 1.0).abs()) * 0.75;
                (start, start + 0.25)
            }
        };
        out.push(Plane {
            placement: Some(lo.bar),
            ..whole(track)
        });
        out.push(Plane {
            placement: Some([l + (r - l) * from, t, l + (r - l) * to, b]),
            ..whole(fill)
        });
    }
    if let Some(text) = version_image(ctx) {
        let (w, h) = (text.desc.width as f32, text.desc.height as f32);
        let tall = lo.version_height * fh * h / crate::splash_font::CAP as f32;
        let wide = (tall * w / h).min(0.9 * fw);
        let (half_w, half_h) = (wide * 0.5 / fw, (wide * h / w) * 0.5 / fh);
        out.push(Plane {
            placement: Some([
                lo.version[0] - half_w,
                lo.version[1] - half_h,
                lo.version[0] + half_w,
                lo.version[1] + half_h,
            ]),
            ..whole(text)
        });
    }
    if STATE.load(Ordering::Relaxed) != CLOSING
        && let Some(ui) = ui
    {
        if let Some(c) = CROP.lock().unwrap_or_else(|p| p.into_inner()).take() {
            match upload(ctx, c.size[0], c.size[1], &c.rgba) {
                Ok(image) => replace_shown(Some((Arc::new(image), c.place, c.frame))),
                Err(e) => tracing::warn!(error = %e, "splash: the prompts were not uploaded"),
            }
        }
        let shown = SHOWN.lock().unwrap_or_else(|p| p.into_inner()).clone();
        match shown {
            Some((image, place, size)) if size == [tw, th] => {
                let image: &'a NativeImage = prompt_slot.insert(image);
                out.push(Plane {
                    placement: Some(place),
                    ..whole(image)
                });
            }
            // Keyed where the title will show it on this canvas, which may be wider than it. A PQ frame only once
            // its own first screen is seen: the title picks its UI white in HDR, so KEY_RGB may miss and veil the
            // picture.
            None if (ui.space == Space::Srgb || SEEN_KEY.get().is_some())
                && armed.is_some_and(|at| at.elapsed() > Duration::from_secs(1)) =>
            {
                let inset = (1.0 - (tw as f32 / th as f32) / (fw / fh)).max(0.0) / 2.0;
                let [r, g, b] = key();
                out.push(Plane {
                    key: Some([r, g, b, KEY_TOLERANCE]),
                    placement: Some([inset, 0.0, 1.0 - inset, 1.0]),
                    ..Plane::ui(ui.image, ui.space)
                })
            }
            _ => {}
        }
    }
    out
}

/// Reads the title's UI plane back (as sRGB, whatever its space) for the prompts and the next screen.
pub(crate) fn probe(ui: Plane<'_>, waits: &[(VkSemaphore, u64)]) {
    // The probe sees the same unfiltered colours as the keyed prompt above.
    let ui = Plane::ui(ui.image, ui.space);
    let frame = ui.image;
    let state = STATE.load(Ordering::Relaxed);
    if !matches!(state, BOOT | ARMED | CLOSING)
        || !crate::settings::settings().splash
        || MODAL_OPEN.load(Ordering::Acquire)
    {
        return;
    }
    if !PROBE_TICK.fetch_add(1, Ordering::Relaxed).is_multiple_of(PROBE_EVERY)
        || PROBING.swap(true, Ordering::Relaxed)
    {
        return;
    }
    let (w, h) = (frame.desc.width, frame.desc.height);
    if state == CLOSING {
        let rect = [0, 0, w as i32, (h as f32 * 0.2) as i32];
        let done = Box::new(move |_: u32, _: u32, rgba: &[u8]| {
            if !lay::is_flat(rgba, key()) {
                close();
            }
            PROBING.store(false, Ordering::Relaxed);
        });
        if !crate::d3d12x::capture::read_region(ui, rect, waits, done) {
            PROBING.store(false, Ordering::Relaxed);
        }
        return;
    }
    let top = ((h as f32 * (1.0 - PROBE_BOTTOM)) as u32).min(h.saturating_sub(1));
    let rect = [0, top as i32, w as i32, (h - top) as i32];
    let Some(&aspect) = ASPECT.get() else {
        PROBING.store(false, Ordering::Relaxed);
        return;
    };
    // A PQ plane reads back at its own light over our UI white (`Transfer::PqToSdr`); the title draws its first
    // screen near BT.2408's reference white, so that is where its key is looked for.
    let scale = if ui.space == Space::Pq {
        crate::vk::hdr_settings::REFERENCE_WHITE_NITS / crate::vk::hdr_settings().ui_white
    } else {
        1.0
    };
    let done = Box::new(move |sw: u32, sh: u32, rgba: &[u8]| {
        if SEEN_KEY.get().is_none()
            && let Some(seen) = lay::scaled_key(lay::corner_colour(rgba, sw, sh), KEY_RGB, scale)
        {
            let _ = SEEN_KEY.set(seen);
            tracing::info!(?seen, "splash: the title's first screen seen, its colour is the key");
        }
        let key = key();
        let mut found = lay::prompts_box(rgba, sw, sh, top, key);
        let mut kept = PROMPTS.lock().unwrap_or_else(|p| p.into_inner());
        if let (Some(b), Some((size, old))) = (found, *kept)
            && size == [w, h]
            && (0..4).all(|i| (b[i] - old[i]).abs() <= 3)
        {
            found = Some(old);
        }
        let now = found.map(|b| ([w, h], b));
        if *kept != now {
            tracing::info!(?found, width = w, height = h, "splash: the prompts moved");
        }
        *kept = now;
        drop(kept);
        let Some(b) = found else {
            replace_shown(None);
            *LAST_CROP.lock().unwrap_or_else(|p| p.into_inner()) = None;
            PROBING.store(false, Ordering::Relaxed);
            return;
        };
        let (fw, fh) = canvas([w, h]);
        let lo = lay::layout(fw, fh, aspect);
        let (_, spot) = lay::prompts_spot(fw, fh, b, lo.row, lo.scale);
        let size = [
            ((spot[2] - spot[0]) * fw).round().max(1.0) as u32,
            ((spot[3] - spot[1]) * fh).round().max(1.0) as u32,
        ];
        // On whole texels, so they are drawn 1:1 and not blurred by the placement.
        let left = (lo.row[0] * fw - size[0] as f32 * 0.5).round();
        let top_px = (lo.row[1] * fh - size[1] as f32 * 0.5).round();
        let place = [left / fw, top_px / fh, (left + size[0] as f32) / fw, (top_px + size[1] as f32) / fh];
        let strip_box = [b[0], b[1] - top as i32, b[2], b[3]];
        let image = lay::prompts_image(rgba, sw, strip_box, key, size[0], size[1]);
        let mut last = LAST_CROP.lock().unwrap_or_else(|p| p.into_inner());
        if last.as_ref() != Some(&image) || *kept_place().lock().unwrap_or_else(|p| p.into_inner()) != Some(place) {
            *last = Some(image.clone());
            *kept_place().lock().unwrap_or_else(|p| p.into_inner()) = Some(place);
            *CROP.lock().unwrap_or_else(|p| p.into_inner()) =
                Some(Crop { rgba: image, size, place, frame: [w, h] });
        }
        PROBING.store(false, Ordering::Relaxed);
    });
    if !crate::d3d12x::capture::read_region(ui, rect, waits, done) {
        PROBING.store(false, Ordering::Relaxed);
    }
}

/// The window in pixels. X11 gives none here: the wide output the loader listed.
fn window_size() -> Option<(u32, u32)> {
    pengvin_win32::window::client_size().or_else(crate::frame::listed_wide)
}

fn canvas([w, h]: [u32; 2]) -> (f32, f32) {
    lay::canvas_size([w as f32, h as f32], window_size())
}

fn background(ctx: &'static VkContext, size: [u32; 2]) -> Option<&'static NativeImage> {
    static FILLS: Mutex<Vec<([u32; 2], &'static NativeImage)>> = Mutex::new(Vec::new());
    let [r, g, b] = *BACKGROUND.get()?;
    let mut fills = FILLS.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(&(_, image)) = fills.iter().find(|(s, _)| *s == size) {
        return Some(image);
    }
    // shortcut: a window resized through more than 8 sizes during the boot keeps the last fill.
    if fills.len() >= 8 {
        return fills.last().map(|&(_, image)| image);
    }
    let rgba = [r, g, b, 255].repeat(size[0] as usize * size[1] as usize);
    let image = upload(ctx, size[0], size[1], &rgba)
        .inspect_err(|e| tracing::warn!(error = %e, "splash: no background"))
        .ok()?;
    let image: &'static NativeImage = Box::leak(Box::new(image));
    fills.push((size, image));
    Some(image)
}

static COMMIT: OnceLock<String> = OnceLock::new();

/// The commit shown under the picture.
pub fn set_commit(commit: String) {
    let _ = COMMIT.set(commit);
}

fn version_image(ctx: &'static VkContext) -> Option<&'static NativeImage> {
    static LINE: OnceLock<Option<NativeImage>> = OnceLock::new();
    LINE.get_or_init(|| {
        let text = lay::version_text(env!("CARGO_PKG_VERSION"), COMMIT.get().map(String::as_str))?;
        let (w, h, rgba) = lay::text_pixels(&text, VERSION_RGB)?;
        tracing::info!(%text, "splash: version line");
        upload(ctx, w, h, &rgba)
            .inspect_err(|e| tracing::warn!(error = %e, "splash: no version line"))
            .ok()
    })
    .as_ref()
}

fn picture(ctx: &'static VkContext) -> Option<&'static NativeImage> {
    PICTURE
        .get_or_init(|| {
            if !crate::settings::settings().splash {
                return None;
            }
            // As tall as the layout draws it on this window, so it is never scaled up.
            let height = window_size().map_or(1080, |(_, h)| h);
            let height = (lay::LOGO_HEIGHT * height as f32).round().max(1.0) as u32;
            let christmas = CHRISTMAS.load(Ordering::Relaxed);
            let (logo, background): (&[u8], _) = if christmas {
                (include_bytes!("../../../assets/splash-xmas.svg"), CHRISTMAS_BACKGROUND)
            } else {
                (include_bytes!("../../../assets/splash.svg"), LOGO_BACKGROUND)
            };
            let loaded = rasterise(logo, height, background)
                .and_then(|(w, h, rgba)| {
                    let _ = BACKGROUND.set(lay::corner_colour(&rgba, w, h));
                    let _ = ASPECT.set(w as f32 / h as f32);
                    upload(ctx, w, h, &rgba).map_err(|e| e.to_string())
                });
            match loaded {
                Ok(image) => {
                    tracing::info!(width = image.desc.width, height = image.desc.height, "splash: drawn from the first frame, rasterised from splash.svg");
                    Some(image)
                }
                Err(why) => {
                    tracing::warn!(%why, "splash: not drawn");
                    None
                }
            }
        })
        .as_ref()
}

/// The logo (an SVG) rasterised `height` pixels tall, as RGBA.
pub(crate) fn rasterise(svg: &[u8], height: u32, [r, g, b]: [u8; 3]) -> Result<(u32, u32, Vec<u8>), String> {
    let tree = resvg::usvg::Tree::from_data(svg, &resvg::usvg::Options::default()).map_err(|e| e.to_string())?;
    let scale = height as f32 / tree.size().height();
    let width = (tree.size().width() * scale).round() as u32;
    let mut pixmap = resvg::tiny_skia::Pixmap::new(width, height).ok_or("empty picture")?;
    pixmap.fill(resvg::tiny_skia::Color::from_rgba8(r, g, b, 255));
    resvg::render(&tree, resvg::tiny_skia::Transform::from_scale(scale, scale), &mut pixmap.as_mut());
    // Premultiplied alpha, but the background fill makes every pixel opaque.
    Ok((width, height, pixmap.take()))
}

fn upload(
    ctx: &'static VkContext,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<NativeImage, VkError> {
    const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
    let image = NativeImage::create(
        ctx,
        crate::vk::NativeImageDesc::tex2d(DXGI_FORMAT_R8G8B8A8_UNORM, width, height, 1),
    )?;
    let staging = ctx.create_buffer(
        rgba.len() as u64,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        false,
    )?;
    if staging.mapped.is_null() {
        return Err(VkError::InvalidArgument(
            "splash: staging buffer not mapped".into(),
        ));
    }
    // SAFETY: our mapped staging buffer, `rgba.len()` bytes.
    unsafe { std::ptr::copy_nonoverlapping(rgba.as_ptr(), staging.mapped, rgba.len()) };
    let job = ctx.send_once(ctx.graphics_queue(), &[], &[], |cmd| {
        let range = VkImageSubresourceRange::whole(VK_IMAGE_ASPECT_COLOR_BIT, 1, 1);
        let barrier = |old, new, src: (VkFlags64, VkFlags64), dst: (VkFlags64, VkFlags64)| {
            let b = VkImageMemoryBarrier2::transition(image.image, range, (old, src.0, src.1), (new, dst.0, dst.1));
            // SAFETY: a command buffer being recorded; the barrier lives for the call.
            unsafe { ctx.barriers(cmd, &[], &[], &[b]) };
        };
        barrier(
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            (VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0),
            (VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT),
        );
        let region = VkBufferImageCopy2::packed(
            0,
            VkImageSubresourceLayers::single(VK_IMAGE_ASPECT_COLOR_BIT, 0, 0),
            [width, height, 1],
        );
        // SAFETY: as above.
        unsafe { ctx.buffer_to_image(cmd, staging.buffer, (image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL), &[region]) };
        barrier(
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL,
            (VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT),
            (
                VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                VK_ACCESS_2_SHADER_READ_BIT,
            ),
        );
        Ok((image, staging))
    })?;
    match job.wait() {
        Ok((image, _)) => Ok(image),
        Err(why @ VkError::Vulkan(_, VK_ERROR_DEVICE_LOST)) => Err(why),
        Err(why) => {
            tracing::warn!(%why, "splash: the upload's end is not known; its objects are kept");
            Err(VkError::InvalidArgument("splash: upload not known to have ended".into()))
        }
    }
}
