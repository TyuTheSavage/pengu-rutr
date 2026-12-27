#![allow(unsafe_code, non_snake_case)]

use super::config;
use super::gpu_caps;
use super::hook::{hook_inline_n, hook_vtable_slot, read32, read64};
use super::sys;
use pengvin_hle::modules::fidelityfx;
use pengvin_game::raw_reflections;
use pengvin_game::resolution::{self, Fsr4Preset, Scaling, Upscaler};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

const FN_SET_VIEWPORT_RVA: usize = 0x13CBCA0;
const MOVIE_TABLE_RVA: usize = 0x74E4070;
const MOVIE_REC: usize = 0x1350;
const WRAPPER_VT_RVA: usize = 0x6568900;
const HASH_HUD: u32 = 0x944FA9D9;
const HASH_MINIMAP: u32 = 0x3D88F3F5;

const VT_UPSCALER_GET_RENDER_SIZE_SLOT_RVA: usize = 0x6300C40;
const FN_UPSCALER_GET_RENDER_SIZE_RVA: usize = 0x007E9440;
/// The built-in upscaler's largest render size (`vtable 0x6300bf0 + 0x58`), output times `+0x94`, truncated.
const VT_UPSCALER_GET_MAX_RENDER_SIZE_SLOT_RVA: usize = 0x6300C48;
const FN_UPSCALER_GET_MAX_RENDER_SIZE_RVA: usize = 0x007E9380;
const VT_FSR_GET_RENDER_SIZE_SLOT_RVA: usize = 0x6300BA0;
const FN_FSR_GET_RENDER_SIZE_RVA: usize = 0x028EF680;

static GAME_BASE: AtomicUsize = AtomicUsize::new(0);
static ORIG_SET_VIEWPORT: AtomicUsize = AtomicUsize::new(0);
static ORIG_GET_RENDER_SIZE: AtomicUsize = AtomicUsize::new(0);
static ORIG_FSR_GET_RENDER_SIZE: AtomicUsize = AtomicUsize::new(0);
static ORIG_GET_MAX_RENDER_SIZE: AtomicUsize = AtomicUsize::new(0);
static LOGGED_MAX: LoggedOnce = LoggedOnce::new();
static LOGGED_RENDER: LoggedOnce = LoggedOnce::new();
static LOGGED_FSR_RENDER: LoggedOnce = LoggedOnce::new();

/// How many different answers one hook's log remembers.
const LOGGED_SLOTS: usize = 8;

/// The answers one render-size hook has already logged. The title asks for more than one output in a
/// frame (3840x2160 and the window's own size), so remembering only the last answer logs every call.
/// The hooks run on the title's threads every frame: no lock, no allocation.
struct LoggedOnce {
    slots: [AtomicU64; LOGGED_SLOTS],
}

impl LoggedOnce {
    const fn new() -> Self {
        Self { slots: [const { AtomicU64::new(0) }; LOGGED_SLOTS] }
    }

    /// True when `sig` has not been given before, and it is then remembered. 0 marks a free slot: a
    /// real answer is never 0 (an output's width is in its top bits), and 0 is never new. With every
    /// slot taken a further answer is not new either, so the log cannot grow with the frame count.
    fn first_time(&self, sig: u64) -> bool {
        if sig == 0 {
            return false;
        }
        for slot in &self.slots {
            match slot.compare_exchange(0, sig, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return true,
                Err(held) if held == sig => return false,
                Err(_) => {}
            }
        }
        false
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SfViewport {
    buf_w: i32,
    buf_h: i32,
    left: i32,
    top: i32,
    width: i32,
    height: i32,
    scissor_l: i32,
    scissor_t: i32,
    scissor_w: i32,
    scissor_h: i32,
    flags: u32,
    scale: f32,
    aspect: f32,
}

fn is_hud_movie(movie: usize) -> bool {
    let base = GAME_BASE.load(Ordering::Relaxed);
    if base == 0 || movie < 0x10000 {
        return false;
    }
    for i in 0..14 {
        let Some(wrapper) = read64(base + MOVIE_TABLE_RVA + i * MOVIE_REC) else { continue };
        if wrapper < 0x10000 || read64(wrapper).unwrap_or(0) != base + WRAPPER_VT_RVA {
            continue;
        }
        if read64(wrapper + 0xc0).unwrap_or(0) == movie {
            let fe = read64(wrapper + 0xb0).unwrap_or(0);
            let hash = if fe > 0x10000 { read32(fe).unwrap_or(0) } else { 0 };
            return hash == HASH_HUD || hash == HASH_MINIMAP;
        }
    }
    false
}

unsafe extern "win64" fn hk_set_viewport(movie: usize, vp_ptr: *const SfViewport) {
    let orig: extern "win64" fn(usize, *const SfViewport) =
        unsafe { std::mem::transmute(ORIG_SET_VIEWPORT.load(Ordering::Acquire)) };
    let hs = config::hud_scale();
    if !vp_ptr.is_null() && (hs - 1.0).abs() > 0.005 && is_hud_movie(movie) {
        let mut vp = unsafe { *vp_ptr };
        if vp.width > 0 && vp.height > 0 && vp.buf_w > 0 && vp.buf_h > 0 {
            let inv = 1.0 / hs;
            let new_w = ((vp.width as f32) * inv).round().clamp(320.0, 16384.0) as i32;
            let new_h = ((vp.height as f32) * inv).round().clamp(180.0, 16384.0) as i32;
            vp.left += (vp.width - new_w) / 2;
            vp.top += (vp.height - new_h) / 2;
            vp.width = new_w;
            vp.height = new_h;
            if vp.scale > 0.0 {
                vp.scale *= hs;
            }
            orig(movie, &vp);
            return;
        }
    }
    orig(movie, vp_ptr);
}

pub fn apply_hud_scale(scale: f32) {
    let base = GAME_BASE.load(Ordering::Relaxed);
    if base == 0 {
        return;
    }
    let mut dirtied = 0u32;
    for i in 0..14 {
        let Some(wrapper) = read64(base + MOVIE_TABLE_RVA + i * MOVIE_REC) else { continue };
        if wrapper < 0x10000 || read64(wrapper).unwrap_or(0) != base + WRAPPER_VT_RVA {
            continue;
        }
        let fe = read64(wrapper + 0xb0).unwrap_or(0);
        let hash = if fe > 0x10000 { read32(fe).unwrap_or(0) } else { 0 };
        if hash == HASH_HUD || hash == HASH_MINIMAP {
            unsafe {
                let flags_ptr = (wrapper + 0xcc) as *mut u8;
                let cur = std::ptr::read_volatile(flags_ptr);
                std::ptr::write_volatile(flags_ptr, cur | 0x40);
            }
            dirtied += 1;
        }
    }
    super::log(&format!(
        "ultrawide: HUD scale set to {scale:.2}x (dirtied {dirtied} HUD/minimap wrappers)"
    ));
}

pub(crate) fn internal_scale(backend: i32, quality: i32) -> f32 {
    gpu_caps::upscaler(backend).menu_scale(super::shared::quality_of(quality))
}

static REFRESH_PENDING: AtomicBool = AtomicBool::new(false);

fn refresh_request() -> Option<(extern "win64" fn(usize), usize)> {
    let base = GAME_BASE.load(Ordering::Acquire);
    let renderer = base + 0x75de450;
    let vtable = base + 0x61ecc90;
    let refresh = base + 0x2473670;
    if base == 0 || ORIG_FSR_GET_RENDER_SIZE.load(Ordering::Acquire) == 0
        || read64(renderer) != Some(vtable) || read64(vtable + 0x98) != Some(refresh)
        || sys::peek(refresh, 8).as_deref() != Some(&[0xc6, 5, 0xa9, 0xad, 0x16, 5, 1, 0xc3])
    {
        tracing::warn!("The title's graphics refresh is unavailable");
        return None;
    }
    Some((unsafe { std::mem::transmute(refresh) }, renderer))
}

fn apply_selection() {
    if !REFRESH_PENDING.load(Ordering::Acquire) || super::page::is_active() || menu_settling()
        || !REFRESH_PENDING.swap(false, Ordering::AcqRel)
    {
        return;
    }
    let picked = config::upscaler_backend();
    let level = config::upscaler_quality();
    if !picked_upscaler_swaps_live(picked, level) {
        return;
    }
    let quality = super::shared::quality_of(level);
    let backend = gpu_caps::upscaler(picked);
    let Some(boot) = super::BOOT.get() else { return };
    if !external(picked) { return; }
    let refresh = if running_scale(boot).external == Some(quality) {
        None
    } else {
        let Some(request) = refresh_request() else { return };
        Some(request)
    };
    fidelityfx::switch(backend, quality, config::dlss_selection());
    remember(picked, level);
    config::apply_regeneration();
    if let Some((request, renderer)) = refresh {
        pengvin_gpu::external::finish_submitted();
        pengvin_gpu::um::reclaim_vram_for_resize();
        request(renderer);
    }
}

const DEVICE_RESET_RVA: usize = 0x75DE420;

fn external(backend: i32) -> bool {
    matches!(gpu_caps::upscaler(backend), Upscaler::Fsr3 | Upscaler::Fsr4 | Upscaler::Dlss | Upscaler::Xess)
}

fn remember(backend: i32, quality: i32) {
    RUNNING_UPSCALER.store(((backend as u64 + 1) << 32) | u64::from(quality as u32), Ordering::Release);
}

/// Whether the title can switch to `picked` at `quality` while it runs. Every upscaler is rebuilt by the title's
/// reset, but FSR needs AMD's DLL served from boot, and an ultrawide boot that sized its pools for a scaled FSR
/// render (`small_pool`) has no room for a full-size one: Off, the title's own (it allocates 1.0x targets) or
/// FSR's Native AA. A saved render scale overrides only the built-in upscaler's quality.
fn upscaler_swaps_live(
    fsr_served: bool, small_pool: bool, picked: i32, quality: i32, render_scale: Option<resolution::RenderScale>,
) -> bool {
    if gpu_caps::upscaler(picked) == Upscaler::Title && render_scale.is_some() {
        return false;
    }
    let fsr = external(picked);
    (fsr_served || !fsr) && (!small_pool || (fsr && quality != 0))
}

/// The upscaler running now as `(backend, quality)`: the boot's until a live switch (`backend + 1` in the high
/// half; 0 before any).
static RUNNING_UPSCALER: AtomicU64 = AtomicU64::new(0);
/// A menu upscaler waiting for settings to close (or the last switch to settle).
static UPSCALER_ASKED: AtomicBool = AtomicBool::new(false);
/// When the last live switch was asked, in ms since start (`SWITCH_SETTLE_MS` before start: none yet).
static LAST_SWITCH_MS: AtomicU64 = AtomicU64::new(0);
const SWITCH_SETTLE_MS: u64 = 5000;
/// When the PengVIn page last closed, in ms since start.
static PAGE_CLOSED_MS: AtomicU64 = AtomicU64::new(0);
/// How long a switch waits in the title's menus after the page closed.
const PAGE_SETTLE_MS: u64 = 3000;

pub fn ask_upscaler() {
    UPSCALER_ASKED.store(true, Ordering::Release);
}

/// Has the title make the pictures of its reflections anew if they are not of the size the settings ask for.
pub(super) fn ask_reflections() {
    if regrids(config::upscaler_backend()) {
        ask_upscaler();
    }
}

pub(super) fn page_closed() {
    PAGE_CLOSED_MS.store((super::elapsed_s() * 1000.0) as u64, Ordering::Release);
}

/// Whether the page has just closed onto a menu of the title. The title takes its pause picture again then, with
/// no world drawn after it, and a reset in the middle of that leaves the menu without one.
fn menu_settling() -> bool {
    let now_ms = (super::elapsed_s() * 1000.0) as u64;
    pengvin_gpu::pacing::policy().menu_open()
        && now_ms < PAGE_CLOSED_MS.load(Ordering::Acquire) + PAGE_SETTLE_MS
}

/// Switches to the menu's upscaler once settings have closed and the menu behind them has settled: called on the
/// title's settings poll.
pub fn flush_upscaler() {
    if UPSCALER_ASKED.load(Ordering::Acquire)
        && !super::page::is_active()
        && !menu_settling()
        && UPSCALER_ASKED.swap(false, Ordering::AcqRel)
    {
        sync_upscaler_scale();
    }
}

fn live_selection() -> Option<(i32, i32)> {
    let packed = RUNNING_UPSCALER.load(Ordering::Acquire);
    (packed != 0).then(|| ((packed >> 32) as i32 - 1, packed as u32 as i32))
}

pub fn running_upscaler() -> Option<(i32, i32)> {
    live_selection().or_else(|| super::boot_state().map(|st| (st.upscaler, st.quality)))
}

fn choice(backend: i32, quality: i32) -> Scaling {
    Scaling {
        external: external(backend).then(|| super::shared::quality_of(quality)),
        own: Some(internal_scale(backend, quality)),
    }
}

pub(super) fn running_scale(boot: &super::Boot) -> Scaling {
    live_selection().map_or(boot.scaling, |(backend, quality)| choice(backend, quality))
}

pub(crate) fn external_upscaler(boot: Scaling) -> bool {
    live_selection().map_or(boot, |(backend, quality)| choice(backend, quality)).external.is_some()
}

pub(crate) fn world_mip_bias(boot: Scaling, upscaler: Upscaler, output: (u32, u32)) -> f32 {
    let (upscaler, scaling) = live_selection().map_or((upscaler, boot), |(backend, quality)| {
        (gpu_caps::upscaler(backend), choice(backend, quality))
    });
    scaling.mip_bias(upscaler, super::boot_state().map_or(output, scene_output))
}

pub(super) fn fits(capacity: Option<pengvin_game::pool_sizes::Capacity>, output: (u32, u32), scaling: Scaling) -> bool {
    capacity.is_none_or(|c| c.fits(output, pengvin_game::pool_sizes::render_size(output, scaling.scale())))
}

/// Whether a pick of `picked` at `quality` would switch the running title now.
pub fn picked_upscaler_swaps_live(picked: i32, quality: i32) -> bool {
    let Some(boot) = super::BOOT.get() else { return false };
    let st = boot.state;
    if !fidelityfx::switching() && (matches!(gpu_caps::upscaler(picked), Upscaler::Dlss | Upscaler::Xess)
        || matches!(gpu_caps::upscaler(st.upscaler), Upscaler::Dlss | Upscaler::Xess)) {
        return false;
    }
    let settings = crate::settings::get();
    let output = scene_output(st);
    if !fits(boot.capacity, output, choice(picked, quality)) {
        return false;
    }
    let small_pool = !st.native_pool && (st.use_vi_ultrawide || !fits(boot.capacity, output, choice(Upscaler::Off as i32, 0)));
    GAME_BASE.load(Ordering::Relaxed) != 0
        // A mismatched OWN_SCALE prevents a live switch.
        && boot.scaling.own.is_some()
        && upscaler_swaps_live(fidelityfx::serving(), small_pool, picked, quality, settings.display.render_scale)
}

/// Switches the running title to the menu's upscaler when it can (`picked_upscaler_swaps_live`). The title's reset
/// does the rest: its re-pick callback (`+0x25f35a0`, while `0x147b977b0` is set, as it stays from boot on)
/// rebuilds the upscaler of the renderer `+0x7e93f0` picks (`+0x290b2a0`: a new renderer is made, the same one is
/// destroyed and made again, so FidelityFX's context and its FSR 3 or 4 come anew), and another (`+0x26192a0`)
/// re-runs the size routine (`+0x7e92f0`) and with it the render size and the largest render size the targets
/// follow (writing `+0x90` alone left those behind, #1990).
fn sync_upscaler_scale() {
    let picked = config::upscaler_backend();
    // Off renders at 1.0 whatever the quality row says: a change there switches nothing.
    let quality = if picked == Upscaler::Off as i32 { 0 } else { config::upscaler_quality() };
    let scale = internal_scale(picked, quality);
    let names = || format!("backend={}, quality={}", gpu_caps::name(gpu_caps::upscaler(picked)), config::upscaler_quality_name(quality));
    if !picked_upscaler_swaps_live(picked, quality) {
        REFRESH_PENDING.store(false, Ordering::Release);
        super::log(&format!("ultrawide: upscaler {} chosen; it applies on next launch", names()));
        return;
    }
    let full = full_reflections(picked);
    let regrid = regrids(picked);
    if !regrid && fidelityfx::switching() && external(picked) && running_upscaler().is_some_and(|(backend, _)| external(backend)) {
        UPSCALER_ASKED.store(false, Ordering::Release);
        REFRESH_PENDING.store(true, Ordering::Release);
        return;
    }
    REFRESH_PENDING.store(false, Ordering::Release);
    if !regrid && running_upscaler() == Some((picked, quality)) {
        return;
    }
    let base = GAME_BASE.load(Ordering::Relaxed);
    // One switch per settings visit, and never into a reset still under way: a second switch 1.2 s after the
    // first (TAAU then FSR, paused) faulted the title's workers at +0x5387616.
    let now_ms = (super::elapsed_s() * 1000.0) as u64;
    // SAFETY: a byte of the image's data, read as `sync_upscaler_scale`'s write below stores it.
    let resetting = unsafe { std::ptr::read_volatile((base + DEVICE_RESET_RVA) as *const u8) } != 0;
    if super::page::is_active() || resetting || now_ms < LAST_SWITCH_MS.load(Ordering::Acquire) + SWITCH_SETTLE_MS {
        UPSCALER_ASKED.store(true, Ordering::Release);
        return;
    }
    let fsr = external(picked).then(|| super::shared::quality_of(quality));
    if !unsafe { resolution::apply_live_upscaler(base, fsr, scale) } {
        super::log(&format!("ultrawide: upscaler {} not switched live: the title's bytes refused it", names()));
        return;
    }
    if regrid {
        raw_reflections::set_grid(full);
    }
    if let Some(preset) = fsr {
        fidelityfx::switch(gpu_caps::upscaler(picked), preset, config::dlss_selection());
        fidelityfx::set_prefer_fsr3(picked == Upscaler::Fsr3 as i32);
    }
    pengvin_gpu::d3d12x::discard_zero::upscaling([0, 0], [0, 0]);
    remember(picked, quality);
    config::apply_regeneration();
    if config::taa_mode() == 0 {
        super::engine::mark_engine_dirty(config::TAA);
    }
    LAST_SWITCH_MS.store(now_ms, Ordering::Release);
    // SAFETY: a byte of the image's data; the title's own setter (`+0x2473670`) stores the same.
    unsafe { std::ptr::write_volatile((base + DEVICE_RESET_RVA) as *mut u8, 1) };
    super::log(&format!("ultrawide: upscaler switched live to {} (scale {scale:.4}); title reset asked", names()));
}

/// Whether reflections are to be full size with the upscaler `picked`.
fn full_reflections(picked: i32) -> bool {
    use pengvin_gpu::host_rt::parts::{Part, parts_off};
    let reconstructs = gpu_caps::upscaler(picked) == Upscaler::Dlss
        && config::dlss_selection().1.active().is_some()
        && pengvin_gpu::external::raw::FULL_RAYS.on();
    reconstructs || config::full_reflections() && parts_off() & Part::Reflections.bit() == 0
}

fn regrids(picked: i32) -> bool {
    raw_reflections::full_grid().is_some_and(|grid| grid != full_reflections(picked))
}

fn scene_output(boot: super::BootAppliedState) -> (u32, u32) {
    let live = config::live_output();
    if live != (0, 0) {
        return live;
    }
    if boot.sized { (boot.rx, boot.ry) } else { pengvin_game::resolution::default_output() }
}

fn scene_sizes(boot: Option<super::BootAppliedState>, render: (u32, u32), output: (u32, u32)) -> Option<([u32; 2], [u32; 2])> {
    let boot = boot?;
    if scene_output(boot) != output { return None; }
    let (backend, quality) = live_selection().unwrap_or((boot.upscaler, boot.quality));
    match gpu_caps::upscaler(backend) {
        Upscaler::Off => super::native_extent::extent(
            Upscaler::Off, boot.sized.then_some(output), output, render,
        ).map(|side| (side, side)),
        Upscaler::Title => Some((render.into(), output.into())),
        _ if super::shared::quality_of(quality) == Fsr4Preset::NativeAA
            && render == resolution::render_size(output, 1.0) => Some((render.into(), output.into())),
        _ => None,
    }
}

unsafe extern "win64" fn hk_get_render_size(
    this: usize,
    out_w: *mut u32,
    out_h: *mut u32,
    output_w: u32,
    output_h: u32,
) {
    let render = unsafe { render_size_within(this, out_w, out_h, output_w, output_h) };
    if let Some((render, output)) = render.and_then(|size| scene_sizes(super::boot_state(), size, (output_w, output_h))) {
        pengvin_gpu::d3d12x::discard_zero::upscaling(render, output);
    }
}

/// The title's answer held within the output; it publishes nothing, so the largest-size query can ask too.
unsafe fn render_size_within(
    this: usize,
    out_w: *mut u32,
    out_h: *mut u32,
    output_w: u32,
    output_h: u32,
) -> Option<(u32, u32)> {
    let orig: extern "win64" fn(usize, *mut u32, *mut u32, u32, u32) =
        unsafe { std::mem::transmute(ORIG_GET_RENDER_SIZE.load(Ordering::Acquire)) };
    orig(this, out_w, out_h, output_w, output_h);
    if !out_w.is_null() && !out_h.is_null() {
        let (rw, rh) = unsafe { (*out_w, *out_h) };
        if rw > output_w && output_w > 0 {
            unsafe { *out_w = output_w };
        }
        if rh > output_h && output_h > 0 {
            unsafe { *out_h = output_h };
        }
        let (rw, rh) = unsafe { (*out_w, *out_h) };
        let sig = ((output_w as u64) << 48)
            | ((output_h as u64) << 32)
            | ((rw as u64) << 16)
            | (rh as u64);
        if LOGGED_RENDER.first_time(sig) {
            super::log(&format!(
                "ultrawide: render_size output={output_w}x{output_h} -> render={rw}x{rh} (scale={:.4}, built_in_upscaler={})",
                super::BOOT.get().map_or(resolution::TITLE_SCALE, |boot| running_scale(boot).scale()),
                if config::upscaler_backend() == Upscaler::Title as i32 {
                    "ON"
                } else {
                    "OFF"
                }
            ));
        }
        return Some((rw, rh));
    }
    None
}

/// The built-in upscaler's largest render size is its render size, to the pixel. The title's size routine
/// (`+0x7e92f0`) takes the two from vtable `+0x50` and `+0x58`, and its post path (`+0x575a620`) tests them for
/// equality in pixels: the render size is rounded down (to even, or a multiple of 16 for a wide output, by the
/// loader) while `+0x58` only truncates, so equal scales can still differ by a pixel and lose the entity mask
/// (#1990). The title's own sizes at 2/3 already agree, so on the console's sizes this returns what it did.
unsafe extern "win64" fn hk_get_max_render_size(
    this: usize,
    out_w: *mut u32,
    out_h: *mut u32,
    output_w: u32,
    output_h: u32,
) {
    let orig: extern "win64" fn(usize, *mut u32, *mut u32, u32, u32) =
        unsafe { std::mem::transmute(ORIG_GET_MAX_RENDER_SIZE.load(Ordering::Acquire)) };
    let (mut mw, mut mh) = (0u32, 0u32);
    orig(this, &mut mw, &mut mh, output_w, output_h);
    if out_w.is_null() || out_h.is_null() {
        return;
    }
    let (mut rw, mut rh) = (mw, mh);
    if ORIG_GET_RENDER_SIZE.load(Ordering::Acquire) != 0 {
        unsafe { render_size_within(this, &mut rw, &mut rh, output_w, output_h) };
    }
    unsafe {
        *out_w = rw;
        *out_h = rh;
    }
    let sig = ((mw as u64) << 48) | ((mh as u64) << 32) | ((rw as u64) << 16) | (rh as u64);
    if LOGGED_MAX.first_time(sig) {
        super::log(&format!(
            "ultrawide: largest render size output={output_w}x{output_h}: title's {mw}x{mh} -> render size {rw}x{rh}"
        ));
    }
}

unsafe extern "win64" fn hk_fsr_get_render_size(
    this: usize,
    out_w: *mut u32,
    out_h: *mut u32,
    output_w: u32,
    output_h: u32,
) {
    let orig: extern "win64" fn(usize, *mut u32, *mut u32, u32, u32) =
        unsafe { std::mem::transmute(ORIG_FSR_GET_RENDER_SIZE.load(Ordering::Acquire)) };
    orig(this, out_w, out_h, output_w, output_h);
    if !out_w.is_null() && !out_h.is_null() {
        apply_selection();
        if let Some((backend, quality)) = live_selection() && external(backend) && output_w > 0 && output_h > 0 {
            let size = choice(backend, quality).extent((output_w, output_h));
            unsafe { (*out_w, *out_h) = size };
        }
        let (mut rw, mut rh) = unsafe { (*out_w, *out_h) };
        if rw > output_w && output_w > 0 {
            rw = output_w;
            unsafe { *out_w = rw };
        }
        if rh > output_h && output_h > 0 {
            rh = output_h;
            unsafe { *out_h = rh };
        }
        let sig = ((output_w as u64) << 48)
            | ((output_h as u64) << 32)
            | ((rw as u64) << 16)
            | (rh as u64);
        if LOGGED_FSR_RENDER.first_time(sig) {
            super::log(&format!(
                "ultrawide: FidelityFX FSR render_size output={output_w}x{output_h} -> render={rw}x{rh} (backend={}, quality={})",
                gpu_caps::name(gpu_caps::upscaler(config::upscaler_backend())),
                config::upscaler_quality_name(config::upscaler_quality())
            ));
        }
    }
}

fn install_size_hooks(base: usize) {
    hook_vtable_slot(
        "Upscaler::GetRenderSize",
        base + VT_UPSCALER_GET_RENDER_SIZE_SLOT_RVA,
        0,
        base + FN_UPSCALER_GET_RENDER_SIZE_RVA,
        hk_get_render_size as *const () as usize,
        &ORIG_GET_RENDER_SIZE,
    );
    hook_vtable_slot(
        "Upscaler::GetMaxRenderSize",
        base + VT_UPSCALER_GET_MAX_RENDER_SIZE_SLOT_RVA,
        0,
        base + FN_UPSCALER_GET_MAX_RENDER_SIZE_RVA,
        hk_get_max_render_size as *const () as usize,
        &ORIG_GET_MAX_RENDER_SIZE,
    );
    hook_vtable_slot(
        "FidelityFX::GetRenderSize",
        base + VT_FSR_GET_RENDER_SIZE_SLOT_RVA,
        0,
        base + FN_FSR_GET_RENDER_SIZE_RVA,
        hk_fsr_get_render_size as *const () as usize,
        &ORIG_FSR_GET_RENDER_SIZE,
    );
}

pub fn install(base: usize, cave_cursor: &mut usize) {
    GAME_BASE.store(base, Ordering::SeqCst);
    super::gameplay_fov::install(base);
    install_size_hooks(base);

    // If vi_ultrawide already installed menu_cave at SetViewport (0x13CBCA0 -> 0xe9 ...),
    // skip our duplicate SetViewport hook so 4K-proportion submenu scaling stays intact!
    if sys::peek(base + FN_SET_VIEWPORT_RVA, 1).as_deref() == Some(&[0xe9]) {
        super::log("ultrawide: SetViewport already owned by vi_ultrawide::menu_cave -> keeping 4K submenu scaling");
    } else {
        hook_inline_n(
            "Scaleform::MovieImpl::SetViewport",
            base + FN_SET_VIEWPORT_RVA,
            &[0x56, 0x57, 0x48, 0x83, 0xec, 0x68],
            hk_set_viewport as *const () as usize,
            &ORIG_SET_VIEWPORT,
            cave_cursor,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_upscaler_switches_live_unless_fsr_is_unserved_or_the_pools_are_too_small() {
        use pengvin_game::resolution::Upscaler as B;
        // (AMD's DLL served, pools sized for a scaled FSR render, picked, quality, live)
        let cases = [
            (true, false, B::Off, 0, true),
            (false, false, B::Title, 3, true),
            (true, false, B::Fsr4, 0, true),
            (true, false, B::Fsr3, 4, true),
            (false, false, B::Fsr4, 2, false),
            (true, true, B::Fsr4, 2, true),
            (true, true, B::Fsr3, 5, true),
            (true, true, B::Fsr4, 0, false),
            (true, true, B::Off, 0, false),
            (true, true, B::Title, 4, false),
        ];
        for (served, small, picked, quality, live) in cases {
            assert_eq!(upscaler_swaps_live(served, small, picked as i32, quality, None), live, "served={served} small={small} {picked:?} q{quality}");
        }
        assert_eq!(super::super::shared::quality_of(0), pengvin_game::resolution::Fsr4Preset::NativeAA, "quality 0 is the full-size one");
    }

    #[test]
    fn scaled_builtin_taau_at_4k_blocks_live_native_switch_when_boot_pool_is_smaller() {
        let native = |output, quality| {
            let render = choice(Upscaler::Title as i32, quality).reserve(output, true);
            let c = pengvin_game::pool_sizes::BootSizing {
                output, render, boot_render: render, heavy_graphics: true, series_s: false, series_s_heavy_graphics: false,
            }.plan().capacity(true);
            fits(Some(c), output, choice(Upscaler::Off as i32, 0))
        };
        assert!(!native((3840, 2160), 4));
        assert!(native((2560, 1440), 4));
        assert!(native((3840, 2160), 0));
    }
}
