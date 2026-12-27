//! Directional shadows. Edit the working values in the retail cascade builder,
//! plus the four verified atlas sizing calls during startup.
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use pengvin_game::hooks::Shadows;
use pengvin_gpu::d3d12x::{self, SunMaps};
use pengvin_loader::detour::{DetourError, call_site};
use pengvin_game::graphics_settings::{Field, Graphics, Quality, Value};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Preset {
    maps: SunMaps,
    long: bool,
    fast_lighting: bool,
}

impl Preset {
    pub(crate) fn from_graphics(settings: &Graphics) -> Self {
        let maps = match settings.sun_shadow_quality {
            Some(Quality::High) => SunMaps::Mixed,
            Some(Quality::Ultra) => SunMaps::Ultra,
            _ => SunMaps::Native,
        };
        Self {
            maps,
            long: settings.shadow_long_shadows == Some(true),
            fast_lighting: false,
        }
    }

    pub(crate) fn with_fast_lighting(mut self, fast_lighting: bool) -> Self {
        self.fast_lighting = fast_lighting;
        self
    }

    fn has_fit_hooks(self) -> bool {
        self.long || self.maps != SunMaps::Native
    }

    pub(crate) fn needs_hooks(self) -> bool {
        self.has_fit_hooks() || self.fast_lighting
    }

    /// The sun programs translate under this policy. The title and the precompile
    /// step both set it here, so the step builds the objects the title will use.
    pub(crate) fn configure_translation(self) {
        if self.has_fit_hooks() {
            d3d12x::configure_sun_maps(self.maps, self.long);
        }
    }

    /// The policy a precompile builds with. The title places the hooks only on the
    /// verified retail executable and stays native on any other, so the step does too.
    pub(crate) fn for_precompile(graphics: &Graphics, exe: &std::path::Path) -> Self {
        let asked = Self::from_graphics(graphics);
        if asked.needs_hooks() && retail(exe) { asked } else { Self::default() }
    }

    /// What a precompile's stamp records of the policy; none without the hooks.
    pub(crate) fn shader_key(self) -> Option<[u8; 2]> {
        let maps = match self.maps {
            SunMaps::Native => 0,
            SunMaps::Mixed => 1,
            SunMaps::Ultra => 2,
        };
        self.has_fit_hooks().then_some([maps, u8::from(self.long)])
    }

    pub(crate) fn map_fields(self, fields: &mut [Field]) {
        // The title's High is the Series X base (sizing preset 2). Never pass Ultra
        // through to an unverified sizing policy or stack the title's long flag
        // on top of our outer fit. Absent settings still write nothing.
        for field in fields {
            match field.name {
                "directionalShadowQuality"
                    if field.value != Value::Quality(Quality::Low as i32) =>
                {
                    field.value = Value::Quality(Quality::High as i32);
                }
                "shadowLongShadows" if self.long => field.value = Value::Bool(false),
                _ => {}
            }
        }
    }
}

static PRESET: std::sync::OnceLock<Preset> = std::sync::OnceLock::new();
static AVAILABLE: AtomicBool = AtomicBool::new(false);
static RESOLUTION: AtomicUsize = AtomicUsize::new(0);
static DISABLED: AtomicUsize = AtomicUsize::new(0);

const WIDTH: u32 = pengvin_gpu::d3d12x::SHADOW_TILE;
const _: () = assert!(4 * WIDTH <= 1 << 14);
const TRIM: f32 = 0.13;
const REACH: f32 = 5.;
const FAST_SHADOW_INNER_SCALE: f32 = 48.0;
const FAST_SHADOW_OUTER_SCALE: f32 = 96.0;
static SIZE: AtomicUsize = AtomicUsize::new(0);
static LEVELS: AtomicUsize = AtomicUsize::new(0);
static DEPTH: AtomicUsize = AtomicUsize::new(0);
static NEXT: AtomicUsize = AtomicUsize::new(0);
static FLAGS: AtomicUsize = AtomicUsize::new(0);
static FIT_ACTIVE: AtomicBool = AtomicBool::new(false);
static DEPTH_FACTOR: f32 = d3d12x::LONG_SHADOW_DEPTH_FACTOR;
static DEEP: AtomicBool = AtomicBool::new(false);

// Only these four callers share the verified 2:1 Series X sizing policy.
// The original helper initializes its two outputs before they are inspected.
type Size = unsafe extern "win64" fn(*mut [u32; 2], u32, u32, u8, *mut u32);
type Levels = unsafe extern "win64" fn(u32) -> u32;

unsafe extern "win64" fn size(
    out: *mut [u32; 2],
    preset: u32,
    alternate: u32,
    slot: u8,
    aux: *mut u32,
) {
    // SAFETY: all four mapped call sites use the same verified signature.
    unsafe {
        let original = std::mem::transmute::<usize, Size>(SIZE.load(Ordering::Acquire));
        original(out, preset, alternate, slot, aux);
        if !AVAILABLE.load(Ordering::Acquire) || preset != 2 || alternate != 0 || slot > 1 {
            return;
        }
        let w = 2048 >> slot;
        if *out != [w, 4 * w] {
            return;
        }
        if !aux.is_null() {
            // Primary keeps its fixed 7. Secondary uses the title's own width helper.
            if slot == 1 {
                let levels = std::mem::transmute::<usize, Levels>(LEVELS.load(Ordering::Acquire));
                *aux = levels(WIDTH);
            }
            tracing::info!(
                slot,
                width = WIDTH,
                height = WIDTH * 4,
                auxiliary = *aux,
                "sun shadow atlas requested"
            );
        }
        *out = [WIDTH, 4 * WIDTH];
    }
}

// At the call following the selector writer, EDI still holds the count.
// Keep the original three, lifting only the separate fourth-cascade restriction.
#[unsafe(naked)]
unsafe extern "win64" fn after_count() {
    core::arch::naked_asm!(
        "cmp byte ptr [rip + {ready}], 0", "je 2f",
        "cmp edi, 3", "jne 2f",
        "mov r10, [rip + {flag}]",
        "cmp byte ptr [r10], 1", "jne 2f",
        "mov byte ptr [r10], 0",
        "2:", "jmp qword ptr [rip + {next}]",
        ready=sym AVAILABLE, flag=sym FLAGS, next=sym NEXT
    );
}

// The fit inputs are world-space boxes. Obtain the horizontal view direction
// from this builder's preceding box, independent of world position and yaw.
thread_local! {
    static PREVIOUS: std::cell::Cell<Option<[f32; 2]>> = const { std::cell::Cell::new(None) };
}

fn centre(lo: &[f32; 4], hi: &[f32; 4]) -> [f32; 2] {
    [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5]
}

fn trim_bounds(lo: &mut [f32; 4], hi: &mut [f32; 4], previous: [f32; 2], sphere: &mut [f32; 4]) {
    let span = [hi[0] - lo[0], hi[1] - lo[1]];
    let mid = centre(lo, hi);
    let dx = mid[0] - previous[0];
    let dy = mid[1] - previous[1];
    let distance = dx.hypot(dy);
    if !span.iter().all(|d| d.is_finite() && *d > 0.) || !(0.1..500.).contains(&distance) {
        return;
    }
    // The title builds its light-space containment box from the sphere,
    // separately from the copies passed to the projection builder. Keep the
    // native ratio of caster radius to padded projection width. Otherwise
    // C3 discards objects in a region C2 cannot actually rasterize.
    if !sphere.iter().all(|v| v.is_finite()) || sphere[3] <= 0. {
        return;
    }
    // Retain the forward edge. Clamp the inset on wider fits so that
    // this never removes more than a quarter of the original width.
    let trim = (1.0 - 155.412 / span[0].min(span[1])).clamp(0.0, 0.25);
    let shift = span[0].min(span[1]) * trim * 0.5 / distance;
    for i in 0..2 {
        let inset = span[i] * (trim * 0.5);
        let bias = (mid[i] - previous[i]) * shift;
        sphere[i] += bias;
        lo[i] += inset + bias;
        hi[i] += bias - inset;
    }
    sphere[3] *= 1. - trim;
}

extern "win64" fn fit_middle(
    lo: &mut [f32; 4],
    hi: &mut [f32; 4],
    index: usize,
    sphere: &mut [f32; 4],
) {
    if index == 1 {
        PREVIOUS.set(Some(centre(lo, hi)));
        return;
    }
    let Some(previous) = PREVIOUS.take() else {
        return;
    };
    trim_bounds(lo, hi, previous, sphere);
}

// Preserve all original arguments including the stack arguments. The ninth is
// the address of the fit's broadcast half-depth. Only lane zero feeds the fit.
#[unsafe(naked)]
unsafe extern "win64" fn before_depth() {
    core::arch::naked_asm!(
        // At +97e579 the two by-reference inputs are distinct local float4s.
        // Observe C1, adjust C2 only. Preserve the integer arguments,
        // reserve Win64 home space and maintain 16-byte call alignment.
        "cmp r12, 1", "jne 4f", "cmp r13, 4", "jne 2f", "jmp 5f",
        "4:", "cmp r12, 2", "jne 3f", "cmp r13, 8", "jne 2f", "5:",
        "cmp byte ptr [rip + {fit_active}], 0", "je 2f",
        "lea r10, [rsp + 0x3c8]", "cmp r8, r10", "jne 2f",
        "lea r10, [rsp + 0x3b8]", "cmp r9, r10", "jne 2f",
        "push rcx", "push rdx", "push r8", "push r9",
        // The fit sphere lives at caller RSP+0x290. Account for the return
        // address and four saved registers. +0x97e657 reads it after the fit.
        "mov rcx, r8", "mov rdx, r9", "mov r8, r12", "lea r9, [rsp + 0x2b8]",
        "sub rsp, 40", "call {middle}",
        "add rsp, 40", "pop r9", "pop r8", "pop rdx", "pop rcx", "jmp 2f",
        "3:", "cmp r12, 3", "jne 2f", "cmp r13, 12", "jne 2f",
        "cmp byte ptr [rip + {active}], 0", "je 2f",
        "lea r10, [rsp + 0x388]", "cmp [rsp + 0x48], r10", "jne 2f",
        "vmovss xmm4, dword ptr [r10]",
        "vmulss xmm4, xmm4, dword ptr [rip + {factor}]",
        "vmovss dword ptr [r10], xmm4",
        "2:", "jmp qword ptr [rip + {next}]",
        middle=sym fit_middle, fit_active=sym FIT_ACTIVE, active=sym DEEP, factor=sym DEPTH_FACTOR, next=sym DEPTH
    );
}

#[derive(Default, Debug, PartialEq, Eq, Clone, Copy)]
struct Fit {
    middle: bool,
    outer: bool,
}

fn fit_planes(planes: &mut [[f32; 4]; 4], preset: Preset) -> Fit {
    let v = planes.map(|p| p[0]);
    if !v.iter().all(|x| x.is_finite() && *x > 0.)
        || !v.windows(2).all(|p| p[0] < p[1])
        || *planes != v.map(|d| [d; 4])
    {
        return Fit::default();
    }
    let outer = preset.long && v[3] * REACH < 2000.;
    if outer {
        planes[3] = [v[3] * REACH; 4];
    }
    // Fit C2 even with Long Shadows off, but never let a transition
    // cross the next cascade on a shorter or unusual camera.
    let middle = preset.maps != SunMaps::Native && v[2] * 3.10 < planes[3][0];
    if middle {
        planes[2] = [v[2] * 3.10; 4];
        planes[1] = [v[1] * 2.; 4];
    }
    Fit { middle, outer }
}

type Resolution = extern "win64" fn() -> u32;
type Disabled = extern "win64" fn(u32) -> u8;

// Tail jumps retain the title's return address and Win64 home space.
// The +8 in each stack offset accounts for the call's return address.
#[unsafe(naked)]
unsafe extern "win64" fn before_fit() -> u32 {
    core::arch::naked_asm!("lea rcx, [rsp + 0x188]", "jmp {}", sym fit);
}

unsafe extern "win64" fn fit(planes: *mut [[f32; 4]; 4]) -> u32 {
    // SAFETY: place publishes the verified no-argument getter first.
    let original =
        unsafe { std::mem::transmute::<usize, Resolution>(RESOLUTION.load(Ordering::Acquire)) };
    let result = original();
    // SAFETY: frame +180 through +1bf contains the four far split planes.
    let planes = unsafe { &mut *planes };
    let mut preset = PRESET.get().copied().unwrap_or_default();
    if result != WIDTH {
        preset.maps = SunMaps::Native;
    }
    let applied = if AVAILABLE.load(Ordering::Acquire) {
        fit_planes(planes, preset)
    } else {
        Fit::default()
    };
    FIT_ACTIVE.store(applied.middle, Ordering::Release);
    DEEP.store(applied.outer, Ordering::Release);
    d3d12x::set_sun_fit(applied.middle, applied.outer);
    result
}

#[unsafe(naked)]
unsafe extern "win64" fn before_publish(_mode: u32) -> u8 {
    core::arch::naked_asm!("mov rdx, rsi", "lea r8, [rsp + 0xe8]", "jmp {}", sym publish);
}

unsafe extern "win64" fn publish(mode: u32, record: *mut u8, selector: *mut i32) -> u8 {
    // SAFETY: the retail mode predicate takes ECX and returns AL.
    let original =
        unsafe { std::mem::transmute::<usize, Disabled>(DISABLED.load(Ordering::Acquire)) };
    let disabled = original(mode);
    if AVAILABLE.load(Ordering::Acquire) && disabled == 0 {
        let fit = Fit {
            middle: FIT_ACTIVE.load(Ordering::Acquire),
            outer: DEEP.load(Ordering::Acquire),
        };
        let fast_lighting = PRESET.get().is_some_and(|preset| preset.fast_lighting);
        // SAFETY: the title owns the aligned record through the outer cutoff.
        unsafe { adjust(record, selector, fit, fast_lighting) };
    }
    disabled
}

// The title rejects small casters by squared projected size. Compensate
// each enlarged cascade independently and match distant detail to C2.
unsafe fn adjust(record: *mut u8, selector: *mut i32, fit: Fit, fast_lighting: bool) {
    // SAFETY: the mapped publication site supplies the record and selector.
    unsafe {
        if !matches!(*selector, 3 | 4) {
            return;
        }
        let inner = record.add(0x2EB0).cast::<f32>();
        let outer = record.add(0x2EB4).cast::<f32>();
        if fit.middle {
            let effective = 3.10 * (1. - TRIM);
            *inner /= effective * effective;
        }
        if fit.outer {
            let w2 = *record.add(0x2DAC).cast::<f32>();
            let w3 = *record.add(0x2DBC).cast::<f32>();
            if (*outer).is_finite() && *outer > 0. {
                *outer /= REACH * REACH;
                if w2 > 0. && w3 > w2 && w2.is_finite() && w3.is_finite() {
                    let target = *inner * (w3 / w2).powi(2);
                    if target > 0. && target < *outer {
                        *outer = target;
                    }
                }
            }
            *selector = 4;
        }
        if fast_lighting {
            let (before_inner, before_outer) = (*inner, *outer);
            if (*inner).is_finite() && *inner > 0. {
                *inner *= FAST_SHADOW_INNER_SCALE;
            }
            if (*outer).is_finite() && *outer > 0. {
                *outer *= FAST_SHADOW_OUTER_SCALE;
            }
            static LOGGED: std::sync::Once = std::sync::Once::new();
            LOGGED.call_once(|| {
                tracing::info!(
                    selector = *selector,
                    before_inner,
                    before_outer,
                    after_inner = *inner,
                    after_outer = *outer,
                    "fast_lighting: scaled distant sun-shadow caster cutoffs"
                );
            });
        }
    }
}

/// # Safety
/// The mapped retail image passed the hook table checks. No title thread is running.
pub(crate) unsafe fn place(base: usize, sites: Shadows, preset: Preset) -> Result<(), DetourError> {
    RESOLUTION.store(base + sites.fit.target(), Ordering::Release);
    DISABLED.store(base + sites.publish.target(), Ordering::Release);
    SIZE.store(base + sites.sizing[0].target(), Ordering::Release);
    LEVELS.store(base + sites.levels.target(), Ordering::Release);
    DEPTH.store(base + sites.depth.target(), Ordering::Release);
    NEXT.store(base + sites.restriction.target(), Ordering::Release);
    FLAGS.store(base + 0x84D_DF24, Ordering::Release);
    // SAFETY: the title is idle and the full hook table was checked. Until
    // all calls have been redirected, every shim forwards the original.
    unsafe {
        if preset.maps != SunMaps::Native {
            for site in sites.sizing {
                call_site(base + site.rva, site.bytes, size as *const () as usize)?;
            }
        }
        if preset.has_fit_hooks() {
            call_site(
                base + sites.depth.rva,
                sites.depth.bytes,
                before_depth as *const () as usize,
            )?;
            // The restriction writer runs inside the resolution getter, before
            // fit_planes. It must not depend on the previous frame's depth flag.
            if preset.long {
                call_site(
                    base + sites.restriction.rva,
                    sites.restriction.bytes,
                    after_count as *const () as usize,
                )?;
            }
            call_site(
                base + sites.fit.rva,
                sites.fit.bytes,
                before_fit as *const () as usize,
            )?;
        }
        call_site(
            base + sites.publish.rva,
            sites.publish.bytes,
            before_publish as *const () as usize,
        )?;
    }
    PRESET.set(preset).expect("sun shadows already installed");
    preset.configure_translation();
    AVAILABLE.store(true, Ordering::Release);
    Ok(())
}

pub(crate) unsafe fn small_light_occlusion(base: usize, size: usize) -> anyhow::Result<()> {
    const MESH: usize = 0x022_7afd;
    const BOX: usize = 0x022_90b3;
    const MESH_TEST: [u8; 13] = [0xc4, 0xe2, 0x79, 0x17, 0xc0, 0x0f, 0x95, 0xc0, 0xe9, 0x67, 0xfd, 0xff, 0xff];
    const BOX_TEST: [u8; 13] = [0xc4, 0xe2, 0x79, 0x17, 0xc0, 0x0f, 0x95, 0xc0, 0xe9, 0x79, 0xfd, 0xff, 0xff];
    for (at, expected) in [(MESH, MESH_TEST), (BOX, BOX_TEST)] {
        if at + expected.len() > size || unsafe { ((base + at) as *const [u8; 13]).read() } != expected {
            anyhow::bail!("Small light visibility: unexpected code at +{at:#x}");
        }
    }
    const SET_ZERO: u8 = 0x94;
    unsafe {
        pengvin_linux::mem::patch_reporting(base + MESH + 6, BOX - MESH + 1, |code| {
            code[0] = SET_ZERO;
            code[BOX - MESH] = SET_ZERO;
        })?;
    }
    tracing::info!("Small light visibility: mesh and box tests enabled");
    Ok(())
}

/// Whether `exe` is the executable that the title hooks its shadows on.
pub(crate) fn retail(exe: &std::path::Path) -> bool {
    let mut hasher = blake3::Hasher::new();
    std::fs::File::open(exe)
        .and_then(|file| hasher.update_reader(file).map(|_| ()))
        .is_ok_and(|()| hasher.finalize().to_hex().eq_ignore_ascii_case(pengvin_game::RETAIL_BLAKE3))
}

static FIND_PLANES: AtomicUsize = AtomicUsize::new(0);

/// The title leaves out what casts no shadow the camera sees, and with it shadows that fall on what a reflection shows.
/// This is what it has where it finds no planes to leave things out by.
unsafe extern "win64" fn find_no_planes(view: *mut [f32; 4], planes: *mut [[f32; 4]; 16], fit: *const [f32; 4]) -> u32 {
    /// Where a line along the sun meets a plane that is not there.
    const NEVER: f32 = -1.0e8;
    // SAFETY: the title's own call and arguments. Its function writes all of these fields of the view, and the planes.
    unsafe {
        let find: unsafe extern "win64" fn(*mut [f32; 4], *mut [[f32; 4]; 16], *const [f32; 4]) -> u32 =
            std::mem::transmute(FIND_PLANES.load(Ordering::Relaxed));
        find(view, planes, fit);
        *planes = [[0.0; 4]; 16];
        *view.add(13).cast() = [[0.0f32; 4]; 16];
        *view.add(29).cast::<u32>() = 0;
        *view.add(30).cast() = [[NEVER; 4]; 4];
    }
    0
}

/// # Safety
///
/// `base` is the verified retail title and nothing of it has run yet.
pub(crate) unsafe fn sharpen_reflected(base: usize) -> Result<(), DetourError> {
    FIND_PLANES.store(base + 0x543_2eb0, Ordering::Relaxed);
    // SAFETY: by the caller, and the call there is checked first.
    unsafe { call_site(base + 0x97_f733, &[0xe8, 0x78, 0x37, 0xab, 0x04], find_no_planes as *const () as usize)? };
    pengvin_shader::hit_sun::sharpen();
    Ok(())
}
