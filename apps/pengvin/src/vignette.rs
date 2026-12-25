use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use pengvin_game::hooks::{AimVignette, Vignette};
use pengvin_loader::detour::{DetourError, call_site};

const REQUESTS: usize = 4;
const FIRST_REQUEST: usize = 0x10;
const REQUEST: usize = 0x40;
const ENABLED: usize = 0x18;
const STRENGTH: usize = 0x30;

struct Placed {
    base: usize,
    effect: Vignette,
}

static PLACED: OnceLock<Placed> = OnceLock::new();
static DRAWN: AtomicBool = AtomicBool::new(true);

pub fn enabled() -> bool {
    DRAWN.load(Ordering::Relaxed)
}

pub fn set(drawn: bool) {
    DRAWN.store(drawn, Ordering::Release);
    spotmeter::follow(drawn);
}

struct Values {
    intensity: f32,
    colours: [[f32; 9]; 2],
    factors: [[f32; 6]; 2],
    requests: [[(u64, f32); REQUESTS]; 2],
}

impl Values {
    unsafe fn swap(&mut self, placed: &Placed) {
        let effect = &placed.effect;
        let values = (placed.base + effect.values) as *mut f32;
        unsafe {
            std::ptr::swap(values.add(effect.intensity), &mut self.intensity);
            for (first, block) in effect.gradient_colours.into_iter().zip(&mut self.colours) {
                std::ptr::swap(values.add(first).cast(), block);
            }
            for (first, block) in effect.gradient_factors.into_iter().zip(&mut self.factors) {
                std::ptr::swap(values.add(first).cast(), block);
            }
            for (rva, requests) in effect.requested.into_iter().zip(&mut self.requests) {
                swap_requests((placed.base + rva) as *mut u8, requests);
            }
        }
    }
}

unsafe fn swap_requests(table: *mut u8, with: &mut [(u64, f32); REQUESTS]) {
    for (at, (enabled, strength)) in with.iter_mut().enumerate() {
        unsafe {
            let request = table.add(FIRST_REQUEST + at * REQUEST);
            let was = (
                request.add(ENABLED).cast::<u64>().read_unaligned(),
                request.add(STRENGTH).cast::<f32>().read_unaligned(),
            );
            request.add(ENABLED).cast::<u64>().write_unaligned(*enabled);
            request
                .add(STRENGTH)
                .cast::<f32>()
                .write_unaligned(*strength);
            (*enabled, *strength) = was;
        }
    }
}

extern "win64" fn build() {
    let Some(placed) = PLACED.get() else { return };
    let target = placed.base + placed.effect.build_call.target();
    let build = unsafe { std::mem::transmute::<usize, extern "win64" fn()>(target) };
    if enabled() {
        return build();
    }
    let mut kept = Values {
        intensity: 0.0,
        colours: [[1.0; 9]; 2],
        factors: [[1.0; 6]; 2],
        requests: [[(0, 0.0); REQUESTS]; 2],
    };
    unsafe { kept.swap(placed) };
    build();
    unsafe { kept.swap(placed) };
}

pub unsafe fn place(base: usize, effect: Vignette) -> Result<(), DetourError> {
    let site = effect.build_call;
    PLACED.get_or_init(|| Placed { base, effect });
    unsafe { call_site(base + site.rva, site.bytes, build as *const () as usize) }
}

/// The darker edges the title's exposure spotmeter adds while aiming or moving fast, which the
/// vignette's own values do not reach: left out with the vignette (`jne rel8` -> `jmp rel8` on
/// both guards), put back with it.
pub mod spotmeter {
    use super::*;

    struct Placed {
        base: usize,
        guards: AimVignette,
    }

    static PLACED: OnceLock<Placed> = OnceLock::new();
    /// Whether the guards hold the title's own `jne`; held while they are written, so a toggle
    /// from the menu and one at startup never interleave.
    static DRAWN: Mutex<bool> = Mutex::new(true);

    /// Rewrites both opcodes or neither: the first goes back when the second cannot be written.
    pub(crate) fn rewrite(
        jumps: [usize; 2],
        drawn: bool,
        mut patch: impl FnMut(usize, u8, u8) -> Result<(), String>,
    ) -> Result<(), String> {
        let (from, to) = if drawn {
            (AimVignette::JMP, AimVignette::JNE)
        } else {
            (AimVignette::JNE, AimVignette::JMP)
        };
        let [aiming, fast] = jumps;
        patch(aiming, from, to)?;
        if let Err(why) = patch(fast, from, to) {
            if let Err(back) = patch(aiming, to, from) {
                tracing::error!(%back, "aim and speed vignette: the aiming guard could not be put back");
            }
            return Err(why);
        }
        Ok(())
    }

    fn apply(placed: &Placed, drawn: bool) -> Result<(), String> {
        let mut state = DRAWN.lock().unwrap_or_else(|e| e.into_inner());
        if *state == drawn {
            return Ok(());
        }
        let jumps = placed.guards.jumps().map(|rva| placed.base + rva);
        rewrite(jumps, drawn, |at, from, to| {
            // SAFETY: one opcode byte of a two-byte branch whose guard `place` compared in full;
            // both values are whole `rel8` branches of the same length and displacement, so a
            // thread running the spotmeter sees one or the other. `patch` keeps the page
            // executable while it is writable and compares the byte before writing.
            unsafe { pengvin_loader::detour::patch(at, &[from], &[to]) }.map_err(|e| e.to_string())
        })?;
        *state = drawn;
        Ok(())
    }

    /// Follows the vignette; nothing before [`place`].
    pub fn follow(drawn: bool) {
        let Some(placed) = PLACED.get() else { return };
        match apply(placed, drawn) {
            Ok(()) => tracing::debug!(drawn, "aim and speed vignette"),
            Err(why) => tracing::warn!(%why, drawn, "aim and speed vignette left as it was"),
        }
    }

    /// # Safety
    /// The retail image at `base` passed the hook table checks, which include both guards.
    pub unsafe fn place(base: usize, guards: AimVignette) -> Result<(), String> {
        for (rva, expected) in [guards.aiming, guards.fast] {
            // SAFETY: inside the mapped image, by contract.
            let found = unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) };
            if found != expected {
                return Err(format!("title+{rva:#x} is {found:02x?}, not {expected:02x?}"));
            }
        }
        PLACED.set(Placed { base, guards }).map_err(|_| "placed twice".to_owned())?;
        follow(super::enabled());
        Ok(())
    }

    pub fn drawn() -> bool {
        *DRAWN.lock().unwrap_or_else(|e| e.into_inner())
    }
}
