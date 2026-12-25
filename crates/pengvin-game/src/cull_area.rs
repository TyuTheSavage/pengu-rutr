//! The area in which the title draws nearby things at full detail keeps still while the camera
//! does: its far corners are found in double precision.
//!
//! What the title does (retail build, image offsets): each frame the build of its cull view
//! (+0xa1c600, from a view slot: its camera at `+0x40`, its projection at `+0x80`, its viewport
//! at `+0x200`, row-vector 4x4 matrices of f32) asks a function (+0x55ca220) for the points of the
//! viewport's four corners at depth 1 (out at the fifth argument) and depth 0 (out at the fourth),
//! and builds the area from them and the player's point (`+0xf0`). That function multiplies the
//! three matrices and inverts the product in f32, with reciprocal estimates. The projection's far
//! plane is some 10,000 units out with its near plane at 0.05, so the product is ill-conditioned:
//! at depth 1 the point's `w` is about 1e-4 before the divide, and its rounding moves each far
//! corner by a median of 200 units (up to 850) from one frame to the next with the camera still,
//! where the exact corners move by the camera's jitter alone (under 40). The title's test of which
//! nearby objects take their most detailed level reads that area, so with the corners swinging
//! nearby objects at the area's edge, flowers beside the player, drop out for single frames.
//!
//! So the build's eight calls of that function go to [`corner`]: the title's function, then the
//! far point worked out again from the same matrices in f64. The near point, the corners asked
//! for and the rest of the build are the title's.
//!
//! Before anything is written: the function's reads of the camera and projection, and each call.

use std::sync::OnceLock;

use crate::frame_rate::Patched;
use crate::resolution::{Site, matches};

/// The function's prologue and its loads of the camera and projection from the slot (`rcx`).
const CORNER_FN: Site = Site {
    at: 0x55c_a220,
    what: "the cull view's corner function",
    bytes: &[
        0x48, 0x81, 0xec, 0x88, 0x00, 0x00, 0x00, 0xc5, 0x78, 0x29, 0x6c, 0x24, 0x70, 0xc5, 0x78, 0x29, 0x64, 0x24,
        0x60, 0xc5, 0x78, 0x29, 0x5c, 0x24, 0x50, 0xc5, 0x78, 0x29, 0x54, 0x24, 0x40, 0xc5, 0x78, 0x29, 0x4c, 0x24,
        0x30, 0xc5, 0x78, 0x29, 0x44, 0x24, 0x20, 0xc5, 0xf8, 0x29, 0x7c, 0x24, 0x10, 0xc5, 0xf8, 0x29, 0x34, 0x24,
        0xc5, 0xf8, 0x28, 0xa9, 0x90, 0x00, 0x00, 0x00, 0xc4, 0xe2, 0x79, 0x18, 0x41, 0x44, 0xc5, 0x78, 0x28, 0x81,
        0xb0, 0x00, 0x00, 0x00, 0xc4, 0x62, 0x79, 0x18, 0x49, 0x4c, 0xc5, 0xf8, 0x28, 0xb1, 0x80, 0x00, 0x00, 0x00,
        0xc4, 0xe2, 0x79, 0x18, 0x59, 0x40, 0xc5, 0xf8, 0x28, 0xb9, 0xa0, 0x00, 0x00, 0x00,
    ],
};

/// The cull view build's calls of the function: four for the area of five points, four for the
/// one of eight.
const CALLS: [(usize, [u8; 5]); 8] = [
    (0xa1_c6c9, [0xe8, 0x52, 0xdb, 0xba, 0x04]),
    (0xa1_c6e6, [0xe8, 0x35, 0xdb, 0xba, 0x04]),
    (0xa1_c703, [0xe8, 0x18, 0xdb, 0xba, 0x04]),
    (0xa1_c720, [0xe8, 0xfb, 0xda, 0xba, 0x04]),
    (0xa1_c8ab, [0xe8, 0x70, 0xd9, 0xba, 0x04]),
    (0xa1_c8cd, [0xe8, 0x4e, 0xd9, 0xba, 0x04]),
    (0xa1_c8ef, [0xe8, 0x2c, 0xd9, 0xba, 0x04]),
    (0xa1_c914, [0xe8, 0x07, 0xd9, 0xba, 0x04]),
];

/// Where the slot keeps its camera, projection and viewport.
const CAMERA: usize = 0x40;
const PROJECTION: usize = 0x80;
const VIEWPORT: usize = 0x200;

/// (the slot, the corner's x and y in the viewport, the point at depth 0, the point at depth 1).
type Corner = unsafe extern "win64" fn(*const u8, f32, f32, *mut [f32; 4], *mut [f32; 4]);

/// The image's base, set before the calls are patched.
static BASE: OnceLock<usize> = OnceLock::new();

type Matrix = [[f64; 4]; 4];

fn widened(m: &[f32; 16]) -> Matrix {
    std::array::from_fn(|r| std::array::from_fn(|c| f64::from(m[r * 4 + c])))
}

fn product(a: &Matrix, b: &Matrix) -> Matrix {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..4).map(|k| a[r][k] * b[k][c]).sum()))
}

/// Gauss-Jordan with partial pivoting; `None` for a matrix with no inverse.
fn inverse(m: &Matrix) -> Option<Matrix> {
    let mut a = *m;
    let mut inv: Matrix = std::array::from_fn(|r| std::array::from_fn(|c| if r == c { 1.0 } else { 0.0 }));
    for col in 0..4 {
        let pivot = (col..4).max_by(|&x, &y| a[x][col].abs().total_cmp(&a[y][col].abs()))?;
        a.swap(pivot, col);
        inv.swap(pivot, col);
        let d = a[col][col];
        if d == 0.0 || !d.is_finite() {
            return None;
        }
        for c in 0..4 {
            a[col][c] /= d;
            inv[col][c] /= d;
        }
        for r in (0..4).filter(|&r| r != col) {
            let k = a[r][col];
            for c in 0..4 {
                a[r][c] -= k * a[col][c];
                inv[r][c] -= k * inv[col][c];
            }
        }
    }
    Some(inv)
}

/// The world point that the camera, projection and viewport put at `(x, y)` in the viewport at
/// depth 1, as the title's function gives it (`w` 1), worked out in f64.
fn far_point(camera: &[f32; 16], projection: &[f32; 16], viewport: &[f32; 16], x: f32, y: f32) -> Option<[f32; 4]> {
    let to_viewport = product(&product(&widened(camera), &widened(projection)), &widened(viewport));
    let from_viewport = inverse(&to_viewport)?;
    let at = [f64::from(x), f64::from(y), 1.0, 1.0];
    let h: [f64; 4] = std::array::from_fn(|c| (0..4).map(|k| at[k] * from_viewport[k][c]).sum());
    if h[3] == 0.0 || !h.iter().all(|v| v.is_finite()) {
        return None;
    }
    Some([(h[0] / h[3]) as f32, (h[1] / h[3]) as f32, (h[2] / h[3]) as f32, 1.0])
}

/// The build's call of the corner function.
unsafe extern "win64" fn corner(slot: *const u8, x: f32, y: f32, near: *mut [f32; 4], far: *mut [f32; 4]) {
    let Some(&base) = BASE.get() else {
        return;
    };
    // SAFETY: the title's function, with the arguments its caller gave.
    let title = unsafe { std::mem::transmute::<usize, Corner>(base + CORNER_FN.at) };
    // SAFETY: as above.
    unsafe { title(slot, x, y, near, far) };
    // SAFETY: the slot the function just read its matrices from.
    let matrix = |at: usize| unsafe { std::ptr::read_unaligned(slot.add(at).cast::<[f32; 16]>()) };
    if let Some(point) = far_point(&matrix(CAMERA), &matrix(PROJECTION), &matrix(VIEWPORT), x, y) {
        // SAFETY: the point the title's function just wrote.
        unsafe { std::ptr::write_unaligned(far, point) };
    }
}

/// Points the cull view build's calls at [`corner`], or leaves them all when the title's bytes
/// differ.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped for the process and no thread runs its code
/// yet.
pub unsafe fn apply(base: usize, size: usize) {
    let calls_differ = CALLS.iter().any(|&(at, call)| {
        // SAFETY: inside the mapped image (checked first).
        at + call.len() > size || unsafe { std::slice::from_raw_parts((base + at) as *const u8, call.len()) } != call
    });
    // SAFETY: the caller's.
    if calls_differ || unsafe { matches(base, size, &CORNER_FN) } != Patched::Done {
        tracing::warn!("cull area: far corners left to the title, its bytes are not the ones expected (another build?)");
        return;
    }
    BASE.get_or_init(|| base);
    for (at, call) in CALLS {
        // SAFETY: a direct call whose bytes were compared above; `corner` has the function's
        // arguments; nothing runs yet.
        if let Err(error) = unsafe { pengvin_loader::detour::call_site(base + at, &call, corner as *const () as usize) } {
            tracing::warn!(%error, at = %format_args!("+{at:#x}"), "cull area: a far corner left to the title");
            return;
        }
    }
    tracing::info!("cull area: far corners in double precision");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A camera at `c` turned a quarter turn about z (world x is its y, world y its -x), with the
    /// title's projection (no jitter) and its 416x240 cull viewport.
    fn title_like(c: [f32; 3]) -> ([f32; 16], [f32; 16], [f32; 16]) {
        let camera = [
            0.0, 1.0, 0.0, 0.0, //
            -1.0, 0.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            c[1], -c[0], -c[2], 1.0,
        ];
        let projection = [
            1.218_750_1, 0.0, 0.0, 0.0, //
            0.0, 2.166_667, 0.0, 0.0, //
            0.0, 0.0, -1.000_005, -1.0, //
            0.0, 0.0, -0.050_000_25, 0.0,
        ];
        let viewport = [
            208.0, 0.0, 0.0, 0.0, //
            0.0, -120.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            208.0, 120.0, 0.0, 1.0,
        ];
        (camera, projection, viewport)
    }

    #[test]
    fn far_corners_lie_on_the_far_plane_through_the_viewport_corners() {
        let c = [-3805.496_f32, -6096.4756, 2592.5566];
        let (camera, projection, viewport) = title_like(c);
        let p = |i: usize| f64::from(projection[i]);
        // Depth 1: (z p10 + p14) / (z p11) = 1, so the far plane is at z = p14 / (p11 - p10).
        let z = p(14) / (p(11) - p(10));
        let cases = [("top left", 0.0, 0.0, -1.0, 1.0), ("top right", 416.0, 0.0, 1.0, 1.0), ("bottom right", 416.0, 240.0, 1.0, -1.0), ("bottom left", 0.0, 240.0, -1.0, -1.0)];
        for (name, x, y, ndc_x, ndc_y) in cases {
            let seen = [ndc_x * -z / p(0), ndc_y * -z / p(5), z];
            let want = [f64::from(c[0]) + seen[1], f64::from(c[1]) - seen[0], f64::from(c[2]) + seen[2]];
            let got = far_point(&camera, &projection, &viewport, x, y).expect("an invertible view");
            for k in 0..3 {
                assert!((f64::from(got[k]) - want[k]).abs() < 0.01, "case {name}: {got:?} against {want:?}");
            }
            assert_eq!(got[3], 1.0, "case {name}");
        }
    }
}
