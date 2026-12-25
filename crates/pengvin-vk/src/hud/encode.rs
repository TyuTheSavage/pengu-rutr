//! The panel's sRGB pixels as the swapchain image's own.

use crate::vk::ffi::{
    VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_A2R10G10B10_UNORM_PACK32, VK_FORMAT_B8G8R8A8_SRGB,
    VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_UNORM, VkFormat,
};

/// A texel's four bytes for each sRGB colour: on an HDR10 picture ST 2084 with white at `hdr10_white` nits, on any
/// other (`None`) the colour as it is. `None` for a format the HUD is not drawn on.
pub(crate) fn encoder(format: VkFormat, hdr10_white: Option<f32>) -> Option<impl Fn([u8; 3]) -> u32 + Copy> {
    let texel: fn([u8; 3], f32) -> u32 = match (format, hdr10_white.is_some()) {
        (VK_FORMAT_B8G8R8A8_UNORM | VK_FORMAT_B8G8R8A8_SRGB, false) => |[r, g, b], _| u32::from_le_bytes([b, g, r, 255]),
        (VK_FORMAT_R8G8B8A8_UNORM | VK_FORMAT_R8G8B8A8_SRGB, false) => |[r, g, b], _| u32::from_le_bytes([r, g, b, 255]),
        (VK_FORMAT_A2B10G10R10_UNORM_PACK32, false) => |c, _| pack10(c.map(widen), false),
        (VK_FORMAT_A2R10G10B10_UNORM_PACK32, false) => |c, _| pack10(c.map(widen), true),
        (VK_FORMAT_A2B10G10R10_UNORM_PACK32, true) => |c, white| pack10(pq10(c, white), false),
        (VK_FORMAT_A2R10G10B10_UNORM_PACK32, true) => |c, white| pack10(pq10(c, white), true),
        _ => return None,
    };
    let white = hdr10_white.unwrap_or_default();
    Some(move |colour| texel(colour, white))
}

fn widen(c: u8) -> u32 {
    (u32::from(c) * 1023 + 127) / 255
}

fn pack10([r, g, b]: [u32; 3], blue_low: bool) -> u32 {
    let (low, high) = if blue_low { (b, r) } else { (r, b) };
    3 << 30 | high << 20 | g << 10 | low
}

/// sRGB (BT.709) to 10-bit ST 2084 with BT.2020 primaries, white at `white` nits.
pub(crate) fn pq10(c: [u8; 3], white: f32) -> [u32; 3] {
    pq(c.map(|v| f32::from(v) / 255.0), white).map(|e| (e * 1023.0).round() as u32)
}

/// An sRGB (BT.709) colour, 0 to 1, as ST 2084 code values (0 to 1) with BT.2020 primaries, white at `white` nits.
pub(crate) fn pq(c: [f32; 3], white: f32) -> [f32; 3] {
    let [r, g, b] = c.map(|v| {
        if v <= 0.040_45 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
    });
    [
        0.627_404 * r + 0.329_283 * g + 0.043_313 * b,
        0.069_097 * r + 0.919_540 * g + 0.011_362 * b,
        0.016_391 * r + 0.088_013 * g + 0.895_595 * b,
    ]
    .map(|linear| {
        let y = (linear * white / 10_000.0).powf(0.159_301_76);
        ((0.835_937_5 + 18.851_563 * y) / (1.0 + 18.687_5 * y)).powf(78.843_75)
    })
}

/// Premultiplied RGBA at `opacity`, times each pixel's own alpha where the canvas has one. On a panel that
/// tells its background apart (`Canvas::surface`), the background's share of a pixel is also times `background`.
pub(crate) fn plane_pixels(
    canvas: &super::paint::Canvas,
    opacity: u8,
    background: u8,
    alpha: Option<&[u8]>,
) -> Vec<[u8; 4]> {
    let scaled = |component: u8, by: u8| ((u16::from(component) * u16::from(by) + 127) / 255) as u8;
    let surface = canvas.surface.as_deref();
    canvas.pixels.iter().enumerate().map(|(at, &[r, g, b])| {
        let mut a = alpha.map_or(opacity, |alpha| scaled(alpha[at], opacity));
        if let Some(surface) = surface {
            // The drawn share stays, the background's share is cut by `background`.
            a = scaled(a, 255 - scaled(surface[at], 255 - background));
        }
        [scaled(r, a), scaled(g, a), scaled(b, a), a]
    }).collect()
}

/// The stretches of each row an `alpha` draws at least half of, for a copy onto the picture, which cannot
/// blend: the rest of the picture is left as it is.
pub(super) fn drawn_runs(alpha: &[u8], width: usize) -> Vec<super::Run> {
    let mut runs = Vec::new();
    for (y, row) in alpha.chunks_exact(width).enumerate() {
        let mut x = 0;
        while x < width {
            if row[x] < 128 {
                x += 1;
                continue;
            }
            let start = x;
            while x < width && row[x] >= 128 {
                x += 1;
            }
            runs.push(super::Run { x: start as u32, y: y as u32, width: (x - start) as u32 });
        }
    }
    runs
}
