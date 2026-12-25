use std::io::Cursor;

use anyhow::{Result, ensure};
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits, Rgb, RgbImage};

pub(super) fn decode(bytes: &[u8]) -> Result<RgbImage> {
    let mut reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
    ensure!(
        matches!(reader.format(), Some(ImageFormat::Png | ImageFormat::Jpeg)),
        "Choose a PNG or JPEG image."
    );
    let mut limits = Limits::default();
    limits.max_image_width = Some(16384);
    limits.max_image_height = Some(16384);
    limits.max_alloc = Some(192 << 20);
    reader.limits(limits);
    let decoder = reader.into_decoder()?;
    let (w, h) = decoder.dimensions();
    ensure!(
        w != 0
            && h != 0
            && u64::from(w) * u64::from(h) <= 36_000_000
            && decoder.total_bytes() <= 192 << 20,
        "This image is too large to review."
    );
    let image = DynamicImage::from_decoder(decoder)?;
    if !image.color().has_alpha() {
        return Ok(image.into_rgb8());
    }
    let rgba = image.into_rgba8();
    Ok(RgbImage::from_fn(w, h, |x, y| {
        let [r, g, b, a] = rgba.get_pixel(x, y).0;
        Rgb([r, g, b].map(|v| ((u16::from(v) * u16::from(a) + 127) / 255) as u8))
    }))
}

pub(super) fn redact(mut image: RgbImage, covers: &[[f32; 4]], png: bool) -> Result<Vec<u8>> {
    let (width, height) = image.dimensions();
    for &[x, y, w, h] in covers {
        let left = (x * width as f32).floor() as u32;
        let top = (y * height as f32).floor() as u32;
        let right = (((x + w) * width as f32).ceil() as u32).min(width);
        let bottom = (((y + h) * height as f32).ceil() as u32).min(height);
        for row in top..bottom {
            for column in left..right {
                image.put_pixel(column, row, Rgb([0; 3]));
            }
        }
    }
    let mut bytes = Cursor::new(Vec::new());
    let format = if png {
        ImageFormat::Png
    } else {
        ImageFormat::Jpeg
    };
    DynamicImage::ImageRgb8(image).write_to(&mut bytes, format)?;
    Ok(bytes.into_inner())
}
