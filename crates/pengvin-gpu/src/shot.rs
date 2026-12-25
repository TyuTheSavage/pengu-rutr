//! A shot: the planes of the frame shown when it was asked, composed as presented and written as a PNG. A
//! scene asks for its named shots and the title for its own screenshots (photo mode). Whoever asked goes on
//! only once the file is written (or it is lost), so nothing runs before the picture exists.

use std::path::Path;

use crate::frame::Capture;

use crate::d3d12x::backend::VkSemaphore;
use crate::vk::Plane;
use crate::vk::ffi::VkExtent2D;

pub(crate) fn take(request: Capture, planes: &[Plane<'_>], waits: Option<&[(VkSemaphore, u64)]>) {
    let Capture { turn, path, complete } = request;
    let Some(waits) = waits else {
        complete(turn, Err("the frame was not submitted".into()));
        return;
    };
    // The title's first plane is its picture; the others (its interface) are laid over it.
    let Some(first) = planes.first() else {
        complete(turn, Err("no plane shown".into()));
        return;
    };
    let extent = VkExtent2D { width: first.image.desc.width, height: first.image.desc.height };
    let done = Box::new(move |width: u32, height: u32, rgba: &[u8]| {
        let written = write(&path, width, height, rgba).map(|()| path.clone()).map_err(|error| format!("{}: {error}", path.display()));
        match &written {
            Ok(path) => tracing::info!(path = %path.display(), width, height, "shot: written"),
            Err(why) => tracing::warn!(%why, "shot: not written"),
        }
        complete(turn, written);
    });
    if let Err(why) = crate::d3d12x::capture::read_planes(planes, extent, waits, done) {
        complete(turn, Err(format!("the frame was not read: {why}")));
    }
}

/// Written beside and moved over, so a reader never sees half a picture.
fn write(path: &Path, width: u32, height: u32, rgba: &[u8]) -> std::io::Result<()> {
    if let Some(folder) = path.parent() {
        std::fs::create_dir_all(folder)?;
    }
    let partial = path.with_extension("png.partial");
    let moved = std::fs::write(&partial, png(width, height, rgba)).and_then(|()| std::fs::rename(&partial, path));
    if moved.is_err() {
        let _ = std::fs::remove_file(&partial);
    }
    moved
}

/// An 8-bit RGB PNG of `width` by `height` RGBA pixels, rows top down; the alpha is dropped.
pub(crate) fn png(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    use libdeflater::{CompressionLvl, Compressor, crc32};

    fn chunk(output: &mut Vec<u8>, kind: &[u8; 4], bytes: &[u8]) {
        output.extend((bytes.len() as u32).to_be_bytes());
        let start = output.len();
        output.extend(kind);
        output.extend(bytes);
        output.extend(crc32(&output[start..]).to_be_bytes());
    }

    let mut output = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::with_capacity(13);
    header.extend(width.to_be_bytes());
    header.extend(height.to_be_bytes());
    header.extend([8, 2, 0, 0, 0]);
    chunk(&mut output, b"IHDR", &header);
    let row = width as usize * 4;
    let mut raw = Vec::with_capacity((width as usize * 3 + 1) * height as usize);
    for pixels in rgba.chunks_exact(row.max(1)).take(height as usize) {
        raw.push(0);
        for pixel in pixels.as_chunks::<4>().0 {
            raw.extend(&pixel[..3]);
        }
    }
    let mut compressor = Compressor::new(CompressionLvl::default());
    let mut compressed = vec![0; compressor.zlib_compress_bound(raw.len())];
    let length = compressor.zlib_compress(&raw, &mut compressed).expect("a buffer of the compressor's own bound");
    chunk(&mut output, b"IDAT", &compressed[..length]);
    chunk(&mut output, b"IEND", &[]);
    output
}
