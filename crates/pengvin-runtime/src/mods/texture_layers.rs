//! ABI v1.3 `texture_layers` table.

use pengvin_gpu::d3d12x::texture_layers as layers;

use pengvin_mod::layers::TextureLayer;

/// The largest side of a layer.
const MAX_SIDE: u32 = 4096;
const MAX_BOXES: u32 = 8192;

pub(super) unsafe extern "C" fn set_ffi(ctx: usize, layer: *const TextureLayer) -> bool {
    // SAFETY: `ctx` is the pinned `ModContext` this table was built for.
    let Some(_) = (unsafe { super::graphics_ctx(ctx) }) else {
        return false;
    };
    // SAFETY: forwarded under the FFI caller's contract.
    let Some((width, height, rgba, boxes)) = (unsafe { read_layer(layer) }) else {
        return false;
    };
    layers::set(ctx, width, height, rgba, boxes)
}

pub(super) unsafe extern "C" fn clear_ffi(ctx: usize, width: u32, height: u32) -> bool {
    // SAFETY: as in `set_ffi`.
    unsafe { super::graphics_ctx(ctx) }.is_some_and(|_| layers::clear(ctx, width, height))
}

pub(super) unsafe extern "C" fn laid_ffi(ctx: usize, width: u32, height: u32) -> u64 {
    // SAFETY: as in `set_ffi`.
    unsafe { super::graphics_ctx(ctx) }.map_or(0, |_| layers::laid(ctx, width, height))
}

type Read = (u32, u32, Vec<u8>, Vec<[u32; 4]>);

/// The mod's layer, if its sizes hold together; no boxes are one of the whole picture.
///
/// # Safety
/// `layer` is null or names `size` readable bytes, and its pointers as many items as it says.
unsafe fn read_layer(layer: *const TextureLayer) -> Option<Read> {
    if layer.is_null() || !layer.is_aligned() {
        return None;
    }
    // SAFETY: only the size is read before it is known to cover the rest.
    if (unsafe { (&raw const (*layer).size).read() } as usize) < size_of::<TextureLayer>() {
        return None;
    }
    // SAFETY: as above.
    let l = unsafe { layer.read() };
    let sides = 1..=MAX_SIDE;
    if !sides.contains(&l.width)
        || !sides.contains(&l.height)
        || l.rgba.is_null()
        || l.rgba_len != l.width as usize * l.height as usize * 4
        || l.box_count > MAX_BOXES
    {
        return None;
    }
    let boxes = if l.box_count == 0 {
        vec![[0, 0, l.width, l.height]]
    } else {
        if l.boxes.is_null() || !l.boxes.is_aligned() {
            return None;
        }
        // SAFETY: by contract.
        unsafe { std::slice::from_raw_parts(l.boxes, l.box_count as usize) }.to_vec()
    };
    let fits = |&[left, top, right, bottom]: &[u32; 4]| left < right && top < bottom && right <= l.width && bottom <= l.height;
    if !boxes.iter().all(fits) {
        return None;
    }
    // SAFETY: by contract.
    let rgba = unsafe { std::slice::from_raw_parts(l.rgba, l.rgba_len) }.to_vec();
    Some((l.width, l.height, rgba, boxes))
}
