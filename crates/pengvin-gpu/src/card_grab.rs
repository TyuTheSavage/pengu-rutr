use crate::d3d12x::backend::VkSemaphore;
use crate::vk::Plane;
use crate::vk::ffi::VkExtent2D;

fn crop_planes<'a>(planes: &[Plane<'a>], fw: u32, fh: u32, rect: [u32; 4]) -> Option<Vec<Plane<'a>>> {
    let [cx, cy, cw, ch] = rect;
    if fw == 0 || fh == 0 || cw == 0 || ch == 0 || cx.checked_add(cw)? > fw || cy.checked_add(ch)? > fh {
        return None;
    }
    if planes.iter().any(|p| p.placement.is_some_and(|pl| pl != [0.0, 0.0, 1.0, 1.0])) {
        return None;
    }
    let u0 = cx as f32 / fw as f32;
    let v0 = cy as f32 / fh as f32;
    let u1 = (cx + cw) as f32 / fw as f32;
    let v1 = (cy + ch) as f32 / fh as f32;
    let mut out = Vec::with_capacity(planes.len());
    for &p in planes {
        let pw = p.image.desc.width as i32;
        let ph = p.image.desc.height as i32;
        let [sx0, sy0, sx1, sy1] = p.source.unwrap_or([0, 0, pw, ph]);
        let sw = (sx1 - sx0) as f32;
        let sh = (sy1 - sy0) as f32;
        let nx0 = (sx0 + (sw * u0).round() as i32).clamp(0, pw);
        let ny0 = (sy0 + (sh * v0).round() as i32).clamp(0, ph);
        let nx1 = (sx0 + (sw * u1).round() as i32).clamp(0, pw);
        let ny1 = (sy0 + (sh * v1).round() as i32).clamp(0, ph);
        if nx1 <= nx0 || ny1 <= ny0 {
            return None;
        }
        out.push(Plane { source: Some([nx0, ny0, nx1, ny1]), placement: None, ..p });
    }
    Some(out)
}

/// Reads `request`'s texels of `planes` composed at the first plane's size, as `serve` reads the
/// whole frame.
pub(crate) fn sample(request: crate::frame::Samples, planes: &[Plane<'_>], waits: Option<&[(VkSemaphore, u64)]>) {
    let (Some(waits), Some(first)) = (waits, planes.first()) else {
        request.answer(None);
        return;
    };
    let extent = VkExtent2D { width: first.image.desc.width, height: first.image.desc.height };
    let mut request = request;
    let texels = std::mem::take(&mut request.texels);
    // Unanswered when the read fails or comes too late: dropping the request answers nothing.
    let done = Box::new(move |rgba: &[u8]| request.answer(Some(rgba)));
    if let Err(why) = crate::d3d12x::capture::read_texels(planes, extent, &texels, waits, done) {
        tracing::warn!(%why, "samples: frame not read");
    }
}

pub(crate) fn serve(
    request: crate::frame::Readback,
    planes: &[Plane<'_>],
    waits: Option<&[(VkSemaphore, u64)]>,
) {
    let reply = request.complete;
    let (Some(waits), Some(first)) = (waits, planes.first()) else {
        reply(0, 0, None, &[]);
        return;
    };
    let (fw, fh) = (first.image.desc.width, first.image.desc.height);
    let cropped = request.crop.and_then(|rect| crop_planes(planes, fw, fh, rect).map(|p| (rect, p)));
    let (planes, crop, width, height) = match &cropped {
        Some((rect, planes)) => (planes.as_slice(), Some(*rect), rect[2], rect[3]),
        None => (planes, None, fw, fh),
    };
    let complete = reply.clone();
    let done = Box::new(move |w, h, rgba: &[u8]| complete(w, h, crop, rgba));
    let extent = VkExtent2D { width, height };
    if let Err(why) = crate::d3d12x::capture::read_planes(planes, extent, waits, done) {
        tracing::warn!(%why, "card_grab: frame not read");
        reply(0, 0, None, &[]);
    }
}
