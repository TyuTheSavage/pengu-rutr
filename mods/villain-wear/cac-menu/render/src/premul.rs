//! Premultiplied alpha. The overlay blends with ONE / INV_SRC_ALPHA, so the texture must hold colour already
//! multiplied by alpha. The UI canvas is straight alpha; conversion is exact (rounded) and per pixel.

/// `dst = premultiply(src)`, both RGBA, equal length (a multiple of 4).
pub fn premultiply_copy(src: &[u8], dst: &mut [u8]) {
    assert_eq!(src.len(), dst.len());
    for (s, d) in src.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
        let a = s[3] as u32;
        if a == 255 {
            d.copy_from_slice(s);
        } else if a == 0 {
            d.copy_from_slice(&[0, 0, 0, 0]);
        } else {
            d[0] = ((s[0] as u32 * a + 127) / 255) as u8;
            d[1] = ((s[1] as u32 * a + 127) / 255) as u8;
            d[2] = ((s[2] as u32 * a + 127) / 255) as u8;
            d[3] = a as u8;
        }
    }
}
