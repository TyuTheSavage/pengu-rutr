// The filter's picture may have any size from a third of the title's to all of it. One of its pixels then stands for those
// of the title's whose middles lie in it: up to four each way.
ivec2 firstOf(ivec2 p, ivec2 size, ivec2 full) {
    precise vec2 at = vec2(p) * (vec2(full) / vec2(size)) - 0.5;
    return ivec2(ceil(at));
}

ivec2 spanOf(ivec2 p, ivec2 size, ivec2 full) { return clamp(firstOf(p + 1, size, full) - firstOf(p, size, full), ivec2(1), ivec2(4)); }

// Which of them was picked, in the bits of its ray that hold it for a half size picture and the two after those.
uint placed(ivec2 at) {
    uvec2 bits = uvec2(at);
    return (bits.x & 1u | (bits.y & 1u) << 1 | (bits.x >> 1) << 2 | (bits.y >> 1) << 3) << 24;
}

// `NONE` reads as the last one.
ivec2 chosenOf(ivec2 p, uint ray, ivec2 size, ivec2 full) {
    ivec2 at = ivec2(ray >> 24 & 1u | (ray >> 26 & 1u) << 1, ray >> 25 & 1u | (ray >> 27 & 1u) << 1);
    return min(firstOf(p, size, full) + min(at, spanOf(p, size, full) - 1), full - 1);
}
