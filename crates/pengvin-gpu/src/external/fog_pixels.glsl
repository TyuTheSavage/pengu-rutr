// The places of a pixel of the title's rays in the picture, in the order it numbers them.
const ivec2 PLACES[4] = ivec2[](ivec2(0, 0), ivec2(1, 0), ivec2(1, 1), ivec2(0, 1));

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Tiles { uint traced[]; };

// Whether the tile of 8 by 4 rays with ray `q` has rays of its own for all of its points.
bool traced(uvec2 tiles, ivec2 q, int across) {
    return Tiles(tiles).traced[(q.y >> 2) * ((across + 7) >> 3) + (q.x >> 3)] != 0;
}
