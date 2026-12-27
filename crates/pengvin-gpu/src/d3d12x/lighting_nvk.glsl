// What the irradiance cache's and the primary probes' shading read and write by, on NVK.
#include "nvk.glsl"

#define TSharp uint
#define Cell uvec3
#define Cb Constants

struct Picked {
    uint image;
};

// Records that start on 16 bytes, and on 8.
struct Rows {
    Bytes bytes;
};

struct Pairs {
    Bytes bytes;
};

layout(constant_id = 0) const uint S_CLAMP_LIN_14 = 0u;
layout(constant_id = 1) const uint S_CLAMP_LIN_18 = 0u;
layout(constant_id = 2) const uint S_BORDER_LIN_18 = 0u;
layout(constant_id = 3) const uint S_WRAP_LIN_14 = 0u;
layout(constant_id = 4) const uint S_WRAP_LIN_18 = 0u;
layout(constant_id = 5) const uint S_CMP_CLAMP_18 = 0u;
layout(constant_id = 6) const uint S_CLAMP_POINT_14 = 0u;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer Tally {
    uint v[];
};

#define table_vsharp(slot, off) tableRow(root.p[slot], off)
#define table_cb(slot, off) constantsOf(tableRow(root.p[slot], off))
#define table_cell(slot, off) tableTexels(root.p[slot], off)
#define table_rows(slot, off) Rows(bytesOf(tableRow(root.p[slot], off), 16u))
#define table_pairs(slot, off) Pairs(bytesOf(tableRow(root.p[slot], off), 8u))
#define table_tsharp(slot, off) tableImage(root.p[slot], off)
#define bindless_tsharp(idx) Picked(heapImage(root.p[6], idx))
#define struct_to_raw(d) d

uint sbuf_u1(uvec4 d, uint off) { return load1(bytesOf(d, 4u), off, 0u); }
uvec2 sbuf_u2(uvec4 d, uint off) { return load2(bytesOf(d, 4u), off, 0u, 4u); }
uvec3 sbuf_u3(uvec4 d, uint off) { return load3(bytesOf(d, 4u), off, 0u, 4u); }
uvec4 sbuf_u4(uvec4 d, uint off) { return load4(bytesOf(d, 4u), off, 0u, 4u); }
uint sbuf_u1(Constants d, uint off) { return constant1(d, off); }
uvec2 sbuf_u2(Constants d, uint off) { return constant2(d, off); }
uvec4 sbuf_u4(Constants d, uint off) { return constant4(d, off); }
uint sbuf_u1(Rows d, uint off) { return load1(d.bytes, off, 0u); }
uint sbuf_u1(Pairs d, uint off) { return load1(d.bytes, off, 0u); }
uvec2 sbuf_u2(Pairs d, uint off) { return load2(d.bytes, off, 0u, 8u); }

#define sbuf_f1(d, off) uintBitsToFloat(sbuf_u1(d, off))
#define sbuf_f2(d, off) uintBitsToFloat(sbuf_u2(d, off))
#define sbuf_f4(d, off) uintBitsToFloat(sbuf_u4(d, off))
#define buf_u1 sbuf_u1
#define buf_u2 sbuf_u2
#define buf_u3 sbuf_u3
#define buf_u4 sbuf_u4

uvec4 row_u4(Rows d, uint at, uint k) { return load4(d.bytes, at + k, 0u, 16u); }
uvec4 row_u4(Constants d, uint at, uint k) { return constant4(d, at + k); }
uvec2 row_u2(Rows d, uint at, uint k) { return load2(d.bytes, at + k, 0u, 8u); }
uvec4 half_row_u4(Rows d, uint at, uint k) { return uvec4(row_u2(d, at, k), row_u2(d, at, k + 8u)); }
uvec4 pair_u4(Pairs d, uint at, uint k) { return uvec4(load2(d.bytes, at + k, 0u, 8u), load2(d.bytes, at + k + 8u, 0u, 8u)); }
uvec2 pair_u2(Pairs d, uint at, uint k) { return load2(d.bytes, at + k, 0u, 8u); }
#define row_f4(d, at, k) uintBitsToFloat(row_u4(d, at, k))
#define pair_f4(d, at, k) uintBitsToFloat(pair_u4(d, at, k))
#define cell_u4(d, at, k) sbuf_u4(d, (at) + (k))
#define head_u2(d, at) sbuf_u2(d, at)
#define head_u2b(d, at) sbuf_u2(d, at)
#define plane_f4(d, at, i) row_f4(d, at, 0xa0u + ((i) << 5))
#define light_colour(d, i) row_f4(d, (i) << 4, 0u)
#define next_f4(d, at, k, c) sbuf_f4(d, at)
#define rec_u1(d, at, k) sbuf_u1(d, (at) + (k))
#define rec_u2(d, at, k) uvec2(rec_u1(d, at, k), rec_u1(d, at, (k) + 4u))
#define rec_u3(d, at, k) row_u4(d, at, k).xyz
#define rec_u4(d, at, k) row_u4(d, at, k)

uint fmt_u1(uvec3 d, uint idx) { return texelU(d, idx).x; }
uint fmt_u1(uvec4 d, uint idx) { return load1(bytesOf(d, 4u), idx * 4u, 0u); }
uvec2 fmt_u2(uvec3 d, uint idx) { return texelU(d, idx).xy; }
float fmt_f1(uvec3 d, uint idx) { return texelF(d, idx).x; }
vec3 fmt_f3(uvec3 d, uint idx) { return texelF(d, idx).xyz; }
#define fmt_store(d, idx, value) writeTexel(d, idx, value)
#define probeHeight(d, idx) fmt_u1(d, idx)
#define LOG2(x) log2(x)
#define storeScore(d, idx, v) writeTexel(d, idx, uvec4(v))

uint addRecord(uvec4 d, uint idx, uint count) {
    uint64_t at = packUint2x32(uvec2(d.x & ~3u, titleHigh(d.y))) + uint64_t(idx * 4u);
    return idx < d.z ? atomicAdd(Tally(at).v[0], count) : 0u;
}

uvec2 visibilityRecord(uvec3 d, uint at) {
    uint b0 = fmt_u1(d, at + 0u);
    uint b1 = fmt_u1(d, at + 1u);
    uint b2 = fmt_u1(d, at + 2u);
    uint b3 = fmt_u1(d, at + 3u);
    uint b4 = fmt_u1(d, at + 4u);
    uint b5 = fmt_u1(d, at + 5u);
    return uvec2((b3 << 24) | (b2 << 16) | (b1 << 8) | b0, (b5 << 8) | b4);
}

vec4 sample2D_lz(uint t, uint s, vec2 uv) { return imageAt2(DIM_2D | AT_BASE, PLACED, t, s, uv); }
vec4 sample2D_lz(Picked t, uint s, vec2 uv) { return imageAt2(DIM_2D | AT_BASE, PICKED, t.image, s, uv); }
vec4 sample2D_l(uint t, uint s, vec2 uv, float lod) { return imageAt3(DIM_2D | AT_LEVEL, PLACED, t, s, vec3(uv, lod)); }
vec4 sample2D_l(Picked t, uint s, vec2 uv, float lod) { return imageAt3(DIM_2D | AT_LEVEL, PICKED, t.image, s, vec3(uv, lod)); }
vec4 sample2D_normal(uint t, uint s, vec2 uv) { return imageAt2(DIM_2D, PLACED, t, s, uv); }
float sample2D_c_lz(uint t, uint s, vec2 uv, float than) { return compareAt2(DIM_2D | AT_BASE, PLACED, t, s, uv, than); }
float sample2D_c_lz(Picked t, uint s, vec2 uv, float than) { return compareAt2(DIM_2D | AT_BASE, PICKED, t.image, s, uv, than); }
float sample2DArr_c_lz(uint t, uint s, vec3 at, float than) { return compareAt3(DIM_2D_ARRAY | AT_BASE, PLACED, t, s, at, than); }
float sample2DArr_c_lz(Picked t, uint s, vec3 at, float than) { return compareAt3(DIM_2D_ARRAY | AT_BASE, PICKED, t.image, s, at, than); }
vec4 sample2DArr_lz(uint t, uint s, vec3 at) { return imageAt3(DIM_2D_ARRAY | AT_BASE, PLACED, t, s, at); }
vec4 sample1D_lz(uint t, uint s, float u) { return sample1(DIM_1D | AT_BASE, t, s, u); }
vec4 gather4_2D_lz(uint t, uint s, vec2 uv) { return imageAt2(DIM_2D | AT_BASE | GATHER, PLACED, t, s, uv); }

// A cube takes the direction itself.
#define cube_at(direction) direction
vec4 sampleCube_lz(uint t, uint s, vec3 at) { return imageAt3(DIM_CUBE | AT_BASE, PLACED, t, s, at); }
vec4 sampleCube_lz(Picked t, uint s, vec3 at) { return imageAt3(DIM_CUBE | AT_BASE, PICKED, t.image, s, at); }
vec4 sampleCube_l(uint t, uint s, vec3 at, float lod) { return imageAt4(DIM_CUBE | AT_LEVEL, PLACED, t, s, vec4(at, lod)); }
vec4 sampleCube_l(Picked t, uint s, vec3 at, float lod) { return imageAt4(DIM_CUBE | AT_LEVEL, PICKED, t.image, s, vec4(at, lod)); }

vec4 fetchPlane(uint t, ivec2 pos) { return fetch2F(t, pos); }
uint fetchVolume(uint t, ivec3 pos) { return fetch3U(t, pos).x; }
void storePlane(uint t, ivec2 pos, vec4 v) { write2F(t, pos, v); }
void storeWords(uint t, ivec2 pos, uvec4 v) { write2U(t, pos, v); }

// Each lane goes through its own lights and volumes.
#define EACH_LIGHT(w, bit, first, mask, words, at)                         \
    COMPACT for (uint w = 0u; w < 8u; w++) {                               \
        uint bits = 0u;                                                    \
        if (w == 0u) {                                                     \
            bits = first;                                                  \
        } else if (bitfieldExtract(mask, int(w - 1u), 1) != 0u) {          \
            bits = fmt_u1(words, at + w);                                  \
        }                                                                  \
        COMPACT while (bits != 0u) {                                       \
            uint bit = uint(findLSB(bits));                                \
            bits &= bits - 1u;
#define EACH_LIGHT_END }}
#define EACH_VOLUME(bit, mask)                                             \
    uint own_mask = mask;                                                  \
    COMPACT while (own_mask != 0u) {                                       \
        uint bit = uint(findLSB(own_mask));                                \
        own_mask &= own_mask - 1u;
#define EACH_VOLUME_END }
