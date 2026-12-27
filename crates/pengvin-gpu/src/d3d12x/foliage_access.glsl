#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_spirv_intrinsics : require

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Word { uint v; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer OutTriangle { uvec3 v; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer OutRow { vec4 v; };

layout(buffer_reference, std430, buffer_reference_align = 4) buffer OutWord { uint v; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer OutWords { uvec2 v; };

uint wordAt(uint64_t at) { return Word(at).v; }
uint addAt(uint64_t at, uint n) { return atomicAdd(OutWord(at).v, n); }
void mostAt(uint64_t at, uint n) { atomicMax(OutWord(at).v, n); }

spirv_instruction(set = "RADV.alu", id = 1) float sine(float turns);
spirv_instruction(set = "RADV.alu", id = 2) float cosine(float turns);

#ifdef PENGVIN_NVK
#include "nvk.glsl"

#define Image uint
#define Sampler uint
layout(constant_id = 0) const uint POINT_CLAMP = 0u;

struct Block {
    uint64_t base;
    uint skew;
    uint rows;
};

Block blockOf(uvec4 view, uint unit) {
    uint skew = view.x & (16u - unit);
    uint size = min(view.z, 65536u) * max(bitfieldExtract(view.y, 16, 14), 1u);
    return Block(packUint2x32(uvec2(view.x & ~15u, titleHigh(view.y))), skew, min((size + skew + 15u) >> 4u, 4096u));
}

#define constantsAt(table, at) blockOf(tableRow(table, at), 16u)
#define recordsAt(table, at, unit) blockOf(tableRow(table, at), unit)
#define bytesAt(table, at, unit) bytesOf(tableRow(table, at), unit)
Block constantsAround(uint low, uint high) { return Block(packUint2x32(uvec2(low & ~15u, titleHigh(high))), low & 12u, 4096u); }
Bytes bytesAround(uint low, uint high) { return Bytes(packUint2x32(uvec2(low & ~3u, titleHigh(high))), ~0u); }

#define fixed1(c, lead, at) moduleConstants1((c).base, (c).skew + (lead), (c).rows, at, 4u, 16u)
#define fixed2(c, lead, at) moduleConstants2((c).base, (c).skew + (lead), (c).rows, at, 4u, 16u)
#define fixed3(c, lead, at) moduleConstants3((c).base, (c).skew + (lead), (c).rows, at, 4u, 16u)
#define fixed4(c, lead, at) moduleConstants4((c).base, (c).skew + (lead), (c).rows, at, 4u, 16u)
#define fixedRow(c, lead, at) uintBitsToFloat(moduleConstants4((c).base, (c).skew + (lead), (c).rows, at, 16u, 16u))
#define bytes1(b, offset, at) load1(b, offset, at)
#define bytes2(b, offset, at, unit) load2(b, offset, at, unit)
#define bytes3(b, offset, at, unit) load3(b, offset, at, unit)
#define bytes4(b, offset, at, unit) load4(b, offset, at, unit)

#define imageAt(table, at) tableImage(table, at)
#define imageEither(table, was, a, b) ((was) ? tableImage(table, b) : tableImage(table, a))
#ifdef PENGVIN_NVK_HEAP
#define samplerAt(table, at) (((table) >> 4u) + ((at) >> 4u))
#else
#define samplerAt(table, at) ((tableWord(table, (at) + 12u) << 4u) & 0xfff00000u)
#endif
#define imageInHeap(index) heapImage(imageHeap, index)
vec4 sampleBase1(uint image, uint state, float at) { return sample1(AT_BASE, image, state, at); }
#define sampleHeap2(index, state, at) pickedBase2(imageInHeap(index), state, at)

vec4 gatherClamped(uint image, vec2 at) { return gather2(image, POINT_CLAMP, at); }
#define sizeAt(table, at) moduleSize(DIM_2D | PLACED, tableImage(table, at), 0).xy
uint texelsInHeap(uint index, uint at) {
    uvec3 cell = moduleLoad3(titleTable(imageHeap), index << 5u, true, 16u, 4u, FIXED);
    return texelU(cell, at).x;
}

void storeTriangle(uint64_t at, uint offset, uvec3 v) { moduleStore3(v, at, offset, true, 0u, 4u, 0u); }
void storeWords(uint64_t at, uint offset, uvec2 v) { moduleStore2(v, at, offset, true, 0u, 8u, 0u); }
void storeRow(uint64_t at, uint offset, vec4 v) { moduleStore4(floatBitsToUint(v), at, offset, true, 0u, 16u, 0u); }
#else

#define Block uvec4
#define Bytes uvec4
#define Sampler uvec4
#define Image spirv_type(id = 23, uint, 8)
spirv_instruction(id = 80) Image makeImage(uint a, uint b, uint c, uint d, uint e, uint f, uint g, uint h);
spirv_instruction(set = "RADV.raw_desc", id = 1) vec4 rawSample(uint f, Image t, uvec4 s, vec4 at, vec4 more, vec4 dx, vec4 dy, uint off);
spirv_instruction(set = "RADV.raw_desc", id = 7) uint raw1(uint f, uvec4 d, uint offset, uint even, uint index, uint base);
spirv_instruction(set = "RADV.raw_desc", id = 7) uvec2 raw2(uint f, uvec4 d, uint offset, uint even, uint index, uint base);
spirv_instruction(set = "RADV.raw_desc", id = 7) uvec3 raw3(uint f, uvec4 d, uint offset, uint even, uint index, uint base);
spirv_instruction(set = "RADV.raw_desc", id = 7) uvec4 raw4(uint f, uvec4 d, uint offset, uint even, uint index, uint base);

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Table { uvec4 v; };

uvec4 tableRow(uint table, uint at) { return Table(uint64_t(table & ~3u) + at).v; }
uvec4 plain(uvec4 d) {
    return uvec4(d.x, d.y & 0xc000ffffu, d.z * max(bitfieldExtract(d.y, 16, 14), 1u), d.w & 0xcfffffffu | 0x30000000u);
}
#define constantsAt(table, at) plain(tableRow(table, at))
#define recordsAt(table, at, unit) constantsAt(table, at)
#define bytesAt(table, at, unit) plain(tableRow(table, at))
#define constantsAround(low, high) uvec4(low, high, ~0u, 0x31016facu)
#define bytesAround(low, high) uvec4(low, high, ~0u, 0x31016facu)

const uint EVEN = 0x80009u;
const uint ANY = 0x9u;
#define fixed1(c, lead, at) raw1(EVEN, c, 0u, (lead) + (at), 0u, 0u)
#define fixed2(c, lead, at) raw2(EVEN, c, 0u, (lead) + (at), 0u, 0u)
#define fixed3(c, lead, at) raw3(EVEN, c, 0u, (lead) + (at), 0u, 0u)
#define fixed4(c, lead, at) raw4(EVEN, c, 0u, (lead) + (at), 0u, 0u)
#define fixedRow(c, lead, at) uintBitsToFloat(fixed4(c, lead, at))
#define bytes1(b, offset, at) raw1(ANY, b, (offset) + (at), 0u, 0u, 0u)
#define bytes2(b, offset, at, unit) raw2(ANY, b, (offset) + (at), 0u, 0u, 0u)
#define bytes3(b, offset, at, unit) raw3(ANY, b, (offset) + (at), 0u, 0u, 0u)
#define bytes4(b, offset, at, unit) raw4(ANY, b, (offset) + (at), 0u, 0u, 0u)

Image imageRows(uint64_t at) {
    uvec4 a = Table(at).v;
    uvec4 b = Table(at + 16ul).v;
    return makeImage(a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w);
}
#define imageAt(table, at) imageRows(uint64_t((table) & ~3u) + (at))
#define imageEither(table, was, a, b) imageAt(table, (was) ? (b) : (a))
#define imageInHeap(index) imageRows(uint64_t(imageHeap & ~3u) + ((index) << 5u))
#define samplerAt(table, at) tableRow(table, at)

vec4 sampleBase1(Image t, Sampler s, float at) { return rawSample(0x10u, t, s, vec4(at, 0.0, 0.0, 0.0), vec4(0.0), vec4(0.0), vec4(0.0), 0u); }
vec4 sampleBase2(Image t, Sampler s, vec2 at) { return rawSample(0x11u, t, s, vec4(at, 0.0, 0.0), vec4(0.0), vec4(0.0), vec4(0.0), 0u); }
vec4 sampleBase3(Image t, Sampler s, vec3 at) { return rawSample(0x12u, t, s, vec4(at, 0.0), vec4(0.0), vec4(0.0), vec4(0.0), 0u); }
vec4 sampleLevel2(Image t, Sampler s, vec2 at, float level) { return rawSample(0x11u, t, s, vec4(at, 0.0, 0.0), vec4(level, 0.0, 0.0, 0.0), vec4(0.0), vec4(0.0), 0u); }
vec4 sampleHeap2(uint index, Sampler s, vec2 at) {
    for (;;) {
        uint even = subgroupBroadcastFirst(index);
        if (even == index) return sampleBase2(imageInHeap(even), s, at);
    }
}
uvec2 sizeRow(uvec4 low) {
    uint mip = bitfieldExtract(low.w, 12, 4);
    uvec2 size = uvec2((low.z & 0x3fffu) << 2u | low.y >> 30u, bitfieldExtract(low.z, 14, 16)) + 1u;
    return low.y == 0u ? uvec2(0u) : max(size >> mip, uvec2(1u));
}
#define sizeAt(table, at) sizeRow(tableRow(table, at))
vec4 gatherClamped(Image t, vec2 at) { return rawSample(0x41u, t, uvec4(0x92u, 0xc00000u, 0x14000000u, 0u), vec4(at, 0.0, 0.0), vec4(0.0), vec4(0.0), vec4(0.0), 0u); }
uint texelsInHeap(uint index, uint at) { return raw1(0x00100009u, tableRow(imageHeap, index << 5u), 0u, 0u, at, 0u); }

void storeTriangle(uint64_t at, uint offset, uvec3 v) { OutTriangle(at + offset).v = v; }
void storeWords(uint64_t at, uint offset, uvec2 v) { OutWords(at + offset).v = v; }
void storeRow(uint64_t at, uint offset, vec4 v) { OutRow(at + offset).v = v; }
#endif

#define fixedF1(c, lead, at) uintBitsToFloat(fixed1(c, lead, at))
#define fixedF2(c, lead, at) uintBitsToFloat(fixed2(c, lead, at))
#define fixedF3(c, lead, at) uintBitsToFloat(fixed3(c, lead, at))
#define fixedF4(c, lead, at) uintBitsToFloat(fixed4(c, lead, at))
#define bytesF1(b, offset, at) uintBitsToFloat(bytes1(b, offset, at))
#define bytesF2(b, offset, at, unit) uintBitsToFloat(bytes2(b, offset, at, unit))
#define bytesF4(b, offset, at, unit) uintBitsToFloat(bytes4(b, offset, at, unit))
