#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_ray_query : require
#extension GL_EXT_ray_flags_primitive_culling : require
#extension GL_EXT_spirv_intrinsics : require
#extension GL_KHR_shader_subgroup_basic : require
// Emit SPV_KHR_ray_traversal_primitive_culling + RayTraversalPrimitiveCullingKHR (4478):
// glslang folds gl_RayFlagsSkipAABBEXT to a plain uint constant without declaring the capability.
spirv_instruction(
    extensions = ["SPV_KHR_ray_traversal_primitive_culling"],
    capabilities = [4478],
    id = 83
) uint rayFlagSkipAABBs(uint flag);
#define RAY_FLAG_SKIP_AABBS rayFlagSkipAABBs(gl_RayFlagsSkipAABBEXT)
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer DescMem {
    uvec4 q[];
};
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ReadWords {
    uint w[];
};

spirv_instruction(set = "GLSL.std.450", id = 81) float nclamp(float x, float lo, float hi);
#ifndef PENGVIN_NVK
spirv_instruction(set = "RADV.raw_desc", id = 7) uint rawBufLoad1(uint f, uvec4 d, uint vo, uint so, uint ix, uint b);
spirv_instruction(set = "RADV.raw_desc", id = 7) uvec2 rawBufLoad2(uint f, uvec4 d, uint vo, uint so, uint ix, uint b);
spirv_instruction(set = "RADV.raw_desc", id = 7) uvec3 rawBufLoad3(uint f, uvec4 d, uint vo, uint so, uint ix, uint b);
spirv_instruction(set = "RADV.raw_desc", id = 7) uvec4 rawBufLoad4(uint f, uvec4 d, uint vo, uint so, uint ix, uint b);
#endif
spirv_instruction(set = "RADV.alu", id = 1) float sine_turns(float angle);
spirv_instruction(set = "RADV.alu", id = 2) float cosine_turns(float angle);

#ifdef PENGVIN_NVK
#include "nvk.glsl"
#define Cell uvec3
#define rawBufLoad2(f, d, vo, so, ix, b) load2(bytesOf(d, 4u), vo, b, 4u)
#define rawBufLoad3(f, d, vo, so, ix, b) load3(bytesOf(d, 4u), vo, b, 4u)
#define rawBufLoad4(f, d, vo, so, ix, b) load4(bytesOf(d, 4u), vo, b, 4u)
#define loadDesc(base, off) moduleLoad4(titleTable(base), off, true, 0u, 16u, FIXED)
#define cbvLoad1(d, off) constant1(constantsOf(d), off)
#define cbvLoad4(d, off) constant4(constantsOf(d), off)
#define fmtLoad1(cell, idx) texelU(cell, idx).x
#define fmtLoad2(cell, idx) texelU(cell, idx).xy
#else
#define Cell uvec4
const uint PROBE_RAW_BUF = 0x9u;
const uint PROBE_RAW_BUF_SCALAR = 0x80009u;
const uint PROBE_RAW_BUF_FMT = 0x100009u;

bool va_in_arena(uint64_t addr, uint64_t bytes) {
    return addr != 0ul && addr < (1ul << 37);
}

uint64_t arena_base() {
    return 0ul;
}

uvec4 loadDesc(uint base, uint off) {
    return DescMem(uint64_t(base & ~3u) + uint64_t(off)).q[0];
}

uint cbvLoad1(uvec4 d, uint off) {
    return rawBufLoad1(PROBE_RAW_BUF_SCALAR, d, 0u, off, 0u, 0u);
}

uvec4 cbvLoad4(uvec4 d, uint off) {
    return rawBufLoad4(PROBE_RAW_BUF_SCALAR, d, 0u, off, 0u, 0u);
}

uint fmtLoad1(uvec4 d, uint idx) {
    return rawBufLoad1(PROBE_RAW_BUF_FMT, d, 0u, 0u, idx, 0u);
}

uvec2 fmtLoad2(uvec4 d, uint idx) {
    return rawBufLoad2(PROBE_RAW_BUF_FMT, d, 0u, 0u, idx, 0u);
}

uint bufSizeBytes(uvec4 d) {
    uint stride = bitfieldExtract(d.y, 16, 14);
    return stride > 1u ? d.z * stride : d.z;
}

uint loadWordSafe(uint64_t addr) {
    return va_in_arena(addr, 4ul) ? ReadWords(addr).w[0] : 0u;
}
#endif

layout(push_constant, std430) uniform Root {
    uint sgpr[64];
} root;
layout(buffer_reference, std430, buffer_reference_align = 4) buffer ProbeWords {
    uint words[];
};

#ifdef PENGVIN_NVK
#define scene(offset) tableRow(root.sgpr[4], offset)
#define pass(offset) tableRow(root.sgpr[5], offset)
#define sceneCell(offset) tableTexels(root.sgpr[4], offset)
#define passCell(offset) tableTexels(root.sgpr[5], offset)
#define word(d, off) load1(bytesOf(d, 4u), off, 0u)
#else
#define sceneCell scene
#define passCell pass
uvec4 scene(uint offset) { return loadDesc(root.sgpr[4], offset); }
uvec4 pass(uint offset) { return loadDesc(root.sgpr[5], offset); }
uint word(uvec4 d, uint off) { return rawBufLoad1(PROBE_RAW_BUF, d, off, 0u, 0u, 0u); }
#endif
float scalarAt(uvec4 d, uint off) { return uintBitsToFloat(word(d, off)); }
vec3 pointAt(uvec4 d, uint off) { return uintBitsToFloat(rawBufLoad3(PROBE_RAW_BUF, d, off, 0u, 0u, 0u)); }
vec4 vectorAt(uvec4 d, uint off) { return uintBitsToFloat(rawBufLoad4(PROBE_RAW_BUF, d, off, 0u, 0u, 0u)); }
#ifdef PENGVIN_NVK
uint64_t recordAt(uvec4 d, uint i, uint width) {
    uint stride = bitfieldExtract(d.y, 16, 14);
    return i < d.z ? packUint2x32(uvec2(d.x & ~3u, titleHigh(d.y))) + uint64_t(i * stride) : 0ul;
}
uvec3 recordWords3(uvec4 d, uint i) {
    return moduleLoad3(packUint2x32(uvec2(d.x & ~3u, titleHigh(d.y))), i * bitfieldExtract(d.y, 16, 14), i < d.z, 0u, 4u, 0u);
}
#define recordWord(cell, i) texelU(cell, i).x
#define writeWord(cell, i, value) writeTexel(cell, i, uvec4(value))
#define putScalar(cell, i, bits) writeTexel(cell, i, uvec4(bits))
uint64_t structureAt(uint offset) {
    uvec2 sc = pass(offset).xy;
    uint64_t va = packUint2x32(uvec2(sc.x, sc.y & 65535u)) & 0xffffffff00ul;
    if (va == 0ul || va >= (1ul << 37)) {
        uint64_t lost = 0x1ffec00000ul;
        atomicAdd(ProbeWords(lost).words[0], 1u);
        return 0ul;
    }
    if ((moduleLoad1(0x1ffec00000ul, 0u, true, 0x40u, 4u, FIXED) & 2u) != 0u) return 0ul;
    return va;
}
#else
uint64_t recordAt(uvec4 d, uint i, uint width) {
    uint stride = bitfieldExtract(d.y, 16, 14);
    uint mode = bitfieldExtract(d.w, 28, 2);
    i += bitfieldExtract(d.w, 23, 1) * gl_SubgroupInvocationID;
    if (mode < 2u && i >= d.z) return 0ul;
    if ((mode == 0u && width > stride) || (mode == 3u && width > d.z) || (mode == 2u && d.z == 0u)) return 0ul;
    uint64_t va = packUint2x32(uvec2(d.x, d.y & 65535u)) + uint64_t(i) * stride;
    if ((va & uint64_t(min(width, 4u) - 1u)) != 0ul || va == 0ul || !va_in_arena(va, width)) return 0ul;
    return arena_base() + va;
}
uint recordWord(uvec4 d, uint i) {
    uint64_t addr = recordAt(d, i, 4u);
    return addr == 0ul ? 0u : ReadWords(addr).w[0];
}
uvec3 recordWords3(uvec4 d, uint i) {
    uint64_t addr = recordAt(d, i, 12u);
    return addr == 0ul ? uvec3(0u) : uvec3(ReadWords(addr).w[0], ReadWords(addr).w[1], ReadWords(addr).w[2]);
}
void writeWord(uvec4 d, uint i, uint value) {
    uint64_t addr = recordAt(d, i, 4u);
    if (addr != 0ul) ProbeWords(addr).words[0] = value;
}
uint64_t structureAt(uint offset) {
    uvec2 sc = pass(offset).xy;
    uint64_t va = packUint2x32(uvec2(sc.x, sc.y & 65535u)) & 0xffffffff00ul;
    if (va == 0ul || !va_in_arena(va, 256ul)) {
        atomicAdd(ProbeWords(arena_base() + 0x1ffec00000ul).words[0], 1u);
        return 0ul;
    }
    if ((ReadWords(arena_base() + 0x1ffec00040ul).w[0] & 2u) != 0u) return 0ul;
    return arena_base() + va;
}
#endif
float exitSphere(vec3 origin, vec3 direction, float radius) {
    float height = radius * radius - dot(origin, origin);
    if (height <= 0.0) return 0.0;
    float along = dot(origin, direction);
    return max(0.0, sqrt(fma(along, along, height)) - along);
}
#ifndef PENGVIN_NVK
void storeNarrow(uint64_t addr, uint width, uint bits) {
    uint last = width == 1u ? 255u : 65535u;
    uint shift = uint(addr & 3ul) * 8u;
    ProbeWords dst = ProbeWords(addr & ~3ul);
    uint old = atomicAdd(dst.words[0], 0u);
    for (;;) {
        uint changed = (old & ~(last << shift)) | ((bits & last) << shift);
        if (changed == old) break;
        uint seen = atomicCompSwap(dst.words[0], old, changed);
        if (seen == old) break;
        old = seen;
    }
}
#endif

struct Surface {
    float distance;
    uint material;
    uint geometry;
    uint instance;
    uint primitive;
    vec2 uv;
    bool front;
    bool distant;
};

#ifndef PENGVIN_NVK
void putScalar(uvec4 desc, uint index, uint bits) {
    uint fmt = bitfieldExtract(desc.w, 12, 7);
    if (fmt >= 20u && fmt <= 22u) {
        writeWord(desc, index, bits);
        return;
    }
    uint width = fmt <= 6u ? 1u : 2u;
    uint stride = bitfieldExtract(desc.y, 16, 14);
    uint mode = bitfieldExtract(desc.w, 28, 2);
    if (fmt == 0u || fmt > 13u || (mode < 2u && index >= desc.z)) return;
    if ((mode == 0u && stride < width) || (mode == 3u && desc.z < width) || (mode == 2u && desc.z == 0u)) return;
    uint64_t va = packUint2x32(uvec2(desc.x, desc.y & 65535u)) + uint64_t(index) * stride;
    if (va == 0ul || (va & uint64_t(width - 1u)) != 0ul || !va_in_arena(va, width)) return;
    uint last = width == 1u ? 255u : 65535u;
    uint numeric = fmt - (width == 1u ? 1u : 7u);
    float f = uintBitsToFloat(bits);
    if (numeric == 0u) bits = uint(roundEven(nclamp(f, 0.0, 1.0) * float(last)));
    if (numeric == 1u) bits = uint(int(roundEven(nclamp(f, -1.0, 1.0) * float(last >> 1))));
    if (numeric == 2u) bits = uint(roundEven(nclamp(f, 0.0, float(last))));
    if (numeric == 3u) bits = uint(int(roundEven(nclamp(f, -float((last >> 1) + 1u), float(last >> 1)))));
    if (numeric == 6u) bits = packHalf2x16(vec2(f, 0.0));
    storeNarrow(arena_base() + va, width, bits);
}
#endif

uvec4 grid;

vec3 cascadeCoord(vec3 p, bool coarse, out uint level) {
    uint levels = word(grid, coarse ? 0x730u : 0x72cu);
    level = 0u;
    for (;;) {
        vec4 m = vectorAt(grid, (coarse ? 0x634u : 0x4b0u) + 16u * level);
        float z = scalarAt(grid, (coarse ? 0x690u : 0x50cu) + 16u * level);
        vec3 coord = fma(p, vec3(m.ww, z), m.xyz);
        if (level + 1u >= levels || (coarse ? all(lessThan(abs(coord), vec3(1.0))) : all(lessThanEqual(abs(coord), vec3(1.0))))) return coord;
        level++;
    }
}
