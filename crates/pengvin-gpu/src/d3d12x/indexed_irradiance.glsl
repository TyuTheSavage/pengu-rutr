#include "indexed_buffers.glsl"
#include "indexed_math.glsl"
#include "turns.glsl"

vec3 wideLog2(vec3 v) { return vec3(wideLog2(v.x), wideLog2(v.y), wideLog2(v.z)); }

layout(set = 0, binding = 1) uniform sampler filters[];
layout(set = 0, binding = 1) uniform samplerShadow comparisons[];
layout(set = 0, binding = 2) uniform texture1D lut[];
layout(set = 0, binding = 3) uniform texture2D planes[];
layout(set = 0, binding = 5) uniform textureCube cubes[];
layout(set = 0, binding = 7) uniform texture2DArray layers[];
layout(set = 0, binding = 8) uniform textureCubeArray cubeLayers[];
layout(set = 0, binding = 13) uniform utexture3D volumes[];
layout(set = 0, binding = 30) uniform writeonly image2D targets[];
layout(set = 0, binding = 37) uniform writeonly uimage2D wordTargets[];

layout(constant_id = 0) const uint S_CLAMP_LIN_14 = 0u;
layout(constant_id = 1) const uint S_CLAMP_LIN_18 = 0u;
layout(constant_id = 2) const uint S_BORDER_LIN_18 = 0u;
layout(constant_id = 3) const uint S_WRAP_LIN_14 = 0u;
layout(constant_id = 4) const uint S_WRAP_LIN_18 = 0u;
layout(constant_id = 5) const uint S_CMP_CLAMP_18 = 0u;
layout(constant_id = 6) const uint S_CLAMP_POINT_14 = 0u;

float sine_turns(float a) { return turns_trig(a, false); }
float cosine_turns(float a) { return turns_trig(a, true); }

uvec4 table_vsharp(uint slot, uint off) { return loadDesc(root.p[slot], off); }
TSharp table_tsharp(uint slot, uint off) { return loadTSharp(root.p[slot], off); }
TSharp bindless_tsharp(uint idx) { return table_tsharp(6u, idx << 5); }
uvec4 struct_to_raw(uvec4 d) { return rawBuffer(d); }

spirv_instruction(set = "NVK.pengvin.1", id = 4) uint bounded1(uint64_t addr, uint64_t off, uint64_t size);
spirv_instruction(set = "NVK.pengvin.1", id = 4) uvec2 bounded2(uint64_t addr, uint64_t off, uint64_t size);
spirv_instruction(set = "NVK.pengvin.1", id = 4) uvec4 bounded4(uint64_t addr, uint64_t off, uint64_t size);

uint64_t constantBase(uvec4 d) {
    return packUint2x32(uvec2(d.x & ~3u, d.y & 65535u));
}

uint64_t constantRange(uvec4 d) {
    uint stride = max(bitfieldExtract(d.y, 16, 14), 1u);
    uint64_t available = globals.size - min(globals.size, constantBase(d));
    return min(uint64_t(d.z) * stride, available);
}

uint sbuf_u1(uvec4 d, uint off) {
    return bounded1(globals.arena + constantBase(d) + off, off, constantRange(d));
}
uvec2 sbuf_u2(uvec4 d, uint off) {
    return bounded2(globals.arena + constantBase(d) + off, off, constantRange(d));
}
uvec4 sbuf_u4(uvec4 d, uint off) {
    return bounded4(globals.arena + constantBase(d) + off, off, constantRange(d));
}
float sbuf_f1(uvec4 d, uint off) { return uintBitsToFloat(sbuf_u1(d, off)); }
vec2 sbuf_f2(uvec4 d, uint off) { return uintBitsToFloat(sbuf_u2(d, off)); }
vec4 sbuf_f4(uvec4 d, uint off) { return uintBitsToFloat(sbuf_u4(d, off)); }

uint lane_u1(uvec4 d, uint off) { return cbvLoad1(d, off); }
uvec2 lane_u2(uvec4 d, uint off) { return cbvLoad2(d, off); }
uvec4 lane_u4(uvec4 d, uint off) { return cbvLoad4(d, off); }
float lane_f1(uvec4 d, uint off) { return uintBitsToFloat(cbvLoad1(d, off)); }
vec2 lane_f2(uvec4 d, uint off) { return uintBitsToFloat(cbvLoad2(d, off)); }
vec4 lane_f4(uvec4 d, uint off) { return uintBitsToFloat(cbvLoad4(d, off)); }

uint buf_u1(uvec4 d, uint off) { return rawBufLoad1(0u, d, off, 0u, 0u, 0u); }
uvec2 buf_u2(uvec4 d, uint off) { return rawBufLoad2(0u, d, off, 0u, 0u, 0u); }
uvec3 buf_u3(uvec4 d, uint off) { return rawBufLoad3(0u, d, off, 0u, 0u, 0u); }
uvec4 buf_u4(uvec4 d, uint off) { return rawBufLoad4(0u, d, off, 0u, 0u, 0u); }

bool queueRecord(uvec4 d, uint idx, uint bytes, out uint64_t addr) {
    uint stride = bitfieldExtract(d.y, 16, 14);
    uint mode = bitfieldExtract(d.w, 28, 2);
    idx += bitfieldExtract(d.w, 23, 1) * gl_SubgroupInvocationID;
    if ((mode == 0u ? stride : d.z) < (mode == 0u || mode == 3u ? bytes : 1u)) return false;
    if (mode < 2u && idx >= d.z) return false;
    uint64_t va = packUint2x32(uvec2(d.x, d.y & 65535u)) + uint64_t(idx) * stride;
    addr = globals.arena + va;
    return (va & 3ul) == 0ul && va_in_arena(va, bytes);
}

uint fmt_u1(uvec4 d, uint idx) {
    uint64_t addr;
    if (!queueRecord(d, idx, 4u, addr)) return 0u;
    return ReadWords(addr).w[0];
}

uvec2 fmt_u2(uvec4 d, uint idx) {
    uint64_t addr;
    if (!queueRecord(d, idx, 8u, addr)) return uvec2(0u);
    return ReadVec2(addr).v;
}

uint narrowRecord(uvec4 d, uint idx, uint bytes) {
    uint64_t va = packUint2x32(uvec2(d.x, d.y & 65535u)) + uint64_t(idx) * bytes;
    if (idx >= d.z || !va_in_arena(va, bytes) || (uint(va) & (bytes - 1u)) != 0u) return 0u;
    uint word = ReadWords(globals.arena + (va & ~3ul)).w[0];
    return bitfieldExtract(word, int(va & 3ul) * 8, int(bytes) * 8);
}

uint probeHeight(uvec4 d, uint idx) { return narrowRecord(d, idx, 2u); }

float fmt_f1(uvec4 d, uint idx) {
    return normDivide(float(narrowRecord(d, idx, 1u)), 255.0, 1.0 / 255.0);
}

vec3 fmt_f3(uvec4 d, uint idx) {
    uvec2 v = fmt_u2(d, idx);
    return uintBitsToFloat(uvec3(widenHalfBits(v.x & 65535u), widenHalfBits(v.x >> 16), widenHalfBits(v.y & 65535u)));
}

uvec2 visibilityRecord(uvec4 d, uint at) {
    uint64_t va = packUint2x32(uvec2(d.x, d.y & 65535u)) + at;
    uint64_t aligned = va & ~3ul;
    if ((va & 1ul) == 0ul && d.z >= 6u && at <= d.z - 6u && va_in_arena(aligned, 8ul)) {
        uvec2 pair = ReadVec2(globals.arena + aligned).v;
        if ((va & 2ul) == 0ul) return uvec2(pair.x, pair.y & 65535u);
        return uvec2((pair.x >> 16) | (pair.y << 16), pair.y >> 16);
    }
    uvec2 result = uvec2(0u);
    for (uint i = 0u; i < 6u; i++) {
        result[i >> 2] |= narrowRecord(d, at + i, 1u) << ((i & 3u) * 8u);
    }
    return result;
}

bool hasView(TSharp t, uint kind) {
    return (t.x & 0xffff007fu) == (0x4e560000u | kind) && t.y != 0u;
}

vec4 sample2D_l(TSharp t, uint s, vec2 uv, float lod) {
    if (!hasView(t, 1u)) return vec4(0);
    return textureLod(nonuniformEXT(sampler2D(planes[t.y], filters[s])), uv, lod);
}
vec4 sample2D_lz(TSharp t, uint s, vec2 uv) { return sample2D_l(t, s, uv, 0.0); }
vec4 sample2D_normal(TSharp t, uint s, vec2 uv) { return sample2D_lz(t, s, uv); }
float sample2D_c_lz(TSharp t, uint s, vec2 uv, float ref) {
    if (!hasView(t, 1u)) return 0.0;
    return textureLod(nonuniformEXT(sampler2DShadow(planes[t.y], comparisons[s])), vec3(uv, ref), 0.0);
}
float sample2DArr_c_lz(TSharp t, uint s, vec3 uv, float ref) {
    if (!hasView(t, 5u)) return 0.0;
    return textureGrad(nonuniformEXT(sampler2DArrayShadow(layers[t.y], comparisons[s])), vec4(uv, ref), vec2(0), vec2(0));
}
vec4 sample2DArr_lz(TSharp t, uint s, vec3 uv) {
    if (!hasView(t, 5u)) return vec4(0);
    return textureLod(sampler2DArray(layers[t.y], filters[s]), uv, 0.0);
}
vec4 sample1D_lz(TSharp t, uint s, float u) {
    if (!hasView(t, 0u)) return vec4(0);
    return textureLod(sampler1D(lut[t.y], filters[s]), u, 0.0);
}
vec4 sampleCube_l(TSharp t, uint s, vec3 uvf, float lod) {
    vec2 p = 2.0 * (uvf.xy - 1.5);
    int face = int(uvf.z) % 6;
    vec3 dir = face == 0 ? vec3(1.0, -p.y, -p.x) : face == 1 ? vec3(-1.0, -p.y, p.x)
             : face == 2 ? vec3(p.x, 1.0, p.y) : face == 3 ? vec3(p.x, -1.0, -p.y)
             : face == 4 ? vec3(p.x, -p.y, 1.0) : vec3(-p.x, -p.y, -1.0);
    if (hasView(t, 6u)) {
        return textureLod(nonuniformEXT(samplerCubeArray(cubeLayers[t.y], filters[s])), vec4(dir, floor(uvf.z / 6.0)), lod);
    }
    if (!hasView(t, 3u)) return vec4(0);
    return textureLod(nonuniformEXT(samplerCube(cubes[t.y], filters[s])), dir, lod);
}
vec4 sampleCube_lz(TSharp t, uint s, vec3 uvf) { return sampleCube_l(t, s, uvf, 0.0); }
vec4 gather4_2D_lz(TSharp t, uint s, vec2 uv) {
    if (!hasView(t, 1u)) return vec4(0);
    return textureGather(sampler2D(planes[t.y], filters[s]), uv, 0);
}

vec4 fetchPlane(TSharp t, ivec2 pos) {
    if (!hasView(t, 1u)) return vec4(0);
    return texelFetch(planes[t.y], pos, 0);
}

void storePlane(TSharp t, ivec2 pos, vec4 value) {
    if ((t.x >> 16) == 0x4e56u && t.z != 0u) imageStore(targets[t.z], pos, value);
}

void storeWords(TSharp t, ivec2 pos, uvec4 value) {
    if ((t.x >> 16) == 0x4e56u && t.z != 0u) imageStore(wordTargets[t.z], pos, value);
}

uint fetchVolume(TSharp t, ivec3 pos) {
    if (!hasView(t, 18u)) return 0u;
    return texelFetch(volumes[t.y], pos, 0).x;
}

layout(buffer_reference, std430, buffer_reference_align = 4) buffer QueueWords {
    uint w[];
};

uint addRecord(uvec4 d, uint idx, uint count) {
    uint64_t addr;
    if (!queueRecord(d, idx, 4u, addr)) return 0u;
    return atomicAdd(QueueWords(addr).w[0], count);
}
uint appendRecords(uvec4 d, uint count) { return addRecord(d, 18u, count); }

void storeScore(uvec4 d, uint idx, uint score) {
    uint fmt = bitfieldExtract(d.w, 12, 7);
    if (fmt - 20u <= 2u) {
        uint64_t addr;
        if (queueRecord(d, idx, 4u, addr)) QueueWords(addr).w[0] = score;
        return;
    }
    uint bytes = fmt - 5u <= 1u ? 1u : fmt - 11u <= 1u ? 2u : 0u;
    uint64_t va = packUint2x32(uvec2(d.x, d.y & 65535u)) + uint64_t(idx) * bytes;
    if (bytes == 0u || idx >= d.z || !va_in_arena(va, bytes) || (uint(va) & (bytes - 1u)) != 0u) return;
    QueueWords q = QueueWords(globals.arena + (va & ~3ul));
    uint shift = uint(va & 3ul) * 8u, mask = bytes == 1u ? 255u : 65535u;
    atomicAnd(q.w[0], ~(mask << shift));
    atomicOr(q.w[0], (score & mask) << shift);
}

void fmt_store(uvec4 d, uint idx, uvec4 data) {
    uint fmt = bitfieldExtract(d.w, 12, 7);
    uint words = fmt - 20u <= 2u ? 1u : fmt - 62u <= 2u ? 2u : fmt - 72u <= 2u ? 3u : fmt - 75u <= 2u ? 4u : 0u;
    uint64_t addr;
    if (words == 0u || !queueRecord(d, idx, words * 4u, addr)) return;
    QueueWords q = QueueWords(addr);
    q.w[0] = data.x;
    if (words >= 2u) q.w[1] = data.y;
    if (words >= 3u) q.w[2] = data.z;
    if (words >= 4u) q.w[3] = data.w;
}
