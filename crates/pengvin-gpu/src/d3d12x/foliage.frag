#version 460
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_demote_to_helper_invocation : require
#extension GL_EXT_spirv_intrinsics : require
#extension GL_GOOGLE_include_directive : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_quad : require

layout(push_constant, std430) uniform Root { uint word[64]; } root;

#ifdef SHADE
layout(early_fragment_tests) in;
#endif

#ifdef PENGVIN_NVK
#define imageHeap root.word[47]
#include "foliage_access.glsl"

#define Desc Block
#define slotWord(slot) root.word[32u + (slot)]
#define bufferAt(slot, offset) constantsAt(slotWord(slot), offset)
#define recordsIn(slot, offset) recordsAt(slotWord(slot), offset, 4u)
#define bytesIn(slot, offset) bytesAt(slotWord(slot), offset, 4u)
#define word(d, offset) fixed1(d, 0u, offset)
#define pair(d, offset) fixedF2(d, 0u, offset)
#define vector(d, offset) fixedF4(d, 0u, offset)
#define farWord(d, offset) bytes1(d, offset, 0u)
#define farVector(d, offset, at) bytesF4(d, offset, at, 4u)
#define saturateRange(x, lo, hi) clamp(x, lo, hi)
#ifdef PENGVIN_NVK_HEAP
#define sampleMap(index, slot, offset, uv) moduleSample2(DIM_2D | PLACED, imageInHeap(index), samplerAt(slotWord(slot), offset), (uv).x, (uv).y)
#else
#define sampleMap(index, slot, offset, uv) moduleSample2(DIM_2D, imageInHeap(index) | samplerAt(slotWord(slot), offset), (uv).x, (uv).y)
#endif

#define halfFma fma
vec4 halves(vec4 v) {
    return vec4(unpackHalf2x16(packHalvesDown(v.x, v.y)), unpackHalf2x16(packHalvesDown(v.z, v.w)));
}
#else
#define Desc uvec4
#define slotWord(slot) root.word[slot]
#define bytesIn bufferAt
#define recordsIn bufferAt
#define halves(v) v
#define farWord word
#define farVector(d, offset, at) vector(d, (offset) + (at))
#define sampleMap(index, slot, offset, uv) sampleView(imageAt(index), row(slot, offset), uv)

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Table { uvec4 data[]; };

#define View spirv_type(id = 23, uint, 8)
spirv_instruction(id = 80) View makeView(uint a, uint b, uint c, uint d, uint e, uint f, uint g, uint h);
spirv_instruction(set = "RADV.raw_desc", id = 1) vec4 tap(uint flags, View view, uvec4 state, vec4 uv, vec4 aux, vec4 dx, vec4 dy, uint offset);
spirv_instruction(set = "RADV.raw_desc", id = 7) uint wordAt(uint flags, uvec4 desc, uint offset, uint scalarOffset, uint index, uint base);
spirv_instruction(set = "RADV.raw_desc", id = 7) uvec2 pairAt(uint flags, uvec4 desc, uint offset, uint scalarOffset, uint index, uint base);
spirv_instruction(set = "RADV.raw_desc", id = 7) uvec3 tripleAt(uint flags, uvec4 desc, uint offset, uint scalarOffset, uint index, uint base);
spirv_instruction(set = "RADV.raw_desc", id = 7) uvec4 rowAt(uint flags, uvec4 desc, uint offset, uint scalarOffset, uint index, uint base);
spirv_instruction(set = "RADV.alu", id = 4) float16_t halfFma(float a, float b, float c);
spirv_instruction(set = "GLSL.std.450", id = 81) float saturateRange(float x, float lo, float hi);

uvec4 row(uint slot, uint offset) {
    return Table(uint64_t(root.word[slot] & ~3u) + offset).data[0];
}

uvec4 bufferAt(uint slot, uint offset) {
    uvec4 d = row(slot, offset);
#ifdef PENGVIN_GFX103
    return uvec4(d.x, d.y & 0x3fffffffu, d.z, 0x31016facu);
#else
    return uvec4(d.x, d.y & 0x3fffffffu, d.z, 0x30016facu);
#endif
}

uint word(uvec4 d, uint offset) {
    return wordAt(0x80009u, d, 0, offset, 0, 0);
}

vec2 pair(uvec4 d, uint offset) {
    return uintBitsToFloat(pairAt(0x80009u, d, 0, offset, 0, 0));
}

vec4 vector(uvec4 d, uint offset) {
    return uintBitsToFloat(rowAt(0x80009u, d, 0, offset, 0, 0));
}

View imageAt(uint index) {
    Table heap = Table(uint64_t(root.word[15] & ~3u) + (index << 5));
    uvec4 a = heap.data[0];
    uvec4 b = heap.data[1];
    return makeView(a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w);
}

vec4 sampleView(View view, uvec4 state, vec2 uv) {
    return tap(1u, view, state, vec4(uv, 0, 0), vec4(0), vec4(0), vec4(0), 0);
}
#endif

#define scalar(d, offset) uintBitsToFloat(word(d, offset))

#ifdef PENGVIN_NVK
#define BytesOf Bytes
#define BitsOf Bytes
#define bitsAt(bits, address) bytes1(bits, address, 0u)
#define materialBits() bytesIn(8, 2752)
#define materialSlots() bytes3(bytesIn(8, 2752), slotWord(14) & ~3u, 0u, 4u)
#else
#define BytesOf uvec4
#define BitsOf uvec4
#define bitsAt(bits, address) wordAt(9u, bits, address, 0, 0, 0)
#define materialSlots() tripleAt(0x80009u, bufferAt(8, 2752), 0, root.word[14] & ~3u, 0, 0)

uvec4 materialBits() {
    uvec4 d = bufferAt(8, 2752);
    uint stride = max((d.y >> 16) & 0x3fffu, 1u);
    return uvec4(d.x, d.y & 65535u, d.z * stride, d.w);
}
#endif

float sat(float x) {
    return saturateRange(x, 0.0, 1.0);
}

precise float inverseLength(vec3 v) {
    return inversesqrt(fma(v.x, v.x, fma(v.z, v.z, v.y * v.y)));
}

precise vec2 fold(vec2 xy, float z) {
    float edge = sat(-z);
    return xy + mix(vec2(-edge), vec2(edge), greaterThanEqual(xy, vec2(0)));
}

float normalVariance(vec3 n) {
    precise vec3 d = n - subgroupQuadBroadcast(n, 0u);
    vec3 x = subgroupQuadBroadcast(d, 1u);
    vec3 y = subgroupQuadBroadcast(d, 2u);
    precise float sum = fma(x.x, x.x, fma(x.z, x.z, x.y * x.y));
    return fma(y.x, y.x, fma(y.y, y.y, fma(y.z, y.z, sum)));
}

spirv_instruction(set = "RADV.alu", id = 7) int toInt(float value);

layout(location = 0) in vec4 uvAndNormal;
layout(location = 1) in vec4 normalAndFade;
layout(location = 2) in vec4 surfaceAndTangent;
layout(location = 3) in vec4 bitangentAndX;
layout(location = 4) in vec4 positionAndTint;
layout(location = 5) in vec4 tintAndPrevious;
layout(location = 6) in vec4 previousW;
layout(location = 0) out vec4 color;
layout(location = 1) out vec4 normal;
layout(location = 2) out vec4 motion;

float cutoff(vec4 settings) {
    if (settings.z == 0.0) return min(settings.y, settings.w);
    vec3 p = vec3(normalAndFade.zw, surfaceAndTangent.x);
    precise vec3 d = p - subgroupQuadBroadcast(p, 0u);
    vec3 dx = subgroupQuadBroadcast(d, 1u);
    vec3 dy = subgroupQuadBroadcast(d, 2u);
    precise vec3 face = fma(-dx.zxy, dy.yzx, dx.yzx * dy.zxy);
    face *= inverseLength(face);
    face *= inverseLength(face);
    vec3 v = p * inverseLength(p);
    precise float cosine = abs(fma(-v.x, face.x, fma(-v.y, face.y, -v.z * face.z)));
    float fade = 1.0 - exp2(settings.z * log2(cosine));
    return min(settings.w, settings.y + fade);
}

bool filled(BitsOf bits, uint offset, uvec3 dims, ivec3 cell) {
    if (!all(lessThan(uvec3(cell), dims))) return false;
    uint bit = (uint(cell.z) * dims.y + uint(cell.y)) * dims.x + uint(cell.x);
    return (bitsAt(bits, (offset & ~3u) + (bit >> 5) * 4u) & (1u << (bit & 31u))) != 0u;
}

#ifdef PENGVIN_NVK
uint around(Bytes bits, uint offset, uvec3 dims, ivec3 first) {
    uint own = 0u;
    [[unroll]] for (int x = 0; x < 3; ++x) own |= uint(uint(first.x + x) < dims.x) << x;
    uint lead = uint(max(-first.x, 0));
    uint held = 0u;
    [[unroll]] for (int y = 0; y < 3; ++y) {
        [[unroll]] for (int z = 0; z < 3; ++z) {
            uvec2 yz = uvec2(first.yz + ivec2(y, z));
            uint bit = (yz.y * dims.y + yz.x) * dims.x + uint(first.x) + lead;
            uint wanted = (offset & ~3u) + (bit >> 5) * 4u;
            uint address = min(wanted, max(bits.size, 8u) - 8u);
            uint three = uint(packUint2x32(bytes2(bits, address, 0u, 4u)) >> min((bit & 31u) + (wanted - address) * 8u, 63u)) << lead;
            held |= all(lessThan(yz, dims.yz)) ? (three & own) << (9 * y + 3 * z) : 0u;
        }
    }
    return held;
}

#define SHARE(name, share) \
float name(uint held, vec3 origin, vec3 first, float power) { \
    precise vec3 low = origin + first, middle = origin + (first + 1.0), high = origin + (first + 2.0); \
    precise float blocked = 0.0; \
    precise float total = 0.0; \
    [[unroll]] for (int x = 0; x < 3; ++x) { \
        float dx = x == 0 ? low.x : x == 1 ? middle.x : high.x; \
        [[unroll]] for (int y = 0; y < 3; ++y) { \
            float dy = y == 0 ? low.y : y == 1 ? middle.y : high.y; \
            precise float xy = fma(dx, dx, dy * dy); \
            [[unroll]] for (int z = 0; z < 3; ++z) { \
                float dz = z == 0 ? low.z : z == 1 ? middle.z : high.z; \
                float t = sat((sqrt(fma(dz, dz, xy)) - 1.5) * uintBitsToFloat(0xbf2aaaabu)); \
                float weight = share; \
                blocked += (held >> (9 * y + 3 * z + x) & 1u) != 0u ? weight : 0.0; \
                total += weight; \
            } \
        } \
    } \
    return fma(-blocked, 1.0 / total, 1.0); \
}

SHARE(squared, t * t)
SHARE(raised, exp2(power * log2(t)))

float neighborhood(Bytes bits, uint offset, uvec3 dims, vec3 grid, float power) {
    ivec3 first = ivec3(floor(grid)) - 1;
    uint held = around(bits, offset, dims, first);
    vec3 origin = 0.5 - grid;
    return power == 2.0 ? squared(held, origin, vec3(first), power) : raised(held, origin, vec3(first), power);
}
#else
float neighborhood(BitsOf bits, uint offset, uvec3 dims, vec3 grid, float power) {
    ivec3 first = ivec3(floor(grid)) - 1;
    vec3 origin = 0.5 - grid;
    precise float blocked = 0.0;
    precise float total = 0.0;
    for (int x = first.x; x < first.x + 3; ++x) {
        float dx = origin.x + float(x);
        for (int y = first.y; y < first.y + 3; ++y) {
            float dy = origin.y + float(y);
            precise float xy = fma(dx, dx, dy * dy);
            if (power > 0.0 && xy >= 2.25) continue;
            for (int z = first.z; z < first.z + 3; ++z) {
                float dz = origin.z + float(z);
                float distance2 = fma(dz, dz, xy);
                if (power > 0.0 && distance2 >= 2.25) continue;
                float t = sat((sqrt(distance2) - 1.5) * uintBitsToFloat(0xbf2aaaabu));
                float weight = power == 1.0 ? t : power == 2.0 ? t * t : exp2(power * log2(t));
                if (filled(bits, offset, dims, ivec3(x, y, z))) blocked += weight;
                total += weight;
            }
        }
    }
    return fma(-blocked, 1.0 / total, 1.0);
}
#endif

#ifdef MARCHED
float marched(BitsOf bits, uint offset, uvec3 dims, vec3 low, vec3 high, vec3 size, vec3 at, vec3 way, float away, Desc settings, float open) {
    vec4 bounds = vector(settings, 24);
    uint steps = floatBitsToUint(bounds.w);
    if (!(bounds.z > away)) return open;
    float fade = sat((away - bounds.x) * (1.0 / (bounds.y - bounds.x)));
    precise vec3 ahead = (high - at) * (1.0 / way);
    precise vec3 behind = (at - low) * (1.0 / -way);
    precise vec3 reach = max(mix(vec3(0.0), ahead, greaterThan(ahead, vec3(0.0))), mix(vec3(0.0), behind, greaterThan(behind, vec3(0.0))));
    reach = mix(vec3(1e38), reach, notEqual(way, vec3(0.0)));
    float pace = min(min(reach.y, reach.z), reach.x) * (1.0 / float(steps));
    vec3 over = 1.0 / size;
    float gone = 0.0;
    for (uint k = 0u; k < steps; ++k) {
        at = fma(vec3(pace), way, at);
        gone += pace;
        vec3 grid = (at - low) * over;
        if (all(greaterThanEqual(grid, vec3(0.0))) && all(lessThan(grid, vec3(dims))) && filled(bits, offset, dims, ivec3(floor(grid)))) {
            if (!(gone > 0.0)) return open;
            vec2 range = pair(settings, 16);
            float lit = sat((gone - range.x) * (1.0 / (range.y - range.x))) * fade;
            float near = sat(uintBitsToFloat(0x3f19999au) - abs(open - lit));
            float close = near * uintBitsToFloat(0x3fd55555u);
            return fma(-(close * close), near * uintBitsToFloat(0x3e2aaaabu), min(open, lit));
        }
    }
    return open;
}
#endif

float visibility(BytesOf objects, uint object, uint flags, vec3 position) {
    Desc settings = recordsIn(8, 288);
    if ((flags & 16u) != 0u || (word(settings, 40) & 1u) == 0u || helperInvocationEXT()) return 1.0;
    uint count = farWord(objects, object);
    vec3 relative = position - vector(bufferAt(9, CAMERA), 192).xyz;
    BytesOf volumes = bytesIn(8, 2272);
    float radius = max(0.0, scalar(settings, 32));

    bool found = false;
    uint base, offset;
    vec4 bounds;
    uvec3 dims;
    vec3 grid;
    float distance;
#ifdef MARCHED
    vec3 upper, size, at, way;
#endif
    for (uint i = 0u; i < count; ++i) {
        base = farWord(objects, object + 4u + 4u * i) * 84u;
        offset = farWord(volumes, base);
        if (offset == 0xffffffffu) continue;
        vec4 a = farVector(volumes, base, 4u);
        vec4 b = farVector(volumes, base, 20u);
        vec4 c = farVector(volumes, base, 36u);
        bounds = farVector(volumes, base, 52u);
#ifndef MARCHED
        vec3 upper, size;
#endif
        upper = farVector(volumes, base, 68u).xyz;
        dims = (floatBitsToUint(bounds.xxx) >> uvec3(0, 10, 20)) & 1023u;
        size = (upper - bounds.yzw) * (1.0 / vec3(dims));
        vec3 p = relative - vec3(a.w, b.w, c.w);
#ifdef MARCHED
        precise vec3 moved = fma(c.xyz, vec3(p.z), fma(b.xyz, vec3(p.y), a.xyz * p.x));
        precise vec3 local = moved - bounds.yzw;
        at = moved;
        way = -c.xyz;
#else
        vec3 local = fma(a.xyz, vec3(p.x), -bounds.yzw);
        local = fma(b.xyz, vec3(p.y), local);
        local = fma(c.xyz, vec3(p.z), local);
#endif
        grid = local * (1.0 / size);
        bool beyond = !all(greaterThanEqual(grid, vec3(0))) || !all(lessThan(grid, vec3(dims)));
        vec3 delta = (grid - clamp(grid, vec3(0), vec3(dims))) * size;
        precise float gap = sqrt(fma(delta.z, delta.z, fma(delta.x, delta.x, delta.y * delta.y)));
        distance = beyond ? gap : -1.0;
        if (beyond && !(gap <= radius)) continue;
        found = true;
        break;
    }
    if (!found) return 1.0;

    float open = 1.0;
    if (!(distance > 0.0)) open = neighborhood(materialBits(), offset, dims, grid, scalar(settings, 12));
#ifdef MARCHED
    uint kinds = word(settings, 40);
    bool marches = (kinds & 2u) != 0u && (farWord(volumes, base + 80u) & 1u) != 0u;
    if (marches && ((kinds & 4u) == 0u || (word(recordsIn(9, 96), 40) & 1u) != 0u)) {
        vec3 inside = min(vec3(dims) - grid, grid) * size;
        float away = distance < 0.0 ? -min(min(inside.y, inside.z), inside.x) : distance;
        open = marched(materialBits(), offset, dims, bounds.yzw, upper, size, at, way, away, settings, open);
    }
#endif
    return open;
}

float dither(vec2 pixel, uint seed) {
    precise vec2 p = fma(vec2(float(seed & 63u)), vec2(uintBitsToFloat(0x40b2d2d8u)), pixel);
    precise float v = fma(p.x, uintBitsToFloat(0x3d897143u), p.y * uintBitsToFloat(0x3bbf4590u));
    return fract(uintBitsToFloat(0x4253ee82u) * fract(v));
}

#ifdef MARCHED
const float DARKEST = -0.125;
#else
const float DARKEST = -0.001;
#endif

float presence(float opacity, float solid, float strength, bool other) {
    float weight = (opacity - 1.0) * strength;
    precise float held = solid * (other ? -weight : 1.0 + weight);
    return held;
}

void main() {
#ifdef PENGVIN_QUAD_MASK
    uvec2 q = uvec2(gl_FragCoord.xy) & 1u;
    if ((root.word[63] & (1u << (q.x + 2u * q.y))) != 0u) demote;
#endif
    uvec3 slots = materialSlots();
    vec2 uv = uvAndNormal.xy;
    vec4 albedo = sampleMap(slots.x, 16, 1312, uv);
    Desc material = bufferAt(10, 0);
    vec4 settings = vector(material, 152);
    if ((settings.y != 0.0 || settings.z != 0.0) && sat(albedo.a) < cutoff(settings)) demote;

    BytesOf objects = bytesIn(8, 800);
    uint prop = word(recordsIn(9, 96), 20);
    uint object = (farWord(bytesIn(8, 2848), prop * 48u + 36u) & 65535u) * 76u;
    uint flags = farWord(objects, object + 72u);
    vec3 position = vec3(bitangentAndX.w, positionAndTint.xy);
    Desc frame = bufferAt(8, 1760);
    vec2 pixel = floor(gl_FragCoord.xy) + 0.5;
    vec2 previous = fma(tintAndPrevious.zw, vec2(1.0 / previousW.x), -pixel);
    vec2 velocity = fma(pair(bufferAt(9, JITTER), 68), vec2(0.5), previous);
    float stripe = trunc(10.0 * uv.y);
    float fade = 1.0;
    if ((flags & 2u) == 0u && floatBitsToUint(settings.x) != 0u) {
        vec2 range = pair(frame, 1512);
        fade = sat((1.0 / gl_FragCoord.w - range.x) * range.y);
        float cube = (fade * fade) * fade;
        velocity *= cube;
        stripe *= cube;
    }
    Desc alpha = recordsIn(8, 1600);
    vec4 params = vector(material, 128);
    float solid = sat((albedo.a * params.w) * scalar(alpha, 620));
    float strength = scalar(alpha, 608);
    bool other = word(bufferAt(9, 32), 32) != 0u;
    uint seed = ((uint(toInt(stripe)) << 4) | 9u) + word(frame, 1520);
    float noise = dither(pixel, seed);
    vec2 ends = vec2(presence(DARKEST * normalAndFade.y * fade, solid, strength, other), presence(normalAndFade.y * fade, solid, strength, other));
    if (all(lessThan(ends, vec2(noise)))) demote;
#ifndef SHADE
    if (any(lessThan(ends, vec2(noise)))) {
        float open = visibility(objects, object, flags, position);
        if (presence(open * normalAndFade.y * fade, solid, strength, other) < noise) demote;
    }
#endif
#ifndef LAY

    vec2 bump = sampleMap(slots.z, 16, 1200, uv).xy;
    vec4 spec = sampleMap(slots.y, 16, 1072, uv);
    precise vec2 xy = fma(bump, vec2(2), vec2(-1));
    precise float z = sqrt(max(uintBitsToFloat(0x38d1b717u), fma(-xy.x, xy.x, fma(-xy.y, xy.y, 1.0))));
    xy *= params.y;
    precise vec3 front = vec3(uvAndNormal.zw, normalAndFade.x) * (gl_FrontFacing ? 1.0 : -1.0);
    precise vec3 n = fma(front, vec3(z), bitangentAndX.xyz * xy.y);
    n = fma(surfaceAndTangent.yzw, vec3(xy.x), n);
    n *= inverseLength(n);
    vec3 view = position * inverseLength(position);
    precise float f = 1.0 - sat(fma(-view.x, n.x, fma(-view.y, n.y, -view.z * n.z)));
    float f2 = f * f;
    float f4 = f2 * f2;
    float extra = fma(1.0 + params.z, spec.y, -spec.y);
    float roughness = fma((f4 * f4) * f2, extra, spec.y);
    precise float variance = normalVariance(n) * uintBitsToFloat(0x3e22f983u) * (1.0 + scalar(frame, 1568));
    roughness = sat(roughness + sqrt(min(0.18, variance)));
    vec2 tint = pair(material, 32);
    float y = fma(albedo.x, 0.2125, fma(albedo.z, 0.0721, albedo.y * 0.7154));
    vec3 dye = vec3(positionAndTint.zw, tintAndPrevious.x);
    vec3 delta = fma(dye, vec3(y * tint.y), -albedo.rgb);
    precise float amount = (spec.w * tintAndPrevious.y) * tint.x;
    color = halves(vec4(halfFma(delta.x, amount, albedo.x), halfFma(delta.y, amount, albedo.y),
                        halfFma(delta.z, amount, albedo.z), halfFma(1.0, -roughness, 1.0)));
    precise vec3 projected = n * (1.0 / (abs(n.x) + abs(n.y) + abs(n.z)));
    precise vec2 oct = fold(projected.xy, projected.z) * 0.5;
#ifdef MARCHED
    float left = view.z * n.z;
#else
    float left = extra;
#endif
    float retained = unpackHalf2x16(floatBitsToUint(left)).y;
    normal = halves(vec4(halfFma(1.0, oct.x, 0.5), halfFma(1.0, oct.y, 0.5), halfFma(1.0, -spec.x, 1.0), retained));
#ifdef PENGVIN_NVK
    motion = vec4(unpackHalf2x16(packHalvesDown(velocity.x, velocity.y)), 0, 0);
#else
    motion = vec4(unpackHalf2x16(packHalf2x16(velocity)), 0, 0);
#endif
#endif
}
