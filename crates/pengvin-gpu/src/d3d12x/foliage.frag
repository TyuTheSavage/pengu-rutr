#version 460
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_demote_to_helper_invocation : require
#extension GL_EXT_spirv_intrinsics : require
#extension GL_KHR_shader_subgroup_quad : require

layout(push_constant, std430) uniform Root { uint word[64]; } root;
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

float scalar(uvec4 d, uint offset) {
    return uintBitsToFloat(word(d, offset));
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

vec4 sampleMap(View view, uvec4 state, vec2 uv) {
    return tap(1u, view, state, vec4(uv, 0, 0), vec4(0), vec4(0), vec4(0), 0);
}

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

float neighborhood(uvec4 bits, uint offset, uvec3 dims, vec3 grid, float power) {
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
                if (all(lessThan(uvec3(x, y, z), dims))) {
                    uint bit = (uint(z) * dims.y + uint(y)) * dims.x + uint(x);
                    uint address = (offset & ~3u) + (bit >> 5) * 4u;
                    uint value = wordAt(9u, bits, address, 0, 0, 0);
                    if ((value & (1u << (bit & 31u))) != 0u) blocked += weight;
                }
                total += weight;
            }
        }
    }
    return fma(-blocked, 1.0 / total, 1.0);
}

float visibility(uvec4 objects, uint object, uint flags, uvec4 materials, vec3 position) {
    uvec4 settings = bufferAt(8, 288);
    if ((flags & 16u) != 0u || (word(settings, 40) & 1u) == 0u || helperInvocationEXT()) return 1.0;
    uint count = word(objects, object);
    if (count == 0u) return 1.0;
    vec3 relative = position - vector(bufferAt(9, CAMERA), 192).xyz;
    uvec4 volumes = bufferAt(8, 2272);
    float radius = max(0.0, scalar(settings, 32));
    for (uint i = 0u; i < count; ++i) {
        uint base = word(objects, object + 4u + 4u * i) * 84u;
        uint offset = word(volumes, base);
        if (offset == 0xffffffffu) continue;
        vec4 a = vector(volumes, base + 4u);
        vec4 b = vector(volumes, base + 20u);
        vec4 c = vector(volumes, base + 36u);
        vec4 bounds = vector(volumes, base + 52u);
        vec3 upper = vector(volumes, base + 68u).xyz;
        uvec3 dims = (floatBitsToUint(bounds.xxx) >> uvec3(0, 10, 20)) & 1023u;
        vec3 size = (upper - bounds.yzw) * (1.0 / vec3(dims));
        vec3 p = relative - vec3(a.w, b.w, c.w);
        vec3 local = fma(a.xyz, vec3(p.x), -bounds.yzw);
        local = fma(b.xyz, vec3(p.y), local);
        local = fma(c.xyz, vec3(p.z), local);
        vec3 grid = local * (1.0 / size);
        if (!all(greaterThanEqual(grid, vec3(0))) || !all(lessThan(grid, vec3(dims)))) {
            vec3 delta = (grid - clamp(grid, vec3(0), vec3(dims))) * size;
            precise float distance = sqrt(fma(delta.z, delta.z, fma(delta.x, delta.x, delta.y * delta.y)));
            if (!(distance <= radius)) continue;
            if (distance > 0.0) return 1.0;
        }
        uint stride = max((materials.y >> 16) & 0x3fffu, 1u);
        uvec4 bits = uvec4(materials.x, materials.y & 65535u, materials.z * stride, materials.w);
        return neighborhood(bits, offset, dims, grid, scalar(settings, 12));
    }
    return 1.0;
}

float dither(vec2 pixel, uint seed) {
    precise vec2 p = fma(vec2(float(seed & 63u)), vec2(uintBitsToFloat(0x40b2d2d8u)), pixel);
    precise float v = fma(p.x, uintBitsToFloat(0x3d897143u), p.y * uintBitsToFloat(0x3bbf4590u));
    return fract(uintBitsToFloat(0x4253ee82u) * fract(v));
}

void main() {
#ifdef PENGVIN_QUAD_MASK
    uvec2 q = uvec2(gl_FragCoord.xy) & 1u;
    if ((root.word[63] & (1u << (q.x + 2u * q.y))) != 0u) demote;
#endif
    uvec4 materials = bufferAt(8, 2752);
    uvec3 slots = tripleAt(0x80009u, materials, 0, root.word[14] & ~3u, 0, 0);
    vec2 uv = uvAndNormal.xy;
    vec4 albedo = sampleMap(imageAt(slots.x), row(16, 1312), uv);
    uvec4 material = bufferAt(10, 0);
    vec4 settings = vector(material, 152);
    if ((settings.y != 0.0 || settings.z != 0.0) && sat(albedo.a) < cutoff(settings)) demote;

    uvec4 objects = bufferAt(8, 800);
    uint prop = word(bufferAt(9, 96), 20);
    uint object = (word(bufferAt(8, 2848), prop * 48u + 36u) & 65535u) * 76u;
    uint flags = word(objects, object + 72u);
    vec3 position = vec3(bitangentAndX.w, positionAndTint.xy);
    float opacity = visibility(objects, object, flags, materials, position) * normalAndFade.y;
    uvec4 frame = bufferAt(8, 1760);
    vec2 pixel = floor(gl_FragCoord.xy) + 0.5;
    vec2 previous = fma(tintAndPrevious.zw, vec2(1.0 / previousW.x), -pixel);
    vec2 velocity = fma(pair(bufferAt(9, JITTER), 68), vec2(0.5), previous);
    float stripe = trunc(10.0 * uv.y);
    if ((flags & 2u) == 0u && floatBitsToUint(settings.x) != 0u) {
        vec2 range = pair(frame, 1512);
        float fade = sat((1.0 / gl_FragCoord.w - range.x) * range.y);
        float cube = (fade * fade) * fade;
        opacity *= fade;
        velocity *= cube;
        stripe *= cube;
    }
    uvec4 alpha = bufferAt(8, 1600);
    float weight = (opacity - 1.0) * scalar(alpha, 608);
    float factor = word(bufferAt(9, 32), 32) != 0u ? -weight : 1.0 + weight;
    vec4 params = vector(material, 128);
    precise float threshold = sat((albedo.a * params.w) * scalar(alpha, 620)) * factor;
    uint seed = ((uint(toInt(stripe)) << 4) | 9u) + word(frame, 1520);
    if (threshold < dither(pixel, seed)) demote;

    vec2 bump = sampleMap(imageAt(slots.z), row(16, 1200), uv).xy;
    vec4 spec = sampleMap(imageAt(slots.y), row(16, 1072), uv);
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
    color = vec4(halfFma(delta.x, amount, albedo.x), halfFma(delta.y, amount, albedo.y),
                 halfFma(delta.z, amount, albedo.z), halfFma(1.0, -roughness, 1.0));
    precise vec3 projected = n * (1.0 / (abs(n.x) + abs(n.y) + abs(n.z)));
    precise vec2 oct = fold(projected.xy, projected.z) * 0.5;
    float retained = unpackHalf2x16(floatBitsToUint(extra)).y;
    normal = vec4(halfFma(1.0, oct.x, 0.5), halfFma(1.0, oct.y, 0.5), halfFma(1.0, -spec.x, 1.0), retained);
    motion = vec4(unpackHalf2x16(packHalf2x16(velocity)), 0, 0);
}
