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
spirv_instruction(set = "RADV.raw_desc", id = 3) vec4 query(uint flags, View view, uvec4 state, vec4 uv);
spirv_instruction(set = "RADV.raw_desc", id = 7) uint wordAt(uint flags, uvec4 desc, uint offset, uint scalarOffset, uint index, uint base);
spirv_instruction(set = "RADV.raw_desc", id = 7) uvec2 pairAt(uint flags, uvec4 desc, uint offset, uint scalarOffset, uint index, uint base);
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

float inverseLength(vec3 v) {
    return inversesqrt(fma(v.x, v.x, fma(v.z, v.z, v.y * v.y)));
}

vec2 fold(vec2 xy, float z) {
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

layout(location = 0) in vec4 previousAndUV;
layout(location = 1) in vec4 positionAndW;
layout(location = 2) flat in vec4 packedVertex;
layout(location = 4) in f16vec4 low;
layout(location = 5) in f16vec4 high;
layout(location = 0) out vec4 color;
layout(location = 1) out vec4 normal;
layout(location = 2) out vec4 motion;

float dither(uvec4 frame, vec2 pixel) {
    float phase = float((word(frame, 1520) + 9u) & 63u);
    precise vec2 p = fma(vec2(phase), vec2(uintBitsToFloat(0x40b2d2d8u)), pixel);
    precise float v = fma(p.x, uintBitsToFloat(0x3d897143u), p.y * uintBitsToFloat(0x3bbf4590u));
    return fract(uintBitsToFloat(0x4253ee82u) * fract(v));
}

vec3 worldNormal(vec2 map, float scale, float blend) {
    vec2 oct = fma(unpackHalf2x16(floatBitsToUint(packedVertex.z)), vec2(2), vec2(-1));
    precise float nz = (1.0 - abs(oct.x)) - abs(oct.y);
    float edge = sat(-nz);
    vec3 vertex = vec3(oct + mix(vec2(edge), vec2(-edge), greaterThanEqual(oct, vec2(0))), nz);
    vec3 n = vec3(low.x, high.x, low.y);
    vec3 t = vec3(low.z, high.z, low.w);
    float signB = unpackHalf2x16(floatBitsToUint(packedVertex.w)).y;
    precise vec3 b = fma(-n.yzx, t.zxy, n.zxy * t.yzx) * signB;
    vec2 xy = fma(map, vec2(2), vec2(-1));
    float z2 = max(uintBitsToFloat(0x38d1b717u), fma(-xy.x, xy.x, fma(-xy.y, xy.y, 1.0)));
    float z = uintBitsToFloat((floatBitsToUint(z2) >> 1) + 0x1fbd1df5u);
    precise vec3 mapped = fma(scale * b, vec3(xy.y), (scale * t) * xy.x);
    mapped = fma(vec3(z), gl_FrontFacing ? n : -n, mapped);
    vec3 delta = fma(vertex, vec3(inverseLength(vertex)), -mapped);
    vec3 mixed = fma(delta, vec3(sat(float(high.y) + blend)), mapped);
    return mixed * inverseLength(mixed);
}

vec3 tint(vec3 rgb, float mask, float gain, uint flags) {
    vec3 dye = vec3(unpackHalf2x16(floatBitsToUint(packedVertex.x)), unpackHalf2x16(floatBitsToUint(packedVertex.y)).x);
    if ((flags & 1u) == 0u || floatBitsToUint(gain) == 0u) {
        return rgb * fma(dye, vec3(gain), vec3(1.0 - gain));
    }
    float y = fma(rgb.x, 0.2125, fma(rgb.z, 0.0721, rgb.y * 0.7154));
    float amount = sat((16.0 * gain) * y);
    return fma(fma(dye, vec3(amount), -rgb), vec3(mask), rgb);
}

void main() {
#ifdef PENGVIN_QUAD_MASK
    uvec2 q = uvec2(gl_FragCoord.xy) & 1u;
    if ((root.word[63] & (1u << (q.x + 2u * q.y))) != 0u) demote;
#endif
    uvec4 frame = bufferAt(8, 1760);
    vec2 pixel = floor(gl_FragCoord.xy) + 0.5;
    float threshold = dither(frame, pixel);
    float fade = unpackHalf2x16(floatBitsToUint(packedVertex.y)).y;
    if (fade * fade < threshold) demote;
    uvec4 material = bufferAt(10, 0);
    if (word(material, 200) != 0u) {
        vec2 range = pair(frame, 1512);
        if (sat((1.0 / gl_FragCoord.w - range.x) * range.y) < threshold) demote;
    }

    uvec4 slots = rowAt(0x80009u, bufferAt(8, 2752), 0, root.word[14] & ~3u, 0, 0);
    View base = imageAt(slots.x);
    uvec4 diffuseState = row(16, 1312);
    uvec4 surfaceState = row(16, 1072);
    vec2 uv = previousAndUV.zw;
    float lod = query(0x11u, base, diffuseState, vec4(uv, 0, 0)).x;
    vec4 albedo = sampleMap(base, diffuseState, uv);
    vec3 spec = sampleMap(imageAt(slots.y), surfaceState, uv).xyz;
    vec2 bump = sampleMap(imageAt(slots.z), surfaceState, uv).xy;
    uvec4 alpha = bufferAt(8, 1600);
    vec2 opacity = pair(material, 184);
    precise float coverage = sat((opacity.x * albedo.a) * scalar(alpha, 628));
    if (lod <= 0.0 ? 2.0 * coverage < threshold : coverage < scalar(alpha, 12)) demote;

    uvec4 instance = bufferAt(8, 2528);
    float blend = scalar(instance, 24);
    vec3 n = worldNormal(bump, scalar(material, 44), blend >= 0.0 ? blend : scalar(material, 176));
    vec3 view = positionAndW.xyz + vector(bufferAt(9, 288), 192).xyz;
    view *= inverseLength(view);
    precise float grazing = 1.0 - sat(fma(-view.x, n.x, fma(-view.y, n.y, -view.z * n.z)));
    float g2 = grazing * grazing;
    float g4 = g2 * g2;
    float roughness = sat(float(high.w) + spec.y);
    float extra = fma(1.0 + scalar(material, 256), roughness, -roughness);
    roughness = fma((g4 * g4) * g2, extra, roughness);
    precise float variance = normalVariance(n) * uintBitsToFloat(0x3e22f983u) * (1.0 + scalar(frame, 1568));
    float smoothness = 1.0 - sat(roughness + sqrt(min(0.18, variance)));
    vec3 rgb = tint(albedo.rgb, spec.z, opacity.y, word(instance, 0));
    color = vec4(unpackHalf2x16(packHalf2x16(rgb.xy)), unpackHalf2x16(packHalf2x16(vec2(rgb.z, smoothness))));
    vec3 projected = n * (1.0 / (abs(n.x) + abs(n.y) + abs(n.z)));
    vec2 oct = fold(projected.xy, projected.z) * 0.5;
    float retained = unpackHalf2x16(floatBitsToUint(fma(2.0, bump.y, -1.0))).y;
    normal = vec4(halfFma(1.0, oct.x, 0.5), halfFma(1.0, oct.y, 0.5), halfFma(1.0, -spec.x, 1.0), retained);
    vec2 delta = fma(previousAndUV.xy, vec2(1.0 / positionAndW.w), -pixel);
    vec2 size = pair(bufferAt(9, 128), 68);
    motion = vec4(halfFma(size.x, 0.5, delta.x), halfFma(size.y, 0.5, delta.y), 0, 0);
}
