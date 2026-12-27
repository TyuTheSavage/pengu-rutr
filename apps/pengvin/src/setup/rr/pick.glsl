#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_samplerless_texture_functions : require
#extension GL_GOOGLE_include_directive : require
#include "glare.glsl"
#include "packable.glsl"
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 0) uniform utexture2D rays;
layout(binding = 1) uniform texture2D depth;
layout(binding = 2) uniform texture2D hit;
layout(binding = 3) uniform texture2D light;
layout(binding = 4, r32ui) writeonly uniform uimage2D pickedRays;
layout(binding = 5, r32f) writeonly uniform image2D pickedDepth;
layout(binding = 6, r16f) writeonly uniform image2D pickedHit;
layout(binding = 7, r11f_g11f_b10f) writeonly uniform image2D pickedLight;
layout(binding = 8) uniform texture2D adapted;
// The first two are those of the projection by which a depth becomes linear.
layout(push_constant) uniform Constants { float offset; float scale; uint turn; Exposure exposure; Weight weight; };

const uint UNTRACED = 1u << 29, NONE = ~0u;

uint luck(uvec3 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z;
    return v.x ^ v.x >> 16u;
}

float linear(ivec2 q) {
    float inverse = (texelFetch(depth, q, 0).x - offset) / scale;
    return inverse > 1e-6 ? 1.0 / inverse : 0.0;
}

bool finite(vec3 c) { return !any(isnan(c)) && !any(isinf(c)); }

#ifdef PART
#include "ratio.glsl"

// Of the pixels that one stands for, one with a ray, another in each frame.
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy), full = textureSize(rays, 0), size = imageSize(pickedRays);
    if (any(greaterThanEqual(p, size))) return;
    ivec2 first = firstOf(p, size, full), span = spanOf(p, size, full), at = span - 1;
    uint best = 0u;
    bool fades = false;
    for (int i = 0; i < span.x * span.y; ++i) {
        ivec2 to = ivec2(i % span.x, i / span.x), q = min(first + to, full - 1);
        uint ray = texelFetch(rays, q, 0).x, own = (luck(uvec3(q, turn)) & 0xffffu) + 1u;
        fades = fades || ray == NONE;
        if (ray != NONE && (ray & UNTRACED) == 0u && own > best) best = own, at = to;
    }
    ivec2 q = min(first + at, full - 1);
    uint ray = texelFetch(rays, q, 0).x;
    float z = linear(q);
    vec3 color = texelFetch(light, q, 0).rgb;
    // The title fades from rays to its own light by chance. The ray stands for all of its square, and the light of the
    // pixels without one counts beside it, or a surface that is half faded would show rays alone.
    if (fades && best > 0u && finite(color)) {
        color = max(color, vec3(0.0));
        float bright = exposure.read * exposure.write, k = glareWeight(exposure, weight, texelFetch(adapted, ivec2(0), 0).x), traced = 0.0;
        if (!(bright > 0.0 && bright < 1e30)) bright = 1.0;
        vec4 own = vec4(0.0);
        for (int i = 0; i < span.x * span.y; ++i) {
            ivec2 other = min(first + ivec2(i % span.x, i / span.x), full - 1);
            if (abs(linear(other) - z) > 0.02 * z) continue;
            vec3 lit = texelFetch(light, other, 0).rgb;
            if (texelFetch(rays, other, 0).x != NONE) traced += 1.0;
            else if (lit != vec3(0.0) && finite(lit)) own += vec4(holdDown(lit / bright, k), 1.0);
        }
        if (own.a > 0.0) color = packable(letGo((holdDown(color, k) * traced + own.rgb) / (traced + own.a), k));
    }
    imageStore(pickedRays, p, uvec4(ray == NONE ? NONE : ray & ~(15u << 24) | placed(at)));
    imageStore(pickedDepth, p, vec4(z));
    imageStore(pickedHit, p, texelFetch(hit, q, 0));
    imageStore(pickedLight, p, vec4(color, 1.0));
}
#else
// The title fades from rays to its own light by chance. The ray stands for all of its square, and the light of the pixels
// without one counts beside it, or a surface that is half faded would show rays alone.
vec3 faded(ivec2 p, uint around[4], float z, vec3 color) {
    float bright = exposure.read * exposure.write, k = glareWeight(exposure, weight, texelFetch(adapted, ivec2(0), 0).x);
    if (!(bright > 0.0 && bright < 1e30)) bright = 1.0;
    float depths[4];
    vec3 lights[4];
    [[unroll]] for (int i = 0; i < 4; ++i) {
        ivec2 q = p * 2 + ivec2(i & 1, i >> 1);
        depths[i] = linear(q);
        lights[i] = texelFetch(light, q, 0).rgb;
    }
    vec4 own = vec4(0.0);
    float traced = 0.0;
    [[unroll]] for (int i = 0; i < 4; ++i) {
        if (abs(depths[i] - z) > 0.02 * z) continue;
        if (around[i] != NONE) traced += 1.0;
        else if (lights[i] != vec3(0.0) && finite(lights[i])) own += vec4(holdDown(lights[i] / bright, k), 1.0);
    }
    return own.a > 0.0 ? packable(letGo((holdDown(color, k) * traced + own.rgb) / (traced + own.a), k)) : color;
}

// Of each four pixels one with a ray, another in each frame.
void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy), size = textureSize(rays, 0);
    if (any(greaterThanEqual(p, imageSize(pickedRays)))) return;
    uint around[4];
    [[unroll]] for (int i = 0; i < 4; ++i) around[i] = texelFetch(rays, min(p * 2 + ivec2(i & 1, i >> 1), size - 1), 0).x;
    uint chance = luck(uvec3(p, turn)), best = 0u;
    // Without any it is the last: `NONE` reads as that one.
    int at = 3;
    bool fades = false;
    [[unroll]] for (int i = 0; i < 4; ++i) {
        uint own = (chance >> 8 * i & 255u) + 1u;
        if (any(greaterThanEqual(p * 2 + ivec2(i & 1, i >> 1), size))) around[i] = UNTRACED;
        fades = fades || around[i] == NONE;
        if (around[i] != NONE && (around[i] & UNTRACED) == 0u && own > best) best = own, at = i;
    }
    ivec2 q = p * 2 + ivec2(at & 1, at >> 1);
    float z = linear(q);
    vec3 color = texelFetch(light, q, 0).rgb;
    if (fades && best > 0u && finite(color)) color = faded(p, around, z, max(color, vec3(0.0)));
    imageStore(pickedRays, p, uvec4(around[at] == NONE ? NONE : around[at] & ~(3u << 24) | uint(at) << 24));
    imageStore(pickedDepth, p, vec4(z));
    imageStore(pickedHit, p, texelFetch(hit, q, 0));
    imageStore(pickedLight, p, vec4(color, 1.0));
}
#endif
