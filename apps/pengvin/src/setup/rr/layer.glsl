#include "geometry.glsl"
#include "travel.glsl"
#define MASK 13
#include "mask.glsl"
#include "reflectance.glsl"
#include "squares.glsl"
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 0) uniform utexture2D rays;
layout(binding = 3) uniform texture2D hit;
layout(binding = 4) uniform texture2D light;
layout(binding = 7, r32f) writeonly uniform image2D linearDepth;
layout(binding = 8, rgba16f) writeonly uniform image2D motionVectors;
layout(binding = 9, rgb10_a2) writeonly uniform image2D normals;
layout(binding = 10, r11f_g11f_b10f) writeonly uniform image2D albedo;
layout(binding = 11, r11f_g11f_b10f) writeonly uniform image2D noisy;

const uint UNTRACED = 1u << 29;
const uint NONE = 0xffffffffu;
const float FAR = 65504.0;

#include "pane.glsl"

Layer layerAt(ivec2 p);
vec2 drift(ivec2 p, vec2 uv, float z, vec2 invSize);

Seen store(float f0, ivec2 size) {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    uint ray = texelFetch(rays, p, 0).x;
    vec3 color = texelFetch(light, p, 0).rgb;
    Layer layer = layerAt(p);
    bool traced = ray != NONE && (ray & UNTRACED) == 0u && layer.facing != 0u && layer.depth > 0.0
        && !any(isnan(color)) && !any(isinf(color));
    float z = traced ? linear(layer.depth) : 0.0;
    if (!(z > 0.01 && z < 5000.0)) {
        imageStore(linearDepth, p, vec4(0.0));
        imageStore(motionVectors, p, vec4(0.0));
        imageStore(normals, p, vec4(0.5, 0.5, 1.0, 0.0));
        imageStore(albedo, p, vec4(0.0));
        imageStore(noisy, p, vec4(0.0));
        return NOTHING;
    }
    vec2 invSize = 1.0 / vec2(size);
    vec2 uv = (vec2(p) + 0.5) * invSize;
    vec2 moved = steady(uv, z) + drift(p, uv, z, invSize);
    vec2 octahedral = octahedronOf(layer);
    vec3 normal = direction(octahedral);
    float facing = clamp(-dot(normal, normalize(viewRay(uv))), 0.0, 1.0);
    float distance = texelFetch(hit, p, 0).x;
    distance = distance > 0.0 && distance < FAR ? distance : FAR;
    imageStore(linearDepth, p, vec4(z));
    imageStore(motionVectors, p, vec4(moved, depthChange(p, uv, moved, z, invSize), z));
    imageStore(normals, p, vec4(octahedral, layer.roughness, 0.0));
    float share = reflectance(f0, layer.roughness * layer.roughness, facing);
    color = max(color, vec3(0.0));
    imageStore(albedo, p, vec4(vec3(share), 1.0));
    imageStore(noisy, p, vec4(packable(color), 1.0));
    return Seen(z, normal, layer.roughness, distance, color * share);
}

void prepare(float f0) {
    ivec2 size = imageSize(noisy);
    if (closed(size, 0u)) {
        ivec2 p = ivec2(gl_GlobalInvocationID.xy);
        Layer layer = layerAt(p);
        imageStore(linearDepth, p, vec4(0.0));
        // The filter leaves out clear glass, but not all that comes after does.
        imageStore(motionVectors, p, vec4(vec3(0.0), layer.facing != 0u && layer.depth > 0.0 ? linear(layer.depth) : 0.0));
        skip(size);
        return;
    }
    square(size, store(f0, size));
}
