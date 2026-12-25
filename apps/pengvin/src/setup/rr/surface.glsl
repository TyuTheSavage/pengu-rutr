#include "geometry.glsl"
#include "travel.glsl"

layout(binding = 0) uniform utexture2D signal;
layout(binding = 2) uniform texture2D depth;
layout(binding = 3) uniform texture2D motion;
layout(binding = 4) uniform texture2D normalGloss;
layout(binding = 7, r32f) writeonly uniform image2D linearDepth;
layout(binding = 8, rgba16f) writeonly uniform image2D motionVectors;
layout(binding = 9, rgb10_a2) writeonly uniform image2D normals;

Point surfaceAt(ivec2 q, vec2 invSize) {
    float d = texelFetch(depth, q, 0).x;
    return Point(d > 0.0 ? inverseZ(d) : 0.0, viewRay((vec2(q) + 0.5) * invSize),
                 direction(octahedron(texelFetch(normalGloss, q, 0))));
}

// The motion, the change of depth and the depth it stored.
vec4 storeSurface(ivec2 p, ivec2 q, vec2 invSize, vec2 facing, float roughness) {
    float d = texelFetch(depth, q, 0).x;
    float z = d > 0.0 ? projection.w / (d - projection.z) : 0.0;
    vec2 moved = texelFetch(motion, q, 0).xy * invSize;
    float dz = depthChange(p, (vec2(q) + 0.5) * invSize, moved, z, invSize);
    imageStore(linearDepth, p, vec4(z));
    imageStore(motionVectors, p, vec4(moved, dz, 0.0));
    imageStore(normals, p, vec4(facing, roughness, 0.0));
    return vec4(moved, dz, z);
}

vec4 storeSurface(ivec2 p, ivec2 q, vec2 invSize) {
    vec4 material = texelFetch(normalGloss, q, 0);
    return storeSurface(p, q, invSize, octahedron(material), 1.0 - material.r);
}
