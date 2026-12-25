#version 460
#extension GL_GOOGLE_include_directive : require
#include "pq.glsl"

layout(binding = 0) uniform sampler2D scene;
layout(binding = 1) uniform sampler2D hud;
layout(binding = 2) uniform sampler2D depth;
layout(binding = 3) uniform sampler2D history;
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 colour;

layout(push_constant) uniform View {
    vec4 current[3];
    vec4 previous[3];
    vec4 z;
    float inverse_arm;
    uint width;
    uint height;
} pc;

vec3 project(vec4 rows[3]) {
    vec3 ray = vec3(uv, 1.0);
    return vec3(dot(rows[0].xyz, ray), dot(rows[1].xyz, ray), dot(rows[2].xyz, ray));
}

float inverse_distance(vec2 at) {
    ivec2 size = ivec2(pc.width, pc.height);
    ivec2 pixel = clamp(ivec2((at + pc.z.zw) * size), ivec2(0), size - 1);
    float d = texelFetch(depth, pixel, 0).r;
    return clamp(d * pc.z.x + pc.z.y, 0.0, 10.0);
}

float margin(vec2 p) {
    vec2 edge = min(p, 1.0 - p);
    return min(edge.x, edge.y);
}

vec2 compress_edges(vec2 p) {
    vec2 shift = max(abs(p - uv), vec2(1e-6));
    vec2 toward = sign(p - uv);
    vec2 room = 0.5 - toward * (uv - 0.5);
    vec2 t = clamp(room / (3.0 * shift), 0.0, 1.0);
    return mix(uv, p, t * (2.0 - t));
}

vec3 sample_scene() {
    if (pc.z.x == 0.0) {
#ifdef HDR
        return textureLod(scene, uv, 0.0).rgb;
#else
        return texelFetch(scene, ivec2(gl_FragCoord.xy), 0).rgb;
#endif
    }
    vec3 ray = project(pc.current);
    vec2 rotated = ray.xy / max(ray.z, 0.001);
    vec3 origin = vec3(pc.current[0].w, pc.current[1].w, pc.current[2].w);
    vec2 offset = origin.xy - rotated * origin.z;
    vec2 next = rotated;
    if (pc.inverse_arm > 0.0) {
        float q = inverse_distance(rotated);
        for (int i = 5; i > 0; --i) {
            float probe = float(i * i) * (1.0 / 25.0) * pc.inverse_arm;
            if (probe < q * 0.8) break;
            float front = inverse_distance(rotated + offset * probe);
            if (front > q && abs(inverse_distance(rotated + offset * front) - front) < front * 0.08) {
                q = front;
                break;
            }
        }
        vec2 at = rotated + offset * q;
        float refined = inverse_distance(at);
        next = rotated + offset * refined;
        if (abs(refined - q) > 0.08 * max(q, refined)) {
            float check = inverse_distance(next);
            if (abs(check - refined) > abs(refined - q) * 0.5) {
                float near = max(q, refined);
                float far = min(q, refined);
                float split = (near + far) * 0.5;
                for (int i = 0; i < 5; ++i) {
                    float mid = (near + far) * 0.5;
                    if (inverse_distance(rotated + offset * mid) < split) near = mid;
                    else far = mid;
                }
                next = rotated + offset * near + 2.0 * offset / max(length(offset), 1e-8) / vec2(textureSize(scene, 0));
            }
        }
    }
    vec2 safe = compress_edges(next);
    if (margin(next) < 0.025 && pc.previous[2].z != 0.0) {
        vec3 old = project(pc.previous);
        vec2 prior = old.xy / max(old.z, 0.001);
        float valid = smoothstep(0.0, 0.008, margin(prior)) * (1.0 - smoothstep(0.004, 0.025, margin(next)));
        if (valid > 0.0) {
            vec3 here = textureLod(scene, mix(safe, next, valid), 0.0).rgb;
            vec3 there = textureLod(history, prior, 0.0).rgb;
            return mix(here, there, valid * (1.0 - smoothstep(0.0, 0.004, margin(next))));
        }
    }
    return textureLod(scene, safe, 0.0).rgb;
}

void main() {
    vec3 rgb = sample_scene();
    vec4 layer = texelFetch(hud, ivec2(gl_FragCoord.xy), 0);
#ifdef PACED
    if (dot(layer, layer) > 0.0) rgb = encode_pq(layer.rgb + decode_pq(rgb) * (1.0 - layer.a));
#elif defined(HDR)
    rgb = encode_pq(layer.rgb + rgb * (1.0 - layer.a));
#else
    rgb = layer.rgb + rgb * (1.0 - layer.a);
#endif
    colour = vec4(rgb, 1.0);
}
