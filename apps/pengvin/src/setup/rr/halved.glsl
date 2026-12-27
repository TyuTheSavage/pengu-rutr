#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_samplerless_texture_functions : require
#extension GL_GOOGLE_include_directive : require
#include "glare.glsl"
#define MORE_CONSTANTS Exposure exposure;
#include "geometry.glsl"
#include "travel.glsl"
#define MASK 13
#include "mask.glsl"
const int REACH = 2;
const int SIDE = 8 + 2 * REACH;
// Apart, or the pixels of a group wait for each other to read them.
// The first has one over the distance of the hit, or 0 without light.
shared vec4 lit[SIDE * SIDE], facing[SIDE * SIDE], places[SIDE * SIDE];
// Their room serves the squares after it.
#define FACINGS facing
#define APART lit
#include "squares.glsl"
#extension GL_KHR_shader_subgroup_vote : require
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 0) uniform utexture2D rays;
layout(binding = 3) uniform texture2D motion;
layout(binding = 5) uniform texture2D hit;
layout(binding = 6) uniform texture2D light;
layout(binding = 7, r32f) writeonly uniform image2D linearDepth;
layout(binding = 8, rgba16f) writeonly uniform image2D motionVectors;
layout(binding = 9, rgb10_a2) writeonly uniform image2D normals;
layout(binding = 10, r11f_g11f_b10f) writeonly uniform image2D albedo;
layout(binding = 11, r11f_g11f_b10f) writeonly uniform image2D noisy;
layout(binding = 15) uniform texture2D adapted;

// What the filter was given for a pixel, with its depth.
layout(binding = 22) uniform texture2D before;
layout(binding = 23, rgba16f) writeonly uniform image2D after;

const uint UNTRACED = 1u << 29, NONE = ~0u;
// How much of a pixel's light is that of its new ray.
const float FRESH = 0.25;
const float FULL = 50.0;
const float SOFT = 0.1;
const float FAR = 65504.0;
// One over the distance of light the title has without a ray.
const float UNKNOWN = 0.25 / FAR;
// How much of the average a mirror takes while what it shows moves over it, and from how many pixels a frame.
const float KEEP = 0.6;
// How far the directions around a pixel stray where it is no longer a mirror, however smooth.
const vec2 BUMPY = vec2(0.03, 0.07);
const vec2 SLIDING = vec2(0.5, 4.0);
const vec2 FOLLOWED = vec2(0.25, 0.40);

struct Surface {
    float depth;
    vec2 octahedral;
    float roughness;
    vec4 top;
};

#ifdef PANE
// Glass is a mirror: it keeps to its own rays.
const float SHARE = 5.0;
// Its rays are far apart: what lies between two is a blend of them, or edges come out in steps.
const float EVEN = 1.0;
#include "reflectance.glsl"
#include "pane.glsl"
layout(binding = 1) uniform utexture2D surfaces;
layout(binding = 2) uniform texture2D scene;

Surface surfaceAt(ivec2 p, ivec2 q) {
    Layer layer = layerOf(texelFetch(surfaces, q, 0).xy);
    return Surface(layer.facing != 0u && layer.depth > 0.0 ? linear(layer.depth) : 0.0, octahedronOf(layer), layer.roughness, vec4(0.0));
}

vec3 reflects(Surface own, ivec2 q, vec2 uv) {
    return vec3(reflectance(0.04, own.roughness * own.roughness, clamp(-dot(direction(own.octahedral), normalize(viewRay(uv))), 0.0, 1.0)));
}

vec2 movement(Surface own, ivec2 q, vec2 uv, vec2 invSize) {
    return own.depth > 0.0 ? steady(uv, own.depth) + drift(texelFetch(scene, q, 0).x, texelFetch(motion, q, 0).xy, uv, own.depth, invSize) : vec2(0.0);
}
#else
const float SHARE = 50.0;
const float EVEN = SOFT;
#include "coat.glsl"
layout(binding = 1) uniform texture2D specular;
layout(binding = 2) uniform texture2D depth;
layout(binding = 4) uniform texture2D normalGloss;
layout(binding = 14) uniform texture2D reflecting;
layout(binding = 24) uniform texture2D title;
layout(binding = 25) uniform texture2D scene;

Surface surfaceAt(ivec2 p, ivec2 q) {
    vec4 top = texelFetch(reflecting, q, 0);
    // Where it has no ray, the title leaves what was in the memory before.
    float z = texelFetch(depth, p, 0).x;
    if (texelFetch(rays, p, 0).x == NONE) z = 0.0;
    if (z <= 0.0) {
        float inverse = inverseZ(texelFetch(scene, q, 0).x);
        z = inverse > 0.0 ? 1.0 / inverse : 0.0;
    }
    return Surface(z, octahedron(top.argb), top.a, top);
}

vec3 reflects(Surface own, ivec2 q, vec2 uv) {
    return reflectedShare(own.top, texelFetch(normalGloss, q, 0).r, texelFetch(specular, q, 0).rgb, uv);
}

vec2 movement(Surface own, ivec2 q, vec2 uv, vec2 invSize) { return texelFetch(motion, q, 0).xy * invSize; }
#endif

struct Ray {
    vec3 color;
    float depth;
    vec3 normal;
    float roughness;
    vec3 place;
    float distance;
};

#ifdef PART
#include "ratio.glsl"
ivec2 chosen(ivec2 p, uint ray) { return chosenOf(p, ray, imageSize(noisy), textureSize(motion, 0)); }
#else
ivec2 chosen(ivec2 p, uint ray) { return p * 2 + ivec2(uvec2(ray >> 24, ray >> 25) & 1u); }
#endif
bool within(float z) { return z > 0.01 && z < 5000.0; }

Ray load(ivec2 p, ivec2 size, float k, float scale) {
    Ray none = Ray(vec3(0.0), 0.0, vec3(0.0), 0.0, vec3(0.0), 0.0);
    if (any(lessThan(p, ivec2(0))) || any(greaterThanEqual(p, size))) return none;
    uint ray = texelFetch(rays, p, 0).x;
    ivec2 q = chosen(p, ray);
#ifdef PANE
    if ((ray & UNTRACED) != 0u) return none;
    vec3 color = texelFetch(light, p, 0).rgb;
#else
    // Where it wants no ray, the title has the light of the few around, weighed by the surface.
    if (ray != NONE && (ray & UNTRACED) != 0u) return none;
    vec3 color = texelFetch(light, p, 0).rgb;
#endif
    float distance = texelFetch(hit, p, 0).x;
    Surface own = surfaceAt(p, q);
#ifndef PANE
    if (ray == NONE) {
        color = texelFetch(title, q, 0).rgb / scale;
        if (color == vec3(0.0)) return none;
    }
#endif
    if (!within(own.depth) || any(isnan(color)) || any(isinf(color))) return none;
    return Ray(holdDown(max(color, vec3(0.0)), k), own.depth, direction(own.octahedral), own.roughness,
               viewRay((vec2(q) + 0.5) / vec2(textureSize(motion, 0))) * own.depth, ray == NONE ? 0.0 : distance);
}

struct Light {
    vec3 color;
    float distance, share;
    // One over how far what the rays around show is, 0 for the sky and below without any.
    float nearness;
    // How the surface turns over a meter along itself.
    vec3 bend;
    // The same with its bumps, any way.
    float rugged;
    // The range of what they show.
    vec3 low, high;
};

// The title sends a ray from few of the pixels that reflect. The others take the light of the rays around them that left
// the same surface, or the filter would see holes.
Light gathered(int middle, vec3 normal, float roughness, vec3 place, float z, vec3 a, vec3 b) {
    vec4 sum = vec4(0.0);
    vec2 known = vec2(0.0);
    vec3 spaced = vec3(1e-7, 0.0, 1e-7);
    vec4 turned = vec4(0.0);
    vec4 mean = vec4(0.0);
    vec3 square = vec3(0.0);
    float bumps = 0.0, distance = 0.0, own = dot(normal, place), soft = mix(SOFT, EVEN, mirror(roughness));
    // What only a surface smooth enough to follow its picture, and only a mirror, is asked for.
#ifdef PANE
    const bool followed = false, clear = false;
#else
    const bool followed = subgroupAny(roughness < FOLLOWED.y), clear = subgroupAny(roughness < 0.08);
#endif
    [[unroll]] for (int y = -REACH; y <= REACH; ++y)
        [[unroll]] for (int x = -REACH; x <= REACH; ++x) {
            int at = middle + y * SIDE + x;
            vec4 light = lit[at], other = facing[at], there = places[at];
            float level = max(abs(dot(normal, there.xyz) - own), abs(there.w - dot(other.xyz, place))) / z * 200.0;
            float unlike = max(1.0 - dot(normal, other.xyz), 0.0) * 200.0 + abs(roughness - other.w) * 20.0;
            float apart = float(x * x + y * y) + soft;
            float same = light.a > 0.0 ? exp2(-level - unlike) : 0.0, weight = same / (apart * apart);
            sum += vec4(light.rgb, 1.0) * weight;
            if (clear) {
                mean += vec4(light.rgb, 1.0) * same;
                square += light.rgb * light.rgb * same;
            }
            if (followed) {
                vec3 turn = other.xyz - normal, away = there.xyz - place;
                vec2 to = vec2(dot(away, a), dot(away, b));
                bumps += dot(turn, turn) * same;
                spaced += vec3(to.x * to.x, to.x * to.y, to.y * to.y) * same;
                turned += vec4(dot(turn, a) * to, dot(turn, b) * to) * same;
            }
            distance += light.a * weight;
            if (light.a > UNKNOWN) known += vec2(light.a, 1.0) * weight;
        }
    if (sum.a < 1e-4) return Light(vec3(0.0), 0.0, 0.0, -1.0, vec3(0.0), 0.0, vec3(0.0), vec3(0.0));
    mean.rgb /= max(mean.a, 1e-30);
    vec3 wide = sqrt(max(square / max(mean.a, 1e-30) - mean.rgb * mean.rgb, vec3(0.0)));
    // The least squares fit of the turn to the way.
    vec3 inverse = vec3(spaced.z, -spaced.y, spaced.x) / (spaced.x * spaced.z - spaced.y * spaced.y);
    vec4 bend = vec4(dot(turned.xy, inverse.xy), dot(turned.xy, inverse.yz), dot(turned.zw, inverse.xy), dot(turned.zw, inverse.yz));
    return Light(sum.rgb / sum.a, min(sum.a / distance, FAR), min(sum.a * soft * soft * SHARE, 1.0), known.y > 0.0 ? known.x / known.y : -1.0, vec3(bend.x, 0.5 * (bend.y + bend.z), bend.w), sqrt(bumps / (spaced.x + spaced.z)), mean.rgb - wide, mean.rgb + wide);
}

// How far the directions of a surface stray from one steady bend, from those on opposite sides. Without any there, far.
float bumps(ivec2 at, vec3 normal, vec3 place, float z) {
    float own = dot(normal, place), strays = 5e-4, all = 0.05;
    [[unroll]] for (int i = 0; i < 4; ++i) {
        int to = i < 3 ? SIDE + i - 1 : 1, middle = at.y * SIDE + at.x;
        vec3 stray = facing[middle + to].xyz + facing[middle - to].xyz - 2.0 * normal;
        float off = abs(dot(normal, places[middle + to].xyz) - own) + abs(dot(normal, places[middle - to].xyz) - own);
        float weight = min(lit[middle + to].a, lit[middle - to].a) > 0.0 ? exp2(-off / z * 200.0) : 0.0;
        strays += 0.5 * dot(stray, stray) * weight;
        all += weight;
    }
    return sqrt(strays / all);
}

// The filter expects light for every pixel in every frame, and the title has a ray for one in eight.
vec4 steadied(ivec2 p, ivec2 size, vec2 moved, float z, float k, Light now, float clear, float slides) {
    vec2 at = vec2(p) + moved * vec2(size);
    ivec2 corner = ivec2(floor(at));
    vec2 f = at - vec2(corner);
    vec4 sum = vec4(0.0);
    [[unroll]] for (int i = 0; i < 4; ++i) {
        ivec2 offset = ivec2(i & 1, i >> 1), q = corner + offset;
        vec4 old = texelFetch(before, q, 0);
        vec2 share = mix(1.0 - f, f, vec2(offset));
        if (restarted == 0u && all(greaterThanEqual(q, ivec2(0))) && all(lessThan(q, size)) && old.a > 0.0 && abs(old.a - z) <= 0.02 * z)
            sum += vec4(holdDown(old.rgb, k), 1.0) * share.x * share.y;
    }
    if (sum.a <= 0.01) return vec4(now.color, now.share);
    // What a mirror shows does not move with it, and what it showed before would smear.
    vec3 old = sum.rgb / sum.a;
    old = mix(old, clamp(old, min(now.low, now.color), max(now.high, now.color)), slides);
    float share = mix(now.share * FRESH, min(now.share * FULL, 1.0), clear * min(length(moved * vec2(size)), 1.0));
    return vec4(mix(old, now.color, share), 1.0);
}

Seen store(ivec2 p, ivec2 size, float k) {
    uint ray = texelFetch(rays, p, 0).x;
    ivec2 q = chosen(p, ray);
    Surface own = surfaceAt(p, q);
    float z = own.depth;
    vec2 invSize = 1.0 / vec2(textureSize(motion, 0));
    vec2 uv = (vec2(q) + 0.5) * invSize;
    vec3 normal = direction(own.octahedral), place = viewRay(uv) * z;
    ivec2 middle = ivec2(gl_LocalInvocationID.xy) + REACH;
    vec4 traced = lit[middle.y * SIDE + middle.x];
    vec3 a, b;
    along(normal, a, b);
    Light lit = within(z) ? gathered(middle.y * SIDE + middle.x, normal, own.roughness, place, z, a, b) : Light(vec3(0.0), 0.0, 0.0, -1.0, vec3(0.0), 0.0, vec3(0.0), vec3(0.0));
#ifndef PANE
    // A few smooth pixels among rough ones, as at the edge of a puddle, are no mirror: their rays go all ways.
    if (own.roughness < 0.1) own.roughness = max(own.roughness, 0.1 * smoothstep(BUMPY.x, BUMPY.y, bumps(ivec2(gl_LocalInvocationID.xy) + REACH, normal, place, z)));
#endif
    vec2 moved = movement(own, q, uv, invSize);
    float change = depthChange(p, uv, moved, z, invSize);
    float follows = 0.0, slides = 0.0;
#ifndef PANE
    // A rough surface shows no picture to follow.
    follows = lit.nearness >= 0.0 ? 1.0 - smoothstep(FOLLOWED.x, FOLLOWED.y, own.roughness) : 0.0;
    if (follows > 0.0) {
        // The ray of a mirror shows just what is there. Those of others are spread, by its bumps too, which brings it closer.
        float flawed = smoothstep(0.08, 0.16, own.roughness);
        float nearness = mix(traced.a > UNKNOWN ? traced.a : lit.nearness, lit.nearness + 2.0 * max(lit.rugged - 0.05, 0.0), flawed);
        vec3 was = sight(uv + moved) * (z + change);
        vec3 thing = earlier(sight(uv) * z) + facedBefore(reflect(normalize(place), normal)) / max(nearness, 1.0 / FAR);
        vec3 from = mix(was, shownFrom(was, thing, facedBefore(normal), facedBefore(a), facedBefore(b), lit.bend), follows);
        vec2 own = moved;
        moved = from.xy / from.z / projection.xy * vec2(0.5, -0.5) + 0.5 - uv;
        change = from.z - z;
        slides = follows * smoothstep(SLIDING.x, SLIDING.y, length((moved - own) / invSize));
    }
#endif
    float clear = mirror(own.roughness);
    vec4 color = within(z) ? steadied(p, size, moved, z + change, k, lit, clear * (1.0 - follows), slides * clear) : vec4(lit.color, lit.share);
    if (color.a <= 0.0) {
        imageStore(after, p, vec4(0.0));
        imageStore(linearDepth, p, vec4(0.0));
        imageStore(motionVectors, p, vec4(0.0));
        imageStore(normals, p, vec4(0.5, 0.5, 1.0, 0.0));
        imageStore(albedo, p, vec4(0.0));
        imageStore(noisy, p, vec4(0.0));
        return NOTHING;
    }
    // Without the exposure, which moves: held down for another one it would come out far too bright.
    imageStore(after, p, vec4(min(letGo(color.rgb, k), vec3(FAR)), z));
    vec3 share = reflects(own, q, uv);
    imageStore(linearDepth, p, vec4(z));
    imageStore(motionVectors, p, vec4(moved, change, lit.nearness));
    imageStore(normals, p, vec4(own.octahedral, own.roughness, 0.0));
    imageStore(albedo, p, vec4(share, 1.0));
    // The pass that enlarges the picture puts each ray of a mirror where it was traced.
    imageStore(noisy, p, vec4(packable(traced.a > 0.0 ? mix(color.rgb, traced.rgb, clear * (1.0 - KEEP * slides)) : color.rgb), 1.0));
    return Seen(z, normal, own.roughness, lit.distance, color.rgb * share);
}

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    ivec2 size = imageSize(noisy);
    Seen seen = NOTHING;
    if (closed(size, 0u)) {
        imageStore(linearDepth, p, vec4(0.0));
        imageStore(after, p, vec4(0.0));
        if (closed(size, 2u)) {
            skip(size);
            return;
        }
    } else {
        ivec2 corner = ivec2(gl_WorkGroupID.xy) * 8 - REACH;
        Weight weight = Weight(floatBitsToUint(vec2(right.w, up.w)));
        float k = glareWeight(exposure, weight, texelFetch(adapted, ivec2(0), 0).x);
        float scale = exposure.read * exposure.write;
        if (!(scale > 0.0 && scale < 1e30)) scale = 1.0;
        [[loop]] for (uint i = gl_LocalInvocationIndex; i < uint(SIDE * SIDE); i += 64u) {
            Ray ray = load(corner + ivec2(i % uint(SIDE), i / uint(SIDE)), size, k, scale);
            lit[i] = vec4(ray.color, ray.depth <= 0.0 ? 0.0 : ray.distance == 0.0 ? UNKNOWN : 1.0 / (ray.distance > 0.0 && ray.distance < FAR ? ray.distance : FAR));
            facing[i] = vec4(ray.normal, ray.roughness);
            places[i] = vec4(ray.place, dot(ray.normal, ray.place));
        }
        barrier();
        seen = store(p, size, k);
        barrier();
    }
    square(size, seen);
}
