#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_samplerless_texture_functions : require
#extension GL_GOOGLE_include_directive : require
#include "glare.glsl"
#define MORE_CONSTANTS Exposure exposure;
#include "geometry.glsl"
#include "light.glsl"
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 0) uniform texture2D filtered;
layout(binding = 1) uniform texture2D normals;
layout(binding = 2) uniform texture2D cleanDepth;
layout(binding = 3) uniform utexture2D rays;
layout(binding = 4) uniform texture2D before;
layout(binding = 5, r32ui) writeonly uniform uimage2D reflection;
layout(binding = 7, rgba16f) writeonly uniform image2D after;
layout(binding = 8) uniform texture2D sceneDepth;
layout(binding = 9) uniform texture2D noisy;
layout(binding = 10) uniform texture2D adapted;
layout(binding = 13) uniform texture2D motion;

const uint UNTRACED = 1u << 29, NONE = ~0u;
// SHARP is the same for the rays of a mirror, SPARE what light from around them counts beside them, and WIDE how far from
// what they show its last frames may be. The rays of glass are too far apart to show it sharper than this without steps.
#ifdef PANE
const float NARROW = 1.2, SHARP = 1.5, SPARE = 2.0, WIDE = 1.5;
#else
const float NARROW = 2.5, SHARP = 8.0, SPARE = 0.05, WIDE = 1.0;
#endif
// One pixel in so many is traced where the filter has all it needs.
const float ENOUGH = 12.0;
const float LONGEST = 16.0;
// The title turns its rays through 32 frames. What a rough surface shows is vague enough to wait for all of them.
const float LONGEST_ROUGH = 32.0;
const float SLIDE = 4.0, SLIDE_ROUGH = 24.0;
// The same for a mirror, whose last frames are held to what its rays show now.
#ifdef PANE
const float LONGEST_CLEAR = 12.0;
#else
const float LONGEST_CLEAR = 8.0;
#endif
const float SLIDE_CLEAR = 64.0;
// By how much the normal turns from one texel to the next on a surface so round that what it shows lies almost on it, and
// moves with it: a pole, not the body of a car.
const vec2 ROUND = vec2(0.04, 0.10);
const float SLIDE_ROUND = 64.0;
// Rougher surfaces show no picture that could be followed.
const vec2 FOLLOWED = vec2(0.25, 0.40);
const float SLIDE_FOLLOWED = 64.0;
const int SPAN = 1;
// How far around a pixel rays tell what its last frames may show. Glass has fewer.
#ifdef PANE
const int BOX = 2;
#else
const int BOX = 1;
#endif
const int SIDE = 8 + 2 * BOX;
const int WIDTH = 2 * SPAN + 1, COUNT = WIDTH * WIDTH;

// So rough that a pixel is unlike any other.
const float NOTHING = 1e9;

struct Near {
    // The filter's light, where it has any. The last is 1, and more with a ray by where in the square it was traced.
    vec4 color;
    // The normal, and how far along it from the camera the surface lies.
    vec4 plane;
    // With the roughness.
    vec4 place;
    // The title's own light. For glass, one over how far what a ray shows is, or 0 without one.
    vec4 own;
};
// Apart, or the pixels of a group wait for each other to read them.
shared vec4 colors[SIDE * SIDE], planes[SIDE * SIDE], places[SIDE * SIDE], owns[SIDE * SIDE];

#ifdef PANE
#include "pane.glsl"
layout(binding = 6) uniform utexture2D surfaces;
// How far from the glass what a ray shows is, below 0 for the sky.
const float FAR = 65504.0;
layout(binding = 12) uniform texture2D hits;
layout(binding = 14) uniform texture2D surfaced;
#define MASK 11

bool inside(ivec2 q, ivec2 size) { return all(greaterThanEqual(q, ivec2(0))) && all(lessThan(q, size)); }
#else
layout(binding = 6) uniform texture2D reflecting;
layout(binding = 11) uniform texture2D depth;
layout(binding = 12) uniform texture2D title;
// How the surface moved and how much closer it was. The last is one over how far from it what it shows is, 0 for the sky and
// below without a ray.
layout(binding = 15) uniform texture2D surfaced;
// It fades from rays to its own light by chance: each pixel takes both by how many around it have a ray.
#define TAPS unroll
#include "traced.glsl"
#define MASK 14
#ifdef WHOLE
// The title traces every pixel, of which `rays` has one in four.
layout(binding = 16) uniform utexture2D wholes;
// How much each pixel is among others as smooth.
float among[4] = {1.0, 1.0, 1.0, 1.0};
#endif
#endif
#include "mask.glsl"

struct Surface {
    float z, inverse;
    vec3 normal;
    float roughness;
};

Surface surfaceAt(ivec2 q) {
#ifdef PANE
    Layer layer = layerOf(texelFetch(surfaces, q, 0).xy);
    float inverse = layer.facing != 0u ? inverseZ(layer.depth) : 0.0;
    return Surface(1.0 / inverse, inverse, direction(octahedronOf(layer)), layer.roughness);
#else
    vec4 top = texelFetch(reflecting, q, 0);
    float inverse = inverseZ(texelFetch(sceneDepth, q, 0).x);
    return Surface(1.0 / inverse, inverse, direction(octahedron(top.argb)), top.a);
#endif
}

vec3 rayOf(ivec2 q) { return viewRay((vec2(q) + 0.5) / vec2(imageSize(reflection))); }

// The title's own light at a pixel, without the exposure it has in it already. Along an edge it leaves some empty.
vec4 lit(vec3 color, float k, float scale) {
#ifdef PANE
    return vec4(0.0);
#else
    return any(isnan(color)) || any(isinf(color)) || color == vec3(0.0) ? vec4(0.0) : vec4(holdDown(color / scale, k), 1.0);
#endif
}

#ifdef WHOLE
// The title leaves the light of a ray in the place of its own.
vec4 brought(vec3 color, uint ray, float k) {
    if (ray == NONE || (ray & UNTRACED) != 0u) return vec4(0.0);
    return any(isnan(color)) || any(isinf(color)) ? vec4(0.0) : vec4(holdDown(max(color, vec3(0.0)), k), 1.0);
}
#endif

Near nearOf(vec4 color, vec3 normal, float roughness, vec3 place, vec4 own) {
    return Near(color, vec4(normal, dot(normal, place)), vec4(place, roughness), own);
}

Near load(ivec2 p, float k, float scale) {
    Near none = Near(vec4(0.0), vec4(0.0), vec4(vec3(0.0), NOTHING), vec4(0.0));
    if (any(lessThan(p, ivec2(0))) || any(greaterThanEqual(p, textureSize(cleanDepth, 0)))) return none;
    float z = texelFetch(cleanDepth, p, 0).x;
    uint ray = texelFetch(rays, p, 0).x;
    vec3 guide = texelFetch(normals, p, 0).xyz, clean = texelFetch(filtered, p, 0).rgb;
#ifndef PANE
    vec3 raw = texelFetch(noisy, p, 0).rgb;
#endif
    ivec2 q = p * 2 + ivec2(uvec2(ray >> 24, ray >> 25) & 1u);
#ifndef PANE
    // Too far from any ray for the filter, but the title has light of its own.
    if (z <= 0.0 && ray == NONE) {
        Surface top = surfaceAt(q);
        return top.inverse > 0.0 ? nearOf(vec4(0.0), top.normal, top.roughness, rayOf(q) * top.z, lit(texelFetch(title, q, 0).rgb, k, scale)) : none;
    }
#endif
    if (z <= 0.0) return none;
    vec4 color = vec4(clean, 1.0);
#ifndef PANE
    // A mirror keeps its own rays, which the filter would blur.
    color.rgb = mix(color.rgb, raw, mirror(guide.z));
#endif
    if ((ray & UNTRACED) == 0u) color.a = float(2u + (ray >> 24 & 3u));
    if (any(lessThan(color.rgb, vec3(0.0))) || any(isinf(color.rgb)) || any(isnan(color.rgb)) || color.rgb == vec3(0.0)) color = vec4(0.0);
#ifdef PANE
    float hit = texelFetch(hits, p, 0).x;
    vec4 own = vec4((ray & UNTRACED) != 0u ? 0.0 : hit > 0.0 && hit < FAR ? 1.0 / max(hit, 0.01) : 1.0 / FAR);
#else
    vec4 own = ray == NONE ? lit(texelFetch(title, q, 0).rgb, k, scale) : vec4(0.0);
#endif
    return nearOf(color, direction(guide.xy), guide.z, rayOf(q) * z, own);
}

// How much a pixel is a mirror, and how much of its light is of rays right there.
struct Clear {
    float share, sure;
};

// The title has one color for four pixels, that of one of them: along every edge half of them show another surface's.
// Here each takes the light of what lies on its own. All four go through the pixels around them together.
// The last is how well it fits.
void gather(ivec2 p, Surface tops[4], int middle, float share, out vec4 found[4], inout Clear clears[4], out vec3 low, out vec3 high, out float beyond, out float flatness, out float curved) {
    // Everything as if it were as far away as one.
    vec3 rays[4];
    float facing[4], least[4], costs[COUNT][4];
    vec4 clear[4];
    bool mirrors = false;
    [[unroll]] for (int i = 0; i < 4; ++i) {
        rays[i] = rayOf(p * 2 + ivec2(i & 1, i >> 1));
        facing[i] = dot(tops[i].normal, rays[i]);
        least[i] = NOTHING;
        clear[i] = vec4(0.0);
        mirrors = mirrors || clears[i].share > 0.0;
    }
    [[unroll]] for (int n = 0; n < COUNT; ++n) {
        ivec2 to = ivec2(n % WIDTH, n / WIDTH) - SPAN;
        int at = middle + to.y * SIDE + to.x;
        vec4 plane = planes[at], place = places[at];
        [[unroll]] for (int i = 0; i < 4; ++i) {
            vec2 away = vec2(to) - (vec2(i & 1, i >> 1) * 0.5 - 0.25);
            // Seen edge on, a surface has what is far behind it in its plane too.
            float level = max(abs(dot(tops[i].normal, place.xyz) * tops[i].inverse - facing[i]), abs(plane.w * tops[i].inverse - dot(plane.xyz, rays[i]))) * 200.0;
            float unlike = max(1.0 - dot(tops[i].normal, plane.xyz), 0.0) * 400.0 + abs(tops[i].roughness - place.w) * 20.0;
            costs[n][i] = level + unlike;
            least[i] = min(least[i], costs[n][i] + dot(away, away));
        }
    }
    // Only a mirror shows the rays of its own place.
    if (mirrors) {
        [[unroll]] for (int n = 0; n < COUNT; ++n) {
            ivec2 to = ivec2(n % WIDTH, n / WIDTH) - SPAN;
            vec4 color = colors[middle + to.y * SIDE + to.x];
            uint spot = uint(color.a) - 2u;
            vec2 beside = vec2(spot & 1u, spot >> 1) * 0.5 - 0.25;
            [[unroll]] for (int i = 0; i < 4; ++i) {
                vec2 away = vec2(to) - (vec2(i & 1, i >> 1) * 0.5 - 0.25) + beside;
                clear[i] += vec4(color.rgb, 1.0) * (color.a > 1.0 ? exp2(-SHARP * dot(away, away) - NARROW * costs[n][i]) : 0.0);
            }
        }
    }
    // What the rays around show, for the last frames to be held to.
    vec4 plane = planes[middle], place = places[middle], mean = vec4(0.0);
    float inverse = 1.0 / max(length(place.xyz), 1e-3);
    vec3 square = vec3(0.0);
    float hit = 0.0, bent = 0.0, apart = 1e-9;
    vec2 turned = vec2(0.0, 1e-6);
    vec4 around = vec4(0.0);
    vec3 spread = vec3(0.0);
#ifdef WHOLE
    float roughest = 0.0;
#endif
    [[unroll]] for (int y = -BOX; y <= BOX; ++y)
        [[unroll]] for (int x = -BOX; x <= BOX; ++x) {
            int at = middle + y * SIDE + x;
            vec4 color = colors[at], there = places[at];
            float unlike = (abs(dot(plane.xyz, there.xyz) - plane.w) * inverse + abs(there.w - place.w) * 0.1) * 200.0 + max(1.0 - dot(plane.xyz, planes[at].xyz), 0.0) * 400.0;
            float w = color.a > 1.0 && unlike < 2.0 ? exp2(-0.3 * float(x * x + y * y)) : 0.0;
            mean += vec4(color.rgb, 1.0) * w;
            square += color.rgb * color.rgb * w;
#ifdef PANE
            hit += owns[at].x * w;
            vec3 turn = planes[at].xyz - plane.xyz, away = there.xyz - place.xyz;
            bent += unlike < 2.0 ? dot(turn, turn) : 0.0;
            apart += unlike < 2.0 ? dot(away, away) : 0.0;
#else
            vec3 away = there.xyz - place.xyz;
            float turn = sqrt(max(2.0 - 2.0 * dot(plane.xyz, planes[at].xyz), 0.0) / float(max(x * x + y * y, 1)));
            if (there.w < NOTHING && dot(away, away) * inverse * inverse < 4e-4) {
                vec3 facing = planes[at].xyz - plane.xyz;
                if (x != 0 || y != 0) turned += vec2(smoothstep(ROUND.x, ROUND.y, turn), 1.0);
                bent += dot(facing, facing);
                apart += dot(away, away);
#ifdef WHOLE
                roughest = max(roughest, there.w);
#endif
            }
            if (color.a > 0.0 && unlike < 2.0) {
                around += vec4(color.rgb, 1.0);
                spread += color.rgb * color.rgb;
            }
#endif
        }
    // Along an edge only one side is turned away.
    curved = place.w < NOTHING ? smoothstep(0.4, 0.7, turned.x / turned.y) : 0.0;
    mean.rgb /= max(mean.a, 1e-6);
    // Behind flat glass its picture is as far as what it shows is before it, and closer the more the glass is bent.
#ifdef PANE
    float nearness = mean.a > 0.0 ? hit / mean.a : -1.0;
#else
    float nearness = texelFetch(surfaced, p, 0).w;
#endif
    float turns = 2.0 * max(sqrt(bent / apart) - 0.05, 0.0);
    beyond = nearness >= 0.0 ? 1.0 / max(nearness + turns, 1.0 / 65504.0) : 0.0;
    flatness = 1.0 - turns * beyond;
    vec3 wide = sqrt(max(square / max(mean.a, 1e-6) - mean.rgb * mean.rgb, vec3(0.0))) * WIDE;
    low = mean.a > 0.0 ? mean.rgb - wide : vec3(1e9);
    high = mean.rgb + wide;
#ifndef PANE
    // The rays of what is no mirror are too few for this: here the filter's light stands for them.
    if (mirror(place.w) < 0.5) {
        around.rgb /= max(around.a, 1.0);
        wide = 1.5 * sqrt(max(spread / max(around.a, 1.0) - around.rgb * around.rgb, vec3(0.0))) + 0.15 * around.rgb;
        low = around.a > 1.0 ? around.rgb - wide : vec3(1e9);
        high = around.rgb + wide;
    }
#endif
#ifdef WHOLE
    [[unroll]] for (int i = 0; i < 4; ++i)
        if (place.w < NOTHING && abs(dot(plane.xyz, rays[i]) * tops[i].z - plane.w) <= 0.02 * tops[i].z) among[i] = mirror(roughest);
#endif
    // A pixel unlike all around it takes the least unlike.
    float scales[4];
    vec4 sums[4], own[4];
    [[unroll]] for (int i = 0; i < 4; ++i) {
        scales[i] = -NARROW * min(1.0, 8.0 / max(least[i], 1e-3));
        sums[i] = own[i] = vec4(0.0);
    }
    [[unroll]] for (int n = 0; n < COUNT; ++n) {
        int at = middle + (n / WIDTH - SPAN) * SIDE + n % WIDTH - SPAN;
        vec4 color = vec4(colors[at].rgb, min(colors[at].a, 1.0));
#ifndef PANE
        vec4 light = owns[at];
#endif
        [[unroll]] for (int i = 0; i < 4; ++i) {
            vec2 away = vec2(n % WIDTH - SPAN, n / WIDTH - SPAN) - (vec2(i & 1, i >> 1) * 0.5 - 0.25);
            float weight = exp2(scales[i] * (costs[n][i] + dot(away, away)));
            sums[i] += color * weight;
#ifndef PANE
            own[i] += light * weight;
#endif
        }
    }
    [[unroll]] for (int i = 0; i < 4; ++i) {
        vec3 color = sums[i].rgb / max(sums[i].a, 1e-6);
        color = mix(color, (clear[i].rgb + color * SPARE) / (clear[i].a + SPARE), clears[i].share);
        clears[i].sure = mix(1.0, min(clear[i].a, 1.0), clears[i].share);
        if (own[i].a >= 1e-6) color = mix(own[i].rgb / own[i].a, color, sums[i].a < 1e-6 ? 0.0 : share);
        found[i] = least[i] >= NOTHING || sums[i].a < 1e-6 && own[i].a < 1e-6 ? vec4(0.0) : vec4(max(color, vec3(1e-5)), exp2(-0.5 * max(least[i] - 2.0, 0.0)));
    }
}

// How far a surface went by itself since the last frame: on the screen, and closer to the camera.
vec3 wentItself(ivec2 p, vec3 normal, out vec2 less) {
    less = vec2(0.0);
    float z = texelFetch(cleanDepth, p, 0).x;
    uint ray = texelFetch(rays, p, 0).x;
    vec4 surface = texelFetch(surfaced, p, 0);
    if (z <= 0.0) return vec3(0.0);
    ivec2 q = p * 2 + ivec2(uvec2(ray >> 24, ray >> 25) & 1u);
    vec2 size = vec2(textureSize(before, 0)), uv = (vec2(q) + 0.5) / size;
#ifdef PANE
    vec2 moved = surface.xy;
#else
    vec2 moved = texelFetch(motion, q, 0).xy / size;
    less = surface.xy - moved;
#endif
    vec2 itself = moved - steady(uv, z);
    if (length(itself * size) < 0.1 + 0.002 * length(moved * size)) return vec3(0.0);
    float then = z + surface.z;
#ifndef PANE
    // Kept for where its picture was.
    vec3 facing = facedBefore(normal);
    float own = dot(facing, sight(uv + moved)), there = dot(facing, sight(uv + surface.xy));
    if (own * there > 0.0) then *= clamp(there / own, 0.5, 2.0);
#endif
    return vec3(itself, earlier(sight(uv) * z).z - then);
}

vec4[4] last(ivec2 q, vec2 moved) {
    ivec2 from = ivec2(floor(vec2(q) + moved));
    vec4 olds[4];
    [[unroll]] for (int i = 0; i < 4; ++i) olds[i] = texelFetch(before, from + ivec2(i & 1, i >> 1), 0);
    return olds;
}

// The average over the last frames, for as long as the surface moves by no more than a few pixels.
vec3 steadied(ivec2 q, float z, vec3 now, float k, vec2 moved, vec4 olds[4], Clear clear, float roughness, vec3 low, vec3 high, float curved, float followed, float then) {
    vec2 size = vec2(textureSize(before, 0)), uv = (vec2(q) + 0.5) / size, at = vec2(q) + moved, corner = floor(at), f = at - corner;
    vec4 sum = vec4(0.0);
    [[unroll]] for (int i = 0; i < 4; ++i) {
        ivec2 offset = ivec2(i & 1, i >> 1);
        vec2 share = mix(1.0 - f, f, vec2(offset));
        if (restarted == 0u && inside(ivec2(corner) + offset, ivec2(size)) && olds[i].a > 0.0 && abs(olds[i].a - then) <= 0.02 * z)
            sum += vec4(holdDown(olds[i].rgb, k), 1.0) * share.x * share.y;
    }
    if (sum.a <= 0.01) return now;
    vec3 old = sum.rgb / sum.a;
    float slid = length(moved);
    if (low.x <= high.x) old = mix(old, clamp(old, min(low, now), max(high, now)), max(clear.share, followed) * (1.0 - curved) * min(slid * SLIDE, 1.0));
    float vague = smoothstep(0.3, 0.45, roughness);
    float slide = mix(mix(SLIDE, SLIDE_ROUGH, vague), SLIDE_CLEAR, clear.share), longest = mix(mix(LONGEST, LONGEST_ROUGH, vague), LONGEST_CLEAR, clear.share);
    slide = max(mix(slide, SLIDE_ROUND, curved), SLIDE_FOLLOWED * followed);
    longest = mix(longest, LONGEST_ROUGH, curved);
    return mix(old, now, min(max(slid / slide, clear.sure / longest), 1.0));
}

void main() {
    ivec2 own = ivec2(gl_LocalInvocationID.xy), corner = ivec2(gl_WorkGroupID.xy) * 8, p = corner + own;
#ifdef PANE
    if (closed(textureSize(rays, 0), 0u)) {
        // The title's own pass does not run after this one: what is not written here stays from an earlier frame.
        [[unroll]] for (int i = 0; i < 4; ++i) {
            imageStore(after, p * 2 + ivec2(i & 1, i >> 1), vec4(0.0));
            imageStore(reflection, p * 2 + ivec2(i & 1, i >> 1), uvec4(0u));
        }
        return;
    }
#endif
    float scale = exposure.read * exposure.write;
    if (!(scale > 0.0 && scale < 1e30)) scale = 1.0;
    float k = glareWeight(exposure, Weight(floatBitsToUint(vec2(right.w, up.w))), texelFetch(adapted, ivec2(0), 0).x);
#ifdef WHOLE
    // Far from any ray there is only the title's own light, which is noisy on what is rough.
    if (closed(textureSize(rays, 0), 1u)) {
        [[unroll]] for (int i = 0; i < 4; ++i) {
            ivec2 q = p * 2 + ivec2(i & 1, i >> 1);
            Surface top = surfaceAt(q);
            vec3 color = lit(texelFetch(title, q, 0).rgb, k, scale).rgb;
            vec2 moved = texelFetch(motion, q, 0).xy;
            if (top.inverse > 0.0) {
                vec2 uv = (vec2(q) + 0.5) / vec2(textureSize(before, 0));
                color = steadied(q, top.z, color, k, moved, last(q, moved), Clear(0.0, 1.0), top.roughness, vec3(1e9), vec3(0.0), 0.0, 0.0, earlier(sight(uv) * top.z).z);
            }
            color = letGo(color, k);
            imageStore(after, q, vec4(min(color, vec3(65504.0)), top.inverse > 0.0 ? top.z : 0.0));
            imageStore(reflection, q, uvec4(packLight(color * scale)));
        }
        return;
    }
#endif
    [[loop]] for (uint i = gl_LocalInvocationIndex; i < uint(SIDE * SIDE); i += 64u) {
        Near one = load(corner - BOX + ivec2(i % uint(SIDE), i / uint(SIDE)), k, scale);
        colors[i] = one.color;
        planes[i] = one.plane;
        places[i] = one.place;
        owns[i] = one.own;
    }
    ivec2 size = textureSize(rays, 0);
    barrier();
    if (any(greaterThanEqual(p, size))) return;
    int middle = (own.y + BOX) * SIDE + own.x + BOX;
    bool none = texelFetch(rays, p, 0).x == NONE;
    Surface tops[4];
    vec2 moved[4];
    float thens[4] = {0.0, 0.0, 0.0, 0.0}, followed[4] = {0.0, 0.0, 0.0, 0.0}, curves[4] = {0.0, 0.0, 0.0, 0.0};
    [[unroll]] for (int i = 0; i < 4; ++i) {
        ivec2 q = p * 2 + ivec2(i & 1, i >> 1);
        tops[i] = surfaceAt(q);
        moved[i] = texelFetch(motion, q, 0).xy;
    }
    // Far from any ray the filter does not run, and close to there its history has gaps.
#ifdef PANE
    float share = 1.0;
#elif defined(WHOLE)
    float share = min(tracedAround(p, texelFetch(cleanDepth, p, 0).x, 1.0 / ENOUGH) * ENOUGH, 1.0);
#else
    float share = closed(size, 1u) ? 0.0 : min(tracedAround(p, texelFetch(cleanDepth, p, 0).x, 1.0 / ENOUGH) * ENOUGH, 1.0);
#endif
    Clear clears[4];
    [[unroll]] for (int i = 0; i < 4; ++i) clears[i] = Clear(mirror(tops[i].roughness), 1.0);
    vec3 low, high;
    float beyond, flatness, curved;
    vec4 found[4] = {vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0)};
    if (max(max(tops[0].inverse, tops[1].inverse), max(tops[2].inverse, tops[3].inverse)) > 0.0) {
        gather(p, tops, middle, share, found, clears, low, high, beyond, flatness, curved);
        vec2 full = vec2(textureSize(before, 0));
        vec2 less;
        vec3 itself = wentItself(p, planes[middle].xyz, less);
        [[unroll]] for (int i = 0; i < 4; ++i) {
            ivec2 q = p * 2 + ivec2(i & 1, i >> 1);
            curves[i] = curved;
            float closer = itself.z;
#ifdef PANE
            float follows = clears[i].share;
#else
            float follows = beyond > 0.0 ? 1.0 - smoothstep(FOLLOWED.x, FOLLOWED.y, tops[i].roughness) : 0.0;
            followed[i] = follows;
            // What the texel shows is not that of the pixels of another surface in it, along an edge.
            if (places[middle].w >= NOTHING || abs(dot(planes[middle].xyz, rayOf(q)) * tops[i].z - planes[middle].w) > 0.02 * tops[i].z) {
                curves[i] = follows;
                follows = closer = 0.0;
            }
#endif
            if (tops[i].inverse > 0.0) {
                vec2 uv = (vec2(q) + 0.5) / full;
#ifdef PANE
                vec2 own = steady(uv, tops[i].z) + itself.xy;
#else
                vec2 own = moved[i] / full;
#endif
                vec3 was = sight(uv + own) * (earlier(sight(uv) * tops[i].z).z - closer);
#ifdef PANE
                moved[i] = shownMoved(uv, tops[i].z, was, tops[i].normal, follows * beyond, follows * flatness, thens[i]) * full;
#else
                if (follows > 0.0) moved[i] += less * full;
                vec3 facing = facedBefore(tops[i].normal);
                float here = dot(facing, sight(uv + own)), there = dot(facing, sight(uv + moved[i] / full));
                thens[i] = was.z * (here * there > 0.0 ? clamp(here / there, 0.5, 2.0) : 1.0);
#endif
            }
        }
    }
#ifdef WHOLE
    uint each[4];
    [[unroll]] for (int i = 0; i < 4; ++i) each[i] = texelFetch(wholes, p * 2 + ivec2(i & 1, i >> 1), 0).x;
#endif
    [[unroll]] for (int i = 0; i < 4; ++i) {
        ivec2 q = p * 2 + ivec2(i & 1, i >> 1);
        Surface top = tops[i];
        // Read only here: with the texels of all four pixels held at once, fewer waves fit.
        vec4 olds[4] = last(q, moved[i]);
#ifdef PANE
        vec3 plain = vec3(0.0);
#else
        vec3 plain = texelFetch(title, q, 0).rgb;
#endif
#ifdef WHOLE
        none = each[i] == NONE;
        // A mirror shows its own ray as it is, and what is unlike all around it has nothing else.
        if (clears[i].share > 0.0 || found[i].a == 0.0) {
            vec4 traced = brought(plain, each[i], k);
            if (traced.a > 0.0) {
                // Of a few glossy pixels on a rougher surface one bright ray is a white spot.
                traced.rgb = mix(min(traced.rgb, max(high, found[i].rgb)), traced.rgb, among[i]);
                found[i] = vec4(mix(found[i].rgb, traced.rgb, found[i].a == 0.0 ? 1.0 : clears[i].share), 1.0);
                clears[i].sure = 1.0;
            }
        }
#endif
        vec4 mine = none ? lit(plain, k, scale) : vec4(0.0);
#ifdef WHOLE
        // Here it leaves none empty: black is a color like others.
        if (none) mine.a = 1.0;
#endif
        vec3 color = mine.rgb;
        if (top.inverse > 0.0) {
            vec4 light = found[i];
            // A surface that none of those around lies on has only its own.
#ifdef WHOLE
            // Far from any ray the title's own light is sharper than what the few pixels around give.
            light.a *= share;
#endif
            color = mine.a > 0.0 ? mix(color, light.rgb, light.a) : light.rgb;
            color = steadied(q, top.z, color, k, moved[i], olds, clears[i], top.roughness, low, high, curves[i], followed[i], thens[i]);
        }
        // Kept as it is without the exposure, which moves: held down for another one it would come out far too bright.
        color = letGo(color, k);
        imageStore(after, q, vec4(min(color, vec3(65504.0)), top.inverse > 0.0 ? top.z : 0.0));
        imageStore(reflection, q, uvec4(packLight(color * scale)));
    }
}
