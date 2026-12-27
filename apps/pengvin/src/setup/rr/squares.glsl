#extension GL_KHR_shader_subgroup_ballot : require
#include "packable.glsl"
// What the filter wants to know of each pixel, pair and square of four before anything else. Its own first pass reads
// back for this what was just written.
layout(binding = 16) writeonly uniform image2D halfNormals;
layout(binding = 17) writeonly uniform image2D distances;
layout(binding = 18) writeonly uniform image2D glosses;
layout(binding = 19) writeonly uniform image2D flats;
layout(binding = 20, std430) writeonly buffer Tiles { uvec2 tiles[]; };
layout(binding = 20, std430) writeonly buffer Halves { uint halves[]; };
layout(binding = 21, rgba16f) writeonly uniform image2D lights;

#ifndef FACINGS
shared vec4 facings[64];
shared vec2 apart[64];
#define FACINGS facings
#define APART apart
#endif

struct Seen {
    float depth;
    vec3 normal;
    float roughness, distance;
    vec3 light;
};

const float DARK = 1.1035200259357225149869918823242e-05;
const Seen NOTHING = Seen(0.0, vec3(0.0, 0.0, 1.0), 1.0, 0.0, vec3(0.0));

// Light that comes from near counts for more.
float nearer(vec4 far) {
    vec4 weights = exp2(far * -0.014426949433982372283935546875);
    return dot(weights, far) / (dot(weights, vec4(1.0)) + 0.0001);
}

void mark(ivec2 size, bool nothing) {
    uint tile = uint(size.x + 7 >> 3) * gl_WorkGroupID.y + gl_WorkGroupID.x;
    uvec2 bits = subgroupBallot(nothing).xy;
    if (gl_SubgroupSize >= 64u) {
        if (subgroupElect()) tiles[tile] = bits;
    } else if (subgroupElect()) {
        halves[tile * 2u + (gl_LocalInvocationIndex >> 5)] = bits.x;
    }
}

void skip(ivec2 size) {
    mark(size, true);
    ivec2 own = ivec2(gl_LocalInvocationID.xy);
    if (max(own.x, own.y) < 2) imageStore(lights, ivec2(gl_WorkGroupID.xy) * 2 + own, vec4(0.0));
}

void square(ivec2 size, Seen seen) {
    mark(size, !(seen.depth >= 0.01 && seen.depth <= 5000.0));
    FACINGS[gl_LocalInvocationIndex] = vec4(seen.normal, seen.roughness * seen.roughness);
    APART[gl_LocalInvocationIndex].xy = vec2(seen.distance > 0.0 ? seen.distance : 1e30, dot(seen.light, vec3(0.2125999927520751953125, 0.715200006961822509765625, 0.072200000286102294921875)));
    barrier();
    ivec2 own = ivec2(gl_LocalInvocationID.xy), group = ivec2(gl_WorkGroupID.xy);
    if (max(own.x, own.y) > 3) return;
    int at = own.x * 2 + own.y * 16;
    vec4 mean = (FACINGS[at] + FACINGS[at + 1] + FACINGS[at + 8] + FACINGS[at + 9]) * 0.25;
    float steady = length(mean.xyz);
    ivec2 pair = group * 4 + own;
    imageStore(halfNormals, pair, vec4(mean.xyz / steady, 0.0));
    imageStore(glosses, pair, vec4(mean.w));
    imageStore(flats, pair, vec4(float(steady > 0.999)));
    if (max(own.x, own.y) > 1) return;
    at = own.x * 4 + own.y * 32;
    vec4 four;
    vec3 total = vec3(0.0);
    for (int i = 0; i < 4; ++i) {
        int first = at + (i & 1) * 2 + (i >> 1) * 16;
        vec2 a = APART[first].xy, b = APART[first + 1].xy, c = APART[first + 8].xy, d = APART[first + 9].xy;
        four[i] = nearer(vec4(a.x, b.x, c.x, d.x));
        vec4 bright = vec4(a.y, b.y, c.y, d.y), lit = vec4(greaterThanEqual(bright, vec4(DARK)));
        total += vec3(dot(lit, vec4(1.0)), dot(lit, bright), dot(lit, bright * bright));
    }
    total.yz /= max(total.x, 1.0);
    imageStore(lights, group * 2 + own, total.x > 0.0 ? vec4(log2(total.y), 1.0, total.y, sqrt(total.z)) : vec4(0.0));
    imageStore(distances, group * 2 + own, vec4(nearer(four)));
}
