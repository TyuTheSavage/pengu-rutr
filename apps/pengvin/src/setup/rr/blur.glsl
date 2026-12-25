layout(local_size_x = 8, local_size_y = 8) in;
#include "step.glsl"

const float PER_BIT = -1.44269502162933349609375;
const ivec2 AROUND[8] = {{0, -1}, {0, 1}, {-1, -1}, {-1, 0}, {-1, 1}, {1, -1}, {1, 0}, {1, 1}};
const uint OPPOSITE[8] = {0, 0, 1, 2, 3, 3, 2, 1};
const uint MAP = STEP == 2 ? 85u : STEP == 4 ? 83u : STEP == 8 ? 81u : 79u, BYTES = STEP == 2 ? 16u : STEP == 4 ? 32u : STEP == 8 ? 48u : 64u;

struct Surface {
    vec3 normal;
    float depth, gloss, plane, across;
    vec2 slope;
};

vec3 unfold(vec2 folded) {
    vec2 v = folded * 2.0 - 1.0;
    float z = 1.0 - abs(v.x) - abs(v.y), t = max(-z, 0.0);
    return vec3(v + mix(vec2(t), vec2(-t), greaterThanEqual(v, vec2(0.0))), z);
}

Surface surfaceAt(ivec2 p) {
    vec3 encoded = texelFetch(normals, p, 0).xyz, n = normalize(unfold(encoded.xy));
    float z = texelFetch(depths, p, 0).x;
    vec2 uv = (vec2(p) + 0.5) * frame[52].xy * 2.0 - 1.0;
    vec2 tilt = vec2(dot(n, frame[20].xyz) * frame[12].x, -dot(n, frame[21].xyz) * frame[13].y);
    float across = dot(uv, tilt) + dot(n, frame[22].xyz);
    return Surface(n, z, encoded.z * encoded.z, PER_BIT * abs(64.0 / z) * frame[56].x, across, tilt * frame[52].xy * 2.0);
}

// The logarithm of how alike the surface of another pixel is. Its distance from the plane of this one is linear in the
// offset between them.
float likeness(Surface own, vec3 encoded, float z, vec2 offset) {
    vec3 n = unfold(encoded.xy);
    float apart = z * (own.across + dot(own.slope, offset)) - own.depth * own.across;
    return 64.0 * log2(clamp(dot(n, own.normal) * inversesqrt(dot(n, n)), 0.0, 1.0)) + own.plane * abs(apart)
        - 11.54156017303466796875 * abs(encoded.z * encoded.z - own.gloss);
}

uint hash(uint v) {
    v = (v ^ 61u ^ v >> 16) * 9u;
    v = (v >> 4 ^ v) * 668265261u;
    return v >> 15 ^ v;
}

// Up to half of `reach` to each side, another for each pixel and frame.
ivec2 jitter(uvec2 p, float reach) {
    uint a = hash(p.x << 16 | p.y), b = hash(floatBitsToUint(frame[58].x)) ^ a;
    uint c = b ^ (a << 26 | a >> 6) ^ b << 9, d = (b << 13 | b >> 19) ^ c;
    uint e = (c >> 6 | (b ^ (a << 26 | a >> 6)) << 26) ^ d ^ d << 9;
    vec2 random = uintBitsToFloat(uvec2(c, e) * 2654435771u >> 9 | 1065353216u) - 1.5;
    return ivec2(random * reach);
}

// What the network asks of this step: the shape of its weights and how far apart light may be.
f16vec4 asked(vec2 uv) {
    uvec3 shape = floatBitsToUint(frame[MAP].xyz);
    vec2 at = vec2(shape.xy) * uv - 0.5, corner = floor(at), f = at - corner;
    uint words[4];
    [[unroll]] for (int i = 0; i < 4; ++i) {
        ivec2 q = clamp(ivec2(corner) + ivec2(i & 1, i >> 1), ivec2(0), ivec2(shape.xy) - 1);
        words[i] = maps[(shape.z + BYTES * (uint(q.x) + 1u + (shape.x + 34u) * (uint(q.y) + 1u))) >> 2];
    }
    // Outside of the map there is nothing: the share of what is inside is made up to a whole, as if it went on.
    vec4 sum = mix(mix(vec4(decode(words[0])), vec4(decode(words[1])), f.x), mix(vec4(decode(words[2])), vec4(decode(words[3])), f.x), f.y);
    return f16vec4(sum);
}

bool blur(uvec2 p, inout vec4 color) {
    ivec2 here = ivec2(p);
    Surface own = surfaceAt(here);
    if (own.gloss < SOME) return false;
    vec2 uv = (vec2(p) + 0.5) * frame[52].xy;
    f16vec4 wish = squash(asked(uv));
    float share = textureLod(sampler2D(shares, smoothed), uv * frame[51].xy * frame[54].zw, 0.0).x;
    vec2 stretch = vec2(wish.xy * float16_t(0.5) + float16_t(0.5)) * 4.0;
    float skew = float(wish.z), contrast = float(wish.w * float16_t(0.5) + float16_t(0.5)) * 16.0;
    if (STEP == 2) {
        stretch = clamp(stretch, -0.5, 0.5);
        skew = clamp(skew, -0.5, 0.5);
        contrast = clamp(contrast, -0.5, 0.5);
    }
    if (STEP <= 4) {
        float mirror = (exp2(64.0 * log2(1.0 - clamp(own.gloss, 0.0, 1.0))) - 1.0) * frame[56].z;
        contrast *= 1.0 - mirror;
        skew *= mirror + 1.0;
        share *= (mirror + 1.0) * (mirror + 1.0);
    }
    // The part of a weight that only the offset decides is the same for the pixel opposite.
    vec3 bend = vec3(stretch * stretch, 2.0 * skew * stretch.x * stretch.y) * share;
    vec4 along = PER_BIT * min(abs(vec4(bend.y, bend.x + bend.y + bend.z, bend.x, bend.x + bend.y - bend.z)), 16.0);
    contrast = PER_BIT * max(contrast, 0.1500000059604644775390625);
    float centre = dot(color.rgb, LUMINANCE), scale = 1.0 / (sqrt(abs(color.a)) + 0.001000000047497451305389404296875);
    ivec2 shift = STEP >= 8 ? jitter(p, float(STEP) * 0.5) : ivec2(0);
    vec4 others[8];
    vec3 facings[8];
    float distances[8];
    [[unroll]] for (int i = 0; i < 8; ++i) {
        ivec2 q = here + AROUND[i] * STEP + shift;
        others[i] = imageLoad(colors[current()], q);
        facings[i] = texelFetch(normals, q, 0).xyz;
        distances[i] = texelFetch(depths, q, 0).x;
    }
    float mass = max(0.00999999977648258209228515625, texelFetch(trusts, here, 0).x);
    vec4 sum = vec4(color.rgb, color.a * mass) * mass, low = vec4(65504.0), high = vec4(-65504.0);
    [[unroll]] for (int i = 0; i < 8; ++i) {
        vec4 other = others[i];
        float light = dot(other.rgb, LUMINANCE);
        if (STEP == 2) {
            if (light < low.a) low = vec4(other.rgb, light);
            if (light > high.a) high = vec4(other.rgb, light);
        }
        float weight = exp2(likeness(own, facings[i], distances[i], vec2(AROUND[i] * STEP)) + min(16.0, abs(light - centre) * scale) * contrast + along[OPPOSITE[i]]);
        sum += vec4(other.rgb, other.a * weight) * weight;
        mass += weight;
    }
    color = vec4(sum.rgb, sum.a / mass) / mass;
    if (any(isnan(color.rgb)) || any(isinf(color.rgb))) color.rgb = vec3(0.0);
    if (isnan(color.a) || isinf(color.a)) color.a = 0.0;
    if (STEP == 2) {
        float light = dot(color.rgb, LUMINANCE);
        if (light > high.a) color.rgb = high.rgb;
        else if (light < low.a) color.rgb = low.rgb;
    }
    return true;
}
