// What a pane of glass is like: waves in it, a film on it, and the arcs a cloth wiped.
#include "pattern.glsl"

// A detail of so many pixels: below two it would only shimmer.
float seen(float pixels) { return smoothstep(1.0, 2.5, pixels); }

// The arc a cloth wiped somewhere: how far that is from its middle, and how much of it there is.
vec2 arcAt(vec3 at, uint seed) {
    vec3 place = at / 1.7 + 0.5 * float(seed), cell = floor(place), f = place - cell;
    uvec3 corner = uvec3(ivec3(cell)) * APART;
    vec4 middle = random(corner.x + corner.y + corner.z + seed);
    vec3 inside = smoothstep(0.0, 0.25, f) * smoothstep(0.0, 0.25, 1.0 - f);
    return vec2(length((f - vec3(middle.xy * 1.6 - 0.3, middle.z < 0.5 ? -0.5 - middle.w : 1.5 + middle.w)) * 1.7), inside.x * inside.y * inside.z);
}

const uint ARCS[2] = {11u, 23u};
// The size of its smallest smooth detail, in meters.
const float FINE = 0.09;

// All but the finest lines, for a place with so many pixels to a meter. The first two are the waves and the third the
// film. The others are how much there is of two arcs, and how far away their middles are.
struct Glass { vec3 slow; vec2 there, away; };

Glass glassAt(vec3 at, float pixels) {
    vec4 bumps = pattern4(at / 0.35, 4u), wide = pattern4(at / 0.24, 1u), fine = mix(vec4(0.5), pattern4(at / FINE, 2u), seen(FINE * pixels));
    float turn = 6.2831853 * (at.z / 0.27 + 0.3 * bumps.z);
    vec2 wave = vec2(0.35 * sin(turn), sin(turn + 1.1)) + (bumps.xy - 0.5) * 1.6;
    vec2 first = arcAt(at, ARCS[0]), second = arcAt(at, ARCS[1]);
    float skips = smoothstep(0.3, 0.6, 0.6 * wide.z + 0.4 * fine.y);
    return Glass(vec3(wave, 0.55 * wide.x + 0.27 * wide.y + 0.18 * fine.x), vec2(first.y, 0.8 * second.y) * skips, vec2(first.x, second.x));
}
