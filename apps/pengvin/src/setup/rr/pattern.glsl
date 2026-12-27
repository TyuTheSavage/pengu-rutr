// Smooth patterns that stay where they are in the world.
const uvec3 APART = uvec3(0x9e3779b1u, 0x85ebca77u, 0xc2b2ae3du);

vec4 random(uint v) {
    v ^= v >> 16u; v *= 0x21f0aaadu;
    v ^= v >> 15u; v *= 0x735a2d97u;
    return unpackUnorm4x8(v ^ (v >> 15u));
}

// Four smooth patterns through the world, each from 0 to 1. On any surface they stay where they are.
vec4 pattern4(vec3 at, uint seed) {
    vec3 cell = floor(at), f = at - cell;
    f = f * f * (3.0 - 2.0 * f);
    uvec3 corner = uvec3(ivec3(cell)) * APART, next = corner + APART;
    corner.x += seed; next.x += seed;
    vec4 low = mix(mix(random(corner.x + corner.y + corner.z), random(next.x + corner.y + corner.z), f.x),
                   mix(random(corner.x + next.y + corner.z), random(next.x + next.y + corner.z), f.x), f.y);
    vec4 high = mix(mix(random(corner.x + corner.y + next.z), random(next.x + corner.y + next.z), f.x),
                    mix(random(corner.x + next.y + next.z), random(next.x + next.y + next.z), f.x), f.y);
    return mix(low, high, f.z);
}
