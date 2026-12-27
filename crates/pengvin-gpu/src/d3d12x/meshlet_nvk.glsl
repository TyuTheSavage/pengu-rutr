// What a mesh shader of ours has around it on NVK. A group is one wave, which goes 32 at a time through its vertices
// and its triangles, and hands on only the triangles the viewport can show.
layout(local_size_x = 32) in;
layout(triangles, max_vertices = 128, max_primitives = 128) out;

spirv_decorate(11, 0x8000) in uint meshGroup;

// Of each vertex: the sides of the view it is past and whether a triangle has it, then its place in pixels. Once the
// triangles are chosen, the second row lists the vertices they have.
shared uint corners[384];

const uint PAST_ALL = 15u, UNEVEN = 16u, CHOSEN = 32u;
const uint CULLS_AHEAD = 1u, CULLS_BEHIND = 2u, CULLS_SMALL = 4u, CULLS_OUTSIDE = 8u;

// The engine's words about the viewport and the rasterizer.
const uint SHAPE = 27u;

void placeVertex(uint at, vec4 p) {
    gl_MeshVerticesEXT[at].gl_Position = p;
    uint past = (p.x < -p.w ? 1u : 0u) | (p.x > p.w ? 2u : 0u) | (p.y < -p.w ? 4u : 0u) | (p.y > p.w ? 8u : 0u);
    float inverse = recip(p.w);
    float x = fma(p.x * inverse, uintBitsToFloat(root.p[SHAPE]), uintBitsToFloat(root.p[SHAPE + 2u]));
    float y = fma(p.y * inverse, uintBitsToFloat(root.p[SHAPE + 1u]), uintBitsToFloat(root.p[SHAPE + 3u]));
    bool even = p.w > 0.0 && abs(x) < 8192.0 && abs(y) < 8192.0;
    corners[at] = past | (even ? 0u : UNEVEN);
    corners[at + 128u] = floatBitsToUint(x);
    corners[at + 256u] = floatBitsToUint(y);
}

bool shows(uvec3 at) {
    uint shape = root.p[SHAPE + 4u];
    uvec3 where = uvec3(corners[at.x], corners[at.y], corners[at.z]);
    vec3 x = uintBitsToFloat(uvec3(corners[at.x + 128u], corners[at.y + 128u], corners[at.z + 128u]));
    vec3 y = uintBitsToFloat(uvec3(corners[at.x + 256u], corners[at.y + 256u], corners[at.z + 256u]));
    if ((shape & CULLS_OUTSIDE) != 0u && (where.x & where.y & where.z & PAST_ALL) != 0u) return false;
    if (((where.x | where.y | where.z) & UNEVEN) != 0u) return true;
    vec2 one = vec2(x.y - x.x, y.y - y.x), two = vec2(x.z - x.x, y.z - y.x);
    float slack = (abs(one.x) + abs(one.y) + abs(two.x) + abs(two.y)) * (1.0 / 128.0);
    float area = fma(one.x, two.y, -(one.y * two.x));
    if ((shape & CULLS_AHEAD) != 0u && area > slack || (shape & CULLS_BEHIND) != 0u && area < -slack) return false;
    if ((shape & CULLS_SMALL) == 0u) return true;
    vec2 low = vec2(min(min(x.x, x.y), x.z), min(min(y.x, y.y), y.z)) - 1.0 / 128.0;
    vec2 high = vec2(max(max(x.x, x.y), x.z), max(max(y.x, y.y), y.z)) + 1.0 / 128.0;
    return floor(low.x) != floor(high.x) && floor(low.y) != floor(high.y);
}

#define EACH_32(at, count) for (uint first_ = 0u, at = gl_LocalInvocationIndex; first_ < (count); first_ += 32u, at += 32u)

// `keepTriangle` for each lane's triangle, or for none.
uint keepTriangle(bool present, uvec3 at, uint kept) {
    bool shown = present && shows(at);
    uint wave = subgroupBallot(shown).x;
    if (shown) {
        gl_PrimitiveTriangleIndicesEXT[kept + bitCount(wave & ((1u << gl_LocalInvocationIndex) - 1u))] = at;
        corners[at.x] |= CHOSEN;
        corners[at.y] |= CHOSEN;
        corners[at.z] |= CHOSEN;
    }
    return kept + bitCount(wave);
}

uint listChosen(uint vertices) {
    uint listed = 0u;
    EACH_32(at, vertices) {
        bool chosen = at < vertices && (corners[at] & CHOSEN) != 0u;
        uint wave = subgroupBallot(chosen).x;
        if (chosen) corners[128u + listed + bitCount(wave & ((1u << gl_LocalInvocationIndex) - 1u))] = at;
        listed += bitCount(wave);
    }
    return listed;
}

// Two values the way they come out of halves.
vec2 asHalves(vec2 v) {
    return unpackHalf2x16(packHalf2x16(v));
}

float asHalf(float v) {
    return asHalves(vec2(v, 0.0)).x;
}
