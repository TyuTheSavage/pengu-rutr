#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_ballot : require

const uint WAYS = 4u;
const uint TRUSTED = 4u;
const uint MOST = 64u;
const uint EXPIRES = 120u;
const uint FORGOTTEN = 8u * EXPIRES;
const uint SAMPLES = 0x7fu;
const uint DOUBTED = 0x100u;
const uint COUNT = 0xffffu;
const uint FULL = 1023u;
const uint NEW = 0x10000u;
const uint BRIGHT = 0x20000u;
const uint REFLECTED = 1u;
const uint NONE = 0xffffu;
const uint UNLIT = ~0u;
const float UNIT = 1024.0;
const float BRIGHTEST = 4096.0;

struct Cell { vec3 light; uint state; };
struct Past { float spread; uint rates; uint runs; float seen; };
struct Region { uvec4 sums; vec3 kept; uint changed; };
struct Learnt { uint ray; uint region; uvec2 fine; uvec2 coarse; };

layout(buffer_reference, std430, buffer_reference_align = 4) buffer Words { uint at[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Floats { float at[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer Halves { uint16_t at[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer Slots { uvec2 at[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer Cells { Cell at[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer Pasts { Past at[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer Sums { uvec4 at[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer Regions { Region at[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer Queue { Learnt at[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Counters {
    uvec3 learnGroups;
    uint learnt;
    uvec3 settleGroups;
    uint touched;
    uint compared;
    uint apart;
};
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Frame {
    Words probes;
    Words requests;
    Words radiance;
    Halves distances;
    Halves materials;
    Words hits;
    Words bins;
    Words special;
    Floats view;
    Floats world;
    Floats exposure;
    Floats sun;
    Floats screen;
    uvec2 objects;
    Slots slots;
    Cells cells;
    Pasts pasts;
    Words sides;
    Sums sums;
    Regions regions;
    Queue queue;
    Words touched;
    Counters counters;
    uint now;
    uint rays;
    uint binCount;
    uint slotMask;
    uint regionMask;
    uint queueLength;
    uint touchedLength;
    uint kind;
    uint serving;
};
layout(push_constant, std430) uniform Push { Frame frame; };

uvec2 picture() {
    uvec2 size = uvec2(frame.screen.at[0], frame.screen.at[1]);
    return size.y <= frame.rays / max(size.x, 1u) ? size : uvec2(0u);
}

vec3 sunlight() {
    return vec3(frame.sun.at[0], frame.sun.at[1], frame.sun.at[2]);
}

bool cut(Region whole) {
    float before = whole.kept.x;
    float after = frame.exposure.at[1];
    vec3 last = uintBitsToFloat(whole.sums.xyz);
    vec3 moved = sunlight() - last;
    return (before > 0.0 && max(before, after) > 2.0 * min(before, after))
        || (whole.sums.w != 0u && dot(moved, moved) > 2e-5);
}

vec3 unpackLight(uint v) {
    return vec3(uvec3(v, v >> 9u, v >> 18u) & 511u) * exp2(float(v >> 27u) - 24.0);
}

uint packLight(vec3 light) {
    light = clamp(light, 0.0, 65000.0);
    uint e = (floatBitsToUint(max(max(light.r, light.g), max(light.b, 1.52587890625e-5))) + 0x07804000u) & 0x7f800000u;
    uvec3 bits = floatBitsToUint(light + uintBitsToFloat(e));
    return ((e << 4u) + 0x10000000u) | (bits.b << 18u) | (bits.g << 9u) & 0x3fe00u | bits.r & 0x1ffu;
}

float luma(vec3 light) {
    return dot(light, vec3(0.2126, 0.7152, 0.0722));
}

float darkness() {
    return 0.002 / frame.exposure.at[1];
}

uvec4 scramble(uvec4 v) {
    v = v * 1664525u + 1013904223u;
    v += v.yzxy * v.wxyz;
    v ^= v >> 16u;
    v += v.yzxy * v.wxyz;
    return v;
}

uint append(bool wanted, bool settling) {
    uvec4 lanes = subgroupBallot(wanted);
    uint many = subgroupBallotBitCount(lanes);
    uint first = 0u;
    if (many == 0u) return 0u;
    if (subgroupElect()) {
        if (settling) {
            first = atomicAdd(frame.counters.touched, many);
            uint end = min(first + many, frame.touchedLength);
            if (first < frame.touchedLength && (first == 0u || ((end - 1u) >> 6u) > ((first - 1u) >> 6u))) {
                atomicMax(frame.counters.settleGroups.x, (end + 63u) >> 6u);
            }
        } else {
            first = atomicAdd(frame.counters.learnt, many);
            uint end = min(first + many, frame.queueLength);
            if (first < frame.queueLength && (first == 0u || ((end - 1u) >> 6u) > ((first - 1u) >> 6u))) {
                atomicMax(frame.counters.learnGroups.x, (end + 63u) >> 6u);
            }
        }
    }
    return subgroupBroadcastFirst(first) + subgroupBallotExclusiveBitCount(lanes);
}
