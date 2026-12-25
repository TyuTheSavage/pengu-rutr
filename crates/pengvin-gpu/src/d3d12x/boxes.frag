#version 460
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_shader_subgroup_ballot : require

layout(early_fragment_tests) in;

layout(push_constant, std430) uniform Input {
    uint64_t corners;
    uint64_t tables;
    uint64_t counts;
} pc;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer Word { uint data; };

layout(location = 0) flat in uint box;

void main() {
    if (gl_HelperInvocation) return;
    for (;;) {
        uint one = subgroupBroadcastFirst(box);
        if (one == box) {
            uint pixels = subgroupBallotBitCount(subgroupBallot(true));
            if (subgroupElect()) {
                uvec2 tile = uvec2(gl_FragCoord.xy) >> 3;
                uint row = (tile.x + tile.y * 5u & 15u) + (one >> 6) * 16u;
                atomicAdd(Word(pc.counts + (row << 8) + ((one & 63u) << 2)).data, pixels);
            }
            break;
        }
    }
}
