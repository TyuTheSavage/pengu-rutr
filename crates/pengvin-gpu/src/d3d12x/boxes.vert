#version 460
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_spirv_intrinsics : require

spirv_execution_mode(capabilities = [4466], 4461, 32);
spirv_execution_mode(capabilities = [4465], 4460, 32);

layout(push_constant, std430) uniform Input {
    uint64_t corners;
    uint64_t tables;
    uint64_t counts;
    uint stride;
    uint records;
    uint first;
} pc;

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Word { uint data; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Corner { float x, y, z; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer Buffers { uvec4 data[3]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Rows { vec4 data[4]; };

layout(location = 0) flat out uint box;

out gl_PerVertex {
    vec4 gl_Position;
};

vec4[4] rows(uvec4 d, uint offset) {
    uint stride = bitfieldExtract(d.y, 16, 14);
    if (uint64_t(d.z) * max(stride, 1u) < offset + 64u) {
        return vec4[4](vec4(0), vec4(0), vec4(0), vec4(0));
    }
    uint high = uint(bitfieldExtract(int(d.y), 0, 16));
    return Rows((packUint2x32(uvec2(d.x, high)) & ~3ul) + offset).data;
}

void main() {
    uvec4 buffers[3] = Buffers(uint64_t(Word(pc.tables + 4ul * gl_InstanceIndex).data & ~3u)).data;
    vec4 placed[4] = rows(buffers[0], 0u);
    vec4 seen[4] = rows(buffers[2], 352u);
    vec3 at = vec3(0);
    if (gl_VertexIndex < pc.records) {
        Corner corner = Corner(pc.corners + uint64_t(pc.stride) * gl_VertexIndex);
        at = vec3(corner.x, corner.y, corner.z);
    }
    precise vec3 x = placed[0].xyz * at.x;
    precise vec3 y = placed[1].xyz * at.y;
    precise vec3 z = placed[2].xyz * at.z;
    precise vec3 turned = y + x;
    precise vec3 moved = placed[3].xyz + turned;
    precise vec3 world = moved + z;
    precise vec4 clip = seen[0] * world.x;
    clip = fma(seen[1], vec4(world.y), clip);
    clip = fma(seen[2], vec4(world.z), clip);
    clip = seen[3] + clip;
    gl_Position = clip;
    box = pc.first + gl_InstanceIndex;
}
