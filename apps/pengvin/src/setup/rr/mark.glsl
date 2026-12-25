#extension GL_EXT_samplerless_texture_functions : require
#extension GL_KHR_shader_subgroup_vote : require
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 0) uniform utexture2D rays;
layout(binding = 1, std430) buffer Mask { uint bits[]; };
layout(push_constant) uniform Constants { uint stride; uint first; };

const uint UNTRACED = 1u << 29;
const uint NONE = 0xffffffffu;

#ifdef LAYER
bool rough(ivec2 p);
#endif

void main() {
    ivec2 p = ivec2(gl_GlobalInvocationID.xy);
    uint ray = all(lessThan(p, textureSize(rays, 0))) ? texelFetch(rays, p, 0).x : NONE;
    bool traced = ray != NONE && (ray & UNTRACED) == 0u;
#ifdef LAYER
    // A mirror shows its own rays, whatever the filter makes of them.
    traced = traced && rough(p);
#endif
    if (!subgroupAny(traced) || !subgroupElect()) return;
    uvec2 group = gl_WorkGroupID.xy;
    atomicOr(bits[first + group.y * stride + (group.x >> 6)], 1u << ((group.x >> 1) & 31u));
}
