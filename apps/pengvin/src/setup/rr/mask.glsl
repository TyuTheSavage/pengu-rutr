layout(binding = MASK, std430) readonly buffer Mask { uint bits[]; };

// The sections are those of `Reach` in denoiser.cpp.
bool closed(ivec2 size, uint section) {
    uint stride = (uint(size.x) + 511u) / 512u, rows = (uint(size.y) + 7u) / 8u;
    uvec2 group = gl_WorkGroupID.xy;
    return ((bits[stride * (1u + rows * section + group.y) + (group.x >> 6)] >> ((group.x >> 1) & 31u)) & 1u) == 0u;
}
