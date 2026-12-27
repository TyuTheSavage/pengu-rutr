#version 460
#extension GL_EXT_samplerless_texture_functions : require

#ifdef DEPTH
layout(binding = 0) uniform texture2D plane;
#else
layout(binding = 1) uniform utexture2D plane;
layout(constant_id = 0) const uint BIT = 1;
#endif

void main() {
    ivec2 at = ivec2(gl_FragCoord.xy);
#ifdef DEPTH
    gl_FragDepth = texelFetch(plane, at, 0).r;
#else
    if ((texelFetch(plane, at, 0).r & BIT) == 0) discard;
#endif
}
