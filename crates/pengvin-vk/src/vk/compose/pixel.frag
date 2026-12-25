#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_samplerless_texture_functions : require
#include "pq.glsl"

#ifdef CUT
layout(binding = 1) uniform texture2D frame;
#else
layout(binding = 0) uniform sampler2D frame;
#ifdef COMBINE
layout(binding = 1) uniform sampler2D ui;
#endif
#endif
layout(location = 0) out vec4 colour;

void main() {
    ivec2 at = ivec2(gl_FragCoord.xy);
    colour = texelFetch(frame, at, 0);
#ifndef CUT
    colour.a = 1.0;
#ifdef COMBINE
    vec4 layer = texelFetch(ui, at, 0);
#ifdef HDR
    if (!(dot(layer, layer) > 0.0)) return;
    colour.rgb = decode_pq(colour.rgb);
#endif
    colour.rgb = layer.rgb + colour.rgb * (1.0 - layer.a);
#ifdef HDR
    colour.rgb = encode_pq(colour.rgb);
#endif
#endif
#endif
}
