#version 460

#ifdef CUT
layout(binding = 0) uniform Decision { uint changed; } scene;
#elif defined(WARP)
layout(location = 0) out vec2 uv;
#else
layout(push_constant) uniform Plane { vec4 rect; } plane;
layout(location = 0) out vec2 uv;
#endif

void main() {
    vec2 corner = vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1);
    vec2 position = corner * 2.0 - 1.0;
#ifdef CUT
    if (scene.changed == 0) position = vec2(0);
#elif defined(WARP)
    uv = corner;
#else
    uv = mix(plane.rect.xy, plane.rect.zw, corner);
#endif
    gl_Position = vec4(position, 0, 1);
}
