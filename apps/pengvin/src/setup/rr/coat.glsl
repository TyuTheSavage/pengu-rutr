#include "reflectance.glsl"

const float COAT = 0.04;

vec3 reflectedShare(vec4 top, float gloss, vec3 encoded, vec2 uv) {
    if (abs(1.0 - top.a - gloss) > 0.02) {
        float facing = clamp(-dot(direction(octahedron(top.argb)), normalize(viewRay(uv))), 0.0, 1.0);
        return vec3(reflectance(COAT, top.a * top.a, facing));
    }
    vec3 squared = encoded * encoded;
    return squared * (2.0 - squared);
}
