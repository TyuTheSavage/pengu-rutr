layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Exposure { float read; float write; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Weight { float value; };

const vec3 LUMA = vec3(0.2125, 0.7154, 0.0721);

// The title averages rays with the bright ones held down, or the few that reach a lamp outweigh all others.
float glareWeight(Exposure exposure, Weight weight, float adapted) {
    float k = exposure.read * weight.value * adapted;
    return k > 0.0 && k < 1e30 ? k : 0.0;
}

vec3 holdDown(vec3 c, float k) { return c / (1.0 + k * dot(c, LUMA)); }
vec3 letGo(vec3 c, float k) { return c / max(1.0 - k * dot(c, LUMA), 0.001); }
