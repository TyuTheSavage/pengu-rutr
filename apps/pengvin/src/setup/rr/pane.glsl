// A surface in front of the scene, which the scene's own depth and motion say nothing about.
struct Layer {
    uint facing;
    float roughness;
    float depth;
};

const float INTERIOR = 2.5;

Layer layerOf(uvec2 packed) { return Layer(packed.x & 0xffffffu, float((packed.x >> 24) & 31u) / 31.0, uintBitsToFloat(packed.y)); }
vec2 octahedronOf(Layer layer) { return vec2(layer.facing & 4095u, layer.facing >> 12) / 4095.0; }
float linear(float deviceDepth) { return projection.w / (deviceDepth - projection.z); }

// How far something moved by itself, in pixels.
vec2 own(vec2 whole, vec2 uv, float depth, vec2 invSize) {
    vec2 own = whole - steady(uv, depth) / invSize;
    return length(own) < 0.1 + 0.002 * length(whole) ? vec2(0.0) : own;
}

// What glass has close behind it moves with it.
vec2 drift(float depth, vec2 whole, vec2 uv, float z, vec2 invSize) {
    float behind = depth > 0.0 ? linear(depth) : 0.0;
    if (behind < z || behind > z + INTERIOR) return vec2(0.0);
    return own(whole, uv, behind, invSize) * invSize * behind / z;
}
