layout(binding = 12) uniform texture2D previousDepth;

float depthChange(ivec2 p, vec2 uv, vec2 moved, float z, vec2 invSize) {
    vec4 point = vec4((uv * 2.0 - 1.0) * vec2(1.0, -1.0) * projection.xy * z, z, 1.0);
    float still = dot(previousZ, point);
    if (restarted != 0u || z <= 0.0) return still - z;
    vec2 steady = vec2(dot(previousX, point), dot(previousY, point)) / still * vec2(0.5, -0.5) + 0.5;
    if (still > 0.0 && length((uv + moved - steady) / invSize) < 0.1 + 0.002 * length(moved / invSize)) return still - z;
    ivec2 size = textureSize(previousDepth, 0);
    vec2 at = vec2(p) + moved * vec2(size);
    ivec2 corner = ivec2(floor(at));
    vec2 f = at - vec2(corner);
    float inverse = 0.0, total = 0.0;
    for (int i = 0; i < 4; ++i) {
        ivec2 offset = ivec2(i & 1, i >> 1);
        ivec2 q = corner + offset;
        if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, size))) continue;
        float before = texelFetch(previousDepth, q, 0).x;
        if (before <= 0.0 || abs(before - z) > 0.1 * z + 1.0) continue;
        vec2 share = mix(1.0 - f, f, vec2(offset));
        float weight = share.x * share.y + 0.001;
        inverse += weight / before;
        total += weight;
    }
    return (total > 0.0 ? total / inverse : still) - z;
}
