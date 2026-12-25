vec3 octahedral(uint bits) {
    vec2 xy = vec2(bits & 4095u, (bits >> 12) & 4095u) * (2.0 / 4095.0) - 1.0;
    vec3 n = vec3(xy, 1.0 - abs(xy.x) - abs(xy.y));
    n.xy += mix(vec2(1.0), vec2(-1.0), greaterThanEqual(xy, vec2(0.0))) * max(-n.z, 0.0);
    return normalize(n);
}

uint bytes(vec3 encoded) {
    uvec3 b = uvec3(round(encoded * 255.0));
    return b.x | (b.y << 8) | (b.z << 16);
}
