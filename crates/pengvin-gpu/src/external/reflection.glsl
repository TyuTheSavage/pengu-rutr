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

uint rgb9e5(vec3 c) {
    c = clamp(c, vec3(0.0), vec3(65408.0));
    float peak = max(uintBitsToFloat(0x37800000u), max(c.r, max(c.g, c.b)));
    uint bias = (floatBitsToUint(peak) + 0x07804000u) & 0x7f800000u;
    precise vec3 mantissa = c + uintBitsToFloat(bias);
    uvec3 m = floatBitsToUint(mantissa) & 511u;
    return m.r | (m.g << 9) | (m.b << 18) | ((bias << 4) + 0x10000000u);
}

vec3 light9(uint packed) {
    return vec3((uvec3(packed) >> uvec3(0, 9, 18)) & 511u) * uintBitsToFloat(((packed >> 27) + 103u) << 23);
}
