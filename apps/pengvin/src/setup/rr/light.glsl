vec3 unpackLight(uint packedLight) {
    uvec3 mantissa = uvec3(packedLight, packedLight >> 9, packedLight >> 18) & 511u;
    return vec3(mantissa) * exp2(float(packedLight >> 27) - 24.0);
}

uint packLight(vec3 rgb) {
    rgb = clamp(rgb, vec3(0.0), vec3(65408.0));
    float peak = max(uintBitsToFloat(0x37800000u), max(rgb.r, max(rgb.g, rgb.b)));
    uint bias = (floatBitsToUint(peak) + 0x07804000u) & 0x7f800000u;
    precise vec3 biased = rgb + uintBitsToFloat(bias);
    uvec3 mantissa = floatBitsToUint(biased) & 511u;
    return mantissa.r | (mantissa.g << 9) | (mantissa.b << 18) | ((bias << 4) + 0x10000000u);
}
