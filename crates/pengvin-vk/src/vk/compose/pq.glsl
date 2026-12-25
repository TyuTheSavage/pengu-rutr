const float m1 = 2610.0 / 16384.0;
const float m2 = 2523.0 / 32.0;
const float c1 = 3424.0 / 4096.0;
const float c2 = 2413.0 / 128.0;
const float c3 = 2392.0 / 128.0;

vec3 decode_pq(vec3 code) {
    vec3 p = pow(clamp(code, 0.0, 1.0), vec3(1.0 / m2));
    return pow(max(p - c1, 0.0) / (c2 - c3 * p), vec3(1.0 / m1)) * 100.0;
}

vec3 encode_pq(vec3 light) {
    vec3 p = pow(clamp(light, 0.0, 100.0) * 0.01, vec3(m1));
    return pow((c1 + c2 * p) / (1.0 + c3 * p), vec3(m2));
}
