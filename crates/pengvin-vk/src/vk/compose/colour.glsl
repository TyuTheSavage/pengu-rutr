vec3 encode(vec3 v) {
    return mix(v * 12.92, pow(v, vec3(1.0 / 2.4)) * 1.055 - 0.055, greaterThan(v, vec3(0.0031308)));
}

vec3 decode(vec3 v) {
    return mix(v * (1.0 / 12.92), pow((v + 0.055) * (1.0 / 1.055), vec3(2.4)), greaterThan(v, vec3(0.04045)));
}

vec3 rec2020_to_rec709(vec3 v) {
    return vec3(dot(vec3(1.6605, -0.5876, -0.0728), v),
                dot(vec3(-0.1246, 1.1329, -0.0083), v),
                dot(vec3(-0.0182, -0.1006, 1.1187), v));
}

vec3 rec709_to_rec2020(vec3 v) {
    return vec3(dot(vec3(0.6274, 0.3293, 0.0433), v),
                dot(vec3(0.0691, 0.9195, 0.0114), v),
                dot(vec3(0.0164, 0.0880, 0.8956), v));
}
