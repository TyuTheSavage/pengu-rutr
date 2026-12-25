float reflectance(float f0, float alpha, float facing) {
    vec4 x = vec4(1.0, facing, facing * facing, facing * facing * facing);
    vec4 y = vec4(1.0, alpha, alpha * alpha, alpha * alpha * alpha);
    float bias = dot(vec2(0.99044 - 1.28514 * x.y, 1.29678 - 0.755907 * x.y), y.xy)
        / dot(vec3(dot(vec3(1.0, 2.92338, 59.4188), x.xyw), dot(vec3(20.3225, -27.0302, 222.592), x.xyw), dot(vec3(121.563, 626.13, 316.627), x.xyw)), y.xyw);
    float scale = dot(vec2(0.0365463 + 3.32707 * x.y, 9.0632 - 9.04756 * x.y), y.xy)
        / dot(vec3(dot(vec3(1.0, 3.59685, -1.36772), x.xzw), dot(vec3(9.04401, -16.3174, 9.22949), x.xzw), dot(vec3(5.56589, 19.7886, -20.2123), x.xzw)), y.xyw);
    return clamp(f0 * max(scale, 0.0) + max(bias, 0.0) * min(f0 * 50.0, 1.0), 0.0, 1.0);
}
