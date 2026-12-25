vec2 ds_two_sum(float a, float b) {
    precise float s = a + b;
    precise float v = s - a;
    precise float sv = s - v;
    precise float ea = a - sv;
    precise float eb = b - v;
    precise float e = ea + eb;
    return vec2(s, e);
}

vec2 ds_fast_two_sum(float a, float b) {
    precise float s = a + b;
    precise float sa = s - a;
    precise float e = b - sa;
    return vec2(s, e);
}

vec2 ds_two_prod(float a, float b) {
    precise float p = a * b;
    precise float e = fma(a, b, -p);
    return vec2(p, e);
}

vec2 ds_mul(vec2 a, vec2 b) {
    vec2 pe = ds_two_prod(a.x, b.x);
    precise float e = fma(a.y, b.x, pe.y);
    e = fma(a.x, b.y, e);
    return ds_fast_two_sum(pe.x, e);
}

vec2 ds_add(vec2 a, vec2 b) {
    vec2 se = ds_two_sum(a.x, b.x);
    precise float e = se.y + a.y;
    e = e + b.y;
    return ds_fast_two_sum(se.x, e);
}

// Matches GFX10 v_sin_f32 / v_cos_f32 of turns (same double-single polynomial as pengvin-shader/src/spirv/turns.rs).
float turns_trig(float angle, bool cosine) {
    float whole = roundEven(angle);
    precise float turn = angle - whole;
    float size = abs(turn);
    bool near = size <= 0.125;
    bool middle = (!near) && (size < 0.375);
    precise float left = 0.25 - size;
    precise float rest = 0.5 - size;
    float n = near ? size : (middle ? abs(left) : rest);
    bool use_cos = middle ? (!cosine) : cosine;

    bool small = n < uintBitsToFloat(0x32000000u);
    precise float s_scaled = small ? (n * uintBitsToFloat(0x5b800000u)) : n;
    float u_arg = small ? 0.0 : n;
    vec2 u = ds_two_prod(u_arg, u_arg);

    precise float pf = uintBitsToFloat(use_cos ? 0x40fce9c5u : 0x40747a1au);
    pf = fma(pf, u.x, uintBitsToFloat(use_cos ? 0xc1d368f9u : 0xc17183a8u));
    pf = fma(pf, u.x, uintBitsToFloat(use_cos ? 0x4270fa83u : 0x42283c1au));
    pf = fma(pf, u.x, uintBitsToFloat(use_cos ? 0xc2aae9e4u : 0xc2996966u));

    vec2 q = vec2(pf, 0.0);
    q = ds_add(ds_mul(q, u), vec2(uintBitsToFloat(use_cos ? 0x4281e0f8u : 0x42a335e3u), uintBitsToFloat(use_cos ? 0x3601b5acu : 0x35eeb55cu)));
    q = ds_add(ds_mul(q, u), vec2(uintBitsToFloat(use_cos ? 0xc19de9e6u : 0xc2255de7u), uintBitsToFloat(use_cos ? 0xb51be45eu : 0xb544b7cau)));
    q = ds_add(ds_mul(q, u), vec2(uintBitsToFloat(use_cos ? 0x3f800000u : 0x40c90fdbu), uintBitsToFloat(use_cos ? 0x00000000u : 0xb43bbd2eu)));

    precise float cos_val = q.x + q.y;
    vec2 sp = ds_two_prod(s_scaled, q.x);
    precise float slo = fma(s_scaled, q.y, sp.y);
    precise float sin_raw = sp.x + slo;
    precise float sin_dn = sin_raw * uintBitsToFloat(0x23800000u);
    float sin_val = small ? sin_dn : sin_raw;
    float v_raw = use_cos ? cos_val : sin_val;

    uint v_bits = floatBitsToUint(v_raw);
    float v = ((v_bits & 0x7fffffffu) < 0x00800000u) ? 0.0 : v_raw;

    bool far = (!near) && (!middle);
    bool cos_neg = near ? false : (middle ? (left < 0.0) : far);
    bool neg = (cosine ? cos_neg : (turn < 0.0)) && (v != 0.0);
    v = neg ? -v : v;
    if (!cosine && angle == 0.0) {
        v = angle;
    }
    return isinf(angle) ? uintBitsToFloat(0x7fc00000u) : v;
}
