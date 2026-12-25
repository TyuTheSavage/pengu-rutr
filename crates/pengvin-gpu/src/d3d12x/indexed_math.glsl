uint f2uSat(float a) {
    if (isnan(a)) return 0u;
    float hi = uintBitsToFloat(0x4f800000u);
    float prev = uintBitsToFloat(0x4f7fffffu);
    float safe = nclamp(a, 0.0, prev);
    return (a >= hi) ? 0xffffffffu : uint(safe);
}

int f2iSat(float a) {
    if (isnan(a)) return 0;
    float lo = uintBitsToFloat(0xcf000000u);
    float hi = uintBitsToFloat(0x4f000000u);
    float prev = uintBitsToFloat(0x4effffffu);
    float safe = nclamp(a, lo, prev);
    return (a >= hi) ? 2147483647 : int(safe);
}

vec2 twoSum(float a, float b) {
    precise float s = a + b;
    precise float v = s - a;
    precise float sv = s - v;
    precise float ea = a - sv;
    precise float eb = b - v;
    precise float err = ea + eb;
    return vec2(s, err);
}

vec2 fastTwoSum(float a, float b) {
    precise float s = a + b;
    precise float sa = s - a;
    precise float err = b - sa;
    return vec2(s, err);
}

vec2 twoProd(float a, float b) {
    precise float p = a * b;
    precise float err = fma(a, b, -p);
    return vec2(p, err);
}

vec2 dsMul(vec2 a, vec2 b) {
    vec2 pe = twoProd(a.x, b.x);
    precise float err = fma(a.y, b.x, pe.y);
    err = fma(a.x, b.y, err);
    return fastTwoSum(pe.x, err);
}

vec2 dsAdd(vec2 a, vec2 b) {
    vec2 se = twoSum(a.x, b.x);
    precise float err = se.y + a.y;
    err = err + b.y;
    return fastTwoSum(se.x, err);
}

float wideLog2(float a) {
    uint x = floatBitsToUint(a);
    if ((x & 0x7f800000u) == 0u) x &= 0x80000000u;
    uint m = (x & 0x007fffffu) | 0x3f800000u;
    uint e = (x >> 23u) - 127u;
    if (m > 0x3fb504f3u) { m -= 0x00800000u; e += 1u; }
    precise float t = uintBitsToFloat(m) - 1.0;
    vec2 d01 = twoSum(t, uintBitsToFloat(0xbd7876cdu));
    precise float d1 = d01.y + uintBitsToFloat(0x30024c99u);
    vec2 d = fastTwoSum(d01.x, d1);
    vec2 u = dsMul(d, vec2(uintBitsToFloat(0x403504f3u), uintBitsToFloat(0x334fe77au)));
    precise float qf = uintBitsToFloat(0xb57442b9u);
    qf = fma(qf, u.x, uintBitsToFloat(0x364705e2u));
    qf = fma(qf, u.x, uintBitsToFloat(0xb6eb354fu));
    qf = fma(qf, u.x, uintBitsToFloat(0x37c42843u));
    qf = fma(qf, u.x, uintBitsToFloat(0xb8ac16e6u));
    qf = fma(qf, u.x, uintBitsToFloat(0x39935dfau));
    qf = fma(qf, u.x, uintBitsToFloat(0xba809591u));
    vec2 q = vec2(qf, 0.0);
    q = dsAdd(dsMul(q, u), vec2(uintBitsToFloat(0x3b672013u), uintBitsToFloat(0xae7fda80u)));
    q = dsAdd(dsMul(q, u), vec2(uintBitsToFloat(0xbc584263u), uintBitsToFloat(0x2e8dbd7bu)));
    q = dsAdd(dsMul(q, u), vec2(uintBitsToFloat(0x3d579f10u), uintBitsToFloat(0x30003cefu)));
    q = dsAdd(dsMul(q, u), vec2(uintBitsToFloat(0xbe716318u), uintBitsToFloat(0xb1aaa555u)));
    q = dsAdd(dsMul(q, u), vec2(uintBitsToFloat(0x3fb347deu), uintBitsToFloat(0x329aa049u)));
    vec2 tp = twoProd(t, q.x);
    precise float tq_lo = fma(t, q.y, tp.y);
    vec2 tq = fastTwoSum(tp.x, tq_lo);
    precise float ef = float(int(e));
    vec2 se = twoSum(ef, tq.x);
    precise float err = se.y + tq.y;
    precise float res_f = se.x + err;
    uint r = floatBitsToUint(res_f);
    uint size = x & 0x7fffffffu;
    if ((x & 0x80000000u) != 0u) r = 0xffc00000u;
    if (size == 0u) r = 0xff800000u;
    if (size > 0x7f800000u || x == 0x7f800000u) r = x;
    return uintBitsToFloat(r);
}

#ifdef SM120
#define LOG2(x) log2(x)
#else
#define LOG2(x) wideLog2(x)
#endif
