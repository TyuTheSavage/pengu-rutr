const float TURN = 0.15915493667125702;
const float UNIT24 = 5.9604644775390625e-8;
const float PAIR24 = 1.1920928955078125e-7;
const float HUNDREDTH = 0.01;
const float THOUSANDTH = 0.001;
const float FAINT = 0.0001;
const uint M24 = 0x00ffffffu;
const uint HASH_MUL = 0x00c083c5u;
const uint HASH_ADD = 0x3c6ef35fu;

float sat(float x) { return clamp(x, 0.0, 1.0); }
float bend3(vec3 a, vec3 b) { return fma(a.x, b.x, fma(a.y, b.y, a.z * b.z)); }
float size2(vec3 v) { return fma(v.x, v.x, fma(v.z, v.z, v.y * v.y)); }
vec3 blend3(vec3 a, vec3 b, float t) { return fma(b - a, vec3(t), a); }
vec3 crossed(vec3 a, vec3 b) { return fma(-a.zxy, b.yzx, a.yzx * b.zxy); }
uint mad24(uint a, uint b, uint c) { return (a & M24) * (b & M24) + c; }
uint folded(uint x) { return (x >> 12u) ^ x; }
uint stirred(uint x) { return mad24(HASH_MUL, x, HASH_ADD); }
float fromBits(uint x) { return uintBitsToFloat(x); }
vec4 shares(uint x) {
    vec4 v = vec4(uvec4(x, x >> 8u, x >> 16u, x >> 24u) & 255u);
    return fma(v, vec4(fromBits(0x3b808081u)), v * fromBits(0xaf7efeffu));
}

vec3 columns(vec3 v, vec3 a, vec3 b, vec3 c) { return fma(v.zzz, c, fma(v.yyy, b, v.xxx * a)); }
vec4 columnsAt(vec3 v, vec4 a, vec4 b, vec4 c, vec4 d) { return fma(v.zzzz, c, fma(v.yyyy, b, fma(v.xxxx, a, d))); }

void frameOf(uint code, out vec3 normal, out vec3 tangent) {
    vec2 xy = int(code) < 0
        ? fma(vec2(code & 0x3ffu, bitfieldExtract(code, 10, 10)), vec2(fromBits(0x3b002008u)), vec2(-1.0))
        : fma(vec2(code & 0xffu, bitfieldExtract(code, 8, 8)), vec2(fromBits(0x3c008081u)), vec2(-1.0));
    float z = 1.0 - abs(xy.x) - abs(xy.y);
    float fold = sat(-z);
    xy += mix(vec2(fold), vec2(-fold), greaterThanEqual(xy, vec2(0.0)));
    normal = vec3(xy, z) * inversesqrt(fma(z, z, fma(xy.y, xy.y, xy.x * xy.x)));
    if (int(code) < 0) {
        float turns = TURN * fma(fromBits(0x3bc9422cu), float(bitfieldExtract(code, 20, 10)), fromBits(0xc0490fdbu));
        float s = sine(turns), c = cosine(turns);
        float side = 0.0 <= normal.z ? 1.0 : -1.0;
        float over = 1.0 / (side + normal.z);
        float a = side * normal.x;
        float b = normal.y * over * normal.x;
        tangent = vec3(
            fma(fma(over * normal.x, a, -1.0), c, -s * b),
            fma(side * b, c, -s * (normal.y * over * normal.y - side)),
            fma(a, c, -s * normal.y));
    } else {
        vec2 uv = fma(vec2(bitfieldExtract(code, 16, 7), bitfieldExtract(code, 23, 7)), vec2(fromBits(0x3c810204u)), vec2(-1.0));
        float w = 1.0 - abs(uv.x) - abs(uv.y);
        float under = sat(-w);
        uv += mix(vec2(under), vec2(-under), greaterThanEqual(uv, vec2(0.0)));
        tangent = vec3(uv, w) * inversesqrt(fma(w, w, fma(uv.y, uv.y, uv.x * uv.x)));
    }
}

float zoneAt(vec2 at) {
    Block zones = recordsAt(sceneTable, S_ZONES, 8u);
    vec2 place = fromBits(0x3b000000u) * (at - fixedF2(zones, 0u, 0u));
    if (!(all(lessThanEqual(vec2(0.0), place)) && all(lessThan(place, vec2(2.0))))) return 0.0;
    uint tile = (uint(place.y) << 1u) + uint(place.x);
    uint image = bytes1(bytesAt(sceneTable, S_ZONES, 4u), tile << 2u, 8u);
    return sampleHeap2(image, samplerAt(samplerHeap, 0x0410u), vec2(fract(place.x), 1.0 - fract(place.y))).y;
}

float nearness(vec3 origin, float start, float falloff) {
    if (start <= 0.0) return 1.0;
    vec3 way = origin - fixedF4(constantsAt(modelTable, M_CAMERA), 0u, 0x0050u).yzw;
    float far = sat(falloff * (sqrt(size2(way)) - start));
    return 1.0 - sampleBase1(imageAt(modelTable, M_CURVE), samplerAt(samplerHeap, 0x0410u), 1.0 - far).z;
}

vec3 windAt(vec3 at, float share, bool was) {
    uint half_ = was ? 0x2a8u : 0u;
    Block wind_ = recordsAt(sceneTable, S_WIND, 8u);
    Sampler smooth_ = samplerAt(samplerHeap, 0x0400u);
    uint flags = fixed1(wind_, half_, 0x8cu);
    float weight = fixedF1(wind_, half_, 0x5cu) * share;

    vec3 wind = vec3(0.0);
    float held = 0.0;
    float inner = 0.0;
    if ((flags & 4u) != 0u) {
        vec3 from = fixedF3(wind_, half_, 0x1e8u);
        vec3 scale = fixedF3(wind_, half_, 0x20cu);
        vec3 uvw = fixedF1(wind_, half_, 0x21cu) * (scale * (at - from));
        vec3 d = abs(uvw - 0.5);
        if (all(lessThanEqual(d, vec3(0.5)))) {
            vec4 s = sampleBase3(imageEither(sceneTable, was, S_VOLUME, S_VOLUME_WAS), smooth_, uvw);
            wind = s.xyz;
            inner = sat(s.w * weight);
            held = sat(fromBits(0xc1200000u) * (max(max(d.y, d.z), d.x) - 0.5));
        }
    } else {
        vec3 from = fixedF3(wind_, half_, 0x128u);
        vec3 scale = fixedF3(wind_, half_, 0x14cu);
        vec3 uvw = fixedF1(wind_, half_, 0x15cu) * (scale * (at - from));
        vec3 d = abs(uvw - 0.5);
        if (all(lessThanEqual(d, vec3(0.5)))) {
            wind = sampleBase3(imageEither(sceneTable, was, S_SPEED, S_SPEED_WAS), smooth_, uvw).xyz;
            if (weight > 0.0 && (flags & 2u) != 0u) {
                float dense = sampleBase3(imageAt(sceneTable, S_DENSITY), smooth_, uvw).x;
                float slow = 1.0 / fixedF1(wind_, half_, 0x174u);
                float power = fma(-sqrt(size2(wind)), slow, 2.0 - fixedF1(wind_, half_, 0x60u));
                power = clamp(power, THOUSANDTH, 1.0);
                inner = sat((1.0 - exp2(log2(1.0 - dense) * (1.0 / power))) * weight);
            }
            held = sat(fromBits(0xc0a00000u) * (max(max(d.y, d.z), d.x) - 0.5));
        }
    }

    if (inner > 0.0) {
        vec3 from = fixedF3(wind_, half_, 0x248u);
        vec3 scale = fixedF3(wind_, half_, 0x26cu);
        vec3 uvw = fixedF1(wind_, half_, 0x27cu) * (scale * (at - from));
        vec3 s = fixedF1(wind_, half_, 0x124u) * sampleBase3(imageEither(sceneTable, was, S_INNER, S_INNER_WAS), smooth_, uvw).xyz;
        wind = blend3(wind, s, inner);
        held = 1.0;
    }

    vec4 drift = fixedF4(wind_, half_, 0xa0u);
    vec2 speeds = fixedF2(wind_, half_, 0xb0u);
    float speed = fma(speeds.y - speeds.x, sat(drift.w * at.z), speeds.x);
    if (held < 1.0) {
        vec3 from = fixedF3(wind_, half_, 0x188u);
        vec3 scale = fixedF3(wind_, half_, 0x1acu);
        vec3 uvw = scale * (fixedF1(wind_, half_, 0x1bcu) * (at - from));
        vec3 d = abs(uvw - 0.5);
        if (all(lessThanEqual(d, vec3(0.5)))) {
            vec3 s = sampleBase3(imageEither(sceneTable, was, S_MIDDLE, S_MIDDLE_WAS), smooth_, uvw).xyz;
            s = blend3(drift.xyz * speed, s, fixedF1(wind_, half_, 0x120u));
            wind = blend3(s, wind, held);
            held = sat(fromBits(0xc1200000u) * (max(max(d.y, d.z), d.x) - 0.5));
        }
    }
    if (inner != 0.0) return wind;

    if (held < 1.0 || (flags & 4u) == 0u) {
        Sampler rough = samplerAt(samplerHeap, 0x0420u);
        vec4 a = fixedF4(wind_, half_, 0xb8u);
        vec4 b = fixedF4(wind_, half_, 0xc8u);
        uint gusts = fixed1(wind_, half_, 0x11cu);
        vec3 push = vec3(0.0);
        vec3 way = vec3(0.0);
        if (gusts != 0u) {
            vec3 ripple = sampleBase2(imageAt(sceneTable, S_RIPPLE), rough, a.z * (at.xy - a.xy)).xyz;
            vec3 gusty = vec3(b.w, fixedF2(wind_, half_, 0xd8u)) * sampleBase2(imageAt(sceneTable, S_ROUGH), rough, b.z * (at.xy - b.xy)).xyz;
            Block list = recordsAt(sceneTable, S_GUSTS, 4u);
            if (was) list = recordsAt(sceneTable, S_GUSTS_WAS, 4u);
            Image gust = imageAt(sceneTable, S_GUST);
            vec2 off = a.w * fma(vec2(2.0), ripple.xy, vec2(-1.0));
            float whole = size2(ripple);
            vec3 side = whole > THOUSANDTH ? ripple * inversesqrt(whole) : vec3(0.0);
            [[dont_unroll]] for (uint k = 0u; k < gusts; ++k) {
                uint row = k * 60u;
                vec4 r0 = fixedF4(list, row, 0u);
                vec4 r1 = fixedF4(list, row, 16u);
                vec4 r2 = fixedF4(list, row, 32u);
                vec2 r3 = fixedF2(list, row, 52u);
                vec3 d = vec3(at.xy - r0.xy + off, at.z - r0.z);
                float u = bend3(r2.yzw, d);
                float v = bend3(vec3(r0.w, r1.xy), d);
                vec3 s = sampleBase2(gust, rough, vec2(r3.x * u, -r3.x * v)).xyz;
                vec3 to = vec3(r1.zw, r2.x);
                way = mix(way, to, lessThan(abs(way), abs(to)));
                push = max(push, r3.y * gusty * s * side);
            }
        }
        wind = fma(way, vec3(push.y + push.x + push.z), wind);
    }
    if (held >= 1.0) return wind;

    vec4 a = fixedF4(wind_, half_, 0xe8u);
    vec4 b = fixedF4(wind_, half_, 0x100u);
    vec2 c = fixedF2(wind_, half_, 0x110u);
    uint wakes = fixed1(wind_, half_, 0u);
    Image ground = imageAt(sceneTable, S_GROUND);
    vec2 uv = vec2(b.y * (at.x - a.y), fma(-b.z, at.y - a.z, 1.0));
    vec4 g = gatherClamped(ground, uv);
    vec2 cell = fract(fma(vec2(sizeAt(sceneTable, S_GROUND)), uv, vec2(-0.5)));
    float zw = g.z - g.w, xw = g.x - g.w;
    float twist = (g.y - g.z) - xw;
    float top = fma(zw, cell.x, g.w);
    float low = fma(g.y - g.x, cell.x, g.x);
    float height = fma(b.x, fma(low - top, cell.y, top), a.w);
    float across = c.y * zw;
    vec3 up = vec3(
        c.x * 2.0 * fma(fma(c.y, g.y, fma(-c.y, g.x, -across)), cell.y, across),
        b.w * -2.0 * fma(c.y * twist, cell.x, c.y * xw),
        c.x * 2.0 * (b.w * 2.0));
    up *= inversesqrt(size2(up));

    vec3 pushed = vec3(0.0);
    uint first = was ? wakes : 0u;
    Block list = constantsAt(sceneTable, S_WAKES);
    float over = at.z - height;
    [[dont_unroll]] for (uint k = first; k < first + wakes; ++k) {
        uint row = k * 0x90u;
        vec4 w0 = fixedF4(list, row, 0u);
        vec4 w1 = fixedF4(list, row, 0x18u);
        vec4 w2 = fixedF4(list, row, 0x28u);
        vec4 w3 = fixedF4(list, row, 0x38u);
        float w4 = fixedF1(list, row, 0x48u);
        vec3 w5 = fixedF3(list, row, 0x50u);
        vec3 w6 = fixedF3(list, row, 0x60u);
        vec3 w7 = fixedF3(list, row, 0x70u);
        uvec4 w8 = fixed4(list, row, 0x80u);
        vec2 place = vec2(w1.x * (at.x - w0.x), fma(-w1.y, at.y - w0.y, 1.0));
        vec3 s = sampleLevel2(imageInHeap(w8.w), smooth_, place, fromBits(w8.y) * (at.z - w0.z)).xyz;
        float under = sat(w2.w * (w2.z - over));
        float rise = w3.y * (over - w3.x);
        float above = sat(rise);
        float level = above > 0.0 ? w2.x * above : w1.w * under;
        float steep = 1.0 - max(above, under);
        float on = max(0.0, rise) < 1.0 ? fromBits(w8.x) : 0.0;
        vec3 v = clamp(w5 * (s - vec3(w3.zw, w4)), vec3(0.0), vec3(1.0));
        v = fma(w7, v, w6);
        float flat2 = fma(v.x, v.x, v.y * v.y);
        float whole = size2(v);
        if (w8.z == 1u) v.xy *= flat2 > FAINT ? inversesqrt(flat2) : 0.0;
        else if (w8.z == 2u) v *= whole > FAINT ? inversesqrt(whole) : 0.0;
        pushed = fma(vec3(level * v.xy, w2.y * v.z * steep), vec3(on), pushed);
    }

    vec3 total = fma(drift.xyz, vec3(speed), pushed);
    float into = fma(up.x, total.x, fma(up.y, total.y, -(up.z * total.z)));
    vec3 along = vec3(fma(vec2(-into), up.xy, total.xy), fma(up.z, into, total.z));
    float kept = size2(along);
    vec3 slope = kept > THOUSANDTH ? inversesqrt(kept) * along * sqrt(size2(total)) : vec3(0.0);
    vec3 e = fixedF3(wind_, half_, 0xe0u);
    vec3 far = blend3(total, slope, e.z * sat(e.y * (e.x + (height - at.z))));
    return blend3(far, wind, held);
}

vec3 seedOf(uint seed) {
    uint a = stirred(seed);
    uint m = mad24(HASH_MUL, a, 0u);
    uint b = m + HASH_ADD;
    uint c = stirred(m + 0x4cdf5a75u);
    uint d = mad24(b, c, a);
    uint e = mad24(d, c, b);
    uint f = mad24(d, e, c);
    uint x = mad24(folded(e), folded(f), folded(d)) & M24;
    uint y = mad24(x, folded(f), folded(e)) & M24;
    uint z = mad24(x, y, folded(f)) & M24;
    return vec3(float(x), float(y), UNIT24 * float(z));
}

vec4 branchNoise(uint seed, vec2 at, float turns, uint packed, out uint next) {
    uint a = stirred(seed);
    uint b = stirred(a);
    uint c = mad24(HASH_MUL, b, a);
    uint d = mad24(HASH_MUL, c, b);
    uint e = mad24(HASH_MUL, folded(d), folded(c));
    uint f = mad24(HASH_MUL, e, folded(d));
    uint x = folded(e) & M24;
    uint y = folded(f) & M24;
    uint g = stirred(x);
    uint h = stirred(g);
    uint i = mad24(HASH_MUL, h, g);
    uint j = mad24(HASH_MUL, i, h);
    uint k = mad24(HASH_MUL, folded(j), folded(i));
    uint l = mad24(HASH_MUL, k, folded(j));
    next = folded(k);
    vec2 from = UNIT24 * (vec2(x, y) + at);
    vec2 way = fma(vec2(PAIR24), vec2(next & M24, folded(l) & M24), vec2(-1.0));
    way *= inversesqrt(fma(way.y, way.y, way.x * way.x));
    vec2 pace = HUNDREDTH * unpackHalf2x16(packed) * turns;
    Image noise = imageAt(sceneTable, S_NOISE);
    Sampler wrap = samplerAt(samplerHeap, 0x0430u);
    return vec4(
        sampleBase2(noise, wrap, fma(way, vec2(pace.x), from)).xy,
        sampleBase2(noise, wrap, fma(way, vec2(pace.y), from)).xy);
}

vec3 beam(vec4 shape, float over, float s, float a, float b, mat3 axes, out vec2 turned) {
    float s2 = s * s;
    float reach = fma(shape.x, s2 * s2, s2 * shape.z);
    float tilt = fma(shape.y, s2, shape.w) * s * over;
    vec2 d = reach * vec2(a, b);
    vec2 r = tilt * vec2(a, b);
    turned = r;
    vec2 h = fma(r, r, vec2(1.0));
    vec2 k = mix(vec2(0.0), d / r * (sqrt(h) - 1.0), greaterThan(abs(r), vec2(THOUSANDTH)));
    vec2 less = inversesqrt(h);
    vec3 first = fma(vec3(-d.x), axes[0], k.x * axes[2]) * less.x;
    vec3 second = fma(vec3(-d.y), axes[1], k.y * axes[2]);
    return fma(-second, vec3(less.y), -first);
}

float strengthAt(uint speeds, float speed) {
    vec2 s = unpackHalf2x16(speeds);
    float u = sat((speed - s.x) * (1.0 / (s.y - s.x)));
    return sampleBase1(imageAt(modelTable, M_CURVE), samplerAt(samplerHeap, 0x0410u), u).x;
}

vec2 pushOn(mat3 axes, vec3 way, vec4 noise, float strength, uint swings, float stiff) {
    vec2 s = unpackHalf2x16(swings);
    float swing = fma(strength, s.y - s.x, s.x);
    vec2 n = fma(2.0 * (noise.zw - noise.xy), vec2(strength), fma(vec2(2.0), noise.xy, vec2(-1.0))) * swing;
    return fma(vec2(bend3(axes[0], way), bend3(axes[1], way)), vec2(strength * stiff), n);
}

vec4 shapeOf(uint head, out float over) {
    bool one = (head & 0x100u) != 0u;
    vec2 low = (head & 0x200u) != 0u
        ? (one ? vec2(fromBits(0x3cc955b4u), fromBits(0x3ebac92au)) : vec2(fromBits(0x3e0488c6u), fromBits(0x3ebfc7c5u)))
        : (one ? vec2(fromBits(0x3ecc3fc4u), fromBits(0x3eaa4a8cu)) : vec2(fromBits(0x3f41080bu), fromBits(0x3e633333u)));
    vec2 high = (head & 0x200u) != 0u
        ? (one ? vec2(0.0) : vec2(fromBits(0xbca3d70au), fromBits(0x3df5c28fu)))
        : (one ? vec2(fromBits(0xbc23d70au), fromBits(0x3e6147aeu)) : vec2(0.0, fromBits(0x3e99999au)));
    vec2 shape = (head & 0x400u) != 0u ? high : low;
    float tilt = (head & 0x700u) == 0x600u ? -4.0 : 4.0;
    over = 1.0 / max(FAINT, unpackHalf2x16(head).y);
    return vec4(shape.x, tilt * shape.x, shape.y, 2.0 * shape.y);
}

struct Flutter {
    vec2 from;
    vec2 way;
};

Flutter flutterOf(vec2 at, uint leaf) {
    uint a = stirred(floatBitsToUint(UNIT24 * at.x));
    uint b = stirred(floatBitsToUint(UNIT24 * at.y));
    uint c = stirred(leaf);
    uint d = mad24(b, c, a);
    uint e = mad24(d, c, b);
    uint f = mad24(d, e, c);
    uint x = mad24(folded(e), folded(f), folded(d)) & M24;
    uint y = mad24(x, folded(f), folded(e)) & M24;
    uint z = mad24(x, y, folded(f)) & M24;
    a = stirred(x);
    b = stirred(y);
    c = stirred(z);
    d = mad24(b, c, a);
    e = mad24(d, c, b);
    f = mad24(d, e, c);
    uint u = mad24(folded(e), folded(f), folded(d)) & M24;
    uint v = mad24(u, folded(f), folded(e)) & M24;
    vec2 way = fma(vec2(PAIR24), vec2(u, v), vec2(-1.0));
    return Flutter(UNIT24 * vec2(x, y), way * inversesqrt(fma(way.y, way.y, way.x * way.x)));
}
