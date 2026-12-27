#version 460
#extension GL_GOOGLE_include_directive : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_quad : require
#extension GL_KHR_shader_subgroup_vote : require

layout(early_fragment_tests) in;
layout(location = 0) out vec4 lit;
layout(location = 1) out uint diffuseLight;

layout(push_constant, std430) uniform Root { uint word[64]; } root;
#include "nvk.glsl"

#if defined(SHEEN) || defined(TRANSLUCENT) || defined(EMISSIVE)
#define THIN
#endif
#if defined(LACQUER) || defined(WET)
#define COAT
#endif

#define SCENE root.word[40]
#define PASS root.word[41]
#define TEXTURES root.word[46]

const uint CONE = 1u;
const uint BALL = 0u;
const uint TUBE = 2u;
const uint NOTHING = 0x1ffu;

layout(constant_id = 0) const uint linearClamp = 0u;
layout(constant_id = 1) const uint smoothClamp = 0u;
layout(constant_id = 2) const uint smoothWrap = 0u;
layout(constant_id = 3) const uint smoothBorder = 0u;
layout(constant_id = 4) const uint nearestClamp = 0u;
layout(constant_id = 5) const uint nearestBorder = 0u;

#define bits(x) uintBitsToFloat(x)

spirv_instruction(set = "RADV.alu", id = 1) float sineOfTurns(float x);
spirv_instruction(set = "RADV.alu", id = 2) float cosineOfTurns(float x);
float turnsOf(float x) { x *= bits(0x3e22f983u); return x - roundEven(x); }

#define blockAt(table, offset) constantsOf(tableRow(table, offset))
#define rowsAt(table, offset, rows_) wholeRows(tableRow(table, offset), rows_)
#define wordAt(c, at) constant1(c, at)
#define scalarAt(c, at) bits(constant1(c, at))
#define pairAt(c, at) bits(constant2(c, at))
#define rowAt(c, at) bits(constantRow(c, at))

Constants wholeRows(uvec4 view, uint rows) {
    return Constants(packUint2x32(uvec2(view.x & ~15u, titleHigh(view.y))), min(view.z * rows, 4096u));
}

struct Records {
    uint64_t base;
    uint count;
};

Records recordsOf(uvec4 view) {
    return Records(packUint2x32(uvec2(view.x & ~3u, titleHigh(view.y))), view.z);
}

#define recordsAt(table, offset) recordsOf(tableRow(table, offset))
#define sceneRecords(offset) recordsAt(SCENE, offset)
#define record1(b, offset, live, at) moduleLoad1((b).base, offset, live, at, 4u, FIXED)
#define record2(b, offset, live, at) moduleLoad2((b).base, offset, live, at, 4u, FIXED)
#define record3(b, offset, live, at) moduleLoad3((b).base, offset, live, at, 4u, FIXED)
#define record4(b, offset, live, at) moduleLoad4((b).base, offset, live, at, 4u, FIXED)
#define looseScalar(b, at) bits(record1(b, 0u, (b).count != 0u, at))
#define loosePair(b, at) bits(record2(b, 0u, (b).count != 0u, at))
#define looseTriple(b, at) bits(record3(b, 0u, (b).count != 0u, at))
#define looseRow(b, at) bits(record4(b, 0u, (b).count != 0u, at))

#define sceneImage(offset) tableImage(SCENE, offset)
#define texel(offset, at) fetch2F(sceneImage(offset), at)
#define texelBits(offset, at) fetch2U(sceneImage(offset), at)
#define look(offset, filtering, at) sampleBase2(sceneImage(offset), filtering, at)
#define cellBits(image, at) fetch3U(image, at).x

float sat(float x) { return satFast(x); }
vec3 sat(vec3 v) { return vec3(sat(v.x), sat(v.y), sat(v.z)); }
vec4 sat4(vec4 v) { return vec4(sat(v.x), sat(v.y), sat(v.z), sat(v.w)); }
float most(vec3 v) { return max(max(v.x, v.y), v.z); }
float low(uint v) { return unpackHalf2x16(v).x; }
float high(uint v) { return unpackHalf2x16(v).y; }
float byte(uint v, int at) { return float(bitfieldExtract(v, at, 8)); }
bool bit(uint v, uint at) { return (v & 1u << at) != 0u; }
float square(float v) { return v * v; }
float ease(float v) { return fma(-2.0, v, 3.0); }
float light(vec3 c) { return fma(c.x, bits(0x3e59999au), fma(c.z, bits(0x3d93a92au), bits(0x3f372474u) * c.y)); }
float inverseOf(float v) { float i = 1.0 / v; return isinf(i) ? abs(i) : i; }
float against(vec3 a, vec3 b) { return fma(a.x, b.x, fma(a.y, b.y, a.z * b.z)); }
float inverseLength(vec3 v) { return inversesqrt(against(v, v)); }
vec3 pointing(vec3 v) { return v * inverseLength(v); }
vec3 dulled(vec3 c, float by) { return fma(vec3(light(c)) - c, vec3(by), c); }

ivec2 eighth(ivec2 v) { return (v + (v >> 31 & 7)) >> 3; }

uint joined(uint v) {
    uint one = subgroupBroadcastFirst(v);
    return subgroupAll(v == one) ? one : subgroupOr(v);
}

uint joinedLeast(uint v) {
    uint one = subgroupBroadcastFirst(v);
    return subgroupAll(v == one) ? one : subgroupMin(v);
}

uint joinedMost(uint v) {
    uint one = subgroupBroadcastFirst(v);
    return subgroupAll(v == one) ? one : subgroupMax(v);
}

uint bytes(vec3 v) {
    uvec3 b = uvec3(255.0 * v);
    return b.x | b.y << 8 | b.z << 16;
}

vec3 unfold(vec2 e) {
    float z = 1.0 - abs(e.x) - abs(e.y);
    float t = sat(-z);
    vec2 p = mix(vec2(t), vec2(-t), greaterThanEqual(e, vec2(0.0))) + e;
    return pointing(vec3(p, z));
}

vec3 unpackNormal(vec3 packed) {
    uint n = bytes(packed);
    return unfold(fma(vec2(bits(0x3a000801u)), vec2(n & 4095u, n >> 12 & 4095u), vec2(-1.0)));
}

struct Surface {
    vec3 normal;
    vec3 view;
    vec3 mirror;
    vec3 specular;
    float grazing;
    float facing;
    float rough;
    float alpha;
    float masking;
    float blur;
    float gloss;
    float baseRough;
    float facing2;
#ifdef SHEEN
    vec3 sheen;
    float sheenAlpha;
    float sheenMasking;
    float sheenEnergy;
#endif
#ifdef THIN
    float thin;
    float tint;
    float forward;
    bool passes;
#endif
#ifdef COAT
    vec3 coatNormal;
    vec3 coatMirror;
    float coat;
    float coatBase;
    float coatRough;
    float coatFacing;
    float coatAlpha;
    float coatMasking;
    bool fromCoat;
#endif
};

#ifdef THIN
#define PASSES(s) (s).passes
#else
#define PASSES(s) false
#endif

#ifdef HAIR
struct Strand {
    vec3 normal;
    vec3 tangent;
    vec3 beside;
    vec3 soft;
    vec3 seen;
    float reflected;
    float through;
    float spread;
    vec3 passing;
    vec3 returning;
    vec3 trapped;
    vec3 strength;
};
#endif

struct Light {
    vec3 at;
    vec3 axis;
    vec3 up;
    vec3 side;
    vec3 way;
    float distance2;
    float radius;
    float size;
    float along;
    uint kind;
    uvec4 row0;
    uvec4 row1;
    uvec4 row2;
    uvec4 row3;
    uvec4 row4;
    uvec4 row5;
    uvec4 row7;
    bool masks;
    bool tints;
    uint mask;
    uint tint;
};

struct Sample {
    vec3 diffuseWay;
    vec3 specularWay;
#ifdef COAT
    vec3 coatWay;
#endif
    vec3 throughWay;
    float specularInverse;
    float specularFade;
    float gate;
    float diffuseFade;
    float throughFade;
    float distance2;
    vec3 mask;
    vec3 diffuseTint;
    vec3 specularTint;
};

vec3 mirrored(Surface s) {
#ifdef HAIR
    return s.mirror;
#else
    return fma(vec3(-2.0 * against(s.view, s.normal)), s.normal, s.view);
#endif
}

#ifdef COAT
vec3 coatMirrored(Surface s) { return fma(vec3(-2.0 * against(s.view, s.coatNormal)), s.coatNormal, s.view); }
#endif

#ifdef SHEEN
float sheenCurve(float a, float x) {
    float t = fma(-(1.0 - a), 1.0 - a, 1.0);
    float b = fma(bits(0x3f0169c0u), t, bits(0x4054c227u));
    float c = fma(bits(0x3cf78ff0u), t, bits(0x3e2c0ad0u));
    float d = fma(bits(0xbf3423b8u), t, bits(0xbfa31023u));
    float e = fma(bits(0xc071bda0u), t, bits(0x41ca9893u));
    if (0.5 > x) return fma(e, 1.0 / fma(exp2(log2(x) * c), b, 1.0), fma(d, x, fma(bits(0x3f0a0470u), t, bits(0xc09b826bu))));
    float middle = 2.0 * fma(e, 1.0 / fma(exp2(-c), b, 1.0), fma(t, bits(0xbeb423b8u), fma(bits(0x3f0a0470u), t, bits(0xc0afe46fu))));
    float y = 1.0 - x;
    float edge = fma(-d, y, fma(-bits(0x3f0a0470u), t, bits(0x409b826bu))) + middle;
    return fma(-e, 1.0 / fma(exp2(log2(y) * c), b, 1.0), edge);
}
#endif

uint keptWraps;
uint keptTiles;
uint keptBlocks;
uint keptColumns;
bool keptPacked;
#ifdef SHEEN
uint keptSplits;
#endif
#ifdef HAIR
uint keptLobes;
uint keptGlows;
#endif

float shadowOf(uint entry, ivec2 pixel) {
    float whole = float(entry) * (keptPacked ? bits(0x3d888889u) : bits(0x3b808081u));
    if (entry <= 0xffu) return whole;
    uint block = entry - 256u;
    uint row = block / keptColumns;
    uint shift = keptPacked ? 1u : 0u;
    uvec2 at = uvec2((uint(pixel.x) & 7u) >> shift, uint(pixel.y) & 7u) + (uvec2(block - row * keptColumns, row) << uvec2(3u - shift, 3u));
    uint value = fetch2U(keptBlocks, ivec2(at)).x;
    if (!keptPacked) return float(value) * bits(0x3b808081u);
    return float((pixel.x & 1) != 0 ? value >> 4 & 15u : value & 15u) * bits(0x3d888889u);
}

vec3 cubeAt(uint image, uint filtering, vec3 way) { return imageAt3(DIM_CUBE | AT_BASE, PLACED, image, filtering, way).xyz; }
vec3 cubeLevel(uint image, uint filtering, vec3 way, float level) { return imageAt4(DIM_CUBE | AT_LEVEL, PLACED, image, filtering, vec4(way, level)).xyz; }
vec3 maskAt(uint image, uint filtering, vec2 at) { return sampleBase2(image, filtering, at).xyz; }
vec3 maskLevel(uint image, uint filtering, vec2 at, float level) { return sampleLevel2(image, filtering, at, level).xyz; }

float rooted(float cosine) {
    float root = sqrt(abs(cosine));
    return fma(0.5, 0.0 <= cosine ? root : -root, 0.5);
}

vec2 wrapped(float cosine, float fade) {
    float size = sat(fma(bits(0x3c257eb5u), inversesqrt(fade), -bits(0x3c257eb5u)));
    return sampleBase2(keptWraps, linearClamp, vec2(rooted(cosine), sqrt(size))).xy;
}

float ending(Light l, float distance2) {
    float t = low(l.row0.w) * distance2;
    return square(sat(fma(-t, t, 1.0)));
}

float starting(Light l, float distance2) {
    return sat(fma(low(l.row3.w), distance2, bits(l.row3.z)));
}

vec3 toward(vec3 from, float by, vec3 to, float slack) {
    vec3 p = fma(vec3(by), to, from);
    return p * inversesqrt(against(p, p) + slack);
}

vec3 meetPlane(vec3 way, Light l, float gap, vec3 from, float scale, float bias) {
    float c = bits(0x3a83126fu) + sat(fma(scale, against(way, l.axis), bias));
    vec3 t = fma(vec3(-c), l.axis, way);
    return fma(t, vec3(gap * (1.0 / against(t, l.axis))), from);
}

vec3 metBy(vec3 mirror, Light l, vec3 from) {
    float c = bits(0x3a83126fu) + sat(against(mirror, l.axis));
    vec3 t = fma(vec3(-c), l.axis, mirror);
    return fma(t, vec3(against(from, l.axis) * (1.0 / against(t, l.axis))), -from);
}

#ifdef GLINTS
float four(float v) {
    v += subgroupQuadSwapHorizontal(v);
    return v + subgroupQuadSwapVertical(v);
}
#define LIT(v) (0.0 < four(v))
#else
#define LIT(v) (0.0 < (v))
#endif

void cone(Light l, Surface s, vec3 toLight, float dimmed, float edge, float levels, float lod, inout Sample r) {
    float offset = byte(l.row4.x, 24) * bits(0x3b808081u);
    vec3 from = fma(vec3(offset), l.axis, toLight);
    float distance2 = against(from, from);
    float inverse = inversesqrt(distance2);
    vec3 beside = fma(vec3(l.along), l.axis, -toLight);
    float blocked = sat(max(0.0, -high(l.row5.w) - l.along) * low(l.row5.w));
    blocked = sat(fma(square(blocked) * (low(l.row4.y) - high(l.row4.y)), ease(blocked), high(l.row4.y)) * sqrt(against(beside, beside)));
    blocked = fma(-square(blocked), ease(blocked), 1.0);
    float cosine = sat(fma(sat(-against(l.way, l.axis)), low(l.row1.w), high(l.row1.w)));
    float inner = square(cosine);
    inner = fma(square(inner), ease(inner), cosine - inner);
    float shape = ending(l, l.distance2) * (edge >= -l.along ? dimmed : 0.0) * starting(l, l.distance2) * cosine * inner * blocked;
    if (!LIT(shape)) return;
    r.diffuseWay = from * inverse;
    float fade = l.radius * (1.0 / (distance2 + l.radius));
    vec2 spread = wrapped(against(s.normal, l.way), fade);
    r.gate = (bits(l.row5.z) * fade) * shape;
    r.diffuseFade = r.gate * spread.x;
    r.throughFade = r.gate * spread.y;
    float gap = -l.along - offset;
    if (PASSES(s)) {
        vec3 p = meetPlane(s.view, l, gap, -from, bits(0x3f8ccccdu), bits(0x3e4ccccdu));
        vec3 q = fma(p, vec3(sat(l.size * inverseLength(p))), from);
        float size = against(q, q);
        r.throughWay = bits(0x38d1b717u) < size ? q * inversesqrt(size) : l.way;
    }
    vec3 hit = metBy(s.mirror, l, from);
    vec3 q = fma(vec3(sat(l.size * inverseLength(hit))), hit, from);
    r.specularInverse = inversesqrt(against(q, q) + bits(0x358637bdu));
    r.specularWay = q * r.specularInverse;
    r.specularFade = square(r.specularInverse) * shape;
#ifdef COAT
    vec3 other = metBy(s.coatMirror, l, from);
    q = fma(vec3(sat(l.size * inverseLength(other))), other, from);
    r.coatWay = q * inversesqrt(against(q, q) + bits(0x358637bdu));
    if (s.fromCoat) hit = other;
#endif
    if (l.masks) {
        float scale = 1.0 / (high(l.row2.z) * against(l.way, l.axis));
        vec2 uv = vec2(low(l.row2.z) * against(l.way, l.side), low(l.row2.z) * against(l.way, l.up)) * scale;
        r.mask = maskAt(l.mask, smoothBorder, fma(vec2(0.5 * low(l.row7.x), -0.5 * high(l.row7.x)), uv, vec2(0.5)));
    }
    if (l.tints) {
        vec2 scale = vec2(low(l.row7.y), high(l.row7.y));
        vec2 center = vec2(low(l.row7.z), high(l.row7.z));
        float near = 1.0 / (1.0 + gap);
        vec2 a = vec2(-against(from, l.side), against(from, l.up)) * scale;
        vec2 b = vec2(against(hit, l.side), -against(hit, l.up));
        r.diffuseTint = maskLevel(l.tint, smoothClamp, fma(a, vec2(near), center), sat(gap * low(l.row5.x)) * levels);
        r.specularTint = maskLevel(l.tint, smoothClamp, fma(b, scale, center), lod);
    }
}

vec3 leaves(vec3 way, vec3 toLight, float radius, vec3 from) {
    float along = against(way, toLight);
    float inside = along - sqrt(fma(along, along, radius - against(toLight, toLight)));
    return fma(vec3(inside), way, from);
}

vec3 localWay(Light l, vec3 p) { return vec3(against(p, l.side), against(p, l.up), against(p, l.axis)); }

vec3 nearestOf(vec3 toLight, vec3 mirror, Light l) {
    vec3 p = fma(vec3(against(toLight, mirror)), mirror, -toLight);
    return fma(vec3(sat(inverseLength(p) * l.size)), p, toLight);
}

void ball(Light l, Surface s, vec3 toLight, float dimmed, float lod, inout Sample r) {
    float shape = ending(l, l.distance2) * dimmed * starting(l, l.distance2);
    if (!LIT(shape)) return;
    float fade = (1.0 / l.distance2) * l.radius;
    vec2 spread = wrapped(against(s.normal, l.way), fade);
    r.gate = (bits(l.row5.z) * fade) * shape;
    r.diffuseFade = r.gate * spread.x;
    r.throughFade = r.gate * spread.y;
    if (PASSES(s)) {
        vec3 p = fma(s.view, vec3(against(s.view, toLight)), -toLight);
        r.throughWay = toward(toLight, sat(inverseLength(p) * l.size), p, 0.0);
    }
    vec3 q = nearestOf(toLight, s.mirror, l);
    r.specularInverse = inverseLength(q);
    r.specularWay = q * r.specularInverse;
    r.specularFade = square(r.specularInverse) * shape;
    vec3 seen = r.specularWay;
    float rough = s.rough;
#ifdef COAT
    r.coatWay = pointing(nearestOf(toLight, s.coatMirror, l));
    if (s.fromCoat) {
        seen = r.coatWay;
        rough = s.coatRough;
    }
#endif
    vec3 way = localWay(l, l.way);
    if (l.masks) r.mask = cubeAt(l.mask, linearClamp, vec3(way.x, -way.y, way.z));
    if (l.tints) {
        r.diffuseTint = cubeLevel(l.tint, smoothWrap, vec3(way.x, -way.y, way.z), 40.0 * l.size);
        vec3 leaving = localWay(l, leaves(fma(l.way - seen, vec3(rough), seen), toLight, l.radius, -toLight));
        r.specularTint = cubeLevel(l.tint, smoothWrap, vec3(-leaving.x, leaving.y, -leaving.z), lod);
    }
}

float closest(vec3 way, vec3 start, vec3 span, float startSpan, float length2) {
    float a = against(way, span);
    return sat(fma(a, against(way, start), -startSpan) * (1.0 / fma(-a, a, length2)));
}

void nearTube(Light l, vec3 mirror, float alpha, vec3 way, vec3 start, vec3 span, float startSpan, float length2, out vec3 p, out vec3 sum) {
    vec3 bent = fma(way - mirror, vec3(square(alpha)), mirror);
    p = fma(vec3(closest(bent, start, span, startSpan, length2)), span, start);
    vec3 q = fma(vec3(against(p, bent)), bent, -p);
    sum = fma(vec3(sat(inversesqrt(against(q, q) + bits(0x38d1b717u)) * low(l.row2.w))), q, p);
}

void tube(Light l, Surface s, vec3 position, float dimmed, float lod, inout Sample r) {
    float size = high(l.row2.w);
    vec3 span = size * l.axis;
    vec3 begin = fma(vec3(-0.5 * size), l.axis, l.at);
    vec3 middle = fma(vec3(sat(against(position - begin, span) * (1.0 / against(span, span)))), span, begin);
    vec3 toMiddle = middle - position;
    r.distance2 = against(toMiddle, toMiddle);
    float shape = ending(l, r.distance2) * dimmed * starting(l, r.distance2);
    if (!LIT(shape)) return;
    float fade = l.radius * (1.0 / r.distance2);
    r.diffuseWay = toMiddle * inversesqrt(r.distance2);
    vec2 spread = wrapped(against(s.normal, r.diffuseWay), fade);
    r.gate = (bits(l.row5.z) * fade) * shape;
    r.diffuseFade = r.gate * spread.x;
    r.throughFade = r.gate * spread.y;
    vec3 start = begin - position;
    float startSpan = against(start, span);
    float length2 = size * size;
    if (PASSES(s)) {
        vec3 p = fma(vec3(closest(-s.view, start, span, startSpan, length2)), span, start);
        vec3 q = fma(-s.view, vec3(-against(s.view, p)), -p);
        r.throughWay = toward(p, sat(inverseLength(q) * l.size), q, 0.0);
    }
    vec3 p, sum;
    nearTube(l, s.mirror, s.alpha, r.diffuseWay, start, span, startSpan, length2, p, sum);
    r.specularInverse = inversesqrt(against(sum, sum) + bits(0x38d1b717u));
    r.specularWay = sum * r.specularInverse;
    r.specularFade = square(r.specularInverse) * shape;
    float inverse = r.specularInverse;
    float rough = s.rough;
#ifdef COAT
    vec3 p2, sum2;
    nearTube(l, s.coatMirror, s.coatAlpha, r.diffuseWay, start, span, startSpan, length2, p2, sum2);
    float inverse2 = inversesqrt(against(sum2, sum2) + bits(0x38d1b717u));
    r.coatWay = sum2 * inverse2;
    if (s.fromCoat) {
        p = p2;
        sum = sum2;
        inverse = inverse2;
        rough = s.coatRough;
    }
#endif
    vec3 way = localWay(l, fma(vec3(byte(l.row3.x, 24) * bits(0x3b808081u)), l.at - middle, toMiddle));
    if (l.masks) r.mask = cubeAt(l.mask, linearClamp, vec3(way.x, -way.y, way.z));
    if (l.tints) {
        r.diffuseTint = cubeLevel(l.tint, smoothWrap, vec3(way.x, -way.y, way.z), 40.0 * l.size);
        vec3 leaving = localWay(l, leaves(fma(p - sum, vec3(rough), sum) * inverse, p, l.radius, position - l.at));
        r.specularTint = cubeLevel(l.tint, smoothWrap, vec3(-leaving.x, leaving.y, -leaving.z), lod);
    }
}

float angleOf(float cosine) {
    float x = abs(cosine);
    float a = fma(-bits(0x3b8edf71u), x, bits(0x3c9f7a3du));
    a = fma(a, x, bits(0xbd38da84u));
    a = fma(a, x, bits(0x3db42b3cu));
    a = fma(a, x, bits(0xbe5bae85u));
    a = fma(a, x, bits(0x3fc90fdbu)) * sqrt(1.0 - x);
    return 0.0 > cosine ? a : bits(0x40490fdbu) - a;
}

float panelEdge(vec3 toLight, float along, vec3 across, float offAcross, vec3 wide, float width, float offWide, float scale, float bias) {
    bool past = 0.0 <= offWide;
    vec3 p = fma(vec3(-offAcross), across, -toLight);
    p = fma(vec3(past ? -width : width), wide, p);
    float c = against(p * inverseLength(p), wide);
    return sat(fma(past ? -c : c, scale, bias));
}

void panel(Light l, Surface s, vec3 toLight, float dimmed, float levels, float lod, inout Sample r) {
#ifdef GLINTS
    Sample unseen = r;
#else
    if (!(0.0 > l.along)) return;
#endif
    vec2 extent = vec2(l.size, high(l.row2.w));
    vec2 off = vec2(-against(toLight, l.up), -against(toLight, l.side));
    float a = panelEdge(toLight, l.along, l.side, off.y, l.up, extent.x, off.x, low(l.row1.w), high(l.row1.w));
    float b = panelEdge(toLight, l.along, l.up, off.x, l.side, extent.y, off.y, low(l.row2.z), high(l.row2.z));
    float reach = low(l.row0.w) * l.distance2;
    float shape = ((starting(l, l.distance2) * dimmed) * ease(a) * ease(b)) * square((sat(fma(-reach, reach, 1.0)) * a) * b);
#ifdef GLINTS
    if (!(0.0 > l.along)) shape = 0.0;
#endif
    if (!LIT(shape)) return;
    vec3 wide = l.up * extent.x;
    vec3 tall = l.side * extent.y;
    vec3 start = pointing(toLight - wide - tall);
    vec3 corner = pointing((wide - tall) + toLight);
    vec3 firstEdge = pointing(cross(start, corner));
    vec3 edge = firstEdge;
    float solid = bits(0xc0c90fdbu);
    float cosine = against(s.normal, start);
    float front = sat(cosine) + sat(against(s.normal, corner));
    float back = sat(-cosine) + sat(-against(s.normal, corner));
    vec3 next = pointing(tall + (wide + toLight));
    vec3 turn = pointing(cross(corner, next));
    solid += angleOf(dot(edge, turn));
    cosine = against(s.normal, next);
    front += sat(cosine);
    back += sat(-cosine);
    corner = next;
    edge = turn;
    next = pointing(toLight - (wide - tall));
    turn = pointing(cross(corner, next));
    solid += angleOf(dot(edge, turn));
    cosine = against(s.normal, next);
    front += sat(cosine);
    back += sat(-cosine);
    edge = pointing(cross(next, start));
    solid = max(0.0, solid + angleOf(dot(turn, edge)) + angleOf(dot(edge, firstEdge)));
    r.gate = (bits(l.row5.z) * shape) * solid;
    r.diffuseFade = (bits(0x3d22f983u) * r.gate) * (front + 4.0 * sat(against(s.normal, l.way)));
    r.throughFade = (bits(0x3da2f983u) * r.gate) * back;
    if (PASSES(s)) {
        vec3 p = meetPlane(s.view, l, l.along, -toLight, bits(0x3f8ccccdu), bits(0x3e4ccccdu));
        vec2 at = clamp(vec2(against(p, l.up), against(p, l.side)), -extent, extent);
        vec3 q = fma(vec3(at.y), l.side, fma(vec3(at.x), l.up, toLight));
        r.throughWay = q * inverseLength(q);
    }
    vec3 hit = meetPlane(s.mirror, l, l.along, -toLight, 1.0, 0.0);
    vec2 on = vec2(against(hit, l.up), against(hit, l.side));
    vec2 at = clamp(on, -extent, extent);
    vec3 q = fma(vec3(at.y), l.side, fma(vec3(at.x), l.up, toLight));
    r.specularInverse = inversesqrt(against(q, q) + bits(0x358637bdu));
    r.specularWay = q * r.specularInverse;
    r.specularFade = (square(r.specularInverse) * shape) * sat(-against(l.axis, r.specularWay));
#ifdef COAT
    hit = meetPlane(s.coatMirror, l, l.along, -toLight, 1.0, 0.0);
    vec2 other = vec2(against(hit, l.up), against(hit, l.side));
    at = clamp(other, -extent, extent);
    q = fma(vec3(at.y), l.side, fma(vec3(at.x), l.up, toLight));
    r.coatWay = q * inversesqrt(against(q, q) + bits(0x358637bdu));
    if (s.fromCoat) on = other;
#endif
    if (l.masks) {
        vec2 uv = vec2((off.y * high(l.row5.x)) * low(l.row7.x), -((off.x * low(l.row5.x)) * high(l.row7.x)));
        r.mask = maskAt(l.mask, linearClamp, fma(uv, vec2(0.5 / (1.0 - l.along)), vec2(0.5)));
    }
    if (l.tints) {
        vec2 scale = vec2(low(l.row7.y), high(l.row7.y));
        vec2 center = vec2(low(l.row7.z), high(l.row7.z));
        vec2 uv = vec2(off.y, -off.x) * scale;
        float level = sat(0.5 * (-l.along * (high(l.row5.x) + low(l.row5.x)))) * levels;
        r.diffuseTint = maskLevel(l.tint, smoothClamp, fma(uv, vec2(1.0 / (1.0 - l.along)), center), level);
        r.specularTint = maskLevel(l.tint, smoothClamp, fma(vec2(on.y, -on.x), scale, center), lod);
    }
#ifdef GLINTS
    if (!(0.0 > l.along)) r = unseen;
#endif
}

Surface widened(Surface s, float by) {
    if (!(0.0 < by)) return s;
    Surface m = s;
    m.rough = fma(by, 1.0 - s.rough, s.rough);
    m.alpha = max(bits(0x3a83126fu), square(m.rough));
#ifndef HAIR
    m.masking = sqrt(fma(s.facing2, 1.0 - square(m.alpha), square(m.alpha)));
    m.blur = sat(bits(0x3f8b2164u) * (m.rough + bits(0xbda3d70au)));
#endif
#ifdef COAT
    m.coatRough = fma(by, 1.0 - s.coatRough, s.coatRough);
    m.coatAlpha = max(bits(0x3a83126fu), square(m.coatRough));
    m.coatMasking = sqrt(fma(square(s.coatFacing), 1.0 - square(m.coatAlpha), square(m.coatAlpha)));
    if (s.fromCoat) m.blur = sat(bits(0x3f8b2164u) * (m.coatRough + bits(0xbda3d70au)));
#endif
#ifdef SHEEN
    float sheen = fma(by, s.gloss, s.baseRough);
    m.sheenAlpha = max(bits(0x3a83126fu), square(sheen));
    m.sheenMasking = exp2(bits(0x3fb8aa3bu) * sheenCurve(m.sheenAlpha, s.facing));
    m.sheenEnergy = sampleBase2(keptSplits, smoothClamp, vec2(s.facing, sheen)).w;
#endif
    return m;
}

#ifdef HAIR
float mended(float from, float to, float by) { return fma(to - from, by, from); }

float turned(float rough) {
    float other = 1.0 - rough;
    return fma(rough - other, 0.75, other);
}

void scatter(Strand h, float rough, vec3 way, out float shine, out vec3 body, out float around) {
    vec3 at = vec3(against(h.tangent, way), against(h.normal, way), against(h.beside, way));
    vec2 slope = clamp(fma(vec2(0.5), vec2(at.x, h.seen.x), vec2(0.5)), 0.0, 1.0);
    float again = turned(rough);
    vec4 first = sampleBase3(keptLobes, linearClamp, vec3(slope, rough));
    vec4 second = sampleBase3(keptLobes, linearClamp, vec3(slope, again));
    vec4 third = sampleBase3(keptLobes, linearClamp, vec3(slope, turned(again)));
    float size = fma(h.seen.z, h.seen.z, h.seen.y * h.seen.y) * fma(at.y, at.y, at.z * at.z);
    around = clamp(fma(at.y, h.seen.y, at.z * h.seen.z) * inversesqrt(max(bits(0x34000000u), size)), -1.0, 1.0);
    float turn = bits(0x3ef7df7eu) * sat(fma(0.5, around, 0.5));
    float cube = sat((h.seen.x * h.seen.x) * abs(h.seen.x));
    float slant = clamp(h.seen.z * inversesqrt(max(bits(0x34000000u), 1.0 - h.seen.x * h.seen.x)), -1.0, 1.0);
    slant = sat(fma(0.5, slant, 0.5));
    vec3 near = sampleBase3(keptGlows, linearClamp, vec3(cube, turn, slant)).xyz;
    vec3 far = sampleBase3(keptGlows, linearClamp, vec3(cube, bits(0x3f041041u) + turn, slant)).xyz;
    float even = sqrt(sat(fma(-at.x, at.x, 1.0)));
    const float third_ = bits(0x3eaa7efau);
    const float circle = bits(0x3e22f983u);
    vec3 lobe = vec3(mended(far.x, bits(0x3ea2f983u) * even, third_), mended(near.y, far.y, third_), mended(far.z, even, 0.25));
    even *= circle;
    shine = (first.x * h.reflected) * mended(near.x, lobe.x, third_);
    vec3 one = fma(vec3(first.w * circle), h.trapped, (lobe.y * first.y) * h.passing);
    one = fma(vec3(mended(near.z, lobe.z, 0.25) * first.z), h.returning, one);
    vec3 twice = fma(vec3(second.z * lobe.z), h.returning, vec3((lobe.x * h.reflected) * second.x));
    twice = fma(vec3(second.w * circle), h.trapped, twice);
    twice = fma(vec3(second.y * far.y), h.passing, twice);
    vec3 forward = h.passing * h.spread;
    vec3 squared = forward * forward;
    vec3 thrice = fma(squared, vec3(even), vec3((circle * h.reflected) * third.x));
    thrice = fma(vec3(third.z * circle), h.returning, thrice);
    thrice = fma(vec3(third.w * circle), h.trapped, thrice);
    thrice = fma(vec3(third.y * circle), h.passing, thrice);
    body = fma(twice, forward, fma(squared, thrice, one)) * h.strength;
}

float shadedBy(Strand h, vec3 way, float around, float leak) {
    float lit = fma((1.0 - leak) * sat(against(h.soft, way)), sat(1.0 + around), leak);
    return lit * fma(-0.5, leak, 1.5);
}

float narrowed(float alpha, float inverse) {
    float a = alpha + bits(0x3dcccccdu);
    float top = (bits(0x3f8020c5u) * a) * a;
    return top * (1.0 / fma(0.25 * inverse, fma(a, 3.0, inverse), top));
}

float loosened(ivec2 pixel, float raw, vec2 size) {
    const float weights[4] = float[4](bits(0x3f2d37e1u), bits(0x3ec0d22cu), bits(0x3ec0d22cu), bits(0x3e56a461u));
    const int steps[4] = int[4](-2, -1, 1, 2);
    uint depths = sceneImage(0xdc0u);
    ivec2 last = ivec2(size) - 1;
    float sum = 0.0;
    for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) {
        ivec2 at = clamp(pixel + ivec2(steps[x], steps[y]), ivec2(0), last);
        int far = (x == 0 || x == 3 ? 1 : 0) + (y == 0 || y == 3 ? 2 : 0);
        if (abs(raw) >= fetch2F(depths, at).x) sum += weights[far];
    }
    return sat(bits(0x3e1c2652u) * sum);
}
#endif

#ifndef HAIR
struct Answer {
    vec3 kept;
    vec3 shine;
    float soft;
    float through;
    float under;
#ifdef COAT
    float coat;
#endif
#ifdef GLINTS
    float peak;
    vec2 slope;
#ifdef COAT
    float coatPeak;
    vec2 coatSlope;
#endif
#endif
};

Answer answer(Surface m, vec3 specularWay, float inverse, vec3 diffuseWay, vec3 throughWay
#ifdef COAT
    , vec3 coatWay
#endif
) {
    Answer r;
    vec3 h = specularWay - m.view;
    h *= inverseLength(h);
    vec3 h2 = diffuseWay - m.view;
    h2 *= inverseLength(h2);
    float normalLight = sat(against(m.normal, specularWay));
    float normalDiffuse = sat(against(m.normal, diffuseWay));
    float normalHalf = sat(against(m.normal, h));
    float lightHalf = sat(against(specularWay, h));
    float diffuseHalf = sat(against(diffuseWay, h2));

    float a = m.alpha;
    float sideways = fma(0.5, a, -1.0);
#ifdef THIN
    if (m.thin != 0.0) sideways = -0.5;
#endif
    float l5 = 1.0 - normalDiffuse;
    l5 = square(square(l5)) * l5;
    float v5 = 1.0 - m.facing;
    v5 = square(square(v5)) * v5;
    float retro = (diffuseHalf * diffuseHalf) * (2.0 * a);
    float even = fma(l5, sideways, 1.0) * fma(sideways, v5, 1.0);
    r.soft = fma(bits(0xbddc2d7du), a, bits(0x3ea2f983u)) * fma(fma((retro - 1.0) * v5, l5, l5 + v5), retro, even);
    r.through = 0.0;
#ifdef THIN
    if (m.passes && 0.0 < m.thin) {
        float phase = fma(m.forward, m.forward, 1.0) + 2.0 * (m.forward * -against(m.view, throughWay));
        phase = fma(fma(-m.forward, m.forward, 1.0), exp2(-(1.5 * log2(phase))), 2.0);
        r.through = (((bits(0x3ea2f983u) * m.thin) * fma(bits(0xbf6ba0d0u), m.forward, 1.0)) * even) * phase;
        r.soft *= m.tint;
    }
#endif

    float away = 1.0 - lightHalf;
    vec3 fresnel = fma(vec3(square(square(away)) * away), m.grazing - m.specular, m.specular);
    float spreading = 1.0 - square(normalHalf);
    float peak = a * (1.0 / fma(normalHalf * a, normalHalf * a, spreading));
    float a2 = square(a);
    float visible = 1.0 / fma(sqrt(fma(square(normalLight), 1.0 - a2, a2)), m.facing, normalLight * m.masking);
    float narrow = (lightHalf + bits(0x3a83126fu)) * a2;
    narrow *= 1.0 / fma(0.25 * inverse, fma(a, 3.0, inverse), narrow);
    float energy = (bits(0x3fbacd9fu) * a) * fma(fma(fma(bits(0x3f3bc212u), a, bits(0xc02784cbu)), a, bits(0x403168f1u)), a, bits(0xbe4fa051u)) * normalLight;
    energy = 1.0 / fma(-energy, fma(fma(fma(fma(bits(0x4090924fu), normalLight, bits(0xc15b4140u)), normalLight, bits(0x417e370du)), normalLight, bits(0xc111d1a2u)), normalLight, bits(0x404615a0u)), 1.0);
#ifdef GLINTS
    r.peak = bits(0x3ea2f983u) * square(peak);
    r.slope = h.xy;
    float shine = ((0.5 * visible) * normalLight) * narrow;
#else
    float shine = (((0.5 * visible) * normalLight) * (bits(0x3ea2f983u) * square(peak))) * narrow;
#endif
    r.shine = (shine * fresnel) * fma(vec3(energy), m.specular, 1.0 - m.specular);
    r.kept = 1.0 - fresnel;
    r.under = 1.0;
#ifdef SHEEN
    float sa = m.sheenAlpha;
    float inverseAlpha = 1.0 / sa;
    float cloth = ((bits(0x3e22f983u) * normalLight) * (2.0 + inverseAlpha)) * exp2(0.5 * (inverseAlpha * log2(spreading)));
    cloth *= 1.0 / max(bits(0x38d1b717u), (4.0 * (m.facing * normalLight)) * ((1.0 + m.sheenMasking) + exp2(bits(0x3fb8aa3bu) * sheenCurve(sa, normalLight))));
    float clothNarrow = (bits(0x3f8020c5u) * sa) * sa;
    cloth *= clothNarrow * (1.0 / fma(0.25 * inverse, fma(sa, 3.0, inverse), clothNarrow));
    r.under = max(0.0, fma(-most(m.sheen), m.sheenEnergy, 1.0));
    r.shine = fma(r.shine, vec3(r.under), cloth * m.sheen);
#endif
#ifdef COAT
    vec3 h3 = coatWay - m.view;
    h3 *= inverseLength(h3);
    float coatLight = sat(against(m.coatNormal, coatWay));
    float coatHalf = sat(against(m.coatNormal, h3));
    float coatHit = sat(against(coatWay, h3));
    float ca = m.coatAlpha;
    float ca2 = square(ca);
    float miss = 1.0 - coatHit;
    float catches = fma(square(square(miss)), miss * (1.0 - m.coatBase), m.coatBase) * m.coat;
    float coatPeak = ca * (1.0 / fma(coatHalf * ca, coatHalf * ca, fma(-coatHalf, coatHalf, 1.0)));
    float coatSeen = 0.5 * (1.0 / fma(sqrt(fma(square(coatLight), 1.0 - ca2, ca2)), m.coatFacing, coatLight * m.coatMasking));
    float coatNarrow = (coatHit + bits(0x3a83126fu)) * ca2;
    coatNarrow *= 1.0 / fma(0.25 * inverse, fma(ca, 3.0, inverse), coatNarrow);
    r.under *= 1.0 - catches;
#ifdef GLINTS
    r.coatPeak = bits(0x3ea2f983u) * square(coatPeak);
    r.coatSlope = h3.xy;
    r.coat = ((coatLight * catches) * coatSeen) * coatNarrow;
#else
    r.coat = ((square(coatPeak) * ((bits(0x3ea2f983u) * coatLight) * catches)) * coatSeen) * coatNarrow;
#endif
#ifdef LACQUER
    r.coat *= fma(energy, m.coatBase, 1.0 - m.coatBase);
#endif
    r.shine *= 1.0 - catches;
#endif
    return r;
}
#endif

#ifdef GLINTS
vec3 glintsCounts;
vec3 glintsShares;
vec2 glintsFirst;
vec2 glintsSecond;
vec2 glintsThird;
float glintsPeak;
float glintsOwn;
float glintsOwners;
float glintsFade;
bool glintsShown;
#ifdef COAT
bool glintsCoated;
#define GLINTS_SHOWN (glintsShown || glintsCoated)
#else
#define GLINTS_SHOWN glintsShown
#endif

uint low24(uint v) { return v & 0xffffffu; }
uint times(uint a, uint b) { return low24(a) * low24(b); }
uint stirred(uint v) { return times(v, 0xc083c5u) + 0x3c6ef35fu; }

uvec3 scattered(uint x, uint y, uint z) {
    x += times(y, z);
    y += times(x, z);
    z += times(x, y);
    x ^= x >> 12;
    y ^= y >> 12;
    z ^= z >> 12;
    x = low24(x + times(y, z));
    y = low24(y + times(x, z));
    return uvec3(x, y, low24(z + times(x, y)));
}

uvec4 scattered(uint x, uint y, uint z, uint w) {
    y += times(x, z);
    z += times(x, y);
    w += times(y, z);
    x ^= x >> 12;
    y ^= y >> 12;
    z ^= z >> 12;
    w ^= w >> 12;
    x = low24(x + times(y, w));
    y = low24(y + times(x, z));
    z = low24(z + times(x, y));
    return uvec4(x, y, z, low24(w + times(y, z)));
}

float atan2Of(float y, float x) {
    float t = y / x;
    bool flat_ = 1.0 >= abs(t);
    float u = flat_ ? t : 1.0 / t;
    float u2 = u * u;
    float a = fma(bits(0xbc46c6a5u), u2, bits(0x3d5be101u));
    a = fma(a, u2, bits(0xbdf0555du));
    a = fma(a, u2, bits(0x3e468bc1u));
    a = fma(a, u2, bits(0xbeaa5476u));
    a = fma(a, u2, bits(0x3f7ffea5u));
    a = abs(fma(abs(u), a, flat_ ? 0.0 : bits(0xbfc90fdbu)));
    if (0.0 > t) a = -a;
    if (0.0 > x) return y >= 0.0 ? a + bits(0x40490fdbu) : a + bits(0xc0490fdbu);
    if (x == 0.0) return y >= 0.0 ? bits(0x3fc90fdbu) : bits(0xbfc90fdbu);
    return a;
}

vec3 corner(bool middle, float turn, float blend_, float level, uint which, out float share) {
    vec3 a, b, c, d;
    float rest = 1.0 - blend_;
    bool upper = rest < level;
    if (middle) {
        bool left = turn < sat((level - 1.0 + blend_) * (1.0 / blend_));
        turn *= blend_;
        if (!upper) {
            a = vec3(0.0); b = vec3(0.0, 1.0, 0.0); c = vec3(1.0, 1.0, 0.0); d = vec3(0.0, 0.0, 1.0);
        } else if (left) {
            a = vec3(0.0, 1.0, 0.0); b = vec3(0.0, 0.0, 1.0); c = vec3(0.0, 1.0, 1.0); d = vec3(1.0);
        } else {
            a = vec3(1.0); b = vec3(0.0, 0.0, 1.0); c = vec3(1.0, 1.0, 0.0); d = vec3(0.0, 1.0, 0.0);
        }
    } else if (0.5 > turn && 2.0 * turn < blend_) {
        c = vec3(0.5, 1.0, 0.0);
        d = vec3(0.0, 0.0, 1.0);
        if (!upper) {
            a = vec3(0.0); b = vec3(0.0, 1.0, 0.0);
        } else {
            float i = 1.0 / blend_;
            c.z = 1.0;
            if (sat((2.0 * turn) * i) < sat(i * (level - 1.0 + blend_))) {
                a = vec3(0.0, 1.0, 0.0); b = vec3(0.0, 1.0, 1.0);
            } else {
                a = vec3(0.5, 1.0, 0.0); b = vec3(0.0, 1.0, 0.0);
            }
        }
    } else {
        float over = 2.0 * (turn - 0.5);
        if (blend_ < 1.0 - over) {
            if (level < rest) {
                float low_ = fma(-0.5, rest, 0.5);
                float along = sat(inverseOf(fma(0.5, rest, 0.5) - low_) * (turn - low_));
                if (along < sat((1.0 / rest) * level)) {
                    a = vec3(0.0); b = vec3(0.0, 0.0, 1.0); c = vec3(1.0, 0.0, 1.0); d = vec3(0.5, 1.0, 0.0);
                } else {
                    a = vec3(1.0, 0.0, 0.0); b = vec3(0.0); c = vec3(0.5, 1.0, 0.0); d = vec3(1.0, 0.0, 1.0);
                }
            } else {
                a = vec3(0.5, 1.0, 0.0); b = vec3(0.0, 0.0, 1.0); c = vec3(0.5, 1.0, 1.0); d = vec3(1.0, 0.0, 1.0);
            }
        } else if (upper) {
            float i = 1.0 / blend_;
            if (sat(i * (blend_ - 1.0 + over)) < sat(i * (level - 1.0 + blend_))) {
                a = vec3(0.5, 1.0, 0.0); b = vec3(1.0); c = vec3(0.5, 1.0, 1.0); d = vec3(1.0, 0.0, 1.0);
            } else {
                a = vec3(1.0, 1.0, 0.0); b = vec3(1.0, 0.0, 1.0); c = vec3(0.5, 1.0, 0.0); d = vec3(1.0);
            }
        } else {
            a = vec3(1.0, 0.0, 0.0); b = vec3(1.0, 1.0, 0.0); c = vec3(0.5, 1.0, 0.0); d = vec3(1.0, 0.0, 1.0);
        }
    }
    vec3 da = a - d, db = b - d, dc = c - d;
    float i = 1.0 / dc.x;
    float gone = d.x - turn;
    vec2 m = dc.yz * i;
    vec2 pa = fma(-m, vec2(da.x), da.yz);
    vec2 pb = fma(-m, vec2(db.x), db.yz);
    float px = fma(-m.x, gone, d.y - blend_);
    float pz = fma(m.y, gone, level - d.z);
    float ib = 1.0 / pb.x;
    float slant = pb.y * ib;
    float wa = fma(px, slant, pz) * (1.0 / fma(-pa.x, slant, pa.y));
    float wb = fma(wa, pa.x, px) * ib;
    float wc = fma(wa, da.x, fma(-wb, db.x, gone)) * i;
    share = which < 2u ? (which == 0u ? wa : -wb) : which == 2u ? -wc : ((1.0 - wa) + wb) + wc;
    return which < 2u ? (which == 0u ? a : b) : which == 2u ? c : d;
}

vec3 crowded(vec3 r, float spread, float dense, float area) {
    vec3 e = max(vec3(0.0), abs(r) + bits(0xbe7dc8b8u));
    vec3 g = fma(log2(fma(-(bits(0x3fe2209bu) * e), e, vec3(1.0))), vec3(bits(0xbe831e5cu)), bits(0x3fa06c99u) * abs(r));
    g = fma(g * spread, sign(r), vec3(32.0 * dense));
    return max(vec3(bits(0x38d1b717u)), exp2(bits(0x3fb8aa3bu) * clamp(g, 0.0, 50.0)) * area);
}

vec3 across(vec3 v) { return subgroupQuadBroadcast(v, 1u) - subgroupQuadBroadcast(v, 0u); }
vec3 down(vec3 v) { return subgroupQuadBroadcast(v, 2u) - subgroupQuadBroadcast(v, 0u); }

void sprinkle(bool own, uint id, float tint, float rough, float wet, float wetRough, float open, vec3 p, vec3 w, ivec2 pixel, Constants view, float scale) {
    uint mode = 1u;
    vec2 dense = vec2(1.0, 0.0);
    glintsPeak = bits(0x3ea2f983u);
    if (own && id != 0u && float(id) < 16.0) {
        Records grains = sceneRecords(0x16a0u);
        vec4 a = uintBitsToFloat(record4(grains, id * 48u, id < grains.count, 0u));
        vec4 b = uintBitsToFloat(record4(grains, id * 48u, id < grains.count, 16u));
        uint kind = record1(grains, id * 48u, id < grains.count, 36u);
        bool chosen = kind == 2u;
        bool left = scalarAt(view, 0x650u) < wet;
        bool above = scalarAt(view, 0x654u) < wet;
        if (chosen) mode = above ? 0u : left ? 2u : 1u;
        else if (bits(0x3e99999au) < wet && kind == 1u) mode = 0u;
        vec2 from = fma(vec2(a.y - a.x, b.y - b.x), vec2(tint), vec2(a.x, b.x));
        vec2 to = fma(vec2(a.w - a.z, b.w - b.z), vec2(tint), vec2(a.z, b.z));
        dense = fma(to - from, vec2(chosen && !above && left ? wetRough : rough), from);
        glintsPeak *= max(1.0, uintBitsToFloat(record1(grains, id * 48u, id < grains.count, 32u)));
    }
    mode = min(mode, subgroupQuadSwapHorizontal(mode));
    mode = min(mode, subgroupQuadSwapVertical(mode));
    dense = vec2(fma(0.25 * four(dense.x), open, 1.0 - open), (12.5 * open) * four(dense.y));

    vec3 px = across(p), py = down(p);
    vec3 n = cross(across(w), down(w));
    n = abs(n * inverseLength(n));
    float top = max(max(n.y, n.z), n.x);
    bool aside = top == n.x;
    bool upright = aside || top == n.y;
    vec2 uv = 0.25 * vec2(four(aside ? w.y : w.x), four(upright ? w.z : w.y));
    vec2 du = vec2(aside ? px.y : px.x, upright ? px.z : px.y);
    vec2 dv = vec2(aside ? py.y : py.x, upright ? py.z : py.y);

    glintsCounts = vec3(0.0);
    glintsShares = vec3(0.0);
    glintsFirst = vec2(0.0);
    glintsSecond = vec2(0.0);
    glintsThird = vec2(0.0);
    float turnover = fma(-dv.x, du.y, dv.y * du.x);
    glintsOwn = own && turnover != 0.0 ? 1.0 : 0.0;
    glintsOwners = four(glintsOwn);
    glintsShown = mode == 1u && glintsOwners != 0.0;
#ifdef COAT
    glintsCoated = mode == 2u && glintsOwners != 0.0;
#endif
    if (turnover != 0.0) {
        float i = 1.0 / turnover;
        du *= i;
        dv *= i;
        float a = fma(du.y, du.y, dv.y * dv.y);
        float b = fma(-du.y, du.x, -(dv.x * dv.y));
        float d = fma(dv.x, dv.x, du.x * du.x);
        float half_ = bits(0x3f00000au) * (d + a);
        float root = sqrt(fma(half_, half_, fma(-d, a, b * b)));
        float small = half_ - root;
        float large = half_ + root;
        float x = small - d;
        float length_ = inversesqrt(fma(x, x, b * b));
        float ratio = min(1024.0, inversesqrt(small) * sqrt(large));
        float size = log2(max(bits(0x38d1b717u), scale * (0.5 * inversesqrt(large))));
        float turn = atan2Of(-(x * length_), length_ * b);

        float step_ = max(1.0, uintBitsToFloat(floatBitsToUint(ratio) & 0x7f800000u));
        float blend_ = sat((1.0 / step_) * (ratio - step_));
        float wide = max(2.0, step_);
        float grid = bits(0x3fc90fdbu) * (1.0 / wide);
        float bin = trunc(turn * (1.0 / grid));
        if (!(turn < (0.5 + bin) * grid)) bin += 0.5;
        float start = grid * bin;
        bool middle = step_ == 1.0;
        float share;
        uint which = uint(pixel.x & 1) << 1 | uint(pixel.y & 1);
        vec3 at = corner(middle, sat((turn - start) * (bits(0x3fa2f983u) * wide)), blend_, fract(size), which, share);

        float angle = at.x == 0.0 ? (0.0 >= start ? bits(0x40490fdbu) + start : start) : grid * (bin + 0.5 * at.x);
        if (middle && at.y == 0.0) angle = 0.0;
        ratio = at.y == 0.0 ? step_ : 2.0 * step_;
        float level = trunc(size) + at.z;
        float unit_ = ldexp(1.0, int(level));
        float c = cosineOfTurns(turnsOf(angle));
        float s = sineOfTurns(turnsOf(angle));
        vec2 q = vec2(fma(s, uv.y, c * uv.x) * (1.0 / unit_), fma(-s, uv.x, c * uv.y) * (1.0 / (ratio * unit_)));
        q = vec2(fma(q.y, bits(0xbf13cd3au), q.x), bits(0x3f93cd3au) * q.y);

        vec3 h = fract(bits(0x3dd32618u) * vec3(level, fma(trunc(bits(0x3e22f983u) * angle), bits(0xc0c90fdbu), angle), ratio));
        float sum = fma(h.x, h.z + bits(0x420551ecu), fma(h.y, h.y + bits(0x420551ecu), h.z * (h.x + bits(0x420551ecu))));
        uint seed = stirred(uint(bits(0x4f800000u) * fract(fma(2.0, sum, h.y + h.x) * (sum + h.z))));

        vec2 f = fract(q);
        ivec2 cell = ivec2(floor(q));
        float rest = 1.0 - f.x - f.y;
        bool lower = 0.0 < rest;
        int near = lower ? 0 : 1;
        uint x0 = stirred(uint(cell.x + near));
        uint y0 = stirred(uint(cell.y + near));
        uint x1 = stirred(uint(cell.x + 1 - near));
        uint y1 = stirred(uint(cell.y + 1 - near));
        uvec3 one = scattered(x0, y0, seed);
        uvec3 two = scattered(x0, y1, seed);
        uvec3 three = scattered(x1, y0, seed);
        const float offset = bits(0x38000000u);
        glintsFirst = vec2(one.yz) * offset;
        glintsSecond = vec2(two.yz) * offset;
        glintsThird = vec2(three.yz) * offset;
        glintsCounts = crowded(fma(vec3(one.x, two.x, three.x), vec3(bits(0x34000000u)), vec3(-1.0)), dense.y, dense.x, square(unit_) * ratio);
        glintsShares = (lower ? vec3(rest, f.y, f.x) : vec3(-rest, 1.0 - f.y, 1.0 - f.x)) * (1.0 / glintsCounts);
        glintsCounts *= share;
    }
}

float landed(vec2 at, float mean, float spread, float hits, float width, float most_) {
    uvec2 cell = uvec2(at);
    uint x = times(cell.x, 0xc083c5u);
    uint y = stirred(cell.y);
    uint w = stirred(x + 0x61c88639u);
    x = times(y, w) + 0x3c6ef35fu + x;
    vec4 odds = vec4(scattered(x, y, 0x98ee4306u, w)) * bits(0x33800000u);
    vec4 counts = vec4(scattered(x, y, 0x9359aa47u, w));
    vec4 gates = bits(0x33d6bf95u) < width
        ? clamp((0.5 * (1.0 / -width)) * (odds - (width + hits)), 0.0, 1.0)
        : mix(vec4(0.0), vec4(1.0), lessThan(odds, vec4(hits)));
    counts = floor(fma(fma(counts, vec4(bits(0x34000000u)), vec4(-1.0)), vec4(spread), vec4(mean)));
    counts = (1.0 + min(max(counts, 0.0), most_)) * gates;
    vec2 f = fract(at);
    float a = fma(counts.z - counts.x, f.x, counts.x);
    return fma(fma(counts.w - counts.y, f.x, -a) + counts.y, f.y, a);
}

float glinted(bool shown, float alpha, float peak, vec2 slope, float fade) {
    if (!shown || four(fade < 1.0 ? 1.0 : 0.0) == 0.0) return peak;
    float each = 1.0 / glintsOwners;
    float top = four(glintsOwn * (square(alpha * (1.0 / square(alpha))) * glintsPeak)) * each;
    float wide = four(glintsOwn * min(alpha, bits(0x3f7ff972u))) * each;
    float odds = wide * ((four(glintsOwn * peak) * each) * (1.0 / top));
    float steep = 1.0 / wide;
    float miss = 1.0 - odds;
    vec3 none = exp2(log2(miss) * glintsCounts);
    vec3 mean = odds * (glintsCounts - 1.0);
    vec3 spread = sqrt(max(vec3(0.0), mean * miss));
    vec3 hits = 1.0 - none;
    vec3 width = (0.1 * sat(10.0 * hits)) * sat(10.0 * none);
    slope = abs(slope);
    float got = landed(fma(slope, vec2(steep), glintsFirst), mean.x, spread.x, hits.x, width.x, glintsCounts.x) * glintsShares.x;
    got = fma(landed(fma(slope, vec2(steep), glintsSecond), mean.y, spread.y, hits.y, width.y, glintsCounts.y), glintsShares.y, got);
    got = fma(landed(fma(slope, vec2(steep), glintsThird), mean.z, spread.z, hits.z, width.z, glintsCounts.z), glintsShares.z, got);
    float others = 1.0 - glintsOwn;
    got = fma(others, got, four(glintsOwn * got)) * (1.0 / (others + glintsOwners));
    float glint = ((4.0 * top) * steep) * got;
    return fma(peak - glint, fade, glint);
}

float glintsFar(float depth, Constants view, float height, float spanned) {
    float away = depth * (1.0 / (spanned * height));
    vec4 range = vec4(scalarAt(view, 0x668u), scalarAt(view, 0x66cu), scalarAt(view, 0x670u), scalarAt(view, 0x674u));
    if (away < range.y + range.x) return sat(inverseOf(-range.y) * (away - (range.y + range.x)));
    float from = range.z - range.w;
    return from < away ? sat(inverseOf(range.w) * (away - from)) : 0.0;
}

float glintsPast(Constants view, bool shaded, float reached) {
    float last = scalarAt(view, shaded ? 0x660u : 0x65cu);
    if (!(last < 1.0)) return 0.0;
    float from = sat(last - max(bits(0x38d1b717u), scalarAt(view, 0x664u)));
    return sat(inverseOf(last - from) * (reached - from));
}
#endif

vec3 coated(vec3 albedo, float from, float to) {
    vec3 root = sqrt(albedo);
    vec3 t = sat(fma(vec3(to), root, vec3(from)) / fma(vec3(from), root, vec3(to)));
    return t * t;
}

float ditherAt(vec2 at, uint frame) {
    vec2 p = fma(vec2(bits(0x40b2d2d8u)), vec2(float(frame)), at);
    return fract(bits(0x4253ee82u) * fract(fma(bits(0x3d897143u), p.x, bits(0x3bbf4590u) * p.y)));
}

#ifdef HAIR
struct Frame {
    float side;
    float first;
    float mixed;
    float second;
};

Frame frameOf(vec3 n) {
    float side = n.z >= 0.0 ? 1.0 : -1.0;
    float inverse = 1.0 / (side + n.z);
    return Frame(side, fma((side * n.x) * n.x, inverse, -1.0), (inverse * n.y) * n.x, fma(inverse * n.y, n.y, -side));
}
#endif

#ifdef LACQUER
vec2 split(float packed) {
    uint high = uint(fma(bits(0x3ffeffffu), packed, bits(0x3b808081u)));
    return vec2(sat(bits(0x40008102u) * fma(bits(0xbf008081u), float(high), packed)), float(high));
}
#endif

#ifdef SUN
float seenBySun(ivec2 pixel, float raw, float own) {
    uint masks = sceneImage(0xbe0u);
    uint depths = sceneImage(0xdc0u);
    vec2 wide = 1.0 / vec2(moduleSize(DIM_2D, masks, 0).xy);
    vec2 deep = 1.0 / vec2(moduleSize(DIM_2D, depths, 0).xy);
    vec2 at = vec2(pixel);
    float far = abs(raw);
    float slack = bits(0x3b343958u) * far;
    float sum = own * own;
    float count = 1.0;
    const vec2 corners[4] = vec2[4](vec2(-1.0, 0.0), vec2(1.0, -1.0), vec2(2.0, 1.0), vec2(0.0, 2.0));
    vec2 seen[4], depth[4];
    vec4 one = gather2(masks, nearestBorder, (at + corners[0]) * wide);
    vec4 two = gather2(masks, nearestBorder, (at + corners[1]) * wide);
    vec4 three = gather2(masks, nearestBorder, (at + corners[2]) * wide);
    vec4 four_ = gather2(masks, nearestBorder, (at + corners[3]) * wide);
    seen[0] = one.xz;
    seen[1] = two.yw;
    seen[2] = three.xz;
    seen[3] = four_.yw;
    one = gather2(depths, nearestBorder, (at + corners[0]) * deep);
    two = gather2(depths, nearestBorder, (at + corners[1]) * deep);
    three = gather2(depths, nearestBorder, (at + corners[2]) * deep);
    four_ = gather2(depths, nearestBorder, (at + corners[3]) * deep);
    depth[0] = one.xz;
    depth[1] = two.yw;
    depth[2] = three.xz;
    depth[3] = four_.yw;
    vec4 farther = vec4(
        fetch2F(masks, pixel + ivec2(-4, 0)).x, fetch2F(masks, pixel + ivec2(4, 0)).x,
        fetch2F(masks, pixel + ivec2(0, -4)).x, fetch2F(masks, pixel + ivec2(0, 4)).x);
    vec4 beyond = vec4(
        fetch2F(depths, pixel + ivec2(-4, 0)).x, fetch2F(depths, pixel + ivec2(4, 0)).x,
        fetch2F(depths, pixel + ivec2(0, -4)).x, fetch2F(depths, pixel + ivec2(0, 4)).x);
    for (int i = 0; i < 4; ++i) {
        vec2 near = mix(vec2(0.0), vec2(1.0), lessThan(abs(depth[i] - far), vec2(slack)));
        sum = fma(seen[i].x * near.x, seen[i].x, fma(seen[i].y * near.y, seen[i].y, sum));
        count += near.x + near.y;
    }
    vec4 near = mix(vec4(0.0), vec4(1.0), lessThan(abs(beyond - far), vec4(slack)));
    sum += dot(farther * farther, near);
    count += near.x + near.y + near.z + near.w;
    return sum * (1.0 / count);
}

vec3 placedIn(Constants clouds, vec3 position) {
    vec4 x = rowAt(clouds, 0x210u);
    vec4 y = rowAt(clouds, 0x220u);
    vec4 z = rowAt(clouds, 0x230u);
    return vec3(
        fma(x.z, position.z, fma(x.y, position.y, fma(x.x, position.x, x.w))),
        fma(y.z, position.z, fma(y.y, position.y, fma(y.x, position.x, y.w))),
        fma(z.z, position.z, fma(z.y, position.y, fma(z.x, position.x, z.w))));
}

float throughClouds(vec3 at, vec3 shade, vec2 range) {
    vec2 edge = abs(fma(vec2(2.0), at.xy, vec2(-1.0)));
    float outer = max(edge.x, edge.y);
    bool over = 1.0 < outer;
    float fade = over ? 1.0 : sat(10.0 * (outer + bits(0xbf666666u)));
    if (over) shade = vec3(0.0);
    float thick = min(shade.z, max(0.0, fma(shade.y, at.z, -shade.x)));
    float left = sat(range.y + exp2(bits(0xbfb8aa3bu) * thick));
    return fma(range.x - left, fade, left);
}

vec3 skyToward(vec3 d, vec2 at) {
    vec4 l[7];
    uint image = sceneImage(0x900u);
    for (int i = 0; i < 7; ++i) l[i] = sampleArrayBase(image, linearClamp, vec3(at, float(i)));
    vec3 one = bits(0x3f82fc67u) * d;
    vec3 two = bits(0x3f5bab79u) * d;
    vec3 sum = fma(l[0].xyz, vec3(bits(0x3f62dfcfu)), one.z * l[2].xyz);
    sum = fma(vec3(one.y), l[1].xyz, sum);
    sum = fma(vec3(one.x), vec3(l[0].w, l[1].w, l[2].w), sum);
    sum = fma(vec3(d.z * two.y), l[4].xyz, sum);
    sum = fma(vec3(d.z * two.x), l[3].xyz, sum);
    sum = fma(vec3(d.x * two.y), l[5].xyz, sum);
    sum = fma(vec3(fma(d.z, bits(0x3f3e3d6fu) * d.z, bits(0xbe7da73eu))), l[6].xyz, sum);
    return fma(vec3(bits(0x3edbab79u) * fma(d.x, d.x, -(d.y * d.y))), vec3(l[3].w, l[4].w, l[5].w), sum);
}

vec3 facingDisc(vec3 mirror, vec3 way, vec2 disc) {
    float inside = sat(-against(way, mirror));
    if (!(disc.y > inside)) return mirror;
    vec3 beside = fma(way, vec3(inside), mirror);
    return pointing(fma(beside * disc.x, vec3(inverseLength(beside)), -way));
}
#endif

float clippedBy(Constants entry, uint planesWord, vec3 toLight, bool inverted) {
    float kept = 1.0;
    uint count = planesWord >> 24;
    for (uint i = 0u; i < count; ++i) {
        vec4 p = bits(constantRowAt(entry, 32u * i, 0xa0u));
        kept *= square(sat(fma(-p.x, toLight.x, fma(-p.y, toLight.y, fma(-p.z, toLight.z, p.w)))));
    }
    return inverted ? 1.0 - kept : kept;
}

vec3 murkAt(Constants scene, vec2 world) {
    vec4 water = rowAt(scene, 0x730u);
    vec3 murk = rowAt(scene, 0x740u).xyz;
    vec3 bright = water.xyz;
    uint flags = floatBitsToUint(water.w);
    if (bit(flags, 3u)) {
        Constants maps = blockAt(SCENE, 0x1680u);
        vec4 wide = rowAt(maps, 0u);
        vec4 tight = rowAt(maps, 16u);
        vec2 a = vec2((world.x - tight.x) * (1.0 / tight.z), fma(-(world.y - tight.y), 1.0 / tight.w, 1.0));
        vec2 b = vec2((world.x - wide.x) * (1.0 / wide.z), fma(-(world.y - wide.y), 1.0 / wide.w, 1.0));
        vec2 middle = tight.zw * 0.5;
        vec2 edge = abs(world.xy - middle - tight.xy) * (1.0 / middle);
        float t = sat(bits(0x40a00001u) * (sat(max(edge.x, edge.y)) + bits(0xbf4ccccdu)));
        t = square(t) * ease(t);
        vec4 first = look(0xe80u, linearClamp, a);
        vec4 second = look(0x1380u, linearClamp, a);
        first = fma(look(0x860u, linearClamp, b) - first, vec4(t), first);
        second = fma(look(0x6e0u, linearClamp, b) - second, vec4(t), second);
        bright = first.xyz * first.w;
        murk = second.xyz * second.w;
    }
    if ((flags & 40u) == 40u) {
        murk *= rowAt(scene, 0x740u).xyz;
        bright *= water.xyz;
    }
    if (bit(flags, 4u)) {
        vec4 a = rowAt(scene, 0x700u);
        bright = fma(a.www, a.xyz - bright, bright);
        murk = fma(a.www, rowAt(scene, 0x710u).xyz - murk, murk);
    }
    return max(murk, bright);
}

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    vec2 at = vec2(pixel);
    vec2 center = at + 0.5;
    ivec2 cell = ivec2(0.125 * center);

    Constants camera = rowsAt(PASS, 0x80u, 18u);
    Constants view = rowsAt(SCENE, 0x300u, 128u);
    Constants scene = blockAt(SCENE, 0x1620u);
    Constants tune = blockAt(SCENE, 0x1640u);
    Records materials = sceneRecords(0x2c0u);
    vec4 screen = rowAt(camera, 0x40u).yzwx;
    screen.w = scalarAt(camera, 0x50u);
    vec2 uv = screen.zw * center;
    uvec2 grid = constant2(view, 0x384u) - 1u;

    uint cells = tableImage(PASS, 0x140u);
    uint span = cellBits(cells, ivec3(cell, 0));
    uint firstCell = cellBits(cells, ivec3(cell, 1));
    vec4 color = texel(0x920u, pixel);
    vec4 packedNormal = texel(0x1240u, pixel);
    vec4 packedSpecular = texel(0xbc0u, pixel);
    vec4 shading = texel(0xfa0u, pixel);
    float raw = texel(0xf80u, pixel).x;
    uint stencil = texelBits(0x6c0u, pixel).y;
    bool under = bit(texelBits(0x7a0u, ivec2(min(grid, uvec2(pixel.x, pixel.y >> 4)))).x, uint(pixel.y) & 15u);
    float marked = texel(0x1400u, pixel).x;
#ifdef WET
    vec4 water = texel(0xda0u, pixel);
#endif
#if defined(HAIR) || defined(SHEEN) || defined(LACQUER) || defined(EMISSIVE)
    vec4 extra = texel(0x13c0u, pixel);
#endif
#ifdef SUN
    bool sunny = wordAt(tune, 0x30u) != 0u;
    float mask = texel(0xbe0u, pixel).x;
    uvec2 blocks = (uvec2(screen.xy) + 15u) >> 4;
    uvec4 marks = tableRow(SCENE, 0x80u + 16u);
    uint soft = texelU(uvec3(marks.w == 1u ? marks.x : 0u, marks.yz), (2u * blocks.y + uint(pixel.y >> 4)) * blocks.x + uint(pixel.x >> 4)).x;
#endif

    vec4 toRay = rowAt(camera, 0x10u);
    vec4 toRay2 = rowAt(camera, 0x20u);
    vec4 toRay3 = rowAt(camera, 0x30u);
    Constants lens = blockAt(PASS, 0x180u);
    vec3 eye = rowAt(lens, 0xc0u).xyz;
#ifdef GLINTS
    vec2 jitter = pairAt(lens, 0x60u);
    vec2 clip = vec2((-1.0 - jitter.x) + center.x * screen.z * 2.0, (1.0 - center.y * screen.w * 2.0) - jitter.y);
#else
    vec2 clip = vec2(center.x * screen.z * 2.0 - 1.0, 1.0 - center.y * screen.w * 2.0);
#endif
    vec3 ray = vec3(
        fma(toRay.x, clip.x, fma(toRay.y, clip.y, toRay.z)),
        fma(toRay.w, clip.x, fma(toRay2.x, clip.y, toRay2.y)),
        fma(toRay2.z, clip.x, fma(toRay2.w, clip.y, toRay3.x)));
    float longer = against(ray, ray);
    float shorter = inversesqrt(longer);
    float reach = toRay3.z * toRay3.y;
    float range = toRay3.z - toRay3.y;
    float depth = reach * (1.0 / fma(range, abs(raw), toRay3.y));
    vec3 position = depth * ray;
    vec3 world = fma(vec3(depth), ray, -eye);

    Surface s;
    s.normal = unpackNormal(packedNormal.yzw);
    s.view = ray * shorter;
#ifdef HAIR
    s.mirror = fma(vec3(-2.0 * against(s.view, s.normal)), s.normal, s.view);
#endif
    s.facing = max(bits(0x38d1b717u), abs(against(s.view, s.normal)));
    s.specular = (packedSpecular.xyz * packedSpecular.xyz) * (2.0 - packedSpecular.xyz * packedSpecular.xyz);
    s.grazing = sat(16.5 * (s.specular.x + (s.specular.y + s.specular.z)));

    uvec2 id = uvec2(255.0 * shading.zw);
    uint owner = id.y << 8 | id.x;
    bool owned = owner != 0xffffu;
    Records owners = sceneRecords(0x540u);
    Records marksOf = sceneRecords(0xe0u);
    uint record = record1(owners, owner * 48u, owned && owner < owners.count, 12u) >> 16;
    bool recorded = owned && record < marksOf.count;
    uint traits = record1(marksOf, record * 32u, recorded, 4u);
    float dull = bit(traits, 2u) ? scalarAt(tune, 0x1ecu) : 0.0;
    uint state = stencil & 7u;
    bool moving = (stencil & 3u) == 1u;
    bool zoned = bit(wordAt(view, 0x70cu), 21u);
    float inside = 0.0;
    if (zoned) {
        uint room = record1(marksOf, record * 32u, record < marksOf.count, 24u);
        if (state == 2u) inside = (uint(255.0 * color.w) & 0x80u) != 0u ? 1.0 : 0.0;
        else if (state == 0u || moving) inside = byte(room, 0) * bits(0x3b808081u);
    }

    float deep = 0.0;
    if (under) {
        float level = scalarAt(scene, 0x930u);
        if (level == -1.0) level = scalarAt(scene, 0x74cu);
        float near = texel(0x1480u, pixel).x;
        float far = texel(0xa60u, pixel).x;
        float surface = bits(0xc47a0000u);
        if (0.0 < max(near, far)) surface = near < far ? scalarAt(view, 0x370u) : fma(reach * (1.0 / fma(range, near, toRay3.y)), ray.z, -eye.z);
        if (surface == bits(0xc47a0000u)) surface = level;
        deep = max(max(0.0, fma(-depth, ray.z, eye.z) + surface), bits(0x38d1b717u));
    }

    s.gloss = packedNormal.x;
    s.baseRough = 1.0 - packedNormal.x;
    s.facing2 = square(s.facing);
#ifdef HAIR
    uint packedStrand = uint(255.0 * extra.y);
    float a = bits(0x3f3504f3u) * extra.x;
    float b = sqrt(sat(fma(-a, a, 1.0)));
    vec2 turnedBy = (packedStrand & 16u) != 0u ? vec2(b, a) : vec2(a, b);
    turnedBy = vec2((packedStrand & 32u) != 0u ? -turnedBy.x : turnedBy.x, (packedStrand & 64u) != 0u ? -turnedBy.y : turnedBy.y);
    Frame around = frameOf(s.normal);
    Strand hair;
    hair.normal = s.normal;
    hair.tangent = vec3(
        fma(around.mixed, turnedBy.y, around.first * turnedBy.x),
        fma(around.second, turnedBy.y, (turnedBy.x * around.side) * around.mixed),
        fma(turnedBy.y, s.normal.y, turnedBy.x * (around.side * s.normal.x)));
    hair.beside = cross(hair.tangent, s.normal);
    hair.beside *= inverseLength(hair.beside);
    hair.soft = unfold(fma(vec2(2.0), extra.zw, vec2(-1.0)));
    hair.seen = -vec3(against(s.view, hair.tangent), against(s.view, s.normal), against(s.view, hair.beside));
    float nibble = float(packedStrand & 15u);
    hair.spread = fma(bits(0x3cda740eu), nibble, 0.5);
    float slope2 = hair.seen.x * hair.seen.x;
    vec4 fibre = look(0x960u, linearClamp, vec2(sat(slope2), 0.5));
    uint strengths = sceneImage(0x9c0u);
    hair.strength = vec3(
        sampleBase3(strengths, linearClamp, vec3(color.x, hair.spread, s.baseRough)).x,
        sampleBase3(strengths, linearClamp, vec3(color.y, hair.spread, s.baseRough)).x,
        sampleBase3(strengths, linearClamp, vec3(color.z, hair.spread, s.baseRough)).x);
    hair.reflected = 0.0 < deep ? fibre.y : fibre.x;
    hair.through = 1.0 - hair.reflected;
    vec3 thickness = log2(max(color.xyz, vec3(bits(0x33d6bf95u))));
    vec3 absorbed = exp2(-(fibre.w * ((bits(0x3d43fe7du) * thickness) * thickness)));
    vec3 held = hair.reflected * absorbed;
    hair.passing = square(hair.through) * absorbed;
    hair.returning = held * hair.passing;
    hair.trapped = (held * hair.returning) * (1.0 / max(vec3(bits(0x38d1b717u)), 1.0 - held));
    hair.strength *= 1.0 / max(vec3(bits(0x358637bdu)), color.xyz);
    float gleam = sat(max(0.5, bits(0x41ac3006u) * s.specular.x)) * (under ? bits(0x3bbf35bau) : bits(0x3d3e4dd8u));
    float loose = (bits(0x3d888889u) * nibble) * loosened(pixel, raw, screen.xy);
    s.normal = state == 5u ? s.normal : hair.soft;
    s.facing = clamp(-against(s.view, s.normal), bits(0x38d1b717u), 1.0);
#endif
#ifdef THIN
    float open = 1.0 - shading.y;
#if defined(TRANSLUCENT) && defined(GLINTS)
    float thinness = 0.0;
#else
    float thinness = packedSpecular.w;
#endif
#ifdef TRANSLUCENT
    if ((uint(255.0 * color.w) & 31u) == 27u) thinness = bits(0x3d888889u) * float(uint(255.0 * packedSpecular.w) >> 4 & 15u);
    s.passes = true;
#else
    s.passes = 0.0 < packedSpecular.w;
#endif
    float t = sat(open * thinness);
    float thickness = bits(0x3e4ccccdu) * t;
    s.tint = sat(2.0 * t);
    s.thin = 0.0;
    if (0.0 < thickness) {
        float e = exp2((1.0 / max(bits(0x38d1b717u), thickness)) * fma(bits(0x3dbb208eu) * s.tint, s.tint, bits(0xbdc4f9d9u)));
        s.thin = (0.25 * e) * fma(e, e, 3.0);
    }
    s.forward = bits(0x3f666666u) * sat(2.0 * (t - 0.5));
    s.tint = fma(bits(0xbf19999au), s.tint, 1.0);
#endif
#ifdef WET
    s.coat = sat((1.0 - water.w) * inverseOf(fma(-high(record1(materials, 0u, materials.count != 0u, 0x1f8u)), 1.0, bits(0x3f010101u))));
#ifdef GLINTS
    s.coat = 0.25 * four(s.coat);
#endif
#endif
#ifdef SHEEN
    s.sheen = extra.xyz * open;
    float sheenRough = extra.w;
    if (!(0.0 < deep)) {
        vec2 wetting = unpackHalf2x16(record1(materials, 0u, materials.count != 0u, 0x1c0u));
#ifdef WET
        float dry = sat((s.coat - wetting.x) * inverseOf(wetting.y - wetting.x));
#else
        float dry = sat(-wetting.x * inverseOf(wetting.y - wetting.x));
#endif
        sheenRough = 1.0 - min(bits(0x3f666666u), fma(looseScalar(materials, 0x1acu), dry, 1.0 - sheenRough));
    }
    s.rough = fma(sheenRough - s.baseRough, open, s.baseRough);
    s.sheenAlpha = max(bits(0x3a83126fu), square(s.baseRough));
    s.sheenMasking = exp2(bits(0x3fb8aa3bu) * sheenCurve(s.sheenAlpha, s.facing));
    s.sheenEnergy = look(0x1080u, smoothClamp, vec2(s.facing, s.baseRough)).w;
#elif defined(HAIR)
    s.rough = s.baseRough;
#else
    vec4 haze = rowAt(view, 0x630u);
    s.rough = sat(haze.y + s.baseRough);
    s.rough = fma(haze.w, haze.z - s.rough, s.rough);
#endif
#ifdef LACQUER
    vec2 halves = split(packedSpecular.w);
    bool glossy = halves.y != 0.0;
    s.coat = halves.x * (1.0 - shading.y);
    s.coatNormal = unpackNormal(extra.yzw);
    s.coatRough = extra.x;
    s.coatFacing = clamp(-against(s.view, s.coatNormal), bits(0x38d1b717u), 1.0);
    s.rough = fma(max(s.rough, s.coatRough) - s.rough, s.coat, s.rough);
    s.fromCoat = 0.0 < s.coat && ditherAt(at, (wordAt(view, 0x5f0u) + 18u) & 63u) < sat(2.0 * s.coat);
    s.coatAlpha = max(bits(0x3a83126fu), square(s.coatRough));
    s.coatMasking = sqrt(fma(square(s.coatFacing), 1.0 - square(s.coatAlpha), square(s.coatAlpha)));
    s.specular = fma(coated(s.specular, glossy ? bits(0xbf49ee08u) : -0.5, glossy ? bits(0x40327b82u) : 2.5) - s.specular, vec3(s.coat), s.specular);
    s.coatBase = 0.0 < deep ? (glossy ? bits(0x3cb145ecu) : bits(0x3b6c7c4cu)) : (glossy ? bits(0x3da3d70au) : bits(0x3d23d70au));
    if (0.0 < deep) s.specular = fma(coated(s.specular, bits(0xbea8f5c4u), bits(0x40151eb8u)) - s.specular, vec3(1.0 - s.coat), s.specular);
#else
#ifdef WET
    bool soaked = 0.0 < s.coat;
    s.coatNormal = unpackNormal(water.xyz);
    s.coatFacing = clamp(abs(against(s.view, s.coatNormal)), bits(0x38d1b717u), 1.0);
    s.coatBase = bits(0x3ca3d70au);
    s.coatRough = 0.0;
    if (soaked) {
        if (state == 2u) s.coatRough = high(record1(materials, 0u, materials.count != 0u, 0x1f0u));
        else {
            vec2 smoother = loosePair(materials, 0x158u);
            float to = smoother.y;
            if ((stencil & 23u) != 3u) {
                float rise = square(sat(s.coatNormal.z));
                float still = sat(fma(square(square(rise)), s.coat * rise, bits(0xbf7d70a4u)) * bits(0x42c8000du));
                to = fma(-smoother.x, square(still) * ease(still), smoother.x);
            }
            s.coatRough = fma(square(s.coat), to - s.rough, s.rough);
        }
        s.specular = fma(coated(s.specular, bits(0xbea8f5c4u), bits(0x40151eb8u)) - s.specular, vec3(s.coat), s.specular);
    }
    bool caught = soaked && ditherAt(at, (wordAt(view, 0x5f0u) + 18u) & 63u) < sat(5.0 * s.coat);
    s.fromCoat = caught && state != 2u;
#ifdef SHEEN
    if (!(0.0 < deep)) s.sheen *= 1.0 - s.coat;
#endif
    s.coatAlpha = max(bits(0x3a83126fu), square(s.coatRough));
    s.coatMasking = sqrt(fma(square(s.coatFacing), 1.0 - square(s.coatAlpha), square(s.coatAlpha)));
#endif
    if (0.0 < deep) s.specular = coated(s.specular, bits(0xbea8f5c4u), bits(0x40151eb8u));
#endif
    s.alpha = max(bits(0x3a83126fu), square(s.rough));
#ifdef HAIR
    s.masking = 0.0;
    s.blur = fma(bits(0x3eb33334u), s.rough, bits(0x3f266666u));
#else
    s.masking = sqrt(fma(s.facing2, 1.0 - square(s.alpha), square(s.alpha)));
    s.blur = sat(bits(0x3f8b2164u) * (s.rough + bits(0xbda3d70au)));
#ifdef COAT
    if (s.fromCoat) s.blur = sat(bits(0x3f8b2164u) * (s.coatRough + bits(0xbda3d70au)));
#endif
#endif

    keptWraps = sceneImage(0xc80u);
    keptTiles = sceneImage(0xf20u);
    keptBlocks = sceneImage(0x1220u);
    keptColumns = wordAt(tune, 0x50u);
    keptPacked = bit(wordAt(tune, 0x88u), 0u);
#ifdef SHEEN
    keptSplits = sceneImage(0x1080u);
#endif
#ifdef HAIR
    keptLobes = sceneImage(0xd60u);
    keptGlows = sceneImage(0x760u);
#endif

#ifdef HAIR
    vec2 seenAt = vec2(max(bits(0x38d1b717u), abs(hair.seen.y)), fma(0.5, s.rough, 0.5));
#else
    vec2 seenAt = vec2(s.facing, s.rough);
#endif
    vec4 split_ = look(0x1080u, smoothClamp, seenAt);
    vec3 around_ = look(0xfc0u, linearClamp, uv).xyz;
    vec3 rougher = look(0x720u, nearestClamp, uv).xyz;
#if defined(SHEEN) || defined(COAT)
    vec3 glossier = look(0x640u, nearestClamp, uv).xyz;
#endif
#ifdef COAT
    vec2 split2 = look(0x1080u, smoothClamp, vec2(s.coatFacing, s.coatRough)).xy;
#endif
    float shelf = max(0.0, 15.0 * color.z);
    vec2 shade = vec2(fma(bits(0x3d700000u), color.x, bits(0x3b000000u)), fma(bits(0x3f700000u), color.y, bits(0x3d000000u)));
    vec3 graded = look(0xba0u, smoothClamp, vec2(fma(floor(shelf), 0.0625, shade.x), shade.y)).xyz;
    vec3 graded2 = look(0xba0u, smoothClamp, vec2(fma(floor(shelf) + 1.0, 0.0625, shade.x), shade.y)).xyz;
#ifndef HAIR
    vec3 bent = texel(0x10c0u, ivec2(uvec2(uv * vec2(constant2(tune, 0x210u))))).xyz;
#endif
#ifdef SUN
    Constants clouds = blockAt(PASS, 0x160u);
    vec3 overhead = placedIn(clouds, position);
    vec3 cloudy = sampleLevel2(sceneImage(0xea0u), linearClamp, overhead.xy, 1.0).xyz;
#endif
#ifdef GLINTS
    vec2 there = vec2(fma(0.5, clip.x, 0.5), 0.5 + 0.5 * ((jitter.y - 1.0) + center.y * screen.w * 2.0));
    vec3 behind = (reach * (1.0 / fma(range, look(0xdc0u, smoothClamp, there).x, toRay3.y))) * ray;
#ifdef TRANSLUCENT
    bool strewn = (uint(255.0 * color.w) & 31u) == 27u;
    uint grain = uint(255.0 * packedSpecular.w) & 15u;
#else
    bool strewn = (uint(255.0 * color.w) & 31u) == 26u;
    uint grain = uint(255.0 * packedSpecular.w);
#endif
    sprinkle(strewn, grain, light(color.xyz), s.rough,
#ifdef WET
        s.coat, s.coatRough,
#else
        0.0, 0.0,
#endif
        1.0 - shading.y, behind, behind - eye, pixel, view, looseScalar(materials, 0x120u));
    glintsFade = GLINTS_SHOWN ? glintsFar(depth, view, screen.y, scalarAt(lens, 0x54u)) : 0.0;
#endif

    float cover = max((stencil & 8u) != 0u ? 1.0 : 0.0, marked);
    vec2 glitter = pairAt(tune, 0x1d8u);
    float sparkle = 0.0;
    float shimmer = 0.0;
    if (0.0 < max(glitter.x, glitter.y)) {
        uvec4 four_ = floatBitsToUint(gather2(tableImage(PASS, 0x120u), linearClamp, screen.zw * (at + 1.0)));
        vec4 a = sat4(bits(0x3d042108u) * vec4(four_ >> 6 & 31u));
        vec4 b = sat4(bits(0x3d042108u) * vec4(four_ >> 11 & 31u));
        if (!(0.0 >= max(max(max(b.z, b.w), max(b.x, b.y)), max(max(a.z, a.w), max(a.x, a.y))))) {
            vec4 c = sat4(bits(0x3c820821u) * vec4(four_ & 63u));
            uvec2 last = uvec2(screen.xy - 1.0);
            uvec2 first = uvec2(pixel) & ~1u;
            uvec2 p0 = min(last, first);
            uvec2 p1 = min(last, first + 2u);
            uint image = sceneImage(0xdc0u);
            vec4 depths = vec4(fetch2F(image, ivec2(p0.x, p1.y)).x, fetch2F(image, ivec2(p1)).x, fetch2F(image, ivec2(p1.x, p0.y)).x, fetch2F(image, ivec2(p0)).x);
            depths = abs(fma(vec4(reach), 1.0 / fma(vec4(range), depths, vec4(toRay3.y)), vec4(-depth)));
            vec2 f = fract(0.5 * at);
            vec4 weights = vec4((1.0 - f.x) * f.y, f.y * f.x, (1.0 - f.y) * f.x, (1.0 - f.y) * (1.0 - f.x));
            weights = mix(vec4(0.0), weights, lessThan(depths, vec4(0.125 * max(bits(0x3727c5acu), depth))));
            float total = 1.0 / (weights.x + (weights.y + (weights.z + weights.w)));
            float amount = sat(dot(a, weights) * total);
            float other = sat(dot(b, weights) * total);
            float size = sat(dot(c, weights) * total);
            sparkle = glitter.x * amount;
            float rest = 1.0 - size;
            float peak = fma(bits(0x3d23d70au), 1.0 / square(bits(0x3e4ccccdu) + size), bits(0xbcea4a8cu)) - rest;
            sparkle *= fma(scalarAt(tune, 0x1e8u), peak, rest);
            shimmer = glitter.y * (rest * other);
            if (0.0 < max(sparkle, shimmer)) {
                float height = exp2(fma(-scalarAt(tune, 0x1e4u), size, -0.5)) * world.z;
                vec4 pattern = rowAt(scene, 0x760u);
                float time = scalarAt(view, 0x608u);
                vec3 side = sat(2.0 * (abs(s.normal) - 0.5));
                float pick = (side.x + (side.y + side.z)) * ditherAt(at, wordAt(view, 0x5f0u) & 63u);
                vec2 on = pattern.y * vec2(pick < side.x ? world.y : world.x, pick < max(side.y + side.x, side.x) ? height : world.y);
                vec2 warp = look(0xa80u, smoothWrap, bits(0x3d99999au) * vec2(on.x, fma(time, bits(0x3cc391d1u), on.y))).yz;
                float lod = max(0.0, log2(fma(pattern.w, scalarAt(scene, 0xaccu) * size, 1.0)));
                vec2 u0 = vec2(fma(time, bits(0x3cc391d1u), warp.x) + on.x, warp.y + on.y);
                vec2 u1 = vec2(fma(time, bits(0xbcc391d1u), 0.5 + on.x) - warp.x, 0.5 + on.y - warp.y);
                uint grains_ = sceneImage(0x1360u);
                float glint = sampleLevel2(grains_, smoothWrap, u0, lod).z + sampleLevel2(grains_, smoothWrap, u1, lod).z;
                glint = scalarAt(scene, 0x75cu) * (0.5 * glint);
                sparkle *= glint;
                shimmer *= glint;
            }
        }
    }

    vec2 exposure = rowAt(rowsAt(SCENE, 0x2a0u, 1u), 0u).xy;
#ifdef HAIR
    float slick = max(bits(0x3a83126fu), square(s.baseRough));
    float open = sqrt(loose);
    float most_ = under ? bits(0x3e93e38eu) : 1.0;
    float low_ = fma(bits(0x3f266667u), slick, bits(0x3f0ccccdu));
    float crossing = fma(fma(bits(0x3e23d708u), slick, bits(0x3fb33333u)) - low_, slick, low_);
    float single = (fma(bits(0x3fb33334u), open, bits(0x3e99999au)) * crossing) * fma(split_.y, gleam, split_.x * (most_ - gleam));
    float depthwise = 1.0 - 0.5 * (hair.through + sqrt(sat(1.0 - slope2)));
    float broad = fma(bits(0x3f2e833eu), exp2((bits(0xc0e6d4cau) * s.gloss) * depthwise), bits(0x3ea2f983u)) * fma(bits(0x3f68f5c3u), open, bits(0x3e47ae15u));
    vec3 ambient = exposure.x * ((broad * (1.0 - single)) * around_);
    vec3 ambientSpecular = (single * fma(1.0 / split_.y, gleam, 1.0 - gleam)) * dulled(exposure.x * rougher, dull);
#else
    vec3 single = fma(split_.yyy, s.specular, split_.x * (s.grazing - s.specular));
    vec3 multiple = fma(vec3(1.0 / split_.y), s.specular, 1.0 - s.specular);
#ifdef SHEEN
    bool hasSheen = 0.0 < most(s.sheen);
#ifdef WET
    hasSheen = hasSheen && !caught;
    vec3 mirrorLight = dulled(exposure.x * (hasSheen || s.fromCoat ? glossier : rougher), dull);
#else
    vec3 mirrorLight = dulled(exposure.x * (hasSheen ? glossier : rougher), dull);
#endif
    vec3 sheenLight = dulled(exposure.x * (hasSheen ? rougher : glossier), dull);
    float below = max(0.0, fma(-most(s.sheen), s.sheenEnergy, 1.0));
    vec3 ambient = (exposure.x * (((1.0 - single) * split_.z) * around_)) * below;
    vec3 ambientSpecular = fma((multiple * single) * mirrorLight, vec3(below), (s.sheenEnergy * s.sheen) * sheenLight);
#else
    vec3 ambient = exposure.x * (((1.0 - single) * split_.z) * around_);
#ifdef COAT
    vec3 ambientSpecular = (multiple * single) * dulled(exposure.x * (s.fromCoat ? glossier : rougher), dull);
#else
    vec3 ambientSpecular = (multiple * single) * dulled(exposure.x * rougher, dull);
#endif
#endif
#ifdef COAT
    float coatSingle = fma(split2.y, s.coatBase, split2.x * (1.0 - s.coatBase)) * s.coat;
    ambient *= 1.0 - coatSingle;
#ifdef LACQUER
    coatSingle *= fma(1.0 / split2.y, s.coatBase, 1.0 - s.coatBase);
    ambientSpecular *= 1.0 - fma(split2.y, s.coatBase, split2.x * (1.0 - s.coatBase)) * s.coat;
#else
    ambientSpecular *= 1.0 - coatSingle;
#endif
    ambientSpecular = fma(vec3(coatSingle), dulled(exposure.x * (s.fromCoat ? rougher : glossier), dull), ambientSpecular);
#endif
#endif
    if (moving || bit(traits, 1u)) {
        Records rim = sceneRecords(0x580u);
        vec4 a = looseRow(rim, 0x90u);
        vec4 b = looseRow(rim, 0xa0u);
        float edge = exp2(a.w * log2(sat(1.0 - s.facing)));
        float boost = sat(b.w + s.normal.z) * fma(a.z - a.y, sat(depth * (1.0 / a.x)), a.y) * fma(b.z - b.y, edge, b.y);
        vec3 gain = looseTriple(rim, 0u) * (looseScalar(rim, 0x18u) * boost);
        ambient = fma(gain, ambient, ambient);
        ambientSpecular = fma(gain, ambientSpecular, ambientSpecular);
    }

    float opening = 1.0;
#ifndef HAIR
    float occlude = looseScalar(materials, 0x228u);
    bent = fma(vec3(2.0), bent, vec3(-1.0));
    float bend = sqrt(against(bent, bent));
    if (state != 6u && 0.0 < occlude && 1.0 > max(0.0, bend)) {
        vec4 curve = rowAt(tune, 0x40u);
        float amount = sat(bend);
        vec3 n = bent * inverseLength(bent);
        n = fma(s.normal - n, vec3(amount), n);
        n *= inverseLength(n);
        float cap = max(bits(0x3dcccccdu), s.rough);
        float off = bits(0x40490fdbu) * (cap - amount);
        float edge = bits(0x3fc90fdbu) - abs(off);
        float full = 1.0 / fma(bits(0x40490fdbu), cap + amount, -abs(off));
        float strength = max(0.0, fma(-curve.y, s.rough, occlude));
        float c = against(n, mirrored(s)) * (1.0 / clamp(bend, bits(0x38d1b717u), 1.0));
        float hidden = 1.0 - sat(fma(fma(-(bits(0x3f32b8b7u) * c), c, bits(0xbf5f66e8u)), c, edge) * full);
        opening = fma(sat(inverseOf(curve.w - curve.z) * (hidden - curve.z)), strength, 1.0 - strength);
    }
#endif
    vec3 base = bits(0x3ea2f983u) * fma(graded2 - graded, vec3(fract(shelf)), graded);
#ifdef THIN
    if (s.passes && 0.0 < s.thin) base *= s.tint;
#endif
#ifdef HAIR
    base *= hair.through;
#endif

    vec3 diffuse = fma(ambient, vec3(shimmer), ambient);
    vec3 specular = ambientSpecular * opening;

#ifdef SUN
    float seen = sunny ? mask * mask : 0.0;
    if (sunny && (soft & 0x4000u) != 0u) seen = seenBySun(pixel, raw, mask);
#endif
#ifdef SUN
    if (0.0 < max(seen, sparkle)) {
#else
    if (0.0 < sparkle) {
#endif
        Records sun = recordsAt(PASS, 0u);
        vec3 way = looseTriple(sun, 0x110u);
        vec3 sunColor = looseScalar(sceneRecords(0x3a0u), 0x54u) * looseTriple(sun, 0x12cu);
        float along = exp2(0.25 * log2(bits(0x3903126fu) * world.z));
        sunColor *= sample1(DIM_1D | AT_BASE, sceneImage(0x1320u), linearClamp, along).xyz;
        if (0.0 < sparkle) {
            float rim = 1.0 - abs(way.z);
            float fresnel = fma(square(square(rim)), bits(0x3f7ae148u) * rim, bits(0x3ca3d70au));
            float falling = sat(fma(-way.x, s.normal.x, fma(-way.y, s.normal.y, way.z * s.normal.z)));
            diffuse += sunColor * (((bits(0x3ea2f983u) * sparkle) * falling) * fresnel);
        }
#ifdef SUN
        if (LIT(seen)) {
            float cosine = -against(way, s.normal);
            vec3 stained = look(0xca0u, smoothClamp, uv).xyz;
            vec2 wrap = look(0xc80u, linearClamp, vec2(rooted(cosine), 1.0)).xy;
            float clear = throughClouds(overhead, cloudy, loosePair(materials, 0x244u));
            vec4 mixing = looseRow(materials, 0x108u);
            float hazy = mixing.w * (1.0 - clear);
            if (hazy != 0.0) {
                vec3 up = looseTriple(materials, 0xecu);
                vec3 field = looseTriple(materials, 0x7ccu);
                vec3 sky = skyToward(up, fma(field.zz, position.xy, field.xy));
                sky = max(vec3(0.0), scalarAt(rowsAt(SCENE, 0x2a0u, 1u), 8u) * sky) * mixing.z;
                sunColor = fma(vec3(hazy), fma(sky, vec3(1.0 / max(bits(0x3a83126fu), clear)), -sunColor), sunColor);
            }
            sunColor = (sunColor * seen) * stained;
            sunColor *= fma(looseTriple(sun, 0x148u), vec3(cover), vec3(1.0 - cover));

            vec2 disc = loosePair(materials, 0x118u);
            vec3 shining = facingDisc(mirrored(s), way, disc);
            Surface m = widened(s, fma(mixing.x - mixing.y, clear, mixing.y));
            vec3 shone = dulled(sunColor, dull) * opening;
#ifdef HAIR
            float beyond = scalarAt(clouds, 0x158u);
            float leak = sat(fma(-beyond, scalarAt(camera, 4u) * (bits(0x435e38e4u) * depth), bits(0x3f8e38e4u))) * packedSpecular.w;
            float shine;
            float around2;
            vec3 body;
            scatter(hair, m.rough, shining, shine, body, around2);
            float amount = shadedBy(hair, -way, around2, leak) * narrowed(m.alpha, disc.x);
            diffuse = fma(sunColor * amount, body, diffuse);
            specular = fma(shone, vec3(shine * amount), specular);
#else
#ifdef COAT
            Answer r = answer(m, shining, disc.x, -way, -way, facingDisc(coatMirrored(s), way, disc));
#else
            Answer r = answer(m, shining, disc.x, -way, -way);
#endif
#ifdef GLINTS
            float faded = max(scalarAt(view, 0x658u), glintsFade);
            r.shine *= glinted(glintsShown, m.alpha, r.peak, r.slope, faded);
#ifdef COAT
            r.coat *= glinted(glintsCoated, m.coatAlpha, r.coatPeak, r.coatSlope, faded);
#endif
#endif
#ifdef COAT
            r.shine += r.coat;
#endif
            diffuse = fma(fma((r.kept * r.soft) * wrap.x, vec3(r.under), vec3(r.through * wrap.y)), sunColor, diffuse);
            specular = fma(shone, r.shine, specular);
#endif
        }
#endif
    }

    bool none = span == ~0u;
    uint from = joinedLeast(none ? ~0u : span & 0xffffu);
    uint last = joinedMost(none ? 0u : span >> 16);
    if (from <= last) {
        Constants lights = rowsAt(SCENE, 0x360u, 32u);
        Records edges = sceneRecords(0x140u);
        Constants colors = rowsAt(SCENE, 0x3c0u, 1u);
        Records shades = recordsAt(PASS, 0x60u);
#if defined(HAIR) || defined(GLINTS)
        Records maps = sceneRecords(0u);
#endif
        uint most_light = tableWord(SCENE, 0x368u);
        float away = depth * (longer * shorter);
        for (uint word = from; word <= last; ++word) {
            uint mine = none ? 0u : word == 0u ? firstCell : cellBits(cells, ivec3(cell, word + 1u));
            for (uint left = joined(mine); left != 0u; left &= left - 1u) {
                uint which = uint(findLSB(left));
                uint index = word * 32u + which;
                Constants entry = Constants(lights.base + index * 512u, index < most_light ? 32u : 0u);
                Light l;
                l.row1 = constantRow(entry, 0x10u);
                l.row5 = constantRow(entry, 0x50u);
                uint kind = l.row1.z;
                l.kind = kind >> 30;
                bool takes = (mine & 1u << which) != 0u && !(moving && bit(kind, 26u)) && (moving || !bit(kind, 17u));
#ifdef GLINTS
                if ((mine & 1u << which) == 0u) continue;
#else
                if (!takes) continue;
#endif
                l.row0 = constantRow(entry, 0x00u);
                l.row2 = constantRow(entry, 0x20u);
                l.row3 = constantRow(entry, 0x30u);
                l.row4 = constantRow(entry, 0x40u);
                l.row7 = constantRow(entry, 0x70u);
                float veil = byte(wordAt(entry, 0x60u), 24);
                uint shadow = l.row5.y & 0x1ffu;
                uint tile = 255u;
                if (shadow != NOTHING) tile = fetch2U(keptTiles, eighth(ivec2(record2(shades, shadow * 8u, shadow < shades.count, 0u)) + pixel)).x;
                l.masks = (l.row3.x & 0xffffffu) != 0u;
                l.tints = (l.row4.w & 0xffffffu) != 0u;
                l.mask = l.masks ? heapImage(TEXTURES, l.row3.x & 0xffffffu) : 0u;
                l.tint = l.tints ? heapImage(TEXTURES, l.row4.w & 0xffffffu) : 0u;
                l.at = bits(l.row0.xyz);
                l.size = low(l.row2.w);
                l.radius = square(l.size);
                vec3 axis = vec3(low(l.row1.y), high(l.row1.y), low(l.row1.z));
                l.axis = axis * inverseLength(axis);
                vec3 up = vec3(low(l.row2.x), high(l.row2.x), low(l.row2.y));
                l.up = up * inverseLength(up);
                l.side = cross(l.axis, l.up);

                vec3 toLight = fma(vec3(-away), s.view, l.at);
                float dimmed = bit(kind, 22u) ? inside : 1.0;
                if (bit(kind, 23u)) dimmed = 1.0 - inside;
                if (!zoned) dimmed = 1.0;
                if (bit(kind, 20u)) dimmed *= cover;
                if (bit(kind, 21u)) dimmed *= 1.0 - cover;
                if (bit(kind, 24u)) dimmed *= clippedBy(entry, l.row3.w, toLight, bit(kind, 27u));
#ifdef GLINTS
                if (!takes) dimmed = 0.0;
#endif
#ifdef HAIR
                uint map = l.row1.x >> 9 & 0x1ffu;
                float strength = veil * bits(0x3b808081u);
                float leak = 0.0;
                if (map != NOTHING && 0.5 <= strength) {
                    bool strand = (stencil & 0x40u) != 0u;
                    uint held = record1(maps, map * 0x88u, map < maps.count, 0u);
                    vec2 heldRange = bits(record2(maps, map * 0x88u, map < maps.count, 0x68u));
                    if (!strand || bit(held, 3u)) {
                        float beyond = fma(heldRange.y, length(toLight), strand ? 1.0 - heldRange.x : 0.0);
                        if (bit(kind, 28u)) beyond = 1.0;
                        leak = sat(bits(0xc2de38e4u) * (((1.0 - strength) + beyond) + bits(0xbc23d70au))) * packedSpecular.w;
                    }
                }
#endif
                l.distance2 = against(toLight, toLight);
                l.way = toLight * inversesqrt(l.distance2);
                l.along = against(toLight, l.axis);

                Surface m = widened(s, byte(l.row4.w, 24) * bits(0x3b808081u));
                m.mirror = mirrored(s);
#ifdef COAT
                m.coatMirror = coatMirrored(s);
#endif
                float levels = float(l.row1.x >> 18 & 15u);
#ifndef HAIR
                if (l.kind == CONE) {
                    vec2 focus = unpackHalf2x16(wordAt(view, 0x7fcu));
                    float root = sqrt(m.blur);
                    m.blur = fma(m.blur - root, sat(fma(focus.y, l.size, focus.x)), root);
                }
#endif
                float lod = levels * m.blur;
                Sample r;
                r.diffuseWay = l.way;
                r.specularWay = l.way;
                r.throughWay = l.way;
#ifdef COAT
                r.coatWay = l.way;
#endif
                r.specularInverse = 1.0;
                r.specularFade = 0.0;
                r.gate = 0.0;
                r.diffuseFade = 0.0;
                r.throughFade = 0.0;
                r.distance2 = l.distance2;
                r.mask = vec3(1.0);
                r.diffuseTint = vec3(1.0);
                r.specularTint = vec3(1.0);
                if (l.kind == CONE) cone(l, m, toLight, dimmed, bits(record1(edges, index * 8u, index < edges.count, 0u)), levels, lod, r);
                else if (l.kind == BALL) ball(l, m, toLight, dimmed, lod, r);
                else if (l.kind == TUBE) tube(l, m, away * s.view, dimmed, lod, r);
                else panel(l, m, toLight, dimmed, levels, lod, r);
                if (!LIT(r.gate)) continue;
                if (shadow != NOTHING) {
                    float shaded = fma(bits(0x3b808081u) * (shadowOf(tile, pixel) - 1.0), veil, 1.0);
                    r.diffuseFade *= shaded;
                    r.throughFade *= shaded;
                    r.specularFade *= shaded;
                }

                vec4 paint = bits(constantRowAt(colors, (l.row1.x & 0x1ffu) << 4, 0u));
                vec3 tone = paint.xyz * paint.w;
                float tinted = float(l.row5.y >> 9 & 255u) * bits(0x3b808081u);
                r.diffuseTint = fma(r.diffuseTint, vec3(tinted), vec3(1.0 - tinted));
#ifdef HAIR
                r.specularTint = fma(r.diffuseTint - r.specularTint, vec3(fma(bits(0x3f0f5c28u), s.rough, bits(0x3eae147bu))), r.specularTint);
#endif
                float bounce = low(l.row4.z << 5 & 0x7fe0u);
                if (l.masks) {
                    uint wash = l.row4.x & 0xffffffu;
                    if (wash != 0u) r.mask = sat(fma(vec3(wash & 255u, wash >> 8 & 255u, wash >> 16), vec3(bits(0x3b808081u)), vec3(1.0 - r.mask.y))) * r.mask.x;
                    r.mask = fma(vec3(sat(fma(low(l.row3.y), r.distance2, scalarAt(entry, 0x64u)))), 1.0 - r.mask, r.mask);
                    tone *= r.mask;
                    bounce = (bits(0x3eaaaaabu) * bounce) * (r.mask.x + r.mask.y + r.mask.z);
                }
                if (bit(kind, 18u)) {
                    float falling = max(0.0, -l.way.z);
                    tone *= (falling * falling * falling) * exp2((bits(0xbfb8aa3bu) * murkAt(scene, world.xy)) * sqrt(l.distance2));
                }
                vec3 diffuseTone = tone;
                vec3 specularTone = tone;
#ifdef COAT
                vec3 coatTone = tone;
                if (l.tints) {
                    float picked = s.fromCoat ? m.coatRough : m.rough;
                    diffuseTone *= r.diffuseTint;
                    specularTone *= fma(vec3(sat(10.0 * (abs(picked - m.rough) + bits(0xbdcccccdu)))), 1.0 - r.specularTint, r.specularTint);
                    coatTone *= fma(vec3(sat(10.0 * (abs(picked - m.coatRough) + bits(0xbdcccccdu)))), 1.0 - r.specularTint, r.specularTint);
                }
                coatTone = dulled(coatTone, dull);
#else
                if (l.tints) {
                    diffuseTone *= r.diffuseTint;
                    specularTone *= r.specularTint;
                }
#endif
                specularTone = dulled(specularTone, dull);
                r.specularInverse *= high(l.row4.z);
                r.throughFade = (bits(0x3b808081u) * r.throughFade) * byte(l.row3.w, 16);
                r.specularFade *= opening;
                vec3 bounced = base * ((paint.w * r.diffuseFade) * bounce);

#ifdef HAIR
                float shine;
                float turn;
                vec3 body;
                scatter(hair, m.rough, r.specularWay, shine, body, turn);
                float amount = (shadedBy(hair, r.diffuseWay, turn, leak) * narrowed(m.alpha, r.specularInverse)) * r.specularFade;
                diffuse = fma(diffuseTone * amount, body, diffuse);
                specular = fma(specularTone, vec3(shine * amount), specular + bounced);
#else
#ifdef COAT
                Answer w = answer(m, r.specularWay, r.specularInverse, r.diffuseWay, r.throughWay, r.coatWay);
#else
                Answer w = answer(m, r.specularWay, r.specularInverse, r.diffuseWay, r.throughWay);
#endif
#ifdef GLINTS
                if (GLINTS_SHOWN) {
                    uint map = l.row1.x >> 9 & 0x1ffu;
                    bool shaded = map == NOTHING || bit(record1(maps, map * 0x88u, map < maps.count, 0u), 5u);
                    float faded = max(glintsPast(view, shaded, low(l.row0.w) * r.distance2), glintsFade);
                    w.shine *= glinted(glintsShown, m.alpha, w.peak, w.slope, faded);
#ifdef COAT
                    w.coat *= glinted(glintsCoated, m.coatAlpha, w.coatPeak, w.coatSlope, faded);
#endif
                } else {
                    w.shine *= w.peak;
#ifdef COAT
                    w.coat *= w.coatPeak;
#endif
                }
#endif
#ifdef COAT
                specular = fma(coatTone * r.specularFade, vec3(w.coat), specular);
#endif
                diffuse = fma(fma((w.kept * w.soft) * r.diffuseFade, vec3(w.under), vec3(w.through * r.throughFade)), diffuseTone, diffuse);
                specular = fma(w.kept * w.under, bounced, fma(specularTone * r.specularFade, w.shine, specular));
#endif
            }
        }
    }

#ifdef EMISSIVE
    uvec4 glowing = uvec4(roundEven(255.0 * sat4(extra)));
    uint packedGlow = glowing.x | glowing.y << 8 | glowing.z << 16 | glowing.w << 24;
    vec3 parts_ = vec3(uvec3(packedGlow, packedGlow >> 9, packedGlow >> 18) & 510u);
    specular = fma(vec3(exposure.x), parts_ * ldexp(1.0, int(glowing.w >> 3) - 24), specular);
#endif

    if (owned) {
        float ping = (byte(traits, 24) * bits(0x3b808081u)) * (1.0 - scalarAt(tune, 0x1ecu));
        if (ping != 0.0) {
            uint tone = (traits >> 2 & 14u) << 4;
            vec3 glow = bits(moduleConstants3(tune.base, tone, tune.rows, 0xe0u, 4u, 16u));
            vec4 wave = rowAt(tune, 0xb0u);
            vec4 fade = rowAt(tune, 0xd0u);
            float t = fma(fade.x, depth, fade.y);
            t = sat(square(t) * ease(t));
            float beat = abs(sineOfTurns(turnsOf(fma(wave.x, scalarAt(view, 0x608u), bits(record1(marksOf, record * 32u, recorded, 20u)) + world.x))));
            float strength = beat * (1.0 / max(bits(0x3c23d70au), fma(1.0 - fade.z, beat, fade.z)));
            specular = fma(wave.w * (((glow * ping) * strength) * t), vec3(max(bits(0x3e4ccccdu), light(diffuse))), specular);
        }
    }

    specular *= exposure.y;
    diffuse = exposure.y * dulled(diffuse, dull);
    vec4 result = vec4(fma(diffuse, color.xyz, specular), light(fma(vec3(scalarAt(tune, 0x40u)), diffuse, specular)));
    lit = mix(result, clamp(result, -65504.0, 65504.0), lessThan(abs(result), vec4(bits(0x7f800000u))));
    uvec3 parts = floatBitsToUint(min(vec3(65504.0), diffuse));
    parts = uvec3(packHalvesDown(bits(parts.x), 0.0), packHalvesDown(bits(parts.y), 0.0), packHalvesDown(bits(parts.z), 0.0));
    diffuseLight = parts.x << 17 & 0xffc00000u | parts.y << 7 & 0x3ff000u | parts.z >> 3 & 0xffcu;
}
