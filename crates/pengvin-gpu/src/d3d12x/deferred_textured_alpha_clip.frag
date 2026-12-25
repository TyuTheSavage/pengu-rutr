#version 460
#extension GL_EXT_demote_to_helper_invocation : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_spirv_intrinsics : require
#extension GL_KHR_shader_subgroup_quad : require


#define TSharp spirv_type(id = 23, uint, 8)
spirv_instruction(id = 80) TSharp makeTSharp(uint a0, uint a1, uint a2, uint a3, uint a4, uint a5, uint a6, uint a7);
spirv_instruction(set = "RADV.raw_desc", id = 1) vec4 rawSample(uint f, TSharp t, uvec4 s, vec4 coords, vec4 aux, vec4 ddx, vec4 ddy, uint off);
spirv_instruction(set = "RADV.raw_desc", id = 3) vec4 rawQueryLod(uint f, TSharp t, uvec4 s, vec4 coords);
spirv_instruction(set = "RADV.raw_desc", id = 7) uint rawBufLoad1(uint f, uvec4 d, uint vo, uint so, uint ix, uint b);
spirv_instruction(set = "RADV.raw_desc", id = 7) uvec2 rawBufLoad2(uint f, uvec4 d, uint vo, uint so, uint ix, uint b);
spirv_instruction(set = "RADV.raw_desc", id = 7) uvec4 rawBufLoad4(uint f, uvec4 d, uint vo, uint so, uint ix, uint b);
spirv_instruction(set = "RADV.alu", id = 1) float sine(float turns);
spirv_instruction(set = "RADV.alu", id = 2) float cosine(float turns);
spirv_instruction(set = "RADV.alu", id = 4) float16_t mulAddHalfRtz(float a, float b, float c);
spirv_instruction(set = "RADV.alu", id = 6) float16_t mulAddHalfRtzClamp(float a, float b, float c);
spirv_instruction(set = "RADV.alu", id = 8) uint saturateToUint(float n);
spirv_instruction(set = "GLSL.std.450", id = 81) float nclamp(float x, float lo, float hi);

layout(push_constant, std430) uniform Inputs {
    uint p[64];
} root;

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Vectors {
    uvec4 q[];
};

layout(location = 0) in vec4 attr0;
layout(location = 1) in vec4 attr1;
layout(location = 2) in vec4 attr2;
layout(location = 3) in vec4 attr3;
layout(location = 5) in f16vec4 attr4Lo;
layout(location = 6) in f16vec4 attr4Hi;

layout(location = 0) out vec4 mrt0;
layout(location = 1) out vec4 mrt1;
layout(location = 2) out vec4 mrt2;
layout(location = 3) out vec4 mrt3;
layout(location = 4) out vec4 mrt4;

const uint SCALAR = 0x80009u;

// These samplers are literals in the program. The heap already contains
// host samplers, but the literal max LOD and filter fields need conversion.
#ifdef PENGVIN_GFX12
const uint shadowLod = 0x01800000u, shadowFilter = 0x08500000u;
#else
const uint shadowLod = 0x00c00000u, shadowFilter = 0x18500000u;
#endif

struct TSharpPair { uvec4 lo; uvec4 hi; };

uvec4 loadU4(uint base, uint off) {
    return Vectors(uint64_t(base & ~3u) + off).q[0];
}

TSharpPair loadTSharp(uint base, uint off) {
    Vectors v = Vectors(uint64_t(base & ~3u) + off);
    return TSharpPair(v.q[0], v.q[1]);
}

TSharp toTSharp(TSharpPair p) {
    return makeTSharp(p.lo.x, p.lo.y, p.lo.z, p.lo.w, p.hi.x, p.hi.y, p.hi.z, p.hi.w);
}

uvec4 fixVSharp(uvec4 d) {
#ifdef PENGVIN_GFX12
    const uint raw32 = 0x30016facu;
#else
    const uint raw32 = 0x31016facu;
#endif
    return uvec4(d.x, d.y & 0xffffu, d.z * max(1u, bitfieldExtract(d.y, 16, 14)), raw32);
}

float fAdd(float a, float b) { precise float r = a + b; return r; }
float fSub(float a, float b) { precise float r = a - b; return r; }
float fMul(float a, float b) { precise float r = a * b; return r; }
float fFma(float a, float b, float c) { precise float r = fma(a, b, c); return r; }

float fractClamped(float a) {
    float r = fract(a);
    float m = uintBitsToFloat(0x3f7fffffu);
    return (r > m) ? m : r;
}

float rcpPosInf(float a) {
    float r = 1.0 / a;
    return (abs(r) == uintBitsToFloat(0x7f800000u)) ? abs(r) : r;
}

float clamp01(float x) {
    return nclamp(x, 0.0, 1.0);
}

float med3(float a, float b, float c) {
    return max(min(a, b), min(max(a, b), c));
}

uint sLoad1(uvec4 d, uint off) {
    return rawBufLoad1(SCALAR, d, 0u, off, 0u, 0u);
}

uvec2 sLoad2(uvec4 d, uint off) {
    return rawBufLoad2(SCALAR, d, 0u, off, 0u, 0u);
}

uvec4 sLoad4(uvec4 d, uint off) {
    return rawBufLoad4(SCALAR, d, 0u, off, 0u, 0u);
}

float srgbToLinear(float c) {
    float lin = fMul(c, uintBitsToFloat(0x3d9e8391u));
    float pw = exp2(fMul(uintBitsToFloat(0x4019999au), log2(fMul(uintBitsToFloat(0x3f72a76fu), fAdd(c, uintBitsToFloat(0x3d6147aeu))))));
    return (uintBitsToFloat(0x3d25aee6u) >= c) ? lin : pw;
}

void main() {
    uint s8 = root.p[8];
    uint s9 = root.p[9];
    uint s10 = root.p[10];
    uint matOff = root.p[14] & ~3u;
    uint resHeap = root.p[15];
    uint sampHeap = root.p[16];

    // Descriptor fetches for albedo + alpha clip (0x00028..0x000c0)
    // Clause all prologue V# descriptor loads together so scalar waits overlap the albedo fetch.
    uvec4 d_matTab = fixVSharp(loadU4(s8, 0x0ac0u));
    uvec4 d_s9_0 = fixVSharp(loadU4(s9, 0x0000u));
    uvec4 d_matCbv = fixVSharp(loadU4(s10, 0x0000u));
    uvec4 d_scene640 = fixVSharp(loadU4(s8, 0x0640u));
    uvec4 d_scene6e0 = fixVSharp(loadU4(s8, 0x06e0u));

    uvec4 texIdx = sLoad4(d_matTab, matOff);
    float s15_op = uintBitsToFloat(sLoad1(d_s9_0, 0x0000u));
    uvec4 cbv90 = sLoad4(d_matCbv, 0x0090u);
    float alphaThresh = uintBitsToFloat(sLoad1(d_scene640, 0x0004u));
    uint frameIdx = sLoad1(d_scene6e0, 0x05f0u);

    TSharpPair t_albedo = loadTSharp(resHeap, texIdx.x << 5u);
    uvec4 samp_albedo = loadU4(sampHeap, 0x0520u);

    vec2 uv = vec2(attr0.w, attr1.x);
    vec4 albedo = rawSample(1u, toTSharp(t_albedo), samp_albedo, vec4(uv, 0.0, 0.0), vec4(0.0), vec4(0.0), vec4(0.0), 0u);

    float s21_lodWeight = uintBitsToFloat(cbv90.y);
    float s23_ditherEdge = uintBitsToFloat(cbv90.w);

    float alpha = fMul(s15_op, albedo.a);
    float lodScale = 1.0;
    if (0.0 < s21_lodWeight) {
        float rawLod = rawQueryLod(17u, toTSharp(t_albedo), samp_albedo, vec4(uv, 0.0, 0.0)).x;
        lodScale = clamp01(fSub(1.0, rawLod));
    }

    float pxX = fAdd(0.5, float(uint(floor(gl_FragCoord.x))));
    float pxY = fAdd(0.5, float(uint(floor(gl_FragCoord.y))));

    float v6 = fMul(s21_lodWeight, lodScale);
    float halfWin = max(uintBitsToFloat(0x38d1b717u), fSub(1.0, v6));
    float hi = clamp01(fAdd(alphaThresh, halfWin));
    float lo = clamp01(fSub(alphaThresh, halfWin));
    float invSpan = rcpPosInf(fSub(hi, lo));
    float remapped = clamp01(fMul(invSpan, fSub(alpha, lo)));
    alpha = fFma(fSub(remapped, alpha), v6, alpha);

    // Temporal IGN dither for alpha clip (0x00230..0x0029c)
    float fFrame1 = float((frameIdx + 9u) & 63u);
    float ign1 = fMul(uintBitsToFloat(0x3bbf4590u), fFma(fFrame1, uintBitsToFloat(0x40b2d2d8u), pxY));
    float ign0 = fractClamped(fFma(fFma(fFrame1, uintBitsToFloat(0x40b2d2d8u), pxX), uintBitsToFloat(0x3d897143u), ign1));
    float dither = fractClamped(fMul(uintBitsToFloat(0x4253ee82u), ign0));

    if (alpha < dither) {
        demote;
    }

    // World position relative to camera for shadow map (0x002ac..0x00364)
    uvec4 d_s9_100 = fixVSharp(loadU4(s9, 0x0100u));
    uint sceneFlags = sLoad1(d_scene640, 0x0214u);
    uvec4 camPos = sLoad4(d_s9_100, 0x00c0u);

    float camX = uintBitsToFloat(camPos.x);
    float camY = uintBitsToFloat(camPos.y);
    float camZ = uintBitsToFloat(camPos.z);

    float relX = fSub(attr1.z, camX);
    float relY = fSub(attr1.w, camY);
    float relZ = fSub(attr2.x, camZ);

    // Cloud / height shadow factor (0x00364..0x004c0)
    float shadowFactor;
    if ((sceneFlags & 1u) == 0u) {
        uvec4 p0 = sLoad4(d_scene640, 0x0094u);
        uvec2 p1 = sLoad2(d_scene640, 0x00a4u);
        TSharpPair t_sh = loadTSharp(s8, 0x1460u);
        uvec4 s_cmp = uvec4(0x000030b6u, shadowLod, shadowFilter, 0x80000000u);
        float su = fFma(uintBitsToFloat(p0.x), relX, uintBitsToFloat(p0.w));
        float sv = fFma(uintBitsToFloat(p0.y), relY, uintBitsToFloat(p1.x));
        float sd = clamp01(fFma(uintBitsToFloat(p0.z), relZ, uintBitsToFloat(p1.y)));
        shadowFactor = rawSample(273u, toTSharp(t_sh), s_cmp, vec4(su, sv, 0.0, 0.0), vec4(0.0, 0.0, sd, 0.0), vec4(0.0), vec4(0.0), 0u).x;
    } else {
        uvec4 p0 = sLoad4(d_scene640, 0x00acu);
        uvec2 p1 = sLoad2(d_scene640, 0x00bcu);
        TSharpPair t_sh = loadTSharp(s8, 0x1440u);
        uvec4 s_lin = uvec4(0x000000b6u, shadowLod, shadowFilter, 0x80000000u);
        float su = fFma(uintBitsToFloat(p0.x), relX, uintBitsToFloat(p0.w));
        float sv = fFma(uintBitsToFloat(p0.y), relY, uintBitsToFloat(p1.x));
        float shSample = rawSample(1u, toTSharp(t_sh), s_lin, vec4(su, sv, 0.0, 0.0), vec4(0.0), vec4(0.0), vec4(0.0), 0u).x;
        uvec2 h52 = sLoad2(d_scene640, 0x01d4u);
        uint h15 = sLoad1(d_scene640, 0x01f8u);
        float sz = clamp01(fFma(uintBitsToFloat(p0.z), relZ, uintBitsToFloat(p1.y)));
        vec2 f52 = unpackHalf2x16(h52.x);
        vec2 f53 = unpackHalf2x16(h52.y);
        vec2 f15 = unpackHalf2x16(h15);
        float invRange = rcpPosInf(fFma(1.0, f53.x, -f53.y));
        float invAtten = rcpPosInf(fFma(1.0, f52.x, -f15.x));
        float dz = fFma(1.0, -f53.y, fSub(sz, shSample));
        float t = clamp01(fMul(invRange, dz));
        float e = exp2(fFma(fMul(uintBitsToFloat(0xbfb8aa3bu), t), f52.y, -0.0));
        shadowFactor = clamp01(fMul(invAtten, fFma(1.0, -f15.x, e)));
    }

    // Material maps: metal/roughness + mask (0x004c0..0x00514)
    uvec2 texIdx2 = sLoad2(d_matTab, matOff + 16u);
    TSharpPair t_mr = loadTSharp(resHeap, texIdx2.x << 5u);
    TSharpPair t_mask = loadTSharp(resHeap, texIdx.y << 5u);
    uvec4 samp_430 = loadU4(sampHeap, 0x0430u);

    vec2 mrSample = rawSample(1u, toTSharp(t_mr), samp_430, vec4(uv, 0.0, 0.0), vec4(0.0), vec4(0.0), vec4(0.0), 0u).xy;
    vec4 maskSample = rawSample(1u, toTSharp(t_mask), samp_430, vec4(uv, 0.0, 0.0), vec4(0.0), vec4(0.0), vec4(0.0), 0u);

    // Material CBV parameters (0x00514..0x00530)
    uvec2 cbvB4 = sLoad2(d_matCbv, 0x00b4u);
    float s24_w = uintBitsToFloat(cbvB4.x);
    float s25_w = uintBitsToFloat(cbvB4.y);
    float s14_bias = uintBitsToFloat(sLoad1(d_matCbv, 0x0040u));
    uvec4 cbvD4 = sLoad4(d_matCbv, 0x00d4u);
    uvec4 cbvE4 = sLoad4(d_matCbv, 0x00e4u);
    float s56_detNorm = uintBitsToFloat(cbvD4.x);
    float s57_detU = uintBitsToFloat(cbvD4.y);
    float s58_detV = uintBitsToFloat(cbvD4.z);
    float s59_detMask = uintBitsToFloat(cbvD4.w);
    float s60_detSlice = uintBitsToFloat(cbvE4.x);
    float s61_detStoch = uintBitsToFloat(cbvE4.y);
    uint s62_detRot = cbvE4.z;

    float v39 = fSub(1.0, maskSample.w);
    float v23 = clamp01(fAdd(s14_bias, clamp01(fSub(v39, s24_w))));

    // Detail map branch (0x00608..0x00864)
    float detNx = 0.0;
    float detNy = 0.0;
    float detH = 0.5;
    if (s57_detU != uintBitsToFloat(0x41c00000u) || s58_detV != uintBitsToFloat(0x41c00000u)) {
        // Optional UV rotation for detail maps (0x005a4..0x00608)
        float rotTurns = fMul(uintBitsToFloat(0x3b360b60u), uintBitsToFloat(s62_detRot));
        float cRot = cosine(rotTurns);
        float sRot = sine(rotTurns);
        float detU = (s62_detRot == 0u) ? uv.x : fFma(-sRot, uv.y, fMul(cRot, uv.x));
        float detV = (s62_detRot == 0u) ? uv.y : fFma(cRot, uv.y, fMul(sRot, uv.x));
        float detScale = attr1.y;
        float du = fMul(fMul(s57_detU, detScale), detU);
        float dv = fMul(fMul(s58_detV, detScale), detV);
        float detStrength = (s59_detMask < 0.0) ? maskSample.x : s59_detMask;
        float sliceF;
        if (!(s60_detSlice >= 0.0)) {
            uvec4 lut = sLoad4(d_matCbv, 0x0110u);
            uint idx = saturateToUint(fMul(uintBitsToFloat(0x41800000u), maskSample.y)) << 1u;
            uint b0 = bitfieldExtract(lut.x, int(idx), 2);
            uint b1 = bitfieldExtract(lut.y, int(idx), 2);
            uint b2 = bitfieldExtract(lut.z, int(idx), 2);
            sliceF = float((b2 << 4u) | (b1 << 2u) | b0);
        } else {
            sliceF = s60_detSlice;
        }
        float slice = trunc(sliceF);
        vec3 detRgb;
        if (s61_detStoch != 0.0) {
            uvec4 samp_420 = loadU4(sampHeap, 0x0420u);
            uvec4 samp_4b0 = loadU4(sampHeap, 0x04b0u);
            TSharpPair t_det = loadTSharp(resHeap, texIdx.w << 5u);
            TSharpPair t_noise = loadTSharp(s8, 0x13c0u);
            float nCoordU = fMul(uintBitsToFloat(0x3ca3d70au), du);
            float nCoordV = fMul(uintBitsToFloat(0x3ca3d70au), dv);
            float nVal = rawSample(21u, toTSharp(t_noise), samp_420, vec4(nCoordU, nCoordV, 0.0, 0.0), vec4(0.0), vec4(0.0), vec4(0.0), 0u).x;
            float duRel = fSub(du, subgroupQuadBroadcast(du, 0u));
            float dvRel = fSub(dv, subgroupQuadBroadcast(dv, 0u));
            float dux = subgroupQuadBroadcast(duRel, 1u);
            float duy = subgroupQuadBroadcast(duRel, 2u);
            float dvx = subgroupQuadBroadcast(dvRel, 1u);
            float dvy = subgroupQuadBroadcast(dvRel, 2u);
            float n8 = fMul(uintBitsToFloat(0x41000000u), nVal);
            float fl = floor(n8);
            float off0 = sine(fMul(uintBitsToFloat(0x3ef47644u), fl));
            float off1 = sine(fMul(uintBitsToFloat(0x3ef47644u), fAdd(1.0, fl)));
            vec3 sA = rawSample(53u, toTSharp(t_det), samp_4b0, vec4(fAdd(off0, du), fAdd(off0, dv), slice, 0.0), vec4(0.0), vec4(dux, dvx, 0.0, 0.0), vec4(duy, dvy, 0.0, 0.0), 0u).xyz;
            vec3 sB = rawSample(53u, toTSharp(t_det), samp_4b0, vec4(fAdd(off1, du), fAdd(off1, dv), slice, 0.0), vec4(0.0), vec4(dux, dvx, 0.0, 0.0), vec4(duy, dvy, 0.0, 0.0), 0u).xyz;
            float fr = fractClamped(n8);
            float diffSum = fSub(fSub(fSub(fAdd(fAdd(sA.x, sA.z), sA.y), sB.z), sB.x), sB.y);
            float w = clamp01(fFma(uintBitsToFloat(0xbdcccccdu), diffSum, fr));
            detRgb = vec3(
                fFma(fSub(sB.x, sA.x), w, sA.x),
                fFma(fSub(sB.y, sA.y), w, sA.y),
                fFma(fSub(sB.z, sA.z), w, sA.z)
            );
        } else {
            uvec4 samp_4b0 = loadU4(sampHeap, 0x04b0u);
            TSharpPair t_det = loadTSharp(resHeap, texIdx.w << 5u);
            detRgb = rawSample(5u, toTSharp(t_det), samp_4b0, vec4(du, dv, slice, 0.0), vec4(0.0), vec4(0.0), vec4(0.0), 0u).xyz;
        }
        detH = fFma(fAdd(-0.5, detRgb.z), detStrength, 0.5);
        float dx = fMul(fMul(detStrength, fMul(s56_detNorm, fFma(2.0, detRgb.x, -1.0))), 0.5);
        float dy = fMul(fMul(detStrength, fMul(s56_detNorm, fFma(2.0, detRgb.y, -1.0))), 0.5);
        detNx = fSub(1.0, fMul(fAdd(0.5, dx), 2.0));
        detNy = fSub(1.0, fMul(fAdd(0.5, dy), 2.0));
    }

    // Normal map + ambient occlusion map (0x00864..0x00928)
    uvec4 samp_4b0 = loadU4(sampHeap, 0x04b0u);
    uvec4 samp_420 = loadU4(sampHeap, 0x0420u);
    uvec4 d_s9_20 = fixVSharp(loadU4(s9, 0x0020u));
    TSharpPair t_norm = loadTSharp(resHeap, texIdx2.y << 5u);
    vec2 normSample = rawSample(1u, toTSharp(t_norm), samp_4b0, vec4(uv, 0.0, 0.0), vec4(0.0), vec4(0.0), vec4(0.0), 0u).xy;

    uvec4 cbvF0 = sLoad4(d_matCbv, 0x00f0u);
    float s52_detAlb = uintBitsToFloat(cbvF0.x);
    float s53_detR0 = uintBitsToFloat(cbvF0.y);
    float s54_detR1 = uintBitsToFloat(cbvF0.z);
    float s10_roughMod = uintBitsToFloat(sLoad1(d_matCbv, 0x010cu));
    float s11_normStr = uintBitsToFloat(sLoad1(d_matCbv, 0x008cu));
    uvec4 cbvC0 = sLoad4(d_matCbv, 0x00c0u);
    uvec4 cbv30 = sLoad4(d_matCbv, 0x0030u);
    float s14_noAo = uintBitsToFloat(sLoad1(d_s9_20, 0x0000u));
    uvec4 cbv20 = sLoad4(d_matCbv, 0x0020u);
    float s15_aoScale = uintBitsToFloat(sLoad1(d_scene640, 0x0218u));
    TSharpPair t_ao = loadTSharp(s8, 0x0c40u);

    uvec4 d_s9_80 = fixVSharp(loadU4(s9, 0x0080u));
    uvec4 ray0 = sLoad4(d_s9_80, 0x0010u);
    uvec4 ray1 = sLoad4(d_s9_80, 0x0020u);
    float ray2z = uintBitsToFloat(sLoad1(d_s9_80, 0x0030u));
    uvec2 invRes = sLoad2(d_s9_80, 0x004cu);
    float invW = 1.0 / gl_FragCoord.w;
    float ndcX = fAdd(-1.0, fMul(fMul(pxX, uintBitsToFloat(invRes.x)), 2.0));
    float ndcY = fSub(1.0, fMul(fMul(pxY, uintBitsToFloat(invRes.y)), 2.0));
    float v30 = fMul(fFma(uintBitsToFloat(ray0.x), ndcX, fFma(uintBitsToFloat(ray0.y), ndcY, uintBitsToFloat(ray0.z))), invW);
    float v31 = fMul(fFma(uintBitsToFloat(ray0.w), ndcX, fFma(uintBitsToFloat(ray1.x), ndcY, uintBitsToFloat(ray1.y))), invW);
    float v29 = fMul(fFma(uintBitsToFloat(ray1.z), ndcX, fFma(uintBitsToFloat(ray1.w), ndcY, ray2z)), invW);

    float rsqV = inversesqrt(fFma(v30, v30, fFma(v29, v29, fMul(v31, v31))));
    float viewX = fMul(v30, rsqV);
    float viewY = fMul(v31, rsqV);
    float viewZ = fMul(v29, rsqV);

    float aoU = fFma(s15_aoScale, fSub(v30, camX), 0.5);
    float aoV = fFma(s15_aoScale, fSub(v31, camY), 0.5);
    float aoSample = rawSample(17u, toTSharp(t_ao), samp_420, vec4(aoU, aoV, 0.0, 0.0), vec4(0.0), vec4(0.0), vec4(0.0), 0u).x;

    uint s21_aoBounds = sLoad1(d_scene640, 0x0224u);
    float s22_zBias = uintBitsToFloat(sLoad1(d_scene640, 0x00e8u));
    uint s26_aoMul = sLoad1(d_scene640, 0x01f8u);
    uvec4 cbv138 = sLoad4(d_scene6e0, 0x0138u);
    float s36_d0 = uintBitsToFloat(cbv138.x);
    float s37_d1 = uintBitsToFloat(cbv138.y);
    float s38_d2 = uintBitsToFloat(cbv138.z);
    float s39_d3 = uintBitsToFloat(cbv138.w);

    // Albedo, roughness, tint, wetness math (0x0094c..0x00c48)
    float detH2 = fMul(2.0, detH);
    float v33 = fMul(med3(0.0, 1.0, detH), 2.0);
    float v35 = fMul(2.0, maskSample.z);
    float v36 = fSub(1.0, detH);
    float v37 = fMul(fSub(1.0, maskSample.z), 2.0);
    bool b_gtHalf = (0.5 > maskSample.z);
    float v42 = fFma(-s24_w, v39, 1.0);
    float v39s = clamp01(fMul(fFma(-s24_w, v39, 0.5), 2.0));
    float v31_c = fSub(1.0, clamp01(fAdd(detH2, 0.0)));
    float v30_c = fMul(fMul(clamp01(fAdd(-1.0, detH2)), s54_detR1), 0.5);
    float v40 = fFma(-v35, detH, 1.0);
    v35 = fFma(v35, detH, -maskSample.z);
    float v41_sel = b_gtHalf ? 0.0 : 1.0;
    float v43 = clamp01(fMul(2.0, v42));
    float v45 = fMul(fMul(v39s, v39s), fFma(-2.0, v39s, uintBitsToFloat(0x40400000u)));
    v37 = fFma(-v37, v36, v40);
    float v49 = fFma(s52_detAlb, v33, fSub(1.0, s52_detAlb));
    float v44 = fFma(fMul(v43, v43), fFma(-2.0, v43, uintBitsToFloat(0x40400000u)), -v42);
    v45 = fMul(s25_w, v45);
    float v27 = clamp01(fAdd(fFma(s53_detR0, v31_c, mrSample.y), v30_c));
    v35 = fFma(v37, v41_sel, v35);
    float v38 = fFma(s10_roughMod, v35, fAdd(uintBitsToFloat(0xbefcfcfdu), maskSample.z));
    float v30_f = fFma(fAdd(uintBitsToFloat(cbv30.z), 1.0), v27, -v27);
    float v31_ao = max(uintBitsToFloat(cbv30.y), 0.0);

    float albR = fMul(v49, albedo.x);
    float albG = fMul(v49, albedo.y);
    float albB = fMul(v49, albedo.z);
    v44 = fFma(s25_w, v44, v42);
    v42 = fMul(uintBitsToFloat(cbv20.x), v42);
    float invV44 = fSub(1.0, v44);

    float tintR = fFma(attr0.x, v44, invV44);
    float tintG = fFma(attr0.y, v44, invV44);
    float tintB = fFma(attr0.z, v44, invV44);

    float linR = srgbToLinear(uintBitsToFloat(cbvC0.x));
    float linG = srgbToLinear(uintBitsToFloat(cbvC0.y));
    float linB = srgbToLinear(uintBitsToFloat(cbvC0.z));

    tintR = fFma(fSub(linR, tintR), v45, tintR);
    tintG = fFma(fSub(linG, tintG), v45, tintG);
    tintB = fFma(fSub(linB, tintB), v45, tintB);

    albR = fMul(albR, tintR);
    albG = fMul(albG, tintG);
    albB = fMul(albB, tintB);

    float lum = fFma(albR, uintBitsToFloat(0x3e59999au), fFma(albB, uintBitsToFloat(0x3d93a92au), fMul(uintBitsToFloat(0x3f372474u), albG)));
    lum = fMul(uintBitsToFloat(cbv20.y), lum);
    albG = fFma(fFma(lum, attr2.z, -albG), v42, albG);
    albR = fFma(fFma(lum, attr2.y, -albR), v42, albR);
    albB = fFma(fFma(lum, attr2.w, -albB), v42, albB);

    // Reconstruct & normalize tangent frame right where it is consumed (0x000d4..0x00194, 0x00530..0x005d8)
    float nX = float(attr4Lo.x);
    float nY = float(attr4Hi.x);
    float nZ = float(attr4Lo.y);
    float tX = float(attr4Hi.y);
    float tY = float(attr4Lo.z);
    float tZ = float(attr4Hi.z);
    float bSign = float(attr4Lo.w);
    float bX = fFma(fFma(-nY, tZ, fFma(nZ, tY, -0.0)), bSign, -0.0);
    float bY = fFma(fFma(-nZ, tX, fFma(nX, tZ, -0.0)), bSign, -0.0);
    float bZ = fFma(fFma(-nX, tY, fFma(nY, tX, -0.0)), bSign, -0.0);
    float rsqT = inversesqrt(fFma(tX, tX, fFma(tZ, tZ, fFma(tY, tY, -0.0))));
    float rsqN = inversesqrt(fFma(nX, nX, fFma(nZ, nZ, fFma(nY, nY, -0.0))));
    float tXn = fFma(rsqT, tX, -0.0);
    float tYn = fFma(rsqT, tY, -0.0);
    float tZn = fFma(rsqT, tZ, -0.0);
    float nYn = fFma(rsqN, nY, -0.0);
    float nXn = fFma(rsqN, nX, -0.0);
    float nZn = fFma(rsqN, nZ, -0.0);
    float rsqB = inversesqrt(fFma(bX, bX, fFma(bZ, bZ, fMul(bY, bY))));
    float bXn = fMul(rsqB, bX);
    float bYn = fMul(rsqB, bY);
    float bZn = fMul(rsqB, bZ);

    // Distance factor + AO bounds (0x00ae4..0x00c34)
    vec2 aoMinMax = unpackHalf2x16(s21_aoBounds);
    float v41_z = clamp01(fMul(uintBitsToFloat(0x3fc4ec4fu), fFma(1.0, nZ, -s22_zBias)));
    float v43_ao = fFma(1.0, -unpackHalf2x16(s26_aoMul).y, uintBitsToFloat(0x3f010101u));
    float v44_d = clamp01(fMul(rcpPosInf(fSub(s37_d1, s36_d0)), fSub(invW, s36_d0)));
    float v45_s = sqrt(abs(s38_d2));
    float v10_d = fSub(s39_d3, v44_d);
    float v45_k = (0.0 >= s38_d2) ? fSub(1.0, v45_s) : -(1.0 / fAdd(-1.0, v45_s));

    // Normal map blend + world normal (0x00c48..0x00d54)
    float nmX = fFma(2.0, normSample.x, -1.0);
    float nmY = fFma(2.0, normSample.y, -1.0);
    float dotN = fMul(fFma(nmX, detNx, fFma(nmY, detNy, 2.0)), 0.5);
    float rnX = fFma(dotN, nmX, -detNx);
    float rnY = fFma(dotN, nmY, -detNy);
    float rnZsq = fFma(-rnX, rnX, fFma(-rnY, rnY, 1.0));
    if (s11_normStr != 1.0) {
        rnX = fMul(s11_normStr, rnX);
        rnY = fMul(s11_normStr, rnY);
    }
    float rnZ = sqrt(max(uintBitsToFloat(0x38d1b717u), rnZsq));

    float wNx = fFma(tXn, rnX, fFma(nXn, rnZ, fMul(bXn, rnY)));
    float wNy = fFma(tYn, rnX, fFma(nYn, rnZ, fMul(bYn, rnY)));
    float wNz = fFma(tZn, rnX, fFma(nZn, rnZ, fMul(bZn, rnY)));

    float rsqWN = inversesqrt(fFma(wNx, wNx, fFma(wNz, wNz, fMul(wNy, wNy))));
    wNx = fMul(wNx, rsqWN);
    wNy = fMul(wNy, rsqWN);
    wNz = fMul(wNz, rsqWN);

    float v34 = med3(aoSample, aoMinMax.x, aoMinMax.y);
    v34 = fMul(fMul(fMul(v34, shadowFactor), v41_z), v43_ao);
    v34 = (0.0 < s14_noAo) ? 0.0 : v34;
    v34 = max(0.0, v34);

    float v47_ao = fFma(-fSub(1.0, clamp01(fMul(uintBitsToFloat(0x41200000u), v34))), v31_ao, v34);
    float ndotv = clamp01(fFma(-viewX, wNx, fFma(-viewY, wNy, -fMul(viewZ, wNz))));
    float om = fSub(1.0, ndotv);
    float om2 = fMul(om, om);
    float om4 = fMul(om2, om2);
    float fres = fMul(fMul(om4, om4), om2);

    // Distance curve (0x00d54..0x00db4)
    float distCurve;
    if (s39_d3 > v44_d) {
        distCurve = fMul(fMul(s39_d3, v44_d), 1.0 / fFma(v10_d, v45_k, v44_d));
    } else {
        float num = fMul(fSub(1.0, s39_d3), fAdd(-1.0, v44_d));
        float den = fFma(-v10_d, v45_k, fSub(uintBitsToFloat(0x3f800008u), v44_d));
        distCurve = fFma(num, 1.0 / den, 1.0);
    }
    distCurve = clamp01(fAdd(distCurve, 0.0));

    uvec2 cbv130 = sLoad2(d_scene6e0, 0x0130u);
    float s8_130 = uintBitsToFloat(cbv130.x);
    float s9_130 = uintBitsToFloat(cbv130.y);
    float s10_specAA = uintBitsToFloat(sLoad1(d_matCbv, 0x00a0u));

    v38 = fFma(uintBitsToFloat(cbv20.w), v38, uintBitsToFloat(cbv30.x));
    float v25_nv = fFma(-viewX, nX, fFma(-viewY, nY, -fFma(viewZ, nZ, -0.0)));
    bool b_ditherBit = (0.0 < alpha) && (1.0 > alpha) && (0.5 < s23_ditherEdge);

    // Mixed-quad detection for v23 / material flag 5 (0x00dfc..0x00e9c)
    float v23_h = fAdd(v23, subgroupQuadSwapHorizontal(v23));
    bool quadV23Pos = (v23_h > -subgroupQuadSwapVertical(v23_h));
    uint deadLane = helperInvocationEXT() ? 1u : 0u;
    uint deadH = deadLane + subgroupQuadSwapHorizontal(deadLane);
    uint deadV = subgroupQuadSwapVertical(deadH);
    bool fullQuad = (deadH == (0u - deadV));
    bool v23Flag = fullQuad ? quadV23Pos : (0.0 < v23);

    float v13 = fMul(fFma(fSub(s9_130, s8_130), distCurve, s8_130), v38);
    v27 = fFma(fres, v30_f, v27);

    // Specular AA normal derivatives (0x00ea0..0x00f48)
    if (0.0 < s10_specAA) {
        float s8_aa = uintBitsToFloat(sLoad1(d_scene6e0, 0x0620u));
        float dx0 = fSub(wNx, subgroupQuadBroadcast(wNx, 0u));
        float dy0 = fSub(wNy, subgroupQuadBroadcast(wNy, 0u));
        float dz0 = fSub(wNz, subgroupQuadBroadcast(wNz, 0u));
        float dnxX = subgroupQuadBroadcast(dx0, 1u);
        float dnxY = subgroupQuadBroadcast(dx0, 2u);
        float dnyX = subgroupQuadBroadcast(dy0, 1u);
        float dnyY = subgroupQuadBroadcast(dy0, 2u);
        float dnzX = subgroupQuadBroadcast(dz0, 1u);
        float dnzY = subgroupQuadBroadcast(dz0, 2u);
        float dsum = fFma(dnxY, dnxY, fFma(dnyY, dnyY, fFma(dnzY, dnzY, fFma(dnxX, dnxX, fFma(dnzX, dnzX, fMul(dnyX, dnyX))))));
        float aa = sqrt(min(uintBitsToFloat(0x3e3851ecu), fMul(fMul(fMul(s10_specAA, uintBitsToFloat(0x3e22f983u)), dsum), fAdd(s8_aa, 1.0))));
        v27 = clamp01(fAdd(aa, v27));
    }

    // Final G-buffer packing & exports (0x00f48..0x011c0)
    uvec2 s10_11_mv = sLoad2(d_s9_80, 0x0044u);
    uvec2 s12_13_6c0 = sLoad2(d_scene6e0, 0x06c0u);
    uint s8_matId = sLoad1(d_s9_20, 0x0014u);

    float invL1 = 1.0 / fAdd(fAdd(abs(wNy), abs(wNx)), abs(wNz));
    float v23_out = v23Flag ? v23 : 0.5;
    float maxAlb = max(max(albG, albB), albR);
    float v10_spec = clamp01(fFma(uintBitsToFloat(cbv30.w), uintBitsToFloat(0x3d23d70au), uintBitsToFloat(0x3d23d70au)));
    float oneMinusMetal = clamp01(fSub(1.0, mrSample.x));

    uint flagBits = (v23Flag ? 5u : 0u) | (b_ditherBit ? 64u : 0u);
    float denomNv = 1.0 / fMul(s9_130, fMul(uintBitsToFloat(0x40384a12u), max(uintBitsToFloat(0x3e31ceafu), v25_nv)));

    // Octahedral normal encode (0x00fc4..0x010d0)
    float ox = fMul(wNx, invL1);
    float oy = fMul(wNy, invL1);
    float oz = clamp01(fMul(-wNz, invL1));
    ox = fAdd((0.0 <= ox) ? oz : -oz, ox);
    oy = fAdd((0.0 <= oy) ? oz : -oz, oy);
    uint qx = saturateToUint(fFma(uintBitsToFloat(0x44fff000u), ox, uintBitsToFloat(0x44fff000u)));
    uint qy = saturateToUint(fFma(uintBitsToFloat(0x44fff000u), oy, uintBitsToFloat(0x44fff000u)));
    uint qxy = (qy << 12u) | qx;

    // Second IGN dither for mrt3 (0x00e0c..0x01064)
    float fFrame2 = float((frameIdx + 19u) & 63u);
    float ign2y = fMul(uintBitsToFloat(0x3bbf4590u), fFma(fFrame2, uintBitsToFloat(0x40b2d2d8u), pxY));
    float ign2x = fractClamped(fFma(fFma(fFrame2, uintBitsToFloat(0x40b2d2d8u), pxX), uintBitsToFloat(0x3d897143u), ign2y));
    float dither2 = fFma(uintBitsToFloat(0x3c008081u), fractClamped(fMul(uintBitsToFloat(0x4253ee82u), ign2x)), uintBitsToFloat(0xbb808081u));

    float v13_s = fMul(v13, denomNv);
    float v13_sq = uintBitsToFloat((floatBitsToUint(v13_s) & 0x80000000u) | (floatBitsToUint(sqrt(abs(v13_s))) & 0x7fffffffu));
    float v13_enc = clamp01(fFma(0.5, v13_sq, 0.5));
    float v47_cl = med3(v47_ao, -1.0, 1.0);

    // Motion vectors (0x00dd8..0x0108c)
    float invPrevW = 1.0 / attr3.z;
    float mvX = fFma(attr3.x, invPrevW, -pxX);
    float mvY = fFma(attr3.y, invPrevW, -pxY);

    // Specular / diffuse reflectance split (0x01094..0x01194)
    float s12_6c0 = uintBitsToFloat(s12_13_6c0.x);
    float s13_6c0 = uintBitsToFloat(s12_13_6c0.y);
    float v27_s = clamp01(fMul(rcpPosInf(fSub(s13_6c0, s12_6c0)), fSub(maxAlb, s12_6c0)));
    float aR = fFma(-v27_s, v10_spec, albR);
    float aG = fFma(-v27_s, v10_spec, albG);
    float aB = fFma(-v27_s, v10_spec, albB);
    float baseSpec = fFma(-v27_s, v10_spec, 1.0);
    float sR = sqrt(fSub(1.0, sqrt(fFma(-aR, mrSample.x, baseSpec))));
    float sG = sqrt(fSub(1.0, sqrt(fFma(-aG, mrSample.x, baseSpec))));
    float sB = sqrt(fSub(1.0, sqrt(fFma(-aB, mrSample.x, baseSpec))));

    float c255 = uintBitsToFloat(0x3b808081u);

    // Pack FP16 RTZ outputs matching 0x01198..0x011b8
    mrt0 = vec4(
        float(mulAddHalfRtz(oneMinusMetal, albR, -0.0)),
        float(mulAddHalfRtz(oneMinusMetal, albG, -0.0)),
        float(mulAddHalfRtz(oneMinusMetal, albB, -0.0)),
        float(mulAddHalfRtz(c255, float(flagBits), -0.0))
    );
    mrt1 = vec4(
        float(mulAddHalfRtz(1.0, -v27, 1.0)),
        float(mulAddHalfRtz(c255, float(qx & 0xffu), -0.0)),
        float(mulAddHalfRtz(c255, float((qxy >> 8u) & 0xffu), -0.0)),
        float(mulAddHalfRtz(c255, float((qxy >> 16u) & 0xffu), -0.0))
    );
    mrt2 = vec4(
        unpackHalf2x16(packHalf2x16(vec2(sR, sG))),
        unpackHalf2x16(packHalf2x16(vec2(sB, v23_out)))
    );
    mrt3 = vec4(
        float(mulAddHalfRtzClamp(1.0, v13_enc, dither2)),
        float(mulAddHalfRtzClamp(1.0, dither2, v47_cl)),
        float(mulAddHalfRtz(c255, float(s8_matId & 0xffu), -0.0)),
        float(mulAddHalfRtz(c255, float((s8_matId >> 8u) & 0xffu), -0.0))
    );
    mrt4 = vec4(
        float(mulAddHalfRtz(uintBitsToFloat(s10_11_mv.x), 0.5, mvX)),
        float(mulAddHalfRtz(uintBitsToFloat(s10_11_mv.y), 0.5, mvY)),
        0.0,
        0.0
    );
}
