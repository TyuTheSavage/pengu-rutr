#include "buffer_format.glsl"

#ifdef REBASED
layout(set = 0, binding = 0, std140) uniform Globals {
    uint64_t base;
    uint64_t size;
} arena;
#endif

layout(buffer_reference, std430, buffer_reference_align = 1) readonly buffer Byte { uint8_t data; };
layout(buffer_reference, std430, buffer_reference_align = 1) readonly buffer Packed { u8vec4 data; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Word { uint data; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Pair { uvec2 data; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Quad { uvec4 data; };

const uint invalid = 0xffffffffu;

uint64_t address(uint64_t at, uint bytes) {
#ifdef REBASED
    return arena.base + (arena.size >= bytes && at <= arena.size - bytes ? at : 0ul);
#else
    return at;
#endif
}

vec4 flush(vec4 v) {
#ifdef SOFTWARE_FTZ
    uvec4 bits = floatBitsToUint(v);
    return uintBitsToFloat(mix(bits, bits & 0x80000000u, lessThan(bits & 0x7fffffffu, uvec4(0x00800000u))));
#else
    return v;
#endif
}

vec3 flush(vec3 v) {
    return flush(vec4(v, 0.)).xyz;
}

uvec4 table(uint slot, uint offset) {
    return Quad(address(uint64_t(root.p[slot] & ~3u) + offset, 16)).data;
}

uint64_t base(uvec4 d) {
    return packUint2x32(uvec2(d.x, d.y & 65535));
}

uint stride(uvec4 d) {
    return bitfieldExtract(d.y, 16, 14);
}

struct Span {
    uint64_t start;
    uint bytes;
};

Span scalar(uvec4 d) {
#ifndef MESH_ROWS
    uint64_t bytes = uint64_t(d.z) * max(stride(d), 1u);
    return Span(base(d) & ~3ul, uint(min(bytes, uint64_t(invalid))));
#else
    uvec2 bytes = unpackUint2x32(uint64_t(d.z) * max(stride(d), 1u));
    return Span(base(d) & ~3ul, bytes.y == 0 ? bytes.x : invalid);
#endif
}

Span scalarTable(uint slot, uint offset) {
    return scalar(table(slot, offset));
}

#ifndef MESH_ROWS
#define fixedFields scalarTable
#else
Span fixedFields(uint slot, uint offset) {
    uvec4 d = table(slot, offset);
    return Span(base(d) & ~3ul, max(d.z, d.z * stride(d)));
}
#endif

Span raw(uvec4 d) {
    return Span(base(d), d.z * max(stride(d), 1u));
}

uint shortAt(uint64_t at) {
    return uint(Byte(at).data) | (uint(Byte(at + 1).data) << 8);
}

uint packedWord(uint64_t at) {
    Packed b = Packed(at);
    return pack32(b.data);
}

uint word(Span b, uint off) {
    return (off | 3u) < b.bytes ? Word(address(b.start + off, 4)).data : 0u;
}

uint rawWord(Span b, uint off) {
    if ((off | 3u) >= b.bytes) {
        return 0;
    }
    uint64_t at = address(b.start + off, 4);
#ifndef MESH_ROWS
    return (uint(at) & 3u) == 0 ? Word(at).data : packedWord(at);
#else
    return (uint(b.start) & 3u) == 0 ? Word(at).data : packedWord(at);
#endif
}

uvec2 pair(Span b, uint off) {
    if (off + 8u <= b.bytes) {
        return Pair(address(b.start + off, 8)).data;
    }
    return uvec2(word(b, off), 0);
}

uvec2 streamPair(Span b, uint off) {
    uint64_t at = address(b.start + off, 8);
#ifndef MESH_ROWS
    if ((uint(at) & 3u) == 0) {
#else
    if ((uint(b.start) & 3u) == 0) {
#endif
        return Pair(at).data;
    }
    return uvec2(packedWord(at), packedWord(at + 4));
}

vec4 quad(uint64_t at) {
    return flush(uintBitsToFloat(Quad(address(at, 16)).data));
}

vec4 tail(Span b, uint off) {
    uvec4 v = uvec4(0);
    [[dont_unroll]] for (uint i = 0; i < 4 && off < b.bytes && b.bytes - off >= 4; ++i, off += 4) {
        v[i] = packedWord(address(b.start + off, 4));
    }
    return flush(uintBitsToFloat(v));
}

void transform(Span b, uint off, out vec4 x, out vec4 y, out vec4 z, out vec4 w) {
    if (off + 64 <= b.bytes) {
        uint64_t at = b.start + off;
        x = quad(at);
        y = quad(at + 16);
        z = quad(at + 32);
        w = quad(at + 48);
    } else {
        x = y = z = w = vec4(0.);
        [[dont_unroll]] for (uint i = 0; off < b.bytes && i < 4; ++i, off += 16) {
            vec4 v = tail(b, off);
            if (i == 0) x = v;
            if (i == 1) y = v;
            if (i == 2) z = v;
            if (i == 3) w = v;
        }
    }
}

uint recordIndex(uvec4 d, uint i) {
    return i + (((d.w >> 23) & 1u) * (gl_LocalInvocationIndex & 63u));
}

bool hasRecord(uvec4 d, uint index, uint bytes) {
#ifdef MESH_ROWS
    uint64_t at = uint64_t(index) * stride(d) + (d.x & 15u);
    if ((uint(at) & (min(bytes, 4u) - 1u)) != 0 || at + bytes > 0x7ffffff0u) {
        return false;
    }
#endif
    uint mode = (d.w >> 28) & 3u;
    if (mode < 2) {
        return index < d.z && (mode == 1 || stride(d) >= bytes);
    }
    return mode == 2 ? d.z != 0 : d.z >= bytes;
}

uvec4 channelWidths(uint f, out uint kind) {
    if (f <= 6)  { kind = f - 1;  return uvec4(8, 0, 0, 0); }
    if (f <= 13) { kind = f - 7;  return uvec4(16, 0, 0, 0); }
    if (f <= 19) { kind = f - 14; return uvec4(8, 8, 0, 0); }
    if (f <= 22) { kind = f - 16; return uvec4(32, 0, 0, 0); }
    if (f <= 29) { kind = f - 23; return uvec4(16, 16, 0, 0); }
    if (f <= 36) { kind = f - 30; return uvec4(11, 11, 10, 0); }
    if (f <= 43) { kind = f - 37; return uvec4(10, 11, 11, 0); }
    if (f <= 49) { kind = f - 44; return uvec4(2, 10, 10, 10); }
    if (f <= 55) { kind = f - 50; return uvec4(10, 10, 10, 2); }
    if (f <= 61) { kind = f - 56; return uvec4(8); }
    if (f <= 64) { kind = f - 58; return uvec4(32, 32, 0, 0); }
    if (f <= 71) { kind = f - 65; return uvec4(16); }
    if (f <= 74) { kind = f - 68; return uvec4(32, 32, 32, 0); }
    kind = f - 71;
    return uvec4(32);
}

uint channel(uint bits, uint width, uint kind) {
    if (width == 32 || kind == 4) {
        return bits;
    }
    if (kind == 6) {
        uint h = bits << (width == 16 ? 0 : 15 - width);
        if ((h & 0x7c00u) == 0x7c00u) {
            return ((h & 0x8000u) << 16) | 0x7f800000u | ((h & 1023u) << 13);
        }
        return floatBitsToUint(unpackHalf2x16(h).x);
    }
    int n = bitfieldExtract(int(bits), 0, int(width));
    if (kind == 5) {
        return uint(n);
    }
    float v = (kind & 1u) == 0 ? float(bits) : float(n);
    if (kind < 2) {
        float divisor = float((1u << (width - kind)) - 1u);
        precise float reciprocal = 1. / divisor;
        precise float q = v * reciprocal;
        precise float unit = fma(fma(-q, divisor, v), reciprocal, q);
        v = max(-1., unit);
    }
    return floatBitsToUint(v);
}

uvec4 formatted(uvec4 d, uint index) {
    uint f = bufferFormat(d.w);
    if (f == 0 || f > 77) {
        return uvec4(0);
    }
#ifdef MESH_ROWS
    if ((f >= 30 && f < 43 && f != 36) || f == 46 || f == 47) {
        return uvec4(0);
    }
#endif
    uint kind;
    uvec4 widths = channelWidths(f, kind);
    uvec4 shifts = uvec4(0, widths.x, widths.x + widths.y, widths.x + widths.y + widths.z);
    uint bytes = (shifts.w + widths.w) >> 3;
    uint one = kind == 4 || kind == 5 ? 1u : floatBitsToUint(1.);
    uvec4 v = uvec4(0);
    if (hasRecord(d, index, bytes)) {
        uint64_t at = address(base(d) + uint64_t(index) * stride(d), bytes);
        uvec4 packed = uvec4(0);
        if (bytes == 1) {
            packed.x = uint(Byte(at).data);
        } else if (bytes == 2) {
            packed.x = shortAt(at);
        } else {
            [[dont_unroll]] for (uint i = 0; i < (bytes >> 2); ++i) {
                packed[i] = packedWord(at + i * 4);
            }
        }
        v.w = one;
        [[dont_unroll]] for (uint i = 0; i < 4; ++i) {
            if (widths[i] != 0) {
                uint bits = bitfieldExtract(packed[shifts[i] >> 5], int(shifts[i] & 31u), int(widths[i]));
                v[i] = channel(bits, widths[i], kind);
            }
        }
    }
    uvec4 sel = (uvec4(d.w) >> uvec4(0, 3, 6, 9)) & 7u;
    uvec4 picked = uvec4(v[sel.x & 3], v[sel.y & 3], v[sel.z & 3], v[sel.w & 3]);
    uvec4 constants = mix(uvec4(0), uvec4(one), equal(sel, uvec4(1)));
    return mix(constants, picked, greaterThanEqual(sel, uvec4(4)));
}

bool direct(uvec4 d) {
    uint f = bufferFormat(d.w);
    uint stepBytes = stride(d);
#ifdef MESH_ROWS
    if (uint64_t(d.z) * stepBytes + (d.x & 15u) > 0x7ffffff0u) {
        return false;
    }
#endif
    return f - 75u <= 2u && (d.w & 0x20800fffu) == 0xfacu && stepBytes >= 16 && ((d.x | stepBytes) & 3u) == 0;
}

uvec4 record(uvec4 d, uint index) {
    return index < d.z ? Quad(address(base(d) + uint64_t(index) * stride(d), 16)).data : uvec4(0);
}

#ifndef MESH_ROWS
uint meshletIndex(uint mode, uint group) {
    uvec4 d = table(indexTable, (mode & 1023u) << 5);
#else
uint meshletIndex(uvec4 d, uint mode, uint group) {
#endif
    uint index = ((mode >> 6) & 0x1ffff0u) + group;
    uint f = bufferFormat(d.w);
#ifdef MESH_ROWS
    if ((d.w & 0x30000007u) == 4u && f - 20u <= 2u && stride(d) == 4u && (d.x & 3u) == 0) {
        if (index >= d.z) {
            return 0;
        }
        return Word(base(d) + (uint64_t(index) << 2)).data & 65535u;
    }
#endif
    if ((d.w & 7u) == 4 && (f == 5 || f == 11 || (f >= 20 && f <= 22))) {
        uint bytes = f == 5 ? 1u : f == 11 ? 2u : 4u;
        if (!hasRecord(d, index, bytes)) {
            return 0;
        }
        uint64_t at = address(base(d) + uint64_t(index) * stride(d), bytes);
        return bytes == 1 ? uint(Byte(at).data) : shortAt(at);
    }
    return formatted(d, index).x & 65535u;
}
