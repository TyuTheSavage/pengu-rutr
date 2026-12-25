layout(set = 0, binding = 0, std140) uniform Globals {
    uint64_t arena;
    uint64_t size;
} globals;

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer DescMem {
    uvec4 q[];
};
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ReadWords {
    uint w[];
};
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ReadVec2 {
    uvec2 v;
};
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer ReadVec4 {
    uvec4 v;
};

spirv_instruction(set = "GLSL.std.450", id = 81) float nclamp(float x, float lo, float hi);

#define TSharp uvec4

uint64_t title_va(uint64_t addr, uint64_t bytes) {
    uint64_t ok = (globals.size >= bytes && addr <= globals.size - bytes) ? addr : 0ul;
    return globals.arena + ok;
}

bool va_in_arena(uint64_t addr, uint64_t bytes) {
    return globals.size >= bytes && addr <= globals.size - bytes;
}

uvec4 loadDesc(uint base, uint off) {
    uint64_t addr = uint64_t(base & ~3u) + uint64_t(off);
    return DescMem(title_va(addr, 16ul)).q[0];
}

TSharp loadTSharp(uint base, uint off) {
    uvec4 h = loadDesc(base, off);
    if ((h.x & 0x40u) != 0u) return uvec4(h.x, 0u, h.y & 0x3fffu, 0u);
    return uvec4(h.x, h.y & 0x3fffffffu, 0u, 0u);
}

uvec4 rawBuffer(uvec4 d) {
    uint stride = max(bitfieldExtract(d.y, 16, 14), 1u);
    return uvec4(d.x, d.y & 0xffffu, d.z * stride, 0u);
}

uint bufSizeBytes(uvec4 d) {
    uint stride = bitfieldExtract(d.y, 16, 14);
    return stride > 1u ? d.z * stride : d.z;
}

uint loadWordSafe(uint64_t addr) {
    if ((addr & 3ul) == 0ul) {
        return ReadWords(title_va(addr, 4ul)).w[0];
    }
    uint64_t aligned = addr & ~3ul;
    uint shift = uint(addr & 3ul) << 3u;
    uint w0 = ReadWords(title_va(aligned, 4ul)).w[0];
    uint w1 = ReadWords(title_va(aligned + 4ul, 4ul)).w[0];
    return (w0 >> shift) | (w1 << (32u - shift));
}

uint rawBufLoad1(uint f, uvec4 d, uint vo, uint so, uint ix, uint b) {
    uint sizeBytes = bufSizeBytes(d);
    uint off = vo + so;
    if (sizeBytes < 4u || off > sizeBytes - 4u) return 0u;
    uint64_t base = uint64_t(d.x) | (uint64_t(d.y & 0xffffu) << 32);
    return loadWordSafe(base + uint64_t(off));
}

uvec2 rawBufLoad2(uint f, uvec4 d, uint vo, uint so, uint ix, uint b) {
    uint sizeBytes = bufSizeBytes(d);
    uint off = vo + so;
    uint64_t base = uint64_t(d.x) | (uint64_t(d.y & 0xffffu) << 32);
    uint64_t addr = base + uint64_t(off);
    if (sizeBytes >= 8u && off <= sizeBytes - 8u && (addr & 3ul) == 0ul) {
        return ReadVec2(title_va(addr, 8ul)).v;
    }
    uint w0 = (sizeBytes >= 4u && off <= sizeBytes - 4u) ? loadWordSafe(addr) : 0u;
    uint w1 = (sizeBytes >= 4u && off <= 0xfffffffbu && off + 4u <= sizeBytes - 4u) ? loadWordSafe(addr + 4ul) : 0u;
    return uvec2(w0, w1);
}

uvec3 rawBufLoad3(uint f, uvec4 d, uint vo, uint so, uint ix, uint b) {
    uint sizeBytes = bufSizeBytes(d);
    uint off = vo + so;
    uint64_t base = uint64_t(d.x) | (uint64_t(d.y & 0xffffu) << 32);
    uint64_t addr = base + uint64_t(off);
    if (sizeBytes >= 12u && off <= sizeBytes - 12u && (addr & 3ul) == 0ul) {
        uint64_t a = title_va(addr, 12ul);
        uvec2 lo = ReadVec2(a).v;
        uint hi = ReadWords(a + 8ul).w[0];
        return uvec3(lo, hi);
    }
    uint w0 = (sizeBytes >= 4u && off <= sizeBytes - 4u) ? loadWordSafe(addr) : 0u;
    uint w1 = (sizeBytes >= 4u && off <= 0xfffffffbu && off + 4u <= sizeBytes - 4u) ? loadWordSafe(addr + 4ul) : 0u;
    uint w2 = (sizeBytes >= 4u && off <= 0xfffffff7u && off + 8u <= sizeBytes - 4u) ? loadWordSafe(addr + 8ul) : 0u;
    return uvec3(w0, w1, w2);
}

uvec4 rawBufLoad4(uint f, uvec4 d, uint vo, uint so, uint ix, uint b) {
    uint sizeBytes = bufSizeBytes(d);
    uint off = vo + so;
    uint64_t base = uint64_t(d.x) | (uint64_t(d.y & 0xffffu) << 32);
    uint64_t addr = base + uint64_t(off);
    if (sizeBytes >= 16u && off <= sizeBytes - 16u && (addr & 3ul) == 0ul) {
        return ReadVec4(title_va(addr, 16ul)).v;
    }
    uint w0 = (sizeBytes >= 4u && off <= sizeBytes - 4u) ? loadWordSafe(addr) : 0u;
    uint w1 = (sizeBytes >= 4u && off <= 0xfffffffbu && off + 4u <= sizeBytes - 4u) ? loadWordSafe(addr + 4ul) : 0u;
    uint w2 = (sizeBytes >= 4u && off <= 0xfffffff7u && off + 8u <= sizeBytes - 4u) ? loadWordSafe(addr + 8ul) : 0u;
    uint w3 = (sizeBytes >= 4u && off <= 0xfffffff3u && off + 12u <= sizeBytes - 4u) ? loadWordSafe(addr + 12ul) : 0u;
    return uvec4(w0, w1, w2, w3);
}

uint cbvLoad1(uvec4 d, uint off) {
    uint sizeBytes = bufSizeBytes(d);
    if (sizeBytes < 4u || off > sizeBytes - 4u) return 0u;
    uint64_t base = uint64_t(d.x) | (uint64_t(d.y & 0xffffu) << 32);
    return ReadWords(title_va((base + uint64_t(off)) & ~3ul, 4ul)).w[0];
}

uvec2 cbvLoad2(uvec4 d, uint off) {
    uint sizeBytes = bufSizeBytes(d);
    uint64_t base = uint64_t(d.x) | (uint64_t(d.y & 0xffffu) << 32);
    uint64_t addr = (base + uint64_t(off)) & ~3ul;
    if (sizeBytes >= 8u && off <= sizeBytes - 8u) {
        return ReadVec2(title_va(addr, 8ul)).v;
    }
    uint w0 = (sizeBytes >= 4u && off <= sizeBytes - 4u) ? ReadWords(title_va(addr, 4ul)).w[0] : 0u;
    uint w1 = (sizeBytes >= 4u && off <= 0xfffffffbu && off + 4u <= sizeBytes - 4u) ? ReadWords(title_va(addr + 4ul, 4ul)).w[0] : 0u;
    return uvec2(w0, w1);
}

uvec4 cbvLoad4(uvec4 d, uint off) {
    uint sizeBytes = bufSizeBytes(d);
    uint64_t base = uint64_t(d.x) | (uint64_t(d.y & 0xffffu) << 32);
    uint64_t addr = (base + uint64_t(off)) & ~3ul;
    if (sizeBytes >= 16u && off <= sizeBytes - 16u) {
        return ReadVec4(title_va(addr, 16ul)).v;
    }
    uvec2 lo = cbvLoad2(d, off);
    uvec2 hi = (off <= 0xfffffff7u) ? cbvLoad2(d, off + 8u) : uvec2(0u);
    return uvec4(lo, hi);
}

uint gfx10FmtEntry(uint fmt) {
    uint w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u, nfmt = 0u, cnt = 0u;
    if (fmt >= 1u && fmt <= 6u) {
        w0 = 8u; nfmt = fmt - 1u; cnt = 1u;
    } else if (fmt >= 7u && fmt <= 13u) {
        w0 = 16u; nfmt = fmt - 7u; cnt = 1u;
    } else if (fmt >= 14u && fmt <= 19u) {
        w0 = 8u; w1 = 8u; nfmt = fmt - 14u; cnt = 2u;
    } else if (fmt >= 20u && fmt <= 22u) {
        w0 = 32u; nfmt = fmt - 20u + 4u; cnt = 1u;
    } else if (fmt >= 23u && fmt <= 29u) {
        w0 = 16u; w1 = 16u; nfmt = fmt - 23u; cnt = 2u;
    } else if (fmt >= 30u && fmt <= 36u) {
        w0 = 11u; w1 = 11u; w2 = 10u; nfmt = fmt - 30u; cnt = 3u;
    } else if (fmt >= 37u && fmt <= 43u) {
        w0 = 10u; w1 = 11u; w2 = 11u; nfmt = fmt - 37u; cnt = 3u;
    } else if (fmt >= 44u && fmt <= 49u) {
        w0 = 2u; w1 = 10u; w2 = 10u; w3 = 10u; nfmt = fmt - 44u; cnt = 4u;
    } else if (fmt >= 50u && fmt <= 55u) {
        w0 = 10u; w1 = 10u; w2 = 10u; w3 = 2u; nfmt = fmt - 50u; cnt = 4u;
    } else if (fmt >= 56u && fmt <= 61u) {
        w0 = 8u; w1 = 8u; w2 = 8u; w3 = 8u; nfmt = fmt - 56u; cnt = 4u;
    } else if (fmt >= 62u && fmt <= 64u) {
        w0 = 32u; w1 = 32u; nfmt = fmt - 62u + 4u; cnt = 2u;
    } else if (fmt >= 65u && fmt <= 71u) {
        w0 = 16u; w1 = 16u; w2 = 16u; w3 = 16u; nfmt = fmt - 65u; cnt = 4u;
    } else if (fmt >= 72u && fmt <= 74u) {
        w0 = 32u; w1 = 32u; w2 = 32u; nfmt = fmt - 72u + 4u; cnt = 3u;
    } else if (fmt >= 75u && fmt <= 77u) {
        w0 = 32u; w1 = 32u; w2 = 32u; w3 = 32u; nfmt = fmt - 75u + 4u; cnt = 4u;
    } else {
        return 0u;
    }
    return w0 | (w1 << 6) | (w2 << 12) | (w3 << 18) | (nfmt << 24) | (cnt << 28);
}

float normDivide(float value, float denom, float inv) {
    precise float q = value * inv;
    precise float r = fma(-q, denom, value);
    return fma(r, inv, q);
}

uint widenHalfBits(uint halfBits) {
    uint widened = floatBitsToUint(unpackHalf2x16(halfBits).x);
    if ((halfBits & 0x7c00u) == 0x7c00u) {
        return ((halfBits & 0x8000u) << 16) | 0x7f800000u | ((halfBits & 0x03ffu) << 13);
    }
    return widened;
}

uint decodeFmtChan(uint word, uint at, uint w, uint nfmt) {
    if (nfmt == 4u) return bitfieldExtract(word, int(at), int(w));
    if (nfmt == 5u) return uint(bitfieldExtract(int(word), int(at), int(w)));
    if (nfmt == 0u || nfmt == 2u) {
        float f = float(bitfieldExtract(word, int(at), int(w)));
        if (nfmt == 0u) {
            float denom = float((1u << w) - 1u);
            float inv = (w == 2u) ? (1.0 / 3.0)
                      : (w == 8u) ? (1.0 / 255.0)
                      : (w == 10u) ? (1.0 / 1023.0)
                      : (w == 11u) ? (1.0 / 2047.0)
                      : (1.0 / 65535.0);
            f = normDivide(f, denom, inv);
        }
        return floatBitsToUint(f);
    }
    if (nfmt == 1u || nfmt == 3u) {
        float f = float(bitfieldExtract(int(word), int(at), int(w)));
        if (nfmt == 1u) {
            float denom = float((1u << (w - 1u)) - 1u);
            float inv = (w == 2u) ? 1.0
                      : (w == 8u) ? (1.0 / 127.0)
                      : (w == 10u) ? (1.0 / 511.0)
                      : (w == 11u) ? (1.0 / 1023.0)
                      : (1.0 / 32767.0);
            f = max(normDivide(f, denom, inv), -1.0);
        }
        return floatBitsToUint(f);
    }
    uint u = bitfieldExtract(word, int(at), int(w));
    if (w == 32u) return u;
    uint halfBits = (w == 11u) ? (u << 4) : (w == 10u ? (u << 5) : u);
    return widenHalfBits(halfBits);
}

uvec2 fmtOutside(uint sx, uint sy, uint oneBits) {
    return uvec2(sx == 1u ? oneBits : 0u, sy == 1u ? oneBits : 0u);
}

uint selectChan(uint sel, uvec4 raw, uint oneBits) {
    if (sel == 0u) return 0u;
    if (sel == 1u) return oneBits;
    if (sel == 4u) return raw.x;
    if (sel == 5u) return raw.y;
    if (sel == 6u) return raw.z;
    if (sel == 7u) return raw.w;
    return 0u;
}

uint decodeSelected(uint sel, uvec4 raw, uint w0, uint w1, uint w2, uint w3, uint nfmt, uint cnt, uint oneBits) {
    if (sel == 0u) return 0u;
    if (sel == 1u) return oneBits;
    if (sel < 4u) return 0u;
    uint ci = sel - 4u;
    if (ci >= cnt) return ci == 3u ? oneBits : 0u;
    uint w = (ci == 0u) ? w0 : ((ci == 1u) ? w1 : ((ci == 2u) ? w2 : w3));
    uint bitOff = (ci == 0u) ? 0u : ((ci == 1u) ? w0 : ((ci == 2u) ? (w0 + w1) : (w0 + w1 + w2)));
    uint wi = bitOff >> 5;
    uint word = (wi == 0u) ? raw.x : ((wi == 1u) ? raw.y : ((wi == 2u) ? raw.z : raw.w));
    return decodeFmtChan(word, bitOff & 31u, w, nfmt);
}

uvec2 fmtLoadCommon(uvec4 d, uint idx) {
    uint fmt = bitfieldExtract(d.w, 12, 7);
    uint stride = bitfieldExtract(d.y, 16, 14);
    uint mode = bitfieldExtract(d.w, 28, 2);
    uint effIdx = idx + bitfieldExtract(d.w, 23, 1) * gl_SubgroupInvocationID;
    uint sx = d.w & 7u;
    uint sy = (d.w >> 3) & 7u;

    if (fmt == 20u || fmt == 21u || fmt == 22u || fmt == 27u || fmt == 28u) {
        uint oneBits = (fmt == 22u) ? 0x3f800000u : 1u;
        uint needed = (mode == 1u || mode == 2u) ? 1u : 4u;
        bool enabled = (mode == 0u ? stride : d.z) >= needed;
        if (!enabled || (mode < 2u && effIdx >= d.z)) return fmtOutside(sx, sy, oneBits);
        uint64_t base = uint64_t(d.x) | (uint64_t(d.y & 0xffffu) << 32);
        uint64_t addr = base + uint64_t(effIdx) * uint64_t(stride);
        if ((addr & 3ul) != 0ul || !va_in_arena(addr, 4ul)) return fmtOutside(sx, sy, oneBits);
        uint word = ReadWords(globals.arena + addr).w[0];
        uvec4 ch = uvec4(word, 0u, 0u, oneBits);
        if (fmt == 27u) {
            ch = uvec4(word & 0xffffu, word >> 16u, 0u, 1u);
        } else if (fmt == 28u) {
            ch = uvec4(
                uint(bitfieldExtract(int(word), 0, 16)),
                uint(bitfieldExtract(int(word), 16, 16)),
                0u,
                1u
            );
        }
        return uvec2(selectChan(sx, ch, oneBits), selectChan(sy, ch, oneBits));
    }

    uint entry = gfx10FmtEntry(fmt);
    if (entry == 0u) return fmtOutside(sx, sy, 0x3f800000u);
    uint w0 = entry & 63u;
    uint w1 = (entry >> 6) & 63u;
    uint w2 = (entry >> 12) & 63u;
    uint w3 = (entry >> 18) & 63u;
    uint nfmt = (entry >> 24) & 7u;
    uint cnt = (entry >> 28) & 7u;
    uint oneBits = (nfmt == 4u || nfmt == 5u) ? 1u : 0x3f800000u;
    uint elemBytes = (w0 + w1 + w2 + w3) >> 3;
    uint alignMask = min(elemBytes, 4u) - 1u;
    uint needed = (mode == 1u || mode == 2u) ? 1u : elemBytes;
    bool enabled = (mode == 0u ? stride : d.z) >= needed;
    if (!enabled || (mode < 2u && effIdx >= d.z)) return fmtOutside(sx, sy, oneBits);

    uint64_t base = uint64_t(d.x) | (uint64_t(d.y & 0xffffu) << 32);
    uint64_t addr = base + uint64_t(effIdx) * uint64_t(stride);
    if ((addr & uint64_t(alignMask)) != 0ul || !va_in_arena(addr, uint64_t(elemBytes))) {
        return fmtOutside(sx, sy, oneBits);
    }

    uvec4 raw = uvec4(0u);
    if (elemBytes == 1u) {
        uint word = ReadWords(title_va(addr & ~3ul, 4ul)).w[0];
        raw.x = (word >> (uint(addr & 3ul) << 3u)) & 0xffu;
    } else if (elemBytes == 2u) {
        uint word = ReadWords(title_va(addr & ~3ul, 4ul)).w[0];
        raw.x = (word >> (uint(addr & 2ul) << 3u)) & 0xffffu;
    } else if (elemBytes == 4u) {
        raw.x = ReadWords(globals.arena + addr).w[0];
    } else if (elemBytes == 8u) {
        raw.xy = ReadVec2(globals.arena + addr).v;
    } else if (elemBytes == 12u) {
        raw.xy = ReadVec2(globals.arena + addr).v;
        raw.z = ReadWords(globals.arena + addr + 8ul).w[0];
    } else if (elemBytes == 16u) {
        raw = ReadVec4(globals.arena + addr).v;
    }

    return uvec2(
        decodeSelected(sx, raw, w0, w1, w2, w3, nfmt, cnt, oneBits),
        decodeSelected(sy, raw, w0, w1, w2, w3, nfmt, cnt, oneBits)
    );
}

uint fmtLoad1(uvec4 d, uint idx) { return fmtLoadCommon(d, idx).x; }
uvec2 fmtLoad2(uvec4 d, uint idx) { return fmtLoadCommon(d, idx); }
