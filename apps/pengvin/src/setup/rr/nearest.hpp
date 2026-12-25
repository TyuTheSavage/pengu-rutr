#pragma once
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace rr {
struct Nearest {
    enum Op : uint32_t {
        TypeVoid = 19, TypeFloat = 22, TypeVector = 23, TypeFunction = 33, Constant = 43, Function = 54, Load = 61,
        AccessChain = 65, Decorate = 71, ImageWrite = 99, FSub = 131, VectorTimesScalar = 142,
    };
    static constexpr uint32_t binding = 33, noContraction = 42, splitter = 0x46000400;

    static uint32_t head(Op op, size_t operands) { return uint32_t(operands + 1) << 16 | op; }
    template <class F> static void each(const std::vector<uint32_t> &code, F body) {
        for (size_t at = 5; at < code.size(); at += code[at] >> 16) {
            if (!(code[at] >> 16) || at + (code[at] >> 16) > code.size()) throw std::runtime_error("Malformed denoiser shader");
            body(&code[at], code[at] >> 16, code[at] & 0xffff);
        }
    }
    static bool writes(const std::vector<uint32_t> &code) {
        bool found{};
        each(code, [&](const uint32_t *, uint32_t, uint32_t op) { found |= op == ImageWrite; });
        return found;
    }

    static std::vector<uint32_t> round(const std::vector<uint32_t> &code, uint32_t halves) {
        std::unordered_set<uint32_t> types, images;
        std::unordered_map<uint32_t, uint32_t> kinds;
        std::vector<uint32_t> notes, body;
        uint32_t next = code[3], real{}, texel{}, split{};
        size_t place{};
        each(code, [&](const uint32_t *in, uint32_t count, uint32_t op) {
            if (op >= TypeVoid && op <= TypeFunction) {
                if (!place) place = body.size();
                types.insert(in[1]);
                if (op == TypeFloat && in[2] == 32) real = in[1];
                if (op == TypeVector && real && in[2] == real && in[3] == 4) texel = in[1];
            }
            if (op == Decorate && in[2] == binding && in[3] < 32 && halves >> in[3] & 1) images.insert(in[1]);
            if (op == Function && !split && texel) {
                split = next++;
                body.insert(body.end(), {head(Constant, 3), real, split, splitter});
            }
            if (split && count > 2 && types.contains(in[1])) kinds[in[2]] = in[1];
            if ((op == Load || op == AccessChain) && images.contains(in[3])) images.insert(in[2]);
            if (op != ImageWrite || !split || !images.contains(in[1]) || kinds[in[3]] != texel) {
                body.insert(body.end(), in, in + count);
                return;
            }
            const uint32_t scaled = next++, rest = next++, rounded = next++;
            body.insert(body.end(), {head(VectorTimesScalar, 4), texel, scaled, in[3], split});
            body.insert(body.end(), {head(FSub, 4), texel, rest, scaled, in[3]});
            body.insert(body.end(), {head(FSub, 4), texel, rounded, scaled, rest});
            for (const uint32_t id : {scaled, rest, rounded}) notes.insert(notes.end(), {head(Decorate, 2), id, noContraction});
            body.insert(body.end(), in, in + count);
            body[body.size() - count + 3] = rounded;
        });
        if (!place) throw std::runtime_error("Unexpected denoiser shader");
        std::vector<uint32_t> out(code.begin(), code.begin() + 5);
        out[3] = next;
        out.insert(out.end(), body.begin(), body.begin() + place);
        out.insert(out.end(), notes.begin(), notes.end());
        out.insert(out.end(), body.begin() + place, body.end());
        return out;
    }
};
}
