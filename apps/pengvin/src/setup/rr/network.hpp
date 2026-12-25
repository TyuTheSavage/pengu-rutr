#pragma once
#include "pipeline.hpp"
#include "block.h"
#include "grow.h"
#include "shrink.h"
#include "matrix.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace rr {
enum Kind : u32 { Block, Shrink, Grow };

struct Layer {
    u64 digest;
    Kind kind;
    u32 inputs, outputs, mixed, base, map, skip;
    bool residual;
    u32 rows;

    u32 level() const { return inputs == 16 ? 0 : inputs == 32 ? 1 : inputs == 48 ? 2 : inputs == 64 ? 3 : 4; }
};

inline constexpr Layer layers[] = {
    {0x81a472e3111691bb, Block, 16, 16, 16, 0, 62, 0, false, 8},
    {0x211ff2da13bf224b, Block, 16, 16, 16, 7424, 63, 0, true, 8},
    {0x2d00cf7e3f1b6d27, Block, 16, 16, 16, 14848, 64, 0, true, 8},
    {0xb0fe05bceabc09d8, Block, 16, 16, 16, 22272, 65, 0, true, 8},
    {0xcbf48d16c2570dc0, Shrink, 16, 32, 0, 29696, 66, 0, false, 8},
    {0xdb611de9c05874ad, Block, 32, 32, 16, 33792, 67, 0, true, 8},
    {0xf6cc3770c0459f24, Shrink, 32, 48, 0, 47360, 68, 0, false, 8},
    {0x6e016c3fe0b2a15d, Block, 48, 48, 16, 56576, 69, 0, true, 1},
    {0xd79d1cd70bfa9c45, Shrink, 48, 64, 0, 78336, 70, 0, false, 2},
    {0x9adfca10bf16fd71, Block, 64, 64, 32, 94720, 71, 0, true, 1},
    {0x22f4415cdb2860d1, Shrink, 64, 128, 0, 134656, 72, 0, false, 2},
    {0x83852f22bcee1696, Block, 128, 128, 32, 175616, 73, 0, true, 1},
    {0x6c2980a769c6868a, Block, 128, 128, 32, 276992, 74, 0, true, 1},
    {0x3426e3adc5a92125, Block, 128, 128, 32, 378368, 75, 0, true, 1},
    {0x1e412c469470fce7, Block, 128, 128, 32, 479744, 76, 0, true, 1},
    {0x797a2eea3d46abfe, Block, 128, 128, 32, 581120, 77, 73, true, 1},
    {0x96360d95bc407f2f, Grow, 128, 64, 0, 682496, 78, 0, false, 1},
    {0x39ee6035ba69eb88, Block, 64, 64, 16, 719360, 79, 71, true, 1},
    {0x46fe8f20ce3c271d, Grow, 64, 48, 0, 751360, 80, 0, false, 1},
    {0x5a4c012a5df04ab8, Block, 48, 48, 16, 766720, 81, 69, true, 1},
    {0x2ae39ea5183a9217, Grow, 48, 32, 0, 788480, 82, 0, false, 1},
    {0xd69d33b7abd9e320, Block, 32, 32, 16, 796672, 83, 67, true, 4},
    {0x6b1afe8c63d214fa, Grow, 32, 16, 0, 810240, 84, 0, false, 1},
    {0x33a03260c72e3ceb, Block, 16, 16, 16, 813312, 85, 0, true, 8},
};

inline const Layer *layer(const void *shader, size_t size) {
    u64 digest{};
    if (size < 12) return nullptr;
    std::memcpy(&digest, static_cast<const char *>(shader) + 4, sizeof(digest));
    const auto *found = std::ranges::find(layers, digest, &Layer::digest);
    return found == std::end(layers) ? nullptr : found;
}

inline constexpr u32 weightBytes = 820736, pairBytes = 2 * 3 * 16 * 16 * 2;
inline constexpr u32 wideBytes = weightBytes * 2 + std::size(layers) * pairBytes;

// The layers `matrix.comp` takes less time for than AMD's own on a card with FP8 matrices.
constexpr bool matrix(const Layer &layer) { return layer.kind == Block && layer.inputs != 32; }
constexpr bool paired(const Layer &layer) { return layer.kind == Block && layer.inputs < 48; }
constexpr u32 pairs(const Layer &layer) { return weightBytes * 2 + (&layer - layers) * pairBytes; }

struct Groups {
    u32 x, y;
};

struct Network {
    static constexpr u32 columns = 32;
    const Layer *layer{};
    u32 rows{};
    bool matrices{};

    u32 across() const { return matrices ? 16 : columns; }
    Groups groups(const uint8_t *shapes) const {
        u32 shape[2];
        std::memcpy(shape, shapes + (layer->map + 1) * 16, sizeof(shape));
        const u32 scale = layer->kind == Grow ? 2 : 1, block = 16 * scale;
        const auto over = [](u32 value, u32 step) { return (value + step - 1) / step; };
        return {over(over(shape[0], block) * block, across() * scale), over(shape[1], rows * scale)};
    }

    void init(Pipeline &pass, const Layer &source, bool matrices) {
        layer = &source;
        this->matrices = matrices;
        const u32 widest = std::max(source.inputs, source.outputs);
        const u32 lines = widest < 64 ? 2 : 1;
        const u32 parts = widest < 64 ? 1 : (source.kind == Shrink ? source.outputs : source.inputs) / 16;
        rows = matrices ? std::min(8u, 16u >> source.level()) : widest < 64 ? 4 : 1;
        const std::array<u32, 12> values{columns * rows / lines * parts, source.inputs, source.outputs, rows, lines,
                                         parts, source.base, source.map, source.mixed, source.skip, source.residual,
                                         paired(source) ? pairs(source) / 4 : 0};
        std::array<VkSpecializationMapEntry, values.size()> entries;
        for (u32 i = 0; i < entries.size(); ++i)
            entries[i] = {i, i * 4, 4};
        const VkSpecializationInfo constants{entries.size(), entries.data(), sizeof(values), values.data()};
        pass.bindings = {{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, DXIL_SPV_RESOURCE_CLASS_SRV, 45},
                         {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, DXIL_SPV_RESOURCE_CLASS_UAV, 53},
                         {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, DXIL_SPV_RESOURCE_CLASS_CBV, 0}};
        const auto build = [&](const auto &code) { pass.init(code, sizeof(code), columns, 0, &constants); };
        if (matrices) return build(matrix_spv);
        pass.bindings.push_back({VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, DXIL_SPV_RESOURCE_CLASS_SRV, 45});
        pass.bindings.back().wide = true;
        if (source.kind == Block) build(block_spv);
        else if (source.kind == Shrink) build(shrink_spv);
        else build(grow_spv);
    }
};

inline float number(uint8_t byte) {
    const int exponent = byte >> 3 & 15, mantissa = byte & 7;
    const float value = exponent ? std::ldexp(8.f + mantissa, exponent - 10) : std::ldexp(float(mantissa), -9);
    return byte & 0x80 ? -value : value;
}

inline uint16_t half(float value) {
    const u32 sign = std::signbit(value) ? 0x8000 : 0;
    const float size = std::fabs(value);
    if (size < 0x1p-14f) return sign | u32(std::nearbyint(size * 0x1p24f));
    int exponent;
    const float mantissa = std::frexp(size, &exponent);
    return sign | (((exponent + 13) << 10) + u32(std::nearbyint(mantissa * 2048)));
}

inline std::vector<uint16_t> widened(const uint8_t *weights) {
    static constexpr u32 order[] = {0, 2, 1, 3};
    std::vector<uint16_t> result(wideBytes / 2);
    for (u32 at = 0; at < weightBytes; ++at)
        result[at] = half(number(weights[at / 4 * 4 + order[at % 4]]));
    for (const auto &layer : layers) {
        if (!paired(layer)) continue;
        auto *out = &result[pairs(layer) / 2];
        const auto row = [&](u32 y, u32 at) { return number(weights[layer.base + y * 768 + at]); };
        for (const float sign : {1.f, -1.f})
            for (u32 i = 0; i < 768; ++i) {
                const u32 at = i / 4 * 4 + order[i % 4];
                *out++ = half((row(0, at) + sign * row(1, at) + row(2, at)) / 2);
            }
    }
    return result;
}
}
