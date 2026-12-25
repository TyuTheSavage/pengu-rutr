#pragma once
#include "network.hpp"
#include "blend.h"
#include "blur.h"
#include "encode.h"
#include "last.h"
#include "soften.h"
#include "tiles.h"

namespace rr {
// A step of AMD's filter around the network that a shader of ours does instead. One without code leaves its images to
// the next one that has some.
struct Step {
    u64 digest;
    const u32 *code;
    size_t bytes;
    std::vector<Binding> bindings;
    u32 width{};

    void init(Pipeline &pass) const {
        pass.bindings = bindings;
        const VkSpecializationMapEntry entry{0, 0, sizeof(width)};
        const VkSpecializationInfo constants{1, &entry, sizeof(width), &width};
        if (code) return pass.init(code, bytes, 0, 0, &constants);
        u32 first = 0;
        for (auto &b : pass.bindings) b.first = std::exchange(first, first + b.count);
    }
};

inline const Step *step(const void *shader, size_t size) {
    static constexpr auto image = [](u32 index, u32 count = 1) { return Binding{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, DXIL_SPV_RESOURCE_CLASS_UAV, index, count}; };
    static constexpr auto texture = [](u32 index) { return Binding{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, DXIL_SPV_RESOURCE_CLASS_SRV, index}; };
    static constexpr auto buffer = [](u32 index) { return Binding{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, DXIL_SPV_RESOURCE_CLASS_UAV, index}; };
    static constexpr auto constants = [](u32 index) { return Binding{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, DXIL_SPV_RESOURCE_CLASS_CBV, index}; };
    static constexpr Binding smoothed{VK_DESCRIPTOR_TYPE_SAMPLER, DXIL_SPV_RESOURCE_CLASS_SAMPLER, 0};
    static const auto blur = [](u64 digest, u32 width) {
        return Step{digest, blur_spv, sizeof(blur_spv), {texture(7), texture(8), texture(34), texture(36), image(8, 8), buffer(43), buffer(53), constants(0), smoothed}, width};
    };
    static const Step steps[] = {
        {0x920ed04ac2dbf711, nullptr, 0, {image(27), image(28), image(29), image(32), buffer(43), image(49), texture(0), constants(0)}},
        {0xa38740f3e92c77c1, tiles_spv, sizeof(tiles_spv), {image(49), image(26), image(37), image(39), image(40), constants(0), constants(1)}},
        {0xc0a98ff1fa898897, encode_spv, sizeof(encode_spv),
         {texture(7), texture(8), texture(9), texture(10), texture(30), texture(31), texture(32), texture(33), texture(39), texture(46), texture(47), texture(48),
          texture(49), texture(0), image(8, 8), image(50), buffer(43), buffer(53), constants(0), smoothed}},
        {0xf2a4e811f55b8b4b, nullptr, 0, {image(30), image(46, 2)}},
        {0xf871d53fb8b8b71c, blend_spv, sizeof(blend_spv),
         {image(30), image(46, 2), texture(0), texture(51), image(8, 8), image(31), buffer(43), buffer(53), constants(0)}},
        {0xd763d6560510a69e, soften_spv, sizeof(soften_spv),
         {texture(7), texture(8), texture(34), texture(36), texture(51), image(8, 8), buffer(43), buffer(53), constants(0), smoothed}},
        blur(0x93a108240f467a4f, 2),
        blur(0x40f260fa63a67e7e, 4),
        blur(0x9be9f5139f48a495, 8),
        {0xed62a71a343196dc, last_spv, sizeof(last_spv),
         {texture(7), texture(8), texture(34), texture(35), texture(36), texture(51), image(8, 8), buffer(43), buffer(53), constants(0), smoothed}},
    };
    u64 digest{};
    if (size < 12) return nullptr;
    std::memcpy(&digest, static_cast<const char *>(shader) + 4, sizeof(digest));
    const auto *found = std::ranges::find(steps, digest, &Step::digest);
    return found == std::end(steps) ? nullptr : found;
}
}
