#pragma once
#include "network.hpp"
#include <algorithm>
#include <cstring>
#include <deque>
#include <memory>
#include <optional>
#include <utility>

namespace rr {
using Address = uintptr_t;
using Bytes = std::vector<uint8_t>;

struct ResourceDesc {
    u32 dimension;
    u64 alignment, width;
    u32 height;
    uint16_t layers, mips;
    u32 format, samples, quality, layout, flags;
};
static_assert(sizeof(ResourceDesc) == 56);

inline VkFormat format(u32 dxgi) {
    switch (dxgi) {
    case 2:
        return VK_FORMAT_R32G32B32A32_SFLOAT;
    case 10:
        return VK_FORMAT_R16G16B16A16_SFLOAT;
    case 16:
        return VK_FORMAT_R32G32_SFLOAT;
    case 24:
        return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    case 26:
        return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    case 31:
        return VK_FORMAT_R8G8B8A8_SNORM;
    case 34:
        return VK_FORMAT_R16G16_SFLOAT;
    case 57:
        return VK_FORMAT_R16_UINT;
    case 62:
        return VK_FORMAT_R8_UINT;
    case 41:
        return VK_FORMAT_R32_SFLOAT;
    case 42:
        return VK_FORMAT_R32_UINT;
    case 54:
        return VK_FORMAT_R16_SFLOAT;
    case 61:
        return VK_FORMAT_R8_UNORM;
    default:
        throw std::runtime_error("Unexpected denoiser format: " + std::to_string(dxgi));
    }
}

inline bool isHalf(u32 dxgi) { return dxgi == 10 || dxgi == 34 || dxgi == 54; }

struct Device;
struct Resource {
    const void *methods;
    Device *owner;
    VkDevice device;
    ResourceDesc desc;
    VkDeviceMemory memory{};
    VkBuffer buffer{};
    VkImage image{};
    VkImageView view{};
    Resource *wide{};
    bool borrowed{}, seeded{};
    Bytes upload;
    static constexpr VkImageSubresourceRange color{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    Resource(const void *methods, Device *owner, VkDevice device, ResourceDesc desc)
        : methods(methods), owner(owner), device(device), desc(desc) {}
    Resource(const Resource &) = delete;
    Resource(Device *owner, const Resource &lender)
        : methods(lender.methods), owner(owner), device(lender.device), desc(lender.desc), buffer(lender.buffer),
          image(lender.image), view(lender.view), borrowed(true) {}
    ~Resource() { release(); }
    void release() {
        if (borrowed) return;
        vkDestroyImageView(device, std::exchange(view, nullptr), nullptr);
        vkDestroyImage(device, std::exchange(image, nullptr), nullptr);
        vkDestroyBuffer(device, std::exchange(buffer, nullptr), nullptr);
        vkFreeMemory(device, std::exchange(memory, nullptr), nullptr);
    }

    void allocate(const VkPhysicalDeviceMemoryProperties &types, bool staging) {
        VkMemoryRequirements req{};
        if (desc.dimension == 1) {
            if (staging) upload.resize(desc.width);
            VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            info.size = desc.width;
            info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                         VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
            check(vkCreateBuffer(device, &info, nullptr, &buffer), "create buffer");
            vkGetBufferMemoryRequirements(device, buffer, &req);
        } else {
            if (desc.dimension != 3 || desc.layers != 1 || desc.mips != 1 || desc.samples != 1 || staging)
                throw std::runtime_error("Unsupported denoiser image");
            VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
            info.imageType = VK_IMAGE_TYPE_2D;
            info.extent = {u32(desc.width), desc.height, 1};
            info.format = format(desc.format);
            info.mipLevels = info.arrayLayers = 1;
            info.samples = VK_SAMPLE_COUNT_1_BIT;
            info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            check(vkCreateImage(device, &info, nullptr, &image), "create image");
            vkGetImageMemoryRequirements(device, image, &req);
        }
        u32 index = 0;
        while (index < types.memoryTypeCount &&
               (!(req.memoryTypeBits & (1u << index)) ||
                !(types.memoryTypes[index].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)))
            ++index;
        if (index == types.memoryTypeCount) throw std::runtime_error("No device-local memory type");
        VkMemoryAllocateInfo info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, index};
        check(vkAllocateMemory(device, &info, nullptr, &memory), "allocate denoiser memory");
        if (buffer) {
            check(vkBindBufferMemory(device, buffer, memory, 0), "bind buffer");
        } else {
            check(vkBindImageMemory(device, image, memory, 0), "bind image");
            VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vi.image = image;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = format(desc.format);
            vi.subresourceRange = color;
            check(vkCreateImageView(device, &vi, nullptr, &view), "create view");
        }
    }
};

inline void barrier(VkCommandBuffer cmd) {
    constexpr auto writes = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    constexpr auto reads = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                           VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
    constexpr auto stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                            VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
    VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, writes, reads | writes};
    vkCmdPipelineBarrier(cmd, stages, stages, 0, 1, &memory, 0, nullptr, 0, nullptr);
}

// Between two passes only dispatches have run, so there is no transfer to wait for.
inline void passBarrier(VkCommandBuffer cmd) {
    constexpr auto reads = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT;
    VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
                           reads | VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                         &memory, 0, nullptr, 0, nullptr);
}

inline void uploadBarrier(VkCommandBuffer cmd, bool indirect) {
    constexpr auto writes = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    const VkAccessFlags dstAccess = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT |
                                    (indirect ? VK_ACCESS_INDIRECT_COMMAND_READ_BIT : 0);
    const VkPipelineStageFlags dstStage =
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | (indirect ? VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT : 0);
    VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, writes, dstAccess};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, dstStage, 0, 1,
                         &memory, 0, nullptr, 0, nullptr);
}

inline void update(VkCommandBuffer cmd, VkBuffer buffer, u64 offset, const uint8_t *src, u64 size) {
    while (size) {
        u64 count = std::min<u64>(size, 65536);
        vkCmdUpdateBuffer(cmd, buffer, offset, count, src);
        src += count;
        offset += count;
        size -= count;
    }
}

struct Copy {
    Resource *src, *dst;
    u64 srcOffset, dstOffset, size;
    void record(VkCommandBuffer cmd) const {
        if (dst->buffer) {
            const auto *bytes = src->upload.data() + srcOffset;
            update(cmd, dst->buffer, dstOffset, bytes, size);
            if (dst->wide) {
                const auto weights = widened(bytes);
                update(cmd, dst->wide->buffer, 0, reinterpret_cast<const uint8_t *>(weights.data()), wideBytes);
            }
        } else {
            update(cmd, src->buffer, 0, src->upload.data() + srcOffset, size);
            barrier(cmd);
            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {1, 1, 1};
            vkCmdCopyBufferToImage(cmd, src->buffer, dst->image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
        }
    }
};

struct Dispatch {
    const Pipeline *pass;
    const Network *network;
    u32 x, y, z;
    std::array<Resource *, 32> resources{};
    std::array<u64, 2> constants{};
    const Layer *layer{};
    Cells cells{};
    // Its list in `Commands` plus one, or 0 for one that runs whole.
    u32 list{};
    bool clears{};
    // Of those, one of a map that the pass before it writes no part of the edges of: the two run together.
    bool beside{};

    Resource **find(dxil_spv_resource_class space, u32 index) {
        for (const auto &b : pass->bindings)
            if (b.space == space && b.type != VK_DESCRIPTOR_TYPE_SAMPLER && index - b.index < b.count) return &resources[b.first + index - b.index];
        return nullptr;
    }
    // Runs of passes with the same number other than zero are recorded in bands. `reach` is how many rows away a pass reads.
    u32 chain{}, reach{};
};

// The network's shaders that zero the edges of a map: no other binds the maps and the constants alone.
inline bool clears(const Pipeline &pass) {
    const auto &b = pass.bindings;
    return b.size() == (pass.gated ? 3 : 2) && b[0].space == DXIL_SPV_RESOURCE_CLASS_UAV && b[0].index == 53 &&
           b[0].type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER && b[1].space == DXIL_SPV_RESOURCE_CLASS_CBV;
}

struct Commands {
    std::vector<Copy> copies;
    std::vector<Dispatch> dispatches;
    // AMD's first pass, which is part of what comes before the filter.
    std::optional<Dispatch> first;
    std::vector<Listing> lists;
    Resource *uniforms{};
    u64 begin = UINT64_MAX, end = 0;
    u32 band{}, bands = 1;

    std::array<u32, 3> groups(const Dispatch &job) const {
        if (!job.network) return {job.x, job.y, job.z};
        const auto groups = job.network->groups(uniforms->upload.data() + job.constants[0]);
        return {groups.x, groups.y, 1};
    }
    // With `counts`, the passes take their group counts from there: those with a list where it says, the others from word
    // `at`, in their order.
    void record(VkCommandBuffer cmd, PFN_vkCmdPushDescriptorSetKHR push, VkSampler sampler, VkBuffer counts, u32 at) const {
        for (const auto &copy : copies)
            copy.record(cmd);
        update(cmd, uniforms->buffer, begin, uniforms->upload.data() + begin, end - begin);
        const Dispatch *last{};
        const auto pass = [&](const Dispatch &job, auto dispatch) {
            Descriptors descriptors;
            for (u32 i = 0; i < job.pass->bindings.size(); ++i) {
                auto &b = job.pass->bindings[i];
                for (u32 at = b.first; at < b.first + b.count; ++at) {
                    auto *r = job.resources[at];
                    if (b.type == VK_DESCRIPTOR_TYPE_SAMPLER) {
                        descriptors.images[at].sampler = sampler;
                    } else if (b.type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) {
                        auto offset = job.constants[b.index];
                        descriptors.buffers[at] = {uniforms->buffer, offset,
                                                   std::min<u64>(4096, uniforms->desc.width - offset)};
                    } else if (r->buffer) {
                        descriptors.buffers[at] = {b.wide ? r->wide->buffer : r->buffer, 0, VK_WHOLE_SIZE};
                    } else {
                        descriptors.images[at] = {VK_NULL_HANDLE, r->view, VK_IMAGE_LAYOUT_GENERAL};
                    }
                }
            }
            if (!last)
                uploadBarrier(cmd, counts != VK_NULL_HANDLE);
            else if (!job.beside && (!job.clears || !last->clears || job.resources != last->resources))
                passBarrier(cmd);
            last = &job;
            descriptors.bind(cmd, push, *job.pass);
            dispatch();
        };
        const auto start = [&](const Dispatch &job, u32 word) {
            if (job.pass->gated) vkCmdPushConstants(cmd, job.pass->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(word), &word);
        };
        const auto listed = [&](const Dispatch &job, u32 turn) {
            const Listing &list = lists[job.list - 1];
            start(job, list.begin(turn));
            vkCmdDispatchIndirect(cmd, counts, (list.sizes + turn * 3) * sizeof(u32));
        };
        const auto whole = [&](const Dispatch &job) {
            const auto [x, y, z] = groups(job);
            vkCmdDispatch(cmd, x, y, z);
        };
        for (size_t i = 0; i < dispatches.size();) {
            const auto &job = dispatches[i];
            if (!job.chain) {
                pass(job, [&] {
                    if (job.list) return listed(job, 0);
                    start(job, 0);
                    counts ? vkCmdDispatchIndirect(cmd, counts, (at + i * 3) * sizeof(u32)) : whole(job);
                });
                ++i;
                continue;
            }
            // The largest maps do not fit the card's cache together. In bands, each pass finds there what the ones before
            // it wrote. It stays behind the last one by the rows the two read around a pixel, so every row is written and
            // read in the same order as without bands.
            size_t end = i;
            while (end < dispatches.size() && dispatches[end].chain == job.chain) ++end;
            for (u32 turn = 0; turn < bands; ++turn)
                for (size_t k = i; k < end; ++k) {
                    const auto &part = dispatches[k];
                    if (part.beside && turn) continue;
                    pass(part, [&] {
                        if (part.list) return listed(part, turn);
                        start(part, 0);
                        whole(part);
                    });
                }
            i = end;
        }
        passBarrier(cmd);
    }
};
}
