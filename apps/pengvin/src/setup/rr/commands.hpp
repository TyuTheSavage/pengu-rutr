#pragma once
#include "dx12.hpp"

namespace rr {
inline void WIN dispatch(List *list, u32 x, u32 y, u32 z) {
    auto &device = *list->device;
    auto &commands = list->commands;
    auto *pass = list->pass;
    if (!device.error.empty()) return;
    if (!pass || !list->root || !x || !y || !z) {
        device.error = "Incomplete compute pass";
        return;
    }
    Dispatch job{pass, list->network, x, y, z};
    job.layer = list->layer;
    job.clears = device.matrices && clears(*pass);
    for (u32 i = 0; i < pass->bindings.size(); ++i) {
        auto &binding = pass->bindings[i];
        auto slot = binding.index;
        if (binding.space == DXIL_SPV_RESOURCE_CLASS_SAMPLER) continue;
        if (binding.mask) {
            job.resources[binding.first] = device.mask;
            continue;
        }
        if (binding.space == DXIL_SPV_RESOURCE_CLASS_CBV) {
            if (binding.count != 1 || slot >= 2 || !list->constants[slot]) {
                device.error = "Missing root constant buffer";
                return;
            }
            auto address = list->constants[slot];
            Resource *buffer = commands.uniforms;
            if (!buffer) {
                for (auto &r : device.resources) {
                    if (address - Address(r.upload.data()) < r.upload.size()) {
                        buffer = commands.uniforms = &r;
                        break;
                    }
                }
            }
            if (!buffer || address - Address(buffer->upload.data()) >= buffer->upload.size()) {
                device.error = "Unknown constant buffer allocation";
                return;
            }
            u64 offset = address - Address(buffer->upload.data());
            if (offset % 256 || buffer->desc.width % 4) {
                device.error = "Misaligned constant buffer";
                return;
            }
            commands.begin = std::min(commands.begin, offset);
            commands.end = std::max(commands.end, std::min<u64>(offset + 4096, buffer->desc.width));
            job.constants[slot] = offset;
        } else {
            u32 table = binding.space == DXIL_SPV_RESOURCE_CLASS_UAV ? 0 : 1;
            auto *given = list->held ? list->held->find(binding.space, slot) : nullptr;
            // The slots mean the same to every pass.
            if (!given && list->state->step && commands.first) given = commands.first->find(binding.space, slot);
            if (given) {
                std::copy_n(given, binding.count, &job.resources[binding.first]);
                continue;
            }
            auto count = list->root->counts[table];
            if (slot >= count || binding.count > count - slot || !device.contains(list->tables[table], slot + binding.count)) {
                device.error = "Invalid denoiser binding range";
                return;
            }
            for (u32 j = 0; j < binding.count; ++j) {
                auto *r = list->tables[table][slot + j];
                if (!r || bool(r->buffer) != (binding.type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) ||
                    (binding.wide && !r->wide)) {
                    device.error = "Missing denoiser resource";
                    return;
                }
                job.resources[binding.first + j] = r;
            }
        }
    }
    if (list->state->step && !list->state->step->code) {
        (commands.dispatches.empty() ? commands.first : list->held) = job;
        return;
    }
    list->held.reset();
    device.create([&] {
        if (!list->state->code.empty()) {
            list->state->finish(job.resources);
            if (pass->gated) job.resources[pass->bindings.back().first] = device.mask;
        }
        commands.dispatches.push_back(job);
    });
}

inline Methods listMethods() {
    Methods m;
    m.set(14, dispatch);
    m.set(15, [] WIN(List *l, Resource *dst, u64 to, Resource *src, u64 from, u64 bytes) {
        if (!dst || !src || !dst->buffer || to > dst->desc.width || bytes > dst->desc.width - to || from > src->upload.size() ||
            bytes > src->upload.size() - from || (bytes | from | to) % 4) {
            l->device->error = "Unsupported buffer copy";
            return;
        }
        l->device->create([&] {
            if (!l->device->matrices) {
                if (dst->wide || to || bytes < weightBytes) throw std::runtime_error("Unexpected denoiser weights");
                ResourceDesc wide = dst->desc;
                wide.width = wideBytes;
                dst->wide = l->device->allocate(wide);
            }
            l->commands.copies.push_back({src, dst, from, to, bytes});
        });
    });
    m.set(16, [] WIN(List *l, const Location *dst, u32, u32, u32, const Location *src, const void *) {
        if (!dst || !src || !dst->resource || !src->resource) {
            l->device->error = "Missing texture copy resource";
            return;
        }
        auto &d = dst->resource->desc;
        if (!dst->resource->image || !src->resource->buffer || d.width != 1 || d.height != 1 || d.format != 10 || src->resource->upload.size() < 8 ||
            src->footprint.offset) {
            l->device->error = "Unsupported initial texture";
            return;
        }
        l->device->create([&] {
            dst->resource->seeded = true;
            l->commands.copies.push_back({src->resource, dst->resource, 0, 0, 8});
        });
    });
    m.set(25, [] WIN(List *l, State *p) {
        l->state = p;
        l->pass = p ? &p->pipeline : nullptr;
        l->network = p && p->network.layer ? &p->network : nullptr;
        l->layer = p ? p->layer : nullptr;
    });
    m.set(26, [] WIN(List *, u32, const void *) {});
    m.set(28, [] WIN(List *, u32, const void *) {});
    m.set(29, [] WIN(List *l, Root *root) {
        l->root = root;
        l->tables[0] = l->tables[1] = nullptr;
        l->constants[0] = l->constants[1] = 0;
    });
    m.set(31, [] WIN(List *l, u32 index, Resource **table) {
        if (index < 2) l->tables[index] = table;
    });
    m.set(37, [] WIN(List *l, u32 index, u64 address) {
        if (!l->root) return;
        u32 slot = index - l->root->tables;
        if (slot < 2) l->constants[slot] = address;
    });
    return m;
}

inline Device::Device(VkPhysicalDevice gpu, VkDevice vk, bool matrices, bool sparse, std::shared_ptr<Pool> pool)
    : vk(vk), matrices(matrices), pool(std::move(pool)), sparse(sparse), list{nullptr, this} {
    static const Methods deviceTable = deviceMethods();
    static const Methods commands = listMethods();
    methods = &deviceTable;
    list.methods = &commands;
    vkGetPhysicalDeviceMemoryProperties(gpu, &memory);
    push = reinterpret_cast<PFN_vkCmdPushDescriptorSetKHR>(vkGetDeviceProcAddr(vk, "vkCmdPushDescriptorSetKHR"));
    if (!push) throw std::runtime_error("No push descriptors");
    VkSamplerCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    info.magFilter = info.minFilter = VK_FILTER_LINEAR;
    info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    info.addressModeU = info.addressModeV = info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    info.maxLod = VK_LOD_CLAMP_NONE;
    check(vkCreateSampler(vk, &info, nullptr, &sampler), "create sampler");
}
}
