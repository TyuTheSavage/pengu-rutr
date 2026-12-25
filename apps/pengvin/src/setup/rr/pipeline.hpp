#pragma once
#include <vulkan/vulkan.h>
#include "dxil_spirv_c.h"
#include "gate.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace rr {
using u32 = uint32_t;
using u64 = uint64_t;

inline void check(VkResult code, const char *what) {
    if (code != VK_SUCCESS) throw std::runtime_error(std::string(what) + ": VkResult " + std::to_string(code));
}

struct Binding {
    VkDescriptorType type;
    dxil_spv_resource_class space;
    u32 index;
    u32 count{1};
    u32 first{};
    bool wide{}, mask{};
};

struct Translation {
    dxil_spv_parsed_blob blob{};
    dxil_spv_converter converter{};
    std::vector<Binding> bindings;
    static constexpr u32 cooperativeMatrix = 4456;

    u32 descriptors{};

    Translation() { dxil_spv_begin_thread_allocator_context(); }
    ~Translation() {
        if (converter) dxil_spv_converter_free(converter);
        if (blob) dxil_spv_parsed_blob_free(blob);
        dxil_spv_end_thread_allocator_context();
    }

    static void verify(dxil_spv_result result) {
        if (result != DXIL_SPV_SUCCESS) throw std::runtime_error("dxil-spirv: " + std::to_string(result));
    }

    template <class T> void option(T value) { verify(dxil_spv_converter_add_option(converter, &value.base)); }

    dxil_spv_bool bind(dxil_spv_resource_class space, const dxil_spv_d3d_binding &d, dxil_spv_vulkan_binding &v) {
        if (d.register_space || !d.range_size || d.range_size > 32 - descriptors) return false;
        v.binding = bindings.size();
        VkDescriptorType type;
        switch (d.kind) {
        case DXIL_SPV_RESOURCE_KIND_TEXTURE_2D:
            type = space == DXIL_SPV_RESOURCE_CLASS_UAV ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                        : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            break;
        case DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER:
        case DXIL_SPV_RESOURCE_KIND_RAW_BUFFER:
            v.descriptor_type = DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO;
            type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            break;
        case DXIL_SPV_RESOURCE_KIND_CONSTANT_BUFFER:
            type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            break;
        case DXIL_SPV_RESOURCE_KIND_SAMPLER:
            type = VK_DESCRIPTOR_TYPE_SAMPLER;
            break;
        default:
            return false;
        }
        bindings.push_back({type, space, d.register_index, d.range_size, descriptors});
        descriptors += d.range_size;
        return true;
    }

    std::vector<u32> compile(const void *data, size_t size, u32 &wave, bool matrices) {
        verify(dxil_spv_parse_dxil_blob(data, size, &blob));
        verify(dxil_spv_create_converter(blob, &converter));
        bindings.reserve(32);
        dxil_spv_converter_set_srv_remapper(
            converter,
            [](void *p, const dxil_spv_d3d_binding *d, dxil_spv_srv_vulkan_binding *v) {
                *v = {};
                return static_cast<Translation *>(p)->bind(DXIL_SPV_RESOURCE_CLASS_SRV, *d, v->buffer_binding);
            },
            this);
        dxil_spv_converter_set_uav_remapper(
            converter,
            [](void *p, const dxil_spv_uav_d3d_binding *d, dxil_spv_uav_vulkan_binding *v) {
                *v = {};
                return static_cast<Translation *>(p)->bind(DXIL_SPV_RESOURCE_CLASS_UAV, d->d3d_binding,
                                                           v->buffer_binding);
            },
            this);
        dxil_spv_converter_set_cbv_remapper(
            converter,
            [](void *p, const dxil_spv_d3d_binding *d, dxil_spv_cbv_vulkan_binding *v) {
                *v = {};
                return static_cast<Translation *>(p)->bind(DXIL_SPV_RESOURCE_CLASS_CBV, *d, v->vulkan.uniform_binding);
            },
            this);
        dxil_spv_converter_set_sampler_remapper(
            converter,
            [](void *p, const dxil_spv_d3d_binding *d, dxil_spv_vulkan_binding *v) {
                *v = {};
                return static_cast<Translation *>(p)->bind(DXIL_SPV_RESOURCE_CLASS_SAMPLER, *d, *v);
            },
            this);
        option(dxil_spv_option_typed_uav_read_without_format{{DXIL_SPV_OPTION_TYPED_UAV_READ_WITHOUT_FORMAT}, true});
        option(dxil_spv_option_ssbo_alignment{{DXIL_SPV_OPTION_SSBO_ALIGNMENT}, 8});
        option(dxil_spv_option_subgroup_properties{{DXIL_SPV_OPTION_SUBGROUP_PROPERTIES}, 32, 64});
        option(dxil_spv_option_compute_shader_derivatives{{DXIL_SPV_OPTION_COMPUTE_SHADER_DERIVATIVES}, false, true});
        option(dxil_spv_option_float8_support{{DXIL_SPV_OPTION_FLOAT8_SUPPORT}, matrices, false});
        option(dxil_spv_option_vulkan_memory_model{{DXIL_SPV_OPTION_VULKAN_MEMORY_MODEL}, true});
        verify(dxil_spv_converter_run(converter));
        dxil_spv_compiled_spirv result{};
        verify(dxil_spv_converter_get_compiled_spirv(converter, &result));
        verify(dxil_spv_converter_get_compute_required_wave_size(converter, &wave));
        const auto *words = static_cast<const u32 *>(result.data);
        const size_t count = result.size / sizeof(u32);
        if (!matrices)
            for (size_t at = 5; at < count; at += std::max(words[at] >> 16, 1u))
                if ((words[at] & 0xffff) == cooperativeMatrix) throw std::runtime_error("Unknown denoiser layer");
        return {words, words + count};
    }
};

struct Pipeline {
    VkDevice device;
    VkDescriptorSetLayout set{};
    VkPipelineLayout layout{};
    VkPipeline pipeline{};
    std::vector<Binding> bindings;
    bool gated{};

    explicit Pipeline(VkDevice device) : device(device) {}
    Pipeline(const Pipeline &) = delete;
    ~Pipeline() {
        vkDestroyPipeline(device, pipeline, nullptr);
        vkDestroyPipelineLayout(device, layout, nullptr);
        vkDestroyDescriptorSetLayout(device, set, nullptr);
    }

    void init(const void *code, size_t bytes, u32 wave, u32 pushBytes = 0,
              const VkSpecializationInfo *constants = nullptr) {
        std::vector<u32> gate;
        if (gated) {
            Binding mask{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, DXIL_SPV_RESOURCE_CLASS_UAV, 0};
            mask.mask = true;
            gate = Gate{}.open(static_cast<const u32 *>(code), bytes / sizeof(u32), bindings.size());
            bindings.push_back(mask);
            code = gate.data();
            bytes = gate.size() * sizeof(u32);
            pushBytes = sizeof(u32);
        }
        std::vector<VkDescriptorSetLayoutBinding> slots;
        u32 offset = 0;
        for (auto &b : bindings) {
            b.first = offset;
            slots.push_back({u32(slots.size()), b.type, b.count, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
            offset += b.count;
        }
        if (offset > 32) throw std::runtime_error("Too many denoiser descriptors");
        VkDescriptorSetLayoutCreateInfo sets{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        sets.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        sets.bindingCount = slots.size();
        sets.pBindings = slots.data();
        check(vkCreateDescriptorSetLayout(device, &sets, nullptr, &set), "descriptor layout");
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, pushBytes};
        VkPipelineLayoutCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        info.setLayoutCount = 1;
        info.pSetLayouts = &set;
        info.pushConstantRangeCount = pushBytes != 0;
        info.pPushConstantRanges = &range;
        check(vkCreatePipelineLayout(device, &info, nullptr, &layout), "pipeline layout");
        VkShaderModuleCreateInfo shader{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        shader.codeSize = bytes;
        shader.pCode = static_cast<const u32 *>(code);
        VkShaderModule module{};
        check(vkCreateShaderModule(device, &shader, nullptr, &module), "shader module");
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, wave};
        VkComputePipelineCreateInfo create{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        create.flags = VK_PIPELINE_CREATE_DISPATCH_BASE_BIT;
        create.layout = layout;
        create.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                        wave ? &subgroup : nullptr,
                        constants ? u32(VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT) : 0,
                        VK_SHADER_STAGE_COMPUTE_BIT,
                        module,
                        "main",
                        constants};
        auto status = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &create, nullptr, &pipeline);
        vkDestroyShaderModule(device, module, nullptr);
        check(status, "compute pipeline");
    }
};

struct Descriptors {
    std::array<VkWriteDescriptorSet, 32> writes{};
    std::array<VkDescriptorBufferInfo, 32> buffers{};
    std::array<VkDescriptorImageInfo, 32> images{};

    void bind(VkCommandBuffer cmd, PFN_vkCmdPushDescriptorSetKHR push, const Pipeline &pass) {
        for (u32 i = 0; i < pass.bindings.size(); ++i) {
            auto &b = pass.bindings[i];
            writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                         nullptr,
                         VK_NULL_HANDLE,
                         i,
                         0,
                         b.count,
                         b.type,
                         &images[b.first],
                         &buffers[b.first],
                         nullptr};
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass.pipeline);
        push(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pass.layout, 0, pass.bindings.size(), writes.data());
    }
};
}
