#include "game_internal.h"
#include "unpack.h"
#include <array>

class Guides {
    using Plane = d4r::game_detail::Plane;
    VkDevice device;
    uint32_t width, height;
    std::array<Plane, 3> images;
    VkDescriptorSetLayout set{};
    VkPipelineLayout layout{};
    VkPipeline pipeline{};
    VkShaderModule shader{};
    VkSampler sampler{};
    PFN_vkCmdPushDescriptorSetKHR push{};
    bool initialized = false;

    void destroy() {
        vkDestroyPipeline(device, pipeline, nullptr);
        vkDestroyPipelineLayout(device, layout, nullptr);
        vkDestroyDescriptorSetLayout(device, set, nullptr);
        vkDestroyShaderModule(device, shader, nullptr);
        vkDestroySampler(device, sampler, nullptr);
    }

    void allocate(VkPhysicalDevice gpu, Plane &p) {
        using namespace d4r::game_detail;
        p.device = device;
        VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        image.imageType = VK_IMAGE_TYPE_2D;
        image.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        image.extent = {width, height, 1};
        image.mipLevels = image.arrayLayers = 1;
        image.samples = VK_SAMPLE_COUNT_1_BIT;
        image.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        check(vkCreateImage(device, &image, nullptr, &p.image), "RR image");
        VkMemoryRequirements size{};
        vkGetImageMemoryRequirements(device, p.image, &size);
        VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        alloc.allocationSize = size.size;
        alloc.memoryTypeIndex = memoryType(gpu, size.memoryTypeBits);
        check(vkAllocateMemory(device, &alloc, nullptr, &p.memory), "RR memory");
        check(vkBindImageMemory(device, p.image, p.memory, 0), "RR bind");
        VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        view.image = p.image;
        view.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view.format = image.format;
        view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        check(vkCreateImageView(device, &view, nullptr, &p.view), "RR view");
    }

    void create(VkPhysicalDevice gpu) {
        using namespace d4r::game_detail;
        push =
            reinterpret_cast<PFN_vkCmdPushDescriptorSetKHR>(vkGetDeviceProcAddr(device, "vkCmdPushDescriptorSetKHR"));
        if (!push)
            throw std::runtime_error("missing VK_KHR_push_descriptor");
        for (auto &image : images)
            allocate(gpu, image);
        VkSamplerCreateInfo sampling{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        check(vkCreateSampler(device, &sampling, nullptr, &sampler), "RR sampler");
        VkDescriptorSetLayoutBinding bindings[6]{};
        for (uint32_t i = 0; i < 6; ++i) {
            bindings[i] = {i, i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                           VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        }
        VkDescriptorSetLayoutCreateInfo desc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        desc.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        desc.bindingCount = 6;
        desc.pBindings = bindings;
        check(vkCreateDescriptorSetLayout(device, &desc, nullptr, &set), "RR descriptor layout");
        VkPipelineLayoutCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        info.setLayoutCount = 1;
        info.pSetLayouts = &set;
        check(vkCreatePipelineLayout(device, &info, nullptr, &layout), "RR pipeline layout");
        VkShaderModuleCreateInfo code{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        code.pCode = unpack_spv;
        code.codeSize = sizeof unpack_spv;
        check(vkCreateShaderModule(device, &code, nullptr, &shader), "RR shader");
        VkComputePipelineCreateInfo compute{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        compute.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        compute.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        compute.stage.module = shader;
        compute.stage.pName = "main";
        compute.layout = layout;
        check(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &compute, nullptr, &pipeline), "RR unpack pipeline");
    }

  public:
    Guides(VkPhysicalDevice gpu, VkDevice dev, uint32_t w, uint32_t h) : device(dev), width(w), height(h) {
        try {
            create(gpu);
        } catch (...) {
            destroy();
            throw;
        }
    }
    ~Guides() { destroy(); }

    void prepare(VkCommandBuffer cmd, const D4rMImage *material, d4r::GameFrameR &frame) {
        using namespace d4r::game_detail;
        for (unsigned i = 0; i < 3; ++i)
            if (!material[i].view)
                throw std::runtime_error("missing G-buffer view");
        if (!initialized) {
            VkImageMemoryBarrier init[3]{};
            for (unsigned i = 0; i < 3; ++i) {
                auto &b = init[i];
                b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                b.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.image = images[i].image;
                b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            }
            vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                                 nullptr, 0, nullptr, 3, init);
            initialized = true;
        }
        barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        VkWriteDescriptorSet writes[6]{};
        VkDescriptorImageInfo info[6]{};
        for (unsigned i = 0; i < 6; ++i) {
            info[i] = {i < 3 ? sampler : VK_NULL_HANDLE, i < 3 ? material[i].view : images[i - 3].view,
                       VK_IMAGE_LAYOUT_GENERAL};
            auto &write = writes[i];
            write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            write.dstBinding = i;
            write.descriptorCount = 1;
            write.descriptorType = i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            write.pImageInfo = &info[i];
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        push(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 6, writes);
        vkCmdDispatch(cmd, (width + 7) / 8, (height + 7) / 8, 1);
        barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);
        auto guide = [](const Plane &p) {
            return d4r::GameImage{
                p.image, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0,
                p.view};
        };
        frame.normals = frame.roughness = guide(images[0]);
        frame.diffuseAlbedo = guide(images[1]);
        frame.specularAlbedo = guide(images[2]);
        frame.settings.roughnessPacked = true;
    }
};
