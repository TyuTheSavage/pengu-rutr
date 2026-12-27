// Build-time adapter for the pinned DLSSNR-AMD Vulkan runtime.
#include "nr_runtime.hpp"

#include <cstdio>
#include <exception>

namespace {
void report(char* error, size_t capacity, const std::exception& cause) {
    std::snprintf(error, capacity, "%s", cause.what());
}
}

// `network` and `layers` are numbered as in nr::RuntimeConfig.
extern "C" __attribute__((visibility("default"))) nr::Runtime* pengvin_dlssnr_create_v2(
    VkInstance instance, VkPhysicalDevice physical, VkDevice device, VkQueue queue,
    uint32_t family, const void* queue_context, void* (*lock_queue)(const void*), void (*unlock_queue)(void*),
    const char* root, uint32_t width, uint32_t height, VkFormat format,
    int network, int layers, char* error, size_t capacity) noexcept {
    try {
        nr::HostDevice host{};
        host.instance = instance;
        host.physical = physical;
        host.device = device;
        host.queue = queue;
        host.queue_family = family;
        // At 94190508, linux/src/core/nr_runtime.cpp:2174 clears both callbacks
        // before the constructor returns and this stack guard goes out of scope.
        void* guard = nullptr;
        host.queue_lock = [&] { guard = lock_queue(queue_context); };
        host.queue_unlock = [&] { unlock_queue(guard); };
        nr::RuntimeConfig config{};
        config.root = root;
        config.width = width;
        config.height = height;
        config.colour_format = format;
        config.network = network;
        config.layers = layers;
        // As NVIDIA's DLL reads a title's vectors; estimated ones are not read through it.
        config.motion_point = true;
        nr::TemporalConfig temporal{};
        temporal.enable = true;
        return new nr::Runtime(host, config, {}, temporal);
    } catch (const std::exception& cause) {
        report(error, capacity, cause);
        return nullptr;
    }
}

// Older PengVIn builds can still use the same installation.
extern "C" __attribute__((visibility("default"))) nr::Runtime* pengvin_dlssnr_create_v1(
    VkInstance instance, VkPhysicalDevice physical, VkDevice device, VkQueue queue,
    uint32_t family, const void* queue_context, void* (*lock_queue)(const void*), void (*unlock_queue)(void*),
    const char* root, uint32_t width, uint32_t height, VkFormat format,
    int network, char* error, size_t capacity) noexcept {
    return pengvin_dlssnr_create_v2(instance, physical, device, queue, family, queue_context, lock_queue, unlock_queue,
                                    root, width, height, format, network, 0, error, capacity);
}

// Matches the C layout of dlssnr::Controls. Upstream's nr::Controls owns C++ objects.
struct PengvinControls {
    uint32_t style;
    float intensity, local_tone, local_structure, skin_structure, history_strength;
    bool automatic_mask, skin_linked, seed_fixed, pre_history;
    bool style_grade, grade_acceleration, history_f16;
};
static_assert(sizeof(PengvinControls) == 32);

// Matches dlssnr::Motion. The image is in GENERAL; scale takes a vector to a fraction of the picture.
struct PengvinMotion {
    VkImage image;
    VkFormat format;
    uint32_t width, height;
    float scale_x, scale_y;
};
static_assert(sizeof(PengvinMotion) == 32);

// Without motion the runtime estimates it from the picture.
extern "C" __attribute__((visibility("default"))) int pengvin_dlssnr_record_v3(
    nr::Runtime* runtime, VkCommandBuffer cmd, VkImage image, VkFormat format,
    uint32_t width, uint32_t height, bool reset, const PengvinControls* input,
    const PengvinMotion* motion, char* error, size_t capacity) noexcept {
    try {
        nr::ColourFrame frame{};
        frame.image = image;
        frame.format = format;
        frame.width = width;
        frame.height = height;
        frame.before = frame.after = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        frame.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        nr::Controls controls{};
        if (input) {
            runtime->set_style_grade(input->style_grade);
            runtime->set_style_grade_acceleration(input->grade_acceleration);
            runtime->set_history_f16(input->history_f16);
            controls.style = input->style;
            controls.intensity = input->intensity;
            controls.local_tone = input->local_tone;
            controls.local_structure = input->local_structure;
            controls.automatic_mask = input->automatic_mask;
            controls.skin_structure = input->skin_linked ? -1.0f : input->skin_structure;
            controls.seed_fixed = input->seed_fixed;
            controls.pre_history = input->pre_history;
            controls.history_strength = input->history_strength;
        }
        if (!motion) return runtime->record_temporal(cmd, frame, controls, {reset, 0}).frame.applied;
        nr::EngineFrame engine{};
        engine.colour = frame;
        engine.motion.image = motion->image;
        engine.motion.format = motion->format;
        engine.motion.width = motion->width;
        engine.motion.height = motion->height;
        engine.motion.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        engine.motion_scale_x = motion->scale_x;
        engine.motion_scale_y = motion->scale_y;
        engine.reset = reset;
        return runtime->record_engine(cmd, engine, controls).frame.applied;
    } catch (const std::exception& cause) {
        report(error, capacity, cause);
        return -1;
    }
}

// Older PengVIn builds can still use the same installation.
extern "C" __attribute__((visibility("default"))) int pengvin_dlssnr_record_v2(
    nr::Runtime* runtime, VkCommandBuffer cmd, VkImage image, VkFormat format,
    uint32_t width, uint32_t height, bool reset, const PengvinControls* input,
    char* error, size_t capacity) noexcept {
    return pengvin_dlssnr_record_v3(runtime, cmd, image, format, width, height, reset, input, nullptr, error, capacity);
}

extern "C" __attribute__((visibility("default"))) int pengvin_dlssnr_record_v1(
    nr::Runtime* runtime, VkCommandBuffer cmd, VkImage image, VkFormat format,
    uint32_t width, uint32_t height, bool reset, char* error, size_t capacity) noexcept {
    return pengvin_dlssnr_record_v2(runtime, cmd, image, format, width, height, reset, nullptr, error, capacity);
}

extern "C" __attribute__((visibility("default"))) void pengvin_dlssnr_destroy_v1(nr::Runtime* runtime) noexcept {
    delete runtime;
}
