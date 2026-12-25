#include "capi.h"
#include "game_e.h"
#include "game_rr.h"
#include "guides.h"
#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace {
using namespace d4r;

struct Frame {
    D4rMFrame base;
    float preExposure, frameMs;
    float view[16], projection[16];
    D4rMImage material[3];
};
struct FrameV2 {
    Frame v1;
    D4rMImage specularHitDistance;
};
static_assert(sizeof(Frame) == 464);
static_assert(sizeof(FrameV2) == 504);

struct Context {
    std::unique_ptr<EModel> cnn;
    std::unique_ptr<Model> transformer;
    std::unique_ptr<RModel> ray;
    std::unique_ptr<Guides> guides;
    std::unique_ptr<GameUpscalerE> sr3;
    std::unique_ptr<GameUpscaler> sr4;
    std::unique_ptr<GameDenoiser> rr;
    uint32_t width, height;
    bool hdr;
};

template <class F> const char *run(F body) noexcept {
    static thread_local char message[512];
    try {
        body();
        return nullptr;
    } catch (const std::exception &e) {
        std::snprintf(message, sizeof message, "%s", e.what());
        return message;
    } catch (...) {
        return "d4r: unknown exception";
    }
}

GameImage image(const D4rMImage &i) { return {i.image, i.format, i.layout, i.aspect, i.x, i.y, i.view}; }

// PengVIn's device enables these wherever the card has them. Preset F then measures the exposure in one pass, not two.
bool int64Atomics(VkPhysicalDevice gpu) {
    VkPhysicalDeviceVulkan12Features vk12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &vk12};
    vkGetPhysicalDeviceFeatures2(gpu, &features);
    return features.features.shaderInt64 && vk12.shaderBufferInt64Atomics;
}

template <class T> void inputs(T &frame, const D4rMFrame &in) {
    frame.color = image(in.color);
    frame.depth = image(in.depth);
    frame.motion = image(in.motion);
    frame.output = image(in.output);
}

template <class T> void parameters(T &settings, const Frame &in) {
    std::copy_n(in.base.jitter, 2, settings.jitter);
    std::copy_n(in.base.motionToRender, 2, settings.motionScale);
    settings.reset = in.base.reset;
    settings.preExposure = in.preExposure;
}
}

extern "C" const char *pengvin_dlss_create_v1(VkPhysicalDevice gpu, VkDevice device, const char *dir, uint32_t preset,
                                              uint32_t flags, uint32_t w, uint32_t h, uint32_t ow, uint32_t oh,
                                              Context **out) {
    return run([&] {
        auto ctx = std::make_unique<Context>();
        ctx->width = ow;
        ctx->height = oh;
        ctx->hdr = (flags & 1) != 0;
        if (preset == 5 || preset == 6) {
            ctx->cnn = std::make_unique<EModel>(gpu, device, dir);
            ctx->sr3 = std::make_unique<GameUpscalerE>(*ctx->cnn, gpu, device, ow, oh, w, h, ctx->hdr, true, ctx->hdr);
        } else if (preset == 10 || preset == 11) {
            const auto net = (flags & 2) ? KNetwork::Matrix : KNetwork::Dot2;
            ctx->transformer = std::make_unique<Model>(gpu, device, dir, VK_NULL_HANDLE, net);
            ctx->sr4 = std::make_unique<GameUpscaler>(*ctx->transformer, gpu, device, ow, oh, w, h);
        } else {
            ctx->ray = std::make_unique<RModel>(gpu, device, dir, VK_NULL_HANDLE, int64Atomics(gpu));
            if (ctx->ray->preset() + 100 != preset)
                throw std::runtime_error("wrong Ray Reconstruction preset");
            if (ctx->ray->preset() == 6 && (3ull * ow < 4ull * w || 3ull * oh < 4ull * h) && !ctx->ray->hasPost32())
                throw std::runtime_error("Ray Reconstruction preset F below 4/3 scaling requires post32.spv");
            ctx->guides = std::make_unique<Guides>(gpu, device, w, h);
            ctx->rr = std::make_unique<GameDenoiser>(*ctx->ray, gpu, device, ow, oh, w, h);
        }
        *out = ctx.release();
    });
}

static const char *record(Context *ctx, VkCommandBuffer cmd, const Frame *input, const D4rMImage *hitDistance) {
    return run([&] {
        const auto &src = input->base;
        if (ctx->sr3) {
            GameFrameE frame{};
            inputs(frame, src);
            parameters(frame, *input);
            ctx->sr3->record(cmd, frame);
        } else if (ctx->sr4) {
            GameFrame frame{};
            inputs(frame, src);
            auto &s = frame.settings;
            parameters(s, *input);
            s.renderWidth = src.renderWidth;
            s.renderHeight = src.renderHeight;
            s.motionScale[0] *= float(ctx->width) / src.renderWidth;
            s.motionScale[1] *= float(ctx->height) / src.renderHeight;
            std::copy_n(src.motionOffset, 2, s.motionOffset);
            s.depthInverted = src.depthInverted;
            s.autoExposure = ctx->hdr;
            ctx->sr4->record(cmd, frame);
        } else {
            GameFrameR frame{};
            inputs(frame, src);
            auto &s = frame.settings;
            parameters(s, *input);
            s.frameTimeMs = input->frameMs;
            s.depthInverted = src.depthInverted;
            s.hardwareDepth = true;
            std::copy_n(input->view, 16, s.worldToView);
            std::copy_n(input->projection, 16, s.viewToClip);
            if (hitDistance && hitDistance->image)
                frame.specularHitDistance = image(*hitDistance);
            ctx->guides->prepare(cmd, input->material, frame);
            ctx->rr->record(cmd, frame);
        }
    });
}

extern "C" const char *pengvin_dlss_record_v1(Context *ctx, VkCommandBuffer cmd, const Frame *input) {
    return record(ctx, cmd, input, nullptr);
}

// v2 adds the reflections' hit distance; without an image it is left out.
extern "C" const char *pengvin_dlss_record_v2(Context *ctx, VkCommandBuffer cmd, const FrameV2 *input) {
    return record(ctx, cmd, &input->v1, &input->specularHitDistance);
}

extern "C" void pengvin_dlss_destroy_v1(Context *ctx) { delete ctx; }
